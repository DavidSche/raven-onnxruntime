// Command multicatval runs a reproducible human-annotated COCO validation
// subset evaluation for the WeVisOne-VL-2B detection and count_box protocols on
// the locally staged 96 COCO val2017 images across multiple non-person
// categories. Categories are selected deterministically as every non-person
// COCO category with at least 20 non-crowd annotated instances in the decodable
// staged images. It emits the m29-coco-multicat-val-v1 report validated by
// tools/vlm_m29/multicatcheck.
package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/DavidSche/raven-onnxruntime/tools/vlm_m29/internal/multicat"
	"github.com/DavidSche/raven-onnxruntime/vision/vlm"
	"github.com/DavidSche/raven-onnxruntime/vision/vlm/eval"
	"github.com/DavidSche/raven-onnxruntime/vision/wevisone"
)

const (
	defaultVLMConfig   = "models/vlm/wevisone-vl-2b-onnx"
	defaultImagesDir   = "models/coco/val2017"
	defaultAnnotations = "models/coco/annotations/instances_val2017.json"
	defaultOut         = "tools/vlm_m29/out/coco_multicat_val_staged96.json"
	runtimeEnvelopePx  = vlm.DefaultSafeMaxImagePixels
)

type cocoImage struct {
	ID       int64  `json:"id"`
	FileName string `json:"file_name"`
	Width    int    `json:"width"`
	Height   int    `json:"height"`
}

type cocoCategory struct {
	ID   int64  `json:"id"`
	Name string `json:"name"`
}

type cocoAnnotation struct {
	ImageID    int64      `json:"image_id"`
	CategoryID int64      `json:"category_id"`
	BBox       [4]float64 `json:"bbox"`
	IsCrowd    int        `json:"iscrowd"`
}

type cocoFile struct {
	Images      []cocoImage      `json:"images"`
	Categories  []cocoCategory   `json:"categories"`
	Annotations []cocoAnnotation `json:"annotations"`
}

type categoryPlan struct {
	ID    int
	Name  string
	Boxes map[string][][4]float64
}

type datasetPlan struct {
	Info       multicat.DatasetInfo
	Files      []string
	Categories []categoryPlan
}

func main() {
	var (
		modelDir        = flag.String("model-dir", envDefault("RAVEN_VLM_MODEL_DIR", defaultVLMConfig), "WeVisOne ONNX model directory")
		ortLib          = flag.String("ort-lib", envDefault("RAVEN_ORT_LIB_PATH", ""), "ONNX Runtime shared library path (empty uses ort default)")
		variant         = flag.String("variant", envDefault("RAVEN_VLM_VARIANT", "fp16"), "VLM variant")
		policy          = flag.String("policy", envDefault("RAVEN_VLM_POLICY", "require_gpu"), "execution policy")
		skipHash        = flag.Bool("skip-hash", envDefault("RAVEN_VLM_SKIP_HASH", "0") == "1", "skip model file hash verification")
		allowUnverified = flag.Bool("allow-unverified", envDefault("RAVEN_VLM_ALLOW_UNVERIFIED", "0") == "1", "allow unverified variant")
		imagesDir       = flag.String("images-dir", defaultImagesDir, "directory containing the staged COCO val2017 images")
		annPath         = flag.String("ann", defaultAnnotations, "COCO instances_val2017.json annotation path")
		outPath         = flag.String("out", defaultOut, "output report JSON path")
		maxWidth        = flag.Int("max-width", multicat.DefaultMaxWidth, "declared preprocessing max width")
		maxNewTokens    = flag.Int("max-new-tokens", multicat.DefaultMaxNew, "VLM max new tokens")
		seed            = flag.Int64("seed", multicat.DefaultSeed, "VLM sampling seed (temperature 0)")
		minInstances    = flag.Int("min-instances", multicat.MinCategoryInstances, "minimum non-crowd instances for category selection")
		limit           = flag.Int("limit", 0, "max selected images (0=all; deterministic sorted prefix)")
		progressEvery   = flag.Int("progress-every", 10, "progress print interval (0 disables)")
	)
	flag.Parse()

	if *maxWidth <= 0 || *maxWidth > 1280 {
		fmt.Fprintf(os.Stderr, "multicatval: invalid -max-width %d (want 1..1280)\n", *maxWidth)
		os.Exit(2)
	}
	if *maxNewTokens <= 0 {
		fmt.Fprintf(os.Stderr, "multicatval: invalid -max-new-tokens %d\n", *maxNewTokens)
		os.Exit(2)
	}
	if *limit < 0 {
		fmt.Fprintf(os.Stderr, "multicatval: invalid -limit %d\n", *limit)
		os.Exit(2)
	}
	if *minInstances != multicat.MinCategoryInstances {
		fmt.Fprintf(os.Stderr, "multicatval: -min-instances=%d is fixed by the m29 schema at %d\n", *minInstances, multicat.MinCategoryInstances)
		os.Exit(2)
	}

	plan, err := loadDatasetPlan(*imagesDir, *annPath, *limit)
	if err != nil {
		fmt.Fprintf(os.Stderr, "multicatval: dataset: %v\n", err)
		os.Exit(1)
	}

	cfg := wevisone.DefaultConfig()
	cfg.ModelDir = *modelDir
	if *ortLib != "" {
		cfg.OnnxRuntimeLibPath = *ortLib
	}
	cfg.Variant = *variant
	cfg.Policy = vlm.ExecutionPolicy(strings.ToLower(*policy))
	cfg.SkipFileHashVerify = *skipHash
	cfg.AllowUnverified = *allowUnverified
	if err := cfg.Validate(); err != nil {
		fmt.Fprintf(os.Stderr, "multicatval: vlm config: %v\n", err)
		os.Exit(1)
	}
	eng, err := wevisone.NewWeVisOneEngine(cfg)
	if err != nil {
		fmt.Fprintf(os.Stderr, "multicatval: load VLM: %v\n", err)
		os.Exit(1)
	}
	defer func() {
		if derr := eng.Destroy(); derr != nil {
			fmt.Fprintf(os.Stderr, "multicatval: destroy VLM engine: %v\n", derr)
		}
	}()
	info := eng.ModelInfo()
	execInfo := eng.ExecutionInfo()
	if err := validateVLMPlacement(cfg, execInfo); err != nil {
		fmt.Fprintf(os.Stderr, "multicatval: %v\n", err)
		os.Exit(1)
	}
	envelope, err := eval.BuildEnvelope(cfg.ModelDir,
		eval.ModelFingerprint{
			Family:               info.ModelFamily,
			Revision:             info.ModelRevision,
			ArtifactID:           info.ArtifactID,
			GraphContractVersion: strconv.Itoa(info.GraphContractVersion),
		},
		eval.RuntimeFingerprint{
			Policy:             string(cfg.Policy),
			Variant:            execInfo.Variant,
			ActivationDType:    execInfo.ActivationDType,
			Provider:           execInfo.Provider,
			VisionProvider:     execInfo.VisionProvider,
			EmbedProvider:      execInfo.EmbedProvider,
			DecoderProvider:    execInfo.DecoderProvider,
			MaskProvider:       execInfo.MaskProvider,
			StrictEP:           execInfo.StrictEP,
			CUDAInitialized:    execInfo.CUDAInitialized,
			ORTReportedVersion: execInfo.ORTReportedVersion,
		},
	)
	if err != nil {
		fmt.Fprintf(os.Stderr, "multicatval: build envelope: %v\n", err)
		os.Exit(1)
	}

	ctx := context.Background()
	categories := make([]multicat.CategoryResult, 0, len(plan.Categories))
	queries := make([]string, 0, len(plan.Categories))
	for ci, cp := range plan.Categories {
		queries = append(queries, cp.Name)
		cat := multicat.CategoryResult{
			CategoryID:   cp.ID,
			CategoryName: cp.Name,
			Records:      make([]multicat.Record, 0, len(plan.Files)),
		}
		for ri, file := range plan.Files {
			rec, err := evaluateRecord(ctx, eng, *imagesDir, file, cp.Boxes[file], cp.Name, *maxWidth, *maxNewTokens, *seed)
			if err != nil {
				fmt.Fprintf(os.Stderr, "multicatval: category %s record %s: %v\n", cp.Name, file, err)
				os.Exit(1)
			}
			cat.Records = append(cat.Records, rec)
			if *progressEvery > 0 && (ri+1)%*progressEvery == 0 {
				fmt.Fprintf(os.Stderr, "multicatval: category %d/%d %s %d/%d %s\n", ci+1, len(plan.Categories), cp.Name, ri+1, len(plan.Files), file)
			}
		}
		cat.GTImages, cat.EmptyGTImages, cat.GTInstances, cat.MaxInstancesPerImage = multicat.CountGT(cat.Records)
		cat.Summary = multicat.Summarize(cat.Records)
		categories = append(categories, cat)
	}

	report := &multicat.Report{
		ReportEnvelope: envelope,
		SchemaVersion:  multicat.SchemaVersion,
		Tool:           multicat.ToolName,
		GeneratedAt:    time.Now().UTC().Format(time.RFC3339),
		Dataset:        plan.Info,
		Protocol: multicat.Protocol{
			Tasks:            []string{"detection", "count_box"},
			Queries:          queries,
			MaxNewTokens:     *maxNewTokens,
			MaxWidth:         *maxWidth,
			JPEGQuality:      multicat.DefaultJPEGQuality,
			Preprocess:       "vision/vlm/eval.PreprocessBenchImage: only images wider than max_width are area-resized, then JPEG Q85 round-trip; runtime envelope max_image_pixels=1478656 must hold for every working image. Preprocess is repeated per category record.",
			Temperature:      0,
			Seed:             *seed,
			BoxMatchIOU:      multicat.BoxMatchIOU,
			Matcher:          "eval.MatchPairsOpt (Hungarian max-cardinality max-IoU), PRF summed over images then computed",
			ResponseProtocol: multicat.ResponseProtocol,
		},
		Categories: categories,
		Limitations: []string{
			fmt.Sprintf("Local COCO val2017 subset: %d staged images, %d decodable/evaluated (%d excluded as truncated JPEGs by the pure-Go decoder), evaluated across %d non-person categories selected by the documented >=%d non-crowd instance threshold; this is a small human-annotated smoke evaluation, not the full 5000-image COCO val2017 benchmark.",
				plan.Info.StagedImages, plan.Info.Images, len(plan.Info.ExcludedImages), len(plan.Categories), multicat.MinCategoryInstances),
			"Only the selected non-person COCO categories are evaluated for detection and count_box; person, remaining categories, masks, keypoints, OCR, referring, counting-point, VQA and matting are not covered by this report.",
			"Detection runs through the verified task API Engine.Detect. Count uses the official count_box prompt via BuildPrompt+Generate because manifest capabilities.tasks does not yet declare count_box.",
			"Count counts only valid normalized boxes; malformed responses (for example <point> instead of <box>) are preserved in invalid_boxes and contribute 0 to count.",
			"Per-run duration_ms is measured around each task call (including for count_box); preprocess_ms is measured per category-image record and preprocess work is repeated per category.",
			"No model artifact, manifest safety envelope or capability signature is changed; the report is bound to the existing frozen manifest SHA.",
			"Single host/GPU runtime only (Windows x64, NVIDIA RTX 4070 Ti, fp16 strict CUDA placement, CPU mask provider).",
		},
	}
	if err := multicat.ValidateFull(report); err != nil {
		fmt.Fprintf(os.Stderr, "multicatval: report validation: %v\n", err)
		os.Exit(1)
	}

	if err := os.MkdirAll(filepath.Dir(*outPath), 0o755); err != nil {
		fmt.Fprintf(os.Stderr, "multicatval: mkdir out: %v\n", err)
		os.Exit(1)
	}
	data, err := json.MarshalIndent(report, "", " ")
	if err != nil {
		fmt.Fprintf(os.Stderr, "multicatval: marshal report: %v\n", err)
		os.Exit(1)
	}
	if err := os.WriteFile(*outPath, append(data, '\n'), 0o644); err != nil {
		fmt.Fprintf(os.Stderr, "multicatval: write report: %v\n", err)
		os.Exit(1)
	}
	fmt.Fprintf(os.Stderr, "multicatval: wrote %s: images=%d categories=%d\n", *outPath, plan.Info.Images, len(categories))
	for i := range categories {
		c := &categories[i]
		fmt.Fprintf(os.Stderr, "multicatval: %-8s gt=%d det P=%.4f R=%.4f F1=%.4f count_exact=%.4f count_mae=%.4f errors=%d\n",
			c.CategoryName, c.GTInstances, c.Summary.Detection.Precision, c.Summary.Detection.Recall,
			c.Summary.Detection.F1, c.Summary.Count.ExactRate, c.Summary.Count.MAE, c.Summary.Errors)
	}
}

func loadDatasetPlan(imagesDir, annPath string, limit int) (datasetPlan, error) {
	var plan datasetPlan
	info := multicat.DatasetInfo{
		Name:             multicat.DatasetName,
		Source:           "COCO 2017 val instances annotations (human-annotated)",
		ImageDir:         filepath.ToSlash(filepath.Clean(imagesDir)),
		AnnotationsPath:  filepath.ToSlash(filepath.Clean(annPath)),
		AnnotationFilter: multicat.AnnotationFilter,
		SelectionRule:    multicat.SelectionRule,
		MinInstances:     multicat.MinCategoryInstances,
		ExcludedImages:   make([]multicat.ExcludedImage, 0),
	}

	entries, err := os.ReadDir(imagesDir)
	if err != nil {
		return plan, fmt.Errorf("read images dir: %w", err)
	}
	files := make([]string, 0, len(entries))
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		name := e.Name()
		ext := strings.ToLower(filepath.Ext(name))
		if ext == ".jpg" || ext == ".jpeg" || ext == ".png" {
			files = append(files, name)
		}
	}
	sort.Strings(files)
	if len(files) == 0 {
		return plan, fmt.Errorf("no images in %s", imagesDir)
	}
	if limit > 0 && limit < len(files) {
		files = files[:limit]
	}
	info.StagedImages = len(files)

	rawAnn, err := os.ReadFile(annPath)
	if err != nil {
		return plan, fmt.Errorf("read annotations: %w", err)
	}
	info.AnnotationsSHA256 = sha256Hex(rawAnn)
	var coco cocoFile
	if err := json.Unmarshal(rawAnn, &coco); err != nil {
		return plan, fmt.Errorf("decode annotations: %w", err)
	}
	imageByFile := make(map[string]cocoImage, len(coco.Images))
	for _, im := range coco.Images {
		imageByFile[im.FileName] = im
	}
	nameByCat := make(map[int64]string, len(coco.Categories))
	for _, c := range coco.Categories {
		nameByCat[c.ID] = c.Name
	}

	// Preflight every staged file with the pure-Go decoder. Excluded files are
	// recorded deterministically before any model work or annotation filtering.
	decodable := make([]string, 0, len(files))
	seenStaged := make(map[string]struct{}, len(files))
	idToFile := make(map[int64]string, len(files))
	for _, f := range files {
		if _, dup := seenStaged[f]; dup {
			return plan, fmt.Errorf("duplicate staged file %q", f)
		}
		seenStaged[f] = struct{}{}
		im, ok := imageByFile[f]
		if !ok {
			return plan, fmt.Errorf("staged image %q is not in COCO images list", f)
		}
		raw, err := os.ReadFile(filepath.Join(imagesDir, f))
		if err != nil {
			return plan, fmt.Errorf("read staged image %s: %w", f, err)
		}
		if _, _, err := image.Decode(bytes.NewReader(raw)); err != nil {
			info.ExcludedImages = append(info.ExcludedImages, multicat.ExcludedImage{
				File:   f,
				SHA256: sha256Hex(raw),
				Bytes:  len(raw),
				Reason: "Go image/jpeg decode failed (staged JPEG truncated): " + err.Error(),
			})
			continue
		}
		decodable = append(decodable, f)
		idToFile[im.ID] = f
	}
	info.Images = len(decodable)
	if info.Images == 0 {
		return plan, fmt.Errorf("no decodable images in %s", imagesDir)
	}

	// Collect non-person, non-crowd human annotations for decodable staged
	// images, then apply the deterministic minimum-instance selection rule.
	boxesByCatFile := make(map[int]map[string][][4]float64)
	countsByCat := make(map[int]int)
	for _, a := range coco.Annotations {
		if a.CategoryID == 1 || a.IsCrowd != 0 {
			continue
		}
		file, ok := idToFile[a.ImageID]
		if !ok {
			continue
		}
		if len(a.BBox) != 4 || a.BBox[2] <= 0 || a.BBox[3] <= 0 {
			return plan, fmt.Errorf("annotation for %s category %d has invalid bbox %v", file, a.CategoryID, a.BBox)
		}
		box := [4]float64{a.BBox[0], a.BBox[1], a.BBox[0] + a.BBox[2], a.BBox[1] + a.BBox[3]}
		for _, v := range box {
			if math.IsNaN(v) || math.IsInf(v, 0) {
				return plan, fmt.Errorf("annotation for %s category %d has non-finite bbox %v", file, a.CategoryID, box)
			}
		}
		cid := int(a.CategoryID)
		if boxesByCatFile[cid] == nil {
			boxesByCatFile[cid] = make(map[string][][4]float64)
		}
		boxesByCatFile[cid][file] = append(boxesByCatFile[cid][file], box)
		countsByCat[cid]++
	}
	selectedIDs := make([]int, 0)
	for cid, n := range countsByCat {
		if n >= multicat.MinCategoryInstances {
			selectedIDs = append(selectedIDs, cid)
		}
	}
	sort.Ints(selectedIDs)
	if len(selectedIDs) == 0 {
		return plan, fmt.Errorf("no non-person category meets the >=%d instance selection threshold", multicat.MinCategoryInstances)
	}
	for _, cid := range selectedIDs {
		name, ok := nameByCat[int64(cid)]
		if !ok || strings.TrimSpace(name) == "" {
			return plan, fmt.Errorf("category id %d missing COCO category name", cid)
		}
		cp := categoryPlan{ID: cid, Name: name, Boxes: make(map[string][][4]float64, len(decodable))}
		for _, f := range decodable {
			boxes := boxesByCatFile[cid][f]
			if boxes == nil {
				boxes = make([][4]float64, 0)
			}
			sort.Slice(boxes, func(i, j int) bool {
				for k := 0; k < 4; k++ {
					if boxes[i][k] != boxes[j][k] {
						return boxes[i][k] < boxes[j][k]
					}
				}
				return false
			})
			cp.Boxes[f] = boxes
		}
		plan.Categories = append(plan.Categories, cp)
	}
	plan.Info = info
	plan.Files = decodable
	return plan, nil
}

func evaluateRecord(ctx context.Context, eng *wevisone.Engine, imagesDir, file string, gtBoxes [][4]float64, query string, maxWidth, maxNewTokens int, seed int64) (multicat.Record, error) {
	rec := multicat.Record{
		File:      file,
		GTBoxes:   append([][4]float64{}, gtBoxes...),
		Detection: multicat.RunRecord{Boxes: make([][4]float64, 0)},
		Count:     multicat.RunRecord{Boxes: make([][4]float64, 0)},
	}
	raw, err := os.ReadFile(filepath.Join(imagesDir, file))
	if err != nil {
		return rec, fmt.Errorf("read: %w", err)
	}
	rec.ImageSHA256 = sha256Hex(raw)
	rec.ImageBytes = len(raw)
	cfgImg, _, err := image.DecodeConfig(bytes.NewReader(raw))
	if err != nil {
		return rec, fmt.Errorf("decode config: %w", err)
	}
	rec.SourceWidth, rec.SourceHeight = cfgImg.Width, cfgImg.Height

	tPre := time.Now()
	work, workW, workH, err := eval.PreprocessBenchImage(raw, maxWidth)
	rec.PreprocessMS = round3(msSince(tPre))
	if err != nil {
		return rec, fmt.Errorf("preprocess: %w", err)
	}
	rec.WorkWidth, rec.WorkHeight = workW, workH
	rec.Resized = workW != rec.SourceWidth || workH != rec.SourceHeight
	if workW*workH > runtimeEnvelopePx {
		return rec, fmt.Errorf("working pixels %d exceed runtime envelope %d", workW*workH, runtimeEnvelopePx)
	}

	rec.Detection = runDetection(ctx, eng, work, &rec, query, maxNewTokens, seed)
	rec.Count = runCountBox(ctx, eng, work, &rec, query, maxNewTokens, seed)
	return rec, nil
}

func runDetection(ctx context.Context, eng *wevisone.Engine, work image.Image, rec *multicat.Record, query string, maxNewTokens int, seed int64) multicat.RunRecord {
	out := multicat.RunRecord{Boxes: make([][4]float64, 0)}
	t0 := time.Now()
	res, err := eng.Detect(ctx, work, wevisone.TaskRequest{
		Query: query,
		Generation: vlm.Request{
			MaxNewTokens: maxNewTokens,
			Temperature:  0,
			Seed:         seed,
		},
	})
	out.DurationMS = round3(msSince(t0))
	if err != nil {
		out.Error = err.Error()
		return out
	}
	if res == nil || res.Raw == nil {
		out.Error = "nil detection result"
		return out
	}
	out.Text = res.Raw.Text
	out.FinishReason = string(res.Raw.FinishReason)
	out.PromptTokens = res.Raw.Usage.PromptTokens
	out.GeneratedTokens = res.Raw.Usage.GeneratedTokens
	out.ImageTokens = res.Raw.Usage.ImageTokens
	out.ParsedItems = len(res.Items)
	for _, item := range res.Items {
		if item.ItemKind() != "box" {
			out.InvalidBoxes++
			continue
		}
		box, ok := normalizedBoxToSourcePixels(item.Box, rec.SourceWidth, rec.SourceHeight)
		if !ok {
			out.InvalidBoxes++
			continue
		}
		out.Boxes = append(out.Boxes, box)
	}
	out.Count = len(out.Boxes)
	if res.Count != len(res.Items) {
		out.Error = fmt.Sprintf("detection result count=%d items=%d mismatch", res.Count, len(res.Items))
	}
	return out
}

func runCountBox(ctx context.Context, eng *wevisone.Engine, work image.Image, rec *multicat.Record, query string, maxNewTokens int, seed int64) multicat.RunRecord {
	out := multicat.RunRecord{Boxes: make([][4]float64, 0)}
	t0 := time.Now()
	prompt, err := wevisone.BuildPrompt(string(wevisone.TaskCountBox), wevisone.PromptOptions{Query: query})
	if err != nil {
		out.Error = "build prompt: " + err.Error()
		out.DurationMS = round3(msSince(t0))
		return out
	}
	chat, err := wevisone.BuildGenerationChatText(prompt, true)
	if err != nil {
		out.Error = "build chat: " + err.Error()
		out.DurationMS = round3(msSince(t0))
		return out
	}
	gen, err := eng.Generate(ctx, work, vlm.Request{
		Prompt:       chat,
		MaxNewTokens: maxNewTokens,
		Temperature:  0,
		Seed:         seed,
	})
	out.DurationMS = round3(msSince(t0))
	if err != nil {
		out.Error = err.Error()
		return out
	}
	if gen == nil {
		out.Error = "nil count generation result"
		return out
	}
	out.Text = gen.Text
	out.FinishReason = string(gen.FinishReason)
	out.PromptTokens = gen.Usage.PromptTokens
	out.GeneratedTokens = gen.Usage.GeneratedTokens
	out.ImageTokens = gen.Usage.ImageTokens
	items := wevisone.ParseTaskItems(gen.Text)
	out.ParsedItems = len(items)
	for _, item := range items {
		if item.ItemKind() != "box" {
			out.InvalidBoxes++
			continue
		}
		box, ok := normalizedBoxToSourcePixels(item.Box, rec.SourceWidth, rec.SourceHeight)
		if !ok {
			out.InvalidBoxes++
			continue
		}
		out.Boxes = append(out.Boxes, box)
	}
	out.Count = len(out.Boxes)
	return out
}

func normalizedBoxToSourcePixels(b [4]float64, w, h int) ([4]float64, bool) {
	for _, v := range b {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return [4]float64{}, false
		}
	}
	if b[0] < 0 || b[1] < 0 || b[2] > 1 || b[3] > 1 || b[2] <= b[0] || b[3] <= b[1] {
		return [4]float64{}, false
	}
	box := [4]float64{b[0] * float64(w), b[1] * float64(h), b[2] * float64(w), b[3] * float64(h)}
	if box[2] <= box[0] || box[3] <= box[1] {
		return [4]float64{}, false
	}
	return box, true
}

func validateVLMPlacement(cfg wevisone.Config, info vlm.ExecutionInfo) error {
	if string(cfg.Policy) != "require_gpu" || !info.StrictEP || !info.CUDAInitialized ||
		info.Provider != "cuda" || info.VisionProvider != "cuda" || info.DecoderProvider != "cuda" || info.MaskProvider != "cpu" {
		return fmt.Errorf("VLM runtime placement is not the required strict require_gpu setup: policy=%s provider=%s vision=%s embed=%s decoder=%s mask=%s strict=%t cuda=%t",
			cfg.Policy, info.Provider, info.VisionProvider, info.EmbedProvider, info.DecoderProvider, info.MaskProvider, info.StrictEP, info.CUDAInitialized)
	}
	return nil
}

func sha256Hex(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

func round3(v float64) float64 {
	return math.Round(v*1000) / 1000
}

func msSince(t time.Time) float64 {
	return float64(time.Since(t).Nanoseconds()) / 1e6
}

func envDefault(key, fallback string) string {
	if v := strings.TrimSpace(os.Getenv(key)); v != "" {
		return v
	}
	return fallback
}
