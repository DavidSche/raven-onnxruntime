// Command cocoeval runs a reproducible human-annotated COCO validation subset
// evaluation for the WeVisOne-VL-2B detection and count_box protocols on the
// locally staged 96 COCO val2017 images (category person). It emits the
// m27-coco-person-val-v1 report validated by tools/vlm_m27/cocovalcheck.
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

	"github.com/DavidSche/raven-onnxruntime/tools/vlm_m27/internal/cocoresult"
	"github.com/DavidSche/raven-onnxruntime/vision/vlm"
	"github.com/DavidSche/raven-onnxruntime/vision/vlm/eval"
	"github.com/DavidSche/raven-onnxruntime/vision/wevisone"
)

const (
	defaultVLMConfig   = "models/vlm/wevisone-vl-2b-onnx"
	defaultImagesDir   = "models/coco/val2017"
	defaultAnnotations = "models/coco/annotations/instances_val2017.json"
	defaultOut         = "tools/vlm_m27/out/coco_person_val_staged96.json"
	cocoPersonCategory = 1
	runtimeEnvelopePx  = vlm.DefaultSafeMaxImagePixels
)

type cocoImage struct {
	ID       int64  `json:"id"`
	FileName string `json:"file_name"`
	Width    int    `json:"width"`
	Height   int    `json:"height"`
}

type cocoAnnotation struct {
	ImageID    int64      `json:"image_id"`
	CategoryID int64      `json:"category_id"`
	BBox       [4]float64 `json:"bbox"`
	IsCrowd    int        `json:"iscrowd"`
}

type cocoFile struct {
	Images      []cocoImage      `json:"images"`
	Annotations []cocoAnnotation `json:"annotations"`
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
		maxWidth        = flag.Int("max-width", cocoresult.DefaultMaxWidth, "declared preprocessing max width")
		maxNewTokens    = flag.Int("max-new-tokens", cocoresult.DefaultMaxNew, "VLM max new tokens")
		seed            = flag.Int64("seed", cocoresult.DefaultSeed, "VLM sampling seed (temperature 0)")
		limit           = flag.Int("limit", 0, "max selected images (0=all; deterministic sorted prefix)")
		progressEvery   = flag.Int("progress-every", 10, "progress print interval (0 disables)")
	)
	flag.Parse()

	if *maxWidth <= 0 || *maxWidth > 1280 {
		fmt.Fprintf(os.Stderr, "cocoeval: invalid -max-width %d (want 1..1280)\n", *maxWidth)
		os.Exit(2)
	}
	if *maxNewTokens <= 0 {
		fmt.Fprintf(os.Stderr, "cocoeval: invalid -max-new-tokens %d\n", *maxNewTokens)
		os.Exit(2)
	}
	if *limit < 0 {
		fmt.Fprintf(os.Stderr, "cocoeval: invalid -limit %d\n", *limit)
		os.Exit(2)
	}

	records, datasetInfo, err := loadCOCODataset(*imagesDir, *annPath, *limit)
	if err != nil {
		fmt.Fprintf(os.Stderr, "cocoeval: dataset: %v\n", err)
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
		fmt.Fprintf(os.Stderr, "cocoeval: vlm config: %v\n", err)
		os.Exit(1)
	}
	eng, err := wevisone.NewWeVisOneEngine(cfg)
	if err != nil {
		fmt.Fprintf(os.Stderr, "cocoeval: load VLM: %v\n", err)
		os.Exit(1)
	}
	defer func() {
		if derr := eng.Destroy(); derr != nil {
			fmt.Fprintf(os.Stderr, "cocoeval: destroy VLM engine: %v\n", derr)
		}
	}()
	info := eng.ModelInfo()
	execInfo := eng.ExecutionInfo()
	if err := validateVLMPlacement(cfg, execInfo); err != nil {
		fmt.Fprintf(os.Stderr, "cocoeval: %v\n", err)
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
		fmt.Fprintf(os.Stderr, "cocoeval: build envelope: %v\n", err)
		os.Exit(1)
	}

	ctx := context.Background()
	for i := range records {
		rec := &records[i]
		path := filepath.Join(*imagesDir, rec.File)
		raw, err := os.ReadFile(path)
		if err != nil {
			fmt.Fprintf(os.Stderr, "cocoeval: read %s: %v\n", rec.File, err)
			os.Exit(1)
		}
		rec.ImageSHA256 = sha256Hex(raw)
		rec.ImageBytes = len(raw)
		cfgImg, _, err := image.DecodeConfig(bytes.NewReader(raw))
		if err != nil {
			fmt.Fprintf(os.Stderr, "cocoeval: decode config %s: %v\n", rec.File, err)
			os.Exit(1)
		}
		rec.SourceWidth, rec.SourceHeight = cfgImg.Width, cfgImg.Height

		tPre := time.Now()
		work, workW, workH, err := eval.PreprocessBenchImage(raw, *maxWidth)
		rec.PreprocessMS = round3(msSince(tPre))
		if err != nil {
			fmt.Fprintf(os.Stderr, "cocoeval: preprocess %s: %v\n", rec.File, err)
			os.Exit(1)
		}
		rec.WorkWidth, rec.WorkHeight = workW, workH
		rec.Resized = workW != rec.SourceWidth || workH != rec.SourceHeight
		if workW*workH > runtimeEnvelopePx {
			fmt.Fprintf(os.Stderr, "cocoeval: %s working pixels %d exceed runtime envelope %d\n", rec.File, workW*workH, runtimeEnvelopePx)
			os.Exit(1)
		}

		rec.Detection = runDetection(ctx, eng, work, rec, *maxNewTokens, *seed)
		rec.Count = runCountBox(ctx, eng, work, rec, *maxNewTokens, *seed)
		if *progressEvery > 0 && (i+1)%*progressEvery == 0 {
			fmt.Fprintf(os.Stderr, "cocoeval: %d/%d %s\n", i+1, len(records), rec.File)
		}
	}
	// GTs were loaded before dimensions were known; records keep sorted pixel
	// boxes loaded by loadCOCODataset. Detection/count use the same boxes.

	report := &cocoresult.Report{
		ReportEnvelope: envelope,
		SchemaVersion:  cocoresult.SchemaVersion,
		Tool:           cocoresult.ToolName,
		GeneratedAt:    time.Now().UTC().Format(time.RFC3339),
		Dataset:        datasetInfo,
		Protocol: cocoresult.Protocol{
			Tasks:            []string{"detection", "count_box"},
			Query:            cocoresult.QueryPerson,
			MaxNewTokens:     *maxNewTokens,
			MaxWidth:         *maxWidth,
			JPEGQuality:      cocoresult.DefaultJPEGQuality,
			Preprocess:       "vision/vlm/eval.PreprocessBenchImage: only images wider than max_width are area-resized, then JPEG Q85 round-trip; runtime envelope max_image_pixels=1478656 must hold for every working image.",
			Temperature:      0,
			Seed:             *seed,
			BoxMatchIOU:      cocoresult.BoxMatchIOU,
			Matcher:          "eval.MatchPairsOpt (Hungarian max-cardinality max-IoU), PRF summed over images then computed",
			ResponseProtocol: "wevisone-native",
		},
		Records: records,
		Limitations: []string{
			fmt.Sprintf("Local COCO val2017 subset: %d staged images, %d decodable/evaluated (%d with person, %d empty, %d person instances), %d excluded as truncated JPEGs for the pure-Go decoder; this is a small human-annotated smoke evaluation, not the full 5000-image COCO val2017 benchmark.",
				datasetInfo.StagedImages, datasetInfo.Images, datasetInfo.GTImages, datasetInfo.EmptyGTImages, datasetInfo.GTPersons, len(datasetInfo.ExcludedImages)),
			"Only COCO category person (category_id=1, iscrowd=0) is evaluated. Masks, keypoints, other 79 categories, OCR, referring, counting-point, VQA and matting are not covered.",
			"Detection runs through the verified task API Engine.Detect. Count uses the official count_box prompt via BuildPrompt+Generate because manifest capabilities.tasks does not yet declare count_box.",
			"Count counts only valid normalized boxes; malformed responses (for example <point> instead of <box>) are preserved in invalid_boxes and contribute 0 to count.",
			"No model artifact, manifest safety envelope or capability signature is changed; the report is bound to the existing frozen manifest SHA.",
			"Single host/GPU runtime only (Windows x64, NVIDIA RTX 4070 Ti, fp16 strict CUDA placement, CPU mask provider).",
		},
	}
	report.Summary = cocoresult.Summarize(report.Records)
	if err := cocoresult.ValidateBasic(report); err != nil {
		fmt.Fprintf(os.Stderr, "cocoeval: report basic validation: %v\n", err)
		os.Exit(1)
	}

	if err := os.MkdirAll(filepath.Dir(*outPath), 0o755); err != nil {
		fmt.Fprintf(os.Stderr, "cocoeval: mkdir out: %v\n", err)
		os.Exit(1)
	}
	data, err := json.MarshalIndent(report, "", " ")
	if err != nil {
		fmt.Fprintf(os.Stderr, "cocoeval: marshal report: %v\n", err)
		os.Exit(1)
	}
	if err := os.WriteFile(*outPath, append(data, '\n'), 0o644); err != nil {
		fmt.Fprintf(os.Stderr, "cocoeval: write report: %v\n", err)
		os.Exit(1)
	}
	fmt.Fprintf(os.Stderr, "cocoeval: wrote %s: images=%d gt_persons=%d errors=%d detection P=%.4f R=%.4f F1=%.4f count_exact=%.4f count_mae=%.4f\n",
		*outPath, report.Summary.Images, report.Dataset.GTPersons, report.Summary.Errors,
		report.Summary.Detection.Precision, report.Summary.Detection.Recall, report.Summary.Detection.F1,
		report.Summary.Count.ExactRate, report.Summary.Count.MAE)
	if report.Summary.Errors > 0 {
		os.Exit(1)
	}
}

func loadCOCODataset(imagesDir, annPath string, limit int) ([]cocoresult.Record, cocoresult.DatasetInfo, error) {
	var info cocoresult.DatasetInfo
	info.Name = cocoresult.DatasetName
	info.Source = "COCO 2017 val instances annotations (human-annotated)"
	info.ImageDir = filepath.ToSlash(filepath.Clean(imagesDir))
	info.AnnotationsPath = filepath.ToSlash(filepath.Clean(annPath))
	info.AnnotationFilter = "category_id=1 and iscrowd=0"
	info.CategoryID = cocoPersonCategory
	info.CategoryName = cocoresult.QueryPerson
	info.ExcludedImages = make([]cocoresult.ExcludedImage, 0)

	entries, err := os.ReadDir(imagesDir)
	if err != nil {
		return nil, info, fmt.Errorf("read images dir: %w", err)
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
		return nil, info, fmt.Errorf("no images in %s", imagesDir)
	}
	if limit > 0 && limit < len(files) {
		files = files[:limit]
	}
	info.StagedImages = len(files)

	rawAnn, err := os.ReadFile(annPath)
	if err != nil {
		return nil, info, fmt.Errorf("read annotations: %w", err)
	}
	info.AnnotationsSHA256 = sha256Hex(rawAnn)
	var coco cocoFile
	if err := json.Unmarshal(rawAnn, &coco); err != nil {
		return nil, info, fmt.Errorf("decode annotations: %w", err)
	}
	imageByFile := make(map[string]cocoImage, len(coco.Images))
	for _, im := range coco.Images {
		imageByFile[im.FileName] = im
	}
	idToFile := make(map[int64]string, len(files))
	for _, f := range files {
		im, ok := imageByFile[f]
		if !ok {
			return nil, info, fmt.Errorf("staged image %q is not in COCO images list", f)
		}
		idToFile[im.ID] = f
	}
	gtByFile := make(map[string][][4]float64, len(files))
	for _, a := range coco.Annotations {
		if a.CategoryID != cocoPersonCategory || a.IsCrowd != 0 {
			continue
		}
		file, ok := idToFile[a.ImageID]
		if !ok {
			continue
		}
		if len(a.BBox) != 4 || a.BBox[2] <= 0 || a.BBox[3] <= 0 {
			return nil, info, fmt.Errorf("annotation for %s has invalid bbox %v", file, a.BBox)
		}
		box := [4]float64{a.BBox[0], a.BBox[1], a.BBox[0] + a.BBox[2], a.BBox[1] + a.BBox[3]}
		for _, v := range box {
			if math.IsNaN(v) || math.IsInf(v, 0) {
				return nil, info, fmt.Errorf("annotation for %s has non-finite bbox %v", file, box)
			}
		}
		gtByFile[file] = append(gtByFile[file], box)
	}

	records := make([]cocoresult.Record, 0, len(files))
	for _, f := range files {
		raw, err := os.ReadFile(filepath.Join(imagesDir, f))
		if err != nil {
			return nil, info, fmt.Errorf("read staged image %s: %w", f, err)
		}
		if _, _, err := image.Decode(bytes.NewReader(raw)); err != nil {
			info.ExcludedImages = append(info.ExcludedImages, cocoresult.ExcludedImage{
				File:   f,
				SHA256: sha256Hex(raw),
				Bytes:  len(raw),
				Reason: "Go image/jpeg decode failed (staged JPEG truncated): " + err.Error(),
			})
			continue
		}
		boxes := gtByFile[f]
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
		if len(boxes) > 0 {
			info.GTImages++
			info.GTPersons += len(boxes)
			if len(boxes) > info.MaxPersonsPerImage {
				info.MaxPersonsPerImage = len(boxes)
			}
		} else {
			info.EmptyGTImages++
		}
		// Boxes are later verified against source dimensions after decode.
		records = append(records, cocoresult.Record{
			File:      f,
			GTBoxes:   boxes,
			Detection: cocoresult.RunRecord{Boxes: make([][4]float64, 0)},
			Count:     cocoresult.RunRecord{Boxes: make([][4]float64, 0)},
		})
	}
	info.Images = len(records)
	return records, info, nil
}

func runDetection(ctx context.Context, eng *wevisone.Engine, work image.Image, rec *cocoresult.Record, maxNewTokens int, seed int64) cocoresult.RunRecord {
	out := cocoresult.RunRecord{Boxes: make([][4]float64, 0)}
	t0 := time.Now()
	res, err := eng.Detect(ctx, work, wevisone.TaskRequest{
		Query: cocoresult.QueryPerson,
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

func runCountBox(ctx context.Context, eng *wevisone.Engine, work image.Image, rec *cocoresult.Record, maxNewTokens int, seed int64) cocoresult.RunRecord {
	out := cocoresult.RunRecord{Boxes: make([][4]float64, 0)}
	t0 := time.Now()
	defer func() { out.DurationMS = round3(msSince(t0)) }()
	prompt, err := wevisone.BuildPrompt(string(wevisone.TaskCountBox), wevisone.PromptOptions{Query: cocoresult.QueryPerson})
	if err != nil {
		out.Error = "build prompt: " + err.Error()
		return out
	}
	chat, err := wevisone.BuildGenerationChatText(prompt, true)
	if err != nil {
		out.Error = "build chat: " + err.Error()
		return out
	}
	gen, err := eng.Generate(ctx, work, vlm.Request{
		Prompt:       chat,
		MaxNewTokens: maxNewTokens,
		Temperature:  0,
		Seed:         seed,
	})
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
