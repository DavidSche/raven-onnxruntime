// Command crossprofile runs a live, deterministic two-image cross-task
// profile (detection, count_box, segmentation, ocr) through the frozen
// WeVisOne-VL-2B fp16 artifact and emits the m31-cross-task-profile-v1 report
// validated by tools/vlm_m31/crossprofilecheck. It records unified timing
// fields, separates mask decoding latency, and captures ORT pre-optimization
// EP graph-assignment snapshots without modifying the manifest or model.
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
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/DavidSche/raven-onnxruntime/tools/vlm_m31/internal/crossprofile"
	"github.com/DavidSche/raven-onnxruntime/vision/vlm"
	"github.com/DavidSche/raven-onnxruntime/vision/vlm/eval"
	"github.com/DavidSche/raven-onnxruntime/vision/wevisone"
)

const (
	defaultVLMConfig   = "models/vlm/wevisone-vl-2b-onnx"
	defaultImagesDir   = "models/coco/val2017"
	defaultAnnotations = "models/coco/annotations/instances_val2017.json"
	defaultOut         = "tools/vlm_m31/out/cross_task_profile.json"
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
	ImageID    int64 `json:"image_id"`
	CategoryID int64 `json:"category_id"`
	IsCrowd    int   `json:"iscrowd"`
}

type cocoFile struct {
	Images      []cocoImage      `json:"images"`
	Annotations []cocoAnnotation `json:"annotations"`
}

type selectedImage struct {
	File          string
	Raw           []byte
	ImageSHA256   string
	ImageBytes    int
	SourceWidth   int
	SourceHeight  int
	GTPersonBoxes int
}

type selectedDataset struct {
	Dataset crossprofile.Dataset
	Images  []selectedImage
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
		maxWidth        = flag.Int("max-width", crossprofile.DefaultMaxWidth, "declared preprocessing max width")
		maxNewTokens    = flag.Int("max-new-tokens", crossprofile.DefaultMaxNew, "VLM max new tokens")
		seed            = flag.Int64("seed", crossprofile.DefaultSeed, "VLM sampling seed (temperature 0)")
	)
	flag.Parse()

	if *maxWidth <= 0 || *maxWidth > 1280 {
		fmt.Fprintf(os.Stderr, "crossprofile: invalid -max-width %d (want 1..1280)\n", *maxWidth)
		os.Exit(2)
	}
	if *maxNewTokens <= 0 {
		fmt.Fprintf(os.Stderr, "crossprofile: invalid -max-new-tokens %d\n", *maxNewTokens)
		os.Exit(2)
	}
	if *seed != crossprofile.DefaultSeed {
		fmt.Fprintf(os.Stderr, "crossprofile: -seed=%d is fixed by the m31 schema at %d\n", *seed, crossprofile.DefaultSeed)
		os.Exit(2)
	}

	sel, err := loadSelectedDataset(*imagesDir, *annPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "crossprofile: dataset: %v\n", err)
		os.Exit(1)
	}

	cfg := vlm.DefaultConfig()
	cfg.ModelDir = *modelDir
	if *ortLib != "" {
		cfg.OnnxRuntimeLibPath = *ortLib
	}
	cfg.Variant = *variant
	cfg.Policy = vlm.ExecutionPolicy(strings.ToLower(*policy))
	cfg.SkipFileHashVerify = *skipHash
	cfg.AllowUnverified = *allowUnverified
	if err := cfg.Validate(); err != nil {
		fmt.Fprintf(os.Stderr, "crossprofile: vlm config: %v\n", err)
		os.Exit(1)
	}
	base, err := vlm.NewWithEPDiagnostics(cfg)
	if err != nil {
		fmt.Fprintf(os.Stderr, "crossprofile: load VLM: %v\n", err)
		os.Exit(1)
	}
	eng := &wevisone.Engine{Engine: base}
	defer func() {
		if derr := eng.Destroy(); derr != nil {
			fmt.Fprintf(os.Stderr, "crossprofile: destroy VLM engine: %v\n", derr)
		}
	}()
	info := base.ModelInfo()
	execInfo := base.ExecutionInfo()
	if err := validateVLMPlacement(cfg, execInfo); err != nil {
		fmt.Fprintf(os.Stderr, "crossprofile: %v\n", err)
		os.Exit(1)
	}
	if execInfo.MaskDecodeChunkSize <= 0 {
		fmt.Fprintf(os.Stderr, "crossprofile: effective mask decode chunk size=%d invalid\n", execInfo.MaskDecodeChunkSize)
		os.Exit(1)
	}
	epStats := base.EPAssignmentStats()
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
		fmt.Fprintf(os.Stderr, "crossprofile: build envelope: %v\n", err)
		os.Exit(1)
	}

	ctx := context.Background()
	records := make([]crossprofile.RunRecord, 0, len(sel.Images)*len(crossprofile.Tasks))
	for i := range sel.Images {
		img := &sel.Images[i]
		for _, task := range crossprofile.Tasks {
			rec, err := runProfileTask(ctx, eng, img, task, *maxWidth, *maxNewTokens, *seed, execInfo.MaskDecodeChunkSize)
			if err != nil {
				fmt.Fprintf(os.Stderr, "crossprofile: %s/%s: %v\n", img.File, task, err)
				os.Exit(1)
			}
			records = append(records, rec)
			fmt.Fprintf(os.Stderr, "crossprofile: %s %s preprocess_ms=%.3f generate_ms=%.3f prefill_ms=%.3f decode_ms=%.3f mask_decode_ms=%.3f total_ms=%.3f\n",
				img.File, task, rec.PreprocessMS, rec.GenerateMS, rec.PrefillMS, rec.DecodeMS, rec.MaskDecodeMS, rec.TotalMS)
		}
	}

	report := &crossprofile.Report{
		ReportEnvelope: envelope,
		SchemaVersion:  crossprofile.SchemaVersion,
		Tool:           crossprofile.ToolName,
		Method:         crossprofile.Method,
		GeneratedAt:    time.Now().UTC().Format(time.RFC3339),
		Dataset:        sel.Dataset,
		Protocol: crossprofile.Protocol{
			Tasks:               append([]string(nil), crossprofile.Tasks...),
			Query:               crossprofile.QueryPerson,
			MaxNewTokens:        *maxNewTokens,
			MaxWidth:            *maxWidth,
			JPEGQuality:         crossprofile.DefaultJPEGQuality,
			Preprocess:          crossprofile.PreprocessContract,
			Temperature:         0,
			Seed:                *seed,
			PromptBuilder:       crossprofile.PromptBuilder,
			MaskDecodeChunkSize: execInfo.MaskDecodeChunkSize,
			MaskProtocol:        crossprofile.MaskProtocol,
			EPDiagnostics:       crossprofile.EPDiagnosticsContract(),
			TimingFields:        append([]string(nil), crossprofile.TimingFields...),
			TimingContract:      crossprofile.TimingContract,
		},
		EPAssignment: crossprofile.EPAssignment{
			Snapshot: crossprofile.EPAssignmentSnapshotMethod,
			Sessions: epStats,
		},
		Records: records,
		Summary: crossprofile.Summarize(records),
		Limitations: []string{
			"Live model run on a single Windows x64 host (NVIDIA RTX 4070 Ti) with the frozen fp16 strict-CUDA placement and the default CPU mask decoder; timings include host jitter and are single-run observations, not a throughput benchmark.",
			"Only two deterministic human-annotated COCO val2017 subset images are profiled (the first decodable image with 0 person boxes and the first with exactly 1 person box, sorted by file name); this is a smoke cross-task profile, not the full 5000-image COCO benchmark or official accuracy metrics.",
			"Each (image, task) is preprocessed and executed once with no separate warm-up or repeated cold/hot sampling; detection, count_box, and ocr do not decode masks and report mask_decode_ms=0.",
			"count_box is prompted through wevisone.BuildPrompt+Generate because manifest capabilities.tasks does not declare count_box; OCR is profiled for latency/parse consistency on the same subset images without claiming OCR accuracy.",
			"EP assignment is the ORT pre-optimization node snapshot for vision/embed/decoder sessions created via vlm.NewWithEPDiagnostics; the default CPU mask_decoder session does not record that snapshot and its placement is reported via ExecutionInfo.mask_provider=cpu.",
			"No model artifact, manifest, safety envelope, capability signature, or frozen prior report is modified; this report is bound to the existing frozen manifest SHA.",
		},
	}
	if err := crossprofile.ValidateBasic(report); err != nil {
		fmt.Fprintf(os.Stderr, "crossprofile: report basic validation: %v\n", err)
		os.Exit(1)
	}

	if err := os.MkdirAll(filepath.Dir(*outPath), 0o755); err != nil {
		fmt.Fprintf(os.Stderr, "crossprofile: mkdir out: %v\n", err)
		os.Exit(1)
	}
	data, err := json.MarshalIndent(report, "", " ")
	if err != nil {
		fmt.Fprintf(os.Stderr, "crossprofile: marshal report: %v\n", err)
		os.Exit(1)
	}
	if err := os.WriteFile(*outPath, append(data, '\n'), 0o644); err != nil {
		fmt.Fprintf(os.Stderr, "crossprofile: write report: %v\n", err)
		os.Exit(1)
	}
	fmt.Fprintf(os.Stderr, "crossprofile: wrote %s: images=%d records=%d tasks=%d mask_queries=%d\n",
		*outPath, len(sel.Images), len(records), len(crossprofile.Tasks), report.Summary[2].MaskQueriesTotal)
}

func loadSelectedDataset(imagesDir, annPath string) (*selectedDataset, error) {
	var out selectedDataset
	out.Dataset = crossprofile.Dataset{
		Name:             crossprofile.DatasetName,
		Source:           crossprofile.DatasetSource,
		ImageDir:         filepath.ToSlash(filepath.Clean(imagesDir)),
		AnnotationsPath:  filepath.ToSlash(filepath.Clean(annPath)),
		AnnotationFilter: crossprofile.AnnotationFilter,
		CategoryID:       cocoPersonCategory,
		CategoryName:     crossprofile.QueryPerson,
		SelectionRule:    crossprofile.SelectionRule,
		Images:           make([]crossprofile.DatasetImage, 0, 2),
	}
	dirEntries, err := os.ReadDir(imagesDir)
	if err != nil {
		return nil, fmt.Errorf("read images dir: %w", err)
	}
	files := make([]string, 0, len(dirEntries))
	for _, e := range dirEntries {
		if e.IsDir() {
			continue
		}
		ext := strings.ToLower(filepath.Ext(e.Name()))
		if ext == ".jpg" || ext == ".jpeg" || ext == ".png" {
			files = append(files, e.Name())
		}
	}
	sort.Strings(files)
	if len(files) == 0 {
		return nil, fmt.Errorf("no images in %s", imagesDir)
	}
	out.Dataset.StagedImages = len(files)

	rawAnn, err := os.ReadFile(annPath)
	if err != nil {
		return nil, fmt.Errorf("read annotations: %w", err)
	}
	out.Dataset.AnnotationsSHA256 = sha256Hex(rawAnn)
	var coco cocoFile
	if err := json.Unmarshal(rawAnn, &coco); err != nil {
		return nil, fmt.Errorf("decode annotations: %w", err)
	}
	imageByFile := make(map[string]cocoImage, len(coco.Images))
	for _, im := range coco.Images {
		imageByFile[im.FileName] = im
	}
	idToFile := make(map[int64]string, len(coco.Images))
	for file, im := range imageByFile {
		idToFile[im.ID] = file
	}
	gtCountByFile := make(map[string]int)
	for _, a := range coco.Annotations {
		if a.CategoryID != cocoPersonCategory || a.IsCrowd != 0 {
			continue
		}
		if file, ok := idToFile[a.ImageID]; ok {
			gtCountByFile[file]++
		}
	}

	var zero, one *selectedImage
	for _, file := range files {
		if zero != nil && one != nil {
			break
		}
		if _, ok := imageByFile[file]; !ok {
			return nil, fmt.Errorf("staged image %q is not in COCO images list", file)
		}
		count := gtCountByFile[file]
		if (count == 0 && zero != nil) || (count == 1 && one != nil) || (count != 0 && count != 1) {
			continue
		}
		raw, err := os.ReadFile(filepath.Join(imagesDir, file))
		if err != nil {
			return nil, fmt.Errorf("read staged image %s: %w", file, err)
		}
		src, _, err := image.Decode(bytes.NewReader(raw))
		if err != nil {
			// Deterministically skip truncated staged JPEGs that the pure-Go
			// decoder rejects, matching the Phase 27/28/29 exclusion policy.
			continue
		}
		b := src.Bounds()
		sel := selectedImage{
			File:          file,
			Raw:           raw,
			ImageSHA256:   sha256Hex(raw),
			ImageBytes:    len(raw),
			SourceWidth:   b.Dx(),
			SourceHeight:  b.Dy(),
			GTPersonBoxes: count,
		}
		if count == 0 {
			zero = &sel
		} else {
			one = &sel
		}
	}
	if zero == nil || one == nil {
		return nil, fmt.Errorf("could not select both GT=0 and GT=1 decodable person images (zero=%t one=%t)", zero != nil, one != nil)
	}
	for _, sel := range []*selectedImage{zero, one} {
		out.Images = append(out.Images, *sel)
		out.Dataset.Images = append(out.Dataset.Images, crossprofile.DatasetImage{
			File:          sel.File,
			ImageSHA256:   sel.ImageSHA256,
			ImageBytes:    sel.ImageBytes,
			SourceWidth:   sel.SourceWidth,
			SourceHeight:  sel.SourceHeight,
			GTPersonBoxes: sel.GTPersonBoxes,
		})
	}
	return &out, nil
}

func runProfileTask(ctx context.Context, eng *wevisone.Engine, img *selectedImage, task string, maxWidth, maxNewTokens int, seed int64, maskChunkSize int) (crossprofile.RunRecord, error) {
	query, ok := crossprofile.TaskQuery(task)
	if !ok {
		return crossprofile.RunRecord{}, fmt.Errorf("unknown task %q", task)
	}
	rec := crossprofile.RunRecord{
		Image:         img.File,
		ImageSHA256:   img.ImageSHA256,
		SourceWidth:   img.SourceWidth,
		SourceHeight:  img.SourceHeight,
		Task:          task,
		Query:         query,
		ResponseBytes: 0,
	}
	userPrompt, err := wevisone.BuildPrompt(task, wevisone.PromptOptions{Query: query})
	if err != nil {
		return rec, fmt.Errorf("build prompt: %w", err)
	}
	chatText, err := wevisone.BuildGenerationChatText(userPrompt, true)
	if err != nil {
		return rec, fmt.Errorf("build chat: %w", err)
	}

	tPre := time.Now()
	work, workW, workH, err := eval.PreprocessBenchImage(img.Raw, maxWidth)
	rec.PreprocessMS = crossprofile.Round3(msSince(tPre))
	if err != nil {
		return rec, fmt.Errorf("preprocess: %w", err)
	}
	rec.WorkWidth, rec.WorkHeight = workW, workH
	rec.Resized = workW != img.SourceWidth || workH != img.SourceHeight
	if workW*workH > runtimeEnvelopePx {
		return rec, fmt.Errorf("working pixels %d exceed runtime envelope %d", workW*workH, runtimeEnvelopePx)
	}

	genReq := vlm.Request{
		Prompt:       chatText,
		MaxNewTokens: maxNewTokens,
		Temperature:  0,
		Seed:         seed,
	}
	if task == "segmentation" {
		genReq.CollectObjectHidden = true
		genReq.CollectMaskFeatures = true
	}
	tGen := time.Now()
	rawGen, err := eng.Generate(ctx, work, genReq)
	rec.GenerateMS = crossprofile.Round3(msSince(tGen))
	if err != nil {
		return rec, fmt.Errorf("generate: %w", err)
	}
	if rawGen == nil {
		return rec, fmt.Errorf("generate returned nil result")
	}
	rec.PromptTokens = rawGen.Usage.PromptTokens
	rec.ImageTokens = rawGen.Usage.ImageTokens
	rec.GeneratedTokens = rawGen.Usage.GeneratedTokens
	rec.PrefillChunks = rawGen.Usage.PrefillChunks
	rec.PrefillMS = crossprofile.Round3(durationMS(rawGen.Usage.PrefillDuration))
	rec.DecodeMS = crossprofile.Round3(durationMS(rawGen.Usage.DecodeDuration))
	rec.UnaccountedMS = crossprofile.Round3(rec.GenerateMS - rec.PrefillMS - rec.DecodeMS)
	rec.FinishReason = string(rawGen.FinishReason)
	rec.ResponseSHA256 = sha256Hex([]byte(rawGen.Text))
	rec.ResponseBytes = len(rawGen.Text)
	items := wevisone.ParseTaskItems(rawGen.Text)
	rec.ParsedItems = len(items)
	for _, it := range items {
		switch it.ItemKind() {
		case "box":
			rec.ParsedBoxes++
		case "point":
			rec.ParsedPoints++
		}
	}

	if task == "segmentation" {
		segBoxes := wevisone.ParseSegBoxes(rawGen.Text)
		n := len(segBoxes)
		if len(rawGen.ObjectHiddens) < n {
			n = len(rawGen.ObjectHiddens)
		}
		if n > 0 {
			boxes := append([][4]float64(nil), segBoxes[:n]...)
			hiddens := append([]vlm.ObjectHidden(nil), rawGen.ObjectHiddens[:n]...)
			tMask := time.Now()
			masks, derr := eng.DecodeMasks(ctx, vlm.MaskDecodeInput{
				Image:            work,
				Boxes:            boxes,
				ObjectHiddens:    hiddens,
				PremergeFeatures: rawGen.PremergeFeatures,
			})
			rec.MaskDecodeMS = crossprofile.Round3(msSince(tMask))
			if derr != nil {
				return rec, fmt.Errorf("decode masks: %w", derr)
			}
			rec.MaskQueries = n
			rec.MaskChunks = (n + maskChunkSize - 1) / maskChunkSize
			rec.Masks = len(masks)
		}
	}
	rec.TotalMS = crossprofile.Round3(rec.PreprocessMS + rec.GenerateMS + rec.MaskDecodeMS)
	return rec, nil
}

func validateVLMPlacement(cfg vlm.Config, info vlm.ExecutionInfo) error {
	if string(cfg.Policy) != "require_gpu" || !info.StrictEP || !info.CUDAInitialized ||
		info.Provider != "cuda" || info.VisionProvider != "cuda" || info.DecoderProvider != "cuda" || info.MaskProvider != "cpu" {
		return fmt.Errorf("VLM runtime placement is not the required strict require_gpu setup: policy=%s provider=%s vision=%s embed=%s decoder=%s mask=%s strict=%t cuda=%t",
			cfg.Policy, info.Provider, info.VisionProvider, info.EmbedProvider, info.DecoderProvider, info.MaskProvider, info.StrictEP, info.CUDAInitialized)
	}
	return nil
}

func durationMS(d time.Duration) float64 {
	return float64(d.Nanoseconds()) / 1e6
}

func msSince(t time.Time) float64 {
	return float64(time.Since(t).Nanoseconds()) / 1e6
}

func sha256Hex(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

func envDefault(key, fallback string) string {
	if v := strings.TrimSpace(os.Getenv(key)); v != "" {
		return v
	}
	return fallback
}
