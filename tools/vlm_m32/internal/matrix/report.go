// Package matrix defines the closed schema, deterministic case catalog and
// validation contract for the Phase 32 YOLO/RF-DETR segmentation variant
// matrix. The runner fills a Report from live CPU inference; the pure-Go
// checker validates a frozen report without loading any model or ORT library.
package matrix

import (
	"fmt"
	"math"
	"strings"
	"time"
)

const (
	SchemaVersion      = "m32-vision-variant-matrix-v1"
	ToolName           = "tools/vlm_m32/variantmatrix"
	Method             = "live_cpu_inference_of_available_local_onnx_assets"
	PreprocessContract = "letterbox_with_default_preprocess_for_yolo11_yolo26; square_torch_bilinear_with_imagenet_preprocess_for_rfdetr_seg"
	Scope              = "yolo11_and_yolo26_five_tasks_x_five_sizes_plus_rfdetr_seg_seven_sizes"
	ClassificationTopK = 5
)

// Report is the frozen Phase 32 variant matrix artifact.
type Report struct {
	SchemaVersion      string   `json:"schema_version"`
	Tool               string   `json:"tool"`
	GeneratedAt        string   `json:"generated_at"`
	Method             string   `json:"method"`
	ModelsRoot         string   `json:"models_root"`
	ExamplesRoot       string   `json:"examples_root"`
	ORTLibrary         string   `json:"ort_library"`
	PreprocessContract string   `json:"preprocess_contract"`
	Scope              string   `json:"scope"`
	KnownLimitations   []string `json:"known_limitations"`
	Cases              []Case   `json:"cases"`
}

// Case is one live inference observation bound to one frozen ONNX asset and
// one frozen example image.
type Case struct {
	Name                string  `json:"name"`
	Package             string  `json:"package"`
	Task                string  `json:"task"`
	Family              string  `json:"family"`
	Variant             string  `json:"variant"`
	AssetScope          string  `json:"asset_scope"`
	ModelPath           string  `json:"model_path"`
	ModelSHA256         string  `json:"model_sha256"`
	ModelBytes          int64   `json:"model_bytes"`
	InputSize           int     `json:"input_size"`
	ConfiguredInputSize int     `json:"configured_input_size"`
	DynamicBatch        bool    `json:"dynamic_batch"`
	DynamicSpatial      bool    `json:"dynamic_spatial"`
	OnnxInputDims       []int64 `json:"onnx_input_dims"`
	ResizeMode          string  `json:"resize_mode"`
	Image               string  `json:"image"`
	ImageSHA256         string  `json:"image_sha256"`
	SourceWidth         int     `json:"source_width"`
	SourceHeight        int     `json:"source_height"`
	PreprocessSHA256    string  `json:"preprocess_sha256"`
	Predictions         int     `json:"predictions"`
	SegMasks            int     `json:"seg_masks"`
	MaskPixels          uint64  `json:"mask_pixels"`
	OutputSHA256        string  `json:"output_sha256"`
	PredictMS           float64 `json:"predict_ms"`
}

// ExpectedLimitations returns the exact documented limitation list frozen in
// the report. Keeping it exact makes omission or rewording a gate failure.
func ExpectedLimitations() []string {
	return []string{
		"CPU EP only: every case runs on CPUExecutionProvider (UseCuda=false) with the local ORT DLL; predict_ms is a single-run live observation, not a benchmark and not validated for reproducibility.",
		"models/yolo26n.onnx and models/yolo26/yolo26n-vehicle.onnx are byte-identical duplicates (SHA-256 f272a48d9f74741a6e6ad90a46d6088c8b0b10abdb223037fe85b64719512fbb) of models/yolo26/yolo26n.onnx; both are intentionally excluded from the matrix rather than presented as distinct variants.",
		"This report is a variant I/O and deterministic-output regression matrix, not an mAP/mask-quality evaluation and not a VLM task benchmark; no model weights, manifests, thresholds or VLM artifacts are modified.",
		"YOLO26 n/s/m/l inputs are dynamic and run at configured 1280 (cls 224); static yolo26x assets are auto-adapted to their ONNX static shapes (640 det/seg/pose, 1024 obb, 224 cls). Classification cases use top-5 logits on examples/test.png; boxes/masks/poses are not compared against ground truth.",
	}
}

// ExpectedCase describes one deterministic matrix slot.
type ExpectedCase struct {
	Name                string
	Package             string
	Task                string
	Family              string
	Variant             string
	AssetScope          string
	ModelRel            string
	Image               string
	SourceWidth         int
	SourceHeight        int
	InputSize           int
	ConfiguredInputSize int
	DynamicBatch        bool
	DynamicSpatial      bool
	ResizeMode          string
}

// ExpectedCases returns the frozen 57-case catalog in report order:
// YOLO11 (5 sizes x 5 tasks), YOLO26 (5 sizes x 5 tasks) and RF-DETR
// segmentation (7 sizes). Byte-identical duplicate ONNX assets are excluded.
func ExpectedCases() []ExpectedCase {
	const (
		yolo11Pkg = "vision/yolov11"
		yolo26Pkg = "vision/yolo26"
		rfdetrPkg = "vision/rfdetr"
	)
	imageDims := func(name string) (int, int) {
		switch name {
		case "test.png":
			return 800, 534
		case "person.jpg":
			return 1280, 720
		case "ship.jpg":
			return 963, 681
		default:
			panic("matrix: unknown frozen image " + name)
		}
	}
	out := make([]ExpectedCase, 0, 57)
	addYOLO := func(pkg, family, sz string) {
		sizes := []struct {
			task, suffix, image string
			inputSize           int
		}{
			{"det", "", "person.jpg", 640},
			{"seg", "-seg", "person.jpg", 640},
			{"cls", "-cls", "test.png", 224},
			{"pose", "-pose", "person.jpg", 640},
			{"obb", "-obb", "ship.jpg", 1024},
		}
		for _, s := range sizes {
			configured := s.inputSize
			effective := s.inputSize
			dynamicBatch, dynamicSpatial := false, false
			if family == "yolo26" {
				if s.task == "cls" {
					configured = 224
				} else {
					configured = 1280
				}
				if sz == "x" {
					effective = s.inputSize
				} else {
					effective = configured
					dynamicBatch, dynamicSpatial = true, true
				}
			}
			w, h := imageDims(s.image)
			out = append(out, ExpectedCase{
				Name:                yoloCaseName(family, s.task, sz),
				Package:             pkg,
				Task:                s.task,
				Family:              family,
				Variant:             sz,
				AssetScope:          "official_coco_80",
				ModelRel:            "models/" + family + "/" + family + sz + s.suffix + ".onnx",
				Image:               s.image,
				SourceWidth:         w,
				SourceHeight:        h,
				InputSize:           effective,
				ConfiguredInputSize: configured,
				DynamicBatch:        dynamicBatch,
				DynamicSpatial:      dynamicSpatial,
				ResizeMode:          "letterbox",
			})
		}
	}
	for _, sz := range []string{"n", "s", "m", "l", "x"} {
		addYOLO(yolo11Pkg, "yolo11", sz)
	}
	for _, sz := range []string{"n", "s", "m", "l", "x"} {
		addYOLO(yolo26Pkg, "yolo26", sz)
	}
	for _, r := range []struct {
		variant string
		size    int
	}{
		{"nano", 312},
		{"small", 384},
		{"medium", 432},
		{"preview", 432},
		{"large", 504},
		{"xlarge", 624},
		{"xxlarge", 768},
	} {
		w, h := imageDims("test.png")
		out = append(out, ExpectedCase{
			Name:                "rfdetr_seg_" + r.variant,
			Package:             rfdetrPkg,
			Task:                "seg",
			Family:              "rfdetr",
			Variant:             "seg-" + r.variant,
			AssetScope:          "official_rfdetr_seg",
			ModelRel:            "models/rfdetr/rf-detr-seg-" + r.variant + ".onnx",
			Image:               "test.png",
			SourceWidth:         w,
			SourceHeight:        h,
			InputSize:           r.size,
			ConfiguredInputSize: 0,
			DynamicBatch:        false,
			DynamicSpatial:      false,
			ResizeMode:          "torch_bilinear",
		})
	}
	return out
}

// ExpectedAssetSHA256 returns the frozen SHA-256 for a model path relative to
// the repository root (for example models/yolo11/yolo11n.onnx).
func ExpectedAssetSHA256(modelRel string) (string, bool) {
	h, ok := frozenModelSHA256[modelRel]
	return h, ok
}

// ExpectedImageSHA256 returns the frozen SHA-256 for an example image name.
func ExpectedImageSHA256(image string) (string, bool) {
	h, ok := frozenImageSHA256[image]
	return h, ok
}

func yoloCaseName(family, task, variant string) string {
	prefix := family
	if family == "yolo11" {
		prefix = "yolov11"
	}
	return prefix + "_" + task + "_" + variant
}

// ValidateBasic performs the full pure-Go self-consistency and frozen
// provenance validation of a Phase 32 report.
func ValidateBasic(rep *Report) error {
	if rep == nil {
		return fmt.Errorf("report is nil")
	}
	if rep.SchemaVersion != SchemaVersion {
		return fmt.Errorf("schema_version=%q (want %q)", rep.SchemaVersion, SchemaVersion)
	}
	if rep.Tool != ToolName {
		return fmt.Errorf("tool=%q (want %q)", rep.Tool, ToolName)
	}
	if rep.Method != Method {
		return fmt.Errorf("method=%q (want %q)", rep.Method, Method)
	}
	if _, err := time.Parse(time.RFC3339, rep.GeneratedAt); err != nil {
		return fmt.Errorf("generated_at=%q is not RFC3339: %v", rep.GeneratedAt, err)
	}
	if strings.TrimSpace(rep.ModelsRoot) == "" || strings.TrimSpace(rep.ExamplesRoot) == "" || strings.TrimSpace(rep.ORTLibrary) == "" {
		return fmt.Errorf("models_root/examples_root/ort_library must be non-empty")
	}
	if rep.PreprocessContract != PreprocessContract {
		return fmt.Errorf("preprocess_contract=%q (want %q)", rep.PreprocessContract, PreprocessContract)
	}
	if rep.Scope != Scope {
		return fmt.Errorf("scope=%q (want %q)", rep.Scope, Scope)
	}
	wantLim := ExpectedLimitations()
	if len(rep.KnownLimitations) != len(wantLim) {
		return fmt.Errorf("known_limitations=%d entries (want %d)", len(rep.KnownLimitations), len(wantLim))
	}
	for i := range wantLim {
		if rep.KnownLimitations[i] != wantLim[i] {
			return fmt.Errorf("known_limitations[%d] does not match the frozen wording", i)
		}
	}
	expected := ExpectedCases()
	if len(rep.Cases) != len(expected) {
		return fmt.Errorf("cases=%d (want %d)", len(rep.Cases), len(expected))
	}
	for i := range expected {
		e := expected[i]
		c := rep.Cases[i]
		if c.Name != e.Name {
			return fmt.Errorf("case[%d].name=%q (want %q)", i, c.Name, e.Name)
		}
		if c.Package != e.Package || c.Task != e.Task || c.Family != e.Family || c.Variant != e.Variant || c.AssetScope != e.AssetScope {
			return fmt.Errorf("case %s package/task/family/variant/asset_scope mismatch", c.Name)
		}
		if c.ModelPath != e.ModelRel {
			return fmt.Errorf("case %s model_path=%q (want %q)", c.Name, c.ModelPath, e.ModelRel)
		}
		wantModelSHA, ok := frozenModelSHA256[e.ModelRel]
		if !ok {
			return fmt.Errorf("case %s has no frozen model hash entry", c.Name)
		}
		if c.ModelSHA256 != wantModelSHA {
			return fmt.Errorf("case %s model_sha256=%s (want frozen %s)", c.Name, c.ModelSHA256, wantModelSHA)
		}
		if c.ModelBytes < 1_000_000 {
			return fmt.Errorf("case %s model_bytes=%d (want >= 1000000)", c.Name, c.ModelBytes)
		}
		if c.InputSize != e.InputSize || c.ConfiguredInputSize != e.ConfiguredInputSize {
			return fmt.Errorf("case %s input_size/configured=%d/%d (want %d/%d)", c.Name, c.InputSize, c.ConfiguredInputSize, e.InputSize, e.ConfiguredInputSize)
		}
		if c.DynamicBatch != e.DynamicBatch || c.DynamicSpatial != e.DynamicSpatial {
			return fmt.Errorf("case %s dynamic_batch/dynamic_spatial=%v/%v (want %v/%v)", c.Name, c.DynamicBatch, c.DynamicSpatial, e.DynamicBatch, e.DynamicSpatial)
		}
		if err := validateInputDims(c, e); err != nil {
			return err
		}
		if c.ResizeMode != e.ResizeMode {
			return fmt.Errorf("case %s resize_mode=%q (want %q)", c.Name, c.ResizeMode, e.ResizeMode)
		}
		if c.Image != e.Image {
			return fmt.Errorf("case %s image=%q (want %q)", c.Name, c.Image, e.Image)
		}
		wantImageSHA, ok := frozenImageSHA256[e.Image]
		if !ok {
			return fmt.Errorf("case %s has no frozen image hash entry", c.Name)
		}
		if c.ImageSHA256 != wantImageSHA {
			return fmt.Errorf("case %s image_sha256=%s (want frozen %s)", c.Name, c.ImageSHA256, wantImageSHA)
		}
		if c.SourceWidth != e.SourceWidth || c.SourceHeight != e.SourceHeight {
			return fmt.Errorf("case %s source dimensions=%dx%d (want %dx%d)", c.Name, c.SourceWidth, c.SourceHeight, e.SourceWidth, e.SourceHeight)
		}
		if !IsHexSHA256(c.PreprocessSHA256) || !IsHexSHA256(c.OutputSHA256) {
			return fmt.Errorf("case %s has malformed sha256 field", c.Name)
		}
		if err := validateCounts(c); err != nil {
			return err
		}
		if math.IsNaN(c.PredictMS) || math.IsInf(c.PredictMS, 0) || c.PredictMS < 0 {
			return fmt.Errorf("case %s predict_ms=%v (want finite >= 0)", c.Name, c.PredictMS)
		}
	}
	return nil
}

func validateInputDims(c Case, e ExpectedCase) error {
	if len(c.OnnxInputDims) != 4 {
		return fmt.Errorf("case %s onnx_input_dims=%v (want 4 dims)", c.Name, c.OnnxInputDims)
	}
	if c.OnnxInputDims[1] != 3 {
		return fmt.Errorf("case %s onnx_input_dims=%v (want channel dim 3)", c.Name, c.OnnxInputDims)
	}
	wantBatch := int64(1)
	if e.DynamicBatch {
		wantBatch = -1
	}
	if c.OnnxInputDims[0] != wantBatch {
		return fmt.Errorf("case %s onnx_input_dims[0]=%d (want %d)", c.Name, c.OnnxInputDims[0], wantBatch)
	}
	wantHW := int64(e.InputSize)
	if e.DynamicSpatial {
		wantHW = -1
	}
	if c.OnnxInputDims[2] != wantHW || c.OnnxInputDims[3] != wantHW {
		return fmt.Errorf("case %s onnx_input_dims=%v (want spatial %d)", c.Name, c.OnnxInputDims, wantHW)
	}
	return nil
}

func validateCounts(c Case) error {
	if c.Task == "cls" {
		if c.Predictions != ClassificationTopK {
			return fmt.Errorf("case %s predictions=%d (want top-%d)", c.Name, c.Predictions, ClassificationTopK)
		}
		if c.SegMasks != 0 || c.MaskPixels != 0 {
			return fmt.Errorf("case %s cls seg_masks/mask_pixels=%d/%d (want 0/0)", c.Name, c.SegMasks, c.MaskPixels)
		}
		return nil
	}
	if c.Predictions <= 0 {
		return fmt.Errorf("case %s predictions=%d (want > 0)", c.Name, c.Predictions)
	}
	if c.Task == "seg" {
		if c.SegMasks != c.Predictions || c.SegMasks <= 0 {
			return fmt.Errorf("case %s seg_masks=%d (want predictions=%d)", c.Name, c.SegMasks, c.Predictions)
		}
		if c.MaskPixels == 0 {
			return fmt.Errorf("case %s mask_pixels=0 (want > 0)", c.Name)
		}
		return nil
	}
	if c.SegMasks != 0 || c.MaskPixels != 0 {
		return fmt.Errorf("case %s non-seg seg_masks/mask_pixels=%d/%d (want 0/0)", c.Name, c.SegMasks, c.MaskPixels)
	}
	return nil
}

// IsHexSHA256 reports whether s is a lowercase 64-character hex digest.
func IsHexSHA256(s string) bool {
	if len(s) != 64 {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		if (c < '0' || c > '9') && (c < 'a' || c > 'f') {
			return false
		}
	}
	return true
}
