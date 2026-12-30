// Command visionregcheck validates a Phase 21 vision regression report emitted
// by tools/vlm_m21/visionreg. It recomputes structural and parity invariants
// from the report itself and fails closed on any missing or inconsistent case.
package main

import (
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"sort"
	"strings"
	"time"
)

const (
	expectedSchema = "m21-vision-regression-v1"
	expectedTool   = "tools/vlm_m21/visionreg"
)

type report struct {
	SchemaVersion    string       `json:"schema_version"`
	Tool             string       `json:"tool"`
	GeneratedAt      string       `json:"generated_at"`
	ModelsRoot       string       `json:"models_root"`
	ExamplesRoot     string       `json:"examples_root"`
	ORTLibrary       string       `json:"ort_library"`
	KnownLimitations []string     `json:"known_limitations"`
	Cases            []caseResult `json:"cases"`
}

type caseResult struct {
	Name                      string  `json:"name"`
	Package                   string  `json:"package"`
	Task                      string  `json:"task"`
	Mode                      string  `json:"mode"`
	ModelPath                 string  `json:"model_path"`
	ModelSHA256               string  `json:"model_sha256"`
	ModelBytes                int64   `json:"model_bytes"`
	InputSize                 int     `json:"input_size"`
	DynamicBatch              bool    `json:"dynamic_batch"`
	ResizeMode                string  `json:"resize_mode"`
	Image                     string  `json:"image"`
	ImageSHA256               string  `json:"image_sha256"`
	SourceWidth               int     `json:"source_width"`
	SourceHeight              int     `json:"source_height"`
	PreprocessSHA256          string  `json:"preprocess_sha256"`
	PreprocessReferenceSHA256 string  `json:"preprocess_reference_sha256"`
	Predictions               int     `json:"predictions"`
	SegMasks                  int     `json:"seg_masks"`
	MaskPixels                uint64  `json:"mask_pixels"`
	OutputSHA256              string  `json:"output_sha256"`
	PredictMS                 float64 `json:"predict_ms"`
	BatchSize                 int     `json:"batch_size"`
	BatchSingleParity         bool    `json:"batch_single_parity"`
	BatchMaxBoxDelta          int     `json:"batch_max_box_delta"`
	BatchMaxScoreDelta        float64 `json:"batch_max_score_delta"`
	BatchMaskMismatchFraction float64 `json:"batch_mask_mismatch_fraction"`
}

type expectedCase struct {
	pkg          string
	task         string
	mode         string
	modelSuffix  string
	inputSize    int
	dynamicBatch bool
	resizeMode   string
}

var expectedCases = map[string]expectedCase{
	"edgecrafter_det_single": {"vision/edgecrafter", "det", "single", "models/edgecrafter/ecdet_s.onnx", 640, true, "interpolation"},
	"edgecrafter_seg_single": {"vision/edgecrafter", "seg", "single", "models/edgecrafter/ecseg_s.onnx", 640, true, "interpolation"},
	"ltdetr_det_single":      {"vision/ltdetr", "det", "single", "models/ltdetr/dinov3_vits16-ltdetr-coco.onnx", 640, true, "interpolation"},
	"ltdetr_det_batch":       {"vision/ltdetr", "det", "batch", "models/ltdetr/dinov3_vits16-ltdetr-coco.onnx", 640, true, "interpolation"},
	"rfdetr_det_single":      {"vision/rfdetr", "det", "single", "models/rfdetr/rf-detr-nano.onnx", 384, false, "torch_bilinear"},
	"rfdetr_det_batch":       {"vision/rfdetr", "det", "batch", "models/rfdetr/rf-detr-nano.onnx", 384, false, "torch_bilinear"},
	"rfdetr_seg_single":      {"vision/rfdetr", "seg", "single", "models/rfdetr/rf-detr-seg-nano.onnx", 312, false, "torch_bilinear"},
	"dfine_det_single":       {"vision/dfine", "det", "single", "models/dfine/dfine_n_coco.onnx", 640, true, "interpolation"},
	"dfine_det_batch":        {"vision/dfine", "det", "batch", "models/dfine/dfine_n_coco.onnx", 640, true, "interpolation"},
	"dfine_segdet_single":    {"vision/dfine", "det", "single", "models/dfine_seg/dfine_s_1x3x640x640.onnx", 640, true, "interpolation"},
	"dfine_seg_single":       {"vision/dfine", "seg", "single", "models/dfine_seg/dfine_seg_s_1x3x640x640.onnx", 640, true, "interpolation"},
}

func main() {
	flag.Parse()
	args := flag.Args()
	if len(args) == 0 {
		fmt.Fprintln(os.Stderr, "usage: visionregcheck <report.json>...")
		os.Exit(2)
	}
	passed, failed := 0, 0
	for _, path := range args {
		data, err := os.ReadFile(path)
		if err != nil {
			fmt.Fprintf(os.Stderr, "visionregcheck: read %s: %v\n", path, err)
			os.Exit(2)
		}
		var rep report
		if err := json.Unmarshal(data, &rep); err != nil {
			fmt.Fprintf(os.Stderr, "visionregcheck: parse %s: %v\n", path, err)
			os.Exit(2)
		}
		if err := validateReport(&rep); err != nil {
			fmt.Printf("FAIL %s: %v\n", path, err)
			failed++
			continue
		}
		fmt.Printf("OK   %s schema=%s cases=%d\n", path, rep.SchemaVersion, len(rep.Cases))
		passed++
	}
	fmt.Printf("visionregcheck: validated %d report(s): passed=%d failed=%d\n", passed+failed, passed, failed)
	if failed > 0 {
		os.Exit(1)
	}
}

func validateReport(rep *report) error {
	if rep.SchemaVersion != expectedSchema {
		return fmt.Errorf("schema_version=%q (want %q)", rep.SchemaVersion, expectedSchema)
	}
	if rep.Tool != expectedTool {
		return fmt.Errorf("tool=%q (want %q)", rep.Tool, expectedTool)
	}
	if _, err := time.Parse(time.RFC3339, rep.GeneratedAt); err != nil {
		return fmt.Errorf("generated_at=%q is not RFC3339: %v", rep.GeneratedAt, err)
	}
	if strings.TrimSpace(rep.ModelsRoot) == "" || strings.TrimSpace(rep.ExamplesRoot) == "" || strings.TrimSpace(rep.ORTLibrary) == "" {
		return fmt.Errorf("models_root/examples_root/ort_library must be non-empty")
	}
	if len(rep.KnownLimitations) != 2 {
		return fmt.Errorf("known_limitations=%d entries (want 2 documented unsupported batch cases)", len(rep.KnownLimitations))
	}
	limJoined := strings.ToLower(strings.Join(rep.KnownLimitations, "\n"))
	for _, term := range []string{"edgecrafter", "gemm_input_reshape", "dfine_seg", "gatherelements"} {
		if !strings.Contains(limJoined, term) {
			return fmt.Errorf("known_limitations missing term %q", term)
		}
	}
	if len(rep.Cases) != len(expectedCases) {
		return fmt.Errorf("cases=%d (want %d)", len(rep.Cases), len(expectedCases))
	}
	seen := make(map[string]bool, len(rep.Cases))
	for i := range rep.Cases {
		c := &rep.Cases[i]
		want, ok := expectedCases[c.Name]
		if !ok {
			return fmt.Errorf("case[%d] unexpected name %q", i, c.Name)
		}
		if seen[c.Name] {
			return fmt.Errorf("case %q duplicated", c.Name)
		}
		seen[c.Name] = true
		if c.Package != want.pkg || c.Task != want.task || c.Mode != want.mode {
			return fmt.Errorf("case %s package/task/mode=%s/%s/%s (want %s/%s/%s)", c.Name, c.Package, c.Task, c.Mode, want.pkg, want.task, want.mode)
		}
		if c.InputSize != want.inputSize || c.DynamicBatch != want.dynamicBatch {
			return fmt.Errorf("case %s input_size/dynamic_batch=%d/%v (want %d/%v)", c.Name, c.InputSize, c.DynamicBatch, want.inputSize, want.dynamicBatch)
		}
		if c.ResizeMode != want.resizeMode {
			return fmt.Errorf("case %s resize_mode=%q (want %q)", c.Name, c.ResizeMode, want.resizeMode)
		}
		normModel := strings.ReplaceAll(c.ModelPath, "\\", "/")
		if !strings.HasSuffix(normModel, want.modelSuffix) {
			return fmt.Errorf("case %s model_path=%q (want suffix %q)", c.Name, c.ModelPath, want.modelSuffix)
		}
		if !isHexSHA256(c.ModelSHA256) || !isHexSHA256(c.ImageSHA256) || !isHexSHA256(c.PreprocessSHA256) || !isHexSHA256(c.PreprocessReferenceSHA256) || !isHexSHA256(c.OutputSHA256) {
			return fmt.Errorf("case %s has malformed sha256 field", c.Name)
		}
		if c.ModelBytes < 1_000_000 {
			return fmt.Errorf("case %s model_bytes=%d (want >= 1000000)", c.Name, c.ModelBytes)
		}
		if c.PreprocessSHA256 != c.PreprocessReferenceSHA256 {
			return fmt.Errorf("case %s preprocess_sha256 != preprocess_reference_sha256", c.Name)
		}
		if c.Image != "test.png" {
			return fmt.Errorf("case %s image=%q (want test.png)", c.Name, c.Image)
		}
		if c.SourceWidth <= 0 || c.SourceHeight <= 0 {
			return fmt.Errorf("case %s source dimensions invalid %dx%d", c.Name, c.SourceWidth, c.SourceHeight)
		}
		if c.Predictions <= 0 {
			return fmt.Errorf("case %s predictions=%d (want > 0)", c.Name, c.Predictions)
		}
		if c.PredictMS < 0 {
			return fmt.Errorf("case %s predict_ms=%v (want >= 0)", c.Name, c.PredictMS)
		}
		if c.Task == "seg" {
			if c.SegMasks != c.Predictions || c.SegMasks <= 0 {
				return fmt.Errorf("case %s seg_masks=%d (want predictions=%d)", c.Name, c.SegMasks, c.Predictions)
			}
			if c.MaskPixels == 0 {
				return fmt.Errorf("case %s mask_pixels=0 (want > 0)", c.Name)
			}
		} else if c.SegMasks != 0 || c.MaskPixels != 0 {
			return fmt.Errorf("case %s det task has seg_masks=%d mask_pixels=%d (want 0/0)", c.Name, c.SegMasks, c.MaskPixels)
		}
		if c.Mode == "batch" {
			if c.BatchSize != 2 {
				return fmt.Errorf("case %s batch_size=%d (want 2)", c.Name, c.BatchSize)
			}
			if !c.BatchSingleParity {
				return fmt.Errorf("case %s batch_single_parity=false", c.Name)
			}
			if c.BatchMaxBoxDelta < 0 || c.BatchMaxBoxDelta > 1 {
				return fmt.Errorf("case %s batch_max_box_delta=%d (want 0..1)", c.Name, c.BatchMaxBoxDelta)
			}
			if c.BatchMaxScoreDelta < 0 || c.BatchMaxScoreDelta > 1e-4 {
				return fmt.Errorf("case %s batch_max_score_delta=%v (want 0..1e-4)", c.Name, c.BatchMaxScoreDelta)
			}
			if c.BatchMaskMismatchFraction < 0 || c.BatchMaskMismatchFraction > 0.01 {
				return fmt.Errorf("case %s batch_mask_mismatch_fraction=%v (want 0..0.01)", c.Name, c.BatchMaskMismatchFraction)
			}
		} else if c.BatchSize != 0 || c.BatchSingleParity || c.BatchMaxBoxDelta != 0 || c.BatchMaxScoreDelta != 0 || c.BatchMaskMismatchFraction != 0 {
			return fmt.Errorf("case %s single mode carries batch fields", c.Name)
		}
	}
	missing := make([]string, 0)
	for name := range expectedCases {
		if !seen[name] {
			missing = append(missing, name)
		}
	}
	if len(missing) > 0 {
		sort.Strings(missing)
		return fmt.Errorf("missing cases: %s", strings.Join(missing, ", "))
	}
	return nil
}

func isHexSHA256(s string) bool {
	if len(s) != 64 {
		return false
	}
	_, err := hex.DecodeString(s)
	return err == nil
}
