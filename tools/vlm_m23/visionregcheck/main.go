// Command visionregcheck validates a Phase 23 YOLO vision regression report
// emitted by tools/vlm_m23/visionreg. It recomputes structural invariants from
// the report itself and fails closed on any missing or inconsistent case.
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
	expectedSchema = "m23-vision-regression-v1"
	expectedTool   = "tools/vlm_m23/visionreg"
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
	Name             string  `json:"name"`
	Package          string  `json:"package"`
	Task             string  `json:"task"`
	Mode             string  `json:"mode"`
	ModelPath        string  `json:"model_path"`
	ModelSHA256      string  `json:"model_sha256"`
	ModelBytes       int64   `json:"model_bytes"`
	InputSize        int     `json:"input_size"`
	DynamicBatch     bool    `json:"dynamic_batch"`
	Image            string  `json:"image"`
	ImageSHA256      string  `json:"image_sha256"`
	SourceWidth      int     `json:"source_width"`
	SourceHeight     int     `json:"source_height"`
	PreprocessSHA256 string  `json:"preprocess_sha256"`
	Predictions      int     `json:"predictions"`
	SegMasks         int     `json:"seg_masks"`
	MaskPixels       uint64  `json:"mask_pixels"`
	OutputSHA256     string  `json:"output_sha256"`
	PredictMS        float64 `json:"predict_ms"`
}

type expectedCase struct {
	pkg          string
	task         string
	modelSuffix  string
	inputSize    int
	dynamicBatch bool
	image        string
	sourceWidth  int
	sourceHeight int
}

var expectedCases = map[string]expectedCase{
	"yolov11_det_single":  {"vision/yolov11", "det", "models/yolo11/yolo11n.onnx", 640, false, "person.jpg", 1280, 720},
	"yolov11_seg_single":  {"vision/yolov11", "seg", "models/yolo11/yolo11n-seg.onnx", 640, false, "person.jpg", 1280, 720},
	"yolov11_obb_single":  {"vision/yolov11", "obb", "models/yolo11/yolo11n-obb.onnx", 1024, false, "ship.jpg", 963, 681},
	"yolov11_pose_single": {"vision/yolov11", "pose", "models/yolo11/yolo11n-pose.onnx", 640, false, "person.jpg", 1280, 720},
	"yolo26_det_single":   {"vision/yolo26", "det", "models/yolo26/yolo26n.onnx", 1280, true, "person.jpg", 1280, 720},
	"yolo26_seg_single":   {"vision/yolo26", "seg", "models/yolo26/yolo26n-seg.onnx", 1280, true, "person.jpg", 1280, 720},
	"yolo26_obb_single":   {"vision/yolo26", "obb", "models/yolo26/yolo26n-obb.onnx", 1280, true, "ship.jpg", 963, 681},
	"yolo26_pose_single":  {"vision/yolo26", "pose", "models/yolo26/yolo26n-pose.onnx", 1280, true, "person.jpg", 1280, 720},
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
	if len(rep.KnownLimitations) != 1 {
		return fmt.Errorf("known_limitations=%d entries (want 1 documented depth exclusion)", len(rep.KnownLimitations))
	}
	limJoined := strings.ToLower(strings.Join(rep.KnownLimitations, "\n"))
	for _, term := range []string{"depth-anything-3", "518x518", "518x336", "pure-go"} {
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
		if c.Package != want.pkg || c.Task != want.task || c.Mode != "single" {
			return fmt.Errorf("case %s package/task/mode=%s/%s/%s (want %s/%s/single)", c.Name, c.Package, c.Task, c.Mode, want.pkg, want.task)
		}
		if c.InputSize != want.inputSize || c.DynamicBatch != want.dynamicBatch {
			return fmt.Errorf("case %s input_size/dynamic_batch=%d/%v (want %d/%v)", c.Name, c.InputSize, c.DynamicBatch, want.inputSize, want.dynamicBatch)
		}
		normModel := strings.ReplaceAll(c.ModelPath, "\\", "/")
		if !strings.HasSuffix(normModel, want.modelSuffix) {
			return fmt.Errorf("case %s model_path=%q (want suffix %q)", c.Name, c.ModelPath, want.modelSuffix)
		}
		if !isHexSHA256(c.ModelSHA256) || !isHexSHA256(c.ImageSHA256) || !isHexSHA256(c.PreprocessSHA256) || !isHexSHA256(c.OutputSHA256) {
			return fmt.Errorf("case %s has malformed sha256 field", c.Name)
		}
		if c.ModelBytes < 1_000_000 {
			return fmt.Errorf("case %s model_bytes=%d (want >= 1000000)", c.Name, c.ModelBytes)
		}
		if c.Image != want.image {
			return fmt.Errorf("case %s image=%q (want %q)", c.Name, c.Image, want.image)
		}
		if c.SourceWidth != want.sourceWidth || c.SourceHeight != want.sourceHeight {
			return fmt.Errorf("case %s source dimensions=%dx%d (want %dx%d)", c.Name, c.SourceWidth, c.SourceHeight, want.sourceWidth, want.sourceHeight)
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
			return fmt.Errorf("case %s %s task has seg_masks=%d mask_pixels=%d (want 0/0)", c.Name, c.Task, c.SegMasks, c.MaskPixels)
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
