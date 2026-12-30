// Command visionregcheck validates a Phase 24 vision regression report emitted
// by tools/vlm_m24/visionreg. It recomputes structural and semantic invariants
// from the report itself and fails closed on any missing or inconsistent case.
package main

import (
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"sort"
	"strings"
	"time"
)

const (
	expectedSchema = "m24-vision-regression-v1"
	expectedTool   = "tools/vlm_m24/visionreg"
)

type modelFile struct {
	Role   string `json:"role"`
	Path   string `json:"path"`
	SHA256 string `json:"sha256"`
	Bytes  int64  `json:"bytes"`
}

type caseResult struct {
	Name             string      `json:"name"`
	Package          string      `json:"package"`
	Task             string      `json:"task"`
	Mode             string      `json:"mode"`
	ModelPath        string      `json:"model_path"`
	ModelFiles       []modelFile `json:"model_files"`
	Input            string      `json:"input"`
	InputSHA256      string      `json:"input_sha256"`
	SourceWidth      int         `json:"source_width"`
	SourceHeight     int         `json:"source_height"`
	OutputWidth      int         `json:"output_width"`
	OutputHeight     int         `json:"output_height"`
	DepthPixels      int         `json:"depth_pixels"`
	ConfidencePixels int         `json:"confidence_pixels"`
	MaskPixels       int         `json:"mask_pixels"`
	MaskNonzero      int         `json:"mask_nonzero"`
	Score            float64     `json:"score"`
	OutputSHA256     string      `json:"output_sha256"`
	RejectKind       string      `json:"reject_kind"`
	Error            string      `json:"error"`
	PredictMS        float64     `json:"predict_ms"`
}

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

type expectedModelFile struct {
	role     string
	suffix   string
	minBytes int64
}

type expectedCase struct {
	pkg          string
	task         string
	mode         string
	modelSuffix  string
	modelFiles   []expectedModelFile
	input        string
	sourceWidth  int
	sourceHeight int
	outputWidth  int
	outputHeight int
	rejectKind   string
	errorTerms   []string
}

var expectedCases = map[string]expectedCase{
	"da3_square_static_ok": {
		pkg: "vision/depth_anything3", task: "depth", mode: "ok",
		modelSuffix: "models/da3-small/da3-small_518x518.onnx",
		modelFiles:  []expectedModelFile{{"model", "models/da3-small/da3-small_518x518.onnx", 1_000_000}},
		input:       "generated_gradient_518x518",
		sourceWidth: 518, sourceHeight: 518, outputWidth: 518, outputHeight: 518,
	},
	"da3_nonsquare_rejected": {
		pkg: "vision/depth_anything3", task: "depth", mode: "rejected",
		modelSuffix: "models/da3-small/da3-small_518x518.onnx",
		modelFiles:  []expectedModelFile{{"model", "models/da3-small/da3-small_518x518.onnx", 1_000_000}},
		input:       "test.png", sourceWidth: 800, sourceHeight: 534,
		rejectKind: "static_input_mismatch",
		errorTerms: []string{"depth_anything3: static model input size mismatch", "518x518", "518x336", "aspect-preserving preprocessing cannot satisfy the static input contract"},
	},
	"sam2_person_point": {
		pkg: "vision/sam2", task: "segment", mode: "ok",
		modelSuffix: "models/sam2",
		modelFiles: []expectedModelFile{
			{"encoder", "models/sam2/vision_encoder.onnx", 100_000},
			{"decoder", "models/sam2/prompt_encoder_mask_decoder.onnx", 100_000},
		},
		input: "person.jpg", sourceWidth: 1280, sourceHeight: 720, outputWidth: 1280, outputHeight: 720,
	},
	"sam3_legacy_rejected": {
		pkg: "vision/sam3", task: "contract", mode: "rejected",
		modelSuffix: "models/sam3",
		modelFiles: []expectedModelFile{
			{"vision_encoder", "models/sam3/sam3_image_encoder.onnx", 1_000_000},
			{"text_encoder", "models/sam3/sam3_language_encoder.onnx", 1_000_000},
			{"decoder", "models/sam3/sam3_decoder.onnx", 1_000_000},
		},
		rejectKind: "graph_contract_mismatch",
		errorTerms: []string{"vision encoder model contract mismatch", "missing required input(s) [images]", "available inputs [image]"},
	},
	"sam31_person_box": {
		pkg: "vision/sam3", task: "segment", mode: "ok",
		modelSuffix: "models/sam31",
		modelFiles: []expectedModelFile{
			{"vision_encoder", "models/sam31/sam31_vision_encoder.onnx", 1_000_000},
			{"text_encoder", "models/sam31/sam31_text_encoder.onnx", 1_000_000},
			{"decoder", "models/sam31/sam31_decoder.onnx", 1_000_000},
		},
		input: "person.jpg", sourceWidth: 1280, sourceHeight: 720, outputWidth: 1280, outputHeight: 720,
	},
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
	if len(rep.KnownLimitations) != 3 {
		return fmt.Errorf("known_limitations=%d entries (want 3 documented limitations)", len(rep.KnownLimitations))
	}
	limJoined := strings.ToLower(strings.Join(rep.KnownLimitations, "\n"))
	for _, term := range []string{"efficientsam3", "depth-anything-3", "518x518", "models/sam3", "sam31"} {
		if !strings.Contains(limJoined, term) {
			return fmt.Errorf("known_limitations missing term %q", term)
		}
	}
	if len(rep.Cases) != len(expectedCases) {
		return fmt.Errorf("cases=%d (want %d)", len(rep.Cases), len(expectedCases))
	}
	seen := make(map[string]bool, len(rep.Cases))
	var sam2InputSHA, sam31InputSHA string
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
		if !strings.HasSuffix(normalizePath(c.ModelPath), want.modelSuffix) {
			return fmt.Errorf("case %s model_path=%q (want suffix %q)", c.Name, c.ModelPath, want.modelSuffix)
		}
		if err := validateModelFiles(c, want.modelFiles); err != nil {
			return fmt.Errorf("case %s %w", c.Name, err)
		}
		if c.PredictMS < 0 || math.IsNaN(c.PredictMS) || math.IsInf(c.PredictMS, 0) {
			return fmt.Errorf("case %s predict_ms=%v (want finite >= 0)", c.Name, c.PredictMS)
		}
		if c.Input != want.input {
			return fmt.Errorf("case %s input=%q (want %q)", c.Name, c.Input, want.input)
		}
		if want.input != "" {
			if !isHexSHA256(c.InputSHA256) {
				return fmt.Errorf("case %s input_sha256=%q malformed", c.Name, c.InputSHA256)
			}
		} else if c.InputSHA256 != "" {
			return fmt.Errorf("case %s input_sha256=%q (want empty)", c.Name, c.InputSHA256)
		}
		if c.Name == "sam2_person_point" {
			sam2InputSHA = c.InputSHA256
		}
		if c.Name == "sam31_person_box" {
			sam31InputSHA = c.InputSHA256
		}
		if c.SourceWidth != want.sourceWidth || c.SourceHeight != want.sourceHeight {
			return fmt.Errorf("case %s source dimensions=%dx%d (want %dx%d)", c.Name, c.SourceWidth, c.SourceHeight, want.sourceWidth, want.sourceHeight)
		}
		if want.mode == "rejected" {
			if err := validateRejected(c, want); err != nil {
				return fmt.Errorf("case %s %w", c.Name, err)
			}
			continue
		}
		if c.RejectKind != "" || c.Error != "" {
			return fmt.Errorf("case %s ok case has reject_kind=%q error=%q (want empty)", c.Name, c.RejectKind, c.Error)
		}
		if c.OutputWidth != want.outputWidth || c.OutputHeight != want.outputHeight {
			return fmt.Errorf("case %s output dimensions=%dx%d (want %dx%d)", c.Name, c.OutputWidth, c.OutputHeight, want.outputWidth, want.outputHeight)
		}
		if !isHexSHA256(c.OutputSHA256) {
			return fmt.Errorf("case %s output_sha256=%q malformed", c.Name, c.OutputSHA256)
		}
		switch want.task {
		case "depth":
			if c.DepthPixels != c.OutputWidth*c.OutputHeight || c.ConfidencePixels != c.OutputWidth*c.OutputHeight {
				return fmt.Errorf("case %s depth/confidence pixels=%d/%d (want %d/%d)", c.Name, c.DepthPixels, c.ConfidencePixels, c.OutputWidth*c.OutputHeight, c.OutputWidth*c.OutputHeight)
			}
			if c.MaskPixels != 0 || c.MaskNonzero != 0 || c.Score != 0 {
				return fmt.Errorf("case %s depth task has mask_pixels=%d mask_nonzero=%d score=%v (want 0/0/0)", c.Name, c.MaskPixels, c.MaskNonzero, c.Score)
			}
		case "segment":
			if c.MaskPixels != c.OutputWidth*c.OutputHeight {
				return fmt.Errorf("case %s mask_pixels=%d (want %d)", c.Name, c.MaskPixels, c.OutputWidth*c.OutputHeight)
			}
			if c.MaskNonzero <= 0 || c.MaskNonzero > c.MaskPixels {
				return fmt.Errorf("case %s mask_nonzero=%d (want 1..%d)", c.Name, c.MaskNonzero, c.MaskPixels)
			}
			if math.IsNaN(c.Score) || math.IsInf(c.Score, 0) || c.Score <= 0 {
				return fmt.Errorf("case %s score=%v (want finite > 0)", c.Name, c.Score)
			}
			if c.DepthPixels != 0 || c.ConfidencePixels != 0 {
				return fmt.Errorf("case %s segment task has depth/confidence pixels=%d/%d (want 0/0)", c.Name, c.DepthPixels, c.ConfidencePixels)
			}
		default:
			return fmt.Errorf("case %s unknown expected task %q", c.Name, want.task)
		}
	}
	if sam2InputSHA != "" && sam31InputSHA != "" && sam2InputSHA != sam31InputSHA {
		return fmt.Errorf("sam2/sam31 input_sha256 mismatch for shared person.jpg: %s != %s", sam2InputSHA, sam31InputSHA)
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

func validateModelFiles(c *caseResult, want []expectedModelFile) error {
	if len(c.ModelFiles) != len(want) {
		return fmt.Errorf("model_files=%d (want %d)", len(c.ModelFiles), len(want))
	}
	for i, wf := range want {
		got := c.ModelFiles[i]
		if got.Role != wf.role {
			return fmt.Errorf("model_files[%d].role=%q (want %q)", i, got.Role, wf.role)
		}
		if !strings.HasSuffix(normalizePath(got.Path), wf.suffix) {
			return fmt.Errorf("model_files[%d].path=%q (want suffix %q)", i, got.Path, wf.suffix)
		}
		if !isHexSHA256(got.SHA256) {
			return fmt.Errorf("model_files[%d].sha256=%q malformed", i, got.SHA256)
		}
		if got.Bytes < wf.minBytes {
			return fmt.Errorf("model_files[%d].bytes=%d (want >= %d)", i, got.Bytes, wf.minBytes)
		}
	}
	return nil
}

func validateRejected(c *caseResult, want expectedCase) error {
	if c.RejectKind != want.rejectKind {
		return fmt.Errorf("reject_kind=%q (want %q)", c.RejectKind, want.rejectKind)
	}
	if strings.TrimSpace(c.Error) == "" {
		return fmt.Errorf("rejected case error is empty")
	}
	for _, term := range want.errorTerms {
		if !strings.Contains(c.Error, term) {
			return fmt.Errorf("error %q missing term %q", c.Error, term)
		}
	}
	if c.OutputWidth != 0 || c.OutputHeight != 0 || c.DepthPixels != 0 || c.ConfidencePixels != 0 || c.MaskPixels != 0 || c.MaskNonzero != 0 || c.Score != 0 {
		return fmt.Errorf("rejected case has non-zero output fields (w=%d h=%d depth=%d conf=%d mask=%d nonzero=%d score=%v)", c.OutputWidth, c.OutputHeight, c.DepthPixels, c.ConfidencePixels, c.MaskPixels, c.MaskNonzero, c.Score)
	}
	if c.OutputSHA256 != "" {
		return fmt.Errorf("rejected case output_sha256=%q (want empty)", c.OutputSHA256)
	}
	return nil
}

func normalizePath(s string) string {
	return strings.ReplaceAll(s, "\\", "/")
}

func isHexSHA256(s string) bool {
	if len(s) != 64 {
		return false
	}
	_, err := hex.DecodeString(s)
	return err == nil
}
