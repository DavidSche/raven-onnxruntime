package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/DavidSche/raven-onnxruntime/tools/vlm_m32/internal/matrix"
)

const frozenReportSHA256 = "1b11783d839ce859f84f8ad0ee9940474e988eb44b297a0ea0f2fbcd5707faad"

func loadFrozenReport(t *testing.T) (*matrix.Report, []byte) {
	t.Helper()
	_, thisFile, _, ok := runtime.Caller(0)
	if !ok {
		t.Fatal("runtime.Caller failed")
	}
	root := filepath.Clean(filepath.Join(filepath.Dir(thisFile), "../../.."))
	report, raw, err := loadReport(filepath.Join(root, defaultReportPath))
	if err != nil {
		t.Fatalf("load frozen report: %v", err)
	}
	return report, raw
}

func cloneReport(t *testing.T, r *matrix.Report) *matrix.Report {
	t.Helper()
	data, err := json.Marshal(r)
	if err != nil {
		t.Fatal(err)
	}
	var out matrix.Report
	if err := json.Unmarshal(data, &out); err != nil {
		t.Fatal(err)
	}
	return &out
}

func TestFrozenReportPasses(t *testing.T) {
	report, raw := loadFrozenReport(t)
	if err := validateReport(report); err != nil {
		t.Fatalf("frozen report failed validation: %v", err)
	}
	if got := sha256Hex(raw); got != frozenReportSHA256 {
		t.Fatalf("frozen report sha256=%s changed", got)
	}
	if report.SchemaVersion != matrix.SchemaVersion || report.Tool != matrix.ToolName || report.Method != matrix.Method {
		t.Fatalf("report identity schema=%q tool=%q method=%q", report.SchemaVersion, report.Tool, report.Method)
	}
	if len(report.Cases) != 57 {
		t.Fatalf("cases=%d (want 57)", len(report.Cases))
	}
	index := make(map[string]matrix.Case, len(report.Cases))
	for i := range report.Cases {
		index[report.Cases[i].Name] = report.Cases[i]
	}
	if _, ok := index["yolo26_det_vehicle"]; ok {
		t.Fatal("duplicate yolo26 vehicle asset must not be reported as a distinct case")
	}
	if c := index["yolo26_det_x"]; c.DynamicBatch || c.DynamicSpatial || c.InputSize != 640 || c.ConfiguredInputSize != 1280 {
		t.Fatalf("static yolo26x det case=%+v", c)
	}
	if c := index["yolo26_det_n"]; !c.DynamicBatch || !c.DynamicSpatial || c.InputSize != 1280 {
		t.Fatalf("dynamic yolo26n det case=%+v", c)
	}
	if c := index["yolo26_obb_x"]; c.InputSize != 1024 || c.ConfiguredInputSize != 1280 {
		t.Fatalf("static yolo26x obb case=%+v", c)
	}
	if c := index["rfdetr_seg_xxlarge"]; c.InputSize != 768 || c.ConfiguredInputSize != 0 || c.ResizeMode != "torch_bilinear" {
		t.Fatalf("rfdetr seg xxlarge case=%+v", c)
	}
	if c := index["yolov11_cls_m"]; c.Predictions != matrix.ClassificationTopK || c.Image != "test.png" {
		t.Fatalf("yolov11 cls case=%+v", c)
	}
}

func TestValidateReportMutations(t *testing.T) {
	f, _ := loadFrozenReport(t)
	cases := []struct {
		name string
		mut  func(*matrix.Report)
	}{
		{"schema", func(r *matrix.Report) { r.SchemaVersion = "x" }},
		{"tool", func(r *matrix.Report) { r.Tool = "x" }},
		{"method", func(r *matrix.Report) { r.Method = "offline_replay" }},
		{"missing case", func(r *matrix.Report) { r.Cases = r.Cases[:len(r.Cases)-1] }},
		{"limitations", func(r *matrix.Report) { r.KnownLimitations[0] = "skipped" }},
		{"model sha", func(r *matrix.Report) { r.Cases[0].ModelSHA256 = strings.Repeat("0", 64) }},
		{"image sha", func(r *matrix.Report) { r.Cases[0].ImageSHA256 = strings.Repeat("0", 64) }},
		{"preprocess sha", func(r *matrix.Report) { r.Cases[0].PreprocessSHA256 = "bad" }},
		{"output sha", func(r *matrix.Report) { r.Cases[0].OutputSHA256 = "bad" }},
		{"dims", func(r *matrix.Report) { r.Cases[0].OnnxInputDims[2] = 1280 }},
		{"seg masks", func(r *matrix.Report) { r.Cases[1].SegMasks = 0 }},
		{"cls predictions", func(r *matrix.Report) { r.Cases[2].Predictions = 1 }},
		{"duplicate limitation missing", func(r *matrix.Report) {
			r.KnownLimitations[1] = "duplicate assets skipped"
		}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			r := cloneReport(t, f)
			tc.mut(r)
			if err := validateReport(r); err == nil {
				t.Fatalf("mutation %q accepted", tc.name)
			}
		})
	}
}

func TestLoadReportClosedSchema(t *testing.T) {
	dir := t.TempDir()
	unknown := filepath.Join(dir, "unknown.json")
	if err := os.WriteFile(unknown, []byte(`{"schema_version":"x","unknown_field":1}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, _, err := loadReport(unknown); err == nil || !strings.Contains(err.Error(), "unknown field") {
		t.Fatalf("unknown field error=%v", err)
	}
	trailing := filepath.Join(dir, "trailing.json")
	valid := "{}"
	if err := os.WriteFile(trailing, []byte(valid+"\n{}\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, _, err := loadReport(trailing); err == nil || !strings.Contains(err.Error(), "trailing JSON value") {
		t.Fatalf("trailing JSON error=%v", err)
	}
	_, raw := loadFrozenReport(t)
	okPath := filepath.Join(dir, "ok.json")
	if err := os.WriteFile(okPath, raw, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := run(okPath, frozenReportSHA256); err != nil {
		t.Fatalf("frozen report rejected by run: %v", err)
	}
	if err := run(okPath, strings.Repeat("0", 64)); err == nil {
		t.Fatal("wrong expected sha256 accepted")
	}
}
