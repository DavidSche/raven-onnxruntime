package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/DavidSche/raven-onnxruntime/tools/vlm_m31/internal/crossprofile"
)

const frozenReportSHA256 = "6b8609dd65a11c609f0900f88b68a8d3a2e526d0355a91831329d315f9ee1e55"

func loadFrozenReport(t *testing.T) (*crossprofile.Report, []byte) {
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

func cloneReport(t *testing.T, r *crossprofile.Report) *crossprofile.Report {
	t.Helper()
	data, err := json.Marshal(r)
	if err != nil {
		t.Fatal(err)
	}
	var out crossprofile.Report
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
	if report.SchemaVersion != crossprofile.SchemaVersion || report.Tool != crossprofile.ToolName || report.Method != crossprofile.Method {
		t.Fatalf("report identity schema=%q tool=%q method=%q", report.SchemaVersion, report.Tool, report.Method)
	}
	if report.ManifestSHA256 != crossprofile.FrozenManifestSHA256 || report.Model.GraphContractVersion != "3" {
		t.Fatalf("report manifest=%s graph=%q", report.ManifestSHA256, report.Model.GraphContractVersion)
	}
	if len(report.Dataset.Images) != 2 || len(report.Records) != 8 || len(report.Summary) != 4 {
		t.Fatalf("report shape images=%d records=%d summary=%d", len(report.Dataset.Images), len(report.Records), len(report.Summary))
	}
	if report.Dataset.StagedImages != 96 {
		t.Fatalf("staged images=%d want 96", report.Dataset.StagedImages)
	}
	for i, img := range report.Dataset.Images {
		if img.GTPersonBoxes != i {
			t.Fatalf("dataset.images[%d].gt_person_boxes=%d want %d", i, img.GTPersonBoxes, i)
		}
		if img.ImageBytes <= 0 || img.SourceWidth <= 0 || img.SourceHeight <= 0 {
			t.Fatalf("dataset.images[%d] invalid dimensions/bytes: %+v", i, img)
		}
	}
	for i := range report.Summary {
		s := report.Summary[i]
		if s.Task != crossprofile.Tasks[i] || s.Runs != 2 || s.Errors != 0 {
			t.Fatalf("summary[%d]=%+v", i, s)
		}
	}
	if report.Summary[2].MaskQueriesTotal != 1 || report.Summary[2].MasksTotal != 1 || report.Summary[2].MaskDecodeMSTotal <= 0 {
		t.Fatalf("segmentation mask summary=%+v", report.Summary[2])
	}
	for _, idx := range []int{0, 1, 3, 4, 5, 7} {
		if report.Records[idx].MaskQueries != 0 || report.Records[idx].MaskDecodeMS != 0 {
			t.Fatalf("non-mask record[%d] mask fields=%+v", idx, report.Records[idx])
		}
	}
	if report.Records[2].Task != "segmentation" || report.Records[2].MaskQueries != 0 || report.Records[2].MaskDecodeMS != 0 {
		t.Fatalf("empty-GT segmentation record[2]=%+v", report.Records[2])
	}
	if report.Records[6].Task != "segmentation" || report.Records[6].MaskQueries != 1 || report.Records[6].Masks != 1 || report.Records[6].MaskDecodeMS <= 0 {
		t.Fatalf("single-GT segmentation record[6]=%+v", report.Records[6])
	}
	if report.EPAssignment.Sessions["decoder"].TotalNodes != crossprofile.ExpectedDecoderNodes ||
		report.EPAssignment.Sessions["vision"].TotalNodes != crossprofile.ExpectedVisionNodes ||
		report.EPAssignment.Sessions["embed"].TotalNodes != crossprofile.ExpectedEmbedNodes {
		t.Fatalf("ep totals mismatch: %+v", report.EPAssignment.Sessions)
	}
	mask := report.EPAssignment.Sessions["mask_decoder"]
	if mask.Recorded || mask.TotalNodes != 0 || report.RuntimeFingerprint.MaskProvider != "cpu" {
		t.Fatalf("mask session=%+v runtime mask=%s", mask, report.RuntimeFingerprint.MaskProvider)
	}
}

func TestValidateReportMutations(t *testing.T) {
	f, _ := loadFrozenReport(t)
	cases := []struct {
		name string
		mut  func(*crossprofile.Report)
	}{
		{"schema", func(r *crossprofile.Report) { r.SchemaVersion = "x" }},
		{"tool", func(r *crossprofile.Report) { r.Tool = "x" }},
		{"method", func(r *crossprofile.Report) { r.Method = "offline_replay" }},
		{"manifest sha", func(r *crossprofile.Report) { r.ManifestSHA256 = strings.Repeat("c", 64) }},
		{"graph contract", func(r *crossprofile.Report) { r.Model.GraphContractVersion = "2" }},
		{"runtime variant", func(r *crossprofile.Report) { r.RuntimeFingerprint.Variant = "fp32" }},
		{"runtime mask provider", func(r *crossprofile.Report) { r.RuntimeFingerprint.MaskProvider = "cuda" }},
		{"dataset images", func(r *crossprofile.Report) { r.Dataset.Images = r.Dataset.Images[:1] }},
		{"dataset gt", func(r *crossprofile.Report) { r.Dataset.Images[1].GTPersonBoxes = 0 }},
		{"dataset annotations sha", func(r *crossprofile.Report) { r.Dataset.AnnotationsSHA256 = strings.Repeat("0", 64) }},
		{"protocol tasks", func(r *crossprofile.Report) { r.Protocol.Tasks = r.Protocol.Tasks[:3] }},
		{"protocol mask chunk", func(r *crossprofile.Report) { r.Protocol.MaskDecodeChunkSize = 0 }},
		{"protocol query", func(r *crossprofile.Report) { r.Protocol.Query = "car" }},
		{"records len", func(r *crossprofile.Report) { r.Records = r.Records[:7] }},
		{"record image", func(r *crossprofile.Report) { r.Records[0].Image = "other.jpg" }},
		{"record task", func(r *crossprofile.Report) { r.Records[0].Task = "ocr" }},
		{"record error", func(r *crossprofile.Report) { r.Records[0].Error = "boom" }},
		{"record total drift", func(r *crossprofile.Report) { r.Records[0].TotalMS += 0.001 }},
		{"record unaccounted drift", func(r *crossprofile.Report) { r.Records[0].UnaccountedMS += 0.001 }},
		{"record nonmask mask", func(r *crossprofile.Report) { r.Records[0].MaskDecodeMS = 1 }},
		{"record seg masks", func(r *crossprofile.Report) { r.Records[6].Masks = 0 }},
		{"record seg chunks", func(r *crossprofile.Report) { r.Records[6].MaskChunks = 2 }},
		{"summary drift", func(r *crossprofile.Report) { r.Summary[0].TotalMSTotal += 0.001 }},
		{"summary runs", func(r *crossprofile.Report) { r.Summary[0].Runs = 1 }},
		{"ep total", func(r *crossprofile.Report) {
			st := r.EPAssignment.Sessions["decoder"]
			st.TotalNodes--
			r.EPAssignment.Sessions["decoder"] = st
		}},
		{"ep mask recorded", func(r *crossprofile.Report) {
			st := r.EPAssignment.Sessions["mask_decoder"]
			st.Recorded = true
			r.EPAssignment.Sessions["mask_decoder"] = st
		}},
		{"limitations", func(r *crossprofile.Report) { r.Limitations = nil }},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			r := cloneReport(t, f)
			tc.mut(r)
			if err := validateReport(r); err == nil {
				t.Fatalf("expected validateReport error for %s", tc.name)
			}
		})
	}
}

func TestLoadReportClosedSchema(t *testing.T) {
	_, raw := loadFrozenReport(t)
	dir := t.TempDir()
	var generic map[string]any
	if err := json.Unmarshal(raw, &generic); err != nil {
		t.Fatal(err)
	}
	generic["unknown_field"] = true
	unknownData, err := json.Marshal(generic)
	if err != nil {
		t.Fatal(err)
	}
	unknown := filepath.Join(dir, "unknown.json")
	if err := os.WriteFile(unknown, unknownData, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, _, err := loadReport(unknown); err == nil {
		t.Fatal("expected unknown field error")
	}

	trailing := filepath.Join(dir, "trailing.json")
	if err := os.WriteFile(trailing, append(append([]byte(nil), raw...), []byte("{}")...), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, _, err := loadReport(trailing); err == nil || !strings.Contains(err.Error(), "trailing JSON value") {
		t.Fatalf("trailing JSON error=%v", err)
	}
}
