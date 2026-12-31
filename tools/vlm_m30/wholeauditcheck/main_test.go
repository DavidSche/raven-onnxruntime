package main

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/DavidSche/raven-onnxruntime/tools/vlm_m30/internal/wholeaudit"
)

type frozenFixture struct {
	report *wholeaudit.Report
	raw    []byte
	m27    *wholeaudit.SourceReport
	m29    *wholeaudit.SourceReport
	m27SHA string
	m29SHA string
}

func loadFrozenFixture(t *testing.T) frozenFixture {
	t.Helper()
	_, thisFile, _, ok := runtime.Caller(0)
	if !ok {
		t.Fatal("runtime.Caller failed")
	}
	root := filepath.Clean(filepath.Join(filepath.Dir(thisFile), "../../.."))
	reportPath := filepath.Join(root, defaultReportPath)
	m27Path := filepath.Join(root, defaultM27Path)
	m29Path := filepath.Join(root, defaultM29Path)
	report, raw, err := loadReport(reportPath)
	if err != nil {
		t.Fatalf("load frozen report: %v", err)
	}
	m27, m27Raw, err := wholeaudit.LoadSourceReport(m27Path)
	if err != nil {
		t.Fatalf("load frozen m27: %v", err)
	}
	m29, m29Raw, err := wholeaudit.LoadSourceReport(m29Path)
	if err != nil {
		t.Fatalf("load frozen m29: %v", err)
	}
	return frozenFixture{
		report: report,
		raw:    raw,
		m27:    m27,
		m29:    m29,
		m27SHA: sha256Hex(m27Raw),
		m29SHA: sha256Hex(m29Raw),
	}
}

func cloneReport(t *testing.T, r *wholeaudit.Report) *wholeaudit.Report {
	t.Helper()
	data, err := json.Marshal(r)
	if err != nil {
		t.Fatal(err)
	}
	var out wholeaudit.Report
	if err := json.Unmarshal(data, &out); err != nil {
		t.Fatal(err)
	}
	return &out
}

func TestFrozenReportPasses(t *testing.T) {
	f := loadFrozenFixture(t)
	if err := validateReport(f.report, f.m27, f.m29, f.m27SHA, f.m29SHA); err != nil {
		t.Fatalf("frozen report failed validation: %v", err)
	}
	if got := sha256Hex(f.raw); got != "9da93bcdd87c01f63431de133a0ea4555d36e7bba5c2de82b5c19739620f5ce2" {
		t.Fatalf("frozen report sha256=%s changed", got)
	}
	r := f.report
	if r.SchemaVersion != wholeaudit.SchemaVersion || r.Tool != wholeaudit.ToolName || r.Method != wholeaudit.MethodOfflineReplay {
		t.Fatalf("report identity schema=%q tool=%q method=%q", r.SchemaVersion, r.Tool, r.Method)
	}
	if r.ManifestSHA256 != wholeaudit.FrozenManifestSHA || r.Model.GraphContractVersion != "3" {
		t.Fatalf("report manifest=%s graph=%q", r.ManifestSHA256, r.Model.GraphContractVersion)
	}
	if len(r.Categories) != 5 {
		t.Fatalf("categories=%d want 5", len(r.Categories))
	}
	type headline struct {
		name                   string
		whole                  int
		defTP, defFP, defFN    int
		defF1, filtF1          float64
		filtTP, filtFP, filtFN int
		defExact, filtExact    int
		defMAE, filtMAE        float64
	}
	want := []headline{
		{"person", 4, 161, 55, 51, 0.7523364485981309, 0.7464788732394365, 159, 55, 53, 35, 34, 2.2872340425531914, 2.3085106382978724},
		{"car", 3, 25, 13, 11, 0.6756756756756757, 0.6756756756756757, 25, 13, 11, 6, 9, 4.095744680851064, 4.0638297872340425},
		{"bird", 1, 8, 4, 13, 0.4848484848484849, 0.4848484848484849, 8, 4, 13, 13, 14, 3.393617021276596, 3.382978723404255},
		{"donut", 0, 29, 40, 7, 0.5523809523809524, 0.5523809523809524, 29, 40, 7, 58, 58, 1.9042553191489362, 1.9042553191489362},
		{"book", 0, 3, 14, 20, 0.15, 0.15, 3, 14, 20, 4, 4, 4.617021276595745, 4.617021276595745},
	}
	totalWhole := 0
	for i, w := range want {
		c := r.Categories[i]
		totalWhole += len(c.WholeImageBoxes)
		if c.CategoryName != w.name || len(c.WholeImageBoxes) != w.whole {
			t.Fatalf("category[%d]=%s whole=%d want %s whole=%d", i, c.CategoryName, len(c.WholeImageBoxes), w.name, w.whole)
		}
		if c.Images != 94 || c.GTImages+c.EmptyGTImages != 94 {
			t.Fatalf("%s images=%d gt=%d empty=%d", w.name, c.Images, c.GTImages, c.EmptyGTImages)
		}
		d, fdet := c.Default.Detection, c.RejectWholeImageBoxes.Detection
		if d.TP != w.defTP || d.FP != w.defFP || d.FN != w.defFN || fdet.TP != w.filtTP || fdet.FP != w.filtFP || fdet.FN != w.filtFN {
			t.Fatalf("%s detection default=%d/%d/%d filtered=%d/%d/%d", w.name, d.TP, d.FP, d.FN, fdet.TP, fdet.FP, fdet.FN)
		}
		if math.Abs(d.F1-w.defF1) > 1e-9 || math.Abs(fdet.F1-w.filtF1) > 1e-9 {
			t.Fatalf("%s F1 default=%.12f filtered=%.12f", w.name, d.F1, fdet.F1)
		}
		dc, fc := c.Default.Count, c.RejectWholeImageBoxes.Count
		if dc.ExactImages != w.defExact || fc.ExactImages != w.filtExact {
			t.Fatalf("%s count exact default=%d filtered=%d", w.name, dc.ExactImages, fc.ExactImages)
		}
		if math.Abs(dc.MAE-w.defMAE) > 1e-9 || math.Abs(fc.MAE-w.filtMAE) > 1e-9 {
			t.Fatalf("%s count MAE default=%.12f filtered=%.12f", w.name, dc.MAE, fc.MAE)
		}
		if d.InvalidBoxes != 0 || fdet.InvalidBoxes != 0 || c.Default.Errors != 0 || c.RejectWholeImageBoxes.Errors != 0 {
			t.Fatalf("%s errors/invalid changed", w.name)
		}
	}
	if totalWhole != 8 {
		t.Fatalf("total whole boxes=%d want 8", totalWhole)
	}
	// Person whole-image boxes match giant GT boxes, so rejecting them lowers
	// recall/F1; empty-image count boxes for car/bird become exact zeros.
	person := r.Categories[0]
	if person.RejectWholeImageBoxes.Detection.F1 >= person.Default.Detection.F1 {
		t.Fatalf("person guard should not improve detection F1: default=%.9f reject=%.9f", person.Default.Detection.F1, person.RejectWholeImageBoxes.Detection.F1)
	}
	if !person.WholeImageBoxes[0].MatchesGTAtIOU || !person.WholeImageBoxes[1].MatchesGTAtIOU {
		t.Fatalf("person whole boxes should record matching giant GT: %+v", person.WholeImageBoxes[:2])
	}
	if r.Categories[1].WholeImageBoxes[0].GTCount != 0 || r.Categories[1].WholeImageBoxes[0].MatchesGTAtIOU {
		t.Fatalf("car empty-image whole box GT details=%+v", r.Categories[1].WholeImageBoxes[0])
	}
}

func TestValidateReportMutations(t *testing.T) {
	f := loadFrozenFixture(t)
	cases := []struct {
		name string
		mut  func(*wholeaudit.Report)
	}{
		{"schema", func(r *wholeaudit.Report) { r.SchemaVersion = "x" }},
		{"manifest sha", func(r *wholeaudit.Report) { r.ManifestSHA256 = strings.Repeat("c", 64) }},
		{"graph contract", func(r *wholeaudit.Report) { r.Model.GraphContractVersion = "2" }},
		{"method", func(r *wholeaudit.Report) { r.Method = "model_rerun" }},
		{"source sha", func(r *wholeaudit.Report) { r.Sources[0].SHA256 = strings.Repeat("d", 64) }},
		{"source schema", func(r *wholeaudit.Report) { r.Sources[1].SchemaVersion = "x" }},
		{"guard edge", func(r *wholeaudit.Report) { r.Guard.EdgeMargin = 0.01 }},
		{"categories count", func(r *wholeaudit.Report) { r.Categories = r.Categories[:4] }},
		{"category id", func(r *wholeaudit.Report) { r.Categories[1].CategoryID = 4 }},
		{"whole box file", func(r *wholeaudit.Report) { r.Categories[0].WholeImageBoxes[0].File = "other.jpg" }},
		{"whole box coverage", func(r *wholeaudit.Report) { r.Categories[0].WholeImageBoxes[0].Coverage = 0.5 }},
		{"whole box iou", func(r *wholeaudit.Report) { r.Categories[0].WholeImageBoxes[0].MaxGTIoU = 0 }},
		{"whole box match", func(r *wholeaudit.Report) { r.Categories[0].WholeImageBoxes[0].MatchesGTAtIOU = false }},
		{"default det drift", func(r *wholeaudit.Report) { r.Categories[0].Default.Detection.F1 = 0 }},
		{"reject det drift", func(r *wholeaudit.Report) { r.Categories[0].RejectWholeImageBoxes.Detection.PredictedBoxes-- }},
		{"count drift", func(r *wholeaudit.Report) { r.Categories[1].RejectWholeImageBoxes.Count.ExactImages = 6 }},
		{"bucket drift", func(r *wholeaudit.Report) { r.Categories[0].Default.CountByGTBucket[1].Images++ }},
		{"delta drift", func(r *wholeaudit.Report) { r.Categories[0].Delta.DetectionF1 = 0 }},
		{"whole task", func(r *wholeaudit.Report) { r.Categories[0].WholeImageBoxes[0].Task = "matting" }},
		{"limitations", func(r *wholeaudit.Report) { r.Limitations = nil }},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			r := cloneReport(t, f.report)
			tc.mut(r)
			if err := validateReport(r, f.m27, f.m29, f.m27SHA, f.m29SHA); err == nil {
				t.Fatalf("expected validateReport error for %s", tc.name)
			}
		})
	}
}

func TestValidateReportRejectsSourceMutation(t *testing.T) {
	f := loadFrozenFixture(t)
	f.m29.Categories[0].Records[0].Detection.InvalidBoxes++
	if err := validateReport(f.report, f.m27, f.m29, f.m27SHA, f.m29SHA); err == nil {
		t.Fatal("expected validation to fail when source records differ from frozen report")
	}
}

func TestValidateReportRejectsWrongSourceSHA(t *testing.T) {
	f := loadFrozenFixture(t)
	if err := validateReport(f.report, f.m27, f.m29, strings.Repeat("a", 64), f.m29SHA); err == nil {
		t.Fatal("expected validation to fail for wrong m27 source sha")
	}
	if err := validateReport(f.report, f.m27, f.m29, f.m27SHA, strings.Repeat("a", 64)); err == nil {
		t.Fatal("expected validation to fail for wrong m29 source sha")
	}
}

func TestLoadReportClosedSchema(t *testing.T) {
	f := loadFrozenFixture(t)
	dir := t.TempDir()
	var generic map[string]any
	if err := json.Unmarshal(f.raw, &generic); err != nil {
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
	if err := os.WriteFile(trailing, append(append([]byte(nil), f.raw...), []byte("{}")...), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, _, err := loadReport(trailing); err == nil || !strings.Contains(err.Error(), "trailing JSON value") {
		t.Fatalf("trailing JSON error=%v", err)
	}
}
