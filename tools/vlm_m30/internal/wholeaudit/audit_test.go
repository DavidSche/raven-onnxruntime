package wholeaudit

import (
	"math"
	"strings"
	"testing"

	"github.com/DavidSche/raven-onnxruntime/vision/vlm/eval"
)

func testRecord(file string, gt [][4]float64, detBoxes, countBoxes [][4]float64) Record {
	return Record{
		File:         file,
		SourceWidth:  640,
		SourceHeight: 480,
		GTBoxes:      gt,
		Detection: RunRecord{
			InvalidBoxes: 1,
			Count:        len(detBoxes),
			Boxes:        detBoxes,
		},
		Count: RunRecord{
			Count: len(countBoxes),
			Boxes: countBoxes,
		},
	}
}

func syntheticEnvelope() eval.ReportEnvelope {
	return eval.ReportEnvelope{
		EnvelopeVersion: eval.ReportEnvelopeVersion,
		ManifestSHA256:  FrozenManifestSHA,
		Model: eval.ModelFingerprint{
			Family:               "wevisone-vl",
			Revision:             "2b",
			ArtifactID:           "wevisone-vl-2b-onnx",
			GraphContractVersion: "3",
		},
		RuntimeFingerprint: eval.RuntimeFingerprint{
			Policy:             "require_gpu",
			Variant:            "fp16",
			ActivationDType:    "float16",
			Provider:           "cuda",
			VisionProvider:     "cuda",
			EmbedProvider:      "cpu",
			DecoderProvider:    "cuda",
			MaskProvider:       "cpu",
			StrictEP:           true,
			CUDAInitialized:    true,
			ORTReportedVersion: "1.32.0",
		},
	}
}

func TestSummarizeGuardTradeoff(t *testing.T) {
	whole := [4]float64{0, 0, 640, 480}
	small := [4]float64{10, 10, 100, 100}
	records := []Record{
		testRecord("empty.jpg", nil, [][4]float64{whole}, [][4]float64{whole}),
		testRecord("nonempty.jpg", [][4]float64{small}, [][4]float64{small, whole}, [][4]float64{small}),
	}
	def := Summarize(records, false)
	filt := Summarize(records, true)

	if def.Detection.PredictedBoxes != 3 || def.Detection.TP != 1 || def.Detection.FP != 2 || def.Detection.FN != 0 {
		t.Fatalf("default detection=%+v", def.Detection)
	}
	if def.Detection.FalseAlarmImages != 1 || def.Detection.FalseAlarmRate != 1 || def.Detection.InvalidBoxes != 2 {
		t.Fatalf("default false alarm/invalid=%+v", def.Detection)
	}
	if def.Count.ExactImages != 1 || def.Count.ExactRate != 0.5 || def.Count.PredTotal != 2 || def.Count.MAE != 0.5 || def.Count.GTTotal != 1 {
		t.Fatalf("default count=%+v", def.Count)
	}

	if filt.Detection.PredictedBoxes != 1 || filt.Detection.TP != 1 || filt.Detection.FP != 0 || filt.Detection.FN != 0 {
		t.Fatalf("filtered detection=%+v", filt.Detection)
	}
	if filt.Detection.FalseAlarmImages != 0 || filt.Detection.MissedGTImages != 0 || filt.Detection.InvalidBoxes != 2 {
		t.Fatalf("filtered false alarm/invalid=%+v", filt.Detection)
	}
	if filt.Count.ExactImages != 2 || filt.Count.ExactRate != 1 || filt.Count.PredTotal != 1 || filt.Count.MAE != 0 {
		t.Fatalf("filtered count=%+v", filt.Count)
	}

	wholeBoxes := collectWholeBoxes(records)
	if len(wholeBoxes) != 3 {
		t.Fatalf("whole boxes=%d want 3 (%+v)", len(wholeBoxes), wholeBoxes)
	}
	if wholeBoxes[0].File != "empty.jpg" || wholeBoxes[0].Task != "detection" || wholeBoxes[1].Task != "count_box" {
		t.Fatalf("whole order=%+v", wholeBoxes)
	}
	if wholeBoxes[2].File != "nonempty.jpg" || wholeBoxes[2].Task != "detection" || wholeBoxes[2].FilteredRunCount != 1 || wholeBoxes[2].RunCount != 2 {
		t.Fatalf("nonempty whole=%+v", wholeBoxes[2])
	}
	if wholeBoxes[2].MatchesGTAtIOU || wholeBoxes[2].MaxGTIoU >= 0.5 {
		t.Fatalf("whole box unexpectedly matched small GT: %+v", wholeBoxes[2])
	}
	if math.Abs(wholeBoxes[0].Coverage-1) > 1e-12 || math.Abs(wholeBoxes[0].MaxEdgeInset) > 1e-12 {
		t.Fatalf("coverage/edge=%+v", wholeBoxes[0])
	}
}

func TestGuardBoundaryUsesWholeImagePredicate(t *testing.T) {
	// 640x480: x2=608 gives normalized 0.95 (edge margin violation), while
	// x2=627.2 is 0.98 and satisfies both edge margin and area coverage.
	if got := filterBoxes([][4]float64{{0, 0, 640, 480}}, 640, 480); len(got) != 0 {
		t.Fatalf("full frame box must be filtered, got %v", got)
	}
	if got := filterBoxes([][4]float64{{0, 0, 608, 480}}, 640, 480); len(got) != 1 {
		t.Fatalf("0.95 width must fail edge margin, got filtered=%v", got)
	}
	if got := filterBoxes([][4]float64{{0, 0, 627.2, 480}}, 640, 480); len(got) != 0 {
		t.Fatalf("0.98 width full height must be filtered, got %v", got)
	}
}

func syntheticSources() (*SourceReport, *SourceReport) {
	env := syntheticEnvelope()
	small := [4]float64{10, 10, 100, 100}
	whole := [4]float64{0, 0, 640, 480}
	rec := testRecord("img.jpg", [][4]float64{small}, [][4]float64{small}, [][4]float64{whole})
	m27 := &SourceReport{
		ReportEnvelope: env,
		SchemaVersion:  SourceM27Schema,
		Tool:           SourceM27Tool,
		GeneratedAt:    "2026-12-31T00:00:00Z",
		Records:        []Record{rec},
	}
	cats := make([]SourceCategory, 0, 4)
	for _, c := range []struct {
		id   int
		name string
	}{{3, "car"}, {16, "bird"}, {60, "donut"}, {84, "book"}} {
		cats = append(cats, SourceCategory{CategoryID: c.id, CategoryName: c.name, Records: []Record{rec}})
	}
	m29 := &SourceReport{
		ReportEnvelope: env,
		SchemaVersion:  SourceM29Schema,
		Tool:           SourceM29Tool,
		GeneratedAt:    "2026-12-31T00:00:01Z",
		Categories:     cats,
	}
	return m27, m29
}

func TestBuildValidateAndCompare(t *testing.T) {
	m27, m29 := syntheticSources()
	report := Build(syntheticEnvelope(), m27, m29, SourceM27SHA256, SourceM29SHA256, "2026-12-31T01:00:00Z")
	if report == nil {
		t.Fatal("Build returned nil")
	}
	if err := ValidateBasic(report); err != nil {
		t.Fatalf("ValidateBasic: %v", err)
	}
	if err := CompareToSources(report, m27, m29); err != nil {
		t.Fatalf("CompareToSources: %v", err)
	}
	// Every category carries the single whole-image count box in this fixture.
	for i := range report.Categories {
		c := report.Categories[i]
		if len(c.WholeImageBoxes) != 1 || c.WholeImageBoxes[0].Task != "count_box" || c.WholeImageBoxes[0].GTCount != 1 {
			t.Fatalf("category %s whole boxes=%+v", c.CategoryName, c.WholeImageBoxes)
		}
		if c.Default.Count.PredTotal != 1 || c.RejectWholeImageBoxes.Count.PredTotal != 0 || c.Delta.CountPredTotal != -1 {
			t.Fatalf("category %s count metrics default=%+v filtered=%+v delta=%+v", c.CategoryName, c.Default.Count, c.RejectWholeImageBoxes.Count, c.Delta)
		}
	}
}

func TestValidateBasicMutations(t *testing.T) {
	m27, m29 := syntheticSources()
	cases := []struct {
		name string
		mut  func(*Report)
	}{
		{"schema", func(r *Report) { r.SchemaVersion = "x" }},
		{"manifest", func(r *Report) { r.ManifestSHA256 = strings.Repeat("a", 64) }},
		{"method", func(r *Report) { r.Method = "model_rerun" }},
		{"source sha", func(r *Report) { r.Sources[0].SHA256 = strings.Repeat("b", 64) }},
		{"guard coverage", func(r *Report) { r.Guard.MinCoverage = 0.9 }},
		{"category name", func(r *Report) { r.Categories[1].CategoryName = "zebra" }},
		{"category order", func(r *Report) { r.Categories[1], r.Categories[2] = r.Categories[2], r.Categories[1] }},
		{"whole nil", func(r *Report) { r.Categories[0].WholeImageBoxes = nil }},
		{"predicted invariant", func(r *Report) { r.Categories[0].RejectWholeImageBoxes.Detection.PredictedBoxes++ }},
		{"count invariant", func(r *Report) { r.Categories[0].RejectWholeImageBoxes.Count.PredTotal++ }},
		{"unknown task", func(r *Report) { r.Categories[0].WholeImageBoxes[0].Task = "matting" }},
		{"limitations", func(r *Report) { r.Limitations = nil }},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			r := Build(syntheticEnvelope(), m27, m29, SourceM27SHA256, SourceM29SHA256, "2026-12-31T01:00:00Z")
			tc.mut(r)
			if err := ValidateBasic(r); err == nil {
				t.Fatalf("expected ValidateBasic error for %s", tc.name)
			}
		})
	}
}
