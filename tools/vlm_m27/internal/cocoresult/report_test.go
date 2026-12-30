package cocoresult

import (
	"strings"
	"testing"

	"github.com/DavidSche/raven-onnxruntime/vision/vlm/eval"
)

func TestSummarizeExactMath(t *testing.T) {
	records := []Record{
		{
			File:      "a.jpg",
			GTBoxes:   [][4]float64{{0, 0, 10, 10}, {20, 20, 30, 30}},
			Detection: RunRecord{Boxes: [][4]float64{{0, 0, 10, 10}, {40, 40, 50, 50}}},
			Count:     RunRecord{Count: 2},
		},
		{
			File:      "b.jpg",
			GTBoxes:   [][4]float64{{1, 1, 9, 9}},
			Detection: RunRecord{Boxes: [][4]float64{}},
			Count:     RunRecord{Count: 0},
		},
		{
			File:      "c.jpg",
			GTBoxes:   [][4]float64{},
			Detection: RunRecord{Boxes: [][4]float64{{5, 5, 15, 15}}},
			Count:     RunRecord{Count: 1, InvalidBoxes: 2, ParsedItems: 3},
		},
	}
	s := Summarize(records)
	if s.Images != 3 || s.Errors != 0 {
		t.Fatalf("header=%+v", s)
	}
	d := s.Detection
	if d.EvaluatedImages != 3 || d.PredictedBoxes != 3 || d.TP != 1 || d.FP != 2 || d.FN != 2 {
		t.Fatalf("detection counts=%+v", d)
	}
	if d.Precision != 1.0/3.0 || d.Recall != 1.0/3.0 || d.F1 != 1.0/3.0 {
		t.Fatalf("detection prf=%+v", d)
	}
	if d.FalseAlarmImages != 1 || d.MissedGTImages != 1 || d.MatchedPairs != 1 || d.MeanIoU != 1 {
		t.Fatalf("detection image stats=%+v", d)
	}
	c := s.Count
	if c.ExactImages != 1 || c.ExactRate != 1.0/3.0 || c.PredTotal != 3 || c.GTTotal != 3 {
		t.Fatalf("count=%+v", c)
	}
	if c.MAE != (0.0+1.0+1.0)/3.0 {
		t.Fatalf("count MAE=%v", c.MAE)
	}
	if len(s.CountByGTBucket) != 4 {
		t.Fatalf("buckets=%d want 4", len(s.CountByGTBucket))
	}
	wantNames := []string{"gt_0", "gt_1_2", "gt_3_5", "gt_6_plus"}
	wantImages := []int{1, 2, 0, 0}
	wantExact := []int{0, 1, 0, 0}
	for i := range wantNames {
		b := s.CountByGTBucket[i]
		if b.Name != wantNames[i] || b.Images != wantImages[i] || b.Exact != wantExact[i] {
			t.Fatalf("bucket %d=%+v want name=%s images=%d exact=%d", i, b, wantNames[i], wantImages[i], wantExact[i])
		}
	}
}

func TestSummarizeErrorCountAndEmpty(t *testing.T) {
	s := Summarize(nil)
	if s.Images != 0 || s.Detection.EvaluatedImages != 0 || len(s.CountByGTBucket) != 4 {
		t.Fatalf("empty summary=%+v", s)
	}
	s = Summarize([]Record{
		{Detection: RunRecord{Error: "boom"}},
		{Count: RunRecord{Error: "boom"}},
	})
	if s.Errors != 2 {
		t.Fatalf("errors=%d want 2", s.Errors)
	}
}

func validBasicReport() *Report {
	return &Report{
		ReportEnvelope: eval.ReportEnvelope{
			EnvelopeVersion: eval.ReportEnvelopeVersion,
			ManifestSHA256:  "671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188",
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
		},
		SchemaVersion: SchemaVersion,
		Tool:          ToolName,
		GeneratedAt:   "2026-12-30T00:00:00Z",
		Dataset: DatasetInfo{
			Name:               DatasetName,
			Source:             "COCO",
			ImageDir:           "models/coco/val2017",
			AnnotationsPath:    "models/coco/annotations/instances_val2017.json",
			AnnotationsSHA256:  strings.Repeat("a", 64),
			AnnotationFilter:   "category_id=1 and iscrowd=0",
			CategoryID:         1,
			CategoryName:       QueryPerson,
			StagedImages:       1,
			Images:             1,
			ExcludedImages:     []ExcludedImage{},
			GTImages:           1,
			EmptyGTImages:      0,
			GTPersons:          1,
			MaxPersonsPerImage: 1,
		},
		Protocol: Protocol{
			Tasks:        []string{"detection", "count_box"},
			Query:        QueryPerson,
			MaxWidth:     DefaultMaxWidth,
			JPEGQuality:  DefaultJPEGQuality,
			MaxNewTokens: DefaultMaxNew,
			Temperature:  0,
			Seed:         DefaultSeed,
			BoxMatchIOU:  BoxMatchIOU,
		},
		Limitations: []string{"test limitation"},
		Records:     []Record{{File: "a.jpg"}},
	}
}

func TestValidateBasic(t *testing.T) {
	r := validBasicReport()
	if err := ValidateBasic(r); err != nil {
		t.Fatalf("valid basic report: %v", err)
	}
	cases := []struct {
		name   string
		mutate func(*Report)
		want   string
	}{
		{"schema", func(r *Report) { r.SchemaVersion = "bad" }, "schema_version"},
		{"tool", func(r *Report) { r.Tool = "bad" }, "tool="},
		{"envelope", func(r *Report) { r.ManifestSHA256 = "short" }, "manifest_sha256"},
		{"category", func(r *Report) { r.Dataset.CategoryID = 2 }, "dataset category"},
		{"ann_sha", func(r *Report) { r.Dataset.AnnotationsSHA256 = "short" }, "annotations_sha256"},
		{"staged_tally", func(r *Report) { r.Dataset.StagedImages = 5 }, "staged_images"},
		{"excluded_nil", func(r *Report) { r.Dataset.ExcludedImages = nil }, "excluded_images must be []"},
		{"excluded_bad", func(r *Report) {
			r.Dataset.StagedImages = 2
			r.Dataset.ExcludedImages = []ExcludedImage{{File: "x", SHA256: "bad", Bytes: 1, Reason: "r"}}
		}, "excluded_images[0]"},
		{"images_match", func(r *Report) { r.Dataset.Images = 2 }, "staged_images"},
		{"zero_images", func(r *Report) { r.Dataset.StagedImages = 0; r.Dataset.Images = 0; r.Records = nil }, "dataset has zero images"},
		{"protocol", func(r *Report) { r.Protocol.Query = "car" }, "protocol mismatch"},
		{"tasks", func(r *Report) { r.Protocol.Tasks = []string{"detection"} }, "protocol tasks"},
		{"limitations", func(r *Report) { r.Limitations = nil }, "limitations"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			r := validBasicReport()
			tc.mutate(r)
			err := ValidateBasic(r)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("error=%v want substring %q", err, tc.want)
			}
		})
	}
}

func TestRecomputeSummaryDetectsDrift(t *testing.T) {
	r := validBasicReport()
	r.Records = []Record{{
		File:      "a.jpg",
		Detection: RunRecord{Boxes: [][4]float64{{0, 0, 10, 10}}},
		Count:     RunRecord{Count: 1},
	}}
	r.Summary = Summarize(r.Records)
	if _, diffs := RecomputeSummary(r); len(diffs) != 0 {
		t.Fatalf("unexpected diffs: %v", diffs)
	}
	r.Summary.Detection.TP = 99
	r.Summary.Count.ExactRate = 0.5
	r.Summary.CountByGTBucket = r.Summary.CountByGTBucket[:1]
	_, diffs := RecomputeSummary(r)
	if len(diffs) < 3 {
		t.Fatalf("diffs=%v want at least 4", diffs)
	}
}
