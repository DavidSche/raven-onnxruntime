package multicat

import (
	"fmt"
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
	if d.FalseAlarmImages != 1 || d.FalseAlarmRate != 1 || d.MissedGTImages != 1 || d.MatchedPairs != 1 || d.MeanIoU != 1 {
		t.Fatalf("detection image stats=%+v", d)
	}
	c := s.Count
	if c.ExactImages != 1 || c.ExactRate != 1.0/3.0 || c.PredTotal != 3 || c.GTTotal != 3 {
		t.Fatalf("count=%+v", c)
	}
	if c.MAE != (0.0+1.0+1.0)/3.0 {
		t.Fatalf("count MAE=%v", c.MAE)
	}
	wantNames := []string{"gt_0", "gt_1_2", "gt_3_5", "gt_6_plus"}
	wantImages := []int{1, 2, 0, 0}
	wantExact := []int{0, 1, 0, 0}
	if len(s.CountByGTBucket) != len(wantNames) {
		t.Fatalf("buckets=%d want 4", len(s.CountByGTBucket))
	}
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

func validRecord(i int) Record {
	file := fmt.Sprintf("img_%03d.jpg", i)
	return Record{
		File:         file,
		ImageSHA256:  strings.Repeat("a", 64),
		ImageBytes:   1000,
		SourceWidth:  640,
		SourceHeight: 480,
		WorkWidth:    640,
		WorkHeight:   480,
		Resized:      false,
		PreprocessMS: 1.0,
		GTBoxes:      [][4]float64{{10, 10, 100, 100}},
		Detection: RunRecord{
			Text:            "<box><50><50><200><200></box>",
			FinishReason:    "stop",
			PromptTokens:    10,
			GeneratedTokens: 5,
			ImageTokens:     100,
			DurationMS:      12.5,
			ParsedItems:     1,
			Count:           1,
			Boxes:           [][4]float64{{10, 10, 100, 100}},
		},
		Count: RunRecord{
			Text:            "<box><50><50><200><200></box>",
			FinishReason:    "stop",
			PromptTokens:    10,
			GeneratedTokens: 5,
			ImageTokens:     100,
			DurationMS:      11.5,
			ParsedItems:     1,
			Count:           1,
			Boxes:           [][4]float64{{10, 10, 100, 100}},
		},
	}
}

func validCategory(id int, name string, n int) CategoryResult {
	records := make([]Record, n)
	for i := range records {
		records[i] = validRecord(i)
	}
	gtImages, emptyImages, gtInstances, maxPerImage := CountGT(records)
	return CategoryResult{
		CategoryID:           id,
		CategoryName:         name,
		GTImages:             gtImages,
		EmptyGTImages:        emptyImages,
		GTInstances:          gtInstances,
		MaxInstancesPerImage: maxPerImage,
		Records:              records,
		Summary:              Summarize(records),
	}
}

func validReport() *Report {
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
		GeneratedAt:   "2026-12-31T00:00:00Z",
		Dataset: DatasetInfo{
			Name:              DatasetName,
			Source:            "COCO",
			ImageDir:          "models/coco/val2017",
			AnnotationsPath:   "models/coco/annotations/instances_val2017.json",
			AnnotationsSHA256: strings.Repeat("a", 64),
			AnnotationFilter:  AnnotationFilter,
			SelectionRule:     SelectionRule,
			MinInstances:      MinCategoryInstances,
			StagedImages:      21,
			Images:            20,
			ExcludedImages: []ExcludedImage{{
				File:   "bad.jpg",
				SHA256: strings.Repeat("b", 64),
				Bytes:  123,
				Reason: "decode failed",
			}},
		},
		Protocol: Protocol{
			Tasks:            []string{"detection", "count_box"},
			Queries:          []string{"car"},
			MaxNewTokens:     DefaultMaxNew,
			MaxWidth:         DefaultMaxWidth,
			JPEGQuality:      DefaultJPEGQuality,
			Preprocess:       "bench preprocess",
			Temperature:      0,
			Seed:             DefaultSeed,
			BoxMatchIOU:      BoxMatchIOU,
			Matcher:          "hungarian",
			ResponseProtocol: ResponseProtocol,
		},
		Categories:  []CategoryResult{validCategory(3, "car", 20)},
		Limitations: []string{"smoke evaluation"},
	}
}

func TestValidateFullPassesSynthetic(t *testing.T) {
	r := validReport()
	if err := ValidateFull(r); err != nil {
		t.Fatalf("ValidateFull: %v", err)
	}
}

func TestValidateBasicMutations(t *testing.T) {
	cases := []struct {
		name string
		mut  func(*Report)
	}{
		{"schema", func(r *Report) { r.SchemaVersion = "x" }},
		{"tool", func(r *Report) { r.Tool = "x" }},
		{"dataset name", func(r *Report) { r.Dataset.Name = "x" }},
		{"dataset filter", func(r *Report) { r.Dataset.AnnotationFilter = "x" }},
		{"dataset rule", func(r *Report) { r.Dataset.SelectionRule = "x" }},
		{"dataset min", func(r *Report) { r.Dataset.MinInstances = 1 }},
		{"annotations sha", func(r *Report) { r.Dataset.AnnotationsSHA256 = "zz" }},
		{"staged mismatch", func(r *Report) { r.Dataset.StagedImages = 99 }},
		{"excluded nil", func(r *Report) { r.Dataset.ExcludedImages = nil }},
		{"excluded invalid hash", func(r *Report) { r.Dataset.ExcludedImages[0].SHA256 = "x" }},
		{"excluded invalid bytes", func(r *Report) { r.Dataset.ExcludedImages[0].Bytes = 0 }},
		{"excluded empty reason", func(r *Report) { r.Dataset.ExcludedImages[0].Reason = "" }},
		{"images zero", func(r *Report) {
			r.Dataset.Images = 0
			r.Dataset.StagedImages = 1
			r.Categories = nil
			r.Protocol.Queries = nil
		}},
		{"limitations empty", func(r *Report) { r.Limitations = nil }},
		{"protocol tasks", func(r *Report) { r.Protocol.Tasks = []string{"detection"} }},
		{"protocol max new", func(r *Report) { r.Protocol.MaxNewTokens = 1 }},
		{"protocol max width", func(r *Report) { r.Protocol.MaxWidth = 1 }},
		{"protocol jpeg quality", func(r *Report) { r.Protocol.JPEGQuality = 1 }},
		{"protocol temperature", func(r *Report) { r.Protocol.Temperature = 1 }},
		{"protocol seed", func(r *Report) { r.Protocol.Seed = 1 }},
		{"protocol iou", func(r *Report) { r.Protocol.BoxMatchIOU = 0.1 }},
		{"protocol response", func(r *Report) { r.Protocol.ResponseProtocol = "x" }},
		{"protocol preprocess", func(r *Report) { r.Protocol.Preprocess = "" }},
		{"protocol matcher", func(r *Report) { r.Protocol.Matcher = "" }},
		{"queries count", func(r *Report) { r.Protocol.Queries = nil }},
		{"queries mismatch", func(r *Report) { r.Protocol.Queries = []string{"bird"} }},
		{"categories empty", func(r *Report) { r.Categories = nil; r.Protocol.Queries = nil }},
		{"category person", func(r *Report) { r.Categories[0].CategoryID = 1 }},
		{"category id order", func(r *Report) {
			c := validCategory(2, "bird", 20)
			r.Categories = []CategoryResult{r.Categories[0], c}
			r.Protocol.Queries = []string{"car", "bird"}
		}},
		{"category duplicate name", func(r *Report) {
			c := validCategory(4, "car", 20)
			r.Categories = []CategoryResult{r.Categories[0], c}
			r.Protocol.Queries = []string{"car", "car"}
		}},
		{"category empty name", func(r *Report) { r.Categories[0].CategoryName = ""; r.Protocol.Queries[0] = "" }},
		{"category threshold", func(r *Report) { r.Categories[0].GTInstances = 1 }},
		{"category records nil", func(r *Report) { r.Categories[0].Records = nil }},
		{"category record count", func(r *Report) { r.Categories[0].Records = r.Categories[0].Records[:19] }},
		{"category gt split", func(r *Report) { r.Categories[0].GTImages = 1 }},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			r := validReport()
			tc.mut(r)
			if err := ValidateBasic(r); err == nil {
				t.Fatalf("expected ValidateBasic error for %s", tc.name)
			}
		})
	}
	if err := ValidateBasic(nil); err == nil {
		t.Fatal("expected nil report error")
	}
}

func TestValidateCategoryMutations(t *testing.T) {
	cases := []struct {
		name string
		mut  func(*CategoryResult)
	}{
		{"duplicate file", func(c *CategoryResult) { c.Records[1].File = c.Records[0].File }},
		{"unsorted file", func(c *CategoryResult) { c.Records[0].File = "z.jpg" }},
		{"image sha", func(c *CategoryResult) { c.Records[0].ImageSHA256 = "x" }},
		{"image bytes", func(c *CategoryResult) { c.Records[0].ImageBytes = 0 }},
		{"source dims", func(c *CategoryResult) { c.Records[0].SourceWidth = 0 }},
		{"work dims", func(c *CategoryResult) { c.Records[0].WorkWidth = 100 }},
		{"resized flag", func(c *CategoryResult) { c.Records[0].Resized = true }},
		{"preprocess zero", func(c *CategoryResult) { c.Records[0].PreprocessMS = 0 }},
		{"gt nil", func(c *CategoryResult) { c.Records[0].GTBoxes = nil }},
		{"gt invalid", func(c *CategoryResult) { c.Records[0].GTBoxes[0] = [4]float64{0, 0, 0, 1} }},
		{"gt unsorted", func(c *CategoryResult) {
			c.Records[0].GTBoxes = [][4]float64{{200, 10, 300, 100}, {10, 10, 100, 100}}
		}},
		{"detection text", func(c *CategoryResult) { c.Records[0].Detection.Text = "" }},
		{"detection finish", func(c *CategoryResult) { c.Records[0].Detection.FinishReason = "" }},
		{"detection tokens", func(c *CategoryResult) { c.Records[0].Detection.PromptTokens = 0 }},
		{"detection duration", func(c *CategoryResult) { c.Records[0].Detection.DurationMS = 0 }},
		{"detection boxes nil", func(c *CategoryResult) { c.Records[0].Detection.Boxes = nil }},
		{"detection count mismatch", func(c *CategoryResult) { c.Records[0].Detection.Count = 2 }},
		{"detection parsed mismatch", func(c *CategoryResult) { c.Records[0].Detection.ParsedItems = 2 }},
		{"detection invalid negative", func(c *CategoryResult) { c.Records[0].Detection.InvalidBoxes = -1 }},
		{"detection box invalid", func(c *CategoryResult) {
			c.Records[0].Detection.Boxes[0] = [4]float64{700, 10, 800, 100}
		}},
		{"detection error", func(c *CategoryResult) { c.Records[0].Detection.Error = "boom" }},
		{"count text", func(c *CategoryResult) { c.Records[0].Count.Text = "" }},
		{"count duration", func(c *CategoryResult) { c.Records[0].Count.DurationMS = 0 }},
		{"gt image count", func(c *CategoryResult) { c.GTImages = 1 }},
		{"gt instance count", func(c *CategoryResult) { c.GTInstances = 1 }},
		{"max per image", func(c *CategoryResult) { c.MaxInstancesPerImage = 2 }},
		{"summary drift", func(c *CategoryResult) { c.Summary.Detection.TP = 0 }},
		{"summary errors", func(c *CategoryResult) {
			c.Records[0].Count.Error = "boom"
			c.Summary = Summarize(c.Records)
		}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			c := validCategory(3, "car", 20)
			tc.mut(&c)
			if err := ValidateCategory(&c); err == nil {
				t.Fatalf("expected ValidateCategory error for %s", tc.name)
			}
		})
	}
}

func TestRecomputeSummaryDetectsDrift(t *testing.T) {
	r := validReport()
	if _, diffs := RecomputeSummary(r.Categories[0].Records, r.Categories[0].Summary); len(diffs) != 0 {
		t.Fatalf("unexpected diffs: %v", diffs)
	}
	buckets := append([]CountBucket(nil), r.Categories[0].Summary.CountByGTBucket...)
	buckets[0].Images = 99
	r.Categories[0].Summary.CountByGTBucket = buckets
	r.Categories[0].Summary.Count.ExactRate = 0.5
	r.Categories[0].Summary.Detection.Precision = 0.1
	if _, diffs := RecomputeSummary(r.Categories[0].Records, r.Categories[0].Summary); len(diffs) < 3 {
		t.Fatalf("expected multiple diffs, got %v", diffs)
	}
}

func TestCountGT(t *testing.T) {
	gi, ei, gti, max := CountGT([]Record{
		{GTBoxes: [][4]float64{}},
		{GTBoxes: [][4]float64{{1, 1, 2, 2}, {3, 3, 4, 4}}},
		{GTBoxes: [][4]float64{{1, 1, 2, 2}}},
	})
	if gi != 2 || ei != 1 || gti != 3 || max != 2 {
		t.Fatalf("CountGT=%d/%d/%d/%d want 2/1/3/2", gi, ei, gti, max)
	}
}
