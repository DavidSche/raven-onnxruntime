package cocosegresult

import (
	"math"
	"strings"
	"testing"

	"github.com/DavidSche/raven-onnxruntime/vision/vlm/eval"
)

const testSHA = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"

func squareMask(w, h, x0, y0, x1, y1 int) *eval.MaskImage {
	m := &eval.MaskImage{Width: w, Height: h, Probabilities: make([]float32, w*h)}
	for y := y0; y < y1; y++ {
		for x := x0; x < x1; x++ {
			m.Probabilities[y*w+x] = 1
		}
	}
	return m
}

func validProtocol() Protocol {
	return Protocol{
		Tasks:                 []string{"segmentation"},
		Query:                 QueryPerson,
		MaxNewTokens:          DefaultMaxNew,
		MaxWidth:              DefaultMaxWidth,
		JPEGQuality:           DefaultJPEGQuality,
		Preprocess:            "eval.PreprocessBenchImage",
		Temperature:           0,
		Seed:                  DefaultSeed,
		MaskThreshold:         MaskThreshold,
		MaskBoundaryTolerance: MaskBoundaryTolerance,
		MaskMatchIOU:          MaskMatchIOU,
		MaskDecodeProvider:    DefaultMaskProvider,
		MaskDecodeChunkSize:   DefaultMaskChunkSize,
		MaskDecodeThreads:     DefaultMaskThreads,
		Rasterization:         Rasterization,
		Matcher:               "eval.EvaluateMaskInstances",
		ResponseProtocol:      "wevisone-native",
	}
}

func validReport(t *testing.T) *Report {
	t.Helper()
	gt := squareMask(4, 4, 0, 0, 2, 2)
	pred := squareMask(4, 4, 0, 0, 2, 2)
	instA, err := eval.EvaluateMaskInstances([]*eval.MaskImage{pred}, []*eval.MaskImage{gt}, eval.DefaultMaskEvalOptions())
	if err != nil {
		t.Fatalf("EvaluateMaskInstances A: %v", err)
	}
	instB, err := eval.EvaluateMaskInstances(nil, nil, eval.DefaultMaskEvalOptions())
	if err != nil {
		t.Fatalf("EvaluateMaskInstances B: %v", err)
	}
	recA := Record{
		File: "000000000001.jpg", ImageSHA256: testSHA, ImageBytes: 100,
		SourceWidth: 4, SourceHeight: 4, WorkWidth: 4, WorkHeight: 4, Resized: false,
		PreprocessMS: 0.5,
		GTBoxes:      [][4]float64{{0, 0, 2, 2}}, GTAnnotationIDs: []int64{11}, GTMaskAreas: []int{4},
		Segmentation: RunRecord{
			Text: "<ref>person</ref><box><0><0><500><500></box>", FinishReason: "stop",
			PromptTokens: 10, GeneratedTokens: 5, ImageTokens: 3, DurationMS: 12.5,
			ParsedItems: 1, InvalidBoxes: 0, Count: 1, Masks: 1,
			Boxes: [][4]float64{{0, 0, 2, 2}},
		},
		MaskInstances: instA,
	}
	recB := Record{
		File: "000000000002.jpg", ImageSHA256: testSHA, ImageBytes: 200,
		SourceWidth: 4, SourceHeight: 4, WorkWidth: 4, WorkHeight: 4, Resized: false,
		PreprocessMS: 0.25,
		GTBoxes:      [][4]float64{}, GTAnnotationIDs: []int64{}, GTMaskAreas: []int{},
		Segmentation: RunRecord{
			Text: "<ref>person</ref><box>none</box>", FinishReason: "stop",
			PromptTokens: 10, GeneratedTokens: 4, ImageTokens: 3, DurationMS: 8.0,
			ParsedItems: 0, InvalidBoxes: 0, Count: 0, Masks: 0,
			Boxes: [][4]float64{},
		},
		MaskInstances: instB,
	}
	records := []Record{recA, recB}
	counts := ComputeDatasetCounts(records)
	r := &Report{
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
			Name: DatasetName, Source: "COCO",
			ImageDir: "models/coco/val2017", AnnotationsPath: "models/coco/annotations/instances_val2017.json",
			AnnotationsSHA256: testSHA, AnnotationFilter: "category_id=1 iscrowd=0",
			CategoryID: 1, CategoryName: QueryPerson,
			StagedImages: 3, Images: 2,
			ExcludedImages: []ExcludedImage{{File: "000000000003.jpg", SHA256: testSHA, Bytes: 50, Reason: "decode"}},
			GTImages:       counts.GTImages, EmptyGTImages: counts.EmptyGTImages, GTPersons: counts.GTPersons,
			MaxPersonsPerImage: counts.MaxPersonsPerImage, GTMaskPixelsTotal: counts.GTMaskPixelsTotal,
		},
		Protocol:    validProtocol(),
		Records:     records,
		Limitations: []string{"synthetic test fixture"},
	}
	r.Summary = Summarize(records)
	return r
}

func TestValidateFullPassesSynthetic(t *testing.T) {
	r := validReport(t)
	if err := ValidateFull(r); err != nil {
		t.Fatalf("ValidateFull valid report: %v", err)
	}
	s := r.Summary.MaskDetection
	if s.EvaluatedImages != 2 || s.PredInstances != 1 || s.GTInstances != 1 || s.TP != 1 || s.FP != 0 || s.FN != 0 {
		t.Fatalf("unexpected summary counts: %+v", s)
	}
	if s.Precision != 1 || s.Recall != 1 || s.F1 != 1 || s.MeanIoU != 1 || s.MatchedPairs != 1 {
		t.Fatalf("unexpected summary metrics: %+v", s)
	}
	if s.FalseAlarmImages != 0 || s.MissedGTImages != 0 || s.FalseAlarmRate != 0 {
		t.Fatalf("unexpected image-level summary: %+v", s)
	}
}

func TestSummarizeExactMath(t *testing.T) {
	records := []Record{
		{ // empty GT, one false alarm prediction
			File: "a", Segmentation: RunRecord{Error: ""},
			GTBoxes: [][4]float64{}, GTMaskAreas: []int{},
			MaskInstances: eval.MaskInstanceResult{PredInstances: 1, GTInstances: 0, ExtraPred: 1, FP: 1, UnmatchedPreds: []int{0}},
		},
		{ // 2 GT, 1 pred matched with IoU 0.8 and 1 missed GT
			File: "b", Segmentation: RunRecord{Error: ""},
			GTBoxes: [][4]float64{{0, 0, 1, 1}, {2, 2, 3, 3}}, GTMaskAreas: []int{1, 1},
			MaskInstances: eval.MaskInstanceResult{
				PredInstances: 1, GTInstances: 2, Matched: 1, MissedGT: 1, TP: 1, FN: 1,
				Matches: []eval.MaskInstanceMatch{{Pred: 0, GT: 1, Metrics: eval.MaskMetrics{
					IoU: 0.8, Dice: 0.9, BoundaryF1: 0.7, MAE: 0.1,
				}}},
				UnmatchedGTs: []int{0},
			},
		},
		{ // second empty-GT image without any prediction (disambiguates FPR denominator)
			File: "c", Segmentation: RunRecord{Error: ""},
			GTBoxes: [][4]float64{}, GTMaskAreas: []int{},
			MaskInstances: eval.MaskInstanceResult{},
		},
		{ // inference error record is counted in errors, not evaluated
			File: "d", Segmentation: RunRecord{Error: "boom"},
		},
	}
	s := Summarize(records)
	if s.Images != 4 || s.Errors != 1 {
		t.Fatalf("Images/Errors=%d/%d", s.Images, s.Errors)
	}
	m := s.MaskDetection
	if m.EvaluatedImages != 3 || m.PredInstances != 2 || m.GTInstances != 2 || m.TP != 1 || m.FP != 1 || m.FN != 1 {
		t.Fatalf("counts: %+v", m)
	}
	wantP, wantR, wantF1 := aggregatePRF(1, 1, 1)
	if math.Abs(m.Precision-wantP) > 1e-12 || math.Abs(m.Recall-wantR) > 1e-12 || math.Abs(m.F1-wantF1) > 1e-12 {
		t.Fatalf("prf got (%g,%g,%g) want (%g,%g,%g)", m.Precision, m.Recall, m.F1, wantP, wantR, wantF1)
	}
	if m.MatchedPairs != 1 || m.MeanIoU != 0.8 || m.MeanDice != 0.9 || m.MeanBoundaryF1 != 0.7 || m.MeanMAE != 0.1 {
		t.Fatalf("means: %+v", m)
	}
	if m.FalseAlarmImages != 1 || m.MissedGTImages != 0 {
		t.Fatalf("image flags: false_alarm=%d missed=%d", m.FalseAlarmImages, m.MissedGTImages)
	}
	// Two evaluated empty-GT images (a, c), one with a false alarm; rate = 1/2.
	if m.FalseAlarmRate != 0.5 {
		t.Fatalf("false_alarm_rate=%g want 0.5", m.FalseAlarmRate)
	}
	if m.PRFAggregation != PRFAggregation {
		t.Fatalf("prf_aggregation=%q", m.PRFAggregation)
	}
}

func TestRecomputeSummaryDetectsDrift(t *testing.T) {
	r := validReport(t)
	r.Summary.MaskDetection.F1 += 1e-6
	_, diffs := RecomputeSummary(r)
	if len(diffs) == 0 || !strings.Contains(strings.Join(diffs, ";"), "mask_detection.f1") {
		t.Fatalf("expected f1 drift, got %v", diffs)
	}
	r = validReport(t)
	r.Summary.MaskDetection.F1 += 1e-12
	if _, diffs := RecomputeSummary(r); len(diffs) != 0 {
		t.Fatalf("drift below tolerance reported: %v", diffs)
	}
	r = validReport(t)
	r.Summary.Errors = 1
	if _, diffs := RecomputeSummary(r); len(diffs) == 0 {
		t.Fatalf("expected errors drift")
	}
}

func TestValidateBasicAndRecordMutations(t *testing.T) {
	cases := []struct {
		name   string
		mutate func(*Report)
	}{
		{"schema", func(r *Report) { r.SchemaVersion = "wrong" }},
		{"tool", func(r *Report) { r.Tool = "wrong" }},
		{"staged", func(r *Report) { r.Dataset.StagedImages++ }},
		{"excluded_null", func(r *Report) { r.Dataset.ExcludedImages = nil }},
		{"excluded_short_sha", func(r *Report) { r.Dataset.ExcludedImages[0].SHA256 = "abc" }},
		{"excluded_upper_sha", func(r *Report) { r.Dataset.ExcludedImages[0].SHA256 = strings.ToUpper(testSHA) }},
		{"excluded_overlap", func(r *Report) { r.Dataset.ExcludedImages[0].File = r.Records[0].File }},
		{"excluded_duplicate", func(r *Report) {
			r.Dataset.ExcludedImages = append(r.Dataset.ExcludedImages, r.Dataset.ExcludedImages[0])
			r.Dataset.StagedImages++
		}},
		{"images_mismatch", func(r *Report) { r.Dataset.Images = 99 }},
		{"protocol_tasks", func(r *Report) { r.Protocol.Tasks = []string{"detection"} }},
		{"protocol_query", func(r *Report) { r.Protocol.Query = "car" }},
		{"protocol_threads", func(r *Report) { r.Protocol.MaskDecodeThreads = 8 }},
		{"protocol_chunk", func(r *Report) { r.Protocol.MaskDecodeChunkSize = 1 }},
		{"protocol_provider", func(r *Report) { r.Protocol.MaskDecodeProvider = "cuda" }},
		{"protocol_raster", func(r *Report) { r.Protocol.Rasterization = "other" }},
		{"protocol_matcher_empty", func(r *Report) { r.Protocol.Matcher = "" }},
		{"limitations_empty", func(r *Report) { r.Limitations = nil }},
		{"record_unsorted_gt", func(r *Report) {
			rec := &r.Records[0]
			rec.GTBoxes = [][4]float64{{2, 0, 3, 1}, {0, 0, 2, 2}}
			rec.GTAnnotationIDs = []int64{12, 11}
			rec.GTMaskAreas = []int{1, 4}
		}},
		{"record_gt_area_bad", func(r *Report) { r.Records[0].GTMaskAreas[0] = 5 }},
		{"record_masks_count", func(r *Report) { r.Records[0].Segmentation.Masks = 2 }},
		{"record_boxes_invalid", func(r *Report) { r.Records[0].Segmentation.Boxes[0] = [4]float64{2, 0, 1, 1} }},
		{"record_gt_boxes_null", func(r *Report) { r.Records[1].GTBoxes = nil }},
		{"record_bad_sha", func(r *Report) { r.Records[0].ImageSHA256 = "xyz" }},
		{"record_work_dims", func(r *Report) { r.Records[0].WorkWidth = 8 }},
		{"record_run_error", func(r *Report) {
			r.Records[0].Segmentation.Error = "boom"
			r.Summary = Summarize(r.Records)
		}},
		{"instances_precision", func(r *Report) { r.Records[0].MaskInstances.Precision = 0.5 }},
		{"instances_tp", func(r *Report) { r.Records[0].MaskInstances.TP = 0 }},
		{"instances_mean_iou", func(r *Report) { r.Records[0].MaskInstances.MeanIoU = 0.5 }},
		{"instances_pred_count", func(r *Report) {
			r.Records[0].Segmentation.Masks = 0
			r.Records[0].Segmentation.Count = 0
			r.Records[0].Segmentation.Boxes = [][4]float64{}
			r.Records[0].Segmentation.ParsedItems = 0
			r.Records[0].MaskInstances = eval.MaskInstanceResult{PredInstances: 0, GTInstances: 1, FN: 1, MissedGT: 1}
		}},
		{"instances_match_low_iou", func(r *Report) {
			mt := &r.Records[0].MaskInstances.Matches[0]
			mt.Metrics.IoU = 0.25
			r.Records[0].MaskInstances.MeanIoU = 0.25
		}},
		{"instances_match_gt_area", func(r *Report) { r.Records[0].MaskInstances.Matches[0].Metrics.GTArea++ }},
		{"summary_images", func(r *Report) { r.Summary.Images = 99 }},
		{"summary_metrics", func(r *Report) { r.Summary.MaskDetection.MeanIoU = 0.123 }},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			r := validReport(t)
			tc.mutate(r)
			if err := ValidateFull(r); err == nil {
				t.Fatalf("expected ValidateFull error")
			}
		})
	}
}

func TestValidateFullAllowsZeroErrorsOnlyFromSchema(t *testing.T) {
	// ValidateFull returns error for run errors even if summary arithmetic is
	// self-consistent; gate adds explicit Summary.Errors == 0 check too.
	r := validReport(t)
	r.Records[0].Segmentation.Error = "boom"
	r.Summary = Summarize(r.Records)
	if r.Summary.Errors != 1 {
		t.Fatalf("summary errors=%d", r.Summary.Errors)
	}
	if err := ValidateFull(r); err == nil || !strings.Contains(err.Error(), "run error") {
		t.Fatalf("expected run error, got %v", err)
	}
}

func TestComputeDatasetCounts(t *testing.T) {
	r := validReport(t)
	c := ComputeDatasetCounts(r.Records)
	if c.GTImages != 1 || c.EmptyGTImages != 1 || c.GTPersons != 1 || c.MaxPersonsPerImage != 1 || c.GTMaskPixelsTotal != 4 {
		t.Fatalf("counts=%+v", c)
	}
}
