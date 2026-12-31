package pipeline

import (
	"math"
	"strings"
	"testing"

	"github.com/DavidSche/raven-onnxruntime/vision/vlm/eval"
)

const testSHA = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"

const testManifestSHA = "671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188"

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
		Tasks:                 Tasks(),
		Query:                 DefaultCategory,
		MaxNewTokens:          DefaultMaxNew,
		MaxWidth:              DefaultMaxWidth,
		JPEGQuality:           DefaultJPEGQuality,
		Preprocess:            PreprocessContract,
		Temperature:           0,
		Seed:                  DefaultSeed,
		BoxMatchIOU:           BoxMatchIOU,
		MaskThreshold:         MaskThreshold,
		MaskBoundaryTolerance: MaskBoundaryTolerance,
		MaskMatchIOU:          MaskMatchIOU,
		MaskDecodeProvider:    DefaultMaskProvider,
		MaskDecodeChunkSize:   DefaultMaskChunkSize,
		MaskDecodeThreads:     DefaultMaskThreads,
		Rasterization:         Rasterization,
		PromptBuilder:         PromptBuilder,
		Matcher:               MatcherContract,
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
	boxRun := func(text string, parsed int, boxes [][4]float64) RunRecord {
		return RunRecord{
			Text: text, FinishReason: "stop",
			PromptTokens: 10, GeneratedTokens: 5, ImageTokens: 3, DurationMS: 12.5,
			ParsedItems: parsed, InvalidBoxes: 0, Count: len(boxes),
			Masks: 0, Boxes: boxes,
		}
	}
	recA := Record{
		File: "000000000001.jpg", ImageSHA256: testSHA, ImageBytes: 100,
		SourceWidth: 4, SourceHeight: 4, WorkWidth: 4, WorkHeight: 4, Resized: false,
		PreprocessMS: 0.5,
		GTBoxes:      [][4]float64{{0, 0, 2, 2}}, GTAnnotationIDs: []int64{11}, GTMaskAreas: []int{4},
		Detection: boxRun("<ref>person</ref><box><0><0><500><500></box>", 1, [][4]float64{{0, 0, 2, 2}}),
		Count:     boxRun("<ref>person</ref><box><0><0><500><500></box>", 1, [][4]float64{{0, 0, 2, 2}}),
		Segmentation: RunRecord{
			Text: "<ref>person</ref><seg><0><0><500><500><OBJ></seg>", FinishReason: "stop",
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
		Detection: boxRun("<ref>person</ref><box>none</box>", 0, [][4]float64{}),
		Count:     boxRun("<ref>person</ref><box>none</box>", 0, [][4]float64{}),
		Segmentation: RunRecord{
			Text: "<ref>person</ref><seg>none</seg>", FinishReason: "stop",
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
			ManifestSHA256:  testManifestSHA,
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
		Method:        Method,
		GeneratedAt:   "2026-12-31T00:00:00Z",
		Dataset: DatasetInfo{
			Name: DatasetName, Source: "COCO 2017 val instances annotations (human-annotated)",
			ImageDir: "models/coco/val2017", AnnotationsPath: "models/coco/annotations/instances_val2017.json",
			AnnotationsSHA256: testSHA, SelectionRule: SelectionRule,
			AnnotationFilter: "category_id=1 and iscrowd=0",
			CategoryID:       1, CategoryName: DefaultCategory,
			StagedImages: 3, Images: 2,
			ExcludedImages: []ExcludedImage{{File: "000000000003.jpg", SHA256: testSHA, Bytes: 50, Reason: "decode"}},
			GTImages:       counts.GTImages, EmptyGTImages: counts.EmptyGTImages,
			GTInstances: counts.GTInstances, MaxInstancesPerImage: counts.MaxInstancesPerImage,
			GTMaskPixelsTotal: counts.GTMaskPixelsTotal,
		},
		Protocol: validProtocol(),
		Records:  records,
	}
	r.Limitations = BuildLimitations(&r.Dataset)
	r.Summary = Summarize(records)
	return r
}

func TestValidateFullPassesSynthetic(t *testing.T) {
	r := validReport(t)
	if err := ValidateFull(r); err != nil {
		t.Fatalf("ValidateFull valid report: %v", err)
	}
	if r.Summary.Images != 2 || r.Summary.Errors != 0 {
		t.Fatalf("unexpected summary header: %+v", r.Summary)
	}
	d := r.Summary.Detection
	if d.EvaluatedImages != 2 || d.PredictedBoxes != 1 || d.TP != 1 || d.FP != 0 || d.FN != 0 || d.F1 != 1 || d.MeanIoU != 1 {
		t.Fatalf("unexpected detection summary: %+v", d)
	}
	c := r.Summary.Count
	if c.ExactImages != 2 || c.ExactRate != 1 || c.MAE != 0 || c.PredTotal != 1 || c.GTTotal != 1 {
		t.Fatalf("unexpected count summary: %+v", c)
	}
	m := r.Summary.MaskDetection
	if m.EvaluatedImages != 2 || m.PredInstances != 1 || m.GTInstances != 1 || m.TP != 1 || m.FP != 0 || m.FN != 0 || m.F1 != 1 || m.MeanIoU != 1 {
		t.Fatalf("unexpected mask summary: %+v", m)
	}
}

func TestSummarizeExactMath(t *testing.T) {
	records := []Record{
		{
			File: "a", Detection: RunRecord{Boxes: [][4]float64{{0, 0, 1, 1}}}, Count: RunRecord{Count: 1},
			GTBoxes: [][4]float64{}, GTMaskAreas: []int{},
			MaskInstances: eval.MaskInstanceResult{PredInstances: 1, GTInstances: 0, ExtraPred: 1, FP: 1, UnmatchedPreds: []int{0}},
		},
		{
			File: "b", Detection: RunRecord{Boxes: [][4]float64{{0, 0, 1, 1}}}, Count: RunRecord{Count: 0},
			GTBoxes: [][4]float64{{0, 0, 1, 1}, {2, 2, 3, 3}}, GTMaskAreas: []int{1, 1},
			MaskInstances: eval.MaskInstanceResult{
				PredInstances: 1, GTInstances: 2, Matched: 1, MissedGT: 1, TP: 1, FN: 1,
				Matches: []eval.MaskInstanceMatch{{Pred: 0, GT: 1, Metrics: eval.MaskMetrics{
					IoU: 0.8, Dice: 0.9, BoundaryF1: 0.7, MAE: 0.1,
				}}},
				UnmatchedGTs: []int{0},
			},
		},
		{File: "c", GTBoxes: [][4]float64{}, GTMaskAreas: []int{}},
		{File: "d", Detection: RunRecord{Error: "boom"}, Segmentation: RunRecord{Error: "boom"}},
	}
	s := Summarize(records)
	if s.Images != 4 || s.Errors != 1 {
		t.Fatalf("Images/Errors=%d/%d", s.Images, s.Errors)
	}
	d := s.Detection
	if d.EvaluatedImages != 4 || d.PredictedBoxes != 2 || d.TP != 1 || d.FP != 1 || d.FN != 1 || d.FalseAlarmImages != 1 || d.FalseAlarmRate != 1.0/3.0 || d.MissedGTImages != 0 {
		t.Fatalf("detection: %+v", d)
	}
	wantP, wantR, wantF1 := aggregatePRF(1, 1, 1)
	if math.Abs(d.Precision-wantP) > 1e-12 || math.Abs(d.Recall-wantR) > 1e-12 || math.Abs(d.F1-wantF1) > 1e-12 {
		t.Fatalf("detection prf got (%g,%g,%g) want (%g,%g,%g)", d.Precision, d.Recall, d.F1, wantP, wantR, wantF1)
	}
	c := s.Count
	if c.ExactImages != 2 || c.ExactRate != 0.5 || c.MAE != 0.75 || c.PredTotal != 1 || c.GTTotal != 2 {
		t.Fatalf("count: %+v", c)
	}
	if len(s.CountByGT) != 4 || s.CountByGT[0].Images != 3 || s.CountByGT[0].Exact != 2 || s.CountByGT[1].Images != 1 || s.CountByGT[1].Exact != 0 {
		t.Fatalf("count buckets: %+v", s.CountByGT)
	}
	m := s.MaskDetection
	if m.EvaluatedImages != 3 || m.PredInstances != 2 || m.GTInstances != 2 || m.TP != 1 || m.FP != 1 || m.FN != 1 {
		t.Fatalf("mask counts: %+v", m)
	}
	if m.MeanIoU != 0.8 || m.MeanDice != 0.9 || m.MeanBoundaryF1 != 0.7 || m.MeanMAE != 0.1 {
		t.Fatalf("mask means: %+v", m)
	}
	if m.FalseAlarmImages != 1 || m.FalseAlarmRate != 0.5 || m.MissedGTImages != 0 {
		t.Fatalf("mask image flags: %+v", m)
	}
}

func TestRecomputeSummaryDetectsDrift(t *testing.T) {
	r := validReport(t)
	r.Summary.Detection.F1 += 1e-6
	_, diffs := RecomputeSummary(r)
	if len(diffs) == 0 || !strings.Contains(strings.Join(diffs, ";"), "detection.f1") {
		t.Fatalf("expected detection f1 drift, got %v", diffs)
	}
	r = validReport(t)
	r.Summary.Count.MAE += 1e-6
	_, diffs = RecomputeSummary(r)
	if len(diffs) == 0 || !strings.Contains(strings.Join(diffs, ";"), "count.mae") {
		t.Fatalf("expected count mae drift, got %v", diffs)
	}
	r = validReport(t)
	r.Summary.MaskDetection.F1 += 1e-6
	_, diffs = RecomputeSummary(r)
	if len(diffs) == 0 || !strings.Contains(strings.Join(diffs, ";"), "mask_detection.f1") {
		t.Fatalf("expected mask f1 drift, got %v", diffs)
	}
	r = validReport(t)
	r.Summary.MaskDetection.F1 += 1e-12
	if _, diffs := RecomputeSummary(r); len(diffs) != 0 {
		t.Fatalf("drift below tolerance reported: %v", diffs)
	}
}

func TestValidateBasicAndRecordMutations(t *testing.T) {
	cases := []struct {
		name   string
		mutate func(*Report)
		want   string
	}{
		{"schema", func(r *Report) { r.SchemaVersion = "bad" }, "schema_version"},
		{"tool", func(r *Report) { r.Tool = "bad" }, "tool="},
		{"method", func(r *Report) { r.Method = "offline" }, "method="},
		{"manifest_sha", func(r *Report) { r.ManifestSHA256 = "bad" }, "manifest_sha256"},
		{"model_family", func(r *Report) { r.Model.Family = "" }, "model.family is empty"},
		{"dataset_name", func(r *Report) { r.Dataset.Name = "bad" }, "dataset name"},
		{"dataset_selection", func(r *Report) { r.Dataset.SelectionRule = "other" }, "selection/source"},
		{"dataset_ann_sha", func(r *Report) { r.Dataset.AnnotationsSHA256 = "short" }, "annotations_sha256"},
		{"dataset_filter", func(r *Report) { r.Dataset.AnnotationFilter = "category_id=2 and iscrowd=0" }, "annotation_filter"},
		{"dataset_staged", func(r *Report) { r.Dataset.StagedImages = 5 }, "staged_images"},
		{"protocol_tasks", func(r *Report) { r.Protocol.Tasks = []string{"detection"} }, "protocol tasks"},
		{"protocol_query", func(r *Report) { r.Protocol.Query = "car" }, "protocol mismatch"},
		{"protocol_threads", func(r *Report) { r.Protocol.MaskDecodeThreads = 8 }, "protocol mismatch"},
		{"protocol_raster", func(r *Report) { r.Protocol.Rasterization = "other" }, "protocol mismatch"},
		{"limitations_nil", func(r *Report) { r.Limitations = nil }, "limitations must be documented"},
		{"limitations_drift", func(r *Report) { r.Limitations[0] = "changed" }, "limitations[0]"},
		{"duplicate_file", func(r *Report) {
			r.Records = append(r.Records, r.Records[0])
			r.Dataset.Images = 3
			r.Dataset.StagedImages = 4
			r.Dataset.GTImages = 2
			r.Dataset.GTInstances = 2
			r.Summary = Summarize(r.Records)
		}, "duplicate file"},
		{"image_sha", func(r *Report) { r.Records[0].ImageSHA256 = "bad" }, "image_sha256"},
		{"work_dims", func(r *Report) { r.Records[0].WorkWidth = 2 }, "work=2x4"},
		{"resized_flag", func(r *Report) { r.Records[0].Resized = true }, "resized=true inconsistent"},
		{"gt_box", func(r *Report) { r.Records[0].GTBoxes[0] = [4]float64{0, 0, 20, 2} }, "gt_boxes[0]"},
		{"gt_unsorted", func(r *Report) {
			r.Records[0].GTBoxes = [][4]float64{{2, 0, 3, 1}, {0, 0, 2, 2}}
			r.Records[0].GTAnnotationIDs = []int64{12, 11}
			r.Records[0].GTMaskAreas = []int{1, 4}
		}, "not sorted deterministically"},
		{"dataset_counts", func(r *Report) { r.Dataset.GTInstances = 2 }, "dataset counts"},
		{"detection_parsed", func(r *Report) { r.Records[0].Detection.ParsedItems = 5 }, "parsed_items"},
		{"detection_box", func(r *Report) { r.Records[0].Detection.Boxes[0] = [4]float64{-1, 0, 2, 2} }, "detection boxes[0]"},
		{"detection_masks", func(r *Report) { r.Records[0].Detection.Masks = 1 }, "detection masks=1"},
		{"count_error", func(r *Report) {
			r.Records[0].Count.Error = "boom"
			r.Summary = Summarize(r.Records)
		}, "count error"},
		{"seg_masks", func(r *Report) { r.Records[0].Segmentation.Masks = 2 }, "segmentation masks=2 count=1"},
		{"seg_parsed", func(r *Report) { r.Records[0].Segmentation.ParsedItems = 5 }, "parsed_items"},
		{"seg_box", func(r *Report) { r.Records[0].Segmentation.Boxes[0] = [4]float64{-1, 0, 2, 2} }, "segmentation boxes[0]"},
		{"instances_prf", func(r *Report) { r.Records[0].MaskInstances.Precision = 0.5 }, "prf recorded"},
		{"instances_mean", func(r *Report) { r.Records[0].MaskInstances.MeanIoU = 0.5 }, "means inconsistent"},
		{"instances_gt_area", func(r *Report) { r.Records[0].MaskInstances.Matches[0].Metrics.GTArea++ }, "gt_area="},
		{"instances_low_iou", func(r *Report) {
			r.Records[0].MaskInstances.Matches[0].Metrics.IoU = 0.25
			r.Records[0].MaskInstances.MeanIoU = 0.25
		}, "iou/dice"},
		{"excluded_nonhex", func(r *Report) {
			r.Dataset.StagedImages = 3
			r.Dataset.ExcludedImages = []ExcludedImage{{
				File: "bad.jpg", SHA256: strings.Repeat("z", 64), Bytes: 1, Reason: "truncated",
			}}
		}, "is not 64 lowercase hex"},
		{"excluded_overlap", func(r *Report) {
			r.Dataset.StagedImages = 3
			r.Dataset.ExcludedImages = []ExcludedImage{{
				File: "000000000001.jpg", SHA256: testSHA, Bytes: 1, Reason: "truncated",
			}}
		}, "both evaluated and excluded"},
		{"excluded_null", func(r *Report) {
			r.Dataset.StagedImages = 2
			r.Dataset.ExcludedImages = nil
		}, "excluded_images must be []"},
		{"summary_images", func(r *Report) { r.Summary.Images = 3 }, "summary images"},
		{"summary_errors", func(r *Report) {
			r.Records[0].Detection.Error = "boom"
			r.Summary = Summarize(r.Records)
			r.Summary.Errors = 0
		}, "detection error"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			r := validReport(t)
			tc.mutate(r)
			err := ValidateFull(r)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("error=%v want substring %q", err, tc.want)
			}
		})
	}
}
