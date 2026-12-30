package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/DavidSche/raven-onnxruntime/tools/vlm_m28/internal/cocosegresult"
	"github.com/DavidSche/raven-onnxruntime/vision/vlm/eval"
)

func squareMask(w, h, x0, y0, x1, y1 int) *eval.MaskImage {
	m := &eval.MaskImage{Width: w, Height: h, Probabilities: make([]float32, w*h)}
	for y := y0; y < y1; y++ {
		for x := x0; x < x1; x++ {
			m.Probabilities[y*w+x] = 1
		}
	}
	return m
}

func validReport(t *testing.T) *cocosegresult.Report {
	t.Helper()
	inst, err := eval.EvaluateMaskInstances(
		[]*eval.MaskImage{squareMask(4, 4, 0, 0, 2, 2)},
		[]*eval.MaskImage{squareMask(4, 4, 0, 0, 2, 2)},
		eval.DefaultMaskEvalOptions(),
	)
	if err != nil {
		t.Fatalf("EvaluateMaskInstances: %v", err)
	}
	rec := cocosegresult.Record{
		File:            "000000000001.jpg",
		ImageSHA256:     strings.Repeat("a", 64),
		ImageBytes:      123,
		SourceWidth:     4,
		SourceHeight:    4,
		WorkWidth:       4,
		WorkHeight:      4,
		Resized:         false,
		PreprocessMS:    1.5,
		GTBoxes:         [][4]float64{{0, 0, 2, 2}},
		GTAnnotationIDs: []int64{11},
		GTMaskAreas:     []int{4},
		Segmentation: cocosegresult.RunRecord{
			Text:            "<ref>person</ref><box><0><0><500><500><OBJ></box>",
			FinishReason:    "stop",
			PromptTokens:    10,
			GeneratedTokens: 5,
			ImageTokens:     42,
			DurationMS:      12.5,
			ParsedItems:     1,
			InvalidBoxes:    0,
			Count:           1,
			Masks:           1,
			Boxes:           [][4]float64{{0, 0, 2, 2}},
		},
		MaskInstances: inst,
	}
	r := &cocosegresult.Report{
		ReportEnvelope: eval.ReportEnvelope{
			EnvelopeVersion: eval.ReportEnvelopeVersion,
			ManifestSHA256:  frozenManifestSHA256,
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
		SchemaVersion: cocosegresult.SchemaVersion,
		Tool:          cocosegresult.ToolName,
		GeneratedAt:   "2026-12-30T00:00:00Z",
		Dataset: cocosegresult.DatasetInfo{
			Name:               cocosegresult.DatasetName,
			Source:             "COCO",
			ImageDir:           "models/coco/val2017",
			AnnotationsPath:    "models/coco/annotations/instances_val2017.json",
			AnnotationsSHA256:  strings.Repeat("a", 64),
			AnnotationFilter:   "category_id=1 and iscrowd=0",
			CategoryID:         1,
			CategoryName:       cocosegresult.QueryPerson,
			StagedImages:       1,
			Images:             1,
			ExcludedImages:     []cocosegresult.ExcludedImage{},
			GTImages:           1,
			EmptyGTImages:      0,
			GTPersons:          1,
			MaxPersonsPerImage: 1,
			GTMaskPixelsTotal:  4,
		},
		Protocol: cocosegresult.Protocol{
			Tasks:                 []string{"segmentation"},
			Query:                 cocosegresult.QueryPerson,
			MaxNewTokens:          cocosegresult.DefaultMaxNew,
			MaxWidth:              cocosegresult.DefaultMaxWidth,
			JPEGQuality:           cocosegresult.DefaultJPEGQuality,
			Preprocess:            "test preprocess",
			Temperature:           0,
			Seed:                  cocosegresult.DefaultSeed,
			MaskThreshold:         cocosegresult.MaskThreshold,
			MaskBoundaryTolerance: cocosegresult.MaskBoundaryTolerance,
			MaskMatchIOU:          cocosegresult.MaskMatchIOU,
			MaskDecodeProvider:    cocosegresult.DefaultMaskProvider,
			MaskDecodeChunkSize:   cocosegresult.DefaultMaskChunkSize,
			MaskDecodeThreads:     cocosegresult.DefaultMaskThreads,
			Rasterization:         cocosegresult.Rasterization,
			Matcher:               "test matcher",
			ResponseProtocol:      "wevisone-native",
		},
		Records:     []cocosegresult.Record{rec},
		Limitations: []string{"synthetic test report"},
	}
	r.Summary = cocosegresult.Summarize(r.Records)
	return r
}

func TestValidateReportPassesSynthetic(t *testing.T) {
	r := validReport(t)
	if err := validateReport(r); err != nil {
		t.Fatalf("validReport failed: %v", err)
	}
}

func TestValidateReportMutations(t *testing.T) {
	cases := []struct {
		name   string
		mutate func(*cocosegresult.Report)
		want   string
	}{
		{"schema", func(r *cocosegresult.Report) { r.SchemaVersion = "bad" }, "schema_version"},
		{"manifest", func(r *cocosegresult.Report) { r.ManifestSHA256 = strings.Repeat("0", 64) }, "does not match frozen Phase 24 manifest"},
		{"graph_contract", func(r *cocosegresult.Report) { r.Model.GraphContractVersion = "2" }, "graph_contract_version"},
		{"envelope_family", func(r *cocosegresult.Report) { r.Model.Family = "" }, "model.family is empty"},
		{"summary_f1", func(r *cocosegresult.Report) { r.Summary.MaskDetection.F1 = 0.5 }, "summary mismatch"},
		{"protocol_query", func(r *cocosegresult.Report) { r.Protocol.Query = "car" }, "protocol mismatch"},
		{"protocol_threads", func(r *cocosegresult.Report) { r.Protocol.MaskDecodeThreads = 8 }, "protocol mismatch"},
		{"limitations", func(r *cocosegresult.Report) { r.Limitations = nil }, "limitations must be documented"},
		{"duplicate_file", func(r *cocosegresult.Report) {
			r.Records = append(r.Records, r.Records[0])
			r.Dataset.StagedImages = 2
			r.Dataset.Images = 2
			r.Dataset.GTImages = 2
			r.Dataset.GTPersons = 2
			r.Dataset.GTMaskPixelsTotal = 8
			r.Summary = cocosegresult.Summarize(r.Records)
		}, "duplicate file"},
		{"image_sha", func(r *cocosegresult.Report) { r.Records[0].ImageSHA256 = "bad" }, "image_sha256"},
		{"work_dims", func(r *cocosegresult.Report) { r.Records[0].WorkWidth = 2 }, "work=2x4"},
		{"resized_flag", func(r *cocosegresult.Report) { r.Records[0].Resized = true }, "resized=true inconsistent"},
		{"gt_box", func(r *cocosegresult.Report) { r.Records[0].GTBoxes[0] = [4]float64{0, 0, 20, 2} }, "gt_boxes[0]"},
		{"gt_unsorted", func(r *cocosegresult.Report) {
			r.Records[0].GTBoxes = [][4]float64{{2, 0, 3, 1}, {0, 0, 2, 2}}
			r.Records[0].GTAnnotationIDs = []int64{12, 11}
			r.Records[0].GTMaskAreas = []int{1, 4}
		}, "not sorted deterministically"},
		{"gt_area_total", func(r *cocosegresult.Report) { r.Dataset.GTMaskPixelsTotal = 5 }, "dataset counts"},
		{"mask_count", func(r *cocosegresult.Report) { r.Records[0].Segmentation.Masks = 2 }, "segmentation masks=2 count=1"},
		{"run_parsed", func(r *cocosegresult.Report) { r.Records[0].Segmentation.ParsedItems = 5 }, "parsed_items"},
		{"run_invalid_negative", func(r *cocosegresult.Report) {
			r.Records[0].Segmentation.InvalidBoxes = -1
			r.Records[0].Segmentation.ParsedItems = 0
		}, "invalid_boxes"},
		{"run_box", func(r *cocosegresult.Report) { r.Records[0].Segmentation.Boxes[0] = [4]float64{-1, 0, 2, 2} }, "segmentation boxes[0]"},
		{"run_error", func(r *cocosegresult.Report) {
			r.Records[0].Segmentation.Error = "boom"
			r.Summary = cocosegresult.Summarize(r.Records)
		}, "run error"},
		{"instances_prf", func(r *cocosegresult.Report) { r.Records[0].MaskInstances.Precision = 0.5 }, "prf recorded"},
		{"instances_mean", func(r *cocosegresult.Report) { r.Records[0].MaskInstances.MeanIoU = 0.5 }, "means inconsistent"},
		{"instances_gt_area", func(r *cocosegresult.Report) { r.Records[0].MaskInstances.Matches[0].Metrics.GTArea++ }, "gt_area="},
		{"instances_low_iou", func(r *cocosegresult.Report) {
			r.Records[0].MaskInstances.Matches[0].Metrics.IoU = 0.25
			r.Records[0].MaskInstances.MeanIoU = 0.25
		}, "iou/dice"},
		{"dataset_counts", func(r *cocosegresult.Report) { r.Dataset.GTPersons = 2 }, "dataset counts"},
		{"staged_tally", func(r *cocosegresult.Report) { r.Dataset.StagedImages = 5 }, "staged_images"},
		{"excluded_nonhex", func(r *cocosegresult.Report) {
			r.Dataset.StagedImages = 2
			r.Dataset.ExcludedImages = []cocosegresult.ExcludedImage{{
				File: "bad.jpg", SHA256: strings.Repeat("z", 64), Bytes: 1, Reason: "truncated",
			}}
		}, "is not 64 lowercase hex"},
		{"excluded_evaluated_overlap", func(r *cocosegresult.Report) {
			r.Dataset.StagedImages = 2
			r.Dataset.ExcludedImages = []cocosegresult.ExcludedImage{{
				File: "000000000001.jpg", SHA256: strings.Repeat("b", 64), Bytes: 1, Reason: "truncated",
			}}
		}, "both evaluated and excluded"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			r := validReport(t)
			tc.mutate(r)
			err := validateReport(r)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("error=%v want substring %q", err, tc.want)
			}
		})
	}
}

func TestLoadReportClosedSchema(t *testing.T) {
	data, err := json.Marshal(validReport(t))
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	dir := t.TempDir()
	good := filepath.Join(dir, "good.json")
	if err := os.WriteFile(good, data, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, _, err := loadReport(good); err != nil {
		t.Fatalf("load good: %v", err)
	}
	unknown := filepath.Join(dir, "unknown.json")
	bad := strings.Replace(string(data), "{", `{"unknown_field":1,`, 1)
	if err := os.WriteFile(unknown, []byte(bad), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, _, err := loadReport(unknown); err == nil || !strings.Contains(err.Error(), "unknown field") {
		t.Fatalf("unknown field error=%v", err)
	}
	trailing := filepath.Join(dir, "trailing.json")
	if err := os.WriteFile(trailing, append(append([]byte(nil), data...), []byte("{}")...), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, _, err := loadReport(trailing); err == nil || !strings.Contains(err.Error(), "trailing JSON value") {
		t.Fatalf("trailing JSON error=%v", err)
	}
}

func TestFrozenReportPasses(t *testing.T) {
	_, thisFile, _, ok := runtime.Caller(0)
	if !ok {
		t.Fatal("runtime.Caller failed")
	}
	root := filepath.Clean(filepath.Join(filepath.Dir(thisFile), "../../.."))
	reportPath := filepath.Join(root, "tools/vlm_m28/out/coco_person_seg_staged96.json")
	rep, raw, err := loadReport(reportPath)
	if err != nil {
		t.Fatalf("load frozen report: %v", err)
	}
	if err := validateReport(rep); err != nil {
		t.Fatalf("frozen report failed validation: %v", err)
	}
	if rep.Dataset.StagedImages != 96 || rep.Dataset.Images != 94 || len(rep.Dataset.ExcludedImages) != 2 {
		t.Fatalf("frozen dataset staging=%d images=%d excluded=%d", rep.Dataset.StagedImages, rep.Dataset.Images, len(rep.Dataset.ExcludedImages))
	}
	if rep.Dataset.GTPersons != 212 || rep.Summary.MaskDetection.EvaluatedImages != 94 {
		t.Fatalf("frozen dataset/eval counts changed: gt=%d evaluated=%d", rep.Dataset.GTPersons, rep.Summary.MaskDetection.EvaluatedImages)
	}
	if rep.Summary.MaskDetection.PredInstances != 188 || rep.Summary.MaskDetection.TP != 139 ||
		rep.Summary.MaskDetection.FP != 49 || rep.Summary.MaskDetection.FN != 73 ||
		rep.Summary.MaskDetection.MatchedPairs != 139 {
		t.Fatalf("frozen headline mask counts changed: pred=%d tp=%d fp=%d fn=%d matched=%d",
			rep.Summary.MaskDetection.PredInstances, rep.Summary.MaskDetection.TP,
			rep.Summary.MaskDetection.FP, rep.Summary.MaskDetection.FN,
			rep.Summary.MaskDetection.MatchedPairs)
	}
	if rep.ManifestSHA256 != frozenManifestSHA256 {
		t.Fatalf("frozen manifest sha=%s", rep.ManifestSHA256)
	}
	if len(raw) == 0 {
		t.Fatal("empty frozen report bytes")
	}
}
