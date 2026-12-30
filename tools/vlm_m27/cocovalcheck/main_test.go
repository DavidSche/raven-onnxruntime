package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/DavidSche/raven-onnxruntime/tools/vlm_m27/internal/cocoresult"
	"github.com/DavidSche/raven-onnxruntime/vision/vlm/eval"
)

func validReport() *cocoresult.Report {
	run := cocoresult.RunRecord{
		Text:            "<ref>person</ref><box><100><125><500><625></box><|im_end|>",
		FinishReason:    "stop",
		PromptTokens:    10,
		GeneratedTokens: 5,
		ImageTokens:     42,
		DurationMS:      1.25,
		ParsedItems:     1,
		InvalidBoxes:    0,
		Count:           1,
		Boxes:           [][4]float64{{10, 10, 50, 50}},
	}
	r := &cocoresult.Report{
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
		SchemaVersion: cocoresult.SchemaVersion,
		Tool:          cocoresult.ToolName,
		GeneratedAt:   "2026-12-30T00:00:00Z",
		Dataset: cocoresult.DatasetInfo{
			Name:               cocoresult.DatasetName,
			Source:             "COCO",
			ImageDir:           "models/coco/val2017",
			AnnotationsPath:    "models/coco/annotations/instances_val2017.json",
			AnnotationsSHA256:  strings.Repeat("a", 64),
			AnnotationFilter:   "category_id=1 and iscrowd=0",
			CategoryID:         1,
			CategoryName:       cocoresult.QueryPerson,
			StagedImages:       1,
			Images:             1,
			ExcludedImages:     []cocoresult.ExcludedImage{},
			GTImages:           1,
			EmptyGTImages:      0,
			GTPersons:          1,
			MaxPersonsPerImage: 1,
		},
		Protocol: cocoresult.Protocol{
			Tasks:            []string{"detection", "count_box"},
			Query:            cocoresult.QueryPerson,
			MaxNewTokens:     cocoresult.DefaultMaxNew,
			MaxWidth:         cocoresult.DefaultMaxWidth,
			JPEGQuality:      cocoresult.DefaultJPEGQuality,
			Preprocess:       "test",
			Temperature:      0,
			Seed:             cocoresult.DefaultSeed,
			BoxMatchIOU:      cocoresult.BoxMatchIOU,
			Matcher:          "test",
			ResponseProtocol: "wevisone-native",
		},
		Records: []cocoresult.Record{
			{
				File:         "a.jpg",
				ImageSHA256:  strings.Repeat("a", 64),
				ImageBytes:   123,
				SourceWidth:  100,
				SourceHeight: 80,
				WorkWidth:    100,
				WorkHeight:   80,
				Resized:      false,
				PreprocessMS: 1.5,
				GTBoxes:      [][4]float64{{10, 10, 50, 50}},
				Detection:    run,
				Count:        run,
			},
		},
		Limitations: []string{"synthetic test report"},
	}
	r.Summary = cocoresult.Summarize(r.Records)
	return r
}

func TestValidateReportPassesSynthetic(t *testing.T) {
	r := validReport()
	if err := validateReport(r); err != nil {
		t.Fatalf("validReport failed: %v", err)
	}
}

func TestValidateReportMutations(t *testing.T) {
	cases := []struct {
		name   string
		mutate func(*cocoresult.Report)
		want   string
	}{
		{"schema", func(r *cocoresult.Report) { r.SchemaVersion = "bad" }, "schema_version"},
		{"manifest", func(r *cocoresult.Report) { r.ManifestSHA256 = strings.Repeat("0", 64) }, "does not match frozen Phase 24 manifest"},
		{"graph_contract", func(r *cocoresult.Report) { r.Model.GraphContractVersion = "2" }, "graph_contract_version"},
		{"envelope_family", func(r *cocoresult.Report) { r.Model.Family = "" }, "model.family is empty"},
		{"summary_precision", func(r *cocoresult.Report) { r.Summary.Detection.Precision = 0.5 }, "summary mismatch"},
		{"protocol_query", func(r *cocoresult.Report) { r.Protocol.Query = "car" }, "protocol mismatch"},
		{"limitations", func(r *cocoresult.Report) { r.Limitations = nil }, "limitations must be documented"},
		{"duplicate_file", func(r *cocoresult.Report) {
			r.Records = append(r.Records, r.Records[0])
			r.Dataset.StagedImages = 2
			r.Dataset.Images = 2
			r.Dataset.GTImages = 2
			r.Dataset.GTPersons = 2
			r.Summary = cocoresult.Summarize(r.Records)
		}, "duplicate file"},
		{"image_sha", func(r *cocoresult.Report) { r.Records[0].ImageSHA256 = "bad" }, "image_sha256"},
		{"work_dims", func(r *cocoresult.Report) { r.Records[0].WorkWidth = 50 }, "work=50x80 want bench target"},
		{"resized_flag", func(r *cocoresult.Report) { r.Records[0].Resized = true }, "resized=true inconsistent"},
		{"gt_box", func(r *cocoresult.Report) {
			r.Records[0].GTBoxes[0] = [4]float64{0, 0, 200, 50}
			r.Summary = cocoresult.Summarize(r.Records)
		}, "gt_boxes[0]"},
		{"detection_count", func(r *cocoresult.Report) { r.Records[0].Detection.Count = 2 }, "detection count=2 boxes=1"},
		{"detection_parsed", func(r *cocoresult.Report) { r.Records[0].Detection.ParsedItems = 5 }, "detection parsed_items"},
		{"count_invalid_negative", func(r *cocoresult.Report) { r.Records[0].Count.InvalidBoxes = -1; r.Records[0].Count.ParsedItems = 0 }, "count invalid_boxes"},
		{"detection_box", func(r *cocoresult.Report) {
			r.Records[0].Detection.Boxes[0] = [4]float64{-1, 0, 20, 20}
			r.Summary = cocoresult.Summarize(r.Records)
		}, "detection boxes[0]"},
		{"run_error", func(r *cocoresult.Report) {
			r.Records[0].Detection.Error = "boom"
			r.Summary = cocoresult.Summarize(r.Records)
		}, "frozen report has 1 errors"},
		{"dataset_counts", func(r *cocoresult.Report) { r.Dataset.GTPersons = 2 }, "dataset counts"},
		{"staged_tally", func(r *cocoresult.Report) { r.Dataset.StagedImages = 5 }, "staged_images"},
		{"excluded_nonhex", func(r *cocoresult.Report) {
			r.Dataset.StagedImages = 2
			r.Dataset.ExcludedImages = []cocoresult.ExcludedImage{{
				File: "bad.jpg", SHA256: strings.Repeat("z", 64), Bytes: 1, Reason: "truncated",
			}}
		}, "is not 64 lowercase hex"},
		{"excluded_evaluated_overlap", func(r *cocoresult.Report) {
			r.Dataset.StagedImages = 2
			r.Dataset.ExcludedImages = []cocoresult.ExcludedImage{{
				File: "a.jpg", SHA256: strings.Repeat("b", 64), Bytes: 1, Reason: "truncated",
			}}
		}, "both evaluated and excluded"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			r := validReport()
			tc.mutate(r)
			err := validateReport(r)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("error=%v want substring %q", err, tc.want)
			}
		})
	}
}

func TestLoadReportClosedSchema(t *testing.T) {
	data, err := json.Marshal(validReport())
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
	reportPath := filepath.Join(root, "tools/vlm_m27/out/coco_person_val_staged96.json")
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
	if rep.Dataset.GTPersons != 212 || rep.Summary.Detection.TP != 161 || rep.Summary.Count.ExactImages != 35 {
		t.Fatalf("frozen headline metrics changed: gt=%d tp=%d exact=%d", rep.Dataset.GTPersons, rep.Summary.Detection.TP, rep.Summary.Count.ExactImages)
	}
	if rep.ManifestSHA256 != frozenManifestSHA256 {
		t.Fatalf("frozen manifest sha=%s", rep.ManifestSHA256)
	}
	if len(raw) == 0 {
		t.Fatal("empty frozen report bytes")
	}
}
