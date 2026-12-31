package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/DavidSche/raven-onnxruntime/tools/vlm_m33/internal/pipeline"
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

func validReport(t *testing.T) *pipeline.Report {
	t.Helper()
	inst, err := eval.EvaluateMaskInstances(
		[]*eval.MaskImage{squareMask(4, 4, 0, 0, 2, 2)},
		[]*eval.MaskImage{squareMask(4, 4, 0, 0, 2, 2)},
		eval.DefaultMaskEvalOptions(),
	)
	if err != nil {
		t.Fatalf("EvaluateMaskInstances: %v", err)
	}
	sha := strings.Repeat("a", 64)
	boxRun := func(text string, parsed int, boxes [][4]float64) pipeline.RunRecord {
		return pipeline.RunRecord{
			Text: text, FinishReason: "stop",
			PromptTokens: 10, GeneratedTokens: 5, ImageTokens: 3, DurationMS: 12.5,
			ParsedItems: parsed, InvalidBoxes: 0, Count: len(boxes), Masks: 0, Boxes: boxes,
		}
	}
	rec := pipeline.Record{
		File: "000000000001.jpg", ImageSHA256: sha, ImageBytes: 123,
		SourceWidth: 4, SourceHeight: 4, WorkWidth: 4, WorkHeight: 4, Resized: false,
		PreprocessMS: 1.5,
		GTBoxes:      [][4]float64{{0, 0, 2, 2}}, GTAnnotationIDs: []int64{11}, GTMaskAreas: []int{4},
		Detection: boxRun("<ref>person</ref><box><0><0><500><500></box>", 1, [][4]float64{{0, 0, 2, 2}}),
		Count:     boxRun("<ref>person</ref><box><0><0><500><500></box>", 1, [][4]float64{{0, 0, 2, 2}}),
		Segmentation: pipeline.RunRecord{
			Text: "<ref>person</ref><box><0><0><500><500><OBJ></box>", FinishReason: "stop",
			PromptTokens: 10, GeneratedTokens: 5, ImageTokens: 42, DurationMS: 12.5,
			ParsedItems: 1, InvalidBoxes: 0, Count: 1, Masks: 1,
			Boxes: [][4]float64{{0, 0, 2, 2}},
		},
		MaskInstances: inst,
	}
	r := &pipeline.Report{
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
		SchemaVersion: pipeline.SchemaVersion,
		Tool:          pipeline.ToolName,
		Method:        pipeline.Method,
		GeneratedAt:   "2026-12-31T00:00:00Z",
		Dataset: pipeline.DatasetInfo{
			Name: pipeline.DatasetName, Source: "COCO 2017 val instances annotations (human-annotated)",
			ImageDir: "models/coco/val2017", AnnotationsPath: "models/coco/annotations/instances_val2017.json",
			AnnotationsSHA256: sha, SelectionRule: pipeline.SelectionRule,
			AnnotationFilter: "category_id=1 and iscrowd=0",
			CategoryID:       1, CategoryName: pipeline.DefaultCategory,
			StagedImages: 1, Images: 1,
			ExcludedImages: []pipeline.ExcludedImage{},
			GTImages:       1, EmptyGTImages: 0, GTInstances: 1,
			MaxInstancesPerImage: 1, GTMaskPixelsTotal: 4,
		},
		Protocol: pipeline.Protocol{
			Tasks:                 pipeline.Tasks(),
			Query:                 pipeline.DefaultCategory,
			MaxNewTokens:          pipeline.DefaultMaxNew,
			MaxWidth:              pipeline.DefaultMaxWidth,
			JPEGQuality:           pipeline.DefaultJPEGQuality,
			Preprocess:            pipeline.PreprocessContract,
			Temperature:           0,
			Seed:                  pipeline.DefaultSeed,
			BoxMatchIOU:           pipeline.BoxMatchIOU,
			MaskThreshold:         pipeline.MaskThreshold,
			MaskBoundaryTolerance: pipeline.MaskBoundaryTolerance,
			MaskMatchIOU:          pipeline.MaskMatchIOU,
			MaskDecodeProvider:    pipeline.DefaultMaskProvider,
			MaskDecodeChunkSize:   pipeline.DefaultMaskChunkSize,
			MaskDecodeThreads:     pipeline.DefaultMaskThreads,
			Rasterization:         pipeline.Rasterization,
			PromptBuilder:         pipeline.PromptBuilder,
			Matcher:               pipeline.MatcherContract,
			ResponseProtocol:      "wevisone-native",
		},
		Records: []pipeline.Record{rec},
	}
	r.Limitations = pipeline.BuildLimitations(&r.Dataset)
	r.Summary = pipeline.Summarize(r.Records)
	return r
}

func TestValidateReportPassesSynthetic(t *testing.T) {
	if err := validateReport(validReport(t)); err != nil {
		t.Fatalf("validReport failed: %v", err)
	}
}

func TestValidateReportMutations(t *testing.T) {
	cases := []struct {
		name   string
		mutate func(*pipeline.Report)
		want   string
	}{
		{"schema", func(r *pipeline.Report) { r.SchemaVersion = "bad" }, "schema_version"},
		{"method", func(r *pipeline.Report) { r.Method = "offline" }, "method="},
		{"manifest", func(r *pipeline.Report) { r.ManifestSHA256 = strings.Repeat("0", 64) }, "does not match frozen Phase 24 manifest"},
		{"graph_contract", func(r *pipeline.Report) { r.Model.GraphContractVersion = "2" }, "graph_contract_version"},
		{"envelope_family", func(r *pipeline.Report) { r.Model.Family = "" }, "model.family is empty"},
		{"summary_masks", func(r *pipeline.Report) { r.Summary.MaskDetection.F1 = 0.5 }, "summary mismatch"},
		{"protocol_query", func(r *pipeline.Report) { r.Protocol.Query = "car" }, "protocol mismatch"},
		{"limitations", func(r *pipeline.Report) { r.Limitations = nil }, "limitations must be documented"},
		{"duplicate_file", func(r *pipeline.Report) {
			r.Records = append(r.Records, r.Records[0])
			r.Dataset.StagedImages = 2
			r.Dataset.Images = 2
			r.Dataset.GTImages = 2
			r.Dataset.GTInstances = 2
			r.Dataset.GTMaskPixelsTotal = 8
			r.Summary = pipeline.Summarize(r.Records)
		}, "duplicate file"},
		{"image_sha", func(r *pipeline.Report) { r.Records[0].ImageSHA256 = "bad" }, "image_sha256"},
		{"work_dims", func(r *pipeline.Report) { r.Records[0].WorkWidth = 2 }, "work=2x4"},
		{"detection_parsed", func(r *pipeline.Report) { r.Records[0].Detection.ParsedItems = 9 }, "parsed_items"},
		{"count_box", func(r *pipeline.Report) { r.Records[0].Count.Boxes[0] = [4]float64{-1, 0, 2, 2} }, "count boxes[0]"},
		{"seg_masks", func(r *pipeline.Report) { r.Records[0].Segmentation.Masks = 2 }, "segmentation masks=2 count=1"},
		{"instances_prf", func(r *pipeline.Report) { r.Records[0].MaskInstances.Precision = 0.5 }, "prf recorded"},
		{"excluded_nonhex", func(r *pipeline.Report) {
			r.Dataset.StagedImages = 2
			r.Dataset.ExcludedImages = []pipeline.ExcludedImage{{
				File: "bad.jpg", SHA256: strings.Repeat("z", 64), Bytes: 1, Reason: "truncated",
			}}
		}, "is not 64 lowercase hex"},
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
	dir := t.TempDir()
	path := filepath.Join(dir, "report.json")
	data, err := json.Marshal(validReport(t))
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatalf("write: %v", err)
	}
	if _, _, err := loadReport(path); err != nil {
		t.Fatalf("load valid: %v", err)
	}
	// Unknown field must be rejected by closed schema decode.
	var obj map[string]any
	if err := json.Unmarshal(data, &obj); err != nil {
		t.Fatalf("unmarshal object: %v", err)
	}
	obj["unexpected_field"] = true
	bad, err := json.Marshal(obj)
	if err != nil {
		t.Fatalf("marshal bad: %v", err)
	}
	if err := os.WriteFile(path, bad, 0o644); err != nil {
		t.Fatalf("write bad: %v", err)
	}
	if _, _, err := loadReport(path); err == nil || !strings.Contains(err.Error(), "unknown field") {
		t.Fatalf("unknown field error=%v", err)
	}
	// Trailing JSON value must be rejected.
	if err := os.WriteFile(path, append(data, []byte("\n{}")...), 0o644); err != nil {
		t.Fatalf("write trailing: %v", err)
	}
	if _, _, err := loadReport(path); err == nil || !strings.Contains(err.Error(), "trailing JSON value") {
		t.Fatalf("trailing JSON error=%v", err)
	}
}

func TestRunBindsExpectedSHAAndManifest(t *testing.T) {
	dir := t.TempDir()
	r := validReport(t)
	data, err := json.Marshal(r)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	path := filepath.Join(dir, "report.json")
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatalf("write: %v", err)
	}
	sha := sha256Hex(data)
	if err := run(path, sha, "", frozenManifestSHA256); err != nil {
		t.Fatalf("run valid expected sha: %v", err)
	}
	if err := run(path, strings.Repeat("0", 64), "", ""); err == nil || !strings.Contains(err.Error(), "report sha256=") {
		t.Fatalf("expected sha mismatch error, got %v", err)
	}
	// Manifest binding: a manifest file with the frozen hash must not match a
	// report bound to a different hash.
	manifestPath := filepath.Join(dir, "manifest.json")
	if err := os.WriteFile(manifestPath, []byte("frozen manifest bytes"), 0o644); err != nil {
		t.Fatalf("write manifest: %v", err)
	}
	if err := run(path, "", manifestPath, ""); err == nil || !strings.Contains(err.Error(), "manifest sha256=") {
		t.Fatalf("expected manifest mismatch error, got %v", err)
	}
}

func TestFrozenReportPasses(t *testing.T) {
	_, thisFile, _, ok := runtime.Caller(0)
	if !ok {
		t.Fatal("runtime.Caller failed")
	}
	root := filepath.Clean(filepath.Join(filepath.Dir(thisFile), "../../.."))
	reportPath := filepath.Join(root, "tools/vlm_m33/out/coco_dataset_pipeline_staged96.json")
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
	if rep.Dataset.GTInstances != 212 || rep.Dataset.GTImages != 51 || rep.Dataset.EmptyGTImages != 43 {
		t.Fatalf("frozen dataset gt counts: total=%d nonempty=%d empty=%d", rep.Dataset.GTInstances, rep.Dataset.GTImages, rep.Dataset.EmptyGTImages)
	}
	if rep.Summary.Errors != 0 || rep.Summary.Images != 94 {
		t.Fatalf("frozen summary images=%d errors=%d", rep.Summary.Images, rep.Summary.Errors)
	}
	d := rep.Summary.Detection
	if d.EvaluatedImages != 94 || d.PredictedBoxes != 216 || d.TP != 161 || d.FP != 55 || d.FN != 51 {
		t.Fatalf("frozen detection counts changed: eval=%d pred=%d tp=%d fp=%d fn=%d", d.EvaluatedImages, d.PredictedBoxes, d.TP, d.FP, d.FN)
	}
	c := rep.Summary.Count
	if c.ExactImages != 35 || c.PredTotal != 385 || c.GTTotal != 212 || len(rep.Summary.CountByGT) != 4 {
		t.Fatalf("frozen count summary changed: exact=%d pred=%d gt=%d buckets=%d", c.ExactImages, c.PredTotal, c.GTTotal, len(rep.Summary.CountByGT))
	}
	m := rep.Summary.MaskDetection
	if m.EvaluatedImages != 94 || m.PredInstances != 188 || m.GTInstances != 212 ||
		m.TP != 139 || m.FP != 49 || m.FN != 73 || m.MatchedPairs != 139 {
		t.Fatalf("frozen headline mask counts changed: eval=%d pred=%d gt=%d tp=%d fp=%d fn=%d matched=%d",
			m.EvaluatedImages, m.PredInstances, m.GTInstances, m.TP, m.FP, m.FN, m.MatchedPairs)
	}
	if rep.ManifestSHA256 != frozenManifestSHA256 {
		t.Fatalf("frozen manifest sha=%s", rep.ManifestSHA256)
	}
	if len(raw) == 0 {
		t.Fatal("empty frozen report bytes")
	}
}
