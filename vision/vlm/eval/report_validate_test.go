package eval

import (
	"encoding/json"
	"strings"
	"testing"
)

type validationDetectionReport struct {
	ReportEnvelope
	SchemaVersion   string                       `json:"schema_version"`
	Tool            string                       `json:"tool"`
	GeneratedAt     string                       `json:"generated_at"`
	Protocol        string                       `json:"protocol"`
	Prompt          string                       `json:"prompt"`
	PromptName      string                       `json:"prompt_name"`
	PreprocessWidth int                          `json:"preprocess_width"`
	PreprocessJPEGQ int                          `json:"preprocess_jpeg_quality"`
	MaxNewTokens    int                          `json:"max_new_tokens"`
	Temperature     float64                      `json:"temperature"`
	LoadMS          float64                      `json:"model_load_ms"`
	Runtime         reportRuntimeEvidence        `json:"runtime"`
	Datasets        map[string]*DetectionSummary `json:"datasets"`
	Notes           []string                     `json:"notes"`
}

type validationCapabilityReport struct {
	ReportEnvelope
	SchemaVersion  string                         `json:"schema_version"`
	Tool           string                         `json:"tool"`
	GeneratedAt    string                         `json:"generated_at"`
	Fixtures       string                         `json:"fixtures_manifest"`
	Runtime        reportRuntimeEvidence          `json:"runtime"`
	Summary        capabilitySummaryForValidation `json:"summary"`
	Cases          []capabilityCaseForValidation  `json:"cases"`
	ProtocolChecks []protocolCheckForValidation   `json:"protocol_checks"`
	Notes          []string                       `json:"notes"`
}

type validationMaskReport struct {
	ReportEnvelope
	SchemaVersion         string                  `json:"schema_version"`
	Tool                  string                  `json:"tool"`
	GeneratedAt           string                  `json:"generated_at"`
	Fixtures              string                  `json:"fixtures_manifest"`
	FixturesSHA           string                  `json:"fixtures_manifest_sha256"`
	MaxNewTokens          int                     `json:"max_new_tokens"`
	RejectWholeImageBoxes bool                    `json:"reject_whole_image_boxes"`
	Runtime               reportRuntimeEvidence   `json:"runtime"`
	Thresholds            MaskEvalOptions         `json:"thresholds"`
	Summary               *MaskSummary            `json:"summary"`
	ByTask                map[string]*MaskSummary `json:"by_task"`
	Notes                 []string                `json:"notes"`
}

func validValidationEnvelope() ReportEnvelope {
	return ReportEnvelope{
		EnvelopeVersion:    ReportEnvelopeVersion,
		ManifestSHA256:     strings.Repeat("a", 64),
		Model:              sampleModelFingerprint(),
		RuntimeFingerprint: sampleRuntimeFingerprint(),
	}
}

func validValidationRuntime(maskProvider string) reportRuntimeEvidence {
	strict := true
	cuda := true
	load := 12.5
	model := sampleModelFingerprint()
	return reportRuntimeEvidence{
		ModelDir:             "models/test",
		Policy:               "require_gpu",
		Variant:              "fp16",
		ActivationDType:      "float16",
		Provider:             "CUDAExecutionProvider",
		VisionProvider:       "CUDAExecutionProvider",
		EmbedProvider:        "CUDAExecutionProvider",
		DecoderProvider:      "CUDAExecutionProvider",
		MaskProvider:         maskProvider,
		StrictEP:             &strict,
		CUDAInitialized:      &cuda,
		ORTReportedVersion:   "1.32.0",
		ModelLoadMS:          &load,
		ArtifactID:           model.ArtifactID,
		GraphContractVersion: model.GraphContractVersion,
		ModelFamily:          model.Family,
		ModelRevision:        model.Revision,
	}
}

func buildValidationDetectionReport(t *testing.T) validationDetectionReport {
	t.Helper()
	recs := []DetectionRecord{
		{
			ID: 1, File: "a.jpg", W: 100, H: 100,
			GT: [][4]float64{{0.1, 0.1, 0.5, 0.5}}, GTCount: 1,
			PredPixels: [][4]float64{{0.1, 0.1, 0.5, 0.5}}, PredCount: 1,
			Parsed: &Parsed{Clean: true, Fmt: "native"}, Finish: "stop",
		},
		{
			ID: 2, File: "b.jpg", W: 100, H: 100,
			Parsed: &Parsed{Clean: true, Fmt: "native"}, Finish: "stop",
		},
	}
	sum := AggregateDetection("bench200", recs, true)
	sum.Prompt = "wevisone-native-detection"
	return validationDetectionReport{
		ReportEnvelope:  validValidationEnvelope(),
		SchemaVersion:   DetectionReportSchemaVersion,
		Tool:            DetectionReportTool,
		GeneratedAt:     "2026-12-29T00:00:00Z",
		Protocol:        "native",
		Prompt:          "Locate all the instances that match the following description: person.",
		PromptName:      "wevisone-native-detection",
		PreprocessWidth: 1280,
		PreprocessJPEGQ: 85,
		MaxNewTokens:    300,
		Temperature:     0,
		LoadMS:          10,
		Runtime:         validValidationRuntime(""),
		Datasets:        map[string]*DetectionSummary{"bench200": sum},
		Notes:           []string{"test report"},
	}
}

func buildValidationCapabilityReport() validationCapabilityReport {
	cases := []capabilityCaseForValidation{
		{ID: "ocr/a", Category: "ocr", Fixture: "a.png", Protocol: "wevisone-native", Via: "TaskOCR", ManifestVerified: true, Pass: true, PassReason: "ok", FinishReason: "stop"},
		{ID: "count/b", Category: "counting", Fixture: "b.png", Protocol: "wevisone-native", Via: "Generate", Pass: false, PassReason: "count mismatch", FinishReason: "stop"},
	}
	return validationCapabilityReport{
		ReportEnvelope: validValidationEnvelope(),
		SchemaVersion:  CapabilityReportSchemaVersion,
		Tool:           CapabilityReportTool,
		GeneratedAt:    "2026-12-29T00:00:00Z",
		Fixtures:       "tools/vlm_m5/capability/fixtures.json",
		Runtime:        validValidationRuntime(""),
		Summary: capabilitySummaryForValidation{
			Total: 2, Pass: 1,
			ByCategory: map[string]int{"ocr": 1, "counting": 1},
			PassCat:    map[string]int{"ocr": 1},
		},
		Cases: cases,
		ProtocolChecks: []protocolCheckForValidation{
			{ID: "protocol/empty_none", Check: "empty", Expected: "0 items", Actual: "items=0", Pass: true},
		},
		Notes: []string{"test report"},
	}
}

func buildValidationMaskReport(t *testing.T) validationMaskReport {
	t.Helper()
	mask := &MaskImage{Width: 4, Height: 4, Probabilities: make([]float32, 16)}
	for i := range mask.Probabilities {
		mask.Probabilities[i] = 1
	}
	inst, err := EvaluateMaskInstances([]*MaskImage{mask}, []*MaskImage{mask}, DefaultMaskEvalOptions())
	if err != nil {
		t.Fatalf("EvaluateMaskInstances: %v", err)
	}
	records := []MaskRecord{
		{
			ID: 1, File: "seg.png", Task: "segmentation", Query: "object", GTFile: "gt.png", GTMasks: 1,
			Width: 4, Height: 4, Threshold: 0.5, BoundaryTolerance: 2, MatchThreshold: 0.5,
			Masks: 1, ManifestVerified: true, Pass: true, PassReason: "matched=1/1", Instances: &inst,
			Metrics: &inst.Matches[0].Metrics, Finish: "stop",
		},
		{
			ID: 2, File: "matte.png", Task: "matting", Query: "object", GTFile: "gt2.png", GTMasks: 1,
			Width: 4, Height: 4, Threshold: 0.5, BoundaryTolerance: 2, MatchThreshold: 0.5,
			Masks: 1, ManifestVerified: false, Pass: true, PassReason: "matched=1/1", Instances: &inst,
			Finish: "stop",
		},
	}
	summary := AggregateMasks("mask_eval", records, true)
	byTask := map[string]*MaskSummary{
		"segmentation": AggregateMasks("segmentation", records[:1], false),
		"matting":      AggregateMasks("matting", records[1:], false),
	}
	return validationMaskReport{
		ReportEnvelope:        validValidationEnvelope(),
		SchemaVersion:         MaskReportSchemaVersion,
		Tool:                  MaskReportTool,
		GeneratedAt:           "2026-12-29T00:00:00Z",
		Fixtures:              "tools/vlm_m6/fixtures/mask_eval/manifest.json",
		FixturesSHA:           strings.Repeat("b", 64),
		MaxNewTokens:          64,
		RejectWholeImageBoxes: false,
		Runtime:               validValidationRuntime("cpu"),
		Thresholds:            DefaultMaskEvalOptions(),
		Summary:               summary,
		ByTask:                byTask,
		Notes:                 []string{"test report"},
	}
}

func mustMarshalReport(t *testing.T, v any) []byte {
	t.Helper()
	raw, err := json.Marshal(v)
	if err != nil {
		t.Fatalf("marshal report: %v", err)
	}
	return raw
}

func stripReportEnvelope(t *testing.T, raw []byte) []byte {
	t.Helper()
	var doc map[string]json.RawMessage
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatalf("unmarshal report map: %v", err)
	}
	for _, key := range []string{"envelope_version", "manifest_sha256", "model", "runtime_fingerprint", "failure_samples"} {
		delete(doc, key)
	}
	out, err := json.Marshal(doc)
	if err != nil {
		t.Fatalf("marshal stripped report: %v", err)
	}
	return out
}

func TestValidateReportAcceptsValidDocuments(t *testing.T) {
	det := mustMarshalReport(t, buildValidationDetectionReport(t))
	res, err := ValidateReport(det, ReportValidationOptions{RequireEnvelope: true})
	if err != nil {
		t.Fatalf("valid detection report rejected: %v", err)
	}
	if res.SchemaVersion != DetectionReportSchemaVersion || res.Tool != DetectionReportTool || !res.HasEnvelope || res.Datasets != 1 || res.Records != 2 {
		t.Fatalf("detection validation summary=%+v", res)
	}

	capRaw := mustMarshalReport(t, buildValidationCapabilityReport())
	res, err = ValidateReport(capRaw, ReportValidationOptions{RequireEnvelope: true})
	if err != nil {
		t.Fatalf("valid capability report rejected: %v", err)
	}
	if res.SchemaVersion != CapabilityReportSchemaVersion || res.Cases != 2 || !res.HasEnvelope {
		t.Fatalf("capability validation summary=%+v", res)
	}

	maskRaw := mustMarshalReport(t, buildValidationMaskReport(t))
	res, err = ValidateReport(maskRaw, ReportValidationOptions{RequireEnvelope: true})
	if err != nil {
		t.Fatalf("valid mask report rejected: %v", err)
	}
	if res.SchemaVersion != MaskReportSchemaVersion || res.Records != 2 || !res.HasEnvelope {
		t.Fatalf("mask validation summary=%+v", res)
	}

	legacy := stripReportEnvelope(t, det)
	if _, err := ValidateReport(legacy, ReportValidationOptions{RequireEnvelope: true}); err == nil || !strings.Contains(err.Error(), "missing report envelope") {
		t.Fatalf("strict legacy err=%v want missing envelope", err)
	}
	res, err = ValidateReport(legacy, ReportValidationOptions{})
	if err != nil {
		t.Fatalf("legacy detection report rejected in allow-legacy mode: %v", err)
	}
	if res.HasEnvelope {
		t.Fatalf("legacy report reported envelope present: %+v", res)
	}
}

func TestValidateReportRejectsMalformedAndUnknown(t *testing.T) {
	cases := []struct {
		name string
		raw  []byte
		want string
	}{
		{"non-object", []byte(`[]`), "must be a JSON object"},
		{"null", []byte(`null`), "must be a JSON object"},
		{"invalid-json", []byte(`{`), "invalid JSON"},
		{"empty", []byte(`   `), "must be a JSON object"},
		{"unknown-schema", []byte(`{"schema_version":"m9-unknown-v1","tool":"x","generated_at":"2026-12-29T00:00:00Z","notes":[],"runtime":{"model_dir":"m","policy":"p","variant":"v","activation_dtype":"float16","provider":"cpu","ort_reported_version":"1.32.0","strict_ep":true}}`), "unsupported schema_version"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := ValidateReport(tc.raw, ReportValidationOptions{})
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("err=%v want substring %q", err, tc.want)
			}
		})
	}

	badTool := buildValidationCapabilityReport()
	badTool.Tool = "tools/other"
	if _, err := ValidateReport(mustMarshalReport(t, badTool), ReportValidationOptions{RequireEnvelope: true}); err == nil || !strings.Contains(err.Error(), "tool=") {
		t.Fatalf("wrong tool err=%v", err)
	}
	badTime := buildValidationCapabilityReport()
	badTime.GeneratedAt = "not-a-time"
	if _, err := ValidateReport(mustMarshalReport(t, badTime), ReportValidationOptions{RequireEnvelope: true}); err == nil || !strings.Contains(err.Error(), "RFC3339") {
		t.Fatalf("bad generated_at err=%v", err)
	}
	badNotes := buildValidationCapabilityReport()
	badNotes.Notes = nil
	if _, err := ValidateReport(mustMarshalReport(t, badNotes), ReportValidationOptions{RequireEnvelope: true}); err == nil || !strings.Contains(err.Error(), "notes") {
		t.Fatalf("missing notes err=%v", err)
	}
	badRuntime := buildValidationCapabilityReport()
	badRuntime.Runtime.Provider = "cpu"
	if _, err := ValidateReport(mustMarshalReport(t, badRuntime), ReportValidationOptions{RequireEnvelope: true}); err == nil || !strings.Contains(err.Error(), "runtime_fingerprint") {
		t.Fatalf("runtime mismatch err=%v", err)
	}
	badSample := buildValidationCapabilityReport()
	badSample.FailureSamples = []FailureSample{{Category: "x", CaseID: "1"}}
	if _, err := ValidateReport(mustMarshalReport(t, badSample), ReportValidationOptions{RequireEnvelope: true}); err == nil || !strings.Contains(err.Error(), "reason") {
		t.Fatalf("bad failure sample err=%v", err)
	}
}

func TestValidateReportRejectsDetectionInconsistency(t *testing.T) {
	cases := []struct {
		name   string
		mutate func(*validationDetectionReport)
		want   string
	}{
		{"optimal-counts", func(r *validationDetectionReport) {
			r.Datasets["bench200"].Optimal.TP = 5
		}, "tp+fn"},
		{"prompt-name", func(r *validationDetectionReport) {
			r.Datasets["bench200"].Prompt = "other"
		}, "prompt_name"},
		{"errors-bound", func(r *validationDetectionReport) {
			r.Datasets["bench200"].Errors = 99
		}, "errors"},
		{"record-count", func(r *validationDetectionReport) {
			s := r.Datasets["bench200"]
			s.Records = s.Records[:1]
		}, "records length"},
		{"record-gt-count", func(r *validationDetectionReport) {
			r.Datasets["bench200"].Records[0].GTCount = 9
		}, "gt_count"},
		{"summary-rate", func(r *validationDetectionReport) {
			r.Datasets["bench200"].CountExactRate = 0.123
		}, "rates"},
		{"missing-protocol", func(r *validationDetectionReport) {
			r.Protocol = ""
		}, "protocol"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			rep := buildValidationDetectionReport(t)
			tc.mutate(&rep)
			_, err := ValidateReport(mustMarshalReport(t, rep), ReportValidationOptions{RequireEnvelope: true})
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("err=%v want substring %q", err, tc.want)
			}
		})
	}
}

func TestValidateReportRejectsCapabilityInconsistency(t *testing.T) {
	cases := []struct {
		name   string
		mutate func(*validationCapabilityReport)
		want   string
	}{
		{"summary-pass", func(r *validationCapabilityReport) {
			r.Summary.Pass = 2
		}, "summary.pass"},
		{"summary-total", func(r *validationCapabilityReport) {
			r.Summary.Total = 9
		}, "summary.total"},
		{"category-map", func(r *validationCapabilityReport) {
			r.Summary.ByCategory["ocr"] = 9
		}, "by_category_total"},
		{"pass-with-error", func(r *validationCapabilityReport) {
			r.Cases[0].Error = "boom"
		}, "carries an error"},
		{"pass-no-finish", func(r *validationCapabilityReport) {
			r.Cases[0].FinishReason = ""
		}, "finish_reason"},
		{"duplicate-case", func(r *validationCapabilityReport) {
			r.Cases[1].ID = r.Cases[0].ID
		}, "duplicate case id"},
		{"missing-reason", func(r *validationCapabilityReport) {
			r.Cases[1].PassReason = ""
		}, "pass_reason"},
		{"empty-checks", func(r *validationCapabilityReport) {
			r.ProtocolChecks = nil
		}, "protocol_checks"},
		{"duplicate-check", func(r *validationCapabilityReport) {
			r.ProtocolChecks = append(r.ProtocolChecks, r.ProtocolChecks[0])
		}, "duplicate protocol check"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			rep := buildValidationCapabilityReport()
			tc.mutate(&rep)
			_, err := ValidateReport(mustMarshalReport(t, rep), ReportValidationOptions{RequireEnvelope: true})
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("err=%v want substring %q", err, tc.want)
			}
		})
	}
}

func TestValidateReportRejectsMaskInconsistency(t *testing.T) {
	cases := []struct {
		name   string
		mutate func(*validationMaskReport)
		want   string
	}{
		{"summary-n", func(r *validationMaskReport) {
			r.Summary.N = 99
		}, "does not match records"},
		{"summary-mean", func(r *validationMaskReport) {
			r.Summary.IoU.Mean = 0.1
		}, "recomputed mask aggregation"},
		{"by-task-missing", func(r *validationMaskReport) {
			delete(r.ByTask, "matting")
		}, "by_task"},
		{"by-task-value", func(r *validationMaskReport) {
			r.ByTask["segmentation"].N = 99
		}, "by_task"},
		{"record-pass-no-instances", func(r *validationMaskReport) {
			r.Summary.Records[0].Instances = nil
		}, "without instances"},
		{"instance-counts", func(r *validationMaskReport) {
			r.Summary.Records[0].Instances.TP = 5
		}, "matched"},
		{"record-error-pass", func(r *validationMaskReport) {
			r.Summary.Records[1].Error = "boom"
		}, "pass=true"},
		{"record-threshold", func(r *validationMaskReport) {
			r.Summary.Records[0].Threshold = 0
		}, "threshold"},
		{"thresholds-boundary", func(r *validationMaskReport) {
			r.Thresholds.BoundaryTolerance = -1
		}, "boundary_tolerance"},
		{"fixtures-sha", func(r *validationMaskReport) {
			r.FixturesSHA = "abc"
		}, "fixtures_manifest_sha256"},
		{"mask-provider", func(r *validationMaskReport) {
			r.Runtime.MaskProvider = ""
		}, "mask_provider"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			rep := buildValidationMaskReport(t)
			tc.mutate(&rep)
			_, err := ValidateReport(mustMarshalReport(t, rep), ReportValidationOptions{RequireEnvelope: true})
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("err=%v want substring %q", err, tc.want)
			}
		})
	}
}
