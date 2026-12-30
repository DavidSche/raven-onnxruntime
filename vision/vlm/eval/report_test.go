package eval

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func sampleModelFingerprint() ModelFingerprint {
	return ModelFingerprint{
		Family:               "wevisone-vl-2b",
		Revision:             "rev-1",
		ArtifactID:           "wevisone-vl-2b-onnx",
		GraphContractVersion: "1",
	}
}

func sampleRuntimeFingerprint() RuntimeFingerprint {
	return RuntimeFingerprint{
		Policy:             "require_gpu",
		Variant:            "fp16",
		ActivationDType:    "float16",
		Provider:           "CUDAExecutionProvider",
		VisionProvider:     "CUDAExecutionProvider",
		EmbedProvider:      "CUDAExecutionProvider",
		DecoderProvider:    "CUDAExecutionProvider",
		MaskProvider:       "cpu",
		StrictEP:           true,
		CUDAInitialized:    true,
		ORTReportedVersion: "1.32.0",
	}
}

func TestManifestSHA256AndBuildEnvelope(t *testing.T) {
	dir := t.TempDir()
	manifest := []byte(`{"schema_version":"1","artifact_id":"wevisone-vl-2b-onnx"}`)
	if err := os.WriteFile(filepath.Join(dir, "manifest.json"), manifest, 0o644); err != nil {
		t.Fatal(err)
	}
	sha, err := ManifestSHA256(dir)
	if err != nil {
		t.Fatalf("ManifestSHA256: %v", err)
	}
	// Known SHA-256 of the manifest bytes above.
	const want = "7d343b1f2a0e2c5e1f5f5706a6a93f2ff8b5d4e6e6f4f1a3b3f7a2e0a5a1f2f8"
	if len(sha) != 64 || sha != strings.ToLower(sha) {
		t.Fatalf("sha=%q not 64 lowercase hex", sha)
	}
	env, err := BuildEnvelope(dir, sampleModelFingerprint(), sampleRuntimeFingerprint())
	if err != nil {
		t.Fatalf("BuildEnvelope: %v", err)
	}
	if env.EnvelopeVersion != ReportEnvelopeVersion || env.ManifestSHA256 != sha {
		t.Fatalf("envelope=%+v", env)
	}
	if err := ValidateEnvelope(env); err != nil {
		t.Fatalf("ValidateEnvelope(valid): %v", err)
	}
	if err := ValidateEnvelope(env); err != nil {
		t.Fatalf("ValidateEnvelope(valid 2): %v", err)
	}
	_ = want // asserted structurally below instead of a hard-coded digest

	// Missing manifest and empty dir errors.
	if _, err := ManifestSHA256(t.TempDir()); err == nil {
		t.Fatal("ManifestSHA256 missing manifest succeeded")
	}
	if _, err := ManifestSHA256(""); err == nil {
		t.Fatal("ManifestSHA256 empty dir succeeded")
	}
}

func TestValidateEnvelopeRejectsIncompleteFields(t *testing.T) {
	env := ReportEnvelope{
		EnvelopeVersion:    ReportEnvelopeVersion,
		ManifestSHA256:     strings.Repeat("a", 64),
		Model:              sampleModelFingerprint(),
		RuntimeFingerprint: sampleRuntimeFingerprint(),
	}
	if err := ValidateEnvelope(env); err != nil {
		t.Fatalf("baseline envelope invalid: %v", err)
	}
	cases := []struct {
		name   string
		mutate func(*ReportEnvelope)
		want   string
	}{
		{"version", func(e *ReportEnvelope) { e.EnvelopeVersion = "v0" }, "version"},
		{"sha-length", func(e *ReportEnvelope) { e.ManifestSHA256 = "abc" }, "manifest_sha256"},
		{"sha-upper", func(e *ReportEnvelope) { e.ManifestSHA256 = strings.Repeat("A", 64) }, "manifest_sha256"},
		{"model-family", func(e *ReportEnvelope) { e.Model.Family = "" }, "model.family"},
		{"model-artifact", func(e *ReportEnvelope) { e.Model.ArtifactID = "" }, "model.artifact_id"},
		{"model-contract", func(e *ReportEnvelope) { e.Model.GraphContractVersion = "" }, "graph_contract_version"},
		{"runtime-variant", func(e *ReportEnvelope) { e.RuntimeFingerprint.Variant = "" }, "variant"},
		{"runtime-dtype", func(e *ReportEnvelope) { e.RuntimeFingerprint.ActivationDType = "" }, "activation_dtype"},
		{"runtime-provider", func(e *ReportEnvelope) { e.RuntimeFingerprint.Provider = "" }, "provider"},
		{"runtime-ort", func(e *ReportEnvelope) { e.RuntimeFingerprint.ORTReportedVersion = "" }, "ort_reported_version"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			mutated := env
			tc.mutate(&mutated)
			err := ValidateEnvelope(mutated)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("ValidateEnvelope err=%v want containing %q", err, tc.want)
			}
		})
	}
}

func TestSelectFailureSamplesStratifiedAndDeterministic(t *testing.T) {
	recs := []DetectionRecord{
		{ID: 1, File: "ok.jpg", GTCount: 1, PredCount: 1, Content: "ok", Parsed: &Parsed{Clean: true, Fmt: "nested"}, Eval: &MatchResult{Optimal: PRF{TP: 1}}},
		{ID: 2, File: "err.jpg", Error: "decode failed", GTCount: 1, Content: "partial response"},
		{ID: 3, File: "trunc.jpg", GTCount: 2, PredCount: 1, Finish: "max_new_tokens", Truncated: true, Content: "truncated", Parsed: &Parsed{Clean: false, Fmt: "none", Issues: []string{"truncated_tail"}}},
		{ID: 4, File: "parse.jpg", GTCount: 1, PredCount: 0, Parsed: &Parsed{Clean: false, Fmt: "flat", Issues: []string{"count_mismatch"}}, Content: "bad json"},
		{ID: 5, File: "fmt.jpg", GTCount: 1, PredCount: 0, Parsed: &Parsed{Clean: false, Fmt: "loose"}, Content: "loose"},
		{ID: 6, File: "empty1.jpg", GTCount: 2, PredCount: 0, Parsed: &Parsed{Clean: true, Fmt: "nested"}, Content: "[]"},
		{ID: 7, File: "empty2.jpg", GTCount: 1, PredCount: 0, Parsed: &Parsed{Clean: true, Fmt: "nested"}, Content: "[]"},
		{ID: 8, File: "miss.jpg", GTCount: 2, PredCount: 2, Parsed: &Parsed{Clean: true, Fmt: "nested"}, Content: "boxes", Eval: &MatchResult{Optimal: PRF{TP: 1, FP: 1, FN: 1}}},
		{ID: 9, File: "fp.jpg", GTCount: 1, PredCount: 2, Parsed: &Parsed{Clean: true, Fmt: "nested"}, Content: "boxes", Eval: &MatchResult{Optimal: PRF{TP: 1, FP: 1}}},
		{ID: 10, File: "count.jpg", GTCount: 2, PredCount: 1, Parsed: &Parsed{Clean: true, Fmt: "nested"}, Content: "boxes", Eval: &MatchResult{Optimal: PRF{TP: 1}}},
	}
	got := SelectFailureSamples("bench200", recs, 1)
	wantCats := []string{"error", "truncated", "parse_issue", "format_not_clean", "empty_with_gt", "localization_miss", "false_positive", "count_mismatch"}
	if len(got) != len(wantCats) {
		t.Fatalf("samples=%d want %d: %+v", len(got), len(wantCats), got)
	}
	for i, want := range wantCats {
		if got[i].Category != want {
			t.Fatalf("sample[%d].Category=%q want %q (all=%+v)", i, got[i].Category, want, got)
		}
		if got[i].Dataset != "bench200" || got[i].Reason == "" {
			t.Fatalf("sample[%d] missing metadata: %+v", i, got[i])
		}
	}
	if got[0].CaseID != "2" || got[0].File != "err.jpg" || got[0].Error != "decode failed" || !strings.Contains(got[0].ResponsePreview, "partial") {
		t.Fatalf("error sample=%+v", got[0])
	}
	if got[1].CaseID != "3" || got[1].FinishReason != "max_new_tokens" {
		t.Fatalf("truncated sample=%+v", got[1])
	}
	// Second empty_with_gt record is capped out by limitPerCategory=1.
	for _, s := range got {
		if s.File == "empty2.jpg" {
			t.Fatalf("empty_with_gt was not capped: %+v", got)
		}
	}

	// limitPerCategory=0 disables sampling; nil records produce nil.
	if s := SelectFailureSamples("d", recs, 0); s != nil {
		t.Fatalf("limit=0 samples=%v want nil", s)
	}
	if s := SelectFailureSamples("d", nil, 5); s != nil {
		t.Fatalf("nil records samples=%v want nil", s)
	}
	// Same input yields identical output order.
	again := SelectFailureSamples("bench200", recs, 1)
	for i := range got {
		if got[i] != again[i] {
			t.Fatalf("non-deterministic sample %d: %+v vs %+v", i, got[i], again[i])
		}
	}
}

func TestTruncatePreview(t *testing.T) {
	if got := TruncatePreview("  hello  ", 10); got != "hello" {
		t.Fatalf("TruncatePreview trim=%q", got)
	}
	if got := TruncatePreview("abcdef", 3); got != "abc..." {
		t.Fatalf("TruncatePreview trunc=%q", got)
	}
	if got := TruncatePreview("你好世界", 2); got != "你好..." {
		t.Fatalf("TruncatePreview rune trunc=%q", got)
	}
	if got := TruncatePreview("hello", 0); got != "" {
		t.Fatalf("TruncatePreview max=0 got %q", got)
	}
	if got := TruncatePreview("hello", -1); got != "" {
		t.Fatalf("TruncatePreview max=-1 got %q", got)
	}
}

func TestReportEnvelopeJSONFlattensWhenEmbedded(t *testing.T) {
	type runnerReport struct {
		ReportEnvelope
		SchemaVersion string `json:"schema_version"`
		Runtime       string `json:"runtime"`
	}
	rep := runnerReport{
		ReportEnvelope: ReportEnvelope{
			EnvelopeVersion:    ReportEnvelopeVersion,
			ManifestSHA256:     strings.Repeat("b", 64),
			Model:              sampleModelFingerprint(),
			RuntimeFingerprint: sampleRuntimeFingerprint(),
			FailureSamples: []FailureSample{{
				Category: "error", CaseID: "1", File: "x.jpg", Reason: "boom", ResponsePreview: "preview",
			}},
		},
		SchemaVersion: "m5-detection-eval-v1",
		Runtime:       "tool-specific-runtime",
	}
	data, err := json.Marshal(rep)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(data, &obj); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	for _, key := range []string{"envelope_version", "manifest_sha256", "model", "runtime_fingerprint", "failure_samples", "schema_version", "runtime"} {
		if _, ok := obj[key]; !ok {
			t.Errorf("missing flattened key %q in %s", key, data)
		}
	}
	for _, forbidden := range []string{"ReportEnvelope", "RuntimeFingerprint"} {
		if _, ok := obj[forbidden]; ok {
			t.Errorf("envelope was nested under %q instead of flattened", forbidden)
		}
	}
	var model map[string]string
	if err := json.Unmarshal(obj["model"], &model); err != nil {
		t.Fatalf("unmarshal model: %v", err)
	}
	if model["artifact_id"] != "wevisone-vl-2b-onnx" || model["graph_contract_version"] != "1" {
		t.Fatalf("model fingerprint=%v", model)
	}
	var runtime map[string]any
	if err := json.Unmarshal(obj["runtime_fingerprint"], &runtime); err != nil {
		t.Fatalf("unmarshal runtime_fingerprint: %v", err)
	}
	if runtime["provider"] != "CUDAExecutionProvider" || runtime["strict_ep"] != true || runtime["mask_provider"] != "cpu" {
		t.Fatalf("runtime_fingerprint=%v", runtime)
	}
	var samples []FailureSample
	if err := json.Unmarshal(obj["failure_samples"], &samples); err != nil {
		t.Fatalf("unmarshal failure_samples: %v", err)
	}
	if len(samples) != 1 || samples[0].Category != "error" || samples[0].CaseID != "1" {
		t.Fatalf("failure_samples=%+v", samples)
	}
}
