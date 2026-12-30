package eval

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"reflect"
	"sort"
	"strings"
	"time"
)

// Evaluation report schema_version identifiers recognized by ValidateReport.
const (
	DetectionReportSchemaVersion  = "m5-detection-eval-v1"
	CapabilityReportSchemaVersion = "m5-capability-v1"
	MaskReportSchemaVersion       = "m6-mask-eval-v1"
)

// Evaluation report tool identifiers expected for each schema_version.
const (
	DetectionReportTool  = "tools/vlm_m5/evalrunner"
	CapabilityReportTool = "tools/vlm_m5/capability"
	MaskReportTool       = "tools/vlm_m6/eval_masks"
)

// ReportValidationOptions controls ValidateReport.
type ReportValidationOptions struct {
	// RequireEnvelope rejects reports that do not carry the shared
	// ReportEnvelope fields. When false, pre-envelope historical reports are
	// validated structurally while reports that do carry envelope fields still
	// have the full envelope validated.
	RequireEnvelope bool
}

// ReportValidation summarizes a validated evaluation report document.
type ReportValidation struct {
	SchemaVersion  string
	Tool           string
	ReportType     string
	HasEnvelope    bool
	Levels         []string
	Precision      string
	Samples        int
	Pass           bool
	Datasets       int
	Cases          int
	Records        int
	FailureSamples int
}

type reportRuntimeEvidence struct {
	ModelDir             string   `json:"model_dir"`
	Policy               string   `json:"policy"`
	Variant              string   `json:"variant"`
	ActivationDType      string   `json:"activation_dtype"`
	Provider             string   `json:"provider"`
	VisionProvider       string   `json:"vision_provider"`
	EmbedProvider        string   `json:"embed_provider"`
	DecoderProvider      string   `json:"decoder_provider"`
	MaskProvider         string   `json:"mask_provider"`
	StrictEP             *bool    `json:"strict_ep"`
	CUDAInitialized      *bool    `json:"cuda_initialized"`
	ORTReportedVersion   string   `json:"ort_reported_version"`
	ModelLoadMS          *float64 `json:"model_load_ms"`
	ArtifactID           string   `json:"artifact_id"`
	GraphContractVersion string   `json:"graph_contract_version"`
	ModelFamily          string   `json:"model_family"`
	ModelRevision        string   `json:"model_revision"`
}

type capabilitySummaryForValidation struct {
	Total      int            `json:"total"`
	Pass       int            `json:"pass"`
	ByCategory map[string]int `json:"by_category_total"`
	PassCat    map[string]int `json:"by_category_pass"`
}

type capabilityCaseForValidation struct {
	ID               string `json:"id"`
	Category         string `json:"category"`
	Fixture          string `json:"fixture"`
	Protocol         string `json:"protocol"`
	Via              string `json:"via"`
	ManifestVerified bool   `json:"manifest_verified"`
	Pass             bool   `json:"pass"`
	PassReason       string `json:"pass_reason"`
	FinishReason     string `json:"finish_reason"`
	Error            string `json:"error"`
}

type protocolCheckForValidation struct {
	ID       string `json:"id"`
	Check    string `json:"check"`
	Expected string `json:"expected"`
	Actual   string `json:"actual"`
	Pass     bool   `json:"pass"`
}

// ValidateReport decodes and validates a serialized evaluation report document
// (detection benchmark, capability benchmark, or mask evaluation) against its
// declared schema_version, the shared report envelope contract, and
// cross-field consistency invariants. Invalid, malformed, or contradictory
// reports are rejected (fail-closed).
func ValidateReport(raw []byte, opts ReportValidationOptions) (ReportValidation, error) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || trimmed[0] != '{' {
		return ReportValidation{}, fmt.Errorf("report validation: document must be a JSON object")
	}
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(trimmed, &fields); err != nil {
		return ReportValidation{}, fmt.Errorf("report validation: invalid JSON: %w", err)
	}
	if fields == nil {
		return ReportValidation{}, fmt.Errorf("report validation: document must be a JSON object")
	}

	hasEnvelope := false
	for _, key := range []string{"envelope_version", "manifest_sha256", "model", "runtime_fingerprint", "failure_samples"} {
		if _, ok := fields[key]; ok {
			hasEnvelope = true
			break
		}
	}
	isArtifactReport, err := isArtifactValidationReport(fields)
	if err != nil {
		return ReportValidation{}, err
	}
	if isArtifactReport {
		if hasEnvelope {
			return ReportValidation{}, fmt.Errorf("%s: must not include evaluation report envelope fields", artifactReportPrefix)
		}
		return validateArtifactValidationReport(fields)
	}
	var env ReportEnvelope
	if hasEnvelope || opts.RequireEnvelope {
		if !hasEnvelope {
			return ReportValidation{}, fmt.Errorf("report validation: missing report envelope (%s fields are required)", ReportEnvelopeVersion)
		}
		if err := json.Unmarshal(trimmed, &env); err != nil {
			return ReportValidation{}, fmt.Errorf("report validation: decode report envelope: %w", err)
		}
		if err := ValidateEnvelope(env); err != nil {
			return ReportValidation{}, fmt.Errorf("report validation: %w", err)
		}
		if err := reportValidateFailureSamples(env.FailureSamples); err != nil {
			return ReportValidation{}, err
		}
	}

	schemaVersion, err := reportRequiredString(fields, "schema_version", "report")
	if err != nil {
		return ReportValidation{}, err
	}
	tool, err := reportRequiredString(fields, "tool", "report")
	if err != nil {
		return ReportValidation{}, err
	}
	generatedAt, err := reportRequiredString(fields, "generated_at", "report")
	if err != nil {
		return ReportValidation{}, err
	}
	if _, err := time.Parse(time.RFC3339, generatedAt); err != nil {
		return ReportValidation{}, fmt.Errorf("report validation: generated_at %q is not RFC3339: %w", generatedAt, err)
	}
	if err := reportValidateNotes(fields, "report"); err != nil {
		return ReportValidation{}, err
	}
	runtimeEvidence, err := reportValidateRuntime(fields, hasEnvelope, env)
	if err != nil {
		return ReportValidation{}, err
	}

	out := ReportValidation{
		SchemaVersion:  schemaVersion,
		Tool:           tool,
		HasEnvelope:    hasEnvelope,
		FailureSamples: len(env.FailureSamples),
	}
	switch schemaVersion {
	case DetectionReportSchemaVersion:
		if tool != DetectionReportTool {
			return ReportValidation{}, fmt.Errorf("report validation: tool=%q want %q for schema %s", tool, DetectionReportTool, schemaVersion)
		}
		out.Datasets, out.Records, err = validateDetectionReport(fields, hasEnvelope)
	case CapabilityReportSchemaVersion:
		if tool != CapabilityReportTool {
			return ReportValidation{}, fmt.Errorf("report validation: tool=%q want %q for schema %s", tool, CapabilityReportTool, schemaVersion)
		}
		out.Cases, err = validateCapabilityReport(fields)
	case MaskReportSchemaVersion:
		if tool != MaskReportTool {
			return ReportValidation{}, fmt.Errorf("report validation: tool=%q want %q for schema %s", tool, MaskReportTool, schemaVersion)
		}
		if strings.TrimSpace(runtimeEvidence.MaskProvider) == "" {
			return ReportValidation{}, fmt.Errorf("report validation: mask report runtime.mask_provider is empty")
		}
		out.Records, err = validateMaskReport(fields)
	default:
		return ReportValidation{}, fmt.Errorf("report validation: unsupported schema_version %q", schemaVersion)
	}
	if err != nil {
		return ReportValidation{}, err
	}
	return out, nil
}

func reportRequiredString(fields map[string]json.RawMessage, key, ctx string) (string, error) {
	var s string
	if err := reportDecodeRequired(fields, key, ctx, &s); err != nil {
		return "", err
	}
	if strings.TrimSpace(s) == "" {
		return "", fmt.Errorf("report validation: %s.%s is empty", ctx, key)
	}
	return s, nil
}

func reportDecodeRequired(fields map[string]json.RawMessage, key, ctx string, out any) error {
	raw, ok := fields[key]
	if !ok {
		return fmt.Errorf("report validation: %s is missing required field %q", ctx, key)
	}
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return fmt.Errorf("report validation: %s.%s must not be null", ctx, key)
	}
	if err := json.Unmarshal(trimmed, out); err != nil {
		return fmt.Errorf("report validation: %s.%s: %w", ctx, key, err)
	}
	return nil
}

func reportValidateNotes(fields map[string]json.RawMessage, ctx string) error {
	raw, ok := fields["notes"]
	if !ok {
		return fmt.Errorf("report validation: %s is missing required field %q", ctx, "notes")
	}
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || trimmed[0] != '[' {
		return fmt.Errorf("report validation: %s.notes must be a JSON array", ctx)
	}
	var notes []string
	if err := json.Unmarshal(trimmed, &notes); err != nil {
		return fmt.Errorf("report validation: %s.notes: %w", ctx, err)
	}
	return nil
}

func reportValidateFailureSamples(samples []FailureSample) error {
	for i, s := range samples {
		label := fmt.Sprintf("failure_samples[%d]", i)
		if strings.TrimSpace(s.Category) == "" {
			return fmt.Errorf("report validation: %s.category is empty", label)
		}
		if strings.TrimSpace(s.CaseID) == "" {
			return fmt.Errorf("report validation: %s.case_id is empty", label)
		}
		if strings.TrimSpace(s.Reason) == "" {
			return fmt.Errorf("report validation: %s.reason is empty", label)
		}
	}
	return nil
}

func reportValidateRuntime(fields map[string]json.RawMessage, hasEnvelope bool, env ReportEnvelope) (reportRuntimeEvidence, error) {
	var rt reportRuntimeEvidence
	if err := reportDecodeRequired(fields, "runtime", "report", &rt); err != nil {
		return rt, err
	}
	required := []struct {
		name, value string
	}{
		{"model_dir", rt.ModelDir},
		{"policy", rt.Policy},
		{"variant", rt.Variant},
		{"activation_dtype", rt.ActivationDType},
		{"provider", rt.Provider},
		{"ort_reported_version", rt.ORTReportedVersion},
	}
	for _, f := range required {
		if strings.TrimSpace(f.value) == "" {
			return rt, fmt.Errorf("report validation: report.runtime.%s is empty", f.name)
		}
	}
	if rt.StrictEP == nil {
		return rt, fmt.Errorf("report validation: report.runtime.strict_ep is missing")
	}
	if rt.ModelLoadMS != nil && (math.IsNaN(*rt.ModelLoadMS) || math.IsInf(*rt.ModelLoadMS, 0) || *rt.ModelLoadMS < 0) {
		return rt, fmt.Errorf("report validation: report.runtime.model_load_ms must be a finite non-negative number")
	}
	if !hasEnvelope {
		return rt, nil
	}
	rf := env.RuntimeFingerprint
	checks := []struct {
		name, got, want string
	}{
		{"policy", rt.Policy, rf.Policy},
		{"variant", rt.Variant, rf.Variant},
		{"activation_dtype", rt.ActivationDType, rf.ActivationDType},
		{"provider", rt.Provider, rf.Provider},
		{"vision_provider", rt.VisionProvider, rf.VisionProvider},
		{"embed_provider", rt.EmbedProvider, rf.EmbedProvider},
		{"decoder_provider", rt.DecoderProvider, rf.DecoderProvider},
		{"ort_reported_version", rt.ORTReportedVersion, rf.ORTReportedVersion},
	}
	for _, c := range checks {
		if c.got != c.want {
			return rt, fmt.Errorf("report validation: runtime.%s=%q does not match runtime_fingerprint=%q", c.name, c.got, c.want)
		}
	}
	if rt.MaskProvider != "" && rt.MaskProvider != rf.MaskProvider {
		return rt, fmt.Errorf("report validation: runtime.mask_provider=%q does not match runtime_fingerprint=%q", rt.MaskProvider, rf.MaskProvider)
	}
	if *rt.StrictEP != rf.StrictEP {
		return rt, fmt.Errorf("report validation: runtime.strict_ep=%t does not match runtime_fingerprint=%t", *rt.StrictEP, rf.StrictEP)
	}
	if rt.CUDAInitialized != nil && *rt.CUDAInitialized != rf.CUDAInitialized {
		return rt, fmt.Errorf("report validation: runtime.cuda_initialized=%t does not match runtime_fingerprint=%t", *rt.CUDAInitialized, rf.CUDAInitialized)
	}
	modelChecks := []struct {
		name, got, want string
	}{
		{"artifact_id", rt.ArtifactID, env.Model.ArtifactID},
		{"graph_contract_version", rt.GraphContractVersion, env.Model.GraphContractVersion},
		{"model_family", rt.ModelFamily, env.Model.Family},
		{"model_revision", rt.ModelRevision, env.Model.Revision},
	}
	for _, c := range modelChecks {
		if c.got != "" && c.got != c.want {
			return rt, fmt.Errorf("report validation: runtime.%s=%q does not match model=%q", c.name, c.got, c.want)
		}
	}
	return rt, nil
}

func validateDetectionReport(fields map[string]json.RawMessage, hasEnvelope bool) (datasets, records int, err error) {
	protocol, present, err := reportOptionalString(fields, "protocol", "report")
	if err != nil {
		return 0, 0, err
	}
	if present {
		if protocol != "native" && protocol != "json" {
			return 0, 0, fmt.Errorf("report validation: protocol=%q must be native or json", protocol)
		}
	} else if hasEnvelope {
		return 0, 0, fmt.Errorf("report validation: envelope report is missing required field %q", "protocol")
	}
	prompt, err := reportRequiredString(fields, "prompt", "report")
	if err != nil {
		return 0, 0, err
	}
	_ = prompt
	promptName, err := reportRequiredString(fields, "prompt_name", "report")
	if err != nil {
		return 0, 0, err
	}
	var preprocessWidth, preprocessQuality, maxNewTokens int
	if err := reportDecodeRequired(fields, "preprocess_width", "report", &preprocessWidth); err != nil {
		return 0, 0, err
	}
	if preprocessWidth <= 0 {
		return 0, 0, fmt.Errorf("report validation: preprocess_width=%d must be > 0", preprocessWidth)
	}
	if err := reportDecodeRequired(fields, "preprocess_jpeg_quality", "report", &preprocessQuality); err != nil {
		return 0, 0, err
	}
	if preprocessQuality < 1 || preprocessQuality > 100 {
		return 0, 0, fmt.Errorf("report validation: preprocess_jpeg_quality=%d must be in [1,100]", preprocessQuality)
	}
	if err := reportDecodeRequired(fields, "max_new_tokens", "report", &maxNewTokens); err != nil {
		return 0, 0, err
	}
	if maxNewTokens <= 0 {
		return 0, 0, fmt.Errorf("report validation: max_new_tokens=%d must be > 0", maxNewTokens)
	}
	var temperature float64
	if err := reportDecodeRequired(fields, "temperature", "report", &temperature); err != nil {
		return 0, 0, err
	}
	if math.IsNaN(temperature) || math.IsInf(temperature, 0) || temperature < 0 {
		return 0, 0, fmt.Errorf("report validation: temperature=%g must be finite and >= 0", temperature)
	}
	var loadMS float64
	if err := reportDecodeRequired(fields, "model_load_ms", "report", &loadMS); err != nil {
		return 0, 0, err
	}
	if math.IsNaN(loadMS) || math.IsInf(loadMS, 0) || loadMS < 0 {
		return 0, 0, fmt.Errorf("report validation: model_load_ms=%g must be finite and >= 0", loadMS)
	}

	rawDatasets, ok := fields["datasets"]
	if !ok {
		return 0, 0, fmt.Errorf("report validation: report is missing required field %q", "datasets")
	}
	var datasetFields map[string]json.RawMessage
	if err := json.Unmarshal(rawDatasets, &datasetFields); err != nil || datasetFields == nil {
		return 0, 0, fmt.Errorf("report validation: report.datasets must be a JSON object")
	}
	if len(datasetFields) == 0 {
		return 0, 0, fmt.Errorf("report validation: report.datasets is empty")
	}
	keys := make([]string, 0, len(datasetFields))
	for key := range datasetFields {
		keys = append(keys, key)
	}
	sort.Strings(keys)
	totalRecords := 0
	for _, key := range keys {
		rawSummary := datasetFields[key]
		ctx := "datasets." + key
		var summaryFields map[string]json.RawMessage
		if err := json.Unmarshal(rawSummary, &summaryFields); err != nil || summaryFields == nil {
			return 0, 0, fmt.Errorf("report validation: %s must be a JSON object", ctx)
		}
		var sum DetectionSummary
		if err := json.Unmarshal(rawSummary, &sum); err != nil {
			return 0, 0, fmt.Errorf("report validation: %s: %w", ctx, err)
		}
		if sum.Dataset != key {
			return 0, 0, fmt.Errorf("report validation: %s.dataset=%q does not match key %q", ctx, sum.Dataset, key)
		}
		if strings.TrimSpace(sum.Prompt) == "" {
			return 0, 0, fmt.Errorf("report validation: %s.prompt is empty", ctx)
		}
		if promptName != "" && sum.Prompt != promptName {
			return 0, 0, fmt.Errorf("report validation: %s.prompt=%q does not match report.prompt_name=%q", ctx, sum.Prompt, promptName)
		}
		if sum.N < 0 || sum.GTTotal < 0 || sum.PredTotal < 0 || sum.EmptyGTImages < 0 || sum.EmptyPred < 0 {
			return 0, 0, fmt.Errorf("report validation: %s has negative counts", ctx)
		}
		if sum.Errors < 0 || sum.Errors > sum.N {
			return 0, 0, fmt.Errorf("report validation: %s.errors=%d must be in [0,n=%d]", ctx, sum.Errors, sum.N)
		}
		if sum.PrimaryMatch != "opt" && sum.PrimaryMatch != "greedy" {
			return 0, 0, fmt.Errorf("report validation: %s.primary_match=%q must be opt or greedy", ctx, sum.PrimaryMatch)
		}
		if err := validateReportPRF(ctx+".optimal", sum.Optimal, sum.GTTotal, sum.PredTotal); err != nil {
			return 0, 0, err
		}
		if err := validateReportPRF(ctx+".greedy", sum.Greedy, sum.GTTotal, sum.PredTotal); err != nil {
			return 0, 0, err
		}
		var recs []DetectionRecord
		if rawRecs, ok := summaryFields["records"]; ok {
			trimmed := bytes.TrimSpace(rawRecs)
			if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
				return 0, 0, fmt.Errorf("report validation: %s.records must not be null", ctx)
			}
			if err := json.Unmarshal(trimmed, &recs); err != nil {
				return 0, 0, fmt.Errorf("report validation: %s.records: %w", ctx, err)
			}
			if len(recs) != sum.N {
				return 0, 0, fmt.Errorf("report validation: %s.n=%d does not match records length %d", ctx, sum.N, len(recs))
			}
			for i := range recs {
				rec := &recs[i]
				rctx := fmt.Sprintf("%s.records[%d]", ctx, i)
				if strings.TrimSpace(rec.File) == "" {
					return 0, 0, fmt.Errorf("report validation: %s.file is empty", rctx)
				}
				if rec.GTCount < 0 || rec.GTCount != len(rec.GT) {
					return 0, 0, fmt.Errorf("report validation: %s.gt_count=%d does not match gt length %d", rctx, rec.GTCount, len(rec.GT))
				}
				if rec.PredCount < 0 || rec.PredCount != len(rec.PredPixels) {
					return 0, 0, fmt.Errorf("report validation: %s.pred_count=%d does not match pred length %d", rctx, rec.PredCount, len(rec.PredPixels))
				}
			}
			totalRecords += len(recs)
			recomputed := AggregateDetection(key, recs, false)
			if err := validateDetectionSummaryConsistency(ctx, &sum, recomputed); err != nil {
				return 0, 0, err
			}
		}
	}
	return len(keys), totalRecords, nil
}

func reportOptionalString(fields map[string]json.RawMessage, key, ctx string) (string, bool, error) {
	raw, ok := fields[key]
	if !ok {
		return "", false, nil
	}
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return "", true, fmt.Errorf("report validation: %s.%s must not be null", ctx, key)
	}
	var s string
	if err := json.Unmarshal(trimmed, &s); err != nil {
		return "", true, fmt.Errorf("report validation: %s.%s: %w", ctx, key, err)
	}
	return s, true, nil
}

func validateReportPRF(label string, got MatchPRF, gtTotal, predTotal int) error {
	if got.TP < 0 || got.FP < 0 || got.FN < 0 {
		return fmt.Errorf("report validation: %s has negative counts", label)
	}
	if got.TP+got.FN != gtTotal {
		return fmt.Errorf("report validation: %s tp+fn=%d does not match gt_total=%d", label, got.TP+got.FN, gtTotal)
	}
	if got.TP+got.FP != predTotal {
		return fmt.Errorf("report validation: %s tp+fp=%d does not match pred_total=%d", label, got.TP+got.FP, predTotal)
	}
	want := MakePRF(got.TP, got.FP, got.FN)
	if !reportAlmostEqual(got.Precision, want.Precision) || !reportAlmostEqual(got.Recall, want.Recall) || !reportAlmostEqual(got.F1, want.F1) {
		return fmt.Errorf("report validation: %s precision/recall/f1=(%g,%g,%g) do not match counts (want %g,%g,%g)",
			label, got.Precision, got.Recall, got.F1, want.Precision, want.Recall, want.F1)
	}
	return nil
}

func reportAlmostEqual(a, b float64) bool {
	if math.IsNaN(a) || math.IsNaN(b) || math.IsInf(a, 0) || math.IsInf(b, 0) {
		return false
	}
	return math.Abs(a-b) <= 1e-9
}

func validateDetectionSummaryConsistency(ctx string, got, recomputed *DetectionSummary) error {
	if got.N != recomputed.N {
		return fmt.Errorf("report validation: %s.n=%d does not match recomputed %d", ctx, got.N, recomputed.N)
	}
	if got.GTTotal != recomputed.GTTotal || got.PredTotal != recomputed.PredTotal {
		return fmt.Errorf("report validation: %s totals gt/pred=%d/%d do not match recomputed %d/%d",
			ctx, got.GTTotal, got.PredTotal, recomputed.GTTotal, recomputed.PredTotal)
	}
	if got.EmptyGTImages != recomputed.EmptyGTImages || got.EmptyPred != recomputed.EmptyPred || got.Errors != recomputed.Errors {
		return fmt.Errorf("report validation: %s empty/error counts do not match recomputed summary", ctx)
	}
	if !reportAlmostEqual(got.EmptyPredRate, recomputed.EmptyPredRate) ||
		!reportAlmostEqual(got.CountExactRate, recomputed.CountExactRate) ||
		!reportAlmostEqual(got.CountMAE, recomputed.CountMAE) ||
		!reportAlmostEqual(got.FormatCleanRate, recomputed.FormatCleanRate) {
		return fmt.Errorf("report validation: %s rates do not match recomputed summary", ctx)
	}
	if got.Optimal != recomputed.Optimal || got.Greedy != recomputed.Greedy {
		return fmt.Errorf("report validation: %s optimal/greedy metrics do not match recomputed summary", ctx)
	}
	if !reflect.DeepEqual(got.ParseFmtCounts, recomputed.ParseFmtCounts) || !reflect.DeepEqual(got.ParseIssues, recomputed.ParseIssues) {
		return fmt.Errorf("report validation: %s parse counts do not match recomputed summary", ctx)
	}
	if !reflect.DeepEqual(got.SizeRecall, recomputed.SizeRecall) {
		return fmt.Errorf("report validation: %s size_recall does not match recomputed summary", ctx)
	}
	if !reflect.DeepEqual(got.CountBuckets, recomputed.CountBuckets) || !reflect.DeepEqual(got.Resolution, recomputed.Resolution) {
		return fmt.Errorf("report validation: %s stratifications do not match recomputed summary", ctx)
	}
	return nil
}

func validateCapabilityReport(fields map[string]json.RawMessage) (int, error) {
	if _, err := reportRequiredString(fields, "fixtures_manifest", "report"); err != nil {
		return 0, err
	}
	var summary capabilitySummaryForValidation
	if err := reportDecodeRequired(fields, "summary", "report", &summary); err != nil {
		return 0, err
	}
	var cases []capabilityCaseForValidation
	if err := reportDecodeRequired(fields, "cases", "report", &cases); err != nil {
		return 0, err
	}
	var checks []protocolCheckForValidation
	if err := reportDecodeRequired(fields, "protocol_checks", "report", &checks); err != nil {
		return 0, err
	}
	if len(cases) == 0 {
		return 0, fmt.Errorf("report validation: report.cases is empty")
	}
	if len(checks) == 0 {
		return 0, fmt.Errorf("report validation: report.protocol_checks is empty")
	}
	if summary.Total != len(cases) {
		return 0, fmt.Errorf("report validation: summary.total=%d does not match cases length %d", summary.Total, len(cases))
	}
	if summary.Pass < 0 || summary.Pass > summary.Total {
		return 0, fmt.Errorf("report validation: summary.pass=%d must be in [0,total=%d]", summary.Pass, summary.Total)
	}
	byCat := map[string]int{}
	passCat := map[string]int{}
	seenIDs := map[string]bool{}
	passCount := 0
	for i, c := range cases {
		ctx := fmt.Sprintf("cases[%d]", i)
		if strings.TrimSpace(c.ID) == "" || strings.TrimSpace(c.Category) == "" ||
			strings.TrimSpace(c.Fixture) == "" || strings.TrimSpace(c.Protocol) == "" || strings.TrimSpace(c.Via) == "" {
			return 0, fmt.Errorf("report validation: %s is missing id/category/fixture/protocol/via", ctx)
		}
		if seenIDs[c.ID] {
			return 0, fmt.Errorf("report validation: duplicate case id %q", c.ID)
		}
		seenIDs[c.ID] = true
		if strings.TrimSpace(c.PassReason) == "" {
			return 0, fmt.Errorf("report validation: %s.pass_reason is empty", ctx)
		}
		if c.Pass {
			if strings.TrimSpace(c.Error) != "" {
				return 0, fmt.Errorf("report validation: passing case %q carries an error", c.ID)
			}
			if strings.TrimSpace(c.FinishReason) == "" {
				return 0, fmt.Errorf("report validation: passing case %q has empty finish_reason", c.ID)
			}
			passCount++
			passCat[c.Category]++
		}
		byCat[c.Category]++
	}
	if summary.Pass != passCount {
		return 0, fmt.Errorf("report validation: summary.pass=%d does not match passing cases %d", summary.Pass, passCount)
	}
	if summary.ByCategory == nil || summary.PassCat == nil {
		return 0, fmt.Errorf("report validation: summary category maps must not be null")
	}
	if !reflect.DeepEqual(summary.ByCategory, byCat) {
		return 0, fmt.Errorf("report validation: summary.by_category_total does not match cases")
	}
	if !reflect.DeepEqual(summary.PassCat, passCat) {
		return 0, fmt.Errorf("report validation: summary.by_category_pass does not match cases")
	}
	checkIDs := map[string]bool{}
	for i, c := range checks {
		ctx := fmt.Sprintf("protocol_checks[%d]", i)
		if strings.TrimSpace(c.ID) == "" || strings.TrimSpace(c.Check) == "" ||
			strings.TrimSpace(c.Expected) == "" || strings.TrimSpace(c.Actual) == "" {
			return 0, fmt.Errorf("report validation: %s is missing id/check/expected/actual", ctx)
		}
		if checkIDs[c.ID] {
			return 0, fmt.Errorf("report validation: duplicate protocol check id %q", c.ID)
		}
		checkIDs[c.ID] = true
	}
	return len(cases), nil
}

func validateMaskReport(fields map[string]json.RawMessage) (int, error) {
	if _, err := reportRequiredString(fields, "fixtures_manifest", "report"); err != nil {
		return 0, err
	}
	fixturesSHA, err := reportRequiredString(fields, "fixtures_manifest_sha256", "report")
	if err != nil {
		return 0, err
	}
	if !manifestSHA256Pattern.MatchString(fixturesSHA) {
		return 0, fmt.Errorf("report validation: fixtures_manifest_sha256 must be 64 lowercase hex chars, got %q", fixturesSHA)
	}
	var maxNewTokens int
	if err := reportDecodeRequired(fields, "max_new_tokens", "report", &maxNewTokens); err != nil {
		return 0, err
	}
	if maxNewTokens <= 0 {
		return 0, fmt.Errorf("report validation: max_new_tokens=%d must be > 0", maxNewTokens)
	}
	var rejectWhole bool
	if err := reportDecodeRequired(fields, "reject_whole_image_boxes", "report", &rejectWhole); err != nil {
		return 0, err
	}
	_ = rejectWhole

	var thresholdFields map[string]json.RawMessage
	rawThresholds, ok := fields["thresholds"]
	if !ok {
		return 0, fmt.Errorf("report validation: report is missing required field %q", "thresholds")
	}
	if err := json.Unmarshal(rawThresholds, &thresholdFields); err != nil || thresholdFields == nil {
		return 0, fmt.Errorf("report validation: report.thresholds must be a JSON object")
	}
	for _, key := range []string{"threshold", "boundary_tolerance", "match_iou_threshold"} {
		if _, ok := thresholdFields[key]; !ok {
			return 0, fmt.Errorf("report validation: report.thresholds is missing %q", key)
		}
	}
	var opts MaskEvalOptions
	if err := json.Unmarshal(rawThresholds, &opts); err != nil {
		return 0, fmt.Errorf("report validation: report.thresholds: %w", err)
	}
	if opts.Threshold <= 0 || opts.Threshold > 1 {
		return 0, fmt.Errorf("report validation: thresholds.threshold=%g must be in (0,1]", opts.Threshold)
	}
	if opts.BoundaryTolerance < 0 {
		return 0, fmt.Errorf("report validation: thresholds.boundary_tolerance=%d must be >= 0", opts.BoundaryTolerance)
	}
	if opts.MatchThreshold <= 0 || opts.MatchThreshold > 1 {
		return 0, fmt.Errorf("report validation: thresholds.match_iou_threshold=%g must be in (0,1]", opts.MatchThreshold)
	}

	var summaryFields map[string]json.RawMessage
	rawSummary, ok := fields["summary"]
	if !ok {
		return 0, fmt.Errorf("report validation: report is missing required field %q", "summary")
	}
	if err := json.Unmarshal(rawSummary, &summaryFields); err != nil || summaryFields == nil {
		return 0, fmt.Errorf("report validation: report.summary must be a JSON object")
	}
	rawRecords, ok := summaryFields["records"]
	if !ok {
		return 0, fmt.Errorf("report validation: report.summary is missing required field %q", "records")
	}
	trimmedRecords := bytes.TrimSpace(rawRecords)
	if len(trimmedRecords) == 0 || bytes.Equal(trimmedRecords, []byte("null")) {
		return 0, fmt.Errorf("report validation: report.summary.records must not be null")
	}
	var records []MaskRecord
	if err := json.Unmarshal(trimmedRecords, &records); err != nil {
		return 0, fmt.Errorf("report validation: report.summary.records: %w", err)
	}
	var summary MaskSummary
	if err := json.Unmarshal(rawSummary, &summary); err != nil {
		return 0, fmt.Errorf("report validation: report.summary: %w", err)
	}
	if summary.N != len(records) {
		return 0, fmt.Errorf("report validation: summary.n=%d does not match records length %d", summary.N, len(records))
	}
	seenRecordIDs := map[int]bool{}
	for i := range records {
		if err := validateMaskRecord(&records[i], i, seenRecordIDs); err != nil {
			return 0, err
		}
	}
	recomputedSummary := AggregateMasks(summary.Dataset, records, true)
	if !reflect.DeepEqual(&summary, recomputedSummary) {
		return 0, fmt.Errorf("report validation: summary does not match recomputed mask aggregation")
	}

	rawByTask, ok := fields["by_task"]
	if !ok {
		return 0, fmt.Errorf("report validation: report is missing required field %q", "by_task")
	}
	var byTask map[string]*MaskSummary
	if err := json.Unmarshal(rawByTask, &byTask); err != nil || byTask == nil || len(byTask) == 0 {
		return 0, fmt.Errorf("report validation: report.by_task must be a non-empty JSON object")
	}
	grouped := map[string][]MaskRecord{}
	for _, rec := range records {
		grouped[rec.Task] = append(grouped[rec.Task], rec)
	}
	if len(grouped) != len(byTask) {
		return 0, fmt.Errorf("report validation: by_task has %d tasks but records cover %d tasks", len(byTask), len(grouped))
	}
	for task, sub := range grouped {
		got, ok := byTask[task]
		if !ok || got == nil {
			return 0, fmt.Errorf("report validation: by_task is missing task %q", task)
		}
		want := AggregateMasks(task, sub, false)
		if !reflect.DeepEqual(got, want) {
			return 0, fmt.Errorf("report validation: by_task[%q] does not match recomputed task aggregation", task)
		}
	}
	return len(records), nil
}

func validateMaskRecord(rec *MaskRecord, idx int, seenIDs map[int]bool) error {
	ctx := fmt.Sprintf("summary.records[%d]", idx)
	if rec.ID <= 0 || seenIDs[rec.ID] {
		return fmt.Errorf("report validation: %s.id=%d must be a unique positive integer", ctx, rec.ID)
	}
	seenIDs[rec.ID] = true
	if strings.TrimSpace(rec.File) == "" || strings.TrimSpace(rec.Task) == "" || strings.TrimSpace(rec.GTFile) == "" {
		return fmt.Errorf("report validation: %s is missing file/task/gt_file", ctx)
	}
	if rec.Error != "" {
		if rec.Pass {
			return fmt.Errorf("report validation: %s has error but pass=true", ctx)
		}
		if rec.Instances != nil {
			if err := validateMaskInstanceResult(ctx+".instances", rec.Instances); err != nil {
				return err
			}
		}
		return nil
	}
	if rec.Pass && rec.Instances == nil {
		return fmt.Errorf("report validation: %s pass=true without instances", ctx)
	}
	if rec.Instances == nil {
		return fmt.Errorf("report validation: %s without error must carry instances", ctx)
	}
	if rec.Width <= 0 || rec.Height <= 0 {
		return fmt.Errorf("report validation: %s has invalid dimensions %dx%d", ctx, rec.Width, rec.Height)
	}
	if rec.Threshold <= 0 || rec.Threshold > 1 {
		return fmt.Errorf("report validation: %s.threshold=%g must be in (0,1]", ctx, rec.Threshold)
	}
	if rec.BoundaryTolerance < 0 {
		return fmt.Errorf("report validation: %s.boundary_tolerance=%d must be >= 0", ctx, rec.BoundaryTolerance)
	}
	if rec.MatchThreshold <= 0 || rec.MatchThreshold > 1 {
		return fmt.Errorf("report validation: %s.match_iou_threshold=%g must be in (0,1]", ctx, rec.MatchThreshold)
	}
	if rec.GTMasks < 0 || rec.Masks < 0 {
		return fmt.Errorf("report validation: %s has negative mask counts", ctx)
	}
	if err := validateMaskInstanceResult(ctx+".instances", rec.Instances); err != nil {
		return err
	}
	return nil
}

func validateMaskInstanceResult(label string, inst *MaskInstanceResult) error {
	if inst == nil {
		return fmt.Errorf("report validation: %s is null", label)
	}
	if inst.PredInstances < 0 || inst.GTInstances < 0 || inst.Matched < 0 || inst.MissedGT < 0 || inst.ExtraPred < 0 ||
		inst.TP < 0 || inst.FP < 0 || inst.FN < 0 {
		return fmt.Errorf("report validation: %s has negative counts", label)
	}
	if inst.Matched != inst.TP || inst.Matched != len(inst.Matches) {
		return fmt.Errorf("report validation: %s matched=%d tp=%d len(matches)=%d must agree", label, inst.Matched, inst.TP, len(inst.Matches))
	}
	if inst.MissedGT != inst.FN || inst.MissedGT != len(inst.UnmatchedGTs) {
		return fmt.Errorf("report validation: %s missed_gt/fn/unmatched_gts disagree", label)
	}
	if inst.ExtraPred != inst.FP || inst.ExtraPred != len(inst.UnmatchedPreds) {
		return fmt.Errorf("report validation: %s extra_pred/fp/unmatched_preds disagree", label)
	}
	if inst.PredInstances != inst.TP+inst.FP {
		return fmt.Errorf("report validation: %s pred_instances=%d does not equal tp+fp=%d", label, inst.PredInstances, inst.TP+inst.FP)
	}
	if inst.GTInstances != inst.TP+inst.FN {
		return fmt.Errorf("report validation: %s gt_instances=%d does not equal tp+fn=%d", label, inst.GTInstances, inst.TP+inst.FN)
	}
	wantP, wantR, wantF1 := maskInstancePRF(inst.TP, inst.FP, inst.FN)
	if !reportAlmostEqual(inst.Precision, wantP) || !reportAlmostEqual(inst.Recall, wantR) || !reportAlmostEqual(inst.F1, wantF1) {
		return fmt.Errorf("report validation: %s precision/recall/f1 do not match counts", label)
	}
	usedPred := make([]bool, inst.PredInstances)
	usedGT := make([]bool, inst.GTInstances)
	prevPred, prevGT := -1, -1
	var sumIoU, sumDice, sumBF1, sumMAE float64
	for i, m := range inst.Matches {
		mctx := fmt.Sprintf("%s.matches[%d]", label, i)
		if m.Pred < 0 || m.Pred >= inst.PredInstances || m.GT < 0 || m.GT >= inst.GTInstances {
			return fmt.Errorf("report validation: %s index out of range", mctx)
		}
		if i > 0 && (m.Pred < prevPred || (m.Pred == prevPred && m.GT <= prevGT)) {
			return fmt.Errorf("report validation: %s is not sorted by (pred,gt)", mctx)
		}
		if usedPred[m.Pred] || usedGT[m.GT] {
			return fmt.Errorf("report validation: %s reuses a predicted or ground-truth index", mctx)
		}
		usedPred[m.Pred] = true
		usedGT[m.GT] = true
		prevPred, prevGT = m.Pred, m.GT
		if err := validateReportMaskMetrics(mctx+".metrics", m.Metrics); err != nil {
			return err
		}
		sumIoU += m.Metrics.IoU
		sumDice += m.Metrics.Dice
		sumBF1 += m.Metrics.BoundaryF1
		sumMAE += m.Metrics.MAE
	}
	for i, pi := range inst.UnmatchedPreds {
		if pi < 0 || pi >= inst.PredInstances || usedPred[pi] {
			return fmt.Errorf("report validation: %s.unmatched_preds[%d]=%d is invalid", label, i, pi)
		}
		if i > 0 && pi <= inst.UnmatchedPreds[i-1] {
			return fmt.Errorf("report validation: %s.unmatched_preds is not strictly ascending", label)
		}
		usedPred[pi] = true
	}
	for i, gi := range inst.UnmatchedGTs {
		if gi < 0 || gi >= inst.GTInstances || usedGT[gi] {
			return fmt.Errorf("report validation: %s.unmatched_gts[%d]=%d is invalid", label, i, gi)
		}
		if i > 0 && gi <= inst.UnmatchedGTs[i-1] {
			return fmt.Errorf("report validation: %s.unmatched_gts is not strictly ascending", label)
		}
		usedGT[gi] = true
	}
	if inst.Matched > 0 {
		n := float64(inst.Matched)
		if !reportAlmostEqual(inst.MeanIoU, sumIoU/n) || !reportAlmostEqual(inst.MeanDice, sumDice/n) ||
			!reportAlmostEqual(inst.MeanBoundaryF1, sumBF1/n) || !reportAlmostEqual(inst.MeanMAE, sumMAE/n) {
			return fmt.Errorf("report validation: %s means do not match matched-pair metrics", label)
		}
	} else if inst.MeanIoU != 0 || inst.MeanDice != 0 || inst.MeanBoundaryF1 != 0 || inst.MeanMAE != 0 {
		return fmt.Errorf("report validation: %s has nonzero means without matched pairs", label)
	}
	return nil
}

func validateReportMaskMetrics(label string, m MaskMetrics) error {
	if m.Width <= 0 || m.Height <= 0 || m.Pixels != m.Width*m.Height {
		return fmt.Errorf("report validation: %s has invalid dimensions/pixels", label)
	}
	if m.Threshold <= 0 || m.Threshold > 1 || m.BoundaryTolerance < 0 {
		return fmt.Errorf("report validation: %s has invalid threshold/tolerance", label)
	}
	if m.PredArea < 0 || m.GTArea < 0 || m.TP < 0 || m.FP < 0 || m.FN < 0 || m.TN < 0 {
		return fmt.Errorf("report validation: %s has negative areas/counts", label)
	}
	if m.TP+m.FP+m.FN+m.TN != m.Pixels {
		return fmt.Errorf("report validation: %s tp+fp+fn+tn=%d does not match pixels=%d", label, m.TP+m.FP+m.FN+m.TN, m.Pixels)
	}
	if m.TP+m.FP != m.PredArea || m.TP+m.FN != m.GTArea {
		return fmt.Errorf("report validation: %s areas do not match confusion counts", label)
	}
	for _, v := range []float64{m.IoU, m.Dice, m.Precision, m.Recall, m.MAE, m.BoundaryPrecision, m.BoundaryRecall, m.BoundaryF1} {
		if math.IsNaN(v) || math.IsInf(v, 0) || v < 0 || v > 1 {
			return fmt.Errorf("report validation: %s metric %g is not finite in [0,1]", label, v)
		}
	}
	return nil
}
