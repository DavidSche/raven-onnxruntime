package eval

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"regexp"
	"strings"
)

// Artifact validation report contracts emitted by the VLM export/validation
// scripts. They are intentionally separate from the embedded evaluation report
// schemas (detection/capability/mask eval): validation reports gate the model
// artifact itself and must carry the full design §4.5.2 provenance envelope.
const (
	ArtifactValidationReportSchemaVersion = 1
	M1ValidationReportType                = "vlm_m1_validation"
	MaskDecoderValidationReportType       = "vlm_m6_mask_decoder_validation"

	m1VisionValidationScript   = "tools/vlm_m1/04_validate_vision.py"
	m1TextValidationScript     = "tools/vlm_m1/05_validate_text.py"
	m1E2EValidationScript      = "tools/vlm_m1/06_validate_e2e.py"
	maskValidationScript       = "tools/vlm_m6/02_validate_mask_decoder.py"
	artifactReportPrefix       = "artifact validation report"
	artifactValidationPassFlag = "pass"
)

var artifactGitCommitPattern = regexp.MustCompile(`^[0-9a-f]{40}([0-9a-f]{24})?$`)

type artifactSourceFileEvidence struct {
	SHA256 string `json:"sha256"`
}

func isArtifactValidationReport(fields map[string]json.RawMessage) (bool, error) {
	raw, ok := fields["report_type"]
	if !ok {
		return false, nil
	}
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return true, fmt.Errorf("%s: report_type must not be null", artifactReportPrefix)
	}
	var reportType string
	if err := json.Unmarshal(trimmed, &reportType); err != nil {
		return true, fmt.Errorf("%s: report_type: %w", artifactReportPrefix, err)
	}
	if strings.TrimSpace(reportType) == "" {
		return true, fmt.Errorf("%s: report_type is empty", artifactReportPrefix)
	}
	return true, nil
}

func validateArtifactValidationReport(fields map[string]json.RawMessage) (ReportValidation, error) {
	reportType, err := reportRequiredString(fields, "report_type", artifactReportPrefix)
	if err != nil {
		return ReportValidation{}, err
	}
	if reportType != M1ValidationReportType && reportType != MaskDecoderValidationReportType {
		return ReportValidation{}, fmt.Errorf("%s: unsupported report_type %q", artifactReportPrefix, reportType)
	}
	var schemaVersion int
	if err := reportDecodeRequired(fields, "schema_version", artifactReportPrefix, &schemaVersion); err != nil {
		return ReportValidation{}, err
	}
	if schemaVersion != ArtifactValidationReportSchemaVersion {
		return ReportValidation{}, fmt.Errorf("%s: schema_version=%d want %d", artifactReportPrefix, schemaVersion, ArtifactValidationReportSchemaVersion)
	}

	script, err := reportRequiredString(fields, "script", artifactReportPrefix)
	if err != nil {
		return ReportValidation{}, err
	}
	scriptSHA, err := artifactRequiredSHA(fields, "script_sha256", artifactReportPrefix)
	if err != nil {
		return ReportValidation{}, err
	}
	_ = scriptSHA
	for _, key := range []string{
		"exporter_version", "model_id", "model_commit", "model_revision",
		"ort_version", "execution_provider", "precision", "reference_precision",
		"reference_device", "fixture_version", "threshold_version",
	} {
		if _, err := reportRequiredString(fields, key, artifactReportPrefix); err != nil {
			return ReportValidation{}, err
		}
	}
	gitHead, err := reportRequiredString(fields, "git_head", artifactReportPrefix)
	if err != nil {
		return ReportValidation{}, err
	}
	if !artifactGitCommitPattern.MatchString(gitHead) {
		return ReportValidation{}, fmt.Errorf("%s: git_head must be a 40 or 64 lowercase hex commit, got %q", artifactReportPrefix, gitHead)
	}
	modelID, _ := reportRequiredString(fields, "model_id", artifactReportPrefix)
	modelCommit, _ := reportRequiredString(fields, "model_commit", artifactReportPrefix)
	modelRevision, _ := reportRequiredString(fields, "model_revision", artifactReportPrefix)
	if !artifactGitCommitPattern.MatchString(modelCommit) {
		return ReportValidation{}, fmt.Errorf("%s: model_commit must be a 40 or 64 lowercase hex commit, got %q", artifactReportPrefix, modelCommit)
	}
	wantRevision := modelID + "@" + modelCommit
	if modelRevision != wantRevision {
		return ReportValidation{}, fmt.Errorf("%s: model_revision=%q does not match model_id@model_commit=%q", artifactReportPrefix, modelRevision, wantRevision)
	}
	modelWeights, err := artifactRequiredSHA(fields, "model_weights_sha256", artifactReportPrefix)
	if err != nil {
		return ReportValidation{}, err
	}
	weights, err := artifactRequiredSHA(fields, "weights_sha256", artifactReportPrefix)
	if err != nil {
		return ReportValidation{}, err
	}
	if weights != modelWeights {
		return ReportValidation{}, fmt.Errorf("%s: weights_sha256=%q does not match model_weights_sha256=%q", artifactReportPrefix, weights, modelWeights)
	}

	tokenizerHashes, err := artifactRequiredHashMap(fields, "tokenizer_hashes", artifactReportPrefix)
	if err != nil {
		return ReportValidation{}, err
	}
	processorHashes, err := artifactRequiredHashMap(fields, "processor_hashes", artifactReportPrefix)
	if err != nil {
		return ReportValidation{}, err
	}
	sourceFiles, err := artifactRequiredSourceFiles(fields)
	if err != nil {
		return ReportValidation{}, err
	}
	if got := sourceFiles["model.safetensors"].SHA256; got != modelWeights {
		return ReportValidation{}, fmt.Errorf("%s: source_files.model.safetensors.sha256=%q does not match model_weights_sha256=%q", artifactReportPrefix, got, modelWeights)
	}
	for name, sha := range tokenizerHashes {
		entry, ok := sourceFiles[name]
		if !ok {
			return ReportValidation{}, fmt.Errorf("%s: source_files is missing tokenizer file %q", artifactReportPrefix, name)
		}
		if entry.SHA256 != sha {
			return ReportValidation{}, fmt.Errorf("%s: source_files.%s.sha256=%q does not match tokenizer_hashes=%q", artifactReportPrefix, name, entry.SHA256, sha)
		}
	}
	for name, sha := range processorHashes {
		entry, ok := sourceFiles[name]
		if !ok {
			return ReportValidation{}, fmt.Errorf("%s: source_files is missing processor file %q", artifactReportPrefix, name)
		}
		if entry.SHA256 != sha {
			return ReportValidation{}, fmt.Errorf("%s: source_files.%s.sha256=%q does not match processor_hashes=%q", artifactReportPrefix, name, entry.SHA256, sha)
		}
	}

	precision, _ := reportRequiredString(fields, "precision", artifactReportPrefix)
	switch precision {
	case "fp32", "fp16", "int8", "int4":
	default:
		return ReportValidation{}, fmt.Errorf("%s: unsupported precision %q", artifactReportPrefix, precision)
	}
	variant, present, err := reportOptionalString(fields, "variant", artifactReportPrefix)
	if err != nil {
		return ReportValidation{}, err
	}
	if precision != "fp32" && (!present || strings.TrimSpace(variant) == "") {
		return ReportValidation{}, fmt.Errorf("%s: missing required field %q for non-FP32 precision %s", artifactReportPrefix, "variant", precision)
	}
	if present && strings.TrimSpace(variant) != "" && variant != precision {
		return ReportValidation{}, fmt.Errorf("%s: variant=%q does not match precision=%q", artifactReportPrefix, variant, precision)
	}
	var graphContract int
	if err := reportDecodeRequired(fields, "graph_contract_version", artifactReportPrefix, &graphContract); err != nil {
		return ReportValidation{}, err
	}
	if graphContract <= 0 {
		return ReportValidation{}, fmt.Errorf("%s: graph_contract_version=%d must be > 0", artifactReportPrefix, graphContract)
	}
	var seed int64
	if err := reportDecodeRequired(fields, "validation_seed", artifactReportPrefix, &seed); err != nil {
		return ReportValidation{}, err
	}
	generatedAtUnix, err := artifactRequiredFiniteNumber(fields, "generated_at_unix")
	if err != nil {
		return ReportValidation{}, err
	}
	if generatedAtUnix < 0 {
		return ReportValidation{}, fmt.Errorf("%s: generated_at_unix=%g must be >= 0", artifactReportPrefix, generatedAtUnix)
	}

	levels, err := artifactRequiredLevels(fields)
	if err != nil {
		return ReportValidation{}, err
	}
	samples, err := artifactRequiredSampleIDs(fields)
	if err != nil {
		return ReportValidation{}, err
	}

	thresholdVersion, _ := reportRequiredString(fields, "threshold_version", artifactReportPrefix)
	thresholdMap, err := artifactRequiredObject(fields, "thresholds")
	if err != nil {
		return ReportValidation{}, err
	}
	mapThresholdVersion, err := reportRequiredString(thresholdMap, "threshold_version", artifactReportPrefix+".thresholds")
	if err != nil {
		return ReportValidation{}, err
	}
	if mapThresholdVersion != thresholdVersion {
		return ReportValidation{}, fmt.Errorf("%s: thresholds.threshold_version=%q does not match threshold_version=%q", artifactReportPrefix, mapThresholdVersion, thresholdVersion)
	}
	env, err := artifactRequiredObject(fields, "env")
	if err != nil {
		return ReportValidation{}, err
	}
	envORT, err := reportRequiredString(env, "onnxruntime", artifactReportPrefix+".env")
	if err != nil {
		return ReportValidation{}, err
	}
	ortVersion, _ := reportRequiredString(fields, "ort_version", artifactReportPrefix)
	if envORT != ortVersion {
		return ReportValidation{}, fmt.Errorf("%s: env.onnxruntime=%q does not match ort_version=%q", artifactReportPrefix, envORT, ortVersion)
	}
	var pass bool
	if err := reportDecodeRequired(fields, artifactValidationPassFlag, artifactReportPrefix, &pass); err != nil {
		return ReportValidation{}, err
	}
	if !pass {
		return ReportValidation{}, fmt.Errorf("%s: pass is false (release gate requires pass=true)", artifactReportPrefix)
	}

	switch reportType {
	case M1ValidationReportType:
		if err := validateM1ArtifactReport(fields, script, levels); err != nil {
			return ReportValidation{}, err
		}
	case MaskDecoderValidationReportType:
		if err := validateMaskDecoderArtifactReport(fields, script, levels); err != nil {
			return ReportValidation{}, err
		}
	}

	return ReportValidation{
		SchemaVersion: fmt.Sprintf("%d", schemaVersion),
		Tool:          script,
		ReportType:    reportType,
		HasEnvelope:   false,
		Levels:        levels,
		Precision:     precision,
		Samples:       samples,
		Pass:          pass,
	}, nil
}

func validateM1ArtifactReport(fields map[string]json.RawMessage, script string, levels []string) error {
	levelKey := strings.Join(levels, ",")
	wantScript := ""
	switch levelKey {
	case "L1,L2":
		wantScript = m1VisionValidationScript
	case "L3,L4":
		wantScript = m1TextValidationScript
	case "L5":
		wantScript = m1E2EValidationScript
	default:
		return fmt.Errorf("%s: unsupported levels %v for %s", artifactReportPrefix, levels, M1ValidationReportType)
	}
	if script != wantScript {
		return fmt.Errorf("%s: script=%q does not match levels %v (want %q)", artifactReportPrefix, script, levels, wantScript)
	}
	summary, err := artifactRequiredObject(fields, "summary")
	if err != nil {
		return err
	}
	switch levelKey {
	case "L1,L2":
		for _, key := range []string{
			"L1_pass", "L2_pass",
			"vision_debug_L1_pass", "vision_debug_L2_pass",
			"vision_delivery_L1_diagnostics_pass", "vision_delivery_L2_pass",
		} {
			if err := artifactRequireTrue(summary, key, artifactReportPrefix+".summary"); err != nil {
				return err
			}
		}
	case "L3,L4":
		for _, key := range []string{
			"L3_pass", "L4_pass", "embed_tokens_pass",
			"decoder_debug_L3_pass", "decoder_debug_L4_pass",
			"decoder_delivery_L3_pass", "decoder_delivery_L4_pass",
		} {
			if err := artifactRequireTrue(summary, key, artifactReportPrefix+".summary"); err != nil {
				return err
			}
		}
		if err := artifactRequireEmptyArray(summary, "L3_failed", artifactReportPrefix+".summary"); err != nil {
			return err
		}
		if err := artifactRequireEmptyArray(summary, "L4_failed", artifactReportPrefix+".summary"); err != nil {
			return err
		}
	case "L5":
		if err := artifactValidateL5Summary(summary); err != nil {
			return err
		}
	}
	return nil
}

func artifactValidateL5Summary(summary map[string]json.RawMessage) error {
	ctx := artifactReportPrefix + ".summary"
	checks, err := artifactRequiredObject(summary, "checks")
	if err != nil {
		return fmt.Errorf("%s: %w", ctx, err)
	}
	if len(checks) == 0 {
		return fmt.Errorf("%s.checks is empty", ctx)
	}
	for key, raw := range checks {
		var ok bool
		if err := json.Unmarshal(raw, &ok); err != nil {
			return fmt.Errorf("%s.checks.%s: %w", ctx, key, err)
		}
		if !ok {
			return fmt.Errorf("%s.checks.%s is false", ctx, key)
		}
	}
	if err := artifactRequireEmptyArray(summary, "failed_checks", ctx); err != nil {
		return err
	}
	metrics, err := artifactRequiredObject(summary, "metrics")
	if err != nil {
		return fmt.Errorf("%s: %w", ctx, err)
	}
	if len(metrics) == 0 {
		return fmt.Errorf("%s.metrics is empty", ctx)
	}
	thresholds, err := artifactRequiredObject(summary, "thresholds")
	if err != nil {
		return fmt.Errorf("%s: %w", ctx, err)
	}
	if len(thresholds) == 0 {
		return fmt.Errorf("%s.thresholds is empty", ctx)
	}
	return nil
}

func validateMaskDecoderArtifactReport(fields map[string]json.RawMessage, script string, levels []string) error {
	if len(levels) != 1 || levels[0] != "M6" {
		return fmt.Errorf("%s: unsupported levels %v for %s (want [M6])", artifactReportPrefix, levels, MaskDecoderValidationReportType)
	}
	if script != maskValidationScript {
		return fmt.Errorf("%s: script=%q does not match report type %s (want %q)", artifactReportPrefix, script, MaskDecoderValidationReportType, maskValidationScript)
	}
	cases, err := artifactRequiredObject(fields, "cases")
	if err != nil {
		return err
	}
	if len(cases) == 0 {
		return fmt.Errorf("%s: cases is empty", artifactReportPrefix)
	}
	for id, raw := range cases {
		var entry struct {
			Pass *bool `json:"pass"`
		}
		trimmed := bytes.TrimSpace(raw)
		if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
			return fmt.Errorf("%s: cases.%s must not be null", artifactReportPrefix, id)
		}
		if err := json.Unmarshal(trimmed, &entry); err != nil {
			return fmt.Errorf("%s: cases.%s: %w", artifactReportPrefix, id, err)
		}
		if entry.Pass == nil {
			return fmt.Errorf("%s: cases.%s.pass is missing", artifactReportPrefix, id)
		}
		if !*entry.Pass {
			return fmt.Errorf("%s: cases.%s.pass is false", artifactReportPrefix, id)
		}
	}
	summary, err := artifactRequiredObject(fields, "summary")
	if err != nil {
		return err
	}
	if err := artifactRequireTrue(summary, "pass", artifactReportPrefix+".summary"); err != nil {
		return err
	}
	if err := artifactRequireEmptyArray(summary, "failed_cases", artifactReportPrefix+".summary"); err != nil {
		return err
	}
	var caseCount int
	if err := reportDecodeRequired(summary, "case_count", artifactReportPrefix+".summary", &caseCount); err != nil {
		return err
	}
	if caseCount != len(cases) {
		return fmt.Errorf("%s: summary.case_count=%d does not match cases length %d", artifactReportPrefix, caseCount, len(cases))
	}
	return nil
}

func artifactRequiredSHA(fields map[string]json.RawMessage, key, ctx string) (string, error) {
	value, err := reportRequiredString(fields, key, ctx)
	if err != nil {
		return "", err
	}
	if !manifestSHA256Pattern.MatchString(value) {
		return "", fmt.Errorf("%s: %s must be 64 lowercase hex chars, got %q", ctx, key, value)
	}
	return value, nil
}

func artifactRequiredHashMap(fields map[string]json.RawMessage, key, ctx string) (map[string]string, error) {
	obj, err := artifactRequiredObject(fields, key)
	if err != nil {
		return nil, err
	}
	if len(obj) == 0 {
		return nil, fmt.Errorf("%s: %s is empty", ctx, key)
	}
	out := make(map[string]string, len(obj))
	for name, raw := range obj {
		if strings.TrimSpace(name) == "" {
			return nil, fmt.Errorf("%s: %s contains an empty file name", ctx, key)
		}
		var sha string
		trimmed := bytes.TrimSpace(raw)
		if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
			return nil, fmt.Errorf("%s: %s.%s must not be null", ctx, key, name)
		}
		if err := json.Unmarshal(trimmed, &sha); err != nil {
			return nil, fmt.Errorf("%s: %s.%s: %w", ctx, key, name, err)
		}
		if !manifestSHA256Pattern.MatchString(sha) {
			return nil, fmt.Errorf("%s: %s.%s must be 64 lowercase hex chars, got %q", ctx, key, name, sha)
		}
		out[name] = sha
	}
	return out, nil
}

func artifactRequiredSourceFiles(fields map[string]json.RawMessage) (map[string]artifactSourceFileEvidence, error) {
	obj, err := artifactRequiredObject(fields, "source_files")
	if err != nil {
		return nil, err
	}
	if len(obj) == 0 {
		return nil, fmt.Errorf("%s: source_files is empty", artifactReportPrefix)
	}
	out := make(map[string]artifactSourceFileEvidence, len(obj))
	for name, raw := range obj {
		if strings.TrimSpace(name) == "" {
			return nil, fmt.Errorf("%s: source_files contains an empty file name", artifactReportPrefix)
		}
		trimmed := bytes.TrimSpace(raw)
		if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
			return nil, fmt.Errorf("%s: source_files.%s must not be null", artifactReportPrefix, name)
		}
		var entry artifactSourceFileEvidence
		if err := json.Unmarshal(trimmed, &entry); err != nil {
			return nil, fmt.Errorf("%s: source_files.%s: %w", artifactReportPrefix, name, err)
		}
		if !manifestSHA256Pattern.MatchString(entry.SHA256) {
			return nil, fmt.Errorf("%s: source_files.%s.sha256 must be 64 lowercase hex chars, got %q", artifactReportPrefix, name, entry.SHA256)
		}
		out[name] = entry
	}
	if _, ok := out["model.safetensors"]; !ok {
		return nil, fmt.Errorf("%s: source_files is missing model.safetensors", artifactReportPrefix)
	}
	return out, nil
}

func artifactRequiredLevels(fields map[string]json.RawMessage) ([]string, error) {
	raw, ok := fields["levels"]
	if !ok {
		return nil, fmt.Errorf("%s: missing required field %q", artifactReportPrefix, "levels")
	}
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || trimmed[0] != '[' {
		return nil, fmt.Errorf("%s: levels must be a JSON array", artifactReportPrefix)
	}
	var levels []string
	if err := json.Unmarshal(trimmed, &levels); err != nil {
		return nil, fmt.Errorf("%s: levels: %w", artifactReportPrefix, err)
	}
	if len(levels) == 0 {
		return nil, fmt.Errorf("%s: levels is empty", artifactReportPrefix)
	}
	seen := map[string]bool{}
	for _, level := range levels {
		if strings.TrimSpace(level) == "" {
			return nil, fmt.Errorf("%s: levels contains an empty level", artifactReportPrefix)
		}
		if seen[level] {
			return nil, fmt.Errorf("%s: levels contains duplicate level %q", artifactReportPrefix, level)
		}
		seen[level] = true
	}
	return levels, nil
}

func artifactRequiredSampleIDs(fields map[string]json.RawMessage) (int, error) {
	raw, ok := fields["sample_ids"]
	if !ok {
		return 0, fmt.Errorf("%s: missing required field %q", artifactReportPrefix, "sample_ids")
	}
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || trimmed[0] != '[' {
		return 0, fmt.Errorf("%s: sample_ids must be a JSON array", artifactReportPrefix)
	}
	var ids []string
	if err := json.Unmarshal(trimmed, &ids); err != nil {
		return 0, fmt.Errorf("%s: sample_ids: %w", artifactReportPrefix, err)
	}
	if len(ids) == 0 {
		return 0, fmt.Errorf("%s: sample_ids is empty", artifactReportPrefix)
	}
	seen := map[string]bool{}
	for i, id := range ids {
		if strings.TrimSpace(id) == "" {
			return 0, fmt.Errorf("%s: sample_ids[%d] is empty", artifactReportPrefix, i)
		}
		if seen[id] {
			return 0, fmt.Errorf("%s: sample_ids contains duplicate id %q", artifactReportPrefix, id)
		}
		seen[id] = true
	}
	return len(ids), nil
}

func artifactRequiredObject(fields map[string]json.RawMessage, key string) (map[string]json.RawMessage, error) {
	raw, ok := fields[key]
	if !ok {
		return nil, fmt.Errorf("%s: missing required field %q", artifactReportPrefix, key)
	}
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || trimmed[0] != '{' {
		return nil, fmt.Errorf("%s: %s must be a JSON object", artifactReportPrefix, key)
	}
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(trimmed, &obj); err != nil {
		return nil, fmt.Errorf("%s: %s: %w", artifactReportPrefix, key, err)
	}
	if obj == nil {
		return nil, fmt.Errorf("%s: %s must be a JSON object", artifactReportPrefix, key)
	}
	return obj, nil
}

func artifactRequiredFiniteNumber(fields map[string]json.RawMessage, key string) (float64, error) {
	var value float64
	if err := reportDecodeRequired(fields, key, artifactReportPrefix, &value); err != nil {
		return 0, err
	}
	if math.IsNaN(value) || math.IsInf(value, 0) {
		return 0, fmt.Errorf("%s: %s must be finite", artifactReportPrefix, key)
	}
	return value, nil
}

func artifactRequireTrue(fields map[string]json.RawMessage, key, ctx string) error {
	var value bool
	if err := reportDecodeRequired(fields, key, ctx, &value); err != nil {
		return err
	}
	if !value {
		return fmt.Errorf("%s.%s is false", ctx, key)
	}
	return nil
}

func artifactRequireEmptyArray(fields map[string]json.RawMessage, key, ctx string) error {
	raw, ok := fields[key]
	if !ok {
		return fmt.Errorf("%s is missing required field %q", ctx, key)
	}
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || trimmed[0] != '[' {
		return fmt.Errorf("%s.%s must be a JSON array", ctx, key)
	}
	var items []json.RawMessage
	if err := json.Unmarshal(trimmed, &items); err != nil {
		return fmt.Errorf("%s.%s: %w", ctx, key, err)
	}
	if len(items) != 0 {
		return fmt.Errorf("%s.%s must be empty, got %d entries", ctx, key, len(items))
	}
	return nil
}
