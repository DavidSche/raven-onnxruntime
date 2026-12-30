package eval

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"unicode/utf8"
)

// ReportEnvelopeVersion is the schema version of the shared evaluation report
// envelope. Runners embed ReportEnvelope (anonymous field) so the metadata is
// serialized flat alongside their tool-specific fields without breaking older
// tool-specific schema_version values.
const ReportEnvelopeVersion = "vlm-eval-report-v1"

// DefaultFailureSampleLimit is the default per-category cap used when sampling
// failures from benchmark records for a report.
const DefaultFailureSampleLimit = 5

var manifestSHA256Pattern = regexp.MustCompile(`^[0-9a-f]{64}$`)

// ModelFingerprint identifies the validated model artifact used for a run.
type ModelFingerprint struct {
	Family               string `json:"family"`
	Revision             string `json:"revision"`
	ArtifactID           string `json:"artifact_id"`
	GraphContractVersion string `json:"graph_contract_version"`
}

// RuntimeFingerprint records the execution provider/placement and runtime
// version used for a run so reports can be compared across machines.
type RuntimeFingerprint struct {
	Policy             string `json:"policy"`
	Variant            string `json:"variant"`
	ActivationDType    string `json:"activation_dtype"`
	Provider           string `json:"provider"`
	VisionProvider     string `json:"vision_provider"`
	EmbedProvider      string `json:"embed_provider"`
	DecoderProvider    string `json:"decoder_provider"`
	MaskProvider       string `json:"mask_provider,omitempty"`
	StrictEP           bool   `json:"strict_ep"`
	CUDAInitialized    bool   `json:"cuda_initialized"`
	ORTReportedVersion string `json:"ort_reported_version"`
}

// FailureSample is one stratified failure case captured in a report. It keeps a
// short deterministic selection per failure category so a full benchmark run
// remains inspectable without embedding every raw response.
type FailureSample struct {
	Category        string `json:"category"`
	Dataset         string `json:"dataset,omitempty"`
	CaseID          string `json:"case_id"`
	File            string `json:"file,omitempty"`
	Reason          string `json:"reason"`
	Error           string `json:"error,omitempty"`
	FinishReason    string `json:"finish_reason,omitempty"`
	ResponsePreview string `json:"response_preview,omitempty"`
}

// ReportEnvelope is embedded in evaluation reports (M5 detection benchmark and
// capability benchmark) to record the manifest fingerprint, model artifact,
// runtime placement, and stratified failure samples.
type ReportEnvelope struct {
	EnvelopeVersion    string             `json:"envelope_version"`
	ManifestSHA256     string             `json:"manifest_sha256"`
	Model              ModelFingerprint   `json:"model"`
	RuntimeFingerprint RuntimeFingerprint `json:"runtime_fingerprint"`
	FailureSamples     []FailureSample    `json:"failure_samples,omitempty"`
}

// ManifestSHA256 returns the lowercase hex SHA-256 of <modelDir>/manifest.json.
func ManifestSHA256(modelDir string) (string, error) {
	if strings.TrimSpace(modelDir) == "" {
		return "", fmt.Errorf("manifest sha256: empty model directory")
	}
	data, err := os.ReadFile(filepath.Join(modelDir, "manifest.json"))
	if err != nil {
		return "", fmt.Errorf("manifest sha256: read manifest: %w", err)
	}
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:]), nil
}

// BuildEnvelope assembles and validates a report envelope for the artifact in
// modelDir.
func BuildEnvelope(modelDir string, model ModelFingerprint, runtime RuntimeFingerprint) (ReportEnvelope, error) {
	sha, err := ManifestSHA256(modelDir)
	if err != nil {
		return ReportEnvelope{}, err
	}
	env := ReportEnvelope{
		EnvelopeVersion:    ReportEnvelopeVersion,
		ManifestSHA256:     sha,
		Model:              model,
		RuntimeFingerprint: runtime,
	}
	if err := ValidateEnvelope(env); err != nil {
		return ReportEnvelope{}, err
	}
	return env, nil
}

// ValidateEnvelope checks that the envelope has every field required by the
// CI report contract.
func ValidateEnvelope(env ReportEnvelope) error {
	if env.EnvelopeVersion != ReportEnvelopeVersion {
		return fmt.Errorf("report envelope: version=%q want %q", env.EnvelopeVersion, ReportEnvelopeVersion)
	}
	if !manifestSHA256Pattern.MatchString(env.ManifestSHA256) {
		return fmt.Errorf("report envelope: manifest_sha256 must be 64 lowercase hex chars, got %q", env.ManifestSHA256)
	}
	if strings.TrimSpace(env.Model.Family) == "" {
		return fmt.Errorf("report envelope: model.family is empty")
	}
	if strings.TrimSpace(env.Model.ArtifactID) == "" {
		return fmt.Errorf("report envelope: model.artifact_id is empty")
	}
	if strings.TrimSpace(env.Model.GraphContractVersion) == "" {
		return fmt.Errorf("report envelope: model.graph_contract_version is empty")
	}
	if strings.TrimSpace(env.RuntimeFingerprint.Variant) == "" {
		return fmt.Errorf("report envelope: runtime_fingerprint.variant is empty")
	}
	if strings.TrimSpace(env.RuntimeFingerprint.ActivationDType) == "" {
		return fmt.Errorf("report envelope: runtime_fingerprint.activation_dtype is empty")
	}
	if strings.TrimSpace(env.RuntimeFingerprint.Provider) == "" {
		return fmt.Errorf("report envelope: runtime_fingerprint.provider is empty")
	}
	if strings.TrimSpace(env.RuntimeFingerprint.ORTReportedVersion) == "" {
		return fmt.Errorf("report envelope: runtime_fingerprint.ort_reported_version is empty")
	}
	return nil
}

// SelectFailureSamples deterministically classifies benchmark records into
// mutually exclusive failure categories and keeps at most limitPerCategory
// samples per category. The first matching category in priority order wins:
// error, truncated, parse_issue, format_not_clean, empty_with_gt,
// localization_miss, false_positive, count_mismatch.
func SelectFailureSamples(dataset string, recs []DetectionRecord, limitPerCategory int) []FailureSample {
	if limitPerCategory <= 0 || len(recs) == 0 {
		return nil
	}
	counts := map[string]int{}
	out := make([]FailureSample, 0, len(recs))
	for _, rec := range recs {
		category, reason := classifyFailure(rec)
		if category == "" {
			continue
		}
		if counts[category] >= limitPerCategory {
			continue
		}
		counts[category]++
		out = append(out, FailureSample{
			Category:        category,
			Dataset:         dataset,
			CaseID:          fmt.Sprintf("%d", rec.ID),
			File:            rec.File,
			Reason:          reason,
			Error:           rec.Error,
			FinishReason:    rec.Finish,
			ResponsePreview: TruncatePreview(rec.Content, 240),
		})
	}
	return out
}

func classifyFailure(rec DetectionRecord) (category, reason string) {
	switch {
	case rec.Error != "":
		return "error", "generation or preprocessing error"
	case rec.Truncated || strings.EqualFold(rec.Finish, "max_new_tokens") || strings.EqualFold(rec.Finish, "length"):
		return "truncated", fmt.Sprintf("finish=%s gt=%d pred=%d", rec.Finish, rec.GTCount, rec.PredCount)
	case rec.Parsed != nil && len(rec.Parsed.Issues) > 0:
		return "parse_issue", fmt.Sprintf("fmt=%s issues=%s", rec.Parsed.Fmt, strings.Join(rec.Parsed.Issues, ","))
	case rec.Parsed != nil && !rec.Parsed.Clean:
		return "format_not_clean", fmt.Sprintf("fmt=%s clean=false", rec.Parsed.Fmt)
	case rec.PredCount == 0 && rec.GTCount > 0:
		return "empty_with_gt", fmt.Sprintf("gt=%d pred=0", rec.GTCount)
	case rec.Eval != nil && rec.Eval.Optimal.FN > 0:
		return "localization_miss", fmt.Sprintf("tp=%d fp=%d fn=%d mean_iou=%.3f", rec.Eval.Optimal.TP, rec.Eval.Optimal.FP, rec.Eval.Optimal.FN, rec.Eval.OptMeanIoU)
	case rec.Eval != nil && rec.Eval.Optimal.FP > 0:
		return "false_positive", fmt.Sprintf("tp=%d fp=%d fn=%d", rec.Eval.Optimal.TP, rec.Eval.Optimal.FP, rec.Eval.Optimal.FN)
	case rec.GTCount != rec.PredCount:
		return "count_mismatch", fmt.Sprintf("gt=%d pred=%d", rec.GTCount, rec.PredCount)
	default:
		return "", ""
	}
}

// TruncatePreview trims surrounding whitespace and limits s to maxRunes runes,
// appending "..." when truncated. A non-positive maxRunes returns "".
func TruncatePreview(s string, maxRunes int) string {
	if maxRunes <= 0 {
		return ""
	}
	s = strings.TrimSpace(s)
	if utf8.RuneCountInString(s) <= maxRunes {
		return s
	}
	runes := []rune(s)
	return string(runes[:maxRunes]) + "..."
}
