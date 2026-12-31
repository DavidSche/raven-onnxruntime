// Command qwen3vl4bqdqdecodecheck validates the frozen Phase 41 Qwen3-VL-4B
// static QDQ INT8 64-token long-decode parity and draft gate report in pure Go
// (no Python/ONNX/ORT dependency) and optionally binds it to the unchanged
// published Phase 35 FP16 manifest.
package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"reflect"
	"strings"
	"time"
)

const (
	defaultReportPath = "tools/vlm_m41/out/longdecode-report-qdq-int8.json"
	reportSchema      = "m41-qwen3vl-4b-qdq-longdecode-report-v1"
	reportType        = "vlm_m41_qwen3vl_4b_qdq_long_decode_parity_and_gate_v1"
	method            = "live_go_runtime_cpu_and_cuda_strict_ep_inference_published_fp16_baseline_vs_temporary_static_qdq_int8_candidate; 64-token greedy canonical long-decode parity; single run per provider; phase40_frozen_evidence_gate_v1_draft"

	sourceManifestSHA256 = "5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782"
	sourceManifestBytes  = 14984
	candidateManifestSHA = "1b51dfd496a4054ba4bce56caad3550a4be704477406f29682b176c3b72a3fd4"
	candidateManifestLen = 15061
	logitsReportSHA      = "d86cfa43d25d14cf7c5b3341fc808b8c50eb3ac89e103a44706daf5ebf8d393b"
	logitsReportLen      = 19223
	runtimeReportSHA     = "e7195eb2dbed779138357bebd9244c641a19e4082abccf12bc106773ce2dc30f"
	runtimeReportLen     = 26562
	modelFamily          = "qwen3-vl"
	modelRevision        = "Qwen/Qwen3-VL-4B-Instruct@ebb281ec70b05090aa6165b016eac8ec08e71b17"
	weightsSHA256        = "0b6fede7f8ae1facb47bac46b1e1e68189aa9a5dacce38a6ce12ddf0966d3209"
	graphContract        = "3"
	thresholdVersion     = "m4-fp16-thresholds-v2"
	gateVersion          = "m41-qdq-int8-gate-v1-draft"
	adoptionStatus       = "not_adopted_pending_owner_signoff_and_task_quality_eval"
	canonicalName        = "small_96x64"
	canonicalPNGSHA      = "c5d4fa12c6cbdd8d6b005c2d1cce889ff589decfe3979760a34de2c5106beb3e"
	canonicalRawSHA      = "68610c152ba70d29e1dae1e9ac192f191612870d31cbb97e81fa226b35112bbc"
	ortVersion           = "1.32.0"
	expectedManifestVer  = "1.1.0"
	phase34ReportSHA     = "c1eb99ec3dbdf4aafa49d35e3972a7b8f83b07a20df3baa2bd42b792bd807cff"
	phase34ReportBytes   = 211798
	phase35ReportSHA     = "671b352fc28c3cbb63c23a6f2b136549e7a95f67d5df5ff39dacd1c85c9e4306"
	phase35ReportBytes   = 6688

	sourceDecoderSHA     = "fbeaa4a7fa493fea9c58c89c814fa1c07345288b3541726da43864d1905f636e"
	sourceDecoderBytes   = 765660
	sourceDecoderDataSHA = "40b4528e8b106332adb14aa0602715e2eabea3991785852a78decee58ba89cf7"
	sourceDecoderDataLen = 8044544000
	candidateDecoderSHA  = "acc9f7602bc2779e2e586abef1002dda647200794cb31d7667eec48a88182006"
	candidateDecoderLen  = 457394
	candidateDataSHA     = "dfe3abb7d2301c7d2829f2db1ebbe473384949ddf168e89b708af29679fdbf84"
	candidateDataLen     = 4413813760
	quantAlgorithm       = "static QDQ weight-only per-output-channel symmetric int8 (MatMul weights DequantizeLinear->fp16, activations fp16)"

	logitsTop1Agreement = 1.0
	logitsMinCosine     = 0.9963372945785522
	hiddenMaxAbs        = 10.25

	// Frozen 64-token greedy canonical sequence SHA-256 (all four runs were exact).
	baselineCPUTokenSHA   = "3d05ca52977848a640e56ccb1b590d73c619d053fd19a08b14ef79f9ca5b897d"
	baselineCUDATokenSHA  = "3d05ca52977848a640e56ccb1b590d73c619d053fd19a08b14ef79f9ca5b897d"
	candidateCPUTokenSHA  = "3d05ca52977848a640e56ccb1b590d73c619d053fd19a08b14ef79f9ca5b897d"
	candidateCUDATokenSHA = "3d05ca52977848a640e56ccb1b590d73c619d053fd19a08b14ef79f9ca5b897d"
)

type fileHash struct {
	SHA256     string `json:"sha256"`
	Bytes      int64  `json:"bytes,omitempty"`
	DataSHA256 string `json:"data_sha256,omitempty"`
	DataBytes  int64  `json:"data_bytes,omitempty"`
}

type executionInfo struct {
	Policy               string  `json:"policy"`
	Provider             string  `json:"provider"`
	ORTReportedVersion   string  `json:"ort_reported_version"`
	CUDAInitialized      bool    `json:"cuda_initialized"`
	StrictEP             bool    `json:"strict_ep"`
	VisionProvider       string  `json:"vision_provider"`
	EmbedProvider        string  `json:"embed_provider"`
	DecoderProvider      string  `json:"decoder_provider"`
	Variant              string  `json:"variant"`
	ActivationDType      string  `json:"activation_dtype"`
	GraphContractVersion string  `json:"graph_contract_version"`
	ModelArtifactID      string  `json:"model_artifact_id"`
	SessionInitSeconds   float64 `json:"session_init_seconds"`
	HashVerifyEnabled    bool    `json:"hash_verify_enabled"`
}

type caseOutcome struct {
	Name                  string  `json:"name"`
	MaxNewTokens          int     `json:"max_new_tokens"`
	Tokens                []int   `json:"tokens"`
	PromptTokens          int     `json:"prompt_tokens"`
	ImageTokens           int     `json:"image_tokens"`
	GeneratedTokens       int     `json:"generated_tokens"`
	PrefillChunks         int     `json:"prefill_chunks"`
	FinishReason          string  `json:"finish_reason"`
	PrefillDurationMS     float64 `json:"prefill_duration_ms"`
	DecodeDurationMS      float64 `json:"decode_duration_ms"`
	WallSeconds           float64 `json:"wall_seconds"`
	DecodeTokensPerSecond float64 `json:"decode_tokens_per_second"`
}

type providerOutcome struct {
	Provider  string         `json:"provider"`
	Policy    string         `json:"policy"`
	Status    string         `json:"status"`
	Error     string         `json:"error,omitempty"`
	Execution *executionInfo `json:"execution,omitempty"`
	Case      *caseOutcome   `json:"case,omitempty"`
}

type priorEvidence struct {
	LogitsReportSHA256         string  `json:"logits_report_sha256"`
	LogitsReportBytes          int64   `json:"logits_report_bytes"`
	RuntimeReportSHA256        string  `json:"runtime_report_sha256"`
	RuntimeReportBytes         int64   `json:"runtime_report_bytes"`
	LogitsSchema               string  `json:"logits_schema"`
	RuntimeSchema              string  `json:"runtime_schema"`
	LogitsTotalForwardPasses   int     `json:"logits_total_forward_passes"`
	LogitsTop1MatchCount       int     `json:"logits_top1_match_count"`
	LogitsTop1Agreement        float64 `json:"logits_top1_agreement"`
	LogitsMinCosine            float64 `json:"logits_min_cosine"`
	HiddenMaxAbs               float64 `json:"hidden_max_abs"`
	RuntimeBaselineCPUStatus   string  `json:"runtime_baseline_cpu_status"`
	RuntimeBaselineCUDAStatus  string  `json:"runtime_baseline_cuda_status"`
	RuntimeCandidateCPUStatus  string  `json:"runtime_candidate_cpu_status"`
	RuntimeCandidateCUDAStatus string  `json:"runtime_candidate_cuda_status"`
	RuntimeCandidateCPUExact   int     `json:"runtime_candidate_cpu_exact_fixtures"`
	RuntimeCandidateCUDAExact  int     `json:"runtime_candidate_cuda_exact_fixtures"`
	RuntimeCandidateFixtureCnt int     `json:"runtime_candidate_fixture_count"`
	RuntimeCandidateStrictCUDA bool    `json:"runtime_candidate_strict_cuda"`
}

type longDecodeSummary struct {
	BaselineCPUTokens              []int   `json:"baseline_cpu_tokens"`
	BaselineCUDATokens             []int   `json:"baseline_cuda_tokens"`
	CandidateCPUTokens             []int   `json:"candidate_cpu_tokens"`
	CandidateCUDATokens            []int   `json:"candidate_cuda_tokens"`
	CPUBaselineCandidateExact      bool    `json:"cpu_baseline_candidate_exact"`
	CUDABaselineCandidateExact     bool    `json:"cuda_baseline_candidate_exact"`
	CandidateCPUCUDATokensMatch    bool    `json:"candidate_cpu_cuda_tokens_match"`
	BaselineCPUCUDATokensMatch     bool    `json:"baseline_cpu_cuda_tokens_match"`
	CandidateCPUCanonicalPrefix    bool    `json:"candidate_cpu_canonical_frozen_prefix"`
	CandidateCUDACanonicalPrefix   bool    `json:"candidate_cuda_canonical_frozen_prefix"`
	BaselineCPUCanonicalPrefix     bool    `json:"baseline_cpu_canonical_frozen_prefix"`
	BaselineCUDACanonicalPrefix    bool    `json:"baseline_cuda_canonical_frozen_prefix"`
	CPUMatchedPrefixTokens         int     `json:"cpu_matched_prefix_tokens"`
	CPUFirstMismatchIndex          int     `json:"cpu_first_mismatch_index"`
	CUDAMatchedPrefixTokens        int     `json:"cuda_matched_prefix_tokens"`
	CUDAFirstMismatchIndex         int     `json:"cuda_first_mismatch_index"`
	CandidateCPUGeneratedTokens    int     `json:"candidate_cpu_generated_tokens"`
	CandidateCUDAGeneratedTokens   int     `json:"candidate_cuda_generated_tokens"`
	BaselineCPUGeneratedTokens     int     `json:"baseline_cpu_generated_tokens"`
	BaselineCUDAGeneratedTokens    int     `json:"baseline_cuda_generated_tokens"`
	CandidateCPUFinishReason       string  `json:"candidate_cpu_finish_reason"`
	CandidateCUDAFinishReason      string  `json:"candidate_cuda_finish_reason"`
	BaselineCPUFinishReason        string  `json:"baseline_cpu_finish_reason"`
	BaselineCUDAFinishReason       string  `json:"baseline_cuda_finish_reason"`
	CandidateCPUDecodeTPS          float64 `json:"candidate_cpu_decode_tokens_per_second"`
	CandidateCUDADecodeTPS         float64 `json:"candidate_cuda_decode_tokens_per_second"`
	BaselineCPUDecodeTPS           float64 `json:"baseline_cpu_decode_tokens_per_second"`
	BaselineCUDADecodeTPS          float64 `json:"baseline_cuda_decode_tokens_per_second"`
	TimingSingleRunObservationOnly bool    `json:"timing_single_run_observation_only"`
}

type gateCriterion struct {
	ID          string `json:"id"`
	Description string `json:"description"`
	Threshold   string `json:"threshold"`
	Observed    string `json:"observed"`
	Pass        bool   `json:"pass"`
}

type gateResult struct {
	GateVersion             string          `json:"gate_version"`
	Draft                   bool            `json:"draft"`
	Signed                  bool            `json:"signed"`
	Adopted                 bool            `json:"adopted"`
	AdoptionStatus          string          `json:"adoption_status"`
	Criteria                []gateCriterion `json:"criteria"`
	PassedCount             int             `json:"passed_count"`
	TotalCount              int             `json:"total_count"`
	AllPassed               bool            `json:"all_passed"`
	RecommendedForAdoption  bool            `json:"recommended_for_adoption"`
	RecommendationIsBinding bool            `json:"recommendation_is_binding"`
	BlockingReasons         []string        `json:"blocking_reasons"`
}

type quantInfo struct {
	Mode          string   `json:"mode"`
	Algorithm     string   `json:"algorithm"`
	Bits          int      `json:"bits"`
	Symmetric     bool     `json:"symmetric"`
	NodesExcluded []string `json:"nodes_excluded"`
	SourceDecoder fileHash `json:"source_decoder"`
	Candidate     fileHash `json:"candidate_decoder"`
}

type fixtureInfo struct {
	Name               string `json:"name"`
	Width              int    `json:"width"`
	Height             int    `json:"height"`
	Prompt             string `json:"prompt"`
	ImageRawRGBSHA256  string `json:"image_raw_rgb_sha256"`
	FixturePNGSHA256   string `json:"fixture_png_sha256"`
	FrozenPrefixTokens []int  `json:"frozen_prefix_tokens"`
	PromptTokens       int    `json:"prompt_tokens"`
	ImageTokens        int    `json:"image_tokens"`
}

type report struct {
	Schema                  string                      `json:"schema"`
	ReportType              string                      `json:"report_type"`
	GeneratedAt             string                      `json:"generated_at"`
	Method                  string                      `json:"method"`
	SourceManifestSHA256    string                      `json:"source_manifest_sha256"`
	SourceManifestBytes     int64                       `json:"source_manifest_bytes"`
	ModelFamily             string                      `json:"model_family"`
	ModelRevision           string                      `json:"model_revision"`
	WeightsSHA256           string                      `json:"weights_sha256"`
	GraphContractVersion    string                      `json:"graph_contract_version"`
	ThresholdVersion        string                      `json:"threshold_version"`
	CandidateVariant        string                      `json:"candidate_variant"`
	CandidateManifestSHA256 string                      `json:"candidate_manifest_sha256"`
	CandidateManifestBytes  int64                       `json:"candidate_manifest_bytes"`
	CandidateEvaluationOnly bool                        `json:"candidate_evaluation_only"`
	CandidatePublished      bool                        `json:"candidate_published"`
	Quantization            quantInfo                   `json:"quantization"`
	PriorEvidence           priorEvidence               `json:"prior_evidence"`
	Fixture                 fixtureInfo                 `json:"fixture"`
	MaxNewTokens            int                         `json:"max_new_tokens"`
	Baseline                map[string]*providerOutcome `json:"baseline"`
	Candidate               map[string]*providerOutcome `json:"candidate"`
	LongDecode              longDecodeSummary           `json:"long_decode"`
	Gate                    gateResult                  `json:"gate"`
	Adopted                 bool                        `json:"adopted"`
	AdoptionStatus          string                      `json:"adoption_status"`
	Limitations             []string                    `json:"limitations"`
}

type manifestGraph struct {
	Vision  string `json:"vision"`
	Embed   string `json:"embed"`
	Decoder string `json:"decoder"`
}

type manifestDoc struct {
	ModelVersion string `json:"model_version"`
	VLM          struct {
		ModelFamily          string `json:"model_family"`
		ModelRevision        string `json:"model_revision"`
		WeightsSHA256        string `json:"weights_sha256"`
		GraphContractVersion int    `json:"graph_contract_version"`
		Quantization         struct {
			ActiveVariant string              `json:"active_variant"`
			Variants      map[string]struct{} `json:"variants"`
		} `json:"quantization"`
		Graphs struct {
			Variants map[string]manifestGraph `json:"variants"`
		} `json:"graphs"`
		Validation struct {
			ThresholdVersion string                    `json:"threshold_version"`
			Reports          map[string]manifestReport `json:"reports"`
		} `json:"validation"`
		Files map[string]manifestFile `json:"files"`
	} `json:"vlm"`
}

type manifestReport struct {
	Pass   bool   `json:"pass"`
	SHA256 string `json:"sha256"`
	Bytes  int64  `json:"bytes"`
}

type manifestFile struct {
	SHA256 string `json:"sha256"`
	Bytes  int64  `json:"bytes"`
}

func main() {
	reportPath := flag.String("report", defaultReportPath, "frozen Phase 41 long-decode report path")
	expectedSHA := flag.String("expected-sha256", "", "expected report SHA-256 (optional but recommended)")
	manifestPath := flag.String("manifest", "", "published Qwen3-VL-4B manifest path (optional)")
	expectedManifestSHA := flag.String("expected-manifest-sha256", "", "expected manifest SHA-256 (requires -manifest)")
	flag.Parse()
	if err := run(*reportPath, *expectedSHA, *manifestPath, *expectedManifestSHA); err != nil {
		fmt.Fprintf(os.Stderr, "qwen3vl4bqdqdecodecheck: %v\n", err)
		os.Exit(1)
	}
}

func run(reportPath, expectedSHA, manifestPath, expectedManifestSHA string) error {
	raw, err := os.ReadFile(reportPath)
	if err != nil {
		return fmt.Errorf("read report: %w", err)
	}
	sha := sha256Hex(raw)
	if expectedSHA != "" && sha != expectedSHA {
		return fmt.Errorf("report sha256=%s want %s", sha, expectedSHA)
	}
	if expectedManifestSHA != "" && strings.TrimSpace(manifestPath) == "" {
		return errors.New("-expected-manifest-sha256 requires -manifest")
	}
	var rep report
	if err := strictDecode(raw, &rep); err != nil {
		return err
	}
	if err := validateReport(&rep); err != nil {
		return err
	}
	fmt.Printf("OK schema=%s report_sha256=%s bytes=%d variant=%s candidate_manifest_sha256=%s max_new_tokens=%d generated=%d/%d gate_all_passed=%v recommended=%v adopted=%v\n",
		rep.Schema, sha, len(raw), rep.CandidateVariant, rep.CandidateManifestSHA256, rep.MaxNewTokens,
		rep.Candidate["cpu"].Case.GeneratedTokens, rep.Candidate["cuda"].Case.GeneratedTokens,
		rep.Gate.AllPassed, rep.Gate.RecommendedForAdoption, rep.Adopted)
	if strings.TrimSpace(manifestPath) != "" {
		mraw, err := os.ReadFile(manifestPath)
		if err != nil {
			return fmt.Errorf("read manifest: %w", err)
		}
		mSHA := sha256Hex(mraw)
		if expectedManifestSHA != "" && mSHA != expectedManifestSHA {
			return fmt.Errorf("manifest sha256=%s want %s", mSHA, expectedManifestSHA)
		}
		var m manifestDoc
		if err := json.Unmarshal(mraw, &m); err != nil {
			return fmt.Errorf("parse manifest: %w", err)
		}
		if err := bindManifest(&m, rep.CandidateVariant); err != nil {
			return err
		}
		fmt.Printf("BOUND manifest_sha256=%s model_version=%s active_variant=fp16\n", mSHA, m.ModelVersion)
	}
	return nil
}

func validateReport(r *report) error {
	if r.Schema != reportSchema {
		return fmt.Errorf("schema=%q want %q", r.Schema, reportSchema)
	}
	if r.ReportType != reportType {
		return fmt.Errorf("report_type=%q want %q", r.ReportType, reportType)
	}
	if r.Method != method {
		return fmt.Errorf("method=%q want frozen Phase 41 method", r.Method)
	}
	gt, err := time.Parse(time.RFC3339, r.GeneratedAt)
	if err != nil || gt.IsZero() || gt.UTC().Format(time.RFC3339) != r.GeneratedAt {
		return fmt.Errorf("generated_at=%q is not canonical UTC RFC3339", r.GeneratedAt)
	}
	if r.SourceManifestSHA256 != sourceManifestSHA256 || r.SourceManifestBytes != sourceManifestBytes {
		return fmt.Errorf("source manifest sha/bytes=%s/%d want %s/%d", r.SourceManifestSHA256, r.SourceManifestBytes, sourceManifestSHA256, sourceManifestBytes)
	}
	if r.ModelFamily != modelFamily || r.ModelRevision != modelRevision || r.WeightsSHA256 != weightsSHA256 ||
		r.GraphContractVersion != graphContract || r.ThresholdVersion != thresholdVersion {
		return fmt.Errorf("model metadata mismatch family=%q revision=%q weights=%q graph=%q threshold=%q", r.ModelFamily, r.ModelRevision, r.WeightsSHA256, r.GraphContractVersion, r.ThresholdVersion)
	}
	if r.CandidateVariant != "int8-qdq" {
		return fmt.Errorf("candidate_variant=%q want int8-qdq", r.CandidateVariant)
	}
	if r.CandidateManifestSHA256 != candidateManifestSHA || r.CandidateManifestBytes != candidateManifestLen {
		return fmt.Errorf("candidate manifest sha/bytes=%s/%d want %s/%d", r.CandidateManifestSHA256, r.CandidateManifestBytes, candidateManifestSHA, candidateManifestLen)
	}
	if !r.CandidateEvaluationOnly || r.CandidatePublished {
		return fmt.Errorf("candidate evaluation_only/published=%v/%v want true/false", r.CandidateEvaluationOnly, r.CandidatePublished)
	}
	q := r.Quantization
	if q.Mode != "int8-qdq-weight-only" || q.Algorithm != quantAlgorithm || q.Bits != 8 || !q.Symmetric ||
		len(q.NodesExcluded) != 1 || q.NodesExcluded[0] != "MatMul_03783" {
		return fmt.Errorf("quantization mode/algorithm/bits/symmetric/excluded mismatch: %+v", q)
	}
	if q.SourceDecoder.SHA256 != sourceDecoderSHA || q.SourceDecoder.Bytes != sourceDecoderBytes ||
		q.SourceDecoder.DataSHA256 != sourceDecoderDataSHA || q.SourceDecoder.DataBytes != sourceDecoderDataLen {
		return fmt.Errorf("quantization source decoder hashes mismatch: %+v", q.SourceDecoder)
	}
	if q.Candidate.SHA256 != candidateDecoderSHA || q.Candidate.Bytes != candidateDecoderLen ||
		q.Candidate.DataSHA256 != candidateDataSHA || q.Candidate.DataBytes != candidateDataLen {
		return fmt.Errorf("quantization candidate decoder hashes mismatch: %+v", q.Candidate)
	}
	if err := validatePrior(r.PriorEvidence); err != nil {
		return err
	}
	f := r.Fixture
	if f.Name != canonicalName || f.Width != 96 || f.Height != 64 || f.Prompt != "What is in this image?" ||
		f.ImageRawRGBSHA256 != canonicalRawSHA || f.FixturePNGSHA256 != canonicalPNGSHA ||
		!reflect.DeepEqual(f.FrozenPrefixTokens, []int{1986, 2168, 7952}) || f.PromptTokens != 86 || f.ImageTokens != 70 {
		return fmt.Errorf("fixture metadata mismatch: %+v", f)
	}
	if r.MaxNewTokens != 64 {
		return fmt.Errorf("max_new_tokens=%d want 64", r.MaxNewTokens)
	}
	if len(r.Baseline) != 2 || len(r.Candidate) != 2 {
		return fmt.Errorf("provider map sizes baseline=%d candidate=%d want 2/2", len(r.Baseline), len(r.Candidate))
	}
	baseCPU, baseCUDA := r.Baseline["cpu"], r.Baseline["cuda"]
	candCPU, candCUDA := r.Candidate["cpu"], r.Candidate["cuda"]
	if baseCPU == nil || baseCUDA == nil || candCPU == nil || candCUDA == nil {
		return errors.New("baseline/candidate must contain exactly cpu and cuda providers")
	}
	if err := validateProviderOutcome("baseline_cpu", baseCPU, "baseline", "cpu", "fp16", vlmPolicyCPUOnly, sourceManifestSHA256); err != nil {
		return err
	}
	if err := validateProviderOutcome("baseline_cuda", baseCUDA, "baseline", "cuda", "fp16", vlmPolicyRequireGPU, sourceManifestSHA256); err != nil {
		return err
	}
	if err := validateProviderOutcome("candidate_cpu", candCPU, "candidate", "cpu", "int8-qdq", vlmPolicyCPUOnly, candidateManifestSHA); err != nil {
		return err
	}
	if err := validateProviderOutcome("candidate_cuda", candCUDA, "candidate", "cuda", "int8-qdq", vlmPolicyRequireGPU, candidateManifestSHA); err != nil {
		return err
	}
	if err := validateTokenSHA("baseline_cpu", baseCPU.Case.Tokens, baselineCPUTokenSHA); err != nil {
		return err
	}
	if err := validateTokenSHA("baseline_cuda", baseCUDA.Case.Tokens, baselineCUDATokenSHA); err != nil {
		return err
	}
	if err := validateTokenSHA("candidate_cpu", candCPU.Case.Tokens, candidateCPUTokenSHA); err != nil {
		return err
	}
	if err := validateTokenSHA("candidate_cuda", candCUDA.Case.Tokens, candidateCUDATokenSHA); err != nil {
		return err
	}
	if err := validateLongDecode(r.LongDecode, baseCPU, baseCUDA, candCPU, candCUDA); err != nil {
		return err
	}
	if err := validateGate(r.Gate, r.PriorEvidence, r.LongDecode); err != nil {
		return err
	}
	if r.Adopted || r.AdoptionStatus != adoptionStatus {
		return fmt.Errorf("adopted/adoption_status=%v/%q want false/%q", r.Adopted, r.AdoptionStatus, adoptionStatus)
	}
	if err := validateLimitations(r.Limitations); err != nil {
		return err
	}
	return nil
}

func validatePrior(p priorEvidence) error {
	if p.LogitsReportSHA256 != logitsReportSHA || p.LogitsReportBytes != logitsReportLen ||
		p.RuntimeReportSHA256 != runtimeReportSHA || p.RuntimeReportBytes != runtimeReportLen ||
		p.LogitsSchema != "m40-qwen3vl-4b-qdq-logits-report-v1" ||
		p.RuntimeSchema != "m40-qwen3vl-4b-qdq-runtime-report-v1" {
		return fmt.Errorf("prior frozen report digests/schemas mismatch: %+v", p)
	}
	if p.LogitsTotalForwardPasses != 12 || p.LogitsTop1MatchCount != 12 ||
		math.Abs(p.LogitsTop1Agreement-logitsTop1Agreement) > 1e-12 ||
		math.Abs(p.LogitsMinCosine-logitsMinCosine) > 1e-15 ||
		math.Abs(p.HiddenMaxAbs-hiddenMaxAbs) > 1e-12 {
		return fmt.Errorf("prior logits metrics mismatch: %+v", p)
	}
	if p.RuntimeBaselineCPUStatus != "passed" || p.RuntimeBaselineCUDAStatus != "passed" ||
		p.RuntimeCandidateCPUStatus != "passed" || p.RuntimeCandidateCUDAStatus != "passed" ||
		p.RuntimeCandidateCPUExact != 5 || p.RuntimeCandidateCUDAExact != 5 ||
		p.RuntimeCandidateFixtureCnt != 5 || !p.RuntimeCandidateStrictCUDA {
		return fmt.Errorf("prior runtime evidence mismatch: %+v", p)
	}
	return nil
}

func validateProviderOutcome(label string, o *providerOutcome, role, provider, variant, policy, manifestSHA string) error {
	if o.Provider != provider || o.Policy != policy {
		return fmt.Errorf("%s provider/policy=%q/%q want %q/%q", label, o.Provider, o.Policy, provider, policy)
	}
	if o.Status != "passed" || o.Error != "" {
		return fmt.Errorf("%s status/error=%q/%q want passed/empty", label, o.Status, o.Error)
	}
	if o.Execution == nil || o.Case == nil {
		return fmt.Errorf("%s execution/case missing", label)
	}
	ex := o.Execution
	if ex.Policy != policy || ex.Provider != provider || ex.ORTReportedVersion != ortVersion ||
		ex.Variant != variant || ex.ActivationDType != "float16" || ex.GraphContractVersion != graphContract ||
		!ex.HashVerifyEnabled || ex.SessionInitSeconds <= 0 || math.IsNaN(ex.SessionInitSeconds) || math.IsInf(ex.SessionInitSeconds, 0) {
		return fmt.Errorf("%s execution metadata mismatch: %+v", label, ex)
	}
	if !strings.HasSuffix(ex.ModelArtifactID, "#manifest-sha256:"+manifestSHA) {
		return fmt.Errorf("%s model_artifact_id=%q does not bind manifest %s", label, ex.ModelArtifactID, manifestSHA)
	}
	if provider == "cuda" {
		if !ex.CUDAInitialized || !ex.StrictEP || ex.VisionProvider != "cuda" || ex.DecoderProvider != "cuda" || ex.EmbedProvider != "cpu" {
			return fmt.Errorf("%s strict CUDA placement mismatch: %+v", label, ex)
		}
	} else {
		if ex.CUDAInitialized || ex.StrictEP || ex.VisionProvider != "cpu" || ex.DecoderProvider != "cpu" || ex.EmbedProvider != "cpu" {
			return fmt.Errorf("%s CPU placement mismatch: %+v", label, ex)
		}
	}
	c := o.Case
	if c.Name != canonicalName || c.MaxNewTokens != 64 || c.PromptTokens != 86 || c.ImageTokens != 70 || c.PrefillChunks != 1 {
		return fmt.Errorf("%s case metadata mismatch: %+v", label, c)
	}
	if len(c.Tokens) == 0 || c.GeneratedTokens != len(c.Tokens) || c.GeneratedTokens > 64 {
		return fmt.Errorf("%s generated/token length mismatch: generated=%d len=%d", label, c.GeneratedTokens, len(c.Tokens))
	}
	if c.GeneratedTokens == 64 && c.FinishReason != "max_new_tokens" {
		return fmt.Errorf("%s finish_reason=%q want max_new_tokens for 64 generated tokens", label, c.FinishReason)
	}
	if c.GeneratedTokens < 64 && c.FinishReason != "stop" {
		return fmt.Errorf("%s finish_reason=%q want stop for early stop (%d tokens)", label, c.FinishReason, c.GeneratedTokens)
	}
	if !(c.PrefillDurationMS > 0) || !(c.DecodeDurationMS > 0) || !(c.WallSeconds > 0) ||
		math.IsNaN(c.PrefillDurationMS) || math.IsNaN(c.DecodeDurationMS) || math.IsNaN(c.WallSeconds) {
		return fmt.Errorf("%s timings invalid: prefill=%v decode=%v wall=%v", label, c.PrefillDurationMS, c.DecodeDurationMS, c.WallSeconds)
	}
	wantTPS := round6(float64(c.GeneratedTokens) / (c.DecodeDurationMS / 1000.0))
	if math.Abs(c.DecodeTokensPerSecond-wantTPS) > 1e-4 || c.DecodeTokensPerSecond <= 0 {
		return fmt.Errorf("%s decode_tokens_per_second=%v want %v", label, c.DecodeTokensPerSecond, wantTPS)
	}
	if !hasPrefix(c.Tokens, []int{1986, 2168, 7952}) {
		return fmt.Errorf("%s tokens do not start with frozen canonical prefix [1986 2168 7952]", label)
	}
	return nil
}

func validateTokenSHA(label string, tokens []int, want string) error {
	raw, err := json.Marshal(tokens)
	if err != nil {
		return fmt.Errorf("%s token marshal: %w", label, err)
	}
	got := sha256Hex(raw)
	if got != want {
		return fmt.Errorf("%s token sequence sha256=%s want %s (len=%d)", label, got, want, len(tokens))
	}
	return nil
}

func validateLongDecode(s longDecodeSummary, baseCPU, baseCUDA, candCPU, candCUDA *providerOutcome) error {
	bCPU, bCUDA := baseCPU.Case, baseCUDA.Case
	cCPU, cCUDA := candCPU.Case, candCUDA.Case
	if !reflect.DeepEqual(s.BaselineCPUTokens, bCPU.Tokens) || !reflect.DeepEqual(s.BaselineCUDATokens, bCUDA.Tokens) ||
		!reflect.DeepEqual(s.CandidateCPUTokens, cCPU.Tokens) || !reflect.DeepEqual(s.CandidateCUDATokens, cCUDA.Tokens) {
		return errors.New("long_decode token summaries do not match provider cases")
	}
	if s.CPUBaselineCandidateExact != equalInts(bCPU.Tokens, cCPU.Tokens) ||
		s.CUDABaselineCandidateExact != equalInts(bCUDA.Tokens, cCUDA.Tokens) ||
		s.CandidateCPUCUDATokensMatch != equalInts(cCPU.Tokens, cCUDA.Tokens) ||
		s.BaselineCPUCUDATokensMatch != equalInts(bCPU.Tokens, bCUDA.Tokens) {
		return errors.New("long_decode exact/match booleans do not match token sequences")
	}
	if !s.CPUBaselineCandidateExact || !s.CUDABaselineCandidateExact || !s.CandidateCPUCUDATokensMatch || !s.BaselineCPUCUDATokensMatch {
		return errors.New("long_decode requires exact CPU/CUDA baseline/candidate token parity")
	}
	if !s.CandidateCPUCanonicalPrefix || !s.CandidateCUDACanonicalPrefix || !s.BaselineCPUCanonicalPrefix || !s.BaselineCUDACanonicalPrefix ||
		s.CandidateCPUCanonicalPrefix != hasPrefix(cCPU.Tokens, []int{1986, 2168, 7952}) ||
		s.CandidateCUDACanonicalPrefix != hasPrefix(cCUDA.Tokens, []int{1986, 2168, 7952}) {
		return errors.New("long_decode canonical frozen prefix flags inconsistent")
	}
	if s.CPUMatchedPrefixTokens != matchedPrefix(bCPU.Tokens, cCPU.Tokens) || s.CUDAFirstMismatchIndex != firstMismatch(bCUDA.Tokens, cCUDA.Tokens) ||
		s.CUDAMatchedPrefixTokens != matchedPrefix(bCUDA.Tokens, cCUDA.Tokens) || s.CPUFirstMismatchIndex != firstMismatch(bCPU.Tokens, cCPU.Tokens) {
		return errors.New("long_decode matched-prefix/first-mismatch fields inconsistent")
	}
	if s.CandidateCPUGeneratedTokens != cCPU.GeneratedTokens || s.CandidateCUDAGeneratedTokens != cCUDA.GeneratedTokens ||
		s.BaselineCPUGeneratedTokens != bCPU.GeneratedTokens || s.BaselineCUDAGeneratedTokens != bCUDA.GeneratedTokens ||
		s.CandidateCPUFinishReason != cCPU.FinishReason || s.CandidateCUDAFinishReason != cCUDA.FinishReason ||
		s.BaselineCPUFinishReason != bCPU.FinishReason || s.BaselineCUDAFinishReason != bCUDA.FinishReason {
		return errors.New("long_decode generated/finish summary mismatch")
	}
	if s.CandidateCPUDecodeTPS != cCPU.DecodeTokensPerSecond || s.CandidateCUDADecodeTPS != cCUDA.DecodeTokensPerSecond ||
		s.BaselineCPUDecodeTPS != bCPU.DecodeTokensPerSecond || s.BaselineCUDADecodeTPS != bCUDA.DecodeTokensPerSecond {
		return errors.New("long_decode decode_tokens_per_second summary mismatch")
	}
	if !s.TimingSingleRunObservationOnly {
		return errors.New("long_decode timing_single_run_observation_only must be true")
	}
	if s.CandidateCPUGeneratedTokens < 32 || s.CandidateCUDAGeneratedTokens < 32 {
		return fmt.Errorf("long_decode coverage too small: cpu=%d cuda=%d want >=32", s.CandidateCPUGeneratedTokens, s.CandidateCUDAGeneratedTokens)
	}
	return nil
}

func validateGate(g gateResult, p priorEvidence, s longDecodeSummary) error {
	if g.GateVersion != gateVersion || !g.Draft || g.Signed || g.Adopted || g.AdoptionStatus != adoptionStatus || g.RecommendationIsBinding {
		return fmt.Errorf("gate version/draft/signed/adopted/status/binding mismatch: %+v", g)
	}
	wantCriteria := expectedCriteria(p, s)
	if !reflect.DeepEqual(g.Criteria, wantCriteria) {
		return errors.New("gate criteria do not match recomputed draft gate v1 expectations")
	}
	passed := 0
	for _, c := range g.Criteria {
		if c.Pass {
			passed++
		}
	}
	all := passed == len(wantCriteria)
	if g.PassedCount != passed || g.TotalCount != len(wantCriteria) || g.AllPassed != all || g.RecommendedForAdoption != all {
		return fmt.Errorf("gate counts/all_passed/recommended mismatch passed=%d total=%d all=%v rec=%v", g.PassedCount, g.TotalCount, g.AllPassed, g.RecommendedForAdoption)
	}
	if len(g.BlockingReasons) < 2 ||
		!strings.Contains(strings.Join(g.BlockingReasons, " "), "draft proposal") ||
		!strings.Contains(strings.Join(g.BlockingReasons, " "), "task-quality") {
		return errors.New("gate blocking_reasons missing draft/task-quality blockers")
	}
	if !all && !strings.Contains(strings.Join(g.BlockingReasons, " "), "failed gate criteria") {
		return errors.New("gate failed criteria not listed in blocking_reasons")
	}
	return nil
}

func expectedCriteria(p priorEvidence, s longDecodeSummary) []gateCriterion {
	c := make([]gateCriterion, 0, 11)
	add := func(id, desc, threshold, observed string, pass bool) {
		c = append(c, gateCriterion{ID: id, Description: desc, Threshold: threshold, Observed: observed, Pass: pass})
	}
	add("prior_logits_top1_agreement", "Phase 40 frozen logits top1 agreement across 12 teacher-forced forwards", ">= 0.90", fmt.Sprintf("%.6f", p.LogitsTop1Agreement), p.LogitsTop1Agreement >= 0.90)
	add("prior_logits_min_cosine", "Phase 40 frozen logits min cosine", ">= 0.99", fmt.Sprintf("%.6f", p.LogitsMinCosine), p.LogitsMinCosine >= 0.99)
	add("prior_hidden_max_abs", "Phase 40 frozen hidden max absolute error", "<= 16.0", fmt.Sprintf("%.6f", p.HiddenMaxAbs), p.HiddenMaxAbs <= 16.0)
	add("prior_runtime_candidate_cpu", "Phase 40 frozen runtime candidate CPU status and exact fixtures", "passed and 5/5 exact", fmt.Sprintf("%s %d/%d", p.RuntimeCandidateCPUStatus, p.RuntimeCandidateCPUExact, p.RuntimeCandidateFixtureCnt), p.RuntimeCandidateCPUStatus == "passed" && p.RuntimeCandidateCPUExact == 5 && p.RuntimeCandidateFixtureCnt == 5)
	add("prior_runtime_candidate_cuda", "Phase 40 frozen runtime candidate strict CUDA status and exact fixtures", "strict_ep=true, passed and 5/5 exact", fmt.Sprintf("%s %d/%d strict=%v", p.RuntimeCandidateCUDAStatus, p.RuntimeCandidateCUDAExact, p.RuntimeCandidateFixtureCnt, p.RuntimeCandidateStrictCUDA), p.RuntimeCandidateCUDAStatus == "passed" && p.RuntimeCandidateCUDAExact == 5 && p.RuntimeCandidateFixtureCnt == 5 && p.RuntimeCandidateStrictCUDA)
	add("long_decode_candidate_cpu_exact", "Candidate CPU long decode matches baseline CPU token-for-token", "exact 64-token sequence", fmt.Sprintf("exact=%v generated=%d finish=%s matched_prefix=%d", s.CPUBaselineCandidateExact, s.CandidateCPUGeneratedTokens, s.CandidateCPUFinishReason, s.CPUMatchedPrefixTokens), s.CPUBaselineCandidateExact)
	add("long_decode_candidate_cuda_exact", "Candidate CUDA long decode matches baseline CUDA token-for-token", "exact 64-token sequence", fmt.Sprintf("exact=%v generated=%d finish=%s matched_prefix=%d", s.CUDABaselineCandidateExact, s.CandidateCUDAGeneratedTokens, s.CandidateCUDAFinishReason, s.CUDAMatchedPrefixTokens), s.CUDABaselineCandidateExact)
	add("long_decode_candidate_cross_provider", "Candidate CPU and CUDA long decode tokens are identical", "identical token sequences", fmt.Sprintf("match=%v cpu_n=%d cuda_n=%d", s.CandidateCPUCUDATokensMatch, len(s.CandidateCPUTokens), len(s.CandidateCUDATokens)), s.CandidateCPUCUDATokensMatch)
	add("long_decode_baseline_cross_provider", "Baseline CPU and CUDA long decode tokens are identical (control)", "identical token sequences", fmt.Sprintf("match=%v cpu_n=%d cuda_n=%d", s.BaselineCPUCUDATokensMatch, len(s.BaselineCPUTokens), len(s.BaselineCUDATokens)), s.BaselineCPUCUDATokensMatch)
	add("long_decode_canonical_frozen_prefix", "Candidate CPU/CUDA long decode starts with the frozen canonical 3-token prefix", "[1986,2168,7952] prefix on both providers", fmt.Sprintf("cpu=%v cuda=%v", s.CandidateCPUCanonicalPrefix, s.CandidateCUDACanonicalPrefix), s.CandidateCPUCanonicalPrefix && s.CandidateCUDACanonicalPrefix)
	add("long_decode_token_coverage", "Candidate long decode generated at least 32 greedy tokens (max_new_tokens=64)", ">= 32 tokens", fmt.Sprintf("cpu=%d cuda=%d", s.CandidateCPUGeneratedTokens, s.CandidateCUDAGeneratedTokens), s.CandidateCPUGeneratedTokens >= 32 && s.CandidateCUDAGeneratedTokens >= 32)
	return c
}

func validateLimitations(ls []string) error {
	if len(ls) != 6 {
		return fmt.Errorf("limitations count=%d want 6", len(ls))
	}
	joined := strings.Join(ls, " ")
	for _, needle := range []string{
		"temporary Phase 40/41", "single greedy 64-token", "single-run cold-session",
		"unsigned by the owner", "CPU-only execution providers", "load_failed/run_failed",
	} {
		if !strings.Contains(joined, needle) {
			return fmt.Errorf("limitations missing required disclosure %q", needle)
		}
	}
	return nil
}

const (
	vlmPolicyCPUOnly    = "cpu_only"
	vlmPolicyRequireGPU = "require_gpu"
)

func strictDecode(raw []byte, v any) error {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(v); err != nil {
		return fmt.Errorf("decode report: %w", err)
	}
	var extra any
	if err := dec.Decode(&extra); err != io.EOF {
		return errors.New("report has trailing JSON content")
	}
	return nil
}

func bindManifest(m *manifestDoc, variant string) error {
	if m.ModelVersion != expectedManifestVer {
		return fmt.Errorf("manifest model_version=%q want %q", m.ModelVersion, expectedManifestVer)
	}
	v := &m.VLM
	if v.ModelFamily != modelFamily || v.ModelRevision != modelRevision || v.WeightsSHA256 != weightsSHA256 ||
		v.GraphContractVersion != 3 || v.Validation.ThresholdVersion != thresholdVersion {
		return fmt.Errorf("manifest model metadata mismatch")
	}
	if v.Quantization.ActiveVariant != "fp16" {
		return fmt.Errorf("manifest active_variant=%q want fp16 (candidate %q must stay unpublished)", v.Quantization.ActiveVariant, variant)
	}
	if len(v.Quantization.Variants) != 1 {
		return fmt.Errorf("manifest quantization variants changed: %d entries", len(v.Quantization.Variants))
	}
	if _, ok := v.Quantization.Variants["fp16"]; !ok {
		return errors.New("manifest quantization variants missing fp16")
	}
	if len(v.Graphs.Variants) != 1 {
		return fmt.Errorf("manifest graph variants changed: %d entries", len(v.Graphs.Variants))
	}
	g, ok := v.Graphs.Variants["fp16"]
	if !ok || g.Vision != "fp16/vision.onnx" || g.Embed != "fp16/embed_tokens.onnx" || g.Decoder != "fp16/decoder.onnx" {
		return fmt.Errorf("manifest fp16 graph paths mismatch: %+v", g)
	}
	if len(v.Validation.Reports) != 2 {
		return fmt.Errorf("manifest validation reports changed: %d entries", len(v.Validation.Reports))
	}
	rep34, ok1 := v.Validation.Reports["fp16_L5_e2e"]
	rep35, ok2 := v.Validation.Reports["fp16_L5_e2e_cuda"]
	if !ok1 || !ok2 || rep34.SHA256 != phase34ReportSHA || rep34.Bytes != phase34ReportBytes || !rep34.Pass ||
		rep35.SHA256 != phase35ReportSHA || rep35.Bytes != phase35ReportBytes || !rep35.Pass {
		return errors.New("manifest frozen Phase 34/35 validation report digests mismatch")
	}
	wantFiles := []string{
		"config.json", "tokenizer.json", "tokenizer_config.json", "preprocessor_config.json",
		"processor_config.json", "chat_template.json", "chat_template.jinja", "generation_config.json",
		"fp16/vision.onnx", "fp16/vision.onnx.data", "fp16/embed_tokens.onnx", "fp16/embed_tokens.onnx.data",
		"fp16/decoder.onnx", "fp16/decoder.onnx.data", "export_record_fp16.json",
		"validation-report-fp16-L5-e2e.json", "debug_record_fp16.json",
		"validation-report-fp16-cuda-L5-e2e.json",
	}
	if len(v.Files) != len(wantFiles) {
		return fmt.Errorf("manifest files count=%d want %d", len(v.Files), len(wantFiles))
	}
	for _, f := range wantFiles {
		if _, ok := v.Files[f]; !ok {
			return fmt.Errorf("manifest missing frozen file %q", f)
		}
	}
	for f := range v.Files {
		if strings.HasPrefix(f, "int4/") || strings.HasPrefix(f, "int8/") || strings.HasPrefix(f, "int8-qdq/") || strings.HasPrefix(f, "fp32/") {
			return fmt.Errorf("manifest contains unpublished quantized file %q", f)
		}
		if !contains(wantFiles, f) {
			return fmt.Errorf("manifest contains unexpected file %q", f)
		}
	}
	dec := v.Files["fp16/decoder.onnx"]
	decData := v.Files["fp16/decoder.onnx.data"]
	if dec.SHA256 != sourceDecoderSHA || dec.Bytes != sourceDecoderBytes || decData.SHA256 != sourceDecoderDataSHA || decData.Bytes != sourceDecoderDataLen {
		return errors.New("manifest fp16 decoder digests mismatch")
	}
	return nil
}

func contains(xs []string, s string) bool {
	for _, x := range xs {
		if x == s {
			return true
		}
	}
	return false
}

func hasPrefix(a, prefix []int) bool {
	if len(a) < len(prefix) {
		return false
	}
	for i := range prefix {
		if a[i] != prefix[i] {
			return false
		}
	}
	return true
}

func equalInts(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func matchedPrefix(a, b []int) int {
	n := len(a)
	if len(b) < n {
		n = len(b)
	}
	i := 0
	for i < n && a[i] == b[i] {
		i++
	}
	return i
}

func firstMismatch(a, b []int) int {
	n := len(a)
	if len(b) < n {
		n = len(b)
	}
	for i := 0; i < n; i++ {
		if a[i] != b[i] {
			return i
		}
	}
	if len(a) == len(b) {
		return -1
	}
	return n
}

func round6(v float64) float64 {
	return float64(int64(v*1e6+0.5)) / 1e6
}

func sha256Hex(b []byte) string {
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}
