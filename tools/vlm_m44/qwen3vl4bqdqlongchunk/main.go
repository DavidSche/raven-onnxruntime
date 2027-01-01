// Command qwen3vl4bqdqlongchunk extends Phase 40/41/42 static QDQ INT8 evaluation
// to a five-fixture 256-token greedy long-decode and chunked-prefill (256-token
// chunk) parity probe on CPU and strict CUDA EP, with one repeated canonical run
// per provider and a draft gate v3 proposal. The candidate remains temporary,
// unpublished and not adopted.
package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	_ "embed"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"image"
	"image/png"
	"os"
	"path/filepath"
	"runtime/debug"
	"sort"
	"strings"
	"time"

	"github.com/DavidSche/raven-onnxruntime/vision/qwen3vl"
	"github.com/DavidSche/raven-onnxruntime/vision/vlm"
)

const (
	reportSchema = "m44-qwen3vl-4b-qdq-longdecode-chunked-prefill-report-v1"
	reportType   = "vlm_m44_qwen3vl_4b_qdq_long_decode_and_chunked_prefill_parity_v1"
	method       = "live_go_runtime_cpu_and_cuda_strict_ep_inference_published_fp16_baseline_vs_temporary_static_qdq_int8_candidate; 5 fixtures with 256-token greedy long-decode horizon on 4 fixtures and 16-token horizon on a 297-token prompt fixture; PrefillChunkTokens=256 forcing a 2-chunk prefill case; canonical repeat=1 additional run per provider; phase40/phase41/phase42_frozen_evidence_gate_v3_draft"

	sourceManifestSHA256      = "5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782"
	sourceManifestBytes       = int64(14984)
	candidateManifestSHA256   = "1b51dfd496a4054ba4bce56caad3550a4be704477406f29682b176c3b72a3fd4"
	candidateManifestBytes    = int64(15061)
	logitsReportSHA256        = "d86cfa43d25d14cf7c5b3341fc808b8c50eb3ac89e103a44706daf5ebf8d393b"
	logitsReportBytes         = int64(19223)
	runtimeReportSHA256       = "e7195eb2dbed779138357bebd9244c641a19e4082abccf12bc106773ce2dc30f"
	runtimeReportBytes        = int64(26562)
	phase41ReportSHA256       = "9a58d223dc89a714231217b7e13c1ab8726e3db23187cb0dd84a2774f3c3e7e1"
	phase41ReportBytes        = int64(21670)
	phase41TokenSHA256        = "3d05ca52977848a640e56ccb1b590d73c619d053fd19a08b14ef79f9ca5b897d"
	phase42ReportSHA256       = "74e58f753d5afe9c9fdc19aee25a2975a9aa7a21af9a297669b65e64f3b62103"
	phase42ReportBytes        = int64(66144)
	modelFamily               = "qwen3-vl"
	modelRevision             = "Qwen/Qwen3-VL-4B-Instruct@ebb281ec70b05090aa6165b016eac8ec08e71b17"
	weightsSHA256             = "0b6fede7f8ae1facb47bac46b1e1e68189aa9a5dacce38a6ce12ddf0966d3209"
	graphContract             = "3"
	thresholdVersion          = "m4-fp16-thresholds-v2"
	gateVersion               = "m44-qdq-int8-gate-v3-draft"
	priorGateVersion          = "m41-qdq-int8-gate-v1-draft"
	adoptionStatus            = "not_adopted_pending_owner_signoff_and_task_quality_eval"
	canonicalName             = "small_96x64"
	canonicalPrompt           = "What is in this image?"
	canonicalRawSHA256        = "68610c152ba70d29e1dae1e9ac192f191612870d31cbb97e81fa226b35112bbc"
	canonicalPNGSHA256        = "c5d4fa12c6cbdd8d6b005c2d1cce889ff589decfe3979760a34de2c5106beb3e"
	sourceDecoderSHA256       = "fbeaa4a7fa493fea9c58c89c814fa1c07345288b3541726da43864d1905f636e"
	sourceDecoderBytes        = int64(765660)
	sourceDecoderDataSHA256   = "40b4528e8b106332adb14aa0602715e2eabea3991785852a78decee58ba89cf7"
	sourceDecoderDataBytes    = int64(8044544000)
	candidateDecoderSHA256    = "acc9f7602bc2779e2e586abef1002dda647200794cb31d7667eec48a88182006"
	candidateDecoderBytes     = int64(457394)
	candidateDecoderDataSHA   = "dfe3abb7d2301c7d2829f2db1ebbe473384949ddf168e89b708af29679fdbf84"
	candidateDecoderDataLen   = int64(4413813760)
	quantizationAlgorithm     = "static QDQ weight-only per-output-channel symmetric int8 (MatMul weights DequantizeLinear->fp16, activations fp16)"
	defaultMaxNew             = 256
	defaultRepeat             = 1
	defaultReportPath         = "tools/vlm_m44/out/longdecode-chunked-prefill-report-qdq-int8.json"
	defaultModelDir           = "models/vlm/qwen3-vl-4b-onnx"
	defaultLogitsReportPath   = "tools/vlm_m40/out/logits-report-qdq-int8.json"
	defaultRuntimeReportPath  = "tools/vlm_m40/out/runtime-report-qdq-int8.json"
	defaultPhase41ReportPath  = "tools/vlm_m41/out/longdecode-report-qdq-int8.json"
	defaultPhase42ReportPath  = "tools/vlm_m42/out/multifixture-stability-report-qdq-int8.json"
	defaultPrefillChunkTokens = 256
	detailedPrompt            = "Describe this image in detail, including colors, shapes, spatial layout, and any visible text."
	longPrompt                = "Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. "
)

//go:embed fixtures/small_96x64.png
var canonicalPNG []byte

type fileHash struct {
	SHA256     string `json:"sha256"`
	Bytes      int64  `json:"bytes,omitempty"`
	DataSHA256 string `json:"data_sha256,omitempty"`
	DataBytes  int64  `json:"data_bytes,omitempty"`
}

type quantRecord struct {
	Mode              string   `json:"mode"`
	Algorithm         string   `json:"algorithm"`
	Bits              int      `json:"bits"`
	BlockSize         int      `json:"block_size"`
	Symmetric         bool     `json:"symmetric"`
	NodesExcluded     []string `json:"nodes_excluded"`
	SourceDecoder     fileHash `json:"source_decoder_info"`
	OutputModel       fileHash `json:"output_model_info"`
	OutputModelPath   string   `json:"output_model"`
	SourceDecoderPath string   `json:"source_decoder"`
}

type evalFileEntry struct {
	SHA256 string `json:"sha256"`
	Bytes  int64  `json:"bytes"`
}

type evalModelRecord struct {
	Schema                  string                   `json:"schema"`
	Published               bool                     `json:"published"`
	SourceManifestSHA256    string                   `json:"source_manifest_sha256"`
	CandidateVariant        string                   `json:"candidate_variant"`
	CandidateManifestSHA256 string                   `json:"candidate_manifest_sha256"`
	CandidateManifestBytes  int64                    `json:"candidate_manifest_bytes"`
	QuantizationRecord      quantRecord              `json:"quantization_record"`
	Files                   map[string]evalFileEntry `json:"files"`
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

type fixtureInfo struct {
	Name                  string `json:"name"`
	Kind                  string `json:"kind"`
	Seed                  int64  `json:"seed"`
	Width                 int    `json:"width"`
	Height                int    `json:"height"`
	Prompt                string `json:"prompt"`
	MaxNewTokens          int    `json:"max_new_tokens"`
	ExpectedPrefillChunks int    `json:"expected_prefill_chunks"`
	ImageRawRGBSHA256     string `json:"image_raw_rgb_sha256"`
	FixturePNGSHA256      string `json:"fixture_png_sha256"`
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

type caseComparison struct {
	Name                string `json:"name"`
	MaxNewTokens        int    `json:"max_new_tokens"`
	BaselineTokens      []int  `json:"baseline_tokens"`
	CandidateTokens     []int  `json:"candidate_tokens"`
	ExactMatch          bool   `json:"exact_match"`
	MatchedPrefixTokens int    `json:"matched_prefix_tokens"`
	FirstMismatchIndex  int    `json:"first_mismatch_index"`
}

type benchRun struct {
	Tokens                []int   `json:"tokens"`
	WallSeconds           float64 `json:"wall_seconds"`
	PrefillDurationMS     float64 `json:"prefill_duration_ms"`
	DecodeDurationMS      float64 `json:"decode_duration_ms"`
	DecodeTokensPerSecond float64 `json:"decode_tokens_per_second"`
}

type benchmarkInfo struct {
	Repeat                         int        `json:"repeat"`
	Runs                           []benchRun `json:"runs"`
	TokensIdenticalToCanonicalCase bool       `json:"tokens_identical_to_canonical_case"`
	MedianWallSeconds              float64    `json:"median_wall_seconds"`
	MinWallSeconds                 float64    `json:"min_wall_seconds"`
	MaxWallSeconds                 float64    `json:"max_wall_seconds"`
	MedianPrefillDurationMS        float64    `json:"median_prefill_duration_ms"`
	MinPrefillDurationMS           float64    `json:"min_prefill_duration_ms"`
	MaxPrefillDurationMS           float64    `json:"max_prefill_duration_ms"`
	MedianDecodeDurationMS         float64    `json:"median_decode_duration_ms"`
	MinDecodeDurationMS            float64    `json:"min_decode_duration_ms"`
	MaxDecodeDurationMS            float64    `json:"max_decode_duration_ms"`
	MedianDecodeTokensPerSecond    float64    `json:"median_decode_tokens_per_second"`
	MinDecodeTokensPerSecond       float64    `json:"min_decode_tokens_per_second"`
	MaxDecodeTokensPerSecond       float64    `json:"max_decode_tokens_per_second"`
	TimingObservationOnly          bool       `json:"timing_observation_only"`
}

type providerOutcome struct {
	Provider    string           `json:"provider"`
	Policy      string           `json:"policy"`
	Status      string           `json:"status"`
	Error       string           `json:"error,omitempty"`
	Execution   *executionInfo   `json:"execution,omitempty"`
	Cases       []caseOutcome    `json:"cases,omitempty"`
	Comparisons []caseComparison `json:"comparisons,omitempty"`
	Benchmark   *benchmarkInfo   `json:"benchmark,omitempty"`
}

type priorEvidence struct {
	LogitsReportSHA256          string  `json:"phase40_logits_report_sha256"`
	LogitsReportBytes           int64   `json:"phase40_logits_report_bytes"`
	LogitsSchema                string  `json:"phase40_logits_schema"`
	LogitsTotalForwardPasses    int     `json:"phase40_logits_total_forward_passes"`
	LogitsTop1MatchCount        int     `json:"phase40_logits_top1_match_count"`
	LogitsTop1Agreement         float64 `json:"phase40_logits_top1_agreement"`
	LogitsMinCosine             float64 `json:"phase40_logits_min_cosine"`
	HiddenMaxAbs                float64 `json:"phase40_hidden_max_abs"`
	RuntimeReportSHA256         string  `json:"phase40_runtime_report_sha256"`
	RuntimeReportBytes          int64   `json:"phase40_runtime_report_bytes"`
	RuntimeSchema               string  `json:"phase40_runtime_schema"`
	RuntimeBaselineCPUStatus    string  `json:"phase40_runtime_baseline_cpu_status"`
	RuntimeBaselineCUDAStatus   string  `json:"phase40_runtime_baseline_cuda_status"`
	RuntimeCandidateCPUStatus   string  `json:"phase40_runtime_candidate_cpu_status"`
	RuntimeCandidateCUDAStatus  string  `json:"phase40_runtime_candidate_cuda_status"`
	RuntimeCandidateCPUExact    int     `json:"phase40_runtime_candidate_cpu_exact_fixtures"`
	RuntimeCandidateCUDAExact   int     `json:"phase40_runtime_candidate_cuda_exact_fixtures"`
	RuntimeCandidateFixtureCnt  int     `json:"phase40_runtime_candidate_fixture_count"`
	RuntimeCandidateStrictCUDA  bool    `json:"phase40_runtime_candidate_strict_cuda"`
	Phase41ReportSHA256         string  `json:"phase41_longdecode_report_sha256"`
	Phase41ReportBytes          int64   `json:"phase41_longdecode_report_bytes"`
	Phase41Schema               string  `json:"phase41_longdecode_schema"`
	Phase41GateVersion          string  `json:"phase41_gate_version"`
	Phase41GatePassedCount      int     `json:"phase41_gate_passed_count"`
	Phase41GateTotalCount       int     `json:"phase41_gate_total_count"`
	Phase41GateAllPassed        bool    `json:"phase41_gate_all_passed"`
	Phase41GateRecommended      bool    `json:"phase41_gate_recommended_for_adoption"`
	Phase41GateAdopted          bool    `json:"phase41_gate_adopted"`
	Phase41MaxNewTokens         int     `json:"phase41_max_new_tokens"`
	Phase41GeneratedTokens      int     `json:"phase41_generated_tokens"`
	Phase41CanonicalTokenSHA256 string  `json:"phase41_canonical_token_sha256"`
	Phase42ReportSHA256         string  `json:"phase42_multifixture_report_sha256"`
	Phase42ReportBytes          int64   `json:"phase42_multifixture_report_bytes"`
	Phase42Schema               string  `json:"phase42_multifixture_schema"`
	Phase42GateVersion          string  `json:"phase42_gate_version"`
	Phase42GatePassedCount      int     `json:"phase42_gate_passed_count"`
	Phase42GateTotalCount       int     `json:"phase42_gate_total_count"`
	Phase42GateAllPassed        bool    `json:"phase42_gate_all_passed"`
	Phase42GateRecommended      bool    `json:"phase42_gate_recommended_for_adoption"`
	Phase42GateAdopted          bool    `json:"phase42_gate_adopted"`
	Phase42FixtureCount         int     `json:"phase42_fixture_count"`
	Phase42MaxNewTokens         int     `json:"phase42_max_new_tokens"`
	Phase42RepeatPerProvider    int     `json:"phase42_repeat_per_provider"`
	Phase42LongDecodeFixtures   int     `json:"phase42_long_decode_fixtures"`
}

type fixtureSummary struct {
	Name                         string `json:"name"`
	TokenSHA256BaselineCPU       string `json:"token_sha256_baseline_cpu"`
	TokenSHA256BaselineCUDA      string `json:"token_sha256_baseline_cuda"`
	TokenSHA256CandidateCPU      string `json:"token_sha256_candidate_cpu"`
	TokenSHA256CandidateCUDA     string `json:"token_sha256_candidate_cuda"`
	CPUBaselineCandidateExact    bool   `json:"cpu_baseline_candidate_exact"`
	CUDABaselineCandidateExact   bool   `json:"cuda_baseline_candidate_exact"`
	CandidateCPUCUDAMatch        bool   `json:"candidate_cpu_cuda_tokens_match"`
	BaselineCPUCUDAMatch         bool   `json:"baseline_cpu_cuda_tokens_match"`
	CPUMatchedPrefixTokens       int    `json:"cpu_matched_prefix_tokens"`
	CPUFirstMismatchIndex        int    `json:"cpu_first_mismatch_index"`
	CUDAMatchedPrefixTokens      int    `json:"cuda_matched_prefix_tokens"`
	CUDAFirstMismatchIndex       int    `json:"cuda_first_mismatch_index"`
	BaselineCPUGeneratedTokens   int    `json:"baseline_cpu_generated_tokens"`
	BaselineCUDAGeneratedTokens  int    `json:"baseline_cuda_generated_tokens"`
	CandidateCPUGeneratedTokens  int    `json:"candidate_cpu_generated_tokens"`
	CandidateCUDAGeneratedTokens int    `json:"candidate_cuda_generated_tokens"`
	BaselineCPUFinishReason      string `json:"baseline_cpu_finish_reason"`
	BaselineCUDAFinishReason     string `json:"baseline_cuda_finish_reason"`
	CandidateCPUFinishReason     string `json:"candidate_cpu_finish_reason"`
	CandidateCUDAFinishReason    string `json:"candidate_cuda_finish_reason"`
}

type multiFixtureSummary struct {
	FixtureCount                          int              `json:"fixture_count"`
	PrefillChunkTokens                    int              `json:"prefill_chunk_tokens"`
	ChunkedPrefillFixtures                int              `json:"chunked_prefill_fixtures"`
	AllObservedPrefillChunksMatchExpected bool             `json:"all_observed_prefill_chunks_match_expected"`
	AllCPUBaselineCandidateExact          bool             `json:"all_cpu_baseline_candidate_exact"`
	AllCUDABaselineCandidateExact         bool             `json:"all_cuda_baseline_candidate_exact"`
	AllCandidateCrossProviderMatch        bool             `json:"all_candidate_cross_provider_match"`
	AllBaselineCrossProviderMatch         bool             `json:"all_baseline_cross_provider_match"`
	CanonicalFrozenPrefixPreserved        bool             `json:"canonical_frozen_prefix_preserved"`
	AllFixturesValidTermination           bool             `json:"all_fixtures_valid_termination"`
	LongDecodeFixtures                    int              `json:"long_decode_fixtures"`
	TimingBenchmarkObservationOnly        bool             `json:"timing_benchmark_observation_only"`
	Fixtures                              []fixtureSummary `json:"fixtures"`
}

type repeatStability struct {
	Fixture                       string `json:"fixture"`
	AdditionalRepeat              int    `json:"additional_repeat_per_provider"`
	BaselineCPUTokensIdentical    bool   `json:"baseline_cpu_tokens_identical"`
	BaselineCUDATokensIdentical   bool   `json:"baseline_cuda_tokens_identical"`
	CandidateCPUTokensIdentical   bool   `json:"candidate_cpu_tokens_identical"`
	CandidateCUDATokensIdentical  bool   `json:"candidate_cuda_tokens_identical"`
	AllRepeatedRunsTokenIdentical bool   `json:"all_repeated_runs_token_identical"`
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
	Fixtures                []fixtureInfo               `json:"fixtures"`
	MaxNewTokens            int                         `json:"max_new_tokens"`
	PrefillChunkTokens      int                         `json:"prefill_chunk_tokens"`
	RepeatPerProvider       int                         `json:"repeat_per_provider"`
	Baseline                map[string]*providerOutcome `json:"baseline"`
	Candidate               map[string]*providerOutcome `json:"candidate"`
	MultiFixture            multiFixtureSummary         `json:"multi_fixture"`
	RepeatStability         repeatStability             `json:"repeat_stability"`
	Gate                    gateResult                  `json:"gate"`
	Adopted                 bool                        `json:"adopted"`
	AdoptionStatus          string                      `json:"adoption_status"`
	Limitations             []string                    `json:"limitations"`
}

type runSpec struct {
	Label               string
	Role                string
	Provider            string
	ModelDir            string
	ORTLib              string
	Variant             string
	Policy              vlm.ExecutionPolicy
	ExpectedManifestSHA string
	AllowFailure        bool
	MaxNew              int
	Fixtures            []fixtureRuntime
	Repeat              int
}

type fixtureRuntime struct {
	Info fixtureInfo
	Img  image.Image
}

type m40LogitsReport struct {
	Schema               string `json:"schema"`
	CandidateVariant     string `json:"candidate_variant"`
	CandidateManifestSHA string `json:"candidate_manifest_sha256"`
	QuantizationMode     string `json:"quantization_mode"`
	Summary              struct {
		TotalForwardPasses int     `json:"total_forward_passes"`
		Top1MatchCount     int     `json:"top1_match_count"`
		Top1Agreement      float64 `json:"top1_agreement"`
		LogitsMinCosine    float64 `json:"logits_min_cosine"`
		HiddenMaxAbs       float64 `json:"hidden_max_abs"`
	} `json:"summary"`
}

type m40ProviderOutcome struct {
	Provider  string `json:"provider"`
	Status    string `json:"status"`
	Execution *struct {
		Provider        string `json:"provider"`
		StrictEP        bool   `json:"strict_ep"`
		CUDAInitialized bool   `json:"cuda_initialized"`
		Variant         string `json:"variant"`
	} `json:"execution"`
	Comparisons []struct {
		Name       string `json:"name"`
		ExactMatch bool   `json:"exact_match"`
	} `json:"comparisons"`
}

type m40RuntimeReport struct {
	Schema               string `json:"schema"`
	CandidateVariant     string `json:"candidate_variant"`
	CandidateManifestSHA string `json:"candidate_manifest_sha256"`
	Quantization         struct {
		Mode      string   `json:"mode"`
		Algorithm string   `json:"algorithm"`
		Excluded  []string `json:"nodes_excluded"`
	} `json:"quantization"`
	Baseline  map[string]*m40ProviderOutcome `json:"baseline"`
	Candidate map[string]*m40ProviderOutcome `json:"candidate"`
	Adopted   bool                           `json:"adopted"`
}

type m41Report struct {
	Schema               string `json:"schema"`
	CandidateVariant     string `json:"candidate_variant"`
	CandidateManifestSHA string `json:"candidate_manifest_sha256"`
	MaxNewTokens         int    `json:"max_new_tokens"`
	Gate                 struct {
		GateVersion             string `json:"gate_version"`
		Draft                   bool   `json:"draft"`
		Signed                  bool   `json:"signed"`
		Adopted                 bool   `json:"adopted"`
		AdoptionStatus          string `json:"adoption_status"`
		PassedCount             int    `json:"passed_count"`
		TotalCount              int    `json:"total_count"`
		AllPassed               bool   `json:"all_passed"`
		RecommendedForAdoption  bool   `json:"recommended_for_adoption"`
		RecommendationIsBinding bool   `json:"recommendation_is_binding"`
	} `json:"gate"`
	Baseline  map[string]*m41ProviderOutcome `json:"baseline"`
	Candidate map[string]*m41ProviderOutcome `json:"candidate"`
	Adopted   bool                           `json:"adopted"`
}

type m41ProviderOutcome struct {
	Provider string `json:"provider"`
	Status   string `json:"status"`
	Case     *struct {
		Tokens          []int  `json:"tokens"`
		GeneratedTokens int    `json:"generated_tokens"`
		FinishReason    string `json:"finish_reason"`
	} `json:"case"`
}

type m42Report struct {
	Schema               string `json:"schema"`
	CandidateVariant     string `json:"candidate_variant"`
	CandidateManifestSHA string `json:"candidate_manifest_sha256"`
	MaxNewTokens         int    `json:"max_new_tokens"`
	RepeatPerProvider    int    `json:"repeat_per_provider"`
	Adopted              bool   `json:"adopted"`
	Gate                 struct {
		GateVersion             string `json:"gate_version"`
		Draft                   bool   `json:"draft"`
		Signed                  bool   `json:"signed"`
		Adopted                 bool   `json:"adopted"`
		AdoptionStatus          string `json:"adoption_status"`
		PassedCount             int    `json:"passed_count"`
		TotalCount              int    `json:"total_count"`
		AllPassed               bool   `json:"all_passed"`
		RecommendedForAdoption  bool   `json:"recommended_for_adoption"`
		RecommendationIsBinding bool   `json:"recommendation_is_binding"`
	} `json:"gate"`
	MultiFixture struct {
		FixtureCount       int `json:"fixture_count"`
		LongDecodeFixtures int `json:"long_decode_fixtures"`
	} `json:"multi_fixture"`
}

func main() {
	baselineDir := flag.String("baseline-dir", envOr("RAVEN_VLM_MODEL_DIR", defaultModelDir), "published FP16 Qwen3-VL-4B artifact directory")
	candidateDir := flag.String("candidate-dir", "", "temporary Phase 40 int8-qdq evaluation model directory")
	variant := flag.String("variant", "int8-qdq", "candidate quantization variant (must be int8-qdq)")
	ortLib := flag.String("ort-lib", envOr("RAVEN_ORT_LIB_PATH", ""), "ONNX Runtime DLL/so (must expose CUDAExecutionProvider)")
	outPath := flag.String("out", defaultReportPath, "output report JSON path")
	maxNew := flag.Int("max-new", defaultMaxNew, "global long-decode token cap (must be 256 for the frozen report)")
	repeat := flag.Int("repeat", defaultRepeat, "additional canonical runs per provider (must be 1 for the frozen report)")
	logitsPath := flag.String("logits-report", defaultLogitsReportPath, "frozen Phase 40 logits report path")
	runtimePath := flag.String("runtime-report", defaultRuntimeReportPath, "frozen Phase 40 runtime report path")
	phase41Path := flag.String("phase41-report", defaultPhase41ReportPath, "frozen Phase 41 long-decode report path")
	phase42Path := flag.String("phase42-report", defaultPhase42ReportPath, "frozen Phase 42 multi-fixture report path")
	flag.Parse()
	if *candidateDir == "" {
		fatal("-candidate-dir is required")
	}
	if *variant != "int8-qdq" {
		fatal("-variant must be int8-qdq")
	}
	if *maxNew != 256 {
		fatal("-max-new must be 256 for the frozen Phase 44 long-decode/chunked-prefill report")
	}
	if *repeat != 1 {
		fatal("-repeat must be 1 for the frozen Phase 44 long-decode/chunked-prefill report")
	}
	if strings.TrimSpace(*ortLib) == "" {
		fatal("ORT library path is empty (set -ort-lib or RAVEN_ORT_LIB_PATH)")
	}

	baseAbs, err := filepath.Abs(*baselineDir)
	if err != nil {
		fatal("resolve baseline dir: %v", err)
	}
	candAbs, err := filepath.Abs(*candidateDir)
	if err != nil {
		fatal("resolve candidate dir: %v", err)
	}
	baseManifestRaw, err := os.ReadFile(filepath.Join(baseAbs, "manifest.json"))
	if err != nil {
		fatal("read baseline manifest: %v", err)
	}
	baseManifestSHA := sha256Hex(baseManifestRaw)
	if baseManifestSHA != sourceManifestSHA256 || int64(len(baseManifestRaw)) != sourceManifestBytes {
		fatal("baseline manifest sha/bytes=%s/%d want Phase 35 manifest %s/%d", baseManifestSHA, len(baseManifestRaw), sourceManifestSHA256, sourceManifestBytes)
	}
	candManifestRaw, err := os.ReadFile(filepath.Join(candAbs, "manifest.json"))
	if err != nil {
		fatal("read candidate manifest: %v", err)
	}
	candManifestSHA := sha256Hex(candManifestRaw)
	if candManifestSHA != candidateManifestSHA256 || int64(len(candManifestRaw)) != candidateManifestBytes {
		fatal("candidate manifest sha/bytes=%s/%d want %s/%d", candManifestSHA, len(candManifestRaw), candidateManifestSHA256, candidateManifestBytes)
	}
	evalRaw, err := os.ReadFile(filepath.Join(candAbs, "eval_model_record.json"))
	if err != nil {
		fatal("read eval_model_record.json: %v", err)
	}
	var evalRec evalModelRecord
	if err := json.Unmarshal(evalRaw, &evalRec); err != nil {
		fatal("parse eval_model_record.json: %v", err)
	}
	if err := verifyEvalRecord(evalRec, baseManifestSHA, candManifestSHA, int64(len(candManifestRaw)), *variant); err != nil {
		fatal("%v", err)
	}
	qrec := evalRec.QuantizationRecord
	candidateGraph := filepath.ToSlash(filepath.Join(*variant, "decoder.onnx"))
	candidateData := filepath.ToSlash(filepath.Join(*variant, "decoder.onnx.data"))
	if err := verifyEvalFile(evalRec, candidateGraph, candidateDecoderSHA256, candidateDecoderBytes); err != nil {
		fatal("candidate decoder graph provenance: %v", err)
	}
	if err := verifyEvalFile(evalRec, candidateData, candidateDecoderDataSHA, candidateDecoderDataLen); err != nil {
		fatal("candidate decoder data provenance: %v", err)
	}

	prior, err := loadPriorEvidence(*logitsPath, *runtimePath, *phase41Path, *phase42Path)
	if err != nil {
		fatal("prior frozen evidence: %v", err)
	}

	fixtures, err := buildFixtures()
	if err != nil {
		fatal("build fixtures: %v", err)
	}
	frozen := []int{1986, 2168, 7952}

	baseCPU, err := runSide(runSpec{
		Label: "baseline_cpu", Role: "baseline", Provider: "cpu", ModelDir: baseAbs, ORTLib: *ortLib,
		Variant: "fp16", Policy: vlm.ExecutionCPUOnly, ExpectedManifestSHA: baseManifestSHA,
		MaxNew: *maxNew, Fixtures: fixtures, Repeat: *repeat,
	})
	if err != nil {
		fatal("baseline CPU run: %v", err)
	}
	debug.FreeOSMemory()
	baseCUDA, err := runSide(runSpec{
		Label: "baseline_cuda", Role: "baseline", Provider: "cuda", ModelDir: baseAbs, ORTLib: *ortLib,
		Variant: "fp16", Policy: vlm.ExecutionRequireGPU, ExpectedManifestSHA: baseManifestSHA,
		MaxNew: *maxNew, Fixtures: fixtures, Repeat: *repeat,
	})
	if err != nil {
		fatal("baseline CUDA run: %v", err)
	}
	debug.FreeOSMemory()
	candCPU, err := runSide(runSpec{
		Label: "candidate_cpu", Role: "candidate", Provider: "cpu", ModelDir: candAbs, ORTLib: *ortLib,
		Variant: *variant, Policy: vlm.ExecutionCPUOnly, ExpectedManifestSHA: candManifestSHA,
		AllowFailure: true, MaxNew: *maxNew, Fixtures: fixtures, Repeat: *repeat,
	})
	if err != nil {
		fatal("candidate CPU harness error: %v", err)
	}
	debug.FreeOSMemory()
	candCUDA, err := runSide(runSpec{
		Label: "candidate_cuda", Role: "candidate", Provider: "cuda", ModelDir: candAbs, ORTLib: *ortLib,
		Variant: *variant, Policy: vlm.ExecutionRequireGPU, ExpectedManifestSHA: candManifestSHA,
		AllowFailure: true, MaxNew: *maxNew, Fixtures: fixtures, Repeat: *repeat,
	})
	if err != nil {
		fatal("candidate CUDA harness error: %v", err)
	}

	if baseCPU.Status != "passed" || baseCUDA.Status != "passed" ||
		len(baseCPU.Cases) != len(fixtures) || len(baseCUDA.Cases) != len(fixtures) {
		fatal("baseline CPU/CUDA did not pass all fixtures")
	}
	if !hasPrefix(baseCPU.Cases[0].Tokens, frozen) || !hasPrefix(baseCUDA.Cases[0].Tokens, frozen) {
		fatal("baseline canonical frozen prefix mismatch")
	}

	populateComparisons(baseCPU, candCPU)
	populateComparisons(baseCUDA, candCUDA)
	summary := buildMultiFixtureSummary(fixtures, baseCPU, baseCUDA, candCPU, candCUDA, frozen)
	repeatInfo := buildRepeatStability(baseCPU, baseCUDA, candCPU, candCUDA)
	gate := buildGate(prior, summary, repeatInfo)
	qinfo := quantInfo{
		Mode: qrec.Mode, Algorithm: qrec.Algorithm, Bits: qrec.Bits, Symmetric: qrec.Symmetric,
		NodesExcluded: append([]string(nil), qrec.NodesExcluded...),
		SourceDecoder: fileHash{SHA256: qrec.SourceDecoder.SHA256, Bytes: qrec.SourceDecoder.Bytes, DataSHA256: qrec.SourceDecoder.DataSHA256, DataBytes: qrec.SourceDecoder.DataBytes},
		Candidate:     fileHash{SHA256: qrec.OutputModel.SHA256, Bytes: qrec.OutputModel.Bytes, DataSHA256: qrec.OutputModel.DataSHA256, DataBytes: qrec.OutputModel.DataBytes},
	}
	fixtureInfos := make([]fixtureInfo, len(fixtures))
	for i, f := range fixtures {
		fixtureInfos[i] = f.Info
	}
	rep := report{
		Schema: reportSchema, ReportType: reportType,
		GeneratedAt: time.Now().UTC().Format(time.RFC3339), Method: method,
		SourceManifestSHA256: baseManifestSHA, SourceManifestBytes: int64(len(baseManifestRaw)),
		ModelFamily: modelFamily, ModelRevision: modelRevision, WeightsSHA256: weightsSHA256,
		GraphContractVersion: graphContract, ThresholdVersion: thresholdVersion,
		CandidateVariant: *variant, CandidateManifestSHA256: candManifestSHA,
		CandidateManifestBytes:  int64(len(candManifestRaw)),
		CandidateEvaluationOnly: true, CandidatePublished: false,
		Quantization: qinfo, PriorEvidence: prior, Fixtures: fixtureInfos,
		MaxNewTokens: *maxNew, PrefillChunkTokens: defaultPrefillChunkTokens, RepeatPerProvider: *repeat,
		Baseline:     map[string]*providerOutcome{"cpu": baseCPU, "cuda": baseCUDA},
		Candidate:    map[string]*providerOutcome{"cpu": candCPU, "cuda": candCUDA},
		MultiFixture: summary, RepeatStability: repeatInfo, Gate: gate,
		Adopted: false, AdoptionStatus: adoptionStatus,
		Limitations: []string{
			"The candidate decoder is a temporary Phase 40 static QDQ weight-only INT8 evaluation artifact generated outside the repository; it was not published into the 4B model artifact or manifest, and adopted=false.",
			"Parity evidence covers five deterministic 96x64 fixtures (one embedded canonical fixture, noise/stripes/blocks procedural fixtures, and a canonical-image long-prompt fixture) with PrefillChunkTokens=256 and greedy decoding on CPU and strict CUDA EP: four fixtures run with max_new_tokens=256 and the 297-token long-prompt fixture uses max_new_tokens=16 to exercise a 2-chunk prefill; canonical and detailed-stripes reach full 256 tokens while noise and blocks terminate naturally at EOS early on all four paths; one additional canonical run per provider is included; the draft gate is not assumed to pass and its parity criteria, observed pass/fail results, and recommendation reflect any candidate/baseline or candidate CPU/CUDA divergence observed over this longer horizon; this is a long-horizon/chunked-prefill parity probe, not a task-quality, multi-image, or full-model accuracy benchmark.",
			"Timing values are single-host observations on one Windows x64 RTX 4070 Ti host in a cold session, with one additional warm-session canonical run after the five fixture cases; they are not a performance acceptance benchmark, tail-latency measurement, or throughput/peak-VRAM claim.",
			"The draft gate v3 (m44-qdq-int8-gate-v3-draft) is a proposal only: it is unsigned by the owner, does not modify published thresholds or manifest, and leaves adopted=false pending owner sign-off plus task-quality/real-dataset evaluation.",
			"Python ORT in the project environment has CPU-only execution providers; CUDA validation is performed exclusively by this Go runtime run with the external GPU ORT DLL and strict CUDA EP placement.",
			"Candidate CPU/CUDA failures are recorded as load_failed/run_failed outcomes rather than silently falling back; strict EP fallback remains disabled and no CUDA Graph capture, concurrency, multi-image/multi-turn, or cross-platform claim is made.",
		},
	}
	raw, err := json.MarshalIndent(rep, "", "  ")
	if err != nil {
		fatal("marshal report: %v", err)
	}
	raw = append(raw, '\n')
	if err := os.MkdirAll(filepath.Dir(*outPath), 0o755); err != nil {
		fatal("create report dir: %v", err)
	}
	if err := os.WriteFile(*outPath, raw, 0o644); err != nil {
		fatal("write report: %v", err)
	}
	fmt.Printf("OK schema=%s report_sha256=%s bytes=%d gate_all_passed=%v recommended=%v adopted=%v\n",
		reportSchema, sha256Hex(raw), len(raw), gate.AllPassed, gate.RecommendedForAdoption, gate.Adopted)
	for _, pair := range []struct {
		label string
		out   *providerOutcome
	}{
		{"baseline.cpu", baseCPU}, {"baseline.cuda", baseCUDA},
		{"candidate.cpu", candCPU}, {"candidate.cuda", candCUDA},
	} {
		fmt.Printf("%s status=%s", pair.label, pair.out.Status)
		if pair.out.Execution != nil {
			fmt.Printf(" provider=%s strict=%v init_s=%.6f", pair.out.Execution.Provider, pair.out.Execution.StrictEP, pair.out.Execution.SessionInitSeconds)
		}
		for _, c := range pair.out.Cases {
			fmt.Printf(" [%s n=%d finish=%s decode_ms=%.6f]", c.Name, c.GeneratedTokens, c.FinishReason, c.DecodeDurationMS)
		}
		if pair.out.Benchmark != nil {
			fmt.Printf(" [repeat=%d identical=%v median_wall=%.6f]", pair.out.Benchmark.Repeat, pair.out.Benchmark.TokensIdenticalToCanonicalCase, pair.out.Benchmark.MedianWallSeconds)
		}
		if pair.out.Error != "" {
			fmt.Printf(" error=%s", pair.out.Error)
		}
		fmt.Println()
	}
}

func verifyEvalRecord(rec evalModelRecord, baseSHA, candSHA string, candBytes int64, variant string) error {
	if rec.Schema != "m40-qwen3vl-4b-qdq-eval-model-record-v1" || rec.Published {
		return fmt.Errorf("unexpected eval_model_record schema/published: %q/%v", rec.Schema, rec.Published)
	}
	if rec.SourceManifestSHA256 != baseSHA {
		return fmt.Errorf("eval record source_manifest_sha256=%s want %s", rec.SourceManifestSHA256, baseSHA)
	}
	if rec.CandidateVariant != variant {
		return fmt.Errorf("eval record candidate_variant=%q want %q", rec.CandidateVariant, variant)
	}
	if rec.CandidateManifestSHA256 != candSHA || rec.CandidateManifestBytes != candBytes {
		return fmt.Errorf("candidate manifest sha/bytes mismatch: actual=%s/%d record=%s/%d", candSHA, candBytes, rec.CandidateManifestSHA256, rec.CandidateManifestBytes)
	}
	qrec := rec.QuantizationRecord
	if qrec.SourceDecoder.SHA256 != sourceDecoderSHA256 || qrec.SourceDecoder.Bytes != sourceDecoderBytes ||
		qrec.SourceDecoder.DataSHA256 != sourceDecoderDataSHA256 || qrec.SourceDecoder.DataBytes != sourceDecoderDataBytes {
		return fmt.Errorf("quantization record source decoder hashes do not match published FP16 decoder")
	}
	if qrec.OutputModel.SHA256 != candidateDecoderSHA256 || qrec.OutputModel.Bytes != candidateDecoderBytes ||
		qrec.OutputModel.DataSHA256 != candidateDecoderDataSHA || qrec.OutputModel.DataBytes != candidateDecoderDataLen {
		return fmt.Errorf("quantization record output decoder hashes do not match frozen Phase 40 candidate")
	}
	if qrec.Mode != "int8-qdq-weight-only" || qrec.Algorithm != quantizationAlgorithm ||
		qrec.Bits != 8 || !qrec.Symmetric || len(qrec.NodesExcluded) != 1 || qrec.NodesExcluded[0] != "MatMul_03783" {
		return fmt.Errorf("unexpected quantization record mode/algorithm/bits/symmetric/excluded")
	}
	return nil
}

func verifyEvalFile(rec evalModelRecord, rel, wantSHA string, wantBytes int64) error {
	entry, ok := rec.Files[rel]
	if !ok {
		return fmt.Errorf("eval record missing file %q", rel)
	}
	if entry.SHA256 != wantSHA || entry.Bytes != wantBytes {
		return fmt.Errorf("eval file %q entry sha/bytes=%s/%d want %s/%d", rel, entry.SHA256, entry.Bytes, wantSHA, wantBytes)
	}
	return nil
}

func loadPriorEvidence(logitsPath, runtimePath, phase41Path, phase42Path string) (priorEvidence, error) {
	lraw, err := os.ReadFile(logitsPath)
	if err != nil {
		return priorEvidence{}, fmt.Errorf("read logits report: %w", err)
	}
	if sha256Hex(lraw) != logitsReportSHA256 || int64(len(lraw)) != logitsReportBytes {
		return priorEvidence{}, fmt.Errorf("logits report sha/bytes=%s/%d want %s/%d", sha256Hex(lraw), len(lraw), logitsReportSHA256, logitsReportBytes)
	}
	var lr m40LogitsReport
	if err := json.Unmarshal(lraw, &lr); err != nil {
		return priorEvidence{}, fmt.Errorf("parse logits report: %w", err)
	}
	if lr.Schema != "m40-qwen3vl-4b-qdq-logits-report-v1" || lr.CandidateVariant != "int8-qdq" ||
		lr.CandidateManifestSHA != candidateManifestSHA256 || lr.QuantizationMode != "int8-qdq-weight-only" ||
		lr.Summary.TotalForwardPasses != 12 || lr.Summary.Top1MatchCount != 12 {
		return priorEvidence{}, fmt.Errorf("logits report identity/summary mismatch: %+v", lr)
	}
	rraw, err := os.ReadFile(runtimePath)
	if err != nil {
		return priorEvidence{}, fmt.Errorf("read runtime report: %w", err)
	}
	if sha256Hex(rraw) != runtimeReportSHA256 || int64(len(rraw)) != runtimeReportBytes {
		return priorEvidence{}, fmt.Errorf("runtime report sha/bytes=%s/%d want %s/%d", sha256Hex(rraw), len(rraw), runtimeReportSHA256, runtimeReportBytes)
	}
	var rr m40RuntimeReport
	if err := json.Unmarshal(rraw, &rr); err != nil {
		return priorEvidence{}, fmt.Errorf("parse runtime report: %w", err)
	}
	if rr.Schema != "m40-qwen3vl-4b-qdq-runtime-report-v1" || rr.CandidateVariant != "int8-qdq" ||
		rr.CandidateManifestSHA != candidateManifestSHA256 || rr.Quantization.Mode != "int8-qdq-weight-only" ||
		rr.Quantization.Algorithm != quantizationAlgorithm || rr.Adopted {
		return priorEvidence{}, fmt.Errorf("runtime report identity/quantization mismatch")
	}
	if len(rr.Quantization.Excluded) != 1 || rr.Quantization.Excluded[0] != "MatMul_03783" {
		return priorEvidence{}, fmt.Errorf("runtime report excluded nodes=%v want [MatMul_03783]", rr.Quantization.Excluded)
	}
	bCPU, bCUDA := rr.Baseline["cpu"], rr.Baseline["cuda"]
	cCPU, cCUDA := rr.Candidate["cpu"], rr.Candidate["cuda"]
	if bCPU == nil || bCUDA == nil || cCPU == nil || cCUDA == nil || len(cCPU.Comparisons) != 5 || len(cCUDA.Comparisons) != 5 {
		return priorEvidence{}, fmt.Errorf("runtime report provider/comparison shape invalid")
	}
	exactCount := func(o *m40ProviderOutcome) int {
		n := 0
		for _, c := range o.Comparisons {
			if c.ExactMatch {
				n++
			}
		}
		return n
	}
	strictCUDA := cCUDA.Execution != nil && cCUDA.Execution.Provider == "cuda" && cCUDA.Execution.StrictEP && cCUDA.Execution.CUDAInitialized && cCUDA.Execution.Variant == "int8-qdq" &&
		cCPU.Execution != nil && cCPU.Execution.Provider == "cpu" && !cCPU.Execution.StrictEP && !cCPU.Execution.CUDAInitialized && cCPU.Execution.Variant == "int8-qdq"
	prior := priorEvidence{
		LogitsReportSHA256: logitsReportSHA256, LogitsReportBytes: int64(len(lraw)),
		LogitsSchema: lr.Schema, LogitsTotalForwardPasses: lr.Summary.TotalForwardPasses,
		LogitsTop1MatchCount: lr.Summary.Top1MatchCount, LogitsTop1Agreement: lr.Summary.Top1Agreement,
		LogitsMinCosine: lr.Summary.LogitsMinCosine, HiddenMaxAbs: lr.Summary.HiddenMaxAbs,
		RuntimeReportSHA256: runtimeReportSHA256, RuntimeReportBytes: int64(len(rraw)),
		RuntimeSchema: rr.Schema, RuntimeBaselineCPUStatus: bCPU.Status,
		RuntimeBaselineCUDAStatus: bCUDA.Status, RuntimeCandidateCPUStatus: cCPU.Status,
		RuntimeCandidateCUDAStatus: cCUDA.Status, RuntimeCandidateCPUExact: exactCount(cCPU),
		RuntimeCandidateCUDAExact: exactCount(cCUDA), RuntimeCandidateFixtureCnt: len(cCPU.Comparisons),
		RuntimeCandidateStrictCUDA: strictCUDA,
	}

	praw, err := os.ReadFile(phase41Path)
	if err != nil {
		return priorEvidence{}, fmt.Errorf("read phase41 report: %w", err)
	}
	if sha256Hex(praw) != phase41ReportSHA256 || int64(len(praw)) != phase41ReportBytes {
		return priorEvidence{}, fmt.Errorf("phase41 report sha/bytes=%s/%d want %s/%d", sha256Hex(praw), len(praw), phase41ReportSHA256, phase41ReportBytes)
	}
	var p41 m41Report
	if err := json.Unmarshal(praw, &p41); err != nil {
		return priorEvidence{}, fmt.Errorf("parse phase41 report: %w", err)
	}
	if p41.Schema != "m41-qwen3vl-4b-qdq-longdecode-report-v1" || p41.CandidateVariant != "int8-qdq" ||
		p41.CandidateManifestSHA != candidateManifestSHA256 || p41.MaxNewTokens != 64 || p41.Adopted ||
		p41.Gate.GateVersion != priorGateVersion || !p41.Gate.Draft || p41.Gate.Signed || p41.Gate.Adopted ||
		p41.Gate.PassedCount != 11 || p41.Gate.TotalCount != 11 || !p41.Gate.AllPassed || !p41.Gate.RecommendedForAdoption ||
		p41.Gate.RecommendationIsBinding || p41.Gate.AdoptionStatus != adoptionStatus {
		return priorEvidence{}, fmt.Errorf("phase41 report identity/gate mismatch")
	}
	var canonicalTokens []int
	for _, role := range []string{"baseline", "candidate"} {
		m := p41.Baseline
		if role == "candidate" {
			m = p41.Candidate
		}
		for _, provider := range []string{"cpu", "cuda"} {
			o := m[provider]
			if o == nil || o.Provider != provider || o.Status != "passed" || o.Case == nil || len(o.Case.Tokens) != 64 || o.Case.GeneratedTokens != 64 || o.Case.FinishReason != "max_new_tokens" {
				return priorEvidence{}, fmt.Errorf("phase41 %s/%s outcome invalid", role, provider)
			}
			if canonicalTokens == nil {
				canonicalTokens = append([]int(nil), o.Case.Tokens...)
			} else if !equalInts(canonicalTokens, o.Case.Tokens) {
				return priorEvidence{}, fmt.Errorf("phase41 %s/%s tokens differ from canonical sequence", role, provider)
			}
		}
	}
	if tokenSequenceSHA(canonicalTokens) != phase41TokenSHA256 {
		return priorEvidence{}, fmt.Errorf("phase41 canonical token sequence sha=%s want %s", tokenSequenceSHA(canonicalTokens), phase41TokenSHA256)
	}
	prior.Phase41ReportSHA256 = phase41ReportSHA256
	prior.Phase41ReportBytes = int64(len(praw))
	prior.Phase41Schema = p41.Schema
	prior.Phase41GateVersion = p41.Gate.GateVersion
	prior.Phase41GatePassedCount = p41.Gate.PassedCount
	prior.Phase41GateTotalCount = p41.Gate.TotalCount
	prior.Phase41GateAllPassed = p41.Gate.AllPassed
	prior.Phase41GateRecommended = p41.Gate.RecommendedForAdoption
	prior.Phase41GateAdopted = p41.Gate.Adopted
	prior.Phase41MaxNewTokens = p41.MaxNewTokens
	prior.Phase41GeneratedTokens = len(canonicalTokens)
	prior.Phase41CanonicalTokenSHA256 = phase41TokenSHA256

	p42raw, err := os.ReadFile(phase42Path)
	if err != nil {
		return priorEvidence{}, fmt.Errorf("read phase42 report: %w", err)
	}
	if sha256Hex(p42raw) != phase42ReportSHA256 || int64(len(p42raw)) != phase42ReportBytes {
		return priorEvidence{}, fmt.Errorf("phase42 report sha/bytes=%s/%d want %s/%d", sha256Hex(p42raw), len(p42raw), phase42ReportSHA256, phase42ReportBytes)
	}
	var p42 m42Report
	if err := json.Unmarshal(p42raw, &p42); err != nil {
		return priorEvidence{}, fmt.Errorf("parse phase42 report: %w", err)
	}
	if p42.Schema != "m42-qwen3vl-4b-qdq-multifixture-stability-report-v1" || p42.CandidateVariant != "int8-qdq" ||
		p42.CandidateManifestSHA != candidateManifestSHA256 || p42.MaxNewTokens != 64 || p42.RepeatPerProvider != 2 || p42.Adopted ||
		p42.Gate.GateVersion != "m42-qdq-int8-gate-v2-draft" || !p42.Gate.Draft || p42.Gate.Signed || p42.Gate.Adopted ||
		p42.Gate.PassedCount != 16 || p42.Gate.TotalCount != 16 || !p42.Gate.AllPassed || !p42.Gate.RecommendedForAdoption ||
		p42.Gate.RecommendationIsBinding || p42.Gate.AdoptionStatus != adoptionStatus ||
		p42.MultiFixture.FixtureCount != 4 || p42.MultiFixture.LongDecodeFixtures != 2 {
		return priorEvidence{}, fmt.Errorf("phase42 report identity/gate/fixture mismatch")
	}
	prior.Phase42ReportSHA256 = phase42ReportSHA256
	prior.Phase42ReportBytes = int64(len(p42raw))
	prior.Phase42Schema = p42.Schema
	prior.Phase42GateVersion = p42.Gate.GateVersion
	prior.Phase42GatePassedCount = p42.Gate.PassedCount
	prior.Phase42GateTotalCount = p42.Gate.TotalCount
	prior.Phase42GateAllPassed = p42.Gate.AllPassed
	prior.Phase42GateRecommended = p42.Gate.RecommendedForAdoption
	prior.Phase42GateAdopted = p42.Gate.Adopted
	prior.Phase42FixtureCount = p42.MultiFixture.FixtureCount
	prior.Phase42MaxNewTokens = p42.MaxNewTokens
	prior.Phase42RepeatPerProvider = p42.RepeatPerProvider
	prior.Phase42LongDecodeFixtures = p42.MultiFixture.LongDecodeFixtures
	return prior, nil
}

func runSide(spec runSpec) (*providerOutcome, error) {
	out := &providerOutcome{Provider: spec.Provider, Policy: policyString(spec.Policy)}
	cfg := qwen3vl.DefaultConfig()
	cfg.SystemPrompt = ""
	cfg.ModelDir = spec.ModelDir
	cfg.OnnxRuntimeLibPath = spec.ORTLib
	cfg.Policy = spec.Policy
	cfg.SkipFileHashVerify = false
	cfg.Variant = spec.Variant
	cfg.PrefillChunkTokens = defaultPrefillChunkTokens
	loadStart := time.Now()
	eng, err := qwen3vl.New(cfg)
	if err != nil {
		if spec.AllowFailure {
			out.Status = "load_failed"
			out.Error = sanitizeError(err, spec.ModelDir)
			return out, nil
		}
		return nil, err
	}
	defer func() { _ = eng.Destroy() }()
	loadSeconds := time.Since(loadStart).Seconds()
	info := eng.ExecutionInfo()
	ex := &executionInfo{
		Policy: policyString(info.Policy), Provider: info.Provider,
		ORTReportedVersion: info.ORTReportedVersion, CUDAInitialized: info.CUDAInitialized,
		StrictEP: info.StrictEP, VisionProvider: info.VisionProvider, EmbedProvider: info.EmbedProvider,
		DecoderProvider: info.DecoderProvider, Variant: info.Variant,
		ActivationDType: info.ActivationDType, GraphContractVersion: info.GraphContractVersion,
		ModelArtifactID: info.ModelArtifactID, SessionInitSeconds: round6(loadSeconds),
		HashVerifyEnabled: true,
	}
	out.Execution = ex
	if err := checkExecution(ex, spec); err != nil {
		if spec.AllowFailure {
			out.Status = "load_failed"
			out.Error = err.Error()
			return out, nil
		}
		return nil, fmt.Errorf("%s execution placement check: %w", spec.Label, err)
	}
	if info.ORTReportedVersion != "1.32.0" {
		return failProvider(out, spec, "load_failed", fmt.Sprintf("ORT version=%q want 1.32.0", info.ORTReportedVersion))
	}
	for _, fx := range spec.Fixtures {
		c, msg := runOne(eng, fx, fx.Info.MaxNewTokens, spec.Label)
		if msg != "" {
			return failProvider(out, spec, "run_failed", msg)
		}
		out.Cases = append(out.Cases, *c)
	}
	canonical := out.Cases[0]
	bench, msg := runBenchmark(eng, spec.Fixtures[0], canonical, spec.Fixtures[0].Info.MaxNewTokens, spec.Repeat, spec.Label)
	if msg != "" {
		return failProvider(out, spec, "run_failed", msg)
	}
	out.Benchmark = bench
	out.Status = "passed"
	return out, nil
}

func failProvider(out *providerOutcome, spec runSpec, status, msg string) (*providerOutcome, error) {
	if spec.AllowFailure {
		out.Status = status
		out.Error = sanitizeError(fmt.Errorf("%s", msg), spec.ModelDir)
		return out, nil
	}
	return nil, fmt.Errorf("%s %s", spec.Label, msg)
}

func runOne(eng *qwen3vl.Engine, fx fixtureRuntime, maxNew int, label string) (*caseOutcome, string) {
	req := qwen3vl.ChatRequest{
		UserPrompt: fx.Info.Prompt,
		Generation: vlm.Request{MaxNewTokens: maxNew, Temperature: 0},
	}
	start := time.Now()
	res, err := eng.Chat(context.Background(), fx.Img, req)
	wall := time.Since(start).Seconds()
	if err != nil {
		return nil, fmt.Sprintf("%s fixture %s chat: %v", label, fx.Info.Name, err)
	}
	if res.Usage.GeneratedTokens != len(res.TokenIDs) || len(res.TokenIDs) == 0 ||
		res.Usage.GeneratedTokens > maxNew || res.Usage.PrefillChunks < 1 ||
		res.Usage.PrefillDuration <= 0 || res.Usage.DecodeDuration <= 0 || wall <= 0 {
		return nil, fmt.Sprintf("%s fixture %s usage contract mismatch: usage=%+v tokens=%d wall=%v", label, fx.Info.Name, res.Usage, len(res.TokenIDs), wall)
	}
	if res.Usage.ImageTokens != 70 {
		return nil, fmt.Sprintf("%s fixture %s image_tokens=%d want 70", label, fx.Info.Name, res.Usage.ImageTokens)
	}
	if res.Usage.PromptTokens <= res.Usage.ImageTokens {
		return nil, fmt.Sprintf("%s fixture %s prompt_tokens=%d must exceed image_tokens=%d", label, fx.Info.Name, res.Usage.PromptTokens, res.Usage.ImageTokens)
	}
	if res.Usage.PrefillChunks != fx.Info.ExpectedPrefillChunks {
		return nil, fmt.Sprintf("%s fixture %s prefill_chunks=%d want %d with chunk_tokens=%d", label, fx.Info.Name, res.Usage.PrefillChunks, fx.Info.ExpectedPrefillChunks, defaultPrefillChunkTokens)
	}
	finish := string(res.FinishReason)
	if len(res.TokenIDs) == maxNew {
		if finish != "max_new_tokens" {
			return nil, fmt.Sprintf("%s fixture %s full-length finish_reason=%q want max_new_tokens", label, fx.Info.Name, finish)
		}
	} else if finish != "stop" {
		return nil, fmt.Sprintf("%s fixture %s short finish_reason=%q want stop", label, fx.Info.Name, finish)
	}
	decodeMS := durationMS(res.Usage.DecodeDuration)
	tps := 0.0
	if decodeMS > 0 {
		tps = float64(res.Usage.GeneratedTokens) / (decodeMS / 1000.0)
	}
	return &caseOutcome{
		Name: fx.Info.Name, MaxNewTokens: maxNew,
		Tokens: append([]int(nil), res.TokenIDs...), PromptTokens: res.Usage.PromptTokens,
		ImageTokens: res.Usage.ImageTokens, GeneratedTokens: res.Usage.GeneratedTokens,
		PrefillChunks: res.Usage.PrefillChunks, FinishReason: finish,
		PrefillDurationMS: round6(durationMS(res.Usage.PrefillDuration)),
		DecodeDurationMS:  round6(decodeMS), WallSeconds: round6(wall),
		DecodeTokensPerSecond: round6(tps),
	}, ""
}

func runBenchmark(eng *qwen3vl.Engine, fx fixtureRuntime, canonical caseOutcome, maxNew, repeat int, label string) (*benchmarkInfo, string) {
	b := &benchmarkInfo{Repeat: repeat, TimingObservationOnly: true}
	identical := true
	for i := 0; i < repeat; i++ {
		c, msg := runOne(eng, fx, maxNew, fmt.Sprintf("%s benchmark", label))
		if msg != "" {
			return nil, msg
		}
		if !equalInts(c.Tokens, canonical.Tokens) {
			identical = false
		}
		b.Runs = append(b.Runs, benchRun{
			Tokens: c.Tokens, WallSeconds: c.WallSeconds,
			PrefillDurationMS: c.PrefillDurationMS, DecodeDurationMS: c.DecodeDurationMS,
			DecodeTokensPerSecond: c.DecodeTokensPerSecond,
		})
	}
	b.TokensIdenticalToCanonicalCase = identical
	wall := make([]float64, len(b.Runs))
	prefill := make([]float64, len(b.Runs))
	decode := make([]float64, len(b.Runs))
	tps := make([]float64, len(b.Runs))
	for i, r := range b.Runs {
		wall[i], prefill[i], decode[i], tps[i] = r.WallSeconds, r.PrefillDurationMS, r.DecodeDurationMS, r.DecodeTokensPerSecond
	}
	b.MedianWallSeconds, b.MinWallSeconds, b.MaxWallSeconds = round6(medianRuns(b.Runs, func(r benchRun) float64 { return r.WallSeconds })), minFloat(wall), maxFloat(wall)
	b.MedianPrefillDurationMS, b.MinPrefillDurationMS, b.MaxPrefillDurationMS = round6(medianRuns(b.Runs, func(r benchRun) float64 { return r.PrefillDurationMS })), minFloat(prefill), maxFloat(prefill)
	b.MedianDecodeDurationMS, b.MinDecodeDurationMS, b.MaxDecodeDurationMS = round6(medianRuns(b.Runs, func(r benchRun) float64 { return r.DecodeDurationMS })), minFloat(decode), maxFloat(decode)
	b.MedianDecodeTokensPerSecond, b.MinDecodeTokensPerSecond, b.MaxDecodeTokensPerSecond = round6(medianRuns(b.Runs, func(r benchRun) float64 { return r.DecodeTokensPerSecond })), minFloat(tps), maxFloat(tps)
	for _, v := range []float64{b.MinWallSeconds, b.MinPrefillDurationMS, b.MinDecodeDurationMS, b.MinDecodeTokensPerSecond} {
		if v <= 0 {
			return nil, fmt.Sprintf("%s benchmark summary has non-positive value", label)
		}
	}
	return b, ""
}

func populateComparisons(base, cand *providerOutcome) {
	if cand == nil || cand.Status != "passed" {
		return
	}
	for i := range cand.Cases {
		if i >= len(base.Cases) {
			break
		}
		b, c := base.Cases[i], cand.Cases[i]
		cand.Comparisons = append(cand.Comparisons, caseComparison{
			Name: b.Name, MaxNewTokens: b.MaxNewTokens,
			BaselineTokens:      append([]int(nil), b.Tokens...),
			CandidateTokens:     append([]int(nil), c.Tokens...),
			ExactMatch:          equalInts(b.Tokens, c.Tokens),
			MatchedPrefixTokens: matchedPrefix(b.Tokens, c.Tokens),
			FirstMismatchIndex:  firstMismatch(b.Tokens, c.Tokens),
		})
	}
}

func caseAt(o *providerOutcome, i int) *caseOutcome {
	if o == nil || i < 0 || i >= len(o.Cases) {
		return nil
	}
	return &o.Cases[i]
}

func tokensOf(c *caseOutcome) []int {
	if c == nil {
		return nil
	}
	return c.Tokens
}

func generatedOf(c *caseOutcome) int {
	if c == nil {
		return 0
	}
	return c.GeneratedTokens
}

func finishOf(c *caseOutcome) string {
	if c == nil {
		return ""
	}
	return c.FinishReason
}

func buildMultiFixtureSummary(fixtures []fixtureRuntime, baseCPU, baseCUDA, candCPU, candCUDA *providerOutcome, frozen []int) multiFixtureSummary {
	s := multiFixtureSummary{
		FixtureCount: len(fixtures), PrefillChunkTokens: defaultPrefillChunkTokens,
		AllObservedPrefillChunksMatchExpected: len(fixtures) > 0,
		AllCPUBaselineCandidateExact:          len(fixtures) > 0,
		AllCUDABaselineCandidateExact:         len(fixtures) > 0, AllCandidateCrossProviderMatch: len(fixtures) > 0,
		AllBaselineCrossProviderMatch: len(fixtures) > 0, CanonicalFrozenPrefixPreserved: true,
		AllFixturesValidTermination: len(fixtures) > 0, TimingBenchmarkObservationOnly: true,
	}
	for i, fx := range fixtures {
		bCPU, bCUDA := caseAt(baseCPU, i), caseAt(baseCUDA, i)
		cCPU, cCUDA := caseAt(candCPU, i), caseAt(candCUDA, i)
		btCPU, btCUDA := tokensOf(bCPU), tokensOf(bCUDA)
		ctCPU, ctCUDA := tokensOf(cCPU), tokensOf(cCUDA)
		fs := fixtureSummary{
			Name:                   fx.Info.Name,
			TokenSHA256BaselineCPU: tokenSequenceSHA(btCPU), TokenSHA256BaselineCUDA: tokenSequenceSHA(btCUDA),
			TokenSHA256CandidateCPU: tokenSequenceSHA(ctCPU), TokenSHA256CandidateCUDA: tokenSequenceSHA(ctCUDA),
			CPUBaselineCandidateExact:  len(btCPU) > 0 && equalInts(btCPU, ctCPU),
			CUDABaselineCandidateExact: len(btCUDA) > 0 && equalInts(btCUDA, ctCUDA),
			CandidateCPUCUDAMatch:      len(ctCPU) > 0 && equalInts(ctCPU, ctCUDA),
			BaselineCPUCUDAMatch:       len(btCPU) > 0 && equalInts(btCPU, btCUDA),
			CPUMatchedPrefixTokens:     matchedPrefix(btCPU, ctCPU), CPUFirstMismatchIndex: firstMismatch(btCPU, ctCPU),
			CUDAMatchedPrefixTokens: matchedPrefix(btCUDA, ctCUDA), CUDAFirstMismatchIndex: firstMismatch(btCUDA, ctCUDA),
			BaselineCPUGeneratedTokens: generatedOf(bCPU), BaselineCUDAGeneratedTokens: generatedOf(bCUDA),
			CandidateCPUGeneratedTokens: generatedOf(cCPU), CandidateCUDAGeneratedTokens: generatedOf(cCUDA),
			BaselineCPUFinishReason: finishOf(bCPU), BaselineCUDAFinishReason: finishOf(bCUDA),
			CandidateCPUFinishReason: finishOf(cCPU), CandidateCUDAFinishReason: finishOf(cCUDA),
		}
		s.Fixtures = append(s.Fixtures, fs)
		chunkOK := func(c *caseOutcome) bool {
			return c != nil && c.PrefillChunks == fx.Info.ExpectedPrefillChunks
		}
		s.AllObservedPrefillChunksMatchExpected = s.AllObservedPrefillChunksMatchExpected && chunkOK(bCPU) && chunkOK(bCUDA) && chunkOK(cCPU) && chunkOK(cCUDA)
		if fx.Info.ExpectedPrefillChunks > 1 && chunkOK(bCPU) && chunkOK(bCUDA) && chunkOK(cCPU) && chunkOK(cCUDA) {
			s.ChunkedPrefillFixtures++
		}
		s.AllCPUBaselineCandidateExact = s.AllCPUBaselineCandidateExact && fs.CPUBaselineCandidateExact
		s.AllCUDABaselineCandidateExact = s.AllCUDABaselineCandidateExact && fs.CUDABaselineCandidateExact
		s.AllCandidateCrossProviderMatch = s.AllCandidateCrossProviderMatch && fs.CandidateCPUCUDAMatch
		s.AllBaselineCrossProviderMatch = s.AllBaselineCrossProviderMatch && fs.BaselineCPUCUDAMatch
		full := func(c *caseOutcome) bool {
			return c != nil && c.GeneratedTokens == fx.Info.MaxNewTokens && c.GeneratedTokens == len(c.Tokens) && c.FinishReason == "max_new_tokens"
		}
		validTermination := func(c *caseOutcome) bool {
			if c == nil || c.GeneratedTokens <= 0 || c.GeneratedTokens > fx.Info.MaxNewTokens || c.GeneratedTokens != len(c.Tokens) {
				return false
			}
			if c.GeneratedTokens == fx.Info.MaxNewTokens {
				return c.FinishReason == "max_new_tokens"
			}
			return c.FinishReason == "stop"
		}
		if fx.Info.MaxNewTokens == defaultMaxNew && full(bCPU) && full(bCUDA) && full(cCPU) && full(cCUDA) {
			s.LongDecodeFixtures++
		}
		s.AllFixturesValidTermination = s.AllFixturesValidTermination && validTermination(bCPU) && validTermination(bCUDA) && validTermination(cCPU) && validTermination(cCUDA)
		if i == 0 {
			s.CanonicalFrozenPrefixPreserved = hasPrefix(btCPU, frozen) && hasPrefix(btCUDA, frozen) && hasPrefix(ctCPU, frozen) && hasPrefix(ctCUDA, frozen)
		}
	}
	if len(fixtures) == 0 {
		s.CanonicalFrozenPrefixPreserved = false
	}
	return s
}

func buildRepeatStability(baseCPU, baseCUDA, candCPU, candCUDA *providerOutcome) repeatStability {
	ok := func(o *providerOutcome) bool {
		if o == nil || o.Status != "passed" || o.Benchmark == nil || len(o.Cases) == 0 {
			return false
		}
		b := o.Benchmark
		if b.Repeat != defaultRepeat || len(b.Runs) != defaultRepeat || !b.TokensIdenticalToCanonicalCase || !b.TimingObservationOnly {
			return false
		}
		for _, r := range b.Runs {
			if !equalInts(r.Tokens, o.Cases[0].Tokens) {
				return false
			}
		}
		return true
	}
	r := repeatStability{
		Fixture: canonicalName, AdditionalRepeat: defaultRepeat,
		BaselineCPUTokensIdentical: ok(baseCPU), BaselineCUDATokensIdentical: ok(baseCUDA),
		CandidateCPUTokensIdentical: ok(candCPU), CandidateCUDATokensIdentical: ok(candCUDA),
	}
	r.AllRepeatedRunsTokenIdentical = r.BaselineCPUTokensIdentical && r.BaselineCUDATokensIdentical &&
		r.CandidateCPUTokensIdentical && r.CandidateCUDATokensIdentical
	return r
}

func buildGate(prior priorEvidence, s multiFixtureSummary, r repeatStability) gateResult {
	c := make([]gateCriterion, 0, 18)
	add := func(id, desc, threshold, observed string, pass bool) {
		c = append(c, gateCriterion{ID: id, Description: desc, Threshold: threshold, Observed: observed, Pass: pass})
	}
	cpuExact, cudaExact, candCross, baseCross := 0, 0, 0, 0
	for _, f := range s.Fixtures {
		if f.CPUBaselineCandidateExact {
			cpuExact++
		}
		if f.CUDABaselineCandidateExact {
			cudaExact++
		}
		if f.CandidateCPUCUDAMatch {
			candCross++
		}
		if f.BaselineCPUCUDAMatch {
			baseCross++
		}
	}
	add("prior_logits_top1_agreement", "Phase 40 frozen logits top1 agreement across 12 teacher-forced forwards", ">= 0.90", fmt.Sprintf("%.6f", prior.LogitsTop1Agreement), prior.LogitsTop1Agreement >= 0.90)
	add("prior_logits_min_cosine", "Phase 40 frozen logits min cosine", ">= 0.99", fmt.Sprintf("%.6f", prior.LogitsMinCosine), prior.LogitsMinCosine >= 0.99)
	add("prior_hidden_max_abs", "Phase 40 frozen hidden max absolute error", "<= 16.0", fmt.Sprintf("%.6f", prior.HiddenMaxAbs), prior.HiddenMaxAbs <= 16.0)
	add("prior_runtime_candidate_cpu", "Phase 40 frozen runtime candidate CPU status and exact fixtures", "passed and 5/5 exact", fmt.Sprintf("%s %d/%d", prior.RuntimeCandidateCPUStatus, prior.RuntimeCandidateCPUExact, prior.RuntimeCandidateFixtureCnt), prior.RuntimeCandidateCPUStatus == "passed" && prior.RuntimeCandidateCPUExact == 5 && prior.RuntimeCandidateFixtureCnt == 5)
	add("prior_runtime_candidate_cuda", "Phase 40 frozen runtime candidate strict CUDA status and exact fixtures", "strict_ep=true, passed and 5/5 exact", fmt.Sprintf("%s %d/%d strict=%v", prior.RuntimeCandidateCUDAStatus, prior.RuntimeCandidateCUDAExact, prior.RuntimeCandidateFixtureCnt, prior.RuntimeCandidateStrictCUDA), prior.RuntimeCandidateCUDAStatus == "passed" && prior.RuntimeCandidateCUDAExact == 5 && prior.RuntimeCandidateFixtureCnt == 5 && prior.RuntimeCandidateStrictCUDA)
	add("prior_phase41_longdecode", "Phase 41 frozen canonical 64-token long-decode parity gate", "draft all_passed=true recommended=true adopted=false 64-token exact", fmt.Sprintf("all_passed=%v recommended=%v adopted=%v generated=%d token_sha256=%s", prior.Phase41GateAllPassed, prior.Phase41GateRecommended, prior.Phase41GateAdopted, prior.Phase41GeneratedTokens, prior.Phase41CanonicalTokenSHA256), prior.Phase41GateAllPassed && prior.Phase41GateRecommended && !prior.Phase41GateAdopted && prior.Phase41GatePassedCount == 11 && prior.Phase41GateTotalCount == 11 && prior.Phase41MaxNewTokens == 64 && prior.Phase41GeneratedTokens == 64 && prior.Phase41CanonicalTokenSHA256 == phase41TokenSHA256)
	add("prior_phase42_multifixture", "Phase 42 frozen four-fixture 64-token multi-fixture parity gate", "draft all_passed=true recommended=true adopted=false 4 fixtures 64-token exact", fmt.Sprintf("all_passed=%v recommended=%v adopted=%v fixtures=%d max_new=%d repeat=%d long_decode=%d", prior.Phase42GateAllPassed, prior.Phase42GateRecommended, prior.Phase42GateAdopted, prior.Phase42FixtureCount, prior.Phase42MaxNewTokens, prior.Phase42RepeatPerProvider, prior.Phase42LongDecodeFixtures), prior.Phase42GateAllPassed && prior.Phase42GateRecommended && !prior.Phase42GateAdopted && prior.Phase42GatePassedCount == 16 && prior.Phase42GateTotalCount == 16 && prior.Phase42FixtureCount == 4 && prior.Phase42MaxNewTokens == 64 && prior.Phase42RepeatPerProvider == 2 && prior.Phase42LongDecodeFixtures == 2)
	add("multi_fixture_cpu_exact", "All fixtures candidate CPU long decode matches baseline CPU token-for-token", "all 5 fixtures exact", fmt.Sprintf("%d/%d exact", cpuExact, s.FixtureCount), cpuExact == s.FixtureCount && s.FixtureCount == 5 && s.AllCPUBaselineCandidateExact)
	add("multi_fixture_cuda_exact", "All fixtures candidate strict CUDA long decode matches baseline CUDA token-for-token", "all 5 fixtures exact", fmt.Sprintf("%d/%d exact", cudaExact, s.FixtureCount), cudaExact == s.FixtureCount && s.FixtureCount == 5 && s.AllCUDABaselineCandidateExact)
	add("multi_fixture_candidate_cross_provider", "Candidate CPU and CUDA tokens are identical for every fixture", "all 5 fixtures token-identical", fmt.Sprintf("%d/%d match", candCross, s.FixtureCount), candCross == s.FixtureCount && s.FixtureCount == 5 && s.AllCandidateCrossProviderMatch)
	add("multi_fixture_baseline_cross_provider", "Baseline CPU and CUDA tokens are identical for every fixture (control)", "all 5 fixtures token-identical", fmt.Sprintf("%d/%d match", baseCross, s.FixtureCount), baseCross == s.FixtureCount && s.FixtureCount == 5 && s.AllBaselineCrossProviderMatch)
	add("canonical_frozen_prefix", "All four baseline/candidate CPU/CUDA canonical runs start with the frozen 3-token prefix", "[1986,2168,7952] prefix on all four canonical runs", fmt.Sprintf("preserved=%v", s.CanonicalFrozenPrefixPreserved), s.CanonicalFrozenPrefixPreserved)
	add("chunked_prefill_multichunk_fixture", "One 297-token prompt fixture runs with a 256-token prefill chunk and observes exactly 2 prefill chunks on all four paths", "chunk_tokens=256, >=1 fixture with 2 observed chunks and all expected chunk counts matched", fmt.Sprintf("chunk_tokens=%d chunked_fixtures=%d all_expected_matched=%v", s.PrefillChunkTokens, s.ChunkedPrefillFixtures, s.AllObservedPrefillChunksMatchExpected), s.PrefillChunkTokens == 256 && s.ChunkedPrefillFixtures >= 1 && s.AllObservedPrefillChunksMatchExpected)
	add("all_fixtures_valid_termination", "All 20 fixture/provider/role runs terminated validly (up to each fixture max_new_tokens or early EOS with stop), with at least two 256-token horizon fixtures reaching full 256 tokens", "valid termination for 20 runs and >=2 fixtures reaching full 256 tokens", fmt.Sprintf("valid_termination=%v long_decode_fixtures=%d/%d", s.AllFixturesValidTermination, s.LongDecodeFixtures, s.FixtureCount), s.AllFixturesValidTermination && s.LongDecodeFixtures >= 2)
	add("canonical_repeat_baseline_cpu", "Baseline CPU repeated canonical run is token-identical to the canonical case", "1 repeated run token-identical", fmt.Sprintf("identical=%v repeat=%d", r.BaselineCPUTokensIdentical, r.AdditionalRepeat), r.BaselineCPUTokensIdentical)
	add("canonical_repeat_baseline_cuda", "Baseline CUDA repeated canonical run is token-identical to the canonical case", "1 repeated run token-identical", fmt.Sprintf("identical=%v repeat=%d", r.BaselineCUDATokensIdentical, r.AdditionalRepeat), r.BaselineCUDATokensIdentical)
	add("canonical_repeat_candidate_cpu", "Candidate CPU repeated canonical run is token-identical to the canonical case", "1 repeated run token-identical", fmt.Sprintf("identical=%v repeat=%d", r.CandidateCPUTokensIdentical, r.AdditionalRepeat), r.CandidateCPUTokensIdentical)
	add("canonical_repeat_candidate_cuda", "Candidate CUDA repeated canonical run is token-identical to the canonical case", "1 repeated run token-identical", fmt.Sprintf("identical=%v repeat=%d", r.CandidateCUDATokensIdentical, r.AdditionalRepeat), r.CandidateCUDATokensIdentical)
	passed := 0
	var failedIDs []string
	for _, k := range c {
		if k.Pass {
			passed++
		} else {
			failedIDs = append(failedIDs, k.ID)
		}
	}
	all := passed == len(c)
	reasons := []string{
		"gate is a draft proposal and is unsigned by the owner; published thresholds and manifest are unchanged",
		"no task-quality, multi-image, multi-turn, or real-dataset quantization accuracy evaluation has been signed",
	}
	if !all {
		reasons = append([]string{"failed gate criteria: " + strings.Join(failedIDs, ", ")}, reasons...)
	}
	return gateResult{
		GateVersion: gateVersion, Draft: true, Signed: false, Adopted: false,
		AdoptionStatus: adoptionStatus, Criteria: c, PassedCount: passed, TotalCount: len(c),
		AllPassed: all, RecommendedForAdoption: all, RecommendationIsBinding: false,
		BlockingReasons: reasons,
	}
}

func buildFixtures() ([]fixtureRuntime, error) {
	canon, rawSHA, pngSHA, err := loadCanonicalFixture()
	if err != nil {
		return nil, err
	}
	if pngSHA != canonicalPNGSHA256 || rawSHA != canonicalRawSHA256 {
		return nil, fmt.Errorf("canonical fixture sha mismatch raw=%s png=%s", rawSHA, pngSHA)
	}
	fixtures := []fixtureRuntime{{
		Info: fixtureInfo{
			Name: canonicalName, Kind: "embedded_phase34_fixture", Seed: 20261234,
			Width: 96, Height: 64, Prompt: canonicalPrompt, MaxNewTokens: defaultMaxNew,
			ExpectedPrefillChunks: 1, ImageRawRGBSHA256: rawSHA, FixturePNGSHA256: pngSHA,
		},
		Img: canon,
	}}
	generated := []struct {
		name, kind, prompt, rawSHA, pngSHA string
		seed                               int64
	}{
		{"noise_96x64_seed20261235", "noise", "Describe this image in one word.", "4468ca7672dbc89279175b8f1102f4f841199b70b31fd791d0ee909c7e70c8f8", "0b0a97fffd88c3f88dce0b1c4840a5b3af6db4606fa7813906cd7f8471b93f5d", 20261235},
		{"stripes_96x64_seed20261236", "stripes", detailedPrompt, "8440c066c13fa9a3f27cee8267b4756d55114207537dcf9cccfbae7fa8df3fba", "eaf3da6212be01d4696e8f6a2dba8d1cfd429dd033ac91e626ff179ca1f088f0", 20261236},
		{"blocks_96x64_seed20261237", "blocks", "Count the colored blocks.", "631282e1e1b8d1ffe5d79fac01866ffef3058d2c5c5d8c23ac2807c9bc647f86", "987c1a2eed8e40acdf9b9cdda7d00c0985d6cb6afcda504f21fc50c08374567e", 20261237},
	}
	for _, g := range generated {
		img := makeProcedural(g.kind, g.seed, 96, 64)
		pngBytes, err := encodePNG(img)
		if err != nil {
			return nil, err
		}
		raw := rawRGB(img)
		if sha256Hex(raw) != g.rawSHA || sha256Hex(pngBytes) != g.pngSHA {
			return nil, fmt.Errorf("procedural fixture %s sha mismatch raw=%s png=%s", g.name, sha256Hex(raw), sha256Hex(pngBytes))
		}
		fixtures = append(fixtures, fixtureRuntime{
			Info: fixtureInfo{
				Name: g.name, Kind: g.kind, Seed: g.seed, Width: 96, Height: 64,
				Prompt: g.prompt, MaxNewTokens: defaultMaxNew, ExpectedPrefillChunks: 1,
				ImageRawRGBSHA256: g.rawSHA, FixturePNGSHA256: g.pngSHA,
			},
			Img: img,
		})
	}
	fixtures = append(fixtures, fixtureRuntime{
		Info: fixtureInfo{
			Name: "longprompt_96x64_chunk256", Kind: "embedded_phase34_fixture_long_prompt", Seed: 20261234,
			Width: 96, Height: 64, Prompt: longPrompt, MaxNewTokens: 16,
			ExpectedPrefillChunks: 2, ImageRawRGBSHA256: rawSHA, FixturePNGSHA256: pngSHA,
		},
		Img: canon,
	})
	return fixtures, nil
}

func loadCanonicalFixture() (image.Image, string, string, error) {
	img, err := png.Decode(bytes.NewReader(canonicalPNG))
	if err != nil {
		return nil, "", "", fmt.Errorf("decode canonical png: %w", err)
	}
	b := img.Bounds()
	if b.Dx() != 96 || b.Dy() != 64 {
		return nil, "", "", fmt.Errorf("canonical size=%dx%d want 96x64", b.Dx(), b.Dy())
	}
	raw := rawRGB(img)
	rgba := image.NewRGBA(image.Rect(0, 0, 96, 64))
	for i := 0; i < 96*64; i++ {
		rgba.Pix[i*4+0] = raw[i*3+0]
		rgba.Pix[i*4+1] = raw[i*3+1]
		rgba.Pix[i*4+2] = raw[i*3+2]
		rgba.Pix[i*4+3] = 255
	}
	return rgba, sha256Hex(raw), sha256Hex(canonicalPNG), nil
}

func rawRGB(img image.Image) []byte {
	b := img.Bounds()
	out := make([]byte, 0, b.Dx()*b.Dy()*3)
	for y := b.Min.Y; y < b.Max.Y; y++ {
		for x := b.Min.X; x < b.Max.X; x++ {
			r, g, bl, _ := img.At(x, y).RGBA()
			out = append(out, byte(r>>8), byte(g>>8), byte(bl>>8))
		}
	}
	return out
}

func encodePNG(img image.Image) ([]byte, error) {
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

func mix64(x uint64) uint64 {
	x += 0x9e3779b97f4a7c15
	x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9
	x = (x ^ (x >> 27)) * 0x94d049bb133111eb
	return x ^ (x >> 31)
}

func makeProcedural(kind string, seed int64, w, h int) *image.RGBA {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	palette := [][3]byte{
		{220, 40, 40}, {40, 180, 70}, {40, 90, 220}, {235, 200, 40},
		{200, 60, 200}, {40, 200, 210}, {240, 240, 240}, {25, 25, 25},
	}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			var r, g, b byte
			switch kind {
			case "noise":
				base := uint64(seed)*0x100000001b3 ^ uint64(x)*0x9e3779b97f4a7c15 ^ uint64(y)*0xbf58476d1ce4e5b9
				r = byte(mix64(base+1) >> 56)
				g = byte(mix64(base+2) >> 56)
				b = byte(mix64(base+3) >> 56)
			case "stripes":
				idx := (x/8 + int(seed)) % len(palette)
				c := palette[idx]
				r, g, b = c[0], c[1], c[2]
				if (y/16)%2 == 1 {
					r, g, b = byte(255-int(r))/2+byte(r)/2, byte(255-int(g))/2+byte(g)/2, byte(255-int(b))/2+byte(b)/2
				}
			case "blocks":
				idx := ((x/16)*3 + (y/16)*5 + int(seed)) % len(palette)
				c := palette[idx]
				r, g, b = c[0], c[1], c[2]
			default:
				r, g, b = 127, 127, 127
			}
			i := img.PixOffset(x, y)
			img.Pix[i+0] = r
			img.Pix[i+1] = g
			img.Pix[i+2] = b
			img.Pix[i+3] = 255
		}
	}
	return img
}

func checkExecution(ex *executionInfo, spec runSpec) error {
	if ex.Variant != spec.Variant || ex.ActivationDType != "float16" || ex.GraphContractVersion != graphContract {
		return fmt.Errorf("variant/dtype/graph=%q/%q/%q want %q/float16/%q", ex.Variant, ex.ActivationDType, ex.GraphContractVersion, spec.Variant, graphContract)
	}
	if !strings.HasSuffix(ex.ModelArtifactID, "#manifest-sha256:"+spec.ExpectedManifestSHA) {
		return fmt.Errorf("model_artifact_id=%q does not bind manifest sha %s", ex.ModelArtifactID, spec.ExpectedManifestSHA)
	}
	switch spec.Policy {
	case vlm.ExecutionRequireGPU:
		if ex.Provider != "cuda" || !ex.CUDAInitialized || !ex.StrictEP || ex.VisionProvider != "cuda" || ex.DecoderProvider != "cuda" || ex.EmbedProvider != "cpu" {
			return fmt.Errorf("CUDA placement mismatch: %+v", ex)
		}
	case vlm.ExecutionCPUOnly:
		if ex.Provider != "cpu" || ex.CUDAInitialized || ex.VisionProvider != "cpu" || ex.DecoderProvider != "cpu" || ex.EmbedProvider != "cpu" {
			return fmt.Errorf("CPU placement mismatch: %+v", ex)
		}
	default:
		return fmt.Errorf("unsupported policy %q", spec.Policy)
	}
	return nil
}

func sanitizeError(err error, dirs ...string) string {
	msg := err.Error()
	for i, d := range dirs {
		if d == "" {
			continue
		}
		msg = strings.ReplaceAll(msg, d, fmt.Sprintf("<model-dir-%d>", i))
		msg = strings.ReplaceAll(msg, filepath.ToSlash(d), fmt.Sprintf("<model-dir-%d>", i))
	}
	return msg
}

func medianRuns(runs []benchRun, pick func(benchRun) float64) float64 {
	vals := make([]float64, len(runs))
	for i, r := range runs {
		vals[i] = pick(r)
	}
	sort.Float64s(vals)
	n := len(vals)
	if n%2 == 1 {
		return vals[n/2]
	}
	return (vals[n/2-1] + vals[n/2]) / 2
}

func minFloat(v []float64) float64 {
	if len(v) == 0 {
		return 0
	}
	m := v[0]
	for _, x := range v[1:] {
		if x < m {
			m = x
		}
	}
	return m
}

func maxFloat(v []float64) float64 {
	if len(v) == 0 {
		return 0
	}
	m := v[0]
	for _, x := range v[1:] {
		if x > m {
			m = x
		}
	}
	return m
}

func tokenSequenceSHA(tokens []int) string {
	b, err := json.Marshal(tokens)
	if err != nil {
		return ""
	}
	return sha256Hex(b)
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

func durationMS(d time.Duration) float64 { return float64(d) / float64(time.Millisecond) }

func round6(v float64) float64 {
	return float64(int64(v*1e6+0.5)) / 1e6
}

func policyString(p vlm.ExecutionPolicy) string {
	if p == "" {
		return "auto"
	}
	return string(p)
}

func sha256Hex(b []byte) string {
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}

func envOr(key, fallback string) string {
	if v := strings.TrimSpace(os.Getenv(key)); v != "" {
		return v
	}
	return fallback
}

func fatal(format string, args ...any) {
	fmt.Fprintf(os.Stderr, "qwen3vl4bqdqlongchunk: "+format+"\n", args...)
	os.Exit(1)
}
