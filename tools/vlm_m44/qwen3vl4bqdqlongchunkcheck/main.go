// Command qwen3vl4bqdqlongchunkcheck validates the frozen Phase 44 Qwen3-VL-4B
// static QDQ INT8 five-fixture 256-token long-decode and chunked-prefill parity
// report in pure Go (no Python/ONNX/ORT dependency) and optionally binds it to
// the unchanged published Phase 35 FP16 manifest.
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
	defaultReportPath = "tools/vlm_m44/out/longdecode-chunked-prefill-report-qdq-int8.json"
	reportSchema      = "m44-qwen3vl-4b-qdq-longdecode-chunked-prefill-report-v1"
	reportType        = "vlm_m44_qwen3vl_4b_qdq_long_decode_and_chunked_prefill_parity_v1"
	method            = "live_go_runtime_cpu_and_cuda_strict_ep_inference_published_fp16_baseline_vs_temporary_static_qdq_int8_candidate; 5 fixtures with 256-token greedy long-decode horizon on 4 fixtures and 16-token horizon on a 297-token prompt fixture; PrefillChunkTokens=256 forcing a 2-chunk prefill case; canonical repeat=1 additional run per provider; phase40/phase41/phase42_frozen_evidence_gate_v3_draft"

	sourceManifestSHA256 = "5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782"
	sourceManifestBytes  = 14984
	candidateManifestSHA = "1b51dfd496a4054ba4bce56caad3550a4be704477406f29682b176c3b72a3fd4"
	candidateManifestLen = 15061
	logitsReportSHA      = "d86cfa43d25d14cf7c5b3341fc808b8c50eb3ac89e103a44706daf5ebf8d393b"
	logitsReportLen      = 19223
	runtimeReportSHA     = "e7195eb2dbed779138357bebd9244c641a19e4082abccf12bc106773ce2dc30f"
	runtimeReportLen     = 26562
	phase41ReportSHA     = "9a58d223dc89a714231217b7e13c1ab8726e3db23187cb0dd84a2774f3c3e7e1"
	phase41ReportLen     = 21670
	phase41TokenSHA      = "3d05ca52977848a640e56ccb1b590d73c619d053fd19a08b14ef79f9ca5b897d"
	phase42ReportSHA     = "74e58f753d5afe9c9fdc19aee25a2975a9aa7a21af9a297669b65e64f3b62103"
	phase42ReportLen     = 66144
	modelFamily          = "qwen3-vl"
	modelRevision        = "Qwen/Qwen3-VL-4B-Instruct@ebb281ec70b05090aa6165b016eac8ec08e71b17"
	weightsSHA256        = "0b6fede7f8ae1facb47bac46b1e1e68189aa9a5dacce38a6ce12ddf0966d3209"
	graphContract        = "3"
	thresholdVersion     = "m4-fp16-thresholds-v2"
	gateVersion          = "m44-qdq-int8-gate-v3-draft"
	priorGateVersion     = "m41-qdq-int8-gate-v1-draft"
	adoptionStatus       = "not_adopted_pending_owner_signoff_and_task_quality_eval"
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

	canonicalName   = "small_96x64"
	canonicalPrompt = "What is in this image?"
	detailedPrompt  = "Describe this image in detail, including colors, shapes, spatial layout, and any visible text."
	longPrompt      = "Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. Describe the image in detail. "
)

type fixtureExpectation struct {
	Name                  string
	Kind                  string
	Seed                  int64
	Width                 int
	Height                int
	Prompt                string
	MaxNewTokens          int
	ExpectedPrefillChunks int
	RawSHA                string
	PNGSHA                string
	PromptTokens          int
	ImageTokens           int
	PrefillChunks         int
	TokenSHABaselineCPU   string
	TokenSHABaselineCUDA  string
	TokenSHACandidateCPU  string
	TokenSHACandidateCUDA string
}

var expectedFixtures = []fixtureExpectation{
	{
		Name: "small_96x64", Kind: "embedded_phase34_fixture", Seed: 20261234,
		Width: 96, Height: 64, Prompt: canonicalPrompt, MaxNewTokens: 256, ExpectedPrefillChunks: 1,
		RawSHA:       "68610c152ba70d29e1dae1e9ac192f191612870d31cbb97e81fa226b35112bbc",
		PNGSHA:       "c5d4fa12c6cbdd8d6b005c2d1cce889ff589decfe3979760a34de2c5106beb3e",
		PromptTokens: 86, ImageTokens: 70, PrefillChunks: 1,
		TokenSHABaselineCPU:   "c3aeaa4751066898ff1569a9926df4390420c47abfa74851a8d3799778989793",
		TokenSHABaselineCUDA:  "c3aeaa4751066898ff1569a9926df4390420c47abfa74851a8d3799778989793",
		TokenSHACandidateCPU:  "0e89e52a26c8802c7e31ba144aa51dccc73cfcef81455285eefa0fd17a14a353",
		TokenSHACandidateCUDA: "43260bd9f303ce2cdd904b5ade4ac43b0cf145df47db1e4e4c913b2d01c93e89",
	},
	{
		Name: "noise_96x64_seed20261235", Kind: "noise", Seed: 20261235,
		Width: 96, Height: 64, Prompt: "Describe this image in one word.", MaxNewTokens: 256, ExpectedPrefillChunks: 1,
		RawSHA:       "4468ca7672dbc89279175b8f1102f4f841199b70b31fd791d0ee909c7e70c8f8",
		PNGSHA:       "0b0a97fffd88c3f88dce0b1c4840a5b3af6db4606fa7813906cd7f8471b93f5d",
		PromptTokens: 87, ImageTokens: 70, PrefillChunks: 1,
		TokenSHABaselineCPU:   "7f40251c162a03d94cfed4a6ff2b7eae9b621137cd2cac61b7423f20ca060ff4",
		TokenSHABaselineCUDA:  "7f40251c162a03d94cfed4a6ff2b7eae9b621137cd2cac61b7423f20ca060ff4",
		TokenSHACandidateCPU:  "7f40251c162a03d94cfed4a6ff2b7eae9b621137cd2cac61b7423f20ca060ff4",
		TokenSHACandidateCUDA: "7f40251c162a03d94cfed4a6ff2b7eae9b621137cd2cac61b7423f20ca060ff4",
	},
	{
		Name: "stripes_96x64_seed20261236", Kind: "stripes", Seed: 20261236,
		Width: 96, Height: 64, Prompt: detailedPrompt, MaxNewTokens: 256, ExpectedPrefillChunks: 1,
		RawSHA:       "8440c066c13fa9a3f27cee8267b4756d55114207537dcf9cccfbae7fa8df3fba",
		PNGSHA:       "eaf3da6212be01d4696e8f6a2dba8d1cfd429dd033ac91e626ff179ca1f088f0",
		PromptTokens: 99, ImageTokens: 70, PrefillChunks: 1,
		TokenSHABaselineCPU:   "675f6d5035a6a9de15c60e0f71bfe4d9c6863f54a89944e7ec9dca4d30a7fd8c",
		TokenSHABaselineCUDA:  "675f6d5035a6a9de15c60e0f71bfe4d9c6863f54a89944e7ec9dca4d30a7fd8c",
		TokenSHACandidateCPU:  "6015ce22eebffb6c5a22c634d4ed98b0ef1fe375d55f23b4b0dc30aaa864f7a0",
		TokenSHACandidateCUDA: "4168917d316d8d57e7785bd36e41cbddf1d8cd562d3ad58a3f9514d410ac50b3",
	},
	{
		Name: "blocks_96x64_seed20261237", Kind: "blocks", Seed: 20261237,
		Width: 96, Height: 64, Prompt: "Count the colored blocks.", MaxNewTokens: 256, ExpectedPrefillChunks: 1,
		RawSHA:       "631282e1e1b8d1ffe5d79fac01866ffef3058d2c5c5d8c23ac2807c9bc647f86",
		PNGSHA:       "987c1a2eed8e40acdf9b9cdda7d00c0985d6cb6afcda504f21fc50c08374567e",
		PromptTokens: 85, ImageTokens: 70, PrefillChunks: 1,
		TokenSHABaselineCPU:   "3b18ab963eff6997b84e89433c7dcfac3ee359fcfb98e8eacbcebbbfabf21f04",
		TokenSHABaselineCUDA:  "3b18ab963eff6997b84e89433c7dcfac3ee359fcfb98e8eacbcebbbfabf21f04",
		TokenSHACandidateCPU:  "3b18ab963eff6997b84e89433c7dcfac3ee359fcfb98e8eacbcebbbfabf21f04",
		TokenSHACandidateCUDA: "3b18ab963eff6997b84e89433c7dcfac3ee359fcfb98e8eacbcebbbfabf21f04",
	},
	{
		Name: "longprompt_96x64_chunk256", Kind: "embedded_phase34_fixture_long_prompt", Seed: 20261234,
		Width: 96, Height: 64, Prompt: longPrompt, MaxNewTokens: 16, ExpectedPrefillChunks: 2,
		RawSHA:       "68610c152ba70d29e1dae1e9ac192f191612870d31cbb97e81fa226b35112bbc",
		PNGSHA:       "c5d4fa12c6cbdd8d6b005c2d1cce889ff589decfe3979760a34de2c5106beb3e",
		PromptTokens: 297, ImageTokens: 70, PrefillChunks: 2,
		TokenSHABaselineCPU:   "9aec86ccbb1733a63aa5e797ebf43b8f95b3616cf2148d06b7266b710c27d7bf",
		TokenSHABaselineCUDA:  "9aec86ccbb1733a63aa5e797ebf43b8f95b3616cf2148d06b7266b710c27d7bf",
		TokenSHACandidateCPU:  "ab892fb1ee669ece9596b75d1f6da296fba82ce529be0adfdcac839d50d3f9ec",
		TokenSHACandidateCUDA: "ab892fb1ee669ece9596b75d1f6da296fba82ce529be0adfdcac839d50d3f9ec",
	},
}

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
	reportPath := flag.String("report", defaultReportPath, "frozen Phase 44 long-decode/chunked-prefill report path")
	expectedSHA := flag.String("expected-sha256", "", "expected report SHA-256 (optional but recommended)")
	manifestPath := flag.String("manifest", "", "published Qwen3-VL-4B manifest path (optional)")
	expectedManifestSHA := flag.String("expected-manifest-sha256", "", "expected manifest SHA-256 (requires -manifest)")
	flag.Parse()
	if err := run(*reportPath, *expectedSHA, *manifestPath, *expectedManifestSHA); err != nil {
		fmt.Fprintf(os.Stderr, "qwen3vl4bqdqlongchunkcheck: %v\n", err)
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
	fmt.Printf("OK schema=%s report_sha256=%s bytes=%d variant=%s candidate_manifest_sha256=%s max_new_tokens=%d repeat=%d fixtures=%d gate_all_passed=%v recommended=%v adopted=%v\n",
		rep.Schema, sha, len(raw), rep.CandidateVariant, rep.CandidateManifestSHA256, rep.MaxNewTokens, rep.RepeatPerProvider,
		len(rep.Fixtures), rep.Gate.AllPassed, rep.Gate.RecommendedForAdoption, rep.Adopted)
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
		return fmt.Errorf("method=%q want frozen Phase 44 method", r.Method)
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
	if len(r.Fixtures) != len(expectedFixtures) {
		return fmt.Errorf("fixtures count=%d want %d", len(r.Fixtures), len(expectedFixtures))
	}
	for i, want := range expectedFixtures {
		f := r.Fixtures[i]
		if f.Name != want.Name || f.Kind != want.Kind || f.Seed != want.Seed ||
			f.Width != want.Width || f.Height != want.Height || f.Prompt != want.Prompt ||
			f.MaxNewTokens != want.MaxNewTokens || f.ExpectedPrefillChunks != want.ExpectedPrefillChunks ||
			f.ImageRawRGBSHA256 != want.RawSHA || f.FixturePNGSHA256 != want.PNGSHA {
			return fmt.Errorf("fixture[%d] metadata mismatch: %+v", i, f)
		}
	}
	if r.MaxNewTokens != 256 || r.Fixtures[0].MaxNewTokens != 256 ||
		r.Fixtures[1].MaxNewTokens != 256 || r.Fixtures[2].MaxNewTokens != 256 ||
		r.Fixtures[3].MaxNewTokens != 256 || r.Fixtures[4].MaxNewTokens != 16 {
		return fmt.Errorf("max_new_tokens=%d fixture caps mismatch want global 256 and per-fixture 256/256/256/256/16", r.MaxNewTokens)
	}
	if r.PrefillChunkTokens != 256 || r.MultiFixture.PrefillChunkTokens != 256 {
		return fmt.Errorf("prefill_chunk_tokens=%d/%d want 256", r.PrefillChunkTokens, r.MultiFixture.PrefillChunkTokens)
	}
	if r.RepeatPerProvider != 1 {
		return fmt.Errorf("repeat_per_provider=%d want 1", r.RepeatPerProvider)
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
	if err := validateTokens(baseCPU, baseCUDA, candCPU, candCUDA); err != nil {
		return err
	}
	if err := validateComparisons(baseCPU, baseCUDA, candCPU, candCUDA); err != nil {
		return err
	}
	if err := validateBenchmarks(baseCPU, baseCUDA, candCPU, candCUDA); err != nil {
		return err
	}
	summary := recomputeSummary(baseCPU, baseCUDA, candCPU, candCUDA)
	if !reflect.DeepEqual(r.MultiFixture, summary) {
		return errors.New("multi_fixture summary does not match recomputed fixture/provider outcomes")
	}
	if !summary.AllBaselineCrossProviderMatch || !summary.CanonicalFrozenPrefixPreserved ||
		!summary.AllFixturesValidTermination || summary.LongDecodeFixtures < 2 ||
		!summary.TimingBenchmarkObservationOnly || summary.FixtureCount != 5 ||
		summary.PrefillChunkTokens != 256 || summary.ChunkedPrefillFixtures != 1 || !summary.AllObservedPrefillChunksMatchExpected {
		return fmt.Errorf("multi_fixture summary structural/oracle invariants failed (5 fixtures, valid termination, >=2 full 256-token fixtures, chunk match, baseline cross-provider control): %+v", summary)
	}
	rs := recomputeRepeatStability(baseCPU, baseCUDA, candCPU, candCUDA)
	if !reflect.DeepEqual(r.RepeatStability, rs) {
		return errors.New("repeat_stability does not match recomputed canonical benchmarks")
	}
	if rs.Fixture != canonicalName || rs.AdditionalRepeat != 1 || !rs.AllRepeatedRunsTokenIdentical ||
		!rs.BaselineCPUTokensIdentical || !rs.BaselineCUDATokensIdentical ||
		!rs.CandidateCPUTokensIdentical || !rs.CandidateCUDATokensIdentical {
		return fmt.Errorf("repeat_stability requires all four canonical providers repeat=1 token-identical: %+v", rs)
	}
	if err := validateGate(r.Gate, r.PriorEvidence, summary, rs); err != nil {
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
		return fmt.Errorf("prior frozen Phase 40 report digests/schemas mismatch: %+v", p)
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
	if p.Phase41ReportSHA256 != phase41ReportSHA || p.Phase41ReportBytes != phase41ReportLen ||
		p.Phase41Schema != "m41-qwen3vl-4b-qdq-longdecode-report-v1" ||
		p.Phase41GateVersion != priorGateVersion ||
		p.Phase41GatePassedCount != 11 || p.Phase41GateTotalCount != 11 ||
		!p.Phase41GateAllPassed || !p.Phase41GateRecommended || p.Phase41GateAdopted ||
		p.Phase41MaxNewTokens != 64 || p.Phase41GeneratedTokens != 64 ||
		p.Phase41CanonicalTokenSHA256 != phase41TokenSHA {
		return fmt.Errorf("prior Phase 41 long-decode evidence mismatch: %+v", p)
	}
	if p.Phase42ReportSHA256 != phase42ReportSHA || p.Phase42ReportBytes != phase42ReportLen ||
		p.Phase42Schema != "m42-qwen3vl-4b-qdq-multifixture-stability-report-v1" ||
		p.Phase42GateVersion != "m42-qdq-int8-gate-v2-draft" ||
		p.Phase42GatePassedCount != 16 || p.Phase42GateTotalCount != 16 ||
		!p.Phase42GateAllPassed || !p.Phase42GateRecommended || p.Phase42GateAdopted ||
		p.Phase42FixtureCount != 4 || p.Phase42MaxNewTokens != 64 ||
		p.Phase42RepeatPerProvider != 2 || p.Phase42LongDecodeFixtures != 2 {
		return fmt.Errorf("prior Phase 42 multi-fixture evidence mismatch: %+v", p)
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
	if o.Execution == nil {
		return fmt.Errorf("%s execution missing", label)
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
	if len(o.Cases) != len(expectedFixtures) {
		return fmt.Errorf("%s cases count=%d want %d", label, len(o.Cases), len(expectedFixtures))
	}
	for i := range expectedFixtures {
		want := expectedFixtures[i]
		c := o.Cases[i]
		if c.Name != want.Name || c.MaxNewTokens != want.MaxNewTokens || c.PromptTokens != want.PromptTokens ||
			c.ImageTokens != want.ImageTokens || c.ImageTokens != 70 || c.PrefillChunks != want.PrefillChunks {
			return fmt.Errorf("%s case[%d] metadata mismatch: %+v", label, i, c)
		}
		if len(c.Tokens) == 0 || c.GeneratedTokens != len(c.Tokens) || c.GeneratedTokens > want.MaxNewTokens {
			return fmt.Errorf("%s case[%d] generated/token length mismatch: generated=%d len=%d cap=%d", label, i, c.GeneratedTokens, len(c.Tokens), want.MaxNewTokens)
		}
		if c.GeneratedTokens == want.MaxNewTokens && c.FinishReason != "max_new_tokens" {
			return fmt.Errorf("%s case[%d] finish_reason=%q want max_new_tokens for %d generated tokens", label, i, c.FinishReason, want.MaxNewTokens)
		}
		if c.GeneratedTokens < want.MaxNewTokens && c.FinishReason != "stop" {
			return fmt.Errorf("%s case[%d] finish_reason=%q want stop for early stop (%d tokens)", label, i, c.FinishReason, c.GeneratedTokens)
		}
		if c.PrefillChunks != want.ExpectedPrefillChunks || c.PrefillChunks < 1 || !(c.PrefillDurationMS > 0) || !(c.DecodeDurationMS > 0) || !(c.WallSeconds > 0) ||
			math.IsNaN(c.PrefillDurationMS) || math.IsNaN(c.DecodeDurationMS) || math.IsNaN(c.WallSeconds) {
			return fmt.Errorf("%s case[%d] timings invalid: prefill=%v decode=%v wall=%v", label, i, c.PrefillDurationMS, c.DecodeDurationMS, c.WallSeconds)
		}
		wantTPS := round6(float64(c.GeneratedTokens) / (c.DecodeDurationMS / 1000.0))
		if math.Abs(c.DecodeTokensPerSecond-wantTPS) > 1e-4 || c.DecodeTokensPerSecond <= 0 {
			return fmt.Errorf("%s case[%d] decode_tokens_per_second=%v want %v", label, i, c.DecodeTokensPerSecond, wantTPS)
		}
	}
	if !hasPrefix(o.Cases[0].Tokens, []int{1986, 2168, 7952}) {
		return fmt.Errorf("%s canonical case tokens do not start with frozen prefix [1986 2168 7952]", label)
	}
	return nil
}

func validateTokens(baseCPU, baseCUDA, candCPU, candCUDA *providerOutcome) error {
	outcomes := []struct {
		label string
		o     *providerOutcome
		pick  func(fixtureExpectation) string
	}{
		{"baseline_cpu", baseCPU, func(f fixtureExpectation) string { return f.TokenSHABaselineCPU }},
		{"baseline_cuda", baseCUDA, func(f fixtureExpectation) string { return f.TokenSHABaselineCUDA }},
		{"candidate_cpu", candCPU, func(f fixtureExpectation) string { return f.TokenSHACandidateCPU }},
		{"candidate_cuda", candCUDA, func(f fixtureExpectation) string { return f.TokenSHACandidateCUDA }},
	}
	for _, item := range outcomes {
		for i, fx := range expectedFixtures {
			raw, err := json.Marshal(item.o.Cases[i].Tokens)
			if err != nil {
				return fmt.Errorf("%s fixture %s token marshal: %w", item.label, fx.Name, err)
			}
			got := sha256Hex(raw)
			if got != item.pick(fx) {
				return fmt.Errorf("%s fixture %s token sequence sha256=%s want %s (len=%d)", item.label, fx.Name, got, item.pick(fx), len(item.o.Cases[i].Tokens))
			}
		}
	}
	return nil
}

func validateComparisons(baseCPU, baseCUDA, candCPU, candCUDA *providerOutcome) error {
	if len(baseCPU.Comparisons) != 0 || len(baseCUDA.Comparisons) != 0 {
		return errors.New("baseline outcomes must not carry candidate comparisons")
	}
	for _, item := range []struct {
		label string
		base  *providerOutcome
		o     *providerOutcome
	}{
		{"candidate_cpu", baseCPU, candCPU}, {"candidate_cuda", baseCUDA, candCUDA},
	} {
		want := make([]caseComparison, 0, len(expectedFixtures))
		for i := range expectedFixtures {
			b, c := item.base.Cases[i], item.o.Cases[i]
			want = append(want, caseComparison{
				Name: b.Name, MaxNewTokens: b.MaxNewTokens,
				BaselineTokens:      append([]int(nil), b.Tokens...),
				CandidateTokens:     append([]int(nil), c.Tokens...),
				ExactMatch:          equalInts(b.Tokens, c.Tokens),
				MatchedPrefixTokens: matchedPrefix(b.Tokens, c.Tokens),
				FirstMismatchIndex:  firstMismatch(b.Tokens, c.Tokens),
			})
		}
		if !reflect.DeepEqual(item.o.Comparisons, want) {
			return fmt.Errorf("%s comparisons do not match same-provider baseline/candidate token sequences", item.label)
		}
	}
	return nil
}

func validateBenchmarks(baseCPU, baseCUDA, candCPU, candCUDA *providerOutcome) error {
	for _, item := range []struct {
		label string
		o     *providerOutcome
	}{
		{"baseline_cpu", baseCPU}, {"baseline_cuda", baseCUDA},
		{"candidate_cpu", candCPU}, {"candidate_cuda", candCUDA},
	} {
		b := item.o.Benchmark
		if b == nil {
			return fmt.Errorf("%s benchmark missing", item.label)
		}
		if b.Repeat != 1 || len(b.Runs) != 1 || !b.TokensIdenticalToCanonicalCase || !b.TimingObservationOnly {
			return fmt.Errorf("%s benchmark metadata mismatch: %+v", item.label, b)
		}
		for j, run := range b.Runs {
			if !equalInts(run.Tokens, item.o.Cases[0].Tokens) {
				return fmt.Errorf("%s benchmark run[%d] tokens differ from canonical case", item.label, j)
			}
			if !(run.WallSeconds > 0) || !(run.PrefillDurationMS > 0) || !(run.DecodeDurationMS > 0) ||
				math.IsNaN(run.WallSeconds) || math.IsNaN(run.PrefillDurationMS) || math.IsNaN(run.DecodeDurationMS) {
				return fmt.Errorf("%s benchmark run[%d] timing invalid", item.label, j)
			}
			wantTPS := round6(float64(len(run.Tokens)) / (run.DecodeDurationMS / 1000.0))
			if math.Abs(run.DecodeTokensPerSecond-wantTPS) > 1e-4 || run.DecodeTokensPerSecond <= 0 {
				return fmt.Errorf("%s benchmark run[%d] decode_tokens_per_second=%v want %v", item.label, j, run.DecodeTokensPerSecond, wantTPS)
			}
		}
		wall, pre, dec, tps := make([]float64, len(b.Runs)), make([]float64, len(b.Runs)), make([]float64, len(b.Runs)), make([]float64, len(b.Runs))
		for j, run := range b.Runs {
			wall[j], pre[j], dec[j], tps[j] = run.WallSeconds, run.PrefillDurationMS, run.DecodeDurationMS, run.DecodeTokensPerSecond
		}
		wantMed := func(v []float64) float64 { return round6(v[0]) }
		lo := func(v []float64) float64 { return v[0] }
		hi := func(v []float64) float64 { return v[0] }
		if b.MedianWallSeconds != wantMed(wall) || b.MinWallSeconds != lo(wall) || b.MaxWallSeconds != hi(wall) ||
			b.MedianPrefillDurationMS != wantMed(pre) || b.MinPrefillDurationMS != lo(pre) || b.MaxPrefillDurationMS != hi(pre) ||
			b.MedianDecodeDurationMS != wantMed(dec) || b.MinDecodeDurationMS != lo(dec) || b.MaxDecodeDurationMS != hi(dec) ||
			b.MedianDecodeTokensPerSecond != wantMed(tps) || b.MinDecodeTokensPerSecond != lo(tps) || b.MaxDecodeTokensPerSecond != hi(tps) {
			return fmt.Errorf("%s benchmark summary does not match repeated runs", item.label)
		}
	}
	return nil
}

func recomputeSummary(baseCPU, baseCUDA, candCPU, candCUDA *providerOutcome) multiFixtureSummary {
	s := multiFixtureSummary{
		FixtureCount: len(expectedFixtures), PrefillChunkTokens: 256,
		AllObservedPrefillChunksMatchExpected: true,
		AllCPUBaselineCandidateExact:          true,
		AllCUDABaselineCandidateExact:         true, AllCandidateCrossProviderMatch: true,
		AllBaselineCrossProviderMatch: true, CanonicalFrozenPrefixPreserved: true,
		AllFixturesValidTermination: true, TimingBenchmarkObservationOnly: true,
	}
	for i := range expectedFixtures {
		bCPU, bCUDA := &baseCPU.Cases[i], &baseCUDA.Cases[i]
		cCPU, cCUDA := &candCPU.Cases[i], &candCUDA.Cases[i]
		fs := fixtureSummary{
			Name:                   onnxFixtureName(expectedFixtures[i].Name),
			TokenSHA256BaselineCPU: tokenSequenceSHA(bCPU.Tokens), TokenSHA256BaselineCUDA: tokenSequenceSHA(bCUDA.Tokens),
			TokenSHA256CandidateCPU: tokenSequenceSHA(cCPU.Tokens), TokenSHA256CandidateCUDA: tokenSequenceSHA(cCUDA.Tokens),
			CPUBaselineCandidateExact:  len(bCPU.Tokens) > 0 && equalInts(bCPU.Tokens, cCPU.Tokens),
			CUDABaselineCandidateExact: len(bCUDA.Tokens) > 0 && equalInts(bCUDA.Tokens, cCUDA.Tokens),
			CandidateCPUCUDAMatch:      len(cCPU.Tokens) > 0 && equalInts(cCPU.Tokens, cCUDA.Tokens),
			BaselineCPUCUDAMatch:       len(bCPU.Tokens) > 0 && equalInts(bCPU.Tokens, bCUDA.Tokens),
			CPUMatchedPrefixTokens:     matchedPrefix(bCPU.Tokens, cCPU.Tokens), CPUFirstMismatchIndex: firstMismatch(bCPU.Tokens, cCPU.Tokens),
			CUDAMatchedPrefixTokens: matchedPrefix(bCUDA.Tokens, cCUDA.Tokens), CUDAFirstMismatchIndex: firstMismatch(bCUDA.Tokens, cCUDA.Tokens),
			BaselineCPUGeneratedTokens: bCPU.GeneratedTokens, BaselineCUDAGeneratedTokens: bCUDA.GeneratedTokens,
			CandidateCPUGeneratedTokens: cCPU.GeneratedTokens, CandidateCUDAGeneratedTokens: cCUDA.GeneratedTokens,
			BaselineCPUFinishReason: bCPU.FinishReason, BaselineCUDAFinishReason: bCUDA.FinishReason,
			CandidateCPUFinishReason: cCPU.FinishReason, CandidateCUDAFinishReason: cCUDA.FinishReason,
		}
		s.Fixtures = append(s.Fixtures, fs)
		chunkOK := func(c *caseOutcome) bool {
			return c.PrefillChunks == expectedFixtures[i].ExpectedPrefillChunks
		}
		s.AllObservedPrefillChunksMatchExpected = s.AllObservedPrefillChunksMatchExpected && chunkOK(bCPU) && chunkOK(bCUDA) && chunkOK(cCPU) && chunkOK(cCUDA)
		if expectedFixtures[i].ExpectedPrefillChunks > 1 && chunkOK(bCPU) && chunkOK(bCUDA) && chunkOK(cCPU) && chunkOK(cCUDA) {
			s.ChunkedPrefillFixtures++
		}
		s.AllCPUBaselineCandidateExact = s.AllCPUBaselineCandidateExact && fs.CPUBaselineCandidateExact
		s.AllCUDABaselineCandidateExact = s.AllCUDABaselineCandidateExact && fs.CUDABaselineCandidateExact
		s.AllCandidateCrossProviderMatch = s.AllCandidateCrossProviderMatch && fs.CandidateCPUCUDAMatch
		s.AllBaselineCrossProviderMatch = s.AllBaselineCrossProviderMatch && fs.BaselineCPUCUDAMatch
		full := func(c *caseOutcome) bool {
			return c.GeneratedTokens == expectedFixtures[i].MaxNewTokens && c.GeneratedTokens == len(c.Tokens) && c.FinishReason == "max_new_tokens"
		}
		validTermination := func(c *caseOutcome) bool {
			if c.GeneratedTokens <= 0 || c.GeneratedTokens > expectedFixtures[i].MaxNewTokens || c.GeneratedTokens != len(c.Tokens) {
				return false
			}
			if c.GeneratedTokens == expectedFixtures[i].MaxNewTokens {
				return c.FinishReason == "max_new_tokens"
			}
			return c.FinishReason == "stop"
		}
		if expectedFixtures[i].MaxNewTokens == 256 && full(bCPU) && full(bCUDA) && full(cCPU) && full(cCUDA) {
			s.LongDecodeFixtures++
		}
		s.AllFixturesValidTermination = s.AllFixturesValidTermination && validTermination(bCPU) && validTermination(bCUDA) && validTermination(cCPU) && validTermination(cCUDA)
		if i == 0 {
			frozen := []int{1986, 2168, 7952}
			s.CanonicalFrozenPrefixPreserved = hasPrefix(bCPU.Tokens, frozen) && hasPrefix(bCUDA.Tokens, frozen) &&
				hasPrefix(cCPU.Tokens, frozen) && hasPrefix(cCUDA.Tokens, frozen)
		}
	}
	return s
}

func onnxFixtureName(s string) string { return s }

func recomputeRepeatStability(baseCPU, baseCUDA, candCPU, candCUDA *providerOutcome) repeatStability {
	ok := func(o *providerOutcome) bool {
		if o == nil || o.Status != "passed" || o.Benchmark == nil || len(o.Cases) == 0 {
			return false
		}
		b := o.Benchmark
		if b.Repeat != 1 || len(b.Runs) != 1 || !b.TokensIdenticalToCanonicalCase || !b.TimingObservationOnly {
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
		Fixture: canonicalName, AdditionalRepeat: 1,
		BaselineCPUTokensIdentical: ok(baseCPU), BaselineCUDATokensIdentical: ok(baseCUDA),
		CandidateCPUTokensIdentical: ok(candCPU), CandidateCUDATokensIdentical: ok(candCUDA),
	}
	r.AllRepeatedRunsTokenIdentical = r.BaselineCPUTokensIdentical && r.BaselineCUDATokensIdentical &&
		r.CandidateCPUTokensIdentical && r.CandidateCUDATokensIdentical
	return r
}

func validateGate(g gateResult, p priorEvidence, s multiFixtureSummary, r repeatStability) error {
	if g.GateVersion != gateVersion || !g.Draft || g.Signed || g.Adopted || g.AdoptionStatus != adoptionStatus || g.RecommendationIsBinding {
		return fmt.Errorf("gate version/draft/signed/adopted/status/binding mismatch: %+v", g)
	}
	wantCriteria := expectedCriteria(p, s, r)
	if !reflect.DeepEqual(g.Criteria, wantCriteria) {
		return errors.New("gate criteria do not match recomputed draft gate v3 expectations")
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

func expectedCriteria(p priorEvidence, s multiFixtureSummary, r repeatStability) []gateCriterion {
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
	add("prior_logits_top1_agreement", "Phase 40 frozen logits top1 agreement across 12 teacher-forced forwards", ">= 0.90", fmt.Sprintf("%.6f", p.LogitsTop1Agreement), p.LogitsTop1Agreement >= 0.90)
	add("prior_logits_min_cosine", "Phase 40 frozen logits min cosine", ">= 0.99", fmt.Sprintf("%.6f", p.LogitsMinCosine), p.LogitsMinCosine >= 0.99)
	add("prior_hidden_max_abs", "Phase 40 frozen hidden max absolute error", "<= 16.0", fmt.Sprintf("%.6f", p.HiddenMaxAbs), p.HiddenMaxAbs <= 16.0)
	add("prior_runtime_candidate_cpu", "Phase 40 frozen runtime candidate CPU status and exact fixtures", "passed and 5/5 exact", fmt.Sprintf("%s %d/%d", p.RuntimeCandidateCPUStatus, p.RuntimeCandidateCPUExact, p.RuntimeCandidateFixtureCnt), p.RuntimeCandidateCPUStatus == "passed" && p.RuntimeCandidateCPUExact == 5 && p.RuntimeCandidateFixtureCnt == 5)
	add("prior_runtime_candidate_cuda", "Phase 40 frozen runtime candidate strict CUDA status and exact fixtures", "strict_ep=true, passed and 5/5 exact", fmt.Sprintf("%s %d/%d strict=%v", p.RuntimeCandidateCUDAStatus, p.RuntimeCandidateCUDAExact, p.RuntimeCandidateFixtureCnt, p.RuntimeCandidateStrictCUDA), p.RuntimeCandidateCUDAStatus == "passed" && p.RuntimeCandidateCUDAExact == 5 && p.RuntimeCandidateFixtureCnt == 5 && p.RuntimeCandidateStrictCUDA)
	add("prior_phase41_longdecode", "Phase 41 frozen canonical 64-token long-decode parity gate", "draft all_passed=true recommended=true adopted=false 64-token exact", fmt.Sprintf("all_passed=%v recommended=%v adopted=%v generated=%d token_sha256=%s", p.Phase41GateAllPassed, p.Phase41GateRecommended, p.Phase41GateAdopted, p.Phase41GeneratedTokens, p.Phase41CanonicalTokenSHA256), p.Phase41GateAllPassed && p.Phase41GateRecommended && !p.Phase41GateAdopted && p.Phase41GatePassedCount == 11 && p.Phase41GateTotalCount == 11 && p.Phase41MaxNewTokens == 64 && p.Phase41GeneratedTokens == 64 && p.Phase41CanonicalTokenSHA256 == phase41TokenSHA)
	add("prior_phase42_multifixture", "Phase 42 frozen four-fixture 64-token multi-fixture parity gate", "draft all_passed=true recommended=true adopted=false 4 fixtures 64-token exact", fmt.Sprintf("all_passed=%v recommended=%v adopted=%v fixtures=%d max_new=%d repeat=%d long_decode=%d", p.Phase42GateAllPassed, p.Phase42GateRecommended, p.Phase42GateAdopted, p.Phase42FixtureCount, p.Phase42MaxNewTokens, p.Phase42RepeatPerProvider, p.Phase42LongDecodeFixtures), p.Phase42GateAllPassed && p.Phase42GateRecommended && !p.Phase42GateAdopted && p.Phase42GatePassedCount == 16 && p.Phase42GateTotalCount == 16 && p.Phase42FixtureCount == 4 && p.Phase42MaxNewTokens == 64 && p.Phase42RepeatPerProvider == 2 && p.Phase42LongDecodeFixtures == 2)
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
	return c
}

func validateLimitations(ls []string) error {
	if len(ls) != 6 {
		return fmt.Errorf("limitations count=%d want 6", len(ls))
	}
	joined := strings.Join(ls, " ")
	for _, needle := range []string{
		"temporary Phase 40 static QDQ", "PrefillChunkTokens=256", "max_new_tokens=256", "2-chunk prefill",
		"not assumed to pass", "cold session", "unsigned by the owner", "CPU-only execution providers", "load_failed/run_failed",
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

func tokenSequenceSHA(tokens []int) string {
	raw, err := json.Marshal(tokens)
	if err != nil {
		return ""
	}
	return sha256Hex(raw)
}
