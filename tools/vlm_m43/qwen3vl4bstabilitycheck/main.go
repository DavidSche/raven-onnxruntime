// Command qwen3vl4bstabilitycheck validates the frozen Phase 43 Qwen3-VL-4B
// FP16 stability/tail-latency observation report in pure Go and optionally
// binds it to the unchanged published Phase 35 FP16 manifest.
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
	"sort"
	"strings"
	"time"
)

const (
	defaultReportPath = "tools/vlm_m43/out/stability-report-fp16.json"
	reportSchema      = "m43-qwen3vl-4b-fp16-stability-report-v1"
	reportType        = "vlm_m43_qwen3vl_4b_fp16_tail_latency_long_output_and_resolution_stability"
	method            = "live_go_runtime_windows_x64_cuda12_strict_ep_and_cpu_fp16; canonical_96x64_greedy_tail_latency_max_new_16_warmup_1_repeats_9_per_provider; canonical_long_output_max_new_128_one_run_per_provider; three_resolution_single_image_parity_max_new_3; same_engine_cuda_two_call_serialization_probe; whole_device_nvidia_smi_memory_polling_100ms; observation_only_draft_evidence_gate"

	sourceManifestSHA256 = "5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782"
	sourceManifestBytes  = 14984
	modelFamily          = "qwen3-vl"
	modelRevision        = "Qwen/Qwen3-VL-4B-Instruct@ebb281ec70b05090aa6165b016eac8ec08e71b17"
	weightsSHA256        = "0b6fede7f8ae1facb47bac46b1e1e68189aa9a5dacce38a6ce12ddf0966d3209"
	graphContract        = "3"
	thresholdVersion     = "m4-fp16-thresholds-v2"
	gateVersion          = "m43-fp16-stability-evidence-gate-v1-draft"
	adoptionStatus       = "not_adopted_observation_and_partial_coverage_pending_owner_review"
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

	canonicalName        = "small_96x64"
	canonicalPrompt      = "What is in this image?"
	canonicalRawSHA256   = "68610c152ba70d29e1dae1e9ac192f191612870d31cbb97e81fa226b35112bbc"
	canonicalPNGSHA256   = "c5d4fa12c6cbdd8d6b005c2d1cce889ff589decfe3979760a34de2c5106beb3e"
	canonicalPromptToks  = 86
	canonicalImageToks   = 70
	canonicalPrefillChnk = 1

	tailMaxNewTokens = 16
	tailWarmupRuns   = 1
	tailRepeats      = 9
	longMaxNewTokens = 128
	resMaxNewTokens  = 3
	serialCalls      = 2
	serialMaxNew     = 3
	memoryPollMS     = 100
)

var frozenCanonicalTokens = []int{1986, 2168, 7952}

// Locked after the first complete live run; empty means the checker was built
// before the frozen report was finalized and must not be used for sign-off.
var (
	expectedTailTokenSHA       = "ce4b05440cb99b05a9a26ecbeaec42c95b9850d4ec183817f46fc619ff3d1193"
	expectedLongTokenSHA       = "4a5e7ece195b39283f8d276f145258ec205cc6039a41c460639e26ca4042db58"
	expectedResolutionTokenSHA = [3]string{"4d15e9e5f81a3478ef7d2f8059cfbf002014f9737858bb40b640501633ae7339", "8bab5fe8823b31f22ae65b352d5662f55a8abe8db2a26aff9fcaba46eff79407", "748bc894019b4b1c08886916347c0f0851902bc29ba4cf8d06c5c0ba2e9aef5a"}
	expectedPromptTokens       = [3]int{86, 85, 96}
	expectedImageTokens        = [3]int{70, 70, 80}
	expectedPrefillChunks      = [3]int{1, 1, 1}
)

type hostInfo struct {
	OS                string `json:"os"`
	Arch              string `json:"arch"`
	LogicalCPUs       int    `json:"logical_cpus"`
	GoVersion         string `json:"go_version"`
	GPUName           string `json:"gpu_name"`
	GPUTotalMemoryMiB int    `json:"gpu_total_memory_mib"`
	GPUDriverVersion  string `json:"gpu_driver_version"`
}

type modelInfo struct {
	ModelFamily          string `json:"model_family"`
	ModelRevision        string `json:"model_revision"`
	WeightsSHA256        string `json:"weights_sha256"`
	Variant              string `json:"variant"`
	Precision            string `json:"precision"`
	GraphContractVersion string `json:"graph_contract_version"`
	ThresholdVersion     string `json:"threshold_version"`
	SourceManifestSHA256 string `json:"source_manifest_sha256"`
	SourceManifestBytes  int64  `json:"source_manifest_bytes"`
}

type fixtureInfo struct {
	Name              string `json:"name"`
	Kind              string `json:"kind"`
	Seed              int64  `json:"seed"`
	Width             int    `json:"width"`
	Height            int    `json:"height"`
	Prompt            string `json:"prompt"`
	ImageRawRGBSHA256 string `json:"image_raw_rgb_sha256"`
	FixturePNGSHA256  string `json:"fixture_png_sha256"`
	PromptTokens      int    `json:"prompt_tokens"`
	ImageTokens       int    `json:"image_tokens"`
	PrefillChunks     int    `json:"prefill_chunks"`
	FrozenTokens      []int  `json:"frozen_tokens"`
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

type validationInfo struct {
	MaxNewTokens          int     `json:"max_new_tokens"`
	Tokens                []int   `json:"tokens"`
	TokensSHA256          string  `json:"tokens_sha256"`
	FrozenTokensExact     bool    `json:"frozen_tokens_exact"`
	PromptTokens          int     `json:"prompt_tokens"`
	ImageTokens           int     `json:"image_tokens"`
	GeneratedTokens       int     `json:"generated_tokens"`
	PrefillChunks         int     `json:"prefill_chunks"`
	FinishReason          string  `json:"finish_reason"`
	PrefillDurationMS     float64 `json:"prefill_duration_ms"`
	DecodeDurationMS      float64 `json:"decode_duration_ms"`
	WallSeconds           float64 `json:"wall_seconds"`
	DecodeTokensPerSecond float64 `json:"decode_tokens_per_second"`
	Pass                  bool    `json:"pass"`
}

type percentiles struct {
	P50  float64 `json:"p50"`
	P90  float64 `json:"p90"`
	P99  float64 `json:"p99"`
	Min  float64 `json:"min"`
	Max  float64 `json:"max"`
	Mean float64 `json:"mean"`
}

type tailRun struct {
	Index                      int     `json:"index"`
	TokensSHA256               string  `json:"tokens_sha256"`
	TokensIdenticalToCanonical bool    `json:"tokens_identical_to_canonical"`
	WallMilliseconds           float64 `json:"wall_milliseconds"`
	PrefillMilliseconds        float64 `json:"prefill_milliseconds"`
	DecodeMilliseconds         float64 `json:"decode_milliseconds"`
	DecodeTokensPerSecond      float64 `json:"decode_tokens_per_second"`
}

type tailLatency struct {
	MaxNewTokens             int         `json:"max_new_tokens"`
	WarmupRuns               int         `json:"warmup_runs"`
	WarmupTokensIdentical    bool        `json:"warmup_tokens_identical_to_canonical"`
	Repeats                  int         `json:"repeats"`
	CanonicalTokens          []int       `json:"canonical_tokens"`
	CanonicalTokensSHA256    string      `json:"canonical_tokens_sha256"`
	AllRunsTokenIdentical    bool        `json:"all_runs_token_identical"`
	CanonicalPrefixPreserved bool        `json:"canonical_prefix_preserved"`
	WallMilliseconds         percentiles `json:"wall_milliseconds"`
	PrefillMilliseconds      percentiles `json:"prefill_milliseconds"`
	DecodeMilliseconds       percentiles `json:"decode_milliseconds"`
	DecodeTokensPerSecond    percentiles `json:"decode_tokens_per_second"`
	Runs                     []tailRun   `json:"runs"`
	Pass                     bool        `json:"pass"`
}

type longOutput struct {
	MaxNewTokens          int     `json:"max_new_tokens"`
	Tokens                []int   `json:"tokens"`
	TokensSHA256          string  `json:"tokens_sha256"`
	GeneratedTokens       int     `json:"generated_tokens"`
	PromptTokens          int     `json:"prompt_tokens"`
	ImageTokens           int     `json:"image_tokens"`
	PrefillChunks         int     `json:"prefill_chunks"`
	FinishReason          string  `json:"finish_reason"`
	PrefillDurationMS     float64 `json:"prefill_duration_ms"`
	DecodeDurationMS      float64 `json:"decode_duration_ms"`
	WallSeconds           float64 `json:"wall_seconds"`
	DecodeTokensPerSecond float64 `json:"decode_tokens_per_second"`
	CanonicalPrefixMatch  bool    `json:"canonical_prefix_preserved"`
	Pass                  bool    `json:"pass"`
}

type resolutionRun struct {
	Name              string  `json:"name"`
	Kind              string  `json:"kind"`
	Seed              int64   `json:"seed"`
	Width             int     `json:"width"`
	Height            int     `json:"height"`
	Prompt            string  `json:"prompt"`
	ImageRawRGBSHA256 string  `json:"image_raw_rgb_sha256"`
	FixturePNGSHA256  string  `json:"fixture_png_sha256"`
	MaxNewTokens      int     `json:"max_new_tokens"`
	Tokens            []int   `json:"tokens"`
	TokensSHA256      string  `json:"tokens_sha256"`
	PromptTokens      int     `json:"prompt_tokens"`
	ImageTokens       int     `json:"image_tokens"`
	GeneratedTokens   int     `json:"generated_tokens"`
	PrefillChunks     int     `json:"prefill_chunks"`
	FinishReason      string  `json:"finish_reason"`
	PrefillDurationMS float64 `json:"prefill_duration_ms"`
	DecodeDurationMS  float64 `json:"decode_duration_ms"`
	WallSeconds       float64 `json:"wall_seconds"`
	Pass              bool    `json:"pass"`
}

type providerOutcome struct {
	Provider    string          `json:"provider"`
	Policy      string          `json:"policy"`
	Status      string          `json:"status"`
	Execution   *executionInfo  `json:"execution"`
	Validation  validationInfo  `json:"validation"`
	TailLatency *tailLatency    `json:"tail_latency"`
	LongOutput  *longOutput     `json:"long_output"`
	Resolutions []resolutionRun `json:"resolutions"`
}

type resolutionSummary struct {
	Name             string `json:"name"`
	CUDATokensSHA256 string `json:"cuda_tokens_sha256"`
	CPUTokensSHA256  string `json:"cpu_tokens_sha256"`
	ExactMatch       bool   `json:"exact_match"`
	GeneratedTokens  int    `json:"generated_tokens"`
	FinishReason     string `json:"finish_reason"`
	ValidTermination bool   `json:"valid_termination"`
	CanonicalFrozen  bool   `json:"canonical_frozen_prefix_preserved"`
}

type resolutionAggregate struct {
	FixtureCount                   int                 `json:"fixture_count"`
	AllTokensMatch                 bool                `json:"all_tokens_match"`
	AllValidTermination            bool                `json:"all_valid_termination"`
	CanonicalFrozenPrefixPreserved bool                `json:"canonical_frozen_prefix_preserved"`
	Fixtures                       []resolutionSummary `json:"fixtures"`
}

type crossProvider struct {
	ValidationTokensMatch   bool `json:"validation_tokens_match"`
	TailTokensMatch         bool `json:"tail_tokens_match"`
	LongOutputTokensMatch   bool `json:"long_output_tokens_match"`
	LongOutputMatchedPrefix int  `json:"long_output_matched_prefix_tokens"`
	LongOutputFirstMismatch int  `json:"long_output_first_mismatch_index"`
	ResolutionTokensMatch   bool `json:"resolution_tokens_match"`
}

type serializationProbe struct {
	Calls                    int     `json:"calls"`
	MaxNewTokens             int     `json:"max_new_tokens"`
	SequentialWallSeconds    float64 `json:"sequential_wall_seconds"`
	ConcurrentWallSeconds    float64 `json:"concurrent_wall_seconds"`
	ConcurrentOverSequential float64 `json:"concurrent_over_sequential_wall_ratio"`
	SequentialTokens         [][]int `json:"sequential_tokens"`
	ConcurrentTokens         [][]int `json:"concurrent_tokens"`
	AllTokensFrozen          bool    `json:"all_tokens_equal_frozen_canonical"`
	Serialized               bool    `json:"serialized_by_same_engine_lock"`
	Pass                     bool    `json:"pass"`
}

type concurrencyInfo struct {
	ConcurrentThroughputSupported bool               `json:"concurrent_throughput_supported"`
	MultiEngineTested             bool               `json:"multi_engine_tested"`
	SerializationProbe            serializationProbe `json:"serialization_probe"`
	Reason                        string             `json:"reason"`
}

type coverageItem struct {
	Covered bool   `json:"covered"`
	Reason  string `json:"reason"`
}

type coverageInfo struct {
	CUDAGraphCapture      coverageItem `json:"cuda_graph_capture"`
	MultiImage            coverageItem `json:"multi_image"`
	MultiTurn             coverageItem `json:"multi_turn"`
	Video                 coverageItem `json:"video"`
	BatchInference        coverageItem `json:"batch_inference"`
	ConcurrentThroughput  coverageItem `json:"concurrent_throughput"`
	MultiEngineThroughput coverageItem `json:"multi_engine_throughput"`
	CrossPlatform         coverageItem `json:"cross_platform"`
}

type gpuMemoryInfo struct {
	IdleBeforeMiB    int `json:"idle_before_mib"`
	SampledPeakMiB   int `json:"sampled_peak_mib"`
	PostCUDAPhaseMiB int `json:"post_cuda_phase_mib"`
	SampleIntervalMS int `json:"sample_interval_ms"`
	GPUTotalMiB      int `json:"gpu_total_mib"`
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
	PartialCoverage         bool            `json:"partial_coverage"`
	CompletePerformanceGate bool            `json:"complete_performance_gate"`
	Criteria                []gateCriterion `json:"criteria"`
	PassedCount             int             `json:"passed_count"`
	TotalCount              int             `json:"total_count"`
	AllPassed               bool            `json:"all_passed"`
	RecommendedForAdoption  bool            `json:"recommended_for_adoption"`
	RecommendationIsBinding bool            `json:"recommendation_is_binding"`
	BlockingReasons         []string        `json:"blocking_reasons"`
}

type report struct {
	Schema                string              `json:"schema"`
	ReportType            string              `json:"report_type"`
	GeneratedAt           string              `json:"generated_at"`
	Method                string              `json:"method"`
	Host                  hostInfo            `json:"host"`
	Model                 modelInfo           `json:"model"`
	Fixture               fixtureInfo         `json:"fixture"`
	CUDA                  providerOutcome     `json:"cuda"`
	CPU                   providerOutcome     `json:"cpu"`
	CrossProvider         crossProvider       `json:"cross_provider"`
	ResolutionSummary     resolutionAggregate `json:"resolution_summary"`
	MemoryGPU             gpuMemoryInfo       `json:"memory_gpu"`
	Concurrency           concurrencyInfo     `json:"concurrency"`
	Coverage              coverageInfo        `json:"coverage"`
	Gate                  gateResult          `json:"gate"`
	ProductionCodeChanged bool                `json:"production_code_changed"`
	ModelArtifactsChanged bool                `json:"model_artifacts_changed"`
	ThresholdsChanged     bool                `json:"thresholds_changed"`
	Limitations           []string            `json:"limitations"`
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

type manifestGraph struct {
	Vision  string `json:"vision"`
	Embed   string `json:"embed"`
	Decoder string `json:"decoder"`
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

type resolutionExpectation struct {
	Name, Kind, Prompt string
	Seed               int64
	Width, Height      int
	RawSHA, PNGSHA     string
}

var expectedResolutions = []resolutionExpectation{
	{Name: "small_96x64", Kind: "embedded_phase34_fixture", Prompt: canonicalPrompt, Seed: 20261234, Width: 96, Height: 64, RawSHA: canonicalRawSHA256, PNGSHA: canonicalPNGSHA256},
	{Name: "blocks_192x128_seed20261241", Kind: "blocks", Prompt: "Count the colored blocks.", Seed: 20261241, Width: 192, Height: 128, RawSHA: "789f01e784bdc2277d7e54ce0c9dd7daa73d2a81e79e7246425251e69e86c11f", PNGSHA: "6c2b3c3661d0a6906f88d36d213f1da3b1dfe5a78e48eb798f90d6a6cb47ece4"},
	{Name: "stripes_320x240_seed20261242", Kind: "stripes", Prompt: "What colors do you see?", Seed: 20261242, Width: 320, Height: 240, RawSHA: "a324ad89335bc3cfc99fb1d25bce8a0c8a8c75df34253cd030a4f82afcea47ac", PNGSHA: "be9a54dabcc1389e22073fc9fb273e76d49e992b2c2f57b161a799e235cffc87"},
}

var expectedLimitations = []string{
	"Single-host observation on Windows x64 with an NVIDIA GeForce RTX 4070 Ti 12 GiB, one process, cold engine sessions for validation/long-output/resolution probes, greedy temperature=0 decoding only.",
	"Tail latency uses one warmup and 9 measured repeats per provider on the canonical 16-token window; nearest-rank p90/p99 with n=9 both equal the maximum, so this is not a statistically sufficient p95/p99 production latency distribution.",
	"Timing is observation-only: no latency SLO is asserted, no statistical significance test is performed, and CPU and CUDA timings are not presented as hardware-normalized performance.",
	"CUDA memory is whole-device nvidia-smi polling at 100 ms granularity; the sampled peak may miss sub-100 ms spikes and includes other device consumers above the recorded idle baseline.",
	"Concurrency coverage is limited to two same-engine CUDA calls serialized by the runtime opMu; true concurrent/multi-engine throughput, batching, CUDA Graph capture, and request pipelining are not supported or not measured.",
	"Resolution parity covers three single-image fixtures at 96x64, 192x128 and 320x240; multi-image, multi-turn, video, other batch sizes, and long-context 8190-token prompts are not covered.",
	"No production runtime code, model artifact, manifest, threshold, or frozen Phase 1-42 report was modified; this is an observation and stability evidence report only.",
	"Cross-platform evidence is absent: this run covers windows-x64 CUDA12 1.32.0 only; darwin-arm64, linux-x64, CoreML, and CUDA13 are unmeasured.",
	"Long output is one 128-token greedy run per provider from the canonical fixture; it is not a task-quality, multi-prompt, or real-dataset evaluation.",
}

func main() {
	reportPath := flag.String("report", defaultReportPath, "frozen Phase 43 stability report path")
	expectedSHA := flag.String("expected-sha256", "", "expected report SHA-256 (optional but recommended)")
	manifestPath := flag.String("manifest", "", "published Qwen3-VL-4B manifest path (optional)")
	expectedManifestSHA := flag.String("expected-manifest-sha256", "", "expected manifest SHA-256 (requires -manifest)")
	flag.Parse()
	if err := run(*reportPath, *expectedSHA, *manifestPath, *expectedManifestSHA); err != nil {
		fmt.Fprintf(os.Stderr, "qwen3vl4bstabilitycheck: %v\n", err)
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
	fmt.Printf("OK schema=%s report_sha256=%s bytes=%d tail_repeats=%d long_tokens=%d resolutions=%d gate_all_passed=%v passed=%d/%d partial_coverage=%v recommended=%v adopted=%v\n",
		rep.Schema, sha, len(raw), rep.CUDA.TailLatency.Repeats, rep.CUDA.LongOutput.GeneratedTokens,
		rep.ResolutionSummary.FixtureCount, rep.Gate.AllPassed, rep.Gate.PassedCount, rep.Gate.TotalCount,
		rep.Gate.PartialCoverage, rep.Gate.RecommendedForAdoption, rep.Gate.Adopted)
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
		if err := bindManifest(&m); err != nil {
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
		return fmt.Errorf("method=%q want frozen Phase 43 method", r.Method)
	}
	gt, err := time.Parse(time.RFC3339, r.GeneratedAt)
	if err != nil || gt.IsZero() || gt.UTC().Format(time.RFC3339) != r.GeneratedAt {
		return fmt.Errorf("generated_at=%q is not canonical UTC RFC3339", r.GeneratedAt)
	}
	if r.Host.OS != "windows" || r.Host.Arch != "amd64" || r.Host.LogicalCPUs <= 0 ||
		r.Host.GoVersion == "" || strings.TrimSpace(r.Host.GPUName) == "" ||
		r.Host.GPUTotalMemoryMiB <= 0 || strings.TrimSpace(r.Host.GPUDriverVersion) == "" {
		return fmt.Errorf("host metadata mismatch: %+v", r.Host)
	}
	m := r.Model
	if m.ModelFamily != modelFamily || m.ModelRevision != modelRevision || m.WeightsSHA256 != weightsSHA256 ||
		m.Variant != "fp16" || m.Precision != "float16" || m.GraphContractVersion != graphContract ||
		m.ThresholdVersion != thresholdVersion || m.SourceManifestSHA256 != sourceManifestSHA256 ||
		m.SourceManifestBytes != sourceManifestBytes {
		return fmt.Errorf("model metadata mismatch: %+v", m)
	}
	wantFixture := fixtureInfo{
		Name: canonicalName, Kind: "embedded_phase34_fixture", Seed: 20261234,
		Width: 96, Height: 64, Prompt: canonicalPrompt,
		ImageRawRGBSHA256: canonicalRawSHA256, FixturePNGSHA256: canonicalPNGSHA256,
		PromptTokens: canonicalPromptToks, ImageTokens: canonicalImageToks,
		PrefillChunks: canonicalPrefillChnk, FrozenTokens: frozenCanonicalTokens,
	}
	if !reflect.DeepEqual(r.Fixture, wantFixture) {
		return fmt.Errorf("canonical fixture metadata mismatch: %+v", r.Fixture)
	}
	if r.ProductionCodeChanged || r.ModelArtifactsChanged || r.ThresholdsChanged {
		return fmt.Errorf("mutation flags production/model/threshold=%v/%v/%v want false/false/false",
			r.ProductionCodeChanged, r.ModelArtifactsChanged, r.ThresholdsChanged)
	}
	if err := validateProvider(r, "cuda", &r.CUDA); err != nil {
		return err
	}
	if err := validateProvider(r, "cpu", &r.CPU); err != nil {
		return err
	}
	wantCross := recomputeCross(r)
	if !reflect.DeepEqual(r.CrossProvider, wantCross) {
		return fmt.Errorf("cross_provider summary mismatch: got %+v want %+v", r.CrossProvider, wantCross)
	}
	wantRes := recomputeResolutions(r)
	if !reflect.DeepEqual(r.ResolutionSummary, wantRes) {
		return fmt.Errorf("resolution_summary mismatch: got %+v want %+v", r.ResolutionSummary, wantRes)
	}
	mem := r.MemoryGPU
	if mem.SampleIntervalMS != memoryPollMS || mem.GPUTotalMiB != r.Host.GPUTotalMemoryMiB ||
		mem.IdleBeforeMiB <= 0 || mem.SampledPeakMiB < mem.IdleBeforeMiB ||
		mem.SampledPeakMiB > mem.GPUTotalMiB || mem.PostCUDAPhaseMiB <= 0 {
		return fmt.Errorf("memory_gpu metadata invalid: %+v", mem)
	}
	if err := validateConcurrency(r); err != nil {
		return err
	}
	if err := validateCoverage(r); err != nil {
		return err
	}
	if err := validateGate(r); err != nil {
		return err
	}
	if !reflect.DeepEqual(r.Limitations, expectedLimitations) {
		return fmt.Errorf("limitations mismatch: got %d entries want %d", len(r.Limitations), len(expectedLimitations))
	}
	return nil
}

func validateProvider(rep *report, provider string, o *providerOutcome) error {
	wantPolicy := "require_gpu"
	if provider == "cpu" {
		wantPolicy = "cpu_only"
	}
	if o.Provider != provider || o.Policy != wantPolicy || o.Status != "passed" {
		return fmt.Errorf("%s provider/policy/status=%q/%q/%q want %q/%q/passed", provider, o.Provider, o.Policy, o.Status, provider, wantPolicy)
	}
	if o.Execution == nil {
		return fmt.Errorf("%s execution missing", provider)
	}
	ex := o.Execution
	if ex.Policy != wantPolicy || ex.Provider != provider || ex.ORTReportedVersion != ortVersion ||
		ex.Variant != "fp16" || ex.ActivationDType != "float16" || ex.GraphContractVersion != graphContract ||
		!ex.HashVerifyEnabled || !(ex.SessionInitSeconds > 0) || math.IsNaN(ex.SessionInitSeconds) ||
		math.IsInf(ex.SessionInitSeconds, 0) {
		return fmt.Errorf("%s execution metadata mismatch: %+v", provider, ex)
	}
	if !strings.HasSuffix(ex.ModelArtifactID, "#manifest-sha256:"+sourceManifestSHA256) {
		return fmt.Errorf("%s model_artifact_id=%q does not bind manifest %s", provider, ex.ModelArtifactID, sourceManifestSHA256)
	}
	if provider == "cuda" {
		if !ex.CUDAInitialized || !ex.StrictEP || ex.VisionProvider != "cuda" || ex.DecoderProvider != "cuda" || ex.EmbedProvider != "cpu" {
			return fmt.Errorf("%s strict CUDA placement mismatch: %+v", provider, ex)
		}
	} else if ex.CUDAInitialized || ex.StrictEP || ex.VisionProvider != "cpu" || ex.DecoderProvider != "cpu" || ex.EmbedProvider != "cpu" {
		return fmt.Errorf("%s CPU placement mismatch: %+v", provider, ex)
	}
	v := o.Validation
	if v.MaxNewTokens != resMaxNewTokens || !equalInts(v.Tokens, frozenCanonicalTokens) ||
		v.TokensSHA256 != tokenSequenceSHA(v.Tokens) || !v.FrozenTokensExact ||
		v.PromptTokens != canonicalPromptToks || v.ImageTokens != canonicalImageToks ||
		v.GeneratedTokens != resMaxNewTokens || v.PrefillChunks != canonicalPrefillChnk ||
		v.FinishReason != "max_new_tokens" || !v.Pass || v.DecodeTokensPerSecond <= 0 {
		return fmt.Errorf("%s validation metadata mismatch: %+v", provider, v)
	}
	if err := checkTiming(v.PrefillDurationMS, v.DecodeDurationMS, v.WallSeconds, v.DecodeTokensPerSecond, v.GeneratedTokens); err != nil {
		return fmt.Errorf("%s validation timing: %w", provider, err)
	}
	if o.TailLatency == nil {
		return fmt.Errorf("%s tail_latency missing", provider)
	}
	if err := validateTail(provider, o.TailLatency); err != nil {
		return err
	}
	if o.LongOutput == nil {
		return fmt.Errorf("%s long_output missing", provider)
	}
	if err := validateLong(provider, o.LongOutput); err != nil {
		return err
	}
	if len(o.Resolutions) != len(expectedResolutions) {
		return fmt.Errorf("%s resolutions count=%d want %d", provider, len(o.Resolutions), len(expectedResolutions))
	}
	for i, want := range expectedResolutions {
		rr := o.Resolutions[i]
		if rr.Name != want.Name || rr.Kind != want.Kind || rr.Seed != want.Seed || rr.Width != want.Width ||
			rr.Height != want.Height || rr.Prompt != want.Prompt || rr.ImageRawRGBSHA256 != want.RawSHA ||
			rr.FixturePNGSHA256 != want.PNGSHA || rr.MaxNewTokens != resMaxNewTokens ||
			rr.GeneratedTokens != resMaxNewTokens || rr.FinishReason != "max_new_tokens" || !rr.Pass {
			return fmt.Errorf("%s resolution[%d] metadata mismatch: %+v", provider, i, rr)
		}
		if len(rr.Tokens) != resMaxNewTokens || rr.TokensSHA256 != tokenSequenceSHA(rr.Tokens) {
			return fmt.Errorf("%s resolution[%d] token metadata mismatch", provider, i)
		}
		if expectedResolutionTokenSHA[i] == "" || rr.TokensSHA256 != expectedResolutionTokenSHA[i] {
			return fmt.Errorf("%s resolution[%d] tokens sha=%s want %s", provider, i, rr.TokensSHA256, expectedResolutionTokenSHA[i])
		}
		if rr.ImageTokens != expectedImageTokens[i] || rr.PromptTokens != expectedPromptTokens[i] ||
			rr.PrefillChunks != expectedPrefillChunks[i] || rr.ImageTokens <= 0 ||
			rr.PromptTokens <= rr.ImageTokens || rr.PrefillChunks < 1 {
			return fmt.Errorf("%s resolution[%d] prompt/image/chunk=%d/%d/%d want %d/%d/%d",
				provider, i, rr.PromptTokens, rr.ImageTokens, rr.PrefillChunks,
				expectedPromptTokens[i], expectedImageTokens[i], expectedPrefillChunks[i])
		}
		if i == 0 && !equalInts(rr.Tokens, frozenCanonicalTokens) {
			return fmt.Errorf("%s canonical resolution tokens do not match frozen prefix", provider)
		}
		if err := checkTiming(rr.PrefillDurationMS, rr.DecodeDurationMS, rr.WallSeconds, 0, rr.GeneratedTokens); err != nil {
			return fmt.Errorf("%s resolution[%d] timing: %w", provider, i, err)
		}
	}
	_ = rep
	return nil
}

func validateTail(provider string, t *tailLatency) error {
	if t.MaxNewTokens != tailMaxNewTokens || t.WarmupRuns != tailWarmupRuns || t.Repeats != tailRepeats ||
		!t.WarmupTokensIdentical || len(t.CanonicalTokens) != tailMaxNewTokens ||
		t.CanonicalTokensSHA256 != tokenSequenceSHA(t.CanonicalTokens) ||
		expectedTailTokenSHA == "" || t.CanonicalTokensSHA256 != expectedTailTokenSHA ||
		!hasPrefix(t.CanonicalTokens, frozenCanonicalTokens) || !t.CanonicalPrefixPreserved ||
		!t.AllRunsTokenIdentical || !t.Pass || len(t.Runs) != tailRepeats {
		return fmt.Errorf("%s tail_latency metadata mismatch: %+v", provider, t)
	}
	wallVals := make([]float64, 0, tailRepeats)
	preVals := make([]float64, 0, tailRepeats)
	decVals := make([]float64, 0, tailRepeats)
	tpsVals := make([]float64, 0, tailRepeats)
	for i, r := range t.Runs {
		if r.Index != i+1 || r.TokensSHA256 != t.CanonicalTokensSHA256 || !r.TokensIdenticalToCanonical ||
			!(r.WallMilliseconds > 0) || !(r.PrefillMilliseconds > 0) || !(r.DecodeMilliseconds > 0) ||
			!(r.DecodeTokensPerSecond > 0) {
			return fmt.Errorf("%s tail_latency run[%d] metadata mismatch: %+v", provider, i, r)
		}
		wantTPS := round6(float64(tailMaxNewTokens) / (r.DecodeMilliseconds / 1000.0))
		if math.Abs(r.DecodeTokensPerSecond-wantTPS) > 0.01 {
			return fmt.Errorf("%s tail_latency run[%d] decode_tps=%v want ~%v", provider, i, r.DecodeTokensPerSecond, wantTPS)
		}
		wallVals = append(wallVals, r.WallMilliseconds)
		preVals = append(preVals, r.PrefillMilliseconds)
		decVals = append(decVals, r.DecodeMilliseconds)
		tpsVals = append(tpsVals, r.DecodeTokensPerSecond)
	}
	if err := comparePercentiles(provider+" tail wall", t.WallMilliseconds, summarize(wallVals)); err != nil {
		return err
	}
	if err := comparePercentiles(provider+" tail prefill", t.PrefillMilliseconds, summarize(preVals)); err != nil {
		return err
	}
	if err := comparePercentiles(provider+" tail decode", t.DecodeMilliseconds, summarize(decVals)); err != nil {
		return err
	}
	if err := comparePercentiles(provider+" tail tps", t.DecodeTokensPerSecond, summarize(tpsVals)); err != nil {
		return err
	}
	return nil
}

func validateLong(provider string, l *longOutput) error {
	if l.MaxNewTokens != longMaxNewTokens || l.GeneratedTokens != longMaxNewTokens ||
		len(l.Tokens) != longMaxNewTokens || l.TokensSHA256 != tokenSequenceSHA(l.Tokens) ||
		expectedLongTokenSHA == "" || l.TokensSHA256 != expectedLongTokenSHA ||
		l.PromptTokens != canonicalPromptToks || l.ImageTokens != canonicalImageToks ||
		l.PrefillChunks != canonicalPrefillChnk || l.FinishReason != "max_new_tokens" ||
		!l.CanonicalPrefixMatch || !hasPrefix(l.Tokens, frozenCanonicalTokens) || !l.Pass || l.DecodeTokensPerSecond <= 0 {
		return fmt.Errorf("%s long_output metadata mismatch: %+v", provider, l)
	}
	return checkTiming(l.PrefillDurationMS, l.DecodeDurationMS, l.WallSeconds, l.DecodeTokensPerSecond, l.GeneratedTokens)
}

func checkTiming(preMS, decodeMS, wallSec, tps float64, generated int) error {
	if !(preMS > 0) || !(decodeMS > 0) || !(wallSec > 0) ||
		math.IsNaN(preMS) || math.IsNaN(decodeMS) || math.IsNaN(wallSec) ||
		math.IsInf(preMS, 0) || math.IsInf(decodeMS, 0) || math.IsInf(wallSec, 0) {
		return fmt.Errorf("prefill/decode/wall invalid: %v/%v/%v", preMS, decodeMS, wallSec)
	}
	if tps != 0 {
		want := round6(float64(generated) / (decodeMS / 1000.0))
		if math.Abs(tps-want) > 0.01 || tps <= 0 {
			return fmt.Errorf("decode_tps=%v want ~%v", tps, want)
		}
	}
	return nil
}

func comparePercentiles(label string, got, want percentiles) error {
	for _, pair := range []struct {
		name string
		a, b float64
	}{
		{"p50", got.P50, want.P50}, {"p90", got.P90, want.P90}, {"p99", got.P99, want.P99},
		{"min", got.Min, want.Min}, {"max", got.Max, want.Max}, {"mean", got.Mean, want.Mean},
	} {
		if math.IsNaN(pair.a) || math.IsNaN(pair.b) || math.Abs(pair.a-pair.b) > 0.01 {
			return fmt.Errorf("%s percentiles %s=%v want ~%v (got=%+v want=%+v)", label, pair.name, pair.a, pair.b, got, want)
		}
	}
	if !(got.Min > 0) || !(got.P50 >= got.Min && got.P90 >= got.P50 && got.P99 >= got.P90 && got.Max >= got.P99 && got.Mean > 0) {
		return fmt.Errorf("%s percentiles not positive/monotonic: %+v", label, got)
	}
	return nil
}

func summarize(vals []float64) percentiles {
	cp := append([]float64(nil), vals...)
	sort.Float64s(cp)
	sum := 0.0
	for _, v := range cp {
		sum += v
	}
	mean := 0.0
	if len(cp) > 0 {
		mean = sum / float64(len(cp))
	}
	return percentiles{
		P50: round6(nearestRank(cp, 50)), P90: round6(nearestRank(cp, 90)), P99: round6(nearestRank(cp, 99)),
		Min: round6(cp[0]), Max: round6(cp[len(cp)-1]), Mean: round6(mean),
	}
}

func nearestRank(sorted []float64, p float64) float64 {
	if len(sorted) == 0 {
		return 0
	}
	rank := int(math.Ceil(p / 100.0 * float64(len(sorted))))
	if rank < 1 {
		rank = 1
	}
	if rank > len(sorted) {
		rank = len(sorted)
	}
	return sorted[rank-1]
}

func recomputeCross(r *report) crossProvider {
	out := crossProvider{
		ValidationTokensMatch: equalInts(r.CUDA.Validation.Tokens, r.CPU.Validation.Tokens),
		TailTokensMatch:       equalInts(r.CUDA.TailLatency.CanonicalTokens, r.CPU.TailLatency.CanonicalTokens),
	}
	out.LongOutputTokensMatch = equalInts(r.CUDA.LongOutput.Tokens, r.CPU.LongOutput.Tokens)
	out.LongOutputMatchedPrefix = matchedPrefix(r.CUDA.LongOutput.Tokens, r.CPU.LongOutput.Tokens)
	out.LongOutputFirstMismatch = firstMismatch(r.CUDA.LongOutput.Tokens, r.CPU.LongOutput.Tokens)
	out.ResolutionTokensMatch = true
	if len(r.CUDA.Resolutions) != len(expectedResolutions) || len(r.CPU.Resolutions) != len(expectedResolutions) {
		out.ResolutionTokensMatch = false
		return out
	}
	for i := range r.CUDA.Resolutions {
		if !equalInts(r.CUDA.Resolutions[i].Tokens, r.CPU.Resolutions[i].Tokens) {
			out.ResolutionTokensMatch = false
		}
	}
	return out
}

func recomputeResolutions(r *report) resolutionAggregate {
	agg := resolutionAggregate{
		FixtureCount: 3, AllTokensMatch: true, AllValidTermination: true, CanonicalFrozenPrefixPreserved: true,
	}
	if len(r.CUDA.Resolutions) != 3 || len(r.CPU.Resolutions) != 3 {
		agg.AllTokensMatch = false
		agg.AllValidTermination = false
		agg.CanonicalFrozenPrefixPreserved = false
		return agg
	}
	for i := range r.CUDA.Resolutions {
		c, p := r.CUDA.Resolutions[i], r.CPU.Resolutions[i]
		match := equalInts(c.Tokens, p.Tokens)
		valid := c.GeneratedTokens == resMaxNewTokens && p.GeneratedTokens == resMaxNewTokens &&
			c.FinishReason == "max_new_tokens" && p.FinishReason == "max_new_tokens" &&
			len(c.Tokens) == resMaxNewTokens && len(p.Tokens) == resMaxNewTokens
		canon := true
		if c.Name == canonicalName {
			canon = equalInts(c.Tokens, frozenCanonicalTokens) && equalInts(p.Tokens, frozenCanonicalTokens)
		}
		if !match {
			agg.AllTokensMatch = false
		}
		if !valid {
			agg.AllValidTermination = false
		}
		if !canon {
			agg.CanonicalFrozenPrefixPreserved = false
		}
		agg.Fixtures = append(agg.Fixtures, resolutionSummary{
			Name: c.Name, CUDATokensSHA256: c.TokensSHA256, CPUTokensSHA256: p.TokensSHA256,
			ExactMatch: match, GeneratedTokens: c.GeneratedTokens, FinishReason: c.FinishReason,
			ValidTermination: valid, CanonicalFrozen: canon,
		})
	}
	return agg
}

func validateConcurrency(r *report) error {
	c := r.Concurrency
	if c.ConcurrentThroughputSupported || c.MultiEngineTested {
		return fmt.Errorf("concurrency flags supported/multi_engine=%v/%v want false/false", c.ConcurrentThroughputSupported, c.MultiEngineTested)
	}
	if !strings.Contains(c.Reason, "opMu") || !strings.Contains(c.Reason, "does not establish concurrent throughput") {
		return fmt.Errorf("concurrency reason must disclose opMu serialization and no throughput claim: %q", c.Reason)
	}
	p := c.SerializationProbe
	if p.Calls != serialCalls || p.MaxNewTokens != serialMaxNew || !(p.SequentialWallSeconds > 0) ||
		!(p.ConcurrentWallSeconds > 0) || !p.AllTokensFrozen || !p.Serialized || !p.Pass ||
		len(p.SequentialTokens) != serialCalls || len(p.ConcurrentTokens) != serialCalls {
		return fmt.Errorf("serialization probe metadata mismatch: %+v", p)
	}
	for i, toks := range append(append([][]int(nil), p.SequentialTokens...), p.ConcurrentTokens...) {
		if !equalInts(toks, frozenCanonicalTokens) {
			return fmt.Errorf("serialization probe tokens[%d]=%v want frozen %v", i, toks, frozenCanonicalTokens)
		}
	}
	wantRatio := round6(p.ConcurrentWallSeconds / p.SequentialWallSeconds)
	if math.Abs(p.ConcurrentOverSequential-wantRatio) > 0.001 || p.ConcurrentOverSequential < 0.5 {
		return fmt.Errorf("serialization ratio=%v want ~%v (>=0.5)", p.ConcurrentOverSequential, wantRatio)
	}
	return nil
}

func validateCoverage(r *report) error {
	items := []coverageItem{
		r.Coverage.CUDAGraphCapture, r.Coverage.MultiImage, r.Coverage.MultiTurn, r.Coverage.Video,
		r.Coverage.BatchInference, r.Coverage.ConcurrentThroughput, r.Coverage.MultiEngineThroughput, r.Coverage.CrossPlatform,
	}
	for i, it := range items {
		if it.Covered || strings.TrimSpace(it.Reason) == "" {
			return fmt.Errorf("coverage[%d] must be covered=false with non-empty reason: %+v", i, it)
		}
	}
	return nil
}

func validateGate(r *report) error {
	g := r.Gate
	if g.GateVersion != gateVersion || !g.Draft || g.Signed || g.Adopted || g.AdoptionStatus != adoptionStatus ||
		!g.PartialCoverage || g.CompletePerformanceGate || g.PassedCount != len(expectedGateCriteria(r)) ||
		g.TotalCount != len(expectedGateCriteria(r)) || !g.AllPassed || g.RecommendedForAdoption || g.RecommendationIsBinding {
		return fmt.Errorf("gate metadata mismatch: %+v", g)
	}
	wantCriteria := expectedGateCriteria(r)
	if len(g.Criteria) != len(wantCriteria) {
		return fmt.Errorf("gate criteria count=%d want %d", len(g.Criteria), len(wantCriteria))
	}
	for i := range wantCriteria {
		if !reflect.DeepEqual(g.Criteria[i], wantCriteria[i]) {
			return fmt.Errorf("gate criteria[%d] mismatch: got %+v want %+v", i, g.Criteria[i], wantCriteria[i])
		}
	}
	wantBlocking := []string{
		"draft evidence gate only: unsigned by the owner and not bound to an adoption or manifest change.",
		"coverage gaps remain: CUDA Graph capture, batching, multi-image/multi-turn/video, true concurrent/multi-engine throughput, and cross-platform evidence are not measured.",
		"tail latency sample size (9 measured repeats) is insufficient for production p95/p99 claims.",
	}
	if !reflect.DeepEqual(g.BlockingReasons, wantBlocking) {
		return fmt.Errorf("gate blocking_reasons mismatch: got %v want %v", g.BlockingReasons, wantBlocking)
	}
	return nil
}

func expectedGateCriteria(rep *report) []gateCriterion {
	cuda, cpu := &rep.CUDA, &rep.CPU
	allTailSHA := true
	for _, run := range append(append([]tailRun(nil), cuda.TailLatency.Runs...), cpu.TailLatency.Runs...) {
		if run.TokensSHA256 != cuda.TailLatency.CanonicalTokensSHA256 && run.TokensSHA256 != cpu.TailLatency.CanonicalTokensSHA256 {
			allTailSHA = false
		}
	}
	tailCanonicalSame := cuda.TailLatency.CanonicalTokensSHA256 == cpu.TailLatency.CanonicalTokensSHA256
	probe := rep.Concurrency.SerializationProbe
	allTailMetricsPositive := func(t *tailLatency) bool {
		for _, p := range []percentiles{t.WallMilliseconds, t.PrefillMilliseconds, t.DecodeMilliseconds, t.DecodeTokensPerSecond} {
			if p.Min <= 0 || p.P50 <= 0 || p.P90 < p.P50 || p.P99 < p.P90 || p.Max < p.P99 || p.Mean <= 0 {
				return false
			}
		}
		return true
	}
	coverageDeclared := true
	for _, ci := range []coverageItem{
		rep.Coverage.CUDAGraphCapture, rep.Coverage.MultiImage, rep.Coverage.MultiTurn, rep.Coverage.Video,
		rep.Coverage.BatchInference, rep.Coverage.ConcurrentThroughput, rep.Coverage.MultiEngineThroughput,
		rep.Coverage.CrossPlatform,
	} {
		if ci.Covered || strings.TrimSpace(ci.Reason) == "" {
			coverageDeclared = false
		}
	}
	return []gateCriterion{
		{ID: "canonical_validation_cuda", Description: "Published FP16 CUDA canonical 3-token validation matches the frozen Phase 34/41/42 prefix.", Threshold: "tokens == [1986,2168,7952]; prompt=86 image=70 chunks=1; strict CUDA EP", Observed: fmt.Sprintf("exact=%v prompt=%d image=%d chunks=%d", cuda.Validation.FrozenTokensExact, cuda.Validation.PromptTokens, cuda.Validation.ImageTokens, cuda.Validation.PrefillChunks), Pass: cuda.Validation.Pass && cuda.Validation.FrozenTokensExact && cuda.Validation.PromptTokens == canonicalPromptToks && cuda.Validation.ImageTokens == canonicalImageToks && cuda.Validation.PrefillChunks == canonicalPrefillChnk},
		{ID: "canonical_validation_cpu", Description: "Published FP16 CPU canonical 3-token validation matches the frozen Phase 34/41/42 prefix.", Threshold: "tokens == [1986,2168,7952]; prompt=86 image=70 chunks=1; CPU-only", Observed: fmt.Sprintf("exact=%v prompt=%d image=%d chunks=%d", cpu.Validation.FrozenTokensExact, cpu.Validation.PromptTokens, cpu.Validation.ImageTokens, cpu.Validation.PrefillChunks), Pass: cpu.Validation.Pass && cpu.Validation.FrozenTokensExact && cpu.Validation.PromptTokens == canonicalPromptToks && cpu.Validation.ImageTokens == canonicalImageToks && cpu.Validation.PrefillChunks == canonicalPrefillChnk},
		{ID: "tail_latency_token_stability_cuda", Description: "CUDA canonical 16-token greedy tail runs (1 warmup + 9 repeats) are token-identical to each other and preserve the frozen prefix.", Threshold: "warmup=1 repeats=9 max_new=16; all tokens identical; prefix [1986,2168,7952]", Observed: fmt.Sprintf("warmup_identical=%v all_runs_identical=%v tail_sha=%s prefix=%v", cuda.TailLatency.WarmupTokensIdentical, cuda.TailLatency.AllRunsTokenIdentical, cuda.TailLatency.CanonicalTokensSHA256, cuda.TailLatency.CanonicalPrefixPreserved), Pass: cuda.TailLatency.Pass && cuda.TailLatency.WarmupTokensIdentical && cuda.TailLatency.AllRunsTokenIdentical && cuda.TailLatency.CanonicalPrefixPreserved},
		{ID: "tail_latency_token_stability_cpu", Description: "CPU canonical 16-token greedy tail runs (1 warmup + 9 repeats) are token-identical to each other and preserve the frozen prefix.", Threshold: "warmup=1 repeats=9 max_new=16; all tokens identical; prefix [1986,2168,7952]", Observed: fmt.Sprintf("warmup_identical=%v all_runs_identical=%v tail_sha=%s prefix=%v", cpu.TailLatency.WarmupTokensIdentical, cpu.TailLatency.AllRunsTokenIdentical, cpu.TailLatency.CanonicalTokensSHA256, cpu.TailLatency.CanonicalPrefixPreserved), Pass: cpu.TailLatency.Pass && cpu.TailLatency.WarmupTokensIdentical && cpu.TailLatency.AllRunsTokenIdentical && cpu.TailLatency.CanonicalPrefixPreserved},
		{ID: "tail_latency_summary_consistent_cuda", Description: "CUDA tail-latency percentile summary is positive and monotonic at the recorded precision.", Threshold: "n=9; positive min/p50/p90/p99/max/mean; p50<=p90<=p99<=max", Observed: fmt.Sprintf("wall_ms p50=%.3f p90=%.3f p99=%.3f max=%.3f; decode_ms p50=%.3f p90=%.3f", cuda.TailLatency.WallMilliseconds.P50, cuda.TailLatency.WallMilliseconds.P90, cuda.TailLatency.WallMilliseconds.P99, cuda.TailLatency.WallMilliseconds.Max, cuda.TailLatency.DecodeMilliseconds.P50, cuda.TailLatency.DecodeMilliseconds.P90), Pass: allTailMetricsPositive(cuda.TailLatency)},
		{ID: "tail_latency_summary_consistent_cpu", Description: "CPU tail-latency percentile summary is positive and monotonic at the recorded precision.", Threshold: "n=9; positive min/p50/p90/p99/max/mean; p50<=p90<=p99<=max", Observed: fmt.Sprintf("wall_ms p50=%.3f p90=%.3f p99=%.3f max=%.3f; decode_ms p50=%.3f p90=%.3f", cpu.TailLatency.WallMilliseconds.P50, cpu.TailLatency.WallMilliseconds.P90, cpu.TailLatency.WallMilliseconds.P99, cpu.TailLatency.WallMilliseconds.Max, cpu.TailLatency.DecodeMilliseconds.P50, cpu.TailLatency.DecodeMilliseconds.P90), Pass: allTailMetricsPositive(cpu.TailLatency)},
		{ID: "tail_latency_cross_provider_match", Description: "CUDA and CPU canonical 16-token greedy tail sequences are identical.", Threshold: "cuda tokens == cpu tokens", Observed: fmt.Sprintf("match=%v cuda_sha=%s cpu_sha=%s", rep.CrossProvider.TailTokensMatch, cuda.TailLatency.CanonicalTokensSHA256, cpu.TailLatency.CanonicalTokensSHA256), Pass: rep.CrossProvider.TailTokensMatch && tailCanonicalSame && allTailSHA},
		{ID: "long_output_cross_provider_exact", Description: "One 128-token greedy long-output run is token-exact between CUDA and CPU.", Threshold: "max_new=128; finish_reason=max_new_tokens; matched_prefix=128; first_mismatch=-1", Observed: fmt.Sprintf("match=%v matched_prefix=%d first_mismatch=%d cuda_sha=%s cpu_sha=%s", rep.CrossProvider.LongOutputTokensMatch, rep.CrossProvider.LongOutputMatchedPrefix, rep.CrossProvider.LongOutputFirstMismatch, cuda.LongOutput.TokensSHA256, cpu.LongOutput.TokensSHA256), Pass: cuda.LongOutput.Pass && cpu.LongOutput.Pass && rep.CrossProvider.LongOutputTokensMatch && rep.CrossProvider.LongOutputMatchedPrefix == longMaxNewTokens && rep.CrossProvider.LongOutputFirstMismatch == -1},
		{ID: "resolution_cross_provider_exact", Description: "All three resolution fixtures generate identical greedy 3-token sequences on CUDA and CPU.", Threshold: "fixture_count=3; all_tokens_match=true; canonical frozen prefix preserved", Observed: fmt.Sprintf("fixtures=%d all_match=%v canonical_frozen=%v", rep.ResolutionSummary.FixtureCount, rep.ResolutionSummary.AllTokensMatch, rep.ResolutionSummary.CanonicalFrozenPrefixPreserved), Pass: rep.ResolutionSummary.FixtureCount == 3 && rep.ResolutionSummary.AllTokensMatch && rep.CrossProvider.ResolutionTokensMatch && rep.ResolutionSummary.CanonicalFrozenPrefixPreserved},
		{ID: "resolution_valid_termination", Description: "All CUDA/CPU resolution runs terminate validly with the requested 3-token greedy window.", Threshold: "6/6 runs generated=3 finish_reason=max_new_tokens", Observed: fmt.Sprintf("valid=%v fixtures=%d", rep.ResolutionSummary.AllValidTermination, rep.ResolutionSummary.FixtureCount), Pass: rep.ResolutionSummary.AllValidTermination},
		{ID: "canonical_frozen_prefix_all_paths", Description: "Every canonical run on both providers begins with the frozen three-token prefix.", Threshold: "validation, tail canonical, long output, resolution canonical all start [1986,2168,7952]", Observed: fmt.Sprintf("validation=%v tail=%v long=%v resolution=%v", cuda.Validation.FrozenTokensExact && cpu.Validation.FrozenTokensExact, cuda.TailLatency.CanonicalPrefixPreserved && cpu.TailLatency.CanonicalPrefixPreserved, cuda.LongOutput.CanonicalPrefixMatch && cpu.LongOutput.CanonicalPrefixMatch, rep.ResolutionSummary.CanonicalFrozenPrefixPreserved), Pass: cuda.Validation.FrozenTokensExact && cpu.Validation.FrozenTokensExact && cuda.TailLatency.CanonicalPrefixPreserved && cpu.TailLatency.CanonicalPrefixPreserved && cuda.LongOutput.CanonicalPrefixMatch && cpu.LongOutput.CanonicalPrefixMatch && rep.ResolutionSummary.CanonicalFrozenPrefixPreserved},
		{ID: "same_engine_serialization_probe", Description: "Two concurrent same-engine CUDA calls complete with frozen tokens and wall time consistent with opMu serialization; no throughput claim is made.", Threshold: "all tokens == [1986,2168,7952]; concurrent/sequential wall ratio >= 0.5; concurrent_throughput_supported=false", Observed: fmt.Sprintf("all_frozen=%v ratio=%.6f sequential_s=%.3f concurrent_s=%.3f supported=%v", probe.AllTokensFrozen, probe.ConcurrentOverSequential, probe.SequentialWallSeconds, probe.ConcurrentWallSeconds, rep.Concurrency.ConcurrentThroughputSupported), Pass: probe.Pass && probe.AllTokensFrozen && probe.Serialized && !rep.Concurrency.ConcurrentThroughputSupported},
		{ID: "gpu_memory_envelope", Description: "Whole-device nvidia-smi polling records a positive peak within device total memory and above the idle baseline.", Threshold: "0 < idle <= peak <= total; post > 0; sample_interval=100ms", Observed: fmt.Sprintf("idle=%d peak=%d post=%d total=%d interval_ms=%d", rep.MemoryGPU.IdleBeforeMiB, rep.MemoryGPU.SampledPeakMiB, rep.MemoryGPU.PostCUDAPhaseMiB, rep.MemoryGPU.GPUTotalMiB, rep.MemoryGPU.SampleIntervalMS), Pass: rep.MemoryGPU.IdleBeforeMiB > 0 && rep.MemoryGPU.SampledPeakMiB >= rep.MemoryGPU.IdleBeforeMiB && rep.MemoryGPU.SampledPeakMiB <= rep.MemoryGPU.GPUTotalMiB && rep.MemoryGPU.PostCUDAPhaseMiB > 0 && rep.MemoryGPU.SampleIntervalMS == memoryPollMS},
		{ID: "coverage_gaps_declared", Description: "Unsupported or unmeasured coverage dimensions are explicitly declared with reasons rather than claimed as covered.", Threshold: "8/8 coverage items covered=false with non-empty reason", Observed: fmt.Sprintf("declared=%v", coverageDeclared), Pass: coverageDeclared && !rep.ProductionCodeChanged && !rep.ModelArtifactsChanged && !rep.ThresholdsChanged},
	}
}

func bindManifest(m *manifestDoc) error {
	if m.ModelVersion != expectedManifestVer {
		return fmt.Errorf("manifest model_version=%q want %q", m.ModelVersion, expectedManifestVer)
	}
	v := &m.VLM
	if v.ModelFamily != modelFamily || v.ModelRevision != modelRevision || v.WeightsSHA256 != weightsSHA256 ||
		v.GraphContractVersion != 3 || v.Validation.ThresholdVersion != thresholdVersion {
		return errors.New("manifest model metadata mismatch")
	}
	if v.Quantization.ActiveVariant != "fp16" {
		return fmt.Errorf("manifest active_variant=%q want fp16", v.Quantization.ActiveVariant)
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

func strictDecode(raw []byte, dst any) error {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(dst); err != nil {
		return fmt.Errorf("decode report: %w", err)
	}
	if err := dec.Decode(&struct{}{}); err != io.EOF {
		return errors.New("decode report: trailing JSON data is not allowed")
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

func tokenSequenceSHA(tokens []int) string {
	raw, err := json.Marshal(tokens)
	if err != nil {
		return ""
	}
	return sha256Hex(raw)
}

func round6(v float64) float64 {
	return math.Round(v*1e6) / 1e6
}

func sha256Hex(b []byte) string {
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}
