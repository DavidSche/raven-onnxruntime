// Command qwen3vl4bstability records a Phase 43 stability and tail-latency
// observation for the published Qwen3-VL-4B FP16 ONNX runtime. It measures
// canonical 16-token greedy tail latency (1 warmup + 9 repeats per provider),
// one 128-token greedy long-output run per provider, three resolution parity
// probes, a same-engine CUDA concurrency serialization probe, and whole-device
// nvidia-smi memory polling. It is observation-only and does not modify the
// published model, manifest, thresholds, or runtime code.
package main

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	_ "embed"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"image"
	"image/png"
	"io"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/DavidSche/raven-onnxruntime/vision/qwen3vl"
	"github.com/DavidSche/raven-onnxruntime/vision/vlm"
)

const (
	reportSchema = "m43-qwen3vl-4b-fp16-stability-report-v1"
	reportType   = "vlm_m43_qwen3vl_4b_fp16_tail_latency_long_output_and_resolution_stability"
	method       = "live_go_runtime_windows_x64_cuda12_strict_ep_and_cpu_fp16; canonical_96x64_greedy_tail_latency_max_new_16_warmup_1_repeats_9_per_provider; canonical_long_output_max_new_128_one_run_per_provider; three_resolution_single_image_parity_max_new_3; same_engine_cuda_two_call_serialization_probe; whole_device_nvidia_smi_memory_polling_100ms; observation_only_draft_evidence_gate"

	sourceManifestSHA256 = "5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782"
	sourceManifestBytes  = int64(14984)
	modelFamily          = "qwen3-vl"
	modelRevision        = "Qwen/Qwen3-VL-4B-Instruct@ebb281ec70b05090aa6165b016eac8ec08e71b17"
	weightsSHA256        = "0b6fede7f8ae1facb47bac46b1e1e68189aa9a5dacce38a6ce12ddf0966d3209"
	graphContract        = "3"
	thresholdVersion     = "m4-fp16-thresholds-v2"
	gateVersion          = "m43-fp16-stability-evidence-gate-v1-draft"
	adoptionStatus       = "not_adopted_observation_and_partial_coverage_pending_owner_review"

	canonicalName        = "small_96x64"
	canonicalKind        = "embedded_phase34_fixture"
	canonicalSeed        = int64(20261234)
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

	serialCalls       = 2
	serialMaxNew      = 3
	memoryPollMS      = 100
	defaultModelDir   = "models/vlm/qwen3-vl-4b-onnx"
	defaultReportPath = "tools/vlm_m43/out/stability-report-fp16.json"
	ortVersionWant    = "1.32.0"
)

var frozenCanonicalTokens = []int{1986, 2168, 7952}

//go:embed fixtures/small_96x64.png
var canonicalPNG []byte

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
	Provider         string             `json:"provider"`
	Policy           string             `json:"policy"`
	Status           string             `json:"status"`
	Execution        *executionInfo     `json:"execution"`
	Validation       validationInfo     `json:"validation"`
	TailLatency      *tailLatency       `json:"tail_latency"`
	LongOutput       *longOutput        `json:"long_output"`
	Resolutions      []resolutionRun    `json:"resolutions"`
	ConcurrencyProbe serializationProbe `json:"-"`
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

type fixtureRuntime struct {
	Info fixtureInfo
	Img  image.Image
}

type resolutionFixture struct {
	Name, Kind, Prompt string
	Seed               int64
	Width, Height      int
	Img                image.Image
	RawSHA, PNGSHA     string
}

type chatResult struct {
	Tokens                []int
	PromptTokens          int
	ImageTokens           int
	GeneratedTokens       int
	PrefillChunks         int
	FinishReason          string
	PrefillDurationMS     float64
	DecodeDurationMS      float64
	WallSeconds           float64
	PrefillDuration       time.Duration
	DecodeDuration        time.Duration
	WallDuration          time.Duration
	DecodeTokensPerSecond float64
}

func main() {
	modelDir := flag.String("model-dir", envOr("RAVEN_VLM_MODEL_DIR", defaultModelDir), "published FP16 Qwen3-VL-4B artifact directory")
	ortLib := flag.String("ort-lib", envOr("RAVEN_ORT_LIB_PATH", ""), "ONNX Runtime DLL/so exposing CUDAExecutionProvider")
	outPath := flag.String("out", defaultReportPath, "output report JSON path")
	flag.Parse()
	if *modelDir == "" {
		fatal("-model-dir is required")
	}
	if *ortLib == "" {
		fatal("-ort-lib or RAVEN_ORT_LIB_PATH is required")
	}
	if *outPath == "" {
		fatal("-out is required")
	}
	manifestPath := filepath.Join(*modelDir, "manifest.json")
	manifestRaw, err := os.ReadFile(manifestPath)
	if err != nil {
		fatal("read manifest: %v", err)
	}
	manifestSHA := sha256Hex(manifestRaw)
	if manifestSHA != sourceManifestSHA256 || int64(len(manifestRaw)) != sourceManifestBytes {
		fatal("manifest binding mismatch sha=%s bytes=%d want sha=%s bytes=%d", manifestSHA, len(manifestRaw), sourceManifestSHA256, sourceManifestBytes)
	}
	canonical, err := buildFixtureRuntime()
	if err != nil {
		fatal("canonical fixture: %v", err)
	}
	resFixtures, err := buildResolutionFixtures()
	if err != nil {
		fatal("resolution fixtures: %v", err)
	}
	host, err := collectHostInfo()
	if err != nil {
		fatal("host metadata: %v", err)
	}
	idleMiB, err := queryGPUUsedMiB()
	if err != nil {
		fatal("query idle GPU memory: %v", err)
	}
	sampler, err := startGPUSampler(memoryPollMS)
	if err != nil {
		fatal("start GPU memory sampler: %v", err)
	}
	cudaOut, err := runProvider("cuda", vlm.ExecutionRequireGPU, *modelDir, *ortLib, canonical, resFixtures, true)
	if err != nil {
		_, _ = sampler.stop()
		fatal("CUDA provider run: %v", err)
	}
	peakMiB, err := sampler.stop()
	if err != nil {
		fatal("stop GPU memory sampler: %v", err)
	}
	postCUDA, err := queryGPUUsedMiB()
	if err != nil {
		fatal("query post-CUDA GPU memory: %v", err)
	}
	cpuOut, err := runProvider("cpu", vlm.ExecutionCPUOnly, *modelDir, *ortLib, canonical, resFixtures, false)
	if err != nil {
		fatal("CPU provider run: %v", err)
	}
	cross := buildCrossProvider(cudaOut, cpuOut)
	resAgg := buildResolutionAggregate(cudaOut, cpuOut)
	mem := gpuMemoryInfo{
		IdleBeforeMiB: idleMiB, SampledPeakMiB: peakMiB, PostCUDAPhaseMiB: postCUDA,
		SampleIntervalMS: memoryPollMS, GPUTotalMiB: host.GPUTotalMemoryMiB,
	}
	rep := report{
		Schema: reportSchema, ReportType: reportType,
		GeneratedAt: time.Now().UTC().Format(time.RFC3339), Method: method,
		Host: host,
		Model: modelInfo{
			ModelFamily: modelFamily, ModelRevision: modelRevision, WeightsSHA256: weightsSHA256,
			Variant: "fp16", Precision: "float16", GraphContractVersion: graphContract,
			ThresholdVersion: thresholdVersion, SourceManifestSHA256: manifestSHA,
			SourceManifestBytes: int64(len(manifestRaw)),
		},
		Fixture:           canonical.Info,
		CUDA:              *cudaOut,
		CPU:               *cpuOut,
		CrossProvider:     cross,
		ResolutionSummary: resAgg,
		MemoryGPU:         mem,
		Concurrency: concurrencyInfo{
			ConcurrentThroughputSupported: false,
			MultiEngineTested:             false,
			SerializationProbe:            cudaOut.ConcurrencyProbe,
			Reason:                        "the runtime serializes Generate calls on one engine with opMu; the two-call CUDA probe measures same-engine serialization only and does not establish concurrent throughput or multi-engine behavior",
		},
		Coverage: coverageInfo{
			CUDAGraphCapture:      coverageItem{Covered: false, Reason: "CUDA Graph capture is not implemented or enabled by this runtime path."},
			MultiImage:            coverageItem{Covered: false, Reason: "this report exercises single-image requests only."},
			MultiTurn:             coverageItem{Covered: false, Reason: "this report exercises single-turn chat requests only."},
			Video:                 coverageItem{Covered: false, Reason: "video inputs are not supported by this 4B image_qa artifact."},
			BatchInference:        coverageItem{Covered: false, Reason: "the runtime Generate API processes one request at a time; batch sizes >1 are not measured."},
			ConcurrentThroughput:  coverageItem{Covered: false, Reason: "same-engine calls serialize on opMu; concurrent throughput was not measured."},
			MultiEngineThroughput: coverageItem{Covered: false, Reason: "multi-engine concurrency was not tested in this single-process run."},
			CrossPlatform:         coverageItem{Covered: false, Reason: "only windows-x64 with CUDA12 ORT 1.32.0 was measured; darwin-arm64, linux-x64, CoreML, and CUDA13 are unmeasured."},
		},
		ProductionCodeChanged: false,
		ModelArtifactsChanged: false,
		ThresholdsChanged:     false,
		Limitations: []string{
			"Single-host observation on Windows x64 with an NVIDIA GeForce RTX 4070 Ti 12 GiB, one process, cold engine sessions for validation/long-output/resolution probes, greedy temperature=0 decoding only.",
			"Tail latency uses one warmup and 9 measured repeats per provider on the canonical 16-token window; nearest-rank p90/p99 with n=9 both equal the maximum, so this is not a statistically sufficient p95/p99 production latency distribution.",
			"Timing is observation-only: no latency SLO is asserted, no statistical significance test is performed, and CPU and CUDA timings are not presented as hardware-normalized performance.",
			"CUDA memory is whole-device nvidia-smi polling at 100 ms granularity; the sampled peak may miss sub-100 ms spikes and includes other device consumers above the recorded idle baseline.",
			"Concurrency coverage is limited to two same-engine CUDA calls serialized by the runtime opMu; true concurrent/multi-engine throughput, batching, CUDA Graph capture, and request pipelining are not supported or not measured.",
			"Resolution parity covers three single-image fixtures at 96x64, 192x128 and 320x240; multi-image, multi-turn, video, other batch sizes, and long-context 8190-token prompts are not covered.",
			"No production runtime code, model artifact, manifest, threshold, or frozen Phase 1-42 report was modified; this is an observation and stability evidence report only.",
			"Cross-platform evidence is absent: this run covers windows-x64 CUDA12 1.32.0 only; darwin-arm64, linux-x64, CoreML, and CUDA13 are unmeasured.",
			"Long output is one 128-token greedy run per provider from the canonical fixture; it is not a task-quality, multi-prompt, or real-dataset evaluation.",
		},
	}
	gate := buildGate(&rep)
	rep.Gate = gate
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
	fmt.Printf("OK schema=%s report_sha256=%s bytes=%d gate_all_passed=%v passed=%d/%d partial_coverage=%v recommended=%v adopted=%v\n",
		reportSchema, sha256Hex(raw), len(raw), gate.AllPassed, gate.PassedCount, gate.TotalCount, gate.PartialCoverage, gate.RecommendedForAdoption, gate.Adopted)
	fmt.Printf("cuda_tail_wall_p50_ms=%.3f p90_ms=%.3f p99_ms=%.3f long_tokens=%d long_sha=%s\n",
		cudaOut.TailLatency.WallMilliseconds.P50, cudaOut.TailLatency.WallMilliseconds.P90, cudaOut.TailLatency.WallMilliseconds.P99,
		cudaOut.LongOutput.GeneratedTokens, cudaOut.LongOutput.TokensSHA256)
	fmt.Printf("cpu_tail_wall_p50_ms=%.3f p90_ms=%.3f p99_ms=%.3f long_tokens=%d long_sha=%s\n",
		cpuOut.TailLatency.WallMilliseconds.P50, cpuOut.TailLatency.WallMilliseconds.P90, cpuOut.TailLatency.WallMilliseconds.P99,
		cpuOut.LongOutput.GeneratedTokens, cpuOut.LongOutput.TokensSHA256)
}

func buildFixtureRuntime() (fixtureRuntime, error) {
	img, err := png.Decode(bytes.NewReader(canonicalPNG))
	if err != nil {
		return fixtureRuntime{}, fmt.Errorf("decode canonical png: %w", err)
	}
	b := img.Bounds()
	if b.Dx() != 96 || b.Dy() != 64 {
		return fixtureRuntime{}, fmt.Errorf("canonical size=%dx%d want 96x64", b.Dx(), b.Dy())
	}
	raw := rawRGB(img)
	pngSHA := sha256Hex(canonicalPNG)
	rawSHA := sha256Hex(raw)
	if pngSHA != canonicalPNGSHA256 || rawSHA != canonicalRawSHA256 {
		return fixtureRuntime{}, fmt.Errorf("canonical sha mismatch raw=%s png=%s", rawSHA, pngSHA)
	}
	rgba := image.NewRGBA(image.Rect(0, 0, 96, 64))
	for i := 0; i < 96*64; i++ {
		rgba.Pix[i*4+0] = raw[i*3+0]
		rgba.Pix[i*4+1] = raw[i*3+1]
		rgba.Pix[i*4+2] = raw[i*3+2]
		rgba.Pix[i*4+3] = 255
	}
	return fixtureRuntime{
		Info: fixtureInfo{
			Name: canonicalName, Kind: canonicalKind, Seed: canonicalSeed,
			Width: 96, Height: 64, Prompt: canonicalPrompt,
			ImageRawRGBSHA256: rawSHA, FixturePNGSHA256: pngSHA,
			PromptTokens: canonicalPromptToks, ImageTokens: canonicalImageToks,
			PrefillChunks: canonicalPrefillChnk, FrozenTokens: append([]int(nil), frozenCanonicalTokens...),
		},
		Img: rgba,
	}, nil
}

func buildResolutionFixtures() ([]resolutionFixture, error) {
	canonical, err := buildFixtureRuntime()
	if err != nil {
		return nil, err
	}
	out := []resolutionFixture{{
		Name: canonicalName, Kind: canonicalKind, Prompt: canonicalPrompt, Seed: canonicalSeed,
		Width: 96, Height: 64, Img: canonical.Img,
		RawSHA: canonical.Info.ImageRawRGBSHA256, PNGSHA: canonical.Info.FixturePNGSHA256,
	}}
	specs := []struct {
		name, kind, prompt string
		seed               int64
		width, height      int
		rawSHA, pngSHA     string
	}{
		{"blocks_192x128_seed20261241", "blocks", "Count the colored blocks.", 20261241, 192, 128,
			"789f01e784bdc2277d7e54ce0c9dd7daa73d2a81e79e7246425251e69e86c11f", "6c2b3c3661d0a6906f88d36d213f1da3b1dfe5a78e48eb798f90d6a6cb47ece4"},
		{"stripes_320x240_seed20261242", "stripes", "What colors do you see?", 20261242, 320, 240,
			"a324ad89335bc3cfc99fb1d25bce8a0c8a8c75df34253cd030a4f82afcea47ac", "be9a54dabcc1389e22073fc9fb273e76d49e992b2c2f57b161a799e235cffc87"},
	}
	for _, sp := range specs {
		img := makeProcedural(sp.kind, sp.seed, sp.width, sp.height)
		pngBytes, err := encodePNG(img)
		if err != nil {
			return nil, err
		}
		raw := rawRGB(img)
		rawSHA, pngSHA := sha256Hex(raw), sha256Hex(pngBytes)
		if sp.rawSHA != "" && (rawSHA != sp.rawSHA || pngSHA != sp.pngSHA) {
			return nil, fmt.Errorf("procedural fixture %s sha mismatch raw=%s png=%s", sp.name, rawSHA, pngSHA)
		}
		out = append(out, resolutionFixture{
			Name: sp.name, Kind: sp.kind, Prompt: sp.prompt, Seed: sp.seed,
			Width: sp.width, Height: sp.height, Img: img, RawSHA: rawSHA, PNGSHA: pngSHA,
		})
	}
	return out, nil
}

func runProvider(provider string, policy vlm.ExecutionPolicy, modelDir, ortLib string, canonical fixtureRuntime, resFixtures []resolutionFixture, probeConcurrency bool) (*providerOutcome, error) {
	cfg := qwen3vl.DefaultConfig()
	cfg.SystemPrompt = ""
	cfg.ModelDir = modelDir
	cfg.OnnxRuntimeLibPath = ortLib
	cfg.Policy = policy
	cfg.SkipFileHashVerify = false
	cfg.Variant = "fp16"
	loadStart := time.Now()
	eng, err := qwen3vl.New(cfg)
	if err != nil {
		return nil, fmt.Errorf("load engine: %w", err)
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
	if err := checkExecution(ex, provider, policy); err != nil {
		return nil, err
	}
	out := &providerOutcome{Provider: provider, Policy: policyString(policy), Status: "passed", Execution: ex}
	// Canonical validation: 3-token greedy run must equal the frozen prefix.
	valRes, err := runChat(eng, canonical.Img, canonical.Info.Prompt, resMaxNewTokens)
	if err != nil {
		return nil, fmt.Errorf("validation: %w", err)
	}
	valExact := equalInts(valRes.Tokens, frozenCanonicalTokens)
	if !valExact || valRes.GeneratedTokens != resMaxNewTokens || valRes.FinishReason != "max_new_tokens" {
		return nil, fmt.Errorf("validation tokens=%v finish=%q want frozen %v max_new_tokens", valRes.Tokens, valRes.FinishReason, frozenCanonicalTokens)
	}
	if valRes.ImageTokens != canonicalImageToks || valRes.PromptTokens != canonicalPromptToks || valRes.PrefillChunks != canonicalPrefillChnk {
		return nil, fmt.Errorf("validation metadata prompt=%d image=%d chunks=%d want %d/%d/%d",
			valRes.PromptTokens, valRes.ImageTokens, valRes.PrefillChunks, canonicalPromptToks, canonicalImageToks, canonicalPrefillChnk)
	}
	out.Validation = validationInfo{
		MaxNewTokens: resMaxNewTokens, Tokens: append([]int(nil), valRes.Tokens...), TokensSHA256: tokenSequenceSHA(valRes.Tokens),
		FrozenTokensExact: valExact, PromptTokens: valRes.PromptTokens, ImageTokens: valRes.ImageTokens,
		GeneratedTokens: valRes.GeneratedTokens, PrefillChunks: valRes.PrefillChunks, FinishReason: valRes.FinishReason,
		PrefillDurationMS: round6(valRes.PrefillDurationMS), DecodeDurationMS: round6(valRes.DecodeDurationMS),
		WallSeconds: round6(valRes.WallSeconds), DecodeTokensPerSecond: round6(valRes.DecodeTokensPerSecond),
		Pass: valExact && valRes.GeneratedTokens == resMaxNewTokens,
	}
	// Tail latency: one warmup plus 9 measured repeats on the canonical 16-token window.
	tail, err := runTailLatency(eng, canonical.Img, canonical.Info.Prompt)
	if err != nil {
		return nil, fmt.Errorf("tail latency: %w", err)
	}
	out.TailLatency = tail
	// Long output: one 128-token greedy run.
	long, err := runLongOutput(eng, canonical.Img, canonical.Info.Prompt)
	if err != nil {
		return nil, fmt.Errorf("long output: %w", err)
	}
	out.LongOutput = long
	// Resolution parity: 3 single-image greedy runs of 3 tokens.
	for _, fx := range resFixtures {
		res, err := runChat(eng, fx.Img, fx.Prompt, resMaxNewTokens)
		if err != nil {
			return nil, fmt.Errorf("resolution %s: %w", fx.Name, err)
		}
		if res.GeneratedTokens != resMaxNewTokens || res.FinishReason != "max_new_tokens" || res.ImageTokens <= 0 || res.PromptTokens <= res.ImageTokens || res.PrefillChunks < 1 {
			return nil, fmt.Errorf("resolution %s unexpected usage tokens=%d finish=%q prompt=%d image=%d chunks=%d",
				fx.Name, res.GeneratedTokens, res.FinishReason, res.PromptTokens, res.ImageTokens, res.PrefillChunks)
		}
		pass := true
		if fx.Name == canonicalName {
			pass = equalInts(res.Tokens, frozenCanonicalTokens) && res.PromptTokens == canonicalPromptToks && res.ImageTokens == canonicalImageToks && res.PrefillChunks == canonicalPrefillChnk
		}
		out.Resolutions = append(out.Resolutions, resolutionRun{
			Name: fx.Name, Kind: fx.Kind, Seed: fx.Seed, Width: fx.Width, Height: fx.Height, Prompt: fx.Prompt,
			ImageRawRGBSHA256: fx.RawSHA, FixturePNGSHA256: fx.PNGSHA, MaxNewTokens: resMaxNewTokens,
			Tokens: append([]int(nil), res.Tokens...), TokensSHA256: tokenSequenceSHA(res.Tokens),
			PromptTokens: res.PromptTokens, ImageTokens: res.ImageTokens, GeneratedTokens: res.GeneratedTokens,
			PrefillChunks: res.PrefillChunks, FinishReason: res.FinishReason,
			PrefillDurationMS: round6(res.PrefillDurationMS), DecodeDurationMS: round6(res.DecodeDurationMS),
			WallSeconds: round6(res.WallSeconds), Pass: pass,
		})
	}
	if probeConcurrency {
		probe, err := runSerializationProbe(eng, canonical.Img, canonical.Info.Prompt)
		if err != nil {
			return nil, fmt.Errorf("serialization probe: %w", err)
		}
		out.ConcurrencyProbe = *probe
	}
	return out, nil
}

func runTailLatency(eng *qwen3vl.Engine, img image.Image, prompt string) (*tailLatency, error) {
	warm, err := runChat(eng, img, prompt, tailMaxNewTokens)
	if err != nil {
		return nil, fmt.Errorf("warmup: %w", err)
	}
	if warm.GeneratedTokens != tailMaxNewTokens || warm.FinishReason != "max_new_tokens" || !hasPrefix(warm.Tokens, frozenCanonicalTokens) {
		return nil, fmt.Errorf("warmup unexpected tokens=%v finish=%q", warm.Tokens, warm.FinishReason)
	}
	canonicalTokens := append([]int(nil), warm.Tokens...)
	tail := &tailLatency{
		MaxNewTokens: tailMaxNewTokens, WarmupRuns: tailWarmupRuns, Repeats: tailRepeats,
		WarmupTokensIdentical: true, CanonicalTokens: canonicalTokens,
		CanonicalTokensSHA256:    tokenSequenceSHA(canonicalTokens),
		CanonicalPrefixPreserved: hasPrefix(canonicalTokens, frozenCanonicalTokens),
	}
	allIdentical := true
	wallVals := make([]float64, 0, tailRepeats)
	prefillVals := make([]float64, 0, tailRepeats)
	decodeVals := make([]float64, 0, tailRepeats)
	tpsVals := make([]float64, 0, tailRepeats)
	for i := 0; i < tailRepeats; i++ {
		res, err := runChat(eng, img, prompt, tailMaxNewTokens)
		if err != nil {
			return nil, fmt.Errorf("repeat %d: %w", i+1, err)
		}
		if res.GeneratedTokens != tailMaxNewTokens || res.FinishReason != "max_new_tokens" {
			return nil, fmt.Errorf("repeat %d unexpected tokens=%d finish=%q", i+1, res.GeneratedTokens, res.FinishReason)
		}
		identical := equalInts(res.Tokens, canonicalTokens)
		if !identical {
			allIdentical = false
		}
		wallMS := durationMS(res.WallDuration)
		prefillMS := durationMS(res.PrefillDuration)
		decodeMS := durationMS(res.DecodeDuration)
		wallVals = append(wallVals, wallMS)
		prefillVals = append(prefillVals, prefillMS)
		decodeVals = append(decodeVals, decodeMS)
		tpsVals = append(tpsVals, res.DecodeTokensPerSecond)
		tail.Runs = append(tail.Runs, tailRun{
			Index: i + 1, TokensSHA256: tokenSequenceSHA(res.Tokens),
			TokensIdenticalToCanonical: identical,
			WallMilliseconds:           round6(wallMS), PrefillMilliseconds: round6(prefillMS),
			DecodeMilliseconds: round6(decodeMS), DecodeTokensPerSecond: round6(res.DecodeTokensPerSecond),
		})
	}
	tail.AllRunsTokenIdentical = allIdentical
	tail.WallMilliseconds = summarize(wallVals)
	tail.PrefillMilliseconds = summarize(prefillVals)
	tail.DecodeMilliseconds = summarize(decodeVals)
	tail.DecodeTokensPerSecond = summarize(tpsVals)
	tail.Pass = tail.AllRunsTokenIdentical && tail.CanonicalPrefixPreserved && tail.WallMilliseconds.Min > 0 &&
		tail.PrefillMilliseconds.Min > 0 && tail.DecodeMilliseconds.Min > 0 && tail.DecodeTokensPerSecond.Min > 0
	return tail, nil
}

func runLongOutput(eng *qwen3vl.Engine, img image.Image, prompt string) (*longOutput, error) {
	res, err := runChat(eng, img, prompt, longMaxNewTokens)
	if err != nil {
		return nil, err
	}
	prefixMatch := hasPrefix(res.Tokens, frozenCanonicalTokens)
	pass := res.GeneratedTokens == longMaxNewTokens && res.FinishReason == "max_new_tokens" && prefixMatch
	if !pass {
		return nil, fmt.Errorf("long output expected full %d tokens with frozen prefix, got tokens=%d finish=%q prefix=%v",
			longMaxNewTokens, res.GeneratedTokens, res.FinishReason, prefixMatch)
	}
	return &longOutput{
		MaxNewTokens: longMaxNewTokens, Tokens: append([]int(nil), res.Tokens...), TokensSHA256: tokenSequenceSHA(res.Tokens),
		GeneratedTokens: res.GeneratedTokens, PromptTokens: res.PromptTokens, ImageTokens: res.ImageTokens,
		PrefillChunks: res.PrefillChunks, FinishReason: res.FinishReason,
		PrefillDurationMS: round6(res.PrefillDurationMS), DecodeDurationMS: round6(res.DecodeDurationMS),
		WallSeconds: round6(res.WallSeconds), DecodeTokensPerSecond: round6(res.DecodeTokensPerSecond),
		CanonicalPrefixMatch: prefixMatch, Pass: pass,
	}, nil
}

func runSerializationProbe(eng *qwen3vl.Engine, img image.Image, prompt string) (*serializationProbe, error) {
	probe := &serializationProbe{Calls: serialCalls, MaxNewTokens: serialMaxNew}
	seqStart := time.Now()
	for i := 0; i < serialCalls; i++ {
		res, err := runChat(eng, img, prompt, serialMaxNew)
		if err != nil {
			return nil, fmt.Errorf("sequential call %d: %w", i+1, err)
		}
		probe.SequentialTokens = append(probe.SequentialTokens, append([]int(nil), res.Tokens...))
	}
	probe.SequentialWallSeconds = round6(time.Since(seqStart).Seconds())
	concStart := time.Now()
	results := make([][]int, serialCalls)
	errs := make([]error, serialCalls)
	var wg sync.WaitGroup
	for i := 0; i < serialCalls; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			res, err := runChat(eng, img, prompt, serialMaxNew)
			if err != nil {
				errs[idx] = err
				return
			}
			results[idx] = append([]int(nil), res.Tokens...)
		}(i)
	}
	wg.Wait()
	probe.ConcurrentWallSeconds = round6(time.Since(concStart).Seconds())
	for i, err := range errs {
		if err != nil {
			return nil, fmt.Errorf("concurrent call %d: %w", i+1, err)
		}
	}
	probe.ConcurrentTokens = results
	allFrozen := true
	for _, toks := range append(append([][]int(nil), probe.SequentialTokens...), probe.ConcurrentTokens...) {
		if !equalInts(toks, frozenCanonicalTokens) {
			allFrozen = false
		}
	}
	probe.AllTokensFrozen = allFrozen
	if probe.SequentialWallSeconds <= 0 {
		return nil, errors.New("non-positive sequential wall")
	}
	probe.ConcurrentOverSequential = round6(probe.ConcurrentWallSeconds / probe.SequentialWallSeconds)
	probe.Serialized = probe.ConcurrentOverSequential >= 0.5
	probe.Pass = allFrozen && probe.Serialized && probe.ConcurrentWallSeconds > 0
	if !probe.Pass {
		return nil, fmt.Errorf("probe failed all_frozen=%v ratio=%.6f sequential=%.6f concurrent=%.6f",
			allFrozen, probe.ConcurrentOverSequential, probe.SequentialWallSeconds, probe.ConcurrentWallSeconds)
	}
	return probe, nil
}

func runChat(eng *qwen3vl.Engine, img image.Image, prompt string, maxNew int) (*chatResult, error) {
	req := qwen3vl.ChatRequest{
		UserPrompt: prompt,
		Generation: vlm.Request{MaxNewTokens: maxNew, Temperature: 0},
	}
	start := time.Now()
	res, err := eng.Chat(context.Background(), img, req)
	wall := time.Since(start)
	if err != nil {
		return nil, err
	}
	if res.Usage.GeneratedTokens != len(res.TokenIDs) || len(res.TokenIDs) == 0 ||
		res.Usage.GeneratedTokens > maxNew || res.Usage.PrefillChunks < 1 ||
		res.Usage.PrefillDuration <= 0 || res.Usage.DecodeDuration <= 0 || wall <= 0 {
		return nil, fmt.Errorf("usage contract mismatch: usage=%+v tokens=%d wall=%v", res.Usage, len(res.TokenIDs), wall)
	}
	finish := string(res.FinishReason)
	if len(res.TokenIDs) == maxNew {
		if finish != "max_new_tokens" {
			return nil, fmt.Errorf("full-length finish_reason=%q want max_new_tokens", finish)
		}
	} else if finish != "stop" {
		return nil, fmt.Errorf("short finish_reason=%q want stop", finish)
	}
	decodeMS := durationMS(res.Usage.DecodeDuration)
	tps := 0.0
	if decodeMS > 0 {
		tps = float64(res.Usage.GeneratedTokens) / (decodeMS / 1000.0)
	}
	return &chatResult{
		Tokens: append([]int(nil), res.TokenIDs...), PromptTokens: res.Usage.PromptTokens,
		ImageTokens: res.Usage.ImageTokens, GeneratedTokens: res.Usage.GeneratedTokens,
		PrefillChunks: res.Usage.PrefillChunks, FinishReason: finish,
		PrefillDurationMS: durationMS(res.Usage.PrefillDuration), DecodeDurationMS: decodeMS,
		WallSeconds: wall.Seconds(), PrefillDuration: res.Usage.PrefillDuration,
		DecodeDuration: res.Usage.DecodeDuration, WallDuration: wall, DecodeTokensPerSecond: tps,
	}, nil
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
		Min: round6(minFloat(cp)), Max: round6(maxFloat(cp)), Mean: round6(mean),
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

func buildCrossProvider(cuda, cpu *providerOutcome) crossProvider {
	out := crossProvider{
		ValidationTokensMatch: equalInts(cuda.Validation.Tokens, cpu.Validation.Tokens),
		TailTokensMatch:       equalInts(cuda.TailLatency.CanonicalTokens, cpu.TailLatency.CanonicalTokens),
	}
	out.LongOutputTokensMatch = equalInts(cuda.LongOutput.Tokens, cpu.LongOutput.Tokens)
	out.LongOutputMatchedPrefix = matchedPrefix(cuda.LongOutput.Tokens, cpu.LongOutput.Tokens)
	out.LongOutputFirstMismatch = firstMismatch(cuda.LongOutput.Tokens, cpu.LongOutput.Tokens)
	out.ResolutionTokensMatch = true
	if len(cuda.Resolutions) != len(cpu.Resolutions) {
		out.ResolutionTokensMatch = false
		return out
	}
	for i := range cuda.Resolutions {
		if !equalInts(cuda.Resolutions[i].Tokens, cpu.Resolutions[i].Tokens) {
			out.ResolutionTokensMatch = false
		}
	}
	return out
}

func buildResolutionAggregate(cuda, cpu *providerOutcome) resolutionAggregate {
	agg := resolutionAggregate{
		FixtureCount:   len(cuda.Resolutions),
		AllTokensMatch: true, AllValidTermination: true, CanonicalFrozenPrefixPreserved: true,
	}
	if len(cuda.Resolutions) != len(cpu.Resolutions) || len(cuda.Resolutions) != 3 {
		agg.AllTokensMatch = false
		agg.AllValidTermination = false
		agg.CanonicalFrozenPrefixPreserved = false
		return agg
	}
	for i := range cuda.Resolutions {
		c, p := cuda.Resolutions[i], cpu.Resolutions[i]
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

func buildGate(rep *report) gateResult {
	cuda, cpu := &rep.CUDA, &rep.CPU
	allTailSHA := true
	for _, r := range append(append([]tailRun(nil), cuda.TailLatency.Runs...), cpu.TailLatency.Runs...) {
		if r.TokensSHA256 != cuda.TailLatency.CanonicalTokensSHA256 && r.TokensSHA256 != cpu.TailLatency.CanonicalTokensSHA256 {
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
	criteria := []gateCriterion{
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
	passed := 0
	failedIDs := make([]string, 0)
	for _, c := range criteria {
		if c.Pass {
			passed++
		} else {
			failedIDs = append(failedIDs, c.ID)
		}
	}
	allPassed := passed == len(criteria)
	blocking := []string{
		"draft evidence gate only: unsigned by the owner and not bound to an adoption or manifest change.",
		"coverage gaps remain: CUDA Graph capture, batching, multi-image/multi-turn/video, true concurrent/multi-engine throughput, and cross-platform evidence are not measured.",
		"tail latency sample size (9 measured repeats) is insufficient for production p95/p99 claims.",
	}
	if !allPassed {
		blocking = append([]string{"failed gate criteria: " + strings.Join(failedIDs, ",")}, blocking...)
	}
	return gateResult{
		GateVersion: gateVersion, Draft: true, Signed: false, Adopted: false,
		AdoptionStatus: adoptionStatus, PartialCoverage: true, CompletePerformanceGate: false,
		Criteria: criteria, PassedCount: passed, TotalCount: len(criteria), AllPassed: allPassed,
		RecommendedForAdoption: false, RecommendationIsBinding: false,
		BlockingReasons: blocking,
	}
}

func checkExecution(ex *executionInfo, provider string, policy vlm.ExecutionPolicy) error {
	if ex.Variant != "fp16" || ex.ActivationDType != "float16" || ex.GraphContractVersion != graphContract {
		return fmt.Errorf("variant/dtype/graph=%q/%q/%q want fp16/float16/%q", ex.Variant, ex.ActivationDType, ex.GraphContractVersion, graphContract)
	}
	if !strings.HasSuffix(ex.ModelArtifactID, "#manifest-sha256:"+sourceManifestSHA256) {
		return fmt.Errorf("model_artifact_id=%q does not bind manifest sha %s", ex.ModelArtifactID, sourceManifestSHA256)
	}
	if ex.ORTReportedVersion != ortVersionWant {
		return fmt.Errorf("ORT version=%q want %q", ex.ORTReportedVersion, ortVersionWant)
	}
	switch policy {
	case vlm.ExecutionRequireGPU:
		if ex.Provider != "cuda" || !ex.CUDAInitialized || !ex.StrictEP || ex.VisionProvider != "cuda" || ex.DecoderProvider != "cuda" || ex.EmbedProvider != "cpu" {
			return fmt.Errorf("CUDA placement mismatch: %+v", ex)
		}
	case vlm.ExecutionCPUOnly:
		if ex.Provider != "cpu" || ex.CUDAInitialized || ex.VisionProvider != "cpu" || ex.DecoderProvider != "cpu" || ex.EmbedProvider != "cpu" {
			return fmt.Errorf("CPU placement mismatch: %+v", ex)
		}
	default:
		return fmt.Errorf("unsupported policy %q", policy)
	}
	if provider == "" {
		return errors.New("empty provider label")
	}
	return nil
}

func collectHostInfo() (hostInfo, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, "nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits")
	out, err := cmd.Output()
	if err != nil {
		return hostInfo{}, fmt.Errorf("query GPU metadata via nvidia-smi: %w", err)
	}
	line := strings.TrimSpace(strings.Split(string(out), "\n")[0])
	parts := strings.Split(line, ",")
	if len(parts) != 3 {
		return hostInfo{}, fmt.Errorf("unexpected nvidia-smi metadata %q", line)
	}
	total, err := strconv.Atoi(strings.TrimSpace(parts[1]))
	if err != nil || total <= 0 {
		return hostInfo{}, fmt.Errorf("invalid nvidia-smi total memory %q", parts[1])
	}
	return hostInfo{
		OS: runtime.GOOS, Arch: runtime.GOARCH, LogicalCPUs: runtime.NumCPU(),
		GoVersion: runtime.Version(), GPUName: strings.TrimSpace(parts[0]),
		GPUTotalMemoryMiB: total, GPUDriverVersion: strings.TrimSpace(parts[2]),
	}, nil
}

func queryGPUUsedMiB() (int, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, "nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits")
	out, err := cmd.Output()
	if err != nil {
		return 0, err
	}
	line := strings.TrimSpace(strings.Split(string(out), "\n")[0])
	n, err := strconv.Atoi(line)
	if err != nil {
		return 0, fmt.Errorf("parse nvidia-smi memory.used %q: %w", line, err)
	}
	return n, nil
}

type gpuSampler struct {
	cancel    context.CancelFunc
	cmd       *exec.Cmd
	done      chan struct{}
	ready     chan struct{}
	readyOnce sync.Once
	mu        sync.Mutex
	max       int
	samples   int
	parseErr  error
}

func startGPUSampler(intervalMS int) (*gpuSampler, error) {
	ctx, cancel := context.WithCancel(context.Background())
	cmd := exec.CommandContext(ctx, "nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "--loop-ms="+strconv.Itoa(intervalMS))
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		cancel()
		return nil, err
	}
	cmd.Stderr = io.Discard
	if err := cmd.Start(); err != nil {
		cancel()
		return nil, err
	}
	s := &gpuSampler{cancel: cancel, cmd: cmd, done: make(chan struct{}), ready: make(chan struct{})}
	go func() {
		defer close(s.done)
		sc := bufio.NewScanner(stdout)
		for sc.Scan() {
			line := strings.TrimSpace(sc.Text())
			if line == "" {
				continue
			}
			n, parseErr := strconv.Atoi(line)
			s.mu.Lock()
			if parseErr != nil {
				if s.parseErr == nil {
					s.parseErr = fmt.Errorf("parse sampler line %q: %w", line, parseErr)
				}
			} else {
				s.samples++
				if n > s.max {
					s.max = n
				}
			}
			s.mu.Unlock()
			if parseErr == nil {
				s.readyOnce.Do(func() { close(s.ready) })
			}
		}
	}()
	select {
	case <-s.ready:
		return s, nil
	case <-s.done:
		_, _ = s.stop()
		return nil, errors.New("nvidia-smi sampler ended before first sample")
	case <-time.After(5 * time.Second):
		_, _ = s.stop()
		return nil, errors.New("timed out waiting for first nvidia-smi sample")
	}
}

func (s *gpuSampler) stop() (int, error) {
	if s == nil {
		return 0, errors.New("nil GPU sampler")
	}
	s.cancel()
	select {
	case <-s.done:
	case <-time.After(5 * time.Second):
		_ = s.cmd.Process.Kill()
		<-s.done
	}
	_ = s.cmd.Wait()
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.parseErr != nil {
		return 0, s.parseErr
	}
	if s.samples == 0 {
		return 0, errors.New("no GPU memory samples collected")
	}
	return s.max, nil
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
					r = byte(255-int(r))/2 + byte(r)/2
					g = byte(255-int(g))/2 + byte(g)/2
					b = byte(255-int(b))/2 + byte(b)/2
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
	return math.Round(v*1e6) / 1e6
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
	fmt.Fprintf(os.Stderr, "qwen3vl4bstability: "+format+"\n", args...)
	os.Exit(1)
}
