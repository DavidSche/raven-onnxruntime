// Command qwen3vl4bbench produces the frozen Phase 37 Qwen3-VL-4B FP16
// performance benchmark report using the published on-disk 4B manifest and
// Go vision/qwen3vl + ONNX Runtime (CPU and CUDA execution providers).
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
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"runtime/debug"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/DavidSche/raven-onnxruntime/vision/qwen3vl"
	"github.com/DavidSche/raven-onnxruntime/vision/vlm"
)

const (
	reportSchema = "m37-qwen3vl-4b-fp16-benchmark-report-v1"
	reportType   = "vlm_m37_qwen3vl_4b_fp16_performance_benchmark"
	method       = "live_go_runtime_windows_x64_rtx4070ti_12gib: subprocess_per_long_context_point, one_in_process_cuda_engine_and_one_cpu_engine_for_validation_decode_and_sequential_request_throughput; greedy_degree_0; whole_device_nvidia_smi_memory_polling"

	sourceManifestSHA256 = "5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782"
	sourceManifestBytes  = 14984
	expectedManifestVer  = "1.1.0"
	modelFamily          = "qwen3-vl"
	modelRevision        = "Qwen/Qwen3-VL-4B-Instruct@ebb281ec70b05090aa6165b016eac8ec08e71b17"
	weightsSHA256        = "0b6fede7f8ae1facb47bac46b1e1e68189aa9a5dacce38a6ce12ddf0966d3209"
	exportRecordSHA256   = "d5946abea1d683044f597859c62a414ba1c34c8cac788d423e2d38f20e250263"
	graphContract        = "3"
	thresholdVersion     = "m4-fp16-thresholds-v2"
	ortVersion           = "1.32.0"

	fixtureName    = "small_96x64"
	fixtureSeed    = 20261234
	fixtureHeight  = 64
	fixtureWidth   = 96
	fixturePrompt  = "What is in this image?"
	fixtureRawSHA  = "68610c152ba70d29e1dae1e9ac192f191612870d31cbb97e81fa226b35112bbc"
	fixturePNGSHA  = "c5d4fa12c6cbdd8d6b005c2d1cce889ff589decfe3979760a34de2c5106beb3e"
	frozenInputLen = 86
	frozenImageTok = 70
	frozenToken0   = 1986
	frozenToken1   = 2168
	frozenToken2   = 7952

	longPromptPrefix = "benchmark context token "
	longPromptSuffix = "What is in this image?"
	longRepeatStep   = 3
	longBaseTokens   = 86
	longMaxNew       = 2
	longOutputTokens = 2

	decodeMaxNew       = 32
	requestMaxNew      = 3
	requestCount       = 5
	memoryIntervalMS   = 100
	defaultReportPath  = "tools/vlm_m37/out/benchmark-report-fp16.json"
	concurrencyReason  = "vlm.Engine.Generate serializes calls with opMu; concurrent request throughput is unsupported/unmeasured and multi-engine concurrent 4B sessions are not attempted within the 12 GiB device envelope."
	defaultModelDir    = "models/vlm/qwen3-vl-4b-onnx"
	childCaseFlagName  = "long-case-repeat"
	childOutFlagName   = "long-case-out"
	childFlagSentinel  = -999999
	postCaseSettleTime = 300 * time.Millisecond
)

var longRepeats = []int{0, 100, 400, 700, 1000, 1500, 2000}

//go:embed fixtures/small_96x64.png
var fixturePNG []byte

type modelInfo struct {
	ModelFamily            string `json:"model_family"`
	ModelRevision          string `json:"model_revision"`
	WeightsSHA256          string `json:"weights_sha256"`
	SourceExportRecordSHA  string `json:"source_export_record_sha256"`
	GraphContractVersion   string `json:"graph_contract_version"`
	Variant                string `json:"variant"`
	Precision              string `json:"precision"`
	ThresholdVersion       string `json:"threshold_version"`
	ManifestSHA256         string `json:"manifest_sha256"`
	ManifestBytes          int64  `json:"manifest_bytes"`
	ManifestModelVersion   string `json:"manifest_model_version"`
	ManifestModelDirectory string `json:"manifest_model_directory"`
}

type hostInfo struct {
	OS                string `json:"os"`
	Arch              string `json:"arch"`
	LogicalCPUs       int    `json:"logical_cpus"`
	GoVersion         string `json:"go_version"`
	GPUName           string `json:"gpu_name"`
	GPUTotalMemoryMiB int    `json:"gpu_total_memory_mib"`
	GPUDriverVersion  string `json:"gpu_driver_version"`
}

type fixtureInfo struct {
	Name                   string  `json:"name"`
	Seed                   int     `json:"seed"`
	Height                 int     `json:"height"`
	Width                  int     `json:"width"`
	Prompt                 string  `json:"prompt"`
	ImageRawRGBSHA256      string  `json:"image_raw_rgb_sha256"`
	FixturePNGSHA256       string  `json:"fixture_png_sha256"`
	FrozenInputIDsShape    []int   `json:"frozen_input_ids_shape"`
	FrozenImageGridTHW     [][]int `json:"frozen_image_grid_thw"`
	FrozenPixelValuesShape []int   `json:"frozen_pixel_values_shape"`
	FrozenE2ETokens        []int   `json:"frozen_e2e_tokens"`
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
	FallbackReason       string  `json:"fallback_reason"`
	ModelArtifactID      string  `json:"model_artifact_id"`
	GraphContractVersion string  `json:"graph_contract_version"`
	Variant              string  `json:"variant"`
	ActivationDType      string  `json:"activation_dtype"`
	SessionInitSeconds   float64 `json:"session_init_seconds"`
	HashVerifyEnabled    bool    `json:"hash_verify_enabled"`
}

type validationInfo struct {
	Tokens            []int   `json:"tokens"`
	FrozenTokens      []int   `json:"frozen_tokens"`
	ExactMatch        bool    `json:"exact_match"`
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

type decodeBenchmark struct {
	Prompt             string  `json:"prompt"`
	MaxNewTokens       int     `json:"max_new_tokens"`
	Temperature        float64 `json:"temperature"`
	GeneratedTokens    int     `json:"generated_tokens"`
	FinishReason       string  `json:"finish_reason"`
	Tokens             []int   `json:"tokens"`
	TokensSHA256       string  `json:"tokens_sha256"`
	PrefillDurationMS  float64 `json:"prefill_duration_ms"`
	DecodeDurationMS   float64 `json:"decode_duration_ms"`
	WallSeconds        float64 `json:"wall_seconds"`
	DecodeTokensPerSec float64 `json:"decode_tokens_per_second"`
	Pass               bool    `json:"pass"`
}

type requestThroughputRun struct {
	Tokens            []int   `json:"tokens"`
	TokensSHA256      string  `json:"tokens_sha256"`
	PrefillDurationMS float64 `json:"prefill_duration_ms"`
	DecodeDurationMS  float64 `json:"decode_duration_ms"`
	WallSeconds       float64 `json:"wall_seconds"`
}

type requestThroughput struct {
	Prompt                   string                 `json:"prompt"`
	MaxNewTokens             int                    `json:"max_new_tokens"`
	Requests                 int                    `json:"requests"`
	Runs                     []requestThroughputRun `json:"runs"`
	TotalWallSeconds         float64                `json:"total_wall_seconds"`
	RequestsPerSecond        float64                `json:"requests_per_second"`
	GeneratedTokensPerSecond float64                `json:"generated_tokens_per_second"`
	Pass                     bool                   `json:"pass"`
}

type providerReport struct {
	Execution  executionInfo     `json:"execution"`
	Validation validationInfo    `json:"validation"`
	Decode     decodeBenchmark   `json:"decode"`
	Requests   requestThroughput `json:"requests"`
}

type longContextCase struct {
	Name                    string  `json:"name"`
	Repeat                  int     `json:"repeat"`
	PromptPrefix            string  `json:"prompt_prefix"`
	PromptSuffix            string  `json:"prompt_suffix"`
	MaxNewTokens            int     `json:"max_new_tokens"`
	PromptTokens            int     `json:"prompt_tokens"`
	ImageTokens             int     `json:"image_tokens"`
	TextPromptTokens        int     `json:"text_prompt_tokens"`
	PrefillChunks           int     `json:"prefill_chunks"`
	GeneratedTokens         int     `json:"generated_tokens"`
	FinishReason            string  `json:"finish_reason"`
	Tokens                  []int   `json:"tokens"`
	TokensSHA256            string  `json:"tokens_sha256"`
	EngineInitSeconds       float64 `json:"engine_init_seconds"`
	PrefillDurationMS       float64 `json:"prefill_duration_ms"`
	DecodeDurationMS        float64 `json:"decode_duration_ms"`
	WallSeconds             float64 `json:"wall_seconds"`
	SampledPeakGPUMemoryMiB int     `json:"sampled_peak_gpu_memory_mib"`
	PostCaseGPUMemoryMiB    int     `json:"post_case_gpu_memory_mib"`
	Pass                    bool    `json:"pass"`
}

type gpuMemoryInfo struct {
	IdleBeforeMiB        int `json:"idle_before_mib"`
	InProcessCUDAPeakMiB int `json:"in_process_cuda_peak_mib"`
	SampleIntervalMS     int `json:"sample_interval_ms"`
}

type concurrencyInfo struct {
	Supported bool   `json:"supported"`
	Measured  bool   `json:"measured"`
	Reason    string `json:"reason"`
}

type crossProvider struct {
	ValidationTokensMatch bool `json:"validation_tokens_match"`
	DecodeTokensMatch     bool `json:"decode_tokens_match"`
}

type report struct {
	Schema        string            `json:"schema"`
	ReportType    string            `json:"report_type"`
	GeneratedAt   string            `json:"generated_at"`
	Method        string            `json:"method"`
	Host          hostInfo          `json:"host"`
	Model         modelInfo         `json:"model"`
	Fixture       fixtureInfo       `json:"fixture"`
	CUDA          providerReport    `json:"cuda"`
	CPU           providerReport    `json:"cpu"`
	LongContext   []longContextCase `json:"long_context"`
	MemoryGPU     gpuMemoryInfo     `json:"memory_gpu"`
	Concurrency   concurrencyInfo   `json:"concurrency"`
	CrossProvider crossProvider     `json:"cross_provider"`
	Pass          bool              `json:"pass"`
	Limitations   []string          `json:"limitations"`
}

func main() {
	modelDir := flag.String("model-dir", envOr("RAVEN_VLM_MODEL_DIR", defaultModelDir), "Qwen3-VL-4B artifact directory")
	ortLib := flag.String("ort-lib", envOr("RAVEN_ORT_LIB_PATH", ""), "ONNX Runtime DLL/so (must expose CUDAExecutionProvider)")
	outPath := flag.String("out", defaultReportPath, "output report JSON path")
	childRepeat := flag.Int(childCaseFlagName, childFlagSentinel, "internal: run one long-context point in this process")
	childOut := flag.String(childOutFlagName, "", "internal: child long-context result JSON path")
	flag.Parse()

	if *childRepeat != childFlagSentinel {
		if err := runLongCaseChild(*modelDir, *ortLib, *childRepeat, *childOut); err != nil {
			fatal("long case child repeat=%d: %v", *childRepeat, err)
		}
		return
	}
	if strings.TrimSpace(*ortLib) == "" {
		fatal("ORT library path is empty (set -ort-lib or RAVEN_ORT_LIB_PATH)")
	}
	if err := runParent(*modelDir, *ortLib, *outPath); err != nil {
		fatal("%v", err)
	}
}

func runParent(modelDir, ortLib, outPath string) error {
	modelAbs, err := filepath.Abs(modelDir)
	if err != nil {
		return fmt.Errorf("resolve model dir: %w", err)
	}
	manifestPath := filepath.Join(modelAbs, "manifest.json")
	manifestRaw, err := os.ReadFile(manifestPath)
	if err != nil {
		return fmt.Errorf("read manifest: %w", err)
	}
	manifestSHA := sha256Hex(manifestRaw)
	if manifestSHA != sourceManifestSHA256 {
		return fmt.Errorf("manifest sha256=%s want %s", manifestSHA, sourceManifestSHA256)
	}
	if len(manifestRaw) != sourceManifestBytes {
		return fmt.Errorf("manifest bytes=%d want %d", len(manifestRaw), sourceManifestBytes)
	}
	img, rawSHA, pngSHA, err := loadFixture()
	if err != nil {
		return fmt.Errorf("load fixture: %w", err)
	}
	if rawSHA != fixtureRawSHA || pngSHA != fixturePNGSHA {
		return fmt.Errorf("fixture hashes raw=%s png=%s do not match frozen constants", rawSHA, pngSHA)
	}
	host, err := collectHostInfo()
	if err != nil {
		return err
	}
	idleBefore, err := queryGPUUsedMiB()
	if err != nil {
		return fmt.Errorf("query idle GPU memory: %w", err)
	}

	longCases := make([]longContextCase, 0, len(longRepeats))
	for _, repeat := range longRepeats {
		c, err := runLongCaseSubprocess(modelAbs, ortLib, repeat, host.GPUTotalMemoryMiB, idleBefore)
		if err != nil {
			return fmt.Errorf("long context repeat=%d: %w", repeat, err)
		}
		longCases = append(longCases, c)
		fmt.Printf("LONG repeat=%d prompt_tokens=%d chunks=%d init_s=%.3f prefill_ms=%.3f decode_ms=%.3f wall_s=%.3f peak_gpu_mib=%d post_gpu_mib=%d\n",
			c.Repeat, c.PromptTokens, c.PrefillChunks, c.EngineInitSeconds, c.PrefillDurationMS, c.DecodeDurationMS, c.WallSeconds, c.SampledPeakGPUMemoryMiB, c.PostCaseGPUMemoryMiB)
	}

	cudaSampler, err := startGPUSampler(memoryIntervalMS)
	if err != nil {
		return fmt.Errorf("start CUDA phase GPU sampler: %w", err)
	}
	cuda, err := runProvider(ortLib, modelAbs, img, vlm.ExecutionRequireGPU)
	cudaPeak, stopErr := cudaSampler.stop()
	if err != nil {
		return fmt.Errorf("CUDA provider run: %w", err)
	}
	if stopErr != nil {
		return fmt.Errorf("CUDA phase GPU sampler: %w", stopErr)
	}
	debug.FreeOSMemory()
	cpu, err := runProvider(ortLib, modelAbs, img, vlm.ExecutionCPUOnly)
	if err != nil {
		return fmt.Errorf("CPU provider run: %w", err)
	}

	limitations := []string{
		"Live Go vision/vlm benchmark on one Windows x64 host (NVIDIA GeForce RTX 4070 Ti, 12 GiB) with the canonical 96x64 fixture; it is a performance benchmark, not task-quality or multi-image evidence.",
		"Each long-context point runs in a fresh subprocess with manifest hash verification enabled and generates 2 greedy tokens; timings measure single-image prefill scaling, not sustained long-output decode, and avoid ORT arena carry-over.",
		"Peak GPU memory is whole-device nvidia-smi memory.used sampled at 100 ms, not a per-process allocator peak; 6086-token context already approached the 12 GiB device limit and took about 64 s, so 7586/8192-token contexts were not benchmarked.",
		"Decode throughput uses 32 greedy tokens and sequential request throughput uses five canonical 3-token requests on one engine; vlm.Engine.Generate serializes calls with opMu, so concurrent request throughput is unsupported/unmeasured and multi-engine concurrency is not attempted on a 12 GiB device.",
		"Cross-provider 32-token equality is recorded as cross_provider.decode_tokens_match but only the frozen canonical 3-token validation is a parity gate; CPU FP16 is a baseline reference, not an optimized CPU deployment target.",
		"INT8/INT4 variants, CUDA graph capture, multi-image/multi-turn/video inputs, long-context beyond 6086 tokens, and non-Windows/CoreML platforms are not measured in this report.",
		"Model weights, ONNX graphs, M6 golden values, thresholds and the published Phase 35 manifest were not modified; the report binds the unchanged 4B manifest SHA 5d71b019...d782.",
	}
	cross := crossProvider{
		ValidationTokensMatch: equalInts(cuda.Validation.Tokens, cpu.Validation.Tokens),
		DecodeTokensMatch:     equalInts(cuda.Decode.Tokens, cpu.Decode.Tokens),
	}
	rep := report{
		Schema:      reportSchema,
		ReportType:  reportType,
		GeneratedAt: time.Now().UTC().Format(time.RFC3339),
		Method:      method,
		Host:        host,
		Model: modelInfo{
			ModelFamily:            modelFamily,
			ModelRevision:          modelRevision,
			WeightsSHA256:          weightsSHA256,
			SourceExportRecordSHA:  exportRecordSHA256,
			GraphContractVersion:   graphContract,
			Variant:                "fp16",
			Precision:              "fp16",
			ThresholdVersion:       thresholdVersion,
			ManifestSHA256:         manifestSHA,
			ManifestBytes:          int64(len(manifestRaw)),
			ManifestModelVersion:   expectedManifestVer,
			ManifestModelDirectory: modelAbs,
		},
		Fixture: fixtureInfo{
			Name:                   fixtureName,
			Seed:                   fixtureSeed,
			Height:                 fixtureHeight,
			Width:                  fixtureWidth,
			Prompt:                 fixturePrompt,
			ImageRawRGBSHA256:      rawSHA,
			FixturePNGSHA256:       pngSHA,
			FrozenInputIDsShape:    []int{1, frozenInputLen},
			FrozenImageGridTHW:     [][]int{{1, 14, 20}},
			FrozenPixelValuesShape: []int{280, 1536},
			FrozenE2ETokens:        []int{frozenToken0, frozenToken1, frozenToken2},
		},
		CUDA:        cuda,
		CPU:         cpu,
		LongContext: longCases,
		MemoryGPU: gpuMemoryInfo{
			IdleBeforeMiB:        idleBefore,
			InProcessCUDAPeakMiB: cudaPeak,
			SampleIntervalMS:     memoryIntervalMS,
		},
		Concurrency: concurrencyInfo{
			Supported: false,
			Measured:  false,
			Reason:    concurrencyReason,
		},
		CrossProvider: cross,
		Limitations:   limitations,
	}
	rep.Pass = cuda.Validation.Pass && cpu.Validation.Pass && cuda.Decode.Pass && cpu.Decode.Pass &&
		cuda.Requests.Pass && cpu.Requests.Pass && cross.ValidationTokensMatch && allLongCasesPass(longCases) &&
		!rep.Concurrency.Supported && !rep.Concurrency.Measured && len(rep.Limitations) == 7
	if !rep.Pass {
		raw, _ := json.MarshalIndent(rep, "", "  ")
		fmt.Fprintln(os.Stderr, string(raw))
		return errors.New("benchmark validation failed; report not written")
	}
	raw, err := json.MarshalIndent(rep, "", "  ")
	if err != nil {
		return fmt.Errorf("marshal report: %w", err)
	}
	raw = append(raw, '\n')
	if err := os.MkdirAll(filepath.Dir(outPath), 0o755); err != nil {
		return fmt.Errorf("create report dir: %w", err)
	}
	if err := os.WriteFile(outPath, raw, 0o644); err != nil {
		return fmt.Errorf("write report: %w", err)
	}
	fmt.Printf("OK schema=%s report_sha256=%s manifest_sha256=%s pass=%v cuda_decode_tps=%.3f cpu_decode_tps=%.3f decode_tokens_match=%v long_points=%d\n",
		reportSchema, sha256Hex(raw), manifestSHA, rep.Pass, cuda.Decode.DecodeTokensPerSec, cpu.Decode.DecodeTokensPerSec, cross.DecodeTokensMatch, len(longCases))
	return nil
}

func runLongCaseChild(modelDir, ortLib string, repeat int, outPath string) error {
	if !isAllowedRepeat(repeat) {
		return fmt.Errorf("unsupported repeat %d", repeat)
	}
	if strings.TrimSpace(ortLib) == "" {
		return errors.New("ORT library path is empty")
	}
	if strings.TrimSpace(outPath) == "" {
		return errors.New("child output path is empty")
	}
	modelAbs, err := filepath.Abs(modelDir)
	if err != nil {
		return fmt.Errorf("resolve model dir: %w", err)
	}
	manifestPath := filepath.Join(modelAbs, "manifest.json")
	manifestRaw, err := os.ReadFile(manifestPath)
	if err != nil {
		return fmt.Errorf("read manifest: %w", err)
	}
	if got := sha256Hex(manifestRaw); got != sourceManifestSHA256 {
		return fmt.Errorf("manifest sha256=%s want %s", got, sourceManifestSHA256)
	}
	img, rawSHA, pngSHA, err := loadFixture()
	if err != nil {
		return fmt.Errorf("load fixture: %w", err)
	}
	if rawSHA != fixtureRawSHA || pngSHA != fixturePNGSHA {
		return errors.New("fixture hashes do not match frozen constants")
	}
	cfg := qwen3vl.DefaultConfig()
	cfg.ModelDir = modelAbs
	cfg.OnnxRuntimeLibPath = ortLib
	cfg.Policy = vlm.ExecutionRequireGPU
	cfg.SystemPrompt = ""
	cfg.MaxTextLen = 8192
	cfg.MaxNewTokens = 64
	cfg.SkipFileHashVerify = false
	initStart := time.Now()
	eng, err := qwen3vl.New(cfg)
	initSeconds := time.Since(initStart).Seconds()
	if err != nil {
		return fmt.Errorf("engine init: %w", err)
	}
	defer func() { _ = eng.Destroy() }()
	info := eng.ExecutionInfo()
	if err := checkExecution(executionInfo{
		Policy:               string(info.Policy),
		Provider:             info.Provider,
		ORTReportedVersion:   info.ORTReportedVersion,
		CUDAInitialized:      info.CUDAInitialized,
		StrictEP:             info.StrictEP,
		VisionProvider:       info.VisionProvider,
		EmbedProvider:        info.EmbedProvider,
		DecoderProvider:      info.DecoderProvider,
		FallbackReason:       info.FallbackReason,
		ModelArtifactID:      info.ModelArtifactID,
		GraphContractVersion: info.GraphContractVersion,
		Variant:              info.Variant,
		ActivationDType:      info.ActivationDType,
		SessionInitSeconds:   round6(initSeconds),
		HashVerifyEnabled:    true,
	}, vlm.ExecutionRequireGPU); err != nil {
		return fmt.Errorf("execution placement check: %w", err)
	}
	prompt := strings.Repeat(longPromptPrefix, repeat) + longPromptSuffix
	start := time.Now()
	res, err := eng.Chat(context.Background(), img, qwen3vl.ChatRequest{
		UserPrompt: prompt,
		Generation: vlm.Request{MaxNewTokens: longMaxNew, Temperature: 0},
	})
	wall := time.Since(start).Seconds()
	if err != nil {
		return fmt.Errorf("generation: %w", err)
	}
	c := longContextCase{
		Name:              fmt.Sprintf("repeat_%d", repeat),
		Repeat:            repeat,
		PromptPrefix:      longPromptPrefix,
		PromptSuffix:      longPromptSuffix,
		MaxNewTokens:      longMaxNew,
		PromptTokens:      res.Usage.PromptTokens,
		ImageTokens:       res.Usage.ImageTokens,
		TextPromptTokens:  res.Usage.PromptTokens - res.Usage.ImageTokens,
		PrefillChunks:     res.Usage.PrefillChunks,
		GeneratedTokens:   res.Usage.GeneratedTokens,
		FinishReason:      string(res.FinishReason),
		Tokens:            append([]int(nil), res.TokenIDs...),
		EngineInitSeconds: round6(initSeconds),
		PrefillDurationMS: round6(durationMS(res.Usage.PrefillDuration)),
		DecodeDurationMS:  round6(durationMS(res.Usage.DecodeDuration)),
		WallSeconds:       round6(wall),
	}
	c.TokensSHA256 = tokensSHA(c.Tokens)
	if err := validateLongCaseBasics(&c); err != nil {
		return err
	}
	raw, err := json.Marshal(c)
	if err != nil {
		return fmt.Errorf("marshal child result: %w", err)
	}
	if err := os.WriteFile(outPath, raw, 0o644); err != nil {
		return fmt.Errorf("write child result: %w", err)
	}
	return nil
}

func runLongCaseSubprocess(modelAbs, ortLib string, repeat, gpuTotalMiB, idleBefore int) (longContextCase, error) {
	exe, err := os.Executable()
	if err != nil {
		return longContextCase{}, fmt.Errorf("resolve executable: %w", err)
	}
	tmp, err := os.CreateTemp("", "qwen3vl4bbench-long-*.json")
	if err != nil {
		return longContextCase{}, fmt.Errorf("create child output temp: %w", err)
	}
	tmpPath := tmp.Name()
	if err := tmp.Close(); err != nil {
		_ = os.Remove(tmpPath)
		return longContextCase{}, fmt.Errorf("close child output temp: %w", err)
	}
	defer func() { _ = os.Remove(tmpPath) }()
	sampler, err := startGPUSampler(memoryIntervalMS)
	if err != nil {
		return longContextCase{}, fmt.Errorf("start GPU sampler: %w", err)
	}
	cmd := exec.Command(exe,
		"-model-dir", modelAbs,
		"-ort-lib", ortLib,
		"-"+childCaseFlagName, strconv.Itoa(repeat),
		"-"+childOutFlagName, tmpPath,
	)
	out, runErr := cmd.CombinedOutput()
	peak, stopErr := sampler.stop()
	if runErr != nil {
		return longContextCase{}, fmt.Errorf("child failed: %w: %s", runErr, tailString(string(out), 1200))
	}
	if stopErr != nil {
		return longContextCase{}, fmt.Errorf("GPU sampler: %w", stopErr)
	}
	raw, err := os.ReadFile(tmpPath)
	if err != nil {
		return longContextCase{}, fmt.Errorf("read child result: %w", err)
	}
	var c longContextCase
	if err := json.Unmarshal(raw, &c); err != nil {
		return longContextCase{}, fmt.Errorf("parse child result: %w", err)
	}
	if c.Repeat != repeat || c.Name != fmt.Sprintf("repeat_%d", repeat) {
		return longContextCase{}, fmt.Errorf("child result repeat/name mismatch: %d/%q", c.Repeat, c.Name)
	}
	time.Sleep(postCaseSettleTime)
	post, err := queryGPUUsedMiB()
	if err != nil {
		return longContextCase{}, fmt.Errorf("query post-case GPU memory: %w", err)
	}
	if peak <= 0 || peak > gpuTotalMiB {
		return longContextCase{}, fmt.Errorf("sampled peak GPU memory %d MiB outside (0,%d]", peak, gpuTotalMiB)
	}
	if post < 0 || post > gpuTotalMiB {
		return longContextCase{}, fmt.Errorf("post-case GPU memory %d MiB outside [0,%d]", post, gpuTotalMiB)
	}
	if peak < idleBefore || post >= peak {
		return longContextCase{}, fmt.Errorf("GPU memory envelope invalid: idle=%d peak=%d post=%d", idleBefore, peak, post)
	}
	c.SampledPeakGPUMemoryMiB = peak
	c.PostCaseGPUMemoryMiB = post
	c.Pass = validateLongCaseBasics(&c) == nil
	if !c.Pass {
		return longContextCase{}, fmt.Errorf("child long case validation failed after memory attach: %+v", c)
	}
	return c, nil
}

func validateLongCaseBasics(c *longContextCase) error {
	if c == nil {
		return errors.New("nil long case")
	}
	if c.Name != fmt.Sprintf("repeat_%d", c.Repeat) {
		return fmt.Errorf("long case name=%q repeat=%d", c.Name, c.Repeat)
	}
	if !isAllowedRepeat(c.Repeat) {
		return fmt.Errorf("long case repeat=%d not in frozen list", c.Repeat)
	}
	if c.PromptPrefix != longPromptPrefix || c.PromptSuffix != longPromptSuffix || c.MaxNewTokens != longMaxNew {
		return fmt.Errorf("long case prompt identity mismatch: %+v", *c)
	}
	wantPrompt := longBaseTokens + longRepeatStep*c.Repeat
	if c.PromptTokens != wantPrompt || c.ImageTokens != frozenImageTok || c.TextPromptTokens != wantPrompt-frozenImageTok {
		return fmt.Errorf("long case repeat=%d token counts prompt=%d image=%d text=%d want prompt=%d", c.Repeat, c.PromptTokens, c.ImageTokens, c.TextPromptTokens, wantPrompt)
	}
	wantChunks := (c.PromptTokens + 1023) / 1024
	if c.PrefillChunks != wantChunks {
		return fmt.Errorf("long case repeat=%d prefill_chunks=%d want %d", c.Repeat, c.PrefillChunks, wantChunks)
	}
	if c.GeneratedTokens != longOutputTokens || c.FinishReason != "max_new_tokens" || len(c.Tokens) != longOutputTokens {
		return fmt.Errorf("long case repeat=%d output mismatch gen=%d reason=%q tokens=%v", c.Repeat, c.GeneratedTokens, c.FinishReason, c.Tokens)
	}
	if c.TokensSHA256 == "" || c.TokensSHA256 != tokensSHA(c.Tokens) {
		return fmt.Errorf("long case repeat=%d tokens_sha256 mismatch", c.Repeat)
	}
	if !(c.EngineInitSeconds > 0) || !(c.PrefillDurationMS > 0) || !(c.DecodeDurationMS > 0) || !(c.WallSeconds > 0) {
		return fmt.Errorf("long case repeat=%d has non-positive timing", c.Repeat)
	}
	return nil
}

func allLongCasesPass(cases []longContextCase) bool {
	if len(cases) != len(longRepeats) {
		return false
	}
	for i := range cases {
		if cases[i].Repeat != longRepeats[i] || !cases[i].Pass {
			return false
		}
	}
	return true
}

func runProvider(ortLib, modelAbs string, img image.Image, policy vlm.ExecutionPolicy) (providerReport, error) {
	cfg := qwen3vl.DefaultConfig()
	cfg.ModelDir = modelAbs
	cfg.OnnxRuntimeLibPath = ortLib
	cfg.Policy = policy
	cfg.SystemPrompt = ""
	cfg.MaxTextLen = 8192
	cfg.MaxNewTokens = 64
	cfg.SkipFileHashVerify = false
	initStart := time.Now()
	eng, err := qwen3vl.New(cfg)
	initSeconds := time.Since(initStart).Seconds()
	if err != nil {
		return providerReport{}, err
	}
	defer func() { _ = eng.Destroy() }()
	info := eng.ExecutionInfo()
	ex := executionInfo{
		Policy:               policyString(info.Policy),
		Provider:             info.Provider,
		ORTReportedVersion:   info.ORTReportedVersion,
		CUDAInitialized:      info.CUDAInitialized,
		StrictEP:             info.StrictEP,
		VisionProvider:       info.VisionProvider,
		EmbedProvider:        info.EmbedProvider,
		DecoderProvider:      info.DecoderProvider,
		FallbackReason:       info.FallbackReason,
		ModelArtifactID:      info.ModelArtifactID,
		GraphContractVersion: info.GraphContractVersion,
		Variant:              info.Variant,
		ActivationDType:      info.ActivationDType,
		SessionInitSeconds:   round6(initSeconds),
		HashVerifyEnabled:    true,
	}
	if err := checkExecution(ex, policy); err != nil {
		return providerReport{}, fmt.Errorf("execution placement check: %w", err)
	}
	if info.ORTReportedVersion != ortVersion {
		return providerReport{}, fmt.Errorf("ORT version=%q want %s", info.ORTReportedVersion, ortVersion)
	}
	ctx := context.Background()
	frozen := []int{frozenToken0, frozenToken1, frozenToken2}
	valStart := time.Now()
	valRes, err := eng.Chat(ctx, img, qwen3vl.ChatRequest{
		UserPrompt: fixturePrompt,
		Generation: vlm.Request{MaxNewTokens: 3, Temperature: 0},
	})
	if err != nil {
		return providerReport{}, fmt.Errorf("validation generation: %w", err)
	}
	valWall := time.Since(valStart).Seconds()
	val := validationInfo{
		Tokens:            append([]int(nil), valRes.TokenIDs...),
		FrozenTokens:      append([]int(nil), frozen...),
		ExactMatch:        equalInts(valRes.TokenIDs, frozen),
		PromptTokens:      valRes.Usage.PromptTokens,
		ImageTokens:       valRes.Usage.ImageTokens,
		GeneratedTokens:   valRes.Usage.GeneratedTokens,
		PrefillChunks:     valRes.Usage.PrefillChunks,
		FinishReason:      string(valRes.FinishReason),
		PrefillDurationMS: round6(durationMS(valRes.Usage.PrefillDuration)),
		DecodeDurationMS:  round6(durationMS(valRes.Usage.DecodeDuration)),
		WallSeconds:       round6(valWall),
	}
	val.Pass = val.ExactMatch && val.PromptTokens == frozenInputLen && val.ImageTokens == frozenImageTok &&
		val.GeneratedTokens == 3 && val.PrefillChunks == 1 && val.FinishReason == "max_new_tokens" &&
		val.PrefillDurationMS > 0 && val.DecodeDurationMS > 0 && val.WallSeconds > 0

	decStart := time.Now()
	decRes, err := eng.Chat(ctx, img, qwen3vl.ChatRequest{
		UserPrompt: fixturePrompt,
		Generation: vlm.Request{MaxNewTokens: decodeMaxNew, Temperature: 0},
	})
	if err != nil {
		return providerReport{}, fmt.Errorf("decode benchmark generation: %w", err)
	}
	decWall := time.Since(decStart).Seconds()
	decTokens := append([]int(nil), decRes.TokenIDs...)
	dec := decodeBenchmark{
		Prompt:            fixturePrompt,
		MaxNewTokens:      decodeMaxNew,
		Temperature:       0,
		GeneratedTokens:   decRes.Usage.GeneratedTokens,
		FinishReason:      string(decRes.FinishReason),
		Tokens:            decTokens,
		TokensSHA256:      tokensSHA(decTokens),
		PrefillDurationMS: round6(durationMS(decRes.Usage.PrefillDuration)),
		DecodeDurationMS:  round6(durationMS(decRes.Usage.DecodeDuration)),
		WallSeconds:       round6(decWall),
	}
	if dec.GeneratedTokens > 1 && dec.DecodeDurationMS > 0 {
		dec.DecodeTokensPerSec = round6(float64(dec.GeneratedTokens-1) / (dec.DecodeDurationMS / 1000.0))
	}
	dec.Pass = dec.GeneratedTokens == decodeMaxNew && dec.FinishReason == "max_new_tokens" &&
		len(dec.Tokens) == decodeMaxNew && dec.TokensSHA256 == tokensSHA(dec.Tokens) &&
		dec.PrefillDurationMS > 0 && dec.DecodeDurationMS > 0 && dec.WallSeconds > 0 && dec.DecodeTokensPerSec > 0

	runs := make([]requestThroughputRun, 0, requestCount)
	var totalRaw float64
	for i := 0; i < requestCount; i++ {
		start := time.Now()
		r, err := eng.Chat(ctx, img, qwen3vl.ChatRequest{
			UserPrompt: fixturePrompt,
			Generation: vlm.Request{MaxNewTokens: requestMaxNew, Temperature: 0},
		})
		if err != nil {
			return providerReport{}, fmt.Errorf("request throughput run %d: %w", i, err)
		}
		wall := time.Since(start).Seconds()
		if !equalInts(r.TokenIDs, frozen) {
			return providerReport{}, fmt.Errorf("request throughput run %d tokens=%v want %v", i, r.TokenIDs, frozen)
		}
		if r.Usage.GeneratedTokens != requestMaxNew || r.FinishReason != vlm.FinishMaxTokens {
			return providerReport{}, fmt.Errorf("request throughput run %d usage/finish=%d/%q unexpected", i, r.Usage.GeneratedTokens, r.FinishReason)
		}
		totalRaw += wall
		run := requestThroughputRun{
			Tokens:            append([]int(nil), r.TokenIDs...),
			TokensSHA256:      tokensSHA(r.TokenIDs),
			PrefillDurationMS: round6(durationMS(r.Usage.PrefillDuration)),
			DecodeDurationMS:  round6(durationMS(r.Usage.DecodeDuration)),
			WallSeconds:       round6(wall),
		}
		if !(run.PrefillDurationMS > 0) || !(run.DecodeDurationMS > 0) || !(run.WallSeconds > 0) {
			return providerReport{}, fmt.Errorf("request throughput run %d has non-positive timing", i)
		}
		runs = append(runs, run)
	}
	throughput := requestThroughput{
		Prompt:           fixturePrompt,
		MaxNewTokens:     requestMaxNew,
		Requests:         requestCount,
		Runs:             runs,
		TotalWallSeconds: round6(totalRaw),
	}
	if throughput.TotalWallSeconds > 0 {
		throughput.RequestsPerSecond = round6(float64(throughput.Requests) / throughput.TotalWallSeconds)
		throughput.GeneratedTokensPerSecond = round6(float64(throughput.Requests*requestMaxNew) / throughput.TotalWallSeconds)
	}
	throughput.Pass = len(throughput.Runs) == requestCount && throughput.TotalWallSeconds > 0 &&
		throughput.RequestsPerSecond > 0 && throughput.GeneratedTokensPerSecond > 0
	for i := range throughput.Runs {
		if !equalInts(throughput.Runs[i].Tokens, frozen) || throughput.Runs[i].TokensSHA256 != tokensSHA(frozen) {
			throughput.Pass = false
		}
	}
	fmt.Printf("PROVIDER policy=%s init_s=%.3f validation_exact=%v decode_tps=%.3f requests_per_s=%.3f generated_tps=%.3f\n",
		ex.Policy, ex.SessionInitSeconds, val.ExactMatch, dec.DecodeTokensPerSec, throughput.RequestsPerSecond, throughput.GeneratedTokensPerSecond)
	return providerReport{Execution: ex, Validation: val, Decode: dec, Requests: throughput}, nil
}

func checkExecution(ex executionInfo, policy vlm.ExecutionPolicy) error {
	if ex.Variant != "fp16" || ex.ActivationDType != "float16" || ex.GraphContractVersion != graphContract {
		return fmt.Errorf("variant/dtype/graph=%q/%q/%q unexpected", ex.Variant, ex.ActivationDType, ex.GraphContractVersion)
	}
	if ex.ORTReportedVersion != ortVersion {
		return fmt.Errorf("ort version=%q want %s", ex.ORTReportedVersion, ortVersion)
	}
	if ex.FallbackReason != "" {
		return fmt.Errorf("fallback_reason=%q want empty", ex.FallbackReason)
	}
	if ex.Policy != policyString(policy) {
		return fmt.Errorf("policy=%q want %q", ex.Policy, policyString(policy))
	}
	if !strings.HasSuffix(ex.ModelArtifactID, "#manifest-sha256:"+sourceManifestSHA256) {
		return fmt.Errorf("model_artifact_id=%q does not bind manifest sha", ex.ModelArtifactID)
	}
	if !(ex.SessionInitSeconds > 0) || !ex.HashVerifyEnabled {
		return fmt.Errorf("invalid init evidence: seconds=%v hash_verify=%v", ex.SessionInitSeconds, ex.HashVerifyEnabled)
	}
	switch policy {
	case vlm.ExecutionRequireGPU:
		if ex.Provider != "cuda" || !ex.CUDAInitialized || !ex.StrictEP || ex.VisionProvider != "cuda" || ex.DecoderProvider != "cuda" || ex.EmbedProvider != "cpu" {
			return fmt.Errorf("CUDA placement mismatch: %+v", ex)
		}
	case vlm.ExecutionCPUOnly:
		if ex.Provider != "cpu" || ex.CUDAInitialized || ex.StrictEP || ex.VisionProvider != "cpu" || ex.DecoderProvider != "cpu" || ex.EmbedProvider != "cpu" {
			return fmt.Errorf("CPU placement mismatch: %+v", ex)
		}
	default:
		return fmt.Errorf("unsupported policy %q", policy)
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
		OS:                runtime.GOOS,
		Arch:              runtime.GOARCH,
		LogicalCPUs:       runtime.NumCPU(),
		GoVersion:         runtime.Version(),
		GPUName:           strings.TrimSpace(parts[0]),
		GPUTotalMemoryMiB: total,
		GPUDriverVersion:  strings.TrimSpace(parts[2]),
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

func loadFixture() (image.Image, string, string, error) {
	img, err := pngDecode(fixturePNG)
	if err != nil {
		return nil, "", "", fmt.Errorf("decode fixture png: %w", err)
	}
	b := img.Bounds()
	if b.Dx() != fixtureWidth || b.Dy() != fixtureHeight {
		return nil, "", "", fmt.Errorf("fixture size=%dx%d want %dx%d", b.Dx(), b.Dy(), fixtureWidth, fixtureHeight)
	}
	raw := make([]byte, 0, fixtureWidth*fixtureHeight*3)
	for y := b.Min.Y; y < b.Max.Y; y++ {
		for x := b.Min.X; x < b.Max.X; x++ {
			r, g, bl, _ := img.At(x, y).RGBA()
			raw = append(raw, byte(r>>8), byte(g>>8), byte(bl>>8))
		}
	}
	rgba := image.NewRGBA(image.Rect(0, 0, fixtureWidth, fixtureHeight))
	for i := 0; i < fixtureWidth*fixtureHeight; i++ {
		rgba.Pix[i*4+0] = raw[i*3+0]
		rgba.Pix[i*4+1] = raw[i*3+1]
		rgba.Pix[i*4+2] = raw[i*3+2]
		rgba.Pix[i*4+3] = 255
	}
	return rgba, sha256Hex(raw), sha256Hex(fixturePNG), nil
}

func pngDecode(raw []byte) (image.Image, error) {
	return png.Decode(bytes.NewReader(raw))
}

func isAllowedRepeat(repeat int) bool {
	for _, r := range longRepeats {
		if r == repeat {
			return true
		}
	}
	return false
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

func tokensSHA(tokens []int) string {
	raw, _ := json.Marshal(tokens)
	return sha256Hex(raw)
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

func tailString(s string, max int) string {
	if len(s) <= max {
		return s
	}
	return s[len(s)-max:]
}

func fatal(format string, args ...any) {
	fmt.Fprintf(os.Stderr, "qwen3vl4bbench: "+format+"\n", args...)
	os.Exit(1)
}
