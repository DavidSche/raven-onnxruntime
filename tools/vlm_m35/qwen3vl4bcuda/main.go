// Command qwen3vl4bcuda validates the self-exported Qwen3-VL-4B FP16 ONNX
// artifact on the CUDA execution provider using the Go vision/vlm runtime and
// records a frozen L5 token-parity + timing benchmark report.
package main

import (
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
	reportSchema = "m35-qwen3vl-4b-cuda-report-v1"
	reportType   = "vlm_m35_qwen3vl_4b_cuda_validation"
	method       = "live_go_runtime_cpu_and_cuda_inference_on_phase34_fp16_artifact"

	baseManifestSHA256 = "dfdd92258192bd83660586d080a5904a5bdd64b41fb481673ae359f47adb0531"
	modelFamily        = "qwen3-vl"
	modelRevision      = "Qwen/Qwen3-VL-4B-Instruct@ebb281ec70b05090aa6165b016eac8ec08e71b17"
	weightsSHA256      = "0b6fede7f8ae1facb47bac46b1e1e68189aa9a5dacce38a6ce12ddf0966d3209"
	exportRecordSHA256 = "d5946abea1d683044f597859c62a414ba1c34c8cac788d423e2d38f20e250263"
	graphContract      = "3"
	thresholdVersion   = "m4-fp16-thresholds-v2"

	fixtureName       = "small_96x64"
	fixtureSeed       = 20261234
	fixtureHeight     = 64
	fixtureWidth      = 96
	fixturePrompt     = "What is in this image?"
	fixtureRawRGBSHA  = "68610c152ba70d29e1dae1e9ac192f191612870d31cbb97e81fa226b35112bbc"
	frozenInputLen    = 86
	frozenImageTokens = 70
	frozenGridT       = 1
	frozenGridH       = 14
	frozenGridW       = 20
	frozenPixelRows   = 280
	frozenPixelWidth  = 1536
	frozenToken0      = 1986
	frozenToken1      = 2168
	frozenToken2      = 7952
)

//go:embed fixtures/small_96x64.png
var fixturePNG []byte

const defaultReportPath = "tools/vlm_m35/out/cuda-report-fp16-L5-e2e.json"

type modelInfo struct {
	ModelFamily           string `json:"model_family"`
	ModelRevision         string `json:"model_revision"`
	WeightsSHA256         string `json:"weights_sha256"`
	SourceExportRecordSHA string `json:"source_export_record_sha256"`
	GraphContractVersion  string `json:"graph_contract_version"`
	Variant               string `json:"variant"`
	Precision             string `json:"precision"`
	ThresholdVersion      string `json:"threshold_version"`
	BaseManifestSHA256    string `json:"base_manifest_sha256"`
	BaseManifestBytes     int64  `json:"base_manifest_bytes"`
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
	Variant              string  `json:"variant"`
	ActivationDType      string  `json:"activation_dtype"`
	GraphContractVersion string  `json:"graph_contract_version"`
	ModelArtifactID      string  `json:"model_artifact_id"`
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

type benchRun struct {
	Tokens            []int   `json:"tokens"`
	WallSeconds       float64 `json:"wall_seconds"`
	PrefillDurationMS float64 `json:"prefill_duration_ms"`
	DecodeDurationMS  float64 `json:"decode_duration_ms"`
}

type benchmarkInfo struct {
	Repeat                  int        `json:"repeat"`
	Runs                    []benchRun `json:"runs"`
	MedianWallSeconds       float64    `json:"median_wall_seconds"`
	MedianPrefillDurationMS float64    `json:"median_prefill_duration_ms"`
	MedianDecodeDurationMS  float64    `json:"median_decode_duration_ms"`
}

type providerReport struct {
	Execution  executionInfo  `json:"execution"`
	Validation validationInfo `json:"validation"`
	Benchmark  benchmarkInfo  `json:"benchmark"`
}

type report struct {
	Schema             string         `json:"schema"`
	ReportType         string         `json:"report_type"`
	GeneratedAt        string         `json:"generated_at"`
	Method             string         `json:"method"`
	BaseManifestSHA256 string         `json:"base_manifest_sha256"`
	Model              modelInfo      `json:"model"`
	Fixture            fixtureInfo    `json:"fixture"`
	CUDA               providerReport `json:"cuda"`
	CPUBaseline        providerReport `json:"cpu_baseline"`
	Pass               bool           `json:"pass"`
	Limitations        []string       `json:"limitations"`
}

func main() {
	modelDir := flag.String("model-dir", envOr("RAVEN_VLM_MODEL_DIR", "models/vlm/qwen3-vl-4b-onnx"), "Qwen3-VL-4B artifact directory")
	ortLib := flag.String("ort-lib", envOr("RAVEN_ORT_LIB_PATH", ""), "ONNX Runtime DLL/so (must expose CUDAExecutionProvider)")
	outPath := flag.String("out", defaultReportPath, "output report JSON path")
	repeat := flag.Int("repeat", 3, "benchmark repeat count per provider (>= 1)")
	flag.Parse()
	if *repeat < 1 {
		fatal("repeat must be >= 1")
	}
	if strings.TrimSpace(*ortLib) == "" {
		fatal("ORT library path is empty (set -ort-lib or RAVEN_ORT_LIB_PATH)")
	}
	modelAbs, err := filepath.Abs(*modelDir)
	if err != nil {
		fatal("resolve model dir: %v", err)
	}
	manifestPath := filepath.Join(modelAbs, "manifest.json")
	manifestRaw, err := os.ReadFile(manifestPath)
	if err != nil {
		fatal("read manifest: %v", err)
	}
	manifestSHA := sha256Hex(manifestRaw)
	if manifestSHA != baseManifestSHA256 {
		fatal("manifest sha256=%s want Phase 34 base %s (regenerate from base manifest before producing the frozen Phase 35 report)", manifestSHA, baseManifestSHA256)
	}
	img, rawSHA, pngSHA, err := loadFixture()
	if err != nil {
		fatal("load fixture: %v", err)
	}
	if rawSHA != fixtureRawRGBSHA {
		fatal("fixture raw RGB sha256=%s want %s", rawSHA, fixtureRawRGBSHA)
	}

	cuda, err := runProvider(*ortLib, modelAbs, img, vlm.ExecutionRequireGPU, *repeat)
	if err != nil {
		fatal("CUDA provider run: %v", err)
	}
	debug.FreeOSMemory()
	cpu, err := runProvider(*ortLib, modelAbs, img, vlm.ExecutionCPUOnly, *repeat)
	if err != nil {
		fatal("CPU baseline run: %v", err)
	}

	rep := report{
		Schema:             reportSchema,
		ReportType:         reportType,
		GeneratedAt:        time.Now().UTC().Format(time.RFC3339),
		Method:             method,
		BaseManifestSHA256: manifestSHA,
		Model: modelInfo{
			ModelFamily:           modelFamily,
			ModelRevision:         modelRevision,
			WeightsSHA256:         weightsSHA256,
			SourceExportRecordSHA: exportRecordSHA256,
			GraphContractVersion:  graphContract,
			Variant:               "fp16",
			Precision:             "fp16",
			ThresholdVersion:      thresholdVersion,
			BaseManifestSHA256:    manifestSHA,
			BaseManifestBytes:     int64(len(manifestRaw)),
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
			FrozenImageGridTHW:     [][]int{{frozenGridT, frozenGridH, frozenGridW}},
			FrozenPixelValuesShape: []int{frozenPixelRows, frozenPixelWidth},
			FrozenE2ETokens:        []int{frozenToken0, frozenToken1, frozenToken2},
		},
		CUDA:        cuda,
		CPUBaseline: cpu,
		Limitations: []string{
			"Validation covers the single deterministic 64x96 fixture (seed 20261234) and 3-step greedy token parity [1986, 2168, 7952] against the frozen Phase 34 L5 report; it is not a full task/quality benchmark.",
			"Timing is a cold-session, single-image, 3-generated-token benchmark using Go vision/vlm on one Windows x64 RTX 4070 Ti host; it does not measure long-context prefill, multi-image, concurrent requests, throughput, or peak VRAM.",
			"The CPU baseline uses ExecutionCPUOnly with the FP16 artifact and the slowness reflects CPU execution of FP16 graphs; it is a parity/timing reference, not an optimized CPU deployment target.",
			"Only the FP16 variant on CPU and CUDA execution providers is validated; INT8/INT4 quantization variants, CUDA graph capture, CUDA memory-footprint measurement, and non-Windows platforms remain unimplemented.",
			"Manifest hash verification is enabled in both provider runs; execution.session_init_seconds includes session creation and file hash verification, while benchmark runs measure warm in-session execution after the validation run.",
		},
	}
	rep.Pass = cuda.Validation.Pass && cpu.Validation.Pass && cuda.Benchmark.Repeat > 0 && cpu.Benchmark.Repeat > 0
	if !rep.Pass {
		raw, _ := json.MarshalIndent(rep, "", "  ")
		fmt.Fprintln(os.Stderr, string(raw))
		fatal("validation/benchmark failed; report not written")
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
	fmt.Printf("OK schema=%s report_sha256=%s base_manifest_sha256=%s\n", reportSchema, sha256Hex(raw), manifestSHA)
	fmt.Printf("cuda tokens=%v exact=%v prompt=%d image=%d prefill_ms=%.3f decode_ms=%.3f wall_s=%.3f\n",
		cuda.Validation.Tokens, cuda.Validation.ExactMatch, cuda.Validation.PromptTokens, cuda.Validation.ImageTokens,
		cuda.Validation.PrefillDurationMS, cuda.Validation.DecodeDurationMS, cuda.Validation.WallSeconds)
	fmt.Printf("cpu  tokens=%v exact=%v prompt=%d image=%d prefill_ms=%.3f decode_ms=%.3f wall_s=%.3f\n",
		cpu.Validation.Tokens, cpu.Validation.ExactMatch, cpu.Validation.PromptTokens, cpu.Validation.ImageTokens,
		cpu.Validation.PrefillDurationMS, cpu.Validation.DecodeDurationMS, cpu.Validation.WallSeconds)
}

func runProvider(ortLib, modelDir string, img image.Image, policy vlm.ExecutionPolicy, repeat int) (providerReport, error) {
	cfg := qwen3vl.DefaultConfig()
	cfg.SystemPrompt = ""
	cfg.ModelDir = modelDir
	cfg.OnnxRuntimeLibPath = ortLib
	cfg.Policy = policy
	cfg.SkipFileHashVerify = false
	loadStart := time.Now()
	eng, err := qwen3vl.New(cfg)
	if err != nil {
		return providerReport{}, err
	}
	defer func() { _ = eng.Destroy() }()
	loadSeconds := time.Since(loadStart).Seconds()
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
		Variant:              info.Variant,
		ActivationDType:      info.ActivationDType,
		GraphContractVersion: info.GraphContractVersion,
		ModelArtifactID:      info.ModelArtifactID,
		SessionInitSeconds:   round6(loadSeconds),
		HashVerifyEnabled:    true,
	}
	if err := checkExecution(ex, policy); err != nil {
		return providerReport{}, fmt.Errorf("execution placement check: %w", err)
	}
	if info.ORTReportedVersion != "1.32.0" {
		return providerReport{}, fmt.Errorf("ORT version=%q want 1.32.0", info.ORTReportedVersion)
	}

	req := qwen3vl.ChatRequest{
		UserPrompt: fixturePrompt,
		Generation: vlm.Request{MaxNewTokens: 3, Temperature: 0},
	}
	ctx := context.Background()
	valStart := time.Now()
	res, err := eng.Chat(ctx, img, req)
	if err != nil {
		return providerReport{}, fmt.Errorf("validation generation: %w", err)
	}
	valWall := time.Since(valStart).Seconds()
	frozen := []int{frozenToken0, frozenToken1, frozenToken2}
	exact := equalInts(res.TokenIDs, frozen)
	val := validationInfo{
		Tokens:            append([]int(nil), res.TokenIDs...),
		FrozenTokens:      append([]int(nil), frozen...),
		ExactMatch:        exact,
		PromptTokens:      res.Usage.PromptTokens,
		ImageTokens:       res.Usage.ImageTokens,
		GeneratedTokens:   res.Usage.GeneratedTokens,
		PrefillChunks:     res.Usage.PrefillChunks,
		FinishReason:      string(res.FinishReason),
		PrefillDurationMS: round6(durationMS(res.Usage.PrefillDuration)),
		DecodeDurationMS:  round6(durationMS(res.Usage.DecodeDuration)),
		WallSeconds:       round6(valWall),
	}
	val.Pass = exact && val.PromptTokens == frozenInputLen && val.ImageTokens == frozenImageTokens &&
		val.GeneratedTokens == 3 && val.PrefillChunks == 1 && val.FinishReason == "max_new_tokens" &&
		val.PrefillDurationMS > 0 && val.DecodeDurationMS > 0 && val.WallSeconds > 0

	runs := make([]benchRun, 0, repeat)
	for i := 0; i < repeat; i++ {
		start := time.Now()
		r, err := eng.Chat(ctx, img, req)
		if err != nil {
			return providerReport{}, fmt.Errorf("benchmark run %d: %w", i, err)
		}
		wall := time.Since(start).Seconds()
		if !equalInts(r.TokenIDs, frozen) {
			return providerReport{}, fmt.Errorf("benchmark run %d tokens=%v want %v", i, r.TokenIDs, frozen)
		}
		br := benchRun{
			Tokens:            append([]int(nil), r.TokenIDs...),
			WallSeconds:       round6(wall),
			PrefillDurationMS: round6(durationMS(r.Usage.PrefillDuration)),
			DecodeDurationMS:  round6(durationMS(r.Usage.DecodeDuration)),
		}
		if br.WallSeconds <= 0 || br.PrefillDurationMS <= 0 || br.DecodeDurationMS <= 0 {
			return providerReport{}, fmt.Errorf("benchmark run %d produced non-positive timing: %+v", i, br)
		}
		runs = append(runs, br)
	}
	bench := benchmarkInfo{
		Repeat:                  repeat,
		Runs:                    runs,
		MedianWallSeconds:       round6(medianRuns(runs, func(r benchRun) float64 { return r.WallSeconds })),
		MedianPrefillDurationMS: round6(medianRuns(runs, func(r benchRun) float64 { return r.PrefillDurationMS })),
		MedianDecodeDurationMS:  round6(medianRuns(runs, func(r benchRun) float64 { return r.DecodeDurationMS })),
	}
	fmt.Printf("provider=%s load_with_hash_verify_s=%.3f strict_ep=%v\n", info.Provider, loadSeconds, info.StrictEP)
	return providerReport{Execution: ex, Validation: val, Benchmark: bench}, nil
}

func checkExecution(ex executionInfo, policy vlm.ExecutionPolicy) error {
	if ex.Variant != "fp16" || ex.ActivationDType != "float16" || ex.GraphContractVersion != graphContract {
		return fmt.Errorf("variant/dtype/graph=%q/%q/%q unexpected", ex.Variant, ex.ActivationDType, ex.GraphContractVersion)
	}
	if !strings.HasSuffix(ex.ModelArtifactID, "#manifest-sha256:"+baseManifestSHA256) {
		return fmt.Errorf("model_artifact_id=%q does not bind base manifest sha", ex.ModelArtifactID)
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
	return nil
}

func loadFixture() (image.Image, string, string, error) {
	img, err := png.Decode(strings.NewReader(string(fixturePNG)))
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
	fmt.Fprintf(os.Stderr, "qwen3vl4bcuda: "+format+"\n", args...)
	os.Exit(1)
}
