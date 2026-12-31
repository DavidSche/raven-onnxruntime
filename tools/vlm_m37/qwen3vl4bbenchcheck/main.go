// Command qwen3vl4bbenchcheck validates the frozen Phase 37 Qwen3-VL-4B FP16
// performance benchmark report in pure Go (no Python/ONNX/ORT dependency) and
// optionally binds it to the unchanged published Phase 35 FP16 manifest.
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
	defaultReportPath = "tools/vlm_m37/out/benchmark-report-fp16.json"
	reportSchema      = "m37-qwen3vl-4b-fp16-benchmark-report-v1"
	reportType        = "vlm_m37_qwen3vl_4b_fp16_performance_benchmark"
	method            = "live_go_runtime_windows_x64_rtx4070ti_12gib: subprocess_per_long_context_point, one_in_process_cuda_engine_and_one_cpu_engine_for_validation_decode_and_sequential_request_throughput; greedy_degree_0; whole_device_nvidia_smi_memory_polling"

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
	expectedGPUKind      = "NVIDIA GeForce RTX 4070 Ti"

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

	longPromptPrefix  = "benchmark context token "
	longPromptSuffix  = "What is in this image?"
	longRepeatStep    = 3
	longBaseTokens    = 86
	longMaxNew        = 2
	decodeMaxNew      = 32
	requestMaxNew     = 3
	requestCount      = 5
	memoryIntervalMS  = 100
	limitationCount   = 7
	concurrencyReason = "vlm.Engine.Generate serializes calls with opMu; concurrent request throughput is unsupported/unmeasured and multi-engine concurrent 4B sessions are not attempted within the 12 GiB device envelope."

	phase34ReportSHA   = "c1eb99ec3dbdf4aafa49d35e3972a7b8f83b07a20df3baa2bd42b792bd807cff"
	phase34ReportBytes = 211798
	phase35ReportSHA   = "671b352fc28c3cbb63c23a6f2b136549e7a95f67d5df5ff39dacd1c85c9e4306"
	phase35ReportBytes = 6688

	sourceDecoderSHA     = "fbeaa4a7fa493fea9c58c89c814fa1c07345288b3541726da43864d1905f636e"
	sourceDecoderBytes   = 765660
	sourceDecoderDataSHA = "40b4528e8b106332adb14aa0602715e2eabea3991785852a78decee58ba89cf7"
	sourceDecoderDataLen = 8044544000
)

var longRepeats = []int{0, 100, 400, 700, 1000, 1500, 2000}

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

type manifestFile struct {
	SHA256 string `json:"sha256"`
	Bytes  int64  `json:"bytes"`
}

type manifestReport struct {
	SHA256 string `json:"sha256"`
	Bytes  int64  `json:"bytes"`
	Pass   bool   `json:"pass"`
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

func main() {
	reportPath := flag.String("report", defaultReportPath, "frozen Phase 37 benchmark report path")
	expectedSHA := flag.String("expected-sha256", "", "expected report SHA-256 (optional but recommended)")
	manifestPath := flag.String("manifest", "", "published Qwen3-VL-4B manifest path (optional)")
	expectedManifestSHA := flag.String("expected-manifest-sha256", "", "expected manifest SHA-256 (requires -manifest)")
	flag.Parse()
	if err := run(*reportPath, *expectedSHA, *manifestPath, *expectedManifestSHA); err != nil {
		fmt.Fprintf(os.Stderr, "qwen3vl4bbenchcheck: %v\n", err)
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
	schema, err := peekSchema(raw)
	if err != nil {
		return err
	}
	if schema != reportSchema {
		return fmt.Errorf("unsupported report schema %q", schema)
	}
	var rep report
	if err := strictDecode(raw, &rep); err != nil {
		return err
	}
	if err := validateReport(&rep); err != nil {
		return err
	}
	fmt.Printf("OK schema=%s report_sha256=%s bytes=%d pass=%v cuda_validation_exact=%v cpu_validation_exact=%v cuda_decode_tps=%.3f cpu_decode_tps=%.3f decode_tokens_match=%v long_points=%d\n",
		rep.Schema, sha, len(raw), rep.Pass, rep.CUDA.Validation.ExactMatch, rep.CPU.Validation.ExactMatch,
		rep.CUDA.Decode.DecodeTokensPerSec, rep.CPU.Decode.DecodeTokensPerSec, rep.CrossProvider.DecodeTokensMatch, len(rep.LongContext))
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

func peekSchema(raw []byte) (string, error) {
	var head struct {
		Schema string `json:"schema"`
	}
	if err := json.Unmarshal(raw, &head); err != nil {
		return "", fmt.Errorf("parse report schema: %w", err)
	}
	return head.Schema, nil
}

func strictDecode(raw []byte, v any) error {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(v); err != nil {
		return fmt.Errorf("strict decode: %w", err)
	}
	var trailing any
	if err := dec.Decode(&trailing); err != io.EOF {
		return errors.New("trailing JSON content after report object")
	}
	return nil
}

func validateReport(r *report) error {
	if r.Schema != reportSchema || r.ReportType != reportType || r.Method != method {
		return fmt.Errorf("unexpected schema/type/method: %q/%q/%q", r.Schema, r.ReportType, r.Method)
	}
	if !validRFC3339(r.GeneratedAt) {
		return fmt.Errorf("invalid generated_at %q", r.GeneratedAt)
	}
	if err := validateHost(r.Host); err != nil {
		return err
	}
	if err := validateModel(r.Model); err != nil {
		return err
	}
	if err := validateFixture(r.Fixture); err != nil {
		return err
	}
	if err := validateProvider(&r.CUDA, true); err != nil {
		return fmt.Errorf("cuda provider: %w", err)
	}
	if err := validateProvider(&r.CPU, false); err != nil {
		return fmt.Errorf("cpu provider: %w", err)
	}
	if err := validateLongCases(r.LongContext, r.Host.GPUTotalMemoryMiB, r.MemoryGPU.IdleBeforeMiB); err != nil {
		return err
	}
	if err := validateMemory(r.MemoryGPU, r.Host.GPUTotalMemoryMiB); err != nil {
		return err
	}
	if r.Concurrency.Supported || r.Concurrency.Measured || r.Concurrency.Reason != concurrencyReason {
		return fmt.Errorf("concurrency block unsupported/max-contract mismatch: %+v", r.Concurrency)
	}
	wantCrossVal := equalInts(r.CUDA.Validation.Tokens, r.CPU.Validation.Tokens)
	if !r.CrossProvider.ValidationTokensMatch || r.CrossProvider.ValidationTokensMatch != wantCrossVal {
		return fmt.Errorf("cross_provider.validation_tokens_match=%v wish computed %v", r.CrossProvider.ValidationTokensMatch, wantCrossVal)
	}
	wantCrossDec := equalInts(r.CUDA.Decode.Tokens, r.CPU.Decode.Tokens)
	if r.CrossProvider.DecodeTokensMatch != wantCrossDec {
		return fmt.Errorf("cross_provider.decode_tokens_match=%v wish computed %v", r.CrossProvider.DecodeTokensMatch, wantCrossDec)
	}
	if err := validateLimitations(r.Limitations); err != nil {
		return err
	}
	if !r.Pass {
		return errors.New("report pass=false")
	}
	return nil
}

func validateHost(h hostInfo) error {
	if h.OS != "windows" || h.Arch != "amd64" || h.LogicalCPUs <= 0 {
		return fmt.Errorf("unexpected host os/arch/cpus: %q/%q/%d", h.OS, h.Arch, h.LogicalCPUs)
	}
	if !strings.HasPrefix(h.GoVersion, "go") || len(h.GoVersion) < 3 {
		return fmt.Errorf("unexpected go_version %q", h.GoVersion)
	}
	if h.GPUName != expectedGPUKind {
		return fmt.Errorf("gpu_name=%q want %q", h.GPUName, expectedGPUKind)
	}
	if h.GPUTotalMemoryMiB < 11000 || h.GPUTotalMemoryMiB > 14000 {
		return fmt.Errorf("gpu_total_memory_mib=%d outside 12 GiB envelope", h.GPUTotalMemoryMiB)
	}
	if strings.TrimSpace(h.GPUDriverVersion) == "" {
		return errors.New("gpu_driver_version is empty")
	}
	return nil
}

func validateModel(m modelInfo) error {
	if m.ModelFamily != modelFamily || m.ModelRevision != modelRevision || m.WeightsSHA256 != weightsSHA256 ||
		m.SourceExportRecordSHA != exportRecordSHA256 || m.GraphContractVersion != graphContract ||
		m.Variant != "fp16" || m.Precision != "fp16" || m.ThresholdVersion != thresholdVersion {
		return fmt.Errorf("model metadata mismatch: %+v", m)
	}
	if m.ManifestSHA256 != sourceManifestSHA256 || m.ManifestBytes != sourceManifestBytes || m.ManifestModelVersion != expectedManifestVer {
		return fmt.Errorf("model manifest binding mismatch: %s/%d/%s", m.ManifestSHA256, m.ManifestBytes, m.ManifestModelVersion)
	}
	if strings.TrimSpace(m.ManifestModelDirectory) == "" {
		return errors.New("model manifest_model_directory is empty")
	}
	return nil
}

func validateFixture(f fixtureInfo) error {
	if f.Name != fixtureName || f.Seed != fixtureSeed || f.Height != fixtureHeight || f.Width != fixtureWidth ||
		f.Prompt != fixturePrompt || f.ImageRawRGBSHA256 != fixtureRawSHA || f.FixturePNGSHA256 != fixturePNGSHA {
		return fmt.Errorf("fixture metadata mismatch: %+v", f)
	}
	if !reflect.DeepEqual(f.FrozenInputIDsShape, []int{1, frozenInputLen}) ||
		!reflect.DeepEqual(f.FrozenImageGridTHW, [][]int{{1, 14, 20}}) ||
		!reflect.DeepEqual(f.FrozenPixelValuesShape, []int{280, 1536}) ||
		!reflect.DeepEqual(f.FrozenE2ETokens, []int{frozenToken0, frozenToken1, frozenToken2}) {
		return errors.New("fixture frozen shapes/tokens mismatch")
	}
	return nil
}

func validateProvider(p *providerReport, isCUDA bool) error {
	ex := p.Execution
	if ex.Variant != "fp16" || ex.ActivationDType != "float16" || ex.GraphContractVersion != graphContract ||
		ex.ORTReportedVersion != ortVersion || ex.FallbackReason != "" {
		return fmt.Errorf("execution metadata mismatch: %+v", ex)
	}
	if !strings.HasSuffix(ex.ModelArtifactID, "#manifest-sha256:"+sourceManifestSHA256) {
		return fmt.Errorf("model_artifact_id=%q does not bind manifest sha", ex.ModelArtifactID)
	}
	if !(ex.SessionInitSeconds > 0) || !isFinite(ex.SessionInitSeconds) || !ex.HashVerifyEnabled {
		return fmt.Errorf("invalid init evidence: seconds=%v hash_verify=%v", ex.SessionInitSeconds, ex.HashVerifyEnabled)
	}
	if isCUDA {
		if ex.Policy != "require_gpu" || ex.Provider != "cuda" || !ex.CUDAInitialized || !ex.StrictEP ||
			ex.VisionProvider != "cuda" || ex.DecoderProvider != "cuda" || ex.EmbedProvider != "cpu" {
			return fmt.Errorf("CUDA placement mismatch: %+v", ex)
		}
	} else {
		if ex.Policy != "cpu_only" || ex.Provider != "cpu" || ex.CUDAInitialized || ex.StrictEP ||
			ex.VisionProvider != "cpu" || ex.DecoderProvider != "cpu" || ex.EmbedProvider != "cpu" {
			return fmt.Errorf("CPU placement mismatch: %+v", ex)
		}
	}
	frozen := []int{frozenToken0, frozenToken1, frozenToken2}
	v := p.Validation
	if !equalInts(v.Tokens, frozen) || !equalInts(v.FrozenTokens, frozen) || !v.ExactMatch {
		return fmt.Errorf("canonical validation tokens mismatch: tokens=%v frozen=%v exact=%v", v.Tokens, v.FrozenTokens, v.ExactMatch)
	}
	if v.PromptTokens != frozenInputLen || v.ImageTokens != frozenImageTok || v.GeneratedTokens != 3 ||
		v.PrefillChunks != 1 || v.FinishReason != "max_new_tokens" || !(v.PrefillDurationMS > 0) ||
		!(v.DecodeDurationMS > 0) || !(v.WallSeconds > 0) || !v.Pass {
		return fmt.Errorf("canonical validation fields mismatch: %+v", v)
	}
	d := p.Decode
	if d.Prompt != fixturePrompt || d.MaxNewTokens != decodeMaxNew || d.Temperature != 0 ||
		d.GeneratedTokens != decodeMaxNew || d.FinishReason != "max_new_tokens" ||
		len(d.Tokens) != decodeMaxNew || d.TokensSHA256 != tokensSHA(d.Tokens) ||
		!(d.PrefillDurationMS > 0) || !(d.DecodeDurationMS > 0) || !(d.WallSeconds > 0) ||
		!(d.DecodeTokensPerSec > 0) || !d.Pass {
		return fmt.Errorf("decode benchmark fields mismatch: %+v", d)
	}
	for i, tok := range d.Tokens {
		if tok < 0 {
			return fmt.Errorf("decode token[%d]=%d negative", i, tok)
		}
	}
	wantTPS := float64(d.GeneratedTokens-1) / (d.DecodeDurationMS / 1000.0)
	if !closeF(d.DecodeTokensPerSec, wantTPS, 1e-3) {
		return fmt.Errorf("decode_tokens_per_second=%v want ~%.6f", d.DecodeTokensPerSec, wantTPS)
	}
	q := p.Requests
	if q.Prompt != fixturePrompt || q.MaxNewTokens != requestMaxNew || q.Requests != requestCount ||
		len(q.Runs) != requestCount || !(q.TotalWallSeconds > 0) || !(q.RequestsPerSecond > 0) ||
		!(q.GeneratedTokensPerSecond > 0) || !q.Pass {
		return fmt.Errorf("request throughput fields mismatch: %+v", q)
	}
	sum := 0.0
	for i, run := range q.Runs {
		if !equalInts(run.Tokens, frozen) || run.TokensSHA256 != tokensSHA(frozen) ||
			!(run.PrefillDurationMS > 0) || !(run.DecodeDurationMS > 0) || !(run.WallSeconds > 0) {
			return fmt.Errorf("request run %d mismatch: %+v", i, run)
		}
		sum += run.WallSeconds
	}
	if !closeF(q.TotalWallSeconds, sum, 1e-4) {
		return fmt.Errorf("total_wall_seconds=%v want ~%.6f", q.TotalWallSeconds, sum)
	}
	wantRPS := float64(q.Requests) / q.TotalWallSeconds
	wantGenTPS := float64(q.Requests*requestMaxNew) / q.TotalWallSeconds
	if !closeF(q.RequestsPerSecond, wantRPS, 1e-4) || !closeF(q.GeneratedTokensPerSecond, wantGenTPS, 1e-4) {
		return fmt.Errorf("throughput formulas mismatch: rps=%v want %.6f gen_tps=%v want %.6f", q.RequestsPerSecond, wantRPS, q.GeneratedTokensPerSecond, wantGenTPS)
	}
	return nil
}

func validateLongCases(cases []longContextCase, gpuTotal, idleBefore int) error {
	if len(cases) != len(longRepeats) {
		return fmt.Errorf("long_context count=%d want %d", len(cases), len(longRepeats))
	}
	for i, c := range cases {
		if c.Repeat != longRepeats[i] || c.Name != fmt.Sprintf("repeat_%d", c.Repeat) {
			return fmt.Errorf("long_context[%d] repeat/name=%d/%q want %d", i, c.Repeat, c.Name, longRepeats[i])
		}
		if c.PromptPrefix != longPromptPrefix || c.PromptSuffix != longPromptSuffix || c.MaxNewTokens != longMaxNew {
			return fmt.Errorf("long_context repeat=%d prompt identity mismatch", c.Repeat)
		}
		wantPrompt := longBaseTokens + longRepeatStep*c.Repeat
		if c.PromptTokens != wantPrompt || c.ImageTokens != frozenImageTok || c.TextPromptTokens != wantPrompt-frozenImageTok {
			return fmt.Errorf("long_context repeat=%d token counts mismatch prompt=%d image=%d text=%d want prompt=%d", c.Repeat, c.PromptTokens, c.ImageTokens, c.TextPromptTokens, wantPrompt)
		}
		if wantChunks := (c.PromptTokens + 1023) / 1024; c.PrefillChunks != wantChunks {
			return fmt.Errorf("long_context repeat=%d prefill_chunks=%d want %d", c.Repeat, c.PrefillChunks, wantChunks)
		}
		if c.GeneratedTokens != 2 || c.FinishReason != "max_new_tokens" || len(c.Tokens) != 2 {
			return fmt.Errorf("long_context repeat=%d output mismatch", c.Repeat)
		}
		for j, tok := range c.Tokens {
			if tok < 0 {
				return fmt.Errorf("long_context repeat=%d token[%d]=%d negative", c.Repeat, j, tok)
			}
		}
		if c.TokensSHA256 != tokensSHA(c.Tokens) {
			return fmt.Errorf("long_context repeat=%d tokens_sha256 mismatch", c.Repeat)
		}
		if !(c.EngineInitSeconds > 0) || !(c.PrefillDurationMS > 0) || !(c.DecodeDurationMS > 0) || !(c.WallSeconds > 0) || !c.Pass {
			return fmt.Errorf("long_context repeat=%d timing/pass mismatch", c.Repeat)
		}
		if c.SampledPeakGPUMemoryMiB <= 0 || c.SampledPeakGPUMemoryMiB > gpuTotal || c.SampledPeakGPUMemoryMiB < idleBefore {
			return fmt.Errorf("long_context repeat=%d peak_gpu_mib=%d outside [%d,%d]", c.Repeat, c.SampledPeakGPUMemoryMiB, idleBefore, gpuTotal)
		}
		if c.PostCaseGPUMemoryMiB < 0 || c.PostCaseGPUMemoryMiB > gpuTotal || c.PostCaseGPUMemoryMiB >= c.SampledPeakGPUMemoryMiB {
			return fmt.Errorf("long_context repeat=%d post_gpu_mib=%d invalid vs peak=%d", c.Repeat, c.PostCaseGPUMemoryMiB, c.SampledPeakGPUMemoryMiB)
		}
	}
	return nil
}

func validateMemory(m gpuMemoryInfo, gpuTotal int) error {
	if m.IdleBeforeMiB < 0 || m.IdleBeforeMiB > gpuTotal {
		return fmt.Errorf("idle_before_mib=%d outside [0,%d]", m.IdleBeforeMiB, gpuTotal)
	}
	if m.InProcessCUDAPeakMiB <= 0 || m.InProcessCUDAPeakMiB > gpuTotal || m.InProcessCUDAPeakMiB < m.IdleBeforeMiB {
		return fmt.Errorf("in_process_cuda_peak_mib=%d invalid for idle=%d total=%d", m.InProcessCUDAPeakMiB, m.IdleBeforeMiB, gpuTotal)
	}
	if m.SampleIntervalMS != memoryIntervalMS {
		return fmt.Errorf("sample_interval_ms=%d want %d", m.SampleIntervalMS, memoryIntervalMS)
	}
	return nil
}

func validateLimitations(lims []string) error {
	if len(lims) != limitationCount {
		return fmt.Errorf("limitations count=%d want %d", len(lims), limitationCount)
	}
	for i, s := range lims {
		if strings.TrimSpace(s) == "" {
			return fmt.Errorf("limitations[%d] is empty", i)
		}
	}
	joined := strings.ToLower(strings.Join(lims, " "))
	for _, kw := range []string{"windows", "subprocess", "nvidia-smi", "opmu", "32-token", "int8/int4", "manifest"} {
		if !strings.Contains(joined, kw) {
			return fmt.Errorf("limitations missing required disclosure keyword %q", kw)
		}
	}
	return nil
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
		if strings.HasPrefix(f, "int4/") || strings.HasPrefix(f, "int8/") || strings.HasPrefix(f, "fp32/") {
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

func validRFC3339(s string) bool {
	_, err := time.Parse(time.RFC3339, s)
	return err == nil
}

func isFinite(v float64) bool { return !math.IsNaN(v) && !math.IsInf(v, 0) }

func closeF(a, b, tol float64) bool {
	if !isFinite(a) || !isFinite(b) {
		return false
	}
	return math.Abs(a-b) <= tol*math.Max(1, math.Max(math.Abs(a), math.Abs(b)))
}

func sha256Hex(b []byte) string {
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}
