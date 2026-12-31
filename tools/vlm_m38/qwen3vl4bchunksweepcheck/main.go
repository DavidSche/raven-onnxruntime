// Command qwen3vl4bchunksweepcheck validates the frozen Phase 38 Qwen3-VL-4B
// FP16 long-context prefill chunk/stability report in pure Go (no Python/ONNX/
// ORT dependency) and optionally binds it to the unchanged published manifest.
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
	defaultReportPath = "tools/vlm_m38/out/chunk-sweep-report-fp16.json"
	reportSchema      = "m38-qwen3vl-4b-fp16-chunk-sweep-report-v1"
	reportType        = "vlm_m38_qwen3vl_4b_fp16_chunk_sweep_and_stability"
	method            = "live_go_runtime_windows_x64_rtx4070ti_12gib: independent_subprocess_per_chunk_sweep_and_stability_case, 3_runs_per_point, greedy_degree_0; whole_device_nvidia_smi_memory_polling_and_in_process_psapi_peak_working_set_pagefile_page_fault_sampling; no_production_code_or_default_change"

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

	longPromptPrefix = "benchmark context token "
	longPromptSuffix = "What is in this image?"
	longRepeatStep   = 3
	longBaseTokens   = 86
	longMaxNew       = 2
	longOutputTokens = 2

	runsPerCase       = 3
	memoryIntervalMS  = 100
	processIntervalMS = 100
	postCaseSettleMS  = 300
	maxPromptTested   = 8189
	recoChunkTokens   = 256
	prodDefaultChunk  = 1024
	chunkEffectFactor = 3.0
	limitationCount   = 8

	phase34ReportSHA   = "c1eb99ec3dbdf4aafa49d35e3972a7b8f83b07a20df3baa2bd42b792bd807cff"
	phase34ReportBytes = 211798
	phase35ReportSHA   = "671b352fc28c3cbb63c23a6f2b136549e7a95f67d5df5ff39dacd1c85c9e4306"
	phase35ReportBytes = 6688

	sourceDecoderSHA     = "fbeaa4a7fa493fea9c58c89c814fa1c07345288b3541726da43864d1905f636e"
	sourceDecoderBytes   = 765660
	sourceDecoderDataSHA = "40b4528e8b106332adb14aa0602715e2eabea3991785852a78decee58ba89cf7"
	sourceDecoderDataLen = 8044544000
)

var (
	sweepChunkTokens = []int{128, 256, 512, 1024}
	sweepRepeats     = []int{1500, 2000}
	stabilityRepeats = []int{1000, 1500, 2000, 2500, 2701}
)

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

type runConfig struct {
	SweepChunkTokens             []int  `json:"sweep_chunk_tokens"`
	SweepRepeats                 []int  `json:"sweep_repeats"`
	StabilityChunkTokens         int    `json:"stability_chunk_tokens"`
	StabilityRepeats             []int  `json:"stability_repeats"`
	RunsPerCase                  int    `json:"runs_per_case"`
	MaxNewTokens                 int    `json:"max_new_tokens"`
	MemoryIntervalMS             int    `json:"memory_interval_ms"`
	ProcessSampleIntervalMS      int    `json:"process_sample_interval_ms"`
	PostCaseSettleMS             int    `json:"post_case_settle_ms"`
	LongPromptPrefix             string `json:"long_prompt_prefix"`
	LongPromptSuffix             string `json:"long_prompt_suffix"`
	FrozenInputTokens            int    `json:"frozen_input_tokens"`
	FrozenImageTokens            int    `json:"frozen_image_tokens"`
	RepeatTokenStep              int    `json:"repeat_token_step"`
	ProductionDefaultChunkTokens int    `json:"production_default_chunk_tokens"`
	ProductionDefaultChanged     bool   `json:"production_default_changed"`
}

type chunkCase struct {
	Name                    string  `json:"name"`
	Group                   string  `json:"group"`
	ChunkTokens             int     `json:"chunk_tokens"`
	Repeat                  int     `json:"repeat"`
	Run                     int     `json:"run"`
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
	Provider                string  `json:"provider"`
	StrictEP                bool    `json:"strict_ep"`
	CUDAInitialized         bool    `json:"cuda_initialized"`
	FallbackReason          string  `json:"fallback_reason"`
	ORTReportedVersion      string  `json:"ort_reported_version"`
	GraphContractVersion    string  `json:"graph_contract_version"`
	Variant                 string  `json:"variant"`
	ActivationDType         string  `json:"activation_dtype"`
	HashVerifyEnabled       bool    `json:"hash_verify_enabled"`
	EngineInitSeconds       float64 `json:"engine_init_seconds"`
	PrefillDurationMS       float64 `json:"prefill_duration_ms"`
	DecodeDurationMS        float64 `json:"decode_duration_ms"`
	WallSeconds             float64 `json:"wall_seconds"`
	PeakWorkingSetBytes     uint64  `json:"peak_working_set_bytes"`
	PeakPagefileBytes       uint64  `json:"peak_pagefile_bytes"`
	PageFaultCount          uint64  `json:"page_fault_count"`
	PeakWorkingSetMiB       float64 `json:"peak_working_set_mib"`
	PeakPagefileMiB         float64 `json:"peak_pagefile_mib"`
	SampledPeakGPUMemoryMiB int     `json:"sampled_peak_gpu_memory_mib"`
	PostCaseGPUMemoryMiB    int     `json:"post_case_gpu_memory_mib"`
	Pass                    bool    `json:"pass"`
}

type caseSummary struct {
	Group                 string  `json:"group"`
	ChunkTokens           int     `json:"chunk_tokens"`
	Repeat                int     `json:"repeat"`
	PromptTokens          int     `json:"prompt_tokens"`
	PrefillChunks         int     `json:"prefill_chunks"`
	Runs                  int     `json:"runs"`
	PrefillMSMin          float64 `json:"prefill_ms_min"`
	PrefillMSMedian       float64 `json:"prefill_ms_median"`
	PrefillMSMax          float64 `json:"prefill_ms_max"`
	PrefillMSMean         float64 `json:"prefill_ms_mean"`
	PrefillMSJitterRatio  float64 `json:"prefill_ms_jitter_ratio"`
	DecodeMSMedian        float64 `json:"decode_ms_median"`
	WallSecondsMedian     float64 `json:"wall_seconds_median"`
	PeakGPUMemoryMiBMax   int     `json:"peak_gpu_memory_mib_max"`
	PeakWorkingSetMiBMax  float64 `json:"peak_working_set_mib_max"`
	PeakPagefileMiBMax    float64 `json:"peak_pagefile_mib_max"`
	PeakPageFaultCountMax uint64  `json:"peak_page_fault_count_max"`
	TokensEqualAll        bool    `json:"tokens_equal_all"`
	Tokens                []int   `json:"tokens"`
	TokensSHA256          string  `json:"tokens_sha256"`
	Pass                  bool    `json:"pass"`
}

type gpuMemoryInfo struct {
	IdleBeforeMiB    int `json:"idle_before_mib"`
	SampleIntervalMS int `json:"sample_interval_ms"`
	PostCaseSettleMS int `json:"post_case_settle_ms"`
}

type analysisInfo struct {
	RecommendedChunkTokensForLongContext int  `json:"recommended_chunk_tokens_for_long_context"`
	ProductionDefaultChunkTokens         int  `json:"production_default_chunk_tokens"`
	ProductionDefaultChanged             bool `json:"production_default_changed"`
	RootCauseConfirmed                   bool `json:"root_cause_confirmed"`
	ChunkEffectObserved                  bool `json:"chunk_effect_observed"`
	MaxPromptTokensTested                int  `json:"max_prompt_tokens_tested"`
	TokenParityAcrossChunkSizes          bool `json:"token_parity_across_chunk_sizes"`
	RunsPerCase                          int  `json:"runs_per_case"`
}

type report struct {
	Schema      string        `json:"schema"`
	ReportType  string        `json:"report_type"`
	GeneratedAt string        `json:"generated_at"`
	Method      string        `json:"method"`
	Host        hostInfo      `json:"host"`
	Model       modelInfo     `json:"model"`
	Fixture     fixtureInfo   `json:"fixture"`
	Config      runConfig     `json:"config"`
	Cases       []chunkCase   `json:"cases"`
	Summaries   []caseSummary `json:"summaries"`
	MemoryGPU   gpuMemoryInfo `json:"memory_gpu"`
	Analysis    analysisInfo  `json:"analysis"`
	Pass        bool          `json:"pass"`
	Limitations []string      `json:"limitations"`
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

type plan struct {
	Name   string
	Group  string
	Chunk  int
	Repeat int
	Run    int
}

func main() {
	reportPath := flag.String("report", defaultReportPath, "frozen Phase 38 chunk/stability report path")
	expectedSHA := flag.String("expected-sha256", "", "expected report SHA-256 (optional but recommended)")
	manifestPath := flag.String("manifest", "", "published Qwen3-VL-4B manifest path (optional)")
	expectedManifestSHA := flag.String("expected-manifest-sha256", "", "expected manifest SHA-256 (requires -manifest)")
	flag.Parse()
	if err := run(*reportPath, *expectedSHA, *manifestPath, *expectedManifestSHA); err != nil {
		fmt.Fprintf(os.Stderr, "qwen3vl4bchunksweepcheck: %v\n", err)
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
	fmt.Printf("OK schema=%s report_sha256=%s bytes=%d pass=%v cases=%d summaries=%d chunk_effect=%v parity=%v max_prompt=%d\n",
		rep.Schema, sha, len(raw), rep.Pass, len(rep.Cases), len(rep.Summaries), rep.Analysis.ChunkEffectObserved,
		rep.Analysis.TokenParityAcrossChunkSizes, rep.Analysis.MaxPromptTokensTested)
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

func buildPlans() []plan {
	out := make([]plan, 0, len(sweepRepeats)*len(sweepChunkTokens)*runsPerCase+len(stabilityRepeats)*runsPerCase)
	for _, repeat := range sweepRepeats {
		for _, chunk := range sweepChunkTokens {
			for run := 1; run <= runsPerCase; run++ {
				out = append(out, plan{
					Name:   fmt.Sprintf("sweep_chunk_%d_repeat_%d_run_%d", chunk, repeat, run),
					Group:  "chunk_sweep",
					Chunk:  chunk,
					Repeat: repeat,
					Run:    run,
				})
			}
		}
	}
	for _, repeat := range stabilityRepeats {
		for run := 1; run <= runsPerCase; run++ {
			out = append(out, plan{
				Name:   fmt.Sprintf("stability_chunk_%d_repeat_%d_run_%d", recoChunkTokens, repeat, run),
				Group:  "stability",
				Chunk:  recoChunkTokens,
				Repeat: repeat,
				Run:    run,
			})
		}
	}
	return out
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
	if err := validateConfig(r.Config); err != nil {
		return err
	}
	if err := validateMemory(r.MemoryGPU, r.Host.GPUTotalMemoryMiB); err != nil {
		return err
	}
	plans := buildPlans()
	if err := validateCases(r.Cases, plans, r.Host.GPUTotalMemoryMiB, r.MemoryGPU.IdleBeforeMiB); err != nil {
		return err
	}
	if err := validateSummaries(r.Summaries, r.Cases, r.Host.GPUTotalMemoryMiB); err != nil {
		return err
	}
	if err := validateAnalysis(r.Analysis, r.Cases, r.Summaries, r.Config); err != nil {
		return err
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

func validateConfig(c runConfig) error {
	if !reflect.DeepEqual(c.SweepChunkTokens, sweepChunkTokens) || !reflect.DeepEqual(c.SweepRepeats, sweepRepeats) ||
		c.StabilityChunkTokens != recoChunkTokens || !reflect.DeepEqual(c.StabilityRepeats, stabilityRepeats) {
		return fmt.Errorf("config sweep/stability matrix mismatch: %+v", c)
	}
	if c.RunsPerCase != runsPerCase || c.MaxNewTokens != longMaxNew || c.MemoryIntervalMS != memoryIntervalMS ||
		c.ProcessSampleIntervalMS != processIntervalMS || c.PostCaseSettleMS != postCaseSettleMS {
		return fmt.Errorf("config run parameters mismatch: %+v", c)
	}
	if c.LongPromptPrefix != longPromptPrefix || c.LongPromptSuffix != longPromptSuffix ||
		c.FrozenInputTokens != frozenInputLen || c.FrozenImageTokens != frozenImageTok || c.RepeatTokenStep != longRepeatStep {
		return fmt.Errorf("config prompt identity mismatch: %+v", c)
	}
	if c.ProductionDefaultChunkTokens != prodDefaultChunk || c.ProductionDefaultChanged {
		return fmt.Errorf("config production default declaration mismatch: %+v", c)
	}
	return nil
}

func validateMemory(m gpuMemoryInfo, gpuTotal int) error {
	if m.IdleBeforeMiB < 0 || m.IdleBeforeMiB > gpuTotal {
		return fmt.Errorf("idle_before_mib=%d outside [0,%d]", m.IdleBeforeMiB, gpuTotal)
	}
	if m.SampleIntervalMS != memoryIntervalMS {
		return fmt.Errorf("sample_interval_ms=%d want %d", m.SampleIntervalMS, memoryIntervalMS)
	}
	if m.PostCaseSettleMS != postCaseSettleMS {
		return fmt.Errorf("post_case_settle_ms=%d want %d", m.PostCaseSettleMS, postCaseSettleMS)
	}
	return nil
}

func validateCases(cases []chunkCase, plans []plan, gpuTotal, idleBefore int) error {
	if len(cases) != len(plans) {
		return fmt.Errorf("cases count=%d want %d", len(cases), len(plans))
	}
	for i, p := range plans {
		c := &cases[i]
		if c.Name != p.Name || c.Group != p.Group || c.ChunkTokens != p.Chunk || c.Repeat != p.Repeat || c.Run != p.Run {
			return fmt.Errorf("cases[%d] identity/plan mismatch: %q/%q/%d/%d/%d want %q/%q/%d/%d/%d",
				i, c.Name, c.Group, c.ChunkTokens, c.Repeat, c.Run, p.Name, p.Group, p.Chunk, p.Repeat, p.Run)
		}
		if err := validateCase(c, gpuTotal, idleBefore); err != nil {
			return fmt.Errorf("cases[%d] %s: %w", i, c.Name, err)
		}
	}
	return nil
}

func validateCase(c *chunkCase, gpuTotal, idleBefore int) error {
	if c.PromptPrefix != longPromptPrefix || c.PromptSuffix != longPromptSuffix || c.MaxNewTokens != longMaxNew {
		return errors.New("prompt identity mismatch")
	}
	wantPrompt := longBaseTokens + longRepeatStep*c.Repeat
	if c.PromptTokens != wantPrompt || c.ImageTokens != frozenImageTok || c.TextPromptTokens != wantPrompt-frozenImageTok {
		return fmt.Errorf("token counts prompt=%d image=%d text=%d want prompt=%d", c.PromptTokens, c.ImageTokens, c.TextPromptTokens, wantPrompt)
	}
	wantChunks := (c.PromptTokens + c.ChunkTokens - 1) / c.ChunkTokens
	if c.PrefillChunks != wantChunks {
		return fmt.Errorf("prefill_chunks=%d want %d for chunk=%d", c.PrefillChunks, wantChunks, c.ChunkTokens)
	}
	if c.GeneratedTokens != longOutputTokens || c.FinishReason != "max_new_tokens" || len(c.Tokens) != longOutputTokens {
		return fmt.Errorf("output mismatch gen=%d reason=%q tokens=%v", c.GeneratedTokens, c.FinishReason, c.Tokens)
	}
	for j, tok := range c.Tokens {
		if tok < 0 {
			return fmt.Errorf("token[%d]=%d negative", j, tok)
		}
	}
	if c.TokensSHA256 != tokensSHA(c.Tokens) {
		return errors.New("tokens_sha256 mismatch")
	}
	if c.Variant != "fp16" || c.ActivationDType != "float16" || c.GraphContractVersion != graphContract ||
		c.ORTReportedVersion != ortVersion || c.FallbackReason != "" || !c.HashVerifyEnabled {
		return fmt.Errorf("execution metadata mismatch: provider=%q strict=%v cuda=%v variant=%q dtype=%q graph=%q ort=%q fallback=%q hash=%v",
			c.Provider, c.StrictEP, c.CUDAInitialized, c.Variant, c.ActivationDType, c.GraphContractVersion, c.ORTReportedVersion, c.FallbackReason, c.HashVerifyEnabled)
	}
	if c.Provider != "cuda" || !c.StrictEP || !c.CUDAInitialized {
		return fmt.Errorf("CUDA placement mismatch: provider=%q strict=%v cuda=%v", c.Provider, c.StrictEP, c.CUDAInitialized)
	}
	if !isFinite(c.EngineInitSeconds) || !(c.EngineInitSeconds > 0) ||
		!isFinite(c.PrefillDurationMS) || !(c.PrefillDurationMS > 0) ||
		!isFinite(c.DecodeDurationMS) || !(c.DecodeDurationMS > 0) ||
		!isFinite(c.WallSeconds) || !(c.WallSeconds > 0) {
		return errors.New("non-positive or non-finite timing")
	}
	if c.PeakWorkingSetBytes == 0 || c.PeakPagefileBytes == 0 || c.PageFaultCount == 0 ||
		!isFinite(c.PeakWorkingSetMiB) || !(c.PeakWorkingSetMiB > 0) ||
		!isFinite(c.PeakPagefileMiB) || !(c.PeakPagefileMiB > 0) {
		return fmt.Errorf("invalid process memory evidence ws_bytes=%d pf_bytes=%d faults=%d ws_mib=%v pf_mib=%v",
			c.PeakWorkingSetBytes, c.PeakPagefileBytes, c.PageFaultCount, c.PeakWorkingSetMiB, c.PeakPagefileMiB)
	}
	if !closeAbs(c.PeakWorkingSetMiB, float64(c.PeakWorkingSetBytes)/(1024*1024), 0.001) {
		return fmt.Errorf("peak_working_set_mib=%v does not match bytes=%d", c.PeakWorkingSetMiB, c.PeakWorkingSetBytes)
	}
	if !closeAbs(c.PeakPagefileMiB, float64(c.PeakPagefileBytes)/(1024*1024), 0.001) {
		return fmt.Errorf("peak_pagefile_mib=%v does not match bytes=%d", c.PeakPagefileMiB, c.PeakPagefileBytes)
	}
	if c.SampledPeakGPUMemoryMiB <= 0 || c.SampledPeakGPUMemoryMiB > gpuTotal || c.SampledPeakGPUMemoryMiB < idleBefore {
		return fmt.Errorf("peak_gpu_mib=%d outside [%d,%d]", c.SampledPeakGPUMemoryMiB, idleBefore, gpuTotal)
	}
	if c.PostCaseGPUMemoryMiB < 0 || c.PostCaseGPUMemoryMiB > gpuTotal || c.PostCaseGPUMemoryMiB >= c.SampledPeakGPUMemoryMiB {
		return fmt.Errorf("post_gpu_mib=%d invalid vs peak=%d", c.PostCaseGPUMemoryMiB, c.SampledPeakGPUMemoryMiB)
	}
	if !c.Pass {
		return errors.New("case pass=false")
	}
	return nil
}

func validateSummaries(summaries []caseSummary, cases []chunkCase, gpuTotal int) error {
	plans := buildPlans()
	wantGroups := len(plans) / runsPerCase
	if len(summaries) != wantGroups {
		return fmt.Errorf("summaries count=%d want %d", len(summaries), wantGroups)
	}
	idx := 0
	for g := 0; g < wantGroups; g++ {
		groupCases := cases[idx : idx+runsPerCase]
		idx += runsPerCase
		s := &summaries[g]
		first := &groupCases[0]
		if s.Group != first.Group || s.ChunkTokens != first.ChunkTokens || s.Repeat != first.Repeat ||
			s.PromptTokens != first.PromptTokens || s.PrefillChunks != first.PrefillChunks || s.Runs != runsPerCase {
			return fmt.Errorf("summaries[%d] identity mismatch: %+v", g, *s)
		}
		prefill := make([]float64, 0, runsPerCase)
		decode := make([]float64, 0, runsPerCase)
		wall := make([]float64, 0, runsPerCase)
		prefillSum := 0.0
		maxGPU := 0
		var maxWSBytes, maxPFBytes, maxFaults uint64
		tokensEqual := true
		for i := range groupCases {
			c := &groupCases[i]
			prefill = append(prefill, c.PrefillDurationMS)
			decode = append(decode, c.DecodeDurationMS)
			wall = append(wall, c.WallSeconds)
			prefillSum += c.PrefillDurationMS
			if c.SampledPeakGPUMemoryMiB > maxGPU {
				maxGPU = c.SampledPeakGPUMemoryMiB
			}
			if c.PeakWorkingSetBytes > maxWSBytes {
				maxWSBytes = c.PeakWorkingSetBytes
			}
			if c.PeakPagefileBytes > maxPFBytes {
				maxPFBytes = c.PeakPagefileBytes
			}
			if c.PageFaultCount > maxFaults {
				maxFaults = c.PageFaultCount
			}
			if !equalInts(c.Tokens, first.Tokens) || c.TokensSHA256 != first.TokensSHA256 {
				tokensEqual = false
			}
		}
		sort.Float64s(prefill)
		sort.Float64s(decode)
		sort.Float64s(wall)
		if !closeF(s.PrefillMSMin, prefill[0], 1e-4) ||
			!closeF(s.PrefillMSMedian, prefill[len(prefill)/2], 1e-4) ||
			!closeF(s.PrefillMSMax, prefill[len(prefill)-1], 1e-4) ||
			!closeF(s.PrefillMSMean, prefillSum/float64(runsPerCase), 1e-4) {
			return fmt.Errorf("summaries[%d] prefill statistics mismatch: %+v", g, *s)
		}
		wantJitter := 0.0
		if prefill[len(prefill)/2] > 0 {
			wantJitter = (prefill[len(prefill)-1] - prefill[0]) / prefill[len(prefill)/2]
		}
		if !closeF(s.PrefillMSJitterRatio, wantJitter, 1e-4) {
			return fmt.Errorf("summaries[%d] jitter_ratio=%v want ~%.6f", g, s.PrefillMSJitterRatio, wantJitter)
		}
		if !closeF(s.DecodeMSMedian, decode[len(decode)/2], 1e-4) ||
			!closeF(s.WallSecondsMedian, wall[len(wall)/2], 1e-4) {
			return fmt.Errorf("summaries[%d] decode/wall median mismatch: %+v", g, *s)
		}
		if s.PeakGPUMemoryMiBMax != maxGPU || s.PeakGPUMemoryMiBMax <= 0 || s.PeakGPUMemoryMiBMax > gpuTotal {
			return fmt.Errorf("summaries[%d] peak_gpu_memory_mib_max=%d want %d", g, s.PeakGPUMemoryMiBMax, maxGPU)
		}
		if !closeAbs(s.PeakWorkingSetMiBMax, float64(maxWSBytes)/(1024*1024), 0.001) ||
			!closeAbs(s.PeakPagefileMiBMax, float64(maxPFBytes)/(1024*1024), 0.001) {
			return fmt.Errorf("summaries[%d] process memory max mismatch", g)
		}
		if s.PeakPageFaultCountMax != maxFaults {
			return fmt.Errorf("summaries[%d] peak_page_fault_count_max=%d want %d", g, s.PeakPageFaultCountMax, maxFaults)
		}
		if !tokensEqual || !s.TokensEqualAll || !equalInts(s.Tokens, first.Tokens) || s.TokensSHA256 != first.TokensSHA256 || s.TokensSHA256 != tokensSHA(s.Tokens) {
			return fmt.Errorf("summaries[%d] token fields mismatch", g)
		}
		if !s.Pass {
			return fmt.Errorf("summaries[%d] pass=false", g)
		}
	}
	if idx != len(cases) {
		return fmt.Errorf("summaries did not consume all cases: %d/%d", idx, len(cases))
	}
	return nil
}

func validateAnalysis(a analysisInfo, cases []chunkCase, summaries []caseSummary, cfg runConfig) error {
	if a.RecommendedChunkTokensForLongContext != recoChunkTokens ||
		a.ProductionDefaultChunkTokens != prodDefaultChunk ||
		a.ProductionDefaultChanged || cfg.ProductionDefaultChanged ||
		a.RootCauseConfirmed || a.RunsPerCase != runsPerCase {
		return fmt.Errorf("analysis policy fields mismatch: %+v", a)
	}
	if !a.ChunkEffectObserved || !chunkEffectObserved(summaries) {
		return errors.New("chunk_effect_observed must be true and match summary medians")
	}
	maxPrompt := 0
	for i := range cases {
		if cases[i].PromptTokens > maxPrompt {
			maxPrompt = cases[i].PromptTokens
		}
	}
	if maxPrompt != maxPromptTested || a.MaxPromptTokensTested != maxPrompt {
		return fmt.Errorf("max_prompt_tokens_tested=%d computed=%d want %d", a.MaxPromptTokensTested, maxPrompt, maxPromptTested)
	}
	parity := tokenParityByRepeat(cases)
	if !parity || !a.TokenParityAcrossChunkSizes {
		return errors.New("token parity across chunk sizes/stability runs must be true")
	}
	return nil
}

func tokenParityByRepeat(cases []chunkCase) bool {
	byRepeat := make(map[int][]int)
	for i := range cases {
		want, ok := byRepeat[cases[i].Repeat]
		if !ok {
			byRepeat[cases[i].Repeat] = append([]int(nil), cases[i].Tokens...)
			continue
		}
		if !equalInts(want, cases[i].Tokens) {
			return false
		}
	}
	return true
}

func chunkEffectObserved(summaries []caseSummary) bool {
	minMedian := 0.0
	maxMedian := 0.0
	found := 0
	for i := range summaries {
		s := &summaries[i]
		if s.Group != "chunk_sweep" || s.Repeat != 2000 {
			continue
		}
		found++
		if minMedian == 0 || s.PrefillMSMedian < minMedian {
			minMedian = s.PrefillMSMedian
		}
		if s.PrefillMSMedian > maxMedian {
			maxMedian = s.PrefillMSMedian
		}
	}
	if found != len(sweepChunkTokens) || minMedian <= 0 {
		return false
	}
	return maxMedian > chunkEffectFactor*minMedian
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
	for _, kw := range []string{"windows", "subprocess", "nvidia-smi", "psapi", "profiler", "chunk", "7586", "8190", "manifest"} {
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

func closeAbs(a, b, tol float64) bool {
	if !isFinite(a) || !isFinite(b) {
		return false
	}
	return math.Abs(a-b) <= tol
}

func sha256Hex(b []byte) string {
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}
