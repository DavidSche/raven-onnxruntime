// Command qwen3vl4bchunksweep produces the frozen Phase 38 Qwen3-VL-4B FP16
// long-context prefill chunk/stability benchmark report using the published
// on-disk 4B manifest and Go vision/qwen3vl + ONNX Runtime CUDA EP.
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
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/DavidSche/raven-onnxruntime/vision/qwen3vl"
	"github.com/DavidSche/raven-onnxruntime/vision/vlm"
)

const (
	reportSchema = "m38-qwen3vl-4b-fp16-chunk-sweep-report-v1"
	reportType   = "vlm_m38_qwen3vl_4b_fp16_chunk_sweep_and_stability"
	method       = "live_go_runtime_windows_x64_rtx4070ti_12gib: independent_subprocess_per_chunk_sweep_and_stability_case, 3_runs_per_point, greedy_degree_0; whole_device_nvidia_smi_memory_polling_and_in_process_psapi_peak_working_set_pagefile_page_fault_sampling; no_production_code_or_default_change"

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

	runsPerCase        = 3
	memoryIntervalMS   = 100
	processIntervalMS  = 100
	postCaseSettleMS   = 300
	maxPromptTested    = 8189
	recoChunkTokens    = 256
	prodDefaultChunk   = 1024
	defaultReportPath  = "tools/vlm_m38/out/chunk-sweep-report-fp16.json"
	defaultModelDir    = "models/vlm/qwen3-vl-4b-onnx"
	childChunkFlag     = "case-chunk"
	childRepeatFlag    = "case-repeat"
	childOutFlag       = "case-out"
	childFlagSentinel  = -999999
	chunkEffectFactor  = 3.0
	limitsCount        = 8
	childTimeout       = 20 * time.Minute
	postCaseSettleTime = postCaseSettleMS * time.Millisecond
)

var (
	sweepChunkTokens = []int{128, 256, 512, 1024}
	sweepRepeats     = []int{1500, 2000}
	stabilityRepeats = []int{1000, 1500, 2000, 2500, 2701}
)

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

type casePlan struct {
	Name   string
	Group  string
	Chunk  int
	Repeat int
	Run    int
}

func main() {
	modelDir := flag.String("model-dir", envOr("RAVEN_VLM_MODEL_DIR", defaultModelDir), "Qwen3-VL-4B artifact directory")
	ortLib := flag.String("ort-lib", envOr("RAVEN_ORT_LIB_PATH", ""), "ONNX Runtime DLL/so (must expose CUDAExecutionProvider)")
	outPath := flag.String("out", defaultReportPath, "output report JSON path")
	childChunk := flag.Int(childChunkFlag, 0, "internal: prefill chunk size for one case child")
	childRepeat := flag.Int(childRepeatFlag, childFlagSentinel, "internal: run one case point in this process")
	childOut := flag.String(childOutFlag, "", "internal: child case result JSON path")
	flag.Parse()

	if *childRepeat != childFlagSentinel {
		if err := runCaseChild(*modelDir, *ortLib, *childChunk, *childRepeat, *childOut); err != nil {
			fatal("case child chunk=%d repeat=%d: %v", *childChunk, *childRepeat, err)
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

func buildCasePlan() []casePlan {
	plans := make([]casePlan, 0, len(sweepRepeats)*len(sweepChunkTokens)*runsPerCase+len(stabilityRepeats)*runsPerCase)
	for _, repeat := range sweepRepeats {
		for _, chunk := range sweepChunkTokens {
			for run := 1; run <= runsPerCase; run++ {
				plans = append(plans, casePlan{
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
			plans = append(plans, casePlan{
				Name:   fmt.Sprintf("stability_chunk_%d_repeat_%d_run_%d", recoChunkTokens, repeat, run),
				Group:  "stability",
				Chunk:  recoChunkTokens,
				Repeat: repeat,
				Run:    run,
			})
		}
	}
	return plans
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
	_, rawSHA, pngSHA, err := loadFixture()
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
	plans := buildCasePlan()
	cases := make([]chunkCase, 0, len(plans))
	for i, plan := range plans {
		c, err := runCaseSubprocess(modelAbs, ortLib, plan, host.GPUTotalMemoryMiB, idleBefore)
		if err != nil {
			return fmt.Errorf("case %d/%d %s: %w", i+1, len(plans), plan.Name, err)
		}
		cases = append(cases, c)
		fmt.Printf("CASE %d/%d %s prompt_tokens=%d chunks=%d init_s=%.3f prefill_ms=%.3f decode_ms=%.3f wall_s=%.3f peak_gpu_mib=%d post_gpu_mib=%d ws_mib=%.1f pagefile_mib=%.1f faults=%d tokens=%v\n",
			i+1, len(plans), c.Name, c.PromptTokens, c.PrefillChunks, c.EngineInitSeconds, c.PrefillDurationMS, c.DecodeDurationMS, c.WallSeconds, c.SampledPeakGPUMemoryMiB, c.PostCaseGPUMemoryMiB, c.PeakWorkingSetMiB, c.PeakPagefileMiB, c.PageFaultCount, c.Tokens)
	}
	summaries, err := buildSummaries(cases, plans)
	if err != nil {
		return err
	}
	parity := tokenParityByRepeat(cases)
	if !parity {
		return errors.New("token parity across chunk sizes/stability runs failed; report not written")
	}
	chunkEffect := chunkEffectObserved(summaries)
	maxPrompt := 0
	for i := range cases {
		if cases[i].PromptTokens > maxPrompt {
			maxPrompt = cases[i].PromptTokens
		}
	}
	limitations := []string{
		"Live Go vision/vlm benchmark on one Windows x64 host (NVIDIA GeForce RTX 4070 Ti, 12 GiB) with the canonical 96x64 fixture and CUDA require_gpu strict EP; it is a performance benchmark, not multi-host, multi-image or task-quality evidence.",
		"Each case runs in a fresh subprocess with manifest hash verification enabled and generates 2 greedy tokens after session init; 3 sequential runs per point are reported as min/median/max/jitter ratio and are not tail-latency quantiles.",
		"Peak GPU memory is whole-device nvidia-smi memory.used sampled at 100 ms, not a per-process allocator peak; process peak working set, peak pagefile and page-fault count come from in-process Windows PSAPI GetProcessMemoryInfo sampled every 100 ms during init and inference.",
		"No ONNX Runtime or CUDA profiler/allocator trace was collected; root_cause_confirmed is false and the chunk-size correlation does not isolate a single mechanism (WDDM shared-memory/pagefile pressure, workspace allocation fallback and operator-path effects remain candidates).",
		"Chunk sizes 512/1024 were only run at prompt tokens 4586 and 6086; prompt tokens 7586 and 8189 (repeat 2500/2701) were run only at chunk 256, and exact 8190-token prompt was not tested (max tested is 8189 tokens plus 2 decode tokens).",
		"No production code, default PrefillChunkTokens=1024 or model artifact was changed; recommended_chunk_tokens_for_long_context=256 is a caller-config recommendation pending versioned rollout and profiler validation.",
		"No quantization, CUDA graph capture, multi-image/multi-turn/video, long-output decode, concurrent request throughput or multi-engine measurements are included; vlm.Engine.Generate serializes calls with opMu.",
		"Model weights, ONNX graphs, M6 golden values, thresholds, published 4B manifest and Phase 34-37 frozen reports were not modified; the report binds the unchanged 4B manifest SHA 5d71b019...d782.",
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
		Config: runConfig{
			SweepChunkTokens:             append([]int(nil), sweepChunkTokens...),
			SweepRepeats:                 append([]int(nil), sweepRepeats...),
			StabilityChunkTokens:         recoChunkTokens,
			StabilityRepeats:             append([]int(nil), stabilityRepeats...),
			RunsPerCase:                  runsPerCase,
			MaxNewTokens:                 longMaxNew,
			MemoryIntervalMS:             memoryIntervalMS,
			ProcessSampleIntervalMS:      processIntervalMS,
			PostCaseSettleMS:             postCaseSettleMS,
			LongPromptPrefix:             longPromptPrefix,
			LongPromptSuffix:             longPromptSuffix,
			FrozenInputTokens:            frozenInputLen,
			FrozenImageTokens:            frozenImageTok,
			RepeatTokenStep:              longRepeatStep,
			ProductionDefaultChunkTokens: prodDefaultChunk,
			ProductionDefaultChanged:     false,
		},
		Cases:     cases,
		Summaries: summaries,
		MemoryGPU: gpuMemoryInfo{
			IdleBeforeMiB:    idleBefore,
			SampleIntervalMS: memoryIntervalMS,
			PostCaseSettleMS: postCaseSettleMS,
		},
		Analysis: analysisInfo{
			RecommendedChunkTokensForLongContext: recoChunkTokens,
			ProductionDefaultChunkTokens:         prodDefaultChunk,
			ProductionDefaultChanged:             false,
			RootCauseConfirmed:                   false,
			ChunkEffectObserved:                  chunkEffect,
			MaxPromptTokensTested:                maxPrompt,
			TokenParityAcrossChunkSizes:          parity,
			RunsPerCase:                          runsPerCase,
		},
		Limitations: limitations,
	}
	rep.Pass = allCasesPass(cases, plans) && allSummariesPass(summaries) && parity && chunkEffect &&
		maxPrompt == maxPromptTested && recoChunkTokens == 256 && prodDefaultChunk == 1024 &&
		!rep.Analysis.ProductionDefaultChanged && !rep.Analysis.RootCauseConfirmed && len(rep.Limitations) == limitsCount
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
	fmt.Printf("OK schema=%s report_sha256=%s manifest_sha256=%s pass=%v cases=%d summaries=%d chunk_effect=%v parity=%v max_prompt=%d\n",
		reportSchema, sha256Hex(raw), manifestSHA, rep.Pass, len(cases), len(summaries), chunkEffect, parity, maxPrompt)
	return nil
}

func runCaseChild(modelDir, ortLib string, chunk, repeat int, outPath string) error {
	if chunk <= 0 {
		return fmt.Errorf("invalid chunk %d", chunk)
	}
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
	sampler := startProcessSampler(processIntervalMS)
	samplerStopped := false
	var procPeak processPeak
	stopSampler := func() error {
		if samplerStopped {
			return nil
		}
		samplerStopped = true
		var stopErr error
		procPeak, stopErr = sampler.stop()
		return stopErr
	}
	defer func() { _ = stopSampler() }()

	cfg := qwen3vl.DefaultConfig()
	cfg.ModelDir = modelAbs
	cfg.OnnxRuntimeLibPath = ortLib
	cfg.Policy = vlm.ExecutionRequireGPU
	cfg.SystemPrompt = ""
	cfg.MaxTextLen = 8192
	cfg.MaxNewTokens = 64
	cfg.PrefillChunkTokens = chunk
	cfg.SkipFileHashVerify = false
	initStart := time.Now()
	eng, err := qwen3vl.New(cfg)
	initSeconds := time.Since(initStart).Seconds()
	if err != nil {
		return fmt.Errorf("engine init: %w", err)
	}
	defer func() { _ = eng.Destroy() }()
	info := eng.ExecutionInfo()
	c := chunkCase{
		ChunkTokens:          chunk,
		Repeat:               repeat,
		PromptPrefix:         longPromptPrefix,
		PromptSuffix:         longPromptSuffix,
		MaxNewTokens:         longMaxNew,
		Provider:             info.Provider,
		StrictEP:             info.StrictEP,
		CUDAInitialized:      info.CUDAInitialized,
		FallbackReason:       info.FallbackReason,
		ORTReportedVersion:   info.ORTReportedVersion,
		GraphContractVersion: info.GraphContractVersion,
		Variant:              info.Variant,
		ActivationDType:      info.ActivationDType,
		HashVerifyEnabled:    true,
		EngineInitSeconds:    round6(initSeconds),
	}
	if err := checkCaseExecution(&c); err != nil {
		return fmt.Errorf("execution placement check: %w", err)
	}
	prompt := strings.Repeat(longPromptPrefix, repeat) + longPromptSuffix
	ctx, cancel := context.WithTimeout(context.Background(), childTimeout)
	defer cancel()
	start := time.Now()
	res, err := eng.Chat(ctx, img, qwen3vl.ChatRequest{
		UserPrompt: prompt,
		Generation: vlm.Request{MaxNewTokens: longMaxNew, Temperature: 0},
	})
	wall := time.Since(start).Seconds()
	if err != nil {
		return fmt.Errorf("generation: %w", err)
	}
	if stopErr := stopSampler(); stopErr != nil {
		return fmt.Errorf("process memory sampler: %w", stopErr)
	}
	c.PromptTokens = res.Usage.PromptTokens
	c.ImageTokens = res.Usage.ImageTokens
	c.TextPromptTokens = res.Usage.PromptTokens - res.Usage.ImageTokens
	c.PrefillChunks = res.Usage.PrefillChunks
	c.GeneratedTokens = res.Usage.GeneratedTokens
	c.FinishReason = string(res.FinishReason)
	c.Tokens = append([]int(nil), res.TokenIDs...)
	c.TokensSHA256 = tokensSHA(c.Tokens)
	c.PrefillDurationMS = round6(durationMS(res.Usage.PrefillDuration))
	c.DecodeDurationMS = round6(durationMS(res.Usage.DecodeDuration))
	c.WallSeconds = round6(wall)
	c.PeakWorkingSetBytes = procPeak.PeakWorkingSetBytes
	c.PeakPagefileBytes = procPeak.PeakPagefileBytes
	c.PageFaultCount = procPeak.PageFaultCount
	c.PeakWorkingSetMiB = round3(float64(procPeak.PeakWorkingSetBytes) / (1024 * 1024))
	c.PeakPagefileMiB = round3(float64(procPeak.PeakPagefileBytes) / (1024 * 1024))
	if err := validateCaseBasics(&c); err != nil {
		return err
	}
	c.Pass = true
	raw, err := json.Marshal(c)
	if err != nil {
		return fmt.Errorf("marshal child result: %w", err)
	}
	if err := os.WriteFile(outPath, raw, 0o644); err != nil {
		return fmt.Errorf("write child result: %w", err)
	}
	return nil
}

func runCaseSubprocess(modelAbs, ortLib string, plan casePlan, gpuTotalMiB, idleBefore int) (chunkCase, error) {
	exe, err := os.Executable()
	if err != nil {
		return chunkCase{}, fmt.Errorf("resolve executable: %w", err)
	}
	tmp, err := os.CreateTemp("", "qwen3vl4bchunksweep-case-*.json")
	if err != nil {
		return chunkCase{}, fmt.Errorf("create child output temp: %w", err)
	}
	tmpPath := tmp.Name()
	if err := tmp.Close(); err != nil {
		_ = os.Remove(tmpPath)
		return chunkCase{}, fmt.Errorf("close child output temp: %w", err)
	}
	defer func() { _ = os.Remove(tmpPath) }()
	sampler, err := startGPUSampler(memoryIntervalMS)
	if err != nil {
		return chunkCase{}, fmt.Errorf("start GPU sampler: %w", err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), childTimeout)
	defer cancel()
	cmd := exec.CommandContext(ctx, exe,
		"-model-dir", modelAbs,
		"-ort-lib", ortLib,
		"-"+childChunkFlag, strconv.Itoa(plan.Chunk),
		"-"+childRepeatFlag, strconv.Itoa(plan.Repeat),
		"-"+childOutFlag, tmpPath,
	)
	out, runErr := cmd.CombinedOutput()
	peak, stopErr := sampler.stop()
	if runErr != nil {
		return chunkCase{}, fmt.Errorf("child failed: %w: %s", runErr, tailString(string(out), 1200))
	}
	if stopErr != nil {
		return chunkCase{}, fmt.Errorf("GPU sampler: %w", stopErr)
	}
	raw, err := os.ReadFile(tmpPath)
	if err != nil {
		return chunkCase{}, fmt.Errorf("read child result: %w", err)
	}
	var c chunkCase
	if err := json.Unmarshal(raw, &c); err != nil {
		return chunkCase{}, fmt.Errorf("parse child result: %w", err)
	}
	if c.ChunkTokens != plan.Chunk || c.Repeat != plan.Repeat {
		return chunkCase{}, fmt.Errorf("child result chunk/repeat mismatch: %d/%d want %d/%d", c.ChunkTokens, c.Repeat, plan.Chunk, plan.Repeat)
	}
	c.Name = plan.Name
	c.Group = plan.Group
	c.Run = plan.Run
	time.Sleep(postCaseSettleTime)
	post, err := queryGPUUsedMiB()
	if err != nil {
		return chunkCase{}, fmt.Errorf("query post-case GPU memory: %w", err)
	}
	if peak <= 0 || peak > gpuTotalMiB {
		return chunkCase{}, fmt.Errorf("sampled peak GPU memory %d MiB outside (0,%d]", peak, gpuTotalMiB)
	}
	if post < 0 || post > gpuTotalMiB {
		return chunkCase{}, fmt.Errorf("post-case GPU memory %d MiB outside [0,%d]", post, gpuTotalMiB)
	}
	if peak < idleBefore || post >= peak {
		return chunkCase{}, fmt.Errorf("GPU memory envelope invalid: idle=%d peak=%d post=%d", idleBefore, peak, post)
	}
	c.SampledPeakGPUMemoryMiB = peak
	c.PostCaseGPUMemoryMiB = post
	if err := validateCaseGPUMemory(&c); err != nil {
		return chunkCase{}, fmt.Errorf("child case GPU memory validation failed: %w", err)
	}
	c.Pass = validateCaseBasics(&c) == nil
	if !c.Pass {
		return chunkCase{}, fmt.Errorf("child case validation failed after memory attach: %+v", c)
	}
	return c, nil
}

func checkCaseExecution(c *chunkCase) error {
	if c == nil {
		return errors.New("nil case")
	}
	if c.Variant != "fp16" || c.ActivationDType != "float16" || c.GraphContractVersion != graphContract {
		return fmt.Errorf("variant/dtype/graph=%q/%q/%q unexpected", c.Variant, c.ActivationDType, c.GraphContractVersion)
	}
	if c.ORTReportedVersion != ortVersion {
		return fmt.Errorf("ort version=%q want %s", c.ORTReportedVersion, ortVersion)
	}
	if c.Provider != "cuda" || !c.CUDAInitialized || !c.StrictEP || c.FallbackReason != "" {
		return fmt.Errorf("CUDA placement mismatch: %+v", *c)
	}
	if !c.HashVerifyEnabled || !(c.EngineInitSeconds > 0) {
		return fmt.Errorf("invalid init evidence: init_s=%v hash_verify=%v", c.EngineInitSeconds, c.HashVerifyEnabled)
	}
	return nil
}

func validateCaseBasics(c *chunkCase) error {
	if c == nil {
		return errors.New("nil case")
	}
	if !isAllowedRepeat(c.Repeat) {
		return fmt.Errorf("case repeat=%d not in frozen list", c.Repeat)
	}
	if c.ChunkTokens <= 0 {
		return fmt.Errorf("case chunk_tokens=%d invalid", c.ChunkTokens)
	}
	if c.PromptPrefix != longPromptPrefix || c.PromptSuffix != longPromptSuffix || c.MaxNewTokens != longMaxNew {
		return fmt.Errorf("case prompt identity mismatch: %+v", *c)
	}
	wantPrompt := longBaseTokens + longRepeatStep*c.Repeat
	if c.PromptTokens != wantPrompt || c.ImageTokens != frozenImageTok || c.TextPromptTokens != wantPrompt-frozenImageTok {
		return fmt.Errorf("case repeat=%d token counts prompt=%d image=%d text=%d want prompt=%d", c.Repeat, c.PromptTokens, c.ImageTokens, c.TextPromptTokens, wantPrompt)
	}
	wantChunks := (c.PromptTokens + c.ChunkTokens - 1) / c.ChunkTokens
	if c.PrefillChunks != wantChunks {
		return fmt.Errorf("case repeat=%d chunk=%d prefill_chunks=%d want %d", c.Repeat, c.ChunkTokens, c.PrefillChunks, wantChunks)
	}
	if c.GeneratedTokens != longOutputTokens || c.FinishReason != "max_new_tokens" || len(c.Tokens) != longOutputTokens {
		return fmt.Errorf("case repeat=%d output mismatch gen=%d reason=%q tokens=%v", c.Repeat, c.GeneratedTokens, c.FinishReason, c.Tokens)
	}
	for _, tok := range c.Tokens {
		if tok < 0 {
			return fmt.Errorf("case repeat=%d negative token %d", c.Repeat, tok)
		}
	}
	if c.TokensSHA256 == "" || c.TokensSHA256 != tokensSHA(c.Tokens) {
		return fmt.Errorf("case repeat=%d tokens_sha256 mismatch", c.Repeat)
	}
	if !(c.PrefillDurationMS > 0) || !(c.DecodeDurationMS > 0) || !(c.WallSeconds > 0) {
		return fmt.Errorf("case repeat=%d has non-positive timing", c.Repeat)
	}
	if c.PeakWorkingSetBytes == 0 || c.PeakPagefileBytes == 0 || c.PageFaultCount == 0 {
		return fmt.Errorf("case repeat=%d invalid process memory samples: ws=%d pagefile=%d faults=%d", c.Repeat, c.PeakWorkingSetBytes, c.PeakPagefileBytes, c.PageFaultCount)
	}
	if c.PeakWorkingSetMiB <= 0 || c.PeakPagefileMiB <= 0 {
		return fmt.Errorf("case repeat=%d invalid process memory MiB", c.Repeat)
	}
	return nil
}

func validateCaseGPUMemory(c *chunkCase) error {
	if c == nil {
		return errors.New("nil case")
	}
	if c.SampledPeakGPUMemoryMiB <= 0 || c.PostCaseGPUMemoryMiB <= 0 || c.PostCaseGPUMemoryMiB >= c.SampledPeakGPUMemoryMiB {
		return fmt.Errorf("case repeat=%d invalid GPU memory envelope: peak=%d post=%d", c.Repeat, c.SampledPeakGPUMemoryMiB, c.PostCaseGPUMemoryMiB)
	}
	return nil
}

func buildSummaries(cases []chunkCase, plans []casePlan) ([]caseSummary, error) {
	type groupKey struct {
		group  string
		chunk  int
		repeat int
	}
	order := make([]groupKey, 0)
	grouped := make(map[groupKey][]chunkCase)
	for i := range cases {
		key := groupKey{group: cases[i].Group, chunk: cases[i].ChunkTokens, repeat: cases[i].Repeat}
		if _, ok := grouped[key]; !ok {
			order = append(order, key)
		}
		grouped[key] = append(grouped[key], cases[i])
	}
	if len(order) != len(plans)/runsPerCase {
		return nil, fmt.Errorf("summary group count=%d want %d", len(order), len(plans)/runsPerCase)
	}
	out := make([]caseSummary, 0, len(order))
	for _, key := range order {
		group := grouped[key]
		if len(group) != runsPerCase {
			return nil, fmt.Errorf("group %+v cases=%d want %d", key, len(group), runsPerCase)
		}
		s := summarizeCases(key.group, group)
		out = append(out, s)
	}
	return out, nil
}

func summarizeCases(groupName string, cases []chunkCase) caseSummary {
	s := caseSummary{
		Group:          groupName,
		ChunkTokens:    cases[0].ChunkTokens,
		Repeat:         cases[0].Repeat,
		PromptTokens:   cases[0].PromptTokens,
		PrefillChunks:  cases[0].PrefillChunks,
		Runs:           len(cases),
		TokensEqualAll: true,
		Tokens:         append([]int(nil), cases[0].Tokens...),
		TokensSHA256:   cases[0].TokensSHA256,
	}
	prefillVals := make([]float64, 0, len(cases))
	decodeVals := make([]float64, 0, len(cases))
	wallVals := make([]float64, 0, len(cases))
	var prefillSum float64
	var maxWSBytes, maxPFBytes uint64
	for i := range cases {
		c := &cases[i]
		prefillVals = append(prefillVals, c.PrefillDurationMS)
		decodeVals = append(decodeVals, c.DecodeDurationMS)
		wallVals = append(wallVals, c.WallSeconds)
		prefillSum += c.PrefillDurationMS
		if c.SampledPeakGPUMemoryMiB > s.PeakGPUMemoryMiBMax {
			s.PeakGPUMemoryMiBMax = c.SampledPeakGPUMemoryMiB
		}
		if c.PeakWorkingSetBytes > maxWSBytes {
			maxWSBytes = c.PeakWorkingSetBytes
		}
		if c.PeakPagefileBytes > maxPFBytes {
			maxPFBytes = c.PeakPagefileBytes
		}
		if c.PageFaultCount > s.PeakPageFaultCountMax {
			s.PeakPageFaultCountMax = c.PageFaultCount
		}
		if c.Repeat != s.Repeat || c.ChunkTokens != s.ChunkTokens || c.Group != s.Group || !equalInts(c.Tokens, s.Tokens) || c.TokensSHA256 != s.TokensSHA256 {
			s.TokensEqualAll = false
		}
	}
	sort.Float64s(prefillVals)
	sort.Float64s(decodeVals)
	sort.Float64s(wallVals)
	s.PrefillMSMin = round6(prefillVals[0])
	s.PrefillMSMedian = round6(prefillVals[len(prefillVals)/2])
	s.PrefillMSMax = round6(prefillVals[len(prefillVals)-1])
	s.PrefillMSMean = round6(prefillSum / float64(len(cases)))
	if s.PrefillMSMedian > 0 {
		s.PrefillMSJitterRatio = round6((s.PrefillMSMax - s.PrefillMSMin) / s.PrefillMSMedian)
	}
	s.DecodeMSMedian = round6(decodeVals[len(decodeVals)/2])
	s.WallSecondsMedian = round6(wallVals[len(wallVals)/2])
	s.PeakWorkingSetMiBMax = round3(float64(maxWSBytes) / (1024 * 1024))
	s.PeakPagefileMiBMax = round3(float64(maxPFBytes) / (1024 * 1024))
	s.Pass = s.TokensEqualAll && s.TokensSHA256 == tokensSHA(s.Tokens) && s.Runs == runsPerCase &&
		s.PrefillMSMin > 0 && s.PrefillMSMedian > 0 && s.PrefillMSMax > 0 && s.PrefillMSMean > 0 &&
		s.PrefillMSMin <= s.PrefillMSMedian && s.PrefillMSMedian <= s.PrefillMSMax &&
		s.DecodeMSMedian > 0 && s.WallSecondsMedian > 0 &&
		s.PeakGPUMemoryMiBMax > 0 && s.PeakWorkingSetMiBMax > 0 && s.PeakPagefileMiBMax > 0 &&
		s.PeakPageFaultCountMax > 0
	return s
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

func allCasesPass(cases []chunkCase, plans []casePlan) bool {
	if len(cases) != len(plans) {
		return false
	}
	for i := range cases {
		if cases[i].Name != plans[i].Name || cases[i].Group != plans[i].Group ||
			cases[i].ChunkTokens != plans[i].Chunk || cases[i].Repeat != plans[i].Repeat ||
			cases[i].Run != plans[i].Run || !cases[i].Pass || validateCaseBasics(&cases[i]) != nil {
			return false
		}
	}
	return true
}

func allSummariesPass(summaries []caseSummary) bool {
	if len(summaries) != len(buildCasePlan())/runsPerCase {
		return false
	}
	for i := range summaries {
		if !summaries[i].Pass || !summaries[i].TokensEqualAll {
			return false
		}
	}
	return true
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
	for _, r := range sweepRepeats {
		if r == repeat {
			return true
		}
	}
	for _, r := range stabilityRepeats {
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

func round3(v float64) float64 {
	return float64(int64(v*1e3+0.5)) / 1e3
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
	fmt.Fprintf(os.Stderr, "qwen3vl4bchunksweep: "+format+"\n", args...)
	os.Exit(1)
}
