// Command qwen3vl4bprofile produces the frozen Phase 39 Qwen3-VL-4B FP16
// long-context profiler and memory-cliff root-cause report.
package main

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	_ "embed"
	"encoding/csv"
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

	"github.com/DavidSche/raven-onnxruntime/tools/vlm_m39/internal/profilereport"
	"github.com/DavidSche/raven-onnxruntime/vision/qwen3vl"
	"github.com/DavidSche/raven-onnxruntime/vision/vlm"
)

const (
	childTimeout           = 15 * time.Minute
	postCaseSettleTime     = profilereport.PostCaseSettleMS * time.Millisecond
	adapterSamplerName     = "windows_typeperf_pdh_csv"
	profileListDecoderGlob = "profile_decoder_*.json"
	profileNodeDurationUS  = "microseconds"
)

var (
	adapterCounters = []string{
		`\GPU Adapter Memory(*)\Dedicated Usage`,
		`\GPU Adapter Memory(*)\Shared Usage`,
	}
	profileMemoryFields = []string{
		"mem_bytes_in_use",
		"mem_in_use_peak",
		"mem_arena_held",
		"mem_bytes_requested_in_use",
		"activation_size",
		"output_size",
		"input_type_shape",
		"output_type_shape",
	}
)

//go:embed fixtures/small_96x64.png
var fixturePNG []byte

func main() {
	modelDir := flag.String("model-dir", envOr("RAVEN_VLM_MODEL_DIR", profilereport.DefaultModelDir), "Qwen3-VL-4B artifact directory")
	ortLib := flag.String("ort-lib", envOr("RAVEN_ORT_LIB_PATH", ""), "ONNX Runtime DLL/so (must expose CUDAExecutionProvider)")
	outPath := flag.String("out", profilereport.DefaultProfileReportPath, "output report JSON path")
	graphAuditPath := flag.String("graph-audit", profilereport.GraphAuditPath, "frozen graph audit JSON path")
	sourceManifestPath := flag.String("source-manifest", profilereport.SourceManifestPath, "Phase 39 source manifest path")
	childChunk := flag.Int(profilereport.ChildChunkFlag, 0, "internal: prefill chunk size for one case child")
	childRepeat := flag.Int(profilereport.ChildRepeatFlag, profilereport.ChildFlagSentinel, "internal: run one case point in this process")
	childOut := flag.String(profilereport.ChildOutFlag, "", "internal: child case result JSON path")
	childProfileDir := flag.String(profilereport.ChildProfileDirFlag, "", "internal: directory for ORT run-level decoder profile JSON files")
	flag.Parse()

	if *childRepeat != profilereport.ChildFlagSentinel {
		if err := runCaseChild(*modelDir, *ortLib, *childChunk, *childRepeat, *childOut, *childProfileDir); err != nil {
			fatal("case child chunk=%d repeat=%d: %v", *childChunk, *childRepeat, err)
		}
		return
	}
	if strings.TrimSpace(*ortLib) == "" {
		fatal("ORT library path is empty (set -ort-lib or RAVEN_ORT_LIB_PATH)")
	}
	if err := runParent(*modelDir, *ortLib, *outPath, *graphAuditPath, *sourceManifestPath); err != nil {
		fatal("%v", err)
	}
}

func runParent(modelDir, ortLib, outPath, graphAuditPath, sourceManifestPath string) error {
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
	if manifestSHA != profilereport.ManifestSHA256 {
		return fmt.Errorf("manifest sha256=%s want %s", manifestSHA, profilereport.ManifestSHA256)
	}
	if len(manifestRaw) != profilereport.ManifestBytes {
		return fmt.Errorf("manifest bytes=%d want %d", len(manifestRaw), profilereport.ManifestBytes)
	}
	_, rawSHA, pngSHA, err := loadFixture()
	if err != nil {
		return fmt.Errorf("load fixture: %w", err)
	}
	if rawSHA != profilereport.FixtureRawSHA || pngSHA != profilereport.FixturePNGSHA {
		return fmt.Errorf("fixture hashes raw=%s png=%s do not match frozen constants", rawSHA, pngSHA)
	}
	graphBinding, err := loadGraphAudit(graphAuditPath)
	if err != nil {
		return err
	}
	sourceBinding, err := loadSourceManifest(sourceManifestPath)
	if err != nil {
		return err
	}
	host, err := collectHostInfo()
	if err != nil {
		return err
	}
	idleBefore, err := queryGPUUsedMiB()
	if err != nil {
		return fmt.Errorf("query idle GPU memory: %w", err)
	}
	plans := profilereport.AllPlans()
	profileCases := make([]profilereport.CaseResult, 0, profilereport.ProfileCaseCount)
	cliffCases := make([]profilereport.CaseResult, 0, profilereport.CliffCaseCount)
	for i, plan := range plans {
		c, err := runCaseSubprocess(modelAbs, ortLib, plan, host.GPUTotalMemoryMiB, idleBefore)
		if err != nil {
			return fmt.Errorf("case %d/%d %s: %w", i+1, len(plans), plan.Name, err)
		}
		if plan.Group == "profile" {
			profileCases = append(profileCases, c)
		} else {
			cliffCases = append(cliffCases, c)
		}
		profileInfo := "profile=no"
		if c.Profile != nil {
			profileInfo = fmt.Sprintf("profile=yes files=%d attn_share=%.4f", c.Profile.DecoderProfileFilesTotal, c.Profile.Aggregate.AttentionShapeDurationShare)
		}
		fmt.Printf("CASE %d/%d %s prompt_tokens=%d chunks=%d init_s=%.3f prefill_ms=%.3f decode_ms=%.3f wall_s=%.3f peak_gpu_mib=%d post_gpu_mib=%d ws_mib=%.1f pagefile_mib=%.1f faults=%d adapter_shared_delta=%d %s tokens=%v\n",
			i+1, len(plans), c.Name, c.PromptTokens, c.PrefillChunks, c.EngineInitSeconds, c.PrefillDurationMS, c.DecodeDurationMS, c.WallSeconds,
			c.SampledPeakGPUMemoryMiB, c.PostCaseGPUMemoryMiB, c.PeakWorkingSetMiB, c.PeakPagefileMiB, c.PageFaultCount,
			c.AdapterMemory.SharedDeltaBytes, profileInfo, c.Tokens)
	}
	limitations := []string{
		"Live Go vision/vlm runtime benchmark on one Windows x64 host (NVIDIA GeForce RTX 4070 Ti, 12 GiB) with the canonical 96x64 fixture and a synthetic repeated-prefix long prompt under CUDA require_gpu strict EP; it is not multi-host, multi-image, task-quality or production-service evidence.",
		"Each of the 8 cases runs once in an independent subprocess with manifest hash verification and generates 2 greedy tokens; single-run timings are not repeated and do not establish tail-latency quantiles or run-to-run jitter distributions.",
		"ONNX Runtime run-level profiling writes one JSON file per decoder run (profile_decoder_*.json) with node names, durations in microseconds, provider, input/output shapes, output/activation bytes and allocator counters; values are ORT-reported microsecond-rounded integers, not CUDA hardware counters or a kernel timeline, and profile files are deleted after parsing.",
		"Attention-shaped nodes are identified structurally (output rank >= 4, last dimension == capacity, penultimate dimension == chunk_tokens); attention duration share is the sum of matching node durations divided by all node durations, not a critical-path attribution.",
		"Whole-device GPU memory.used is sampled by nvidia-smi at 100 ms, process peak working set/pagefile/page-fault count via Windows PSAPI at 100 ms, and adapter dedicated/shared usage via typeperf PDH at 1 s for the adapter pair with the largest sampled dedicated+shared footprint; coarse sampling can miss sub-sample peaks and does not attribute memory to individual allocations.",
		"Root-cause confirmation is bounded to the observed evidence chain (full-capacity attention score tensors, per-chunk full-capacity ScatterND KV copies, a >3x prefill cliff at chunk 256 and correlated memory pressure); alternative mechanisms such as workspace allocation fallback, WDDM paging or operator-path effects were not isolated by an interventional experiment.",
		"Profile cases cover chunk 256/512/1024 at repeat 2000 and chunk 256 at repeat 2500 (max 7586 prompt tokens); cliff cases cover chunk 256 at repeats 2200/2300/2400/2450; exact 8190-token prompts and chunk sizes 512/1024 at 7586 tokens were not profiled.",
		"Adapter memory sampling selects one typeperf PDH adapter pair (largest sampled dedicated+shared bytes) and does not separate integrated/shared adapter LUIDs or per-process GPU allocations; an unavailable or unparseable typeperf sample fails generation rather than silently degrading.",
		"No production code, default PrefillChunkTokens=1024, model graph, weights, published 4B manifest, thresholds, M6 golden values or Phase 1-38 frozen reports were changed; recommended_chunk_tokens_for_long_context=256 is a caller-config recommendation only, and the Phase 39 source manifest rehashes vision/vlm+vision/qwen3vl while preserving historical m5/m6 aggregate SHAs.",
		"No quantization, CUDA graph capture, concurrent/multi-engine throughput, multi-image/multi-turn/video, long-output decode, Linux/macOS/CoreCL evidence or Python ORT CUDA run is included; vlm.Engine.Generate serializes calls with opMu.",
	}
	rep := profilereport.Report{
		Schema:      profilereport.ReportSchema,
		ReportType:  profilereport.ReportType,
		GeneratedAt: time.Now().UTC().Format(time.RFC3339),
		Method:      profilereport.Method,
		Host:        host,
		Model: profilereport.ModelInfo{
			ModelFamily:            profilereport.ModelFamily,
			ModelRevision:          profilereport.ModelRevision,
			WeightsSHA256:          profilereport.WeightsSHA256,
			SourceExportRecordSHA:  profilereport.ExportRecordSHA256,
			GraphContractVersion:   profilereport.GraphContractVersion,
			Variant:                "fp16",
			Precision:              "fp16",
			ThresholdVersion:       profilereport.ThresholdVersion,
			ManifestSHA256:         manifestSHA,
			ManifestBytes:          int64(len(manifestRaw)),
			ManifestModelVersion:   profilereport.ExpectedManifestVer,
			ManifestModelDirectory: modelAbs,
		},
		Fixture: profilereport.FixtureInfo{
			Name:                   profilereport.FixtureName,
			Seed:                   profilereport.FixtureSeed,
			Height:                 profilereport.FixtureHeight,
			Width:                  profilereport.FixtureWidth,
			Prompt:                 profilereport.FixturePrompt,
			ImageRawRGBSHA256:      rawSHA,
			FixturePNGSHA256:       pngSHA,
			FrozenInputIDsShape:    []int{1, profilereport.FrozenInputLen},
			FrozenImageGridTHW:     [][]int{{1, 14, 20}},
			FrozenPixelValuesShape: []int{280, 1536},
			FrozenE2ETokens:        []int{profilereport.FrozenToken0, profilereport.FrozenToken1, profilereport.FrozenToken2},
		},
		Config: profilereport.RunConfig{
			ProfileChunkTokens:           append([]int(nil), profilereport.ProfileChunkTokens...),
			ProfileRepeat:                profilereport.ProfileRepeat,
			CliffRepeats:                 append([]int(nil), profilereport.CliffRepeats...),
			CliffChunkTokens:             profilereport.CliffChunk,
			RunsPerCase:                  profilereport.RunsPerCase,
			MaxNewTokens:                 profilereport.LongMaxNew,
			MemoryIntervalMS:             profilereport.MemoryIntervalMS,
			ProcessSampleIntervalMS:      profilereport.ProcessIntervalMS,
			AdapterMemoryIntervalSeconds: 1,
			PostCaseSettleMS:             profilereport.PostCaseSettleMS,
			LongPromptPrefix:             profilereport.LongPromptPrefix,
			LongPromptSuffix:             profilereport.LongPromptSuffix,
			FrozenInputTokens:            profilereport.FrozenInputLen,
			FrozenImageTokens:            profilereport.FrozenImageTok,
			RepeatTokenStep:              profilereport.LongRepeatStep,
			ProductionDefaultChunkTokens: profilereport.ProdDefaultChunk,
			ProductionDefaultChanged:     false,
			ProfileListDecoderFiles:      profileListDecoderGlob,
			ProfileNodeDurationUnit:      profileNodeDurationUS,
			ProfileMemoryFields:          append([]string(nil), profileMemoryFields...),
			GraphAuditFile:               profilereport.GraphAuditPath,
			SourceManifestFile:           profilereport.SourceManifestPath,
		},
		GraphAudit:     graphBinding,
		SourceManifest: sourceBinding,
		MemoryGPU: profilereport.GPUMemoryInfo{
			IdleBeforeMiB:      idleBefore,
			SampleIntervalMS:   profilereport.MemoryIntervalMS,
			PostCaseSettleMS:   profilereport.PostCaseSettleMS,
			AdapterSampler:     adapterSamplerName,
			AdapterCounters:    append([]string(nil), adapterCounters...),
			AdapterIntervalSec: 1,
		},
		ProfileCases: profileCases,
		CliffCases:   cliffCases,
		Analysis:     profilereport.ComputeAnalysis(profileCases, cliffCases, host.GPUTotalMemoryMiB),
		Limitations:  limitations,
		Pass:         true,
	}
	if err := profilereport.ValidateReport(&rep); err != nil {
		raw, _ := json.MarshalIndent(rep, "", "  ")
		fmt.Fprintln(os.Stderr, string(raw))
		return fmt.Errorf("report validation failed: %w", err)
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
	fmt.Printf("OK schema=%s report_sha256=%s bytes=%d pass=%v profile_cases=%d cliff_cases=%d root_cause=%v max_prompt=%d attention_share=%.4f-%.4f cliff_edge=%d slow_over_baseline=%.3f shared_spill=%v\n",
		profilereport.ReportSchema, sha256Hex(raw), len(raw), rep.Pass, len(profileCases), len(cliffCases),
		rep.Analysis.RootCauseConfirmed, rep.Analysis.MaxPromptTokensTested,
		rep.Analysis.AttentionDurationShareMin, rep.Analysis.AttentionDurationShareMax,
		rep.Analysis.MemoryCliffEdgeRepeat, rep.Analysis.MemoryCliffSlowOverBaseline,
		rep.Analysis.SharedAdapterSpillObserved)
	return nil
}

func runCaseChild(modelDir, ortLib string, chunk, repeat int, outPath, profileDir string) error {
	if chunk <= 0 {
		return fmt.Errorf("invalid chunk %d", chunk)
	}
	if !profilereport.IsAllowedRepeat(repeat) {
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
	if got := sha256Hex(manifestRaw); got != profilereport.ManifestSHA256 {
		return fmt.Errorf("manifest sha256=%s want %s", got, profilereport.ManifestSHA256)
	}
	img, rawSHA, pngSHA, err := loadFixture()
	if err != nil {
		return fmt.Errorf("load fixture: %w", err)
	}
	if rawSHA != profilereport.FixtureRawSHA || pngSHA != profilereport.FixturePNGSHA {
		return errors.New("fixture hashes do not match frozen constants")
	}
	sampler := startProcessSampler(profilereport.ProcessIntervalMS)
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
	c := profilereport.CaseResult{
		ChunkTokens:          chunk,
		Repeat:               repeat,
		PromptPrefix:         profilereport.LongPromptPrefix,
		PromptSuffix:         profilereport.LongPromptSuffix,
		MaxNewTokens:         profilereport.LongMaxNew,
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
	if err := checkChildExecution(&c); err != nil {
		return fmt.Errorf("execution placement check: %w", err)
	}
	if profileDir != "" {
		if err := os.MkdirAll(profileDir, 0o755); err != nil {
			return fmt.Errorf("create profile dir: %w", err)
		}
		eng.SetBenchmarkProfilePrefix(filepath.Join(profileDir, "profile"))
	}
	chunkObserver := make([]profilereport.ChunkObservation, 0, 32)
	eng.SetBenchmarkPrefillChunkDoneObserver(func(start, end int, elapsed time.Duration) {
		chunkObserver = append(chunkObserver, profilereport.ChunkObservation{
			Start:     start,
			End:       end,
			ElapsedMS: round6(durationMS(elapsed)),
		})
	})
	prompt := strings.Repeat(profilereport.LongPromptPrefix, repeat) + profilereport.LongPromptSuffix
	ctx, cancel := context.WithTimeout(context.Background(), childTimeout)
	defer cancel()
	start := time.Now()
	res, err := eng.Chat(ctx, img, qwen3vl.ChatRequest{
		UserPrompt: prompt,
		Generation: vlm.Request{MaxNewTokens: profilereport.LongMaxNew, Temperature: 0},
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
	c.ChunkObserver = chunkObserver
	var sum float64
	for _, ch := range chunkObserver {
		sum += ch.ElapsedMS
	}
	c.ChunkObserverSumMS = round6(sum)
	c.Pass = true
	if err := profilereport.ValidateCaseBasics(&c, false); err != nil {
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

func checkChildExecution(c *profilereport.CaseResult) error {
	if c == nil {
		return errors.New("nil case")
	}
	if c.Variant != "fp16" || c.ActivationDType != "float16" || c.GraphContractVersion != profilereport.GraphContractVersion {
		return fmt.Errorf("variant/dtype/graph=%q/%q/%q unexpected", c.Variant, c.ActivationDType, c.GraphContractVersion)
	}
	if c.ORTReportedVersion != profilereport.ORTVersion {
		return fmt.Errorf("ort version=%q want %s", c.ORTReportedVersion, profilereport.ORTVersion)
	}
	if c.Provider != "cuda" || !c.CUDAInitialized || !c.StrictEP || c.FallbackReason != "" {
		return fmt.Errorf("CUDA placement mismatch: %+v", *c)
	}
	if !c.HashVerifyEnabled || !(c.EngineInitSeconds > 0) {
		return fmt.Errorf("invalid init evidence: init_s=%v hash_verify=%v", c.EngineInitSeconds, c.HashVerifyEnabled)
	}
	return nil
}

func runCaseSubprocess(modelAbs, ortLib string, plan profilereport.Plan, gpuTotalMiB, idleBefore int) (profilereport.CaseResult, error) {
	exe, err := os.Executable()
	if err != nil {
		return profilereport.CaseResult{}, fmt.Errorf("resolve executable: %w", err)
	}
	tmp, err := os.CreateTemp("", "qwen3vl4bprofile-case-*.json")
	if err != nil {
		return profilereport.CaseResult{}, fmt.Errorf("create child output temp: %w", err)
	}
	tmpPath := tmp.Name()
	if err := tmp.Close(); err != nil {
		_ = os.Remove(tmpPath)
		return profilereport.CaseResult{}, fmt.Errorf("close child output temp: %w", err)
	}
	defer func() { _ = os.Remove(tmpPath) }()
	var profileDir string
	if plan.Group == "profile" {
		profileDir, err = os.MkdirTemp("", "qwen3vl4bprofile-prof-*")
		if err != nil {
			return profilereport.CaseResult{}, fmt.Errorf("create profile dir: %w", err)
		}
		defer func() { _ = os.RemoveAll(profileDir) }()
	}
	gpuSampler, err := startGPUSampler(profilereport.MemoryIntervalMS)
	if err != nil {
		return profilereport.CaseResult{}, fmt.Errorf("start GPU sampler: %w", err)
	}
	adapter, err := startAdapterSampler()
	if err != nil {
		_, _ = gpuSampler.stop()
		return profilereport.CaseResult{}, fmt.Errorf("start adapter sampler: %w", err)
	}
	args := []string{
		"-model-dir", modelAbs,
		"-ort-lib", ortLib,
		"-" + profilereport.ChildChunkFlag, strconv.Itoa(plan.Chunk),
		"-" + profilereport.ChildRepeatFlag, strconv.Itoa(plan.Repeat),
		"-" + profilereport.ChildOutFlag, tmpPath,
	}
	if profileDir != "" {
		args = append(args, "-"+profilereport.ChildProfileDirFlag, profileDir)
	}
	ctx, cancel := context.WithTimeout(context.Background(), childTimeout)
	defer cancel()
	cmd := exec.CommandContext(ctx, exe, args...)
	out, runErr := cmd.CombinedOutput()
	peak, stopGPUErr := gpuSampler.stop()
	adapterStats, adapterErr := adapter.stop()
	if runErr != nil {
		return profilereport.CaseResult{}, fmt.Errorf("child failed (gpu_stop_err=%v adapter_stop_err=%v): %w: %s", stopGPUErr, adapterErr, runErr, tailString(string(out), 1200))
	}
	if stopGPUErr != nil {
		return profilereport.CaseResult{}, fmt.Errorf("GPU sampler: %w", stopGPUErr)
	}
	if adapterErr != nil {
		return profilereport.CaseResult{}, fmt.Errorf("adapter sampler: %w", adapterErr)
	}
	raw, err := os.ReadFile(tmpPath)
	if err != nil {
		return profilereport.CaseResult{}, fmt.Errorf("read child result: %w", err)
	}
	var c profilereport.CaseResult
	if err := json.Unmarshal(raw, &c); err != nil {
		return profilereport.CaseResult{}, fmt.Errorf("parse child result: %w", err)
	}
	if c.ChunkTokens != plan.Chunk || c.Repeat != plan.Repeat {
		return profilereport.CaseResult{}, fmt.Errorf("child result chunk/repeat mismatch: %d/%d want %d/%d", c.ChunkTokens, c.Repeat, plan.Chunk, plan.Repeat)
	}
	c.Name = plan.Name
	c.Group = plan.Group
	c.Run = plan.Run
	if plan.Group == "profile" {
		p, err := summarizeProfileDir(profileDir, &c)
		if err != nil {
			return profilereport.CaseResult{}, fmt.Errorf("summarize decoder profiles: %w", err)
		}
		if err := os.RemoveAll(profileDir); err != nil {
			return profilereport.CaseResult{}, fmt.Errorf("delete profile dir: %w", err)
		}
		if _, err := os.Stat(profileDir); !os.IsNotExist(err) {
			return profilereport.CaseResult{}, fmt.Errorf("profile dir still exists after delete: %v", err)
		}
		p.ProfileFilesDeleted = true
		c.Profile = p
	} else {
		if c.Profile != nil {
			return profilereport.CaseResult{}, errors.New("child unexpectedly returned profile summary for cliff case")
		}
	}
	time.Sleep(postCaseSettleTime)
	post, err := queryGPUUsedMiB()
	if err != nil {
		return profilereport.CaseResult{}, fmt.Errorf("query post-case GPU memory: %w", err)
	}
	if peak <= 0 || peak > gpuTotalMiB {
		return profilereport.CaseResult{}, fmt.Errorf("sampled peak GPU memory %d MiB outside (0,%d]", peak, gpuTotalMiB)
	}
	if post < 0 || post > gpuTotalMiB {
		return profilereport.CaseResult{}, fmt.Errorf("post-case GPU memory %d MiB outside [0,%d]", post, gpuTotalMiB)
	}
	if peak < idleBefore || post >= peak {
		return profilereport.CaseResult{}, fmt.Errorf("GPU memory envelope invalid: idle=%d peak=%d post=%d", idleBefore, peak, post)
	}
	c.SampledPeakGPUMemoryMiB = peak
	c.PostCaseGPUMemoryMiB = post
	c.AdapterMemory = adapterStats
	c.Pass = true
	if err := profilereport.ValidateCaseComplete(&c, plan, gpuTotalMiB, idleBefore, plan.Group == "profile"); err != nil {
		return profilereport.CaseResult{}, fmt.Errorf("case validation failed: %w", err)
	}
	return c, nil
}

func summarizeProfileDir(dir string, c *profilereport.CaseResult) (*profilereport.ProfileSummary, error) {
	matches, err := filepath.Glob(filepath.Join(dir, profileListDecoderGlob))
	if err != nil {
		return nil, fmt.Errorf("glob decoder profile files: %w", err)
	}
	sort.Strings(matches)
	wantFiles := c.PrefillChunks + 1
	if len(matches) != wantFiles {
		return nil, fmt.Errorf("decoder profile files=%d want %d (patterns=%s)", len(matches), wantFiles, profileListDecoderGlob)
	}
	capacity := c.PromptTokens + 1
	prefillRuns := make([]profilereport.ProfileRunSummary, 0, c.PrefillChunks)
	for i := 0; i < c.PrefillChunks; i++ {
		ch := c.ChunkObserver[i]
		spec := profilereport.ProfileRunSpec{
			Index:       i,
			Kind:        "prefill_chunk",
			ChunkStart:  ch.Start,
			ChunkEnd:    ch.End,
			ChunkTokens: ch.End - ch.Start,
			ObserverMS:  ch.ElapsedMS,
			Capacity:    capacity,
		}
		summary, err := profilereport.SummarizeDecoderProfile(matches[i], spec)
		if err != nil {
			return nil, fmt.Errorf("prefill chunk %d profile %s: %w", i, filepath.Base(matches[i]), err)
		}
		prefillRuns = append(prefillRuns, summary)
	}
	decodeSpec := profilereport.ProfileRunSpec{
		Index:       c.PrefillChunks,
		Kind:        "decode_step",
		ChunkStart:  -1,
		ChunkEnd:    -1,
		ChunkTokens: 1,
		ObserverMS:  0,
		Capacity:    capacity,
	}
	decodeSummary, err := profilereport.SummarizeDecoderProfile(matches[c.PrefillChunks], decodeSpec)
	if err != nil {
		return nil, fmt.Errorf("decode step profile %s: %w", filepath.Base(matches[c.PrefillChunks]), err)
	}
	return &profilereport.ProfileSummary{
		DecoderProfileFilesTotal: len(matches),
		PrefillProfileFiles:      c.PrefillChunks,
		DecodeProfileFiles:       1,
		ProfileFilesDeleted:      false,
		Capacity:                 capacity,
		PrefillRuns:              prefillRuns,
		DecodeRuns:               []profilereport.ProfileRunSummary{decodeSummary},
		Aggregate:                profilereport.BuildPrefillAggregate(prefillRuns, capacity),
	}, nil
}

func loadGraphAudit(path string) (profilereport.GraphAuditBinding, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return profilereport.GraphAuditBinding{}, fmt.Errorf("read graph audit %s: %w", path, err)
	}
	if len(raw) != profilereport.GraphAuditBytes || sha256Hex(raw) != profilereport.GraphAuditSHA256 {
		return profilereport.GraphAuditBinding{}, fmt.Errorf("graph audit %s bytes=%d sha=%s does not match frozen %d/%s",
			path, len(raw), sha256Hex(raw), profilereport.GraphAuditBytes, profilereport.GraphAuditSHA256)
	}
	audit, err := profilereport.DecodeGraphAudit(raw)
	if err != nil {
		return profilereport.GraphAuditBinding{}, err
	}
	if err := profilereport.ValidateGraphAudit(audit); err != nil {
		return profilereport.GraphAuditBinding{}, err
	}
	return profilereport.GraphAuditBinding{
		FileSHA256: sha256Hex(raw),
		FileBytes:  int64(len(raw)),
		Audit:      *audit,
	}, nil
}

func loadSourceManifest(path string) (profilereport.SourceManifestBinding, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return profilereport.SourceManifestBinding{}, fmt.Errorf("read source manifest %s: %w", path, err)
	}
	if len(raw) != profilereport.SourceManifestBytes || sha256Hex(raw) != profilereport.SourceManifestSHA256 {
		return profilereport.SourceManifestBinding{}, fmt.Errorf("source manifest %s bytes=%d sha=%s does not match frozen %d/%s",
			path, len(raw), sha256Hex(raw), profilereport.SourceManifestBytes, profilereport.SourceManifestSHA256)
	}
	binding := profilereport.SourceManifestBinding{
		Schema:                      profilereport.SourceManifestSchema,
		File:                        profilereport.SourceManifestPath,
		FileSHA256:                  sha256Hex(raw),
		FileBytes:                   int64(len(raw)),
		HistoricalM5AggregateSHA256: profilereport.HistoricalM5Aggregate,
		HistoricalM6AggregateSHA256: profilereport.HistoricalM6Aggregate,
		Note:                        "historical m5/m6 aggregate SHAs are preserved for provenance; the Phase 39 manifest independently rehashes vision/vlm and vision/qwen3vl after adding benchmark hooks",
	}
	var sawSchema, sawRoots, sawAggregate, sawFiles bool
	entryDigests := make([]string, 0, 80)
	lines := strings.Split(strings.TrimSpace(string(raw)), "\n")
	for i, line := range lines {
		line = strings.TrimRight(line, "\r")
		if strings.HasPrefix(line, "# ") {
			rest := strings.TrimSpace(strings.TrimPrefix(line, "# "))
			switch {
			case strings.HasPrefix(rest, "schema "):
				got := strings.TrimSpace(strings.TrimPrefix(rest, "schema "))
				if got != profilereport.SourceManifestSchema {
					return binding, fmt.Errorf("source manifest schema=%q want %q", got, profilereport.SourceManifestSchema)
				}
				sawSchema = true
			case strings.HasPrefix(rest, "roots "):
				rawRoots := strings.Split(strings.TrimSpace(strings.TrimPrefix(rest, "roots ")), ",")
				for _, r := range rawRoots {
					r = strings.TrimSpace(r)
					if r != "" {
						binding.Roots = append(binding.Roots, r)
					}
				}
				sawRoots = true
			case strings.HasPrefix(rest, "aggregate_sha256 "):
				binding.AggregateSHA256 = strings.TrimSpace(strings.TrimPrefix(rest, "aggregate_sha256 "))
				sawAggregate = true
			case strings.HasPrefix(rest, "files "):
				fields := strings.Fields(rest)
				if len(fields) != 4 || fields[2] != "lines" {
					return binding, fmt.Errorf("source manifest malformed files header %q", rest)
				}
				f, err1 := strconv.Atoi(fields[1])
				l, err2 := strconv.Atoi(fields[3])
				if err1 != nil || err2 != nil || f <= 0 || l <= 0 {
					return binding, fmt.Errorf("source manifest invalid files/lines header %q", rest)
				}
				binding.Files = f
				binding.Lines = l
				sawFiles = true
			default:
				return binding, fmt.Errorf("source manifest unknown header %q at line %d", line, i+1)
			}
			continue
		}
		if strings.TrimSpace(line) == "" {
			continue
		}
		parts := strings.SplitN(line, "  ", 2)
		if len(parts) != 2 || len(parts[0]) != 64 || parts[1] == "" {
			return binding, fmt.Errorf("source manifest malformed entry at line %d", i+1)
		}
		entryDigests = append(entryDigests, parts[0])
	}
	if !sawSchema || !sawRoots || !sawAggregate || !sawFiles || len(entryDigests) != binding.Files {
		return binding, fmt.Errorf("source manifest headers incomplete: schema=%v roots=%v aggregate=%v files=%v entries=%d",
			sawSchema, sawRoots, sawAggregate, sawFiles, len(entryDigests))
	}
	agg := sha256Hex([]byte(strings.Join(entryDigests, "\n") + "\n"))
	if agg != binding.AggregateSHA256 {
		return binding, fmt.Errorf("source manifest aggregate mismatch: entries=%s header=%s", agg, binding.AggregateSHA256)
	}
	if len(binding.Roots) == 0 {
		return binding, errors.New("source manifest roots empty")
	}
	return binding, nil
}

func collectHostInfo() (profilereport.HostInfo, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, "nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits")
	out, err := cmd.Output()
	if err != nil {
		return profilereport.HostInfo{}, fmt.Errorf("query GPU metadata via nvidia-smi: %w", err)
	}
	line := strings.TrimSpace(strings.Split(string(out), "\n")[0])
	parts := strings.Split(line, ",")
	if len(parts) != 3 {
		return profilereport.HostInfo{}, fmt.Errorf("unexpected nvidia-smi metadata %q", line)
	}
	total, err := strconv.Atoi(strings.TrimSpace(parts[1]))
	if err != nil || total <= 0 {
		return profilereport.HostInfo{}, fmt.Errorf("invalid nvidia-smi total memory %q", parts[1])
	}
	return profilereport.HostInfo{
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

type adapterSampler struct {
	cancel  context.CancelFunc
	cmd     *exec.Cmd
	done    chan struct{}
	path    string
	mu      sync.Mutex
	waitErr error
}

func startAdapterSampler() (*adapterSampler, error) {
	f, err := os.CreateTemp("", "qwen3vl4bprofile-typeperf-*.csv")
	if err != nil {
		return nil, err
	}
	path := f.Name()
	if err := f.Close(); err != nil {
		_ = os.Remove(path)
		return nil, err
	}
	if err := os.Remove(path); err != nil {
		return nil, err
	}
	ctx, cancel := context.WithCancel(context.Background())
	args := []string{
		adapterCounters[0],
		adapterCounters[1],
		"-si", "1",
		"-f", "CSV",
		"-o", path,
	}
	cmd := exec.CommandContext(ctx, "typeperf", args...)
	cmd.Stdout = io.Discard
	cmd.Stderr = io.Discard
	if err := cmd.Start(); err != nil {
		cancel()
		_ = os.Remove(path)
		return nil, fmt.Errorf("start typeperf: %w", err)
	}
	s := &adapterSampler{cancel: cancel, cmd: cmd, done: make(chan struct{}), path: path}
	go func() {
		err := cmd.Wait()
		s.mu.Lock()
		s.waitErr = err
		s.mu.Unlock()
		close(s.done)
	}()
	// Let typeperf write at least one baseline sample before the child starts.
	time.Sleep(1200 * time.Millisecond)
	return s, nil
}

func (s *adapterSampler) stop() (profilereport.AdapterMemoryStats, error) {
	s.cancel()
	select {
	case <-s.done:
	case <-time.After(4 * time.Second):
		_ = s.cmd.Process.Kill()
		<-s.done
	}
	var raw []byte
	var err error
	for i := 0; i < 30; i++ {
		raw, err = os.ReadFile(s.path)
		if err == nil && len(raw) > 0 {
			break
		}
		time.Sleep(100 * time.Millisecond)
	}
	removeErr := error(nil)
	for i := 0; i < 10; i++ {
		if e := os.Remove(s.path); e == nil || os.IsNotExist(e) {
			removeErr = nil
			break
		} else {
			removeErr = e
			time.Sleep(100 * time.Millisecond)
		}
	}
	if err != nil || len(raw) == 0 {
		return profilereport.AdapterMemoryStats{}, fmt.Errorf("read typeperf CSV %s: %w", s.path, err)
	}
	stats, err := parseAdapterCSV(raw)
	if err != nil {
		return profilereport.AdapterMemoryStats{}, err
	}
	if removeErr != nil {
		return profilereport.AdapterMemoryStats{}, fmt.Errorf("remove typeperf CSV: %w", removeErr)
	}
	return stats, nil
}

func parseAdapterCSV(raw []byte) (profilereport.AdapterMemoryStats, error) {
	var out profilereport.AdapterMemoryStats
	reader := csv.NewReader(bytes.NewReader(raw))
	reader.FieldsPerRecord = -1
	reader.LazyQuotes = true
	rows, err := reader.ReadAll()
	if err != nil {
		return out, fmt.Errorf("parse typeperf CSV: %w", err)
	}
	if len(rows) < 2 {
		return out, fmt.Errorf("typeperf CSV has only %d rows", len(rows))
	}
	type pairCols struct {
		luid string
		ded  int
		shr  int
	}
	byLUID := map[string]*pairCols{}
	header := rows[0]
	for i, cell := range header {
		cell = strings.TrimSpace(cell)
		idx := strings.Index(cell, "GPU Adapter Memory(")
		if idx < 0 {
			continue
		}
		rest := cell[idx+len("GPU Adapter Memory("):]
		end := strings.Index(rest, ")")
		if end < 0 {
			return out, fmt.Errorf("malformed adapter counter header %q", cell)
		}
		luid := rest[:end]
		p := byLUID[luid]
		if p == nil {
			p = &pairCols{luid: luid, ded: -1, shr: -1}
			byLUID[luid] = p
		}
		lower := strings.ToLower(cell)
		switch {
		case strings.HasSuffix(lower, "dedicated usage"):
			p.ded = i
		case strings.HasSuffix(lower, "shared usage"):
			p.shr = i
		}
	}
	if len(byLUID) == 0 {
		return out, errors.New("typeperf CSV header has no GPU Adapter Memory counters")
	}
	type series struct {
		luid          string
		dedicated     []int64
		shared        []int64
		firstDedBytes int64
		peakDedBytes  int64
		peakShrBytes  int64
	}
	seriesByLUID := map[string]*series{}
	for _, p := range byLUID {
		if p.ded < 0 || p.shr < 0 {
			continue
		}
		s := &series{luid: p.luid}
		for r := 1; r < len(rows); r++ {
			row := rows[r]
			if p.ded >= len(row) || p.shr >= len(row) {
				continue
			}
			dv, derr := strconv.ParseInt(strings.TrimSpace(row[p.ded]), 10, 64)
			sv, serr := strconv.ParseInt(strings.TrimSpace(row[p.shr]), 10, 64)
			if derr != nil || serr != nil || dv < 0 || sv < 0 {
				continue
			}
			s.dedicated = append(s.dedicated, dv)
			s.shared = append(s.shared, sv)
		}
		if len(s.dedicated) == 0 {
			continue
		}
		s.firstDedBytes = s.dedicated[0]
		for _, v := range s.dedicated {
			if v > s.peakDedBytes {
				s.peakDedBytes = v
			}
		}
		for _, v := range s.shared {
			if v > s.peakShrBytes {
				s.peakShrBytes = v
			}
		}
		seriesByLUID[p.luid] = s
	}
	if len(seriesByLUID) == 0 {
		return out, errors.New("typeperf CSV has no parseable GPU adapter samples")
	}
	var chosen *series
	maxFootprint := int64(-1)
	luids := make([]string, 0, len(seriesByLUID))
	for luid := range seriesByLUID {
		luids = append(luids, luid)
	}
	sort.Strings(luids)
	for _, luid := range luids {
		s := seriesByLUID[luid]
		fp := s.peakDedBytes + s.peakShrBytes
		if fp > maxFootprint {
			maxFootprint = fp
			chosen = s
		}
	}
	if chosen == nil || len(chosen.dedicated) == 0 {
		return out, errors.New("no GPU adapter pair selected")
	}
	out.Available = true
	out.Sampler = adapterSamplerName
	out.Counters = append([]string(nil), adapterCounters...)
	out.IntervalSeconds = 1
	out.Samples = len(chosen.dedicated)
	out.BaselineDedicatedBytes = chosen.firstDedBytes
	out.BaselineSharedBytes = chosen.shared[0]
	out.FirstSampleDedicatedBytes = chosen.firstDedBytes
	out.FirstSampleSharedBytes = chosen.shared[0]
	out.PeakDedicatedBytes = chosen.peakDedBytes
	out.PeakSharedBytes = chosen.peakShrBytes
	out.DedicatedDeltaBytes = out.PeakDedicatedBytes - out.BaselineDedicatedBytes
	out.SharedDeltaBytes = out.PeakSharedBytes - out.BaselineSharedBytes
	return out, nil
}

func loadFixture() (image.Image, string, string, error) {
	img, err := pngDecode(fixturePNG)
	if err != nil {
		return nil, "", "", fmt.Errorf("decode fixture png: %w", err)
	}
	b := img.Bounds()
	if b.Dx() != profilereport.FixtureWidth || b.Dy() != profilereport.FixtureHeight {
		return nil, "", "", fmt.Errorf("fixture size=%dx%d want %dx%d", b.Dx(), b.Dy(), profilereport.FixtureWidth, profilereport.FixtureHeight)
	}
	raw := make([]byte, 0, profilereport.FixtureWidth*profilereport.FixtureHeight*3)
	for y := b.Min.Y; y < b.Max.Y; y++ {
		for x := b.Min.X; x < b.Max.X; x++ {
			r, g, bl, _ := img.At(x, y).RGBA()
			raw = append(raw, byte(r>>8), byte(g>>8), byte(bl>>8))
		}
	}
	rgba := image.NewRGBA(image.Rect(0, 0, profilereport.FixtureWidth, profilereport.FixtureHeight))
	for i := 0; i < profilereport.FixtureWidth*profilereport.FixtureHeight; i++ {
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
	fmt.Fprintf(os.Stderr, "qwen3vl4bprofile: "+format+"\n", args...)
	os.Exit(1)
}
