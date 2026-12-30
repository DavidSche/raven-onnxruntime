package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const testArtifactSHA = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"

func testTiming(prep, prefill, sample, post float64, prompt, image int) timingSample {
	ttft := prep + prefill + sample
	wall := ttft + post
	sec := prefill / 1000
	return timingSample{
		WallMS:            wall,
		PromptPrepMS:      prep,
		PrefillMS:         prefill,
		FirstSampleMS:     sample,
		TTFTMS:            ttft,
		PostFirstTokenMS:  post,
		PromptTokens:      prompt,
		TextPromptTokens:  prompt - image,
		ImageTokens:       image,
		GeneratedTokens:   1,
		FinishReason:      "max_new_tokens",
		ImageTokensPerSec: float64(image) / sec,
		TextTokensPerSec:  float64(prompt-image) / sec,
		TotalTokensPerSec: float64(prompt) / sec,
	}
}

func baseReport() *benchReport {
	info := executionInfo{
		Policy:               "require_gpu",
		Provider:             "cuda",
		ORTReportedVersion:   "1.32.0",
		CUDAInitialized:      true,
		StrictEP:             true,
		VisionProvider:       "cuda",
		EmbedProvider:        "cpu",
		DecoderProvider:      "cuda",
		ModelArtifactID:      "wevisone-vl-2b-onnx@v1#manifest-sha256:" + testArtifactSHA,
		GraphContractVersion: "3",
		Variant:              "fp16",
		ActivationDType:      "float16",
	}
	sections := map[string]bool{}
	for _, s := range requiredSections {
		sections[s] = true
	}
	env := environmentReport{
		GoOS:              "windows",
		GoArch:            "amd64",
		GoVersion:         "go1.26.2",
		CGOEnabled:        "0",
		NumCPU:            8,
		ConfiguredThread:  1,
		Policy:            "require_gpu",
		ModelDir:          "models/vlm/wevisone-vl-2b-onnx",
		ORTLib:            "E:/lib/onnxruntime-win-x64-gpu_cuda13-1.32.0/lib/onnxruntime.dll",
		SkipHash:          true,
		Variant:           "fp16",
		DisableMemPattern: true,
		RecordEPGraph:     true,
		Sections:          sections,
		ExecutionInfo:     info,
		ExecutionInfoOld:  info,
		AfterLoad:         snapshot{WorkingSetMB: 100, PrivateMB: 200, Handles: 10, GPUUsedMiB: 300},
		StabilityCycles:   100,
		KVTargets:         []int{512, 1024, 2048, 4096},
	}
	load := loadRec{TotalMS: 100, ManifestValidateMS: 1, ORTBorrowMS: 2, CompatCheckMS: 3, SessionCreateMS: 80, TokenizerLoadMS: 5}

	ids := requiredTTFTIDs
	ttft := make([]ttftCase, 0, len(ids))
	for i, id := range ids {
		runs := make([]timingSample, 0, 5)
		for j := 0; j < 5; j++ {
			runs = append(runs, testTiming(1+float64(i), 10+float64(j), 0.5, 2, 20+i, 4))
		}
		c := ttftCase{
			ID: id, ImageFile: "img.png", Width: 64, Height: 64,
			Warmup:   testTiming(1, 10, 0.5, 2, 20, 4),
			WarmRuns: runs, WarmMedian: runs[2],
		}
		if i == 0 {
			cold := testTiming(2, 20, 1, 3, 20, 4)
			c.ColdFirst = &cold
		}
		ttft = append(ttft, c)
	}

	decode := decodeResult{
		Case: "square_1to1_1obj", MaxNewTokens: 4, GeneratedTokens: 4, FinishReason: "max_new_tokens",
		PromptTokens: 10, ImageTokens: 4, PrefillMS: 10, DecodeMS: 60, DecodeTokensPerSec: 50,
		DecodeSteps:   3,
		StepLatencyMS: map[string]float64{"min": 10, "p50": 20, "p90": 28, "p95": 29, "max": 30},
		Steps: []decodeStep{
			{Step: 0, HistoryLen: 10, LatencyMS: 10},
			{Step: 1, HistoryLen: 11, LatencyMS: 20},
			{Step: 2, HistoryLen: 12, LatencyMS: 30},
		},
	}

	samples := []stabilitySample{}
	for c := 0; c <= 100; c += 10 {
		samples = append(samples, stabilitySample{
			Cycle: c, WorkingSetMB: 100 + 0.5*float64(c), PrivateMB: 200 + float64(c),
			Handles: uint32(10 + c/10), GPUUsedMiB: int64(300 + c), ElapsedMS: float64(c) * 2,
		})
	}
	stab := stabilityResult{
		Case: "square_1to1_1obj", Cycles: 100, MaxNewTokens: 2, WarmupRuns: 2,
		Start: samples[0], End: samples[len(samples)-1],
		SlopePerCycle:          map[string]float64{"working_set_mb": 0.5, "private_mb": 1, "handles": 0.1, "gpu_used_mib": 1},
		SlopeFirstHalfPerCycle: map[string]float64{"working_set_mb": 0.5, "private_mb": 1, "handles": 0.1, "gpu_used_mib": 1},
		SlopeLastHalfPerCycle:  map[string]float64{"working_set_mb": 0.5, "private_mb": 1, "handles": 0.1, "gpu_used_mib": 1},
		Samples:                samples, TokensConsistent: true,
	}

	kv := []kvResult{}
	for _, target := range requiredKVTargets {
		kv = append(kv, kvResult{
			TargetTokens: target, ReloadMS: 100, PromptTokens: target, PrefillMS: 10, DecodeStepMS: 5,
			DecodeStepCount:  2,
			Before:           snapshot{WorkingSetMB: 100, PrivateMB: 200, Handles: 10, GPUUsedMiB: 300},
			After:            snapshot{WorkingSetMB: 110, PrivateMB: 220, Handles: 12, GPUUsedMiB: 320},
			PeakWorkingSetMB: 130, PeakPrivateMB: 250, PeakHandles: 15,
			GPUUsedBeforeMiB: 300, GPUPeakMiB: 500, BaseGPUUsedMiB: 100,
		})
	}

	mkSession := func(name string) sessionProfile {
		return sessionProfile{
			Prefix: "p/" + name, Files: []string{"a.json"}, SizeBytes: 10, EventCount: 2, NodeEventCount: 1,
			NodeDurationUS: 5, ProviderNodeCounts: map[string]int{"CUDAExecutionProvider": 1},
			ProviderNodeDurUS: map[string]float64{"CUDAExecutionProvider": 5},
			OpCounts:          map[string]int{"MatMul": 1}, OpDurUS: map[string]float64{"MatMul": 5},
			TopOpsByDuration: []topOp{{Op: "MatMul", Count: 1, DurUS: 5}},
		}
	}
	embedSession := mkSession("embed")
	embedSession.ProviderNodeCounts = map[string]int{"CPUExecutionProvider": 1}
	embedSession.ProviderNodeDurUS = map[string]float64{"CPUExecutionProvider": 5}
	mkEP := func(session, mode, ep string) epSessionStats {
		return epSessionStats{
			Session: session, ProviderMode: mode, TotalNodes: 1,
			Providers: []epProviderStats{{EPName: ep, SubgraphCount: 1, NodeCount: 1, OpCounts: map[string]int{"MatMul": 1}}},
		}
	}
	prof := &profilingResult{
		Case: "square_1to1_1obj", PromptTokens: 10, ImageTokens: 4, Generated: 4,
		ProfileRunMS: 20, ProfileDir: "temp-profile",
		Sessions: map[string]sessionProfile{"vision": mkSession("vision"), "embed": embedSession, "decoder": mkSession("decoder")},
		EPSessionInfo: map[string]epSessionStats{
			"vision":  mkEP("vision", "cuda", "CUDAExecutionProvider"),
			"embed":   mkEP("embed", "cpu", "CPUExecutionProvider"),
			"decoder": mkEP("decoder", "cuda", "CUDAExecutionProvider"),
		},
	}

	limits := &limitsResult{
		ModelMaxPixels: 2073600,
		Cases: []limitCase{
			{Width: 384, Height: 384, RequestedPixels: 384 * 384, PromptTokens: 10, ImageTokens: 4, PrefillMS: 10, DecodeMS: 5, StartGPUUsedMiB: 300, PeakGPUUsedMiB: 500, PeakWorkingSetMB: 120, PeakPrivateMB: 220},
			{Width: 1216, Height: 1216, RequestedPixels: 1216 * 1216, PromptTokens: 10, ImageTokens: 4, PrefillMS: 10, DecodeMS: 5, StartGPUUsedMiB: 300, PeakGPUUsedMiB: 600, PeakWorkingSetMB: 140, PeakPrivateMB: 240},
			{Width: 1280, Height: 1280, RequestedPixels: 1280 * 1280, StartGPUUsedMiB: 300, PeakGPUUsedMiB: 400, PeakWorkingSetMB: 110, PeakPrivateMB: 210, Error: "pixel limit exceeded"},
		},
	}

	peak := &inferencePeak{
		Start:            snapshot{WorkingSetMB: 100, PrivateMB: 200, Handles: 10, GPUUsedMiB: 300},
		PeakWorkingSetMB: 150, PeakPrivateMB: 250, PeakHandles: 20, PeakGPUUsedMiB: 600, IntraOpThreads: 1,
		ProcessCPUPercentAvg: 10, ProcessCPUPercentPeak: 50, SystemCPUPercentAvg: 5, SystemCPUPercentPeak: 30,
		GPUUtilPercentAvg: 20, GPUUtilPercentPeak: 80, GPUMemoryUtilPercentAvg: 10, GPUMemoryUtilPercentPeak: 50, GPUSamples: 4,
	}

	return &benchReport{
		Schema: expectedSchema, Tool: expectedTool, Timestamp: "2026-12-29T09:00:00Z",
		Environment:   env,
		Load:          map[string]loadRec{"cold": load, "hot": load},
		TTFT:          ttft,
		Decode:        decode,
		KV:            kv,
		Stability:     stab,
		InferencePeak: peak,
		Profiling:     prof,
		Limits:        limits,
	}
}

func mustJSON(t *testing.T, v any) []byte {
	t.Helper()
	data, err := json.Marshal(v)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	return data
}

func writeTemp(t *testing.T, name string, data []byte) string {
	t.Helper()
	p := filepath.Join(t.TempDir(), name)
	if err := os.WriteFile(p, data, 0o600); err != nil {
		t.Fatalf("write %s: %v", p, err)
	}
	return p
}

func manifestJSON(binding map[string]any) []byte {
	if binding == nil {
		binding = map[string]any{
			"format_version": "1.0",
			"params":         map[string]any{"max_pixels": 2073600},
			"vlm": map[string]any{
				"graph_contract_version": 3,
				"runtime_compat":         map[string]any{"min_ort_version": "1.32.0", "ort_api_version": 32},
				"quantization": map[string]any{
					"variants": map[string]any{
						"fp16": map[string]any{"activation_dtype": "float16", "verified": true},
					},
				},
			},
		}
	}
	raw, _ := json.MarshalIndent(binding, "", "  ")
	return raw
}

type mutation struct {
	name string
	want string
	mut  func(r *benchReport)
}

func mutations() []mutation {
	return []mutation{
		{"schema", "schema=", func(r *benchReport) { r.Schema = "v1" }},
		{"tool", "tool=", func(r *benchReport) { r.Tool = "x" }},
		{"timestamp", "timestamp=", func(r *benchReport) { r.Timestamp = "not-time" }},
		{"env_goos", "environment.goos/goarch", func(r *benchReport) { r.Environment.GoOS = "" }},
		{"env_go_version", "environment.go_version", func(r *benchReport) { r.Environment.GoVersion = "1.2" }},
		{"env_cgo", "cgo_enabled", func(r *benchReport) { r.Environment.CGOEnabled = "1" }},
		{"env_num_cpu", "num_cpu", func(r *benchReport) { r.Environment.NumCPU = 0 }},
		{"env_threads", "configured_threads", func(r *benchReport) { r.Environment.ConfiguredThread = 0 }},
		{"env_policy", "environment.policy", func(r *benchReport) { r.Environment.Policy = "auto" }},
		{"env_variant", "environment.variant", func(r *benchReport) { r.Environment.Variant = "fp32" }},
		{"env_allow_unverified", "allow_unverified", func(r *benchReport) { r.Environment.AllowUnverified = true }},
		{"env_disable_mem_pattern", "disable_mem_pattern", func(r *benchReport) { r.Environment.DisableMemPattern = false }},
		{"env_embed_on_gpu", "embed_on_gpu", func(r *benchReport) { r.Environment.EmbedOnGPU = true }},
		{"env_record_ep_graph", "record_ep_graph", func(r *benchReport) { r.Environment.RecordEPGraph = false }},
		{"env_model_dir", "model_dir/ort_lib", func(r *benchReport) { r.Environment.ModelDir = "" }},
		{"env_ort_lib", "does not end with lib/onnxruntime.dll", func(r *benchReport) { r.Environment.ORTLib = "E:/lib/ort.dll" }},
		{"env_section_false", "environment.sections.load", func(r *benchReport) { r.Environment.Sections["load"] = false }},
		{"env_section_missing", "environment.sections.profiling", func(r *benchReport) { delete(r.Environment.Sections, "profiling") }},
		{"env_after_load_snapshot", "after_load_snapshot.handles", func(r *benchReport) { r.Environment.AfterLoad.Handles = 0 }},
		{"env_info_policy", "execution_info.Policy", func(r *benchReport) { r.Environment.ExecutionInfo.Policy = "auto" }},
		{"env_info_provider", "execution_info.Provider", func(r *benchReport) { r.Environment.ExecutionInfo.Provider = "cpu" }},
		{"env_info_cuda", "CUDAInitialized", func(r *benchReport) { r.Environment.ExecutionInfo.CUDAInitialized = false }},
		{"env_info_strict", "StrictEP", func(r *benchReport) { r.Environment.ExecutionInfo.StrictEP = false }},
		{"env_info_providers", "providers invalid", func(r *benchReport) { r.Environment.ExecutionInfo.VisionProvider = "cpu" }},
		{"env_info_fallback", "FallbackReason", func(r *benchReport) { r.Environment.ExecutionInfo.FallbackReason = "no cuda" }},
		{"env_info_artifact", "ModelArtifactID", func(r *benchReport) { r.Environment.ExecutionInfo.ModelArtifactID = "model" }},
		{"env_info_contract", "GraphContractVersion", func(r *benchReport) { r.Environment.ExecutionInfo.GraphContractVersion = "1" }},
		{"env_info_variant", "execution_info.Variant", func(r *benchReport) { r.Environment.ExecutionInfo.Variant = "fp32" }},
		{"env_info_activation", "ActivationDType", func(r *benchReport) { r.Environment.ExecutionInfo.ActivationDType = "float32" }},
		{"env_info_ort_version", "ORTReportedVersion", func(r *benchReport) { r.Environment.ExecutionInfo.ORTReportedVersion = "bad" }},
		{"env_info_cold_mismatch", "execution_info_cold does not match", func(r *benchReport) { r.Environment.ExecutionInfoOld.ORTReportedVersion = "1.32.1" }},
		{"env_info_cold_sha_mismatch", "manifest sha", func(r *benchReport) {
			r.Environment.ExecutionInfoOld.ModelArtifactID = "x#manifest-sha256:" + strings.Repeat("f", 64)
		}},
		{"load_cold_missing", "model_load.cold is missing", func(r *benchReport) { delete(r.Load, "cold") }},
		{"load_hot_missing", "model_load.hot is missing", func(r *benchReport) { delete(r.Load, "hot") }},
		{"load_hot_total_zero", "model_load.hot.total_ms", func(r *benchReport) {
			h := r.Load["hot"]
			h.TotalMS = 0
			r.Load["hot"] = h
		}},
		{"load_cold_part_exceeds", "exceeds total_ms", func(r *benchReport) {
			c := r.Load["cold"]
			c.SessionCreateMS = 1000
			r.Load["cold"] = c
		}},
		{"ttft_missing_required", "missing required case", func(r *benchReport) { r.TTFT[0].ID = "other" }},
		{"ttft_duplicate_id", "duplicated", func(r *benchReport) { r.TTFT[1].ID = r.TTFT[0].ID }},
		{"ttft_wrong_count", "ttft has", func(r *benchReport) {
			extra := r.TTFT[4]
			extra.ID = "extra_case"
			r.TTFT = append(r.TTFT, extra)
		}},
		{"ttft_cold_first_nil", "cold_first is required", func(r *benchReport) { r.TTFT[0].ColdFirst = nil }},
		{"ttft_warm_runs_short", "warm_runs has", func(r *benchReport) { r.TTFT[0].WarmRuns = r.TTFT[0].WarmRuns[:2] }},
		{"ttft_bad_ttft_sum", "does not match recomputed", func(r *benchReport) { r.TTFT[0].Warmup.TTFTMS += 1 }},
		{"ttft_rate_mismatch", "image_tokens_per_sec", func(r *benchReport) { r.TTFT[0].Warmup.ImageTokensPerSec += 1 }},
		{"ttft_token_sum", "prompt_tokens", func(r *benchReport) { r.TTFT[0].Warmup.PromptTokens += 1 }},
		{"ttft_post_mismatch", "post_first_token_ms", func(r *benchReport) { r.TTFT[1].Warmup.PostFirstTokenMS += 1 }},
		{"ttft_wall_lt_ttft", "smaller than ttft_ms", func(r *benchReport) {
			s := &r.TTFT[0].Warmup
			s.WallMS = s.TTFTMS - 1
			s.PostFirstTokenMS = 0
		}},
		{"ttft_generated_zero", "generated_tokens", func(r *benchReport) { r.TTFT[0].Warmup.GeneratedTokens = 0 }},
		{"ttft_median_mismatch", "warm_median", func(r *benchReport) { r.TTFT[0].WarmMedian.TTFTMS += 1 }},
		{"ttft_median_tokens", "warm_median integer/string", func(r *benchReport) { r.TTFT[0].WarmMedian.PromptTokens = 99 }},
		{"ttft_warmup_bad", "ttft[0].warmup", func(r *benchReport) { r.TTFT[0].Warmup.FinishReason = "" }},
		{"decode_max_gen", "generated_tokens", func(r *benchReport) { r.Decode.GeneratedTokens = 3 }},
		{"decode_finish", "finish_reason", func(r *benchReport) { r.Decode.FinishReason = "" }},
		{"decode_prompt_image", "prompt/image tokens", func(r *benchReport) { r.Decode.ImageTokens = 99 }},
		{"decode_steps_len", "decode steps", func(r *benchReport) { r.Decode.Steps = r.Decode.Steps[:1] }},
		{"decode_rate", "decode_tokens_per_sec", func(r *benchReport) { r.Decode.DecodeTokensPerSec += 1 }},
		{"decode_step_index", "step=", func(r *benchReport) { r.Decode.Steps[1].Step = 0 }},
		{"decode_history", "history_len", func(r *benchReport) { r.Decode.Steps[1].HistoryLen = 99 }},
		{"decode_percentile", "p90", func(r *benchReport) { r.Decode.StepLatencyMS["p90"] = 27 }},
		{"decode_percentile_missing", "p95 is missing", func(r *benchReport) { delete(r.Decode.StepLatencyMS, "p95") }},
		{"decode_percentile_order", "min=25", func(r *benchReport) {
			r.Decode.StepLatencyMS["min"] = 25
			r.Decode.StepLatencyMS["p50"] = 20
		}},
		{"stability_cycles_short", "must be >=", func(r *benchReport) { r.Stability.Cycles = 50 }},
		{"stability_env_cycles", "environment.stability_cycles", func(r *benchReport) { r.Environment.StabilityCycles = 200 }},
		{"stability_tokens", "tokens_consistent", func(r *benchReport) { r.Stability.TokensConsistent = false }},
		{"stability_samples_count", "samples has", func(r *benchReport) { r.Stability.Samples = r.Stability.Samples[:5] }},
		{"stability_sample_cycle", "samples[1].cycle", func(r *benchReport) { r.Stability.Samples[1].Cycle = 11 }},
		{"stability_start", "start does not match", func(r *benchReport) { r.Stability.Start.WorkingSetMB += 1 }},
		{"stability_end", "end does not match", func(r *benchReport) { r.Stability.End.WorkingSetMB += 1 }},
		{"stability_slope", "slope_per_cycle", func(r *benchReport) { r.Stability.SlopePerCycle["handles"] += 0.5 }},
		{"stability_slope_missing", "is missing", func(r *benchReport) { delete(r.Stability.SlopePerCycle, "gpu_used_mib") }},
		{"stability_first_half", "slope_first_half_per_cycle", func(r *benchReport) { r.Stability.SlopeFirstHalfPerCycle["private_mb"] += 1 }},
		{"stability_last_half", "slope_last_half_per_cycle", func(r *benchReport) { r.Stability.SlopeLastHalfPerCycle["working_set_mb"] += 1 }},
		{"stability_sample_handles", "handles must be", func(r *benchReport) { r.Stability.Samples[2].Handles = 0 }},
		{"stability_sample_gpu", "gpu_used_mib", func(r *benchReport) { r.Stability.Samples[2].GPUUsedMiB = 0 }},
		{"stability_sample_elapsed", "cycle_elapsed_ms", func(r *benchReport) { r.Stability.Samples[0].ElapsedMS = 1 }},
		{"stability_env_targets_missing", "missing required target 1024", func(r *benchReport) { r.Environment.KVTargets = []int{512, 2048, 4096} }},
		{"kv_len", "kv_scaling has", func(r *benchReport) { r.KV = r.KV[:3] }},
		{"kv_target_order", "target_tokens", func(r *benchReport) { r.KV[1].TargetTokens = 2048 }},
		{"kv_error", "reported error", func(r *benchReport) { r.KV[0].Error = "boom" }},
		{"kv_prompt_tokens", "prompt_tokens", func(r *benchReport) { r.KV[0].PromptTokens = 511 }},
		{"kv_prefill_zero", "prefill_ms", func(r *benchReport) { r.KV[0].PrefillMS = 0 }},
		{"kv_step_ms_zero", "decode_step_ms", func(r *benchReport) { r.KV[0].DecodeStepMS = 0 }},
		{"kv_step_count", "decode_step_count", func(r *benchReport) { r.KV[0].DecodeStepCount = 0 }},
		{"kv_peak_ws", "peak_working_set_mb", func(r *benchReport) { r.KV[0].PeakWorkingSetMB = 0 }},
		{"kv_peak_handles", "peak_handles", func(r *benchReport) { r.KV[0].PeakHandles = 0 }},
		{"kv_gpu_peak", "GPU counters", func(r *benchReport) { r.KV[0].GPUPeakMiB = 0 }},
		{"kv_before_snapshot", "kv_scaling[0].before.handles", func(r *benchReport) { r.KV[0].Before.Handles = 0 }},
		{"kv_after_snapshot", "kv_scaling[0].after.private_mb", func(r *benchReport) { r.KV[0].After.PrivateMB = 0 }},
		{"prof_nil", "profiling is required", func(r *benchReport) { r.Profiling = nil }},
		{"prof_case", "profiling case", func(r *benchReport) { r.Profiling.Case = "" }},
		{"prof_run_ms", "profile_run_ms", func(r *benchReport) { r.Profiling.ProfileRunMS = 0 }},
		{"prof_dir", "profile_dir", func(r *benchReport) { r.Profiling.ProfileDir = "" }},
		{"prof_missing_session", "sessions.decoder is missing", func(r *benchReport) { delete(r.Profiling.Sessions, "decoder") }},
		{"prof_session_error", "sessions.vision reported error", func(r *benchReport) {
			s := r.Profiling.Sessions["vision"]
			s.Error = "bad"
			r.Profiling.Sessions["vision"] = s
		}},
		{"prof_session_files", "files/prefix/size_bytes", func(r *benchReport) {
			s := r.Profiling.Sessions["vision"]
			s.Files = nil
			r.Profiling.Sessions["vision"] = s
		}},
		{"prof_session_events", "event_count", func(r *benchReport) {
			s := r.Profiling.Sessions["vision"]
			s.EventCount = 0
			r.Profiling.Sessions["vision"] = s
		}},
		{"prof_session_dur", "node_duration_us", func(r *benchReport) {
			s := r.Profiling.Sessions["vision"]
			s.NodeDurationUS = 0
			r.Profiling.Sessions["vision"] = s
		}},
		{"prof_session_counts", "provider/op counts", func(r *benchReport) {
			s := r.Profiling.Sessions["vision"]
			s.TopOpsByDuration = nil
			r.Profiling.Sessions["vision"] = s
		}},
		{"prof_missing_ep", "ep_assignment_info.decoder is missing", func(r *benchReport) { delete(r.Profiling.EPSessionInfo, "decoder") }},
		{"prof_ep_error", "ep_assignment_info.vision reported error", func(r *benchReport) {
			s := r.Profiling.EPSessionInfo["vision"]
			s.Error = "bad"
			r.Profiling.EPSessionInfo["vision"] = s
		}},
		{"prof_ep_mode", "provider_mode", func(r *benchReport) {
			s := r.Profiling.EPSessionInfo["embed"]
			s.ProviderMode = "cuda"
			r.Profiling.EPSessionInfo["embed"] = s
		}},
		{"prof_ep_missing_provider_ep", "missing CUDAExecutionProvider", func(r *benchReport) {
			s := r.Profiling.EPSessionInfo["vision"]
			s.Providers[0].EPName = "CPUExecutionProvider"
			r.Profiling.EPSessionInfo["vision"] = s
		}},
		{"prof_ep_total_nodes", "total_nodes", func(r *benchReport) {
			s := r.Profiling.EPSessionInfo["vision"]
			s.TotalNodes = 5
			r.Profiling.EPSessionInfo["vision"] = s
		}},
		{"prof_ep_provider_invalid", "provider entry invalid", func(r *benchReport) {
			s := r.Profiling.EPSessionInfo["vision"]
			s.Providers[0].NodeCount = 0
			r.Profiling.EPSessionInfo["vision"] = s
		}},
		{"limits_nil", "limits is required", func(r *benchReport) { r.Limits = nil }},
		{"limits_max_pixels", "model_max_pixels", func(r *benchReport) { r.Limits.ModelMaxPixels = 0 }},
		{"limits_cases_empty", "limits.cases is empty", func(r *benchReport) { r.Limits.Cases = nil }},
		{"limits_requested_pixels", "requested_pixels", func(r *benchReport) { r.Limits.Cases[0].RequestedPixels = 1 }},
		{"limits_peak_gpu", "peak_gpu_used_mib", func(r *benchReport) { r.Limits.Cases[0].PeakGPUUsedMiB = 0 }},
		{"limits_peak_ws", "peak memory", func(r *benchReport) { r.Limits.Cases[0].PeakWorkingSetMB = 0 }},
		{"limits_missing_1216", "missing successful 1216x1216", func(r *benchReport) { r.Limits.Cases = []limitCase{r.Limits.Cases[0], r.Limits.Cases[2]} }},
		{"limits_missing_1280", "missing fail-closed 1280x1280", func(r *benchReport) { r.Limits.Cases = r.Limits.Cases[:2] }},
		{"limits_above_envelope_ok", "above the 1216 safety envelope", func(r *benchReport) {
			c := &r.Limits.Cases[2]
			c.Error = ""
			c.PromptTokens = 10
			c.ImageTokens = 4
			c.PrefillMS = 10
			c.DecodeMS = 5
		}},
		{"limits_ok_tokens", "prompt/image tokens", func(r *benchReport) { r.Limits.Cases[0].PromptTokens = 0 }},
		{"limits_ok_prefill", "prefill_ms", func(r *benchReport) { r.Limits.Cases[0].PrefillMS = 0 }},
		{"peak_nil", "inference_peak is required", func(r *benchReport) { r.InferencePeak = nil }},
		{"peak_start_invalid", "inference_peak.start.handles", func(r *benchReport) { r.InferencePeak.Start.Handles = 0 }},
		{"peak_ws_below_start", "peak_working_set_mb", func(r *benchReport) { r.InferencePeak.PeakWorkingSetMB = 99 }},
		{"peak_priv_below_start", "peak_private_mb", func(r *benchReport) { r.InferencePeak.PeakPrivateMB = 199 }},
		{"peak_handles_below_start", "peak_handles", func(r *benchReport) { r.InferencePeak.PeakHandles = 9 }},
		{"peak_gpu_zero", "peak_gpu_used_mib", func(r *benchReport) { r.InferencePeak.PeakGPUUsedMiB = 0 }},
		{"peak_threads", "intra_op_threads", func(r *benchReport) { r.InferencePeak.IntraOpThreads = 2 }},
		{"peak_avg_gt_peak", "process_cpu_percent_avg", func(r *benchReport) { r.InferencePeak.ProcessCPUPercentAvg = 60 }},
		{"peak_cpu_max", "exceeds max", func(r *benchReport) { r.InferencePeak.SystemCPUPercentPeak = 101 }},
		{"peak_gpu_zero_samples", "gpu_samples", func(r *benchReport) { r.InferencePeak.GPUSamples = 0 }},
	}
}

func TestValidateValidReport(t *testing.T) {
	rep := baseReport()
	if err := validateReport(rep, nil); err != nil {
		t.Fatalf("valid base report rejected: %v", err)
	}
}

func TestRejectInvalidReports(t *testing.T) {
	for _, tc := range mutations() {
		t.Run(tc.name, func(t *testing.T) {
			rep := baseReport()
			tc.mut(rep)
			err := validateReport(rep, nil)
			if err == nil {
				t.Fatalf("mutation %s accepted, want error containing %q", tc.name, tc.want)
			}
			if !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("mutation %s error = %q, want substring %q", tc.name, err.Error(), tc.want)
			}
		})
	}
}

func TestValidateFileMissingFields(t *testing.T) {
	base := mustJSON(t, baseReport())
	var top map[string]any
	if err := json.Unmarshal(base, &top); err != nil {
		t.Fatal(err)
	}
	for _, key := range requiredTopLevelFields {
		t.Run("top_"+key, func(t *testing.T) {
			m := cloneMap(t, top)
			delete(m, key)
			err := validateBytesForTest(t, mustJSON(t, m))
			if err == nil || !strings.Contains(err.Error(), key+" is missing") {
				t.Fatalf("missing %s error = %v", key, err)
			}
		})
	}
	env, _ := top["environment"].(map[string]any)
	for _, key := range requiredEnvFields {
		t.Run("env_"+key, func(t *testing.T) {
			m := cloneMap(t, top)
			e := cloneMap(t, env)
			delete(e, key)
			m["environment"] = e
			err := validateBytesForTest(t, mustJSON(t, m))
			if err == nil || !strings.Contains(err.Error(), "environment."+key+" is missing") {
				t.Fatalf("missing environment.%s error = %v", key, err)
			}
		})
	}
	t.Run("null_profiling", func(t *testing.T) {
		m := cloneMap(t, top)
		m["profiling"] = nil
		err := validateBytesForTest(t, mustJSON(t, m))
		if err == nil || !strings.Contains(err.Error(), "profiling must not be null") {
			t.Fatalf("null profiling error = %v", err)
		}
	})
	t.Run("malformed_json", func(t *testing.T) {
		p := writeTemp(t, "bad.json", []byte("{"))
		_, _, err := validateFile(p, nil)
		if err == nil || !strings.Contains(err.Error(), "parse report JSON") {
			t.Fatalf("malformed json error = %v", err)
		}
	})
}

func cloneMap(t *testing.T, in map[string]any) map[string]any {
	t.Helper()
	data := mustJSON(t, in)
	var out map[string]any
	if err := json.Unmarshal(data, &out); err != nil {
		t.Fatal(err)
	}
	return out
}

func validateBytesForTest(t *testing.T, data []byte) error {
	t.Helper()
	p := writeTemp(t, "report.json", data)
	_, _, err := validateFile(p, nil)
	return err
}

func TestManifestBinding(t *testing.T) {
	manifestRaw := manifestJSON(nil)
	sum := sha256.Sum256(manifestRaw)
	sha := hex.EncodeToString(sum[:])
	manifestPath := writeTemp(t, "manifest.json", manifestRaw)

	rep := baseReport()
	rep.Environment.ExecutionInfo.ModelArtifactID = "wevisone-vl-2b-onnx@v1#manifest-sha256:" + sha
	rep.Environment.ExecutionInfoOld.ModelArtifactID = rep.Environment.ExecutionInfo.ModelArtifactID
	repPath := writeTemp(t, "report.json", mustJSON(t, rep))

	binding, err := loadManifestBinding(manifestPath)
	if err != nil {
		t.Fatalf("loadManifestBinding: %v", err)
	}
	if binding.SHA256 != sha || binding.GraphContractVersion != 3 || binding.MaxPixels != 2073600 {
		t.Fatalf("unexpected binding: %+v", binding)
	}

	var stdout, stderr bytes.Buffer
	code := run([]string{"-manifest", manifestPath, repPath}, &stdout, &stderr)
	if code != 0 {
		t.Fatalf("cli exit=%d stdout=%q stderr=%q", code, stdout.String(), stderr.String())
	}
	if !strings.Contains(stdout.String(), "OK   "+repPath) || !strings.Contains(stdout.String(), "manifest_sha256="+sha) ||
		!strings.Contains(stdout.String(), "validated 1 report(s): passed=1 failed=0") {
		t.Fatalf("unexpected stdout=%q", stdout.String())
	}

	// Report whose artifact sha does not match the supplied manifest.
	wrongRep := baseReport()
	wrongPath := writeTemp(t, "wrong-sha.json", mustJSON(t, wrongRep))
	stdout.Reset()
	stderr.Reset()
	code = run([]string{"-manifest", manifestPath, wrongPath}, &stdout, &stderr)
	if code != 1 || !strings.Contains(stderr.String(), "does not match manifest file") {
		t.Fatalf("sha mismatch exit=%d stderr=%q", code, stderr.String())
	}

	// Binding-level mismatches exercised directly.
	cases := map[string]struct {
		mod  func(*manifestBinding)
		want string
	}{
		"sha":        {func(b *manifestBinding) { b.SHA256 = strings.Repeat("0", 64) }, "manifest sha256"},
		"contract":   {func(b *manifestBinding) { b.GraphContractVersion = 2 }, "graph_contract_version"},
		"max_pixels": {func(b *manifestBinding) { b.MaxPixels = 100 }, "params.max_pixels"},
		"activation": {func(b *manifestBinding) { b.ActivationDType = "float32" }, "activation_dtype"},
		"ort_min":    {func(b *manifestBinding) { b.MinORTVersion = [3]int{1, 33, 0} }, "older than manifest min_ort_version"},
	}
	for name, tc := range cases {
		t.Run("binding_"+name, func(t *testing.T) {
			b := *binding
			tc.mod(&b)
			b.Path = "manifest.json"
			err := validateReport(rep, &b)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("binding %s error = %v, want %q", name, err, tc.want)
			}
		})
	}

	mutatedManifests := map[string]struct {
		mod  func(map[string]any)
		want string
	}{
		"format":     {func(m map[string]any) { m["format_version"] = "2.0" }, "format_version"},
		"graph":      {func(m map[string]any) { m["vlm"].(map[string]any)["graph_contract_version"] = 0 }, "graph_contract_version"},
		"max_pixels": {func(m map[string]any) { m["params"].(map[string]any)["max_pixels"] = 0 }, "params.max_pixels"},
		"min_ort": {func(m map[string]any) {
			m["vlm"].(map[string]any)["runtime_compat"].(map[string]any)["min_ort_version"] = "1.32"
		}, "min_ort_version"},
		"api": {func(m map[string]any) {
			m["vlm"].(map[string]any)["runtime_compat"].(map[string]any)["ort_api_version"] = 0
		}, "ort_api_version"},
		"missing_fp16": {func(m map[string]any) {
			m["vlm"].(map[string]any)["quantization"] = map[string]any{"variants": map[string]any{}}
		}, "missing quantization variant"},
		"fp16_unverified": {func(m map[string]any) {
			m["vlm"].(map[string]any)["quantization"].(map[string]any)["variants"].(map[string]any)["fp16"].(map[string]any)["verified"] = false
		}, "is not verified"},
		"fp16_activation": {func(m map[string]any) {
			m["vlm"].(map[string]any)["quantization"].(map[string]any)["variants"].(map[string]any)["fp16"].(map[string]any)["activation_dtype"] = "float32"
		}, "activation_dtype"},
	}
	for name, tc := range mutatedManifests {
		t.Run("manifest_"+name, func(t *testing.T) {
			var m map[string]any
			if err := json.Unmarshal(manifestRaw, &m); err != nil {
				t.Fatal(err)
			}
			tc.mod(m)
			p := writeTemp(t, "manifest.json", mustJSON(t, m))
			if _, err := loadManifestBinding(p); err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("manifest %s error = %v, want %q", name, err, tc.want)
			}
		})
	}
}

func TestRunUsageAndMultiReport(t *testing.T) {
	var stdout, stderr bytes.Buffer
	if code := run(nil, &stdout, &stderr); code != 2 || !strings.Contains(stderr.String(), "usage: benchcheck") {
		t.Fatalf("no args exit=%d stderr=%q", code, stderr.String())
	}
	stdout.Reset()
	stderr.Reset()
	if code := run([]string{"-bogus"}, &stdout, &stderr); code != 2 {
		t.Fatalf("unknown flag exit=%d", code)
	}
	stdout.Reset()
	stderr.Reset()
	if code := run([]string{"-manifest", filepath.Join(t.TempDir(), "missing.json"), "x.json"}, &stdout, &stderr); code != 2 ||
		!strings.Contains(stderr.String(), "read manifest") {
		t.Fatalf("missing manifest exit=%d stderr=%q", code, stderr.String())
	}

	good := writeTemp(t, "good.json", mustJSON(t, baseReport()))
	badRep := baseReport()
	badRep.Schema = "bad"
	bad := writeTemp(t, "bad.json", mustJSON(t, badRep))

	stdout.Reset()
	stderr.Reset()
	code := run([]string{good, bad}, &stdout, &stderr)
	if code != 1 {
		t.Fatalf("mixed exit=%d", code)
	}
	if !strings.Contains(stdout.String(), "validated 2 report(s): passed=1 failed=1") ||
		!strings.Contains(stderr.String(), "FAIL "+bad+": schema=") {
		t.Fatalf("mixed stdout=%q stderr=%q", stdout.String(), stderr.String())
	}

	stdout.Reset()
	stderr.Reset()
	code = run([]string{good, good}, &stdout, &stderr)
	if code != 0 || !strings.Contains(stdout.String(), "validated 2 report(s): passed=2 failed=0") {
		t.Fatalf("multi pass exit=%d stdout=%q stderr=%q", code, stdout.String(), stderr.String())
	}

	stdout.Reset()
	stderr.Reset()
	code = run([]string{filepath.Join(t.TempDir(), "missing-report.json")}, &stdout, &stderr)
	if code != 1 || !strings.Contains(stderr.String(), "stat report") {
		t.Fatalf("missing report exit=%d stderr=%q", code, stderr.String())
	}
}

func TestPercentileAndMedianHelpers(t *testing.T) {
	vals := []float64{1, 2, 3, 4}
	if got := percentileSorted(vals, 0); got != 1 {
		t.Fatalf("min=%v", got)
	}
	if got := percentileSorted(vals, 100); got != 4 {
		t.Fatalf("max=%v", got)
	}
	if got := percentileSorted(vals, 50); got != 2.5 {
		t.Fatalf("p50=%v", got)
	}
	if got := medianFloat([]float64{5, 1, 3}); got != 3 {
		t.Fatalf("median=%v", got)
	}
	if got := medianFloat(nil); got != 0 {
		t.Fatalf("empty median=%v", got)
	}
}

func TestSemverHelpers(t *testing.T) {
	a, err := parseSemver("1.32.0")
	if err != nil || a != [3]int{1, 32, 0} {
		t.Fatalf("parse valid: %v %v", a, err)
	}
	for _, bad := range []string{"", "1.2", "1.2.3.4", "01.2.3", "1.x.3", "1.-2.3"} {
		if _, err := parseSemver(bad); err == nil {
			t.Fatalf("parseSemver(%q) accepted", bad)
		}
	}
	if compareSemver([3]int{1, 31, 9}, [3]int{1, 32, 0}) >= 0 {
		t.Fatal("compare less failed")
	}
	if compareSemver([3]int{1, 32, 0}, [3]int{1, 32, 0}) != 0 {
		t.Fatal("compare equal failed")
	}
	if compareSemver([3]int{2, 0, 0}, [3]int{1, 32, 0}) <= 0 {
		t.Fatal("compare greater failed")
	}
}
