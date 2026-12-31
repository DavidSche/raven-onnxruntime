package main

import (
	"encoding/json"
	"os"
	"strings"
	"testing"
)

const frozenReportPath = "../out/stability-report-fp16.json"
const frozenReportSHA = "c2a5f0e760bed1c3a9fef4ed29f633531b60811416742c562c19e5f7a7e531df"
const frozenManifestPath = "../../../models/vlm/qwen3-vl-4b-onnx/manifest.json"
const frozenManifestSHA = "5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782"

func loadReportRaw(t *testing.T) []byte {
	t.Helper()
	raw, err := os.ReadFile(frozenReportPath)
	if err != nil {
		t.Fatalf("read frozen report: %v", err)
	}
	if frozenReportSHA == "" {
		t.Fatal("frozenReportSHA has not been locked")
	}
	if got := sha256Hex(raw); got != frozenReportSHA {
		t.Fatalf("frozen report sha256=%s want %s", got, frozenReportSHA)
	}
	return raw
}

func decodeReport(t *testing.T, raw []byte) *report {
	t.Helper()
	var rep report
	if err := strictDecode(raw, &rep); err != nil {
		t.Fatalf("decode frozen report: %v", err)
	}
	return &rep
}

func TestFrozenReportPassesSHAAndManifest(t *testing.T) {
	raw := loadReportRaw(t)
	rep := decodeReport(t, raw)
	if err := validateReport(rep); err != nil {
		t.Fatalf("frozen report rejected: %v", err)
	}
	if rep.CUDA.TailLatency.Repeats != 9 || len(rep.CUDA.TailLatency.Runs) != 9 ||
		rep.CPU.TailLatency.Repeats != 9 || len(rep.CPU.TailLatency.Runs) != 9 ||
		rep.CUDA.LongOutput.MaxNewTokens != 128 || len(rep.CUDA.LongOutput.Tokens) != 128 ||
		rep.CPU.LongOutput.MaxNewTokens != 128 || len(rep.CPU.LongOutput.Tokens) != 128 ||
		len(rep.CUDA.Resolutions) != 3 || len(rep.CPU.Resolutions) != 3 {
		t.Fatalf("unexpected frozen report shape: cuda_tail=%+v cpu_tail=%+v", rep.CUDA.TailLatency, rep.CPU.TailLatency)
	}
	if !rep.Gate.Draft || rep.Gate.Signed || rep.Gate.Adopted || !rep.Gate.PartialCoverage ||
		rep.Gate.CompletePerformanceGate || rep.Gate.RecommendedForAdoption || rep.Gate.RecommendationIsBinding ||
		!rep.Gate.AllPassed || rep.Gate.PassedCount != 14 || rep.Gate.TotalCount != 14 {
		t.Fatalf("unexpected gate state: %+v", rep.Gate)
	}
	if rep.ProductionCodeChanged || rep.ModelArtifactsChanged || rep.ThresholdsChanged {
		t.Fatalf("mutation flags must remain false: %+v", rep)
	}
	if !rep.CrossProvider.TailTokensMatch || !rep.CrossProvider.LongOutputTokensMatch ||
		!rep.CrossProvider.ResolutionTokensMatch || rep.CrossProvider.LongOutputMatchedPrefix != 128 ||
		rep.CrossProvider.LongOutputFirstMismatch != -1 {
		t.Fatalf("cross-provider parity incomplete: %+v", rep.CrossProvider)
	}
	if !rep.ResolutionSummary.AllTokensMatch || !rep.ResolutionSummary.AllValidTermination ||
		!rep.ResolutionSummary.CanonicalFrozenPrefixPreserved || len(rep.ResolutionSummary.Fixtures) != 3 {
		t.Fatalf("resolution summary incomplete: %+v", rep.ResolutionSummary)
	}
	mraw, err := os.ReadFile(frozenManifestPath)
	if err != nil {
		t.Fatalf("read manifest: %v", err)
	}
	if sha256Hex(mraw) != frozenManifestSHA {
		t.Fatalf("manifest sha256=%s want %s", sha256Hex(mraw), frozenManifestSHA)
	}
	var m manifestDoc
	if err := json.Unmarshal(mraw, &m); err != nil {
		t.Fatalf("parse manifest: %v", err)
	}
	if err := bindManifest(&m); err != nil {
		t.Fatalf("manifest binding rejected: %v", err)
	}
}

func TestReportMutationsRejected(t *testing.T) {
	raw := loadReportRaw(t)
	type mutation struct {
		name string
		edit func(*report)
	}
	mutations := []mutation{}
	add := func(name string, edit func(*report)) { mutations = append(mutations, mutation{name, edit}) }

	// Top-level identity, host, model, fixture and flags.
	add("schema", func(r *report) { r.Schema = "x" })
	add("report_type", func(r *report) { r.ReportType = "x" })
	add("method", func(r *report) { r.Method = "x" })
	add("generated_at_invalid", func(r *report) { r.GeneratedAt = "not-a-time" })
	add("generated_at_noncanonical", func(r *report) { r.GeneratedAt = "2026-12-31T23:00:00+00:00" })
	add("host_os", func(r *report) { r.Host.OS = "linux" })
	add("host_arch", func(r *report) { r.Host.Arch = "arm64" })
	add("host_cpus", func(r *report) { r.Host.LogicalCPUs = 0 })
	add("host_go", func(r *report) { r.Host.GoVersion = "" })
	add("host_gpu_name", func(r *report) { r.Host.GPUName = "" })
	add("host_gpu_total", func(r *report) { r.Host.GPUTotalMemoryMiB = 0 })
	add("host_driver", func(r *report) { r.Host.GPUDriverVersion = "" })
	add("model_family", func(r *report) { r.Model.ModelFamily = "x" })
	add("model_revision", func(r *report) { r.Model.ModelRevision = "x" })
	add("model_weights", func(r *report) { r.Model.WeightsSHA256 = strings.Repeat("0", 64) })
	add("model_variant", func(r *report) { r.Model.Variant = "int8-qdq" })
	add("model_precision", func(r *report) { r.Model.Precision = "float32" })
	add("model_graph", func(r *report) { r.Model.GraphContractVersion = "2" })
	add("model_threshold", func(r *report) { r.Model.ThresholdVersion = "x" })
	add("model_manifest_sha", func(r *report) { r.Model.SourceManifestSHA256 = strings.Repeat("a", 64) })
	add("model_manifest_bytes", func(r *report) { r.Model.SourceManifestBytes++ })
	add("fixture_name", func(r *report) { r.Fixture.Name = "x" })
	add("fixture_kind", func(r *report) { r.Fixture.Kind = "x" })
	add("fixture_seed", func(r *report) { r.Fixture.Seed++ })
	add("fixture_width", func(r *report) { r.Fixture.Width = 128 })
	add("fixture_height", func(r *report) { r.Fixture.Height = 96 })
	add("fixture_prompt", func(r *report) { r.Fixture.Prompt = "x" })
	add("fixture_raw_sha", func(r *report) { r.Fixture.ImageRawRGBSHA256 = strings.Repeat("0", 64) })
	add("fixture_png_sha", func(r *report) { r.Fixture.FixturePNGSHA256 = strings.Repeat("0", 64) })
	add("fixture_prompt_tokens", func(r *report) { r.Fixture.PromptTokens = 0 })
	add("fixture_image_tokens", func(r *report) { r.Fixture.ImageTokens = 0 })
	add("fixture_chunks", func(r *report) { r.Fixture.PrefillChunks = 0 })
	add("fixture_frozen_tokens", func(r *report) { r.Fixture.FrozenTokens[0] = 0 })
	add("production_changed", func(r *report) { r.ProductionCodeChanged = true })
	add("artifacts_changed", func(r *report) { r.ModelArtifactsChanged = true })
	add("thresholds_changed", func(r *report) { r.ThresholdsChanged = true })

	for _, side := range []struct {
		name string
		get  func(*report) *providerOutcome
		pv   string
	}{
		{"cuda", func(r *report) *providerOutcome { return &r.CUDA }, "cuda"},
		{"cpu", func(r *report) *providerOutcome { return &r.CPU }, "cpu"},
	} {
		side := side
		p := func(r *report) *providerOutcome { return side.get(r) }
		pre := side.name + "_"
		add(pre+"provider", func(r *report) { p(r).Provider = "x" })
		add(pre+"policy", func(r *report) { p(r).Policy = "x" })
		add(pre+"status", func(r *report) { p(r).Status = "run_failed" })
		add(pre+"execution_nil", func(r *report) { p(r).Execution = nil })
		add(pre+"execution_policy", func(r *report) { p(r).Execution.Policy = "x" })
		add(pre+"execution_provider", func(r *report) { p(r).Execution.Provider = "x" })
		add(pre+"execution_ort", func(r *report) { p(r).Execution.ORTReportedVersion = "1.31.1" })
		add(pre+"execution_cuda_init", func(r *report) { p(r).Execution.CUDAInitialized = !p(r).Execution.CUDAInitialized })
		add(pre+"execution_strict", func(r *report) { p(r).Execution.StrictEP = !p(r).Execution.StrictEP })
		add(pre+"execution_vision", func(r *report) { p(r).Execution.VisionProvider = "x" })
		add(pre+"execution_embed", func(r *report) { p(r).Execution.EmbedProvider = "x" })
		add(pre+"execution_decoder", func(r *report) { p(r).Execution.DecoderProvider = "x" })
		add(pre+"execution_variant", func(r *report) { p(r).Execution.Variant = "int8-qdq" })
		add(pre+"execution_dtype", func(r *report) { p(r).Execution.ActivationDType = "float32" })
		add(pre+"execution_graph", func(r *report) { p(r).Execution.GraphContractVersion = "2" })
		add(pre+"execution_artifact", func(r *report) { p(r).Execution.ModelArtifactID = "x" })
		add(pre+"execution_init", func(r *report) { p(r).Execution.SessionInitSeconds = 0 })
		add(pre+"execution_hash_verify", func(r *report) { p(r).Execution.HashVerifyEnabled = false })

		add(pre+"val_maxnew", func(r *report) { p(r).Validation.MaxNewTokens = 4 })
		add(pre+"val_tokens", func(r *report) { p(r).Validation.Tokens[0] = 0 })
		add(pre+"val_tokens_empty", func(r *report) { p(r).Validation.Tokens = nil })
		add(pre+"val_sha", func(r *report) { p(r).Validation.TokensSHA256 = strings.Repeat("0", 64) })
		add(pre+"val_exact", func(r *report) { p(r).Validation.FrozenTokensExact = false })
		add(pre+"val_prompt", func(r *report) { p(r).Validation.PromptTokens++ })
		add(pre+"val_image", func(r *report) { p(r).Validation.ImageTokens++ })
		add(pre+"val_generated", func(r *report) { p(r).Validation.GeneratedTokens = 2 })
		add(pre+"val_chunks", func(r *report) { p(r).Validation.PrefillChunks = 2 })
		add(pre+"val_finish", func(r *report) { p(r).Validation.FinishReason = "stop" })
		add(pre+"val_prefill", func(r *report) { p(r).Validation.PrefillDurationMS = 0 })
		add(pre+"val_decode", func(r *report) { p(r).Validation.DecodeDurationMS = 0 })
		add(pre+"val_wall", func(r *report) { p(r).Validation.WallSeconds = 0 })
		add(pre+"val_tps", func(r *report) { p(r).Validation.DecodeTokensPerSecond = 0 })
		add(pre+"val_pass", func(r *report) { p(r).Validation.Pass = false })

		add(pre+"tail_nil", func(r *report) { p(r).TailLatency = nil })
		add(pre+"tail_maxnew", func(r *report) { p(r).TailLatency.MaxNewTokens = 15 })
		add(pre+"tail_warmup", func(r *report) { p(r).TailLatency.WarmupRuns = 0 })
		add(pre+"tail_warmup_ident", func(r *report) { p(r).TailLatency.WarmupTokensIdentical = false })
		add(pre+"tail_repeats", func(r *report) { p(r).TailLatency.Repeats = 8 })
		add(pre+"tail_canonical_tokens", func(r *report) { p(r).TailLatency.CanonicalTokens[0] = 0 })
		add(pre+"tail_canonical_sha", func(r *report) { p(r).TailLatency.CanonicalTokensSHA256 = strings.Repeat("0", 64) })
		add(pre+"tail_all_identical", func(r *report) { p(r).TailLatency.AllRunsTokenIdentical = false })
		add(pre+"tail_prefix", func(r *report) { p(r).TailLatency.CanonicalPrefixPreserved = false })
		add(pre+"tail_wall_p50", func(r *report) { p(r).TailLatency.WallMilliseconds.P50++ })
		add(pre+"tail_wall_p90", func(r *report) { p(r).TailLatency.WallMilliseconds.P90++ })
		add(pre+"tail_wall_p99", func(r *report) { p(r).TailLatency.WallMilliseconds.P99++ })
		add(pre+"tail_wall_min", func(r *report) { p(r).TailLatency.WallMilliseconds.Min++ })
		add(pre+"tail_wall_max", func(r *report) { p(r).TailLatency.WallMilliseconds.Max++ })
		add(pre+"tail_wall_mean", func(r *report) { p(r).TailLatency.WallMilliseconds.Mean++ })
		add(pre+"tail_prefill_p50", func(r *report) { p(r).TailLatency.PrefillMilliseconds.P50++ })
		add(pre+"tail_decode_p50", func(r *report) { p(r).TailLatency.DecodeMilliseconds.P50++ })
		add(pre+"tail_tps_p50", func(r *report) { p(r).TailLatency.DecodeTokensPerSecond.P50++ })
		add(pre+"tail_runs_missing", func(r *report) { p(r).TailLatency.Runs = p(r).TailLatency.Runs[:8] })
		add(pre+"tail_runs_extra", func(r *report) {
			p(r).TailLatency.Runs = append(p(r).TailLatency.Runs, p(r).TailLatency.Runs[0])
		})
		add(pre+"tail_run_index", func(r *report) { p(r).TailLatency.Runs[0].Index = 99 })
		add(pre+"tail_run_sha", func(r *report) { p(r).TailLatency.Runs[0].TokensSHA256 = strings.Repeat("0", 64) })
		add(pre+"tail_run_identical", func(r *report) { p(r).TailLatency.Runs[0].TokensIdenticalToCanonical = false })
		add(pre+"tail_run_wall", func(r *report) { p(r).TailLatency.Runs[0].WallMilliseconds++ })
		add(pre+"tail_run_prefill", func(r *report) { p(r).TailLatency.Runs[0].PrefillMilliseconds++ })
		add(pre+"tail_run_decode", func(r *report) { p(r).TailLatency.Runs[0].DecodeMilliseconds++ })
		add(pre+"tail_run_tps", func(r *report) { p(r).TailLatency.Runs[0].DecodeTokensPerSecond++ })
		add(pre+"tail_pass", func(r *report) { p(r).TailLatency.Pass = false })

		add(pre+"long_nil", func(r *report) { p(r).LongOutput = nil })
		add(pre+"long_maxnew", func(r *report) { p(r).LongOutput.MaxNewTokens = 127 })
		add(pre+"long_tokens", func(r *report) { p(r).LongOutput.Tokens[0] = 0 })
		add(pre+"long_tokens_len", func(r *report) { p(r).LongOutput.Tokens = p(r).LongOutput.Tokens[:127] })
		add(pre+"long_sha", func(r *report) { p(r).LongOutput.TokensSHA256 = strings.Repeat("0", 64) })
		add(pre+"long_generated", func(r *report) { p(r).LongOutput.GeneratedTokens = 127 })
		add(pre+"long_prompt", func(r *report) { p(r).LongOutput.PromptTokens++ })
		add(pre+"long_image", func(r *report) { p(r).LongOutput.ImageTokens++ })
		add(pre+"long_chunks", func(r *report) { p(r).LongOutput.PrefillChunks = 2 })
		add(pre+"long_finish", func(r *report) { p(r).LongOutput.FinishReason = "stop" })
		add(pre+"long_prefill", func(r *report) { p(r).LongOutput.PrefillDurationMS = 0 })
		add(pre+"long_decode", func(r *report) { p(r).LongOutput.DecodeDurationMS = 0 })
		add(pre+"long_wall", func(r *report) { p(r).LongOutput.WallSeconds = 0 })
		add(pre+"long_tps", func(r *report) { p(r).LongOutput.DecodeTokensPerSecond = 0 })
		add(pre+"long_prefix", func(r *report) { p(r).LongOutput.CanonicalPrefixMatch = false })
		add(pre+"long_pass", func(r *report) { p(r).LongOutput.Pass = false })

		add(pre+"res_missing", func(r *report) { p(r).Resolutions = p(r).Resolutions[:2] })
		add(pre+"res_extra", func(r *report) {
			p(r).Resolutions = append(p(r).Resolutions, p(r).Resolutions[0])
		})
		add(pre+"res0_name", func(r *report) { p(r).Resolutions[0].Name = "x" })
		add(pre+"res0_kind", func(r *report) { p(r).Resolutions[0].Kind = "x" })
		add(pre+"res0_seed", func(r *report) { p(r).Resolutions[0].Seed++ })
		add(pre+"res0_width", func(r *report) { p(r).Resolutions[0].Width = 128 })
		add(pre+"res0_height", func(r *report) { p(r).Resolutions[0].Height = 96 })
		add(pre+"res0_prompt", func(r *report) { p(r).Resolutions[0].Prompt = "x" })
		add(pre+"res0_raw", func(r *report) { p(r).Resolutions[0].ImageRawRGBSHA256 = strings.Repeat("0", 64) })
		add(pre+"res0_png", func(r *report) { p(r).Resolutions[0].FixturePNGSHA256 = strings.Repeat("0", 64) })
		add(pre+"res0_maxnew", func(r *report) { p(r).Resolutions[0].MaxNewTokens = 4 })
		add(pre+"res0_tokens", func(r *report) { p(r).Resolutions[0].Tokens[0] = 0 })
		add(pre+"res0_tokens_empty", func(r *report) { p(r).Resolutions[0].Tokens = nil })
		add(pre+"res0_sha", func(r *report) { p(r).Resolutions[0].TokensSHA256 = strings.Repeat("0", 64) })
		add(pre+"res0_prompt_tokens", func(r *report) { p(r).Resolutions[0].PromptTokens++ })
		add(pre+"res0_image_tokens", func(r *report) { p(r).Resolutions[0].ImageTokens++ })
		add(pre+"res0_generated", func(r *report) { p(r).Resolutions[0].GeneratedTokens = 2 })
		add(pre+"res0_chunks", func(r *report) { p(r).Resolutions[0].PrefillChunks = 2 })
		add(pre+"res0_finish", func(r *report) { p(r).Resolutions[0].FinishReason = "stop" })
		add(pre+"res0_prefill", func(r *report) { p(r).Resolutions[0].PrefillDurationMS = 0 })
		add(pre+"res0_decode", func(r *report) { p(r).Resolutions[0].DecodeDurationMS = 0 })
		add(pre+"res0_wall", func(r *report) { p(r).Resolutions[0].WallSeconds = 0 })
		add(pre+"res0_pass", func(r *report) { p(r).Resolutions[0].Pass = false })
		add(pre+"res1_name", func(r *report) { p(r).Resolutions[1].Name = "x" })
		add(pre+"res1_prompt_tokens", func(r *report) { p(r).Resolutions[1].PromptTokens++ })
		add(pre+"res1_image_tokens", func(r *report) { p(r).Resolutions[1].ImageTokens++ })
		add(pre+"res1_chunks", func(r *report) { p(r).Resolutions[1].PrefillChunks = 2 })
		add(pre+"res1_tokens", func(r *report) { p(r).Resolutions[1].Tokens[0] = 0 })
		add(pre+"res1_pass", func(r *report) { p(r).Resolutions[1].Pass = false })
		add(pre+"res2_tokens", func(r *report) { p(r).Resolutions[2].Tokens[0] = 0 })
		add(pre+"res2_pass", func(r *report) { p(r).Resolutions[2].Pass = false })
		_ = side.pv
	}

	add("cross_validation", func(r *report) { r.CrossProvider.ValidationTokensMatch = false })
	add("cross_tail", func(r *report) { r.CrossProvider.TailTokensMatch = false })
	add("cross_long", func(r *report) { r.CrossProvider.LongOutputTokensMatch = false })
	add("cross_long_prefix", func(r *report) { r.CrossProvider.LongOutputMatchedPrefix = 127 })
	add("cross_long_mismatch", func(r *report) { r.CrossProvider.LongOutputFirstMismatch = 0 })
	add("cross_resolution", func(r *report) { r.CrossProvider.ResolutionTokensMatch = false })

	add("res_summary_count", func(r *report) { r.ResolutionSummary.FixtureCount = 2 })
	add("res_summary_match", func(r *report) { r.ResolutionSummary.AllTokensMatch = false })
	add("res_summary_valid", func(r *report) { r.ResolutionSummary.AllValidTermination = false })
	add("res_summary_frozen", func(r *report) { r.ResolutionSummary.CanonicalFrozenPrefixPreserved = false })
	add("res_summary_fixtures_missing", func(r *report) { r.ResolutionSummary.Fixtures = r.ResolutionSummary.Fixtures[:2] })
	add("res_summary_fixture_name", func(r *report) { r.ResolutionSummary.Fixtures[0].Name = "x" })
	add("res_summary_fixture_cuda_sha", func(r *report) { r.ResolutionSummary.Fixtures[0].CUDATokensSHA256 = "x" })
	add("res_summary_fixture_cpu_sha", func(r *report) { r.ResolutionSummary.Fixtures[0].CPUTokensSHA256 = "x" })
	add("res_summary_fixture_exact", func(r *report) { r.ResolutionSummary.Fixtures[0].ExactMatch = false })
	add("res_summary_fixture_generated", func(r *report) { r.ResolutionSummary.Fixtures[0].GeneratedTokens = 2 })
	add("res_summary_fixture_finish", func(r *report) { r.ResolutionSummary.Fixtures[0].FinishReason = "stop" })
	add("res_summary_fixture_valid", func(r *report) { r.ResolutionSummary.Fixtures[0].ValidTermination = false })
	add("res_summary_fixture_frozen", func(r *report) { r.ResolutionSummary.Fixtures[0].CanonicalFrozen = false })

	add("memory_interval", func(r *report) { r.MemoryGPU.SampleIntervalMS = 50 })
	add("memory_total", func(r *report) { r.MemoryGPU.GPUTotalMiB++ })
	add("memory_idle", func(r *report) { r.MemoryGPU.IdleBeforeMiB = 0 })
	add("memory_peak_low", func(r *report) { r.MemoryGPU.SampledPeakMiB = 1 })
	add("memory_peak_high", func(r *report) { r.MemoryGPU.SampledPeakMiB = r.Host.GPUTotalMemoryMiB + 1 })
	add("memory_post", func(r *report) { r.MemoryGPU.PostCUDAPhaseMiB = 0 })

	add("concurrency_supported", func(r *report) { r.Concurrency.ConcurrentThroughputSupported = true })
	add("concurrency_multi_engine", func(r *report) { r.Concurrency.MultiEngineTested = true })
	add("concurrency_reason", func(r *report) { r.Concurrency.Reason = "ok" })
	add("concurrency_calls", func(r *report) { r.Concurrency.SerializationProbe.Calls = 1 })
	add("concurrency_maxnew", func(r *report) { r.Concurrency.SerializationProbe.MaxNewTokens = 4 })
	add("concurrency_seq_wall", func(r *report) { r.Concurrency.SerializationProbe.SequentialWallSeconds = 0 })
	add("concurrency_conc_wall", func(r *report) { r.Concurrency.SerializationProbe.ConcurrentWallSeconds = 0 })
	add("concurrency_ratio", func(r *report) { r.Concurrency.SerializationProbe.ConcurrentOverSequential = 99 })
	add("concurrency_seq_tokens_short", func(r *report) {
		r.Concurrency.SerializationProbe.SequentialTokens[0] = frozenCanonicalTokens[:2]
	})
	add("concurrency_seq_token_flip", func(r *report) { r.Concurrency.SerializationProbe.SequentialTokens[0][0] = 0 })
	add("concurrency_conc_token_flip", func(r *report) { r.Concurrency.SerializationProbe.ConcurrentTokens[0][0] = 0 })
	add("concurrency_all_frozen", func(r *report) { r.Concurrency.SerializationProbe.AllTokensFrozen = false })
	add("concurrency_serialized", func(r *report) { r.Concurrency.SerializationProbe.Serialized = false })
	add("concurrency_pass", func(r *report) { r.Concurrency.SerializationProbe.Pass = false })
	add("concurrency_seq_missing", func(r *report) {
		r.Concurrency.SerializationProbe.SequentialTokens = r.Concurrency.SerializationProbe.SequentialTokens[:1]
	})

	add("coverage_graph", func(r *report) { r.Coverage.CUDAGraphCapture.Covered = true })
	add("coverage_multi_image", func(r *report) { r.Coverage.MultiImage.Covered = true })
	add("coverage_multi_turn", func(r *report) { r.Coverage.MultiTurn.Covered = true })
	add("coverage_video", func(r *report) { r.Coverage.Video.Covered = true })
	add("coverage_batch", func(r *report) { r.Coverage.BatchInference.Covered = true })
	add("coverage_concurrent", func(r *report) { r.Coverage.ConcurrentThroughput.Covered = true })
	add("coverage_multi_engine", func(r *report) { r.Coverage.MultiEngineThroughput.Covered = true })
	add("coverage_cross_platform", func(r *report) { r.Coverage.CrossPlatform.Covered = true })
	add("coverage_graph_reason", func(r *report) { r.Coverage.CUDAGraphCapture.Reason = "" })
	add("coverage_multi_image_reason", func(r *report) { r.Coverage.MultiImage.Reason = "" })
	add("coverage_multi_turn_reason", func(r *report) { r.Coverage.MultiTurn.Reason = "" })
	add("coverage_video_reason", func(r *report) { r.Coverage.Video.Reason = "" })
	add("coverage_batch_reason", func(r *report) { r.Coverage.BatchInference.Reason = "" })
	add("coverage_concurrent_reason", func(r *report) { r.Coverage.ConcurrentThroughput.Reason = "" })
	add("coverage_multi_engine_reason", func(r *report) { r.Coverage.MultiEngineThroughput.Reason = "" })
	add("coverage_cross_platform_reason", func(r *report) { r.Coverage.CrossPlatform.Reason = "" })

	add("gate_version", func(r *report) { r.Gate.GateVersion = "x" })
	add("gate_draft_false", func(r *report) { r.Gate.Draft = false })
	add("gate_signed_true", func(r *report) { r.Gate.Signed = true })
	add("gate_adopted_true", func(r *report) { r.Gate.Adopted = true })
	add("gate_status", func(r *report) { r.Gate.AdoptionStatus = "adopted" })
	add("gate_partial_false", func(r *report) { r.Gate.PartialCoverage = false })
	add("gate_complete_true", func(r *report) { r.Gate.CompletePerformanceGate = true })
	add("gate_passed_count", func(r *report) { r.Gate.PassedCount-- })
	add("gate_total_count", func(r *report) { r.Gate.TotalCount-- })
	add("gate_all_passed_false", func(r *report) { r.Gate.AllPassed = false })
	add("gate_recommended_true", func(r *report) { r.Gate.RecommendedForAdoption = true })
	add("gate_binding_true", func(r *report) { r.Gate.RecommendationIsBinding = true })
	add("gate_blocking_missing", func(r *report) { r.Gate.BlockingReasons = r.Gate.BlockingReasons[:2] })
	add("gate_blocking_changed", func(r *report) { r.Gate.BlockingReasons[0] = "x" })
	add("gate_criteria_missing", func(r *report) { r.Gate.Criteria = r.Gate.Criteria[:13] })
	add("gate_criteria_extra", func(r *report) {
		r.Gate.Criteria = append(r.Gate.Criteria, r.Gate.Criteria[0])
	})
	for i := range decodeReport(t, raw).Gate.Criteria {
		i := i
		add("gate_criterion_id_"+itoa(i), func(r *report) { r.Gate.Criteria[i].ID = "x" })
		add("gate_criterion_desc_"+itoa(i), func(r *report) { r.Gate.Criteria[i].Description = "x" })
		add("gate_criterion_threshold_"+itoa(i), func(r *report) { r.Gate.Criteria[i].Threshold = "x" })
		add("gate_criterion_observed_"+itoa(i), func(r *report) { r.Gate.Criteria[i].Observed = "x" })
		add("gate_criterion_pass_"+itoa(i), func(r *report) { r.Gate.Criteria[i].Pass = !r.Gate.Criteria[i].Pass })
	}

	add("limitations_missing", func(r *report) { r.Limitations = r.Limitations[:8] })
	add("limitations_extra", func(r *report) { r.Limitations = append(r.Limitations, "x") })
	for i := range expectedLimitations {
		i := i
		add("limitation_"+itoa(i), func(r *report) { r.Limitations[i] = "x" })
	}

	for _, mut := range mutations {
		t.Run(mut.name, func(t *testing.T) {
			rep := decodeReport(t, raw)
			mut.edit(rep)
			if err := validateReport(rep); err == nil {
				t.Fatalf("mutation %q was accepted", mut.name)
			}
		})
	}
}

func TestUnknownFieldAndTrailingJSONRejected(t *testing.T) {
	raw := loadReportRaw(t)
	trimmed := strings.TrimSpace(string(raw))
	if !strings.HasSuffix(trimmed, "}") {
		t.Fatal("report does not end with object")
	}
	injected := []byte(trimmed[:len(trimmed)-1] + `,"unexpected":1}`)
	var rep report
	if err := strictDecode(injected, &rep); err == nil {
		t.Fatal("unknown top-level field was accepted")
	}
	rep = report{}
	if err := strictDecode(raw, &rep); err != nil {
		t.Fatalf("frozen report decode regressed: %v", err)
	}
	trailing := append([]byte(trimmed), []byte("{}")...)
	rep = report{}
	if err := strictDecode(trailing, &rep); err == nil {
		t.Fatal("trailing JSON object was accepted")
	}
}

func TestManifestBindingRejectsUnpublishedQuantizedVariant(t *testing.T) {
	mraw, err := os.ReadFile(frozenManifestPath)
	if err != nil {
		t.Fatalf("read manifest: %v", err)
	}
	if got := sha256Hex(mraw); got != frozenManifestSHA {
		t.Fatalf("manifest sha256=%s want %s", got, frozenManifestSHA)
	}
	var m manifestDoc
	if err := json.Unmarshal(mraw, &m); err != nil {
		t.Fatalf("parse manifest: %v", err)
	}
	if err := bindManifest(&m); err != nil {
		t.Fatalf("unchanged manifest rejected: %v", err)
	}
	m.VLM.Quantization.ActiveVariant = "int8-qdq"
	if err := bindManifest(&m); err == nil {
		t.Fatal("manifest with unpublished active_variant was accepted")
	}
	var m2 manifestDoc
	if err := json.Unmarshal(mraw, &m2); err != nil {
		t.Fatalf("parse manifest: %v", err)
	}
	r := m2.VLM.Validation.Reports["fp16_L5_e2e"]
	r.SHA256 = strings.Repeat("0", 64)
	m2.VLM.Validation.Reports["fp16_L5_e2e"] = r
	if err := bindManifest(&m2); err == nil {
		t.Fatal("manifest with tampered Phase 34 report digest was accepted")
	}
	var m3 manifestDoc
	if err := json.Unmarshal(mraw, &m3); err != nil {
		t.Fatalf("parse manifest: %v", err)
	}
	m3.VLM.Files["int8-qdq/decoder.onnx"] = manifestFile{SHA256: strings.Repeat("0", 64), Bytes: 1}
	if err := bindManifest(&m3); err == nil {
		t.Fatal("manifest with unpublished int8-qdq file was accepted")
	}
}

func itoa(n int) string {
	if n == 0 {
		return "0"
	}
	neg := n < 0
	if neg {
		n = -n
	}
	var buf [20]byte
	i := len(buf)
	for n > 0 {
		i--
		buf[i] = byte('0' + n%10)
		n /= 10
	}
	if neg {
		i--
		buf[i] = '-'
	}
	return string(buf[i:])
}
