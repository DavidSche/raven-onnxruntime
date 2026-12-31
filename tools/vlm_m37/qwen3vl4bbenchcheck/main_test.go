package main

import (
	"encoding/json"
	"os"
	"strings"
	"testing"
)

const frozenBenchmarkReportPath = "../out/benchmark-report-fp16.json"
const frozenBenchmarkReportSHA = "3a89650a0c73a30cbfeea775554607ac25a020c8743649b983dc7fd1fc3cbcfd"

func loadFrozenRaw(t *testing.T) []byte {
	t.Helper()
	raw, err := os.ReadFile(frozenBenchmarkReportPath)
	if err != nil {
		t.Fatalf("read frozen benchmark report: %v", err)
	}
	if got := sha256Hex(raw); got != frozenBenchmarkReportSHA {
		t.Fatalf("frozen benchmark report sha256=%s want %s", got, frozenBenchmarkReportSHA)
	}
	return raw
}

func decodeFrozen(t *testing.T, raw []byte) *report {
	t.Helper()
	var rep report
	if err := strictDecode(raw, &rep); err != nil {
		t.Fatalf("decode frozen benchmark report: %v", err)
	}
	return &rep
}

func cloneReport(t *testing.T, r *report) *report {
	t.Helper()
	raw, err := json.Marshal(r)
	if err != nil {
		t.Fatal(err)
	}
	var c report
	if err := json.Unmarshal(raw, &c); err != nil {
		t.Fatal(err)
	}
	return &c
}

func TestFrozenBenchmarkReportPassesAndSHA(t *testing.T) {
	raw := loadFrozenRaw(t)
	rep := decodeFrozen(t, raw)
	if err := validateReport(rep); err != nil {
		t.Fatalf("frozen benchmark report rejected: %v", err)
	}
	if !rep.Pass {
		t.Fatal("frozen benchmark report pass=false")
	}
	if len(rep.LongContext) != len(longRepeats) {
		t.Fatalf("long context points=%d want %d", len(rep.LongContext), len(longRepeats))
	}
	if !rep.CUDA.Validation.ExactMatch || !rep.CPU.Validation.ExactMatch {
		t.Fatal("canonical validation must match on CUDA and CPU")
	}
	if !rep.CUDA.Execution.HashVerifyEnabled || !rep.CPU.Execution.HashVerifyEnabled {
		t.Fatal("hash verification must be enabled for both providers")
	}
	if rep.Concurrency.Supported || rep.Concurrency.Measured {
		t.Fatal("concurrent throughput must remain unsupported/unmeasured")
	}
	if len(rep.Limitations) != limitationCount {
		t.Fatalf("limitations=%d want %d", len(rep.Limitations), limitationCount)
	}
}

func TestReportMutationsRejected(t *testing.T) {
	raw := loadFrozenRaw(t)
	base := decodeFrozen(t, raw)
	mutations := []struct {
		name string
		edit func(*report)
	}{
		{"schema", func(r *report) { r.Schema = "x" }},
		{"report_type", func(r *report) { r.ReportType = "x" }},
		{"method", func(r *report) { r.Method = "x" }},
		{"generated_at", func(r *report) { r.GeneratedAt = "not-time" }},
		{"pass_false", func(r *report) { r.Pass = false }},
		{"host_os", func(r *report) { r.Host.OS = "linux" }},
		{"host_arch", func(r *report) { r.Host.Arch = "arm64" }},
		{"host_cpus", func(r *report) { r.Host.LogicalCPUs = 0 }},
		{"host_go", func(r *report) { r.Host.GoVersion = "rust" }},
		{"host_gpu_name", func(r *report) { r.Host.GPUName = "other gpu" }},
		{"host_gpu_total_low", func(r *report) { r.Host.GPUTotalMemoryMiB = 9000 }},
		{"host_gpu_total_high", func(r *report) { r.Host.GPUTotalMemoryMiB = 20000 }},
		{"host_driver", func(r *report) { r.Host.GPUDriverVersion = "" }},
		{"model_family", func(r *report) { r.Model.ModelFamily = "other" }},
		{"model_revision", func(r *report) { r.Model.ModelRevision = "x" }},
		{"model_weights", func(r *report) { r.Model.WeightsSHA256 = strings.Repeat("0", 64) }},
		{"model_export_record", func(r *report) { r.Model.SourceExportRecordSHA = strings.Repeat("0", 64) }},
		{"model_graph_contract", func(r *report) { r.Model.GraphContractVersion = "2" }},
		{"model_variant", func(r *report) { r.Model.Variant = "int4" }},
		{"model_precision", func(r *report) { r.Model.Precision = "fp32" }},
		{"model_threshold", func(r *report) { r.Model.ThresholdVersion = "x" }},
		{"model_manifest_sha", func(r *report) { r.Model.ManifestSHA256 = strings.Repeat("0", 64) }},
		{"model_manifest_bytes", func(r *report) { r.Model.ManifestBytes++ }},
		{"model_manifest_version", func(r *report) { r.Model.ManifestModelVersion = "1.0.0" }},
		{"model_manifest_dir", func(r *report) { r.Model.ManifestModelDirectory = "" }},
		{"fixture_name", func(r *report) { r.Fixture.Name = "x" }},
		{"fixture_seed", func(r *report) { r.Fixture.Seed++ }},
		{"fixture_height", func(r *report) { r.Fixture.Height = 65 }},
		{"fixture_width", func(r *report) { r.Fixture.Width = 97 }},
		{"fixture_prompt", func(r *report) { r.Fixture.Prompt = "x" }},
		{"fixture_raw_sha", func(r *report) { r.Fixture.ImageRawRGBSHA256 = strings.Repeat("0", 64) }},
		{"fixture_png_sha", func(r *report) { r.Fixture.FixturePNGSHA256 = strings.Repeat("0", 64) }},
		{"fixture_input_shape", func(r *report) { r.Fixture.FrozenInputIDsShape = []int{1, 87} }},
		{"fixture_grid", func(r *report) { r.Fixture.FrozenImageGridTHW = [][]int{{1, 14, 21}} }},
		{"fixture_pixel_shape", func(r *report) { r.Fixture.FrozenPixelValuesShape = []int{281, 1536} }},
		{"fixture_frozen_tokens", func(r *report) { r.Fixture.FrozenE2ETokens = []int{1, 2, 3} }},

		{"cuda_policy", func(r *report) { r.CUDA.Execution.Policy = "cpu_only" }},
		{"cuda_provider", func(r *report) { r.CUDA.Execution.Provider = "cpu" }},
		{"cuda_ort", func(r *report) { r.CUDA.Execution.ORTReportedVersion = "1.31.0" }},
		{"cuda_initialized_false", func(r *report) { r.CUDA.Execution.CUDAInitialized = false }},
		{"cuda_strict_false", func(r *report) { r.CUDA.Execution.StrictEP = false }},
		{"cuda_vision_provider", func(r *report) { r.CUDA.Execution.VisionProvider = "cpu" }},
		{"cuda_embed_provider", func(r *report) { r.CUDA.Execution.EmbedProvider = "cuda" }},
		{"cuda_decoder_provider", func(r *report) { r.CUDA.Execution.DecoderProvider = "cpu" }},
		{"cuda_fallback", func(r *report) { r.CUDA.Execution.FallbackReason = "x" }},
		{"cuda_artifact", func(r *report) { r.CUDA.Execution.ModelArtifactID = "x" }},
		{"cuda_graph_contract", func(r *report) { r.CUDA.Execution.GraphContractVersion = "2" }},
		{"cuda_variant", func(r *report) { r.CUDA.Execution.Variant = "int4" }},
		{"cuda_dtype", func(r *report) { r.CUDA.Execution.ActivationDType = "float32" }},
		{"cuda_init_zero", func(r *report) { r.CUDA.Execution.SessionInitSeconds = 0 }},
		{"cuda_hash_false", func(r *report) { r.CUDA.Execution.HashVerifyEnabled = false }},
		{"cpu_policy", func(r *report) { r.CPU.Execution.Policy = "require_gpu" }},
		{"cpu_provider", func(r *report) { r.CPU.Execution.Provider = "cuda" }},
		{"cpu_ort", func(r *report) { r.CPU.Execution.ORTReportedVersion = "x" }},
		{"cpu_cuda_true", func(r *report) { r.CPU.Execution.CUDAInitialized = true }},
		{"cpu_strict_true", func(r *report) { r.CPU.Execution.StrictEP = true }},
		{"cpu_vision_provider", func(r *report) { r.CPU.Execution.VisionProvider = "cuda" }},
		{"cpu_embed_provider", func(r *report) { r.CPU.Execution.EmbedProvider = "cuda" }},
		{"cpu_decoder_provider", func(r *report) { r.CPU.Execution.DecoderProvider = "cuda" }},
		{"cpu_fallback", func(r *report) { r.CPU.Execution.FallbackReason = "x" }},
		{"cpu_artifact", func(r *report) { r.CPU.Execution.ModelArtifactID = "x" }},
		{"cpu_graph_contract", func(r *report) { r.CPU.Execution.GraphContractVersion = "2" }},
		{"cpu_variant", func(r *report) { r.CPU.Execution.Variant = "int8" }},
		{"cpu_dtype", func(r *report) { r.CPU.Execution.ActivationDType = "float32" }},
		{"cpu_init_zero", func(r *report) { r.CPU.Execution.SessionInitSeconds = 0 }},
		{"cpu_hash_false", func(r *report) { r.CPU.Execution.HashVerifyEnabled = false }},
		{"cuda_validation_tokens", func(r *report) { r.CUDA.Validation.Tokens = []int{1986, 2168, 7953} }},
		{"cuda_validation_frozen", func(r *report) { r.CUDA.Validation.FrozenTokens = []int{1, 2, 3} }},
		{"cuda_validation_exact_false", func(r *report) { r.CUDA.Validation.ExactMatch = false }},
		{"cuda_validation_prompt", func(r *report) { r.CUDA.Validation.PromptTokens++ }},
		{"cuda_validation_image", func(r *report) { r.CUDA.Validation.ImageTokens++ }},
		{"cuda_validation_generated", func(r *report) { r.CUDA.Validation.GeneratedTokens++ }},
		{"cuda_validation_chunks", func(r *report) { r.CUDA.Validation.PrefillChunks++ }},
		{"cuda_validation_finish", func(r *report) { r.CUDA.Validation.FinishReason = "stop" }},
		{"cuda_validation_prefill_zero", func(r *report) { r.CUDA.Validation.PrefillDurationMS = 0 }},
		{"cuda_validation_decode_zero", func(r *report) { r.CUDA.Validation.DecodeDurationMS = 0 }},
		{"cuda_validation_wall_zero", func(r *report) { r.CUDA.Validation.WallSeconds = 0 }},
		{"cuda_validation_pass_false", func(r *report) { r.CUDA.Validation.Pass = false }},
		{"cpu_validation_tokens", func(r *report) { r.CPU.Validation.Tokens = []int{1986, 2168, 7953} }},
		{"cpu_validation_frozen", func(r *report) { r.CPU.Validation.FrozenTokens = []int{1, 2, 3} }},
		{"cpu_validation_exact_false", func(r *report) { r.CPU.Validation.ExactMatch = false }},
		{"cpu_validation_prompt", func(r *report) { r.CPU.Validation.PromptTokens++ }},
		{"cpu_validation_image", func(r *report) { r.CPU.Validation.ImageTokens++ }},
		{"cpu_validation_generated", func(r *report) { r.CPU.Validation.GeneratedTokens++ }},
		{"cpu_validation_chunks", func(r *report) { r.CPU.Validation.PrefillChunks++ }},
		{"cpu_validation_finish", func(r *report) { r.CPU.Validation.FinishReason = "stop" }},
		{"cpu_validation_prefill_zero", func(r *report) { r.CPU.Validation.PrefillDurationMS = 0 }},
		{"cpu_validation_decode_zero", func(r *report) { r.CPU.Validation.DecodeDurationMS = 0 }},
		{"cpu_validation_wall_zero", func(r *report) { r.CPU.Validation.WallSeconds = 0 }},
		{"cpu_validation_pass_false", func(r *report) { r.CPU.Validation.Pass = false }},
		{"cuda_decode_prompt", func(r *report) { r.CUDA.Decode.Prompt = "x" }},
		{"cuda_decode_maxnew", func(r *report) { r.CUDA.Decode.MaxNewTokens = 16 }},
		{"cuda_decode_temp", func(r *report) { r.CUDA.Decode.Temperature = 0.5 }},
		{"cuda_decode_generated", func(r *report) { r.CUDA.Decode.GeneratedTokens = 31 }},
		{"cuda_decode_finish", func(r *report) { r.CUDA.Decode.FinishReason = "stop" }},
		{"cuda_decode_tokens_len", func(r *report) { r.CUDA.Decode.Tokens = r.CUDA.Decode.Tokens[:31] }},
		{"cuda_decode_token_negative", func(r *report) { r.CUDA.Decode.Tokens[0] = -1 }},
		{"cuda_decode_tokens_sha", func(r *report) { r.CUDA.Decode.TokensSHA256 = strings.Repeat("0", 64) }},
		{"cuda_decode_prefill_zero", func(r *report) { r.CUDA.Decode.PrefillDurationMS = 0 }},
		{"cuda_decode_decode_zero", func(r *report) { r.CUDA.Decode.DecodeDurationMS = 0 }},
		{"cuda_decode_wall_zero", func(r *report) { r.CUDA.Decode.WallSeconds = 0 }},
		{"cuda_decode_tps_zero", func(r *report) { r.CUDA.Decode.DecodeTokensPerSec = 0 }},
		{"cuda_decode_tps_wrong", func(r *report) { r.CUDA.Decode.DecodeTokensPerSec *= 1.5 }},
		{"cuda_decode_pass_false", func(r *report) { r.CUDA.Decode.Pass = false }},
		{"cpu_decode_prompt", func(r *report) { r.CPU.Decode.Prompt = "x" }},
		{"cpu_decode_maxnew", func(r *report) { r.CPU.Decode.MaxNewTokens = 16 }},
		{"cpu_decode_temp", func(r *report) { r.CPU.Decode.Temperature = 0.5 }},
		{"cpu_decode_generated", func(r *report) { r.CPU.Decode.GeneratedTokens = 31 }},
		{"cpu_decode_finish", func(r *report) { r.CPU.Decode.FinishReason = "stop" }},
		{"cpu_decode_tokens_len", func(r *report) { r.CPU.Decode.Tokens = r.CPU.Decode.Tokens[:31] }},
		{"cpu_decode_token_negative", func(r *report) { r.CPU.Decode.Tokens[0] = -1 }},
		{"cpu_decode_tokens_sha", func(r *report) { r.CPU.Decode.TokensSHA256 = strings.Repeat("0", 64) }},
		{"cpu_decode_prefill_zero", func(r *report) { r.CPU.Decode.PrefillDurationMS = 0 }},
		{"cpu_decode_decode_zero", func(r *report) { r.CPU.Decode.DecodeDurationMS = 0 }},
		{"cpu_decode_wall_zero", func(r *report) { r.CPU.Decode.WallSeconds = 0 }},
		{"cpu_decode_tps_zero", func(r *report) { r.CPU.Decode.DecodeTokensPerSec = 0 }},
		{"cpu_decode_tps_wrong", func(r *report) { r.CPU.Decode.DecodeTokensPerSec *= 1.5 }},
		{"cpu_decode_pass_false", func(r *report) { r.CPU.Decode.Pass = false }},
		{"cuda_requests_prompt", func(r *report) { r.CUDA.Requests.Prompt = "x" }},
		{"cuda_requests_maxnew", func(r *report) { r.CUDA.Requests.MaxNewTokens = 4 }},
		{"cuda_requests_count", func(r *report) { r.CUDA.Requests.Requests = 4 }},
		{"cuda_requests_runs_len", func(r *report) { r.CUDA.Requests.Runs = r.CUDA.Requests.Runs[:4] }},
		{"cuda_requests_run_tokens", func(r *report) { r.CUDA.Requests.Runs[0].Tokens = []int{1, 2, 3} }},
		{"cuda_requests_run_sha", func(r *report) { r.CUDA.Requests.Runs[0].TokensSHA256 = strings.Repeat("0", 64) }},
		{"cuda_requests_run_prefill_zero", func(r *report) { r.CUDA.Requests.Runs[0].PrefillDurationMS = 0 }},
		{"cuda_requests_run_decode_zero", func(r *report) { r.CUDA.Requests.Runs[0].DecodeDurationMS = 0 }},
		{"cuda_requests_run_wall_zero", func(r *report) { r.CUDA.Requests.Runs[0].WallSeconds = 0 }},
		{"cuda_requests_total_wrong", func(r *report) { r.CUDA.Requests.TotalWallSeconds *= 2 }},
		{"cuda_requests_rps_zero", func(r *report) { r.CUDA.Requests.RequestsPerSecond = 0 }},
		{"cuda_requests_rps_wrong", func(r *report) { r.CUDA.Requests.RequestsPerSecond *= 1.5 }},
		{"cuda_requests_gen_tps_wrong", func(r *report) { r.CUDA.Requests.GeneratedTokensPerSecond *= 1.5 }},
		{"cuda_requests_pass_false", func(r *report) { r.CUDA.Requests.Pass = false }},
		{"cpu_requests_prompt", func(r *report) { r.CPU.Requests.Prompt = "x" }},
		{"cpu_requests_maxnew", func(r *report) { r.CPU.Requests.MaxNewTokens = 4 }},
		{"cpu_requests_count", func(r *report) { r.CPU.Requests.Requests = 4 }},
		{"cpu_requests_runs_len", func(r *report) { r.CPU.Requests.Runs = r.CPU.Requests.Runs[:4] }},
		{"cpu_requests_run_tokens", func(r *report) { r.CPU.Requests.Runs[0].Tokens = []int{1, 2, 3} }},
		{"cpu_requests_run_sha", func(r *report) { r.CPU.Requests.Runs[0].TokensSHA256 = strings.Repeat("0", 64) }},
		{"cpu_requests_run_prefill_zero", func(r *report) { r.CPU.Requests.Runs[0].PrefillDurationMS = 0 }},
		{"cpu_requests_run_decode_zero", func(r *report) { r.CPU.Requests.Runs[0].DecodeDurationMS = 0 }},
		{"cpu_requests_run_wall_zero", func(r *report) { r.CPU.Requests.Runs[0].WallSeconds = 0 }},
		{"cpu_requests_total_wrong", func(r *report) { r.CPU.Requests.TotalWallSeconds *= 2 }},
		{"cpu_requests_rps_zero", func(r *report) { r.CPU.Requests.RequestsPerSecond = 0 }},
		{"cpu_requests_rps_wrong", func(r *report) { r.CPU.Requests.RequestsPerSecond *= 1.5 }},
		{"cpu_requests_gen_tps_wrong", func(r *report) { r.CPU.Requests.GeneratedTokensPerSecond *= 1.5 }},
		{"cpu_requests_pass_false", func(r *report) { r.CPU.Requests.Pass = false }},
		{"long_missing_point", func(r *report) { r.LongContext = r.LongContext[:6] }},
		{"long_repeat", func(r *report) { r.LongContext[0].Repeat = 1 }},
		{"long_name", func(r *report) { r.LongContext[0].Name = "x" }},
		{"long_prefix", func(r *report) { r.LongContext[0].PromptPrefix = "x" }},
		{"long_suffix", func(r *report) { r.LongContext[0].PromptSuffix = "x" }},
		{"long_maxnew", func(r *report) { r.LongContext[0].MaxNewTokens = 3 }},
		{"long_prompt_tokens", func(r *report) { r.LongContext[0].PromptTokens++ }},
		{"long_image_tokens", func(r *report) { r.LongContext[0].ImageTokens++ }},
		{"long_text_tokens", func(r *report) { r.LongContext[0].TextPromptTokens++ }},
		{"long_chunks", func(r *report) { r.LongContext[0].PrefillChunks++ }},
		{"long_generated", func(r *report) { r.LongContext[0].GeneratedTokens = 1 }},
		{"long_finish", func(r *report) { r.LongContext[0].FinishReason = "stop" }},
		{"long_tokens_len", func(r *report) { r.LongContext[0].Tokens = r.LongContext[0].Tokens[:1] }},
		{"long_token_negative", func(r *report) { r.LongContext[0].Tokens[0] = -1 }},
		{"long_tokens_sha", func(r *report) { r.LongContext[0].TokensSHA256 = strings.Repeat("0", 64) }},
		{"long_init_zero", func(r *report) { r.LongContext[0].EngineInitSeconds = 0 }},
		{"long_prefill_zero", func(r *report) { r.LongContext[0].PrefillDurationMS = 0 }},
		{"long_decode_zero", func(r *report) { r.LongContext[0].DecodeDurationMS = 0 }},
		{"long_wall_zero", func(r *report) { r.LongContext[0].WallSeconds = 0 }},
		{"long_peak_zero", func(r *report) { r.LongContext[0].SampledPeakGPUMemoryMiB = 0 }},
		{"long_peak_over_total", func(r *report) { r.LongContext[0].SampledPeakGPUMemoryMiB = r.Host.GPUTotalMemoryMiB + 1 }},
		{"long_peak_below_idle", func(r *report) { r.LongContext[0].SampledPeakGPUMemoryMiB = r.MemoryGPU.IdleBeforeMiB - 1 }},
		{"long_post_negative", func(r *report) { r.LongContext[0].PostCaseGPUMemoryMiB = -1 }},
		{"long_post_over_total", func(r *report) { r.LongContext[0].PostCaseGPUMemoryMiB = r.Host.GPUTotalMemoryMiB + 1 }},
		{"long_post_not_released", func(r *report) { r.LongContext[0].PostCaseGPUMemoryMiB = r.LongContext[0].SampledPeakGPUMemoryMiB }},
		{"long_pass_false", func(r *report) { r.LongContext[0].Pass = false }},
		{"memory_idle_negative", func(r *report) { r.MemoryGPU.IdleBeforeMiB = -1 }},
		{"memory_idle_over_total", func(r *report) { r.MemoryGPU.IdleBeforeMiB = r.Host.GPUTotalMemoryMiB + 1 }},
		{"memory_cuda_peak_zero", func(r *report) { r.MemoryGPU.InProcessCUDAPeakMiB = 0 }},
		{"memory_cuda_peak_over_total", func(r *report) { r.MemoryGPU.InProcessCUDAPeakMiB = r.Host.GPUTotalMemoryMiB + 1 }},
		{"memory_cuda_peak_below_idle", func(r *report) { r.MemoryGPU.InProcessCUDAPeakMiB = r.MemoryGPU.IdleBeforeMiB - 1 }},
		{"memory_interval", func(r *report) { r.MemoryGPU.SampleIntervalMS = 50 }},
		{"concurrency_supported", func(r *report) { r.Concurrency.Supported = true }},
		{"concurrency_measured", func(r *report) { r.Concurrency.Measured = true }},
		{"concurrency_reason", func(r *report) { r.Concurrency.Reason = "x" }},
		{"cross_validation_false", func(r *report) { r.CrossProvider.ValidationTokensMatch = false }},
		{"cross_validation_inconsistent", func(r *report) { r.CrossProvider.ValidationTokensMatch = !r.CrossProvider.ValidationTokensMatch }},
		{"cross_decode_inconsistent", func(r *report) { r.CrossProvider.DecodeTokensMatch = !r.CrossProvider.DecodeTokensMatch }},
		{"limitations_missing", func(r *report) { r.Limitations = r.Limitations[:6] }},
		{"limitations_empty", func(r *report) { r.Limitations[0] = " " }},
		{"limitations_keyword", func(r *report) { r.Limitations[3] = strings.ReplaceAll(r.Limitations[3], "opMu", "lock") }},
	}
	for _, mu := range mutations {
		t.Run(mu.name, func(t *testing.T) {
			c := cloneReport(t, base)
			mu.edit(c)
			if err := validateReport(c); err == nil {
				t.Fatalf("report mutation %q was accepted", mu.name)
			}
		})
	}
}

func TestReportClosedSchemaAndTrailingJSON(t *testing.T) {
	raw := loadFrozenRaw(t)
	trimmed := strings.TrimSpace(string(raw))
	unknown := []byte(strings.TrimSuffix(trimmed, "}") + `,"unexpected":1}`)
	var rep report
	if err := strictDecode(unknown, &rep); err == nil {
		t.Fatal("unknown top-level field was accepted")
	}
	if err := strictDecode(append(append([]byte{}, raw...), []byte(`{}`)...), &rep); err == nil {
		t.Fatal("trailing JSON was accepted")
	}
	if err := strictDecode([]byte("not json"), &rep); err == nil {
		t.Fatal("invalid JSON was accepted")
	}
}

func TestRunCLIAndExpectedSHAOptions(t *testing.T) {
	if err := run(frozenBenchmarkReportPath, frozenBenchmarkReportSHA, "", ""); err != nil {
		t.Fatalf("valid benchmark report rejected: %v", err)
	}
	if err := run(frozenBenchmarkReportPath, strings.Repeat("0", 64), "", ""); err == nil {
		t.Fatal("wrong -expected-sha256 was accepted")
	}
	if err := run(frozenBenchmarkReportPath, frozenBenchmarkReportSHA, "", sourceManifestSHA256); err == nil {
		t.Fatal("-expected-manifest-sha256 without -manifest was accepted")
	}
	manifestPath := "../../../models/vlm/qwen3-vl-4b-onnx/manifest.json"
	if err := run(frozenBenchmarkReportPath, frozenBenchmarkReportSHA, manifestPath, sourceManifestSHA256); err != nil {
		if _, statErr := os.Stat(manifestPath); statErr == nil {
			t.Fatalf("published manifest binding rejected: %v", err)
		}
	}
	if err := run(frozenBenchmarkReportPath, "", manifestPath, strings.Repeat("0", 64)); err == nil {
		if _, statErr := os.Stat(manifestPath); statErr == nil {
			t.Fatal("wrong manifest expected SHA was accepted")
		}
	}
	if err := run("../out/does-not-exist.json", "", "", ""); err == nil {
		t.Fatal("missing report path was accepted")
	}
	tmp, err := os.CreateTemp(t.TempDir(), "bad-schema-*.json")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := tmp.WriteString(`{"schema":"other"}`); err != nil {
		t.Fatal(err)
	}
	if err := tmp.Close(); err != nil {
		t.Fatal(err)
	}
	if err := run(tmp.Name(), "", "", ""); err == nil {
		t.Fatal("unsupported schema was accepted")
	}
}

const publishedManifestPath = "../../../models/vlm/qwen3-vl-4b-onnx/manifest.json"

func loadPublishedManifest(t *testing.T) *manifestDoc {
	t.Helper()
	raw, err := os.ReadFile(publishedManifestPath)
	if err != nil {
		t.Skipf("published 4B manifest not available: %v", err)
	}
	if got := sha256Hex(raw); got != sourceManifestSHA256 {
		t.Fatalf("published manifest sha256=%s want %s", got, sourceManifestSHA256)
	}
	var m manifestDoc
	if err := json.Unmarshal(raw, &m); err != nil {
		t.Fatalf("parse published manifest: %v", err)
	}
	return &m
}

func TestPublishedManifestBindingAndMutations(t *testing.T) {
	m := loadPublishedManifest(t)
	if err := bindManifest(m); err != nil {
		t.Fatalf("published manifest rejected: %v", err)
	}
	mutations := []struct {
		name string
		edit func(*manifestDoc)
	}{
		{"model_version", func(m *manifestDoc) { m.ModelVersion = "1.0.0" }},
		{"model_family", func(m *manifestDoc) { m.VLM.ModelFamily = "other" }},
		{"model_revision", func(m *manifestDoc) { m.VLM.ModelRevision = "x" }},
		{"weights", func(m *manifestDoc) { m.VLM.WeightsSHA256 = strings.Repeat("0", 64) }},
		{"graph_contract", func(m *manifestDoc) { m.VLM.GraphContractVersion = 2 }},
		{"threshold", func(m *manifestDoc) { m.VLM.Validation.ThresholdVersion = "x" }},
		{"active_variant", func(m *manifestDoc) { m.VLM.Quantization.ActiveVariant = "int4" }},
		{"quant_variant_added", func(m *manifestDoc) { m.VLM.Quantization.Variants["int4"] = struct{}{} }},
		{"graph_variant_added", func(m *manifestDoc) {
			m.VLM.Graphs.Variants["int4"] = manifestGraph{"fp16/vision.onnx", "fp16/embed_tokens.onnx", "int4/decoder.onnx"}
		}},
		{"report34_digest", func(m *manifestDoc) {
			r := m.VLM.Validation.Reports["fp16_L5_e2e"]
			r.SHA256 = strings.Repeat("0", 64)
			m.VLM.Validation.Reports["fp16_L5_e2e"] = r
		}},
		{"report35_digest", func(m *manifestDoc) {
			r := m.VLM.Validation.Reports["fp16_L5_e2e_cuda"]
			r.Bytes++
			m.VLM.Validation.Reports["fp16_L5_e2e_cuda"] = r
		}},
		{"extra_report", func(m *manifestDoc) {
			m.VLM.Validation.Reports["extra"] = manifestReport{SHA256: strings.Repeat("0", 64), Bytes: 1, Pass: true}
		}},
		{"file_count", func(m *manifestDoc) { delete(m.VLM.Files, "config.json") }},
		{"extra_quantized_file", func(m *manifestDoc) {
			m.VLM.Files["int4/decoder.onnx"] = manifestFile{SHA256: strings.Repeat("0", 64), Bytes: 1}
		}},
		{"extra_unexpected_file", func(m *manifestDoc) {
			m.VLM.Files["unexpected.txt"] = manifestFile{SHA256: strings.Repeat("0", 64), Bytes: 1}
		}},
		{"fp16_decoder_sha", func(m *manifestDoc) {
			f := m.VLM.Files["fp16/decoder.onnx"]
			f.SHA256 = strings.Repeat("0", 64)
			m.VLM.Files["fp16/decoder.onnx"] = f
		}},
		{"fp16_decoder_data_sha", func(m *manifestDoc) {
			f := m.VLM.Files["fp16/decoder.onnx.data"]
			f.SHA256 = strings.Repeat("0", 64)
			m.VLM.Files["fp16/decoder.onnx.data"] = f
		}},
	}
	for _, mu := range mutations {
		t.Run(mu.name, func(t *testing.T) {
			var copyDoc manifestDoc
			raw, err := json.Marshal(m)
			if err != nil {
				t.Fatal(err)
			}
			if err := json.Unmarshal(raw, &copyDoc); err != nil {
				t.Fatal(err)
			}
			mu.edit(&copyDoc)
			if err := bindManifest(&copyDoc); err == nil {
				t.Fatalf("manifest mutation %q was accepted", mu.name)
			}
		})
	}
}

func TestPeekSchemaAndStrictDecodeErrors(t *testing.T) {
	if _, err := peekSchema([]byte("not json")); err == nil {
		t.Fatal("invalid JSON schema peek accepted")
	}
	if _, err := peekSchema([]byte(`[]`)); err == nil {
		t.Fatal("non-object JSON schema peek accepted")
	}
	var rep report
	if err := strictDecode([]byte(`{"schema":`), &rep); err == nil {
		t.Fatal("truncated JSON accepted")
	}
	if err := strictDecode([]byte(`{"schema":"x","extra":1}`), &rep); err == nil {
		t.Fatal("unknown field accepted")
	}
	if err := strictDecode([]byte(`{"schema":"x"}{}`), &rep); err == nil {
		t.Fatal("trailing JSON accepted")
	}
}
