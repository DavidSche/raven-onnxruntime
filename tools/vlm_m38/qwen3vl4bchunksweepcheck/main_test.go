package main

import (
	"encoding/json"
	"os"
	"strings"
	"testing"
)

const frozenChunkSweepReportPath = "../out/chunk-sweep-report-fp16.json"
const frozenChunkSweepReportSHA = "84b07c33bb0fd49fe256dbeb0dee61ce38ceaac6ce2d88c1a9a04e25b5fceccd"

func loadFrozenRaw(t *testing.T) []byte {
	t.Helper()
	raw, err := os.ReadFile(frozenChunkSweepReportPath)
	if err != nil {
		t.Fatalf("read frozen chunk sweep report: %v", err)
	}
	if got := sha256Hex(raw); got != frozenChunkSweepReportSHA {
		t.Fatalf("frozen chunk sweep report sha256=%s want %s", got, frozenChunkSweepReportSHA)
	}
	return raw
}

func decodeFrozen(t *testing.T, raw []byte) *report {
	t.Helper()
	var rep report
	if err := strictDecode(raw, &rep); err != nil {
		t.Fatalf("decode frozen chunk sweep report: %v", err)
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

func TestFrozenReportPassesAndSHA(t *testing.T) {
	raw := loadFrozenRaw(t)
	rep := decodeFrozen(t, raw)
	if err := validateReport(rep); err != nil {
		t.Fatalf("frozen chunk sweep report rejected: %v", err)
	}
	if !rep.Pass {
		t.Fatal("frozen report pass=false")
	}
	if len(rep.Cases) != 39 || len(rep.Summaries) != 13 {
		t.Fatalf("cases=%d summaries=%d want 39/13", len(rep.Cases), len(rep.Summaries))
	}
	if rep.Analysis.MaxPromptTokensTested != 8189 || rep.Analysis.RecommendedChunkTokensForLongContext != 256 ||
		rep.Analysis.ProductionDefaultChunkTokens != 1024 || rep.Analysis.ProductionDefaultChanged ||
		rep.Analysis.RootCauseConfirmed || !rep.Analysis.ChunkEffectObserved || !rep.Analysis.TokenParityAcrossChunkSizes {
		t.Fatalf("unexpected analysis block: %+v", rep.Analysis)
	}
	if len(rep.Limitations) != limitationCount {
		t.Fatalf("limitations=%d want %d", len(rep.Limitations), limitationCount)
	}
	if rep.Model.ManifestSHA256 != sourceManifestSHA256 || rep.Model.ManifestModelVersion != expectedManifestVer {
		t.Fatalf("unexpected manifest binding: %+v", rep.Model)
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
		{"config_sweep_chunks", func(r *report) { r.Config.SweepChunkTokens = []int{64, 128, 512, 1024} }},
		{"config_sweep_repeats", func(r *report) { r.Config.SweepRepeats = []int{1000, 2000} }},
		{"config_stability_chunk", func(r *report) { r.Config.StabilityChunkTokens = 512 }},
		{"config_stability_repeats", func(r *report) { r.Config.StabilityRepeats = []int{1000, 1500, 2000, 2500, 3000} }},
		{"config_runs", func(r *report) { r.Config.RunsPerCase = 2 }},
		{"config_maxnew", func(r *report) { r.Config.MaxNewTokens = 3 }},
		{"config_mem_interval", func(r *report) { r.Config.MemoryIntervalMS = 50 }},
		{"config_proc_interval", func(r *report) { r.Config.ProcessSampleIntervalMS = 50 }},
		{"config_settle", func(r *report) { r.Config.PostCaseSettleMS = 100 }},
		{"config_prefix", func(r *report) { r.Config.LongPromptPrefix = "x" }},
		{"config_suffix", func(r *report) { r.Config.LongPromptSuffix = "x" }},
		{"config_frozen_input", func(r *report) { r.Config.FrozenInputTokens = 85 }},
		{"config_frozen_image", func(r *report) { r.Config.FrozenImageTokens = 69 }},
		{"config_repeat_step", func(r *report) { r.Config.RepeatTokenStep = 4 }},
		{"config_prod_default", func(r *report) { r.Config.ProductionDefaultChunkTokens = 256 }},
		{"config_prod_changed", func(r *report) { r.Config.ProductionDefaultChanged = true }},
		{"memory_idle_low", func(r *report) { r.MemoryGPU.IdleBeforeMiB = -1 }},
		{"memory_idle_high", func(r *report) { r.MemoryGPU.IdleBeforeMiB = r.Host.GPUTotalMemoryMiB + 1 }},
		{"memory_interval", func(r *report) { r.MemoryGPU.SampleIntervalMS = 50 }},
		{"memory_settle", func(r *report) { r.MemoryGPU.PostCaseSettleMS = 100 }},
		{"cases_count", func(r *report) { r.Cases = r.Cases[:len(r.Cases)-1] }},
		{"case_name", func(r *report) { r.Cases[0].Name = "x" }},
		{"case_group", func(r *report) { r.Cases[0].Group = "x" }},
		{"case_chunk", func(r *report) { r.Cases[0].ChunkTokens = 256 }},
		{"case_repeat", func(r *report) { r.Cases[0].Repeat = 2000 }},
		{"case_run", func(r *report) { r.Cases[0].Run = 2 }},
		{"case_prompt_prefix", func(r *report) { r.Cases[0].PromptPrefix = "x" }},
		{"case_prompt_suffix", func(r *report) { r.Cases[0].PromptSuffix = "x" }},
		{"case_maxnew", func(r *report) { r.Cases[0].MaxNewTokens = 3 }},
		{"case_prompt_tokens", func(r *report) { r.Cases[0].PromptTokens++ }},
		{"case_image_tokens", func(r *report) { r.Cases[0].ImageTokens++ }},
		{"case_text_tokens", func(r *report) { r.Cases[0].TextPromptTokens++ }},
		{"case_prefill_chunks", func(r *report) { r.Cases[0].PrefillChunks++ }},
		{"case_generated", func(r *report) { r.Cases[0].GeneratedTokens = 3 }},
		{"case_finish", func(r *report) { r.Cases[0].FinishReason = "stop" }},
		{"case_tokens_len", func(r *report) { r.Cases[0].Tokens = r.Cases[0].Tokens[:1] }},
		{"case_token_negative", func(r *report) { r.Cases[0].Tokens[0] = -1 }},
		{"case_tokens_sha", func(r *report) { r.Cases[0].TokensSHA256 = strings.Repeat("0", 64) }},
		{"case_provider", func(r *report) { r.Cases[0].Provider = "cpu" }},
		{"case_strict", func(r *report) { r.Cases[0].StrictEP = false }},
		{"case_cuda", func(r *report) { r.Cases[0].CUDAInitialized = false }},
		{"case_fallback", func(r *report) { r.Cases[0].FallbackReason = "x" }},
		{"case_ort", func(r *report) { r.Cases[0].ORTReportedVersion = "1.31.0" }},
		{"case_graph", func(r *report) { r.Cases[0].GraphContractVersion = "2" }},
		{"case_variant", func(r *report) { r.Cases[0].Variant = "int4" }},
		{"case_dtype", func(r *report) { r.Cases[0].ActivationDType = "float32" }},
		{"case_hash", func(r *report) { r.Cases[0].HashVerifyEnabled = false }},
		{"case_init_zero", func(r *report) { r.Cases[0].EngineInitSeconds = 0 }},
		{"case_init_nan", func(r *report) { r.Cases[0].EngineInitSeconds = 0; r.Cases[0].PrefillDurationMS = 1 }},
		{"case_prefill_zero", func(r *report) { r.Cases[0].PrefillDurationMS = 0 }},
		{"case_decode_zero", func(r *report) { r.Cases[0].DecodeDurationMS = 0 }},
		{"case_wall_zero", func(r *report) { r.Cases[0].WallSeconds = 0 }},
		{"case_ws_bytes", func(r *report) { r.Cases[0].PeakWorkingSetBytes = 0 }},
		{"case_pf_bytes", func(r *report) { r.Cases[0].PeakPagefileBytes = 0 }},
		{"case_faults", func(r *report) { r.Cases[0].PageFaultCount = 0 }},
		{"case_ws_mib_mismatch", func(r *report) { r.Cases[0].PeakWorkingSetMiB += 1 }},
		{"case_pf_mib_mismatch", func(r *report) { r.Cases[0].PeakPagefileMiB += 1 }},
		{"case_peak_gpu_low", func(r *report) { r.Cases[0].SampledPeakGPUMemoryMiB = -1 }},
		{"case_peak_gpu_high", func(r *report) { r.Cases[0].SampledPeakGPUMemoryMiB = r.Host.GPUTotalMemoryMiB + 1 }},
		{"case_peak_gpu_below_idle", func(r *report) { r.Cases[0].SampledPeakGPUMemoryMiB = 1 }},
		{"case_post_gpu_high", func(r *report) { r.Cases[0].PostCaseGPUMemoryMiB = r.Cases[0].SampledPeakGPUMemoryMiB }},
		{"case_post_gpu_negative", func(r *report) { r.Cases[0].PostCaseGPUMemoryMiB = -1 }},
		{"case_pass_false", func(r *report) { r.Cases[0].Pass = false }},
		{"summaries_count", func(r *report) { r.Summaries = r.Summaries[:len(r.Summaries)-1] }},
		{"summary_group", func(r *report) { r.Summaries[0].Group = "x" }},
		{"summary_chunk", func(r *report) { r.Summaries[0].ChunkTokens = 256 }},
		{"summary_repeat", func(r *report) { r.Summaries[0].Repeat = 2000 }},
		{"summary_prompt", func(r *report) { r.Summaries[0].PromptTokens++ }},
		{"summary_chunks", func(r *report) { r.Summaries[0].PrefillChunks++ }},
		{"summary_runs", func(r *report) { r.Summaries[0].Runs = 2 }},
		{"summary_min", func(r *report) { r.Summaries[0].PrefillMSMin += 1 }},
		{"summary_median", func(r *report) { r.Summaries[0].PrefillMSMedian += 1 }},
		{"summary_max", func(r *report) { r.Summaries[0].PrefillMSMax += 1 }},
		{"summary_mean", func(r *report) { r.Summaries[0].PrefillMSMean += 1 }},
		{"summary_jitter", func(r *report) { r.Summaries[0].PrefillMSJitterRatio += 0.1 }},
		{"summary_decode", func(r *report) { r.Summaries[0].DecodeMSMedian += 1 }},
		{"summary_wall", func(r *report) { r.Summaries[0].WallSecondsMedian += 1 }},
		{"summary_gpu_max", func(r *report) { r.Summaries[0].PeakGPUMemoryMiBMax = 1 }},
		{"summary_ws_max", func(r *report) { r.Summaries[0].PeakWorkingSetMiBMax += 1 }},
		{"summary_pf_max", func(r *report) { r.Summaries[0].PeakPagefileMiBMax += 1 }},
		{"summary_faults", func(r *report) { r.Summaries[0].PeakPageFaultCountMax++ }},
		{"summary_tokens_equal", func(r *report) { r.Summaries[0].TokensEqualAll = false }},
		{"summary_tokens", func(r *report) { r.Summaries[0].Tokens = []int{1, 2} }},
		{"summary_tokens_sha", func(r *report) { r.Summaries[0].TokensSHA256 = strings.Repeat("0", 64) }},
		{"summary_pass", func(r *report) { r.Summaries[0].Pass = false }},
		{"analysis_reco", func(r *report) { r.Analysis.RecommendedChunkTokensForLongContext = 512 }},
		{"analysis_prod", func(r *report) { r.Analysis.ProductionDefaultChunkTokens = 256 }},
		{"analysis_prod_changed", func(r *report) { r.Analysis.ProductionDefaultChanged = true }},
		{"analysis_root_cause", func(r *report) { r.Analysis.RootCauseConfirmed = true }},
		{"analysis_chunk_effect_false", func(r *report) { r.Analysis.ChunkEffectObserved = false }},
		{"analysis_max_prompt", func(r *report) { r.Analysis.MaxPromptTokensTested = 8190 }},
		{"analysis_parity_false", func(r *report) { r.Analysis.TokenParityAcrossChunkSizes = false }},
		{"analysis_runs", func(r *report) { r.Analysis.RunsPerCase = 2 }},
		{"limitations_count", func(r *report) { r.Limitations = r.Limitations[:len(r.Limitations)-1] }},
		{"limitations_empty", func(r *report) { r.Limitations[0] = " " }},
		{"limitations_keyword_profiler", func(r *report) {
			for i := range r.Limitations {
				r.Limitations[i] = strings.ReplaceAll(r.Limitations[i], "profiler", "trace")
			}
		}},
		{"parity_token_change_chunk", func(r *report) {
			r.Cases[0].Tokens = []int{785, 2169}
			r.Cases[0].TokensSHA256 = tokensSHA(r.Cases[0].Tokens)
		}},
		{"chunk_effect_no_difference", func(r *report) {
			for i := range r.Summaries {
				if r.Summaries[i].Group == "chunk_sweep" {
					r.Summaries[i].PrefillMSMedian = 100
				}
			}
			r.Analysis.ChunkEffectObserved = false
		}},
	}
	for _, m := range mutations {
		t.Run(m.name, func(t *testing.T) {
			r := cloneReport(t, base)
			m.edit(r)
			if err := validateReport(r); err == nil {
				t.Fatalf("mutation %q was accepted", m.name)
			}
		})
	}
}

func TestStrictDecodeRejectsUnknownAndTrailing(t *testing.T) {
	raw := loadFrozenRaw(t)
	var rep report
	if err := strictDecode(raw, &rep); err != nil {
		t.Fatalf("decode base: %v", err)
	}
	unknown := append([]byte(`{"unknown_field":1,`), raw[1:]...)
	if err := strictDecode(unknown, &rep); err == nil {
		t.Fatal("strictDecode accepted unknown field")
	}
	trailing := append(append([]byte{}, raw...), []byte("\n{}")...)
	if err := strictDecode(trailing, &rep); err == nil {
		t.Fatal("strictDecode accepted trailing JSON")
	}
}

func validManifest() *manifestDoc {
	m := &manifestDoc{ModelVersion: expectedManifestVer}
	v := &m.VLM
	v.ModelFamily = modelFamily
	v.ModelRevision = modelRevision
	v.WeightsSHA256 = weightsSHA256
	v.GraphContractVersion = 3
	v.Validation.ThresholdVersion = thresholdVersion
	v.Quantization.ActiveVariant = "fp16"
	v.Quantization.Variants = map[string]struct{}{"fp16": {}}
	v.Graphs.Variants = map[string]manifestGraph{"fp16": {Vision: "fp16/vision.onnx", Embed: "fp16/embed_tokens.onnx", Decoder: "fp16/decoder.onnx"}}
	v.Validation.Reports = map[string]manifestReport{
		"fp16_L5_e2e":      {SHA256: phase34ReportSHA, Bytes: phase34ReportBytes, Pass: true},
		"fp16_L5_e2e_cuda": {SHA256: phase35ReportSHA, Bytes: phase35ReportBytes, Pass: true},
	}
	v.Files = make(map[string]manifestFile)
	for _, f := range []string{
		"config.json", "tokenizer.json", "tokenizer_config.json", "preprocessor_config.json",
		"processor_config.json", "chat_template.json", "chat_template.jinja", "generation_config.json",
		"fp16/vision.onnx", "fp16/vision.onnx.data", "fp16/embed_tokens.onnx", "fp16/embed_tokens.onnx.data",
		"fp16/decoder.onnx", "fp16/decoder.onnx.data", "export_record_fp16.json",
		"validation-report-fp16-L5-e2e.json", "debug_record_fp16.json",
		"validation-report-fp16-cuda-L5-e2e.json",
	} {
		v.Files[f] = manifestFile{SHA256: strings.Repeat("a", 64), Bytes: 1}
	}
	v.Files["fp16/decoder.onnx"] = manifestFile{SHA256: sourceDecoderSHA, Bytes: sourceDecoderBytes}
	v.Files["fp16/decoder.onnx.data"] = manifestFile{SHA256: sourceDecoderDataSHA, Bytes: sourceDecoderDataLen}
	return m
}

func TestManifestBindingMutations(t *testing.T) {
	if err := bindManifest(validManifest()); err != nil {
		t.Fatalf("valid manifest rejected: %v", err)
	}
	muts := []struct {
		name string
		edit func(*manifestDoc)
	}{
		{"version", func(m *manifestDoc) { m.ModelVersion = "1.0.0" }},
		{"family", func(m *manifestDoc) { m.VLM.ModelFamily = "x" }},
		{"revision", func(m *manifestDoc) { m.VLM.ModelRevision = "x" }},
		{"weights", func(m *manifestDoc) { m.VLM.WeightsSHA256 = strings.Repeat("0", 64) }},
		{"graph_contract", func(m *manifestDoc) { m.VLM.GraphContractVersion = 2 }},
		{"threshold", func(m *manifestDoc) { m.VLM.Validation.ThresholdVersion = "x" }},
		{"active_variant", func(m *manifestDoc) { m.VLM.Quantization.ActiveVariant = "int4" }},
		{"quant_variant_extra", func(m *manifestDoc) { m.VLM.Quantization.Variants["int4"] = struct{}{} }},
		{"quant_variant_missing", func(m *manifestDoc) { delete(m.VLM.Quantization.Variants, "fp16") }},
		{"graph_variant_extra", func(m *manifestDoc) {
			m.VLM.Graphs.Variants["int8"] = m.VLM.Graphs.Variants["fp16"]
		}},
		{"graph_variant_missing", func(m *manifestDoc) { delete(m.VLM.Graphs.Variants, "fp16") }},
		{"graph_vision_path", func(m *manifestDoc) {
			g := m.VLM.Graphs.Variants["fp16"]
			g.Vision = "fp32/vision.onnx"
			m.VLM.Graphs.Variants["fp16"] = g
		}},
		{"graph_embed_path", func(m *manifestDoc) {
			g := m.VLM.Graphs.Variants["fp16"]
			g.Embed = "fp32/embed_tokens.onnx"
			m.VLM.Graphs.Variants["fp16"] = g
		}},
		{"graph_decoder_path", func(m *manifestDoc) {
			g := m.VLM.Graphs.Variants["fp16"]
			g.Decoder = "fp32/decoder.onnx"
			m.VLM.Graphs.Variants["fp16"] = g
		}},
		{"reports_extra", func(m *manifestDoc) {
			m.VLM.Validation.Reports["extra"] = manifestReport{SHA256: strings.Repeat("a", 64), Bytes: 1, Pass: true}
		}},
		{"report34_sha", func(m *manifestDoc) {
			r := m.VLM.Validation.Reports["fp16_L5_e2e"]
			r.SHA256 = strings.Repeat("0", 64)
			m.VLM.Validation.Reports["fp16_L5_e2e"] = r
		}},
		{"report34_bytes", func(m *manifestDoc) {
			r := m.VLM.Validation.Reports["fp16_L5_e2e"]
			r.Bytes++
			m.VLM.Validation.Reports["fp16_L5_e2e"] = r
		}},
		{"report34_pass", func(m *manifestDoc) {
			r := m.VLM.Validation.Reports["fp16_L5_e2e"]
			r.Pass = false
			m.VLM.Validation.Reports["fp16_L5_e2e"] = r
		}},
		{"report35_sha", func(m *manifestDoc) {
			r := m.VLM.Validation.Reports["fp16_L5_e2e_cuda"]
			r.SHA256 = strings.Repeat("0", 64)
			m.VLM.Validation.Reports["fp16_L5_e2e_cuda"] = r
		}},
		{"files_missing", func(m *manifestDoc) { delete(m.VLM.Files, "tokenizer.json") }},
		{"files_extra", func(m *manifestDoc) { m.VLM.Files["extra"] = manifestFile{SHA256: "a", Bytes: 1} }},
		{"files_int4", func(m *manifestDoc) { m.VLM.Files["int4/decoder.onnx"] = manifestFile{SHA256: "a", Bytes: 1} }},
		{"files_int8", func(m *manifestDoc) { m.VLM.Files["int8/decoder.onnx"] = manifestFile{SHA256: "a", Bytes: 1} }},
		{"files_fp32", func(m *manifestDoc) { m.VLM.Files["fp32/decoder.onnx"] = manifestFile{SHA256: "a", Bytes: 1} }},
		{"decoder_sha", func(m *manifestDoc) {
			f := m.VLM.Files["fp16/decoder.onnx"]
			f.SHA256 = strings.Repeat("0", 64)
			m.VLM.Files["fp16/decoder.onnx"] = f
		}},
		{"decoder_bytes", func(m *manifestDoc) {
			f := m.VLM.Files["fp16/decoder.onnx"]
			f.Bytes++
			m.VLM.Files["fp16/decoder.onnx"] = f
		}},
		{"decoder_data_sha", func(m *manifestDoc) {
			f := m.VLM.Files["fp16/decoder.onnx.data"]
			f.SHA256 = strings.Repeat("0", 64)
			m.VLM.Files["fp16/decoder.onnx.data"] = f
		}},
		{"decoder_data_bytes", func(m *manifestDoc) {
			f := m.VLM.Files["fp16/decoder.onnx.data"]
			f.Bytes++
			m.VLM.Files["fp16/decoder.onnx.data"] = f
		}},
	}
	for _, mut := range muts {
		t.Run(mut.name, func(t *testing.T) {
			m := validManifest()
			mut.edit(m)
			if err := bindManifest(m); err == nil {
				t.Fatalf("manifest mutation %q accepted", mut.name)
			}
		})
	}
}

func TestChunkEffectAndParityHelpers(t *testing.T) {
	if chunkEffectObserved([]caseSummary{{Group: "chunk_sweep", Repeat: 2000, PrefillMSMedian: 100}}) {
		t.Fatal("incomplete summary set must not confirm chunk effect")
	}
	summaries := []caseSummary{
		{Group: "chunk_sweep", Repeat: 2000, PrefillMSMedian: 100},
		{Group: "chunk_sweep", Repeat: 2000, PrefillMSMedian: 301},
		{Group: "chunk_sweep", Repeat: 2000, PrefillMSMedian: 200},
		{Group: "chunk_sweep", Repeat: 2000, PrefillMSMedian: 150},
	}
	if !chunkEffectObserved(summaries) {
		t.Fatal("max median > 3x min median must confirm chunk effect")
	}
	summaries[1].PrefillMSMedian = 300
	if chunkEffectObserved(summaries) {
		t.Fatal("max median == 3x min median must not confirm chunk effect")
	}
	if !tokenParityByRepeat([]chunkCase{{Repeat: 10, Tokens: []int{1, 2}}, {Repeat: 10, Tokens: []int{1, 2}}, {Repeat: 20, Tokens: []int{3, 4}}}) {
		t.Fatal("identical tokens per repeat must pass parity")
	}
	if tokenParityByRepeat([]chunkCase{{Repeat: 10, Tokens: []int{1, 2}}, {Repeat: 10, Tokens: []int{1, 3}}}) {
		t.Fatal("different tokens at same repeat must fail parity")
	}
}
