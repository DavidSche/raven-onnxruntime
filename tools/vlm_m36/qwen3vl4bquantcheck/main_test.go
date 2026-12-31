package main

import (
	"encoding/json"
	"os"
	"strings"
	"testing"
)

const frozenLogitsReportPath = "../out/logits-report-int4.json"
const frozenLogitsReportSHA = "5b4dc8a0e6c2782c8fa369b4711be2e3b9b9645067c2c4bc9c40c32169426fdd"

func loadLogitsRaw(t *testing.T) []byte {
	t.Helper()
	raw, err := os.ReadFile(frozenLogitsReportPath)
	if err != nil {
		t.Fatalf("read frozen logits report: %v", err)
	}
	if got := sha256Hex(raw); got != frozenLogitsReportSHA {
		t.Fatalf("frozen logits report sha256=%s want %s", got, frozenLogitsReportSHA)
	}
	return raw
}

func decodeLogits(t *testing.T, raw []byte) *logitsReport {
	t.Helper()
	var rep logitsReport
	if err := strictDecode(raw, &rep); err != nil {
		t.Fatalf("decode frozen logits report: %v", err)
	}
	return &rep
}

func TestFrozenLogitsReportPassesAndSHA(t *testing.T) {
	raw := loadLogitsRaw(t)
	rep := decodeLogits(t, raw)
	if err := validateLogits(rep); err != nil {
		t.Fatalf("frozen logits report rejected: %v", err)
	}
	if rep.CandidateVariant != "int4" || rep.Summary.TotalForwardPasses != 12 || rep.Summary.Top1MatchCount != 8 {
		t.Fatalf("unexpected frozen logits summary: variant=%s summary=%+v", rep.CandidateVariant, rep.Summary)
	}
	if rep.Summary.HiddenMaxAbs <= 0 || rep.AdoptionStatus != "evaluated_not_published" {
		t.Fatalf("frozen logits report must remain an unpublished numerical probe")
	}
}

func TestLogitsReportMutationsRejected(t *testing.T) {
	raw := loadLogitsRaw(t)
	mutations := []struct {
		name string
		edit func(*logitsReport)
	}{
		{"schema", func(r *logitsReport) { r.Schema = "x" }},
		{"report_type", func(r *logitsReport) { r.ReportType = "x" }},
		{"method", func(r *logitsReport) { r.Method = "x" }},
		{"generated_at", func(r *logitsReport) { r.GeneratedAt = "not-a-time" }},
		{"source_manifest_sha", func(r *logitsReport) { r.SourceManifestSHA256 = strings.Repeat("a", 64) }},
		{"source_manifest_bytes", func(r *logitsReport) { r.SourceManifestBytes++ }},
		{"candidate_variant", func(r *logitsReport) { r.CandidateVariant = "int8" }},
		{"candidate_manifest_sha_malformed", func(r *logitsReport) { r.CandidateManifestSHA256 = "abc" }},
		{"candidate_manifest_sha_wrong", func(r *logitsReport) { r.CandidateManifestSHA256 = int8CandidateManifestSHA }},
		{"candidate_manifest_bytes_zero", func(r *logitsReport) { r.CandidateManifestBytes = 0 }},
		{"candidate_manifest_bytes_wrong", func(r *logitsReport) { r.CandidateManifestBytes = int8CandidateManifestLen }},
		{"quant_mode_mismatch", func(r *logitsReport) { r.QuantizationMode = "int8-dynamic" }},
		{"quant_algorithm_empty", func(r *logitsReport) { r.QuantizationAlgorithm = "" }},
		{"excluded_nodes", func(r *logitsReport) { r.CandidateNodesExcluded = []string{"MatMul_03784"} }},
		{"adoption_status", func(r *logitsReport) { r.AdoptionStatus = "published" }},
		{"limitations_short", func(r *logitsReport) { r.Limitations = r.Limitations[:3] }},
		{"limitations_missing_cpu_disclosure", func(r *logitsReport) {
			for i := range r.Limitations {
				if strings.Contains(strings.ToLower(r.Limitations[i]), "cpuexecutionprovider") {
					r.Limitations[i] = "CPU details omitted"
				}
			}
		}},
		{"ort_version", func(r *logitsReport) { r.ORT.PythonORTVersion = "1.31.0" }},
		{"ort_providers", func(r *logitsReport) { r.ORT.Providers = []string{"CPUExecutionProvider"} }},
		{"ort_threads", func(r *logitsReport) { r.ORT.IntraOpThreads = 4 }},
		{"fp16_load_seconds", func(r *logitsReport) { r.FP16DecoderLoadSeconds = 0 }},
		{"candidate_load_seconds", func(r *logitsReport) { r.CandidateDecoderLoadSecs = -1 }},
		{"artifact_vision_bytes", func(r *logitsReport) { r.Artifacts.Vision.Bytes++ }},
		{"artifact_vision_sha", func(r *logitsReport) { r.Artifacts.Vision.SHA256 = strings.Repeat("0", 64) }},
		{"artifact_embed_sha", func(r *logitsReport) { r.Artifacts.EmbedTokens.SHA256 = strings.Repeat("0", 64) }},
		{"artifact_fp16_decoder_sha", func(r *logitsReport) { r.Artifacts.FP16Decoder.SHA256 = strings.Repeat("0", 64) }},
		{"artifact_candidate_decoder_data_sha", func(r *logitsReport) {
			r.Artifacts.CandidateDecoder.DataSHA256 = strings.Repeat("0", 64)
		}},
		{"artifact_candidate_path_suffix", func(r *logitsReport) {
			r.Artifacts.CandidateDecoder.Path = "somewhere/fp16/decoder.onnx"
		}},
		{"fixture_count", func(r *logitsReport) { r.Fixtures = r.Fixtures[:2] }},
		{"fixture_name", func(r *logitsReport) { r.Fixtures[0].Name = "other" }},
		{"fixture_raw_hash", func(r *logitsReport) { r.Fixtures[0].ImageRawRGBSHA256 = strings.Repeat("0", 64) }},
		{"fixture_pixel_values_sha", func(r *logitsReport) { r.Fixtures[1].PixelValuesSHA256 = strings.Repeat("0", 64) }},
		{"fixture_pixel_shape", func(r *logitsReport) { r.Fixtures[0].PixelValuesShape = []int{280, 1537} }},
		{"fixture_grid", func(r *logitsReport) { r.Fixtures[0].ImageGridTHW = [][]int{{1, 14, 21}} }},
		{"fixture_rope_delta", func(r *logitsReport) { r.Fixtures[0].RopeDeltas = []float64{-59} }},
		{"fixture_max_position", func(r *logitsReport) { r.Fixtures[0].PromptMaxPosition++ }},
		{"fixture_reference_horizon", func(r *logitsReport) { r.Fixtures[0].ReferenceGreedyTokens = r.Fixtures[0].ReferenceGreedyTokens[:3] }},
		{"fixture_candidate_horizon", func(r *logitsReport) {
			r.Fixtures[0].CandidateArgmaxTokensOnReferencePrefix = r.Fixtures[0].CandidateArgmaxTokensOnReferencePrefix[:3]
		}},
		{"fixture_step_count", func(r *logitsReport) { r.Fixtures[0].Steps = r.Fixtures[0].Steps[:3] }},
		{"step_phase", func(r *logitsReport) { r.Fixtures[0].Steps[1].Phase = "prefill" }},
		{"step_prefill_input_token", func(r *logitsReport) { v := 1; r.Fixtures[0].Steps[0].InputToken = &v }},
		{"step_decode_input_token_nil", func(r *logitsReport) { r.Fixtures[0].Steps[1].InputToken = nil }},
		{"step_decode_input_token_wrong", func(r *logitsReport) { v := 1; r.Fixtures[0].Steps[1].InputToken = &v }},
		{"step_reference_argmax", func(r *logitsReport) { r.Fixtures[0].Steps[0].ReferenceArgmaxToken++ }},
		{"step_candidate_argmax", func(r *logitsReport) {
			r.Fixtures[0].Steps[2].CandidateArgmaxToken++
			r.Fixtures[0].CandidateArgmaxTokensOnReferencePrefix[2]++
		}},
		{"step_logits_length", func(r *logitsReport) { r.Fixtures[0].Steps[0].Logits.Length = 151935 }},
		{"step_logits_cosine_range", func(r *logitsReport) { r.Fixtures[0].Steps[0].Logits.Cosine = 1.1 }},
		{"step_logits_top1_match_inconsistent", func(r *logitsReport) {
			r.Fixtures[0].Steps[0].Logits.Top1Match = false
		}},
		{"step_logits_top1_got_does_not_match_argmax", func(r *logitsReport) {
			r.Fixtures[0].Steps[0].Logits.Top1Got++
		}},
		{"step_hidden_length", func(r *logitsReport) { r.Fixtures[0].Steps[0].Hidden.Length = 2559 }},
		{"step_hidden_top1_out_of_range", func(r *logitsReport) {
			r.Fixtures[0].Steps[0].Hidden.Top1Ref = 2560
			r.Fixtures[0].Steps[0].Hidden.Top1Got = 2560
			r.Fixtures[0].Steps[0].Hidden.Top1Match = true
		}},
		{"step_nonpositive_seconds", func(r *logitsReport) { r.Fixtures[0].Steps[0].CandidateRunSeconds = 0 }},
		{"summary_total_passes", func(r *logitsReport) { r.Summary.TotalForwardPasses = 11 }},
		{"summary_top1_count", func(r *logitsReport) { r.Summary.Top1MatchCount = 9 }},
		{"summary_top1_agreement", func(r *logitsReport) { r.Summary.Top1Agreement = 0.7 }},
		{"summary_logits_max", func(r *logitsReport) { r.Summary.LogitsMaxAbs += 0.1 }},
		{"summary_logits_mean", func(r *logitsReport) { r.Summary.LogitsMeanAbs += 0.1 }},
		{"summary_logits_min_cosine", func(r *logitsReport) { r.Summary.LogitsMinCosine += 0.01 }},
		{"summary_logits_min_overlap", func(r *logitsReport) { r.Summary.LogitsMinTop5Overlap += 0.01 }},
		{"summary_hidden_max", func(r *logitsReport) { r.Summary.HiddenMaxAbs += 1 }},
		{"summary_hidden_mean", func(r *logitsReport) { r.Summary.HiddenMeanAbs += 0.1 }},
		{"summary_hidden_min_cosine", func(r *logitsReport) { r.Summary.HiddenMinCosine += 0.01 }},
	}
	for _, m := range mutations {
		t.Run(m.name, func(t *testing.T) {
			rep := decodeLogits(t, raw)
			m.edit(rep)
			if err := validateLogits(rep); err == nil {
				t.Fatalf("mutation %q was accepted", m.name)
			}
		})
	}
}

func TestLogitsReportClosedSchemaAndTrailingJSON(t *testing.T) {
	raw := loadLogitsRaw(t)
	withUnknown := strings.Replace(string(raw), `"schema":`, `"unknown_field":1,"schema":`, 1)
	var rep logitsReport
	if err := strictDecode([]byte(withUnknown), &rep); err == nil {
		t.Fatal("unknown field was accepted")
	}
	rep = logitsReport{}
	if err := strictDecode(append(append([]byte{}, raw...), []byte("\n{}")...), &rep); err == nil {
		t.Fatal("trailing JSON object was accepted")
	}
}

func loadPublishedManifest(t *testing.T) *manifestDoc {
	t.Helper()
	path := "../../../models/vlm/qwen3-vl-4b-onnx/manifest.json"
	raw, err := os.ReadFile(path)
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
	if err := bindManifest(m, "int4"); err != nil {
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
		{"quant_variant_added", func(m *manifestDoc) {
			m.VLM.Quantization.Variants["int4"] = struct{}{}
		}},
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
			m.VLM.Validation.Reports["int4_probe"] = manifestReport{SHA256: strings.Repeat("0", 64), Bytes: 1, Pass: true}
		}},
		{"file_count", func(m *manifestDoc) { delete(m.VLM.Files, "config.json") }},
		{"extra_quantized_file", func(m *manifestDoc) {
			m.VLM.Files["int4/decoder.onnx"] = manifestFile{SHA256: int4CandidateSHA, Bytes: int4CandidateBytes}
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
			if err := bindManifest(&copyDoc, "int4"); err == nil {
				t.Fatalf("manifest mutation %q was accepted", mu.name)
			}
		})
	}
}

const frozenRuntimeReportPath = "../out/runtime-report-int4.json"
const frozenRuntimeReportSHA = "22c3666b1da4a4dc63dac4346e7110b0a3e1fcaf07e44d016e64d8ddc3267b5a"

func loadRuntimeRaw(t *testing.T) []byte {
	t.Helper()
	raw, err := os.ReadFile(frozenRuntimeReportPath)
	if err != nil {
		t.Fatalf("read frozen runtime report: %v", err)
	}
	if got := sha256Hex(raw); got != frozenRuntimeReportSHA {
		t.Fatalf("frozen runtime report sha256=%s want %s", got, frozenRuntimeReportSHA)
	}
	return raw
}

func decodeRuntime(t *testing.T, raw []byte) *runtimeReport {
	t.Helper()
	var rep runtimeReport
	if err := strictDecode(raw, &rep); err != nil {
		t.Fatalf("decode frozen runtime report: %v", err)
	}
	return &rep
}

func TestFrozenRuntimeReportPassesAndSHA(t *testing.T) {
	raw := loadRuntimeRaw(t)
	rep := decodeRuntime(t, raw)
	if err := validateRuntime(rep); err != nil {
		t.Fatalf("frozen runtime report rejected: %v", err)
	}
	if rep.CandidateVariant != "int4" || rep.Adopted || rep.CandidatePublished {
		t.Fatalf("frozen runtime report must remain unpublished/unadopted int4 evidence")
	}
	if rep.Baseline["cpu"].Status != "passed" || rep.Candidate["cuda"].Status != "passed" {
		t.Fatalf("unexpected frozen runtime provider statuses")
	}
}

func TestRuntimeReportMutationsRejected(t *testing.T) {
	raw := loadRuntimeRaw(t)
	mutations := []struct {
		name string
		edit func(*runtimeReport)
	}{
		{"schema", func(r *runtimeReport) { r.Schema = "x" }},
		{"report_type", func(r *runtimeReport) { r.ReportType = "x" }},
		{"method", func(r *runtimeReport) { r.Method = "x" }},
		{"generated_at", func(r *runtimeReport) { r.GeneratedAt = "x" }},
		{"source_manifest_sha", func(r *runtimeReport) { r.SourceManifestSHA256 = strings.Repeat("0", 64) }},
		{"source_manifest_bytes", func(r *runtimeReport) { r.SourceManifestBytes++ }},
		{"model_family", func(r *runtimeReport) { r.ModelFamily = "other" }},
		{"model_revision", func(r *runtimeReport) { r.ModelRevision = "x" }},
		{"weights_sha", func(r *runtimeReport) { r.WeightsSHA256 = strings.Repeat("0", 64) }},
		{"graph_contract", func(r *runtimeReport) { r.GraphContractVersion = "2" }},
		{"threshold_version", func(r *runtimeReport) { r.ThresholdVersion = "x" }},
		{"candidate_variant", func(r *runtimeReport) { r.CandidateVariant = "int8" }},
		{"candidate_manifest_sha", func(r *runtimeReport) { r.CandidateManifestSHA256 = strings.Repeat("0", 64) }},
		{"candidate_manifest_bytes", func(r *runtimeReport) { r.CandidateManifestBytes++ }},
		{"candidate_evaluation_only_false", func(r *runtimeReport) { r.CandidateEvaluationOnly = false }},
		{"candidate_published_true", func(r *runtimeReport) { r.CandidatePublished = true }},
		{"adopted_true", func(r *runtimeReport) { r.Adopted = true }},
		{"adoption_status", func(r *runtimeReport) { r.AdoptionStatus = "published" }},
		{"quant_mode", func(r *runtimeReport) { r.Quantization.Mode = "int8-dynamic" }},
		{"quant_algorithm", func(r *runtimeReport) { r.Quantization.Algorithm = "" }},
		{"quant_excluded", func(r *runtimeReport) { r.Quantization.NodesExcluded = []string{"MatMul_03783", "MatMul_x"} }},
		{"quant_bits_nil", func(r *runtimeReport) { r.Quantization.Bits = nil }},
		{"quant_bits_8", func(r *runtimeReport) { v := 8; r.Quantization.Bits = &v }},
		{"quant_block_size", func(r *runtimeReport) { v := 256; r.Quantization.BlockSize = &v }},
		{"quant_symmetric_false", func(r *runtimeReport) { v := false; r.Quantization.Symmetric = &v }},
		{"quant_source_sha", func(r *runtimeReport) { r.Quantization.SourceDecoder.SHA256 = strings.Repeat("0", 64) }},
		{"quant_source_data_sha", func(r *runtimeReport) { r.Quantization.SourceDecoder.DataSHA256 = strings.Repeat("0", 64) }},
		{"quant_source_bytes", func(r *runtimeReport) { r.Quantization.SourceDecoder.Bytes++ }},
		{"quant_candidate_sha", func(r *runtimeReport) { r.Quantization.Candidate.SHA256 = strings.Repeat("0", 64) }},
		{"quant_candidate_data_sha", func(r *runtimeReport) { r.Quantization.Candidate.DataSHA256 = strings.Repeat("0", 64) }},
		{"quant_candidate_data_bytes", func(r *runtimeReport) { r.Quantization.Candidate.DataBytes++ }},
		{"frozen_canonical_tokens", func(r *runtimeReport) { r.FrozenCanonicalTokens = []int{1986, 2168, 7952, 1} }},
		{"limitations_short", func(r *runtimeReport) { r.Limitations = r.Limitations[:5] }},
		{"limitations_missing_disclosure", func(r *runtimeReport) {
			for i := range r.Limitations {
				r.Limitations[i] = "generic limitation"
			}
		}},
		{"fixtures_short", func(r *runtimeReport) { r.Fixtures = r.Fixtures[:4] }},
		{"fixture_name", func(r *runtimeReport) { r.Fixtures[1].Name = "x" }},
		{"fixture_kind", func(r *runtimeReport) { r.Fixtures[1].Kind = "x" }},
		{"fixture_seed", func(r *runtimeReport) { r.Fixtures[1].Seed++ }},
		{"fixture_width", func(r *runtimeReport) { r.Fixtures[1].Width++ }},
		{"fixture_prompt", func(r *runtimeReport) { r.Fixtures[1].Prompt = "x" }},
		{"fixture_max_new", func(r *runtimeReport) { r.Fixtures[1].MaxNew = 3 }},
		{"fixture_raw_hash_malformed", func(r *runtimeReport) { r.Fixtures[1].RawRGBSHA = "abc" }},
		{"fixture_png_hash_duplicate", func(r *runtimeReport) { r.Fixtures[1].PNGSHA = r.Fixtures[0].PNGSHA }},
		{"canonical_raw_hash", func(r *runtimeReport) { r.Fixtures[0].RawRGBSHA = strings.Repeat("0", 64) }},
		{"canonical_png_hash", func(r *runtimeReport) { r.Fixtures[0].PNGSHA = strings.Repeat("0", 64) }},
		{"canonical_frozen_tokens", func(r *runtimeReport) { r.Fixtures[0].Frozen = []int{1, 2, 3} }},
		{"extra_fixture_frozen_tokens", func(r *runtimeReport) { r.Fixtures[1].Frozen = []int{1} }},
		{"baseline_missing_cpu", func(r *runtimeReport) { delete(r.Baseline, "cpu") }},
		{"candidate_missing_cuda", func(r *runtimeReport) { delete(r.Candidate, "cuda") }},
		{"baseline_outcome_provider", func(r *runtimeReport) { r.Baseline["cpu"].Provider = "cuda" }},
		{"baseline_outcome_policy", func(r *runtimeReport) { r.Baseline["cpu"].Policy = "require_gpu" }},
		{"outcome_status_invalid", func(r *runtimeReport) { r.Candidate["cpu"].Status = "weird" }},
		{"baseline_status_failed", func(r *runtimeReport) { r.Baseline["cpu"].Status = "load_failed" }},
		{"passed_with_error", func(r *runtimeReport) { r.Candidate["cpu"].Error = "something" }},
		{"passed_missing_execution", func(r *runtimeReport) { r.Candidate["cpu"].Execution = nil }},
		{"passed_missing_cases", func(r *runtimeReport) { r.Candidate["cpu"].Cases = nil }},
		{"passed_missing_benchmark", func(r *runtimeReport) { r.Candidate["cpu"].Benchmark = nil }},
		{"failed_with_benchmark", func(r *runtimeReport) {
			r.Candidate["cpu"].Status = "run_failed"
			r.Candidate["cpu"].Error = "x"
		}},
		{"failed_without_error", func(r *runtimeReport) {
			r.Candidate["cpu"].Status = "load_failed"
			r.Candidate["cpu"].Error = ""
		}},
		{"baseline_has_comparisons", func(r *runtimeReport) {
			r.Baseline["cpu"].Comparisons = append([]runtimeComparison{}, r.Candidate["cpu"].Comparisons...)
		}},
		{"execution_policy", func(r *runtimeReport) { r.Baseline["cpu"].Execution.Policy = "require_gpu" }},
		{"execution_provider", func(r *runtimeReport) { r.Baseline["cpu"].Execution.Provider = "cuda" }},
		{"execution_ort_version", func(r *runtimeReport) { r.Baseline["cpu"].Execution.ORTReportedVersion = "1.31.0" }},
		{"execution_hash_verify", func(r *runtimeReport) { r.Baseline["cpu"].Execution.HashVerifyEnabled = false }},
		{"execution_variant", func(r *runtimeReport) { r.Candidate["cpu"].Execution.Variant = "fp16" }},
		{"execution_activation_dtype", func(r *runtimeReport) { r.Candidate["cpu"].Execution.ActivationDType = "float32" }},
		{"execution_graph_contract", func(r *runtimeReport) { r.Candidate["cpu"].Execution.GraphContractVersion = "2" }},
		{"execution_artifact_id", func(r *runtimeReport) {
			r.Candidate["cpu"].Execution.ModelArtifactID = "qwen3-vl@x#manifest-sha256:" + strings.Repeat("0", 64)
		}},
		{"execution_session_init_zero", func(r *runtimeReport) { r.Candidate["cpu"].Execution.SessionInitSeconds = 0 }},
		{"cuda_not_initialized", func(r *runtimeReport) { r.Candidate["cuda"].Execution.CUDAInitialized = false }},
		{"cuda_not_strict", func(r *runtimeReport) { r.Candidate["cuda"].Execution.StrictEP = false }},
		{"cuda_vision_cpu", func(r *runtimeReport) { r.Candidate["cuda"].Execution.VisionProvider = "cpu" }},
		{"cuda_decoder_cpu", func(r *runtimeReport) { r.Candidate["cuda"].Execution.DecoderProvider = "cpu" }},
		{"cuda_embed_cuda", func(r *runtimeReport) { r.Candidate["cuda"].Execution.EmbedProvider = "cuda" }},
		{"cpu_cuda_initialized", func(r *runtimeReport) { r.Baseline["cpu"].Execution.CUDAInitialized = true }},
		{"cpu_strict_ep", func(r *runtimeReport) { r.Baseline["cpu"].Execution.StrictEP = true }},
		{"cpu_vision_cuda", func(r *runtimeReport) { r.Baseline["cpu"].Execution.VisionProvider = "cuda" }},
		{"cases_count", func(r *runtimeReport) { r.Candidate["cpu"].Cases = r.Candidate["cpu"].Cases[:4] }},
		{"case_name", func(r *runtimeReport) { r.Candidate["cpu"].Cases[1].Name = "x" }},
		{"case_max_new", func(r *runtimeReport) { r.Candidate["cpu"].Cases[1].MaxNewTokens = 3 }},
		{"case_tokens_empty", func(r *runtimeReport) {
			r.Candidate["cpu"].Cases[0].Tokens = nil
			r.Candidate["cpu"].Cases[0].GeneratedTokens = 0
		}},
		{"case_tokens_too_long", func(r *runtimeReport) {
			r.Candidate["cpu"].Cases[1].Tokens = append(r.Candidate["cpu"].Cases[1].Tokens, 1, 2)
			r.Candidate["cpu"].Cases[1].GeneratedTokens = len(r.Candidate["cpu"].Cases[1].Tokens)
		}},
		{"case_generated_mismatch", func(r *runtimeReport) { r.Candidate["cpu"].Cases[0].GeneratedTokens++ }},
		{"case_prompt_tokens_zero", func(r *runtimeReport) { r.Candidate["cpu"].Cases[0].PromptTokens = 0 }},
		{"case_image_tokens", func(r *runtimeReport) { r.Candidate["cpu"].Cases[0].ImageTokens = 69 }},
		{"case_prefill_chunks", func(r *runtimeReport) { r.Candidate["cpu"].Cases[0].PrefillChunks = 2 }},
		{"case_finish_reason_empty", func(r *runtimeReport) { r.Candidate["cpu"].Cases[1].FinishReason = "" }},
		{"canonical_prompt_tokens", func(r *runtimeReport) { r.Baseline["cpu"].Cases[0].PromptTokens = 87 }},
		{"canonical_baseline_tokens", func(r *runtimeReport) { r.Baseline["cpu"].Cases[0].Tokens = []int{1986, 2168, 374} }},
		{"case_timing_zero", func(r *runtimeReport) { r.Candidate["cpu"].Cases[0].WallSeconds = 0 }},
		{"comparisons_count", func(r *runtimeReport) { r.Candidate["cpu"].Comparisons = r.Candidate["cpu"].Comparisons[:4] }},
		{"comparison_name", func(r *runtimeReport) { r.Candidate["cpu"].Comparisons[0].Name = "x" }},
		{"comparison_baseline_tokens", func(r *runtimeReport) {
			r.Candidate["cpu"].Comparisons[0].BaselineTokens = []int{1, 2, 3}
		}},
		{"comparison_candidate_tokens", func(r *runtimeReport) {
			r.Candidate["cpu"].Comparisons[0].CandidateTokens = []int{1, 2, 3}
		}},
		{"comparison_exact", func(r *runtimeReport) { r.Candidate["cpu"].Comparisons[2].ExactMatch = false }},
		{"comparison_prefix", func(r *runtimeReport) { r.Candidate["cpu"].Comparisons[0].MatchedPrefixTokens++ }},
		{"comparison_mismatch", func(r *runtimeReport) { r.Candidate["cpu"].Comparisons[0].FirstMismatchIndex++ }},
		{"comparison_canonical_frozen_nil", func(r *runtimeReport) {
			r.Candidate["cpu"].Comparisons[0].MatchesFrozenTokens = nil
		}},
		{"comparison_canonical_frozen_wrong", func(r *runtimeReport) {
			v := true
			r.Candidate["cpu"].Comparisons[0].MatchesFrozenTokens = &v
		}},
		{"comparison_noncanonical_frozen_set", func(r *runtimeReport) {
			v := true
			r.Candidate["cpu"].Comparisons[1].MatchesFrozenTokens = &v
		}},
		{"benchmark_repeat_low", func(r *runtimeReport) {
			r.Baseline["cpu"].Benchmark.Repeat = 1
		}},
		{"benchmark_runs_count", func(r *runtimeReport) {
			r.Baseline["cpu"].Benchmark.Runs = r.Baseline["cpu"].Benchmark.Runs[:2]
			r.Baseline["cpu"].Benchmark.Repeat = 2
		}},
		{"benchmark_run_tokens", func(r *runtimeReport) {
			r.Baseline["cpu"].Benchmark.Runs[0].Tokens = []int{1, 2, 3}
		}},
		{"benchmark_run_timing_zero", func(r *runtimeReport) {
			r.Candidate["cuda"].Benchmark.Runs[0].DecodeDurationMS = 0
		}},
		{"benchmark_median_wall", func(r *runtimeReport) {
			r.Candidate["cuda"].Benchmark.MedianWallSeconds += 0.01
		}},
		{"benchmark_median_prefill", func(r *runtimeReport) {
			r.Candidate["cuda"].Benchmark.MedianPrefillDurationMS += 0.01
		}},
		{"benchmark_median_decode", func(r *runtimeReport) {
			r.Candidate["cuda"].Benchmark.MedianDecodeDurationMS += 0.01
		}},
	}
	for _, m := range mutations {
		t.Run(m.name, func(t *testing.T) {
			rep := decodeRuntime(t, raw)
			m.edit(rep)
			if err := validateRuntime(rep); err == nil {
				t.Fatalf("mutation %q was accepted", m.name)
			}
		})
	}
}

func TestRuntimeReportClosedSchemaAndTrailingJSON(t *testing.T) {
	raw := loadRuntimeRaw(t)
	withUnknown := strings.Replace(string(raw), `"schema":`, `"unknown_field":1,"schema":`, 1)
	var rep runtimeReport
	if err := strictDecode([]byte(withUnknown), &rep); err == nil {
		t.Fatal("unknown field was accepted")
	}
	rep = runtimeReport{}
	if err := strictDecode(append(append([]byte{}, raw...), []byte("\n{}")...), &rep); err == nil {
		t.Fatal("trailing JSON object was accepted")
	}
}

const frozenRuntimeInt8Path = "../out/runtime-report-int8.json"
const frozenRuntimeInt8SHA = "475da335047678525409d62ea0c2e395510ee494ea77ecedb88b0b143f624f84"

func loadRuntimeInt8Raw(t *testing.T) []byte {
	t.Helper()
	raw, err := os.ReadFile(frozenRuntimeInt8Path)
	if err != nil {
		t.Fatalf("read frozen int8 runtime report: %v", err)
	}
	if got := sha256Hex(raw); got != frozenRuntimeInt8SHA {
		t.Fatalf("frozen int8 runtime report sha256=%s want %s", got, frozenRuntimeInt8SHA)
	}
	return raw
}

func TestFrozenRuntimeInt8ReportPassesAndSHA(t *testing.T) {
	raw := loadRuntimeInt8Raw(t)
	rep := decodeRuntime(t, raw)
	if err := validateRuntime(rep); err != nil {
		t.Fatalf("frozen int8 runtime report rejected: %v", err)
	}
	if rep.CandidateVariant != "int8" || rep.CandidateManifestSHA256 != int8CandidateManifestSHA || rep.Adopted || rep.CandidatePublished {
		t.Fatalf("frozen int8 runtime report identity/publication mismatch")
	}
	if rep.Baseline["cpu"].Status != "passed" || rep.Baseline["cuda"].Status != "passed" || rep.Candidate["cpu"].Status != "passed" {
		t.Fatalf("unexpected int8 provider statuses")
	}
	cuda := rep.Candidate["cuda"]
	if cuda.Status != "load_failed" || !strings.Contains(cuda.Error, "DynamicQuantizeLinear") {
		t.Fatalf("int8 candidate CUDA must be honestly recorded as strict-EP load_failed: %+v", cuda)
	}
	if rep.Quantization.Bits != nil || rep.Quantization.BlockSize != nil || rep.Quantization.Symmetric != nil {
		t.Fatalf("int8 runtime report must not carry int4 quantization parameters")
	}
}

func TestRuntimeInt8ReportMutationsRejected(t *testing.T) {
	raw := loadRuntimeInt8Raw(t)
	mutations := []struct {
		name string
		edit func(*runtimeReport)
	}{
		{"mode_int4", func(r *runtimeReport) { r.Quantization.Mode = "int4-decoder" }},
		{"bits_set", func(r *runtimeReport) { v := 4; r.Quantization.Bits = &v }},
		{"block_set", func(r *runtimeReport) { v := 128; r.Quantization.BlockSize = &v }},
		{"symmetric_set", func(r *runtimeReport) { v := true; r.Quantization.Symmetric = &v }},
		{"manifest_sha", func(r *runtimeReport) { r.CandidateManifestSHA256 = int4CandidateManifestSHA }},
		{"manifest_bytes", func(r *runtimeReport) { r.CandidateManifestBytes = int4CandidateManifestLen }},
		{"candidate_decoder_sha", func(r *runtimeReport) { r.Quantization.Candidate.SHA256 = int4CandidateSHA }},
		{"candidate_decoder_data_sha", func(r *runtimeReport) { r.Quantization.Candidate.DataSHA256 = int4CandidateDataSHA }},
		{"candidate_decoder_data_bytes", func(r *runtimeReport) { r.Quantization.Candidate.DataBytes = int4CandidateDataLen }},
		{"cuda_failed_missing_error", func(r *runtimeReport) { r.Candidate["cuda"].Error = "" }},
		{"cuda_failed_status_passed_without_execution", func(r *runtimeReport) { r.Candidate["cuda"].Status = "passed" }},
		{"candidate_cpu_failed_status", func(r *runtimeReport) {
			r.Candidate["cpu"].Status = "load_failed"
			r.Candidate["cpu"].Error = "x"
		}},
		{"published_true", func(r *runtimeReport) { r.CandidatePublished = true }},
		{"adopted_true", func(r *runtimeReport) { r.Adopted = true }},
		{"limitations_missing", func(r *runtimeReport) { r.Limitations = r.Limitations[:5] }},
		{"frozen_tokens", func(r *runtimeReport) { r.FrozenCanonicalTokens = []int{1986, 2168} }},
		{"baseline_cuda_failed", func(r *runtimeReport) {
			r.Baseline["cuda"].Status = "run_failed"
			r.Baseline["cuda"].Error = "x"
		}},
	}
	for _, m := range mutations {
		t.Run(m.name, func(t *testing.T) {
			rep := decodeRuntime(t, raw)
			m.edit(rep)
			if err := validateRuntime(rep); err == nil {
				t.Fatalf("mutation %q was accepted", m.name)
			}
		})
	}
}

func TestRuntimeInt8ReportClosedSchemaAndTrailingJSON(t *testing.T) {
	raw := loadRuntimeInt8Raw(t)
	withUnknown := strings.Replace(string(raw), `"schema":`, `"unknown_field":1,"schema":`, 1)
	var rep runtimeReport
	if err := strictDecode([]byte(withUnknown), &rep); err == nil {
		t.Fatal("unknown field was accepted")
	}
	rep = runtimeReport{}
	if err := strictDecode(append(append([]byte{}, raw...), []byte("\n{}")...), &rep); err == nil {
		t.Fatal("trailing JSON object was accepted")
	}
}

const frozenLogitsInt8Path = "../out/logits-report-int8.json"
const frozenLogitsInt8SHA = "1a53e38d2617885ee8cad4a3167bd6eba7c8bd0517b06c8f41a58c82b152d8fe"

func loadLogitsInt8Raw(t *testing.T) []byte {
	t.Helper()
	raw, err := os.ReadFile(frozenLogitsInt8Path)
	if err != nil {
		t.Fatalf("read frozen int8 logits report: %v", err)
	}
	if got := sha256Hex(raw); got != frozenLogitsInt8SHA {
		t.Fatalf("frozen int8 logits report sha256=%s want %s", got, frozenLogitsInt8SHA)
	}
	return raw
}

func TestFrozenLogitsInt8ReportPassesAndSHA(t *testing.T) {
	raw := loadLogitsInt8Raw(t)
	rep := decodeLogits(t, raw)
	if err := validateLogits(rep); err != nil {
		t.Fatalf("frozen int8 logits report rejected: %v", err)
	}
	if rep.CandidateVariant != "int8" || rep.CandidateManifestSHA256 != int8CandidateManifestSHA || rep.Summary.TotalForwardPasses != 12 || rep.Summary.Top1MatchCount != 7 {
		t.Fatalf("unexpected frozen int8 logits summary: variant=%s summary=%+v", rep.CandidateVariant, rep.Summary)
	}
	if rep.Artifacts.CandidateDecoder.SHA256 != int8CandidateSHA || rep.Artifacts.CandidateDecoder.DataSHA256 != int8CandidateDataSHA {
		t.Fatalf("frozen int8 candidate decoder identity mismatch")
	}
	if rep.AdoptionStatus != "evaluated_not_published" {
		t.Fatalf("int8 logits report must remain unpublished")
	}
}

func TestLogitsInt8ReportMutationsRejected(t *testing.T) {
	raw := loadLogitsInt8Raw(t)
	mutations := []struct {
		name string
		edit func(*logitsReport)
	}{
		{"schema", func(r *logitsReport) { r.Schema = "x" }},
		{"report_type", func(r *logitsReport) { r.ReportType = "x" }},
		{"method", func(r *logitsReport) { r.Method = "x" }},
		{"generated_at", func(r *logitsReport) { r.GeneratedAt = "x" }},
		{"source_manifest_sha", func(r *logitsReport) { r.SourceManifestSHA256 = strings.Repeat("0", 64) }},
		{"source_manifest_bytes", func(r *logitsReport) { r.SourceManifestBytes++ }},
		{"candidate_variant_int4", func(r *logitsReport) { r.CandidateVariant = "int4" }},
		{"candidate_manifest_sha", func(r *logitsReport) { r.CandidateManifestSHA256 = int4CandidateManifestSHA }},
		{"candidate_manifest_bytes", func(r *logitsReport) { r.CandidateManifestBytes = int4CandidateManifestLen }},
		{"quad_mode_int4", func(r *logitsReport) { r.QuantizationMode = "int4-decoder" }},
		{"algorithm_empty", func(r *logitsReport) { r.QuantizationAlgorithm = "" }},
		{"excluded_nodes", func(r *logitsReport) { r.CandidateNodesExcluded = []string{"MatMul_03784"} }},
		{"adoption_status", func(r *logitsReport) { r.AdoptionStatus = "published" }},
		{"limitations_short", func(r *logitsReport) { r.Limitations = r.Limitations[:3] }},
		{"limitations_missing_keyword", func(r *logitsReport) {
			for i := range r.Limitations {
				r.Limitations[i] = "generic limitation"
			}
		}},
		{"ort_version", func(r *logitsReport) { r.ORT.PythonORTVersion = "1.31.0" }},
		{"ort_providers", func(r *logitsReport) { r.ORT.Providers = []string{"CPUExecutionProvider"} }},
		{"ort_threads", func(r *logitsReport) { r.ORT.IntraOpThreads = 4 }},
		{"fp16_load_seconds", func(r *logitsReport) { r.FP16DecoderLoadSeconds = 0 }},
		{"candidate_load_seconds", func(r *logitsReport) { r.CandidateDecoderLoadSecs = 0 }},
		{"artifact_candidate_bytes", func(r *logitsReport) { r.Artifacts.CandidateDecoder.Bytes = int4CandidateBytes }},
		{"artifact_candidate_sha", func(r *logitsReport) { r.Artifacts.CandidateDecoder.SHA256 = int4CandidateSHA }},
		{"artifact_candidate_data_sha", func(r *logitsReport) { r.Artifacts.CandidateDecoder.DataSHA256 = int4CandidateDataSHA }},
		{"artifact_candidate_data_bytes", func(r *logitsReport) { r.Artifacts.CandidateDecoder.DataBytes = int4CandidateDataLen }},
		{"artifact_candidate_path_int4", func(r *logitsReport) {
			r.Artifacts.CandidateDecoder.Path = "C:/tmp/m36_eval_int4/int4/decoder.onnx"
		}},
		{"artifact_vision_sha", func(r *logitsReport) { r.Artifacts.Vision.SHA256 = strings.Repeat("0", 64) }},
		{"artifact_fp16_decoder_sha", func(r *logitsReport) { r.Artifacts.FP16Decoder.SHA256 = strings.Repeat("0", 64) }},
		{"fixture_count", func(r *logitsReport) { r.Fixtures = r.Fixtures[:2] }},
		{"fixture_reference_tokens", func(r *logitsReport) { r.Fixtures[1].ReferenceGreedyTokens[0]++ }},
		{"fixture_candidate_tokens", func(r *logitsReport) {
			r.Fixtures[2].CandidateArgmaxTokensOnReferencePrefix[0]++
		}},
		{"step_argmax", func(r *logitsReport) { r.Fixtures[0].Steps[0].CandidateArgmaxToken++ }},
		{"step_logits_top1_match", func(r *logitsReport) { r.Fixtures[0].Steps[0].Logits.Top1Match = false }},
		{"step_hidden_top1_range", func(r *logitsReport) {
			r.Fixtures[0].Steps[0].Hidden.Top1Ref = 2560
			r.Fixtures[0].Steps[0].Hidden.Top1Got = 2560
			r.Fixtures[0].Steps[0].Hidden.Top1Match = true
		}},
		{"summary_top1_count", func(r *logitsReport) { r.Summary.Top1MatchCount = 12 }},
		{"summary_top1_agreement", func(r *logitsReport) { r.Summary.Top1Agreement = 1 }},
		{"summary_logits_max", func(r *logitsReport) { r.Summary.LogitsMaxAbs += 0.1 }},
		{"summary_logits_min_cosine", func(r *logitsReport) { r.Summary.LogitsMinCosine += 0.01 }},
		{"summary_hidden_max", func(r *logitsReport) { r.Summary.HiddenMaxAbs += 1 }},
	}
	for _, m := range mutations {
		t.Run(m.name, func(t *testing.T) {
			rep := decodeLogits(t, raw)
			m.edit(rep)
			if err := validateLogits(rep); err == nil {
				t.Fatalf("mutation %q was accepted", m.name)
			}
		})
	}
}

func TestLogitsInt8ReportClosedSchemaAndTrailingJSON(t *testing.T) {
	raw := loadLogitsInt8Raw(t)
	withUnknown := strings.Replace(string(raw), `"schema":`, `"unknown_field":1,"schema":`, 1)
	var rep logitsReport
	if err := strictDecode([]byte(withUnknown), &rep); err == nil {
		t.Fatal("unknown field was accepted")
	}
	rep = logitsReport{}
	if err := strictDecode(append(append([]byte{}, raw...), []byte("\n{}")...), &rep); err == nil {
		t.Fatal("trailing JSON object was accepted")
	}
}

func TestRunCLIAndExpectedSHAOptions(t *testing.T) {
	if err := run(frozenLogitsReportPath, frozenLogitsReportSHA, "", ""); err != nil {
		t.Fatalf("valid int4 logits report rejected: %v", err)
	}
	if err := run(frozenRuntimeReportPath, frozenRuntimeReportSHA, "", ""); err != nil {
		t.Fatalf("valid int4 runtime report rejected: %v", err)
	}
	if err := run(frozenLogitsInt8Path, frozenLogitsInt8SHA, "", ""); err != nil {
		t.Fatalf("valid int8 logits report rejected: %v", err)
	}
	if err := run(frozenRuntimeInt8Path, frozenRuntimeInt8SHA, "", ""); err != nil {
		t.Fatalf("valid int8 runtime report rejected: %v", err)
	}
	if err := run(frozenLogitsReportPath, strings.Repeat("0", 64), "", ""); err == nil {
		t.Fatal("wrong -expected-sha256 was accepted")
	}
	if err := run(frozenLogitsReportPath, frozenLogitsReportSHA, "", sourceManifestSHA256); err == nil {
		t.Fatal("-expected-manifest-sha256 without -manifest was accepted")
	}
	if err := run(frozenLogitsReportPath, "", "../../../models/vlm/qwen3-vl-4b-onnx/manifest.json", sourceManifestSHA256); err != nil {
		t.Skipf("published manifest unavailable or rejected: %v", err)
	}
	if err := run(frozenRuntimeInt8Path, frozenRuntimeInt8SHA, "../../../models/vlm/qwen3-vl-4b-onnx/manifest.json", sourceManifestSHA256); err != nil {
		t.Skipf("published manifest unavailable or rejected: %v", err)
	}
	if err := run(frozenLogitsReportPath, "", "../../../models/vlm/qwen3-vl-4b-onnx/manifest.json", strings.Repeat("0", 64)); err == nil {
		if _, statErr := os.Stat("../../../models/vlm/qwen3-vl-4b-onnx/manifest.json"); statErr == nil {
			t.Fatal("wrong manifest expected SHA was accepted")
		}
	}
	if err := run("../../out/does-not-exist.json", "", "", ""); err == nil {
		t.Fatal("missing report path was accepted")
	}
}

func TestPeekSchemaAndStrictDecodeErrors(t *testing.T) {
	if _, err := peekSchema([]byte("not json")); err == nil {
		t.Fatal("invalid JSON schema peek accepted")
	}
	if _, err := peekSchema([]byte(`{"schema":123}`)); err == nil {
		t.Fatal("non-string schema peek accepted")
	}
	var rep logitsReport
	if err := strictDecode([]byte(`{"schema":"x","fixtures":"bad-type"}`), &rep); err == nil {
		t.Fatal("type-mismatched logits report accepted")
	}
	var zero logitsReport
	if err := strictDecode([]byte(`{"schema":"x"}`), &zero); err != nil {
		t.Fatalf("strictDecode schema-only JSON: %v", err)
	}
	if err := validateLogits(&zero); err == nil {
		t.Fatal("schema-only logits report passed semantic validation")
	}
	raw := loadLogitsRaw(t)
	var rt runtimeReport
	if err := strictDecode(raw, &rt); err == nil {
		t.Fatal("logits report decoded as runtime report")
	}
}
