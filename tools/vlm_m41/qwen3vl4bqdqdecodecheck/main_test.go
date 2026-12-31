package main

import (
	"encoding/json"
	"os"
	"strings"
	"testing"
)

const frozenReportPath = "../out/longdecode-report-qdq-int8.json"
const frozenReportSHA = "9a58d223dc89a714231217b7e13c1ab8726e3db23187cb0dd84a2774f3c3e7e1"
const frozenManifestPath = "../../../models/vlm/qwen3-vl-4b-onnx/manifest.json"
const frozenManifestSHA = "5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782"

func loadReportRaw(t *testing.T) []byte {
	t.Helper()
	raw, err := os.ReadFile(frozenReportPath)
	if err != nil {
		t.Fatalf("read frozen report: %v", err)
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
	if rep.CandidateVariant != "int8-qdq" || rep.MaxNewTokens != 64 || rep.Adopted || rep.CandidatePublished {
		t.Fatalf("unexpected candidate/adoption state: variant=%s max_new=%d adopted=%v published=%v", rep.CandidateVariant, rep.MaxNewTokens, rep.Adopted, rep.CandidatePublished)
	}
	if !rep.Gate.Draft || rep.Gate.Signed || !rep.Gate.AllPassed || !rep.Gate.RecommendedForAdoption || rep.Gate.RecommendationIsBinding {
		t.Fatalf("unexpected gate state: %+v", rep.Gate)
	}
	for _, role := range []string{"baseline", "candidate"} {
		for _, p := range []string{"cpu", "cuda"} {
			var o *providerOutcome
			if role == "baseline" {
				o = rep.Baseline[p]
			} else {
				o = rep.Candidate[p]
			}
			if o.Status != "passed" || o.Case == nil || o.Case.GeneratedTokens != 64 || o.Case.FinishReason != "max_new_tokens" {
				t.Fatalf("%s/%s did not complete 64-token greedy long decode: %+v", role, p, o)
			}
		}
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
	if err := bindManifest(&m, rep.CandidateVariant); err != nil {
		t.Fatalf("manifest binding rejected: %v", err)
	}
}

func TestReportMutationsRejected(t *testing.T) {
	raw := loadReportRaw(t)
	mutations := []struct {
		name string
		edit func(*report)
	}{
		{"schema", func(r *report) { r.Schema = "x" }},
		{"report_type", func(r *report) { r.ReportType = "x" }},
		{"method", func(r *report) { r.Method = "x" }},
		{"generated_at_invalid", func(r *report) { r.GeneratedAt = "not-a-time" }},
		{"generated_at_noncanonical", func(r *report) { r.GeneratedAt = "2026-12-31T13:00:00+00:00" }},
		{"source_manifest_sha", func(r *report) { r.SourceManifestSHA256 = strings.Repeat("a", 64) }},
		{"source_manifest_bytes", func(r *report) { r.SourceManifestBytes++ }},
		{"model_family", func(r *report) { r.ModelFamily = "x" }},
		{"model_revision", func(r *report) { r.ModelRevision = "x" }},
		{"weights_sha", func(r *report) { r.WeightsSHA256 = strings.Repeat("0", 64) }},
		{"graph_contract", func(r *report) { r.GraphContractVersion = "2" }},
		{"threshold_version", func(r *report) { r.ThresholdVersion = "x" }},
		{"candidate_variant", func(r *report) { r.CandidateVariant = "int8" }},
		{"candidate_manifest_sha", func(r *report) { r.CandidateManifestSHA256 = strings.Repeat("f", 64) }},
		{"candidate_manifest_bytes", func(r *report) { r.CandidateManifestBytes++ }},
		{"candidate_evaluation_only_false", func(r *report) { r.CandidateEvaluationOnly = false }},
		{"candidate_published_true", func(r *report) { r.CandidatePublished = true }},
		{"quant_mode", func(r *report) { r.Quantization.Mode = "int8-dynamic" }},
		{"quant_algorithm", func(r *report) { r.Quantization.Algorithm = "x" }},
		{"quant_bits", func(r *report) { r.Quantization.Bits = 4 }},
		{"quant_symmetric", func(r *report) { r.Quantization.Symmetric = false }},
		{"quant_excluded_other", func(r *report) { r.Quantization.NodesExcluded = []string{"MatMul_03784"} }},
		{"quant_excluded_extra", func(r *report) { r.Quantization.NodesExcluded = append(r.Quantization.NodesExcluded, "x") }},
		{"quant_source_sha", func(r *report) { r.Quantization.SourceDecoder.SHA256 = strings.Repeat("0", 64) }},
		{"quant_source_bytes", func(r *report) { r.Quantization.SourceDecoder.Bytes++ }},
		{"quant_source_data_sha", func(r *report) { r.Quantization.SourceDecoder.DataSHA256 = strings.Repeat("0", 64) }},
		{"quant_source_data_bytes", func(r *report) { r.Quantization.SourceDecoder.DataBytes++ }},
		{"quant_candidate_sha", func(r *report) { r.Quantization.Candidate.SHA256 = strings.Repeat("0", 64) }},
		{"quant_candidate_bytes", func(r *report) { r.Quantization.Candidate.Bytes++ }},
		{"quant_candidate_data_sha", func(r *report) { r.Quantization.Candidate.DataSHA256 = strings.Repeat("0", 64) }},
		{"quant_candidate_data_bytes", func(r *report) { r.Quantization.Candidate.DataBytes++ }},
		{"prior_logits_report_sha", func(r *report) { r.PriorEvidence.LogitsReportSHA256 = strings.Repeat("0", 64) }},
		{"prior_logits_report_bytes", func(r *report) { r.PriorEvidence.LogitsReportBytes++ }},
		{"prior_runtime_report_sha", func(r *report) { r.PriorEvidence.RuntimeReportSHA256 = strings.Repeat("0", 64) }},
		{"prior_runtime_report_bytes", func(r *report) { r.PriorEvidence.RuntimeReportBytes++ }},
		{"prior_logits_schema", func(r *report) { r.PriorEvidence.LogitsSchema = "x" }},
		{"prior_runtime_schema", func(r *report) { r.PriorEvidence.RuntimeSchema = "x" }},
		{"prior_total_passes", func(r *report) { r.PriorEvidence.LogitsTotalForwardPasses = 11 }},
		{"prior_top1_match", func(r *report) { r.PriorEvidence.LogitsTop1MatchCount = 11 }},
		{"prior_top1_agreement", func(r *report) { r.PriorEvidence.LogitsTop1Agreement = 0.99 }},
		{"prior_min_cosine", func(r *report) { r.PriorEvidence.LogitsMinCosine = 0.995 }},
		{"prior_hidden_max", func(r *report) { r.PriorEvidence.HiddenMaxAbs = 10.5 }},
		{"prior_baseline_cpu_status", func(r *report) { r.PriorEvidence.RuntimeBaselineCPUStatus = "failed" }},
		{"prior_baseline_cuda_status", func(r *report) { r.PriorEvidence.RuntimeBaselineCUDAStatus = "failed" }},
		{"prior_candidate_cpu_status", func(r *report) { r.PriorEvidence.RuntimeCandidateCPUStatus = "failed" }},
		{"prior_candidate_cuda_status", func(r *report) { r.PriorEvidence.RuntimeCandidateCUDAStatus = "failed" }},
		{"prior_candidate_cpu_exact", func(r *report) { r.PriorEvidence.RuntimeCandidateCPUExact = 4 }},
		{"prior_candidate_cuda_exact", func(r *report) { r.PriorEvidence.RuntimeCandidateCUDAExact = 4 }},
		{"prior_fixture_count", func(r *report) { r.PriorEvidence.RuntimeCandidateFixtureCnt = 4 }},
		{"prior_strict_cuda", func(r *report) { r.PriorEvidence.RuntimeCandidateStrictCUDA = false }},
		{"fixture_name", func(r *report) { r.Fixture.Name = "x" }},
		{"fixture_width", func(r *report) { r.Fixture.Width = 95 }},
		{"fixture_height", func(r *report) { r.Fixture.Height = 65 }},
		{"fixture_prompt", func(r *report) { r.Fixture.Prompt = "x" }},
		{"fixture_raw_sha", func(r *report) { r.Fixture.ImageRawRGBSHA256 = strings.Repeat("0", 64) }},
		{"fixture_png_sha", func(r *report) { r.Fixture.FixturePNGSHA256 = strings.Repeat("0", 64) }},
		{"fixture_prefix", func(r *report) { r.Fixture.FrozenPrefixTokens = []int{1986, 2168, 374} }},
		{"fixture_prompt_tokens", func(r *report) { r.Fixture.PromptTokens = 87 }},
		{"fixture_image_tokens", func(r *report) { r.Fixture.ImageTokens = 71 }},
		{"max_new_tokens", func(r *report) { r.MaxNewTokens = 63 }},
		{"baseline_missing_cuda", func(r *report) { delete(r.Baseline, "cuda") }},
		{"candidate_missing_cpu", func(r *report) { delete(r.Candidate, "cpu") }},
		{"baseline_extra_provider", func(r *report) {
			r.Baseline["x"] = r.Baseline["cpu"]
		}},
		{"candidate_extra_provider", func(r *report) {
			r.Candidate["x"] = r.Candidate["cpu"]
		}},
		{"baseline_cpu_status", func(r *report) { r.Baseline["cpu"].Status = "run_failed" }},
		{"baseline_cpu_error", func(r *report) { r.Baseline["cpu"].Error = "x" }},
		{"baseline_cpu_provider", func(r *report) { r.Baseline["cpu"].Provider = "cuda" }},
		{"baseline_cpu_policy", func(r *report) { r.Baseline["cpu"].Policy = vlmPolicyRequireGPU }},
		{"baseline_cpu_exec_nil", func(r *report) { r.Baseline["cpu"].Execution = nil }},
		{"baseline_cpu_case_nil", func(r *report) { r.Baseline["cpu"].Case = nil }},
		{"baseline_cpu_exec_policy", func(r *report) { r.Baseline["cpu"].Execution.Policy = vlmPolicyRequireGPU }},
		{"baseline_cpu_exec_provider", func(r *report) { r.Baseline["cpu"].Execution.Provider = "cuda" }},
		{"baseline_cpu_ort", func(r *report) { r.Baseline["cpu"].Execution.ORTReportedVersion = "1.31.0" }},
		{"baseline_cpu_cuda_init", func(r *report) { r.Baseline["cpu"].Execution.CUDAInitialized = true }},
		{"baseline_cpu_strict", func(r *report) { r.Baseline["cpu"].Execution.StrictEP = true }},
		{"baseline_cpu_vision", func(r *report) { r.Baseline["cpu"].Execution.VisionProvider = "cuda" }},
		{"baseline_cpu_embed", func(r *report) { r.Baseline["cpu"].Execution.EmbedProvider = "cuda" }},
		{"baseline_cpu_decoder", func(r *report) { r.Baseline["cpu"].Execution.DecoderProvider = "cuda" }},
		{"baseline_cpu_variant", func(r *report) { r.Baseline["cpu"].Execution.Variant = "int8-qdq" }},
		{"baseline_cpu_dtype", func(r *report) { r.Baseline["cpu"].Execution.ActivationDType = "float32" }},
		{"baseline_cpu_graph", func(r *report) { r.Baseline["cpu"].Execution.GraphContractVersion = "2" }},
		{"baseline_cpu_artifact", func(r *report) {
			r.Baseline["cpu"].Execution.ModelArtifactID = "x#manifest-sha256:" + candidateManifestSHA
		}},
		{"baseline_cpu_hash_verify", func(r *report) { r.Baseline["cpu"].Execution.HashVerifyEnabled = false }},
		{"baseline_cpu_init_zero", func(r *report) { r.Baseline["cpu"].Execution.SessionInitSeconds = 0 }},
		{"baseline_cuda_status", func(r *report) { r.Baseline["cuda"].Status = "failed" }},
		{"baseline_cuda_cuda_init", func(r *report) { r.Baseline["cuda"].Execution.CUDAInitialized = false }},
		{"baseline_cuda_strict", func(r *report) { r.Baseline["cuda"].Execution.StrictEP = false }},
		{"baseline_cuda_vision", func(r *report) { r.Baseline["cuda"].Execution.VisionProvider = "cpu" }},
		{"baseline_cuda_decoder", func(r *report) { r.Baseline["cuda"].Execution.DecoderProvider = "cpu" }},
		{"baseline_cuda_embed", func(r *report) { r.Baseline["cuda"].Execution.EmbedProvider = "cuda" }},
		{"baseline_cuda_variant", func(r *report) { r.Baseline["cuda"].Execution.Variant = "int8-qdq" }},
		{"baseline_cuda_artifact", func(r *report) {
			r.Baseline["cuda"].Execution.ModelArtifactID = "x#manifest-sha256:" + candidateManifestSHA
		}},
		{"candidate_cpu_status", func(r *report) { r.Candidate["cpu"].Status = "load_failed" }},
		{"candidate_cpu_error", func(r *report) { r.Candidate["cpu"].Error = "x" }},
		{"candidate_cpu_variant", func(r *report) { r.Candidate["cpu"].Execution.Variant = "fp16" }},
		{"candidate_cpu_artifact", func(r *report) {
			r.Candidate["cpu"].Execution.ModelArtifactID = "x#manifest-sha256:" + sourceManifestSHA256
		}},
		{"candidate_cpu_dtype", func(r *report) { r.Candidate["cpu"].Execution.ActivationDType = "float32" }},
		{"candidate_cuda_status", func(r *report) { r.Candidate["cuda"].Status = "load_failed" }},
		{"candidate_cuda_cuda_init", func(r *report) { r.Candidate["cuda"].Execution.CUDAInitialized = false }},
		{"candidate_cuda_strict", func(r *report) { r.Candidate["cuda"].Execution.StrictEP = false }},
		{"candidate_cuda_vision", func(r *report) { r.Candidate["cuda"].Execution.VisionProvider = "cpu" }},
		{"candidate_cuda_decoder", func(r *report) { r.Candidate["cuda"].Execution.DecoderProvider = "cpu" }},
		{"candidate_cuda_embed", func(r *report) { r.Candidate["cuda"].Execution.EmbedProvider = "cuda" }},
		{"candidate_cuda_variant", func(r *report) { r.Candidate["cuda"].Execution.Variant = "fp16" }},
		{"candidate_cuda_artifact", func(r *report) {
			r.Candidate["cuda"].Execution.ModelArtifactID = "x#manifest-sha256:" + sourceManifestSHA256
		}},
		{"candidate_cuda_ort", func(r *report) { r.Candidate["cuda"].Execution.ORTReportedVersion = "1.33.0" }},
		{"candidate_cuda_init_zero", func(r *report) { r.Candidate["cuda"].Execution.SessionInitSeconds = 0 }},
		{"case_name", func(r *report) { r.Candidate["cpu"].Case.Name = "x" }},
		{"case_max_new", func(r *report) { r.Candidate["cpu"].Case.MaxNewTokens = 63 }},
		{"case_prompt_tokens", func(r *report) { r.Candidate["cpu"].Case.PromptTokens = 85 }},
		{"case_image_tokens", func(r *report) { r.Candidate["cpu"].Case.ImageTokens = 69 }},
		{"case_prefill_chunks", func(r *report) { r.Candidate["cpu"].Case.PrefillChunks = 2 }},
		{"case_tokens_empty", func(r *report) {
			r.Candidate["cpu"].Case.Tokens = nil
			r.Candidate["cpu"].Case.GeneratedTokens = 0
		}},
		{"case_tokens_short", func(r *report) {
			r.Candidate["cpu"].Case.Tokens = r.Candidate["cpu"].Case.Tokens[:63]
			r.Candidate["cpu"].Case.GeneratedTokens = 63
		}},
		{"case_generated_mismatch", func(r *report) { r.Candidate["cpu"].Case.GeneratedTokens++ }},
		{"case_finish_reason_empty", func(r *report) { r.Candidate["cpu"].Case.FinishReason = "" }},
		{"case_finish_reason_wrong", func(r *report) { r.Candidate["cpu"].Case.FinishReason = "stop" }},
		{"case_prefill_zero", func(r *report) { r.Candidate["cpu"].Case.PrefillDurationMS = 0 }},
		{"case_decode_zero", func(r *report) { r.Candidate["cpu"].Case.DecodeDurationMS = 0 }},
		{"case_wall_zero", func(r *report) { r.Candidate["cpu"].Case.WallSeconds = 0 }},
		{"case_tps_wrong", func(r *report) { r.Candidate["cpu"].Case.DecodeTokensPerSecond += 0.01 }},
		{"case_tps_zero", func(r *report) { r.Candidate["cpu"].Case.DecodeTokensPerSecond = 0 }},
		{"baseline_cpu_token_changed", func(r *report) { r.Baseline["cpu"].Case.Tokens[10]++ }},
		{"baseline_cuda_token_changed", func(r *report) { r.Baseline["cuda"].Case.Tokens[20]++ }},
		{"candidate_cpu_token_changed", func(r *report) { r.Candidate["cpu"].Case.Tokens[30]++ }},
		{"candidate_cuda_token_changed", func(r *report) { r.Candidate["cuda"].Case.Tokens[40]++ }},
		{"candidate_token_prefix_changed", func(r *report) { r.Candidate["cpu"].Case.Tokens[0] = 1 }},
		{"long_tokens_baseline_cpu", func(r *report) { r.LongDecode.BaselineCPUTokens[1]++ }},
		{"long_tokens_baseline_cuda", func(r *report) { r.LongDecode.BaselineCUDATokens[2]++ }},
		{"long_tokens_candidate_cpu", func(r *report) { r.LongDecode.CandidateCPUTokens[3]++ }},
		{"long_tokens_candidate_cuda", func(r *report) { r.LongDecode.CandidateCUDATokens[4]++ }},
		{"long_cpu_exact_false", func(r *report) { r.LongDecode.CPUBaselineCandidateExact = false }},
		{"long_cuda_exact_false", func(r *report) { r.LongDecode.CUDABaselineCandidateExact = false }},
		{"long_candidate_cross_false", func(r *report) { r.LongDecode.CandidateCPUCUDATokensMatch = false }},
		{"long_baseline_cross_false", func(r *report) { r.LongDecode.BaselineCPUCUDATokensMatch = false }},
		{"long_candidate_cpu_prefix_false", func(r *report) { r.LongDecode.CandidateCPUCanonicalPrefix = false }},
		{"long_candidate_cuda_prefix_false", func(r *report) { r.LongDecode.CandidateCUDACanonicalPrefix = false }},
		{"long_baseline_cpu_prefix_false", func(r *report) { r.LongDecode.BaselineCPUCanonicalPrefix = false }},
		{"long_baseline_cuda_prefix_false", func(r *report) { r.LongDecode.BaselineCUDACanonicalPrefix = false }},
		{"long_cpu_matched_prefix", func(r *report) { r.LongDecode.CPUMatchedPrefixTokens-- }},
		{"long_cuda_matched_prefix", func(r *report) { r.LongDecode.CUDAMatchedPrefixTokens-- }},
		{"long_cpu_first_mismatch", func(r *report) { r.LongDecode.CPUFirstMismatchIndex = 0 }},
		{"long_cuda_first_mismatch", func(r *report) { r.LongDecode.CUDAFirstMismatchIndex = 0 }},
		{"long_candidate_cpu_generated", func(r *report) { r.LongDecode.CandidateCPUGeneratedTokens-- }},
		{"long_candidate_cuda_generated", func(r *report) { r.LongDecode.CandidateCUDAGeneratedTokens-- }},
		{"long_baseline_cpu_generated", func(r *report) { r.LongDecode.BaselineCPUGeneratedTokens-- }},
		{"long_baseline_cuda_generated", func(r *report) { r.LongDecode.BaselineCUDAGeneratedTokens-- }},
		{"long_candidate_cpu_finish", func(r *report) { r.LongDecode.CandidateCPUFinishReason = "stop" }},
		{"long_candidate_cuda_finish", func(r *report) { r.LongDecode.CandidateCUDAFinishReason = "stop" }},
		{"long_baseline_cpu_finish", func(r *report) { r.LongDecode.BaselineCPUFinishReason = "stop" }},
		{"long_baseline_cuda_finish", func(r *report) { r.LongDecode.BaselineCUDAFinishReason = "stop" }},
		{"long_candidate_cpu_tps", func(r *report) { r.LongDecode.CandidateCPUDecodeTPS += 0.01 }},
		{"long_candidate_cuda_tps", func(r *report) { r.LongDecode.CandidateCUDADecodeTPS += 0.01 }},
		{"long_baseline_cpu_tps", func(r *report) { r.LongDecode.BaselineCPUDecodeTPS += 0.01 }},
		{"long_baseline_cuda_tps", func(r *report) { r.LongDecode.BaselineCUDADecodeTPS += 0.01 }},
		{"long_timing_flag", func(r *report) { r.LongDecode.TimingSingleRunObservationOnly = false }},
		{"gate_version", func(r *report) { r.Gate.GateVersion = "x" }},
		{"gate_draft_false", func(r *report) { r.Gate.Draft = false }},
		{"gate_signed_true", func(r *report) { r.Gate.Signed = true }},
		{"gate_gate_adopted_true", func(r *report) { r.Gate.Adopted = true }},
		{"gate_status", func(r *report) { r.Gate.AdoptionStatus = "adopted" }},
		{"gate_binding_true", func(r *report) { r.Gate.RecommendationIsBinding = true }},
		{"gate_criteria_short", func(r *report) { r.Gate.Criteria = r.Gate.Criteria[:10] }},
		{"gate_criterion_id", func(r *report) { r.Gate.Criteria[0].ID = "x" }},
		{"gate_criterion_desc", func(r *report) { r.Gate.Criteria[1].Description = "x" }},
		{"gate_criterion_threshold", func(r *report) { r.Gate.Criteria[2].Threshold = ">= 99" }},
		{"gate_criterion_observed", func(r *report) { r.Gate.Criteria[3].Observed = "x" }},
		{"gate_criterion_pass", func(r *report) { r.Gate.Criteria[4].Pass = false }},
		{"gate_passed_count", func(r *report) { r.Gate.PassedCount-- }},
		{"gate_total_count", func(r *report) { r.Gate.TotalCount-- }},
		{"gate_all_passed", func(r *report) { r.Gate.AllPassed = false }},
		{"gate_recommended", func(r *report) { r.Gate.RecommendedForAdoption = false }},
		{"gate_blockers_short", func(r *report) { r.Gate.BlockingReasons = r.Gate.BlockingReasons[:1] }},
		{"gate_blockers_missing_draft", func(r *report) {
			r.Gate.BlockingReasons = []string{"no task-quality evaluation"}
		}},
		{"gate_blockers_missing_task_quality", func(r *report) {
			r.Gate.BlockingReasons = []string{"gate is a draft proposal and is unsigned"}
		}},
		{"adopted_true", func(r *report) { r.Adopted = true }},
		{"adoption_status", func(r *report) { r.AdoptionStatus = "adopted" }},
		{"limitations_short", func(r *report) { r.Limitations = r.Limitations[:5] }},
		{"limitations_missing_temporary", func(r *report) { r.Limitations[0] = "x" }},
		{"limitations_missing_single", func(r *report) { r.Limitations[1] = "x" }},
		{"limitations_missing_cold", func(r *report) { r.Limitations[2] = "x" }},
		{"limitations_missing_unsigned", func(r *report) { r.Limitations[3] = "x" }},
		{"limitations_missing_cpu_disclosure", func(r *report) { r.Limitations[4] = "x" }},
		{"limitations_missing_fail_disclosure", func(r *report) { r.Limitations[5] = "x" }},
	}
	for _, m := range mutations {
		t.Run(m.name, func(t *testing.T) {
			rep := decodeReport(t, raw)
			m.edit(rep)
			if err := validateReport(rep); err == nil {
				t.Fatalf("mutation %q was accepted", m.name)
			}
		})
	}
}

func TestUnknownFieldAndTrailingJSONRejected(t *testing.T) {
	raw := loadReportRaw(t)
	var m map[string]any
	if err := json.Unmarshal(raw, &m); err != nil {
		t.Fatalf("parse report map: %v", err)
	}
	m["unexpected"] = true
	withUnknown, err := json.Marshal(m)
	if err != nil {
		t.Fatalf("marshal unknown field report: %v", err)
	}
	var rep report
	if err := strictDecode(withUnknown, &rep); err == nil {
		t.Fatal("unknown report field was accepted")
	}
	trailing := append(append([]byte(nil), raw...), []byte("\n{\"extra\":true}\n")...)
	if err := strictDecode(trailing, &rep); err == nil {
		t.Fatal("trailing JSON content was accepted")
	}
}

func TestManifestBindingRejectsUnpublishedQuantizedVariant(t *testing.T) {
	mraw, err := os.ReadFile(frozenManifestPath)
	if err != nil {
		t.Fatalf("read manifest: %v", err)
	}
	var m manifestDoc
	if err := json.Unmarshal(mraw, &m); err != nil {
		t.Fatalf("parse manifest: %v", err)
	}
	m.VLM.Quantization.ActiveVariant = "int8-qdq"
	if err := bindManifest(&m, "int8-qdq"); err == nil {
		t.Fatal("manifest with active_variant=int8-qdq was accepted")
	}
	if err := json.Unmarshal(mraw, &m); err != nil {
		t.Fatalf("parse manifest again: %v", err)
	}
	m.VLM.Files["int8-qdq/decoder.onnx"] = manifestFile{SHA256: candidateDecoderSHA, Bytes: candidateDecoderLen}
	if err := bindManifest(&m, "int8-qdq"); err == nil {
		t.Fatal("manifest containing unpublished int8-qdq file was accepted")
	}
}
