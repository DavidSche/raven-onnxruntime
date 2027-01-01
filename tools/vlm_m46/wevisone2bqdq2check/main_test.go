package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func resolveRepoFile(t *testing.T, rel string) string {
	t.Helper()
	candidates := []string{rel, filepath.Join("..", "..", "..", rel)}
	for _, p := range candidates {
		if _, err := os.Stat(p); err == nil {
			abs, err := filepath.Abs(p)
			if err != nil {
				t.Fatalf("abs %s: %v", p, err)
			}
			return abs
		}
	}
	t.Fatalf("repo file %s not found from %s", rel, mustWD(t))
	return ""
}

func mustWD(t *testing.T) string {
	wd, err := os.Getwd()
	if err != nil {
		t.Fatalf("getwd: %v", err)
	}
	return wd
}

func loadFrozenReport(t *testing.T) (string, []byte, *report) {
	t.Helper()
	p := resolveRepoFile(t, defaultReportPath)
	raw, err := os.ReadFile(p)
	if err != nil {
		t.Fatalf("read report: %v", err)
	}
	var r report
	if err := strictDecode(raw, &r); err != nil {
		t.Fatalf("strict decode: %v", err)
	}
	return p, raw, &r
}

func cloneReport(t *testing.T, r *report) *report {
	t.Helper()
	b, err := json.Marshal(r)
	if err != nil {
		t.Fatalf("marshal clone: %v", err)
	}
	var out report
	if err := json.Unmarshal(b, &out); err != nil {
		t.Fatalf("unmarshal clone: %v", err)
	}
	return &out
}

func TestStrictDecodeAndValidateFrozenReport(t *testing.T) {
	p, raw, r := loadFrozenReport(t)
	if len(raw) != reportBytes {
		t.Fatalf("frozen report bytes=%d want %d", len(raw), reportBytes)
	}
	if got := sha256Hex(raw); got != reportSHA256 {
		t.Fatalf("frozen report sha256=%s want %s", got, reportSHA256)
	}
	if err := validateReport(r); err != nil {
		t.Fatalf("validateReport: %v", err)
	}
	if err := run(p, reportSHA256, "", ""); err != nil {
		t.Fatalf("run report only: %v", err)
	}
}

func TestStrictDecodeRejectsUnknownAndTrailing(t *testing.T) {
	_, raw, _ := loadFrozenReport(t)
	var r report
	withUnknown := append([]byte(`{"unexpected_phase46_field":true,`), raw[1:]...)
	if err := strictDecode(withUnknown, &r); err == nil || !strings.Contains(err.Error(), "unknown field") {
		t.Fatalf("unknown field error=%v", err)
	}
	withTrailing := append(append([]byte{}, raw...), []byte(`{"extra":1}`)...)
	if err := strictDecode(withTrailing, &r); err == nil || !strings.Contains(err.Error(), "trailing JSON") {
		t.Fatalf("trailing JSON error=%v", err)
	}
	withTrailingArr := append(append([]byte{}, raw...), []byte(`[]`)...)
	if err := strictDecode(withTrailingArr, &r); err == nil || !strings.Contains(err.Error(), "trailing JSON") {
		t.Fatalf("trailing array error=%v", err)
	}
}

func TestMutationRejected(t *testing.T) {
	_, _, base := loadFrozenReport(t)
	crit := func(r *report, id string) *gateCriterion {
		for i := range r.Gate.Criteria {
			if r.Gate.Criteria[i].ID == id {
				return &r.Gate.Criteria[i]
			}
		}
		t.Fatalf("criterion %s not found", id)
		return nil
	}
	setObservedFailed := func(r *report, id string, extra string) {
		c := crit(r, id)
		m, ok := c.Observed.(map[string]any)
		if !ok {
			t.Fatalf("criterion %s observed not map", id)
		}
		arr, ok := m["failed_generate_cases"].([]any)
		if !ok {
			t.Fatalf("criterion %s observed failed list not array", id)
		}
		m["failed_generate_cases"] = append(arr, extra)
	}
	mutations := []struct {
		name string
		edit func(*report)
	}{
		{"schema", func(r *report) { r.Schema = "x" }},
		{"report_type", func(r *report) { r.ReportType = "x" }},
		{"method", func(r *report) { r.Method = "x" }},
		{"generated_at_invalid", func(r *report) { r.GeneratedAt = "not-a-time" }},
		{"generated_at_non_utc", func(r *report) { r.GeneratedAt = "2027-01-01T01:56:34+00:00" }},
		{"source_manifest_sha", func(r *report) { r.SourceManifestSHA256 = strings.Repeat("0", 64) }},
		{"source_manifest_bytes", func(r *report) { r.SourceManifestBytes++ }},
		{"source_model_family", func(r *report) { r.SourceModelFamily = "x" }},
		{"source_model_revision", func(r *report) { r.SourceModelRevision = "x" }},
		{"weights_sha", func(r *report) { r.WeightsSHA256 = strings.Repeat("0", 64) }},
		{"graph_contract", func(r *report) { r.GraphContractVersion = "2" }},
		{"threshold_version", func(r *report) { r.ThresholdVersion = "x" }},
		{"candidate_variant", func(r *report) { r.CandidateVariant = "fp16" }},
		{"candidate_manifest_sha", func(r *report) { r.CandidateManifestSHA256 = strings.Repeat("0", 64) }},
		{"candidate_manifest_bytes", func(r *report) { r.CandidateManifestBytes++ }},
		{"candidate_eval_only", func(r *report) { r.CandidateEvaluationOnly = false }},
		{"candidate_published", func(r *report) { r.CandidatePublished = true }},
		{"max_new_tokens", func(r *report) { r.MaxNewTokens = 64 }},
		{"golden_fixture_sha", func(r *report) { r.GoldenFixtureSHA256 = strings.Repeat("0", 64) }},
		{"golden_fixture_bytes", func(r *report) { r.GoldenFixtureBytes++ }},
		{"golden_npz_sha", func(r *report) { r.GoldenNPZSHA256 = strings.Repeat("0", 64) }},
		{"golden_npz_bytes", func(r *report) { r.GoldenNPZBytes++ }},
		{"vision_feature_ref_sha", func(r *report) { r.VisionFeatureRefSHA256 = strings.Repeat("0", 64) }},
		{"obj_hidden_ref_sha", func(r *report) { r.ObjHiddenRefSHA256 = strings.Repeat("0", 64) }},
		{"quant_mode", func(r *report) { r.Quantization.Mode = "dynamic-int8" }},
		{"quant_algorithm", func(r *report) { r.Quantization.Algorithm = "x" }},
		{"quant_bits", func(r *report) { r.Quantization.Bits = 4 }},
		{"quant_symmetric", func(r *report) { r.Quantization.Symmetric = false }},
		{"quant_nodes_excluded", func(r *report) { r.Quantization.NodesExcluded = nil }},
		{"quant_excluded_observed", func(r *report) { r.Quantization.ExcludedNodesObserved = []string{"x"} }},
		{"quant_skipped_observed", func(r *report) { r.Quantization.SkippedNodesObserved = nil }},
		{"quant_converted_count", func(r *report) { r.Quantization.ConvertedWeightCount = 197 }},
		{"quant_source_decoder_sha", func(r *report) { r.Quantization.SourceDecoderInfo.SHA256 = strings.Repeat("0", 64) }},
		{"quant_source_decoder_bytes", func(r *report) { r.Quantization.SourceDecoderInfo.Bytes++ }},
		{"quant_source_decoder_data_sha", func(r *report) { r.Quantization.SourceDecoderInfo.DataSHA256 = strings.Repeat("0", 64) }},
		{"quant_source_decoder_data_bytes", func(r *report) { r.Quantization.SourceDecoderInfo.DataBytes++ }},
		{"quant_output_decoder_sha", func(r *report) { r.Quantization.OutputDecoderInfo.SHA256 = strings.Repeat("0", 64) }},
		{"quant_output_decoder_bytes", func(r *report) { r.Quantization.OutputDecoderInfo.Bytes++ }},
		{"quant_output_decoder_data_sha", func(r *report) { r.Quantization.OutputDecoderInfo.DataSHA256 = strings.Repeat("0", 64) }},
		{"quant_output_decoder_data_bytes", func(r *report) { r.Quantization.OutputDecoderInfo.DataBytes++ }},
		{"quant_conversion_record_sha", func(r *report) { r.Quantization.ConversionRecordSHA256 = strings.Repeat("0", 64) }},
		{"quant_conversion_record_bytes", func(r *report) { r.Quantization.ConversionRecordBytes++ }},
		{"quant_quant_record_sha", func(r *report) { r.Quantization.QuantizationRecordSHA256 = strings.Repeat("0", 64) }},
		{"quant_quant_record_bytes", func(r *report) { r.Quantization.QuantizationRecordBytes++ }},
		{"quant_calibration", func(r *report) { r.Quantization.Calibration = "minmax" }},
		{"quant_activation_dtype", func(r *report) { r.Quantization.ActivationDType = "fp32" }},
		{"quant_dequant_dtype", func(r *report) { r.Quantization.DequantDType = "fp32" }},
		{"fixtures_len", func(r *report) { r.Fixtures = r.Fixtures[:len(r.Fixtures)-1] }},
		{"fixture_id", func(r *report) { r.Fixtures[0].ID = "x" }},
		{"fixture_kind", func(r *report) { r.Fixtures[0].Kind = "teacher_obj" }},
		{"fixture_image_sha", func(r *report) { r.Fixtures[0].ImageSHA256 = strings.Repeat("0", 64) }},
		{"fixture_golden_sha", func(r *report) { r.Fixtures[0].GoldenSHA256 = strings.Repeat("0", 64) }},
		{"fixture_expected_count", func(r *report) { r.Fixtures[0].ExpectedGeneratedTokenCount++ }},
		{"fixture_expected_token_sha", func(r *report) { r.Fixtures[0].ExpectedTokenIDsSHA256 = strings.Repeat("0", 64) }},
		{"fixture_expected_token_ids", func(r *report) { r.Fixtures[0].ExpectedGeneratedTokenIDs[0]++ }},
		{"fixture_expected_text_sha", func(r *report) { r.Fixtures[0].ExpectedGeneratedTextSHA256 = strings.Repeat("0", 64) }},
		{"fixture_task_box_count", func(r *report) { r.Fixtures[0].ExpectedTaskBoxCount++ }},
		{"fixture_seg_box_count", func(r *report) { r.Fixtures[0].ExpectedSegBoxCount++ }},
		{"fixture_obj_token_count", func(r *report) { r.Fixtures[0].ExpectedObjTokenCount++ }},
		{"fixture_coord_count", func(r *report) { r.Fixtures[0].ExpectedCoordinateCount++ }},
		{"fixture_syntax_ok", func(r *report) { r.Fixtures[0].ExpectedResponseSyntaxOK = false }},
		{"fixture_finish_reason", func(r *report) { r.Fixtures[0].ExpectedFinishReason = "length" }},
		{"fixture_obj_positions", func(r *report) { r.Fixtures[1].ExpectedObjTokenPositions[0]++ }},
		{"fixture_teacher_obj_token_id", func(r *report) { r.Fixtures[9].ObjInputTokenID++ }},
		{"fixture_teacher_obj_index", func(r *report) { r.Fixtures[9].ObjTokenIndex++ }},
		{"fixture_teacher_hidden_sha", func(r *report) { r.Fixtures[9].ExpectedObjHiddenSHA256 = strings.Repeat("0", 64) }},
		{"fixture_teacher_vision_sha", func(r *report) { r.Fixtures[9].VisionImageFeatureSHA256 = strings.Repeat("0", 64) }},
		{"fixture_teacher_golden_file", func(r *report) { r.Fixtures[9].GoldenFile = "x.npz" }},
		{"baseline_status", func(r *report) { r.BaselineFP16CUDA.Status = "failed" }},
		{"baseline_error", func(r *report) { r.BaselineFP16CUDA.Error = "x" }},
		{"baseline_execution_nil", func(r *report) { r.BaselineFP16CUDA.Execution = nil }},
		{"baseline_role", func(r *report) { r.BaselineFP16CUDA.Role = "x" }},
		{"baseline_model_dir_kind", func(r *report) { r.BaselineFP16CUDA.ModelDirKind = "x" }},
		{"baseline_variant", func(r *report) { r.BaselineFP16CUDA.Variant = "fp32" }},
		{"baseline_policy", func(r *report) { r.BaselineFP16CUDA.Policy = "cpu_only" }},
		{"baseline_exec_policy", func(r *report) { r.BaselineFP16CUDA.Execution.Policy = "cpu_only" }},
		{"baseline_exec_provider", func(r *report) { r.BaselineFP16CUDA.Execution.Provider = "cpu" }},
		{"baseline_exec_ort", func(r *report) { r.BaselineFP16CUDA.Execution.ORTReportedVersion = "1.31.0" }},
		{"baseline_exec_cuda_init", func(r *report) { r.BaselineFP16CUDA.Execution.CUDAInitialized = false }},
		{"baseline_exec_strict", func(r *report) { r.BaselineFP16CUDA.Execution.StrictEP = false }},
		{"baseline_exec_vision", func(r *report) { r.BaselineFP16CUDA.Execution.VisionProvider = "cpu" }},
		{"baseline_exec_embed", func(r *report) { r.BaselineFP16CUDA.Execution.EmbedProvider = "cuda" }},
		{"baseline_exec_decoder", func(r *report) { r.BaselineFP16CUDA.Execution.DecoderProvider = "cpu" }},
		{"baseline_exec_mask", func(r *report) { r.BaselineFP16CUDA.Execution.MaskProvider = "cuda" }},
		{"baseline_exec_fallback", func(r *report) { r.BaselineFP16CUDA.Execution.FallbackReason = "x" }},
		{"baseline_exec_artifact", func(r *report) {
			r.BaselineFP16CUDA.Execution.ModelArtifactID = strings.ReplaceAll(r.BaselineFP16CUDA.Execution.ModelArtifactID, sourceManifestSHA256, strings.Repeat("0", 64))
		}},
		{"baseline_exec_graph", func(r *report) { r.BaselineFP16CUDA.Execution.GraphContractVersion = "2" }},
		{"baseline_exec_variant", func(r *report) { r.BaselineFP16CUDA.Execution.Variant = "fp32" }},
		{"baseline_exec_activation", func(r *report) { r.BaselineFP16CUDA.Execution.ActivationDType = "float32" }},
		{"baseline_timing_flag", func(r *report) { r.BaselineFP16CUDA.TimingObservationOnly = false }},
		{"baseline_init_ms", func(r *report) { r.BaselineFP16CUDA.InitMilliseconds = 0 }},
		{"baseline_wall_ms", func(r *report) { r.BaselineFP16CUDA.TotalWallMilliseconds = 0 }},
		{"baseline_cases_len", func(r *report) { r.BaselineFP16CUDA.Cases = r.BaselineFP16CUDA.Cases[:1] }},
		{"baseline_case_id", func(r *report) { r.BaselineFP16CUDA.Cases[0].ID = "x" }},
		{"baseline_case_kind", func(r *report) { r.BaselineFP16CUDA.Cases[0].Kind = "teacher_obj" }},
		{"baseline_case_error", func(r *report) { r.BaselineFP16CUDA.Cases[0].Error = "x" }},
		{"baseline_case_gen_tokens", func(r *report) { r.BaselineFP16CUDA.Cases[0].GeneratedTokens++ }},
		{"baseline_case_gen_sha", func(r *report) { r.BaselineFP16CUDA.Cases[0].GeneratedTokenIDsSHA256 = strings.Repeat("0", 64) }},
		{"baseline_case_gen_ids", func(r *report) { r.BaselineFP16CUDA.Cases[0].GeneratedTokenIDs[0]++ }},
		{"baseline_case_expected_sha", func(r *report) { r.BaselineFP16CUDA.Cases[0].ExpectedTokenIDsSHA256 = strings.Repeat("0", 64) }},
		{"baseline_case_expected_count", func(r *report) { r.BaselineFP16CUDA.Cases[0].ExpectedTokenCount++ }},
		{"baseline_case_first_mismatch", func(r *report) { r.BaselineFP16CUDA.Cases[0].FirstMismatchIndex++ }},
		{"baseline_case_match_count", func(r *report) { r.BaselineFP16CUDA.Cases[0].TokenMatchCount++ }},
		{"baseline_case_strict_tokens", func(r *report) { r.BaselineFP16CUDA.Cases[0].StrictTokensExact = false }},
		{"baseline_case_fp16_close", func(r *report) { r.BaselineFP16CUDA.Cases[0].FP16TokensClose = false }},
		{"baseline_case_finish_reason", func(r *report) { r.BaselineFP16CUDA.Cases[0].FinishReason = "length" }},
		{"baseline_case_expected_finish", func(r *report) { r.BaselineFP16CUDA.Cases[0].ExpectedFinishReason = "length" }},
		{"baseline_case_finish_matches", func(r *report) { r.BaselineFP16CUDA.Cases[0].FinishMatches = false }},
		{"baseline_case_text_sha", func(r *report) { r.BaselineFP16CUDA.Cases[0].GeneratedTextSHA256 = strings.Repeat("0", 64) }},
		{"baseline_case_text_exact", func(r *report) { r.BaselineFP16CUDA.Cases[0].TextExactGolden = false }},
		{"baseline_case_obj_positions", func(r *report) { r.BaselineFP16CUDA.Cases[0].ObjPositionsMatch = false }},
		{"baseline_case_coord_count", func(r *report) { r.BaselineFP16CUDA.Cases[0].CoordinateCountMatch = false }},
		{"baseline_case_seg_count", func(r *report) { r.BaselineFP16CUDA.Cases[0].SegBoxCountMatch = false }},
		{"baseline_case_task_count", func(r *report) { r.BaselineFP16CUDA.Cases[0].TaskBoxCountMatch = false }},
		{"baseline_case_boxes", func(r *report) { r.BaselineFP16CUDA.Cases[0].BoxesWithin005 = false }},
		{"baseline_case_syntax", func(r *report) { r.BaselineFP16CUDA.Cases[0].SyntaxOK = false }},
		{"baseline_case_syntax_match", func(r *report) { r.BaselineFP16CUDA.Cases[0].SyntaxOKMatch = false }},
		{"baseline_case_fp16_pass", func(r *report) { r.BaselineFP16CUDA.Cases[0].FP16TolerancePass = false }},
		{"baseline_case_strict_golden", func(r *report) { r.BaselineFP16CUDA.Cases[0].StrictGoldenExact = false }},
		{"baseline_case_valid_term", func(r *report) { r.BaselineFP16CUDA.Cases[0].ValidTermination = false }},
		{"baseline_case_prefill", func(r *report) { r.BaselineFP16CUDA.Cases[0].PrefillDurationMS = 0 }},
		{"baseline_case_decode_ms", func(r *report) { r.BaselineFP16CUDA.Cases[0].DecodeDurationMS = -1 }},
		{"baseline_case_wall", func(r *report) { r.BaselineFP16CUDA.Cases[0].WallSeconds = 0 }},
		{"baseline_case_tps", func(r *report) { r.BaselineFP16CUDA.Cases[0].DecodeTokensPerSecond = 0 }},
		{"baseline_case_prompt_tokens", func(r *report) { r.BaselineFP16CUDA.Cases[0].PromptTokens = 0 }},
		{"baseline_case_image_tokens", func(r *report) { r.BaselineFP16CUDA.Cases[0].ImageTokens = 0 }},
		{"baseline_case_extra_hidden", func(r *report) { r.BaselineFP16CUDA.Cases[0].ObjectHidden = r.BaselineFP16CUDA.Cases[9].ObjectHidden }},
		{"baseline_hidden_missing", func(r *report) { r.BaselineFP16CUDA.Cases[9].ObjectHidden = nil }},
		{"baseline_hidden_token_index", func(r *report) { r.BaselineFP16CUDA.Cases[9].ObjectHidden.TokenIndex++ }},
		{"baseline_hidden_expected_index", func(r *report) { r.BaselineFP16CUDA.Cases[9].ObjectHidden.ExpectedTokenIndex++ }},
		{"baseline_hidden_index_match", func(r *report) { r.BaselineFP16CUDA.Cases[9].ObjectHidden.TokenIndexMatch = false }},
		{"baseline_hidden_len", func(r *report) { r.BaselineFP16CUDA.Cases[9].ObjectHidden.HiddenLength = 2047 }},
		{"baseline_hidden_finite", func(r *report) { r.BaselineFP16CUDA.Cases[9].ObjectHidden.HiddenFinite = false }},
		{"baseline_hidden_sha", func(r *report) { r.BaselineFP16CUDA.Cases[9].ObjectHidden.HiddenSHA256 = strings.Repeat("0", 64) }},
		{"baseline_hidden_ref_sha", func(r *report) { r.BaselineFP16CUDA.Cases[9].ObjectHidden.ReferenceSHA256 = strings.Repeat("0", 64) }},
		{"baseline_hidden_atol", func(r *report) { r.BaselineFP16CUDA.Cases[9].ObjectHidden.Atol = 1 }},
		{"baseline_hidden_rtol", func(r *report) { r.BaselineFP16CUDA.Cases[9].ObjectHidden.Rtol = 0.02 }},
		{"baseline_hidden_scale_rtol", func(r *report) { r.BaselineFP16CUDA.Cases[9].ObjectHidden.ScaleRtol = 0.01 }},
		{"baseline_hidden_mean_atol", func(r *report) { r.BaselineFP16CUDA.Cases[9].ObjectHidden.MeanAtol = 0.3 }},
		{"baseline_hidden_mean_rtol", func(r *report) { r.BaselineFP16CUDA.Cases[9].ObjectHidden.MeanRtol = 0.003 }},
		{"baseline_hidden_cosine_min", func(r *report) { r.BaselineFP16CUDA.Cases[9].ObjectHidden.CosineMin = 0.99 }},
		{"baseline_hidden_ref_absmax", func(r *report) { r.BaselineFP16CUDA.Cases[9].ObjectHidden.ReferenceAbsMax = 0 }},
		{"baseline_hidden_mean_limit", func(r *report) { r.BaselineFP16CUDA.Cases[9].ObjectHidden.MeanLimit += 1 }},
		{"baseline_hidden_max_excess_pass", func(r *report) { r.BaselineFP16CUDA.Cases[9].ObjectHidden.MaxExcessPass = false }},
		{"baseline_hidden_mean_pass", func(r *report) { r.BaselineFP16CUDA.Cases[9].ObjectHidden.MeanPass = false }},
		{"baseline_hidden_cosine_pass", func(r *report) { r.BaselineFP16CUDA.Cases[9].ObjectHidden.CosinePass = false }},
		{"baseline_hidden_within", func(r *report) { r.BaselineFP16CUDA.Cases[9].ObjectHidden.WithinBudget = false }},
		{"baseline_hidden_max_abs_negative", func(r *report) { r.BaselineFP16CUDA.Cases[9].ObjectHidden.MaxAbs = -1 }},
		{"candidate_cpu_role", func(r *report) { r.CandidateCPU.Role = "x" }},
		{"candidate_cpu_status", func(r *report) { r.CandidateCPU.Status = "failed" }},
		{"candidate_cpu_exec_provider", func(r *report) { r.CandidateCPU.Execution.Provider = "cuda" }},
		{"candidate_cpu_exec_strict", func(r *report) { r.CandidateCPU.Execution.StrictEP = true }},
		{"candidate_cpu_exec_artifact", func(r *report) { r.CandidateCPU.Execution.ModelArtifactID = "x" }},
		{"candidate_cpu_hidden_sha", func(r *report) { r.CandidateCPU.Cases[9].ObjectHidden.HiddenSHA256 = strings.Repeat("0", 64) }},
		{"candidate_cpu_hidden_within", func(r *report) { r.CandidateCPU.Cases[9].ObjectHidden.WithinBudget = true }},
		{"candidate_cuda_role", func(r *report) { r.CandidateCUDA.Role = "x" }},
		{"candidate_cuda_status", func(r *report) { r.CandidateCUDA.Status = "failed" }},
		{"candidate_cuda_exec_provider", func(r *report) { r.CandidateCUDA.Execution.Provider = "cpu" }},
		{"candidate_cuda_exec_strict", func(r *report) { r.CandidateCUDA.Execution.StrictEP = false }},
		{"candidate_cuda_exec_embed", func(r *report) { r.CandidateCUDA.Execution.EmbedProvider = "cuda" }},
		{"candidate_cuda_hidden_sha", func(r *report) { r.CandidateCUDA.Cases[9].ObjectHidden.HiddenSHA256 = strings.Repeat("0", 64) }},
		{"candidate_cuda_hidden_within", func(r *report) { r.CandidateCUDA.Cases[9].ObjectHidden.WithinBudget = true }},
		{"candidate_cuda_case_fp16_pass", func(r *report) { r.CandidateCUDA.Cases[4].FP16TolerancePass = true }},
		{"gate_version", func(r *report) { r.Gate.GateVersion = "x" }},
		{"gate_draft", func(r *report) { r.Gate.Draft = false }},
		{"gate_signed", func(r *report) { r.Gate.Signed = true }},
		{"gate_adopted", func(r *report) { r.Gate.Adopted = true }},
		{"gate_recommended", func(r *report) { r.Gate.Recommended = true }},
		{"gate_all_passed", func(r *report) { r.Gate.GateAllPassed = true }},
		{"gate_passed_count", func(r *report) { r.Gate.PassedCount++ }},
		{"gate_total_count", func(r *report) { r.Gate.TotalCount-- }},
		{"gate_adoption_status", func(r *report) { r.Gate.AdoptionStatus = "adopted" }},
		{"gate_criteria_len", func(r *report) { r.Gate.Criteria = r.Gate.Criteria[:len(r.Gate.Criteria)-1] }},
		{"gate_criteria_id", func(r *report) { crit(r, "source_manifest_identity_match").ID = "x" }},
		{"gate_criteria_desc", func(r *report) { crit(r, "source_manifest_identity_match").Description = "" }},
		{"gate_criteria_flip_true_to_false", func(r *report) { crit(r, "source_manifest_identity_match").Passed = false }},
		{"gate_criteria_flip_false_to_true", func(r *report) { crit(r, "candidate_cpu_generate_fp16_tolerance").Passed = true }},
		{"gate_observed_cpu_failed_extra", func(r *report) { setObservedFailed(r, "candidate_cpu_generate_fp16_tolerance", "x") }},
		{"gate_observed_cuda_failed_remove", func(r *report) {
			c := crit(r, "candidate_cuda_generate_fp16_tolerance")
			m := c.Observed.(map[string]any)
			m["failed_generate_cases"] = []any{"extreme_wide_1024x96"}
		}},
		{"gate_observed_cuda_strict_extra", func(r *report) { setObservedFailed(r, "candidate_cuda_strict_golden_generate_exact", "x") }},
		{"gate_observed_cpu_text_extra", func(r *report) { setObservedFailed(r, "candidate_cpu_generate_text_exact_golden", "x") }},
		{"gate_observed_baseline_extra", func(r *report) { setObservedFailed(r, "baseline_fp16_cuda_compatibility_control", "x") }},
		{"gate_observed_cross_extra", func(r *report) {
			c := crit(r, "candidate_cross_provider_generate_exact")
			m := c.Observed.(map[string]any)
			m["differing_cases"] = append(m["differing_cases"].([]any), "x")
		}},
		{"top_gate_all_passed", func(r *report) { r.GateAllPassed = true }},
		{"top_recommended", func(r *report) { r.Recommended = true }},
		{"top_adopted", func(r *report) { r.Adopted = true }},
		{"top_adoption_status", func(r *report) { r.AdoptionStatus = "adopted" }},
		{"top_timing_flag", func(r *report) { r.TimingObservationOnly = false }},
		{"limitations_short", func(r *report) { r.Limitations = r.Limitations[:len(r.Limitations)-1] }},
		{"limitations_extra", func(r *report) { r.Limitations = append(r.Limitations, "extra") }},
		{"limitations_first", func(r *report) { r.Limitations[0] = "x" }},
		{"limitations_last", func(r *report) { r.Limitations[len(r.Limitations)-1] = "x" }},
	}
	for i := range expectedLimitations {
		idx := i
		mutations = append(mutations, struct {
			name string
			edit func(*report)
		}{name: fmt.Sprintf("limitations_index_%d", idx), edit: func(r *report) { r.Limitations[idx] = "x" }})
	}
	// Ensure every mutation truly fails validation.
	for _, m := range mutations {
		r := cloneReport(t, base)
		m.edit(r)
		if err := validateReport(r); err == nil {
			t.Errorf("mutation %s was not rejected", m.name)
		}
	}
	t.Logf("rejected %d report mutations", len(mutations))
}

func loadManifest(t *testing.T) ([]byte, manifestDoc) {
	t.Helper()
	p := resolveRepoFile(t, "models/vlm/wevisone-vl-2b-onnx/manifest.json")
	raw, err := os.ReadFile(p)
	if err != nil {
		t.Fatalf("read manifest: %v", err)
	}
	if sha := sha256Hex(raw); sha != sourceManifestSHA256 {
		t.Fatalf("manifest sha256=%s want %s", sha, sourceManifestSHA256)
	}
	var m manifestDoc
	if err := json.Unmarshal(raw, &m); err != nil {
		t.Fatalf("parse manifest: %v", err)
	}
	return raw, m
}

func TestManifestBinding(t *testing.T) {
	raw, m := loadManifest(t)
	if err := bindManifest(&m, sha256Hex(raw)); err != nil {
		t.Fatalf("bind published manifest: %v", err)
	}
	clones := []struct {
		name string
		edit func(*manifestDoc)
	}{
		{"model_family", func(m *manifestDoc) { m.VLM.ModelFamily = "x" }},
		{"model_revision", func(m *manifestDoc) { m.VLM.ModelRevision = "x" }},
		{"weights_sha", func(m *manifestDoc) { m.VLM.WeightsSHA256 = strings.Repeat("0", 64) }},
		{"graph_contract", func(m *manifestDoc) { m.VLM.GraphContractVersion = float64(2) }},
		{"active_variant", func(m *manifestDoc) { m.VLM.Quantization.ActiveVariant = "fp16" }},
		{"missing_fp16_variant", func(m *manifestDoc) { delete(m.VLM.Quantization.Variants, "fp16") }},
		{"missing_fp32_variant", func(m *manifestDoc) { delete(m.VLM.Quantization.Variants, "fp32") }},
		{"publishes_int8_variant", func(m *manifestDoc) { m.VLM.Quantization.Variants[candidateVariant] = map[string]any{} }},
		{"missing_fp16_decoder", func(m *manifestDoc) { delete(m.VLM.Files, "fp16/decoder.onnx") }},
		{"fp16_decoder_sha", func(m *manifestDoc) {
			x := m.VLM.Files["fp16/decoder.onnx"]
			x.SHA256 = strings.Repeat("0", 64)
			m.VLM.Files["fp16/decoder.onnx"] = x
		}},
		{"fp16_decoder_bytes", func(m *manifestDoc) {
			x := m.VLM.Files["fp16/decoder.onnx"]
			x.Bytes++
			m.VLM.Files["fp16/decoder.onnx"] = x
		}},
		{"missing_fp16_data", func(m *manifestDoc) { delete(m.VLM.Files, "fp16/decoder.onnx.data") }},
		{"fp16_data_sha", func(m *manifestDoc) {
			x := m.VLM.Files["fp16/decoder.onnx.data"]
			x.SHA256 = strings.Repeat("0", 64)
			m.VLM.Files["fp16/decoder.onnx.data"] = x
		}},
		{"fp16_data_bytes", func(m *manifestDoc) {
			x := m.VLM.Files["fp16/decoder.onnx.data"]
			x.Bytes++
			m.VLM.Files["fp16/decoder.onnx.data"] = x
		}},
		{"publishes_int8_decoder_file", func(m *manifestDoc) {
			m.VLM.Files["int8-qdq/decoder.onnx"] = manifestFile{SHA256: candDecoderSHA, Bytes: candDecoderBytes}
		}},
		{"publishes_int8_decoder_data", func(m *manifestDoc) {
			m.VLM.Files["int8-qdq/decoder.onnx.data"] = manifestFile{SHA256: candDecoderDataSHA, Bytes: candDecoderDataLen}
		}},
		{"expected_manifest_sha", func(m *manifestDoc) {
			if err := bindManifest(m, strings.Repeat("0", 64)); err == nil {
				t.Errorf("wrong expected manifest SHA accepted")
			}
		}},
	}
	for _, c := range clones {
		// Round-trip clone.
		b, err := json.Marshal(&m)
		if err != nil {
			t.Fatalf("marshal manifest clone: %v", err)
		}
		var mc manifestDoc
		if err := json.Unmarshal(b, &mc); err != nil {
			t.Fatalf("unmarshal manifest clone: %v", err)
		}
		c.edit(&mc)
		if c.name == "expected_manifest_sha" {
			continue
		}
		if err := bindManifest(&mc, sourceManifestSHA256); err == nil {
			t.Errorf("manifest mutation %s was not rejected", c.name)
		}
	}

	p := resolveRepoFile(t, defaultReportPath)
	man := resolveRepoFile(t, "models/vlm/wevisone-vl-2b-onnx/manifest.json")
	if err := run(p, reportSHA256, man, sourceManifestSHA256); err != nil {
		t.Fatalf("run with bound manifest: %v", err)
	}
	if err := run(p, strings.Repeat("0", 64), man, sourceManifestSHA256); err == nil {
		t.Fatalf("run accepted wrong report sha")
	}
	if err := run(p, reportSHA256, man, strings.Repeat("0", 64)); err == nil {
		t.Fatalf("run accepted wrong manifest expected sha")
	}
	if err := run(p, reportSHA256, "", sourceManifestSHA256); err == nil {
		t.Fatalf("run accepted manifest sha without manifest")
	}
}

func TestRunRejectsTamperedManifestFile(t *testing.T) {
	p := resolveRepoFile(t, defaultReportPath)
	raw, _ := loadManifest(t)
	dir := t.TempDir()
	bad := filepath.Join(dir, "manifest.json")
	tampered := append(append([]byte{}, raw...), []byte(" ")...)
	if err := os.WriteFile(bad, tampered, 0o644); err != nil {
		t.Fatalf("write tampered manifest: %v", err)
	}
	if err := run(p, reportSHA256, bad, sourceManifestSHA256); err == nil {
		t.Fatalf("run accepted tampered manifest file")
	}
	if err := run(p, reportSHA256, bad, ""); err == nil {
		t.Fatalf("run accepted tampered manifest file without expected sha")
	}
}
