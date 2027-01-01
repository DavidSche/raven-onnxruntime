package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func mustWD(t *testing.T) string {
	t.Helper()
	wd, err := os.Getwd()
	if err != nil {
		t.Fatalf("getwd: %v", err)
	}
	return wd
}

func resolveRepoFile(t *testing.T, rel string) string {
	t.Helper()
	for _, p := range []string{rel, filepath.Join("..", "..", "..", rel)} {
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

func loadFrozenReport(t *testing.T) (string, []byte, *report) {
	t.Helper()
	p := resolveRepoFile(t, defaultReportPath)
	raw, err := os.ReadFile(p)
	if err != nil {
		t.Fatalf("read report: %v", err)
	}
	if len(raw) != reportBytes {
		t.Fatalf("frozen report bytes=%d want %d", len(raw), reportBytes)
	}
	if got := sha256Hex(raw); got != reportSHA256 {
		t.Fatalf("frozen report sha256=%s want %s", got, reportSHA256)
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
	_, _, r := loadFrozenReport(t)
	if err := validateReport(r); err != nil {
		t.Fatalf("validateReport: %v", err)
	}
}

func TestStrictDecodeRejectsUnknownAndTrailing(t *testing.T) {
	_, raw, _ := loadFrozenReport(t)
	var r report
	withUnknown := append([]byte(`{"unexpected_phase47_field":true,`), raw[1:]...)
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
	zero := strings.Repeat("0", 64)
	mutations := []struct {
		name string
		edit func(*report)
	}{
		{"schema", func(r *report) { r.Schema = "x" }},
		{"report_type", func(r *report) { r.ReportType = "x" }},
		{"runner_prefix", func(r *report) { r.RunnerPrefix = "x" }},
		{"method", func(r *report) { r.Method = "x" }},
		{"generated_at_invalid", func(r *report) { r.GeneratedAt = "not-a-time" }},
		{"generated_at_non_utc", func(r *report) { r.GeneratedAt = "2027-01-01T00:00:00+00:00" }},
		{"rt_versions", func(r *report) { r.RuntimeContract.SupportedGraphContractVersions = []int{3} }},
		{"rt_dynamic_version", func(r *report) { r.RuntimeContract.DynamicKVGraphContractVersion = 3 }},
		{"rt_legacy_default", func(r *report) { r.RuntimeContract.LegacyV3DefaultPreserved = false }},
		{"rt_mask_length", func(r *report) { r.RuntimeContract.AttentionMaskLength = "x" }},
		{"rt_past_shape", func(r *report) { r.RuntimeContract.PastKVShape = "x" }},
		{"rt_present_shape", func(r *report) { r.RuntimeContract.PresentKVShape = "x" }},
		{"rt_update_op", func(r *report) { r.RuntimeContract.KVUpdateOp = "ScatterND" }},
		{"rt_binding_alloc", func(r *report) { r.RuntimeContract.BindingOutputAllocation = "x" }},
		{"rt_fallback", func(r *report) { r.RuntimeContract.NonBindingFallbackSupported = false }},
		{"rt_manifest_ver", func(r *report) { r.RuntimeContract.PublishedManifestVersion = 4 }},
		{"published_len", func(r *report) { delete(r.PublishedArtifacts, "4b") }},
		{"pub_2b_manifest_sha", func(r *report) {
			a := r.PublishedArtifacts["2b"]
			a.Manifest.SHA256 = zero
			r.PublishedArtifacts["2b"] = a
		}},
		{"pub_2b_manifest_bytes", func(r *report) {
			a := r.PublishedArtifacts["2b"]
			a.Manifest.Bytes++
			r.PublishedArtifacts["2b"] = a
		}},
		{"pub_2b_active_variant", func(r *report) {
			a := r.PublishedArtifacts["2b"]
			a.ActiveVariant = "fp16"
			r.PublishedArtifacts["2b"] = a
		}},
		{"pub_2b_graph", func(r *report) {
			a := r.PublishedArtifacts["2b"]
			a.GraphContractVer = 4
			r.PublishedArtifacts["2b"] = a
		}},
		{"pub_2b_unchanged_manifest", func(r *report) {
			a := r.PublishedArtifacts["2b"]
			a.ManifestUnchanged = false
			r.PublishedArtifacts["2b"] = a
		}},
		{"pub_2b_unchanged_decoder", func(r *report) {
			a := r.PublishedArtifacts["2b"]
			a.DecoderUnchanged = false
			r.PublishedArtifacts["2b"] = a
		}},
		{"pub_2b_unchanged_data", func(r *report) {
			a := r.PublishedArtifacts["2b"]
			a.DataUnchanged = false
			r.PublishedArtifacts["2b"] = a
		}},
		{"pub_2b_decoder_sha", func(r *report) {
			a := r.PublishedArtifacts["2b"]
			a.Decoder.SHA256 = zero
			r.PublishedArtifacts["2b"] = a
		}},
		{"pub_2b_data_bytes", func(r *report) {
			a := r.PublishedArtifacts["2b"]
			a.DecoderData.Bytes++
			r.PublishedArtifacts["2b"] = a
		}},
		{"pub_4b_manifest_sha", func(r *report) {
			a := r.PublishedArtifacts["4b"]
			a.Manifest.SHA256 = zero
			r.PublishedArtifacts["4b"] = a
		}},
		{"pub_4b_active_variant", func(r *report) {
			a := r.PublishedArtifacts["4b"]
			a.ActiveVariant = "fp32"
			r.PublishedArtifacts["4b"] = a
		}},
		{"conversion_len", func(r *report) { delete(r.Conversions, "4b") }},
		{"conv_2b_record_sha", func(r *report) {
			c := r.Conversions["2b"]
			c.RecordSHA256 = zero
			r.Conversions["2b"] = c
		}},
		{"conv_2b_record_bytes", func(r *report) {
			c := r.Conversions["2b"]
			c.RecordBytes++
			r.Conversions["2b"] = c
		}},
		{"conv_2b_schema", func(r *report) {
			c := r.Conversions["2b"]
			c.Schema = "x"
			r.Conversions["2b"] = c
		}},
		{"conv_2b_variant", func(r *report) {
			c := r.Conversions["2b"]
			c.Variant = "fp32"
			r.Conversions["2b"] = c
		}},
		{"conv_2b_graph_in", func(r *report) {
			c := r.Conversions["2b"]
			c.GraphContractVersionIn = 2
			r.Conversions["2b"] = c
		}},
		{"conv_2b_graph_out", func(r *report) {
			c := r.Conversions["2b"]
			c.GraphContractVersionOut = 3
			r.Conversions["2b"] = c
		}},
		{"conv_2b_source_manifest", func(r *report) {
			c := r.Conversions["2b"]
			c.SourceManifestSHA256 = zero
			r.Conversions["2b"] = c
		}},
		{"conv_2b_source_manifest_bytes", func(r *report) {
			c := r.Conversions["2b"]
			c.SourceManifestBytes++
			r.Conversions["2b"] = c
		}},
		{"conv_2b_output_manifest", func(r *report) {
			c := r.Conversions["2b"]
			c.OutputManifestSHA256 = zero
			r.Conversions["2b"] = c
		}},
		{"conv_2b_output_decoder", func(r *report) {
			c := r.Conversions["2b"]
			c.OutputDecoderSHA256 = zero
			r.Conversions["2b"] = c
		}},
		{"conv_2b_output_decoder_bytes", func(r *report) {
			c := r.Conversions["2b"]
			c.OutputDecoderBytes++
			r.Conversions["2b"] = c
		}},
		{"conv_2b_data_sha", func(r *report) {
			c := r.Conversions["2b"]
			c.DecoderDataSHA256 = zero
			r.Conversions["2b"] = c
		}},
		{"conv_2b_hardlink_count", func(r *report) {
			c := r.Conversions["2b"]
			c.HardlinkedFileCount++
			r.Conversions["2b"] = c
		}},
		{"conv_2b_source_nodes", func(r *report) {
			c := r.Conversions["2b"]
			c.SourceDecoderNodes++
			r.Conversions["2b"] = c
		}},
		{"conv_2b_output_nodes", func(r *report) {
			c := r.Conversions["2b"]
			c.OutputDecoderNodes++
			r.Conversions["2b"] = c
		}},
		{"conv_2b_pruned", func(r *report) {
			c := r.Conversions["2b"]
			c.PrunedNodes++
			r.Conversions["2b"] = c
		}},
		{"conv_2b_replaced", func(r *report) {
			c := r.Conversions["2b"]
			c.ReplacedScatterNDNodes++
			r.Conversions["2b"] = c
		}},
		{"conv_2b_output_scatternd", func(r *report) {
			c := r.Conversions["2b"]
			c.OutputScatterNDNodes = 1
			r.Conversions["2b"] = c
		}},
		{"conv_2b_concat_nodes", func(r *report) {
			c := r.Conversions["2b"]
			c.OutputDynamicKVConcatNodes++
			r.Conversions["2b"] = c
		}},
		{"conv_2b_concat_axis", func(r *report) {
			c := r.Conversions["2b"]
			c.ConcatAxis = 1
			r.Conversions["2b"] = c
		}},
		{"conv_2b_mask_shape", func(r *report) {
			c := r.Conversions["2b"]
			c.AttentionMaskInputShape = []any{"B", "capacity"}
			r.Conversions["2b"] = c
		}},
		{"conv_2b_past_shape", func(r *report) {
			c := r.Conversions["2b"]
			c.PastKVInputShape = []any{"B", 8, 256, 128}
			r.Conversions["2b"] = c
		}},
		{"conv_2b_present_shape", func(r *report) {
			c := r.Conversions["2b"]
			c.PresentKVOutputShape[3] = 127
			r.Conversions["2b"] = c
		}},
		{"conv_2b_graph_inputs", func(r *report) {
			c := r.Conversions["2b"]
			c.GraphInputs++
			r.Conversions["2b"] = c
		}},
		{"conv_2b_transformation", func(r *report) {
			c := r.Conversions["2b"]
			c.Transformation = "x"
			r.Conversions["2b"] = c
		}},
		{"conv_2b_published_modified", func(r *report) {
			c := r.Conversions["2b"]
			c.PublishedArtifactModified = true
			r.Conversions["2b"] = c
		}},
		{"conv_2b_replacement_count", func(r *report) {
			c := r.Conversions["2b"]
			c.ReplacementNodeCount++
			r.Conversions["2b"] = c
		}},
		{"conv_2b_replacement_names", func(r *report) {
			c := r.Conversions["2b"]
			c.ReplacementNodeNamesSHA256 = zero
			r.Conversions["2b"] = c
		}},
		{"conv_4b_record_sha", func(r *report) {
			c := r.Conversions["4b"]
			c.RecordSHA256 = zero
			r.Conversions["4b"] = c
		}},
		{"conv_4b_replaced", func(r *report) {
			c := r.Conversions["4b"]
			c.ReplacedScatterNDNodes = 71
			r.Conversions["4b"] = c
		}},
		{"runtime_sources_len", func(r *report) { delete(r.RuntimeSources, "vision/vlm/engine.go") }},
		{"runtime_sources_sha", func(r *report) {
			f := r.RuntimeSources["vision/vlm/engine.go"]
			f.SHA256 = zero
			r.RuntimeSources["vision/vlm/engine.go"] = f
		}},
		{"runtime_sources_bytes", func(r *report) {
			f := r.RuntimeSources["vision/vlm/engine.go"]
			f.Bytes++
			r.RuntimeSources["vision/vlm/engine.go"] = f
		}},
		{"parity2b_len", func(r *report) { delete(r.Parity2B, "cpu") }},
		{"p2b_cuda_policy", func(r *report) {
			p := r.Parity2B["cuda"]
			p.Policy = "cpu_only"
			r.Parity2B["cuda"] = p
		}},
		{"p2b_cuda_provider", func(r *report) {
			p := r.Parity2B["cuda"]
			p.Provider = "cpu"
			r.Parity2B["cuda"] = p
		}},
		{"p2b_cuda_chunk", func(r *report) {
			p := r.Parity2B["cuda"]
			p.ChunkTokens = 256
			r.Parity2B["cuda"] = p
		}},
		{"p2b_cuda_cases", func(r *report) {
			p := r.Parity2B["cuda"]
			p.Cases = 8
			r.Parity2B["cuda"] = p
		}},
		{"p2b_cuda_all_exact", func(r *report) {
			p := r.Parity2B["cuda"]
			p.AllTokensExact = true
			r.Parity2B["cuda"] = p
		}},
		{"p2b_cuda_all_close", func(r *report) {
			p := r.Parity2B["cuda"]
			p.AllTokensClose = false
			r.Parity2B["cuda"] = p
		}},
		{"p2b_cuda_all_finish", func(r *report) {
			p := r.Parity2B["cuda"]
			p.AllFinishEqual = false
			r.Parity2B["cuda"] = p
		}},
		{"p2b_cuda_all_prompt_image", func(r *report) {
			p := r.Parity2B["cuda"]
			p.AllPromptImageEqual = false
			r.Parity2B["cuda"] = p
		}},
		{"p2b_cuda_all_golden", func(r *report) {
			p := r.Parity2B["cuda"]
			p.AllGoldenClose = false
			r.Parity2B["cuda"] = p
		}},
		{"p2b_cuda_max_chunks", func(r *report) {
			p := r.Parity2B["cuda"]
			p.MaxPrefillChunks = 2
			r.Parity2B["cuda"] = p
		}},
		{"p2b_cuda_multichunk", func(r *report) {
			p := r.Parity2B["cuda"]
			p.MultiChunkExecuted = false
			r.Parity2B["cuda"] = p
		}},
		{"p2b_cuda_hidden_exact", func(r *report) {
			p := r.Parity2B["cuda"]
			p.HiddenExact = true
			r.Parity2B["cuda"] = p
		}},
		{"p2b_cuda_hidden_budget", func(r *report) {
			p := r.Parity2B["cuda"]
			p.HiddenWithinBudget = false
			r.Parity2B["cuda"] = p
		}},
		{"p2b_cuda_hidden_max_abs", func(r *report) {
			p := r.Parity2B["cuda"]
			p.HiddenMaxAbsDiff = 2
			r.Parity2B["cuda"] = p
		}},
		{"p2b_cuda_hidden_mean", func(r *report) {
			p := r.Parity2B["cuda"]
			p.HiddenMeanAbsDiff = 0
			r.Parity2B["cuda"] = p
		}},
		{"p2b_cuda_hidden_excess", func(r *report) {
			p := r.Parity2B["cuda"]
			p.HiddenMaxExcessRatio = 0
			r.Parity2B["cuda"] = p
		}},
		{"p2b_cuda_hidden_cosine", func(r *report) {
			p := r.Parity2B["cuda"]
			p.HiddenCosine = 1
			r.Parity2B["cuda"] = p
		}},
		{"p2b_cuda_base_hidden_sha", func(r *report) {
			p := r.Parity2B["cuda"]
			p.BaselineHidden.HiddenSHA256 = zero
			r.Parity2B["cuda"] = p
		}},
		{"p2b_cuda_base_hidden_ref_abs", func(r *report) {
			p := r.Parity2B["cuda"]
			p.BaselineHidden.ReferenceAbsMax = 0
			r.Parity2B["cuda"] = p
		}},
		{"p2b_cuda_base_hidden_chunks", func(r *report) {
			p := r.Parity2B["cuda"]
			p.BaselineHidden.PrefillChunks = 1
			r.Parity2B["cuda"] = p
		}},
		{"p2b_cuda_cand_hidden_sha", func(r *report) {
			p := r.Parity2B["cuda"]
			p.CandidateHidden.HiddenSHA256 = zero
			r.Parity2B["cuda"] = p
		}},
		{"p2b_cuda_cand_metrics", func(r *report) {
			p := r.Parity2B["cuda"]
			p.CandidateHidden.Cosine = 0.9
			r.Parity2B["cuda"] = p
		}},
		{"p2b_cuda_cand_budget", func(r *report) {
			p := r.Parity2B["cuda"]
			p.CandidateHidden.WithinBudget = true
			r.Parity2B["cuda"] = p
		}},
		{"p2b_cuda_cand_error", func(r *report) {
			p := r.Parity2B["cuda"]
			p.CandidateHidden.Error = "x"
			r.Parity2B["cuda"] = p
		}},
		{"p2b_cuda_comparisons_len", func(r *report) {
			p := r.Parity2B["cuda"]
			p.Comparisons = p.Comparisons[:len(p.Comparisons)-1]
			r.Parity2B["cuda"] = p
		}},
		{"p2b_cuda_cmp_id", func(r *report) {
			p := r.Parity2B["cuda"]
			p.Comparisons[0].ID = "x"
			r.Parity2B["cuda"] = p
		}},
		{"p2b_cuda_cmp_base_sha", func(r *report) {
			p := r.Parity2B["cuda"]
			p.Comparisons[0].BaselineTokensSHA256 = zero
			r.Parity2B["cuda"] = p
		}},
		{"p2b_cuda_cmp_cand_sha", func(r *report) {
			p := r.Parity2B["cuda"]
			p.Comparisons[0].CandidateTokensSHA256 = zero
			r.Parity2B["cuda"] = p
		}},
		{"p2b_cuda_cmp_tokens_equal_flip", func(r *report) {
			p := r.Parity2B["cuda"]
			p.Comparisons[0].TokensEqual = !p.Comparisons[0].TokensEqual
			r.Parity2B["cuda"] = p
		}},
		{"p2b_cuda_cmp_tokens_close", func(r *report) {
			p := r.Parity2B["cuda"]
			p.Comparisons[0].TokensClose = false
			r.Parity2B["cuda"] = p
		}},
		{"p2b_cuda_cmp_finish", func(r *report) {
			p := r.Parity2B["cuda"]
			p.Comparisons[0].FinishEqual = false
			r.Parity2B["cuda"] = p
		}},
		{"p2b_cuda_cmp_prompt", func(r *report) {
			p := r.Parity2B["cuda"]
			p.Comparisons[0].PromptTokensEqual = false
			r.Parity2B["cuda"] = p
		}},
		{"p2b_cuda_cmp_image", func(r *report) {
			p := r.Parity2B["cuda"]
			p.Comparisons[0].ImageTokensEqual = false
			r.Parity2B["cuda"] = p
		}},
		{"p2b_cuda_cmp_base_chunks", func(r *report) {
			p := r.Parity2B["cuda"]
			p.Comparisons[0].BaselineChunks++
			r.Parity2B["cuda"] = p
		}},
		{"p2b_cuda_cmp_cand_chunks", func(r *report) {
			p := r.Parity2B["cuda"]
			p.Comparisons[0].CandidateChunks++
			r.Parity2B["cuda"] = p
		}},
		{"p2b_cuda_cmp_golden_close", func(r *report) {
			p := r.Parity2B["cuda"]
			p.Comparisons[0].GoldenTokenClose = false
			r.Parity2B["cuda"] = p
		}},
		{"p2b_cuda_cmp_golden_finish", func(r *report) {
			p := r.Parity2B["cuda"]
			p.Comparisons[0].GoldenFinishEqual = false
			r.Parity2B["cuda"] = p
		}},
		{"p2b_cuda_cmp_golden_count", func(r *report) {
			p := r.Parity2B["cuda"]
			p.Comparisons[0].GoldenCount++
			r.Parity2B["cuda"] = p
		}},
		{"p2b_cuda_cmp_want_count", func(r *report) {
			p := r.Parity2B["cuda"]
			p.Comparisons[0].WantCount++
			r.Parity2B["cuda"] = p
		}},
		{"p2b_cpu_policy", func(r *report) {
			p := r.Parity2B["cpu"]
			p.Policy = "require_gpu"
			r.Parity2B["cpu"] = p
		}},
		{"p2b_cpu_provider", func(r *report) {
			p := r.Parity2B["cpu"]
			p.Provider = "cuda"
			r.Parity2B["cpu"] = p
		}},
		{"p2b_cpu_chunk", func(r *report) {
			p := r.Parity2B["cpu"]
			p.ChunkTokens = 128
			r.Parity2B["cpu"] = p
		}},
		{"p2b_cpu_max_chunks", func(r *report) {
			p := r.Parity2B["cpu"]
			p.MaxPrefillChunks = 3
			r.Parity2B["cpu"] = p
		}},
		{"p2b_cpu_all_exact", func(r *report) {
			p := r.Parity2B["cpu"]
			p.AllTokensExact = false
			r.Parity2B["cpu"] = p
		}},
		{"p2b_cpu_base_hidden_sha", func(r *report) {
			p := r.Parity2B["cpu"]
			p.BaselineHidden.HiddenSHA256 = zero
			r.Parity2B["cpu"] = p
		}},
		{"p2b_cpu_cand_hidden_sha", func(r *report) {
			p := r.Parity2B["cpu"]
			p.CandidateHidden.HiddenSHA256 = zero
			r.Parity2B["cpu"] = p
		}},
		{"p2b_cpu_comparisons", func(r *report) {
			p := r.Parity2B["cpu"]
			p.Comparisons[0].TokensEqual = false
			r.Parity2B["cpu"] = p
		}},
		{"p4b_policy", func(r *report) { r.Parity4B.Policy = "cpu_only" }},
		{"p4b_provider", func(r *report) { r.Parity4B.Provider = "cpu" }},
		{"p4b_graph_base", func(r *report) { r.Parity4B.GraphContractBaseline = 4 }},
		{"p4b_graph_cand", func(r *report) { r.Parity4B.GraphContractCandidate = 3 }},
		{"p4b_chunk", func(r *report) { r.Parity4B.ChunkTokens = 256 }},
		{"p4b_prompts", func(r *report) { r.Parity4B.Prompts = 2 }},
		{"p4b_all_exact", func(r *report) { r.Parity4B.AllTokensExact = false }},
		{"p4b_all_finish", func(r *report) { r.Parity4B.AllFinishEqual = false }},
		{"p4b_all_prompt_image", func(r *report) { r.Parity4B.AllPromptImageEqual = false }},
		{"p4b_multichunk", func(r *report) { r.Parity4B.MultiChunkExecuted = false }},
		{"p4b_cmp_id", func(r *report) { r.Parity4B.Comparisons[0].ID = "x" }},
		{"p4b_cmp_tokens_equal", func(r *report) { r.Parity4B.Comparisons[0].TokensEqual = false }},
		{"p4b_cmp_finish", func(r *report) { r.Parity4B.Comparisons[0].FinishEqual = false }},
		{"p4b_cmp_prompt", func(r *report) { r.Parity4B.Comparisons[0].PromptEqual = false }},
		{"p4b_cmp_image", func(r *report) { r.Parity4B.Comparisons[0].ImageEqual = false }},
		{"p4b_cmp_base_chunks", func(r *report) { r.Parity4B.Comparisons[0].BaselineChunks++ }},
		{"p4b_cmp_cand_chunks", func(r *report) { r.Parity4B.Comparisons[0].CandidateChunks++ }},
		{"p4b_cmp_base_sha", func(r *report) { r.Parity4B.Comparisons[0].BaselineSHA256 = zero }},
		{"p4b_cmp_cand_sha", func(r *report) { r.Parity4B.Comparisons[0].CandidateSHA256 = zero }},
		{"p4b_cmp_len", func(r *report) { r.Parity4B.Comparisons = r.Parity4B.Comparisons[:2] }},
		{"long_ref_prompt", func(r *report) { r.LongContext4B.Phase39ReferencePromptTokens++ }},
		{"long_ref_tokens", func(r *report) { r.LongContext4B.Phase39ReferenceTokens = []int{785, 2169} }},
		{"long_ref_wall", func(r *report) { r.LongContext4B.Phase39ReferenceWallSeconds++ }},
		{"long_ref_peak", func(r *report) { r.LongContext4B.Phase39ReferencePeakMiB++ }},
		{"long_child_success", func(r *report) { r.LongContext4B.Child.Success = false }},
		{"long_child_error", func(r *report) { r.LongContext4B.Child.Error = "x" }},
		{"long_child_graph", func(r *report) { r.LongContext4B.Child.GraphContract = 3 }},
		{"long_child_provider", func(r *report) { r.LongContext4B.Child.Provider = "cpu" }},
		{"long_child_strict", func(r *report) { r.LongContext4B.Child.StrictEP = false }},
		{"long_child_cuda", func(r *report) { r.LongContext4B.Child.CudaInitialized = false }},
		{"long_child_variant", func(r *report) { r.LongContext4B.Child.Variant = "fp32" }},
		{"long_child_activation", func(r *report) { r.LongContext4B.Child.ActivationDType = "float32" }},
		{"long_child_repeat", func(r *report) { r.LongContext4B.Child.Repeat++ }},
		{"long_child_chunk", func(r *report) { r.LongContext4B.Child.ChunkTokens++ }},
		{"long_child_max_new", func(r *report) { r.LongContext4B.Child.MaxNewTokens++ }},
		{"long_child_prompt", func(r *report) { r.LongContext4B.Child.PromptTokens++ }},
		{"long_child_image", func(r *report) { r.LongContext4B.Child.ImageTokens++ }},
		{"long_child_generated", func(r *report) { r.LongContext4B.Child.GeneratedTokens++ }},
		{"long_child_chunks", func(r *report) { r.LongContext4B.Child.PrefillChunks++ }},
		{"long_child_finish", func(r *report) { r.LongContext4B.Child.FinishReason = "stop" }},
		{"long_child_tokens", func(r *report) { r.LongContext4B.Child.Tokens = []int{785, 2169} }},
		{"long_child_tokens_sha", func(r *report) { r.LongContext4B.Child.TokensSHA256 = zero }},
		{"long_child_match", func(r *report) { r.LongContext4B.Child.TokensMatchPhase39 = false }},
		{"long_child_prompt_match", func(r *report) { r.LongContext4B.Child.PromptTokensMatch = false }},
		{"long_child_init_ms_zero", func(r *report) { r.LongContext4B.Child.EngineInitMS = 0 }},
		{"long_child_total_ms_zero", func(r *report) { r.LongContext4B.Child.TotalMS = 0 }},
		{"long_child_prefill_ms_zero", func(r *report) { r.LongContext4B.Child.PrefillMS = 0 }},
		{"long_child_decode_ms_zero", func(r *report) { r.LongContext4B.Child.DecodeMS = 0 }},
		{"long_child_phase_sum", func(r *report) {
			r.LongContext4B.Child.PrefillMS = r.LongContext4B.Child.TotalMS
			r.LongContext4B.Child.DecodeMS = 1
		}},
		{"long_gpu_sampler", func(r *report) { r.LongContext4B.GPUMemory.Sampler = "x" }},
		{"long_gpu_interval", func(r *report) { r.LongContext4B.GPUMemory.IntervalMS++ }},
		{"long_gpu_samples", func(r *report) { r.LongContext4B.GPUMemory.Samples = 0 }},
		{"long_gpu_idle", func(r *report) { r.LongContext4B.GPUMemory.IdleBeforeMiB = 0 }},
		{"long_gpu_peak_zero", func(r *report) { r.LongContext4B.GPUMemory.PeakMiB = 0 }},
		{"long_gpu_peak_shift", func(r *report) { r.LongContext4B.GPUMemory.PeakMiB++ }},
		{"long_gpu_post", func(r *report) { r.LongContext4B.GPUMemory.PostMiB = 0 }},
		{"long_gpu_error", func(r *report) { r.LongContext4B.GPUMemory.SamplerError = "x" }},
		{"long_gpu_peak_below_idle", func(r *report) {
			r.LongContext4B.GPUMemory.IdleBeforeMiB = r.LongContext4B.GPUMemory.PeakMiB + 1
		}},
		{"long_completed", func(r *report) { r.LongContext4B.Completed = false }},
		{"long_matches", func(r *report) { r.LongContext4B.MatchesPhase39Tokens = false }},
		{"long_wall_flag", func(r *report) { r.LongContext4B.WallFasterThanPhase39 = false }},
		{"long_peak_flag", func(r *report) { r.LongContext4B.PeakLowerThanPhase39 = false }},
		{"limitations_len", func(r *report) { r.Limitations = r.Limitations[:len(r.Limitations)-1] }},
		{"limitations_extra", func(r *report) { r.Limitations = append(r.Limitations, "x") }},
		{"gate_len", func(r *report) { r.GateChecks = r.GateChecks[:len(r.GateChecks)-1] }},
		{"gate_id", func(r *report) { r.GateChecks[0].ID = "x" }},
		{"gate_detail", func(r *report) { r.GateChecks[0].Detail = "x" }},
		{"gate_failed", func(r *report) { r.GateChecks[0].Passed = false }},
		{"gate_duplicate", func(r *report) { r.GateChecks[1].ID = r.GateChecks[0].ID }},
		{"gate_all_passed", func(r *report) { r.GateAllPassed = false }},
		{"top_recommended", func(r *report) { r.Recommended = false }},
		{"top_adopted", func(r *report) { r.Adopted = true }},
		{"top_adoption_status", func(r *report) { r.AdoptionStatus = "adopted" }},
		{"top_published_modified", func(r *report) { r.PublishedArtifactModified = true }},
	}
	for i := range expectedLimitations {
		idx := i
		mutations = append(mutations, struct {
			name string
			edit func(*report)
		}{name: fmt.Sprintf("limitations_index_%d", idx), edit: func(r *report) { r.Limitations[idx] = "x" }})
	}
	for _, m := range mutations {
		r := cloneReport(t, base)
		m.edit(r)
		if err := validateReport(r); err == nil {
			t.Errorf("mutation %s was not rejected", m.name)
		}
	}
	t.Logf("rejected %d report mutations", len(mutations))
}

func TestManifestBinding(t *testing.T) {
	p := resolveRepoFile(t, defaultReportPath)
	m2 := resolveRepoFile(t, "models/vlm/wevisone-vl-2b-onnx/manifest.json")
	m4 := resolveRepoFile(t, "models/vlm/qwen3-vl-4b-onnx/manifest.json")
	sha2 := "671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188"
	sha4 := "5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782"
	if err := run(p, reportSHA256, m2, sha2, m4, sha4, "", ""); err != nil {
		t.Fatalf("run with bound manifests: %v", err)
	}
	if err := run(p, strings.Repeat("0", 64), m2, sha2, m4, sha4, "", ""); err == nil {
		t.Fatalf("run accepted wrong report sha")
	}
	if err := run(p, reportSHA256, m2, strings.Repeat("0", 64), m4, sha4, "", ""); err == nil {
		t.Fatalf("run accepted wrong 2b manifest expected sha")
	}
	if err := run(p, reportSHA256, m2, sha2, m4, strings.Repeat("0", 64), "", ""); err == nil {
		t.Fatalf("run accepted wrong 4b manifest expected sha")
	}
	if err := run(p, reportSHA256, "", sha2, "", "", "", ""); err == nil {
		t.Fatalf("run accepted expected sha without manifest")
	}
	raw2, err := os.ReadFile(m2)
	if err != nil {
		t.Fatalf("read 2b manifest: %v", err)
	}
	raw4, err := os.ReadFile(m4)
	if err != nil {
		t.Fatalf("read 4b manifest: %v", err)
	}
	_, _, rep := loadFrozenReport(t)
	dir := t.TempDir()
	bad := filepath.Join(dir, "bad-manifest.json")
	if err := os.WriteFile(bad, append(append([]byte{}, raw2...), ' '), 0o644); err != nil {
		t.Fatalf("write tampered 2b manifest: %v", err)
	}
	if err := run(p, reportSHA256, bad, sha2, m4, sha4, "", ""); err == nil {
		t.Fatalf("run accepted tampered 2b manifest file")
	}
	if err := os.WriteFile(bad, append(append([]byte{}, raw4...), ' '), 0o644); err != nil {
		t.Fatalf("write tampered 4b manifest: %v", err)
	}
	if err := run(p, reportSHA256, m2, sha2, bad, sha4, "", ""); err == nil {
		t.Fatalf("run accepted tampered 4b manifest file")
	}
	// Mutation of manifest structures through the documented binding fields.
	var doc2 manifestDoc
	if err := json.Unmarshal(raw2, &doc2); err != nil {
		t.Fatalf("parse 2b manifest: %v", err)
	}
	clones := []struct {
		name string
		edit func(*manifestDoc)
	}{
		{"family", func(m *manifestDoc) { m.VLM.ModelFamily = "x" }},
		{"revision", func(m *manifestDoc) { m.VLM.ModelRevision = "x" }},
		{"weights", func(m *manifestDoc) { m.VLM.WeightsSHA256 = strings.Repeat("0", 64) }},
		{"graph", func(m *manifestDoc) { m.VLM.GraphContractVersion = float64(4) }},
		{"active_variant", func(m *manifestDoc) { m.VLM.Quantization.ActiveVariant = "fp16" }},
		{"missing_fp32", func(m *manifestDoc) { delete(m.VLM.Quantization.Variants, "fp32") }},
		{"missing_fp16", func(m *manifestDoc) { delete(m.VLM.Quantization.Variants, "fp16") }},
		{"int8_published", func(m *manifestDoc) { m.VLM.Quantization.Variants["int8-qdq"] = map[string]any{} }},
		{"decoder_missing", func(m *manifestDoc) { delete(m.VLM.Files, "fp16/decoder.onnx") }},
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
		{"data_missing", func(m *manifestDoc) { delete(m.VLM.Files, "fp16/decoder.onnx.data") }},
		{"data_sha", func(m *manifestDoc) {
			f := m.VLM.Files["fp16/decoder.onnx.data"]
			f.SHA256 = strings.Repeat("0", 64)
			m.VLM.Files["fp16/decoder.onnx.data"] = f
		}},
		{"data_bytes", func(m *manifestDoc) {
			f := m.VLM.Files["fp16/decoder.onnx.data"]
			f.Bytes++
			m.VLM.Files["fp16/decoder.onnx.data"] = f
		}},
	}
	var repDoc report
	rawReport, err := os.ReadFile(p)
	if err != nil {
		t.Fatalf("read report: %v", err)
	}
	if err := strictDecode(rawReport, &repDoc); err != nil {
		t.Fatalf("decode report: %v", err)
	}
	for _, c := range clones {
		b, err := json.Marshal(&doc2)
		if err != nil {
			t.Fatalf("marshal manifest clone: %v", err)
		}
		var mc manifestDoc
		if err := json.Unmarshal(b, &mc); err != nil {
			t.Fatalf("unmarshal manifest clone: %v", err)
		}
		c.edit(&mc)
		if err := bindPublishedManifest("2b", m2, sha2, &repDoc); err != nil {
			t.Fatalf("baseline bind failed before %s: %v", c.name, err)
		}
		// Bind against a temp file containing the mutated manifest while keeping the report's expected SHA check bypassed.
		mb, err := json.Marshal(&mc)
		if err != nil {
			t.Fatalf("marshal mutated manifest: %v", err)
		}
		tmp := filepath.Join(dir, c.name+".json")
		if err := os.WriteFile(tmp, mb, 0o644); err != nil {
			t.Fatalf("write mutated manifest: %v", err)
		}
		if err := bindPublishedManifest("2b", tmp, "", &repDoc); err == nil {
			t.Errorf("manifest mutation %s was not rejected", c.name)
		}
	}
	_ = rep
}

func TestSourceManifestBinding(t *testing.T) {
	p := resolveRepoFile(t, defaultReportPath)
	sm := resolveRepoFile(t, "tools/vlm_m47/out/phase47_source_manifest.txt")
	root := resolveRepoFile(t, "go.mod")
	root = filepath.Dir(root)
	raw, err := os.ReadFile(p)
	if err != nil {
		t.Fatalf("read report: %v", err)
	}
	var rep report
	if err := strictDecode(raw, &rep); err != nil {
		t.Fatalf("decode report: %v", err)
	}
	if err := validateSourceManifest(sm, &rep, root); err != nil {
		t.Fatalf("validate source manifest: %v", err)
	}
	if err := run(p, reportSHA256, "", "", "", "", sm, root); err != nil {
		t.Fatalf("run with source manifest: %v", err)
	}
	if err := run(p, reportSHA256, "", "", "", "", sm, ""); err != nil {
		t.Fatalf("run source manifest without repo root: %v", err)
	}
	if err := run(p, reportSHA256, "", "", "", "", sm, filepath.Join(root, "vision")); err == nil {
		t.Fatalf("run accepted wrong repo root")
	}
	smRaw, err := os.ReadFile(sm)
	if err != nil {
		t.Fatalf("read source manifest: %v", err)
	}
	dir := t.TempDir()
	bad := filepath.Join(dir, "source-manifest.txt")
	tampered := strings.Replace(string(smRaw), "\n", "\n#", 1)
	if err := os.WriteFile(bad, []byte(tampered), 0o644); err != nil {
		t.Fatalf("write tampered source manifest: %v", err)
	}
	if err := validateSourceManifest(bad, &rep, ""); err == nil {
		t.Fatalf("accepted tampered source manifest header")
	}
	lines := strings.Split(string(smRaw), "\n")
	changed := false
	for i, line := range lines {
		if strings.HasSuffix(line, "  vision/vlm/engine.go") {
			parts := strings.SplitN(line, "  ", 2)
			parts[0] = strings.Repeat("0", 64)
			lines[i] = parts[0] + "  " + parts[1]
			changed = true
			break
		}
	}
	if !changed {
		t.Fatalf("source manifest missing engine.go entry")
	}
	if err := os.WriteFile(bad, []byte(strings.Join(lines, "\n")), 0o644); err != nil {
		t.Fatalf("write source manifest with changed file hash: %v", err)
	}
	if err := validateSourceManifest(bad, &rep, ""); err == nil {
		t.Fatalf("accepted source manifest with mismatched entry/aggregate")
	}
	if err := os.WriteFile(bad, smRaw, 0o644); err != nil {
		t.Fatalf("write source manifest copy: %v", err)
	}
	if err := validateSourceManifest(bad, &rep, root); err != nil {
		t.Fatalf("copied source manifest rejected: %v", err)
	}
	// Wrong report runtime source hash must fail even if manifest aggregate is valid.
	badRep := cloneReport(t, &rep)
	f := badRep.RuntimeSources["vision/vlm/engine.go"]
	f.SHA256 = strings.Repeat("0", 64)
	badRep.RuntimeSources["vision/vlm/engine.go"] = f
	if err := validateSourceManifest(sm, badRep, ""); err == nil {
		t.Fatalf("accepted report runtime source hash mismatch")
	}
}

func TestHelpers(t *testing.T) {
	if got := intsSHA256([]int{785, 2168}); got != "1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6" {
		t.Fatalf("intsSHA256(785,2168)=%s", got)
	}
	if got := intsSHA256(nil); got != "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855" {
		t.Fatalf("empty ints sha=%s", got)
	}
	if !shapeMatches([]any{"B", "mask_len"}, "B", "mask_len") || shapeMatches([]any{"B", "capacity"}, "B", "mask_len") {
		t.Fatalf("shapeMatches mismatch")
	}
}
