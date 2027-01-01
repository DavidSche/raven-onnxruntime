package main

import (
	"encoding/json"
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
	if int64(len(raw)) != reportBytes {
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
	if err := validateReport(*r); err != nil {
		t.Fatalf("validateReport: %v", err)
	}
	exp, err := expectedReport()
	if err != nil {
		t.Fatalf("expectedReport: %v", err)
	}
	if err := validateReport(exp); err != nil {
		t.Fatalf("validateReport expected: %v", err)
	}
}

func TestStrictDecodeRejectsUnknownAndTrailing(t *testing.T) {
	_, raw, _ := loadFrozenReport(t)
	var r report
	withUnknown := append([]byte(`{"unexpected_phase48_field":true,`), raw[1:]...)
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
		{"generated_at", func(r *report) { r.GeneratedAt = "2027-01-01T00:00:00Z" }},
		{"runner_prefix", func(r *report) { r.RunnerPrefix = "x" }},
		{"method", func(r *report) { r.Method = "x" }},
		{"gate_all_passed", func(r *report) { r.GateAllPassed = false }},
		{"recommended", func(r *report) { r.Recommended = false }},
		{"adopted", func(r *report) { r.Adopted = true }},
		{"published_artifact_modified", func(r *report) { r.PublishedArtifactModified = true }},
		{"production_default_changed", func(r *report) { r.ProductionDefaultChanged = true }},
		{"adoption_status", func(r *report) { r.AdoptionStatus = "x" }},
		{"limitations_empty_list", func(r *report) { r.Limitations = nil }},
		{"limitations_remove_one", func(r *report) { r.Limitations = r.Limitations[:len(r.Limitations)-1] }},
		{"limitations_blank", func(r *report) { r.Limitations[0] = " " }},
		{"limitations_edit", func(r *report) { r.Limitations[0] = "x" }},
		{"host_os", func(r *report) { r.Host.OS = "linux" }},
		{"host_arch", func(r *report) { r.Host.Arch = "arm64" }},
		{"host_cpus", func(r *report) { r.Host.LogicalCPUs++ }},
		{"host_go_version", func(r *report) { r.Host.GoVersion = "go1.0" }},
		{"host_gpu_name", func(r *report) { r.Host.GPUName = "x" }},
		{"host_gpu_total", func(r *report) { r.Host.GPUTotalMemoryMiB++ }},
		{"host_gpu_driver", func(r *report) { r.Host.GPUDriverVersion = "x" }},
		{"config_model_family", func(r *report) { r.Config.ModelFamily = "x" }},
		{"config_model_revision", func(r *report) { r.Config.ModelRevision = "x" }},
		{"config_weights", func(r *report) { r.Config.WeightsSHA256 = zero }},
		{"config_variant", func(r *report) { r.Config.Variant = "fp32" }},
		{"config_precision", func(r *report) { r.Config.Precision = "fp32" }},
		{"config_threshold", func(r *report) { r.Config.ThresholdVersion = "x" }},
		{"config_graph_baseline", func(r *report) { r.Config.GraphContractBaseline = 4 }},
		{"config_graph_candidate", func(r *report) { r.Config.GraphContractCandidate = 3 }},
		{"config_fixture_name", func(r *report) { r.Config.FixtureName = "x" }},
		{"config_fixture_sha", func(r *report) { r.Config.FixtureSHA256 = zero }},
		{"config_prompt_prefix", func(r *report) { r.Config.PromptPrefix = "x" }},
		{"config_prompt_suffix", func(r *report) { r.Config.PromptSuffix = "x" }},
		{"config_exact_filler", func(r *report) { r.Config.ExactPromptFiller = "x" }},
		{"config_exact_repeat", func(r *report) { r.Config.ExactPromptRepeat = 2701 }},
		{"config_exact_tokens", func(r *report) { r.Config.ExactPromptTokens = 8189 }},
		{"config_repeat_matrix", func(r *report) { r.Config.RepeatMatrix = []int{2000, 2200} }},
		{"config_chunk_tokens", func(r *report) { r.Config.ChunkTokens = []int{256, 512} }},
		{"config_paired_chunks", func(r *report) { r.Config.PairedBaselineChunks = []int{256, 512} }},
		{"config_runs_per_case", func(r *report) { r.Config.RunsPerCase = 2 }},
		{"config_max_new", func(r *report) { r.Config.MaxNewTokens = 3 }},
		{"config_max_text_len", func(r *report) { r.Config.MaxTextLen = 4096 }},
		{"config_system_prompt", func(r *report) { r.Config.SystemPrompt = "x" }},
		{"config_gpu_interval", func(r *report) { r.Config.GPUIntervalMS = 50 }},
		{"published_model_dir", func(r *report) { r.PublishedArtifact.ModelDir = "x" }},
		{"published_manifest_sha", func(r *report) { r.PublishedArtifact.Manifest.SHA256 = zero }},
		{"published_manifest_bytes", func(r *report) { r.PublishedArtifact.Manifest.Bytes++ }},
		{"published_active_variant", func(r *report) { r.PublishedArtifact.ActiveVariant = "fp32" }},
		{"published_variant", func(r *report) { r.PublishedArtifact.Variant = "fp32" }},
		{"published_decoder_rel", func(r *report) { r.PublishedArtifact.DecoderRel = "x" }},
		{"published_decoder_sha", func(r *report) { r.PublishedArtifact.Decoder.SHA256 = zero }},
		{"published_decoder_bytes", func(r *report) { r.PublishedArtifact.Decoder.Bytes++ }},
		{"published_data_rel", func(r *report) { r.PublishedArtifact.DecoderDataRel = "x" }},
		{"published_data_sha", func(r *report) { r.PublishedArtifact.DecoderData.SHA256 = zero }},
		{"published_data_bytes", func(r *report) { r.PublishedArtifact.DecoderData.Bytes++ }},
		{"published_graph", func(r *report) { r.PublishedArtifact.GraphContractVersion = 4 }},
		{"published_unchanged_manifest", func(r *report) { r.PublishedArtifact.ManifestUnchanged = false }},
		{"published_unchanged_decoder", func(r *report) { r.PublishedArtifact.DecoderUnchanged = false }},
		{"published_unchanged_data", func(r *report) { r.PublishedArtifact.DataUnchanged = false }},
		{"candidate_model_dir", func(r *report) { r.CandidateArtifact.ModelDir = "x" }},
		{"candidate_manifest_sha", func(r *report) { r.CandidateArtifact.Manifest.SHA256 = zero }},
		{"candidate_manifest_bytes", func(r *report) { r.CandidateArtifact.Manifest.Bytes++ }},
		{"candidate_active_variant", func(r *report) { r.CandidateArtifact.ActiveVariant = "fp32" }},
		{"candidate_variant", func(r *report) { r.CandidateArtifact.Variant = "fp32" }},
		{"candidate_decoder_rel", func(r *report) { r.CandidateArtifact.DecoderRel = "x" }},
		{"candidate_decoder_sha", func(r *report) { r.CandidateArtifact.Decoder.SHA256 = zero }},
		{"candidate_decoder_bytes", func(r *report) { r.CandidateArtifact.Decoder.Bytes++ }},
		{"candidate_data_rel", func(r *report) { r.CandidateArtifact.DecoderDataRel = "x" }},
		{"candidate_data_sha", func(r *report) { r.CandidateArtifact.DecoderData.SHA256 = zero }},
		{"candidate_data_bytes", func(r *report) { r.CandidateArtifact.DecoderData.Bytes++ }},
		{"candidate_graph", func(r *report) { r.CandidateArtifact.GraphContractVersion = 3 }},
		{"candidate_unchanged_manifest", func(r *report) { r.CandidateArtifact.ManifestUnchanged = false }},
		{"candidate_unchanged_decoder", func(r *report) { r.CandidateArtifact.DecoderUnchanged = false }},
		{"candidate_unchanged_data", func(r *report) { r.CandidateArtifact.DataUnchanged = false }},
		{"conv_record_sha", func(r *report) { r.ConversionEvidence.RecordSHA256 = zero }},
		{"conv_record_bytes", func(r *report) { r.ConversionEvidence.RecordBytes++ }},
		{"conv_schema", func(r *report) { r.ConversionEvidence.Schema = "x" }},
		{"conv_variant", func(r *report) { r.ConversionEvidence.Variant = "fp32" }},
		{"conv_in", func(r *report) { r.ConversionEvidence.GraphContractVersionIn = 4 }},
		{"conv_out", func(r *report) { r.ConversionEvidence.GraphContractVersionOut = 3 }},
		{"conv_source_manifest_sha", func(r *report) { r.ConversionEvidence.SourceManifestSHA256 = zero }},
		{"conv_source_manifest_bytes", func(r *report) { r.ConversionEvidence.SourceManifestBytes++ }},
		{"conv_output_manifest_sha", func(r *report) { r.ConversionEvidence.OutputManifestSHA256 = zero }},
		{"conv_output_manifest_bytes", func(r *report) { r.ConversionEvidence.OutputManifestBytes++ }},
		{"conv_source_decoder_sha", func(r *report) { r.ConversionEvidence.SourceDecoderSHA256 = zero }},
		{"conv_source_decoder_bytes", func(r *report) { r.ConversionEvidence.SourceDecoderBytes++ }},
		{"conv_output_decoder_sha", func(r *report) { r.ConversionEvidence.OutputDecoderSHA256 = zero }},
		{"conv_output_decoder_bytes", func(r *report) { r.ConversionEvidence.OutputDecoderBytes++ }},
		{"conv_data_rel", func(r *report) { r.ConversionEvidence.DecoderDataRel = "x" }},
		{"conv_data_sha", func(r *report) { r.ConversionEvidence.DecoderDataSHA256 = zero }},
		{"conv_data_bytes", func(r *report) { r.ConversionEvidence.DecoderDataBytes++ }},
		{"conv_scatter", func(r *report) { r.ConversionEvidence.OutputScatterNDNodes = 1 }},
		{"conv_dynamic", func(r *report) { r.ConversionEvidence.OutputDynamicKVNodes = 71 }},
		{"conv_axis", func(r *report) { r.ConversionEvidence.ConcatAxis = 1 }},
		{"conv_transformation", func(r *report) { r.ConversionEvidence.Transformation = "x" }},
		{"conv_published_modified", func(r *report) { r.ConversionEvidence.PublishedArtifactModify = true }},
		{"conv_source_bindings", func(r *report) { r.ConversionEvidence.SourceBindingsMatch = false }},
		{"conv_candidate_bindings", func(r *report) { r.ConversionEvidence.CandidateBindingsMatch = false }},
		{"runtime_engine_sha", func(r *report) {
			f := r.RuntimeSources["vision/vlm/engine.go"]
			f.SHA256 = zero
			r.RuntimeSources["vision/vlm/engine.go"] = f
		}},
		{"runtime_engine_bytes", func(r *report) {
			f := r.RuntimeSources["vision/vlm/engine.go"]
			f.Bytes++
			r.RuntimeSources["vision/vlm/engine.go"] = f
		}},
		{"runtime_missing", func(r *report) { delete(r.RuntimeSources, "vision/vlm/engine.go") }},
		{"runtime_extra", func(r *report) { r.RuntimeSources["extra.go"] = fileHash{SHA256: zero, Bytes: 1} }},
		{"ref_prompt_tokens", func(r *report) { r.Reference.Phase39PromptTokens = 7585 }},
		{"ref_tokens", func(r *report) { r.Reference.Phase39Tokens = []int{785, 2169} }},
		{"ref_phase39_wall", func(r *report) { r.Reference.Phase39WallSeconds = 1 }},
		{"ref_phase39_peak", func(r *report) { r.Reference.Phase39PeakMiB++ }},
		{"ref_phase47_wall", func(r *report) { r.Reference.Phase47WallSeconds = 1 }},
		{"ref_phase47_peak", func(r *report) { r.Reference.Phase47PeakMiB++ }},
		{"ref_phase47_chunk", func(r *report) { r.Reference.Phase47ChunkTokens = 512 }},
		{"ref_cliff_factor", func(r *report) { r.Reference.ExistingChunkCliffFactor = 4 }},
		{"ref_default_chunk", func(r *report) { r.Reference.ProductionDefaultChunkToken = 512 }},
		{"ref_default_changed", func(r *report) { r.Reference.ProductionDefaultChanged = true }},
		{"cases_remove", func(r *report) { r.Cases = r.Cases[:len(r.Cases)-1] }},
		{"case_id", func(r *report) { r.Cases[0].ID = "x" }},
		{"case_group", func(r *report) { r.Cases[0].Group = "x" }},
		{"case_role", func(r *report) { r.Cases[0].Role = "baseline_v3" }},
		{"case_prompt_kind", func(r *report) { r.Cases[0].PromptKind = "exact_8190" }},
		{"case_repeat", func(r *report) { r.Cases[0].Repeat = 2001 }},
		{"case_target_tokens", func(r *report) { r.Cases[0].TargetPromptTokens++ }},
		{"case_chunk_tokens", func(r *report) { r.Cases[0].ChunkTokens = 512 }},
		{"case_expected_chunks", func(r *report) { r.Cases[0].ExpectedChunks++ }},
		{"case_max_new", func(r *report) { r.Cases[0].MaxNewTokens = 3 }},
		{"case_graph", func(r *report) { r.Cases[0].GraphContractVersion = 3 }},
		{"case_provider", func(r *report) { r.Cases[0].Provider = "cpu" }},
		{"case_strict_ep", func(r *report) { r.Cases[0].StrictEP = false }},
		{"case_cuda_init", func(r *report) { r.Cases[0].CUDAInitialized = false }},
		{"case_fallback", func(r *report) { r.Cases[0].FallbackReason = "x" }},
		{"case_variant", func(r *report) { r.Cases[0].Variant = "fp32" }},
		{"case_activation", func(r *report) { r.Cases[0].ActivationDType = "float32" }},
		{"case_hash_verify", func(r *report) { r.Cases[0].HashVerifyEnabled = false }},
		{"case_engine_init", func(r *report) { r.Cases[0].EngineInitMS = 0 }},
		{"case_prompt_tokens", func(r *report) { r.Cases[0].PromptTokens++ }},
		{"case_image_tokens", func(r *report) { r.Cases[0].ImageTokens++ }},
		{"case_text_tokens", func(r *report) { r.Cases[0].TextPromptTokens++ }},
		{"case_generated_tokens", func(r *report) { r.Cases[0].GeneratedTokens = 1 }},
		{"case_prefill_chunks", func(r *report) { r.Cases[0].PrefillChunks-- }},
		{"case_finish_reason", func(r *report) { r.Cases[0].FinishReason = "stop" }},
		{"case_tokens", func(r *report) { r.Cases[0].Tokens[0] = 1 }},
		{"case_tokens_sha", func(r *report) { r.Cases[0].TokensSHA256 = zero }},
		{"case_prefill_ms", func(r *report) { r.Cases[0].PrefillMS = 0 }},
		{"case_decode_ms", func(r *report) { r.Cases[0].DecodeMS = -1 }},
		{"case_total_ms", func(r *report) { r.Cases[0].TotalMS = 0 }},
		{"case_wall", func(r *report) { r.Cases[0].WallSeconds = 0 }},
		{"case_completed", func(r *report) { r.Cases[0].Completed = false }},
		{"case_error", func(r *report) { r.Cases[0].Error = "x" }},
		{"case_gpu_sampler", func(r *report) { r.Cases[0].GPUMemory.Sampler = "x" }},
		{"case_gpu_interval", func(r *report) { r.Cases[0].GPUMemory.IntervalMS = 50 }},
		{"case_gpu_samples", func(r *report) { r.Cases[0].GPUMemory.Samples = 0 }},
		{"case_gpu_idle", func(r *report) { r.Cases[0].GPUMemory.IdleBeforeMiB = 0 }},
		{"case_gpu_peak", func(r *report) { r.Cases[0].GPUMemory.PeakMiB = 0 }},
		{"case_gpu_post", func(r *report) { r.Cases[0].GPUMemory.PostMiB++ }},
		{"case_gpu_error", func(r *report) { r.Cases[0].GPUMemory.SamplerError = "x" }},
		{"baseline_graph", func(r *report) { r.Cases[len(r.Cases)-1].GraphContractVersion = 4 }},
		{"exact_finish", func(r *report) {
			for i := range r.Cases {
				if r.Cases[i].PromptKind == "exact_8190" {
					r.Cases[i].FinishReason = "stop"
					break
				}
			}
		}},
		{"exact_tokens_differ", func(r *report) {
			for i := range r.Cases {
				if r.Cases[i].PromptKind == "exact_8190" {
					r.Cases[i].Tokens[0] = 1
					break
				}
			}
		}},
		{"analysis_paired_remove", func(r *report) { r.Analysis.Paired = r.Analysis.Paired[:1] }},
		{"analysis_paired_chunk", func(r *report) { r.Analysis.Paired[0].ChunkTokens = 256 }},
		{"analysis_paired_baseline_id", func(r *report) { r.Analysis.Paired[0].BaselineID = "x" }},
		{"analysis_paired_candidate_id", func(r *report) { r.Analysis.Paired[0].CandidateID = "x" }},
		{"analysis_paired_baseline_ms", func(r *report) { r.Analysis.Paired[0].BaselineTotalMS = 0 }},
		{"analysis_paired_candidate_ms", func(r *report) { r.Analysis.Paired[0].CandidateTotalMS = 0 }},
		{"analysis_paired_speedup", func(r *report) { r.Analysis.Paired[0].Speedup = 1 }},
		{"analysis_paired_tokens_equal", func(r *report) { r.Analysis.Paired[0].TokensEqual = false }},
		{"analysis_paired_prompt_equal", func(r *report) { r.Analysis.Paired[0].PromptTokensEqual = false }},
		{"analysis_paired_baseline_peak", func(r *report) { r.Analysis.Paired[0].BaselinePeakMiB = 0 }},
		{"analysis_paired_candidate_peak", func(r *report) { r.Analysis.Paired[0].CandidatePeakMiB = 0 }},
		{"analysis_paired_faster", func(r *report) { r.Analysis.Paired[0].CandidateFaster = false }},
		{"analysis_summaries_remove", func(r *report) { r.Analysis.ChunkSummaries = r.Analysis.ChunkSummaries[:3] }},
		{"analysis_summary_kind", func(r *report) { r.Analysis.ChunkSummaries[0].PromptKind = "x" }},
		{"analysis_summary_repeat", func(r *report) { r.Analysis.ChunkSummaries[0].Repeat++ }},
		{"analysis_summary_target", func(r *report) { r.Analysis.ChunkSummaries[0].TargetPromptTokens++ }},
		{"analysis_summary_points", func(r *report) { r.Analysis.ChunkSummaries[0].Points = nil }},
		{"analysis_point_chunk", func(r *report) { r.Analysis.ChunkSummaries[0].Points[0].ChunkTokens = 1 }},
		{"analysis_point_id", func(r *report) { r.Analysis.ChunkSummaries[0].Points[0].CaseID = "x" }},
		{"analysis_point_completed", func(r *report) { r.Analysis.ChunkSummaries[0].Points[0].Completed = false }},
		{"analysis_point_ms", func(r *report) { r.Analysis.ChunkSummaries[0].Points[0].TotalMS = 0 }},
		{"analysis_point_peak", func(r *report) { r.Analysis.ChunkSummaries[0].Points[0].PeakMiB = 0 }},
		{"analysis_point_tokens", func(r *report) { r.Analysis.ChunkSummaries[0].Points[0].Tokens[0] = 1 }},
		{"analysis_summary_fastest_chunk", func(r *report) { r.Analysis.ChunkSummaries[0].FastestChunk = 1 }},
		{"analysis_summary_fastest_ms", func(r *report) { r.Analysis.ChunkSummaries[0].FastestTotalMS = 0 }},
		{"analysis_summary_slowest_chunk", func(r *report) { r.Analysis.ChunkSummaries[0].SlowestChunk = 1 }},
		{"analysis_summary_slowest_ms", func(r *report) { r.Analysis.ChunkSummaries[0].SlowestTotalMS = 0 }},
		{"analysis_summary_ratio", func(r *report) { r.Analysis.ChunkSummaries[0].MaxMinRatio = 4 }},
		{"analysis_max_ratio_zero", func(r *report) { r.Analysis.MaxChunkRatio = 0 }},
		{"analysis_max_ratio_high", func(r *report) { r.Analysis.MaxChunkRatio = 4 }},
		{"analysis_phase39_tokens", func(r *report) { r.Analysis.Phase39Tokens = []int{1, 2} }},
		{"analysis_phase47_ms", func(r *report) { r.Analysis.Phase47ReferenceMS = 0 }},
		{"analysis_phase39_ms", func(r *report) { r.Analysis.Phase39ReferenceMS = 0 }},
		{"analysis_only_paired", func(r *report) { r.Analysis.OnlyPairedBaselines = false }},
		{"gates_remove", func(r *report) { r.GateChecks = r.GateChecks[:len(r.GateChecks)-1] }},
		{"gate_id", func(r *report) { r.GateChecks[0].ID = "x" }},
		{"gate_passed", func(r *report) { r.GateChecks[0].Passed = false }},
		{"gate_detail_empty", func(r *report) { r.GateChecks[0].Detail = "" }},
		{"gate_detail_changed", func(r *report) { r.GateChecks[0].Detail = "x" }},
		{"gate_duplicate_id", func(r *report) { r.GateChecks[1].ID = r.GateChecks[0].ID }},
	}
	for _, m := range mutations {
		clone := cloneReport(t, base)
		m.edit(clone)
		if err := validateReport(*clone); err == nil {
			t.Errorf("mutation %s was not rejected", m.name)
		}
	}
	t.Logf("rejected %d report mutations", len(mutations))
}

func TestManifestBinding(t *testing.T) {
	p := resolveRepoFile(t, defaultReportPath)
	m4 := resolveRepoFile(t, "models/vlm/qwen3-vl-4b-onnx/manifest.json")
	if err := run(p, reportSHA256, m4, publishedManifestSHA, "", "", "", "", ""); err != nil {
		t.Fatalf("run with bound published manifest: %v", err)
	}
	if err := run(p, strings.Repeat("0", 64), m4, publishedManifestSHA, "", "", "", "", ""); err == nil {
		t.Fatalf("run accepted wrong report sha")
	}
	if err := run(p, reportSHA256, m4, strings.Repeat("0", 64), "", "", "", "", ""); err == nil {
		t.Fatalf("run accepted wrong manifest expected sha")
	}
	if err := run(p, reportSHA256, "", publishedManifestSHA, "", "", "", "", ""); err == nil {
		t.Fatalf("run accepted expected sha without manifest")
	}
	if err := run(p, reportSHA256, m4, "", "", "", "", "", ""); err != nil {
		t.Fatalf("run with manifest and default expected sha: %v", err)
	}
	raw, err := os.ReadFile(m4)
	if err != nil {
		t.Fatalf("read manifest: %v", err)
	}
	dir := t.TempDir()
	bad := filepath.Join(dir, "bad-manifest.json")
	if err := os.WriteFile(bad, append(append([]byte{}, raw...), ' '), 0o644); err != nil {
		t.Fatalf("write tampered manifest: %v", err)
	}
	if err := run(p, reportSHA256, bad, publishedManifestSHA, "", "", "", "", ""); err == nil {
		t.Fatalf("run accepted tampered manifest file")
	}
	_, _, rep := loadFrozenReport(t)
	var doc manifestDoc
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatalf("parse manifest: %v", err)
	}
	zero := strings.Repeat("0", 64)
	clones := []struct {
		name string
		edit func(*manifestDoc)
	}{
		{"family", func(m *manifestDoc) { m.VLM.ModelFamily = "x" }},
		{"revision", func(m *manifestDoc) { m.VLM.ModelRevision = "x" }},
		{"weights", func(m *manifestDoc) { m.VLM.WeightsSHA256 = zero }},
		{"graph", func(m *manifestDoc) { m.VLM.GraphContractVersion = float64(4) }},
		{"active_variant", func(m *manifestDoc) { m.VLM.Quantization.ActiveVariant = "fp32" }},
		{"missing_fp16", func(m *manifestDoc) { delete(m.VLM.Quantization.Variants, "fp16") }},
		{"fp32_published", func(m *manifestDoc) { m.VLM.Quantization.Variants["fp32"] = map[string]any{} }},
		{"int8_published", func(m *manifestDoc) { m.VLM.Quantization.Variants["int8-qdq"] = map[string]any{} }},
		{"decoder_missing", func(m *manifestDoc) { delete(m.VLM.Files, "fp16/decoder.onnx") }},
		{"decoder_sha", func(m *manifestDoc) {
			f := m.VLM.Files["fp16/decoder.onnx"]
			f.SHA256 = zero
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
			f.SHA256 = zero
			m.VLM.Files["fp16/decoder.onnx.data"] = f
		}},
		{"data_bytes", func(m *manifestDoc) {
			f := m.VLM.Files["fp16/decoder.onnx.data"]
			f.Bytes++
			m.VLM.Files["fp16/decoder.onnx.data"] = f
		}},
	}
	for _, c := range clones {
		b, err := json.Marshal(&doc)
		if err != nil {
			t.Fatalf("marshal manifest clone: %v", err)
		}
		var mc manifestDoc
		if err := json.Unmarshal(b, &mc); err != nil {
			t.Fatalf("unmarshal manifest clone: %v", err)
		}
		c.edit(&mc)
		mb, err := json.Marshal(&mc)
		if err != nil {
			t.Fatalf("marshal mutated manifest: %v", err)
		}
		if err := parseAndValidateManifest("published-4b", mb, rep.PublishedArtifact); err == nil {
			t.Errorf("manifest mutation %s was not rejected", c.name)
		}
	}
	if err := parseAndValidateManifest("published-4b", raw, rep.PublishedArtifact); err != nil {
		t.Fatalf("baseline manifest did not validate: %v", err)
	}
}

func TestSourceManifestBinding(t *testing.T) {
	p := resolveRepoFile(t, defaultReportPath)
	sm := resolveRepoFile(t, phase48SourceManifestRel)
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
	if err := validateSourceManifest(sm, rep, root); err != nil {
		t.Fatalf("validate source manifest: %v", err)
	}
	if err := run(p, reportSHA256, "", "", "", "", "", sm, root); err != nil {
		t.Fatalf("run with source manifest: %v", err)
	}
	if err := run(p, reportSHA256, "", "", "", "", "", sm, ""); err != nil {
		t.Fatalf("run source manifest without repo root: %v", err)
	}
	if err := run(p, reportSHA256, "", "", "", "", "", sm, filepath.Join(root, "vision")); err == nil {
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
	if err := validateSourceManifest(bad, rep, ""); err == nil {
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
	if err := validateSourceManifest(bad, rep, ""); err == nil {
		t.Fatalf("accepted source manifest with mismatched entry/aggregate")
	}
	if err := os.WriteFile(bad, smRaw, 0o644); err != nil {
		t.Fatalf("write source manifest copy: %v", err)
	}
	if err := validateSourceManifest(bad, rep, root); err != nil {
		t.Fatalf("copied source manifest rejected: %v", err)
	}
	badRep := cloneReport(t, &rep)
	f := badRep.RuntimeSources["vision/vlm/engine.go"]
	f.SHA256 = strings.Repeat("0", 64)
	badRep.RuntimeSources["vision/vlm/engine.go"] = f
	if err := validateSourceManifest(sm, *badRep, ""); err == nil {
		t.Fatalf("accepted report runtime source hash mismatch")
	}
	// Reject a manifest entry pointing into the self-referential checker package.
	lines = strings.Split(strings.TrimSuffix(string(smRaw), "\n"), "\n")
	lines[5] = strings.Repeat("0", 64) + "  tools/vlm_m48/qwen3vl4blongctxcheck/main.go"
	if err := os.WriteFile(bad, []byte(strings.Join(lines, "\n")+"\n"), 0o644); err != nil {
		t.Fatalf("write source manifest with checker path: %v", err)
	}
	if err := validateSourceManifest(bad, rep, ""); err == nil {
		t.Fatalf("accepted self-referential checker path")
	}
}

func TestConversionRecordBinding(t *testing.T) {
	p := resolveRepoFile(t, defaultReportPath)
	_, _, rep := loadFrozenReport(t)
	recPath := os.Getenv("PHASE48_RECORD_4B")
	if recPath == "" {
		recPath = "E:/study-place/Davidche/2026/raven/_vlm_m47/4b-record.json"
	}
	if _, err := os.Stat(recPath); err != nil {
		t.Skipf("external conversion record unavailable: %v", err)
	}
	if err := bindConversionRecord(recPath, *rep); err != nil {
		t.Fatalf("bind conversion record: %v", err)
	}
	if err := run(p, reportSHA256, "", "", "", "", recPath, "", ""); err != nil {
		t.Fatalf("run with conversion record: %v", err)
	}
	raw, err := os.ReadFile(recPath)
	if err != nil {
		t.Fatalf("read conversion record: %v", err)
	}
	dir := t.TempDir()
	bad := filepath.Join(dir, "record.json")
	if err := os.WriteFile(bad, append(append([]byte{}, raw...), ' '), 0o644); err != nil {
		t.Fatalf("write tampered record: %v", err)
	}
	if err := bindConversionRecord(bad, *rep); err == nil {
		t.Fatalf("accepted tampered conversion record")
	}
	var doc conversionRecordDoc
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatalf("parse conversion record: %v", err)
	}
	if err := validateConversionRecordDoc(doc, rep.ConversionEvidence); err != nil {
		t.Fatalf("baseline conversion record content: %v", err)
	}
	zero := strings.Repeat("0", 64)
	recMutations := []struct {
		name string
		edit func(*conversionRecordDoc)
	}{
		{"schema", func(d *conversionRecordDoc) { d.Schema = "x" }},
		{"variant", func(d *conversionRecordDoc) { d.Variant = "fp32" }},
		{"in", func(d *conversionRecordDoc) { d.GraphContractVersionIn = 4 }},
		{"out", func(d *conversionRecordDoc) { d.GraphContractVersionOut = 3 }},
		{"source_manifest_sha", func(d *conversionRecordDoc) { d.SourceManifestSHA256 = zero }},
		{"source_manifest_bytes", func(d *conversionRecordDoc) { d.SourceManifestBytes++ }},
		{"output_manifest_sha", func(d *conversionRecordDoc) { d.OutputManifestSHA256 = zero }},
		{"output_manifest_bytes", func(d *conversionRecordDoc) { d.OutputManifestBytes++ }},
		{"source_decoder_sha", func(d *conversionRecordDoc) { d.SourceDecoderSHA256 = zero }},
		{"source_decoder_bytes", func(d *conversionRecordDoc) { d.SourceDecoderBytes++ }},
		{"output_decoder_sha", func(d *conversionRecordDoc) { d.OutputDecoderSHA256 = zero }},
		{"output_decoder_bytes", func(d *conversionRecordDoc) { d.OutputDecoderBytes++ }},
		{"data_rel", func(d *conversionRecordDoc) { d.DecoderDataRel = "x" }},
		{"data_sha", func(d *conversionRecordDoc) { d.DecoderDataSHA256 = zero }},
		{"data_bytes", func(d *conversionRecordDoc) { d.DecoderDataBytes++ }},
		{"scatter", func(d *conversionRecordDoc) { d.OutputScatterNDNodes = 1 }},
		{"dynamic", func(d *conversionRecordDoc) { d.OutputDynamicKVNodes = 71 }},
		{"axis", func(d *conversionRecordDoc) { d.ConcatAxis = 1 }},
		{"published_modified", func(d *conversionRecordDoc) { d.PublishedArtifactModify = true }},
		{"transformation", func(d *conversionRecordDoc) { d.Transformation = "x" }},
	}
	for _, m := range recMutations {
		clone := doc
		m.edit(&clone)
		if err := validateConversionRecordDoc(clone, rep.ConversionEvidence); err == nil {
			t.Errorf("conversion record mutation %s was not rejected", m.name)
		}
	}
}

func TestHelpers(t *testing.T) {
	_, _, r := loadFrozenReport(t)
	if got := intsSHA256(r.Cases[0].Tokens); got != r.Cases[0].TokensSHA256 {
		t.Fatalf("intsSHA256=%s want %s", got, r.Cases[0].TokensSHA256)
	}
	if got := intsSHA256([]int{}); len(got) != 64 {
		t.Fatalf("empty intsSHA256=%s", got)
	}
	if _, err := expectedReport(); err != nil {
		t.Fatalf("expectedReport: %v", err)
	}
	if phase48SourceManifestRel != "tools/vlm_m48/out/phase48_source_manifest.txt" {
		t.Fatalf("unexpected source manifest rel")
	}
}
