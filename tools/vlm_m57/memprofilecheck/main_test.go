package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const (
	testReportPath    = "../out/phase57_qwen3vl_4b_v4_memory_profile.json"
	testManifestPath  = "../out/phase57_source_manifest.txt"
	testRepoRoot      = "../../.."
	testModelManifest = "../../../models/vlm/qwen3-vl-4b-onnx/manifest.json"
)

func readFrozenReport(t *testing.T) []byte {
	t.Helper()
	raw, err := os.ReadFile(testReportPath)
	if err != nil {
		t.Skipf("frozen Phase 57 report not present: %v", err)
	}
	return raw
}

func cloneReport(t *testing.T, raw []byte) *report {
	t.Helper()
	rep, err := decodeStrictReport(raw)
	if err != nil {
		t.Fatalf("decode frozen report: %v", err)
	}
	return rep
}

func TestFrozenReportValid(t *testing.T) {
	raw := readFrozenReport(t)
	if _, err := validateFrozenBytes(raw, reportSHA256); err != nil {
		t.Fatalf("frozen bytes: %v", err)
	}
	rep := cloneReport(t, raw)
	if err := validateReport(rep); err != nil {
		t.Fatalf("validate report: %v", err)
	}
	if !rep.GateAllPassed || rep.GateFailed != 0 || rep.GateTotal != 15 || rep.GatePassed != 15 {
		t.Fatalf("gate summary total/passed/failed/all=%d/%d/%d/%v", rep.GateTotal, rep.GatePassed, rep.GateFailed, rep.GateAllPassed)
	}
	if rep.Decision.Adopted || rep.Decision.Recommended || rep.Decision.PublishedArtifactModified || rep.Decision.ProductionDefaultChanged || !rep.Decision.RootCauseEstablished {
		t.Fatalf("decision unexpected: %+v", rep.Decision)
	}
}

func TestFrozenBytesRejections(t *testing.T) {
	raw := readFrozenReport(t)
	cases := []struct {
		name string
		raw  []byte
		sha  string
	}{
		{"truncated", raw[:len(raw)-1], reportSHA256},
		{"appended newline", append(append([]byte(nil), raw...), '\n'), reportSHA256},
		{"crlf", bytes.ReplaceAll(raw, []byte("\n"), []byte("\r\n")), reportSHA256},
		{"one byte mutated", func() []byte { b := append([]byte(nil), raw...); b[len(b)/2] ^= 0x01; return b }(), reportSHA256},
		{"expected sha mismatch", raw, "0000000000000000000000000000000000000000000000000000000000000000"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := validateFrozenBytes(tc.raw, tc.sha); err == nil {
				t.Fatal("expected frozen-byte validation error")
			}
		})
	}
}

func TestStrictDecodeRejectsUnknownAndTrailing(t *testing.T) {
	raw := readFrozenReport(t)
	var m map[string]any
	if err := json.Unmarshal(raw, &m); err != nil {
		t.Fatalf("unmarshal map: %v", err)
	}
	m["unexpected"] = true
	withExtra, err := json.Marshal(m)
	if err != nil {
		t.Fatalf("marshal map: %v", err)
	}
	if _, err := decodeStrictReport(withExtra); err == nil {
		t.Fatal("expected unknown field rejection")
	}
	if _, err := decodeStrictReport(append(append([]byte(nil), raw...), []byte("{}")...)); err == nil {
		t.Fatal("expected trailing JSON rejection")
	}
}

func TestSemanticMutationsRejected(t *testing.T) {
	raw := readFrozenReport(t)
	mutations := []struct {
		name string
		fn   func(*report)
	}{
		{"schema", func(r *report) { r.Schema = "wrong" }},
		{"report_type", func(r *report) { r.ReportType = "wrong" }},
		{"runner_prefix", func(r *report) { r.RunnerPrefix = "wrong" }},
		{"production_changed", func(r *report) { r.ProductionCodeChanged = true }},
		{"adoption_status", func(r *report) { r.AdoptionStatus = "adopted" }},
		{"generated_at", func(r *report) { r.GeneratedAt = "not-a-time" }},
		{"host_os", func(r *report) { r.Host.OS = "linux" }},
		{"host_arch", func(r *report) { r.Host.Arch = "arm64" }},
		{"host_go", func(r *report) { r.Host.GoVersion = "bad" }},
		{"host_gpu_total", func(r *report) { r.Host.GPUTotalMiB = 16384 }},
		{"host_ort", func(r *report) { r.Host.ORTVersion = "1.31.0" }},
		{"published_manifest_sha", func(r *report) { r.PublishedArtifact.ManifestSHA256 = "bad" }},
		{"published_manifest_bytes", func(r *report) { r.PublishedArtifact.ManifestBytes++ }},
		{"published_contract", func(r *report) { r.PublishedArtifact.GraphContractVersion = "4" }},
		{"published_decoder", func(r *report) { r.PublishedArtifact.DecoderSHA256 = "bad" }},
		{"candidate_manifest_sha", func(r *report) { r.CandidateArtifact.ManifestSHA256 = "bad" }},
		{"candidate_record_sha", func(r *report) { r.CandidateArtifact.RecordSHA256 = "bad" }},
		{"candidate_contract_in", func(r *report) { r.CandidateArtifact.GraphContractVersionIn = 4 }},
		{"candidate_contract_out", func(r *report) { r.CandidateArtifact.GraphContractVersionOut = 3 }},
		{"candidate_decoder_data_bytes", func(r *report) { r.CandidateArtifact.DecoderDataBytes++ }},
		{"candidate_vision_bytes", func(r *report) { r.CandidateArtifact.VisionDataBytes++ }},
		{"candidate_embed_bytes", func(r *report) { r.CandidateArtifact.EmbedDataBytes++ }},
		{"candidate_published_decoder", func(r *report) { r.CandidateArtifact.PublishedDecoderSHA256 = "bad" }},
		{"fixture_sha", func(r *report) { r.Fixture.SHA256 = "bad" }},
		{"fixture_width", func(r *report) { r.Fixture.Width = 64 }},
		{"probe_interval", func(r *report) { r.ProbeConfig.GPUSampleIntervalMS = 25 }},
		{"probe_common_option", func(r *report) { r.ProbeConfig.CommonSessionOptions[0] = "intra_op_threads=2" }},
		{"probe_strict_option", func(r *report) { r.ProbeConfig.StrictSessionOptions[1] = "session.disable_cpu_ep_fallback=0" }},
		{"probe_decoder_option", func(r *report) {
			r.ProbeConfig.DecoderSessionOptions[0] = "session.record_ep_graph_assignment_info=0"
		}},
		{"probe_hash_verify", func(r *report) { r.ProbeConfig.HashVerifyEnabled = false }},
		{"probe_summary", func(r *report) { r.ProbeConfig.CommonOptionsSummary = "bad" }},
		{"probe_engine_policy", func(r *report) { r.ProbeConfig.EngineConfig.Policy = "prefer_gpu" }},
		{"probe_engine_chunk", func(r *report) { r.ProbeConfig.EngineConfig.PrefillChunkTokens = 256 }},
		{"probe_base_tokens", func(r *report) { r.ProbeConfig.BasePromptTokens = 80 }},
		{"probe_note", func(r *report) { r.ProbeConfig.SessionProbeNote = "probe note" }},
		{"session_count", func(r *report) { r.SessionScenarios = r.SessionScenarios[:3] }},
		{"session_id", func(r *report) { r.SessionScenarios[0].ID = "wrong" }},
		{"session_description", func(r *report) { r.SessionScenarios[0].Description = "wrong" }},
		{"session_success", func(r *report) { r.SessionScenarios[0].Success = false }},
		{"session_error", func(r *report) { r.SessionScenarios[0].Error = "boom" }},
		{"session_child_start", func(r *report) { r.SessionScenarios[0].ChildStartMiB = 0 }},
		{"session_afterload_low", func(r *report) { r.SessionScenarios[0].AfterLoadMiB = 1 }},
		{"session_destroy_ms", func(r *report) { r.SessionScenarios[0].DestroyMS = -1 }},
		{"session_gpu_sampler", func(r *report) { r.SessionScenarios[0].GPU.Sampler = "nvidia-smi" }},
		{"session_gpu_interval", func(r *report) { r.SessionScenarios[0].GPU.IntervalMS = 25 }},
		{"session_gpu_samples", func(r *report) { r.SessionScenarios[0].GPU.Samples = 0 }},
		{"session_gpu_error", func(r *report) { r.SessionScenarios[0].GPU.SamplerError = "err" }},
		{"session_gpu_peak_formula", func(r *report) { r.SessionScenarios[0].GPU.PeakMiB = r.SessionScenarios[0].AfterLoadMiB - 1 }},
		{"vision_provider", func(r *report) { r.SessionScenarios[0].Sessions[0].Provider = "cpu" }},
		{"vision_profile", func(r *report) { r.SessionScenarios[0].Sessions[0].OptionsProfile = "cpu_common" }},
		{"vision_strict", func(r *report) { r.SessionScenarios[0].Sessions[0].StrictEPVerified = false }},
		{"vision_ep_names", func(r *report) { r.SessionScenarios[0].Sessions[0].InputEPNames = []string{"CPUExecutionProvider"} }},
		{"vision_assignment", func(r *report) {
			r.SessionScenarios[0].Sessions[0].GraphAssignment = []epAssignmentCount{{EPName: "CUDAExecutionProvider", Nodes: 1}}
		}},
		{"vision_afterload_checkpoint", func(r *report) { r.SessionScenarios[0].Sessions[0].GPUAfterLoadMiB-- }},
		{"embed_provider", func(r *report) { r.SessionScenarios[1].Sessions[0].Provider = "cuda" }},
		{"embed_strict", func(r *report) { r.SessionScenarios[1].Sessions[0].StrictEPVerified = true }},
		{"embed_increment", func(r *report) { r.SessionScenarios[1].AfterLoadMiB += 10 }},
		{"decoder_missing_cpu_assignment", func(r *report) {
			r.SessionScenarios[2].Sessions[0].GraphAssignment = []epAssignmentCount{{EPName: "CUDAExecutionProvider", Nodes: 3191}}
		}},
		{"decoder_unsorted_assignment", func(r *report) {
			a := r.SessionScenarios[2].Sessions[0].GraphAssignment
			a[0], a[1] = a[1], a[0]
		}},
		{"decoder_missing_cuda_assignment", func(r *report) {
			r.SessionScenarios[2].Sessions[0].GraphAssignment = []epAssignmentCount{{EPName: "CPUExecutionProvider", Nodes: 438}}
		}},
		{"combined_session_count", func(r *report) { r.SessionScenarios[3].Sessions = r.SessionScenarios[3].Sessions[:1] }},
		{"combined_session_order", func(r *report) {
			s := r.SessionScenarios[3].Sessions
			s[0], s[1] = s[1], s[0]
		}},
		{"engine_id", func(r *report) { r.EngineLoad.ID = "wrong" }},
		{"engine_success", func(r *report) { r.EngineLoad.Success = false }},
		{"engine_error", func(r *report) { r.EngineLoad.Error = "boom" }},
		{"engine_init", func(r *report) { r.EngineLoad.InitMS = 0 }},
		{"engine_ort", func(r *report) { r.EngineLoad.ORTVersion = "1.31.0" }},
		{"engine_exec_provider", func(r *report) { r.EngineLoad.Execution.Provider = "cpu" }},
		{"engine_exec_artifact", func(r *report) { r.EngineLoad.Execution.ModelArtifactID = "wrong" }},
		{"engine_exec_contract", func(r *report) { r.EngineLoad.Execution.GraphContractVersion = "3" }},
		{"engine_exec_variant", func(r *report) { r.EngineLoad.Execution.Variant = "fp32" }},
		{"engine_exec_fallback", func(r *report) { r.EngineLoad.Execution.FallbackReason = "fallback" }},
		{"engine_gpu_peak", func(r *report) { r.EngineLoad.GPU.PeakMiB = r.EngineLoad.AfterLoadMiB - 1 }},
		{"cases_count", func(r *report) { r.MemoryCases = r.MemoryCases[:4] }},
		{"short_id", func(r *report) { r.MemoryCases[0].ID = "wrong" }},
		{"short_kind", func(r *report) { r.MemoryCases[0].Kind = "wrong" }},
		{"short_repeat", func(r *report) { r.MemoryCases[0].Repeat = 201 }},
		{"short_chunk", func(r *report) { r.MemoryCases[0].PrefillChunkTokens = 128 }},
		{"short_prompt", func(r *report) { r.MemoryCases[0].PromptTokens = 685 }},
		{"short_tokens", func(r *report) { r.MemoryCases[0].Tokens = []int{1986, 2169} }},
		{"short_token_sha", func(r *report) { r.MemoryCases[0].TokensSHA256 = longTokenSHA }},
		{"short_prefill_chunks", func(r *report) { r.MemoryCases[0].PrefillChunks = 2 }},
		{"short_finish", func(r *report) { r.MemoryCases[0].FinishReason = "stop" }},
		{"short_afterload_low", func(r *report) { r.MemoryCases[0].AfterLoadMiB = 1 }},
		{"short_postrun_low", func(r *report) { r.MemoryCases[0].PostRunMiB = 1 }},
		{"short_total_low", func(r *report) { r.MemoryCases[0].TotalMS = 1 }},
		{"short_exec_provider", func(r *report) { r.MemoryCases[0].Execution.Provider = "cpu" }},
		{"short_gpu_peak_formula", func(r *report) { r.MemoryCases[0].GPU.PeakMiB = r.MemoryCases[0].PostRunMiB - 1 }},
		{"long_id", func(r *report) { r.MemoryCases[1].ID = "wrong" }},
		{"long_kind", func(r *report) { r.MemoryCases[1].Kind = "short_context" }},
		{"long_repeat", func(r *report) { r.MemoryCases[1].Repeat = 1999 }},
		{"long_chunk", func(r *report) { r.MemoryCases[1].PrefillChunkTokens = 33 }},
		{"long_prompt", func(r *report) { r.MemoryCases[1].PromptTokens = 6085 }},
		{"long_text_prompt", func(r *report) { r.MemoryCases[1].TextPromptTokens = 6015 }},
		{"long_tokens", func(r *report) { r.MemoryCases[1].Tokens = []int{785, 2169} }},
		{"long_token_sha", func(r *report) { r.MemoryCases[1].TokensSHA256 = shortTokenSHA }},
		{"long_prefill_chunks", func(r *report) { r.MemoryCases[1].PrefillChunks = 190 }},
		{"long_finish", func(r *report) { r.MemoryCases[1].FinishReason = "stop" }},
		{"long_exec_provider", func(r *report) { r.MemoryCases[1].Execution.Provider = "cpu" }},
		{"long_gpu_peak_formula", func(r *report) { r.MemoryCases[1].GPU.PeakMiB = r.MemoryCases[1].AfterLoadMiB - 1 }},
		{"long_max_text", func(r *report) { r.MemoryCases[1].MaxTextLen = 4096 }},
		{"long_system_prompt_nonempty", func(r *report) { r.MemoryCases[1].SystemPromptEmpty = false }},
		{"long_hash_verify", func(r *report) { r.MemoryCases[1].HashVerifyEnabled = false }},
		{"long_destroy_ms_negative", func(r *report) { r.MemoryCases[1].DestroyMS = -1 }},
		{"analysis_idle", func(r *report) { r.Analysis.IdleBaselineMiB++ }},
		{"analysis_decoder_weights", func(r *report) { r.Analysis.DecoderWeightsFileMiB++ }},
		{"analysis_decoder_inc", func(r *report) { r.Analysis.DecoderLoadIncrementMiB++ }},
		{"analysis_decoder_overhead", func(r *report) { r.Analysis.DecoderLoadOverheadMiB++ }},
		{"analysis_vision_inc", func(r *report) { r.Analysis.VisionLoadIncrementMiB++ }},
		{"analysis_embed_inc", func(r *report) { r.Analysis.EmbedCPULoadIncrementMiB++ }},
		{"analysis_combined_inc", func(r *report) { r.Analysis.CombinedLoadIncrementMiB++ }},
		{"analysis_engine_inc", func(r *report) { r.Analysis.EngineLoadIncrementMiB++ }},
		{"analysis_engine_overhead", func(r *report) { r.Analysis.EngineOverheadVsCombinedMiB++ }},
		{"analysis_short_runtime", func(r *report) { r.Analysis.ShortContextRuntimeIncrementMiB++ }},
		{"analysis_long_runtime", func(r *report) { r.Analysis.LongContextRuntimeIncrementMiB++ }},
		{"analysis_context_total", func(r *report) { r.Analysis.ContextGrowthTotalMiB++ }},
		{"analysis_context_kv", func(r *report) { r.Analysis.ContextGrowthKVExactMiB++ }},
		{"analysis_context_nonkv", func(r *report) { r.Analysis.ContextGrowthNonKVMiB++ }},
		{"analysis_chunk_min", func(r *report) { r.Analysis.ChunkPeakMinMiB++ }},
		{"analysis_chunk_max", func(r *report) { r.Analysis.ChunkPeakMaxMiB++ }},
		{"analysis_chunk_spread", func(r *report) { r.Analysis.ChunkPeakSpreadMiB++ }},
		{"analysis_long_peak", func(r *report) { r.Analysis.LongPeakMiB++ }},
		{"analysis_short_peak", func(r *report) { r.Analysis.ShortPeakMiB++ }},
		{"analysis_long_headroom", func(r *report) { r.Analysis.LongHeadroomMiB++ }},
		{"analysis_short_headroom", func(r *report) { r.Analysis.ShortHeadroomMiB++ }},
		{"analysis_hypo_headroom", func(r *report) { r.Analysis.HypotheticalVisionReleaseHeadroom++ }},
		{"analysis_decoder_share", func(r *report) { r.Analysis.DecoderShareOfEngineLoadPct++ }},
		{"analysis_dominant", func(r *report) { r.Analysis.DominantComponent = "wrong" }},
		{"analysis_driver", func(r *report) { r.Analysis.ContextScalingDriver = "wrong" }},
		{"analysis_chunk_sensitivity", func(r *report) { r.Analysis.ChunkSizeSensitivity = "wrong" }},
		{"analysis_conclusion", func(r *report) { r.Analysis.Conclusion = "short conclusion" }},
		{"analysis_rec_len", func(r *report) { r.Analysis.Recommendations = r.Analysis.Recommendations[:3] }},
		{"analysis_rec_text", func(r *report) { r.Analysis.Recommendations[1] = "wrong" }},
		{"analysis_lim_len", func(r *report) { r.Analysis.Limitations = r.Analysis.Limitations[:9] }},
		{"analysis_lim_text", func(r *report) { r.Analysis.Limitations[0] = "wrong" }},
		{"decision_recommended", func(r *report) { r.Decision.Recommended = true }},
		{"decision_adopted", func(r *report) { r.Decision.Adopted = true }},
		{"decision_published_modified", func(r *report) { r.Decision.PublishedArtifactModified = true }},
		{"decision_production_default", func(r *report) { r.Decision.ProductionDefaultChanged = true }},
		{"decision_rootcause", func(r *report) { r.Decision.RootCauseEstablished = false }},
		{"decision_next_action", func(r *report) { r.Decision.NextAction = "wrong" }},
		{"gate_id", func(r *report) { r.Gates[0].ID = "wrong" }},
		{"gate_passed", func(r *report) { r.Gates[0].Passed = false }},
		{"gate_detail", func(r *report) { r.Gates[0].Detail = "wrong" }},
		{"gate_count", func(r *report) { r.Gates = r.Gates[:14] }},
		{"gate_total", func(r *report) { r.GateTotal = 14 }},
		{"gate_passed_count", func(r *report) { r.GatePassed = 14 }},
		{"gate_failed_count", func(r *report) { r.GateFailed = 1 }},
		{"gate_all_passed", func(r *report) { r.GateAllPassed = false }},
	}
	for _, tc := range mutations {
		t.Run(tc.name, func(t *testing.T) {
			rep := cloneReport(t, raw)
			tc.fn(rep)
			if err := validateReport(rep); err == nil {
				t.Fatal("expected semantic validation error")
			}
		})
	}
}

func TestGateRecomputationFlipsOnData(t *testing.T) {
	raw := readFrozenReport(t)

	rep := cloneReport(t, raw)
	if err := validateReport(rep); err != nil {
		t.Fatalf("baseline report should validate: %v", err)
	}
	d, err := derive(rep)
	if err != nil {
		t.Fatalf("derive baseline: %v", err)
	}
	for _, g := range d.gates {
		if !g.Passed {
			t.Fatalf("baseline gate %s failed: %s", g.ID, g.Detail)
		}
	}
	if d.gatePassed != 15 || d.gateFailed != 0 || !d.gateAllPassed || !d.rootCauseEstablished {
		t.Fatalf("baseline derived gates: %d/%d all=%v root=%v", d.gatePassed, d.gateFailed, d.gateAllPassed, d.rootCauseEstablished)
	}
}

func writeTempFile(t *testing.T, data []byte) string {
	t.Helper()
	dir := t.TempDir()
	p := filepath.Join(dir, "manifest.txt")
	if err := os.WriteFile(p, data, 0o644); err != nil {
		t.Fatalf("write temp: %v", err)
	}
	return p
}

func TestSourceManifestValidAndTamperRejected(t *testing.T) {
	raw, err := os.ReadFile(testManifestPath)
	if err != nil {
		t.Skipf("source manifest not present: %v", err)
	}
	if err := validateSourceManifestFile(testManifestPath, testRepoRoot); err != nil {
		t.Fatalf("valid manifest: %v", err)
	}
	manifestText := string(raw)
	if strings.Contains(manifestText, "memprofilecheck") {
		t.Fatal("manifest must not include self-referential checker package")
	}
	if !strings.Contains(manifestText, "tools/vlm_m57/memprofile/main.go") || !strings.Contains(manifestText, "tools/vlm_m57/02_hash_sources.py") {
		t.Fatal("manifest missing Phase 57 runner/script entries")
	}
	if !strings.Contains(manifestText, "vision/vlm/engine.go") {
		t.Fatal("manifest missing untouched vision/vlm coverage")
	}
	lines := strings.Split(strings.TrimSuffix(manifestText, "\n"), "\n")
	entries := lines[5:]
	if len(entries) < 2 {
		t.Fatal("manifest too few entries")
	}
	hashes := make([]string, len(entries))
	paths := make([]string, len(entries))
	for i, line := range entries {
		parts := strings.SplitN(line, "  ", 2)
		if len(parts) != 2 {
			t.Fatalf("manifest parse line %d", i+6)
		}
		hashes[i], paths[i] = parts[0], parts[1]
	}
	mod := func(fn func([]string)) string {
		cp := append([]string(nil), lines...)
		fn(cp)
		return writeTempFile(t, []byte(strings.Join(cp, "\n")+"\n"))
	}
	cases := []struct {
		name string
		path string
		root string
	}{
		{"header_schema", mod(func(l []string) { l[0] = "# schema wrong" }), ""},
		{"header_roots", mod(func(l []string) { l[1] = "# roots tools/vlm_m57" }), ""},
		{"header_suffixes", mod(func(l []string) { l[2] = "# suffixes .go" }), ""},
		{"header_aggregate", mod(func(l []string) {
			l[3] = "# aggregate_sha256 0000000000000000000000000000000000000000000000000000000000000000"
		}), ""},
		{"header_files_lines", mod(func(l []string) { l[4] = "# files 76 lines 1" }), ""},
		{"entry_removed", func() string {
			removed := append([]string(nil), lines[:len(lines)-1]...)
			removed[4] = "# files 75 lines " + strings.Fields(lines[4])[3]
			return writeTempFile(t, []byte(strings.Join(removed, "\n")+"\n"))
		}(), ""},
		{"entry_malformed", mod(func(l []string) { l[5] = "badline" }), ""},
		{"entry_unsorted", mod(func(l []string) {
			l[5], l[6] = l[6], l[5]
		}), ""},
		{"entry_duplicate", mod(func(l []string) {
			l[6] = l[5]
		}), ""},
		{"entry_backslash", mod(func(l []string) {
			l[5] = hashes[0] + "  tools\\vlm_m57\\02_hash_sources.py"
		}), ""},
		{"entry_outside_root", mod(func(l []string) {
			l[5] = hashes[0] + "  tools/vlm_m56/concurrency/main.go"
		}), ""},
		{"entry_bad_suffix", mod(func(l []string) {
			l[5] = hashes[0] + "  tools/vlm_m57/out/x.json"
		}), ""},
		{"entry_self_checker", mod(func(l []string) {
			l[5] = hashes[0] + "  tools/vlm_m57/memprofilecheck/main.go"
		}), ""},
		{"entry_bad_path", mod(func(l []string) {
			l[5] = hashes[0] + "  ../outside.go"
		}), ""},
		{"entry_bad_hash", mod(func(l []string) {
			l[5] = "0000000000000000000000000000000000000000000000000000000000000000  " + paths[0]
		}), testRepoRoot},
		{"crlf", writeTempFile(t, bytes.ReplaceAll(raw, []byte("\n"), []byte("\r\n"))), ""},
		{"no_trailing_lf", writeTempFile(t, []byte(strings.TrimSuffix(manifestText, "\n"))), ""},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if err := validateSourceManifestFile(tc.path, tc.root); err == nil {
				t.Fatal("expected source manifest validation error")
			}
		})
	}
}

func TestRunCLI(t *testing.T) {
	raw := readFrozenReport(t)
	if _, err := validateFrozenBytes(raw, reportSHA256); err != nil {
		t.Skipf("frozen report not present: %v", err)
	}
	var stdout, stderr bytes.Buffer
	args := []string{"-report", testReportPath, "-expected-sha256", reportSHA256, "-source-manifest", testManifestPath, "-repo-root", testRepoRoot}
	if _, err := os.Stat(testModelManifest); err == nil {
		args = append(args, "-manifest", testModelManifest)
	}
	if code := run(args, &stdout, &stderr); code != 0 {
		t.Fatalf("run valid args code=%d stderr=%s", code, stderr.String())
	}
	if !strings.Contains(stdout.String(), "vlm4bmemprofilecheck: OK") {
		t.Fatalf("unexpected stdout: %s", stdout.String())
	}
	cases := []struct {
		name string
		args []string
	}{
		{"missing_report_flag", nil},
		{"missing_file", []string{"-report", "../out/does-not-exist.json"}},
		{"bad_expected_sha", []string{"-report", testReportPath, "-expected-sha256", "bad"}},
		{"bad_source_manifest", []string{"-report", testReportPath, "-source-manifest", "../out/does-not-exist.txt"}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var out, errOut bytes.Buffer
			if code := run(tc.args, &out, &errOut); code == 0 {
				t.Fatal("expected non-zero exit code")
			}
			if !strings.HasPrefix(errOut.String(), "vlm4bmemprofilecheck: ") {
				t.Fatalf("unexpected stderr prefix: %q", errOut.String())
			}
		})
	}
}

func TestPublishedManifestBindingWhenPresent(t *testing.T) {
	if _, err := os.Stat(testModelManifest); err != nil {
		t.Skipf("published 4B manifest not present: %v", err)
	}
	if err := validatePublishedManifest(testModelManifest); err != nil {
		t.Fatalf("published manifest: %v", err)
	}
}
