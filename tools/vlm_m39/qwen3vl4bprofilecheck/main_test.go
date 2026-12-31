package main

import (
	"encoding/json"
	"os"
	"strings"
	"testing"

	"github.com/DavidSche/raven-onnxruntime/tools/vlm_m39/internal/profilereport"
)

const (
	frozenProfileReportPath = "../out/profile-report-fp16.json"
	frozenProfileReportSHA  = "5098648ca4cdce436a8a2faa92f9a235aa73db0947aee3c6074a727fe86d843a"
	frozenProfileReportSize = 376461
)

func loadFrozenRaw(t *testing.T) []byte {
	t.Helper()
	raw, err := os.ReadFile(frozenProfileReportPath)
	if err != nil {
		t.Fatalf("read frozen profile report: %v", err)
	}
	if got := sha256Hex(raw); got != frozenProfileReportSHA {
		t.Fatalf("frozen profile report sha256=%s want %s", got, frozenProfileReportSHA)
	}
	if len(raw) != frozenProfileReportSize {
		t.Fatalf("frozen profile report bytes=%d want %d", len(raw), frozenProfileReportSize)
	}
	return raw
}

func decodeFrozen(t *testing.T, raw []byte) *profilereport.Report {
	t.Helper()
	rep, err := profilereport.DecodeReport(raw)
	if err != nil {
		t.Fatalf("decode frozen profile report: %v", err)
	}
	return rep
}

func cloneReport(t *testing.T, r *profilereport.Report) *profilereport.Report {
	t.Helper()
	raw, err := json.Marshal(r)
	if err != nil {
		t.Fatal(err)
	}
	var c profilereport.Report
	if err := json.Unmarshal(raw, &c); err != nil {
		t.Fatal(err)
	}
	return &c
}

func TestFrozenReportPassesAndSHA(t *testing.T) {
	raw := loadFrozenRaw(t)
	rep := decodeFrozen(t, raw)
	if err := profilereport.ValidateReport(rep); err != nil {
		t.Fatalf("frozen profile report rejected: %v", err)
	}
	if !rep.Pass || len(rep.ProfileCases) != 4 || len(rep.CliffCases) != 4 {
		t.Fatalf("unexpected report envelope: pass=%v profile=%d cliff=%d", rep.Pass, len(rep.ProfileCases), len(rep.CliffCases))
	}
	a := rep.Analysis
	if !a.RootCauseConfirmed || !a.ComputeRootCauseConfirmed || !a.FullCapacityAttentionConfirmed ||
		!a.FullCapacityKVScatterCopyConfirmed || !a.MemoryCliffObserved || !a.MemoryPressureCorrelated ||
		!a.SharedAdapterSpillObserved || !a.TokenParityAcrossAllCases || a.MaxPromptTokensTested != 7586 ||
		a.MaxProfilePromptTokens != 7586 || a.ProfileCases != 4 || a.CliffCases != 4 ||
		a.AttentionDurationShareGate != 0.05 || a.MemoryCliffFactor != 3 || a.MemoryCliffEdgeRepeat != 2200 ||
		a.RecommendedChunkTokensForLongContext != 256 || a.ProductionDefaultChunkTokens != 1024 || a.ProductionDefaultChanged {
		t.Fatalf("unexpected analysis block: %+v", a)
	}
	if len(rep.Limitations) != profilereport.LimitsCount {
		t.Fatalf("limitations=%d want %d", len(rep.Limitations), profilereport.LimitsCount)
	}
	if rep.SourceManifest.FileSHA256 != profilereport.SourceManifestSHA256 ||
		rep.SourceManifest.AggregateSHA256 != profilereport.SourceManifestAggregate ||
		rep.GraphAudit.FileSHA256 != profilereport.GraphAuditSHA256 {
		t.Fatalf("unexpected provenance binding: source=%+v graph=%s", rep.SourceManifest, rep.GraphAudit.FileSHA256)
	}
}

func TestStrictDecodeRejectsUnknownAndTrailing(t *testing.T) {
	raw := loadFrozenRaw(t)
	if _, err := profilereport.DecodeReport(raw); err != nil {
		t.Fatalf("decode base: %v", err)
	}
	unknown := append([]byte(`{"unknown_field":1,`), raw[1:]...)
	if _, err := profilereport.DecodeReport(unknown); err == nil {
		t.Fatal("DecodeReport accepted unknown top-level field")
	}
	trailing := append(append([]byte{}, raw...), []byte("\n{}")...)
	if _, err := profilereport.DecodeReport(trailing); err == nil {
		t.Fatal("DecodeReport accepted trailing JSON")
	}
	trimmed := strings.TrimSpace(string(raw))
	truncated := []byte(trimmed[:len(trimmed)-1])
	if _, err := profilereport.DecodeReport(truncated); err == nil {
		t.Fatal("DecodeReport accepted truncated JSON")
	}
}

func TestReportMutationsRejected(t *testing.T) {
	base := decodeFrozen(t, loadFrozenRaw(t))
	mutations := []struct {
		name string
		edit func(*profilereport.Report)
	}{
		{"schema", func(r *profilereport.Report) { r.Schema = "x" }},
		{"report_type", func(r *profilereport.Report) { r.ReportType = "x" }},
		{"method", func(r *profilereport.Report) { r.Method = "x" }},
		{"generated_at", func(r *profilereport.Report) { r.GeneratedAt = "not-time" }},
		{"pass_false", func(r *profilereport.Report) { r.Pass = false }},
		{"host_os", func(r *profilereport.Report) { r.Host.OS = "linux" }},
		{"host_arch", func(r *profilereport.Report) { r.Host.Arch = "arm64" }},
		{"host_cpus", func(r *profilereport.Report) { r.Host.LogicalCPUs = 0 }},
		{"host_go", func(r *profilereport.Report) { r.Host.GoVersion = "" }},
		{"host_gpu_name", func(r *profilereport.Report) { r.Host.GPUName = "other" }},
		{"host_gpu_total", func(r *profilereport.Report) { r.Host.GPUTotalMemoryMiB = 20000 }},
		{"host_driver", func(r *profilereport.Report) { r.Host.GPUDriverVersion = "" }},
		{"model_family", func(r *profilereport.Report) { r.Model.ModelFamily = "x" }},
		{"model_revision", func(r *profilereport.Report) { r.Model.ModelRevision = "x" }},
		{"model_weights", func(r *profilereport.Report) { r.Model.WeightsSHA256 = strings.Repeat("0", 64) }},
		{"model_export_record", func(r *profilereport.Report) { r.Model.SourceExportRecordSHA = strings.Repeat("0", 64) }},
		{"model_graph_contract", func(r *profilereport.Report) { r.Model.GraphContractVersion = "2" }},
		{"model_variant", func(r *profilereport.Report) { r.Model.Variant = "int4" }},
		{"model_precision", func(r *profilereport.Report) { r.Model.Precision = "fp32" }},
		{"model_threshold", func(r *profilereport.Report) { r.Model.ThresholdVersion = "x" }},
		{"model_manifest_sha", func(r *profilereport.Report) { r.Model.ManifestSHA256 = strings.Repeat("0", 64) }},
		{"model_manifest_bytes", func(r *profilereport.Report) { r.Model.ManifestBytes++ }},
		{"model_manifest_version", func(r *profilereport.Report) { r.Model.ManifestModelVersion = "1.0.0" }},
		{"model_manifest_dir", func(r *profilereport.Report) { r.Model.ManifestModelDirectory = "" }},
		{"fixture_name", func(r *profilereport.Report) { r.Fixture.Name = "x" }},
		{"fixture_seed", func(r *profilereport.Report) { r.Fixture.Seed++ }},
		{"fixture_height", func(r *profilereport.Report) { r.Fixture.Height = 65 }},
		{"fixture_width", func(r *profilereport.Report) { r.Fixture.Width = 97 }},
		{"fixture_prompt", func(r *profilereport.Report) { r.Fixture.Prompt = "x" }},
		{"fixture_raw_sha", func(r *profilereport.Report) { r.Fixture.ImageRawRGBSHA256 = strings.Repeat("0", 64) }},
		{"fixture_png_sha", func(r *profilereport.Report) { r.Fixture.FixturePNGSHA256 = strings.Repeat("0", 64) }},
		{"fixture_input_shape", func(r *profilereport.Report) { r.Fixture.FrozenInputIDsShape = []int{1, 87} }},
		{"fixture_grid", func(r *profilereport.Report) { r.Fixture.FrozenImageGridTHW = [][]int{{1, 14, 21}} }},
		{"fixture_pixel_shape", func(r *profilereport.Report) { r.Fixture.FrozenPixelValuesShape = []int{281, 1536} }},
		{"fixture_frozen_tokens", func(r *profilereport.Report) { r.Fixture.FrozenE2ETokens = []int{1, 2, 3} }},
		{"config_profile_chunks", func(r *profilereport.Report) { r.Config.ProfileChunkTokens = []int{256, 512} }},
		{"config_profile_repeat", func(r *profilereport.Report) { r.Config.ProfileRepeat = 2001 }},
		{"config_cliff_repeats", func(r *profilereport.Report) { r.Config.CliffRepeats = []int{2200, 2300} }},
		{"config_cliff_chunk", func(r *profilereport.Report) { r.Config.CliffChunkTokens = 512 }},
		{"config_runs", func(r *profilereport.Report) { r.Config.RunsPerCase = 2 }},
		{"config_maxnew", func(r *profilereport.Report) { r.Config.MaxNewTokens = 3 }},
		{"config_mem_interval", func(r *profilereport.Report) { r.Config.MemoryIntervalMS-- }},
		{"config_proc_interval", func(r *profilereport.Report) { r.Config.ProcessSampleIntervalMS-- }},
		{"config_adapter_interval", func(r *profilereport.Report) { r.Config.AdapterMemoryIntervalSeconds = 2 }},
		{"config_settle", func(r *profilereport.Report) { r.Config.PostCaseSettleMS-- }},
		{"config_prefix", func(r *profilereport.Report) { r.Config.LongPromptPrefix = "x" }},
		{"config_suffix", func(r *profilereport.Report) { r.Config.LongPromptSuffix = "x" }},
		{"config_frozen_input", func(r *profilereport.Report) { r.Config.FrozenInputTokens-- }},
		{"config_frozen_image", func(r *profilereport.Report) { r.Config.FrozenImageTokens-- }},
		{"config_repeat_step", func(r *profilereport.Report) { r.Config.RepeatTokenStep-- }},
		{"config_prod_default", func(r *profilereport.Report) { r.Config.ProductionDefaultChunkTokens = 256 }},
		{"config_prod_changed", func(r *profilereport.Report) { r.Config.ProductionDefaultChanged = true }},
		{"config_profile_glob", func(r *profilereport.Report) { r.Config.ProfileListDecoderFiles = "" }},
		{"config_profile_unit", func(r *profilereport.Report) { r.Config.ProfileNodeDurationUnit = "milliseconds" }},
		{"config_profile_mem_fields", func(r *profilereport.Report) { r.Config.ProfileMemoryFields = nil }},
		{"config_graph_audit_file", func(r *profilereport.Report) { r.Config.GraphAuditFile = "x" }},
		{"config_source_manifest_file", func(r *profilereport.Report) { r.Config.SourceManifestFile = "x" }},
		{"graph_audit_sha", func(r *profilereport.Report) { r.GraphAudit.FileSHA256 = strings.Repeat("0", 64) }},
		{"graph_audit_bytes", func(r *profilereport.Report) { r.GraphAudit.FileBytes++ }},
		{"graph_audit_schema", func(r *profilereport.Report) { r.GraphAudit.Audit.Schema = "x" }},
		{"graph_audit_decoder_sha", func(r *profilereport.Report) { r.GraphAudit.Audit.DecoderONNX.SHA256 = strings.Repeat("0", 64) }},
		{"graph_audit_decoder_data_bytes", func(r *profilereport.Report) { r.GraphAudit.Audit.DecoderONNX.DataBytes++ }},
		{"graph_audit_nodes", func(r *profilereport.Report) { r.GraphAudit.Audit.Graph.Nodes++ }},
		{"graph_audit_op_counts", func(r *profilereport.Report) { r.GraphAudit.Audit.Graph.OpCounts["Cast"]++ }},
		{"graph_audit_text_heads", func(r *profilereport.Report) { r.GraphAudit.Audit.TextContract.NumAttentionHeads++ }},
		{"graph_audit_kv_reserve", func(r *profilereport.Report) { r.GraphAudit.Audit.KVContract.CapacityReserveTokens++ }},
		{"graph_audit_kv_note", func(r *profilereport.Report) { r.GraphAudit.Audit.KVContract.CapacityNote = "x" }},
		{"graph_audit_full_mask_dims", func(r *profilereport.Report) {
			r.GraphAudit.Audit.FullCapacityAttentionEvidence.AttentionMaskInputDims = []any{"B", "x"}
		}},
		{"graph_audit_scatter_ref", func(r *profilereport.Report) {
			r.GraphAudit.Audit.FullCapacityAttentionEvidence.ScatterNDFirst.Index++
		}},
		{"graph_audit_softmax_cast", func(r *profilereport.Report) {
			r.GraphAudit.Audit.FullCapacityAttentionEvidence.SoftmaxInputCastFirst = nil
		}},
		{"graph_audit_formula", func(r *profilereport.Report) {
			r.GraphAudit.Audit.FullCapacityAttentionEvidence.AttentionScoreBytesFormula = "x"
		}},
		{"source_manifest_schema", func(r *profilereport.Report) { r.SourceManifest.Schema = "x" }},
		{"source_manifest_file", func(r *profilereport.Report) { r.SourceManifest.File = "x" }},
		{"source_manifest_sha", func(r *profilereport.Report) { r.SourceManifest.FileSHA256 = strings.Repeat("0", 64) }},
		{"source_manifest_bytes", func(r *profilereport.Report) { r.SourceManifest.FileBytes++ }},
		{"source_manifest_roots", func(r *profilereport.Report) { r.SourceManifest.Roots = []string{"vision/vlm"} }},
		{"source_manifest_root_order", func(r *profilereport.Report) {
			r.SourceManifest.Roots = []string{"vision/qwen3vl", "vision/vlm"}
		}},
		{"source_manifest_files", func(r *profilereport.Report) { r.SourceManifest.Files++ }},
		{"source_manifest_lines", func(r *profilereport.Report) { r.SourceManifest.Lines++ }},
		{"source_manifest_aggregate", func(r *profilereport.Report) { r.SourceManifest.AggregateSHA256 = strings.Repeat("0", 64) }},
		{"source_manifest_hist_m5", func(r *profilereport.Report) {
			r.SourceManifest.HistoricalM5AggregateSHA256 = strings.Repeat("0", 64)
		}},
		{"source_manifest_hist_m6", func(r *profilereport.Report) {
			r.SourceManifest.HistoricalM6AggregateSHA256 = strings.Repeat("0", 64)
		}},
		{"source_manifest_note", func(r *profilereport.Report) { r.SourceManifest.Note = "no keyword" }},
		{"memory_gpu_idle", func(r *profilereport.Report) { r.MemoryGPU.IdleBeforeMiB = 0 }},
		{"memory_gpu_interval", func(r *profilereport.Report) { r.MemoryGPU.SampleIntervalMS-- }},
		{"memory_gpu_settle", func(r *profilereport.Report) { r.MemoryGPU.PostCaseSettleMS-- }},
		{"memory_gpu_sampler", func(r *profilereport.Report) { r.MemoryGPU.AdapterSampler = "" }},
		{"memory_gpu_counters", func(r *profilereport.Report) { r.MemoryGPU.AdapterCounters = nil }},
		{"memory_gpu_adapter_interval", func(r *profilereport.Report) { r.MemoryGPU.AdapterIntervalSec = 2 }},
		{"profile_cases_count", func(r *profilereport.Report) { r.ProfileCases = r.ProfileCases[:3] }},
		{"cliff_cases_count", func(r *profilereport.Report) { r.CliffCases = r.CliffCases[:3] }},
		{"profile_case_name", func(r *profilereport.Report) { r.ProfileCases[0].Name = "x" }},
		{"profile_case_group", func(r *profilereport.Report) { r.ProfileCases[0].Group = "x" }},
		{"profile_case_run", func(r *profilereport.Report) { r.ProfileCases[0].Run = 2 }},
		{"profile_case_chunk", func(r *profilereport.Report) { r.ProfileCases[0].ChunkTokens = 512 }},
		{"profile_case_repeat", func(r *profilereport.Report) { r.ProfileCases[0].Repeat = 2500 }},
		{"profile_case_provider", func(r *profilereport.Report) { r.ProfileCases[0].Provider = "cpu" }},
		{"profile_case_strict_ep", func(r *profilereport.Report) { r.ProfileCases[0].StrictEP = false }},
		{"profile_case_cuda_init", func(r *profilereport.Report) { r.ProfileCases[0].CUDAInitialized = false }},
		{"profile_case_fallback", func(r *profilereport.Report) { r.ProfileCases[0].FallbackReason = "x" }},
		{"profile_case_ort", func(r *profilereport.Report) { r.ProfileCases[0].ORTReportedVersion = "1.31.0" }},
		{"profile_case_graph", func(r *profilereport.Report) { r.ProfileCases[0].GraphContractVersion = "2" }},
		{"profile_case_variant", func(r *profilereport.Report) { r.ProfileCases[0].Variant = "int4" }},
		{"profile_case_dtype", func(r *profilereport.Report) { r.ProfileCases[0].ActivationDType = "float32" }},
		{"profile_case_hash", func(r *profilereport.Report) { r.ProfileCases[0].HashVerifyEnabled = false }},
		{"profile_case_init_zero", func(r *profilereport.Report) { r.ProfileCases[0].EngineInitSeconds = 0 }},
		{"profile_case_prompt_tokens", func(r *profilereport.Report) { r.ProfileCases[0].PromptTokens++ }},
		{"profile_case_image_tokens", func(r *profilereport.Report) { r.ProfileCases[0].ImageTokens++ }},
		{"profile_case_text_tokens", func(r *profilereport.Report) { r.ProfileCases[0].TextPromptTokens++ }},
		{"profile_case_prefill_chunks", func(r *profilereport.Report) { r.ProfileCases[0].PrefillChunks++ }},
		{"profile_case_generated", func(r *profilereport.Report) { r.ProfileCases[0].GeneratedTokens = 3 }},
		{"profile_case_finish", func(r *profilereport.Report) { r.ProfileCases[0].FinishReason = "stop" }},
		{"profile_case_tokens", func(r *profilereport.Report) { r.ProfileCases[0].Tokens = []int{785, 2169} }},
		{"profile_case_tokens_sha", func(r *profilereport.Report) { r.ProfileCases[0].TokensSHA256 = strings.Repeat("0", 64) }},
		{"profile_case_prefill_zero", func(r *profilereport.Report) { r.ProfileCases[0].PrefillDurationMS = 0 }},
		{"profile_case_decode_zero", func(r *profilereport.Report) { r.ProfileCases[0].DecodeDurationMS = 0 }},
		{"profile_case_wall_zero", func(r *profilereport.Report) { r.ProfileCases[0].WallSeconds = 0 }},
		{"profile_case_ws_zero", func(r *profilereport.Report) { r.ProfileCases[0].PeakWorkingSetBytes = 0 }},
		{"profile_case_pf_zero", func(r *profilereport.Report) { r.ProfileCases[0].PeakPagefileBytes = 0 }},
		{"profile_case_faults_zero", func(r *profilereport.Report) { r.ProfileCases[0].PageFaultCount = 0 }},
		{"profile_case_ws_mib_mismatch", func(r *profilereport.Report) { r.ProfileCases[0].PeakWorkingSetMiB++ }},
		{"profile_case_pf_mib_mismatch", func(r *profilereport.Report) { r.ProfileCases[0].PeakPagefileMiB++ }},
		{"profile_case_peak_gpu_high", func(r *profilereport.Report) {
			r.ProfileCases[0].SampledPeakGPUMemoryMiB = r.Host.GPUTotalMemoryMiB + 1
		}},
		{"profile_case_post_gpu_ge_peak", func(r *profilereport.Report) {
			r.ProfileCases[0].PostCaseGPUMemoryMiB = r.ProfileCases[0].SampledPeakGPUMemoryMiB
		}},
		{"profile_case_pass", func(r *profilereport.Report) { r.ProfileCases[0].Pass = false }},
		{"profile_case_adapter_unavailable", func(r *profilereport.Report) { r.ProfileCases[0].AdapterMemory.Available = false }},
		{"profile_case_adapter_delta", func(r *profilereport.Report) { r.ProfileCases[0].AdapterMemory.SharedDeltaBytes++ }},
		{"profile_case_observer_count", func(r *profilereport.Report) {
			r.ProfileCases[0].ChunkObserver = r.ProfileCases[0].ChunkObserver[:len(r.ProfileCases[0].ChunkObserver)-1]
		}},
		{"profile_case_observer_gap", func(r *profilereport.Report) { r.ProfileCases[0].ChunkObserver[0].End++ }},
		{"profile_case_observer_elapsed", func(r *profilereport.Report) { r.ProfileCases[0].ChunkObserver[0].ElapsedMS = 0 }},
		{"profile_case_observer_sum", func(r *profilereport.Report) { r.ProfileCases[0].ChunkObserverSumMS++ }},
		{"profile_case_profile_missing", func(r *profilereport.Report) { r.ProfileCases[0].Profile = nil }},
		{"profile_summary_deleted", func(r *profilereport.Report) { r.ProfileCases[0].Profile.ProfileFilesDeleted = false }},
		{"profile_summary_capacity", func(r *profilereport.Report) { r.ProfileCases[0].Profile.Capacity++ }},
		{"profile_summary_files", func(r *profilereport.Report) { r.ProfileCases[0].Profile.DecoderProfileFilesTotal++ }},
		{"profile_summary_prefill_files", func(r *profilereport.Report) { r.ProfileCases[0].Profile.PrefillProfileFiles++ }},
		{"profile_summary_decode_files", func(r *profilereport.Report) { r.ProfileCases[0].Profile.DecodeProfileFiles++ }},
		{"profile_summary_prefill_runs", func(r *profilereport.Report) {
			r.ProfileCases[0].Profile.PrefillRuns = r.ProfileCases[0].Profile.PrefillRuns[:1]
		}},
		{"profile_summary_decode_runs", func(r *profilereport.Report) { r.ProfileCases[0].Profile.DecodeRuns = nil }},
		{"profile_run_kind", func(r *profilereport.Report) { r.ProfileCases[0].Profile.PrefillRuns[0].Kind = "decode_step" }},
		{"profile_run_chunk_start", func(r *profilereport.Report) { r.ProfileCases[0].Profile.PrefillRuns[0].ChunkStart++ }},
		{"profile_run_observer_ms", func(r *profilereport.Report) { r.ProfileCases[0].Profile.PrefillRuns[0].ChunkObserverMS++ }},
		{"profile_run_session", func(r *profilereport.Report) { r.ProfileCases[0].Profile.PrefillRuns[0].SessionDurationUS = 1 }},
		{"profile_run_node_dur", func(r *profilereport.Report) { r.ProfileCases[0].Profile.PrefillRuns[0].NodeDurationUS++ }},
		{"profile_run_cuda_nodes", func(r *profilereport.Report) { r.ProfileCases[0].Profile.PrefillRuns[0].CUDAProviderNodeCount++ }},
		{"profile_run_attention_count", func(r *profilereport.Report) {
			r.ProfileCases[0].Profile.PrefillRuns[0].AttentionShapeNodeCount = 35
		}},
		{"profile_run_attention_last_dim", func(r *profilereport.Report) {
			r.ProfileCases[0].Profile.PrefillRuns[0].AttentionShapeMaxLastDim--
		}},
		{"profile_run_attention_bytes", func(r *profilereport.Report) {
			r.ProfileCases[0].Profile.PrefillRuns[0].AttentionMaxOutputBytes++
		}},
		{"profile_run_attention_op", func(r *profilereport.Report) {
			r.ProfileCases[0].Profile.PrefillRuns[0].AttentionMaxOutputOp = ""
		}},
		{"profile_run_attention_shape", func(r *profilereport.Report) {
			r.ProfileCases[0].Profile.PrefillRuns[0].AttentionMaxOutputShape = []int{1, 8, 4, 256, 1}
		}},
		{"profile_run_scatter_count", func(r *profilereport.Report) {
			r.ProfileCases[0].Profile.PrefillRuns[0].ScatterNDNodeCount = 71
		}},
		{"profile_run_scatter_bytes", func(r *profilereport.Report) {
			r.ProfileCases[0].Profile.PrefillRuns[0].ScatterNDOutputBytesSum++
		}},
		{"profile_run_arena", func(r *profilereport.Report) {
			r.ProfileCases[0].Profile.PrefillRuns[0].MaxArenaHeldBytes = 0
		}},
		{"profile_run_ops", func(r *profilereport.Report) { r.ProfileCases[0].Profile.PrefillRuns[0].Ops = nil }},
		{"profile_run_ops_order", func(r *profilereport.Report) {
			ops := r.ProfileCases[0].Profile.PrefillRuns[0].Ops
			ops[0].DurationUS = 0
		}},
		{"profile_aggregate_share", func(r *profilereport.Report) {
			r.ProfileCases[0].Profile.Aggregate.AttentionShapeDurationShare += 0.01
		}},
		{"profile_aggregate_node_duration", func(r *profilereport.Report) {
			r.ProfileCases[0].Profile.Aggregate.PrefillNodeDurationUS++
		}},
		{"profile_aggregate_scatter_bytes", func(r *profilereport.Report) {
			r.ProfileCases[0].Profile.Aggregate.PrefillScatterNDOutputBytesSum++
		}},
		{"profile_aggregate_top_ops", func(r *profilereport.Report) {
			r.ProfileCases[0].Profile.Aggregate.TopOps = nil
		}},
		{"cliff_case_name", func(r *profilereport.Report) { r.CliffCases[0].Name = "x" }},
		{"cliff_case_profile_unexpected", func(r *profilereport.Report) {
			r.CliffCases[0].Profile = r.ProfileCases[0].Profile
		}},
		{"cliff_case_tokens", func(r *profilereport.Report) { r.CliffCases[0].Tokens = []int{785, 2169} }},
		{"cliff_case_prefill", func(r *profilereport.Report) { r.CliffCases[0].PrefillDurationMS = 1 }},
		{"cliff_case_peak_gpu", func(r *profilereport.Report) { r.CliffCases[0].SampledPeakGPUMemoryMiB = 1 }},
		{"cliff_case_pass", func(r *profilereport.Report) { r.CliffCases[0].Pass = false }},
		{"analysis_prod_default", func(r *profilereport.Report) { r.Analysis.ProductionDefaultChunkTokens = 256 }},
		{"analysis_prod_changed", func(r *profilereport.Report) { r.Analysis.ProductionDefaultChanged = true }},
		{"analysis_reco", func(r *profilereport.Report) { r.Analysis.RecommendedChunkTokensForLongContext = 512 }},
		{"analysis_root_cause", func(r *profilereport.Report) { r.Analysis.RootCauseConfirmed = false }},
		{"analysis_compute_root_cause", func(r *profilereport.Report) { r.Analysis.ComputeRootCauseConfirmed = false }},
		{"analysis_attn_confirmed", func(r *profilereport.Report) { r.Analysis.FullCapacityAttentionConfirmed = false }},
		{"analysis_kv_confirmed", func(r *profilereport.Report) { r.Analysis.FullCapacityKVScatterCopyConfirmed = false }},
		{"analysis_share_gate", func(r *profilereport.Report) { r.Analysis.AttentionDurationShareGate = 0.5 }},
		{"analysis_share_min", func(r *profilereport.Report) { r.Analysis.AttentionDurationShareMin = 0 }},
		{"analysis_share_max", func(r *profilereport.Report) { r.Analysis.AttentionDurationShareMax = 1 }},
		{"analysis_cliff_observed", func(r *profilereport.Report) { r.Analysis.MemoryCliffObserved = false }},
		{"analysis_cliff_factor", func(r *profilereport.Report) { r.Analysis.MemoryCliffFactor = 2 }},
		{"analysis_cliff_edge", func(r *profilereport.Report) { r.Analysis.MemoryCliffEdgeRepeat = 2300 }},
		{"analysis_cliff_baseline", func(r *profilereport.Report) { r.Analysis.MemoryCliffBaselinePrefillMS = 1 }},
		{"analysis_cliff_slow", func(r *profilereport.Report) { r.Analysis.MemoryCliffSlowPrefillMS = 1 }},
		{"analysis_cliff_ratio", func(r *profilereport.Report) { r.Analysis.MemoryCliffSlowOverBaseline = 1 }},
		{"analysis_pressure", func(r *profilereport.Report) { r.Analysis.MemoryPressureCorrelated = false }},
		{"analysis_gpu_fraction", func(r *profilereport.Report) { r.Analysis.SlowGPUPeakFractionOfTotal = 0 }},
		{"analysis_pagefile_delta", func(r *profilereport.Report) { r.Analysis.SlowPagefileDeltaMiB = 0 }},
		{"analysis_ws_delta", func(r *profilereport.Report) { r.Analysis.SlowWorkingSetDeltaMiB = 0 }},
		{"analysis_shared_spill", func(r *profilereport.Report) { r.Analysis.SharedAdapterSpillObserved = false }},
		{"analysis_shared_delta", func(r *profilereport.Report) { r.Analysis.SharedAdapterSlowDeltaBytes = 0 }},
		{"analysis_shared_fast_peak", func(r *profilereport.Report) { r.Analysis.SharedAdapterFastPeakBytes = 0 }},
		{"analysis_shared_slow_peak", func(r *profilereport.Report) { r.Analysis.SharedAdapterSlowPeakBytes = 0 }},
		{"analysis_max_prompt", func(r *profilereport.Report) { r.Analysis.MaxPromptTokensTested = 8190 }},
		{"analysis_max_profile_prompt", func(r *profilereport.Report) { r.Analysis.MaxProfilePromptTokens = 6086 }},
		{"analysis_profile_cases", func(r *profilereport.Report) { r.Analysis.ProfileCases = 3 }},
		{"analysis_cliff_cases", func(r *profilereport.Report) { r.Analysis.CliffCases = 3 }},
		{"analysis_token_parity", func(r *profilereport.Report) { r.Analysis.TokenParityAcrossAllCases = false }},
		{"analysis_summary", func(r *profilereport.Report) { r.Analysis.RootCauseSummary = "short" }},
		{"limitations_count", func(r *profilereport.Report) { r.Limitations = r.Limitations[:len(r.Limitations)-1] }},
		{"limitations_empty", func(r *profilereport.Report) { r.Limitations[0] = " " }},
		{"limitations_extra", func(r *profilereport.Report) { r.Limitations = append(r.Limitations, "extra") }},
	}
	for _, m := range mutations {
		t.Run(m.name, func(t *testing.T) {
			r := cloneReport(t, base)
			m.edit(r)
			if err := profilereport.ValidateReport(r); err == nil {
				t.Fatalf("mutation %q was accepted", m.name)
			}
		})
	}
}

func validManifest() *manifestDoc {
	m := &manifestDoc{ModelVersion: profilereport.ExpectedManifestVer}
	v := &m.VLM
	v.ModelFamily = profilereport.ModelFamily
	v.ModelRevision = profilereport.ModelRevision
	v.WeightsSHA256 = profilereport.WeightsSHA256
	v.GraphContractVersion = 3
	v.Validation.ThresholdVersion = profilereport.ThresholdVersion
	v.Quantization.ActiveVariant = "fp16"
	v.Quantization.Variants = map[string]struct{}{"fp16": {}}
	v.Graphs.Variants = map[string]manifestGraph{"fp16": {
		Vision: "fp16/vision.onnx", Embed: "fp16/embed_tokens.onnx", Decoder: "fp16/decoder.onnx",
	}}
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

func TestRunChecksReportSHAAndManifestBindingFlags(t *testing.T) {
	if err := run(frozenProfileReportPath, frozenProfileReportSHA, "", ""); err != nil {
		t.Fatalf("valid frozen report rejected: %v", err)
	}
	if err := run(frozenProfileReportPath, strings.Repeat("0", 64), "", ""); err == nil {
		t.Fatal("wrong report sha accepted")
	}
	if err := run(frozenProfileReportPath, "", "", strings.Repeat("0", 64)); err == nil {
		t.Fatal("expected manifest sha without -manifest accepted")
	}
	if err := run(frozenProfileReportPath, "", frozenProfileReportPath, ""); err == nil {
		t.Fatal("non-manifest file accepted as manifest")
	}
}
