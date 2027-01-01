package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"
)

const (
	testReportPath   = "../out/phase56_vlm_concurrency_throughput_resource.json"
	testSourcePath   = "../out/phase56_source_manifest.txt"
	testRepoRoot     = "../../.."
	testManifestPath = "../../../models/vlm/wevisone-vl-2b-onnx/manifest.json"
)

func readValidReport(t *testing.T) (*report, []byte) {
	t.Helper()
	raw, err := os.ReadFile(testReportPath)
	if err != nil {
		t.Skipf("frozen report not available: %v", err)
	}
	var rep report
	if err := json.Unmarshal(raw, &rep); err != nil {
		t.Fatalf("unmarshal valid report: %v", err)
	}
	return &rep, raw
}

func cloneReport(t *testing.T, src *report) *report {
	t.Helper()
	raw, err := json.Marshal(src)
	if err != nil {
		t.Fatalf("marshal clone: %v", err)
	}
	var dst report
	if err := json.Unmarshal(raw, &dst); err != nil {
		t.Fatalf("unmarshal clone: %v", err)
	}
	return &dst
}

func validateMutation(t *testing.T, base *report, fn func(*report)) error {
	t.Helper()
	rep := cloneReport(t, base)
	fn(rep)
	return validateReport(rep)
}

func resignTokens(r *runRecord) {
	r.TokenIDsSHA256 = tokenIDsHash(r.TokenIDs)
	r.TokenCount = len(r.TokenIDs)
	r.GeneratedTokens = len(r.TokenIDs)
}

func TestValidateValidReport(t *testing.T) {
	base, raw := readValidReport(t)
	if err := validateReport(base); err != nil {
		t.Fatalf("valid report rejected: %v", err)
	}
	if _, err := validateFrozenBytes(raw, reportSHA256); err != nil {
		t.Fatalf("valid frozen bytes rejected: %v", err)
	}
	clone := cloneReport(t, base)
	if err := validateReport(clone); err != nil {
		t.Fatalf("re-marshaled report rejected: %v", err)
	}
}

func TestReportMutations(t *testing.T) {
	base, _ := readValidReport(t)
	cases := []struct {
		name string
		fn   func(*report)
	}{
		{"schema", func(r *report) { r.SchemaVersion = "x" }},
		{"report_type", func(r *report) { r.ReportType = "x" }},
		{"runner_prefix", func(r *report) { r.RunnerPrefix = "x" }},
		{"generated_at", func(r *report) { r.GeneratedAt = "bad" }},
		{"production_changed_top", func(r *report) { r.ProductionCodeChanged = true }},
		{"adoption_status", func(r *report) { r.AdoptionStatus = "x" }},
		{"host_os", func(r *report) { r.Host.OS = "linux" }},
		{"host_arch", func(r *report) { r.Host.Arch = "arm64" }},
		{"host_cpu", func(r *report) { r.Host.NumCPU = 0 }},
		{"host_go", func(r *report) { r.Host.GoVersion = "1.26" }},
		{"host_gpu", func(r *report) { r.Host.GPUName = "x" }},
		{"host_driver", func(r *report) { r.Host.GPUDriver = "x" }},
		{"host_total", func(r *report) { r.Host.GPUTotalMiB = 1 }},
		{"host_smi_path", func(r *report) { r.Host.NvidiaSMIPath = "x" }},
		{"model_dir", func(r *report) { r.Model.ModelDir = "x" }},
		{"manifest_path", func(r *report) { r.Model.ManifestPath = "x" }},
		{"manifest_sha", func(r *report) { r.Model.ManifestSHA256 = "x" }},
		{"manifest_bytes", func(r *report) { r.Model.ManifestBytes = 1 }},
		{"model_variant", func(r *report) { r.Model.Variant = "fp32" }},
		{"model_published", func(r *report) { r.Model.PublishedActiveVariant = "fp16" }},
		{"model_runtime", func(r *report) { r.Model.RuntimeVariant = "fp32" }},
		{"model_contract", func(r *report) { r.Model.GraphContractVersion = "4" }},
		{"model_revision", func(r *report) { r.Model.ModelRevision = "x" }},
		{"model_artifact", func(r *report) { r.Model.ModelArtifactID = "x" }},
		{"exec_policy", func(r *report) { r.Model.Execution.Policy = "auto" }},
		{"exec_provider", func(r *report) { r.Model.Execution.Provider = "cpu" }},
		{"exec_ort", func(r *report) { r.Model.Execution.ORTVersion = "1.0" }},
		{"exec_cuda_init", func(r *report) { r.Model.Execution.CUDAInitialized = false }},
		{"exec_strict", func(r *report) { r.Model.Execution.StrictEP = false }},
		{"exec_vision", func(r *report) { r.Model.Execution.VisionProvider = "cpu" }},
		{"exec_embed", func(r *report) { r.Model.Execution.EmbedProvider = "cuda" }},
		{"exec_decoder", func(r *report) { r.Model.Execution.DecoderProvider = "cpu" }},
		{"exec_mask", func(r *report) { r.Model.Execution.MaskProvider = "cuda" }},
		{"exec_variant", func(r *report) { r.Model.Execution.Variant = "fp32" }},
		{"exec_dtype", func(r *report) { r.Model.Execution.ActivationDType = "float32" }},
		{"exec_contract", func(r *report) { r.Model.Execution.GraphContractVersion = "4" }},
		{"exec_artifact", func(r *report) { r.Model.Execution.ModelArtifactID = "x" }},
		{"engine_loads_len", func(r *report) { r.Model.EngineLoads = r.Model.EngineLoads[:1] }},
		{"engine_load_id", func(r *report) { r.Model.EngineLoads[0].ID = "x" }},
		{"engine_load_ms", func(r *report) { r.Model.EngineLoads[0].LoadMS = 0 }},
		{"engine_load_exec", func(r *report) { r.Model.EngineLoads[1].Execution.Provider = "cpu" }},
		{"engine_load_exec_mismatch", func(r *report) { r.Model.EngineLoads[1].Execution.ORTVersion = "1.0" }},
		{"fixtures_len", func(r *report) { r.Fixtures = r.Fixtures[:1] }},
		{"fixture_id", func(r *report) { r.Fixtures[0].ID = "x" }},
		{"fixture_path", func(r *report) { r.Fixtures[0].Path = "x" }},
		{"fixture_sha", func(r *report) { r.Fixtures[0].SHA256 = "x" }},
		{"fixture_bytes", func(r *report) { r.Fixtures[0].Bytes = 1 }},
		{"fixture_width", func(r *report) { r.Fixtures[0].Width = 1 }},
		{"fixture_height", func(r *report) { r.Fixtures[1].Height = 1 }},
		{"workload_detect_task", func(r *report) { r.Workload.DetectionTask = "x" }},
		{"workload_query", func(r *report) { r.Workload.DetectionQuery = "x" }},
		{"workload_ocr_task", func(r *report) { r.Workload.OCRTask = "x" }},
		{"workload_temp", func(r *report) { r.Workload.Temperature = 1 }},
		{"workload_maxnew", func(r *report) { r.Workload.MaxNewTokens = 16 }},
		{"workload_detect_repeats", func(r *report) { r.Workload.BaselineDetectRuns = 2 }},
		{"workload_ocr_repeats", func(r *report) { r.Workload.BaselineOCRRuns = 3 }},
		{"workload_same", func(r *report) { r.Workload.SameEngineRequests = 3 }},
		{"workload_mixed", func(r *report) { r.Workload.MixedTaskRequests = 3 }},
		{"workload_tail", func(r *report) { r.Workload.LongTailRuns = 9 }},
		{"workload_budgets", func(r *report) { r.Workload.BudgetValues[0] = 2 }},
		{"workload_serial_band", func(r *report) { r.Workload.SerializationBand = "x" }},
		{"workload_tail_bound", func(r *report) { r.Workload.TailP95P50Bound = 2 }},
		{"workload_multi_bound", func(r *report) { r.Workload.MultiEngineWallBound = 2 }},
		{"detect_base_task", func(r *report) { r.Baselines.Detect.Task = "ocr" }},
		{"detect_base_query", func(r *report) { r.Baselines.Detect.Query = "x" }},
		{"detect_base_maxnew", func(r *report) { r.Baselines.Detect.MaxNewTokens = 16 }},
		{"detect_base_runs", func(r *report) { r.Baselines.Detect.Runs = r.Baselines.Detect.Runs[:2] }},
		{"detect_base_exact", func(r *report) { r.Baselines.Detect.Exact = false }},
		{"detect_base_sha", func(r *report) { r.Baselines.Detect.TokenIDsSHA256 = "x" }},
		{"detect_base_textsha", func(r *report) { r.Baselines.Detect.TextSHA256 = "" }},
		{"detect_run_id", func(r *report) { r.Baselines.Detect.Runs[1].ID = "x" }},
		{"detect_run_task", func(r *report) { r.Baselines.Detect.Runs[0].Task = "ocr" }},
		{"detect_run_query", func(r *report) { r.Baselines.Detect.Runs[0].Query = "x" }},
		{"detect_run_maxnew", func(r *report) { r.Baselines.Detect.Runs[0].MaxNewTokens = 16 }},
		{"detect_run_error", func(r *report) { r.Baselines.Detect.Runs[0].Error = "x" }},
		{"detect_run_latency", func(r *report) { r.Baselines.Detect.Runs[0].LatencyMS = 0 }},
		{"detect_run_prefill_neg", func(r *report) { r.Baselines.Detect.Runs[0].PrefillMS = -1 }},
		{"detect_run_decode_neg", func(r *report) { r.Baselines.Detect.Runs[0].DecodeMS = -1 }},
		{"detect_run_decode_per_tok", func(r *report) { r.Baselines.Detect.Runs[0].DecodeMSPerGeneratedToken = -1 }},
		{"detect_run_prompt_tokens", func(r *report) { r.Baselines.Detect.Runs[0].PromptTokens = 1 }},
		{"detect_run_image_tokens", func(r *report) { r.Baselines.Detect.Runs[0].ImageTokens = 1 }},
		{"detect_run_prefill_chunks", func(r *report) { r.Baselines.Detect.Runs[0].PrefillChunks = 0 }},
		{"detect_run_generated", func(r *report) { r.Baselines.Detect.Runs[0].GeneratedTokens = 30 }},
		{"detect_run_token_count", func(r *report) { r.Baselines.Detect.Runs[0].TokenCount = 30 }},
		{"detect_run_token_hash", func(r *report) { r.Baselines.Detect.Runs[0].TokenIDsSHA256 = "x" }},
		{"detect_run_text_hash", func(r *report) { r.Baselines.Detect.Runs[0].TextSHA256 = "x" }},
		{"detect_run_item_count", func(r *report) { r.Baselines.Detect.Runs[0].ItemCount = 4 }},
		{"detect_run_finish", func(r *report) { r.Baselines.Detect.Runs[0].FinishReason = "length" }},
		{"detect_run_ids_changed", func(r *report) {
			r.Baselines.Detect.Runs[0].TokenIDs[0] = 999999
			resignTokens(&r.Baselines.Detect.Runs[0])
		}},
		{"detect_repeat_differs", func(r *report) { r.Baselines.Detect.Runs[1].TokenIDs[0] = 999999 }},
		{"detect_base_fields_diff", func(r *report) { r.Baselines.Detect.Runs[0].Text = r.Baselines.Detect.Runs[0].Text + "x" }},
		{"ocr_base_task", func(r *report) { r.Baselines.OCR.Task = "detection" }},
		{"ocr_base_query", func(r *report) { r.Baselines.OCR.Query = "x" }},
		{"ocr_base_runs", func(r *report) { r.Baselines.OCR.Runs = r.Baselines.OCR.Runs[:1] }},
		{"ocr_base_exact", func(r *report) { r.Baselines.OCR.Exact = false }},
		{"ocr_base_sha", func(r *report) { r.Baselines.OCR.TokenIDsSHA256 = "x" }},
		{"ocr_run_id", func(r *report) { r.Baselines.OCR.Runs[0].ID = "x" }},
		{"ocr_run_prompt_tokens", func(r *report) { r.Baselines.OCR.Runs[0].PromptTokens = 1 }},
		{"ocr_run_image_tokens", func(r *report) { r.Baselines.OCR.Runs[0].ImageTokens = 1 }},
		{"ocr_run_item_count", func(r *report) { r.Baselines.OCR.Runs[0].ItemCount = 2 }},
		{"ocr_run_generated", func(r *report) { r.Baselines.OCR.Runs[0].GeneratedTokens = 11 }},
		{"ocr_run_finish", func(r *report) { r.Baselines.OCR.Runs[0].FinishReason = "length" }},
		{"budgets_len", func(r *report) { r.Budgets.Budgets = r.Budgets.Budgets[:3] }},
		{"budgets_prefix_flag", func(r *report) { r.Budgets.PrefixConsistent = false }},
		{"budgets_value", func(r *report) { r.Budgets.Budgets[0].MaxNewTokens = 2 }},
		{"budgets_run_id", func(r *report) { r.Budgets.Budgets[0].Run.ID = "x" }},
		{"budgets_run_maxnew", func(r *report) { r.Budgets.Budgets[0].Run.MaxNewTokens = 2 }},
		{"budgets_run_error", func(r *report) { r.Budgets.Budgets[0].Run.Error = "x" }},
		{"budgets_run_item_count", func(r *report) { r.Budgets.Budgets[0].Run.ItemCount = 5 }},
		{"budgets_prefix_mismatch", func(r *report) {
			r.Budgets.Budgets[0].Run.TokenIDs[0] = 999999
			resignTokens(&r.Budgets.Budgets[0].Run)
		}},
		{"budgets_32_sha", func(r *report) {
			r.Budgets.Budgets[2].Run.TokenIDs[0] = 999999
			resignTokens(&r.Budgets.Budgets[2].Run)
		}},
		{"same_requests", func(r *report) { r.SameEngineConcurrency.Requests = 3 }},
		{"same_baseline_sha", func(r *report) { r.SameEngineConcurrency.BaselineTokenIDsSHA256 = "x" }},
		{"same_outputs", func(r *report) { r.SameEngineConcurrency.OutputsExact = false }},
		{"same_errors", func(r *report) { r.SameEngineConcurrency.Errors = 1 }},
		{"same_wall", func(r *report) { r.SameEngineConcurrency.WallMS = 0 }},
		{"same_ref", func(r *report) { r.SameEngineConcurrency.ReferenceSumMS = 0 }},
		{"same_ref_mismatch", func(r *report) { r.SameEngineConcurrency.ReferenceSumMS += 10 }},
		{"same_ratio_mismatch", func(r *report) { r.SameEngineConcurrency.SerializationRatio += 0.01 }},
		{"same_ratio_high", func(r *report) {
			r.SameEngineConcurrency.WallMS = 3.5 * r.SameEngineConcurrency.ReferenceSumMS
			r.SameEngineConcurrency.SerializationRatio = 3.5
		}},
		{"same_ratio_low", func(r *report) {
			r.SameEngineConcurrency.WallMS = 0.2 * r.SameEngineConcurrency.ReferenceSumMS
			r.SameEngineConcurrency.SerializationRatio = 0.2
		}},
		{"same_results_len", func(r *report) { r.SameEngineConcurrency.Results = r.SameEngineConcurrency.Results[:3] }},
		{"same_result_id", func(r *report) { r.SameEngineConcurrency.Results[0].ID = "x" }},
		{"same_result_task", func(r *report) { r.SameEngineConcurrency.Results[0].Task = "ocr" }},
		{"same_result_latency", func(r *report) { r.SameEngineConcurrency.Results[0].LatencyMS = 0 }},
		{"same_result_generated", func(r *report) { r.SameEngineConcurrency.Results[0].GeneratedTokens = 30 }},
		{"same_result_token_count", func(r *report) { r.SameEngineConcurrency.Results[0].TokenCount = 30 }},
		{"same_result_token_hash", func(r *report) { r.SameEngineConcurrency.Results[0].TokenIDsSHA256 = "x" }},
		{"same_result_ids", func(r *report) { r.SameEngineConcurrency.Results[0].TokenIDs[0] = 999999 }},
		{"same_result_text_hash", func(r *report) { r.SameEngineConcurrency.Results[0].TextSHA256 = "x" }},
		{"same_result_items", func(r *report) { r.SameEngineConcurrency.Results[0].ItemCount = 4 }},
		{"same_result_finish", func(r *report) { r.SameEngineConcurrency.Results[0].FinishReason = "length" }},
		{"same_result_error", func(r *report) { r.SameEngineConcurrency.Results[0].Error = "x" }},
		{"same_max_latency_exceeds_wall", func(r *report) {
			r.SameEngineConcurrency.WallMS = 1
			r.SameEngineConcurrency.SerializationRatio = 1 / r.SameEngineConcurrency.ReferenceSumMS
		}},
		{"mixed_requests", func(r *report) { r.MixedTaskConcurrency.Requests = 3 }},
		{"mixed_detect_sha", func(r *report) { r.MixedTaskConcurrency.DetectBaselineSHA256 = "x" }},
		{"mixed_ocr_sha", func(r *report) { r.MixedTaskConcurrency.OCRBaselineSHA256 = "x" }},
		{"mixed_outputs", func(r *report) { r.MixedTaskConcurrency.OutputsExact = false }},
		{"mixed_errors", func(r *report) { r.MixedTaskConcurrency.Errors = 1 }},
		{"mixed_wall", func(r *report) { r.MixedTaskConcurrency.WallMS = 0 }},
		{"mixed_ref", func(r *report) { r.MixedTaskConcurrency.ReferenceSumMS = 0 }},
		{"mixed_ref_mismatch", func(r *report) { r.MixedTaskConcurrency.ReferenceSumMS += 10 }},
		{"mixed_results_len", func(r *report) { r.MixedTaskConcurrency.Results = r.MixedTaskConcurrency.Results[:3] }},
		{"mixed_detect_task", func(r *report) { r.MixedTaskConcurrency.Results[0].Task = "ocr" }},
		{"mixed_detect_id", func(r *report) { r.MixedTaskConcurrency.Results[0].ID = "x" }},
		{"mixed_detect_tokens", func(r *report) { r.MixedTaskConcurrency.Results[0].TokenIDs[0] = 999999 }},
		{"mixed_ocr_id", func(r *report) { r.MixedTaskConcurrency.Results[2].ID = "x" }},
		{"mixed_ocr_task", func(r *report) { r.MixedTaskConcurrency.Results[2].Task = "detection" }},
		{"mixed_ocr_tokens", func(r *report) { r.MixedTaskConcurrency.Results[2].TokenIDs[0] = 999999 }},
		{"mixed_ocr_items", func(r *report) { r.MixedTaskConcurrency.Results[2].ItemCount = 5 }},
		{"tail_runs_len", func(r *report) { r.LongTail.Runs = r.LongTail.Runs[:9] }},
		{"tail_outputs", func(r *report) { r.LongTail.OutputsExact = false }},
		{"tail_errors", func(r *report) { r.LongTail.Errors = 1 }},
		{"tail_run_id", func(r *report) { r.LongTail.Runs[0].ID = "x" }},
		{"tail_run_error", func(r *report) { r.LongTail.Runs[0].Error = "x" }},
		{"tail_run_generated", func(r *report) { r.LongTail.Runs[0].GeneratedTokens = 30 }},
		{"tail_run_differ", func(r *report) {
			r.LongTail.Runs[0].TokenIDs[0] = 999999
			resignTokens(&r.LongTail.Runs[0])
		}},
		{"tail_summary_count", func(r *report) { r.LongTail.Summary.Count = 9 }},
		{"tail_summary_samples_len", func(r *report) { r.LongTail.Summary.SamplesMS = r.LongTail.Summary.SamplesMS[:9] }},
		{"tail_summary_sample", func(r *report) { r.LongTail.Summary.SamplesMS[0] += 1 }},
		{"tail_summary_min", func(r *report) { r.LongTail.Summary.MinMS -= 1 }},
		{"tail_summary_p50", func(r *report) { r.LongTail.Summary.P50MS += 1 }},
		{"tail_summary_p95", func(r *report) { r.LongTail.Summary.P95MS += 1 }},
		{"tail_summary_max", func(r *report) { r.LongTail.Summary.MaxMS += 1 }},
		{"tail_summary_mean", func(r *report) { r.LongTail.Summary.MeanMS += 1 }},
		{"tail_summary_order", func(r *report) {
			r.LongTail.Summary.MinMS = r.LongTail.Summary.MaxMS + 1
		}},
		{"tail_ratio", func(r *report) { r.LongTail.P95OverP50 = 0 }},
		{"tail_ratio_mismatch", func(r *report) { r.LongTail.P95OverP50 += 0.1 }},
		{"tail_ratio_high", func(r *report) { r.LongTail.P95OverP50 = 3.5 }},
		{"multi_e2_error", func(r *report) { r.MultiEngine.Engine2Baseline.Error = "x" }},
		{"multi_e2_tokens", func(r *report) { r.MultiEngine.Engine2Baseline.TokenIDs[0] = 999999 }},
		{"multi_e2_matches", func(r *report) { r.MultiEngine.Engine2BaselineMatches = false }},
		{"multi_engines", func(r *report) { r.MultiEngine.Engines = 1 }},
		{"multi_queue", func(r *report) { r.MultiEngine.OutputsExact = false }},
		{"multi_errors", func(r *report) { r.MultiEngine.Errors = 1 }},
		{"multi_within", func(r *report) { r.MultiEngine.WithinWallRatioBound = false }},
		{"multi_wall", func(r *report) { r.MultiEngine.WallMS = 0 }},
		{"multi_ref", func(r *report) { r.MultiEngine.ReferenceSerialPairMS = 0 }},
		{"multi_ref_mismatch", func(r *report) { r.MultiEngine.ReferenceSerialPairMS += 10 }},
		{"multi_ratio", func(r *report) { r.MultiEngine.WallRatio = 0 }},
		{"multi_ratio_mismatch", func(r *report) { r.MultiEngine.WallRatio += 0.1 }},
		{"multi_ratio_high", func(r *report) {
			r.MultiEngine.WallMS = 5 * r.MultiEngine.ReferenceSerialPairMS
			r.MultiEngine.WallRatio = 5
		}},
		{"multi_results_len", func(r *report) { r.MultiEngine.Results = r.MultiEngine.Results[:1] }},
		{"multi_result_id", func(r *report) { r.MultiEngine.Results[0].ID = "x" }},
		{"multi_result_tokens", func(r *report) { r.MultiEngine.Results[0].TokenIDs[0] = 999999 }},
		{"gpu_observed", func(r *report) { r.GPUMemory.Observed = false }},
		{"gpu_query", func(r *report) { r.GPUMemory.Query = "x" }},
		{"gpu_interval", func(r *report) { r.GPUMemory.SampleIntervalMS = 50 }},
		{"gpu_total", func(r *report) { r.GPUMemory.TotalMiB = 1 }},
		{"gpu_before", func(r *report) { r.GPUMemory.BeforeLoadMiB = 0 }},
		{"gpu_after1", func(r *report) { r.GPUMemory.AfterEngine1LoadMiB = r.GPUMemory.BeforeLoadMiB }},
		{"gpu_single_peak", func(r *report) {
			r.GPUMemory.SingleEngineConcurrencyPeakMiB = r.GPUMemory.AfterEngine1LoadMiB - 1
		}},
		{"gpu_after2", func(r *report) {
			r.GPUMemory.AfterEngine2LoadMiB = r.GPUMemory.AfterEngine1LoadMiB
		}},
		{"gpu_multi_peak_low", func(r *report) {
			r.GPUMemory.MultiEngineConcurrencyPeakMiB = r.GPUMemory.AfterEngine2LoadMiB - 1
		}},
		{"gpu_multi_peak_high", func(r *report) {
			r.GPUMemory.MultiEngineConcurrencyPeakMiB = r.GPUMemory.TotalMiB + 1
		}},
		{"gpu_after2_destroy", func(r *report) {
			r.GPUMemory.AfterEngine2DestroyMiB = r.GPUMemory.AfterEngine2LoadMiB
		}},
		{"gpu_after1_destroy", func(r *report) {
			r.GPUMemory.AfterEngine1DestroyMiB = r.GPUMemory.AfterEngine1LoadMiB
		}},
		{"gpu_destroy_order", func(r *report) {
			r.GPUMemory.AfterEngine1DestroyMiB = r.GPUMemory.AfterEngine2DestroyMiB
		}},
		{"gpu_error", func(r *report) { r.GPUMemory.Error = "x" }},
		{"destroy_e2", func(r *report) { r.EngineDestroy.Engine2Destroyed = false }},
		{"destroy_e1", func(r *report) { r.EngineDestroy.Engine1Destroyed = false }},
		{"destroy_errors", func(r *report) { r.EngineDestroy.Errors = 1 }},
		{"destroy_e2_error", func(r *report) { r.EngineDestroy.Engine2Error = "x" }},
		{"destroy_e1_error", func(r *report) { r.EngineDestroy.Engine1Error = "x" }},
		{"analysis_serial_flag", func(r *report) { r.Analysis.SameEngineSerializationObserved = false }},
		{"analysis_same_outputs", func(r *report) { r.Analysis.SameEngineOutputsExact = false }},
		{"analysis_multi_supported", func(r *report) { r.Analysis.MultiEngineConcurrentSupported = false }},
		{"analysis_multi_outputs", func(r *report) { r.Analysis.MultiEngineOutputsExact = false }},
		{"analysis_tail_exact", func(r *report) { r.Analysis.LongTailRunsExact = false }},
		{"analysis_gpu_observed", func(r *report) { r.Analysis.GPUMemoryObserved = false }},
		{"analysis_production", func(r *report) { r.Analysis.ProductionCodeChanged = true }},
		{"analysis_serial_ratio", func(r *report) { r.Analysis.SameEngineSerializationRatio += 0.01 }},
		{"analysis_multi_ratio", func(r *report) { r.Analysis.MultiEngineWallRatio += 0.01 }},
		{"analysis_tail_ratio", func(r *report) { r.Analysis.LongTailP95OverP50 += 0.01 }},
		{"analysis_conclusion", func(r *report) { r.Analysis.Conclusion = "x" }},
		{"analysis_limitations_len", func(r *report) { r.Analysis.Limitations = r.Analysis.Limitations[:11] }},
		{"decision_required", func(r *report) { r.Decision.ProductionChangesRequired = true }},
		{"decision_production", func(r *report) { r.Decision.ProductionCodeChanged = true }},
		{"decision_status", func(r *report) { r.Decision.AdoptionStatus = "x" }},
		{"decision_rationale", func(r *report) { r.Decision.Rationale = "x" }},
		{"gates_len", func(r *report) { r.Gates = r.Gates[:17] }},
		{"gates_id", func(r *report) { r.Gates[0].ID = "x" }},
		{"gates_passed", func(r *report) { r.Gates[0].Passed = false }},
		{"gates_detail", func(r *report) { r.Gates[0].Detail = "x" }},
		{"gates_total", func(r *report) { r.GateTotal = 17 }},
		{"gates_passed_count", func(r *report) { r.GatePassed = 17 }},
		{"gates_failed_count", func(r *report) { r.GateFailed = 1 }},
		{"gates_all_passed", func(r *report) { r.GateAllPassed = false }},
	}
	for i := range base.Analysis.Limitations {
		idx := i
		cases = append(cases, struct {
			name string
			fn   func(*report)
		}{name: "analysis_limitation_" + string(rune('a'+idx)), fn: func(r *report) { r.Analysis.Limitations[idx] = "x" }})
	}
	for _, g := range expectedGateIDs {
		id := g
		cases = append(cases, struct {
			name string
			fn   func(*report)
		}{name: "gate_detail_" + id, fn: func(r *report) {
			for i := range r.Gates {
				if r.Gates[i].ID == id {
					r.Gates[i].Detail = "x"
				}
			}
		}})
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if err := validateMutation(t, base, tc.fn); err == nil {
				t.Fatalf("mutation %q was accepted", tc.name)
			}
		})
	}
}

func TestFrozenBytesValidation(t *testing.T) {
	_, raw := readValidReport(t)
	if _, err := validateFrozenBytes(raw, reportSHA256); err != nil {
		t.Fatalf("valid bytes rejected: %v", err)
	}
	badLen := append([]byte(nil), raw[:len(raw)-1]...)
	if _, err := validateFrozenBytes(badLen, reportSHA256); err == nil {
		t.Fatal("short report accepted")
	}
	cr := append([]byte(nil), raw...)
	cr[0] = '\r'
	if _, err := validateFrozenBytes(cr, reportSHA256); err == nil {
		t.Fatal("CR report accepted")
	}
	noLF := append([]byte(nil), raw[:len(raw)-1]...)
	if _, err := validateFrozenBytes(noLF, reportSHA256); err == nil {
		t.Fatal("missing LF accepted")
	}
	changed := append([]byte(nil), raw...)
	changed[0] = ' '
	if _, err := validateFrozenBytes(changed, reportSHA256); err == nil {
		t.Fatal("changed bytes accepted")
	}
	if _, err := validateFrozenBytes(raw, "deadbeef"); err == nil {
		t.Fatal("expected-sha mismatch accepted")
	}
}

func TestDecodeStrictReport(t *testing.T) {
	_, raw := readValidReport(t)
	if _, err := decodeStrictReport(raw); err != nil {
		t.Fatalf("valid report decode failed: %v", err)
	}
	unknown := bytes.Replace(raw, []byte(`"schema_version"`), []byte(`"unexpected_field":1,"schema_version"`), 1)
	if _, err := decodeStrictReport(unknown); err == nil {
		t.Fatal("unknown field accepted")
	}
	trailing := append(append([]byte(nil), raw...), []byte(`{}`)...)
	if _, err := decodeStrictReport(trailing); err == nil {
		t.Fatal("trailing JSON accepted")
	}
	if _, err := decodeStrictReport([]byte("{bad")); err == nil {
		t.Fatal("malformed JSON accepted")
	}
}

func readValidSourceManifest(t *testing.T) []string {
	t.Helper()
	raw, err := os.ReadFile(testSourcePath)
	if err != nil {
		t.Skipf("source manifest not available: %v", err)
	}
	return strings.Split(strings.TrimSuffix(string(raw), "\n"), "\n")
}

func manifestFromLines(lines []string) []byte {
	return []byte(strings.Join(lines, "\n") + "\n")
}

func recomputeManifestAggregate(entries []string) string {
	hashes := make([]string, 0, len(entries))
	for _, e := range entries {
		parts := strings.SplitN(e, "  ", 2)
		hashes = append(hashes, parts[0])
	}
	sum := sha256.Sum256([]byte(strings.Join(hashes, "\n") + "\n"))
	return hex.EncodeToString(sum[:])
}

func replaceHeader(lines []string, prefix, replacement string) []string {
	out := append([]string(nil), lines...)
	for i, line := range out {
		if strings.HasPrefix(line, prefix) {
			out[i] = replacement
			break
		}
	}
	return out
}

func withEntries(lines []string, entries []string) []string {
	out := append([]string(nil), lines[:5]...)
	return append(out, entries...)
}

func entryPath(line string) string {
	return strings.SplitN(line, "  ", 2)[1]
}

func entryHash(line string) string {
	return strings.SplitN(line, "  ", 2)[0]
}

func TestSourceManifestValidation(t *testing.T) {
	lines := readValidSourceManifest(t)
	if err := validateSourceManifestFile(testSourcePath, testRepoRoot); err != nil {
		t.Fatalf("valid source manifest rejected: %v", err)
	}
	if err := validateSourceManifestFile(testSourcePath, ""); err != nil {
		t.Fatalf("valid source manifest without repo root rejected: %v", err)
	}
	writeTempManifest := func(t *testing.T, data []byte) string {
		t.Helper()
		p := filepath.Join(t.TempDir(), "manifest.txt")
		if err := os.WriteFile(p, data, 0o644); err != nil {
			t.Fatalf("write temp manifest: %v", err)
		}
		return p
	}
	cases := []struct {
		name string
		raw  []byte
		root string
	}{
		{"crlf", []byte(strings.Join(lines, "\r\n") + "\r\n"), testRepoRoot},
		{"no_lf", []byte(strings.Join(lines, "\n")), testRepoRoot},
		{"too_short", []byte("# schema x\n"), testRepoRoot},
		{"schema", manifestFromLines(replaceHeader(lines, "# schema ", "# schema x")), testRepoRoot},
		{"roots", manifestFromLines(replaceHeader(lines, "# roots ", "# roots tools/vlm_m56")), testRepoRoot},
		{"suffixes", manifestFromLines(replaceHeader(lines, "# suffixes ", "# suffixes .go")), testRepoRoot},
		{"aggregate", manifestFromLines(replaceHeader(lines, "# aggregate_sha256 ", "# aggregate_sha256 deadbeef")), testRepoRoot},
		{"files", manifestFromLines(replaceHeader(lines, "# files ", "# files 75 lines 25158")), testRepoRoot},
		{"lines", manifestFromLines(replaceHeader(lines, "# files ", "# files 76 lines 25157")), testRepoRoot},
		{"entries_count", manifestFromLines(lines[:len(lines)-1]), testRepoRoot},
		{"malformed", manifestFromLines(withEntries(lines, append([]string{"bad"}, lines[6:]...))), testRepoRoot},
		{"bad_hash_char", manifestFromLines(withEntries(lines, append([]string{"g" + lines[5][1:]}, lines[6:]...))), testRepoRoot},
		{"unsorted", manifestFromLines(withEntries(lines, append([]string{lines[6], lines[5]}, lines[7:]...))), testRepoRoot},
		{"backslash", manifestFromLines(withEntries(lines, append([]string{strings.Replace(lines[5], "tools/vlm_m56/", `tools\vlm_m56\`, 1)}, lines[6:]...))), testRepoRoot},
		{"absolute", manifestFromLines(withEntries(lines, append([]string{entryHash(lines[5]) + "  /tools/vlm_m56/02_hash_sources.py"}, lines[6:]...))), testRepoRoot},
		{"dotdot", manifestFromLines(withEntries(lines, append([]string{entryHash(lines[5]) + "  tools/vlm_m56/../x.go"}, lines[6:]...))), testRepoRoot},
		{"outside_root", manifestFromLines(withEntries(lines, append([]string{entryHash(lines[5]) + "  tools/other/x.go"}, lines[6:]...))), testRepoRoot},
		{"bad_suffix", manifestFromLines(withEntries(lines, append([]string{entryHash(lines[5]) + "  vision/vlm/README.md"}, lines[6:]...))), testRepoRoot},
		{"missing_repo_root", manifestFromLines(lines), filepath.Join(t.TempDir(), "missing")},
	}
	// Build a sorted manifest containing a self-referential checker entry.
	entries := append([]string(nil), lines[5:]...)
	checkerLine := entryHash(entries[0]) + "  tools/vlm_m56/concurrencycheck/main.go"
	entries = append(entries[:0:0], entries...)
	entries = append(entries[:len(entries)-1], checkerLine)
	sort.Slice(entries, func(i, j int) bool {
		return entryPath(entries[i]) < entryPath(entries[j])
	})
	checkerHeader := replaceHeader(lines[:5], "# aggregate_sha256 ", "# aggregate_sha256 "+recomputeManifestAggregate(entries))
	cases = append(cases, struct {
		name string
		raw  []byte
		root string
	}{name: "self_reference", raw: manifestFromLines(append(checkerHeader, entries...)), root: testRepoRoot})
	// Hash mismatch with a recomputed aggregate reaches the repo-root hash check.
	wrongHashEntries := append([]string(nil), lines[5:]...)
	wrongHashEntries[0] = strings.Repeat("0", 64) + "  " + entryPath(wrongHashEntries[0])
	wrongHashHeader := replaceHeader(lines[:5], "# aggregate_sha256 ", "# aggregate_sha256 "+recomputeManifestAggregate(wrongHashEntries))
	cases = append(cases, struct {
		name string
		raw  []byte
		root string
	}{name: "file_hash_mismatch", raw: manifestFromLines(append(wrongHashHeader, wrongHashEntries...)), root: testRepoRoot})

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			p := writeTempManifest(t, tc.raw)
			if err := validateSourceManifestFile(p, tc.root); err == nil {
				t.Fatalf("manifest mutation %q accepted", tc.name)
			}
		})
	}
}

func TestPublishedManifestValidation(t *testing.T) {
	if _, err := os.Stat(testManifestPath); err != nil {
		t.Skipf("published manifest not available: %v", err)
	}
	if err := validatePublishedManifest(testManifestPath); err != nil {
		t.Fatalf("valid manifest rejected: %v", err)
	}
	raw, err := os.ReadFile(testManifestPath)
	if err != nil {
		t.Fatalf("read manifest: %v", err)
	}
	dir := t.TempDir()
	short := filepath.Join(dir, "short.json")
	if err := os.WriteFile(short, raw[:len(raw)-1], 0o644); err != nil {
		t.Fatalf("write short manifest: %v", err)
	}
	if err := validatePublishedManifest(short); err == nil {
		t.Fatal("short manifest accepted")
	}
	changed := append([]byte(nil), raw...)
	changed[0] = ' '
	bad := filepath.Join(dir, "changed.json")
	if err := os.WriteFile(bad, changed, 0o644); err != nil {
		t.Fatalf("write changed manifest: %v", err)
	}
	if err := validatePublishedManifest(bad); err == nil {
		t.Fatal("changed manifest accepted")
	}
	if err := validatePublishedManifest(filepath.Join(dir, "missing.json")); err == nil {
		t.Fatal("missing manifest accepted")
	}
}

func TestRunCLI(t *testing.T) {
	if _, err := os.Stat(testReportPath); err != nil {
		t.Skipf("frozen report not available: %v", err)
	}
	if _, err := os.Stat(testSourcePath); err != nil {
		t.Skipf("source manifest not available: %v", err)
	}
	if _, err := os.Stat(testManifestPath); err != nil {
		t.Skipf("published manifest not available: %v", err)
	}
	validArgs := []string{
		"-report", testReportPath,
		"-source-manifest", testSourcePath,
		"-repo-root", testRepoRoot,
		"-manifest", testManifestPath,
	}
	var out, errOut bytes.Buffer
	if code := run(validArgs, &out, &errOut); code != 0 {
		t.Fatalf("valid CLI run failed code=%d stderr=%s", code, errOut.String())
	}
	if !strings.Contains(out.String(), "vlmconcurrencycheck: OK") {
		t.Fatalf("valid CLI output missing OK: %s", out.String())
	}
	badCases := []struct {
		name string
		args []string
	}{
		{"missing_report_flag", []string{}},
		{"missing_report_file", []string{"-report", filepath.Join(t.TempDir(), "nope.json")}},
		{"wrong_expected_sha", append(append([]string(nil), validArgs...), "-expected-sha256", "deadbeef")},
		{"bad_source_manifest", append(append([]string(nil), validArgs[:4]...), "-source-manifest", filepath.Join(t.TempDir(), "nope.txt"))},
	}
	badManifest := filepath.Join(t.TempDir(), "bad-manifest.json")
	if err := os.WriteFile(badManifest, []byte(`{"bad":true}`), 0o644); err != nil {
		t.Fatalf("write bad manifest: %v", err)
	}
	badCases = append(badCases, struct {
		name string
		args []string
	}{name: "bad_published_manifest", args: append(append([]string(nil), validArgs[:len(validArgs)-2]...), "-manifest", badManifest)})
	for _, tc := range badCases {
		t.Run(tc.name, func(t *testing.T) {
			var o, e bytes.Buffer
			if code := run(tc.args, &o, &e); code != 1 {
				t.Fatalf("run code=%d want 1 stdout=%q stderr=%q", code, o.String(), e.String())
			}
			if !strings.Contains(e.String(), "vlmconcurrencycheck:") {
				t.Fatalf("failure prefix missing: %q", e.String())
			}
		})
	}
}
