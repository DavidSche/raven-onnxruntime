package main

import (
	"encoding/json"
	"os"
	"strings"
	"testing"
)

const frozenReportPath = "../out/longdecode-chunked-prefill-report-qdq-int8.json"
const frozenReportSHA = "85f47fe87f1fc7331462c70fad116c80ba027ae652b1efc6bec8eb23177df0fb"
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
	if rep.CandidateVariant != "int8-qdq" || rep.MaxNewTokens != 256 || rep.PrefillChunkTokens != 256 || rep.RepeatPerProvider != 1 ||
		len(rep.Fixtures) != 5 || rep.Adopted || rep.CandidatePublished {
		t.Fatalf("unexpected candidate/adoption state: variant=%s max_new=%d repeat=%d fixtures=%d adopted=%v published=%v", rep.CandidateVariant, rep.MaxNewTokens, rep.RepeatPerProvider, len(rep.Fixtures), rep.Adopted, rep.CandidatePublished)
	}
	if !rep.Gate.Draft || rep.Gate.Signed || rep.Gate.AllPassed || rep.Gate.RecommendedForAdoption || rep.Gate.RecommendationIsBinding ||
		rep.Gate.PassedCount != 15 || rep.Gate.TotalCount != 18 {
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
			if o.Status != "passed" || len(o.Cases) != 5 || o.Benchmark == nil || o.Benchmark.Repeat != 1 {
				t.Fatalf("%s/%s did not complete 5 fixtures and 1 repeat: %+v", role, p, o)
			}
			for i, c := range o.Cases {
				fx := expectedFixtures[i]
				if c.GeneratedTokens != len(c.Tokens) || c.GeneratedTokens <= 0 || c.GeneratedTokens > fx.MaxNewTokens || c.PrefillChunks != fx.ExpectedPrefillChunks {
					t.Fatalf("%s/%s fixture[%d] invalid generated/token/chunk metadata: %+v", role, p, i, c)
				}
				wantFinish := "stop"
				if c.GeneratedTokens == fx.MaxNewTokens {
					wantFinish = "max_new_tokens"
				}
				if c.FinishReason != wantFinish {
					t.Fatalf("%s/%s fixture[%d] finish_reason=%q want %q: %+v", role, p, i, c.FinishReason, wantFinish, c)
				}
			}
		}
	}
	if rep.MultiFixture.AllCPUBaselineCandidateExact || rep.MultiFixture.AllCUDABaselineCandidateExact || rep.MultiFixture.AllCandidateCrossProviderMatch ||
		!rep.MultiFixture.AllBaselineCrossProviderMatch || !rep.MultiFixture.CanonicalFrozenPrefixPreserved ||
		!rep.MultiFixture.AllFixturesValidTermination || rep.MultiFixture.LongDecodeFixtures < 2 ||
		rep.MultiFixture.PrefillChunkTokens != 256 || rep.MultiFixture.ChunkedPrefillFixtures != 1 || !rep.MultiFixture.AllObservedPrefillChunksMatchExpected ||
		!rep.RepeatStability.AllRepeatedRunsTokenIdentical {
		t.Fatalf("multi-fixture/repeat stability did not reach all-true: %+v %+v", rep.MultiFixture, rep.RepeatStability)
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
	type mutation struct {
		name string
		edit func(*report)
	}
	mutations := []mutation{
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
		{"max_new_tokens", func(r *report) { r.MaxNewTokens = 255 }},
		{"prefill_chunk_tokens", func(r *report) { r.PrefillChunkTokens = 512 }},
		{"repeat_per_provider", func(r *report) { r.RepeatPerProvider = 2 }},
		{"fixtures_missing", func(r *report) { r.Fixtures = r.Fixtures[:3] }},
		{"fixtures_extra", func(r *report) { r.Fixtures = append(r.Fixtures, r.Fixtures[0]) }},
		{"fixtures_swapped", func(r *report) { r.Fixtures[0], r.Fixtures[1] = r.Fixtures[1], r.Fixtures[0] }},
		{"baseline_missing_cuda", func(r *report) { delete(r.Baseline, "cuda") }},
		{"candidate_missing_cpu", func(r *report) { delete(r.Candidate, "cpu") }},
		{"baseline_extra_provider", func(r *report) { r.Baseline["x"] = r.Baseline["cpu"] }},
		{"candidate_extra_provider", func(r *report) { r.Candidate["x"] = r.Candidate["cpu"] }},
		{"adopted_true", func(r *report) { r.Adopted = true }},
		{"adoption_status", func(r *report) { r.AdoptionStatus = "adopted" }},
	}
	add := func(name string, edit func(*report)) { mutations = append(mutations, mutation{name, edit}) }

	// Quantization metadata.
	add("quant_mode", func(r *report) { r.Quantization.Mode = "int8-dynamic" })
	add("quant_algorithm", func(r *report) { r.Quantization.Algorithm = "x" })
	add("quant_bits", func(r *report) { r.Quantization.Bits = 4 })
	add("quant_symmetric", func(r *report) { r.Quantization.Symmetric = false })
	add("quant_excluded_other", func(r *report) { r.Quantization.NodesExcluded = []string{"MatMul_03784"} })
	add("quant_excluded_extra", func(r *report) { r.Quantization.NodesExcluded = append(r.Quantization.NodesExcluded, "x") })
	add("quant_source_sha", func(r *report) { r.Quantization.SourceDecoder.SHA256 = strings.Repeat("0", 64) })
	add("quant_source_bytes", func(r *report) { r.Quantization.SourceDecoder.Bytes++ })
	add("quant_source_data_sha", func(r *report) { r.Quantization.SourceDecoder.DataSHA256 = strings.Repeat("0", 64) })
	add("quant_source_data_bytes", func(r *report) { r.Quantization.SourceDecoder.DataBytes++ })
	add("quant_candidate_sha", func(r *report) { r.Quantization.Candidate.SHA256 = strings.Repeat("0", 64) })
	add("quant_candidate_bytes", func(r *report) { r.Quantization.Candidate.Bytes++ })
	add("quant_candidate_data_sha", func(r *report) { r.Quantization.Candidate.DataSHA256 = strings.Repeat("0", 64) })
	add("quant_candidate_data_bytes", func(r *report) { r.Quantization.Candidate.DataBytes++ })

	// Prior evidence (Phase 40 + Phase 41).
	add("prior_logits_report_sha", func(r *report) { r.PriorEvidence.LogitsReportSHA256 = strings.Repeat("0", 64) })
	add("prior_logits_report_bytes", func(r *report) { r.PriorEvidence.LogitsReportBytes++ })
	add("prior_runtime_report_sha", func(r *report) { r.PriorEvidence.RuntimeReportSHA256 = strings.Repeat("0", 64) })
	add("prior_runtime_report_bytes", func(r *report) { r.PriorEvidence.RuntimeReportBytes++ })
	add("prior_logits_schema", func(r *report) { r.PriorEvidence.LogitsSchema = "x" })
	add("prior_runtime_schema", func(r *report) { r.PriorEvidence.RuntimeSchema = "x" })
	add("prior_total_passes", func(r *report) { r.PriorEvidence.LogitsTotalForwardPasses = 11 })
	add("prior_top1_match", func(r *report) { r.PriorEvidence.LogitsTop1MatchCount = 11 })
	add("prior_top1_agreement", func(r *report) { r.PriorEvidence.LogitsTop1Agreement = 0.99 })
	add("prior_min_cosine", func(r *report) { r.PriorEvidence.LogitsMinCosine = 0.995 })
	add("prior_hidden_max", func(r *report) { r.PriorEvidence.HiddenMaxAbs = 10.5 })
	add("prior_baseline_cpu_status", func(r *report) { r.PriorEvidence.RuntimeBaselineCPUStatus = "failed" })
	add("prior_baseline_cuda_status", func(r *report) { r.PriorEvidence.RuntimeBaselineCUDAStatus = "failed" })
	add("prior_candidate_cpu_status", func(r *report) { r.PriorEvidence.RuntimeCandidateCPUStatus = "failed" })
	add("prior_candidate_cuda_status", func(r *report) { r.PriorEvidence.RuntimeCandidateCUDAStatus = "failed" })
	add("prior_candidate_cpu_exact", func(r *report) { r.PriorEvidence.RuntimeCandidateCPUExact = 4 })
	add("prior_candidate_cuda_exact", func(r *report) { r.PriorEvidence.RuntimeCandidateCUDAExact = 4 })
	add("prior_fixture_count", func(r *report) { r.PriorEvidence.RuntimeCandidateFixtureCnt = 4 })
	add("prior_strict_cuda", func(r *report) { r.PriorEvidence.RuntimeCandidateStrictCUDA = false })
	add("prior_p41_report_sha", func(r *report) { r.PriorEvidence.Phase41ReportSHA256 = strings.Repeat("0", 64) })
	add("prior_p41_report_bytes", func(r *report) { r.PriorEvidence.Phase41ReportBytes++ })
	add("prior_p41_schema", func(r *report) { r.PriorEvidence.Phase41Schema = "x" })
	add("prior_p41_gate_version", func(r *report) { r.PriorEvidence.Phase41GateVersion = "x" })
	add("prior_p41_passed_count", func(r *report) { r.PriorEvidence.Phase41GatePassedCount = 10 })
	add("prior_p41_total_count", func(r *report) { r.PriorEvidence.Phase41GateTotalCount = 10 })
	add("prior_p41_all_passed", func(r *report) { r.PriorEvidence.Phase41GateAllPassed = false })
	add("prior_p41_recommended", func(r *report) { r.PriorEvidence.Phase41GateRecommended = false })
	add("prior_p41_adopted", func(r *report) { r.PriorEvidence.Phase41GateAdopted = true })
	add("prior_p41_max_new", func(r *report) { r.PriorEvidence.Phase41MaxNewTokens = 32 })
	add("prior_p41_generated", func(r *report) { r.PriorEvidence.Phase41GeneratedTokens = 63 })
	add("prior_p41_token_sha", func(r *report) { r.PriorEvidence.Phase41CanonicalTokenSHA256 = strings.Repeat("0", 64) })
	add("prior_p42_report_sha", func(r *report) { r.PriorEvidence.Phase42ReportSHA256 = strings.Repeat("0", 64) })
	add("prior_p42_report_bytes", func(r *report) { r.PriorEvidence.Phase42ReportBytes++ })
	add("prior_p42_schema", func(r *report) { r.PriorEvidence.Phase42Schema = "x" })
	add("prior_p42_gate_version", func(r *report) { r.PriorEvidence.Phase42GateVersion = "x" })
	add("prior_p42_passed_count", func(r *report) { r.PriorEvidence.Phase42GatePassedCount = 15 })
	add("prior_p42_total_count", func(r *report) { r.PriorEvidence.Phase42GateTotalCount = 15 })
	add("prior_p42_all_passed", func(r *report) { r.PriorEvidence.Phase42GateAllPassed = false })
	add("prior_p42_recommended", func(r *report) { r.PriorEvidence.Phase42GateRecommended = false })
	add("prior_p42_adopted", func(r *report) { r.PriorEvidence.Phase42GateAdopted = true })
	add("prior_p42_fixture_count", func(r *report) { r.PriorEvidence.Phase42FixtureCount = 3 })
	add("prior_p42_max_new", func(r *report) { r.PriorEvidence.Phase42MaxNewTokens = 128 })
	add("prior_p42_repeat", func(r *report) { r.PriorEvidence.Phase42RepeatPerProvider = 1 })
	add("prior_p42_long_decode", func(r *report) { r.PriorEvidence.Phase42LongDecodeFixtures = 1 })

	// Fixture metadata.
	for i, fx := range expectedFixtures {
		idx := i
		name := fx.Name
		add("fixture_"+name+"_name", func(r *report) { r.Fixtures[idx].Name = "x" })
		add("fixture_"+name+"_kind", func(r *report) { r.Fixtures[idx].Kind = "x" })
		add("fixture_"+name+"_seed", func(r *report) { r.Fixtures[idx].Seed++ })
		add("fixture_"+name+"_width", func(r *report) { r.Fixtures[idx].Width-- })
		add("fixture_"+name+"_height", func(r *report) { r.Fixtures[idx].Height-- })
		add("fixture_"+name+"_prompt", func(r *report) { r.Fixtures[idx].Prompt = "x" })
		add("fixture_"+name+"_max_new", func(r *report) { r.Fixtures[idx].MaxNewTokens = 32 })
		add("fixture_"+name+"_expected_chunks", func(r *report) { r.Fixtures[idx].ExpectedPrefillChunks = 3 })
		add("fixture_"+name+"_raw_sha", func(r *report) { r.Fixtures[idx].ImageRawRGBSHA256 = strings.Repeat("0", 64) })
		add("fixture_"+name+"_png_sha", func(r *report) { r.Fixtures[idx].FixturePNGSHA256 = strings.Repeat("0", 64) })
	}

	// Provider outcomes, cases, comparisons, benchmarks.
	provider := func(r *report, role, prov string) *providerOutcome {
		if role == "baseline" {
			return r.Baseline[prov]
		}
		return r.Candidate[prov]
	}
	for _, role := range []string{"baseline", "candidate"} {
		for _, prov := range []string{"cpu", "cuda"} {
			role, prov := role, prov
			prefix := role + "_" + prov + "_"
			add(prefix+"status", func(r *report) { provider(r, role, prov).Status = "run_failed" })
			add(prefix+"error", func(r *report) { provider(r, role, prov).Error = "x" })
			add(prefix+"provider", func(r *report) { provider(r, role, prov).Provider = "x" })
			add(prefix+"policy", func(r *report) { provider(r, role, prov).Policy = "x" })
			add(prefix+"execution_nil", func(r *report) { provider(r, role, prov).Execution = nil })
			add(prefix+"cases_nil", func(r *report) { provider(r, role, prov).Cases = nil })
			add(prefix+"cases_short", func(r *report) { provider(r, role, prov).Cases = provider(r, role, prov).Cases[:3] })
			add(prefix+"cases_extra", func(r *report) {
				o := provider(r, role, prov)
				o.Cases = append(o.Cases, o.Cases[0])
			})
			add(prefix+"benchmark_nil", func(r *report) { provider(r, role, prov).Benchmark = nil })
			add(prefix+"exec_policy", func(r *report) { provider(r, role, prov).Execution.Policy = "x" })
			add(prefix+"exec_provider", func(r *report) { provider(r, role, prov).Execution.Provider = "x" })
			add(prefix+"exec_ort", func(r *report) { provider(r, role, prov).Execution.ORTReportedVersion = "1.31.0" })
			add(prefix+"exec_cuda_init", func(r *report) {
				provider(r, role, prov).Execution.CUDAInitialized = !provider(r, role, prov).Execution.CUDAInitialized
			})
			add(prefix+"exec_strict", func(r *report) {
				provider(r, role, prov).Execution.StrictEP = !provider(r, role, prov).Execution.StrictEP
			})
			add(prefix+"exec_vision", func(r *report) { provider(r, role, prov).Execution.VisionProvider = "x" })
			add(prefix+"exec_embed", func(r *report) { provider(r, role, prov).Execution.EmbedProvider = "x" })
			add(prefix+"exec_decoder", func(r *report) { provider(r, role, prov).Execution.DecoderProvider = "x" })
			add(prefix+"exec_variant", func(r *report) { provider(r, role, prov).Execution.Variant = "x" })
			add(prefix+"exec_dtype", func(r *report) { provider(r, role, prov).Execution.ActivationDType = "float32" })
			add(prefix+"exec_graph", func(r *report) { provider(r, role, prov).Execution.GraphContractVersion = "2" })
			add(prefix+"exec_artifact", func(r *report) { provider(r, role, prov).Execution.ModelArtifactID = "x" })
			add(prefix+"exec_hash_verify", func(r *report) { provider(r, role, prov).Execution.HashVerifyEnabled = false })
			add(prefix+"exec_init_zero", func(r *report) { provider(r, role, prov).Execution.SessionInitSeconds = 0 })
			for i, fx := range expectedFixtures {
				idx, fname := i, fx.Name
				add(prefix+"case_"+fname+"_name", func(r *report) { provider(r, role, prov).Cases[idx].Name = "x" })
				add(prefix+"case_"+fname+"_max_new", func(r *report) { provider(r, role, prov).Cases[idx].MaxNewTokens = 32 })
				add(prefix+"case_"+fname+"_prompt_tokens", func(r *report) { provider(r, role, prov).Cases[idx].PromptTokens++ })
				add(prefix+"case_"+fname+"_image_tokens", func(r *report) { provider(r, role, prov).Cases[idx].ImageTokens++ })
				add(prefix+"case_"+fname+"_prefill_chunks", func(r *report) { provider(r, role, prov).Cases[idx].PrefillChunks++ })
				add(prefix+"case_"+fname+"_generated", func(r *report) { provider(r, role, prov).Cases[idx].GeneratedTokens-- })
				add(prefix+"case_"+fname+"_finish", func(r *report) {
					c := &provider(r, role, prov).Cases[idx]
					if c.GeneratedTokens == expectedFixtures[idx].MaxNewTokens {
						c.FinishReason = "stop"
					} else {
						c.FinishReason = "max_new_tokens"
					}
				})
				add(prefix+"case_"+fname+"_prefill_ms", func(r *report) { provider(r, role, prov).Cases[idx].PrefillDurationMS = 0 })
				add(prefix+"case_"+fname+"_decode_ms", func(r *report) { provider(r, role, prov).Cases[idx].DecodeDurationMS = 0 })
				add(prefix+"case_"+fname+"_wall", func(r *report) { provider(r, role, prov).Cases[idx].WallSeconds = 0 })
				add(prefix+"case_"+fname+"_tps", func(r *report) { provider(r, role, prov).Cases[idx].DecodeTokensPerSecond += 0.1 })
				add(prefix+"case_"+fname+"_token", func(r *report) { provider(r, role, prov).Cases[idx].Tokens[0] = 1 })
			}
			add(prefix+"bench_repeat", func(r *report) { provider(r, role, prov).Benchmark.Repeat = 2 })
			add(prefix+"bench_runs_short", func(r *report) { provider(r, role, prov).Benchmark.Runs = provider(r, role, prov).Benchmark.Runs[:0] })
			add(prefix+"bench_runs_extra", func(r *report) {
				b := provider(r, role, prov).Benchmark
				b.Runs = append(b.Runs, b.Runs[0])
			})
			add(prefix+"bench_identical_false", func(r *report) { provider(r, role, prov).Benchmark.TokensIdenticalToCanonicalCase = false })
			add(prefix+"bench_timing_flag", func(r *report) { provider(r, role, prov).Benchmark.TimingObservationOnly = false })
			add(prefix+"bench_run_tokens", func(r *report) { provider(r, role, prov).Benchmark.Runs[0].Tokens[0] = 1 })
			add(prefix+"bench_run_wall", func(r *report) { provider(r, role, prov).Benchmark.Runs[0].WallSeconds = 0 })
			add(prefix+"bench_run_prefill", func(r *report) { provider(r, role, prov).Benchmark.Runs[0].PrefillDurationMS = 0 })
			add(prefix+"bench_run_decode", func(r *report) { provider(r, role, prov).Benchmark.Runs[0].DecodeDurationMS = 0 })
			add(prefix+"bench_run_tps", func(r *report) { provider(r, role, prov).Benchmark.Runs[0].DecodeTokensPerSecond += 0.1 })
			for _, field := range []string{"median_wall", "min_wall", "max_wall", "median_prefill", "min_prefill", "max_prefill", "median_decode", "min_decode", "max_decode", "median_tps", "min_tps", "max_tps"} {
				field := field
				add(prefix+"bench_"+field, func(r *report) {
					b := provider(r, role, prov).Benchmark
					switch field {
					case "median_wall":
						b.MedianWallSeconds += 0.01
					case "min_wall":
						b.MinWallSeconds += 0.01
					case "max_wall":
						b.MaxWallSeconds += 0.01
					case "median_prefill":
						b.MedianPrefillDurationMS += 0.01
					case "min_prefill":
						b.MinPrefillDurationMS += 0.01
					case "max_prefill":
						b.MaxPrefillDurationMS += 0.01
					case "median_decode":
						b.MedianDecodeDurationMS += 0.01
					case "min_decode":
						b.MinDecodeDurationMS += 0.01
					case "max_decode":
						b.MaxDecodeDurationMS += 0.01
					case "median_tps":
						b.MedianDecodeTokensPerSecond += 0.01
					case "min_tps":
						b.MinDecodeTokensPerSecond += 0.01
					case "max_tps":
						b.MaxDecodeTokensPerSecond += 0.01
					}
				})
			}
		}
	}
	add("baseline_comparisons_nonempty", func(r *report) {
		r.Baseline["cpu"].Comparisons = []caseComparison{{Name: "x"}}
	})
	add("candidate_comparisons_short", func(r *report) { r.Candidate["cpu"].Comparisons = r.Candidate["cpu"].Comparisons[:3] })
	add("candidate_comparisons_extra", func(r *report) {
		o := r.Candidate["cpu"]
		o.Comparisons = append(o.Comparisons, o.Comparisons[0])
	})
	add("candidate_comparisons_entry_name", func(r *report) { r.Candidate["cpu"].Comparisons[0].Name = "x" })
	add("candidate_comparisons_entry_max_new", func(r *report) { r.Candidate["cpu"].Comparisons[0].MaxNewTokens = 63 })
	add("candidate_comparisons_entry_tokens", func(r *report) { r.Candidate["cpu"].Comparisons[0].CandidateTokens[0] = 1 })
	add("candidate_comparisons_entry_baseline_tokens", func(r *report) { r.Candidate["cpu"].Comparisons[0].BaselineTokens[0] = 1 })
	add("candidate_comparisons_entry_exact", func(r *report) {
		r.Candidate["cpu"].Comparisons[0].ExactMatch = !r.Candidate["cpu"].Comparisons[0].ExactMatch
	})
	add("candidate_comparisons_entry_prefix", func(r *report) { r.Candidate["cpu"].Comparisons[0].MatchedPrefixTokens-- })
	add("candidate_comparisons_entry_mismatch", func(r *report) { r.Candidate["cpu"].Comparisons[0].FirstMismatchIndex = 0 })

	// Multi-fixture summary.
	add("summary_fixture_count", func(r *report) { r.MultiFixture.FixtureCount = 4 })
	add("summary_prefill_chunk_tokens", func(r *report) { r.MultiFixture.PrefillChunkTokens = 512 })
	add("summary_chunked_fixtures", func(r *report) { r.MultiFixture.ChunkedPrefillFixtures = 0 })
	add("summary_all_chunks_expected", func(r *report) { r.MultiFixture.AllObservedPrefillChunksMatchExpected = false })
	add("summary_all_cpu_exact", func(r *report) {
		r.MultiFixture.AllCPUBaselineCandidateExact = !r.MultiFixture.AllCPUBaselineCandidateExact
	})
	add("summary_all_cuda_exact", func(r *report) {
		r.MultiFixture.AllCUDABaselineCandidateExact = !r.MultiFixture.AllCUDABaselineCandidateExact
	})
	add("summary_all_candidate_cross", func(r *report) {
		r.MultiFixture.AllCandidateCrossProviderMatch = !r.MultiFixture.AllCandidateCrossProviderMatch
	})
	add("summary_all_baseline_cross", func(r *report) { r.MultiFixture.AllBaselineCrossProviderMatch = false })
	add("summary_canonical_prefix", func(r *report) { r.MultiFixture.CanonicalFrozenPrefixPreserved = false })
	add("summary_valid_termination", func(r *report) { r.MultiFixture.AllFixturesValidTermination = false })
	add("summary_long_decode_fixtures", func(r *report) { r.MultiFixture.LongDecodeFixtures = 1 })
	add("summary_timing_flag", func(r *report) { r.MultiFixture.TimingBenchmarkObservationOnly = false })
	add("summary_fixtures_short", func(r *report) { r.MultiFixture.Fixtures = r.MultiFixture.Fixtures[:4] })
	add("summary_fixtures_extra", func(r *report) {
		r.MultiFixture.Fixtures = append(r.MultiFixture.Fixtures, r.MultiFixture.Fixtures[0])
	})
	for i, fx := range expectedFixtures {
		idx, fname := i, fx.Name
		add("summary_"+fname+"_name", func(r *report) { r.MultiFixture.Fixtures[idx].Name = "x" })
		for _, field := range []string{"sha_baseline_cpu", "sha_baseline_cuda", "sha_candidate_cpu", "sha_candidate_cuda"} {
			field := field
			add("summary_"+fname+"_"+field, func(r *report) {
				s := &r.MultiFixture.Fixtures[idx]
				switch field {
				case "sha_baseline_cpu":
					s.TokenSHA256BaselineCPU = strings.Repeat("0", 64)
				case "sha_baseline_cuda":
					s.TokenSHA256BaselineCUDA = strings.Repeat("0", 64)
				case "sha_candidate_cpu":
					s.TokenSHA256CandidateCPU = strings.Repeat("0", 64)
				case "sha_candidate_cuda":
					s.TokenSHA256CandidateCUDA = strings.Repeat("0", 64)
				}
			})
		}
		for _, field := range []string{"cpu_exact", "cuda_exact", "candidate_cross", "baseline_cross", "cpu_prefix", "cpu_mismatch", "cuda_prefix", "cuda_mismatch", "base_cpu_gen", "base_cuda_gen", "cand_cpu_gen", "cand_cuda_gen", "base_cpu_finish", "base_cuda_finish", "cand_cpu_finish", "cand_cuda_finish"} {
			field := field
			add("summary_"+fname+"_"+field, func(r *report) {
				s := &r.MultiFixture.Fixtures[idx]
				switch field {
				case "cpu_exact":
					s.CPUBaselineCandidateExact = !s.CPUBaselineCandidateExact
				case "cuda_exact":
					s.CUDABaselineCandidateExact = !s.CUDABaselineCandidateExact
				case "candidate_cross":
					s.CandidateCPUCUDAMatch = !s.CandidateCPUCUDAMatch
				case "baseline_cross":
					s.BaselineCPUCUDAMatch = false
				case "cpu_prefix":
					s.CPUMatchedPrefixTokens--
				case "cpu_mismatch":
					s.CPUFirstMismatchIndex = 0
				case "cuda_prefix":
					s.CUDAMatchedPrefixTokens--
				case "cuda_mismatch":
					s.CUDAFirstMismatchIndex = 0
				case "base_cpu_gen":
					s.BaselineCPUGeneratedTokens--
				case "base_cuda_gen":
					s.BaselineCUDAGeneratedTokens--
				case "cand_cpu_gen":
					s.CandidateCPUGeneratedTokens--
				case "cand_cuda_gen":
					s.CandidateCUDAGeneratedTokens--
				case "base_cpu_finish":
					if s.BaselineCPUFinishReason == "stop" {
						s.BaselineCPUFinishReason = "max_new_tokens"
					} else {
						s.BaselineCPUFinishReason = "stop"
					}
				case "base_cuda_finish":
					if s.BaselineCUDAFinishReason == "stop" {
						s.BaselineCUDAFinishReason = "max_new_tokens"
					} else {
						s.BaselineCUDAFinishReason = "stop"
					}
				case "cand_cpu_finish":
					if s.CandidateCPUFinishReason == "stop" {
						s.CandidateCPUFinishReason = "max_new_tokens"
					} else {
						s.CandidateCPUFinishReason = "stop"
					}
				case "cand_cuda_finish":
					if s.CandidateCUDAFinishReason == "stop" {
						s.CandidateCUDAFinishReason = "max_new_tokens"
					} else {
						s.CandidateCUDAFinishReason = "stop"
					}
				}
			})
		}
	}

	// Repeat stability.
	add("repeat_fixture", func(r *report) { r.RepeatStability.Fixture = "x" })
	add("repeat_additional_repeat", func(r *report) { r.RepeatStability.AdditionalRepeat = 2 })
	add("repeat_baseline_cpu", func(r *report) { r.RepeatStability.BaselineCPUTokensIdentical = false })
	add("repeat_baseline_cuda", func(r *report) { r.RepeatStability.BaselineCUDATokensIdentical = false })
	add("repeat_candidate_cpu", func(r *report) { r.RepeatStability.CandidateCPUTokensIdentical = false })
	add("repeat_candidate_cuda", func(r *report) { r.RepeatStability.CandidateCUDATokensIdentical = false })
	add("repeat_all", func(r *report) { r.RepeatStability.AllRepeatedRunsTokenIdentical = false })

	// Gate v3.
	add("gate_version", func(r *report) { r.Gate.GateVersion = "x" })
	add("gate_draft_false", func(r *report) { r.Gate.Draft = false })
	add("gate_signed_true", func(r *report) { r.Gate.Signed = true })
	add("gate_adopted_true", func(r *report) { r.Gate.Adopted = true })
	add("gate_status", func(r *report) { r.Gate.AdoptionStatus = "adopted" })
	add("gate_binding_true", func(r *report) { r.Gate.RecommendationIsBinding = true })
	add("gate_criteria_short", func(r *report) { r.Gate.Criteria = r.Gate.Criteria[:17] })
	add("gate_criteria_extra", func(r *report) { r.Gate.Criteria = append(r.Gate.Criteria, r.Gate.Criteria[0]) })
	add("gate_criterion_id", func(r *report) { r.Gate.Criteria[0].ID = "x" })
	add("gate_criterion_desc", func(r *report) { r.Gate.Criteria[1].Description = "x" })
	add("gate_criterion_threshold", func(r *report) { r.Gate.Criteria[2].Threshold = ">= 99" })
	add("gate_criterion_observed", func(r *report) { r.Gate.Criteria[3].Observed = "x" })
	add("gate_criterion_pass", func(r *report) { r.Gate.Criteria[4].Pass = false })
	add("gate_passed_count", func(r *report) { r.Gate.PassedCount-- })
	add("gate_total_count", func(r *report) { r.Gate.TotalCount-- })
	add("gate_all_passed", func(r *report) { r.Gate.AllPassed = true })
	add("gate_recommended", func(r *report) { r.Gate.RecommendedForAdoption = true })
	add("gate_failed_criterion_pass", func(r *report) { r.Gate.Criteria[7].Pass = true })
	add("gate_blockers_short", func(r *report) { r.Gate.BlockingReasons = r.Gate.BlockingReasons[:1] })
	add("gate_blockers_missing_draft", func(r *report) { r.Gate.BlockingReasons = []string{"no task-quality evaluation"} })
	add("gate_blockers_missing_task_quality", func(r *report) { r.Gate.BlockingReasons = []string{"gate is a draft proposal and is unsigned"} })

	// Limitations.
	add("limitations_short", func(r *report) { r.Limitations = r.Limitations[:5] })
	add("limitations_extra", func(r *report) { r.Limitations = append(r.Limitations, "x") })
	for i := range []int{0, 1, 2, 3, 4, 5} {
		idx := i
		add("limitations_missing_"+string(rune('a'+idx)), func(r *report) { r.Limitations[idx] = "x" })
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
	if err := json.Unmarshal(mraw, &m); err != nil {
		t.Fatalf("parse manifest third time: %v", err)
	}
	rep34 := m.VLM.Validation.Reports["fp16_L5_e2e"]
	rep34.SHA256 = strings.Repeat("0", 64)
	m.VLM.Validation.Reports["fp16_L5_e2e"] = rep34
	if err := bindManifest(&m, "int8-qdq"); err == nil {
		t.Fatal("manifest with mutated Phase 34 report digest was accepted")
	}
}
