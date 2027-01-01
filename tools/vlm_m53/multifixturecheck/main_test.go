package main

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func loadFrozen(t *testing.T) []byte {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join("..", "out", "prefill-multifixture-attribution-report.json"))
	if err != nil {
		t.Fatalf("read frozen report: %v", err)
	}
	return raw
}

func TestFrozenReportDecodeAndValidate(t *testing.T) {
	raw := loadFrozen(t)
	if string(raw) != frozenReportJSON {
		t.Fatal("frozen report file differs from embedded constant")
	}
	if _, err := validateReport(raw); err != nil {
		t.Fatalf("validate frozen report: %v", err)
	}
	if _, err := validateReport([]byte(frozenReportJSON)); err != nil {
		t.Fatalf("validate embedded report: %v", err)
	}
}

func TestStrictDecodeRejectsUnknownAndTrailing(t *testing.T) {
	raw := []byte(frozenReportJSON)
	unknown := bytes.Replace(raw, []byte("{\n"), []byte("{\n  \"unknown_field\": 1,\n"), 1)
	if _, err := decodeStrict(unknown); err == nil || !strings.Contains(err.Error(), "unknown field") {
		t.Fatalf("unknown field err=%v", err)
	}
	nested := bytes.Replace(raw, []byte("\"os\": \"windows\""), []byte("\"os\": \"windows\", \"bogus\": 1"), 1)
	if _, err := decodeStrict(nested); err == nil || !strings.Contains(err.Error(), "unknown field") {
		t.Fatalf("nested unknown field err=%v", err)
	}
	trailing := append(append([]byte(nil), raw...), []byte("{}\n")...)
	if _, err := decodeStrict(trailing); err == nil || !strings.Contains(err.Error(), "trailing") {
		t.Fatalf("trailing err=%v", err)
	}
}

func TestValidateReportRejectsBytesMutation(t *testing.T) {
	raw := loadFrozen(t)
	mut := bytes.Replace(raw, []byte(adoptionStatus), []byte("diagnostic_evidence_only_no_publix"), 1)
	if bytes.Equal(mut, raw) {
		t.Fatal("mutation did not change report")
	}
	if _, err := validateReport(mut); err == nil {
		t.Fatal("mutated report accepted")
	}
	if _, err := validateReport(raw[:len(raw)-1]); err == nil {
		t.Fatal("truncated report accepted")
	}
}

func cloneReport(t *testing.T) *report {
	t.Helper()
	rep, err := decodeStrict([]byte(frozenReportJSON))
	if err != nil {
		t.Fatalf("decode frozen: %v", err)
	}
	return rep
}

func findComp(r *report, id string) *comparisonRecord {
	for i := range r.Comparisons {
		if r.Comparisons[i].ID == id {
			return &r.Comparisons[i]
		}
	}
	panic("comparison not found: " + id)
}

func TestSemanticMutationsRejected(t *testing.T) {
	mutations := []struct {
		name string
		mut  func(*report)
	}{
		{"schema", func(r *report) { r.Schema = "x" }},
		{"generated_at", func(r *report) { r.GeneratedAt = "not-a-time" }},
		{"method", func(r *report) { r.Method = "no known markers" }},
		{"host", func(r *report) { r.Host.GPUName = "other" }},
		{"config_case_ids", func(r *report) { r.Config.CaseIDs = r.Config.CaseIDs[:8] }},
		{"config_layers", func(r *report) { r.Config.ExpectedKVLayers = []int{0, 13} }},
		{"config_max_new", func(r *report) { r.Config.MaxNewTokens = 2 }},
		{"fixtures_count", func(r *report) { r.Fixtures = r.Fixtures[:8] }},
		{"fixture_case", func(r *report) { r.Fixtures[0].CaseID = "other" }},
		{"fixture_image_hash", func(r *report) { r.Fixtures[0].FixtureImage.SHA256 = "00" }},
		{"fixture_golden_binding", func(r *report) { r.Fixtures[0].GoldenJSON.SHA256 = "00" }},
		{"fixture_chat_hash", func(r *report) { r.Fixtures[0].ChatTextSHA256 = "00" }},
		{"fixture_blank_tokens", func(r *report) { r.Fixtures[6].InputTokens = 112 }},
		{"fixture_blank_golden_hash", func(r *report) { r.Fixtures[6].FixtureImage.SHA256 = "00" }},
		{"fixture_nonblank_tokens", func(r *report) { r.Fixtures[0].GoldenInputTokens = 180 }},
		{"fixture_top1", func(r *report) { r.Fixtures[0].ExpectedDecodeNextTokenID = 1 }},
		{"published_manifest", func(r *report) { r.PublishedArtifact.Manifest.SHA256 = "00" }},
		{"published_unchanged", func(r *report) { r.PublishedArtifact.DataUnchanged = false }},
		{"candidate_graph", func(r *report) { r.CandidateArtifact.GraphContractVersion = 3 }},
		{"candidate_variant", func(r *report) { r.CandidateArtifact.ActiveVariant = "fp32" }},
		{"conversion_record", func(r *report) { r.ConversionEvidence.RecordSHA256 = "00" }},
		{"conversion_nodes", func(r *report) { r.ConversionEvidence.OutputDynamicKVConcatNodes = 55 }},
		{"runtime_sources_missing", func(r *report) { delete(r.RuntimeSources, expectedRuntimeSourceKeys[0]) }},
		{"runtime_sources_extra", func(r *report) { r.RuntimeSources["extra.go"] = fileHash{SHA256: strings.Repeat("a", 64), Bytes: 1} }},
		{"run_id", func(r *report) { r.Runs[0].ID = "other" }},
		{"run_case", func(r *report) { r.Runs[0].CaseID = "wrong_case" }},
		{"run_prompt_tokens", func(r *report) { r.Runs[0].PromptTokens = 180 }},
		{"run_mask", func(r *report) { r.Runs[0].AttentionMaskLengths = []int{180} }},
		{"run_storage", func(r *report) { r.Runs[0].KVStorageLen = 180 }},
		{"run_chunks", func(r *report) { r.Runs[0].PrefillChunks = 2 }},
		{"run_top1", func(r *report) { r.Runs[0].LogitsTop1ID = 1 }},
		{"run_kv_shape", func(r *report) { r.Runs[0].KV[0].Shape = [3]int{8, 180, 128} }},
		{"run_kv_name", func(r *report) { r.Runs[0].KV[1].Name = "bad" }},
		{"run_execution", func(r *report) { r.Runs[0].Execution.StrictEP = false }},
		{"run_embed_gpu", func(r *report) { r.Runs[0].EmbedOnGPU = true }},
		{"run_embed_provider", func(r *report) { r.Runs[18].Execution.EmbedProvider = "cpu" }},
		{"run_injected", func(r *report) { r.Runs[0].VisionInjected = true }},
		{"run_injected_source", func(r *report) { r.Runs[37].VisionSource = "computed" }},
		{"run_chunk_embedding_len", func(r *report) { r.Runs[0].Chunks[0].Embeddings.Length = 1 }},
		{"run_chunk_mask", func(r *report) { r.Runs[0].Chunks[0].MaskLen = 1 }},
		{"comparison_id", func(r *report) { r.Comparisons[0].ID = "other" }},
		{"comparison_category", func(r *report) { r.Comparisons[0].Category = "graph_contract" }},
		{"comparison_a", func(r *report) { r.Comparisons[0].A = "other" }},
		{"comparison_top1", func(r *report) { r.Comparisons[0].Logits.Top1Equal = false }},
		{"comparison_exact", func(r *report) {
			c := findComp(r, "embed_v3_square_1to1_1obj")
			c.Logits.Exact = true
			c.Logits.MaxAbsDiff = 1
		}},
		{"comparison_kv", func(r *report) {
			c := findComp(r, "total_provider_square_1to1_1obj")
			c.KV[2].Exact = true
			c.KV[2].MaxAbsDiff = 1
		}},
		{"comparison_chunk_exact", func(r *report) {
			c := findComp(r, "total_provider_square_1to1_1obj")
			c.ChunkOutputsExact = !c.ChunkOutputsExact
		}},
		{"analysis_rows", func(r *report) { r.Analysis.CaseRows = r.Analysis.CaseRows[:1] }},
		{"analysis_row_case", func(r *report) { r.Analysis.CaseRows[0].CaseID = "other" }},
		{"analysis_row_prompt", func(r *report) { r.Analysis.CaseRows[0].PromptTokens = 180 }},
		{"analysis_row_total_max", func(r *report) { r.Analysis.CaseRows[0].TotalProviderLogitsMaxAbsDiff += 1 }},
		{"analysis_row_embed", func(r *report) { r.Analysis.CaseRows[0].EmbedV3Exact = false }},
		{"analysis_row_top", func(r *report) { r.Analysis.CaseRows[0].V3CUDATop1ID = 1 }},
		{"analysis_matrix_count", func(r *report) { r.Analysis.Matrix.RunCount = 62 }},
		{"analysis_matrix_max", func(r *report) { r.Analysis.Matrix.TotalProviderLogitsMaxAbsDiff += 1 }},
		{"analysis_matrix_embed_count", func(r *report) { r.Analysis.Matrix.CUDAEmbedProviderRunCount = 17 }},
		{"gate_id", func(r *report) { r.GateChecks[0].ID = "other" }},
		{"gate_detail", func(r *report) { r.GateChecks[0].Detail = " " }},
		{"gate_all_flip", func(r *report) { r.GateAllPassed = !frozenGateAll }},
		{"gate_pass_flip", func(r *report) { r.GateChecks[0].Passed = !r.GateChecks[0].Passed }},
		{"recommended", func(r *report) { r.Recommended = true }},
		{"adopted", func(r *report) { r.Adopted = true }},
		{"published_modified", func(r *report) { r.PublishedArtifactModified = true }},
		{"production_changed", func(r *report) { r.ProductionDefaultChanged = true }},
		{"adoption_status", func(r *report) { r.AdoptionStatus = "adopted" }},
		{"limitations", func(r *report) { r.Limitations = r.Limitations[:1] }},
		{"limitation_empty", func(r *report) { r.Limitations[0] = "" }},
	}
	for _, tc := range mutations {
		t.Run(tc.name, func(t *testing.T) {
			rep := cloneReport(t)
			tc.mut(rep)
			if err := validateSemantics(rep); err == nil {
				t.Fatalf("mutation %s accepted", tc.name)
			}
		})
	}
}

func TestSourceManifestVerification(t *testing.T) {
	manifestPath := filepath.Join("..", "out", "phase53_source_manifest.txt")
	repoRoot := filepath.Join("..", "..", "..")
	if _, err := os.Stat(manifestPath); err != nil {
		t.Skipf("source manifest not present: %v", err)
	}
	entries, err := validateSourceManifest(manifestPath, repoRoot)
	if err != nil {
		t.Fatalf("validate source manifest: %v", err)
	}
	rep, err := decodeStrict([]byte(frozenReportJSON))
	if err != nil {
		t.Fatalf("decode frozen: %v", err)
	}
	for key, want := range rep.RuntimeSources {
		got, ok := entries[key]
		if !ok || got != want {
			t.Fatalf("runtime source %s not bound to manifest", key)
		}
	}
	raw, err := os.ReadFile(manifestPath)
	if err != nil {
		t.Fatal(err)
	}
	text := string(raw)
	badCases := []struct {
		name string
		mut  string
	}{
		{"cr", strings.Replace(text, "\n", "\r\n", 1)},
		{"no_trailing_newline", strings.TrimSuffix(text, "\n")},
		{"bad_aggregate", strings.Replace(text, sourceManifestAgg, strings.Repeat("0", 64), 1)},
		{"bad_count", strings.Replace(text, "# files "+itoaSmall(sourceManifestFiles), "# files "+itoaSmall(sourceManifestFiles+1), 1)},
		{"bad_lines", strings.Replace(text, " lines "+itoaSmall(sourceManifestLines), " lines "+itoaSmall(sourceManifestLines+1), 1)},
		{"hash_mismatch", strings.Replace(text, entries[expectedRuntimeSourceKeys[0]].SHA256, strings.Repeat("0", 64), 1)},
		{"checker_included", text + strings.Repeat("0", 64) + "  tools/vlm_m53/multifixturecheck/main.go\n"},
		{"outside_root", strings.Replace(text, "  tools/vlm_m53/02_hash_sources.py", "  other/x.py", 1)},
	}
	for _, tc := range badCases {
		t.Run(tc.name, func(t *testing.T) {
			p := filepath.Join(t.TempDir(), "manifest.txt")
			if err := os.WriteFile(p, []byte(tc.mut), 0644); err != nil {
				t.Fatal(err)
			}
			if _, err := validateSourceManifest(p, repoRoot); err == nil {
				t.Fatalf("mutated manifest %s accepted", tc.name)
			}
		})
	}
	lines := strings.Split(strings.TrimSuffix(text, "\n"), "\n")
	swapped := append([]string(nil), lines...)
	swapped[5], swapped[6] = swapped[6], swapped[5]
	p := filepath.Join(t.TempDir(), "unsorted.txt")
	if err := os.WriteFile(p, []byte(strings.Join(swapped, "\n")+"\n"), 0644); err != nil {
		t.Fatal(err)
	}
	if _, err := validateSourceManifest(p, repoRoot); err == nil {
		t.Fatal("unsorted manifest accepted")
	}
}

func itoaSmall(n int) string {
	if n == 0 {
		return "0"
	}
	neg := n < 0
	if neg {
		n = -n
	}
	var b [24]byte
	i := len(b)
	for n > 0 {
		i--
		b[i] = byte('0' + n%10)
		n /= 10
	}
	if neg {
		i--
		b[i] = '-'
	}
	return string(b[i:])
}

func TestBindingsWhenPresent(t *testing.T) {
	rep, err := decodeStrict([]byte(frozenReportJSON))
	if err != nil {
		t.Fatalf("decode frozen: %v", err)
	}
	repoRoot := filepath.Join("..", "..", "..")
	pub := filepath.Join(repoRoot, "models", "vlm", "wevisone-vl-2b-onnx")
	if info, err := os.Stat(filepath.Join(pub, "manifest.json")); err == nil && !info.IsDir() {
		if err := verifyManifestBinding(rep, "published", pub); err != nil {
			t.Fatalf("published manifest binding: %v", err)
		}
	} else {
		t.Logf("published manifest not present, skipped: %v", err)
	}
	cand := `E:\study-place\Davidche\2026\raven\_vlm_m47\2b-v4`
	if info, err := os.Stat(filepath.Join(cand, "manifest.json")); err == nil && !info.IsDir() {
		if err := verifyManifestBinding(rep, "candidate", cand); err != nil {
			t.Fatalf("candidate manifest binding: %v", err)
		}
	} else {
		t.Logf("candidate manifest not present, skipped: %v", err)
	}
	rec := `E:\study-place\Davidche\2026\raven\_vlm_m47\2b-record.json`
	if info, err := os.Stat(rec); err == nil && !info.IsDir() {
		if err := verifyConversionRecord(rep, rec); err != nil {
			t.Fatalf("conversion record binding: %v", err)
		}
	} else {
		t.Logf("conversion record not present, skipped: %v", err)
	}
}

func TestRunEndToEndWhenAssetsPresent(t *testing.T) {
	reportPath := filepath.Join("..", "out", "prefill-multifixture-attribution-report.json")
	manifestPath := filepath.Join("..", "out", "phase53_source_manifest.txt")
	repoRoot := filepath.Join("..", "..", "..")
	if _, err := os.Stat(reportPath); err != nil {
		t.Skipf("frozen report missing: %v", err)
	}
	pub := filepath.Join(repoRoot, "models", "vlm", "wevisone-vl-2b-onnx")
	if _, err := os.Stat(filepath.Join(pub, "manifest.json")); err != nil {
		t.Skipf("published manifest missing: %v", err)
	}
	if err := run(reportPath, reportSHA256, pub, publishedManifestSHA, "", "", "", manifestPath, repoRoot); err != nil {
		t.Fatalf("e2e run: %v", err)
	}
}
