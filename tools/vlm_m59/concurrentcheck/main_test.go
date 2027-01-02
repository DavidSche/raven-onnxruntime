package main

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func loadReportRaw(t *testing.T) []byte {
	t.Helper()
	path := filepath.Join("..", "out", "phase59_qwen3vl_4b_concurrency_cancellation.json")
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Skipf("frozen report missing at %s: %v", path, err)
	}
	return raw
}

func loadManifestRaw(t *testing.T) []byte {
	t.Helper()
	path := filepath.Join("..", "out", "phase59_source_manifest.txt")
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Skipf("source manifest missing at %s: %v", path, err)
	}
	return raw
}

func freshReport(t *testing.T) (*report, []byte) {
	t.Helper()
	raw := loadReportRaw(t)
	r, err := decodeReport(raw)
	if err != nil {
		t.Fatalf("decodeReport: %v", err)
	}
	return r, raw
}

func TestFrozenReportValid(t *testing.T) {
	raw := loadReportRaw(t)
	r, err := validateReport(raw, reportSHA256)
	if err != nil {
		t.Fatalf("validateReport: %v", err)
	}
	if r.GateTotal != gateTotalExpect || r.GatePassed != gateTotalExpect || !r.GateAllPassed {
		t.Fatalf("unexpected gate summary: %d/%d all=%v", r.GatePassed, r.GateTotal, r.GateAllPassed)
	}
	repoRoot := filepath.Join("..", "..", "..")
	sm := loadManifestRaw(t)
	if err := validateSourceManifest(sm, repoRoot); err != nil {
		t.Fatalf("validateSourceManifest: %v", err)
	}
	manifestPath := filepath.Join(repoRoot, "models", "vlm", "qwen3-vl-4b-onnx", "manifest.json")
	if modelRaw, err := os.ReadFile(manifestPath); err == nil {
		if err := validateModelManifest(modelRaw, r); err != nil {
			t.Fatalf("validateModelManifest: %v", err)
		}
	}
	manifest2BPath := filepath.Join(repoRoot, "models", "vlm", "wevisone-vl-2b-onnx", "manifest.json")
	if model2BRaw, err := os.ReadFile(manifest2BPath); err == nil {
		if err := validateModelManifest2B(model2BRaw); err != nil {
			t.Fatalf("validateModelManifest2B: %v", err)
		}
	}
}

func TestReportByteAndDecodeGuards(t *testing.T) {
	raw := loadReportRaw(t)
	if _, err := validateReport(raw, reportSHA256); err != nil {
		t.Fatalf("baseline validateReport failed: %v", err)
	}
	cases := []struct {
		name string
		raw  []byte
		sha  string
	}{
		{"wrong-sha-argument", raw, strings.Repeat("0", 64)},
		{"truncated", raw[:len(raw)-1], reportSHA256},
		{"extra-byte", append(append([]byte(nil), raw...), ' '), reportSHA256},
		{"cr-injected", bytes.Replace(raw, []byte("\n"), []byte("\r\n"), 1), reportSHA256},
		{"mutated-byte", bytes.Replace(raw, []byte(`"schema"`), []byte(`"schemb"`), 1), reportSHA256},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := validateReport(tc.raw, tc.sha); err == nil {
				t.Fatalf("validateReport accepted %s", tc.name)
			}
		})
	}
	// Unknown field is rejected by DisallowUnknownFields.
	withUnknown := bytes.Replace(raw, []byte(`"schema":`), []byte(`"unexpected_field": 1, "schema":`), 1)
	if _, err := decodeReport(withUnknown); err == nil {
		t.Fatalf("decodeReport accepted unknown field")
	}
	// Trailing JSON value is rejected by the second Decode.
	withTrailing := append(append([]byte(nil), raw...), []byte(`{"x":1}`)...)
	if _, err := decodeReport(withTrailing); err == nil {
		t.Fatalf("decodeReport accepted trailing JSON")
	}
}

func TestReportSemanticMutations(t *testing.T) {
	cases := []struct {
		name   string
		mutate func(*report)
	}{
		{"top-schema", func(r *report) { r.Schema = "x" }},
		{"top-report-type", func(r *report) { r.ReportType = "x" }},
		{"top-method", func(r *report) { r.Method = "x" }},
		{"generated-at", func(r *report) { r.GeneratedAt = "not-a-time" }},
		{"adoption-status", func(r *report) { r.AdoptionStatus = "adopted" }},
		{"production-flag", func(r *report) { r.ProductionCodeChanged = true }},
		{"host-os", func(r *report) { r.Host.OS = "linux" }},
		{"host-ort", func(r *report) { r.Host.ORTVersion = "" }},
		{"host-gpu-total", func(r *report) { r.Host.GPUTotalMiB = 0 }},
		{"artifact-manifest-sha", func(r *report) { r.Artifact.ManifestSHA256 = strings.Repeat("0", 64) }},
		{"artifact-graph-bytes", func(r *report) { r.Artifact.DecoderGraphBytes++ }},
		{"fixture-text-sha", func(r *report) { r.Fixtures[0].TextSHA256 = "bad" }},
		{"fixture-prompt-tokens", func(r *report) { r.Fixtures[1].PromptTokens++ }},
		{"probe-temperature", func(r *report) { r.ProbeConfig.Temperature = 1 }},
		{"probe-hash-verify", func(r *report) { r.ProbeConfig.HashVerifyEnabled = false }},
		{"execution-provider", func(r *report) { r.Execution.Provider = "cpu" }},
		{"execution-strict", func(r *report) { r.Execution.StrictEP = false }},
		{"execution-variant", func(r *report) { r.Execution.Variant = "fp32" }},
		{"init-ms-zero", func(r *report) { r.InitMS = 0 }},
		{"warmup-token", func(r *report) { r.Warmup.TokenIDs[0]++ }},
		{"baseline-mean", func(r *report) { r.BaselineMatrix[0].MeanLatencyMS += 1 }},
		{"baseline-all-exact", func(r *report) { r.BaselineMatrix[0].AllExact = false }},
		{"baseline-token", func(r *report) { r.BaselineMatrix[1].Repeats[0].TokenIDs[1]++ }},
		{"baseline-latency-zero", func(r *report) { r.BaselineMatrix[2].Repeats[0].LatencyMS = 0 }},
		{"baseline-index", func(r *report) { r.BaselineMatrix[3].Repeats[0].Index = 9 }},
		{"longtail-count", func(r *report) { r.LongtailCalls = r.LongtailCalls[:9] }},
		{"longtail-token-sha", func(r *report) { r.LongtailCalls[0].TokenIDsSHA256 = "bad" }},
		{"longtail-latency-aggregate", func(r *report) { r.LongtailLatency.MeanMS += 1 }},
		{"longtail-p95-band", func(r *report) {
			r.LongtailLatency.P95OverP50 = latencyP95P50Max + 1
			r.LongtailLatency.P95MS = r.LongtailLatency.P50MS * r.LongtailLatency.P95OverP50
		}},
		{"same-concurrency-band", func(r *report) { r.SameFixtureConcurrency.WallOverSerial = serialMinRatio - 0.1 }},
		{"same-concurrency-token", func(r *report) { r.SameFixtureConcurrency.Calls[0].TokenIDs[2]++ }},
		{"same-concurrency-reference", func(r *report) { r.SameFixtureConcurrency.SerialReferenceMS += 1 }},
		{"mixed-concurrency-token", func(r *report) { r.MixedFixtureConcurrency.Calls[3].TokenIDs[0]++ }},
		{"mixed-concurrency-exact", func(r *report) { r.MixedFixtureConcurrency.AllExact = false }},
		{"pre-cancel-finish", func(r *report) { r.Cancellation.PreCancel.FinishReason = "max_new_tokens" }},
		{"pre-cancel-tokens", func(r *report) { r.Cancellation.PreCancel.TokenIDs = []int{1} }},
		{"mid-cancel-max", func(r *report) { r.Cancellation.MidDecode.GeneratedTokens = midCancelMaxNew }},
		{"mid-cancel-prefix", func(r *report) { r.Cancellation.MidDecode.TokenIDs[0]++ }},
		{"mid-cancel-latency", func(r *report) { r.Cancellation.MidDecode.LatencyMS = midCancelMaxMS + 1 }},
		{"queued-active-zero", func(r *report) { r.Cancellation.QueuedActive.GeneratedTokens = 0 }},
		{"queued-cancel-latency", func(r *report) { r.Cancellation.QueuedCancel.LatencyMS = 10 }},
		{"queued-ordering", func(r *report) {
			r.Cancellation.QueuedCancelDoneAtMS = r.Cancellation.QueuedActiveDoneAtMS + queuedPromiseMS + 100
		}},
		{"queued-token-count", func(r *report) { r.Cancellation.QueuedCancel.TokenCount = 1 }},
		{"recovery-token", func(r *report) { r.Cancellation.Recovery.TextSHA256 = "bad" }},
		{"gpu-peak", func(r *report) { r.GPU.PeakMiB = gpuTotalMiBExpect + 1 }},
		{"gpu-peak-inconsistent", func(r *report) { r.GPU.PeakMiB = 1 }},
		{"gpu-samples-zero", func(r *report) { r.GPU.Samples = 0 }},
		{"gpu-sampler-error", func(r *report) { r.GPU.SamplerError = "x" }},
		{"gpu-interval", func(r *report) { r.GPU.IntervalMS = 0 }},
		{"gpu-post-destroy", func(r *report) { r.GPU.PostDestroyMiB = r.GPU.IdleBeforeMiB + gpuDestroyMaxMiB + 1 }},
		{"gpu-destroy-negative", func(r *report) { r.GPU.DestroyMS = -1 }},
		{"gpu-after-load-low", func(r *report) { r.GPU.AfterLoadMiB = r.GPU.IdleBeforeMiB }},
		{"decision-recommended", func(r *report) { r.Decision.Recommended = true }},
		{"decision-adopted", func(r *report) { r.Decision.Adopted = true }},
		{"decision-published", func(r *report) { r.Decision.PublishedArtifactModified = true }},
		{"decision-conclusion", func(r *report) { r.Decision.Conclusion += "x" }},
		{"decision-limitations-count", func(r *report) { r.Decision.Limitations = r.Decision.Limitations[:9] }},
		{"decision-limitations-text", func(r *report) { r.Decision.Limitations[0] = "mutated" }},
		{"gates-detail", func(r *report) { r.GateChecks[0].Detail += "x" }},
		{"gates-passed", func(r *report) {
			r.GateChecks[0].Passed = false
			r.GatePassed--
			r.GateFailed++
			r.GateAllPassed = false
		}},
		{"gates-total", func(r *report) { r.GateTotal++ }},
		{"gates-inconsistent-all", func(r *report) { r.GateFailed = 1 }},
		{"gates-order", func(r *report) { r.GateChecks[0], r.GateChecks[1] = r.GateChecks[1], r.GateChecks[0] }},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			r, _ := freshReport(t)
			if err := validateReportFields(r); err != nil {
				t.Fatalf("baseline validateReportFields failed: %v", err)
			}
			tc.mutate(r)
			if err := validateReportFields(r); err == nil {
				t.Fatalf("validateReportFields accepted mutation %s", tc.name)
			}
		})
	}
}

func TestSourceManifestByteMutations(t *testing.T) {
	raw := loadManifestRaw(t)
	repoRoot := filepath.Join("..", "..", "..")
	if err := validateSourceManifest(raw, repoRoot); err != nil {
		t.Fatalf("baseline validateSourceManifest failed: %v", err)
	}
	muts := []struct {
		name string
		raw  []byte
	}{
		{"flip-byte", bytes.Replace(raw, []byte("phase59-"), []byte("phase59_"), 1)},
		{"truncate", raw[:len(raw)-1]},
		{"append", append(append([]byte(nil), raw...), '\n')},
	}
	for _, tc := range muts {
		t.Run(tc.name, func(t *testing.T) {
			if err := validateSourceManifest(tc.raw, repoRoot); err == nil {
				t.Fatalf("validateSourceManifest accepted %s", tc.name)
			}
		})
	}
}

func TestSourceManifestSemanticMutations(t *testing.T) {
	raw := loadManifestRaw(t)
	repoRoot := filepath.Join("..", "..", "..")
	text := string(raw)
	if err := validateSourceManifestText(text, repoRoot); err != nil {
		t.Fatalf("baseline validateSourceManifestText failed: %v", err)
	}
	replaceFirst := func(s, old, new string) string {
		if !strings.Contains(s, old) {
			t.Fatalf("fixture does not contain %q", old)
		}
		return strings.Replace(s, old, new, 1)
	}
	lines := strings.Split(strings.TrimSuffix(text, "\n"), "\n")
	firstEntry := lines[5]
	parts := strings.SplitN(firstEntry, "  ", 2)
	firstDigest, firstPath := parts[0], parts[1]
	secondPath := strings.SplitN(lines[6], "  ", 2)[1]
	flippedDigest := "0" + firstDigest[1:]
	if firstDigest[0] == '0' {
		flippedDigest = "1" + firstDigest[1:]
	}
	muts := []struct {
		name string
		text string
	}{
		{"header-schema", replaceFirst(text, "# schema "+sourceManifestSchema, "# schema wrong")},
		{"header-roots", replaceFirst(text, "# roots "+sourceManifestRoots, "# roots vision/vlm")},
		{"header-suffixes", replaceFirst(text, "# suffixes "+sourceManifestSuffixes, "# suffixes .go")},
		{"header-aggregate", replaceFirst(text, sourceManifestAgg, strings.Repeat("0", 64))},
		{"header-counts", replaceFirst(text, "# files 79 lines 25659", "# files 80 lines 25659")},
		{"entry-digest", replaceFirst(text, firstDigest+"  "+firstPath, flippedDigest+"  "+firstPath)},
		{"entry-outside-root", replaceFirst(text, firstDigest+"  "+firstPath, firstDigest+"  tools/vlm_m58/longrun/main.go")},
		{"entry-checker-self", replaceFirst(text, firstDigest+"  "+firstPath, firstDigest+"  tools/vlm_m59/concurrentcheck/main.go")},
		{"entry-suffix", replaceFirst(text, firstDigest+"  "+firstPath, firstDigest+"  tools/vlm_m59/out/phase59_source_manifest.txt")},
		{"entry-duplicate", replaceFirst(text, firstEntry, secondPath)},
		{"entry-missing-file", replaceFirst(text, firstDigest+"  "+firstPath, firstDigest+"  vision/vlm/not_a_real_file.go")},
		{"entry-unsorted", strings.Replace(text, firstEntry+"\n"+lines[6], lines[6]+"\n"+firstEntry, 1)},
	}
	for _, tc := range muts {
		t.Run(tc.name, func(t *testing.T) {
			if err := validateSourceManifestText(tc.text, repoRoot); err == nil {
				t.Fatalf("validateSourceManifestText accepted %s", tc.name)
			}
		})
	}
}

func TestModelManifestMutations(t *testing.T) {
	raw := loadReportRaw(t)
	r, err := validateReport(raw, reportSHA256)
	if err != nil {
		t.Fatalf("validateReport: %v", err)
	}
	repoRoot := filepath.Join("..", "..", "..")
	manifestPath := filepath.Join(repoRoot, "models", "vlm", "qwen3-vl-4b-onnx", "manifest.json")
	modelRaw, err := os.ReadFile(manifestPath)
	if err != nil {
		t.Skipf("published 4B manifest missing at %s: %v", manifestPath, err)
	}
	if err := validateModelManifest(modelRaw, r); err != nil {
		t.Fatalf("baseline validateModelManifest failed: %v", err)
	}
	if err := validateModelManifest(bytes.Replace(modelRaw, []byte(model4BFamily), []byte("qwen3-vl-x"), 1), r); err == nil {
		t.Fatalf("validateModelManifest accepted byte mutation")
	}
	if err := validateModelManifest(modelRaw, rWithoutArtifactBinding(r)); err == nil {
		t.Fatalf("validateModelManifest accepted report with mutated artifact")
	}
}

func TestModelManifest2BMutations(t *testing.T) {
	repoRoot := filepath.Join("..", "..", "..")
	manifestPath := filepath.Join(repoRoot, "models", "vlm", "wevisone-vl-2b-onnx", "manifest.json")
	modelRaw, err := os.ReadFile(manifestPath)
	if err != nil {
		t.Skipf("published 2B manifest missing at %s: %v", manifestPath, err)
	}
	if err := validateModelManifest2B(modelRaw); err != nil {
		t.Fatalf("baseline validateModelManifest2B failed: %v", err)
	}
	if err := validateModelManifest2B(bytes.Replace(modelRaw, []byte(model2BFamily), []byte("wevisone-vl-x"), 1)); err == nil {
		t.Fatalf("validateModelManifest2B accepted byte mutation")
	}
}

func rWithoutArtifactBinding(src *report) *report {
	cp := *src
	cp.Artifact = src.Artifact
	cp.Artifact.ManifestSHA256 = strings.Repeat("0", 64)
	return &cp
}
