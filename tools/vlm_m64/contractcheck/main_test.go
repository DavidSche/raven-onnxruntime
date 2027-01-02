package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/DavidSche/raven-onnxruntime/tools/vlm_m64/internal/parity"
)

func repoRoot(t *testing.T) string {
	t.Helper()
	dir, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	for {
		if _, err := os.Stat(filepath.Join(dir, "go.mod")); err == nil {
			return dir
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			t.Fatal("go.mod not found")
		}
		dir = parent
	}
}

func copyFile(t *testing.T, src, dst string) {
	t.Helper()
	raw, err := os.ReadFile(src)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(dst, raw, 0o644); err != nil {
		t.Fatal(err)
	}
}

func copyEvidenceRepo(t *testing.T, root string) string {
	t.Helper()
	tmp := t.TempDir()
	rels := []string{
		reportRelPath, tokenizerGoldenRel, tokenizerFuzzRel, imageprocGoldenRel,
		preprocessEdgesRel, m1GoldenRel, m1ManifestPromptRel, synthTokenizerRel, synthGoldenRel,
	}
	for _, rel := range rels {
		copyFile(t, filepath.Join(root, filepath.FromSlash(rel)), filepath.Join(tmp, filepath.FromSlash(rel)))
	}
	images, err := filepath.Glob(filepath.Join(root, "tools", "vlm_m1", "fixtures", "images", "*.png"))
	if err != nil {
		t.Fatal(err)
	}
	if len(images) == 0 {
		t.Fatal("no m1 fixture images found")
	}
	for _, src := range images {
		rel, err := filepath.Rel(root, src)
		if err != nil {
			t.Fatal(err)
		}
		copyFile(t, src, filepath.Join(tmp, rel))
	}
	return tmp
}

func TestValidateFrozenContractEvidence(t *testing.T) {
	root := repoRoot(t)
	stats, err := validateRepo(root)
	if err != nil {
		t.Fatal(err)
	}
	if stats.TokenizerAddedTokens != 1036 || stats.TokenizerGoldenCases != 69 || stats.TokenizerFuzzCases != 1500 ||
		stats.SyntheticCases != 15 || stats.M1LegacyCases != 10 || stats.M1ManifestCases != 10 ||
		stats.BicubicCases != 14 || stats.SmartGoldenCases != 14 || stats.SmartEdgeCases != 9 ||
		stats.SmartPassed != 23 || stats.CNNCases != 7 {
		t.Fatalf("unexpected stats: %+v", stats)
	}
	_, err = os.Stat(filepath.Join(root, filepath.FromSlash(realTokenizerRel)))
	if err == nil && !stats.RealTokenizerRechecked {
		t.Fatal("expected real tokenizer recheck when artifact is present")
	}
	if os.IsNotExist(err) && stats.RealTokenizerRechecked {
		t.Fatal("unexpected real tokenizer recheck when artifact is absent")
	}
}

func TestValidateRepoRejectsMutatedFrozenFiles(t *testing.T) {
	root := repoRoot(t)
	tmp := copyEvidenceRepo(t, root)
	stats, err := validateRepo(tmp)
	if err != nil {
		t.Fatalf("copied evidence repo should validate: %v", err)
	}
	if stats.RealTokenizerRechecked {
		t.Fatal("copied evidence repo has no real tokenizer")
	}

	edgesPath := filepath.Join(tmp, filepath.FromSlash(preprocessEdgesRel))
	raw, err := os.ReadFile(edgesPath)
	if err != nil {
		t.Fatal(err)
	}
	mutated := bytes.Replace(raw, []byte("aspect_ratio_exact_200"), []byte("aspect_ratio_exact_201"), 1)
	if bytes.Equal(raw, mutated) {
		t.Fatal("edge fixture mutation did not match")
	}
	if err := os.WriteFile(edgesPath, mutated, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := validateRepo(tmp); err == nil || !strings.Contains(err.Error(), "sha256") {
		t.Fatalf("expected frozen edge fixture sha rejection, got %v", err)
	}

	tmpReport := copyEvidenceRepo(t, root)
	reportPath := filepath.Join(tmpReport, filepath.FromSlash(reportRelPath))
	repRaw, err := os.ReadFile(reportPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(reportPath, append(repRaw, '\n'), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := validateRepo(tmpReport); err == nil || !strings.Contains(err.Error(), "size=") {
		t.Fatalf("expected frozen report size rejection, got %v", err)
	}
}

func TestValidateEvidenceRejectsSemanticMutations(t *testing.T) {
	root := repoRoot(t)
	raw, _, err := readFrozenFile(root, reportRelPath, frozenReportBytes, frozenReportSHA256)
	if err != nil {
		t.Fatal(err)
	}
	base, err := decodeReport(raw)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := validateEvidence(root, raw); err != nil {
		t.Fatalf("baseline evidence rejected: %v", err)
	}
	cases := []struct {
		name string
		mut  func(*parity.Report)
	}{
		{name: "schema", mut: func(r *parity.Report) { r.SchemaVersion = "other" }},
		{name: "tool", mut: func(r *parity.Report) { r.Tool = "tools/other" }},
		{name: "generated_at", mut: func(r *parity.Report) { r.GeneratedAt = "not-rfc3339" }},
		{name: "source_sha", mut: func(r *parity.Report) { r.Sources.TokenizerGolden.SHA256 = strings.Repeat("0", 64) }},
		{name: "real_fuzz_cases", mut: func(r *parity.Report) { r.Tokenizer.Real.FuzzCases++ }},
		{name: "synthetic_cases", mut: func(r *parity.Report) { r.Tokenizer.Synthetic.GoldenCases++ }},
		{name: "preprocess_cases", mut: func(r *parity.Report) { r.Preprocess.M1LegacyProcess.Cases++ }},
		{name: "cnn_contract_sha", mut: func(r *parity.Report) { r.Preprocess.CNN.OfficialContractSHA256 = strings.Repeat("0", 64) }},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			mutated := base
			tc.mut(&mutated)
			mutatedRaw, err := json.Marshal(mutated)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := validateEvidence(root, mutatedRaw); err == nil {
				t.Fatal("expected mutated report rejection")
			}
		})
	}
	if _, err := validateEvidence(root, append(append([]byte{}, raw...), []byte("{}")...)); err == nil {
		t.Fatal("expected trailing JSON rejection")
	}
	unknown := bytes.Replace(raw, []byte("{"), []byte(`{"unknown_field": 1,`), 1)
	if _, err := validateEvidence(root, unknown); err == nil {
		t.Fatal("expected unknown field rejection")
	}
}

func TestRunExitCodes(t *testing.T) {
	root := repoRoot(t)
	var stdout, stderr bytes.Buffer
	if code := run([]string{"-repo-root", root}, &stdout, &stderr); code != 0 {
		t.Fatalf("valid root exit=%d stderr=%s", code, stderr.String())
	}
	if !strings.Contains(stdout.String(), "vlm64contractcheck: OK") ||
		!strings.Contains(stdout.String(), "report_sha256="+frozenReportSHA256) {
		t.Fatalf("unexpected stdout: %s", stdout.String())
	}
	stdout.Reset()
	stderr.Reset()
	if code := run([]string{"-repo-root", t.TempDir()}, &stdout, &stderr); code != 1 ||
		!strings.HasPrefix(stderr.String(), "vlm64contractcheck: ") {
		t.Fatalf("empty root exit=%d stderr=%s", code, stderr.String())
	}
	stdout.Reset()
	stderr.Reset()
	if code := run([]string{"-unknown"}, &stdout, &stderr); code != 2 {
		t.Fatalf("unknown flag exit=%d want 2", code)
	}
	if code := run([]string{"extra"}, &stdout, &stderr); code != 2 {
		t.Fatalf("extra arg exit=%d want 2", code)
	}
}
