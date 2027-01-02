package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/DavidSche/raven-onnxruntime/tools/vlm_m65/internal/gate"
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
	rels := []string{reportRelPath, manifestFixtureRel, m5MatrixRel, m31ProfileRel, m35L5ReportRel, m37BenchmarkRel}
	for _, rel := range rels {
		copyFile(t, filepath.Join(root, filepath.FromSlash(rel)), filepath.Join(tmp, filepath.FromSlash(rel)))
	}
	return tmp
}

func TestValidateFrozenRuntimeContractEvidence(t *testing.T) {
	root := repoRoot(t)
	stats, err := validateRepo(root)
	if err != nil {
		t.Fatal(err)
	}
	if stats.Sections != expectedSections || stats.TotalChecks != expectedTotalChecks || stats.PassedChecks != expectedTotalChecks {
		t.Fatalf("unexpected stats: %+v", stats)
	}
	if stats.ConfigCases != expectedConfigCases || stats.ManifestCases != expectedManifestCases ||
		stats.MatrixEntries != expectedMatrixEntries || stats.CompatCases != expectedCompatCases ||
		stats.ExecutionCases != expectedExecutionCases || stats.EPSessions != expectedEPSessions ||
		stats.EPCases != expectedEPCases || stats.GraphCases != expectedGraphCases ||
		stats.LifecycleCases != expectedLifecycleCases || stats.ReportSHA256 != frozenReportSHA256 {
		t.Fatalf("unexpected stats: %+v", stats)
	}
}

func TestValidateRepoRejectsMutatedFrozenFiles(t *testing.T) {
	root := repoRoot(t)
	tmp := copyEvidenceRepo(t, root)
	if _, err := validateRepo(tmp); err != nil {
		t.Fatalf("copied evidence repo should validate: %v", err)
	}
	m5Path := filepath.Join(tmp, filepath.FromSlash(m5MatrixRel))
	raw, err := os.ReadFile(m5Path)
	if err != nil {
		t.Fatal(err)
	}
	mutated := bytes.Replace(raw, []byte("1.28.0"), []byte("1.28.1"), 1)
	if bytes.Equal(raw, mutated) {
		t.Fatal("m5 matrix mutation did not match")
	}
	if err := os.WriteFile(m5Path, mutated, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := validateRepo(tmp); err == nil || !strings.Contains(err.Error(), "sha256") {
		t.Fatalf("expected frozen m5 matrix sha rejection, got %v", err)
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
		mut  func(*gate.Report)
	}{
		{name: "schema", mut: func(r *gate.Report) { r.SchemaVersion = "other" }},
		{name: "tool", mut: func(r *gate.Report) { r.Tool = "tools/other" }},
		{name: "generated_at", mut: func(r *gate.Report) { r.GeneratedAt = "not-rfc3339" }},
		{name: "source_sha", mut: func(r *gate.Report) { r.Sources[0].SHA256 = strings.Repeat("0", 64) }},
		{name: "config_case", mut: func(r *gate.Report) { r.ConfigValidation.Cases[0].Passed = false }},
		{name: "manifest_outcome", mut: func(r *gate.Report) { r.ManifestChecks.Baseline.GotOutcome = "other" }},
		{name: "matrix_outcome", mut: func(r *gate.Report) { r.ORTCompatMatrix.Entries[0].EvaluatedOutcome = "allow" }},
		{name: "compat_case", mut: func(r *gate.Report) { r.RuntimeCompat.Cases[0].GotValid = false }},
		{name: "execution_case", mut: func(r *gate.Report) { r.ExecutionPolicy.Cases[0].Passed = false }},
		{name: "ep_session", mut: func(r *gate.Report) { r.EPAssignment.Sessions[0].TotalNodes++ }},
		{name: "graph_case", mut: func(r *gate.Report) { r.GraphContract.Cases[0].Got = true }},
		{name: "api_lifecycle", mut: func(r *gate.Report) { r.APIContract.Lifecycle[0].Passed = false }},
		{name: "summary", mut: func(r *gate.Report) { r.Summary.AllPassed = false }},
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
	if !strings.Contains(stdout.String(), "vlm65runtimecontractcheck: OK") ||
		!strings.Contains(stdout.String(), "report_sha256="+frozenReportSHA256) {
		t.Fatalf("unexpected stdout: %s", stdout.String())
	}
	stdout.Reset()
	stderr.Reset()
	if code := run([]string{"-repo-root", t.TempDir()}, &stdout, &stderr); code != 1 ||
		!strings.HasPrefix(stderr.String(), "vlm65runtimecontractcheck: ") {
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
