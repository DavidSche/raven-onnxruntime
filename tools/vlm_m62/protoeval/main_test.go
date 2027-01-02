package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func repoRoot(t *testing.T) string {
	t.Helper()
	root, err := filepath.Abs(filepath.Join("..", "..", ".."))
	if err != nil {
		t.Fatalf("abs repo root: %v", err)
	}
	if _, err := os.Stat(filepath.Join(root, filepath.FromSlash("tools/vlm_m62/fixtures/protocol_cases.json"))); err != nil {
		t.Skipf("phase62 fixture not present: %v", err)
	}
	return root
}

func TestRunWritesFrozenReportShape(t *testing.T) {
	root := repoRoot(t)
	fixturePath := filepath.Join(root, filepath.FromSlash("tools/vlm_m62/fixtures/protocol_cases.json"))
	rawFixture, err := os.ReadFile(fixturePath)
	if err != nil {
		t.Fatalf("read fixture: %v", err)
	}
	sum := sha256.Sum256(rawFixture)
	wantSHA := hex.EncodeToString(sum[:])

	outPath := filepath.Join(t.TempDir(), "protocol_metrics.json")
	var stdout, stderr bytes.Buffer
	if code := run([]string{"-fixture", fixturePath, "-out", outPath}, &stdout, &stderr); code != 0 {
		t.Fatalf("run code=%d stderr=%q", code, stderr.String())
	}
	if !strings.Contains(stdout.String(), "cases=11 fixture_sha256="+wantSHA) {
		t.Fatalf("stdout=%q", stdout.String())
	}
	rawReport, err := os.ReadFile(outPath)
	if err != nil {
		t.Fatalf("read report: %v", err)
	}
	var rep reportFile
	if err := json.Unmarshal(rawReport, &rep); err != nil {
		t.Fatalf("decode report: %v", err)
	}
	if rep.SchemaVersion != "m62-vlm-protocol-metrics-v1" || rep.Tool != reportTool {
		t.Fatalf("schema=%q tool=%q", rep.SchemaVersion, rep.Tool)
	}
	if rep.FixtureSHA256 != wantSHA || rep.GeneratedAt == "" {
		t.Fatalf("fixture_sha=%q generated_at=%q", rep.FixtureSHA256, rep.GeneratedAt)
	}
	if len(rep.Cases) != 11 || rep.Summary.Cases != 11 || rep.Summary.CoordinateTokenTotal != 64 {
		t.Fatalf("cases=%d summary=%+v", len(rep.Cases), rep.Summary)
	}
	if len(rep.Summary.BoxMetrics) != 2 || rep.Summary.BoxMetrics[0].TP != 14 || rep.Summary.BoxMetrics[1].Threshold != 0.75 {
		t.Fatalf("box metrics=%+v", rep.Summary.BoxMetrics)
	}
	if rep.Summary.OCRCases != 3 || rep.Summary.SmallObjectRecall[0].GT != 2 || rep.Summary.DenseRecall[0].GT != 6 {
		t.Fatalf("ocr/small/dense summary=%+v", rep.Summary)
	}
}

func TestRunRejectsBadInput(t *testing.T) {
	var stdout, stderr bytes.Buffer
	if code := run(nil, &stdout, &stderr); code != 2 {
		t.Fatalf("no args code=%d want 2", code)
	}
	tmp := t.TempDir()
	bad := filepath.Join(tmp, "bad.json")
	if err := os.WriteFile(bad, []byte(`{"schema_version":"bad","cases":[]}`), 0o644); err != nil {
		t.Fatal(err)
	}
	out := filepath.Join(tmp, "out.json")
	stdout.Reset()
	stderr.Reset()
	if code := run([]string{"-fixture", bad, "-out", out}, &stdout, &stderr); code != 1 {
		t.Fatalf("bad schema code=%d want 1", code)
	}
	unknown := filepath.Join(tmp, "unknown.json")
	if err := os.WriteFile(unknown, []byte(`{"schema_version":"m62-vlm-protocol-cases-v1","cases":[],"extra":1}`), 0o644); err != nil {
		t.Fatal(err)
	}
	stdout.Reset()
	stderr.Reset()
	if code := run([]string{"-fixture", unknown, "-out", out}, &stdout, &stderr); code != 1 {
		t.Fatalf("unknown field code=%d want 1", code)
	}
}
