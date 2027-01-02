package main

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"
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

func repoFile(t *testing.T, rel string) string {
	t.Helper()
	p := filepath.Join(repoRoot(t), filepath.FromSlash(rel))
	if _, err := os.Stat(p); err != nil {
		t.Skipf("frozen source missing: %v", err)
	}
	return p
}

func TestRunWritesRealCapabilityReportShape(t *testing.T) {
	envelope := repoFile(t, "tools/vlm_m5/out/m7_capability_envelope.json")
	fixtures := repoFile(t, "tools/vlm_m5/capability/fixtures.json")
	gt := repoFile(t, "tools/vlm_m63/fixtures/real_capability_gt.json")
	out := filepath.Join(t.TempDir(), "real_protocol_metrics.json")
	var stdout, stderr bytes.Buffer
	code := run([]string{"-envelope", envelope, "-fixtures", fixtures, "-gt", gt, "-out", out}, &stdout, &stderr)
	if code != 0 {
		t.Fatalf("run exit=%d stderr=%s", code, stderr.String())
	}
	if !strings.Contains(stdout.String(), "cases=17") || !strings.Contains(stdout.String(), "ocr_word_cases=4") {
		t.Fatalf("stdout=%q", stdout.String())
	}
	raw, err := os.ReadFile(out)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Contains(raw, []byte(`"schema_version": "m63-vlm-real-capability-protocol-metrics-v1"`)) {
		t.Fatalf("report missing schema header")
	}
	if !bytes.Contains(raw, []byte(`"tool": "tools/vlm_m63/realproto"`)) {
		t.Fatalf("report missing tool")
	}
	if !bytes.Contains(raw, []byte(`"ocr_word_cases": 4`)) {
		t.Fatalf("report missing word metrics")
	}
}

func TestRunRejectsBadInput(t *testing.T) {
	envelope := repoFile(t, "tools/vlm_m5/out/m7_capability_envelope.json")
	fixtures := repoFile(t, "tools/vlm_m5/capability/fixtures.json")
	gt := repoFile(t, "tools/vlm_m63/fixtures/real_capability_gt.json")
	var stdout, stderr bytes.Buffer
	if code := run(nil, &stdout, &stderr); code != 2 {
		t.Fatalf("no args exit=%d want 2", code)
	}
	badEnvelope := filepath.Join(t.TempDir(), "envelope.json")
	raw, err := os.ReadFile(envelope)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(badEnvelope, append(raw, '\n'), 0o644); err != nil {
		t.Fatal(err)
	}
	out := filepath.Join(t.TempDir(), "out.json")
	if code := run([]string{"-envelope", badEnvelope, "-fixtures", fixtures, "-gt", gt, "-out", out}, &stdout, &stderr); code != 1 {
		t.Fatalf("mutated envelope exit=%d want 1", code)
	}
	badGT := filepath.Join(t.TempDir(), "gt.json")
	gtRaw, err := os.ReadFile(gt)
	if err != nil {
		t.Fatal(err)
	}
	gtRaw = bytes.Replace(gtRaw, []byte(`"schema_version"`), []byte(`"unknown_field": 1, "schema_version"`), 1)
	if err := os.WriteFile(badGT, gtRaw, 0o644); err != nil {
		t.Fatal(err)
	}
	if code := run([]string{"-envelope", envelope, "-fixtures", fixtures, "-gt", badGT, "-out", out}, &stdout, &stderr); code != 1 {
		t.Fatalf("unknown gt field exit=%d want 1", code)
	}
}
