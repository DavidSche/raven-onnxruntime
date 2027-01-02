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

func repoRootForTest(t *testing.T) string {
	t.Helper()
	root, err := filepath.Abs(filepath.Join("..", "..", ".."))
	if err != nil {
		t.Fatalf("resolve repo root: %v", err)
	}
	return root
}

func TestRunWritesFrozenReportShape(t *testing.T) {
	out := filepath.Join(t.TempDir(), "runtime_contract.json")
	var stdout, stderr bytes.Buffer
	code := run([]string{"-repo-root", repoRootForTest(t), "-out", out}, &stdout, &stderr)
	if code != 0 {
		t.Fatalf("exit=%d stderr=%s", code, stderr.String())
	}
	raw, err := os.ReadFile(out)
	if err != nil {
		t.Fatalf("read report: %v", err)
	}
	var rep gate.Report
	if err := json.Unmarshal(raw, &rep); err != nil {
		t.Fatalf("decode report: %v", err)
	}
	if rep.SchemaVersion != gate.ReportSchema || rep.Tool != gate.ReportTool || !rep.Summary.AllPassed {
		t.Fatalf("report identity/summary = %q/%q/%+v", rep.SchemaVersion, rep.Tool, rep.Summary)
	}
	if got := sha256Hex(raw); !strings.Contains(stdout.String(), "report_sha256="+got) {
		t.Fatalf("stdout missing report hash: %s", stdout.String())
	}
	if !strings.Contains(stdout.String(), "checks=108/108") {
		t.Fatalf("stdout missing check summary: %s", stdout.String())
	}
}

func TestRunUsageAndFailureCodes(t *testing.T) {
	var stdout, stderr bytes.Buffer
	if code := run(nil, &stdout, &stderr); code != 2 {
		t.Fatalf("missing args exit=%d want 2", code)
	}
	if code := run([]string{"-repo-root", ".", "-out", filepath.Join(t.TempDir(), "r.json"), "extra"}, &stdout, &stderr); code != 2 {
		t.Fatalf("extra args exit=%d want 2", code)
	}
	out := filepath.Join(t.TempDir(), "r.json")
	if code := run([]string{"-repo-root", t.TempDir(), "-out", out}, &stdout, &stderr); code != 1 {
		t.Fatalf("missing source exit=%d want 1 stderr=%s", code, stderr.String())
	}
	if _, err := os.Stat(out); !os.IsNotExist(err) {
		t.Fatalf("report must not be written on failure: %v", err)
	}
}
