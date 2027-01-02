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

func TestRunWritesParityReport(t *testing.T) {
	root := repoRoot(t)
	tokPath := filepath.Join(root, "models", "vlm", "wevisone-vl-2b-onnx", "tokenizer.json")
	if _, err := os.Stat(tokPath); err != nil {
		t.Skipf("real tokenizer artifact unavailable: %v", err)
	}
	out := filepath.Join(t.TempDir(), "report.json")
	var stdout, stderr bytes.Buffer
	code := run([]string{"-repo-root", root, "-out", out}, &stdout, &stderr)
	if code != 0 {
		t.Fatalf("exit=%d stderr=%s", code, stderr.String())
	}
	if !strings.Contains(stdout.String(), "tokenizer_added=1036") || !strings.Contains(stdout.String(), "preprocess_cases=64") {
		t.Fatalf("unexpected stdout: %s", stdout.String())
	}
	raw, err := os.ReadFile(out)
	if err != nil {
		t.Fatal(err)
	}
	var rep parity.Report
	if err := json.Unmarshal(raw, &rep); err != nil {
		t.Fatal(err)
	}
	if rep.SchemaVersion != parity.ReportSchema || rep.Tool != parity.ReportTool {
		t.Fatalf("header=%q/%q", rep.SchemaVersion, rep.Tool)
	}
	if rep.Tokenizer.Real.FuzzCases != 1500 || rep.Tokenizer.Synthetic.DecodeCases != 10 {
		t.Fatalf("unexpected tokenizer section: %+v", rep.Tokenizer)
	}
	if rep.Preprocess.SmartResize.Passed != 23 || rep.Preprocess.CNN.Passed != 7 {
		t.Fatalf("unexpected preprocess section: %+v", rep.Preprocess)
	}
}

func TestRunRejectsBadArgumentsAndMissingTokenizer(t *testing.T) {
	root := repoRoot(t)
	var stdout, stderr bytes.Buffer
	if code := run([]string{"-unknown"}, &stdout, &stderr); code != 2 {
		t.Fatalf("unknown flag exit=%d want 2", code)
	}
	if code := run(nil, &stdout, &stderr); code != 2 {
		t.Fatalf("missing out exit=%d want 2", code)
	}
	stdout.Reset()
	stderr.Reset()
	out := filepath.Join(t.TempDir(), "report.json")
	code := run([]string{"-repo-root", root, "-tokenizer", "does/not/exist.json", "-out", out}, &stdout, &stderr)
	if code != 1 || !strings.Contains(stderr.String(), "vlmcontract: real tokenizer:") {
		t.Fatalf("missing tokenizer exit=%d stderr=%s", code, stderr.String())
	}
	if _, err := os.Stat(out); !os.IsNotExist(err) {
		t.Fatalf("report should not be written on failure: %v", err)
	}
}
