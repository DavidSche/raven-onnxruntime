package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func floatPtr(v float64) *float64 { return &v }

func validMetric(maxAbs, meanAbs, rmse, cosine, p95, exact float64) map[string]any {
	return map[string]any{
		"max_abs":          maxAbs,
		"mean_abs":         meanAbs,
		"rmse":             rmse,
		"cosine":           cosine,
		"p95_abs":          p95,
		"exact_match_rate": exact,
	}
}

func validCase(label, sha string, inW, inH, outW, outH int, resized bool, full map[string]any) map[string]any {
	return map[string]any{
		"label":             label,
		"input_sha256":      sha,
		"input_width":       inW,
		"input_height":      inH,
		"output_width":      outW,
		"output_height":     outH,
		"resized":           resized,
		"decode":            validMetric(10, 0.2, 0.5, 0.9999, 1, 0.9),
		"resize_isolated":   validMetric(1, 0.0002, 0.01, 0.99999, 0, 0.999),
		"resize_full_input": validMetric(12, 0.3, 0.7, 0.9998, 2, 0.8),
		"jpeg_isolated":     validMetric(30, 0.8, 1.5, 0.999, 3, 0.5),
		"full_pipeline":     full,
	}
}

func validParityReport() map[string]any {
	full1 := validMetric(44, 1.4, 2.4, 0.9998, 5, 0.36)
	full2 := validMetric(53, 1.2, 2.1, 0.9999, 4, 0.4)
	report := map[string]any{
		"schema_version": expectedSchema,
		"tool":           expectedTool,
		"go_helper":      expectedGoHelper,
		"reference": map[string]any{
			"python":   "3.10.11",
			"cv2":      "5.0.0",
			"pipeline": "cv2.imdecode -> cv2.resize(INTER_AREA) -> cv2.imencode(Q85) -> cv2.imdecode",
		},
		"max_width":    1280,
		"jpeg_quality": 85,
		"units":        "8-bit RGB 0..255",
		"decision": map[string]any{
			"go_pipeline_changed": false,
			"tolerance_declared":  true,
			"rationale":           "Go stdlib JPEG and resize differ from OpenCV; tolerance declared",
			"suggested_tolerance": "full_pipeline mean_abs <= 4.0 and cosine >= 0.995",
		},
		"cases": []any{
			validCase("bench/sample_1920x1088.jpg", strings.Repeat("a", 64), 1920, 1088, 1280, 725, true, full1),
			validCase("m1/wide_640x320.png", strings.Repeat("b", 64), 640, 320, 640, 320, false, full2),
		},
	}
	recomputeSummaryMap(report)
	return report
}

func recomputeSummaryMap(report map[string]any) {
	summary := map[string]any{}
	for _, key := range summaryKeys {
		maxAbs, meanAbs, rmse, minCos := 0.0, 0.0, 0.0, 1.0
		cases := report["cases"].([]any)
		for i, raw := range cases {
			c := raw.(map[string]any)
			m := c[key].(map[string]any)
			ma := m["max_abs"].(float64)
			me := m["mean_abs"].(float64)
			rm := m["rmse"].(float64)
			co := m["cosine"].(float64)
			if ma > maxAbs {
				maxAbs = ma
			}
			if me > meanAbs {
				meanAbs = me
			}
			if rm > rmse {
				rmse = rm
			}
			if i == 0 || co < minCos {
				minCos = co
			}
		}
		summary[key] = map[string]any{
			"max_abs":    maxAbs,
			"mean_abs":   meanAbs,
			"rmse":       rmse,
			"min_cosine": minCos,
		}
	}
	report["summary"] = summary
}

func writeJSONReport(t *testing.T, report map[string]any) string {
	t.Helper()
	data, err := json.Marshal(report)
	if err != nil {
		t.Fatalf("marshal report: %v", err)
	}
	path := filepath.Join(t.TempDir(), "parity.json")
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatalf("write report: %v", err)
	}
	return path
}

func runCLI(args ...string) (int, string, string) {
	var stdout, stderr bytes.Buffer
	code := run(args, &stdout, &stderr)
	return code, stdout.String(), stderr.String()
}

func TestRunAcceptsValidParityReport(t *testing.T) {
	path := writeJSONReport(t, validParityReport())
	code, stdout, stderr := runCLI(path)
	if code != 0 {
		t.Fatalf("exit=%d stdout=%q stderr=%q", code, stdout, stderr)
	}
	if !strings.Contains(stdout, "OK   ") || !strings.Contains(stdout, "full_mean_abs=1.400000") {
		t.Fatalf("unexpected stdout: %q", stdout)
	}
	if !strings.Contains(stdout, "passed=1 failed=0") {
		t.Fatalf("missing summary: %q", stdout)
	}
	if stderr != "" {
		t.Fatalf("unexpected stderr: %q", stderr)
	}
}

func TestRunRejectsInvalidReports(t *testing.T) {
	tests := []struct {
		name    string
		mutate  func(map[string]any)
		wantErr string
	}{
		{
			name:    "schema version",
			mutate:  func(r map[string]any) { r["schema_version"] = "m5-preprocess-parity-v2" },
			wantErr: "schema_version",
		},
		{
			name:    "tool path",
			mutate:  func(r map[string]any) { r["tool"] = "tools/other.py" },
			wantErr: "tool=",
		},
		{
			name:    "go helper",
			mutate:  func(r map[string]any) { r["go_helper"] = "tools/other" },
			wantErr: "go_helper=",
		},
		{
			name:    "empty reference pipeline",
			mutate:  func(r map[string]any) { r["reference"].(map[string]any)["pipeline"] = "" },
			wantErr: "reference.python/cv2/pipeline",
		},
		{
			name:    "zero max width",
			mutate:  func(r map[string]any) { r["max_width"] = 0 },
			wantErr: "max_width must be positive",
		},
		{
			name:    "bad jpeg quality",
			mutate:  func(r map[string]any) { r["jpeg_quality"] = 101 },
			wantErr: "jpeg_quality",
		},
		{
			name:    "empty units",
			mutate:  func(r map[string]any) { r["units"] = " " },
			wantErr: "units must be non-empty",
		},
		{
			name:    "pipeline changed",
			mutate:  func(r map[string]any) { r["decision"].(map[string]any)["go_pipeline_changed"] = true },
			wantErr: "go_pipeline_changed is true",
		},
		{
			name:    "tolerance not declared",
			mutate:  func(r map[string]any) { r["decision"].(map[string]any)["tolerance_declared"] = false },
			wantErr: "tolerance_declared must be true",
		},
		{
			name:    "empty rationale",
			mutate:  func(r map[string]any) { r["decision"].(map[string]any)["rationale"] = "" },
			wantErr: "decision.rationale",
		},
		{
			name: "missing summary stage",
			mutate: func(r map[string]any) {
				delete(r["summary"].(map[string]any), "decode")
			},
			wantErr: "summary has 4 stages",
		},
		{
			name: "unexpected summary stage",
			mutate: func(r map[string]any) {
				s := r["summary"].(map[string]any)
				s["extra"] = s["decode"]
			},
			wantErr: "summary has 6 stages",
		},
		{
			name: "missing summary field",
			mutate: func(r map[string]any) {
				delete(r["summary"].(map[string]any)["full_pipeline"].(map[string]any), "mean_abs")
			},
			wantErr: "summary.full_pipeline.mean_abs is missing",
		},
		{
			name: "summary mismatches cases",
			mutate: func(r map[string]any) {
				r["summary"].(map[string]any)["full_pipeline"].(map[string]any)["mean_abs"] = 0.5
			},
			wantErr: "does not match cases-derived",
		},
		{
			name: "mean_abs exceeds tolerance",
			mutate: func(r map[string]any) {
				cases := r["cases"].([]any)
				cases[0].(map[string]any)["full_pipeline"].(map[string]any)["mean_abs"] = 4.5
				recomputeSummaryMap(r)
			},
			wantErr: "exceeds tolerance 4",
		},
		{
			name: "cosine below tolerance",
			mutate: func(r map[string]any) {
				for _, raw := range r["cases"].([]any) {
					raw.(map[string]any)["full_pipeline"].(map[string]any)["cosine"] = 0.99
				}
				recomputeSummaryMap(r)
			},
			wantErr: "below tolerance 0.995",
		},
		{
			name:    "empty cases",
			mutate:  func(r map[string]any) { r["cases"] = []any{} },
			wantErr: "cases is empty",
		},
		{
			name: "duplicate label",
			mutate: func(r map[string]any) {
				cases := r["cases"].([]any)
				cases[1].(map[string]any)["label"] = cases[0].(map[string]any)["label"]
			},
			wantErr: "duplicates",
		},
		{
			name: "uppercase sha",
			mutate: func(r map[string]any) {
				cases := r["cases"].([]any)
				cases[0].(map[string]any)["input_sha256"] = strings.Repeat("A", 64)
			},
			wantErr: "64 lowercase hex",
		},
		{
			name: "short sha",
			mutate: func(r map[string]any) {
				cases := r["cases"].([]any)
				cases[0].(map[string]any)["input_sha256"] = "abc"
			},
			wantErr: "64 lowercase hex",
		},
		{
			name: "resized flag mismatch",
			mutate: func(r map[string]any) {
				cases := r["cases"].([]any)
				cases[0].(map[string]any)["resized"] = false
			},
			wantErr: "resized=false want true",
		},
		{
			name: "resized output width mismatch",
			mutate: func(r map[string]any) {
				cases := r["cases"].([]any)
				cases[0].(map[string]any)["output_width"] = 1279
			},
			wantErr: "output_width=1279 want max_width=1280",
		},
		{
			name: "unresized output dims mismatch",
			mutate: func(r map[string]any) {
				cases := r["cases"].([]any)
				cases[1].(map[string]any)["output_width"] = 641
			},
			wantErr: "un-resized output 641x320",
		},
		{
			name: "missing case metric field",
			mutate: func(r map[string]any) {
				cases := r["cases"].([]any)
				delete(cases[0].(map[string]any)["decode"].(map[string]any), "max_abs")
			},
			wantErr: "cases[0].decode.max_abs is missing",
		},
		{
			name: "negative metric",
			mutate: func(r map[string]any) {
				cases := r["cases"].([]any)
				cases[0].(map[string]any)["full_pipeline"].(map[string]any)["max_abs"] = -1
			},
			wantErr: "outside [0,255]",
		},
		{
			name: "p95 above 8-bit range",
			mutate: func(r map[string]any) {
				cases := r["cases"].([]any)
				cases[0].(map[string]any)["decode"].(map[string]any)["p95_abs"] = 256
			},
			wantErr: "outside [0,255]",
		},
		{
			name: "exact match above one",
			mutate: func(r map[string]any) {
				cases := r["cases"].([]any)
				cases[0].(map[string]any)["decode"].(map[string]any)["exact_match_rate"] = 1.1
			},
			wantErr: "outside [0,1]",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			report := validParityReport()
			tc.mutate(report)
			path := writeJSONReport(t, report)
			code, stdout, stderr := runCLI(path)
			if code != 1 {
				t.Fatalf("exit=%d want 1 stdout=%q stderr=%q", code, stdout, stderr)
			}
			if !strings.Contains(stderr, "FAIL "+path+":") || !strings.Contains(stderr, tc.wantErr) {
				t.Fatalf("stderr=%q want substring %q", stderr, tc.wantErr)
			}
			if !strings.Contains(stdout, "passed=0 failed=1") {
				t.Fatalf("unexpected stdout: %q", stdout)
			}
		})
	}
}

func TestRunRejectsMalformedJSONAndMissingFile(t *testing.T) {
	dir := t.TempDir()
	bad := filepath.Join(dir, "bad.json")
	if err := os.WriteFile(bad, []byte(`{"schema_version":`), 0o644); err != nil {
		t.Fatalf("write bad json: %v", err)
	}
	code, stdout, stderr := runCLI(bad, filepath.Join(dir, "missing.json"))
	if code != 1 {
		t.Fatalf("exit=%d want 1", code)
	}
	if !strings.Contains(stderr, "parse JSON") || !strings.Contains(stderr, "read report") {
		t.Fatalf("stderr=%q", stderr)
	}
	if !strings.Contains(stdout, "passed=0 failed=2") {
		t.Fatalf("stdout=%q", stdout)
	}
}

func TestRunUsageAndFlags(t *testing.T) {
	path := writeJSONReport(t, validParityReport())
	cases := [][]string{
		nil,
		{"-unknown"},
		{"-max-mean-abs", "0", path},
		{"-max-mean-abs", "-1", path},
		{"-min-cosine", "0", path},
		{"-min-cosine", "1.5", path},
	}
	for _, args := range cases {
		code, _, _ := runCLI(args...)
		if code != 2 {
			t.Fatalf("args=%v exit=%d want 2", args, code)
		}
	}
}

func TestRunReportsCountsPassedAndFailed(t *testing.T) {
	good := writeJSONReport(t, validParityReport())
	badReport := validParityReport()
	badReport["schema_version"] = "wrong"
	bad := writeJSONReport(t, badReport)
	code, stdout, stderr := runCLI(good, bad)
	if code != 1 {
		t.Fatalf("exit=%d want 1", code)
	}
	if !strings.Contains(stdout, "validated 2 report(s): passed=1 failed=1") {
		t.Fatalf("stdout=%q", stdout)
	}
	if !strings.Contains(stderr, "FAIL "+bad+":") {
		t.Fatalf("stderr=%q", stderr)
	}
}

func TestNarrowToleranceFlagsOverrideDefaults(t *testing.T) {
	report := validParityReport()
	path := writeJSONReport(t, report)
	code, _, stderr := runCLI("-max-mean-abs", "1.0", path)
	if code != 1 || !strings.Contains(stderr, "exceeds tolerance 1") {
		t.Fatalf("code=%d stderr=%q", code, stderr)
	}
	code, _, stderr = runCLI("-min-cosine", "0.99999", path)
	if code != 1 || !strings.Contains(stderr, "below tolerance 0.99999") {
		t.Fatalf("code=%d stderr=%q", code, stderr)
	}
}

func TestFloatRangeHelpers(t *testing.T) {
	if _, err := requireRange("x", floatPtr(255), 0, 255); err != nil {
		t.Fatalf("boundary should pass: %v", err)
	}
	if _, err := requireRange("x", nil, 0, 255); err == nil {
		t.Fatal("nil should fail")
	}
}

func TestCosineFloatOvershootTolerance(t *testing.T) {
	report := validParityReport()
	cases := report["cases"].([]any)
	cases[0].(map[string]any)["decode"].(map[string]any)["cosine"] = 1.0000000000000002
	recomputeSummaryMap(report)
	code, stdout, stderr := runCLI(writeJSONReport(t, report))
	if code != 0 {
		t.Fatalf("small float overshoot should pass: code=%d stdout=%q stderr=%q", code, stdout, stderr)
	}

	report = validParityReport()
	cases = report["cases"].([]any)
	cases[0].(map[string]any)["decode"].(map[string]any)["cosine"] = 1.00000001
	recomputeSummaryMap(report)
	code, _, stderr = runCLI(writeJSONReport(t, report))
	if code != 1 || !strings.Contains(stderr, "outside") {
		t.Fatalf("real cosine overshoot should fail: code=%d stderr=%q", code, stderr)
	}
}
