package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func baseReport() map[string]any {
	return map[string]any{
		"schema":       expectedSchema,
		"tool":         expectedTool,
		"probe":        expectedProbe,
		"generated_at": "2026-12-29T08:50:55Z",
		"go_version":   "go version go1.26.2 windows/amd64",
		"goos":         "windows",
		"goarch":       "amd64",
		"manifest": map[string]any{
			"path":                   "models/vlm/wevisone-vl-2b-onnx/manifest.json",
			"sha256":                 strings.Repeat("a", 64),
			"graph_contract_version": 3,
			"min_ort_version":        "1.32.0",
			"ort_api_version":        32,
		},
		"vlm_variant": "fp16",
		"entries": []any{
			validEntry("onnxruntime-win-x64-gpu_cuda12-1.28.0/lib/onnxruntime.dll", "1.28.0", 28, "reject_below_min", rejectTestName),
			validEntry("onnxruntime-win-x64-gpu_cuda12-1.32.0/lib/onnxruntime.dll", "1.32.0", 32, "allow", allowTestName),
			validEntry("onnxruntime-win-x64-gpu_cuda13-1.32.0/lib/onnxruntime.dll", "1.32.0", 32, "allow", allowTestName),
		},
		"summary": map[string]any{
			"total":            3,
			"passed":           3,
			"allow":            2,
			"reject_below_min": 1,
		},
	}
}

func validEntry(dll, version string, api int, expected, testName string) map[string]any {
	return map[string]any{
		"dll":                  dll,
		"sha256":               strings.Repeat("b", 64),
		"reported_version":     version,
		"reported_api_version": api,
		"ort_tests": map[string]any{
			"package":      "./ort",
			"passed":       true,
			"failed_tests": []any{},
		},
		"vlm_compat": map[string]any{
			"expected": expected,
			"test":     testName,
			"passed":   true,
		},
	}
}

func entryAt(m map[string]any, i int) map[string]any {
	return m["entries"].([]any)[i].(map[string]any)
}

func manifestAt(m map[string]any) map[string]any {
	return m["manifest"].(map[string]any)
}

func summaryAt(m map[string]any) map[string]any {
	return m["summary"].(map[string]any)
}

func writeJSON(t *testing.T, v any) string {
	t.Helper()
	b, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "report.json")
	if err := os.WriteFile(path, append(b, '\n'), 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

func writeManifest(t *testing.T, minVersion string, api, graph int) (string, string) {
	t.Helper()
	obj := map[string]any{
		"vlm": map[string]any{
			"graph_contract_version": graph,
			"runtime_compat": map[string]any{
				"min_ort_version": minVersion,
				"ort_api_version": api,
			},
		},
	}
	b, err := json.Marshal(obj)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "manifest.json")
	if err := os.WriteFile(path, append(b, '\n'), 0o600); err != nil {
		t.Fatal(err)
	}
	return path, sha256Bytes(append(b, '\n'))
}

func runCheck(t *testing.T, args ...string) (int, string, string) {
	t.Helper()
	var stdout, stderr bytes.Buffer
	code := run(args, &stdout, &stderr)
	return code, stdout.String(), stderr.String()
}

func TestValidReportPasses(t *testing.T) {
	path := writeJSON(t, baseReport())
	code, stdout, stderr := runCheck(t, path)
	if code != 0 {
		t.Fatalf("exit=%d stdout=%q stderr=%q", code, stdout, stderr)
	}
	if !strings.Contains(stdout, "passed=1 failed=0") || !strings.Contains(stdout, "entries=3 allow=2 reject_below_min=1") {
		t.Fatalf("stdout=%q", stdout)
	}

	// Multiple reports are all validated and counted.
	code, stdout, _ = runCheck(t, path, path)
	if code != 0 || !strings.Contains(stdout, "validated 2 report(s): passed=2 failed=0") {
		t.Fatalf("multi exit=%d stdout=%q", code, stdout)
	}
}

func TestManifestBinding(t *testing.T) {
	manifestPath, sha := writeManifest(t, "1.32.0", 32, 3)
	rep := baseReport()
	manifestAt(rep)["sha256"] = sha
	path := writeJSON(t, rep)

	code, stdout, stderr := runCheck(t, "-manifest", manifestPath, path)
	if code != 0 {
		t.Fatalf("exit=%d stdout=%q stderr=%q", code, stdout, stderr)
	}
	if !strings.Contains(stdout, "passed=1 failed=0") {
		t.Fatalf("stdout=%q", stdout)
	}

	cases := []struct {
		name   string
		mutate func(map[string]any)
		want   string
	}{
		{"sha_mismatch", func(m map[string]any) { manifestAt(m)["sha256"] = strings.Repeat("c", 64) }, "does not match manifest file sha256"},
		{"min_version_mismatch", func(m map[string]any) { manifestAt(m)["min_ort_version"] = "1.32.1" }, "does not match manifest file"},
		{"api_mismatch", func(m map[string]any) { manifestAt(m)["ort_api_version"] = 31 }, "does not match manifest file"},
		{"graph_contract_mismatch", func(m map[string]any) { manifestAt(m)["graph_contract_version"] = 2 }, "does not match manifest file"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			m := baseReport()
			manifestAt(m)["sha256"] = sha
			tc.mutate(m)
			p := writeJSON(t, m)
			code, _, stderr := runCheck(t, "-manifest", manifestPath, p)
			if code != 1 || !strings.Contains(stderr, tc.want) {
				t.Fatalf("exit=%d stderr=%q want substring %q", code, stderr, tc.want)
			}
		})
	}
}

func TestRejectInvalidReports(t *testing.T) {
	mutations := []struct {
		name   string
		mutate func(map[string]any)
		want   string
	}{
		{"schema", func(m map[string]any) { m["schema"] = "wrong" }, "schema="},
		{"tool", func(m map[string]any) { m["tool"] = "wrong" }, "tool="},
		{"probe", func(m map[string]any) { m["probe"] = "wrong" }, "probe="},
		{"generated_at_empty", func(m map[string]any) { m["generated_at"] = "" }, "generated_at is empty"},
		{"generated_at_format", func(m map[string]any) { m["generated_at"] = "yesterday" }, "not RFC3339"},
		{"go_version", func(m map[string]any) { m["go_version"] = "go1.26" }, "go_version"},
		{"goos_empty", func(m map[string]any) { m["goos"] = "" }, "goos is empty"},
		{"goarch_empty", func(m map[string]any) { m["goarch"] = "" }, "goarch is empty"},
		{"variant", func(m map[string]any) { m["vlm_variant"] = "fp16/x" }, "vlm_variant"},
		{"manifest_path_empty", func(m map[string]any) { manifestAt(m)["path"] = "" }, "path is empty"},
		{"manifest_path_abs", func(m map[string]any) { manifestAt(m)["path"] = "/tmp/manifest.json" }, "relative POSIX path"},
		{"manifest_path_backslash", func(m map[string]any) { manifestAt(m)["path"] = `models\manifest.json` }, "relative POSIX path"},
		{"manifest_path_traversal", func(m map[string]any) { manifestAt(m)["path"] = "../manifest.json" }, "invalid segment"},
		{"manifest_path_suffix", func(m map[string]any) { manifestAt(m)["path"] = "models/manifest.txt" }, "manifest path"},
		{"manifest_sha_short", func(m map[string]any) { manifestAt(m)["sha256"] = "abc" }, "64 lowercase hex"},
		{"manifest_sha_upper", func(m map[string]any) { manifestAt(m)["sha256"] = strings.Repeat("A", 64) }, "64 lowercase hex"},
		{"manifest_min_invalid", func(m map[string]any) { manifestAt(m)["min_ort_version"] = "1.32" }, "invalid semantic version"},
		{"manifest_min_leading_zero", func(m map[string]any) { manifestAt(m)["min_ort_version"] = "01.32.0" }, "invalid semantic version"},
		{"manifest_api_zero", func(m map[string]any) { manifestAt(m)["ort_api_version"] = 0 }, "ort_api_version"},
		{"manifest_api_high", func(m map[string]any) { manifestAt(m)["ort_api_version"] = 33 }, "ort_api_version"},
		{"manifest_api_missing", func(m map[string]any) { delete(manifestAt(m), "ort_api_version") }, "ort_api_version"},
		{"manifest_graph_zero", func(m map[string]any) { manifestAt(m)["graph_contract_version"] = 0 }, "graph_contract_version"},
		{"manifest_graph_missing", func(m map[string]any) { delete(manifestAt(m), "graph_contract_version") }, "graph_contract_version"},
		{"entries_empty", func(m map[string]any) { m["entries"] = []any{} }, "entries is empty"},
		{"entries_null", func(m map[string]any) { m["entries"] = nil }, "entries is empty"},
		{"dll_abs", func(m map[string]any) { entryAt(m, 0)["dll"] = "/tmp/lib/onnxruntime.dll" }, "relative POSIX path"},
		{"dll_backslash", func(m map[string]any) { entryAt(m, 0)["dll"] = `x\lib\onnxruntime.dll` }, "relative POSIX path"},
		{"dll_traversal", func(m map[string]any) { entryAt(m, 0)["dll"] = "../lib/onnxruntime.dll" }, "invalid segment"},
		{"dll_suffix", func(m map[string]any) { entryAt(m, 0)["dll"] = "x/lib/onnxruntime.so" }, "must end with /lib/onnxruntime.dll"},
		{"dll_no_lib_segment", func(m map[string]any) { entryAt(m, 0)["dll"] = "x/onnxruntime.dll" }, "must end with /lib/onnxruntime.dll"},
		{"dll_duplicate", func(m map[string]any) {
			e := map[string]any{}
			for k, v := range entryAt(m, 0) {
				e[k] = v
			}
			m["entries"] = append(m["entries"].([]any), e)
			summaryAt(m)["total"] = 4
			summaryAt(m)["passed"] = 4
			summaryAt(m)["reject_below_min"] = 2
		}, "duplicated"},
		{"dll_sha_bad", func(m map[string]any) { entryAt(m, 0)["sha256"] = "xyz" }, "64 lowercase hex"},
		{"reported_version_bad", func(m map[string]any) { entryAt(m, 0)["reported_version"] = "v1.28.0" }, "invalid semantic version"},
		{"reported_api_zero", func(m map[string]any) { entryAt(m, 0)["reported_api_version"] = 0 }, "reported_api_version"},
		{"reported_api_high", func(m map[string]any) { entryAt(m, 0)["reported_api_version"] = 33 }, "reported_api_version"},
		{"reported_api_missing", func(m map[string]any) { delete(entryAt(m, 0), "reported_api_version") }, "reported_api_version"},
		{"reported_api_inconsistent", func(m map[string]any) { entryAt(m, 0)["reported_api_version"] = 30 }, "inconsistent with reported_version"},
		{"unsorted_entries", func(m map[string]any) {
			es := m["entries"].([]any)
			m["entries"] = []any{es[1], es[0], es[2]}
		}, "sorted by (reported_version, dll)"},
		{"unsorted_same_version_tie", func(m map[string]any) {
			es := m["entries"].([]any)
			m["entries"] = []any{es[0], es[2], es[1]}
		}, "sorted by (reported_version, dll)"},
		{"ort_package", func(m map[string]any) { entryAt(m, 0)["ort_tests"].(map[string]any)["package"] = "./vision/vlm" }, "ort_tests.package"},
		{"ort_passed_missing", func(m map[string]any) { delete(entryAt(m, 0)["ort_tests"].(map[string]any), "passed") }, "ort_tests.passed must be true"},
		{"ort_passed_false", func(m map[string]any) { entryAt(m, 0)["ort_tests"].(map[string]any)["passed"] = false }, "ort_tests.passed must be true"},
		{"ort_failed_tests", func(m map[string]any) { entryAt(m, 0)["ort_tests"].(map[string]any)["failed_tests"] = []any{"TestFoo"} }, "failed_tests must be empty"},
		{"ort_failed_tests_missing", func(m map[string]any) { delete(entryAt(m, 0)["ort_tests"].(map[string]any), "failed_tests") }, "failed_tests is required"},
		{"ort_error", func(m map[string]any) { entryAt(m, 0)["ort_tests"].(map[string]any)["error"] = "boom" }, "ort_tests.error must be empty"},
		{"old_expected_allow", func(m map[string]any) {
			e := entryAt(m, 0)
			e["vlm_compat"].(map[string]any)["expected"] = "allow"
			e["vlm_compat"].(map[string]any)["test"] = allowTestName
		}, "want \"reject_below_min\""},
		{"old_test_wrong", func(m map[string]any) { entryAt(m, 0)["vlm_compat"].(map[string]any)["test"] = allowTestName }, "vlm_compat.test="},
		{"new_version_wants_reject", func(m map[string]any) {
			e := entryAt(m, 1)
			e["reported_version"] = "1.31.9"
			e["reported_api_version"] = 31
		}, "want \"reject_below_min\""},
		{"always_allow_version_expected_reject", func(m map[string]any) {
			e := entryAt(m, 1)
			e["vlm_compat"].(map[string]any)["expected"] = "reject_below_min"
			e["vlm_compat"].(map[string]any)["test"] = rejectTestName
		}, "want \"allow\""},
		{"new_test_wrong", func(m map[string]any) { entryAt(m, 1)["vlm_compat"].(map[string]any)["test"] = rejectTestName }, "vlm_compat.test="},
		{"vlm_passed_missing", func(m map[string]any) { delete(entryAt(m, 0)["vlm_compat"].(map[string]any), "passed") }, "vlm_compat.passed must be true"},
		{"vlm_passed_false", func(m map[string]any) { entryAt(m, 0)["vlm_compat"].(map[string]any)["passed"] = false }, "vlm_compat.passed must be true"},
		{"vlm_error", func(m map[string]any) { entryAt(m, 0)["vlm_compat"].(map[string]any)["error"] = "boom" }, "vlm_compat.error must be empty"},
		{"allow_api_below_manifest", func(m map[string]any) {
			manifestAt(m)["min_ort_version"] = "1.28.0"
			manifestAt(m)["ort_api_version"] = 31
			e := entryAt(m, 0)
			e["vlm_compat"].(map[string]any)["expected"] = "allow"
			e["vlm_compat"].(map[string]any)["test"] = allowTestName
			summaryAt(m)["allow"] = 3
			summaryAt(m)["reject_below_min"] = 0
		}, "below manifest ort_api_version=31"},
		{"summary_total_mismatch", func(m map[string]any) { summaryAt(m)["total"] = 4 }, "summary.total"},
		{"summary_passed_mismatch", func(m map[string]any) { summaryAt(m)["passed"] = 2 }, "summary.passed"},
		{"summary_allow_mismatch", func(m map[string]any) { summaryAt(m)["allow"] = 1 }, "summary.allow"},
		{"summary_reject_mismatch", func(m map[string]any) { summaryAt(m)["reject_below_min"] = 0 }, "summary.reject_below_min"},
		{"summary_missing", func(m map[string]any) { delete(summaryAt(m), "passed") }, "summary fields"},
		{"manifest_missing", func(m map[string]any) { delete(m, "manifest") }, "path is empty"},
		{"vlm_compat_missing", func(m map[string]any) { delete(entryAt(m, 0), "vlm_compat") }, "vlm_compat.expected"},
	}
	for _, tc := range mutations {
		t.Run(tc.name, func(t *testing.T) {
			m := baseReport()
			tc.mutate(m)
			path := writeJSON(t, m)
			code, _, stderr := runCheck(t, path)
			if code != 1 {
				t.Fatalf("exit=%d want 1 stderr=%q", code, stderr)
			}
			if !strings.Contains(stderr, "FAIL ") || !strings.Contains(stderr, tc.want) {
				t.Fatalf("stderr=%q want substring %q", stderr, tc.want)
			}
		})
	}
}

func TestUsageAndIOErrors(t *testing.T) {
	if code, _, stderr := runCheck(t); code != 2 || !strings.Contains(stderr, ortMatrixCheckUsageString) {
		t.Fatalf("no args exit=%d stderr=%q", code, stderr)
	}
	if code, _, _ := runCheck(t, "-bogus"); code != 2 {
		t.Fatalf("bad flag exit=%d want 2", code)
	}
	if code, _, stderr := runCheck(t, "-manifest", filepath.Join(t.TempDir(), "missing.json"), "x"); code != 2 || !strings.Contains(stderr, "read manifest") {
		t.Fatalf("missing manifest exit=%d stderr=%q", code, stderr)
	}
	missing := filepath.Join(t.TempDir(), "missing.json")
	if code, _, stderr := runCheck(t, missing); code != 1 || !strings.Contains(stderr, "FAIL ") {
		t.Fatalf("missing report exit=%d stderr=%q", code, stderr)
	}
	bad := filepath.Join(t.TempDir(), "bad.json")
	if err := os.WriteFile(bad, []byte("{"), 0o600); err != nil {
		t.Fatal(err)
	}
	if code, _, stderr := runCheck(t, bad); code != 1 || !strings.Contains(stderr, "parse report") {
		t.Fatalf("malformed report exit=%d stderr=%q", code, stderr)
	}
	badManifest := filepath.Join(t.TempDir(), "bad_manifest.json")
	if err := os.WriteFile(badManifest, []byte("{"), 0o600); err != nil {
		t.Fatal(err)
	}
	if code, _, _ := runCheck(t, "-manifest", badManifest, "x"); code != 2 {
		t.Fatalf("malformed manifest exit=%d want 2", code)
	}
}

func TestMixedReportsExitOne(t *testing.T) {
	good := writeJSON(t, baseReport())
	badMap := baseReport()
	badMap["schema"] = "wrong"
	bad := writeJSON(t, badMap)
	code, stdout, stderr := runCheck(t, good, bad)
	if code != 1 {
		t.Fatalf("exit=%d want 1", code)
	}
	if !strings.Contains(stdout, "passed=1 failed=1") || !strings.Contains(stderr, "FAIL ") {
		t.Fatalf("stdout=%q stderr=%q", stdout, stderr)
	}
}
