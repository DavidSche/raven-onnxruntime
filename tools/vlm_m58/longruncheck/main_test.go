package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const (
	testReportPath        = "../out/phase58_vlm_longrun_resource_stability.json"
	testSourcePath        = "../out/phase58_source_manifest.txt"
	testRepoRoot          = "../../.."
	testManifest4B        = "../../../models/vlm/qwen3-vl-4b-onnx/manifest.json"
	testManifest2B        = "../../../models/vlm/wevisone-vl-2b-onnx/manifest.json"
	testGeneratedAtPrefix = "20"
)

func readFrozenReport(t *testing.T) []byte {
	t.Helper()
	raw, err := os.ReadFile(testReportPath)
	if err != nil {
		t.Skipf("frozen report not present: %v", err)
	}
	return raw
}

func cloneReport(t *testing.T, r *report) *report {
	t.Helper()
	raw, err := json.Marshal(r)
	if err != nil {
		t.Fatal(err)
	}
	var out report
	if err := json.Unmarshal(raw, &out); err != nil {
		t.Fatal(err)
	}
	return &out
}

func TestFrozenReportValid(t *testing.T) {
	raw := readFrozenReport(t)
	if _, err := validateFrozenBytes(raw, reportSHA256); err != nil {
		t.Fatalf("frozen bytes: %v", err)
	}
	rep, err := decodeStrictReport(raw)
	if err != nil {
		t.Fatalf("decode: %v", err)
	}
	if !strings.HasPrefix(rep.GeneratedAt, testGeneratedAtPrefix) {
		t.Fatalf("generated_at=%q", rep.GeneratedAt)
	}
	if err := validateReport(rep); err != nil {
		t.Fatalf("validate report: %v", err)
	}
	if err := validateSourceManifestFile(testSourcePath, testRepoRoot); err != nil {
		t.Fatalf("source manifest: %v", err)
	}
	if _, err := os.Stat(testManifest4B); err == nil {
		if err := validateManifestFile(testManifest4B, manifest4BSHA, manifest4BBytes); err != nil {
			t.Fatalf("4B manifest: %v", err)
		}
	} else {
		t.Logf("skipping 4B manifest binding: %v", err)
	}
	if _, err := os.Stat(testManifest2B); err == nil {
		if err := validateManifestFile(testManifest2B, manifest2BSHA, manifest2BBytes); err != nil {
			t.Fatalf("2B manifest: %v", err)
		}
	} else {
		t.Logf("skipping 2B manifest binding: %v", err)
	}
}

func TestRunCLIValidAndOptionalBindings(t *testing.T) {
	if _, err := os.Stat(testReportPath); err != nil {
		t.Skipf("frozen report not present: %v", err)
	}
	args := []string{"-report", testReportPath, "-source-manifest", testSourcePath, "-repo-root", testRepoRoot}
	if _, err := os.Stat(testManifest4B); err == nil {
		args = append(args, "-manifest", testManifest4B)
	}
	if _, err := os.Stat(testManifest2B); err == nil {
		args = append(args, "-manifest-2b", testManifest2B)
	}
	var stdout, stderr bytes.Buffer
	if code := run(args, &stdout, &stderr); code != 0 {
		t.Fatalf("run code=%d stderr=%s", code, stderr.String())
	}
	if !strings.Contains(stdout.String(), checkerPrefix+" OK report=") {
		t.Fatalf("stdout=%q", stdout.String())
	}
}

func TestFrozenBytesRejections(t *testing.T) {
	raw := readFrozenReport(t)
	cases := map[string]struct {
		mutate func([]byte) []byte
		sha    string
	}{
		"truncated":        {func(b []byte) []byte { return append([]byte(nil), b[:len(b)-10]...) }, reportSHA256},
		"appended_newline": {func(b []byte) []byte { return append(append([]byte(nil), b...), '\n') }, reportSHA256},
		"appended_json":    {func(b []byte) []byte { return append(append([]byte(nil), b...), []byte("{}")...) }, reportSHA256},
		"crlf": {func(b []byte) []byte {
			out := append([]byte(nil), b...)
			for i, c := range out {
				if c == '\n' {
					out[i] = '\r'
					out = append(out[:i+1], append([]byte{'\n'}, out[i+1:]...)...)
					break
				}
			}
			return out
		}, reportSHA256},
		"mutated_byte": {func(b []byte) []byte {
			out := append([]byte(nil), b...)
			i := len(out) / 2
			if out[i] == '0' {
				out[i] = '1'
			} else {
				out[i] = '0'
			}
			return out
		}, reportSHA256},
		"expected_sha_mismatch": {func(b []byte) []byte { return b }, strings.Repeat("0", 64)},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			mutated := tc.mutate(raw)
			if _, err := validateFrozenBytes(mutated, tc.sha); err == nil {
				t.Fatalf("%s: expected rejection", name)
			}
		})
	}
}

func TestDecodeStrictRejections(t *testing.T) {
	raw := readFrozenReport(t)
	if _, err := decodeStrictReport(append(append([]byte(nil), raw...), []byte("{}")...)); err == nil {
		t.Fatal("expected trailing JSON rejection")
	}
	unknown := bytes.Replace(raw, []byte(`"schema"`), []byte(`"unknown_field":1,"schema"`), 1)
	if _, err := decodeStrictReport(unknown); err == nil {
		t.Fatal("expected unknown field rejection")
	}
}

func TestSemanticMutationsRejected(t *testing.T) {
	raw := readFrozenReport(t)
	base, err := decodeStrictReport(raw)
	if err != nil {
		t.Fatalf("decode: %v", err)
	}
	cases := map[string]func(*report){
		"production_changed": func(r *report) { r.ProductionCodeChanged = true },
		"adoption_status":    func(r *report) { r.AdoptionStatus = "adopted" },
		"runner_prefix":      func(r *report) { r.RunnerPrefix = "other:" },
		"host_total":         func(r *report) { r.Host.GPUTotalMiB = 16384 },
		"host_ort":           func(r *report) { r.Host.ORTVersion = "1.33.0" },
		"artifact_2b_sha":    func(r *report) { r.Artifacts.Wevisone2B.ManifestSHA256 = strings.Repeat("a", 64) },
		"artifact_4b_variant": func(r *report) {
			r.Artifacts.Qwen3VL4B.RuntimeVariant = "fp32"
		},
		"fixture_sha":       func(r *report) { r.Fixtures.Detect.SHA256 = strings.Repeat("b", 64) },
		"probe_calls":       func(r *report) { r.ProbeConfig.CallsPerModel = 50 },
		"probe_checkpoints": func(r *report) { r.ProbeConfig.CheckpointCalls = []int{0, 10, 50, 100} },
		"probe_hash_off":    func(r *report) { r.ProbeConfig.HashVerifyEnabled = false },
		"scenario_id":       func(r *report) { r.Scenarios[0].ID = "other" },
		"scenario_success":  func(r *report) { r.Scenarios[0].Success = false },
		"scenario_calls":    func(r *report) { r.Scenarios[0].Calls = r.Scenarios[0].Calls[:99] },
		"scenario_ort":      func(r *report) { r.Scenarios[0].ORTVersion = "1.33.0" },
		"execution_provider": func(r *report) {
			r.Scenarios[0].Execution.Provider = "cpu"
		},
		"execution_strict": func(r *report) { r.Scenarios[0].Execution.StrictEP = false },
		"execution_mask":   func(r *report) { r.Scenarios[0].Execution.MaskProvider = "cuda" },
		"call_token": func(r *report) {
			r.Scenarios[0].Calls[0].TokenIDs[0]++
		},
		"call_text": func(r *report) {
			r.Scenarios[0].Calls[0].Text += "x"
		},
		"call_index": func(r *report) {
			r.Scenarios[0].Calls[1].Index = 3
		},
		"call_error": func(r *report) {
			r.Scenarios[0].Calls[5].Error = "boom"
		},
		"call_exact": func(r *report) {
			r.Scenarios[0].Calls[5].ExactBaseline = false
		},
		"call_latency_negative": func(r *report) {
			r.Scenarios[0].Calls[7].LatencyMS = -1
		},
		"latency_p50": func(r *report) {
			r.Scenarios[0].Latency.P50MS += 1
		},
		"latency_p95_over_p50": func(r *report) {
			r.Scenarios[1].Latency.P95OverP50 = 9.9
		},
		"latency_tps": func(r *report) {
			r.Scenarios[0].Latency.DecodeTokensPerSecondMean += 0.001
		},
		"resource_interval": func(r *report) {
			r.Scenarios[0].Resource.ProcessSampleIntervalMS = 50
		},
		"resource_peak": func(r *report) {
			r.Scenarios[0].Resource.PeakWorkingSetBytes -= 1 << 20
		},
		"resource_growth": func(r *report) {
			r.Scenarios[1].Resource.PostRunGrowthWorkingSetMiB += 0.001
		},
		"resource_delta": func(r *report) {
			r.Scenarios[1].Resource.PostDestroyDeltaPagefileMiB += 0.001
		},
		"resource_handle": func(r *report) {
			r.Scenarios[0].Resource.PostDestroyHandleDelta += 1
		},
		"resource_checkpoint": func(r *report) {
			r.Scenarios[0].Resource.Checkpoints[2].CallsCompleted = 26
		},
		"resource_snapshot_equal": func(r *report) {
			r.Scenarios[0].Resource.Checkpoints[0] = r.Scenarios[0].Resource.Checkpoints[1]
		},
		"resource_pagefault_regress": func(r *report) {
			r.Scenarios[0].Resource.Checkpoints[3].PageFaultCount = r.Scenarios[0].Resource.Checkpoints[2].PageFaultCount - 1
		},
		"gpu_peak": func(r *report) {
			r.Scenarios[0].GPU.PeakMiB = 12283
		},
		"gpu_sampler_error": func(r *report) {
			r.Scenarios[0].GPU.SamplerError = "oops"
		},
		"gpu_child_start": func(r *report) {
			r.Scenarios[0].GPU.ChildStartMiB++
		},
		"decision_flag": func(r *report) { r.Decision.Adopted = true },
		"decision_text": func(r *report) { r.Decision.Conclusion += " " },
		"decision_limitation": func(r *report) {
			r.Decision.Limitations = r.Decision.Limitations[:9]
		},
		"gate_passed": func(r *report) {
			r.GateChecks[0].Passed = false
			r.GatePassed--
			r.GateFailed++
		},
		"gate_detail": func(r *report) {
			r.GateChecks[3].Detail += "x"
		},
		"gate_id_order": func(r *report) {
			r.GateChecks[0], r.GateChecks[1] = r.GateChecks[1], r.GateChecks[0]
		},
		"gate_totals": func(r *report) {
			r.GatePassed--
		},
		"gate_all_passed": func(r *report) {
			r.GateAllPassed = false
		},
	}
	for name, mutate := range cases {
		t.Run(name, func(t *testing.T) {
			rr := cloneReport(t, base)
			mutate(rr)
			if err := validateReport(rr); err == nil {
				t.Fatalf("%s: expected validateReport rejection", name)
			}
		})
	}
}

func TestSourceManifestTamperRejected(t *testing.T) {
	raw, err := os.ReadFile(testSourcePath)
	if err != nil {
		t.Skipf("source manifest not present: %v", err)
	}
	cases := map[string]func([]byte) []byte{
		"empty":          func([]byte) []byte { return nil },
		"no_trailing_lf": func(b []byte) []byte { return bytes.TrimSuffix(b, []byte("\n")) },
		"cr":             func(b []byte) []byte { return bytes.Replace(b, []byte("\n"), []byte("\r\n"), 1) },
		"bad_header": func(b []byte) []byte {
			return bytes.Replace(b, []byte("phase58-vlm-longrun"), []byte("phase58-other"), 1)
		},
		"bad_agg": func(b []byte) []byte {
			return bytes.Replace(b, []byte(sourceManifestAgg), []byte(strings.Repeat("0", 64)), 1)
		},
		"missing_line": func(b []byte) []byte {
			lines := bytes.Split(b, []byte("\n"))
			return bytes.Join(append(lines[:5], lines[6:]...), []byte("\n"))
		},
		"checker_path": func(b []byte) []byte {
			return bytes.Replace(b, []byte("vision/vlm/"), []byte("tools/vlm_m58/longruncheck/"), 1)
		},
	}
	dir := t.TempDir()
	for name, mutate := range cases {
		t.Run(name, func(t *testing.T) {
			p := filepath.Join(dir, strings.ReplaceAll(name, "_", "-")+".txt")
			if err := os.WriteFile(p, mutate(raw), 0o600); err != nil {
				t.Fatal(err)
			}
			if err := validateSourceManifestFile(p, ""); err == nil {
				t.Fatalf("%s: expected rejection", name)
			}
		})
	}
	valid := filepath.Join(dir, "valid.txt")
	if err := os.WriteFile(valid, raw, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := validateSourceManifestFile(valid, testRepoRoot); err != nil {
		t.Fatalf("valid manifest rejected: %v", err)
	}
}
