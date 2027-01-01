package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func frozenPath() string {
	return filepath.Join("..", "out", "phase55_cuda_kernel_internal_mechanism.json")
}

func sourcePath() string {
	return filepath.Join("..", "out", "phase55_source_manifest.txt")
}

func repoRoot() string {
	return filepath.Join("..", "..", "..")
}

func loadFrozenReport(t *testing.T) (*report, []byte) {
	t.Helper()
	raw, err := os.ReadFile(frozenPath())
	if err != nil {
		t.Fatalf("read frozen report: %v", err)
	}
	if _, err := validateFrozenBytes(raw, reportSHA256); err != nil {
		t.Fatalf("validate frozen report: %v", err)
	}
	rep, err := decodeStrictReport(raw)
	if err != nil {
		t.Fatalf("decode frozen report: %v", err)
	}
	return rep, raw
}

func cloneReport(t *testing.T, rep *report) *report {
	t.Helper()
	raw, err := json.Marshal(rep)
	if err != nil {
		t.Fatalf("marshal report: %v", err)
	}
	var out report
	if err := json.Unmarshal(raw, &out); err != nil {
		t.Fatalf("unmarshal report: %v", err)
	}
	return &out
}

func TestFrozenReportPasses(t *testing.T) {
	rep, raw := loadFrozenReport(t)
	if len(raw) != reportBytes {
		t.Fatalf("frozen bytes=%d want %d", len(raw), reportBytes)
	}
	if err := validateReport(rep); err != nil {
		t.Fatalf("frozen report rejected: %v", err)
	}
	if rep.GateSummary.Total != 26 || rep.GateSummary.Passed != 26 || rep.GateSummary.Failed != 0 || !rep.GateAllPassed {
		t.Fatalf("unexpected gate summary: %+v all=%v", rep.GateSummary, rep.GateAllPassed)
	}
	if len(rep.MatmulPairwise.Classes) != 11 || len(rep.NCU.Matmul.DistinctKernelNames) != 4 {
		t.Fatalf("unexpected classes/kernels: %d/%d", len(rep.MatmulPairwise.Classes), len(rep.NCU.Matmul.DistinctKernelNames))
	}
	if err := validateSourceManifestFile(sourcePath(), repoRoot()); err != nil {
		t.Fatalf("source manifest rejected: %v", err)
	}
}

func TestFrozenReportRejectsByteMutations(t *testing.T) {
	_, raw := loadFrozenReport(t)
	mutations := []struct {
		name string
		data []byte
	}{
		{"truncated", raw[:len(raw)-1]},
		{"appended lf", append(append([]byte(nil), raw...), '\n')},
		{"appended space", append(append([]byte(nil), raw...), ' ')},
		{"cr inserted", append(append(append([]byte(nil), raw[:10]...), '\r'), raw[10:]...)},
		{"byte flipped", func() []byte {
			b := append([]byte(nil), raw...)
			idx := bytes.IndexByte(b, 'P')
			if idx < 0 {
				t.Fatal("no byte to flip")
			}
			b[idx] = 'Q'
			return b
		}()},
	}
	for _, tc := range mutations {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := validateFrozenBytes(tc.data, reportSHA256); err == nil {
				t.Fatalf("expected byte mutation %s to be rejected", tc.name)
			}
		})
	}
	if _, err := validateFrozenBytes(raw, strings.Repeat("0", 64)); err == nil {
		t.Fatal("expected mismatched expected-sha256 to be rejected")
	}
}

func TestStrictDecodeRejectsUnknownAndTrailing(t *testing.T) {
	_, raw := loadFrozenReport(t)
	var m map[string]any
	if err := json.Unmarshal(raw, &m); err != nil {
		t.Fatalf("unmarshal map: %v", err)
	}
	m["unexpected_field"] = 1
	unknown, err := json.Marshal(m)
	if err != nil {
		t.Fatalf("marshal unknown: %v", err)
	}
	if _, err := decodeStrictReport(unknown); err == nil {
		t.Fatal("expected unknown field rejection")
	}
	trailing := append(append([]byte(nil), raw...), []byte("{}\n")...)
	if _, err := decodeStrictReport(trailing); err == nil {
		t.Fatal("expected trailing JSON rejection")
	}
}

func TestSemanticMutationsRejected(t *testing.T) {
	base, _ := loadFrozenReport(t)
	tests := []struct {
		name   string
		mutate func(*report)
	}{
		{"schema", func(r *report) { r.Schema = "m55-cuda-kernel-verification-report-v0" }},
		{"report type", func(r *report) { r.ReportType = "other" }},
		{"runner prefix", func(r *report) { r.RunnerPrefix = "other:" }},
		{"generated at", func(r *report) { r.GeneratedAt = "not-a-time" }},
		{"method stale tolerance", func(r *report) {
			r.Method = strings.ReplaceAll(r.Method, "No production code", "1e-5 to 1e-4 No production code")
		}},
		{"method masked needle", func(r *report) {
			r.Method = strings.ReplaceAll(r.Method, "capacity columns beyond 260 masked to -10000", "capacity columns")
		}},
		{"host os", func(r *report) { r.Host.OS = "linux" }},
		{"host gpu memory", func(r *report) { r.Host.GPUTotalMemoryMiB = 0 }},
		{"config builder path", func(r *report) { r.Config.ToyBuilderScript = "tools/vlm_m55/other.py" }},
		{"config builder sha", func(r *report) { r.Config.ToyBuilderScriptSHA256 = strings.Repeat("0", 64) }},
		{"config toy verified", func(r *report) { r.Config.ToyModels[0].Verified = false }},
		{"config toy bytes", func(r *report) { r.Config.ToyModels[1].Bytes++ }},
		{"config softmax caps", func(r *report) { r.Config.SoftmaxCapacities[0] = 261 }},
		{"config providers", func(r *report) { r.Config.OracleProvider = "CUDAExecutionProvider" }},
		{"config cuda options", func(r *report) { r.Config.CUDAProviderOptions["use_tf32"] = "1" }},
		{"config ort version", func(r *report) { r.Config.ORTVersion = "1.31.0" }},
		{"config ncu version", func(r *report) { r.Config.NCUVersion = "Version 2024.1" }},
		{"softmax capacity", func(r *report) { r.SoftmaxSweep[1].Capacity = 999 }},
		{"softmax gpu exact", func(r *report) { r.SoftmaxSweep[0].GPUMaxAbs = 0.001 }},
		{"softmax cpu exact bits", func(r *report) { r.SoftmaxSweep[0].CPUExactBits-- }},
		{"softmax total bits", func(r *report) { r.SoftmaxSweep[0].TotalBits-- }},
		{"attention capacity", func(r *report) { r.AttentionSweep[2].Capacity = 999 }},
		{"attention logits exact", func(r *report) { r.AttentionSweep[0].CUDA.LogitsExactBits-- }},
		{"attention probs exact", func(r *report) { r.AttentionSweep[1].CPU.Probs16ExactBits-- }},
		{"attention tail prob nonzero", func(r *report) { r.AttentionSweep[1].CUDA.TailProbNonzero = 1 }},
		{"attention tail logit", func(r *report) { r.AttentionSweep[1].CUDA.TailLogitMax = -9999 }},
		{"attention cpu out diff", func(r *report) { r.AttentionSweep[1].CPU.OutMaxAbs = 0.001 }},
		{"attention cuda out max", func(r *report) { r.AttentionSweep[1].CUDA.OutMaxAbs = 0 }},
		{"attention cuda over envelope", func(r *report) { r.AttentionSweep[1].CUDA.OutMaxAbs = 0.03 }},
		{"matmul capacity", func(r *report) { r.MatmulSweep[3].Capacity = 999 }},
		{"matmul mod", func(r *report) { r.MatmulSweep[0].Mod8++ }},
		{"matmul total bits", func(r *report) { r.MatmulSweep[0].TotalBits-- }},
		{"matmul gpu exact", func(r *report) { r.MatmulSweep[1].GPUMaxAbs = 0 }},
		{"matmul gpu over envelope", func(r *report) { r.MatmulSweep[1].GPUMaxAbs = 0.03 }},
		{"matmul cpu exact", func(r *report) { r.MatmulSweep[0].CPUExactBits-- }},
		{"matmul cross divergent", func(r *report) {
			r.MatmulSweep[0].CPUVsGPUMaxAbs = 0
			r.MatmulSweep[0].CPUVsGPUExactBits = r.MatmulSweep[0].TotalBits
		}},
		{"pairwise class size", func(r *report) { r.MatmulPairwise.Classes[0].Size = 4 }},
		{"pairwise baseline class", func(r *report) { r.MatmulPairwise.BaselineClass = []int{260, 292} }},
		{"pairwise equal pairs", func(r *report) { r.MatmulPairwise.EqualPairs++ }},
		{"pairwise duplicate capacity", func(r *report) { r.MatmulPairwise.Classes[1].Capacities = []int{260, 261} }},
		{"tail capacity", func(r *report) { r.TailPerturbation.Capacity = 260 }},
		{"tail zero tail max", func(r *report) { r.TailPerturbation.ZeroTailVsBaseMax = 0 }},
		{"tail unit zero bits", func(r *report) { r.TailPerturbation.Cases[0].VsZeroTailExactBits-- }},
		{"tail both one max", func(r *report) { r.TailPerturbation.Cases[2].VsZeroTailMaxAbs = 0 }},
		{"tail nan finite count", func(r *report) { r.TailPerturbation.Cases[3].FiniteCount = 1 }},
		{"tail nan sentinel", func(r *report) { r.TailPerturbation.Cases[3].VsBaselineMaxAbs = 0 }},
		{"degenerate all exact", func(r *report) { r.DegenerateOnes.AllExact = false }},
		{"degenerate row max", func(r *report) { r.DegenerateOnes.Rows[0].MaxAbs = 0.001 }},
		{"determinism passed", func(r *report) { r.Determinism[0].Passed = false }},
		{"determinism divergent max", func(r *report) { r.Determinism[6].MaxAbs = 0 }},
		{"determinism cross-check", func(r *report) { r.Determinism[6].ExactBits-- }},
		{"gemm capacity", func(r *report) { r.GemmFixedLDASweep[2].Capacity = 999 }},
		{"gemm gpu exact", func(r *report) { r.GemmFixedLDASweep[1].GPUMaxAbs = 0 }},
		{"gemm over envelope", func(r *report) { r.GemmFixedLDASweep[1].GPUMaxAbs = 0.02 }},
		{"gemm cpu max", func(r *report) { r.GemmFixedLDASweep[1].CPUMaxAbs = 0.001 }},
		{"ncu tool", func(r *report) { r.NCU.Tool = "" }},
		{"ncu version", func(r *report) { r.NCU.Version = "Version 2024" }},
		{"ncu metrics", func(r *report) { r.NCU.Metrics[0] = "other" }},
		{"ncu softmax distinct", func(r *report) { r.NCU.Softmax.DistinctKernelNames = r.NCU.Softmax.DistinctKernelNames[:1] }},
		{"ncu softmax launch capacity", func(r *report) { r.NCU.Softmax.Launches[0].Capacity = 999 }},
		{"ncu matmul kernel", func(r *report) { r.NCU.Matmul.Launches[0].KernelName = "not_a_kernel" }},
		{"ncu matmul smem", func(r *report) { r.NCU.Matmul.Launches[0].SharedMemBytes = 0 }},
		{"real model dir", func(r *report) { r.RealModel.ModelDir = "models/vlm/other" }},
		{"real model revision", func(r *report) { r.RealModel.ModelRevision = "other" }},
		{"real manifest sha", func(r *report) { r.RealModel.Manifest.SHA256 = strings.Repeat("0", 64) }},
		{"real decoder verified", func(r *report) { r.RealModel.DecoderVerified = false }},
		{"real golden case", func(r *report) { r.RealModel.GoldenCaseID = "other" }},
		{"real token count", func(r *report) { r.RealModel.ObservedPrompt = 261 }},
		{"real profile mask", func(r *report) { r.RealModel.Profiles[1].AttentionMaskLength = 262 }},
		{"real profile kv", func(r *report) { r.RealModel.Profiles[1].KVStorageLen = 262 }},
		{"real profile node count", func(r *report) { r.RealModel.Profiles[0].SoftmaxNodeCount = 27 }},
		{"real profile softmax dtype", func(r *report) { r.RealModel.Profiles[0].SoftmaxInputShape.DType = "float16" }},
		{"real profile fused k shape", func(r *report) { r.RealModel.Profiles[1].FusedMatMulKShape.Shape[3] = 260 }},
		{"real profile pv out shape", func(r *report) { r.RealModel.Profiles[0].PVMatMulOutputShape.Shape[4] = 129 }},
		{"real profile duration", func(r *report) { r.RealModel.Profiles[0].SoftmaxTotalDurUS = 0 }},
		{"real profile dir removed", func(r *report) { r.RealModel.ProfileDirRemoved = false }},
		{"analysis confirmed pivot", func(r *report) {
			r.Analysis.ConfirmedMechanism = strings.ReplaceAll(r.Analysis.ConfirmedMechanism, "K is the pivot", "K is a factor")
		}},
		{"analysis confirmed envelope", func(r *report) {
			r.Analysis.ConfirmedMechanism = strings.ReplaceAll(r.Analysis.ConfirmedMechanism, "observed max_abs 0.0009765625", "observed max_abs 0.02")
		}},
		{"analysis kernel selection", func(r *report) { r.Analysis.KernelSelectionVsBitEquality = "other" }},
		{"analysis findings count", func(r *report) { r.Analysis.Findings = r.Analysis.Findings[:len(r.Analysis.Findings)-1] }},
		{"analysis finding tail", func(r *report) {
			r.Analysis.Findings[3] = strings.ReplaceAll(r.Analysis.Findings[3], "2 unit-zero tail pairs bit-exact", "2 ignored tail pairs")
		}},
		{"analysis hypothesis verdict", func(r *report) { r.Analysis.ExcludedHypotheses[0].Verdict = "confirmed" }},
		{"analysis hypothesis evidence", func(r *report) { r.Analysis.ExcludedHypotheses[1].Evidence = "other" }},
		{"analysis phase51 modulus", func(r *report) { r.Analysis.Phase51Link.AttentionMaskLengthModulus = 16 }},
		{"analysis phase51 note", func(r *report) {
			r.Analysis.Phase51Link.Note = strings.ReplaceAll(r.Analysis.Phase51Link.Note, "Phase 55 does not re-run Phase 51", "Phase 55 reruns Phase 51")
		}},
		{"analysis phase52 rerun", func(r *report) { r.Analysis.Phase52Link.RerunInPhase55 = true }},
		{"analysis phase52 prior", func(r *report) { r.Analysis.Phase52Link.PriorFirstChunkValue = "7/12" }},
		{"gate check count", func(r *report) { r.GateChecks = r.GateChecks[:len(r.GateChecks)-1] }},
		{"gate check passed", func(r *report) { r.GateChecks[0].Passed = false }},
		{"gate check detail", func(r *report) { r.GateChecks[0].Detail = "models=3" }},
		{"gate check id", func(r *report) { r.GateChecks[0].ID = "other" }},
		{"gate summary passed", func(r *report) { r.GateSummary.Passed = 25 }},
		{"gate summary total", func(r *report) { r.GateSummary.Total = 25 }},
		{"gate all passed", func(r *report) { r.GateAllPassed = false }},
		{"production code changed", func(r *report) { r.ProductionCodeChanged = true }},
		{"adoption status", func(r *report) { r.AdoptionStatus = "adopted" }},
		{"recommended needle", func(r *report) {
			r.Recommended = strings.ReplaceAll(r.Recommended, "not a new gate", "a new gate")
		}},
		{"limitations count", func(r *report) { r.Limitations = r.Limitations[:len(r.Limitations)-1] }},
		{"limitations envelope needle", func(r *report) {
			r.Limitations[6] = strings.ReplaceAll(r.Limitations[6], "attention/PV <= 0.02", "attention/PV <= 0.2")
		}},
		{"limitations checker needle", func(r *report) {
			r.Limitations[7] = strings.ReplaceAll(r.Limitations[7], "never reruns the GPU", "reruns the GPU")
		}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			cloned := cloneReport(t, base)
			tc.mutate(cloned)
			if err := validateReport(cloned); err == nil {
				t.Fatalf("expected semantic mutation %s to be rejected", tc.name)
			}
		})
	}
}

func TestSourceManifestTamperRejected(t *testing.T) {
	raw, err := os.ReadFile(sourcePath())
	if err != nil {
		t.Fatalf("read source manifest: %v", err)
	}
	writeTemp := func(t *testing.T, data []byte) string {
		t.Helper()
		p := filepath.Join(t.TempDir(), "manifest.txt")
		if err := os.WriteFile(p, data, 0o644); err != nil {
			t.Fatalf("write temp manifest: %v", err)
		}
		return p
	}
	if err := validateSourceManifestFile(sourcePath(), ""); err != nil {
		t.Fatalf("source manifest structure rejected: %v", err)
	}
	lines := strings.Split(strings.TrimSuffix(string(raw), "\n"), "\n")
	mutations := []struct {
		name string
		data []byte
	}{
		{"cr", append(append([]byte(nil), raw[:20]...), append([]byte("\r"), raw[20:]...)...)},
		{"bad header", []byte(strings.Replace(string(raw), "# schema ", "# schema x", 1))},
		{"bad aggregate", []byte(strings.Replace(string(raw), sourceManifestAgg, strings.Repeat("0", 64), 1))},
		{"bad count header", []byte(strings.Replace(string(raw), "# files 8", "# files 7", 1))},
		{"truncated entry", []byte(strings.Join(lines[:len(lines)-1], "\n") + "\n")},
		{"unsorted entries", []byte(strings.Join(append(append(append([]string(nil), lines[:5]...), lines[6], lines[5]), lines[7:]...), "\n") + "\n")},
		{"outside roots", []byte(strings.Replace(string(raw), "tools/vlm_m55/01_build_toy_models.py", "vendor/check.go", 1))},
		{"self checker", []byte(strings.Replace(string(raw), "tools/vlm_m55/01_build_toy_models.py", "tools/vlm_m55/cudakernelcheck/main.go", 1))},
		{"bad suffix", []byte(strings.Replace(string(raw), "tools/vlm_m55/01_build_toy_models.py", "tools/vlm_m55/01.txt", 1))},
		{"bad hash", []byte(strings.Replace(string(raw), strings.SplitN(lines[5], "  ", 2)[0], strings.Repeat("0", 64), 1))},
	}
	for _, tc := range mutations {
		t.Run(tc.name, func(t *testing.T) {
			p := writeTemp(t, tc.data)
			if err := validateSourceManifestFile(p, ""); err == nil {
				t.Fatalf("expected manifest tamper %s rejected", tc.name)
			}
		})
	}
}

func TestRunEndToEnd(t *testing.T) {
	args := []string{
		"-report", frozenPath(),
		"-expected-sha256", reportSHA256,
		"-source-manifest", sourcePath(),
		"-repo-root", repoRoot(),
	}
	modelManifest := filepath.Join(repoRoot(), "models", "vlm", "wevisone-vl-2b-onnx", "manifest.json")
	if _, err := os.Stat(modelManifest); err == nil {
		args = append(args, "-manifest", modelManifest)
	}
	var stdout, stderr bytes.Buffer
	if code := run(args, &stdout, &stderr); code != 0 {
		t.Fatalf("run exit=%d stderr=%s", code, stderr.String())
	}
	if !strings.Contains(stdout.String(), "cudakernelcheck: OK report=") {
		t.Fatalf("unexpected stdout: %s", stdout.String())
	}
	var badOut, badErr bytes.Buffer
	if code := run([]string{"-report", frozenPath(), "-expected-sha256", strings.Repeat("0", 64), "-source-manifest", ""}, &badOut, &badErr); code == 0 {
		t.Fatal("expected mismatched expected-sha256 to fail")
	}
	var badOut2, badErr2 bytes.Buffer
	if code := run([]string{"-report", frozenPath(), "-source-manifest", sourcePath(), "-repo-root", t.TempDir()}, &badOut2, &badErr2); code == 0 {
		t.Fatal("expected source manifest hash mismatch to fail")
	}
}
