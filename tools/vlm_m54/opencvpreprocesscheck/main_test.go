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
	return filepath.Join("..", "out", "phase54_opencv_preprocess_parity.json")
}

func sourcePath() string {
	return filepath.Join("..", "out", "phase54_source_manifest.txt")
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
	rep, err := validateFrozenBytes(raw, reportSHA256)
	if err != nil {
		t.Fatalf("validate frozen report: %v", err)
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
	rep, _ := loadFrozenReport(t)
	if err := validateReport(rep); err != nil {
		t.Fatalf("frozen report rejected: %v", err)
	}
	if rep.Summary.Cases != expectedCases || rep.Summary.OpenCVDecodeIsolatedExactMatches != expectedExactMatches {
		t.Fatalf("unexpected frozen summary: %+v", rep.Summary)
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
		{"cr inserted", append(append(append([]byte(nil), raw[:10]...), '\r'), raw[10:]...)},
		{"byte flipped", func() []byte {
			b := append([]byte(nil), raw...)
			idx := bytes.IndexByte(b, 'm')
			if idx < 0 {
				t.Fatal("no byte to flip")
			}
			b[idx] = 'n'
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
		{"schema", func(r *report) { r.SchemaVersion = "m54-opencv-preprocess-parity-v0" }},
		{"tool", func(r *report) { r.Tool = "tools/vlm_m54/other.py" }},
		{"go tool sha", func(r *report) { r.GoToolSourceSHA256 = strings.Repeat("0", 64) }},
		{"manifest path", func(r *report) { r.Manifest = "models/vlm/other/manifest.json" }},
		{"manifest sha", func(r *report) { r.ManifestSHA256 = strings.Repeat("a", 64) }},
		{"cv2 version", func(r *report) { r.Reference.CV2 = "4.10.0" }},
		{"python version", func(r *report) { r.Reference.Python = "3.11.0" }},
		{"reference interpolation", func(r *report) { r.Reference.OpenCVInterpolation = "INTER_LINEAR" }},
		{"config min pixels", func(r *report) { r.Config.MinPixels = 65536 }},
		{"config temporal patch", func(r *report) { r.Config.TemporalPatchSize = 1 }},
		{"config mean", func(r *report) { r.Config.ImageMean[0] = 0.4 }},
		{"tolerance max abs", func(r *report) { r.Tolerance.MaxAbs = 0.7 }},
		{"tolerance min cosine", func(r *report) { r.Tolerance.MinCosine = 0.99 }},
		{"generated at", func(r *report) { r.GeneratedAt = "not-a-time" }},
		{"summary cases", func(r *report) { r.Summary.Cases = 20 }},
		{"summary exact count", func(r *report) { r.Summary.OpenCVWholePipelineExactMatches = 7 }},
		{"summary max abs", func(r *report) { r.Summary.GoWholeVsOpenCVMaxAbs = 0.4 }},
		{"summary min cosine", func(r *report) { r.Summary.GoDecodeIsolatedVsOpenCVMinCosine = 0.999 }},
		{"summary all shapes", func(r *report) { r.Summary.AllShapesAndGridMatch = false }},
		{"decision go pipeline", func(r *report) { r.Decision.GoPipelineChanged = true }},
		{"decision shape contract", func(r *report) { r.Decision.ShapeContractExact = false }},
		{"decision tolerance flag", func(r *report) {
			r.Decision.OpenCVWholePipelineTolerancePassed = !r.Decision.OpenCVWholePipelineTolerancePassed
		}},
		{"decision byte scope", func(r *report) {
			r.Decision.ByteExactOnlyWhenResizeIsIdentity = !r.Decision.ByteExactOnlyWhenResizeIsIdentity
		}},
		{"decision rationale needle", func(r *report) {
			r.Decision.Rationale = strings.ReplaceAll(r.Decision.Rationale, "a=-0.75", "a=-0.5")
		}},
		{"case count", func(r *report) { r.Cases = r.Cases[:len(r.Cases)-1] }},
		{"case duplicate path", func(r *report) { r.Cases[1].Path = r.Cases[0].Path }},
		{"case source hash", func(r *report) { r.Cases[0].SourceSHA256 = strings.Repeat("b", 64) }},
		{"case stratum", func(r *report) { r.Cases[0].Stratum = "bench200_jpeg" }},
		{"case shape match", func(r *report) { r.Cases[0].ShapeMatch = false }},
		{"case grid", func(r *report) { r.Cases[0].GridTHW[1]++ }},
		{"case pixel shape", func(r *report) { r.Cases[0].PixelShape[0]++ }},
		{"case whole exact flip", func(r *report) { r.Cases[0].OpenCVWholeExactMatch = false }},
		{"case isolated exact flip", func(r *report) { r.Cases[2].OpenCVDecodeIsolatedExactMatch = false }},
		{"case whole diff max", func(r *report) { r.Cases[8].GoWholeDiffVsOpenCV.MaxAbs = 0 }},
		{"case isolated diff mean", func(r *report) { r.Cases[8].GoDecodeIsolatedDiffVsOpenCV.MeanAbs = 0.001 }},
		{"case isolated diff cosine", func(r *report) { r.Cases[8].GoDecodeIsolatedDiffVsOpenCV.Cosine = 0.9 }},
		{"case decoded png sha", func(r *report) { r.Cases[0].OpenCVDecodedPNGSHA256 = "bad" }},
		{"fixture count", func(r *report) { r.Fixtures = r.Fixtures[:len(r.Fixtures)-1] }},
		{"fixture path", func(r *report) { r.Fixtures[0].Path = r.Cases[1].Path }},
		{"fixture hash", func(r *report) { r.Fixtures[0].SourceSHA256 = strings.Repeat("d", 64) }},
		{"fixture whole flag", func(r *report) { r.Fixtures[3].GoEqualsOpenCVWholePipeline = false }},
		{"fixture isolated flag", func(r *report) { r.Fixtures[3].GoEqualsOpenCVDecodeIsolated = false }},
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
		{"bad count header", []byte(strings.Replace(string(raw), "# files 77", "# files 76", 1))},
		{"truncated entry", []byte(strings.Join(lines[:len(lines)-1], "\n") + "\n")},
		{"unsorted entries", []byte(strings.Join(append(append(append([]string(nil), lines[:5]...), lines[6], lines[5]), lines[7:]...), "\n") + "\n")},
		{"outside roots", []byte(strings.Replace(string(raw), "tools/vlm_m54/01_opencv_preprocess_parity.py", "vendor/check.go", 1))},
		{"self checker", []byte(strings.Replace(string(raw), "tools/vlm_m54/01_opencv_preprocess_parity.py", "tools/vlm_m54/opencvpreprocesscheck/main.go", 1))},
		{"bad suffix", []byte(strings.Replace(string(raw), "tools/vlm_m54/01_opencv_preprocess_parity.py", "tools/vlm_m54/01.txt", 1))},
		{"bad hash", []byte(strings.Replace(string(raw), strings.SplitN(lines[5], "  ", 2)[0], strings.Repeat("0", 64), 1))},
	}
	for _, tc := range mutations {
		t.Run(tc.name, func(t *testing.T) {
			p := writeTemp(t, tc.data)
			if err := validateSourceManifestFile(p, ""); err == nil && tc.name != "bad hash" {
				t.Fatalf("expected manifest tamper %s rejected", tc.name)
			}
			if tc.name == "bad hash" {
				// The aggregate check catches this even without repo root.
				if err := validateSourceManifestFile(p, ""); err == nil {
					t.Fatalf("expected bad hash rejected")
				}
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
	if !strings.Contains(stdout.String(), "opencvpreprocesscheck: OK report=") {
		t.Fatalf("unexpected stdout: %s", stdout.String())
	}
	var badOut, badErr bytes.Buffer
	if code := run([]string{"-report", frozenPath(), "-expected-sha256", strings.Repeat("0", 64), "-source-manifest", ""}, &badOut, &badErr); code == 0 {
		t.Fatal("expected mismatched expected-sha256 to fail")
	}
}
