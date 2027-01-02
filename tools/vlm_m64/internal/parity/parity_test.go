package parity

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

func TestEvaluateSyntheticTokenizer(t *testing.T) {
	root := repoRoot(t)
	got, err := EvaluateSyntheticTokenizer(root)
	if err != nil {
		t.Fatal(err)
	}
	if got.VocabSize != 262 || got.AddedTokenCount != 4 || got.SpecialAddedCount != 2 ||
		got.AddedTokenChecks != 4 || got.GoldenCases != 15 || got.DecodeCases != 10 || got.Mismatches != 0 {
		t.Fatalf("unexpected synthetic result: %+v", got)
	}

	tmp := t.TempDir()
	for _, rel := range []string{synthTokenizerRel, synthGoldenRel} {
		copyFile(t, filepath.Join(root, filepath.FromSlash(rel)), filepath.Join(tmp, filepath.FromSlash(rel)))
	}
	goldenPath := filepath.Join(tmp, filepath.FromSlash(synthGoldenRel))
	raw, err := os.ReadFile(goldenPath)
	if err != nil {
		t.Fatal(err)
	}
	mutated := bytes.Replace(raw, []byte(`"vocab_size": 262`), []byte(`"vocab_size": 999`), 1)
	if bytes.Equal(raw, mutated) {
		t.Fatal("synthetic golden mutation did not match")
	}
	if err := os.WriteFile(goldenPath, mutated, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := EvaluateSyntheticTokenizer(tmp); err == nil {
		t.Fatal("expected mutated synthetic golden rejection")
	}
}

func TestEvaluatePreprocess(t *testing.T) {
	root := repoRoot(t)
	got, err := EvaluatePreprocess(root)
	if err != nil {
		t.Fatal(err)
	}
	if got.M1LegacyProcess.Cases != 10 || got.M1LegacyProcess.Passed != 10 ||
		got.M1ManifestProcess.Cases != 10 || got.M1ManifestProcess.Passed != 10 ||
		got.BicubicResize.Cases != 14 || got.BicubicResize.Passed != 14 ||
		got.SmartResize.GoldenCases != 14 || got.SmartResize.EdgeCases != 9 || got.SmartResize.Passed != 23 ||
		got.CNN.Cases != 7 || got.CNN.Passed != 7 {
		t.Fatalf("unexpected preprocess result: %+v", got)
	}
	if got.CNN.OfficialContractSHA256 != officialCNNContractSHA {
		t.Fatalf("official cnn sha=%s want %s", got.CNN.OfficialContractSHA256, officialCNNContractSHA)
	}
	for name, digest := range map[string]string{
		"m1_legacy_process":   got.M1LegacyProcess.DigestSHA256,
		"m1_manifest_process": got.M1ManifestProcess.DigestSHA256,
		"bicubic_resize":      got.BicubicResize.DigestSHA256,
		"smart_resize":        got.SmartResize.DigestSHA256,
		"cnn":                 got.CNN.DigestSHA256,
	} {
		if len(digest) != 64 {
			t.Fatalf("%s digest=%q", name, digest)
		}
	}

	tmp := t.TempDir()
	rels := []string{imageprocGoldenRel, preprocessEdgesRel, m1GoldenRel, m1ManifestPromptRel}
	for _, rel := range rels {
		copyFile(t, filepath.Join(root, filepath.FromSlash(rel)), filepath.Join(tmp, filepath.FromSlash(rel)))
	}
	images, err := filepath.Glob(filepath.Join(root, "tools", "vlm_m1", "fixtures", "images", "*.png"))
	if err != nil {
		t.Fatal(err)
	}
	if len(images) == 0 {
		t.Fatal("no m1 fixture images found")
	}
	for _, src := range images {
		rel, err := filepath.Rel(root, src)
		if err != nil {
			t.Fatal(err)
		}
		copyFile(t, src, filepath.Join(tmp, rel))
	}
	edgesPath := filepath.Join(tmp, filepath.FromSlash(preprocessEdgesRel))
	raw, err := os.ReadFile(edgesPath)
	if err != nil {
		t.Fatal(err)
	}
	mutated := bytes.Replace(raw, []byte(`"expected_height": 128`), []byte(`"expected_height": 129`), 1)
	if bytes.Equal(raw, mutated) {
		t.Fatal("preprocess edge mutation did not match")
	}
	if err := os.WriteFile(edgesPath, mutated, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := EvaluatePreprocess(tmp); err == nil || !strings.Contains(err.Error(), "edge min_pixels_clamp_1x1") {
		t.Fatalf("expected mutated preprocess edge rejection, got %v", err)
	}
}

func TestEvaluateRealTokenizer(t *testing.T) {
	root := repoRoot(t)
	tokPath := filepath.Join(root, "models", "vlm", "wevisone-vl-2b-onnx", "tokenizer.json")
	if _, err := os.Stat(tokPath); err != nil {
		t.Skipf("real tokenizer artifact unavailable: %v", err)
	}
	got, err := EvaluateRealTokenizer(root, tokPath)
	if err != nil {
		t.Fatal(err)
	}
	if got.VocabSize != 151643 || got.BaseVocabMaxID != 151642 || got.AddedTokenCount != 1036 ||
		got.SpecialAddedCount != 8 || got.AddedFailures != 0 || got.AddedTokenChecks != 1036 ||
		got.GoldenCases != 69 || got.FuzzSeed != 20261222 || got.FuzzCases != 1500 || got.Mismatches != 0 {
		t.Fatalf("unexpected real tokenizer result: %+v", got)
	}
}
