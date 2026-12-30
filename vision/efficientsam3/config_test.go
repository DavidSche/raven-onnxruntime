package efficientsam3

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func writeTestFile(t *testing.T, dir, name string) string {
	t.Helper()
	path := filepath.Join(dir, name)
	if err := os.WriteFile(path, []byte("stub"), 0o600); err != nil {
		t.Fatalf("write %s: %v", name, err)
	}
	return path
}

func TestResolveSubModelPathsAndContractErrors(t *testing.T) {
	dir := t.TempDir()
	wantVision := writeTestFile(t, dir, "efficientsam3_image_encoder.onnx")
	wantText := writeTestFile(t, dir, "efficientsam3_language_encoder.onnx")
	wantDecoder := writeTestFile(t, dir, "efficientsam3_decoder.onnx")
	cfg := Config{ModelPath: dir}
	visionPath, textPath, decoderPath, err := cfg.resolveSubModelPaths()
	if err != nil {
		t.Fatalf("resolveSubModelPaths: %v", err)
	}
	if visionPath != wantVision || textPath != wantText || decoderPath != wantDecoder {
		t.Fatalf("got (%q,%q,%q)", visionPath, textPath, decoderPath)
	}

	empty := Config{ModelPath: t.TempDir()}
	if _, _, _, err := empty.resolveSubModelPaths(); err == nil || !strings.Contains(err.Error(), "candidate files") {
		t.Fatalf("empty dir err=%v want candidate files error", err)
	}

	missing := filepath.Join(t.TempDir(), "missing.onnx")
	err = validateModelContracts(missing, missing, missing)
	if err == nil || !strings.Contains(err.Error(), "vision encoder model contract mismatch") {
		t.Fatalf("contract err=%v want vision encoder contract mismatch", err)
	}
}
