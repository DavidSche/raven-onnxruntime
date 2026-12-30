package sam3

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/DavidSche/raven-onnxruntime/internal/modelpath"
)

func writeTestFile(t *testing.T, dir, name string) string {
	t.Helper()
	path := filepath.Join(dir, name)
	if err := os.WriteFile(path, []byte("stub"), 0o600); err != nil {
		t.Fatalf("write %s: %v", name, err)
	}
	return path
}

func TestResolveSubModelPathsSam31Fallback(t *testing.T) {
	dir := t.TempDir()
	wantVision := writeTestFile(t, dir, "sam31_vision_encoder.onnx")
	wantText := writeTestFile(t, dir, "sam31_text_encoder.onnx")
	wantDecoder := writeTestFile(t, dir, "sam31_decoder.onnx")
	cfg := Config{ModelPath: dir}
	visionPath, textPath, decoderPath, err := cfg.resolveSubModelPaths()
	if err != nil {
		t.Fatalf("resolveSubModelPaths: %v", err)
	}
	if visionPath != wantVision || textPath != wantText || decoderPath != wantDecoder {
		t.Fatalf("got (%q,%q,%q)", visionPath, textPath, decoderPath)
	}
}

func TestResolveSubModelPathsMissing(t *testing.T) {
	cfg := Config{ModelPath: t.TempDir()}
	_, _, _, err := cfg.resolveSubModelPaths()
	if err == nil || !strings.Contains(err.Error(), "candidate files") {
		t.Fatalf("err=%v want candidate files error", err)
	}
}

func TestValidateModelContractsRejectsLegacySam3AndAcceptsSam31(t *testing.T) {
	legacyDir := filepath.Join(modelpath.ModelsRoot(), "sam3")
	sam31Dir := filepath.Join(modelpath.ModelsRoot(), "sam31")

	if _, err := os.Stat(filepath.Join(sam31Dir, "sam31_vision_encoder.onnx")); err != nil {
		t.Skip("shipped sam31 model assets unavailable")
	}
	sam31Cfg := Config{ModelPath: sam31Dir}
	visionPath, textPath, decoderPath, err := sam31Cfg.resolveSubModelPaths()
	if err != nil {
		t.Fatalf("resolve sam31: %v", err)
	}
	if err := validateModelContracts(visionPath, textPath, decoderPath); err != nil {
		t.Fatalf("sam31 contracts should pass: %v", err)
	}

	if _, err := os.Stat(filepath.Join(legacyDir, "sam3_image_encoder.onnx")); err != nil {
		t.Skip("shipped legacy sam3 model assets unavailable")
	}
	legacyCfg := Config{ModelPath: legacyDir}
	legacyVision, legacyText, legacyDecoder, err := legacyCfg.resolveSubModelPaths()
	if err != nil {
		t.Fatalf("resolve legacy sam3: %v", err)
	}
	err = validateModelContracts(legacyVision, legacyText, legacyDecoder)
	if err == nil {
		t.Fatal("legacy sam3 graph must be rejected by contract preflight")
	}
	if !strings.Contains(err.Error(), "vision encoder model contract mismatch") {
		t.Fatalf("error=%q want vision encoder contract mismatch", err)
	}
}
