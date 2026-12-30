package sam2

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

func TestResolveSubModelPathsFallbackAndPreference(t *testing.T) {
	t.Run("exported_fallback_names", func(t *testing.T) {
		dir := t.TempDir()
		wantEncoder := writeTestFile(t, dir, "vision_encoder.onnx")
		wantDecoder := writeTestFile(t, dir, "prompt_encoder_mask_decoder.onnx")
		cfg := Config{ModelPath: dir}
		encoder, decoder, err := cfg.resolveSubModelPaths()
		if err != nil {
			t.Fatalf("resolveSubModelPaths: %v", err)
		}
		if encoder != wantEncoder || decoder != wantDecoder {
			t.Fatalf("got (%q,%q) want (%q,%q)", encoder, decoder, wantEncoder, wantDecoder)
		}
	})

	t.Run("sam2_names_take_precedence", func(t *testing.T) {
		dir := t.TempDir()
		wantEncoder := writeTestFile(t, dir, "sam2_image_encoder.onnx")
		wantDecoder := writeTestFile(t, dir, "sam2_mask_decoder.onnx")
		writeTestFile(t, dir, "vision_encoder.onnx")
		writeTestFile(t, dir, "prompt_encoder_mask_decoder.onnx")
		cfg := Config{ModelPath: dir}
		encoder, decoder, err := cfg.resolveSubModelPaths()
		if err != nil {
			t.Fatalf("resolveSubModelPaths: %v", err)
		}
		if encoder != wantEncoder || decoder != wantDecoder {
			t.Fatalf("got (%q,%q) want (%q,%q)", encoder, decoder, wantEncoder, wantDecoder)
		}
	})

	t.Run("missing_files_report_candidates", func(t *testing.T) {
		cfg := Config{ModelPath: t.TempDir()}
		_, _, err := cfg.resolveSubModelPaths()
		if err == nil {
			t.Fatal("expected missing model error")
		}
		if !strings.Contains(err.Error(), "candidate files") {
			t.Fatalf("error %q does not mention candidate files", err)
		}
	})
}

func TestValidateModelContractsShippedSam2(t *testing.T) {
	dir := filepath.Join(modelpath.ModelsRoot(), "sam2")
	if _, err := os.Stat(filepath.Join(dir, "vision_encoder.onnx")); err != nil {
		t.Skip("shipped sam2 model assets unavailable")
	}
	cfg := Config{ModelPath: dir}
	encoder, decoder, err := cfg.resolveSubModelPaths()
	if err != nil {
		t.Fatalf("resolveSubModelPaths: %v", err)
	}
	if err := validateModelContracts(encoder, decoder); err != nil {
		t.Fatalf("validateModelContracts: %v", err)
	}
}
