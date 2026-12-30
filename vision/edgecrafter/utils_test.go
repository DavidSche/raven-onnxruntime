package edgecrafter

import (
	"image"
	"os"
	"path/filepath"
	"testing"

	"github.com/DavidSche/raven-onnxruntime/vision"
)

func pbModelWithInputDim(dim int64) []byte {
	appendDim := func(v uint64) []byte {
		msg := []byte{0x08}
		for v >= 0x80 {
			msg = append(msg, byte(v)|0x80)
			v >>= 7
		}
		msg = append(msg, byte(v))
		return append([]byte{0x0a, byte(len(msg))}, msg...)
	}
	var shape []byte
	for _, d := range []uint64{1, 3, uint64(dim), uint64(dim)} {
		shape = append(shape, appendDim(d)...)
	}
	tensor := append([]byte{0x12, byte(len(shape))}, shape...)
	typ := append([]byte{0x0a, byte(len(tensor))}, tensor...)
	vi := append([]byte{0x12, byte(len(typ))}, typ...)
	vi = append(vi, 0x0a, 0x05)
	vi = append(vi, []byte("input")...)
	graph := append([]byte{0x5a, byte(len(vi))}, vi...)
	out := []byte{0x3a, byte(len(graph))}
	return append(out, graph...)
}

func writeModel(t *testing.T, dim int64) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "ecdet-s.onnx")
	if err := os.WriteFile(path, pbModelWithInputDim(dim), 0o644); err != nil {
		t.Fatalf("write model: %v", err)
	}
	return path
}

func TestDetectInputSizeAndDynamicBatch(t *testing.T) {
	if got, dynamic := detectInputSizeAndDynamicBatch("weights/ecdet-s.onnx"); got != 640 || dynamic {
		t.Fatalf("name match got (%d,%v) want (640,false)", got, dynamic)
	}
	path := writeModel(t, 512)
	if got, dynamic, err := parseOnnxInputSizeAndDynamicBatch(path); err != nil || got != 512 || dynamic {
		t.Fatalf("parse got (%d,%v,%v) want (512,false,nil)", got, dynamic, err)
	}
	if _, _, err := parseOnnxInputSizeAndDynamicBatch(filepath.Join(t.TempDir(), "missing.onnx")); err == nil {
		t.Fatal("missing model must return error")
	}
}

func TestPreprocessWrapperErrors(t *testing.T) {
	cfg := vision.DefaultPreprocessConfig()
	if _, _, err := preprocess(nil, 640, nil, cfg); err == nil || err.Error() != "input image is nil" {
		t.Fatalf("preprocess(nil) error=%v", err)
	}
	if data, params, err := preprocessBatch(nil, 640, nil, cfg); err != nil || data != nil || params != nil {
		t.Fatalf("empty batch got (%v,%v,%v) want nil,nil,nil", data, params, err)
	}
	img := image.NewRGBA(image.Rect(0, 0, 4, 4))
	if _, _, err := preprocessBatch([]image.Image{img, nil}, 640, nil, cfg); err == nil || err.Error() != "input image at index 1 is nil" {
		t.Fatalf("nil batch image error=%v", err)
	}
}
