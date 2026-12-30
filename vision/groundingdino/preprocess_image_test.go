package groundingdino

import (
	"image"
	"image/color"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	ort "github.com/DavidSche/raven-onnxruntime/ort"
	"github.com/DavidSche/raven-onnxruntime/vision"
)

func newTinyTestSession(t *testing.T) *ort.Session {
	t.Helper()
	lib := strings.TrimSpace(os.Getenv("RAVEN_ORT_LIB_PATH"))
	if lib == "" {
		t.Skip("ONNX Runtime library not configured (set RAVEN_ORT_LIB_PATH)")
	}
	if _, err := os.Stat(lib); err != nil {
		t.Skipf("ONNX Runtime library not found at %s: %v", lib, err)
	}
	modelPath, err := filepath.Abs(filepath.Join("..", "..", "ort", "testdata", "tiny_add.onnx"))
	if err != nil {
		t.Fatalf("resolve tiny fixture: %v", err)
	}
	eng, err := ort.NewEngine(lib)
	if err != nil {
		t.Fatalf("NewEngine: %v", err)
	}
	t.Cleanup(eng.Destroy)
	opts, err := eng.NewSessionOptions()
	if err != nil {
		t.Fatalf("NewSessionOptions: %v", err)
	}
	t.Cleanup(opts.Destroy)
	sess, err := eng.NewSession(modelPath, opts)
	if err != nil {
		t.Fatalf("NewSession: %v", err)
	}
	t.Cleanup(sess.Destroy)
	return sess
}

func TestPreprocessImageSharedWrapper(t *testing.T) {
	sess := newTinyTestSession(t)
	img := image.NewRGBA(image.Rect(0, 0, 13, 7))
	for y := 0; y < 7; y++ {
		for x := 0; x < 13; x++ {
			img.SetRGBA(x, y, color.RGBA{R: uint8(x*17 + y), G: uint8(y*31 + x), B: uint8(x*7 + y*5), A: 255})
		}
	}
	cfg := vision.DefaultImageNetPreprocessConfig()
	tensor, params, err := preprocessImage(sess, img, 8, cfg)
	if err != nil {
		t.Fatalf("preprocessImage: %v", err)
	}
	defer tensor.Destroy()
	shape, err := tensor.GetShape()
	if err != nil {
		t.Fatalf("GetShape: %v", err)
	}
	wantShape := []int64{1, 3, 8, 8}
	if !reflect.DeepEqual(shape, wantShape) {
		t.Fatalf("shape=%v want %v", shape, wantShape)
	}
	if params.OrigW != 13 || params.OrigH != 7 {
		t.Fatalf("params=(%d,%d) want (13,7)", params.OrigW, params.OrigH)
	}
	data, err := ort.GetTensorData[float32](tensor)
	if err != nil {
		t.Fatalf("GetTensorData: %v", err)
	}
	want, _, _, err := vision.PreprocessSquare(img, 8, cfg, vision.SquareResizeInterpolation)
	if err != nil {
		t.Fatalf("PreprocessSquare: %v", err)
	}
	if !reflect.DeepEqual(data, want) {
		t.Fatalf("tensor data differs from shared PreprocessSquare output")
	}
	if _, _, err := preprocessImage(sess, nil, 8, cfg); err == nil || !strings.Contains(err.Error(), "input image is nil") {
		t.Fatalf("nil image err=%v", err)
	}
	if _, _, err := preprocessImage(sess, img, 0, cfg); err == nil || !strings.Contains(err.Error(), "invalid input size") {
		t.Fatalf("invalid size err=%v", err)
	}
}
