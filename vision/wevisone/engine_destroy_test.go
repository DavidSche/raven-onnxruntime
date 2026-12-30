package wevisone

import (
	"testing"

	"github.com/DavidSche/raven-onnxruntime/vision/vlm"
)

func TestEngineDestroyNilSafe(t *testing.T) {
	var nilEng *Engine
	if err := nilEng.Destroy(); err != nil {
		t.Fatalf("nil *Engine Destroy error=%v", err)
	}
	wrappedNil := &Engine{}
	if err := wrappedNil.Destroy(); err != nil {
		t.Fatalf("Engine with nil embedded engine Destroy error=%v", err)
	}
	empty := &Engine{Engine: &vlm.Engine{}}
	if err := empty.Destroy(); err != nil {
		t.Fatalf("empty Engine Destroy error=%v", err)
	}
	if err := empty.Destroy(); err != nil {
		t.Fatalf("second Destroy must be idempotent: %v", err)
	}
}
