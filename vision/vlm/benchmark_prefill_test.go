package vlm

import (
	"context"
	"errors"
	"strings"
	"testing"
)

func TestBenchmarkPrefillDiagnosticsNilEngine(t *testing.T) {
	var e *Engine
	_, err := e.BenchmarkPrefillDiagnostics(context.Background(), nil, Request{Prompt: "hi"}, nil, nil)
	if err == nil || !strings.Contains(err.Error(), "engine is not initialized") {
		t.Fatalf("nil engine error = %v, want not initialized", err)
	}
}

func TestBenchmarkPrefillDiagnosticsDestroyedEngine(t *testing.T) {
	e := &Engine{destroyed: true}
	_, err := e.BenchmarkPrefillDiagnostics(context.Background(), nil, Request{Prompt: "hi"}, nil, nil)
	if !errors.Is(err, ErrEngineDestroyed) {
		t.Fatalf("destroyed engine error = %v, want ErrEngineDestroyed", err)
	}
}

func TestBenchmarkPrefillDiagnosticsNilContext(t *testing.T) {
	e := &Engine{}
	_, err := e.BenchmarkPrefillDiagnostics(nilContextForTest(), nil, Request{Prompt: "hi"}, nil, nil)
	if err == nil || !strings.Contains(err.Error(), "nil context") {
		t.Fatalf("nil context error = %v, want nil context", err)
	}
}

func TestBenchmarkPrefillDiagnosticsUninitializedEngine(t *testing.T) {
	e := &Engine{}
	_, err := e.BenchmarkPrefillDiagnostics(context.Background(), nil, Request{Prompt: "hi"}, nil, nil)
	if err == nil || !strings.Contains(err.Error(), "engine is not initialized") {
		t.Fatalf("uninitialized engine error = %v, want not initialized", err)
	}
}
