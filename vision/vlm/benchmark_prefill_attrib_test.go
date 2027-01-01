package vlm

import (
	"context"
	"errors"
	"strings"
	"testing"
)

func TestBenchmarkPrefillAttributionNilEngine(t *testing.T) {
	var e *Engine
	_, err := e.BenchmarkPrefillAttribution(context.Background(), nil, Request{Prompt: "hi"}, PrefillAttributionOptions{})
	if err == nil || !strings.Contains(err.Error(), "engine is not initialized") {
		t.Fatalf("nil engine error = %v, want not initialized", err)
	}
}

func TestBenchmarkPrefillAttributionDestroyedEngine(t *testing.T) {
	e := &Engine{destroyed: true}
	_, err := e.BenchmarkPrefillAttribution(context.Background(), nil, Request{Prompt: "hi"}, PrefillAttributionOptions{})
	if !errors.Is(err, ErrEngineDestroyed) {
		t.Fatalf("destroyed engine error = %v, want ErrEngineDestroyed", err)
	}
}

func TestBenchmarkPrefillAttributionNilContext(t *testing.T) {
	e := &Engine{}
	_, err := e.BenchmarkPrefillAttribution(nilContextForTest(), nil, Request{Prompt: "hi"}, PrefillAttributionOptions{})
	if err == nil || !strings.Contains(err.Error(), "nil context") {
		t.Fatalf("nil context error = %v, want nil context", err)
	}
}

func TestBenchmarkPrefillAttributionUninitializedEngine(t *testing.T) {
	e := &Engine{}
	_, err := e.BenchmarkPrefillAttribution(context.Background(), nil, Request{Prompt: "hi"}, PrefillAttributionOptions{})
	if err == nil || !strings.Contains(err.Error(), "engine is not initialized") {
		t.Fatalf("uninitialized engine error = %v, want not initialized", err)
	}
}
