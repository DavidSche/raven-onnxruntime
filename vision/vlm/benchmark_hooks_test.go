package vlm

import (
	"testing"
	"time"
)

func TestBenchmarkHooksSetAndClear(t *testing.T) {
	var nilEngine *Engine
	nilEngine.SetBenchmarkProfilePrefix("ignored")
	nilEngine.SetBenchmarkPrefillChunkRunObserver(func(int, int) {})
	nilEngine.SetBenchmarkPrefillChunkDoneObserver(func(int, int, time.Duration) {})

	e := &Engine{}
	e.SetBenchmarkProfilePrefix("C:/tmp/profile")
	if e.profilePrefix != "C:/tmp/profile" {
		t.Fatalf("profilePrefix=%q", e.profilePrefix)
	}
	runCalled := false
	e.SetBenchmarkPrefillChunkRunObserver(func(start, end int) {
		if start != 1 || end != 3 {
			t.Fatalf("run observer range=%d..%d", start, end)
		}
		runCalled = true
	})
	doneElapsed := time.Duration(0)
	e.SetBenchmarkPrefillChunkDoneObserver(func(start, end int, elapsed time.Duration) {
		if start != 1 || end != 3 {
			t.Fatalf("done observer range=%d..%d", start, end)
		}
		doneElapsed = elapsed
	})
	if e.prefillChunkRunObserver == nil || e.prefillChunkDoneObserver == nil {
		t.Fatal("observers not installed")
	}
	e.prefillChunkRunObserver(1, 3)
	e.prefillChunkDoneObserver(1, 3, 7*time.Millisecond)
	if !runCalled || doneElapsed != 7*time.Millisecond {
		t.Fatalf("observers not invoked: run=%v elapsed=%v", runCalled, doneElapsed)
	}
	e.SetBenchmarkProfilePrefix("")
	e.SetBenchmarkPrefillChunkRunObserver(nil)
	e.SetBenchmarkPrefillChunkDoneObserver(nil)
	if e.profilePrefix != "" || e.prefillChunkRunObserver != nil || e.prefillChunkDoneObserver != nil {
		t.Fatal("hooks not cleared")
	}
}
