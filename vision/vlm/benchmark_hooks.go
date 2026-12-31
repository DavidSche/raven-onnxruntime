package vlm

import "time"

// SetBenchmarkProfilePrefix enables per-run ONNX Runtime profiling with the
// given filename prefix for every subsequent session/decoder run. It exposes
// the existing benchmark/test-only profilePrefix hook to external benchmark
// tools; production callers should leave it empty (the default). Empty
// disables profiling. It must not be called concurrently with Generate.
func (e *Engine) SetBenchmarkProfilePrefix(prefix string) {
	if e == nil {
		return
	}
	e.profilePrefix = prefix
}

// SetBenchmarkPrefillChunkRunObserver installs a callback invoked after each
// prefill chunk's embedding run and before its decoder run. The callback is a
// benchmark/test-only hook and does not change inference behavior. Passing nil
// clears it. It must not be called concurrently with Generate.
func (e *Engine) SetBenchmarkPrefillChunkRunObserver(fn func(start, end int)) {
	if e == nil {
		return
	}
	e.prefillChunkRunObserver = fn
}

// SetBenchmarkPrefillChunkDoneObserver installs a callback invoked after each
// prefill chunk's decoder run with the chunk token range and the decoder run
// duration. The callback is a benchmark/test-only hook and does not change
// inference behavior. Passing nil clears it. It must not be called concurrently
// with Generate.
func (e *Engine) SetBenchmarkPrefillChunkDoneObserver(fn func(start, end int, elapsed time.Duration)) {
	if e == nil {
		return
	}
	e.prefillChunkDoneObserver = fn
}
