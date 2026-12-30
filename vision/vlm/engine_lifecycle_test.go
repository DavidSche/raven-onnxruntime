package vlm

import (
	"context"
	"errors"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"testing"
	"time"
)

func TestEngineDestroyLifecycle(t *testing.T) {
	// Destroy is safe on a nil receiver.
	var nilEngine *Engine
	if err := nilEngine.Destroy(); err != nil {
		t.Fatalf("nil Destroy: %v", err)
	}

	e := &Engine{info: ExecutionInfo{Provider: "cpu", Policy: ExecutionCPUOnly}}

	// Destroy must wait for an in-flight Generate (opMu held) before marking
	// the engine destroyed and releasing sessions.
	e.opMu.Lock()
	started := make(chan struct{})
	done := make(chan error, 1)
	go func() {
		close(started)
		done <- e.Destroy()
	}()
	<-started
	select {
	case err := <-done:
		t.Fatalf("Destroy returned while Generate lock was held: %v", err)
	case <-time.After(30 * time.Millisecond):
	}
	e.opMu.Unlock()
	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("Destroy: %v", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("Destroy did not return after Generate lock was released")
	}

	// Destroy is idempotent and safe under concurrent callers.
	var wg sync.WaitGroup
	errs := make(chan error, 16)
	for i := 0; i < 16; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			errs <- e.Destroy()
		}()
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		if err != nil {
			t.Fatalf("concurrent Destroy: %v", err)
		}
	}

	// Generate after Destroy returns the reserved error before touching any
	// session or tokenizer state.
	_, err := e.Generate(context.Background(), nil, Request{Prompt: "x"})
	if !errors.Is(err, ErrEngineDestroyed) {
		t.Fatalf("Generate after Destroy error=%v want ErrEngineDestroyed", err)
	}

	// ExecutionInfo remains readable after Destroy.
	if got := e.ExecutionInfo(); got.Provider != "cpu" || got.Policy != ExecutionCPUOnly {
		t.Fatalf("ExecutionInfo after Destroy=%+v", got)
	}
}

func TestEngineGenerateSerializesOnOpMu(t *testing.T) {
	e := &Engine{info: ExecutionInfo{Provider: "cpu", Policy: ExecutionCPUOnly}}
	e.opMu.Lock()

	const callers = 8
	errs := make(chan error, callers)
	for i := 0; i < callers; i++ {
		go func() {
			_, err := e.Generate(context.Background(), nil, Request{Prompt: "x"})
			errs <- err
		}()
	}
	// All Generate calls must block on the engine mutex while it is held. If
	// any returns early the serialization invariant is broken.
	select {
	case err := <-errs:
		t.Fatalf("Generate returned while engine opMu was held: %v", err)
	case <-time.After(50 * time.Millisecond):
	}
	e.opMu.Unlock()

	for i := 0; i < callers; i++ {
		select {
		case err := <-errs:
			if err == nil || !strings.Contains(err.Error(), "engine is not initialized") {
				t.Fatalf("Generate error=%v want engine is not initialized", err)
			}
		case <-time.After(2 * time.Second):
			t.Fatal("Generate did not return after opMu was released")
		}
	}
}

func TestRuntimeSessionsDestroyAndCloseNil(t *testing.T) {
	var nilRS *runtimeSessions
	if err := nilRS.destroy(); err != nil {
		t.Fatalf("nil destroy: %v", err)
	}
	if err := nilRS.close(nil); err != nil {
		t.Fatalf("nil close: %v", err)
	}
	rs := &runtimeSessions{}
	if err := rs.destroy(); err != nil {
		t.Fatalf("empty destroy: %v", err)
	}
	if rs.visionSess != nil || rs.embedSess != nil || rs.decoderSess != nil {
		t.Fatal("destroy did not clear session pointers")
	}
}

func TestConfigDefaultsAndValidation(t *testing.T) {
	cfg := DefaultConfig()
	if cfg.Policy != ExecutionAuto {
		t.Fatalf("default Policy=%q want %q", cfg.Policy, ExecutionAuto)
	}
	if cfg.NumThreads != 1 {
		t.Fatalf("default NumThreads=%d want 1", cfg.NumThreads)
	}
	if !cfg.DisableMemPattern {
		t.Fatal("default DisableMemPattern must be true to avoid CUDA memory-pattern OOM")
	}
	if cfg.EmbedOnGPU {
		t.Fatal("default EmbedOnGPU must be false (explicit CPU embedding placement)")
	}
	if err := cfg.Validate(); err != nil {
		t.Fatalf("DefaultConfig.Validate: %v", err)
	}
	for _, policy := range []ExecutionPolicy{"", ExecutionAuto, ExecutionRequireGPU, ExecutionCPUOnly} {
		c := cfg
		c.Policy = policy
		if err := c.Validate(); err != nil {
			t.Fatalf("Policy %q rejected: %v", policy, err)
		}
	}
	bad := cfg
	bad.Policy = "gpu_maybe"
	if err := bad.Validate(); err == nil || !strings.Contains(err.Error(), "unknown execution policy") {
		t.Fatalf("unknown policy error=%v", err)
	}
	bad = cfg
	bad.NumThreads = -1
	if err := bad.Validate(); err == nil || !strings.Contains(err.Error(), "NumThreads must be >= 0") {
		t.Fatalf("negative threads error=%v", err)
	}
}

func TestResolveModelDirAndCUDAProviderLib(t *testing.T) {
	t.Setenv("RAVEN_VLM_MODEL_DIR", "")
	if _, err := (Config{}).resolveModelDir(); err == nil || !strings.Contains(err.Error(), "ModelDir is empty") {
		t.Fatalf("empty ModelDir error=%v", err)
	}
	dir := t.TempDir()
	t.Setenv("RAVEN_VLM_MODEL_DIR", dir)
	got, err := (Config{}).resolveModelDir()
	if err != nil {
		t.Fatalf("resolve from env: %v", err)
	}
	wantAbs, err := filepath.Abs(dir)
	if err != nil {
		t.Fatal(err)
	}
	if got != wantAbs {
		t.Fatalf("resolved ModelDir=%q want %q", got, wantAbs)
	}
	explicit := filepath.Join(dir, "m")
	got, err = (Config{ModelDir: explicit}).resolveModelDir()
	if err != nil {
		t.Fatalf("resolve explicit: %v", err)
	}
	wantAbs, _ = filepath.Abs(explicit)
	if got != wantAbs {
		t.Fatalf("explicit ModelDir=%q want %q", got, wantAbs)
	}

	c := Config{OnnxRuntimeLibPath: filepath.Join("some", "lib", "onnxruntime.dll")}
	if _, err := (Config{}).resolveCUDAProviderLib(); err == nil || !strings.Contains(err.Error(), "OnnxRuntimeLibPath is empty") {
		t.Fatalf("empty ORT lib error=%v", err)
	}
	explicitCUDA := filepath.Join("explicit", "cuda.dll")
	if got, err := (Config{CUDAProviderLibPath: explicitCUDA, OnnxRuntimeLibPath: c.OnnxRuntimeLibPath}).resolveCUDAProviderLib(); err != nil || got != explicitCUDA {
		t.Fatalf("explicit CUDA provider lib=%q err=%v", got, err)
	}
	gotCUDA, err := c.resolveCUDAProviderLib()
	if runtime.GOOS == "windows" || runtime.GOOS == "linux" {
		if err != nil {
			t.Fatalf("derive CUDA provider lib: %v", err)
		}
		wantName := "onnxruntime_providers_cuda.dll"
		if runtime.GOOS == "linux" {
			wantName = "libonnxruntime_providers_cuda.so"
		}
		if filepath.Base(gotCUDA) != wantName {
			t.Fatalf("derived CUDA provider lib=%q want basename %q", gotCUDA, wantName)
		}
	} else if err == nil || !strings.Contains(err.Error(), "unsupported") {
		t.Fatalf("unsupported GOOS %s error=%v", runtime.GOOS, err)
	}
}

func TestBorrowSharedORTEngineRequiresLibraryPath(t *testing.T) {
	if _, err := borrowSharedORTEngine(Config{}); err == nil || !strings.Contains(err.Error(), "OnnxRuntimeLibPath must not be empty") {
		t.Fatalf("empty ORT path error=%v", err)
	}
}
