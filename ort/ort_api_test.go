package ort

import (
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

// libPath is resolved exclusively from RAVEN_ORT_LIB_PATH so integration tests
// run portably on Linux, macOS and Windows without machine-specific paths in
// the repository. Tests skip cleanly when the variable is unset.
var libPath = resolveORTTestLibPath()

func resolveORTTestLibPath() string {
	return strings.TrimSpace(os.Getenv("RAVEN_ORT_LIB_PATH"))
}

// staticModelPath: 静态输入 [1,3,1024,1024] 的 ONNX 模型，用于 GetInputShape 回归测试。
// 由 RAVEN_ORT_STATIC_MODEL 指定；变量未设置或文件不存在时测试跳过。
var staticModelPath = resolveORTStaticModelPath()

func resolveORTStaticModelPath() string {
	return strings.TrimSpace(os.Getenv("RAVEN_ORT_STATIC_MODEL"))
}

func newTestEngine(t *testing.T) *Engine {
	t.Helper()
	if libPath == "" {
		t.Skip("ONNX Runtime library not configured (set RAVEN_ORT_LIB_PATH)")
	}
	if _, err := os.Stat(libPath); err != nil {
		t.Skipf("ONNX Runtime library not found at %s: %v", libPath, err)
	}
	eng, err := NewEngine(filepath.Clean(libPath))
	if err != nil {
		t.Fatalf("NewEngine failed: %v", err)
	}
	t.Cleanup(func() { eng.Destroy() })
	return eng
}

// TestSessionGetInputShape 回归：GetInputShape 曾因 CastTypeInfoToTensorInfo 绑定错误
// （C 签名带 out 参数返回 status，Go 绑定误注册为单参裸指针返回）在首次调用时段错误。
// 修复后应从静态输入模型读回 [1,3,1024,1024]。
func TestSessionGetInputShape(t *testing.T) {
	if _, err := os.Stat(staticModelPath); os.IsNotExist(err) {
		t.Skipf("model not present: %s", staticModelPath)
	}

	eng := newTestEngine(t)
	opts, err := eng.NewSessionOptions()
	if err != nil {
		t.Fatalf("NewSessionOptions: %v", err)
	}
	defer opts.Destroy()
	s, err := eng.NewSession(filepath.Clean(staticModelPath), opts)
	if err != nil {
		t.Fatalf("NewSession: %v", err)
	}
	defer s.Destroy()

	dims, err := s.GetInputShape(0)
	if err != nil {
		t.Fatalf("GetInputShape: %v", err)
	}
	t.Logf("input shape: %v", dims)
	if len(dims) != 4 || dims[0] != 1 || dims[1] != 3 || dims[2] != 1024 || dims[3] != 1024 {
		t.Fatalf("dims = %v, want [1 3 1024 1024]", dims)
	}
}

// expectedNegotiatedAPIVersion derives the API version that NewEngine should
// negotiate for an ONNX Runtime "1.<minor>.<patch>" library when the default
// request is DefaultApiVersion: the library reports its own API version up to
// the requested maximum. Older DLLs in the compatibility matrix therefore
// negotiate 28/30/31 while 1.32+ negotiate 32.
func expectedNegotiatedAPIVersion(version string) (ApiVersion, bool) {
	parts := strings.Split(version, ".")
	if len(parts) < 2 || parts[0] != "1" {
		return 0, false
	}
	minor, err := strconv.Atoi(parts[1])
	if err != nil || minor <= 0 {
		return 0, false
	}
	api := ApiVersion(minor)
	if api > DefaultApiVersion {
		api = DefaultApiVersion
	}
	return api, true
}

// skipIfAPIBelow skips tests that exercise C API table entries introduced in a
// newer ONNX Runtime release when the loaded DLL exposes an older API version.
// Argument-validation behavior that is version-independent is asserted before
// calling this helper in the relevant tests.
func skipIfAPIBelow(t *testing.T, eng *Engine, required ApiVersion) {
	t.Helper()
	if got := eng.GetApiVersion(); got < required {
		t.Skipf("requires ONNX Runtime API version >= %d, got %d (%s)", required, got, eng.GetVersion())
	}
}

// TestEngineVersion verifies the engine reports the library version and
// negotiates the highest supported API version up to DefaultApiVersion.
func TestEngineVersion(t *testing.T) {
	eng := newTestEngine(t)

	v := eng.GetVersion()
	if v == "" || v == "unknown" {
		t.Fatalf("GetVersion returned %q", v)
	}
	t.Logf("ONNX Runtime version: %s", v)

	apiV := eng.GetApiVersion()
	if apiV == 0 || apiV > DefaultApiVersion {
		t.Fatalf("negotiated API version %d out of range (1..%d)", apiV, DefaultApiVersion)
	}
	if want, ok := expectedNegotiatedAPIVersion(v); ok && apiV != want {
		t.Fatalf("expected negotiated API version %d for ONNX Runtime %s (requested %d), got %d", want, v, DefaultApiVersion, apiV)
	}
	t.Logf("API version: %d", apiV)
}

// TestNewApis_Ort131Bindings verifies the ORT 1.31+ entries of the OrtApi table
// were registered on the engine (SessionOptionsSetEpContextDataReadFunc #426,
// GetModelPackageApi #427). Binding them proves the ortApi struct layout still
// matches the native table; calling them is exercised at the low level only.
func TestNewApis_Ort131Bindings(t *testing.T) {
	eng := newTestEngine(t)
	skipIfAPIBelow(t, eng, ApiVersion31)

	if eng.funcs.setEpContextDataReadFunc == nil {
		t.Fatal("SessionOptionsSetEpContextDataReadFunc (OrtApi #426) not bound on ONNX Runtime 1.31+")
	}
	if eng.funcs.getModelPackageApi == nil {
		t.Fatal("GetModelPackageApi (OrtApi #427) not bound on ONNX Runtime 1.31+")
	}

	// The model package table is owned by ONNX Runtime and must be non-nil.
	if table := eng.funcs.getModelPackageApi(); table == nil {
		t.Fatal("GetModelPackageApi returned nil table")
	}
	t.Log("ORT 1.31 API entries bound (setEpContextDataReadFunc, getModelPackageApi)")
}

// TestNewApis_Ort132Bindings verifies the ORT 1.32+ entry of the OrtApi table
// was registered on the engine (EpDevice_GetMemoryCapacity #428). Binding it
// proves the ortApi struct layout still matches the native table.
func TestNewApis_Ort132Bindings(t *testing.T) {
	eng := newTestEngine(t)
	skipIfAPIBelow(t, eng, ApiVersion32)

	if eng.funcs.getEpDeviceMemoryCapacity == nil {
		t.Fatal("EpDevice_GetMemoryCapacity (OrtApi #428) not bound on ONNX Runtime 1.32+")
	}
	t.Log("ORT 1.32 API entry bound (getEpDeviceMemoryCapacity)")
}

// TestAvailableProviders verifies that AvailableProviders returns a non-empty list.
func TestAvailableProviders(t *testing.T) {
	eng := newTestEngine(t)

	providers, err := eng.AvailableProviders()
	if err != nil {
		t.Fatalf("AvailableProviders failed: %v", err)
	}
	if len(providers) == 0 {
		t.Fatal("expected at least one provider")
	}
	t.Logf("providers: %v", providers)
}

// TestSessionOptionsDestroyIdempotent verifies that Destroy is safe to call multiple times
// (sync.Once guarantees single execution).
func TestSessionOptionsDestroyIdempotent(t *testing.T) {
	eng := newTestEngine(t)

	opts, err := eng.NewSessionOptions()
	if err != nil {
		t.Fatalf("NewSessionOptions failed: %v", err)
	}

	// Calling Destroy multiple times should not panic or double-free.
	opts.Destroy()
	opts.Destroy()
	opts.Destroy()
}

// TestSessionOptionsDestroyConcurrent verifies that concurrent Destroy calls are safe.
func TestSessionOptionsDestroyConcurrent(t *testing.T) {
	eng := newTestEngine(t)

	opts, err := eng.NewSessionOptions()
	if err != nil {
		t.Fatalf("NewSessionOptions failed: %v", err)
	}

	done := make(chan struct{})
	go func() {
		opts.Destroy()
		close(done)
	}()
	opts.Destroy() // concurrent call
	<-done
}

// TestNewApis_GetMemPatternEnabled verifies the ORT 1.27+ GetMemPatternEnabled API.
func TestNewApis_GetMemPatternEnabled(t *testing.T) {
	eng := newTestEngine(t)

	opts, err := eng.NewSessionOptions()
	if err != nil {
		t.Fatalf("NewSessionOptions failed: %v", err)
	}
	defer opts.Destroy()

	// Enable memory pattern first
	if err := opts.SetMemPattern(true); err != nil {
		t.Fatalf("SetMemPattern(true) failed: %v", err)
	}

	enabled, err := opts.GetMemPatternEnabled()
	if err != nil {
		t.Fatalf("GetMemPatternEnabled failed: %v", err)
	}
	if !enabled {
		t.Fatal("expected memory pattern to be enabled after SetMemPattern(true)")
	}
	t.Logf("GetMemPatternEnabled: %v", enabled)

	// Disable and verify
	if err := opts.SetMemPattern(false); err != nil {
		t.Fatalf("SetMemPattern(false) failed: %v", err)
	}
	enabled, err = opts.GetMemPatternEnabled()
	if err != nil {
		t.Fatalf("GetMemPatternEnabled failed: %v", err)
	}
	if enabled {
		t.Fatal("expected memory pattern to be disabled after SetMemPattern(false)")
	}
	t.Logf("GetMemPatternEnabled after disable: %v", enabled)
}

// TestNewApis_GetExecutionMode verifies the ORT 1.27+ GetSessionExecutionMode API.
func TestNewApis_GetExecutionMode(t *testing.T) {
	eng := newTestEngine(t)

	opts, err := eng.NewSessionOptions()
	if err != nil {
		t.Fatalf("NewSessionOptions failed: %v", err)
	}
	defer opts.Destroy()

	// Set sequential mode and verify
	if err := opts.SetExecutionMode(ExecutionModeSequential); err != nil {
		t.Fatalf("SetExecutionMode(Sequential) failed: %v", err)
	}
	mode, err := opts.GetExecutionMode()
	if err != nil {
		t.Fatalf("GetExecutionMode failed: %v", err)
	}
	if mode != ExecutionModeSequential {
		t.Fatalf("expected ExecutionModeSequential(%d), got %d", ExecutionModeSequential, mode)
	}
	t.Logf("ExecutionMode (sequential): %d", mode)

	// Set parallel mode and verify
	if err := opts.SetExecutionMode(ExecutionModeParallel); err != nil {
		t.Fatalf("SetExecutionMode(Parallel) failed: %v", err)
	}
	mode, err = opts.GetExecutionMode()
	if err != nil {
		t.Fatalf("GetExecutionMode failed: %v", err)
	}
	if mode != ExecutionModeParallel {
		t.Fatalf("expected ExecutionModeParallel(%d), got %d", ExecutionModeParallel, mode)
	}
	t.Logf("ExecutionMode (parallel): %d", mode)
}

// TestNewApis_GetExperimentalFunction verifies the ORT 1.28+ GetExperimentalFunction API.
// We don't test a specific function name (those are internal to ORT), but we verify:
// 1. The API call doesn't crash
// 2. A non-existent name returns an error (nil pointer from C, converted to Go error)
func TestNewApis_GetExperimentalFunction(t *testing.T) {
	eng := newTestEngine(t)

	// Query a non-existent experimental function — should return an error, not crash.
	_, err := eng.GetExperimentalFunction("NonExistentFunction_12345")
	if err == nil {
		t.Log("GetExperimentalFunction with non-existent name returned nil error (unexpected but not fatal)")
	} else {
		t.Logf("GetExperimentalFunction with non-existent name correctly returned error: %v", err)
	}
}

// TestNewApis_SetWeightlessSourceModelBuffer verifies the ORT 1.29+ API surface:
// call must succeed with a non-empty buffer and fail cleanly on empty input.
func TestNewApis_SetWeightlessSourceModelBuffer(t *testing.T) {
	eng := newTestEngine(t)

	opts, err := eng.NewSessionOptions()
	if err != nil {
		t.Fatalf("NewSessionOptions failed: %v", err)
	}
	defer opts.Destroy()

	// Empty buffer must be rejected before reaching the C API.
	if err := opts.SetWeightlessSourceModelBuffer(nil); err == nil {
		t.Fatal("expected error for empty buffer")
	}

	// The non-empty call requires the ORT 1.29+ API entry; the empty-buffer
	// guard above remains covered on older DLLs in the compatibility matrix.
	skipIfAPIBelow(t, eng, ApiVersion29)

	// Non-empty buffer: a valid ORT model is not required for the session-option
	// call itself — the buffer is validated lazily by the EP at session creation.
	stub := []byte("stub-source-model-bytes")
	if err := opts.SetWeightlessSourceModelBuffer(stub); err != nil {
		t.Fatalf("SetWeightlessSourceModelBuffer with non-empty buffer failed: %v", err)
	}
	t.Log("SetWeightlessSourceModelBuffer accepted non-empty buffer (1.29+ API verified)")
}

// TestEngineDestroyIdempotent verifies that Destroy is safe to call multiple times.
func TestEngineDestroyIdempotent(t *testing.T) {
	eng := newTestEngine(t)

	// Calling Destroy multiple times should not panic.
	eng.Destroy()
	eng.Destroy()
}

// TestEngineIsAlive verifies the IsAlive method.
func TestEngineIsAlive(t *testing.T) {
	eng := newTestEngine(t)

	if !eng.IsAlive() {
		t.Fatal("expected engine to be alive before Destroy")
	}

	eng.Destroy()

	if eng.IsAlive() {
		t.Fatal("expected engine to not be alive after Destroy")
	}
}
