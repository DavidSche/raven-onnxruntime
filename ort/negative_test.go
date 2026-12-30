package ort

import (
	"strings"
	"testing"
	"unsafe"
)

// TestNewTensorWithTypeRejectsMismatchedInputs covers pure-Go validation that
// runs before ORT is touched. These negative cases must return errors instead
// of panicking or passing the wrong memory layout to the C API.
func TestNewTensorWithTypeRejectsMismatchedInputs(t *testing.T) {
	e := &Engine{}
	cases := []struct {
		name  string
		dtype TensorElementDataType
		data  any
	}{
		{"float32-wrong-go-type", TensorElementDataTypeFloat, []float64{1}},
		{"float16-wrong-go-type", TensorElementDataTypeFloat16, []float32{1}},
		{"bfloat16-wrong-go-type", TensorElementDataTypeBFloat16, []int16{1}},
		{"int64-wrong-go-type", TensorElementDataTypeInt64, []int32{1}},
		{"int32-wrong-go-type", TensorElementDataTypeInt32, []int64{1}},
		{"uint8-wrong-go-type", TensorElementDataTypeUint8, []int8{1}},
		{"int8-wrong-go-type", TensorElementDataTypeInt8, []uint8{1}},
		{"bool-wrong-go-type", TensorElementDataTypeBool, []uint8{1}},
		{"unsupported-string", TensorElementDataTypeString, []string{"x"}},
		{"unsupported-double", TensorElementDataTypeDouble, []float64{1}},
		{"unknown-dtype", TensorElementDataType(999), []float32{1}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if v, err := e.NewTensorWithType([]int64{1}, tc.dtype, tc.data); err == nil {
				if v != nil {
					v.Destroy()
				}
				t.Fatalf("expected error for dtype=%d data=%T", tc.dtype, tc.data)
			}
		})
	}
}

// TestTensorElementTypeByteSizeRejectsUnsupported verifies queried unsupported
// element types return an error rather than a silent zero byte size.
func TestTensorElementTypeByteSizeRejectsUnsupported(t *testing.T) {
	for _, dt := range []TensorElementDataType{TensorElementDataTypeString, TensorElementDataType(999)} {
		if size, err := TensorElementTypeByteSize(dt); err == nil {
			t.Fatalf("dtype=%d size=%d, want error", dt, size)
		}
	}
}

// TestDeviceTensorValidationNegatives exercises pointer/MemoryInfo validation
// paths that must be rejected before calling into ORT.
func TestDeviceTensorValidationNegatives(t *testing.T) {
	e := &Engine{envHandle: 1, funcs: &apiFuncs{}}
	validMem := &MemoryInfo{handle: 1, engine: e}
	foreign := &MemoryInfo{handle: 1, engine: &Engine{}}

	if _, err := (*Engine)(nil).NewEmptyTensorWithMemoryInfo([]int64{1}, TensorElementDataTypeFloat, validMem); err == nil {
		t.Fatal("nil engine must be rejected")
	}
	if _, err := e.NewEmptyTensorWithMemoryInfo([]int64{1}, TensorElementDataTypeFloat, nil); err == nil {
		t.Fatal("nil MemoryInfo must be rejected")
	}
	if _, err := e.NewEmptyTensorWithMemoryInfo([]int64{1}, TensorElementDataTypeFloat, foreign); err == nil {
		t.Fatal("foreign MemoryInfo must be rejected")
	}
	if _, err := e.NewEmptyTensorWithMemoryInfo([]int64{1}, TensorElementDataTypeFloat, &MemoryInfo{engine: e}); err == nil {
		t.Fatal("zero-handle MemoryInfo must be rejected")
	}

	if _, err := (*Engine)(nil).NewTensorView(validMem, []int64{1}, TensorElementDataTypeFloat, nil, 4); err == nil {
		t.Fatal("nil engine must be rejected")
	}
	if _, err := e.NewTensorView(nil, []int64{1}, TensorElementDataTypeFloat, nil, 0); err == nil {
		t.Fatal("nil MemoryInfo must be rejected")
	}
	if _, err := e.NewTensorView(foreign, []int64{1}, TensorElementDataTypeFloat, nil, 0); err == nil {
		t.Fatal("foreign MemoryInfo must be rejected")
	}
	if _, err := e.NewTensorView(validMem, nil, TensorElementDataTypeFloat, nil, 0); err == nil {
		t.Fatal("empty shape must be rejected")
	}
}

// TestCopyTensorsValidationNegatives covers argument validation that does not
// require a live ONNX Runtime environment.
func TestCopyTensorsValidationNegatives(t *testing.T) {
	e := &Engine{envHandle: 1, funcs: &apiFuncs{}}
	v := &Value{engine: e, handle: 1}

	if err := (*Engine)(nil).CopyTensors([]*Value{v}, []*Value{v}); err == nil {
		t.Fatal("nil engine must be rejected")
	}
	if err := e.CopyTensors(nil, nil); err == nil {
		t.Fatal("empty src/dst must be rejected")
	}
	if err := e.CopyTensors([]*Value{v}, nil); err == nil {
		t.Fatal("mismatched src/dst count must be rejected")
	}
	if err := e.CopyTensors([]*Value{nil}, []*Value{v}); err == nil {
		t.Fatal("nil source value must be rejected")
	}
	if err := e.CopyTensors([]*Value{v}, []*Value{nil}); err == nil {
		t.Fatal("nil destination value must be rejected")
	}
	foreign := &Value{engine: &Engine{}, handle: 1}
	if err := e.CopyTensors([]*Value{foreign}, []*Value{v}); err == nil {
		t.Fatal("foreign source value must be rejected")
	}
	if err := e.CopyTensors([]*Value{v}, []*Value{{engine: e}}); err == nil {
		t.Fatal("zero-handle destination value must be rejected")
	}
}

// TestEmptyTensorNamesRejected verifies empty input/output tensor names are
// rejected by pure validation before any ORT C API call is made.
func TestEmptyTensorNamesRejected(t *testing.T) {
	e := &Engine{envHandle: 1, funcs: &apiFuncs{}}
	v := &Value{engine: e, handle: 1}
	mem := &MemoryInfo{engine: e, handle: 1}
	b := &IoBinding{engine: e, handle: 1}

	if err := b.BindInput("", v); err == nil {
		t.Fatal("BindInput must reject empty tensor name")
	}
	if err := b.BindOutput("", v); err == nil {
		t.Fatal("BindOutput must reject empty tensor name")
	}
	if err := b.BindOutputToDevice("", mem); err == nil {
		t.Fatal("BindOutputToDevice must reject empty tensor name")
	}
	s := &Session{engine: e, handle: 1, OutputNames: []string{"output"}}
	if _, err := s.Run(map[string]*Value{"": v}); err == nil {
		t.Fatal("Session.Run must reject empty input key")
	}
}

// TestSessionRunRejectsInvalidInputValues covers nil, destroyed/zero-handle and
// foreign-engine input Values with pure validation (no ORT runtime needed).
func TestSessionRunRejectsInvalidInputValues(t *testing.T) {
	e := &Engine{envHandle: 1, funcs: &apiFuncs{}}
	other := &Engine{envHandle: 1, funcs: &apiFuncs{}}
	s := &Session{engine: e, handle: 1, OutputNames: []string{"output"}, outputNamePtrs: []unsafe.Pointer{nil}}

	cases := []struct {
		name string
		val  *Value
	}{
		{"nil-value", nil},
		{"zero-handle", &Value{engine: e}},
		{"foreign-engine", &Value{engine: other, handle: 1}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := s.Run(map[string]*Value{"input": tc.val}); err == nil {
				t.Fatalf("Session.Run must reject %s input", tc.name)
			}
		})
	}
}

// TestValueMethodsRejectNilDestroyedAndUseAfterDestroy covers null-pointer,
// zero-handle and use-after-destroy Value access without invoking ORT.
func TestValueMethodsRejectNilDestroyedAndUseAfterDestroy(t *testing.T) {
	var nilValue *Value
	if _, err := nilValue.GetShape(); err == nil {
		t.Fatal("nil Value.GetShape must be rejected")
	}
	if _, err := nilValue.GetElementCount(); err == nil {
		t.Fatal("nil Value.GetElementCount must be rejected")
	}
	if _, err := GetTensorData[float32](nilValue); err == nil {
		t.Fatal("GetTensorData(nil Value) must be rejected")
	}
	nilValue.Destroy()

	releases := 0
	e := &Engine{
		envHandle: 1,
		funcs: &apiFuncs{
			releaseValue: func(ValueHandle) { releases++ },
		},
	}
	zero := &Value{engine: e}
	if _, err := zero.GetShape(); err == nil || !strings.Contains(err.Error(), "invalid or destroyed") {
		t.Fatalf("zero-handle Value.GetShape err=%v", err)
	}
	if _, err := GetTensorData[float32](zero); err == nil || !strings.Contains(err.Error(), "invalid or destroyed") {
		t.Fatalf("zero-handle GetTensorData err=%v", err)
	}
	v := &Value{engine: e, handle: 1}
	v.Destroy()
	v.Destroy()
	if releases != 1 {
		t.Fatalf("Value.Destroy release calls=%d want 1", releases)
	}
	if _, err := v.GetShape(); err == nil || !strings.Contains(err.Error(), "invalid or destroyed") {
		t.Fatalf("destroyed Value.GetShape err=%v", err)
	}
	if _, err := v.GetElementCount(); err == nil || !strings.Contains(err.Error(), "invalid or destroyed") {
		t.Fatalf("destroyed Value.GetElementCount err=%v", err)
	}
	if _, err := GetTensorData[float32](v); err == nil || !strings.Contains(err.Error(), "invalid or destroyed") {
		t.Fatalf("destroyed GetTensorData err=%v", err)
	}
}

// TestSessionAndBindingRejectNilDestroyedAndOutOfRange covers nil/destroyed
// session objects and index validation before any ORT C API call.
func TestSessionAndBindingRejectNilDestroyedAndOutOfRange(t *testing.T) {
	var nilSession *Session
	if _, err := nilSession.Run(map[string]*Value{"x": nil}); err == nil || !strings.Contains(err.Error(), "invalid or destroyed") {
		t.Fatalf("nil Session.Run err=%v", err)
	}
	if _, err := nilSession.RunWithOptions(nil, nil); err == nil || !strings.Contains(err.Error(), "invalid or destroyed") {
		t.Fatalf("nil Session.RunWithOptions err=%v", err)
	}
	if _, err := nilSession.RunWithOutputs(nil, []string{"output"}); err == nil || !strings.Contains(err.Error(), "invalid or destroyed") {
		t.Fatalf("nil Session.RunWithOutputs err=%v", err)
	}
	if _, err := nilSession.GetInputShape(0); err == nil || !strings.Contains(err.Error(), "invalid or destroyed") {
		t.Fatalf("nil Session.GetInputShape err=%v", err)
	}
	if _, err := nilSession.GetInputElementType(0); err == nil || !strings.Contains(err.Error(), "invalid or destroyed") {
		t.Fatalf("nil Session.GetInputElementType err=%v", err)
	}

	e := &Engine{envHandle: 1, funcs: &apiFuncs{}}
	s := &Session{
		engine:      e,
		handle:      1,
		InputNames:  []string{"input"},
		OutputNames: []string{"output"},
	}
	for _, tc := range []struct {
		name string
		call func() error
	}{
		{"input-negative", func() error { _, err := s.GetInputShape(-1); return err }},
		{"input-high", func() error { _, err := s.GetInputShape(1); return err }},
		{"input-elem-negative", func() error { _, err := s.GetInputElementType(-1); return err }},
		{"output-elem-high", func() error { _, err := s.GetOutputElementType(1); return err }},
	} {
		if err := tc.call(); err == nil || !strings.Contains(err.Error(), "out of range") {
			t.Fatalf("%s err=%v want out-of-range", tc.name, err)
		}
	}
	s.handle = 0
	if _, err := s.Run(map[string]*Value{"input": nil}); err == nil || !strings.Contains(err.Error(), "invalid or destroyed") {
		t.Fatalf("destroyed Session.Run err=%v", err)
	}
	if _, err := s.GetInputShape(0); err == nil || !strings.Contains(err.Error(), "invalid or destroyed") {
		t.Fatalf("destroyed Session.GetInputShape err=%v", err)
	}

	var nilBinding *IoBinding
	if err := nilBinding.BindInput("x", nil); err == nil || !strings.Contains(err.Error(), "invalid or destroyed") {
		t.Fatalf("nil IoBinding.BindInput err=%v", err)
	}
	b := &IoBinding{engine: e, handle: 1}
	if err := b.BindInput("x", nil); err == nil || !strings.Contains(err.Error(), "invalid") {
		t.Fatalf("IoBinding.BindInput nil Value err=%v", err)
	}
	b.handle = 0
	if err := b.BindInput("x", nil); err == nil || !strings.Contains(err.Error(), "invalid or destroyed") {
		t.Fatalf("destroyed IoBinding.BindInput err=%v", err)
	}
}

// TestRunOptionsTerminateValidation verifies pure-Go nil/destroyed/unavailable
// validation for RunOptions terminate helpers before any C API call.
func TestRunOptionsTerminateValidation(t *testing.T) {
	var nilRO *RunOptions
	if err := nilRO.SetTerminate(); err == nil || !strings.Contains(err.Error(), "nil or destroyed") {
		t.Fatalf("nil RunOptions.SetTerminate err=%v", err)
	}
	if err := nilRO.UnsetTerminate(); err == nil || !strings.Contains(err.Error(), "nil or destroyed") {
		t.Fatalf("nil RunOptions.UnsetTerminate err=%v", err)
	}
	if err := nilRO.Destroy(); err != nil {
		t.Fatalf("nil RunOptions.Destroy err=%v", err)
	}

	zero := &RunOptions{engine: &Engine{funcs: &apiFuncs{}}, handle: 0}
	if err := zero.SetTerminate(); err == nil || !strings.Contains(err.Error(), "nil or destroyed") {
		t.Fatalf("zero-handle RunOptions.SetTerminate err=%v", err)
	}
	if err := zero.UnsetTerminate(); err == nil || !strings.Contains(err.Error(), "nil or destroyed") {
		t.Fatalf("zero-handle RunOptions.UnsetTerminate err=%v", err)
	}

	engUnavailable := &Engine{funcs: &apiFuncs{}}
	if _, err := engUnavailable.NewRunOptions(); err == nil || !strings.Contains(err.Error(), "unavailable") {
		t.Fatalf("NewRunOptions unavailable err=%v", err)
	}
	if _, err := (*Engine)(nil).NewRunOptions(); err == nil || !strings.Contains(err.Error(), "nil engine") {
		t.Fatalf("NewRunOptions nil engine err=%v", err)
	}

	noFunc := &RunOptions{engine: &Engine{funcs: &apiFuncs{}}, handle: 1}
	if err := noFunc.SetTerminate(); err == nil || !strings.Contains(err.Error(), "unavailable") {
		t.Fatalf("unavailable RunOptions.SetTerminate err=%v", err)
	}
	if err := noFunc.UnsetTerminate(); err == nil || !strings.Contains(err.Error(), "unavailable") {
		t.Fatalf("unavailable RunOptions.UnsetTerminate err=%v", err)
	}
	if err := noFunc.EnableProfiling("x"); err == nil || !strings.Contains(err.Error(), "unavailable") {
		t.Fatalf("unavailable RunOptions.EnableProfiling err=%v", err)
	}

	// Destroy is idempotent and safe with a fake release callback.
	releases := 0
	e := &Engine{funcs: &apiFuncs{releaseRunOptions: func(RunOptionsHandle) { releases++ }}}
	ro := &RunOptions{engine: e, handle: 42}
	_ = ro.Destroy()
	_ = ro.Destroy()
	if releases != 1 || ro.handle != 0 {
		t.Fatalf("Destroy releases=%d handle=%d want 1/0", releases, ro.handle)
	}
	if err := ro.SetTerminate(); err == nil || !strings.Contains(err.Error(), "nil or destroyed") {
		t.Fatalf("destroyed RunOptions.SetTerminate err=%v", err)
	}
}

// TestMemoryInfoValidationAndUnavailableSymbols covers pure-Go fail-closed
// checks for MemoryInfo, Value.MemoryInfo, and tensor allocation helpers.
func TestMemoryInfoValidationAndUnavailableSymbols(t *testing.T) {
	var nilMem *MemoryInfo
	nilMem.Destroy()
	if _, err := nilMem.Name(); err == nil || !strings.Contains(err.Error(), "invalid or destroyed") {
		t.Fatalf("nil MemoryInfo.Name err=%v", err)
	}
	if _, err := nilMem.ID(); err == nil || !strings.Contains(err.Error(), "invalid or destroyed") {
		t.Fatalf("nil MemoryInfo.ID err=%v", err)
	}
	if _, err := nilMem.MemType(); err == nil || !strings.Contains(err.Error(), "invalid or destroyed") {
		t.Fatalf("nil MemoryInfo.MemType err=%v", err)
	}
	if _, err := nilMem.AllocatorType(); err == nil || !strings.Contains(err.Error(), "invalid or destroyed") {
		t.Fatalf("nil MemoryInfo.AllocatorType err=%v", err)
	}
	if _, err := nilMem.DeviceType(); err == nil || !strings.Contains(err.Error(), "invalid or destroyed") {
		t.Fatalf("nil MemoryInfo.DeviceType err=%v", err)
	}

	releases := 0
	e := &Engine{envHandle: 1, funcs: &apiFuncs{releaseMemoryInfo: func(MemoryInfoHandle) { releases++ }}}
	zero := &MemoryInfo{engine: e}
	if _, err := zero.Name(); err == nil || !strings.Contains(err.Error(), "invalid or destroyed") {
		t.Fatalf("zero-handle MemoryInfo.Name err=%v", err)
	}
	borrowed := &MemoryInfo{engine: e, handle: 8}
	borrowed.Destroy()
	borrowed.Destroy()
	if borrowed.handle != 8 || releases != 0 {
		t.Fatalf("borrowed destroy handle=%d releases=%d want 8/0", borrowed.handle, releases)
	}

	owned := &MemoryInfo{engine: e, handle: 9, owned: true}
	owned.Destroy()
	owned.Destroy()
	if owned.handle != 0 || releases != 1 {
		t.Fatalf("owned destroy handle=%d releases=%d want 0/1", owned.handle, releases)
	}
	if _, err := owned.Name(); err == nil || !strings.Contains(err.Error(), "invalid or destroyed") {
		t.Fatalf("destroyed MemoryInfo.Name err=%v", err)
	}

	// Missing optional/core function pointers must fail closed, not panic.
	noFuncsEngine := &Engine{funcs: &apiFuncs{}}
	if _, err := noFuncsEngine.CreateMemoryInfo("Cpu", DeviceAllocator, 0, DefaultMemType); err == nil || !strings.Contains(err.Error(), "unavailable") {
		t.Fatalf("CreateMemoryInfo unavailable err=%v", err)
	}
	if _, err := noFuncsEngine.CreateCPUMemoryInfo(DeviceAllocator, DefaultMemType); err == nil || !strings.Contains(err.Error(), "unavailable") {
		t.Fatalf("CreateCPUMemoryInfo unavailable err=%v", err)
	}
	noFuncsMem := &MemoryInfo{engine: noFuncsEngine, handle: 1, owned: true}
	if _, err := noFuncsMem.Name(); err == nil || !strings.Contains(err.Error(), "unavailable") {
		t.Fatalf("unavailable MemoryInfo.Name err=%v", err)
	}
	if _, err := noFuncsMem.ID(); err == nil || !strings.Contains(err.Error(), "unavailable") {
		t.Fatalf("unavailable MemoryInfo.ID err=%v", err)
	}
	if _, err := noFuncsMem.MemType(); err == nil || !strings.Contains(err.Error(), "unavailable") {
		t.Fatalf("unavailable MemoryInfo.MemType err=%v", err)
	}
	if _, err := noFuncsMem.AllocatorType(); err == nil || !strings.Contains(err.Error(), "unavailable") {
		t.Fatalf("unavailable MemoryInfo.AllocatorType err=%v", err)
	}
	if _, err := noFuncsMem.DeviceType(); err == nil || !strings.Contains(err.Error(), "unavailable") {
		t.Fatalf("unavailable MemoryInfo.DeviceType err=%v", err)
	}
	noFuncsMem.Destroy()
	if noFuncsMem.handle != 0 {
		t.Fatalf("no-function owned Destroy handle=%d want 0", noFuncsMem.handle)
	}

	var nilValue *Value
	if _, err := nilValue.MemoryInfo(); err == nil || !strings.Contains(err.Error(), "invalid or destroyed") {
		t.Fatalf("nil Value.MemoryInfo err=%v", err)
	}
	fakeValue := &Value{engine: noFuncsEngine, handle: 1}
	if _, err := fakeValue.MemoryInfo(); err == nil || !strings.Contains(err.Error(), "unavailable") {
		t.Fatalf("unavailable Value.MemoryInfo err=%v", err)
	}
	fakeValue.Destroy() // missing releaseValue must be handled safely
	if fakeValue.handle != 0 {
		t.Fatalf("fake Value.Destroy handle=%d want 0", fakeValue.handle)
	}
	if _, err := fakeValue.MemoryInfo(); err == nil || !strings.Contains(err.Error(), "invalid or destroyed") {
		t.Fatalf("destroyed Value.MemoryInfo err=%v", err)
	}

	// Tensor allocation helpers must reject nil/missing engines without panicking.
	var nilEngine *Engine
	if _, err := nilEngine.NewTensor([]int64{1}, []float32{1}); err == nil || !strings.Contains(err.Error(), "nil engine") {
		t.Fatalf("nil NewTensor err=%v", err)
	}
	if _, err := nilEngine.NewTensorWithType([]int64{1}, TensorElementDataTypeFloat, []float32{1}); err == nil || !strings.Contains(err.Error(), "nil engine") {
		t.Fatalf("nil NewTensorWithType err=%v", err)
	}
	if _, err := nilEngine.NewEmptyTensor([]int64{1}, TensorElementDataTypeFloat); err == nil || !strings.Contains(err.Error(), "nil engine") {
		t.Fatalf("nil NewEmptyTensor err=%v", err)
	}
	if _, err := noFuncsEngine.NewTensor([]int64{1}, []float32{1}); err == nil || !strings.Contains(err.Error(), "unavailable") {
		t.Fatalf("unavailable NewTensor err=%v", err)
	}
	if _, err := noFuncsEngine.NewEmptyTensor([]int64{1}, TensorElementDataTypeFloat); err == nil || !strings.Contains(err.Error(), "unavailable") {
		t.Fatalf("unavailable NewEmptyTensor err=%v", err)
	}
	copyEngine := &Engine{envHandle: 1, funcs: &apiFuncs{}}
	if err := copyEngine.CopyTensors([]*Value{{engine: copyEngine, handle: 1}}, []*Value{{engine: copyEngine, handle: 2}}); err == nil || !strings.Contains(err.Error(), "1.23+") {
		t.Fatalf("unavailable CopyTensors err=%v", err)
	}
}

// TestSessionOptionsValidationAndMissingSymbols verifies SessionOptions and
// NewSession reject nil/destroyed/foreign objects and missing symbols before C.
func TestSessionOptionsValidationAndMissingSymbols(t *testing.T) {
	var nilOpts *SessionOptions
	nilOpts.Destroy()
	nilCalls := []struct {
		name string
		call func() error
	}{
		{"EnableProfiling", func() error { return nilOpts.EnableProfiling("p") }},
		{"SetIntraOpNumThreads", func() error { return nilOpts.SetIntraOpNumThreads(1) }},
		{"SetInterOpNumThreads", func() error { return nilOpts.SetInterOpNumThreads(1) }},
		{"SetExecutionMode", func() error { return nilOpts.SetExecutionMode(0) }},
		{"SetMemPattern", func() error { return nilOpts.SetMemPattern(true) }},
		{"SetGraphOptimizationLevel", func() error { return nilOpts.SetGraphOptimizationLevel(0) }},
		{"SetCpuMemArena", func() error { return nilOpts.SetCpuMemArena(true) }},
		{"SetWeightlessSourceModelBuffer", func() error { return nilOpts.SetWeightlessSourceModelBuffer([]byte("x")) }},
		{"EnableCUDA", func() error { return nilOpts.EnableCUDA() }},
		{"EnableCoreML", func() error { return nilOpts.EnableCoreML(nil) }},
		{"AddConfigEntry", func() error { return nilOpts.AddConfigEntry("k", "v") }},
		{"AppendExecutionProviderV2", func() error { return nilOpts.AppendExecutionProviderV2(nil, nil) }},
		{"GetMemPatternEnabled", func() error { _, err := nilOpts.GetMemPatternEnabled(); return err }},
		{"GetExecutionMode", func() error { _, err := nilOpts.GetExecutionMode(); return err }},
	}
	for _, tc := range nilCalls {
		if err := tc.call(); err == nil || !strings.Contains(err.Error(), "invalid or destroyed") {
			t.Fatalf("nil SessionOptions %s err=%v", tc.name, err)
		}
	}

	var nilEngine *Engine
	if _, err := nilEngine.NewSessionOptions(); err == nil || !strings.Contains(err.Error(), "nil engine") {
		t.Fatalf("nil NewSessionOptions err=%v", err)
	}
	noFuncsEngine := &Engine{funcs: &apiFuncs{}}
	if _, err := noFuncsEngine.NewSessionOptions(); err == nil || !strings.Contains(err.Error(), "unavailable") {
		t.Fatalf("unavailable NewSessionOptions err=%v", err)
	}

	noFuncsOpts := &SessionOptions{engine: noFuncsEngine, handle: 1}
	for _, tc := range []struct {
		name string
		call func() error
		want string
	}{
		{"EnableProfiling", func() error { return noFuncsOpts.EnableProfiling("p") }, "unavailable"},
		{"SetIntraOpNumThreads", func() error { return noFuncsOpts.SetIntraOpNumThreads(1) }, "unavailable"},
		{"SetInterOpNumThreads", func() error { return noFuncsOpts.SetInterOpNumThreads(1) }, "unavailable"},
		{"SetExecutionMode", func() error { return noFuncsOpts.SetExecutionMode(0) }, "unavailable"},
		{"SetMemPattern-true", func() error { return noFuncsOpts.SetMemPattern(true) }, "unavailable"},
		{"SetMemPattern-false", func() error { return noFuncsOpts.SetMemPattern(false) }, "unavailable"},
		{"SetGraphOptimizationLevel", func() error { return noFuncsOpts.SetGraphOptimizationLevel(0) }, "unavailable"},
		{"SetCpuMemArena-true", func() error { return noFuncsOpts.SetCpuMemArena(true) }, "unavailable"},
		{"SetCpuMemArena-false", func() error { return noFuncsOpts.SetCpuMemArena(false) }, "unavailable"},
		{"SetWeightlessSourceModelBuffer", func() error { return noFuncsOpts.SetWeightlessSourceModelBuffer([]byte("x")) }, "1.29+"},
		{"EnableCUDA", func() error { return noFuncsOpts.EnableCUDA() }, "unavailable"},
		{"EnableCoreML", func() error { return noFuncsOpts.EnableCoreML(nil) }, "unavailable"},
		{"AddConfigEntry", func() error { return noFuncsOpts.AddConfigEntry("k", "v") }, "unavailable"},
		{"AppendExecutionProviderV2", func() error { return noFuncsOpts.AppendExecutionProviderV2(nil, nil) }, "1.22+"},
		{"GetMemPatternEnabled", func() error { _, err := noFuncsOpts.GetMemPatternEnabled(); return err }, "1.27+"},
		{"GetExecutionMode", func() error { _, err := noFuncsOpts.GetExecutionMode(); return err }, "1.27+"},
	} {
		if err := tc.call(); err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Fatalf("unavailable SessionOptions %s err=%v want %q", tc.name, err, tc.want)
		}
	}

	// Empty config key must be rejected before calling the native callback.
	cbCalled := false
	cfgEngine := &Engine{funcs: &apiFuncs{addSessionConfigEntry: func(SessionOptionsHandle, *byte, *byte) StatusHandle {
		cbCalled = true
		return 0
	}}}
	cfgOpts := &SessionOptions{engine: cfgEngine, handle: 1}
	if err := cfgOpts.AddConfigEntry("", "v"); err == nil || !strings.Contains(err.Error(), "empty key") {
		t.Fatalf("empty AddConfigEntry key err=%v", err)
	}
	if cbCalled {
		t.Fatal("AddConfigEntry called native API for empty key")
	}

	// Destroy is nil-safe, idempotent, and clears the handle even without a callback.
	releases := 0
	destroyEngine := &Engine{funcs: &apiFuncs{releaseSessionOptions: func(SessionOptionsHandle) { releases++ }}}
	destroyOpts := &SessionOptions{engine: destroyEngine, handle: 7}
	destroyOpts.Destroy()
	destroyOpts.Destroy()
	if releases != 1 || destroyOpts.handle != 0 {
		t.Fatalf("SessionOptions.Destroy releases=%d handle=%d want 1/0", releases, destroyOpts.handle)
	}
	if err := destroyOpts.SetIntraOpNumThreads(1); err == nil || !strings.Contains(err.Error(), "invalid or destroyed") {
		t.Fatalf("destroyed SessionOptions err=%v", err)
	}

	// NewSession validates engine, options ownership, and lifecycle before createSession.
	if _, err := nilEngine.NewSession("m.onnx", nil); err == nil || !strings.Contains(err.Error(), "nil engine") {
		t.Fatalf("nil NewSession engine err=%v", err)
	}
	if _, err := noFuncsEngine.NewSession("m.onnx", nil); err == nil || !strings.Contains(err.Error(), "unavailable") {
		t.Fatalf("unavailable NewSession err=%v", err)
	}
	createCalled := false
	sessionEngine := &Engine{funcs: &apiFuncs{createSession: func(EnvHandle, unsafe.Pointer, SessionOptionsHandle, *SessionHandle) StatusHandle {
		createCalled = true
		return 0
	}}}
	destroyedOpts := &SessionOptions{engine: sessionEngine, handle: 0}
	if _, err := sessionEngine.NewSession("m.onnx", destroyedOpts); err == nil || !strings.Contains(err.Error(), "invalid or destroyed") {
		t.Fatalf("destroyed opts NewSession err=%v", err)
	}
	foreignEngine := &Engine{funcs: &apiFuncs{}}
	foreignOpts := &SessionOptions{engine: foreignEngine, handle: 1}
	if _, err := sessionEngine.NewSession("m.onnx", foreignOpts); err == nil || !strings.Contains(err.Error(), "different engine") {
		t.Fatalf("foreign opts NewSession err=%v", err)
	}
	if createCalled {
		t.Fatal("NewSession called createSession for invalid options")
	}
}

// TestSessionDestroyAndUnavailableSymbols verifies Session lifecycle and
// missing-symbol guards across session, EP, and binding APIs.
func TestSessionDestroyAndUnavailableSymbols(t *testing.T) {
	var nilSession *Session
	nilSession.Destroy()
	nilCalls := []struct {
		name string
		call func() error
	}{
		{"EndProfiling", func() error { _, err := nilSession.EndProfiling(); return err }},
		{"ReleaseCapturedGraph", func() error { return nilSession.ReleaseCapturedGraph(0) }},
		{"EPGraphAssignmentInfo", func() error { _, err := nilSession.EPGraphAssignmentInfo(); return err }},
		{"EPDeviceNamesForInputs", func() error { _, err := nilSession.EPDeviceNamesForInputs(); return err }},
		{"EPDeviceNamesForOutputs", func() error { _, err := nilSession.EPDeviceNamesForOutputs(); return err }},
		{"InputMemoryInfos", func() error { _, err := nilSession.InputMemoryInfos(); return err }},
		{"OutputMemoryInfos", func() error { _, err := nilSession.OutputMemoryInfos(); return err }},
		{"NewIoBinding", func() error { _, err := nilSession.NewIoBinding(); return err }},
		{"NewTensor", func() error { _, err := nilSession.NewTensor([]int64{1}, []float32{1}); return err }},
		{"RunWithOutputs", func() error {
			_, err := nilSession.RunWithOutputs(map[string]*Value{"x": nil}, []string{"output"})
			return err
		}},
	}
	for _, tc := range nilCalls {
		if err := tc.call(); err == nil || !strings.Contains(err.Error(), "invalid or destroyed") {
			t.Fatalf("nil Session %s err=%v", tc.name, err)
		}
	}

	noFuncsEngine := &Engine{funcs: &apiFuncs{}}
	s := &Session{
		engine:      noFuncsEngine,
		handle:      1,
		InputNames:  []string{"input"},
		OutputNames: []string{"output"},
	}
	for _, tc := range []struct {
		name string
		call func() error
		want string
	}{
		{"EndProfiling", func() error { _, err := s.EndProfiling(); return err }, "EndProfiling"},
		{"ReleaseCapturedGraph", func() error { return s.ReleaseCapturedGraph(0) }, "1.27+"},
		{"EPGraphAssignmentInfo", func() error { _, err := s.EPGraphAssignmentInfo(); return err }, "1.24+"},
		{"EPDeviceNamesForInputs", func() error { _, err := s.EPDeviceNamesForInputs(); return err }, "1.23+"},
		{"EPDeviceNamesForOutputs", func() error { _, err := s.EPDeviceNamesForOutputs(); return err }, "1.23+"},
		{"InputMemoryInfos", func() error { _, err := s.InputMemoryInfos(); return err }, "1.23+"},
		{"OutputMemoryInfos", func() error { _, err := s.OutputMemoryInfos(); return err }, "1.23+"},
		{"NewIoBinding", func() error { _, err := s.NewIoBinding(); return err }, "unavailable"},
		{"NewTensor", func() error { _, err := s.NewTensor([]int64{1}, []float32{1}); return err }, "unavailable"},
	} {
		if err := tc.call(); err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Fatalf("unavailable Session %s err=%v want %q", tc.name, err, tc.want)
		}
	}

	// Empty tensor-name metadata must reject index 0 as out of range [0,0).
	emptySession := &Session{engine: noFuncsEngine, handle: 1}
	if _, err := emptySession.GetInputShape(0); err == nil || !strings.Contains(err.Error(), "out of range [0,0)") {
		t.Fatalf("empty Session.GetInputShape(0) err=%v", err)
	}
	if dt, err := emptySession.GetInputElementType(0); err == nil || dt != TensorElementDataTypeUndefined || !strings.Contains(err.Error(), "out of range [0,0)") {
		t.Fatalf("empty Session.GetInputElementType(0) dt=%d err=%v", dt, err)
	}

	// Destroy is nil-safe, idempotent, and works without a release callback.
	releases := 0
	destroyEngine := &Engine{funcs: &apiFuncs{releaseSession: func(SessionHandle) { releases++ }}}
	destroySession := &Session{engine: destroyEngine, handle: 5}
	destroySession.Destroy()
	destroySession.Destroy()
	if releases != 1 || destroySession.handle != 0 {
		t.Fatalf("Session.Destroy releases=%d handle=%d want 1/0", releases, destroySession.handle)
	}
	if _, err := destroySession.Run(map[string]*Value{"x": nil}); err == nil || !strings.Contains(err.Error(), "invalid or destroyed") {
		t.Fatalf("destroyed Session.Run err=%v", err)
	}
	if _, err := destroySession.RunWithOutputs(map[string]*Value{"x": nil}, []string{"output"}); err == nil || !strings.Contains(err.Error(), "invalid or destroyed") {
		t.Fatalf("destroyed Session.RunWithOutputs err=%v", err)
	}
	noCallback := &Session{engine: &Engine{funcs: &apiFuncs{}}, handle: 2}
	noCallback.Destroy()
	if noCallback.handle != 0 {
		t.Fatalf("no-callback Destroy handle=%d want 0", noCallback.handle)
	}

	// Engine-level guards must also reject nil engines and missing symbols.
	var nilEngine *Engine
	if _, err := nilEngine.AvailableProviders(); err == nil || !strings.Contains(err.Error(), "nil engine") {
		t.Fatalf("nil AvailableProviders err=%v", err)
	}
	if providers, err := nilEngine.AvailableProviders(); err == nil || providers != nil {
		t.Fatalf("nil AvailableProviders providers=%v", providers)
	}
	if got := nilEngine.GetVersion(); got != "unknown" {
		t.Fatalf("nil GetVersion=%q want unknown", got)
	}
	if _, err := nilEngine.GetExperimentalFunction("f"); err == nil || !strings.Contains(err.Error(), "nil engine") {
		t.Fatalf("nil GetExperimentalFunction err=%v", err)
	}
	nilEngine.Destroy()
	if _, err := noFuncsEngine.AvailableProviders(); err == nil || !strings.Contains(err.Error(), "unavailable") {
		t.Fatalf("unavailable AvailableProviders err=%v", err)
	}
	if _, err := noFuncsEngine.GetExperimentalFunction("f"); err == nil || !strings.Contains(err.Error(), "1.28+") {
		t.Fatalf("unavailable GetExperimentalFunction err=%v", err)
	}
	if _, err := nilEngine.GetEPDevices(); err == nil || !strings.Contains(err.Error(), "nil engine") {
		t.Fatalf("nil GetEPDevices err=%v", err)
	}
	if err := nilEngine.RegisterExecutionProviderLibrary("x", "y"); err == nil || !strings.Contains(err.Error(), "nil engine") {
		t.Fatalf("nil RegisterExecutionProviderLibrary err=%v", err)
	}
	if err := nilEngine.UnregisterExecutionProviderLibrary("x"); err == nil || !strings.Contains(err.Error(), "nil engine") {
		t.Fatalf("nil UnregisterExecutionProviderLibrary err=%v", err)
	}

	// EPDevice validation and session EP queries fail closed on missing funcs.
	dummy := 0
	dev := &EPDevice{engine: &Engine{}, handle: unsafe.Pointer(&dummy), EPName: "CPUExecutionProvider"}
	if _, err := dev.MemoryInfo(DeviceMemoryTypeDefault); err == nil || !strings.Contains(err.Error(), "engine") {
		t.Fatalf("destroyed-engine EPDevice.MemoryInfo err=%v", err)
	}
	devNoFuncs := &EPDevice{engine: noFuncsEngine, handle: unsafe.Pointer(&dummy), EPName: "CPUExecutionProvider"}
	if _, err := devNoFuncs.MemoryInfo(DeviceMemoryTypeDefault); err == nil || !strings.Contains(err.Error(), "1.23+") {
		t.Fatalf("unavailable EPDevice.MemoryInfo err=%v", err)
	}
}

// TestIoBindingUnavailableAndLifecycle verifies IoBinding methods reject
// missing symbols, invalid sessions/options, and destroy safely.
func TestIoBindingUnavailableAndLifecycle(t *testing.T) {
	var nilBinding *IoBinding
	nilBinding.Destroy()
	if err := nilBinding.Run(); err == nil || !strings.Contains(err.Error(), "invalid or destroyed") {
		t.Fatalf("nil IoBinding.Run err=%v", err)
	}

	noFuncsEngine := &Engine{funcs: &apiFuncs{}}
	b := &IoBinding{engine: noFuncsEngine, handle: 1, session: &Session{engine: noFuncsEngine, handle: 1}}
	val := &Value{engine: noFuncsEngine, handle: 1}
	mem := &MemoryInfo{engine: noFuncsEngine, handle: 1}
	for _, tc := range []struct {
		name string
		call func() error
	}{
		{"BindInput", func() error { return b.BindInput("x", val) }},
		{"BindOutput", func() error { return b.BindOutput("x", val) }},
		{"BindOutputToDevice", func() error { return b.BindOutputToDevice("x", mem) }},
		{"SynchronizeBoundInputs", func() error { return b.SynchronizeBoundInputs() }},
		{"SynchronizeBoundOutputs", func() error { return b.SynchronizeBoundOutputs() }},
		{"RunWithOptions", func() error { return b.RunWithOptions(nil) }},
		{"BoundOutputNames", func() error { _, err := b.BoundOutputNames(); return err }},
		{"BoundOutputValues", func() error { _, err := b.BoundOutputValues(); return err }},
	} {
		if err := tc.call(); err == nil || !strings.Contains(err.Error(), "unavailable") {
			t.Fatalf("unavailable IoBinding %s err=%v", tc.name, err)
		}
	}
	b.ClearBoundInputs()
	b.ClearBoundOutputs()

	// RunWithOptions validates session ownership and options before native run.
	runCalled := false
	runEngine := &Engine{funcs: &apiFuncs{runWithBinding: func(SessionHandle, RunOptionsHandle, IoBindingHandle) StatusHandle {
		runCalled = true
		return 0
	}}}
	validRunOpts := &RunOptions{engine: runEngine, handle: 1}
	foreignOpts := &RunOptions{engine: &Engine{funcs: &apiFuncs{}}, handle: 1}
	destroyedOpts := &RunOptions{engine: runEngine, handle: 0}
	session := &Session{engine: runEngine, handle: 1}
	binding := &IoBinding{engine: runEngine, handle: 1, session: session}
	for _, tc := range []struct {
		name string
		b    *IoBinding
		opts *RunOptions
		want string
	}{
		{"nil-session", &IoBinding{engine: runEngine, handle: 1}, nil, "invalid or destroyed Session"},
		{"destroyed-session", &IoBinding{engine: runEngine, handle: 1, session: &Session{engine: runEngine}}, nil, "invalid or destroyed Session"},
		{"foreign-options", binding, foreignOpts, "different engine"},
		{"destroyed-options", binding, destroyedOpts, "destroyed"},
	} {
		if err := tc.b.RunWithOptions(tc.opts); err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Fatalf("IoBinding run %s err=%v want %q", tc.name, err, tc.want)
		}
	}
	if runCalled {
		t.Fatal("RunWithOptions called runWithBinding with invalid inputs")
	}
	if err := binding.RunWithOptions(validRunOpts); err != nil || !runCalled {
		t.Fatalf("valid IoBinding.RunWithOptions err=%v called=%t", err, runCalled)
	}

	// Destroy is nil-safe, idempotent, and works with or without a callback.
	releases := 0
	destroyEngine := &Engine{funcs: &apiFuncs{releaseIoBinding: func(IoBindingHandle) { releases++ }}}
	destroyBinding := &IoBinding{engine: destroyEngine, handle: 3}
	destroyBinding.Destroy()
	destroyBinding.Destroy()
	if releases != 1 || destroyBinding.handle != 0 {
		t.Fatalf("IoBinding.Destroy releases=%d handle=%d want 1/0", releases, destroyBinding.handle)
	}
	noCallback := &IoBinding{engine: &Engine{funcs: &apiFuncs{}}, handle: 4}
	noCallback.Destroy()
	if noCallback.handle != 0 {
		t.Fatalf("no-callback IoBinding.Destroy handle=%d want 0", noCallback.handle)
	}
}
