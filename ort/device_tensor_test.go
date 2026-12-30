package ort

import (
	"math"
	"strings"
	"testing"
	"unsafe"
)

// withLowAPIVersion temporarily swaps eng.funcs/version to simulate an older
// ONNX Runtime API without copying Engine (which owns sync.Once).
func withLowAPIVersion(eng *Engine, version ApiVersion, disable func(*apiFuncs), fn func()) {
	oldVersion := eng.version
	oldFuncs := eng.funcs
	lowFuncs := *eng.funcs
	disable(&lowFuncs)
	eng.funcs = &lowFuncs
	eng.version = version
	defer func() {
		eng.funcs = oldFuncs
		eng.version = oldVersion
	}()
	fn()
}

func TestTensorElementTypeByteSize(t *testing.T) {
	cases := []struct {
		dtype TensorElementDataType
		want  uintptr
	}{
		{TensorElementDataTypeFloat, 4},
		{TensorElementDataTypeInt32, 4},
		{TensorElementDataTypeFloat16, 2},
		{TensorElementDataTypeBFloat16, 2},
		{TensorElementDataTypeDouble, 8},
		{TensorElementDataTypeInt64, 8},
		{TensorElementDataTypeUint64, 8},
		{TensorElementDataTypeComplex64, 8},
		{TensorElementDataTypeUint8, 1},
		{TensorElementDataTypeInt8, 1},
		{TensorElementDataTypeBool, 1},
		{TensorElementDataTypeComplex128, 16},
	}
	for _, tc := range cases {
		got, err := TensorElementTypeByteSize(tc.dtype)
		if err != nil {
			t.Errorf("TensorElementTypeByteSize(%d): %v", tc.dtype, err)
			continue
		}
		if got != tc.want {
			t.Errorf("TensorElementTypeByteSize(%d)=%d want %d", tc.dtype, got, tc.want)
		}
	}
	if _, err := TensorElementTypeByteSize(TensorElementDataType(999)); err == nil ||
		!strings.Contains(err.Error(), "unsupported") {
		t.Fatalf("unsupported dtype error=%v", err)
	}
}

func TestNewEmptyTensorWithMemoryInfo(t *testing.T) {
	eng := newTestEngine(t)
	cpuInfo := eng.DefaultCPUMemoryInfo()
	if cpuInfo == nil {
		t.Fatal("DefaultCPUMemoryInfo returned nil")
	}
	v, err := eng.NewEmptyTensorWithMemoryInfo([]int64{2, 3}, TensorElementDataTypeFloat, cpuInfo)
	if err != nil {
		t.Fatalf("NewEmptyTensorWithMemoryInfo(CPU): %v", err)
	}
	defer v.Destroy()
	if shape, err := v.GetShape(); err != nil || len(shape) != 2 || shape[0] != 2 || shape[1] != 3 {
		t.Fatalf("GetShape=%v err=%v want [2 3]", shape, err)
	}
	if dt, err := v.ElementType(); err != nil || dt != TensorElementDataTypeFloat {
		t.Fatalf("ElementType=%d err=%v want float", dt, err)
	}
	if mi, err := v.MemoryInfo(); err != nil || mi == nil {
		t.Fatalf("MemoryInfo: %v err=%v", mi, err)
	}

	// Negative cases: nil/destroyed engine, nil/foreign/destroyed memory info,
	// and ORT < 1.23 where CreateTensorAsOrtValue is unavailable.
	var nilEng *Engine
	if _, err := nilEng.NewEmptyTensorWithMemoryInfo([]int64{1}, TensorElementDataTypeFloat, cpuInfo); err == nil ||
		!strings.Contains(err.Error(), "engine") {
		t.Fatalf("nil engine error=%v", err)
	}
	if _, err := eng.NewEmptyTensorWithMemoryInfo([]int64{1}, TensorElementDataTypeFloat, nil); err == nil ||
		!strings.Contains(err.Error(), "MemoryInfo") {
		t.Fatalf("nil memInfo error=%v", err)
	}
	eng2 := newTestEngine(t)
	foreign, err := eng2.CreateCPUMemoryInfo(DeviceAllocator, DefaultMemType)
	if err != nil {
		t.Fatalf("CreateCPUMemoryInfo(foreign): %v", err)
	}
	defer foreign.Destroy()
	if _, err := eng.NewEmptyTensorWithMemoryInfo([]int64{1}, TensorElementDataTypeFloat, foreign); err == nil ||
		!strings.Contains(err.Error(), "foreign") {
		t.Fatalf("foreign memInfo error=%v", err)
	}
	owned, err := eng.CreateCPUMemoryInfo(DeviceAllocator, DefaultMemType)
	if err != nil {
		t.Fatalf("CreateCPUMemoryInfo: %v", err)
	}
	owned.Destroy()
	if _, err := eng.NewEmptyTensorWithMemoryInfo([]int64{1}, TensorElementDataTypeFloat, owned); err == nil ||
		!strings.Contains(err.Error(), "MemoryInfo") {
		t.Fatalf("destroyed memInfo error=%v", err)
	}
	withLowAPIVersion(eng, ApiVersion22, func(f *apiFuncs) { f.createTensorAsOrtValue = nil }, func() {
		if _, err := eng.NewEmptyTensorWithMemoryInfo([]int64{1}, TensorElementDataTypeFloat, cpuInfo); err == nil ||
			!strings.Contains(err.Error(), "1.23+") {
			t.Fatalf("old API version error=%v", err)
		}
	})
}

func TestNewTensorViewAndDataPointer(t *testing.T) {
	eng := newTestEngine(t)
	buf, err := eng.NewEmptyTensor([]int64{4}, TensorElementDataTypeFloat)
	if err != nil {
		t.Fatal(err)
	}
	defer buf.Destroy()
	ptr, err := buf.DataPointer()
	if err != nil || ptr == nil {
		t.Fatalf("DataPointer=%p err=%v", ptr, err)
	}
	vals := unsafe.Slice((*float32)(ptr), 4)
	copy(vals, []float32{1.5, -2.0, 3.25, 4.0})
	mi, err := buf.MemoryInfo()
	if err != nil {
		t.Fatal(err)
	}
	byteLen := uintptr(4) * uintptr(unsafe.Sizeof(float32(0)))
	view, err := eng.NewTensorView(mi, []int64{4}, TensorElementDataTypeFloat, ptr, byteLen)
	if err != nil {
		t.Fatalf("NewTensorView: %v", err)
	}
	defer view.Destroy()
	got, err := GetTensorData[float32](view)
	if err != nil {
		t.Fatalf("read NewTensorView: %v", err)
	}
	if len(got) != 4 || math.Abs(float64(got[0]-1.5)) > 1e-6 || got[1] != -2.0 || got[2] != 3.25 || got[3] != 4.0 {
		t.Fatalf("view data=%v", got)
	}
	viewPtr, err := view.DataPointer()
	if err != nil || viewPtr != ptr {
		t.Fatalf("view DataPointer=%p err=%v want %p", viewPtr, err, ptr)
	}
	if _, err := eng.NewTensorView(mi, []int64{4}, TensorElementDataTypeFloat, nil, byteLen); err == nil ||
		!strings.Contains(err.Error(), "nil data pointer") {
		t.Fatalf("nil view data pointer error=%v", err)
	}
	if _, err := eng.NewTensorView(mi, nil, TensorElementDataTypeFloat, ptr, byteLen); err == nil ||
		!strings.Contains(err.Error(), "empty shape") {
		t.Fatalf("empty view shape error=%v", err)
	}
	if _, err := eng.NewTensorView(nil, []int64{4}, TensorElementDataTypeFloat, ptr, byteLen); err == nil ||
		!strings.Contains(err.Error(), "MemoryInfo") {
		t.Fatalf("nil view memInfo error=%v", err)
	}
	var nilVal *Value
	if _, err := nilVal.DataPointer(); err == nil || !strings.Contains(err.Error(), "invalid or destroyed") {
		t.Fatalf("nil Value.DataPointer error=%v", err)
	}
	buf.Destroy()
	if _, err := buf.DataPointer(); err == nil || !strings.Contains(err.Error(), "invalid or destroyed") {
		t.Fatalf("destroyed Value.DataPointer error=%v", err)
	}
}

func TestCopyTensorsValidationAndVersionGate(t *testing.T) {
	eng := newTestEngine(t)
	src, err := eng.NewTensor([]int64{2}, []float32{7.5, -1.25})
	if err != nil {
		t.Fatal(err)
	}
	defer src.Destroy()
	dst, err := eng.NewEmptyTensor([]int64{2}, TensorElementDataTypeFloat)
	if err != nil {
		t.Fatal(err)
	}
	defer dst.Destroy()
	// ORT 1.32 only registers cross-device transfer for CopyTensors; the
	// CPU->CPU path returns NOT_IMPLEMENTED (production code uses direct
	// pointer copies for host buffers).
	if err := eng.CopyTensors([]*Value{src}, []*Value{dst}); err == nil ||
		!strings.Contains(err.Error(), "NOT_IMPLEMENTED") {
		t.Fatalf("CopyTensors CPU->CPU error=%v", err)
	}
	if err := eng.CopyTensors(nil, nil); err == nil || !strings.Contains(err.Error(), "mismatch") {
		t.Fatalf("empty CopyTensors error=%v", err)
	}
	if err := eng.CopyTensors([]*Value{src, src}, []*Value{dst}); err == nil || !strings.Contains(err.Error(), "mismatch") {
		t.Fatalf("count mismatch CopyTensors error=%v", err)
	}
	if err := eng.CopyTensors([]*Value{nil}, []*Value{dst}); err == nil || !strings.Contains(err.Error(), "source") {
		t.Fatalf("nil source CopyTensors error=%v", err)
	}
	if err := eng.CopyTensors([]*Value{src}, []*Value{nil}); err == nil || !strings.Contains(err.Error(), "destination") {
		t.Fatalf("nil destination CopyTensors error=%v", err)
	}
	eng2 := newTestEngine(t)
	foreign, err := eng2.NewEmptyTensor([]int64{2}, TensorElementDataTypeFloat)
	if err != nil {
		t.Fatal(err)
	}
	defer foreign.Destroy()
	if err := eng.CopyTensors([]*Value{foreign}, []*Value{dst}); err == nil || !strings.Contains(err.Error(), "source") {
		t.Fatalf("foreign source CopyTensors error=%v", err)
	}
	withLowAPIVersion(eng, ApiVersion22, func(f *apiFuncs) { f.copyTensors = nil }, func() {
		if err := eng.CopyTensors([]*Value{src}, []*Value{dst}); err == nil || !strings.Contains(err.Error(), "1.23+") {
			t.Fatalf("old API CopyTensors error=%v", err)
		}
	})
	var nilEng *Engine
	if err := nilEng.CopyTensors([]*Value{src}, []*Value{dst}); err == nil || !strings.Contains(err.Error(), "engine") {
		t.Fatalf("nil engine CopyTensors error=%v", err)
	}
}

func TestEPDeviceMemoryInfoValidation(t *testing.T) {
	var nilDev *EPDevice
	if _, err := nilDev.MemoryInfo(DeviceMemoryTypeDefault); err == nil || !strings.Contains(err.Error(), "nil EP device") {
		t.Fatalf("nil EPDevice.MemoryInfo error=%v", err)
	}
	eng := newTestEngine(t)
	dummy := 0
	dev := &EPDevice{engine: eng, handle: unsafe.Pointer(&dummy), EPName: "CPUExecutionProvider"}
	withLowAPIVersion(eng, ApiVersion22, func(f *apiFuncs) { f.epDeviceMemoryInfo = nil }, func() {
		if _, err := dev.MemoryInfo(DeviceMemoryTypeDefault); err == nil || !strings.Contains(err.Error(), "1.23+") {
			t.Fatalf("old API EPDevice.MemoryInfo error=%v", err)
		}
	})
}
