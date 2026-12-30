package ort

import (
	"math"
	"strings"
	"testing"
)

func TestIoBindingCPURoundTrip(t *testing.T) {
	eng := newTestEngine(t)
	s := newTinyCPUSession(t, eng, "tiny_add.onnx", nil)

	a, err := s.NewTensor([]int64{2}, []float32{1.0, -0.5})
	if err != nil {
		t.Fatalf("NewTensor A: %v", err)
	}
	defer a.Destroy()
	b, err := s.NewTensor([]int64{2}, []float32{0.5, 0.25})
	if err != nil {
		t.Fatalf("NewTensor B: %v", err)
	}
	defer b.Destroy()

	infos, err := s.OutputMemoryInfos()
	if err != nil {
		t.Fatalf("OutputMemoryInfos: %v", err)
	}
	if len(infos) != len(s.OutputNames) || len(infos) != 1 {
		t.Fatalf("OutputMemoryInfos len=%d names=%v", len(infos), s.OutputNames)
	}
	name, err := infos[0].Name()
	if err != nil || !strings.EqualFold(name, "Cpu") {
		t.Fatalf("output MemoryInfo Name=%q err=%v, want Cpu", name, err)
	}
	if dt, err := infos[0].DeviceType(); err != nil || dt != MemoryInfoDeviceTypeCPU {
		t.Fatalf("output MemoryInfo DeviceType=%v err=%v", dt, err)
	}
	if inInfos, err := s.InputMemoryInfos(); err != nil || len(inInfos) != len(s.InputNames) {
		t.Fatalf("InputMemoryInfos len=%d err=%v names=%v", len(inInfos), err, s.InputNames)
	}

	binding, err := s.NewIoBinding()
	if err != nil {
		t.Fatalf("NewIoBinding: %v", err)
	}
	defer binding.Destroy()
	if err := binding.BindInput("A", a); err != nil {
		t.Fatalf("BindInput A: %v", err)
	}
	if err := binding.BindInput("B", b); err != nil {
		t.Fatalf("BindInput B: %v", err)
	}
	if err := binding.BindOutputToDevice("C", infos[0]); err != nil {
		t.Fatalf("BindOutputToDevice C: %v", err)
	}
	if err := binding.SynchronizeBoundInputs(); err != nil {
		t.Fatalf("SynchronizeBoundInputs: %v", err)
	}
	if err := binding.Run(); err != nil {
		t.Fatalf("IoBinding.Run: %v", err)
	}
	if err := binding.SynchronizeBoundOutputs(); err != nil {
		t.Fatalf("SynchronizeBoundOutputs: %v", err)
	}
	names, err := binding.BoundOutputNames()
	if err != nil {
		t.Fatalf("BoundOutputNames: %v", err)
	}
	if len(names) != 1 || names[0] != "C" {
		t.Fatalf("BoundOutputNames=%v want [C]", names)
	}
	vals, err := binding.BoundOutputValues()
	if err != nil {
		t.Fatalf("BoundOutputValues: %v", err)
	}
	if len(vals) != 1 {
		DestroyValueSlice(vals)
		t.Fatalf("BoundOutputValues len=%d want 1", len(vals))
	}
	got, err := GetTensorData[float32](vals[0])
	DestroyValueSlice(vals)
	if err != nil {
		t.Fatalf("GetTensorData C: %v", err)
	}
	if len(got) != 2 || math.Abs(float64(got[0]-1.5)) > 1e-6 || math.Abs(float64(got[1]+0.25)) > 1e-6 {
		t.Fatalf("C=%v want [1.5 -0.25]", got)
	}

	// Reuse the binding after clearing and rebinding with fresh values.
	binding.ClearBoundInputs()
	binding.ClearBoundOutputs()
	a2, err := s.NewTensor([]int64{2}, []float32{2.0, 3.0})
	if err != nil {
		t.Fatalf("NewTensor A2: %v", err)
	}
	defer a2.Destroy()
	b2, err := s.NewTensor([]int64{2}, []float32{0.5, 1.0})
	if err != nil {
		t.Fatalf("NewTensor B2: %v", err)
	}
	defer b2.Destroy()
	if err := binding.BindInput("A", a2); err != nil {
		t.Fatal(err)
	}
	if err := binding.BindInput("B", b2); err != nil {
		t.Fatal(err)
	}
	if err := binding.BindOutputToDevice("C", infos[0]); err != nil {
		t.Fatal(err)
	}
	if err := binding.Run(); err != nil {
		t.Fatalf("second IoBinding.Run: %v", err)
	}
	vals2, err := binding.BoundOutputValues()
	if err != nil {
		t.Fatalf("second BoundOutputValues: %v", err)
	}
	got2, err := GetTensorData[float32](vals2[0])
	DestroyValueSlice(vals2)
	if err != nil {
		t.Fatalf("GetTensorData C2: %v", err)
	}
	if len(got2) != 2 || got2[0] != 2.5 || got2[1] != 4.0 {
		t.Fatalf("C2=%v want [2.5 4]", got2)
	}
}

func TestIoBindingPreallocatedOutputAndValidation(t *testing.T) {
	eng := newTestEngine(t)
	s := newTinyCPUSession(t, eng, "tiny_add.onnx", nil)
	a, err := s.NewTensor([]int64{2}, []float32{4.0, 5.0})
	if err != nil {
		t.Fatal(err)
	}
	defer a.Destroy()
	b, err := s.NewTensor([]int64{2}, []float32{-1.0, 0.5})
	if err != nil {
		t.Fatal(err)
	}
	defer b.Destroy()
	outVal, err := eng.NewEmptyTensor([]int64{2}, TensorElementDataTypeFloat)
	if err != nil {
		t.Fatal(err)
	}
	defer outVal.Destroy()

	binding, err := s.NewIoBinding()
	if err != nil {
		t.Fatal(err)
	}
	defer binding.Destroy()
	if err := binding.BindInput("A", a); err != nil {
		t.Fatal(err)
	}
	if err := binding.BindInput("B", b); err != nil {
		t.Fatal(err)
	}
	if err := binding.BindOutput("C", outVal); err != nil {
		t.Fatalf("BindOutput C: %v", err)
	}
	if err := binding.Run(); err != nil {
		t.Fatalf("Run with preallocated output: %v", err)
	}
	got, err := GetTensorData[float32](outVal)
	if err != nil {
		t.Fatalf("read bound output: %v", err)
	}
	if len(got) != 2 || got[0] != 3.0 || got[1] != 5.5 {
		t.Fatalf("bound output=%v want [3 5.5]", got)
	}
	vals, err := binding.BoundOutputValues()
	if err != nil {
		t.Fatalf("BoundOutputValues: %v", err)
	}
	if len(vals) != 1 {
		DestroyValueSlice(vals)
		t.Fatalf("BoundOutputValues len=%d", len(vals))
	}
	got2, err := GetTensorData[float32](vals[0])
	DestroyValueSlice(vals)
	if err != nil {
		t.Fatalf("read BoundOutputValues: %v", err)
	}
	if len(got2) != 2 || got2[0] != 3.0 || got2[1] != 5.5 {
		t.Fatalf("BoundOutputValues=%v want [3 5.5]", got2)
	}

	// Validation errors.
	if err := binding.BindInput("A", nil); err == nil || !strings.Contains(err.Error(), "invalid") {
		t.Fatalf("BindInput(nil) err=%v", err)
	}
	eng2 := newTestEngine(t)
	defer eng2.Destroy()
	foreign, err := eng2.NewEmptyTensor([]int64{2}, TensorElementDataTypeFloat)
	if err != nil {
		t.Fatal(err)
	}
	defer foreign.Destroy()
	if err := binding.BindInput("A", foreign); err == nil || !strings.Contains(err.Error(), "foreign") {
		t.Fatalf("BindInput(foreign) err=%v", err)
	}
	if err := binding.BindOutputToDevice("C", nil); err == nil || !strings.Contains(err.Error(), "MemoryInfo") {
		t.Fatalf("BindOutputToDevice(nil) err=%v", err)
	}
	ro2, err := eng2.NewRunOptions()
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = ro2.Destroy() }()
	if err := binding.RunWithOptions(ro2); err == nil || !strings.Contains(err.Error(), "different engine") {
		t.Fatalf("RunWithOptions(foreign) err=%v", err)
	}
	binding.Destroy()
	binding.Destroy()
	if err := binding.Run(); err == nil || !strings.Contains(err.Error(), "destroyed") {
		t.Fatalf("Run(destroyed) err=%v", err)
	}
	if _, err := binding.BoundOutputValues(); err == nil {
		t.Fatal("BoundOutputValues(destroyed) succeeded")
	}

	// Owned MemoryInfo lifecycle and inspection.
	mi, err := eng.CreateMemoryInfo("Cpu", DeviceAllocator, 0, DefaultMemType)
	if err != nil {
		t.Fatalf("CreateMemoryInfo: %v", err)
	}
	if n, err := mi.Name(); err != nil || !strings.EqualFold(n, "Cpu") {
		t.Fatalf("Name=%q err=%v", n, err)
	}
	if id, err := mi.ID(); err != nil || id != 0 {
		t.Fatalf("ID=%d err=%v", id, err)
	}
	if mt, err := mi.MemType(); err != nil || mt != DefaultMemType {
		t.Fatalf("MemType=%v err=%v", mt, err)
	}
	if at, err := mi.AllocatorType(); err != nil || at != DeviceAllocator {
		t.Fatalf("AllocatorType=%v err=%v", at, err)
	}
	mi.Destroy()
	mi.Destroy()
	if _, err := mi.Name(); err == nil {
		t.Fatal("Name on destroyed MemoryInfo succeeded")
	}
	cmi, err := eng.CreateCPUMemoryInfo(DeviceAllocator, DefaultMemType)
	if err != nil {
		t.Fatalf("CreateCPUMemoryInfo: %v", err)
	}
	valInfo, err := a.MemoryInfo()
	if err != nil {
		t.Fatalf("Value.MemoryInfo: %v", err)
	}
	if n, err := valInfo.Name(); err != nil || !strings.EqualFold(n, "Cpu") {
		t.Fatalf("tensor MemoryInfo Name=%q err=%v", n, err)
	}
	cmi.Destroy()
}

// TestIoBindingMultipleOutputsAndRebinding covers BoundOutputNames /
// BoundOutputValues across a multi-output graph, including partial rebinding in
// a non-session output order and preallocated output binding.
func TestIoBindingMultipleOutputsAndRebinding(t *testing.T) {
	eng := newTestEngine(t)
	s := newTinyCPUSession(t, eng, "tiny_multi_output.onnx", nil)
	if len(s.OutputNames) != 3 {
		t.Fatalf("fixture OutputNames=%v want 3 outputs", s.OutputNames)
	}

	a, err := s.NewTensor([]int64{2}, []float32{4.0, 5.0})
	if err != nil {
		t.Fatal(err)
	}
	defer a.Destroy()
	b, err := s.NewTensor([]int64{2}, []float32{-1.0, 0.5})
	if err != nil {
		t.Fatal(err)
	}
	defer b.Destroy()

	infos, err := s.OutputMemoryInfos()
	if err != nil {
		t.Fatal(err)
	}
	if len(infos) != 3 {
		t.Fatalf("OutputMemoryInfos len=%d want 3", len(infos))
	}

	binding, err := s.NewIoBinding()
	if err != nil {
		t.Fatal(err)
	}
	defer binding.Destroy()

	// A fresh binding with no outputs reports an empty, non-nil slice.
	empty, err := binding.BoundOutputNames()
	if err != nil {
		t.Fatalf("BoundOutputNames(empty): %v", err)
	}
	if len(empty) != 0 {
		t.Fatalf("BoundOutputNames(empty)=%v want empty", empty)
	}

	if err := binding.BindInput("A", a); err != nil {
		t.Fatal(err)
	}
	if err := binding.BindInput("B", b); err != nil {
		t.Fatal(err)
	}
	for i, name := range s.OutputNames {
		if err := binding.BindOutputToDevice(name, infos[i]); err != nil {
			t.Fatalf("BindOutputToDevice %s: %v", name, err)
		}
	}
	if err := binding.Run(); err != nil {
		t.Fatalf("Run(3 outputs): %v", err)
	}
	names, err := binding.BoundOutputNames()
	if err != nil {
		t.Fatalf("BoundOutputNames: %v", err)
	}
	if len(names) != 3 || names[0] != "C" || names[1] != "D" || names[2] != "E" {
		t.Fatalf("BoundOutputNames=%v want [C D E]", names)
	}
	vals, err := binding.BoundOutputValues()
	if err != nil {
		DestroyValueSlice(vals)
		t.Fatalf("BoundOutputValues: %v", err)
	}
	if len(vals) != 3 {
		DestroyValueSlice(vals)
		t.Fatalf("BoundOutputValues len=%d want 3", len(vals))
	}
	want := [][]float32{{3.0, 5.5}, {5.0, 4.5}, {-4.0, 2.5}}
	for i, v := range vals {
		got, gerr := GetTensorData[float32](v)
		if gerr != nil {
			DestroyValueSlice(vals)
			t.Fatalf("GetTensorData output %d: %v", i, gerr)
		}
		if len(got) != 2 || got[0] != want[i][0] || got[1] != want[i][1] {
			DestroyValueSlice(vals)
			t.Fatalf("output %s=%v want %v", names[i], got, want[i])
		}
	}
	DestroyValueSlice(vals)

	// Rebind only two outputs, in reverse session order, with E preallocated.
	binding.ClearBoundOutputs()
	eOut, err := eng.NewEmptyTensor([]int64{2}, TensorElementDataTypeFloat)
	if err != nil {
		t.Fatal(err)
	}
	defer eOut.Destroy()
	if err := binding.BindOutput("E", eOut); err != nil {
		t.Fatalf("BindOutput E: %v", err)
	}
	if err := binding.BindOutputToDevice("D", infos[1]); err != nil {
		t.Fatalf("BindOutputToDevice D: %v", err)
	}
	if err := binding.Run(); err != nil {
		t.Fatalf("Run(partial outputs): %v", err)
	}
	names2, err := binding.BoundOutputNames()
	if err != nil {
		t.Fatalf("BoundOutputNames(partial): %v", err)
	}
	if len(names2) != 2 || names2[0] != "E" || names2[1] != "D" {
		t.Fatalf("BoundOutputNames(partial)=%v want [E D] in binding order", names2)
	}
	vals2, err := binding.BoundOutputValues()
	if err != nil {
		DestroyValueSlice(vals2)
		t.Fatalf("BoundOutputValues(partial): %v", err)
	}
	if len(vals2) != 2 {
		DestroyValueSlice(vals2)
		t.Fatalf("BoundOutputValues(partial) len=%d want 2", len(vals2))
	}
	eGot, err := GetTensorData[float32](eOut)
	dGot, err2 := GetTensorData[float32](vals2[1])
	DestroyValueSlice(vals2)
	if err != nil || err2 != nil {
		t.Fatalf("read partial outputs: E=%v D=%v", err, err2)
	}
	if eGot[0] != want[2][0] || eGot[1] != want[2][1] {
		t.Fatalf("preallocated E=%v want %v", eGot, want[2])
	}
	if dGot[0] != want[1][0] || dGot[1] != want[1][1] {
		t.Fatalf("D=%v want %v", dGot, want[1])
	}
}

// TestIoBindingRunWithOptionsTerminate verifies that terminate flags on a
// RunOptions handle reach IoBinding.RunWithOptions as well as Session.Run.
func TestIoBindingRunWithOptionsTerminate(t *testing.T) {
	eng := newTestEngine(t)
	s := newTinyCPUSession(t, eng, "tiny_add.onnx", nil)

	a, err := s.NewTensor([]int64{2}, []float32{1.0, -0.5})
	if err != nil {
		t.Fatalf("NewTensor A: %v", err)
	}
	defer a.Destroy()
	b, err := s.NewTensor([]int64{2}, []float32{0.5, 0.25})
	if err != nil {
		t.Fatalf("NewTensor B: %v", err)
	}
	defer b.Destroy()
	out, err := s.NewTensor([]int64{2}, []float32{0, 0})
	if err != nil {
		t.Fatalf("NewTensor out: %v", err)
	}
	defer out.Destroy()

	binding, err := s.NewIoBinding()
	if err != nil {
		t.Fatalf("NewIoBinding: %v", err)
	}
	defer binding.Destroy()
	if err := binding.BindInput("A", a); err != nil {
		t.Fatalf("BindInput A: %v", err)
	}
	if err := binding.BindInput("B", b); err != nil {
		t.Fatalf("BindInput B: %v", err)
	}
	if err := binding.BindOutput("C", out); err != nil {
		t.Fatalf("BindOutput C: %v", err)
	}
	if err := binding.SynchronizeBoundInputs(); err != nil {
		t.Fatalf("SynchronizeBoundInputs: %v", err)
	}

	ro, err := eng.NewRunOptions()
	if err != nil {
		t.Fatalf("NewRunOptions: %v", err)
	}
	defer func() { _ = ro.Destroy() }()
	if err := ro.SetTerminate(); err != nil {
		t.Fatalf("SetTerminate: %v", err)
	}
	if err := binding.RunWithOptions(ro); err == nil {
		t.Fatal("IoBinding.RunWithOptions after SetTerminate succeeded; want termination error")
	}
	if err := ro.UnsetTerminate(); err != nil {
		t.Fatalf("UnsetTerminate: %v", err)
	}
	if err := binding.RunWithOptions(ro); err != nil {
		t.Fatalf("IoBinding.RunWithOptions after UnsetTerminate: %v", err)
	}
	if err := binding.SynchronizeBoundOutputs(); err != nil {
		t.Fatalf("SynchronizeBoundOutputs: %v", err)
	}
	got, err := GetTensorData[float32](out)
	if err != nil {
		t.Fatalf("GetTensorData out: %v", err)
	}
	if len(got) != 2 || math.Abs(float64(got[0]-1.5)) > 1e-6 || math.Abs(float64(got[1]+0.25)) > 1e-6 {
		t.Fatalf("C=%v want [1.5 -0.25]", got)
	}
}
