package ort

import (
	"fmt"
	"runtime"
	"unsafe"
)

// TensorElementTypeByteSize returns the storage size in bytes of one element of
// dtype.
func TensorElementTypeByteSize(dtype TensorElementDataType) (uintptr, error) {
	switch dtype {
	case TensorElementDataTypeFloat, TensorElementDataTypeInt32:
		return 4, nil
	case TensorElementDataTypeFloat16, TensorElementDataTypeBFloat16:
		return 2, nil
	case TensorElementDataTypeDouble, TensorElementDataTypeInt64, TensorElementDataTypeUint64:
		return 8, nil
	case TensorElementDataTypeComplex64:
		return 8, nil
	case TensorElementDataTypeUint8, TensorElementDataTypeInt8, TensorElementDataTypeBool:
		return 1, nil
	case TensorElementDataTypeComplex128:
		return 16, nil
	default:
		return 0, fmt.Errorf("TensorElementTypeByteSize: unsupported tensor element type %d", dtype)
	}
}

// NewEmptyTensorWithMemoryInfo allocates an uninitialized tensor using the
// shared allocator bound to memInfo. For an EP device memory info (for example
// EPDevice.MemoryInfo(DeviceMemoryTypeDefault)) the buffer lives in device
// memory, which allows IoBinding to write decoder outputs directly into a
// preallocated KV cache without a host round-trip.
func (e *Engine) NewEmptyTensorWithMemoryInfo(shape []int64, dtype TensorElementDataType, memInfo *MemoryInfo) (*Value, error) {
	if e == nil || e.funcs == nil || e.envHandle == 0 {
		return nil, fmt.Errorf("NewEmptyTensorWithMemoryInfo: engine is nil or destroyed")
	}
	if memInfo == nil || memInfo.engine != e || memInfo.handle == 0 {
		return nil, fmt.Errorf("NewEmptyTensorWithMemoryInfo: invalid or foreign MemoryInfo")
	}
	if e.funcs.createTensorAsOrtValue == nil || e.funcs.getSharedAllocator == nil {
		return nil, fmt.Errorf("NewEmptyTensorWithMemoryInfo requires ONNX Runtime 1.23+ (current API version: %d)", e.version)
	}
	var allocator AllocatorHandle
	status := e.funcs.getSharedAllocator(e.envHandle, memInfo.handle, &allocator)
	if err := e.checkStatus(status); err != nil {
		return nil, fmt.Errorf("NewEmptyTensorWithMemoryInfo: get shared allocator: %w", err)
	}
	if allocator == 0 {
		return nil, fmt.Errorf("NewEmptyTensorWithMemoryInfo: shared allocator is nil")
	}
	var shapePtr *int64
	if len(shape) > 0 {
		shapePtr = &shape[0]
	}
	var h ValueHandle
	status = e.funcs.createTensorAsOrtValue(allocator, shapePtr, uintptr(len(shape)), dtype, &h)
	runtime.KeepAlive(shape)
	if err := e.checkStatus(status); err != nil {
		return nil, fmt.Errorf("NewEmptyTensorWithMemoryInfo(shape=%v dtype=%d): %w", shape, dtype, err)
	}
	return &Value{handle: h, engine: e}, nil
}

// NewTensorView creates a non-owning tensor view over dataPtr with the given
// shape/dtype and memory info. The caller must keep the underlying buffer alive
// until the returned Value is destroyed. byteLen must equal the tensor's byte
// size. This is used to copy contiguous slices (for example KV heads when
// growing a capacity-sized cache) without allocating temporary tensors.
func (e *Engine) NewTensorView(memInfo *MemoryInfo, shape []int64, dtype TensorElementDataType, dataPtr unsafe.Pointer, byteLen uintptr) (*Value, error) {
	if e == nil || e.funcs == nil || e.envHandle == 0 {
		return nil, fmt.Errorf("NewTensorView: engine is nil or destroyed")
	}
	if memInfo == nil || memInfo.engine != e || memInfo.handle == 0 {
		return nil, fmt.Errorf("NewTensorView: invalid or foreign MemoryInfo")
	}
	if e.funcs.createTensorWithDataAsOrtValue == nil {
		return nil, fmt.Errorf("NewTensorView: CreateTensorWithDataAsOrtValue unavailable")
	}
	if dataPtr == nil && byteLen > 0 {
		return nil, fmt.Errorf("NewTensorView: nil data pointer with byteLen=%d", byteLen)
	}
	if len(shape) == 0 {
		return nil, fmt.Errorf("NewTensorView: empty shape")
	}
	shapePtr := &shape[0]
	var h ValueHandle
	status := e.funcs.createTensorWithDataAsOrtValue(memInfo.handle, dataPtr, byteLen, shapePtr, uintptr(len(shape)), dtype, &h)
	runtime.KeepAlive(shape)
	if err := e.checkStatus(status); err != nil {
		return nil, fmt.Errorf("NewTensorView(shape=%v dtype=%d): %w", shape, dtype, err)
	}
	return &Value{handle: h, engine: e}, nil
}

// CopyTensors copies tensors between devices using OrtApi::CopyTensors. All
// source and destination tensors must have matching shapes and element types,
// and all sources must belong to one device and all destinations to one device.
// ORT 1.32 returns NOT_IMPLEMENTED for CPU->CPU transfers (host buffers are
// copied directly by callers). Requires ONNX Runtime 1.23+.
func (e *Engine) CopyTensors(src, dst []*Value) error {
	if e == nil || e.funcs == nil || e.envHandle == 0 {
		return fmt.Errorf("CopyTensors: engine is nil or destroyed")
	}
	if e.funcs.copyTensors == nil {
		return fmt.Errorf("CopyTensors requires ONNX Runtime 1.23+ (current API version: %d)", e.version)
	}
	if len(src) == 0 || len(src) != len(dst) {
		return fmt.Errorf("CopyTensors: source/destination count mismatch (%d vs %d)", len(src), len(dst))
	}
	srcHandles := make([]ValueHandle, len(src))
	dstHandles := make([]ValueHandle, len(dst))
	for i := range src {
		if src[i] == nil || src[i].engine != e || src[i].handle == 0 {
			return fmt.Errorf("CopyTensors: invalid source value at index %d", i)
		}
		if dst[i] == nil || dst[i].engine != e || dst[i].handle == 0 {
			return fmt.Errorf("CopyTensors: invalid destination value at index %d", i)
		}
		srcHandles[i] = src[i].handle
		dstHandles[i] = dst[i].handle
	}
	status := e.funcs.copyTensors(
		e.envHandle,
		&srcHandles[0], &dstHandles[0],
		nil, uintptr(len(src)),
	)
	runtime.KeepAlive(src)
	runtime.KeepAlive(dst)
	runtime.KeepAlive(srcHandles)
	runtime.KeepAlive(dstHandles)
	if err := e.checkStatus(status); err != nil {
		return fmt.Errorf("CopyTensors: %w", err)
	}
	return nil
}

// DataPointer returns the raw pointer to the tensor's backing storage. For
// device tensors this is a device pointer and must only be used with memory
// info/views for the same device. The pointer is valid until the Value is
// destroyed.
func (v *Value) DataPointer() (unsafe.Pointer, error) {
	if err := v.valid(); err != nil {
		return nil, fmt.Errorf("DataPointer: invalid or destroyed Value")
	}
	if v.engine.funcs.getTensorMutableData == nil {
		return nil, fmt.Errorf("DataPointer: unavailable in this ONNX Runtime build")
	}
	var ptr unsafe.Pointer
	status := v.engine.funcs.getTensorMutableData(v.handle, &ptr)
	if err := v.engine.checkStatus(status); err != nil {
		return nil, fmt.Errorf("DataPointer: %w", err)
	}
	if ptr == nil {
		count, err := v.GetElementCount()
		if err == nil && count > 0 {
			return nil, fmt.Errorf("DataPointer: nil pointer with elementCount=%d", count)
		}
	}
	return ptr, nil
}
