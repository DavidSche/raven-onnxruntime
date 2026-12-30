package ort

import (
	"fmt"
	"math"
	"runtime"
	"unsafe"
)

// ElementType returns the ONNX tensor element type stored in v.
func (v *Value) ElementType() (TensorElementDataType, error) {
	if err := v.valid(); err != nil {
		return TensorElementDataTypeUndefined, fmt.Errorf("element type: invalid or destroyed Value")
	}
	info, err := v.getTypeAndShapeInfo()
	if err != nil {
		return TensorElementDataTypeUndefined, fmt.Errorf("element type: %w", err)
	}
	defer v.engine.funcs.releaseTensorTypeAndShapeInfo(info)
	var dt TensorElementDataType
	status := v.engine.funcs.getTensorElementType(info, &dt)
	if err := v.engine.checkStatus(status); err != nil {
		return TensorElementDataTypeUndefined, fmt.Errorf("element type: %w", err)
	}
	return dt, nil
}

// GetTensorDataFloat32 returns a copy of a tensor's values as []float32. It
// accepts native float32 as well as float16 (elem type 10) and bfloat16
// tensors, widening low-precision values to float32 using IEEE round-to-nearest
// semantics (float16 conversion is exact for every representable value).
func GetTensorDataFloat32(v *Value) ([]float32, error) {
	if err := v.valid(); err != nil {
		return nil, fmt.Errorf("GetTensorDataFloat32: invalid or destroyed Value")
	}
	if v.engine.funcs.getTensorMutableData == nil {
		return nil, fmt.Errorf("GetTensorDataFloat32: unavailable in this ONNX Runtime build")
	}
	dt, err := v.ElementType()
	if err != nil {
		return nil, err
	}
	count, err := v.GetElementCount()
	if err != nil {
		return nil, err
	}
	if count == 0 {
		return []float32{}, nil
	}
	var ptr unsafe.Pointer
	status := v.engine.funcs.getTensorMutableData(v.handle, &ptr)
	if err := v.engine.checkStatus(status); err != nil {
		return nil, fmt.Errorf("GetTensorDataFloat32: get data: %w", err)
	}
	if ptr == nil {
		return nil, fmt.Errorf("GetTensorDataFloat32: nil data pointer with elementCount=%d", count)
	}
	switch dt {
	case TensorElementDataTypeFloat:
		src := unsafe.Slice((*float32)(ptr), count)
		out := make([]float32, count)
		copy(out, src)
		return out, nil
	case TensorElementDataTypeFloat16:
		src := unsafe.Slice((*uint16)(ptr), count)
		out := make([]float32, count)
		for i, bits := range src {
			out[i] = Float16ToFloat32(bits)
		}
		return out, nil
	case TensorElementDataTypeBFloat16:
		src := unsafe.Slice((*uint16)(ptr), count)
		out := make([]float32, count)
		for i, bits := range src {
			out[i] = BFloat16ToFloat32(bits)
		}
		return out, nil
	default:
		return nil, fmt.Errorf("GetTensorDataFloat32: unsupported tensor element type %d", dt)
	}
}

// Float16ToFloat32 widens an IEEE-754 binary16 bit pattern to float32.
func Float16ToFloat32(h uint16) float32 {
	sign := uint32(h>>15) << 31
	exp := uint32((h >> 10) & 0x1f)
	mant := uint32(h & 0x03ff)
	switch exp {
	case 0:
		if mant == 0 {
			return math.Float32frombits(sign)
		}
		// subnormal: normalize into float32 normal range
		exp32 := uint32(127 - 15 + 1)
		for mant&0x0400 == 0 {
			mant <<= 1
			exp32--
		}
		mant &= 0x03ff
		return math.Float32frombits(sign | exp32<<23 | mant<<13)
	case 0x1f:
		return math.Float32frombits(sign | 0xff<<23 | mant<<13)
	default:
		return math.Float32frombits(sign | (exp+112)<<23 | mant<<13)
	}
}

// BFloat16ToFloat32 widens a bfloat16 bit pattern to float32.
func BFloat16ToFloat32(b uint16) float32 {
	return math.Float32frombits(uint32(b) << 16)
}

// Float32ToFloat16 narrows a float32 to IEEE-754 binary16 using round-to-
// nearest ties-to-even, matching NumPy astype(np.float16) / PyTorch .half().
// Values that overflow binary16 become infinities; NaNs become canonical
// quiet NaNs; subnormals are rounded with the same ties-to-even rule.
func Float32ToFloat16(f float32) uint16 {
	const (
		halfSignMask = 0x8000
		halfExpMask  = 0x7c00
		halfMantMask = 0x03ff
	)
	b := math.Float32bits(f)
	sign := uint16((b >> 16) & halfSignMask)
	exp := int((b >> 23) & 0xff)
	mant := b & 0x7fffff
	if exp == 0xff {
		if mant == 0 {
			return sign | halfExpMask // +/-Inf
		}
		// Canonical quiet NaN; input payload/signaling bits are not preserved
		// (binary16 has fewer mantissa bits and ONNX kernels only require NaN).
		return sign | halfExpMask | 0x0200
	}
	halfExp := exp - 127 + 15
	if halfExp >= 0x1f {
		return sign | halfExpMask // overflow -> +/-Inf
	}
	if halfExp <= 0 {
		// Binary16 subnormal (or underflow to zero). Values below 2^-25
		// round to zero; 2^-25 exactly is a tie to even zero.
		if halfExp < -10 {
			return sign
		}
		mant |= 0x800000 // restore implicit leading bit
		shift := uint(14 - halfExp)
		remMask := (uint32(1) << shift) - 1
		rem := mant & remMask
		half := uint32(1) << (shift - 1)
		q := mant >> shift
		if rem > half || (rem == half && (q&1) != 0) {
			q++
		}
		return sign | uint16(q)
	}
	// Normalized value: round 23-bit mantissa to 10 bits with ties-to-even.
	const shift = 13
	m10 := mant >> shift
	rem := mant & ((1 << shift) - 1)
	half := uint32(1) << (shift - 1)
	if rem > half || (rem == half && (m10&1) != 0) {
		m10++
	}
	bits := uint32(halfExp)<<10 | m10
	if bits >= 0x7c00 {
		return sign | halfExpMask // rounding-carry overflow
	}
	return sign | uint16(bits)
}

// NewFloat16TensorFromFloat32 converts data with Float32ToFloat16 and creates
// a float16 tensor. It is a convenience wrapper for callers that own float32
// host buffers (for example images or KV cache buffers).
func (e *Engine) NewFloat16TensorFromFloat32(shape []int64, data []float32) (*Value, error) {
	bits := make([]uint16, len(data))
	for i, v := range data {
		bits[i] = Float32ToFloat16(v)
	}
	return e.NewTensorWithType(shape, TensorElementDataTypeFloat16, bits)
}

// NewFloat16Tensor creates a float16 tensor from IEEE-754 binary16 bit
// patterns. The returned Value owns its copy of the data.
func (e *Engine) NewFloat16Tensor(shape []int64, bits []uint16) (*Value, error) {
	var ptr unsafe.Pointer
	if len(bits) > 0 {
		ptr = unsafe.Pointer(&bits[0])
	}
	return e.finishTypedTensor(shape, TensorElementDataTypeFloat16, 2, len(bits), ptr, bits)
}

// NewTensorWithType creates a typed tensor whose Go data slice matches dtype.
// Supported mappings: Float <- []float32, Float16 <- []uint16 (bit patterns),
// BFloat16 <- []uint16 (bit patterns), Int64 <- []int64, Int32 <- []int32,
// Uint8 <- []uint8, Int8 <- []int8, Bool <- []bool.
func (e *Engine) NewTensorWithType(shape []int64, dtype TensorElementDataType, data any) (*Value, error) {
	var typeSize uintptr
	var dataLen int
	var dataPtr unsafe.Pointer
	switch dtype {
	case TensorElementDataTypeFloat:
		d, ok := data.([]float32)
		if !ok {
			return nil, fmt.Errorf("NewTensorWithType: dtype float32 requires []float32, got %T", data)
		}
		typeSize, dataLen = 4, len(d)
		if len(d) > 0 {
			dataPtr = unsafe.Pointer(&d[0])
		}
		return e.finishTypedTensor(shape, dtype, typeSize, dataLen, dataPtr, d)
	case TensorElementDataTypeFloat16, TensorElementDataTypeBFloat16:
		d, ok := data.([]uint16)
		if !ok {
			return nil, fmt.Errorf("NewTensorWithType: dtype %d requires []uint16 bits, got %T", dtype, data)
		}
		typeSize, dataLen = 2, len(d)
		if len(d) > 0 {
			dataPtr = unsafe.Pointer(&d[0])
		}
		return e.finishTypedTensor(shape, dtype, typeSize, dataLen, dataPtr, d)
	case TensorElementDataTypeInt64:
		d, ok := data.([]int64)
		if !ok {
			return nil, fmt.Errorf("NewTensorWithType: dtype int64 requires []int64, got %T", data)
		}
		typeSize, dataLen = 8, len(d)
		if len(d) > 0 {
			dataPtr = unsafe.Pointer(&d[0])
		}
		return e.finishTypedTensor(shape, dtype, typeSize, dataLen, dataPtr, d)
	case TensorElementDataTypeInt32:
		d, ok := data.([]int32)
		if !ok {
			return nil, fmt.Errorf("NewTensorWithType: dtype int32 requires []int32, got %T", data)
		}
		typeSize, dataLen = 4, len(d)
		if len(d) > 0 {
			dataPtr = unsafe.Pointer(&d[0])
		}
		return e.finishTypedTensor(shape, dtype, typeSize, dataLen, dataPtr, d)
	case TensorElementDataTypeUint8:
		d, ok := data.([]uint8)
		if !ok {
			return nil, fmt.Errorf("NewTensorWithType: dtype uint8 requires []uint8, got %T", data)
		}
		typeSize, dataLen = 1, len(d)
		if len(d) > 0 {
			dataPtr = unsafe.Pointer(&d[0])
		}
		return e.finishTypedTensor(shape, dtype, typeSize, dataLen, dataPtr, d)
	case TensorElementDataTypeInt8:
		d, ok := data.([]int8)
		if !ok {
			return nil, fmt.Errorf("NewTensorWithType: dtype int8 requires []int8, got %T", data)
		}
		typeSize, dataLen = 1, len(d)
		if len(d) > 0 {
			dataPtr = unsafe.Pointer(&d[0])
		}
		return e.finishTypedTensor(shape, dtype, typeSize, dataLen, dataPtr, d)
	case TensorElementDataTypeBool:
		d, ok := data.([]bool)
		if !ok {
			return nil, fmt.Errorf("NewTensorWithType: dtype bool requires []bool, got %T", data)
		}
		typeSize, dataLen = 1, len(d)
		if len(d) > 0 {
			dataPtr = unsafe.Pointer(&d[0])
		}
		return e.finishTypedTensor(shape, dtype, typeSize, dataLen, dataPtr, d)
	default:
		return nil, fmt.Errorf("NewTensorWithType: unsupported tensor element type %d", dtype)
	}
}

func (e *Engine) finishTypedTensor(shape []int64, dtype TensorElementDataType, typeSize uintptr, dataLen int, dataPtr unsafe.Pointer, data any) (*Value, error) {
	if e == nil || e.funcs == nil {
		return nil, fmt.Errorf("create typed tensor: nil engine")
	}
	if e.funcs.createTensorWithDataAsOrtValue == nil {
		return nil, fmt.Errorf("create typed tensor: unavailable in this ONNX Runtime build")
	}
	var shapePtr *int64
	if len(shape) > 0 {
		shapePtr = &shape[0]
	}
	var valHandle ValueHandle
	status := e.funcs.createTensorWithDataAsOrtValue(
		e.memInfo, dataPtr, uintptr(dataLen)*typeSize, shapePtr,
		uintptr(len(shape)), dtype, &valHandle,
	)
	runtime.KeepAlive(data)
	runtime.KeepAlive(shape)
	if err := e.checkStatus(status); err != nil {
		return nil, fmt.Errorf("create typed tensor (dtype=%d len=%d): %w", dtype, dataLen, err)
	}
	return &Value{handle: valHandle, engine: e, dataRef: data}, nil
}

// NewEmptyTensor allocates an uninitialized tensor of the given shape and
// dtype using CreateTensorAsOrtValue. ONNX Runtime does not zero the allocated
// buffer; callers that read it before writing will observe indeterminate
// values. This supports zero-dimension shapes and dtypes without a natural Go
// slice (for example FP16).
func (e *Engine) NewEmptyTensor(shape []int64, dtype TensorElementDataType) (*Value, error) {
	if e == nil || e.funcs == nil {
		return nil, fmt.Errorf("NewEmptyTensor: nil engine")
	}
	if e.funcs.createTensorAsOrtValue == nil {
		return nil, fmt.Errorf("NewEmptyTensor: CreateTensorAsOrtValue unavailable")
	}
	if e.funcs.getAllocatorWithDefaultOptions == nil {
		return nil, fmt.Errorf("NewEmptyTensor: GetAllocatorWithDefaultOptions unavailable")
	}
	var allocator AllocatorHandle
	status := e.funcs.getAllocatorWithDefaultOptions(&allocator)
	if err := e.checkStatus(status); err != nil {
		return nil, fmt.Errorf("NewEmptyTensor: get allocator: %w", err)
	}
	var shapePtr *int64
	if len(shape) > 0 {
		shapePtr = &shape[0]
	}
	var h ValueHandle
	status = e.funcs.createTensorAsOrtValue(allocator, shapePtr, uintptr(len(shape)), dtype, &h)
	runtime.KeepAlive(shape)
	if err := e.checkStatus(status); err != nil {
		return nil, fmt.Errorf("NewEmptyTensor(shape=%v dtype=%d): %w", shape, dtype, err)
	}
	return &Value{handle: h, engine: e}, nil
}
