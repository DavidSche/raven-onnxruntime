package ort

import (
	"fmt"
	"runtime"
	"sync"
	"unsafe"
)

// MemoryInfo describes the location/allocator of an ORT tensor. Objects
// returned by Session.InputMemoryInfos/OutputMemoryInfos and
// Engine.DefaultCPUMemoryInfo are borrowed (owned == false) and stay valid for
// the lifetime of their owning Session/Engine; Destroy is a no-op for them.
// Objects created with Engine.CreateMemoryInfo/CreateCPUMemoryInfo are owned by
// the caller and must be released with Destroy.
type MemoryInfo struct {
	handle      MemoryInfoHandle
	engine      *Engine
	owned       bool
	destroyOnce sync.Once
}

// MemoryInfoDeviceType mirrors OrtMemoryInfoDeviceType.
type MemoryInfoDeviceType int32

const (
	MemoryInfoDeviceTypeCPU  MemoryInfoDeviceType = 0
	MemoryInfoDeviceTypeGPU  MemoryInfoDeviceType = 1
	MemoryInfoDeviceTypeFPGA MemoryInfoDeviceType = 2
	MemoryInfoDeviceTypeNPU  MemoryInfoDeviceType = 3
)

// CreateMemoryInfo creates an owned OrtMemoryInfo.
func (e *Engine) CreateMemoryInfo(name string, allocType AllocatorType, id int32, memType MemType) (*MemoryInfo, error) {
	if e == nil || e.funcs == nil {
		return nil, fmt.Errorf("CreateMemoryInfo: nil engine")
	}
	if e.funcs.createMemoryInfo == nil {
		return nil, fmt.Errorf("CreateMemoryInfo: unavailable in this ONNX Runtime build")
	}
	namePtr, err := stringToCString(name)
	if err != nil {
		return nil, fmt.Errorf("CreateMemoryInfo: %w", err)
	}
	var h MemoryInfoHandle
	status := e.funcs.createMemoryInfo(namePtr, allocType, id, memType, &h)
	runtime.KeepAlive(namePtr)
	if err := e.checkStatus(status); err != nil {
		return nil, fmt.Errorf("CreateMemoryInfo(%q): %w", name, err)
	}
	return &MemoryInfo{handle: h, engine: e, owned: true}, nil
}

// CreateCPUMemoryInfo creates an owned CPU OrtMemoryInfo.
func (e *Engine) CreateCPUMemoryInfo(allocType AllocatorType, memType MemType) (*MemoryInfo, error) {
	if e == nil || e.funcs == nil {
		return nil, fmt.Errorf("CreateCPUMemoryInfo: nil engine")
	}
	if e.funcs.createCpuMemoryInfo == nil {
		return nil, fmt.Errorf("CreateCPUMemoryInfo: unavailable in this ONNX Runtime build")
	}
	var h MemoryInfoHandle
	status := e.funcs.createCpuMemoryInfo(allocType, memType, &h)
	if err := e.checkStatus(status); err != nil {
		return nil, fmt.Errorf("CreateCPUMemoryInfo: %w", err)
	}
	return &MemoryInfo{handle: h, engine: e, owned: true}, nil
}

// DefaultCPUMemoryInfo returns a borrowed CPU MemoryInfo owned by the engine.
// It is intended for BindOutputToDevice when a host-readable output is needed.
func (e *Engine) DefaultCPUMemoryInfo() *MemoryInfo {
	if e == nil || e.funcs == nil || e.memInfo == 0 {
		return nil
	}
	return &MemoryInfo{handle: e.memInfo, engine: e}
}

// Destroy releases an owned MemoryInfo. Borrowed MemoryInfos are not freed.
func (m *MemoryInfo) Destroy() {
	if m == nil || !m.owned {
		return
	}
	m.destroyOnce.Do(func() {
		if m.handle != 0 {
			if m.engine != nil && m.engine.funcs != nil && m.engine.funcs.releaseMemoryInfo != nil {
				m.engine.funcs.releaseMemoryInfo(m.handle)
			}
			m.handle = 0
		}
	})
}

func (m *MemoryInfo) valid() error {
	if m == nil || m.engine == nil || m.handle == 0 || m.engine.funcs == nil {
		return fmt.Errorf("invalid or destroyed MemoryInfo")
	}
	return nil
}

// Name returns the OrtMemoryInfo name (for example "Cpu" or "Cuda").
func (m *MemoryInfo) Name() (string, error) {
	if err := m.valid(); err != nil {
		return "", err
	}
	if m.engine.funcs.memoryInfoGetName == nil {
		return "", fmt.Errorf("MemoryInfo.Name: unavailable in this ONNX Runtime build")
	}
	var out *byte
	status := m.engine.funcs.memoryInfoGetName(m.handle, &out)
	if err := m.engine.checkStatus(status); err != nil {
		return "", err
	}
	return cStringToString(out), nil
}

// ID returns the device id stored in the OrtMemoryInfo.
func (m *MemoryInfo) ID() (int32, error) {
	if err := m.valid(); err != nil {
		return 0, err
	}
	if m.engine.funcs.memoryInfoGetId == nil {
		return 0, fmt.Errorf("MemoryInfo.ID: unavailable in this ONNX Runtime build")
	}
	var id int32
	status := m.engine.funcs.memoryInfoGetId(m.handle, &id)
	if err := m.engine.checkStatus(status); err != nil {
		return 0, err
	}
	return id, nil
}

// MemType returns the OrtMemType stored in the OrtMemoryInfo.
func (m *MemoryInfo) MemType() (MemType, error) {
	if err := m.valid(); err != nil {
		return 0, err
	}
	if m.engine.funcs.memoryInfoGetMemType == nil {
		return 0, fmt.Errorf("MemoryInfo.MemType: unavailable in this ONNX Runtime build")
	}
	var mt MemType
	status := m.engine.funcs.memoryInfoGetMemType(m.handle, &mt)
	if err := m.engine.checkStatus(status); err != nil {
		return 0, err
	}
	return mt, nil
}

// AllocatorType returns the OrtAllocatorType stored in the OrtMemoryInfo.
func (m *MemoryInfo) AllocatorType() (AllocatorType, error) {
	if err := m.valid(); err != nil {
		return 0, err
	}
	if m.engine.funcs.memoryInfoGetType == nil {
		return 0, fmt.Errorf("MemoryInfo.AllocatorType: unavailable in this ONNX Runtime build")
	}
	var at AllocatorType
	status := m.engine.funcs.memoryInfoGetType(m.handle, &at)
	if err := m.engine.checkStatus(status); err != nil {
		return 0, err
	}
	return at, nil
}

// DeviceType returns the OrtMemoryInfoDeviceType (CPU/GPU/FPGA/NPU).
func (m *MemoryInfo) DeviceType() (MemoryInfoDeviceType, error) {
	if err := m.valid(); err != nil {
		return 0, err
	}
	if m.engine.funcs.memoryInfoGetDeviceType == nil {
		return 0, fmt.Errorf("MemoryInfo.DeviceType: unavailable in this ONNX Runtime build")
	}
	var dt MemoryInfoDeviceType
	m.engine.funcs.memoryInfoGetDeviceType(m.handle, &dt)
	return dt, nil
}

// MemoryInfo returns a borrowed MemoryInfo for the tensor's backing storage.
func (v *Value) MemoryInfo() (*MemoryInfo, error) {
	if err := v.valid(); err != nil {
		return nil, fmt.Errorf("MemoryInfo: invalid or destroyed Value")
	}
	if v.engine.funcs.getTensorMemoryInfo == nil {
		return nil, fmt.Errorf("MemoryInfo: unavailable in this ONNX Runtime build")
	}
	var h MemoryInfoHandle
	status := v.engine.funcs.getTensorMemoryInfo(v.handle, &h)
	if err := v.engine.checkStatus(status); err != nil {
		return nil, err
	}
	if h == 0 {
		return nil, fmt.Errorf("MemoryInfo: ORT returned nil memory info")
	}
	return &MemoryInfo{handle: h, engine: v.engine}, nil
}

func (s *Session) ioMemoryInfos(output bool) ([]*MemoryInfo, error) {
	if err := s.valid(); err != nil {
		return nil, fmt.Errorf("Session memory info: %w", err)
	}
	var fn func(SessionHandle, *MemoryInfoHandle, uintptr) StatusHandle
	names := s.InputNames
	if output {
		fn = s.engine.funcs.sessionGetMemoryInfoForOutputs
		names = s.OutputNames
	} else {
		fn = s.engine.funcs.sessionGetMemoryInfoForInputs
	}
	if fn == nil {
		return nil, fmt.Errorf("Session memory info requires ONNX Runtime 1.23+ (current API version: %d)", s.engine.version)
	}
	n := len(names)
	if n == 0 {
		return []*MemoryInfo{}, nil
	}
	handles := make([]MemoryInfoHandle, n)
	status := fn(s.handle, &handles[0], uintptr(n))
	if err := s.engine.checkStatus(status); err != nil {
		return nil, err
	}
	out := make([]*MemoryInfo, n)
	for i, h := range handles {
		if h == 0 {
			return nil, fmt.Errorf("Session memory info for %q is nil", names[i])
		}
		out[i] = &MemoryInfo{handle: h, engine: s.engine}
	}
	return out, nil
}

// InputMemoryInfos returns borrowed MemoryInfo entries in InputNames order.
// Requires ORT 1.23+.
func (s *Session) InputMemoryInfos() ([]*MemoryInfo, error) { return s.ioMemoryInfos(false) }

// OutputMemoryInfos returns borrowed MemoryInfo entries in OutputNames order.
// Requires ORT 1.23+.
func (s *Session) OutputMemoryInfos() ([]*MemoryInfo, error) { return s.ioMemoryInfos(true) }

// IoBinding binds concrete OrtValue inputs and output locations to a Session so
// RunWithBinding can keep device outputs on the execution provider without
// copying them through host memory between runs.
type IoBinding struct {
	handle      IoBindingHandle
	engine      *Engine
	session     *Session
	destroyOnce sync.Once
}

// NewIoBinding creates an IoBinding for this session.
func (s *Session) NewIoBinding() (*IoBinding, error) {
	if err := s.valid(); err != nil {
		return nil, fmt.Errorf("NewIoBinding: %w", err)
	}
	if s.engine.funcs.createIoBinding == nil {
		return nil, fmt.Errorf("NewIoBinding: unavailable in this ONNX Runtime build")
	}
	var h IoBindingHandle
	status := s.engine.funcs.createIoBinding(s.handle, &h)
	if err := s.engine.checkStatus(status); err != nil {
		return nil, fmt.Errorf("NewIoBinding: %w", err)
	}
	return &IoBinding{handle: h, engine: s.engine, session: s}, nil
}

func (b *IoBinding) valid() error {
	if b == nil || b.engine == nil || b.handle == 0 || b.engine.funcs == nil {
		return fmt.Errorf("invalid or destroyed IoBinding")
	}
	return nil
}

// BindInput binds val to input name. The binding does not take ownership of
// val; the caller must keep it alive until the next run completes.
func (b *IoBinding) BindInput(name string, val *Value) error {
	if err := b.valid(); err != nil {
		return err
	}
	if name == "" {
		return fmt.Errorf("BindInput: tensor name cannot be empty")
	}
	if val == nil || val.engine != b.engine || val.handle == 0 {
		return fmt.Errorf("BindInput(%q): invalid, destroyed, or foreign Value", name)
	}
	if b.engine.funcs.bindInput == nil {
		return fmt.Errorf("BindInput: unavailable in this ONNX Runtime build")
	}
	cname, err := stringToCString(name)
	if err != nil {
		return err
	}
	status := b.engine.funcs.bindInput(b.handle, cname, val.handle)
	runtime.KeepAlive(cname)
	if err := b.engine.checkStatus(status); err != nil {
		return fmt.Errorf("BindInput(%q): %w", name, err)
	}
	return nil
}

// BindOutput binds val as a preallocated output for name. The caller retains
// ownership of val and must keep it alive through the run.
func (b *IoBinding) BindOutput(name string, val *Value) error {
	if err := b.valid(); err != nil {
		return err
	}
	if name == "" {
		return fmt.Errorf("BindOutput: tensor name cannot be empty")
	}
	if val == nil || val.engine != b.engine || val.handle == 0 {
		return fmt.Errorf("BindOutput(%q): invalid, destroyed, or foreign Value", name)
	}
	if b.engine.funcs.bindOutput == nil {
		return fmt.Errorf("BindOutput: unavailable in this ONNX Runtime build")
	}
	cname, err := stringToCString(name)
	if err != nil {
		return err
	}
	status := b.engine.funcs.bindOutput(b.handle, cname, val.handle)
	runtime.KeepAlive(cname)
	if err := b.engine.checkStatus(status); err != nil {
		return fmt.Errorf("BindOutput(%q): %w", name, err)
	}
	return nil
}

// BindOutputToDevice binds output name to be allocated on the device described
// by memInfo (for dynamic-shape outputs such as KV caches).
func (b *IoBinding) BindOutputToDevice(name string, memInfo *MemoryInfo) error {
	if err := b.valid(); err != nil {
		return err
	}
	if name == "" {
		return fmt.Errorf("BindOutputToDevice: tensor name cannot be empty")
	}
	if memInfo == nil || memInfo.engine != b.engine || memInfo.handle == 0 {
		return fmt.Errorf("BindOutputToDevice(%q): invalid or foreign MemoryInfo", name)
	}
	if b.engine.funcs.bindOutputToDevice == nil {
		return fmt.Errorf("BindOutputToDevice: unavailable in this ONNX Runtime build")
	}
	cname, err := stringToCString(name)
	if err != nil {
		return err
	}
	status := b.engine.funcs.bindOutputToDevice(b.handle, cname, memInfo.handle)
	runtime.KeepAlive(cname)
	if err := b.engine.checkStatus(status); err != nil {
		return fmt.Errorf("BindOutputToDevice(%q): %w", name, err)
	}
	return nil
}

// ClearBoundInputs removes all input bindings from the IoBinding.
func (b *IoBinding) ClearBoundInputs() {
	if b.valid() != nil || b.engine.funcs.clearBoundInputs == nil {
		return
	}
	b.engine.funcs.clearBoundInputs(b.handle)
}

// ClearBoundOutputs removes all output bindings from the IoBinding.
func (b *IoBinding) ClearBoundOutputs() {
	if b.valid() != nil || b.engine.funcs.clearBoundOutputs == nil {
		return
	}
	b.engine.funcs.clearBoundOutputs(b.handle)
}

// SynchronizeBoundInputs asks the provider to synchronize bound inputs. It is
// provider-specific and may be a no-op (for example on CPU).
func (b *IoBinding) SynchronizeBoundInputs() error {
	if err := b.valid(); err != nil {
		return err
	}
	if b.engine.funcs.synchronizeBoundInputs == nil {
		return fmt.Errorf("SynchronizeBoundInputs: unavailable in this ONNX Runtime build")
	}
	if err := b.engine.checkStatus(b.engine.funcs.synchronizeBoundInputs(b.handle)); err != nil {
		return fmt.Errorf("SynchronizeBoundInputs: %w", err)
	}
	return nil
}

// SynchronizeBoundOutputs asks the provider to synchronize bound outputs.
func (b *IoBinding) SynchronizeBoundOutputs() error {
	if err := b.valid(); err != nil {
		return err
	}
	if b.engine.funcs.synchronizeBoundOutputs == nil {
		return fmt.Errorf("SynchronizeBoundOutputs: unavailable in this ONNX Runtime build")
	}
	if err := b.engine.checkStatus(b.engine.funcs.synchronizeBoundOutputs(b.handle)); err != nil {
		return fmt.Errorf("SynchronizeBoundOutputs: %w", err)
	}
	return nil
}

// Run executes the session using the current bindings and no RunOptions.
func (b *IoBinding) Run() error { return b.RunWithOptions(nil) }

// RunWithOptions executes the session using the current bindings and optional
// RunOptions (for example profiling). A nil opts is equivalent to Run.
func (b *IoBinding) RunWithOptions(opts *RunOptions) error {
	if err := b.valid(); err != nil {
		return err
	}
	if b.engine.funcs.runWithBinding == nil {
		return fmt.Errorf("IoBinding run: unavailable in this ONNX Runtime build")
	}
	if b.session == nil || b.session.handle == 0 {
		return fmt.Errorf("IoBinding run: invalid or destroyed Session")
	}
	var ro RunOptionsHandle
	if opts != nil {
		if opts.engine != b.engine {
			return fmt.Errorf("IoBinding run: RunOptions belongs to a different engine")
		}
		if opts.handle == 0 {
			return fmt.Errorf("IoBinding run: RunOptions has been destroyed")
		}
		ro = opts.handle
	}
	if err := b.engine.checkStatus(b.engine.funcs.runWithBinding(b.session.handle, ro, b.handle)); err != nil {
		return fmt.Errorf("session run with binding failed: %w", err)
	}
	return nil
}

// BoundOutputNames returns the bound output names in binding order.
func (b *IoBinding) BoundOutputNames() ([]string, error) {
	if err := b.valid(); err != nil {
		return nil, err
	}
	if b.engine.funcs.getBoundOutputNames == nil || b.engine.funcs.getAllocatorWithDefaultOptions == nil || b.engine.funcs.allocatorFree == nil {
		return nil, fmt.Errorf("BoundOutputNames: unavailable in this ONNX Runtime build")
	}
	var alloc AllocatorHandle
	status := b.engine.funcs.getAllocatorWithDefaultOptions(&alloc)
	if err := b.engine.checkStatus(status); err != nil {
		return nil, fmt.Errorf("BoundOutputNames: get default allocator: %w", err)
	}
	var buf *byte
	var lengths *uintptr
	var count uintptr
	status = b.engine.funcs.getBoundOutputNames(b.handle, alloc, &buf, &lengths, &count)
	if err := b.engine.checkStatus(status); err != nil {
		return nil, fmt.Errorf("BoundOutputNames: %w", err)
	}
	if count == 0 {
		return []string{}, nil
	}
	defer func() {
		if buf != nil {
			b.engine.funcs.allocatorFree(alloc, unsafe.Pointer(buf))
		}
		if lengths != nil {
			b.engine.funcs.allocatorFree(alloc, unsafe.Pointer(lengths))
		}
	}()
	if buf == nil || lengths == nil {
		return nil, fmt.Errorf("BoundOutputNames: ORT returned nil buffer with count=%d", count)
	}
	lens := unsafe.Slice(lengths, int(count))
	base := unsafe.Pointer(buf)
	offset := uintptr(0)
	names := make([]string, int(count))
	for i, l := range lens {
		names[i] = string(unsafe.Slice((*byte)(unsafe.Add(base, offset)), l))
		offset += l
	}
	return names, nil
}

// BoundOutputValues returns the output values produced by the last bound run.
// The returned Values are owned by the caller and must each be destroyed.
func (b *IoBinding) BoundOutputValues() ([]*Value, error) {
	if err := b.valid(); err != nil {
		return nil, err
	}
	if b.engine.funcs.getBoundOutputValues == nil || b.engine.funcs.getAllocatorWithDefaultOptions == nil || b.engine.funcs.allocatorFree == nil {
		return nil, fmt.Errorf("BoundOutputValues: unavailable in this ONNX Runtime build")
	}
	var alloc AllocatorHandle
	status := b.engine.funcs.getAllocatorWithDefaultOptions(&alloc)
	if err := b.engine.checkStatus(status); err != nil {
		return nil, fmt.Errorf("BoundOutputValues: get default allocator: %w", err)
	}
	var valsPtr unsafe.Pointer
	var count uintptr
	status = b.engine.funcs.getBoundOutputValues(b.handle, alloc, &valsPtr, &count)
	if err := b.engine.checkStatus(status); err != nil {
		return nil, fmt.Errorf("BoundOutputValues: %w", err)
	}
	if count == 0 {
		return []*Value{}, nil
	}
	if valsPtr == nil {
		return nil, fmt.Errorf("BoundOutputValues: ORT returned nil output array with count=%d", count)
	}
	handles := unsafe.Slice((*ValueHandle)(valsPtr), int(count))
	out := make([]*Value, int(count))
	for i, h := range handles {
		out[i] = &Value{handle: h, engine: b.engine}
	}
	b.engine.funcs.allocatorFree(alloc, valsPtr)
	return out, nil
}

// Destroy releases the IoBinding. It is safe to call multiple times. Bound
// output Values obtained from BoundOutputValues remain owned by the caller.
func (b *IoBinding) Destroy() {
	if b == nil {
		return
	}
	b.destroyOnce.Do(func() {
		if b.handle != 0 {
			if b.engine != nil && b.engine.funcs != nil && b.engine.funcs.releaseIoBinding != nil {
				b.engine.funcs.releaseIoBinding(b.handle)
			}
			b.handle = 0
		}
	})
}
