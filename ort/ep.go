package ort

import (
	"fmt"
	"runtime"
	"unsafe"
)

// EPDevice describes one ONNX Runtime execution-provider device exposed by
// GetEpDevices. The underlying native pointer is intentionally unexported so
// callers outside package ort cannot use it after the Engine is destroyed.
type EPDevice struct {
	engine       *Engine
	handle       unsafe.Pointer
	EPName       string
	EPVendor     string
	HardwareType int32
	VendorID     uint32
	DeviceID     uint32
	TotalMem     uint64
	FreeMem      uint64
	MemCapError  string
}

// HardwareTypeName returns a human-readable hardware device type.
func (d *EPDevice) HardwareTypeName() string {
	if d == nil {
		return ""
	}
	switch d.HardwareType {
	case 0:
		return "CPU"
	case 1:
		return "GPU"
	case 2:
		return "NPU"
	default:
		return fmt.Sprintf("unknown(%d)", d.HardwareType)
	}
}

// MemoryInfo returns a borrowed MemoryInfo describing memory of memType on
// this EP device. DeviceMemoryTypeDefault selects the device's primary
// accelerator memory (for CUDA, GPU memory); DeviceMemoryTypeHostAccessible
// selects host-accessible memory managed by the EP. The returned MemoryInfo is
// valid while the Engine is alive and must not be destroyed by the caller.
func (d *EPDevice) MemoryInfo(memType DeviceMemoryType) (*MemoryInfo, error) {
	if d == nil || d.engine == nil || d.handle == nil {
		return nil, fmt.Errorf("EPDevice.MemoryInfo: nil EP device")
	}
	if d.engine.funcs == nil {
		return nil, fmt.Errorf("EPDevice.MemoryInfo: engine is nil or destroyed")
	}
	if d.engine.funcs.epDeviceMemoryInfo == nil {
		return nil, fmt.Errorf("EPDevice.MemoryInfo requires ONNX Runtime 1.23+ (current API version: %d)", d.engine.version)
	}
	ptr := d.engine.funcs.epDeviceMemoryInfo(d.handle, memType)
	if ptr == nil {
		return nil, fmt.Errorf("EPDevice.MemoryInfo: EP %q returned nil memory info for type %d", d.EPName, memType)
	}
	return &MemoryInfo{handle: MemoryInfoHandle(uintptr(ptr)), engine: d.engine}, nil
}

func (e *Engine) requireEPFuncs() error {
	if e == nil || e.funcs == nil {
		return fmt.Errorf("execution provider device APIs: nil engine")
	}
	if e.funcs.getEpDevices == nil || e.funcs.sessionOptionsAppendExecutionProviderV2 == nil || e.funcs.epDeviceEpName == nil {
		return fmt.Errorf("execution provider device APIs require ONNX Runtime 1.22+ (current API version: %d)", e.version)
	}
	return nil
}

// RegisterExecutionProviderLibrary registers a shared execution-provider
// library (for example onnxruntime_providers_cuda.dll) with the runtime
// environment. The registration name is a caller-chosen identifier.
func (e *Engine) RegisterExecutionProviderLibrary(name, path string) error {
	if e == nil || e.funcs == nil {
		return fmt.Errorf("RegisterExecutionProviderLibrary: nil engine")
	}
	if e.funcs.registerExecutionProviderLibrary == nil {
		return fmt.Errorf("RegisterExecutionProviderLibrary requires ONNX Runtime 1.22+ (current API version: %d)", e.version)
	}
	if name == "" {
		return fmt.Errorf("RegisterExecutionProviderLibrary: empty registration name")
	}
	if path == "" {
		return fmt.Errorf("RegisterExecutionProviderLibrary: empty library path")
	}
	namePtr, err := stringToCString(name)
	if err != nil {
		return err
	}
	pathPtr, err := stringToPathPtr(path)
	if err != nil {
		return err
	}
	status := e.funcs.registerExecutionProviderLibrary(e.envHandle, namePtr, pathPtr)
	runtime.KeepAlive(namePtr)
	runtime.KeepAlive(pathPtr)
	if err := e.checkStatus(status); err != nil {
		return fmt.Errorf("register execution provider library %q (%s): %w", name, path, err)
	}
	return nil
}

// UnregisterExecutionProviderLibrary unregisters a provider library previously
// registered with RegisterExecutionProviderLibrary. No session may still use
// factories created by that library.
func (e *Engine) UnregisterExecutionProviderLibrary(name string) error {
	if e == nil || e.funcs == nil {
		return fmt.Errorf("UnregisterExecutionProviderLibrary: nil engine")
	}
	if e.funcs.unregisterExecutionProviderLibrary == nil {
		return fmt.Errorf("UnregisterExecutionProviderLibrary requires ONNX Runtime 1.22+ (current API version: %d)", e.version)
	}
	namePtr, err := stringToCString(name)
	if err != nil {
		return err
	}
	status := e.funcs.unregisterExecutionProviderLibrary(e.envHandle, namePtr)
	runtime.KeepAlive(namePtr)
	if err := e.checkStatus(status); err != nil {
		return fmt.Errorf("unregister execution provider library %q: %w", name, err)
	}
	return nil
}

// GetEPDevices returns all execution-provider devices currently visible to
// the runtime environment. RegisterExecutionProviderLibrary must be called
// first for provider libraries that are not already loaded.
func (e *Engine) GetEPDevices() ([]*EPDevice, error) {
	if err := e.requireEPFuncs(); err != nil {
		return nil, err
	}
	var ptr unsafe.Pointer
	var count uintptr
	status := e.funcs.getEpDevices(e.envHandle, &ptr, &count)
	if err := e.checkStatus(status); err != nil {
		return nil, fmt.Errorf("GetEpDevices: %w", err)
	}
	if count == 0 || ptr == nil {
		return []*EPDevice{}, nil
	}
	raw := unsafe.Slice((*unsafe.Pointer)(ptr), int(count))
	out := make([]*EPDevice, 0, len(raw))
	for _, h := range raw {
		if h == nil {
			continue
		}
		d := &EPDevice{
			engine: e,
			handle: h,
			EPName: cStringToString(e.funcs.epDeviceEpName(h)),
		}
		if e.funcs.epDeviceEpVendor != nil {
			d.EPVendor = cStringToString(e.funcs.epDeviceEpVendor(h))
		}
		if e.funcs.epDeviceDevice != nil {
			if hw := e.funcs.epDeviceDevice(h); hw != nil {
				if e.funcs.hardwareDeviceType != nil {
					d.HardwareType = e.funcs.hardwareDeviceType(hw)
				}
				if e.funcs.hardwareDeviceVendorID != nil {
					d.VendorID = e.funcs.hardwareDeviceVendorID(hw)
				}
				if e.funcs.hardwareDeviceDeviceID != nil {
					d.DeviceID = e.funcs.hardwareDeviceDeviceID(hw)
				}
			}
		}
		if e.funcs.getEpDeviceMemoryCapacity != nil {
			var total, free uint64
			st := e.funcs.getEpDeviceMemoryCapacity(h, DeviceMemoryTypeDefault, &total, &free)
			if st != 0 {
				// Querying capacity is informational; CPU EP does not implement it.
				if e.funcs.getErrorCode != nil && e.funcs.getErrorMessage != nil {
					code := e.funcs.getErrorCode(st)
					msg := cStringToString((*byte)(unsafe.Pointer(e.funcs.getErrorMessage(st))))
					d.MemCapError = fmt.Sprintf("onnxruntime error code %d: %s", code, msg)
				} else {
					d.MemCapError = "onnxruntime error querying memory capacity"
				}
				e.funcs.releaseStatus(st)
			} else {
				d.TotalMem = total
				d.FreeMem = free
			}
		}
		out = append(out, d)
	}
	return out, nil
}

// AddConfigEntry sets a session configuration entry on SessionOptions (for
// example "session.disable_cpu_ep_fallback" = "1").
func (o *SessionOptions) AddConfigEntry(key, value string) error {
	if err := o.valid(); err != nil {
		return fmt.Errorf("AddConfigEntry: %w", err)
	}
	if o.engine.funcs.addSessionConfigEntry == nil {
		return fmt.Errorf("AddSessionConfigEntry is unavailable in this ONNX Runtime build")
	}
	if key == "" {
		return fmt.Errorf("AddConfigEntry: empty key")
	}
	kptr, err := stringToCString(key)
	if err != nil {
		return err
	}
	vptr, err := stringToCString(value)
	if err != nil {
		return err
	}
	status := o.engine.funcs.addSessionConfigEntry(o.handle, kptr, vptr)
	runtime.KeepAlive(kptr)
	runtime.KeepAlive(vptr)
	if err := o.engine.checkStatus(status); err != nil {
		return fmt.Errorf("add session config entry %q=%q: %w", key, value, err)
	}
	return nil
}

// AppendExecutionProviderV2 appends the execution provider that owns device to
// the session options using the explicit EP-device API.
func (o *SessionOptions) AppendExecutionProviderV2(device *EPDevice, options map[string]string) error {
	if err := o.valid(); err != nil {
		return fmt.Errorf("AppendExecutionProviderV2: %w", err)
	}
	if err := o.engine.requireEPFuncs(); err != nil {
		return err
	}
	if device == nil || device.handle == nil {
		return fmt.Errorf("AppendExecutionProviderV2: nil EPDevice")
	}
	if device.engine != o.engine {
		return fmt.Errorf("AppendExecutionProviderV2: EPDevice belongs to a different Engine")
	}
	devs := []unsafe.Pointer{device.handle}
	var keyPtrs, valPtrs []*byte
	if len(options) > 0 {
		keys := make([]string, 0, len(options))
		for k := range options {
			keys = append(keys, k)
		}
		// Stable ordering is convenient for diagnostics; map iteration order is
		// acceptable to ORT, but sorting avoids nondeterministic logs.
		for i := 0; i < len(keys); i++ {
			for j := i + 1; j < len(keys); j++ {
				if keys[j] < keys[i] {
					keys[i], keys[j] = keys[j], keys[i]
				}
			}
		}
		keyPtrs = make([]*byte, 0, len(keys))
		valPtrs = make([]*byte, 0, len(keys))
		for _, k := range keys {
			kp, err := stringToCString(k)
			if err != nil {
				return err
			}
			vp, err := stringToCString(options[k])
			if err != nil {
				return err
			}
			keyPtrs = append(keyPtrs, kp)
			valPtrs = append(valPtrs, vp)
		}
	}
	var keysPtr, valsPtr unsafe.Pointer
	if len(keyPtrs) > 0 {
		keysPtr = unsafe.Pointer(&keyPtrs[0])
		valsPtr = unsafe.Pointer(&valPtrs[0])
	}
	status := o.engine.funcs.sessionOptionsAppendExecutionProviderV2(
		o.handle, o.engine.envHandle, unsafe.Pointer(&devs[0]), 1,
		keysPtr, valsPtr, uintptr(len(keyPtrs)),
	)
	runtime.KeepAlive(devs)
	runtime.KeepAlive(keyPtrs)
	runtime.KeepAlive(valPtrs)
	if err := o.engine.checkStatus(status); err != nil {
		return fmt.Errorf("append execution provider %q: %w", device.EPName, err)
	}
	return nil
}

func (s *Session) epDeviceNames(query func(SessionHandle, unsafe.Pointer, uintptr) StatusHandle, count int, kind string) ([]string, error) {
	if err := s.valid(); err != nil {
		return nil, fmt.Errorf("session %s EP devices: %w", kind, err)
	}
	if query == nil {
		return nil, fmt.Errorf("session %s EP devices require ONNX Runtime 1.23+ (current API version: %d)", kind, s.engine.version)
	}
	if count == 0 {
		return []string{}, nil
	}
	if s.engine.funcs.epDeviceEpName == nil {
		return nil, fmt.Errorf("session %s EP devices: epDeviceEpName unavailable in this ONNX Runtime build", kind)
	}
	devs := make([]unsafe.Pointer, count)
	status := query(s.handle, unsafe.Pointer(&devs[0]), uintptr(count))
	if err := s.engine.checkStatus(status); err != nil {
		return nil, fmt.Errorf("session %s EP devices: %w", kind, err)
	}
	names := make([]string, count)
	for i, d := range devs {
		if d != nil {
			names[i] = cStringToString(s.engine.funcs.epDeviceEpName(d))
		}
	}
	return names, nil
}

// EPDeviceNamesForInputs returns the EP name assigned to each session input,
// in SessionGetInputName order ("" if ORT returns nil for an input).
func (s *Session) EPDeviceNamesForInputs() ([]string, error) {
	if err := s.valid(); err != nil {
		return nil, fmt.Errorf("session input EP devices: %w", err)
	}
	count := len(s.InputNames)
	if count == 0 {
		c, err := s.getInputCount()
		if err != nil {
			return nil, err
		}
		count = c
	}
	return s.epDeviceNames(s.engine.funcs.sessionGetEpDeviceForInputs, count, "input")
}

// EPDeviceNamesForOutputs returns the EP name assigned to each session output,
// in SessionGetOutputName order ("" if ORT returns nil for an output).
func (s *Session) EPDeviceNamesForOutputs() ([]string, error) {
	if err := s.valid(); err != nil {
		return nil, fmt.Errorf("session output EP devices: %w", err)
	}
	count := len(s.OutputNames)
	if count == 0 {
		c, err := s.getOutputCount()
		if err != nil {
			return nil, err
		}
		count = c
	}
	return s.epDeviceNames(s.engine.funcs.sessionGetEpDeviceForOutputs, count, "output")
}
