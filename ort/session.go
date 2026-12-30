package ort

import (
	"fmt"
	"runtime"
	"sync"
	"unsafe"

	"github.com/DavidSche/raven-onnxruntime/ort/ortlog"
)

type Session struct {
	handle              SessionHandle
	engine              *Engine
	InputNames          []string
	OutputNames         []string
	outputNameSlices    [][]byte
	outputNamePtrs      []unsafe.Pointer
	cachedInputNamePtrs sync.Map
	destroyOnce         sync.Once
}

type SessionOptions struct {
	handle      SessionOptionsHandle
	engine      *Engine
	destroyOnce sync.Once
}

func (o *SessionOptions) valid() error {
	if o == nil || o.engine == nil || o.handle == 0 || o.engine.funcs == nil {
		return fmt.Errorf("SessionOptions: invalid or destroyed SessionOptions")
	}
	return nil
}

func (e *Engine) NewSessionOptions() (*SessionOptions, error) {
	if e == nil || e.funcs == nil {
		return nil, fmt.Errorf("NewSessionOptions: nil engine")
	}
	if e.funcs.createSessionOptions == nil {
		return nil, fmt.Errorf("NewSessionOptions: unavailable in this ONNX Runtime build")
	}
	var h SessionOptionsHandle
	status := e.funcs.createSessionOptions(&h)
	if err := e.checkStatus(status); err != nil {
		return nil, err
	}
	return &SessionOptions{handle: h, engine: e}, nil
}

// EnableProfiling enables ONNX Runtime session profiling with the given file
// prefix. The profile JSON is written when the session is destroyed (or when
// SessionEndProfiling is called on the native API).
func (o *SessionOptions) EnableProfiling(prefix string) error {
	if err := o.valid(); err != nil {
		return fmt.Errorf("EnableProfiling: %w", err)
	}
	if prefix == "" {
		return fmt.Errorf("EnableProfiling: empty profile file prefix")
	}
	if o.engine.funcs.enableProfiling == nil {
		return fmt.Errorf("EnableProfiling: unavailable in this ONNX Runtime build")
	}
	p, err := stringToPathPtr(prefix)
	if err != nil {
		return err
	}
	status := o.engine.funcs.enableProfiling(o.handle, p)
	runtime.KeepAlive(p)
	if err := o.engine.checkStatus(status); err != nil {
		return fmt.Errorf("EnableProfiling: %w", err)
	}
	return nil
}

// SetIntraOpNumThreads sets the number of intra-op threads.
func (o *SessionOptions) SetIntraOpNumThreads(num int32) error {
	if err := o.valid(); err != nil {
		return fmt.Errorf("SetIntraOpNumThreads: %w", err)
	}
	if o.engine.funcs.setIntraOpNumThreads == nil {
		return fmt.Errorf("SetIntraOpNumThreads: unavailable in this ONNX Runtime build")
	}
	if err := o.engine.checkStatus(o.engine.funcs.setIntraOpNumThreads(o.handle, num)); err != nil {
		return fmt.Errorf("SetIntraOpNumThreads: %w", err)
	}
	return nil
}

// SetInterOpNumThreads sets the number of inter-op threads.
func (o *SessionOptions) SetInterOpNumThreads(num int32) error {
	if err := o.valid(); err != nil {
		return fmt.Errorf("SetInterOpNumThreads: %w", err)
	}
	if o.engine.funcs.setInterOpNumThreads == nil {
		return fmt.Errorf("SetInterOpNumThreads: unavailable in this ONNX Runtime build")
	}
	if err := o.engine.checkStatus(o.engine.funcs.setInterOpNumThreads(o.handle, num)); err != nil {
		return fmt.Errorf("SetInterOpNumThreads: %w", err)
	}
	return nil
}

// SetExecutionMode sets the session execution mode.
func (o *SessionOptions) SetExecutionMode(mode ExecutionMode) error {
	if err := o.valid(); err != nil {
		return fmt.Errorf("SetExecutionMode: %w", err)
	}
	if o.engine.funcs.setSessionExecutionMode == nil {
		return fmt.Errorf("SetExecutionMode: unavailable in this ONNX Runtime build")
	}
	if err := o.engine.checkStatus(o.engine.funcs.setSessionExecutionMode(o.handle, mode)); err != nil {
		return fmt.Errorf("SetExecutionMode: %w", err)
	}
	return nil
}

// SetMemPattern controls ONNX memory pattern optimization.
func (o *SessionOptions) SetMemPattern(enabled bool) error {
	if err := o.valid(); err != nil {
		return fmt.Errorf("SetMemPattern: %w", err)
	}
	if enabled {
		if o.engine.funcs.enableMemPattern == nil {
			return fmt.Errorf("SetMemPattern: unavailable in this ONNX Runtime build")
		}
		return o.engine.checkStatus(o.engine.funcs.enableMemPattern(o.handle))
	}
	if o.engine.funcs.disableMemPattern == nil {
		return fmt.Errorf("SetMemPattern: unavailable in this ONNX Runtime build")
	}
	return o.engine.checkStatus(o.engine.funcs.disableMemPattern(o.handle))
}

// SetGraphOptimizationLevel sets the graph optimization level.
func (o *SessionOptions) SetGraphOptimizationLevel(level GraphOptimizationLevel) error {
	if err := o.valid(); err != nil {
		return fmt.Errorf("SetGraphOptimizationLevel: %w", err)
	}
	if o.engine.funcs.setSessionGraphOptimizationLevel == nil {
		return fmt.Errorf("SetGraphOptimizationLevel: unavailable in this ONNX Runtime build")
	}
	if err := o.engine.checkStatus(o.engine.funcs.setSessionGraphOptimizationLevel(o.handle, level)); err != nil {
		return fmt.Errorf("SetGraphOptimizationLevel: %w", err)
	}
	return nil
}

// SetCpuMemArena controls the CPU memory arena strategy.
//
//	false: disable memory arena, slightly slower inference, but memory is returned to the OS immediately after Destroy
//	true: enable memory arena, fastest inference, but memory is cached for reuse after Destroy (default)
func (o *SessionOptions) SetCpuMemArena(useArena bool) error {
	if err := o.valid(); err != nil {
		return fmt.Errorf("SetCpuMemArena: %w", err)
	}
	if useArena {
		if o.engine.funcs.enableCpuMemArena == nil {
			return fmt.Errorf("SetCpuMemArena: unavailable in this ONNX Runtime build")
		}
		return o.engine.checkStatus(o.engine.funcs.enableCpuMemArena(o.handle))
	}
	if o.engine.funcs.disableCpuMemArena == nil {
		return fmt.Errorf("SetCpuMemArena: unavailable in this ONNX Runtime build")
	}
	return o.engine.checkStatus(o.engine.funcs.disableCpuMemArena(o.handle))
}

// EndProfiling ends session profiling and returns the path of the profile
// JSON file written by ONNX Runtime. Profiling must have been enabled through
// SessionOptions.EnableProfiling before session creation.
func (s *Session) EndProfiling() (string, error) {
	if err := s.valid(); err != nil {
		return "", fmt.Errorf("EndProfiling: %w", err)
	}
	if s.engine.funcs.sessionEndProfiling == nil {
		return "", fmt.Errorf("EndProfiling is not available in this ONNX Runtime build")
	}
	if s.engine.funcs.getAllocatorWithDefaultOptions == nil || s.engine.funcs.allocatorFree == nil {
		return "", fmt.Errorf("EndProfiling: allocator API unavailable")
	}
	var alloc AllocatorHandle
	if err := s.engine.checkStatus(s.engine.funcs.getAllocatorWithDefaultOptions(&alloc)); err != nil {
		return "", fmt.Errorf("EndProfiling: get default allocator: %w", err)
	}
	var out *byte
	if err := s.engine.checkStatus(s.engine.funcs.sessionEndProfiling(s.handle, alloc, &out)); err != nil {
		return "", fmt.Errorf("EndProfiling: %w", err)
	}
	if out == nil {
		return "", fmt.Errorf("EndProfiling: ONNX Runtime returned an empty profile path")
	}
	path := cStringToString(out)
	if s.engine.funcs.allocatorFree != nil {
		s.engine.funcs.allocatorFree(alloc, unsafe.Pointer(out))
	}
	return path, nil
}

// GetMemPatternEnabled reports whether the memory pattern optimization is enabled
// in the session options. This is the query counterpart to SetMemPattern.
//
// Requires ONNX Runtime 1.27+ (ORT_API_VERSION 27). Returns an error if the
// loaded library does not support this API.
func (o *SessionOptions) GetMemPatternEnabled() (bool, error) {
	if err := o.valid(); err != nil {
		return false, fmt.Errorf("GetMemPatternEnabled: %w", err)
	}
	if o.engine.funcs.getMemPatternEnabled == nil {
		return false, fmt.Errorf("GetMemPatternEnabled requires ONNX Runtime 1.27+ (current API version: %d)", o.engine.version)
	}
	var enabled int32
	status := o.engine.funcs.getMemPatternEnabled(o.handle, &enabled)
	if err := o.engine.checkStatus(status); err != nil {
		return false, fmt.Errorf("GetMemPatternEnabled: %w", err)
	}
	return enabled != 0, nil
}

// GetExecutionMode returns the current execution mode set on the session options.
// This is the query counterpart to SetExecutionMode.
//
// Requires ONNX Runtime 1.27+ (ORT_API_VERSION 27). Returns an error if the
// loaded library does not support this API.
func (o *SessionOptions) GetExecutionMode() (ExecutionMode, error) {
	if err := o.valid(); err != nil {
		return 0, fmt.Errorf("GetExecutionMode: %w", err)
	}
	if o.engine.funcs.getSessionExecutionModeFunc == nil {
		return 0, fmt.Errorf("GetExecutionMode requires ONNX Runtime 1.27+ (current API version: %d)", o.engine.version)
	}
	var mode ExecutionMode
	status := o.engine.funcs.getSessionExecutionModeFunc(o.handle, &mode)
	if err := o.engine.checkStatus(status); err != nil {
		return 0, fmt.Errorf("GetExecutionMode: %w", err)
	}
	return mode, nil
}

// SetWeightlessSourceModelBuffer provides the source ONNX model as an in-memory
// byte buffer for weightless EPContext sessions.
//
// When creating a session from a weightless EPContext model, the EP may need
// access to the source model's initializer data. This call supplies the source
// model as a byte buffer for scenarios where the source model is not available
// as a file on disk (e.g., loaded from a package or downloaded).
//
// The caller retains ownership of the buffer and must ensure it remains valid
// for the lifetime of the session. If both a buffer (via this call) and a file
// path (via the "ep.context_source_model_path" session config entry) are
// provided, the EP should prefer the buffer.
//
// Requires ONNX Runtime 1.29+ (ORT_API_VERSION 29). Returns an error if the
// loaded library does not support this API.
func (o *SessionOptions) SetWeightlessSourceModelBuffer(data []byte) error {
	if err := o.valid(); err != nil {
		return fmt.Errorf("SetWeightlessSourceModelBuffer: %w", err)
	}
	if o.engine.funcs.setWeightlessSourceModelBuffer == nil {
		return fmt.Errorf("SetWeightlessSourceModelBuffer requires ONNX Runtime 1.29+ (current API version: %d)", o.engine.version)
	}
	if len(data) == 0 {
		return fmt.Errorf("SetWeightlessSourceModelBuffer: data must not be empty")
	}
	status := o.engine.funcs.setWeightlessSourceModelBuffer(o.handle, unsafe.Pointer(&data[0]), uintptr(len(data)))
	if err := o.engine.checkStatus(status); err != nil {
		return fmt.Errorf("SetWeightlessSourceModelBuffer: %w", err)
	}
	return nil
}

// EnableCUDA enables CUDA execution provider.
func (o *SessionOptions) EnableCUDA() error {
	if err := o.valid(); err != nil {
		return fmt.Errorf("EnableCUDA: %w", err)
	}
	if o.engine.funcs.createCUDAProviderOptions == nil || o.engine.funcs.releaseCUDAProviderOptions == nil || o.engine.funcs.appendExecutionProvider_CUDA_V2 == nil {
		return fmt.Errorf("EnableCUDA: unavailable in this ONNX Runtime build")
	}
	var cudaOpts CUDAProviderOptionsV2Handle
	status := o.engine.funcs.createCUDAProviderOptions(&cudaOpts)
	if err := o.engine.checkStatus(status); err != nil {
		return fmt.Errorf("failed to create CUDA provider options: %w", err)
	}
	defer o.engine.funcs.releaseCUDAProviderOptions(cudaOpts)

	status = o.engine.funcs.appendExecutionProvider_CUDA_V2(o.handle, cudaOpts)
	return o.engine.checkStatus(status)
}

// CoreMLProviderOptions holds optional configuration for the CoreML execution
// provider. All fields are optional; zero values mean ORT defaults.
//
// Keys are passed through OrtApi::SessionOptionsAppendExecutionProvider
// (provider name "CoreMLExecutionProvider", ORT >= 1.12).
type CoreMLProviderOptions struct {
	// MLComputeUnits controls which compute units CoreML may use.
	// Values: "all" (default), "cpuAndGPU", "cpuAndNeuralEngine", "cpuOnly".
	// Empty means ORT default ("all").
	MLComputeUnits string
	// ModelFormat: "neuralNetwork" (legacy) or "mlProgram" (newer models).
	// Empty means ORT default.
	ModelFormat string
	// ANEConversionHint hints low-precision conversion for the Apple Neural
	// Engine, e.g. "fp16" or "float32". Empty means ORT default.
	ANEConversionHint string
}

// buildKeyValues renders the options as parallel key/value slices (ORT convention).
// Keys with empty values are omitted.
func (c *CoreMLProviderOptions) buildKeyValues() (keys, vals []string) {
	if c == nil {
		return nil, nil
	}
	if c.MLComputeUnits != "" {
		keys = append(keys, "MLComputeUnits")
		vals = append(vals, c.MLComputeUnits)
	}
	if c.ModelFormat != "" {
		keys = append(keys, "ModelFormat")
		vals = append(vals, c.ModelFormat)
	}
	if c.ANEConversionHint != "" {
		keys = append(keys, "ANEConversionHint")
		vals = append(vals, c.ANEConversionHint)
	}
	return keys, vals
}

// EnableCoreML appends the CoreML execution provider (macOS GPU / Apple Neural
// Engine acceleration). Uses the generic provider appender
// (OrtApi::SessionOptionsAppendExecutionProvider, available since ORT 1.12),
// passing provider name "CoreMLExecutionProvider".
//
// Behavior notes:
//   - On non-Apple builds the provider is simply not compiled into the runtime,
//     so this call returns an ORT error ("no execution provider available" or
//     similar). Callers should check Engine.AvailableProviders() first.
//   - Failure does NOT invalidate the SessionOptions; the caller may continue
//     with CPU-only options (the append attempt is rejected before any state change).
//
// opts may be nil to accept all ORT defaults.
func (o *SessionOptions) EnableCoreML(opts *CoreMLProviderOptions) error {
	if err := o.valid(); err != nil {
		return fmt.Errorf("EnableCoreML: %w", err)
	}
	if o.engine.funcs.sessionOptionsAppendExecutionProvider == nil {
		return fmt.Errorf("EnableCoreML: unavailable in this ONNX Runtime build")
	}
	nameC, err := stringToCString("CoreMLExecutionProvider")
	if err != nil {
		return fmt.Errorf("EnableCoreML: %w", err)
	}
	keys, vals := opts.buildKeyValues()

	keyPtrs := make([]*byte, 0, len(keys)+1)
	valPtrs := make([]*byte, 0, len(vals)+1)
	for _, k := range keys {
		kc, err := stringToCString(k)
		if err != nil {
			return fmt.Errorf("EnableCoreML: %w", err)
		}
		keyPtrs = append(keyPtrs, kc)
	}
	for _, v := range vals {
		vc, err := stringToCString(v)
		if err != nil {
			return fmt.Errorf("EnableCoreML: %w", err)
		}
		valPtrs = append(valPtrs, vc)
	}
	// NULL terminators for the C arrays
	keyPtrs = append(keyPtrs, nil)
	valPtrs = append(valPtrs, nil)

	var keysPtr, valsPtr **byte
	if len(keyPtrs) > 1 {
		keysPtr = &keyPtrs[0]
	}
	if len(valPtrs) > 1 {
		valsPtr = &valPtrs[0]
	}

	status := o.engine.funcs.sessionOptionsAppendExecutionProvider(
		o.handle, nameC, keysPtr, valsPtr, uintptr(len(keys)),
	)
	runtime.KeepAlive(nameC)
	runtime.KeepAlive(keyPtrs)
	runtime.KeepAlive(valPtrs)
	if err := o.engine.checkStatus(status); err != nil {
		return fmt.Errorf("EnableCoreML: %w", err)
	}
	return nil
}

// Destroy releases the underlying ORT SessionOptions resources.
// This method is safe for concurrent use; it will only execute once.
func (o *SessionOptions) Destroy() {
	if o == nil {
		return
	}
	o.destroyOnce.Do(func() {
		if o.handle != 0 {
			if o.engine != nil && o.engine.funcs != nil && o.engine.funcs.releaseSessionOptions != nil {
				o.engine.funcs.releaseSessionOptions(o.handle)
			}
			o.handle = 0
		}
	})
}

// NewSession creates a new inference session.
//
// # Params:
//
//	modelPath: path to the ONNX model file
//	opts: session configuration options
func (e *Engine) NewSession(modelPath string, opts *SessionOptions) (*Session, error) {
	if e == nil || e.funcs == nil {
		return nil, fmt.Errorf("NewSession: nil engine")
	}
	if e.funcs.createSession == nil {
		return nil, fmt.Errorf("NewSession: unavailable in this ONNX Runtime build")
	}
	var optHandle SessionOptionsHandle
	if opts != nil {
		if err := opts.valid(); err != nil {
			return nil, fmt.Errorf("NewSession: %w", err)
		}
		if opts.engine != e {
			return nil, fmt.Errorf("NewSession: SessionOptions belongs to a different engine")
		}
		optHandle = opts.handle
	}

	ortlog.Infow("creating ONNX Runtime session", "modelPath", modelPath)

	pathPtr, err := stringToPathPtr(modelPath)
	if err != nil {
		ortlog.Errorw("failed to convert model path", "modelPath", modelPath, "error", err)
		return nil, err
	}

	var h SessionHandle
	status := e.funcs.createSession(e.envHandle, pathPtr, optHandle, &h)
	runtime.KeepAlive(pathPtr)
	if err := e.checkStatus(status); err != nil {
		ortlog.Errorw("failed to create session", "modelPath", modelPath, "error", err)
		return nil, err
	}

	s := &Session{
		handle: h,
		engine: e,
	}

	if err := s.initMetadata(); err != nil {
		s.Destroy()
		ortlog.Errorw("failed to initialize session metadata", "modelPath", modelPath, "error", err)
		return nil, err
	}

	ortlog.Infow("ONNX Runtime session created successfully",
		"modelPath", modelPath,
		"inputs", s.InputNames,
		"outputs", s.OutputNames)

	return s, nil
}

func (s *Session) initMetadata() error {
	// input
	inputCount, err := s.getInputCount()
	if err != nil {
		return err
	}
	s.InputNames = make([]string, inputCount)
	for i := 0; i < inputCount; i++ {
		name, err := s.getInputName(i)
		if err != nil {
			return err
		}
		s.InputNames[i] = name
	}

	// output
	outputCount, err := s.getOutputCount()
	if err != nil {
		return err
	}
	s.OutputNames = make([]string, outputCount)
	for i := 0; i < outputCount; i++ {
		name, err := s.getOutputName(i)
		if err != nil {
			return err
		}
		s.OutputNames[i] = name
	}

	s.outputNameSlices = make([][]byte, outputCount)
	s.outputNamePtrs = make([]unsafe.Pointer, outputCount)
	for i, name := range s.OutputNames {
		b := make([]byte, len(name)+1)
		copy(b, name)
		s.outputNameSlices[i] = b
		s.outputNamePtrs[i] = unsafe.Pointer(&b[0])
	}

	return nil
}

func (s *Session) getInputCount() (int, error) {
	var count uintptr
	status := s.engine.funcs.sessionGetInputCount(s.handle, &count)
	return int(count), s.engine.checkStatus(status)
}

func (s *Session) getOutputCount() (int, error) {
	var count uintptr
	status := s.engine.funcs.sessionGetOutputCount(s.handle, &count)
	return int(count), s.engine.checkStatus(status)
}

func (s *Session) getInputName(index int) (string, error) {
	var allocator AllocatorHandle
	status := s.engine.funcs.getAllocatorWithDefaultOptions(&allocator)
	if err := s.engine.checkStatus(status); err != nil {
		return "", err
	}

	var namePtr *byte
	status = s.engine.funcs.sessionGetInputName(s.handle, uintptr(index), allocator, &namePtr)
	if err := s.engine.checkStatus(status); err != nil {
		return "", err
	}

	name := cStringToString(namePtr)
	s.engine.funcs.allocatorFree(allocator, unsafe.Pointer(namePtr))

	return name, nil
}

func (s *Session) getOutputName(index int) (string, error) {
	var allocator AllocatorHandle
	status := s.engine.funcs.getAllocatorWithDefaultOptions(&allocator)
	if err := s.engine.checkStatus(status); err != nil {
		return "", err
	}

	var namePtr *byte
	status = s.engine.funcs.sessionGetOutputName(s.handle, uintptr(index), allocator, &namePtr)
	if err := s.engine.checkStatus(status); err != nil {
		return "", err
	}

	name := cStringToString(namePtr)
	s.engine.funcs.allocatorFree(allocator, unsafe.Pointer(namePtr))

	return name, nil
}

func (s *Session) Destroy() {
	if s == nil {
		return
	}
	s.destroyOnce.Do(func() {
		if s.handle != 0 {
			ortlog.Debugw("destroying ONNX Runtime session", "inputs", s.InputNames, "outputs", s.OutputNames)
			if s.engine != nil && s.engine.funcs != nil && s.engine.funcs.releaseSession != nil {
				s.engine.funcs.releaseSession(s.handle)
			}
			s.handle = 0
		}
	})
}

// ReleaseCapturedGraph releases a previously captured graph and its associated
// resources for the given graph annotation ID.
//
// When graph capture is enabled, the EP records information during initial runs
// (e.g., GPU commands) and replays them on subsequent runs. This function frees
// the captured resources for a specific graph annotation ID, reclaiming memory.
//
// Requires ONNX Runtime 1.27+ (ORT_API_VERSION 27). Returns an error if the
// loaded library does not support this API.
func (s *Session) ReleaseCapturedGraph(graphAnnotationID int) error {
	if err := s.valid(); err != nil {
		return fmt.Errorf("ReleaseCapturedGraph: %w", err)
	}
	if s.engine.funcs.sessionReleaseCapturedGraph == nil {
		return fmt.Errorf("ReleaseCapturedGraph requires ONNX Runtime 1.27+ (current API version: %d)", s.engine.version)
	}
	if err := s.engine.checkStatus(s.engine.funcs.sessionReleaseCapturedGraph(s.handle, int32(graphAnnotationID))); err != nil {
		return fmt.Errorf("ReleaseCapturedGraph: %w", err)
	}
	return nil
}

// NOTE: KernelContext_GetSyncStream (OrtApi index 419, since v1.28) is intentionally
// not wrapped at the Go level. It operates on OrtKernelContext*, which is only
// available inside custom-op Compute callbacks — a use case raven-onnxruntime does
// not support (it is an inference-only binding). The function pointer is present in
// the ortApi struct for ABI completeness but is not registered in apiFuncs.

func (s *Session) valid() error {
	if s == nil || s.engine == nil || s.handle == 0 || s.engine.funcs == nil {
		return fmt.Errorf("Session: invalid or destroyed Session")
	}
	return nil
}

func (s *Session) validateTensorIndex(index int, output bool) error {
	if err := s.valid(); err != nil {
		return err
	}
	kind := "input"
	count := len(s.InputNames)
	if output {
		kind = "output"
		count = len(s.OutputNames)
	}
	if index < 0 || index >= count {
		return fmt.Errorf("%s index %d out of range [0,%d)", kind, index, count)
	}
	return nil
}

func (s *Session) GetInputShape(index int) ([]int64, error) {
	if err := s.validateTensorIndex(index, false); err != nil {
		return nil, fmt.Errorf("failed to get input shape: %w", err)
	}
	var typeInfo TypeInfoHandle
	status := s.engine.funcs.sessionGetInputTypeInfo(s.handle, uintptr(index), &typeInfo)
	if err := s.engine.checkStatus(status); err != nil {
		return nil, fmt.Errorf("failed to get input type info at index %d: %w", index, err)
	}
	defer s.engine.funcs.releaseTypeInfo(typeInfo)

	var onnxType OnnxType
	status = s.engine.funcs.getOnnxTypeFromTypeInfo(typeInfo, &onnxType)
	if err := s.engine.checkStatus(status); err != nil {
		return nil, fmt.Errorf("failed to get onnx type from type info: %w", err)
	}

	if onnxType != 1 {
		return nil, fmt.Errorf("input %d is not a tensor type (onnxType=%d)", index, onnxType)
	}

	var tensorInfo TensorTypeAndShapeInfoHandle
	status = s.engine.funcs.castTypeInfoToTensorInfo(typeInfo, &tensorInfo)
	if err := s.engine.checkStatus(status); err != nil {
		return nil, fmt.Errorf("failed to cast type info to tensor info: %w", err)
	}
	if tensorInfo == 0 {
		return nil, fmt.Errorf("input %d cast to tensor info returned nil", index)
	}
	// NOTE: Do NOT call releaseTensorTypeAndShapeInfo(tensorInfo) here.
	// CastTypeInfoToTensorInfo returns a borrowed reference owned by typeInfo.
	// The deferred releaseTypeInfo(typeInfo) above already handles cleanup.
	// Releasing tensorInfo separately would cause a double-free.

	var dimCount uintptr
	status = s.engine.funcs.getDimensionsCount(tensorInfo, &dimCount)
	if err := s.engine.checkStatus(status); err != nil {
		return nil, fmt.Errorf("failed to get dimensions count: %w", err)
	}

	dims := make([]int64, dimCount)
	if dimCount > 0 {
		status = s.engine.funcs.getDimensions(tensorInfo, &dims[0], dimCount)
		if err := s.engine.checkStatus(status); err != nil {
			return nil, fmt.Errorf("failed to get dimensions: %w", err)
		}
	}

	return dims, nil
}

// getInputOrOutputElementType returns the tensor element type for a session
// input/output. It fails if the slot is not a tensor type.
func (s *Session) sessionTensorElementType(index int, output bool) (TensorElementDataType, error) {
	if err := s.validateTensorIndex(index, output); err != nil {
		return TensorElementDataTypeUndefined, fmt.Errorf("failed to get tensor element type: %w", err)
	}
	var typeInfo TypeInfoHandle
	var status StatusHandle
	kind := "input"
	if output {
		kind = "output"
		status = s.engine.funcs.sessionGetOutputTypeInfo(s.handle, uintptr(index), &typeInfo)
	} else {
		status = s.engine.funcs.sessionGetInputTypeInfo(s.handle, uintptr(index), &typeInfo)
	}
	if err := s.engine.checkStatus(status); err != nil {
		return TensorElementDataTypeUndefined, fmt.Errorf("failed to get %s type info at index %d: %w", kind, index, err)
	}
	defer s.engine.funcs.releaseTypeInfo(typeInfo)
	var onnxType OnnxType
	status = s.engine.funcs.getOnnxTypeFromTypeInfo(typeInfo, &onnxType)
	if err := s.engine.checkStatus(status); err != nil {
		return TensorElementDataTypeUndefined, fmt.Errorf("failed to get onnx type from %s type info: %w", kind, err)
	}
	if onnxType != 1 {
		return TensorElementDataTypeUndefined, fmt.Errorf("%s %d is not a tensor type (onnxType=%d)", kind, index, onnxType)
	}
	var tensorInfo TensorTypeAndShapeInfoHandle
	status = s.engine.funcs.castTypeInfoToTensorInfo(typeInfo, &tensorInfo)
	if err := s.engine.checkStatus(status); err != nil {
		return TensorElementDataTypeUndefined, fmt.Errorf("failed to cast %s type info to tensor info: %w", kind, err)
	}
	if tensorInfo == 0 {
		return TensorElementDataTypeUndefined, fmt.Errorf("%s %d cast to tensor info returned nil", kind, index)
	}
	var dt TensorElementDataType
	status = s.engine.funcs.getTensorElementType(tensorInfo, &dt)
	if err := s.engine.checkStatus(status); err != nil {
		return TensorElementDataTypeUndefined, fmt.Errorf("failed to get %s %d element type: %w", kind, index, err)
	}
	return dt, nil
}

// GetInputElementType returns the ONNX tensor element type of input index.
func (s *Session) GetInputElementType(index int) (TensorElementDataType, error) {
	return s.sessionTensorElementType(index, false)
}

// GetOutputElementType returns the ONNX tensor element type of output index.
func (s *Session) GetOutputElementType(index int) (TensorElementDataType, error) {
	return s.sessionTensorElementType(index, true)
}

// RunOptions controls per-run ONNX Runtime behavior such as profiling.
type RunOptions struct {
	handle      RunOptionsHandle
	engine      *Engine
	destroyOnce sync.Once
}

// NewRunOptions creates an OrtRunOptions handle owned by this engine.
func (e *Engine) NewRunOptions() (*RunOptions, error) {
	if e == nil {
		return nil, fmt.Errorf("NewRunOptions: nil engine")
	}
	if e.funcs == nil || e.funcs.createRunOptions == nil {
		return nil, fmt.Errorf("NewRunOptions: unavailable in this ONNX Runtime build")
	}
	var h RunOptionsHandle
	status := e.funcs.createRunOptions(&h)
	if err := e.checkStatus(status); err != nil {
		return nil, fmt.Errorf("NewRunOptions: %w", err)
	}
	return &RunOptions{handle: h, engine: e}, nil
}

// valid reports whether the RunOptions still owns a live handle. It performs
// only Go-side checks and never touches the ORT C API.
func (o *RunOptions) valid() error {
	if o == nil || o.engine == nil || o.handle == 0 || o.engine.funcs == nil {
		return fmt.Errorf("nil or destroyed RunOptions")
	}
	return nil
}

// EnableProfiling enables profiling for runs using these options. ONNX Runtime
// writes the profile JSON file when the run completes.
func (o *RunOptions) EnableProfiling(prefix string) error {
	if err := o.valid(); err != nil {
		return fmt.Errorf("RunOptions.EnableProfiling: %w", err)
	}
	if prefix == "" {
		return fmt.Errorf("RunOptions.EnableProfiling: empty profile file prefix")
	}
	if o.engine.funcs.runOptionsEnableProfiling == nil {
		return fmt.Errorf("RunOptions.EnableProfiling: unavailable in this ONNX Runtime build")
	}
	p, err := stringToPathPtr(prefix)
	if err != nil {
		return err
	}
	status := o.engine.funcs.runOptionsEnableProfiling(o.handle, p)
	runtime.KeepAlive(p)
	if err := o.engine.checkStatus(status); err != nil {
		return fmt.Errorf("RunOptions.EnableProfiling: %w", err)
	}
	return nil
}

// SetTerminate requests termination of any in-flight Run started with this
// RunOptions. ONNX Runtime permits calling this from another goroutine while
// that Run is executing. The Run returns an error once it observes the flag.
// Call UnsetTerminate (or use a fresh RunOptions) before reusing the handle.
func (o *RunOptions) SetTerminate() error {
	if err := o.valid(); err != nil {
		return fmt.Errorf("RunOptions.SetTerminate: %w", err)
	}
	if o.engine.funcs.runOptionsSetTerminate == nil {
		return fmt.Errorf("RunOptions.SetTerminate: unavailable in this ONNX Runtime build")
	}
	if err := o.engine.checkStatus(o.engine.funcs.runOptionsSetTerminate(o.handle)); err != nil {
		return fmt.Errorf("RunOptions.SetTerminate: %w", err)
	}
	return nil
}

// UnsetTerminate clears a previous termination request so the RunOptions can
// be used for another run. It must not be called concurrently with a Run using
// these options; wait for the terminated Run to return first.
func (o *RunOptions) UnsetTerminate() error {
	if err := o.valid(); err != nil {
		return fmt.Errorf("RunOptions.UnsetTerminate: %w", err)
	}
	if o.engine.funcs.runOptionsUnsetTerminate == nil {
		return fmt.Errorf("RunOptions.UnsetTerminate: unavailable in this ONNX Runtime build")
	}
	if err := o.engine.checkStatus(o.engine.funcs.runOptionsUnsetTerminate(o.handle)); err != nil {
		return fmt.Errorf("RunOptions.UnsetTerminate: %w", err)
	}
	return nil
}

// Destroy releases the run options handle. It is safe to call multiple times.
func (o *RunOptions) Destroy() error {
	if o == nil || o.engine == nil {
		return nil
	}
	o.destroyOnce.Do(func() {
		if o.handle != 0 {
			if o.engine.funcs != nil && o.engine.funcs.releaseRunOptions != nil {
				o.engine.funcs.releaseRunOptions(o.handle)
			}
			o.handle = 0
		}
	})
	return nil
}

// Run executes inference.
func (s *Session) Run(inputs map[string]*Value) (map[string]*Value, error) {
	return s.runWithRunOptionsAndOutputs(inputs, 0, nil)
}

// RunWithOptions executes inference with explicit OrtRunOptions (for example
// profiling). If opts is nil it is equivalent to Run.
func (s *Session) RunWithOptions(inputs map[string]*Value, opts *RunOptions) (map[string]*Value, error) {
	if err := s.valid(); err != nil {
		return nil, fmt.Errorf("session run: %w", err)
	}
	if opts == nil {
		return s.runWithRunOptionsAndOutputs(inputs, 0, nil)
	}
	if opts.engine != s.engine {
		return nil, fmt.Errorf("session run: RunOptions belongs to a different engine")
	}
	if opts.handle == 0 {
		return nil, fmt.Errorf("session run: RunOptions has been destroyed")
	}
	return s.runWithRunOptionsAndOutputs(inputs, opts.handle, nil)
}

// RunWithOutputs executes inference requesting only the named outputs from the
// session graph. The selected names must be unique members of Session.OutputNames
// (order in the returned map is not significant, but the requested subset is
// passed to ONNX Runtime in outputNames order). Requesting a smaller output
// set lets ORT prune graph branches that only feed unrequested outputs; the
// session input/output contract itself is unchanged.
func (s *Session) RunWithOutputs(inputs map[string]*Value, outputNames []string) (map[string]*Value, error) {
	if err := s.valid(); err != nil {
		return nil, fmt.Errorf("session run: %w", err)
	}
	if len(outputNames) == 0 {
		return nil, fmt.Errorf("session run: output selection cannot be empty")
	}
	return s.runWithRunOptionsAndOutputs(inputs, 0, outputNames)
}

// RunWithOptionsAndOutputs combines explicit OrtRunOptions (including
// cancellation/termination and profiling) with output subset selection. If
// opts is nil it is equivalent to RunWithOutputs.
func (s *Session) RunWithOptionsAndOutputs(inputs map[string]*Value, opts *RunOptions, outputNames []string) (map[string]*Value, error) {
	if err := s.valid(); err != nil {
		return nil, fmt.Errorf("session run: %w", err)
	}
	runOptions := RunOptionsHandle(0)
	if opts != nil {
		if opts.engine != s.engine {
			return nil, fmt.Errorf("session run: RunOptions belongs to a different engine")
		}
		if opts.handle == 0 {
			return nil, fmt.Errorf("session run: RunOptions has been destroyed")
		}
		runOptions = opts.handle
	}
	if len(outputNames) == 0 {
		return nil, fmt.Errorf("session run: output selection cannot be empty")
	}
	return s.runWithRunOptionsAndOutputs(inputs, runOptions, outputNames)
}

func (s *Session) runWithRunOptionsAndOutputs(inputs map[string]*Value, runOptions RunOptionsHandle, selectedNames []string) (map[string]*Value, error) {
	if err := s.valid(); err != nil {
		return nil, fmt.Errorf("session run: %w", err)
	}
	inputCount := len(inputs)
	sessionOutputCount := len(s.OutputNames)

	if inputCount == 0 {
		return nil, fmt.Errorf("session run: inputs map cannot be empty or nil")
	}
	if sessionOutputCount == 0 {
		return nil, fmt.Errorf("session run: session has no outputs")
	}

	outputNames := s.OutputNames
	outputNamePtrs := s.outputNamePtrs
	if selectedNames != nil {
		if len(selectedNames) == 0 {
			return nil, fmt.Errorf("session run: output selection cannot be empty")
		}
		outputNames = selectedNames
		outputNamePtrs = make([]unsafe.Pointer, len(selectedNames))
		seen := make(map[string]struct{}, len(selectedNames))
		for i, name := range selectedNames {
			if name == "" {
				return nil, fmt.Errorf("session run: output tensor name cannot be empty")
			}
			if _, dup := seen[name]; dup {
				return nil, fmt.Errorf("session run: duplicate output tensor name %q", name)
			}
			seen[name] = struct{}{}
			idx := -1
			for j, have := range s.OutputNames {
				if have == name {
					idx = j
					break
				}
			}
			if idx < 0 {
				return nil, fmt.Errorf("session run: unknown output tensor name %q", name)
			}
			outputNamePtrs[i] = s.outputNamePtrs[idx]
		}
	}
	outputCount := len(outputNames)

	ortlog.Debugw("starting inference",
		"inputCount", inputCount,
		"outputCount", outputCount,
		"inputs", mapKeys(inputs),
		"outputs", outputNames)

	// input - keep byte slices alive until the C call completes
	inputNameSlices := make([][]byte, inputCount)
	inputNamePtrs := make([]unsafe.Pointer, inputCount)
	inputHandles := make([]ValueHandle, inputCount)
	i := 0
	for name, val := range inputs {
		if name == "" {
			return nil, fmt.Errorf("session run: input tensor name cannot be empty")
		}
		if val == nil {
			return nil, fmt.Errorf("session run: input %q is nil", name)
		}
		if val.engine != s.engine || val.handle == 0 {
			return nil, fmt.Errorf("session run: input %q is invalid, destroyed, or belongs to a different engine", name)
		}
		ptr, backing := s.getOrCreateInputNamePtr(name)
		inputNameSlices[i] = backing
		inputNamePtrs[i] = ptr
		inputHandles[i] = val.handle
		i++
	}

	outputHandles := make([]ValueHandle, outputCount)

	// execute inference via the underlying runtime
	status := s.engine.funcs.run(
		s.handle,
		uintptr(runOptions),
		&inputNamePtrs[0],
		&inputHandles[0],
		uintptr(inputCount),
		&outputNamePtrs[0],
		uintptr(outputCount),
		&outputHandles[0],
	)

	// keep slices alive until the C call completes
	runtime.KeepAlive(inputNameSlices)
	runtime.KeepAlive(s.outputNameSlices)
	runtime.KeepAlive(outputNamePtrs)
	// Keep input Values alive so their underlying data is not GC'd
	// while ORT reads it during the run call above.
	runtime.KeepAlive(inputs)

	if err := s.engine.checkStatus(status); err != nil {
		// Release any output handles that may have been partially created
		// before the run failed, to avoid leaking ORT Value handles.
		for _, h := range outputHandles {
			if h != 0 {
				s.engine.funcs.releaseValue(h)
			}
		}
		ortlog.Errorw("inference failed",
			"inputs", mapKeys(inputs),
			"outputs", outputNames,
			"error", err)
		return nil, fmt.Errorf("session run failed: %w", err)
	}

	results := make(map[string]*Value, outputCount)
	for i := 0; i < outputCount; i++ {
		results[outputNames[i]] = &Value{
			handle: outputHandles[i],
			engine: s.engine,
		}
	}

	ortlog.Debugw("inference completed", "outputCount", len(results))

	return results, nil
}

// NewTensor delegates to Engine.NewTensor, creating a tensor using the session's engine context.
func (s *Session) NewTensor(shape []int64, data interface{}) (*Value, error) {
	if err := s.valid(); err != nil {
		return nil, fmt.Errorf("Session.NewTensor: %w", err)
	}
	return s.engine.NewTensor(shape, data)
}

func mapKeys(m map[string]*Value) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	return keys
}

func (s *Session) getOrCreateInputNamePtr(name string) (unsafe.Pointer, []byte) {
	if cached, ok := s.cachedInputNamePtrs.Load(name); ok {
		backing := cached.([]byte)
		return unsafe.Pointer(&backing[0]), backing
	}

	backing := make([]byte, len(name)+1)
	copy(backing, name)

	actual, _ := s.cachedInputNamePtrs.LoadOrStore(name, backing)
	resolved := actual.([]byte)
	return unsafe.Pointer(&resolved[0]), resolved
}
