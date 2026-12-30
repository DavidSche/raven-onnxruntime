package vlm

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync/atomic"

	"github.com/DavidSche/raven-onnxruntime/ort"
	"github.com/DavidSche/raven-onnxruntime/vision"
)

const cudaEPName = "CUDAExecutionProvider"

// cudaProviderOptions keeps CUDA BFC arena growth exact-sized and asks cuDNN
// for the low-workspace HEURISTIC algorithm. The default kNextPowerOfTwo
// strategy can request a power-of-two chunk larger than the remaining free
// VRAM even when the actual tensors fit, and EXHAUSTIVE cuDNN workspace can
// consume hundreds of MiB (RTX 4070 Ti 12GB with the FP32 WeVisOne-VL-2B
// sessions loaded concurrently).
func cudaProviderOptions() map[string]string {
	return map[string]string{
		"arena_extend_strategy":  "kSameAsRequested",
		"cudnn_conv_algo_search": "HEURISTIC",
		// Keep FP32 matmuls IEEE-accurate so the M3 runtime matches the
		// M1 reference (which fixes torch matmul/conv precision to ieee and
		// disables TF32). Without this CUDA defaults to TF32 and the captured
		// <OBJ> pre-norm hidden drifts ~500x more than the L3 budget.
		"use_tf32": "0",
	}
}

// runtimeSessions owns the three per-engine ORT sessions. The shared
// *ort.Engine is deliberately not owned here.
type runtimeSessions struct {
	visionSess  *ort.Session
	embedSess   *ort.Session
	decoderSess *ort.Session
	// maskSess is the FP32 mask decoder session declared by graph contract v3
	// (nil when capabilities.mask_decoder is false). It runs on CPU by default;
	// maskOnGPU records the explicit opt-in CUDA placement.
	maskSess *ort.Session
	// maskOnGPU is true when Config.MaskDecodeProvider=="cuda" selected CUDA EP
	// for maskSess. Such a session is certified through a one-shot profiling run
	// on the first DecodeMasks call; maskCertified/maskCertErr cache the result.
	maskOnGPU     bool
	maskCertified bool
	maskCertErr   error
	// maskCertifiedFlag mirrors maskCertified for lock-free reads by
	// Engine.MaskCUDAcertified without racing DecodeMasks.
	maskCertifiedFlag atomic.Bool
	// maskProfileDir is the temporary directory holding the first-run mask
	// decoder profile while CUDA certification is pending.
	maskProfileDir string
	// decoderBinding reuses one ORT IoBinding for every decoder step so the
	// per-layer KV outputs stay on the execution provider's device between
	// steps instead of being copied to host memory. decoderOutputMemory holds
	// borrowed output MemoryInfos in decoderSess.OutputNames order.
	decoderBinding      *ort.IoBinding
	decoderOutputMemory map[string]*ort.MemoryInfo
	provider            string
	cuda                bool
	embedOnCPU          bool
	strictEP            bool
	registeredEP        string // non-empty only when this engine registered the library
}

// destroy releases the per-engine ORT sessions. ort.Session.Destroy is
// idempotent and does not return an error, so session release itself has no
// reportable error; provider-library unregistration is handled by close, which
// is the only fallible part of teardown.
func (r *runtimeSessions) destroy() error {
	if r == nil {
		return nil
	}
	if r.decoderBinding != nil {
		r.decoderBinding.Destroy()
		r.decoderBinding = nil
	}
	r.decoderOutputMemory = nil
	for _, s := range []*ort.Session{r.visionSess, r.embedSess, r.decoderSess, r.maskSess} {
		if s != nil {
			s.Destroy()
		}
	}
	r.visionSess = nil
	r.embedSess = nil
	r.decoderSess = nil
	r.maskSess = nil
	if r.maskProfileDir != "" {
		_ = os.RemoveAll(r.maskProfileDir)
		r.maskProfileDir = ""
	}
	r.maskCertified = false
	r.maskCertifiedFlag.Store(false)
	r.maskCertErr = nil
	return nil
}

// borrowSharedORTEngine obtains the process-wide shared *ort.Engine through the
// existing vision.OnnxConfig singleton contract (stale -> different-path
// refusal -> reuse/rebuild). It never requests CUDA from OnnxConfig and does
// not take ownership of the engine: only the temporary SessionOptions created
// by OnnxConfig.New are destroyed.
func borrowSharedORTEngine(cfg Config) (*ort.Engine, error) {
	if cfg.OnnxRuntimeLibPath == "" {
		return nil, fmt.Errorf("vlm: OnnxRuntimeLibPath must not be empty")
	}
	oc := &vision.OnnxConfig{
		OnnxRuntimeLibPath: cfg.OnnxRuntimeLibPath,
		NumThreads:         cfg.NumThreads,
		EnableCpuMemArena:  cfg.EnableCpuMemArena,
		ApiVersion:         cfg.ApiVersion,
	}
	if err := oc.New(); err != nil {
		return nil, fmt.Errorf("vlm: acquire shared ONNX Runtime engine: %w", err)
	}
	eng := oc.OnnxEngine
	// OnnxConfig owns only its temporary SessionOptions; destroy it so the
	// VLM runtime builds its own strict options.
	oc.Destroy()
	if eng == nil || !eng.IsAlive() {
		return nil, fmt.Errorf("vlm: shared ONNX Runtime engine is not alive")
	}
	return eng, nil
}

func (e *Engine) checkManifestRuntimeCompat() error {
	eng := e.ortEng
	actualVersion, err := parseSemver(eng.GetVersion())
	if err != nil {
		return fmt.Errorf("vlm: cannot parse ONNX Runtime reported version %q: %w", eng.GetVersion(), err)
	}
	minVersion, err := parseSemver(e.manifest.Raw.VLM.RuntimeCompat.MinORTVersion)
	if err != nil {
		return fmt.Errorf("vlm: invalid manifest min_ort_version: %w", err)
	}
	if compareSemver(actualVersion, minVersion) < 0 {
		return fmt.Errorf("vlm: ONNX Runtime %s is older than manifest min_ort_version %s", eng.GetVersion(), e.manifest.Raw.VLM.RuntimeCompat.MinORTVersion)
	}
	actualAPI := int(eng.GetApiVersion())
	requiredAPI := e.manifest.Raw.VLM.RuntimeCompat.ORTApiVersion
	if actualAPI < requiredAPI {
		return fmt.Errorf("vlm: ONNX Runtime API version %d is older than manifest ort_api_version %d", actualAPI, requiredAPI)
	}
	return nil
}

func newCommonSessionOptions(eng *ort.Engine, cfg Config) (*ort.SessionOptions, error) {
	o, err := eng.NewSessionOptions()
	if err != nil {
		return nil, err
	}
	fail := func(err error) (*ort.SessionOptions, error) {
		o.Destroy()
		return nil, err
	}
	threads := cfg.NumThreads
	if threads <= 0 {
		threads = 1
	}
	if err := o.SetIntraOpNumThreads(int32(threads)); err != nil {
		return fail(fmt.Errorf("vlm: set intra-op threads: %w", err))
	}
	if err := o.SetInterOpNumThreads(1); err != nil {
		return fail(fmt.Errorf("vlm: set inter-op threads: %w", err))
	}
	if err := o.SetExecutionMode(ort.ExecutionModeSequential); err != nil {
		return fail(fmt.Errorf("vlm: set execution mode: %w", err))
	}
	if err := o.SetGraphOptimizationLevel(ort.GraphOptimizationLevelAll); err != nil {
		return fail(fmt.Errorf("vlm: set graph optimization level: %w", err))
	}
	if err := o.SetMemPattern(!cfg.DisableMemPattern); err != nil {
		return fail(fmt.Errorf("vlm: set mem pattern: %w", err))
	}
	if err := o.SetCpuMemArena(cfg.EnableCpuMemArena); err != nil {
		return fail(fmt.Errorf("vlm: set CPU mem arena: %w", err))
	}
	// Keep initializers on the device allocator (CUDA EP) instead of holding a
	// second full copy in CPU allocator memory. With the FP32 artifact this
	// saves ~9 GiB of host commit charge during session creation.
	if err := o.AddConfigEntry("session.use_device_allocator_for_initializers", "1"); err != nil {
		return fail(fmt.Errorf("vlm: set device allocator for initializers: %w", err))
	}
	if cfg.recordEPGraph {
		if err := o.AddConfigEntry("session.record_ep_graph_assignment_info", "1"); err != nil {
			return fail(fmt.Errorf("vlm: enable EP graph assignment recording: %w", err))
		}
	}
	return o, nil
}

func createThreeSessions(eng *ort.Engine, opts *ort.SessionOptions, m *validatedManifest, cfg Config) (*runtimeSessions, error) {
	rs := &runtimeSessions{}
	var err error
	rs.visionSess, err = eng.NewSession(m.VisionPath, opts)
	if err != nil {
		return nil, fmt.Errorf("vlm: create vision session: %w", err)
	}
	rs.embedSess, err = eng.NewSession(m.EmbedPath, opts)
	if err != nil {
		_ = rs.destroy()
		return nil, fmt.Errorf("vlm: create embed_tokens session: %w", err)
	}
	rs.decoderSess, err = eng.NewSession(m.DecoderPath, opts)
	if err != nil {
		_ = rs.destroy()
		return nil, fmt.Errorf("vlm: create decoder session: %w", err)
	}
	if err := validateSessionContract(rs, m); err != nil {
		_ = rs.destroy()
		return nil, err
	}
	if err := rs.initDecoderBinding(); err != nil {
		_ = rs.destroy()
		return nil, err
	}
	if m.HasMaskDecoder {
		rs.maskSess, err = createMaskSession(eng, m, cfg, nil, "")
		if err != nil {
			_ = rs.destroy()
			return nil, err
		}
	}
	return rs, nil
}

// createMaskSession creates the FP32 mask decoder session. The official
// 1024x1024 alpha cascade requires both the CPU memory arena and memory pattern
// disabled (manifest cpu_mem_arena/cpu_mem_pattern=false); these flags are
// forced here regardless of the main-session Config values.
//
// cudaDev == nil creates the default CPU EP session (ExecutionModeParallel,
// which lets ORT schedule independent graph branches concurrently without
// changing numerical results). cudaDev != nil is the explicit CUDA opt-in: the
// CUDA EP is appended and profiling/assignment recording are enabled so the
// first DecodeMasks call can certify that all compute ran on CUDA and only
// small scalar/int64/bool shape metadata stayed on CPU. profilePrefix must be
// non-empty in that case.
func createMaskSession(eng *ort.Engine, m *validatedManifest, cfg Config, cudaDev *ort.EPDevice, profilePrefix string) (*ort.Session, error) {
	if m == nil || !m.HasMaskDecoder {
		return nil, nil
	}
	md := m.Raw.VLM.MaskDecoder
	if md.CPUMemArena || md.CPUMemPattern {
		return nil, fmt.Errorf("vlm: mask_decoder CPU arena/pattern must be disabled in manifest")
	}
	o, err := eng.NewSessionOptions()
	if err != nil {
		return nil, fmt.Errorf("vlm: create mask_decoder session options: %w", err)
	}
	defer o.Destroy()
	threads := maskDecodeThreads(cfg)
	if err := o.SetIntraOpNumThreads(int32(threads)); err != nil {
		return nil, fmt.Errorf("vlm: mask_decoder set intra-op threads: %w", err)
	}
	if err := o.SetInterOpNumThreads(1); err != nil {
		return nil, fmt.Errorf("vlm: mask_decoder set inter-op threads: %w", err)
	}
	execMode := ort.ExecutionModeParallel
	if cudaDev != nil {
		execMode = ort.ExecutionModeSequential
	}
	if err := o.SetExecutionMode(execMode); err != nil {
		return nil, fmt.Errorf("vlm: mask_decoder set execution mode: %w", err)
	}
	if err := o.SetGraphOptimizationLevel(ort.GraphOptimizationLevelAll); err != nil {
		return nil, fmt.Errorf("vlm: mask_decoder set graph optimization level: %w", err)
	}
	if err := o.SetMemPattern(false); err != nil {
		return nil, fmt.Errorf("vlm: mask_decoder disable mem pattern: %w", err)
	}
	if err := o.SetCpuMemArena(false); err != nil {
		return nil, fmt.Errorf("vlm: mask_decoder disable CPU mem arena: %w", err)
	}
	if cudaDev != nil {
		if profilePrefix == "" {
			return nil, fmt.Errorf("vlm: CUDA mask_decoder requires a profiling prefix for certification")
		}
		if err := o.AppendExecutionProviderV2(cudaDev, cudaProviderOptions()); err != nil {
			return nil, fmt.Errorf("vlm: mask_decoder append CUDA EP device: %w", err)
		}
		if err := o.AddConfigEntry("session.record_ep_graph_assignment_info", "1"); err != nil {
			return nil, fmt.Errorf("vlm: mask_decoder enable EP graph assignment recording: %w", err)
		}
		if err := o.EnableProfiling(profilePrefix); err != nil {
			return nil, fmt.Errorf("vlm: mask_decoder enable profiling for EP certification: %w", err)
		}
	}
	sess, err := eng.NewSession(m.MaskGraphPath, o)
	if err != nil {
		return nil, fmt.Errorf("vlm: create mask_decoder session: %w", err)
	}
	if err := validateMaskSessionContract(sess, m); err != nil {
		sess.Destroy()
		return nil, err
	}
	return sess, nil
}

// validateMaskSessionContract checks the mask decoder graph I/O names and its
// FP32-only element type contract.
func validateMaskSessionContract(sess *ort.Session, m *validatedManifest) error {
	if sess == nil {
		return fmt.Errorf("vlm: mask_decoder session is nil")
	}
	wantInputs := []string{
		"cnn_image",
		"premerge_features_0", "premerge_features_1", "premerge_features_2", "premerge_features_3",
		"t_seg", "boxes",
	}
	wantOutputs := []string{"mask_logits", "mask_logits_aux", "mask_logits_coarse", "mask_logits_lowres"}
	if err := checkSessionIONames(sess, "mask_decoder", wantInputs, wantOutputs); err != nil {
		return err
	}
	for i, name := range sess.InputNames {
		got, err := sess.GetInputElementType(i)
		if err != nil {
			return fmt.Errorf("vlm: mask_decoder input %q element type: %w", name, err)
		}
		if got != ort.TensorElementDataTypeFloat {
			return fmt.Errorf("vlm: mask_decoder input %q dtype=%d, want float32 for precision %q", name, got, m.Raw.VLM.MaskDecoder.Precision)
		}
	}
	for i, name := range sess.OutputNames {
		got, err := sess.GetOutputElementType(i)
		if err != nil {
			return fmt.Errorf("vlm: mask_decoder output %q element type: %w", name, err)
		}
		if got != ort.TensorElementDataTypeFloat {
			return fmt.Errorf("vlm: mask_decoder output %q dtype=%d, want float32 for precision %q", name, got, m.Raw.VLM.MaskDecoder.Precision)
		}
	}
	return nil
}

// checkSessionIONames verifies that sess exposes every required input/output.
func checkSessionIONames(sess *ort.Session, sessionName string, wantInputs, wantOutputs []string) error {
	haveIn := make(map[string]struct{}, len(sess.InputNames))
	for _, n := range sess.InputNames {
		haveIn[n] = struct{}{}
	}
	for _, want := range wantInputs {
		if _, ok := haveIn[want]; !ok {
			return fmt.Errorf("vlm: %s session missing required input %q", sessionName, want)
		}
	}
	haveOut := make(map[string]struct{}, len(sess.OutputNames))
	for _, n := range sess.OutputNames {
		haveOut[n] = struct{}{}
	}
	for _, want := range wantOutputs {
		if _, ok := haveOut[want]; !ok {
			return fmt.Errorf("vlm: %s session missing required output %q", sessionName, want)
		}
	}
	return nil
}

// initDecoderBinding creates the reusable decoder IoBinding and caches the
// provider-assigned output memory info for every decoder output. It must be
// called after the decoder session and validateSessionContract are ready.
func (rs *runtimeSessions) initDecoderBinding() error {
	if rs.decoderBinding != nil {
		return nil
	}
	binding, err := rs.decoderSess.NewIoBinding()
	if err != nil {
		return fmt.Errorf("vlm: create decoder IoBinding: %w", err)
	}
	infos, err := rs.decoderSess.OutputMemoryInfos()
	if err != nil {
		binding.Destroy()
		return fmt.Errorf("vlm: query decoder output memory info: %w", err)
	}
	if len(infos) != len(rs.decoderSess.OutputNames) {
		binding.Destroy()
		return fmt.Errorf("vlm: decoder output memory info count %d != output count %d", len(infos), len(rs.decoderSess.OutputNames))
	}
	mem := make(map[string]*ort.MemoryInfo, len(infos))
	for i, name := range rs.decoderSess.OutputNames {
		if infos[i] == nil {
			binding.Destroy()
			return fmt.Errorf("vlm: decoder output %q has nil memory info", name)
		}
		mem[name] = infos[i]
	}
	rs.decoderBinding = binding
	rs.decoderOutputMemory = mem
	return nil
}

func validateSessionContract(rs *runtimeSessions, m *validatedManifest) error {
	text := m.Raw.VLM.Text
	visionOutputs := []string{"image_features", "deepstack_features_0", "deepstack_features_1", "deepstack_features_2"}
	if m.HasMaskDecoder {
		visionOutputs = append(visionOutputs, "premerge_features_0", "premerge_features_1", "premerge_features_2", "premerge_features_3")
	}
	required := []struct {
		name    string
		sess    *ort.Session
		inputs  []string
		outputs []string
	}{
		{
			name:    "vision",
			sess:    rs.visionSess,
			inputs:  []string{"pixel_values", "image_grid_thw"},
			outputs: visionOutputs,
		},
		{
			name:    "embed_tokens",
			sess:    rs.embedSess,
			inputs:  []string{"input_ids", "image_features"},
			outputs: []string{"inputs_embeds"},
		},
		{
			name:    "decoder",
			sess:    rs.decoderSess,
			inputs:  decoderInputNames(text.NumLayers),
			outputs: decoderOutputNames(text.NumLayers),
		},
	}
	actType := ort.TensorElementDataTypeFloat
	if m.ActivationDType == "float16" {
		actType = ort.TensorElementDataTypeFloat16
	}
	intInputs := map[string]map[string]struct{}{
		"vision":       {"image_grid_thw": {}},
		"embed_tokens": {"input_ids": {}},
		"decoder":      {"attention_mask": {}, "position_ids": {}, "past_seq_len": {}},
	}
	for _, req := range required {
		if err := checkSessionIONames(req.sess, req.name, req.inputs, req.outputs); err != nil {
			return err
		}
		// Element-type contract: every non-integer input and every output must
		// match the selected variant activation dtype (FP32 or FP16). This
		// catches manifest graph-path mismatches before inference.
		intSet := intInputs[req.name]
		for i, name := range req.sess.InputNames {
			got, terr := req.sess.GetInputElementType(i)
			if terr != nil {
				return fmt.Errorf("vlm: %s input %q element type: %w", req.name, name, terr)
			}
			want := actType
			if _, isInt := intSet[name]; isInt {
				want = ort.TensorElementDataTypeInt64
			}
			if got != want {
				return fmt.Errorf("vlm: %s input %q dtype=%d, want %d for activation dtype %q", req.name, name, got, want, m.ActivationDType)
			}
		}
		for i, name := range req.sess.OutputNames {
			got, terr := req.sess.GetOutputElementType(i)
			if terr != nil {
				return fmt.Errorf("vlm: %s output %q element type: %w", req.name, name, terr)
			}
			if got != actType {
				return fmt.Errorf("vlm: %s output %q dtype=%d, want %d for activation dtype %q", req.name, name, got, actType, m.ActivationDType)
			}
		}
	}
	return nil
}

func decoderInputNames(numLayers int) []string {
	names := []string{"inputs_embeds", "attention_mask", "position_ids", "past_seq_len", "deepstack_0", "deepstack_1", "deepstack_2"}
	for i := 0; i < numLayers; i++ {
		names = append(names, fmt.Sprintf("past_key_values.%d.key", i), fmt.Sprintf("past_key_values.%d.value", i))
	}
	return names
}

func decoderOutputNames(numLayers int) []string {
	names := []string{"logits", "hidden_last_pre_norm"}
	for i := 0; i < numLayers; i++ {
		names = append(names, fmt.Sprintf("present_key_values.%d.key", i), fmt.Sprintf("present_key_values.%d.value", i))
	}
	return names
}

func verifyStrictCUDA(rs *runtimeSessions, m *validatedManifest) error {
	sessions := []struct {
		name string
		sess *ort.Session
	}{
		{"vision", rs.visionSess},
		{"decoder", rs.decoderSess},
	}
	if rs.embedSess != nil && !rs.embedOnCPU {
		sessions = append(sessions, struct {
			name string
			sess *ort.Session
		}{"embed_tokens", rs.embedSess})
	}
	if rs.maskOnGPU && rs.maskSess != nil {
		sessions = append(sessions, struct {
			name string
			sess *ort.Session
		}{"mask_decoder", rs.maskSess})
	}
	for _, item := range sessions {
		inNames, err := item.sess.EPDeviceNamesForInputs()
		if err != nil {
			return fmt.Errorf("vlm: strict CUDA verify %s inputs: %w", item.name, err)
		}
		for i, ep := range inNames {
			if ep != cudaEPName {
				inputName := fmt.Sprintf("#%d", i)
				if i < len(item.sess.InputNames) {
					inputName = item.sess.InputNames[i]
				}
				return fmt.Errorf("vlm: strict CUDA verification failed: %s input %s assigned to EP %q, want %q", item.name, inputName, ep, cudaEPName)
			}
		}
		outNames, err := item.sess.EPDeviceNamesForOutputs()
		if err != nil {
			return fmt.Errorf("vlm: strict CUDA verify %s outputs: %w", item.name, err)
		}
		for i, ep := range outNames {
			if ep != cudaEPName {
				outputName := fmt.Sprintf("#%d", i)
				if i < len(item.sess.OutputNames) {
					outputName = item.sess.OutputNames[i]
				}
				return fmt.Errorf("vlm: strict CUDA verification failed: %s output %s assigned to EP %q, want %q", item.name, outputName, ep, cudaEPName)
			}
		}
	}
	return nil
}

// setupCUDA builds CUDA sessions fail-closed. vision and embed_tokens are
// created with session.disable_cpu_ep_fallback=1. The exported decoder graph
// contains dynamic Shape-derived int64 metadata nodes that ONNX Runtime's
// CUDA EP intentionally assigns to CPU even though every compute node is on
// CUDA; when strict creation is rejected only for that reason, the decoder is
// created with CUDA EP appended, verified via EP graph assignment information
// and a one-shot profiling probe to ensure that every CPU-assigned node is a
// small integer/boolean shape-metadata node, and never silently falls back to
// a CPU decode path.
func (e *Engine) setupCUDA() (*runtimeSessions, error) {
	eng := e.ortEng
	m := e.manifest
	libPath, err := e.cfg.resolveCUDAProviderLib()
	if err != nil {
		return nil, err
	}
	if _, err := os.Stat(libPath); err != nil {
		return nil, fmt.Errorf("vlm: CUDA provider library %q: %w", libPath, err)
	}
	regName := cudaEPName
	regErr := eng.RegisterExecutionProviderLibrary(regName, libPath)
	registeredByUs := regErr == nil
	cleanupRegistration := func() {
		if registeredByUs {
			_ = eng.UnregisterExecutionProviderLibrary(regName)
			registeredByUs = false
		}
	}
	// If registration failed, continue only if CUDA devices are already visible
	// (for example another live engine registered the same library).
	devices, devErr := eng.GetEPDevices()
	if devErr != nil {
		cleanupRegistration()
		if regErr != nil {
			return nil, fmt.Errorf("vlm: register CUDA provider library %q failed (%v); GetEPDevices also failed: %w", libPath, regErr, devErr)
		}
		return nil, fmt.Errorf("vlm: enumerate execution provider devices: %w", devErr)
	}
	var cudaDev *ort.EPDevice
	available := make([]string, 0, len(devices))
	for _, d := range devices {
		available = append(available, fmt.Sprintf("%s(%s,id=%d)", d.EPName, d.HardwareTypeName(), d.DeviceID))
		if d.EPName != cudaEPName {
			continue
		}
		if d.HardwareType == 1 { // GPU
			if cudaDev == nil || d.DeviceID < cudaDev.DeviceID {
				cudaDev = d
			}
		} else if cudaDev == nil {
			cudaDev = d
		}
	}
	if cudaDev == nil {
		cleanupRegistration()
		if regErr != nil {
			return nil, fmt.Errorf("vlm: register CUDA provider library %q failed: %w", libPath, regErr)
		}
		return nil, fmt.Errorf("vlm: CUDAExecutionProvider not exposed by GetEPDevices (available: %s)", strings.Join(available, ", "))
	}

	// GPU init order required by the design: register provider library ->
	// GetEPDevices -> create SessionOptions -> append EP -> create sessions.
	strictOpts, err := newCommonSessionOptions(eng, e.cfg)
	if err != nil {
		cleanupRegistration()
		return nil, err
	}
	defer strictOpts.Destroy()
	if err := strictOpts.AppendExecutionProviderV2(cudaDev, cudaProviderOptions()); err != nil {
		cleanupRegistration()
		return nil, fmt.Errorf("vlm: append CUDA EP device: %w", err)
	}
	if err := strictOpts.AddConfigEntry("session.disable_cpu_ep_fallback", "1"); err != nil {
		cleanupRegistration()
		return nil, fmt.Errorf("vlm: enforce strict EP (disable_cpu_ep_fallback): %w", err)
	}
	if err := strictOpts.AddConfigEntry("session.disable_prepacking", "1"); err != nil {
		cleanupRegistration()
		return nil, fmt.Errorf("vlm: disable CUDA prepacking for strict sessions: %w", err)
	}
	rs := &runtimeSessions{}
	rs.embedOnCPU = !e.cfg.EmbedOnGPU
	e.sessions = rs
	fail := func(err error) (*runtimeSessions, error) {
		e.sessions = nil
		_ = rs.destroy()
		cleanupRegistration()
		return nil, err
	}
	rs.visionSess, err = eng.NewSession(m.VisionPath, strictOpts)
	if err != nil {
		return fail(fmt.Errorf("vlm: create vision session: %w", err))
	}
	if e.cfg.EmbedOnGPU {
		rs.embedSess, err = eng.NewSession(m.EmbedPath, strictOpts)
		if err != nil {
			return fail(fmt.Errorf("vlm: create embed_tokens CUDA session: %w", err))
		}
	} else {
		embedOpts, embedErr := newCommonSessionOptions(eng, e.cfg)
		if embedErr != nil {
			return fail(fmt.Errorf("vlm: create embed_tokens CPU options: %w", embedErr))
		}
		rs.embedSess, embedErr = eng.NewSession(m.EmbedPath, embedOpts)
		embedOpts.Destroy()
		if embedErr != nil {
			return fail(fmt.Errorf("vlm: create embed_tokens CPU session: %w", embedErr))
		}
	}

	var profileDir string
	defer func() {
		if profileDir != "" {
			_ = os.RemoveAll(profileDir)
		}
	}()
	// Decoder: do not probe strict creation first. A failed strict decoder
	// initialization after loading ~6.8 GiB of external weights retains
	// substantial memory in ORT 1.32 (blocking the subsequent valid session),
	// and the exported graph deterministically contains dynamic Shape-derived
	// int64 nodes that ORT assigns to CPU. Create the CUDA decoder with graph
	// assignment recording and profiling so the certified validation below
	// can prove every CPU-assigned node is small integer/boolean metadata.
	certOpts, certErr := newCommonSessionOptions(eng, e.cfg)
	if certErr != nil {
		return fail(fmt.Errorf("vlm: create certified decoder options: %w", certErr))
	}
	defer certOpts.Destroy()
	if certErr := certOpts.AppendExecutionProviderV2(cudaDev, cudaProviderOptions()); certErr != nil {
		return fail(fmt.Errorf("vlm: append CUDA EP device for certified decoder: %w", certErr))
	}
	if !e.cfg.recordEPGraph {
		if certErr := certOpts.AddConfigEntry("session.record_ep_graph_assignment_info", "1"); certErr != nil {
			return fail(fmt.Errorf("vlm: enable EP graph assignment recording: %w", certErr))
		}
	}
	if certErr := certOpts.AddConfigEntry("session.disable_prepacking", "1"); certErr != nil {
		return fail(fmt.Errorf("vlm: disable CUDA prepacking for decoder: %w", certErr))
	}
	profileDir, certErr = os.MkdirTemp("", "raven-vlm-profile-*")
	if certErr != nil {
		return fail(fmt.Errorf("vlm: create profiling directory: %w", certErr))
	}
	if certErr := certOpts.EnableProfiling(filepath.Join(profileDir, "decoder")); certErr != nil {
		return fail(fmt.Errorf("vlm: enable decoder profiling for EP validation: %w", certErr))
	}
	rs.decoderSess, certErr = eng.NewSession(m.DecoderPath, certOpts)
	if certErr != nil {
		return fail(fmt.Errorf("vlm: create decoder session (certified CUDA): %w", certErr))
	}

	if err := validateSessionContract(rs, m); err != nil {
		return fail(err)
	}
	if err := rs.initDecoderBinding(); err != nil {
		return fail(err)
	}
	if m.HasMaskDecoder {
		if e.cfg.maskDecodeProvider() == MaskDecodeProviderCUDA {
			maskProfileDir, mdErr := os.MkdirTemp("", "raven-vlm-mask-profile-*")
			if mdErr != nil {
				return fail(fmt.Errorf("vlm: create mask decoder profiling directory: %w", mdErr))
			}
			rs.maskProfileDir = maskProfileDir
			rs.maskOnGPU = true
			rs.maskSess, certErr = createMaskSession(eng, m, e.cfg, cudaDev, filepath.Join(maskProfileDir, "mask"))
		} else {
			rs.maskSess, certErr = createMaskSession(eng, m, e.cfg, nil, "")
		}
		if certErr != nil {
			return fail(certErr)
		}
	}
	if err := verifyStrictCUDA(rs, m); err != nil {
		return fail(err)
	}
	if err := e.probeEmbedOnCUDA(rs); err != nil {
		return fail(fmt.Errorf("vlm: CUDA embed probe inference failed: %w", err))
	}
	if err := e.probeDecoderOnCUDA(rs); err != nil {
		return fail(fmt.Errorf("vlm: CUDA decoder probe inference failed: %w", err))
	}
	profilePath, profErr := rs.decoderSess.EndProfiling()
	if profErr != nil {
		return fail(fmt.Errorf("vlm: end decoder profiling: %w", profErr))
	}
	if certErr := certifyDecoderCUDA(rs.decoderSess, profilePath); certErr != nil {
		return fail(fmt.Errorf("vlm: certified CUDA decoder validation failed: %w", certErr))
	}
	if profileDir != "" {
		_ = os.RemoveAll(profileDir)
		profileDir = ""
	}
	rs.provider = "cuda"
	rs.cuda = true
	rs.strictEP = true
	rs.registeredEP = ""
	if registeredByUs {
		rs.registeredEP = regName
	}
	return rs, nil
}

// allowedMetadataCPUOpTypes lists operator types that may execute CPU-side in
// the exported decoder graph when ONNX Runtime routes dynamic shape metadata
// through the CPU EP. Every such node must additionally be verified by
// profiling to have only small integer/boolean inputs and outputs.
var allowedMetadataCPUOpTypes = map[string]struct{}{
	"Shape":          {},
	"Gather":         {},
	"Concat":         {},
	"Sub":            {},
	"Add":            {},
	"Mul":            {},
	"Div":            {},
	"Unsqueeze":      {},
	"Squeeze":        {},
	"Slice":          {},
	"Range":          {},
	"Cast":           {},
	"Equal":          {},
	"Less":           {},
	"LessOrEqual":    {},
	"GreaterOrEqual": {},
	"Not":            {},
	"And":            {},
	"Min":            {},
	"Max":            {},
	"Where":          {},
	"Expand":         {},
	// Greater and Or appear as CPU-side shape/branch guards in the mask
	// decoder graph (the If_01905 pooling condition); profiling still requires
	// every CPU-executed tensor to be small integer/boolean metadata (or, for
	// the mask graph only, a scalar float derived from those metadata shapes).
	"Greater": {},
	"Or":      {},
}

type profileEvent struct {
	Cat  string `json:"cat"`
	Name string `json:"name"`
	Args struct {
		Provider        string           `json:"provider"`
		OpName          string           `json:"op_name"`
		InputTypeShape  []map[string]any `json:"input_type_shape"`
		OutputTypeShape []map[string]any `json:"output_type_shape"`
	} `json:"args"`
}

func validateMetadataTypeShapes(shapes []map[string]any) error {
	return validateMetadataTypeShapesMode(shapes, false)
}

// validateMaskMetadataTypeShapes applies the decoder metadata rule to the mask
// decoder graph, additionally allowing scalar float tensors. The mask graph
// casts shape-derived int64 metadata to a scalar float for its pooling guard
// (Cast_00105/Max outputs with shape []); any float tensor with more than one
// element is still rejected as non-metadata.
func validateMaskMetadataTypeShapes(shapes []map[string]any) error {
	return validateMetadataTypeShapesMode(shapes, true)
}

func validateMetadataTypeShapesMode(shapes []map[string]any, allowScalarFloat bool) error {
	for _, m := range shapes {
		if len(m) != 1 {
			return fmt.Errorf("unexpected type/shape map with %d entries", len(m))
		}
		for typ, raw := range m {
			switch typ {
			case "int64", "int32", "uint8", "bool":
			case "float":
				if !allowScalarFloat {
					return fmt.Errorf("non-metadata element type %q on CPU-assigned node", typ)
				}
			default:
				return fmt.Errorf("non-metadata element type %q on CPU-assigned node", typ)
			}
			var dims []float64
			switch v := raw.(type) {
			case []any:
				dims = make([]float64, 0, len(v))
				for _, d := range v {
					f, ok := d.(float64)
					if !ok {
						return fmt.Errorf("non-numeric shape dimension %T", d)
					}
					dims = append(dims, f)
				}
			case []float64:
				dims = v
			default:
				return fmt.Errorf("unexpected shape representation %T for type %q", raw, typ)
			}
			elems := int64(1)
			for _, d := range dims {
				if d < 0 || d != math.Trunc(d) {
					return fmt.Errorf("invalid shape dimension %v for type %q", d, typ)
				}
				elems *= int64(d)
				if elems > 4096 {
					return fmt.Errorf("CPU-assigned metadata tensor is too large (%d elements, type %q)", elems, typ)
				}
			}
			if typ == "float" && elems > 1 {
				return fmt.Errorf("CPU-assigned float tensor is not scalar (%d elements, shape %v)", elems, dims)
			}
		}
	}
	return nil
}

// certifyDecoderCUDA cross-checks the static EP assignment snapshot against a
// real profiling run. It fails closed unless every CPU-assigned node is a
// small integer/boolean shape-metadata node and all compute remains on CUDA.
func certifyDecoderCUDA(decSess *ort.Session, profilePath string) error {
	assignments, err := decSess.EPGraphAssignmentInfo()
	if err != nil {
		return fmt.Errorf("read EP graph assignment: %w", err)
	}
	if len(assignments) == 0 {
		return fmt.Errorf("EP graph assignment is empty")
	}
	assignedCPU := make(map[string]string)
	cudaCount := 0
	for _, sg := range assignments {
		switch sg.EPName {
		case cudaEPName:
			cudaCount += len(sg.Nodes)
		case "CPUExecutionProvider":
			for _, n := range sg.Nodes {
				if _, ok := allowedMetadataCPUOpTypes[n.OperatorType]; !ok {
					return fmt.Errorf("CPU-assigned node %q has disallowed op_type %q", n.Name, n.OperatorType)
				}
				assignedCPU[n.Name] = n.OperatorType
			}
		default:
			return fmt.Errorf("unexpected execution provider %q in graph assignment", sg.EPName)
		}
	}
	if cudaCount == 0 {
		return fmt.Errorf("EP graph assignment has no CUDA nodes")
	}
	if profilePath == "" {
		return fmt.Errorf("profiling returned an empty path")
	}
	raw, err := os.ReadFile(profilePath)
	if err != nil {
		return fmt.Errorf("read profile %q: %w", profilePath, err)
	}
	var events []profileEvent
	if err := json.Unmarshal(raw, &events); err != nil {
		return fmt.Errorf("parse profile %q: %w", profilePath, err)
	}
	profiledCPU := make(map[string]string)
	cudaExecuted := 0
	for _, ev := range events {
		if ev.Cat != "Node" {
			continue
		}
		switch ev.Args.Provider {
		case cudaEPName:
			cudaExecuted++
		case "CPUExecutionProvider":
			if _, ok := allowedMetadataCPUOpTypes[ev.Args.OpName]; !ok {
				return fmt.Errorf("profiled CPU node %q has disallowed op_type %q", ev.Name, ev.Args.OpName)
			}
			if err := validateMetadataTypeShapes(ev.Args.InputTypeShape); err != nil {
				return fmt.Errorf("profiled CPU node %q inputs: %w", ev.Name, err)
			}
			if err := validateMetadataTypeShapes(ev.Args.OutputTypeShape); err != nil {
				return fmt.Errorf("profiled CPU node %q outputs: %w", ev.Name, err)
			}
			name := strings.TrimSuffix(ev.Name, "_kernel_time")
			profiledCPU[name] = ev.Args.OpName
		default:
			return fmt.Errorf("node %q ran on unexpected provider %q", ev.Name, ev.Args.Provider)
		}
	}
	if cudaExecuted == 0 {
		return fmt.Errorf("profile contains no executed CUDA nodes")
	}
	if len(profiledCPU) != len(assignedCPU) {
		return fmt.Errorf("profiled CPU node count %d != graph-assigned CPU node count %d", len(profiledCPU), len(assignedCPU))
	}
	for name, op := range assignedCPU {
		profOp, ok := profiledCPU[name]
		if !ok {
			return fmt.Errorf("graph-assigned CPU node %q was not observed in profile", name)
		}
		if profOp != op {
			return fmt.Errorf("CPU node %q op mismatch: assignment=%q profile=%q", name, op, profOp)
		}
	}
	return nil
}

// certifyMaskDecoderCUDA cross-checks the mask decoder's static EP assignment
// snapshot against the first real profiling run. Unlike the decoder graph,
// the pre-optimization assignment contains nodes eliminated by ORT graph
// optimization (and the unexecuted If branch), so every profiled CPU node must
// match an assigned CPU metadata node rather than requiring equal counts.
// Static CPU-assigned op types are restricted to allowedMetadataCPUOpTypes;
// every executed CPU node must additionally carry only small scalar/int64/bool
// metadata tensors, and at least one node must have executed on CUDA.
func certifyMaskDecoderCUDA(maskSess *ort.Session, profilePath string) error {
	if maskSess == nil {
		return fmt.Errorf("mask decoder session is nil")
	}
	assignments, err := maskSess.EPGraphAssignmentInfo()
	if err != nil {
		return fmt.Errorf("read EP graph assignment: %w", err)
	}
	return certifyMaskDecoderProfile(assignments, profilePath)
}

// certifyMaskDecoderProfile is the pure assignment+profile check behind
// certifyMaskDecoderCUDA (split out for deterministic unit tests).
func certifyMaskDecoderProfile(assignments []ort.EPAssignedSubgraph, profilePath string) error {
	if len(assignments) == 0 {
		return fmt.Errorf("EP graph assignment is empty")
	}
	assignedCPU := make(map[string]string)
	cudaCount := 0
	for _, sg := range assignments {
		switch sg.EPName {
		case cudaEPName:
			cudaCount += len(sg.Nodes)
		case "CPUExecutionProvider":
			for _, n := range sg.Nodes {
				if _, ok := allowedMetadataCPUOpTypes[n.OperatorType]; !ok {
					return fmt.Errorf("CPU-assigned node %q has disallowed op_type %q", n.Name, n.OperatorType)
				}
				assignedCPU[n.Name] = n.OperatorType
			}
		default:
			return fmt.Errorf("unexpected execution provider %q in graph assignment", sg.EPName)
		}
	}
	if cudaCount == 0 {
		return fmt.Errorf("EP graph assignment has no CUDA nodes")
	}
	if profilePath == "" {
		return fmt.Errorf("profiling returned an empty path")
	}
	raw, err := os.ReadFile(profilePath)
	if err != nil {
		return fmt.Errorf("read profile %q: %w", profilePath, err)
	}
	var events []profileEvent
	if err := json.Unmarshal(raw, &events); err != nil {
		return fmt.Errorf("parse profile %q: %w", profilePath, err)
	}
	profiledCPU := make(map[string]string)
	cudaExecuted := 0
	for _, ev := range events {
		if ev.Cat != "Node" {
			continue
		}
		switch ev.Args.Provider {
		case cudaEPName:
			cudaExecuted++
		case "CPUExecutionProvider":
			if _, ok := allowedMetadataCPUOpTypes[ev.Args.OpName]; !ok {
				return fmt.Errorf("profiled CPU node %q has disallowed op_type %q", ev.Name, ev.Args.OpName)
			}
			if err := validateMaskMetadataTypeShapes(ev.Args.InputTypeShape); err != nil {
				return fmt.Errorf("profiled CPU node %q inputs: %w", ev.Name, err)
			}
			if err := validateMaskMetadataTypeShapes(ev.Args.OutputTypeShape); err != nil {
				return fmt.Errorf("profiled CPU node %q outputs: %w", ev.Name, err)
			}
			name := strings.TrimSuffix(ev.Name, "_kernel_time")
			assignedOp, ok := assignedCPU[name]
			if !ok {
				return fmt.Errorf("profiled CPU node %q is not in graph-assigned CPU nodes", name)
			}
			if assignedOp != ev.Args.OpName {
				return fmt.Errorf("CPU node %q op mismatch: assignment=%q profile=%q", name, assignedOp, ev.Args.OpName)
			}
			profiledCPU[name] = ev.Args.OpName
		default:
			return fmt.Errorf("node %q ran on unexpected provider %q", ev.Name, ev.Args.Provider)
		}
	}
	if cudaExecuted == 0 {
		return fmt.Errorf("profile contains no executed CUDA nodes")
	}
	return nil
}

// certifyMaskCUDA ends the one-shot first-run mask profile and certifies the
// CUDA session. The result is cached for the lifetime of the sessions object;
// failure is sticky so subsequent DecodeMasks calls also fail closed.
func (rs *runtimeSessions) certifyMaskCUDA() error {
	if rs == nil || !rs.maskOnGPU || rs.maskSess == nil {
		return nil
	}
	if rs.maskCertified {
		return nil
	}
	if rs.maskCertErr != nil {
		return rs.maskCertErr
	}
	profilePath, err := rs.maskSess.EndProfiling()
	cleanup := func() {
		if rs.maskProfileDir != "" {
			_ = os.RemoveAll(rs.maskProfileDir)
			rs.maskProfileDir = ""
		}
	}
	if err != nil {
		cleanup()
		rs.maskCertErr = fmt.Errorf("vlm: end CUDA mask decoder profiling: %w", err)
		return rs.maskCertErr
	}
	certErr := certifyMaskDecoderCUDA(rs.maskSess, profilePath)
	cleanup()
	if certErr != nil {
		rs.maskCertErr = fmt.Errorf("vlm: certified CUDA mask decoder validation failed: %w", certErr)
		return rs.maskCertErr
	}
	rs.maskCertified = true
	rs.maskCertifiedFlag.Store(true)
	return nil
}

// probeDecoderOnCUDA runs a minimal one-token decoder step with zero-length
// past KV on the active session so RequireGPU proves real inference, not only
// device discovery or session creation.
func (e *Engine) probeDecoderOnCUDA(rs *runtimeSessions) error {
	m := e.manifest.Raw
	text := m.VLM.Text
	hiddenSize := text.HiddenSize
	embeds, err := e.newFloatTensor(
		[]int64{1, 1, int64(hiddenSize)},
		make([]float32, hiddenSize),
	)
	if err != nil {
		return err
	}
	zeros := make([]float32, hiddenSize)
	cache, err := e.newDecoderKVCache(1)
	if err != nil {
		embeds.Destroy()
		return err
	}
	defer cache.destroy()
	logits, hidden, err := e.runDecoderStep(context.Background(), embeds, 1, 0, []int64{0, 0, 0}, [3][]float32{zeros, zeros, zeros}, cache)
	if err != nil {
		return err
	}
	if len(logits) != text.VocabSize {
		return fmt.Errorf("decoder probe logits length %d != vocab %d", len(logits), text.VocabSize)
	}
	for _, v := range logits {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return fmt.Errorf("decoder probe logits contain non-finite value")
		}
	}
	if len(hidden) != hiddenSize {
		return fmt.Errorf("decoder probe hidden length %d != %d", len(hidden), hiddenSize)
	}
	return nil
}

// probeEmbedOnCUDA verifies that at least one real inference run actually
// executes on CUDA under strict EP settings (not merely that a device was
// reported or a session was created).
func (e *Engine) probeEmbedOnCUDA(rs *runtimeSessions) error {
	m := e.manifest.Raw
	text := m.VLM.Text
	ids, err := e.ortEng.NewTensorWithType([]int64{1, 1}, ort.TensorElementDataTypeInt64, []int64{int64(text.PadTokenID)})
	if err != nil {
		return err
	}
	defer ids.Destroy()
	img, err := e.newFloatTensor([]int64{0, int64(text.HiddenSize)}, []float32{})
	if err != nil {
		return err
	}
	defer img.Destroy()
	outs, err := rs.embedSess.Run(map[string]*ort.Value{
		"input_ids":      ids,
		"image_features": img,
	})
	if err != nil {
		return err
	}
	defer destroyValueMap(outs)
	emb, ok := outs["inputs_embeds"]
	if !ok {
		return fmt.Errorf("probe embed run missing inputs_embeds output")
	}
	shape, err := emb.GetShape()
	if err != nil {
		return fmt.Errorf("probe embed shape: %w", err)
	}
	if len(shape) != 3 || shape[0] != 1 || shape[1] != 1 || shape[2] != int64(text.HiddenSize) {
		return fmt.Errorf("probe embed shape mismatch: got %v, want [1 1 %d]", shape, text.HiddenSize)
	}
	data, err := ort.GetTensorDataFloat32(emb)
	if err != nil {
		return fmt.Errorf("probe embed read: %w", err)
	}
	for _, v := range data {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return fmt.Errorf("probe embed output contains non-finite value")
		}
	}
	return nil
}

func (e *Engine) setupCPU() (*runtimeSessions, error) {
	if e.cfg.maskDecodeProvider() == MaskDecodeProviderCUDA {
		return nil, fmt.Errorf("vlm: MaskDecodeProvider=%q requires CUDA execution provider", MaskDecodeProviderCUDA)
	}
	eng := e.ortEng
	opts, err := newCommonSessionOptions(eng, e.cfg)
	if err != nil {
		return nil, err
	}
	defer opts.Destroy()
	rs, err := createThreeSessions(eng, opts, e.manifest, e.cfg)
	if err != nil {
		return nil, err
	}
	rs.provider = "cpu"
	rs.cuda = false
	return rs, nil
}

func (r *runtimeSessions) close(eng *ort.Engine) error {
	if r == nil {
		return nil
	}
	var firstErr error
	if err := r.destroy(); err != nil && firstErr == nil {
		firstErr = err
	}
	if r.registeredEP != "" && eng != nil {
		if err := eng.UnregisterExecutionProviderLibrary(r.registeredEP); err != nil && firstErr == nil {
			firstErr = err
		}
		r.registeredEP = ""
	}
	return firstErr
}

var _ = runtime.GOOS
