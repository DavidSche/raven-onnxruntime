package vlm

import (
	"context"
	"errors"
	"fmt"
	"image"
	"math"
	"os"
	"strconv"
	"sync"
	"time"

	"github.com/DavidSche/raven-onnxruntime/ort"
	"github.com/DavidSche/raven-onnxruntime/vision/vlm/imageproc"
	"github.com/DavidSche/raven-onnxruntime/vision/vlm/mrope"
	"github.com/DavidSche/raven-onnxruntime/vision/vlm/tokenizer"
)

// Engine is the generic Qwen3-VL / WeVisOne-VL ONNX inference engine. It owns
// the three ORT sessions and serializes Generate calls; the shared *ort.Engine
// obtained through vision.OnnxConfig is borrowed, never destroyed here.
type Engine struct {
	cfg      Config
	manifest *validatedManifest
	ortEng   *ort.Engine
	tok      *tokenizer.Tokenizer
	sessions *runtimeSessions
	limits   SafetyLimits
	info     ExecutionInfo

	opMu      sync.Mutex
	destroyed bool

	// decodeStepObserver, firstTokenObserver, prefillChunkRunObserver, and
	// prefillChunkDoneObserver are test/benchmark-only hooks that do not change
	// production behavior.
	decodeStepObserver       func(step, historyLen int, d time.Duration)
	firstTokenObserver       func(promptPrep, prefill, firstSample time.Duration)
	prefillChunkRunObserver  func(start, end int)
	prefillChunkDoneObserver func(start, end int, elapsed time.Duration)

	// profilePrefix is a benchmark/test-only hook. When non-empty, every
	// session Run records a per-run ORT profile with this prefix + session name.
	profilePrefix string
}

var _ Generator = (*Engine)(nil)

// activationElementType maps the manifest variant activation dtype to the ORT
// tensor element type used for every floating-point graph input/output.
func (e *Engine) activationElementType() ort.TensorElementDataType {
	if e.manifest != nil && e.manifest.ActivationDType == "float16" {
		return ort.TensorElementDataTypeFloat16
	}
	return ort.TensorElementDataTypeFloat
}

// usesDynamicKV reports whether the manifest declares contract v4, where KV
// inputs and attention_mask have exact logical length instead of a fixed
// capacity.
func (e *Engine) usesDynamicKV() bool {
	return e != nil && e.manifest != nil && e.manifest.Raw != nil &&
		e.manifest.Raw.VLM.GraphContractVersion >= DynamicKVGraphContractVersion
}

// newFloatTensor creates an activation-dtype tensor from host float32 data.
// For the FP16 variant values are rounded to binary16 with round-to-nearest-
// even in one pass; for FP32 this is identical to NewTensorWithType(Float,...).
func (e *Engine) newFloatTensor(shape []int64, data []float32) (*ort.Value, error) {
	if e.activationElementType() == ort.TensorElementDataTypeFloat16 {
		return e.ortEng.NewFloat16TensorFromFloat32(shape, data)
	}
	return e.ortEng.NewTensorWithType(shape, ort.TensorElementDataTypeFloat, data)
}

// runWithOptionsContext runs one ORT operation, optionally with profiling, and
// arms a RunOptions terminate watcher when ctx is cancellable. The watcher is
// always joined before the RunOptions is destroyed, and non-cancellable
// contexts (Done()==nil) without profiling keep the plain zero-overhead path.
// Callers distinguish cancellation from real failures by checking ctx.Err().
func (e *Engine) runWithOptionsContext(
	ctx context.Context,
	profileName string,
	runPlain func() error,
	runOptions func(*ort.RunOptions) error,
) error {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	profiling := profileName != ""
	if !profiling && ctx.Done() == nil {
		return runPlain()
	}
	ro, err := e.ortEng.NewRunOptions()
	if err != nil {
		return fmt.Errorf("create run options: %w", err)
	}
	defer func() { _ = ro.Destroy() }()
	if profiling {
		if err := ro.EnableProfiling(profileName); err != nil {
			return fmt.Errorf("enable run profiling: %w", err)
		}
	}
	if ctx.Done() == nil {
		return runOptions(ro)
	}
	stop := make(chan struct{})
	watchDone := make(chan struct{})
	var terminateErr error
	go func() {
		defer close(watchDone)
		select {
		case <-ctx.Done():
			terminateErr = ro.SetTerminate()
		case <-stop:
		}
	}()
	runErr := runOptions(ro)
	close(stop)
	<-watchDone
	if runErr != nil && terminateErr != nil {
		return fmt.Errorf("%w (SetTerminate: %v)", runErr, terminateErr)
	}
	return runErr
}

// runSession executes a session, optionally enabling per-run ORT profiling for
// benchmark/test diagnostics (profilePrefix empty in production), and terminates
// an in-flight run promptly when ctx is cancelled.
func (e *Engine) runSession(ctx context.Context, name string, sess *ort.Session, inputs map[string]*ort.Value) (map[string]*ort.Value, error) {
	profileName := ""
	if e.profilePrefix != "" {
		profileName = e.profilePrefix + "_" + name
	}
	var outs map[string]*ort.Value
	err := e.runWithOptionsContext(ctx, profileName,
		func() error {
			var runErr error
			outs, runErr = sess.Run(inputs)
			return runErr
		},
		func(ro *ort.RunOptions) error {
			var runErr error
			outs, runErr = sess.RunWithOptions(inputs, ro)
			return runErr
		},
	)
	if err != nil {
		return nil, err
	}
	return outs, nil
}

// runSessionWithOutputs is runSession with explicit output-subset selection
// (used by mask decoding to request only mask_logits and prune the auxiliary
// unrequested graph outputs). Cancellation and profiling behavior is identical.
func (e *Engine) runSessionWithOutputs(ctx context.Context, name string, sess *ort.Session, inputs map[string]*ort.Value, outputNames []string) (map[string]*ort.Value, error) {
	profileName := ""
	if e.profilePrefix != "" {
		profileName = e.profilePrefix + "_" + name
	}
	var outs map[string]*ort.Value
	err := e.runWithOptionsContext(ctx, profileName,
		func() error {
			var runErr error
			outs, runErr = sess.RunWithOutputs(inputs, outputNames)
			return runErr
		},
		func(ro *ort.RunOptions) error {
			var runErr error
			outs, runErr = sess.RunWithOptionsAndOutputs(inputs, ro, outputNames)
			return runErr
		},
	)
	if err != nil {
		return nil, err
	}
	return outs, nil
}

// runDecoderBinding executes one decoder step through the reusable IoBinding,
// writing KV outputs directly into the cache's preallocated output buffers and
// logits/hidden into reusable host-readable output buffers. All bound values
// are owned by the cache; binding references are cleared before return.
func (e *Engine) runDecoderBinding(ctx context.Context, binding *ort.IoBinding, cache *decoderKVCache, inputs map[string]*ort.Value) error {
	rs := e.sessions
	sess := rs.decoderSess
	binding.ClearBoundInputs()
	binding.ClearBoundOutputs()
	defer binding.ClearBoundInputs()
	defer binding.ClearBoundOutputs()

	for _, name := range sess.InputNames {
		val, ok := inputs[name]
		if !ok || val == nil {
			return fmt.Errorf("decoder binding: missing input %q", name)
		}
		if err := binding.BindInput(name, val); err != nil {
			return fmt.Errorf("decoder binding: bind input %q: %w", name, err)
		}
	}
	outKV := cache.outputKV()
	for _, name := range sess.OutputNames {
		var val *ort.Value
		switch name {
		case "logits":
			val = cache.logitsOut
		case "hidden_last_pre_norm":
			val = cache.hiddenOut
		default:
			val = outKV[name]
		}
		if val == nil {
			return fmt.Errorf("decoder binding: missing preallocated output value for %q", name)
		}
		if err := binding.BindOutput(name, val); err != nil {
			return fmt.Errorf("decoder binding: bind output %q: %w", name, err)
		}
	}
	if err := binding.SynchronizeBoundInputs(); err != nil {
		return fmt.Errorf("decoder binding: %w", err)
	}
	profileName := ""
	if e.profilePrefix != "" {
		profileName = e.profilePrefix + "_decoder"
	}
	if err := e.runWithOptionsContext(ctx, profileName,
		func() error { return binding.Run() },
		func(ro *ort.RunOptions) error { return binding.RunWithOptions(ro) },
	); err != nil {
		return fmt.Errorf("decoder binding: %w", err)
	}
	if err := binding.SynchronizeBoundOutputs(); err != nil {
		return fmt.Errorf("decoder binding: %w", err)
	}
	return nil
}

// runDecoderDynamicBinding executes one contract-v4 decoder step. KV outputs
// are allocated on the EP's output memory info with exact length totalLen and
// adopted by the cache; logits/hidden use the reusable host-readable buffers.
func (e *Engine) runDecoderDynamicBinding(ctx context.Context, binding *ort.IoBinding, cache *decoderKVCache, inputs map[string]*ort.Value, totalLen, layers, numKV, headDim int) (map[string]*ort.Value, error) {
	rs := e.sessions
	sess := rs.decoderSess
	binding.ClearBoundInputs()
	binding.ClearBoundOutputs()
	defer binding.ClearBoundInputs()
	defer binding.ClearBoundOutputs()

	for _, name := range sess.InputNames {
		val, ok := inputs[name]
		if !ok || val == nil {
			return nil, fmt.Errorf("decoder binding: missing input %q", name)
		}
		if err := binding.BindInput(name, val); err != nil {
			return nil, fmt.Errorf("decoder binding: bind input %q: %w", name, err)
		}
	}
	for _, name := range sess.OutputNames {
		switch name {
		case "logits":
			if err := binding.BindOutput(name, cache.logitsOut); err != nil {
				return nil, fmt.Errorf("decoder binding: bind output %q: %w", name, err)
			}
		case "hidden_last_pre_norm":
			if err := binding.BindOutput(name, cache.hiddenOut); err != nil {
				return nil, fmt.Errorf("decoder binding: bind output %q: %w", name, err)
			}
		default:
			mi := rs.decoderOutputMemory[name]
			if mi == nil {
				return nil, fmt.Errorf("decoder KV cache: missing output memory info for %q", name)
			}
			if err := binding.BindOutputToDevice(name, mi); err != nil {
				return nil, fmt.Errorf("decoder binding: bind dynamic output %q: %w", name, err)
			}
		}
	}
	if err := binding.SynchronizeBoundInputs(); err != nil {
		return nil, fmt.Errorf("decoder binding: %w", err)
	}
	profileName := ""
	if e.profilePrefix != "" {
		profileName = e.profilePrefix + "_decoder"
	}
	if err := e.runWithOptionsContext(ctx, profileName,
		func() error { return binding.Run() },
		func(ro *ort.RunOptions) error { return binding.RunWithOptions(ro) },
	); err != nil {
		return nil, fmt.Errorf("decoder binding: %w", err)
	}
	if err := binding.SynchronizeBoundOutputs(); err != nil {
		return nil, fmt.Errorf("decoder binding: %w", err)
	}
	vals, err := binding.BoundOutputValues()
	if err != nil {
		return nil, fmt.Errorf("decoder binding: outputs: %w", err)
	}
	if len(vals) != len(sess.OutputNames) {
		destroyValueSliceNonNil(vals)
		return nil, fmt.Errorf("decoder binding: output value count %d != %d", len(vals), len(sess.OutputNames))
	}
	nextKV := make(map[string]*ort.Value, 2*layers)
	success := false
	defer func() {
		if !success {
			destroyValueMap(nextKV)
		}
		// Drop wrappers for non-adopted outputs (and adopted wrappers on
		// failure); adopted KV Values are kept alive in nextKV/cache.
		for _, v := range vals {
			if v != nil {
				v.Destroy()
			}
		}
	}()
	wantKVShape := []int64{1, int64(numKV), int64(totalLen), int64(headDim)}
	for i, name := range sess.OutputNames {
		v := vals[i]
		if name == "logits" || name == "hidden_last_pre_norm" {
			// Keep the returned wrapper for the deferred cleanup loop; the
			// host-readable buffers are cache.logitsOut and cache.hiddenOut.
			continue
		}
		if v == nil {
			return nil, fmt.Errorf("decoder: missing output %s", name)
		}
		shape, sErr := v.GetShape()
		if sErr != nil {
			return nil, fmt.Errorf("decoder: shape %s: %w", name, sErr)
		}
		if !shapeEqual(shape, wantKVShape) {
			return nil, fmt.Errorf("decoder: %s shape %v != %v", name, shape, wantKVShape)
		}
		nextKV[name] = v
		vals[i] = nil
		if len(nextKV) > 2*layers {
			return nil, fmt.Errorf("decoder: too many KV outputs")
		}
	}
	if len(nextKV) != 2*layers {
		return nil, fmt.Errorf("decoder: KV output count %d != %d", len(nextKV), 2*layers)
	}
	success = true
	return nextKV, nil
}

// destroyValueSliceNonNil destroys every non-nil Value in vals.
func destroyValueSliceNonNil(vals []*ort.Value) {
	for _, v := range vals {
		if v != nil {
			v.Destroy()
		}
	}
}

type visionOutputs struct {
	features  []float32
	deepstack [3][]float32
	premerge  []VisionFeatureMap
}

func (e *Engine) runVision(ctx context.Context, processed *imageproc.Processed, collectPremerge bool) (*visionOutputs, error) {
	m := e.manifest.Raw
	hiddenSize := m.VLM.Text.HiddenSize
	pv, err := e.newFloatTensor(
		[]int64{int64(processed.PatchRows()), int64(processed.FeatureSize())},
		processed.PixelValues,
	)
	if err != nil {
		return nil, fmt.Errorf("create pixel_values tensor: %w", err)
	}
	defer pv.Destroy()
	thw := processed.ImageGrid.THW()
	grid, err := e.ortEng.NewTensorWithType(
		[]int64{1, 3},
		ort.TensorElementDataTypeInt64,
		[]int64{int64(thw[0]), int64(thw[1]), int64(thw[2])},
	)
	if err != nil {
		return nil, fmt.Errorf("create image_grid_thw tensor: %w", err)
	}
	defer grid.Destroy()
	outs, err := e.runSession(ctx, "vision", e.sessions.visionSess, map[string]*ort.Value{
		"pixel_values":   pv,
		"image_grid_thw": grid,
	})
	if err != nil {
		return nil, err
	}
	defer destroyValueMap(outs)
	visualTokens, err := processed.ImageGrid.VisualTokens(m.VLM.Vision.MergeSize)
	if err != nil {
		return nil, err
	}
	readFeature := func(name string) ([]float32, error) {
		v, ok := outs[name]
		if !ok {
			return nil, fmt.Errorf("vision session missing output %q", name)
		}
		shape, err := v.GetShape()
		if err != nil {
			return nil, fmt.Errorf("vision output %s shape: %w", name, err)
		}
		if len(shape) != 2 || shape[0] != int64(visualTokens) || shape[1] != int64(hiddenSize) {
			return nil, fmt.Errorf("vision output %s shape %v != [%d %d]", name, shape, visualTokens, hiddenSize)
		}
		data, err := ort.GetTensorDataFloat32(v)
		if err != nil {
			return nil, fmt.Errorf("read vision output %s: %w", name, err)
		}
		if len(data) != visualTokens*hiddenSize {
			return nil, fmt.Errorf("vision output %s length %d != %d", name, len(data), visualTokens*hiddenSize)
		}
		for _, x := range data {
			if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
				return nil, fmt.Errorf("vision output %s contains non-finite value", name)
			}
		}
		return data, nil
	}
	out := &visionOutputs{}
	out.features, err = readFeature("image_features")
	if err != nil {
		return nil, err
	}
	for k := 0; k < 3; k++ {
		out.deepstack[k], err = readFeature("deepstack_features_" + strconv.Itoa(k))
		if err != nil {
			return nil, err
		}
	}
	if !collectPremerge {
		return out, nil
	}
	// Pre-merge ViT feature maps keep the unmerged patch grid [1, C, H, W]
	// where H/W are the vision patch grid (processed.ImageGrid.H/W) and C is
	// the vision hidden size (1024). They are consumed by the mask decoder.
	layers := m.VLM.Vision.PremergeFeatureLayers
	if len(layers) != 4 {
		return nil, fmt.Errorf("vision: manifest premerge_feature_layers %v must have 4 entries", layers)
	}
	channels := m.VLM.Vision.HiddenSize
	gridH, gridW := processed.ImageGrid.H, processed.ImageGrid.W
	if channels <= 0 || gridH <= 0 || gridW <= 0 {
		return nil, fmt.Errorf("vision: invalid premerge geometry channels=%d grid=%dx%d", channels, gridH, gridW)
	}
	out.premerge = make([]VisionFeatureMap, len(layers))
	for k := range layers {
		name := "premerge_features_" + strconv.Itoa(k)
		v, ok := outs[name]
		if !ok {
			return nil, fmt.Errorf("vision session missing output %q", name)
		}
		shape, err := v.GetShape()
		if err != nil {
			return nil, fmt.Errorf("vision output %s shape: %w", name, err)
		}
		want := []int64{1, int64(channels), int64(gridH), int64(gridW)}
		if !shapeEqual(shape, want) {
			return nil, fmt.Errorf("vision output %s shape %v != %v", name, shape, want)
		}
		data, err := ort.GetTensorDataFloat32(v)
		if err != nil {
			return nil, fmt.Errorf("read vision output %s: %w", name, err)
		}
		if len(data) != channels*gridH*gridW {
			return nil, fmt.Errorf("vision output %s length %d != %d", name, len(data), channels*gridH*gridW)
		}
		for _, x := range data {
			if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
				return nil, fmt.Errorf("vision output %s contains non-finite value", name)
			}
		}
		out.premerge[k] = VisionFeatureMap{Channels: channels, Height: gridH, Width: gridW, Data: data}
	}
	return out, nil
}

// runEmbed runs embed_tokens on [1,S] input_ids with nVis image rows. On
// success the returned Value is owned by the caller; the inputs and any
// unwanted outputs are destroyed before returning.
func (e *Engine) runEmbed(ctx context.Context, inputIDs []int64, nVis int, imageFeatures []float32) (*ort.Value, error) {
	if len(inputIDs) == 0 {
		return nil, fmt.Errorf("embed: empty input_ids")
	}
	if nVis < 0 {
		return nil, fmt.Errorf("embed: negative image row count %d", nVis)
	}
	hiddenSize := e.manifest.Raw.VLM.Text.HiddenSize
	if len(imageFeatures) != nVis*hiddenSize {
		return nil, fmt.Errorf("embed: image_features length %d != %d*%d", len(imageFeatures), nVis, hiddenSize)
	}
	ids, err := e.ortEng.NewTensorWithType(
		[]int64{1, int64(len(inputIDs))},
		ort.TensorElementDataTypeInt64,
		inputIDs,
	)
	if err != nil {
		return nil, fmt.Errorf("embed: create input_ids: %w", err)
	}
	defer ids.Destroy()
	img, err := e.newFloatTensor(
		[]int64{int64(nVis), int64(hiddenSize)},
		imageFeatures,
	)
	if err != nil {
		return nil, fmt.Errorf("embed: create image_features: %w", err)
	}
	defer img.Destroy()
	outs, err := e.runSession(ctx, "embed", e.sessions.embedSess, map[string]*ort.Value{
		"input_ids":      ids,
		"image_features": img,
	})
	if err != nil {
		return nil, err
	}
	val, ok := outs["inputs_embeds"]
	if !ok {
		destroyValueMap(outs)
		return nil, fmt.Errorf("embed session missing output \"inputs_embeds\"")
	}
	delete(outs, "inputs_embeds")
	destroyValueMap(outs) // destroy any unexpected extra outputs
	shape, err := val.GetShape()
	if err != nil {
		val.Destroy()
		return nil, fmt.Errorf("embed inputs_embeds shape: %w", err)
	}
	if len(shape) != 3 || shape[0] != 1 || shape[1] != int64(len(inputIDs)) || shape[2] != int64(hiddenSize) {
		val.Destroy()
		return nil, fmt.Errorf("embed inputs_embeds shape %v != [1 %d %d]", shape, len(inputIDs), hiddenSize)
	}
	return val, nil
}

// New loads and validates the manifest, borrows the process-wide ORT engine,
// creates the three strict sessions and loads the tokenizer according to the
// configured execution policy.
func New(cfg Config) (*Engine, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	modelDir, err := cfg.resolveModelDir()
	if err != nil {
		return nil, err
	}
	dirInfo, err := os.Stat(modelDir)
	if err != nil {
		return nil, fmt.Errorf("vlm: model directory %q: %w", modelDir, err)
	}
	if !dirInfo.IsDir() {
		return nil, fmt.Errorf("vlm: model directory %q is not a directory", modelDir)
	}
	manifest, err := loadAndValidateManifest(modelDir, cfg.SkipFileHashVerify, cfg.AllowUnverified, cfg.Variant)
	if err != nil {
		return nil, err
	}
	limits, err := resolveSafetyLimits(cfg, manifest.Raw)
	if err != nil {
		return nil, err
	}
	ortEng, err := borrowSharedORTEngine(cfg)
	if err != nil {
		return nil, err
	}
	e := &Engine{cfg: cfg, manifest: manifest, limits: limits, ortEng: ortEng}
	if err := e.checkManifestRuntimeCompat(); err != nil {
		return nil, err
	}

	policy := cfg.Policy
	if policy == "" {
		policy = ExecutionAuto
	}
	var rs *runtimeSessions
	fallbackReason := ""
	switch policy {
	case ExecutionCPUOnly:
		rs, err = e.setupCPU()
		if err != nil {
			err = fmt.Errorf("vlm: CPU-only session setup: %w", err)
		}
	case ExecutionRequireGPU:
		rs, err = e.setupCUDA()
		if err != nil {
			err = fmt.Errorf("vlm: require_gpu: %w", err)
		}
	case ExecutionAuto:
		rs, err = e.setupCUDA()
		if err != nil {
			fallbackReason = err.Error()
			rs, err = e.setupCPU()
			if err != nil {
				err = fmt.Errorf("vlm: auto policy failed on CUDA (%s) and CPU fallback also failed: %w", fallbackReason, err)
			}
		}
	default:
		err = fmt.Errorf("vlm: unknown execution policy %q", policy)
	}
	if err != nil {
		return nil, err
	}
	tok, err := tokenizer.Load(manifest.TokenizerPath)
	if err != nil {
		_ = rs.close(ortEng)
		return nil, fmt.Errorf("vlm: load tokenizer %q: %w", manifest.TokenizerPath, err)
	}
	e.sessions = rs
	e.tok = tok
	maskDecodeChunkSize := 0
	if rs.maskSess != nil {
		maskDecodeChunkSize = e.maskDecodeChunkSize()
	}
	e.info = ExecutionInfo{
		Policy:               policy,
		Provider:             rs.provider,
		ORTReportedVersion:   ortEng.GetVersion(),
		CUDAInitialized:      rs.cuda,
		StrictEP:             rs.strictEP,
		VisionProvider:       rs.provider,
		EmbedProvider:        map[bool]string{true: "cpu", false: rs.provider}[rs.embedOnCPU],
		DecoderProvider:      rs.provider,
		MaskProvider:         maskProviderForInfo(rs),
		MaskDecodeChunkSize:  maskDecodeChunkSize,
		FallbackReason:       fallbackReason,
		ModelArtifactID:      manifest.ArtifactID,
		GraphContractVersion: strconv.Itoa(manifest.Raw.VLM.GraphContractVersion),
		Variant:              manifest.Variant,
		ActivationDType:      manifest.ActivationDType,
	}
	return e, nil
}

func maskProviderForInfo(rs *runtimeSessions) string {
	if rs == nil || rs.maskSess == nil {
		return ""
	}
	if rs.maskOnGPU {
		return MaskDecodeProviderCUDA
	}
	return MaskDecodeProviderCPU
}

// ExecutionInfo returns the immutable backend description of this engine.
// Use MaskCUDAcertified for the mutable first-decode CUDA mask certification
// state; ExecutionInfo.MaskCertified is intentionally not part of this
// immutable snapshot.
func (e *Engine) ExecutionInfo() ExecutionInfo {
	if e == nil {
		return ExecutionInfo{}
	}
	return e.info
}

// MaskCUDAcertified reports whether the explicit CUDA mask decoder opt-in
// completed its fail-closed first-decode EP-assignment and profiling
// certification. It is always false for the default CPU mask session and
// remains false for a CUDA opt-in until a DecodeMasks call certifies.
func (e *Engine) MaskCUDAcertified() bool {
	if e == nil || e.sessions == nil {
		return false
	}
	return e.sessions.maskCertifiedFlag.Load()
}

// Destroy waits for any in-flight Generate and releases sessions. It is
// idempotent and safe on a nil receiver; ExecutionInfo remains readable.
func (e *Engine) Destroy() error {
	if e == nil {
		return nil
	}
	e.opMu.Lock()
	defer e.opMu.Unlock()
	if e.destroyed {
		return nil
	}
	e.destroyed = true
	if e.sessions == nil {
		return nil
	}
	err := e.sessions.close(e.ortEng)
	e.sessions = nil
	return err
}

// ModelInfo exposes the validated manifest metadata for model wrappers.
func (e *Engine) ModelInfo() ModelInfo {
	if e == nil || e.manifest == nil || e.manifest.Raw == nil {
		return ModelInfo{}
	}
	m := e.manifest
	raw := m.Raw
	return ModelInfo{
		ModelDir:                     m.ModelDir,
		ModelFamily:                  raw.VLM.ModelFamily,
		ModelRevision:                raw.VLM.ModelRevision,
		ArtifactID:                   m.ArtifactID,
		Variant:                      m.Variant,
		ActivationDType:              m.ActivationDType,
		GraphContractVersion:         raw.VLM.GraphContractVersion,
		MaxTextLen:                   raw.Params.MaxTextLen,
		MaxNewTokens:                 raw.Params.MaxNewTokens,
		MinPixels:                    raw.Params.MinPixels,
		MaxPixels:                    raw.Params.MaxPixels,
		HiddenSize:                   raw.VLM.Text.HiddenSize,
		NumLayers:                    raw.VLM.Text.NumLayers,
		NumAttentionHeads:            raw.VLM.Text.NumAttentionHeads,
		NumKeyValueHeads:             raw.VLM.Text.NumKeyValueHeads,
		HeadDim:                      raw.VLM.Text.HeadDim,
		VocabSize:                    raw.VLM.Text.VocabSize,
		PadTokenID:                   raw.VLM.Text.PadTokenID,
		ImageTokenID:                 raw.VLM.Text.ImageTokenID,
		ObjTokenID:                   raw.VLM.Text.ObjTokenID,
		VisionStartTokenID:           raw.VLM.Text.VisionStartTokenID,
		VisionEndTokenID:             raw.VLM.Text.VisionEndTokenID,
		MRopeSection:                 append([]int(nil), raw.VLM.Text.MRopeSection...),
		MRopeInterleaved:             raw.VLM.Text.MRopeInterleaved,
		VisionOutHiddenSize:          raw.VLM.Vision.OutHiddenSize,
		DeepstackVisualIndexes:       append([]int(nil), raw.VLM.Vision.DeepstackVisualIndexes...),
		DeepstackInjectDecoderLayers: append([]int(nil), raw.VLM.Vision.DeepstackInjectDecLayers...),
		VerifiedTasks:                append([]string(nil), raw.VLM.Capabilities.Tasks...),
		MaskDecoder:                  m.HasMaskDecoder,
		MaskCNNImageSize:             raw.VLM.MaskDecoder.CNNImageSize,
		MaskVisionFeatureLayers:      append([]int(nil), raw.VLM.MaskDecoder.VisionFeatureLayers...),
	}
}

// MaskDecoderAvailable reports whether the loaded manifest declares a verified
// mask decoder (capabilities.mask_decoder=true).
func (e *Engine) MaskDecoderAvailable() bool {
	return e != nil && e.manifest != nil && e.manifest.HasMaskDecoder
}

// SafetyLimits returns the resolved runtime safety envelope enforced before
// inference. The value is immutable after New.
func (e *Engine) SafetyLimits() SafetyLimits {
	if e == nil {
		return SafetyLimits{}
	}
	return e.limits
}

// SupportsTask reports whether task is listed in manifest capabilities.tasks.
func (e *Engine) SupportsTask(task string) bool {
	if e == nil || e.manifest == nil || e.manifest.Raw == nil {
		return false
	}
	return containsString(e.manifest.Raw.VLM.Capabilities.Tasks, task)
}

// VerifiedTasks returns a copy of manifest capabilities.tasks.
func (e *Engine) VerifiedTasks() []string {
	if e == nil || e.manifest == nil || e.manifest.Raw == nil {
		return nil
	}
	return append([]string(nil), e.manifest.Raw.VLM.Capabilities.Tasks...)
}

// Generate runs one single-image or text-only request. Calls are serialized
// because ORT sessions and KV buffers are not safe for concurrent use.
func (e *Engine) Generate(ctx context.Context, img image.Image, req Request) (*GenerationResult, error) {
	if e == nil {
		return nil, fmt.Errorf("vlm: engine is not initialized")
	}
	e.opMu.Lock()
	defer e.opMu.Unlock()
	if e.destroyed {
		return nil, ErrEngineDestroyed
	}
	if e.sessions == nil || e.manifest == nil || e.manifest.Raw == nil || e.ortEng == nil || e.tok == nil {
		return nil, fmt.Errorf("vlm: engine is not initialized")
	}
	if ctx == nil {
		return nil, fmt.Errorf("vlm: nil context")
	}
	if err := validateRequestCapabilities(e.manifest, req); err != nil {
		return nil, err
	}
	if req.CollectMaskFeatures && img == nil {
		return nil, fmt.Errorf("vlm: Request.CollectMaskFeatures requires an image")
	}
	collectObjectHidden := req.CollectObjectHidden || req.CollectMaskFeatures

	smp, err := newSampler(req, &e.manifest.Raw.VLM.Generation)
	if err != nil {
		return nil, err
	}
	prepStart := time.Now()
	m := e.manifest
	raw := m.Raw
	hiddenSize := raw.VLM.Text.HiddenSize

	var processed *imageproc.Processed
	visualTokens := 0
	if img != nil {
		bounds := img.Bounds()
		srcW, srcH := bounds.Dx(), bounds.Dy()
		resizedH, resizedW, err := imageproc.SmartResize(srcH, srcW, m.ImageConfig)
		if err != nil {
			return nil, fmt.Errorf("vlm: preprocess image: %w", err)
		}
		if err := checkImageEnvelope(srcW, srcH, resizedW, resizedH, m.ImageConfig, e.limits); err != nil {
			var pixelErr *ImagePixelLimitError
			var tokenErr *VisualTokenLimitError
			if errors.As(err, &pixelErr) || errors.As(err, &tokenErr) {
				return nil, err
			}
			return nil, fmt.Errorf("vlm: preprocess image: %w", err)
		}
		processed, err = imageproc.Process(img, m.ImageConfig)
		if err != nil {
			return nil, fmt.Errorf("vlm: preprocess image: %w", err)
		}
		if processed.ResizedWidth != resizedW || processed.ResizedHeight != resizedH {
			return nil, fmt.Errorf("vlm: preprocess image: smart_resize mismatch %dx%d != %dx%d",
				processed.ResizedWidth, processed.ResizedHeight, resizedW, resizedH)
		}
		visualTokens, err = processed.ImageGrid.VisualTokens(raw.VLM.Vision.MergeSize)
		if err != nil {
			return nil, fmt.Errorf("vlm: count visual tokens: %w", err)
		}
		if visualTokens > e.limits.MaxVisualTokens {
			return nil, &VisualTokenLimitError{
				SourceWidth: srcW, SourceHeight: srcH,
				ResizedWidth: resizedW, ResizedHeight: resizedH,
				VisualTokens: visualTokens, MaxVisualTokens: e.limits.MaxVisualTokens,
			}
		}
	}
	rawIDs, err := e.tok.Encode(req.Prompt)
	if err != nil {
		return nil, fmt.Errorf("vlm: tokenize prompt: %w", err)
	}
	if err := validatePromptModalities(e.manifest, rawIDs); err != nil {
		return nil, err
	}
	var counts []int
	if img != nil {
		counts = []int{visualTokens}
	}
	expanded, err := tokenizer.ExpandImageTokens(rawIDs, raw.VLM.Text.ImageTokenID, counts)
	if err != nil {
		return nil, fmt.Errorf("vlm: expand image tokens: %w", err)
	}
	if expanded.PromptTokens == 0 {
		return nil, fmt.Errorf("vlm: prompt produced no tokens")
	}
	if err := CheckContextLimit(expanded.TextPromptTokens, expanded.ImageTokens, smp.maxNewTokens, e.limits.MaxTextLen); err != nil {
		return nil, err
	}
	if smp.maxNewTokens > e.limits.MaxNewTokens {
		return nil, &MaxNewTokensLimitError{Requested: smp.maxNewTokens, Limit: e.limits.MaxNewTokens}
	}

	if ctx.Err() != nil {
		return &GenerationResult{
			FinishReason: FinishCancelled,
			Usage: Usage{
				PromptTokens: expanded.PromptTokens,
				ImageTokens:  expanded.ImageTokens,
			},
		}, nil
	}

	var imageFeatures []float32
	var visionDS [3][]float32
	var premerge []VisionFeatureMap
	if img != nil {
		vr, verr := e.runVision(ctx, processed, req.CollectMaskFeatures)
		if verr != nil {
			if ctx.Err() != nil {
				return &GenerationResult{
					FinishReason: FinishCancelled,
					Usage: Usage{
						PromptTokens: expanded.PromptTokens,
						ImageTokens:  expanded.ImageTokens,
					},
				}, nil
			}
			return nil, fmt.Errorf("vlm: vision: %w", verr)
		}
		imageFeatures = vr.features
		visionDS = vr.deepstack
		premerge = vr.premerge
	}

	seq := expanded.PromptTokens
	if seq <= 0 {
		return nil, fmt.Errorf("vlm: prompt produced no tokens")
	}
	hasImage := img != nil
	var imageSpan tokenizer.ImageSpan
	if hasImage {
		if len(expanded.ImageSpans) != 1 {
			return nil, fmt.Errorf("vlm: expected one image span, got %d", len(expanded.ImageSpans))
		}
		imageSpan = expanded.ImageSpans[0]
		if imageSpan.End-imageSpan.Start != visualTokens {
			return nil, fmt.Errorf("vlm: image span length %d != visual tokens %d", imageSpan.End-imageSpan.Start, visualTokens)
		}
		for k := 0; k < 3; k++ {
			if len(visionDS[k]) != visualTokens*hiddenSize {
				return nil, fmt.Errorf("vlm: deepstack_%d length %d != %d", k, len(visionDS[k]), visualTokens*hiddenSize)
			}
		}
	}

	grids := []mrope.Grid{}
	if hasImage {
		thw := processed.ImageGrid.THW()
		grids = append(grids, mrope.Grid{thw[0], thw[1], thw[2]})
	}
	ropeOut, err := mrope.Compute(mrope.Input{
		TokenTypeIDs:     [][]int{expanded.MMTokenTypeIDs},
		ImageGrids:       grids,
		SpatialMergeSize: raw.VLM.Vision.MergeSize,
	})
	if err != nil {
		return nil, fmt.Errorf("vlm: compute mrope positions: %w", err)
	}
	posFlat := make([]int64, 0, 3*seq)
	for c := 0; c < 3; c++ {
		if len(ropeOut.PositionIDs[c]) != 1 || len(ropeOut.PositionIDs[c][0]) != seq {
			return nil, fmt.Errorf("vlm: mrope channel %d shape mismatch", c)
		}
		posFlat = append(posFlat, ropeOut.PositionIDs[c][0]...)
	}
	ids64 := make([]int64, seq)
	for i, id := range expanded.InputIDs {
		ids64[i] = int64(id)
	}
	chunks := prefillChunkRanges(seq, e.prefillChunkSize())

	prefillStart := time.Now()
	prepDuration := prefillStart.Sub(prepStart)
	kvCache, err := e.newDecoderKVCache(decoderInitialCapacity(seq, smp.maxNewTokens))
	if err != nil {
		return nil, fmt.Errorf("vlm: decoder prefill: %w", err)
	}
	defer kvCache.destroy()
	var logits, hidden []float32
	executedChunks := 0
	for _, ch := range chunks {
		if ctx.Err() != nil {
			break
		}
		chunkLen := ch.end - ch.start
		chunkIDs := ids64[ch.start:ch.end]
		nVis, chunkFeat, cErr := chunkImageFeatures(
			chunkIDs, raw.VLM.Text.ImageTokenID, hasImage, imageSpan, visualTokens,
			imageFeatures, hiddenSize, ch.start, ch.end,
		)
		if cErr != nil {
			return nil, fmt.Errorf("vlm: decoder prefill: %w", cErr)
		}
		chunkPos, cErr := sliceMRopeForChunk(posFlat, seq, ch.start, ch.end)
		if cErr != nil {
			return nil, fmt.Errorf("vlm: decoder prefill: %w", cErr)
		}
		chunkDS, cErr := chunkDeepstack(visionDS, hasImage, imageSpan, visualTokens, hiddenSize, ch.start, ch.end)
		if cErr != nil {
			return nil, fmt.Errorf("vlm: decoder prefill: %w", cErr)
		}
		embeds, eErr := e.runEmbed(ctx, chunkIDs, nVis, chunkFeat)
		if eErr != nil {
			if ctx.Err() != nil {
				break
			}
			return nil, fmt.Errorf("vlm: embed prefill chunk %d/%d: %w", executedChunks+1, len(chunks), eErr)
		}
		if e.prefillChunkRunObserver != nil {
			e.prefillChunkRunObserver(ch.start, ch.end)
		}
		var chunkDecoderStart time.Time
		if e.prefillChunkDoneObserver != nil {
			chunkDecoderStart = time.Now()
		}
		chunkLogits, chunkHidden, dErr := e.runDecoderStep(ctx, embeds, chunkLen, ch.start, chunkPos, chunkDS, kvCache)
		if dErr != nil {
			if ctx.Err() != nil {
				break
			}
			return nil, fmt.Errorf("vlm: decoder prefill chunk %d/%d: %w", executedChunks+1, len(chunks), dErr)
		}
		if e.prefillChunkDoneObserver != nil {
			e.prefillChunkDoneObserver(ch.start, ch.end, time.Since(chunkDecoderStart))
		}
		logits, hidden = chunkLogits, chunkHidden
		executedChunks++
	}
	prefillDuration := time.Since(prefillStart)

	result := &GenerationResult{
		Usage: Usage{
			PromptTokens:  expanded.PromptTokens,
			ImageTokens:   expanded.ImageTokens,
			PrefillChunks: executedChunks,
		},
		PremergeFeatures: premerge,
	}
	if ctx.Err() != nil {
		result.FinishReason = FinishCancelled
		result.Usage.PrefillDuration = prefillDuration
		return result, nil
	}
	if collectObjectHidden && expanded.InputIDs[seq-1] == raw.VLM.Text.ObjTokenID {
		result.ObjectHiddens = append(result.ObjectHiddens, ObjectHidden{
			TokenIndex: seq - 1,
			Hidden:     append([]float32(nil), hidden...),
		})
	}

	seen := make([]int, 0, len(expanded.InputIDs)+smp.maxNewTokens)
	seen = append(seen, expanded.InputIDs...)
	firstSampleStart := time.Now()
	firstToken, err := smp.choose(logits, seen)
	if err != nil {
		return nil, fmt.Errorf("vlm: sample: %w", err)
	}
	firstSampleDuration := time.Since(firstSampleStart)
	if e.firstTokenObserver != nil {
		e.firstTokenObserver(prepDuration, prefillDuration, firstSampleDuration)
	}
	result.TokenIDs = append(result.TokenIDs, firstToken)
	seen = append(seen, firstToken)
	finish := func() {
		if _, isStop := smp.stop[firstToken]; isStop {
			result.FinishReason = FinishStop
		} else if len(result.TokenIDs) >= smp.maxNewTokens {
			result.FinishReason = FinishMaxTokens
		}
	}
	finish()
	if result.FinishReason == "" && ctx.Err() != nil {
		result.FinishReason = FinishCancelled
	}

	var decodeDuration time.Duration
	zeros := make([]float32, hiddenSize)
	decodePast := seq
	var lastToken int
	if len(result.TokenIDs) > 0 {
		lastToken = result.TokenIDs[len(result.TokenIDs)-1]
	}
	for result.FinishReason == "" {
		if ctx.Err() != nil {
			result.FinishReason = FinishCancelled
			break
		}
		stepStart := time.Now()
		emb, err := e.runEmbed(ctx, []int64{int64(lastToken)}, 0, nil)
		if err != nil {
			if ctx.Err() != nil {
				result.FinishReason = FinishCancelled
				break
			}
			return nil, fmt.Errorf("vlm: decoder decode step: %w", err)
		}
		// Decode positions advance with the logical prefix length: the n-th
		// generated token must be fed at prefill_len + n + rope_delta.
		decodedPos, err := mrope.DecodePositions(decodePast, ropeOut.PositionDeltas)
		if err != nil {
			emb.Destroy()
			return nil, fmt.Errorf("vlm: compute decode positions: %w", err)
		}
		posStep := []int64{decodedPos[0][0], decodedPos[1][0], decodedPos[2][0]}
		stepLogits, stepHidden, err := e.runDecoderStep(ctx, emb, 1, decodePast, posStep, [3][]float32{zeros, zeros, zeros}, kvCache)
		if err != nil {
			if ctx.Err() != nil {
				result.FinishReason = FinishCancelled
				break
			}
			return nil, fmt.Errorf("vlm: decoder decode step: %w", err)
		}
		if collectObjectHidden && lastToken == raw.VLM.Text.ObjTokenID {
			result.ObjectHiddens = append(result.ObjectHiddens, ObjectHidden{
				TokenIndex: decodePast,
				Hidden:     append([]float32(nil), stepHidden...),
			})
		}
		nextToken, err := smp.choose(stepLogits, seen)
		if err != nil {
			return nil, fmt.Errorf("vlm: sample: %w", err)
		}
		stepDuration := time.Since(stepStart)
		decodeDuration += stepDuration
		if e.decodeStepObserver != nil {
			e.decodeStepObserver(len(result.TokenIDs)-1, decodePast, stepDuration)
		}
		decodePast++
		result.TokenIDs = append(result.TokenIDs, nextToken)
		seen = append(seen, nextToken)
		lastToken = nextToken
		if _, isStop := smp.stop[nextToken]; isStop {
			result.FinishReason = FinishStop
		} else if len(result.TokenIDs) >= smp.maxNewTokens {
			result.FinishReason = FinishMaxTokens
		}
	}
	text, err := e.tok.Decode(result.TokenIDs, false)
	if err != nil {
		return nil, fmt.Errorf("vlm: decode output tokens: %w", err)
	}
	result.Text = text
	result.Usage.GeneratedTokens = len(result.TokenIDs)
	result.Usage.PrefillDuration = prefillDuration
	result.Usage.DecodeDuration = decodeDuration
	return result, nil
}

// runDecoderStep owns and destroys embeds on every path. The caller owns cache.
// On success it returns logits and pre-norm hidden for the last token and
// updates cache.logicalLen; present KV is written into the cache (swapped
// active/output buffer for binding runs) and is not returned as owned Values.
// Shapes and finite checks are performed for contract enforcement.
func (e *Engine) runDecoderStep(
	ctx context.Context,
	embeds *ort.Value,
	seqLen int,
	pastLen int,
	posIDs []int64,
	deepstack [3][]float32,
	cache *decoderKVCache,
) (logits []float32, hidden []float32, err error) {
	if embeds == nil {
		return nil, nil, fmt.Errorf("decoder: nil inputs_embeds")
	}
	defer embeds.Destroy()
	if err := ctx.Err(); err != nil {
		return nil, nil, err
	}
	if cache == nil || cache.e != e {
		return nil, nil, fmt.Errorf("decoder: nil or foreign KV cache")
	}

	m := e.manifest.Raw
	textCfg := m.VLM.Text
	hiddenSize := textCfg.HiddenSize
	headDim := textCfg.HeadDim
	numKV := textCfg.NumKeyValueHeads
	layers := textCfg.NumLayers
	vocab := textCfg.VocabSize

	if seqLen <= 0 || pastLen < 0 {
		return nil, nil, fmt.Errorf("decoder: invalid seqLen=%d pastLen=%d", seqLen, pastLen)
	}
	if pastLen != cache.logicalLen {
		return nil, nil, fmt.Errorf("decoder: pastLen %d != KV cache logical_len %d", pastLen, cache.logicalLen)
	}
	totalLen := pastLen + seqLen
	if cache.dynamic {
		if cache.pastKV != nil && pastLen == 0 {
			return nil, nil, fmt.Errorf("decoder: dynamic KV cache has past state at pastLen=0")
		}
		if cache.pastKV == nil && pastLen > 0 {
			return nil, nil, fmt.Errorf("decoder: dynamic KV cache has no past state at pastLen=%d", pastLen)
		}
	} else if err := cache.ensureCapacity(totalLen); err != nil {
		return nil, nil, fmt.Errorf("decoder: grow KV cache: %w", err)
	}
	eshape, err := embeds.GetShape()
	if err != nil {
		return nil, nil, fmt.Errorf("decoder: inputs_embeds shape: %w", err)
	}
	if len(eshape) != 3 || eshape[0] != 1 || eshape[1] != int64(seqLen) || eshape[2] != int64(hiddenSize) {
		return nil, nil, fmt.Errorf("decoder: inputs_embeds shape %v != [1 %d %d]", eshape, seqLen, hiddenSize)
	}
	if len(posIDs) != 3*seqLen {
		return nil, nil, fmt.Errorf("decoder: position_ids length %d != 3*seqLen=%d", len(posIDs), 3*seqLen)
	}

	var ephemeral []*ort.Value
	defer func() {
		for _, v := range ephemeral {
			if v != nil {
				v.Destroy()
			}
		}
	}()
	mk := func(shape []int64, dtype ort.TensorElementDataType, data any) (*ort.Value, error) {
		v, err := e.ortEng.NewTensorWithType(shape, dtype, data)
		if err == nil {
			ephemeral = append(ephemeral, v)
		}
		return v, err
	}

	inputs := make(map[string]*ort.Value, 7+2*layers)
	inputs["inputs_embeds"] = embeds

	maskLen := cache.capacity
	if cache.dynamic {
		maskLen = totalLen
	}
	attn := make([]int64, maskLen)
	for i := 0; i < totalLen; i++ {
		attn[i] = 1
	}
	attnVal, err := mk([]int64{1, int64(maskLen)}, ort.TensorElementDataTypeInt64, attn)
	if err != nil {
		return nil, nil, fmt.Errorf("decoder: create attention_mask: %w", err)
	}
	inputs["attention_mask"] = attnVal
	posVal, err := mk([]int64{3, 1, int64(seqLen)}, ort.TensorElementDataTypeInt64, posIDs)
	if err != nil {
		return nil, nil, fmt.Errorf("decoder: create position_ids: %w", err)
	}
	inputs["position_ids"] = posVal
	pastSeqVal, err := mk([]int64{1}, ort.TensorElementDataTypeInt64, []int64{int64(pastLen)})
	if err != nil {
		return nil, nil, fmt.Errorf("decoder: create past_seq_len: %w", err)
	}
	inputs["past_seq_len"] = pastSeqVal
	for k := 0; k < 3; k++ {
		if len(deepstack[k]) != seqLen*hiddenSize {
			return nil, nil, fmt.Errorf("decoder: deepstack_%d length %d != seqLen*hidden=%d", k, len(deepstack[k]), seqLen*hiddenSize)
		}
		dsVal, err := e.newFloatTensor([]int64{1, int64(seqLen), int64(hiddenSize)}, deepstack[k])
		if err != nil {
			return nil, nil, fmt.Errorf("decoder: create deepstack_%d: %w", k, err)
		}
		ephemeral = append(ephemeral, dsVal)
		inputs["deepstack_"+strconv.Itoa(k)] = dsVal
	}
	kvLen := cache.capacity
	if cache.dynamic {
		kvLen = totalLen
	}
	wantKVShape := []int64{1, int64(numKV), int64(kvLen), int64(headDim)}
	if cache.dynamic {
		for i := 0; i < layers; i++ {
			for _, kind := range []string{"key", "value"} {
				pastName := fmt.Sprintf("past_key_values.%d.%s", i, kind)
				presentName := fmt.Sprintf("present_key_values.%d.%s", i, kind)
				if pastLen == 0 {
					empty, eErr := e.ortEng.NewEmptyTensor([]int64{1, int64(numKV), 0, int64(headDim)}, cache.dtype)
					if eErr != nil {
						return nil, nil, fmt.Errorf("decoder: create empty %s: %w", pastName, eErr)
					}
					ephemeral = append(ephemeral, empty)
					inputs[pastName] = empty
					continue
				}
				pv, ok := cache.pastKV[presentName]
				if !ok || pv == nil {
					return nil, nil, fmt.Errorf("decoder: missing %s in KV cache", presentName)
				}
				shape, sErr := pv.GetShape()
				if sErr != nil {
					return nil, nil, fmt.Errorf("decoder: shape %s: %w", presentName, sErr)
				}
				wantPast := []int64{1, int64(numKV), int64(pastLen), int64(headDim)}
				if !shapeEqual(shape, wantPast) {
					return nil, nil, fmt.Errorf("decoder: %s shape %v != %v", presentName, shape, wantPast)
				}
				inputs[pastName] = pv
			}
		}
	} else {
		activeKV := cache.activeKV()
		for i := 0; i < layers; i++ {
			for _, kind := range []string{"key", "value"} {
				pastName := fmt.Sprintf("past_key_values.%d.%s", i, kind)
				presentName := fmt.Sprintf("present_key_values.%d.%s", i, kind)
				pv, ok := activeKV[presentName]
				if !ok || pv == nil {
					return nil, nil, fmt.Errorf("decoder: missing %s in KV cache", presentName)
				}
				shape, err := pv.GetShape()
				if err != nil {
					return nil, nil, fmt.Errorf("decoder: shape %s: %w", presentName, err)
				}
				if !shapeEqual(shape, wantKVShape) {
					return nil, nil, fmt.Errorf("decoder: %s shape %v != %v", presentName, shape, wantKVShape)
				}
				inputs[pastName] = pv
			}
		}
	}

	if e.sessions.decoderBinding != nil {
		if cache.dynamic {
			nextKV, bErr := e.runDecoderDynamicBinding(ctx, e.sessions.decoderBinding, cache, inputs, totalLen, layers, numKV, headDim)
			if bErr != nil {
				return nil, nil, bErr
			}
			logits, hidden, err = readDecoderLogitsHidden(cache.logitsOut, cache.hiddenOut, vocab, hiddenSize)
			if err != nil {
				destroyValueMap(nextKV)
				return nil, nil, err
			}
			oldKV := cache.pastKV
			cache.pastKV = nextKV
			cache.logicalLen = totalLen
			destroyValueMap(oldKV)
			return logits, hidden, nil
		}
		if err := e.runDecoderBinding(ctx, e.sessions.decoderBinding, cache, inputs); err != nil {
			return nil, nil, err
		}
		logits, hidden, err = readDecoderLogitsHidden(cache.logitsOut, cache.hiddenOut, vocab, hiddenSize)
		if err != nil {
			return nil, nil, err
		}
		cache.active = 1 - cache.active
		cache.logicalLen = totalLen
		return logits, hidden, nil
	}

	outs, err := e.runSession(ctx, "decoder", e.sessions.decoderSess, inputs)
	if err != nil {
		return nil, nil, err
	}
	defer destroyValueMap(outs)
	nextKV := make(map[string]*ort.Value, 2*layers)
	success := false
	defer func() {
		if !success {
			destroyValueMap(nextKV)
		}
	}()
	for i := 0; i < layers; i++ {
		for _, kind := range []string{"key", "value"} {
			name := fmt.Sprintf("present_key_values.%d.%s", i, kind)
			v, ok := outs[name]
			if !ok {
				return nil, nil, fmt.Errorf("decoder: missing output %s", name)
			}
			shape, sErr := v.GetShape()
			if sErr != nil {
				return nil, nil, fmt.Errorf("decoder: shape %s: %w", name, sErr)
			}
			if !shapeEqual(shape, wantKVShape) {
				return nil, nil, fmt.Errorf("decoder: %s shape %v != %v", name, shape, wantKVShape)
			}
			nextKV[name] = v
			delete(outs, name)
		}
	}
	lv, ok := outs["logits"]
	if !ok {
		return nil, nil, fmt.Errorf("decoder: missing output logits")
	}
	hv, ok := outs["hidden_last_pre_norm"]
	if !ok {
		return nil, nil, fmt.Errorf("decoder: missing output hidden_last_pre_norm")
	}
	logits, hidden, err = readDecoderLogitsHidden(lv, hv, vocab, hiddenSize)
	if err != nil {
		return nil, nil, err
	}
	// Adopt the session-returned present KV outputs as the new active set and
	// release the previous active buffers only after a successful step.
	if cache.dynamic {
		oldKV := cache.pastKV
		cache.pastKV = nextKV
		cache.logicalLen = totalLen
		destroyValueMap(oldKV)
		success = true
		return logits, hidden, nil
	}
	oldActive := cache.activeKV()
	oldInactive := cache.buffers[1-cache.active]
	destroyValueMap(oldActive)
	destroyValueMap(oldInactive)
	cache.buffers[0] = nextKV
	cache.buffers[1] = nil
	cache.active = 0
	cache.logicalLen = totalLen
	success = true
	return logits, hidden, nil
}

func readDecoderLogitsHidden(lv, hv *ort.Value, vocab, hiddenSize int) ([]float32, []float32, error) {
	if lv == nil {
		return nil, nil, fmt.Errorf("decoder: nil logits output")
	}
	lshape, err := lv.GetShape()
	if err != nil {
		return nil, nil, fmt.Errorf("decoder: logits shape: %w", err)
	}
	if !shapeEqual(lshape, []int64{1, int64(vocab)}) {
		return nil, nil, fmt.Errorf("decoder: logits shape %v != [1 %d]", lshape, vocab)
	}
	logits, err := ort.GetTensorDataFloat32(lv)
	if err != nil {
		return nil, nil, fmt.Errorf("decoder: read logits: %w", err)
	}
	if len(logits) != vocab {
		return nil, nil, fmt.Errorf("decoder: logits length %d != vocab %d", len(logits), vocab)
	}
	if hv == nil {
		return nil, nil, fmt.Errorf("decoder: nil hidden_last_pre_norm output")
	}
	hshape, err := hv.GetShape()
	if err != nil {
		return nil, nil, fmt.Errorf("decoder: hidden_last_pre_norm shape: %w", err)
	}
	if !shapeEqual(hshape, []int64{1, 1, int64(hiddenSize)}) {
		return nil, nil, fmt.Errorf("decoder: hidden_last_pre_norm shape %v != [1 1 %d]", hshape, hiddenSize)
	}
	hidden, err := ort.GetTensorDataFloat32(hv)
	if err != nil {
		return nil, nil, fmt.Errorf("decoder: read hidden_last_pre_norm: %w", err)
	}
	if len(hidden) != hiddenSize {
		return nil, nil, fmt.Errorf("decoder: hidden_last_pre_norm length %d != %d", len(hidden), hiddenSize)
	}
	for _, x := range hidden {
		if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
			return nil, nil, fmt.Errorf("decoder: hidden_last_pre_norm contains non-finite value")
		}
	}
	return logits, hidden, nil
}

func shapeEqual(a, b []int64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func destroyValueMap(m map[string]*ort.Value) {
	for k, v := range m {
		if v != nil {
			v.Destroy()
		}
		delete(m, k)
	}
}

// checkVariantExecutionProvider enforces the selected variant's optional
// verified_execution_providers allow-list against the provider that actually
// created the runtime sessions. Fail-closed unless AllowUnverified is set.
func checkVariantExecutionProvider(m *validatedManifest, provider string, allowUnverified bool) error {
	if m == nil || len(m.VerifiedEPs) == 0 || containsString(m.VerifiedEPs, provider) || allowUnverified {
		return nil
	}
	return fmt.Errorf("vlm: variant %q is not verified on execution provider %q (verified providers: %v; set AllowUnverified to override)", m.Variant, provider, m.VerifiedEPs)
}
