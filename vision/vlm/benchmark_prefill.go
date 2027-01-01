package vlm

import (
	"context"
	"fmt"
	"image"
	"math"
	"time"

	"github.com/DavidSche/raven-onnxruntime/ort"
	"github.com/DavidSche/raven-onnxruntime/vision/vlm/imageproc"
	"github.com/DavidSche/raven-onnxruntime/vision/vlm/mrope"
	"github.com/DavidSche/raven-onnxruntime/vision/vlm/tokenizer"
)

// PrefillKVObservation is one logically sliced present KV tensor.
type PrefillKVObservation struct {
	Name   string
	Layer  int
	Kind   string
	Shape  [3]int // [num_kv_heads, logical_len, head_dim]
	Values []float32
}

// PrefillDiagnostics captures the prefill-stage tensors of one single-image or
// text-only request without decoding. It is a benchmark/diagnostic helper used
// to compare CPU vs CUDA execution and graph contracts (v3 fixed-capacity KV
// vs v4 exact-length KV). Production inference continues to use Generate.
type PrefillDiagnostics struct {
	PromptTokens  int
	ImageTokens   int
	PrefillChunks int
	PrefillMS     float64

	VisionFeatures  []float32
	VisionDeepstack [3][]float32
	VisionInjected  bool

	// KVStorageLen is the physical KV capacity of contract v3 (including the
	// decode reserve) or the exact prompt length of contract v4 at the end of
	// prefill. AttentionMaskLengths records the attention_mask length fed to
	// each decoder prefill chunk (v3 repeats the capacity; v4 grows per chunk).
	KVStorageLen         int
	AttentionMaskLengths []int

	Logits []float32
	Hidden []float32

	KV []PrefillKVObservation
}

// PrefillVisionOverride injects precomputed vision tower outputs so callers
// can isolate decoder/embed execution differences from vision-tower
// differences between execution providers.
type PrefillVisionOverride struct {
	ImageFeatures []float32
	Deepstack     [3][]float32
}

// BenchmarkPrefillDiagnostics runs only the preprocessing + vision + embed +
// decoder prefill path of Generate and returns the last prefill logits,
// pre-norm hidden, vision features/deepstack and selected present KV layers.
// Request.MaxNewTokens still controls v3 initial KV capacity exactly as in
// Generate, so callers can isolate the effect of capacity-shaped attention
// masks by comparing MaxNewTokens=1 with MaxNewTokens>1. It must not be called
// concurrently with Generate or another engine operation.
func (e *Engine) BenchmarkPrefillDiagnostics(ctx context.Context, img image.Image, req Request, kvLayers []int, vision *PrefillVisionOverride) (*PrefillDiagnostics, error) {
	if e == nil {
		return nil, fmt.Errorf("vlm: engine is not initialized")
	}
	e.opMu.Lock()
	defer e.opMu.Unlock()
	if e.destroyed {
		return nil, ErrEngineDestroyed
	}
	if ctx == nil {
		return nil, fmt.Errorf("vlm: nil context")
	}
	if e.sessions == nil || e.manifest == nil || e.manifest.Raw == nil || e.ortEng == nil || e.tok == nil {
		return nil, fmt.Errorf("vlm: engine is not initialized")
	}
	if err := validateRequestCapabilities(e.manifest, req); err != nil {
		return nil, err
	}
	smp, err := newSampler(req, &e.manifest.Raw.VLM.Generation)
	if err != nil {
		return nil, err
	}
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
		return &PrefillDiagnostics{PromptTokens: expanded.PromptTokens, ImageTokens: expanded.ImageTokens}, nil
	}

	var imageFeatures []float32
	var visionDS [3][]float32
	visionInjected := false
	if img != nil {
		if vision != nil {
			want := visualTokens * hiddenSize
			if len(vision.ImageFeatures) != want {
				return nil, fmt.Errorf("vlm: injected vision features length %d != %d", len(vision.ImageFeatures), want)
			}
			for k := 0; k < 3; k++ {
				if len(vision.Deepstack[k]) != want {
					return nil, fmt.Errorf("vlm: injected deepstack_%d length %d != %d", k, len(vision.Deepstack[k]), want)
				}
			}
			imageFeatures = append([]float32(nil), vision.ImageFeatures...)
			for k := 0; k < 3; k++ {
				visionDS[k] = append([]float32(nil), vision.Deepstack[k]...)
			}
			for _, vals := range append([][]float32{imageFeatures}, visionDS[:]...) {
				for _, v := range vals {
					if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
						return nil, fmt.Errorf("vlm: injected vision outputs contain non-finite value")
					}
				}
			}
			visionInjected = true
		} else {
			vr, verr := e.runVision(ctx, processed, false)
			if verr != nil {
				return nil, fmt.Errorf("vlm: vision: %w", verr)
			}
			imageFeatures = append([]float32(nil), vr.features...)
			for k := 0; k < 3; k++ {
				visionDS[k] = append([]float32(nil), vr.deepstack[k]...)
			}
		}
	} else if vision != nil {
		return nil, fmt.Errorf("vlm: vision override requires an image")
	}

	seq := expanded.PromptTokens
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
	kvCache, err := e.newDecoderKVCache(decoderInitialCapacity(seq, smp.maxNewTokens))
	if err != nil {
		return nil, fmt.Errorf("vlm: decoder prefill: %w", err)
	}
	defer kvCache.destroy()
	var logits, hidden []float32
	executedChunks := 0
	maskLengths := make([]int, 0, len(chunks))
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
			return nil, fmt.Errorf("vlm: embed prefill chunk %d/%d: %w", executedChunks+1, len(chunks), eErr)
		}
		chunkLogits, chunkHidden, dErr := e.runDecoderStep(ctx, embeds, chunkLen, ch.start, chunkPos, chunkDS, kvCache)
		if dErr != nil {
			return nil, fmt.Errorf("vlm: decoder prefill chunk %d/%d: %w", executedChunks+1, len(chunks), dErr)
		}
		maskLen := kvCache.capacity
		if kvCache.dynamic {
			maskLen = ch.end
		}
		maskLengths = append(maskLengths, maskLen)
		logits, hidden = chunkLogits, chunkHidden
		executedChunks++
	}
	if ctx.Err() != nil {
		return &PrefillDiagnostics{
			PromptTokens: expanded.PromptTokens, ImageTokens: expanded.ImageTokens,
			PrefillChunks: executedChunks, PrefillMS: float64(time.Since(prefillStart).Microseconds()) / 1000.0,
		}, ctx.Err()
	}
	storageLen := kvCache.capacity
	if kvCache.dynamic {
		storageLen = seq
	}
	out := &PrefillDiagnostics{
		PromptTokens:         expanded.PromptTokens,
		ImageTokens:          expanded.ImageTokens,
		PrefillChunks:        executedChunks,
		PrefillMS:            float64(time.Since(prefillStart).Microseconds()) / 1000.0,
		VisionFeatures:       imageFeatures,
		VisionDeepstack:      visionDS,
		VisionInjected:       visionInjected,
		KVStorageLen:         storageLen,
		AttentionMaskLengths: maskLengths,
		Logits:               append([]float32(nil), logits...),
		Hidden:               append([]float32(nil), hidden...),
	}
	for _, layer := range kvLayers {
		if layer < 0 || layer >= raw.VLM.Text.NumLayers {
			continue
		}
		for _, kind := range []string{"key", "value"} {
			name := fmt.Sprintf("present_key_values.%d.%s", layer, kind)
			var v *ort.Value
			if kvCache.dynamic {
				v = kvCache.pastKV[name]
			} else {
				v = kvCache.activeKV()[name]
			}
			if v == nil {
				return nil, fmt.Errorf("vlm: diagnostic KV %s missing", name)
			}
			vals, shape, rErr := readKVLogical(e, v, kvCache.dtype, seq)
			if rErr != nil {
				return nil, fmt.Errorf("vlm: diagnostic KV %s: %w", name, rErr)
			}
			out.KV = append(out.KV, PrefillKVObservation{
				Name: name, Layer: layer, Kind: kind, Shape: shape, Values: vals,
			})
		}
	}
	return out, nil
}

// readKVLogical copies a [1, heads, capacity, head_dim] KV tensor to host and
// slices each head's first logicalLen positions into contiguous
// [heads, logicalLen, head_dim] order. CPU tensors are read directly because
// OrtApi::CopyTensors does not implement CPU->CPU copies.
func readKVLogical(e *Engine, v *ort.Value, dtype ort.TensorElementDataType, logicalLen int) ([]float32, [3]int, error) {
	var outShape [3]int
	shape, err := v.GetShape()
	if err != nil {
		return nil, outShape, fmt.Errorf("shape: %w", err)
	}
	if len(shape) != 4 || shape[0] != 1 {
		return nil, outShape, fmt.Errorf("unexpected KV shape %v", shape)
	}
	heads, capacity, headDim := int(shape[1]), int(shape[2]), int(shape[3])
	if logicalLen < 0 || logicalLen > capacity || heads <= 0 || headDim <= 0 {
		return nil, outShape, fmt.Errorf("invalid logicalLen=%d for KV shape %v", logicalLen, shape)
	}
	var data []float32
	mi, miErr := v.MemoryInfo()
	if miErr != nil {
		return nil, outShape, fmt.Errorf("memory info: %w", miErr)
	}
	deviceType, dtErr := mi.DeviceType()
	if dtErr != nil {
		return nil, outShape, fmt.Errorf("device type: %w", dtErr)
	}
	if deviceType == ort.MemoryInfoDeviceTypeCPU {
		data, err = ort.GetTensorDataFloat32(v)
		if err != nil {
			return nil, outShape, fmt.Errorf("read CPU KV: %w", err)
		}
	} else {
		host, hErr := e.ortEng.NewEmptyTensor(shape, dtype)
		if hErr != nil {
			return nil, outShape, fmt.Errorf("allocate KV host copy: %w", hErr)
		}
		defer host.Destroy()
		if cErr := e.ortEng.CopyTensors([]*ort.Value{v}, []*ort.Value{host}); cErr != nil {
			return nil, outShape, fmt.Errorf("copy KV to host: %w", cErr)
		}
		data, err = ort.GetTensorDataFloat32(host)
		if err != nil {
			return nil, outShape, fmt.Errorf("read KV host copy: %w", err)
		}
	}
	if len(data) != heads*capacity*headDim {
		return nil, outShape, fmt.Errorf("KV data length %d != %d", len(data), heads*capacity*headDim)
	}
	out := make([]float32, heads*logicalLen*headDim)
	for h := 0; h < heads; h++ {
		src := (h * capacity) * headDim
		dst := (h * logicalLen) * headDim
		copy(out[dst:dst+logicalLen*headDim], data[src:src+logicalLen*headDim])
	}
	for _, x := range out {
		if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
			return nil, outShape, fmt.Errorf("KV contains non-finite value")
		}
	}
	outShape = [3]int{heads, logicalLen, headDim}
	return out, outShape, nil
}
