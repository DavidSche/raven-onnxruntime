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

// PrefillAttributionOptions configures BenchmarkPrefillAttribution. KVLayers
// selects which decoder layers are sliced after every prefill chunk (negative
// or out-of-range layers are ignored). Vision is an optional vision-tower
// override used to isolate embed/decoder provider effects. Embeddings is an
// optional host-ordered [PromptTokens, HiddenSize] embedding override applied
// per chunk; when non-nil it bypasses the embed_tokens session entirely.
type PrefillAttributionOptions struct {
	KVLayers   []int
	Vision     *PrefillVisionOverride
	Embeddings []float32
}

// PrefillChunkAttribution captures one executed decoder prefill chunk. The
// embedding, logits, hidden and KV slices are host copies taken immediately
// before/after that chunk, using the same logical KV length (End) as the
// attention mask. This lets callers attribute chunked-prefill differences to
// specific token boundaries.
type PrefillChunkAttribution struct {
	Index      int
	Start      int
	End        int
	PastLen    int
	MaskLen    int
	Embeddings []float32
	Logits     []float32
	Hidden     []float32
	KV         []PrefillKVObservation
}

// PrefillAttribution extends PrefillDiagnostics with per-chunk observations
// and reports whether caller-supplied embeddings were injected.
type PrefillAttribution struct {
	PrefillDiagnostics
	EmbeddingInjected bool
	Chunks            []PrefillChunkAttribution
}

// BenchmarkPrefillAttribution runs the same preprocessing + vision + embed +
// decoder prefill path as BenchmarkPrefillDiagnostics while additionally
// exposing per-chunk embeddings and intermediate logits/hidden/KV. It is a
// diagnostic helper only; production inference continues to use Generate.
func (e *Engine) BenchmarkPrefillAttribution(ctx context.Context, img image.Image, req Request, opts PrefillAttributionOptions) (*PrefillAttribution, error) {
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
		return &PrefillAttribution{PrefillDiagnostics: PrefillDiagnostics{
			PromptTokens: expanded.PromptTokens, ImageTokens: expanded.ImageTokens,
		}}, ctx.Err()
	}

	seq := expanded.PromptTokens
	if opts.Embeddings != nil {
		want := seq * hiddenSize
		if hiddenSize <= 0 || len(opts.Embeddings) != want {
			return nil, fmt.Errorf("vlm: injected embeddings length %d != %d", len(opts.Embeddings), want)
		}
		for _, v := range opts.Embeddings {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				return nil, fmt.Errorf("vlm: injected embeddings contain non-finite value")
			}
		}
	}

	var imageFeatures []float32
	var visionDS [3][]float32
	visionInjected := false
	if img != nil {
		if opts.Vision != nil {
			want := visualTokens * hiddenSize
			if len(opts.Vision.ImageFeatures) != want {
				return nil, fmt.Errorf("vlm: injected vision features length %d != %d", len(opts.Vision.ImageFeatures), want)
			}
			for k := 0; k < 3; k++ {
				if len(opts.Vision.Deepstack[k]) != want {
					return nil, fmt.Errorf("vlm: injected deepstack_%d length %d != %d", k, len(opts.Vision.Deepstack[k]), want)
				}
			}
			imageFeatures = append([]float32(nil), opts.Vision.ImageFeatures...)
			for k := 0; k < 3; k++ {
				visionDS[k] = append([]float32(nil), opts.Vision.Deepstack[k]...)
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
	} else if opts.Vision != nil {
		return nil, fmt.Errorf("vlm: vision override requires an image")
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
	kvCache, err := e.newDecoderKVCache(decoderInitialCapacity(seq, smp.maxNewTokens))
	if err != nil {
		return nil, fmt.Errorf("vlm: decoder prefill: %w", err)
	}
	defer kvCache.destroy()

	var logits, hidden []float32
	var finalKV []PrefillKVObservation
	chunkOut := make([]PrefillChunkAttribution, 0, len(chunks))
	maskLengths := make([]int, 0, len(chunks))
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
		var embeds *ort.Value
		if opts.Embeddings != nil {
			chunkEmb := opts.Embeddings[ch.start*hiddenSize : ch.end*hiddenSize]
			embeds, err = e.newFloatTensor([]int64{1, int64(chunkLen), int64(hiddenSize)}, chunkEmb)
			if err != nil {
				return nil, fmt.Errorf("vlm: injected embed prefill chunk %d/%d: %w", executedChunks+1, len(chunks), err)
			}
		} else {
			embeds, err = e.runEmbed(ctx, chunkIDs, nVis, chunkFeat)
			if err != nil {
				return nil, fmt.Errorf("vlm: embed prefill chunk %d/%d: %w", executedChunks+1, len(chunks), err)
			}
		}
		embData, rErr := readPrefillEmbeddingHost(e, embeds, chunkLen, hiddenSize)
		if rErr != nil {
			embeds.Destroy()
			return nil, fmt.Errorf("vlm: read embed prefill chunk %d/%d: %w", executedChunks+1, len(chunks), rErr)
		}
		chunkLogits, chunkHidden, dErr := e.runDecoderStep(ctx, embeds, chunkLen, ch.start, chunkPos, chunkDS, kvCache)
		if dErr != nil {
			return nil, fmt.Errorf("vlm: decoder prefill chunk %d/%d: %w", executedChunks+1, len(chunks), dErr)
		}
		maskLen := kvCache.capacity
		if kvCache.dynamic {
			maskLen = ch.end
		}
		chunkKV, kVErr := observePrefillKV(e, kvCache, opts.KVLayers, raw.VLM.Text.NumLayers, ch.end)
		if kVErr != nil {
			return nil, fmt.Errorf("vlm: chunk KV observation [%d,%d): %w", ch.start, ch.end, kVErr)
		}
		maskLengths = append(maskLengths, maskLen)
		chunkOut = append(chunkOut, PrefillChunkAttribution{
			Index: executedChunks, Start: ch.start, End: ch.end, PastLen: ch.start, MaskLen: maskLen,
			Embeddings: embData,
			Logits:     append([]float32(nil), chunkLogits...),
			Hidden:     append([]float32(nil), chunkHidden...),
			KV:         chunkKV,
		})
		logits, hidden = chunkLogits, chunkHidden
		finalKV = chunkKV
		executedChunks++
	}
	if ctx.Err() != nil {
		return &PrefillAttribution{
			PrefillDiagnostics: PrefillDiagnostics{
				PromptTokens: expanded.PromptTokens, ImageTokens: expanded.ImageTokens,
				PrefillChunks: executedChunks, PrefillMS: float64(time.Since(prefillStart).Microseconds()) / 1000.0,
			},
			EmbeddingInjected: opts.Embeddings != nil,
			Chunks:            chunkOut,
		}, ctx.Err()
	}
	storageLen := kvCache.capacity
	if kvCache.dynamic {
		storageLen = seq
	}
	out := &PrefillAttribution{
		PrefillDiagnostics: PrefillDiagnostics{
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
			KV:                   finalKV,
		},
		EmbeddingInjected: opts.Embeddings != nil,
		Chunks:            chunkOut,
	}
	return out, nil
}

// readPrefillEmbeddingHost copies one chunk's [1, seqLen, hidden] embeddings to
// host memory, widening FP16 values to float32. The caller owns v and remains
// responsible for destroying it.
func readPrefillEmbeddingHost(e *Engine, v *ort.Value, seqLen, hiddenSize int) ([]float32, error) {
	if v == nil {
		return nil, fmt.Errorf("nil inputs_embeds")
	}
	shape, err := v.GetShape()
	if err != nil {
		return nil, fmt.Errorf("shape: %w", err)
	}
	if len(shape) != 3 || shape[0] != 1 || shape[1] != int64(seqLen) || shape[2] != int64(hiddenSize) {
		return nil, fmt.Errorf("inputs_embeds shape %v != [1 %d %d]", shape, seqLen, hiddenSize)
	}
	mi, err := v.MemoryInfo()
	if err != nil {
		return nil, fmt.Errorf("memory info: %w", err)
	}
	deviceType, err := mi.DeviceType()
	if err != nil {
		return nil, fmt.Errorf("device type: %w", err)
	}
	var data []float32
	if deviceType == ort.MemoryInfoDeviceTypeCPU {
		data, err = ort.GetTensorDataFloat32(v)
		if err != nil {
			return nil, fmt.Errorf("read CPU embeddings: %w", err)
		}
	} else {
		host, hErr := e.ortEng.NewEmptyTensor(shape, e.activationElementType())
		if hErr != nil {
			return nil, fmt.Errorf("allocate embedding host copy: %w", hErr)
		}
		defer host.Destroy()
		if cErr := e.ortEng.CopyTensors([]*ort.Value{v}, []*ort.Value{host}); cErr != nil {
			return nil, fmt.Errorf("copy embeddings to host: %w", cErr)
		}
		data, err = ort.GetTensorDataFloat32(host)
		if err != nil {
			return nil, fmt.Errorf("read embedding host copy: %w", err)
		}
	}
	if len(data) != seqLen*hiddenSize {
		return nil, fmt.Errorf("embedding data length %d != %d", len(data), seqLen*hiddenSize)
	}
	for _, x := range data {
		if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
			return nil, fmt.Errorf("embeddings contain non-finite value")
		}
	}
	return append([]float32(nil), data...), nil
}

// observePrefillKV slices selected decoder layers at the given logical length.
func observePrefillKV(e *Engine, kvCache *decoderKVCache, layers []int, numLayers, logicalLen int) ([]PrefillKVObservation, error) {
	out := make([]PrefillKVObservation, 0, 2*len(layers))
	for _, layer := range layers {
		if layer < 0 || layer >= numLayers {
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
				return nil, fmt.Errorf("KV %s missing", name)
			}
			vals, shape, err := readKVLogical(e, v, kvCache.dtype, logicalLen)
			if err != nil {
				return nil, fmt.Errorf("KV %s: %w", name, err)
			}
			out = append(out, PrefillKVObservation{
				Name: name, Layer: layer, Kind: kind, Shape: shape, Values: vals,
			})
		}
	}
	return out, nil
}
