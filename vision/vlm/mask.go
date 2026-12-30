package vlm

import (
	"context"
	"fmt"
	"math"
	"strings"

	"github.com/DavidSche/raven-onnxruntime/ort"
	"github.com/DavidSche/raven-onnxruntime/vision/vlm/imageproc"
)

// validateMaskDecodeInput validates the mask decoder inputs against the
// manifest contract and the original image geometry. It is pure (no ORT
// session) so its failure paths can be unit-tested without a DLL or model.
func validateMaskDecodeInput(m *validatedManifest, in MaskDecodeInput) (imgW, imgH int, err error) {
	if m == nil || m.Raw == nil {
		return 0, 0, fmt.Errorf("manifest is not initialized")
	}
	if !m.HasMaskDecoder {
		return 0, 0, fmt.Errorf("%w: manifest capabilities.mask_decoder is false", ErrMaskDecoderUnavailable)
	}
	if !m.Raw.VLM.Capabilities.ObjectHiddenPreNorm {
		return 0, 0, fmt.Errorf("%w: DecodeMasks requires manifest capabilities.object_hidden_pre_norm=true", ErrObjectHiddenUnavailable)
	}
	md := &m.Raw.VLM.MaskDecoder
	if in.Image == nil {
		return 0, 0, fmt.Errorf("nil image")
	}
	bounds := in.Image.Bounds()
	imgW, imgH = bounds.Dx(), bounds.Dy()
	if imgW <= 0 || imgH <= 0 {
		return 0, 0, fmt.Errorf("invalid image size %dx%d", imgW, imgH)
	}
	q := len(in.Boxes)
	if q == 0 {
		return 0, 0, fmt.Errorf("no boxes to decode")
	}
	if len(in.ObjectHiddens) != q {
		return 0, 0, fmt.Errorf("box count %d != object hidden count %d", q, len(in.ObjectHiddens))
	}
	for i, b := range in.Boxes {
		for j, v := range b {
			if math.IsNaN(v) || math.IsInf(v, 0) {
				return 0, 0, fmt.Errorf("box[%d] coordinate %d is not finite", i, j)
			}
		}
		if b[0] < 0 || b[1] < 0 || b[2] > 1 || b[3] > 1 || b[2] <= b[0] || b[3] <= b[1] {
			return 0, 0, fmt.Errorf("box[%d] %v is not a valid normalized xyxy box", i, b)
		}
	}
	hiddenSize := m.Raw.VLM.Text.HiddenSize
	if hiddenSize <= 0 {
		return 0, 0, fmt.Errorf("invalid text hidden_size=%d", hiddenSize)
	}
	for i, h := range in.ObjectHiddens {
		if len(h.Hidden) != hiddenSize {
			return 0, 0, fmt.Errorf("object hidden[%d] length %d != hidden_size %d", i, len(h.Hidden), hiddenSize)
		}
		for _, v := range h.Hidden {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				return 0, 0, fmt.Errorf("object hidden[%d] contains non-finite value", i)
			}
		}
	}
	layers := md.VisionFeatureLayers
	if len(layers) != 4 {
		return 0, 0, fmt.Errorf("manifest mask_decoder.vision_feature_layers %v must have 4 entries", layers)
	}
	if len(in.PremergeFeatures) != len(layers) {
		return 0, 0, fmt.Errorf("premerge feature count %d != %d", len(in.PremergeFeatures), len(layers))
	}
	if err := m.ImageConfig.Validate(); err != nil {
		return 0, 0, fmt.Errorf("image processor config: %w", err)
	}
	resizedH, resizedW, err := imageproc.SmartResize(imgH, imgW, m.ImageConfig)
	if err != nil {
		return 0, 0, fmt.Errorf("smart_resize image: %w", err)
	}
	patch := m.ImageConfig.PatchSize
	if patch <= 0 || resizedH%patch != 0 || resizedW%patch != 0 {
		return 0, 0, fmt.Errorf("resized image %dx%d is not patch-aligned (patch=%d)", resizedW, resizedH, patch)
	}
	gridH, gridW := resizedH/patch, resizedW/patch
	merge := md.SpatialMergeSize
	if merge <= 0 {
		merge = m.Raw.VLM.Vision.MergeSize
	}
	if merge <= 0 {
		return 0, 0, fmt.Errorf("invalid spatial_merge_size=%d", merge)
	}
	if gridH%merge != 0 || gridW%merge != 0 {
		return 0, 0, fmt.Errorf("premerge grid %dx%d is not divisible by merge size %d", gridH, gridW, merge)
	}
	channels := m.Raw.VLM.Vision.HiddenSize
	if channels <= 0 {
		return 0, 0, fmt.Errorf("invalid vision hidden_size=%d", channels)
	}
	for k, f := range in.PremergeFeatures {
		if f.Channels != channels || f.Height != gridH || f.Width != gridW {
			return 0, 0, fmt.Errorf("premerge_features_%d shape [%d,%d,%d] != [%d,%d,%d]",
				k, f.Channels, f.Height, f.Width, channels, gridH, gridW)
		}
		if len(f.Data) != channels*gridH*gridW {
			return 0, 0, fmt.Errorf("premerge_features_%d data length %d != %d", k, len(f.Data), channels*gridH*gridW)
		}
		for _, v := range f.Data {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				return 0, 0, fmt.Errorf("premerge_features_%d contains non-finite value", k)
			}
		}
	}
	return imgW, imgH, nil
}

// DefaultMaskDecodeChunkSize is the maximum number of <OBJ> queries decoded in
// one mask_decoder run when Config.MaskDecodeChunkSize is zero. Q at or below
// this limit keeps the historical single-run decoder path exactly.
const DefaultMaskDecodeChunkSize = 8

// maskDecodeChunkSize returns the configured mask decoder chunk limit or the
// default.
func (e *Engine) maskDecodeChunkSize() int {
	if e != nil && e.cfg.MaskDecodeChunkSize > 0 {
		return e.cfg.MaskDecodeChunkSize
	}
	return DefaultMaskDecodeChunkSize
}

// maskDecodeRunError wraps ORT mask-decoder run failures. Allocation failures
// are classified as ErrMaskDecodeOutOfMemory with an actionable chunk-size hint
// because the high-resolution refine path materializes [Q,24,2,1024,1024]
// FP32 tensors (about 3 GiB per tensor at Q=16), which is the observed cause of
// the Q>=6 latency cliff and Q=16 allocation failure on hybrid CUDA sessions.
func maskDecodeRunError(err error) error {
	if err == nil {
		return nil
	}
	msg := strings.ToLower(err.Error())
	if strings.Contains(msg, "failed to allocate memory") ||
		strings.Contains(msg, "out of memory") ||
		strings.Contains(msg, "bfcarena::allocaterawinternal") {
		return fmt.Errorf("%w: %w (reduce MaskDecodeChunkSize; 1 is the verified OOM-safe CUDA setting)",
			ErrMaskDecodeOutOfMemory, err)
	}
	return fmt.Errorf("vlm: mask decoder run: %w", err)
}

// maskDecodeThreads resolves the FP32 CPU mask decoder intra-op thread count.
// MaskDecodeThreads overrides NumThreads when positive; both default to 1.
func maskDecodeThreads(cfg Config) int {
	if cfg.MaskDecodeThreads > 0 {
		return cfg.MaskDecodeThreads
	}
	if cfg.NumThreads > 0 {
		return cfg.NumThreads
	}
	return 1
}

type maskDecodeChunkRange struct {
	start int
	end   int
}

// maskDecodeChunkRanges partitions Q queries into contiguous non-empty chunks
// of at most chunkSize. Q <= chunkSize or a non-positive chunk size yields one
// chunk covering all queries. Chunks are intentional semantic boundaries: the
// mask decoder transformer self-attends across queries, so a query's mask
// depends on which other queries share its chunk (upstream likewise processes
// batches of decoder_batch_size, default 16).
func maskDecodeChunkRanges(q, chunkSize int) []maskDecodeChunkRange {
	if q <= 0 {
		return nil
	}
	if chunkSize <= 0 || q <= chunkSize {
		return []maskDecodeChunkRange{{start: 0, end: q}}
	}
	chunks := make([]maskDecodeChunkRange, 0, (q+chunkSize-1)/chunkSize)
	for start := 0; start < q; start += chunkSize {
		end := start + chunkSize
		if end > q {
			end = q
		}
		chunks = append(chunks, maskDecodeChunkRange{start: start, end: end})
	}
	return chunks
}

// DecodeMasks runs the manifest-declared FP32 mask decoder for Q boxes and
// returns one alpha-matte probability map per box at the original image size.
// The session is on the CPU EP by default; when Config.MaskDecodeProvider is
// "cuda", the first call certifies the CUDA session before returning masks.
// Boxes and ObjectHiddens pair in order (normally boxes parsed from the
// response <OBJ> segments and GenerationResult.ObjectHiddens from a
// Request.CollectMaskFeatures=true Generate call). PremergeFeatures come from
// GenerationResult.PremergeFeatures for the same image. Calls are serialized
// on the engine operation mutex and interrupt an in-flight ORT run via
// RunOptions terminate when context is cancelled.
func (e *Engine) DecodeMasks(ctx context.Context, in MaskDecodeInput) ([]MaskMap, error) {
	if e == nil {
		return nil, fmt.Errorf("vlm: engine is not initialized")
	}
	e.opMu.Lock()
	defer e.opMu.Unlock()
	if e.destroyed {
		return nil, ErrEngineDestroyed
	}
	if e.sessions == nil || e.manifest == nil || e.manifest.Raw == nil || e.ortEng == nil {
		return nil, fmt.Errorf("vlm: engine is not initialized")
	}
	if !e.manifest.HasMaskDecoder || e.sessions.maskSess == nil {
		return nil, fmt.Errorf("%w: manifest capabilities.mask_decoder is false or mask session is missing", ErrMaskDecoderUnavailable)
	}
	if ctx == nil {
		return nil, fmt.Errorf("vlm: nil context")
	}
	if err := ctx.Err(); err != nil {
		return nil, fmt.Errorf("vlm: mask decode cancelled: %w", err)
	}
	imgW, imgH, err := validateMaskDecodeInput(e.manifest, in)
	if err != nil {
		return nil, fmt.Errorf("vlm: mask decode: %w", err)
	}
	md := &e.manifest.Raw.VLM.MaskDecoder
	cnn, err := imageproc.ProcessCNN(in.Image, md.CNNImageSize)
	if err != nil {
		return nil, fmt.Errorf("vlm: mask decode preprocess CNN image: %w", err)
	}
	q := len(in.Boxes)
	hiddenSize := e.manifest.Raw.VLM.Text.HiddenSize

	var owned []*ort.Value
	defer func() {
		for _, v := range owned {
			if v != nil {
				v.Destroy()
			}
		}
	}()
	newF32 := func(shape []int64, data []float32) (*ort.Value, error) {
		v, err := e.ortEng.NewTensorWithType(shape, ort.TensorElementDataTypeFloat, data)
		if err != nil {
			return nil, err
		}
		owned = append(owned, v)
		return v, nil
	}
	cnnVal, err := newF32([]int64{1, 3, int64(cnn.Size), int64(cnn.Size)}, cnn.Data)
	if err != nil {
		return nil, fmt.Errorf("vlm: mask decode create cnn_image: %w", err)
	}
	// Image-dependent feature tensors are shared across chunks; recreating
	// them per chunk would repeat host-to-ORT copies with no benefit.
	sharedInputs := map[string]*ort.Value{"cnn_image": cnnVal}
	for k := range in.PremergeFeatures {
		f := &in.PremergeFeatures[k]
		v, err := newF32(
			[]int64{1, int64(f.Channels), int64(f.Height), int64(f.Width)},
			f.Data,
		)
		if err != nil {
			return nil, fmt.Errorf("vlm: mask decode create premerge_features_%d: %w", k, err)
		}
		sharedInputs[fmt.Sprintf("premerge_features_%d", k)] = v
	}

	chunks := maskDecodeChunkRanges(q, e.maskDecodeChunkSize())
	maps := make([]MaskMap, 0, q)
	for _, ch := range chunks {
		if err := ctx.Err(); err != nil {
			return nil, fmt.Errorf("vlm: mask decode cancelled: %w", err)
		}
		cq := ch.end - ch.start
		hiddenData := make([]float32, cq*hiddenSize)
		for i := ch.start; i < ch.end; i++ {
			h := &in.ObjectHiddens[i]
			copy(hiddenData[(i-ch.start)*hiddenSize:(i-ch.start+1)*hiddenSize], h.Hidden)
		}
		tSegVal, err := newF32([]int64{int64(cq), int64(hiddenSize)}, hiddenData)
		if err != nil {
			return nil, fmt.Errorf("vlm: mask decode create t_seg: %w", err)
		}
		boxData := make([]float32, cq*4)
		for i := ch.start; i < ch.end; i++ {
			for j := 0; j < 4; j++ {
				boxData[(i-ch.start)*4+j] = float32(in.Boxes[i][j])
			}
		}
		boxesVal, err := newF32([]int64{int64(cq), 4}, boxData)
		if err != nil {
			return nil, fmt.Errorf("vlm: mask decode create boxes: %w", err)
		}
		inputs := make(map[string]*ort.Value, len(sharedInputs)+2)
		for k, v := range sharedInputs {
			inputs[k] = v
		}
		inputs["t_seg"] = tSegVal
		inputs["boxes"] = boxesVal
		outs, err := e.runSessionWithOutputs(ctx, "mask_decoder", e.sessions.maskSess, inputs, []string{"mask_logits"})
		if err != nil {
			if ctx.Err() != nil {
				return nil, fmt.Errorf("vlm: mask decode cancelled: %w", ctx.Err())
			}
			return nil, maskDecodeRunError(err)
		}
		chunkMaps, err := consumeMaskChunk(outs, cq, md.CNNImageSize, imgW, imgH, in.Boxes[ch.start:ch.end])
		if err != nil {
			return nil, err
		}
		if e.sessions.maskOnGPU && !e.sessions.maskCertified {
			if certErr := e.sessions.certifyMaskCUDA(); certErr != nil {
				return nil, certErr
			}
		}
		if err := ctx.Err(); err != nil {
			return nil, fmt.Errorf("vlm: mask decode cancelled: %w", err)
		}
		maps = append(maps, chunkMaps...)
	}
	return maps, nil
}

// consumeMaskChunk validates and postprocesses one mask_decoder run's outputs
// and always destroys the output value map before returning. It handles the
// historical full-Q run unchanged and each bounded chunk identically.
func consumeMaskChunk(outs map[string]*ort.Value, q, size, imgW, imgH int, boxes [][4]float64) ([]MaskMap, error) {
	defer destroyValueMap(outs)
	logitsVal, ok := outs["mask_logits"]
	if !ok || logitsVal == nil {
		return nil, fmt.Errorf("vlm: mask decoder missing output \"mask_logits\"")
	}
	shape, err := logitsVal.GetShape()
	if err != nil {
		return nil, fmt.Errorf("vlm: mask decoder mask_logits shape: %w", err)
	}
	want := []int64{int64(q), int64(size), int64(size)}
	if !shapeEqual(shape, want) {
		return nil, fmt.Errorf("vlm: mask decoder mask_logits shape %v != %v", shape, want)
	}
	logits, err := ort.GetTensorDataFloat32(logitsVal)
	if err != nil {
		return nil, fmt.Errorf("vlm: mask decoder read mask_logits: %w", err)
	}
	maps, err := postprocessMaskLogits(logits, q, size, imgW, imgH, boxes)
	if err != nil {
		return nil, fmt.Errorf("vlm: mask decode postprocess: %w", err)
	}
	return maps, nil
}

// postprocessMaskLogits matches the official _masks_from_logits contract:
// sigmoid in float32, then PyTorch bilinear interpolation with
// align_corners=False from [Q,size,size] to the original image [Height,Width].
func postprocessMaskLogits(logits []float32, q, size, outW, outH int, boxes [][4]float64) ([]MaskMap, error) {
	if q <= 0 || size <= 0 || outW <= 0 || outH <= 0 {
		return nil, fmt.Errorf("invalid dimensions q=%d size=%d out=%dx%d", q, size, outW, outH)
	}
	if len(boxes) != q {
		return nil, fmt.Errorf("box count %d != %d", len(boxes), q)
	}
	if len(logits) != q*size*size {
		return nil, fmt.Errorf("logits length %d != %d", len(logits), q*size*size)
	}
	maps := make([]MaskMap, q)
	probs := make([]float32, size*size)
	for i := 0; i < q; i++ {
		base := i * size * size
		for j := 0; j < size*size; j++ {
			x := float64(logits[base+j])
			if math.IsNaN(x) || math.IsInf(x, 0) {
				return nil, fmt.Errorf("mask logits[%d] contains non-finite value", i)
			}
			probs[j] = float32(1.0 / (1.0 + math.Exp(-x)))
		}
		resized, err := resizeBilinearAlignCornersFalse(probs, size, size, outH, outW)
		if err != nil {
			return nil, fmt.Errorf("resize mask[%d]: %w", i, err)
		}
		maps[i] = MaskMap{
			Box:           boxes[i],
			Width:         outW,
			Height:        outH,
			Probabilities: resized,
		}
	}
	return maps, nil
}

// resizeBilinearAlignCornersFalse is a separable bilinear resize matching
// torch.nn.functional.interpolate(mode="bilinear", align_corners=False):
// source coordinate = (dst+0.5)*in/out - 0.5, clamped below at 0, with the
// upper neighbour clamped to in-1.
func resizeBilinearAlignCornersFalse(src []float32, inH, inW, outH, outW int) ([]float32, error) {
	if inH <= 0 || inW <= 0 || outH <= 0 || outW <= 0 {
		return nil, fmt.Errorf("invalid sizes in=%dx%d out=%dx%d", inW, inH, outW, outH)
	}
	if len(src) != inH*inW {
		return nil, fmt.Errorf("source length %d != %d", len(src), inH*inW)
	}
	if inH == outH && inW == outW {
		out := make([]float32, len(src))
		copy(out, src)
		return out, nil
	}
	y0s := make([]int, outH)
	y1s := make([]int, outH)
	wys := make([]float32, outH)
	for y := 0; y < outH; y++ {
		sy := (float64(y)+0.5)*float64(inH)/float64(outH) - 0.5
		if sy < 0 {
			sy = 0
		}
		y0 := int(math.Floor(sy))
		if y0 >= inH {
			y0 = inH - 1
		}
		y1 := y0 + 1
		if y1 >= inH {
			y1 = inH - 1
		}
		y0s[y], y1s[y], wys[y] = y0, y1, float32(sy-float64(y0))
	}
	x0s := make([]int, outW)
	x1s := make([]int, outW)
	wxs := make([]float32, outW)
	for x := 0; x < outW; x++ {
		sx := (float64(x)+0.5)*float64(inW)/float64(outW) - 0.5
		if sx < 0 {
			sx = 0
		}
		x0 := int(math.Floor(sx))
		if x0 >= inW {
			x0 = inW - 1
		}
		x1 := x0 + 1
		if x1 >= inW {
			x1 = inW - 1
		}
		x0s[x], x1s[x], wxs[x] = x0, x1, float32(sx-float64(x0))
	}
	out := make([]float32, outH*outW)
	for y := 0; y < outH; y++ {
		row0 := y0s[y] * inW
		row1 := y1s[y] * inW
		ly := float64(wys[y])
		dstRow := y * outW
		for x := 0; x < outW; x++ {
			x0, x1, lx := x0s[x], x1s[x], float64(wxs[x])
			v00 := float64(src[row0+x0])
			v01 := float64(src[row0+x1])
			v10 := float64(src[row1+x0])
			v11 := float64(src[row1+x1])
			top := v00 + (v01-v00)*lx
			bottom := v10 + (v11-v10)*lx
			out[dstRow+x] = float32(top + (bottom-top)*ly)
		}
	}
	return out, nil
}
