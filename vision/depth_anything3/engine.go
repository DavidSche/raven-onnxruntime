package depth_anything3

import (
	"fmt"
	"image"
	"strconv"
	"sync/atomic"
	"time"

	"github.com/up-zero/gotool/convertutil"
	"github.com/up-zero/gotool/imageutil"

	ort "github.com/DavidSche/raven-onnxruntime/ort"
	"github.com/DavidSche/raven-onnxruntime/ort/ortlog"
	"github.com/DavidSche/raven-onnxruntime/vision"
	"github.com/DavidSche/raven-onnxruntime/vision/internal/modelutil"
)

// Engine Depth-Anything-3 depth estimation engine
type Engine struct {
	session  *ort.Session
	config   Config
	runCount uint64

	// staticInputW/staticInputH are the concrete model input dimensions parsed
	// from ONNX metadata; zero means that dimension is dynamic/unconstrained.
	staticInputW int
	staticInputH int
}

// NewEngine initializes the Depth-Anything-3 engine
func NewEngine(cfg Config) (*Engine, error) {
	ortlog.Infow("creating Depth-Anything-3 engine",
		"modelPath", cfg.ModelPath,
		"inputHeight", cfg.InputHeight,
		"inputWidth", cfg.InputWidth,
		"numThreads", cfg.NumThreads,
		"useCuda", cfg.UseCuda)

	// Validate input dimensions
	if cfg.InputHeight%PatchSize != 0 || cfg.InputWidth%PatchSize != 0 {
		return nil, fmt.Errorf("input dimensions (%d, %d) must be multiples of %d",
			cfg.InputHeight, cfg.InputWidth, PatchSize)
	}

	inputDims, err := modelutil.ParseONNXFirstInputShape(cfg.ModelPath)
	if err != nil {
		return nil, fmt.Errorf("failed to parse model input shape: %w", err)
	}
	if len(inputDims) != 5 {
		return nil, fmt.Errorf("unexpected model input rank %d (want 5D B,1,3,H,W): %v", len(inputDims), inputDims)
	}
	staticInputH, staticInputW := 0, 0
	if inputDims[3] > 0 {
		staticInputH = int(inputDims[3])
	}
	if inputDims[4] > 0 {
		staticInputW = int(inputDims[4])
	}

	oc := new(vision.OnnxConfig)
	if err := convertutil.CopyProperties(cfg, oc); err != nil {
		return nil, fmt.Errorf("failed to copy config properties: %w", err)
	}

	if err := oc.New(); err != nil {
		ortlog.Errorw("failed to initialize ONNX config", "error", err)
		return nil, fmt.Errorf("initialization failed: %w", err)
	}

	session, err := oc.OnnxEngine.NewSession(cfg.ModelPath, oc.SessionOptions)
	oc.Destroy()
	if err != nil {
		ortlog.Errorw("failed to create ONNX session", "modelPath", cfg.ModelPath, "error", err)
		return nil, fmt.Errorf("failed to create ONNX session: %w", err)
	}

	ortlog.Infow("Depth-Anything-3 engine created successfully",
		"modelPath", cfg.ModelPath,
		"inputs", session.InputNames,
		"outputs", session.OutputNames)

	return &Engine{
		session:      session,
		config:       cfg,
		staticInputW: staticInputW,
		staticInputH: staticInputH,
	}, nil
}

// Destroy releases all resources
func (e *Engine) Destroy() {
	if e.session != nil {
		ortlog.Infow("destroying Depth-Anything-3 engine", "modelPath", e.config.ModelPath)
		e.session.Destroy()
	}
}

// Predict performs depth estimation inference on a single image
func (e *Engine) Predict(img image.Image) (*DepthResult, error) {
	startedAt := time.Now()

	// Preprocess
	preprocessStart := time.Now()
	inputTensor, params, err := e.preprocess(img, e.config.InputHeight, e.config.InputWidth)
	if err != nil {
		return nil, fmt.Errorf("preprocessing failed: %w", err)
	}
	defer inputTensor.Destroy()
	preprocessElapsed := time.Since(preprocessStart)

	// Get input name
	if len(e.session.InputNames) == 0 {
		return nil, fmt.Errorf("model has no inputs")
	}
	inputName := e.session.InputNames[0]

	// Inference
	inputValues := map[string]*ort.Value{
		inputName: inputTensor,
	}
	runStart := time.Now()
	outputValues, err := e.session.Run(inputValues)
	if err != nil {
		return nil, fmt.Errorf("inference failed: %w", err)
	}
	defer ort.DestroyValues(outputValues)
	runElapsed := time.Since(runStart)

	// Postprocess
	postprocessStart := time.Now()
	result, err := e.postprocess(outputValues, params)
	if err != nil {
		return nil, fmt.Errorf("postprocessing failed: %w", err)
	}
	postprocessElapsed := time.Since(postprocessStart)

	e.logPredictTimings(preprocessElapsed, runElapsed, postprocessElapsed, time.Since(startedAt))

	return result, nil
}

// postprocess parses ONNX output into DepthResult
func (e *Engine) postprocess(outputValues map[string]*ort.Value, params imageParams) (*DepthResult, error) {
	// Get depth output
	depthOutput, ok := outputValues["depth"]
	if !ok || depthOutput == nil {
		// Fallback to first output
		if len(e.session.OutputNames) > 0 {
			depthOutput = outputValues[e.session.OutputNames[0]]
		}
	}
	if depthOutput == nil {
		return nil, fmt.Errorf("model has no depth output")
	}

	depthData, err := ort.GetTensorData[float32](depthOutput)
	if err != nil {
		return nil, fmt.Errorf("failed to get depth data: %w", err)
	}
	depthShape, _ := depthOutput.GetShape()
	// NOTE: Do NOT call depthOutput.Destroy() here. GetTensorData returns a
	// reference to ORT-managed memory (not a copy), so destroying the Value
	// before copying depthData below would be a use-after-free.
	// The deferred ort.DestroyValues(outputValues) in Predict handles cleanup.

	// Get depth_conf output
	confOutput, ok := outputValues["depth_conf"]
	if !ok || confOutput == nil {
		// Fallback to second output
		if len(e.session.OutputNames) > 1 {
			confOutput = outputValues[e.session.OutputNames[1]]
		}
	}

	var confData []float32
	if confOutput != nil {
		confData, err = ort.GetTensorData[float32](confOutput)
		if err != nil {
			return nil, fmt.Errorf("failed to get depth_conf data: %w", err)
		}
	}
	// NOTE: Do NOT destroy confOutput here either; confData references its memory.
	// The deferred ort.DestroyValues(outputValues) in Predict handles all outputs.

	// Parse output shape
	// depth: (B, 1, H, W) -> extract (H, W)
	var outH, outW int
	if len(depthShape) == 4 {
		outH = int(depthShape[2])
		outW = int(depthShape[3])
	} else if len(depthShape) == 3 {
		outH = int(depthShape[1])
		outW = int(depthShape[2])
	} else {
		return nil, fmt.Errorf("unexpected depth output shape: %v", depthShape)
	}

	// Extract first depth map (batch=0)
	pixelCount := outH * outW
	depthMap := make([]float32, pixelCount)
	copy(depthMap, depthData[:pixelCount])

	// Extract confidence map
	confMap := make([]float32, pixelCount)
	if len(confData) >= pixelCount {
		copy(confMap, confData[:pixelCount])
	}

	// Resize back to original image size
	if outH != params.OrigH || outW != params.OrigW {
		depthMap = resizeDepthMap(depthMap, outW, outH, params.OrigW, params.OrigH)
		confMap = resizeDepthMap(confMap, outW, outH, params.OrigW, params.OrigH)
	}

	return &DepthResult{
		Depth:      depthMap,
		Confidence: confMap,
		Width:      params.OrigW,
		Height:     params.OrigH,
	}, nil
}

func (e *Engine) logPredictTimings(preprocessElapsed, runElapsed, postprocessElapsed, totalElapsed time.Duration) {
	count := atomic.AddUint64(&e.runCount, 1)
	if count%60 != 0 {
		return
	}

	ortlog.Infow("depth_anything3 timings",
		"modelPath", e.config.ModelPath,
		"preprocess", preprocessElapsed.String(),
		"run", runElapsed.String(),
		"postprocess", postprocessElapsed.String(),
		"total", totalElapsed.String(),
		"count", count)
}

// upperBoundResize scales an image by its long edge to fit within inputH
// (using inputH as the long-edge budget) and floors both dimensions to a
// multiple of PatchSize. It preserves the historical DA3 preprocessing
// geometry where a zero-sized floored dimension falls back to one patch.
func upperBoundResize(origW, origH, inputH int) (int, int) {
	scale := float32(inputH) / float32(max(origW, origH))
	newW := int(float32(origW) * scale)
	newH := int(float32(origH) * scale)

	newW = (newW / PatchSize) * PatchSize
	newH = (newH / PatchSize) * PatchSize

	if newW == 0 {
		newW = PatchSize
	}
	if newH == 0 {
		newH = PatchSize
	}
	return newW, newH
}

func staticDimLabel(v int) string {
	if v <= 0 {
		return "dynamic"
	}
	return strconv.Itoa(v)
}

// validateStaticInputShape rejects images whose aspect-preserving DA3
// preprocessing dimensions cannot match a static ONNX input shape.
func validateStaticInputShape(staticW, staticH, newW, newH, origW, origH int) error {
	mismatchW := staticW > 0 && newW != staticW
	mismatchH := staticH > 0 && newH != staticH
	if !mismatchW && !mismatchH {
		return nil
	}
	return fmt.Errorf("%w: model requires %sx%s, image %dx%d preprocesses to %dx%d; aspect-preserving preprocessing cannot satisfy the static input contract",
		ErrStaticInputMismatch, staticDimLabel(staticW), staticDimLabel(staticH), origW, origH, newW, newH)
}

// preprocess converts the input image to an ONNX input tensor
// DA3 input format: (B, 1, 3, H, W) — B=batch, 1=single frame, 3=RGB, H/W=dimensions
func (e *Engine) preprocess(img image.Image, inputH, inputW int) (*ort.Value, imageParams, error) {
	bounds := img.Bounds()
	origW, origH := bounds.Dx(), bounds.Dy()

	newW, newH := upperBoundResize(origW, origH, inputH)
	if err := validateStaticInputShape(e.staticInputW, e.staticInputH, newW, newH, origW, origH); err != nil {
		return nil, imageParams{}, err
	}

	params := imageParams{
		OrigW: origW,
		OrigH: origH,
		NewW:  newW,
		NewH:  newH,
	}

	// Resize image
	var resized image.Image
	if newW == origW && newH == origH {
		resized = img
	} else {
		resized = imageutil.Resize(img, newW, newH)
	}

	// Normalize and convert to CHW format
	// DA3 input: (B, 1, 3, H, W), here B=1, N=1
	data := make([]float32, 1*1*3*newH*newW)
	normalizeToCHW(data, resized, newW, newH)

	// Create tensor (1, 1, 3, H, W)
	tensor, err := e.session.NewTensor([]int64{1, 1, 3, int64(newH), int64(newW)}, data)
	if err != nil {
		return nil, imageParams{}, fmt.Errorf("failed to create tensor: %w", err)
	}

	return tensor, params, nil
}

// normalizeToCHW normalizes the image and fills data in CHW format
func normalizeToCHW(data []float32, img image.Image, w, h int) {
	bounds := img.Bounds()
	planeSize := w * h

	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			r, g, b, _ := img.At(bounds.Min.X+x, bounds.Min.Y+y).RGBA()
			rf := float32(r) / 65535.0
			gf := float32(g) / 65535.0
			bf := float32(b) / 65535.0

			idx := y*w + x
			data[idx] = (rf - MeanR) / StdR
			data[planeSize+idx] = (gf - MeanG) / StdG
			data[2*planeSize+idx] = (bf - MeanB) / StdB
		}
	}
}

// resizeDepthMap resizes the depth map to the target dimensions (nearest-neighbor interpolation)
func resizeDepthMap(data []float32, srcW, srcH, dstW, dstH int) []float32 {
	output := make([]float32, dstW*dstH)
	xRatio := float32(srcW) / float32(dstW)
	yRatio := float32(srcH) / float32(dstH)

	for y := 0; y < dstH; y++ {
		srcY := int(float32(y) * yRatio)
		if srcY >= srcH {
			srcY = srcH - 1
		}
		for x := 0; x < dstW; x++ {
			srcX := int(float32(x) * xRatio)
			if srcX >= srcW {
				srcX = srcW - 1
			}
			output[y*dstW+x] = data[srcY*srcW+srcX]
		}
	}

	return output
}
