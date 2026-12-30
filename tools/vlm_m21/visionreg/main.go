// Command visionreg runs the vision model packages whose preprocessing and
// ONNX metadata paths were unified in Phase 20 against real ONNX assets and
// writes a self-describing regression report.
package main

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
	"time"

	"github.com/DavidSche/raven-onnxruntime/vision"
	"github.com/DavidSche/raven-onnxruntime/vision/dfine"
	"github.com/DavidSche/raven-onnxruntime/vision/edgecrafter"
	"github.com/DavidSche/raven-onnxruntime/vision/ltdetr"
	"github.com/DavidSche/raven-onnxruntime/vision/rfdetr"
)

const (
	schemaVersion = "m21-vision-regression-v1"
	toolName      = "tools/vlm_m21/visionreg"
)

type report struct {
	SchemaVersion    string       `json:"schema_version"`
	Tool             string       `json:"tool"`
	GeneratedAt      string       `json:"generated_at"`
	ModelsRoot       string       `json:"models_root"`
	ExamplesRoot     string       `json:"examples_root"`
	ORTLibrary       string       `json:"ort_library"`
	KnownLimitations []string     `json:"known_limitations"`
	Cases            []caseResult `json:"cases"`
}

type caseResult struct {
	Name                      string  `json:"name"`
	Package                   string  `json:"package"`
	Task                      string  `json:"task"`
	Mode                      string  `json:"mode"`
	ModelPath                 string  `json:"model_path"`
	ModelSHA256               string  `json:"model_sha256"`
	ModelBytes                int64   `json:"model_bytes"`
	InputSize                 int     `json:"input_size"`
	DynamicBatch              bool    `json:"dynamic_batch"`
	ResizeMode                string  `json:"resize_mode"`
	Image                     string  `json:"image"`
	ImageSHA256               string  `json:"image_sha256"`
	SourceWidth               int     `json:"source_width"`
	SourceHeight              int     `json:"source_height"`
	PreprocessSHA256          string  `json:"preprocess_sha256"`
	PreprocessReferenceSHA256 string  `json:"preprocess_reference_sha256"`
	Predictions               int     `json:"predictions"`
	SegMasks                  int     `json:"seg_masks"`
	MaskPixels                uint64  `json:"mask_pixels"`
	OutputSHA256              string  `json:"output_sha256"`
	PredictMS                 float64 `json:"predict_ms"`
	BatchSize                 int     `json:"batch_size"`
	BatchSingleParity         bool    `json:"batch_single_parity"`
	BatchMaxBoxDelta          int     `json:"batch_max_box_delta"`
	BatchMaxScoreDelta        float64 `json:"batch_max_score_delta"`
	BatchMaskMismatchFraction float64 `json:"batch_mask_mismatch_fraction"`
}

func main() {
	var (
		modelsRoot   = flag.String("models", "models", "model root directory")
		examplesRoot = flag.String("examples", "examples", "examples image directory")
		ortLib       = flag.String("ort-lib", os.Getenv("RAVEN_ORT_LIB_PATH"), "path to onnxruntime shared library (or RAVEN_ORT_LIB_PATH)")
		outPath      = flag.String("out", "tools/vlm_m5/out/phase21_vision_regression.json", "output report path")
	)
	flag.Parse()
	if *ortLib == "" {
		fmt.Fprintln(os.Stderr, "visionreg: -ort-lib or RAVEN_ORT_LIB_PATH is required")
		os.Exit(2)
	}
	rep, err := run(*modelsRoot, *examplesRoot, *ortLib)
	if err != nil {
		fmt.Fprintf(os.Stderr, "visionreg: %v\n", err)
		os.Exit(1)
	}
	if err := os.MkdirAll(filepath.Dir(*outPath), 0o755); err != nil {
		fmt.Fprintf(os.Stderr, "visionreg: create output dir: %v\n", err)
		os.Exit(1)
	}
	data, err := json.MarshalIndent(rep, "", "  ")
	if err != nil {
		fmt.Fprintf(os.Stderr, "visionreg: marshal report: %v\n", err)
		os.Exit(1)
	}
	data = append(data, '\n')
	if err := os.WriteFile(*outPath, data, 0o644); err != nil {
		fmt.Fprintf(os.Stderr, "visionreg: write report: %v\n", err)
		os.Exit(1)
	}
	fmt.Printf("visionreg: wrote %s (%d cases)\n", *outPath, len(rep.Cases))
}

func run(modelsRoot, examplesRoot, ortLib string) (report, error) {
	rep := report{
		SchemaVersion: schemaVersion,
		Tool:          toolName,
		GeneratedAt:   time.Now().UTC().Format(time.RFC3339),
		ModelsRoot:    modelsRoot,
		ExamplesRoot:  examplesRoot,
		ORTLibrary:    ortLib,
		KnownLimitations: []string{
			"edgecrafter PredictBatch is not included: ecdet_s.onnx fails batch=2 at gemm_input_reshape (input [2,1601,768] vs requested [1601,768]).",
			"dfine_seg PredictBatch is not included: dfine_seg_s_1x3x640x640.onnx fails batch=2 at /model/decoder/GatherElements (indices value 2 out of bounds).",
		},
	}
	cases := []struct {
		name      string
		packageID string
		task      string
		mode      string
		modelRel  string
		imageName string
		resize    vision.SquareResizeMode
		run       func(modelPath, imagePath string, batch []image.Image, size int) (caseResult, error)
	}{
		{
			name: "edgecrafter_det_single", packageID: "vision/edgecrafter", task: "det", mode: "single",
			modelRel: "edgecrafter/ecdet_s.onnx", imageName: "test.png", resize: vision.SquareResizeInterpolation,
			run: func(modelPath, imagePath string, _ []image.Image, _ int) (caseResult, error) {
				cfg := edgecrafter.DefaultDetConfig()
				cfg.ModelPath, cfg.OnnxRuntimeLibPath = modelPath, ortLib
				eng, err := edgecrafter.NewDetEngine(cfg)
				if err != nil {
					return caseResult{}, err
				}
				defer eng.Destroy()
				img, err := loadImage(imagePath)
				if err != nil {
					return caseResult{}, err
				}
				start := time.Now()
				res, err := eng.Predict(img)
				ms := elapsedMS(start)
				if err != nil {
					return caseResult{}, err
				}
				out := caseResult{Predictions: len(res), OutputSHA256: hashDetEdge(res), PredictMS: ms}
				return out, nil
			},
		},
		{
			name: "edgecrafter_seg_single", packageID: "vision/edgecrafter", task: "seg", mode: "single",
			modelRel: "edgecrafter/ecseg_s.onnx", imageName: "test.png", resize: vision.SquareResizeInterpolation,
			run: func(modelPath, imagePath string, _ []image.Image, _ int) (caseResult, error) {
				cfg := edgecrafter.DefaultSegConfig()
				cfg.ModelPath, cfg.OnnxRuntimeLibPath = modelPath, ortLib
				eng, err := edgecrafter.NewSegEngine(cfg)
				if err != nil {
					return caseResult{}, err
				}
				defer eng.Destroy()
				img, err := loadImage(imagePath)
				if err != nil {
					return caseResult{}, err
				}
				start := time.Now()
				res, err := eng.Predict(img)
				ms := elapsedMS(start)
				if err != nil {
					return caseResult{}, err
				}
				return caseResult{Predictions: len(res), SegMasks: len(res), MaskPixels: countMaskPixelsEdge(res), OutputSHA256: hashSegEdge(res), PredictMS: ms}, nil
			},
		},
		{
			name: "ltdetr_det_single", packageID: "vision/ltdetr", task: "det", mode: "single",
			modelRel: "ltdetr/dinov3_vits16-ltdetr-coco.onnx", imageName: "test.png", resize: vision.SquareResizeInterpolation,
			run: func(modelPath, imagePath string, _ []image.Image, _ int) (caseResult, error) {
				cfg := ltdetr.DefaultDetConfig()
				cfg.ModelPath, cfg.OnnxRuntimeLibPath = modelPath, ortLib
				eng, err := ltdetr.NewDetEngine(cfg)
				if err != nil {
					return caseResult{}, err
				}
				defer eng.Destroy()
				img, err := loadImage(imagePath)
				if err != nil {
					return caseResult{}, err
				}
				start := time.Now()
				res, err := eng.Predict(img)
				ms := elapsedMS(start)
				if err != nil {
					return caseResult{}, err
				}
				return caseResult{Predictions: len(res), OutputSHA256: hashDetLTDETR(res), PredictMS: ms}, nil
			},
		},
		{
			name: "ltdetr_det_batch", packageID: "vision/ltdetr", task: "det", mode: "batch",
			modelRel: "ltdetr/dinov3_vits16-ltdetr-coco.onnx", imageName: "test.png", resize: vision.SquareResizeInterpolation,
			run: func(modelPath, _ string, batch []image.Image, _ int) (caseResult, error) {
				cfg := ltdetr.DefaultDetConfig()
				cfg.ModelPath, cfg.OnnxRuntimeLibPath, cfg.DynamicBatch = modelPath, ortLib, true
				eng, err := ltdetr.NewDetEngine(cfg)
				if err != nil {
					return caseResult{}, err
				}
				defer eng.Destroy()
				return runLTDBatch(eng, batch)
			},
		},
		{
			name: "rfdetr_det_single", packageID: "vision/rfdetr", task: "det", mode: "single",
			modelRel: "rfdetr/rf-detr-nano.onnx", imageName: "test.png", resize: vision.SquareResizeTorchBilinear,
			run: func(modelPath, imagePath string, _ []image.Image, _ int) (caseResult, error) {
				cfg := rfdetr.DefaultDetConfig()
				cfg.ModelPath, cfg.OnnxRuntimeLibPath = modelPath, ortLib
				eng, err := rfdetr.NewDetEngine(cfg)
				if err != nil {
					return caseResult{}, err
				}
				defer eng.Destroy()
				img, err := loadImage(imagePath)
				if err != nil {
					return caseResult{}, err
				}
				start := time.Now()
				res, err := eng.Predict(img)
				ms := elapsedMS(start)
				if err != nil {
					return caseResult{}, err
				}
				return caseResult{Predictions: len(res), OutputSHA256: hashDetRFDETR(res), PredictMS: ms}, nil
			},
		},
		{
			name: "rfdetr_det_batch", packageID: "vision/rfdetr", task: "det", mode: "batch",
			modelRel: "rfdetr/rf-detr-nano.onnx", imageName: "test.png", resize: vision.SquareResizeTorchBilinear,
			run: func(modelPath, _ string, batch []image.Image, _ int) (caseResult, error) {
				cfg := rfdetr.DefaultDetConfig()
				cfg.ModelPath, cfg.OnnxRuntimeLibPath, cfg.DynamicBatch = modelPath, ortLib, true
				eng, err := rfdetr.NewDetEngine(cfg)
				if err != nil {
					return caseResult{}, err
				}
				defer eng.Destroy()
				return runRFDETRBatch(eng, batch)
			},
		},
		{
			name: "rfdetr_seg_single", packageID: "vision/rfdetr", task: "seg", mode: "single",
			modelRel: "rfdetr/rf-detr-seg-nano.onnx", imageName: "test.png", resize: vision.SquareResizeTorchBilinear,
			run: func(modelPath, imagePath string, _ []image.Image, _ int) (caseResult, error) {
				cfg := rfdetr.DefaultSegConfig()
				cfg.ModelPath, cfg.OnnxRuntimeLibPath = modelPath, ortLib
				eng, err := rfdetr.NewSegEngine(cfg)
				if err != nil {
					return caseResult{}, err
				}
				defer eng.Destroy()
				img, err := loadImage(imagePath)
				if err != nil {
					return caseResult{}, err
				}
				start := time.Now()
				res, err := eng.Predict(img)
				ms := elapsedMS(start)
				if err != nil {
					return caseResult{}, err
				}
				return caseResult{Predictions: len(res), SegMasks: len(res), MaskPixels: countMaskPixelsRFDETR(res), OutputSHA256: hashSegRFDETR(res), PredictMS: ms}, nil
			},
		},
		{
			name: "dfine_det_single", packageID: "vision/dfine", task: "det", mode: "single",
			modelRel: "dfine/dfine_n_coco.onnx", imageName: "test.png", resize: vision.SquareResizeInterpolation,
			run: func(modelPath, imagePath string, _ []image.Image, _ int) (caseResult, error) {
				cfg := dfine.DefaultDetConfig()
				cfg.ModelPath, cfg.OnnxRuntimeLibPath = modelPath, ortLib
				eng, err := dfine.NewDetEngine(cfg)
				if err != nil {
					return caseResult{}, err
				}
				defer eng.Destroy()
				img, err := loadImage(imagePath)
				if err != nil {
					return caseResult{}, err
				}
				start := time.Now()
				res, err := eng.Predict(img)
				ms := elapsedMS(start)
				if err != nil {
					return caseResult{}, err
				}
				return caseResult{Predictions: len(res), OutputSHA256: hashDetDFine(res), PredictMS: ms}, nil
			},
		},
		{
			name: "dfine_det_batch", packageID: "vision/dfine", task: "det", mode: "batch",
			modelRel: "dfine/dfine_n_coco.onnx", imageName: "test.png", resize: vision.SquareResizeInterpolation,
			run: func(modelPath, _ string, batch []image.Image, _ int) (caseResult, error) {
				cfg := dfine.DefaultDetConfig()
				cfg.ModelPath, cfg.OnnxRuntimeLibPath = modelPath, ortLib
				eng, err := dfine.NewDetEngine(cfg)
				if err != nil {
					return caseResult{}, err
				}
				defer eng.Destroy()
				return runDFineDetBatch(eng, batch)
			},
		},
		{
			name: "dfine_segdet_single", packageID: "vision/dfine", task: "det", mode: "single",
			modelRel: "dfine_seg/dfine_s_1x3x640x640.onnx", imageName: "test.png", resize: vision.SquareResizeInterpolation,
			run: func(modelPath, imagePath string, _ []image.Image, _ int) (caseResult, error) {
				cfg := dfine.DefaultSegDetConfig()
				cfg.ModelPath, cfg.OnnxRuntimeLibPath = modelPath, ortLib
				eng, err := dfine.NewDetEngine(cfg)
				if err != nil {
					return caseResult{}, err
				}
				defer eng.Destroy()
				img, err := loadImage(imagePath)
				if err != nil {
					return caseResult{}, err
				}
				start := time.Now()
				res, err := eng.Predict(img)
				ms := elapsedMS(start)
				if err != nil {
					return caseResult{}, err
				}
				return caseResult{Predictions: len(res), OutputSHA256: hashDetDFine(res), PredictMS: ms}, nil
			},
		},
		{
			name: "dfine_seg_single", packageID: "vision/dfine", task: "seg", mode: "single",
			modelRel: "dfine_seg/dfine_seg_s_1x3x640x640.onnx", imageName: "test.png", resize: vision.SquareResizeInterpolation,
			run: func(modelPath, imagePath string, _ []image.Image, _ int) (caseResult, error) {
				cfg := dfine.DefaultSegConfig()
				cfg.ModelPath, cfg.OnnxRuntimeLibPath = modelPath, ortLib
				eng, err := dfine.NewSegEngine(cfg)
				if err != nil {
					return caseResult{}, err
				}
				defer eng.Destroy()
				img, err := loadImage(imagePath)
				if err != nil {
					return caseResult{}, err
				}
				start := time.Now()
				res, err := eng.Predict(img)
				ms := elapsedMS(start)
				if err != nil {
					return caseResult{}, err
				}
				return caseResult{Predictions: len(res), SegMasks: len(res), MaskPixels: countMaskPixelsDFine(res), OutputSHA256: hashSegDFine(res), PredictMS: ms}, nil
			},
		},
	}

	primaryImg, err := loadImage(filepath.Join(examplesRoot, "test.png"))
	if err != nil {
		return rep, fmt.Errorf("load primary image: %w", err)
	}
	secondaryImg, err := loadImage(filepath.Join(examplesRoot, "ship.jpg"))
	if err != nil {
		return rep, fmt.Errorf("load secondary image: %w", err)
	}
	batch := []image.Image{primaryImg, secondaryImg}
	for _, c := range cases {
		modelPath := filepath.Join(modelsRoot, c.modelRel)
		modelSHA, modelBytes, err := fileSHA256(modelPath)
		if err != nil {
			return rep, fmt.Errorf("%s: hash model: %w", c.name, err)
		}
		imagePath := filepath.Join(examplesRoot, c.imageName)
		imageSHA, _, err := fileSHA256(imagePath)
		if err != nil {
			return rep, fmt.Errorf("%s: hash image: %w", c.name, err)
		}
		inputSize, dynamicBatch, err := caseShape(c.name)
		if err != nil {
			return rep, err
		}
		var batchImages []image.Image
		if c.mode == "batch" {
			batchImages = batch
		}
		res, err := c.run(modelPath, imagePath, batchImages, inputSize)
		if err != nil {
			return rep, fmt.Errorf("%s: %w", c.name, err)
		}
		res.Name, res.Package, res.Task, res.Mode = c.name, c.packageID, c.task, c.mode
		res.ModelPath = modelPath
		res.ModelSHA256, res.ModelBytes = modelSHA, modelBytes
		res.InputSize, res.DynamicBatch = inputSize, dynamicBatch
		res.Image, res.ImageSHA256 = c.imageName, imageSHA
		bounds := primaryImg.Bounds()
		res.SourceWidth, res.SourceHeight = bounds.Dx(), bounds.Dy()
		ppCfg := vision.DefaultImageNetPreprocessConfig()
		ppData, _, _, err := vision.PreprocessSquare(primaryImg, inputSize, ppCfg, c.resize)
		if err != nil {
			return rep, fmt.Errorf("%s: preprocess digest: %w", c.name, err)
		}
		res.PreprocessSHA256 = hashFloat32(ppData)
		refData, err := referencePreprocessSquare(primaryImg, inputSize, ppCfg, c.resize)
		if err != nil {
			return rep, fmt.Errorf("%s: reference preprocess digest: %w", c.name, err)
		}
		res.PreprocessReferenceSHA256 = hashFloat32(refData)
		if res.PreprocessSHA256 != res.PreprocessReferenceSHA256 {
			return rep, fmt.Errorf("%s: shared preprocessing differs from reference digest", c.name)
		}
		if c.resize == vision.SquareResizeTorchBilinear {
			res.ResizeMode = "torch_bilinear"
		} else {
			res.ResizeMode = "interpolation"
		}
		rep.Cases = append(rep.Cases, res)
		fmt.Printf("visionreg: %-24s model=%s input=%d predictions=%d masks=%d predict_ms=%.2f\n",
			c.name, c.modelRel, inputSize, res.Predictions, res.SegMasks, res.PredictMS)
	}
	return rep, nil
}

// caseShape records the model metadata contract for each model used by this
// tool (parsed independently by vision/internal/onnxmeta in package tests).
func caseShape(name string) (inputSize int, dynamicBatch bool, err error) {
	switch name {
	case "edgecrafter_det_single", "edgecrafter_seg_single",
		"ltdetr_det_single", "ltdetr_det_batch",
		"dfine_det_single", "dfine_det_batch", "dfine_segdet_single",
		"dfine_seg_single":
		return 640, true, nil
	case "rfdetr_det_single", "rfdetr_det_batch":
		return 384, false, nil
	case "rfdetr_seg_single":
		return 312, false, nil
	default:
		return 0, false, fmt.Errorf("unknown case %q", name)
	}
}

func referencePreprocessSquare(img image.Image, inputSize int, cfg vision.PreprocessConfig, mode vision.SquareResizeMode) ([]float32, error) {
	var resized *image.RGBA
	if mode == vision.SquareResizeTorchBilinear {
		resized = vision.ResizeTorchBilinear(img, inputSize, inputSize)
	} else {
		resized = vision.Resize(img, inputSize, inputSize, cfg.Interpolation)
	}
	means, stds := vision.GetNormalizeParams(cfg)
	data := make([]float32, 3*inputSize*inputSize)
	if err := vision.FillCHWFromImage(data, resized, inputSize*inputSize, inputSize, inputSize, inputSize, means, stds); err != nil {
		return nil, err
	}
	return data, nil
}

func loadImage(path string) (image.Image, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	img, _, err := image.Decode(f)
	if err != nil {
		return nil, fmt.Errorf("decode %s: %w", path, err)
	}
	return img, nil
}

func fileSHA256(path string) (string, int64, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", 0, err
	}
	defer f.Close()
	h := sha256.New()
	buf := make([]byte, 1<<20)
	var total int64
	for {
		n, err := f.Read(buf)
		if n > 0 {
			_, _ = h.Write(buf[:n])
			total += int64(n)
		}
		if err != nil {
			if errors.Is(err, io.EOF) {
				break
			}
			return "", 0, err
		}
	}
	return hex.EncodeToString(h.Sum(nil)), total, nil
}

func hashFloat32(data []float32) string {
	h := sha256.New()
	var buf [4]byte
	for _, v := range data {
		binary.LittleEndian.PutUint32(buf[:], math.Float32bits(v))
		_, _ = h.Write(buf[:])
	}
	return hex.EncodeToString(h.Sum(nil))
}

func elapsedMS(start time.Time) float64 {
	return float64(time.Since(start).Nanoseconds()) / 1e6
}

func hashDetEdge(res []edgecrafter.DetResult) string {
	lines := make([]string, len(res))
	for i, r := range res {
		lines[i] = fmt.Sprintf("%d|%.6f|%d,%d,%d,%d", r.ClassID, r.Score, r.Box.Min.X, r.Box.Min.Y, r.Box.Max.X, r.Box.Max.Y)
	}
	return hashStrings(lines)
}

func hashDetLTDETR(res []ltdetr.DetResult) string {
	lines := make([]string, len(res))
	for i, r := range res {
		lines[i] = fmt.Sprintf("%d|%.6f|%d,%d,%d,%d", r.ClassID, r.Score, r.Box.Min.X, r.Box.Min.Y, r.Box.Max.X, r.Box.Max.Y)
	}
	return hashStrings(lines)
}

func hashDetRFDETR(res []rfdetr.DetResult) string {
	lines := make([]string, len(res))
	for i, r := range res {
		lines[i] = fmt.Sprintf("%d|%.6f|%d,%d,%d,%d", r.ClassID, r.Score, r.Box.Min.X, r.Box.Min.Y, r.Box.Max.X, r.Box.Max.Y)
	}
	return hashStrings(lines)
}

func hashDetDFine(res []dfine.DetResult) string {
	lines := make([]string, len(res))
	for i, r := range res {
		lines[i] = fmt.Sprintf("%d|%.6f|%d,%d,%d,%d", r.ClassID, r.Score, r.Box.Min.X, r.Box.Min.Y, r.Box.Max.X, r.Box.Max.Y)
	}
	return hashStrings(lines)
}

func hashSegEdge(res []edgecrafter.SegResult) string {
	lines := make([]string, len(res))
	for i, r := range res {
		lines[i] = fmt.Sprintf("%d|%.6f|%d,%d,%d,%d|%s", r.ClassID, r.Score, r.Box.Min.X, r.Box.Min.Y, r.Box.Max.X, r.Box.Max.Y, hashGray(r.Mask))
	}
	return hashStrings(lines)
}

func hashSegRFDETR(res []rfdetr.SegResult) string {
	lines := make([]string, len(res))
	for i, r := range res {
		lines[i] = fmt.Sprintf("%d|%.6f|%d,%d,%d,%d|%s", r.ClassID, r.Score, r.Box.Min.X, r.Box.Min.Y, r.Box.Max.X, r.Box.Max.Y, hashGray(r.Mask))
	}
	return hashStrings(lines)
}

func hashSegDFine(res []dfine.SegResult) string {
	lines := make([]string, len(res))
	for i, r := range res {
		lines[i] = fmt.Sprintf("%d|%.6f|%d,%d,%d,%d|%s", r.ClassID, r.Score, r.Box.Min.X, r.Box.Min.Y, r.Box.Max.X, r.Box.Max.Y, hashGray(r.Mask))
	}
	return hashStrings(lines)
}

func hashStrings(lines []string) string {
	h := sha256.New()
	for _, line := range lines {
		_, _ = h.Write([]byte(line))
		_, _ = h.Write([]byte{'\n'})
	}
	return hex.EncodeToString(h.Sum(nil))
}

func hashGray(mask *image.Gray) string {
	if mask == nil {
		return "nil"
	}
	h := sha256.New()
	b := mask.Bounds()
	fmt.Fprintf(h, "%d,%d,%d,%d;", b.Min.X, b.Min.Y, b.Max.X, b.Max.Y)
	_, _ = h.Write(mask.Pix)
	return hex.EncodeToString(h.Sum(nil))
}

func countMaskPixelsEdge(res []edgecrafter.SegResult) uint64 {
	var total uint64
	for _, r := range res {
		total += countNonZero(r.Mask)
	}
	return total
}

func countMaskPixelsRFDETR(res []rfdetr.SegResult) uint64 {
	var total uint64
	for _, r := range res {
		total += countNonZero(r.Mask)
	}
	return total
}

func countMaskPixelsDFine(res []dfine.SegResult) uint64 {
	var total uint64
	for _, r := range res {
		total += countNonZero(r.Mask)
	}
	return total
}

func countNonZero(mask *image.Gray) uint64 {
	if mask == nil {
		return 0
	}
	var n uint64
	for _, p := range mask.Pix {
		if p > 0 {
			n++
		}
	}
	return n
}

func runLTDBatch(eng *ltdetr.DetEngine, imgs []image.Image) (caseResult, error) {
	singles := make([][]ltdetr.DetResult, len(imgs))
	for i, img := range imgs {
		s, err := eng.Predict(img)
		if err != nil {
			return caseResult{}, err
		}
		singles[i] = s
	}
	start := time.Now()
	res, err := eng.PredictBatch(imgs)
	ms := elapsedMS(start)
	if err != nil {
		return caseResult{}, err
	}
	parity, maxBox, maxScore := compareDetLTDETR(singles, res)
	total := 0
	for _, r := range res {
		total += len(r)
	}
	return caseResult{
		Predictions: total, OutputSHA256: hashDetLTDETRBatch(res), PredictMS: ms,
		BatchSize: len(imgs), BatchSingleParity: parity, BatchMaxBoxDelta: maxBox, BatchMaxScoreDelta: maxScore,
	}, nil
}

func runRFDETRBatch(eng *rfdetr.DetEngine, imgs []image.Image) (caseResult, error) {
	singles := make([][]rfdetr.DetResult, len(imgs))
	for i, img := range imgs {
		s, err := eng.Predict(img)
		if err != nil {
			return caseResult{}, err
		}
		singles[i] = s
	}
	start := time.Now()
	res, err := eng.PredictBatch(imgs)
	ms := elapsedMS(start)
	if err != nil {
		return caseResult{}, err
	}
	parity, maxBox, maxScore := compareDetRFDETR(singles, res)
	total := 0
	for _, r := range res {
		total += len(r)
	}
	return caseResult{
		Predictions: total, OutputSHA256: hashDetRFDETRBatch(res), PredictMS: ms,
		BatchSize: len(imgs), BatchSingleParity: parity, BatchMaxBoxDelta: maxBox, BatchMaxScoreDelta: maxScore,
	}, nil
}

func runDFineDetBatch(eng *dfine.DetEngine, imgs []image.Image) (caseResult, error) {
	singles := make([][]dfine.DetResult, len(imgs))
	for i, img := range imgs {
		s, err := eng.Predict(img)
		if err != nil {
			return caseResult{}, err
		}
		singles[i] = s
	}
	start := time.Now()
	res, err := eng.PredictBatch(imgs)
	ms := elapsedMS(start)
	if err != nil {
		return caseResult{}, err
	}
	parity, maxBox, maxScore := compareDetDFine(singles, res)
	total := 0
	for _, r := range res {
		total += len(r)
	}
	return caseResult{
		Predictions: total, OutputSHA256: hashDetDFineBatch(res), PredictMS: ms,
		BatchSize: len(imgs), BatchSingleParity: parity, BatchMaxBoxDelta: maxBox, BatchMaxScoreDelta: maxScore,
	}, nil
}

// The comparison helpers below handle each package's distinct result type.
// They intentionally keep the same tolerances: ±1px box and 1e-4 score
// (matching the existing RF-DETR batch consistency contract).
func compareDetLTDETR(singles, batches [][]ltdetr.DetResult) (bool, int, float64) {
	if len(singles) != len(batches) {
		return false, 0, 0
	}
	ok, maxBox, maxScore := true, 0, 0.0
	for i := range singles {
		a, b := singles[i], batches[i]
		if len(a) != len(b) {
			ok = false
			continue
		}
		for j := range a {
			if a[j].ClassID != b[j].ClassID {
				ok = false
				continue
			}
			for _, d := range []int{a[j].Box.Min.X - b[j].Box.Min.X, a[j].Box.Min.Y - b[j].Box.Min.Y, a[j].Box.Max.X - b[j].Box.Max.X, a[j].Box.Max.Y - b[j].Box.Max.Y} {
				if d < 0 {
					d = -d
				}
				if d > maxBox {
					maxBox = d
				}
				if d > 1 {
					ok = false
				}
			}
			ds := math.Abs(float64(a[j].Score - b[j].Score))
			if ds > maxScore {
				maxScore = ds
			}
			if ds > 1e-4 {
				ok = false
			}
		}
	}
	return ok, maxBox, maxScore
}

func compareDetRFDETR(singles, batches [][]rfdetr.DetResult) (bool, int, float64) {
	if len(singles) != len(batches) {
		return false, 0, 0
	}
	ok, maxBox, maxScore := true, 0, 0.0
	for i := range singles {
		a, b := singles[i], batches[i]
		if len(a) != len(b) {
			ok = false
			continue
		}
		sort.SliceStable(a, func(i, j int) bool { return detKeyRFDETR(a[i]) < detKeyRFDETR(a[j]) })
		sort.SliceStable(b, func(i, j int) bool { return detKeyRFDETR(b[i]) < detKeyRFDETR(b[j]) })
		for j := range a {
			if a[j].ClassID != b[j].ClassID {
				ok = false
				continue
			}
			for _, d := range []int{a[j].Box.Min.X - b[j].Box.Min.X, a[j].Box.Min.Y - b[j].Box.Min.Y, a[j].Box.Max.X - b[j].Box.Max.X, a[j].Box.Max.Y - b[j].Box.Max.Y} {
				if d < 0 {
					d = -d
				}
				if d > maxBox {
					maxBox = d
				}
				if d > 1 {
					ok = false
				}
			}
			ds := math.Abs(float64(a[j].Score - b[j].Score))
			if ds > maxScore {
				maxScore = ds
			}
			if ds > 1e-4 {
				ok = false
			}
		}
	}
	return ok, maxBox, maxScore
}

func detKeyRFDETR(r rfdetr.DetResult) string {
	return fmt.Sprintf("%d|%d,%d,%d,%d", r.ClassID, r.Box.Min.X, r.Box.Min.Y, r.Box.Max.X, r.Box.Max.Y)
}

func compareDetDFine(singles, batches [][]dfine.DetResult) (bool, int, float64) {
	if len(singles) != len(batches) {
		return false, 0, 0
	}
	ok, maxBox, maxScore := true, 0, 0.0
	for i := range singles {
		a, b := singles[i], batches[i]
		if len(a) != len(b) {
			ok = false
			continue
		}
		for j := range a {
			if a[j].ClassID != b[j].ClassID {
				ok = false
				continue
			}
			for _, d := range []int{a[j].Box.Min.X - b[j].Box.Min.X, a[j].Box.Min.Y - b[j].Box.Min.Y, a[j].Box.Max.X - b[j].Box.Max.X, a[j].Box.Max.Y - b[j].Box.Max.Y} {
				if d < 0 {
					d = -d
				}
				if d > maxBox {
					maxBox = d
				}
				if d > 1 {
					ok = false
				}
			}
			ds := math.Abs(float64(a[j].Score - b[j].Score))
			if ds > maxScore {
				maxScore = ds
			}
			if ds > 1e-4 {
				ok = false
			}
		}
	}
	return ok, maxBox, maxScore
}

func hashDetLTDETRBatch(res [][]ltdetr.DetResult) string {
	lines := make([]string, 0, len(res))
	for _, slot := range res {
		lines = append(lines, hashDetLTDETR(slot))
	}
	return hashStrings(lines)
}

func hashDetRFDETRBatch(res [][]rfdetr.DetResult) string {
	lines := make([]string, 0, len(res))
	for _, slot := range res {
		lines = append(lines, hashDetRFDETR(slot))
	}
	return hashStrings(lines)
}

func hashDetDFineBatch(res [][]dfine.DetResult) string {
	lines := make([]string, 0, len(res))
	for _, slot := range res {
		lines = append(lines, hashDetDFine(slot))
	}
	return hashStrings(lines)
}
