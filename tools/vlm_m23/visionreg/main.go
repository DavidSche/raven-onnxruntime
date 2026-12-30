// Command visionreg runs the YOLO11 and YOLO26 packages whose letterbox
// geometry was unified in Phase 23 against real ONNX assets and writes a
// self-describing regression report.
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
	"time"

	"github.com/DavidSche/raven-onnxruntime/vision"
	"github.com/DavidSche/raven-onnxruntime/vision/yolo26"
	"github.com/DavidSche/raven-onnxruntime/vision/yolov11"
)

const (
	schemaVersion = "m23-vision-regression-v1"
	toolName      = "tools/vlm_m23/visionreg"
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
	Name             string  `json:"name"`
	Package          string  `json:"package"`
	Task             string  `json:"task"`
	Mode             string  `json:"mode"`
	ModelPath        string  `json:"model_path"`
	ModelSHA256      string  `json:"model_sha256"`
	ModelBytes       int64   `json:"model_bytes"`
	InputSize        int     `json:"input_size"`
	DynamicBatch     bool    `json:"dynamic_batch"`
	Image            string  `json:"image"`
	ImageSHA256      string  `json:"image_sha256"`
	SourceWidth      int     `json:"source_width"`
	SourceHeight     int     `json:"source_height"`
	PreprocessSHA256 string  `json:"preprocess_sha256"`
	Predictions      int     `json:"predictions"`
	SegMasks         int     `json:"seg_masks"`
	MaskPixels       uint64  `json:"mask_pixels"`
	OutputSHA256     string  `json:"output_sha256"`
	PredictMS        float64 `json:"predict_ms"`
}

func main() {
	var (
		modelsRoot   = flag.String("models", "models", "model root directory")
		examplesRoot = flag.String("examples", "examples", "examples image directory")
		ortLib       = flag.String("ort-lib", os.Getenv("RAVEN_ORT_LIB_PATH"), "path to onnxruntime shared library (or RAVEN_ORT_LIB_PATH)")
		outPath      = flag.String("out", "tools/vlm_m5/out/phase23_vision_regression.json", "output report path")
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
			"Depth-Anything-3 is excluded from this YOLO letterbox regression runner: da3-small_518x518.onnx has a static 518x518 input while examples/test.png follows the upper-bound aspect-preserving path to 518x336; depth geometry is covered by pure-Go tests instead.",
		},
	}
	cases := []struct {
		name      string
		packageID string
		task      string
		mode      string
		modelRel  string
		imageName string
		inputSize int
		run       func(modelPath, imagePath string, inputSize int) (caseResult, error)
	}{
		{
			name: "yolov11_det_single", packageID: "vision/yolov11", task: "det", mode: "single",
			modelRel: "yolo11/yolo11n.onnx", imageName: "person.jpg", inputSize: 640,
			run: func(modelPath, imagePath string, inputSize int) (caseResult, error) {
				cfg := yolov11.DefaultDetConfig()
				cfg.ModelPath, cfg.OnnxRuntimeLibPath, cfg.InputSize = modelPath, ortLib, inputSize
				eng, err := yolov11.NewDetEngine(cfg)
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
				return caseResult{Predictions: len(res), OutputSHA256: hashDetYOLO11(res), PredictMS: ms}, nil
			},
		},
		{
			name: "yolov11_seg_single", packageID: "vision/yolov11", task: "seg", mode: "single",
			modelRel: "yolo11/yolo11n-seg.onnx", imageName: "person.jpg", inputSize: 640,
			run: func(modelPath, imagePath string, inputSize int) (caseResult, error) {
				cfg := yolov11.DefaultSegConfig()
				cfg.ModelPath, cfg.OnnxRuntimeLibPath, cfg.InputSize = modelPath, ortLib, inputSize
				eng, err := yolov11.NewSegEngine(cfg)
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
				return caseResult{Predictions: len(res), SegMasks: len(res), MaskPixels: countMaskPixelsYOLO11(res), OutputSHA256: hashSegYOLO11(res), PredictMS: ms}, nil
			},
		},
		{
			name: "yolov11_obb_single", packageID: "vision/yolov11", task: "obb", mode: "single",
			modelRel: "yolo11/yolo11n-obb.onnx", imageName: "ship.jpg", inputSize: 1024,
			run: func(modelPath, imagePath string, inputSize int) (caseResult, error) {
				cfg := yolov11.DefaultOBBConfig()
				cfg.ModelPath, cfg.OnnxRuntimeLibPath, cfg.InputSize = modelPath, ortLib, inputSize
				eng, err := yolov11.NewOBBEngine(cfg)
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
				return caseResult{Predictions: len(res), OutputSHA256: hashOBBYOLO11(res), PredictMS: ms}, nil
			},
		},
		{
			name: "yolov11_pose_single", packageID: "vision/yolov11", task: "pose", mode: "single",
			modelRel: "yolo11/yolo11n-pose.onnx", imageName: "person.jpg", inputSize: 640,
			run: func(modelPath, imagePath string, inputSize int) (caseResult, error) {
				cfg := yolov11.DefaultPoseConfig()
				cfg.ModelPath, cfg.OnnxRuntimeLibPath, cfg.InputSize = modelPath, ortLib, inputSize
				eng, err := yolov11.NewPoseEngine(cfg)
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
				return caseResult{Predictions: len(res), OutputSHA256: hashPoseYOLO11(res), PredictMS: ms}, nil
			},
		},
		{
			name: "yolo26_det_single", packageID: "vision/yolo26", task: "det", mode: "single",
			modelRel: "yolo26/yolo26n.onnx", imageName: "person.jpg", inputSize: 1280,
			run: func(modelPath, imagePath string, inputSize int) (caseResult, error) {
				cfg := yolo26.DefaultDetConfig()
				cfg.ModelPath, cfg.OnnxRuntimeLibPath, cfg.InputSize = modelPath, ortLib, inputSize
				eng, err := yolo26.NewDetEngine(cfg)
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
				return caseResult{Predictions: len(res), OutputSHA256: hashDetYOLO26(res), PredictMS: ms}, nil
			},
		},
		{
			name: "yolo26_seg_single", packageID: "vision/yolo26", task: "seg", mode: "single",
			modelRel: "yolo26/yolo26n-seg.onnx", imageName: "person.jpg", inputSize: 1280,
			run: func(modelPath, imagePath string, inputSize int) (caseResult, error) {
				cfg := yolo26.DefaultSegConfig()
				cfg.ModelPath, cfg.OnnxRuntimeLibPath, cfg.InputSize = modelPath, ortLib, inputSize
				eng, err := yolo26.NewSegEngine(cfg)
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
				return caseResult{Predictions: len(res), SegMasks: len(res), MaskPixels: countMaskPixelsYOLO26(res), OutputSHA256: hashSegYOLO26(res), PredictMS: ms}, nil
			},
		},
		{
			name: "yolo26_obb_single", packageID: "vision/yolo26", task: "obb", mode: "single",
			modelRel: "yolo26/yolo26n-obb.onnx", imageName: "ship.jpg", inputSize: 1280,
			run: func(modelPath, imagePath string, inputSize int) (caseResult, error) {
				cfg := yolo26.DefaultOBBConfig()
				cfg.ModelPath, cfg.OnnxRuntimeLibPath, cfg.InputSize = modelPath, ortLib, inputSize
				eng, err := yolo26.NewOBBEngine(cfg)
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
				return caseResult{Predictions: len(res), OutputSHA256: hashOBBYOLO26(res), PredictMS: ms}, nil
			},
		},
		{
			name: "yolo26_pose_single", packageID: "vision/yolo26", task: "pose", mode: "single",
			modelRel: "yolo26/yolo26n-pose.onnx", imageName: "person.jpg", inputSize: 1280,
			run: func(modelPath, imagePath string, inputSize int) (caseResult, error) {
				cfg := yolo26.DefaultPoseConfig()
				cfg.ModelPath, cfg.OnnxRuntimeLibPath, cfg.InputSize = modelPath, ortLib, inputSize
				eng, err := yolo26.NewPoseEngine(cfg)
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
				return caseResult{Predictions: len(res), OutputSHA256: hashPoseYOLO26(res), PredictMS: ms}, nil
			},
		},
	}

	images := map[string]image.Image{}
	for _, c := range cases {
		if _, ok := images[c.imageName]; ok {
			continue
		}
		img, err := loadImage(filepath.Join(examplesRoot, c.imageName))
		if err != nil {
			return rep, err
		}
		images[c.imageName] = img
	}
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
		res, err := c.run(modelPath, imagePath, c.inputSize)
		if err != nil {
			return rep, fmt.Errorf("%s: %w", c.name, err)
		}
		res.Name, res.Package, res.Task, res.Mode = c.name, c.packageID, c.task, c.mode
		res.ModelPath = modelPath
		res.ModelSHA256, res.ModelBytes = modelSHA, modelBytes
		res.InputSize, res.DynamicBatch = c.inputSize, c.packageID == "vision/yolo26"
		res.Image, res.ImageSHA256 = c.imageName, imageSHA
		img := images[c.imageName]
		bounds := img.Bounds()
		res.SourceWidth, res.SourceHeight = bounds.Dx(), bounds.Dy()
		ppData, err := letterboxPreprocessDigest(img, c.inputSize)
		if err != nil {
			return rep, fmt.Errorf("%s: preprocess digest: %w", c.name, err)
		}
		res.PreprocessSHA256 = hashFloat32(ppData)
		rep.Cases = append(rep.Cases, res)
		fmt.Printf("visionreg: %-24s model=%s input=%d predictions=%d masks=%d predict_ms=%.2f\n",
			c.name, c.modelRel, c.inputSize, res.Predictions, res.SegMasks, res.PredictMS)
	}
	return rep, nil
}

func letterboxPreprocessDigest(img image.Image, inputSize int) ([]float32, error) {
	data := make([]float32, 3*inputSize*inputSize)
	if _, err := vision.FillCHWWithLetterbox(data, img, vision.DefaultPreprocessConfig(), inputSize); err != nil {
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

func hashDetYOLO11(res []yolov11.DetResult) string {
	lines := make([]string, len(res))
	for i, r := range res {
		lines[i] = fmt.Sprintf("%d|%.6f|%d,%d,%d,%d", r.ClassID, r.Score, r.Box.Min.X, r.Box.Min.Y, r.Box.Max.X, r.Box.Max.Y)
	}
	return hashStrings(lines)
}

func hashDetYOLO26(res []yolo26.DetResult) string {
	lines := make([]string, len(res))
	for i, r := range res {
		lines[i] = fmt.Sprintf("%d|%.6f|%d,%d,%d,%d", r.ClassID, r.Score, r.Box.Min.X, r.Box.Min.Y, r.Box.Max.X, r.Box.Max.Y)
	}
	return hashStrings(lines)
}

func hashSegYOLO11(res []yolov11.SegResult) string {
	lines := make([]string, len(res))
	for i, r := range res {
		lines[i] = fmt.Sprintf("%d|%.6f|%d,%d,%d,%d|%s", r.ClassID, r.Score, r.Box.Min.X, r.Box.Min.Y, r.Box.Max.X, r.Box.Max.Y, hashGray(r.Mask))
	}
	return hashStrings(lines)
}

func hashSegYOLO26(res []yolo26.SegResult) string {
	lines := make([]string, len(res))
	for i, r := range res {
		lines[i] = fmt.Sprintf("%d|%.6f|%d,%d,%d,%d|%s", r.ClassID, r.Score, r.Box.Min.X, r.Box.Min.Y, r.Box.Max.X, r.Box.Max.Y, hashGray(r.Mask))
	}
	return hashStrings(lines)
}

func hashOBBYOLO11(res []yolov11.OBBResult) string {
	lines := make([]string, len(res))
	for i, r := range res {
		lines[i] = fmt.Sprintf("%d|%.6f|%v|%d,%d|%.6f", r.ClassID, r.Score, r.Corners, r.Center.X, r.Center.Y, r.Angle)
	}
	return hashStrings(lines)
}

func hashOBBYOLO26(res []yolo26.OBBResult) string {
	lines := make([]string, len(res))
	for i, r := range res {
		lines[i] = fmt.Sprintf("%d|%.6f|%v|%d,%d|%.6f", r.ClassID, r.Score, r.Corners, r.Center.X, r.Center.Y, r.Angle)
	}
	return hashStrings(lines)
}

func hashPoseYOLO11(res []yolov11.PoseResult) string {
	lines := make([]string, len(res))
	for i, r := range res {
		kps := make([]string, len(r.KeyPoints))
		for j, kp := range r.KeyPoints {
			kps[j] = fmt.Sprintf("%d,%d,%.6f", kp.X, kp.Y, kp.Score)
		}
		lines[i] = fmt.Sprintf("%d|%.6f|%d,%d,%d,%d|%v", r.ClassID, r.Score, r.Box.Min.X, r.Box.Min.Y, r.Box.Max.X, r.Box.Max.Y, kps)
	}
	return hashStrings(lines)
}

func hashPoseYOLO26(res []yolo26.PoseResult) string {
	lines := make([]string, len(res))
	for i, r := range res {
		kps := make([]string, len(r.KeyPoints))
		for j, kp := range r.KeyPoints {
			kps[j] = fmt.Sprintf("%d,%d,%.6f", kp.X, kp.Y, kp.Score)
		}
		lines[i] = fmt.Sprintf("%d|%.6f|%d,%d,%d,%d|%v", r.ClassID, r.Score, r.Box.Min.X, r.Box.Min.Y, r.Box.Max.X, r.Box.Max.Y, kps)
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

func countMaskPixelsYOLO11(res []yolov11.SegResult) uint64 {
	var total uint64
	for _, r := range res {
		total += countNonZero(r.Mask)
	}
	return total
}

func countMaskPixelsYOLO26(res []yolo26.SegResult) uint64 {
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
	var total uint64
	for _, v := range mask.Pix {
		if v != 0 {
			total++
		}
	}
	return total
}
