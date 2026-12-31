// Command variantmatrix runs the Phase 32 YOLO11/YOLO26/RF-DETR segmentation
// variant matrix against the frozen local ONNX assets on CPU and writes a
// closed-schema regression report. It never mutates model artifacts.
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
	"strings"
	"time"

	"github.com/DavidSche/raven-onnxruntime/tools/vlm_m32/internal/matrix"
	"github.com/DavidSche/raven-onnxruntime/vision"
	"github.com/DavidSche/raven-onnxruntime/vision/rfdetr"
	"github.com/DavidSche/raven-onnxruntime/vision/yolo26"
	"github.com/DavidSche/raven-onnxruntime/vision/yolov11"
)

func main() {
	var (
		modelsRoot   = flag.String("models", "models", "model root directory")
		examplesRoot = flag.String("examples", "examples", "examples image directory")
		ortLib       = flag.String("ort-lib", os.Getenv("RAVEN_ORT_LIB_PATH"), "path to onnxruntime shared library (or RAVEN_ORT_LIB_PATH)")
		outPath      = flag.String("out", "tools/vlm_m32/out/yolo_family_variant_matrix.json", "output report path")
	)
	flag.Parse()
	if *ortLib == "" {
		fmt.Fprintln(os.Stderr, "variantmatrix: -ort-lib or RAVEN_ORT_LIB_PATH is required")
		os.Exit(2)
	}
	rep, err := run(*modelsRoot, *examplesRoot, *ortLib)
	if err != nil {
		fmt.Fprintf(os.Stderr, "variantmatrix: %v\n", err)
		os.Exit(1)
	}
	if err := os.MkdirAll(filepath.Dir(*outPath), 0o755); err != nil {
		fmt.Fprintf(os.Stderr, "variantmatrix: create output dir: %v\n", err)
		os.Exit(1)
	}
	data, err := json.MarshalIndent(rep, "", "  ")
	if err != nil {
		fmt.Fprintf(os.Stderr, "variantmatrix: marshal report: %v\n", err)
		os.Exit(1)
	}
	data = append(data, '\n')
	if err := os.WriteFile(*outPath, data, 0o644); err != nil {
		fmt.Fprintf(os.Stderr, "variantmatrix: write report: %v\n", err)
		os.Exit(1)
	}
	fmt.Printf("variantmatrix: wrote %s (%d cases)\n", *outPath, len(rep.Cases))
}

func run(modelsRoot, examplesRoot, ortLib string) (matrix.Report, error) {
	rep := matrix.Report{
		SchemaVersion:      matrix.SchemaVersion,
		Tool:               matrix.ToolName,
		GeneratedAt:        time.Now().UTC().Format(time.RFC3339),
		Method:             matrix.Method,
		ModelsRoot:         modelsRoot,
		ExamplesRoot:       examplesRoot,
		ORTLibrary:         ortLib,
		PreprocessContract: matrix.PreprocessContract,
		Scope:              matrix.Scope,
		KnownLimitations:   matrix.ExpectedLimitations(),
	}
	images := make(map[string]image.Image, 3)
	loadCached := func(name string) (image.Image, error) {
		if img, ok := images[name]; ok {
			return img, nil
		}
		img, err := loadImage(filepath.Join(examplesRoot, name))
		if err != nil {
			return nil, err
		}
		images[name] = img
		return img, nil
	}
	for _, e := range matrix.ExpectedCases() {
		relModel := strings.TrimPrefix(e.ModelRel, "models/")
		modelPath := filepath.Join(modelsRoot, filepath.FromSlash(relModel))
		modelSHA, modelBytes, err := fileSHA256(modelPath)
		if err != nil {
			return rep, fmt.Errorf("%s: hash model: %w", e.Name, err)
		}
		if want, ok := matrix.ExpectedAssetSHA256(e.ModelRel); !ok || modelSHA != want {
			return rep, fmt.Errorf("%s: model %s sha256=%s (want frozen %s)", e.Name, e.ModelRel, modelSHA, want)
		}
		imagePath := filepath.Join(examplesRoot, e.Image)
		imageSHA, _, err := fileSHA256(imagePath)
		if err != nil {
			return rep, fmt.Errorf("%s: hash image: %w", e.Name, err)
		}
		if want, ok := matrix.ExpectedImageSHA256(e.Image); !ok || imageSHA != want {
			return rep, fmt.Errorf("%s: image %s sha256=%s (want frozen %s)", e.Name, e.Image, imageSHA, want)
		}
		dims, err := matrix.ParseONNXInputDims(modelPath)
		if err != nil {
			return rep, fmt.Errorf("%s: parse ONNX input dims: %w", e.Name, err)
		}
		if err := checkInputContract(dims, e); err != nil {
			return rep, fmt.Errorf("%s: %w", e.Name, err)
		}
		img, err := loadCached(e.Image)
		if err != nil {
			return rep, fmt.Errorf("%s: %w", e.Name, err)
		}
		preSHA, err := preprocessSHA(img, e)
		if err != nil {
			return rep, fmt.Errorf("%s: preprocess digest: %w", e.Name, err)
		}
		preds, masks, maskPixels, outSHA, ms, err := runEngineCase(e, modelPath, img, ortLib)
		if err != nil {
			return rep, fmt.Errorf("%s: %w", e.Name, err)
		}
		b := img.Bounds()
		c := matrix.Case{
			Name:                e.Name,
			Package:             e.Package,
			Task:                e.Task,
			Family:              e.Family,
			Variant:             e.Variant,
			AssetScope:          e.AssetScope,
			ModelPath:           e.ModelRel,
			ModelSHA256:         modelSHA,
			ModelBytes:          modelBytes,
			InputSize:           e.InputSize,
			ConfiguredInputSize: e.ConfiguredInputSize,
			DynamicBatch:        e.DynamicBatch,
			DynamicSpatial:      e.DynamicSpatial,
			OnnxInputDims:       dims,
			ResizeMode:          e.ResizeMode,
			Image:               e.Image,
			ImageSHA256:         imageSHA,
			SourceWidth:         b.Dx(),
			SourceHeight:        b.Dy(),
			PreprocessSHA256:    preSHA,
			Predictions:         preds,
			SegMasks:            masks,
			MaskPixels:          maskPixels,
			OutputSHA256:        outSHA,
			PredictMS:           ms,
		}
		rep.Cases = append(rep.Cases, c)
		fmt.Printf("variantmatrix: %-24s %-14s %-4s input=%4d dims=%v predictions=%d masks=%d predict_ms=%.2f\n",
			e.Name, e.Package, e.Task, e.InputSize, dims, preds, masks, ms)
	}
	if err := matrix.ValidateBasic(&rep); err != nil {
		return rep, fmt.Errorf("generated report failed self-validation: %w", err)
	}
	return rep, nil
}

func checkInputContract(dims []int64, e matrix.ExpectedCase) error {
	if len(dims) != 4 {
		return fmt.Errorf("onnx input dims=%v (want 4 dims)", dims)
	}
	if dims[1] != 3 {
		return fmt.Errorf("onnx input dims=%v (want channel dim 3)", dims)
	}
	wantBatch := int64(1)
	if e.DynamicBatch {
		wantBatch = -1
	}
	if dims[0] != wantBatch {
		return fmt.Errorf("onnx input batch dim=%d (want %d)", dims[0], wantBatch)
	}
	wantHW := int64(e.InputSize)
	if e.DynamicSpatial {
		wantHW = -1
	}
	if dims[2] != wantHW || dims[3] != wantHW {
		return fmt.Errorf("onnx input spatial dims=%v (want %d)", dims[2:], wantHW)
	}
	return nil
}

func preprocessSHA(img image.Image, e matrix.ExpectedCase) (string, error) {
	if e.ResizeMode == "letterbox" {
		data := make([]float32, 3*e.InputSize*e.InputSize)
		if _, err := vision.FillCHWWithLetterbox(data, img, vision.DefaultPreprocessConfig(), e.InputSize); err != nil {
			return "", err
		}
		return hashFloat32(data), nil
	}
	if e.ResizeMode == "torch_bilinear" {
		data, _, _, err := vision.PreprocessSquare(img, e.InputSize, vision.DefaultImageNetPreprocessConfig(), vision.SquareResizeTorchBilinear)
		if err != nil {
			return "", err
		}
		return hashFloat32(data), nil
	}
	return "", fmt.Errorf("unknown resize_mode %q", e.ResizeMode)
}

func runEngineCase(e matrix.ExpectedCase, modelPath string, img image.Image, ortLib string) (predictions, segMasks int, maskPixels uint64, outputSHA string, ms float64, err error) {
	switch e.Package {
	case "vision/yolov11":
		switch e.Task {
		case "det":
			cfg := yolov11.DefaultDetConfig()
			cfg.ModelPath, cfg.OnnxRuntimeLibPath, cfg.InputSize = modelPath, ortLib, e.ConfiguredInputSize
			eng, e2 := yolov11.NewDetEngine(cfg)
			if e2 != nil {
				return 0, 0, 0, "", 0, e2
			}
			defer eng.Destroy()
			start := time.Now()
			res, e2 := eng.Predict(img)
			ms = elapsedMS(start)
			if e2 != nil {
				return 0, 0, 0, "", 0, e2
			}
			return len(res), 0, 0, hashDetYOLO11(res), ms, nil
		case "seg":
			cfg := yolov11.DefaultSegConfig()
			cfg.ModelPath, cfg.OnnxRuntimeLibPath, cfg.InputSize = modelPath, ortLib, e.ConfiguredInputSize
			eng, e2 := yolov11.NewSegEngine(cfg)
			if e2 != nil {
				return 0, 0, 0, "", 0, e2
			}
			defer eng.Destroy()
			start := time.Now()
			res, e2 := eng.Predict(img)
			ms = elapsedMS(start)
			if e2 != nil {
				return 0, 0, 0, "", 0, e2
			}
			return len(res), len(res), countMaskPixelsYOLO11(res), hashSegYOLO11(res), ms, nil
		case "cls":
			cfg := yolov11.DefaultClsConfig()
			cfg.ModelPath, cfg.OnnxRuntimeLibPath, cfg.InputSize = modelPath, ortLib, e.ConfiguredInputSize
			eng, e2 := yolov11.NewClsEngine(cfg)
			if e2 != nil {
				return 0, 0, 0, "", 0, e2
			}
			defer eng.Destroy()
			start := time.Now()
			res, e2 := eng.Predict(img, matrix.ClassificationTopK)
			ms = elapsedMS(start)
			if e2 != nil {
				return 0, 0, 0, "", 0, e2
			}
			return len(res), 0, 0, hashClsYOLO11(res), ms, nil
		case "pose":
			cfg := yolov11.DefaultPoseConfig()
			cfg.ModelPath, cfg.OnnxRuntimeLibPath, cfg.InputSize = modelPath, ortLib, e.ConfiguredInputSize
			eng, e2 := yolov11.NewPoseEngine(cfg)
			if e2 != nil {
				return 0, 0, 0, "", 0, e2
			}
			defer eng.Destroy()
			start := time.Now()
			res, e2 := eng.Predict(img)
			ms = elapsedMS(start)
			if e2 != nil {
				return 0, 0, 0, "", 0, e2
			}
			return len(res), 0, 0, hashPoseYOLO11(res), ms, nil
		case "obb":
			cfg := yolov11.DefaultOBBConfig()
			cfg.ModelPath, cfg.OnnxRuntimeLibPath, cfg.InputSize = modelPath, ortLib, e.ConfiguredInputSize
			eng, e2 := yolov11.NewOBBEngine(cfg)
			if e2 != nil {
				return 0, 0, 0, "", 0, e2
			}
			defer eng.Destroy()
			start := time.Now()
			res, e2 := eng.Predict(img)
			ms = elapsedMS(start)
			if e2 != nil {
				return 0, 0, 0, "", 0, e2
			}
			return len(res), 0, 0, hashOBBYOLO11(res), ms, nil
		}
	case "vision/yolo26":
		switch e.Task {
		case "det":
			cfg := yolo26.DefaultDetConfig()
			cfg.ModelPath, cfg.OnnxRuntimeLibPath, cfg.InputSize = modelPath, ortLib, e.ConfiguredInputSize
			eng, e2 := yolo26.NewDetEngine(cfg)
			if e2 != nil {
				return 0, 0, 0, "", 0, e2
			}
			defer eng.Destroy()
			start := time.Now()
			res, e2 := eng.Predict(img)
			ms = elapsedMS(start)
			if e2 != nil {
				return 0, 0, 0, "", 0, e2
			}
			return len(res), 0, 0, hashDetYOLO26(res), ms, nil
		case "seg":
			cfg := yolo26.DefaultSegConfig()
			cfg.ModelPath, cfg.OnnxRuntimeLibPath, cfg.InputSize = modelPath, ortLib, e.ConfiguredInputSize
			eng, e2 := yolo26.NewSegEngine(cfg)
			if e2 != nil {
				return 0, 0, 0, "", 0, e2
			}
			defer eng.Destroy()
			start := time.Now()
			res, e2 := eng.Predict(img)
			ms = elapsedMS(start)
			if e2 != nil {
				return 0, 0, 0, "", 0, e2
			}
			return len(res), len(res), countMaskPixelsYOLO26(res), hashSegYOLO26(res), ms, nil
		case "cls":
			cfg := yolo26.DefaultClsConfig()
			cfg.ModelPath, cfg.OnnxRuntimeLibPath, cfg.InputSize = modelPath, ortLib, e.ConfiguredInputSize
			eng, e2 := yolo26.NewClsEngine(cfg)
			if e2 != nil {
				return 0, 0, 0, "", 0, e2
			}
			defer eng.Destroy()
			start := time.Now()
			res, e2 := eng.Predict(img, matrix.ClassificationTopK)
			ms = elapsedMS(start)
			if e2 != nil {
				return 0, 0, 0, "", 0, e2
			}
			return len(res), 0, 0, hashClsYOLO26(res), ms, nil
		case "pose":
			cfg := yolo26.DefaultPoseConfig()
			cfg.ModelPath, cfg.OnnxRuntimeLibPath, cfg.InputSize = modelPath, ortLib, e.ConfiguredInputSize
			eng, e2 := yolo26.NewPoseEngine(cfg)
			if e2 != nil {
				return 0, 0, 0, "", 0, e2
			}
			defer eng.Destroy()
			start := time.Now()
			res, e2 := eng.Predict(img)
			ms = elapsedMS(start)
			if e2 != nil {
				return 0, 0, 0, "", 0, e2
			}
			return len(res), 0, 0, hashPoseYOLO26(res), ms, nil
		case "obb":
			cfg := yolo26.DefaultOBBConfig()
			cfg.ModelPath, cfg.OnnxRuntimeLibPath, cfg.InputSize = modelPath, ortLib, e.ConfiguredInputSize
			eng, e2 := yolo26.NewOBBEngine(cfg)
			if e2 != nil {
				return 0, 0, 0, "", 0, e2
			}
			defer eng.Destroy()
			start := time.Now()
			res, e2 := eng.Predict(img)
			ms = elapsedMS(start)
			if e2 != nil {
				return 0, 0, 0, "", 0, e2
			}
			return len(res), 0, 0, hashOBBYOLO26(res), ms, nil
		}
	case "vision/rfdetr":
		if e.Task == "seg" {
			cfg := rfdetr.DefaultSegConfig()
			cfg.ModelPath, cfg.OnnxRuntimeLibPath, cfg.InputSize = modelPath, ortLib, e.ConfiguredInputSize
			eng, e2 := rfdetr.NewSegEngine(cfg)
			if e2 != nil {
				return 0, 0, 0, "", 0, e2
			}
			defer eng.Destroy()
			start := time.Now()
			res, e2 := eng.Predict(img)
			ms = elapsedMS(start)
			if e2 != nil {
				return 0, 0, 0, "", 0, e2
			}
			return len(res), len(res), countMaskPixelsRFDETR(res), hashSegRFDETR(res), ms, nil
		}
	}
	return 0, 0, 0, "", 0, fmt.Errorf("unsupported case package/task %s/%s", e.Package, e.Task)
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

func hashSegYOLO11(res []yolov11.SegResult) string {
	lines := make([]string, len(res))
	for i, r := range res {
		lines[i] = fmt.Sprintf("%d|%.6f|%d,%d,%d,%d|%s", r.ClassID, r.Score, r.Box.Min.X, r.Box.Min.Y, r.Box.Max.X, r.Box.Max.Y, hashGray(r.Mask))
	}
	return hashStrings(lines)
}

func hashClsYOLO11(res []yolov11.ClassResult) string {
	lines := make([]string, len(res))
	for i, r := range res {
		lines[i] = fmt.Sprintf("%d|%.6f", r.ClassID, r.Score)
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

func hashOBBYOLO11(res []yolov11.OBBResult) string {
	lines := make([]string, len(res))
	for i, r := range res {
		lines[i] = fmt.Sprintf("%d|%.6f|%v|%d,%d|%.6f", r.ClassID, r.Score, r.Corners, r.Center.X, r.Center.Y, r.Angle)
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

func hashSegYOLO26(res []yolo26.SegResult) string {
	lines := make([]string, len(res))
	for i, r := range res {
		lines[i] = fmt.Sprintf("%d|%.6f|%d,%d,%d,%d|%s", r.ClassID, r.Score, r.Box.Min.X, r.Box.Min.Y, r.Box.Max.X, r.Box.Max.Y, hashGray(r.Mask))
	}
	return hashStrings(lines)
}

func hashClsYOLO26(res []yolo26.ClassResult) string {
	lines := make([]string, len(res))
	for i, r := range res {
		lines[i] = fmt.Sprintf("%d|%.6f", r.ClassID, r.Score)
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

func hashOBBYOLO26(res []yolo26.OBBResult) string {
	lines := make([]string, len(res))
	for i, r := range res {
		lines[i] = fmt.Sprintf("%d|%.6f|%v|%d,%d|%.6f", r.ClassID, r.Score, r.Corners, r.Center.X, r.Center.Y, r.Angle)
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

func countMaskPixelsRFDETR(res []rfdetr.SegResult) uint64 {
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
	for _, v := range mask.Pix {
		if v != 0 {
			n++
		}
	}
	return n
}
