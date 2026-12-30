// Command visionreg emits a Phase 24 real-model vision regression report covering
// the new ONNX graph-contract preflight and Depth-Anything-3 static-shape checks.
package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"image"
	"image/color"
	_ "image/jpeg"
	_ "image/png"
	"math"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/DavidSche/raven-onnxruntime/vision/depth_anything3"
	"github.com/DavidSche/raven-onnxruntime/vision/sam2"
	"github.com/DavidSche/raven-onnxruntime/vision/sam3"
)

const (
	schemaVersion = "m24-vision-regression-v1"
	toolName      = "tools/vlm_m24/visionreg"
)

type modelFile struct {
	Role   string `json:"role"`
	Path   string `json:"path"`
	SHA256 string `json:"sha256"`
	Bytes  int64  `json:"bytes"`
}

type caseResult struct {
	Name             string      `json:"name"`
	Package          string      `json:"package"`
	Task             string      `json:"task"`
	Mode             string      `json:"mode"`
	ModelPath        string      `json:"model_path"`
	ModelFiles       []modelFile `json:"model_files"`
	Input            string      `json:"input"`
	InputSHA256      string      `json:"input_sha256"`
	SourceWidth      int         `json:"source_width"`
	SourceHeight     int         `json:"source_height"`
	OutputWidth      int         `json:"output_width"`
	OutputHeight     int         `json:"output_height"`
	DepthPixels      int         `json:"depth_pixels"`
	ConfidencePixels int         `json:"confidence_pixels"`
	MaskPixels       int         `json:"mask_pixels"`
	MaskNonzero      int         `json:"mask_nonzero"`
	Score            float64     `json:"score"`
	OutputSHA256     string      `json:"output_sha256"`
	RejectKind       string      `json:"reject_kind"`
	Error            string      `json:"error"`
	PredictMS        float64     `json:"predict_ms"`
}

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

func main() {
	modelsRoot := flag.String("models", "models", "models root directory")
	examplesRoot := flag.String("examples", "examples", "examples directory")
	ortLib := flag.String("ort-lib", os.Getenv("RAVEN_ORT_LIB_PATH"), "path to onnxruntime shared library (defaults to RAVEN_ORT_LIB_PATH)")
	outPath := flag.String("out", "tools/vlm_m5/out/phase24_vision_regression.json", "output report path")
	flag.Parse()
	if strings.TrimSpace(*ortLib) == "" {
		fmt.Fprintln(os.Stderr, "visionreg: -ort-lib is required (or set RAVEN_ORT_LIB_PATH)")
		os.Exit(2)
	}
	rep, err := buildReport(*modelsRoot, *examplesRoot, *ortLib)
	if err != nil {
		fmt.Fprintf(os.Stderr, "visionreg: %v\n", err)
		os.Exit(1)
	}
	data, err := json.MarshalIndent(rep, "", "  ")
	if err != nil {
		fmt.Fprintf(os.Stderr, "visionreg: marshal: %v\n", err)
		os.Exit(1)
	}
	data = append(data, '\n')
	if err := os.MkdirAll(filepath.Dir(*outPath), 0o755); err != nil {
		fmt.Fprintf(os.Stderr, "visionreg: mkdir: %v\n", err)
		os.Exit(1)
	}
	if err := os.WriteFile(*outPath, data, 0o644); err != nil {
		fmt.Fprintf(os.Stderr, "visionreg: write %s: %v\n", *outPath, err)
		os.Exit(1)
	}
	fmt.Printf("visionreg: wrote %s schema=%s cases=%d bytes=%d\n", *outPath, rep.SchemaVersion, len(rep.Cases), len(data))
}

func buildReport(modelsRoot, examplesRoot, ortLib string) (*report, error) {
	rep := &report{
		SchemaVersion: schemaVersion,
		Tool:          toolName,
		GeneratedAt:   time.Now().UTC().Format(time.RFC3339),
		ModelsRoot:    filepath.ToSlash(modelsRoot),
		ExamplesRoot:  filepath.ToSlash(examplesRoot),
		ORTLibrary:    filepath.ToSlash(ortLib),
		KnownLimitations: []string{
			"EfficientSAM3 real-model inference is not covered because models/efficientsam3 assets are not shipped; path resolution and graph-contract preflight are covered by unit tests only.",
			"Depth-Anything-3 non-square inputs remain rejected against the shipped static 518x518 model; only native 518x518 inputs execute.",
			"Legacy models/sam3 assets use tensor names incompatible with the SAM3 engine contract and are rejected at preflight; models/sam31 is the matching SAM3.1 asset.",
		},
	}

	da3, err := addDA3Cases(rep, modelsRoot, examplesRoot, ortLib)
	if err != nil {
		return nil, err
	}
	rep.Cases = append(rep.Cases, da3...)

	sam2Cases, err := addSAM2Case(rep, modelsRoot, examplesRoot, ortLib)
	if err != nil {
		return nil, err
	}
	rep.Cases = append(rep.Cases, sam2Cases...)

	sam3Cases, err := addSAM3Cases(rep, modelsRoot, examplesRoot, ortLib)
	if err != nil {
		return nil, err
	}
	rep.Cases = append(rep.Cases, sam3Cases...)
	return rep, nil
}

func addDA3Cases(rep *report, modelsRoot, examplesRoot, ortLib string) ([]caseResult, error) {
	modelRel := filepath.Join("da3-small", "da3-small_518x518.onnx")
	modelPath := filepath.Join(modelsRoot, modelRel)
	files, err := collectModelFiles(modelsRoot, []modelFileSpec{{"model", modelRel}})
	if err != nil {
		return nil, err
	}
	cfg := depth_anything3.DefaultConfig()
	cfg.ModelPath = modelPath
	cfg.OnnxRuntimeLibPath = ortLib
	eng, err := depth_anything3.NewEngine(cfg)
	if err != nil {
		return nil, fmt.Errorf("da3 NewEngine: %w", err)
	}
	defer eng.Destroy()

	square := image.NewRGBA(image.Rect(0, 0, 518, 518))
	for y := 0; y < 518; y++ {
		for x := 0; x < 518; x++ {
			square.SetRGBA(x, y, color.RGBA{uint8(x), uint8(y), uint8((x + y) / 2), 255})
		}
	}
	t0 := time.Now()
	res, err := eng.Predict(square)
	predictMS := float64(time.Since(t0).Microseconds()) / 1000.0
	if err != nil {
		return nil, fmt.Errorf("da3 square Predict: %w", err)
	}
	if res == nil || len(res.Depth) == 0 || len(res.Depth) != len(res.Confidence) {
		return nil, fmt.Errorf("da3 square Predict returned invalid depth/confidence lengths")
	}
	if res.Width != 518 || res.Height != 518 {
		return nil, fmt.Errorf("da3 square Predict dims=%dx%d (want 518x518)", res.Width, res.Height)
	}
	for i, v := range res.Depth {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) || math.IsNaN(float64(res.Confidence[i])) || math.IsInf(float64(res.Confidence[i]), 0) {
			return nil, fmt.Errorf("da3 square Predict non-finite value at index %d", i)
		}
	}
	okCase := caseResult{
		Name:             "da3_square_static_ok",
		Package:          "vision/depth_anything3",
		Task:             "depth",
		Mode:             "ok",
		ModelPath:        filepath.ToSlash(modelPath),
		ModelFiles:       files,
		Input:            "generated_gradient_518x518",
		InputSHA256:      sha256Hex(square.Pix),
		SourceWidth:      518,
		SourceHeight:     518,
		OutputWidth:      res.Width,
		OutputHeight:     res.Height,
		DepthPixels:      len(res.Depth),
		ConfidencePixels: len(res.Confidence),
		OutputSHA256:     sha256Float32s(res.Depth, res.Confidence),
		PredictMS:        predictMS,
	}

	img, err := loadExampleImage(examplesRoot, "test.png")
	if err != nil {
		return nil, err
	}
	imgBytes, err := os.ReadFile(filepath.Join(examplesRoot, "test.png"))
	if err != nil {
		return nil, err
	}
	b := img.Bounds()
	t0 = time.Now()
	_, err = eng.Predict(img)
	predictMS = float64(time.Since(t0).Microseconds()) / 1000.0
	if err == nil {
		return nil, fmt.Errorf("da3 test.png Predict unexpectedly succeeded")
	}
	if !errors.Is(err, depth_anything3.ErrStaticInputMismatch) {
		return nil, fmt.Errorf("da3 test.png Predict error is not ErrStaticInputMismatch: %w", err)
	}
	rejected := caseResult{
		Name:         "da3_nonsquare_rejected",
		Package:      "vision/depth_anything3",
		Task:         "depth",
		Mode:         "rejected",
		ModelPath:    filepath.ToSlash(modelPath),
		ModelFiles:   files,
		Input:        "test.png",
		InputSHA256:  sha256Hex(imgBytes),
		SourceWidth:  b.Dx(),
		SourceHeight: b.Dy(),
		RejectKind:   "static_input_mismatch",
		Error:        err.Error(),
		PredictMS:    predictMS,
	}
	return []caseResult{okCase, rejected}, nil
}

func addSAM2Case(rep *report, modelsRoot, examplesRoot, ortLib string) ([]caseResult, error) {
	dirRel := "sam2"
	files, err := collectModelFiles(modelsRoot, []modelFileSpec{
		{"encoder", filepath.Join(dirRel, "vision_encoder.onnx")},
		{"decoder", filepath.Join(dirRel, "prompt_encoder_mask_decoder.onnx")},
	})
	if err != nil {
		return nil, err
	}
	img, imgBytes, err := loadExampleImageBytes(examplesRoot, "person.jpg")
	if err != nil {
		return nil, err
	}
	b := img.Bounds()
	cfg := sam2.DefaultConfig()
	cfg.ModelPath = filepath.Join(modelsRoot, dirRel)
	cfg.OnnxRuntimeLibPath = ortLib
	eng, err := sam2.NewEngine(cfg)
	if err != nil {
		return nil, fmt.Errorf("sam2 NewEngine: %w", err)
	}
	defer eng.Destroy()
	t0 := time.Now()
	ctx, err := eng.EncodeImage(img)
	if err != nil {
		return nil, fmt.Errorf("sam2 EncodeImage: %w", err)
	}
	encodeMS := float64(time.Since(t0).Microseconds()) / 1000.0
	defer ctx.Destroy()
	t0 = time.Now()
	res, err := ctx.DecodeRaw([]sam2.Point{{X: 320, Y: 240, Label: sam2.LabelForeground}})
	predictMS := float64(time.Since(t0).Microseconds()) / 1000.0
	if err != nil {
		return nil, fmt.Errorf("sam2 DecodeRaw: %w", err)
	}
	if res == nil {
		return nil, fmt.Errorf("sam2 DecodeRaw returned nil result")
	}
	if len(res.Mask) != b.Dx()*b.Dy() || res.Width != b.Dx() || res.Height != b.Dy() {
		return nil, fmt.Errorf("sam2 DecodeRaw result dims=%dx%d mask=%d (want %dx%d mask=%d)", res.Width, res.Height, len(res.Mask), b.Dx(), b.Dy(), b.Dx()*b.Dy())
	}
	nonzero, err := countNonzero(res.Mask)
	if err != nil {
		return nil, err
	}
	if nonzero == 0 {
		return nil, fmt.Errorf("sam2 DecodeRaw mask is empty")
	}
	return []caseResult{{
		Name:         "sam2_person_point",
		Package:      "vision/sam2",
		Task:         "segment",
		Mode:         "ok",
		ModelPath:    filepath.ToSlash(filepath.Join(modelsRoot, dirRel)),
		ModelFiles:   files,
		Input:        "person.jpg",
		InputSHA256:  sha256Hex(imgBytes),
		SourceWidth:  b.Dx(),
		SourceHeight: b.Dy(),
		OutputWidth:  res.Width,
		OutputHeight: res.Height,
		MaskPixels:   len(res.Mask),
		MaskNonzero:  nonzero,
		Score:        float64(res.Score),
		OutputSHA256: sha256Hex(res.Mask),
		PredictMS:    encodeMS + predictMS,
	}}, nil
}

func addSAM3Cases(rep *report, modelsRoot, examplesRoot, ortLib string) ([]caseResult, error) {
	legacyFiles, err := collectModelFiles(modelsRoot, []modelFileSpec{
		{"vision_encoder", filepath.Join("sam3", "sam3_image_encoder.onnx")},
		{"text_encoder", filepath.Join("sam3", "sam3_language_encoder.onnx")},
		{"decoder", filepath.Join("sam3", "sam3_decoder.onnx")},
	})
	if err != nil {
		return nil, err
	}
	legacyCfg := sam3.DefaultConfig()
	legacyCfg.ModelPath = filepath.Join(modelsRoot, "sam3")
	legacyCfg.OnnxRuntimeLibPath = ortLib
	_, legacyErr := sam3.NewEngine(legacyCfg)
	if legacyErr == nil {
		return nil, fmt.Errorf("legacy models/sam3 unexpectedly passed contract preflight")
	}
	if !strings.Contains(legacyErr.Error(), "vision encoder model contract mismatch") {
		return nil, fmt.Errorf("legacy models/sam3 error missing contract mismatch prefix: %v", legacyErr)
	}
	legacy := caseResult{
		Name:       "sam3_legacy_rejected",
		Package:    "vision/sam3",
		Task:       "contract",
		Mode:       "rejected",
		ModelPath:  filepath.ToSlash(filepath.Join(modelsRoot, "sam3")),
		ModelFiles: legacyFiles,
		RejectKind: "graph_contract_mismatch",
		Error:      legacyErr.Error(),
	}

	sam31DirRel := "sam31"
	sam31Files, err := collectModelFiles(modelsRoot, []modelFileSpec{
		{"vision_encoder", filepath.Join(sam31DirRel, "sam31_vision_encoder.onnx")},
		{"text_encoder", filepath.Join(sam31DirRel, "sam31_text_encoder.onnx")},
		{"decoder", filepath.Join(sam31DirRel, "sam31_decoder.onnx")},
	})
	if err != nil {
		return nil, err
	}
	img, imgBytes, err := loadExampleImageBytes(examplesRoot, "person.jpg")
	if err != nil {
		return nil, err
	}
	b := img.Bounds()
	cfg := sam3.DefaultConfig()
	cfg.ModelPath = filepath.Join(modelsRoot, sam31DirRel)
	cfg.OnnxRuntimeLibPath = ortLib
	eng, err := sam3.NewEngine(cfg)
	if err != nil {
		return nil, fmt.Errorf("sam31 NewEngine: %w", err)
	}
	defer eng.Destroy()
	t0 := time.Now()
	ctx, err := eng.EncodeImage(img)
	if err != nil {
		return nil, fmt.Errorf("sam31 EncodeImage: %w", err)
	}
	encodeMS := float64(time.Since(t0).Microseconds()) / 1000.0
	defer ctx.Destroy()
	boxPoints := []sam3.Point{
		{X: 300, Y: 80, Label: sam3.LabelPosBox},
		{X: 650, Y: 700, Label: sam3.LabelPosBox},
	}
	t0 = time.Now()
	res, err := ctx.DecodeRaw(boxPoints)
	predictMS := float64(time.Since(t0).Microseconds()) / 1000.0
	if err != nil {
		return nil, fmt.Errorf("sam31 DecodeRaw: %w", err)
	}
	if res == nil {
		return nil, fmt.Errorf("sam31 DecodeRaw returned nil result")
	}
	if len(res.Mask) != b.Dx()*b.Dy() || res.Width != b.Dx() || res.Height != b.Dy() {
		return nil, fmt.Errorf("sam31 DecodeRaw result dims=%dx%d mask=%d (want %dx%d mask=%d)", res.Width, res.Height, len(res.Mask), b.Dx(), b.Dy(), b.Dx()*b.Dy())
	}
	nonzero, err := countNonzero(res.Mask)
	if err != nil {
		return nil, err
	}
	if nonzero == 0 {
		return nil, fmt.Errorf("sam31 DecodeRaw mask is empty")
	}
	ok := caseResult{
		Name:         "sam31_person_box",
		Package:      "vision/sam3",
		Task:         "segment",
		Mode:         "ok",
		ModelPath:    filepath.ToSlash(filepath.Join(modelsRoot, sam31DirRel)),
		ModelFiles:   sam31Files,
		Input:        "person.jpg",
		InputSHA256:  sha256Hex(imgBytes),
		SourceWidth:  b.Dx(),
		SourceHeight: b.Dy(),
		OutputWidth:  res.Width,
		OutputHeight: res.Height,
		MaskPixels:   len(res.Mask),
		MaskNonzero:  nonzero,
		Score:        float64(res.Score),
		OutputSHA256: sha256Hex(res.Mask),
		PredictMS:    encodeMS + predictMS,
	}
	return []caseResult{legacy, ok}, nil
}

type modelFileSpec struct {
	role string
	rel  string
}

func collectModelFiles(modelsRoot string, specs []modelFileSpec) ([]modelFile, error) {
	files := make([]modelFile, 0, len(specs))
	for _, spec := range specs {
		path := filepath.Join(modelsRoot, spec.rel)
		data, err := os.ReadFile(path)
		if err != nil {
			return nil, fmt.Errorf("read model file %s: %w", path, err)
		}
		files = append(files, modelFile{
			Role:   spec.role,
			Path:   filepath.ToSlash(path),
			SHA256: sha256Hex(data),
			Bytes:  int64(len(data)),
		})
	}
	return files, nil
}

func loadExampleImage(examplesRoot, name string) (image.Image, error) {
	img, _, err := loadExampleImageBytes(examplesRoot, name)
	if err != nil {
		return nil, err
	}
	return img, nil
}

func loadExampleImageBytes(examplesRoot, name string) (image.Image, []byte, error) {
	path := filepath.Join(examplesRoot, name)
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, nil, fmt.Errorf("read %s: %w", path, err)
	}
	img, _, err := image.Decode(bytes.NewReader(data))
	if err != nil {
		return nil, nil, fmt.Errorf("decode %s: %w", path, err)
	}
	return img, data, nil
}

func countNonzero(mask []uint8) (int, error) {
	n := 0
	for i, v := range mask {
		if v != 0 && v != 255 {
			return 0, fmt.Errorf("mask value %d at index %d is not 0 or 255", v, i)
		}
		if v != 0 {
			n++
		}
	}
	return n, nil
}

func sha256Hex(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

func sha256Float32s(groups ...[]float32) string {
	h := sha256.New()
	var buf [4]byte
	for _, group := range groups {
		for _, v := range group {
			binary.LittleEndian.PutUint32(buf[:], math.Float32bits(v))
			_, _ = h.Write(buf[:])
		}
	}
	return hex.EncodeToString(h.Sum(nil))
}
