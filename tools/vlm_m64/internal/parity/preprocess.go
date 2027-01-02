package parity

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"image"
	"image/color"
	_ "image/png"
	"math"
	"os"
	"path/filepath"
	"strings"

	"github.com/DavidSche/raven-onnxruntime/vision/vlm/imageproc"
)

const officialCNNContractSHA = "81aa4b361feef89ee82793e759b45a5e5f82d703420dec7ff66570d309d34864"

type m1GoldenFile struct {
	Processor struct {
		MinPixels int `json:"min_pixels"`
		MaxPixels int `json:"max_pixels"`
	} `json:"processor"`
	Cases []struct {
		ID            string   `json:"id"`
		ImageID       string   `json:"image_id"`
		ImageGridTHW  [][3]int `json:"image_grid_thw"`
		NImageTokens  int      `json:"n_image_tokens"`
		NVisualTokens int      `json:"n_visual_tokens"`
		PixelShape    [2]int   `json:"pixel_values_shape"`
		PixelSHA      string   `json:"pixel_values_sha256"`
		Image         struct {
			File   string `json:"file"`
			SHA256 string `json:"sha256"`
			Width  int    `json:"width"`
			Height int    `json:"height"`
		} `json:"image"`
	} `json:"cases"`
}

type imageprocGoldenFile struct {
	ResizeCases []struct {
		ID           string `json:"id"`
		Source       string `json:"source"`
		SourceWidth  int    `json:"source_width"`
		SourceHeight int    `json:"source_height"`
		TargetWidth  int    `json:"target_width"`
		TargetHeight int    `json:"target_height"`
		RGBBytes     int    `json:"rgb_bytes"`
		RGBSHA       string `json:"rgb_sha256"`
	} `json:"resize_cases"`
	SmartCases []struct {
		InputHeight    int     `json:"input_height"`
		InputWidth     int     `json:"input_width"`
		Factor         int     `json:"factor"`
		MinPixels      int     `json:"min_pixels"`
		MaxPixels      int     `json:"max_pixels"`
		ExpectedHeight *int    `json:"expected_height"`
		ExpectedWidth  *int    `json:"expected_width"`
		Error          *string `json:"error"`
	} `json:"smart_resize_cases"`
	CNNCases []struct {
		ID               string `json:"id"`
		Source           string `json:"source"`
		SourceWidth      int    `json:"source_width"`
		SourceHeight     int    `json:"source_height"`
		CNNImageSize     int    `json:"cnn_image_size"`
		Shape            [4]int `json:"shape"`
		Float32Bytes     int    `json:"float32_bytes"`
		SHA256Float32CHW string `json:"sha256_float32_chw"`
	} `json:"cnn_cases"`
}

type preprocessEdgesFile struct {
	SchemaVersion   string `json:"schema_version"`
	SmartResizeCase []struct {
		ID             string `json:"id"`
		InputHeight    int    `json:"input_height"`
		InputWidth     int    `json:"input_width"`
		MinPixels      int    `json:"min_pixels"`
		MaxPixels      int    `json:"max_pixels"`
		ExpectedHeight *int   `json:"expected_height"`
		ExpectedWidth  *int   `json:"expected_width"`
		ErrorContains  string `json:"error_contains"`
	} `json:"smart_resize_cases"`
}

// EvaluatePreprocess recomputes every frozen image preprocessing parity group
// from committed fixtures and images using vision/vlm/imageproc.
func EvaluatePreprocess(repoRoot string) (PreprocessSection, error) {
	var out PreprocessSection
	var err error
	if out.M1LegacyProcess, err = evaluateM1Golden(repoRoot, m1GoldenRel, true); err != nil {
		return out, err
	}
	if out.M1ManifestProcess, err = evaluateM1Golden(repoRoot, m1ManifestPromptRel, false); err != nil {
		return out, err
	}
	imageprocRaw, err := readLimitedFile(filepath.Join(repoRoot, filepath.FromSlash(imageprocGoldenRel)), maxInputFileBytes)
	if err != nil {
		return out, fmt.Errorf("read imageproc golden: %w", err)
	}
	var golden imageprocGoldenFile
	if err := json.Unmarshal(imageprocRaw, &golden); err != nil {
		return out, fmt.Errorf("parse imageproc golden: %w", err)
	}
	if len(golden.ResizeCases) == 0 || len(golden.SmartCases) == 0 || len(golden.CNNCases) == 0 {
		return out, fmt.Errorf("imageproc golden has empty case group")
	}
	if out.BicubicResize, err = evaluateBicubic(repoRoot, golden); err != nil {
		return out, err
	}
	if out.SmartResize, err = evaluateSmartResize(repoRoot, golden); err != nil {
		return out, err
	}
	if out.CNN, err = evaluateCNN(repoRoot, golden); err != nil {
		return out, err
	}
	return out, nil
}

func evaluateM1Golden(repoRoot, rel string, legacy bool) (CheckSummary, error) {
	var out CheckSummary
	raw, err := readLimitedFile(filepath.Join(repoRoot, filepath.FromSlash(rel)), maxInputFileBytes)
	if err != nil {
		return out, fmt.Errorf("read %s: %w", rel, err)
	}
	var golden m1GoldenFile
	if err := json.Unmarshal(raw, &golden); err != nil {
		return out, fmt.Errorf("parse %s: %w", rel, err)
	}
	if len(golden.Cases) == 0 {
		return out, fmt.Errorf("%s has no cases", rel)
	}
	cfg := imageproc.DefaultConfig()
	if legacy {
		cfg.MinPixels = 65536
		cfg.MaxPixels = 16777216
	} else {
		if golden.Processor.MinPixels != cfg.MinPixels || golden.Processor.MaxPixels != cfg.MaxPixels {
			return out, fmt.Errorf("%s processor limits min=%d max=%d want default min=%d max=%d",
				rel, golden.Processor.MinPixels, golden.Processor.MaxPixels, cfg.MinPixels, cfg.MaxPixels)
		}
	}
	if err := cfg.Validate(); err != nil {
		return out, fmt.Errorf("%s config invalid: %w", rel, err)
	}
	type cached struct {
		proc *imageproc.Processed
		sha  string
	}
	cache := make(map[string]cached)
	lines := make([]string, 0, len(golden.Cases))
	for _, tc := range golden.Cases {
		imgRel := filepath.ToSlash(filepath.Join("tools", "vlm_m1", "fixtures", filepath.FromSlash(tc.Image.File)))
		imgPath := filepath.Join(repoRoot, filepath.FromSlash(imgRel))
		rawImg, err := os.ReadFile(imgPath)
		if err != nil {
			return out, fmt.Errorf("%s case %s read image: %w", rel, tc.ID, err)
		}
		if got := sha256Hex(rawImg); got != tc.Image.SHA256 {
			return out, fmt.Errorf("%s case %s image sha256=%s want %s", rel, tc.ID, got, tc.Image.SHA256)
		}
		c, ok := cache[imgPath]
		if !ok {
			img, err := decodePNGFile(imgPath)
			if err != nil {
				return out, fmt.Errorf("%s case %s: %w", rel, tc.ID, err)
			}
			proc, err := imageproc.Process(img, cfg)
			if err != nil {
				return out, fmt.Errorf("%s case %s Process: %w", rel, tc.ID, err)
			}
			c = cached{proc: proc, sha: sha256Float32LE(proc.PixelValues)}
			cache[imgPath] = c
		}
		if len(tc.ImageGridTHW) != 1 {
			return out, fmt.Errorf("%s case %s has %d grids, want 1", rel, tc.ID, len(tc.ImageGridTHW))
		}
		grid := c.proc.ImageGrid.THW()
		if grid != tc.ImageGridTHW[0] {
			return out, fmt.Errorf("%s case %s grid=%v want %v", rel, tc.ID, grid, tc.ImageGridTHW[0])
		}
		if c.proc.SourceWidth != tc.Image.Width || c.proc.SourceHeight != tc.Image.Height {
			return out, fmt.Errorf("%s case %s source=%dx%d want %dx%d", rel, tc.ID, c.proc.SourceWidth, c.proc.SourceHeight, tc.Image.Width, tc.Image.Height)
		}
		vt, err := c.proc.ImageGrid.VisualTokens(cfg.MergeSize)
		if err != nil {
			return out, fmt.Errorf("%s case %s VisualTokens: %w", rel, tc.ID, err)
		}
		if vt != tc.NVisualTokens || tc.NImageTokens != tc.NVisualTokens {
			return out, fmt.Errorf("%s case %s visual tokens=%d image tokens=%d want %d", rel, tc.ID, vt, tc.NImageTokens, tc.NVisualTokens)
		}
		if c.proc.PatchRows() != tc.PixelShape[0] || c.proc.FeatureSize() != tc.PixelShape[1] {
			return out, fmt.Errorf("%s case %s pixel shape=[%d %d] want %v", rel, tc.ID, c.proc.PatchRows(), c.proc.FeatureSize(), tc.PixelShape)
		}
		if len(c.proc.PixelValues) != tc.PixelShape[0]*tc.PixelShape[1] {
			return out, fmt.Errorf("%s case %s pixel len=%d want %d", rel, tc.ID, len(c.proc.PixelValues), tc.PixelShape[0]*tc.PixelShape[1])
		}
		if c.sha != tc.PixelSHA {
			return out, fmt.Errorf("%s case %s pixel sha=%s want %s", rel, tc.ID, c.sha, tc.PixelSHA)
		}
		lines = append(lines, fmt.Sprintf("%s|%d,%d,%d|%d,%d|%s", tc.ID, grid[0], grid[1], grid[2], tc.PixelShape[0], tc.PixelShape[1], c.sha))
		out.Cases++
		out.Passed++
	}
	out.DigestSHA256 = digestLines(lines)
	return out, nil
}

func evaluateBicubic(repoRoot string, golden imageprocGoldenFile) (CheckSummary, error) {
	var out CheckSummary
	cache := make(map[string]*imageproc.RGBImage)
	lines := make([]string, 0, len(golden.ResizeCases))
	for _, tc := range golden.ResizeCases {
		src, ok := cache[tc.Source]
		if !ok {
			srcPath := filepath.Join(repoRoot, filepath.FromSlash(tc.Source))
			img, err := decodePNGFile(srcPath)
			if err != nil {
				return out, fmt.Errorf("resize %s: %w", tc.ID, err)
			}
			rgb, err := imageproc.ToRGB(img)
			if err != nil {
				return out, fmt.Errorf("resize %s ToRGB: %w", tc.ID, err)
			}
			if rgb.Width != tc.SourceWidth || rgb.Height != tc.SourceHeight {
				return out, fmt.Errorf("resize %s source=%dx%d want %dx%d", tc.ID, rgb.Width, rgb.Height, tc.SourceWidth, tc.SourceHeight)
			}
			cache[tc.Source] = rgb
			src = rgb
		}
		resized, err := imageproc.ResizeBicubic(src, tc.TargetWidth, tc.TargetHeight)
		if err != nil {
			return out, fmt.Errorf("resize %s: %w", tc.ID, err)
		}
		if resized.Width != tc.TargetWidth || resized.Height != tc.TargetHeight {
			return out, fmt.Errorf("resize %s size=%dx%d want %dx%d", tc.ID, resized.Width, resized.Height, tc.TargetWidth, tc.TargetHeight)
		}
		if len(resized.Pix) != tc.RGBBytes {
			return out, fmt.Errorf("resize %s rgb bytes=%d want %d", tc.ID, len(resized.Pix), tc.RGBBytes)
		}
		sha := sha256Hex(resized.Pix)
		if sha != tc.RGBSHA {
			return out, fmt.Errorf("resize %s rgb sha=%s want %s", tc.ID, sha, tc.RGBSHA)
		}
		lines = append(lines, fmt.Sprintf("%s|%dx%d|%s", tc.ID, resized.Width, resized.Height, sha))
		out.Cases++
		out.Passed++
	}
	out.DigestSHA256 = digestLines(lines)
	return out, nil
}

func evaluateSmartResize(repoRoot string, golden imageprocGoldenFile) (SmartSummary, error) {
	var out SmartSummary
	lines := make([]string, 0, len(golden.SmartCases))
	for _, tc := range golden.SmartCases {
		cfg := imageproc.DefaultConfig()
		cfg.MinPixels = tc.MinPixels
		cfg.MaxPixels = tc.MaxPixels
		if tc.Factor != cfg.SmartResizeFactor {
			return out, fmt.Errorf("smart resize factor=%d want %d", tc.Factor, cfg.SmartResizeFactor)
		}
		gotH, gotW, err := imageproc.SmartResize(tc.InputHeight, tc.InputWidth, cfg)
		if tc.Error != nil {
			if err == nil {
				return out, fmt.Errorf("smart resize %dx%d expected error %q", tc.InputHeight, tc.InputWidth, *tc.Error)
			}
			if !strings.Contains(err.Error(), *tc.Error) {
				return out, fmt.Errorf("smart resize %dx%d error=%q want contains %q", tc.InputHeight, tc.InputWidth, err.Error(), *tc.Error)
			}
			lines = append(lines, fmt.Sprintf("golden:%dx%d|%d|%d,%d|err:%s", tc.InputHeight, tc.InputWidth, tc.Factor, tc.MinPixels, tc.MaxPixels, *tc.Error))
			out.Passed++
			continue
		}
		if err != nil {
			return out, fmt.Errorf("smart resize %dx%d: %w", tc.InputHeight, tc.InputWidth, err)
		}
		if tc.ExpectedHeight == nil || tc.ExpectedWidth == nil {
			return out, fmt.Errorf("smart resize %dx%d missing expected dimensions", tc.InputHeight, tc.InputWidth)
		}
		if gotH != *tc.ExpectedHeight || gotW != *tc.ExpectedWidth {
			return out, fmt.Errorf("smart resize %dx%d=%dx%d want %dx%d", tc.InputHeight, tc.InputWidth, gotH, gotW, *tc.ExpectedHeight, *tc.ExpectedWidth)
		}
		lines = append(lines, fmt.Sprintf("golden:%dx%d|%d|%d,%d|%dx%d", tc.InputHeight, tc.InputWidth, tc.Factor, tc.MinPixels, tc.MaxPixels, gotH, gotW))
		out.GoldenCases++
		out.Passed++
	}

	edgesRaw, err := readLimitedFile(filepath.Join(repoRoot, filepath.FromSlash(preprocessEdgesRel)), maxInputFileBytes)
	if err != nil {
		return out, fmt.Errorf("read preprocess edges: %w", err)
	}
	var edges preprocessEdgesFile
	if err := json.Unmarshal(edgesRaw, &edges); err != nil {
		return out, fmt.Errorf("parse preprocess edges: %w", err)
	}
	if edges.SchemaVersion != PreprocessEdgesSchema {
		return out, fmt.Errorf("preprocess edges schema=%q want %q", edges.SchemaVersion, PreprocessEdgesSchema)
	}
	if len(edges.SmartResizeCase) == 0 {
		return out, fmt.Errorf("preprocess edges has no smart_resize_cases")
	}
	seen := make(map[string]bool, len(edges.SmartResizeCase))
	for _, tc := range edges.SmartResizeCase {
		if tc.ID == "" || seen[tc.ID] {
			return out, fmt.Errorf("preprocess edge id %q is empty or duplicated", tc.ID)
		}
		seen[tc.ID] = true
		cfg := imageproc.DefaultConfig()
		cfg.MinPixels = tc.MinPixels
		cfg.MaxPixels = tc.MaxPixels
		gotH, gotW, err := imageproc.SmartResize(tc.InputHeight, tc.InputWidth, cfg)
		if tc.ErrorContains != "" {
			if err == nil {
				return out, fmt.Errorf("edge %s expected error containing %q", tc.ID, tc.ErrorContains)
			}
			if !strings.Contains(err.Error(), tc.ErrorContains) {
				return out, fmt.Errorf("edge %s error=%q want contains %q", tc.ID, err.Error(), tc.ErrorContains)
			}
			lines = append(lines, fmt.Sprintf("edge:%s|%dx%d|%d,%d|err:%s", tc.ID, tc.InputHeight, tc.InputWidth, tc.MinPixels, tc.MaxPixels, tc.ErrorContains))
			out.EdgeCases++
			out.Passed++
			continue
		}
		if err != nil {
			return out, fmt.Errorf("edge %s: %w", tc.ID, err)
		}
		if tc.ExpectedHeight == nil || tc.ExpectedWidth == nil {
			return out, fmt.Errorf("edge %s missing expected dimensions", tc.ID)
		}
		if gotH != *tc.ExpectedHeight || gotW != *tc.ExpectedWidth {
			return out, fmt.Errorf("edge %s=%dx%d want %dx%d", tc.ID, gotH, gotW, *tc.ExpectedHeight, *tc.ExpectedWidth)
		}
		lines = append(lines, fmt.Sprintf("edge:%s|%dx%d|%d,%d|%dx%d", tc.ID, tc.InputHeight, tc.InputWidth, tc.MinPixels, tc.MaxPixels, gotH, gotW))
		out.EdgeCases++
		out.Passed++
	}
	out.DigestSHA256 = digestLines(lines)
	return out, nil
}

func evaluateCNN(repoRoot string, golden imageprocGoldenFile) (CNNSummary, error) {
	var out CNNSummary
	lines := make([]string, 0, len(golden.CNNCases))
	for _, tc := range golden.CNNCases {
		var img image.Image
		if tc.Source == "synthetic:official_gradient_320x192" {
			img = officialGradientImage()
		} else {
			loaded, err := decodePNGFile(filepath.Join(repoRoot, filepath.FromSlash(tc.Source)))
			if err != nil {
				return out, fmt.Errorf("cnn %s: %w", tc.ID, err)
			}
			img = loaded
		}
		if img.Bounds().Dx() != tc.SourceWidth || img.Bounds().Dy() != tc.SourceHeight {
			return out, fmt.Errorf("cnn %s source=%dx%d want %dx%d", tc.ID, img.Bounds().Dx(), img.Bounds().Dy(), tc.SourceWidth, tc.SourceHeight)
		}
		got, err := imageproc.ProcessCNN(img, tc.CNNImageSize)
		if err != nil {
			return out, fmt.Errorf("cnn %s: %w", tc.ID, err)
		}
		if got.Size != tc.CNNImageSize {
			return out, fmt.Errorf("cnn %s size=%d want %d", tc.ID, got.Size, tc.CNNImageSize)
		}
		if got.Shape() != tc.Shape {
			return out, fmt.Errorf("cnn %s shape=%v want %v", tc.ID, got.Shape(), tc.Shape)
		}
		if len(got.Data) != tc.Float32Bytes/4 {
			return out, fmt.Errorf("cnn %s float count=%d want %d", tc.ID, len(got.Data), tc.Float32Bytes/4)
		}
		for i, v := range got.Data {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) || v < 0 || v > 1 {
				return out, fmt.Errorf("cnn %s data[%d]=%v out of finite [0,1]", tc.ID, i, v)
			}
		}
		sha := sha256Float32LE(got.Data)
		if sha != tc.SHA256Float32CHW {
			return out, fmt.Errorf("cnn %s sha=%s want %s", tc.ID, sha, tc.SHA256Float32CHW)
		}
		lines = append(lines, fmt.Sprintf("%s|%v|%s", tc.ID, got.Shape(), sha))
		out.Cases++
		out.Passed++
	}
	gradient, err := imageproc.ProcessCNN(officialGradientImage(), imageproc.DefaultCNNImageSize)
	if err != nil {
		return out, fmt.Errorf("cnn official gradient: %w", err)
	}
	officialSHA := sha256Float32LE(gradient.Data)
	if officialSHA != officialCNNContractSHA {
		return out, fmt.Errorf("cnn official contract sha=%s want %s", officialSHA, officialCNNContractSHA)
	}
	out.DigestSHA256 = digestLines(lines)
	out.OfficialContractSHA256 = officialSHA
	return out, nil
}

func decodePNGFile(path string) (image.Image, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("open %s: %w", path, err)
	}
	defer f.Close()
	img, format, err := image.Decode(f)
	if err != nil {
		return nil, fmt.Errorf("decode %s: %w", path, err)
	}
	if format != "png" {
		return nil, fmt.Errorf("decode %s: unexpected format %q", path, format)
	}
	return img, nil
}

func officialGradientImage() image.Image {
	img := image.NewRGBA(image.Rect(0, 0, 320, 192))
	for y := 0; y < 192; y++ {
		for x := 0; x < 320; x++ {
			img.SetRGBA(x, y, color.RGBA{
				R: uint8((x * 255) / 319),
				G: uint8((y * 255) / 191),
				B: 96,
				A: 255,
			})
		}
	}
	return img
}

func sha256Float32LE(vals []float32) string {
	h := sha256.New()
	buf := make([]byte, 4*len(vals))
	for i, v := range vals {
		binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(v))
	}
	h.Write(buf)
	return hex.EncodeToString(h.Sum(nil))
}

func digestLines(lines []string) string {
	h := sha256.New()
	for _, line := range lines {
		h.Write([]byte(line))
		h.Write([]byte{'\n'})
	}
	return hex.EncodeToString(h.Sum(nil))
}
