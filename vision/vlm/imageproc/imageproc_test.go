package imageproc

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
	"testing"
)

func repoRoot(t *testing.T) string {
	t.Helper()
	wd, err := os.Getwd()
	if err != nil {
		t.Fatalf("getwd: %v", err)
	}
	dir := wd
	for {
		if _, err := os.Stat(filepath.Join(dir, "go.mod")); err == nil {
			return dir
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			t.Fatalf("go.mod not found above %s", wd)
		}
		dir = parent
	}
}

func readJSONFile(t *testing.T, path string, out any) {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Skipf("fixture %s unavailable: %v", path, err)
	}
	if err := json.Unmarshal(data, out); err != nil {
		t.Fatalf("parse %s: %v", path, err)
	}
}

func loadPNG(t *testing.T, path string) image.Image {
	t.Helper()
	f, err := os.Open(path)
	if err != nil {
		t.Fatalf("open %s: %v", path, err)
	}
	defer func() { _ = f.Close() }()
	img, format, err := image.Decode(f)
	if err != nil {
		t.Fatalf("decode %s: %v", path, err)
	}
	if format != "png" {
		t.Fatalf("decode %s: unexpected format %q", path, format)
	}
	return img
}

func sha256Hex(b []byte) string {
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}

func sha256RGBPix(rgb *RGBImage) string {
	return sha256Hex(rgb.Pix)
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

type m1Golden struct {
	Cases []struct {
		ID            string   `json:"id"`
		ImageID       string   `json:"image_id"`
		Task          string   `json:"task"`
		Query         string   `json:"query"`
		Prompt        string   `json:"prompt"`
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

func fixtureConfigFromM1Processor() Config {
	cfg := DefaultConfig()
	// The M1 fixture generator used AutoProcessor.from_pretrained(source)
	// without the official engine's min_pixels/max_pixels override, so its
	// processor_config values were shortest_edge=65536/longest_edge=16777216.
	cfg.MinPixels = 65536
	cfg.MaxPixels = 16777216
	return cfg
}

func TestProcessParityWithM1Golden(t *testing.T) {
	root := repoRoot(t)
	var golden m1Golden
	readJSONFile(t, filepath.Join(root, "tools", "vlm_m1", "fixtures", "m1_golden.json"), &golden)
	cfg := fixtureConfigFromM1Processor()
	if err := cfg.Validate(); err != nil {
		t.Fatalf("fixture config invalid: %v", err)
	}
	type cached struct {
		proc *Processed
		sha  string
	}
	cache := make(map[string]cached)
	for _, tc := range golden.Cases {
		tc := tc
		t.Run(tc.ID, func(t *testing.T) {
			imgPath := filepath.Join(root, "tools", "vlm_m1", "fixtures", tc.Image.File)
			c, ok := cache[tc.ImageID]
			if !ok {
				img := loadPNG(t, imgPath)
				proc, err := Process(img, cfg)
				if err != nil {
					t.Fatalf("Process: %v", err)
				}
				c = cached{proc: proc, sha: sha256Float32LE(proc.PixelValues)}
				cache[tc.ImageID] = c
			}
			if len(tc.ImageGridTHW) != 1 {
				t.Fatalf("golden case %s has %d grids, want 1", tc.ID, len(tc.ImageGridTHW))
			}
			wantGrid := tc.ImageGridTHW[0]
			gotGrid := c.proc.ImageGrid.THW()
			if gotGrid != wantGrid {
				t.Fatalf("grid=%v want %v (resized %dx%d)", gotGrid, wantGrid, c.proc.ResizedWidth, c.proc.ResizedHeight)
			}
			if c.proc.SourceWidth != tc.Image.Width || c.proc.SourceHeight != tc.Image.Height {
				t.Fatalf("source=%dx%d want %dx%d", c.proc.SourceWidth, c.proc.SourceHeight, tc.Image.Width, tc.Image.Height)
			}
			vt, err := c.proc.ImageGrid.VisualTokens(cfg.MergeSize)
			if err != nil {
				t.Fatalf("VisualTokens: %v", err)
			}
			if vt != tc.NVisualTokens {
				t.Fatalf("visual tokens=%d want %d", vt, tc.NVisualTokens)
			}
			if tc.NImageTokens != tc.NVisualTokens {
				t.Fatalf("golden inconsistency: image=%d visual=%d", tc.NImageTokens, tc.NVisualTokens)
			}
			if got := c.proc.PatchRows(); got != tc.PixelShape[0] {
				t.Fatalf("patch rows=%d want %d", got, tc.PixelShape[0])
			}
			if got := c.proc.FeatureSize(); got != tc.PixelShape[1] {
				t.Fatalf("feature size=%d want %d", got, tc.PixelShape[1])
			}
			if len(c.proc.PixelValues) != tc.PixelShape[0]*tc.PixelShape[1] {
				t.Fatalf("pixel_values len=%d want %d", len(c.proc.PixelValues), tc.PixelShape[0]*tc.PixelShape[1])
			}
			for _, v := range c.proc.PixelValues {
				if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
					t.Fatalf("pixel_values contains NaN/Inf")
				}
			}
			if c.sha != tc.PixelSHA {
				t.Fatalf("pixel_values sha256=%s want %s", c.sha, tc.PixelSHA)
			}
		})
	}
}

// TestProcessParityWithManifestPromptFixture pins Go default preprocessing to
// the manifest-aligned (min_pixels=16384, max_pixels=2073600) prompt fixture.
// The historical m1_golden.json remains frozen for L1-L5 artifacts.
func TestProcessParityWithManifestPromptFixture(t *testing.T) {
	root := repoRoot(t)
	var meta struct {
		Processor struct {
			Type      string `json:"type"`
			MinPixels int    `json:"min_pixels"`
			MaxPixels int    `json:"max_pixels"`
		} `json:"processor"`
	}
	fixturePath := filepath.Join(root, "tools", "vlm_m1", "fixtures", "m1_manifest_prompt_fixture.json")
	readJSONFile(t, fixturePath, &meta)
	cfg := DefaultConfig()
	if meta.Processor.MinPixels != cfg.MinPixels || meta.Processor.MaxPixels != cfg.MaxPixels {
		t.Fatalf("fixture processor limits min=%d max=%d want manifest min=%d max=%d",
			meta.Processor.MinPixels, meta.Processor.MaxPixels, cfg.MinPixels, cfg.MaxPixels)
	}
	var golden m1Golden
	readJSONFile(t, fixturePath, &golden)
	if len(golden.Cases) == 0 {
		t.Fatal("manifest prompt fixture has no cases")
	}
	type cached struct {
		proc *Processed
		sha  string
	}
	cache := make(map[string]cached)
	for _, tc := range golden.Cases {
		tc := tc
		t.Run(tc.ID, func(t *testing.T) {
			imgPath := filepath.Join(root, "tools", "vlm_m1", "fixtures", tc.Image.File)
			c, ok := cache[tc.ImageID]
			if !ok {
				img := loadPNG(t, imgPath)
				proc, err := Process(img, cfg)
				if err != nil {
					t.Fatalf("Process: %v", err)
				}
				c = cached{proc: proc, sha: sha256Float32LE(proc.PixelValues)}
				cache[tc.ImageID] = c
			}
			if len(tc.ImageGridTHW) != 1 || c.proc.ImageGrid.THW() != tc.ImageGridTHW[0] {
				t.Fatalf("grid=%v want %v", c.proc.ImageGrid.THW(), tc.ImageGridTHW)
			}
			vt, err := c.proc.ImageGrid.VisualTokens(cfg.MergeSize)
			if err != nil {
				t.Fatalf("VisualTokens: %v", err)
			}
			if vt != tc.NVisualTokens || tc.NImageTokens != tc.NVisualTokens {
				t.Fatalf("tokens visual=%d image=%d want %d", vt, tc.NImageTokens, tc.NVisualTokens)
			}
			if c.proc.PatchRows() != tc.PixelShape[0] || c.proc.FeatureSize() != tc.PixelShape[1] {
				t.Fatalf("pixel shape=[%d %d] want %v", c.proc.PatchRows(), c.proc.FeatureSize(), tc.PixelShape)
			}
			if c.sha != tc.PixelSHA {
				t.Fatalf("pixel_values sha256=%s want %s", c.sha, tc.PixelSHA)
			}
		})
	}
}

func TestProcessDefaultConfigUsesOfficialEngineLimits(t *testing.T) {
	root := repoRoot(t)
	img := loadPNG(t, filepath.Join(root, "tools", "vlm_m1", "fixtures", "images", "blank_empty_320x192.png"))
	proc, err := Process(img, DefaultConfig())
	if err != nil {
		t.Fatalf("Process: %v", err)
	}
	// Official WeVisOneEngine defaults (min_pixels=16384, max_pixels=2073600)
	// do not upscale 320x192 (area 61440); the M1 golden was generated with
	// processor_config shortest_edge=65536 and therefore has grid 14x22.
	if got, want := proc.ImageGrid.THW(), [3]int{1, 12, 20}; got != want {
		t.Fatalf("default grid=%v want %v", got, want)
	}
	if proc.ResizedWidth != 320 || proc.ResizedHeight != 192 {
		t.Fatalf("default resized=%dx%d want 320x192", proc.ResizedWidth, proc.ResizedHeight)
	}
}

type imageprocGolden struct {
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

func loadImageprocGolden(t *testing.T) (string, imageprocGolden) {
	t.Helper()
	root := repoRoot(t)
	var golden imageprocGolden
	readJSONFile(t, filepath.Join(root, "tools", "vlm_m2", "fixtures", "imageproc_golden.json"), &golden)
	if len(golden.ResizeCases) == 0 || len(golden.SmartCases) == 0 {
		t.Fatalf("imageproc golden fixture is empty")
	}
	return root, golden
}

func TestPillowBicubicResizeGolden(t *testing.T) {
	root, golden := loadImageprocGolden(t)
	srcCache := make(map[string]*RGBImage)
	for _, tc := range golden.ResizeCases {
		tc := tc
		t.Run(tc.ID, func(t *testing.T) {
			src, ok := srcCache[tc.Source]
			if !ok {
				img := loadPNG(t, filepath.Join(root, filepath.FromSlash(tc.Source)))
				rgb, err := ToRGB(img)
				if err != nil {
					t.Fatalf("ToRGB: %v", err)
				}
				if rgb.Width != tc.SourceWidth || rgb.Height != tc.SourceHeight {
					t.Fatalf("source size=%dx%d want %dx%d", rgb.Width, rgb.Height, tc.SourceWidth, tc.SourceHeight)
				}
				src = rgb
				srcCache[tc.Source] = src
			}
			out, err := ResizeBicubic(src, tc.TargetWidth, tc.TargetHeight)
			if err != nil {
				t.Fatalf("ResizeBicubic: %v", err)
			}
			if out.Width != tc.TargetWidth || out.Height != tc.TargetHeight {
				t.Fatalf("out size=%dx%d want %dx%d", out.Width, out.Height, tc.TargetWidth, tc.TargetHeight)
			}
			if len(out.Pix) != tc.RGBBytes {
				t.Fatalf("rgb bytes=%d want %d", len(out.Pix), tc.RGBBytes)
			}
			if got := sha256RGBPix(out); got != tc.RGBSHA {
				t.Fatalf("RGB sha256=%s want %s", got, tc.RGBSHA)
			}
		})
	}
}

func TestSmartResizeGolden(t *testing.T) {
	_, golden := loadImageprocGolden(t)
	for _, tc := range golden.SmartCases {
		tc := tc
		name := fmt.Sprintf("%dx%d", tc.InputHeight, tc.InputWidth)
		t.Run(name, func(t *testing.T) {
			cfg := DefaultConfig()
			cfg.MinPixels = tc.MinPixels
			cfg.MaxPixels = tc.MaxPixels
			if tc.Factor != cfg.SmartResizeFactor {
				t.Fatalf("fixture factor=%d unsupported by Config (must equal patch*merge=%d)", tc.Factor, cfg.SmartResizeFactor)
			}
			gotH, gotW, err := SmartResize(tc.InputHeight, tc.InputWidth, cfg)
			if tc.Error != nil {
				if err == nil {
					t.Fatalf("expected error %q, got (%d,%d)", *tc.Error, gotH, gotW)
				}
				return
			}
			if err != nil {
				t.Fatalf("SmartResize: %v", err)
			}
			if tc.ExpectedHeight == nil || tc.ExpectedWidth == nil {
				t.Fatalf("golden missing expected dimensions")
			}
			if gotH != *tc.ExpectedHeight || gotW != *tc.ExpectedWidth {
				t.Fatalf("SmartResize=%dx%d want %dx%d", gotH, gotW, *tc.ExpectedHeight, *tc.ExpectedWidth)
			}
		})
	}
}

func TestSmartResizeErrors(t *testing.T) {
	cfg := DefaultConfig()
	if _, _, err := SmartResize(100, 20001, cfg); err == nil || !strings.Contains(err.Error(), "absolute aspect ratio must be smaller than 200") {
		t.Fatalf("aspect ratio error=%v", err)
	}
	if h, w, err := SmartResize(96, 19200, cfg); err != nil || h != 96 || w != 19200 {
		t.Fatalf("ratio 200 should be allowed: got %dx%d err=%v", h, w, err)
	}
	if _, _, err := SmartResize(0, 32, cfg); err == nil {
		t.Fatalf("expected invalid dimensions error")
	}
	if _, _, err := SmartResize(32, -1, cfg); err == nil {
		t.Fatalf("expected invalid dimensions error")
	}
}

func officialGradientImage() image.Image {
	// Same deterministic 320x192 RGB test image as tools/vlm_m0/08_official_contract.py.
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

func TestProcessCNNGolden(t *testing.T) {
	root, golden := loadImageprocGolden(t)
	if len(golden.CNNCases) == 0 {
		t.Fatal("imageproc golden has no cnn_cases")
	}
	for _, tc := range golden.CNNCases {
		tc := tc
		t.Run(tc.ID, func(t *testing.T) {
			var img image.Image
			if tc.Source == "synthetic:official_gradient_320x192" {
				img = officialGradientImage()
			} else {
				img = loadPNG(t, filepath.Join(root, filepath.FromSlash(tc.Source)))
			}
			if img.Bounds().Dx() != tc.SourceWidth || img.Bounds().Dy() != tc.SourceHeight {
				t.Fatalf("source dimensions=%dx%d want %dx%d", img.Bounds().Dx(), img.Bounds().Dy(), tc.SourceWidth, tc.SourceHeight)
			}
			out, err := ProcessCNN(img, tc.CNNImageSize)
			if err != nil {
				t.Fatalf("ProcessCNN: %v", err)
			}
			if out.Size != tc.CNNImageSize {
				t.Fatalf("size=%d want %d", out.Size, tc.CNNImageSize)
			}
			if out.Shape() != tc.Shape {
				t.Fatalf("shape=%v want %v", out.Shape(), tc.Shape)
			}
			if len(out.Data) != tc.Float32Bytes/4 {
				t.Fatalf("float32 count=%d want %d", len(out.Data), tc.Float32Bytes/4)
			}
			for i, v := range out.Data {
				if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) || v < 0 || v > 1 {
					t.Fatalf("data[%d]=%v out of finite [0,1]", i, v)
				}
			}
			if got := sha256Float32LE(out.Data); got != tc.SHA256Float32CHW {
				t.Fatalf("CHW float32 sha256=%s want %s", got, tc.SHA256Float32CHW)
			}
		})
	}

	// Hard-pin the M0 official_contract.json CNN reference hash independently of
	// the generated fixture, so tampering with the fixture cannot hide drift.
	out, err := ProcessCNN(officialGradientImage(), DefaultCNNImageSize)
	if err != nil {
		t.Fatalf("ProcessCNN official gradient: %v", err)
	}
	const officialSHAContract = "81aa4b361feef89ee82793e759b45a5e5f82d703420dec7ff66570d309d34864"
	if got := sha256Float32LE(out.Data); got != officialSHAContract {
		t.Fatalf("official contract CNN sha=%s want %s", got, officialSHAContract)
	}

	if _, err := ProcessCNN(nil, 1024); err == nil {
		t.Fatal("expected nil image error")
	}
	if _, err := ProcessCNN(officialGradientImage(), 0); err == nil {
		t.Fatal("expected invalid size error")
	}
	if _, err := ProcessCNN(officialGradientImage(), -4); err == nil {
		t.Fatal("expected invalid negative size error")
	}
	if _, err := ProcessCNN(image.NewRGBA(image.Rect(0, 0, 0, 0)), 1024); err == nil {
		t.Fatal("expected empty image error")
	}
}

func TestProcessBoundaryImages(t *testing.T) {
	// 1x1 tiny image is upscaled to the configured min_pixels.
	one := image.NewRGBA(image.Rect(0, 0, 1, 1))
	one.SetRGBA(0, 0, color.RGBA{R: 200, G: 100, B: 50, A: 255})
	proc, err := Process(one, DefaultConfig())
	if err != nil {
		t.Fatalf("Process 1x1: %v", err)
	}
	if got, want := proc.ImageGrid.THW(), [3]int{1, 8, 8}; got != want {
		t.Fatalf("1x1 grid=%v want %v", got, want)
	}
	if proc.ResizedWidth != 128 || proc.ResizedHeight != 128 {
		t.Fatalf("1x1 resized=%dx%d want 128x128", proc.ResizedWidth, proc.ResizedHeight)
	}
	if len(proc.PixelValues) != proc.PatchRows()*proc.FeatureSize() {
		t.Fatalf("1x1 pixel_values len=%d", len(proc.PixelValues))
	}
	for i, v := range proc.PixelValues {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) || v < -1 || v > 1 {
			t.Fatalf("1x1 pixel_values[%d]=%v", i, v)
		}
	}

	// Max-pixels downscale branch on a large square image.
	sq := image.NewRGBA(image.Rect(0, 0, 512, 512))
	cfg := DefaultConfig()
	cfg.MaxPixels = 65536
	proc, err = Process(sq, cfg)
	if err != nil {
		t.Fatalf("Process max-pixels branch: %v", err)
	}
	if got, want := proc.ImageGrid.THW(), [3]int{1, 16, 16}; got != want {
		t.Fatalf("max-pixels grid=%v want %v", got, want)
	}
	if proc.ResizedWidth != 256 || proc.ResizedHeight != 256 {
		t.Fatalf("max-pixels resized=%dx%d want 256x256", proc.ResizedWidth, proc.ResizedHeight)
	}

	if _, err := Process(nil, DefaultConfig()); err == nil {
		t.Fatal("expected nil image error")
	}
	empty := image.NewRGBA(image.Rect(0, 0, 0, 0))
	if _, err := Process(empty, DefaultConfig()); err == nil {
		t.Fatal("expected empty image error")
	}
	if _, err := Process(image.NewRGBA(image.Rect(0, 0, 20001, 100)), DefaultConfig()); err == nil || !strings.Contains(err.Error(), "absolute aspect ratio") {
		t.Fatalf("expected aspect-ratio error, got %v", err)
	}
	badCfg := DefaultConfig()
	badCfg.MinPixels = 0
	if _, err := Process(one, badCfg); err == nil || !strings.Contains(err.Error(), "must be positive") {
		t.Fatalf("expected config validation error, got %v", err)
	}
}

func TestToRGBSubImageAndYCbCr(t *testing.T) {
	base := image.NewNRGBA(image.Rect(0, 0, 4, 3))
	for y := 0; y < 3; y++ {
		for x := 0; x < 4; x++ {
			base.SetNRGBA(x, y, color.NRGBA{R: uint8(x*40 + 1), G: uint8(y*50 + 2), B: uint8((x+y)*10 + 3), A: 255})
		}
	}
	sub, ok := base.SubImage(image.Rect(1, 1, 4, 3)).(*image.NRGBA)
	if !ok {
		t.Fatalf("SubImage type=%T", base.SubImage(image.Rect(1, 1, 4, 3)))
	}
	rgb, err := ToRGB(sub)
	if err != nil {
		t.Fatalf("ToRGB subimage: %v", err)
	}
	if rgb.Width != 3 || rgb.Height != 2 {
		t.Fatalf("subimage size=%dx%d want 3x2", rgb.Width, rgb.Height)
	}
	for y := 0; y < 2; y++ {
		for x := 0; x < 3; x++ {
			want := base.NRGBAAt(x+1, y+1)
			r, g, b := rgb.At(x, y)
			if r != want.R || g != want.G || b != want.B {
				t.Fatalf("subimage(%d,%d)=%d,%d,%d want %d,%d,%d", x, y, r, g, b, want.R, want.G, want.B)
			}
		}
	}

	ycbcrs := []color.YCbCr{
		{Y: 16, Cb: 128, Cr: 128},
		{Y: 235, Cb: 128, Cr: 128},
		{Y: 100, Cb: 200, Cr: 50},
	}
	yimg := image.NewYCbCr(image.Rect(2, 5, 5, 6), image.YCbCrSubsampleRatio444)
	// Set via pixel coordinates using the rect origin (2,5).
	for i, c := range ycbcrs {
		x, y := 2+i, 5
		yimg.Y[yimg.YOffset(x, y)] = c.Y
		yimg.Cb[yimg.COffset(x, y)] = c.Cb
		yimg.Cr[yimg.COffset(x, y)] = c.Cr
	}
	rgb, err = ToRGB(yimg)
	if err != nil {
		t.Fatalf("ToRGB YCbCr: %v", err)
	}
	for i, c := range ycbcrs {
		wr, wg, wb := color.YCbCrToRGB(c.Y, c.Cb, c.Cr)
		r, g, b := rgb.At(i, 0)
		if r != wr || g != wg || b != wb {
			t.Fatalf("YCbCr pixel %d=%d,%d,%d want %d,%d,%d", i, r, g, b, wr, wg, wb)
		}
	}
}

func TestConfigValidate(t *testing.T) {
	if err := DefaultConfig().Validate(); err != nil {
		t.Fatalf("DefaultConfig invalid: %v", err)
	}
	cases := []struct {
		name string
		mod  func(*Config)
		want string
	}{
		{"zero_min", func(c *Config) { c.MinPixels = 0 }, "must be positive"},
		{"min_gt_max", func(c *Config) { c.MinPixels, c.MaxPixels = 100, 99 }, "> max_pixels"},
		{"zero_patch", func(c *Config) { c.PatchSize = 0 }, "patch_size"},
		{"zero_merge", func(c *Config) { c.MergeSize = 0 }, "merge_size"},
		{"zero_temporal", func(c *Config) { c.TemporalPatchSize = 0 }, "temporal_patch_size"},
		{"zero_factor", func(c *Config) { c.SmartResizeFactor = 0 }, "smart_resize_factor=0"},
		{"factor_mismatch", func(c *Config) { c.SmartResizeFactor = 28 }, "must equal patch_size*merge_size=32"},
		{"bad_rescale", func(c *Config) { c.RescaleFactor = 0 }, "rescale_factor"},
		{"zero_std", func(c *Config) { c.ImageStd[1] = 0 }, "image_std[1] is zero"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cfg := DefaultConfig()
			tc.mod(&cfg)
			err := cfg.Validate()
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("Validate error=%v want substring %q", err, tc.want)
			}
		})
	}
}

func TestImageGridHelpers(t *testing.T) {
	g := ImageGrid{T: 1, H: 14, W: 22}
	if g.THW() != [3]int{1, 14, 22} {
		t.Fatalf("THW=%v", g.THW())
	}
	vt, err := g.VisualTokens(2)
	if err != nil || vt != 77 {
		t.Fatalf("VisualTokens=%d err=%v", vt, err)
	}
	p := &Processed{ImageGrid: g, TemporalPatchSz: 2, PatchSize: 16}
	if p.PatchRows() != 308 || p.FeatureSize() != 1536 {
		t.Fatalf("PatchRows=%d FeatureSize=%d", p.PatchRows(), p.FeatureSize())
	}
	if _, err := g.VisualTokens(0); err == nil {
		t.Fatal("expected invalid merge_size error")
	}
	if _, err := (ImageGrid{T: 1, H: 0, W: 2}).VisualTokens(2); err == nil {
		t.Fatal("expected invalid grid error")
	}
	if _, err := (ImageGrid{T: 1, H: 15, W: 16}).VisualTokens(2); err == nil {
		t.Fatal("expected divisibility error")
	}
	if _, err := (&Processed{ImageGrid: ImageGrid{T: 1, H: 1 << 30, W: 1 << 30}}).ImageGrid.VisualTokens(2); err != nil {
		// On 32-bit this could overflow; on 64-bit plain math still succeeds.
		_ = err
	}
}

func TestRGBConversion(t *testing.T) {
	if _, err := ToRGB(nil); err == nil {
		t.Fatal("expected nil image error")
	}
	if _, err := ToRGB(image.NewRGBA(image.Rect(0, 0, 0, 0))); err == nil {
		t.Fatal("expected empty bounds error")
	}
	if _, err := NewRGBImage(0, 1); err == nil {
		t.Fatal("expected invalid dimensions error")
	}
	if _, err := NewRGBImage(2, -3); err == nil {
		t.Fatal("expected invalid dimensions error")
	}

	// Gray -> RGB expansion.
	gray := image.NewGray(image.Rect(0, 0, 2, 1))
	gray.SetGray(0, 0, color.Gray{Y: 17})
	gray.SetGray(1, 0, color.Gray{Y: 200})
	rgb, err := ToRGB(gray)
	if err != nil {
		t.Fatalf("ToRGB gray: %v", err)
	}
	if r, g, b := rgb.At(0, 0); r != 17 || g != 17 || b != 17 {
		t.Fatalf("gray pixel0=%d,%d,%d", r, g, b)
	}
	if r, g, b := rgb.At(1, 0); r != 200 || g != 200 || b != 200 {
		t.Fatalf("gray pixel1=%d,%d,%d", r, g, b)
	}

	// NRGBA channels are unpremultiplied; Pillow convert("RGB") drops alpha
	// without compositing, so even alpha=0 keeps its RGB bytes.
	nrgba := image.NewNRGBA(image.Rect(0, 0, 3, 1))
	nrgba.SetNRGBA(0, 0, color.NRGBA{R: 10, G: 20, B: 30, A: 255})
	nrgba.SetNRGBA(1, 0, color.NRGBA{R: 99, G: 88, B: 77, A: 0})
	nrgba.SetNRGBA(2, 0, color.NRGBA{R: 100, G: 50, B: 25, A: 128})
	rgb, err = ToRGB(nrgba)
	if err != nil {
		t.Fatalf("ToRGB nrgba: %v", err)
	}
	if r, g, b := rgb.At(0, 0); r != 10 || g != 20 || b != 30 {
		t.Fatalf("opaque pixel=%d,%d,%d", r, g, b)
	}
	if r, g, b := rgb.At(1, 0); r != 99 || g != 88 || b != 77 {
		t.Fatalf("NRGBA transparent pixel=%d,%d,%d", r, g, b)
	}
	got := color.NRGBAModel.Convert(nrgba.At(2, 0)).(color.NRGBA)
	if r, g, b := rgb.At(2, 0); r != got.R || g != got.G || b != got.B {
		t.Fatalf("semi-transparent pixel=%d,%d,%d want %d,%d,%d", r, g, b, got.R, got.G, got.B)
	}

	// RGBA is premultiplied; alpha=0 becomes black, semi-transparent channels
	// are unpremultiplied.
	rgba := image.NewRGBA(image.Rect(0, 0, 3, 1))
	rgba.Set(0, 0, color.NRGBA{R: 10, G: 20, B: 30, A: 255})
	rgba.SetRGBA(1, 0, color.RGBA{})
	rgba.Set(2, 0, color.NRGBA{R: 100, G: 50, B: 25, A: 128})
	rgb, err = ToRGB(rgba)
	if err != nil {
		t.Fatalf("ToRGB rgba: %v", err)
	}
	if r, g, b := rgb.At(0, 0); r != 10 || g != 20 || b != 30 {
		t.Fatalf("RGBA opaque pixel=%d,%d,%d", r, g, b)
	}
	if r, g, b := rgb.At(1, 0); r != 0 || g != 0 || b != 0 {
		t.Fatalf("RGBA transparent pixel=%d,%d,%d", r, g, b)
	}
	gotRGBA := color.NRGBAModel.Convert(rgba.At(2, 0)).(color.NRGBA)
	if r, g, b := rgb.At(2, 0); r != gotRGBA.R || g != gotRGBA.G || b != gotRGBA.B {
		t.Fatalf("RGBA semi-transparent pixel=%d,%d,%d want %d,%d,%d", r, g, b, gotRGBA.R, gotRGBA.G, gotRGBA.B)
	}

	// Clone must copy Pix.
	cp := rgb.Clone()
	cp.Pix[0] = 255
	if rgb.Pix[0] == 255 {
		t.Fatal("Clone aliased src Pix")
	}
}

func TestResizeBicubicIdentityAndErrors(t *testing.T) {
	src, err := NewRGBImage(2, 2)
	if err != nil {
		t.Fatal(err)
	}
	copy(src.Pix, []byte{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12})
	same, err := ResizeBicubic(src, 2, 2)
	if err != nil {
		t.Fatalf("identity resize: %v", err)
	}
	if same == src {
		t.Fatal("identity resize returned same pointer")
	}
	if sha256RGBPix(same) != sha256RGBPix(src) {
		t.Fatal("identity resize changed pixels")
	}
	if _, err := ResizeBicubic(nil, 2, 2); err == nil {
		t.Fatal("expected nil source error")
	}
	if _, err := ResizeBicubic(src, 0, 2); err == nil {
		t.Fatal("expected invalid target error")
	}
	bad := &RGBImage{Width: 2, Height: 2, Pix: []byte{1, 2, 3}}
	if _, err := ResizeBicubic(bad, 4, 4); err == nil {
		t.Fatal("expected inconsistent source buffer error")
	}
}
