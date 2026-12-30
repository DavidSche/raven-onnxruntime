package eval

import (
	"bytes"
	"image"
	"image/color"
	"image/png"
	"path/filepath"
	"strings"
	"testing"
)

func encodeTestPNG(t *testing.T, img image.Image) []byte {
	t.Helper()
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		t.Fatalf("png encode: %v", err)
	}
	return buf.Bytes()
}

func gradientImage(w, h int) *image.RGBA {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			img.SetRGBA(x, y, color.RGBA{
				R: uint8((x * 255) / max(1, w-1)),
				G: uint8((y * 255) / max(1, h-1)),
				B: uint8((x + y) % 256),
				A: 255,
			})
		}
	}
	return img
}

func TestPreprocessBenchImageResizeAndDefaultWidth(t *testing.T) {
	src := gradientImage(200, 100)
	out, ww, wh, err := PreprocessBenchImage(encodeTestPNG(t, src), 100)
	if err != nil {
		t.Fatalf("PreprocessBenchImage: %v", err)
	}
	if ww != 100 || wh != 50 {
		t.Fatalf("work size=%dx%d want 100x50", ww, wh)
	}
	if got := out.Bounds(); got.Dx() != 100 || got.Dy() != 50 {
		t.Fatalf("decoded size=%v want 100x50", got)
	}
	// JPEG is lossy, but the decoded gradient must not be blank.
	empty := true
	for y := 0; y < 50 && empty; y++ {
		for x := 0; x < 100; x++ {
			r, g, b, _ := out.At(x, y).RGBA()
			if r != 0 || g != 0 || b != 0 {
				empty = false
				break
			}
		}
	}
	if empty {
		t.Fatal("decoded JPEG is all black")
	}

	// A source narrower than the limit is not resized, and maxWidth<=0 uses
	// the 1280 default contract.
	small := gradientImage(64, 32)
	out, ww, wh, err = PreprocessBenchImage(encodeTestPNG(t, small), 0)
	if err != nil {
		t.Fatalf("PreprocessBenchImage default width: %v", err)
	}
	if ww != 64 || wh != 32 {
		t.Fatalf("work size=%dx%d want 64x32", ww, wh)
	}
	if out.Bounds().Dx() != 64 || out.Bounds().Dy() != 32 {
		t.Fatalf("decoded size=%v want 64x32", out.Bounds())
	}
}

func TestPreprocessBenchErrors(t *testing.T) {
	if _, _, _, err := PreprocessBenchImage(nil, 1280); err == nil || !strings.Contains(err.Error(), "empty image data") {
		t.Fatalf("empty data error=%v", err)
	}
	if _, _, _, err := PreprocessBenchImage([]byte("not an image"), 1280); err == nil || !strings.Contains(err.Error(), "decode image") {
		t.Fatalf("bad data error=%v", err)
	}
	if _, _, _, err := PreprocessBenchSource(nil, 1280); err == nil || !strings.Contains(err.Error(), "nil source") {
		t.Fatalf("nil source error=%v", err)
	}
	if _, _, _, err := PreprocessBenchSource(image.NewRGBA(image.Rect(0, 0, 0, 0)), 1280); err == nil || !strings.Contains(err.Error(), "empty image bounds") {
		t.Fatalf("empty source error=%v", err)
	}
	if _, _, _, err := PreprocessBenchFile(filepath.Join(t.TempDir(), "missing.png"), 1280); err == nil || !strings.Contains(err.Error(), "read") {
		t.Fatalf("missing file error=%v", err)
	}
	if _, _, _, err := PreprocessBenchFile("", 1280); err == nil || !strings.Contains(err.Error(), "empty image path") {
		t.Fatalf("empty path error=%v", err)
	}
	if _, err := RoundTripJPEG(nil, 85); err == nil || !strings.Contains(err.Error(), "nil image") {
		t.Fatalf("nil roundtrip error=%v", err)
	}
	if _, err := RoundTripJPEG(gradientImage(8, 8), 0); err == nil || !strings.Contains(err.Error(), "invalid JPEG quality") {
		t.Fatalf("bad quality error=%v", err)
	}
	if _, err := AreaResize(nil, 4, 4); err == nil || !strings.Contains(err.Error(), "nil image") {
		t.Fatalf("nil resize error=%v", err)
	}
	if _, err := AreaResize(gradientImage(8, 8), 0, 4); err == nil || !strings.Contains(err.Error(), "invalid resize target") {
		t.Fatalf("bad resize target error=%v", err)
	}
}

func TestBenchTargetSize(t *testing.T) {
	cases := []struct {
		inW, inH, max int
		wantW, wantH  int
	}{
		{1920, 1088, 1280, 1280, 725},
		{1920, 1080, 1280, 1280, 720},
		{2560, 1440, 1280, 1280, 720},
		{640, 320, 1280, 640, 320},
		{640, 320, 0, 640, 320},
		{1921, 1081, 1280, 1280, 720},
		{10000, 1, 100, 100, 1},
		{0, 0, 1280, 0, 0},
	}
	for _, tc := range cases {
		w, h := BenchTargetSize(tc.inW, tc.inH, tc.max)
		if w != tc.wantW || h != tc.wantH {
			t.Errorf("BenchTargetSize(%d,%d,%d)=%dx%d want %dx%d", tc.inW, tc.inH, tc.max, w, h, tc.wantW, tc.wantH)
		}
	}
}

func TestAreaResizeSolidAndAverage(t *testing.T) {
	solid := image.NewRGBA(image.Rect(0, 0, 4, 4))
	for y := 0; y < 4; y++ {
		for x := 0; x < 4; x++ {
			solid.SetRGBA(x, y, color.RGBA{R: 10, G: 20, B: 30, A: 255})
		}
	}
	out, err := AreaResize(solid, 2, 2)
	if err != nil {
		t.Fatalf("AreaResize solid: %v", err)
	}
	for y := 0; y < 2; y++ {
		for x := 0; x < 2; x++ {
			got := out.RGBAAt(x, y)
			if got != (color.RGBA{R: 10, G: 20, B: 30, A: 255}) {
				t.Fatalf("solid pixel (%d,%d)=%+v", x, y, got)
			}
		}
	}

	// 2x2 down to 1x1 averages four pixels: R=(0+255+0+255)/4=127.5->128.
	checker := image.NewRGBA(image.Rect(0, 0, 2, 2))
	checker.SetRGBA(0, 0, color.RGBA{R: 0, A: 255})
	checker.SetRGBA(1, 0, color.RGBA{R: 255, A: 255})
	checker.SetRGBA(0, 1, color.RGBA{R: 0, A: 255})
	checker.SetRGBA(1, 1, color.RGBA{R: 255, A: 255})
	out, err = AreaResize(checker, 1, 1)
	if err != nil {
		t.Fatalf("AreaResize checker: %v", err)
	}
	if got := out.RGBAAt(0, 0).R; got != 128 {
		t.Fatalf("checker average R=%d want 128", got)
	}
}
