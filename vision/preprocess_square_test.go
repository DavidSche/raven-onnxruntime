package vision

import (
	"fmt"
	"image"
	"image/color"
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

func squareFixtureImage(kind string) image.Image {
	const w, h = 7, 5
	rgba := image.NewRGBA(image.Rect(0, 0, w, h))
	nrgba := image.NewNRGBA(image.Rect(0, 0, w, h))
	gray := image.NewGray(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			c := color.RGBA{
				R: uint8((x*37 + y*11) % 256),
				G: uint8((x*17 + y*53) % 256),
				B: uint8((x*71 + y*29) % 256),
				A: 255,
			}
			rgba.SetRGBA(x, y, c)
			nrgba.SetNRGBA(x, y, color.NRGBA{R: c.R, G: c.G, B: c.B, A: 255})
			gray.SetGray(x, y, color.Gray{Y: uint8((x*13 + y*7) % 256)})
		}
	}
	switch kind {
	case "nrgba":
		return nrgba
	case "gray":
		return gray
	case "subimage":
		return rgba.SubImage(image.Rect(1, 1, 6, 4))
	default:
		return rgba
	}
}

// referencePreprocessSquare mirrors the pre-Phase-20 per-model implementation
// so the shared helper is checked for byte-level parity across image types,
// normalize configurations, resize modes, and image bounds.
func referencePreprocessSquare(img image.Image, inputSize int, ppCfg PreprocessConfig, mode SquareResizeMode) ([]float32, int, int, error) {
	bounds := img.Bounds()
	origW, origH := bounds.Dx(), bounds.Dy()
	means, stds := GetNormalizeParams(ppCfg)
	var resized *image.RGBA
	if mode == SquareResizeTorchBilinear {
		resized = ResizeTorchBilinear(img, inputSize, inputSize)
	} else {
		resized = Resize(img, inputSize, inputSize, ppCfg.Interpolation)
	}
	data := make([]float32, 3*inputSize*inputSize)
	planeSize := inputSize * inputSize
	if err := FillCHWFromImage(data, resized, planeSize, inputSize, inputSize, inputSize, means, stds); err != nil {
		return nil, 0, 0, err
	}
	return data, origW, origH, nil
}

func TestPreprocessSquareParity(t *testing.T) {
	configs := []struct {
		name string
		cfg  PreprocessConfig
	}{
		{"default", DefaultPreprocessConfig()},
		{"imagenet", DefaultImageNetPreprocessConfig()},
		{"custom", PreprocessConfig{
			Interpolation:   InterpolationBicubic,
			NormalizeMethod: NormalizeCustom,
			NormalizeMean:   [3]float32{0.1, 0.2, 0.3},
			NormalizeStd:    [3]float32{0.5, 0.4, 0.25},
		}},
		{"nearest", PreprocessConfig{Interpolation: InterpolationNearestNeighbor}},
	}
	modes := []struct {
		name string
		mode SquareResizeMode
	}{
		{"standard", SquareResizeInterpolation},
		{"torch_bilinear", SquareResizeTorchBilinear},
	}
	for _, kind := range []string{"rgba", "nrgba", "gray", "subimage"} {
		img := squareFixtureImage(kind)
		for _, inputSize := range []int{4, 8} {
			for _, cfgCase := range configs {
				for _, modeCase := range modes {
					name := fmt.Sprintf("%s/size=%d/%s/%s", kind, inputSize, cfgCase.name, modeCase.name)
					t.Run(name, func(t *testing.T) {
						got, gotW, gotH, err := PreprocessSquare(img, inputSize, cfgCase.cfg, modeCase.mode)
						if err != nil {
							t.Fatalf("PreprocessSquare: %v", err)
						}
						want, wantW, wantH, err := referencePreprocessSquare(img, inputSize, cfgCase.cfg, modeCase.mode)
						if err != nil {
							t.Fatalf("reference: %v", err)
						}
						if gotW != wantW || gotH != wantH {
							t.Fatalf("origin=(%d,%d) want (%d,%d)", gotW, gotH, wantW, wantH)
						}
						if !reflect.DeepEqual(got, want) {
							t.Fatalf("CHW byte mismatch: got len=%d want len=%d", len(got), len(want))
						}
					})
				}
			}
		}
	}
}

func TestPreprocessSquareBatchParity(t *testing.T) {
	imgs := []image.Image{
		squareFixtureImage("rgba"),
		squareFixtureImage("nrgba"),
		squareFixtureImage("subimage"),
	}
	for _, modeCase := range []struct {
		name string
		mode SquareResizeMode
	}{
		{"standard", SquareResizeInterpolation},
		{"torch_bilinear", SquareResizeTorchBilinear},
	} {
		t.Run(modeCase.name, func(t *testing.T) {
			const inputSize = 8
			cfg := DefaultImageNetPreprocessConfig()
			data, origins, err := PreprocessSquareBatch(imgs, inputSize, cfg, modeCase.mode)
			if err != nil {
				t.Fatalf("PreprocessSquareBatch: %v", err)
			}
			if len(origins) != len(imgs) {
				t.Fatalf("origins len=%d want %d", len(origins), len(imgs))
			}
			const sampleSize = 3 * inputSize * inputSize
			if len(data) != len(imgs)*sampleSize {
				t.Fatalf("data len=%d want %d", len(data), len(imgs)*sampleSize)
			}
			for i, img := range imgs {
				want, wantW, wantH, err := referencePreprocessSquare(img, inputSize, cfg, modeCase.mode)
				if err != nil {
					t.Fatalf("reference[%d]: %v", i, err)
				}
				if origins[i] != [2]int{wantW, wantH} {
					t.Fatalf("origin[%d]=%v want [%d %d]", i, origins[i], wantW, wantH)
				}
				got := data[i*sampleSize : (i+1)*sampleSize]
				if !reflect.DeepEqual(got, want) {
					t.Fatalf("batch image %d CHW mismatch", i)
				}
			}
		})
	}
}

func TestPreprocessSquareDefaultOptions(t *testing.T) {
	if SquareResizeInterpolation == SquareResizeTorchBilinear {
		t.Fatal("resize modes must be distinct")
	}
	cfg := DefaultPreprocessConfig()
	img := squareFixtureImage("rgba")
	got, _, _, err := PreprocessSquare(img, 4, cfg, SquareResizeInterpolation)
	if err != nil {
		t.Fatalf("default preprocessing: %v", err)
	}
	if len(got) != 3*4*4 {
		t.Fatalf("CHW len=%d want %d", len(got), 3*4*4)
	}
}

func TestPreprocessSquareErrors(t *testing.T) {
	cfg := DefaultPreprocessConfig()
	if _, _, _, err := PreprocessSquare(nil, 8, cfg, SquareResizeInterpolation); err == nil {
		t.Fatal("nil image must fail")
	}
	img := squareFixtureImage("rgba")
	if _, _, _, err := PreprocessSquare(img, 0, cfg, SquareResizeInterpolation); err == nil {
		t.Fatal("zero input size must fail")
	}
	if _, _, _, err := PreprocessSquare(img, -4, cfg, SquareResizeInterpolation); err == nil {
		t.Fatal("negative input size must fail")
	}
	if data, origins, err := PreprocessSquareBatch(nil, 8, cfg, SquareResizeInterpolation); err != nil || data != nil || origins != nil {
		t.Fatalf("empty batch got data=%v origins=%v err=%v want nil,nil,nil", data, origins, err)
	}
	if data, origins, err := PreprocessSquareBatch([]image.Image{img, nil}, 8, cfg, SquareResizeInterpolation); err == nil || data != nil || origins != nil {
		t.Fatalf("nil image in batch got data=%v origins=%v err=%v want error", data, origins, err)
	} else if err.Error() != "input image at index 1 is nil" {
		t.Fatalf("nil image error=%q want index 1", err.Error())
	}
	if _, _, err := PreprocessSquareBatch([]image.Image{img}, 0, cfg, SquareResizeInterpolation); err == nil {
		t.Fatal("zero input size in batch must fail")
	}
}

func TestPreprocessSquareRealImagesParity(t *testing.T) {
	images := []string{"test.png", "ship.jpg", "person.jpg"}
	for _, name := range images {
		path := filepath.Join("..", "examples", name)
		f, err := os.Open(path)
		if err != nil {
			t.Skipf("example image %s not available: %v", path, err)
		}
		img, _, decodeErr := image.Decode(f)
		_ = f.Close()
		if decodeErr != nil {
			t.Fatalf("decode %s: %v", path, decodeErr)
		}
		for _, modeCase := range []struct {
			name string
			mode SquareResizeMode
		}{
			{"standard", SquareResizeInterpolation},
			{"torch_bilinear", SquareResizeTorchBilinear},
		} {
			t.Run(name+"/"+modeCase.name, func(t *testing.T) {
				cfg := DefaultImageNetPreprocessConfig()
				got, gotW, gotH, err := PreprocessSquare(img, 160, cfg, modeCase.mode)
				if err != nil {
					t.Fatalf("PreprocessSquare: %v", err)
				}
				want, wantW, wantH, err := referencePreprocessSquare(img, 160, cfg, modeCase.mode)
				if err != nil {
					t.Fatalf("reference: %v", err)
				}
				if gotW != wantW || gotH != wantH {
					t.Fatalf("origin=(%d,%d) want (%d,%d)", gotW, gotH, wantW, wantH)
				}
				if !reflect.DeepEqual(got, want) {
					t.Fatalf("real-image CHW mismatch for %s", name)
				}
			})
		}
	}
}
