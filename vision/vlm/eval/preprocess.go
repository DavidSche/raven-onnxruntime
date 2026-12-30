package eval

import (
	"bytes"
	"fmt"
	"image"
	"image/draw"
	"image/jpeg"
	_ "image/png"
	"math"
	"os"
)

const (
	// DefaultPreprocessWidth is the /e/vlm_bench reference contract: resize
	// images wider than 1280 px while keeping aspect ratio.
	DefaultPreprocessWidth = 1280
	// PreprocessJPEGQuality is the reference JPEG quality for detector input.
	PreprocessJPEGQuality = 85
)

// PreprocessBenchImage mirrors /e/vlm_bench/detectors.py _prep and dataset.py:
// decode the source image, area-resize to maxWidth when wider, encode JPEG at
// quality 85, then decode it to image.Image for the vision preprocessor.
// maxWidth <= 0 selects DefaultPreprocessWidth. The returned width/height are
// the post-resize dimensions before JPEG encoding.
func PreprocessBenchImage(data []byte, maxWidth int) (image.Image, int, int, error) {
	if len(data) == 0 {
		return nil, 0, 0, fmt.Errorf("preprocess: empty image data")
	}
	src, _, err := image.Decode(bytes.NewReader(data))
	if err != nil {
		return nil, 0, 0, fmt.Errorf("preprocess: decode image: %w", err)
	}
	return PreprocessBenchSource(src, maxWidth)
}

// BenchTargetSize returns the post-resize dimensions for an ow×oh image under
// the reference contract: only images wider than maxWidth are scaled to width
// maxWidth, preserving aspect ratio with round-to-nearest-even (Python round).
// maxWidth <= 0 selects DefaultPreprocessWidth.
func BenchTargetSize(ow, oh, maxWidth int) (int, int) {
	if maxWidth <= 0 {
		maxWidth = DefaultPreprocessWidth
	}
	if ow <= 0 || oh <= 0 || ow <= maxWidth {
		return ow, oh
	}
	wh := int(math.RoundToEven(float64(oh) * float64(maxWidth) / float64(ow)))
	if wh < 1 {
		wh = 1
	}
	return maxWidth, wh
}

// PreprocessBenchSource applies the resize and JPEG round-trip contract to an
// already decoded image.
func PreprocessBenchSource(src image.Image, maxWidth int) (image.Image, int, int, error) {
	if src == nil {
		return nil, 0, 0, fmt.Errorf("preprocess: nil source image")
	}
	b := src.Bounds()
	ow, oh := b.Dx(), b.Dy()
	if ow <= 0 || oh <= 0 {
		return nil, 0, 0, fmt.Errorf("preprocess: empty image bounds %v", b)
	}
	work := src
	ww, wh := BenchTargetSize(ow, oh, maxWidth)
	if ww != ow || wh != oh {
		resized, err := AreaResize(src, ww, wh)
		if err != nil {
			return nil, 0, 0, err
		}
		work = resized
	}
	out, err := RoundTripJPEG(work, PreprocessJPEGQuality)
	if err != nil {
		return nil, 0, 0, err
	}
	return out, ww, wh, nil
}

// PreprocessBenchFile reads path and applies PreprocessBenchImage.
func PreprocessBenchFile(path string, maxWidth int) (image.Image, int, int, error) {
	if path == "" {
		return nil, 0, 0, fmt.Errorf("preprocess: empty image path")
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, 0, 0, fmt.Errorf("preprocess: read %s: %w", path, err)
	}
	return PreprocessBenchImage(data, maxWidth)
}

// RoundTripJPEG encodes src as JPEG and decodes it again, matching the
// reference detector pipeline that sends JPEG Q85 bytes to the model.
func RoundTripJPEG(src image.Image, quality int) (image.Image, error) {
	if src == nil {
		return nil, fmt.Errorf("preprocess: nil image for JPEG encoding")
	}
	if quality < 1 || quality > 100 {
		return nil, fmt.Errorf("preprocess: invalid JPEG quality %d (want 1..100)", quality)
	}
	var buf bytes.Buffer
	if err := jpeg.Encode(&buf, src, &jpeg.Options{Quality: quality}); err != nil {
		return nil, fmt.Errorf("preprocess: encode JPEG: %w", err)
	}
	out, err := jpeg.Decode(bytes.NewReader(buf.Bytes()))
	if err != nil {
		return nil, fmt.Errorf("preprocess: decode JPEG: %w", err)
	}
	return out, nil
}

// AreaResize implements separable box/area downscaling close to OpenCV
// INTER_AREA for integer/float ratios, operating on opaque 8-bit RGB.
func AreaResize(src image.Image, dw, dh int) (*image.RGBA, error) {
	if src == nil {
		return nil, fmt.Errorf("preprocess: nil image for resize")
	}
	if dw <= 0 || dh <= 0 {
		return nil, fmt.Errorf("preprocess: invalid resize target %dx%d", dw, dh)
	}
	b := src.Bounds()
	sw, sh := b.Dx(), b.Dy()
	if sw <= 0 || sh <= 0 {
		return nil, fmt.Errorf("preprocess: empty image bounds %v", b)
	}
	rgba := image.NewRGBA(image.Rect(0, 0, sw, sh))
	draw.Draw(rgba, rgba.Bounds(), src, b.Min, draw.Src)

	tmp := make([]float64, dw*sh*3)
	for y := 0; y < sh; y++ {
		row := rgba.Pix[y*rgba.Stride:]
		for dx := 0; dx < dw; dx++ {
			x0 := float64(dx) * float64(sw) / float64(dw)
			x1 := float64(dx+1) * float64(sw) / float64(dw)
			ix0 := int(math.Floor(x0))
			ix1 := int(math.Ceil(x1))
			if ix1 > sw {
				ix1 = sw
			}
			var r, g, bl, wsum float64
			for sx := ix0; sx < ix1; sx++ {
				w := math.Min(x1, float64(sx+1)) - math.Max(x0, float64(sx))
				if w <= 0 {
					continue
				}
				p := row[sx*4:]
				r += float64(p[0]) * w
				g += float64(p[1]) * w
				bl += float64(p[2]) * w
				wsum += w
			}
			off := (y*dw + dx) * 3
			if wsum > 0 {
				tmp[off] = r / wsum
				tmp[off+1] = g / wsum
				tmp[off+2] = bl / wsum
			}
		}
	}
	dst := image.NewRGBA(image.Rect(0, 0, dw, dh))
	for dy := 0; dy < dh; dy++ {
		y0 := float64(dy) * float64(sh) / float64(dh)
		y1 := float64(dy+1) * float64(sh) / float64(dh)
		iy0 := int(math.Floor(y0))
		iy1 := int(math.Ceil(y1))
		if iy1 > sh {
			iy1 = sh
		}
		for dx := 0; dx < dw; dx++ {
			var r, g, bl, wsum float64
			for sy := iy0; sy < iy1; sy++ {
				w := math.Min(y1, float64(sy+1)) - math.Max(y0, float64(sy))
				if w <= 0 {
					continue
				}
				off := (sy*dw + dx) * 3
				r += tmp[off] * w
				g += tmp[off+1] * w
				bl += tmp[off+2] * w
				wsum += w
			}
			po := dy*dst.Stride + dx*4
			if wsum > 0 {
				dst.Pix[po] = clampByte(r / wsum)
				dst.Pix[po+1] = clampByte(g / wsum)
				dst.Pix[po+2] = clampByte(bl / wsum)
			}
			dst.Pix[po+3] = 255
		}
	}
	return dst, nil
}

func clampByte(v float64) uint8 {
	if v <= 0 {
		return 0
	}
	if v >= 255 {
		return 255
	}
	return uint8(math.Round(v))
}
