package imageproc

import (
	"fmt"
	"math"
)

const bicubicPrecisionBits = 32 - 8 - 2 // Pillow PRECISION_BITS = 22

type coeffSet struct {
	ksize  int
	bounds []int // [2*outSize] -> xmin, xmax-count
	coeffs []int32
}

// bicubicFilter is Pillow's bicubic_filter with a=-0.5. Operation grouping
// intentionally matches the C source so coefficient rounding is identical.
func bicubicFilter(x float64) float64 {
	const a = -0.5
	if x < 0.0 {
		x = -x
	}
	if x < 1.0 {
		return ((a+2.0)*x-(a+3.0))*x*x + 1
	}
	if x < 2.0 {
		return (((x-5)*x+8)*x - 4) * a
	}
	return 0.0
}

// precomputeCoeffs ports Pillow's precompute_coeffs + normalize_coeffs_8bpc
// (Resample.c) for no-box full-image resizing: in0=0, in1=inSize.
func precomputeCoeffs(inSize, outSize int) (*coeffSet, error) {
	if inSize <= 0 || outSize <= 0 {
		return nil, fmt.Errorf("imageproc: invalid resize dimensions in=%d out=%d", inSize, outSize)
	}
	const supportRadius = 2.0 // BICUBIC.support
	// C stores in0/in1 as float and computes (in1-in0) in float precision.
	in0 := float32(0)
	in1 := float32(inSize)
	scale := float64(in1-in0) / float64(outSize)
	filterscale := scale
	if filterscale < 1.0 {
		filterscale = 1.0
	}
	support := supportRadius * filterscale
	ksize := int(math.Ceil(support))*2 + 1
	if ksize <= 0 {
		return nil, fmt.Errorf("imageproc: invalid filter kernel size %d", ksize)
	}
	if int64(outSize)*int64(ksize) > int64(int(^uint(0)>>1))/16 {
		return nil, fmt.Errorf("imageproc: resize coefficient table too large (%d x %d)", outSize, ksize)
	}
	bounds := make([]int, outSize*2)
	kk := make([]float64, outSize*ksize)
	for xx := 0; xx < outSize; xx++ {
		center := float64(in0) + (float64(xx)+0.5)*scale
		ww := 0.0
		ss := 1.0 / filterscale
		xmin := int(center - support + 0.5)
		if xmin < 0 {
			xmin = 0
		}
		xmax := int(center + support + 0.5)
		if xmax > inSize {
			xmax = inSize
		}
		xmax -= xmin
		k := kk[xx*ksize : (xx+1)*ksize]
		for x := 0; x < xmax; x++ {
			w := bicubicFilter((float64(x+xmin) - center + 0.5) * ss)
			k[x] = w
			ww += w
		}
		for x := 0; x < xmax; x++ {
			if ww != 0.0 {
				k[x] /= ww
			}
		}
		for x := xmax; x < ksize; x++ {
			k[x] = 0
		}
		bounds[xx*2] = xmin
		bounds[xx*2+1] = xmax
	}

	// normalize_coeffs_8bpc: reuse buffer in place, round with +/-0.5.
	coeffs := make([]int32, len(kk))
	const one = float64(1 << bicubicPrecisionBits)
	for i, v := range kk {
		if v < 0 {
			coeffs[i] = int32(-0.5 + v*one)
		} else {
			coeffs[i] = int32(0.5 + v*one)
		}
	}
	return &coeffSet{ksize: ksize, bounds: bounds, coeffs: coeffs}, nil
}

func clip8(acc int64) byte {
	v := acc >> bicubicPrecisionBits
	if v < 0 {
		return 0
	}
	if v > 255 {
		return 255
	}
	return byte(v)
}

func resampleHorizontal(src *RGBImage, outW int, cs *coeffSet) (*RGBImage, error) {
	out, err := NewRGBImage(outW, src.Height)
	if err != nil {
		return nil, err
	}
	const initAcc = int64(1) << (bicubicPrecisionBits - 1)
	for yy := 0; yy < src.Height; yy++ {
		srcRow := src.Pix[yy*src.Width*3:]
		dstRow := out.Pix[yy*outW*3:]
		for xx := 0; xx < outW; xx++ {
			xmin := cs.bounds[xx*2]
			xmax := cs.bounds[xx*2+1]
			k := cs.coeffs[xx*cs.ksize : (xx+1)*cs.ksize]
			ss0, ss1, ss2 := initAcc, initAcc, initAcc
			for x := 0; x < xmax; x++ {
				kv := int64(k[x])
				idx := (xmin + x) * 3
				ss0 += int64(srcRow[idx]) * kv
				ss1 += int64(srcRow[idx+1]) * kv
				ss2 += int64(srcRow[idx+2]) * kv
			}
			dstRow[xx*3] = clip8(ss0)
			dstRow[xx*3+1] = clip8(ss1)
			dstRow[xx*3+2] = clip8(ss2)
		}
	}
	return out, nil
}

func resampleVertical(src *RGBImage, outH int, cs *coeffSet) (*RGBImage, error) {
	out, err := NewRGBImage(src.Width, outH)
	if err != nil {
		return nil, err
	}
	const initAcc = int64(1) << (bicubicPrecisionBits - 1)
	for yy := 0; yy < outH; yy++ {
		ymin := cs.bounds[yy*2]
		ymax := cs.bounds[yy*2+1]
		k := cs.coeffs[yy*cs.ksize : (yy+1)*cs.ksize]
		dstRow := out.Pix[yy*src.Width*3:]
		for xx := 0; xx < src.Width; xx++ {
			ss0, ss1, ss2 := initAcc, initAcc, initAcc
			for y := 0; y < ymax; y++ {
				kv := int64(k[y])
				idx := ((ymin+y)*src.Width + xx) * 3
				ss0 += int64(src.Pix[idx]) * kv
				ss1 += int64(src.Pix[idx+1]) * kv
				ss2 += int64(src.Pix[idx+2]) * kv
			}
			dstRow[xx*3] = clip8(ss0)
			dstRow[xx*3+1] = clip8(ss1)
			dstRow[xx*3+2] = clip8(ss2)
		}
	}
	return out, nil
}

// ResizeBicubic resizes an RGB image exactly like Pillow 12.2
// Image.resize((width, height), Image.Resampling.BICUBIC) for 8-bit RGB
// (separable integer fixed-point passes with 22 fractional bits). Pillow's
// need_horizontal/need_vertical short-circuits are preserved.
func ResizeBicubic(src *RGBImage, width, height int) (*RGBImage, error) {
	if src == nil {
		return nil, fmt.Errorf("imageproc: nil source image")
	}
	if width <= 0 || height <= 0 {
		return nil, fmt.Errorf("imageproc: invalid resize target %dx%d", width, height)
	}
	if len(src.Pix) != src.Width*src.Height*3 {
		return nil, fmt.Errorf("imageproc: inconsistent source buffer length %d for %dx%d", len(src.Pix), src.Width, src.Height)
	}
	needHorizontal := width != src.Width
	needVertical := height != src.Height
	if !needHorizontal && !needVertical {
		return src.Clone(), nil
	}
	cur := src
	if needHorizontal {
		csH, err := precomputeCoeffs(src.Width, width)
		if err != nil {
			return nil, err
		}
		cur, err = resampleHorizontal(cur, width, csH)
		if err != nil {
			return nil, err
		}
	}
	if needVertical {
		csV, err := precomputeCoeffs(src.Height, height)
		if err != nil {
			return nil, err
		}
		cur, err = resampleVertical(cur, height, csV)
		if err != nil {
			return nil, err
		}
	}
	return cur, nil
}
