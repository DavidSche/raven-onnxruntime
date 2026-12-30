// Package sam3util centralizes the image-normalization, fast-sigmoid, and
// logits-upscaling helpers shared by the SAM3 and EfficientSAM3 engines.
package sam3util

import "image"

// PreprocessImage converts src into a CHW float32 tensor normalized to
// [-1, 1] using the SAM3 pixel convention. The first bounds.Dx()/bounds.Dy()
// source pixels are written row-major into targetW x targetH planes.
func PreprocessImage(src image.Image, targetW, targetH int) []float32 {
	bounds := src.Bounds()
	w, h := bounds.Dx(), bounds.Dy()
	data := make([]float32, 3*targetW*targetH)

	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			r, g, b, _ := src.At(bounds.Min.X+x, bounds.Min.Y+y).RGBA()
			rf := float32(r>>8)/127.5 - 1.0
			gf := float32(g>>8)/127.5 - 1.0
			bf := float32(b>>8)/127.5 - 1.0

			idx := y*targetW + x
			data[idx] = rf
			data[targetW*targetH+idx] = gf
			data[2*targetW*targetH+idx] = bf
		}
	}
	return data
}

// Sigmoid evaluates the SAM3 fast polynomial logistic approximation, using
// the numerically stable branch for negative inputs.
func Sigmoid(x float32) float32 {
	if x >= 0 {
		return 1.0 / (1.0 + fastExp(-x))
	}
	t := fastExp(x)
	return t / (1.0 + t)
}

func fastExp(x float32) float32 {
	x = 1.0 + x/1024.0
	x *= x
	x *= x
	x *= x
	x *= x
	x *= x
	x *= x
	x *= x
	x *= x
	x *= x
	x *= x
	return x
}

// UpscaleMaskLogits bilinearly resamples a logits plane into a dstW x dstH
// binary mask thresholded with maskThreshold. Degenerate source planes or an
// empty destination return an all-zero mask.
func UpscaleMaskLogits(logits []float32, logitsH, logitsW, dstW, dstH int, maskThreshold float32) []uint8 {
	output := make([]uint8, dstW*dstH)
	if logitsH < 2 || logitsW < 2 || dstW == 0 || dstH == 0 {
		return output
	}
	xRatio := float32(logitsW) / float32(dstW)
	yRatio := float32(logitsH) / float32(dstH)

	for y := 0; y < dstH; y++ {
		srcYf := float32(y) * yRatio
		srcY0 := int(srcYf)
		if srcY0 >= logitsH-1 {
			srcY0 = logitsH - 2
		}
		srcY1 := srcY0 + 1
		fy := srcYf - float32(srcY0)

		for x := 0; x < dstW; x++ {
			srcXf := float32(x) * xRatio
			srcX0 := int(srcXf)
			if srcX0 >= logitsW-1 {
				srcX0 = logitsW - 2
			}
			srcX1 := srcX0 + 1
			fx := srcXf - float32(srcX0)

			v00 := logits[srcY0*logitsW+srcX0]
			v01 := logits[srcY0*logitsW+srcX1]
			v10 := logits[srcY1*logitsW+srcX0]
			v11 := logits[srcY1*logitsW+srcX1]

			val := v00*(1-fx)*(1-fy) + v01*fx*(1-fy) + v10*(1-fx)*fy + v11*fx*fy

			if val > maskThreshold {
				output[y*dstW+x] = 255
			} else {
				output[y*dstW+x] = 0
			}
		}
	}
	return output
}
