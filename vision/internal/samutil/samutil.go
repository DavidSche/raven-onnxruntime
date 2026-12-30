// Package samutil holds shared SAM-family preprocessing and mask helpers.
//
// The SAM3/EfficientSAM3 helpers remain in vision/internal/sam3util because
// their historical hashes are part of frozen Phase 22/23 validation evidence;
// this package centralizes the SAM2 ImageNet-normalized preprocessing and
// nearest-neighbor mask upscale so sam2 no longer carries private copies.
package samutil

import "image"

// NormalizeImageNetCHW resizes nothing; it copies the first bounds.Dx() and
// bounds.Dy() source pixels row-major into targetW x targetH CHW float32
// planes and applies (pixel/65535 - mean) / std per channel. The RGBA channel
// conversion is identical to sam2's historical normalizeAndPad implementation,
// including 16-bit RGBA values and sub-image bounds handling.
func NormalizeImageNetCHW(src image.Image, targetW, targetH int, mean, std [3]float32) []float32 {
	if targetW <= 0 || targetH <= 0 {
		return nil
	}
	bounds := src.Bounds()
	w, h := bounds.Dx(), bounds.Dy()
	if w > targetW {
		w = targetW
	}
	if h > targetH {
		h = targetH
	}
	data := make([]float32, 3*targetW*targetH)
	plane := targetW * targetH

	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			r, g, b, _ := src.At(bounds.Min.X+x, bounds.Min.Y+y).RGBA()
			rf := float32(r) / 65535.0
			gf := float32(g) / 65535.0
			bf := float32(b) / 65535.0

			rf = (rf - mean[0]) / std[0]
			gf = (gf - mean[1]) / std[1]
			bf = (bf - mean[2]) / std[2]

			idx := y*targetW + x
			data[idx] = rf
			data[plane+idx] = gf
			data[2*plane+idx] = bf
		}
	}
	return data
}

// UpscaleMaskLogitsNearest expands a validW x validH logits plane (stored with
// row stride logitsDim) to dstW x dstH using nearest-neighbor sampling and
// thresholds with strict '>': values above maskThreshold become 255, others 0.
// Degenerate dimensions or an undersized logits slice yield an all-zero mask.
func UpscaleMaskLogitsNearest(logits []float32, logitsDim, validW, validH, dstW, dstH int, maskThreshold float32) []uint8 {
	output := make([]uint8, max0(dstW*dstH))
	if validW <= 0 || validH <= 0 || dstW <= 0 || dstH <= 0 {
		return output
	}
	if logitsDim <= 0 || validW > logitsDim || validH > logitsDim || len(logits) < validH*logitsDim {
		return output
	}
	xRatio := float32(validW) / float32(dstW)
	yRatio := float32(validH) / float32(dstH)

	for y := 0; y < dstH; y++ {
		srcY := int(float32(y) * yRatio)
		if srcY >= validH {
			srcY = validH - 1
		}
		for x := 0; x < dstW; x++ {
			srcX := int(float32(x) * xRatio)
			if srcX >= validW {
				srcX = validW - 1
			}

			val := logits[srcY*logitsDim+srcX]
			if val > maskThreshold {
				output[y*dstW+x] = 255
			} else {
				output[y*dstW+x] = 0
			}
		}
	}
	return output
}

func max0(n int) int {
	if n < 0 {
		return 0
	}
	return n
}
