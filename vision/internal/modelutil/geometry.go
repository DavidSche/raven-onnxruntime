package modelutil

import (
	"image"
	"image/color"
	"math"
)

// Sigmoid computes the logistic function 1/(1+exp(-x)) in float32.
func Sigmoid(x float32) float32 {
	return 1.0 / (1.0 + float32(math.Exp(float64(-x))))
}

// BoxCxcywhToXyxy converts normalized center-format (cx, cy, w, h)
// coordinates to pixel-space xyxy coordinates clipped to the original image.
func BoxCxcywhToXyxy(cx, cy, w, h float32, origW, origH int) image.Rectangle {
	x1 := cx - w/2
	y1 := cy - h/2
	x2 := cx + w/2
	y2 := cy + h/2

	origX1 := max(0, int(x1*float32(origW)))
	origY1 := max(0, int(y1*float32(origH)))
	origX2 := min(origW, int(x2*float32(origW)))
	origY2 := min(origH, int(y2*float32(origH)))

	return image.Rect(origX1, origY1, origX2, origY2)
}

// BoxXyxyToOrigScale converts xyxy pixel coordinates on a square model input
// grid (inputSize x inputSize) back to the original image dimensions, clipping
// the result to the image bounds.
func BoxXyxyToOrigScale(x1, y1, x2, y2 float32, inputSize, origW, origH int) image.Rectangle {
	scaleX := float32(origW) / float32(inputSize)
	scaleY := float32(origH) / float32(inputSize)

	origX1 := max(0, int(x1*scaleX))
	origY1 := max(0, int(y1*scaleY))
	origX2 := min(origW, int(x2*scaleX))
	origY2 := min(origH, int(y2*scaleY))

	return image.Rect(origX1, origY1, origX2, origY2)
}

// LetterboxPointToOrig maps one model-space point back to original image
// coordinates, subtracting letterbox padding, dividing by the scale, and
// clamping to the original image bounds.
func LetterboxPointToOrig(x, y float32, p LetterboxImageParams) image.Point {
	return image.Point{
		X: min(max(0, int((x-float32(p.PadX))/p.Scale)), p.OrigW),
		Y: min(max(0, int((y-float32(p.PadY))/p.Scale)), p.OrigH),
	}
}

// LetterboxBoxToOrig maps an xyxy box from letterboxed model-input pixels back
// to original image pixels by removing padding and dividing by the letterbox
// scale, then clipping to the original image bounds.
func LetterboxBoxToOrig(x1, y1, x2, y2 float32, p LetterboxImageParams) image.Rectangle {
	origX1 := max(0, int((x1-float32(p.PadX))/p.Scale))
	origY1 := max(0, int((y1-float32(p.PadY))/p.Scale))
	origX2 := min(p.OrigW, int((x2-float32(p.PadX))/p.Scale))
	origY2 := min(p.OrigH, int((y2-float32(p.PadY))/p.Scale))
	return image.Rect(origX1, origY1, origX2, origY2)
}

// MaskActivation selects how mask values are interpreted before thresholding.
type MaskActivation int

const (
	// MaskProbability means the mask tensor already holds probabilities in
	// [0, 1]; values are compared with maskThreshold directly.
	MaskProbability MaskActivation = iota
	// MaskLogits means the mask tensor holds logits; Sigmoid is applied before
	// comparing with maskThreshold.
	MaskLogits
)

// ResizeMask projects a low-resolution per-query mask plane into the
// detection box on a full-resolution grayscale canvas, thresholding each
// sampled value according to activation. Pixels outside origBox stay black.
func ResizeMask(maskData []float32, maskH, maskW int, origBox image.Rectangle, origW, origH int, maskThreshold float32, activation MaskActivation) *image.Gray {
	finalMask := image.NewGray(image.Rect(0, 0, origW, origH))

	scaleX := float32(maskW) / float32(origW)
	scaleY := float32(maskH) / float32(origH)

	for y := origBox.Min.Y; y < origBox.Max.Y; y++ {
		for x := origBox.Min.X; x < origBox.Max.X; x++ {
			mx := int(float32(x) * scaleX)
			my := int(float32(y) * scaleY)

			if mx >= 0 && mx < maskW && my >= 0 && my < maskH {
				val := maskData[my*maskW+mx]
				if activation == MaskLogits {
					val = Sigmoid(val)
				}
				if val > maskThreshold {
					finalMask.SetGray(x, y, color.Gray{Y: 255})
				}
			}
		}
	}

	return finalMask
}
