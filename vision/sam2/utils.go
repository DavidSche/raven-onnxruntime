package sam2

import (
	"image"

	"github.com/DavidSche/raven-onnxruntime/vision/internal/samutil"
)

var (
	imagenetMean = [3]float32{MeanR, MeanG, MeanB}
	imagenetStd  = [3]float32{StdR, StdG, StdB}
)

// normalizeAndPad normalizes and pads the image
func normalizeAndPad(src image.Image, targetW, targetH int) []float32 {
	return samutil.NormalizeImageNetCHW(src, targetW, targetH, imagenetMean, imagenetStd)
}

// upscaleMaskLogits upscales mask logits to original image size
func upscaleMaskLogits(logits []float32, logitsDim, validW, validH, dstW, dstH int) []uint8 {
	return samutil.UpscaleMaskLogitsNearest(logits, logitsDim, validW, validH, dstW, dstH, maskThreshold)
}
