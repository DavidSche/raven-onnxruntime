package efficientsam3

import (
	"image"

	"github.com/DavidSche/raven-onnxruntime/vision/internal/sam3util"
)

func preprocessImage(src image.Image, targetW, targetH int) []float32 {
	return sam3util.PreprocessImage(src, targetW, targetH)
}

func sigmoid(x float32) float32 {
	return sam3util.Sigmoid(x)
}

func upscaleMaskLogits(logits []float32, logitsH, logitsW, dstW, dstH int) []uint8 {
	return sam3util.UpscaleMaskLogits(logits, logitsH, logitsW, dstW, dstH, maskThreshold)
}
