package imageproc

import (
	"errors"
	"image"
)

// DefaultCNNImageSize is the mask-decoder CNN input resolution pinned by the
// official WeVisOne-VL config (cnn_image_size=1024).
const DefaultCNNImageSize = 1024

// CNNInput is the Phase-2 mask-decoder RGB input: anisotropic Pillow-compatible
// bicubic resize of the original RGB image straight to
// [3, Size, Size], float32 / 255.0 (value range 0..1), CHW row-major.
//
// This canvas is intentionally different from the Qwen smart-resize/merge-grid
// pipeline used by the vision encoder (Process). Do not feed Process output
// into the mask decoder CNN.
type CNNInput struct {
	Size int
	// Data is [3, Size, Size] row-major float32 (red plane, green plane, blue
	// plane), each value computed as float32(byte)/255.0 to match numpy/PyTorch.
	Data []float32
}

// Shape returns the ONNX [N,C,H,W] shape for one image.
func (c *CNNInput) Shape() [4]int {
	return [4]int{1, 3, c.Size, c.Size}
}

// ProcessCNN converts img to RGB, resizes it anisotropically to
// size x size with Pillow-compatible bicubic filtering, and scales to float32
// [3,size,size] in [0,1]. size must be positive (official default 1024).
func ProcessCNN(img image.Image, size int) (*CNNInput, error) {
	if size <= 0 {
		return nil, errors.New("imageproc: cnn image size must be positive")
	}
	rgb, err := ToRGB(img)
	if err != nil {
		return nil, err
	}
	resized, err := ResizeBicubic(rgb, size, size)
	if err != nil {
		return nil, err
	}
	n := size * size
	data := make([]float32, 3*n)
	rOut := data[0:n]
	gOut := data[n : 2*n]
	bOut := data[2*n : 3*n]
	for i := 0; i < n; i++ {
		j := i * 3
		rOut[i] = float32(resized.Pix[j]) / float32(255.0)
		gOut[i] = float32(resized.Pix[j+1]) / float32(255.0)
		bOut[i] = float32(resized.Pix[j+2]) / float32(255.0)
	}
	return &CNNInput{Size: size, Data: data}, nil
}
