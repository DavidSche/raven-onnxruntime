package vision

import (
	"fmt"
	"image"
)

// SquareResizeMode selects the resampling kernel used when preparing square
// model inputs.
type SquareResizeMode int

const (
	// SquareResizeInterpolation uses cfg.Interpolation via Resize, matching the
	// generic PIL-compatible preprocessing path shared by most vision models.
	SquareResizeInterpolation SquareResizeMode = iota
	// SquareResizeTorchBilinear uses ResizeTorchBilinear, matching torchvision
	// F.resize(antialias=False) (align_corners=False) used by RF-DETR.
	SquareResizeTorchBilinear
)

func resizeSquare(img image.Image, inputSize int, ppCfg PreprocessConfig, mode SquareResizeMode) *image.RGBA {
	switch mode {
	case SquareResizeTorchBilinear:
		return ResizeTorchBilinear(img, inputSize, inputSize)
	default:
		return Resize(img, inputSize, inputSize, ppCfg.Interpolation)
	}
}

// PreprocessSquare resizes one image to inputSize×inputSize, normalizes it
// according to ppCfg and returns row-major CHW float32 data, the original
// width, and the original height. The pixel path is the same as the
// per-model implementations it replaces (Resize/ResizeTorchBilinear followed
// by FillCHWFromImage), so outputs stay byte-identical.
func PreprocessSquare(img image.Image, inputSize int, ppCfg PreprocessConfig, mode SquareResizeMode) ([]float32, int, int, error) {
	if img == nil {
		return nil, 0, 0, fmt.Errorf("input image is nil")
	}
	if inputSize <= 0 {
		return nil, 0, 0, fmt.Errorf("invalid input size: %d", inputSize)
	}
	bounds := img.Bounds()
	origW, origH := bounds.Dx(), bounds.Dy()

	means, stds := GetNormalizeParams(ppCfg)
	resized := resizeSquare(img, inputSize, ppCfg, mode)

	data := make([]float32, 3*inputSize*inputSize)
	planeSize := inputSize * inputSize
	if err := FillCHWFromImage(data, resized, planeSize, inputSize, inputSize, inputSize, means, stds); err != nil {
		return nil, 0, 0, fmt.Errorf("failed to fill CHW data: %w", err)
	}
	return data, origW, origH, nil
}

// PreprocessSquareBatch applies PreprocessSquare to every image and packs the
// results into one contiguous [len(imgs), 3, inputSize, inputSize] buffer. An
// empty batch returns nil data and nil origins with no error; a nil image at
// index i returns an error naming the index. The per-image outputs are
// byte-identical to PreprocessSquare.
func PreprocessSquareBatch(imgs []image.Image, inputSize int, ppCfg PreprocessConfig, mode SquareResizeMode) ([]float32, [][2]int, error) {
	if len(imgs) == 0 {
		return nil, nil, nil
	}
	if inputSize <= 0 {
		return nil, nil, fmt.Errorf("invalid input size: %d", inputSize)
	}

	batchSize := len(imgs)
	planeSize := inputSize * inputSize
	sampleSize := 3 * planeSize
	data := make([]float32, batchSize*sampleSize)
	origins := make([][2]int, batchSize)

	means, stds := GetNormalizeParams(ppCfg)
	for i, img := range imgs {
		if img == nil {
			return nil, nil, fmt.Errorf("input image at index %d is nil", i)
		}
		bounds := img.Bounds()
		origins[i] = [2]int{bounds.Dx(), bounds.Dy()}

		resized := resizeSquare(img, inputSize, ppCfg, mode)
		base := i * sampleSize
		if err := FillCHWFromImage(data[base:base+sampleSize], resized, planeSize, inputSize, inputSize, inputSize, means, stds); err != nil {
			return nil, nil, fmt.Errorf("failed to fill CHW data for image %d: %w", i, err)
		}
	}
	return data, origins, nil
}
