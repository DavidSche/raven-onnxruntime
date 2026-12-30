package dfine

import (
	"image"

	ort "github.com/DavidSche/raven-onnxruntime/ort"
	"github.com/DavidSche/raven-onnxruntime/vision"
	"github.com/DavidSche/raven-onnxruntime/vision/internal/modelutil"
)

// detectInputSizeAndDynamicBatch detects the input resolution and whether
// the model supports a dynamic batch dimension.
func detectInputSizeAndDynamicBatch(modelPath string) (int, bool) {
	return modelutil.ResolveModelInputSize(modelPath, modelutil.FamilyDFINE, modelutil.ShapeMode4DOr3D, false, 640)
}

// ---------------------------------------------------------------------------
// Image preprocessing
// ---------------------------------------------------------------------------

// preprocessBatch resizes and normalizes a batch of images.
func preprocessBatch(imgs []image.Image, inputSize int, session *ort.Session, ppCfg vision.PreprocessConfig) (*ort.Value, []imageParams, error) {
	if len(imgs) == 0 {
		return nil, nil, nil
	}
	data, origins, err := vision.PreprocessSquareBatch(imgs, inputSize, ppCfg, vision.SquareResizeInterpolation)
	if err != nil {
		return nil, nil, err
	}
	paramsList := make([]imageParams, len(origins))
	for i, origin := range origins {
		paramsList[i] = imageParams{OrigW: origin[0], OrigH: origin[1]}
	}
	tensor, err := session.NewTensor([]int64{int64(len(origins)), 3, int64(inputSize), int64(inputSize)}, data)
	return tensor, paramsList, err
}

// ---------------------------------------------------------------------------
// Math helpers
// ---------------------------------------------------------------------------

func sigmoid(x float32) float32 {
	return modelutil.Sigmoid(x)
}

// ---------------------------------------------------------------------------
// Box coordinate conversion
// ---------------------------------------------------------------------------

// boxXyxyToOrigScale converts xyxy pixel coordinates from the model input
// resolution to the original image dimensions. D-FINE and D-FINE-seg ONNX
// models output boxes in absolute pixel coordinates on the model input grid.
func boxXyxyToOrigScale(x1, y1, x2, y2 float32, inputSize, origW, origH int) image.Rectangle {
	return modelutil.BoxXyxyToOrigScale(x1, y1, x2, y2, inputSize, origW, origH)
}

// ---------------------------------------------------------------------------
// Mask resizing
// ---------------------------------------------------------------------------

// resizeMask takes a per-query mask plane at low resolution (e.g. 160×160),
// extracts the region corresponding to the detection box, and produces a
// binarized full-resolution (origW×origH) mask. The mask tensor from the model
// is already sigmoid-applied (output range [0, 1]), so no further sigmoid is
// applied.
func resizeMask(maskData []float32, maskH, maskW int, origBox image.Rectangle, origW, origH int, maskThreshold float32) *image.Gray {
	return modelutil.ResizeMask(maskData, maskH, maskW, origBox, origW, origH, maskThreshold, modelutil.MaskProbability)
}
