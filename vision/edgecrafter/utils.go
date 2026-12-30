package edgecrafter

import (
	"image"

	ort "github.com/DavidSche/raven-onnxruntime/ort"
	"github.com/DavidSche/raven-onnxruntime/vision"
	"github.com/DavidSche/raven-onnxruntime/vision/internal/modelutil"
)

// imageParams aliases the shared square-input geometry record.
type imageParams = modelutil.SquareImageParams

func detectInputSizeAndDynamicBatch(modelPath string) (int, bool) {
	return modelutil.ResolveModelInputSize(modelPath, modelutil.FamilyEdgeCrafter, modelutil.ShapeMode4D, false, 640)
}

func parseOnnxInputSizeAndDynamicBatch(modelPath string) (int, bool, error) {
	return modelutil.ParseONNXInputSizeAndDynamicBatch(modelPath, modelutil.ShapeMode4D)
}

func preprocess(img image.Image, inputSize int, session *ort.Session, ppCfg vision.PreprocessConfig) (*ort.Value, imageParams, error) {
	data, origW, origH, err := vision.PreprocessSquare(img, inputSize, ppCfg, vision.SquareResizeInterpolation)
	if err != nil {
		return nil, imageParams{}, err
	}
	tensor, err := session.NewTensor([]int64{1, 3, int64(inputSize), int64(inputSize)}, data)
	return tensor, imageParams{OrigW: origW, OrigH: origH}, err
}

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

func sigmoid(x float32) float32 {
	return modelutil.Sigmoid(x)
}

// boxCxcywhToXyxy converts center-format (cx, cy, w, h) normalized coordinates
// to pixel-space (x1, y1, x2, y2) coordinates.
// EdgeCrafter pred_boxes are in cxcywh normalized [0,1] format.
func boxCxcywhToXyxy(cx, cy, w, h float32, origW, origH int) image.Rectangle {
	return modelutil.BoxCxcywhToXyxy(cx, cy, w, h, origW, origH)
}

func resizeMask(maskData []float32, maskH, maskW int, origBox image.Rectangle, origW, origH int, maskThreshold float32) *image.Gray {
	return modelutil.ResizeMask(maskData, maskH, maskW, origBox, origW, origH, maskThreshold, modelutil.MaskLogits)
}
