package ltdetr

import (
	"image"

	ort "github.com/DavidSche/raven-onnxruntime/ort"
	"github.com/DavidSche/raven-onnxruntime/vision"
	"github.com/DavidSche/raven-onnxruntime/vision/internal/modelutil"
)

// imageParams aliases the shared square-input geometry record.
type imageParams = modelutil.SquareImageParams

func detectInputSizeAndDynamicBatch(modelPath string) (int, bool) {
	return modelutil.ResolveModelInputSize(modelPath, modelutil.FamilyLTDETR, modelutil.ShapeMode3D, false, 640)
}

func parseOnnxInputSizeAndDynamicBatch(modelPath string) (int, bool, error) {
	return modelutil.ParseONNXInputSizeAndDynamicBatch(modelPath, modelutil.ShapeMode3D)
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

// boxXyxyToOrigScale converts xyxy pixel coordinates from the model input size
// to the original image scale. LTDETR ONNX outputs boxes in xyxy absolute pixel
// coordinates relative to the input resolution (e.g. 640x640).
func boxXyxyToOrigScale(x1, y1, x2, y2 float32, inputSize int, origW, origH int) image.Rectangle {
	return modelutil.BoxXyxyToOrigScale(x1, y1, x2, y2, inputSize, origW, origH)
}
