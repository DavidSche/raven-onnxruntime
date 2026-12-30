package rfdetr

import (
	"image"

	ort "github.com/DavidSche/raven-onnxruntime/ort"
	"github.com/DavidSche/raven-onnxruntime/vision"
	"github.com/DavidSche/raven-onnxruntime/vision/internal/modelutil"
	"github.com/DavidSche/raven-onnxruntime/vision/internal/onnxmeta"
)

// imageParams aliases the shared square-input geometry record.
type imageParams = modelutil.SquareImageParams

func detectInputSize(modelPath string) int {
	size, _ := detectInputSizeAndDynamicBatch(modelPath)
	if size <= 0 {
		size = 640
	}
	return size
}

func detectInputSizeAndDynamicBatch(modelPath string) (int, bool) {
	return modelutil.ResolveModelInputSize(modelPath, modelutil.FamilyRFDETR, modelutil.ShapeMode4D, true, 640)
}

// parseOnnxMetadataResolution reads the top-level ModelProto “metadata_props“
// (field 14, repeated StringStringEntryProto: key=1, value=2) and returns the
// integer “resolution“ prop when present. Dynamic-shape exports (symbolic H/W
// dims, e.g. the raven-rfdetr exporter's dynamic_axes={0:batch,2:height,3:width})
// cannot report a concrete input size from the graph input dims alone, so this
// property supplies the resolution the graph was exported at.
func parseOnnxMetadataResolution(modelPath string) (int, bool) {
	return modelutil.ParseONNXMetadataResolution(modelPath)
}

func parseStringStringEntry(data []byte) (string, string, bool) {
	return onnxmeta.ParseStringStringEntry(data)
}

func parseOnnxInputSizeAndDynamicBatch(modelPath string) (int, bool, error) {
	return modelutil.ParseONNXInputSizeAndDynamicBatch(modelPath, modelutil.ShapeMode4D)
}

func preprocess(img image.Image, inputSize int, session *ort.Session, ppCfg vision.PreprocessConfig) (*ort.Value, imageParams, error) {
	// rf-detr predict() resizes with torchvision F.resize(antialias=False), i.e.
	// bilinear align_corners=False — use the matching kernel so normalized
	// pixels (and borderline confidence scores) stay consistent with PyTorch.
	data, origW, origH, err := vision.PreprocessSquare(img, inputSize, ppCfg, vision.SquareResizeTorchBilinear)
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
	data, origins, err := vision.PreprocessSquareBatch(imgs, inputSize, ppCfg, vision.SquareResizeTorchBilinear)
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

func boxCxcywhToXyxy(cx, cy, w, h float32, origW, origH int) image.Rectangle {
	return modelutil.BoxCxcywhToXyxy(cx, cy, w, h, origW, origH)
}

func resizeMask(maskData []float32, maskH, maskW int, origBox image.Rectangle, origW, origH int, maskThreshold float32) *image.Gray {
	return modelutil.ResizeMask(maskData, maskH, maskW, origBox, origW, origH, maskThreshold, modelutil.MaskLogits)
}
