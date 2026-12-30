package groundingdino

import (
	"image"

	ort "github.com/DavidSche/raven-onnxruntime/ort"
	"github.com/DavidSche/raven-onnxruntime/vision"
	"github.com/DavidSche/raven-onnxruntime/vision/internal/modelutil"
)

// imageParams aliases the shared square-input geometry record.
type imageParams = modelutil.SquareImageParams

// preprocessImage 预处理图像为模型输入张量
func preprocessImage(session *ort.Session, img image.Image, inputSize int, ppCfg vision.PreprocessConfig) (*ort.Value, imageParams, error) {
	data, origW, origH, err := vision.PreprocessSquare(img, inputSize, ppCfg, vision.SquareResizeInterpolation)
	if err != nil {
		return nil, imageParams{}, err
	}
	tensor, err := session.NewTensor([]int64{1, 3, int64(inputSize), int64(inputSize)}, data)
	return tensor, imageParams{OrigW: origW, OrigH: origH}, err
}
