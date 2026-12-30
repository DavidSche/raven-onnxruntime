package modelutil

import (
	"strconv"
	"strings"

	"github.com/DavidSche/raven-onnxruntime/vision/internal/onnxmeta"
)

// InputShapeMode selects which ONNX graph input dimensions are inspected when
// deriving the square model input size.
type InputShapeMode int

const (
	// ShapeMode4D reads H and W from a 4-D [N, C, H, W] input and returns H.
	ShapeMode4D InputShapeMode = iota
	// ShapeMode3D reads the third dimension from any input with at least three
	// dimensions, matching the legacy LTDETR parser contract.
	ShapeMode3D
	// ShapeMode4DOr3D tries the 4-D rule first and then falls back to the
	// three-dimension rule, matching the legacy D-FINE parser contract.
	ShapeMode4DOr3D
)

// ResolutionFamily identifies a known model-family name table used before
// reading ONNX graph metadata.
type ResolutionFamily int

const (
	// FamilyEdgeCrafter selects the EdgeCrafter / EC model resolution table.
	FamilyEdgeCrafter ResolutionFamily = iota
	// FamilyLTDETR selects the LTDETR model resolution table.
	FamilyLTDETR
	// FamilyRFDETR selects the RF-DETR model resolution table.
	FamilyRFDETR
	// FamilyDFINE selects the D-FINE / D-FINE-seg model resolution table.
	FamilyDFINE
)

var edgeCrafterModelResolutions = map[string]int{
	"ecdet-s":  640,
	"ecdet-m":  640,
	"ecdet-l":  640,
	"ecdet-x":  640,
	"ecseg-s":  640,
	"ecseg-m":  640,
	"ecseg-l":  640,
	"ecseg-x":  640,
	"ecpose-s": 640,
	"ecpose-m": 640,
	"ecpose-l": 640,
	"ecpose-x": 640,
}

var ltdetrModelResolutions = map[string]int{
	"vitt16-ltdetr":     640,
	"vitt16plus-ltdetr": 640,
	"vits16-ltdetr":     640,
	"vitb16-ltdetr":     640,
	"vitl16-ltdetr":     640,
	"tiny-ltdetr":       640,
	"ltdetr-coco":       640,
	"ltdetr":            640,
}

var rfdetrModelResolutions = map[string]int{
	"rf-detr-nano":        384,
	"rf-detr-small":       512,
	"rf-detr-base":        640,
	"rf-detr-base-coco":   640,
	"rf-detr-base-o365":   640,
	"rf-detr-medium":      576,
	"rf-detr-large":       704,
	"rf-detr-large-2026":  704,
	"rf-detr-xlarge":      700,
	"rf-detr-xxlarge":     880,
	"rf-detr-seg-nano":    312,
	"rf-detr-seg-small":   384,
	"rf-detr-seg-medium":  432,
	"rf-detr-seg-large":   504,
	"rf-detr-seg-xlarge":  624,
	"rf-detr-seg-xxlarge": 768,
	"rf-detr-keypoint":    576,
	"rfdetr-keypoint":     576,
}

var dfineModelResolutions = map[string]int{
	"dfine_n":   640,
	"dfine_s":   640,
	"dfine_m":   640,
	"dfine_l":   640,
	"dfine_x":   640,
	"dfine_seg": 640,
	"dfine":     640,
}

func knownResolution(family ResolutionFamily, modelPath string) (int, bool) {
	var table map[string]int
	switch family {
	case FamilyEdgeCrafter:
		table = edgeCrafterModelResolutions
	case FamilyLTDETR:
		table = ltdetrModelResolutions
	case FamilyRFDETR:
		table = rfdetrModelResolutions
	case FamilyDFINE:
		table = dfineModelResolutions
	default:
		return 0, false
	}
	lower := strings.ToLower(modelPath)
	for name, size := range table {
		if strings.Contains(lower, name) {
			return size, true
		}
	}
	return 0, false
}

// ParseONNXInputSizeAndDynamicBatch reads the ONNX ModelProto graph input shape
// and applies the requested shape mode. A malformed or missing file returns an
// error; a readable file with no usable spatial dimension returns size 0 with
// the parsed dynamic-batch flag.
func ParseONNXInputSizeAndDynamicBatch(modelPath string, mode InputShapeMode) (int, bool, error) {
	inputInfo, err := onnxmeta.ParseFile(modelPath)
	if err != nil {
		return 0, false, err
	}
	if mode == ShapeMode4D || mode == ShapeMode4DOr3D {
		if len(inputInfo.Dims) >= 4 {
			h := inputInfo.Dims[2]
			if h > 0 {
				return int(h), inputInfo.DynamicBatch, nil
			}
		}
	}
	if mode == ShapeMode3D || mode == ShapeMode4DOr3D {
		if len(inputInfo.Dims) >= 3 {
			h := inputInfo.Dims[2]
			if h > 0 {
				return int(h), inputInfo.DynamicBatch, nil
			}
		}
	}
	return 0, inputInfo.DynamicBatch, nil
}

// ParseONNXMetadataResolution reads the top-level ModelProto metadata_props
// entry named "resolution" and returns its positive integer value when valid.
// RF-DETR dynamic-shape exports use this property because their graph input
// height and width dimensions are symbolic.
func ParseONNXMetadataResolution(modelPath string) (int, bool) {
	val, ok := onnxmeta.ParseMetadataStringFromFile(modelPath, "resolution")
	if !ok {
		return 0, false
	}
	n, err := strconv.Atoi(strings.TrimSpace(val))
	if err == nil && n > 0 {
		return n, true
	}
	return 0, false
}

// GraphContractError reports missing required graph input/output names for a
// model file. Engines wrap it with their package-specific component prefix.
type GraphContractError struct {
	ModelPath        string
	MissingInputs    []string
	MissingOutputs   []string
	AvailableInputs  []string
	AvailableOutputs []string
}

// Error implements error without adding dependencies beyond strconv/strings.
func (e *GraphContractError) Error() string {
	var b strings.Builder
	b.WriteString("model ")
	b.WriteString(strconv.Quote(e.ModelPath))
	b.WriteString(" missing required input(s) [")
	b.WriteString(strings.Join(e.MissingInputs, ", "))
	b.WriteString("] and output(s) [")
	b.WriteString(strings.Join(e.MissingOutputs, ", "))
	b.WriteString("]; available inputs [")
	b.WriteString(strings.Join(e.AvailableInputs, ", "))
	b.WriteString("], available outputs [")
	b.WriteString(strings.Join(e.AvailableOutputs, ", "))
	b.WriteByte(']')
	return b.String()
}

// CheckGraphIOContract verifies that the ONNX graph at modelPath contains all
// required input and output tensor names. Missing names return a typed
// *GraphContractError; unreadable or malformed files return the underlying
// parse/read error.
func CheckGraphIOContract(modelPath string, requiredInputs, requiredOutputs []string) error {
	gio, err := onnxmeta.ParseGraphIOFile(modelPath)
	if err != nil {
		return err
	}
	missingInputs := missingNames(gio.Inputs, requiredInputs)
	missingOutputs := missingNames(gio.Outputs, requiredOutputs)
	if len(missingInputs) == 0 && len(missingOutputs) == 0 {
		return nil
	}
	return &GraphContractError{
		ModelPath:        modelPath,
		MissingInputs:    missingInputs,
		MissingOutputs:   missingOutputs,
		AvailableInputs:  tensorNames(gio.Inputs),
		AvailableOutputs: tensorNames(gio.Outputs),
	}
}

func tensorNames(infos []onnxmeta.TensorInfo) []string {
	names := make([]string, 0, len(infos))
	for _, info := range infos {
		names = append(names, info.Name)
	}
	return names
}

func missingNames(infos []onnxmeta.TensorInfo, required []string) []string {
	present := make(map[string]bool, len(infos))
	for _, info := range infos {
		present[info.Name] = true
	}
	var missing []string
	for _, name := range required {
		if !present[name] {
			missing = append(missing, name)
		}
	}
	return missing
}

// ParseONNXFirstInputShape returns the first graph input's dimension metadata
// (concrete values or -1 for symbolic dimensions).
func ParseONNXFirstInputShape(modelPath string) ([]int64, error) {
	gio, err := onnxmeta.ParseGraphIOFile(modelPath)
	if err != nil {
		return nil, err
	}
	if len(gio.Inputs) == 0 {
		return nil, nil
	}
	return append([]int64(nil), gio.Inputs[0].Dims...), nil
}

// ResolveModelInputSize resolves the square model input size and dynamic-batch
// flag using the legacy precedence: known model-name table first, then ONNX
// graph input dimensions, then (only when allowMetadataResolution is true) the
// "resolution" metadata fallback, and finally fallback with dynamic=false.
func ResolveModelInputSize(modelPath string, family ResolutionFamily, mode InputShapeMode, allowMetadataResolution bool, fallback int) (int, bool) {
	if size, ok := knownResolution(family, modelPath); ok {
		return size, false
	}
	if size, dynamic, err := ParseONNXInputSizeAndDynamicBatch(modelPath, mode); err == nil {
		if size > 0 {
			return size, dynamic
		}
		if allowMetadataResolution {
			if metaSize, ok := ParseONNXMetadataResolution(modelPath); ok && metaSize > 0 {
				return metaSize, dynamic
			}
		}
	}
	return fallback, false
}
