package onnxmeta

import (
	"os"
)

// TensorInfo describes one graph input or output ValueInfoProto entry.
type TensorInfo struct {
	// Name is the graph input/output tensor name.
	Name string
	// Dims holds concrete dim_value entries and -1 for symbolic dim_param
	// entries.
	Dims []int64
	// ElemType is the ONNX TensorProto.DataType enum value.
	ElemType int64
}

// GraphIO is the ordered list of graph inputs and outputs parsed from an ONNX
// ModelProto without loading the model into ONNX Runtime.
type GraphIO struct {
	Inputs  []TensorInfo
	Outputs []TensorInfo
}

// Input returns the first graph input with the given name.
func (g GraphIO) Input(name string) (TensorInfo, bool) {
	for _, in := range g.Inputs {
		if in.Name == name {
			return in, true
		}
	}
	return TensorInfo{}, false
}

// Output returns the first graph output with the given name.
func (g GraphIO) Output(name string) (TensorInfo, bool) {
	for _, out := range g.Outputs {
		if out.Name == name {
			return out, true
		}
	}
	return TensorInfo{}, false
}

// ParseGraphIOFile reads path and returns its graph input/output metadata. It
// returns the underlying os.ReadFile error when the file cannot be read.
func ParseGraphIOFile(path string) (GraphIO, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return GraphIO{}, err
	}
	return ParseGraphIO(data), nil
}

// ParseGraphIO extracts ordered graph input and output metadata from serialized
// ONNX ModelProto bytes. Malformed or truncated protobuf input stops scanning
// and returns whatever was parsed so far; it never panics.
func ParseGraphIO(data []byte) GraphIO {
	var gio GraphIO
	findModelGraphIO(data, &gio)
	return gio
}

func findModelGraphIO(data []byte, gio *GraphIO) {
	s := newProtobufScanner(data)
	for s.next() {
		if s.fieldNum == 7 && s.wireType == 2 {
			parseGraphIO(s.bytes(), gio)
			return
		}
	}
}

func parseGraphIO(data []byte, gio *GraphIO) {
	s := newProtobufScanner(data)
	for s.next() {
		switch {
		case s.fieldNum == 11 && s.wireType == 2:
			if info, ok := parseValueInfoFull(s.bytes()); ok {
				gio.Inputs = append(gio.Inputs, info)
			}
		case s.fieldNum == 12 && s.wireType == 2:
			if info, ok := parseValueInfoFull(s.bytes()); ok {
				gio.Outputs = append(gio.Outputs, info)
			}
		}
	}
}

func parseValueInfoFull(data []byte) (TensorInfo, bool) {
	var info TensorInfo
	s := newProtobufScanner(data)
	for s.next() {
		switch {
		case s.fieldNum == 1 && s.wireType == 2:
			info.Name = string(s.bytes())
		case s.fieldNum == 2 && s.wireType == 2:
			parseTypeProtoFull(s.bytes(), &info)
		}
	}
	return info, info.Name != "" || len(info.Dims) > 0 || info.ElemType != 0
}

func parseTypeProtoFull(data []byte, info *TensorInfo) {
	s := newProtobufScanner(data)
	for s.next() {
		if s.fieldNum == 1 && s.wireType == 2 {
			parseTensorTypeFull(s.bytes(), info)
			return
		}
	}
}

func parseTensorTypeFull(data []byte, info *TensorInfo) {
	s := newProtobufScanner(data)
	for s.next() {
		switch {
		case s.fieldNum == 1 && s.wireType == 0:
			info.ElemType = int64(s.varint())
		case s.fieldNum == 2 && s.wireType == 2:
			parseTensorShapeFull(s.bytes(), info)
		}
	}
}

func parseTensorShapeFull(data []byte, info *TensorInfo) {
	s := newProtobufScanner(data)
	for s.next() {
		if s.fieldNum == 1 && s.wireType == 2 {
			parseTensorShapeDimFull(s.bytes(), info)
		}
	}
}

func parseTensorShapeDimFull(data []byte, info *TensorInfo) {
	dim := int64(-1)
	s := newProtobufScanner(data)
	for s.next() {
		switch {
		case s.fieldNum == 1 && s.wireType == 0:
			dim = int64(s.varint())
		case s.fieldNum == 2 && s.wireType == 2:
			if dim < 0 {
				dim = -1
			}
		}
	}
	info.Dims = append(info.Dims, dim)
}
