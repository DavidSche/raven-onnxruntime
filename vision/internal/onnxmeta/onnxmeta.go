// Package onnxmeta contains the minimal, allocation-light ONNX protobuf
// reader shared by vision model packages that detect input size and dynamic
// batch settings without loading a model into ONNX Runtime.
//
// It intentionally understands only the fields needed for that purpose:
//
//	ModelProto.graph = 7 (GraphProto)
//	ModelProto.metadata_props = 14 (StringStringEntryProto: key=1, value=2)
//	GraphProto.input = 11 (ValueInfoProto)
//	ValueInfoProto.type = 2 (TypeProto)
//	TypeProto.tensor_type = 1 (TypeProto.Tensor)
//	TypeProto.Tensor.shape = 2 (TensorShapeProto)
//	TensorShapeProto.dim = 1 (Dimension: dim_value=1, dim_param=2)
package onnxmeta

import (
	"os"
)

// InputInfo is the first graph input tensor's shape metadata.
type InputInfo struct {
	// Dims holds concrete dim_value entries and -1 for symbolic dim_param
	// entries.
	Dims []int64
	// DynamicBatch is true when the first input dimension is symbolic.
	DynamicBatch bool
}

// ParseFile reads path and returns its first graph input shape metadata. It
// returns the underlying os.ReadFile error when the file cannot be read.
func ParseFile(path string) (InputInfo, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return InputInfo{}, err
	}
	return ParseInputInfo(data), nil
}

// ParseInputInfo extracts the first graph input shape from serialized ONNX
// ModelProto bytes. Malformed or truncated protobuf input stops scanning and
// returns whatever was parsed so far; it never panics.
func ParseInputInfo(data []byte) InputInfo {
	var info InputInfo
	findModelGraph(data, &info)
	return info
}

func findModelGraph(data []byte, info *InputInfo) {
	s := newProtobufScanner(data)
	for s.next() {
		if s.fieldNum == 7 && s.wireType == 2 {
			findGraphInputs(s.bytes(), info)
			return
		}
	}
}

func findGraphInputs(data []byte, info *InputInfo) {
	s := newProtobufScanner(data)
	for s.next() {
		if s.fieldNum == 11 && s.wireType == 2 {
			if parseValueInfo(s.bytes(), info) {
				return
			}
		}
	}
}

func parseValueInfo(data []byte, info *InputInfo) bool {
	s := newProtobufScanner(data)
	for s.next() {
		if s.fieldNum == 2 && s.wireType == 2 {
			return parseTypeProto(s.bytes(), info)
		}
	}
	return false
}

func parseTypeProto(data []byte, info *InputInfo) bool {
	s := newProtobufScanner(data)
	for s.next() {
		if s.fieldNum == 1 && s.wireType == 2 {
			return parseTensorType(s.bytes(), info)
		}
	}
	return false
}

func parseTensorType(data []byte, info *InputInfo) bool {
	s := newProtobufScanner(data)
	for s.next() {
		if s.fieldNum == 2 && s.wireType == 2 {
			parseTensorShape(s.bytes(), info)
			return len(info.Dims) > 0
		}
	}
	return false
}

func parseTensorShape(data []byte, info *InputInfo) {
	s := newProtobufScanner(data)
	for s.next() {
		if s.fieldNum == 1 && s.wireType == 2 {
			parseTensorShapeDim(s.bytes(), info)
		}
	}
}

func parseTensorShapeDim(data []byte, info *InputInfo) {
	dimIdx := len(info.Dims)
	s := newProtobufScanner(data)
	for s.next() {
		if s.fieldNum == 1 && s.wireType == 0 {
			info.Dims = append(info.Dims, int64(s.varint()))
		} else if s.fieldNum == 2 && s.wireType == 2 {
			info.Dims = append(info.Dims, -1)
			if dimIdx == 0 {
				info.DynamicBatch = true
			}
		}
	}
}

// ParseMetadataStringFromFile returns the raw value of the first top-level
// ModelProto metadata_props entry whose key matches key. It reports ok=false
// when the file cannot be read, the key is absent, or the matching entry has
// no value.
func ParseMetadataStringFromFile(path, key string) (string, bool) {
	data, err := os.ReadFile(path)
	if err != nil {
		return "", false
	}
	return ParseMetadataString(data, key)
}

// ParseMetadataString returns the raw value of the first top-level ModelProto
// metadata_props entry whose key matches key.
func ParseMetadataString(data []byte, key string) (string, bool) {
	s := newProtobufScanner(data)
	for s.next() {
		if s.fieldNum == 14 && s.wireType == 2 {
			entryKey, val, ok := ParseStringStringEntry(s.bytes())
			if ok && entryKey == key {
				return val, true
			}
		}
	}
	return "", false
}

// ParseStringStringEntry decodes a StringStringEntryProto (key=1, value=2).
// It reports ok=false unless both fields are present.
func ParseStringStringEntry(data []byte) (string, string, bool) {
	s := newProtobufScanner(data)
	var key, val string
	var hasKey, hasVal bool
	for s.next() {
		if s.fieldNum == 1 && s.wireType == 2 {
			key = string(s.bytes())
			hasKey = true
		} else if s.fieldNum == 2 && s.wireType == 2 {
			val = string(s.bytes())
			hasVal = true
		}
	}
	return key, val, hasKey && hasVal
}

type protobufScanner struct {
	data     []byte
	pos      int
	fieldNum uint64
	wireType uint64
	value    uint64
	rawBytes []byte
}

func newProtobufScanner(data []byte) *protobufScanner {
	return &protobufScanner{data: data}
}

func (s *protobufScanner) next() bool {
	if s.pos >= len(s.data) {
		return false
	}
	tag, n := decodeVarint(s.data, s.pos)
	if n == 0 {
		return false
	}
	s.pos += n
	s.fieldNum = tag >> 3
	s.wireType = tag & 0x7

	switch s.wireType {
	case 0:
		val, n2 := decodeVarint(s.data, s.pos)
		if n2 == 0 {
			return false
		}
		s.value = val
		s.pos += n2
	case 2:
		msgLen, n2 := decodeVarint(s.data, s.pos)
		if n2 == 0 {
			return false
		}
		s.pos += n2
		end := s.pos + int(msgLen)
		if end > len(s.data) {
			return false
		}
		s.rawBytes = s.data[s.pos:end]
		s.pos = end
	case 1:
		s.pos += 8
	case 5:
		s.pos += 4
	default:
		return false
	}
	return true
}

func (s *protobufScanner) varint() uint64 { return s.value }
func (s *protobufScanner) bytes() []byte  { return s.rawBytes }

func decodeVarint(data []byte, pos int) (uint64, int) {
	var result uint64
	var shift uint
	for i := 0; pos+i < len(data) && i < 10; i++ {
		b := data[pos+i]
		result |= uint64(b&0x7F) << shift
		shift += 7
		if b&0x80 == 0 {
			return result, i + 1
		}
	}
	return 0, 0
}
