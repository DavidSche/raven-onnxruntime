package matrix

import "os"

// ParseONNXInputDims reads only the first graph input tensor shape from an
// ONNX ModelProto without loading ONNX Runtime. Concrete dim_value entries are
// returned as-is; any symbolic dim_param entry is returned as -1.
//
// This is a deliberately small protobuf reader equivalent to the frozen
// vision/internal/onnxmeta contract, kept local because Go's internal-package
// rule prevents tools/ from importing vision/internal/onnxmeta.
func ParseONNXInputDims(path string) ([]int64, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	return parseONNXInputDimsBytes(data), nil
}

func parseONNXInputDimsBytes(data []byte) []int64 {
	var dims []int64
	s := newPBScanner(data)
	for s.next() {
		if s.field == 7 && s.wire == 2 {
			findGraphInput(s.bytes(), &dims)
			return dims
		}
	}
	return nil
}

func findGraphInput(data []byte, dims *[]int64) {
	s := newPBScanner(data)
	for s.next() {
		if s.field == 11 && s.wire == 2 {
			if parseValueInfo(s.bytes(), dims) {
				return
			}
		}
	}
}

func parseValueInfo(data []byte, dims *[]int64) bool {
	s := newPBScanner(data)
	for s.next() {
		if s.field == 2 && s.wire == 2 {
			return parseTypeProto(s.bytes(), dims)
		}
	}
	return false
}

func parseTypeProto(data []byte, dims *[]int64) bool {
	s := newPBScanner(data)
	for s.next() {
		if s.field == 1 && s.wire == 2 {
			return parseTensorType(s.bytes(), dims)
		}
	}
	return false
}

func parseTensorType(data []byte, dims *[]int64) bool {
	s := newPBScanner(data)
	for s.next() {
		if s.field == 2 && s.wire == 2 {
			parseTensorShape(s.bytes(), dims)
			return len(*dims) > 0
		}
	}
	return false
}

func parseTensorShape(data []byte, dims *[]int64) {
	s := newPBScanner(data)
	for s.next() {
		if s.field == 1 && s.wire == 2 {
			parseTensorShapeDim(s.bytes(), dims)
		}
	}
}

func parseTensorShapeDim(data []byte, dims *[]int64) {
	s := newPBScanner(data)
	for s.next() {
		if s.field == 1 && s.wire == 0 {
			*dims = append(*dims, int64(s.value))
		} else if s.field == 2 && s.wire == 2 {
			*dims = append(*dims, -1)
		}
	}
}

type pbScanner struct {
	data  []byte
	pos   int
	field uint64
	wire  uint64
	value uint64
	raw   []byte
}

func newPBScanner(data []byte) *pbScanner { return &pbScanner{data: data} }

func (s *pbScanner) next() bool {
	if s.pos >= len(s.data) {
		return false
	}
	tag, n := pbVarint(s.data, s.pos)
	if n == 0 {
		return false
	}
	s.pos += n
	s.field, s.wire = tag>>3, tag&7
	switch s.wire {
	case 0:
		v, n2 := pbVarint(s.data, s.pos)
		if n2 == 0 {
			return false
		}
		s.value = v
		s.pos += n2
	case 2:
		length, n2 := pbVarint(s.data, s.pos)
		if n2 == 0 {
			return false
		}
		s.pos += n2
		end := s.pos + int(length)
		if end > len(s.data) {
			return false
		}
		s.raw = s.data[s.pos:end]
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

func (s *pbScanner) bytes() []byte { return s.raw }

func pbVarint(data []byte, pos int) (uint64, int) {
	var out uint64
	var shift uint
	for i := 0; pos+i < len(data) && i < 10; i++ {
		b := data[pos+i]
		out |= uint64(b&0x7F) << shift
		shift += 7
		if b&0x80 == 0 {
			return out, i + 1
		}
	}
	return 0, 0
}
