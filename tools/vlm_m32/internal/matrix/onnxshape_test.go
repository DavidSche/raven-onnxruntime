package matrix

import (
	"slices"
	"testing"
)

func pbFieldVarint(field uint64, value uint64) []byte {
	out := pbAppendVarint(nil, field<<3)
	return pbAppendVarint(out, value)
}

func pbFieldBytes(field uint64, body []byte) []byte {
	out := pbAppendVarint(nil, (field<<3)|2)
	out = pbAppendVarint(out, uint64(len(body)))
	return append(out, body...)
}

func pbFieldString(field uint64, s string) []byte {
	return pbFieldBytes(field, []byte(s))
}

func pbAppendVarint(dst []byte, v uint64) []byte {
	for v >= 0x80 {
		dst = append(dst, byte(v)|0x80)
		v >>= 7
	}
	return append(dst, byte(v))
}

func onnxModelWithInputDims(t *testing.T, dimBytes []byte) []byte {
	t.Helper()
	shape := pbFieldBytes(1, dimBytes)
	tensor := pbFieldBytes(2, shape)
	typ := pbFieldBytes(1, tensor)
	valueInfo := pbFieldBytes(2, typ)
	graph := pbFieldBytes(11, valueInfo)
	return pbFieldBytes(7, graph)
}

func TestParseONNXInputDimsStatic(t *testing.T) {
	dim := func(v uint64) []byte { return pbFieldVarint(1, v) }
	shape := append(append(append(append([]byte{}, dim(1)...), dim(3)...), dim(640)...), dim(640)...)
	model := onnxModelWithInputDims(t, shape)
	got := parseONNXInputDimsBytes(model)
	if !slices.Equal(got, []int64{1, 3, 640, 640}) {
		t.Fatalf("dims=%v (want [1 3 640 640])", got)
	}
}

func TestParseONNXInputDimsDynamic(t *testing.T) {
	dimValue := pbFieldVarint(1, 3)
	dimParam := pbFieldString(2, "height")
	shape := append(append(append(append([]byte{}, pbFieldString(2, "batch")...), dimValue...), dimParam...), pbFieldString(2, "width")...)
	model := onnxModelWithInputDims(t, shape)
	got := parseONNXInputDimsBytes(model)
	if !slices.Equal(got, []int64{-1, 3, -1, -1}) {
		t.Fatalf("dims=%v (want [-1 3 -1 -1])", got)
	}
}

func TestParseONNXInputDimsMalformed(t *testing.T) {
	for _, data := range [][]byte{nil, {0xff}, {0x3a, 0x05, 0x01}} {
		if got := parseONNXInputDimsBytes(data); len(got) != 0 {
			t.Fatalf("malformed input %v produced dims %v", data, got)
		}
	}
}
