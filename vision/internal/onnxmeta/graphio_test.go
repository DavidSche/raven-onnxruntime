package onnxmeta

import (
	"path/filepath"
	"reflect"
	"testing"
)

func tensorTypeVarint(elem uint64, shape []byte) []byte {
	out := pbVarintField(1, elem)
	return append(out, pbBytes(2, shape)...)
}

func graphIOInputsOutputs(inputs, outputs [][]byte) []byte {
	g := pbBytes(2, []byte("graph"))
	for _, in := range inputs {
		g = append(g, pbBytes(11, in)...)
	}
	for _, out := range outputs {
		g = append(g, pbBytes(12, out)...)
	}
	return g
}

func TestParseGraphIO(t *testing.T) {
	image := valueInfo("images", typeProto(tensorType(tensorShape(dimValue(1), dimValue(3), dimValue(518), dimValue(518)))))
	text := valueInfo("input_ids", typeProto(tensorType(tensorShape(dimParam("batch"), dimParam("seq")))))
	mask := valueInfo("text_mask", typeProto(tensorType(tensorShape(dimValue(1), dimValue(32)))))
	depth := valueInfo("depth", typeProto(tensorType(tensorShape(dimParam("batch"), dimValue(1), dimParam("h"), dimParam("w")))))
	model := modelProto(graphIOInputsOutputs([][]byte{image, text}, [][]byte{mask, depth}))

	gio := ParseGraphIO(model)
	if len(gio.Inputs) != 2 || len(gio.Outputs) != 2 {
		t.Fatalf("inputs=%d outputs=%d want 2/2", len(gio.Inputs), len(gio.Outputs))
	}
	wantInputs := []TensorInfo{
		{Name: "images", Dims: []int64{1, 3, 518, 518}, ElemType: 1},
		{Name: "input_ids", Dims: []int64{-1, -1}, ElemType: 1},
	}
	if !reflect.DeepEqual(gio.Inputs, wantInputs) {
		t.Fatalf("Inputs=%+v want %+v", gio.Inputs, wantInputs)
	}
	wantOutputs := []TensorInfo{
		{Name: "text_mask", Dims: []int64{1, 32}, ElemType: 1},
		{Name: "depth", Dims: []int64{-1, 1, -1, -1}, ElemType: 1},
	}
	if !reflect.DeepEqual(gio.Outputs, wantOutputs) {
		t.Fatalf("Outputs=%+v want %+v", gio.Outputs, wantOutputs)
	}
	if _, ok := gio.Input("images"); !ok {
		t.Fatal("Input(images) not found")
	}
	if _, ok := gio.Input("missing"); ok {
		t.Fatal("Input(missing) unexpectedly found")
	}
	if out, ok := gio.Output("depth"); !ok || out.Name != "depth" {
		t.Fatalf("Output(depth)=%+v,%v", out, ok)
	}
	if _, ok := gio.Output("missing"); ok {
		t.Fatal("Output(missing) unexpectedly found")
	}
}

func TestParseGraphIOElemTypeAndMalformed(t *testing.T) {
	labels := valueInfo("labels", typeProto(tensorTypeVarint(7, tensorShape(dimValue(1), dimParam("n")))))
	model := modelProto(graphIOInputsOutputs(nil, [][]byte{labels}))
	gio := ParseGraphIO(model)
	if len(gio.Outputs) != 1 || gio.Outputs[0].ElemType != 7 || !reflect.DeepEqual(gio.Outputs[0].Dims, []int64{1, -1}) {
		t.Fatalf("unexpected output info: %+v", gio.Outputs)
	}
	if got := ParseGraphIO(nil); len(got.Inputs) != 0 || len(got.Outputs) != 0 {
		t.Fatalf("nil input=%+v want empty", got)
	}
	full := modelProto(graphIOInputsOutputs([][]byte{labels}, [][]byte{labels}))
	for cut := 0; cut < len(full); cut++ {
		_ = ParseGraphIO(full[:cut])
	}
}

func TestParseGraphIOFile(t *testing.T) {
	vi := valueInfo("image", typeProto(tensorType(tensorShape(dimValue(1), dimValue(3), dimValue(518), dimValue(518)))))
	path := writeTempModel(t, modelProto(graphIOInputsOutputs([][]byte{vi}, nil)))
	gio, err := ParseGraphIOFile(path)
	if err != nil {
		t.Fatalf("ParseGraphIOFile: %v", err)
	}
	if len(gio.Inputs) != 1 || gio.Inputs[0].Name != "image" || gio.Inputs[0].Dims[2] != 518 {
		t.Fatalf("unexpected graph IO: %+v", gio)
	}
	if _, err := ParseGraphIOFile(filepath.Join(t.TempDir(), "missing.onnx")); err == nil {
		t.Fatal("missing file must return an error")
	}
}
