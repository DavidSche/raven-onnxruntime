package modelutil

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func appendVarint(dst []byte, v uint64) []byte {
	for v >= 0x80 {
		dst = append(dst, byte(v)|0x80)
		v >>= 7
	}
	return append(dst, byte(v))
}

func pbBytesField(field int, payload []byte) []byte {
	out := appendVarint(nil, uint64(field<<3|2))
	out = appendVarint(out, uint64(len(payload)))
	return append(out, payload...)
}

func pbVarintField(field int, value uint64) []byte {
	out := appendVarint(nil, uint64(field<<3))
	return appendVarint(out, value)
}

func shapeDimValue(value int64) []byte {
	return pbVarintField(1, uint64(value))
}

func shapeDimParam(name string) []byte {
	return pbBytesField(2, []byte(name))
}

func valueInfoWithDims(dims ...[]byte) []byte {
	var shape []byte
	for _, dim := range dims {
		shape = append(shape, pbBytesField(1, dim)...)
	}
	tensorType := pbBytesField(2, shape)
	typeProto := pbBytesField(1, tensorType)
	return pbBytesField(2, typeProto)
}

func writeShapeModel(t *testing.T, dims ...[]byte) string {
	t.Helper()
	var graph []byte
	graph = append(graph, pbBytesField(11, valueInfoWithDims(dims...))...)
	model := pbBytesField(7, graph)
	path := filepath.Join(t.TempDir(), "shape.onnx")
	if err := os.WriteFile(path, model, 0o600); err != nil {
		t.Fatalf("write model: %v", err)
	}
	return path
}

func writeMetadataModel(t *testing.T, metadata map[string]string, dims ...[]byte) string {
	t.Helper()
	var model []byte
	if len(dims) > 0 {
		var graph []byte
		graph = append(graph, pbBytesField(11, valueInfoWithDims(dims...))...)
		model = append(model, pbBytesField(7, graph)...)
	}
	for key, value := range metadata {
		entry := append(pbBytesField(1, []byte(key)), pbBytesField(2, []byte(value))...)
		model = append(model, pbBytesField(14, entry)...)
	}
	path := filepath.Join(t.TempDir(), "metadata.onnx")
	if err := os.WriteFile(path, model, 0o600); err != nil {
		t.Fatalf("write model: %v", err)
	}
	return path
}

func TestParseONNXInputSizeAndDynamicBatchModes(t *testing.T) {
	static4D := writeShapeModel(t, shapeDimValue(1), shapeDimValue(3), shapeDimValue(512), shapeDimValue(512))
	asym4D := writeShapeModel(t, shapeDimValue(1), shapeDimValue(3), shapeDimValue(480), shapeDimValue(640))
	dynamic4D := writeShapeModel(t, shapeDimParam("batch"), shapeDimValue(3), shapeDimValue(512), shapeDimValue(512))
	static3D := writeShapeModel(t, shapeDimValue(1), shapeDimValue(3), shapeDimValue(640))
	symbolic3D := writeShapeModel(t, shapeDimValue(1), shapeDimValue(3), shapeDimParam("height"))

	cases := []struct {
		name        string
		path        string
		mode        InputShapeMode
		wantSize    int
		wantDynamic bool
	}{
		{"4d_static_mode_4d", static4D, ShapeMode4D, 512, false},
		{"4d_static_mode_3d_reads_dim2", static4D, ShapeMode3D, 512, false},
		{"4d_static_mode_4d_or_3d", static4D, ShapeMode4DOr3D, 512, false},
		{"4d_asymmetric_returns_height", asym4D, ShapeMode4D, 480, false},
		{"4d_dynamic_batch", dynamic4D, ShapeMode4D, 512, true},
		{"3d_mode_4d_has_no_hw", static3D, ShapeMode4D, 0, false},
		{"3d_mode_3d_reads_dim2", static3D, ShapeMode3D, 640, false},
		{"3d_mode_4d_or_3d_falls_back", static3D, ShapeMode4DOr3D, 640, false},
		{"3d_symbolic_height_returns_zero", symbolic3D, ShapeMode3D, 0, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			size, dynamic, err := ParseONNXInputSizeAndDynamicBatch(tc.path, tc.mode)
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if size != tc.wantSize || dynamic != tc.wantDynamic {
				t.Fatalf("got (%d,%v) want (%d,%v)", size, dynamic, tc.wantSize, tc.wantDynamic)
			}
		})
	}
}

func TestParseONNXInputSizeAndDynamicBatchMissingFile(t *testing.T) {
	_, _, err := ParseONNXInputSizeAndDynamicBatch(filepath.Join(t.TempDir(), "missing.onnx"), ShapeMode4D)
	if err == nil {
		t.Fatal("expected error for missing model file")
	}
}

func TestParseONNXMetadataResolution(t *testing.T) {
	cases := []struct {
		name     string
		metadata map[string]string
		wantSize int
		wantOK   bool
	}{
		{"plain", map[string]string{"resolution": "576"}, 576, true},
		{"whitespace", map[string]string{"resolution": " 384 "}, 384, true},
		{"non_numeric", map[string]string{"resolution": "large"}, 0, false},
		{"zero", map[string]string{"resolution": "0"}, 0, false},
		{"negative", map[string]string{"resolution": "-640"}, 0, false},
		{"missing_key", map[string]string{"other": "576"}, 0, false},
		{"empty", map[string]string{}, 0, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			path := writeMetadataModel(t, tc.metadata)
			size, ok := ParseONNXMetadataResolution(path)
			if size != tc.wantSize || ok != tc.wantOK {
				t.Fatalf("got (%d,%v) want (%d,%v)", size, ok, tc.wantSize, tc.wantOK)
			}
		})
	}
}

func namedValueInfo(name string, dims ...[]byte) []byte {
	var shape []byte
	for _, dim := range dims {
		shape = append(shape, pbBytesField(1, dim)...)
	}
	tensorType := pbVarintField(1, 1)
	tensorType = append(tensorType, pbBytesField(2, shape)...)
	typeProto := pbBytesField(1, tensorType)
	out := pbBytesField(1, []byte(name))
	return append(out, pbBytesField(2, typeProto)...)
}

func writeGraphModel(t *testing.T, inputs, outputs [][]byte) string {
	t.Helper()
	var graph []byte
	for _, in := range inputs {
		graph = append(graph, pbBytesField(11, in)...)
	}
	for _, out := range outputs {
		graph = append(graph, pbBytesField(12, out)...)
	}
	model := pbBytesField(7, graph)
	path := filepath.Join(t.TempDir(), "contract.onnx")
	if err := os.WriteFile(path, model, 0o600); err != nil {
		t.Fatalf("write model: %v", err)
	}
	return path
}

func TestCheckGraphIOContract(t *testing.T) {
	path := writeGraphModel(t,
		[][]byte{namedValueInfo("images", shapeDimValue(1), shapeDimValue(3), shapeDimValue(518), shapeDimValue(518))},
		[][]byte{namedValueInfo("depth", shapeDimValue(1), shapeDimValue(1), shapeDimValue(518), shapeDimValue(518)), namedValueInfo("depth_conf", shapeDimValue(1), shapeDimValue(1), shapeDimValue(518), shapeDimValue(518))},
	)
	if err := CheckGraphIOContract(path, []string{"images"}, []string{"depth"}); err != nil {
		t.Fatalf("contract should match: %v", err)
	}
	err := CheckGraphIOContract(path, []string{"images", "input_ids"}, []string{"depth", "masks"})
	if err == nil {
		t.Fatal("expected contract mismatch error")
	}
	ce, ok := err.(*GraphContractError)
	if !ok {
		t.Fatalf("error type=%T want *GraphContractError", err)
	}
	if len(ce.MissingInputs) != 1 || ce.MissingInputs[0] != "input_ids" {
		t.Fatalf("MissingInputs=%v", ce.MissingInputs)
	}
	if len(ce.MissingOutputs) != 1 || ce.MissingOutputs[0] != "masks" {
		t.Fatalf("MissingOutputs=%v", ce.MissingOutputs)
	}
	if len(ce.AvailableInputs) != 1 || ce.AvailableInputs[0] != "images" {
		t.Fatalf("AvailableInputs=%v", ce.AvailableInputs)
	}
	if len(ce.AvailableOutputs) != 2 || ce.AvailableOutputs[0] != "depth" || ce.AvailableOutputs[1] != "depth_conf" {
		t.Fatalf("AvailableOutputs=%v", ce.AvailableOutputs)
	}
	msg := err.Error()
	for _, want := range []string{"input_ids", "masks", "images", "depth_conf"} {
		if !strings.Contains(msg, want) {
			t.Fatalf("error %q missing %q", msg, want)
		}
	}
}

func TestCheckGraphIOContractMissingFile(t *testing.T) {
	err := CheckGraphIOContract(filepath.Join(t.TempDir(), "missing.onnx"), []string{"images"}, nil)
	if err == nil {
		t.Fatal("expected read error for missing model")
	}
	if _, ok := err.(*GraphContractError); ok {
		t.Fatalf("missing file should not be a contract mismatch: %v", err)
	}
}

func TestParseONNXFirstInputShape(t *testing.T) {
	path := writeGraphModel(t,
		[][]byte{namedValueInfo("image", shapeDimParam("batch"), shapeDimValue(1), shapeDimValue(3), shapeDimValue(518), shapeDimValue(518))},
		nil,
	)
	dims, err := ParseONNXFirstInputShape(path)
	if err != nil {
		t.Fatalf("ParseONNXFirstInputShape: %v", err)
	}
	want := []int64{-1, 1, 3, 518, 518}
	if len(dims) != len(want) {
		t.Fatalf("dims=%v want %v", dims, want)
	}
	for i := range want {
		if dims[i] != want[i] {
			t.Fatalf("dims=%v want %v", dims, want)
		}
	}
	dims[0] = 99
	again, err := ParseONNXFirstInputShape(path)
	if err != nil || again[0] != -1 {
		t.Fatalf("returned dims must be a copy: again=%v err=%v", again, err)
	}
}

func TestResolveModelInputSize(t *testing.T) {
	static4D := writeShapeModel(t, shapeDimValue(1), shapeDimValue(3), shapeDimValue(512), shapeDimValue(512))
	dynamic4D := writeShapeModel(t, shapeDimParam("batch"), shapeDimValue(3), shapeDimValue(512), shapeDimValue(512))
	static3D := writeShapeModel(t, shapeDimValue(1), shapeDimValue(3), shapeDimValue(640))
	rfdetrDynamicWithMetadata := writeMetadataModel(t, map[string]string{"resolution": "384"}, shapeDimParam("batch"), shapeDimValue(3), shapeDimValue(0), shapeDimValue(0))
	rfdetrMissingMetadata := writeShapeModel(t, shapeDimParam("batch"), shapeDimValue(3), shapeDimValue(0), shapeDimValue(0))
	missing := filepath.Join(t.TempDir(), "missing.onnx")

	cases := []struct {
		name          string
		path          string
		family        ResolutionFamily
		mode          InputShapeMode
		allowMetadata bool
		fallback      int
		wantSize      int
		wantDynamic   bool
	}{
		{"edgecrafter_known_case_insensitive", "/models/ECDET-S.onnx", FamilyEdgeCrafter, ShapeMode4D, false, 640, 640, false},
		{"ltdetr_known", "/models/tiny-ltdetr.onnx", FamilyLTDETR, ShapeMode3D, false, 640, 640, false},
		{"rfdetr_known_nano", "/models/rf-detr-nano.onnx", FamilyRFDETR, ShapeMode4D, true, 640, 384, false},
		{"rfdetr_known_seg_nano", "/models/RF-DETR-SEG-NANO.onnx", FamilyRFDETR, ShapeMode4D, true, 640, 312, false},
		{"dfine_known_seg", "/models/dfine_seg_s.onnx", FamilyDFINE, ShapeMode4DOr3D, false, 640, 640, false},
		{"edgecrafter_unknown_uses_4d", static4D, FamilyEdgeCrafter, ShapeMode4D, false, 640, 512, false},
		{"dfine_unknown_uses_4d_dynamic", dynamic4D, FamilyDFINE, ShapeMode4DOr3D, false, 640, 512, true},
		{"ltdetr_unknown_uses_3d", static3D, FamilyLTDETR, ShapeMode3D, false, 640, 640, false},
		{"rfdetr_metadata_fallback_keeps_dynamic", rfdetrDynamicWithMetadata, FamilyRFDETR, ShapeMode4D, true, 640, 384, true},
		{"rfdetr_missing_metadata_uses_fallback", rfdetrMissingMetadata, FamilyRFDETR, ShapeMode4D, true, 640, 640, false},
		{"rfdetr_metadata_disabled_uses_fallback", rfdetrDynamicWithMetadata, FamilyRFDETR, ShapeMode4D, false, 640, 640, false},
		{"missing_file_uses_fallback", missing, FamilyEdgeCrafter, ShapeMode4D, true, 640, 640, false},
		{"unknown_family_still_parses", static4D, ResolutionFamily(99), ShapeMode4D, false, 640, 512, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			size, dynamic := ResolveModelInputSize(tc.path, tc.family, tc.mode, tc.allowMetadata, tc.fallback)
			if size != tc.wantSize || dynamic != tc.wantDynamic {
				t.Fatalf("got (%d,%v) want (%d,%v)", size, dynamic, tc.wantSize, tc.wantDynamic)
			}
		})
	}
}
