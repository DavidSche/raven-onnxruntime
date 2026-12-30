package onnxmeta

import (
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

func pbVarint(v uint64) []byte {
	var out []byte
	for v >= 0x80 {
		out = append(out, byte(v)|0x80)
		v >>= 7
	}
	return append(out, byte(v))
}

func pbTag(field, wireType int) []byte {
	return pbVarint(uint64(field<<3 | wireType))
}

func pbBytes(field int, payload []byte) []byte {
	out := pbTag(field, 2)
	out = append(out, pbVarint(uint64(len(payload)))...)
	return append(out, payload...)
}

func pbVarintField(field int, v uint64) []byte {
	out := pbTag(field, 0)
	return append(out, pbVarint(v)...)
}

func dimValue(v int64) []byte  { return pbVarintField(1, uint64(v)) }
func dimParam(s string) []byte { return pbBytes(2, []byte(s)) }

func tensorShape(dims ...[]byte) []byte {
	var out []byte
	for _, d := range dims {
		out = append(out, pbBytes(1, d)...)
	}
	return out
}

func tensorType(shape []byte) []byte {
	out := pbVarintField(1, 1)
	return append(out, pbBytes(2, shape)...)
}

func typeProto(tensor []byte) []byte { return pbBytes(1, tensor) }

func valueInfo(name string, typ []byte) []byte {
	out := pbBytes(1, []byte(name))
	return append(out, pbBytes(2, typ)...)
}

func graphInputs(inputs ...[]byte) []byte {
	out := pbBytes(2, []byte("graph"))
	for _, in := range inputs {
		out = append(out, pbBytes(11, in)...)
	}
	return out
}

func metaEntry(key, value string) []byte {
	out := pbBytes(1, []byte(key))
	return append(out, pbBytes(2, []byte(value))...)
}

func modelProto(graph []byte, metas ...[]byte) []byte {
	out := pbVarintField(1, 8)
	out = append(out, pbBytes(8, append(pbBytes(1, nil), pbVarintField(2, 17)...))...)
	out = append(out, pbBytes(7, graph)...)
	for _, m := range metas {
		out = append(out, pbBytes(14, m)...)
	}
	return out
}

func staticModel(dims ...int64) []byte {
	raw := make([][]byte, 0, len(dims))
	for _, d := range dims {
		raw = append(raw, dimValue(d))
	}
	vi := valueInfo("input", typeProto(tensorType(tensorShape(raw...))))
	return modelProto(graphInputs(vi))
}

func dynamicModel(resolution string, withMeta bool) []byte {
	shape := tensorShape(dimParam("batch"), dimValue(3), dimParam("height"), dimParam("width"))
	vi := valueInfo("input", typeProto(tensorType(shape)))
	g := graphInputs(vi)
	if withMeta {
		return modelProto(g, metaEntry("model_name", "rf-detr-nano"), metaEntry("resolution", resolution))
	}
	return modelProto(g)
}

func writeTempModel(t *testing.T, data []byte) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "model.onnx")
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatalf("write model fixture: %v", err)
	}
	return path
}

func TestParseInputInfo(t *testing.T) {
	t.Run("static_dims", func(t *testing.T) {
		info := ParseInputInfo(staticModel(1, 3, 384, 384))
		if info.DynamicBatch {
			t.Fatal("static batch must not report DynamicBatch")
		}
		want := []int64{1, 3, 384, 384}
		if !reflect.DeepEqual(info.Dims, want) {
			t.Fatalf("Dims=%v want %v", info.Dims, want)
		}
	})
	t.Run("dynamic_batch_and_hw", func(t *testing.T) {
		info := ParseInputInfo(dynamicModel("", false))
		if !info.DynamicBatch {
			t.Fatal("symbolic first dimension must report DynamicBatch")
		}
		want := []int64{-1, 3, -1, -1}
		if !reflect.DeepEqual(info.Dims, want) {
			t.Fatalf("Dims=%v want %v", info.Dims, want)
		}
	})
	t.Run("dynamic_non_batch_dim", func(t *testing.T) {
		shape := tensorShape(dimValue(1), dimValue(3), dimParam("height"), dimValue(640))
		vi := valueInfo("input", typeProto(tensorType(shape)))
		info := ParseInputInfo(modelProto(graphInputs(vi)))
		if info.DynamicBatch {
			t.Fatal("symbolic H/W must not report DynamicBatch")
		}
		want := []int64{1, 3, -1, 640}
		if !reflect.DeepEqual(info.Dims, want) {
			t.Fatalf("Dims=%v want %v", info.Dims, want)
		}
	})
	t.Run("first_input_wins", func(t *testing.T) {
		first := valueInfo("input", typeProto(tensorType(tensorShape(dimValue(1), dimValue(3), dimValue(320), dimValue(320)))))
		second := valueInfo("other", typeProto(tensorType(tensorShape(dimValue(1), dimValue(3), dimValue(640), dimValue(640)))))
		info := ParseInputInfo(modelProto(graphInputs(first, second)))
		want := []int64{1, 3, 320, 320}
		if !reflect.DeepEqual(info.Dims, want) {
			t.Fatalf("Dims=%v want %v", info.Dims, want)
		}
	})
	t.Run("missing_graph_and_truncated_never_panic", func(t *testing.T) {
		if info := ParseInputInfo(nil); len(info.Dims) != 0 || info.DynamicBatch {
			t.Fatalf("empty input=%+v want zero", info)
		}
		full := staticModel(1, 3, 640, 640)
		for cut := 0; cut < len(full); cut++ {
			// A truncated shape may contain a prefix of dims; the only
			// requirement is that parsing terminates without panicking.
			_ = ParseInputInfo(full[:cut])
		}
	})
	t.Run("unknown_wire_type_stops", func(t *testing.T) {
		data := append(pbTag(7, 3), 0)
		if info := ParseInputInfo(data); len(info.Dims) != 0 {
			t.Fatalf("unknown wire type parsed dims: %v", info.Dims)
		}
	})
}

func TestParseFile(t *testing.T) {
	path := writeTempModel(t, staticModel(1, 3, 512, 512))
	info, err := ParseFile(path)
	if err != nil {
		t.Fatalf("ParseFile: %v", err)
	}
	want := []int64{1, 3, 512, 512}
	if !reflect.DeepEqual(info.Dims, want) || info.DynamicBatch {
		t.Fatalf("info=%+v want dims=%v static", info, want)
	}
	if _, err := ParseFile(filepath.Join(t.TempDir(), "missing.onnx")); err == nil {
		t.Fatal("missing file must return an error")
	}
}

func TestParseMetadataString(t *testing.T) {
	t.Run("key_after_other_keys", func(t *testing.T) {
		data := modelProto(graphInputs(),
			metaEntry("model_name", "rf-detr-nano"),
			metaEntry("resolution", "384"),
		)
		got, ok := ParseMetadataString(data, "resolution")
		if !ok || got != "384" {
			t.Fatalf("got (%q,%v) want (384,true)", got, ok)
		}
	})
	t.Run("raw_value_preserved", func(t *testing.T) {
		data := modelProto(graphInputs(), metaEntry("resolution", " 384 "))
		got, ok := ParseMetadataString(data, "resolution")
		if !ok || got != " 384 " {
			t.Fatalf("got (%q,%v) want raw padded value", got, ok)
		}
	})
	t.Run("absent", func(t *testing.T) {
		data := modelProto(graphInputs(), metaEntry("model_name", "x"))
		if got, ok := ParseMetadataString(data, "resolution"); ok || got != "" {
			t.Fatalf("got (%q,%v) want empty,false", got, ok)
		}
	})
	t.Run("first_matching_key_wins", func(t *testing.T) {
		data := modelProto(graphInputs(),
			metaEntry("resolution", "384"),
			metaEntry("resolution", "512"),
		)
		got, ok := ParseMetadataString(data, "resolution")
		if !ok || got != "384" {
			t.Fatalf("got (%q,%v) want first entry", got, ok)
		}
	})
	t.Run("entry_missing_value_skipped", func(t *testing.T) {
		bad := pbBytes(1, []byte("resolution"))
		data := modelProto(graphInputs(), bad, metaEntry("resolution", "512"))
		got, ok := ParseMetadataString(data, "resolution")
		if !ok || got != "512" {
			t.Fatalf("got (%q,%v) want second entry", got, ok)
		}
	})
	t.Run("truncated_never_panics", func(t *testing.T) {
		full := modelProto(graphInputs(), metaEntry("resolution", "384"))
		for cut := 0; cut < len(full); cut++ {
			_, _ = ParseMetadataString(full[:cut], "resolution")
		}
	})
}

func TestParseMetadataStringFromFile(t *testing.T) {
	path := writeTempModel(t, dynamicModel("512", true))
	got, ok := ParseMetadataStringFromFile(path, "resolution")
	if !ok || got != "512" {
		t.Fatalf("got (%q,%v) want (512,true)", got, ok)
	}
	if got, ok := ParseMetadataStringFromFile(filepath.Join(t.TempDir(), "missing.onnx"), "resolution"); ok || got != "" {
		t.Fatalf("missing file got (%q,%v) want empty,false", got, ok)
	}
}

func TestParseStringStringEntry(t *testing.T) {
	data := append(pbBytes(1, []byte("resolution")), pbBytes(2, []byte("384"))...)
	key, val, ok := ParseStringStringEntry(data)
	if !ok || key != "resolution" || val != "384" {
		t.Fatalf("got (%q,%q,%v) want (resolution,384,true)", key, val, ok)
	}
	if _, _, ok := ParseStringStringEntry(pbBytes(2, []byte("x"))); ok {
		t.Fatal("entry without key must report not-ok")
	}
	if _, _, ok := ParseStringStringEntry(pbBytes(1, []byte("resolution"))); ok {
		t.Fatal("entry without value must report not-ok")
	}
	// Repeated fields inside one entry keep the last value, matching
	// protobuf last-one-wins semantics.
	dup := append(pbBytes(1, []byte("old")), pbBytes(1, []byte("resolution"))...)
	dup = append(dup, pbBytes(2, []byte("1"))...)
	dup = append(dup, pbBytes(2, []byte("2"))...)
	key, val, ok = ParseStringStringEntry(dup)
	if !ok || key != "resolution" || val != "2" {
		t.Fatalf("duplicate fields got (%q,%q,%v) want (resolution,2,true)", key, val, ok)
	}
}
