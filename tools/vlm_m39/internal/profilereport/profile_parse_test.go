package profilereport

import (
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

func TestArgParsingHelpers(t *testing.T) {
	raw := map[string]json.RawMessage{
		"str":  json.RawMessage(`"CUDAExecutionProvider"`),
		"num":  json.RawMessage(`123`),
		"flt":  json.RawMessage(`4.6`),
		"bad":  json.RawMessage(`{"x":1}`),
		"text": json.RawMessage(`"abc"`),
	}
	if v, ok, err := argString(raw, "str"); err != nil || !ok || v != "CUDAExecutionProvider" {
		t.Fatalf("argString str=%q ok=%v err=%v", v, ok, err)
	}
	if v, ok, err := argString(raw, "num"); err != nil || !ok || v != "123" {
		t.Fatalf("argString num=%q ok=%v err=%v", v, ok, err)
	}
	if _, ok, err := argString(raw, "missing"); err != nil || ok {
		t.Fatalf("argString missing ok=%v err=%v", ok, err)
	}
	if _, _, err := argString(raw, "bad"); err == nil {
		t.Fatal("argString accepted object")
	}
	if v, ok, err := argInt64(raw, "num"); err != nil || !ok || v != 123 {
		t.Fatalf("argInt64 num=%d ok=%v err=%v", v, ok, err)
	}
	if v, ok, err := argInt64(raw, "flt"); err != nil || !ok || v != 5 {
		t.Fatalf("argInt64 flt=%d ok=%v err=%v", v, ok, err)
	}
	if _, _, err := argInt64(raw, "text"); err == nil {
		t.Fatal("argInt64 accepted non-numeric string")
	}
}

func TestParseTypeShapesAndAttentionSelection(t *testing.T) {
	raw := json.RawMessage(`[{"float16":[1,8,4,256,6087]},{"float32":[2,3]},null]`)
	shapes, err := parseRawTypeShapes(raw)
	if err != nil {
		t.Fatal(err)
	}
	want := [][]int{{1, 8, 4, 256, 6087}, {2, 3}}
	if !reflect.DeepEqual(shapes, want) {
		t.Fatalf("shapes=%v want %v", shapes, want)
	}
	dims, last := attentionShapeFor(shapes, 6087, 256)
	if !reflect.DeepEqual(dims, []int{1, 8, 4, 256, 6087}) || last != 6087 {
		t.Fatalf("attention shape=%v last=%d", dims, last)
	}
	if dims, last := attentionShapeFor(shapes, 6087, 512); dims != nil || last != 0 {
		t.Fatalf("unexpected attention match %v/%d", dims, last)
	}
	if shapes, err := parseRawTypeShapes(nil); err != nil || shapes != nil {
		t.Fatalf("nil shape parse=%v err=%v", shapes, err)
	}
	if _, err := parseRawTypeShapes(json.RawMessage(`{"x":1}`)); err == nil {
		t.Fatal("parseRawTypeShapes accepted object")
	}
}

func TestBuildOpListOrderingAndLimit(t *testing.T) {
	ops := buildOpList(
		map[string]int{"Cast": 2, "MatMul": 1, "Add": 1},
		map[string]int64{"Cast": 50, "MatMul": 100, "Add": 100},
		2,
	)
	want := []ProfileOpSummary{
		{OpName: "Add", Count: 1, DurationUS: 100},
		{OpName: "MatMul", Count: 1, DurationUS: 100},
	}
	if !reflect.DeepEqual(ops, want) {
		t.Fatalf("ops=%+v want %+v", ops, want)
	}
}

func TestSummarizeDecoderProfileSynthetic(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "profile_decoder_0.json")
	events := []map[string]any{
		{"cat": "Session", "name": "SequentialExecutor::Execute", "dur": 900},
		{"cat": "Session", "name": "model_run", "dur": 400},
		{"cat": "Node", "name": "Cast_00058_kernel_time", "dur": 60.4, "args": map[string]any{
			"op_name": "Cast", "provider": "CUDAExecutionProvider", "node_index": 200,
			"output_size": 199458816, "activation_size": 199458816,
			"mem_bytes_in_use": 700, "mem_in_use_peak": 800, "mem_arena_held": 900,
			"mem_bytes_requested_in_use": 500,
			"input_type_shape":           []any{map[string]any{"float16": []int{1, 8, 4, 256, 6087}}},
			"output_type_shape":          []any{map[string]any{"float32": []int{1, 8, 4, 256, 6087}}},
		}},
		{"cat": "Node", "name": "ScatterND_00123_kernel_time", "dur": 10.6, "args": map[string]any{
			"op_name": "ScatterND", "provider": "CPUExecutionProvider", "node_index": 123,
			"output_size": 12345, "activation_size": 12345,
			"mem_bytes_in_use": 600, "mem_in_use_peak": 700, "mem_arena_held": 800,
			"mem_bytes_requested_in_use": 400,
			"input_type_shape":           []any{map[string]any{"float16": []int{1, 256, 128}}},
			"output_type_shape":          []any{map[string]any{"float16": []int{6087, 8, 128}}},
		}},
	}
	raw, err := json.Marshal(events)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, raw, 0o644); err != nil {
		t.Fatal(err)
	}
	spec := ProfileRunSpec{Index: 0, Kind: "prefill_chunk", ChunkStart: 0, ChunkEnd: 256, ChunkTokens: 256, ObserverMS: 12.3456789, Capacity: 6087}
	got, err := SummarizeDecoderProfile(path, spec)
	if err != nil {
		t.Fatal(err)
	}
	if got.Index != 0 || got.Kind != "prefill_chunk" || got.ChunkStart != 0 || got.ChunkEnd != 256 ||
		got.ChunkTokens != 256 || got.ChunkObserverMS != 12.345679 || got.SessionDurationUS != 400 ||
		got.NodeDurationUS != 71 || got.NodeCount != 2 || got.CUDAProviderNodeCount != 1 ||
		got.CPUProviderNodeCount != 1 || got.CUDAProviderDurationUS != 60 || got.CPUProviderDurationUS != 11 ||
		got.AttentionShapeNodeCount != 1 || got.AttentionShapeDurationUS != 60 || got.AttentionShapeMaxLastDim != 6087 ||
		got.AttentionMaxOutputBytes != 199458816 || got.AttentionMaxOutputOp != "Cast" ||
		!reflect.DeepEqual(got.AttentionMaxOutputShape, []int{1, 8, 4, 256, 6087}) ||
		got.ExpectedAttentionScoreFP32Bytes != ExpectedAttentionScoreFP32Bytes(256, 6087) ||
		got.ScatterNDNodeCount != 1 || got.ScatterNDDurationUS != 11 || got.ScatterNDOutputBytesSum != 12345 ||
		got.TotalOutputBytesSum != 199471161 || got.MaxMemBytesInUse != 700 || got.MaxMemInUsePeakBytes != 800 ||
		got.MaxArenaHeldBytes != 900 || got.MaxMemBytesRequestedInUse != 500 || got.MaxActivationSizeBytes != 199458816 {
		t.Fatalf("unexpected summary: %+v", got)
	}
	if len(got.Ops) != 2 || got.Ops[0] != (ProfileOpSummary{OpName: "Cast", Count: 1, DurationUS: 60}) {
		t.Fatalf("unexpected ops=%+v", got.Ops)
	}
	if len(got.AttentionShapeOps) != 1 || got.AttentionShapeOps[0].OpName != "Cast" {
		t.Fatalf("unexpected attention ops=%+v", got.AttentionShapeOps)
	}

	decode, err := SummarizeDecoderProfile(path, ProfileRunSpec{Index: 24, Kind: "decode_step", ChunkTokens: 1, Capacity: 6087})
	if err != nil {
		t.Fatal(err)
	}
	if decode.ChunkStart != -1 || decode.ChunkEnd != -1 || decode.ChunkTokens != 1 || decode.ChunkObserverMS != 0 ||
		decode.Index != 24 || decode.Kind != "decode_step" {
		t.Fatalf("unexpected decode summary header: %+v", decode)
	}
	if _, err := SummarizeDecoderProfile(filepath.Join(dir, "missing.json"), spec); err == nil {
		t.Fatal("missing file accepted")
	}
	empty := filepath.Join(dir, "empty.json")
	if err := os.WriteFile(empty, []byte("[]"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := SummarizeDecoderProfile(empty, spec); err == nil {
		t.Fatal("empty profile accepted")
	}
	badProvider := filepath.Join(dir, "bad_provider.json")
	if err := os.WriteFile(badProvider, []byte(`[{"cat":"Node","name":"X_1_kernel_time","dur":1,"args":{"op_name":"X","provider":"OtherProvider","node_index":1}}]`), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := SummarizeDecoderProfile(badProvider, spec); err == nil {
		t.Fatal("unknown provider accepted")
	}
}
