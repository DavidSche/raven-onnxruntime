package ort

import (
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func tinyModelPath(name string) string {
	return filepath.Join("testdata", name)
}

func newTinyCPUSession(t *testing.T, eng *Engine, model string, extraConfig map[string]string) *Session {
	t.Helper()
	opts, err := eng.NewSessionOptions()
	if err != nil {
		t.Fatalf("NewSessionOptions: %v", err)
	}
	defer opts.Destroy()
	for k, v := range extraConfig {
		if err := opts.AddConfigEntry(k, v); err != nil {
			t.Fatalf("AddConfigEntry(%s=%s): %v", k, v, err)
		}
	}
	s, err := eng.NewSession(tinyModelPath(model), opts)
	if err != nil {
		t.Fatalf("NewSession(%s): %v", model, err)
	}
	t.Cleanup(s.Destroy)
	return s
}

// TestFloat16TensorRoundTrip covers typed FP16 creation from float32 and raw
// bit patterns, element type/shape/count, and GetTensorDataFloat32 conversion.
func TestFloat16TensorRoundTrip(t *testing.T) {
	eng := newTestEngine(t)

	want := []float32{1.0, -2.5, 0.5, 65504.0, 0.0}
	v, err := eng.NewFloat16TensorFromFloat32([]int64{1, 5}, want)
	if err != nil {
		t.Fatalf("NewFloat16TensorFromFloat32: %v", err)
	}
	defer v.Destroy()
	dt, err := v.ElementType()
	if err != nil || dt != TensorElementDataTypeFloat16 {
		t.Fatalf("ElementType = %d, %v; want %d", dt, err, TensorElementDataTypeFloat16)
	}
	shape, err := v.GetShape()
	if err != nil || len(shape) != 2 || shape[0] != 1 || shape[1] != 5 {
		t.Fatalf("GetShape = %v, %v; want [1 5]", shape, err)
	}
	n, err := v.GetElementCount()
	if err != nil || n != 5 {
		t.Fatalf("GetElementCount = %d, %v; want 5", n, err)
	}
	got, err := GetTensorDataFloat32(v)
	if err != nil {
		t.Fatalf("GetTensorDataFloat32: %v", err)
	}
	if len(got) != len(want) {
		t.Fatalf("len(got) = %d, want %d", len(got), len(want))
	}
	for i := range want {
		if math.Abs(float64(got[i]-want[i])) > 1e-3+0.002*math.Abs(float64(want[i])) {
			t.Errorf("got[%d] = %v, want %v", i, got[i], want[i])
		}
	}

	// Raw binary16 bit patterns: 1.0 (0x3c00), -2.0 (0xc000), 0.5 (0x3800).
	raw, err := eng.NewFloat16Tensor([]int64{3}, []uint16{0x3c00, 0xc000, 0x3800})
	if err != nil {
		t.Fatalf("NewFloat16Tensor: %v", err)
	}
	defer raw.Destroy()
	gotRaw, err := GetTensorDataFloat32(raw)
	if err != nil {
		t.Fatalf("GetTensorDataFloat32(raw): %v", err)
	}
	if len(gotRaw) != 3 || gotRaw[0] != 1.0 || gotRaw[1] != -2.0 || gotRaw[2] != 0.5 {
		t.Fatalf("raw FP16 decode = %v, want [1 -2 0.5]", gotRaw)
	}

	// Mismatched Go data type must be rejected before the C API.
	if _, err := eng.NewTensorWithType([]int64{2}, TensorElementDataTypeFloat16, []float32{1, 2}); err == nil {
		t.Fatal("NewTensorWithType accepted []float32 for float16; want error")
	}
}

// TestNewEmptyTensor covers scalar tensors and zero-element shapes allocated by
// CreateTensorAsOrtValue (the path used when Go has no natural data slice).
func TestNewEmptyTensor(t *testing.T) {
	eng := newTestEngine(t)

	scalar, err := eng.NewEmptyTensor([]int64{}, TensorElementDataTypeFloat)
	if err != nil {
		t.Fatalf("NewEmptyTensor scalar: %v", err)
	}
	defer scalar.Destroy()
	shape, err := scalar.GetShape()
	if err != nil || len(shape) != 0 {
		t.Fatalf("scalar shape = %v, %v; want []", shape, err)
	}
	if n, err := scalar.GetElementCount(); err != nil || n != 1 {
		t.Fatalf("scalar element count = %d, %v; want 1", n, err)
	}
	data, err := GetTensorData[float32](scalar)
	if err != nil || len(data) != 1 {
		t.Fatalf("scalar data len = %d, %v; want len 1 (buffer is uninitialized per ORT)", len(data), err)
	}

	empty, err := eng.NewEmptyTensor([]int64{2, 0}, TensorElementDataTypeFloat16)
	if err != nil {
		t.Fatalf("NewEmptyTensor zero-element: %v (zero-element shapes must be supported)", err)
	}
	defer empty.Destroy()
	dt, err := empty.ElementType()
	if err != nil || dt != TensorElementDataTypeFloat16 {
		t.Fatalf("empty ElementType = %d, %v; want %d", dt, err, TensorElementDataTypeFloat16)
	}
	if n, err := empty.GetElementCount(); err != nil || n != 0 {
		t.Fatalf("empty element count = %d, %v; want 0", n, err)
	}
	if sh, err := empty.GetShape(); err != nil || len(sh) != 2 || sh[0] != 2 || sh[1] != 0 {
		t.Fatalf("empty shape = %v, %v; want [2 0]", sh, err)
	}
}

// TestTinyAddRunAndRunOptions exercises Run, RunWithOptions with profiling,
// profiling output creation, and RunOptions lifetime/ownership validation.
func TestTinyAddRunAndRunOptions(t *testing.T) {
	eng := newTestEngine(t)
	s := newTinyCPUSession(t, eng, "tiny_add.onnx", nil)

	a, err := s.NewTensor([]int64{2}, []float32{1.0, -0.5})
	if err != nil {
		t.Fatalf("NewTensor A: %v", err)
	}
	defer a.Destroy()
	b, err := s.NewTensor([]int64{2}, []float32{0.5, 0.25})
	if err != nil {
		t.Fatalf("NewTensor B: %v", err)
	}
	defer b.Destroy()

	out, err := s.Run(map[string]*Value{"A": a, "B": b})
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	c := out["C"]
	if c == nil {
		t.Fatalf("Run missing output C; got %v", out)
	}
	got, err := GetTensorData[float32](c)
	c.Destroy()
	if err != nil {
		t.Fatalf("GetTensorData C: %v", err)
	}
	if len(got) != 2 || math.Abs(float64(got[0]-1.5)) > 1e-6 || math.Abs(float64(got[1]+0.25)) > 1e-6 {
		t.Fatalf("C = %v, want [1.5 -0.25]", got)
	}

	// RunWithOptions with explicit RunOptions + profiling.
	ro, err := eng.NewRunOptions()
	if err != nil {
		t.Fatalf("NewRunOptions: %v", err)
	}
	if err := ro.EnableProfiling(""); err == nil {
		t.Fatal("EnableProfiling accepted empty prefix; want error")
	}
	prefix := filepath.Join(t.TempDir(), "tiny_profile")
	if err := ro.EnableProfiling(prefix); err != nil {
		t.Fatalf("EnableProfiling: %v", err)
	}
	out2, err := s.RunWithOptions(map[string]*Value{"A": a, "B": b}, ro)
	if err != nil {
		t.Fatalf("RunWithOptions: %v", err)
	}
	if out2["C"] == nil {
		t.Fatalf("RunWithOptions missing output C")
	}
	out2["C"].Destroy()
	// Profile files are named <prefix>_<timestamp>.json.
	matches, _ := filepath.Glob(prefix + "*.json")
	if len(matches) == 0 {
		t.Fatalf("profiling produced no JSON file matching %s*.json", prefix)
	}
	if err := ro.Destroy(); err != nil {
		t.Fatalf("RunOptions.Destroy: %v", err)
	}
	if err := ro.Destroy(); err != nil {
		t.Fatalf("RunOptions.Destroy second call: %v", err)
	}
	if _, err := s.RunWithOptions(map[string]*Value{"A": a, "B": b}, ro); err == nil || !strings.Contains(err.Error(), "destroyed") {
		t.Fatalf("RunWithOptions(destroyed RunOptions) err = %v; want destroyed error", err)
	}

	// RunWithOptions(nil) is equivalent to Run; cross-engine options rejected.
	out3, err := s.RunWithOptions(map[string]*Value{"A": a, "B": b}, nil)
	if err != nil {
		t.Fatalf("RunWithOptions(nil): %v", err)
	}
	out3["C"].Destroy()
	eng2 := newTestEngine(t)
	ro2, err := eng2.NewRunOptions()
	if err != nil {
		t.Fatalf("eng2.NewRunOptions: %v", err)
	}
	defer func() { _ = ro2.Destroy() }()
	if _, err := s.RunWithOptions(map[string]*Value{"A": a, "B": b}, ro2); err == nil || !strings.Contains(err.Error(), "different engine") {
		t.Fatalf("RunWithOptions(other engine RunOptions) err = %v; want different engine error", err)
	}
	// Session edge validation.
	if _, err := s.Run(nil); err == nil || !strings.Contains(err.Error(), "empty") {
		t.Fatalf("Run(nil) err = %v; want empty inputs error", err)
	}
	if _, err := s.Run(map[string]*Value{"A": nil}); err == nil || !strings.Contains(err.Error(), "nil") {
		t.Fatalf("Run(nil value) err = %v; want nil input error", err)
	}
}

// TestTinyMultiOutputRunWithOutputs verifies selecting a non-session-order
// output subset returns only the requested outputs with identical values, and
// rejects invalid output selections before calling ORT.
func TestTinyMultiOutputRunWithOutputs(t *testing.T) {
	eng := newTestEngine(t)
	s := newTinyCPUSession(t, eng, "tiny_multi_output.onnx", nil)
	if len(s.OutputNames) != 3 {
		t.Fatalf("fixture OutputNames=%v want 3 outputs", s.OutputNames)
	}
	a, err := s.NewTensor([]int64{2}, []float32{2.0, 3.0})
	if err != nil {
		t.Fatal(err)
	}
	defer a.Destroy()
	b, err := s.NewTensor([]int64{2}, []float32{5.0, -1.0})
	if err != nil {
		t.Fatal(err)
	}
	defer b.Destroy()
	inputs := map[string]*Value{"A": a, "B": b}

	full, err := s.Run(inputs)
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	defer func() {
		for _, v := range full {
			v.Destroy()
		}
	}()
	want := make(map[string][]float32, len(full))
	for name, v := range full {
		data, err := GetTensorData[float32](v)
		if err != nil {
			t.Fatalf("GetTensorData %s: %v", name, err)
		}
		want[name] = append([]float32(nil), data...)
	}

	selected, err := s.RunWithOutputs(inputs, []string{"D", "C"})
	if err != nil {
		t.Fatalf("RunWithOutputs(D,C): %v", err)
	}
	if len(selected) != 2 {
		t.Fatalf("selected outputs=%v want exactly D and C", selected)
	}
	if _, ok := selected["E"]; ok {
		t.Fatal("RunWithOutputs(D,C) unexpectedly returned E")
	}
	for name, v := range selected {
		got, err := GetTensorData[float32](v)
		if err != nil {
			t.Errorf("GetTensorData %s: %v", name, err)
			continue
		}
		if len(got) != len(want[name]) {
			t.Errorf("%s len=%d want %d", name, len(got), len(want[name]))
			continue
		}
		for i := range got {
			if got[i] != want[name][i] {
				t.Errorf("%s[%d]=%v want %v", name, i, got[i], want[name][i])
			}
		}
		v.Destroy()
	}
	one, err := s.RunWithOutputs(inputs, []string{"E"})
	if err != nil {
		t.Fatalf("RunWithOutputs(E): %v", err)
	}
	if len(one) != 1 || one["E"] == nil {
		t.Fatalf("RunWithOutputs(E)=%v want exactly E", one)
	}
	one["E"].Destroy()

	ro, err := eng.NewRunOptions()
	if err != nil {
		t.Fatalf("NewRunOptions: %v", err)
	}
	withOpts, err := s.RunWithOptionsAndOutputs(inputs, ro, []string{"C"})
	if err != nil {
		t.Fatalf("RunWithOptionsAndOutputs(C): %v", err)
	}
	if len(withOpts) != 1 || withOpts["C"] == nil {
		t.Fatalf("RunWithOptionsAndOutputs(C)=%v want exactly C", withOpts)
	}
	withOpts["C"].Destroy()
	if err := ro.Destroy(); err != nil {
		t.Fatalf("RunOptions.Destroy: %v", err)
	}
	if _, err := s.RunWithOptionsAndOutputs(inputs, ro, []string{"C"}); err == nil || !strings.Contains(err.Error(), "destroyed") {
		t.Fatalf("RunWithOptionsAndOutputs(destroyed opts) err=%v want destroyed error", err)
	}
	eng2 := newTestEngine(t)
	ro2, err := eng2.NewRunOptions()
	if err != nil {
		t.Fatalf("eng2.NewRunOptions: %v", err)
	}
	defer func() { _ = ro2.Destroy() }()
	if _, err := s.RunWithOptionsAndOutputs(inputs, ro2, []string{"C"}); err == nil || !strings.Contains(err.Error(), "different engine") {
		t.Fatalf("RunWithOptionsAndOutputs(foreign opts) err=%v want different engine error", err)
	}

	badCases := []struct {
		name    string
		outputs []string
		want    string
	}{
		{"nil", nil, "empty"},
		{"empty", []string{}, "empty"},
		{"empty-name", []string{""}, "empty"},
		{"unknown", []string{"Z"}, "unknown output"},
		{"duplicate", []string{"C", "C"}, "duplicate output"},
	}
	for _, tc := range badCases {
		t.Run(tc.name, func(t *testing.T) {
			outs, err := s.RunWithOutputs(inputs, tc.outputs)
			for _, v := range outs {
				v.Destroy()
			}
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("RunWithOutputs(%v) err=%v want substring %q", tc.outputs, err, tc.want)
			}
		})
	}
}

// TestRunOptionsTerminateUnset verifies that RunOptions terminate flags reach
// ONNX Runtime: a pre-terminated run must fail, and clearing the flag must
// restore normal execution on the same handle and session.
func TestRunOptionsTerminateUnset(t *testing.T) {
	eng := newTestEngine(t)
	s := newTinyCPUSession(t, eng, "tiny_add.onnx", nil)

	a, err := s.NewTensor([]int64{2}, []float32{1.0, -0.5})
	if err != nil {
		t.Fatalf("NewTensor A: %v", err)
	}
	defer a.Destroy()
	b, err := s.NewTensor([]int64{2}, []float32{0.5, 0.25})
	if err != nil {
		t.Fatalf("NewTensor B: %v", err)
	}
	defer b.Destroy()
	inputs := map[string]*Value{"A": a, "B": b}

	ro, err := eng.NewRunOptions()
	if err != nil {
		t.Fatalf("NewRunOptions: %v", err)
	}
	defer func() { _ = ro.Destroy() }()

	if err := ro.SetTerminate(); err != nil {
		t.Fatalf("SetTerminate: %v", err)
	}
	if outs, err := s.RunWithOptions(inputs, ro); err == nil {
		for _, v := range outs {
			v.Destroy()
		}
		t.Fatal("RunWithOptions after SetTerminate succeeded; want termination error")
	}
	if err := ro.UnsetTerminate(); err != nil {
		t.Fatalf("UnsetTerminate: %v", err)
	}
	outs, err := s.RunWithOptions(inputs, ro)
	if err != nil {
		t.Fatalf("RunWithOptions after UnsetTerminate: %v", err)
	}
	defer func() {
		for _, v := range outs {
			v.Destroy()
		}
	}()
	c := outs["C"]
	if c == nil {
		t.Fatal("RunWithOptions missing output C")
	}
	got, err := GetTensorData[float32](c)
	if err != nil {
		t.Fatalf("GetTensorData C: %v", err)
	}
	if len(got) != 2 || math.Abs(float64(got[0]-1.5)) > 1e-6 || math.Abs(float64(got[1]+0.25)) > 1e-6 {
		t.Fatalf("C = %v, want [1.5 -0.25]", got)
	}
}

// TestTinyAddFP16Inputs runs the FP16 Add model end-to-end with typed FP16
// tensors and verifies the output can be converted back to float32.
func TestTinyAddFP16Inputs(t *testing.T) {
	eng := newTestEngine(t)
	s := newTinyCPUSession(t, eng, "tiny_add_fp16.onnx", nil)
	a, err := eng.NewFloat16TensorFromFloat32([]int64{2}, []float32{1.0, -2.0})
	if err != nil {
		t.Fatalf("FP16 A: %v", err)
	}
	defer a.Destroy()
	b, err := eng.NewFloat16TensorFromFloat32([]int64{2}, []float32{0.5, 0.25})
	if err != nil {
		t.Fatalf("FP16 B: %v", err)
	}
	defer b.Destroy()
	out, err := s.Run(map[string]*Value{"A": a, "B": b})
	if err != nil {
		t.Skipf("CPU EP does not execute FP16 Add in this ORT build: %v", err)
	}
	c := out["C"]
	if c == nil {
		t.Fatal("Run missing output C")
	}
	defer c.Destroy()
	dt, err := c.ElementType()
	if err != nil || dt != TensorElementDataTypeFloat16 {
		t.Fatalf("C ElementType = %d, %v; want float16", dt, err)
	}
	got, err := GetTensorDataFloat32(c)
	if err != nil {
		t.Fatalf("GetTensorDataFloat32(C): %v", err)
	}
	if len(got) != 2 || math.Abs(float64(got[0]-1.5)) > 1e-3 || math.Abs(float64(got[1]+1.75)) > 1e-3 {
		t.Fatalf("C = %v, want [1.5 -1.75]", got)
	}
}

// TestEPGraphAssignmentInfo exercises session.record_ep_graph_assignment_info
// and the EPAssignedSubgraph/node decoding path on a CPU session.
func TestEPGraphAssignmentInfo(t *testing.T) {
	eng := newTestEngine(t)
	s := newTinyCPUSession(t, eng, "tiny_add.onnx", map[string]string{"session.record_ep_graph_assignment_info": "1"})
	subs, err := s.EPGraphAssignmentInfo()
	if err != nil {
		t.Fatalf("EPGraphAssignmentInfo: %v", err)
	}
	if len(subs) == 0 {
		t.Fatal("EPGraphAssignmentInfo returned no subgraphs")
	}
	foundAdd := false
	for _, sg := range subs {
		t.Logf("EP=%s nodes=%d", sg.EPName, len(sg.Nodes))
		for _, n := range sg.Nodes {
			if n.OperatorType == "Add" || n.Name == "add_node" {
				foundAdd = true
				if n.Name != "add_node" || n.OperatorType != "Add" {
					t.Errorf("unexpected Add node metadata: %+v", n)
				}
			}
		}
	}
	if !foundAdd {
		t.Errorf("EP assignment snapshot did not include add_node/Add: %+v", subs)
	}
}

func TestTinyTestdataExists(t *testing.T) {
	for _, name := range []string{"tiny_add.onnx", "tiny_add_fp16.onnx"} {
		if _, err := os.Stat(tinyModelPath(name)); err != nil {
			t.Fatalf("missing testdata %s: %v", name, err)
		}
	}
}
