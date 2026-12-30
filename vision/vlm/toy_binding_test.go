package vlm

import (
	"context"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/DavidSche/raven-onnxruntime/ort"
)

func TestToyDecoderBindingMatchesStandardRun(t *testing.T) {
	lib := os.Getenv("RAVEN_ORT_LIB_PATH")
	if lib == "" {
		t.Skip("RAVEN_ORT_LIB_PATH not set")
	}
	modelDir := toyModelDir(t)
	ortEng, err := ort.NewEngine(filepath.Clean(lib))
	if err != nil {
		t.Fatalf("ort.NewEngine: %v", err)
	}
	defer ortEng.Destroy()
	opts, err := ortEng.NewSessionOptions()
	if err != nil {
		t.Fatalf("NewSessionOptions: %v", err)
	}
	defer opts.Destroy()
	embedSess, err := ortEng.NewSession(filepath.Join(modelDir, "toy_embed.onnx"), opts)
	if err != nil {
		t.Fatalf("open toy_embed.onnx: %v", err)
	}
	defer embedSess.Destroy()
	decoderSess, err := ortEng.NewSession(filepath.Join(modelDir, "toy_decoder.onnx"), opts)
	if err != nil {
		t.Fatalf("open toy_decoder.onnx: %v", err)
	}
	defer decoderSess.Destroy()

	const (
		hiddenSize = 8
		numLayers  = 28
		numKV      = 1
		headDim    = 8
		vocab      = 32
	)
	raw := manifestFile{}
	raw.VLM.Text = textManifest{
		HiddenSize:        hiddenSize,
		NumLayers:         numLayers,
		NumAttentionHeads: 1,
		NumKeyValueHeads:  numKV,
		HeadDim:           headDim,
		VocabSize:         vocab,
	}
	rs := &runtimeSessions{
		embedSess:   embedSess,
		decoderSess: decoderSess,
		provider:    "cpu",
	}
	e := &Engine{
		manifest: &validatedManifest{Raw: &raw},
		ortEng:   ortEng,
		sessions: rs,
	}
	mkEmbeds := func() *ort.Value {
		t.Helper()
		data := make([]float32, hiddenSize)
		for i := range data {
			data[i] = float32(i+1) * 0.125
		}
		v, err := ortEng.NewTensorWithType([]int64{1, 1, hiddenSize}, ort.TensorElementDataTypeFloat, data)
		if err != nil {
			t.Fatalf("create embeds: %v", err)
		}
		return v
	}
	zeros := make([]float32, hiddenSize)
	ds := [3][]float32{zeros, zeros, zeros}

	stdCache, err := e.newDecoderKVCache(1)
	if err != nil {
		t.Fatalf("standard newDecoderKVCache: %v", err)
	}
	defer stdCache.destroy()
	logitsStd, hiddenStd, err := e.runDecoderStep(context.Background(), mkEmbeds(), 1, 0, []int64{0, 0, 0}, ds, stdCache)
	if err != nil {
		t.Fatalf("standard runDecoderStep: %v", err)
	}
	stdKV := stdCache.activeKV()

	if err := rs.initDecoderBinding(); err != nil {
		t.Fatalf("initDecoderBinding: %v", err)
	}
	defer func() { _ = rs.destroy() }()

	bindCache, err := e.newDecoderKVCache(1)
	if err != nil {
		t.Fatalf("bound newDecoderKVCache: %v", err)
	}
	defer bindCache.destroy()
	logitsBind, hiddenBind, err := e.runDecoderStep(context.Background(), mkEmbeds(), 1, 0, []int64{0, 0, 0}, ds, bindCache)
	if err != nil {
		t.Fatalf("bound runDecoderStep: %v", err)
	}
	bindKV := bindCache.activeKV()
	if len(logitsStd) != len(logitsBind) || len(hiddenStd) != len(hiddenBind) {
		t.Fatalf("length mismatch logits %d/%d hidden %d/%d", len(logitsStd), len(logitsBind), len(hiddenStd), len(hiddenBind))
	}
	for i := range logitsStd {
		if math.Abs(float64(logitsStd[i]-logitsBind[i])) > 1e-5 {
			t.Fatalf("logits[%d] mismatch: standard=%v bound=%v", i, logitsStd[i], logitsBind[i])
		}
	}
	for i := range hiddenStd {
		if math.Abs(float64(hiddenStd[i]-hiddenBind[i])) > 1e-5 {
			t.Fatalf("hidden[%d] mismatch: standard=%v bound=%v", i, hiddenStd[i], hiddenBind[i])
		}
	}
	if len(stdKV) != 2*numLayers || len(bindKV) != 2*numLayers {
		t.Fatalf("KV entries standard=%d bound=%d want=%d", len(stdKV), len(bindKV), 2*numLayers)
	}
	for i := 0; i < numLayers; i++ {
		for _, kind := range []string{"key", "value"} {
			name := "present_key_values." + itoa(i) + "." + kind
			stdData, err := ort.GetTensorDataFloat32(stdKV[name])
			if err != nil {
				t.Fatalf("read standard %s: %v", name, err)
			}
			bindData, err := ort.GetTensorDataFloat32(bindKV[name])
			if err != nil {
				t.Fatalf("read bound %s: %v", name, err)
			}
			if len(stdData) != len(bindData) {
				t.Fatalf("%s length standard=%d bound=%d", name, len(stdData), len(bindData))
			}
			for j := range stdData {
				if math.Abs(float64(stdData[j]-bindData[j])) > 1e-5 {
					t.Fatalf("%s[%d] mismatch: standard=%v bound=%v", name, j, stdData[j], bindData[j])
				}
			}
		}
	}

	// Exercise the profiling branch of runDecoderBinding.
	e.profilePrefix = filepath.Join(t.TempDir(), "toy_profile")
	profCache, err := e.newDecoderKVCache(1)
	if err != nil {
		t.Fatalf("profiled newDecoderKVCache: %v", err)
	}
	defer profCache.destroy()
	logitsProf, _, err := e.runDecoderStep(context.Background(), mkEmbeds(), 1, 0, []int64{0, 0, 0}, ds, profCache)
	if err != nil {
		t.Fatalf("profiled bound runDecoderStep: %v", err)
	}
	for i := range logitsBind {
		if math.Abs(float64(logitsProf[i]-logitsBind[i])) > 1e-5 {
			t.Fatalf("profiled logits[%d] mismatch: %v vs %v", i, logitsProf[i], logitsBind[i])
		}
	}
}
