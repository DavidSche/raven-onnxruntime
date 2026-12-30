package vlm

import (
	"context"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/DavidSche/raven-onnxruntime/ort"
)

func toyModelDir(t *testing.T) string {
	t.Helper()
	dir, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	root := ""
	for d := dir; ; {
		if _, err := os.Stat(filepath.Join(d, "go.mod")); err == nil {
			root = d
			break
		}
		parent := filepath.Dir(d)
		if parent == d {
			break
		}
		d = parent
	}
	if root == "" {
		t.Fatal("go.mod not found")
	}
	candidates := []string{
		filepath.Join(filepath.Dir(root), "_vlm_m0", "models"),
		filepath.Join(root, "..", "_vlm_m0", "models"),
	}
	for _, p := range candidates {
		if _, err := os.Stat(filepath.Join(p, "toy_embed.onnx")); err == nil {
			return p
		}
	}
	t.Skipf("toy models directory not found under %v", candidates)
	return ""
}

func TestToyEmbedDecoderKVExpansion(t *testing.T) {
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
		imageToken = 7
	)
	raw := manifestFile{}
	raw.VLM.Text = textManifest{
		HiddenSize:        hiddenSize,
		NumLayers:         numLayers,
		NumAttentionHeads: 1,
		NumKeyValueHeads:  numKV,
		HeadDim:           headDim,
		VocabSize:         vocab,
		ImageTokenID:      imageToken,
	}
	e := &Engine{
		manifest: &validatedManifest{Raw: &raw},
		ortEng:   ortEng,
		sessions: &runtimeSessions{
			embedSess:   embedSess,
			decoderSess: decoderSess,
			provider:    "cpu",
		},
	}

	// Prefill: 5 tokens, 2 of which are image rows.
	inputIDs := []int64{1, imageToken, 3, 4, imageToken}
	nVis := 2
	imageFeatures := make([]float32, nVis*hiddenSize)
	for i := range imageFeatures {
		imageFeatures[i] = float32(i+1) * 0.25
	}
	embeds, err := e.runEmbed(context.Background(), inputIDs, nVis, imageFeatures)
	if err != nil {
		t.Fatalf("prefill runEmbed: %v", err)
	}
	shape, err := embeds.GetShape()
	if err != nil {
		t.Fatalf("inputs_embeds shape: %v", err)
	}
	if len(shape) != 3 || shape[0] != 1 || shape[1] != int64(len(inputIDs)) || shape[2] != hiddenSize {
		t.Fatalf("inputs_embeds shape=%v", shape)
	}
	seq := len(inputIDs)
	pos := make([]int64, 3*seq)
	for c := 0; c < 3; c++ {
		for s := 0; s < seq; s++ {
			pos[c*seq+s] = int64(s)
		}
	}
	ds := [3][]float32{
		make([]float32, seq*hiddenSize),
		make([]float32, seq*hiddenSize),
		make([]float32, seq*hiddenSize),
	}
	for k := range ds {
		for i := range ds[k] {
			ds[k][i] = float32(k+1) * 0.125
		}
	}
	cache, err := e.newDecoderKVCache(4)
	if err != nil {
		t.Fatalf("newDecoderKVCache: %v", err)
	}
	defer cache.destroy()
	logits, hidden, err := e.runDecoderStep(context.Background(), embeds, seq, 0, pos, ds, cache)
	if err != nil {
		t.Fatalf("prefill runDecoderStep: %v", err)
	}
	if len(logits) != vocab || len(hidden) != hiddenSize {
		t.Fatalf("prefill outputs logits=%d hidden=%d", len(logits), len(hidden))
	}
	for _, v := range append(append([]float32(nil), logits...), hidden...) {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("prefill output non-finite: %v", v)
		}
	}
	if cache.capacity != 8 || cache.logicalLen != seq {
		t.Fatalf("prefill cache capacity=%d logical=%d want 8/%d", cache.capacity, cache.logicalLen, seq)
	}
	for i := 0; i < numLayers; i++ {
		for _, kind := range []string{"key", "value"} {
			name := "present_key_values." + itoa(i) + "." + kind
			v, ok := cache.activeKV()[name]
			if !ok {
				t.Fatalf("prefill KV missing %s", name)
			}
			sh, err := v.GetShape()
			if err != nil {
				t.Fatalf("prefill KV shape %s: %v", name, err)
			}
			want := []int64{1, numKV, int64(cache.capacity), headDim}
			if !shapeEqual(sh, want) {
				t.Fatalf("prefill KV %s shape=%v want=%v", name, sh, want)
			}
		}
	}
	prevPrefix := kvPrefix(t, cache, 5)

	// Decode tokens one by one until the 8-position capacity is exceeded,
	// exercising prefix-preserving growth (8 -> 16).
	zeros := make([]float32, hiddenSize)
	for step := 0; step < 4; step++ {
		pastLen := seq + step
		emb2, err := e.runEmbed(context.Background(), []int64{int64(3 + step)}, 0, nil)
		if err != nil {
			t.Fatalf("decode runEmbed step %d: %v", step, err)
		}
		pos2 := []int64{int64(pastLen), int64(pastLen), int64(pastLen)}
		logits2, hidden2, err := e.runDecoderStep(context.Background(), emb2, 1, pastLen, pos2, [3][]float32{zeros, zeros, zeros}, cache)
		if err != nil {
			t.Fatalf("decode runDecoderStep step %d: %v", step, err)
		}
		if len(logits2) != vocab || len(hidden2) != hiddenSize {
			t.Fatalf("decode outputs logits=%d hidden=%d", len(logits2), len(hidden2))
		}
		wantLogical := seq + step + 1
		if cache.logicalLen != wantLogical {
			t.Fatalf("step %d logical=%d want %d", step, cache.logicalLen, wantLogical)
		}
		if wantLogical <= 8 && cache.capacity != 8 {
			t.Fatalf("step %d capacity=%d want 8", step, cache.capacity)
		}
		if wantLogical == 9 && cache.capacity != 16 {
			t.Fatalf("growth capacity=%d want 16", cache.capacity)
		}
		gotPrefix := kvPrefix(t, cache, wantLogical)
		for name, old := range prevPrefix {
			got := gotPrefix[name]
			if len(got) < len(old) {
				t.Fatalf("step %d %s prefix len=%d want at least %d", step, name, len(got), len(old))
			}
			for j := range old {
				if math.Abs(float64(old[j]-got[j])) > 1e-6 {
					t.Fatalf("step %d growth %s[%d] prefix mismatch: old=%v new=%v", step, name, j, old[j], got[j])
				}
			}
		}
		for i := 0; i < numLayers; i++ {
			for _, kind := range []string{"key", "value"} {
				name := "present_key_values." + itoa(i) + "." + kind
				v, ok := cache.activeKV()[name]
				if !ok {
					t.Fatalf("decode KV missing %s", name)
				}
				sh, err := v.GetShape()
				if err != nil {
					t.Fatalf("decode KV shape %s: %v", name, err)
				}
				want := []int64{1, numKV, int64(cache.capacity), headDim}
				if !shapeEqual(sh, want) {
					t.Fatalf("decode KV %s shape=%v want=%v", name, sh, want)
				}
			}
		}
		prevPrefix = gotPrefix
	}
}

// kvPrefix returns the first logical positions of every active KV tensor,
// flattened in element order (test helper).
func kvPrefix(t *testing.T, cache *decoderKVCache, logical int) map[string][]float32 {
	t.Helper()
	out := make(map[string][]float32, len(cache.activeKV()))
	headSize := 8 // toy head_dim
	for name, v := range cache.activeKV() {
		data, err := ort.GetTensorDataFloat32(v)
		if err != nil {
			t.Fatalf("read KV %s: %v", name, err)
		}
		if len(data) != cache.capacity*headSize {
			t.Fatalf("KV %s data len=%d want %d", name, len(data), cache.capacity*headSize)
		}
		out[name] = append([]float32(nil), data[:logical*headSize]...)
	}
	return out
}

func itoa(n int) string {
	if n == 0 {
		return "0"
	}
	var buf [20]byte
	i := len(buf)
	for n > 0 {
		i--
		buf[i] = byte('0' + n%10)
		n /= 10
	}
	return string(buf[i:])
}
