package tokenizer_test

import (
	"bytes"
	"encoding/binary"
	"os"
	"path/filepath"
	"strings"
	"testing"

	ort "github.com/DavidSche/raven-onnxruntime/ort"
	"github.com/DavidSche/raven-onnxruntime/vision/tokenizer"
)

func newTestSession(t *testing.T) *ort.Session {
	t.Helper()
	lib := strings.TrimSpace(os.Getenv("RAVEN_ORT_LIB_PATH"))
	if lib == "" {
		t.Skip("ONNX Runtime library not configured (set RAVEN_ORT_LIB_PATH)")
	}
	if _, err := os.Stat(lib); err != nil {
		t.Skipf("ONNX Runtime library not found at %s: %v", lib, err)
	}
	modelPath, err := filepath.Abs(filepath.Join("..", "..", "ort", "testdata", "tiny_add.onnx"))
	if err != nil {
		t.Fatalf("resolve tiny fixture model: %v", err)
	}
	eng, err := ort.NewEngine(lib)
	if err != nil {
		t.Fatalf("NewEngine: %v", err)
	}
	t.Cleanup(eng.Destroy)
	opts, err := eng.NewSessionOptions()
	if err != nil {
		t.Fatalf("NewSessionOptions: %v", err)
	}
	t.Cleanup(opts.Destroy)
	sess, err := eng.NewSession(modelPath, opts)
	if err != nil {
		t.Fatalf("NewSession: %v", err)
	}
	t.Cleanup(sess.Destroy)
	return sess
}

func writeCachedPayload(t *testing.T, caption string, inputIDs, attentionMask, tokenTypeIDs, positionIDs []int64, selfAttn []float32) {
	t.Helper()
	dir := ".token_cache"
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatalf("MkdirAll(%s): %v", dir, err)
	}
	var buf bytes.Buffer
	for _, values := range [][]int64{inputIDs, attentionMask, tokenTypeIDs} {
		for _, v := range values {
			if err := binary.Write(&buf, binary.LittleEndian, v); err != nil {
				t.Fatalf("encode int64: %v", err)
			}
		}
	}
	for _, v := range selfAttn {
		if err := binary.Write(&buf, binary.LittleEndian, v); err != nil {
			t.Fatalf("encode float32: %v", err)
		}
	}
	for _, v := range positionIDs {
		if err := binary.Write(&buf, binary.LittleEndian, v); err != nil {
			t.Fatalf("encode int64: %v", err)
		}
	}
	path := filepath.Join(dir, tokenizer.SanitizeFilename(caption)+".bin")
	if err := os.WriteFile(path, buf.Bytes(), 0o644); err != nil {
		t.Fatalf("WriteFile(%s): %v", path, err)
	}
}

func tensorInt64(t *testing.T, v *ort.Value) []int64 {
	t.Helper()
	data, err := ort.GetTensorData[int64](v)
	if err != nil {
		t.Fatalf("GetTensorData[int64]: %v", err)
	}
	return data
}

func tensorFloat32(t *testing.T, v *ort.Value) []float32 {
	t.Helper()
	data, err := ort.GetTensorData[float32](v)
	if err != nil {
		t.Fatalf("GetTensorData[float32]: %v", err)
	}
	return data
}

func sameInt64s(a, b []int64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func TestLoadCachedOnlyRejectsInvalidRequests(t *testing.T) {
	t.Run("multi_caption", func(t *testing.T) {
		bundle, err := tokenizer.LoadCachedOnly(nil, []string{"a", "b"}, 4)
		if err == nil || !strings.Contains(err.Error(), "LoadCachedOnly only supports a single caption, got 2") {
			t.Fatalf("LoadCachedOnly multi-caption err=%v", err)
		}
		if bundle != nil {
			t.Fatalf("LoadCachedOnly multi-caption bundle=%+v want nil", bundle)
		}
	})
	t.Run("zero_caption", func(t *testing.T) {
		bundle, err := tokenizer.LoadCachedOnly(nil, nil, 4)
		if err == nil || !strings.Contains(err.Error(), "got 0") {
			t.Fatalf("LoadCachedOnly zero-caption err=%v", err)
		}
		if bundle != nil {
			t.Fatalf("LoadCachedOnly zero-caption bundle=%+v want nil", bundle)
		}
	})
	t.Run("missing_cache", func(t *testing.T) {
		t.Chdir(t.TempDir())
		bundle, err := tokenizer.LoadCachedOnly(nil, []string{"missing"}, 4)
		if err == nil || !strings.Contains(err.Error(), "cache not found") {
			t.Fatalf("LoadCachedOnly missing cache err=%v", err)
		}
		if bundle != nil {
			t.Fatalf("LoadCachedOnly missing cache bundle=%+v want nil", bundle)
		}
	})
	t.Run("corrupt_payload", func(t *testing.T) {
		t.Chdir(t.TempDir())
		if err := os.MkdirAll(".token_cache", 0o755); err != nil {
			t.Fatalf("MkdirAll: %v", err)
		}
		if err := os.WriteFile(filepath.Join(".token_cache", "corrupt.bin"), []byte("short"), 0o644); err != nil {
			t.Fatalf("WriteFile: %v", err)
		}
		bundle, err := tokenizer.LoadCachedOnly(nil, []string{"corrupt"}, 4)
		if err == nil || !strings.Contains(err.Error(), "tokenization data too short") {
			t.Fatalf("LoadCachedOnly corrupt payload err=%v", err)
		}
		if bundle != nil {
			t.Fatalf("LoadCachedOnly corrupt payload bundle=%+v want nil", bundle)
		}
	})
}

func TestPlaceholderAndFallbackValidationWithoutORT(t *testing.T) {
	t.Chdir(t.TempDir())
	for _, maxTextLen := range []int{0, -3} {
		bundle, err := tokenizer.Placeholder(nil, []string{"x"}, maxTextLen)
		if err == nil || !strings.Contains(err.Error(), "maxTextLen must be positive") {
			t.Fatalf("Placeholder(%d) err=%v", maxTextLen, err)
		}
		if bundle != nil {
			t.Fatalf("Placeholder(%d) bundle=%+v want nil", maxTextLen, bundle)
		}
		bundle, err = tokenizer.AcquireOrPlaceholder(nil, []string{"x"}, maxTextLen)
		if err == nil || !strings.Contains(err.Error(), "maxTextLen must be positive") {
			t.Fatalf("AcquireOrPlaceholder(%d) err=%v", maxTextLen, err)
		}
		if bundle != nil {
			t.Fatalf("AcquireOrPlaceholder(%d) bundle=%+v want nil", maxTextLen, bundle)
		}
	}
}

func TestBundleDestroyNilSafe(t *testing.T) {
	var nilBundle *tokenizer.Bundle
	nilBundle.Destroy()
	b := &tokenizer.Bundle{}
	b.Destroy()
	b.Destroy()
}

func TestAcquireOrPlaceholderExplicitFallbackAndCachedOnly(t *testing.T) {
	sess := newTestSession(t)
	t.Chdir(t.TempDir())

	const maxTextLen = 4
	captions := []string{"hello"}

	// No cache: AcquireOrPlaceholder must fall back explicitly and report it.
	bundle, err := tokenizer.AcquireOrPlaceholder(sess, captions, maxTextLen)
	if err != nil {
		t.Fatalf("AcquireOrPlaceholder fallback: %v", err)
	}
	if bundle.Source != tokenizer.SourcePlaceholder {
		bundle.Destroy()
		t.Fatalf("fallback Source=%q want %q", bundle.Source, tokenizer.SourcePlaceholder)
	}
	wantPlaceholderIDs := []int64{101, int64('h') + 1000, int64('e') + 1000, 102}
	if got := tensorInt64(t, bundle.InputIds); !sameInt64s(got, wantPlaceholderIDs) {
		bundle.Destroy()
		t.Fatalf("placeholder input_ids=%v want %v", got, wantPlaceholderIDs)
	}
	wantAttention := []int64{1, 1, 1, 1}
	if got := tensorInt64(t, bundle.AttentionMask); !sameInt64s(got, wantAttention) {
		bundle.Destroy()
		t.Fatalf("placeholder attention_mask=%v want %v", got, wantAttention)
	}
	wantPositions := []int64{0, 1, 2, 3}
	if got := tensorInt64(t, bundle.PositionIds); !sameInt64s(got, wantPositions) {
		bundle.Destroy()
		t.Fatalf("placeholder position_ids=%v want %v", got, wantPositions)
	}
	wantSelfAttn := []float32{
		1, 0, 0, 0,
		0, 1, 1, 1,
		0, 1, 1, 1,
		0, 1, 1, 1,
	}
	if got := tensorFloat32(t, bundle.TextSelfAttnMasks); len(got) != len(wantSelfAttn) {
		bundle.Destroy()
		t.Fatalf("placeholder self_attn len=%d want %d", len(got), len(wantSelfAttn))
	} else {
		for i := range wantSelfAttn {
			if got[i] != wantSelfAttn[i] {
				bundle.Destroy()
				t.Fatalf("placeholder self_attn[%d]=%v want %v", i, got[i], wantSelfAttn[i])
			}
		}
	}
	bundle.Destroy()
	bundle.Destroy()

	// LoadCachedOnly must never fall back when the cache is missing.
	bundle, err = tokenizer.LoadCachedOnly(sess, captions, maxTextLen)
	if err == nil || !strings.Contains(err.Error(), "cache not found") {
		t.Fatalf("LoadCachedOnly missing err=%v", err)
	}
	if bundle != nil {
		bundle.Destroy()
		t.Fatalf("LoadCachedOnly missing bundle=%+v want nil", bundle)
	}

	// Valid cache is consumed by both explicit APIs and compatibility wrappers.
	cachedIDs := []int64{11, 22, 33, 44}
	cachedAttention := []int64{1, 1, 1, 0}
	cachedTokenTypes := []int64{0, 0, 0, 0}
	cachedPositions := []int64{0, 1, 2, 3}
	cachedSelfAttn := make([]float32, maxTextLen*maxTextLen)
	for i := range cachedSelfAttn {
		cachedSelfAttn[i] = 0.25
	}
	writeCachedPayload(t, "cached", cachedIDs, cachedAttention, cachedTokenTypes, cachedPositions, cachedSelfAttn)

	for name, acquire := range map[string]func(*ort.Session, []string, int) (*tokenizer.Bundle, error){
		"LoadCachedOnly":       tokenizer.LoadCachedOnly,
		"AcquireOrPlaceholder": tokenizer.AcquireOrPlaceholder,
		"AcquireAlias":         tokenizer.Acquire,
		"LoadCachedAlias":      tokenizer.LoadCached,
	} {
		b, err := acquire(sess, []string{"cached"}, maxTextLen)
		if err != nil {
			t.Fatalf("%s cached: %v", name, err)
		}
		if b.Source != tokenizer.SourceCached {
			b.Destroy()
			t.Fatalf("%s cached Source=%q want %q", name, b.Source, tokenizer.SourceCached)
		}
		if got := tensorInt64(t, b.InputIds); !sameInt64s(got, cachedIDs) {
			b.Destroy()
			t.Fatalf("%s cached input_ids=%v want %v", name, got, cachedIDs)
		}
		if got := tensorInt64(t, b.AttentionMask); !sameInt64s(got, cachedAttention) {
			b.Destroy()
			t.Fatalf("%s cached attention=%v want %v", name, got, cachedAttention)
		}
		if got := tensorInt64(t, b.PositionIds); !sameInt64s(got, cachedPositions) {
			b.Destroy()
			t.Fatalf("%s cached positions=%v want %v", name, got, cachedPositions)
		}
		if got := tensorFloat32(t, b.TextSelfAttnMasks); len(got) != len(cachedSelfAttn) || got[0] != 0.25 {
			b.Destroy()
			t.Fatalf("%s cached self_attn len=%d first=%v", name, len(got), got)
		}
		b.Destroy()
	}

	// A corrupt cache must fail closed for LoadCachedOnly and fall back for
	// AcquireOrPlaceholder.
	if err := os.WriteFile(filepath.Join(".token_cache", "broken.bin"), []byte("short"), 0o644); err != nil {
		t.Fatalf("WriteFile broken cache: %v", err)
	}
	bundle, err = tokenizer.LoadCachedOnly(sess, []string{"broken"}, maxTextLen)
	if err == nil || !strings.Contains(err.Error(), "tokenization data too short") {
		t.Fatalf("LoadCachedOnly broken err=%v", err)
	}
	if bundle != nil {
		bundle.Destroy()
		t.Fatalf("LoadCachedOnly broken bundle=%+v want nil", bundle)
	}
	bundle, err = tokenizer.AcquireOrPlaceholder(sess, []string{"broken"}, maxTextLen)
	if err != nil {
		t.Fatalf("AcquireOrPlaceholder broken fallback: %v", err)
	}
	if bundle.Source != tokenizer.SourcePlaceholder {
		bundle.Destroy()
		t.Fatalf("broken fallback Source=%q want %q", bundle.Source, tokenizer.SourcePlaceholder)
	}
	bundle.Destroy()
}

func TestAcquireOrPlaceholderMultiCaptionFallsBack(t *testing.T) {
	sess := newTestSession(t)
	t.Chdir(t.TempDir())

	const maxTextLen = 3
	captions := []string{"a", "b"}
	bundle, err := tokenizer.LoadCachedOnly(sess, captions, maxTextLen)
	if err == nil || !strings.Contains(err.Error(), "only supports a single caption, got 2") {
		t.Fatalf("LoadCachedOnly multi-caption err=%v", err)
	}
	if bundle != nil {
		bundle.Destroy()
		t.Fatalf("LoadCachedOnly multi-caption bundle=%+v want nil", bundle)
	}

	bundle, err = tokenizer.AcquireOrPlaceholder(sess, captions, maxTextLen)
	if err != nil {
		t.Fatalf("AcquireOrPlaceholder multi-caption fallback: %v", err)
	}
	defer bundle.Destroy()
	if bundle.Source != tokenizer.SourcePlaceholder {
		t.Fatalf("multi-caption Source=%q want %q", bundle.Source, tokenizer.SourcePlaceholder)
	}
	wantIDs := []int64{
		101, int64('a') + 1000, 102,
		101, int64('b') + 1000, 102,
	}
	if got := tensorInt64(t, bundle.InputIds); !sameInt64s(got, wantIDs) {
		t.Fatalf("multi-caption input_ids=%v want %v", got, wantIDs)
	}
	wantAttention := []int64{1, 1, 1, 1, 1, 1}
	if got := tensorInt64(t, bundle.AttentionMask); !sameInt64s(got, wantAttention) {
		t.Fatalf("multi-caption attention=%v want %v", got, wantAttention)
	}
}

func TestLegacyRawTokenizationHelpersUseExplicitPolicies(t *testing.T) {
	sess := newTestSession(t)
	t.Chdir(t.TempDir())

	const maxTextLen = 4

	// TokenizeCaptions keeps the explicit cache-or-placeholder fallback policy.
	ids, mask, tokenTypes, selfAttn, positions, err := tokenizer.TokenizeCaptions(sess, []string{"raw"}, maxTextLen)
	if err != nil {
		t.Fatalf("TokenizeCaptions: %v", err)
	}
	values := []*ort.Value{ids, mask, tokenTypes, selfAttn, positions}
	for i, v := range values {
		if v == nil {
			ort.DestroyValueSlice(values)
			t.Fatalf("TokenizeCaptions value[%d] is nil", i)
		}
	}
	wantIDs := []int64{101, int64('r') + 1000, int64('a') + 1000, 102}
	if got := tensorInt64(t, ids); !sameInt64s(got, wantIDs) {
		ort.DestroyValueSlice(values)
		t.Fatalf("TokenizeCaptions input_ids=%v want %v", got, wantIDs)
	}
	ort.DestroyValueSlice(values)

	// LoadCachedTokenization must not fall back to placeholder for missing cache.
	ids, mask, tokenTypes, selfAttn, positions, err = tokenizer.LoadCachedTokenization(sess, []string{"missing"}, maxTextLen)
	if err == nil || !strings.Contains(err.Error(), "cache not found") {
		t.Fatalf("LoadCachedTokenization missing err=%v", err)
	}
	if ids != nil || mask != nil || tokenTypes != nil || selfAttn != nil || positions != nil {
		ort.DestroyValueSlice([]*ort.Value{ids, mask, tokenTypes, selfAttn, positions})
		t.Fatalf("LoadCachedTokenization missing returned non-nil values")
	}

	// Valid cache is loaded strictly for LoadCachedTokenization.
	cachedIDs := []int64{7, 8, 9, 10}
	writeCachedPayload(t, "rawcached", cachedIDs, []int64{1, 1, 0, 0}, []int64{0, 0, 0, 0}, []int64{0, 1, 2, 3}, make([]float32, maxTextLen*maxTextLen))
	ids, mask, tokenTypes, selfAttn, positions, err = tokenizer.LoadCachedTokenization(sess, []string{"rawcached"}, maxTextLen)
	if err != nil {
		t.Fatalf("LoadCachedTokenization cached: %v", err)
	}
	values = []*ort.Value{ids, mask, tokenTypes, selfAttn, positions}
	if got := tensorInt64(t, ids); !sameInt64s(got, cachedIDs) {
		ort.DestroyValueSlice(values)
		t.Fatalf("LoadCachedTokenization cached input_ids=%v want %v", got, cachedIDs)
	}
	ort.DestroyValueSlice(values)
}
