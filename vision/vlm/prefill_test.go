package vlm

import (
	"reflect"
	"strings"
	"testing"

	"github.com/DavidSche/raven-onnxruntime/vision/vlm/tokenizer"
)

func TestPrefillChunkRanges(t *testing.T) {
	got := prefillChunkRanges(10, 4)
	want := []prefillChunkRange{{0, 4}, {4, 8}, {8, 10}}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("ranges=%+v want %+v", got, want)
	}
	if got := prefillChunkRanges(8, 4); !reflect.DeepEqual(got, []prefillChunkRange{{0, 4}, {4, 8}}) {
		t.Fatalf("exact multiple ranges=%+v", got)
	}
	for _, chunk := range []int{0, -1, 10, 100} {
		if got := prefillChunkRanges(10, chunk); !reflect.DeepEqual(got, []prefillChunkRange{{0, 10}}) {
			t.Fatalf("chunk=%d ranges=%+v want single full range", chunk, got)
		}
	}
	if got := prefillChunkRanges(0, 4); got != nil {
		t.Fatalf("empty sequence ranges=%+v want nil", got)
	}
}

func TestPrefillChunkSize(t *testing.T) {
	if got := (&Engine{}).prefillChunkSize(); got != DefaultPrefillChunkTokens {
		t.Fatalf("default chunk size=%d want %d", got, DefaultPrefillChunkTokens)
	}
	if got := (&Engine{cfg: Config{PrefillChunkTokens: 512}}).prefillChunkSize(); got != 512 {
		t.Fatalf("configured chunk size=%d want 512", got)
	}
	if got := (&Engine{cfg: Config{PrefillChunkTokens: -1}}).prefillChunkSize(); got != DefaultPrefillChunkTokens {
		t.Fatalf("negative fallback chunk size=%d want %d", got, DefaultPrefillChunkTokens)
	}
	var nilEngine *Engine
	if got := nilEngine.prefillChunkSize(); got != DefaultPrefillChunkTokens {
		t.Fatalf("nil engine chunk size=%d want %d", got, DefaultPrefillChunkTokens)
	}
}

func TestSliceMRopeForChunk(t *testing.T) {
	const seq = 7
	pos := make([]int64, 3*seq)
	for c := 0; c < 3; c++ {
		for i := 0; i < seq; i++ {
			pos[c*seq+i] = int64(c*100 + i)
		}
	}
	got, err := sliceMRopeForChunk(pos, seq, 2, 5)
	if err != nil {
		t.Fatalf("sliceMRopeForChunk: %v", err)
	}
	want := []int64{2, 3, 4, 102, 103, 104, 202, 203, 204}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("slices=%v want %v", got, want)
	}
	for _, tc := range []struct {
		name            string
		pos             []int64
		seq, start, end int
	}{
		{"bad_len", []int64{1, 2}, 7, 0, 1},
		{"empty", pos, seq, 2, 2},
		{"negative_start", pos, seq, -1, 2},
		{"past_end", pos, seq, 0, seq + 1},
		{"zero_seq", pos, 0, 0, 1},
	} {
		if _, err := sliceMRopeForChunk(tc.pos, tc.seq, tc.start, tc.end); err == nil || !strings.Contains(err.Error(), "prefill:") {
			t.Fatalf("%s error=%v", tc.name, err)
		}
	}
}

func TestChunkImageFeaturesSplitsSpanAndValidatesPlaceholders(t *testing.T) {
	const (
		imageTokenID = 99
		hiddenSize   = 2
		featureRows  = 5
	)
	span := tokenizer.ImageSpan{Start: 3, End: 8, ImageIndex: 0}
	features := []float32{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}
	// Chunk [0,5) overlaps span rows [3,5): two placeholders at positions 3,4.
	ids := []int64{1, 2, 3, imageTokenID, imageTokenID}
	n, feat, err := chunkImageFeatures(ids, imageTokenID, true, span, featureRows, features, hiddenSize, 0, 5)
	if err != nil || n != 2 || !reflect.DeepEqual(feat, []float32{0, 1, 2, 3}) {
		t.Fatalf("first chunk n=%d feat=%v err=%v", n, feat, err)
	}
	// Chunk [5,10) overlaps span rows [5,8): three placeholders at 5,6,7.
	ids = []int64{imageTokenID, imageTokenID, imageTokenID, 5, 6}
	n, feat, err = chunkImageFeatures(ids, imageTokenID, true, span, featureRows, features, hiddenSize, 5, 10)
	if err != nil || n != 3 || !reflect.DeepEqual(feat, []float32{4, 5, 6, 7, 8, 9}) {
		t.Fatalf("second chunk n=%d feat=%v err=%v", n, feat, err)
	}
	// Text-only chunk before the image span.
	n, feat, err = chunkImageFeatures([]int64{1, 2}, imageTokenID, true, span, featureRows, features, hiddenSize, 0, 2)
	if err != nil || n != 0 || feat != nil {
		t.Fatalf("text chunk n=%d feat=%v err=%v", n, feat, err)
	}
	// Text-only request.
	if n, feat, err := chunkImageFeatures([]int64{1, 2}, imageTokenID, false, tokenizer.ImageSpan{}, 0, nil, hiddenSize, 0, 2); err != nil || n != 0 || feat != nil {
		t.Fatalf("no-image chunk n=%d feat=%v err=%v", n, feat, err)
	}
	// Mismatches must fail closed.
	if _, _, err := chunkImageFeatures([]int64{1, 2}, imageTokenID, false, tokenizer.ImageSpan{}, 0, nil, hiddenSize, 0, 2); err != nil {
		t.Fatalf("unexpected no-image error: %v", err)
	}
	if _, _, err := chunkImageFeatures([]int64{imageTokenID}, imageTokenID, false, tokenizer.ImageSpan{}, 0, nil, hiddenSize, 0, 1); err == nil || !strings.Contains(err.Error(), "no image") {
		t.Fatalf("placeholder without image error=%v", err)
	}
	if _, _, err := chunkImageFeatures([]int64{imageTokenID}, imageTokenID, true, span, featureRows, features, hiddenSize, 0, 1); err == nil || !strings.Contains(err.Error(), "overlap is 0") {
		t.Fatalf("placeholder outside span error=%v", err)
	}
	if _, _, err := chunkImageFeatures(ids, imageTokenID, true, span, featureRows, features[:8], hiddenSize, 5, 10); err == nil || !strings.Contains(err.Error(), "image_features length") {
		t.Fatalf("short features error=%v", err)
	}
}

func TestChunkDeepstackAlignsImageSpan(t *testing.T) {
	const hiddenSize = 2
	featureRows := 5
	visionDS := [3][]float32{}
	for k := 0; k < 3; k++ {
		visionDS[k] = make([]float32, featureRows*hiddenSize)
		for row := 0; row < featureRows; row++ {
			visionDS[k][row*hiddenSize] = float32(k*100 + row*10)
			visionDS[k][row*hiddenSize+1] = float32(k*100 + row*10 + 1)
		}
	}
	span := tokenizer.ImageSpan{Start: 3, End: 8, ImageIndex: 0}
	got, err := chunkDeepstack(visionDS, true, span, featureRows, hiddenSize, 0, 5)
	if err != nil {
		t.Fatalf("chunkDeepstack: %v", err)
	}
	// Chunk rows 0,1 are text; rows 3,4 hold image rows 0,1 at output rows 3,4.
	for k := 0; k < 3; k++ {
		for i := 0; i < 3*hiddenSize; i++ {
			if got[k][i] != 0 {
				t.Fatalf("channel %d text prefix not zero at %d: %v", k, i, got[k][i])
			}
		}
		want := visionDS[k][0 : 2*hiddenSize]
		if !reflect.DeepEqual(got[k][3*hiddenSize:], want) {
			t.Fatalf("channel %d image slice=%v want %v", k, got[k][3*hiddenSize:], want)
		}
	}
	// Second chunk [5,10) starts inside span: image rows 2..4 at local rows 0..2.
	got, err = chunkDeepstack(visionDS, true, span, featureRows, hiddenSize, 5, 10)
	if err != nil {
		t.Fatalf("second chunkDeepstack: %v", err)
	}
	for k := 0; k < 3; k++ {
		want := visionDS[k][2*hiddenSize:]
		if !reflect.DeepEqual(got[k][:3*hiddenSize], want) {
			t.Fatalf("channel %d second image slice=%v want %v", k, got[k][:3*hiddenSize], want)
		}
		for i := 3 * hiddenSize; i < len(got[k]); i++ {
			if got[k][i] != 0 {
				t.Fatalf("channel %d tail not zero: %v", k, got[k][i])
			}
		}
	}
	// Text-only: all zero, no vision arrays required.
	got, err = chunkDeepstack([3][]float32{}, false, tokenizer.ImageSpan{}, 0, hiddenSize, 0, 2)
	if err != nil {
		t.Fatalf("text chunkDeepstack: %v", err)
	}
	for k := 0; k < 3; k++ {
		if len(got[k]) != 4 || got[k][0] != 0 || got[k][3] != 0 {
			t.Fatalf("text chunk channel %d=%v", k, got[k])
		}
	}
	if _, err := chunkDeepstack(visionDS, true, span, featureRows, hiddenSize, 3, 3); err == nil || !strings.Contains(err.Error(), "invalid deepstack chunk") {
		t.Fatalf("empty chunk error=%v", err)
	}
	if _, err := chunkDeepstack(visionDS, true, span, featureRows, 0, 0, 2); err == nil || !strings.Contains(err.Error(), "invalid hidden size") {
		t.Fatalf("bad hidden error=%v", err)
	}
}

func TestConfigValidateRejectsNegativePrefillChunk(t *testing.T) {
	cfg := DefaultConfig()
	cfg.PrefillChunkTokens = -1
	if err := cfg.Validate(); err == nil || !strings.Contains(err.Error(), "PrefillChunkTokens") {
		t.Fatalf("Validate negative PrefillChunkTokens error=%v", err)
	}
}
