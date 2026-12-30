package gdinotext_test

import (
	"strings"
	"testing"

	"github.com/DavidSche/raven-onnxruntime/vision/internal/gdinotext"
	"github.com/DavidSche/raven-onnxruntime/vision/tokenizer"
)

func TestPrepareInputsReturnsTokenizerErrorUnwrapped(t *testing.T) {
	// maxTextLen=0 fails before any session interaction, so a nil session is
	// sufficient and the caller controls the wrapping prefix.
	inputs, cleanup, err := gdinotext.PrepareInputs(nil, []string{"x"}, 0, "test-component", "test.onnx")
	if err == nil || !strings.Contains(err.Error(), "maxTextLen must be positive: 0") {
		t.Fatalf("PrepareInputs err=%v", err)
	}
	if inputs != nil || cleanup != nil {
		t.Fatalf("PrepareInputs on error inputs=%v cleanupSet=%v want nil,false", inputs, cleanup != nil)
	}
}

func TestBundleTextEncoderInputs(t *testing.T) {
	var nilBundle *tokenizer.Bundle
	if got := nilBundle.TextEncoderInputs(); got != nil {
		t.Fatalf("nil Bundle TextEncoderInputs=%v want nil", got)
	}
	b := &tokenizer.Bundle{}
	got := b.TextEncoderInputs()
	wantKeys := []string{
		"input_ids",
		"attention_mask",
		"token_type_ids",
		"text_self_attention_masks",
		"position_ids",
	}
	if len(got) != len(wantKeys) {
		t.Fatalf("TextEncoderInputs len=%d want %d", len(got), len(wantKeys))
	}
	for _, key := range wantKeys {
		if _, ok := got[key]; !ok {
			t.Fatalf("TextEncoderInputs missing key %q", key)
		}
	}
}
