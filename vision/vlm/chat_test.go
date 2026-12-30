package vlm

import (
	"strings"
	"testing"
)

func TestBuildChatText(t *testing.T) {
	got, err := BuildChatText(ChatTextInput{
		SystemPrompt: "You are a helpful assistant.",
		UserPrompt:   "hello",
		HasImage:     true,
	})
	if err != nil {
		t.Fatalf("BuildChatText: %v", err)
	}
	want := "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n" +
		"<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>hello<|im_end|>\n" +
		"<|im_start|>assistant\n"
	if got != want {
		t.Fatalf("chat text=\n%q\nwant\n%q", got, want)
	}
	// No system prompt and no image: image placeholder must be absent.
	got, err = BuildChatText(ChatTextInput{UserPrompt: "plain"})
	if err != nil {
		t.Fatalf("BuildChatText no-image: %v", err)
	}
	if strings.Contains(got, "<|image_pad|>") || strings.Contains(got, "system") {
		t.Fatalf("unexpected image/system content: %q", got)
	}
	// Assistant response includes its trailing end-of-turn newline.
	resp := "world"
	got, err = BuildChatText(ChatTextInput{UserPrompt: "hi", AssistantResponse: &resp})
	if err != nil {
		t.Fatalf("BuildChatText response: %v", err)
	}
	wantSuffix := "<|im_start|>assistant\nworld<|im_end|>\n"
	if !strings.HasSuffix(got, wantSuffix) {
		t.Fatalf("response suffix missing: %q", got)
	}
	// Raw image placeholder in a HasImage prompt is rejected to avoid duplicate
	// visual tokens; when HasImage is false it is passed through as literal text.
	if _, err := BuildChatText(ChatTextInput{UserPrompt: "x<|image_pad|>", HasImage: true}); err == nil || !strings.Contains(err.Error(), "image_pad") {
		t.Fatalf("raw image_pad error=%v", err)
	}
	if _, err := BuildChatText(ChatTextInput{UserPrompt: "x<|image_pad|>", HasImage: false}); err != nil {
		t.Fatalf("literal image_pad no-image error=%v", err)
	}
}
