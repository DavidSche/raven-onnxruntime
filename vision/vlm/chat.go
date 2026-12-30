package vlm

import (
	"fmt"
	"strings"
)

// ChatTextInput describes one single-turn single-image Qwen3-VL chat prompt in
// the format produced by the official chat_template.jinja:
//
//	<|im_start|>system\n{system}<|im_end|>\n
//	<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>{user}<|im_end|>\n
//	<|im_start|>assistant\n[response<|im_end|>\n]
//
// HasImage=false omits the image block; AssistantResponse nil means
// add_generation_prompt=True (stop after "<|im_start|>assistant\n").
type ChatTextInput struct {
	SystemPrompt string
	UserPrompt   string
	HasImage     bool
	// AssistantResponse nil means add_generation_prompt=True; non-nil includes
	// the assistant turn and its trailing "<|im_end|>\n".
	AssistantResponse *string
}

// BuildChatText builds the exact Qwen3-VL chat-template string for one turn.
// This helper is shared by vision/wevisone and vision/qwen3vl so the model
// wrappers do not duplicate prompt assembly.
func BuildChatText(in ChatTextInput) (string, error) {
	if in.HasImage && strings.Contains(in.UserPrompt, "<|image_pad|>") {
		return "", fmt.Errorf("vlm: user prompt must not contain raw <|image_pad|> when HasImage is true")
	}
	var b strings.Builder
	if in.SystemPrompt != "" {
		b.WriteString("<|im_start|>system\n")
		b.WriteString(in.SystemPrompt)
		b.WriteString("<|im_end|>\n")
	}
	b.WriteString("<|im_start|>user\n")
	if in.HasImage {
		b.WriteString("<|vision_start|><|image_pad|><|vision_end|>")
	}
	b.WriteString(in.UserPrompt)
	b.WriteString("<|im_end|>\n")
	if in.AssistantResponse != nil {
		b.WriteString("<|im_start|>assistant\n")
		b.WriteString(*in.AssistantResponse)
		b.WriteString("<|im_end|>\n")
	} else {
		b.WriteString("<|im_start|>assistant\n")
	}
	return b.String(), nil
}
