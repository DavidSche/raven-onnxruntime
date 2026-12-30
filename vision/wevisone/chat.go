package wevisone

import (
	"fmt"

	"github.com/DavidSche/raven-onnxruntime/vision/vlm"
	"github.com/DavidSche/raven-onnxruntime/vision/vlm/tokenizer"
)

// ChatTextInput aliases the generic Qwen3-VL chat prompt input shared with
// vision/qwen3vl. The template is owned by vision/vlm so both wrappers assemble
// identical prompts.
type ChatTextInput = vlm.ChatTextInput

// BuildChatText builds the exact chat-template string for one turn.
func BuildChatText(in ChatTextInput) (string, error) {
	return vlm.BuildChatText(in)
}

// BuildGenerationChatText is a convenience helper using DefaultSystemPrompt
// and add_generation_prompt=True.
func BuildGenerationChatText(userPrompt string, hasImage bool) (string, error) {
	return vlm.BuildChatText(ChatTextInput{
		SystemPrompt: DefaultSystemPrompt,
		UserPrompt:   userPrompt,
		HasImage:     hasImage,
	})
}

// ChatInputs is the tokenized + image-expanded chat prompt.
type ChatInputs struct {
	Text           string
	RawInputIDs    []int
	Expanded       *tokenizer.Expanded
	InputIDs       []int
	MMTokenTypeIDs []int
	ImageSpans     []tokenizer.ImageSpan
}

// EncodeChatPrompt builds the chat text, tokenizes it, and expands the single
// <|image_pad|> placeholder to imageTokenCounts (which must have one entry per
// image content block, i.e. one entry when HasImage=true and zero otherwise).
func EncodeChatPrompt(tok *tokenizer.Tokenizer, in ChatTextInput, imageTokenID int, imageTokenCounts []int) (*ChatInputs, error) {
	if tok == nil {
		return nil, fmt.Errorf("wevisone: nil tokenizer")
	}
	text, err := BuildChatText(in)
	if err != nil {
		return nil, err
	}
	rawIDs, err := tok.Encode(text)
	if err != nil {
		return nil, fmt.Errorf("wevisone: tokenize chat prompt: %w", err)
	}
	expanded, err := tokenizer.ExpandImageTokens(rawIDs, imageTokenID, imageTokenCounts)
	if err != nil {
		return nil, fmt.Errorf("wevisone: expand image tokens: %w", err)
	}
	return &ChatInputs{
		Text:           text,
		RawInputIDs:    rawIDs,
		Expanded:       expanded,
		InputIDs:       expanded.InputIDs,
		MMTokenTypeIDs: expanded.MMTokenTypeIDs,
		ImageSpans:     expanded.ImageSpans,
	}, nil
}
