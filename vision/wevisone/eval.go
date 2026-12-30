package wevisone

import (
	"context"
	"fmt"
	"image"

	"github.com/DavidSche/raven-onnxruntime/vision/vlm"
	"github.com/DavidSche/raven-onnxruntime/vision/vlm/eval"
)

// RunPrompt runs one single-turn image prompt through the generic engine using
// the WeVisOne/Qwen3-VL chat template and DefaultSystemPrompt. It is used by the
// M5 capability evaluation (OCR/referring/counting/VQA prompts). Unlike RunTask
// it does not require the prompt to be one of the manifest's verified tasks;
// arbitrary evaluation prompts are allowed. Generation.Prompt must be empty.
func (e *Engine) RunPrompt(ctx context.Context, img image.Image, userPrompt string, gen vlm.Request) (*vlm.GenerationResult, error) {
	if e == nil || e.Engine == nil {
		return nil, fmt.Errorf("wevisone: nil engine")
	}
	if ctx == nil {
		return nil, fmt.Errorf("wevisone: nil context")
	}
	if img == nil {
		return nil, fmt.Errorf("wevisone: nil image")
	}
	if gen.Prompt != "" {
		return nil, fmt.Errorf("wevisone: RunPrompt gen.Prompt must be empty; RunPrompt assembles the chat prompt internally")
	}
	chatText, err := BuildGenerationChatText(userPrompt, true)
	if err != nil {
		return nil, err
	}
	gen.Prompt = chatText
	return e.Generate(ctx, img, gen)
}

// ParseDetectionResponse parses a raw response with the Detection Benchmark
// JSON contract and returns both the normalized parsed boxes and pixel boxes.
func ParseDetectionResponse(content string, imgW, imgH int) (*eval.Parsed, [][4]float64) {
	p := eval.ParseResponse(content, imgW, imgH)
	return p, p.ToPixels(imgW, imgH)
}
