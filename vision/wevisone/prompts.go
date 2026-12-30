// Package wevisone implements the WeVisOne-VL task layer on top of
// vision/vlm: prompt construction, chat-template text/input assembly and
// response parsing. It depends only on vision/vlm and its pure-Go
// subpackages; it never imports vision/qwen3vl.
package wevisone

import (
	"fmt"
	"strings"
	"unicode"
	"unicode/utf8"
)

// DefaultSystemPrompt is SYSTEM_PROMPT from the official engine.py.
const DefaultSystemPrompt = "You are a helpful assistant."

// WeVisOneTask values. The first block matches official prompts.TASKS; TaskCount
// is the task-layer convenience value from the design API (maps to count_box
// at the task method level and is intentionally not accepted by BuildPrompt,
// whose task set is the official 11-task prompt family).
type WeVisOneTask string

const (
	TaskDetection    WeVisOneTask = "detection"
	TaskReferring    WeVisOneTask = "referring"
	TaskPoint        WeVisOneTask = "point"
	TaskCount        WeVisOneTask = "count"
	TaskCountBox     WeVisOneTask = "count_box"
	TaskCountPoint   WeVisOneTask = "count_point"
	TaskSegmentation WeVisOneTask = "segmentation"
	TaskMatting      WeVisOneTask = "matting"
	TaskOCR          WeVisOneTask = "ocr"
	TaskOCRGrounding WeVisOneTask = "ocr_grounding"
	TaskVisualPrompt WeVisOneTask = "visual_prompt"
	TaskFreeform     WeVisOneTask = "freeform"
)

// TaskNames returns the official 11 prompt task names in prompts.TASKS order.
func TaskNames() []string {
	return []string{
		"detection",
		"referring",
		"point",
		"count_box",
		"count_point",
		"segmentation",
		"matting",
		"ocr",
		"ocr_grounding",
		"visual_prompt",
		"freeform",
	}
}

// PromptOptions mirrors the official build_prompt arguments. When QueryLines
// is non-nil it represents an iterable query and takes precedence over Query
// (Go cannot overload "string or iterable" on one field). ReferenceBoxes are
// pixel-space [x1,y1,x2,y2]; ImageWidth/ImageHeight are the tuple order of
// prompts.build_prompt's image_size=(width, height).
type PromptOptions struct {
	Query          string
	QueryLines     []string
	ReferenceBoxes [][4]float64
	ImageWidth     int
	ImageHeight    int
}

// BuildPrompt is a line-for-line port of wevisone_vl/prompts.py build_prompt.
func BuildPrompt(task string, opts PromptOptions) (string, error) {
	task = pythonStrip(strings.ToLower(pythonStrip(task)))
	valid := false
	for _, name := range TaskNames() {
		if task == name {
			valid = true
			break
		}
	}
	if !valid {
		return "", fmt.Errorf("wevisone: unknown task %q; choose from %s", task, strings.Join(TaskNames(), ", "))
	}
	labels := promptLabels(opts)
	textQuery := promptText(opts)

	switch task {
	case "detection":
		return "Locate all the instances that match the following description: " + strings.Join(labels, ". ") + ".", nil
	case "referring":
		return "Locate the instances that match the following description: " + promptPhrase(textQuery), nil
	case "point":
		return "point to: " + strings.Join(labels, ". "), nil
	case "count_box":
		name := textQuery
		if name == "" {
			name = "objects"
		}
		return "How many " + name + " in the image? Please count them with boxes.", nil
	case "count_point":
		name := textQuery
		if name == "" {
			name = "objects"
		}
		return "How many " + name + " in the image?", nil
	case "segmentation", "matting":
		return "Locate the instances that match the following description and provide the alpha mattes: " + promptPhrase(textQuery), nil
	case "ocr":
		return "detect all the word in the box format", nil
	case "ocr_grounding":
		return "Locate the following text in the image: " + textQuery, nil
	case "visual_prompt":
		coords := encodeBoxTokens(opts.ReferenceBoxes, opts.ImageWidth, opts.ImageHeight)
		visualPrompt := "<ref>object 1</ref><box>" + coords + "</box>"
		return "Locate all similar objects in the image based on the reference boxes: " + visualPrompt, nil
	case "freeform":
		return textQuery, nil
	}
	return "", fmt.Errorf("wevisone: unknown task %q", task)
}

// pythonStrip matches Python str.strip() whitespace semantics, including the
// extra C0 separators (\x1c-\x1f) that Go's strings.TrimSpace does not remove.
func pythonStrip(s string) string {
	return strings.TrimFunc(s, isPythonSpace)
}

func isPythonSpace(r rune) bool {
	if r >= 0x1c && r <= 0x1f {
		return true
	}
	return unicode.IsSpace(r)
}

func promptLabels(opts PromptOptions) []string {
	if opts.QueryLines != nil {
		out := make([]string, 0, len(opts.QueryLines))
		for _, item := range opts.QueryLines {
			item = pythonStrip(item)
			if item != "" {
				out = append(out, item)
			}
		}
		return out
	}
	// Python str.splitlines() boundaries.
	parts := splitLines(opts.Query)
	out := make([]string, 0, len(parts))
	for _, item := range parts {
		item = pythonStrip(item)
		if item != "" {
			out = append(out, item)
		}
	}
	return out
}

func promptText(opts PromptOptions) string {
	if opts.QueryLines != nil {
		out := make([]string, 0, len(opts.QueryLines))
		for _, item := range opts.QueryLines {
			item = pythonStrip(item)
			if item != "" {
				out = append(out, item)
			}
		}
		return strings.Join(out, " ")
	}
	return pythonStrip(opts.Query)
}

func promptPhrase(text string) string {
	if text == "" {
		return text
	}
	last, _ := utf8.DecodeLastRuneInString(text)
	switch last {
	case '.', '?', '!':
		return text
	}
	return text + "."
}

// splitLines mirrors Python str.splitlines() for the line boundaries it
// recognizes (CRLF counts as one boundary; no trailing empty line).
func splitLines(s string) []string {
	if s == "" {
		return []string{}
	}
	var out []string
	start := 0
	for i := 0; i < len(s); {
		r, size := utf8.DecodeRuneInString(s[i:])
		if isPyLineBreak(r) {
			out = append(out, s[start:i])
			i += size
			if r == '\r' && i < len(s) && s[i] == '\n' {
				i++
			}
			start = i
			continue
		}
		i += size
	}
	if start < len(s) {
		out = append(out, s[start:])
	}
	return out
}

func isPyLineBreak(r rune) bool {
	switch r {
	case '\n', '\r', '\v', '\f', 0x1c, 0x1d, 0x1e, 0x85, 0x2028, 0x2029:
		return true
	}
	return false
}

// encodeBoxTokens is the Go port of prompts._box_tokens.
func encodeBoxTokens(boxes [][4]float64, width, height int) string {
	if width <= 0 || height <= 0 {
		return ""
	}
	encoded := make([]string, 0, len(boxes))
	for _, box := range boxes {
		values := [4]float64{
			box[0] / float64(width),
			box[1] / float64(height),
			box[2] / float64(width),
			box[3] / float64(height),
		}
		var sb strings.Builder
		for _, value := range values {
			// Python int(value * 1000) truncates toward zero, and clamps
			// after truncation: max(0, min(1000, int(value * 1000))).
			n := int(value * 1000)
			if n < 0 {
				n = 0
			}
			if n > 1000 {
				n = 1000
			}
			fmt.Fprintf(&sb, "<%d>", n)
		}
		encoded = append(encoded, sb.String())
	}
	return strings.Join(encoded, ",")
}
