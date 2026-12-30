package tokenizer

import "fmt"

// ImageSpan describes one expanded image-token run in Expanded.InputIDs.
// End is exclusive.
type ImageSpan struct {
	Start      int
	End        int
	ImageIndex int
}

// Expanded is the result of replacing each <|image_pad|> placeholder in the
// tokenized chat prompt with the number of visual tokens produced by the
// image processor (T * (grid_h/merge) * (grid_w/merge)).
type Expanded struct {
	InputIDs         []int
	MMTokenTypeIDs   []int // 0 = text, 1 = image (matches HF mm_token_type_ids)
	ImageSpans       []ImageSpan
	PromptTokens     int // len(InputIDs), including image placeholders
	TextPromptTokens int // len(InputIDs) - ImageTokens (used for context limit)
	ImageTokens      int
}

// ExpandImageTokens replaces image_token_id occurrences with count copies of
// the same token, records spans and builds mm_token_type_ids.
//
// The number of counts must equal the number of image placeholder occurrences.
// Mismatches are errors (never silently truncated).
func ExpandImageTokens(inputIDs []int, imageTokenID int, counts []int) (*Expanded, error) {
	if imageTokenID < 0 {
		return nil, fmt.Errorf("tokenizer: invalid image token id %d", imageTokenID)
	}
	if len(inputIDs) == 0 {
		if len(counts) != 0 {
			return nil, fmt.Errorf("tokenizer: got %d image token counts for an empty prompt", len(counts))
		}
		return &Expanded{InputIDs: []int{}, MMTokenTypeIDs: []int{}}, nil
	}
	occurrences := 0
	for _, id := range inputIDs {
		if id < 0 {
			return nil, fmt.Errorf("tokenizer: invalid negative token id %d in input", id)
		}
		if id == imageTokenID {
			occurrences++
		}
	}
	if occurrences != len(counts) {
		return nil, fmt.Errorf("tokenizer: prompt has %d image token placeholders but got %d image token counts", occurrences, len(counts))
	}
	total := 0
	for i, c := range counts {
		if c <= 0 {
			return nil, fmt.Errorf("tokenizer: image %d has non-positive token count %d", i, c)
		}
		if c > int(^uint(0)>>1)-total {
			return nil, fmt.Errorf("tokenizer: expanded prompt length overflows int")
		}
		total += c
	}
	if total > int(^uint(0)>>1)-(len(inputIDs)-occurrences) {
		return nil, fmt.Errorf("tokenizer: expanded prompt length overflows int")
	}
	outLen := len(inputIDs) - occurrences + total
	out := &Expanded{
		InputIDs:       make([]int, 0, outLen),
		MMTokenTypeIDs: make([]int, 0, outLen),
		ImageSpans:     make([]ImageSpan, 0, occurrences),
		ImageTokens:    total,
	}
	imgIdx := 0
	for _, id := range inputIDs {
		if id != imageTokenID {
			out.InputIDs = append(out.InputIDs, id)
			out.MMTokenTypeIDs = append(out.MMTokenTypeIDs, 0)
			continue
		}
		c := counts[imgIdx]
		start := len(out.InputIDs)
		for i := 0; i < c; i++ {
			out.InputIDs = append(out.InputIDs, imageTokenID)
			out.MMTokenTypeIDs = append(out.MMTokenTypeIDs, 1)
		}
		out.ImageSpans = append(out.ImageSpans, ImageSpan{
			Start:      start,
			End:        len(out.InputIDs),
			ImageIndex: imgIdx,
		})
		imgIdx++
	}
	out.PromptTokens = len(out.InputIDs)
	out.TextPromptTokens = out.PromptTokens - out.ImageTokens
	return out, nil
}
