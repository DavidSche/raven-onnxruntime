package protocoleval

import (
	"strings"
	"unicode"

	"github.com/DavidSche/raven-onnxruntime/vision/wevisone"
)

// OCRWordResult holds word-level OCR text metrics. Words are produced by
// TokenizeOCRWords: punctuation and whitespace separate words, contiguous
// non-CJK letters/digits/marks form one word, and each CJK rune is one word.
type OCRWordResult struct {
	Exact         bool    `json:"exact"`
	WER           float64 `json:"wer"`
	EditDistance  int     `json:"edit_distance"`
	GTWordCount   int     `json:"gt_word_count"`
	PredWordCount int     `json:"pred_word_count"`
}

// TokenizeOCRWords normalizes text with NormalizeOCRText and returns
// deterministic word tokens. CJK characters (Han/Hiragana/Katakana/Hangul) are
// emitted one rune per token; contiguous letters/digits/marks elsewhere form
// one token; whitespace and punctuation/symbols are separators. This gives a
// useful word-level denominator for Chinese OCR without external dictionaries.
func TokenizeOCRWords(s string) []string {
	s = NormalizeOCRText(s)
	words := make([]string, 0, 8)
	var current []rune
	flush := func() {
		if len(current) == 0 {
			return
		}
		words = append(words, string(current))
		current = current[:0]
	}
	for _, r := range s {
		if unicode.IsSpace(r) {
			flush()
			continue
		}
		if unicode.In(r, unicode.Han, unicode.Hiragana, unicode.Katakana, unicode.Hangul) {
			flush()
			words = append(words, string(r))
			continue
		}
		if unicode.IsLetter(r) || unicode.IsDigit(r) || unicode.IsMark(r) || r == '_' {
			current = append(current, r)
			continue
		}
		flush()
	}
	flush()
	return words
}

// EvaluateOCRWords compares normalized OCR text using word-level Levenshtein
// distance. WER is distance divided by max(1, |GT words|), matching the CER
// convention used by EvaluateOCR.
func EvaluateOCRWords(gtText, predText string) OCRWordResult {
	gt := TokenizeOCRWords(gtText)
	pred := TokenizeOCRWords(predText)
	distance := wordEditDistance(gt, pred)
	return OCRWordResult{
		Exact:         distance == 0,
		WER:           float64(distance) / float64(maxInt(1, len(gt))),
		EditDistance:  distance,
		GTWordCount:   len(gt),
		PredWordCount: len(pred),
	}
}

// OCRTextForCase returns the OCR comparison text for a Case using the same
// extraction rules as Evaluate (parsed <ref> labels first, then CleanResponse).
func OCRTextForCase(c Case) string {
	lowerTask := strings.ToLower(strings.TrimSpace(c.Task))
	if !isOCRTask(lowerTask) {
		return c.PredictedText
	}
	items := wevisone.ParseTaskItems(c.Response)
	return predictedOCRText(c, lowerTask, items)
}

func wordEditDistance(a, b []string) int {
	if len(a) == 0 {
		return len(b)
	}
	if len(b) == 0 {
		return len(a)
	}
	prev := make([]int, len(b)+1)
	cur := make([]int, len(b)+1)
	for j := range prev {
		prev[j] = j
	}
	for i := 1; i <= len(a); i++ {
		cur[0] = i
		for j := 1; j <= len(b); j++ {
			cost := 1
			if a[i-1] == b[j-1] {
				cost = 0
			}
			ins := cur[j-1] + 1
			del := prev[j] + 1
			sub := prev[j-1] + cost
			cur[j] = minInt(ins, minInt(del, sub))
		}
		prev, cur = cur, prev
	}
	return prev[len(b)]
}
