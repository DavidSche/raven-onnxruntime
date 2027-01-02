package protocoleval

import (
	"strings"
	"unicode"

	"golang.org/x/text/unicode/norm"
)

// NormalizeOCRText returns the canonical OCR comparison text: NFC-normalized,
// surrounding whitespace removed, and internal Unicode whitespace collapsed to
// one ASCII space. Case and punctuation are preserved.
func NormalizeOCRText(s string) string {
	s = norm.NFC.String(s)
	var b strings.Builder
	pendingSpace := false
	started := false
	for _, r := range s {
		if unicode.IsSpace(r) {
			if started {
				pendingSpace = true
			}
			continue
		}
		if pendingSpace {
			b.WriteByte(' ')
			pendingSpace = false
		}
		b.WriteRune(r)
		started = true
	}
	return b.String()
}

// EvaluateOCR compares normalized expected and predicted OCR text using
// rune-level Levenshtein distance. CER is distance divided by max(1, |GT|).
func EvaluateOCR(gtText, predText string) OCRResult {
	gt := []rune(NormalizeOCRText(gtText))
	pred := []rune(NormalizeOCRText(predText))
	distance := runeEditDistance(gt, pred)
	return OCRResult{
		Exact:        distance == 0,
		CER:          float64(distance) / float64(maxInt(1, len(gt))),
		EditDistance: distance,
		GTLength:     len(gt),
		PredLength:   len(pred),
	}
}

func runeEditDistance(a, b []rune) int {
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

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}
