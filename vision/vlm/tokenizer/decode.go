package tokenizer

import (
	"fmt"
	"strings"
	"unicode/utf8"
)

// scanUTF8Token inspects one UTF-8 scalar at the start of b. On success it
// returns the rune, its byte length and valid=true. On failure it returns
// valid=false and consumed=the number of leading bytes that formed a valid
// prefix of a scalar (matching Rust's Utf8Chunks/from_utf8_lossy grouping).
func scanUTF8Token(b []byte) (r rune, consumed int, valid bool) {
	if len(b) == 0 {
		return 0, 0, false
	}
	b0 := b[0]
	if b0 < 0x80 {
		return rune(b0), 1, true
	}
	var need int
	var lo2, hi2 byte
	switch {
	case b0 >= 0xC2 && b0 <= 0xDF:
		need = 2
		lo2, hi2 = 0x80, 0xBF
	case b0 >= 0xE0 && b0 <= 0xEF:
		need = 3
		switch b0 {
		case 0xE0:
			lo2, hi2 = 0xA0, 0xBF
		case 0xED:
			lo2, hi2 = 0x80, 0x9F
		default:
			lo2, hi2 = 0x80, 0xBF
		}
	case b0 >= 0xF0 && b0 <= 0xF4:
		need = 4
		switch b0 {
		case 0xF0:
			lo2, hi2 = 0x90, 0xBF
		case 0xF4:
			lo2, hi2 = 0x80, 0x8F
		default:
			lo2, hi2 = 0x80, 0xBF
		}
	default:
		return 0, 1, false
	}
	matched := 1
	if len(b) <= matched {
		return 0, matched, false
	}
	if b[1] < lo2 || b[1] > hi2 {
		return 0, matched, false
	}
	matched++
	for matched < need {
		if len(b) <= matched {
			return 0, matched, false
		}
		if b[matched] < 0x80 || b[matched] > 0xBF {
			return 0, matched, false
		}
		matched++
	}
	switch need {
	case 2:
		r = rune(b0&0x1F)<<6 | rune(b[1]&0x3F)
	case 3:
		r = rune(b0&0x0F)<<12 | rune(b[1]&0x3F)<<6 | rune(b[2]&0x3F)
	case 4:
		r = rune(b0&0x07)<<18 | rune(b[1]&0x3F)<<12 | rune(b[2]&0x3F)<<6 | rune(b[3]&0x3F)
	}
	return r, matched, true
}

// utf8Lossy is Rust's String::from_utf8_lossy semantics: every invalid chunk
// (including a truncated but otherwise valid prefix) becomes one U+FFFD.
// This is required to match tokenizers' ByteLevel decoder exactly; Go's
// strings.ToValidUTF8 groups invalid bytes differently.
func utf8Lossy(b []byte) string {
	if utf8.Valid(b) {
		return string(b)
	}
	var sb strings.Builder
	sb.Grow(len(b) + 8)
	for i := 0; i < len(b); {
		r, n, ok := scanUTF8Token(b[i:])
		if ok {
			sb.WriteRune(r)
		} else {
			sb.WriteRune(utf8.RuneError)
		}
		i += n
	}
	return sb.String()
}

// Decode converts token IDs back to text using the ByteLevel decoder. All
// normal token bytes are concatenated before UTF-8 lossy conversion, so byte
// sequences split across tokens decode to a single rune. Added tokens are
// emitted as their literal content. Special added tokens are omitted when
// skipSpecialTokens is true; non-special added tokens such as <OBJ> remain.
func (t *Tokenizer) Decode(ids []int, skipSpecialTokens bool) (string, error) {
	if len(ids) == 0 {
		return "", nil
	}
	buf := make([]byte, 0, len(ids)*4)
	for _, id := range ids {
		tok, ok := t.idToTok[id]
		if !ok {
			return "", fmt.Errorf("tokenizer: unknown token id %d", id)
		}
		if added, isAdded := t.addedByID[id]; isAdded {
			if skipSpecialTokens && added.Special {
				continue
			}
			buf = append(buf, added.Content...)
			continue
		}
		for _, r := range tok {
			if b, ok := t.byteDec[r]; ok {
				buf = append(buf, b)
			} else {
				buf = utf8.AppendRune(buf, r)
			}
		}
	}
	return utf8Lossy(buf), nil
}
