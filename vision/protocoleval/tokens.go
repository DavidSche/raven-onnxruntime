package protocoleval

import (
	"math"
	"unicode"
	"unicode/utf8"

	"github.com/DavidSche/raven-onnxruntime/vision/wevisone"
)

// ExtractCoordinateTokens returns every <n> coordinate token value in s,
// mirroring the official parser's 1..4 Unicode-decimal-digit rule. The caller
// normally passes wevisone.CleanResponse(response) so text after <|im_end|> is
// ignored.
func ExtractCoordinateTokens(s string) []int {
	nums := make([]int, 0)
	for i := 0; i < len(s); {
		if s[i] != '<' {
			i++
			continue
		}
		j := i + 1
		count := 0
		val := 0
		for j < len(s) {
			r, size := utf8.DecodeRuneInString(s[j:])
			d, ok := decimalDigitValue(r)
			if !ok {
				break
			}
			count++
			if count <= 4 {
				val = val*10 + d
			}
			j += size
		}
		if count >= 1 && count <= 4 && j < len(s) && s[j] == '>' {
			nums = append(nums, val)
			i = j + 1
			continue
		}
		if count == 0 {
			i++
		} else {
			i = j
		}
	}
	return nums
}

func decimalDigitValue(r rune) (int, bool) {
	if r >= '0' && r <= '9' {
		return int(r - '0'), true
	}
	for _, rng := range unicode.Nd.R16 {
		lo, hi, stride := rune(rng.Lo), rune(rng.Hi), rune(rng.Stride)
		if r >= lo && r <= hi {
			if stride == 1 {
				return int(r-lo) % 10, true
			}
			if (r-lo)%stride == 0 {
				return int((r-lo)/stride) % 10, true
			}
			return 0, false
		}
	}
	for _, rng := range unicode.Nd.R32 {
		lo, hi, stride := rune(rng.Lo), rune(rng.Hi), rune(rng.Stride)
		if r >= lo && r <= hi {
			if stride == 1 {
				return int(r-lo) % 10, true
			}
			if (r-lo)%stride == 0 {
				return int((r-lo)/stride) % 10, true
			}
			return 0, false
		}
	}
	return 0, false
}

// CountOBJTokens counts literal <OBJ> tokens case-insensitively after the
// official response cleanup truncation at <|im_end|>/<|endoftext|>.
func CountOBJTokens(response string) int {
	clean := wevisone.CleanResponse(response)
	count := 0
	for i := 0; i+len("<obj>") <= len(clean); i++ {
		if asciiEqualFoldAt(clean, i, "<obj>") {
			count++
			i += len("<obj>") - 1
		}
	}
	return count
}

func asciiEqualFoldAt(s string, pos int, lower string) bool {
	if pos < 0 || pos+len(lower) > len(s) {
		return false
	}
	for i := 0; i < len(lower); i++ {
		c := s[pos+i]
		if c >= 'A' && c <= 'Z' {
			c += 'a' - 'A'
		}
		if c != lower[i] {
			return false
		}
	}
	return true
}

func expectedCoordinatesFromBoxes(boxes []GTBox) []int {
	coords := make([]int, 0, len(boxes)*4)
	for _, gt := range boxes {
		for _, value := range gt.Box {
			// Match wevisone.encodeBoxTokens: truncate toward zero, then clamp.
			n := int(math.Trunc(value * 1000))
			if n < 0 {
				n = 0
			}
			if n > 1000 {
				n = 1000
			}
			coords = append(coords, n)
		}
	}
	return coords
}

func coordinateMatches(expected, predicted []int) (int, int) {
	total := maxInt(len(expected), len(predicted))
	matches := 0
	for i := 0; i < minInt(len(expected), len(predicted)); i++ {
		if expected[i] == predicted[i] {
			matches++
		}
	}
	return matches, total
}
