package wevisone

import (
	"strings"
	"unicode"
	"unicode/utf8"
)

// ParseSegBoxes is a line-for-line port of wevisone_vl/engine.py
// parse_seg_boxes:
//
//	text = (text or "").split("<|im_end|>", 1)[0]
//	for body in BOX_RE.findall(text):
//	    for prefix in SEG_RE.split(body)[:-1]:
//	        numbers = [int(v) for v in COORD_RE.findall(prefix)]
//	        if len(numbers) < 4: continue
//	        x1,y1,x2,y2 = numbers[-4:]
//	        if all(0<=v<=1000) and x2>x1 and y2>y1:
//	            boxes.append([x1/1000.0, ...])
//
// It returns normalized 0..1 xyxy boxes in text order.
func ParseSegBoxes(text string) [][4]float64 {
	if i := strings.Index(text, "<|im_end|>"); i >= 0 {
		text = text[:i]
	}
	boxes := make([][4]float64, 0)
	for _, body := range findBoxBodies(text) {
		for _, prefix := range segPrefixes(body) {
			numbers := parseCoordNumbers(prefix)
			if len(numbers) < 4 {
				continue
			}
			n := len(numbers)
			x1, y1, x2, y2 := numbers[n-4], numbers[n-3], numbers[n-2], numbers[n-1]
			if x1 < 0 || x1 > 1000 || y1 < 0 || y1 > 1000 || x2 < 0 || x2 > 1000 || y2 < 0 || y2 > 1000 {
				continue
			}
			if x2 <= x1 || y2 <= y1 {
				continue
			}
			boxes = append(boxes, [4]float64{
				float64(x1) / 1000.0,
				float64(y1) / 1000.0,
				float64(x2) / 1000.0,
				float64(y2) / 1000.0,
			})
		}
	}
	return boxes
}

// CleanResponse mirrors the official engine response cleanup:
//
//	raw.split("<|im_end|>", 1)[0].split("<|endoftext|>", 1)[0].strip()
func CleanResponse(raw string) string {
	if i := strings.Index(raw, "<|im_end|>"); i >= 0 {
		raw = raw[:i]
	}
	if i := strings.Index(raw, "<|endoftext|>"); i >= 0 {
		raw = raw[:i]
	}
	return pythonStrip(raw)
}

// FindTokenPositions returns all indices where id occurs in tokenIDs.
func FindTokenPositions(tokenIDs []int, id int) []int {
	var out []int
	for i, v := range tokenIDs {
		if v == id {
			out = append(out, i)
		}
	}
	return out
}

// asciiEqualFoldAt reports whether s[pos:pos+len(lower)] equals lower
// case-insensitively for ASCII letters.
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

func indexFoldASCII(s, lower string, from int) int {
	if from < 0 {
		from = 0
	}
	for i := from; i+len(lower) <= len(s); i++ {
		if s[i] == lower[0] || s[i] == lower[0]-('a'-'A') {
			if asciiEqualFoldAt(s, i, lower) {
				return i
			}
		}
	}
	return -1
}

// findBoxBodies mirrors BOX_RE.findall with
// r"<box>(.*?)(?:</box>|$)" DOTALL|IGNORECASE.
func findBoxBodies(text string) []string {
	var bodies []string
	pos := 0
	for pos <= len(text) {
		open := indexFoldASCII(text, "<box>", pos)
		if open < 0 {
			break
		}
		bodyStart := open + len("<box>")
		closeIdx := indexFoldASCII(text, "</box>", bodyStart)
		if closeIdx >= 0 {
			bodies = append(bodies, text[bodyStart:closeIdx])
			pos = closeIdx + len("</box>")
			continue
		}
		// Python re `$` without MULTILINE matches at end of string or just
		// before a final '\n'. With DOTALL, `.*?` expands to that position.
		end := len(text)
		if end > 0 && text[end-1] == '\n' && end-1 >= bodyStart {
			end--
		}
		bodies = append(bodies, text[bodyStart:end])
		break
	}
	return bodies
}

// segPrefixes mirrors SEG_RE.split(body)[:-1] for r"<OBJ>" IGNORECASE.
func segPrefixes(body string) []string {
	var out []string
	start := 0
	pos := 0
	for {
		idx := indexFoldASCII(body, "<obj>", pos)
		if idx < 0 {
			break
		}
		out = append(out, body[start:idx])
		start = idx + len("<obj>")
		pos = start
	}
	return out
}

// parseCoordNumbers mirrors COORD_RE.findall for r"<(\d{1,4})>" where Python
// `\d` matches Unicode decimal digits (Nd) and int() parses them.
func parseCoordNumbers(s string) []int {
	var nums []int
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
			i = i + 1
		} else {
			// No '<' can occur inside the digit run, so resuming at j cannot
			// skip a possible match start.
			i = j
		}
	}
	return nums
}

// decimalDigitValue returns the value 0..9 of a Unicode decimal digit rune.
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

// ParseBoxes is the task-level box parser ported from M1 validation
// parse_task_boxes. Bodies containing <OBJ> use ParseSegBoxes verbatim; other
// bodies are comma-separated groups of >=4 coordinate tokens whose last four
// must be in 0..1000 with x2>x1 and y2>y1. It returns normalized xyxy boxes.
func ParseBoxes(text string) [][4]float64 {
	if i := strings.Index(text, "<|im_end|>"); i >= 0 {
		text = text[:i]
	}
	boxes := make([][4]float64, 0)
	for _, body := range findBoxBodies(text) {
		if indexFoldASCII(body, "<obj>", 0) >= 0 {
			boxes = append(boxes, ParseSegBoxes("<box>"+body+"</box>")...)
			continue
		}
		for _, group := range strings.Split(body, ",") {
			numbers := parseCoordNumbers(group)
			if len(numbers) < 4 {
				continue
			}
			n := len(numbers)
			x1, y1, x2, y2 := numbers[n-4], numbers[n-3], numbers[n-2], numbers[n-1]
			if x1 < 0 || x1 > 1000 || y1 < 0 || y1 > 1000 || x2 < 0 || x2 > 1000 || y2 < 0 || y2 > 1000 {
				continue
			}
			if x2 <= x1 || y2 <= y1 {
				continue
			}
			boxes = append(boxes, [4]float64{
				float64(x1) / 1000.0,
				float64(y1) / 1000.0,
				float64(x2) / 1000.0,
				float64(y2) / 1000.0,
			})
		}
	}
	return boxes
}

// ResponseSyntaxOK mirrors M1 validation response_syntax_ok for the structured
// response protocol (empty response allowed; <ref> optional; <box> bodies with
// either comma-separated <OBJ> segments or comma-separated coordinate groups;
// "none" accepted as empty prediction).
func ResponseSyntaxOK(text string) bool {
	body := text
	if i := strings.Index(body, "<|im_end|>"); i >= 0 {
		body = body[:i]
	}
	body = pythonStrip(body)
	if body == "" {
		return true
	}
	pos := 0
	chunks := 0
	for pos <= len(body) {
		open := indexFoldASCII(body, "<box>", pos)
		if open < 0 {
			break
		}
		closeIdx := indexFoldASCII(body, "</box>", open+len("<box>"))
		if closeIdx < 0 {
			return false
		}
		gap := strings.Trim(body[pos:open], ", ")
		if gap != "" {
			trimmed := pythonStrip(gap)
			if asciiEqualFoldAt(trimmed, 0, "<ref>") {
				end := lastIndexFoldASCII(trimmed, "</ref>")
				if end < 0 {
					return false
				}
				trimmed = trimmed[end+len("</ref>"):]
			}
			if strings.Trim(trimmed, ", ") != "" {
				return false
			}
		}
		chunkBody := body[open+len("<box>") : closeIdx]
		if indexFoldASCII(chunkBody, "<obj>", 0) >= 0 {
			for _, part := range strings.Split(chunkBody, ",") {
				p := pythonStrip(part)
				if indexFoldASCII(p, "<obj>", 0) < 0 {
					return false
				}
				prefix := p[:indexFoldASCII(p, "<obj>", 0)]
				nums := parseCoordNumbers(prefix)
				if len(nums) != 4 {
					return false
				}
				if strings.TrimSpace(stripCoordTokens(prefix)) != "" {
					return false
				}
				x1, y1, x2, y2 := nums[0], nums[1], nums[2], nums[3]
				if !coordInRange(x1) || !coordInRange(y1) || !coordInRange(x2) || !coordInRange(y2) || x2 <= x1 || y2 <= y1 {
					return false
				}
			}
		} else if strings.ToLower(pythonStrip(chunkBody)) == "none" {
			// accepted empty prediction
		} else {
			for _, group := range strings.Split(chunkBody, ",") {
				nums := parseCoordNumbers(group)
				if len(nums) < 4 {
					return false
				}
				if strings.TrimSpace(stripCoordTokens(group)) != "" {
					return false
				}
				n := len(nums)
				x1, y1, x2, y2 := nums[n-4], nums[n-3], nums[n-2], nums[n-1]
				if !coordInRange(x1) || !coordInRange(y1) || !coordInRange(x2) || !coordInRange(y2) || x2 <= x1 || y2 <= y1 {
					return false
				}
			}
		}
		pos = closeIdx + len("</box>")
		chunks++
	}
	if strings.Trim(body[pos:], ", ") != "" {
		return false
	}
	return chunks > 0
}

func coordInRange(v int) bool { return v >= 0 && v <= 1000 }

func lastIndexFoldASCII(s, lower string) int {
	for i := len(s) - len(lower); i >= 0; i-- {
		if asciiEqualFoldAt(s, i, lower) {
			return i
		}
	}
	return -1
}

func stripCoordTokens(s string) string {
	out := make([]byte, 0, len(s))
	for i := 0; i < len(s); {
		if s[i] == '<' {
			j := i + 1
			count := 0
			for j < len(s) && s[j] >= '0' && s[j] <= '9' {
				j++
				count++
			}
			if count >= 1 && count <= 4 && j < len(s) && s[j] == '>' {
				i = j + 1
				continue
			}
		}
		out = append(out, s[i])
		i++
	}
	return string(out)
}

// taskEntry keeps point-vs-box kind internally so a valid point at (0,0) is
// not confused with the zero value of TaskItem.Point.
type taskEntry struct {
	item  TaskItem
	point bool
}

// ParseTaskItems parses the structured WeVisOne response into TaskItems,
// pairing each preceding <ref> label with the boxes/points that follow it.
// Rectangular boxes use normalized xyxy (0..1); points use normalized xy
// (0..1) with Point set and Box zero. The parser is case-insensitive for tags,
// stops at <|im_end|>, and returns no items for an empty/"none" response.
func ParseTaskItems(text string) []TaskItem {
	entries := parseTaskEntries(text)
	items := make([]TaskItem, 0, len(entries))
	for _, e := range entries {
		items = append(items, e.item)
	}
	return items
}

// ParsePoints is a convenience parser returning only normalized points from a
// structured WeVisOne response. Points at (0,0) are preserved.
func ParsePoints(text string) [][2]float64 {
	entries := parseTaskEntries(text)
	out := make([][2]float64, 0, len(entries))
	for _, e := range entries {
		if e.point {
			out = append(out, e.item.Point)
		}
	}
	return out
}

func parseTaskEntries(text string) []taskEntry {
	if i := strings.Index(text, "<|im_end|>"); i >= 0 {
		text = text[:i]
	}
	items := make([]taskEntry, 0)
	lastLabel := ""
	pos := 0
	for pos < len(text) {
		refOpen := indexFoldASCII(text, "<ref>", pos)
		boxOpen := indexFoldASCII(text, "<box>", pos)
		ptOpen := indexFoldASCII(text, "<point>", pos)
		next := -1
		kind := ""
		for _, cand := range []struct {
			idx  int
			kind string
		}{{refOpen, "ref"}, {boxOpen, "box"}, {ptOpen, "point"}} {
			if cand.idx >= 0 && (next < 0 || cand.idx < next) {
				next = cand.idx
				kind = cand.kind
			}
		}
		if next < 0 {
			break
		}
		switch kind {
		case "ref":
			start := next + len("<ref>")
			closeIdx := indexFoldASCII(text, "</ref>", start)
			if closeIdx < 0 {
				// Stop: malformed ref; do not guess.
				return items
			}
			lastLabel = pythonStrip(text[start:closeIdx])
			pos = closeIdx + len("</ref>")
		case "box":
			start := next + len("<box>")
			closeIdx := indexFoldASCII(text, "</box>", start)
			var body string
			if closeIdx < 0 {
				body = text[start:]
				pos = len(text)
			} else {
				body = text[start:closeIdx]
				pos = closeIdx + len("</box>")
			}
			boxes := ParseBoxes("<box>" + body + "</box>")
			// "none" or malformed box body yields no boxes.
			for _, b := range boxes {
				items = append(items, taskEntry{item: TaskItem{Box: b, Label: lastLabel}})
			}
		case "point":
			start := next + len("<point>")
			closeIdx := indexFoldASCII(text, "</point>", start)
			var body string
			if closeIdx < 0 {
				body = text[start:]
				pos = len(text)
			} else {
				body = text[start:closeIdx]
				pos = closeIdx + len("</point>")
			}
			nums := parseCoordNumbers(body)
			if len(nums) >= 2 && coordInRange(nums[0]) && coordInRange(nums[1]) {
				items = append(items, taskEntry{
					item: TaskItem{
						Point: [2]float64{float64(nums[0]) / 1000.0, float64(nums[1]) / 1000.0},
						Label: lastLabel,
					},
					point: true,
				})
			}
		}
	}
	return items
}
