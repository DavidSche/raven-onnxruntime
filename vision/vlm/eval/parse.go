// Package eval implements the M5 Detection Benchmark and VLM capability
// evaluation helpers: robust JSON box-output parsing, IoU matching/metrics,
// dataset loaders and report structures. It is pure Go and has no ORT/model
// dependency.
package eval

import (
	"encoding/json"
	"fmt"
	"math"
	"regexp"
	"strconv"
	"strings"
)

// Box is a normalized xyxy box in 0..1 coordinates.
type Box [4]float64

const minBoxArea = 1e-6

// Parsed is the result of parsing one model response with the detection JSON
// contract. It mirrors the reference parser in /e/vlm_bench/parse.py.
type Parsed struct {
	Boxes    []Box    `json:"boxes"`
	Count    int      `json:"count"`
	HasCount bool     `json:"has_count"`
	Fmt      string   `json:"fmt"` // nested | flat | dict | loose | auto | none
	Clean    bool     `json:"clean"`
	Issues   []string `json:"issues"`
}

// N returns the number of valid de-duplicated boxes.
func (p *Parsed) N() int {
	if p == nil {
		return 0
	}
	return len(p.Boxes)
}

// ToPixels converts normalized boxes to pixel xyxy boxes.
func (p *Parsed) ToPixels(w, h int) [][4]float64 {
	if p == nil {
		return nil
	}
	out := make([][4]float64, 0, len(p.Boxes))
	for _, b := range p.Boxes {
		out = append(out, [4]float64{b[0] * float64(w), b[1] * float64(h), b[2] * float64(w), b[3] * float64(h)})
	}
	return out
}

func matchBracket(text string, start int) (int, int) {
	depth := 0
	inStr, esc := false, false
	for j := start; j < len(text); j++ {
		c := text[j]
		if inStr {
			if esc {
				esc = false
			} else if c == '\\' {
				esc = true
			} else if c == '"' {
				inStr = false
			}
			continue
		}
		switch c {
		case '"':
			inStr = true
		case '[':
			depth++
		case ']':
			depth--
			if depth == 0 {
				return start, j
			}
		}
	}
	return start, -1
}

func stripFence(text string) string {
	re := regexp.MustCompile("```[a-zA-Z0-9_-]*")
	t := re.ReplaceAllString(text, "")
	return strings.ReplaceAll(t, "```", "")
}

type span struct{ start, end int }

func topArrays(text string) []span {
	var spans []span
	stack := 0
	inStr, esc := false, false
	start := -1
	for i := 0; i < len(text); i++ {
		c := text[i]
		if inStr {
			if esc {
				esc = false
			} else if c == '\\' {
				esc = true
			} else if c == '"' {
				inStr = false
			}
			continue
		}
		switch c {
		case '"':
			inStr = true
		case '[', '{':
			if c == '[' && stack == 0 {
				start = i
				stack = 1
			} else if stack > 0 {
				stack++
			}
		case ']', '}':
			if stack > 0 {
				stack--
				if stack == 0 && start >= 0 {
					spans = append(spans, span{start, i})
					start = -1
				}
			}
		}
	}
	return spans
}

type candidate struct {
	key string
	arr any
}

func parseJSONValue(s string) (any, bool) {
	var v any
	if err := json.Unmarshal([]byte(s), &v); err != nil {
		return nil, false
	}
	return v, true
}

func candidateArrays(raw string) []candidate {
	text := stripFence(raw)
	out := make([]candidate, 0)
	seen := make(map[span]bool)
	add := func(s, e int, key string) {
		sp := span{s, e}
		if seen[sp] {
			return
		}
		arr, ok := parseJSONValue(text[s : e+1])
		if !ok {
			return
		}
		seen[sp] = true
		out = append(out, candidate{key: key, arr: arr})
	}
	spans := topArrays(text)
	if strings.HasPrefix(strings.TrimSpace(text), "[") {
		for _, sp := range spans {
			add(sp.start, sp.end, "")
		}
		return out
	}
	keyRe := regexp.MustCompile(`(?i)"(?:boxes|bboxes|bbox|bbox_2d|box|objects|detections)"\s*:`)
	for _, loc := range keyRe.FindAllStringIndex(text, -1) {
		i := loc[1]
		for i < len(text) && (text[i] == ' ' || text[i] == '\t' || text[i] == '\r' || text[i] == '\n') {
			i++
		}
		if i >= len(text) || text[i] != '[' {
			continue
		}
		s, e := matchBracket(text, i)
		if e > 0 {
			matched := text[loc[0]:loc[1]]
			key := strings.ToLower(strings.Trim(matched, "\" :"))
			add(s, e, key)
		}
	}
	if len(out) == 0 {
		for _, sp := range spans {
			add(sp.start, sp.end, "")
		}
	}
	return out
}

func asNumber(x any) (float64, bool) {
	switch v := x.(type) {
	case float64:
		return v, true
	case json.Number:
		f, err := v.Float64()
		return f, err == nil
	default:
		return 0, false
	}
}

func tuple4(xs []any) ([4]float64, bool) {
	var out [4]float64
	if len(xs) < 4 {
		return out, false
	}
	for i := 0; i < 4; i++ {
		f, ok := asNumber(xs[i])
		if !ok {
			return out, false
		}
		out[i] = f
	}
	return out, true
}

func iterBoxes(arr any) []struct {
	box  [4]float64
	kind string
} {
	list, ok := arr.([]any)
	if !ok {
		return nil
	}
	var out []struct {
		box  [4]float64
		kind string
	}
	// Python: len(arr)>=4 and all(isinstance(x,(int,float)) for x in arr[:4])
	if len(list) >= 4 {
		if b, ok := tuple4(list); ok {
			out = append(out, struct {
				box  [4]float64
				kind string
			}{b, "flat"})
			return out
		}
	}
	for _, item := range list {
		switch b := item.(type) {
		case map[string]any:
			var v any
			for _, k := range []string{"bbox_2d", "box", "bbox", "boxes"} {
				if cand, ok := b[k]; ok && truthy(cand) {
					v = cand
					break
				}
			}
			if arr, ok := v.([]any); ok {
				if box, ok := tuple4(arr); ok {
					out = append(out, struct {
						box  [4]float64
						kind string
					}{box, "dict"})
				}
			}
		case []any:
			if box, ok := tuple4(b); ok {
				out = append(out, struct {
					box  [4]float64
					kind string
				}{box, "nested"})
			}
		}
	}
	return out
}

func truthy(v any) bool {
	switch x := v.(type) {
	case nil:
		return false
	case bool:
		return x
	case float64:
		return x != 0
	case string:
		return x != ""
	case []any:
		return len(x) > 0
	case map[string]any:
		return len(x) > 0
	default:
		return true
	}
}

func normalizeBox(v [4]float64, w, h int) ([4]float64, string) {
	mx := v[0]
	for _, x := range v[1:] {
		if x > mx {
			mx = x
		}
	}
	if mx <= 1.5 {
		return v, ""
	}
	if w > 0 && h > 0 && mx > 1000.0 {
		return [4]float64{v[0] / float64(w), v[1] / float64(h), v[2] / float64(w), v[3] / float64(h)}, "coord_pixel"
	}
	return [4]float64{v[0] / 1000.0, v[1] / 1000.0, v[2] / 1000.0, v[3] / 1000.0}, "coord_not_normalized"
}

func round4(v float64) float64 {
	return math.Round(v*1e4) / 1e4
}

// ParseResponse parses one detection response. It never panics and always
// returns a Parsed; contract deviations are recorded in Issues.
func ParseResponse(content string, imgW, imgH int) *Parsed {
	p := &Parsed{Fmt: "none"}
	if strings.TrimSpace(content) == "" {
		p.Issues = append(p.Issues, "empty")
		return p
	}
	text := content
	raw := make([][4]float64, 0)
	kinds := make([]string, 0)
	arrs := candidateArrays(text)

	keyCount := make(map[string]int)
	keyList := make([]string, 0)
	for _, c := range arrs {
		if c.key != "" {
			keyCount[c.key]++
			keyList = append(keyList, c.key)
		}
	}
	dup := false
	for _, k := range keyList {
		if keyCount[k] > 1 {
			dup = true
			break
		}
	}
	if dup {
		p.Issues = append(p.Issues, "dup_key")
	}
	for _, c := range arrs {
		for _, b := range iterBoxes(c.arr) {
			raw = append(raw, b.box)
			kinds = append(kinds, b.kind)
		}
	}

	loose := false
	if len(raw) == 0 {
		tupleRe := regexp.MustCompile(`\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]`)
		for _, m := range tupleRe.FindAllStringSubmatch(text, -1) {
			var box [4]float64
			for i := 0; i < 4; i++ {
				f, err := strconv.ParseFloat(m[i+1], 64)
				if err != nil {
					break
				}
				box[i] = f
			}
			raw = append(raw, box)
			kinds = append(kinds, "loose")
		}
		loose = len(raw) > 0
	}

	countRe := regexp.MustCompile(`(?i)"count"\s*:\s*(-?\d+)`)
	countMatch := countRe.FindStringSubmatch(text)
	parseCount := func() (int, bool) {
		if countMatch == nil {
			return 0, false
		}
		n, err := strconv.Atoi(countMatch[1])
		if err != nil {
			return 0, false
		}
		return n, true
	}

	if len(raw) == 0 {
		emptyArr := false
		for _, c := range arrs {
			if list, ok := c.arr.([]any); ok && len(list) == 0 {
				emptyArr = true
				break
			}
		}
		if n, ok := parseCount(); ok {
			p.Count = n
			p.HasCount = true
		}
		if emptyArr && p.HasCount && p.Count == 0 {
			p.Fmt = "nested"
			p.Clean = true
		} else if emptyArr {
			p.Fmt = "nested"
			if !p.HasCount {
				p.Issues = append(p.Issues, "no_count")
			} else {
				p.Issues = append(p.Issues, "count_mismatch")
			}
		} else {
			p.Fmt = "none"
			p.Issues = append(p.Issues, "no_box_array")
		}
		return p
	}

	if loose {
		p.Fmt = "loose"
		p.Issues = append(p.Issues, "loose_regex")
	} else {
		allFlat, allDict := true, true
		for _, k := range kinds {
			if k != "flat" {
				allFlat = false
			}
			if k != "dict" {
				allDict = false
			}
		}
		switch {
		case allFlat:
			p.Fmt = "flat"
		case allDict:
			p.Fmt = "dict"
		default:
			p.Fmt = "nested"
		}
	}

	hasIssue := func(s string) bool {
		for _, x := range p.Issues {
			if x == s {
				return true
			}
		}
		return false
	}
	for _, box := range raw {
		v, note := normalizeBox(box, imgW, imgH)
		if note != "" && !hasIssue(note) {
			p.Issues = append(p.Issues, note)
		}
		xlo, xhi := math.Max(0.0, v[0]), math.Min(1.0, v[2])
		if xlo > xhi {
			xlo, xhi = xhi, xlo
		}
		ylo, yhi := math.Max(0.0, v[1]), math.Min(1.0, v[3])
		if ylo > yhi {
			ylo, yhi = yhi, ylo
		}
		if xhi-xlo <= minBoxArea || yhi-ylo <= minBoxArea {
			if !hasIssue("invalid_box") {
				p.Issues = append(p.Issues, "invalid_box")
			}
			continue
		}
		q := Box{round4(xlo), round4(ylo), round4(xhi), round4(yhi)}
		duplicate := false
		for _, b := range p.Boxes {
			if math.Abs(q[0]-b[0]) < 1e-3 && math.Abs(q[1]-b[1]) < 1e-3 &&
				math.Abs(q[2]-b[2]) < 1e-3 && math.Abs(q[3]-b[3]) < 1e-3 {
				duplicate = true
				break
			}
		}
		if !duplicate {
			p.Boxes = append(p.Boxes, q)
		}
	}

	if n, ok := parseCount(); ok {
		p.Count = n
		p.HasCount = true
	}
	if p.HasCount && p.Count != len(p.Boxes) {
		p.Issues = append(p.Issues, "count_mismatch")
	}
	if !p.HasCount {
		p.Issues = append(p.Issues, "no_count")
	}
	p.Clean = p.Fmt == "nested" && len(p.Issues) == 0
	tail := strings.TrimSpace(stripFence(text))
	if !strings.HasSuffix(tail, "}") && !strings.HasSuffix(tail, "]") {
		p.Issues = append(p.Issues, "truncated_tail")
		p.Clean = false
	}
	return p
}

// FormatReport renders a one-line human-readable parser diagnostic.
func FormatReport(p *Parsed) string {
	if p == nil {
		return "fmt=none n=0 count=0 clean=false issues=-"
	}
	count := "None"
	if p.HasCount {
		count = strconv.Itoa(p.Count)
	}
	issues := "-"
	if len(p.Issues) > 0 {
		issues = strings.Join(p.Issues, ",")
	}
	return fmt.Sprintf("fmt=%s n=%d count=%s clean=%t issues=%s", p.Fmt, len(p.Boxes), count, p.Clean, issues)
}
