package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/dlclark/regexp2"
	"golang.org/x/text/unicode/norm"
)

type addedTok struct {
	ID      int    `json:"id"`
	Content string `json:"content"`
	Special bool   `json:"special"`
}

type tokJSON struct {
	AddedTokens []addedTok `json:"added_tokens"`
	Model       struct {
		Vocab  map[string]int `json:"vocab"`
		Merges [][]string     `json:"merges"`
	} `json:"model"`
	PreTokenizer struct {
		Type          string `json:"type"`
		Pretokenizers []struct {
			Type    string `json:"type"`
			Pattern struct {
				Regex string `json:"regex"`
			} `json:"pattern"`
			AddPrefixSpace bool `json:"add_prefix_space"`
		} `json:"pretokenizers"`
	} `json:"pre_tokenizer"`
	Normalizer struct {
		Type string `json:"type"`
	} `json:"normalizer"`
}

type golden struct {
	AddedTokens []struct {
		ID      int      `json:"id"`
		Content string   `json:"content"`
		IDs     []int    `json:"ids"`
		Tokens  []string `json:"tokens"`
	} `json:"added_tokens"`
	Cases []struct {
		Text       string   `json:"text"`
		Normalized string   `json:"normalized"`
		IDs        []int    `json:"ids"`
		Tokens     []string `json:"tokens"`
		Decoded    string   `json:"decoded"`
	} `json:"cases"`
}

type Tokenizer struct {
	vocab      map[string]int
	idToTok    map[int]string
	debug      bool
	merges     map[[2]string]int
	added      []addedTok
	addedTrie  *trieNode
	re         *regexp2.Regexp
	byteEnc    [256]rune
	byteToChar map[byte]string
}

type trieNode struct {
	children map[byte]*trieNode
	id       int
	hasID    bool
}

func newTrie() *trieNode { return &trieNode{children: map[byte]*trieNode{}} }

func (t *trieNode) insert(s string, id int) {
	n := t
	for i := 0; i < len(s); i++ {
		ch := s[i]
		next := n.children[ch]
		if next == nil {
			next = newTrie()
			n.children[ch] = next
		}
		n = next
	}
	n.id = id
	n.hasID = true
}

func (t *trieNode) longest(s string, start int) (int, int) {
	n := t
	bestLen, bestID := 0, 0
	for i := start; i < len(s); i++ {
		next := n.children[s[i]]
		if next == nil {
			break
		}
		n = next
		if n.hasID {
			bestLen = i - start + 1
			bestID = n.id
		}
	}
	return bestLen, bestID
}

func bytesToUnicode() [256]rune {
	bs := make([]int, 0, 256)
	for b := int('!'); b <= int('~'); b++ {
		bs = append(bs, b)
	}
	for b := 0xA1; b <= 0xAC; b++ {
		bs = append(bs, b)
	}
	for b := 0xAE; b <= 0xFF; b++ {
		bs = append(bs, b)
	}
	inBS := make(map[int]bool, len(bs))
	for _, b := range bs {
		inBS[b] = true
	}
	var out [256]rune
	for _, b := range bs {
		out[b] = rune(b)
	}
	n := 0
	for b := 0; b < 256; b++ {
		if !inBS[b] {
			out[b] = rune(256 + n)
			n++
		}
	}
	return out
}

func loadTokenizer(path string) (*Tokenizer, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var raw tokJSON
	if err := json.Unmarshal(b, &raw); err != nil {
		return nil, err
	}
	idToTok := make(map[int]string, len(raw.Model.Vocab))
	for k, v := range raw.Model.Vocab {
		idToTok[v] = k
	}
	t := &Tokenizer{
		vocab:     raw.Model.Vocab,
		idToTok:   idToTok,
		merges:    make(map[[2]string]int, len(raw.Model.Merges)),
		added:     raw.AddedTokens,
		addedTrie: newTrie(),
		byteEnc:   bytesToUnicode(),
	}
	for i, m := range raw.Model.Merges {
		if len(m) != 2 {
			return nil, fmt.Errorf("bad merge at %d", i)
		}
		t.merges[[2]string{m[0], m[1]}] = i
	}
	for _, a := range raw.AddedTokens {
		t.addedTrie.insert(a.Content, a.ID)
	}
	reStr := ""
	for _, pt := range raw.PreTokenizer.Pretokenizers {
		if pt.Type == "Split" && pt.Pattern.Regex != "" {
			reStr = pt.Pattern.Regex
		}
	}
	if reStr == "" {
		return nil, fmt.Errorf("split regex not found")
	}
	re, err := regexp2.Compile(reStr, regexp2.None)
	if err != nil {
		return nil, err
	}
	t.re = re
	return t, nil
}

func (t *Tokenizer) splitAdded(text string) []struct {
	seg  string
	id   int
	isID bool
} {
	var out []struct {
		seg  string
		id   int
		isID bool
	}
	start := 0
	for i := 0; i < len(text); {
		if n, id := t.addedTrie.longest(text, i); n > 0 {
			if i > start {
				out = append(out, struct {
					seg  string
					id   int
					isID bool
				}{text[start:i], 0, false})
			}
			out = append(out, struct {
				seg  string
				id   int
				isID bool
			}{text[i : i+n], id, true})
			i += n
			start = i
			continue
		}
		_, size := utf8.DecodeRuneInString(text[i:])
		if size == 0 {
			size = 1
		}
		i += size
	}
	if start < len(text) {
		out = append(out, struct {
			seg  string
			id   int
			isID bool
		}{text[start:], 0, false})
	}
	return out
}

func (t *Tokenizer) splitRegex(text string) []string {
	runes := []rune(text)
	if len(runes) == 0 {
		return nil
	}
	var pieces []string
	prev := 0
	m, err := t.re.FindRunesMatch(runes)
	if err != nil {
		panic(err)
	}
	for m != nil {
		start := m.Index
		end := start + m.Length
		if start > prev {
			pieces = append(pieces, string(runes[prev:start]))
		}
		if end > start {
			pieces = append(pieces, m.String())
		}
		prev = end
		m, err = t.re.FindNextMatch(m)
		if err != nil {
			panic(err)
		}
	}
	if prev < len(runes) {
		pieces = append(pieces, string(runes[prev:]))
	}
	return pieces
}

func (t *Tokenizer) byteLevelEncode(s string) []string {
	b := []byte(s)
	out := make([]string, len(b))
	for i, c := range b {
		out[i] = string(t.byteEnc[c])
	}
	return out
}

func (t *Tokenizer) bpeWord(s string) []int {
	symbols := t.byteLevelEncode(s)
	if len(symbols) == 0 {
		return nil
	}
	for len(symbols) > 1 {
		bestRank := int(^uint(0) >> 1)
		bestIdx := -1
		for i := 0; i+1 < len(symbols); i++ {
			if r, ok := t.merges[[2]string{symbols[i], symbols[i+1]}]; ok && r < bestRank {
				bestRank = r
				bestIdx = i
			}
		}
		if bestIdx < 0 {
			break
		}
		merged := symbols[bestIdx] + symbols[bestIdx+1]
		ns := make([]string, 0, len(symbols)-1)
		ns = append(ns, symbols[:bestIdx]...)
		ns = append(ns, merged)
		ns = append(ns, symbols[bestIdx+2:]...)
		symbols = ns
	}
	out := make([]int, 0, len(symbols))
	for _, sym := range symbols {
		id, ok := t.vocab[sym]
		if !ok {
			// byte fallback absent; report as -1
			out = append(out, -1)
		} else {
			out = append(out, id)
		}
	}
	return out
}

// legacyStarterMarks are combining marks that tokenizers 0.22.2's NFC table
// treats as CCC=0 (older Unicode normalization tables than x/text).
var legacyStarterMarks = map[rune]bool{
	0x07FD: true, 0x0899: true, 0x089A: true, 0x089B: true, 0x08CF: true,
	0x08D0: true, 0x08D1: true, 0x08D2: true, 0x08D3: true, 0x0C3C: true,
	0x0D3B: true, 0x0D3C: true, 0x0EBA: true, 0x1715: true, 0x1ABF: true,
	0x1AC0: true, 0x1AC3: true, 0x1AC4: true, 0x1ACA: true, 0x1DF7: true,
	0x1DF8: true, 0x1DF9: true, 0x1DFA: true, 0xA82C: true, 0x10F46: true,
	0x10F47: true, 0x10F4B: true, 0x10F4D: true, 0x10F4E: true, 0x10F4F: true,
	0x10F50: true, 0x10F83: true, 0x10F85: true, 0x11070: true, 0x1133B: true,
	0x11839: true, 0x1183A: true, 0x1193D: true, 0x1193E: true, 0x11943: true,
	0x119E0: true, 0x11A34: true, 0x11A47: true, 0x11A99: true, 0x11D42: true,
	0x11D44: true, 0x11D45: true, 0x11D97: true, 0x16FF0: true, 0x16FF1: true,
}

// tokenizersNFC matches the NFC normalization of HuggingFace tokenizers
// 0.22.2 (unicode-normalization tables), which differs from x/text/unicode/norm
// on the legacy combining marks above and on the Dives Akuru composition.
func tokenizersNFC(s string) string {
	var b strings.Builder
	b.Grow(len(s))
	segStart := 0
	var prev rune
	for i, r := range s {
		if legacyStarterMarks[r] {
			if i > segStart {
				b.WriteString(norm.NFC.String(s[segStart:i]))
			}
			b.WriteRune(r)
			segStart = i + utf8.RuneLen(r)
		} else if prev == 0x11935 && r == 0x11930 {
			if i > segStart {
				b.WriteString(norm.NFC.String(s[segStart:i]))
			}
			segStart = i
		}
		prev = r
	}
	if segStart < len(s) {
		b.WriteString(norm.NFC.String(s[segStart:]))
	}
	return b.String()
}

func (t *Tokenizer) Encode(text string, normalize bool) []int {
	var ids []int
	for _, part := range t.splitAdded(text) {
		if part.isID {
			ids = append(ids, part.id)
			continue
		}
		seg := part.seg
		if normalize {
			seg = tokenizersNFC(seg)
		}
		for _, piece := range t.splitRegex(seg) {
			w := t.bpeWord(piece)
			if t.debug {
				toks := make([]string, len(w))
				for i, id := range w {
					toks[i] = t.idToTok[id]
				}
				fmt.Printf("PIECE %q -> ids=%v toks=%q\n", piece, w, toks)
			}
			ids = append(ids, w...)
		}
	}
	return ids
}

func equalInts(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func envOr(key, fallback string) string {
	if value := os.Getenv(key); value != "" {
		return value
	}
	return fallback
}

func findRepoRoot() string {
	dir, err := os.Getwd()
	if err != nil {
		return "."
	}
	for i := 0; i < 6; i++ {
		if _, err := os.Stat(filepath.Join(dir, "tools", "vlm_m0", "fixtures", "tokenizer_golden.json")); err == nil {
			return dir
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			break
		}
		dir = parent
	}
	return "."
}

func main() {
	repoRoot := findRepoRoot()
	defaultSource := envOr("RAVEN_VLM_SOURCE_DIR", filepath.Join(repoRoot, "..", "models", "vlm", "wevisone-vl-2b-source"))
	defaultOutDir := envOr("RAVEN_VLM_M0_OUT", filepath.Join(repoRoot, "..", "_vlm_m0", "output"))
	defaultGolden := envOr("RAVEN_VLM_TOKENIZER_GOLDEN", filepath.Join(repoRoot, "tools", "vlm_m0", "fixtures", "tokenizer_golden.json"))
	defaultOut := envOr("RAVEN_VLM_TOKENIZER_PARITY_OUT", filepath.Join(defaultOutDir, "tokenizer_parity.json"))
	debug := flag.Bool("debug", false, "print pieces")
	oneText := flag.String("text", "", "debug one text")
	sourceDir := flag.String("source", defaultSource, "model source dir")
	goldenPath := flag.String("golden", defaultGolden, "golden json")
	outPath := flag.String("out", defaultOut, "report json")
	flag.Parse()
	t0 := time.Now()
	tok, err := loadTokenizer(filepath.Join(*sourceDir, "tokenizer.json"))
	if err != nil {
		fmt.Fprintln(os.Stderr, "load:", err)
		os.Exit(1)
	}
	tok.debug = *debug
	loadMs := float64(time.Since(t0).Microseconds()) / 1000
	if *oneText != "" {
		tok.debug = true
		fmt.Printf("TEXT %q\nIDS %v\n", *oneText, tok.Encode(*oneText, true))
		return
	}
	gb, err := os.ReadFile(*goldenPath)
	if err != nil {
		fmt.Fprintln(os.Stderr, "golden:", err)
		os.Exit(1)
	}
	var g golden
	if err := json.Unmarshal(gb, &g); err != nil {
		fmt.Fprintln(os.Stderr, "golden parse:", err)
		os.Exit(1)
	}
	addedMismatches := []map[string]any{}
	for _, a := range g.AddedTokens {
		got := tok.Encode(a.Content, true)
		if !equalInts(got, a.IDs) {
			addedMismatches = append(addedMismatches, map[string]any{"id": a.ID, "content": a.Content, "want": a.IDs, "got": got})
		}
	}
	caseMismatches := []map[string]any{}
	for _, c := range g.Cases {
		got := tok.Encode(c.Text, true)
		if !equalInts(got, c.IDs) {
			caseMismatches = append(caseMismatches, map[string]any{"text": c.Text, "want": c.IDs, "got": got})
		}
	}
	// timing
	benchStart := time.Now()
	iters := 200
	for i := 0; i < iters; i++ {
		for _, c := range g.Cases {
			_ = tok.Encode(c.Text, true)
		}
	}
	elapsed := float64(time.Since(benchStart).Microseconds()) / 1000
	report := map[string]any{
		"load_ms":                loadMs,
		"added_tokens_checked":   len(g.AddedTokens),
		"added_mismatches":       len(addedMismatches),
		"added_mismatch_samples": addedMismatches,
		"cases_checked":          len(g.Cases),
		"case_mismatches":        len(caseMismatches),
		"case_mismatch_samples":  caseMismatches,
		"cases_per_iteration":    len(g.Cases),
		"bench_iterations":       iters,
		"bench_total_ms":         elapsed,
		"bench_ms_per_case":      elapsed / float64(iters*len(g.Cases)),
		"normalizer":             tok.re.String(),
	}
	// sort mismatch samples by content for readability, keep max 20
	sort.SliceStable(caseMismatches, func(i, j int) bool {
		return fmt.Sprint(caseMismatches[i]["text"]) < fmt.Sprint(caseMismatches[j]["text"])
	})
	if len(caseMismatches) > 20 {
		report["case_mismatch_samples"] = caseMismatches[:20]
	}
	out, _ := json.MarshalIndent(report, "", "  ")
	if err := os.WriteFile(*outPath, out, 0o644); err != nil {
		fmt.Fprintln(os.Stderr, "write:", err)
		os.Exit(1)
	}
	fmt.Printf("load_ms=%.3f added=%d/%d cases=%d/%d matches bench_ms=%.2f\n",
		loadMs, len(g.AddedTokens)-len(addedMismatches), len(g.AddedTokens),
		len(g.Cases)-len(caseMismatches), len(g.Cases), elapsed)
	for i, m := range caseMismatches {
		if i >= 8 {
			break
		}
		fmt.Printf("MISMATCH text=%q\n want=%v\n got =%v\n", m["text"], m["want"], m["got"])
	}
	_ = strings.Builder{}
	if len(addedMismatches) > 0 || len(caseMismatches) > 0 {
		os.Exit(2)
	}
}
