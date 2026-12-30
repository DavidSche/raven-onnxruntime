// Package tokenizer implements the JSON-driven tokenizer used by WeVisOne-VL
// and Qwen3-VL artifacts.
//
// It is intentionally separate from vision/tokenizer (which is a placeholder
// cache used by GroundingDINO) and has no package-level mutable state. All
// behavior is derived from tokenizer.json and unsupported components are
// rejected at load time instead of being silently emulated.
package tokenizer

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"strings"
	"sync"
	"unicode/utf8"

	"github.com/dlclark/regexp2"
	"golang.org/x/text/unicode/norm"
)

var (
	// ErrInvalidUTF8 is returned when Encode receives malformed UTF-8.
	ErrInvalidUTF8 = errors.New("tokenizer: invalid UTF-8 input")
)

type rawAddedToken struct {
	ID         int    `json:"id"`
	Content    string `json:"content"`
	SingleWord bool   `json:"single_word"`
	LStrip     bool   `json:"lstrip"`
	RStrip     bool   `json:"rstrip"`
	Normalized bool   `json:"normalized"`
	Special    bool   `json:"special"`
}

type rawTokenizerJSON struct {
	Version      string          `json:"version"`
	Truncation   json.RawMessage `json:"truncation"`
	Padding      json.RawMessage `json:"padding"`
	AddedTokens  []rawAddedToken `json:"added_tokens"`
	Normalizer   json.RawMessage `json:"normalizer"`
	PreTokenizer json.RawMessage `json:"pre_tokenizer"`
	PostProcess  json.RawMessage `json:"post_processor"`
	Decoder      json.RawMessage `json:"decoder"`
	Model        json.RawMessage `json:"model"`
}

type rawNormalizer struct {
	Type string `json:"type"`
}

type rawPattern struct {
	Regex string `json:"Regex"`
}

type rawPreTokenizer struct {
	Type           string            `json:"type"`
	PreTokenizers  []rawPreTokenizer `json:"pretokenizers"`
	Pattern        *rawPattern       `json:"pattern"`
	Behavior       string            `json:"behavior"`
	Invert         bool              `json:"invert"`
	AddPrefixSpace bool              `json:"add_prefix_space"`
	TrimOffsets    bool              `json:"trim_offsets"`
	UseRegex       bool              `json:"use_regex"`
}

type rawPostProcessor struct {
	Type           string `json:"type"`
	AddPrefixSpace bool   `json:"add_prefix_space"`
	TrimOffsets    bool   `json:"trim_offsets"`
	UseRegex       bool   `json:"use_regex"`
}

type rawDecoder struct {
	Type           string `json:"type"`
	AddPrefixSpace bool   `json:"add_prefix_space"`
	TrimOffsets    bool   `json:"trim_offsets"`
	UseRegex       bool   `json:"use_regex"`
}

type rawBPE struct {
	Type                    string            `json:"type"`
	Dropout                 *float64          `json:"dropout"`
	UnkToken                *string           `json:"unk_token"`
	ContinuingSubwordPrefix string            `json:"continuing_subword_prefix"`
	EndOfWordSuffix         string            `json:"end_of_word_suffix"`
	FuseUnk                 bool              `json:"fuse_unk"`
	ByteFallback            bool              `json:"byte_fallback"`
	IgnoreMerges            bool              `json:"ignore_merges"`
	Vocab                   map[string]int    `json:"vocab"`
	Merges                  []json.RawMessage `json:"merges"`
}

type trieNode struct {
	children map[byte]*trieNode
	id       int
	hasID    bool
}

func newTrie() *trieNode { return &trieNode{children: make(map[byte]*trieNode)} }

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

// Tokenizer is an immutable-after-load tokenizer instance.
type Tokenizer struct {
	vocab        map[string]int
	idToTok      map[int]string
	merges       map[[2]string]int
	addedTrie    *trieNode
	addedByID    map[int]rawAddedToken
	addedContent map[string]int
	specialByID  map[int]bool
	re           *regexp2.Regexp
	reMu         sync.Mutex
	normalize    bool
	byteEnc      [256]rune
	byteDec      map[rune]byte
}

// Load reads tokenizer.json from path.
func Load(path string) (*Tokenizer, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("tokenizer: read %s: %w", path, err)
	}
	t, err := LoadBytes(b)
	if err != nil {
		return nil, fmt.Errorf("tokenizer: %s: %w", path, err)
	}
	return t, nil
}

// LoadBytes parses and validates tokenizer.json.
func LoadBytes(data []byte) (*Tokenizer, error) {
	var raw rawTokenizerJSON
	if err := json.Unmarshal(data, &raw); err != nil {
		return nil, fmt.Errorf("parse tokenizer.json: %w", err)
	}
	if raw.Version != "1.0" {
		return nil, fmt.Errorf("unsupported tokenizer version %q (want \"1.0\")", raw.Version)
	}
	if !rawJSONIsNull(raw.Truncation) {
		return nil, fmt.Errorf("unsupported truncation configuration (want null)")
	}
	if !rawJSONIsNull(raw.Padding) {
		return nil, fmt.Errorf("unsupported padding configuration (want null)")
	}

	// Normalizer: official file uses NFC. Reject Sequence/other normalizers
	// rather than silently skipping them.
	var normCfg rawNormalizer
	if rawJSONIsNull(raw.Normalizer) {
		return nil, fmt.Errorf("normalizer is required and must be {\"type\":\"NFC\"}")
	}
	if err := json.Unmarshal(raw.Normalizer, &normCfg); err != nil {
		return nil, fmt.Errorf("parse normalizer: %w", err)
	}
	if normCfg.Type != "NFC" {
		return nil, fmt.Errorf("unsupported normalizer type %q (only NFC is supported)", normCfg.Type)
	}

	reStr, err := parsePreTokenizer(raw.PreTokenizer)
	if err != nil {
		return nil, err
	}
	if err := validatePostProcessor(raw.PostProcess); err != nil {
		return nil, err
	}
	if err := validateDecoder(raw.Decoder); err != nil {
		return nil, err
	}
	re, err := regexp2.Compile(reStr, regexp2.None)
	if err != nil {
		return nil, fmt.Errorf("compile pre-tokenizer regex: %w", err)
	}

	var bpe rawBPE
	if rawJSONIsNull(raw.Model) {
		return nil, fmt.Errorf("model is required")
	}
	if err := json.Unmarshal(raw.Model, &bpe); err != nil {
		return nil, fmt.Errorf("parse model: %w", err)
	}
	if bpe.Type != "BPE" {
		return nil, fmt.Errorf("unsupported model type %q (only BPE is supported)", bpe.Type)
	}
	if bpe.Dropout != nil && *bpe.Dropout != 0 {
		return nil, fmt.Errorf("unsupported BPE dropout %v", *bpe.Dropout)
	}
	if bpe.UnkToken != nil {
		return nil, fmt.Errorf("unsupported BPE unk_token %q", *bpe.UnkToken)
	}
	if bpe.ContinuingSubwordPrefix != "" {
		return nil, fmt.Errorf("unsupported BPE continuing_subword_prefix %q", bpe.ContinuingSubwordPrefix)
	}
	if bpe.EndOfWordSuffix != "" {
		return nil, fmt.Errorf("unsupported BPE end_of_word_suffix %q", bpe.EndOfWordSuffix)
	}
	if bpe.FuseUnk {
		return nil, fmt.Errorf("unsupported BPE fuse_unk=true")
	}
	if bpe.ByteFallback {
		return nil, fmt.Errorf("unsupported BPE byte_fallback=true")
	}
	if bpe.IgnoreMerges {
		return nil, fmt.Errorf("unsupported BPE ignore_merges=true")
	}
	if len(bpe.Vocab) == 0 {
		return nil, fmt.Errorf("BPE vocab is empty")
	}

	idToTok := make(map[int]string, len(bpe.Vocab)+len(raw.AddedTokens))
	for tok, id := range bpe.Vocab {
		if id < 0 {
			return nil, fmt.Errorf("vocab token %q has negative id %d", tok, id)
		}
		if _, dup := idToTok[id]; dup {
			return nil, fmt.Errorf("duplicate vocab id %d", id)
		}
		if tok == "" {
			return nil, fmt.Errorf("vocab contains empty token")
		}
		idToTok[id] = tok
	}

	merges := make(map[[2]string]int, len(bpe.Merges))
	for i, rm := range bpe.Merges {
		var pair []string
		if err := json.Unmarshal(rm, &pair); err == nil {
			if len(pair) != 2 {
				return nil, fmt.Errorf("merge %d must have exactly two elements", i)
			}
		} else {
			// tokenizers <=0.20 legacy format: "a b".
			var s string
			if err2 := json.Unmarshal(rm, &s); err2 != nil {
				return nil, fmt.Errorf("merge %d has unsupported encoding", i)
			}
			parts := strings.SplitN(s, " ", 2)
			if len(parts) != 2 {
				return nil, fmt.Errorf("legacy merge %d must contain one space", i)
			}
			pair = parts
		}
		key := [2]string{pair[0], pair[1]}
		if _, exists := merges[key]; !exists {
			merges[key] = i
		}
	}

	t := &Tokenizer{
		vocab:        bpe.Vocab,
		idToTok:      idToTok,
		merges:       merges,
		addedTrie:    newTrie(),
		addedByID:    make(map[int]rawAddedToken),
		addedContent: make(map[string]int, len(raw.AddedTokens)),
		specialByID:  make(map[int]bool),
		re:           re,
		normalize:    true,
		byteEnc:      bytesToUnicode(),
		byteDec:      make(map[rune]byte, 256),
	}
	for b := 0; b < 256; b++ {
		t.byteDec[t.byteEnc[b]] = byte(b)
	}
	seenAddedContent := make(map[string]int, len(raw.AddedTokens))
	for i, a := range raw.AddedTokens {
		if a.Content == "" {
			return nil, fmt.Errorf("added token %d has empty content", i)
		}
		if a.ID < 0 {
			return nil, fmt.Errorf("added token %q has negative id %d", a.Content, a.ID)
		}
		if a.SingleWord || a.LStrip || a.RStrip || a.Normalized {
			return nil, fmt.Errorf("unsupported added token flags for %q: single_word=%v lstrip=%v rstrip=%v normalized=%v",
				a.Content, a.SingleWord, a.LStrip, a.RStrip, a.Normalized)
		}
		if _, dup := idToTok[a.ID]; dup {
			return nil, fmt.Errorf("added token %q id %d collides with existing token", a.Content, a.ID)
		}
		if prev, dup := seenAddedContent[a.Content]; dup {
			return nil, fmt.Errorf("duplicate added token content %q (ids %d and %d)", a.Content, prev, a.ID)
		}
		seenAddedContent[a.Content] = a.ID
		idToTok[a.ID] = a.Content
		t.addedByID[a.ID] = a
		t.addedContent[a.Content] = a.ID
		t.specialByID[a.ID] = a.Special
		t.addedTrie.insert(a.Content, a.ID)
	}
	return t, nil
}

func rawJSONIsNull(raw json.RawMessage) bool {
	if len(raw) == 0 {
		return true
	}
	return bytes.Equal(bytes.TrimSpace(raw), []byte("null"))
}

func parsePreTokenizer(raw json.RawMessage) (string, error) {
	if rawJSONIsNull(raw) {
		return "", fmt.Errorf("pre_tokenizer is required")
	}
	var root rawPreTokenizer
	if err := json.Unmarshal(raw, &root); err != nil {
		return "", fmt.Errorf("parse pre_tokenizer: %w", err)
	}
	var parts []rawPreTokenizer
	if root.Type == "Sequence" {
		parts = root.PreTokenizers
	} else {
		parts = []rawPreTokenizer{root}
	}
	var reStr string
	var splitSeen, byteSeen bool
	for _, p := range parts {
		switch p.Type {
		case "Split":
			if splitSeen {
				return "", fmt.Errorf("pre_tokenizer has multiple Split components")
			}
			splitSeen = true
			if p.Pattern == nil || p.Pattern.Regex == "" {
				return "", fmt.Errorf("split pre_tokenizer is missing pattern.Regex")
			}
			if p.Behavior != "Isolated" {
				return "", fmt.Errorf("unsupported Split behavior %q (want Isolated)", p.Behavior)
			}
			if p.Invert {
				return "", fmt.Errorf("unsupported Split invert=true")
			}
			reStr = p.Pattern.Regex
		case "ByteLevel":
			if byteSeen {
				return "", fmt.Errorf("pre_tokenizer has multiple ByteLevel components")
			}
			byteSeen = true
			if p.AddPrefixSpace {
				return "", fmt.Errorf("unsupported ByteLevel pre_tokenizer add_prefix_space=true")
			}
			if p.UseRegex {
				return "", fmt.Errorf("unsupported ByteLevel pre_tokenizer use_regex=true")
			}
		default:
			return "", fmt.Errorf("unsupported pre_tokenizer component %q", p.Type)
		}
	}
	if !splitSeen || !byteSeen {
		return "", fmt.Errorf("pre_tokenizer must contain Split and ByteLevel components")
	}
	return reStr, nil
}

func validatePostProcessor(raw json.RawMessage) error {
	if rawJSONIsNull(raw) {
		return fmt.Errorf("post_processor is required")
	}
	var p rawPostProcessor
	if err := json.Unmarshal(raw, &p); err != nil {
		return fmt.Errorf("parse post_processor: %w", err)
	}
	if p.Type != "ByteLevel" {
		return fmt.Errorf("unsupported post_processor type %q (only ByteLevel is supported)", p.Type)
	}
	if p.AddPrefixSpace {
		return fmt.Errorf("unsupported post_processor add_prefix_space=true")
	}
	if p.UseRegex {
		return fmt.Errorf("unsupported post_processor use_regex=true")
	}
	return nil
}

func validateDecoder(raw json.RawMessage) error {
	if rawJSONIsNull(raw) {
		return fmt.Errorf("decoder is required and must be ByteLevel")
	}
	var d rawDecoder
	if err := json.Unmarshal(raw, &d); err != nil {
		return fmt.Errorf("parse decoder: %w", err)
	}
	if d.Type != "ByteLevel" {
		return fmt.Errorf("unsupported decoder type %q (only ByteLevel is supported)", d.Type)
	}
	return nil
}

func bytesToUnicode() [256]rune {
	inBS := make([]bool, 256)
	var bs []int
	for b := int('!'); b <= int('~'); b++ {
		bs = append(bs, b)
		inBS[b] = true
	}
	for b := 0xA1; b <= 0xAC; b++ {
		bs = append(bs, b)
		inBS[b] = true
	}
	for b := 0xAE; b <= 0xFF; b++ {
		bs = append(bs, b)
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

func isLegacyStarterMark(r rune) bool {
	switch r {
	case 0x07FD, 0x0899, 0x089A, 0x089B, 0x08CF, 0x08D0, 0x08D1, 0x08D2,
		0x08D3, 0x0C3C, 0x0D3B, 0x0D3C, 0x0EBA, 0x1715, 0x1ABF, 0x1AC0,
		0x1AC3, 0x1AC4, 0x1ACA, 0x1DF7, 0x1DF8, 0x1DF9, 0x1DFA, 0xA82C,
		0x10F46, 0x10F47, 0x10F4B, 0x10F4D, 0x10F4E, 0x10F4F, 0x10F50,
		0x10F83, 0x10F85, 0x11070, 0x1133B, 0x11839, 0x1183A, 0x1193D,
		0x1193E, 0x11943, 0x119E0, 0x11A34, 0x11A47, 0x11A99, 0x11D42,
		0x11D44, 0x11D45, 0x11D97, 0x16FF0, 0x16FF1:
		return true
	}
	return false
}

// tokenizersNFC matches the NFC normalization of HuggingFace tokenizers
// 0.22.2 (unicode-normalization tables), which differs from x/text/unicode/norm
// on the legacy combining marks above and on the Dives Akuru composition.
// Verified against tokenizer_golden.json normalized/cases fields.
func tokenizersNFC(s string) string {
	var b strings.Builder
	b.Grow(len(s))
	segStart := 0
	var prev rune
	for i, r := range s {
		if isLegacyStarterMark(r) {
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

// Normalize applies the configured normalizer (NFC) to text.
func (t *Tokenizer) Normalize(text string) (string, error) {
	if !utf8.ValidString(text) {
		return "", ErrInvalidUTF8
	}
	if !t.normalize {
		return text, nil
	}
	return tokenizersNFC(text), nil
}

type addedSegment struct {
	seg  string
	id   int
	isID bool
}

func (t *Tokenizer) splitAdded(text string) []addedSegment {
	var out []addedSegment
	start := 0
	for i := 0; i < len(text); {
		if n, id := t.addedTrie.longest(text, i); n > 0 {
			if i > start {
				out = append(out, addedSegment{seg: text[start:i]})
			}
			out = append(out, addedSegment{seg: text[i : i+n], id: id, isID: true})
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
		out = append(out, addedSegment{seg: text[start:]})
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
	t.reMu.Lock()
	defer t.reMu.Unlock()
	m, err := t.re.FindRunesMatch(runes)
	if err != nil {
		// The regexp came from tokenizer.json and was compiled/validated at load;
		// match errors only occur for runtime cancellation/timeouts which are not
		// enabled here.
		panic(fmt.Sprintf("tokenizer: regexp match error: %v", err))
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
			panic(fmt.Sprintf("tokenizer: regexp match error: %v", err))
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

func (t *Tokenizer) bpeWord(s string) ([]int, error) {
	symbols := t.byteLevelEncode(s)
	if len(symbols) == 0 {
		return nil, nil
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
			return nil, fmt.Errorf("tokenizer: BPE symbol %q is not in vocab", sym)
		}
		out = append(out, id)
	}
	return out, nil
}

// Encode tokenizes text to token IDs using the JSON pipeline: added-token
// splitting (longest match), NFC normalization on non-added segments, the
// Split regex and byte-level BPE. Invalid UTF-8 is rejected.
func (t *Tokenizer) Encode(text string) ([]int, error) {
	if !utf8.ValidString(text) {
		return nil, ErrInvalidUTF8
	}
	ids := make([]int, 0, len(text)/4)
	for _, part := range t.splitAdded(text) {
		if part.isID {
			ids = append(ids, part.id)
			continue
		}
		seg := part.seg
		if t.normalize {
			seg = tokenizersNFC(seg)
		}
		for _, piece := range t.splitRegex(seg) {
			wordIDs, err := t.bpeWord(piece)
			if err != nil {
				return nil, err
			}
			ids = append(ids, wordIDs...)
		}
	}
	return ids, nil
}

// TokenID returns the ID for a literal vocab/added token.
func (t *Tokenizer) TokenID(content string) (int, bool) {
	if id, ok := t.addedContent[content]; ok {
		return id, true
	}
	id, ok := t.vocab[content]
	return id, ok
}

// Token returns the token piece for an ID (raw vocab symbol or added-token
// content) and whether the ID exists.
func (t *Tokenizer) Token(id int) (string, bool) {
	s, ok := t.idToTok[id]
	return s, ok
}

// IsSpecial reports whether id is an added token marked special=true.
func (t *Tokenizer) IsSpecial(id int) bool {
	return t.specialByID[id]
}

// AddedTokenCount returns the number of added_tokens entries.
func (t *Tokenizer) AddedTokenCount() int { return len(t.addedByID) }

// VocabSize returns the base BPE vocab size (excluding added tokens).
func (t *Tokenizer) VocabSize() int { return len(t.vocab) }
