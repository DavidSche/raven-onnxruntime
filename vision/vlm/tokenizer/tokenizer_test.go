package tokenizer

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

func repoRoot(t *testing.T) string {
	t.Helper()
	wd, err := os.Getwd()
	if err != nil {
		t.Fatalf("getwd: %v", err)
	}
	dir := wd
	for {
		if _, err := os.Stat(filepath.Join(dir, "go.mod")); err == nil {
			return dir
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			t.Fatalf("go.mod not found above %s", wd)
		}
		dir = parent
	}
}

func readJSON(t *testing.T, path string, out any) {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Skipf("fixture %s unavailable: %v", path, err)
	}
	if err := json.Unmarshal(data, out); err != nil {
		t.Fatalf("parse %s: %v", path, err)
	}
}

func minimalTokenizerConfig() map[string]any {
	enc := bytesToUnicode()
	vocab := make(map[string]int, 257)
	for b := 0; b < 256; b++ {
		vocab[string(enc[b])] = b
	}
	vocab["he"] = 256
	return map[string]any{
		"version":    "1.0",
		"truncation": nil,
		"padding":    nil,
		"added_tokens": []any{
			map[string]any{
				"id": 257, "content": "<special>", "single_word": false,
				"lstrip": false, "rstrip": false, "normalized": false, "special": true,
			},
		},
		"normalizer": map[string]any{"type": "NFC"},
		"pre_tokenizer": map[string]any{
			"type": "Sequence",
			"pretokenizers": []any{
				map[string]any{
					"type":     "Split",
					"pattern":  map[string]any{"Regex": `\s+|[^\s]+`},
					"behavior": "Isolated",
					"invert":   false,
				},
				map[string]any{
					"type":             "ByteLevel",
					"add_prefix_space": false,
					"trim_offsets":     true,
					"use_regex":        false,
				},
			},
		},
		"post_processor": map[string]any{
			"type": "ByteLevel", "add_prefix_space": false,
			"trim_offsets": true, "use_regex": false,
		},
		"decoder": map[string]any{
			"type": "ByteLevel", "add_prefix_space": true,
			"trim_offsets": true, "use_regex": false,
		},
		"model": map[string]any{
			"type":                      "BPE",
			"dropout":                   nil,
			"unk_token":                 nil,
			"continuing_subword_prefix": nil,
			"end_of_word_suffix":        nil,
			"fuse_unk":                  false,
			"byte_fallback":             false,
			"ignore_merges":             false,
			"vocab":                     vocab,
			"merges":                    [][]string{{"h", "e"}},
		},
	}
}

func marshalConfig(t *testing.T, cfg map[string]any) []byte {
	t.Helper()
	b, err := json.Marshal(cfg)
	if err != nil {
		t.Fatalf("marshal tokenizer config: %v", err)
	}
	return b
}

func TestMinimalByteLevelTokenizer(t *testing.T) {
	tok, err := LoadBytes(marshalConfig(t, minimalTokenizerConfig()))
	if err != nil {
		t.Fatalf("LoadBytes minimal: %v", err)
	}
	if tok.VocabSize() != 257 {
		t.Fatalf("VocabSize=%d want 257", tok.VocabSize())
	}
	if tok.AddedTokenCount() != 1 {
		t.Fatalf("AddedTokenCount=%d want 1", tok.AddedTokenCount())
	}
	if id, ok := tok.TokenID("he"); !ok || id != 256 {
		t.Fatalf("TokenID(he)=%d,%v", id, ok)
	}
	if id, ok := tok.TokenID("<special>"); !ok || id != 257 {
		t.Fatalf("TokenID(<special>)=%d,%v", id, ok)
	}
	if _, ok := tok.TokenID("not-there"); ok {
		t.Fatal("TokenID(not-there) unexpectedly found")
	}
	if s, ok := tok.Token(256); !ok || s != "he" {
		t.Fatalf("Token(256)=%q,%v", s, ok)
	}
	if !tok.IsSpecial(257) || tok.IsSpecial(256) {
		t.Fatal("IsSpecial mismatch")
	}

	ids, err := tok.Encode("he")
	if err != nil {
		t.Fatalf("Encode(he): %v", err)
	}
	if !reflect.DeepEqual(ids, []int{256}) {
		t.Fatalf("Encode(he)=%v want [256]", ids)
	}
	ids, err = tok.Encode("he he")
	if err != nil {
		t.Fatalf("Encode(he he): %v", err)
	}
	if !reflect.DeepEqual(ids, []int{256, 32, 256}) {
		t.Fatalf("Encode(he he)=%v want [256 32 256]", ids)
	}
	ids, err = tok.Encode("he<special>he")
	if err != nil {
		t.Fatalf("Encode(he<special>he): %v", err)
	}
	if !reflect.DeepEqual(ids, []int{256, 257, 256}) {
		t.Fatalf("Encode with added token=%v", ids)
	}
	dec, err := tok.Decode([]int{256, 32, 256}, false)
	if err != nil {
		t.Fatalf("Decode: %v", err)
	}
	if dec != "he he" {
		t.Fatalf("Decode=%q want %q", dec, "he he")
	}
	dec, err = tok.Decode([]int{256, 257, 256}, true)
	if err != nil {
		t.Fatalf("Decode skip special: %v", err)
	}
	if dec != "hehe" {
		t.Fatalf("Decode skip special=%q want %q", dec, "hehe")
	}
	dec, err = tok.Decode([]int{257}, false)
	if err != nil || dec != "<special>" {
		t.Fatalf("Decode added=%q,%v", dec, err)
	}
	if _, err := tok.Encode("\xff"); !errors.Is(err, ErrInvalidUTF8) {
		t.Fatalf("Encode invalid UTF8 err=%v", err)
	}
	if _, err := tok.Decode([]int{999}, false); err == nil || !strings.Contains(err.Error(), "unknown token id") {
		t.Fatalf("Decode unknown id err=%v", err)
	}
	if _, err := tok.Decode(nil, false); err != nil {
		t.Fatalf("Decode nil: %v", err)
	}
}

func TestLegacyStringMergesAndNFC(t *testing.T) {
	cfg := minimalTokenizerConfig()
	model := cfg["model"].(map[string]any)
	model["merges"] = []string{"h e"}
	tok, err := LoadBytes(marshalConfig(t, cfg))
	if err != nil {
		t.Fatalf("LoadBytes legacy merges: %v", err)
	}
	ids, err := tok.Encode("he")
	if err != nil || !reflect.DeepEqual(ids, []int{256}) {
		t.Fatalf("Encode legacy merges=%v,%v", ids, err)
	}
	// NFC composes e + combining acute into U+00E9 (bytes C3 A9).
	ids, err = tok.Encode("e\u0301")
	if err != nil {
		t.Fatalf("Encode NFC: %v", err)
	}
	// Byte-level for é is two symbols: Ã (byte 0xC3 => token char U+00C3) and
	// © (byte 0xA9). Neither merges, so both byte IDs are emitted.
	// In this minimal vocab IDs equal raw byte values (0xC3=195, 0xA9=169).
	if !reflect.DeepEqual(ids, []int{195, 169}) {
		t.Fatalf("Encode NFC ids=%v want [195 169]", ids)
	}
	dec, err := tok.Decode(ids, false)
	if err != nil {
		t.Fatalf("Decode NFC ids: %v", err)
	}
	if dec != "\u00e9" {
		t.Fatalf("Decode NFC=%q want é", dec)
	}
	norm, err := tok.Normalize("e\u0301")
	if err != nil || norm != "\u00e9" {
		t.Fatalf("Normalize=%q,%v", norm, err)
	}
	if _, err := tok.Normalize("\xff"); !errors.Is(err, ErrInvalidUTF8) {
		t.Fatalf("Normalize invalid UTF8 err=%v", err)
	}
}

func TestLoadRejectsUnsupportedComponents(t *testing.T) {
	cases := []struct {
		name   string
		mutate func(cfg map[string]any)
		want   string
	}{
		{"version", func(c map[string]any) { c["version"] = "2.0" }, "unsupported tokenizer version"},
		{"truncation", func(c map[string]any) { c["truncation"] = map[string]any{} }, "unsupported truncation"},
		{"padding", func(c map[string]any) { c["padding"] = map[string]any{} }, "unsupported padding"},
		{"normalizer_null", func(c map[string]any) { c["normalizer"] = nil }, "normalizer is required"},
		{"normalizer_type", func(c map[string]any) { c["normalizer"] = map[string]any{"type": "NFD"} }, "unsupported normalizer type"},
		{"pretok_type", func(c map[string]any) { c["pre_tokenizer"] = map[string]any{"type": "Whitespace"} }, "unsupported pre_tokenizer component"},
		{"pretok_behavior", func(c map[string]any) {
			p := c["pre_tokenizer"].(map[string]any)["pretokenizers"].([]any)
			p[0].(map[string]any)["behavior"] = "MergedWithNext"
		}, "unsupported Split behavior"},
		{"pretok_split_invert", func(c map[string]any) {
			p := c["pre_tokenizer"].(map[string]any)["pretokenizers"].([]any)
			p[0].(map[string]any)["invert"] = true
		}, "unsupported Split invert"},
		{"pretok_byte_prefix", func(c map[string]any) {
			p := c["pre_tokenizer"].(map[string]any)["pretokenizers"].([]any)
			p[1].(map[string]any)["add_prefix_space"] = true
		}, "unsupported ByteLevel pre_tokenizer add_prefix_space"},
		{"pretok_byte_use_regex", func(c map[string]any) {
			p := c["pre_tokenizer"].(map[string]any)["pretokenizers"].([]any)
			p[1].(map[string]any)["use_regex"] = true
		}, "unsupported ByteLevel pre_tokenizer use_regex"},
		{"postproc_null", func(c map[string]any) { c["post_processor"] = nil }, "post_processor is required"},
		{"postproc_type", func(c map[string]any) { c["post_processor"] = map[string]any{"type": "TemplateProcessing"} }, "unsupported post_processor type"},
		{"postproc_prefix", func(c map[string]any) {
			c["post_processor"].(map[string]any)["add_prefix_space"] = true
		}, "unsupported post_processor add_prefix_space"},
		{"decoder_null", func(c map[string]any) { c["decoder"] = nil }, "decoder is required"},
		{"decoder_type", func(c map[string]any) { c["decoder"] = map[string]any{"type": "WordPiece"} }, "unsupported decoder type"},
		{"model_type", func(c map[string]any) {
			c["model"].(map[string]any)["type"] = "WordPiece"
		}, "unsupported model type"},
		{"bpe_dropout", func(c map[string]any) {
			c["model"].(map[string]any)["dropout"] = 0.1
		}, "unsupported BPE dropout"},
		{"bpe_unk", func(c map[string]any) {
			c["model"].(map[string]any)["unk_token"] = "<unk>"
		}, "unsupported BPE unk_token"},
		{"bpe_continue_prefix", func(c map[string]any) {
			c["model"].(map[string]any)["continuing_subword_prefix"] = "##"
		}, "unsupported BPE continuing_subword_prefix"},
		{"bpe_end_suffix", func(c map[string]any) {
			c["model"].(map[string]any)["end_of_word_suffix"] = "</w>"
		}, "unsupported BPE end_of_word_suffix"},
		{"bpe_fuse_unk", func(c map[string]any) {
			c["model"].(map[string]any)["fuse_unk"] = true
		}, "unsupported BPE fuse_unk"},
		{"bpe_byte_fallback", func(c map[string]any) {
			c["model"].(map[string]any)["byte_fallback"] = true
		}, "unsupported BPE byte_fallback"},
		{"bpe_ignore_merges", func(c map[string]any) {
			c["model"].(map[string]any)["ignore_merges"] = true
		}, "unsupported BPE ignore_merges"},
		{"bad_merge", func(c map[string]any) {
			c["model"].(map[string]any)["merges"] = [][]string{{"h"}}
		}, "must have exactly two elements"},
		{"added_flags", func(c map[string]any) {
			a := c["added_tokens"].([]any)[0].(map[string]any)
			a["lstrip"] = true
		}, "unsupported added token flags"},
		{"added_dup_content", func(c map[string]any) {
			a := c["added_tokens"].([]any)
			a = append(a, map[string]any{"id": 258, "content": "<special>", "special": false})
			c["added_tokens"] = a
		}, "duplicate added token content"},
		{"added_id_collision", func(c map[string]any) {
			c["added_tokens"].([]any)[0].(map[string]any)["id"] = 256
		}, "collides with existing token"},
		{"added_negative", func(c map[string]any) {
			c["added_tokens"].([]any)[0].(map[string]any)["id"] = -1
		}, "negative id"},
		{"bad_json", func(c map[string]any) { c["version"] = 1 }, "parse tokenizer.json"},
	}
	for _, tc := range cases {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			cfg := minimalTokenizerConfig()
			tc.mutate(cfg)
			_, err := LoadBytes(marshalConfig(t, cfg))
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("err=%v want substring %q", err, tc.want)
			}
		})
	}
	_, err := LoadBytes([]byte("{not json"))
	if err == nil || !strings.Contains(err.Error(), "parse tokenizer.json") {
		t.Fatalf("malformed JSON err=%v", err)
	}
}

func TestDecodeLossyUTF8MatchesRustTokenizers(t *testing.T) {
	tok, err := LoadBytes(marshalConfig(t, minimalTokenizerConfig()))
	if err != nil {
		t.Fatalf("LoadBytes: %v", err)
	}
	// Find the single-byte tokens for 0xC3 and 0xA9 (é).
	enc := bytesToUnicode()
	c3, ok := tok.TokenID(string(enc[0xC3]))
	if !ok {
		t.Fatal("missing byte token 0xC3")
	}
	a9, ok := tok.TokenID(string(enc[0xA9]))
	if !ok {
		t.Fatal("missing byte token 0xA9")
	}
	cases := []struct {
		ids  []int
		want string
	}{
		{[]int{c3}, "\ufffd"},
		{[]int{a9}, "\ufffd"},
		{[]int{c3, c3}, "\ufffd\ufffd"},
		{[]int{c3, a9}, "é"},
		{[]int{c3, a9, c3}, "é\ufffd"},
		{[]int{c3, c3, a9}, "\ufffdé"},
		{[]int{c3, c3, c3}, "\ufffd\ufffd\ufffd"},
		{[]int{c3, c3, a9, c3}, "\ufffdé\ufffd"},
	}
	for _, tc := range cases {
		got, err := tok.Decode(tc.ids, false)
		if err != nil {
			t.Fatalf("Decode(%v): %v", tc.ids, err)
		}
		if got != tc.want {
			t.Fatalf("Decode(%v)=%q want %q", tc.ids, got, tc.want)
		}
	}
}

func TestExpandImageTokens(t *testing.T) {
	const imgID = 151655
	exp, err := ExpandImageTokens([]int{0, imgID, 1, imgID, 2}, imgID, []int{2, 3})
	if err != nil {
		t.Fatalf("Expand: %v", err)
	}
	wantIDs := []int{0, imgID, imgID, 1, imgID, imgID, imgID, 2}
	if !reflect.DeepEqual(exp.InputIDs, wantIDs) {
		t.Fatalf("InputIDs=%v want %v", exp.InputIDs, wantIDs)
	}
	wantTypes := []int{0, 1, 1, 0, 1, 1, 1, 0}
	if !reflect.DeepEqual(exp.MMTokenTypeIDs, wantTypes) {
		t.Fatalf("MMTokenTypeIDs=%v want %v", exp.MMTokenTypeIDs, wantTypes)
	}
	wantSpans := []ImageSpan{{Start: 1, End: 3, ImageIndex: 0}, {Start: 4, End: 7, ImageIndex: 1}}
	if !reflect.DeepEqual(exp.ImageSpans, wantSpans) {
		t.Fatalf("ImageSpans=%+v want %+v", exp.ImageSpans, wantSpans)
	}
	if exp.PromptTokens != 8 || exp.ImageTokens != 5 || exp.TextPromptTokens != 3 {
		t.Fatalf("counts prompt=%d image=%d text=%d", exp.PromptTokens, exp.ImageTokens, exp.TextPromptTokens)
	}

	// No placeholders, no counts.
	exp, err = ExpandImageTokens([]int{5, 6}, imgID, nil)
	if err != nil || len(exp.ImageSpans) != 0 || exp.ImageTokens != 0 || exp.TextPromptTokens != 2 {
		t.Fatalf("no-image expand=%+v,%v", exp, err)
	}
	// Empty prompt, empty counts.
	exp, err = ExpandImageTokens(nil, imgID, nil)
	if err != nil || len(exp.InputIDs) != 0 || len(exp.MMTokenTypeIDs) != 0 {
		t.Fatalf("empty expand=%+v,%v", exp, err)
	}
	// Input may reuse the caller's backing array only through copies; ensure
	// original placeholder is not mutated.
	orig := []int{1, imgID, 2}
	_, err = ExpandImageTokens(orig, imgID, []int{2})
	if err != nil {
		t.Fatalf("expand reuse: %v", err)
	}
	if !reflect.DeepEqual(orig, []int{1, imgID, 2}) {
		t.Fatalf("caller input mutated: %v", orig)
	}

	errCases := []struct {
		name   string
		ids    []int
		imgID  int
		counts []int
		want   string
	}{
		{"bad_img_id", []int{1}, -1, nil, "invalid image token id"},
		{"empty_with_counts", nil, imgID, []int{1}, "for an empty prompt"},
		{"negative_id", []int{-3}, imgID, nil, "invalid negative token id"},
		{"occ_mismatch", []int{1, imgID}, imgID, []int{2, 3}, "got 2 image token counts"},
		{"occ_mismatch_zero", []int{1, imgID}, imgID, nil, "got 0 image token counts"},
		{"nonpositive_zero", []int{imgID}, imgID, []int{0}, "non-positive token count 0"},
		{"nonpositive_neg", []int{imgID, imgID}, imgID, []int{2, -1}, "image 1 has non-positive token count -1"},
	}
	for _, tc := range errCases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := ExpandImageTokens(tc.ids, tc.imgID, tc.counts)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("err=%v want substring %q", err, tc.want)
			}
		})
	}
}

type tokenizerGolden struct {
	VocabSize         int `json:"vocab_size"`
	AddedTokenCount   int `json:"added_token_count"`
	SpecialAddedCount int `json:"special_added_count"`
	AddedTokens       []struct {
		ID      int      `json:"id"`
		Content string   `json:"content"`
		Special bool     `json:"special"`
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

func artifactTokenizerPath(t *testing.T) (string, string) {
	t.Helper()
	root := repoRoot(t)
	modelDir := os.Getenv("RAVEN_VLM_MODEL_DIR")
	if modelDir == "" {
		modelDir = filepath.Join(root, "models", "vlm", "wevisone-vl-2b-onnx")
	} else if !filepath.IsAbs(modelDir) {
		candidate := filepath.Join(root, modelDir)
		if _, err := os.Stat(candidate); err == nil {
			modelDir = candidate
		}
	}
	return filepath.Join(modelDir, "tokenizer.json"), root
}

func loadArtifactTokenizer(t *testing.T) (*Tokenizer, string) {
	t.Helper()
	path, root := artifactTokenizerPath(t)
	tok, err := Load(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			t.Skipf("artifact tokenizer unavailable (set RAVEN_VLM_MODEL_DIR): %v", err)
		}
		t.Fatalf("Load(%s): %v", path, err)
	}
	return tok, root
}

func fileSHA256Hex(t *testing.T, path string) string {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read %s: %v", path, err)
	}
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

func TestTokenizerGolden(t *testing.T) {
	tok, root := loadArtifactTokenizer(t)
	artifactPath, _ := artifactTokenizerPath(t)
	const (
		artifactSHA = "3bb172429b952469b51c64783f52fa01c26d1b30f1f31a4693e385a43f9cfc5e"
		goldenSHA   = "b3bfb305b8867bf39f0cab18ce0e6e55e18182b4cc021aaebd231fb546d57cb3"
	)
	if got := fileSHA256Hex(t, artifactPath); got != artifactSHA {
		t.Fatalf("tokenizer.json sha256=%s want %s", got, artifactSHA)
	}
	goldenPath := filepath.Join(root, "tools", "vlm_m0", "fixtures", "tokenizer_golden.json")
	if got := fileSHA256Hex(t, goldenPath); got != goldenSHA {
		t.Fatalf("tokenizer_golden.json sha256=%s want %s", got, goldenSHA)
	}
	var golden tokenizerGolden
	readJSON(t, goldenPath, &golden)
	if tok.VocabSize() != golden.VocabSize {
		t.Fatalf("VocabSize=%d want %d", tok.VocabSize(), golden.VocabSize)
	}
	if tok.AddedTokenCount() != golden.AddedTokenCount {
		t.Fatalf("AddedTokenCount=%d want %d", tok.AddedTokenCount(), golden.AddedTokenCount)
	}
	specialCount := 0
	for _, a := range golden.AddedTokens {
		if tok.IsSpecial(a.ID) {
			specialCount++
		}
	}
	if specialCount != golden.SpecialAddedCount {
		t.Fatalf("special count=%d want %d", specialCount, golden.SpecialAddedCount)
	}

	for _, a := range golden.AddedTokens {
		id, ok := tok.TokenID(a.Content)
		if !ok || id != a.ID {
			t.Fatalf("TokenID(%q)=%d,%v want %d", a.Content, id, ok, a.ID)
		}
		gotTok, ok := tok.Token(a.ID)
		if !ok || gotTok != a.Content {
			t.Fatalf("Token(%d)=%q,%v want %q", a.ID, gotTok, ok, a.Content)
		}
		ids, err := tok.Encode(a.Content)
		if err != nil {
			t.Fatalf("Encode added %q: %v", a.Content, err)
		}
		wantIDs := a.IDs
		if len(wantIDs) == 0 {
			wantIDs = []int{a.ID}
		}
		if !reflect.DeepEqual(ids, wantIDs) {
			t.Fatalf("Encode added %q=%v want %v", a.Content, ids, wantIDs)
		}
		if tok.IsSpecial(a.ID) != a.Special {
			t.Fatalf("IsSpecial(%d)=%v want %v", a.ID, tok.IsSpecial(a.ID), a.Special)
		}
		dec, err := tok.Decode([]int{a.ID}, false)
		if err != nil || dec != a.Content {
			t.Fatalf("Decode added %q=%q,%v", a.Content, dec, err)
		}
		decSkip, err := tok.Decode([]int{a.ID}, true)
		if err != nil {
			t.Fatalf("Decode skip added %q: %v", a.Content, err)
		}
		wantSkip := a.Content
		if a.Special {
			wantSkip = ""
		}
		if decSkip != wantSkip {
			t.Fatalf("Decode skip added %q=%q want %q", a.Content, decSkip, wantSkip)
		}
	}

	for i, tc := range golden.Cases {
		norm, err := tok.Normalize(tc.Text)
		if err != nil {
			t.Fatalf("case %d Normalize: %v", i, err)
		}
		if norm != tc.Normalized {
			t.Fatalf("case %d text=%q normalized=%q want %q", i, tc.Text, norm, tc.Normalized)
		}
		ids, err := tok.Encode(tc.Text)
		if err != nil {
			t.Fatalf("case %d Encode: %v", i, err)
		}
		if !reflect.DeepEqual(ids, tc.IDs) {
			t.Fatalf("case %d text=%q ids=%v want %v", i, tc.Text, ids, tc.IDs)
		}
		if len(tc.Tokens) > 0 {
			gotTokens := make([]string, len(ids))
			for j, id := range ids {
				s, ok := tok.Token(id)
				if !ok {
					t.Fatalf("case %d unknown id %d", i, id)
				}
				gotTokens[j] = s
			}
			if !reflect.DeepEqual(gotTokens, tc.Tokens) {
				t.Fatalf("case %d text=%q tokens=%v want %v", i, tc.Text, gotTokens, tc.Tokens)
			}
		}
		dec, err := tok.Decode(ids, false)
		if err != nil {
			t.Fatalf("case %d Decode: %v", i, err)
		}
		if dec != tc.Decoded {
			t.Fatalf("case %d text=%q decoded=%q want %q", i, tc.Text, dec, tc.Decoded)
		}
	}
}

func TestTokenizerFuzzParity(t *testing.T) {
	tok, root := loadArtifactTokenizer(t)
	fuzzPath := os.Getenv("RAVEN_VLM_TOKENIZER_FUZZ")
	if fuzzPath == "" {
		fuzzPath = filepath.Join(filepath.Dir(root), "_vlm_m0", "output", "tokenizer_fuzz.json")
	}
	var fuzz struct {
		Seed  int64 `json:"seed"`
		Count int   `json:"count"`
		Cases []struct {
			Text string `json:"text"`
			IDs  []int  `json:"ids"`
		} `json:"cases"`
	}
	readJSON(t, fuzzPath, &fuzz)
	if len(fuzz.Cases) == 0 {
		t.Fatal("fuzz fixture has no cases")
	}
	mismatches := 0
	for i, tc := range fuzz.Cases {
		ids, err := tok.Encode(tc.Text)
		if err != nil {
			t.Fatalf("fuzz case %d Encode(%q): %v", i, tc.Text, err)
		}
		if !reflect.DeepEqual(ids, tc.IDs) {
			mismatches++
			if mismatches <= 5 {
				t.Errorf("fuzz case %d text=%q ids=%v want %v", i, tc.Text, ids, tc.IDs)
			}
		}
	}
	if mismatches != 0 {
		t.Fatalf("fuzz mismatches=%d / %d", mismatches, len(fuzz.Cases))
	}
	t.Logf("fuzz parity: %d cases (seed=%d) all match", len(fuzz.Cases), fuzz.Seed)
}

func TestCommittedFixtureGolden(t *testing.T) {
	testdata := filepath.Join("testdata")
	tok, err := Load(filepath.Join(testdata, "tokenizer.json"))
	if err != nil {
		t.Fatalf("Load committed fixture: %v", err)
	}
	var golden struct {
		SchemaVersion     int    `json:"schema_version"`
		FixtureVersion    string `json:"fixture_version"`
		VocabSize         int    `json:"vocab_size"`
		AddedTokenCount   int    `json:"added_token_count"`
		SpecialAddedCount int    `json:"special_added_count"`
		AddedTokens       []struct {
			ID      int    `json:"id"`
			Content string `json:"content"`
			Special bool   `json:"special"`
		} `json:"added_tokens"`
		Cases []struct {
			Text       string   `json:"text"`
			Normalized string   `json:"normalized"`
			IDs        []int    `json:"ids"`
			Tokens     []string `json:"tokens"`
			Decoded    string   `json:"decoded"`
		} `json:"cases"`
		DecodeCases []struct {
			IDs               []int  `json:"ids"`
			SkipSpecialTokens bool   `json:"skip_special_tokens"`
			Decoded           string `json:"decoded"`
		} `json:"decode_cases"`
	}
	readJSON(t, filepath.Join(testdata, "golden.json"), &golden)
	if golden.SchemaVersion != 1 || golden.FixtureVersion != "vlm-m2-tokenizer-fixture-v1" {
		t.Fatalf("fixture header=%d,%q", golden.SchemaVersion, golden.FixtureVersion)
	}
	if tok.VocabSize() != golden.VocabSize || tok.AddedTokenCount() != golden.AddedTokenCount {
		t.Fatalf("sizes vocab=%d/%d added=%d/%d", tok.VocabSize(), golden.VocabSize, tok.AddedTokenCount(), golden.AddedTokenCount)
	}
	specialCount := 0
	for _, a := range golden.AddedTokens {
		if tok.IsSpecial(a.ID) {
			specialCount++
		}
		id, ok := tok.TokenID(a.Content)
		if !ok || id != a.ID {
			t.Fatalf("added %q id=%d,%v want %d", a.Content, id, ok, a.ID)
		}
		if tok.IsSpecial(a.ID) != a.Special {
			t.Fatalf("added %q IsSpecial=%v want %v", a.Content, tok.IsSpecial(a.ID), a.Special)
		}
	}
	if specialCount != golden.SpecialAddedCount {
		t.Fatalf("special count=%d want %d", specialCount, golden.SpecialAddedCount)
	}
	for i, tc := range golden.Cases {
		norm, err := tok.Normalize(tc.Text)
		if err != nil {
			t.Fatalf("fixture case %d Normalize(%q): %v", i, tc.Text, err)
		}
		if norm != tc.Normalized {
			t.Fatalf("fixture case %d normalized=%q want %q", i, norm, tc.Normalized)
		}
		ids, err := tok.Encode(tc.Text)
		if err != nil {
			t.Fatalf("fixture case %d Encode(%q): %v", i, tc.Text, err)
		}
		if !reflect.DeepEqual(ids, tc.IDs) {
			t.Fatalf("fixture case %d text=%q ids=%v want %v", i, tc.Text, ids, tc.IDs)
		}
		tokens := make([]string, len(ids))
		for j, id := range ids {
			s, ok := tok.Token(id)
			if !ok {
				t.Fatalf("fixture case %d unknown id %d", i, id)
			}
			tokens[j] = s
		}
		if !reflect.DeepEqual(tokens, tc.Tokens) {
			t.Fatalf("fixture case %d text=%q tokens=%v want %v", i, tc.Text, tokens, tc.Tokens)
		}
		dec, err := tok.Decode(ids, false)
		if err != nil {
			t.Fatalf("fixture case %d Decode: %v", i, err)
		}
		if dec != tc.Decoded {
			t.Fatalf("fixture case %d text=%q decoded=%q want %q", i, tc.Text, dec, tc.Decoded)
		}
	}
	for i, tc := range golden.DecodeCases {
		dec, err := tok.Decode(tc.IDs, tc.SkipSpecialTokens)
		if err != nil {
			t.Fatalf("fixture decode case %d Decode(%v): %v", i, tc.IDs, err)
		}
		if dec != tc.Decoded {
			t.Fatalf("fixture decode case %d ids=%v skip=%v decoded=%q want %q", i, tc.IDs, tc.SkipSpecialTokens, dec, tc.Decoded)
		}
	}
}

func TestCoordinateTokensAndSpecialTokens(t *testing.T) {
	tok, _ := loadArtifactTokenizer(t)
	if id, ok := tok.TokenID("<OBJ>"); !ok || id != 152678 {
		t.Fatalf("TokenID(<OBJ>)=%d,%v want 152678", id, ok)
	}
	if tok.IsSpecial(152678) {
		t.Fatal("<OBJ> must not be marked special")
	}
	if id, ok := tok.TokenID("<|im_end|>"); !ok || id != 151645 || !tok.IsSpecial(id) {
		t.Fatalf("TokenID(<|im_end|>)=%d,%v special=%v", id, ok, tok.IsSpecial(id))
	}
	for n := 0; n <= 1000; n += 100 {
		content := fmt.Sprintf("<%d>", n)
		id, ok := tok.TokenID(content)
		if !ok || id != 151669+n {
			t.Fatalf("TokenID(%s)=%d,%v want %d", content, id, ok, 151669+n)
		}
		ids, err := tok.Encode(content)
		if err != nil || !reflect.DeepEqual(ids, []int{151669 + n}) {
			t.Fatalf("Encode(%s)=%v,%v", content, ids, err)
		}
	}
	// Special token skipping and literal added token preservation.
	dec, err := tok.Decode([]int{151645, 152678, 152670, 151669, 151653}, true)
	if err != nil {
		t.Fatalf("Decode mixed: %v", err)
	}
	if dec != "<OBJ><ref><0>" {
		t.Fatalf("Decode mixed=%q", dec)
	}
	// Decode of coordinated byte sequence spanning tokens (é = C3 A9).
	dec, err = tok.Decode([]int{127, 102}, false)
	if err != nil || dec != "é" {
		t.Fatalf("Decode [127,102]=%q,%v", dec, err)
	}
}
