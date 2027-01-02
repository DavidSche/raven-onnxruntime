package parity

import (
	"encoding/json"
	"fmt"
	"path/filepath"
	"reflect"

	"github.com/DavidSche/raven-onnxruntime/vision/vlm/tokenizer"
)

type realTokenizerGolden struct {
	SourceTokenizer   string            `json:"source_tokenizer"`
	TokenizerVersion  string            `json:"tokenizer_version"`
	ModelType         string            `json:"model_type"`
	VocabSize         int               `json:"vocab_size"`
	BaseVocabMaxID    int               `json:"base_vocab_max_id"`
	AddedTokenCount   int               `json:"added_token_count"`
	SpecialAddedCount int               `json:"special_added_count"`
	AddedFailures     []json.RawMessage `json:"added_failures"`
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

type tokenizerFuzzFixture struct {
	Seed  int64 `json:"seed"`
	Count int   `json:"count"`
	Cases []struct {
		Text string `json:"text"`
		IDs  []int  `json:"ids"`
	} `json:"cases"`
}

// EvaluateRealTokenizer checks the full tokenizer golden fixture (all 1036
// added tokens plus 69 encode/normalize/decode cases) and the 1500-case fuzz
// corpus against the real WeVisOne-VL-2B tokenizer artifact.
func EvaluateRealTokenizer(repoRoot, tokenizerPath string) (TokenizerCheck, error) {
	var out TokenizerCheck
	goldenRaw, err := readLimitedFile(filepath.Join(repoRoot, filepath.FromSlash(tokenizerGoldenRel)), maxInputFileBytes)
	if err != nil {
		return out, fmt.Errorf("read golden fixture: %w", err)
	}
	var golden realTokenizerGolden
	if err := json.Unmarshal(goldenRaw, &golden); err != nil {
		return out, fmt.Errorf("parse golden fixture: %w", err)
	}
	if golden.TokenizerVersion != "1.0" || golden.ModelType != "BPE" {
		return out, fmt.Errorf("golden header tokenizer_version=%q model_type=%q", golden.TokenizerVersion, golden.ModelType)
	}
	if golden.VocabSize <= 0 || golden.BaseVocabMaxID <= 0 || golden.AddedTokenCount <= 0 || golden.SpecialAddedCount < 0 {
		return out, fmt.Errorf("golden header has invalid counts")
	}
	if len(golden.AddedFailures) != 0 {
		return out, fmt.Errorf("golden added_failures=%d want 0", len(golden.AddedFailures))
	}
	if len(golden.AddedTokens) != golden.AddedTokenCount {
		return out, fmt.Errorf("golden added_tokens=%d want added_token_count=%d", len(golden.AddedTokens), golden.AddedTokenCount)
	}
	if len(golden.Cases) == 0 {
		return out, fmt.Errorf("golden fixture has no cases")
	}

	fuzzRaw, err := readLimitedFile(filepath.Join(repoRoot, filepath.FromSlash(tokenizerFuzzRel)), maxInputFileBytes)
	if err != nil {
		return out, fmt.Errorf("read fuzz fixture: %w", err)
	}
	var fuzz tokenizerFuzzFixture
	if err := json.Unmarshal(fuzzRaw, &fuzz); err != nil {
		return out, fmt.Errorf("parse fuzz fixture: %w", err)
	}
	if len(fuzz.Cases) == 0 || fuzz.Count != len(fuzz.Cases) {
		return out, fmt.Errorf("fuzz fixture count=%d cases=%d", fuzz.Count, len(fuzz.Cases))
	}

	tok, err := tokenizer.Load(tokenizerPath)
	if err != nil {
		return out, fmt.Errorf("load tokenizer %s: %w", tokenizerPath, err)
	}
	if tok.VocabSize() != golden.VocabSize {
		return out, fmt.Errorf("vocab_size=%d want %d", tok.VocabSize(), golden.VocabSize)
	}
	if tok.AddedTokenCount() != golden.AddedTokenCount {
		return out, fmt.Errorf("added_token_count=%d want %d", tok.AddedTokenCount(), golden.AddedTokenCount)
	}

	specialCount := 0
	specialMarked := 0
	for _, a := range golden.AddedTokens {
		if tok.IsSpecial(a.ID) != a.Special {
			return out, fmt.Errorf("added token %q IsSpecial=%v want %v", a.Content, tok.IsSpecial(a.ID), a.Special)
		}
		if tok.IsSpecial(a.ID) {
			specialCount++
		}
		if a.Special {
			specialMarked++
		}
	}
	if specialCount != golden.SpecialAddedCount {
		return out, fmt.Errorf("special_added_count=%d want %d", specialCount, golden.SpecialAddedCount)
	}
	if specialMarked != golden.SpecialAddedCount {
		return out, fmt.Errorf("golden special flags=%d want special_added_count=%d", specialMarked, golden.SpecialAddedCount)
	}

	for _, a := range golden.AddedTokens {
		id, ok := tok.TokenID(a.Content)
		if !ok || id != a.ID {
			return out, fmt.Errorf("added token %q TokenID=%d,%v want %d", a.Content, id, ok, a.ID)
		}
		gotToken, ok := tok.Token(a.ID)
		if !ok || gotToken != a.Content {
			return out, fmt.Errorf("added token id %d Token=%q,%v want %q", a.ID, gotToken, ok, a.Content)
		}
		ids, err := tok.Encode(a.Content)
		if err != nil {
			return out, fmt.Errorf("added token %q Encode: %w", a.Content, err)
		}
		wantIDs := a.IDs
		if len(wantIDs) == 0 {
			wantIDs = []int{a.ID}
		}
		if !reflect.DeepEqual(ids, wantIDs) {
			return out, fmt.Errorf("added token %q ids=%v want %v", a.Content, ids, wantIDs)
		}
		if len(a.Tokens) > 0 {
			gotTokens := make([]string, len(ids))
			for i, id := range ids {
				s, ok := tok.Token(id)
				if !ok {
					return out, fmt.Errorf("added token %q unknown token id %d", a.Content, id)
				}
				gotTokens[i] = s
			}
			if !reflect.DeepEqual(gotTokens, a.Tokens) {
				return out, fmt.Errorf("added token %q tokens=%v want %v", a.Content, gotTokens, a.Tokens)
			}
		}
		dec, err := tok.Decode([]int{a.ID}, false)
		if err != nil || dec != a.Content {
			return out, fmt.Errorf("added token %q Decode=%q,%v want %q", a.Content, dec, err, a.Content)
		}
		decSkip, err := tok.Decode([]int{a.ID}, true)
		if err != nil {
			return out, fmt.Errorf("added token %q Decode skip: %w", a.Content, err)
		}
		wantSkip := a.Content
		if a.Special {
			wantSkip = ""
		}
		if decSkip != wantSkip {
			return out, fmt.Errorf("added token %q Decode skip=%q want %q", a.Content, decSkip, wantSkip)
		}
	}

	for i, tc := range golden.Cases {
		norm, err := tok.Normalize(tc.Text)
		if err != nil {
			return out, fmt.Errorf("golden case %d Normalize: %w", i, err)
		}
		if norm != tc.Normalized {
			return out, fmt.Errorf("golden case %d normalized=%q want %q", i, norm, tc.Normalized)
		}
		ids, err := tok.Encode(tc.Text)
		if err != nil {
			return out, fmt.Errorf("golden case %d Encode: %w", i, err)
		}
		if !reflect.DeepEqual(ids, tc.IDs) {
			return out, fmt.Errorf("golden case %d ids=%v want %v", i, ids, tc.IDs)
		}
		if len(tc.Tokens) > 0 {
			gotTokens := make([]string, len(ids))
			for j, id := range ids {
				s, ok := tok.Token(id)
				if !ok {
					return out, fmt.Errorf("golden case %d unknown token id %d", i, id)
				}
				gotTokens[j] = s
			}
			if !reflect.DeepEqual(gotTokens, tc.Tokens) {
				return out, fmt.Errorf("golden case %d tokens=%v want %v", i, gotTokens, tc.Tokens)
			}
		}
		dec, err := tok.Decode(ids, false)
		if err != nil || dec != tc.Decoded {
			return out, fmt.Errorf("golden case %d decoded=%q,%v want %q", i, dec, err, tc.Decoded)
		}
	}

	for i, tc := range fuzz.Cases {
		ids, err := tok.Encode(tc.Text)
		if err != nil {
			return out, fmt.Errorf("fuzz case %d Encode: %w", i, err)
		}
		if !reflect.DeepEqual(ids, tc.IDs) {
			return out, fmt.Errorf("fuzz case %d mismatch ids=%v want %v", i, ids, tc.IDs)
		}
	}

	out = TokenizerCheck{
		VocabSize:         tok.VocabSize(),
		BaseVocabMaxID:    golden.BaseVocabMaxID,
		AddedTokenCount:   tok.AddedTokenCount(),
		SpecialAddedCount: specialCount,
		AddedFailures:     len(golden.AddedFailures),
		AddedTokenChecks:  len(golden.AddedTokens),
		GoldenCases:       len(golden.Cases),
		FuzzSeed:          fuzz.Seed,
		FuzzCases:         len(fuzz.Cases),
		Mismatches:        0,
	}
	return out, nil
}

type syntheticTokenizerGolden struct {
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

// EvaluateSyntheticTokenizer recomputes the committed synthetic tokenizer
// fixture contract, which needs no external model artifact.
func EvaluateSyntheticTokenizer(repoRoot string) (TokenizerSyntheticCheck, error) {
	var out TokenizerSyntheticCheck
	tokPath := filepath.Join(repoRoot, filepath.FromSlash(synthTokenizerRel))
	goldenPath := filepath.Join(repoRoot, filepath.FromSlash(synthGoldenRel))
	tok, err := tokenizer.Load(tokPath)
	if err != nil {
		return out, fmt.Errorf("load %s: %w", synthTokenizerRel, err)
	}
	goldenRaw, err := readLimitedFile(goldenPath, maxInputFileBytes)
	if err != nil {
		return out, fmt.Errorf("read %s: %w", synthGoldenRel, err)
	}
	var golden syntheticTokenizerGolden
	if err := json.Unmarshal(goldenRaw, &golden); err != nil {
		return out, fmt.Errorf("parse %s: %w", synthGoldenRel, err)
	}
	if golden.SchemaVersion != 1 || golden.FixtureVersion != "vlm-m2-tokenizer-fixture-v1" {
		return out, fmt.Errorf("fixture header=%d,%q", golden.SchemaVersion, golden.FixtureVersion)
	}
	if tok.VocabSize() != golden.VocabSize || tok.AddedTokenCount() != golden.AddedTokenCount {
		return out, fmt.Errorf("sizes vocab=%d/%d added=%d/%d", tok.VocabSize(), golden.VocabSize, tok.AddedTokenCount(), golden.AddedTokenCount)
	}
	specialCount := 0
	for _, a := range golden.AddedTokens {
		id, ok := tok.TokenID(a.Content)
		if !ok || id != a.ID {
			return out, fmt.Errorf("added %q id=%d,%v want %d", a.Content, id, ok, a.ID)
		}
		if tok.IsSpecial(a.ID) != a.Special {
			return out, fmt.Errorf("added %q IsSpecial=%v want %v", a.Content, tok.IsSpecial(a.ID), a.Special)
		}
		if tok.IsSpecial(a.ID) {
			specialCount++
		}
	}
	if specialCount != golden.SpecialAddedCount {
		return out, fmt.Errorf("special count=%d want %d", specialCount, golden.SpecialAddedCount)
	}
	for i, tc := range golden.Cases {
		norm, err := tok.Normalize(tc.Text)
		if err != nil {
			return out, fmt.Errorf("fixture case %d Normalize: %w", i, err)
		}
		if norm != tc.Normalized {
			return out, fmt.Errorf("fixture case %d normalized=%q want %q", i, norm, tc.Normalized)
		}
		ids, err := tok.Encode(tc.Text)
		if err != nil {
			return out, fmt.Errorf("fixture case %d Encode: %w", i, err)
		}
		if !reflect.DeepEqual(ids, tc.IDs) {
			return out, fmt.Errorf("fixture case %d ids=%v want %v", i, ids, tc.IDs)
		}
		tokens := make([]string, len(ids))
		for j, id := range ids {
			s, ok := tok.Token(id)
			if !ok {
				return out, fmt.Errorf("fixture case %d unknown id %d", i, id)
			}
			tokens[j] = s
		}
		if !reflect.DeepEqual(tokens, tc.Tokens) {
			return out, fmt.Errorf("fixture case %d tokens=%v want %v", i, tokens, tc.Tokens)
		}
		dec, err := tok.Decode(ids, false)
		if err != nil || dec != tc.Decoded {
			return out, fmt.Errorf("fixture case %d decoded=%q,%v want %q", i, dec, err, tc.Decoded)
		}
	}
	for i, tc := range golden.DecodeCases {
		dec, err := tok.Decode(tc.IDs, tc.SkipSpecialTokens)
		if err != nil || dec != tc.Decoded {
			return out, fmt.Errorf("fixture decode case %d decoded=%q,%v want %q", i, dec, err, tc.Decoded)
		}
	}
	out = TokenizerSyntheticCheck{
		VocabSize:         tok.VocabSize(),
		AddedTokenCount:   tok.AddedTokenCount(),
		SpecialAddedCount: specialCount,
		AddedTokenChecks:  len(golden.AddedTokens),
		GoldenCases:       len(golden.Cases),
		DecodeCases:       len(golden.DecodeCases),
		Mismatches:        0,
	}
	return out, nil
}
