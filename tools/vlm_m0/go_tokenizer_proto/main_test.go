package main

import (
	"reflect"
	"testing"
	"unicode/utf8"
)

func TestTrieLongestMatch(t *testing.T) {
	tr := newTrie()
	tr.insert("abc", 1)
	tr.insert("ab", 2)
	tr.insert("abcde", 3)
	tests := []struct {
		in      string
		start   int
		wantLen int
		wantID  int
	}{
		{"abcde", 0, 5, 3},
		{"abcd", 0, 3, 1},
		{"abx", 0, 2, 2},
		{"xab", 0, 0, 0},
		{"xab", 1, 2, 2},
		{"", 0, 0, 0},
	}
	for _, tc := range tests {
		n, id := tr.longest(tc.in, tc.start)
		if n != tc.wantLen || id != tc.wantID {
			t.Errorf("longest(%q,%d)=(%d,%d) want (%d,%d)", tc.in, tc.start, n, id, tc.wantLen, tc.wantID)
		}
	}
}

func TestBytesToUnicodeIsBijective(t *testing.T) {
	enc := bytesToUnicode()
	seen := make(map[rune]int, len(enc))
	for b, r := range enc {
		if prev, dup := seen[r]; dup {
			t.Fatalf("bytes %d and %d map to same rune %U", prev, b, r)
		}
		seen[r] = b
		if b >= '!' && b <= '~' && r != rune(b) {
			t.Errorf("printable byte %d mapped to %U", b, r)
		}
		if r < utf8.RuneSelf && !(b >= '!' && b <= '~') {
			t.Errorf("non-printable byte %d mapped into ASCII %U", b, r)
		}
	}
	if len(seen) != 256 {
		t.Fatalf("unique runes=%d want 256", len(seen))
	}
}

func TestTokenizersNFCAndEqualInts(t *testing.T) {
	if got := tokenizersNFC("cafe\u0301"); got != "café" {
		t.Errorf("tokenizersNFC = %q want café", got)
	}
	if got := tokenizersNFC("你好"); got != "你好" {
		t.Errorf("tokenizersNFC changed CJK: %q", got)
	}
	if !equalInts([]int{1, 2, 3}, []int{1, 2, 3}) {
		t.Error("equalInts identical slices = false")
	}
	if equalInts([]int{1, 2}, []int{1, 2, 3}) || equalInts([]int{1, 2, 3}, []int{1, 3, 2}) {
		t.Error("equalInts accepted unequal slices")
	}
}

func TestSplitAddedPreservesSegments(t *testing.T) {
	tok := &Tokenizer{addedTrie: newTrie()}
	tok.addedTrie.insert("<|im_start|>", 151644)
	tok.addedTrie.insert("<|im_end|>", 151645)
	parts := tok.splitAdded("a<|im_start|>中<|im_end|>z")
	want := []struct {
		seg  string
		id   int
		isID bool
	}{
		{"a", 0, false},
		{"<|im_start|>", 151644, true},
		{"中", 0, false},
		{"<|im_end|>", 151645, true},
		{"z", 0, false},
	}
	if !reflect.DeepEqual(parts, want) {
		t.Fatalf("splitAdded = %#v want %#v", parts, want)
	}
	if empty := tok.splitAdded(""); len(empty) != 0 {
		t.Fatalf("splitAdded empty = %#v", empty)
	}
}
