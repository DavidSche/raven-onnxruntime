package protocoleval

import (
	"reflect"
	"testing"
)

func TestTokenizeOCRWordsMixedScript(t *testing.T) {
	cases := []struct {
		in   string
		want []string
	}{
		{"", nil},
		{"   ", nil},
		{"停止安全出口", []string{"停", "止", "安", "全", "出", "口"}},
		{"Hello, world!", []string{"Hello", "world"}},
		{"Hello世界123", []string{"Hello", "世", "界", "123"}},
		{"A-B_C 42", []string{"A", "B_C", "42"}},
		{"cafe\u0301", []string{"café"}},
		{"日本語テスト", []string{"日", "本", "語", "テ", "ス", "ト"}},
	}
	for _, tc := range cases {
		got := TokenizeOCRWords(tc.in)
		if len(got) == 0 && len(tc.want) == 0 {
			continue
		}
		if !reflect.DeepEqual(got, tc.want) {
			t.Errorf("TokenizeOCRWords(%q)=%q want %q", tc.in, got, tc.want)
		}
	}
}

func TestEvaluateOCRWords(t *testing.T) {
	cases := []struct {
		name     string
		gt, pred string
		exact    bool
		wer      float64
		ed       int
		gtN, prN int
	}{
		{"exact", "停止安全出口", "停止安全出口", true, 0, 0, 6, 6},
		{"substitution", "停止安全出口", "停止安全入口", false, 1.0 / 6.0, 1, 6, 6},
		{"deletion", "hello world", "hello", false, 0.5, 1, 2, 1},
		{"insertion", "hello", "hello big world", false, 2.0, 2, 1, 3},
		{"punctuation ignored", "Hello, world!", "Hello world", true, 0, 0, 2, 2},
		{"empty ref nonempty pred", "", "hello", false, 1.0, 1, 0, 1},
		{"empty both", "", "   ", true, 0, 0, 0, 0},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := EvaluateOCRWords(tc.gt, tc.pred)
			if got.Exact != tc.exact || got.WER != tc.wer || got.EditDistance != tc.ed || got.GTWordCount != tc.gtN || got.PredWordCount != tc.prN {
				t.Fatalf("EvaluateOCRWords(%q,%q)=%+v", tc.gt, tc.pred, got)
			}
		})
	}
}

func TestOCRTextForCaseMatchesEvaluateOCR(t *testing.T) {
	c := Case{
		ID:       "ocr/one",
		Task:     "ocr",
		GTText:   "停止安全出口",
		Response: "<ref>停止安全出口</ref><box><111><345><722><647></box><|im_end|>",
	}
	if got := OCRTextForCase(c); got != "停止安全出口" {
		t.Fatalf("OCRTextForCase=%q", got)
	}
	words := EvaluateOCRWords(c.GTText, OCRTextForCase(c))
	if !words.Exact || words.WER != 0 {
		t.Fatalf("word metrics=%+v", words)
	}
	free := Case{Task: "freeform", PredictedText: "hello"}
	if got := OCRTextForCase(free); got != "hello" {
		t.Fatalf("non-OCR OCRTextForCase=%q", got)
	}
}
