package vlm

import (
	"math"
	"reflect"
	"strings"
	"testing"
)

func validSamplerDefaults() generationManifest {
	return generationManifest{
		MaxNewTokens:      4,
		Temperature:       0.7,
		TopK:              50,
		TopP:              0.95,
		RepetitionPenalty: 1.05,
		StopTokenIDs:      []int{9},
	}
}

func TestNewSamplerDefaultsAndValidation(t *testing.T) {
	def := validSamplerDefaults()
	s, err := newSampler(Request{}, &def)
	if err != nil {
		t.Fatalf("newSampler defaults: %v", err)
	}
	if s.maxNewTokens != 4 || s.temperature != 0 || s.topK != 50 || s.topP != 0.95 || s.repetitionPenalty != 1.05 {
		t.Fatalf("resolved defaults=%+v", s)
	}
	if _, ok := s.stop[9]; !ok {
		t.Fatalf("stop tokens=%v missing default 9", s.stop)
	}
	if s.rng != nil {
		t.Fatal("zero temperature (greedy) must not allocate an RNG")
	}
	samp, err := newSampler(Request{Temperature: 0.7}, &def)
	if err != nil {
		t.Fatalf("sampling sampler: %v", err)
	}
	if samp.rng == nil {
		t.Fatal("temperature>0 must allocate an RNG")
	}

	// temperature<=0 is greedy and must not allocate an RNG.
	greedy, err := newSampler(Request{Temperature: 0, TopK: 1, TopP: 0.01}, &def)
	if err != nil {
		t.Fatalf("greedy sampler: %v", err)
	}
	if greedy.rng != nil {
		t.Fatal("greedy sampler unexpectedly allocated RNG")
	}

	for _, tc := range []struct {
		name string
		req  Request
		want string
	}{
		{"negative_temp", Request{Temperature: -0.5}, "temperature=-0.5 must be >= 0"},
		{"negative_topk", Request{TopK: -1}, "top_k=-1 must be >= 0"},
		{"topk_above_vocab_later", Request{TopK: 100000}, ""},
		{"top_p_gt_one", Request{TopP: 1.5}, "top_p=1.5 must be in [0,1]"},
		{"negative_top_p", Request{TopP: -0.5}, "top_p=-0.5 must be in [0,1]"},
		{"negative_penalty", Request{RepetitionPenalty: -1}, "repetition_penalty=-1 must be > 0"},
		{"negative_stop", Request{StopTokenIDs: []int{-2}}, "stop token id -2 must be non-negative"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := newSampler(tc.req, &def)
			if tc.want == "" {
				if err != nil {
					t.Fatalf("unexpected error: %v", err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("error=%v want substring %q", err, tc.want)
			}
		})
	}

	// No stop tokens anywhere must fail explicitly.
	empty := def
	empty.StopTokenIDs = nil
	if _, err := newSampler(Request{}, &empty); err == nil || !strings.Contains(err.Error(), "stop_token_ids must not be empty") {
		t.Fatalf("empty stops error=%v", err)
	}
	// Manifest stop list can be derived from EOS by validateGenerationManifest;
	// newSampler itself only sees the resolved stop list.
	zeroMax := def
	zeroMax.MaxNewTokens = 0
	if _, err := newSampler(Request{}, &zeroMax); err == nil || !strings.Contains(err.Error(), "max_new_tokens must be positive") {
		t.Fatalf("zero max_new_tokens error=%v", err)
	}
}

func TestSamplerGreedyIgnoresTopKTopPAndTemperature(t *testing.T) {
	def := validSamplerDefaults()
	// topK=1/topP=.01 would force index 2 anyway; use scores where topK/topP
	// would pick the same max, but verify argmax after penalty and no RNG.
	s, err := newSampler(Request{Temperature: 0, TopK: 1, TopP: 0.01, RepetitionPenalty: 2, StopTokenIDs: []int{9}}, &def)
	if err != nil {
		t.Fatal(err)
	}
	got, err := s.choose([]float32{4, 3, 1}, []int{0})
	if err != nil {
		t.Fatal(err)
	}
	// repetition penalty divides positive score 4 by 2 => 2 < 3.
	if got != 1 {
		t.Fatalf("greedy with repetition penalty chose %d want 1", got)
	}
	// Greedy must not consult topK/topP sampling filters at all: with no seen
	// tokens and topK=1, argmax is still selected deterministically.
	got, err = s.choose([]float32{1, 5, 2}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if got != 1 {
		t.Fatalf("greedy chose %d want 1", got)
	}
}

func TestSamplerRepetitionPenaltySemantics(t *testing.T) {
	def := validSamplerDefaults()
	def.RepetitionPenalty = 2
	s, err := newSampler(Request{Temperature: 0, RepetitionPenalty: 2}, &def)
	if err != nil {
		t.Fatal(err)
	}
	// Positive token score is divided by penalty.
	got, err := s.choose([]float32{4, 3}, []int{0})
	if err != nil || got != 1 {
		t.Fatalf("positive penalty got=%d err=%v want 1", got, err)
	}
	// Negative token score is multiplied by penalty (more negative), not divided.
	got, err = s.choose([]float32{-4, -5}, []int{0})
	if err != nil || got != 1 {
		t.Fatalf("negative penalty got=%d err=%v want 1", got, err)
	}
	// Repeated seen IDs are penalized once (unique), matching M1 golden.
	got, err = s.choose([]float32{4, 1.5}, []int{0, 0})
	if err != nil || got != 0 {
		t.Fatalf("duplicate seen penalty got=%d err=%v want 0", got, err)
	}
	// Out-of-range seen IDs are ignored.
	got, err = s.choose([]float32{1, 2}, []int{-1, 99, 0})
	if err != nil || got != 1 {
		t.Fatalf("out-of-range seen got=%d err=%v want 1", got, err)
	}
	// Zero score stays zero under positive penalty.
	got, err = s.choose([]float32{0, -1}, []int{0})
	if err != nil || got != 0 {
		t.Fatalf("zero penalty got=%d err=%v want 0", got, err)
	}
	// Empty and non-finite logits fail explicitly.
	if _, err := s.choose(nil, nil); err == nil || !strings.Contains(err.Error(), "empty logits") {
		t.Fatalf("empty logits error=%v", err)
	}
	for _, bad := range []float32{float32(math.NaN()), float32(math.Inf(1)), float32(math.Inf(-1))} {
		if _, err := s.choose([]float32{1, bad}, nil); err == nil || !strings.Contains(err.Error(), "non-finite") {
			t.Fatalf("logit %v error=%v", bad, err)
		}
	}
}

func TestSamplerFilterTopKTopPUnscaledByTemperature(t *testing.T) {
	// Scores 0,1,2 with top_p=.8: softmax over all candidates is
	// [0.0900,0.2447,0.6652], so cumulative top-p keeps [2,1]. If temperature
	// were mistakenly applied before top-p with T=0.01, cumulative mass would
	// be ~1 after token 2 and only [2] would remain.
	s := &sampler{temperature: 0.01, topK: 0, topP: 0.8}
	got := s.filterTopKTopP([]float64{0, 1, 2})
	if !reflect.DeepEqual(got, []int{2, 1}) {
		t.Fatalf("filter top_p=.8 got=%v want [2 1]", got)
	}
	// .65 threshold is reached at token 2 alone (0.6652 >= .65).
	s.topP = 0.65
	if got := s.filterTopKTopP([]float64{0, 1, 2}); !reflect.DeepEqual(got, []int{2}) {
		t.Fatalf("filter top_p=.65 got=%v want [2]", got)
	}
	// top-k truncation happens before top-p; probabilities are renormalized
	// over the retained top-k set, so top_k=2,top_p=.8 keeps both because
	// P(2 | {1,2})=exp(0)/(exp(0)+exp(-1))≈0.731 < .8, while .5 keeps only 2.
	s.topK = 2
	s.topP = 0.5
	if got := s.filterTopKTopP([]float64{0, 1, 2}); !reflect.DeepEqual(got, []int{2}) {
		t.Fatalf("filter top_k=2 top_p=.5 got=%v want [2]", got)
	}
	s.topP = 0.8
	if got := s.filterTopKTopP([]float64{0, 1, 2}); !reflect.DeepEqual(got, []int{2, 1}) {
		t.Fatalf("filter top_k=2 top_p=.8 got=%v want [2 1]", got)
	}
	// Stable ties preserve ascending token index order.
	s.topK = 2
	s.topP = 1
	if got := s.filterTopKTopP([]float64{5, 5, 5}); !reflect.DeepEqual(got, []int{0, 1}) {
		t.Fatalf("tie filter got=%v want [0 1]", got)
	}
	// top_p=1 keeps all candidates (no filtering).
	s.topK = 0
	if got := s.filterTopKTopP([]float64{0, 1, 2}); !reflect.DeepEqual(got, []int{2, 1, 0}) {
		t.Fatalf("unfiltered got=%v want [2 1 0]", got)
	}
}

func TestSamplerDeterministicWithSeedAndValidOutput(t *testing.T) {
	def := validSamplerDefaults()
	req := Request{Temperature: 1, TopK: 3, TopP: 0.9, Seed: 42, RepetitionPenalty: 1}
	s1, err := newSampler(req, &def)
	if err != nil {
		t.Fatal(err)
	}
	s2, err := newSampler(req, &def)
	if err != nil {
		t.Fatal(err)
	}
	logits := []float32{0.1, 0.2, 0.3, 0.4, 0.5}
	for i := 0; i < 64; i++ {
		a, err := s1.choose(logits, nil)
		if err != nil {
			t.Fatal(err)
		}
		b, err := s2.choose(logits, nil)
		if err != nil {
			t.Fatal(err)
		}
		if a != b {
			t.Fatalf("same seed diverged at %d: %d vs %d", i, a, b)
		}
		if a < 2 || a > 4 {
			t.Fatalf("sample %d outside top_k=3 candidates [2,3,4]", a)
		}
	}
}
