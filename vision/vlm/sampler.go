package vlm

import (
	"fmt"
	"math"
	randv2 "math/rand/v2"
	"sort"
	"time"
)

// sampler holds the validated generation parameters for one Generate call.
type sampler struct {
	maxNewTokens      int
	temperature       float64
	topK              int
	topP              float64
	repetitionPenalty float64
	stop              map[int]struct{}
	rng               *randv2.Rand
}

func newSampler(req Request, defaults *generationManifest) (*sampler, error) {
	s := &sampler{
		maxNewTokens:      req.MaxNewTokens,
		temperature:       float64(req.Temperature),
		topK:              req.TopK,
		topP:              float64(req.TopP),
		repetitionPenalty: float64(req.RepetitionPenalty),
		stop:              make(map[int]struct{}),
	}
	if s.maxNewTokens <= 0 {
		s.maxNewTokens = defaults.MaxNewTokens
	}
	if s.maxNewTokens <= 0 {
		return nil, fmt.Errorf("vlm: max_new_tokens must be positive")
	}
	if s.temperature < 0 {
		return nil, fmt.Errorf("vlm: temperature=%g must be >= 0", s.temperature)
	}
	if s.topK == 0 {
		s.topK = defaults.TopK
	}
	if s.topK < 0 {
		return nil, fmt.Errorf("vlm: top_k=%d must be >= 0", s.topK)
	}
	if s.topP == 0 {
		s.topP = defaults.TopP
	}
	if s.topP < 0 || s.topP > 1 {
		return nil, fmt.Errorf("vlm: top_p=%g must be in [0,1]", s.topP)
	}
	if s.repetitionPenalty == 0 {
		s.repetitionPenalty = defaults.RepetitionPenalty
	}
	if s.repetitionPenalty <= 0 {
		return nil, fmt.Errorf("vlm: repetition_penalty=%g must be > 0", s.repetitionPenalty)
	}
	stopIDs := req.StopTokenIDs
	if len(stopIDs) == 0 {
		stopIDs = defaults.StopTokenIDs
	}
	if len(stopIDs) == 0 {
		return nil, fmt.Errorf("vlm: stop_token_ids must not be empty")
	}
	for _, id := range stopIDs {
		if id < 0 {
			return nil, fmt.Errorf("vlm: stop token id %d must be non-negative", id)
		}
		s.stop[id] = struct{}{}
	}
	if s.temperature > 0 {
		seed := req.Seed
		if seed == 0 {
			// No explicit seed: non-deterministic sampling.
			seed = time.Now().UnixNano()
		}
		pcg := randv2.NewPCG(uint64(seed), uint64(seed)^0x9e3779b97f4a7c15)
		s.rng = randv2.New(pcg)
	}
	return s, nil
}

// choose applies repetition penalty on seen tokens, then greedy argmax when
// temperature == 0 or top-k/top-p/temperature categorical sampling otherwise.
func (s *sampler) choose(logits []float32, seen []int) (int, error) {
	if len(logits) == 0 {
		return 0, fmt.Errorf("vlm: empty logits")
	}
	for _, v := range logits {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return 0, fmt.Errorf("vlm: logits contain non-finite value")
		}
	}
	// Work on a copy so callers can inspect raw logits if needed. Apply the
	// penalty in float32 (matching transformers/numpy M1 golden semantics).
	scores32 := make([]float32, len(logits))
	copy(scores32, logits)
	penalty := float32(s.repetitionPenalty)
	if penalty != 1.0 && len(seen) > 0 {
		// Apply once per unique token id, matching M1 golden apply_repetition_penalty.
		uniq := make([]int, 0, len(seen))
		seenSet := make(map[int]struct{}, len(seen))
		for _, id := range seen {
			if id < 0 || id >= len(scores32) {
				continue
			}
			if _, ok := seenSet[id]; ok {
				continue
			}
			seenSet[id] = struct{}{}
			uniq = append(uniq, id)
		}
		sort.Ints(uniq)
		for _, id := range uniq {
			v := scores32[id]
			if v < 0 {
				scores32[id] = v * penalty
			} else {
				scores32[id] = v / penalty
			}
		}
	}
	if s.temperature == 0 {
		best := 0
		bestVal := scores32[0]
		for i := 1; i < len(scores32); i++ {
			if scores32[i] > bestVal {
				bestVal = scores32[i]
				best = i
			}
		}
		return best, nil
	}
	scores := make([]float64, len(scores32))
	for i, v := range scores32 {
		scores[i] = float64(v)
	}
	return s.sample(scores), nil
}

// filterTopKTopP orders indices by descending score (stable on ties), keeps the
// top-k candidates, and applies HuggingFace top-p filtering to the softmax of
// those candidate scores. Top-p (like top-k) is a candidate filter; it is
// applied before temperature scaling and sampling, matching transformers
// TopKLogitsWarper/TopPLogitsWarper ordering when do_sample=true.
func (s *sampler) filterTopKTopP(scores []float64) []int {
	n := len(scores)
	order := make([]int, n)
	for i := range order {
		order[i] = i
	}
	sort.SliceStable(order, func(a, b int) bool {
		ia, ib := order[a], order[b]
		if scores[ia] != scores[ib] {
			return scores[ia] > scores[ib]
		}
		return ia < ib
	})
	if s.topK > 0 && s.topK < len(order) {
		order = order[:s.topK]
	}
	if s.topP > 0 && s.topP < 1 && len(order) > 1 {
		maxScore := scores[order[0]]
		exps := make([]float64, len(order))
		total := 0.0
		for i, idx := range order {
			e := math.Exp(scores[idx] - maxScore)
			exps[i] = e
			total += e
		}
		cum := 0.0
		keep := 1
		for i, e := range exps {
			cum += e / total
			keep = i + 1
			if cum >= s.topP {
				break
			}
		}
		order = order[:keep]
	}
	return order
}

func (s *sampler) sample(scores []float64) int {
	order := s.filterTopKTopP(scores)
	if len(order) == 1 {
		return order[0]
	}
	invT := 1.0 / s.temperature
	maxScore := scores[order[0]]
	exps := make([]float64, len(order))
	total := 0.0
	for i, idx := range order {
		e := math.Exp((scores[idx] - maxScore) * invT)
		exps[i] = e
		total += e
	}
	r := s.rng.Float64() * total
	acc := 0.0
	for i, e := range exps {
		acc += e
		if r < acc {
			return order[i]
		}
	}
	return order[len(order)-1]
}
