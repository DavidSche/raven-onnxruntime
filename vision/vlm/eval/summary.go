package eval

import (
	"fmt"
	"sort"
	"strconv"
)

// DetectionRecord is one image's evaluation record produced by the M5
// benchmark runner and consumed by AggregateDetection.
type DetectionRecord struct {
	ID         int             `json:"id,omitempty"`
	File       string          `json:"file"`
	Scene      string          `json:"scene,omitempty"`
	Priority   bool            `json:"priority,omitempty"`
	W          int             `json:"w"`
	H          int             `json:"h"`
	WorkW      int             `json:"work_w,omitempty"`
	WorkH      int             `json:"work_h,omitempty"`
	GTCount    int             `json:"gt_count"`
	PredCount  int             `json:"pred_count"`
	GT         [][4]float64    `json:"gt"`
	PredPixels [][4]float64    `json:"pred"`
	Parsed     *Parsed         `json:"parse"`
	Eval       *MatchResult    `json:"match,omitempty"`
	Content    string          `json:"content"`
	Error      string          `json:"error,omitempty"`
	Finish     string          `json:"finish_reason"`
	Truncated  bool            `json:"truncated_at_max_new_tokens"`
	Model      GenerationTrace `json:"generation"`
	Cls        map[string]any  `json:"cls,omitempty"`
	VL         map[string]any  `json:"vl,omitempty"`
}

// GenerationTrace records per-image runtime/token statistics.
type GenerationTrace struct {
	ImageTokens     int     `json:"image_tokens"`
	PromptTokens    int     `json:"prompt_tokens"`
	GeneratedTokens int     `json:"generated_tokens"`
	PreprocessMS    float64 `json:"preprocess_ms"`
	PrefillMS       float64 `json:"prefill_ms"`
	DecodeMS        float64 `json:"decode_ms"`
	WallMS          float64 `json:"wall_ms"`
	TokenCount      int     `json:"token_count"`
}

// MatchPRF is a serializable precision/recall/F1 bundle.
type MatchPRF struct {
	TP        int     `json:"tp"`
	FP        int     `json:"fp"`
	FN        int     `json:"fn"`
	Precision float64 `json:"precision"`
	Recall    float64 `json:"recall"`
	F1        float64 `json:"f1"`
}

func toMatchPRF(p PRF) MatchPRF {
	return MatchPRF(p)
}

// GroupMetrics aggregates images sharing a stratum.
type GroupMetrics struct {
	NImages         int      `json:"n"`
	GTTotal         int      `json:"gt_total"`
	PredTotal       int      `json:"pred_total"`
	EmptyGTImages   int      `json:"empty_gt_images"`
	EmptyPred       int      `json:"empty_pred_images"`
	CountExact      int      `json:"count_exact"`
	CountExactRate  float64  `json:"count_exact_rate"`
	FormatClean     int      `json:"format_clean"`
	FormatCleanRate float64  `json:"format_clean_rate"`
	Greedy          MatchPRF `json:"greedy"`
	Optimal         MatchPRF `json:"optimal"`
}

type groupAcc struct {
	n, gtTotal, predTotal, emptyGT, emptyPred int
	countExact, formatClean                   int
	gTP, gFP, gFN                             int
	oTP, oFP, oFN                             int
}

func (a *groupAcc) add(rec DetectionRecord) {
	a.n++
	gtN := len(rec.GT)
	predN := len(rec.PredPixels)
	if rec.GTCount != 0 {
		gtN = rec.GTCount
	}
	if rec.PredCount != 0 {
		predN = rec.PredCount
	}
	a.gtTotal += gtN
	a.predTotal += predN
	if gtN == 0 {
		a.emptyGT++
	}
	if predN == 0 {
		a.emptyPred++
	}
	if gtN == predN {
		a.countExact++
	}
	if rec.Parsed != nil && rec.Parsed.Clean {
		a.formatClean++
	}
	ev := rec.Eval
	if ev == nil {
		e := EvaluateImage(rec.PredPixels, rec.GT, IOUTh)
		ev = &e
	}
	a.gTP += ev.Greedy.TP
	a.gFP += ev.Greedy.FP
	a.gFN += ev.Greedy.FN
	a.oTP += ev.Optimal.TP
	a.oFP += ev.Optimal.FP
	a.oFN += ev.Optimal.FN
}

func (a *groupAcc) metrics() GroupMetrics {
	m := GroupMetrics{
		NImages:       a.n,
		GTTotal:       a.gtTotal,
		PredTotal:     a.predTotal,
		EmptyGTImages: a.emptyGT,
		EmptyPred:     a.emptyPred,
		CountExact:    a.countExact,
		FormatClean:   a.formatClean,
		Greedy:        toMatchPRF(MakePRF(a.gTP, a.gFP, a.gFN)),
		Optimal:       toMatchPRF(MakePRF(a.oTP, a.oFP, a.oFN)),
	}
	if a.n > 0 {
		m.CountExactRate = float64(a.countExact) / float64(a.n)
		m.FormatCleanRate = float64(a.formatClean) / float64(a.n)
	}
	return m
}

// SizeRecall reports GT recall stratified by relative box height (height/image
// height): small <0.10, medium 0.10-0.25, large >=0.25.
type SizeRecall struct {
	Small  SizeBucket `json:"small"`
	Medium SizeBucket `json:"medium"`
	Large  SizeBucket `json:"large"`
}

// SizeBucket is one size stratum.
type SizeBucket struct {
	GTTotal       int     `json:"gt_total"`
	TPOptimal     int     `json:"tp_optimal"`
	RecallOptimal float64 `json:"recall_optimal"`
	TPGreedy      int     `json:"tp_greedy"`
	RecallGreedy  float64 `json:"recall_greedy"`
}

// TokenStats summarizes a numeric sample (image tokens, latency, etc.).
type TokenStats struct {
	N    int     `json:"n"`
	Mean float64 `json:"mean"`
	P50  float64 `json:"p50"`
	P90  float64 `json:"p90"`
	P95  float64 `json:"p95"`
	Min  float64 `json:"min"`
	Max  float64 `json:"max"`
}

// Stats computes summary statistics for a float64 sample.
func Stats(xs []float64) TokenStats {
	if len(xs) == 0 {
		return TokenStats{}
	}
	s := TokenStats{N: len(xs), Min: xs[0], Max: xs[0]}
	sum := 0.0
	for _, v := range xs {
		sum += v
		if v < s.Min {
			s.Min = v
		}
		if v > s.Max {
			s.Max = v
		}
	}
	s.Mean = sum / float64(len(xs))
	p := Percentiles(xs, []float64{50, 90, 95})
	s.P50, s.P90, s.P95 = p[50], p[90], p[95]
	return s
}

func statsInt(xs []int) TokenStats {
	f := make([]float64, len(xs))
	for i, v := range xs {
		f[i] = float64(v)
	}
	return Stats(f)
}

// DetectionSummary is the aggregate report for one dataset run.
type DetectionSummary struct {
	Dataset          string                  `json:"dataset"`
	Prompt           string                  `json:"prompt"`
	N                int                     `json:"n"`
	GTTotal          int                     `json:"gt_total"`
	PredTotal        int                     `json:"pred_total"`
	EmptyGTImages    int                     `json:"empty_gt_images"`
	EmptyPred        int                     `json:"empty_pred_images"`
	EmptyPredRate    float64                 `json:"empty_pred_rate"`
	CountExactRate   float64                 `json:"count_exact_rate"`
	CountMAE         float64                 `json:"count_mae"`
	FormatCleanRate  float64                 `json:"format_clean_rate"`
	Errors           int                     `json:"errors"`
	Greedy           MatchPRF                `json:"greedy"`
	Optimal          MatchPRF                `json:"optimal"`
	PrimaryMatch     string                  `json:"primary_match"`
	DatasetStats     DatasetStats            `json:"dataset_stats"`
	ParseFmtCounts   map[string]int          `json:"parse_fmt_counts"`
	ParseIssues      map[string]int          `json:"parse_issues"`
	CountBuckets     map[string]GroupMetrics `json:"count_buckets"`
	Scene            map[string]GroupMetrics `json:"scene"`
	Scale            map[string]GroupMetrics `json:"scale"`
	Occlusion        map[string]GroupMetrics `json:"occlusion"`
	Crowd            map[string]GroupMetrics `json:"crowd"`
	Priority         map[string]GroupMetrics `json:"priority"`
	Resolution       map[string]GroupMetrics `json:"resolution"`
	SizeRecall       SizeRecall              `json:"size_recall"`
	ImageTokens      TokenStats              `json:"image_tokens"`
	PromptTokens     TokenStats              `json:"prompt_tokens"`
	GeneratedTokens  TokenStats              `json:"generated_tokens"`
	PreprocessMS     TokenStats              `json:"preprocess_ms"`
	PrefillMS        TokenStats              `json:"prefill_ms"`
	DecodeMS         TokenStats              `json:"decode_ms"`
	WallMS           TokenStats              `json:"wall_ms"`
	DecodeTokPerSec  float64                 `json:"decode_tokens_per_sec_excluding_first"`
	ResolutionTokens map[string]TokenStats   `json:"resolution_image_tokens"`
	Records          []DetectionRecord       `json:"records,omitempty"`
}

func countBucket(n int) string {
	switch {
	case n == 0:
		return "0"
	case n == 1:
		return "1"
	case n <= 3:
		return "2-3"
	case n <= 7:
		return "4-7"
	default:
		return "8+"
	}
}

func resolutionBucket(maxEdge int) string {
	switch {
	case maxEdge <= 1024:
		return "<=1024"
	case maxEdge <= 1920:
		return "1025-1920"
	default:
		return ">1920"
	}
}

func clsString(m map[string]any, key string) string {
	if m == nil {
		return ""
	}
	v, ok := m[key]
	if !ok || v == nil {
		return ""
	}
	switch x := v.(type) {
	case string:
		return x
	case float64:
		if x == float64(int(x)) {
			return strconv.Itoa(int(x))
		}
		return fmt.Sprintf("%g", x)
	case bool:
		if x {
			return "true"
		}
		return "false"
	default:
		return fmt.Sprint(x)
	}
}

// AggregateDetection computes all summary metrics from per-image records.
func AggregateDetection(dataset string, records []DetectionRecord, includeRecords bool) *DetectionSummary {
	s := &DetectionSummary{
		Dataset:          dataset,
		Prompt:           "v1",
		N:                len(records),
		PrimaryMatch:     "opt",
		ParseFmtCounts:   map[string]int{},
		ParseIssues:      map[string]int{},
		CountBuckets:     map[string]GroupMetrics{},
		Scene:            map[string]GroupMetrics{},
		Scale:            map[string]GroupMetrics{},
		Occlusion:        map[string]GroupMetrics{},
		Crowd:            map[string]GroupMetrics{},
		Priority:         map[string]GroupMetrics{},
		Resolution:       map[string]GroupMetrics{},
		ResolutionTokens: map[string]TokenStats{},
	}
	overall := &groupAcc{}
	groups := map[string]map[string]*groupAcc{
		"count": {}, "scene": {}, "scale": {}, "occlusion": {}, "crowd": {}, "priority": {}, "resolution": {},
	}
	nRecords := len(records)
	imageTokens := make([]float64, 0, nRecords)
	promptTokens := make([]float64, 0, nRecords)
	genTokens := make([]float64, 0, nRecords)
	preMS := make([]float64, 0, nRecords)
	prefillMS := make([]float64, 0, nRecords)
	decodeMS := make([]float64, 0, nRecords)
	wallMS := make([]float64, 0, nRecords)
	resTokens := map[string][]float64{}
	totalDecodeSec, totalDecodeSteps := 0.0, 0
	type sizeAcc struct{ gt, optTP, grTP int }
	sizes := map[string]*sizeAcc{"small": {}, "medium": {}, "large": {}}
	countMAE := 0.0

	for i := range records {
		rec := &records[i]
		if rec.GTCount == 0 && len(rec.GT) > 0 {
			rec.GTCount = len(rec.GT)
		}
		if rec.PredCount == 0 && len(rec.PredPixels) > 0 {
			rec.PredCount = len(rec.PredPixels)
		}
		if rec.Eval == nil {
			e := EvaluateImage(rec.PredPixels, rec.GT, IOUTh)
			rec.Eval = &e
		}
		overall.add(*rec)
		s.DatasetStats.Accumulate(rec.W, rec.H, len(rec.GT))
		if rec.Error != "" {
			s.Errors++
		}
		if rec.Parsed != nil {
			s.ParseFmtCounts[rec.Parsed.Fmt]++
			for _, iss := range rec.Parsed.Issues {
				s.ParseIssues[iss]++
			}
		}
		diff := float64(len(rec.GT) - len(rec.PredPixels))
		if diff < 0 {
			diff = -diff
		}
		countMAE += diff

		keyCount := countBucket(len(rec.GT))
		keyRes := resolutionBucket(max(rec.W, rec.H))
		groupEntries := []struct {
			name string
			key  string
			ok   bool
		}{
			{"count", keyCount, true},
			{"scene", rec.Scene, rec.Scene != ""},
			{"scale", clsString(rec.Cls, "scale"), clsString(rec.Cls, "scale") != ""},
			{"occlusion", clsString(rec.Cls, "occlusion_geo"), clsString(rec.Cls, "occlusion_geo") != ""},
			{"crowd", clsString(rec.Cls, "crowd"), clsString(rec.Cls, "crowd") != ""},
			{"priority", map[bool]string{true: "priority", false: "normal"}[rec.Priority], true},
			{"resolution", keyRes, true},
		}
		for _, ge := range groupEntries {
			if !ge.ok {
				continue
			}
			acc := groups[ge.name][ge.key]
			if acc == nil {
				acc = &groupAcc{}
				groups[ge.name][ge.key] = acc
			}
			acc.add(*rec)
		}

		// Size recall on GT boxes: relative height = box height / image height.
		if rec.H > 0 {
			optMatched := map[int]bool{}
			for _, pair := range rec.Eval.OptimalPairs {
				optMatched[pair.GT] = true
			}
			greedyMatched := map[int]bool{}
			for _, pair := range rec.Eval.GreedyPairs {
				greedyMatched[pair.GT] = true
			}
			for gi, g := range rec.GT {
				rel := (g[3] - g[1]) / float64(rec.H)
				key := "large"
				if rel < 0.10 {
					key = "small"
				} else if rel < 0.25 {
					key = "medium"
				}
				b := sizes[key]
				b.gt++
				if optMatched[gi] {
					b.optTP++
				}
				if greedyMatched[gi] {
					b.grTP++
				}
			}
		}

		tr := rec.Model
		imageTokens = append(imageTokens, float64(tr.ImageTokens))
		promptTokens = append(promptTokens, float64(tr.PromptTokens))
		genTokens = append(genTokens, float64(tr.GeneratedTokens))
		preMS = append(preMS, tr.PreprocessMS)
		prefillMS = append(prefillMS, tr.PrefillMS)
		decodeMS = append(decodeMS, tr.DecodeMS)
		wallMS = append(wallMS, tr.WallMS)
		resTokens[keyRes] = append(resTokens[keyRes], float64(tr.ImageTokens))
		if tr.DecodeMS > 0 && tr.GeneratedTokens > 1 {
			totalDecodeSec += tr.DecodeMS / 1000.0
			totalDecodeSteps += tr.GeneratedTokens - 1
		}
	}

	s.Greedy = overall.metrics().Greedy
	s.Optimal = overall.metrics().Optimal
	om := overall.metrics()
	s.GTTotal, s.PredTotal, s.EmptyGTImages, s.EmptyPred = om.GTTotal, om.PredTotal, om.EmptyGTImages, om.EmptyPred
	s.CountExactRate = om.CountExactRate
	s.FormatCleanRate = om.FormatCleanRate
	if s.N > 0 {
		s.EmptyPredRate = float64(s.EmptyPred) / float64(s.N)
		s.CountMAE = countMAE / float64(s.N)
	}
	s.CountBuckets = buildGroups(groups["count"])
	s.Scene = buildGroups(groups["scene"])
	s.Scale = buildGroups(groups["scale"])
	s.Occlusion = buildGroups(groups["occlusion"])
	s.Crowd = buildGroups(groups["crowd"])
	s.Priority = buildGroups(groups["priority"])
	s.Resolution = buildGroups(groups["resolution"])
	toSize := func(k string) SizeBucket {
		b := sizes[k]
		out := SizeBucket{GTTotal: b.gt, TPOptimal: b.optTP, TPGreedy: b.grTP}
		if b.gt > 0 {
			out.RecallOptimal = float64(b.optTP) / float64(b.gt)
			out.RecallGreedy = float64(b.grTP) / float64(b.gt)
		}
		return out
	}
	s.SizeRecall = SizeRecall{Small: toSize("small"), Medium: toSize("medium"), Large: toSize("large")}
	s.ImageTokens = statsInt(intSlice(imageTokens))
	s.PromptTokens = statsInt(intSlice(promptTokens))
	s.GeneratedTokens = statsInt(intSlice(genTokens))
	s.PreprocessMS = Stats(preMS)
	s.PrefillMS = Stats(prefillMS)
	s.DecodeMS = Stats(decodeMS)
	s.WallMS = Stats(wallMS)
	if totalDecodeSec > 0 {
		s.DecodeTokPerSec = float64(totalDecodeSteps) / totalDecodeSec
	}
	for k, xs := range resTokens {
		s.ResolutionTokens[k] = Stats(xs)
	}
	if includeRecords {
		s.Records = records
	}
	return s
}

func intSlice(xs []float64) []int {
	out := make([]int, len(xs))
	for i, v := range xs {
		out[i] = int(v)
	}
	return out
}

func buildGroups(in map[string]*groupAcc) map[string]GroupMetrics {
	out := make(map[string]GroupMetrics, len(in))
	for k, acc := range in {
		out[k] = acc.metrics()
	}
	return out
}

// SortedKeys returns sorted group keys for deterministic console output.
func SortedKeys(m map[string]GroupMetrics) []string {
	ks := make([]string, 0, len(m))
	for k := range m {
		ks = append(ks, k)
	}
	sort.Strings(ks)
	return ks
}
