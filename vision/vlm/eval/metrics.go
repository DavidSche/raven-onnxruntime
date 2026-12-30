package eval

import (
	"math"
	"sort"
)

// IOUTh is the detection benchmark box matching threshold (IoU >= 0.50).
const IOUTh = 0.5

// IOU computes intersection-over-union for pixel xyxy boxes. It mirrors the
// reference metrics.iou implementation, including its +1 pixel convention.
func IOU(a, b [4]float64) float64 {
	ix1 := math.Max(a[0], b[0])
	iy1 := math.Max(a[1], b[1])
	ix2 := math.Min(a[2], b[2])
	iy2 := math.Min(a[3], b[3])
	iw := math.Max(0, ix2-ix1+1)
	ih := math.Max(0, iy2-iy1+1)
	inter := iw * ih
	areaA := math.Max(0, a[2]-a[0]+1) * math.Max(0, a[3]-a[1]+1)
	areaB := math.Max(0, b[2]-b[0]+1) * math.Max(0, b[3]-b[1]+1)
	union := areaA + areaB - inter
	if union <= 0 {
		return 0
	}
	return inter / union
}

// Pair is a (prediction index, ground-truth index) match.
type Pair struct {
	Pred int     `json:"pred"`
	GT   int     `json:"gt"`
	IOU  float64 `json:"iou"`
}

// MatchPairs reproduces the reference greedy matcher: iterate predictions in
// output order, assign each to the unused GT with the highest positive IoU.
func MatchPairs(pred, gt [][4]float64, th float64) []Pair {
	used := make([]bool, len(gt))
	var pairs []Pair
	for i, p := range pred {
		best := -1
		bestIoU := 0.0
		for j, g := range gt {
			if used[j] {
				continue
			}
			v := IOU(p, g)
			if v > bestIoU {
				best = j
				bestIoU = v
			}
		}
		if best >= 0 && bestIoU >= th {
			used[best] = true
			pairs = append(pairs, Pair{Pred: i, GT: best, IOU: bestIoU})
		}
	}
	return pairs
}

func hungarianAssign(weight [][]float64) []int {
	n := len(weight)
	if n == 0 {
		return nil
	}
	m := len(weight[0])
	u := make([]float64, n+1)
	v := make([]float64, m+1)
	p := make([]int, m+1)
	way := make([]int, m+1)
	for i := 1; i <= n; i++ {
		p[0] = i
		j0 := 0
		minv := make([]float64, m+1)
		used := make([]bool, m+1)
		for j := 1; j <= m; j++ {
			minv[j] = math.Inf(1)
		}
		for {
			used[j0] = true
			i0 := p[j0]
			delta := math.Inf(1)
			j1 := 0
			for j := 1; j <= m; j++ {
				if used[j] {
					continue
				}
				cur := -weight[i0-1][j-1] - u[i0] - v[j]
				if cur < minv[j] {
					minv[j] = cur
					way[j] = j0
				}
				if minv[j] < delta {
					delta = minv[j]
					j1 = j
				}
			}
			for j := 0; j <= m; j++ {
				if used[j] {
					u[p[j]] += delta
					v[j] -= delta
				} else if j > 0 {
					minv[j] -= delta
				}
			}
			j0 = j1
			if p[j0] == 0 {
				break
			}
		}
		for {
			j1 := way[j0]
			p[j0] = p[j1]
			j0 = j1
			if j0 == 0 {
				break
			}
		}
	}
	ans := make([]int, n)
	for j := 1; j <= m; j++ {
		if p[j] > 0 {
			ans[p[j]-1] = j - 1
		}
	}
	return ans
}

// MatchPairsOpt computes a maximum-cardinality matching that maximizes total
// IoU (Hungarian assignment on a square padded matrix). It removes the greedy
// matcher's dependence on prediction output order.
func MatchPairsOpt(pred, gt [][4]float64, th float64) []Pair {
	if len(pred) == 0 || len(gt) == 0 {
		return nil
	}
	n := len(pred)
	if len(gt) > n {
		n = len(gt)
	}
	w := make([][]float64, n)
	for i := range w {
		w[i] = make([]float64, n)
		for j := range w[i] {
			if i < len(pred) && j < len(gt) {
				v := IOU(pred[i], gt[j])
				if v >= th {
					w[i][j] = v
				}
			}
		}
	}
	assign := hungarianAssign(w)
	var pairs []Pair
	for i := 0; i < len(pred) && i < len(assign); i++ {
		j := assign[i]
		if j >= 0 && j < len(gt) {
			v := IOU(pred[i], gt[j])
			if v >= th {
				pairs = append(pairs, Pair{Pred: i, GT: j, IOU: v})
			}
		}
	}
	sort.Slice(pairs, func(a, b int) bool {
		if pairs[a].Pred != pairs[b].Pred {
			return pairs[a].Pred < pairs[b].Pred
		}
		return pairs[a].GT < pairs[b].GT
	})
	return pairs
}

// PRF holds one precision/recall/F1 point.
type PRF struct {
	TP        int     `json:"tp"`
	FP        int     `json:"fp"`
	FN        int     `json:"fn"`
	Precision float64 `json:"precision"`
	Recall    float64 `json:"recall"`
	F1        float64 `json:"f1"`
}

// MakePRF computes precision/recall/F1 from TP/FP/FN counts. It mirrors the
// reference prf() including recall=1.0 when there are no GT boxes but no FPs.
func MakePRF(tp, fp, fn int) PRF {
	p := 0.0
	if tp+fp > 0 {
		p = float64(tp) / float64(tp+fp)
	}
	r := 1.0
	if tp+fn > 0 {
		r = float64(tp) / float64(tp+fn)
	} else if fp > 0 {
		r = 0.0
	}
	f := 0.0
	if p+r > 0 {
		f = 2 * p * r / (p + r)
	}
	return PRF{TP: tp, FP: fp, FN: fn, Precision: p, Recall: r, F1: f}
}

// MatchResult holds both matching conventions for one image.
type MatchResult struct {
	Greedy        PRF     `json:"greedy"`
	Optimal       PRF     `json:"optimal"`
	GreedyPairs   []Pair  `json:"greedy_pairs,omitempty"`
	OptimalPairs  []Pair  `json:"optimal_pairs,omitempty"`
	GreedyMeanIoU float64 `json:"greedy_mean_iou"`
	OptMeanIoU    float64 `json:"optimal_mean_iou"`
}

func meanIoU(pairs []Pair) float64 {
	if len(pairs) == 0 {
		return 0
	}
	sum := 0.0
	for _, p := range pairs {
		sum += p.IOU
	}
	return sum / float64(len(pairs))
}

// EvaluateImage matches one image's prediction boxes against GT boxes using
// both the greedy reference matcher and the order-independent optimum matcher.
func EvaluateImage(pred, gt [][4]float64, th float64) MatchResult {
	gp := MatchPairs(pred, gt, th)
	op := MatchPairsOpt(pred, gt, th)
	return MatchResult{
		Greedy:        MakePRF(len(gp), len(pred)-len(gp), len(gt)-len(gp)),
		Optimal:       MakePRF(len(op), len(pred)-len(op), len(gt)-len(op)),
		GreedyPairs:   gp,
		OptimalPairs:  op,
		GreedyMeanIoU: meanIoU(gp),
		OptMeanIoU:    meanIoU(op),
	}
}

// Percentiles computes linear-interpolated percentiles (numpy default),
// matching the reference percentiles() helper.
func Percentiles(xs []float64, ps []float64) map[int]float64 {
	out := make(map[int]float64, len(ps))
	if len(xs) == 0 {
		for _, p := range ps {
			out[int(p)] = 0
		}
		return out
	}
	sorted := append([]float64(nil), xs...)
	sort.Float64s(sorted)
	for _, p := range ps {
		k := float64(len(sorted)-1) * p / 100.0
		f := int(k)
		if f < 0 {
			f = 0
		}
		if f >= len(sorted) {
			f = len(sorted) - 1
		}
		c := f + 1
		if c > len(sorted)-1 {
			c = len(sorted) - 1
		}
		out[int(p)] = sorted[f] + (sorted[c]-sorted[f])*(k-float64(f))
	}
	return out
}
