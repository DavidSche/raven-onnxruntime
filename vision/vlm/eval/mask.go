package eval

import (
	"fmt"
	"image"
	"image/png"
	"math"
	"os"
	"sort"
)

const (
	// DefaultMaskThreshold classifies alpha-matte probabilities into foreground.
	DefaultMaskThreshold = 0.5
	// DefaultMaskBoundaryTolerance is the Euclidean pixel tolerance used by the
	// boundary F-score, matching common segmentation/matting evaluation setups.
	DefaultMaskBoundaryTolerance = 2
	// DefaultMaskMatchThreshold is the minimum IoU required to pair one
	// predicted mask instance with one ground-truth mask instance.
	DefaultMaskMatchThreshold = 0.5
)

// MaskEvalOptions controls binary mask thresholding, boundary matching and
// multi-instance pairing. Zero values select DefaultMaskThreshold /
// DefaultMaskBoundaryTolerance / DefaultMaskMatchThreshold.
type MaskEvalOptions struct {
	Threshold         float64 `json:"threshold"`
	BoundaryTolerance int     `json:"boundary_tolerance"`
	MatchThreshold    float64 `json:"match_iou_threshold,omitempty"`
}

// DefaultMaskEvalOptions returns the standard threshold 0.5, boundary tolerance
// 2 px and instance match IoU threshold 0.5 used by capability and dataset
// reports.
func DefaultMaskEvalOptions() MaskEvalOptions {
	return MaskEvalOptions{
		Threshold:         DefaultMaskThreshold,
		BoundaryTolerance: DefaultMaskBoundaryTolerance,
		MatchThreshold:    DefaultMaskMatchThreshold,
	}
}

func (o MaskEvalOptions) normalized() (MaskEvalOptions, error) {
	if math.IsNaN(o.Threshold) || math.IsInf(o.Threshold, 0) || o.Threshold < 0 || o.Threshold > 1 {
		return MaskEvalOptions{}, fmt.Errorf("threshold %g must be a finite value in [0,1]", o.Threshold)
	}
	if o.BoundaryTolerance < 0 {
		return MaskEvalOptions{}, fmt.Errorf("boundary tolerance %d must be >= 0", o.BoundaryTolerance)
	}
	if math.IsNaN(o.MatchThreshold) || math.IsInf(o.MatchThreshold, 0) || o.MatchThreshold < 0 || o.MatchThreshold > 1 {
		return MaskEvalOptions{}, fmt.Errorf("match threshold %g must be a finite value in [0,1]", o.MatchThreshold)
	}
	if o.Threshold == 0 {
		o.Threshold = DefaultMaskThreshold
	}
	if o.BoundaryTolerance == 0 {
		o.BoundaryTolerance = DefaultMaskBoundaryTolerance
	}
	if o.MatchThreshold == 0 {
		o.MatchThreshold = DefaultMaskMatchThreshold
	}
	return o, nil
}

// MaskImage is a row-major [Height,Width] probability/alpha map in [0,1].
type MaskImage struct {
	Width         int
	Height        int
	Probabilities []float32
}

// LoadMaskPNG decodes a grayscale or alpha PNG into a MaskImage in [0,1].
// Grayscale images use the luminance channel; alpha-only images use alpha;
// RGBA/NRGBA images use alpha when non-opaque and the red channel otherwise.
func LoadMaskPNG(path string) (*MaskImage, error) {
	if path == "" {
		return nil, fmt.Errorf("mask eval: empty mask image path")
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("mask eval: open mask image %s: %w", path, err)
	}
	defer func() { _ = f.Close() }()
	img, err := png.Decode(f)
	if err != nil {
		return nil, fmt.Errorf("mask eval: decode mask image %s: %w", path, err)
	}
	m, err := MaskFromImage(img)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return m, nil
}

// MaskFromImage converts a decoded image into a MaskImage. It validates that
// the image has positive bounds and supports 8/16-bit grayscale, 8/16-bit
// alpha, and RGBA/NRGBA images (see LoadMaskPNG for channel semantics).
func MaskFromImage(img image.Image) (*MaskImage, error) {
	if img == nil {
		return nil, fmt.Errorf("mask eval: nil image")
	}
	b := img.Bounds()
	w, h := b.Dx(), b.Dy()
	if w <= 0 || h <= 0 {
		return nil, fmt.Errorf("mask eval: invalid image size %dx%d", w, h)
	}
	out := &MaskImage{Width: w, Height: h, Probabilities: make([]float32, w*h)}
	toFloat := func(v uint32, max uint32) float32 { return float32(float64(v) / float64(max)) }

	switch m := img.(type) {
	case *image.Gray:
		for y := 0; y < h; y++ {
			row := m.Pix[(y+b.Min.Y-m.Rect.Min.Y)*m.Stride+(b.Min.X-m.Rect.Min.X):]
			for x := 0; x < w; x++ {
				out.Probabilities[y*w+x] = toFloat(uint32(row[x]), 255)
			}
		}
	case *image.Gray16:
		for y := 0; y < h; y++ {
			off := (y+b.Min.Y-m.Rect.Min.Y)*m.Stride + (b.Min.X-m.Rect.Min.X)*2
			for x := 0; x < w; x++ {
				v := uint32(m.Pix[off+2*x])<<8 | uint32(m.Pix[off+2*x+1])
				out.Probabilities[y*w+x] = toFloat(v, 65535)
			}
		}
	case *image.Alpha:
		for y := 0; y < h; y++ {
			row := m.Pix[(y+b.Min.Y-m.Rect.Min.Y)*m.Stride+(b.Min.X-m.Rect.Min.X):]
			for x := 0; x < w; x++ {
				out.Probabilities[y*w+x] = toFloat(uint32(row[x]), 255)
			}
		}
	case *image.Alpha16:
		for y := 0; y < h; y++ {
			off := (y+b.Min.Y-m.Rect.Min.Y)*m.Stride + (b.Min.X-m.Rect.Min.X)*2
			for x := 0; x < w; x++ {
				v := uint32(m.Pix[off+2*x])<<8 | uint32(m.Pix[off+2*x+1])
				out.Probabilities[y*w+x] = toFloat(v, 65535)
			}
		}
	case *image.RGBA, *image.NRGBA:
		// In image.RGBA/NRGBA a pixel is always 4 bytes; use alpha if the mask
		// carries transparency, otherwise treat the red channel as gray.
		hasTransparency := false
		for y := 0; y < h && !hasTransparency; y++ {
			for x := 0; x < w; x++ {
				_, _, _, a := img.At(b.Min.X+x, b.Min.Y+y).RGBA()
				if a < 0xffff {
					hasTransparency = true
					break
				}
			}
		}
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				r, _, _, a := img.At(b.Min.X+x, b.Min.Y+y).RGBA()
				v := r
				if hasTransparency {
					v = a
				}
				out.Probabilities[y*w+x] = float32(v) / 65535
			}
		}
	default:
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				r, _, _, _ := img.At(b.Min.X+x, b.Min.Y+y).RGBA()
				out.Probabilities[y*w+x] = float32(r) / 65535
			}
		}
	}
	return out, nil
}

// MaskMetrics is one binary/soft mask comparison result. Boundary metrics use
// 4-connected boundary pixels and Euclidean distance tolerance.
type MaskMetrics struct {
	Width             int     `json:"width"`
	Height            int     `json:"height"`
	Pixels            int     `json:"pixels"`
	Threshold         float64 `json:"threshold"`
	BoundaryTolerance int     `json:"boundary_tolerance"`
	PredArea          int     `json:"pred_area"`
	GTArea            int     `json:"gt_area"`
	TP                int     `json:"tp"`
	FP                int     `json:"fp"`
	FN                int     `json:"fn"`
	TN                int     `json:"tn"`
	IoU               float64 `json:"iou"`
	Dice              float64 `json:"dice"`
	Precision         float64 `json:"precision"`
	Recall            float64 `json:"recall"`
	MAE               float64 `json:"mae"`
	BoundaryPrecision float64 `json:"boundary_precision"`
	BoundaryRecall    float64 `json:"boundary_recall"`
	BoundaryF1        float64 `json:"boundary_f1"`
}

// EvaluateMaskImage compares two same-size MaskImages.
func EvaluateMaskImage(pred, gt *MaskImage, opts MaskEvalOptions) (MaskMetrics, error) {
	if pred == nil || gt == nil {
		return MaskMetrics{}, fmt.Errorf("mask eval: nil prediction or ground-truth mask")
	}
	if pred.Width != gt.Width || pred.Height != gt.Height {
		return MaskMetrics{}, fmt.Errorf("mask eval: prediction %dx%d != ground truth %dx%d",
			pred.Width, pred.Height, gt.Width, gt.Height)
	}
	return EvaluateMask(pred.Probabilities, gt.Probabilities, pred.Width, pred.Height, opts)
}

// EvaluateMask computes foreground overlap and soft alpha metrics for two
// row-major [Height,Width] arrays in [0,1]. All values must be finite; empty
// masks are defined as IoU=1, Dice=1 when both sides are empty, and 0 when
// only one side is empty.
func EvaluateMask(pred, gt []float32, width, height int, opts MaskEvalOptions) (MaskMetrics, error) {
	if width <= 0 || height <= 0 {
		return MaskMetrics{}, fmt.Errorf("mask eval: invalid dimensions %dx%d", width, height)
	}
	n := width * height
	if len(pred) != n || len(gt) != n {
		return MaskMetrics{}, fmt.Errorf("mask eval: lengths pred=%d gt=%d want %d", len(pred), len(gt), n)
	}
	o, err := opts.normalized()
	if err != nil {
		return MaskMetrics{}, fmt.Errorf("mask eval: %w", err)
	}
	var m MaskMetrics
	m.Width, m.Height, m.Pixels = width, height, n
	m.Threshold, m.BoundaryTolerance = o.Threshold, o.BoundaryTolerance
	predBin := make([]bool, n)
	gtBin := make([]bool, n)
	absSum := 0.0
	for i := 0; i < n; i++ {
		p, g := pred[i], gt[i]
		pf, gf := float64(p), float64(g)
		if math.IsNaN(pf) || math.IsInf(pf, 0) || pf < 0 || pf > 1 {
			return MaskMetrics{}, fmt.Errorf("mask eval: prediction[%d]=%g is not a finite probability in [0,1]", i, p)
		}
		if math.IsNaN(gf) || math.IsInf(gf, 0) || gf < 0 || gf > 1 {
			return MaskMetrics{}, fmt.Errorf("mask eval: ground truth[%d]=%g is not a finite probability in [0,1]", i, g)
		}
		pb := pf >= o.Threshold
		gb := gf >= o.Threshold
		predBin[i], gtBin[i] = pb, gb
		switch {
		case pb && gb:
			m.TP++
		case pb && !gb:
			m.FP++
		case !pb && gb:
			m.FN++
		default:
			m.TN++
		}
		absSum += math.Abs(pf - gf)
	}
	m.PredArea = m.TP + m.FP
	m.GTArea = m.TP + m.FN
	union := m.TP + m.FP + m.FN
	if union == 0 {
		m.IoU, m.Dice, m.Precision, m.Recall = 1, 1, 1, 1
	} else {
		m.IoU = float64(m.TP) / float64(union)
		denom := m.PredArea + m.GTArea
		if denom > 0 {
			m.Dice = 2 * float64(m.TP) / float64(denom)
		}
		if m.PredArea > 0 {
			m.Precision = float64(m.TP) / float64(m.PredArea)
		} else if m.GTArea == 0 {
			m.Precision = 1
		}
		if m.GTArea > 0 {
			m.Recall = float64(m.TP) / float64(m.GTArea)
		} else if m.PredArea == 0 {
			m.Recall = 1
		}
	}
	m.MAE = absSum / float64(n)
	bp, br, bf1 := boundaryScores(predBin, gtBin, width, height, o.BoundaryTolerance)
	m.BoundaryPrecision, m.BoundaryRecall, m.BoundaryF1 = bp, br, bf1
	return m, nil
}

func boundaryScores(pred, gt []bool, w, h, tolerance int) (precision, recall, f1 float64) {
	pb := maskBoundary(pred, w, h)
	gb := maskBoundary(gt, w, h)
	pCount, gCount := 0, 0
	for i := range pb {
		if pb[i] {
			pCount++
		}
		if gb[i] {
			gCount++
		}
	}
	if pCount == 0 || gCount == 0 {
		if pCount == 0 && gCount == 0 {
			return 1, 1, 1
		}
		return 0, 0, 0
	}
	pToG := squaredDistanceTransform(gb, w, h)
	gToP := squaredDistanceTransform(pb, w, h)
	tol2 := float64(tolerance * tolerance)
	pHit, gHit := 0, 0
	for i := range pb {
		if pb[i] && pToG[i] <= tol2 {
			pHit++
		}
		if gb[i] && gToP[i] <= tol2 {
			gHit++
		}
	}
	precision = float64(pHit) / float64(pCount)
	recall = float64(gHit) / float64(gCount)
	if precision+recall > 0 {
		f1 = 2 * precision * recall / (precision + recall)
	}
	return precision, recall, f1
}

func maskBoundary(mask []bool, w, h int) []bool {
	out := make([]bool, len(mask))
	for y := 0; y < h; y++ {
		row := y * w
		for x := 0; x < w; x++ {
			i := row + x
			if !mask[i] {
				continue
			}
			if x == 0 || x == w-1 || y == 0 || y == h-1 ||
				!mask[i-1] || !mask[i+1] || !mask[i-w] || !mask[i+w] {
				out[i] = true
			}
		}
	}
	return out
}

// squaredDistanceTransform returns the squared Euclidean distance from every
// pixel to the nearest boundary pixel (0 for boundary pixels), using the
// separable Felzenszwalb & Huttenlocher lower-envelope algorithm.
func squaredDistanceTransform(boundary []bool, w, h int) []float64 {
	const inf = 1e12
	tmp := make([]float64, w*h)
	f := make([]float64, maxInt(w, h))
	d := make([]float64, maxInt(w, h))
	v := make([]int, maxInt(w, h))
	z := make([]float64, maxInt(w, h)+1)
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			if boundary[y*w+x] {
				f[x] = 0
			} else {
				f[x] = inf
			}
		}
		edt1D(f[:w], d[:w], v[:w], z[:w+1])
		copy(tmp[y*w:(y+1)*w], d[:w])
	}
	out := make([]float64, w*h)
	for x := 0; x < w; x++ {
		for y := 0; y < h; y++ {
			f[y] = tmp[y*w+x]
		}
		edt1D(f[:h], d[:h], v[:h], z[:h+1])
		for y := 0; y < h; y++ {
			out[y*w+x] = d[y]
		}
	}
	return out
}

func edt1D(f, d []float64, v []int, z []float64) {
	n := len(f)
	if n == 0 {
		return
	}
	k := 0
	v[0] = 0
	z[0] = math.Inf(-1)
	z[1] = math.Inf(1)
	for q := 1; q < n; q++ {
		for {
			p := v[k]
			s := ((f[q] + float64(q*q)) - (f[p] + float64(p*p))) / (2 * float64(q-p))
			if s > z[k] {
				k++
				v[k] = q
				z[k] = s
				z[k+1] = math.Inf(1)
				break
			}
			if k == 0 {
				v[0] = q
				z[0] = math.Inf(-1)
				z[1] = math.Inf(1)
				break
			}
			k--
		}
	}
	k = 0
	for q := 0; q < n; q++ {
		for z[k+1] < float64(q) {
			k++
		}
		delta := q - v[k]
		d[q] = float64(delta*delta) + f[v[k]]
	}
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}

// MaskInstanceMatch is one matched prediction/ground-truth mask instance pair.
// Metrics is the full binary/soft metrics for that pair under the evaluation
// options used for the run.
type MaskInstanceMatch struct {
	Pred    int         `json:"pred"`
	GT      int         `json:"gt"`
	Metrics MaskMetrics `json:"metrics"`
}

// MaskInstanceResult is the instance-level comparison for one image. Pairs are
// chosen by maximum-cardinality maximum-total-IoU matching (Hungarian) over
// pairs whose IoU meets MatchThreshold; matched pairs are sorted by predicted
// then ground-truth index, and unmatched indices are sorted ascending. Means
// cover matched pairs only; when both sides are empty Precision/Recall/F1 are
// 1, when only one side is empty they are 0.
type MaskInstanceResult struct {
	PredInstances  int                 `json:"pred_instances"`
	GTInstances    int                 `json:"gt_instances"`
	Matched        int                 `json:"matched"`
	MissedGT       int                 `json:"missed_gt"`
	ExtraPred      int                 `json:"extra_pred"`
	TP             int                 `json:"tp"`
	FP             int                 `json:"fp"`
	FN             int                 `json:"fn"`
	Precision      float64             `json:"precision"`
	Recall         float64             `json:"recall"`
	F1             float64             `json:"f1"`
	MeanIoU        float64             `json:"mean_iou"`
	MeanDice       float64             `json:"mean_dice"`
	MeanBoundaryF1 float64             `json:"mean_boundary_f1"`
	MeanMAE        float64             `json:"mean_mae"`
	Matches        []MaskInstanceMatch `json:"matches,omitempty"`
	UnmatchedPreds []int               `json:"unmatched_preds,omitempty"`
	UnmatchedGTs   []int               `json:"unmatched_gts,omitempty"`
}

func validateMaskMap(m *MaskImage, side string, idx int) error {
	if m == nil {
		return fmt.Errorf("mask eval: %s[%d] is nil", side, idx)
	}
	if m.Width <= 0 || m.Height <= 0 {
		return fmt.Errorf("mask eval: %s[%d] invalid dimensions %dx%d", side, idx, m.Width, m.Height)
	}
	n := m.Width * m.Height
	if len(m.Probabilities) != n {
		return fmt.Errorf("mask eval: %s[%d] length=%d want %d", side, idx, len(m.Probabilities), n)
	}
	for i, p := range m.Probabilities {
		f := float64(p)
		if math.IsNaN(f) || math.IsInf(f, 0) || f < 0 || f > 1 {
			return fmt.Errorf("mask eval: %s[%d][%d]=%g is not a finite probability in [0,1]", side, idx, i, p)
		}
	}
	return nil
}

func maskBinaryIoU(pred, gt *MaskImage, threshold float64) float64 {
	tp, fp, fn := 0, 0, 0
	for i := range pred.Probabilities {
		pb := float64(pred.Probabilities[i]) >= threshold
		gb := float64(gt.Probabilities[i]) >= threshold
		switch {
		case pb && gb:
			tp++
		case pb:
			fp++
		case gb:
			fn++
		}
	}
	union := tp + fp + fn
	if union == 0 {
		return 1
	}
	return float64(tp) / float64(union)
}

func maskInstancePRF(tp, fp, fn int) (precision, recall, f1 float64) {
	if tp == 0 && fp == 0 && fn == 0 {
		return 1, 1, 1
	}
	if tp+fp > 0 {
		precision = float64(tp) / float64(tp+fp)
	}
	if tp+fn > 0 {
		recall = float64(tp) / float64(tp+fn)
	}
	if precision+recall > 0 {
		f1 = 2 * precision * recall / (precision + recall)
	}
	return precision, recall, f1
}

// EvaluateMaskInstances matches predicted masks to ground-truth masks with an
// optimal assignment (maximize matched count, then total IoU) using pairs whose
// IoU meets opts.MatchThreshold, and computes instance-level precision/recall/
// F1 plus mean matched-pair metrics. Every mask must be non-nil, finite,
// in [0,1] and share the same dimensions; errors are fail-closed.
func EvaluateMaskInstances(preds, gts []*MaskImage, opts MaskEvalOptions) (MaskInstanceResult, error) {
	o, err := opts.normalized()
	if err != nil {
		return MaskInstanceResult{}, fmt.Errorf("mask eval: %w", err)
	}
	for i, g := range gts {
		if err := validateMaskMap(g, "ground truth", i); err != nil {
			return MaskInstanceResult{}, err
		}
	}
	for i, p := range preds {
		if err := validateMaskMap(p, "prediction", i); err != nil {
			return MaskInstanceResult{}, err
		}
	}
	checkDims := func(ms []*MaskImage, side string, w, h int) error {
		for i, m := range ms {
			if m.Width != w || m.Height != h {
				return fmt.Errorf("mask eval: %s[%d] is %dx%d, want %dx%d", side, i, m.Width, m.Height, w, h)
			}
		}
		return nil
	}
	if len(gts) > 0 {
		w, h := gts[0].Width, gts[0].Height
		if err := checkDims(gts, "ground truth", w, h); err != nil {
			return MaskInstanceResult{}, err
		}
		if err := checkDims(preds, "prediction", w, h); err != nil {
			return MaskInstanceResult{}, err
		}
	} else if len(preds) > 0 {
		w, h := preds[0].Width, preds[0].Height
		if err := checkDims(preds, "prediction", w, h); err != nil {
			return MaskInstanceResult{}, err
		}
	}

	np, ng := len(preds), len(gts)
	res := MaskInstanceResult{PredInstances: np, GTInstances: ng}
	if np > 0 && ng > 0 {
		n := maxInt(np, ng)
		weights := make([][]float64, n)
		// Cardinality bonus (n+1) strictly dominates any total IoU difference
		// (<= n), so the assignment maximizes matched count first and total IoU
		// second; pairs below MatchThreshold keep weight 0.
		bonus := float64(n + 1)
		for i := 0; i < n; i++ {
			weights[i] = make([]float64, n)
			if i >= np {
				continue
			}
			for j := 0; j < n; j++ {
				if j >= ng {
					continue
				}
				iou := maskBinaryIoU(preds[i], gts[j], o.Threshold)
				if iou >= o.MatchThreshold {
					weights[i][j] = bonus + iou
				}
			}
		}
		assign := hungarianAssign(weights)
		usedPred := make([]bool, np)
		usedGT := make([]bool, ng)
		for i := 0; i < np && i < len(assign); i++ {
			j := assign[i]
			if j < 0 || j >= ng || weights[i][j] <= 0 {
				continue
			}
			m, merr := EvaluateMaskImage(preds[i], gts[j], o)
			if merr != nil {
				return MaskInstanceResult{}, merr
			}
			res.Matches = append(res.Matches, MaskInstanceMatch{Pred: i, GT: j, Metrics: m})
			usedPred[i] = true
			usedGT[j] = true
		}
		sort.Slice(res.Matches, func(a, b int) bool {
			if res.Matches[a].Pred != res.Matches[b].Pred {
				return res.Matches[a].Pred < res.Matches[b].Pred
			}
			return res.Matches[a].GT < res.Matches[b].GT
		})
		for i := 0; i < np; i++ {
			if !usedPred[i] {
				res.UnmatchedPreds = append(res.UnmatchedPreds, i)
			}
		}
		for j := 0; j < ng; j++ {
			if !usedGT[j] {
				res.UnmatchedGTs = append(res.UnmatchedGTs, j)
			}
		}
	} else {
		for i := 0; i < np; i++ {
			res.UnmatchedPreds = append(res.UnmatchedPreds, i)
		}
		for j := 0; j < ng; j++ {
			res.UnmatchedGTs = append(res.UnmatchedGTs, j)
		}
	}
	res.Matched = len(res.Matches)
	res.MissedGT = len(res.UnmatchedGTs)
	res.ExtraPred = len(res.UnmatchedPreds)
	res.TP = res.Matched
	res.FP = res.ExtraPred
	res.FN = res.MissedGT
	res.Precision, res.Recall, res.F1 = maskInstancePRF(res.TP, res.FP, res.FN)
	if res.Matched > 0 {
		var sumIoU, sumDice, sumBF1, sumMAE float64
		for _, mt := range res.Matches {
			sumIoU += mt.Metrics.IoU
			sumDice += mt.Metrics.Dice
			sumBF1 += mt.Metrics.BoundaryF1
			sumMAE += mt.Metrics.MAE
		}
		n := float64(res.Matched)
		res.MeanIoU = sumIoU / n
		res.MeanDice = sumDice / n
		res.MeanBoundaryF1 = sumBF1 / n
		res.MeanMAE = sumMAE / n
	}
	return res, nil
}

// MaskRecord is one evaluated image/task pair in a mask evaluation run.
type MaskRecord struct {
	ID                int                 `json:"id,omitempty"`
	File              string              `json:"file"`
	Task              string              `json:"task"`
	Query             string              `json:"query,omitempty"`
	GTFile            string              `json:"gt_file"`
	GTMasks           int                 `json:"gt_masks,omitempty"`
	PredFile          string              `json:"pred_file,omitempty"`
	PredFiles         []string            `json:"pred_files,omitempty"`
	Width             int                 `json:"w"`
	Height            int                 `json:"h"`
	Threshold         float64             `json:"threshold"`
	BoundaryTolerance int                 `json:"boundary_tolerance"`
	MatchThreshold    float64             `json:"match_iou_threshold,omitempty"`
	Masks             int                 `json:"masks"`
	ManifestVerified  bool                `json:"manifest_verified"`
	Pass              bool                `json:"pass"`
	PassReason        string              `json:"pass_reason,omitempty"`
	Metrics           *MaskMetrics        `json:"metrics,omitempty"`
	Instances         *MaskInstanceResult `json:"instances,omitempty"`
	Content           string              `json:"content,omitempty"`
	Finish            string              `json:"finish_reason,omitempty"`
	Error             string              `json:"error,omitempty"`
	Generation        GenerationTrace     `json:"generation,omitempty"`
	WallMS            float64             `json:"wall_ms,omitempty"`
}

// MaskSummary aggregates mask records for one dataset or capability run.
// IoU/Dice/BoundaryF1/MAE are distributions over matched instance pairs when
// records carry Instances, or over the single best-pair metrics otherwise.
// Instance counts/precision/recall/F1 aggregate instance-level TP/FP/FN.
type MaskSummary struct {
	Dataset           string       `json:"dataset"`
	N                 int          `json:"n"`
	Errors            int          `json:"errors"`
	EmptyPredImages   int          `json:"empty_pred_images"`
	EmptyGTImages     int          `json:"empty_gt_images"`
	Failures          int          `json:"failures"`
	PredInstances     int          `json:"pred_instances"`
	GTInstances       int          `json:"gt_instances"`
	InstanceTP        int          `json:"instance_tp"`
	InstanceFP        int          `json:"instance_fp"`
	InstanceFN        int          `json:"instance_fn"`
	InstancePrecision float64      `json:"instance_precision"`
	InstanceRecall    float64      `json:"instance_recall"`
	InstanceF1        float64      `json:"instance_f1"`
	IoU               TokenStats   `json:"iou"`
	Dice              TokenStats   `json:"dice"`
	BoundaryF1        TokenStats   `json:"boundary_f1"`
	MAE               TokenStats   `json:"mae"`
	Records           []MaskRecord `json:"records,omitempty"`
}

// AggregateMasks computes mean/percentile mask metrics over successfully
// evaluated records. Failed records still count in N/Errors/Failures but do
// not contribute zero metrics to the averages. For instance-evaluated records,
// empty image counts use zero predicted/ground-truth instances; for legacy
// metrics-only records they use zero mask area.
func AggregateMasks(dataset string, records []MaskRecord, includeRecords bool) *MaskSummary {
	s := &MaskSummary{Dataset: dataset, N: len(records), Records: records}
	if !includeRecords {
		s.Records = nil
	}
	n := len(records)
	ious := make([]float64, 0, n)
	dices := make([]float64, 0, n)
	boundaries := make([]float64, 0, n)
	maes := make([]float64, 0, n)
	for _, rec := range records {
		if rec.Error != "" {
			s.Errors++
		}
		if rec.Metrics == nil && rec.Instances == nil {
			if rec.Error != "" {
				s.Failures++
			}
			continue
		}
		if rec.Instances != nil {
			inst := rec.Instances
			s.PredInstances += inst.PredInstances
			s.GTInstances += inst.GTInstances
			s.InstanceTP += inst.TP
			s.InstanceFP += inst.FP
			s.InstanceFN += inst.FN
			for _, mt := range inst.Matches {
				ious = append(ious, mt.Metrics.IoU)
				dices = append(dices, mt.Metrics.Dice)
				boundaries = append(boundaries, mt.Metrics.BoundaryF1)
				maes = append(maes, mt.Metrics.MAE)
			}
		} else {
			m := rec.Metrics
			ious = append(ious, m.IoU)
			dices = append(dices, m.Dice)
			boundaries = append(boundaries, m.BoundaryF1)
			maes = append(maes, m.MAE)
		}
		if rec.Metrics != nil {
			if rec.Metrics.PredArea == 0 {
				s.EmptyPredImages++
			}
			if rec.Metrics.GTArea == 0 {
				s.EmptyGTImages++
			}
		} else if rec.Instances != nil {
			if rec.Instances.PredInstances == 0 {
				s.EmptyPredImages++
			}
			if rec.Instances.GTInstances == 0 {
				s.EmptyGTImages++
			}
		}
		if category, _ := classifyMaskFailure(rec); rec.Error != "" || category != "" {
			s.Failures++
		}
	}
	s.InstancePrecision, s.InstanceRecall, s.InstanceF1 = maskInstancePRF(s.InstanceTP, s.InstanceFP, s.InstanceFN)
	s.IoU = Stats(ious)
	s.Dice = Stats(dices)
	s.BoundaryF1 = Stats(boundaries)
	s.MAE = Stats(maes)
	return s
}

// SelectMaskFailureSamples deterministically classifies mask records into
// mutually exclusive failure categories and keeps at most limitPerCategory
// samples per category. Priority: error, empty_prediction,
// empty_gt_false_positive, low_iou, boundary_miss, alpha_error.
func SelectMaskFailureSamples(dataset string, records []MaskRecord, limitPerCategory int) []FailureSample {
	if limitPerCategory <= 0 || len(records) == 0 {
		return nil
	}
	counts := map[string]int{}
	out := make([]FailureSample, 0, len(records))
	for _, rec := range records {
		category, reason := classifyMaskFailure(rec)
		if category == "" || counts[category] >= limitPerCategory {
			continue
		}
		counts[category]++
		out = append(out, FailureSample{
			Category:        category,
			Dataset:         dataset,
			CaseID:          fmt.Sprintf("%d", rec.ID),
			File:            rec.File,
			Reason:          reason,
			Error:           rec.Error,
			FinishReason:    rec.Finish,
			ResponsePreview: TruncatePreview(rec.Content, 240),
		})
	}
	return out
}

func classifyMaskFailure(rec MaskRecord) (category, reason string) {
	if rec.Error != "" {
		return "error", "generation or mask decode error"
	}
	if inst := rec.Instances; inst != nil {
		switch {
		case inst.GTInstances > 0 && inst.PredInstances == 0:
			return "empty_prediction", fmt.Sprintf("gt_instances=%d pred_instances=0", inst.GTInstances)
		case inst.GTInstances == 0 && inst.PredInstances > 0:
			return "empty_gt_false_positive", fmt.Sprintf("gt_instances=0 pred_instances=%d", inst.PredInstances)
		case inst.Matched < inst.GTInstances:
			return "missed_gt_instance", fmt.Sprintf("matched=%d/%d extra_pred=%d", inst.Matched, inst.GTInstances, inst.ExtraPred)
		case inst.Matched < inst.PredInstances:
			return "extra_pred_instance", fmt.Sprintf("matched=%d/%d extra_pred=%d", inst.Matched, inst.PredInstances, inst.ExtraPred)
		case inst.Matched == 0 && inst.GTInstances == 0 && inst.PredInstances == 0:
			return "", ""
		case inst.MeanIoU < 0.5:
			return "low_iou", fmt.Sprintf("mean_iou=%.4f mean_dice=%.4f mean_boundary_f1=%.4f", inst.MeanIoU, inst.MeanDice, inst.MeanBoundaryF1)
		case inst.MeanBoundaryF1 < 0.5:
			return "boundary_miss", fmt.Sprintf("mean_iou=%.4f mean_boundary_f1=%.4f", inst.MeanIoU, inst.MeanBoundaryF1)
		case inst.MeanMAE > 0.1:
			return "alpha_error", fmt.Sprintf("mean_mae=%.4f mean_iou=%.4f", inst.MeanMAE, inst.MeanIoU)
		default:
			return "", ""
		}
	}
	m := rec.Metrics
	if m == nil {
		return "error", "no mask metrics recorded"
	}
	switch {
	case m.PredArea == 0 && m.GTArea > 0:
		return "empty_prediction", fmt.Sprintf("gt_area=%d pred_area=0", m.GTArea)
	case m.GTArea == 0 && m.PredArea > 0:
		return "empty_gt_false_positive", fmt.Sprintf("gt_area=0 pred_area=%d", m.PredArea)
	case m.IoU < 0.5:
		return "low_iou", fmt.Sprintf("iou=%.4f dice=%.4f boundary_f1=%.4f", m.IoU, m.Dice, m.BoundaryF1)
	case m.BoundaryF1 < 0.5:
		return "boundary_miss", fmt.Sprintf("iou=%.4f boundary_f1=%.4f", m.IoU, m.BoundaryF1)
	case m.MAE > 0.1:
		return "alpha_error", fmt.Sprintf("mae=%.4f iou=%.4f", m.MAE, m.IoU)
	default:
		return "", ""
	}
}

// SortedMaskTaskNames returns sorted unique task names from mask records.
func SortedMaskTaskNames(records []MaskRecord) []string {
	seen := map[string]bool{}
	var out []string
	for _, rec := range records {
		if rec.Task != "" && !seen[rec.Task] {
			seen[rec.Task] = true
			out = append(out, rec.Task)
		}
	}
	sort.Strings(out)
	return out
}
