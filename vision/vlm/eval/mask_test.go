package eval

import (
	"image"
	"image/color"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestEvaluateMaskExactPartialAndSoft(t *testing.T) {
	// 4x4 gt: top-left 2x2. pred: shifted one pixel right.
	gt := make([]float32, 16)
	pred := make([]float32, 16)
	for y := 0; y < 2; y++ {
		for x := 0; x < 2; x++ {
			gt[y*4+x] = 1
			pred[y*4+x+1] = 1
		}
	}
	m, err := EvaluateMask(pred, gt, 4, 4, MaskEvalOptions{})
	if err != nil {
		t.Fatalf("EvaluateMask partial: %v", err)
	}
	if m.Pixels != 16 || m.GTArea != 4 || m.PredArea != 4 || m.TP != 2 || m.FP != 2 || m.FN != 2 || m.TN != 10 {
		t.Fatalf("partial counts=%+v", m)
	}
	wantIoU := 2.0 / 6.0
	wantDice := 0.5
	if math.Abs(m.IoU-wantIoU) > 1e-9 || math.Abs(m.Dice-wantDice) > 1e-9 {
		t.Fatalf("partial iou=%.9f dice=%.9f want %.9f/%.9f", m.IoU, m.Dice, wantIoU, wantDice)
	}
	if math.Abs(m.Precision-0.5) > 1e-9 || math.Abs(m.Recall-0.5) > 1e-9 {
		t.Fatalf("partial precision=%.9f recall=%.9f", m.Precision, m.Recall)
	}
	if math.Abs(m.MAE-0.25) > 1e-9 {
		t.Fatalf("partial mae=%.9f want 0.25", m.MAE)
	}
	if m.BoundaryF1 != 1 || m.BoundaryPrecision != 1 || m.BoundaryRecall != 1 {
		t.Fatalf("partial boundary=%+v want perfect within tolerance 2", m)
	}

	// Exact match.
	exact, err := EvaluateMask(pred, pred, 4, 4, MaskEvalOptions{})
	if err != nil {
		t.Fatalf("EvaluateMask exact: %v", err)
	}
	if exact.IoU != 1 || exact.Dice != 1 || exact.MAE != 0 || exact.BoundaryF1 != 1 || exact.FP != 0 || exact.FN != 0 {
		t.Fatalf("exact=%+v", exact)
	}

	// Soft probabilities: MAE tracks continuous alpha even when binary IoU=0.
	softPred := []float32{0.5, 0.5, 0.5, 0.5}
	softGT := []float32{0, 0, 0, 0}
	soft, err := EvaluateMask(softPred, softGT, 2, 2, MaskEvalOptions{Threshold: 0.6})
	if err != nil {
		t.Fatalf("EvaluateMask soft: %v", err)
	}
	if soft.PredArea != 0 || soft.GTArea != 0 || soft.IoU != 1 {
		t.Fatalf("soft binary with threshold 0.6 should be empty/empty: %+v", soft)
	}
	if math.Abs(soft.MAE-0.5) > 1e-9 {
		t.Fatalf("soft mae=%.9f want 0.5", soft.MAE)
	}
}

func TestEvaluateMaskEmptyAndValidation(t *testing.T) {
	empty := make([]float32, 9)
	one := make([]float32, 9)
	one[4] = 1
	emptyM, err := EvaluateMask(empty, empty, 3, 3, MaskEvalOptions{})
	if err != nil {
		t.Fatalf("empty/empty: %v", err)
	}
	if emptyM.IoU != 1 || emptyM.Dice != 1 || emptyM.Precision != 1 || emptyM.Recall != 1 || emptyM.BoundaryF1 != 1 {
		t.Fatalf("empty/empty metrics=%+v", emptyM)
	}
	miss, err := EvaluateMask(empty, one, 3, 3, MaskEvalOptions{})
	if err != nil {
		t.Fatalf("empty pred: %v", err)
	}
	if miss.IoU != 0 || miss.Dice != 0 || miss.Recall != 0 || miss.BoundaryF1 != 0 {
		t.Fatalf("empty pred metrics=%+v", miss)
	}
	fp, err := EvaluateMask(one, empty, 3, 3, MaskEvalOptions{})
	if err != nil {
		t.Fatalf("empty gt: %v", err)
	}
	if fp.IoU != 0 || fp.Precision != 0 || fp.BoundaryF1 != 0 {
		t.Fatalf("empty gt metrics=%+v", fp)
	}

	nan := append([]float32(nil), one...)
	nan[0] = float32(math.NaN())
	if _, err := EvaluateMask(nan, one, 3, 3, MaskEvalOptions{}); err == nil || !strings.Contains(err.Error(), "prediction[0]") {
		t.Fatalf("NaN pred err=%v", err)
	}
	badGT := append([]float32(nil), one...)
	badGT[1] = 1.1
	if _, err := EvaluateMask(one, badGT, 3, 3, MaskEvalOptions{}); err == nil || !strings.Contains(err.Error(), "ground truth[1]") {
		t.Fatalf("out-of-range gt err=%v", err)
	}
	cases := []struct {
		name string
		call func() error
		want string
	}{
		{"bad-dims", func() error { _, e := EvaluateMask(empty, empty, 0, 3, MaskEvalOptions{}); return e }, "invalid dimensions"},
		{"bad-len", func() error { _, e := EvaluateMask(one, empty, 2, 2, MaskEvalOptions{}); return e }, "lengths"},
		{"neg-threshold", func() error { _, e := EvaluateMask(one, one, 3, 3, MaskEvalOptions{Threshold: -0.1}); return e }, "threshold"},
		{"nan-threshold", func() error { _, e := EvaluateMask(one, one, 3, 3, MaskEvalOptions{Threshold: math.NaN()}); return e }, "threshold"},
		{"big-threshold", func() error { _, e := EvaluateMask(one, one, 3, 3, MaskEvalOptions{Threshold: 1.5}); return e }, "threshold"},
		{"neg-tolerance", func() error { _, e := EvaluateMask(one, one, 3, 3, MaskEvalOptions{BoundaryTolerance: -1}); return e }, "tolerance"},
		{"nil-pred-image", func() error {
			_, e := EvaluateMaskImage(nil, &MaskImage{Width: 1, Height: 1, Probabilities: []float32{0}}, MaskEvalOptions{})
			return e
		}, "nil prediction"},
		{"nil-gt-image", func() error {
			_, e := EvaluateMaskImage(&MaskImage{Width: 1, Height: 1, Probabilities: []float32{0}}, nil, MaskEvalOptions{})
			return e
		}, "ground-truth"},
		{"size-mismatch", func() error {
			_, e := EvaluateMaskImage(
				&MaskImage{Width: 2, Height: 2, Probabilities: make([]float32, 4)},
				&MaskImage{Width: 1, Height: 4, Probabilities: make([]float32, 4)},
				MaskEvalOptions{})
			return e
		}, "!= ground truth"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			err := tc.call()
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("err=%v want containing %q", err, tc.want)
			}
		})
	}
}

func TestMaskBoundaryToleranceAndDistanceTransform(t *testing.T) {
	const w, h = 10, 10
	gt := make([]float32, w*h)
	pred := make([]float32, w*h)
	gt[1*w+1] = 1
	pred[1*w+5] = 1
	strict, err := EvaluateMask(pred, gt, w, h, MaskEvalOptions{BoundaryTolerance: 2})
	if err != nil {
		t.Fatalf("strict: %v", err)
	}
	if strict.BoundaryF1 != 0 {
		t.Fatalf("4px boundary distance should fail tolerance 2: %+v", strict)
	}
	loose, err := EvaluateMask(pred, gt, w, h, MaskEvalOptions{BoundaryTolerance: 4})
	if err != nil {
		t.Fatalf("loose: %v", err)
	}
	if loose.BoundaryF1 != 1 {
		t.Fatalf("4px boundary distance should pass tolerance 4: %+v", loose)
	}

	boundary := make([]bool, 25)
	boundary[2*5+2] = true
	dist := squaredDistanceTransform(boundary, 5, 5)
	if dist[2*5+2] != 0 || dist[2*5+3] != 1 || dist[0] != 8 {
		t.Fatalf("distance transform center=%v adj=%v corner=%v want 0/1/8",
			dist[2*5+2], dist[2*5+3], dist[0])
	}
}

func TestLoadMaskPNG(t *testing.T) {
	dir := t.TempDir()
	write := func(name string, img image.Image) string {
		t.Helper()
		p := filepath.Join(dir, name)
		f, err := os.Create(p)
		if err != nil {
			t.Fatal(err)
		}
		if err := png.Encode(f, img); err != nil {
			_ = f.Close()
			t.Fatal(err)
		}
		if err := f.Close(); err != nil {
			t.Fatal(err)
		}
		return p
	}
	gray := image.NewGray(image.Rect(0, 0, 2, 1))
	gray.SetGray(0, 0, color.Gray{Y: 0})
	gray.SetGray(1, 0, color.Gray{Y: 255})
	m, err := LoadMaskPNG(write("gray.png", gray))
	if err != nil {
		t.Fatalf("load gray: %v", err)
	}
	if m.Width != 2 || m.Height != 1 || m.Probabilities[0] != 0 || m.Probabilities[1] != 1 {
		t.Fatalf("gray mask=%+v", m)
	}

	alpha := image.NewNRGBA(image.Rect(0, 0, 2, 1))
	alpha.SetNRGBA(0, 0, color.NRGBA{R: 255, G: 0, B: 0, A: 0})
	alpha.SetNRGBA(1, 0, color.NRGBA{R: 255, G: 0, B: 0, A: 255})
	am, err := LoadMaskPNG(write("alpha.png", alpha))
	if err != nil {
		t.Fatalf("load alpha: %v", err)
	}
	if am.Probabilities[0] != 0 || am.Probabilities[1] != 1 {
		t.Fatalf("alpha mask=%v want [0 1]", am.Probabilities)
	}

	opaque := image.NewRGBA(image.Rect(0, 0, 2, 1))
	opaque.SetRGBA(0, 0, color.RGBA{R: 0, G: 0, B: 0, A: 255})
	opaque.SetRGBA(1, 0, color.RGBA{R: 255, G: 0, B: 0, A: 255})
	om, err := LoadMaskPNG(write("opaque.png", opaque))
	if err != nil {
		t.Fatalf("load opaque: %v", err)
	}
	if om.Probabilities[0] != 0 || om.Probabilities[1] != 1 {
		t.Fatalf("opaque mask=%v want [0 1]", om.Probabilities)
	}

	if _, err := LoadMaskPNG(""); err == nil || !strings.Contains(err.Error(), "empty") {
		t.Fatalf("empty path err=%v", err)
	}
	if _, err := LoadMaskPNG(filepath.Join(dir, "missing.png")); err == nil {
		t.Fatal("missing mask succeeded")
	}
	bad := filepath.Join(dir, "bad.png")
	if err := os.WriteFile(bad, []byte("not a png"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadMaskPNG(bad); err == nil {
		t.Fatal("invalid PNG succeeded")
	}
	if _, err := MaskFromImage(nil); err == nil {
		t.Fatal("MaskFromImage(nil) succeeded")
	}
}

func maskRect(w, h, x1, y1, x2, y2 int) *MaskImage {
	p := make([]float32, w*h)
	for y := y1; y < y2; y++ {
		for x := x1; x < x2; x++ {
			p[y*w+x] = 1
		}
	}
	return &MaskImage{Width: w, Height: h, Probabilities: p}
}

func TestEvaluateMaskInstancesOptimalMatching(t *testing.T) {
	gts := []*MaskImage{
		maskRect(8, 4, 0, 0, 2, 4),
		maskRect(8, 4, 5, 0, 8, 4),
	}
	// Predictions in reverse order: the optimum must pair by mask content,
	// independent of output order.
	preds := []*MaskImage{
		maskRect(8, 4, 5, 0, 8, 4),
		maskRect(8, 4, 0, 0, 2, 4),
	}
	res, err := EvaluateMaskInstances(preds, gts, MaskEvalOptions{})
	if err != nil {
		t.Fatalf("EvaluateMaskInstances: %v", err)
	}
	if res.PredInstances != 2 || res.GTInstances != 2 || res.Matched != 2 || res.TP != 2 || res.FP != 0 || res.FN != 0 {
		t.Fatalf("counts=%+v", res)
	}
	if res.Precision != 1 || res.Recall != 1 || res.F1 != 1 {
		t.Fatalf("prf=%+v", res)
	}
	if res.MeanIoU != 1 || res.MeanDice != 1 || res.MeanBoundaryF1 != 1 || res.MeanMAE != 0 {
		t.Fatalf("means=%+v", res)
	}
	if len(res.Matches) != 2 || res.Matches[0].Pred != 0 || res.Matches[0].GT != 1 || res.Matches[1].Pred != 1 || res.Matches[1].GT != 0 {
		t.Fatalf("matches=%+v", res.Matches)
	}
	if len(res.UnmatchedPreds) != 0 || len(res.UnmatchedGTs) != 0 {
		t.Fatalf("unmatched preds=%v gts=%v", res.UnmatchedPreds, res.UnmatchedGTs)
	}

	// One missed GT: means cover matched pairs only; recall penalizes the miss.
	missed, err := EvaluateMaskInstances(preds[1:], gts, MaskEvalOptions{})
	if err != nil {
		t.Fatalf("missed: %v", err)
	}
	if missed.Matched != 1 || missed.FN != 1 || missed.FP != 0 || missed.MissedGT != 1 || missed.ExtraPred != 0 {
		t.Fatalf("missed counts=%+v", missed)
	}
	if len(missed.UnmatchedGTs) != 1 || missed.UnmatchedGTs[0] != 1 {
		t.Fatalf("unmatched gts=%v want [1]", missed.UnmatchedGTs)
	}
	if math.Abs(missed.Precision-1) > 1e-9 || math.Abs(missed.Recall-0.5) > 1e-9 || math.Abs(missed.F1-2.0/3.0) > 1e-9 {
		t.Fatalf("missed prf=%+v", missed)
	}

	// One extra prediction disjoint from the GT: precision penalizes the FP.
	extra, err := EvaluateMaskInstances([]*MaskImage{preds[1], maskRect(8, 4, 4, 0, 5, 1)}, gts[:1], MaskEvalOptions{})
	if err != nil {
		t.Fatalf("extra: %v", err)
	}
	if extra.Matched != 1 || extra.FP != 1 || extra.FN != 0 || len(extra.UnmatchedPreds) != 1 || extra.UnmatchedPreds[0] != 1 {
		t.Fatalf("extra result=%+v", extra)
	}
	if math.Abs(extra.Precision-0.5) > 1e-9 || math.Abs(extra.Recall-1) > 1e-9 || math.Abs(extra.F1-2.0/3.0) > 1e-9 {
		t.Fatalf("extra prf=%+v", extra)
	}
}

func TestEvaluateMaskInstancesThresholdEmptyAndValidation(t *testing.T) {
	gt := maskRect(6, 4, 2, 0, 6, 4)
	pred := maskRect(6, 4, 0, 0, 4, 4)
	// IoU = 8/24 = 1/3.
	below, err := EvaluateMaskInstances([]*MaskImage{pred}, []*MaskImage{gt}, MaskEvalOptions{})
	if err != nil {
		t.Fatalf("below threshold: %v", err)
	}
	if below.Matched != 0 || below.FP != 1 || below.FN != 1 {
		t.Fatalf("below threshold result=%+v", below)
	}
	if below.Precision != 0 || below.Recall != 0 || below.F1 != 0 || below.MeanIoU != 0 {
		t.Fatalf("below threshold prf/means=%+v", below)
	}
	matched, err := EvaluateMaskInstances([]*MaskImage{pred}, []*MaskImage{gt}, MaskEvalOptions{MatchThreshold: 0.3})
	if err != nil {
		t.Fatalf("lower match threshold: %v", err)
	}
	if matched.Matched != 1 || math.Abs(matched.MeanIoU-1.0/3.0) > 1e-9 {
		t.Fatalf("lower match threshold result=%+v", matched)
	}

	empty, err := EvaluateMaskInstances(nil, nil, MaskEvalOptions{})
	if err != nil {
		t.Fatalf("empty both: %v", err)
	}
	if empty.PredInstances != 0 || empty.GTInstances != 0 || empty.Precision != 1 || empty.Recall != 1 || empty.F1 != 1 {
		t.Fatalf("empty both result=%+v", empty)
	}
	predOnly, err := EvaluateMaskInstances([]*MaskImage{gt}, nil, MaskEvalOptions{})
	if err != nil {
		t.Fatalf("pred only: %v", err)
	}
	if predOnly.FP != 1 || predOnly.Precision != 0 || predOnly.Recall != 0 || predOnly.F1 != 0 {
		t.Fatalf("pred only result=%+v", predOnly)
	}
	gtOnly, err := EvaluateMaskInstances(nil, []*MaskImage{gt}, MaskEvalOptions{})
	if err != nil {
		t.Fatalf("gt only: %v", err)
	}
	if gtOnly.FN != 1 || gtOnly.Precision != 0 || gtOnly.Recall != 0 || gtOnly.F1 != 0 {
		t.Fatalf("gt only result=%+v", gtOnly)
	}

	badOpts := []MaskEvalOptions{
		{MatchThreshold: -0.1},
		{MatchThreshold: 1.1},
		{MatchThreshold: math.NaN()},
		{MatchThreshold: math.Inf(1)},
	}
	for _, o := range badOpts {
		if _, err := EvaluateMaskInstances(nil, nil, o); err == nil || !strings.Contains(err.Error(), "match threshold") {
			t.Fatalf("opts %+v err=%v", o, err)
		}
	}
	if _, err := EvaluateMaskInstances([]*MaskImage{nil}, nil, MaskEvalOptions{}); err == nil || !strings.Contains(err.Error(), "nil") {
		t.Fatalf("nil pred err=%v", err)
	}
	if _, err := EvaluateMaskInstances(nil, []*MaskImage{nil}, MaskEvalOptions{}); err == nil || !strings.Contains(err.Error(), "nil") {
		t.Fatalf("nil gt err=%v", err)
	}
	if _, err := EvaluateMaskInstances(
		[]*MaskImage{maskRect(2, 2, 0, 0, 1, 1)},
		[]*MaskImage{maskRect(3, 2, 0, 0, 1, 1)}, MaskEvalOptions{}); err == nil || !strings.Contains(err.Error(), "want 3x2") {
		t.Fatalf("dim mismatch err=%v", err)
	}
	if _, err := EvaluateMaskInstances(
		[]*MaskImage{{Width: 2, Height: 2, Probabilities: []float32{0, 0}}}, nil, MaskEvalOptions{}); err == nil || !strings.Contains(err.Error(), "length") {
		t.Fatalf("length mismatch err=%v", err)
	}
	if _, err := EvaluateMaskInstances(
		[]*MaskImage{{Width: 2, Height: 2, Probabilities: []float32{0, 0, 0, 2}}}, nil, MaskEvalOptions{}); err == nil || !strings.Contains(err.Error(), "probability") {
		t.Fatalf("range error=%v", err)
	}
}

func TestAggregateMasksInstancesAndFailureSamples(t *testing.T) {
	mGood := MaskMetrics{Width: 4, Height: 4, Pixels: 16, Threshold: 0.5, BoundaryTolerance: 2,
		PredArea: 4, GTArea: 4, TP: 4, IoU: 0.98, Dice: 0.99, BoundaryF1: 1, MAE: 0.01}
	mGood2 := mGood
	mGood2.IoU = 0.96
	good := &MaskInstanceResult{
		PredInstances: 2, GTInstances: 2, Matched: 2, TP: 2,
		Precision: 1, Recall: 1, F1: 1, MeanIoU: 0.97, MeanDice: 0.985, MeanBoundaryF1: 1, MeanMAE: 0.01,
		Matches: []MaskInstanceMatch{
			{Pred: 0, GT: 0, Metrics: mGood},
			{Pred: 1, GT: 1, Metrics: mGood2},
		},
	}
	missed := &MaskInstanceResult{
		PredInstances: 1, GTInstances: 2, Matched: 1, MissedGT: 1, TP: 1, FN: 1,
		Precision: 1, Recall: 0.5, F1: 2.0 / 3.0, MeanIoU: 0.9, MeanDice: 0.95, MeanBoundaryF1: 0.9, MeanMAE: 0.02,
		Matches:      []MaskInstanceMatch{{Pred: 0, GT: 0, Metrics: mGood2}},
		UnmatchedGTs: []int{1},
	}
	extraPred := &MaskInstanceResult{
		PredInstances: 2, GTInstances: 1, Matched: 1, ExtraPred: 1, TP: 1, FP: 1,
		Precision: 0.5, Recall: 1, F1: 2.0 / 3.0, MeanIoU: 0.9, MeanDice: 0.95, MeanBoundaryF1: 0.9, MeanMAE: 0.02,
		Matches:        []MaskInstanceMatch{{Pred: 0, GT: 0, Metrics: mGood}},
		UnmatchedPreds: []int{1},
	}
	records := []MaskRecord{
		{ID: 1, File: "two.png", Task: "segmentation", GTMasks: 2, Masks: 2, Instances: good},
		{ID: 2, File: "missed.png", Task: "segmentation", GTMasks: 2, Masks: 1, Instances: missed},
		{ID: 3, File: "extra.png", Task: "segmentation", GTMasks: 1, Masks: 2, Instances: extraPred},
		{ID: 4, File: "err.png", Task: "matting", Error: "decode failed"},
	}
	sum := AggregateMasks("mask_instances", records, false)
	if sum.N != 4 || sum.Errors != 1 || sum.Failures != 3 {
		t.Fatalf("summary=%+v", sum)
	}
	if sum.PredInstances != 5 || sum.GTInstances != 5 || sum.InstanceTP != 4 || sum.InstanceFP != 1 || sum.InstanceFN != 1 {
		t.Fatalf("instance counts=%+v", sum)
	}
	if math.Abs(sum.InstancePrecision-0.8) > 1e-9 || math.Abs(sum.InstanceRecall-0.8) > 1e-9 || math.Abs(sum.InstanceF1-0.8) > 1e-9 {
		t.Fatalf("instance prf=%+v", sum)
	}
	if sum.IoU.N != 4 || sum.IoU.Mean < 0.9 {
		t.Fatalf("iou stats=%+v", sum.IoU)
	}
	got := SelectMaskFailureSamples("mask_instances", records, 2)
	cats := map[string]bool{}
	for _, s := range got {
		cats[s.Category] = true
	}
	for _, want := range []string{"error", "missed_gt_instance", "extra_pred_instance"} {
		if !cats[want] {
			t.Fatalf("missing failure category %q in %+v", want, got)
		}
	}
}

func TestAggregateMasksAndFailureSamples(t *testing.T) {
	good := &MaskMetrics{Width: 4, Height: 4, Pixels: 16, Threshold: 0.5, BoundaryTolerance: 2,
		PredArea: 4, GTArea: 4, TP: 4, IoU: 0.95, Dice: 0.97, BoundaryF1: 0.9, MAE: 0.01}
	low := &MaskMetrics{Width: 4, Height: 4, Pixels: 16, Threshold: 0.5, BoundaryTolerance: 2,
		PredArea: 4, GTArea: 4, TP: 1, FP: 3, FN: 3, IoU: 0.2, Dice: 0.25, BoundaryF1: 0.8, MAE: 0.05}
	boundary := &MaskMetrics{Width: 4, Height: 4, Pixels: 16, Threshold: 0.5, BoundaryTolerance: 2,
		PredArea: 4, GTArea: 4, TP: 3, FP: 1, FN: 1, IoU: 0.6, Dice: 0.75, BoundaryF1: 0.3, MAE: 0.02}
	alpha := &MaskMetrics{Width: 4, Height: 4, Pixels: 16, Threshold: 0.5, BoundaryTolerance: 2,
		PredArea: 4, GTArea: 4, TP: 4, IoU: 0.9, Dice: 0.95, BoundaryF1: 0.9, MAE: 0.2}
	emptyPred := &MaskMetrics{PredArea: 0, GTArea: 4, FN: 4, IoU: 0, Dice: 0, BoundaryF1: 0}
	emptyGTFP := &MaskMetrics{PredArea: 4, GTArea: 0, FP: 4, IoU: 0, Dice: 0, BoundaryF1: 0}
	records := []MaskRecord{
		{ID: 1, File: "good.png", Task: "segmentation", Metrics: good},
		{ID: 2, File: "err.png", Task: "matting", Error: "decode failed"},
		{ID: 3, File: "empty.png", Task: "segmentation", Metrics: emptyPred},
		{ID: 4, File: "emptygt.png", Task: "segmentation", Metrics: emptyGTFP},
		{ID: 5, File: "low.png", Task: "segmentation", Metrics: low},
		{ID: 6, File: "weak_boundary.png", Task: "segmentation", Metrics: boundary},
		{ID: 7, File: "alpha.png", Task: "matting", Metrics: alpha},
	}
	sum := AggregateMasks("mask_fixtures", records, true)
	if sum.N != 7 || sum.Errors != 1 || sum.EmptyPredImages != 1 || sum.EmptyGTImages != 1 || sum.Failures != 6 {
		t.Fatalf("summary counts=%+v", sum)
	}
	if sum.IoU.N != 6 || math.Abs(sum.IoU.Mean-(0.95+0+0+0.2+0.6+0.9)/6) > 1e-9 {
		t.Fatalf("iou stats=%+v", sum.IoU)
	}
	if len(sum.Records) != 7 {
		t.Fatalf("records=%d", len(sum.Records))
	}
	without := AggregateMasks("mask_fixtures", records, false)
	if without.Records != nil {
		t.Fatalf("includeRecords=false leaked %d records", len(without.Records))
	}
	if names := SortedMaskTaskNames(records); len(names) != 2 || names[0] != "matting" || names[1] != "segmentation" {
		t.Fatalf("task names=%v", names)
	}

	got := SelectMaskFailureSamples("mask_fixtures", records, 1)
	wantCats := []string{"error", "empty_prediction", "empty_gt_false_positive", "low_iou", "boundary_miss", "alpha_error"}
	if len(got) != len(wantCats) {
		t.Fatalf("samples=%d want %d: %+v", len(got), len(wantCats), got)
	}
	for i, want := range wantCats {
		if got[i].Category != want || got[i].Dataset != "mask_fixtures" || got[i].Reason == "" {
			t.Fatalf("sample[%d]=%+v want category %q", i, got[i], want)
		}
	}
	if got[0].CaseID != "2" || got[0].File != "err.png" || got[0].Error != "decode failed" {
		t.Fatalf("error sample=%+v", got[0])
	}
	if s := SelectMaskFailureSamples("d", records, 0); s != nil {
		t.Fatalf("limit=0 samples=%v want nil", s)
	}
	if s := SelectMaskFailureSamples("d", nil, 5); s != nil {
		t.Fatalf("nil records samples=%v", s)
	}
	again := SelectMaskFailureSamples("mask_fixtures", records, 1)
	for i := range got {
		if got[i] != again[i] {
			t.Fatalf("non-deterministic sample %d: %+v vs %+v", i, got[i], again[i])
		}
	}
}
