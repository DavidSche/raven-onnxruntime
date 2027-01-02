package protocoleval

import (
	"fmt"
	"math"
	"sort"
	"strings"

	"github.com/DavidSche/raven-onnxruntime/vision/vlm/eval"
	"github.com/DavidSche/raven-onnxruntime/vision/wevisone"
)

const (
	bucketZero   = "0"
	bucketOne    = "1"
	bucketTwo5   = "2-5"
	bucketAbove5 = ">5"
)

var bucketOrder = []string{bucketZero, bucketOne, bucketTwo5, bucketAbove5}

type boxAgg struct {
	tp     int
	fp     int
	fn     int
	iouSum float64
}

func (a *boxAgg) add(pairs []eval.Pair, predN, gtN int) {
	a.tp += len(pairs)
	fp := predN - len(pairs)
	fn := gtN - len(pairs)
	if fp > 0 {
		a.fp += fp
	}
	if fn > 0 {
		a.fn += fn
	}
	for _, p := range pairs {
		a.iouSum += p.IOU
	}
}

func (a boxAgg) result(threshold float64) BoxThresholdResult {
	precision := ratio(a.tp, a.tp+a.fp)
	recall := ratio(a.tp, a.tp+a.fn)
	f1 := 0.0
	if precision+recall > 0 {
		f1 = 2 * precision * recall / (precision + recall)
	}
	meanIOU := 0.0
	if a.tp > 0 {
		meanIOU = a.iouSum / float64(a.tp)
	}
	return BoxThresholdResult{
		Threshold: threshold,
		TP:        a.tp,
		FP:        a.fp,
		FN:        a.fn,
		Precision: precision,
		Recall:    recall,
		F1:        f1,
		MeanIOU:   meanIOU,
	}
}

type recallAgg struct {
	gt      int
	matched int
}

func (a recallAgg) result(threshold float64) RecallMetric {
	return RecallMetric{
		Threshold: threshold,
		GT:        a.gt,
		Matched:   a.matched,
		Recall:    ratio(a.matched, a.gt),
	}
}

type countAgg struct {
	cases       int
	exact       int
	absErr      int
	empty       int
	falseAlarms int
	boxes       []boxAgg
}

// Evaluate recomputes all protocol metrics for cases. It fails closed on
// invalid configuration, duplicate/empty case IDs, out-of-range coordinates or
// malformed normalized boxes.
func Evaluate(cases []Case, cfg Config) (*Result, error) {
	if err := validateConfig(cfg); err != nil {
		return nil, err
	}
	if len(cases) == 0 {
		return nil, fmt.Errorf("protocoleval: no cases")
	}
	if err := validateCases(cases, cfg); err != nil {
		return nil, err
	}
	cfg = cloneConfig(cfg)
	thresholds := cfg.BoxIoUThresholds
	summary := Summary{
		Cases:                len(cases),
		TaskCounts:           make(map[string]int),
		SmallObjectAreaRatio: cfg.SmallObjectAreaRatio,
		DenseGTThreshold:     cfg.DenseGTThreshold,
	}
	results := make([]CaseResult, 0, len(cases))
	globalBoxes := make([]boxAgg, len(thresholds))
	ocrBoxes := make([]boxAgg, len(thresholds))
	smallRecall := make([]recallAgg, len(thresholds))
	denseRecall := make([]recallAgg, len(thresholds))
	bucketAggs := make(map[string]*countAgg, len(bucketOrder))
	for _, label := range bucketOrder {
		bucketAggs[label] = &countAgg{boxes: make([]boxAgg, len(thresholds))}
	}

	var syntaxOK int
	var emptyPreds int
	var noTargetFalseAlarms int
	var objPresenceMatches int
	var objCountMatches int
	var objExpectedPredicted int
	var objFalsePositives int
	var coordMatches int
	var coordTotal int
	var countExact int
	var countAbsSum int
	var ocrCases int
	var ocrExact int
	var ocrCERSum float64

	for _, c := range cases {
		lowerTask := strings.ToLower(strings.TrimSpace(c.Task))
		objectCase := !isNarrativeTask(lowerTask)
		ocrCase := isOCRTask(lowerTask)

		items := wevisone.ParseTaskItems(c.Response)
		predCount := len(items)
		if c.PredictedCount != nil {
			predCount = *c.PredictedCount
		}
		syntaxOKCase := wevisone.ResponseSyntaxOK(c.Response)
		expectedOBJ := deriveExpectedOBJ(c, lowerTask)
		predictedOBJ := CountOBJTokens(c.Response)
		expectedCoords := expectedCoordinates(c)
		predictedCoords := ExtractCoordinateTokens(wevisone.CleanResponse(c.Response))
		if expectedCoords == nil {
			expectedCoords = make([]int, 0)
		}
		if predictedCoords == nil {
			predictedCoords = make([]int, 0)
		}
		coordHit, coordN := coordinateMatches(expectedCoords, predictedCoords)
		coordRate := 1.0
		if coordN > 0 {
			coordRate = float64(coordHit) / float64(coordN)
		}

		gtPixels := make([][4]float64, 0, len(c.GTBoxes))
		smallGT := make([]bool, len(c.GTBoxes))
		for i, gt := range c.GTBoxes {
			gtPixels = append(gtPixels, [4]float64{
				gt.Box[0] * float64(c.ImageWidth),
				gt.Box[1] * float64(c.ImageHeight),
				gt.Box[2] * float64(c.ImageWidth),
				gt.Box[3] * float64(c.ImageHeight),
			})
			smallGT[i] = normalizedArea(gt.Box) <= cfg.SmallObjectAreaRatio
		}
		predPixels := make([][4]float64, 0, predCount)
		for _, item := range items {
			if item.ItemKind() != "box" {
				continue
			}
			predPixels = append(predPixels, [4]float64{
				item.Box[0] * float64(c.ImageWidth),
				item.Box[1] * float64(c.ImageHeight),
				item.Box[2] * float64(c.ImageWidth),
				item.Box[3] * float64(c.ImageHeight),
			})
		}

		isDense := objectCase && c.GTCount > cfg.DenseGTThreshold
		caseBoxMetrics := make([]BoxThresholdResult, len(thresholds))
		for ti, th := range thresholds {
			pairs := eval.MatchPairs(predPixels, gtPixels, th)
			var agg boxAgg
			agg.add(pairs, len(predPixels), len(gtPixels))
			caseBoxMetrics[ti] = agg.result(th)
			globalBoxes[ti].add(pairs, len(predPixels), len(gtPixels))
			if ocrCase {
				ocrBoxes[ti].add(pairs, len(predPixels), len(gtPixels))
			}
			if objectCase {
				bucket := bucketAggs[bucketLabel(c.GTCount)]
				bucket.boxes[ti].add(pairs, len(predPixels), len(gtPixels))
			}
			matchedGT := make(map[int]bool, len(pairs))
			for _, p := range pairs {
				matchedGT[p.GT] = true
			}
			for gi := range c.GTBoxes {
				if smallGT[gi] {
					smallRecall[ti].gt++
					if matchedGT[gi] {
						smallRecall[ti].matched++
					}
				}
				if isDense {
					denseRecall[ti].gt++
					if matchedGT[gi] {
						denseRecall[ti].matched++
					}
				}
			}
		}

		var ocrResult *OCRResult
		if ocrCase {
			predText := predictedOCRText(c, lowerTask, items)
			r := EvaluateOCR(c.GTText, predText)
			ocrResult = &r
			ocrCases++
			if r.Exact {
				ocrExact++
			}
			ocrCERSum += r.CER
		}

		summary.TaskCounts[c.Task]++
		if syntaxOKCase {
			syntaxOK++
		}
		if objectCase {
			summary.ObjectCases++
			if predCount == 0 {
				emptyPreds++
			}
			if c.GTCount == 0 {
				summary.NoTargetCases++
				if predCount > 0 {
					noTargetFalseAlarms++
				}
			}
			summary.CountCases++
			if predCount == c.GTCount {
				countExact++
			}
			countAbsSum += absInt(predCount - c.GTCount)
			bucket := bucketAggs[bucketLabel(c.GTCount)]
			bucket.cases++
			if predCount == c.GTCount {
				bucket.exact++
			}
			bucket.absErr += absInt(predCount - c.GTCount)
			if predCount == 0 {
				bucket.empty++
			}
			if c.GTCount == 0 && predCount > 0 {
				bucket.falseAlarms++
			}
		}
		summary.OBJCases++
		if (expectedOBJ > 0) == (predictedOBJ > 0) {
			objPresenceMatches++
		}
		if expectedOBJ == predictedOBJ {
			objCountMatches++
		}
		if expectedOBJ > 0 {
			summary.OBJExpectedCases++
			if predictedOBJ > 0 {
				objExpectedPredicted++
			}
		} else {
			summary.OBJNoExpectedCases++
			if predictedOBJ > 0 {
				objFalsePositives++
			}
		}
		if coordN > 0 {
			summary.CoordinateCases++
			coordMatches += coordHit
			coordTotal += coordN
		}

		results = append(results, CaseResult{
			ID:                   c.ID,
			Task:                 c.Task,
			SyntaxOK:             syntaxOKCase,
			ObjectCase:           objectCase,
			GTCount:              c.GTCount,
			PredCount:            predCount,
			EmptyPrediction:      predCount == 0,
			FalseAlarm:           objectCase && c.GTCount == 0 && predCount > 0,
			CountAbsError:        absInt(predCount - c.GTCount),
			ExpectedOBJCount:     expectedOBJ,
			PredictedOBJCount:    predictedOBJ,
			OBJPresenceMatch:     (expectedOBJ > 0) == (predictedOBJ > 0),
			OBJCountMatch:        expectedOBJ == predictedOBJ,
			ExpectedCoordinates:  expectedCoords,
			PredictedCoordinates: predictedCoords,
			CoordinateMatches:    coordHit,
			CoordinateTotal:      coordN,
			CoordinateMatchRate:  coordRate,
			BoxMetrics:           caseBoxMetrics,
			OCR:                  ocrResult,
		})
	}

	summary.SyntaxOKRate = ratio(syntaxOK, summary.Cases)
	summary.EmptyPredictionRate = ratio(emptyPreds, summary.ObjectCases)
	summary.NoTargetFalseAlarms = noTargetFalseAlarms
	summary.NoTargetFalseAlarmRate = ratio(noTargetFalseAlarms, summary.NoTargetCases)
	summary.OBJPresenceAccuracy = ratio(objPresenceMatches, summary.OBJCases)
	summary.OBJCountExactRate = ratio(objCountMatches, summary.OBJCases)
	summary.OBJExpectedPredictedRate = ratio(objExpectedPredicted, summary.OBJExpectedCases)
	summary.OBJFalsePositiveRate = ratio(objFalsePositives, summary.OBJNoExpectedCases)
	summary.CoordinateTokenMatches = coordMatches
	summary.CoordinateTokenTotal = coordTotal
	summary.CoordinateTokenMatchRate = ratio(coordMatches, coordTotal)
	summary.CountExactRate = ratio(countExact, summary.CountCases)
	if summary.CountCases > 0 {
		summary.CountMAE = float64(countAbsSum) / float64(summary.CountCases)
	}
	summary.SmallObjectRecall = make([]RecallMetric, len(thresholds))
	summary.DenseRecall = make([]RecallMetric, len(thresholds))
	summary.BoxMetrics = make([]BoxThresholdResult, len(thresholds))
	summary.OCRBoxMetrics = make([]BoxThresholdResult, len(thresholds))
	for ti, th := range thresholds {
		summary.SmallObjectRecall[ti] = smallRecall[ti].result(th)
		summary.DenseRecall[ti] = denseRecall[ti].result(th)
		summary.BoxMetrics[ti] = globalBoxes[ti].result(th)
		summary.OCRBoxMetrics[ti] = ocrBoxes[ti].result(th)
	}
	summary.OCRCases = ocrCases
	summary.OCRExactRate = ratio(ocrExact, ocrCases)
	if ocrCases > 0 {
		summary.OCRMeanCER = ocrCERSum / float64(ocrCases)
	}
	summary.CountBuckets = make([]CountBucket, 0, len(bucketOrder))
	for _, label := range bucketOrder {
		agg := bucketAggs[label]
		boxMetrics := make([]BoxThresholdResult, len(thresholds))
		for ti, th := range thresholds {
			boxMetrics[ti] = agg.boxes[ti].result(th)
		}
		bucket := CountBucket{
			Bucket:              label,
			Cases:               agg.cases,
			CountExactRate:      ratio(agg.exact, agg.cases),
			EmptyPredictionRate: ratio(agg.empty, agg.cases),
			NoTargetFalseAlarms: agg.falseAlarms,
			BoxMetrics:          boxMetrics,
		}
		if agg.cases > 0 {
			bucket.CountMAE = float64(agg.absErr) / float64(agg.cases)
		}
		summary.CountBuckets = append(summary.CountBuckets, bucket)
	}
	return &Result{Config: cfg, Summary: summary, Cases: results}, nil
}

func validateConfig(cfg Config) error {
	if len(cfg.BoxIoUThresholds) == 0 {
		return fmt.Errorf("protocoleval: box_iou_thresholds is empty")
	}
	prev := 0.0
	for i, th := range cfg.BoxIoUThresholds {
		if math.IsNaN(th) || math.IsInf(th, 0) || th <= 0 || th > 1 {
			return fmt.Errorf("protocoleval: box_iou_thresholds[%d]=%v must be in (0,1]", i, th)
		}
		if th <= prev {
			return fmt.Errorf("protocoleval: box_iou_thresholds must be strictly ascending")
		}
		prev = th
	}
	if math.IsNaN(cfg.SmallObjectAreaRatio) || math.IsInf(cfg.SmallObjectAreaRatio, 0) ||
		cfg.SmallObjectAreaRatio <= 0 || cfg.SmallObjectAreaRatio >= 1 {
		return fmt.Errorf("protocoleval: small_object_area_ratio=%v must be in (0,1)", cfg.SmallObjectAreaRatio)
	}
	if cfg.DenseGTThreshold < 0 {
		return fmt.Errorf("protocoleval: dense_gt_threshold=%d must be >=0", cfg.DenseGTThreshold)
	}
	return nil
}

func validateCases(cases []Case, cfg Config) error {
	_ = cfg
	ids := make(map[string]bool, len(cases))
	for i, c := range cases {
		if strings.TrimSpace(c.ID) == "" {
			return fmt.Errorf("protocoleval: case[%d] id is empty", i)
		}
		if ids[c.ID] {
			return fmt.Errorf("protocoleval: duplicate case id %q", c.ID)
		}
		ids[c.ID] = true
		if strings.TrimSpace(c.Task) == "" {
			return fmt.Errorf("protocoleval: case %q task is empty", c.ID)
		}
		if c.ImageWidth <= 0 || c.ImageHeight <= 0 {
			return fmt.Errorf("protocoleval: case %q image size %dx%d must be positive", c.ID, c.ImageWidth, c.ImageHeight)
		}
		if c.GTCount < 0 {
			return fmt.Errorf("protocoleval: case %q gt_count=%d must be >=0", c.ID, c.GTCount)
		}
		if c.GTCount < len(c.GTBoxes) {
			return fmt.Errorf("protocoleval: case %q gt_count=%d < gt_boxes=%d", c.ID, c.GTCount, len(c.GTBoxes))
		}
		if c.PredictedCount != nil && *c.PredictedCount < 0 {
			return fmt.Errorf("protocoleval: case %q predicted_count=%d must be >=0", c.ID, *c.PredictedCount)
		}
		if c.ExpectedOBJCount != nil && *c.ExpectedOBJCount < 0 {
			return fmt.Errorf("protocoleval: case %q expected_obj_count=%d must be >=0", c.ID, *c.ExpectedOBJCount)
		}
		for bi, box := range c.GTBoxes {
			if err := validateBox(c.ID, bi, box.Box); err != nil {
				return err
			}
		}
		if c.ExpectedCoordinates != nil {
			for ci, v := range *c.ExpectedCoordinates {
				if v < 0 || v > 1000 {
					return fmt.Errorf("protocoleval: case %q expected_coordinates[%d]=%d outside 0..1000", c.ID, ci, v)
				}
			}
		}
	}
	return nil
}

func validateBox(id string, index int, box [4]float64) error {
	for i, v := range box {
		if math.IsNaN(v) || math.IsInf(v, 0) || v < 0 || v > 1 {
			return fmt.Errorf("protocoleval: case %q gt_boxes[%d].box[%d]=%v outside 0..1", id, index, i, v)
		}
	}
	if box[2] <= box[0] || box[3] <= box[1] {
		return fmt.Errorf("protocoleval: case %q gt_boxes[%d].box must have x2>x1 and y2>y1", id, index)
	}
	return nil
}

func cloneConfig(cfg Config) Config {
	out := cfg
	out.BoxIoUThresholds = append([]float64(nil), cfg.BoxIoUThresholds...)
	return out
}

func ratio(num, den int) float64 {
	if den == 0 {
		return 0
	}
	return float64(num) / float64(den)
}

func isNarrativeTask(task string) bool {
	switch task {
	case "ocr", "vqa", "freeform":
		return true
	default:
		return false
	}
}

func isOCRTask(task string) bool {
	return task == "ocr" || task == "ocr_grounding"
}

func predictedOCRText(c Case, lowerTask string, items []wevisone.TaskItem) string {
	if c.PredictedText != "" {
		return c.PredictedText
	}
	if isOCRTask(lowerTask) {
		labels := make([]string, 0, len(items))
		for _, item := range items {
			if label := strings.TrimSpace(item.Label); label != "" {
				labels = append(labels, label)
			}
		}
		if len(labels) > 0 {
			return strings.Join(labels, " ")
		}
	}
	return wevisone.CleanResponse(c.Response)
}

func deriveExpectedOBJ(c Case, lowerTask string) int {
	if c.ExpectedOBJCount != nil {
		return *c.ExpectedOBJCount
	}
	if lowerTask == "segmentation" || lowerTask == "matting" {
		return len(c.GTBoxes)
	}
	return 0
}

func expectedCoordinates(c Case) []int {
	if c.ExpectedCoordinates != nil {
		return append(make([]int, 0, len(*c.ExpectedCoordinates)), (*c.ExpectedCoordinates)...)
	}
	return expectedCoordinatesFromBoxes(c.GTBoxes)
}

func normalizedArea(box [4]float64) float64 {
	return (box[2] - box[0]) * (box[3] - box[1])
}

func absInt(v int) int {
	if v < 0 {
		return -v
	}
	return v
}

func bucketLabel(gtCount int) string {
	switch {
	case gtCount == 0:
		return bucketZero
	case gtCount == 1:
		return bucketOne
	case gtCount <= 5:
		return bucketTwo5
	default:
		return bucketAbove5
	}
}

// Thresholds returns a sorted copy of the configured box IoU thresholds.
func (r *Result) Thresholds() []float64 {
	out := append([]float64(nil), r.Config.BoxIoUThresholds...)
	sort.Float64s(out)
	return out
}
