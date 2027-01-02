package protocoleval

import (
	"fmt"
	"math"
	"sort"
	"strings"
	"unicode"

	"github.com/DavidSche/raven-onnxruntime/vision/wevisone"
)

// OCRPolygon is a normalized convex polygon in 0..1 image coordinates. Points
// are ordered around the perimeter (clockwise or counter-clockwise).
type OCRPolygon [][2]float64

// OCRRegion is one OCR text region in reading order. Line groups regions that
// belong to the same visual text line; line numbers start at 1.
type OCRRegion struct {
	Text    string     `json:"text"`
	Line    int        `json:"line"`
	Polygon OCRPolygon `json:"polygon"`
	ID      string     `json:"id,omitempty"`
}

// OCRGeometryCase is one OCR case for extended polygon/line/reading-order
// metrics. Predictions come either from the structured Response (one region
// per <box> item, each on its own line) or from explicit PredRegions.
type OCRGeometryCase struct {
	ID            string      `json:"id"`
	ImageWidth    int         `json:"image_width"`
	ImageHeight   int         `json:"image_height"`
	Response      string      `json:"response,omitempty"`
	PredictedText string      `json:"predicted_text,omitempty"`
	PredRegions   []OCRRegion `json:"pred_regions,omitempty"`
	GTRegions     []OCRRegion `json:"gt_regions"`
}

// OCRWordMode selects the deterministic tokenization used for OCR word error
// rate calculations.
type OCRWordMode string

const (
	// OCRWordModeRune tokenizes each CJK rune separately and contiguous non-CJK
	// letters/digits/marks/underscores as one token (Phase 63 default).
	OCRWordModeRune OCRWordMode = "rune"
	// OCRWordModeCJKBigram tokenizes each CJK run as overlapping adjacent
	// two-rune tokens; non-CJK runs remain one token.
	OCRWordModeCJKBigram OCRWordMode = "cjk_bigram"
	// OCRWordModeWord tokenizes each maximal CJK run as one token; non-CJK runs
	// remain one token.
	OCRWordModeWord OCRWordMode = "cjk_word"
)

// OCRWordModeResult is one word-error result tagged with its segmentation mode.
type OCRWordModeResult struct {
	Mode OCRWordMode `json:"mode"`
	OCRWordResult
}

// OCRWordModeAggregate summarizes one word segmentation mode over all cases.
type OCRWordModeAggregate struct {
	Mode              OCRWordMode `json:"mode"`
	Cases             int         `json:"cases"`
	ExactCases        int         `json:"exact_cases"`
	ExactRate         float64     `json:"exact_rate"`
	MeanWER           float64     `json:"mean_wer"`
	MicroWER          float64     `json:"micro_wer"`
	TotalEditDistance int         `json:"total_edit_distance"`
	TotalGTWords      int         `json:"total_gt_words"`
	TotalPredWords    int         `json:"total_pred_words"`
}

// OCRTextResult holds whole-case CER and configured word-level results.
type OCRTextResult struct {
	Exact        bool                `json:"exact"`
	CER          float64             `json:"cer"`
	EditDistance int                 `json:"edit_distance"`
	GTLength     int                 `json:"gt_length"`
	PredLength   int                 `json:"pred_length"`
	WordMetrics  []OCRWordModeResult `json:"word_metrics"`
}

// OCRTextSummary aggregates whole-case OCR text metrics across cases.
type OCRTextSummary struct {
	Cases      int                    `json:"cases"`
	ExactCases int                    `json:"exact_cases"`
	ExactRate  float64                `json:"exact_rate"`
	MeanCER    float64                `json:"mean_cer"`
	WordModes  []OCRWordModeAggregate `json:"word_modes"`
}

// OCRExtendedConfig controls polygon thresholds, line matching, and the
// word-segmentation modes reported for every OCR case.
type OCRExtendedConfig struct {
	PolygonIoUThresholds  []float64     `json:"polygon_iou_thresholds"`
	LineMatchIoUThreshold float64       `json:"line_match_iou_threshold"`
	WordModes             []OCRWordMode `json:"word_modes"`
}

// DefaultOCRExtendedConfig returns polygon IoU thresholds 0.5/0.75, line match
// IoU 0.5, and the three deterministic word segmentation modes rune,
// cjk_bigram, and cjk_word.
func DefaultOCRExtendedConfig() OCRExtendedConfig {
	return OCRExtendedConfig{
		PolygonIoUThresholds:  []float64{0.5, 0.75},
		LineMatchIoUThreshold: 0.5,
		WordModes: []OCRWordMode{
			OCRWordModeRune,
			OCRWordModeCJKBigram,
			OCRWordModeWord,
		},
	}
}

// OCRPolygonThresholdResult is a precision/recall/IoU summary at one polygon
// (or axis-aligned bounding-box baseline) IoU threshold.
type OCRPolygonThresholdResult struct {
	Threshold float64 `json:"threshold"`
	TP        int     `json:"tp"`
	FP        int     `json:"fp"`
	FN        int     `json:"fn"`
	Precision float64 `json:"precision"`
	Recall    float64 `json:"recall"`
	F1        float64 `json:"f1"`
	MeanIOU   float64 `json:"mean_iou"`
}

// OCRReadingOrderResult measures reading-order agreement over matched regions
// and matched text lines. Pairwise accuracy is the fraction of ordered pairs of
// matched ground-truth indices that appear in the same order in predictions.
type OCRReadingOrderResult struct {
	MatchedRegions       int     `json:"matched_regions"`
	UnmatchedGT          int     `json:"unmatched_gt"`
	UnmatchedPred        int     `json:"unmatched_pred"`
	OrderExact           bool    `json:"order_exact"`
	Inversions           int     `json:"inversions"`
	PairwiseCorrect      int     `json:"pairwise_correct"`
	PairwiseTotal        int     `json:"pairwise_total"`
	PairwiseAccuracy     float64 `json:"pairwise_accuracy"`
	LineOrderExact       bool    `json:"line_order_exact"`
	LineInversions       int     `json:"line_inversions"`
	LinePairwiseCorrect  int     `json:"line_pairwise_correct"`
	LinePairwiseTotal    int     `json:"line_pairwise_total"`
	LinePairwiseAccuracy float64 `json:"line_pairwise_accuracy"`
}

// OCRLineResult holds one ground-truth line's match and text metrics. PredLine
// is -1 when the line was not matched. WER uses the Phase 63 rune tokenizer.
type OCRLineResult struct {
	GTLine          int     `json:"gt_line"`
	GTText          string  `json:"gt_text"`
	PredLine        int     `json:"pred_line"`
	Matched         bool    `json:"matched"`
	Exact           bool    `json:"exact"`
	CER             float64 `json:"cer"`
	CEREditDistance int     `json:"cer_edit_distance"`
	CERGTLength     int     `json:"cer_gt_length"`
	WER             float64 `json:"wer"`
	WEREditDistance int     `json:"wer_edit_distance"`
	WERGTWords      int     `json:"wer_gt_words"`
}

// OCRLineAggregate summarizes line matching and document-level line text
// errors over all ground-truth lines. Unmatched ground-truth lines are scored
// against empty prediction text in DocumentCER/DocumentWER.
type OCRLineAggregate struct {
	GTLineCount        int     `json:"gt_line_count"`
	PredLineCount      int     `json:"pred_line_count"`
	MatchedLines       int     `json:"matched_lines"`
	UnmatchedGTLines   int     `json:"unmatched_gt_lines"`
	UnmatchedPredLines int     `json:"unmatched_pred_lines"`
	ExactLines         int     `json:"exact_lines"`
	Precision          float64 `json:"precision"`
	Recall             float64 `json:"recall"`
	F1                 float64 `json:"f1"`
	MeanMatchedCER     float64 `json:"mean_matched_cer"`
	MeanMatchedWER     float64 `json:"mean_matched_wer"`
	DocumentCER        float64 `json:"document_cer"`
	DocumentWER        float64 `json:"document_wer"`
}

// OCRLineResultSet is the per-case line metric set with per-line detail.
type OCRLineResultSet struct {
	OCRLineAggregate
	Lines []OCRLineResult `json:"lines"`
}

// OCRExtendedCaseResult is the per-case extended OCR metric breakdown.
type OCRExtendedCaseResult struct {
	ID              string                      `json:"id"`
	ImageWidth      int                         `json:"image_width"`
	ImageHeight     int                         `json:"image_height"`
	GTRegionCount   int                         `json:"gt_region_count"`
	PredRegionCount int                         `json:"pred_region_count"`
	PolygonMetrics  []OCRPolygonThresholdResult `json:"polygon_metrics"`
	BoxMetrics      []OCRPolygonThresholdResult `json:"box_metrics"`
	ReadingOrder    OCRReadingOrderResult       `json:"reading_order"`
	Lines           OCRLineResultSet            `json:"lines"`
	Text            OCRTextResult               `json:"text"`
}

// OCRReadingOrderSummary aggregates reading-order metrics across all cases.
type OCRReadingOrderSummary struct {
	Cases                int     `json:"cases"`
	OrderExactCases      int     `json:"order_exact_cases"`
	MatchedRegions       int     `json:"matched_regions"`
	UnmatchedGT          int     `json:"unmatched_gt"`
	UnmatchedPred        int     `json:"unmatched_pred"`
	PairwiseCorrect      int     `json:"pairwise_correct"`
	PairwiseTotal        int     `json:"pairwise_total"`
	PairwiseAccuracy     float64 `json:"pairwise_accuracy"`
	LineOrderExactCases  int     `json:"line_order_exact_cases"`
	LinePairwiseCorrect  int     `json:"line_pairwise_correct"`
	LinePairwiseTotal    int     `json:"line_pairwise_total"`
	LinePairwiseAccuracy float64 `json:"line_pairwise_accuracy"`
}

// OCRExtendedSummary aggregates extended OCR metrics over all cases.
type OCRExtendedSummary struct {
	Cases          int                         `json:"cases"`
	PolygonMetrics []OCRPolygonThresholdResult `json:"polygon_metrics"`
	BoxMetrics     []OCRPolygonThresholdResult `json:"box_metrics"`
	ReadingOrder   OCRReadingOrderSummary      `json:"reading_order"`
	Lines          OCRLineAggregate            `json:"lines"`
	Text           OCRTextSummary              `json:"text"`
}

// OCRExtendedResult is the recomputable output of EvaluateOCRExtended.
type OCRExtendedResult struct {
	Config  OCRExtendedConfig       `json:"config"`
	Summary OCRExtendedSummary      `json:"summary"`
	Cases   []OCRExtendedCaseResult `json:"cases"`
}

// TokenizeOCRWordsWithConfig tokenizes OCR text using the requested
// deterministic segmentation mode. It normalizes text with NormalizeOCRText
// and fails closed for unknown modes.
func TokenizeOCRWordsWithConfig(s string, mode OCRWordMode) ([]string, error) {
	switch mode {
	case OCRWordModeRune:
		words := TokenizeOCRWords(s)
		if words == nil {
			words = make([]string, 0)
		}
		return words, nil
	case OCRWordModeCJKBigram, OCRWordModeWord:
		return tokenizeOCRWordsGrouped(s, mode), nil
	default:
		return nil, fmt.Errorf("protocoleval: unknown OCR word mode %q", mode)
	}
}

func tokenizeOCRWordsGrouped(s string, mode OCRWordMode) []string {
	s = NormalizeOCRText(s)
	words := make([]string, 0, 8)
	var latin []rune
	var cjk []rune
	flushLatin := func() {
		if len(latin) == 0 {
			return
		}
		words = append(words, string(latin))
		latin = latin[:0]
	}
	flushCJK := func() {
		if len(cjk) == 0 {
			return
		}
		if mode == OCRWordModeWord {
			words = append(words, string(cjk))
		} else {
			for i := 0; i+1 < len(cjk); i++ {
				words = append(words, string(cjk[i:i+2]))
			}
			if len(cjk) == 1 {
				words = append(words, string(cjk))
			}
		}
		cjk = cjk[:0]
	}
	for _, r := range s {
		if unicode.IsSpace(r) {
			flushLatin()
			flushCJK()
			continue
		}
		if unicode.In(r, unicode.Han, unicode.Hiragana, unicode.Katakana, unicode.Hangul) {
			flushLatin()
			cjk = append(cjk, r)
			continue
		}
		flushCJK()
		if unicode.IsLetter(r) || unicode.IsDigit(r) || unicode.IsMark(r) || r == '_' {
			latin = append(latin, r)
			continue
		}
		flushLatin()
	}
	flushLatin()
	flushCJK()
	return words
}

// EvaluateOCRWordsWithConfig compares normalized OCR text using word-level
// Levenshtein distance in the configured segmentation mode.
func EvaluateOCRWordsWithConfig(gtText, predText string, mode OCRWordMode) (OCRWordResult, error) {
	gt, err := TokenizeOCRWordsWithConfig(gtText, mode)
	if err != nil {
		return OCRWordResult{}, err
	}
	pred, err := TokenizeOCRWordsWithConfig(predText, mode)
	if err != nil {
		return OCRWordResult{}, err
	}
	distance := wordEditDistance(gt, pred)
	return OCRWordResult{
		Exact:         distance == 0,
		WER:           float64(distance) / float64(maxInt(1, len(gt))),
		EditDistance:  distance,
		GTWordCount:   len(gt),
		PredWordCount: len(pred),
	}, nil
}

// EvaluateOCRExtended recomputes polygon IoU matching, axis-aligned box
// baseline matching, reading order, line-level matching, and configurable word
// segmentation metrics. It fails closed on invalid configuration, duplicate or
// empty case IDs, invalid polygons, or ambiguous prediction inputs.
func EvaluateOCRExtended(cases []OCRGeometryCase, cfg OCRExtendedConfig) (*OCRExtendedResult, error) {
	if err := validateOCRExtendedConfig(cfg); err != nil {
		return nil, err
	}
	if len(cases) == 0 {
		return nil, fmt.Errorf("protocoleval: no OCR extended cases")
	}
	if err := validateOCRGeometryCases(cases); err != nil {
		return nil, err
	}
	cfg = cloneOCRExtendedConfig(cfg)
	thresholds := cfg.PolygonIoUThresholds
	polyAggs := make([]polygonAgg, len(thresholds))
	boxAggs := make([]polygonAgg, len(thresholds))
	summary := OCRExtendedSummary{
		Cases: len(cases),
	}
	wordAggs := make([]wordModeAgg, len(cfg.WordModes))
	for i, mode := range cfg.WordModes {
		wordAggs[i] = wordModeAgg{mode: mode}
	}
	var ro OCRReadingOrderSummary
	var lineAgg OCRLineAggregate
	var lineMatchedCER, lineMatchedWER float64
	var lineDocCEdit, lineDocWEdit, lineDocCGT, lineDocWGT int
	var textExact int
	var textCERSum float64

	results := make([]OCRExtendedCaseResult, 0, len(cases))
	for _, c := range cases {
		predRegions, err := resolveOCRCasePredictions(c)
		if err != nil {
			return nil, err
		}
		for ri, r := range predRegions {
			if err := validateOCRRegion(c.ID, "predicted_regions", ri, r); err != nil {
				return nil, err
			}
		}
		gtPolys := make([]OCRPolygon, len(c.GTRegions))
		for i, r := range c.GTRegions {
			gtPolys[i] = cloneOCRPolygon(r.Polygon)
		}
		predPolys := make([]OCRPolygon, len(predRegions))
		for i, r := range predRegions {
			predPolys[i] = cloneOCRPolygon(r.Polygon)
		}
		gtBoxes := make([][4]float64, len(gtPolys))
		for i, p := range gtPolys {
			gtBoxes[i] = polygonBBox(p)
		}
		predBoxes := make([][4]float64, len(predPolys))
		for i, p := range predPolys {
			predBoxes[i] = polygonBBox(p)
		}

		gtText := joinOCRLists(textsOfRegions(c.GTRegions))
		predText := joinOCRLists(textsOfRegions(predRegions))
		if c.PredictedText != "" {
			predText = c.PredictedText
		}

		polyMetrics := make([]OCRPolygonThresholdResult, len(thresholds))
		boxMetrics := make([]OCRPolygonThresholdResult, len(thresholds))
		var orderPairs []polyPair
		for ti, th := range thresholds {
			ppairs := matchPolygons(predPolys, gtPolys, th)
			var pa polygonAgg
			pa.add(ppairs, len(predPolys), len(gtPolys))
			polyMetrics[ti] = pa.result(th)
			polyAggs[ti].add(ppairs, len(predPolys), len(gtPolys))

			bpairs := matchBoxes(predBoxes, gtBoxes, th)
			var ba polygonAgg
			ba.add(bpairs, len(predBoxes), len(gtBoxes))
			boxMetrics[ti] = ba.result(th)
			boxAggs[ti].add(bpairs, len(predBoxes), len(gtBoxes))
			if ti == 0 {
				orderPairs = ppairs
			}
		}

		roCase := evaluateRegionReadingOrder(orderPairs, len(predPolys), len(gtPolys))
		lineSet, linePairs := evaluateCaseLines(c.GTRegions, predRegions, cfg.LineMatchIoUThreshold)
		lineOrder := evaluateLineReadingOrder(linePairs, lineSet.PredLineCount, lineSet.GTLineCount)
		roCase.LineOrderExact = lineOrder.orderExact
		roCase.LineInversions = lineOrder.inversions
		roCase.LinePairwiseCorrect = lineOrder.pairwiseCorrect
		roCase.LinePairwiseTotal = lineOrder.pairwiseTotal
		roCase.LinePairwiseAccuracy = lineOrder.pairwiseAccuracy
		ro.LineOrderExactCases += boolInt(lineOrder.orderExact)
		ro.LinePairwiseCorrect += lineOrder.pairwiseCorrect
		ro.LinePairwiseTotal += lineOrder.pairwiseTotal

		textResult := OCRTextResult{}
		cer := EvaluateOCR(gtText, predText)
		textResult.Exact = cer.Exact
		textResult.CER = cer.CER
		textResult.EditDistance = cer.EditDistance
		textResult.GTLength = cer.GTLength
		textResult.PredLength = cer.PredLength
		textResult.WordMetrics = make([]OCRWordModeResult, len(cfg.WordModes))
		for mi, mode := range cfg.WordModes {
			wr, err := EvaluateOCRWordsWithConfig(gtText, predText, mode)
			if err != nil {
				return nil, fmt.Errorf("case %s: %w", c.ID, err)
			}
			textResult.WordMetrics[mi] = OCRWordModeResult{Mode: mode, OCRWordResult: wr}
			wordAggs[mi].add(wr)
		}
		textExact += boolInt(cer.Exact)
		textCERSum += cer.CER

		ro.Cases++
		ro.OrderExactCases += boolInt(roCase.OrderExact)
		ro.MatchedRegions += roCase.MatchedRegions
		ro.UnmatchedGT += roCase.UnmatchedGT
		ro.UnmatchedPred += roCase.UnmatchedPred
		ro.PairwiseCorrect += roCase.PairwiseCorrect
		ro.PairwiseTotal += roCase.PairwiseTotal

		lineAgg.GTLineCount += lineSet.GTLineCount
		lineAgg.PredLineCount += lineSet.PredLineCount
		lineAgg.MatchedLines += lineSet.MatchedLines
		lineAgg.ExactLines += lineSet.ExactLines
		for _, lr := range lineSet.Lines {
			lineDocCEdit += lr.CEREditDistance
			lineDocWEdit += lr.WEREditDistance
			if lr.Matched {
				lineMatchedCER += lr.CER
				lineMatchedWER += lr.WER
			}
			lineDocCGT += lr.CERGTLength
			lineDocWGT += lr.WERGTWords
		}

		results = append(results, OCRExtendedCaseResult{
			ID:              c.ID,
			ImageWidth:      c.ImageWidth,
			ImageHeight:     c.ImageHeight,
			GTRegionCount:   len(c.GTRegions),
			PredRegionCount: len(predRegions),
			PolygonMetrics:  polyMetrics,
			BoxMetrics:      boxMetrics,
			ReadingOrder:    roCase,
			Lines:           lineSet,
			Text:            textResult,
		})
	}

	summary.PolygonMetrics = make([]OCRPolygonThresholdResult, len(thresholds))
	summary.BoxMetrics = make([]OCRPolygonThresholdResult, len(thresholds))
	for i, th := range thresholds {
		summary.PolygonMetrics[i] = polyAggs[i].result(th)
		summary.BoxMetrics[i] = boxAggs[i].result(th)
	}
	ro.PairwiseAccuracy = ratio(ro.PairwiseCorrect, ro.PairwiseTotal)
	ro.LinePairwiseAccuracy = ratio(ro.LinePairwiseCorrect, ro.LinePairwiseTotal)
	summary.ReadingOrder = ro

	finalizeLineAggregate(&lineAgg, lineMatchedCER, lineMatchedWER, lineDocCEdit, lineDocWEdit, lineDocCGT, lineDocWGT)
	summary.Lines = lineAgg

	summary.Text.Cases = len(cases)
	summary.Text.ExactCases = textExact
	summary.Text.ExactRate = ratio(textExact, len(cases))
	if len(cases) > 0 {
		summary.Text.MeanCER = textCERSum / float64(len(cases))
	}
	summary.Text.WordModes = make([]OCRWordModeAggregate, len(wordAggs))
	for i, agg := range wordAggs {
		summary.Text.WordModes[i] = agg.result()
	}
	return &OCRExtendedResult{Config: cfg, Summary: summary, Cases: results}, nil
}

func validateOCRExtendedConfig(cfg OCRExtendedConfig) error {
	if len(cfg.PolygonIoUThresholds) == 0 {
		return fmt.Errorf("protocoleval: polygon_iou_thresholds is empty")
	}
	prev := 0.0
	for i, th := range cfg.PolygonIoUThresholds {
		if math.IsNaN(th) || math.IsInf(th, 0) || th <= 0 || th > 1 {
			return fmt.Errorf("protocoleval: polygon_iou_thresholds[%d]=%v must be in (0,1]", i, th)
		}
		if th <= prev {
			return fmt.Errorf("protocoleval: polygon_iou_thresholds must be strictly ascending")
		}
		prev = th
	}
	if math.IsNaN(cfg.LineMatchIoUThreshold) || math.IsInf(cfg.LineMatchIoUThreshold, 0) ||
		cfg.LineMatchIoUThreshold <= 0 || cfg.LineMatchIoUThreshold > 1 {
		return fmt.Errorf("protocoleval: line_match_iou_threshold=%v must be in (0,1]", cfg.LineMatchIoUThreshold)
	}
	if len(cfg.WordModes) == 0 {
		return fmt.Errorf("protocoleval: word_modes is empty")
	}
	seen := make(map[OCRWordMode]bool, len(cfg.WordModes))
	for _, mode := range cfg.WordModes {
		if seen[mode] {
			return fmt.Errorf("protocoleval: duplicate word mode %q", mode)
		}
		switch mode {
		case OCRWordModeRune, OCRWordModeCJKBigram, OCRWordModeWord:
		default:
			return fmt.Errorf("protocoleval: unknown word mode %q", mode)
		}
		seen[mode] = true
	}
	return nil
}

func validateOCRGeometryCases(cases []OCRGeometryCase) error {
	ids := make(map[string]bool, len(cases))
	for i, c := range cases {
		if strings.TrimSpace(c.ID) == "" {
			return fmt.Errorf("protocoleval: ocr case[%d] id is empty", i)
		}
		if ids[c.ID] {
			return fmt.Errorf("protocoleval: duplicate ocr case id %q", c.ID)
		}
		ids[c.ID] = true
		if c.ImageWidth <= 0 || c.ImageHeight <= 0 {
			return fmt.Errorf("protocoleval: ocr case %q image size %dx%d must be positive", c.ID, c.ImageWidth, c.ImageHeight)
		}
		if len(c.GTRegions) == 0 {
			return fmt.Errorf("protocoleval: ocr case %q gt_regions is empty", c.ID)
		}
		if len(c.PredRegions) > 0 && c.Response != "" {
			return fmt.Errorf("protocoleval: ocr case %q sets both pred_regions and response", c.ID)
		}
		for ri, r := range c.GTRegions {
			if err := validateOCRRegion(c.ID, "gt_regions", ri, r); err != nil {
				return err
			}
		}
		for ri, r := range c.PredRegions {
			if err := validateOCRRegion(c.ID, "pred_regions", ri, r); err != nil {
				return err
			}
		}
	}
	return nil
}

func validateOCRRegion(caseID, field string, index int, r OCRRegion) error {
	if r.Line < 1 {
		return fmt.Errorf("protocoleval: ocr case %q %s[%d].line=%d must be >=1", caseID, field, index, r.Line)
	}
	p := r.Polygon
	if len(p) < 3 {
		return fmt.Errorf("protocoleval: ocr case %q %s[%d].polygon has %d points want >=3", caseID, field, index, len(p))
	}
	for pi, pt := range p {
		for ci, v := range pt {
			if math.IsNaN(v) || math.IsInf(v, 0) || v < 0 || v > 1 {
				return fmt.Errorf("protocoleval: ocr case %q %s[%d].polygon[%d][%d]=%v outside 0..1", caseID, field, index, pi, ci, v)
			}
		}
	}
	if polygonArea(p) <= 1e-12 {
		return fmt.Errorf("protocoleval: ocr case %q %s[%d].polygon area is zero", caseID, field, index)
	}
	if !polygonConvex(p) {
		return fmt.Errorf("protocoleval: ocr case %q %s[%d].polygon must be convex", caseID, field, index)
	}
	return nil
}

func resolveOCRCasePredictions(c OCRGeometryCase) ([]OCRRegion, error) {
	if len(c.PredRegions) > 0 {
		out := make([]OCRRegion, len(c.PredRegions))
		for i, r := range c.PredRegions {
			out[i] = OCRRegion{
				Text:    r.Text,
				Line:    r.Line,
				Polygon: cloneOCRPolygon(r.Polygon),
				ID:      r.ID,
			}
		}
		return out, nil
	}
	if c.Response == "" {
		return nil, nil
	}
	items := wevisone.ParseTaskItems(c.Response)
	out := make([]OCRRegion, 0, len(items))
	for _, item := range items {
		if item.ItemKind() != "box" {
			continue
		}
		box := item.Box
		poly := OCRPolygon{
			{box[0], box[1]},
			{box[2], box[1]},
			{box[2], box[3]},
			{box[0], box[3]},
		}
		out = append(out, OCRRegion{
			Text:    strings.TrimSpace(item.Label),
			Line:    len(out) + 1,
			Polygon: poly,
		})
	}
	return out, nil
}

func cloneOCRExtendedConfig(cfg OCRExtendedConfig) OCRExtendedConfig {
	out := cfg
	out.PolygonIoUThresholds = append([]float64(nil), cfg.PolygonIoUThresholds...)
	out.WordModes = append([]OCRWordMode(nil), cfg.WordModes...)
	return out
}

func cloneOCRPolygon(p OCRPolygon) OCRPolygon {
	return append(OCRPolygon(nil), p...)
}

func textsOfRegions(regions []OCRRegion) []string {
	out := make([]string, 0, len(regions))
	for _, r := range regions {
		out = append(out, NormalizeOCRText(r.Text))
	}
	return out
}

func joinOCRLists(values []string) string {
	nonEmpty := make([]string, 0, len(values))
	for _, v := range values {
		if v != "" {
			nonEmpty = append(nonEmpty, v)
		}
	}
	return strings.Join(nonEmpty, " ")
}

type polyPair struct {
	GT   int
	Pred int
	IOU  float64
}

type polygonAgg struct {
	tp     int
	fp     int
	fn     int
	iouSum float64
}

func (a *polygonAgg) add(pairs []polyPair, predN, gtN int) {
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

func (a polygonAgg) result(threshold float64) OCRPolygonThresholdResult {
	precision := ratio(a.tp, a.tp+a.fp)
	recall := ratio(a.tp, a.tp+a.fn)
	meanIOU := 0.0
	if a.tp > 0 {
		meanIOU = a.iouSum / float64(a.tp)
	}
	return OCRPolygonThresholdResult{
		Threshold: threshold,
		TP:        a.tp,
		FP:        a.fp,
		FN:        a.fn,
		Precision: precision,
		Recall:    recall,
		F1:        f1Score(precision, recall),
		MeanIOU:   meanIOU,
	}
}

func matchPolygons(pred, gt []OCRPolygon, threshold float64) []polyPair {
	return greedyMatch(len(pred), len(gt), threshold, func(pi, gi int) float64 {
		return polygonIoU(pred[pi], gt[gi])
	})
}

func matchBoxes(pred, gt [][4]float64, threshold float64) []polyPair {
	return greedyMatch(len(pred), len(gt), threshold, func(pi, gi int) float64 {
		return normalizedBoxIoU(pred[pi], gt[gi])
	})
}

const iouMatchEpsilon = 1e-9

func greedyMatch(predN, gtN int, threshold float64, iou func(pi, gi int) float64) []polyPair {
	candidates := make([]polyPair, 0, predN*gtN)
	for pi := 0; pi < predN; pi++ {
		for gi := 0; gi < gtN; gi++ {
			v := iou(pi, gi)
			if v+iouMatchEpsilon >= threshold {
				candidates = append(candidates, polyPair{GT: gi, Pred: pi, IOU: v})
			}
		}
	}
	sort.Slice(candidates, func(i, j int) bool {
		if candidates[i].IOU != candidates[j].IOU {
			return candidates[i].IOU > candidates[j].IOU
		}
		if candidates[i].GT != candidates[j].GT {
			return candidates[i].GT < candidates[j].GT
		}
		return candidates[i].Pred < candidates[j].Pred
	})
	usedPred := make([]bool, predN)
	usedGT := make([]bool, gtN)
	pairs := make([]polyPair, 0, minInt(predN, gtN))
	for _, c := range candidates {
		if usedPred[c.Pred] || usedGT[c.GT] {
			continue
		}
		usedPred[c.Pred] = true
		usedGT[c.GT] = true
		pairs = append(pairs, c)
	}
	sort.Slice(pairs, func(i, j int) bool { return pairs[i].Pred < pairs[j].Pred })
	return pairs
}

type orderStats struct {
	orderExact       bool
	inversions       int
	pairwiseCorrect  int
	pairwiseTotal    int
	pairwiseAccuracy float64
}

func evaluateRegionReadingOrder(pairs []polyPair, predN, gtN int) OCRReadingOrderResult {
	seq := make([]int, 0, len(pairs))
	for _, p := range pairs {
		seq = append(seq, p.GT)
	}
	o := evaluateOrder(seq, predN, gtN)
	return OCRReadingOrderResult{
		MatchedRegions:   len(pairs),
		UnmatchedGT:      gtN - len(pairs),
		UnmatchedPred:    predN - len(pairs),
		OrderExact:       o.orderExact,
		Inversions:       o.inversions,
		PairwiseCorrect:  o.pairwiseCorrect,
		PairwiseTotal:    o.pairwiseTotal,
		PairwiseAccuracy: o.pairwiseAccuracy,
	}
}

func evaluateLineReadingOrder(pairs []polyPair, predLineN, gtLineN int) orderStats {
	seq := make([]int, 0, len(pairs))
	for _, p := range pairs {
		seq = append(seq, p.GT)
	}
	return evaluateOrder(seq, predLineN, gtLineN)
}

func evaluateOrder(seq []int, predN, gtN int) orderStats {
	stats := orderStats{}
	for i := 0; i < len(seq); i++ {
		for j := i + 1; j < len(seq); j++ {
			stats.pairwiseTotal++
			if seq[i] < seq[j] {
				stats.pairwiseCorrect++
			} else if seq[i] > seq[j] {
				stats.inversions++
			}
		}
	}
	stats.pairwiseAccuracy = ratio(stats.pairwiseCorrect, stats.pairwiseTotal)
	stats.orderExact = len(seq) == gtN && len(seq) == predN && stats.inversions == 0
	return stats
}

type ocrLine struct {
	Line  int
	Text  string
	Box   [4]float64
	Count int
}

func groupOCRLines(regions []OCRRegion) []ocrLine {
	lines := make([]ocrLine, 0, len(regions))
	indexByLine := make(map[int]int, len(regions))
	textsByLine := make([][]string, 0, len(regions))
	for _, r := range regions {
		idx, ok := indexByLine[r.Line]
		b := polygonBBox(r.Polygon)
		if !ok {
			idx = len(lines)
			indexByLine[r.Line] = idx
			lines = append(lines, ocrLine{Line: r.Line, Box: b, Count: 1})
			textsByLine = append(textsByLine, []string{NormalizeOCRText(r.Text)})
			continue
		}
		lines[idx].Box = unionBox(lines[idx].Box, b)
		lines[idx].Count++
		textsByLine[idx] = append(textsByLine[idx], NormalizeOCRText(r.Text))
	}
	for i := range lines {
		lines[i].Text = joinOCRLists(textsByLine[i])
	}
	return lines
}

func evaluateCaseLines(gtRegions, predRegions []OCRRegion, threshold float64) (OCRLineResultSet, []polyPair) {
	gtLines := groupOCRLines(gtRegions)
	predLines := groupOCRLines(predRegions)
	pairs := matchBoxes(lineBoxes(predLines), lineBoxes(gtLines), threshold)
	gtToPred := make(map[int]int, len(pairs))
	for _, p := range pairs {
		gtToPred[p.GT] = p.Pred
	}
	set := OCRLineResultSet{
		OCRLineAggregate: OCRLineAggregate{
			GTLineCount:   len(gtLines),
			PredLineCount: len(predLines),
			MatchedLines:  len(pairs),
		},
		Lines: make([]OCRLineResult, 0, len(gtLines)),
	}
	var matchedCER, matchedWER float64
	var docCEdit, docWEdit, docCGT, docWGT int
	for gi, gl := range gtLines {
		line := OCRLineResult{GTLine: gl.Line, GTText: gl.Text, PredLine: -1}
		if pi, ok := gtToPred[gi]; ok {
			pl := predLines[pi]
			line.Matched = true
			line.PredLine = pl.Line
			cer := EvaluateOCR(gl.Text, pl.Text)
			word := EvaluateOCRWords(gl.Text, pl.Text)
			line.Exact = cer.Exact
			if line.Exact {
				set.ExactLines++
			}
			line.CER = cer.CER
			line.CEREditDistance = cer.EditDistance
			line.CERGTLength = cer.GTLength
			line.WER = word.WER
			line.WEREditDistance = word.EditDistance
			line.WERGTWords = word.GTWordCount
		} else {
			cer := EvaluateOCR(gl.Text, "")
			word := EvaluateOCRWords(gl.Text, "")
			line.CER = cer.CER
			line.CEREditDistance = cer.EditDistance
			line.CERGTLength = cer.GTLength
			line.WER = word.WER
			line.WEREditDistance = word.EditDistance
			line.WERGTWords = word.GTWordCount
		}
		docCEdit += line.CEREditDistance
		docWEdit += line.WEREditDistance
		docCGT += line.CERGTLength
		docWGT += line.WERGTWords
		if line.Matched {
			matchedCER += line.CER
			matchedWER += line.WER
		}
		set.Lines = append(set.Lines, line)
	}
	finalizeLineAggregate(&set.OCRLineAggregate, matchedCER, matchedWER, docCEdit, docWEdit, docCGT, docWGT)
	return set, pairs
}

func finalizeLineAggregate(agg *OCRLineAggregate, matchedCER, matchedWER float64, docCEdit, docWEdit, docCGT, docWGT int) {
	agg.UnmatchedGTLines = agg.GTLineCount - agg.MatchedLines
	agg.UnmatchedPredLines = agg.PredLineCount - agg.MatchedLines
	agg.Precision = ratio(agg.MatchedLines, agg.PredLineCount)
	agg.Recall = ratio(agg.MatchedLines, agg.GTLineCount)
	agg.F1 = f1Score(agg.Precision, agg.Recall)
	if agg.MatchedLines > 0 {
		agg.MeanMatchedCER = matchedCER / float64(agg.MatchedLines)
		agg.MeanMatchedWER = matchedWER / float64(agg.MatchedLines)
	}
	agg.DocumentCER = ratioInt(docCEdit, maxInt(1, docCGT))
	agg.DocumentWER = ratioInt(docWEdit, maxInt(1, docWGT))
}

func lineBoxes(lines []ocrLine) [][4]float64 {
	out := make([][4]float64, len(lines))
	for i, l := range lines {
		out[i] = l.Box
	}
	return out
}

type wordModeAgg struct {
	mode      OCRWordMode
	cases     int
	exact     int
	werSum    float64
	editSum   int
	gtWords   int
	predWords int
}

func (a *wordModeAgg) add(r OCRWordResult) {
	a.cases++
	a.exact += boolInt(r.Exact)
	a.werSum += r.WER
	a.editSum += r.EditDistance
	a.gtWords += r.GTWordCount
	a.predWords += r.PredWordCount
}

func (a wordModeAgg) result() OCRWordModeAggregate {
	meanWER := 0.0
	if a.cases > 0 {
		meanWER = a.werSum / float64(a.cases)
	}
	return OCRWordModeAggregate{
		Mode:              a.mode,
		Cases:             a.cases,
		ExactCases:        a.exact,
		ExactRate:         ratio(a.exact, a.cases),
		MeanWER:           meanWER,
		MicroWER:          ratioInt(a.editSum, maxInt(1, a.gtWords)),
		TotalEditDistance: a.editSum,
		TotalGTWords:      a.gtWords,
		TotalPredWords:    a.predWords,
	}
}

func polygonArea(p OCRPolygon) float64 {
	if len(p) < 3 {
		return 0
	}
	sum := 0.0
	for i := range p {
		j := (i + 1) % len(p)
		sum += p[i][0]*p[j][1] - p[j][0]*p[i][1]
	}
	return math.Abs(sum) * 0.5
}

func signedPolygonArea(p OCRPolygon) float64 {
	if len(p) < 3 {
		return 0
	}
	sum := 0.0
	for i := range p {
		j := (i + 1) % len(p)
		sum += p[i][0]*p[j][1] - p[j][0]*p[i][1]
	}
	return sum * 0.5
}

func polygonConvex(p OCRPolygon) bool {
	positive, negative := false, false
	for i := range p {
		a := p[i]
		b := p[(i+1)%len(p)]
		c := p[(i+2)%len(p)]
		cr := cross(b[0]-a[0], b[1]-a[1], c[0]-b[0], c[1]-b[1])
		if cr > 1e-12 {
			positive = true
		} else if cr < -1e-12 {
			negative = true
		}
	}
	return !positive || !negative
}

func cross(ax, ay, bx, by float64) float64 {
	return ax*by - ay*bx
}

func polygonIoU(a, b OCRPolygon) float64 {
	areaA := polygonArea(a)
	areaB := polygonArea(b)
	if areaA <= 0 || areaB <= 0 {
		return 0
	}
	inter := polygonArea(clipConvexPolygon(a, b))
	union := areaA + areaB - inter
	if union <= 0 {
		return 0
	}
	v := inter / union
	if v < 0 {
		return 0
	}
	if v > 1 {
		return 1
	}
	return v
}

func clipConvexPolygon(subject, clip OCRPolygon) OCRPolygon {
	if len(subject) < 3 || len(clip) < 3 {
		return nil
	}
	clipper := cloneOCRPolygon(clip)
	if signedPolygonArea(clipper) < 0 {
		for i, j := 0, len(clipper)-1; i < j; i, j = i+1, j-1 {
			clipper[i], clipper[j] = clipper[j], clipper[i]
		}
	}
	output := cloneOCRPolygon(subject)
	for i := range clipper {
		if len(output) == 0 {
			return nil
		}
		a := clipper[i]
		b := clipper[(i+1)%len(clipper)]
		input := output
		output = make(OCRPolygon, 0, len(input)+1)
		prev := input[len(input)-1]
		prevInside := cross(b[0]-a[0], b[1]-a[1], prev[0]-a[0], prev[1]-a[1]) >= -1e-12
		for _, cur := range input {
			curInside := cross(b[0]-a[0], b[1]-a[1], cur[0]-a[0], cur[1]-a[1]) >= -1e-12
			if curInside {
				if !prevInside {
					output = append(output, lineIntersection(prev, cur, a, b))
				}
				output = append(output, cur)
			} else if prevInside {
				output = append(output, lineIntersection(prev, cur, a, b))
			}
			prev = cur
			prevInside = curInside
		}
	}
	return output
}

func lineIntersection(p1, p2, a, b [2]float64) [2]float64 {
	rx, ry := p2[0]-p1[0], p2[1]-p1[1]
	sx, sy := b[0]-a[0], b[1]-a[1]
	den := cross(rx, ry, sx, sy)
	if math.Abs(den) < 1e-15 {
		return p1
	}
	qpx, qpy := a[0]-p1[0], a[1]-p1[1]
	t := cross(qpx, qpy, sx, sy) / den
	return [2]float64{p1[0] + t*rx, p1[1] + t*ry}
}

func polygonBBox(p OCRPolygon) [4]float64 {
	if len(p) == 0 {
		return [4]float64{}
	}
	box := [4]float64{p[0][0], p[0][1], p[0][0], p[0][1]}
	for _, pt := range p[1:] {
		if pt[0] < box[0] {
			box[0] = pt[0]
		}
		if pt[1] < box[1] {
			box[1] = pt[1]
		}
		if pt[0] > box[2] {
			box[2] = pt[0]
		}
		if pt[1] > box[3] {
			box[3] = pt[1]
		}
	}
	return box
}

func normalizedBoxIoU(a, b [4]float64) float64 {
	ix1 := math.Max(a[0], b[0])
	iy1 := math.Max(a[1], b[1])
	ix2 := math.Min(a[2], b[2])
	iy2 := math.Min(a[3], b[3])
	iw := ix2 - ix1
	ih := iy2 - iy1
	if iw <= 0 || ih <= 0 {
		return 0
	}
	inter := iw * ih
	areaA := (a[2] - a[0]) * (a[3] - a[1])
	areaB := (b[2] - b[0]) * (b[3] - b[1])
	union := areaA + areaB - inter
	if union <= 0 {
		return 0
	}
	v := inter / union
	if v > 1 {
		return 1
	}
	return v
}

func unionBox(a, b [4]float64) [4]float64 {
	return [4]float64{
		math.Min(a[0], b[0]),
		math.Min(a[1], b[1]),
		math.Max(a[2], b[2]),
		math.Max(a[3], b[3]),
	}
}

func f1Score(precision, recall float64) float64 {
	if precision+recall <= 0 {
		return 0
	}
	return 2 * precision * recall / (precision + recall)
}

func ratioInt(num, den int) float64 {
	if den == 0 {
		return 0
	}
	return float64(num) / float64(den)
}

func boolInt(v bool) int {
	if v {
		return 1
	}
	return 0
}
