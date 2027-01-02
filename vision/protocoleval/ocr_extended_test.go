package protocoleval

import (
	"reflect"
	"testing"
)

func squarePoly(x1, y1, x2, y2 float64) OCRPolygon {
	return OCRPolygon{{x1, y1}, {x2, y1}, {x2, y2}, {x1, y2}}
}

func diamondPoly(x1, y1, x2, y2 float64) OCRPolygon {
	mx := (x1 + x2) / 2
	my := (y1 + y2) / 2
	return OCRPolygon{{mx, y1}, {x2, my}, {mx, y2}, {x1, my}}
}

func TestTokenizeOCRWordsWithConfigModes(t *testing.T) {
	cases := []struct {
		mode OCRWordMode
		in   string
		want []string
	}{
		{OCRWordModeRune, "停止安全出口", []string{"停", "止", "安", "全", "出", "口"}},
		{OCRWordModeCJKBigram, "停止安全出口", []string{"停止", "止安", "安全", "全出", "出口"}},
		{OCRWordModeCJKBigram, "你", []string{"你"}},
		{OCRWordModeWord, "停止安全出口", []string{"停止安全出口"}},
		{OCRWordModeWord, "Hello, 世界! 123", []string{"Hello", "世界", "123"}},
		{OCRWordModeCJKBigram, "Hello世界123", []string{"Hello", "世界", "123"}},
		{OCRWordModeWord, "", []string{}},
	}
	for _, tc := range cases {
		got, err := TokenizeOCRWordsWithConfig(tc.in, tc.mode)
		if err != nil {
			t.Fatalf("TokenizeOCRWordsWithConfig(%q,%q): %v", tc.in, tc.mode, err)
		}
		if !reflect.DeepEqual(got, tc.want) {
			t.Errorf("mode=%s in=%q got=%q want=%q", tc.mode, tc.in, got, tc.want)
		}
	}
	if _, err := TokenizeOCRWordsWithConfig("x", OCRWordMode("bogus")); err == nil {
		t.Fatal("unknown word mode did not error")
	}
}

func TestEvaluateOCRWordsWithConfigModes(t *testing.T) {
	cases := []struct {
		mode    OCRWordMode
		exact   bool
		wer     float64
		edit    int
		gtWords int
	}{
		{OCRWordModeRune, false, 1.0 / 6.0, 1, 6},
		{OCRWordModeCJKBigram, false, 0.4, 2, 5},
		{OCRWordModeWord, false, 1.0, 1, 1},
	}
	for _, tc := range cases {
		got, err := EvaluateOCRWordsWithConfig("停止安全出口", "停止安全入口", tc.mode)
		if err != nil {
			t.Fatalf("mode %s: %v", tc.mode, err)
		}
		if got.Exact != tc.exact || got.WER != tc.wer || got.EditDistance != tc.edit || got.GTWordCount != tc.gtWords {
			t.Errorf("mode %s got %+v want exact=%v wer=%v edit=%d gtWords=%d", tc.mode, got, tc.exact, tc.wer, tc.edit, tc.gtWords)
		}
	}
}

func TestPolygonIoUKnownAreas(t *testing.T) {
	sq := squarePoly(0.1, 0.1, 0.5, 0.5)
	diamond := diamondPoly(0.1, 0.1, 0.5, 0.5)
	if got := polygonIoU(sq, sq); got != 1 {
		t.Fatalf("identical polygon IoU=%v want 1", got)
	}
	if got := polygonIoU(sq, diamond); got < 0.499999 || got > 0.500001 {
		t.Fatalf("diamond/square polygon IoU=%v want 0.5", got)
	}
	if got := polygonIoU(sq, squarePoly(0.6, 0.6, 0.9, 0.9)); got != 0 {
		t.Fatalf("disjoint polygon IoU=%v want 0", got)
	}
	if got := normalizedBoxIoU(polygonBBox(sq), polygonBBox(diamond)); got != 1 {
		t.Fatalf("diamond/square box IoU=%v want 1", got)
	}
}

func TestEvaluateOCRExtendedPolygonAndOrder(t *testing.T) {
	cfg := DefaultOCRExtendedConfig()
	cases := []OCRGeometryCase{
		{
			ID:          "ordered",
			ImageWidth:  100,
			ImageHeight: 100,
			GTRegions: []OCRRegion{
				{Text: "停止安全出口", Line: 1, Polygon: squarePoly(0.1, 0.1, 0.9, 0.3)},
				{Text: "你好世界", Line: 2, Polygon: squarePoly(0.1, 0.4, 0.9, 0.6)},
			},
			Response: "<ref>停止安全出口</ref><box><100><100><900><300></box>" +
				"<ref>你好世界</ref><box><100><400><900><600></box><|im_end|>",
		},
		{
			ID:          "swapped",
			ImageWidth:  100,
			ImageHeight: 100,
			GTRegions: []OCRRegion{
				{Text: "停止安全出口", Line: 1, Polygon: squarePoly(0.1, 0.1, 0.9, 0.3)},
				{Text: "你好世界", Line: 2, Polygon: squarePoly(0.1, 0.4, 0.9, 0.6)},
			},
			Response: "<ref>你好世界</ref><box><100><400><900><600></box>" +
				"<ref>停止安全出口</ref><box><100><100><900><300></box><|im_end|>",
		},
		{
			ID:          "missing_typo",
			ImageWidth:  100,
			ImageHeight: 100,
			GTRegions: []OCRRegion{
				{Text: "停止安全出口", Line: 1, Polygon: squarePoly(0.1, 0.1, 0.9, 0.3)},
				{Text: "你好世界", Line: 2, Polygon: squarePoly(0.1, 0.4, 0.9, 0.6)},
			},
			Response: "<ref>停止安全入口</ref><box><100><100><900><300></box>",
		},
		{
			ID:          "rotated_polygon_vs_box",
			ImageWidth:  100,
			ImageHeight: 100,
			GTRegions: []OCRRegion{
				{Text: "旋转文字", Line: 1, Polygon: diamondPoly(0.1, 0.1, 0.5, 0.5)},
			},
			PredRegions: []OCRRegion{
				{Text: "旋转文字", Line: 1, Polygon: squarePoly(0.1, 0.1, 0.5, 0.5)},
			},
		},
	}
	got, err := EvaluateOCRExtended(cases, cfg)
	if err != nil {
		t.Fatalf("EvaluateOCRExtended: %v", err)
	}
	if got.Summary.Cases != 4 || len(got.Cases) != 4 {
		t.Fatalf("cases=%d/%d", got.Summary.Cases, len(got.Cases))
	}
	ordered := got.Cases[0]
	if ordered.PolygonMetrics[0].TP != 2 || ordered.PolygonMetrics[1].TP != 2 {
		t.Fatalf("ordered polygon metrics=%+v", ordered.PolygonMetrics)
	}
	if !ordered.ReadingOrder.OrderExact || !ordered.ReadingOrder.LineOrderExact {
		t.Fatalf("ordered reading order=%+v", ordered.ReadingOrder)
	}
	if ordered.Text.CER != 0 || !ordered.Text.Exact || len(ordered.Text.WordMetrics) != 3 {
		t.Fatalf("ordered text=%+v", ordered.Text)
	}
	swapped := got.Cases[1]
	if swapped.ReadingOrder.OrderExact || swapped.ReadingOrder.Inversions != 1 ||
		swapped.ReadingOrder.PairwiseCorrect != 0 || swapped.ReadingOrder.PairwiseTotal != 1 {
		t.Fatalf("swapped reading order=%+v", swapped.ReadingOrder)
	}
	if swapped.ReadingOrder.LineOrderExact || swapped.ReadingOrder.LineInversions != 1 {
		t.Fatalf("swapped line order=%+v", swapped.ReadingOrder)
	}
	missing := got.Cases[2]
	if missing.Lines.MatchedLines != 1 || missing.Lines.GTLineCount != 2 ||
		missing.Lines.Recall != 0.5 || missing.Lines.Precision != 1 || missing.Lines.ExactLines != 0 {
		t.Fatalf("missing lines=%+v", missing.Lines)
	}
	if missing.ReadingOrder.OrderExact || missing.ReadingOrder.MatchedRegions != 1 || missing.ReadingOrder.UnmatchedGT != 1 {
		t.Fatalf("missing reading order=%+v", missing.ReadingOrder)
	}
	rot := got.Cases[3]
	if rot.PolygonMetrics[0].TP != 1 || rot.PolygonMetrics[1].TP != 0 {
		t.Fatalf("rotated polygon metrics=%+v", rot.PolygonMetrics)
	}
	if rot.BoxMetrics[0].TP != 1 || rot.BoxMetrics[1].TP != 1 {
		t.Fatalf("rotated box baseline metrics=%+v", rot.BoxMetrics)
	}
	if got.Summary.ReadingOrder.Cases != 4 || got.Summary.ReadingOrder.OrderExactCases != 2 {
		t.Fatalf("reading order summary=%+v", got.Summary.ReadingOrder)
	}
	if got.Summary.Text.Cases != 4 || len(got.Summary.Text.WordModes) != 3 {
		t.Fatalf("text summary=%+v", got.Summary.Text)
	}
}

func TestEvaluateOCRExtendedMultiRegionLine(t *testing.T) {
	cfg := DefaultOCRExtendedConfig()
	c := OCRGeometryCase{
		ID:          "multi_region_line",
		ImageWidth:  100,
		ImageHeight: 100,
		GTRegions: []OCRRegion{
			{Text: "Hello", Line: 1, Polygon: squarePoly(0.1, 0.1, 0.4, 0.3)},
			{Text: "世界", Line: 1, Polygon: squarePoly(0.5, 0.1, 0.9, 0.3)},
		},
		PredRegions: []OCRRegion{
			{Text: "Hello", Line: 1, Polygon: squarePoly(0.1, 0.1, 0.4, 0.3)},
			{Text: "世界", Line: 1, Polygon: squarePoly(0.5, 0.1, 0.9, 0.3)},
		},
	}
	got, err := EvaluateOCRExtended([]OCRGeometryCase{c}, cfg)
	if err != nil {
		t.Fatalf("EvaluateOCRExtended: %v", err)
	}
	lr := got.Cases[0].Lines
	if lr.GTLineCount != 1 || lr.PredLineCount != 1 || lr.MatchedLines != 1 || lr.ExactLines != 1 {
		t.Fatalf("multi-region lines=%+v", lr)
	}
	if lr.Lines[0].GTText != "Hello 世界" || lr.Lines[0].WER != 0 || lr.Lines[0].CER != 0 {
		t.Fatalf("multi-region line detail=%+v", lr.Lines[0])
	}
}

func TestEvaluateOCRExtendedRejectsInvalidInputs(t *testing.T) {
	cfg := DefaultOCRExtendedConfig()
	valid := OCRGeometryCase{
		ID:          "ok",
		ImageWidth:  100,
		ImageHeight: 100,
		GTRegions:   []OCRRegion{{Text: "a", Line: 1, Polygon: squarePoly(0.1, 0.1, 0.5, 0.5)}},
	}
	mutations := []struct {
		name string
		cfg  OCRExtendedConfig
		mod  func(*[]OCRGeometryCase)
	}{
		{"unknown_mode", OCRExtendedConfig{PolygonIoUThresholds: []float64{0.5}, LineMatchIoUThreshold: 0.5, WordModes: []OCRWordMode{"bad"}}, nil},
		{"dup_mode", OCRExtendedConfig{PolygonIoUThresholds: []float64{0.5}, LineMatchIoUThreshold: 0.5, WordModes: []OCRWordMode{OCRWordModeRune, OCRWordModeRune}}, nil},
		{"threshold_order", OCRExtendedConfig{PolygonIoUThresholds: []float64{0.75, 0.5}, LineMatchIoUThreshold: 0.5, WordModes: []OCRWordMode{OCRWordModeRune}}, nil},
		{"line_threshold", OCRExtendedConfig{PolygonIoUThresholds: []float64{0.5}, LineMatchIoUThreshold: 0, WordModes: []OCRWordMode{OCRWordModeRune}}, nil},
		{"too_few_points", cfg, func(cs *[]OCRGeometryCase) {
			(*cs)[0].GTRegions[0].Polygon = OCRPolygon{{0.1, 0.1}, {0.2, 0.2}}
		}},
		{"out_of_range", cfg, func(cs *[]OCRGeometryCase) {
			(*cs)[0].GTRegions[0].Polygon = squarePoly(0.1, 0.1, 1.2, 0.5)
		}},
		{"concave", cfg, func(cs *[]OCRGeometryCase) {
			(*cs)[0].GTRegions[0].Polygon = OCRPolygon{{0.1, 0.1}, {0.6, 0.1}, {0.3, 0.3}, {0.6, 0.6}, {0.1, 0.6}}
		}},
		{"bad_line", cfg, func(cs *[]OCRGeometryCase) { (*cs)[0].GTRegions[0].Line = 0 }},
		{"both_pred_sources", cfg, func(cs *[]OCRGeometryCase) {
			(*cs)[0].Response = "<ref>a</ref><box><100><100><500><500></box>"
			(*cs)[0].PredRegions = []OCRRegion{{Text: "a", Line: 1, Polygon: squarePoly(0.1, 0.1, 0.5, 0.5)}}
		}},
		{"response_zero_area", cfg, func(cs *[]OCRGeometryCase) {
			(*cs)[0].Response = "<ref>a</ref><box><100><100><100><500></box>"
		}},
		{"dup_case", cfg, func(cs *[]OCRGeometryCase) { *cs = append(*cs, (*cs)[0]) }},
		{"empty_case_id", cfg, func(cs *[]OCRGeometryCase) { (*cs)[0].ID = " " }},
	}
	for _, tc := range mutations {
		t.Run(tc.name, func(t *testing.T) {
			cases := []OCRGeometryCase{valid}
			if tc.mod != nil {
				tc.mod(&cases)
			}
			if _, err := EvaluateOCRExtended(cases, tc.cfg); err == nil {
				t.Fatalf("mutation %s did not error", tc.name)
			}
		})
	}
}

func TestEvaluateOrderInversions(t *testing.T) {
	o := evaluateOrder([]int{2, 0, 1}, 3, 3)
	if o.orderExact || o.inversions != 2 || o.pairwiseCorrect != 1 || o.pairwiseTotal != 3 {
		t.Fatalf("order stats=%+v", o)
	}
}
