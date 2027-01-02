package protocoleval

import (
	"math"
	"testing"
)

func near(t *testing.T, name string, got, want float64) {
	t.Helper()
	if math.Abs(got-want) > 1e-12 {
		t.Fatalf("%s=%v want %v", name, got, want)
	}
}

func intPtr(v int) *int { return &v }

func coordPtr(v []int) *[]int { return &v }

func TestEvaluateCoreProtocolMetrics(t *testing.T) {
	cfg := DefaultConfig()
	cases := []Case{
		{
			ID: "det_ok", Task: "detection", ImageWidth: 100, ImageHeight: 100,
			Response: `<ref>person</ref><box><100><100><500><500>,<600><600><900><900></box><|im_end|>`,
			GTCount:  2,
			GTBoxes: []GTBox{
				{Box: [4]float64{0.1, 0.1, 0.5, 0.5}},
				{Box: [4]float64{0.6, 0.6, 0.9, 0.9}},
			},
		},
		{
			ID: "no_target_false_alarm", Task: "detection", ImageWidth: 100, ImageHeight: 100,
			Response: `<box><0><0><1000><1000></box>`, GTCount: 0,
		},
		{
			ID: "no_target_clean", Task: "detection", ImageWidth: 100, ImageHeight: 100,
			Response: "", GTCount: 0,
		},
		{
			ID: "small_miss", Task: "detection", ImageWidth: 100, ImageHeight: 100,
			Response: `<box><500><500><900><900></box>`,
			GTCount:  1,
			GTBoxes:  []GTBox{{Box: [4]float64{0.2, 0.2, 0.25, 0.25}}},
		},
		{
			ID: "seg_missing_obj", Task: "segmentation", ImageWidth: 100, ImageHeight: 100,
			Response: `<ref>all</ref><box><100><100><500><500>,<600><600><900><900></box>`,
			GTCount:  2,
			GTBoxes: []GTBox{
				{Box: [4]float64{0.1, 0.1, 0.5, 0.5}},
				{Box: [4]float64{0.6, 0.6, 0.9, 0.9}},
			},
			ExpectedOBJCount: intPtr(2),
		},
		{
			ID: "ocr_exact", Task: "ocr", ImageWidth: 100, ImageHeight: 100,
			Response: "  OCR  测试\n", GTCount: 1, GTText: "OCR 测试",
		},
		{
			ID: "ocr_grounding", Task: "ocr_grounding", ImageWidth: 100, ImageHeight: 100,
			Response:            `<ref>你好</ref><box><100><100><500><500></box>`,
			GTCount:             1,
			GTBoxes:             []GTBox{{Box: [4]float64{0.1, 0.1, 0.5, 0.5}, Text: "你好"}},
			GTText:              "你好",
			ExpectedCoordinates: coordPtr([]int{100, 100, 500, 500}),
		},
	}

	got, err := Evaluate(cases, cfg)
	if err != nil {
		t.Fatalf("Evaluate: %v", err)
	}
	s := got.Summary
	if s.Cases != 7 || s.ObjectCases != 6 || s.NoTargetCases != 2 || s.NoTargetFalseAlarms != 1 {
		t.Fatalf("counts cases=%d object=%d no_target=%d fa=%d", s.Cases, s.ObjectCases, s.NoTargetCases, s.NoTargetFalseAlarms)
	}
	near(t, "syntax_ok_rate", s.SyntaxOKRate, 6.0/7.0)
	near(t, "empty_prediction_rate", s.EmptyPredictionRate, 1.0/6.0)
	near(t, "no_target_false_alarm_rate", s.NoTargetFalseAlarmRate, 0.5)
	near(t, "obj_presence_accuracy", s.OBJPresenceAccuracy, 6.0/7.0)
	near(t, "obj_count_exact_rate", s.OBJCountExactRate, 6.0/7.0)
	near(t, "obj_expected_predicted_rate", s.OBJExpectedPredictedRate, 0.0)
	near(t, "obj_false_positive_rate", s.OBJFalsePositiveRate, 0.0)
	if s.OBJExpectedCases != 1 || s.OBJNoExpectedCases != 6 {
		t.Fatalf("obj strata expected=%d no_expected=%d", s.OBJExpectedCases, s.OBJNoExpectedCases)
	}
	near(t, "coordinate_token_match_rate", s.CoordinateTokenMatchRate, 20.0/28.0)
	if s.CoordinateCases != 5 || s.CoordinateTokenMatches != 20 || s.CoordinateTokenTotal != 28 {
		t.Fatalf("coord cases=%d matches=%d total=%d", s.CoordinateCases, s.CoordinateTokenMatches, s.CoordinateTokenTotal)
	}
	near(t, "count_exact_rate", s.CountExactRate, 5.0/6.0)
	near(t, "count_mae", s.CountMAE, 1.0/6.0)
	if len(s.BoxMetrics) != 2 {
		t.Fatalf("box metrics len=%d", len(s.BoxMetrics))
	}
	// TP 3 + 1 OCR grounding = 4? det_ok has 2, small_miss 0, seg has 2,
	// no_target_false_alarm 1 FP, ocr_grounding 1 => TP 5, FP 1, FN 1.
	if s.BoxMetrics[0].Threshold != 0.5 || s.BoxMetrics[0].TP != 5 || s.BoxMetrics[0].FP != 2 || s.BoxMetrics[0].FN != 1 {
		t.Fatalf("box@0.5=%+v", s.BoxMetrics[0])
	}
	if s.BoxMetrics[1].Threshold != 0.75 || s.BoxMetrics[1].TP != 5 {
		t.Fatalf("box@0.75=%+v", s.BoxMetrics[1])
	}
	near(t, "box@0.5 precision", s.BoxMetrics[0].Precision, 5.0/7.0)
	near(t, "box@0.5 recall", s.BoxMetrics[0].Recall, 5.0/6.0)
	near(t, "box@0.5 mean_iou", s.BoxMetrics[0].MeanIOU, 1.0)
	if len(s.SmallObjectRecall) != 2 || s.SmallObjectRecall[0].GT != 1 || s.SmallObjectRecall[0].Matched != 0 {
		t.Fatalf("small recall=%+v", s.SmallObjectRecall)
	}
	if len(s.DenseRecall) != 2 || s.DenseRecall[0].GT != 0 {
		t.Fatalf("dense recall=%+v", s.DenseRecall)
	}
	if s.OCRCases != 2 || s.OCRExactRate != 1 || s.OCRMeanCER != 0 {
		t.Fatalf("ocr cases=%d exact=%v cer=%v", s.OCRCases, s.OCRExactRate, s.OCRMeanCER)
	}
	if s.OCRBoxMetrics[0].TP != 1 || s.OCRBoxMetrics[0].FN != 0 {
		t.Fatalf("ocr box=%+v", s.OCRBoxMetrics[0])
	}
	if len(s.CountBuckets) != 4 {
		t.Fatalf("count buckets len=%d", len(s.CountBuckets))
	}
	for i, label := range []string{"0", "1", "2-5", ">5"} {
		if s.CountBuckets[i].Bucket != label {
			t.Fatalf("bucket[%d]=%q want %q", i, s.CountBuckets[i].Bucket, label)
		}
	}
	if s.CountBuckets[0].Cases != 2 || s.CountBuckets[0].NoTargetFalseAlarms != 1 {
		t.Fatalf("bucket 0=%+v", s.CountBuckets[0])
	}
	if s.CountBuckets[1].Cases != 2 || s.CountBuckets[2].Cases != 2 || s.CountBuckets[3].Cases != 0 {
		t.Fatalf("bucket cases=%+v", s.CountBuckets)
	}
	seg := got.Cases[4]
	if seg.PredictedOBJCount != 0 || seg.ExpectedOBJCount != 2 || seg.OBJCountMatch || seg.OBJPresenceMatch {
		t.Fatalf("seg obj metrics=%+v", seg)
	}
	if got.Cases[1].FalseAlarm != true || got.Cases[2].FalseAlarm != false {
		t.Fatalf("false alarms case1=%v case2=%v", got.Cases[1].FalseAlarm, got.Cases[2].FalseAlarm)
	}
	if got.Cases[5].OCR == nil || !got.Cases[5].OCR.Exact || got.Cases[5].OCR.CER != 0 {
		t.Fatalf("ocr exact=%+v", got.Cases[5].OCR)
	}
}

func TestEvaluateDenseAndSmallRecall(t *testing.T) {
	boxes := make([]GTBox, 0, 6)
	response := ""
	for i := 0; i < 6; i++ {
		x1 := 0.05 + float64(i)*0.1
		box := [4]float64{x1, 0.1, x1 + 0.08, 0.3}
		boxes = append(boxes, GTBox{Box: box})
		response += `<box><` +
			itoa(int(box[0]*1000)) + `><` + itoa(int(box[1]*1000)) + `><` +
			itoa(int(box[2]*1000)) + `><` + itoa(int(box[3]*1000)) + `></box>`
	}
	// Add a small hit case so small recall is exercised.
	cases := []Case{
		{ID: "dense", Task: "detection", ImageWidth: 1000, ImageHeight: 1000, Response: response, GTCount: 6, GTBoxes: boxes},
		{
			ID: "small_hit", Task: "detection", ImageWidth: 1000, ImageHeight: 1000,
			Response: `<box><200><200><250><250></box>`, GTCount: 1,
			GTBoxes: []GTBox{{Box: [4]float64{0.2, 0.2, 0.25, 0.25}}},
		},
	}
	got, err := Evaluate(cases, DefaultConfig())
	if err != nil {
		t.Fatalf("Evaluate: %v", err)
	}
	s := got.Summary
	if len(s.DenseRecall) != 2 || s.DenseRecall[0].GT != 6 || s.DenseRecall[0].Matched != 6 {
		t.Fatalf("dense recall=%+v", s.DenseRecall)
	}
	near(t, "dense recall", s.DenseRecall[0].Recall, 1)
	if len(s.SmallObjectRecall) != 2 || s.SmallObjectRecall[0].GT != 1 || s.SmallObjectRecall[0].Matched != 1 {
		t.Fatalf("small recall=%+v", s.SmallObjectRecall)
	}
	near(t, "small recall", s.SmallObjectRecall[0].Recall, 1)
	if s.CountBuckets[3].Cases != 1 || s.CountBuckets[3].CountExactRate != 1 {
		t.Fatalf("dense bucket=%+v", s.CountBuckets[3])
	}
}

func TestEvaluateValidation(t *testing.T) {
	base := Case{ID: "a", Task: "detection", ImageWidth: 10, ImageHeight: 10, Response: "", GTCount: 0}
	if _, err := Evaluate(nil, DefaultConfig()); err == nil {
		t.Fatal("expected error for no cases")
	}
	if _, err := Evaluate([]Case{base}, Config{}); err == nil {
		t.Fatal("expected error for empty thresholds")
	}
	if _, err := Evaluate([]Case{base}, Config{BoxIoUThresholds: []float64{0.75, 0.5}, SmallObjectAreaRatio: 0.01, DenseGTThreshold: 5}); err == nil {
		t.Fatal("expected error for unordered thresholds")
	}
	dup := base
	dup.ID = "a"
	if _, err := Evaluate([]Case{base, dup}, DefaultConfig()); err == nil {
		t.Fatal("expected error for duplicate id")
	}
	badBox := base
	badBox.GTCount = 1
	badBox.GTBoxes = []GTBox{{Box: [4]float64{0.5, 0.1, 0.4, 0.2}}}
	if _, err := Evaluate([]Case{badBox}, DefaultConfig()); err == nil {
		t.Fatal("expected error for invalid box")
	}
	badCoord := base
	badCoord.ExpectedCoordinates = coordPtr([]int{1001})
	if _, err := Evaluate([]Case{badCoord}, DefaultConfig()); err == nil {
		t.Fatal("expected error for out-of-range coordinate")
	}
}

func TestOCRAndTokenHelpers(t *testing.T) {
	r := EvaluateOCR("你好，世界！", "你好，世")
	if r.Exact || r.EditDistance != 2 || r.GTLength != 6 || r.PredLength != 4 {
		t.Fatalf("ocr result=%+v", r)
	}
	near(t, "cer", r.CER, 2.0/6.0)
	if got := NormalizeOCRText(" \tA\u00a0 B\n"); got != "A B" {
		t.Fatalf("normalize=%q", got)
	}
	// Unicode digits and >4-digit tokens.
	coords := ExtractCoordinateTokens(`<١٠><00><12345><1000><x>|<0000>`)
	want := []int{10, 0, 1000, 0}
	if len(coords) != len(want) {
		t.Fatalf("coords=%v want %v", coords, want)
	}
	for i := range want {
		if coords[i] != want[i] {
			t.Fatalf("coords=%v want %v", coords, want)
		}
	}
	if got := CountOBJTokens(`<obj> x <OBJ><|im_end|><OBJ>`); got != 2 {
		t.Fatalf("obj count=%d want 2", got)
	}
	if got := expectedCoordinatesFromBoxes([]GTBox{{Box: [4]float64{0.1009, 0, 0.9999, 1}}}); len(got) != 4 ||
		got[0] != 100 || got[1] != 0 || got[2] != 999 || got[3] != 1000 {
		t.Fatalf("derived coords=%v", got)
	}
}

func itoa(v int) string {
	if v == 0 {
		return "0"
	}
	var buf [8]byte
	i := len(buf)
	for v > 0 {
		i--
		buf[i] = byte('0' + v%10)
		v /= 10
	}
	return string(buf[i:])
}
