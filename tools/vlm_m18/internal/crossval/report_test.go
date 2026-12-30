package crossval

import (
	"math"
	"reflect"
	"testing"
)

func near(t *testing.T, name string, got, want float64) {
	t.Helper()
	if math.Abs(got-want) > 1e-9 {
		t.Fatalf("%s=%v want %v", name, got, want)
	}
}

func TestSummarizeExamplesKind(t *testing.T) {
	recs := []Record{
		{
			File: "a.jpg", SourceWidth: 1280, SourceHeight: 720, WorkWidth: 1280, WorkHeight: 720, WorkPixels: 1280 * 720,
			PreprocessMS: 10, VLMRunMS: 100, YOLORunMS: 50,
			VLMFinishReason: "stop",
			VLMBoxes:        [][4]float64{{0, 0, 10, 10}},
			YOLOBoxes:       [][4]float64{{0, 0, 10, 10}},
			VLMMasks:        1, YOLOMasks: 1,
			MaskPairs: []MaskPair{{MaskIoU: 0.8, MaskDice: 0.9, MaskMAE: 0.1, BoundaryF1: 0.7}},
		},
		{
			File: "b.jpg", SourceWidth: 1920, SourceHeight: 1088, WorkWidth: 1280, WorkHeight: 725, WorkPixels: 1280 * 725, Resized: true,
			PreprocessMS: 20, VLMRunMS: 200, YOLORunMS: 100,
			VLMFinishReason: "max_new_tokens",
			VLMBoxes:        [][4]float64{{0, 0, 10, 10}, {100, 100, 110, 110}},
			YOLOBoxes:       [][4]float64{{0, 0, 10, 10}},
			VLMMasks:        1, YOLOMasks: 1,
			MaskPairs: []MaskPair{{MaskIoU: 0.6, MaskDice: 0.7, MaskMAE: 0.2, BoundaryF1: 0.5}},
		},
	}
	s := Summarize(KindExamples, recs)
	if s.Images != 2 || s.Errors != 0 || s.ResizedImages != 1 {
		t.Fatalf("counts: %+v", s)
	}
	if s.VLMBoxes != 3 || s.VLMMasks != 2 || s.YOLOBoxes != 2 || s.YOLOMasks != 2 || s.VLMTruncated != 1 {
		t.Fatalf("box/mask counts: %+v", s)
	}
	if s.GTEval != nil {
		t.Fatalf("examples kind must not emit gt_eval")
	}
	if s.VLMvsYOLO.TP != 2 || s.VLMvsYOLO.FP != 1 || s.VLMvsYOLO.FN != 0 {
		t.Fatalf("vlm_vs_yolo counts: %+v", s.VLMvsYOLO)
	}
	near(t, "precision", s.VLMvsYOLO.Precision, 0.666667)
	near(t, "recall", s.VLMvsYOLO.Recall, 1)
	near(t, "f1", s.VLMvsYOLO.F1, 0.8)
	near(t, "mean_iou", s.VLMvsYOLO.MeanIoU, 1)
	if s.MaskPairs != 2 {
		t.Fatalf("mask_pairs=%d", s.MaskPairs)
	}
	near(t, "mask_mean_iou", s.MaskMeanIoU, 0.7)
	near(t, "mask_mean_dice", s.MaskMeanDice, 0.8)
	near(t, "mask_mean_mae", s.MaskMeanMAE, 0.15)
	near(t, "mask_mean_boundary_f1", s.MaskMeanBoundaryF1, 0.6)
	near(t, "mask_iou_p50", s.MaskIoUP50, 0.7)
	near(t, "mask_dice_p50", s.MaskDiceP50, 0.8)
	near(t, "preprocess_ms_p50", s.PreprocessMSP50, 15)
	near(t, "preprocess_ms_p95", s.PreprocessMSP95, 19.5)
	near(t, "vlm_request_ms_p50", s.VLMRequestMSP50, 150)
	near(t, "vlm_request_ms_p95", s.VLMRequestMSP95, 195)
	near(t, "yolo_request_ms_p50", s.YOLORequestMSP50, 75)
	near(t, "yolo_request_ms_p95", s.YOLORequestMSP95, 97.5)
	near(t, "total_wall_ms_p50", s.TotalWallMSP50, 240)
	near(t, "total_wall_ms_p95", s.TotalWallMSP95, 312)
}

func TestSummarizeRevisedGTKind(t *testing.T) {
	recs := []Record{
		{
			File: "a.jpg", PreprocessMS: 5, VLMRunMS: 20, YOLORunMS: 10,
			VLMBoxes:  [][4]float64{{0, 0, 10, 10}},
			YOLOBoxes: [][4]float64{{0, 0, 10, 10}},
			GTBoxes:   [][4]float64{{0, 0, 10, 10}},
		},
		{
			File: "b.jpg", PreprocessMS: 15, VLMRunMS: 40, YOLORunMS: 20,
			VLMBoxes: [][4]float64{{20, 20, 30, 30}},
			GTBoxes:  [][4]float64{},
		},
	}
	s := Summarize(KindRevisedGT, recs)
	if s.GTEval == nil {
		t.Fatal("revised_gt must emit gt_eval")
	}
	g := s.GTEval
	if g.Images != 2 || g.GTBoxes != 1 || g.EmptyGTImages != 1 || g.VLMFalseAlarmImages != 1 || g.YOLOFalseAlarmImages != 0 {
		t.Fatalf("gt counts: %+v", g)
	}
	near(t, "vlm_count_mae", g.VLMCountMAE, 0.5)
	near(t, "vlm_count_exact_rate", g.VLMCountExactRate, 0.5)
	near(t, "yolo_count_mae", g.YOLOCountMAE, 0)
	near(t, "yolo_count_exact_rate", g.YOLOCountExactRate, 1)
	if g.VLMBoxes.TP != 1 || g.VLMBoxes.FP != 1 || g.VLMBoxes.FN != 0 {
		t.Fatalf("vlm gt counts: %+v", g.VLMBoxes)
	}
	near(t, "vlm precision", g.VLMBoxes.Precision, 0.5)
	near(t, "vlm recall", g.VLMBoxes.Recall, 1)
	near(t, "vlm f1", g.VLMBoxes.F1, 0.666667)
	near(t, "vlm mean iou", g.VLMBoxes.MeanIoU, 1)
	if g.YOLOBoxes.TP != 1 || g.YOLOBoxes.FP != 0 || g.YOLOBoxes.FN != 0 {
		t.Fatalf("yolo gt counts: %+v", g.YOLOBoxes)
	}
	near(t, "yolo precision", g.YOLOBoxes.Precision, 1)
	near(t, "yolo f1", g.YOLOBoxes.F1, 1)
	// VLM-vs-YOLO on these records: r1 TP, r2 VLM FP.
	if s.VLMvsYOLO.TP != 1 || s.VLMvsYOLO.FP != 1 || s.VLMvsYOLO.FN != 0 {
		t.Fatalf("vlm_vs_yolo: %+v", s.VLMvsYOLO)
	}
	near(t, "vlm_vs_yolo precision", s.VLMvsYOLO.Precision, 0.5)
}

func TestSummarizeEmptyAndErrors(t *testing.T) {
	s := Summarize(KindExamples, nil)
	if s.Images != 0 || s.Errors != 0 || s.GTEval != nil || s.MaskPairs != 0 {
		t.Fatalf("empty summary: %+v", s)
	}
	for _, f := range []float64{
		s.MaskMeanIoU, s.MaskMeanDice, s.MaskMeanMAE, s.MaskMeanBoundaryF1,
		s.MaskIoUP50, s.MaskDiceP50,
		s.PreprocessMSP50, s.PreprocessMSP95, s.VLMRequestMSP50, s.VLMRequestMSP95,
		s.YOLORequestMSP50, s.YOLORequestMSP95, s.TotalWallMSP50, s.TotalWallMSP95,
	} {
		if f != 0 {
			t.Fatalf("empty summary field should be zero, got %v", f)
		}
	}
	if s.VLMvsYOLO.Precision != 0 || s.VLMvsYOLO.Recall != 1 || s.VLMvsYOLO.F1 != 0 || s.VLMvsYOLO.MeanIoU != 0 {
		t.Fatalf("empty PRF semantics: %+v", s.VLMvsYOLO)
	}
	s = Summarize(KindRevisedGT, []Record{{File: "bad.jpg", Error: "boom"}})
	if s.Images != 1 || s.Errors != 1 {
		t.Fatalf("error counts: %+v", s)
	}
	if s.GTEval == nil || s.GTEval.Images != 1 || s.GTEval.EmptyGTImages != 1 || s.GTEval.VLMCountExactRate != 1 {
		t.Fatalf("error record gt eval: %+v", s.GTEval)
	}
}

func TestSortedUnique(t *testing.T) {
	if got, want := SortedUnique([]string{"b", "a", "b", "c", "a"}), []string{"a", "b", "c"}; !reflect.DeepEqual(got, want) {
		t.Fatalf("got %v want %v", got, want)
	}
	in := []string{"z", "a"}
	got := SortedUnique(in)
	if !reflect.DeepEqual(got, []string{"a", "z"}) {
		t.Fatalf("got %v", got)
	}
	if in[0] != "z" || in[1] != "a" {
		t.Fatalf("input slice was mutated: %v", in)
	}
	if got := SortedUnique(nil); len(got) != 0 {
		t.Fatalf("nil input: %v", got)
	}
}

func TestValidMaskDecodeModeAndV4Schema(t *testing.T) {
	if SchemaVersion != "m18-vlm-crossval-v4" || ToolName != "tools/vlm_m18/crossval" {
		t.Fatalf("unexpected v4 constants: schema=%q tool=%q", SchemaVersion, ToolName)
	}
	for _, mode := range []string{MaskDecodeModeFull, MaskDecodeModeDisabled} {
		if !ValidMaskDecodeMode(mode) {
			t.Fatalf("ValidMaskDecodeMode(%q) = false", mode)
		}
	}
	for _, mode := range []string{"", "FULL", "Disabled", "none", "skip"} {
		if ValidMaskDecodeMode(mode) {
			t.Fatalf("ValidMaskDecodeMode(%q) = true", mode)
		}
	}
	if !ValidMaskProvider(MaskProviderCPU) || !ValidMaskProvider(MaskProviderCUDA) {
		t.Fatal("ValidMaskProvider rejected declared providers")
	}
	for _, provider := range []string{"", "CPU", "GPU", "directml", "cuda-cpu"} {
		if ValidMaskProvider(provider) {
			t.Fatalf("ValidMaskProvider(%q) = true", provider)
		}
	}
	if got := MaskCertification(MaskProviderCPU); got != MaskCertificationCPU {
		t.Fatalf("CPU certification=%q want %q", got, MaskCertificationCPU)
	}
	if got := MaskCertification(MaskProviderCUDA); got != MaskCertificationCUDA {
		t.Fatalf("CUDA certification=%q want %q", got, MaskCertificationCUDA)
	}
	near(t, "CPU parity tolerance", MaskParityTolerance(MaskProviderCPU), MaskCPUGoldenParityTolerance)
	near(t, "CUDA parity tolerance", MaskParityTolerance(MaskProviderCUDA), MaskCUDAGoldenParityTolerance)
}
