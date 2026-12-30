package main

import (
	"sort"
	"strings"
	"testing"
)

func validReport() *report {
	rep := &report{
		SchemaVersion: expectedSchema,
		Tool:          expectedTool,
		GeneratedAt:   "2026-12-30T15:55:55Z",
		ModelsRoot:    "models",
		ExamplesRoot:  "examples",
		ORTLibrary:    "lib/onnxruntime.dll",
		KnownLimitations: []string{
			"edgecrafter PredictBatch fails gemm_input_reshape",
			"dfine_seg PredictBatch fails GatherElements",
		},
	}
	for name, want := range expectedCases {
		c := caseResult{
			Name:                      name,
			Package:                   want.pkg,
			Task:                      want.task,
			Mode:                      want.mode,
			ModelPath:                 "C:/repo/" + want.modelSuffix,
			ModelSHA256:               strings.Repeat("a", 64),
			ModelBytes:                2_000_000,
			InputSize:                 want.inputSize,
			DynamicBatch:              want.dynamicBatch,
			ResizeMode:                want.resizeMode,
			Image:                     "test.png",
			ImageSHA256:               strings.Repeat("b", 64),
			SourceWidth:               800,
			SourceHeight:              534,
			PreprocessSHA256:          strings.Repeat("c", 64),
			PreprocessReferenceSHA256: strings.Repeat("c", 64),
			Predictions:               1,
			OutputSHA256:              strings.Repeat("d", 64),
			PredictMS:                 1.5,
		}
		if want.task == "seg" {
			c.SegMasks = 1
			c.MaskPixels = 100
		}
		if want.mode == "batch" {
			c.BatchSize = 2
			c.BatchSingleParity = true
		}
		rep.Cases = append(rep.Cases, c)
	}
	sort.Slice(rep.Cases, func(i, j int) bool { return rep.Cases[i].Name < rep.Cases[j].Name })
	return rep
}

func caseByName(r *report, name string) *caseResult {
	for i := range r.Cases {
		if r.Cases[i].Name == name {
			return &r.Cases[i]
		}
	}
	panic("missing case " + name)
}

func TestValidateReportValid(t *testing.T) {
	if err := validateReport(validReport()); err != nil {
		t.Fatalf("valid report rejected: %v", err)
	}
}

func TestValidateReportMutations(t *testing.T) {
	tests := []struct {
		name    string
		mutate  func(*report)
		wantErr string
	}{
		{"schema", func(r *report) { r.SchemaVersion = "x" }, "schema_version"},
		{"tool", func(r *report) { r.Tool = "x" }, "tool="},
		{"timestamp", func(r *report) { r.GeneratedAt = "yesterday" }, "generated_at"},
		{"limitations", func(r *report) { r.KnownLimitations = r.KnownLimitations[:1] }, "known_limitations"},
		{"limitation-term", func(r *report) { r.KnownLimitations[0] = "other" }, "missing term"},
		{"case-count", func(r *report) { r.Cases = r.Cases[:1] }, "cases="},
		{"duplicate", func(r *report) { r.Cases[len(r.Cases)-1] = r.Cases[0] }, "duplicated"},
		{"wrong-name", func(r *report) { caseByName(r, "edgecrafter_det_single").Name = "bogus" }, "unexpected name"},
		{"input-size", func(r *report) { caseByName(r, "edgecrafter_det_single").InputSize = 999 }, "input_size"},
		{"dynamic-batch", func(r *report) {
			c := caseByName(r, "edgecrafter_det_single")
			c.DynamicBatch = !c.DynamicBatch
		}, "dynamic_batch"},
		{"resize-mode", func(r *report) { caseByName(r, "edgecrafter_det_single").ResizeMode = "torch_bilinear" }, "resize_mode"},
		{"model-suffix", func(r *report) { caseByName(r, "edgecrafter_det_single").ModelPath = "C:/repo/models/other.onnx" }, "model_path"},
		{"model-sha", func(r *report) { caseByName(r, "edgecrafter_det_single").ModelSHA256 = "zz" }, "malformed sha256"},
		{"model-bytes", func(r *report) { caseByName(r, "edgecrafter_det_single").ModelBytes = 1 }, "model_bytes"},
		{"preprocess", func(r *report) {
			caseByName(r, "edgecrafter_det_single").PreprocessReferenceSHA256 = strings.Repeat("e", 64)
		}, "preprocess_sha256"},
		{"image-name", func(r *report) { caseByName(r, "edgecrafter_det_single").Image = "ship.jpg" }, "image="},
		{"source-dims", func(r *report) { caseByName(r, "edgecrafter_det_single").SourceWidth = 0 }, "source dimensions"},
		{"predictions", func(r *report) { caseByName(r, "edgecrafter_det_single").Predictions = 0 }, "predictions="},
		{"predict-ms", func(r *report) { caseByName(r, "edgecrafter_det_single").PredictMS = -1 }, "predict_ms"},
		{"det-mask", func(r *report) { caseByName(r, "edgecrafter_det_single").SegMasks = 1 }, "det task has seg_masks"},
		{"seg-missing-mask", func(r *report) { caseByName(r, "edgecrafter_seg_single").SegMasks = 0 }, "seg_masks"},
		{"seg-zero-pixels", func(r *report) { caseByName(r, "edgecrafter_seg_single").MaskPixels = 0 }, "mask_pixels"},
		{"batch-parity", func(r *report) { caseByName(r, "ltdetr_det_batch").BatchSingleParity = false }, "batch_single_parity"},
		{"batch-size", func(r *report) { caseByName(r, "ltdetr_det_batch").BatchSize = 1 }, "batch_size"},
		{"batch-box-delta", func(r *report) { caseByName(r, "ltdetr_det_batch").BatchMaxBoxDelta = 2 }, "batch_max_box_delta"},
		{"batch-score-delta", func(r *report) { caseByName(r, "ltdetr_det_batch").BatchMaxScoreDelta = 1 }, "batch_max_score_delta"},
		{"batch-mask-delta", func(r *report) { caseByName(r, "ltdetr_det_batch").BatchMaskMismatchFraction = 1 }, "batch_mask_mismatch_fraction"},
		{"single-batch-field", func(r *report) { caseByName(r, "edgecrafter_det_single").BatchSize = 2 }, "single mode carries batch"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			rep := validReport()
			tc.mutate(rep)
			err := validateReport(rep)
			if err == nil {
				t.Fatalf("mutation accepted")
			}
			if !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("err=%q want substring %q", err, tc.wantErr)
			}
		})
	}
}
