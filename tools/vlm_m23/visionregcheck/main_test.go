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
		GeneratedAt:   "2026-12-30T18:20:00Z",
		ModelsRoot:    "models",
		ExamplesRoot:  "examples",
		ORTLibrary:    "lib/onnxruntime.dll",
		KnownLimitations: []string{
			"Depth-Anything-3 excluded: da3-small_518x518.onnx static 518x518 vs test.png 518x336; pure-Go tests cover depth geometry.",
		},
	}
	for name, want := range expectedCases {
		c := caseResult{
			Name:             name,
			Package:          want.pkg,
			Task:             want.task,
			Mode:             "single",
			ModelPath:        "C:/repo/" + want.modelSuffix,
			ModelSHA256:      strings.Repeat("a", 64),
			ModelBytes:       2_000_000,
			InputSize:        want.inputSize,
			DynamicBatch:     want.dynamicBatch,
			Image:            want.image,
			ImageSHA256:      strings.Repeat("b", 64),
			SourceWidth:      want.sourceWidth,
			SourceHeight:     want.sourceHeight,
			PreprocessSHA256: strings.Repeat("c", 64),
			Predictions:      1,
			OutputSHA256:     strings.Repeat("d", 64),
			PredictMS:        1.5,
		}
		if want.task == "seg" {
			c.SegMasks = 1
			c.MaskPixels = 100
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
		{"empty-root", func(r *report) { r.ExamplesRoot = " " }, "must be non-empty"},
		{"limitations-count", func(r *report) { r.KnownLimitations = nil }, "known_limitations"},
		{"limitations-term", func(r *report) { r.KnownLimitations[0] = "other" }, "missing term"},
		{"case-count", func(r *report) { r.Cases = r.Cases[:1] }, "cases="},
		{"duplicate", func(r *report) { r.Cases[len(r.Cases)-1] = r.Cases[0] }, "duplicated"},
		{"wrong-name", func(r *report) { caseByName(r, "yolov11_det_single").Name = "bogus" }, "unexpected name"},
		{"package", func(r *report) { caseByName(r, "yolov11_det_single").Package = "vision/yolo26" }, "package/task/mode"},
		{"task", func(r *report) { caseByName(r, "yolov11_det_single").Task = "seg" }, "package/task/mode"},
		{"mode", func(r *report) { caseByName(r, "yolov11_det_single").Mode = "batch" }, "package/task/mode"},
		{"input-size", func(r *report) { caseByName(r, "yolov11_det_single").InputSize = 999 }, "input_size"},
		{"dynamic-batch", func(r *report) {
			c := caseByName(r, "yolov11_det_single")
			c.DynamicBatch = !c.DynamicBatch
		}, "dynamic_batch"},
		{"model-suffix", func(r *report) { caseByName(r, "yolov11_det_single").ModelPath = "C:/repo/models/other.onnx" }, "model_path"},
		{"model-sha", func(r *report) { caseByName(r, "yolov11_det_single").ModelSHA256 = "zz" }, "malformed sha256"},
		{"model-bytes", func(r *report) { caseByName(r, "yolov11_det_single").ModelBytes = 1 }, "model_bytes"},
		{"image-name", func(r *report) { caseByName(r, "yolov11_det_single").Image = "ship.jpg" }, "image="},
		{"source-dims", func(r *report) { caseByName(r, "yolov11_det_single").SourceWidth = 0 }, "source dimensions"},
		{"predictions", func(r *report) { caseByName(r, "yolov11_det_single").Predictions = 0 }, "predictions="},
		{"predict-ms", func(r *report) { caseByName(r, "yolov11_det_single").PredictMS = -1 }, "predict_ms"},
		{"det-mask", func(r *report) { caseByName(r, "yolov11_det_single").SegMasks = 1 }, "det task has seg_masks"},
		{"obb-mask", func(r *report) { caseByName(r, "yolo26_obb_single").MaskPixels = 1 }, "obb task has seg_masks"},
		{"seg-missing-mask", func(r *report) { caseByName(r, "yolov11_seg_single").SegMasks = 0 }, "seg_masks"},
		{"seg-zero-pixels", func(r *report) { caseByName(r, "yolo26_seg_single").MaskPixels = 0 }, "mask_pixels"},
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
