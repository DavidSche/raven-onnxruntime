package main

import (
	"sort"
	"strings"
	"testing"
)

func hex64(s string) string {
	return strings.Repeat(s, 64/len(s))[:64]
}

func caseByName(r *report, name string) *caseResult {
	for i := range r.Cases {
		if r.Cases[i].Name == name {
			return &r.Cases[i]
		}
	}
	return nil
}

func validReport() *report {
	sha := hex64("a")
	modelFiles := func(files ...modelFile) []modelFile { return files }
	return &report{
		SchemaVersion: expectedSchema,
		Tool:          expectedTool,
		GeneratedAt:   "2026-12-30T10:00:00Z",
		ModelsRoot:    "models",
		ExamplesRoot:  "examples",
		ORTLibrary:    "E:/study-place/Davidche/2026/raven/lib/onnxruntime-win-x64-gpu_cuda13-1.32.0/lib/onnxruntime.dll",
		KnownLimitations: []string{
			"efficientsam3 assets are not shipped; unit tests cover preflight only.",
			"depth-anything-3 non-square inputs are rejected against static 518x518; only 518x518 executes.",
			"legacy models/sam3 assets are rejected at preflight; models/sam31 is the matching asset.",
		},
		Cases: []caseResult{
			{
				Name: "sam2_person_point", Package: "vision/sam2", Task: "segment", Mode: "ok",
				ModelPath: "models/sam2",
				ModelFiles: modelFiles(
					modelFile{Role: "encoder", Path: "models/sam2/vision_encoder.onnx", SHA256: sha, Bytes: 467440},
					modelFile{Role: "decoder", Path: "models/sam2/prompt_encoder_mask_decoder.onnx", SHA256: sha, Bytes: 213114},
				),
				Input: "person.jpg", InputSHA256: sha, SourceWidth: 1280, SourceHeight: 720,
				OutputWidth: 1280, OutputHeight: 720, MaskPixels: 921600, MaskNonzero: 419700,
				Score: 0.9004645347595215, OutputSHA256: sha, PredictMS: 100,
			},
			{
				Name: "sam31_person_box", Package: "vision/sam3", Task: "segment", Mode: "ok",
				ModelPath: "models/sam31",
				ModelFiles: modelFiles(
					modelFile{Role: "vision_encoder", Path: "models/sam31/sam31_vision_encoder.onnx", SHA256: sha, Bytes: 1876084327},
					modelFile{Role: "text_encoder", Path: "models/sam31/sam31_text_encoder.onnx", SHA256: sha, Bytes: 1413350995},
					modelFile{Role: "decoder", Path: "models/sam31/sam31_decoder.onnx", SHA256: sha, Bytes: 130577090},
				),
				Input: "person.jpg", InputSHA256: sha, SourceWidth: 1280, SourceHeight: 720,
				OutputWidth: 1280, OutputHeight: 720, MaskPixels: 921600, MaskNonzero: 51697,
				Score: 0.9202126264572144, OutputSHA256: sha, PredictMS: 200,
			},
			{
				Name: "da3_square_static_ok", Package: "vision/depth_anything3", Task: "depth", Mode: "ok",
				ModelPath: "models/da3-small/da3-small_518x518.onnx",
				ModelFiles: modelFiles(
					modelFile{Role: "model", Path: "models/da3-small/da3-small_518x518.onnx", SHA256: sha, Bytes: 100535138},
				),
				Input: "generated_gradient_518x518", InputSHA256: sha, SourceWidth: 518, SourceHeight: 518,
				OutputWidth: 518, OutputHeight: 518, DepthPixels: 268324, ConfidencePixels: 268324,
				OutputSHA256: sha, PredictMS: 50,
			},
			{
				Name: "da3_nonsquare_rejected", Package: "vision/depth_anything3", Task: "depth", Mode: "rejected",
				ModelPath: "models/da3-small/da3-small_518x518.onnx",
				ModelFiles: modelFiles(
					modelFile{Role: "model", Path: "models/da3-small/da3-small_518x518.onnx", SHA256: sha, Bytes: 100535138},
				),
				Input: "test.png", InputSHA256: sha, SourceWidth: 800, SourceHeight: 534,
				RejectKind: "static_input_mismatch",
				Error:      "preprocessing failed: depth_anything3: static model input size mismatch: model requires 518x518, image 800x534 preprocesses to 518x336; aspect-preserving preprocessing cannot satisfy the static input contract",
				PredictMS:  0,
			},
			{
				Name: "sam3_legacy_rejected", Package: "vision/sam3", Task: "contract", Mode: "rejected",
				ModelPath: "models/sam3",
				ModelFiles: modelFiles(
					modelFile{Role: "vision_encoder", Path: "models/sam3/sam3_image_encoder.onnx", SHA256: sha, Bytes: 2505504},
					modelFile{Role: "text_encoder", Path: "models/sam3/sam3_language_encoder.onnx", SHA256: sha, Bytes: 1394799},
					modelFile{Role: "decoder", Path: "models/sam3/sam3_decoder.onnx", SHA256: sha, Bytes: 129855861},
				),
				RejectKind: "graph_contract_mismatch",
				Error:      "vision encoder model contract mismatch: model \"models\\\\sam3\\\\sam3_image_encoder.onnx\" missing required input(s) [images] and output(s) [fpn_feat_0, fpn_feat_1, fpn_feat_2, fpn_pos_2]; available inputs [image], available outputs [vision_pos_enc_0, vision_pos_enc_1, vision_pos_enc_2, backbone_fpn_0, backbone_fpn_1, backbone_fpn_2]",
				PredictMS:  0,
			},
		},
	}
}

func TestValidateReportAcceptsValid(t *testing.T) {
	r := validReport()
	if err := validateReport(r); err != nil {
		t.Fatalf("valid report rejected: %v", err)
	}
}

func TestValidateReportMutations(t *testing.T) {
	mutations := []struct {
		name string
		fn   func(r *report)
	}{
		{"schema-version", func(r *report) { r.SchemaVersion = "wrong" }},
		{"tool", func(r *report) { r.Tool = "tools/other" }},
		{"generated-at", func(r *report) { r.GeneratedAt = "not-rfc3339" }},
		{"models-root-empty", func(r *report) { r.ModelsRoot = " " }},
		{"examples-root-empty", func(r *report) { r.ExamplesRoot = "" }},
		{"ort-library-empty", func(r *report) { r.ORTLibrary = "" }},
		{"limitations-count", func(r *report) { r.KnownLimitations = r.KnownLimitations[:2] }},
		{"limitations-term", func(r *report) { r.KnownLimitations[0] = "no model details" }},
		{"cases-count", func(r *report) { r.Cases = r.Cases[:len(r.Cases)-1] }},
		{"case-unexpected-name", func(r *report) { caseByName(r, "sam2_person_point").Name = "unknown_case" }},
		{"case-duplicate", func(r *report) {
			r.Cases = append(r.Cases, r.Cases[0])
		}},
		{"case-package", func(r *report) { caseByName(r, "sam2_person_point").Package = "vision/other" }},
		{"case-task", func(r *report) { caseByName(r, "da3_square_static_ok").Task = "segment" }},
		{"case-mode", func(r *report) { caseByName(r, "da3_square_static_ok").Mode = "rejected" }},
		{"model-path-suffix", func(r *report) {
			caseByName(r, "da3_square_static_ok").ModelPath = "models/other.onnx"
		}},
		{"model-files-count", func(r *report) {
			c := caseByName(r, "da3_square_static_ok")
			c.ModelFiles = c.ModelFiles[:0]
		}},
		{"model-file-role", func(r *report) {
			caseByName(r, "da3_square_static_ok").ModelFiles[0].Role = "other"
		}},
		{"model-file-path", func(r *report) {
			caseByName(r, "sam2_person_point").ModelFiles[0].Path = "models/sam2/other.onnx"
		}},
		{"model-file-sha", func(r *report) {
			caseByName(r, "da3_square_static_ok").ModelFiles[0].SHA256 = "short"
		}},
		{"model-file-bytes", func(r *report) {
			caseByName(r, "da3_square_static_ok").ModelFiles[0].Bytes = 10
		}},
		{"input-name", func(r *report) { caseByName(r, "da3_square_static_ok").Input = "other.png" }},
		{"input-sha-malformed", func(r *report) {
			caseByName(r, "sam2_person_point").InputSHA256 = "garbage"
		}},
		{"input-sha-mismatch", func(r *report) {
			caseByName(r, "sam31_person_box").InputSHA256 = hex64("b")
		}},
		{"source-width", func(r *report) { caseByName(r, "sam2_person_point").SourceWidth = 1 }},
		{"output-width", func(r *report) { caseByName(r, "sam31_person_box").OutputWidth = 1 }},
		{"output-sha-malformed", func(r *report) {
			caseByName(r, "da3_square_static_ok").OutputSHA256 = "garbage"
		}},
		{"depth-pixels", func(r *report) {
			caseByName(r, "da3_square_static_ok").DepthPixels = 1
		}},
		{"confidence-pixels", func(r *report) {
			caseByName(r, "da3_square_static_ok").ConfidencePixels = 1
		}},
		{"mask-pixels", func(r *report) {
			caseByName(r, "sam31_person_box").MaskPixels = 1
		}},
		{"mask-nonzero-zero", func(r *report) {
			caseByName(r, "sam2_person_point").MaskNonzero = 0
		}},
		{"score-zero", func(r *report) {
			caseByName(r, "sam31_person_box").Score = 0
		}},
		{"reject-kind", func(r *report) {
			caseByName(r, "da3_nonsquare_rejected").RejectKind = "other"
		}},
		{"reject-error-term", func(r *report) {
			caseByName(r, "da3_nonsquare_rejected").Error = "mismatch only"
		}},
		{"reject-output-nonzero", func(r *report) {
			caseByName(r, "sam3_legacy_rejected").OutputWidth = 1
		}},
		{"predict-ms-negative", func(r *report) {
			caseByName(r, "sam2_person_point").PredictMS = -1
		}},
		{"ok-reject-fields", func(r *report) {
			caseByName(r, "sam2_person_point").RejectKind = "unexpected"
		}},
	}
	if len(mutations) < 25 {
		t.Fatalf("mutation table has %d entries (want >= 25)", len(mutations))
	}
	for _, tc := range mutations {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			r := validReport()
			tc.fn(r)
			sort.Slice(r.Cases, func(i, j int) bool { return r.Cases[i].Name < r.Cases[j].Name })
			if err := validateReport(r); err == nil {
				t.Fatal("mutated report unexpectedly accepted")
			}
		})
	}
}
