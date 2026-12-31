package crossprofile

import (
	"strings"
	"testing"

	"github.com/DavidSche/raven-onnxruntime/vision/vlm"
	"github.com/DavidSche/raven-onnxruntime/vision/vlm/eval"
)

const testAnnotationsSHA = "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f"

func validReport() *Report {
	images := []DatasetImage{
		{
			File:          "000000006818.jpg",
			ImageSHA256:   strings.Repeat("a", 64),
			ImageBytes:    1000,
			SourceWidth:   427,
			SourceHeight:  640,
			GTPersonBoxes: 0,
		},
		{
			File:          "000000025560.jpg",
			ImageSHA256:   strings.Repeat("b", 64),
			ImageBytes:    2000,
			SourceWidth:   640,
			SourceHeight:  480,
			GTPersonBoxes: 1,
		},
	}
	records := make([]RunRecord, 0, len(images)*len(Tasks))
	for ii, img := range images {
		for ti, task := range Tasks {
			query, _ := TaskQuery(task)
			rec := RunRecord{
				Image:           img.File,
				ImageSHA256:     img.ImageSHA256,
				SourceWidth:     img.SourceWidth,
				SourceHeight:    img.SourceHeight,
				WorkWidth:       img.SourceWidth,
				WorkHeight:      img.SourceHeight,
				Task:            task,
				Query:           query,
				PromptTokens:    300 + ii,
				ImageTokens:     320 + ti,
				GeneratedTokens: 20 + ti,
				PrefillChunks:   2,
				PreprocessMS:    5.125,
				GenerateMS:      100.5,
				PrefillMS:       40.25,
				DecodeMS:        55.125,
				UnaccountedMS:   Round3(100.5 - 40.25 - 55.125),
				FinishReason:    "stop",
				ResponseSHA256:  strings.Repeat("c", 64),
				ResponseBytes:   123,
				ParsedItems:     1,
				ParsedBoxes:     1,
			}
			if task == "segmentation" {
				rec.MaskQueries = 1
				rec.MaskChunks = 1
				rec.Masks = 1
				rec.MaskDecodeMS = 500
			}
			rec.TotalMS = Round3(rec.PreprocessMS + rec.GenerateMS + rec.MaskDecodeMS)
			records = append(records, rec)
		}
	}
	r := &Report{
		ReportEnvelope: eval.ReportEnvelope{
			EnvelopeVersion: eval.ReportEnvelopeVersion,
			ManifestSHA256:  FrozenManifestSHA256,
			Model: eval.ModelFingerprint{
				Family:               "wevisone-vl",
				Revision:             "tencent/WeVisOne-VL-2B@fcf8c8ca7fa481b514005ef591c8b72bed39618a",
				ArtifactID:           "wevisone-vl@tencent/WeVisOne-VL-2B@fcf8c8ca7fa481b514005ef591c8b72bed39618a#manifest-sha256:" + FrozenManifestSHA256,
				GraphContractVersion: GraphContractVersion,
			},
			RuntimeFingerprint: eval.RuntimeFingerprint{
				Policy:             "require_gpu",
				Variant:            "fp16",
				ActivationDType:    "float16",
				Provider:           "cuda",
				VisionProvider:     "cuda",
				EmbedProvider:      "cpu",
				DecoderProvider:    "cuda",
				MaskProvider:       "cpu",
				StrictEP:           true,
				CUDAInitialized:    true,
				ORTReportedVersion: "1.32.0",
			},
		},
		SchemaVersion: SchemaVersion,
		Tool:          ToolName,
		Method:        Method,
		GeneratedAt:   "2026-12-31T01:02:03Z",
		Dataset: Dataset{
			Name:              DatasetName,
			Source:            DatasetSource,
			ImageDir:          "models/coco/val2017",
			AnnotationsPath:   "models/coco/annotations/instances_val2017.json",
			AnnotationsSHA256: testAnnotationsSHA,
			AnnotationFilter:  AnnotationFilter,
			CategoryID:        1,
			CategoryName:      QueryPerson,
			StagedImages:      96,
			SelectionRule:     SelectionRule,
			Images:            images,
		},
		Protocol: Protocol{
			Tasks:               append([]string(nil), Tasks...),
			Query:               QueryPerson,
			MaxNewTokens:        DefaultMaxNew,
			MaxWidth:            DefaultMaxWidth,
			JPEGQuality:         DefaultJPEGQuality,
			Preprocess:          PreprocessContract,
			Temperature:         0,
			Seed:                DefaultSeed,
			PromptBuilder:       PromptBuilder,
			MaskDecodeChunkSize: 8,
			MaskProtocol:        MaskProtocol,
			EPDiagnostics:       EPDiagnosticsContract(),
			TimingFields:        append([]string(nil), TimingFields...),
			TimingContract:      TimingContract,
		},
		EPAssignment: EPAssignment{
			Snapshot: EPAssignmentSnapshotMethod,
			Sessions: map[string]vlm.SessionEPStats{
				"vision": {
					Session:  "vision",
					Recorded: true,
					Providers: []vlm.ProviderNodeStats{
						{EPName: "CUDAExecutionProvider", SubgraphCount: ExpectedVisionNodes, NodeCount: ExpectedVisionNodes, OpCounts: map[string]int{"Conv": ExpectedVisionNodes}},
					},
					TotalNodes: ExpectedVisionNodes,
				},
				"embed": {
					Session:  "embed",
					Recorded: true,
					Providers: []vlm.ProviderNodeStats{
						{EPName: "CPUExecutionProvider", SubgraphCount: ExpectedEmbedNodes, NodeCount: ExpectedEmbedNodes, OpCounts: map[string]int{"Gather": ExpectedEmbedNodes}},
					},
					TotalNodes: ExpectedEmbedNodes,
				},
				"decoder": {
					Session:  "decoder",
					Recorded: true,
					Providers: []vlm.ProviderNodeStats{
						{EPName: "CPUExecutionProvider", SubgraphCount: ExpectedDecoderCPUNodes, NodeCount: ExpectedDecoderCPUNodes, OpCounts: map[string]int{"Cast": ExpectedDecoderCPUNodes}},
						{EPName: "CUDAExecutionProvider", SubgraphCount: ExpectedDecoderCUDANodes, NodeCount: ExpectedDecoderCUDANodes, OpCounts: map[string]int{"MatMul": ExpectedDecoderCUDANodes}},
					},
					TotalNodes: ExpectedDecoderNodes,
				},
				"mask_decoder": {
					Session:   "mask_decoder",
					Recorded:  false,
					Providers: []vlm.ProviderNodeStats{},
					Error:     "default CPU mask_decoder session does not enable session.record_ep_graph_assignment_info",
				},
			},
		},
		Records: records,
		Summary: Summarize(records),
		Limitations: []string{
			"live run on one Windows x64 host with default CPU mask decoder",
			"two deterministic COCO subset images only, not a statistical benchmark",
			"single execution per (image, task) without repeated warm-up sampling",
			"no model artifact, manifest, safety envelope or capability signature changed",
		},
	}
	return r
}

func TestValidReportPasses(t *testing.T) {
	if err := ValidateBasic(validReport()); err != nil {
		t.Fatalf("valid report rejected: %v", err)
	}
}

func TestSummarizeUsesFixedTaskOrderAndMean(t *testing.T) {
	r := validReport()
	got := Summarize(r.Records)
	if len(got) != len(Tasks) {
		t.Fatalf("summary len=%d want %d", len(got), len(Tasks))
	}
	for i, task := range Tasks {
		if got[i].Task != task || got[i].Runs != 2 || got[i].Errors != 0 {
			t.Fatalf("summary[%d]=%+v", i, got[i])
		}
	}
	if got[2].MaskQueriesTotal != 2 || got[2].MasksTotal != 2 || got[2].MaskChunksTotal != 2 {
		t.Fatalf("segmentation mask summary=%+v", got[2])
	}
	if got[0].TotalMSTotal != Round3(105.625*2) {
		t.Fatalf("detection total=%v", got[0].TotalMSTotal)
	}
}

func TestValidateBasicMutations(t *testing.T) {
	mutations := []struct {
		name string
		fn   func(*Report)
	}{
		{"nil", func(r *Report) { *r = Report{} }},
		{"schema", func(r *Report) { r.SchemaVersion = "x" }},
		{"tool", func(r *Report) { r.Tool = "x" }},
		{"method", func(r *Report) { r.Method = "offline" }},
		{"generated_at", func(r *Report) { r.GeneratedAt = "not-a-time" }},
		{"envelope_version", func(r *Report) { r.EnvelopeVersion = "x" }},
		{"manifest_sha", func(r *Report) { r.ManifestSHA256 = strings.Repeat("0", 64) }},
		{"model_family", func(r *Report) { r.Model.Family = "x" }},
		{"graph_contract", func(r *Report) { r.Model.GraphContractVersion = "2" }},
		{"runtime_variant", func(r *Report) { r.RuntimeFingerprint.Variant = "fp32" }},
		{"runtime_provider", func(r *Report) { r.RuntimeFingerprint.Provider = "cpu" }},
		{"runtime_mask_provider", func(r *Report) { r.RuntimeFingerprint.MaskProvider = "cuda" }},
		{"runtime_strict", func(r *Report) { r.RuntimeFingerprint.StrictEP = false }},
		{"dataset_name", func(r *Report) { r.Dataset.Name = "x" }},
		{"dataset_source", func(r *Report) { r.Dataset.Source = "x" }},
		{"dataset_annotations_sha", func(r *Report) { r.Dataset.AnnotationsSHA256 = strings.Repeat("0", 64) }},
		{"dataset_filter", func(r *Report) { r.Dataset.AnnotationFilter = "x" }},
		{"dataset_selection_rule", func(r *Report) { r.Dataset.SelectionRule = "x" }},
		{"dataset_images_len", func(r *Report) { r.Dataset.Images = r.Dataset.Images[:1] }},
		{"dataset_gt_counts", func(r *Report) { r.Dataset.Images[1].GTPersonBoxes = 2 }},
		{"dataset_image_sha", func(r *Report) { r.Dataset.Images[0].ImageSHA256 = "bad" }},
		{"dataset_image_dims", func(r *Report) { r.Dataset.Images[0].SourceWidth = 0 }},
		{"protocol_tasks", func(r *Report) { r.Protocol.Tasks = []string{"detection"} }},
		{"protocol_query", func(r *Report) { r.Protocol.Query = "car" }},
		{"protocol_max_new", func(r *Report) { r.Protocol.MaxNewTokens = 0 }},
		{"protocol_max_width", func(r *Report) { r.Protocol.MaxWidth = 1281 }},
		{"protocol_jpeg", func(r *Report) { r.Protocol.JPEGQuality = 84 }},
		{"protocol_preprocess", func(r *Report) { r.Protocol.Preprocess = "x" }},
		{"protocol_temperature", func(r *Report) { r.Protocol.Temperature = 1 }},
		{"protocol_prompt_builder", func(r *Report) { r.Protocol.PromptBuilder = "x" }},
		{"protocol_mask_chunk", func(r *Report) { r.Protocol.MaskDecodeChunkSize = 0 }},
		{"protocol_mask_protocol", func(r *Report) { r.Protocol.MaskProtocol = "x" }},
		{"protocol_ep_diag", func(r *Report) { r.Protocol.EPDiagnostics = "x" }},
		{"protocol_timing_fields", func(r *Report) { r.Protocol.TimingFields = r.Protocol.TimingFields[:2] }},
		{"protocol_timing_contract", func(r *Report) { r.Protocol.TimingContract = "x" }},
		{"ep_snapshot", func(r *Report) { r.EPAssignment.Snapshot = "x" }},
		{"ep_sessions_nil", func(r *Report) { r.EPAssignment.Sessions = nil }},
		{"ep_vision_missing", func(r *Report) { delete(r.EPAssignment.Sessions, "vision") }},
		{"ep_vision_unrecorded", func(r *Report) {
			s := r.EPAssignment.Sessions["vision"]
			s.Recorded = false
			r.EPAssignment.Sessions["vision"] = s
		}},
		{"ep_vision_total", func(r *Report) {
			s := r.EPAssignment.Sessions["vision"]
			s.TotalNodes = 1
			r.EPAssignment.Sessions["vision"] = s
		}},
		{"ep_vision_provider_split", func(r *Report) {
			s := r.EPAssignment.Sessions["vision"]
			s.Providers[0].NodeCount = 1
			r.EPAssignment.Sessions["vision"] = s
		}},
		{"ep_vision_subgraph_count", func(r *Report) {
			s := r.EPAssignment.Sessions["vision"]
			s.Providers[0].SubgraphCount = 1
			r.EPAssignment.Sessions["vision"] = s
		}},
		{"ep_vision_op_sum", func(r *Report) {
			s := r.EPAssignment.Sessions["vision"]
			s.Providers[0].OpCounts = map[string]int{"Conv": 1}
			r.EPAssignment.Sessions["vision"] = s
		}},
		{"ep_embed_split", func(r *Report) {
			s := r.EPAssignment.Sessions["embed"]
			s.Providers[0].EPName = "CUDAExecutionProvider"
			r.EPAssignment.Sessions["embed"] = s
		}},
		{"ep_decoder_split", func(r *Report) {
			s := r.EPAssignment.Sessions["decoder"]
			s.Providers[0].NodeCount--
			s.TotalNodes--
			r.EPAssignment.Sessions["decoder"] = s
		}},
		{"ep_mask_recorded", func(r *Report) {
			s := r.EPAssignment.Sessions["mask_decoder"]
			s.Recorded = true
			r.EPAssignment.Sessions["mask_decoder"] = s
		}},
		{"records_len", func(r *Report) { r.Records = r.Records[:7] }},
		{"record_image", func(r *Report) { r.Records[0].Image = "x.jpg" }},
		{"record_task", func(r *Report) { r.Records[0].Task = "ocr" }},
		{"record_query", func(r *Report) { r.Records[0].Query = "car" }},
		{"record_sha", func(r *Report) { r.Records[0].ImageSHA256 = strings.Repeat("0", 64) }},
		{"record_dims", func(r *Report) { r.Records[0].SourceWidth++ }},
		{"record_resized", func(r *Report) { r.Records[0].Resized = true }},
		{"record_error", func(r *Report) { r.Records[0].Error = "boom" }},
		{"record_tokens", func(r *Report) { r.Records[0].PromptTokens = 0 }},
		{"record_finish", func(r *Report) { r.Records[0].FinishReason = "x" }},
		{"record_response_sha", func(r *Report) { r.Records[0].ResponseSHA256 = "bad" }},
		{"record_negative_time", func(r *Report) { r.Records[0].PreprocessMS = -1 }},
		{"record_generate_zero", func(r *Report) { r.Records[0].GenerateMS = 0 }},
		{"record_total_mismatch", func(r *Report) { r.Records[0].TotalMS += 0.001 }},
		{"record_unaccounted_mismatch", func(r *Report) { r.Records[0].UnaccountedMS += 0.001 }},
		{"record_nonmask_mask_decode", func(r *Report) { r.Records[0].MaskDecodeMS = 1 }},
		{"record_seg_masks_mismatch", func(r *Report) { r.Records[2].Masks = 0 }},
		{"record_seg_chunks", func(r *Report) { r.Records[2].MaskChunks = 2 }},
		{"record_seg_zero_queries_with_mask_time", func(r *Report) {
			r.Records[2].MaskQueries = 0
			r.Records[2].Masks = 0
			r.Records[2].MaskChunks = 0
		}},
		{"record_parsed_overflow", func(r *Report) { r.Records[0].ParsedPoints = 2 }},
		{"summary_len", func(r *Report) { r.Summary = r.Summary[:3] }},
		{"summary_runs", func(r *Report) { r.Summary[0].Runs = 1 }},
		{"summary_float", func(r *Report) { r.Summary[0].TotalMSTotal += 0.001 }},
		{"limitations_short", func(r *Report) { r.Limitations = r.Limitations[:2] }},
		{"limitations_empty", func(r *Report) { r.Limitations[0] = "  " }},
	}
	for _, tc := range mutations {
		t.Run(tc.name, func(t *testing.T) {
			r := validReport()
			tc.fn(r)
			if err := ValidateBasic(r); err == nil {
				t.Fatalf("mutation %q was accepted", tc.name)
			}
		})
	}
	if err := ValidateBasic(nil); err == nil {
		t.Fatalf("nil report accepted")
	}
}
