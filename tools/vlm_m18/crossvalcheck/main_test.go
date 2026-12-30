package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/DavidSche/raven-onnxruntime/tools/vlm_m18/internal/crossval"
	"github.com/DavidSche/raven-onnxruntime/vision/vlm/eval"
)

const testSHA = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"

func validReport(manifestSHA string) *crossval.Report {
	prf := eval.MakePRF(9, 1, 1)
	bmetrics := map[string]float64{
		"tp": 9, "fp": 1, "fn": 1,
		"precision": prf.Precision, "recall": prf.Recall, "f1": prf.F1,
	}
	base := func(name, path, dataset string) crossval.Baseline {
		return crossval.Baseline{
			Name: name, Path: path, SHA256: testSHA,
			Program: "sibling", Version: "1", GeneratedAt: "2026-12-29T00:00:00Z",
			Dataset: dataset, NImages: 602, GTPersons: 1256,
			Metrics: map[string]float64{
				"tp": bmetrics["tp"], "fp": bmetrics["fp"], "fn": bmetrics["fn"],
				"precision": bmetrics["precision"], "recall": bmetrics["recall"], "f1": bmetrics["f1"],
			},
			Notes: []string{"read-only sibling summary"},
		}
	}
	baselines := []crossval.Baseline{
		base("wevis_cap_val602/segmentation_box", "wevis_cap_val602_rerun/summary.json", "val602"),
		base("wevis_cap_val602/segmentation_mask", "wevis_cap_val602_rerun/summary.json", "val602"),
		base("wevis_llama_val602/segmentation_box", "wevis_llama_val602/summary.json", "val602"),
		base("review_bench200/WeVisOne-2B", "_review_bench200/summary.json", "bench200"),
		base("review_bench200_3model/yolo26s", "_review_bench200_3model/summary.json", "bench200"),
	}
	examplesRecord := crossval.Record{
		File: "person.jpg", SourceWidth: 1280, SourceHeight: 720, WorkWidth: 1280, WorkHeight: 720,
		WorkPixels: 1280 * 720, Resized: false, ImageSHA256: testSHA, ImageBytes: 50427,
		PreprocessMS: 11.5, VLMRunMS: 120.25, YOLORunMS: 45.75,
		VLMImageTokens: 500, VLMPromptTokens: 600, VLMGenerated: 20, VLMFinishReason: "stop", VLMText: "<box>1,1,2,2</box>",
		VLMCount: 1, VLMInvalidBoxes: 0,
		VLMBoxes:       [][4]float64{{100, 100, 300, 400}},
		VLMMaskQueries: 0, VLMMaskDecodeMS: 0,
		VLMMasks: 0, VLMMaskBoxesWork: [][4]float64{},
		YOLOBoxes: [][4]float64{{100, 100, 300, 400}}, YOLOMasks: 1, YOLOMaskBoxesWork: [][4]float64{{100, 100, 300, 400}},
		MaskPairs: []crossval.MaskPair{},
		GTBoxes:   [][4]float64{},
	}
	revisedRecord := crossval.Record{
		File: "0001.jpg", SourceWidth: 1920, SourceHeight: 1088, WorkWidth: 1280, WorkHeight: 725,
		WorkPixels: 1280 * 725, Resized: true, ImageSHA256: testSHA, ImageBytes: 100000,
		PreprocessMS: 40.5, VLMRunMS: 250.5, YOLORunMS: 60.25,
		VLMImageTokens: 800, VLMPromptTokens: 900, VLMGenerated: 30, VLMFinishReason: "stop", VLMText: "<box>1,1,2,2</box>",
		VLMCount: 1, VLMInvalidBoxes: 0,
		VLMBoxes:       [][4]float64{{200, 150, 500, 700}},
		VLMMaskQueries: 0, VLMMaskDecodeMS: 0,
		VLMMasks: 0, VLMMaskBoxesWork: [][4]float64{},
		YOLOBoxes: [][4]float64{{200, 150, 500, 700}}, YOLOMasks: 1, YOLOMaskBoxesWork: [][4]float64{{200, 150, 500, 700}},
		MaskPairs: []crossval.MaskPair{},
		GTBoxes:   [][4]float64{{200, 150, 500, 700}},
	}
	examples := crossval.Dataset{
		Name: "examples", Kind: crossval.KindExamples,
		Provenance: crossval.DatasetProvenance{
			ImageDir: "examples", AvailableImages: 1, SelectedImages: 1,
			SelectionMethod: crossval.SelectionFixedExamples, RequestedLimit: 0,
			GTFiles: []crossval.GTFileProvenance{},
		},
		Records: []crossval.Record{examplesRecord},
	}
	examples.Summary = crossval.Summarize(examples.Kind, examples.Records)
	revised := crossval.Dataset{
		Name: "bench200", Kind: crossval.KindRevisedGT,
		Provenance: crossval.DatasetProvenance{
			ImageDir: "val/images", AvailableImages: 1, SelectedImages: 1,
			SelectionMethod: crossval.SelectionAllSorted, RequestedLimit: 0,
			GTFiles: []crossval.GTFileProvenance{{
				Path: "bench_gt.json", SHA256: testSHA, GeneratedAt: "2026-12-29T00:00:00Z",
				Source: "review", Dataset: "bench200", Images: 1, Boxes: 1, Empty: 0,
			}},
		},
		Records: []crossval.Record{revisedRecord},
	}
	revised.Summary = crossval.Summarize(revised.Kind, revised.Records)
	artifactID := "wevisone-vl-2b@rev#manifest-sha256:" + manifestSHA
	rf := eval.RuntimeFingerprint{
		Policy: "require_gpu", Variant: "fp16", ActivationDType: "float16",
		Provider: "cuda", VisionProvider: "cuda", EmbedProvider: "cpu", DecoderProvider: "cuda", MaskProvider: "cpu",
		StrictEP: true, CUDAInitialized: true, ORTReportedVersion: "1.32.0",
	}
	return &crossval.Report{
		ReportEnvelope: eval.ReportEnvelope{
			EnvelopeVersion: eval.ReportEnvelopeVersion,
			ManifestSHA256:  manifestSHA,
			Model: eval.ModelFingerprint{
				Family: "wevisone-vl", Revision: "rev", ArtifactID: artifactID, GraphContractVersion: "3",
			},
			RuntimeFingerprint: rf,
		},
		SchemaVersion: crossval.SchemaVersion,
		Tool:          crossval.ToolName,
		GeneratedAt:   "2026-12-29T12:00:00Z",
		Protocol: crossval.Protocol{
			Task: crossval.TaskSegmentation, Query: crossval.QueryPerson,
			MaxNewTokens: crossval.DefaultMaxNewTokens, MaskDecodeMode: crossval.MaskDecodeModeFull,
			MaskProvider: crossval.MaskProviderCPU, MaskCertification: crossval.MaskCertificationCPU, MaskParityTolerance: crossval.MaskCPUGoldenParityTolerance,
			MaxMaskBoxes:        crossval.DefaultMaxMaskBoxes,
			MaskDecodeChunkSize: crossval.DefaultMaskDecodeChunkSize, MaskDecodeThreads: crossval.DefaultMaskDecodeThreads,
			Temperature: 0, Seed: crossval.DefaultSeed,
			RejectWholeImageBoxes: false, ResponseProtocol: "wevisone-native",
			BoxMatchIoU: eval.IOUTh, MaskEval: eval.DefaultMaskEvalOptions(),
		},
		Preprocess: crossval.PreprocessSpec{
			MaxWidth: eval.DefaultPreprocessWidth, JPEGQuality: eval.PreprocessJPEGQuality,
			RuntimeEnvelopeMaxPixels: crossval.RuntimeEnvelopeMax,
			ResizePolicy:             "vision/vlm/eval.PreprocessBenchImage: resize wider than 1280 then JPEG Q85; envelope 1478656 (1216x1216).",
		},
		Models: crossval.Models{
			VLM: crossval.VLMRuntime{
				ModelDir: "models/vlm/wevisone-vl-2b-onnx", Policy: rf.Policy, Variant: rf.Variant,
				ActivationDType: rf.ActivationDType, Provider: rf.Provider, VisionProvider: rf.VisionProvider,
				EmbedProvider: rf.EmbedProvider, DecoderProvider: rf.DecoderProvider, MaskProvider: rf.MaskProvider,
				MaskCertified: false,
				StrictEP:      rf.StrictEP, CUDAInitialized: rf.CUDAInitialized, ORTReportedVersion: rf.ORTReportedVersion,
				ArtifactID: artifactID, GraphContractVersion: "3", ModelFamily: "wevisone-vl", ModelRevision: "rev", LoadMS: 123.4,
			},
			ReferenceSeg: crossval.ReferenceSegSpec{
				Family: "yolo26", ModelPath: "models/yolo26/yolo26s-seg.onnx", ModelSHA256: testSHA,
				InputSize: 1280, UseCUDA: true, ConfThreshold: 0.45, IOUThreshold: 0.45, MaskThreshold: 0.50,
				ClassFilter: []int{0}, LoadMS: 55.5,
			},
		},
		Datasets:  []crossval.Dataset{examples, revised},
		Baselines: baselines,
		ComparisonSemantics: crossval.ComparisonSemantics{
			GTSource:      "revised GT results/_gt_review_bench200/gt_from_xany.json (337 boxes) and extra402 (919 boxes, outlier x2=1920.84); YOLO 235 labels not used",
			MaskReference: "YOLO26s-seg is a pseudo-reference, not ground truth: binary masks vs probability maps",
			InputScaling:  "source images 1920x1088/2560x1440 resized to 1280 via PreprocessBenchImage; envelope 1478656 (1216x1216)",
			BaselineMode:  "sibling summaries are read-only and not re-executed",
			SampleVsFull:  "bench200 is a subset of val602 (200/602 overlap)",
			MaskScope:     "Full comparison: mask_provider=cpu pseudo-reference mask pixel metrics; not human-GT mask quality",
			MaskNumerics:  "CPU baseline FP32 0.002 (2e-3) tolerance; pseudo-reference mask metrics only",
		},
		Notes: []string{
			"note one max_mask_boxes", "note two MaskDecodeChunkSize", "note three MaskDecodeThreads", "note four mask_decode_mode",
			"note five mask_provider mask_certification mask_parity_tolerance mask_certified",
		},
	}
}

func writeReport(t *testing.T, rep *crossval.Report) string {
	t.Helper()
	raw, err := json.MarshalIndent(rep, "", " ")
	if err != nil {
		t.Fatal(err)
	}
	p := filepath.Join(t.TempDir(), "report.json")
	if err := os.WriteFile(p, raw, 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestValidReport(t *testing.T) {
	p := writeReport(t, validReport(testSHA))
	rep, sha, err := validateFile(p, nil)
	if err != nil {
		t.Fatalf("valid report rejected: %v", err)
	}
	if rep.SchemaVersion != crossval.SchemaVersion || sha != testSHA {
		t.Fatalf("unexpected result: schema=%q sha=%q", rep.SchemaVersion, sha)
	}
}

func TestManifestBinding(t *testing.T) {
	manifest := []byte(`{"format_version":"1.0","params":{"max_pixels":2073600},"vlm":{"graph_contract_version":3,"quantization":{"variants":{"fp16":{"verified":true,"activation_dtype":"float16"}}},"capabilities":{"mask_decoder":true,"tasks":["detection","segmentation","ocr"]}}}`)
	mpath := filepath.Join(t.TempDir(), "manifest.json")
	if err := os.WriteFile(mpath, manifest, 0o644); err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(manifest)
	sha := hex.EncodeToString(sum[:])
	binding, err := loadManifestBinding(mpath)
	if err != nil {
		t.Fatalf("load binding: %v", err)
	}
	p := writeReport(t, validReport(sha))
	if _, _, err := validateFile(p, binding); err != nil {
		t.Fatalf("valid bound report rejected: %v", err)
	}
	// A different manifest file hash must fail the binding even though the
	// report is internally self-consistent.
	manifest2 := append(append([]byte{}, manifest...), '\n')
	mpath2 := filepath.Join(t.TempDir(), "manifest2.json")
	if err := os.WriteFile(mpath2, manifest2, 0o644); err != nil {
		t.Fatal(err)
	}
	binding2, err := loadManifestBinding(mpath2)
	if err != nil {
		t.Fatalf("load binding2: %v", err)
	}
	if _, _, err := validateFile(p, binding2); err == nil || !strings.Contains(err.Error(), "does not match manifest file") {
		t.Fatalf("expected manifest sha mismatch, got %v", err)
	}
}

func TestReportMutations(t *testing.T) {
	cases := []struct {
		name string
		mut  func(*crossval.Report)
		want string
	}{
		{"bad schema", func(r *crossval.Report) { r.SchemaVersion = "x" }, "schema_version"},
		{"bad tool", func(r *crossval.Report) { r.Tool = "x" }, "tool="},
		{"bad generated_at", func(r *crossval.Report) { r.GeneratedAt = "yesterday" }, "RFC3339"},
		{"bad manifest sha", func(r *crossval.Report) { r.ManifestSHA256 = "BAD" }, "manifest_sha256"},
		{"artifact sha mismatch", func(r *crossval.Report) {
			r.Model.ArtifactID = "wevisone-vl-2b@rev#manifest-sha256:" + strings.Repeat("b", 64)
		}, "artifact_id manifest sha"},
		{"artifact missing sha", func(r *crossval.Report) { r.Model.ArtifactID = "wevisone-vl-2b@rev" }, "does not end with #manifest-sha256"},
		{"graph contract mismatch", func(r *crossval.Report) { r.Model.GraphContractVersion = "2"; r.Models.VLM.GraphContractVersion = "2" }, "want 3"},
		{"policy cpu", func(r *crossval.Report) { r.RuntimeFingerprint.Policy = "cpu" }, "runtime_fingerprint.policy"},
		{"variant fp32", func(r *crossval.Report) { r.RuntimeFingerprint.Variant = "fp32" }, "variant/dtype"},
		{"provider cpu", func(r *crossval.Report) { r.RuntimeFingerprint.VisionProvider = "cpu" }, "providers"},
		{"embed cuda", func(r *crossval.Report) { r.RuntimeFingerprint.EmbedProvider = "cuda" }, "embed_provider"},
		{"mask provider empty", func(r *crossval.Report) { r.RuntimeFingerprint.MaskProvider = "" }, "mask_provider"},
		{"strict false", func(r *crossval.Report) { r.RuntimeFingerprint.StrictEP = false }, "strict_ep"},
		{"ort version empty", func(r *crossval.Report) { r.RuntimeFingerprint.ORTReportedVersion = "" }, "ort_reported_version"},
		{"models vlm mismatch", func(r *crossval.Report) { r.Models.VLM.Provider = "cpu" }, "does not match runtime_fingerprint"},
		{"models vlm artifact mismatch", func(r *crossval.Report) { r.Models.VLM.ArtifactID = "other" }, "models.vlm.artifact_id"},
		{"models vlm family mismatch", func(r *crossval.Report) { r.Models.VLM.ModelFamily = "other" }, "model_family"},
		{"models vlm load zero", func(r *crossval.Report) { r.Models.VLM.LoadMS = 0 }, "model_load_ms"},
		{"yolo family", func(r *crossval.Report) { r.Models.ReferenceSeg.Family = "yolo11" }, "reference_seg.family"},
		{"yolo path", func(r *crossval.Report) { r.Models.ReferenceSeg.ModelPath = "model.onnx" }, "model_path"},
		{"yolo sha", func(r *crossval.Report) { r.Models.ReferenceSeg.ModelSHA256 = "xyz" }, "model_sha256"},
		{"yolo input size", func(r *crossval.Report) { r.Models.ReferenceSeg.InputSize = 100 }, "input_size"},
		{"yolo cuda false", func(r *crossval.Report) { r.Models.ReferenceSeg.UseCUDA = false }, "use_cuda"},
		{"yolo conf", func(r *crossval.Report) { r.Models.ReferenceSeg.ConfThreshold = 0.5 }, "thresholds"},
		{"yolo class filter", func(r *crossval.Report) { r.Models.ReferenceSeg.ClassFilter = []int{1} }, "class_filter"},
		{"yolo load zero", func(r *crossval.Report) { r.Models.ReferenceSeg.LoadMS = 0 }, "reference_seg.model_load_ms"},
		{"protocol task", func(r *crossval.Report) { r.Protocol.Task = "detection" }, "protocol.task"},
		{"protocol query", func(r *crossval.Report) { r.Protocol.Query = "car" }, "protocol.query"},
		{"protocol max tokens", func(r *crossval.Report) { r.Protocol.MaxNewTokens = 200 }, "protocol.max_new_tokens"},
		{"protocol mask decode mode empty", func(r *crossval.Report) { r.Protocol.MaskDecodeMode = "" }, "protocol.mask_decode_mode"},
		{"protocol mask decode mode bad", func(r *crossval.Report) { r.Protocol.MaskDecodeMode = "other" }, "protocol.mask_decode_mode"},
		{"protocol max mask boxes", func(r *crossval.Report) { r.Protocol.MaxMaskBoxes = 0 }, "protocol.max_mask_boxes"},
		{"protocol mask chunk zero", func(r *crossval.Report) { r.Protocol.MaskDecodeChunkSize = 0 }, "protocol.mask_decode_chunk_size"},
		{"protocol mask chunk negative", func(r *crossval.Report) { r.Protocol.MaskDecodeChunkSize = -1 }, "protocol.mask_decode_chunk_size"},
		{"protocol mask threads negative", func(r *crossval.Report) { r.Protocol.MaskDecodeThreads = -1 }, "protocol.mask_decode_threads"},
		{"protocol mask provider empty", func(r *crossval.Report) { r.Protocol.MaskProvider = "" }, "protocol.mask_provider"},
		{"protocol mask provider unknown", func(r *crossval.Report) { r.Protocol.MaskProvider = "gpu" }, "protocol.mask_provider"},
		{"protocol cuda with disabled", func(r *crossval.Report) {
			r.Protocol.MaskDecodeMode = crossval.MaskDecodeModeDisabled
			r.Protocol.MaskProvider = crossval.MaskProviderCUDA
			r.Protocol.MaskCertification = crossval.MaskCertificationCUDA
			r.Protocol.MaskParityTolerance = crossval.MaskCUDAGoldenParityTolerance
		}, "incompatible"},
		{"protocol mask certification wrong", func(r *crossval.Report) { r.Protocol.MaskCertification = "other" }, "protocol.mask_certification"},
		{"protocol mask parity tolerance wrong", func(r *crossval.Report) { r.Protocol.MaskParityTolerance = 0.005 }, "protocol.mask_parity_tolerance"},
		{"protocol mask provider runtime mismatch", func(r *crossval.Report) {
			r.Protocol.MaskProvider = crossval.MaskProviderCUDA
			r.Protocol.MaskCertification = crossval.MaskCertificationCUDA
			r.Protocol.MaskParityTolerance = crossval.MaskCUDAGoldenParityTolerance
		}, "does not match runtime_fingerprint.mask_provider"},
		{"models mask certified cpu true", func(r *crossval.Report) { r.Models.VLM.MaskCertified = true }, "models.vlm.mask_certified=true"},
		{"runtime mask provider unknown", func(r *crossval.Report) { r.RuntimeFingerprint.MaskProvider = "gpu" }, "runtime_fingerprint.mask_provider"},
		{"protocol temperature", func(r *crossval.Report) { r.Protocol.Temperature = 0.5 }, "protocol.temperature"},
		{"protocol seed", func(r *crossval.Report) { r.Protocol.Seed = 0 }, "protocol.seed"},
		{"protocol reject whole", func(r *crossval.Report) { r.Protocol.RejectWholeImageBoxes = true }, "reject_whole_image_boxes"},
		{"protocol response", func(r *crossval.Report) { r.Protocol.ResponseProtocol = "json" }, "response_protocol"},
		{"protocol box iou", func(r *crossval.Report) { r.Protocol.BoxMatchIoU = 0.6 }, "box_match_iou"},
		{"protocol mask threshold", func(r *crossval.Report) { r.Protocol.MaskEval.Threshold = 0.6 }, "mask_eval"},
		{"protocol mask boundary", func(r *crossval.Report) { r.Protocol.MaskEval.BoundaryTolerance = 1 }, "mask_eval"},
		{"preprocess width", func(r *crossval.Report) { r.Preprocess.MaxWidth = 1024 }, "preprocess.max_width"},
		{"preprocess jpeg", func(r *crossval.Report) { r.Preprocess.JPEGQuality = 90 }, "preprocess.jpeg_quality"},
		{"preprocess envelope", func(r *crossval.Report) { r.Preprocess.RuntimeEnvelopeMaxPixels = 2073600 }, "preprocess.runtime_envelope_max_pixels"},
		{"preprocess policy", func(r *crossval.Report) { r.Preprocess.ResizePolicy = "resize" }, "resize_policy"},
		{"datasets no examples", func(r *crossval.Report) { r.Datasets = r.Datasets[1:] }, "at least one examples"},
		{"datasets no revised", func(r *crossval.Report) { r.Datasets = r.Datasets[:1] }, "at least one revised_gt"},
		{"dataset duplicate name", func(r *crossval.Report) { r.Datasets[1].Name = "examples" }, "duplicated"},
		{"dataset kind bad", func(r *crossval.Report) { r.Datasets[0].Kind = "other" }, "kind="},
		{"examples gt file", func(r *crossval.Report) {
			r.Datasets[0].Provenance.GTFiles = []crossval.GTFileProvenance{{Path: "x", SHA256: testSHA, GeneratedAt: "x", Source: "x", Dataset: "x", Images: 1, Boxes: 1}}
		}, "gt_files must be empty"},
		{"examples selection method", func(r *crossval.Report) { r.Datasets[0].Provenance.SelectionMethod = "all_sorted" }, "selection_method"},
		{"examples selected mismatch", func(r *crossval.Report) { r.Datasets[0].Provenance.SelectedImages = 2 }, "selected_images"},
		{"revised gt sha", func(r *crossval.Report) { r.Datasets[1].Provenance.GTFiles[0].SHA256 = "bad" }, "sha256"},
		{"revised gt images sum", func(r *crossval.Report) { r.Datasets[1].Provenance.GTFiles[0].Images = 2 }, "images sum"},
		{"revised requested limit all", func(r *crossval.Report) { r.Datasets[1].Provenance.RequestedLimit = 5 }, "all_sorted requires"},
		{"record error", func(r *crossval.Report) {
			r.Datasets[1].Records[0].Error = "boom"
			r.Datasets[1].Summary = crossval.Summarize(crossval.KindRevisedGT, r.Datasets[1].Records)
		}, "error must be empty"},
		{"record file traversal", func(r *crossval.Report) { r.Datasets[1].Records[0].File = "../x.jpg" }, "file="},
		{"record unsorted", func(r *crossval.Report) {
			r.Datasets[0].Records = append(r.Datasets[0].Records, r.Datasets[0].Records[0])
			r.Datasets[0].Records[1].File = "a.jpg"
			r.Datasets[0].Provenance.AvailableImages = 2
			r.Datasets[0].Provenance.SelectedImages = 2
			r.Datasets[0].Summary = crossval.Summarize(crossval.KindExamples, r.Datasets[0].Records)
		}, "not strictly sorted"},
		{"record dimensions", func(r *crossval.Report) { r.Datasets[1].Records[0].WorkWidth = 1200 }, "preprocess contract"},
		{"record work pixels", func(r *crossval.Report) { r.Datasets[1].Records[0].WorkPixels = 1280*725 + 1 }, "work_pixels"},
		{"record work envelope", func(r *crossval.Report) { r.Datasets[1].Records[0].WorkWidth = 1281 }, "preprocess contract"},
		{"record resized flag", func(r *crossval.Report) { r.Datasets[1].Records[0].Resized = false }, "resized="},
		{"record image sha", func(r *crossval.Report) { r.Datasets[1].Records[0].ImageSHA256 = "bad" }, "image_sha256"},
		{"record preprocess ms", func(r *crossval.Report) { r.Datasets[1].Records[0].PreprocessMS = -1 }, "preprocess_ms"},
		{"record vlm ms zero", func(r *crossval.Report) { r.Datasets[1].Records[0].VLMRunMS = 0 }, "vlm_run_ms"},
		{"record yolo ms zero", func(r *crossval.Report) { r.Datasets[1].Records[0].YOLORunMS = 0 }, "yolo_run_ms"},
		{"record finish reason empty", func(r *crossval.Report) { r.Datasets[1].Records[0].VLMFinishReason = "" }, "vlm_finish_reason"},
		{"record vlm count mismatch", func(r *crossval.Report) { r.Datasets[1].Records[0].VLMCount = 2 }, "vlm_count"},
		{"record vlm box out of bounds", func(r *crossval.Report) { r.Datasets[1].Records[0].VLMBoxes[0][2] = 5000 }, "outside image bounds"},
		{"record yolo boxes/masks mismatch", func(r *crossval.Report) { r.Datasets[1].Records[0].YOLOMasks = 2 }, "yolo_masks"},
		{"record vlm masks mismatch", func(r *crossval.Report) { r.Datasets[1].Records[0].VLMMasks = 1 }, "vlm_masks"},
		{"record vlm mask queries negative", func(r *crossval.Report) { r.Datasets[1].Records[0].VLMMaskQueries = -1 }, "vlm_mask_queries"},
		{"record vlm mask queries exceed count", func(r *crossval.Report) { r.Datasets[1].Records[0].VLMMaskQueries = 2 }, "vlm_mask_queries"},
		{"record vlm mask queries zero with decode time", func(r *crossval.Report) { r.Datasets[1].Records[0].VLMMaskDecodeMS = 1.5 }, "mask fields are non-zero"},
		{"record vlm mask decode ms negative", func(r *crossval.Report) { r.Datasets[1].Records[0].VLMMaskDecodeMS = -1 }, "vlm_mask_decode_ms"},
		{"record vlm masks without decode time", func(r *crossval.Report) {
			rec := &r.Datasets[1].Records[0]
			rec.VLMMaskQueries = 1
			rec.VLMMasks = 1
			rec.VLMMaskBoxesWork = [][4]float64{{200, 150, 500, 700}}
			rec.VLMMaskDecodeMS = 0
			r.Datasets[1].Summary = crossval.Summarize(crossval.KindRevisedGT, r.Datasets[1].Records)
		}, "vlm_mask_decode_ms"},
		{"record skip reason under cap", func(r *crossval.Report) {
			r.Datasets[1].Records[0].VLMMaskSkipReason = "skip"
			r.Datasets[1].Summary = crossval.Summarize(crossval.KindRevisedGT, r.Datasets[1].Records)
		}, "vlm_mask_skip_reason is set"},
		{"record skip reason with masks", func(r *crossval.Report) {
			rec := &r.Datasets[1].Records[0]
			rec.VLMCount = crossval.DefaultMaxMaskBoxes + 1
			rec.VLMMaskQueries = crossval.DefaultMaxMaskBoxes + 1
			rec.VLMMaskSkipReason = "skip"
			// keep box count consistent with VLMCount by adding boxes up to the cap
			for i := 0; i < crossval.DefaultMaxMaskBoxes; i++ {
				rec.VLMBoxes = append(rec.VLMBoxes, [4]float64{10, 10, 20, 20})
			}
			rec.VLMMasks = 1
			rec.VLMMaskBoxesWork = [][4]float64{{10, 10, 20, 20}}
			rec.VLMMaskDecodeMS = 1.5
			r.Datasets[1].Summary = crossval.Summarize(crossval.KindRevisedGT, r.Datasets[1].Records)
		}, "mask fields are non-empty"},
		{"record too many queries no skip", func(r *crossval.Report) {
			rec := &r.Datasets[1].Records[0]
			rec.VLMCount = crossval.DefaultMaxMaskBoxes + 1
			rec.VLMMaskQueries = crossval.DefaultMaxMaskBoxes + 1
			rec.VLMBoxes = [][4]float64{}
			for i := 0; i < crossval.DefaultMaxMaskBoxes+1; i++ {
				rec.VLMBoxes = append(rec.VLMBoxes, [4]float64{10, 10, 20, 20})
			}
			r.Datasets[1].Summary = crossval.Summarize(crossval.KindRevisedGT, r.Datasets[1].Records)
		}, "without vlm_mask_skip_reason"},
		{"record skip reason with decode time", func(r *crossval.Report) {
			rec := &r.Datasets[1].Records[0]
			rec.VLMCount = crossval.DefaultMaxMaskBoxes + 1
			rec.VLMMaskQueries = crossval.DefaultMaxMaskBoxes + 1
			rec.VLMMaskSkipReason = "skip"
			rec.VLMBoxes = [][4]float64{}
			for i := 0; i < crossval.DefaultMaxMaskBoxes+1; i++ {
				rec.VLMBoxes = append(rec.VLMBoxes, [4]float64{10, 10, 20, 20})
			}
			rec.VLMMaskDecodeMS = 1.5
			r.Datasets[1].Summary = crossval.Summarize(crossval.KindRevisedGT, r.Datasets[1].Records)
		}, "mask fields are non-empty"},
		{"record mask pairs mismatch", func(r *crossval.Report) {
			r.Datasets[1].Records[0].MaskPairs = []crossval.MaskPair{{VLMIndex: 0, YOLOIndex: 0, BoxIOU: 0.9, MaskIoU: 0.9, MaskDice: 0.9, MaskMAE: 0.1, BoundaryF1: 0.9}}
		}, "mask_pairs has 1 entries"},
		{"record examples gt", func(r *crossval.Report) {
			r.Datasets[0].Records[0].GTBoxes = [][4]float64{{0, 0, 10, 10}}
			r.Datasets[0].Summary = crossval.Summarize(crossval.KindExamples, r.Datasets[0].Records)
		}, "gt_boxes must be empty"},
		{"record GT invalid box", func(r *crossval.Report) {
			r.Datasets[1].Records[0].GTBoxes = [][4]float64{{0, 0, 0, 10}}
			r.Datasets[1].Summary = crossval.Summarize(crossval.KindRevisedGT, r.Datasets[1].Records)
		}, "gt_boxes[0]"},
		{"summary tamper", func(r *crossval.Report) { r.Datasets[1].Summary.VLMvsYOLO.F1 = 0.1 }, "vlm_vs_yolo_boxes.f1"},
		{"summary images tamper", func(r *crossval.Report) { r.Datasets[1].Summary.Images = 2 }, "summary.images"},
		{"summary gt presence", func(r *crossval.Report) { r.Datasets[0].Summary.GTEval = &crossval.GTEval{} }, "gt_eval"},
		{"baseline missing required", func(r *crossval.Report) {
			var keep []crossval.Baseline
			for _, b := range r.Baselines {
				if b.Name != "review_bench200_3model/yolo26s" {
					keep = append(keep, b)
				}
			}
			r.Baselines = keep
		}, "missing required entry"},
		{"baseline duplicate name", func(r *crossval.Report) { r.Baselines[1].Name = r.Baselines[0].Name }, "duplicated"},
		{"baseline path traversal", func(r *crossval.Report) { r.Baselines[0].Path = "../secret/summary.json" }, "path="},
		{"baseline absolute path", func(r *crossval.Report) { r.Baselines[0].Path = "/tmp/summary.json" }, "path="},
		{"baseline sha bad", func(r *crossval.Report) { r.Baselines[0].SHA256 = "bad" }, "sha256"},
		{"baseline empty program", func(r *crossval.Report) { r.Baselines[0].Program = "" }, "missing program"},
		{"baseline n_images zero", func(r *crossval.Report) { r.Baselines[0].NImages = 0 }, "n_images"},
		{"baseline metrics negative", func(r *crossval.Report) { r.Baselines[0].Metrics["precision"] = -1 }, "must be >= 0"},
		{"baseline precision wrong", func(r *crossval.Report) { r.Baselines[0].Metrics["precision"] = 0.5 }, "does not match recomputed"},
		{"baseline missing precision", func(r *crossval.Report) { delete(r.Baselines[0].Metrics, "precision") }, "is missing"},
		{"baseline tp non-integer", func(r *crossval.Report) { r.Baselines[0].Metrics["tp"] = 9.5 }, "not a non-negative integer"},
		{"baseline notes empty", func(r *crossval.Report) { r.Baselines[0].Notes = nil }, "notes is empty"},
		{"semantics gt source", func(r *crossval.Report) { r.ComparisonSemantics.GTSource = "gt" }, "gt_source must declare"},
		{"semantics mask ref", func(r *crossval.Report) { r.ComparisonSemantics.MaskReference = "yolo masks" }, "mask_reference must state"},
		{"semantics input scaling", func(r *crossval.Report) { r.ComparisonSemantics.InputScaling = "resized" }, "input_scaling must declare"},
		{"semantics baseline mode", func(r *crossval.Report) { r.ComparisonSemantics.BaselineMode = "compared" }, "baseline_mode must state"},
		{"semantics sample vs full", func(r *crossval.Report) { r.ComparisonSemantics.SampleVsFull = "different" }, "sample_vs_full must state"},
		{"semantics mask scope", func(r *crossval.Report) { r.ComparisonSemantics.MaskScope = "masks" }, "mask_scope must declare"},
		{"semantics mask numerics empty", func(r *crossval.Report) { r.ComparisonSemantics.MaskNumerics = "" }, "mask_numerics"},
		{"notes missing mask vocab", func(r *crossval.Report) {
			r.Notes = []string{"note one", "note two", "note three", "note four", "note five"}
		}, "notes must document"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			rep := validReport(testSHA)
			tc.mut(rep)
			p := writeReport(t, rep)
			_, _, err := validateFile(p, nil)
			if err == nil {
				t.Fatalf("expected error containing %q, got nil", tc.want)
			}
			if !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("error %q does not contain %q", err.Error(), tc.want)
			}
		})
	}
}

func TestTopLevelJSONChecks(t *testing.T) {
	rep := validReport(testSHA)
	raw, err := json.Marshal(rep)
	if err != nil {
		t.Fatal(err)
	}
	base := map[string]any{}
	if err := json.Unmarshal(raw, &base); err != nil {
		t.Fatal(err)
	}
	copyMap := func() map[string]any {
		m := make(map[string]any, len(base))
		for k, v := range base {
			m[k] = v
		}
		return m
	}

	write := func(v any) string {
		b, err := json.Marshal(v)
		if err != nil {
			t.Fatal(err)
		}
		p := filepath.Join(t.TempDir(), "report.json")
		if err := os.WriteFile(p, b, 0o644); err != nil {
			t.Fatal(err)
		}
		return p
	}
	t.Run("missing field", func(t *testing.T) {
		m := copyMap()
		delete(m, "notes")
		_, _, err := validateFile(write(m), nil)
		if err == nil || !strings.Contains(err.Error(), "notes is missing") {
			t.Fatalf("got %v", err)
		}
	})
	t.Run("null field", func(t *testing.T) {
		m := copyMap()
		m["model"] = nil
		_, _, err := validateFile(write(m), nil)
		if err == nil || !strings.Contains(err.Error(), "model must not be null") {
			t.Fatalf("got %v", err)
		}
	})
	t.Run("unknown top-level field", func(t *testing.T) {
		m := copyMap()
		m["extra_field"] = 1
		_, _, err := validateFile(write(m), nil)
		if err == nil || !strings.Contains(err.Error(), "unknown field") {
			t.Fatalf("got %v", err)
		}
	})
	t.Run("trailing data", func(t *testing.T) {
		b, _ := json.Marshal(rep)
		p := filepath.Join(t.TempDir(), "report.json")
		if err := os.WriteFile(p, append(b, []byte("\n{}")...), 0o644); err != nil {
			t.Fatal(err)
		}
		_, _, err := validateFile(p, nil)
		if err == nil {
			t.Fatalf("expected trailing data error, got nil")
		}
	})
}

func TestGeneratedAtIsRFC3339(t *testing.T) {
	if _, err := time.Parse(time.RFC3339, validReport(testSHA).GeneratedAt); err != nil {
		t.Fatal(err)
	}
}

func TestHighQMaskRecordV2(t *testing.T) {
	t.Run("decoded within cap", func(t *testing.T) {
		rep := validReport(testSHA)
		rec := &rep.Datasets[1].Records[0]
		rec.VLMCount = 49
		rec.VLMBoxes = make([][4]float64, 0, 49)
		for i := 0; i < 49; i++ {
			rec.VLMBoxes = append(rec.VLMBoxes, [4]float64{200 + float64(i), 150, 500 + float64(i), 700})
		}
		rec.VLMMaskQueries = 49
		rec.VLMMasks = 49
		rec.VLMMaskBoxesWork = make([][4]float64, 0, 49)
		for i := 0; i < 49; i++ {
			rec.VLMMaskBoxesWork = append(rec.VLMMaskBoxesWork, [4]float64{200 + float64(i), 150, 500 + float64(i), 700})
		}
		rec.YOLOMasks = 0
		rec.YOLOBoxes = [][4]float64{}
		rec.YOLOMaskBoxesWork = [][4]float64{}
		rec.MaskPairs = []crossval.MaskPair{}
		rec.VLMMaskDecodeMS = 312345.678
		rep.Datasets[1].Summary = crossval.Summarize(crossval.KindRevisedGT, rep.Datasets[1].Records)
		if _, _, err := validateFile(writeReport(t, rep), nil); err != nil {
			t.Fatalf("valid high-Q record rejected: %v", err)
		}
	})
	t.Run("skipped above cap", func(t *testing.T) {
		rep := validReport(testSHA)
		rec := &rep.Datasets[1].Records[0]
		n := crossval.DefaultMaxMaskBoxes + 1
		rec.VLMCount = n
		rec.VLMBoxes = make([][4]float64, 0, n)
		for i := 0; i < n; i++ {
			rec.VLMBoxes = append(rec.VLMBoxes, [4]float64{200, 150, 500, 700})
		}
		rec.VLMMaskQueries = n
		rec.VLMMaskSkipReason = "paired <OBJ> boxes exceed configured max_mask_boxes=64 safety cap; mask decoder skipped"
		rec.VLMMasks = 0
		rec.VLMMaskBoxesWork = [][4]float64{}
		rec.YOLOMasks = 0
		rec.YOLOBoxes = [][4]float64{}
		rec.YOLOMaskBoxesWork = [][4]float64{}
		rec.MaskPairs = []crossval.MaskPair{}
		rec.VLMMaskDecodeMS = 0
		rep.Datasets[1].Summary = crossval.Summarize(crossval.KindRevisedGT, rep.Datasets[1].Records)
		if _, _, err := validateFile(writeReport(t, rep), nil); err != nil {
			t.Fatalf("valid capped-skip record rejected: %v", err)
		}
	})
}

func validCUDAReporFixture(t *testing.T) *crossval.Report {
	t.Helper()
	rep := validReport(testSHA)
	rep.RuntimeFingerprint.MaskProvider = "cuda"
	rep.Protocol.MaskProvider = crossval.MaskProviderCUDA
	rep.Protocol.MaskCertification = crossval.MaskCertificationCUDA
	rep.Protocol.MaskParityTolerance = crossval.MaskCUDAGoldenParityTolerance
	rep.Models.VLM.MaskProvider = "cuda"
	rep.Models.VLM.MaskCertified = true
	rep.ComparisonSemantics.MaskScope = "Full comparison: mask_provider=cuda pseudo-reference mask pixel metrics; not human-GT mask quality"
	rep.ComparisonSemantics.MaskNumerics = "CUDA opt-in hybrid, first-decode certification, 0.005 (5e-3) M6 budget; pseudo-reference only"
	rec := &rep.Datasets[1].Records[0]
	rec.VLMCount = 1
	rec.VLMMaskQueries = 1
	rec.VLMMasks = 1
	rec.VLMMaskDecodeMS = 12.5
	rec.VLMMaskBoxesWork = [][4]float64{{200, 150, 500, 700}}
	rec.YOLOBoxes = [][4]float64{}
	rec.YOLOMasks = 0
	rec.YOLOMaskBoxesWork = [][4]float64{}
	rec.MaskPairs = []crossval.MaskPair{}
	rep.Datasets[1].Summary = crossval.Summarize(crossval.KindRevisedGT, rep.Datasets[1].Records)
	return rep
}

func TestValidCUDAOptInReportV4(t *testing.T) {
	rep := validCUDAReporFixture(t)
	if _, _, err := validateFile(writeReport(t, rep), nil); err != nil {
		t.Fatalf("valid CUDA opt-in report rejected: %v", err)
	}
	cases := []struct {
		name string
		mut  func(*crossval.Report)
		want string
	}{
		{"missing certified", func(r *crossval.Report) { r.Models.VLM.MaskCertified = false }, "models.vlm.mask_certified=false"},
		{"cuda with disabled", func(r *crossval.Report) { r.Protocol.MaskDecodeMode = crossval.MaskDecodeModeDisabled }, "incompatible"},
		{"cuda parity tol cpu", func(r *crossval.Report) { r.Protocol.MaskParityTolerance = crossval.MaskCPUGoldenParityTolerance }, "protocol.mask_parity_tolerance"},
		{"cuda numerics missing budget", func(r *crossval.Report) { r.ComparisonSemantics.MaskNumerics = "cuda opt-in pseudo-reference" }, "mask_numerics"},
		{"cuda scope missing provider", func(r *crossval.Report) {
			r.ComparisonSemantics.MaskScope = "Full comparison: pseudo-reference mask pixel metrics"
		}, "mask_scope"},
		{"cuda zero masks", func(r *crossval.Report) {
			rec := &r.Datasets[1].Records[0]
			rec.VLMMaskQueries = 0
			rec.VLMMasks = 0
			rec.VLMMaskDecodeMS = 0
			rec.VLMMaskBoxesWork = [][4]float64{}
			r.Datasets[1].Summary = crossval.Summarize(crossval.KindRevisedGT, r.Datasets[1].Records)
		}, "at least one decoded mask"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			r := validCUDAReporFixture(t)
			tc.mut(r)
			_, _, err := validateFile(writeReport(t, r), nil)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("error=%v want substring %q", err, tc.want)
			}
		})
	}
}

func TestDisabledMaskDecodeModeV3(t *testing.T) {
	rep := validReport(testSHA)
	rep.Protocol.MaskDecodeMode = crossval.MaskDecodeModeDisabled
	rep.ComparisonSemantics.MaskScope = "Box-only comparison: mask decoding disabled; NOT a mask quality result"
	if _, _, err := validateFile(writeReport(t, rep), nil); err != nil {
		t.Fatalf("valid disabled-mode report rejected: %v", err)
	}
	t.Run("rejects non-zero mask fields", func(t *testing.T) {
		for name, mut := range map[string]func(r *crossval.Report){
			"queries": func(r *crossval.Report) { r.Datasets[1].Records[0].VLMMaskQueries = 1 },
			"masks": func(r *crossval.Report) {
				rec := &r.Datasets[1].Records[0]
				rec.VLMMaskQueries = 1
				rec.VLMMasks = 1
				rec.VLMMaskBoxesWork = [][4]float64{{200, 150, 500, 700}}
				rec.VLMMaskDecodeMS = 1.5
			},
			"decode_ms": func(r *crossval.Report) { r.Datasets[1].Records[0].VLMMaskDecodeMS = 1.5 },
			"skip_reason": func(r *crossval.Report) {
				r.Datasets[1].Records[0].VLMMaskSkipReason = "skip"
			},
			"mask_pairs": func(r *crossval.Report) {
				r.Datasets[1].Records[0].MaskPairs = []crossval.MaskPair{{VLMIndex: 0, YOLOIndex: 0, BoxIOU: 1}}
			},
		} {
			t.Run(name, func(t *testing.T) {
				r := validReport(testSHA)
				r.Protocol.MaskDecodeMode = crossval.MaskDecodeModeDisabled
				r.ComparisonSemantics.MaskScope = "Box-only comparison: mask decoding disabled; NOT a mask quality result"
				mut(r)
				r.Datasets[1].Summary = crossval.Summarize(crossval.KindRevisedGT, r.Datasets[1].Records)
				_, _, err := validateFile(writeReport(t, r), nil)
				if err == nil || !strings.Contains(err.Error(), "mask_decode_mode=disabled") {
					t.Fatalf("error=%v, want mask_decode_mode=disabled rejection", err)
				}
			})
		}
	})
	t.Run("rejects full mask scope", func(t *testing.T) {
		r := validReport(testSHA)
		r.Protocol.MaskDecodeMode = crossval.MaskDecodeModeDisabled
		// keep full-mode MaskScope from fixture
		_, _, err := validateFile(writeReport(t, r), nil)
		if err == nil || !strings.Contains(err.Error(), "mask_scope must declare box-only") {
			t.Fatalf("error=%v, want mask_scope rejection", err)
		}
	})
	t.Run("notes require mask_decode_mode", func(t *testing.T) {
		r := validReport(testSHA)
		r.Notes = []string{"max_mask_boxes", "MaskDecodeChunkSize", "MaskDecodeThreads", "four", "five"}
		_, _, err := validateFile(writeReport(t, r), nil)
		if err == nil || !strings.Contains(err.Error(), "notes must document mask_decode_mode") {
			t.Fatalf("error=%v, want notes must document mask_decode_mode", err)
		}
	})
}
