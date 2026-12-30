// Package crossval defines the Phase 18 cross-model comparison report schema
// (v4) shared by the runner (tools/vlm_m18/crossval) and the pure-Go gate
// (tools/vlm_m18/crossvalcheck). It depends only on the pure-Go
// vision/vlm/eval metrics package and never on ONNX Runtime.
package crossval

import (
	"math"
	"sort"

	"github.com/DavidSche/raven-onnxruntime/vision/vlm/eval"
)

const (
	SchemaVersion = "m18-vlm-crossval-v4"
	ToolName      = "tools/vlm_m18/crossval"

	KindExamples  = "examples"
	KindRevisedGT = "revised_gt"

	TaskSegmentation = "segmentation"
	QueryPerson      = "person"

	DefaultMaxNewTokens = 300
	DefaultSeed         = 42
	// DefaultMaxMaskBoxes is an explicit safety valve (not a decoder limit):
	// paired <OBJ> queries above it are skipped with a recorded reason. The
	// library itself supports larger Q via query chunking; 64 keeps
	// examples/ship.jpg (49 boxes) inside the evaluated range.
	DefaultMaxMaskBoxes = 64
	// DefaultMaskDecodeChunkSize / DefaultMaskDecodeThreads mirror the
	// explicit v2 protocol knobs; the runner passes them to vision/vlm.Config
	// and records them in the report.
	DefaultMaskDecodeChunkSize = 8
	DefaultMaskDecodeThreads   = 8
	RuntimeEnvelopeMax         = 1216 * 1216

	SelectionFixedExamples = "fixed_examples"
	SelectionAllSorted     = "all_sorted"
	SelectionEvenlySpaced  = "evenly_spaced_sorted"

	// MaskDecodeMode selects whether the report executes the mask decoder
	// (full) or is an explicit box-only revised-GT pass (disabled).
	MaskDecodeModeFull     = "full"
	MaskDecodeModeDisabled = "disabled"

	// MaskProviderCPU is the default FP32 CPU mask decoder session.
	MaskProviderCPU = "cpu"
	// MaskProviderCUDA is the explicit opt-in CUDA hybrid mask session. It is
	// certified fail-closed on the first decode and must only be requested with
	// MaskDecodeModeFull.
	MaskProviderCUDA = "cuda"

	MaskCertificationCPU  = "cpu-baseline"
	MaskCertificationCUDA = "cuda-first-decode-profile"

	// MaskCPUGoldenParityTolerance is the CPU golden parity tolerance used by
	// vision/vlm. MaskCUDAGoldenParityTolerance is the manifest M6 probability
	// max-abs budget and applies only to the explicit CUDA opt-in.
	MaskCPUGoldenParityTolerance  = 0.002
	MaskCUDAGoldenParityTolerance = 0.005
)

// ValidMaskDecodeMode reports whether mode is one of the declared v4 modes.
func ValidMaskDecodeMode(mode string) bool {
	return mode == MaskDecodeModeFull || mode == MaskDecodeModeDisabled
}

// ValidMaskProvider reports whether provider is one of the declared v4 mask
// decoder execution providers.
func ValidMaskProvider(provider string) bool {
	return provider == MaskProviderCPU || provider == MaskProviderCUDA
}

// MaskCertification returns the declared certification label for provider.
func MaskCertification(provider string) string {
	if provider == MaskProviderCUDA {
		return MaskCertificationCUDA
	}
	return MaskCertificationCPU
}

// MaskParityTolerance returns the golden parity tolerance associated with the
// explicitly requested mask provider.
func MaskParityTolerance(provider string) float64 {
	if provider == MaskProviderCUDA {
		return MaskCUDAGoldenParityTolerance
	}
	return MaskCPUGoldenParityTolerance
}

// MaskPair records metrics for one matched VLM-mask / YOLO-mask instance pair.
type MaskPair struct {
	VLMIndex   int     `json:"vlm_index"`
	YOLOIndex  int     `json:"yolo_index"`
	BoxIOU     float64 `json:"box_iou"`
	MaskIoU    float64 `json:"mask_iou"`
	MaskDice   float64 `json:"mask_dice"`
	MaskMAE    float64 `json:"mask_mae"`
	BoundaryF1 float64 `json:"boundary_f1"`
}

// Record is one evaluated image. Box coordinates for VLM/YOLO/GT are in the
// source-image pixel frame; mask boxes are in the working (preprocessed) image
// pixel frame because mask arrays are compared at working resolution.
type Record struct {
	File            string       `json:"file"`
	SourceWidth     int          `json:"source_width"`
	SourceHeight    int          `json:"source_height"`
	WorkWidth       int          `json:"work_width"`
	WorkHeight      int          `json:"work_height"`
	WorkPixels      int          `json:"work_pixels"`
	Resized         bool         `json:"resized"`
	ImageSHA256     string       `json:"image_sha256"`
	ImageBytes      int          `json:"image_bytes"`
	PreprocessMS    float64      `json:"preprocess_ms"`
	VLMRunMS        float64      `json:"vlm_run_ms"`
	YOLORunMS       float64      `json:"yolo_run_ms"`
	VLMImageTokens  int          `json:"vlm_image_tokens"`
	VLMPromptTokens int          `json:"vlm_prompt_tokens"`
	VLMGenerated    int          `json:"vlm_generated_tokens"`
	VLMFinishReason string       `json:"vlm_finish_reason"`
	VLMText         string       `json:"vlm_text"`
	VLMCount        int          `json:"vlm_count"`
	VLMInvalidBoxes int          `json:"vlm_invalid_boxes"`
	VLMBoxes        [][4]float64 `json:"vlm_boxes"`
	// VLMMaskQueries is the number of paired <OBJ> hidden/box queries offered
	// to the mask decode stage (after min(boxes, hiddens) truncation). It can
	// exceed protocol.max_mask_boxes only when VLMMaskSkipReason is set.
	VLMMaskQueries    int          `json:"vlm_mask_queries"`
	VLMMaskDecodeMS   float64      `json:"vlm_mask_decode_ms"`
	VLMMasks          int          `json:"vlm_masks"`
	VLMMaskBoxesWork  [][4]float64 `json:"vlm_mask_boxes_work"`
	YOLOBoxes         [][4]float64 `json:"yolo_boxes"`
	YOLOMasks         int          `json:"yolo_masks"`
	YOLOMaskBoxesWork [][4]float64 `json:"yolo_mask_boxes_work"`
	MaskPairs         []MaskPair   `json:"mask_pairs"`
	VLMMaskSkipReason string       `json:"vlm_mask_skip_reason,omitempty"`
	GTBoxes           [][4]float64 `json:"gt_boxes"`
	Error             string       `json:"error"`
}

// PRFMetrics is a precision/recall/F1 bundle with a global matched-pair mean
// IoU (0 when no pairs matched).
type PRFMetrics struct {
	TP        int     `json:"tp"`
	FP        int     `json:"fp"`
	FN        int     `json:"fn"`
	Precision float64 `json:"precision"`
	Recall    float64 `json:"recall"`
	F1        float64 `json:"f1"`
	MeanIoU   float64 `json:"mean_iou"`
}

// GTEval aggregates VLM and YOLO box predictions against revised human GT.
type GTEval struct {
	Images               int        `json:"images"`
	GTBoxes              int        `json:"gt_boxes"`
	EmptyGTImages        int        `json:"empty_gt_images"`
	VLMFalseAlarmImages  int        `json:"vlm_false_alarm_images"`
	YOLOFalseAlarmImages int        `json:"yolo_false_alarm_images"`
	VLMCountMAE          float64    `json:"vlm_count_mae"`
	VLMCountExactRate    float64    `json:"vlm_count_exact_rate"`
	YOLOCountMAE         float64    `json:"yolo_count_mae"`
	YOLOCountExactRate   float64    `json:"yolo_count_exact_rate"`
	VLMBoxes             PRFMetrics `json:"vlm_boxes"`
	YOLOBoxes            PRFMetrics `json:"yolo_boxes"`
}

// DatasetSummary is fully recomputed by the gate from Records.
type DatasetSummary struct {
	Images             int        `json:"images"`
	Errors             int        `json:"errors"`
	ResizedImages      int        `json:"resized_images"`
	VLMBoxes           int        `json:"vlm_boxes"`
	VLMMasks           int        `json:"vlm_masks"`
	YOLOBoxes          int        `json:"yolo_boxes"`
	YOLOMasks          int        `json:"yolo_masks"`
	VLMTruncated       int        `json:"vlm_truncated"`
	VLMvsYOLO          PRFMetrics `json:"vlm_vs_yolo_boxes"`
	GTEval             *GTEval    `json:"gt_eval,omitempty"`
	MaskPairs          int        `json:"mask_pairs"`
	MaskMeanIoU        float64    `json:"mask_mean_iou"`
	MaskMeanDice       float64    `json:"mask_mean_dice"`
	MaskMeanMAE        float64    `json:"mask_mean_mae"`
	MaskMeanBoundaryF1 float64    `json:"mask_mean_boundary_f1"`
	MaskIoUP50         float64    `json:"mask_iou_p50"`
	MaskDiceP50        float64    `json:"mask_dice_p50"`
	PreprocessMSP50    float64    `json:"preprocess_ms_p50"`
	PreprocessMSP95    float64    `json:"preprocess_ms_p95"`
	VLMRequestMSP50    float64    `json:"vlm_request_ms_p50"`
	VLMRequestMSP95    float64    `json:"vlm_request_ms_p95"`
	YOLORequestMSP50   float64    `json:"yolo_request_ms_p50"`
	YOLORequestMSP95   float64    `json:"yolo_request_ms_p95"`
	TotalWallMSP50     float64    `json:"total_wall_ms_p50"`
	TotalWallMSP95     float64    `json:"total_wall_ms_p95"`
}

// DatasetProvenance records image/GT source metadata and deterministic selection.
type DatasetProvenance struct {
	ImageDir        string             `json:"image_dir"`
	AvailableImages int                `json:"available_images"`
	SelectedImages  int                `json:"selected_images"`
	SelectionMethod string             `json:"selection_method"`
	RequestedLimit  int                `json:"requested_limit"`
	GTFiles         []GTFileProvenance `json:"gt_files"`
}

// GTFileProvenance identifies a revised GT JSON source.
type GTFileProvenance struct {
	Path        string `json:"path"`
	SHA256      string `json:"sha256"`
	GeneratedAt string `json:"generated_at"`
	Source      string `json:"source"`
	Dataset     string `json:"dataset"`
	Images      int    `json:"images"`
	Boxes       int    `json:"boxes"`
	Empty       int    `json:"empty"`
}

// Dataset is one named evaluation subset.
type Dataset struct {
	Name       string            `json:"name"`
	Kind       string            `json:"kind"`
	Provenance DatasetProvenance `json:"provenance"`
	Records    []Record          `json:"records"`
	Summary    DatasetSummary    `json:"summary"`
}

// Protocol captures the task/prompt and metric thresholds.
type Protocol struct {
	Task                  string               `json:"task"`
	Query                 string               `json:"query"`
	MaxNewTokens          int                  `json:"max_new_tokens"`
	MaskDecodeMode        string               `json:"mask_decode_mode"`
	MaskProvider          string               `json:"mask_provider"`
	MaskCertification     string               `json:"mask_certification"`
	MaskParityTolerance   float64              `json:"mask_parity_tolerance"`
	MaxMaskBoxes          int                  `json:"max_mask_boxes"`
	MaskDecodeChunkSize   int                  `json:"mask_decode_chunk_size"`
	MaskDecodeThreads     int                  `json:"mask_decode_threads"`
	Temperature           float64              `json:"temperature"`
	Seed                  int64                `json:"seed"`
	RejectWholeImageBoxes bool                 `json:"reject_whole_image_boxes"`
	ResponseProtocol      string               `json:"response_protocol"`
	BoxMatchIoU           float64              `json:"box_match_iou"`
	MaskEval              eval.MaskEvalOptions `json:"mask_eval"`
}

// PreprocessSpec records the declared image scaling contract.
type PreprocessSpec struct {
	MaxWidth                 int    `json:"max_width"`
	JPEGQuality              int    `json:"jpeg_quality"`
	RuntimeEnvelopeMaxPixels int    `json:"runtime_envelope_max_pixels"`
	ResizePolicy             string `json:"resize_policy"`
}

// VLRuntime records the VLM runtime placement and load time.
type VLMRuntime struct {
	ModelDir             string  `json:"model_dir"`
	Policy               string  `json:"policy"`
	Variant              string  `json:"variant"`
	ActivationDType      string  `json:"activation_dtype"`
	Provider             string  `json:"provider"`
	VisionProvider       string  `json:"vision_provider"`
	EmbedProvider        string  `json:"embed_provider"`
	DecoderProvider      string  `json:"decoder_provider"`
	MaskProvider         string  `json:"mask_provider"`
	MaskCertified        bool    `json:"mask_certified"`
	StrictEP             bool    `json:"strict_ep"`
	CUDAInitialized      bool    `json:"cuda_initialized"`
	ORTReportedVersion   string  `json:"ort_reported_version"`
	ArtifactID           string  `json:"artifact_id"`
	GraphContractVersion string  `json:"graph_contract_version"`
	ModelFamily          string  `json:"model_family"`
	ModelRevision        string  `json:"model_revision"`
	LoadMS               float64 `json:"model_load_ms"`
}

// ReferenceSegSpec records the reference segmentation model configuration.
type ReferenceSegSpec struct {
	Family        string  `json:"family"`
	ModelPath     string  `json:"model_path"`
	ModelSHA256   string  `json:"model_sha256"`
	InputSize     int     `json:"input_size"`
	UseCUDA       bool    `json:"use_cuda"`
	ConfThreshold float64 `json:"conf_threshold"`
	IOUThreshold  float64 `json:"iou_threshold"`
	MaskThreshold float64 `json:"mask_threshold"`
	ClassFilter   []int   `json:"class_filter"`
	LoadMS        float64 `json:"model_load_ms"`
}

// Models groups the VLM runtime and reference segmentation model metadata.
type Models struct {
	VLM          VLMRuntime       `json:"vlm"`
	ReferenceSeg ReferenceSegSpec `json:"reference_seg"`
}

// Baseline is a read-only sibling test-report summary entry.
type Baseline struct {
	Name        string             `json:"name"`
	Path        string             `json:"path"`
	SHA256      string             `json:"sha256"`
	Program     string             `json:"program"`
	Version     string             `json:"version"`
	GeneratedAt string             `json:"generated_at"`
	Dataset     string             `json:"dataset"`
	NImages     int                `json:"n_images"`
	GTPersons   int                `json:"gt_persons"`
	Metrics     map[string]float64 `json:"metrics"`
	Notes       []string           `json:"notes"`
}

// ComparisonSemantics fixes the interpretation of the comparison result.
type ComparisonSemantics struct {
	GTSource      string `json:"gt_source"`
	MaskReference string `json:"mask_reference"`
	InputScaling  string `json:"input_scaling"`
	BaselineMode  string `json:"baseline_mode"`
	SampleVsFull  string `json:"sample_vs_full"`
	MaskScope     string `json:"mask_scope"`
	MaskNumerics  string `json:"mask_numerics"`
}

// Report is the top-level m18-vlm-crossval-v4 report.
type Report struct {
	eval.ReportEnvelope
	SchemaVersion       string              `json:"schema_version"`
	Tool                string              `json:"tool"`
	GeneratedAt         string              `json:"generated_at"`
	Protocol            Protocol            `json:"protocol"`
	Preprocess          PreprocessSpec      `json:"preprocess"`
	Models              Models              `json:"models"`
	Datasets            []Dataset           `json:"datasets"`
	Baselines           []Baseline          `json:"baselines"`
	ComparisonSemantics ComparisonSemantics `json:"comparison_semantics"`
	Notes               []string            `json:"notes"`
}

// Summarize recomputes all dataset summary fields from Records using the
// reference metrics in vision/vlm/eval. Metrics use rounded six-decimal values
// and timings use rounded millisecond values to keep reports deterministic.
func Summarize(kind string, recs []Record) DatasetSummary {
	var s DatasetSummary
	s.Images = len(recs)
	var vlmT, vlmF, vlmN int
	var vlmIoU IoUAccum
	var gtVTP, gtVFP, gtVFN int
	var gtVT IoUAccum
	var gtYTP, gtYFP, gtYFN int
	var gtY IoUAccum
	var gtImages, gtBoxes, emptyGT, vlmFalseAlarm, yoloFalseAlarm int
	var vlmCountAbs, vlmCountExact, yoloCountAbs, yoloCountExact int
	var maskIoU, maskDice, maskMAE, maskBoundary []float64
	preMS := make([]float64, 0, len(recs))
	vlmMS := make([]float64, 0, len(recs))
	yoloMS := make([]float64, 0, len(recs))
	totalMS := make([]float64, 0, len(recs))

	for _, r := range recs {
		if r.Error != "" {
			s.Errors++
		}
		if r.Resized {
			s.ResizedImages++
		}
		if r.VLMFinishReason == "max_new_tokens" {
			s.VLMTruncated++
		}
		s.VLMBoxes += len(r.VLMBoxes)
		s.VLMMasks += r.VLMMasks
		s.YOLOBoxes += len(r.YOLOBoxes)
		s.YOLOMasks += r.YOLOMasks

		match := eval.EvaluateImage(r.VLMBoxes, r.YOLOBoxes, eval.IOUTh)
		vlmT += match.Optimal.TP
		vlmF += match.Optimal.FP
		vlmN += match.Optimal.FN
		for _, p := range match.OptimalPairs {
			vlmIoU.sum += p.IOU
			vlmIoU.n++
		}

		for _, mp := range r.MaskPairs {
			maskIoU = append(maskIoU, mp.MaskIoU)
			maskDice = append(maskDice, mp.MaskDice)
			maskMAE = append(maskMAE, mp.MaskMAE)
			maskBoundary = append(maskBoundary, mp.BoundaryF1)
		}

		preMS = append(preMS, r.PreprocessMS)
		vlmMS = append(vlmMS, r.VLMRunMS)
		yoloMS = append(yoloMS, r.YOLORunMS)
		totalMS = append(totalMS, r.PreprocessMS+r.VLMRunMS+r.YOLORunMS)

		if kind == KindRevisedGT {
			gtImages++
			gtBoxes += len(r.GTBoxes)
			if len(r.GTBoxes) == 0 {
				emptyGT++
				if len(r.VLMBoxes) > 0 {
					vlmFalseAlarm++
				}
				if len(r.YOLOBoxes) > 0 {
					yoloFalseAlarm++
				}
			}
			if len(r.VLMBoxes) == len(r.GTBoxes) {
				vlmCountExact++
			}
			if len(r.YOLOBoxes) == len(r.GTBoxes) {
				yoloCountExact++
			}
			vlmCountAbs += absInt(len(r.VLMBoxes) - len(r.GTBoxes))
			yoloCountAbs += absInt(len(r.YOLOBoxes) - len(r.GTBoxes))

			vm := eval.EvaluateImage(r.VLMBoxes, r.GTBoxes, eval.IOUTh)
			gtVTP += vm.Optimal.TP
			gtVFP += vm.Optimal.FP
			gtVFN += vm.Optimal.FN
			for _, p := range vm.OptimalPairs {
				gtVT.sum += p.IOU
				gtVT.n++
			}
			ym := eval.EvaluateImage(r.YOLOBoxes, r.GTBoxes, eval.IOUTh)
			gtYTP += ym.Optimal.TP
			gtYFP += ym.Optimal.FP
			gtYFN += ym.Optimal.FN
			for _, p := range ym.OptimalPairs {
				gtY.sum += p.IOU
				gtY.n++
			}
		}
	}

	s.VLMvsYOLO = prf(vlmT, vlmF, vlmN, vlmIoU)
	if kind == KindRevisedGT {
		ge := &GTEval{
			Images:               gtImages,
			GTBoxes:              gtBoxes,
			EmptyGTImages:        emptyGT,
			VLMFalseAlarmImages:  vlmFalseAlarm,
			YOLOFalseAlarmImages: yoloFalseAlarm,
			VLMBoxes:             prf(gtVTP, gtVFP, gtVFN, gtVT),
			YOLOBoxes:            prf(gtYTP, gtYFP, gtYFN, gtY),
		}
		if gtImages > 0 {
			ge.VLMCountMAE = round6(float64(vlmCountAbs) / float64(gtImages))
			ge.VLMCountExactRate = round6(float64(vlmCountExact) / float64(gtImages))
			ge.YOLOCountMAE = round6(float64(yoloCountAbs) / float64(gtImages))
			ge.YOLOCountExactRate = round6(float64(yoloCountExact) / float64(gtImages))
		}
		s.GTEval = ge
	}

	s.MaskPairs = len(maskIoU)
	if len(maskIoU) > 0 {
		s.MaskMeanIoU = round6(mean(maskIoU))
		s.MaskMeanDice = round6(mean(maskDice))
		s.MaskMeanMAE = round6(mean(maskMAE))
		s.MaskMeanBoundaryF1 = round6(mean(maskBoundary))
		s.MaskIoUP50 = round6(eval.Percentiles(maskIoU, []float64{50})[50])
		s.MaskDiceP50 = round6(eval.Percentiles(maskDice, []float64{50})[50])
	}
	s.PreprocessMSP50, s.PreprocessMSP95 = round3(percentile50(preMS)), round3(percentile95(preMS))
	s.VLMRequestMSP50, s.VLMRequestMSP95 = round3(percentile50(vlmMS)), round3(percentile95(vlmMS))
	s.YOLORequestMSP50, s.YOLORequestMSP95 = round3(percentile50(yoloMS)), round3(percentile95(yoloMS))
	s.TotalWallMSP50, s.TotalWallMSP95 = round3(percentile50(totalMS)), round3(percentile95(totalMS))
	return s
}

type IoUAccum struct {
	sum float64
	n   int
}

func prf(tp, fp, fn int, iou IoUAccum) PRFMetrics {
	p := eval.MakePRF(tp, fp, fn)
	m := PRFMetrics{TP: p.TP, FP: p.FP, FN: p.FN, Precision: round6(p.Precision), Recall: round6(p.Recall), F1: round6(p.F1)}
	if iou.n > 0 {
		m.MeanIoU = round6(iou.sum / float64(iou.n))
	}
	return m
}

func mean(xs []float64) float64 {
	if len(xs) == 0 {
		return 0
	}
	sum := 0.0
	for _, x := range xs {
		sum += x
	}
	return sum / float64(len(xs))
}

func percentile50(xs []float64) float64 {
	return eval.Percentiles(xs, []float64{50})[50]
}

func percentile95(xs []float64) float64 {
	return eval.Percentiles(xs, []float64{95})[95]
}

func round6(v float64) float64 { return math.Round(v*1e6) / 1e6 }
func round3(v float64) float64 { return math.Round(v*1e3) / 1e3 }

func absInt(v int) int {
	if v < 0 {
		return -v
	}
	return v
}

// SortedUnique returns a sorted copy of xs with duplicates removed.
func SortedUnique(xs []string) []string {
	cp := append([]string(nil), xs...)
	sort.Strings(cp)
	out := cp[:0]
	for _, s := range cp {
		if len(out) == 0 || out[len(out)-1] != s {
			out = append(out, s)
		}
	}
	return out
}
