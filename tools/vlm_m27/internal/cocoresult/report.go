// Package cocoresult defines the stable m27-coco-person-val-v1 report schema
// and deterministic summary math shared by the runner and the CI checker.
package cocoresult

import (
	"fmt"
	"math"

	"github.com/DavidSche/raven-onnxruntime/vision/vlm/eval"
)

const (
	SchemaVersion      = "m27-coco-person-val-v1"
	ToolName           = "tools/vlm_m27/cocoeval"
	DatasetName        = "coco_val2017_person_subset"
	QueryPerson        = "person"
	DefaultMaxWidth    = eval.DefaultPreprocessWidth
	DefaultJPEGQuality = eval.PreprocessJPEGQuality
	DefaultMaxNew      = 300
	DefaultSeed        = 42
	BoxMatchIOU        = eval.IOUTh
)

// Report embeds the standard evaluation envelope fields flat at the top level.
type Report struct {
	eval.ReportEnvelope
	SchemaVersion string      `json:"schema_version"`
	Tool          string      `json:"tool"`
	GeneratedAt   string      `json:"generated_at"`
	Dataset       DatasetInfo `json:"dataset"`
	Protocol      Protocol    `json:"protocol"`
	Records       []Record    `json:"records"`
	Summary       Summary     `json:"summary"`
	Limitations   []string    `json:"limitations"`
}

// DatasetInfo records the exact human-annotated COCO subset provenance.
type DatasetInfo struct {
	Name               string          `json:"name"`
	Source             string          `json:"source"`
	ImageDir           string          `json:"image_dir"`
	AnnotationsPath    string          `json:"annotations_path"`
	AnnotationsSHA256  string          `json:"annotations_sha256"`
	AnnotationFilter   string          `json:"annotation_filter"`
	CategoryID         int             `json:"category_id"`
	CategoryName       string          `json:"category_name"`
	StagedImages       int             `json:"staged_images"`
	Images             int             `json:"images"`
	ExcludedImages     []ExcludedImage `json:"excluded_images"`
	GTImages           int             `json:"gt_images"`
	EmptyGTImages      int             `json:"empty_gt_images"`
	GTPersons          int             `json:"gt_persons"`
	MaxPersonsPerImage int             `json:"max_persons_per_image"`
}

// ExcludedImage records a staged file that could not be decoded by the pure-Go
// image/jpeg decoder and was therefore excluded before any model work.
type ExcludedImage struct {
	File   string `json:"file"`
	SHA256 string `json:"sha256"`
	Bytes  int    `json:"bytes"`
	Reason string `json:"reason"`
}

// Protocol pins the exact prompt/preprocess/decode protocol used.
type Protocol struct {
	Tasks            []string `json:"tasks"`
	Query            string   `json:"query"`
	MaxNewTokens     int      `json:"max_new_tokens"`
	MaxWidth         int      `json:"max_width"`
	JPEGQuality      int      `json:"jpeg_quality"`
	Preprocess       string   `json:"preprocess"`
	Temperature      float64  `json:"temperature"`
	Seed             int64    `json:"seed"`
	BoxMatchIOU      float64  `json:"box_match_iou"`
	Matcher          string   `json:"matcher"`
	ResponseProtocol string   `json:"response_protocol"`
}

// Record is one image's exact GT and both task outputs.
type Record struct {
	File         string       `json:"file"`
	ImageSHA256  string       `json:"image_sha256"`
	ImageBytes   int          `json:"image_bytes"`
	SourceWidth  int          `json:"source_width"`
	SourceHeight int          `json:"source_height"`
	WorkWidth    int          `json:"work_width"`
	WorkHeight   int          `json:"work_height"`
	Resized      bool         `json:"resized"`
	PreprocessMS float64      `json:"preprocess_ms"`
	GTBoxes      [][4]float64 `json:"gt_boxes"`
	Detection    RunRecord    `json:"detection"`
	Count        RunRecord    `json:"count"`
}

// RunRecord captures one prompt execution and its parsed normalized boxes
// converted back to source-image pixel coordinates.
type RunRecord struct {
	Text            string       `json:"text"`
	FinishReason    string       `json:"finish_reason"`
	PromptTokens    int          `json:"prompt_tokens"`
	GeneratedTokens int          `json:"generated_tokens"`
	ImageTokens     int          `json:"image_tokens"`
	DurationMS      float64      `json:"duration_ms"`
	ParsedItems     int          `json:"parsed_items"`
	InvalidBoxes    int          `json:"invalid_boxes"`
	Count           int          `json:"count"`
	Boxes           [][4]float64 `json:"boxes"`
	Error           string       `json:"error,omitempty"`
}

// CountBucket is one pre-declared GT-count stratum.
type CountBucket struct {
	Name      string  `json:"name"`
	Images    int     `json:"images"`
	Exact     int     `json:"exact"`
	ExactRate float64 `json:"exact_rate"`
	MAE       float64 `json:"mae"`
}

// Summary is recomputed from Records by Summarize and verified by the checker.
type Summary struct {
	Images          int              `json:"images"`
	Errors          int              `json:"errors"`
	Detection       DetectionSummary `json:"detection"`
	Count           CountSummary     `json:"count"`
	CountByGTBucket []CountBucket    `json:"count_by_gt_bucket"`
}

// DetectionSummary holds optimal-matching accumulated box detection metrics.
type DetectionSummary struct {
	EvaluatedImages  int     `json:"evaluated_images"`
	PredictedBoxes   int     `json:"predicted_boxes"`
	InvalidBoxes     int     `json:"invalid_boxes"`
	TP               int     `json:"tp"`
	FP               int     `json:"fp"`
	FN               int     `json:"fn"`
	Precision        float64 `json:"precision"`
	Recall           float64 `json:"recall"`
	F1               float64 `json:"f1"`
	MeanIoU          float64 `json:"mean_iou"`
	FalseAlarmImages int     `json:"false_alarm_images"`
	FalseAlarmRate   float64 `json:"false_alarm_rate"`
	MissedGTImages   int     `json:"missed_gt_images"`
	MatchedPairs     int     `json:"matched_pairs"`
	PRFAggregation   string  `json:"prf_aggregation"`
}

// CountSummary holds count accuracy over all images and the count_box protocol.
type CountSummary struct {
	ExactImages int     `json:"exact_images"`
	ExactRate   float64 `json:"exact_rate"`
	MAE         float64 `json:"mae"`
	PredTotal   int     `json:"pred_total"`
	GTTotal     int     `json:"gt_total"`
}

// Summarize computes all aggregate metrics from records. It is deterministic
// over record order so the CI checker can recompute the identical values.
func Summarize(records []Record) Summary {
	var s Summary
	s.Images = len(records)
	gtImages := 0
	emptyImages := 0
	var det runAccumulator
	countExact := 0
	countAbsErr := 0.0
	countPred := 0
	countGT := 0
	var buckets [4]bucketAccumulator
	for i := range records {
		rec := &records[i]
		if rec.Detection.Error != "" || rec.Count.Error != "" {
			s.Errors++
		}
		gt := len(rec.GTBoxes)
		countGT += gt
		if gt > 0 {
			gtImages++
		} else {
			emptyImages++
		}
		mr := eval.EvaluateImage(rec.Detection.Boxes, rec.GTBoxes, BoxMatchIOU)
		det.evaluated++
		det.predicted += len(rec.Detection.Boxes)
		det.invalid += rec.Detection.InvalidBoxes
		det.tp += mr.Optimal.TP
		det.fp += mr.Optimal.FP
		det.fn += mr.Optimal.FN
		det.matched += len(mr.OptimalPairs)
		det.iouSum += mr.OptMeanIoU * float64(len(mr.OptimalPairs))
		if gt == 0 && len(rec.Detection.Boxes) > 0 {
			det.falseAlarmImages++
		}
		if gt > 0 && len(rec.Detection.Boxes) == 0 {
			det.missedGTImages++
		}
		pred := rec.Count.Count
		countPred += pred
		if pred == gt {
			countExact++
		}
		countAbsErr += math.Abs(float64(pred - gt))
		buckets[bucketIndex(gt)].add(gt, pred)
	}
	s.Detection = DetectionSummary{
		EvaluatedImages:  det.evaluated,
		PredictedBoxes:   det.predicted,
		InvalidBoxes:     det.invalid,
		TP:               det.tp,
		FP:               det.fp,
		FN:               det.fn,
		Precision:        det.precision(),
		Recall:           det.recall(),
		F1:               det.f1(),
		MeanIoU:          det.meanIoU(),
		FalseAlarmImages: det.falseAlarmImages,
		FalseAlarmRate:   ratio(det.falseAlarmImages, emptyImages),
		MissedGTImages:   det.missedGTImages,
		MatchedPairs:     det.matched,
		PRFAggregation:   "optimal_match_tp_fp_fn_summed_then_prf",
	}
	s.Count = CountSummary{
		ExactImages: countExact,
		ExactRate:   ratio(countExact, len(records)),
		MAE:         mean(countAbsErr, len(records)),
		PredTotal:   countPred,
		GTTotal:     countGT,
	}
	for i, b := range buckets {
		s.CountByGTBucket = append(s.CountByGTBucket, b.summary(bucketNames[i]))
	}
	return s
}

var bucketNames = [4]string{"gt_0", "gt_1_2", "gt_3_5", "gt_6_plus"}

func bucketIndex(gt int) int {
	switch {
	case gt == 0:
		return 0
	case gt <= 2:
		return 1
	case gt <= 5:
		return 2
	default:
		return 3
	}
}

type runAccumulator struct {
	evaluated        int
	predicted        int
	invalid          int
	tp               int
	fp               int
	fn               int
	matched          int
	iouSum           float64
	falseAlarmImages int
	missedGTImages   int
}

func (a *runAccumulator) precision() float64 {
	if a.tp+a.fp == 0 {
		return 0
	}
	return float64(a.tp) / float64(a.tp+a.fp)
}

func (a *runAccumulator) recall() float64 {
	if a.tp+a.fn == 0 {
		return 0
	}
	return float64(a.tp) / float64(a.tp+a.fn)
}

func (a *runAccumulator) f1() float64 {
	p, r := a.precision(), a.recall()
	if p+r == 0 {
		return 0
	}
	return 2 * p * r / (p + r)
}

func (a *runAccumulator) meanIoU() float64 {
	if a.matched == 0 {
		return 0
	}
	return a.iouSum / float64(a.matched)
}

type bucketAccumulator struct {
	images int
	exact  int
	absErr float64
}

func (b *bucketAccumulator) add(gt, pred int) {
	b.images++
	if gt == pred {
		b.exact++
	}
	b.absErr += math.Abs(float64(pred - gt))
}

func (b bucketAccumulator) summary(name string) CountBucket {
	return CountBucket{
		Name:      name,
		Images:    b.images,
		Exact:     b.exact,
		ExactRate: ratio(b.exact, b.images),
		MAE:       mean(b.absErr, b.images),
	}
}

func ratio(n, d int) float64 {
	if d == 0 {
		return 0
	}
	return float64(n) / float64(d)
}

func mean(sum float64, n int) float64 {
	if n == 0 {
		return 0
	}
	return sum / float64(n)
}

// ValidateBasic performs schema-level invariants independent of records. It is
// shared by the checker and guards against malformed frozen reports.
func ValidateBasic(r *Report) error {
	if r == nil {
		return fmt.Errorf("nil report")
	}
	if r.SchemaVersion != SchemaVersion {
		return fmt.Errorf("schema_version=%q want %q", r.SchemaVersion, SchemaVersion)
	}
	if r.Tool != ToolName {
		return fmt.Errorf("tool=%q want %q", r.Tool, ToolName)
	}
	if err := eval.ValidateEnvelope(r.ReportEnvelope); err != nil {
		return err
	}
	if r.Dataset.CategoryID != 1 || r.Dataset.CategoryName != QueryPerson {
		return fmt.Errorf("dataset category=%d/%q want 1/person", r.Dataset.CategoryID, r.Dataset.CategoryName)
	}
	if len(r.Dataset.AnnotationsSHA256) != 64 {
		return fmt.Errorf("dataset annotations_sha256 invalid length %d", len(r.Dataset.AnnotationsSHA256))
	}
	if r.Dataset.StagedImages != r.Dataset.Images+len(r.Dataset.ExcludedImages) {
		return fmt.Errorf("dataset staged_images=%d images=%d excluded=%d", r.Dataset.StagedImages, r.Dataset.Images, len(r.Dataset.ExcludedImages))
	}
	if r.Dataset.ExcludedImages == nil {
		return fmt.Errorf("dataset excluded_images must be [] not null")
	}
	for i, ex := range r.Dataset.ExcludedImages {
		if ex.File == "" || len(ex.SHA256) != 64 || ex.Bytes <= 0 || ex.Reason == "" {
			return fmt.Errorf("dataset excluded_images[%d]=%+v invalid", i, ex)
		}
	}
	if r.Dataset.Images != len(r.Records) {
		return fmt.Errorf("dataset images=%d records=%d", r.Dataset.Images, len(r.Records))
	}
	if r.Dataset.Images == 0 {
		return fmt.Errorf("dataset has zero images")
	}
	if r.Protocol.Query != QueryPerson || r.Protocol.BoxMatchIOU != BoxMatchIOU ||
		r.Protocol.MaxWidth != DefaultMaxWidth || r.Protocol.JPEGQuality != DefaultJPEGQuality ||
		r.Protocol.MaxNewTokens != DefaultMaxNew || r.Protocol.Temperature != 0 || r.Protocol.Seed != DefaultSeed {
		return fmt.Errorf("protocol mismatch: %+v", r.Protocol)
	}
	if len(r.Protocol.Tasks) != 2 || r.Protocol.Tasks[0] != "detection" || r.Protocol.Tasks[1] != "count_box" {
		return fmt.Errorf("protocol tasks=%v want [detection count_box]", r.Protocol.Tasks)
	}
	if len(r.Limitations) == 0 {
		return fmt.Errorf("limitations must be documented")
	}
	return nil
}

// RecomputeSummary returns the canonical summary for the records and reports
// any mismatch with the stored summary at 1e-9 tolerance per scalar.
func RecomputeSummary(r *Report) (Summary, []string) {
	want := Summarize(r.Records)
	var diffs []string
	if intsDiffer(want.Images, r.Summary.Images) {
		diffs = append(diffs, fmt.Sprintf("images recorded=%d recomputed=%d", r.Summary.Images, want.Images))
	}
	if intsDiffer(want.Errors, r.Summary.Errors) {
		diffs = append(diffs, fmt.Sprintf("errors recorded=%d recomputed=%d", r.Summary.Errors, want.Errors))
	}
	compareDetection(&diffs, r.Summary.Detection, want.Detection)
	compareCount(&diffs, r.Summary.Count, want.Count)
	if len(r.Summary.CountByGTBucket) != len(want.CountByGTBucket) {
		diffs = append(diffs, fmt.Sprintf("count buckets recorded=%d recomputed=%d", len(r.Summary.CountByGTBucket), len(want.CountByGTBucket)))
	} else {
		for i := range want.CountByGTBucket {
			a, b := r.Summary.CountByGTBucket[i], want.CountByGTBucket[i]
			if a.Name != b.Name || intsDiffer(a.Images, b.Images) || intsDiffer(a.Exact, b.Exact) ||
				floatsDiffer(a.ExactRate, b.ExactRate) || floatsDiffer(a.MAE, b.MAE) {
				diffs = append(diffs, fmt.Sprintf("bucket %d recorded=%+v recomputed=%+v", i, a, b))
			}
		}
	}
	return want, diffs
}

func compareDetection(diffs *[]string, a, b DetectionSummary) {
	if a.PRFAggregation != b.PRFAggregation {
		*diffs = append(*diffs, fmt.Sprintf("detection prf_aggregation recorded=%q recomputed=%q", a.PRFAggregation, b.PRFAggregation))
	}
	intPairs := []struct {
		name string
		a, b int
	}{
		{"evaluated_images", a.EvaluatedImages, b.EvaluatedImages},
		{"predicted_boxes", a.PredictedBoxes, b.PredictedBoxes},
		{"invalid_boxes", a.InvalidBoxes, b.InvalidBoxes},
		{"tp", a.TP, b.TP},
		{"fp", a.FP, b.FP},
		{"fn", a.FN, b.FN},
		{"false_alarm_images", a.FalseAlarmImages, b.FalseAlarmImages},
		{"missed_gt_images", a.MissedGTImages, b.MissedGTImages},
		{"matched_pairs", a.MatchedPairs, b.MatchedPairs},
	}
	for _, p := range intPairs {
		if intsDiffer(p.a, p.b) {
			*diffs = append(*diffs, fmt.Sprintf("detection.%s recorded=%d recomputed=%d", p.name, p.a, p.b))
		}
	}
	floatPairs := []struct {
		name string
		a, b float64
	}{
		{"precision", a.Precision, b.Precision},
		{"recall", a.Recall, b.Recall},
		{"f1", a.F1, b.F1},
		{"mean_iou", a.MeanIoU, b.MeanIoU},
		{"false_alarm_rate", a.FalseAlarmRate, b.FalseAlarmRate},
	}
	for _, p := range floatPairs {
		if floatsDiffer(p.a, p.b) {
			*diffs = append(*diffs, fmt.Sprintf("detection.%s recorded=%g recomputed=%g", p.name, p.a, p.b))
		}
	}
}

func compareCount(diffs *[]string, a, b CountSummary) {
	if intsDiffer(a.ExactImages, b.ExactImages) {
		*diffs = append(*diffs, fmt.Sprintf("count.exact_images recorded=%d recomputed=%d", a.ExactImages, b.ExactImages))
	}
	if intsDiffer(a.PredTotal, b.PredTotal) {
		*diffs = append(*diffs, fmt.Sprintf("count.pred_total recorded=%d recomputed=%d", a.PredTotal, b.PredTotal))
	}
	if intsDiffer(a.GTTotal, b.GTTotal) {
		*diffs = append(*diffs, fmt.Sprintf("count.gt_total recorded=%d recomputed=%d", a.GTTotal, b.GTTotal))
	}
	if floatsDiffer(a.ExactRate, b.ExactRate) {
		*diffs = append(*diffs, fmt.Sprintf("count.exact_rate recorded=%g recomputed=%g", a.ExactRate, b.ExactRate))
	}
	if floatsDiffer(a.MAE, b.MAE) {
		*diffs = append(*diffs, fmt.Sprintf("count.mae recorded=%g recomputed=%g", a.MAE, b.MAE))
	}
}

func intsDiffer(a, b int) bool { return a != b }

func floatsDiffer(a, b float64) bool {
	if math.IsNaN(a) || math.IsNaN(b) || math.IsInf(a, 0) || math.IsInf(b, 0) {
		return true
	}
	const tol = 1e-9
	return math.Abs(a-b) > tol
}
