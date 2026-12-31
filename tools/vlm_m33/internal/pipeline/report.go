// Package pipeline defines the stable m33-coco-dataset-pipeline-v1 report
// schema, deterministic summary math and shared validation for the Phase 33
// end-to-end COCO dataset pipeline runner and CI checker.
package pipeline

import (
	"fmt"
	"math"

	"github.com/DavidSche/raven-onnxruntime/vision/vlm"
	"github.com/DavidSche/raven-onnxruntime/vision/vlm/eval"
)

const (
	SchemaVersion         = "m33-coco-dataset-pipeline-v1"
	ToolName              = "tools/vlm_m33/cocodataset"
	Method                = "live_e2e_coco_dataset_pipeline_on_frozen_wevisone_vl_2b_fp16_artifact"
	DatasetName           = "coco_val2017_e2e_subset"
	DefaultCategory       = "person"
	DefaultMaxWidth       = eval.DefaultPreprocessWidth
	DefaultJPEGQuality    = eval.PreprocessJPEGQuality
	DefaultMaxNew         = 300
	DefaultSeed           = 42
	BoxMatchIOU           = eval.IOUTh
	MaskMatchIOU          = eval.DefaultMaskMatchThreshold
	MaskThreshold         = eval.DefaultMaskThreshold
	MaskBoundaryTolerance = eval.DefaultMaskBoundaryTolerance
	DefaultMaskProvider   = "cpu"
	DefaultMaskChunkSize  = vlm.DefaultMaskDecodeChunkSize
	DefaultMaskThreads    = 16
	PRFAggregation        = "optimal_match_tp_fp_fn_summed_then_prf"
	MaskPRFAggregation    = "optimal_mask_match_tp_fp_fn_summed_then_prf"
	PreprocessContract    = "vision/vlm/eval.PreprocessBenchImage: only images wider than max_width are area-resized, then JPEG Q85 round-trip; runtime envelope max_image_pixels=1478656 must hold for every working image."
	Rasterization         = "pure-Go scanline even-odd polygon rasterization at pixel centers (x+0.5,y+0.5), half-open [xa,xb) horizontal spans, union of all COCO polygon rings scaled from source to work dimensions and clipped to work image; GT binary probability 1/0"
	MatcherContract       = "detection/count: eval.MatchPairsOpt (Hungarian max-cardinality max-IoU), PRF summed over images then computed; segmentation: eval.EvaluateMaskInstances (Hungarian max-cardinality max-IoU over binary masks at threshold 0.5 with MatchThreshold 0.5), PRF summed over images then computed; per-image mask means averaged over matched pairs"
	PromptBuilder         = "detection via wevisone.Engine.Detect; count_box via wevisone.BuildPrompt+Generate because manifest capabilities.tasks does not yet declare count_box; segmentation via wevisone.Engine.Segment with CollectObjectHidden=true and CollectMaskFeatures=true; parsed <OBJ> boxes and captured hiddens pair in response order and run through Engine.DecodeMasks in ceil(Q/effective_mask_decode_chunk_size) chunks"
	SelectionRule         = "deterministic sorted intersection of local image files (*.jpg/*.jpeg/*.png) and COCO images[].file_name, limited to the first -limit entries; images that fail the pure-Go full image decode are excluded with sha256/bytes/reason before any model work"
)

// Tasks returns the fixed canonical task order of the pipeline.
func Tasks() []string {
	return []string{"detection", "count_box", "segmentation"}
}

// Report embeds the standard evaluation envelope fields flat at the top level.
type Report struct {
	eval.ReportEnvelope
	SchemaVersion string      `json:"schema_version"`
	Tool          string      `json:"tool"`
	Method        string      `json:"method"`
	GeneratedAt   string      `json:"generated_at"`
	Dataset       DatasetInfo `json:"dataset"`
	Protocol      Protocol    `json:"protocol"`
	Records       []Record    `json:"records"`
	Summary       Summary     `json:"summary"`
	Limitations   []string    `json:"limitations"`
}

// DatasetInfo records the exact COCO dataset provenance and selection counts.
type DatasetInfo struct {
	Name                 string          `json:"name"`
	Source               string          `json:"source"`
	ImageDir             string          `json:"image_dir"`
	AnnotationsPath      string          `json:"annotations_path"`
	AnnotationsSHA256    string          `json:"annotations_sha256"`
	SelectionRule        string          `json:"selection_rule"`
	AnnotationFilter     string          `json:"annotation_filter"`
	CategoryID           int             `json:"category_id"`
	CategoryName         string          `json:"category_name"`
	StagedImages         int             `json:"staged_images"`
	Images               int             `json:"images"`
	ExcludedImages       []ExcludedImage `json:"excluded_images"`
	GTImages             int             `json:"gt_images"`
	EmptyGTImages        int             `json:"empty_gt_images"`
	GTInstances          int             `json:"gt_instances"`
	MaxInstancesPerImage int             `json:"max_instances_per_image"`
	GTMaskPixelsTotal    int             `json:"gt_mask_pixels_total"`
}

// ExcludedImage records a candidate file excluded before any model work.
type ExcludedImage struct {
	File   string `json:"file"`
	SHA256 string `json:"sha256"`
	Bytes  int    `json:"bytes"`
	Reason string `json:"reason"`
}

// Protocol pins the exact prompt/preprocess/mask-decode/rasterization protocol.
type Protocol struct {
	Tasks                 []string `json:"tasks"`
	Query                 string   `json:"query"`
	MaxNewTokens          int      `json:"max_new_tokens"`
	MaxWidth              int      `json:"max_width"`
	JPEGQuality           int      `json:"jpeg_quality"`
	Preprocess            string   `json:"preprocess"`
	Temperature           float64  `json:"temperature"`
	Seed                  int64    `json:"seed"`
	BoxMatchIOU           float64  `json:"box_match_iou"`
	MaskThreshold         float64  `json:"mask_threshold"`
	MaskBoundaryTolerance int      `json:"mask_boundary_tolerance"`
	MaskMatchIOU          float64  `json:"mask_match_iou"`
	MaskDecodeProvider    string   `json:"mask_decode_provider"`
	MaskDecodeChunkSize   int      `json:"mask_decode_chunk_size"`
	MaskDecodeThreads     int      `json:"mask_decode_threads"`
	Rasterization         string   `json:"rasterization"`
	PromptBuilder         string   `json:"prompt_builder"`
	Matcher               string   `json:"matcher"`
	ResponseProtocol      string   `json:"response_protocol"`
}

// Record is one image's exact GT and all three task outputs.
type Record struct {
	File            string                  `json:"file"`
	ImageSHA256     string                  `json:"image_sha256"`
	ImageBytes      int                     `json:"image_bytes"`
	SourceWidth     int                     `json:"source_width"`
	SourceHeight    int                     `json:"source_height"`
	WorkWidth       int                     `json:"work_width"`
	WorkHeight      int                     `json:"work_height"`
	Resized         bool                    `json:"resized"`
	PreprocessMS    float64                 `json:"preprocess_ms"`
	GTBoxes         [][4]float64            `json:"gt_boxes"`
	GTAnnotationIDs []int64                 `json:"gt_annotation_ids"`
	GTMaskAreas     []int                   `json:"gt_mask_areas"`
	Detection       RunRecord               `json:"detection"`
	Count           RunRecord               `json:"count"`
	Segmentation    RunRecord               `json:"segmentation"`
	MaskInstances   eval.MaskInstanceResult `json:"mask_instances"`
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
	Masks           int          `json:"masks"`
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
	Images        int                  `json:"images"`
	Errors        int                  `json:"errors"`
	Detection     DetectionSummary     `json:"detection"`
	Count         CountSummary         `json:"count"`
	CountByGT     []CountBucket        `json:"count_by_gt_bucket"`
	MaskDetection MaskDetectionSummary `json:"mask_detection"`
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

// MaskDetectionSummary holds instance mask detection metrics accumulated over
// images (TP/FP/FN from eval.EvaluateMaskInstances per image, then PRF
// computed from the summed counts).
type MaskDetectionSummary struct {
	EvaluatedImages  int     `json:"evaluated_images"`
	PredInstances    int     `json:"pred_instances"`
	GTInstances      int     `json:"gt_instances"`
	TP               int     `json:"tp"`
	FP               int     `json:"fp"`
	FN               int     `json:"fn"`
	Precision        float64 `json:"precision"`
	Recall           float64 `json:"recall"`
	F1               float64 `json:"f1"`
	MatchedPairs     int     `json:"matched_pairs"`
	MeanIoU          float64 `json:"mean_iou"`
	MeanDice         float64 `json:"mean_dice"`
	MeanBoundaryF1   float64 `json:"mean_boundary_f1"`
	MeanMAE          float64 `json:"mean_mae"`
	FalseAlarmImages int     `json:"false_alarm_images"`
	FalseAlarmRate   float64 `json:"false_alarm_rate"`
	MissedGTImages   int     `json:"missed_gt_images"`
	PRFAggregation   string  `json:"prf_aggregation"`
}

// DatasetCounts are the deterministic dataset counts recomputed from records.
type DatasetCounts struct {
	GTImages             int
	EmptyGTImages        int
	GTInstances          int
	MaxInstancesPerImage int
	GTMaskPixelsTotal    int
}

// ComputeDatasetCounts derives GT dataset counts from validated records.
func ComputeDatasetCounts(records []Record) DatasetCounts {
	var c DatasetCounts
	for i := range records {
		rec := &records[i]
		n := len(rec.GTBoxes)
		c.GTInstances += n
		if n > 0 {
			c.GTImages++
			if n > c.MaxInstancesPerImage {
				c.MaxInstancesPerImage = n
			}
		} else {
			c.EmptyGTImages++
		}
		for _, a := range rec.GTMaskAreas {
			c.GTMaskPixelsTotal += a
		}
	}
	return c
}

// BuildLimitations returns the deterministic limitations text for a report.
func BuildLimitations(d *DatasetInfo) []string {
	if d == nil {
		return nil
	}
	return []string{
		fmt.Sprintf("Local COCO val2017 subset: %d staged images, %d decodable/evaluated (%d with %s, %d empty, %d %s instances), %d excluded as non-decodable images for the pure-Go decoder; this is a small human-annotated smoke evaluation, not the full 5000-image COCO val2017 benchmark.",
			d.StagedImages, d.Images, d.GTImages, d.CategoryName, d.EmptyGTImages, d.GTInstances, d.CategoryName, len(d.ExcludedImages)),
		fmt.Sprintf("Only COCO category %s (category_id=%d, iscrowd=0) is evaluated. Masks are limited to this category's polygon annotations; other categories, keypoints, official COCO AP/AR, OCR, referring, counting-point, VQA and matting are not covered.",
			d.CategoryName, d.CategoryID),
		"The pipeline runs detection via Engine.Detect, count_box via BuildPrompt+Generate because manifest capabilities.tasks does not yet declare count_box, and segmentation via Engine.Segment; count counts only valid normalized boxes, and malformed responses are preserved in invalid_boxes and contribute 0.",
		"GT masks come from human-annotated COCO polygon segmentations rasterized by the pure-Go scanline even-odd pixel-center convention documented in protocol.rasterization; this is a deterministic binary GT, not pycocotools' polygon rasterization, so mask boundary pixels can differ by at most a small boundary tolerance from COCO's Python tooling.",
		"Segmentation runs through the verified task API Engine.Segment with the manifest-declared CPU mask decoder (chunk size 8, 16 threads). Segmentation duration_ms includes both VLM generation and mask decoding and is not a pure generation latency benchmark.",
		"Detection/count metrics use optimal Hungarian box matching at IoU>=0.50 with PRF summed across images; mask metrics use instance-level optimal matching at IoU>=0.50 with binary threshold 0.50 and 2 px boundary tolerance and PRF summed across images (not official COCO AP/AR).",
		"No model artifact, manifest safety envelope or capability signature is changed; the report is bound to the existing frozen manifest SHA.",
		"Single host/GPU runtime only (Windows x64, NVIDIA RTX 4070 Ti, fp16 strict CUDA placement, CPU mask provider).",
	}
}

// Summarize computes all aggregate metrics from records. It is deterministic
// over record order so the CI checker can recompute identical values.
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
	var evaluated int
	var predInstances, gtInstances, tp, fp, fn, matched int
	var falseAlarmImages, missedGTImages int
	var sumIoU, sumDice, sumBoundaryF1, sumMAE float64
	for i := range records {
		rec := &records[i]
		if rec.Detection.Error != "" || rec.Count.Error != "" || rec.Segmentation.Error != "" {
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

		if rec.Segmentation.Error != "" {
			continue
		}
		evaluated++
		inst := &rec.MaskInstances
		predInstances += inst.PredInstances
		gtInstances += inst.GTInstances
		tp += inst.TP
		fp += inst.FP
		fn += inst.FN
		matched += len(inst.Matches)
		for _, mt := range inst.Matches {
			sumIoU += mt.Metrics.IoU
			sumDice += mt.Metrics.Dice
			sumBoundaryF1 += mt.Metrics.BoundaryF1
			sumMAE += mt.Metrics.MAE
		}
		if inst.GTInstances == 0 && inst.PredInstances > 0 {
			falseAlarmImages++
		}
		if inst.GTInstances > 0 && inst.PredInstances == 0 {
			missedGTImages++
		}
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
		PRFAggregation:   PRFAggregation,
	}
	s.Count = CountSummary{
		ExactImages: countExact,
		ExactRate:   ratio(countExact, len(records)),
		MAE:         mean(countAbsErr, len(records)),
		PredTotal:   countPred,
		GTTotal:     countGT,
	}
	for i, b := range buckets {
		s.CountByGT = append(s.CountByGT, b.summary(bucketNames[i]))
	}
	p, r, f1 := aggregatePRF(tp, fp, fn)
	meanMatched := func(sum float64, n int) float64 {
		if n == 0 {
			return 0
		}
		return sum / float64(n)
	}
	s.MaskDetection = MaskDetectionSummary{
		EvaluatedImages:  evaluated,
		PredInstances:    predInstances,
		GTInstances:      gtInstances,
		TP:               tp,
		FP:               fp,
		FN:               fn,
		Precision:        p,
		Recall:           r,
		F1:               f1,
		MatchedPairs:     matched,
		MeanIoU:          meanMatched(sumIoU, matched),
		MeanDice:         meanMatched(sumDice, matched),
		MeanBoundaryF1:   meanMatched(sumBoundaryF1, matched),
		MeanMAE:          meanMatched(sumMAE, matched),
		FalseAlarmImages: falseAlarmImages,
		FalseAlarmRate:   ratio(falseAlarmImages, emptyGTCount(records)),
		MissedGTImages:   missedGTImages,
		PRFAggregation:   MaskPRFAggregation,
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

func emptyGTCount(records []Record) int {
	n := 0
	for i := range records {
		if records[i].Segmentation.Error == "" && len(records[i].GTBoxes) == 0 {
			n++
		}
	}
	return n
}

func aggregatePRF(tp, fp, fn int) (precision, recall, f1 float64) {
	if tp+fp > 0 {
		precision = float64(tp) / float64(tp+fp)
	}
	if tp+fn > 0 {
		recall = float64(tp) / float64(tp+fn)
	}
	if precision+recall > 0 {
		f1 = 2 * precision * recall / (precision + recall)
	}
	return precision, recall, f1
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

// ValidateBasic performs schema-level invariants independent of record values.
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
	if r.Method != Method {
		return fmt.Errorf("method=%q want %q", r.Method, Method)
	}
	if err := eval.ValidateEnvelope(r.ReportEnvelope); err != nil {
		return err
	}
	d := &r.Dataset
	if d.Name != DatasetName {
		return fmt.Errorf("dataset name=%q want %q", d.Name, DatasetName)
	}
	if d.Source == "" || d.ImageDir == "" || d.AnnotationsPath == "" || d.SelectionRule != SelectionRule {
		return fmt.Errorf("dataset provenance selection/source fields mismatch")
	}
	if !isHex64(d.AnnotationsSHA256) {
		return fmt.Errorf("dataset annotations_sha256 invalid length %d", len(d.AnnotationsSHA256))
	}
	if d.CategoryID <= 0 || d.CategoryName == "" {
		return fmt.Errorf("dataset category=%d/%q invalid", d.CategoryID, d.CategoryName)
	}
	wantFilter := fmt.Sprintf("category_id=%d and iscrowd=0", d.CategoryID)
	if d.AnnotationFilter != wantFilter {
		return fmt.Errorf("dataset annotation_filter=%q want %q", d.AnnotationFilter, wantFilter)
	}
	if d.StagedImages != d.Images+len(d.ExcludedImages) {
		return fmt.Errorf("dataset staged_images=%d images=%d excluded=%d", d.StagedImages, d.Images, len(d.ExcludedImages))
	}
	if d.ExcludedImages == nil {
		return fmt.Errorf("dataset excluded_images must be [] not null")
	}
	for i, ex := range d.ExcludedImages {
		if ex.File == "" || len(ex.SHA256) != 64 || ex.Bytes <= 0 || ex.Reason == "" {
			return fmt.Errorf("dataset excluded_images[%d]=%+v invalid", i, ex)
		}
	}
	if d.Images != len(r.Records) {
		return fmt.Errorf("dataset images=%d records=%d", d.Images, len(r.Records))
	}
	if d.Images == 0 {
		return fmt.Errorf("dataset has zero images")
	}
	p := &r.Protocol
	tasks := Tasks()
	if len(p.Tasks) != len(tasks) {
		return fmt.Errorf("protocol tasks=%v want %v", p.Tasks, tasks)
	}
	for i := range tasks {
		if p.Tasks[i] != tasks[i] {
			return fmt.Errorf("protocol tasks=%v want %v", p.Tasks, tasks)
		}
	}
	if p.Query != d.CategoryName || p.MaxNewTokens != DefaultMaxNew || p.MaxWidth != DefaultMaxWidth ||
		p.JPEGQuality != DefaultJPEGQuality || p.Temperature != 0 || p.Seed != DefaultSeed ||
		p.BoxMatchIOU != BoxMatchIOU || p.MaskThreshold != MaskThreshold ||
		p.MaskBoundaryTolerance != MaskBoundaryTolerance || p.MaskMatchIOU != MaskMatchIOU ||
		p.MaskDecodeProvider != DefaultMaskProvider || p.MaskDecodeChunkSize != DefaultMaskChunkSize ||
		p.MaskDecodeThreads != DefaultMaskThreads || p.Rasterization != Rasterization ||
		p.Preprocess != PreprocessContract || p.PromptBuilder != PromptBuilder ||
		p.Matcher != MatcherContract || p.ResponseProtocol != "wevisone-native" {
		return fmt.Errorf("protocol mismatch: %+v", *p)
	}
	if len(r.Limitations) == 0 {
		return fmt.Errorf("limitations must be documented")
	}
	return nil
}

// ValidateFull validates schema, every record's internal metric consistency,
// dataset counts, limitations and the stored summary. It does not require zero
// errors; the CI checker additionally enforces Errors==0 on the frozen report.
func ValidateFull(r *Report) error {
	if err := ValidateBasic(r); err != nil {
		return err
	}
	if r.Summary.Images != len(r.Records) {
		return fmt.Errorf("summary images=%d records=%d", r.Summary.Images, len(r.Records))
	}
	excludedSeen := make(map[string]struct{}, len(r.Dataset.ExcludedImages))
	for i, ex := range r.Dataset.ExcludedImages {
		if !isHex64(ex.SHA256) {
			return fmt.Errorf("excluded image %d (%s) sha256=%q is not 64 lowercase hex", i, ex.File, ex.SHA256)
		}
		if _, dup := excludedSeen[ex.File]; dup {
			return fmt.Errorf("excluded image %d duplicate file %q", i, ex.File)
		}
		excludedSeen[ex.File] = struct{}{}
	}
	seen := make(map[string]struct{}, len(r.Records))
	for i := range r.Records {
		rec := &r.Records[i]
		if rec.Detection.Error != "" {
			return fmt.Errorf("record %d (%s): detection error: %s", i, rec.File, rec.Detection.Error)
		}
		if rec.Count.Error != "" {
			return fmt.Errorf("record %d (%s): count error: %s", i, rec.File, rec.Count.Error)
		}
		if rec.Segmentation.Error != "" {
			return fmt.Errorf("record %d (%s): segmentation error: %s", i, rec.File, rec.Segmentation.Error)
		}
		if err := ValidateRecord(rec); err != nil {
			return fmt.Errorf("record %d (%s): %w", i, rec.File, err)
		}
		if _, dup := seen[rec.File]; dup {
			return fmt.Errorf("record %d duplicate file %q", i, rec.File)
		}
		if _, excluded := excludedSeen[rec.File]; excluded {
			return fmt.Errorf("record %d file %q is both evaluated and excluded", i, rec.File)
		}
		seen[rec.File] = struct{}{}
	}
	counts := ComputeDatasetCounts(r.Records)
	d := &r.Dataset
	if d.GTImages != counts.GTImages || d.EmptyGTImages != counts.EmptyGTImages ||
		d.GTInstances != counts.GTInstances || d.MaxInstancesPerImage != counts.MaxInstancesPerImage ||
		d.GTMaskPixelsTotal != counts.GTMaskPixelsTotal {
		return fmt.Errorf("dataset counts recorded=%d/%d/%d/%d/%d recomputed=%d/%d/%d/%d/%d",
			d.GTImages, d.EmptyGTImages, d.GTInstances, d.MaxInstancesPerImage, d.GTMaskPixelsTotal,
			counts.GTImages, counts.EmptyGTImages, counts.GTInstances, counts.MaxInstancesPerImage, counts.GTMaskPixelsTotal)
	}
	wantLim := BuildLimitations(&r.Dataset)
	if len(r.Limitations) != len(wantLim) {
		return fmt.Errorf("limitations count=%d want %d", len(r.Limitations), len(wantLim))
	}
	for i := range wantLim {
		if r.Limitations[i] != wantLim[i] {
			return fmt.Errorf("limitations[%d] mismatch", i)
		}
	}
	_, diffs := RecomputeSummary(r)
	if len(diffs) > 0 {
		return fmt.Errorf("summary mismatch: %s", joinDiffs(diffs))
	}
	return nil
}

func joinDiffs(diffs []string) string {
	out := ""
	for i, d := range diffs {
		if i > 0 {
			out += "; "
		}
		out += d
	}
	return out
}

// ValidateRecord checks one successful pipeline record.
func ValidateRecord(rec *Record) error {
	if rec == nil {
		return fmt.Errorf("nil record")
	}
	if rec.File == "" {
		return fmt.Errorf("empty file")
	}
	if !isHex64(rec.ImageSHA256) {
		return fmt.Errorf("image_sha256=%q is not 64 lowercase hex", rec.ImageSHA256)
	}
	if rec.ImageBytes <= 0 || rec.SourceWidth <= 0 || rec.SourceHeight <= 0 {
		return fmt.Errorf("invalid image bytes/dimensions %d %dx%d", rec.ImageBytes, rec.SourceWidth, rec.SourceHeight)
	}
	wantW, wantH := eval.BenchTargetSize(rec.SourceWidth, rec.SourceHeight, DefaultMaxWidth)
	if rec.WorkWidth != wantW || rec.WorkHeight != wantH {
		return fmt.Errorf("work=%dx%d want bench target %dx%d for source %dx%d",
			rec.WorkWidth, rec.WorkHeight, wantW, wantH, rec.SourceWidth, rec.SourceHeight)
	}
	if rec.Resized != (rec.WorkWidth != rec.SourceWidth || rec.WorkHeight != rec.SourceHeight) {
		return fmt.Errorf("resized=%t inconsistent with source/work dimensions", rec.Resized)
	}
	if rec.WorkWidth*rec.WorkHeight > vlm.DefaultSafeMaxImagePixels {
		return fmt.Errorf("work pixels %d exceed runtime envelope %d", rec.WorkWidth*rec.WorkHeight, vlm.DefaultSafeMaxImagePixels)
	}
	if rec.PreprocessMS < 0 || !finite(rec.PreprocessMS) {
		return fmt.Errorf("invalid preprocess_ms=%v", rec.PreprocessMS)
	}
	if rec.GTBoxes == nil || rec.GTAnnotationIDs == nil || rec.GTMaskAreas == nil {
		return fmt.Errorf("gt_boxes/gt_annotation_ids/gt_mask_areas must be [] not null")
	}
	if len(rec.GTAnnotationIDs) != len(rec.GTBoxes) || len(rec.GTMaskAreas) != len(rec.GTBoxes) {
		return fmt.Errorf("gt lengths boxes=%d ids=%d areas=%d", len(rec.GTBoxes), len(rec.GTAnnotationIDs), len(rec.GTMaskAreas))
	}
	for i, b := range rec.GTBoxes {
		if !validSourceBox(b, rec.SourceWidth, rec.SourceHeight) {
			return fmt.Errorf("gt_boxes[%d]=%v invalid for %dx%d", i, b, rec.SourceWidth, rec.SourceHeight)
		}
		if rec.GTAnnotationIDs[i] <= 0 {
			return fmt.Errorf("gt_annotation_ids[%d]=%d must be >0", i, rec.GTAnnotationIDs[i])
		}
		if i > 0 && !gtOrderedBefore(rec.GTBoxes[i-1], rec.GTAnnotationIDs[i-1], b, rec.GTAnnotationIDs[i]) {
			return fmt.Errorf("gt instances are not sorted deterministically at index %d", i)
		}
		if rec.GTMaskAreas[i] < 0 || rec.GTMaskAreas[i] > rec.WorkWidth*rec.WorkHeight {
			return fmt.Errorf("gt_mask_areas[%d]=%d invalid for %dx%d", i, rec.GTMaskAreas[i], rec.WorkWidth, rec.WorkHeight)
		}
	}
	if err := validateRun(&rec.Detection, "detection", rec.SourceWidth, rec.SourceHeight, false); err != nil {
		return err
	}
	if err := validateRun(&rec.Count, "count", rec.SourceWidth, rec.SourceHeight, false); err != nil {
		return err
	}
	if err := validateRun(&rec.Segmentation, "segmentation", rec.SourceWidth, rec.SourceHeight, true); err != nil {
		return err
	}
	if rec.Segmentation.Masks != rec.Segmentation.Count {
		return fmt.Errorf("segmentation masks=%d count=%d (must pair all valid boxes)", rec.Segmentation.Masks, rec.Segmentation.Count)
	}
	if err := validateInstances(&rec.MaskInstances, rec); err != nil {
		return err
	}
	return nil
}

func validateRun(run *RunRecord, name string, w, h int, withMasks bool) error {
	if run.Error != "" {
		return fmt.Errorf("%s error present: %s", name, run.Error)
	}
	if run.Text == "" {
		return fmt.Errorf("%s text is empty", name)
	}
	if run.FinishReason == "" {
		return fmt.Errorf("%s finish_reason is empty", name)
	}
	if run.PromptTokens <= 0 || run.GeneratedTokens <= 0 || run.ImageTokens <= 0 {
		return fmt.Errorf("%s token usage invalid prompt=%d generated=%d image=%d", name, run.PromptTokens, run.GeneratedTokens, run.ImageTokens)
	}
	if run.DurationMS < 0 || !finite(run.DurationMS) {
		return fmt.Errorf("%s duration_ms=%v invalid", name, run.DurationMS)
	}
	if run.Boxes == nil {
		return fmt.Errorf("%s boxes must be [] not null", name)
	}
	if run.Count != len(run.Boxes) {
		return fmt.Errorf("%s count=%d boxes=%d", name, run.Count, len(run.Boxes))
	}
	if run.ParsedItems != run.Count+run.InvalidBoxes {
		return fmt.Errorf("%s parsed_items=%d count=%d invalid_boxes=%d", name, run.ParsedItems, run.Count, run.InvalidBoxes)
	}
	if run.InvalidBoxes < 0 || run.Masks < 0 {
		return fmt.Errorf("%s invalid_boxes=%d masks=%d", name, run.InvalidBoxes, run.Masks)
	}
	if !withMasks && run.Masks != 0 {
		return fmt.Errorf("%s masks=%d want 0", name, run.Masks)
	}
	for j, b := range run.Boxes {
		if !validSourceBox(b, w, h) {
			return fmt.Errorf("%s boxes[%d]=%v invalid for %dx%d", name, j, b, w, h)
		}
	}
	return nil
}

func validateInstances(inst *eval.MaskInstanceResult, rec *Record) error {
	w, h := rec.WorkWidth, rec.WorkHeight
	np, ng := inst.PredInstances, inst.GTInstances
	if np != rec.Segmentation.Masks {
		return fmt.Errorf("mask_instances pred_instances=%d masks=%d", np, rec.Segmentation.Masks)
	}
	if ng != len(rec.GTBoxes) || ng != len(rec.GTMaskAreas) {
		return fmt.Errorf("mask_instances gt_instances=%d gt_boxes=%d gt_mask_areas=%d", ng, len(rec.GTBoxes), len(rec.GTMaskAreas))
	}
	if inst.TP != inst.Matched || inst.TP != len(inst.Matches) {
		return fmt.Errorf("mask_instances tp=%d matched=%d matches=%d", inst.TP, inst.Matched, len(inst.Matches))
	}
	if inst.FP != inst.ExtraPred || inst.FP != len(inst.UnmatchedPreds) {
		return fmt.Errorf("mask_instances fp=%d extra_pred=%d unmatched_preds=%d", inst.FP, inst.ExtraPred, len(inst.UnmatchedPreds))
	}
	if inst.FN != inst.MissedGT || inst.FN != len(inst.UnmatchedGTs) {
		return fmt.Errorf("mask_instances fn=%d missed_gt=%d unmatched_gts=%d", inst.FN, inst.MissedGT, len(inst.UnmatchedGTs))
	}
	if np != inst.TP+inst.FP || ng != inst.TP+inst.FN {
		return fmt.Errorf("mask_instances pred/gt counts inconsistent np=%d ng=%d tp=%d fp=%d fn=%d", np, ng, inst.TP, inst.FP, inst.FN)
	}
	if inst.TP < 0 || inst.FP < 0 || inst.FN < 0 {
		return fmt.Errorf("mask_instances negative counts")
	}
	wantP, wantR, wantF1 := instancePRF(inst.TP, inst.FP, inst.FN)
	if floatsDiffer(inst.Precision, wantP) || floatsDiffer(inst.Recall, wantR) || floatsDiffer(inst.F1, wantF1) {
		return fmt.Errorf("mask_instances prf recorded=(%g,%g,%g) recomputed=(%g,%g,%g)",
			inst.Precision, inst.Recall, inst.F1, wantP, wantR, wantF1)
	}
	usedPred := make([]bool, np)
	usedGT := make([]bool, ng)
	prevPred, prevGT := -1, -1
	for i, mt := range inst.Matches {
		if mt.Pred < 0 || mt.Pred >= np || mt.GT < 0 || mt.GT >= ng {
			return fmt.Errorf("mask_instances matches[%d] index out of range pred=%d gt=%d", i, mt.Pred, mt.GT)
		}
		if usedPred[mt.Pred] || usedGT[mt.GT] {
			return fmt.Errorf("mask_instances matches[%d] duplicate pred=%d or gt=%d", i, mt.Pred, mt.GT)
		}
		if i > 0 && (mt.Pred < prevPred || (mt.Pred == prevPred && mt.GT <= prevGT)) {
			return fmt.Errorf("mask_instances matches not sorted by pred,gt at index %d", i)
		}
		prevPred, prevGT = mt.Pred, mt.GT
		usedPred[mt.Pred] = true
		usedGT[mt.GT] = true
		if err := validatePairMetrics(&mt.Metrics, rec.GTMaskAreas[mt.GT], w, h); err != nil {
			return fmt.Errorf("mask_instances matches[%d] (pred=%d,gt=%d): %w", i, mt.Pred, mt.GT, err)
		}
	}
	validateComplement := func(name string, indices []int, used []bool) error {
		if len(indices) == 0 {
			return nil
		}
		idx := 0
		for i, u := range used {
			if u {
				continue
			}
			if idx >= len(indices) {
				return fmt.Errorf("mask_instances %s missing index %d", name, i)
			}
			if indices[idx] != i {
				return fmt.Errorf("mask_instances %s[%d]=%d want %d (ascending complement)", name, idx, indices[idx], i)
			}
			idx++
		}
		if idx != len(indices) {
			return fmt.Errorf("mask_instances %s has %d entries, want %d", name, len(indices), idx)
		}
		return nil
	}
	if err := validateComplement("unmatched_preds", inst.UnmatchedPreds, usedPred); err != nil {
		return err
	}
	if err := validateComplement("unmatched_gts", inst.UnmatchedGTs, usedGT); err != nil {
		return err
	}
	var sumIoU, sumDice, sumBF1, sumMAE float64
	for _, mt := range inst.Matches {
		sumIoU += mt.Metrics.IoU
		sumDice += mt.Metrics.Dice
		sumBF1 += mt.Metrics.BoundaryF1
		sumMAE += mt.Metrics.MAE
	}
	meanMatched := func(sum float64) float64 {
		if len(inst.Matches) == 0 {
			return 0
		}
		return sum / float64(len(inst.Matches))
	}
	if floatsDiffer(inst.MeanIoU, meanMatched(sumIoU)) || floatsDiffer(inst.MeanDice, meanMatched(sumDice)) ||
		floatsDiffer(inst.MeanBoundaryF1, meanMatched(sumBF1)) || floatsDiffer(inst.MeanMAE, meanMatched(sumMAE)) {
		return fmt.Errorf("mask_instances means inconsistent with matches")
	}
	return nil
}

func validatePairMetrics(m *eval.MaskMetrics, gtMaskArea, w, h int) error {
	if m == nil {
		return fmt.Errorf("nil metrics")
	}
	if m.Width != w || m.Height != h || m.Pixels != w*h {
		return fmt.Errorf("dims=%dx%d pixels=%d want %dx%d pixels=%d", m.Width, m.Height, m.Pixels, w, h, w*h)
	}
	if m.Threshold != MaskThreshold || m.BoundaryTolerance != MaskBoundaryTolerance {
		return fmt.Errorf("threshold=%g tolerance=%d want %g/%d", m.Threshold, m.BoundaryTolerance, MaskThreshold, MaskBoundaryTolerance)
	}
	if m.TP < 0 || m.FP < 0 || m.FN < 0 || m.TN < 0 {
		return fmt.Errorf("negative confusion counts")
	}
	if m.TP+m.FP+m.FN+m.TN != m.Pixels {
		return fmt.Errorf("tp+fp+fn+tn=%d != pixels=%d", m.TP+m.FP+m.FN+m.TN, m.Pixels)
	}
	if m.PredArea != m.TP+m.FP {
		return fmt.Errorf("pred_area=%d != tp+fp=%d", m.PredArea, m.TP+m.FP)
	}
	if m.GTArea != m.TP+m.FN {
		return fmt.Errorf("gt_area=%d != tp+fn=%d", m.GTArea, m.TP+m.FN)
	}
	if m.GTArea != gtMaskArea {
		return fmt.Errorf("gt_area=%d != gt_mask_area=%d", m.GTArea, gtMaskArea)
	}
	wantP, wantR := 0.0, 0.0
	if m.PredArea > 0 {
		wantP = float64(m.TP) / float64(m.PredArea)
	} else if m.GTArea == 0 {
		wantP = 1
	}
	if m.GTArea > 0 {
		wantR = float64(m.TP) / float64(m.GTArea)
	} else if m.PredArea == 0 {
		wantR = 1
	}
	wantIoU, wantDice := 1.0, 1.0
	union := m.TP + m.FP + m.FN
	if union > 0 {
		wantIoU = float64(m.TP) / float64(union)
		denom := m.PredArea + m.GTArea
		wantDice = 0
		if denom > 0 {
			wantDice = 2 * float64(m.TP) / float64(denom)
		}
	}
	if floatsDiffer(m.Precision, wantP) || floatsDiffer(m.Recall, wantR) ||
		floatsDiffer(m.IoU, wantIoU) || floatsDiffer(m.Dice, wantDice) {
		return fmt.Errorf("prf/iou/dice inconsistent with confusion counts")
	}
	for name, v := range map[string]float64{
		"IoU": m.IoU, "Dice": m.Dice, "Precision": m.Precision, "Recall": m.Recall,
		"MAE": m.MAE, "BoundaryPrecision": m.BoundaryPrecision, "BoundaryRecall": m.BoundaryRecall,
		"BoundaryF1": m.BoundaryF1,
	} {
		if !finite(v) || v < 0 || v > 1 {
			return fmt.Errorf("%s=%g not finite in [0,1]", name, v)
		}
	}
	if m.IoU+1e-9 < MaskMatchIOU {
		return fmt.Errorf("matched pair IoU=%g below MatchThreshold=%g", m.IoU, MaskMatchIOU)
	}
	return nil
}

func instancePRF(tp, fp, fn int) (precision, recall, f1 float64) {
	if tp == 0 && fp == 0 && fn == 0 {
		return 1, 1, 1
	}
	if tp+fp > 0 {
		precision = float64(tp) / float64(tp+fp)
	}
	if tp+fn > 0 {
		recall = float64(tp) / float64(tp+fn)
	}
	if precision+recall > 0 {
		f1 = 2 * precision * recall / (precision + recall)
	}
	return precision, recall, f1
}

// RecomputeSummary returns the canonical summary for the records and reports
// any mismatch with the stored summary at 1e-9 tolerance per scalar.
func RecomputeSummary(r *Report) (Summary, []string) {
	want := Summarize(r.Records)
	var diffs []string
	if r.Summary.Images != want.Images {
		diffs = append(diffs, fmt.Sprintf("images recorded=%d recomputed=%d", r.Summary.Images, want.Images))
	}
	if r.Summary.Errors != want.Errors {
		diffs = append(diffs, fmt.Sprintf("errors recorded=%d recomputed=%d", r.Summary.Errors, want.Errors))
	}
	compareDetection(&diffs, r.Summary.Detection, want.Detection)
	compareCount(&diffs, r.Summary.Count, want.Count)
	if len(r.Summary.CountByGT) != len(want.CountByGT) {
		diffs = append(diffs, fmt.Sprintf("count buckets recorded=%d recomputed=%d", len(r.Summary.CountByGT), len(want.CountByGT)))
	} else {
		for i := range want.CountByGT {
			a, b := r.Summary.CountByGT[i], want.CountByGT[i]
			if a.Name != b.Name || a.Images != b.Images || a.Exact != b.Exact ||
				floatsDiffer(a.ExactRate, b.ExactRate) || floatsDiffer(a.MAE, b.MAE) {
				diffs = append(diffs, fmt.Sprintf("bucket %d recorded=%+v recomputed=%+v", i, a, b))
			}
		}
	}
	a, b := r.Summary.MaskDetection, want.MaskDetection
	if a.PRFAggregation != b.PRFAggregation {
		diffs = append(diffs, fmt.Sprintf("mask_detection.prf_aggregation recorded=%q recomputed=%q", a.PRFAggregation, b.PRFAggregation))
	}
	intPairs := []struct {
		name string
		a, b int
	}{
		{"evaluated_images", a.EvaluatedImages, b.EvaluatedImages},
		{"pred_instances", a.PredInstances, b.PredInstances},
		{"gt_instances", a.GTInstances, b.GTInstances},
		{"tp", a.TP, b.TP},
		{"fp", a.FP, b.FP},
		{"fn", a.FN, b.FN},
		{"matched_pairs", a.MatchedPairs, b.MatchedPairs},
		{"false_alarm_images", a.FalseAlarmImages, b.FalseAlarmImages},
		{"missed_gt_images", a.MissedGTImages, b.MissedGTImages},
	}
	for _, p := range intPairs {
		if p.a != p.b {
			diffs = append(diffs, fmt.Sprintf("mask_detection.%s recorded=%d recomputed=%d", p.name, p.a, p.b))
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
		{"mean_dice", a.MeanDice, b.MeanDice},
		{"mean_boundary_f1", a.MeanBoundaryF1, b.MeanBoundaryF1},
		{"mean_mae", a.MeanMAE, b.MeanMAE},
		{"false_alarm_rate", a.FalseAlarmRate, b.FalseAlarmRate},
	}
	for _, p := range floatPairs {
		if floatsDiffer(p.a, p.b) {
			diffs = append(diffs, fmt.Sprintf("mask_detection.%s recorded=%g recomputed=%g", p.name, p.a, p.b))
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
		if p.a != p.b {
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
	if a.ExactImages != b.ExactImages {
		*diffs = append(*diffs, fmt.Sprintf("count.exact_images recorded=%d recomputed=%d", a.ExactImages, b.ExactImages))
	}
	if a.PredTotal != b.PredTotal {
		*diffs = append(*diffs, fmt.Sprintf("count.pred_total recorded=%d recomputed=%d", a.PredTotal, b.PredTotal))
	}
	if a.GTTotal != b.GTTotal {
		*diffs = append(*diffs, fmt.Sprintf("count.gt_total recorded=%d recomputed=%d", a.GTTotal, b.GTTotal))
	}
	if floatsDiffer(a.ExactRate, b.ExactRate) {
		*diffs = append(*diffs, fmt.Sprintf("count.exact_rate recorded=%g recomputed=%g", a.ExactRate, b.ExactRate))
	}
	if floatsDiffer(a.MAE, b.MAE) {
		*diffs = append(*diffs, fmt.Sprintf("count.mae recorded=%g recomputed=%g", a.MAE, b.MAE))
	}
}

func validSourceBox(b [4]float64, w, h int) bool {
	for _, v := range b {
		if !finite(v) {
			return false
		}
	}
	if b[0] < 0 || b[1] < 0 || b[2] > float64(w) || b[3] > float64(h) || b[2] <= b[0] || b[3] <= b[1] {
		return false
	}
	return true
}

func gtOrderedBefore(a [4]float64, aid int64, b [4]float64, bid int64) bool {
	for k := 0; k < 4; k++ {
		if a[k] != b[k] {
			return a[k] < b[k]
		}
	}
	return aid < bid
}

func isHex64(s string) bool {
	if len(s) != 64 {
		return false
	}
	for _, r := range s {
		if (r < '0' || r > '9') && (r < 'a' || r > 'f') {
			return false
		}
	}
	return true
}

func finite(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0)
}

func floatsDiffer(a, b float64) bool {
	if math.IsNaN(a) || math.IsNaN(b) || math.IsInf(a, 0) || math.IsInf(b, 0) {
		return true
	}
	const tol = 1e-9
	return math.Abs(a-b) > tol
}
