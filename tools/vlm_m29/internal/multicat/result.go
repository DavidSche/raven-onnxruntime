// Package multicat defines the stable m29-coco-multicat-val-v1 report schema
// and deterministic summary math shared by the Phase 29 multi-category COCO
// runner and the pure-Go CI checker.
package multicat

import (
	"fmt"
	"math"
	"strings"

	"github.com/DavidSche/raven-onnxruntime/vision/vlm"
	"github.com/DavidSche/raven-onnxruntime/vision/vlm/eval"
)

const (
	SchemaVersion          = "m29-coco-multicat-val-v1"
	ToolName               = "tools/vlm_m29/multicatval"
	DatasetName            = "coco_val2017_multicategory_subset"
	AnnotationFilter       = "category_id!=1 and iscrowd=0"
	SelectionRule          = "non-person COCO categories with >= 20 non-crowd instances across decodable staged images"
	MinCategoryInstances   = 20
	DefaultMaxWidth        = eval.DefaultPreprocessWidth
	DefaultJPEGQuality     = eval.PreprocessJPEGQuality
	DefaultMaxNew          = 300
	DefaultSeed            = 42
	BoxMatchIOU            = eval.IOUTh
	ResponseProtocol       = "wevisone-native"
	PRFAggregationContract = "optimal_match_tp_fp_fn_summed_then_prf"
)

// Report embeds the standard evaluation envelope fields flat at the top level.
type Report struct {
	eval.ReportEnvelope
	SchemaVersion string           `json:"schema_version"`
	Tool          string           `json:"tool"`
	GeneratedAt   string           `json:"generated_at"`
	Dataset       DatasetInfo      `json:"dataset"`
	Protocol      Protocol         `json:"protocol"`
	Categories    []CategoryResult `json:"categories"`
	Limitations   []string         `json:"limitations"`
}

// DatasetInfo records provenance for the shared staged COCO image subset.
type DatasetInfo struct {
	Name              string          `json:"name"`
	Source            string          `json:"source"`
	ImageDir          string          `json:"image_dir"`
	AnnotationsPath   string          `json:"annotations_path"`
	AnnotationsSHA256 string          `json:"annotations_sha256"`
	AnnotationFilter  string          `json:"annotation_filter"`
	SelectionRule     string          `json:"selection_rule"`
	MinInstances      int             `json:"min_instances"`
	StagedImages      int             `json:"staged_images"`
	Images            int             `json:"images"`
	ExcludedImages    []ExcludedImage `json:"excluded_images"`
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
	Queries          []string `json:"queries"`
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

// CategoryResult holds one COCO category's full per-image evaluation.
type CategoryResult struct {
	CategoryID           int      `json:"category_id"`
	CategoryName         string   `json:"category_name"`
	GTImages             int      `json:"gt_images"`
	EmptyGTImages        int      `json:"empty_gt_images"`
	GTInstances          int      `json:"gt_instances"`
	MaxInstancesPerImage int      `json:"max_instances_per_image"`
	Records              []Record `json:"records"`
	Summary              Summary  `json:"summary"`
}

// Record is one image's exact GT and both task outputs for a category.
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

// Summary is recomputed from a category's Records by Summarize and verified by
// the checker.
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
		if gt == 0 {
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
		PRFAggregation:   PRFAggregationContract,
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

// CountGT returns the per-image GT statistics recomputed from records.
func CountGT(records []Record) (gtImages, emptyGTImages, gtInstances, maxPerImage int) {
	for i := range records {
		gt := len(records[i].GTBoxes)
		gtInstances += gt
		if gt > 0 {
			gtImages++
			if gt > maxPerImage {
				maxPerImage = gt
			}
		} else {
			emptyGTImages++
		}
	}
	return gtImages, emptyGTImages, gtInstances, maxPerImage
}

// ValidateBasic performs schema-level invariants independent of per-record
// consistency and summary recomputation.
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
	d := &r.Dataset
	if d.Name != DatasetName {
		return fmt.Errorf("dataset name=%q want %q", d.Name, DatasetName)
	}
	if d.AnnotationFilter != AnnotationFilter {
		return fmt.Errorf("dataset annotation_filter=%q want %q", d.AnnotationFilter, AnnotationFilter)
	}
	if d.SelectionRule != SelectionRule || d.MinInstances != MinCategoryInstances {
		return fmt.Errorf("dataset selection=%q min=%d want %q/%d", d.SelectionRule, d.MinInstances, SelectionRule, MinCategoryInstances)
	}
	if !isHex64(d.AnnotationsSHA256) {
		return fmt.Errorf("dataset annotations_sha256=%q is not 64 lowercase hex", d.AnnotationsSHA256)
	}
	if d.StagedImages != d.Images+len(d.ExcludedImages) {
		return fmt.Errorf("dataset staged_images=%d images=%d excluded=%d", d.StagedImages, d.Images, len(d.ExcludedImages))
	}
	if d.ExcludedImages == nil {
		return fmt.Errorf("dataset excluded_images must be [] not null")
	}
	if d.Images == 0 {
		return fmt.Errorf("dataset has zero images")
	}
	for i, ex := range d.ExcludedImages {
		if strings.TrimSpace(ex.File) == "" || !isHex64(ex.SHA256) || ex.Bytes <= 0 || strings.TrimSpace(ex.Reason) == "" {
			return fmt.Errorf("dataset excluded_images[%d]=%+v invalid", i, ex)
		}
	}
	p := &r.Protocol
	if p.MaxWidth != DefaultMaxWidth || p.JPEGQuality != DefaultJPEGQuality ||
		p.MaxNewTokens != DefaultMaxNew || p.Temperature != 0 || p.Seed != DefaultSeed ||
		p.BoxMatchIOU != BoxMatchIOU || p.ResponseProtocol != ResponseProtocol {
		return fmt.Errorf("protocol mismatch: %+v", p)
	}
	if len(p.Tasks) != 2 || p.Tasks[0] != "detection" || p.Tasks[1] != "count_box" {
		return fmt.Errorf("protocol tasks=%v want [detection count_box]", p.Tasks)
	}
	if strings.TrimSpace(p.Preprocess) == "" || strings.TrimSpace(p.Matcher) == "" {
		return fmt.Errorf("protocol preprocess/matcher must be documented")
	}
	if len(r.Limitations) == 0 {
		return fmt.Errorf("limitations must be documented")
	}
	if len(r.Categories) == 0 {
		return fmt.Errorf("categories must not be empty")
	}
	if len(p.Queries) != len(r.Categories) {
		return fmt.Errorf("protocol queries=%d categories=%d", len(p.Queries), len(r.Categories))
	}
	seenID := make(map[int]struct{}, len(r.Categories))
	seenName := make(map[string]struct{}, len(r.Categories))
	prevID := 0
	for i := range r.Categories {
		c := &r.Categories[i]
		if c.CategoryID <= 0 || c.CategoryID == 1 {
			return fmt.Errorf("category %d id=%d must be a non-person COCO category id", i, c.CategoryID)
		}
		if strings.TrimSpace(c.CategoryName) == "" {
			return fmt.Errorf("category %d empty name", i)
		}
		if c.CategoryID <= prevID {
			return fmt.Errorf("category %d id=%d not strictly ascending after %d", i, c.CategoryID, prevID)
		}
		prevID = c.CategoryID
		if _, dup := seenID[c.CategoryID]; dup {
			return fmt.Errorf("category %d duplicate id=%d", i, c.CategoryID)
		}
		if _, dup := seenName[c.CategoryName]; dup {
			return fmt.Errorf("category %d duplicate name=%q", i, c.CategoryName)
		}
		seenID[c.CategoryID] = struct{}{}
		seenName[c.CategoryName] = struct{}{}
		if p.Queries[i] != c.CategoryName {
			return fmt.Errorf("protocol queries[%d]=%q != category name %q", i, p.Queries[i], c.CategoryName)
		}
		if c.GTInstances < MinCategoryInstances {
			return fmt.Errorf("category %d (%s) gt_instances=%d below selection threshold %d", i, c.CategoryName, c.GTInstances, MinCategoryInstances)
		}
		if c.Records == nil {
			return fmt.Errorf("category %d records must be [] not null", i)
		}
		if len(c.Records) != d.Images {
			return fmt.Errorf("category %d records=%d dataset images=%d", i, len(c.Records), d.Images)
		}
		if c.GTImages+c.EmptyGTImages != len(c.Records) {
			return fmt.Errorf("category %d gt_images=%d empty_gt_images=%d records=%d", i, c.GTImages, c.EmptyGTImages, len(c.Records))
		}
	}
	return nil
}

// ValidateCategory verifies one category's record consistency, dataset counts
// and summary recomputation.
func ValidateCategory(c *CategoryResult) error {
	if c == nil {
		return fmt.Errorf("nil category")
	}
	seen := make(map[string]struct{}, len(c.Records))
	prevFile := ""
	for i := range c.Records {
		rec := &c.Records[i]
		if err := validateRecord(rec); err != nil {
			return fmt.Errorf("record %d (%s): %w", i, rec.File, err)
		}
		if i > 0 && rec.File <= prevFile {
			return fmt.Errorf("record %d file %q not strictly ascending after %q", i, rec.File, prevFile)
		}
		prevFile = rec.File
		if _, dup := seen[rec.File]; dup {
			return fmt.Errorf("record %d duplicate file %q", i, rec.File)
		}
		seen[rec.File] = struct{}{}
	}
	gtImages, emptyImages, gtInstances, maxPerImage := CountGT(c.Records)
	if c.GTImages != gtImages || c.EmptyGTImages != emptyImages || c.GTInstances != gtInstances || c.MaxInstancesPerImage != maxPerImage {
		return fmt.Errorf("category counts recorded=%d/%d/%d/%d recomputed=%d/%d/%d/%d",
			c.GTImages, c.EmptyGTImages, c.GTInstances, c.MaxInstancesPerImage,
			gtImages, emptyImages, gtInstances, maxPerImage)
	}
	if c.GTInstances < MinCategoryInstances {
		return fmt.Errorf("gt_instances=%d below selection threshold %d", c.GTInstances, MinCategoryInstances)
	}
	_, diffs := RecomputeSummary(c.Records, c.Summary)
	if len(diffs) > 0 {
		return fmt.Errorf("summary mismatch: %s", strings.Join(diffs, "; "))
	}
	if c.Summary.Errors != 0 {
		return fmt.Errorf("category has %d errors", c.Summary.Errors)
	}
	if c.Summary.Detection.EvaluatedImages != len(c.Records) {
		return fmt.Errorf("evaluated_images=%d records=%d", c.Summary.Detection.EvaluatedImages, len(c.Records))
	}
	return nil
}

// ValidateFull runs ValidateBasic plus every category check and cross-category
// dataset invariants (same sorted evaluated image list and disjoint exclusions).
func ValidateFull(r *Report) error {
	if err := ValidateBasic(r); err != nil {
		return err
	}
	excluded := make(map[string]struct{}, len(r.Dataset.ExcludedImages))
	for i, ex := range r.Dataset.ExcludedImages {
		if _, dup := excluded[ex.File]; dup {
			return fmt.Errorf("excluded image %d duplicate file %q", i, ex.File)
		}
		excluded[ex.File] = struct{}{}
	}
	var firstFiles []string
	for ci := range r.Categories {
		c := &r.Categories[ci]
		if err := ValidateCategory(c); err != nil {
			return fmt.Errorf("category %d (%s): %w", ci, c.CategoryName, err)
		}
		if ci == 0 {
			firstFiles = make([]string, len(c.Records))
			for i := range c.Records {
				firstFiles[i] = c.Records[i].File
			}
		} else {
			if len(c.Records) != len(firstFiles) {
				return fmt.Errorf("category %d records=%d != first category %d", ci, len(c.Records), len(firstFiles))
			}
			for i := range c.Records {
				if c.Records[i].File != firstFiles[i] {
					return fmt.Errorf("category %d record %d file %q != first category %q", ci, i, c.Records[i].File, firstFiles[i])
				}
			}
		}
		for i := range c.Records {
			if _, isExcluded := excluded[c.Records[i].File]; isExcluded {
				return fmt.Errorf("category %d record %d file %q is both evaluated and excluded", ci, i, c.Records[i].File)
			}
		}
	}
	return nil
}

func validateRecord(rec *Record) error {
	if strings.TrimSpace(rec.File) == "" {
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
		return fmt.Errorf("work=%dx%d want bench target %dx%d for source %dx%d", rec.WorkWidth, rec.WorkHeight, wantW, wantH, rec.SourceWidth, rec.SourceHeight)
	}
	if rec.Resized != (rec.WorkWidth != rec.SourceWidth || rec.WorkHeight != rec.SourceHeight) {
		return fmt.Errorf("resized=%t inconsistent with source/work dimensions", rec.Resized)
	}
	if rec.WorkWidth*rec.WorkHeight > vlm.DefaultSafeMaxImagePixels {
		return fmt.Errorf("work pixels %d exceed runtime envelope %d", rec.WorkWidth*rec.WorkHeight, vlm.DefaultSafeMaxImagePixels)
	}
	if rec.PreprocessMS <= 0 || !finite(rec.PreprocessMS) {
		return fmt.Errorf("invalid preprocess_ms=%v", rec.PreprocessMS)
	}
	if rec.GTBoxes == nil {
		return fmt.Errorf("gt_boxes must be [] not null")
	}
	for j, b := range rec.GTBoxes {
		if !validSourceBox(b, rec.SourceWidth, rec.SourceHeight) {
			return fmt.Errorf("gt_boxes[%d]=%v invalid for %dx%d", j, b, rec.SourceWidth, rec.SourceHeight)
		}
		if j > 0 && boxLess(b, rec.GTBoxes[j-1]) {
			return fmt.Errorf("gt_boxes not sorted ascending at %d: %v < %v", j, b, rec.GTBoxes[j-1])
		}
	}
	if err := validateRun("detection", &rec.Detection, rec.SourceWidth, rec.SourceHeight); err != nil {
		return err
	}
	if err := validateRun("count", &rec.Count, rec.SourceWidth, rec.SourceHeight); err != nil {
		return err
	}
	if rec.Detection.Error != "" || rec.Count.Error != "" {
		return fmt.Errorf("run error present")
	}
	return nil
}

func validateRun(name string, run *RunRecord, w, h int) error {
	if run.Text == "" {
		return fmt.Errorf("%s text is empty", name)
	}
	if run.FinishReason == "" {
		return fmt.Errorf("%s finish_reason is empty", name)
	}
	if run.PromptTokens <= 0 || run.GeneratedTokens <= 0 || run.ImageTokens <= 0 {
		return fmt.Errorf("%s token usage invalid prompt=%d generated=%d image=%d", name, run.PromptTokens, run.GeneratedTokens, run.ImageTokens)
	}
	if run.DurationMS <= 0 || !finite(run.DurationMS) {
		return fmt.Errorf("%s duration_ms=%v invalid (must be measured > 0)", name, run.DurationMS)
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
	if run.InvalidBoxes < 0 {
		return fmt.Errorf("%s invalid_boxes=%d", name, run.InvalidBoxes)
	}
	for j, b := range run.Boxes {
		if !validSourceBox(b, w, h) {
			return fmt.Errorf("%s boxes[%d]=%v invalid for %dx%d", name, j, b, w, h)
		}
	}
	return nil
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

// boxLess is a strict lexicographic order matching the runner sort.
func boxLess(a, b [4]float64) bool {
	for k := 0; k < 4; k++ {
		if a[k] != b[k] {
			return a[k] < b[k]
		}
	}
	return false
}

// RecomputeSummary returns the canonical summary for records and reports any
// mismatch with the stored summary at 1e-9 tolerance per scalar.
func RecomputeSummary(records []Record, stored Summary) (Summary, []string) {
	want := Summarize(records)
	var diffs []string
	if intsDiffer(want.Images, stored.Images) {
		diffs = append(diffs, fmt.Sprintf("images recorded=%d recomputed=%d", stored.Images, want.Images))
	}
	if intsDiffer(want.Errors, stored.Errors) {
		diffs = append(diffs, fmt.Sprintf("errors recorded=%d recomputed=%d", stored.Errors, want.Errors))
	}
	compareDetection(&diffs, stored.Detection, want.Detection)
	compareCount(&diffs, stored.Count, want.Count)
	if len(stored.CountByGTBucket) != len(want.CountByGTBucket) {
		diffs = append(diffs, fmt.Sprintf("count buckets recorded=%d recomputed=%d", len(stored.CountByGTBucket), len(want.CountByGTBucket)))
	} else {
		for i := range want.CountByGTBucket {
			a, b := stored.CountByGTBucket[i], want.CountByGTBucket[i]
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
