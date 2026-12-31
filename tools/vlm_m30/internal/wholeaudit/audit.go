// Package wholeaudit defines the private m30-coco-whole-image-audit-v1 report
// schema and deterministic offline re-evaluation of the opt-in whole-image box
// guard over the frozen Phase 27 and Phase 29 COCO reports.
//
// The audit never runs the model. It replays the exact predicted boxes already
// frozen in the source reports, classifies boxes with wevisone.IsWholeImageBox,
// and recomputes detection/count metrics with and without the opt-in guard so
// the default-vs-reject policy trade-off on human-annotated empty and non-empty
// images is visible and reproducible.
package wholeaudit

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"reflect"

	"github.com/DavidSche/raven-onnxruntime/vision/vlm/eval"
	"github.com/DavidSche/raven-onnxruntime/vision/wevisone"
)

const (
	SchemaVersion = "m30-coco-whole-image-audit-v1"
	ToolName      = "tools/vlm_m30/wholeaudit"

	SourceM27Path     = "tools/vlm_m27/out/coco_person_val_staged96.json"
	SourceM29Path     = "tools/vlm_m29/out/coco_multicat_val_staged96.json"
	SourceM27SHA256   = "9101f4853e7176c54da1aae7e5fdafe21e73e1146bbb0e8816119e3baf3732eb"
	SourceM29SHA256   = "73f0cdf599c95f9630da54e4f9fcaa4851b05b611374d28f4dc8836ceb46572f"
	SourceM27Schema   = "m27-coco-person-val-v1"
	SourceM29Schema   = "m29-coco-multicat-val-v1"
	SourceM27Tool     = "tools/vlm_m27/cocoeval"
	SourceM29Tool     = "tools/vlm_m29/multicatval"
	FrozenManifestSHA = "671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188"

	BoxMatchIOU         = eval.IOUTh
	MethodOfflineReplay = "offline_replay_of_frozen_reports_no_model_rerun"

	guardPredicate = "normalized xyxy inside [0,1], every edge within edge_margin of the frame, and area coverage >= min_coverage"
)

// SourceReport is the minimal projection of the frozen Phase 27 / Phase 29
// reports needed to replay the guard. The embedded envelope decodes the flat
// vlm-eval-report-v1 fields shared by both source reports.
type SourceReport struct {
	eval.ReportEnvelope
	SchemaVersion string           `json:"schema_version"`
	Tool          string           `json:"tool"`
	GeneratedAt   string           `json:"generated_at"`
	Records       []Record         `json:"records"`
	Categories    []SourceCategory `json:"categories"`
}

// SourceCategory is one non-person category in the Phase 29 report.
type SourceCategory struct {
	CategoryID   int      `json:"category_id"`
	CategoryName string   `json:"category_name"`
	Records      []Record `json:"records"`
}

// Record is the per-image GT and task outputs needed for offline replay.
type Record struct {
	File         string       `json:"file"`
	SourceWidth  int          `json:"source_width"`
	SourceHeight int          `json:"source_height"`
	GTBoxes      [][4]float64 `json:"gt_boxes"`
	Detection    RunRecord    `json:"detection"`
	Count        RunRecord    `json:"count"`
}

// RunRecord projects one frozen task run.
type RunRecord struct {
	InvalidBoxes int          `json:"invalid_boxes"`
	Count        int          `json:"count"`
	Boxes        [][4]float64 `json:"boxes"`
	Error        string       `json:"error,omitempty"`
}

// Report embeds the vlm-eval-report-v1 envelope copied from the frozen source
// reports and adds the offline guard audit.
type Report struct {
	eval.ReportEnvelope
	SchemaVersion string          `json:"schema_version"`
	Tool          string          `json:"tool"`
	GeneratedAt   string          `json:"generated_at"`
	Method        string          `json:"method"`
	Sources       []Source        `json:"sources"`
	Guard         Guard           `json:"guard"`
	Categories    []CategoryAudit `json:"categories"`
	Limitations   []string        `json:"limitations"`
}

// Source pins one frozen input report by path, bytes hash and schema identity.
type Source struct {
	Path          string `json:"path"`
	SHA256        string `json:"sha256"`
	SchemaVersion string `json:"schema_version"`
	Tool          string `json:"tool"`
	GeneratedAt   string `json:"generated_at"`
}

// Guard records the exact opt-in predicate constants from vision/wevisone.
type Guard struct {
	MinCoverage float64 `json:"min_coverage"`
	EdgeMargin  float64 `json:"edge_margin"`
	Predicate   string  `json:"predicate"`
}

// CategoryAudit is one category's default vs opt-in guard re-evaluation.
type CategoryAudit struct {
	CategoryID            int        `json:"category_id"`
	CategoryName          string     `json:"category_name"`
	SourceReport          string     `json:"source_report"`
	Images                int        `json:"images"`
	GTImages              int        `json:"gt_images"`
	EmptyGTImages         int        `json:"empty_gt_images"`
	GTInstances           int        `json:"gt_instances"`
	MaxInstancesPerImage  int        `json:"max_instances_per_image"`
	WholeImageBoxes       []WholeBox `json:"whole_image_boxes"`
	Default               Metrics    `json:"default"`
	RejectWholeImageBoxes Metrics    `json:"reject_whole_image_boxes"`
	Delta                 Delta      `json:"delta"`
}

// WholeBox records one frozen prediction that satisfies IsWholeImageBox.
type WholeBox struct {
	File             string     `json:"file"`
	Task             string     `json:"task"`
	BoxPixels        [4]float64 `json:"box_pixels"`
	BoxNormalized    [4]float64 `json:"box_normalized"`
	Coverage         float64    `json:"coverage"`
	MaxEdgeInset     float64    `json:"max_edge_inset"`
	GTCount          int        `json:"gt_count"`
	RunCount         int        `json:"run_count"`
	FilteredRunCount int        `json:"filtered_run_count"`
	MaxGTIoU         float64    `json:"max_gt_iou"`
	MatchesGTAtIOU   bool       `json:"matches_gt_at_iou"`
}

// Metrics holds the recomputed detection/count summary under one policy.
type Metrics struct {
	Images          int              `json:"images"`
	Errors          int              `json:"errors"`
	GTImages        int              `json:"gt_images"`
	EmptyGTImages   int              `json:"empty_gt_images"`
	GTInstances     int              `json:"gt_instances"`
	Detection       DetectionSummary `json:"detection"`
	Count           CountSummary     `json:"count"`
	CountByGTBucket []CountBucket    `json:"count_by_gt_bucket"`
}

// DetectionSummary mirrors the frozen source report detection summary schema.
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

// CountSummary mirrors the frozen source report count summary schema.
type CountSummary struct {
	ExactImages int     `json:"exact_images"`
	ExactRate   float64 `json:"exact_rate"`
	MAE         float64 `json:"mae"`
	PredTotal   int     `json:"pred_total"`
	GTTotal     int     `json:"gt_total"`
}

// CountBucket mirrors one pre-declared GT-count stratum.
type CountBucket struct {
	Name      string  `json:"name"`
	Images    int     `json:"images"`
	Exact     int     `json:"exact"`
	ExactRate float64 `json:"exact_rate"`
	MAE       float64 `json:"mae"`
}

// Delta records reject_whole_image_boxes minus default for headline counters.
type Delta struct {
	DetectionPredictedBoxes int     `json:"detection_predicted_boxes"`
	DetectionTP             int     `json:"detection_tp"`
	DetectionFP             int     `json:"detection_fp"`
	DetectionFN             int     `json:"detection_fn"`
	DetectionF1             float64 `json:"detection_f1"`
	FalseAlarmImages        int     `json:"false_alarm_images"`
	MissedGTImages          int     `json:"missed_gt_images"`
	CountPredTotal          int     `json:"count_pred_total"`
	CountExactImages        int     `json:"count_exact_images"`
	CountExactRate          float64 `json:"count_exact_rate"`
	CountMAE                float64 `json:"count_mae"`
}

// LoadSourceReport reads a frozen source report without applying closed-schema
// decoding because source reports intentionally contain additional fields.
func LoadSourceReport(path string) (*SourceReport, []byte, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, nil, fmt.Errorf("read source report %s: %w", path, err)
	}
	var report SourceReport
	if err := json.Unmarshal(raw, &report); err != nil {
		return nil, raw, fmt.Errorf("decode source report %s: %w", path, err)
	}
	return &report, raw, nil
}

// ValidateSourceReport checks one frozen source report's identity and envelope.
func ValidateSourceReport(r *SourceReport, wantSchema, wantTool string) error {
	if r == nil {
		return fmt.Errorf("nil source report")
	}
	if r.SchemaVersion != wantSchema {
		return fmt.Errorf("source schema_version=%q want %q", r.SchemaVersion, wantSchema)
	}
	if r.Tool != wantTool {
		return fmt.Errorf("source tool=%q want %q", r.Tool, wantTool)
	}
	if err := eval.ValidateEnvelope(r.ReportEnvelope); err != nil {
		return fmt.Errorf("source envelope: %w", err)
	}
	if r.ManifestSHA256 != FrozenManifestSHA {
		return fmt.Errorf("source manifest_sha256=%s want %s", r.ManifestSHA256, FrozenManifestSHA)
	}
	if r.Model.GraphContractVersion != "3" {
		return fmt.Errorf("source graph_contract_version=%q want \"3\"", r.Model.GraphContractVersion)
	}
	if r.GeneratedAt == "" {
		return fmt.Errorf("source generated_at is empty")
	}
	return nil
}

// ValidateSourcePair checks that both frozen sources share the exact envelope
// and contain a non-empty record set.
func ValidateSourcePair(m27, m29 *SourceReport) error {
	if err := ValidateSourceReport(m27, SourceM27Schema, SourceM27Tool); err != nil {
		return fmt.Errorf("m27 source: %w", err)
	}
	if err := ValidateSourceReport(m29, SourceM29Schema, SourceM29Tool); err != nil {
		return fmt.Errorf("m29 source: %w", err)
	}
	if !reflect.DeepEqual(m27.ReportEnvelope, m29.ReportEnvelope) {
		return fmt.Errorf("source envelopes differ between m27 and m29")
	}
	if len(m27.Records) == 0 {
		return fmt.Errorf("m27 source has zero records")
	}
	if len(m29.Categories) == 0 {
		return fmt.Errorf("m29 source has zero categories")
	}
	return nil
}

// Build computes the complete deterministic audit report. generatedAt is
// supplied by the caller so CI/checker recomputation can reuse the stored value.
func Build(env eval.ReportEnvelope, m27, m29 *SourceReport, m27SHA, m29SHA, generatedAt string) *Report {
	if err := ValidateSourcePair(m27, m29); err != nil {
		return nil
	}
	r := &Report{
		ReportEnvelope: env,
		SchemaVersion:  SchemaVersion,
		Tool:           ToolName,
		GeneratedAt:    generatedAt,
		Method:         MethodOfflineReplay,
		Sources: []Source{
			{
				Path:          SourceM27Path,
				SHA256:        m27SHA,
				SchemaVersion: m27.SchemaVersion,
				Tool:          m27.Tool,
				GeneratedAt:   m27.GeneratedAt,
			},
			{
				Path:          SourceM29Path,
				SHA256:        m29SHA,
				SchemaVersion: m29.SchemaVersion,
				Tool:          m29.Tool,
				GeneratedAt:   m29.GeneratedAt,
			},
		},
		Guard: Guard{
			MinCoverage: wevisone.WholeImageBoxMinCoverage,
			EdgeMargin:  wevisone.WholeImageBoxEdgeMargin,
			Predicate:   guardPredicate,
		},
		Limitations: []string{
			"This is an offline replay of boxes already frozen in the Phase 27 and Phase 29 COCO reports; the model was not rerun and no new generation was performed.",
			"Only four categories from the locally staged 96-image COCO subset are covered (person plus car/bird/donut/book); this is a smoke dataset, not the full 5000-image COCO benchmark or official COCO AP.",
			"The guard removes whole-image boxes only after parsing; malformed responses, invalid boxes, truncation and syntax errors are unchanged.",
			"The source reports store source-pixel boxes derived from normalized model coordinates; the replay re-normalizes them by source dimensions before applying wevisone.IsWholeImageBox.",
			"Whole-image boxes can be true positives on objects that genuinely span most of the frame; the results show why RejectWholeImageBoxes remains opt-in rather than the default.",
		},
	}
	r.Categories = ComputeCategories(m27, m29)
	return r
}

// ComputeCategories recomputes all category audits from the two frozen sources.
func ComputeCategories(m27, m29 *SourceReport) []CategoryAudit {
	cats := make([]CategoryAudit, 0, 1+len(m29.Categories))
	cats = append(cats, auditCategory(1, "person", SourceM27Path, m27.Records))
	for i := range m29.Categories {
		c := &m29.Categories[i]
		cats = append(cats, auditCategory(c.CategoryID, c.CategoryName, SourceM29Path, c.Records))
	}
	return cats
}

func auditCategory(id int, name, source string, records []Record) CategoryAudit {
	def := Summarize(records, false)
	filt := Summarize(records, true)
	whole := collectWholeBoxes(records)
	gtImages, emptyImages, gtInstances, maxPerImage := countGT(records)
	cat := CategoryAudit{
		CategoryID:            id,
		CategoryName:          name,
		SourceReport:          source,
		Images:                len(records),
		GTImages:              gtImages,
		EmptyGTImages:         emptyImages,
		GTInstances:           gtInstances,
		MaxInstancesPerImage:  maxPerImage,
		WholeImageBoxes:       whole,
		Default:               def,
		RejectWholeImageBoxes: filt,
	}
	cat.Delta = Delta{
		DetectionPredictedBoxes: filt.Detection.PredictedBoxes - def.Detection.PredictedBoxes,
		DetectionTP:             filt.Detection.TP - def.Detection.TP,
		DetectionFP:             filt.Detection.FP - def.Detection.FP,
		DetectionFN:             filt.Detection.FN - def.Detection.FN,
		DetectionF1:             filt.Detection.F1 - def.Detection.F1,
		FalseAlarmImages:        filt.Detection.FalseAlarmImages - def.Detection.FalseAlarmImages,
		MissedGTImages:          filt.Detection.MissedGTImages - def.Detection.MissedGTImages,
		CountPredTotal:          filt.Count.PredTotal - def.Count.PredTotal,
		CountExactImages:        filt.Count.ExactImages - def.Count.ExactImages,
		CountExactRate:          filt.Count.ExactRate - def.Count.ExactRate,
		CountMAE:                filt.Count.MAE - def.Count.MAE,
	}
	return cat
}

func collectWholeBoxes(records []Record) []WholeBox {
	out := make([]WholeBox, 0)
	for i := range records {
		rec := &records[i]
		out = collectTaskWholeBoxes(out, rec, "detection", rec.Detection)
		out = collectTaskWholeBoxes(out, rec, "count_box", rec.Count)
	}
	return out
}

func collectTaskWholeBoxes(out []WholeBox, rec *Record, task string, run RunRecord) []WholeBox {
	filtered := filterBoxes(run.Boxes, rec.SourceWidth, rec.SourceHeight)
	for _, box := range run.Boxes {
		norm := normalizeBox(box, rec.SourceWidth, rec.SourceHeight)
		if !wevisone.IsWholeImageBox(norm) {
			continue
		}
		maxIOU := maxBoxIoU(box, rec.GTBoxes)
		out = append(out, WholeBox{
			File:             rec.File,
			Task:             task,
			BoxPixels:        box,
			BoxNormalized:    norm,
			Coverage:         (norm[2] - norm[0]) * (norm[3] - norm[1]),
			MaxEdgeInset:     math.Max(math.Max(norm[0], norm[1]), math.Max(1-norm[2], 1-norm[3])),
			GTCount:          len(rec.GTBoxes),
			RunCount:         len(run.Boxes),
			FilteredRunCount: len(filtered),
			MaxGTIoU:         maxIOU,
			MatchesGTAtIOU:   maxIOU >= BoxMatchIOU,
		})
	}
	return out
}

func normalizeBox(box [4]float64, w, h int) [4]float64 {
	return [4]float64{
		box[0] / float64(w),
		box[1] / float64(h),
		box[2] / float64(w),
		box[3] / float64(h),
	}
}

func filterBoxes(boxes [][4]float64, w, h int) [][4]float64 {
	if len(boxes) == 0 {
		return boxes
	}
	out := make([][4]float64, 0, len(boxes))
	for _, box := range boxes {
		if wevisone.IsWholeImageBox(normalizeBox(box, w, h)) {
			continue
		}
		out = append(out, box)
	}
	return out
}

func maxBoxIoU(box [4]float64, gts [][4]float64) float64 {
	best := 0.0
	for _, gt := range gts {
		if v := boxIoU(box, gt); v > best {
			best = v
		}
	}
	return best
}

func boxIoU(a, b [4]float64) float64 {
	ix1 := math.Max(a[0], b[0])
	iy1 := math.Max(a[1], b[1])
	ix2 := math.Min(a[2], b[2])
	iy2 := math.Min(a[3], b[3])
	iw := math.Max(0, ix2-ix1)
	ih := math.Max(0, iy2-iy1)
	inter := iw * ih
	ua := math.Max(0, a[2]-a[0])*math.Max(0, a[3]-a[1]) + math.Max(0, b[2]-b[0])*math.Max(0, b[3]-b[1]) - inter
	if ua <= 0 {
		return 0
	}
	return inter / ua
}

func countGT(records []Record) (gtImages, emptyGTImages, gtInstances, maxPerImage int) {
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

// Summarize recomputes detection/count metrics with rejectWhole=false (default
// frozen parsing) or true (opt-in whole-image guard).
func Summarize(records []Record, rejectWhole bool) Metrics {
	var m Metrics
	m.Images = len(records)
	var det runAccumulator
	countExact := 0
	countAbsErr := 0.0
	countPred := 0
	countGTTotal := 0
	var buckets [4]bucketAccumulator
	for i := range records {
		rec := &records[i]
		if rec.Detection.Error != "" || rec.Count.Error != "" {
			m.Errors++
		}
		gt := len(rec.GTBoxes)
		countGTTotal += gt
		if gt > 0 {
			m.GTImages++
		} else {
			m.EmptyGTImages++
		}
		detBoxes := rec.Detection.Boxes
		if rejectWhole {
			detBoxes = filterBoxes(detBoxes, rec.SourceWidth, rec.SourceHeight)
		}
		mr := eval.EvaluateImage(detBoxes, rec.GTBoxes, BoxMatchIOU)
		det.evaluated++
		det.predicted += len(detBoxes)
		det.invalid += rec.Detection.InvalidBoxes
		det.tp += mr.Optimal.TP
		det.fp += mr.Optimal.FP
		det.fn += mr.Optimal.FN
		det.matched += len(mr.OptimalPairs)
		det.iouSum += mr.OptMeanIoU * float64(len(mr.OptimalPairs))
		if gt == 0 && len(detBoxes) > 0 {
			det.falseAlarmImages++
		}
		if gt > 0 && len(detBoxes) == 0 {
			det.missedGTImages++
		}
		pred := rec.Count.Count
		if rejectWhole {
			pred = len(filterBoxes(rec.Count.Boxes, rec.SourceWidth, rec.SourceHeight))
		}
		countPred += pred
		if pred == gt {
			countExact++
		}
		countAbsErr += math.Abs(float64(pred - gt))
		buckets[bucketIndex(gt)].add(gt, pred)
	}
	m.GTInstances = countGTTotal
	m.Detection = DetectionSummary{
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
		FalseAlarmRate:   ratio(det.falseAlarmImages, m.EmptyGTImages),
		MissedGTImages:   det.missedGTImages,
		MatchedPairs:     det.matched,
		PRFAggregation:   "optimal_match_tp_fp_fn_summed_then_prf",
	}
	m.Count = CountSummary{
		ExactImages: countExact,
		ExactRate:   ratio(countExact, len(records)),
		MAE:         mean(countAbsErr, len(records)),
		PredTotal:   countPred,
		GTTotal:     countGTTotal,
	}
	m.CountByGTBucket = make([]CountBucket, 0, 4)
	for i, b := range buckets {
		m.CountByGTBucket = append(m.CountByGTBucket, b.summary(bucketNames[i]))
	}
	return m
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

// ValidateBasic checks report identity, envelope, source pins, guard constants,
// frozen category sequence and array non-null invariants without source files.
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
	if r.ManifestSHA256 != FrozenManifestSHA {
		return fmt.Errorf("manifest_sha256=%s want %s", r.ManifestSHA256, FrozenManifestSHA)
	}
	if r.Model.GraphContractVersion != "3" {
		return fmt.Errorf("model.graph_contract_version=%q want \"3\"", r.Model.GraphContractVersion)
	}
	if r.Method != MethodOfflineReplay {
		return fmt.Errorf("method=%q want %q", r.Method, MethodOfflineReplay)
	}
	if len(r.Sources) != 2 {
		return fmt.Errorf("sources=%d want 2", len(r.Sources))
	}
	type sourceWant struct {
		path, sha, schema, tool string
	}
	sourceWants := [2]sourceWant{
		{SourceM27Path, SourceM27SHA256, SourceM27Schema, SourceM27Tool},
		{SourceM29Path, SourceM29SHA256, SourceM29Schema, SourceM29Tool},
	}
	for i, want := range sourceWants {
		got := r.Sources[i]
		if got.Path != want.path || got.SHA256 != want.sha || got.SchemaVersion != want.schema || got.Tool != want.tool || got.GeneratedAt == "" {
			return fmt.Errorf("sources[%d]=%+v want path=%q sha=%s schema=%q tool=%q", i, got, want.path, want.sha, want.schema, want.tool)
		}
	}
	if r.Guard.MinCoverage != wevisone.WholeImageBoxMinCoverage || r.Guard.EdgeMargin != wevisone.WholeImageBoxEdgeMargin || r.Guard.Predicate != guardPredicate {
		return fmt.Errorf("guard=%+v does not match wevisone whole-image predicate constants", r.Guard)
	}
	type catWant struct {
		id     int
		name   string
		source string
	}
	catWants := []catWant{
		{1, "person", SourceM27Path},
		{3, "car", SourceM29Path},
		{16, "bird", SourceM29Path},
		{60, "donut", SourceM29Path},
		{84, "book", SourceM29Path},
	}
	if len(r.Categories) != len(catWants) {
		return fmt.Errorf("categories=%d want %d", len(r.Categories), len(catWants))
	}
	for i, want := range catWants {
		c := &r.Categories[i]
		if c.CategoryID != want.id || c.CategoryName != want.name || c.SourceReport != want.source {
			return fmt.Errorf("category %d=%d/%q/%q want %d/%q/%q", i, c.CategoryID, c.CategoryName, c.SourceReport, want.id, want.name, want.source)
		}
		if c.Images != c.Default.Images || c.Images != c.RejectWholeImageBoxes.Images || c.Images <= 0 {
			return fmt.Errorf("category %s images=%d default=%d filtered=%d", c.CategoryName, c.Images, c.Default.Images, c.RejectWholeImageBoxes.Images)
		}
		if c.GTImages+c.EmptyGTImages != c.Images || c.Default.GTInstances != c.GTInstances || c.RejectWholeImageBoxes.GTInstances != c.GTInstances {
			return fmt.Errorf("category %s GT counts inconsistent", c.CategoryName)
		}
		if len(c.WholeImageBoxes) == 0 && c.WholeImageBoxes == nil {
			return fmt.Errorf("category %s whole_image_boxes must be [] not null", c.CategoryName)
		}
		if len(c.Default.CountByGTBucket) != 4 || len(c.RejectWholeImageBoxes.CountByGTBucket) != 4 {
			return fmt.Errorf("category %s count buckets must have 4 strata", c.CategoryName)
		}
		wholeDet, wholeCount := 0, 0
		for j, wb := range c.WholeImageBoxes {
			switch wb.Task {
			case "detection":
				wholeDet++
			case "count_box":
				wholeCount++
			default:
				return fmt.Errorf("category %s whole_image_boxes[%d] unknown task %q", c.CategoryName, j, wb.Task)
			}
			if wb.File == "" || wb.RunCount <= 0 || wb.FilteredRunCount < 0 || wb.GTCount < 0 {
				return fmt.Errorf("category %s whole_image_boxes[%d]=%+v invalid", c.CategoryName, j, wb)
			}
		}
		if c.RejectWholeImageBoxes.Detection.PredictedBoxes != c.Default.Detection.PredictedBoxes-wholeDet {
			return fmt.Errorf("category %s filtered detection predicted_boxes=%d default=%d whole=%d", c.CategoryName, c.RejectWholeImageBoxes.Detection.PredictedBoxes, c.Default.Detection.PredictedBoxes, wholeDet)
		}
		if c.RejectWholeImageBoxes.Count.PredTotal != c.Default.Count.PredTotal-wholeCount {
			return fmt.Errorf("category %s filtered count pred_total=%d default=%d whole=%d", c.CategoryName, c.RejectWholeImageBoxes.Count.PredTotal, c.Default.Count.PredTotal, wholeCount)
		}
		if c.Default.Detection.InvalidBoxes != c.RejectWholeImageBoxes.Detection.InvalidBoxes {
			return fmt.Errorf("category %s invalid_boxes changed by guard", c.CategoryName)
		}
	}
	if len(r.Limitations) == 0 {
		return fmt.Errorf("limitations must be documented")
	}
	return nil
}

// CompareToSources validates the report against the exact frozen source bytes
// projections and recomputes every category for exact equality.
func CompareToSources(r *Report, m27, m29 *SourceReport) error {
	if err := ValidateBasic(r); err != nil {
		return err
	}
	if err := ValidateSourcePair(m27, m29); err != nil {
		return err
	}
	expected := Build(r.ReportEnvelope, m27, m29, r.Sources[0].SHA256, r.Sources[1].SHA256, r.GeneratedAt)
	if expected == nil {
		return fmt.Errorf("build expected report failed")
	}
	if !reflect.DeepEqual(expected, r) {
		return fmt.Errorf("report does not match deterministic recomputation from frozen sources")
	}
	return nil
}
