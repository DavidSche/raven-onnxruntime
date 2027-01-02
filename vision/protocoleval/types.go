// Package protocoleval implements pure-Go task protocol metrics for the
// WeVisOne-VL response protocol described in doc/vlm_inference_design.md:
// <OBJ> presence/count accuracy, coordinate token matching, box IoU at 0.5 and
// 0.75, empty-prediction/false-alarm rates, small-object and dense-scene recall,
// count accuracy/MAE with target-count stratifications, and OCR text/CER/box
// metrics.
package protocoleval

// SchemaVersion is the JSON schema version emitted by tools/vlm_m62/protoeval.
const SchemaVersion = "m62-vlm-protocol-metrics-v1"

// Config controls protocol threshold semantics. Use DefaultConfig and override
// fields explicitly when a different evaluation protocol is required.
type Config struct {
	BoxIoUThresholds     []float64 `json:"box_iou_thresholds"`
	SmallObjectAreaRatio float64   `json:"small_object_area_ratio"`
	DenseGTThreshold     int       `json:"dense_gt_threshold"`
}

// DefaultConfig returns the design defaults: IoU 0.5/0.75, small objects at
// <=1% normalized image area, and dense scenes at more than 5 ground-truth
// targets.
func DefaultConfig() Config {
	return Config{
		BoxIoUThresholds:     []float64{0.5, 0.75},
		SmallObjectAreaRatio: 0.01,
		DenseGTThreshold:     5,
	}
}

// GTBox is a normalized xyxy ground-truth box in 0..1 image coordinates.
// Label and Text are optional metadata used by OCR grounding fixtures.
type GTBox struct {
	Box   [4]float64 `json:"box"`
	Label string     `json:"label,omitempty"`
	Text  string     `json:"text,omitempty"`
}

// Case is one evaluated task response against optional ground truth. GTCount
// is required and may be zero for no-target images. PredictedCount overrides
// the parsed item count when set (for example free-form count responses).
type Case struct {
	ID                  string  `json:"id"`
	Task                string  `json:"task"`
	ImageWidth          int     `json:"image_width"`
	ImageHeight         int     `json:"image_height"`
	Response            string  `json:"response"`
	GTCount             int     `json:"gt_count"`
	GTBoxes             []GTBox `json:"gt_boxes,omitempty"`
	GTText              string  `json:"gt_text,omitempty"`
	PredictedText       string  `json:"predicted_text,omitempty"`
	PredictedCount      *int    `json:"predicted_count,omitempty"`
	ExpectedOBJCount    *int    `json:"expected_obj_count,omitempty"`
	ExpectedCoordinates *[]int  `json:"expected_coordinates,omitempty"`
}

// BoxThresholdResult is the precision/recall/IoU summary at one IoU threshold.
type BoxThresholdResult struct {
	Threshold float64 `json:"threshold"`
	TP        int     `json:"tp"`
	FP        int     `json:"fp"`
	FN        int     `json:"fn"`
	Precision float64 `json:"precision"`
	Recall    float64 `json:"recall"`
	F1        float64 `json:"f1"`
	MeanIOU   float64 `json:"mean_iou"`
}

// RecallMetric is a recall measurement for a GT subset at one IoU threshold.
type RecallMetric struct {
	Threshold float64 `json:"threshold"`
	GT        int     `json:"gt"`
	Matched   int     `json:"matched"`
	Recall    float64 `json:"recall"`
}

// CountBucket holds count-metric results for one GT target-count stratum.
type CountBucket struct {
	Bucket              string               `json:"bucket"`
	Cases               int                  `json:"cases"`
	CountExactRate      float64              `json:"count_exact_rate"`
	CountMAE            float64              `json:"count_mae"`
	EmptyPredictionRate float64              `json:"empty_prediction_rate"`
	NoTargetFalseAlarms int                  `json:"no_target_false_alarms"`
	BoxMetrics          []BoxThresholdResult `json:"box_metrics"`
}

// OCRResult holds normalized text metrics for one OCR case.
type OCRResult struct {
	Exact        bool    `json:"exact"`
	CER          float64 `json:"cer"`
	EditDistance int     `json:"edit_distance"`
	GTLength     int     `json:"gt_length"`
	PredLength   int     `json:"pred_length"`
}

// CaseResult is the per-case protocol metric breakdown.
type CaseResult struct {
	ID                   string               `json:"id"`
	Task                 string               `json:"task"`
	SyntaxOK             bool                 `json:"syntax_ok"`
	ObjectCase           bool                 `json:"object_case"`
	GTCount              int                  `json:"gt_count"`
	PredCount            int                  `json:"pred_count"`
	EmptyPrediction      bool                 `json:"empty_prediction"`
	FalseAlarm           bool                 `json:"false_alarm"`
	CountAbsError        int                  `json:"count_abs_error"`
	ExpectedOBJCount     int                  `json:"expected_obj_count"`
	PredictedOBJCount    int                  `json:"predicted_obj_count"`
	OBJPresenceMatch     bool                 `json:"obj_presence_match"`
	OBJCountMatch        bool                 `json:"obj_count_match"`
	ExpectedCoordinates  []int                `json:"expected_coordinates"`
	PredictedCoordinates []int                `json:"predicted_coordinates"`
	CoordinateMatches    int                  `json:"coordinate_matches"`
	CoordinateTotal      int                  `json:"coordinate_total"`
	CoordinateMatchRate  float64              `json:"coordinate_match_rate"`
	BoxMetrics           []BoxThresholdResult `json:"box_metrics"`
	OCR                  *OCRResult           `json:"ocr,omitempty"`
}

// Summary aggregates all protocol metrics over the evaluated cases.
type Summary struct {
	Cases                    int                  `json:"cases"`
	TaskCounts               map[string]int       `json:"task_counts"`
	SyntaxOKRate             float64              `json:"syntax_ok_rate"`
	ObjectCases              int                  `json:"object_cases"`
	EmptyPredictionRate      float64              `json:"empty_prediction_rate"`
	NoTargetCases            int                  `json:"no_target_cases"`
	NoTargetFalseAlarms      int                  `json:"no_target_false_alarms"`
	NoTargetFalseAlarmRate   float64              `json:"no_target_false_alarm_rate"`
	OBJCases                 int                  `json:"obj_cases"`
	OBJPresenceAccuracy      float64              `json:"obj_presence_accuracy"`
	OBJCountExactRate        float64              `json:"obj_count_exact_rate"`
	OBJExpectedCases         int                  `json:"obj_expected_cases"`
	OBJExpectedPredictedRate float64              `json:"obj_expected_predicted_rate"`
	OBJNoExpectedCases       int                  `json:"obj_no_expected_cases"`
	OBJFalsePositiveRate     float64              `json:"obj_false_positive_rate"`
	CoordinateCases          int                  `json:"coordinate_cases"`
	CoordinateTokenMatches   int                  `json:"coordinate_token_matches"`
	CoordinateTokenTotal     int                  `json:"coordinate_token_total"`
	CoordinateTokenMatchRate float64              `json:"coordinate_token_match_rate"`
	CountCases               int                  `json:"count_cases"`
	CountExactRate           float64              `json:"count_exact_rate"`
	CountMAE                 float64              `json:"count_mae"`
	SmallObjectAreaRatio     float64              `json:"small_object_area_ratio"`
	DenseGTThreshold         int                  `json:"dense_gt_threshold"`
	SmallObjectRecall        []RecallMetric       `json:"small_object_recall"`
	DenseRecall              []RecallMetric       `json:"dense_recall"`
	BoxMetrics               []BoxThresholdResult `json:"box_metrics"`
	OCRCases                 int                  `json:"ocr_cases"`
	OCRExactRate             float64              `json:"ocr_exact_rate"`
	OCRMeanCER               float64              `json:"ocr_mean_cer"`
	OCRBoxMetrics            []BoxThresholdResult `json:"ocr_box_metrics"`
	CountBuckets             []CountBucket        `json:"count_buckets"`
}

// Result is the recomputable output of Evaluate.
type Result struct {
	Config  Config       `json:"config"`
	Summary Summary      `json:"summary"`
	Cases   []CaseResult `json:"cases"`
}
