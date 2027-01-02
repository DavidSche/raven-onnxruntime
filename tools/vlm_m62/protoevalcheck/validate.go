package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"time"

	"github.com/DavidSche/raven-onnxruntime/vision/protocoleval"
)

type fixtureFile struct {
	SchemaVersion string              `json:"schema_version"`
	Cases         []protocoleval.Case `json:"cases"`
}

type reportFile struct {
	SchemaVersion string `json:"schema_version"`
	Tool          string `json:"tool"`
	GeneratedAt   string `json:"generated_at"`
	Fixture       string `json:"fixture"`
	FixtureSHA256 string `json:"fixture_sha256"`
	protocoleval.Result
}

type validationStats struct {
	Cases                    int
	Tasks                    int
	SyntaxOKRate             float64
	OBJPresenceAccuracy      float64
	CoordinateTokenMatchRate float64
	CountMAE                 float64
	OCRMeanCER               float64
	BoxTP05                  int
	BoxFP05                  int
	BoxFN05                  int
}

func validateRepo(repoRoot string) (validationStats, error) {
	var stats validationStats
	fixtureRaw, _, err := readFrozenFile(repoRoot, fixtureRelPath, frozenFixtureBytes, frozenFixtureSHA256)
	if err != nil {
		return stats, err
	}
	reportRaw, _, err := readFrozenFile(repoRoot, reportRelPath, frozenReportBytes, frozenReportSHA256)
	if err != nil {
		return stats, err
	}
	return validateEvidence(fixtureRaw, reportRaw)
}

func readFrozenFile(repoRoot, rel string, wantBytes int64, wantSHA string) ([]byte, string, error) {
	path := filepath.Join(repoRoot, filepath.FromSlash(rel))
	info, err := os.Stat(path)
	if err != nil {
		return nil, "", fmt.Errorf("stat frozen file %s: %w", rel, err)
	}
	if info.Size() > maxFrozenFileBytes {
		return nil, "", fmt.Errorf("frozen file %s size %d exceeds limit %d", rel, info.Size(), maxFrozenFileBytes)
	}
	if info.Size() != wantBytes {
		return nil, "", fmt.Errorf("frozen file %s size=%d want=%d", rel, info.Size(), wantBytes)
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, "", fmt.Errorf("read frozen file %s: %w", rel, err)
	}
	got := sha256Hex(raw)
	if int64(len(raw)) != wantBytes {
		return nil, "", fmt.Errorf("frozen file %s bytes=%d want=%d", rel, len(raw), wantBytes)
	}
	if got != wantSHA {
		return nil, "", fmt.Errorf("frozen file %s sha256=%s want=%s", rel, got, wantSHA)
	}
	return raw, got, nil
}

func validateEvidence(fixtureRaw, reportRaw []byte) (validationStats, error) {
	var stats validationStats
	fx, err := decodeFixture(fixtureRaw)
	if err != nil {
		return stats, fmt.Errorf("fixture: %w", err)
	}
	rep, err := decodeReport(reportRaw)
	if err != nil {
		return stats, fmt.Errorf("report: %w", err)
	}
	if rep.SchemaVersion != expectedSchema {
		return stats, fmt.Errorf("report schema_version=%q want %q", rep.SchemaVersion, expectedSchema)
	}
	if rep.Tool != expectedTool {
		return stats, fmt.Errorf("report tool=%q want %q", rep.Tool, expectedTool)
	}
	if rep.Fixture != fixtureRelPath {
		return stats, fmt.Errorf("report fixture=%q want %q", rep.Fixture, fixtureRelPath)
	}
	fixtureSHA := sha256Hex(fixtureRaw)
	if rep.FixtureSHA256 != fixtureSHA {
		return stats, fmt.Errorf("report fixture_sha256=%s does not match fixture file sha256=%s", rep.FixtureSHA256, fixtureSHA)
	}
	if _, err := time.Parse(time.RFC3339, rep.GeneratedAt); err != nil {
		return stats, fmt.Errorf("report generated_at %q is not RFC3339: %w", rep.GeneratedAt, err)
	}
	result, err := protocoleval.Evaluate(fx.Cases, protocoleval.DefaultConfig())
	if err != nil {
		return stats, fmt.Errorf("recompute protocol metrics: %w", err)
	}
	if !reflect.DeepEqual(rep.Config, result.Config) {
		return stats, errors.New("report config does not match recomputed default protocol config")
	}
	if !reflect.DeepEqual(rep.Summary, result.Summary) {
		return stats, errors.New("report summary does not match recomputed protocol metrics")
	}
	if !reflect.DeepEqual(rep.Cases, result.Cases) {
		return stats, errors.New("report cases do not match recomputed protocol metrics")
	}
	if err := validateShape(result); err != nil {
		return stats, err
	}
	first := result.Summary.BoxMetrics[0]
	stats = validationStats{
		Cases:                    result.Summary.Cases,
		Tasks:                    len(result.Summary.TaskCounts),
		SyntaxOKRate:             result.Summary.SyntaxOKRate,
		OBJPresenceAccuracy:      result.Summary.OBJPresenceAccuracy,
		CoordinateTokenMatchRate: result.Summary.CoordinateTokenMatchRate,
		CountMAE:                 result.Summary.CountMAE,
		OCRMeanCER:               result.Summary.OCRMeanCER,
		BoxTP05:                  first.TP,
		BoxFP05:                  first.FP,
		BoxFN05:                  first.FN,
	}
	return stats, nil
}

func decodeFixture(raw []byte) (fixtureFile, error) {
	var fx fixtureFile
	if err := decodeStrict(raw, &fx); err != nil {
		return fx, err
	}
	if fx.SchemaVersion != fixtureSchema {
		return fx, fmt.Errorf("schema_version=%q want %q", fx.SchemaVersion, fixtureSchema)
	}
	if len(fx.Cases) == 0 {
		return fx, errors.New("cases is empty")
	}
	return fx, nil
}

func decodeReport(raw []byte) (reportFile, error) {
	var rep reportFile
	if err := decodeStrict(raw, &rep); err != nil {
		return rep, err
	}
	return rep, nil
}

func decodeStrict(raw []byte, dst any) error {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(dst); err != nil {
		return err
	}
	if err := dec.Decode(&struct{}{}); !errors.Is(err, io.EOF) {
		return errors.New("trailing data after JSON object")
	}
	return nil
}

func validateShape(result *protocoleval.Result) error {
	cfg := result.Config
	if !reflect.DeepEqual(cfg, protocoleval.DefaultConfig()) {
		return errors.New("recomputed config is not DefaultConfig")
	}
	if len(cfg.BoxIoUThresholds) != 2 || cfg.BoxIoUThresholds[0] != 0.5 || cfg.BoxIoUThresholds[1] != 0.75 {
		return fmt.Errorf("box_iou_thresholds=%v want [0.5 0.75]", cfg.BoxIoUThresholds)
	}
	if cfg.SmallObjectAreaRatio != 0.01 || cfg.DenseGTThreshold != 5 {
		return fmt.Errorf("protocol config small=%v dense=%d want 0.01/5", cfg.SmallObjectAreaRatio, cfg.DenseGTThreshold)
	}
	s := result.Summary
	if s.Cases != expectedCaseCount || len(result.Cases) != expectedCaseCount {
		return fmt.Errorf("cases=%d results=%d want %d", s.Cases, len(result.Cases), expectedCaseCount)
	}
	taskSum := 0
	for task, n := range s.TaskCounts {
		if task == "" || n <= 0 {
			return fmt.Errorf("invalid task_counts entry %q=%d", task, n)
		}
		taskSum += n
	}
	if taskSum != s.Cases {
		return fmt.Errorf("task_counts sum=%d want cases=%d", taskSum, s.Cases)
	}
	if s.ObjectCases <= 0 || s.CountCases <= 0 || s.NoTargetCases <= 0 || s.OBJExpectedCases <= 0 || s.OBJNoExpectedCases <= 0 {
		return errors.New("fixture does not exercise object/no-target/OBJ strata")
	}
	if s.CoordinateTokenTotal <= 0 || s.OCRCases <= 0 {
		return errors.New("fixture does not exercise coordinate or OCR metrics")
	}
	if err := checkRates(s); err != nil {
		return err
	}
	if err := checkBoxMetrics("summary.box_metrics", s.BoxMetrics, cfg.BoxIoUThresholds); err != nil {
		return err
	}
	if err := checkBoxMetrics("summary.ocr_box_metrics", s.OCRBoxMetrics, cfg.BoxIoUThresholds); err != nil {
		return err
	}
	if err := checkRecall("summary.small_object_recall", s.SmallObjectRecall, cfg.BoxIoUThresholds); err != nil {
		return err
	}
	if err := checkRecall("summary.dense_recall", s.DenseRecall, cfg.BoxIoUThresholds); err != nil {
		return err
	}
	if s.SmallObjectRecall[0].GT <= 0 || s.DenseRecall[0].GT <= 0 {
		return errors.New("fixture does not exercise small-object or dense-scene recall")
	}
	if len(s.CountBuckets) != 4 {
		return fmt.Errorf("count_buckets=%d want 4", len(s.CountBuckets))
	}
	labels := []string{"0", "1", "2-5", ">5"}
	bucketCases := 0
	for i, bucket := range s.CountBuckets {
		if bucket.Bucket != labels[i] {
			return fmt.Errorf("count_buckets[%d]=%q want %q", i, bucket.Bucket, labels[i])
		}
		if bucket.Cases < 0 || bucket.NoTargetFalseAlarms < 0 {
			return fmt.Errorf("count_buckets[%d] has negative count", i)
		}
		for _, v := range []float64{bucket.CountExactRate, bucket.CountMAE, bucket.EmptyPredictionRate} {
			if err := finiteNonNegative(v); err != nil {
				return fmt.Errorf("count_buckets[%d]: %w", i, err)
			}
		}
		if bucket.CountExactRate > 1 || bucket.EmptyPredictionRate > 1 {
			return fmt.Errorf("count_buckets[%d] rate exceeds 1", i)
		}
		if err := checkBoxMetrics(fmt.Sprintf("count_buckets[%d].box_metrics", i), bucket.BoxMetrics, cfg.BoxIoUThresholds); err != nil {
			return err
		}
		bucketCases += bucket.Cases
	}
	if bucketCases != s.ObjectCases {
		return fmt.Errorf("count bucket cases sum=%d want object_cases=%d", bucketCases, s.ObjectCases)
	}
	if s.CountBuckets[0].NoTargetFalseAlarms != s.NoTargetFalseAlarms {
		return fmt.Errorf("bucket0 false alarms=%d want no_target_false_alarms=%d", s.CountBuckets[0].NoTargetFalseAlarms, s.NoTargetFalseAlarms)
	}
	if err := validateCaseResults(result.Cases, cfg.BoxIoUThresholds); err != nil {
		return err
	}
	return nil
}

func checkRates(s protocoleval.Summary) error {
	rates := map[string]float64{
		"syntax_ok_rate":              s.SyntaxOKRate,
		"empty_prediction_rate":       s.EmptyPredictionRate,
		"no_target_false_alarm_rate":  s.NoTargetFalseAlarmRate,
		"obj_presence_accuracy":       s.OBJPresenceAccuracy,
		"obj_count_exact_rate":        s.OBJCountExactRate,
		"obj_expected_predicted_rate": s.OBJExpectedPredictedRate,
		"obj_false_positive_rate":     s.OBJFalsePositiveRate,
		"coordinate_token_match_rate": s.CoordinateTokenMatchRate,
		"count_exact_rate":            s.CountExactRate,
		"ocr_exact_rate":              s.OCRExactRate,
	}
	for name, v := range rates {
		if err := finiteRate(v); err != nil {
			return fmt.Errorf("summary.%s: %w", name, err)
		}
	}
	if err := finiteNonNegative(s.CountMAE); err != nil {
		return fmt.Errorf("summary.count_mae: %w", err)
	}
	if err := finiteNonNegative(s.OCRMeanCER); err != nil {
		return fmt.Errorf("summary.ocr_mean_cer: %w", err)
	}
	nonNegative := map[string]int{
		"cases": s.Cases, "object_cases": s.ObjectCases, "no_target_cases": s.NoTargetCases,
		"no_target_false_alarms": s.NoTargetFalseAlarms, "obj_cases": s.OBJCases,
		"obj_expected_cases": s.OBJExpectedCases, "obj_no_expected_cases": s.OBJNoExpectedCases,
		"coordinate_cases": s.CoordinateCases, "coordinate_token_matches": s.CoordinateTokenMatches,
		"coordinate_token_total": s.CoordinateTokenTotal, "count_cases": s.CountCases,
		"ocr_cases": s.OCRCases,
	}
	for name, v := range nonNegative {
		if v < 0 {
			return fmt.Errorf("summary.%s=%d must be >=0", name, v)
		}
	}
	if s.CoordinateTokenMatches > s.CoordinateTokenTotal {
		return errors.New("summary.coordinate_token_matches exceeds total")
	}
	if s.NoTargetFalseAlarms > s.NoTargetCases || s.CoordinateCases > s.Cases {
		return errors.New("summary count invariants violated")
	}
	return nil
}

func checkBoxMetrics(name string, metrics []protocoleval.BoxThresholdResult, thresholds []float64) error {
	if len(metrics) != len(thresholds) {
		return fmt.Errorf("%s len=%d want %d", name, len(metrics), len(thresholds))
	}
	for i, m := range metrics {
		if m.Threshold != thresholds[i] {
			return fmt.Errorf("%s[%d].threshold=%v want %v", name, i, m.Threshold, thresholds[i])
		}
		if m.TP < 0 || m.FP < 0 || m.FN < 0 {
			return fmt.Errorf("%s[%d] has negative counts", name, i)
		}
		for field, v := range map[string]float64{
			"precision": m.Precision, "recall": m.Recall, "f1": m.F1, "mean_iou": m.MeanIOU,
		} {
			if err := finiteRate(v); err != nil {
				return fmt.Errorf("%s[%d].%s: %w", name, i, field, err)
			}
		}
	}
	return nil
}

func checkRecall(name string, metrics []protocoleval.RecallMetric, thresholds []float64) error {
	if len(metrics) != len(thresholds) {
		return fmt.Errorf("%s len=%d want %d", name, len(metrics), len(thresholds))
	}
	for i, m := range metrics {
		if m.Threshold != thresholds[i] {
			return fmt.Errorf("%s[%d].threshold=%v want %v", name, i, m.Threshold, thresholds[i])
		}
		if m.GT < 0 || m.Matched < 0 || m.Matched > m.GT {
			return fmt.Errorf("%s[%d] invalid counts gt=%d matched=%d", name, i, m.GT, m.Matched)
		}
		if err := finiteRate(m.Recall); err != nil {
			return fmt.Errorf("%s[%d].recall: %w", name, i, err)
		}
	}
	return nil
}

func validateCaseResults(cases []protocoleval.CaseResult, thresholds []float64) error {
	ids := make(map[string]bool, len(cases))
	for i, c := range cases {
		if c.ID == "" || ids[c.ID] {
			return fmt.Errorf("cases[%d] has empty or duplicate id %q", i, c.ID)
		}
		ids[c.ID] = true
		if c.GTCount < 0 || c.PredCount < 0 || c.CountAbsError < 0 || c.ExpectedOBJCount < 0 || c.PredictedOBJCount < 0 {
			return fmt.Errorf("case %q has negative count field", c.ID)
		}
		if err := finiteRate(c.CoordinateMatchRate); err != nil {
			return fmt.Errorf("case %q coordinate_match_rate: %w", c.ID, err)
		}
		if c.ExpectedCoordinates == nil || c.PredictedCoordinates == nil {
			return fmt.Errorf("case %q coordinate slices must be non-nil", c.ID)
		}
		if c.CoordinateMatches < 0 || c.CoordinateMatches > c.CoordinateTotal {
			return fmt.Errorf("case %q invalid coordinate matches", c.ID)
		}
		if err := checkBoxMetrics("case "+c.ID+" box_metrics", c.BoxMetrics, thresholds); err != nil {
			return err
		}
		if c.OCR != nil {
			if c.OCR.EditDistance < 0 || c.OCR.GTLength < 0 || c.OCR.PredLength < 0 {
				return fmt.Errorf("case %q OCR has negative length", c.ID)
			}
			if err := finiteNonNegative(c.OCR.CER); err != nil {
				return fmt.Errorf("case %q OCR CER: %w", c.ID, err)
			}
			if c.OCR.Exact != (c.OCR.EditDistance == 0) {
				return fmt.Errorf("case %q OCR exact/edit_distance inconsistent", c.ID)
			}
		}
	}
	return nil
}

func finiteRate(v float64) error {
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return errors.New("must be finite")
	}
	if v < 0 || v > 1 {
		return fmt.Errorf("value %v outside [0,1]", v)
	}
	return nil
}

func finiteNonNegative(v float64) error {
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return errors.New("must be finite")
	}
	if v < 0 {
		return fmt.Errorf("value %v must be >=0", v)
	}
	return nil
}

func sha256Hex(raw []byte) string {
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:])
}
