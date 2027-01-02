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

const (
	reportSchema   = "m66-vlm-ocr-extended-metrics-v1"
	fixtureSchema  = "m66-vlm-ocr-extended-cases-v1"
	expectedTool   = "tools/vlm_m66/ocrproto"
	fixtureRelPath = "tools/vlm_m66/fixtures/ocr_extended_cases.json"
	reportRelPath  = "tools/vlm_m66/out/ocr_extended_metrics.json"

	frozenFixtureBytes  = 6296
	frozenFixtureSHA256 = "1eba7ace9ba8fde16c3d92d0eba68c988d64502154b54ee56e3ceed96769e32f"
	frozenReportBytes   = 20967
	frozenReportSHA256  = "23755c64858a7c249eceaf34618689dfdea6fa3c84c1fdb7df16d1963dd9aa0f"

	expectedCaseCount       = 5
	expectedPolygonCount    = 2
	expectedBoxCount        = 2
	expectedWordModeCount   = 3
	expectedGTRegionCount   = 11
	expectedPredRegionCount = 10
	maxFrozenFileBytes      = 8 << 20
)

type fixtureFile struct {
	SchemaVersion string                         `json:"schema_version"`
	Cases         []protocoleval.OCRGeometryCase `json:"cases"`
}

type reportFile struct {
	SchemaVersion string `json:"schema_version"`
	Tool          string `json:"tool"`
	GeneratedAt   string `json:"generated_at"`
	Fixture       string `json:"fixture"`
	FixtureSHA256 string `json:"fixture_sha256"`
	protocoleval.OCRExtendedResult
}

type validationStats struct {
	Cases           int
	GTRegionCount   int
	PredRegionCount int
	PolygonTP05     int
	PolygonFP05     int
	PolygonFN05     int
	PolygonTP075    int
	PolygonFP075    int
	PolygonFN075    int
	BoxTP05         int
	BoxFP05         int
	BoxFN05         int
	BoxTP075        int
	BoxFP075        int
	BoxFN075        int
	OrderExactCases int
	LineExactLines  int
	WordModes       int
	FixtureSHA256   string
	ReportSHA256    string
}

var expectedCaseIDs = []string{
	"ocr_chinese_three_lines_ordered",
	"ocr_chinese_three_lines_swapped",
	"ocr_chinese_missing_line_typo",
	"ocr_rotated_diamond_exact",
	"ocr_rotated_diamond_half_box",
}

func validateRepo(repoRoot string) (validationStats, error) {
	fixtureRaw, _, err := readFrozenFile(repoRoot, fixtureRelPath, frozenFixtureBytes, frozenFixtureSHA256)
	if err != nil {
		return validationStats{}, err
	}
	reportRaw, _, err := readFrozenFile(repoRoot, reportRelPath, frozenReportBytes, frozenReportSHA256)
	if err != nil {
		return validationStats{}, err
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
	if len(fx.Cases) != expectedCaseCount {
		return stats, fmt.Errorf("fixture cases=%d want %d", len(fx.Cases), expectedCaseCount)
	}
	rep, err := decodeReport(reportRaw)
	if err != nil {
		return stats, fmt.Errorf("report: %w", err)
	}
	if rep.SchemaVersion != reportSchema {
		return stats, fmt.Errorf("report schema_version=%q want %q", rep.SchemaVersion, reportSchema)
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
	result, err := protocoleval.EvaluateOCRExtended(fx.Cases, protocoleval.DefaultOCRExtendedConfig())
	if err != nil {
		return stats, fmt.Errorf("recompute OCR extended metrics: %w", err)
	}
	if !reflect.DeepEqual(rep.Config, result.Config) {
		return stats, errors.New("report config does not match recomputed default OCR extended config")
	}
	if !reflect.DeepEqual(rep.Summary, result.Summary) {
		return stats, errors.New("report summary does not match recomputed OCR extended metrics")
	}
	if !reflect.DeepEqual(rep.Cases, result.Cases) {
		return stats, errors.New("report cases do not match recomputed OCR extended metrics")
	}
	if err := validateShape(result); err != nil {
		return stats, err
	}
	p05 := result.Summary.PolygonMetrics[0]
	p075 := result.Summary.PolygonMetrics[1]
	b05 := result.Summary.BoxMetrics[0]
	b075 := result.Summary.BoxMetrics[1]
	gtRegions := 0
	predRegions := 0
	for _, c := range result.Cases {
		gtRegions += c.GTRegionCount
		predRegions += c.PredRegionCount
	}
	stats = validationStats{
		Cases:           result.Summary.Cases,
		GTRegionCount:   gtRegions,
		PredRegionCount: predRegions,
		PolygonTP05:     p05.TP,
		PolygonFP05:     p05.FP,
		PolygonFN05:     p05.FN,
		PolygonTP075:    p075.TP,
		PolygonFP075:    p075.FP,
		PolygonFN075:    p075.FN,
		BoxTP05:         b05.TP,
		BoxFP05:         b05.FP,
		BoxFN05:         b05.FN,
		BoxTP075:        b075.TP,
		BoxFP075:        b075.FP,
		BoxFN075:        b075.FN,
		OrderExactCases: result.Summary.ReadingOrder.OrderExactCases,
		LineExactLines:  result.Summary.Lines.ExactLines,
		WordModes:       len(result.Summary.Text.WordModes),
		FixtureSHA256:   fixtureSHA,
		ReportSHA256:    sha256Hex(reportRaw),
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

func validateShape(result *protocoleval.OCRExtendedResult) error {
	cfg := result.Config
	if !reflect.DeepEqual(cfg, protocoleval.DefaultOCRExtendedConfig()) {
		return fmt.Errorf("recomputed config=%+v want default extended config", cfg)
	}
	if len(cfg.PolygonIoUThresholds) != expectedPolygonCount || len(cfg.WordModes) != expectedWordModeCount {
		return fmt.Errorf("config polygon=%d word_modes=%d want %d/%d",
			len(cfg.PolygonIoUThresholds), len(cfg.WordModes), expectedPolygonCount, expectedWordModeCount)
	}
	wantModes := []protocoleval.OCRWordMode{
		protocoleval.OCRWordModeRune,
		protocoleval.OCRWordModeCJKBigram,
		protocoleval.OCRWordModeWord,
	}
	if !reflect.DeepEqual(cfg.WordModes, wantModes) {
		return fmt.Errorf("word_modes=%v want %v", cfg.WordModes, wantModes)
	}
	s := result.Summary
	if s.Cases != expectedCaseCount || len(result.Cases) != expectedCaseCount {
		return fmt.Errorf("cases=%d results=%d want %d", s.Cases, len(result.Cases), expectedCaseCount)
	}
	if len(s.PolygonMetrics) != expectedPolygonCount || len(s.BoxMetrics) != expectedBoxCount {
		return fmt.Errorf("summary polygon=%d box=%d want %d/%d",
			len(s.PolygonMetrics), len(s.BoxMetrics), expectedPolygonCount, expectedBoxCount)
	}
	if err := checkThresholdMetrics("summary.polygon_metrics", s.PolygonMetrics, 0.5, 0.75, 10, 0, 1, 9, 1, 2, 0.95, 1); err != nil {
		return err
	}
	if err := checkThresholdMetrics("summary.box_metrics", s.BoxMetrics, 0.5, 0.75, 10, 0, 1, 10, 0, 1, 1, 1); err != nil {
		return err
	}
	ro := s.ReadingOrder
	if ro.Cases != 5 || ro.OrderExactCases != 3 || ro.MatchedRegions != 10 ||
		ro.UnmatchedGT != 1 || ro.UnmatchedPred != 0 || ro.PairwiseCorrect != 5 ||
		ro.PairwiseTotal != 7 || ro.LineOrderExactCases != 3 ||
		ro.LinePairwiseCorrect != 5 || ro.LinePairwiseTotal != 7 {
		return fmt.Errorf("summary.reading_order mismatch: %+v", ro)
	}
	if err := checkValue("reading_order.pairwise_accuracy", ro.PairwiseAccuracy, 5.0/7.0, true); err != nil {
		return err
	}
	if err := checkValue("reading_order.line_pairwise_accuracy", ro.LinePairwiseAccuracy, 5.0/7.0, true); err != nil {
		return err
	}
	lines := s.Lines
	if lines.GTLineCount != expectedGTRegionCount || lines.PredLineCount != expectedPredRegionCount ||
		lines.MatchedLines != 10 || lines.UnmatchedGTLines != 1 || lines.UnmatchedPredLines != 0 ||
		lines.ExactLines != 9 {
		return fmt.Errorf("summary.lines counts mismatch: %+v", lines)
	}
	for name, pair := range map[string][2]float64{
		"precision":        {lines.Precision, 1},
		"recall":           {lines.Recall, 10.0 / 11.0},
		"f1":               {lines.F1, 20.0 / 21.0},
		"mean_matched_cer": {lines.MeanMatchedCER, 1.0 / 60.0},
		"mean_matched_wer": {lines.MeanMatchedWER, 1.0 / 60.0},
		"document_cer":     {lines.DocumentCER, 0.1},
		"document_wer":     {lines.DocumentWER, 0.1},
	} {
		if err := checkValue("summary.lines."+name, pair[0], pair[1], true); err != nil {
			return err
		}
	}
	text := s.Text
	if text.Cases != 5 || text.ExactCases != 3 || len(text.WordModes) != expectedWordModeCount {
		return fmt.Errorf("summary.text mismatch: %+v", text)
	}
	if err := checkValue("summary.text.exact_rate", text.ExactRate, 0.6, true); err != nil {
		return err
	}
	if err := checkValue("summary.text.mean_cer", text.MeanCER, 0.2, true); err != nil {
		return err
	}
	wantWord := []struct {
		mode      protocoleval.OCRWordMode
		gtWords   int
		predWords int
		edit      int
		meanWER   float64
		microWER  float64
	}{
		{protocoleval.OCRWordModeRune, 50, 46, 13, 13.0 / 70.0, 13.0 / 50.0},
		{protocoleval.OCRWordModeCJKBigram, 39, 36, 11, 1.0 / 5.0, 11.0 / 39.0},
		{protocoleval.OCRWordModeWord, 11, 10, 4, 4.0 / 15.0, 4.0 / 11.0},
	}
	for i, w := range wantWord {
		got := text.WordModes[i]
		if got.Mode != w.mode || got.Cases != 5 || got.ExactCases != 3 ||
			got.TotalGTWords != w.gtWords || got.TotalPredWords != w.predWords ||
			got.TotalEditDistance != w.edit {
			return fmt.Errorf("summary.text.word_modes[%d] mismatch: %+v", i, got)
		}
		if err := checkValue(fmt.Sprintf("word_modes[%d].exact_rate", i), got.ExactRate, 0.6, true); err != nil {
			return err
		}
		if err := checkValue(fmt.Sprintf("word_modes[%d].mean_wer", i), got.MeanWER, w.meanWER, false); err != nil {
			return err
		}
		if err := checkValue(fmt.Sprintf("word_modes[%d].micro_wer", i), got.MicroWER, w.microWER, false); err != nil {
			return err
		}
	}
	if err := validateCaseResults(result.Cases); err != nil {
		return err
	}
	return nil
}

func validateCaseResults(cases []protocoleval.OCRExtendedCaseResult) error {
	wantGT := []int{3, 3, 3, 1, 1}
	wantPred := []int{3, 3, 2, 1, 1}
	for i, c := range cases {
		if c.ID != expectedCaseIDs[i] {
			return fmt.Errorf("case[%d] id=%q want %q", i, c.ID, expectedCaseIDs[i])
		}
		if c.GTRegionCount != wantGT[i] || c.PredRegionCount != wantPred[i] {
			return fmt.Errorf("case %s regions gt=%d pred=%d want %d/%d",
				c.ID, c.GTRegionCount, c.PredRegionCount, wantGT[i], wantPred[i])
		}
		if len(c.PolygonMetrics) != 2 || len(c.BoxMetrics) != 2 {
			return fmt.Errorf("case %s polygon=%d box=%d", c.ID, len(c.PolygonMetrics), len(c.BoxMetrics))
		}
		for j, m := range c.PolygonMetrics {
			if err := checkFiniteMetric(fmt.Sprintf("%s.polygon[%d]", c.ID, j), m); err != nil {
				return err
			}
		}
		for j, m := range c.BoxMetrics {
			if err := checkFiniteMetric(fmt.Sprintf("%s.box[%d]", c.ID, j), m); err != nil {
				return err
			}
		}
		if len(c.Text.WordMetrics) != expectedWordModeCount {
			return fmt.Errorf("case %s word_metrics=%d want %d", c.ID, len(c.Text.WordMetrics), expectedWordModeCount)
		}
		wantModes := []protocoleval.OCRWordMode{
			protocoleval.OCRWordModeRune, protocoleval.OCRWordModeCJKBigram, protocoleval.OCRWordModeWord,
		}
		for j, w := range c.Text.WordMetrics {
			if w.Mode != wantModes[j] {
				return fmt.Errorf("case %s word_metrics[%d] mode=%q", c.ID, j, w.Mode)
			}
		}
	}
	ordered := cases[0]
	if ordered.PolygonMetrics[0].TP != 3 || ordered.PolygonMetrics[1].TP != 3 ||
		!ordered.ReadingOrder.OrderExact || !ordered.ReadingOrder.LineOrderExact ||
		ordered.Lines.ExactLines != 3 || !ordered.Text.Exact {
		return fmt.Errorf("ordered case mismatch: %+v", ordered)
	}
	swapped := cases[1]
	if swapped.PolygonMetrics[0].TP != 3 || swapped.ReadingOrder.OrderExact ||
		swapped.ReadingOrder.Inversions != 2 || swapped.ReadingOrder.LineOrderExact ||
		swapped.ReadingOrder.LineInversions != 2 || swapped.Lines.ExactLines != 3 ||
		swapped.Text.Exact {
		return fmt.Errorf("swapped case mismatch: %+v", swapped)
	}
	missing := cases[2]
	if missing.PolygonMetrics[0].TP != 2 || missing.PolygonMetrics[0].FN != 1 ||
		missing.PolygonMetrics[1].TP != 2 || missing.ReadingOrder.OrderExact ||
		missing.ReadingOrder.MatchedRegions != 2 || missing.ReadingOrder.UnmatchedGT != 1 ||
		missing.Lines.MatchedLines != 2 || missing.Lines.ExactLines != 1 ||
		missing.Text.Exact || len(missing.Lines.Lines) != 3 {
		return fmt.Errorf("missing case mismatch: %+v", missing)
	}
	if !missing.Lines.Lines[0].Matched || missing.Lines.Lines[0].Exact ||
		!almostEqual(missing.Lines.Lines[0].CER, 1.0/6.0, 1e-12) {
		return fmt.Errorf("missing case first line=%+v", missing.Lines.Lines[0])
	}
	if missing.Lines.Lines[1].Matched || missing.Lines.Lines[1].PredLine != -1 {
		return fmt.Errorf("missing case second line=%+v", missing.Lines.Lines[1])
	}
	if !missing.Lines.Lines[2].Matched || !missing.Lines.Lines[2].Exact {
		return fmt.Errorf("missing case third line=%+v", missing.Lines.Lines[2])
	}
	rotExact := cases[3]
	if rotExact.PolygonMetrics[0].TP != 1 || rotExact.PolygonMetrics[1].TP != 1 ||
		rotExact.BoxMetrics[0].TP != 1 || rotExact.BoxMetrics[1].TP != 1 || !rotExact.Text.Exact {
		return fmt.Errorf("rotated exact case mismatch: %+v", rotExact)
	}
	rotHalf := cases[4]
	if rotHalf.PolygonMetrics[0].TP != 1 || rotHalf.PolygonMetrics[1].TP != 0 ||
		rotHalf.PolygonMetrics[1].FP != 1 || rotHalf.PolygonMetrics[1].FN != 1 ||
		rotHalf.BoxMetrics[0].TP != 1 || rotHalf.BoxMetrics[1].TP != 1 || !rotHalf.Text.Exact {
		return fmt.Errorf("rotated half-box case mismatch: %+v", rotHalf)
	}
	return nil
}

func checkThresholdMetrics(name string, metrics []protocoleval.OCRPolygonThresholdResult,
	th0, th1 float64, tp0, fp0, fn0, tp1, fp1, fn1 int, mean0, mean1 float64) error {
	want := []struct {
		th, mean   float64
		tp, fp, fn int
	}{
		{th0, mean0, tp0, fp0, fn0},
		{th1, mean1, tp1, fp1, fn1},
	}
	for i, w := range want {
		m := metrics[i]
		if !almostEqual(m.Threshold, w.th, 1e-12) || m.TP != w.tp || m.FP != w.fp || m.FN != w.fn {
			return fmt.Errorf("%s[%d]=%+v want th=%v tp=%d fp=%d fn=%d", name, i, m, w.th, w.tp, w.fp, w.fn)
		}
		if err := checkFiniteMetric(fmt.Sprintf("%s[%d]", name, i), m); err != nil {
			return err
		}
		if err := checkValue(fmt.Sprintf("%s[%d].mean_iou", name, i), m.MeanIOU, w.mean, true); err != nil {
			return err
		}
	}
	return nil
}

func checkFiniteMetric(name string, m protocoleval.OCRPolygonThresholdResult) error {
	for field, v := range map[string]float64{
		"precision": m.Precision, "recall": m.Recall, "f1": m.F1, "mean_iou": m.MeanIOU,
	} {
		if err := checkValue(name+"."+field, v, v, true); err != nil {
			return err
		}
	}
	return nil
}

func checkValue(name string, got, want float64, rate bool) error {
	if math.IsNaN(got) || math.IsInf(got, 0) || got < 0 {
		return fmt.Errorf("%s=%v is not finite non-negative", name, got)
	}
	if rate && got > 1 {
		return fmt.Errorf("%s=%v exceeds 1", name, got)
	}
	if !almostEqual(got, want, 1e-9) {
		return fmt.Errorf("%s=%v want %v", name, got, want)
	}
	return nil
}

func almostEqual(a, b, tol float64) bool {
	return math.Abs(a-b) <= tol
}

func sha256Hex(raw []byte) string {
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:])
}
