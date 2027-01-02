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

	"github.com/DavidSche/raven-onnxruntime/tools/vlm_m63/internal/realcap"
)

const (
	envelopeRelPath = "tools/vlm_m5/out/m7_capability_envelope.json"
	fixturesRelPath = "tools/vlm_m5/capability/fixtures.json"
	gtRelPath       = "tools/vlm_m63/fixtures/real_capability_gt.json"
	reportRelPath   = "tools/vlm_m63/out/real_capability_protocol_metrics.json"

	frozenEnvelopeBytes  = 38826
	frozenEnvelopeSHA256 = "1da9c8fd5bc134a5b8f8f4d71a5c434b1ad422dc0143d2c4be0c733a0606f403"
	frozenFixturesBytes  = 3384
	frozenFixturesSHA256 = "48843e4eacf59ac203c27f6d5abf24851e9210811771e2a83a1015153671db2a"
	frozenGTBytes        = 3466
	frozenGTSHA256       = "d87f862705070d3e63275bbbb8702898963aa08bff7efb8f9dcb1ade01b38c45"
	frozenReportBytes    = 26981
	frozenReportSHA256   = "12a89d35fab7c3ca5ac3c814a6913e77421a39476bee54cd57dd53416c0cd318"

	expectedCaseCount     = 17
	expectedOCRWordCases  = 4
	expectedProtocolTasks = 5
	maxFrozenFileBytes    = 8 << 20
)

type validationStats struct {
	Cases               int
	Tasks               int
	CountCases          int
	OCRCases            int
	OCRWordCases        int
	SyntaxOKRate        float64
	OBJCountExactRate   float64
	CoordinateMatchRate float64
	CountMAE            float64
	BoxTP05             int
	BoxFP05             int
	BoxFN05             int
	OCRBoxTP05          int
}

func validateRepo(repoRoot string) (validationStats, error) {
	var stats validationStats
	envRaw, _, err := readFrozenFile(repoRoot, envelopeRelPath, frozenEnvelopeBytes, frozenEnvelopeSHA256)
	if err != nil {
		return stats, err
	}
	fixRaw, _, err := readFrozenFile(repoRoot, fixturesRelPath, frozenFixturesBytes, frozenFixturesSHA256)
	if err != nil {
		return stats, err
	}
	gtRaw, _, err := readFrozenFile(repoRoot, gtRelPath, frozenGTBytes, frozenGTSHA256)
	if err != nil {
		return stats, err
	}
	repRaw, _, err := readFrozenFile(repoRoot, reportRelPath, frozenReportBytes, frozenReportSHA256)
	if err != nil {
		return stats, err
	}
	return validateEvidence(envRaw, fixRaw, gtRaw, repRaw)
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

func validateEvidence(envelopeRaw, fixturesRaw, gtRaw, reportRaw []byte) (validationStats, error) {
	var stats validationStats
	rep, err := decodeReport(reportRaw)
	if err != nil {
		return stats, fmt.Errorf("report: %w", err)
	}
	if rep.SchemaVersion != realcap.ReportSchema {
		return stats, fmt.Errorf("report schema_version=%q want %q", rep.SchemaVersion, realcap.ReportSchema)
	}
	if rep.Tool != realcap.ReportTool {
		return stats, fmt.Errorf("report tool=%q want %q", rep.Tool, realcap.ReportTool)
	}
	if rep.SourceEnvelope != envelopeRelPath {
		return stats, fmt.Errorf("report source_envelope=%q want %q", rep.SourceEnvelope, envelopeRelPath)
	}
	if rep.SourceFixtures != fixturesRelPath {
		return stats, fmt.Errorf("report source_fixtures=%q want %q", rep.SourceFixtures, fixturesRelPath)
	}
	if rep.GT != gtRelPath {
		return stats, fmt.Errorf("report gt=%q want %q", rep.GT, gtRelPath)
	}
	if got, want := sha256Hex(envelopeRaw), frozenEnvelopeSHA256; rep.SourceEnvelopeSHA256 != got || got != want {
		return stats, fmt.Errorf("report source_envelope_sha256=%s actual=%s want=%s", rep.SourceEnvelopeSHA256, got, want)
	}
	if got, want := sha256Hex(fixturesRaw), frozenFixturesSHA256; rep.SourceFixturesSHA256 != got || got != want {
		return stats, fmt.Errorf("report source_fixtures_sha256=%s actual=%s want=%s", rep.SourceFixturesSHA256, got, want)
	}
	if got, want := sha256Hex(gtRaw), frozenGTSHA256; rep.GTSHA256 != got || got != want {
		return stats, fmt.Errorf("report gt_sha256=%s actual=%s want=%s", rep.GTSHA256, got, want)
	}
	if _, err := time.Parse(time.RFC3339, rep.GeneratedAt); err != nil {
		return stats, fmt.Errorf("report generated_at %q is not RFC3339: %w", rep.GeneratedAt, err)
	}
	recomputed, err := realcap.Evaluate(envelopeRaw, fixturesRaw, gtRaw)
	if err != nil {
		return stats, fmt.Errorf("recompute real capability protocol metrics: %w", err)
	}
	if !reflect.DeepEqual(rep.Config, recomputed.Config) {
		return stats, errors.New("report config does not match recomputed default protocol config")
	}
	if !reflect.DeepEqual(rep.Summary, recomputed.Summary) {
		return stats, errors.New("report summary does not match recomputed protocol metrics")
	}
	if !reflect.DeepEqual(rep.Cases, recomputed.Cases) {
		return stats, errors.New("report cases do not match recomputed protocol metrics")
	}
	if !reflect.DeepEqual(rep.WordMetrics, recomputed.WordMetrics) {
		return stats, errors.New("report word_metrics does not match recomputed word OCR metrics")
	}
	if err := validateShape(recomputed); err != nil {
		return stats, err
	}
	box := recomputed.Summary.BoxMetrics[0]
	ocrBox := recomputed.Summary.OCRBoxMetrics[0]
	stats = validationStats{
		Cases:               recomputed.Summary.Cases,
		Tasks:               len(recomputed.Summary.TaskCounts),
		CountCases:          recomputed.Summary.CountCases,
		OCRCases:            recomputed.Summary.OCRCases,
		OCRWordCases:        recomputed.WordMetrics.OCRWordCases,
		SyntaxOKRate:        recomputed.Summary.SyntaxOKRate,
		OBJCountExactRate:   recomputed.Summary.OBJCountExactRate,
		CoordinateMatchRate: recomputed.Summary.CoordinateTokenMatchRate,
		CountMAE:            recomputed.Summary.CountMAE,
		BoxTP05:             box.TP,
		BoxFP05:             box.FP,
		BoxFN05:             box.FN,
		OCRBoxTP05:          ocrBox.TP,
	}
	return stats, nil
}

func validateShape(r *realcap.Result) error {
	if r.Summary.Cases != expectedCaseCount || len(r.Cases) != expectedCaseCount {
		return fmt.Errorf("cases=%d/%d want %d", r.Summary.Cases, len(r.Cases), expectedCaseCount)
	}
	wantTasks := map[string]int{"counting": 5, "detection": 2, "ocr": 4, "referring": 5, "segmentation": 1}
	if !reflect.DeepEqual(r.Summary.TaskCounts, wantTasks) {
		return fmt.Errorf("task_counts=%v want %v", r.Summary.TaskCounts, wantTasks)
	}
	if len(r.Summary.BoxMetrics) != 2 || r.Summary.BoxMetrics[0].Threshold != 0.5 || r.Summary.BoxMetrics[1].Threshold != 0.75 {
		return errors.New("box_metrics must contain thresholds 0.5 and 0.75")
	}
	if r.Summary.OCRCases != 4 || r.Summary.OCRExactRate != 1 || r.Summary.OCRMeanCER != 0 {
		return fmt.Errorf("ocr summary cases=%d exact=%.6f cer=%.6f", r.Summary.OCRCases, r.Summary.OCRExactRate, r.Summary.OCRMeanCER)
	}
	w := r.WordMetrics
	if w.OCRWordCases != expectedOCRWordCases || len(w.Cases) != expectedOCRWordCases || w.OCRWordExactRate != 1 || w.OCRWordMeanWER != 0 {
		return fmt.Errorf("word metrics cases=%d detail=%d exact=%.6f wer=%.6f", w.OCRWordCases, len(w.Cases), w.OCRWordExactRate, w.OCRWordMeanWER)
	}
	for _, c := range w.Cases {
		if !c.Exact || c.WER != 0 || c.EditDistance != 0 || c.GTWordCount <= 0 || c.GTWordCount != c.PredWordCount {
			return fmt.Errorf("word case %s invalid: %+v", c.ID, c)
		}
	}
	if r.Summary.CountCases != 13 || r.Summary.ObjectCases != 13 || r.Summary.NoTargetCases != 2 || r.Summary.NoTargetFalseAlarms != 1 {
		return fmt.Errorf("unexpected count/no-target coverage: count=%d object=%d no_target=%d false_alarms=%d",
			r.Summary.CountCases, r.Summary.ObjectCases, r.Summary.NoTargetCases, r.Summary.NoTargetFalseAlarms)
	}
	if r.Summary.CoordinateCases != 16 || r.Summary.CoordinateTokenMatches != 6 || r.Summary.CoordinateTokenTotal != 144 {
		return fmt.Errorf("unexpected coordinate coverage: cases=%d matches=%d total=%d",
			r.Summary.CoordinateCases, r.Summary.CoordinateTokenMatches, r.Summary.CoordinateTokenTotal)
	}
	box := r.Summary.BoxMetrics[0]
	if box.TP != 11 || box.FP != 25 || box.FN != 0 {
		return fmt.Errorf("unexpected box 0.5 metrics tp=%d fp=%d fn=%d", box.TP, box.FP, box.FN)
	}
	if math.Abs(r.Summary.SyntaxOKRate-12.0/17.0) > 1e-12 {
		return fmt.Errorf("syntax_ok_rate=%.12f want 12/17", r.Summary.SyntaxOKRate)
	}
	if math.Abs(r.Summary.CountExactRate-10.0/13.0) > 1e-12 || math.Abs(r.Summary.CountMAE-3.0/13.0) > 1e-12 {
		return fmt.Errorf("count exact=%.12f mae=%.12f want 10/13 and 3/13", r.Summary.CountExactRate, r.Summary.CountMAE)
	}
	if len(r.Summary.CountBuckets) != 4 {
		return fmt.Errorf("count_buckets len=%d want 4", len(r.Summary.CountBuckets))
	}
	if len(r.Summary.OCRBoxMetrics) != 2 || r.Summary.OCRBoxMetrics[0].TP != 4 || r.Summary.OCRBoxMetrics[0].FP != 0 || r.Summary.OCRBoxMetrics[0].FN != 0 {
		return fmt.Errorf("unexpected ocr box metrics")
	}
	return nil
}

func decodeReport(raw []byte) (realcap.ReportFile, error) {
	var rep realcap.ReportFile
	if err := decodeStrict(raw, &rep); err != nil {
		return rep, err
	}
	return rep, nil
}

func decodeStrict(raw []byte, out any) error {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(out); err != nil {
		return err
	}
	if err := dec.Decode(&struct{}{}); !errors.Is(err, io.EOF) {
		return errors.New("trailing data after JSON object")
	}
	return nil
}

func sha256Hex(raw []byte) string {
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:])
}
