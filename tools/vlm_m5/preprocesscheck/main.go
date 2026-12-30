// Command preprocesscheck validates the Go-vs-OpenCV preprocessing parity
// report (tools/vlm_m5/03_preprocess_parity.py) without needing Python, OpenCV
// or the benchmark dataset. It checks schema/provenance invariants, verifies
// that the aggregate summary is derived from the per-case metrics, and
// enforces the declared regression tolerance on the full pipeline.
package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"regexp"
	"strings"
)

const (
	expectedSchema   = "m5-preprocess-parity-v1"
	expectedTool     = "tools/vlm_m5/03_preprocess_parity.py"
	expectedGoHelper = "tools/vlm_m5/prepsample"
	defaultMaxMean   = 4.0
	defaultMinCosine = 0.995
)

var sha256Pattern = regexp.MustCompile(`^[0-9a-f]{64}$`)

var summaryKeys = []string{
	"decode",
	"resize_isolated",
	"resize_full_input",
	"jpeg_isolated",
	"full_pipeline",
}

type referenceInfo struct {
	Python   string `json:"python"`
	CV2      string `json:"cv2"`
	Pipeline string `json:"pipeline"`
}

type summaryMetric struct {
	MaxAbs    *float64 `json:"max_abs"`
	MeanAbs   *float64 `json:"mean_abs"`
	RMSE      *float64 `json:"rmse"`
	MinCosine *float64 `json:"min_cosine"`
}

type caseMetric struct {
	MaxAbs         *float64 `json:"max_abs"`
	MeanAbs        *float64 `json:"mean_abs"`
	RMSE           *float64 `json:"rmse"`
	Cosine         *float64 `json:"cosine"`
	P95Abs         *float64 `json:"p95_abs"`
	ExactMatchRate *float64 `json:"exact_match_rate"`
}

type caseReport struct {
	Label           string     `json:"label"`
	InputSHA256     string     `json:"input_sha256"`
	InputWidth      *int       `json:"input_width"`
	InputHeight     *int       `json:"input_height"`
	OutputWidth     *int       `json:"output_width"`
	OutputHeight    *int       `json:"output_height"`
	Resized         *bool      `json:"resized"`
	Decode          caseMetric `json:"decode"`
	ResizeIsolated  caseMetric `json:"resize_isolated"`
	ResizeFullInput caseMetric `json:"resize_full_input"`
	JPEGIsolated    caseMetric `json:"jpeg_isolated"`
	FullPipeline    caseMetric `json:"full_pipeline"`
}

type decisionInfo struct {
	GoPipelineChanged  *bool  `json:"go_pipeline_changed"`
	ToleranceDeclared  *bool  `json:"tolerance_declared"`
	Rationale          string `json:"rationale"`
	SuggestedTolerance string `json:"suggested_tolerance"`
}

type parityReport struct {
	SchemaVersion string                   `json:"schema_version"`
	Tool          string                   `json:"tool"`
	GoHelper      string                   `json:"go_helper"`
	Reference     referenceInfo            `json:"reference"`
	MaxWidth      *int                     `json:"max_width"`
	JPEGQuality   *int                     `json:"jpeg_quality"`
	Units         string                   `json:"units"`
	Summary       map[string]summaryMetric `json:"summary"`
	Cases         []caseReport             `json:"cases"`
	Decision      decisionInfo             `json:"decision"`
}

func requireFinite(name string, v *float64) (float64, error) {
	if v == nil {
		return 0, fmt.Errorf("%s is missing", name)
	}
	if math.IsNaN(*v) || math.IsInf(*v, 0) {
		return 0, fmt.Errorf("%s must be finite", name)
	}
	return *v, nil
}

func requireRange(name string, v *float64, minVal, maxVal float64) (float64, error) {
	f, err := requireFinite(name, v)
	if err != nil {
		return 0, err
	}
	if f < minVal || f > maxVal {
		return 0, fmt.Errorf("%s=%g outside [%g,%g]", name, f, minVal, maxVal)
	}
	return f, nil
}

func validateSummaryMetric(name string, m summaryMetric) error {
	if _, err := requireRange(name+".max_abs", m.MaxAbs, 0, 255); err != nil {
		return err
	}
	if _, err := requireRange(name+".mean_abs", m.MeanAbs, 0, 255); err != nil {
		return err
	}
	if _, err := requireRange(name+".rmse", m.RMSE, 0, 255); err != nil {
		return err
	}
	if _, err := requireRange(name+".min_cosine", m.MinCosine, -1-1e-9, 1+1e-9); err != nil {
		return err
	}
	return nil
}

func validateCaseMetric(name string, m caseMetric) error {
	if _, err := requireRange(name+".max_abs", m.MaxAbs, 0, 255); err != nil {
		return err
	}
	if _, err := requireRange(name+".mean_abs", m.MeanAbs, 0, 255); err != nil {
		return err
	}
	if _, err := requireRange(name+".rmse", m.RMSE, 0, 255); err != nil {
		return err
	}
	if _, err := requireRange(name+".cosine", m.Cosine, -1-1e-9, 1+1e-9); err != nil {
		return err
	}
	if _, err := requireRange(name+".p95_abs", m.P95Abs, 0, 255); err != nil {
		return err
	}
	if _, err := requireRange(name+".exact_match_rate", m.ExactMatchRate, 0, 1); err != nil {
		return err
	}
	return nil
}

func caseMetricFor(c caseReport, key string) (caseMetric, error) {
	switch key {
	case "decode":
		return c.Decode, nil
	case "resize_isolated":
		return c.ResizeIsolated, nil
	case "resize_full_input":
		return c.ResizeFullInput, nil
	case "jpeg_isolated":
		return c.JPEGIsolated, nil
	case "full_pipeline":
		return c.FullPipeline, nil
	default:
		return caseMetric{}, fmt.Errorf("unknown summary stage %q", key)
	}
}

func nearlyEqual(a, b float64) bool {
	scale := math.Max(1, math.Max(math.Abs(a), math.Abs(b)))
	return math.Abs(a-b) <= 1e-9*scale
}

func validateReport(r *parityReport, maxMeanAbs, minCosine float64) error {
	if r.SchemaVersion != expectedSchema {
		return fmt.Errorf("schema_version=%q want %q", r.SchemaVersion, expectedSchema)
	}
	if r.Tool != expectedTool {
		return fmt.Errorf("tool=%q want %q", r.Tool, expectedTool)
	}
	if r.GoHelper != expectedGoHelper {
		return fmt.Errorf("go_helper=%q want %q", r.GoHelper, expectedGoHelper)
	}
	if strings.TrimSpace(r.Reference.Python) == "" || strings.TrimSpace(r.Reference.CV2) == "" || strings.TrimSpace(r.Reference.Pipeline) == "" {
		return errors.New("reference.python/cv2/pipeline must all be non-empty")
	}
	if r.MaxWidth == nil || *r.MaxWidth <= 0 {
		return errors.New("max_width must be positive")
	}
	if r.JPEGQuality == nil || *r.JPEGQuality < 1 || *r.JPEGQuality > 100 {
		return errors.New("jpeg_quality must be in [1,100]")
	}
	if strings.TrimSpace(r.Units) == "" {
		return errors.New("units must be non-empty")
	}
	if r.Decision.GoPipelineChanged == nil {
		return errors.New("decision.go_pipeline_changed is missing")
	}
	if *r.Decision.GoPipelineChanged {
		return errors.New("decision.go_pipeline_changed is true; re-baseline parity evidence before gating")
	}
	if r.Decision.ToleranceDeclared == nil {
		return errors.New("decision.tolerance_declared is missing")
	}
	if !*r.Decision.ToleranceDeclared {
		return errors.New("decision.tolerance_declared must be true")
	}
	if strings.TrimSpace(r.Decision.Rationale) == "" || strings.TrimSpace(r.Decision.SuggestedTolerance) == "" {
		return errors.New("decision.rationale and decision.suggested_tolerance must be non-empty")
	}
	if len(r.Summary) != len(summaryKeys) {
		return fmt.Errorf("summary has %d stages, want %d", len(r.Summary), len(summaryKeys))
	}
	for _, key := range summaryKeys {
		m, ok := r.Summary[key]
		if !ok {
			return fmt.Errorf("summary is missing stage %q", key)
		}
		if err := validateSummaryMetric("summary."+key, m); err != nil {
			return err
		}
	}
	if len(r.Cases) == 0 {
		return errors.New("cases is empty")
	}
	seen := map[string]struct{}{}
	for i, c := range r.Cases {
		prefix := fmt.Sprintf("cases[%d]", i)
		if strings.TrimSpace(c.Label) == "" {
			return fmt.Errorf("%s.label is empty", prefix)
		}
		if _, dup := seen[c.Label]; dup {
			return fmt.Errorf("%s.label duplicates %q", prefix, c.Label)
		}
		seen[c.Label] = struct{}{}
		if !sha256Pattern.MatchString(c.InputSHA256) {
			return fmt.Errorf("%s.input_sha256=%q must be 64 lowercase hex characters", prefix, c.InputSHA256)
		}
		if c.InputWidth == nil || *c.InputWidth <= 0 || c.InputHeight == nil || *c.InputHeight <= 0 {
			return fmt.Errorf("%s input dimensions must be positive", prefix)
		}
		if c.OutputWidth == nil || *c.OutputWidth <= 0 || c.OutputHeight == nil || *c.OutputHeight <= 0 {
			return fmt.Errorf("%s output dimensions must be positive", prefix)
		}
		if c.Resized == nil {
			return fmt.Errorf("%s.resized is missing", prefix)
		}
		wantResized := *c.InputWidth > *r.MaxWidth
		if *c.Resized != wantResized {
			return fmt.Errorf("%s.resized=%t want %t for input_width=%d max_width=%d", prefix, *c.Resized, wantResized, *c.InputWidth, *r.MaxWidth)
		}
		if wantResized {
			if *c.OutputWidth != *r.MaxWidth {
				return fmt.Errorf("%s.output_width=%d want max_width=%d for resized case", prefix, *c.OutputWidth, *r.MaxWidth)
			}
		} else if *c.OutputWidth != *c.InputWidth || *c.OutputHeight != *c.InputHeight {
			return fmt.Errorf("%s un-resized output %dx%d does not match input %dx%d", prefix, *c.OutputWidth, *c.OutputHeight, *c.InputWidth, *c.InputHeight)
		}
		for _, key := range summaryKeys {
			m, err := caseMetricFor(c, key)
			if err != nil {
				return fmt.Errorf("%s: %w", prefix, err)
			}
			if err := validateCaseMetric(prefix+"."+key, m); err != nil {
				return err
			}
		}
	}

	for _, key := range summaryKeys {
		wantMaxAbs, wantMeanAbs, wantRMSE, wantMinCos := 0.0, 0.0, 0.0, 1.0
		for i, c := range r.Cases {
			m, err := caseMetricFor(c, key)
			if err != nil {
				return err
			}
			maxAbs, _ := requireFinite(fmt.Sprintf("cases[%d].%s.max_abs", i, key), m.MaxAbs)
			meanAbs, _ := requireFinite(fmt.Sprintf("cases[%d].%s.mean_abs", i, key), m.MeanAbs)
			rmse, _ := requireFinite(fmt.Sprintf("cases[%d].%s.rmse", i, key), m.RMSE)
			cosine, _ := requireFinite(fmt.Sprintf("cases[%d].%s.cosine", i, key), m.Cosine)
			if maxAbs > wantMaxAbs {
				wantMaxAbs = maxAbs
			}
			if meanAbs > wantMeanAbs {
				wantMeanAbs = meanAbs
			}
			if rmse > wantRMSE {
				wantRMSE = rmse
			}
			if i == 0 || cosine < wantMinCos {
				wantMinCos = cosine
			}
		}
		got := r.Summary[key]
		if !nearlyEqual(*got.MaxAbs, wantMaxAbs) {
			return fmt.Errorf("summary.%s.max_abs=%g does not match cases-derived %g", key, *got.MaxAbs, wantMaxAbs)
		}
		if !nearlyEqual(*got.MeanAbs, wantMeanAbs) {
			return fmt.Errorf("summary.%s.mean_abs=%g does not match cases-derived %g", key, *got.MeanAbs, wantMeanAbs)
		}
		if !nearlyEqual(*got.RMSE, wantRMSE) {
			return fmt.Errorf("summary.%s.rmse=%g does not match cases-derived %g", key, *got.RMSE, wantRMSE)
		}
		if !nearlyEqual(*got.MinCosine, wantMinCos) {
			return fmt.Errorf("summary.%s.min_cosine=%g does not match cases-derived %g", key, *got.MinCosine, wantMinCos)
		}
	}

	full := r.Summary["full_pipeline"]
	if *full.MeanAbs > maxMeanAbs {
		return fmt.Errorf("summary.full_pipeline.mean_abs=%g exceeds tolerance %g", *full.MeanAbs, maxMeanAbs)
	}
	if *full.MinCosine < minCosine {
		return fmt.Errorf("summary.full_pipeline.min_cosine=%g below tolerance %g", *full.MinCosine, minCosine)
	}
	return nil
}

func validateFile(path string, maxMeanAbs, minCosine float64) (*parityReport, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read report: %w", err)
	}
	var r parityReport
	if err := json.Unmarshal(data, &r); err != nil {
		return nil, fmt.Errorf("parse JSON: %w", err)
	}
	if err := validateReport(&r, maxMeanAbs, minCosine); err != nil {
		return nil, err
	}
	return &r, nil
}

func run(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("preprocesscheck", flag.ContinueOnError)
	fs.SetOutput(stderr)
	maxMeanAbs := fs.Float64("max-mean-abs", defaultMaxMean, "maximum allowed summary.full_pipeline.mean_abs (8-bit code values)")
	minCosine := fs.Float64("min-cosine", defaultMinCosine, "minimum allowed summary.full_pipeline.min_cosine")
	fs.Usage = func() {
		fmt.Fprintf(stderr, "usage: preprocesscheck [-max-mean-abs FLOAT] [-min-cosine FLOAT] REPORT...\n")
		fs.PrintDefaults()
	}
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if *maxMeanAbs <= 0 || math.IsNaN(*maxMeanAbs) || math.IsInf(*maxMeanAbs, 0) {
		fmt.Fprintf(stderr, "preprocesscheck: -max-mean-abs must be a positive finite number\n")
		return 2
	}
	if *minCosine <= 0 || *minCosine > 1 || math.IsNaN(*minCosine) || math.IsInf(*minCosine, 0) {
		fmt.Fprintf(stderr, "preprocesscheck: -min-cosine must be in (0,1]\n")
		return 2
	}
	paths := fs.Args()
	if len(paths) == 0 {
		fs.Usage()
		return 2
	}

	passed, failed := 0, 0
	for _, path := range paths {
		report, err := validateFile(path, *maxMeanAbs, *minCosine)
		if err != nil {
			failed++
			fmt.Fprintf(stderr, "FAIL %s: %v\n", path, err)
			continue
		}
		passed++
		full := report.Summary["full_pipeline"]
		fmt.Fprintf(stdout, "OK   %s schema=%s cases=%d full_mean_abs=%.6f full_min_cosine=%.6f max_mean_abs=%g min_cosine=%g\n",
			path, report.SchemaVersion, len(report.Cases), *full.MeanAbs, *full.MinCosine, *maxMeanAbs, *minCosine)
	}
	fmt.Fprintf(stdout, "preprocesscheck: validated %d report(s): passed=%d failed=%d require_mean_abs<=%g require_cosine>=%g\n",
		len(paths), passed, failed, *maxMeanAbs, *minCosine)
	if failed > 0 {
		return 1
	}
	return 0
}

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}
