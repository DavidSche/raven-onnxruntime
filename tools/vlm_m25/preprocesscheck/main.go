// Command preprocesscheck validates the Phase 25 VLM preprocessing parity
// report (tools/vlm_m25/01_preprocess_parity.py) offline: no Python, Pillow,
// transformers, or benchmark images are required. It verifies schema and
// provenance, derives every summary metric from the per-case records, enforces
// Pillow-contract byte parity (decode-isolated) plus the declared HF-default
// error budget, and rejects silent decision flips.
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
	expectedSchema          = "m25-vlm-preprocess-parity-v1"
	expectedTool            = "tools/vlm_m25/01_preprocess_parity.py"
	expectedGoTool          = "tools/vlm_m25/prepsha"
	defaultMaxHFMeanAbs     = 0.02
	defaultMinHFCosine      = 0.999
	defaultMaxHFIsolatedAbs = 0.02
)

var sha256Pattern = regexp.MustCompile(`^[0-9a-f]{64}$`)

type referenceInfo struct {
	DesignContract     string `json:"design_contract"`
	HFProcessor        string `json:"hf_processor"`
	HFProcessorBackend string `json:"hf_processor_backend"`
	Python             string `json:"python"`
	NumPy              string `json:"numpy"`
}

type configInfo struct {
	MinPixels         *int      `json:"min_pixels"`
	MaxPixels         *int      `json:"max_pixels"`
	PatchSize         *int      `json:"patch_size"`
	MergeSize         *int      `json:"merge_size"`
	TemporalPatchSize *int      `json:"temporal_patch_size"`
	RescaleFactor     *float64  `json:"rescale_factor"`
	ImageMean         []float64 `json:"image_mean"`
	ImageStd          []float64 `json:"image_std"`
	Resample          string    `json:"resample"`
}

type diffStats struct {
	MaxAbs         *float64 `json:"max_abs"`
	MeanAbs        *float64 `json:"mean_abs"`
	RMSE           *float64 `json:"rmse"`
	Cosine         *float64 `json:"cosine"`
	ExactValueRate *float64 `json:"exact_value_rate"`
}

type caseReport struct {
	Path                                 string     `json:"path"`
	IsFixture                            *bool      `json:"is_fixture"`
	SourceSHA256                         string     `json:"source_sha256"`
	Width                                *int       `json:"width"`
	Height                               *int       `json:"height"`
	GridTHW                              []int      `json:"grid_thw"`
	PixelShape                           []int      `json:"pixel_shape"`
	ShapeMatch                           *bool      `json:"shape_match"`
	GoPixelSHA256                        string     `json:"go_pixel_sha256"`
	PillowContractPixelSHA256            string     `json:"pillow_contract_pixel_sha256"`
	PillowContractExactMatch             *bool      `json:"pillow_contract_exact_match"`
	GoDecodeIsolatedDiffVsPillowContract *diffStats `json:"go_decode_isolated_diff_vs_pillow_contract"`
	GoWholePipelineDiffVsPillowContract  *diffStats `json:"go_whole_pipeline_diff_vs_pillow_contract"`
	HFDefaultPixelSHA256                 string     `json:"hf_default_pixel_sha256"`
	HFDefaultByteMatch                   *bool      `json:"hf_default_byte_match"`
	HFDefaultWholePipelineDiff           *diffStats `json:"hf_default_whole_pipeline_diff"`
	DecodeIsolatedShapeMatch             *bool      `json:"decode_isolated_shape_match"`
	HFDefaultDecodeIsolatedDiff          *diffStats `json:"hf_default_decode_isolated_diff"`
}

type fixtureEntry struct {
	Path                   string `json:"path"`
	GoEqualsPillowContract *bool  `json:"go_equals_pillow_contract"`
	GoEqualsHFDefault      *bool  `json:"go_equals_hf_default"`
}

type summaryInfo struct {
	Cases                        *int     `json:"cases"`
	Fixtures                     *int     `json:"fixtures"`
	RealBenchImages              *int     `json:"real_bench_images"`
	ShapeAndGridMatches          *int     `json:"shape_and_grid_matches"`
	PillowContractExactMatches   *int     `json:"pillow_contract_exact_matches"`
	FixtureHFDefaultExactMatches *int     `json:"fixture_hf_default_exact_matches"`
	HFWholeMaxAbs                *float64 `json:"hf_default_whole_pipeline_max_abs"`
	HFWholeMaxMeanAbs            *float64 `json:"hf_default_whole_pipeline_max_mean_abs"`
	HFWholeMinCosine             *float64 `json:"hf_default_whole_pipeline_min_cosine"`
	GoWholeMaxAbs                *float64 `json:"go_whole_pipeline_vs_pillow_max_abs"`
	GoWholeMaxMeanAbs            *float64 `json:"go_whole_pipeline_vs_pillow_max_mean_abs"`
	GoWholeMinCosine             *float64 `json:"go_whole_pipeline_vs_pillow_min_cosine"`
	HFIsolatedMaxAbs             *float64 `json:"hf_default_decode_isolated_max_abs"`
	HFIsolatedMaxMeanAbs         *float64 `json:"hf_default_decode_isolated_max_mean_abs"`
	AllShapesAndPillowExact      *bool    `json:"all_shapes_and_pillow_contract_exact"`
}

type decisionInfo struct {
	GoPipelineChanged       *bool  `json:"go_pipeline_changed"`
	PillowContractByteExact *bool  `json:"pillow_contract_byte_exact"`
	ShapeContractExact      *bool  `json:"shape_contract_exact"`
	OfficialHFDefaultExact  *bool  `json:"official_hf_default_byte_exact"`
	Rationale               string `json:"rationale"`
	Tolerance               string `json:"tolerance"`
}

type parityReport struct {
	SchemaVersion  string         `json:"schema_version"`
	Tool           string         `json:"tool"`
	GoTool         string         `json:"go_tool"`
	Manifest       string         `json:"manifest"`
	ManifestSHA256 string         `json:"manifest_sha256"`
	Reference      referenceInfo  `json:"reference"`
	Config         configInfo     `json:"config"`
	Summary        summaryInfo    `json:"summary"`
	Decision       decisionInfo   `json:"decision"`
	Fixtures       []fixtureEntry `json:"fixtures"`
	Cases          []caseReport   `json:"cases"`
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

func validateDiffStats(name string, s *diffStats) error {
	if s == nil {
		return fmt.Errorf("%s is missing", name)
	}
	if _, err := requireRange(name+".max_abs", s.MaxAbs, 0, 4); err != nil {
		return err
	}
	if _, err := requireRange(name+".mean_abs", s.MeanAbs, 0, 4); err != nil {
		return err
	}
	if _, err := requireRange(name+".rmse", s.RMSE, 0, 4); err != nil {
		return err
	}
	if _, err := requireRange(name+".cosine", s.Cosine, -1-1e-9, 1+1e-9); err != nil {
		return err
	}
	if _, err := requireRange(name+".exact_value_rate", s.ExactValueRate, 0, 1); err != nil {
		return err
	}
	return nil
}

func requireZeroStats(name string, s *diffStats) error {
	if err := validateDiffStats(name, s); err != nil {
		return err
	}
	for field, v := range map[string]*float64{
		"max_abs": s.MaxAbs, "mean_abs": s.MeanAbs, "rmse": s.RMSE,
	} {
		if v == nil || *v != 0 {
			return fmt.Errorf("%s.%s must be 0 for byte-exact Pillow contract parity", name, field)
		}
	}
	if s.ExactValueRate == nil || *s.ExactValueRate != 1 {
		return fmt.Errorf("%s.exact_value_rate must be 1 for byte-exact Pillow contract parity", name)
	}
	return nil
}

func nearlyEqual(a, b float64) bool {
	scale := math.Max(1, math.Max(math.Abs(a), math.Abs(b)))
	return math.Abs(a-b) <= 1e-9*scale
}

func boolVal(name string, p *bool) (bool, error) {
	if p == nil {
		return false, fmt.Errorf("%s is missing", name)
	}
	return *p, nil
}

func intVal(name string, p *int) (int, error) {
	if p == nil {
		return 0, fmt.Errorf("%s is missing", name)
	}
	return *p, nil
}

func validateReport(r *parityReport, maxHFMeanAbs, minHFCosine, maxHFIsolatedAbs float64) error {
	if r.SchemaVersion != expectedSchema {
		return fmt.Errorf("schema_version=%q want %q", r.SchemaVersion, expectedSchema)
	}
	if r.Tool != expectedTool {
		return fmt.Errorf("tool=%q want %q", r.Tool, expectedTool)
	}
	if r.GoTool != expectedGoTool {
		return fmt.Errorf("go_tool=%q want %q", r.GoTool, expectedGoTool)
	}
	if strings.TrimSpace(r.Manifest) == "" {
		return errors.New("manifest must be non-empty")
	}
	if !sha256Pattern.MatchString(r.ManifestSHA256) {
		return fmt.Errorf("manifest_sha256=%q must be 64 lowercase hex characters", r.ManifestSHA256)
	}
	for name, val := range map[string]string{
		"reference.design_contract":      r.Reference.DesignContract,
		"reference.hf_processor":         r.Reference.HFProcessor,
		"reference.hf_processor_backend": r.Reference.HFProcessorBackend,
		"reference.python":               r.Reference.Python,
		"reference.numpy":                r.Reference.NumPy,
	} {
		if strings.TrimSpace(val) == "" {
			return fmt.Errorf("%s must be non-empty", name)
		}
	}
	for name, p := range map[string]*int{
		"config.min_pixels":          r.Config.MinPixels,
		"config.max_pixels":          r.Config.MaxPixels,
		"config.patch_size":          r.Config.PatchSize,
		"config.merge_size":          r.Config.MergeSize,
		"config.temporal_patch_size": r.Config.TemporalPatchSize,
	} {
		v, err := intVal(name, p)
		if err != nil {
			return err
		}
		if v <= 0 {
			return fmt.Errorf("%s must be positive", name)
		}
	}
	if r.Config.RescaleFactor == nil || *r.Config.RescaleFactor <= 0 || math.IsNaN(*r.Config.RescaleFactor) || math.IsInf(*r.Config.RescaleFactor, 0) {
		return errors.New("config.rescale_factor must be positive and finite")
	}
	if len(r.Config.ImageMean) == 0 || len(r.Config.ImageMean) != len(r.Config.ImageStd) {
		return errors.New("config.image_mean/image_std must be non-empty and equal length")
	}
	if strings.TrimSpace(r.Config.Resample) == "" {
		return errors.New("config.resample must be non-empty")
	}
	if r.Decision.GoPipelineChanged == nil {
		return errors.New("decision.go_pipeline_changed is missing")
	}
	if *r.Decision.GoPipelineChanged {
		return errors.New("decision.go_pipeline_changed is true; re-baseline parity evidence before gating")
	}
	if strings.TrimSpace(r.Decision.Rationale) == "" || strings.TrimSpace(r.Decision.Tolerance) == "" {
		return errors.New("decision.rationale and decision.tolerance must be non-empty")
	}
	if len(r.Cases) == 0 {
		return errors.New("cases is empty")
	}
	seen := map[string]struct{}{}
	fixtureCases := map[string]caseReport{}
	for i, c := range r.Cases {
		prefix := fmt.Sprintf("cases[%d]", i)
		if strings.TrimSpace(c.Path) == "" {
			return fmt.Errorf("%s.path is empty", prefix)
		}
		if _, dup := seen[c.Path]; dup {
			return fmt.Errorf("%s.path duplicates %q", prefix, c.Path)
		}
		seen[c.Path] = struct{}{}
		isFixture, err := boolVal(prefix+".is_fixture", c.IsFixture)
		if err != nil {
			return err
		}
		if isFixture != strings.HasPrefix(c.Path, "tools/vlm_m1/fixtures/") {
			return fmt.Errorf("%s.is_fixture=%t inconsistent with path", prefix, isFixture)
		}
		if isFixture {
			fixtureCases[c.Path] = c
		}
		for _, field := range []string{
			"source_sha256:" + c.SourceSHA256,
			"go_pixel_sha256:" + c.GoPixelSHA256,
			"pillow_contract_pixel_sha256:" + c.PillowContractPixelSHA256,
			"hf_default_pixel_sha256:" + c.HFDefaultPixelSHA256,
		} {
			parts := strings.SplitN(field, ":", 2)
			if !sha256Pattern.MatchString(parts[1]) {
				return fmt.Errorf("%s.%s=%q must be 64 lowercase hex characters", prefix, parts[0], parts[1])
			}
		}
		w, err := intVal(prefix+".width", c.Width)
		if err != nil {
			return err
		}
		h, err := intVal(prefix+".height", c.Height)
		if err != nil {
			return err
		}
		if w <= 0 || h <= 0 {
			return fmt.Errorf("%s width/height must be positive", prefix)
		}
		if len(c.GridTHW) != 3 || c.GridTHW[0] != 1 || c.GridTHW[1] <= 0 || c.GridTHW[2] <= 0 {
			return fmt.Errorf("%s.grid_thw=%v must be [1,h,w] with positive h/w", prefix, c.GridTHW)
		}
		if len(c.PixelShape) != 2 || c.PixelShape[0] != c.GridTHW[1]*c.GridTHW[2] || c.PixelShape[1] <= 0 {
			return fmt.Errorf("%s.pixel_shape=%v must be [grid_h*grid_w, features]", prefix, c.PixelShape)
		}
		shapeOK, err := boolVal(prefix+".shape_match", c.ShapeMatch)
		if err != nil {
			return err
		}
		pillowOK, err := boolVal(prefix+".pillow_contract_exact_match", c.PillowContractExactMatch)
		if err != nil {
			return err
		}
		if !pillowOK {
			return fmt.Errorf("%s.pillow_contract_exact_match must be true", prefix)
		}
		if err := requireZeroStats(prefix+".go_decode_isolated_diff_vs_pillow_contract", c.GoDecodeIsolatedDiffVsPillowContract); err != nil {
			return err
		}
		if err := validateDiffStats(prefix+".go_whole_pipeline_diff_vs_pillow_contract", c.GoWholePipelineDiffVsPillowContract); err != nil {
			return err
		}
		hfByte, err := boolVal(prefix+".hf_default_byte_match", c.HFDefaultByteMatch)
		if err != nil {
			return err
		}
		if isFixture && !hfByte {
			return fmt.Errorf("%s fixture must be byte-exact vs HF default processor", prefix)
		}
		if err := validateDiffStats(prefix+".hf_default_whole_pipeline_diff", c.HFDefaultWholePipelineDiff); err != nil {
			return err
		}
		isoShape, err := boolVal(prefix+".decode_isolated_shape_match", c.DecodeIsolatedShapeMatch)
		if err != nil {
			return err
		}
		if !shapeOK || !isoShape {
			return fmt.Errorf("%s shape/grid must match both direct and decode-isolated pipelines", prefix)
		}
		if err := validateDiffStats(prefix+".hf_default_decode_isolated_diff", c.HFDefaultDecodeIsolatedDiff); err != nil {
			return err
		}
	}
	if len(r.Fixtures) != len(fixtureCases) {
		return fmt.Errorf("fixtures has %d entries, want %d", len(r.Fixtures), len(fixtureCases))
	}
	for i, f := range r.Fixtures {
		prefix := fmt.Sprintf("fixtures[%d]", i)
		c, ok := fixtureCases[f.Path]
		if !ok {
			return fmt.Errorf("%s.path=%q not found among fixture cases", prefix, f.Path)
		}
		eqPillow, err := boolVal(prefix+".go_equals_pillow_contract", f.GoEqualsPillowContract)
		if err != nil {
			return err
		}
		eqHF, err := boolVal(prefix+".go_equals_hf_default", f.GoEqualsHFDefault)
		if err != nil {
			return err
		}
		if !eqPillow || !eqHF {
			return fmt.Errorf("%s must be byte-exact for Pillow contract and HF default", prefix)
		}
		if c.PillowContractPixelSHA256 != c.GoPixelSHA256 || c.HFDefaultPixelSHA256 != c.GoPixelSHA256 {
			return fmt.Errorf("%s hashes inconsistent with fixture case %q", prefix, f.Path)
		}
	}

	// Derive all summary fields from cases.
	wantShape, wantPillow, wantFixtureHF := 0, 0, 0
	var hfWholeMaxAbs, hfWholeMaxMeanAbs, hfWholeMinCos float64
	var goWholeMaxAbs, goWholeMaxMeanAbs, goWholeMinCos float64
	var hfIsoMaxAbs, hfIsoMaxMeanAbs float64
	for i, c := range r.Cases {
		prefix := fmt.Sprintf("cases[%d]", i)
		if *c.ShapeMatch {
			wantShape++
		}
		if *c.PillowContractExactMatch {
			wantPillow++
		}
		if *c.IsFixture && *c.HFDefaultByteMatch {
			wantFixtureHF++
		}
		hwMax, _ := requireFinite(prefix+".hf_default_whole_pipeline_diff.max_abs", c.HFDefaultWholePipelineDiff.MaxAbs)
		hwMean, _ := requireFinite(prefix+".hf_default_whole_pipeline_diff.mean_abs", c.HFDefaultWholePipelineDiff.MeanAbs)
		hwCos, _ := requireFinite(prefix+".hf_default_whole_pipeline_diff.cosine", c.HFDefaultWholePipelineDiff.Cosine)
		gwMax, _ := requireFinite(prefix+".go_whole_pipeline_diff_vs_pillow_contract.max_abs", c.GoWholePipelineDiffVsPillowContract.MaxAbs)
		gwMean, _ := requireFinite(prefix+".go_whole_pipeline_diff_vs_pillow_contract.mean_abs", c.GoWholePipelineDiffVsPillowContract.MeanAbs)
		gwCos, _ := requireFinite(prefix+".go_whole_pipeline_diff_vs_pillow_contract.cosine", c.GoWholePipelineDiffVsPillowContract.Cosine)
		hiMax, _ := requireFinite(prefix+".hf_default_decode_isolated_diff.max_abs", c.HFDefaultDecodeIsolatedDiff.MaxAbs)
		hiMean, _ := requireFinite(prefix+".hf_default_decode_isolated_diff.mean_abs", c.HFDefaultDecodeIsolatedDiff.MeanAbs)
		if i == 0 || hwMax > hfWholeMaxAbs {
			hfWholeMaxAbs = hwMax
		}
		if hwMean > hfWholeMaxMeanAbs {
			hfWholeMaxMeanAbs = hwMean
		}
		if i == 0 || hwCos < hfWholeMinCos {
			hfWholeMinCos = hwCos
		}
		if i == 0 || gwMax > goWholeMaxAbs {
			goWholeMaxAbs = gwMax
		}
		if gwMean > goWholeMaxMeanAbs {
			goWholeMaxMeanAbs = gwMean
		}
		if i == 0 || gwCos < goWholeMinCos {
			goWholeMinCos = gwCos
		}
		if hiMax > hfIsoMaxAbs {
			hfIsoMaxAbs = hiMax
		}
		if hiMean > hfIsoMaxMeanAbs {
			hfIsoMaxMeanAbs = hiMean
		}
	}
	realCases := len(r.Cases) - len(fixtureCases)
	checkInt := func(name string, got *int, want int) error {
		v, err := intVal(name, got)
		if err != nil {
			return err
		}
		if v != want {
			return fmt.Errorf("%s=%d does not match cases-derived %d", name, v, want)
		}
		return nil
	}
	for name, pair := range map[string]struct {
		got  *int
		want int
	}{
		"summary.cases":                            {r.Summary.Cases, len(r.Cases)},
		"summary.fixtures":                         {r.Summary.Fixtures, len(fixtureCases)},
		"summary.real_bench_images":                {r.Summary.RealBenchImages, realCases},
		"summary.shape_and_grid_matches":           {r.Summary.ShapeAndGridMatches, wantShape},
		"summary.pillow_contract_exact_matches":    {r.Summary.PillowContractExactMatches, wantPillow},
		"summary.fixture_hf_default_exact_matches": {r.Summary.FixtureHFDefaultExactMatches, wantFixtureHF},
	} {
		if err := checkInt(name, pair.got, pair.want); err != nil {
			return err
		}
	}
	checkFloat := func(name string, got *float64, want float64) error {
		v, err := requireFinite(name, got)
		if err != nil {
			return err
		}
		if !nearlyEqual(v, want) {
			return fmt.Errorf("%s=%g does not match cases-derived %g", name, v, want)
		}
		return nil
	}
	for name, pair := range map[string]struct {
		got  *float64
		want float64
	}{
		"summary.hf_default_whole_pipeline_max_abs":        {r.Summary.HFWholeMaxAbs, hfWholeMaxAbs},
		"summary.hf_default_whole_pipeline_max_mean_abs":   {r.Summary.HFWholeMaxMeanAbs, hfWholeMaxMeanAbs},
		"summary.hf_default_whole_pipeline_min_cosine":     {r.Summary.HFWholeMinCosine, hfWholeMinCos},
		"summary.go_whole_pipeline_vs_pillow_max_abs":      {r.Summary.GoWholeMaxAbs, goWholeMaxAbs},
		"summary.go_whole_pipeline_vs_pillow_max_mean_abs": {r.Summary.GoWholeMaxMeanAbs, goWholeMaxMeanAbs},
		"summary.go_whole_pipeline_vs_pillow_min_cosine":   {r.Summary.GoWholeMinCosine, goWholeMinCos},
		"summary.hf_default_decode_isolated_max_abs":       {r.Summary.HFIsolatedMaxAbs, hfIsoMaxAbs},
		"summary.hf_default_decode_isolated_max_mean_abs":  {r.Summary.HFIsolatedMaxMeanAbs, hfIsoMaxMeanAbs},
	} {
		if err := checkFloat(name, pair.got, pair.want); err != nil {
			return err
		}
	}
	wantAllExact := wantShape == len(r.Cases) && wantPillow == len(r.Cases)
	if wantAllExact {
		// all cases expected to satisfy shape + Pillow contract parity
	} else {
		return fmt.Errorf("shape/pillow contract exact matches %d/%d, want all cases", wantPillow, len(r.Cases))
	}
	gotAll, err := boolVal("summary.all_shapes_and_pillow_contract_exact", r.Summary.AllShapesAndPillowExact)
	if err != nil {
		return err
	}
	if gotAll != wantAllExact {
		return fmt.Errorf("summary.all_shapes_and_pillow_contract_exact=%t want %t", gotAll, wantAllExact)
	}
	if r.Decision.PillowContractByteExact == nil || r.Decision.ShapeContractExact == nil || r.Decision.OfficialHFDefaultExact == nil {
		return errors.New("decision parity booleans are missing")
	}
	if *r.Decision.PillowContractByteExact != (wantPillow == len(r.Cases)) {
		return errors.New("decision.pillow_contract_byte_exact inconsistent with cases")
	}
	if *r.Decision.ShapeContractExact != (wantShape == len(r.Cases)) {
		return errors.New("decision.shape_contract_exact inconsistent with cases")
	}
	allHF := true
	for _, c := range r.Cases {
		if !*c.HFDefaultByteMatch {
			allHF = false
			break
		}
	}
	if *r.Decision.OfficialHFDefaultExact != allHF {
		return errors.New("decision.official_hf_default_byte_exact inconsistent with cases")
	}
	if hfWholeMaxMeanAbs > maxHFMeanAbs {
		return fmt.Errorf("summary.hf_default_whole_pipeline_max_mean_abs=%g exceeds tolerance %g", hfWholeMaxMeanAbs, maxHFMeanAbs)
	}
	if hfWholeMinCos < minHFCosine {
		return fmt.Errorf("summary.hf_default_whole_pipeline_min_cosine=%g below tolerance %g", hfWholeMinCos, minHFCosine)
	}
	if hfIsoMaxAbs > maxHFIsolatedAbs {
		return fmt.Errorf("summary.hf_default_decode_isolated_max_abs=%g exceeds tolerance %g", hfIsoMaxAbs, maxHFIsolatedAbs)
	}
	return nil
}

func validateFile(path string, maxHFMeanAbs, minHFCosine, maxHFIsolatedAbs float64) (*parityReport, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read report: %w", err)
	}
	var r parityReport
	if err := json.Unmarshal(data, &r); err != nil {
		return nil, fmt.Errorf("parse JSON: %w", err)
	}
	if err := validateReport(&r, maxHFMeanAbs, minHFCosine, maxHFIsolatedAbs); err != nil {
		return nil, err
	}
	return &r, nil
}

func run(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("preprocesscheck", flag.ContinueOnError)
	fs.SetOutput(stderr)
	maxMean := fs.Float64("max-hf-mean-abs", defaultMaxHFMeanAbs, "maximum allowed summary.hf_default_whole_pipeline_max_mean_abs (normalized)")
	minCos := fs.Float64("min-hf-cosine", defaultMinHFCosine, "minimum allowed summary.hf_default_whole_pipeline_min_cosine")
	maxIso := fs.Float64("max-hf-isolated-abs", defaultMaxHFIsolatedAbs, "maximum allowed summary.hf_default_decode_isolated_max_abs (normalized)")
	fs.Usage = func() {
		fmt.Fprintf(stderr, "usage: preprocesscheck [-max-hf-mean-abs FLOAT] [-min-hf-cosine FLOAT] [-max-hf-isolated-abs FLOAT] REPORT...\n")
		fs.PrintDefaults()
	}
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if *maxMean <= 0 || math.IsNaN(*maxMean) || math.IsInf(*maxMean, 0) {
		fmt.Fprintln(stderr, "preprocesscheck: -max-hf-mean-abs must be a positive finite number")
		return 2
	}
	if *minCos <= 0 || *minCos > 1 || math.IsNaN(*minCos) || math.IsInf(*minCos, 0) {
		fmt.Fprintln(stderr, "preprocesscheck: -min-hf-cosine must be in (0,1]")
		return 2
	}
	if *maxIso <= 0 || math.IsNaN(*maxIso) || math.IsInf(*maxIso, 0) {
		fmt.Fprintln(stderr, "preprocesscheck: -max-hf-isolated-abs must be a positive finite number")
		return 2
	}
	paths := fs.Args()
	if len(paths) == 0 {
		fs.Usage()
		return 2
	}
	passed, failed := 0, 0
	for _, path := range paths {
		report, err := validateFile(path, *maxMean, *minCos, *maxIso)
		if err != nil {
			failed++
			fmt.Fprintf(stderr, "FAIL %s: %v\n", path, err)
			continue
		}
		passed++
		fmt.Fprintf(stdout, "OK   %s schema=%s cases=%d fixtures=%d hf_whole_max_mean_abs=%.8f hf_whole_min_cosine=%.9f hf_isolated_max_abs=%.8f\n",
			path, report.SchemaVersion, len(report.Cases), len(report.Fixtures),
			*report.Summary.HFWholeMaxMeanAbs, *report.Summary.HFWholeMinCosine, *report.Summary.HFIsolatedMaxAbs)
	}
	fmt.Fprintf(stdout, "preprocesscheck: validated %d report(s): passed=%d failed=%d require_hf_mean_abs<=%g require_hf_cosine>=%g require_hf_isolated_max_abs<=%g\n",
		len(paths), passed, failed, *maxMean, *minCos, *maxIso)
	if failed > 0 {
		return 1
	}
	return 0
}

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}
