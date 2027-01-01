// Command opencvpreprocesscheck validates the frozen Phase 54 OpenCV
// preprocessing parity report and its source manifest. It is pure Go and does
// not require Python, OpenCV, ONNX Runtime, or model weights.
package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"strings"
	"time"
)

const (
	reportSchema      = "m54-opencv-preprocess-parity-v1"
	reportPathDefault = "tools/vlm_m54/out/phase54_opencv_preprocess_parity.json"
	sourcePathDefault = "tools/vlm_m54/out/phase54_source_manifest.txt"
	runnerPrefix      = "opencvpreprocesscheck:"

	reportSHA256 = "89fd8d02db3c377ca27021cc8a4b9dfd55bc1ae769672009d9d7958a3e48fea7"
	reportBytes  = 34049

	manifestPath = "models/vlm/wevisone-vl-2b-onnx/manifest.json"
	manifestSHA  = "671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188"

	goToolSourceSHA = "6d982abdad0253e465ec0d937b0f845d0d39111c07787372e928da8ea4ba7dc3"

	sourceManifestSchema   = "phase54-opencv-preprocess-parity-source-manifest-v1"
	sourceManifestRoots    = "vision/vlm,tools/vlm_m54"
	sourceManifestSuffixes = ".go,.py"
	sourceManifestAgg      = "ce3dac99679705da6192384b2fc5529a63f3761b939af3657e8ed25f7ddbabd0"
	sourceManifestFiles    = 77
	sourceManifestLines    = 24527

	expectedCases        = 21
	expectedRepoFixtures = 9
	expectedBenchCases   = 12
	expectedExactMatches = 8
	toleranceMaxAbs      = 0.6
	toleranceMaxMeanAbs  = 0.05
	toleranceMinCosine   = 0.995
)

type reference struct {
	OpenCV              string `json:"opencv"`
	Python              string `json:"python"`
	CV2                 string `json:"cv2"`
	Numpy               string `json:"numpy"`
	OpenCVInterpolation string `json:"opencv_interpolation"`
	ByteExactScope      string `json:"byte_exact_scope"`
}

type config struct {
	MinPixels         int       `json:"min_pixels"`
	MaxPixels         int       `json:"max_pixels"`
	PatchSize         int       `json:"patch_size"`
	MergeSize         int       `json:"merge_size"`
	TemporalPatchSize int       `json:"temporal_patch_size"`
	RescaleFactor     float64   `json:"rescale_factor"`
	ImageMean         []float64 `json:"image_mean"`
	ImageStd          []float64 `json:"image_std"`
	Resample          string    `json:"resample"`
	SmartResizeFactor int       `json:"smart_resize_factor"`
}

type summary struct {
	Cases                                 int     `json:"cases"`
	RepoFixtureCases                      int     `json:"repo_fixture_cases"`
	Bench200JPEGCases                     int     `json:"bench200_jpeg_cases"`
	ShapeAndGridMatches                   int     `json:"shape_and_grid_matches"`
	OpenCVWholePipelineExactMatches       int     `json:"opencv_whole_pipeline_exact_matches"`
	OpenCVDecodeIsolatedExactMatches      int     `json:"opencv_decode_isolated_exact_matches"`
	RepoFixtureWholePipelineExactMatches  int     `json:"repo_fixture_whole_pipeline_exact_matches"`
	RepoFixtureDecodeIsolatedExactMatches int     `json:"repo_fixture_decode_isolated_exact_matches"`
	Bench200WholePipelineExactMatches     int     `json:"bench200_whole_pipeline_exact_matches"`
	Bench200DecodeIsolatedExactMatches    int     `json:"bench200_decode_isolated_exact_matches"`
	GoWholeVsOpenCVMaxAbs                 float64 `json:"go_whole_vs_opencv_max_abs"`
	GoWholeVsOpenCVMaxMeanAbs             float64 `json:"go_whole_vs_opencv_max_mean_abs"`
	GoWholeVsOpenCVMinCosine              float64 `json:"go_whole_vs_opencv_min_cosine"`
	GoDecodeIsolatedVsOpenCVMaxAbs        float64 `json:"go_decode_isolated_vs_opencv_max_abs"`
	GoDecodeIsolatedVsOpenCVMaxMeanAbs    float64 `json:"go_decode_isolated_vs_opencv_max_mean_abs"`
	GoDecodeIsolatedVsOpenCVMinCosine     float64 `json:"go_decode_isolated_vs_opencv_min_cosine"`
	AllShapesAndGridMatch                 bool    `json:"all_shapes_and_grid_match"`
}

type tolerance struct {
	MaxAbs     float64 `json:"max_abs"`
	MaxMeanAbs float64 `json:"max_mean_abs"`
	MinCosine  float64 `json:"min_cosine"`
}

type decision struct {
	GoPipelineChanged                   bool   `json:"go_pipeline_changed"`
	ShapeContractExact                  bool   `json:"shape_contract_exact"`
	OpenCVDecodeIsolatedTolerancePassed bool   `json:"opencv_decode_isolated_tolerance_passed"`
	OpenCVWholePipelineTolerancePassed  bool   `json:"opencv_whole_pipeline_tolerance_passed"`
	ByteExactOnlyWhenResizeIsIdentity   bool   `json:"byte_exact_only_when_resize_is_identity"`
	Rationale                           string `json:"rationale"`
}

type fixture struct {
	Path                         string `json:"path"`
	SourceSHA256                 string `json:"source_sha256"`
	Width                        int    `json:"width"`
	Height                       int    `json:"height"`
	OpenCVGridTHW                [3]int `json:"opencv_grid_thw"`
	OpenCVPixelShape             [2]int `json:"opencv_pixel_shape"`
	GoEqualsOpenCVWholePipeline  bool   `json:"go_equals_opencv_whole_pipeline"`
	GoEqualsOpenCVDecodeIsolated bool   `json:"go_equals_opencv_decode_isolated"`
}

type diffStats struct {
	MaxAbs         float64 `json:"max_abs"`
	MeanAbs        float64 `json:"mean_abs"`
	RMSE           float64 `json:"rmse"`
	Cosine         float64 `json:"cosine"`
	ExactValueRate float64 `json:"exact_value_rate"`
}

type caseRecord struct {
	Path                           string    `json:"path"`
	Stratum                        string    `json:"stratum"`
	IsRepoFixture                  bool      `json:"is_repo_fixture"`
	SourceSHA256                   string    `json:"source_sha256"`
	Width                          int       `json:"width"`
	Height                         int       `json:"height"`
	ResizedWidth                   int       `json:"resized_width"`
	ResizedHeight                  int       `json:"resized_height"`
	GridTHW                        [3]int    `json:"grid_thw"`
	PixelShape                     [2]int    `json:"pixel_shape"`
	ShapeMatch                     bool      `json:"shape_match"`
	OpenCVPixelSHA256              string    `json:"opencv_pixel_sha256"`
	OpenCVDecodedPNGSHA256         string    `json:"opencv_decoded_png_sha256"`
	GoWholePixelSHA256             string    `json:"go_whole_pixel_sha256"`
	OpenCVWholeExactMatch          bool      `json:"opencv_whole_exact_match"`
	GoDecodeIsolatedPixelSHA256    string    `json:"go_decode_isolated_pixel_sha256"`
	OpenCVDecodeIsolatedExactMatch bool      `json:"opencv_decode_isolated_exact_match"`
	GoWholeDiffVsOpenCV            diffStats `json:"go_whole_diff_vs_opencv"`
	GoDecodeIsolatedDiffVsOpenCV   diffStats `json:"go_decode_isolated_diff_vs_opencv"`
}

type report struct {
	SchemaVersion      string       `json:"schema_version"`
	Tool               string       `json:"tool"`
	GoTool             string       `json:"go_tool"`
	GoToolSourceSHA256 string       `json:"go_tool_source_sha256"`
	Manifest           string       `json:"manifest"`
	ManifestSHA256     string       `json:"manifest_sha256"`
	Reference          reference    `json:"reference"`
	Config             config       `json:"config"`
	Summary            summary      `json:"summary"`
	Tolerance          tolerance    `json:"tolerance"`
	Decision           decision     `json:"decision"`
	Fixtures           []fixture    `json:"fixtures"`
	Cases              []caseRecord `json:"cases"`
	GeneratedAt        string       `json:"generated_at"`
}

var expectedFixtureHashes = map[string]string{
	"tools/vlm_m1/fixtures/images/blank_empty_320x192.png":      "4299af5957882f6ebe16ca94ed5121fc8017c932d067ed9a1774ed08537696ab",
	"tools/vlm_m1/fixtures/images/extreme_wide_1024x96.png":     "ff78fcdc673eb478f549b8a09e402df92b7808629fc0416b040852eb7390ac94",
	"tools/vlm_m1/fixtures/images/multi_5obj_480x480.png":       "4178b1726772e1d9821888cefa7e07afe96e8bbe214937917456a9b3c48233b6",
	"tools/vlm_m1/fixtures/images/no_match_unicorn_384x384.png": "aa091740a2e70074bc9dfff7c793b76ed684b1b397723ca351b3c8e8e214e821",
	"tools/vlm_m1/fixtures/images/ocr_chinese_512x256.png":      "d1a3462a8bcd3b88a34bc4bd2cdbc574dbeaa15d40c62d57de3b1101f9a86f75",
	"tools/vlm_m1/fixtures/images/square_1to1_1obj.png":         "1eac5098e11f92c90a8f7f6d60ca78968d47b1a2355641844bfc5a908a31a3ff",
	"tools/vlm_m1/fixtures/images/tall_1obj_320x640.png":        "e9720db7ce653ad66fbc7408dac55af3acf63396ce527207358712f704ebb38b",
	"tools/vlm_m1/fixtures/images/wide_2obj_640x320.png":        "d8be0c05fe7d39e1b807618befa7b08ea5f1f79b6fd3bcae71cfe85cc7648747",
	"tools/vlm_m39/qwen3vl4bprofile/fixtures/small_96x64.png":   "c5d4fa12c6cbdd8d6b005c2d1cce889ff589decfe3979760a34de2c5106beb3e",
}

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

func run(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("opencvpreprocesscheck", flag.ContinueOnError)
	fs.SetOutput(stderr)
	reportPath := fs.String("report", reportPathDefault, "frozen Phase 54 parity report JSON")
	expectedSHA := fs.String("expected-sha256", reportSHA256, "expected frozen report SHA-256")
	sourcePath := fs.String("source-manifest", sourcePathDefault, "Phase 54 source manifest (empty to skip)")
	repoRoot := fs.String("repo-root", "", "repository root for source manifest file verification")
	manifestPathFlag := fs.String("manifest", "", "optional model manifest.json for provenance binding")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if fs.NArg() != 0 {
		fmt.Fprintf(stderr, "%s unexpected positional arguments: %v\n", runnerPrefix, fs.Args())
		return 2
	}
	raw, err := os.ReadFile(*reportPath)
	if err != nil {
		fmt.Fprintf(stderr, "%s read report: %v\n", runnerPrefix, err)
		return 1
	}
	rep, err := validateFrozenBytes(raw, *expectedSHA)
	if err != nil {
		fmt.Fprintf(stderr, "%s %v\n", runnerPrefix, err)
		return 1
	}
	if *manifestPathFlag != "" {
		mraw, err := os.ReadFile(*manifestPathFlag)
		if err != nil {
			fmt.Fprintf(stderr, "%s read manifest: %v\n", runnerPrefix, err)
			return 1
		}
		sum := sha256.Sum256(mraw)
		got := hex.EncodeToString(sum[:])
		if got != manifestSHA || rep.ManifestSHA256 != manifestSHA {
			fmt.Fprintf(stderr, "%s manifest sha256=%s want frozen %s\n", runnerPrefix, got, manifestSHA)
			return 1
		}
	}
	if *sourcePath != "" {
		if err := validateSourceManifestFile(*sourcePath, *repoRoot); err != nil {
			fmt.Fprintf(stderr, "%s %v\n", runnerPrefix, err)
			return 1
		}
	}
	sum := sha256.Sum256(raw)
	fmt.Fprintf(stdout, "%s OK report=%s sha256=%s source_manifest=%s\n", runnerPrefix, filepath.ToSlash(*reportPath), hex.EncodeToString(sum[:]), filepath.ToSlash(*sourcePath))
	return 0
}

func validateFrozenBytes(raw []byte, expectedSHA string) (*report, error) {
	if len(raw) != reportBytes {
		return nil, fmt.Errorf("frozen report bytes=%d want %d", len(raw), reportBytes)
	}
	if bytes.ContainsRune(raw, '\r') {
		return nil, errors.New("frozen report contains CR byte")
	}
	if len(raw) == 0 || raw[len(raw)-1] != '\n' {
		return nil, errors.New("frozen report must end with LF")
	}
	sum := sha256.Sum256(raw)
	got := hex.EncodeToString(sum[:])
	if got != reportSHA256 {
		return nil, fmt.Errorf("frozen report sha256=%s want %s", got, reportSHA256)
	}
	if expectedSHA != "" && expectedSHA != got {
		return nil, fmt.Errorf("report sha256=%s does not match expected-sha256=%s", got, expectedSHA)
	}
	rep, err := decodeStrictReport(raw)
	if err != nil {
		return nil, err
	}
	if err := validateReport(rep); err != nil {
		return nil, err
	}
	return rep, nil
}

func decodeStrictReport(raw []byte) (*report, error) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	var rep report
	if err := dec.Decode(&rep); err != nil {
		return nil, fmt.Errorf("decode report: %w", err)
	}
	var trailing any
	if err := dec.Decode(&trailing); err != io.EOF {
		return nil, errors.New("report has trailing JSON data")
	}
	return &rep, nil
}

func validateReport(r *report) error {
	if r.SchemaVersion != reportSchema {
		return fmt.Errorf("schema_version=%q want %q", r.SchemaVersion, reportSchema)
	}
	if r.Tool != "tools/vlm_m54/01_opencv_preprocess_parity.py" {
		return fmt.Errorf("tool=%q", r.Tool)
	}
	if r.GoTool != "tools/vlm_m54/prepsha" {
		return fmt.Errorf("go_tool=%q", r.GoTool)
	}
	if !isSHA256Hex(r.GoToolSourceSHA256) || r.GoToolSourceSHA256 != goToolSourceSHA {
		return fmt.Errorf("go_tool_source_sha256=%q want %s", r.GoToolSourceSHA256, goToolSourceSHA)
	}
	if r.Manifest != manifestPath {
		return fmt.Errorf("manifest=%q want %q", r.Manifest, manifestPath)
	}
	if r.ManifestSHA256 != manifestSHA {
		return fmt.Errorf("manifest_sha256=%q want %s", r.ManifestSHA256, manifestSHA)
	}
	if r.Reference.OpenCV != "cv2.imread(IMREAD_COLOR) BGR->RGB -> smart_resize -> cv2.resize(INTER_CUBIC) -> fused float32 (x-127.5)/127.5 normalize -> Qwen merge-block patch packing" {
		return fmt.Errorf("reference opencv=%q", r.Reference.OpenCV)
	}
	if r.Reference.Python != "3.10.11" || r.Reference.CV2 != "5.0.0" || r.Reference.Numpy != "2.2.6" {
		return fmt.Errorf("reference versions python=%q cv2=%q numpy=%q", r.Reference.Python, r.Reference.CV2, r.Reference.Numpy)
	}
	if r.Reference.OpenCVInterpolation != "INTER_CUBIC" {
		return fmt.Errorf("reference opencv_interpolation=%q", r.Reference.OpenCVInterpolation)
	}
	if r.Reference.ByteExactScope != "identity-resize cases only; resized OpenCV INTER_CUBIC cases are quantified by tolerance" {
		return fmt.Errorf("reference byte_exact_scope=%q", r.Reference.ByteExactScope)
	}
	if err := validateConfig(r.Config); err != nil {
		return err
	}
	if r.Tolerance.MaxAbs != toleranceMaxAbs || r.Tolerance.MaxMeanAbs != toleranceMaxMeanAbs || r.Tolerance.MinCosine != toleranceMinCosine {
		return fmt.Errorf("tolerance=%+v want max_abs=%g max_mean_abs=%g min_cosine=%g", r.Tolerance, toleranceMaxAbs, toleranceMaxMeanAbs, toleranceMinCosine)
	}
	if _, err := time.Parse(time.RFC3339, r.GeneratedAt); err != nil {
		return fmt.Errorf("generated_at=%q: %w", r.GeneratedAt, err)
	}
	if len(r.Cases) != expectedCases {
		return fmt.Errorf("cases=%d want %d", len(r.Cases), expectedCases)
	}
	if len(r.Fixtures) != expectedRepoFixtures {
		return fmt.Errorf("fixtures=%d want %d", len(r.Fixtures), expectedRepoFixtures)
	}
	computed, err := validateCases(r)
	if err != nil {
		return err
	}
	if err := compareSummary(r.Summary, computed); err != nil {
		return err
	}
	if r.Summary.Cases != expectedCases || r.Summary.RepoFixtureCases != expectedRepoFixtures || r.Summary.Bench200JPEGCases != expectedBenchCases {
		return fmt.Errorf("summary case counts=%d/%d/%d want %d/%d/%d", r.Summary.Cases, r.Summary.RepoFixtureCases, r.Summary.Bench200JPEGCases, expectedCases, expectedRepoFixtures, expectedBenchCases)
	}
	if r.Summary.ShapeAndGridMatches != expectedCases || !r.Summary.AllShapesAndGridMatch {
		return fmt.Errorf("shape/grid matches=%d all=%v want %d/true", r.Summary.ShapeAndGridMatches, r.Summary.AllShapesAndGridMatch, expectedCases)
	}
	if r.Summary.OpenCVWholePipelineExactMatches != expectedExactMatches || r.Summary.OpenCVDecodeIsolatedExactMatches != expectedExactMatches {
		return fmt.Errorf("exact matches whole=%d isolated=%d want %d", r.Summary.OpenCVWholePipelineExactMatches, r.Summary.OpenCVDecodeIsolatedExactMatches, expectedExactMatches)
	}
	if r.Summary.RepoFixtureWholePipelineExactMatches != expectedExactMatches || r.Summary.RepoFixtureDecodeIsolatedExactMatches != expectedExactMatches {
		return fmt.Errorf("repo fixture exact matches whole=%d isolated=%d want %d", r.Summary.RepoFixtureWholePipelineExactMatches, r.Summary.RepoFixtureDecodeIsolatedExactMatches, expectedExactMatches)
	}
	if r.Summary.Bench200WholePipelineExactMatches != 0 || r.Summary.Bench200DecodeIsolatedExactMatches != 0 {
		return fmt.Errorf("bench200 exact matches whole=%d isolated=%d want 0", r.Summary.Bench200WholePipelineExactMatches, r.Summary.Bench200DecodeIsolatedExactMatches)
	}
	if err := validateFixtures(r); err != nil {
		return err
	}
	if err := validateDecision(r); err != nil {
		return err
	}
	return nil
}

func validateConfig(c config) error {
	if c.MinPixels != 16384 || c.MaxPixels != 2073600 || c.PatchSize != 16 || c.MergeSize != 2 || c.TemporalPatchSize != 2 || c.SmartResizeFactor != 32 {
		return fmt.Errorf("config geometry=%+v", c)
	}
	if c.RescaleFactor != 0.00392156862745098 || c.Resample != "bicubic" {
		return fmt.Errorf("config rescale/resample=%g/%q", c.RescaleFactor, c.Resample)
	}
	for _, arr := range [][]float64{c.ImageMean, c.ImageStd} {
		if len(arr) != 3 || arr[0] != 0.5 || arr[1] != 0.5 || arr[2] != 0.5 {
			return fmt.Errorf("config mean/std=%v/%v", c.ImageMean, c.ImageStd)
		}
	}
	return nil
}

func validateCases(r *report) (summary, error) {
	var computed summary
	seen := make(map[string]bool, len(r.Cases))
	maxWholeAbs, maxWholeMean, minWholeCos := 0.0, 0.0, 1.0
	maxIsoAbs, maxIsoMean, minIsoCos := 0.0, 0.0, 1.0
	repoIdx := 0
	for i := range r.Cases {
		c := &r.Cases[i]
		if c.Path == "" || seen[c.Path] {
			return computed, fmt.Errorf("case[%d] empty or duplicate path=%q", i, c.Path)
		}
		seen[c.Path] = true
		if !isSHA256Hex(c.SourceSHA256) || !isSHA256Hex(c.OpenCVPixelSHA256) ||
			!isSHA256Hex(c.OpenCVDecodedPNGSHA256) || !isSHA256Hex(c.GoWholePixelSHA256) ||
			!isSHA256Hex(c.GoDecodeIsolatedPixelSHA256) {
			return computed, fmt.Errorf("case[%d] %s has invalid sha256 field", i, c.Path)
		}
		if c.Width <= 0 || c.Height <= 0 || c.ResizedWidth <= 0 || c.ResizedHeight <= 0 {
			return computed, fmt.Errorf("case[%d] %s invalid dimensions %dx%d/%dx%d", i, c.Path, c.Width, c.Height, c.ResizedWidth, c.ResizedHeight)
		}
		if c.ResizedWidth%32 != 0 || c.ResizedHeight%32 != 0 {
			return computed, fmt.Errorf("case[%d] %s resized dims %dx%d not divisible by 32", i, c.Path, c.ResizedWidth, c.ResizedHeight)
		}
		wantGrid := [3]int{1, c.ResizedHeight / 16, c.ResizedWidth / 16}
		if c.GridTHW != wantGrid {
			return computed, fmt.Errorf("case[%d] %s grid=%v want %v", i, c.Path, c.GridTHW, wantGrid)
		}
		wantShape := [2]int{wantGrid[1] * wantGrid[2], 3 * 2 * 16 * 16}
		if c.PixelShape != wantShape {
			return computed, fmt.Errorf("case[%d] %s pixel_shape=%v want %v", i, c.Path, c.PixelShape, wantShape)
		}
		if !c.ShapeMatch {
			return computed, fmt.Errorf("case[%d] %s shape_match=false", i, c.Path)
		}
		if c.IsRepoFixture {
			if c.Stratum != "repo_fixture" {
				return computed, fmt.Errorf("case[%d] %s stratum=%q", i, c.Path, c.Stratum)
			}
			if repoIdx >= expectedRepoFixtures {
				return computed, fmt.Errorf("case[%d] %s unexpected extra repo fixture", i, c.Path)
			}
			wantHash, ok := expectedFixtureHashes[c.Path]
			if !ok {
				return computed, fmt.Errorf("case[%d] unexpected repo fixture path=%q", i, c.Path)
			}
			if c.SourceSHA256 != wantHash {
				return computed, fmt.Errorf("case[%d] %s source_sha256=%s want %s", i, c.Path, c.SourceSHA256, wantHash)
			}
			repoIdx++
		} else {
			if c.Stratum != "bench200_jpeg" || !strings.Contains(strings.ReplaceAll(c.Path, "\\", "/"), "bench200/images/") {
				return computed, fmt.Errorf("case[%d] %s invalid bench stratum/path=%q", i, c.Path, c.Stratum)
			}
		}
		if err := validateCaseDiff(c, "go_whole_diff_vs_opencv", c.GoWholeDiffVsOpenCV, c.OpenCVWholeExactMatch, c.OpenCVPixelSHA256, c.GoWholePixelSHA256); err != nil {
			return computed, fmt.Errorf("case[%d] %s: %w", i, c.Path, err)
		}
		if err := validateCaseDiff(c, "go_decode_isolated_diff_vs_opencv", c.GoDecodeIsolatedDiffVsOpenCV, c.OpenCVDecodeIsolatedExactMatch, c.OpenCVPixelSHA256, c.GoDecodeIsolatedPixelSHA256); err != nil {
			return computed, fmt.Errorf("case[%d] %s: %w", i, c.Path, err)
		}
		if c.OpenCVWholeExactMatch != c.OpenCVDecodeIsolatedExactMatch {
			return computed, fmt.Errorf("case[%d] %s whole/isolated exact flags differ", i, c.Path)
		}
		computed.Cases++
		if c.IsRepoFixture {
			computed.RepoFixtureCases++
		} else {
			computed.Bench200JPEGCases++
		}
		if c.OpenCVWholeExactMatch {
			computed.OpenCVWholePipelineExactMatches++
			if c.IsRepoFixture {
				computed.RepoFixtureWholePipelineExactMatches++
			} else {
				computed.Bench200WholePipelineExactMatches++
			}
		}
		if c.OpenCVDecodeIsolatedExactMatch {
			computed.OpenCVDecodeIsolatedExactMatches++
			if c.IsRepoFixture {
				computed.RepoFixtureDecodeIsolatedExactMatches++
			} else {
				computed.Bench200DecodeIsolatedExactMatches++
			}
		}
		maxWholeAbs = math.Max(maxWholeAbs, c.GoWholeDiffVsOpenCV.MaxAbs)
		maxWholeMean = math.Max(maxWholeMean, c.GoWholeDiffVsOpenCV.MeanAbs)
		minWholeCos = math.Min(minWholeCos, c.GoWholeDiffVsOpenCV.Cosine)
		maxIsoAbs = math.Max(maxIsoAbs, c.GoDecodeIsolatedDiffVsOpenCV.MaxAbs)
		maxIsoMean = math.Max(maxIsoMean, c.GoDecodeIsolatedDiffVsOpenCV.MeanAbs)
		minIsoCos = math.Min(minIsoCos, c.GoDecodeIsolatedDiffVsOpenCV.Cosine)
	}
	if repoIdx != expectedRepoFixtures {
		return computed, fmt.Errorf("repo fixtures=%d want %d", repoIdx, expectedRepoFixtures)
	}
	computed.ShapeAndGridMatches = len(r.Cases)
	computed.GoWholeVsOpenCVMaxAbs = maxWholeAbs
	computed.GoWholeVsOpenCVMaxMeanAbs = maxWholeMean
	computed.GoWholeVsOpenCVMinCosine = minWholeCos
	computed.GoDecodeIsolatedVsOpenCVMaxAbs = maxIsoAbs
	computed.GoDecodeIsolatedVsOpenCVMaxMeanAbs = maxIsoMean
	computed.GoDecodeIsolatedVsOpenCVMinCosine = minIsoCos
	computed.AllShapesAndGridMatch = true
	return computed, nil
}

func validateCaseDiff(c *caseRecord, name string, d diffStats, exact bool, opencvSHA, goSHA string) error {
	vals := []float64{d.MaxAbs, d.MeanAbs, d.RMSE, d.Cosine, d.ExactValueRate}
	for _, v := range vals {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return fmt.Errorf("%s contains non-finite value", name)
		}
	}
	if d.MaxAbs < 0 || d.MeanAbs < 0 || d.RMSE < 0 || d.Cosine < -1-1e-12 || d.Cosine > 1+1e-12 || d.ExactValueRate < 0 || d.ExactValueRate > 1 {
		return fmt.Errorf("%s out-of-range diff stats %+v", name, d)
	}
	if d.MeanAbs > d.MaxAbs || d.RMSE > d.MaxAbs || d.MeanAbs > d.RMSE+1e-12 {
		return fmt.Errorf("%s inconsistent magnitude stats %+v", name, d)
	}
	if exact {
		if opencvSHA != goSHA {
			return fmt.Errorf("%s exact flag true but pixel sha differs", name)
		}
		if d.MaxAbs != 0 || d.MeanAbs != 0 || d.RMSE != 0 || math.Abs(d.Cosine-1) > 1e-12 || d.ExactValueRate != 1 {
			return fmt.Errorf("%s exact flag true but stats=%+v", name, d)
		}
	} else {
		if opencvSHA == goSHA {
			return fmt.Errorf("%s exact flag false but pixel sha equal", name)
		}
		if d.MaxAbs <= 0 || d.ExactValueRate >= 1 {
			return fmt.Errorf("%s exact flag false but stats=%+v", name, d)
		}
	}
	return nil
}

func compareSummary(got, want summary) error {
	if got.Cases != want.Cases || got.RepoFixtureCases != want.RepoFixtureCases || got.Bench200JPEGCases != want.Bench200JPEGCases ||
		got.ShapeAndGridMatches != want.ShapeAndGridMatches ||
		got.OpenCVWholePipelineExactMatches != want.OpenCVWholePipelineExactMatches ||
		got.OpenCVDecodeIsolatedExactMatches != want.OpenCVDecodeIsolatedExactMatches ||
		got.RepoFixtureWholePipelineExactMatches != want.RepoFixtureWholePipelineExactMatches ||
		got.RepoFixtureDecodeIsolatedExactMatches != want.RepoFixtureDecodeIsolatedExactMatches ||
		got.Bench200WholePipelineExactMatches != want.Bench200WholePipelineExactMatches ||
		got.Bench200DecodeIsolatedExactMatches != want.Bench200DecodeIsolatedExactMatches ||
		got.AllShapesAndGridMatch != want.AllShapesAndGridMatch {
		return fmt.Errorf("summary counts mismatch got=%+v want=%+v", got, want)
	}
	pairs := []struct {
		name      string
		got, want float64
	}{
		{"go_whole_vs_opencv_max_abs", got.GoWholeVsOpenCVMaxAbs, want.GoWholeVsOpenCVMaxAbs},
		{"go_whole_vs_opencv_max_mean_abs", got.GoWholeVsOpenCVMaxMeanAbs, want.GoWholeVsOpenCVMaxMeanAbs},
		{"go_whole_vs_opencv_min_cosine", got.GoWholeVsOpenCVMinCosine, want.GoWholeVsOpenCVMinCosine},
		{"go_decode_isolated_vs_opencv_max_abs", got.GoDecodeIsolatedVsOpenCVMaxAbs, want.GoDecodeIsolatedVsOpenCVMaxAbs},
		{"go_decode_isolated_vs_opencv_max_mean_abs", got.GoDecodeIsolatedVsOpenCVMaxMeanAbs, want.GoDecodeIsolatedVsOpenCVMaxMeanAbs},
		{"go_decode_isolated_vs_opencv_min_cosine", got.GoDecodeIsolatedVsOpenCVMinCosine, want.GoDecodeIsolatedVsOpenCVMinCosine},
	}
	for _, p := range pairs {
		if math.Abs(p.got-p.want) > 1e-12 {
			return fmt.Errorf("summary %s=%g want recomputed %g", p.name, p.got, p.want)
		}
	}
	return nil
}

func validateFixtures(r *report) error {
	if len(r.Fixtures) > len(r.Cases) {
		return errors.New("fixtures exceed cases")
	}
	for i := range r.Fixtures {
		f := &r.Fixtures[i]
		c := &r.Cases[i]
		if f.Path != c.Path || f.SourceSHA256 != c.SourceSHA256 || f.Width != c.Width || f.Height != c.Height ||
			f.OpenCVGridTHW != c.GridTHW || f.OpenCVPixelShape != c.PixelShape ||
			f.GoEqualsOpenCVWholePipeline != c.OpenCVWholeExactMatch ||
			f.GoEqualsOpenCVDecodeIsolated != c.OpenCVDecodeIsolatedExactMatch {
			return fmt.Errorf("fixture[%d] %s does not match case[%d]", i, f.Path, i)
		}
		if !c.IsRepoFixture {
			return fmt.Errorf("fixture[%d] %s case not marked repo fixture", i, f.Path)
		}
	}
	return nil
}

func validateDecision(r *report) error {
	d := &r.Decision
	if d.GoPipelineChanged {
		return errors.New("decision go_pipeline_changed must be false")
	}
	if !d.ShapeContractExact || !r.Summary.AllShapesAndGridMatch {
		return errors.New("decision shape contract exact must be true")
	}
	wantWholeTol := r.Summary.GoWholeVsOpenCVMaxAbs <= r.Tolerance.MaxAbs &&
		r.Summary.GoWholeVsOpenCVMaxMeanAbs <= r.Tolerance.MaxMeanAbs &&
		r.Summary.GoWholeVsOpenCVMinCosine >= r.Tolerance.MinCosine
	wantIsoTol := r.Summary.GoDecodeIsolatedVsOpenCVMaxAbs <= r.Tolerance.MaxAbs &&
		r.Summary.GoDecodeIsolatedVsOpenCVMaxMeanAbs <= r.Tolerance.MaxMeanAbs &&
		r.Summary.GoDecodeIsolatedVsOpenCVMinCosine >= r.Tolerance.MinCosine
	if d.OpenCVWholePipelineTolerancePassed != wantWholeTol || d.OpenCVDecodeIsolatedTolerancePassed != wantIsoTol {
		return fmt.Errorf("decision tolerance flags whole=%v/%v isolated=%v/%v", d.OpenCVWholePipelineTolerancePassed, wantWholeTol, d.OpenCVDecodeIsolatedTolerancePassed, wantIsoTol)
	}
	if !wantWholeTol || !wantIsoTol {
		return errors.New("OpenCV residual envelope not satisfied")
	}
	identityCount := 0
	exactAllIdentity := true
	for i := range r.Cases {
		c := &r.Cases[i]
		identity := c.ResizedWidth == c.Width && c.ResizedHeight == c.Height
		if identity {
			identityCount++
		}
		if c.OpenCVDecodeIsolatedExactMatch && !identity {
			exactAllIdentity = false
		}
		if identity && !c.OpenCVDecodeIsolatedExactMatch {
			return fmt.Errorf("identity-resize case %s is not exact", c.Path)
		}
	}
	wantByteScope := identityCount == expectedExactMatches && exactAllIdentity &&
		r.Summary.OpenCVDecodeIsolatedExactMatches == expectedExactMatches
	if d.ByteExactOnlyWhenResizeIsIdentity != wantByteScope || !wantByteScope {
		return fmt.Errorf("decision byte_exact_only_when_resize_is_identity=%v want %v", d.ByteExactOnlyWhenResizeIsIdentity, wantByteScope)
	}
	needles := []string{
		"a=-0.75",
		"Pillow BICUBIC",
		"identity",
		"max_abs <= 0.6",
		"max_mean_abs <= 0.05",
		"min_cosine >= 0.995",
	}
	for _, n := range needles {
		if !strings.Contains(d.Rationale, n) {
			return fmt.Errorf("decision rationale missing %q", n)
		}
	}
	return nil
}

func validateSourceManifestFile(path, repoRoot string) error {
	raw, err := os.ReadFile(path)
	if err != nil {
		return fmt.Errorf("read source manifest: %w", err)
	}
	if bytes.ContainsRune(raw, '\r') {
		return errors.New("source manifest contains CR byte")
	}
	if len(raw) == 0 || raw[len(raw)-1] != '\n' {
		return errors.New("source manifest must end with LF")
	}
	lines := strings.Split(strings.TrimSuffix(string(raw), "\n"), "\n")
	if len(lines) < 5 {
		return errors.New("source manifest too short")
	}
	wantHeader := []string{
		"# schema " + sourceManifestSchema,
		"# roots " + sourceManifestRoots,
		"# suffixes " + sourceManifestSuffixes,
		"# aggregate_sha256 " + sourceManifestAgg,
		fmt.Sprintf("# files %d lines %d", sourceManifestFiles, sourceManifestLines),
	}
	for i, want := range wantHeader {
		if lines[i] != want {
			return fmt.Errorf("source manifest header[%d]=%q want %q", i, lines[i], want)
		}
	}
	entries := lines[5:]
	if len(entries) != sourceManifestFiles {
		return fmt.Errorf("source manifest entries=%d want %d", len(entries), sourceManifestFiles)
	}
	var prev string
	perFile := make([]string, 0, sourceManifestFiles)
	totalLines := 0
	for i, line := range entries {
		parts := strings.SplitN(line, "  ", 2)
		if len(parts) != 2 || !isSHA256Hex(parts[0]) || parts[1] == "" {
			return fmt.Errorf("source manifest line %d malformed", i+6)
		}
		p := parts[1]
		if prev != "" && p <= prev {
			return fmt.Errorf("source manifest paths not strictly sorted at %q after %q", p, prev)
		}
		prev = p
		if strings.Contains(p, "\\") || strings.HasPrefix(p, "/") || strings.Contains(p, "..") {
			return fmt.Errorf("source manifest path %q not repo-relative POSIX", p)
		}
		if !underSourceRoots(p) {
			return fmt.Errorf("source manifest path %q outside roots", p)
		}
		if !hasSourceSuffix(p) {
			return fmt.Errorf("source manifest path %q has unsupported suffix", p)
		}
		if strings.Contains(p, "opencvpreprocesscheck") {
			return fmt.Errorf("source manifest path %q is self-referential checker", p)
		}
		perFile = append(perFile, parts[0])
		if repoRoot != "" {
			full := filepath.Join(repoRoot, filepath.FromSlash(p))
			data, err := os.ReadFile(full)
			if err != nil {
				return fmt.Errorf("source manifest file %q: %w", p, err)
			}
			sum := sha256.Sum256(data)
			got := hex.EncodeToString(sum[:])
			if got != parts[0] {
				return fmt.Errorf("source manifest hash mismatch for %s got=%s want=%s", p, got, parts[0])
			}
			totalLines += countSourceLines(data)
		}
	}
	agg := sha256.Sum256([]byte(strings.Join(perFile, "\n") + "\n"))
	if hex.EncodeToString(agg[:]) != sourceManifestAgg {
		return fmt.Errorf("source manifest aggregate sha256=%s want %s", hex.EncodeToString(agg[:]), sourceManifestAgg)
	}
	if repoRoot != "" && totalLines != sourceManifestLines {
		return fmt.Errorf("source manifest recomputed lines=%d want %d", totalLines, sourceManifestLines)
	}
	return nil
}

func underSourceRoots(p string) bool {
	for _, root := range strings.Split(sourceManifestRoots, ",") {
		if strings.HasPrefix(p, root+"/") {
			return true
		}
	}
	return false
}

func hasSourceSuffix(p string) bool {
	for _, suffix := range strings.Split(sourceManifestSuffixes, ",") {
		if strings.HasSuffix(p, suffix) {
			return true
		}
	}
	return false
}

func countSourceLines(data []byte) int {
	n := bytes.Count(data, []byte("\n"))
	if len(data) > 0 && data[len(data)-1] != '\n' {
		n++
	}
	return n
}

func isSHA256Hex(s string) bool {
	if len(s) != 64 {
		return false
	}
	for _, c := range s {
		if (c < '0' || c > '9') && (c < 'a' || c > 'f') {
			return false
		}
	}
	return true
}
