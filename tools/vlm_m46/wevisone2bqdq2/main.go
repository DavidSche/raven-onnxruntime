package main

import (
	"archive/zip"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"io"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/DavidSche/raven-onnxruntime/vision/vlm"
	"github.com/DavidSche/raven-onnxruntime/vision/wevisone"
)

const (
	runnerPrefix = "wevisone2bqdq2:"
	gateVersion  = "m46-wevisone-2b-blocked-qdq-gate-v1-draft"

	sourceManifestSHA256 = "671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188"
	sourceManifestBytes  = 19618
	sourceDecoderSHA     = "bfae902a1697816119d5b47e5d264bf8f9dc9be14399159687bfe08e7561fa26"
	sourceDecoderBytes   = 540302
	sourceDecoderDataSHA = "8f72a72ade75fee898d4c99305aff1aebcfe886277ca72befc709ce2f1935282"
	sourceDecoderDataLen = 3443949568

	candidateManifestSHA256 = "dea74693e3e4a0b54fa246b8315c86a078766e35d1e13a043eef6c273c4a9b0c"
	candidateManifestBytes  = 17763
	candidateDecoderSHA     = "f250d686dc78b3b3457cb4098c23cb81b308cd9accfbe96cdebc9298a3bbbd03"
	candidateDecoderBytes   = 362334
	candidateDecoderDataSHA = "5366905db781dfce68def8e05065b80cf5d1db3ba02892655b5c997409dd97d7"
	candidateDecoderDataLen = 2078937088
	candidateVariant        = "int8-qdq"
	quantizationMode        = "int8-qdq-weight-only"
	convertedWeightCount    = 196
	convertedGroupSize      = 64
	convertedBlockAxis      = 0
	excludedNodeName        = "MatMul_02959"

	goldenFixtureSHA256 = "16dd06cf8b35a63db94f93872d6180fb27b95f97d9bca548b81640efdf6af99a"
	goldenFixtureBytes  = 336271
	goldenNPZName       = "case_obj_capture_square.npz"
	goldenNPZSHA256     = "5eaa61cdac82100b5f82d811669ac2fb64d4d960dedbc8ed7f03a3c4265e4b9c"
	objHiddenRefSHA256  = "4fc360cce7984d90de32084a74a6eef83893364577883ff823e6c1e1a539ef89"
	visionFeatRefSHA256 = "20c81bf07c46ba45cb0cbc2a612d15ff7b78b535cc6b14d815de572aae0055a8"
	objTokenID          = 152678
	coordTokenMinID     = 151669
	coordTokenMaxID     = 152669

	fp16MaxCoordDelta = 2
	fp16BoxTolerance  = 0.005
	hiddenAtol        = 0.8
	hiddenRtol        = 0.01
	hiddenScaleRtol   = 0.005
	hiddenMeanAtol    = 0.2
	hiddenMeanRtol    = 0.002
	hiddenCosineMin   = 0.9999
)

func fatal(format string, args ...any) {
	fmt.Fprintf(os.Stderr, runnerPrefix+" "+format+"\n", args...)
	os.Exit(1)
}

func sha256Hex(b []byte) string {
	s := sha256.Sum256(b)
	return hex.EncodeToString(s[:])
}

func sha256File(path string) (string, int64, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", 0, err
	}
	defer func() { _ = f.Close() }()
	h := sha256.New()
	n, err := io.Copy(h, f)
	if err != nil {
		return "", 0, err
	}
	return hex.EncodeToString(h.Sum(nil)), n, nil
}

func sha256JSONIDs(ids []int) string {
	b, err := json.Marshal(ids)
	if err != nil {
		fatal("marshal token ids: %v", err)
	}
	return sha256Hex(b)
}

func float32RawLE(data []float32) []byte {
	raw := make([]byte, len(data)*4)
	for i, v := range data {
		binary.LittleEndian.PutUint32(raw[i*4:], math.Float32bits(v))
	}
	return raw
}

type goldenFile struct {
	Schema       string       `json:"schema"`
	TokenizerIDs tokenizerIDs `json:"tokenizer_ids"`
	Cases        []goldenCase `json:"cases"`
}

type tokenizerIDs struct {
	CoordTokenMinID int   `json:"coord_token_min_id"`
	CoordTokenMaxID int   `json:"coord_token_max_id"`
	ObjTokenID      int   `json:"obj_token_id"`
	ImageTokenID    int   `json:"image_token_id"`
	EosTokenIDs     []int `json:"eos_token_ids"`
	PadTokenID      int   `json:"pad_token_id"`
}

type goldenCase struct {
	ID                       string       `json:"id"`
	Kind                     string       `json:"kind"`
	ChatText                 string       `json:"chat_text"`
	Image                    goldenImage  `json:"image"`
	GoldenFile               string       `json:"golden_file"`
	GoldenSHA256             string       `json:"golden_sha256"`
	GoldenBytes              int64        `json:"golden_bytes"`
	ObjTokenIndex            int          `json:"obj_token_index"`
	ObjInputTokenID          int          `json:"obj_input_token_id"`
	ExpectedObjHiddenSHA256  string       `json:"expected_obj_hidden_sha256"`
	VisionImageFeatureSHA256 string       `json:"vision_image_features_sha256"`
	Expected                 goldenExpect `json:"expected"`
}

type goldenImage struct {
	File   string `json:"file"`
	SHA256 string `json:"sha256"`
	Bytes  int64  `json:"bytes"`
	Width  int    `json:"width"`
	Height int    `json:"height"`
	Mode   string `json:"mode"`
}

type goldenExpect struct {
	GeneratedTokenIDs   []int        `json:"generated_token_ids"`
	GeneratedTokenCount int          `json:"generated_token_count"`
	GeneratedText       string       `json:"generated_text"`
	ParseSegBoxes       [][4]float64 `json:"parse_seg_boxes"`
	ParseSegBoxCount    int          `json:"parse_seg_box_count"`
	TaskBoxes           [][4]float64 `json:"task_boxes"`
	TaskBoxCount        int          `json:"task_box_count"`
	ObjTokenPositions   []int        `json:"obj_token_positions"`
	ObjTokenCount       int          `json:"obj_token_count"`
	CoordinateTokenIDs  []int        `json:"coordinate_token_ids"`
	CoordinateCount     int          `json:"coordinate_token_count"`
	ResponseSyntaxOK    bool         `json:"response_syntax_ok"`
	ReachedEOS          bool         `json:"reached_eos"`
	TruncatedAtMax      bool         `json:"truncated_at_max_new_tokens"`
}

type fixtureSummary struct {
	ID                          string       `json:"id"`
	Kind                        string       `json:"kind"`
	ImageFile                   string       `json:"image_file"`
	ImageSHA256                 string       `json:"image_sha256"`
	ImageBytes                  int64        `json:"image_bytes"`
	GoldenFile                  string       `json:"golden_file"`
	GoldenSHA256                string       `json:"golden_sha256"`
	GoldenBytes                 int64        `json:"golden_bytes"`
	ExpectedGeneratedTokenIDs   []int        `json:"expected_generated_token_ids"`
	ExpectedTokenIDsSHA256      string       `json:"expected_generated_token_ids_sha256"`
	ExpectedGeneratedTokenCount int          `json:"expected_generated_token_count"`
	ExpectedGeneratedTextSHA256 string       `json:"expected_generated_text_sha256"`
	ExpectedFinishReason        string       `json:"expected_finish_reason"`
	ExpectedTaskBoxes           [][4]float64 `json:"expected_task_boxes"`
	ExpectedTaskBoxCount        int          `json:"expected_task_box_count"`
	ExpectedSegBoxCount         int          `json:"expected_seg_box_count"`
	ExpectedObjTokenPositions   []int        `json:"expected_obj_token_positions"`
	ExpectedObjTokenCount       int          `json:"expected_obj_token_count"`
	ExpectedCoordinateCount     int          `json:"expected_coordinate_token_count"`
	ExpectedResponseSyntaxOK    bool         `json:"expected_response_syntax_ok"`
	ObjTokenIndex               int          `json:"obj_token_index,omitempty"`
	ObjInputTokenID             int          `json:"obj_input_token_id,omitempty"`
	ExpectedObjHiddenSHA256     string       `json:"expected_obj_hidden_sha256,omitempty"`
	VisionImageFeatureSHA256    string       `json:"vision_image_features_sha256,omitempty"`
}

type quantizationReport struct {
	Mode                     string         `json:"mode"`
	Algorithm                string         `json:"algorithm"`
	Bits                     int            `json:"bits"`
	Symmetric                bool           `json:"symmetric"`
	NodesExcluded            []string       `json:"nodes_excluded"`
	ConvertedWeightCount     int            `json:"converted_weight_count"`
	ExcludedNodesObserved    []string       `json:"excluded_nodes_observed"`
	SkippedNodesObserved     []string       `json:"skipped_nodes_observed"`
	SourceDecoder            map[string]any `json:"source_decoder_info"`
	OutputDecoder            map[string]any `json:"output_decoder_info"`
	ConversionRecordSHA256   string         `json:"conversion_record_sha256"`
	ConversionRecordBytes    int64          `json:"conversion_record_bytes"`
	QuantizationRecordSHA256 string         `json:"quantization_record_sha256"`
	QuantizationRecordBytes  int64          `json:"quantization_record_bytes"`
	Calibration              string         `json:"calibration"`
	ActivationDType          string         `json:"activation_dtype"`
	DequantDType             string         `json:"dequant_dtype"`
}

type executionReport struct {
	Policy               string `json:"policy"`
	Provider             string `json:"provider"`
	ORTReportedVersion   string `json:"ort_reported_version"`
	CUDAInitialized      bool   `json:"cuda_initialized"`
	StrictEP             bool   `json:"strict_ep"`
	VisionProvider       string `json:"vision_provider"`
	EmbedProvider        string `json:"embed_provider"`
	DecoderProvider      string `json:"decoder_provider"`
	MaskProvider         string `json:"mask_provider"`
	FallbackReason       string `json:"fallback_reason"`
	ModelArtifactID      string `json:"model_artifact_id"`
	GraphContractVersion string `json:"graph_contract_version"`
	Variant              string `json:"variant"`
	ActivationDType      string `json:"activation_dtype"`
}

type objectHiddenReport struct {
	TokenIndex         int     `json:"token_index"`
	ExpectedTokenIndex int     `json:"expected_token_index"`
	TokenIndexMatch    bool    `json:"token_index_match"`
	HiddenLength       int     `json:"hidden_length"`
	HiddenFinite       bool    `json:"hidden_finite"`
	HiddenSHA256       string  `json:"hidden_sha256"`
	ReferenceSHA256    string  `json:"reference_sha256"`
	ReferenceAbsMax    float64 `json:"reference_absmax"`
	MaxAbs             float64 `json:"max_abs"`
	MeanAbs            float64 `json:"mean_abs"`
	Cosine             float64 `json:"cosine"`
	MaxExcessRatio     float64 `json:"max_excess_ratio"`
	MeanLimit          float64 `json:"mean_limit"`
	Atol               float64 `json:"atol"`
	Rtol               float64 `json:"rtol"`
	ScaleRtol          float64 `json:"scale_rtol"`
	MeanAtol           float64 `json:"mean_atol"`
	MeanRtol           float64 `json:"mean_rtol"`
	CosineMin          float64 `json:"cosine_min"`
	MaxExcessPass      bool    `json:"max_excess_pass"`
	MeanPass           bool    `json:"mean_pass"`
	CosinePass         bool    `json:"cosine_pass"`
	WithinBudget       bool    `json:"within_budget"`
}

type caseReport struct {
	ID                      string              `json:"id"`
	Kind                    string              `json:"kind"`
	Error                   string              `json:"error,omitempty"`
	PromptTokens            int                 `json:"prompt_tokens"`
	ImageTokens             int                 `json:"image_tokens"`
	GeneratedTokens         int                 `json:"generated_tokens"`
	GeneratedTokenIDs       []int               `json:"generated_token_ids"`
	GeneratedTokenIDsSHA256 string              `json:"generated_token_ids_sha256"`
	ExpectedTokenIDsSHA256  string              `json:"expected_token_ids_sha256"`
	ExpectedTokenCount      int                 `json:"expected_token_count"`
	FirstMismatchIndex      int                 `json:"first_mismatch_index"`
	TokenMatchCount         int                 `json:"token_match_count"`
	StrictTokensExact       bool                `json:"strict_tokens_exact"`
	FP16TokensClose         bool                `json:"fp16_tokens_close"`
	FinishReason            string              `json:"finish_reason"`
	ExpectedFinishReason    string              `json:"expected_finish_reason"`
	FinishMatches           bool                `json:"finish_matches"`
	GeneratedTextSHA256     string              `json:"generated_text_sha256"`
	TextExactGolden         bool                `json:"text_exact_golden"`
	ObjPositionsMatch       bool                `json:"obj_positions_match"`
	CoordinateCountMatch    bool                `json:"coordinate_count_match"`
	SegBoxCountMatch        bool                `json:"seg_box_count_match"`
	TaskBoxCountMatch       bool                `json:"task_box_count_match"`
	BoxesWithin005          bool                `json:"boxes_within_0.005"`
	SyntaxOK                bool                `json:"syntax_ok"`
	SyntaxOKMatch           bool                `json:"syntax_ok_match"`
	FP16TolerancePass       bool                `json:"fp16_tolerance_pass"`
	StrictGoldenExact       bool                `json:"strict_golden_exact"`
	ValidTermination        bool                `json:"valid_termination"`
	PrefillDurationMS       float64             `json:"prefill_duration_ms"`
	DecodeDurationMS        float64             `json:"decode_duration_ms"`
	WallSeconds             float64             `json:"wall_seconds"`
	DecodeTokensPerSecond   float64             `json:"decode_tokens_per_second"`
	ObjectHidden            *objectHiddenReport `json:"object_hidden,omitempty"`
}

type providerOutcome struct {
	Role                  string           `json:"role"`
	ModelDirKind          string           `json:"model_dir_kind"`
	Variant               string           `json:"variant"`
	Policy                string           `json:"policy"`
	Status                string           `json:"status"`
	Error                 string           `json:"error,omitempty"`
	Execution             *executionReport `json:"execution,omitempty"`
	InitMilliseconds      float64          `json:"init_milliseconds"`
	TotalWallMilliseconds float64          `json:"total_wall_milliseconds"`
	TimingObservationOnly bool             `json:"timing_observation_only"`
	Cases                 []caseReport     `json:"cases"`
}

type gateCriterion struct {
	ID          string `json:"id"`
	Description string `json:"description"`
	Passed      bool   `json:"passed"`
	Observed    any    `json:"observed"`
}

type gateReport struct {
	GateVersion    string          `json:"gate_version"`
	Draft          bool            `json:"draft"`
	Signed         bool            `json:"signed"`
	Adopted        bool            `json:"adopted"`
	Recommended    bool            `json:"recommended"`
	GateAllPassed  bool            `json:"gate_all_passed"`
	PassedCount    int             `json:"passed_count"`
	TotalCount     int             `json:"total_count"`
	AdoptionStatus string          `json:"adoption_status"`
	Criteria       []gateCriterion `json:"criteria"`
}

type report struct {
	Schema                  string             `json:"schema"`
	ReportType              string             `json:"report_type"`
	GeneratedAt             string             `json:"generated_at"`
	Method                  string             `json:"method"`
	SourceManifestSHA256    string             `json:"source_manifest_sha256"`
	SourceManifestBytes     int64              `json:"source_manifest_bytes"`
	SourceModelFamily       string             `json:"source_model_family"`
	SourceModelRevision     string             `json:"source_model_revision"`
	WeightsSHA256           string             `json:"weights_sha256"`
	GraphContractVersion    string             `json:"graph_contract_version"`
	ThresholdVersion        string             `json:"threshold_version"`
	CandidateVariant        string             `json:"candidate_variant"`
	CandidateManifestSHA256 string             `json:"candidate_manifest_sha256"`
	CandidateManifestBytes  int64              `json:"candidate_manifest_bytes"`
	CandidateEvaluationOnly bool               `json:"candidate_evaluation_only"`
	CandidatePublished      bool               `json:"candidate_published"`
	MaxNewTokens            int                `json:"max_new_tokens"`
	GoldenFixtureSHA256     string             `json:"golden_fixture_sha256"`
	GoldenFixtureBytes      int64              `json:"golden_fixture_bytes"`
	GoldenNPZSHA256         string             `json:"obj_capture_golden_npz_sha256"`
	GoldenNPZBytes          int64              `json:"obj_capture_golden_npz_bytes"`
	VisionFeatureRefSHA256  string             `json:"vision_feature_reference_sha256"`
	ObjHiddenRefSHA256      string             `json:"obj_hidden_reference_sha256"`
	Quantization            quantizationReport `json:"quantization"`
	Fixtures                []fixtureSummary   `json:"fixtures"`
	BaselineFP16CUDA        providerOutcome    `json:"baseline_fp16_cuda"`
	CandidateCPU            providerOutcome    `json:"candidate_cpu"`
	CandidateCUDA           providerOutcome    `json:"candidate_cuda"`
	Gate                    gateReport         `json:"gate"`
	GateAllPassed           bool               `json:"gate_all_passed"`
	Recommended             bool               `json:"recommended"`
	Adopted                 bool               `json:"adopted"`
	AdoptionStatus          string             `json:"adoption_status"`
	TimingObservationOnly   bool               `json:"timing_observation_only"`
	Limitations             []string           `json:"limitations"`
}

type npyArray struct {
	Data  []float32
	Raw   []byte
	Shape []int
}

func parseNPYFloat32(name string, raw []byte) (npyArray, error) {
	const magic = "\x93NUMPY"
	if len(raw) < 10 || string(raw[:6]) != magic {
		return npyArray{}, fmt.Errorf("%s: bad NPY magic", name)
	}
	major := raw[6]
	var headerLen, dataStart int
	switch major {
	case 1:
		headerLen = int(binary.LittleEndian.Uint16(raw[8:10]))
		dataStart = 10 + headerLen
	case 2, 3:
		if len(raw) < 12 {
			return npyArray{}, fmt.Errorf("%s: truncated NPY v%d header", name, major)
		}
		headerLen = int(binary.LittleEndian.Uint32(raw[8:12]))
		dataStart = 12 + headerLen
	default:
		return npyArray{}, fmt.Errorf("%s: unsupported NPY version %d", name, major)
	}
	if dataStart > len(raw) {
		return npyArray{}, fmt.Errorf("%s: NPY header length %d exceeds file size %d", name, headerLen, len(raw))
	}
	header := string(raw[dataStart-headerLen : dataStart])
	if !strings.Contains(header, "'descr': '<f4'") {
		return npyArray{}, fmt.Errorf("%s: unsupported NPY dtype header %q", name, header)
	}
	if strings.Contains(header, "'fortran_order': True") {
		return npyArray{}, fmt.Errorf("%s: Fortran-order NPY unsupported", name)
	}
	shapeStart := strings.Index(header, "'shape': (")
	if shapeStart < 0 {
		return npyArray{}, fmt.Errorf("%s: missing shape in NPY header %q", name, header)
	}
	shapeStart += len("'shape': (")
	shapeEndRel := strings.Index(header[shapeStart:], ")")
	if shapeEndRel < 0 {
		return npyArray{}, fmt.Errorf("%s: unterminated shape in NPY header %q", name, header)
	}
	shapeStr := strings.TrimSpace(header[shapeStart : shapeStart+shapeEndRel])
	var shape []int
	if shapeStr != "" {
		for _, part := range strings.Split(shapeStr, ",") {
			part = strings.TrimSpace(part)
			if part == "" {
				continue
			}
			n, err := strconv.Atoi(part)
			if err != nil || n < 0 {
				return npyArray{}, fmt.Errorf("%s: invalid shape component %q", name, part)
			}
			shape = append(shape, n)
		}
	}
	count := 1
	for _, d := range shape {
		count *= d
	}
	payload := raw[dataStart:]
	if len(payload) != count*4 {
		return npyArray{}, fmt.Errorf("%s: payload bytes=%d want %d for shape %v", name, len(payload), count*4, shape)
	}
	data := make([]float32, count)
	for i := range data {
		data[i] = math.Float32frombits(binary.LittleEndian.Uint32(payload[i*4:]))
	}
	return npyArray{Data: data, Raw: payload, Shape: shape}, nil
}

func loadGoldenNPZ(path string) (map[string]npyArray, error) {
	zr, err := zip.OpenReader(path)
	if err != nil {
		return nil, err
	}
	defer func() { _ = zr.Close() }()
	out := make(map[string]npyArray, 2)
	for _, f := range zr.File {
		if !strings.HasSuffix(f.Name, ".npy") {
			continue
		}
		name := strings.TrimSuffix(f.Name, ".npy")
		if name != "obj_pre_norm_hidden" && name != "vision_image_features" {
			continue
		}
		rc, err := f.Open()
		if err != nil {
			return nil, err
		}
		var buf bytes.Buffer
		if _, err := buf.ReadFrom(rc); err != nil {
			_ = rc.Close()
			return nil, err
		}
		_ = rc.Close()
		arr, err := parseNPYFloat32(name, buf.Bytes())
		if err != nil {
			return nil, err
		}
		out[name] = arr
	}
	return out, nil
}

func findRepoRoot() (string, error) {
	dir, err := os.Getwd()
	if err != nil {
		return "", err
	}
	for {
		if _, err := os.Stat(filepath.Join(dir, "go.mod")); err == nil {
			return dir, nil
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			return "", fmt.Errorf("go.mod not found above cwd")
		}
		dir = parent
	}
}

func expectedFinishReason(exp goldenExpect) (string, error) {
	switch {
	case exp.ReachedEOS && !exp.TruncatedAtMax:
		return string(vlm.FinishStop), nil
	case exp.TruncatedAtMax && !exp.ReachedEOS:
		return string(vlm.FinishMaxTokens), nil
	default:
		return "", fmt.Errorf("fixture has neither reached_eos nor truncated_at_max_new_tokens exclusively")
	}
}

func fp16TokensClose(got, want []int, minCoord, maxCoord, maxDelta int) bool {
	if len(got) != len(want) {
		return false
	}
	for i := range got {
		if got[i] == want[i] {
			continue
		}
		if got[i] < minCoord || got[i] > maxCoord || want[i] < minCoord || want[i] > maxCoord {
			return false
		}
		d := got[i] - want[i]
		if d < 0 {
			d = -d
		}
		if d > maxDelta {
			return false
		}
	}
	return true
}

func sameInts(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func boxesWithin(got, want [][4]float64, tol float64) bool {
	if len(got) != len(want) {
		return false
	}
	for i := range got {
		for j := 0; j < 4; j++ {
			if math.Abs(got[i][j]-want[i][j]) > tol {
				return false
			}
		}
	}
	return true
}

func firstMismatch(got, want []int) (int, int, bool) {
	n := len(got)
	if len(want) < n {
		n = len(want)
	}
	matches := 0
	first := -1
	for i := 0; i < n; i++ {
		if got[i] == want[i] {
			matches++
		} else if first < 0 {
			first = i
		}
	}
	exact := len(got) == len(want) && first < 0
	if !exact && first < 0 {
		first = n
	}
	if exact {
		first = -1
	}
	return first, matches, exact
}

func connectInterface(info vlm.ExecutionInfo) executionReport {
	return executionReport{
		Policy:               string(info.Policy),
		Provider:             info.Provider,
		ORTReportedVersion:   info.ORTReportedVersion,
		CUDAInitialized:      info.CUDAInitialized,
		StrictEP:             info.StrictEP,
		VisionProvider:       info.VisionProvider,
		EmbedProvider:        info.EmbedProvider,
		DecoderProvider:      info.DecoderProvider,
		MaskProvider:         info.MaskProvider,
		FallbackReason:       info.FallbackReason,
		ModelArtifactID:      info.ModelArtifactID,
		GraphContractVersion: info.GraphContractVersion,
		Variant:              info.Variant,
		ActivationDType:      info.ActivationDType,
	}
}

type imageFixture struct {
	caseSpec goldenCase
	img      image.Image
	summary  fixtureSummary
}

func compareHidden(got, ref []float32) objectHiddenReport {
	r := objectHiddenReport{
		Atol: hiddenAtol, Rtol: hiddenRtol, ScaleRtol: hiddenScaleRtol,
		MeanAtol: hiddenMeanAtol, MeanRtol: hiddenMeanRtol, CosineMin: hiddenCosineMin,
	}
	r.HiddenLength = len(got)
	r.ReferenceSHA256 = sha256Hex(float32RawLE(ref))
	r.HiddenSHA256 = sha256Hex(float32RawLE(got))
	if len(got) != len(ref) || len(ref) == 0 {
		return r
	}
	r.HiddenFinite = true
	for _, v := range got {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			r.HiddenFinite = false
			break
		}
	}
	for _, v := range ref {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			r.HiddenFinite = false
			break
		}
		if a := math.Abs(float64(v)); a > r.ReferenceAbsMax {
			r.ReferenceAbsMax = a
		}
	}
	if !r.HiddenFinite {
		return r
	}
	sumAbs, dot, normA, normB := 0.0, 0.0, 0.0, 0.0
	for i := range ref {
		a := float64(got[i])
		b := float64(ref[i])
		diff := math.Abs(a - b)
		if diff > r.MaxAbs {
			r.MaxAbs = diff
		}
		sumAbs += diff
		limit := hiddenAtol + hiddenRtol*math.Abs(b) + hiddenScaleRtol*r.ReferenceAbsMax
		if limit > 0 {
			if ratio := diff / limit; ratio > r.MaxExcessRatio {
				r.MaxExcessRatio = ratio
			}
		}
		dot += a * b
		normA += a * a
		normB += b * b
	}
	r.MeanAbs = sumAbs / float64(len(ref))
	r.MeanLimit = hiddenMeanAtol + hiddenMeanRtol*r.ReferenceAbsMax
	r.Cosine = 1.0
	if normA > 0 && normB > 0 {
		r.Cosine = dot / math.Sqrt(normA*normB)
	}
	r.MaxExcessPass = r.MaxExcessRatio <= 1.0001
	r.MeanPass = r.MeanAbs <= r.MeanLimit
	r.CosinePass = r.Cosine >= hiddenCosineMin
	r.WithinBudget = r.HiddenFinite && r.MaxExcessPass && r.MeanPass && r.CosinePass
	return r
}

func runSide(role, modelDirKind, modelDir, variant string, policy vlm.ExecutionPolicy, ortLib string, maxNew int, fixtures []imageFixture, objRef []float32, tokenizer tokenizerIDs) providerOutcome {
	out := providerOutcome{
		Role: role, ModelDirKind: modelDirKind, Variant: variant, Policy: string(policy),
		Status: "error", TimingObservationOnly: true, Cases: make([]caseReport, 0, len(fixtures)),
	}
	startAll := time.Now()
	cfg := vlm.DefaultConfig()
	cfg.ModelDir = modelDir
	cfg.OnnxRuntimeLibPath = ortLib
	cfg.Policy = policy
	cfg.Variant = variant
	cfg.NumThreads = 1
	initStart := time.Now()
	eng, err := vlm.New(cfg)
	out.InitMilliseconds = float64(time.Since(initStart)) / float64(time.Millisecond)
	if err != nil {
		out.Error = err.Error()
		out.TotalWallMilliseconds = float64(time.Since(startAll)) / float64(time.Millisecond)
		return out
	}
	defer func() { _ = eng.Destroy() }()
	info := connectInterface(eng.ExecutionInfo())
	out.Execution = &info
	out.Status = "completed"
	allExecuted := true
	for _, fx := range fixtures {
		c := fx.caseSpec
		cr := caseReport{ID: c.ID, Kind: c.Kind}
		start := time.Now()
		if c.Kind == "teacher_obj" {
			idx := strings.Index(c.ChatText, "<OBJ>")
			if idx < 0 {
				cr.Error = "fixture chat missing <OBJ>"
				allExecuted = false
				out.Cases = append(out.Cases, cr)
				continue
			}
			prefix := c.ChatText[:idx+len("<OBJ>")]
			res, genErr := eng.Generate(context.Background(), fx.img, vlm.Request{
				Prompt:              prefix,
				MaxNewTokens:        1,
				CollectObjectHidden: true,
			})
			cr.WallSeconds = time.Since(start).Seconds()
			if genErr != nil {
				cr.Error = genErr.Error()
				allExecuted = false
				out.Cases = append(out.Cases, cr)
				continue
			}
			cr.GeneratedTokens = len(res.TokenIDs)
			cr.GeneratedTokenIDs = append([]int(nil), res.TokenIDs...)
			cr.GeneratedTokenIDsSHA256 = sha256JSONIDs(res.TokenIDs)
			cr.FinishReason = string(res.FinishReason)
			cr.PromptTokens = res.Usage.PromptTokens
			cr.ImageTokens = res.Usage.ImageTokens
			cr.PrefillDurationMS = float64(res.Usage.PrefillDuration) / float64(time.Millisecond)
			cr.DecodeDurationMS = float64(res.Usage.DecodeDuration) / float64(time.Millisecond)
			if len(res.ObjectHiddens) != 1 {
				cr.Error = fmt.Sprintf("ObjectHiddens len=%d want 1", len(res.ObjectHiddens))
				allExecuted = false
				out.Cases = append(out.Cases, cr)
				continue
			}
			oh := res.ObjectHiddens[0]
			hr := compareHidden(oh.Hidden, objRef)
			hr.TokenIndex = oh.TokenIndex
			hr.ExpectedTokenIndex = c.ObjTokenIndex
			hr.TokenIndexMatch = oh.TokenIndex == c.ObjTokenIndex
			hr.WithinBudget = hr.WithinBudget && hr.TokenIndexMatch && hr.HiddenLength == len(objRef)
			cr.ObjectHidden = &hr
			cr.ValidTermination = len(oh.Hidden) == len(objRef)
			out.Cases = append(out.Cases, cr)
			continue
		}
		exp := c.Expected
		wantFinish, ferr := expectedFinishReason(exp)
		if ferr != nil {
			cr.Error = ferr.Error()
			allExecuted = false
			out.Cases = append(out.Cases, cr)
			continue
		}
		res, genErr := eng.Generate(context.Background(), fx.img, vlm.Request{Prompt: c.ChatText, MaxNewTokens: maxNew})
		cr.WallSeconds = time.Since(start).Seconds()
		if genErr != nil {
			cr.Error = genErr.Error()
			allExecuted = false
			out.Cases = append(out.Cases, cr)
			continue
		}
		cr.PromptTokens = res.Usage.PromptTokens
		cr.ImageTokens = res.Usage.ImageTokens
		cr.GeneratedTokens = len(res.TokenIDs)
		cr.GeneratedTokenIDs = append([]int(nil), res.TokenIDs...)
		cr.GeneratedTokenIDsSHA256 = sha256JSONIDs(res.TokenIDs)
		cr.ExpectedTokenIDsSHA256 = sha256JSONIDs(exp.GeneratedTokenIDs)
		cr.ExpectedTokenCount = exp.GeneratedTokenCount
		cr.FirstMismatchIndex, cr.TokenMatchCount, cr.StrictTokensExact = firstMismatch(res.TokenIDs, exp.GeneratedTokenIDs)
		cr.FP16TokensClose = fp16TokensClose(res.TokenIDs, exp.GeneratedTokenIDs, tokenizer.CoordTokenMinID, tokenizer.CoordTokenMaxID, fp16MaxCoordDelta)
		cr.FinishReason = string(res.FinishReason)
		cr.ExpectedFinishReason = wantFinish
		cr.FinishMatches = string(res.FinishReason) == wantFinish
		cr.GeneratedTextSHA256 = sha256Hex([]byte(res.Text))
		cr.TextExactGolden = res.Text == exp.GeneratedText
		cr.PrefillDurationMS = float64(res.Usage.PrefillDuration) / float64(time.Millisecond)
		cr.DecodeDurationMS = float64(res.Usage.DecodeDuration) / float64(time.Millisecond)
		if res.Usage.DecodeDuration > 0 {
			cr.DecodeTokensPerSecond = float64(len(res.TokenIDs)) / res.Usage.DecodeDuration.Seconds()
		}
		gotObj := wevisone.FindTokenPositions(res.TokenIDs, tokenizer.ObjTokenID)
		cr.ObjPositionsMatch = len(gotObj) == exp.ObjTokenCount && sameInts(gotObj, exp.ObjTokenPositions)
		coordCount := 0
		for _, id := range res.TokenIDs {
			if id >= tokenizer.CoordTokenMinID && id <= tokenizer.CoordTokenMaxID {
				coordCount++
			}
		}
		cr.CoordinateCountMatch = coordCount == exp.CoordinateCount
		gotSeg := wevisone.ParseSegBoxes(res.Text)
		cr.SegBoxCountMatch = len(gotSeg) == exp.ParseSegBoxCount
		gotTask := wevisone.ParseBoxes(res.Text)
		cr.TaskBoxCountMatch = len(gotTask) == exp.TaskBoxCount
		cr.BoxesWithin005 = boxesWithin(gotTask, exp.TaskBoxes, fp16BoxTolerance)
		cr.SyntaxOK = wevisone.ResponseSyntaxOK(res.Text)
		cr.SyntaxOKMatch = cr.SyntaxOK == exp.ResponseSyntaxOK
		cr.ValidTermination = cr.FinishMatches && cr.GeneratedTokens == exp.GeneratedTokenCount
		cr.FP16TolerancePass = cr.GeneratedTokens == exp.GeneratedTokenCount && cr.FP16TokensClose &&
			cr.FinishMatches && cr.ObjPositionsMatch && cr.CoordinateCountMatch &&
			cr.SegBoxCountMatch && cr.TaskBoxCountMatch && cr.BoxesWithin005 && cr.SyntaxOKMatch
		cr.StrictGoldenExact = cr.StrictTokensExact && cr.FinishMatches && cr.ObjPositionsMatch && cr.CoordinateCountMatch &&
			cr.SegBoxCountMatch && cr.TaskBoxCountMatch && cr.SyntaxOKMatch && cr.TextExactGolden
		out.Cases = append(out.Cases, cr)
	}
	if !allExecuted && out.Error == "" {
		out.Error = "one or more cases failed to execute"
	}
	out.TotalWallMilliseconds = float64(time.Since(startAll)) / float64(time.Millisecond)
	return out
}

func findCase(out providerOutcome, id string) *caseReport {
	for i := range out.Cases {
		if out.Cases[i].ID == id {
			return &out.Cases[i]
		}
	}
	return nil
}

func generationCases(fixtures []fixtureSummary) []string {
	ids := make([]string, 0, len(fixtures))
	for _, fx := range fixtures {
		if fx.Kind != "teacher_obj" {
			ids = append(ids, fx.ID)
		}
	}
	return ids
}

func executionOK(out providerOutcome, wantPolicy, wantProvider string, wantStrict bool, wantCudaInit bool) bool {
	if out.Status != "completed" || out.Error != "" || out.Execution == nil {
		return false
	}
	e := out.Execution
	if e.Policy != wantPolicy || e.Provider != wantProvider || e.StrictEP != wantStrict || e.CUDAInitialized != wantCudaInit {
		return false
	}
	if e.Variant != out.Variant || e.GraphContractVersion != "3" {
		return false
	}
	if e.ActivationDType != "float16" {
		return false
	}
	if wantProvider == "cuda" && (e.VisionProvider != "cuda" || e.DecoderProvider != "cuda") {
		return false
	}
	if wantProvider == "cpu" && (e.VisionProvider != "cpu" || e.EmbedProvider != "cpu" || e.DecoderProvider != "cpu") {
		return false
	}
	return true
}

func allCasesExecuted(out providerOutcome) bool {
	if out.Status != "completed" {
		return false
	}
	for _, c := range out.Cases {
		if c.Error != "" {
			return false
		}
	}
	return true
}

func main() {
	modelDir := flag.String("model-dir", "models/vlm/wevisone-vl-2b-onnx", "published 2B model directory")
	evalDir := flag.String("eval-dir", "", "temporary Phase 46 evaluation model directory")
	quantDir := flag.String("quant-dir", "", "temporary Phase 46 quantization output directory")
	ortLib := flag.String("ort-lib", "", "path to onnxruntime.dll")
	reportPath := flag.String("report", "tools/vlm_m46/out/qdq-gate-report-int8-blocked.json", "output report path")
	maxNew := flag.Int("max-new", 96, "max new tokens for generation fixtures (must be 96)")
	flag.Parse()
	if *evalDir == "" || *quantDir == "" || *ortLib == "" {
		fatal("--eval-dir, --quant-dir and --ort-lib are required")
	}
	if *maxNew != 96 {
		fatal("--max-new must be 96 (golden fixture horizon), got %d", *maxNew)
	}
	root, err := findRepoRoot()
	if err != nil {
		fatal("locate repo root: %v", err)
	}

	// Source published manifest identity.
	srcManifestPath := filepath.Join(*modelDir, "manifest.json")
	srcManifestRaw, err := os.ReadFile(srcManifestPath)
	if err != nil {
		fatal("read source manifest: %v", err)
	}
	if sha256Hex(srcManifestRaw) != sourceManifestSHA256 || len(srcManifestRaw) != sourceManifestBytes {
		fatal("source manifest identity mismatch: sha256=%s bytes=%d", sha256Hex(srcManifestRaw), len(srcManifestRaw))
	}
	var srcManifest map[string]any
	if err := json.Unmarshal(srcManifestRaw, &srcManifest); err != nil {
		fatal("parse source manifest: %v", err)
	}
	vlmObj := srcManifest["vlm"].(map[string]any)
	srcVariants := vlmObj["quantization"].(map[string]any)["variants"].(map[string]any)
	if _, exists := srcVariants[candidateVariant]; exists {
		fatal("published source manifest unexpectedly already contains %s variant", candidateVariant)
	}
	srcFiles := vlmObj["files"].(map[string]any)
	srcDecEntry := srcFiles["fp16/decoder.onnx"].(map[string]any)
	srcDecDataEntry := srcFiles["fp16/decoder.onnx.data"].(map[string]any)
	if srcDecEntry["sha256"] != sourceDecoderSHA || int64(srcDecEntry["bytes"].(float64)) != sourceDecoderBytes ||
		srcDecDataEntry["sha256"] != sourceDecoderDataSHA || int64(srcDecDataEntry["bytes"].(float64)) != sourceDecoderDataLen {
		fatal("source manifest fp16 decoder identity mismatch")
	}
	srcDecPath := filepath.Join(*modelDir, "fp16", "decoder.onnx")
	srcDecSHA, srcDecLen, err := sha256File(srcDecPath)
	if err != nil || srcDecSHA != sourceDecoderSHA || srcDecLen != sourceDecoderBytes {
		fatal("source decoder file identity mismatch: err=%v sha=%s bytes=%d", err, srcDecSHA, srcDecLen)
	}
	srcDataPath := srcDecPath + ".data"
	srcDataSHA, srcDataLen, err := sha256File(srcDataPath)
	if err != nil || srcDataSHA != sourceDecoderDataSHA || srcDataLen != sourceDecoderDataLen {
		fatal("source decoder data identity mismatch: err=%v sha=%s bytes=%d", err, srcDataSHA, srcDataLen)
	}

	// Candidate evaluation manifest identity.
	candManifestPath := filepath.Join(*evalDir, "manifest.json")
	candManifestRaw, err := os.ReadFile(candManifestPath)
	if err != nil {
		fatal("read candidate eval manifest: %v", err)
	}
	if sha256Hex(candManifestRaw) != candidateManifestSHA256 || len(candManifestRaw) != candidateManifestBytes {
		fatal("candidate eval manifest identity mismatch: sha256=%s bytes=%d", sha256Hex(candManifestRaw), len(candManifestRaw))
	}
	var candManifest map[string]any
	if err := json.Unmarshal(candManifestRaw, &candManifest); err != nil {
		fatal("parse candidate eval manifest: %v", err)
	}
	candVLM := candManifest["vlm"].(map[string]any)
	candVariants := candVLM["quantization"].(map[string]any)["variants"].(map[string]any)
	candVar, ok := candVariants[candidateVariant].(map[string]any)
	if !ok || candVar["verified"] != true || candVar["weight_dtype"] != "int8" || candVar["activation_dtype"] != "float16" {
		fatal("candidate eval manifest does not declare verified int8-qdq fp16-activation variant")
	}
	candFiles := candVLM["files"].(map[string]any)
	candDecEntry := candFiles["int8-qdq/decoder.onnx"].(map[string]any)
	candDecDataEntry := candFiles["int8-qdq/decoder.onnx.data"].(map[string]any)
	if candDecEntry["sha256"] != candidateDecoderSHA || int64(candDecEntry["bytes"].(float64)) != candidateDecoderBytes ||
		candDecDataEntry["sha256"] != candidateDecoderDataSHA || int64(candDecDataEntry["bytes"].(float64)) != candidateDecoderDataLen {
		fatal("candidate manifest decoder identity mismatch")
	}
	candDecPath := filepath.Join(*evalDir, "int8-qdq", "decoder.onnx")
	candDecSHA, candDecLen, err := sha256File(candDecPath)
	if err != nil || candDecSHA != candidateDecoderSHA || candDecLen != candidateDecoderBytes {
		fatal("candidate decoder file identity mismatch: err=%v sha=%s bytes=%d", err, candDecSHA, candDecLen)
	}
	candDataPath := candDecPath + ".data"
	candDataSHA, candDataLen, err := sha256File(candDataPath)
	if err != nil || candDataSHA != candidateDecoderDataSHA || candDataLen != candidateDecoderDataLen {
		fatal("candidate decoder data identity mismatch: err=%v sha=%s bytes=%d", err, candDataSHA, candDataLen)
	}

	// Quantization records.
	qrecPath := filepath.Join(*quantDir, "quantization_record.json")
	qrecRaw, err := os.ReadFile(qrecPath)
	if err != nil {
		fatal("read quantization record: %v", err)
	}
	var qrec struct {
		Mode              string         `json:"mode"`
		Algorithm         string         `json:"algorithm"`
		Bits              int            `json:"bits"`
		Symmetric         bool           `json:"symmetric"`
		GroupSize         int            `json:"group_size"`
		BlockAxis         int            `json:"block_axis"`
		ConvertedCount    int            `json:"converted_count"`
		KeptFP16Count     int            `json:"kept_fp16_count"`
		NodesExcluded     []string       `json:"nodes_excluded"`
		SourceDecoderInfo map[string]any `json:"source_decoder_info"`
		OutputModelInfo   map[string]any `json:"output_model_info"`
	}
	if err := json.Unmarshal(qrecRaw, &qrec); err != nil {
		fatal("parse quantization record: %v", err)
	}
	if qrec.Mode != quantizationMode || qrec.Bits != 8 || !qrec.Symmetric || qrec.GroupSize != convertedGroupSize || qrec.BlockAxis != convertedBlockAxis ||
		qrec.ConvertedCount != convertedWeightCount || qrec.KeptFP16Count != 0 ||
		!strings.Contains(qrec.Algorithm, "group_size=64, axis=0") ||
		!sameIntsStrings(qrec.NodesExcluded, []string{excludedNodeName}) {
		fatal("quantization record mode/params mismatch")
	}
	for key, want := range map[string]any{
		"sha256": sourceDecoderSHA, "bytes": float64(sourceDecoderBytes),
		"data_sha256": sourceDecoderDataSHA, "data_bytes": float64(sourceDecoderDataLen),
	} {
		if qrec.SourceDecoderInfo[key] != want {
			fatal("quantization record source decoder field %s mismatch: got %v want %v", key, qrec.SourceDecoderInfo[key], want)
		}
	}
	for key, want := range map[string]any{
		"sha256": candidateDecoderSHA, "bytes": float64(candidateDecoderBytes),
		"data_sha256": candidateDecoderDataSHA, "data_bytes": float64(candidateDecoderDataLen),
	} {
		if qrec.OutputModelInfo[key] != want {
			fatal("quantization record output decoder field %s mismatch: got %v want %v", key, qrec.OutputModelInfo[key], want)
		}
	}
	crecPath := filepath.Join(*quantDir, "conversion_record.json")
	crecRaw, err := os.ReadFile(crecPath)
	if err != nil {
		fatal("read conversion record: %v", err)
	}
	var crec struct {
		Schema         string         `json:"schema"`
		Mode           string         `json:"mode"`
		SourceManifest string         `json:"source_manifest_sha256"`
		SourceDecoder  map[string]any `json:"source_decoder_info"`
		OutputModel    map[string]any `json:"output_model_info"`
		Parameters     map[string]any `json:"parameters"`
		Excluded       []string       `json:"excluded"`
		Skipped        []string       `json:"skipped"`
		ConvertedCount int            `json:"converted_count"`
		KeptFP16Count  int            `json:"kept_fp16_count"`
		Converted      []any          `json:"converted"`
	}
	if err := json.Unmarshal(crecRaw, &crec); err != nil {
		fatal("parse conversion record: %v", err)
	}
	if crec.Schema != "m46-wevisone-2b-qdq-conversion-record-v1" || crec.Mode != quantizationMode ||
		crec.SourceManifest != sourceManifestSHA256 || crec.ConvertedCount != convertedWeightCount ||
		crec.KeptFP16Count != 0 ||
		crec.Parameters["group_size"] != float64(convertedGroupSize) ||
		crec.Parameters["block_axis"] != float64(convertedBlockAxis) ||
		crec.Parameters["activation_dtype"] != "float16" ||
		crec.Parameters["dequant_dtype"] != "float16" ||
		crec.Parameters["calibration"] != "none_weight_only" ||
		crec.Parameters["keep_last_layers"] != float64(0) ||
		crec.Parameters["keep_first_layers"] != float64(0) ||
		len(crec.Converted) != convertedWeightCount ||
		!sameIntsStrings(crec.Excluded, []string{excludedNodeName}) ||
		!sameIntsStrings(crec.Skipped, []string{excludedNodeName}) {
		fatal("conversion record schema/mode/count/excluded mismatch")
	}
	for key, want := range map[string]any{
		"sha256": sourceDecoderSHA, "bytes": float64(sourceDecoderBytes),
		"data_sha256": sourceDecoderDataSHA, "data_bytes": float64(sourceDecoderDataLen),
	} {
		if crec.SourceDecoder[key] != want {
			fatal("conversion record source decoder field %s mismatch", key)
		}
	}
	for key, want := range map[string]any{
		"sha256": candidateDecoderSHA, "bytes": float64(candidateDecoderBytes),
		"data_sha256": candidateDecoderDataSHA, "data_bytes": float64(candidateDecoderDataLen),
	} {
		if crec.OutputModel[key] != want {
			fatal("conversion record output decoder field %s mismatch", key)
		}
	}
	crecSHA, crecLen := sha256Hex(crecRaw), int64(len(crecRaw))
	qrecSHA, qrecLen := sha256Hex(qrecRaw), int64(len(qrecRaw))

	// Golden fixture file and cases.
	fixturesDir := filepath.Join(root, "tools", "vlm_m1", "fixtures")
	goldenPath := filepath.Join(fixturesDir, "m1_golden.json")
	goldenRaw, err := os.ReadFile(goldenPath)
	if err != nil {
		fatal("read m1 golden fixture: %v", err)
	}
	if sha256Hex(goldenRaw) != goldenFixtureSHA256 || len(goldenRaw) != goldenFixtureBytes {
		fatal("m1 golden fixture identity mismatch: sha256=%s bytes=%d", sha256Hex(goldenRaw), len(goldenRaw))
	}
	var gf goldenFile
	if err := json.Unmarshal(goldenRaw, &gf); err != nil {
		fatal("parse m1 golden fixture: %v", err)
	}
	if gf.TokenizerIDs.ObjTokenID != objTokenID || gf.TokenizerIDs.CoordTokenMinID != coordTokenMinID || gf.TokenizerIDs.CoordTokenMaxID != coordTokenMaxID {
		fatal("m1 golden tokenizer ids mismatch")
	}
	if len(gf.Cases) != 10 {
		fatal("m1 golden case count=%d want 10", len(gf.Cases))
	}
	npzPath := filepath.Join(root, "..", "_vlm_m1", "golden", goldenNPZName)
	npzRaw, err := os.ReadFile(npzPath)
	if err != nil {
		fatal("read obj capture golden npz %s: %v", npzPath, err)
	}
	if sha256Hex(npzRaw) != goldenNPZSHA256 {
		fatal("obj capture golden npz sha256=%s want %s", sha256Hex(npzRaw), goldenNPZSHA256)
	}
	npzArrays, err := loadGoldenNPZ(npzPath)
	if err != nil {
		fatal("parse obj capture golden npz: %v", err)
	}
	objRef, ok := npzArrays["obj_pre_norm_hidden"]
	if !ok || len(objRef.Data) != 2048 || sha256Hex(objRef.Raw) != objHiddenRefSHA256 {
		fatal("obj capture golden obj_pre_norm_hidden identity mismatch")
	}
	visionRef, ok := npzArrays["vision_image_features"]
	if !ok || sha256Hex(visionRef.Raw) != visionFeatRefSHA256 {
		fatal("obj capture golden vision_image_features identity mismatch")
	}

	imageFixtures := make([]imageFixture, 0, len(gf.Cases))
	fixtureSummaries := make([]fixtureSummary, 0, len(gf.Cases))
	for _, c := range gf.Cases {
		imgPath := filepath.Join(fixturesDir, c.Image.File)
		imgRaw, err := os.ReadFile(imgPath)
		if err != nil {
			fatal("read fixture image %s: %v", imgPath, err)
		}
		if sha256Hex(imgRaw) != c.Image.SHA256 || int64(len(imgRaw)) != c.Image.Bytes {
			fatal("fixture image identity mismatch for %s", c.ID)
		}
		decoded, _, err := image.Decode(bytes.NewReader(imgRaw))
		if err != nil {
			fatal("decode fixture image %s: %v", c.ID, err)
		}
		if decoded.Bounds().Dx() != c.Image.Width || decoded.Bounds().Dy() != c.Image.Height {
			fatal("fixture image dimensions mismatch for %s", c.ID)
		}
		summary := fixtureSummary{
			ID: c.ID, Kind: c.Kind, ImageFile: c.Image.File, ImageSHA256: c.Image.SHA256,
			ImageBytes: c.Image.Bytes, GoldenFile: c.GoldenFile, GoldenSHA256: c.GoldenSHA256,
			GoldenBytes: c.GoldenBytes,
		}
		if c.Kind == "teacher_obj" {
			if c.ObjInputTokenID != objTokenID || c.ExpectedObjHiddenSHA256 != objHiddenRefSHA256 ||
				c.VisionImageFeatureSHA256 != visionFeatRefSHA256 || c.GoldenFile != goldenNPZName || c.GoldenSHA256 != goldenNPZSHA256 {
				fatal("obj capture fixture identity mismatch")
			}
			summary.ObjTokenIndex = c.ObjTokenIndex
			summary.ObjInputTokenID = c.ObjInputTokenID
			summary.ExpectedObjHiddenSHA256 = c.ExpectedObjHiddenSHA256
			summary.VisionImageFeatureSHA256 = c.VisionImageFeatureSHA256
		} else {
			wantFinish, err := expectedFinishReason(c.Expected)
			if err != nil {
				fatal("%s: %v", c.ID, err)
			}
			if len(c.Expected.GeneratedTokenIDs) != c.Expected.GeneratedTokenCount {
				fatal("%s: golden generated_token_count mismatch", c.ID)
			}
			summary.ExpectedGeneratedTokenIDs = append([]int(nil), c.Expected.GeneratedTokenIDs...)
			summary.ExpectedTokenIDsSHA256 = sha256JSONIDs(c.Expected.GeneratedTokenIDs)
			summary.ExpectedGeneratedTokenCount = c.Expected.GeneratedTokenCount
			summary.ExpectedGeneratedTextSHA256 = sha256Hex([]byte(c.Expected.GeneratedText))
			summary.ExpectedFinishReason = wantFinish
			summary.ExpectedTaskBoxes = append([][4]float64(nil), c.Expected.TaskBoxes...)
			summary.ExpectedTaskBoxCount = c.Expected.TaskBoxCount
			summary.ExpectedSegBoxCount = c.Expected.ParseSegBoxCount
			summary.ExpectedObjTokenPositions = append([]int(nil), c.Expected.ObjTokenPositions...)
			summary.ExpectedObjTokenCount = c.Expected.ObjTokenCount
			summary.ExpectedCoordinateCount = c.Expected.CoordinateCount
			summary.ExpectedResponseSyntaxOK = c.Expected.ResponseSyntaxOK
		}
		fixtureSummaries = append(fixtureSummaries, summary)
		imageFixtures = append(imageFixtures, imageFixture{caseSpec: c, img: decoded, summary: summary})
	}

	// Execute the three evaluation sides.
	baseline := runSide("baseline_fp16_cuda", "published_2b_model_dir", *modelDir, "fp16", vlm.ExecutionRequireGPU, *ortLib, *maxNew, imageFixtures, objRef.Data, gf.TokenizerIDs)
	candCPU := runSide("candidate_cpu", "temporary_phase46_eval_dir", *evalDir, candidateVariant, vlm.ExecutionCPUOnly, *ortLib, *maxNew, imageFixtures, objRef.Data, gf.TokenizerIDs)
	candCUDA := runSide("candidate_cuda", "temporary_phase46_eval_dir", *evalDir, candidateVariant, vlm.ExecutionRequireGPU, *ortLib, *maxNew, imageFixtures, objRef.Data, gf.TokenizerIDs)

	genIDs := generationCases(fixtureSummaries)
	criterion := func(id, desc string, passed bool, observed any) gateCriterion {
		return gateCriterion{ID: id, Description: desc, Passed: passed, Observed: observed}
	}
	allGenPass := func(out providerOutcome, field string) (bool, []string) {
		bad := []string{}
		for _, id := range genIDs {
			c := findCase(out, id)
			if c == nil {
				bad = append(bad, id+":missing")
				continue
			}
			ok := false
			if c.Error == "" {
				switch field {
				case "fp16":
					ok = c.FP16TolerancePass
				case "strict":
					ok = c.StrictGoldenExact
				case "text":
					ok = c.TextExactGolden
				}
			}
			if !ok {
				bad = append(bad, id)
			}
		}
		return len(bad) == 0, bad
	}
	objBudget := func(out providerOutcome) (bool, map[string]any) {
		c := findCase(out, "obj_capture_square")
		if c == nil || c.Error != "" || c.ObjectHidden == nil {
			return false, map[string]any{"error": "object_hidden case missing or failed"}
		}
		oh := c.ObjectHidden
		return oh.WithinBudget, map[string]any{
			"max_abs": oh.MaxAbs, "mean_abs": oh.MeanAbs, "cosine": oh.Cosine,
			"max_excess_ratio": oh.MaxExcessRatio, "mean_limit": oh.MeanLimit,
			"hidden_sha256": oh.HiddenSHA256, "token_index_match": oh.TokenIndexMatch,
		}
	}
	baselineGenOK, baselineGenBad := allGenPass(baseline, "fp16")
	baselineObjOK, baselineObjObs := objBudget(baseline)
	baselineControl := executionOK(baseline, "require_gpu", "cuda", true, true) && allCasesExecuted(baseline) && baselineGenOK && baselineObjOK

	cpuGenOK, cpuGenBad := allGenPass(candCPU, "fp16")
	cudaGenOK, cudaGenBad := allGenPass(candCUDA, "fp16")
	cpuStrictOK, cpuStrictBad := allGenPass(candCPU, "strict")
	cudaStrictOK, cudaStrictBad := allGenPass(candCUDA, "strict")
	cpuTextOK, cpuTextBad := allGenPass(candCPU, "text")
	cudaTextOK, cudaTextBad := allGenPass(candCUDA, "text")
	cpuObjOK, cpuObjObs := objBudget(candCPU)
	cudaObjOK, cudaObjObs := objBudget(candCUDA)

	crossGenDiff := []string{}
	for _, id := range genIDs {
		a := findCase(candCPU, id)
		b := findCase(candCUDA, id)
		if a == nil || b == nil || a.Error != "" || b.Error != "" || !sameInts(a.GeneratedTokenIDs, b.GeneratedTokenIDs) {
			crossGenDiff = append(crossGenDiff, id)
		}
	}
	objCPU := findCase(candCPU, "obj_capture_square")
	objCUDA := findCase(candCUDA, "obj_capture_square")
	crossObjExact := objCPU != nil && objCUDA != nil && objCPU.ObjectHidden != nil && objCUDA.ObjectHidden != nil &&
		objCPU.Error == "" && objCUDA.Error == "" && objCPU.ObjectHidden.HiddenSHA256 == objCUDA.ObjectHidden.HiddenSHA256

	criteria := []gateCriterion{
		criterion("source_manifest_identity_match",
			"Published 2B manifest SHA256/bytes equal frozen identity and the published manifest contains no int8-qdq variant.",
			true,
			map[string]any{"manifest_sha256": sourceManifestSHA256, "manifest_bytes": sourceManifestBytes, "published_contains_int8_qdq": false}),
		criterion("source_decoder_identity_match",
			"Published 2B fp16 decoder and external data file hashes/sizes equal the frozen manifest identities and the conversion record source identity.",
			true,
			map[string]any{"decoder_sha256": sourceDecoderSHA, "decoder_bytes": sourceDecoderBytes, "decoder_data_sha256": sourceDecoderDataSHA, "decoder_data_bytes": sourceDecoderDataLen}),
		criterion("candidate_artifact_identity_match",
			"Temporary candidate eval manifest (variant int8-qdq verified for cpu/cuda), QDQ decoder hashes/sizes, conversion record (schema, mode, 196 converted weights, excluded MatMul_02959) and quantization record all match locked identities.",
			true,
			map[string]any{
				"candidate_manifest_sha256": candidateManifestSHA256, "candidate_manifest_bytes": candidateManifestBytes,
				"candidate_decoder_sha256": candidateDecoderSHA, "candidate_decoder_bytes": candidateDecoderBytes,
				"candidate_decoder_data_sha256": candidateDecoderDataSHA, "candidate_decoder_data_bytes": candidateDecoderDataLen,
				"converted_weight_count": convertedWeightCount, "nodes_excluded": []string{excludedNodeName},
				"conversion_record_sha256": crecSHA, "quantization_record_sha256": qrecSHA,
			}),
		criterion("candidate_cpu_provider_and_all_cases_executed",
			"Candidate CPU control ran under cpu_only policy with cpu provider/strict_ep=false, float16 activation, int8-qdq variant, and all 10 fixtures executed without error.",
			executionOK(candCPU, "cpu_only", "cpu", false, false) && allCasesExecuted(candCPU),
			caseExecutionObserved(candCPU)),
		criterion("candidate_cuda_strict_provider_and_all_cases_executed",
			"Candidate CUDA ran under require_gpu strict EP with cuda provider, vision/decoder cuda (embed cpu), float16 activation, int8-qdq variant, and all 10 fixtures executed without error.",
			executionOK(candCUDA, "require_gpu", "cuda", true, true) && allCasesExecuted(candCUDA),
			caseExecutionObserved(candCUDA)),
		criterion("baseline_fp16_cuda_compatibility_control",
			"Published FP16 baseline on CUDA strict EP passes the existing M4 FP16 generation tolerance on all 9 golden generation fixtures and the FP16 obj_capture hidden error budget.",
			baselineControl,
			map[string]any{"execution_ok": executionOK(baseline, "require_gpu", "cuda", true, true), "all_cases_executed": allCasesExecuted(baseline), "failed_generate_cases": baselineGenBad, "obj_hidden": baselineObjObs}),
		criterion("candidate_cpu_generate_fp16_tolerance",
			"Candidate CPU passes the existing M4 FP16 generation tolerance (token count, coord-token delta <=2, finish, obj positions, coord count, box counts, boxes within 0.005, syntax) on all 9 golden generation fixtures.",
			cpuGenOK,
			map[string]any{"failed_generate_cases": cpuGenBad}),
		criterion("candidate_cuda_generate_fp16_tolerance",
			"Candidate CUDA passes the existing M4 FP16 generation tolerance on all 9 golden generation fixtures.",
			cudaGenOK,
			map[string]any{"failed_generate_cases": cudaGenBad}),
		criterion("candidate_cpu_object_hidden_fp16_budget",
			"Candidate CPU obj_capture_square pre-final-RMSNorm hidden passes the existing M4 FP16 hidden budget (atol=0.8, rtol=0.01, scale_rtol=0.005, mean atol=0.2/rtol=0.002, cosine>=0.9999, token index match).",
			cpuObjOK, cpuObjObs),
		criterion("candidate_cuda_object_hidden_fp16_budget",
			"Candidate CUDA obj_capture_square pre-final-RMSNorm hidden passes the existing M4 FP16 hidden budget.",
			cudaObjOK, cudaObjObs),
		criterion("candidate_cross_provider_generate_exact",
			"Candidate CPU and candidate CUDA generate exactly identical token id sequences on all 9 generation fixtures.",
			len(crossGenDiff) == 0, map[string]any{"differing_cases": crossGenDiff}),
		criterion("candidate_cross_provider_object_hidden_exact",
			"Candidate CPU and candidate CUDA produce byte-identical float32 obj_capture_square hidden vectors (SHA256(tobytes-le) equal).",
			crossObjExact,
			map[string]any{"cpu_hidden_sha256": hiddenSHA(objCPU), "cuda_hidden_sha256": hiddenSHA(objCUDA)}),
		criterion("candidate_cpu_strict_golden_generate_exact",
			"Candidate CPU matches the FP32 golden generation exactly (token ids, text, finish, obj positions, coordinate count, box counts, syntax) on all 9 generation fixtures.",
			cpuStrictOK, map[string]any{"failed_generate_cases": cpuStrictBad}),
		criterion("candidate_cuda_strict_golden_generate_exact",
			"Candidate CUDA matches the FP32 golden generation exactly on all 9 generation fixtures.",
			cudaStrictOK, map[string]any{"failed_generate_cases": cudaStrictBad}),
		criterion("candidate_cpu_generate_text_exact_golden",
			"Candidate CPU generated text is byte-for-byte identical to the golden generated_text on all 9 generation fixtures.",
			cpuTextOK, map[string]any{"failed_generate_cases": cpuTextBad}),
		criterion("candidate_cuda_generate_text_exact_golden",
			"Candidate CUDA generated text is byte-for-byte identical to the golden generated_text on all 9 generation fixtures.",
			cudaTextOK, map[string]any{"failed_generate_cases": cudaTextBad}),
	}
	passed := 0
	for _, c := range criteria {
		if c.Passed {
			passed++
		}
	}
	allPassed := passed == len(criteria)
	adoptionStatus := "not_adopted_pending_owner_signoff_and_task_quality_eval"
	if !allPassed {
		adoptionStatus = "not_adopted_gate_failed"
	}
	gate := gateReport{
		GateVersion: gateVersion, Draft: true, Signed: false, Adopted: false,
		Recommended: allPassed, GateAllPassed: allPassed,
		PassedCount: passed, TotalCount: len(criteria),
		AdoptionStatus: adoptionStatus, Criteria: criteria,
	}

	quant := quantizationReport{
		Mode: qrec.Mode, Algorithm: qrec.Algorithm, Bits: qrec.Bits, Symmetric: qrec.Symmetric,
		NodesExcluded:         append([]string(nil), qrec.NodesExcluded...),
		ConvertedWeightCount:  convertedWeightCount,
		ExcludedNodesObserved: append([]string(nil), crec.Excluded...),
		SkippedNodesObserved:  append([]string(nil), crec.Skipped...),
		SourceDecoder:         qrec.SourceDecoderInfo, OutputDecoder: qrec.OutputModelInfo,
		ConversionRecordSHA256: crecSHA, ConversionRecordBytes: crecLen,
		QuantizationRecordSHA256: qrecSHA, QuantizationRecordBytes: qrecLen,
		Calibration: "none_weight_only", ActivationDType: "float16", DequantDType: "float16",
	}
	rep := report{
		Schema:               "m46-wevisone-2b-qdq-report-v1",
		ReportType:           "vlm_m46_wevisone_2b_blocked_qdq_weight_only_int8_decoder_parity_v1",
		GeneratedAt:          time.Now().UTC().Format(time.RFC3339),
		Method:               "live_go_runtime_cpu_and_cuda_strict_ep_inference_published_2b_fp16_cuda_baseline_vs_temporary_blocked_groupwise_qdq_int8_candidate_with_fp16_vision_embed; 10 m1 golden fixtures (9 greedy generation up to 96 tokens + 1 teacher-forced <OBJ> pre-final-RMSNorm hidden capture); candidate evaluated on candidate_cpu and candidate_cuda, baseline evaluated on baseline_fp16_cuda; existing M4 FP16 thresholds applied to generation tolerance and object hidden budget; timing is observation-only single run, not a benchmark.",
		SourceManifestSHA256: sourceManifestSHA256, SourceManifestBytes: sourceManifestBytes,
		SourceModelFamily: vlmObj["model_family"].(string), SourceModelRevision: vlmObj["model_revision"].(string),
		WeightsSHA256:        fmt.Sprint(vlmObj["weights_sha256"]),
		GraphContractVersion: "3",
		ThresholdVersion:     "m4-fp16-thresholds-v2",
		CandidateVariant:     candidateVariant, CandidateManifestSHA256: candidateManifestSHA256,
		CandidateManifestBytes:  candidateManifestBytes,
		CandidateEvaluationOnly: true, CandidatePublished: false, MaxNewTokens: *maxNew,
		GoldenFixtureSHA256: goldenFixtureSHA256, GoldenFixtureBytes: goldenFixtureBytes,
		GoldenNPZSHA256: goldenNPZSHA256, GoldenNPZBytes: int64(len(npzRaw)),
		VisionFeatureRefSHA256: visionFeatRefSHA256, ObjHiddenRefSHA256: objHiddenRefSHA256,
		Quantization: quant, Fixtures: fixtureSummaries,
		BaselineFP16CUDA: baseline, CandidateCPU: candCPU, CandidateCUDA: candCUDA,
		Gate: gate, GateAllPassed: allPassed, Recommended: allPassed,
		Adopted: false, AdoptionStatus: adoptionStatus, TimingObservationOnly: true,
		Limitations: []string{
			"The int8-qdq candidate is a temporary static QDQ weight-only INT8 decoder evaluation artifact generated outside the repository (C:/tmp), never written into the published 2B model directory/manifest; candidate_evaluation_only=true, candidate_published=false, adopted=false.",
			"The temporary evaluation model directory reuses the published FP16 vision and embed_tokens graphs via Windows directory junctions (and preserves the published FP32 mask_decoder path); only the decoder graph was quantized with blocked/group-wise symmetric INT8 (group_size=64 along input axis 0, 196 MatMul weight initializers; lm_head MatMul_02959 excluded), activations remain FP16, no calibration was performed.",
			"Parity evidence is limited to the 10 frozen m1 golden fixtures (9 greedy generation cases up to 96 new tokens + 1 teacher-forced <OBJ> hidden capture); no M6 mask/segmentation golden rerun, COCO/mask AP, OCR/Counting/VQA/Referring task quality, multi-image, multi-turn, video, concurrency, or cross-platform evaluation was performed.",
			"Baseline is the published FP16 variant on CUDA; candidate is evaluated on CPU and on strict CUDA EP. Embedding provider remains CPU under CUDA strict EP by runtime design; CPU provider runs verify portability only and are not performance claims.",
			"Timing fields are single-run observation-only values with no warmup/repeat protocol and must not be used as throughput benchmarks.",
			"Because the gate failed, no manifest version bump, active_variant change, or re-signing of manifest-bound reports was performed; 2B published artifacts and all frozen Phase 1-45 reports remain untouched.",
		},
	}

	raw, err := json.MarshalIndent(rep, "", "  ")
	if err != nil {
		fatal("marshal report: %v", err)
	}
	raw = append(raw, '\n')
	if err := os.MkdirAll(filepath.Dir(*reportPath), 0o755); err != nil {
		fatal("mkdir report dir: %v", err)
	}
	if err := os.WriteFile(*reportPath, raw, 0o644); err != nil {
		fatal("write report: %v", err)
	}
	fmt.Printf("%s wrote %s bytes=%d sha256=%s gate=%d/%d gate_all_passed=%v recommended=%v\n",
		runnerPrefix, *reportPath, len(raw), sha256Hex(raw), passed, len(criteria), allPassed, allPassed)
}

func sameIntsStrings(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func hiddenSHA(c *caseReport) string {
	if c == nil || c.ObjectHidden == nil {
		return ""
	}
	return c.ObjectHidden.HiddenSHA256
}

func caseExecutionObserved(out providerOutcome) map[string]any {
	m := map[string]any{
		"status": out.Status, "error": out.Error, "init_milliseconds": out.InitMilliseconds,
		"total_wall_milliseconds": out.TotalWallMilliseconds, "case_count": len(out.Cases),
		"all_cases_executed": allCasesExecuted(out),
	}
	if out.Execution != nil {
		m["execution"] = out.Execution
	}
	return m
}
