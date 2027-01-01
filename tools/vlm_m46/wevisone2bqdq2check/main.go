// Command wevisone2bqdq2check validates the frozen Phase 46 WeVisOne-VL-2B
// static QDQ weight-only INT8 decoder parity report in pure Go (no
// Python/ONNX/ORT dependency) and optionally binds it to the unchanged
// published 2B FP16/FP32 manifest.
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
	"strings"
	"time"
)

const (
	defaultReportPath = "tools/vlm_m46/out/qdq-gate-report-int8-blocked.json"
	reportSHA256      = "5a51e074b7ef045a33b8ce174db4f2d92edc0b2b88fe71ef117a2dbb4c83a25d"
	reportBytes       = 84313
	reportSchema      = "m46-wevisone-2b-qdq-report-v1"
	reportType        = "vlm_m46_wevisone_2b_blocked_qdq_weight_only_int8_decoder_parity_v1"
	method            = "live_go_runtime_cpu_and_cuda_strict_ep_inference_published_2b_fp16_cuda_baseline_vs_temporary_blocked_groupwise_qdq_int8_candidate_with_fp16_vision_embed; 10 m1 golden fixtures (9 greedy generation up to 96 tokens + 1 teacher-forced <OBJ> pre-final-RMSNorm hidden capture); candidate evaluated on candidate_cpu and candidate_cuda, baseline evaluated on baseline_fp16_cuda; existing M4 FP16 thresholds applied to generation tolerance and object hidden budget; timing is observation-only single run, not a benchmark."

	sourceManifestSHA256 = "671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188"
	sourceManifestBytes  = 19618
	modelFamily          = "wevisone-vl"
	modelRevision        = "tencent/WeVisOne-VL-2B@fcf8c8ca7fa481b514005ef591c8b72bed39618a"
	weightsSHA256        = "5a843ab41b29946a712608a8f27e04149c5923d979d93973dac14ca4565f5f9e"
	graphContract        = "3"
	thresholdVersion     = "m4-fp16-thresholds-v2"
	candidateVariant     = "int8-qdq"
	candidateManifestSHA = "dea74693e3e4a0b54fa246b8315c86a078766e35d1e13a043eef6c273c4a9b0c"
	candidateManifestLen = 17763
	maxNewTokens         = 96
	goldenFixtureSHA256  = "16dd06cf8b35a63db94f93872d6180fb27b95f97d9bca548b81640efdf6af99a"
	goldenFixtureBytes   = 336271
	goldenNPZSHA256      = "5eaa61cdac82100b5f82d811669ac2fb64d4d960dedbc8ed7f03a3c4265e4b9c"
	goldenNPZBytes       = 26461886
	visionFeatRefSHA256  = "20c81bf07c46ba45cb0cbc2a612d15ff7b78b535cc6b14d815de572aae0055a8"
	objHiddenRefSHA256   = "4fc360cce7984d90de32084a74a6eef83893364577883ff823e6c1e1a539ef89"
	objTokenID           = 152678
	coordTokenMinID      = 151669
	coordTokenMaxID      = 152669
	fp16MaxCoordDelta    = 2
	gateVersion          = "m46-wevisone-2b-blocked-qdq-gate-v1-draft"
	adoptionStatusFail   = "not_adopted_gate_failed"
	ortVersion           = "1.32.0"

	sourceDecoderSHA     = "bfae902a1697816119d5b47e5d264bf8f9dc9be14399159687bfe08e7561fa26"
	sourceDecoderBytes   = 540302
	sourceDecoderDataSHA = "8f72a72ade75fee898d4c99305aff1aebcfe886277ca72befc709ce2f1935282"
	sourceDecoderDataLen = 3443949568
	candDecoderSHA       = "f250d686dc78b3b3457cb4098c23cb81b308cd9accfbe96cdebc9298a3bbbd03"
	candDecoderBytes     = 362334
	candDecoderDataSHA   = "5366905db781dfce68def8e05065b80cf5d1db3ba02892655b5c997409dd97d7"
	candDecoderDataLen   = 2078937088
	quantAlgorithm       = "static QDQ weight-only blocked symmetric int8 (group_size=64, axis=0, keep_last_layers=0, keep_first_layers=0, MatMul weights DequantizeLinear->fp16, activations fp16)"
	excludedNode         = "MatMul_02959"
	convertedCount       = 196
	conversionRecSHA     = "3d2b4e4a991ca24c4ed04f3363d3d51aae11050302f89acaa569547d0c0f9e33"
	conversionRecLen     = 34956
	quantRecSHA          = "e97d3cd82887d67d7c806c82245b350446cd281249e32d69e85d23531f8fb981"
	quantRecLen          = 985

	baselineHiddenSHA   = "3a5ab03d89d5e6b6b5a8e9d00dd025aaff9af45ffb5f25dc5b6d61613b12d39f"
	candidateCPUHidden  = "3677999c93523a4112ef8ec455578525273c36511c120991500588a4a60907b9"
	candidateCUDAHidden = "ead2287079aea71f8a4e81739c3c211f6b4aad1bf477f8cfc2997a71e941da12"
	passedCount         = 6
	totalCount          = 16
)

type fixtureMeta struct {
	id        string
	kind      string
	imageSHA  string
	goldenSHA string
	tokenCnt  int
	tokenSHA  string
}

var expectedFixtures = []fixtureMeta{
	{"square_1to1_1obj", "generate", "1eac5098e11f92c90a8f7f6d60ca78968d47b1a2355641844bfc5a908a31a3ff", "c8af6f39d37d87fc096495fdc1651274ac1888a795dd47835c9654d9b1e8fb26", 16, "798b453b84ce56416c0d8dfb2d7d48368f39e35bbeba0b29d1c26a9e94175a91"},
	{"seg_square_1obj", "generate", "1eac5098e11f92c90a8f7f6d60ca78968d47b1a2355641844bfc5a908a31a3ff", "1b82655ea0e60f8dcd673d229754dc6d398805826dea52900292090fc57e524d", 18, "eaa1e8b4715d6239e68ab96c944d74807ae79ea0899ce428a0f04cbbe5b49f40"},
	{"wide_2obj_640x320", "generate", "d8be0c05fe7d39e1b807618befa7b08ea5f1f79b6fd3bcae71cfe85cc7648747", "62d04e210c687116d12defb77bd440f0f1ec25127a442cdf82491af4cd7208af", 16, "469c42bb164334bea1b61c2cce5087db428998f8e7fb4d1c33b8a8a0fc30b40f"},
	{"tall_1obj_320x640", "generate", "e9720db7ce653ad66fbc7408dac55af3acf63396ce527207358712f704ebb38b", "7fe68b63cc732cfc58d6d090a8cda2e5e1a2154da55a0d5c9c2220885a9ac616", 16, "487eca55d81162eeb5d58960a0134a2510aeaaa531584047b2e94c542bc97c49"},
	{"extreme_wide_1024x96", "generate", "ff78fcdc673eb478f549b8a09e402df92b7808629fc0416b040852eb7390ac94", "ce16855530e44a0bc63caf92ad03baa2a093a07d39c27585a9f7d101bedda142", 11, "461928908f935cd83c5d3fd1e7b47e4991ce356f3cc947252131a7c1e461fb9f"},
	{"ocr_chinese_512x256", "generate", "d1a3462a8bcd3b88a34bc4bd2cdbc574dbeaa15d40c62d57de3b1101f9a86f75", "4939a1abb59313fab3cd6f1240988d8d46e7ee8b85a308b73dd2401e9765425b", 12, "a3223441b2d74dcca5f66f5b5e2a6c87dfdf22bde8635fdc82a1a949f2e09ccf"},
	{"blank_empty_320x192", "generate", "4299af5957882f6ebe16ca94ed5121fc8017c932d067ed9a1774ed08537696ab", "1ad6fa3e1378cfefee83ba2d343acd2b73f384a6d6da5ffee81a146d0223b8eb", 11, "f9eef709850421522e69325a168065b13225a5879f1de3a71940b1ac60adca0f"},
	{"multi_5obj_480x480", "generate", "4178b1726772e1d9821888cefa7e07afe96e8bbe214937917456a9b3c48233b6", "78f68d997ac02cb1c7635d4b7036ad0f8de7c24dc0e79d4b4bf75f3b8c36e3e4", 31, "cab0cb8bbd9c7604c8f5a3d7c0ae6165c98ab869caad2f18d379f6ec0ce490bb"},
	{"no_match_unicorn_384x384", "generate", "aa091740a2e70074bc9dfff7c793b76ed684b1b397723ca351b3c8e8e214e821", "0530e8e2ea9c092fb303e1b9a5681807690d95cc747618aea58d121547a0bbb3", 7, "173a5df17529651fe8fce6e0f89a0b09157e9a7673d00bc80433d4f55c5e1909"},
	{"obj_capture_square", "teacher_obj", "1eac5098e11f92c90a8f7f6d60ca78968d47b1a2355641844bfc5a908a31a3ff", goldenNPZSHA256, 0, ""},
}

type fixtureExtra struct {
	textSHA      string
	taskBoxes    int
	segBoxes     int
	objTokens    int
	coords       int
	syntaxOK     bool
	objPositions []int
}

var expectedExtras = map[string]fixtureExtra{
	"square_1to1_1obj":         {"cacd953fba09a29177dda19bf19cbce6ff21e53c36c578cc1f3d47491dab7af4", 2, 0, 0, 8, true, nil},
	"seg_square_1obj":          {"b6b4477e8a2c033529e2481033655973baf8f5a8809c4171c1798ab815207c0c", 2, 2, 2, 8, true, []int{9, 15}},
	"wide_2obj_640x320":        {"424deb68dfe130a9d6e0d411955f548cb5c9252ed6f3c1b397ed13c755e91b8d", 2, 0, 0, 8, true, nil},
	"tall_1obj_320x640":        {"3e0776f390029915a72dd7ebd4e4650bfccbb8f5fb5ded5508dc199f636029d4", 2, 0, 0, 8, true, nil},
	"extreme_wide_1024x96":     {"bd2da1704344b3190cf5edfd1690a6261acf766b33dba6655b641ca6a67c3523", 1, 0, 0, 4, true, nil},
	"ocr_chinese_512x256":      {"68a08fcc97c7f5c43bc4c78cdec8985f8fe4595f22e3e9364eaabfb8969a8883", 1, 0, 0, 4, true, nil},
	"blank_empty_320x192":      {"1f7411ea0bd589d3add3b33ae822f82e4e61cf929456a57c73dcd42c9594c8e2", 1, 0, 0, 4, true, nil},
	"multi_5obj_480x480":       {"c3628cf637beff2d8bb24696273f1985c1cd1636980f5ef5e50d94562e5de922", 5, 0, 0, 20, true, nil},
	"no_match_unicorn_384x384": {"0bedb1fbfb5106ef5bc8390bdf3b5a04ecf79aa15ac2a3ccf5d6d4fe218377dd", 0, 0, 0, 0, true, nil},
}

var expectedLimitations = []string{
	"The int8-qdq candidate is a temporary static QDQ weight-only INT8 decoder evaluation artifact generated outside the repository (C:/tmp), never written into the published 2B model directory/manifest; candidate_evaluation_only=true, candidate_published=false, adopted=false.",
	"The temporary evaluation model directory reuses the published FP16 vision and embed_tokens graphs via Windows directory junctions (and preserves the published FP32 mask_decoder path); only the decoder graph was quantized with blocked/group-wise symmetric INT8 (group_size=64 along input axis 0, 196 MatMul weight initializers; lm_head MatMul_02959 excluded), activations remain FP16, no calibration was performed.",
	"Parity evidence is limited to the 10 frozen m1 golden fixtures (9 greedy generation cases up to 96 new tokens + 1 teacher-forced <OBJ> hidden capture); no M6 mask/segmentation golden rerun, COCO/mask AP, OCR/Counting/VQA/Referring task quality, multi-image, multi-turn, video, concurrency, or cross-platform evaluation was performed.",
	"Baseline is the published FP16 variant on CUDA; candidate is evaluated on CPU and on strict CUDA EP. Embedding provider remains CPU under CUDA strict EP by runtime design; CPU provider runs verify portability only and are not performance claims.",
	"Timing fields are single-run observation-only values with no warmup/repeat protocol and must not be used as throughput benchmarks.",
	"Because the gate failed, no manifest version bump, active_variant change, or re-signing of manifest-bound reports was performed; 2B published artifacts and all frozen Phase 1-45 reports remain untouched.",
}

type decoderInfo struct {
	SHA256     string `json:"sha256"`
	Bytes      int64  `json:"bytes"`
	DataSHA256 string `json:"data_sha256"`
	DataBytes  int64  `json:"data_bytes"`
}

type quantizationReport struct {
	Mode                     string      `json:"mode"`
	Algorithm                string      `json:"algorithm"`
	Bits                     int         `json:"bits"`
	Symmetric                bool        `json:"symmetric"`
	NodesExcluded            []string    `json:"nodes_excluded"`
	ConvertedWeightCount     int         `json:"converted_weight_count"`
	ExcludedNodesObserved    []string    `json:"excluded_nodes_observed"`
	SkippedNodesObserved     []string    `json:"skipped_nodes_observed"`
	SourceDecoderInfo        decoderInfo `json:"source_decoder_info"`
	OutputDecoderInfo        decoderInfo `json:"output_decoder_info"`
	ConversionRecordSHA256   string      `json:"conversion_record_sha256"`
	ConversionRecordBytes    int64       `json:"conversion_record_bytes"`
	QuantizationRecordSHA256 string      `json:"quantization_record_sha256"`
	QuantizationRecordBytes  int64       `json:"quantization_record_bytes"`
	Calibration              string      `json:"calibration"`
	ActivationDType          string      `json:"activation_dtype"`
	DequantDType             string      `json:"dequant_dtype"`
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

func sha256Hex(b []byte) string {
	s := sha256.Sum256(b)
	return hex.EncodeToString(s[:])
}

func sha256JSONIDs(ids []int) string {
	b, err := json.Marshal(ids)
	if err != nil {
		return ""
	}
	return sha256Hex(b)
}

func strictDecode(raw []byte, dst any) error {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(dst); err != nil {
		return fmt.Errorf("decode report: %w", err)
	}
	var extra any
	if err := dec.Decode(&extra); err != io.EOF {
		if err == nil {
			return errors.New("trailing JSON content after report")
		}
		return fmt.Errorf("trailing JSON content after report: %w", err)
	}
	return nil
}

func fp16Close(got, want []int) bool {
	if len(got) != len(want) {
		return false
	}
	for i := range got {
		if got[i] == want[i] {
			continue
		}
		if got[i] < coordTokenMinID || got[i] > coordTokenMaxID || want[i] < coordTokenMinID || want[i] > coordTokenMaxID {
			return false
		}
		d := got[i] - want[i]
		if d < 0 {
			d = -d
		}
		if d > fp16MaxCoordDelta {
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
	if exact {
		first = -1
	} else if first < 0 {
		first = n
	}
	return first, matches, exact
}

func findCase(o *providerOutcome, id string) *caseReport {
	for i := range o.Cases {
		if o.Cases[i].ID == id {
			return &o.Cases[i]
		}
	}
	return nil
}

func validateCase(c *caseReport, fx *fixtureSummary) error {
	if c.ID != fx.ID || c.Kind != fx.Kind {
		return fmt.Errorf("case id/kind=%s/%s want %s/%s", c.ID, c.Kind, fx.ID, fx.Kind)
	}
	if c.Error != "" {
		return fmt.Errorf("case %s error=%q", c.ID, c.Error)
	}
	if fx.Kind == "teacher_obj" {
		if c.ObjectHidden == nil {
			return fmt.Errorf("case %s missing object_hidden", c.ID)
		}
		oh := c.ObjectHidden
		if oh.TokenIndex != 184 || oh.ExpectedTokenIndex != 184 || !oh.TokenIndexMatch {
			return fmt.Errorf("case %s hidden token index/mismatch fields invalid", c.ID)
		}
		if oh.HiddenLength != 2048 || !oh.HiddenFinite {
			return fmt.Errorf("case %s hidden length/finite invalid", c.ID)
		}
		if len(oh.HiddenSHA256) != 64 || len(oh.ReferenceSHA256) != 64 || oh.ReferenceSHA256 != objHiddenRefSHA256 {
			return fmt.Errorf("case %s hidden/reference SHA invalid", c.ID)
		}
		if oh.Atol != 0.8 || oh.Rtol != 0.01 || oh.ScaleRtol != 0.005 || oh.MeanAtol != 0.2 || oh.MeanRtol != 0.002 || oh.CosineMin != 0.9999 {
			return fmt.Errorf("case %s hidden thresholds invalid", c.ID)
		}
		if math.IsNaN(oh.MaxAbs) || math.IsNaN(oh.MeanAbs) || math.IsNaN(oh.Cosine) || math.IsNaN(oh.MaxExcessRatio) ||
			math.IsNaN(oh.ReferenceAbsMax) || math.IsNaN(oh.MeanLimit) || oh.MaxAbs < 0 || oh.MeanAbs < 0 || oh.ReferenceAbsMax <= 0 {
			return fmt.Errorf("case %s hidden metrics invalid", c.ID)
		}
		wantMeanLimit := 0.2 + 0.002*oh.ReferenceAbsMax
		if math.Abs(oh.MeanLimit-wantMeanLimit) > 1e-9 {
			return fmt.Errorf("case %s mean_limit=%g want %g", c.ID, oh.MeanLimit, wantMeanLimit)
		}
		if oh.MaxExcessPass != (oh.MaxExcessRatio <= 1.0001) || oh.MeanPass != (oh.MeanAbs <= oh.MeanLimit) || oh.CosinePass != (oh.Cosine >= 0.9999) {
			return fmt.Errorf("case %s hidden pass booleans inconsistent", c.ID)
		}
		wantWithin := oh.HiddenFinite && oh.TokenIndexMatch && oh.HiddenLength == 2048 && oh.MaxExcessPass && oh.MeanPass && oh.CosinePass
		if oh.WithinBudget != wantWithin {
			return fmt.Errorf("case %s hidden within_budget=%v want %v", c.ID, oh.WithinBudget, wantWithin)
		}
		if c.FinishReason == "" || c.GeneratedTokens != 1 || len(c.GeneratedTokenIDs) != 1 || c.GeneratedTokenIDsSHA256 != sha256JSONIDs(c.GeneratedTokenIDs) {
			return fmt.Errorf("case %s teacher_obj generation metadata invalid", c.ID)
		}
		if !c.ValidTermination {
			return fmt.Errorf("case %s teacher_obj valid_termination=%v want true", c.ID, c.ValidTermination)
		}
		return nil
	}
	if c.ObjectHidden != nil {
		return fmt.Errorf("generation case %s unexpectedly has object_hidden", c.ID)
	}
	if c.GeneratedTokens != len(c.GeneratedTokenIDs) || c.GeneratedTokens <= 0 || c.GeneratedTokens > maxNewTokens {
		return fmt.Errorf("case %s generated_tokens=%d len=%d", c.ID, c.GeneratedTokens, len(c.GeneratedTokenIDs))
	}
	if c.GeneratedTokenIDsSHA256 != sha256JSONIDs(c.GeneratedTokenIDs) {
		return fmt.Errorf("case %s generated token SHA mismatch", c.ID)
	}
	if c.ExpectedTokenCount != fx.ExpectedGeneratedTokenCount || c.ExpectedTokenIDsSHA256 != fx.ExpectedTokenIDsSHA256 {
		return fmt.Errorf("case %s expected token metadata mismatch", c.ID)
	}
	if len(c.GeneratedTokenIDs) != fx.ExpectedGeneratedTokenCount {
		return fmt.Errorf("case %s generated token count mismatch fixture summary", c.ID)
	}
	first, matches, exact := firstMismatch(c.GeneratedTokenIDs, fx.ExpectedGeneratedTokenIDs)
	if c.FirstMismatchIndex != first || c.TokenMatchCount != matches || c.StrictTokensExact != exact {
		return fmt.Errorf("case %s mismatch counts invalid: first=%d/%d matches=%d/%d exact=%v/%v", c.ID, c.FirstMismatchIndex, first, c.TokenMatchCount, matches, c.StrictTokensExact, exact)
	}
	if c.FP16TokensClose != fp16Close(c.GeneratedTokenIDs, fx.ExpectedGeneratedTokenIDs) {
		return fmt.Errorf("case %s fp16_tokens_close inconsistent", c.ID)
	}
	if c.ExpectedFinishReason != fx.ExpectedFinishReason || c.ExpectedFinishReason == "" {
		return fmt.Errorf("case %s expected_finish_reason=%q want %q", c.ID, c.ExpectedFinishReason, fx.ExpectedFinishReason)
	}
	if c.FinishMatches != (c.FinishReason == c.ExpectedFinishReason) {
		return fmt.Errorf("case %s finish_matches inconsistent", c.ID)
	}
	if c.TextExactGolden != (c.GeneratedTextSHA256 == fx.ExpectedGeneratedTextSHA256) || len(c.GeneratedTextSHA256) != 64 {
		return fmt.Errorf("case %s text_exact_golden inconsistent", c.ID)
	}
	if c.PromptTokens <= 0 || c.ImageTokens <= 0 || c.PrefillDurationMS <= 0 || c.DecodeDurationMS <= 0 || c.WallSeconds <= 0 || c.DecodeTokensPerSecond <= 0 {
		return fmt.Errorf("case %s timing/usage fields missing or non-positive", c.ID)
	}
	if c.ValidTermination != (c.FinishMatches && c.GeneratedTokens == fx.ExpectedGeneratedTokenCount) {
		return fmt.Errorf("case %s valid_termination inconsistent", c.ID)
	}
	if c.SyntaxOKMatch != (c.SyntaxOK == fx.ExpectedResponseSyntaxOK) {
		return fmt.Errorf("case %s syntax_ok_match inconsistent", c.ID)
	}
	wantTol := c.GeneratedTokens == fx.ExpectedGeneratedTokenCount && c.FP16TokensClose && c.FinishMatches &&
		c.ObjPositionsMatch && c.CoordinateCountMatch && c.SegBoxCountMatch && c.TaskBoxCountMatch && c.BoxesWithin005 && c.SyntaxOKMatch
	if c.FP16TolerancePass != wantTol {
		return fmt.Errorf("case %s fp16_tolerance_pass=%v want %v", c.ID, c.FP16TolerancePass, wantTol)
	}
	wantStrict := c.StrictTokensExact && c.FinishMatches && c.ObjPositionsMatch && c.CoordinateCountMatch &&
		c.SegBoxCountMatch && c.TaskBoxCountMatch && c.SyntaxOKMatch && c.TextExactGolden
	if c.StrictGoldenExact != wantStrict {
		return fmt.Errorf("case %s strict_golden_exact=%v want %v", c.ID, c.StrictGoldenExact, wantStrict)
	}
	return nil
}

func validateOutcome(o *providerOutcome, role, modelDirKind, variant, policy string, requireGPU bool, fixtures []fixtureSummary, hiddenSHA string, withinBudget bool) error {
	if o.Role != role || o.ModelDirKind != modelDirKind || o.Variant != variant || o.Policy != policy {
		return fmt.Errorf("%s metadata role/dir/variant/policy=%q/%q/%q/%q", role, o.Role, o.ModelDirKind, o.Variant, o.Policy)
	}
	if o.Status != "completed" || o.Error != "" || o.Execution == nil {
		return fmt.Errorf("%s not completed cleanly: status=%q err=%q", role, o.Status, o.Error)
	}
	e := o.Execution
	wantProvider := "cpu"
	if requireGPU {
		wantProvider = "cuda"
	}
	if e.Policy != policy || e.Provider != wantProvider || e.ORTReportedVersion != ortVersion || e.StrictEP != requireGPU || e.CUDAInitialized != requireGPU {
		return fmt.Errorf("%s execution core mismatch: %+v", role, e)
	}
	if e.Variant != variant || e.ActivationDType != "float16" || e.GraphContractVersion != graphContract || e.FallbackReason != "" || e.MaskProvider != "cpu" {
		return fmt.Errorf("%s execution baseline fields mismatch: %+v", role, e)
	}
	if requireGPU {
		if e.VisionProvider != "cuda" || e.DecoderProvider != "cuda" || e.EmbedProvider != "cpu" {
			return fmt.Errorf("%s CUDA provider assignment mismatch: %+v", role, e)
		}
	} else if e.VisionProvider != "cpu" || e.DecoderProvider != "cpu" || e.EmbedProvider != "cpu" {
		return fmt.Errorf("%s CPU provider assignment mismatch: %+v", role, e)
	}
	if !strings.Contains(e.ModelArtifactID, "#manifest-sha256:") {
		return fmt.Errorf("%s artifact id missing manifest hash: %q", role, e.ModelArtifactID)
	}
	if !o.TimingObservationOnly || o.InitMilliseconds <= 0 || o.TotalWallMilliseconds <= 0 || len(o.Cases) != len(fixtures) {
		return fmt.Errorf("%s timing/case count invalid", role)
	}
	if requireGPU && !strings.HasSuffix(e.ModelArtifactID, "#manifest-sha256:"+sourceManifestSHA256) && variant == "fp16" {
		return fmt.Errorf("%s baseline artifact id not bound to source manifest", role)
	}
	if variant == candidateVariant && !strings.HasSuffix(e.ModelArtifactID, "#manifest-sha256:"+candidateManifestSHA) {
		return fmt.Errorf("%s candidate artifact id not bound to candidate manifest", role)
	}
	for i := range fixtures {
		fx := &fixtures[i]
		c := &o.Cases[i]
		if err := validateCase(c, fx); err != nil {
			return fmt.Errorf("%s: %w", role, err)
		}
		if fx.Kind == "teacher_obj" && c.ObjectHidden.HiddenSHA256 != hiddenSHA {
			return fmt.Errorf("%s hidden sha256=%s want %s", role, c.ObjectHidden.HiddenSHA256, hiddenSHA)
		}
		if fx.Kind == "teacher_obj" && c.ObjectHidden.WithinBudget != withinBudget {
			return fmt.Errorf("%s hidden within_budget=%v want %v", role, c.ObjectHidden.WithinBudget, withinBudget)
		}
	}
	return nil
}

func expectedFailedList(o *providerOutcome, fixtures []fixtureSummary, field string) []string {
	bad := []string{}
	for _, fx := range fixtures {
		if fx.Kind == "teacher_obj" {
			continue
		}
		c := findCase(o, fx.ID)
		ok := false
		if c != nil && c.Error == "" {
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
			bad = append(bad, fx.ID)
		}
	}
	return bad
}

func freezeListsEqual(a, b []string) bool {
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

func validateGate(r *report) error {
	g := r.Gate
	if g.GateVersion != gateVersion || !g.Draft || g.Signed || g.Adopted || g.Recommended || g.GateAllPassed ||
		g.PassedCount != passedCount || g.TotalCount != totalCount || g.AdoptionStatus != adoptionStatusFail {
		return fmt.Errorf("gate header mismatch: %+v", g)
	}
	wantIDs := []string{
		"source_manifest_identity_match",
		"source_decoder_identity_match",
		"candidate_artifact_identity_match",
		"candidate_cpu_provider_and_all_cases_executed",
		"candidate_cuda_strict_provider_and_all_cases_executed",
		"baseline_fp16_cuda_compatibility_control",
		"candidate_cpu_generate_fp16_tolerance",
		"candidate_cuda_generate_fp16_tolerance",
		"candidate_cpu_object_hidden_fp16_budget",
		"candidate_cuda_object_hidden_fp16_budget",
		"candidate_cross_provider_generate_exact",
		"candidate_cross_provider_object_hidden_exact",
		"candidate_cpu_strict_golden_generate_exact",
		"candidate_cuda_strict_golden_generate_exact",
		"candidate_cpu_generate_text_exact_golden",
		"candidate_cuda_generate_text_exact_golden",
	}
	if len(g.Criteria) != len(wantIDs) {
		return fmt.Errorf("gate criteria len=%d want %d", len(g.Criteria), len(wantIDs))
	}
	wantPass := []bool{true, true, true, true, true, true, false, false, false, false, false, false, false, false, false, false}
	passed := 0
	for i, id := range wantIDs {
		c := g.Criteria[i]
		if c.ID != id || c.Description == "" || c.Passed != wantPass[i] {
			return fmt.Errorf("gate criterion[%d] id/desc/passed mismatch: id=%q passed=%v", i, c.ID, c.Passed)
		}
		if c.Passed {
			passed++
		}
	}
	if passed != g.PassedCount {
		return fmt.Errorf("gate passed count=%d criteria true=%d", g.PassedCount, passed)
	}
	if g.PassedCount != 6 || g.TotalCount != 16 || g.GateAllPassed || g.Recommended || g.Adopted || g.Signed || !g.Draft {
		return fmt.Errorf("gate outcome/state mismatch")
	}
	// Cross-check observed failed lists against actual case outcomes.
	wantCUDAFailed := []string{"extreme_wide_1024x96", "ocr_chinese_512x256"}
	wantCPUFailed := []string{"ocr_chinese_512x256"}
	if !freezeListsEqual(expectedFailedList(&r.BaselineFP16CUDA, r.Fixtures, "fp16"), []string{}) {
		return fmt.Errorf("baseline fp16 failed cases not empty")
	}
	if !freezeListsEqual(expectedFailedList(&r.CandidateCPU, r.Fixtures, "fp16"), wantCPUFailed) {
		return fmt.Errorf("candidate CPU fp16 failed cases mismatch")
	}
	if !freezeListsEqual(expectedFailedList(&r.CandidateCUDA, r.Fixtures, "fp16"), wantCUDAFailed) {
		return fmt.Errorf("candidate CUDA fp16 failed cases mismatch")
	}
	wantStrictCPU := []string{"square_1to1_1obj", "seg_square_1obj", "wide_2obj_640x320", "tall_1obj_320x640", "extreme_wide_1024x96", "ocr_chinese_512x256", "multi_5obj_480x480"}
	wantStrictCUDA := []string{"square_1to1_1obj", "wide_2obj_640x320", "extreme_wide_1024x96", "ocr_chinese_512x256", "multi_5obj_480x480"}
	if !freezeListsEqual(expectedFailedList(&r.CandidateCPU, r.Fixtures, "strict"), wantStrictCPU) ||
		!freezeListsEqual(expectedFailedList(&r.CandidateCPU, r.Fixtures, "text"), wantStrictCPU) {
		return fmt.Errorf("candidate CPU strict/text failed cases mismatch")
	}
	if !freezeListsEqual(expectedFailedList(&r.CandidateCUDA, r.Fixtures, "strict"), wantStrictCUDA) ||
		!freezeListsEqual(expectedFailedList(&r.CandidateCUDA, r.Fixtures, "text"), wantStrictCUDA) {
		return fmt.Errorf("candidate CUDA strict/text failed cases mismatch")
	}
	// Candidate cross-provider token equality.
	crossDiff := []string{}
	for _, fx := range r.Fixtures {
		if fx.Kind == "teacher_obj" {
			continue
		}
		a := findCase(&r.CandidateCPU, fx.ID)
		b := findCase(&r.CandidateCUDA, fx.ID)
		if a == nil || b == nil || a.Error != "" || b.Error != "" || !sameInts(a.GeneratedTokenIDs, b.GeneratedTokenIDs) {
			crossDiff = append(crossDiff, fx.ID)
		}
	}
	wantCross := []string{"square_1to1_1obj", "seg_square_1obj", "wide_2obj_640x320", "tall_1obj_320x640", "extreme_wide_1024x96", "multi_5obj_480x480"}
	if !freezeListsEqual(crossDiff, wantCross) {
		return fmt.Errorf("candidate cross-provider differing cases=%v want %v", crossDiff, wantCross)
	}
	// Cross-provider hidden SHA difference.
	objCPU := findCase(&r.CandidateCPU, "obj_capture_square")
	objCUDA := findCase(&r.CandidateCUDA, "obj_capture_square")
	if objCPU == nil || objCUDA == nil || objCPU.ObjectHidden == nil || objCUDA.ObjectHidden == nil ||
		objCPU.ObjectHidden.HiddenSHA256 == objCUDA.ObjectHidden.HiddenSHA256 {
		return fmt.Errorf("candidate cross-provider hidden SHA unexpectedly equal or missing")
	}
	// Hidden budget observations.
	for _, pair := range []struct {
		o    *providerOutcome
		want bool
	}{{&r.BaselineFP16CUDA, true}, {&r.CandidateCPU, false}, {&r.CandidateCUDA, false}} {
		c := findCase(pair.o, "obj_capture_square")
		if c == nil || c.ObjectHidden == nil || c.ObjectHidden.WithinBudget != pair.want {
			return fmt.Errorf("%s hidden within_budget mismatch", pair.o.Role)
		}
	}
	// Verify observed failed lists embedded in gate criteria match.
	critByID := map[string]gateCriterion{}
	for _, c := range g.Criteria {
		critByID[c.ID] = c
	}
	obsFailed := func(id string) []string {
		m, ok := critByID[id].Observed.(map[string]any)
		if !ok {
			return nil
		}
		raw, ok := m["failed_generate_cases"].([]any)
		if !ok {
			return nil
		}
		out := make([]string, 0, len(raw))
		for _, v := range raw {
			if s, ok := v.(string); ok {
				out = append(out, s)
			}
		}
		return out
	}
	checkObs := []struct {
		id   string
		want []string
	}{
		{"candidate_cpu_generate_fp16_tolerance", wantCPUFailed},
		{"candidate_cuda_generate_fp16_tolerance", wantCUDAFailed},
		{"candidate_cpu_strict_golden_generate_exact", wantStrictCPU},
		{"candidate_cuda_strict_golden_generate_exact", wantStrictCUDA},
		{"candidate_cpu_generate_text_exact_golden", wantStrictCPU},
		{"candidate_cuda_generate_text_exact_golden", wantStrictCUDA},
	}
	for _, ck := range checkObs {
		if !freezeListsEqual(obsFailed(ck.id), ck.want) {
			return fmt.Errorf("gate criterion %s observed failed list mismatch: %v", ck.id, obsFailed(ck.id))
		}
	}
	if !freezeListsEqual(obsFailed("baseline_fp16_cuda_compatibility_control"), []string{}) {
		return fmt.Errorf("baseline criterion failed list non-empty")
	}
	// Gate criterion 11 observed differing cases.
	m11, ok := critByID["candidate_cross_provider_generate_exact"].Observed.(map[string]any)
	if !ok {
		return fmt.Errorf("cross-provider gate observed missing")
	}
	rawDiff, ok := m11["differing_cases"].([]any)
	if !ok {
		return fmt.Errorf("cross-provider gate observed differing_cases missing")
	}
	gotDiff := make([]string, 0, len(rawDiff))
	for _, v := range rawDiff {
		if s, ok := v.(string); ok {
			gotDiff = append(gotDiff, s)
		}
	}
	if !freezeListsEqual(gotDiff, wantCross) {
		return fmt.Errorf("cross-provider gate observed differing cases mismatch")
	}
	return nil
}

func validateReport(r *report) error {
	if r.Schema != reportSchema || r.ReportType != reportType || r.Method != method {
		return fmt.Errorf("schema/report_type/method mismatch")
	}
	gt, err := time.Parse(time.RFC3339, r.GeneratedAt)
	if err != nil || gt.IsZero() || gt.UTC().Format(time.RFC3339) != r.GeneratedAt {
		return fmt.Errorf("generated_at=%q is not canonical UTC RFC3339", r.GeneratedAt)
	}
	if r.SourceManifestSHA256 != sourceManifestSHA256 || r.SourceManifestBytes != sourceManifestBytes ||
		r.SourceModelFamily != modelFamily || r.SourceModelRevision != modelRevision ||
		r.WeightsSHA256 != weightsSHA256 || r.GraphContractVersion != graphContract || r.ThresholdVersion != thresholdVersion {
		return fmt.Errorf("source model metadata mismatch")
	}
	if r.CandidateVariant != candidateVariant || r.CandidateManifestSHA256 != candidateManifestSHA || r.CandidateManifestBytes != candidateManifestLen {
		return fmt.Errorf("candidate variant/manifest identity mismatch")
	}
	if !r.CandidateEvaluationOnly || r.CandidatePublished || r.MaxNewTokens != maxNewTokens {
		return fmt.Errorf("candidate evaluation flags/max_new_tokens mismatch")
	}
	if r.GoldenFixtureSHA256 != goldenFixtureSHA256 || r.GoldenFixtureBytes != goldenFixtureBytes ||
		r.GoldenNPZSHA256 != goldenNPZSHA256 || r.GoldenNPZBytes != goldenNPZBytes ||
		r.VisionFeatureRefSHA256 != visionFeatRefSHA256 || r.ObjHiddenRefSHA256 != objHiddenRefSHA256 {
		return fmt.Errorf("golden fixture/reference identity mismatch")
	}
	q := r.Quantization
	if q.Mode != "int8-qdq-weight-only" || q.Algorithm != quantAlgorithm || q.Bits != 8 || !q.Symmetric ||
		len(q.NodesExcluded) != 1 || q.NodesExcluded[0] != excludedNode ||
		q.ConvertedWeightCount != convertedCount ||
		len(q.ExcludedNodesObserved) != 1 || q.ExcludedNodesObserved[0] != excludedNode ||
		len(q.SkippedNodesObserved) != 1 || q.SkippedNodesObserved[0] != excludedNode {
		return fmt.Errorf("quantization mode/params/excluded/count mismatch")
	}
	if q.SourceDecoderInfo.SHA256 != sourceDecoderSHA || q.SourceDecoderInfo.Bytes != sourceDecoderBytes ||
		q.SourceDecoderInfo.DataSHA256 != sourceDecoderDataSHA || q.SourceDecoderInfo.DataBytes != sourceDecoderDataLen {
		return fmt.Errorf("quantization source decoder identity mismatch")
	}
	if q.OutputDecoderInfo.SHA256 != candDecoderSHA || q.OutputDecoderInfo.Bytes != candDecoderBytes ||
		q.OutputDecoderInfo.DataSHA256 != candDecoderDataSHA || q.OutputDecoderInfo.DataBytes != candDecoderDataLen {
		return fmt.Errorf("quantization candidate decoder identity mismatch")
	}
	if q.ConversionRecordSHA256 != conversionRecSHA || q.ConversionRecordBytes != conversionRecLen ||
		q.QuantizationRecordSHA256 != quantRecSHA || q.QuantizationRecordBytes != quantRecLen ||
		q.Calibration != "none_weight_only" || q.ActivationDType != "float16" || q.DequantDType != "float16" {
		return fmt.Errorf("quantization record digests/calibration/dtypes mismatch")
	}
	if len(r.Fixtures) != len(expectedFixtures) {
		return fmt.Errorf("fixtures len=%d want %d", len(r.Fixtures), len(expectedFixtures))
	}
	for i, want := range expectedFixtures {
		fx := r.Fixtures[i]
		if fx.ID != want.id || fx.Kind != want.kind || fx.ImageSHA256 != want.imageSHA || fx.GoldenSHA256 != want.goldenSHA {
			return fmt.Errorf("fixture[%d] identity mismatch: %s/%s", i, fx.ID, fx.Kind)
		}
		if fx.ImageBytes <= 0 || fx.GoldenBytes <= 0 || fx.ImageFile == "" || fx.GoldenFile == "" {
			return fmt.Errorf("fixture[%d] missing image/golden file metadata", i)
		}
		if want.kind == "teacher_obj" {
			if fx.ObjTokenIndex != 184 || fx.ObjInputTokenID != objTokenID || fx.ExpectedObjHiddenSHA256 != objHiddenRefSHA256 ||
				fx.VisionImageFeatureSHA256 != visionFeatRefSHA256 || fx.GoldenFile != "case_obj_capture_square.npz" ||
				len(fx.ExpectedGeneratedTokenIDs) != 0 || fx.ExpectedGeneratedTokenCount != 0 {
				return fmt.Errorf("fixture[%d] teacher_obj metadata mismatch", i)
			}
			continue
		}
		if fx.ExpectedGeneratedTokenCount != want.tokenCnt || len(fx.ExpectedGeneratedTokenIDs) != want.tokenCnt ||
			fx.ExpectedTokenIDsSHA256 != want.tokenSHA || fx.ExpectedTokenIDsSHA256 != sha256JSONIDs(fx.ExpectedGeneratedTokenIDs) {
			return fmt.Errorf("fixture[%d] expected token metadata mismatch", i)
		}
		ex := expectedExtras[want.id]
		if fx.ExpectedFinishReason != "stop" || fx.ExpectedGeneratedTextSHA256 != ex.textSHA ||
			fx.ExpectedTaskBoxCount != ex.taskBoxes || fx.ExpectedSegBoxCount != ex.segBoxes ||
			fx.ExpectedObjTokenCount != ex.objTokens || fx.ExpectedCoordinateCount != ex.coords ||
			fx.ExpectedResponseSyntaxOK != ex.syntaxOK ||
			!sameInts(fx.ExpectedObjTokenPositions, ex.objPositions) ||
			fx.ExpectedObjTokenCount != len(fx.ExpectedObjTokenPositions) ||
			fx.ExpectedTaskBoxCount != len(fx.ExpectedTaskBoxes) || fx.ExpectedGeneratedTextSHA256 == "" ||
			len(fx.ExpectedGeneratedTextSHA256) != 64 || fx.ExpectedTaskBoxCount < 0 || fx.ExpectedSegBoxCount < 0 ||
			fx.ExpectedCoordinateCount < 0 {
			return fmt.Errorf("fixture[%d] expected generation metadata inconsistent", i)
		}
		if fx.ObjTokenIndex != 0 || fx.ObjInputTokenID != 0 || fx.ExpectedObjHiddenSHA256 != "" || fx.VisionImageFeatureSHA256 != "" {
			return fmt.Errorf("fixture[%d] generation fixture has unexpected teacher fields", i)
		}
	}
	if err := validateOutcome(&r.BaselineFP16CUDA, "baseline_fp16_cuda", "published_2b_model_dir", "fp16", "require_gpu", true, r.Fixtures, baselineHiddenSHA, true); err != nil {
		return fmt.Errorf("baseline: %w", err)
	}
	if err := validateOutcome(&r.CandidateCPU, "candidate_cpu", "temporary_phase46_eval_dir", candidateVariant, "cpu_only", false, r.Fixtures, candidateCPUHidden, false); err != nil {
		return fmt.Errorf("candidate_cpu: %w", err)
	}
	if err := validateOutcome(&r.CandidateCUDA, "candidate_cuda", "temporary_phase46_eval_dir", candidateVariant, "require_gpu", true, r.Fixtures, candidateCUDAHidden, false); err != nil {
		return fmt.Errorf("candidate_cuda: %w", err)
	}
	if err := validateGate(r); err != nil {
		return err
	}
	if r.GateAllPassed != r.Gate.GateAllPassed || r.Recommended != r.Gate.Recommended || r.GateAllPassed ||
		r.Recommended || r.Adopted || r.AdoptionStatus != adoptionStatusFail || r.Gate.AdoptionStatus != adoptionStatusFail ||
		!r.TimingObservationOnly || r.Gate.Recommended || r.Gate.GateAllPassed || r.Gate.Signed || r.Gate.Adopted {
		return fmt.Errorf("top-level adoption/gate state mismatch")
	}
	if len(r.Limitations) != len(expectedLimitations) {
		return fmt.Errorf("limitations len=%d want %d", len(r.Limitations), len(expectedLimitations))
	}
	for i := range expectedLimitations {
		if r.Limitations[i] != expectedLimitations[i] {
			return fmt.Errorf("limitations[%d] mismatch", i)
		}
	}
	return nil
}

type manifestFile struct {
	SHA256 string `json:"sha256"`
	Bytes  int64  `json:"bytes"`
}

type manifestDoc struct {
	VLM struct {
		ModelFamily          string `json:"model_family"`
		ModelRevision        string `json:"model_revision"`
		WeightsSHA256        string `json:"weights_sha256"`
		GraphContractVersion any    `json:"graph_contract_version"`
		Quantization         struct {
			ActiveVariant string         `json:"active_variant"`
			Variants      map[string]any `json:"variants"`
		} `json:"quantization"`
		Files map[string]manifestFile `json:"files"`
	} `json:"vlm"`
}

func bindManifest(m *manifestDoc, expectedSHA string) error {
	if expectedSHA != "" && expectedSHA != sourceManifestSHA256 {
		return fmt.Errorf("manifest sha256=%s want %s", expectedSHA, sourceManifestSHA256)
	}
	if m.VLM.ModelFamily != modelFamily || m.VLM.ModelRevision != modelRevision || m.VLM.WeightsSHA256 != weightsSHA256 {
		return fmt.Errorf("manifest source model metadata mismatch")
	}
	if m.VLM.GraphContractVersion != float64(3) {
		return fmt.Errorf("manifest graph_contract_version=%v want 3", m.VLM.GraphContractVersion)
	}
	if m.VLM.Quantization.ActiveVariant != "fp32" {
		return fmt.Errorf("manifest active_variant=%q want fp32 (int8-qdq must stay unpublished)", m.VLM.Quantization.ActiveVariant)
	}
	if _, ok := m.VLM.Quantization.Variants["fp32"]; !ok {
		return fmt.Errorf("manifest missing fp32 variant")
	}
	if _, ok := m.VLM.Quantization.Variants["fp16"]; !ok {
		return fmt.Errorf("manifest missing fp16 variant")
	}
	if _, ok := m.VLM.Quantization.Variants[candidateVariant]; ok {
		return fmt.Errorf("manifest must not publish variant %s", candidateVariant)
	}
	dec, ok := m.VLM.Files["fp16/decoder.onnx"]
	if !ok || dec.SHA256 != sourceDecoderSHA || dec.Bytes != sourceDecoderBytes {
		return fmt.Errorf("manifest fp16 decoder entry mismatch")
	}
	decData, ok := m.VLM.Files["fp16/decoder.onnx.data"]
	if !ok || decData.SHA256 != sourceDecoderDataSHA || decData.Bytes != sourceDecoderDataLen {
		return fmt.Errorf("manifest fp16 decoder data entry mismatch")
	}
	if _, ok := m.VLM.Files["int8-qdq/decoder.onnx"]; ok {
		return fmt.Errorf("manifest must not list unpublished int8-qdq decoder file")
	}
	if _, ok := m.VLM.Files["int8-qdq/decoder.onnx.data"]; ok {
		return fmt.Errorf("manifest must not list unpublished int8-qdq decoder data file")
	}
	return nil
}

func run(reportPath, expectedSHA, manifestPath, expectedManifestSHA string) error {
	raw, err := os.ReadFile(reportPath)
	if err != nil {
		return fmt.Errorf("read report: %w", err)
	}
	if len(raw) != reportBytes {
		return fmt.Errorf("report bytes=%d want %d", len(raw), reportBytes)
	}
	sha := sha256Hex(raw)
	if expectedSHA != "" && sha != expectedSHA {
		return fmt.Errorf("report sha256=%s want %s", sha, expectedSHA)
	}
	if expectedManifestSHA != "" && strings.TrimSpace(manifestPath) == "" {
		return errors.New("-expected-manifest-sha256 requires -manifest")
	}
	var rep report
	if err := strictDecode(raw, &rep); err != nil {
		return err
	}
	if err := validateReport(&rep); err != nil {
		return err
	}
	fmt.Printf("OK schema=%s report_sha256=%s bytes=%d variant=%s candidate_manifest_sha256=%s fixture_count=%d gate_all_passed=%v passed=%d/%d recommended=%v adopted=%v\n",
		rep.Schema, sha, len(raw), rep.CandidateVariant, rep.CandidateManifestSHA256, len(rep.Fixtures),
		rep.GateAllPassed, rep.Gate.PassedCount, rep.Gate.TotalCount, rep.Recommended, rep.Adopted)
	if strings.TrimSpace(manifestPath) != "" {
		mraw, err := os.ReadFile(manifestPath)
		if err != nil {
			return fmt.Errorf("read manifest: %w", err)
		}
		mSHA := sha256Hex(mraw)
		if expectedManifestSHA != "" && mSHA != expectedManifestSHA {
			return fmt.Errorf("manifest sha256=%s want %s", mSHA, expectedManifestSHA)
		}
		if mSHA != sourceManifestSHA256 {
			return fmt.Errorf("manifest sha256=%s want frozen 2B manifest %s", mSHA, sourceManifestSHA256)
		}
		var m manifestDoc
		if err := json.Unmarshal(mraw, &m); err != nil {
			return fmt.Errorf("parse manifest: %w", err)
		}
		if err := bindManifest(&m, mSHA); err != nil {
			return err
		}
		fmt.Printf("BOUND manifest_sha256=%s active_variant=fp32 model_revision=%s\n", mSHA, modelRevision)
	}
	return nil
}

func main() {
	reportPath := flag.String("report", defaultReportPath, "frozen Phase 46 report path")
	expectedSHA := flag.String("expected-sha256", "", "expected report SHA-256 (optional but recommended)")
	manifestPath := flag.String("manifest", "", "published WeVisOne-VL-2B manifest path (optional)")
	expectedManifestSHA := flag.String("expected-manifest-sha256", "", "expected manifest SHA-256 (requires -manifest)")
	flag.Parse()
	if err := run(*reportPath, *expectedSHA, *manifestPath, *expectedManifestSHA); err != nil {
		fmt.Fprintf(os.Stderr, "wevisone2bqdqcheck: %v\n", err)
		os.Exit(1)
	}
}
