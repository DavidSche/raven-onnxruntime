// Command qwen3vl4bquantcheck validates frozen Phase 36 Qwen3-VL-4B
// quantization evaluation reports in pure Go (no Python/ONNX/ORT dependency)
// and optionally binds them to the unchanged published Phase 35 FP16 manifest.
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
	"reflect"
	"sort"
	"strings"
	"time"
)

const (
	defaultReportPath = "tools/vlm_m36/out/logits-report-int4.json"
	logitsSchema      = "m36-qwen3vl-4b-quant-logits-report-v1"
	logitsReportType  = "vlm_m36_qwen3vl_4b_quant_logits_parity"
	logitsMethod      = "live_python_cpu_ort_fp16_vision_embed_decoder_vs_candidate_decoder_on_deterministic_fixtures"

	runtimeSchema     = "m36-qwen3vl-4b-quant-runtime-report-v1"
	runtimeReportType = "vlm_m36_qwen3vl_4b_quant_runtime_evaluation"
	runtimeMethod     = "live_go_runtime_cpu_and_cuda_inference_published_fp16_baseline_vs_temporary_quantized_candidate"

	sourceManifestSHA256 = "5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782"
	sourceManifestBytes  = 14984
	modelFamily          = "qwen3-vl"
	modelRevision        = "Qwen/Qwen3-VL-4B-Instruct@ebb281ec70b05090aa6165b016eac8ec08e71b17"
	weightsSHA256        = "0b6fede7f8ae1facb47bac46b1e1e68189aa9a5dacce38a6ce12ddf0966d3209"
	graphContract        = "3"
	thresholdVersion     = "m4-fp16-thresholds-v2"
	ortVersion           = "1.32.0"
	expectedManifestVer  = "1.1.0"
	phase34ReportSHA     = "c1eb99ec3dbdf4aafa49d35e3972a7b8f83b07a20df3baa2bd42b792bd807cff"
	phase34ReportBytes   = 211798
	phase35ReportSHA     = "671b352fc28c3cbb63c23a6f2b136549e7a95f67d5df5ff39dacd1c85c9e4306"
	phase35ReportBytes   = 6688

	sourceDecoderSHA         = "fbeaa4a7fa493fea9c58c89c814fa1c07345288b3541726da43864d1905f636e"
	sourceDecoderBytes       = 765660
	sourceDecoderDataSHA     = "40b4528e8b106332adb14aa0602715e2eabea3991785852a78decee58ba89cf7"
	sourceDecoderDataLen     = 8044544000
	int4CandidateSHA         = "78ed813088dd22f39f18cd533dd64b08bc8899d723aca35bb4e0f9b6a1882bbe"
	int4CandidateBytes       = 449679
	int4CandidateDataSHA     = "e0329fdee5b8044686d74d6f8117258a3609b04513332035bdb172a6bc4feba8"
	int4CandidateDataLen     = 2651714560
	int4CandidateManifestSHA = "bc8862344063c540de7d270868a6cf3343362497247d322466704fee729a4ab0"
	int4CandidateManifestLen = 15006
	int8CandidateSHA         = "dc71968e7286301af6553e144c52b5b5db55b183c13f444a4f7f6ac04868f208"
	int8CandidateBytes       = 4741121
	int8CandidateDataSHA     = "3543e420c0d806184db5da287fe1a1edc690e19af5c31ed70acdb8ffa0a12f9a"
	int8CandidateDataLen     = 4411601920
	int8CandidateManifestSHA = "0d6da88bdabd55c7d31cb3847040203618bfc04cd14f1504018fb9d99dc79702"
	int8CandidateManifestLen = 15007

	canonicalRawSHA = "68610c152ba70d29e1dae1e9ac192f191612870d31cbb97e81fa226b35112bbc"
	canonicalPNGSHA = "c5d4fa12c6cbdd8d6b005c2d1cce889ff589decfe3979760a34de2c5106beb3e"
)

type logitsArtifact struct {
	Path       string `json:"path"`
	Bytes      int64  `json:"bytes"`
	SHA256     string `json:"sha256"`
	DataBytes  int64  `json:"data_bytes,omitempty"`
	DataSHA256 string `json:"data_sha256,omitempty"`
}

type logitsArtifacts struct {
	Vision           logitsArtifact `json:"vision"`
	EmbedTokens      logitsArtifact `json:"embed_tokens"`
	FP16Decoder      logitsArtifact `json:"fp16_decoder"`
	CandidateDecoder logitsArtifact `json:"candidate_decoder"`
}

type ortInfo struct {
	PythonORTVersion string   `json:"python_ort_version"`
	Providers        []string `json:"providers"`
	IntraOpThreads   int      `json:"intra_op_threads"`
}

type metricPair struct {
	MaxAbs      float64 `json:"max_abs"`
	MeanAbs     float64 `json:"mean_abs"`
	Cosine      float64 `json:"cosine"`
	RefL2       float64 `json:"ref_l2"`
	GotL2       float64 `json:"got_l2"`
	Top1Ref     int     `json:"top1_ref"`
	Top1Got     int     `json:"top1_got"`
	Top1Match   bool    `json:"top1_match"`
	Top5Overlap float64 `json:"top5_overlap"`
	Length      int     `json:"length"`
}

type logitsStep struct {
	Step                 int        `json:"step"`
	Phase                string     `json:"phase"`
	InputToken           *int       `json:"input_token"`
	ReferenceArgmaxToken int        `json:"reference_argmax_token"`
	CandidateArgmaxToken int        `json:"candidate_argmax_token"`
	ReferenceRunSeconds  float64    `json:"reference_run_seconds"`
	CandidateRunSeconds  float64    `json:"candidate_run_seconds"`
	Logits               metricPair `json:"logits"`
	Hidden               metricPair `json:"hidden"`
}

type logitsFixture struct {
	Name                                   string       `json:"name"`
	Seed                                   int          `json:"seed"`
	Height                                 int          `json:"height"`
	Width                                  int          `json:"width"`
	Prompt                                 string       `json:"prompt"`
	InputIDsShape                          []int        `json:"input_ids_shape"`
	ImageGridTHW                           [][]int      `json:"image_grid_thw"`
	PixelValuesShape                       []int        `json:"pixel_values_shape"`
	ImageRawRGBSHA256                      string       `json:"image_raw_rgb_sha256"`
	PixelValuesSHA256                      string       `json:"pixel_values_sha256"`
	RopeDeltas                             []float64    `json:"rope_deltas"`
	PromptMaxPosition                      int          `json:"prompt_max_position"`
	ReferenceGreedyTokens                  []int        `json:"reference_greedy_tokens"`
	CandidateArgmaxTokensOnReferencePrefix []int        `json:"candidate_argmax_tokens_on_reference_prefix"`
	Steps                                  []logitsStep `json:"steps"`
}

type logitsSummary struct {
	FixtureCount            int     `json:"fixture_count"`
	ForwardPassesPerFixture int     `json:"forward_passes_per_fixture"`
	TotalForwardPasses      int     `json:"total_forward_passes"`
	Top1MatchCount          int     `json:"top1_match_count"`
	Top1Agreement           float64 `json:"top1_agreement"`
	LogitsMaxAbs            float64 `json:"logits_max_abs"`
	LogitsMeanAbs           float64 `json:"logits_mean_abs"`
	LogitsMinCosine         float64 `json:"logits_min_cosine"`
	LogitsMinTop5Overlap    float64 `json:"logits_min_top5_overlap"`
	HiddenMaxAbs            float64 `json:"hidden_max_abs"`
	HiddenMeanAbs           float64 `json:"hidden_mean_abs"`
	HiddenMinCosine         float64 `json:"hidden_min_cosine"`
}

type logitsReport struct {
	Schema                   string          `json:"schema"`
	ReportType               string          `json:"report_type"`
	GeneratedAt              string          `json:"generated_at"`
	Method                   string          `json:"method"`
	SourceManifestSHA256     string          `json:"source_manifest_sha256"`
	SourceManifestBytes      int64           `json:"source_manifest_bytes"`
	CandidateVariant         string          `json:"candidate_variant"`
	CandidateManifestSHA256  string          `json:"candidate_manifest_sha256"`
	CandidateManifestBytes   int64           `json:"candidate_manifest_bytes"`
	QuantizationMode         string          `json:"quantization_mode"`
	QuantizationAlgorithm    string          `json:"quantization_algorithm"`
	CandidateNodesExcluded   []string        `json:"candidate_nodes_excluded"`
	Artifacts                logitsArtifacts `json:"artifacts"`
	ORT                      ortInfo         `json:"ort"`
	FP16DecoderLoadSeconds   float64         `json:"fp16_decoder_load_seconds"`
	CandidateDecoderLoadSecs float64         `json:"candidate_decoder_load_seconds"`
	Fixtures                 []logitsFixture `json:"fixtures"`
	Summary                  logitsSummary   `json:"summary"`
	AdoptionStatus           string          `json:"adoption_status"`
	Limitations              []string        `json:"limitations"`
}

type quantizationInfo struct {
	Mode          string        `json:"mode"`
	Algorithm     string        `json:"algorithm"`
	Bits          *int          `json:"bits,omitempty"`
	BlockSize     *int          `json:"block_size,omitempty"`
	Symmetric     *bool         `json:"symmetric,omitempty"`
	NodesExcluded []string      `json:"nodes_excluded"`
	SourceDecoder decoderHashes `json:"source_decoder"`
	Candidate     decoderHashes `json:"candidate_decoder"`
}

type decoderHashes struct {
	SHA256     string `json:"sha256"`
	Bytes      int64  `json:"bytes,omitempty"`
	DataSHA256 string `json:"data_sha256,omitempty"`
	DataBytes  int64  `json:"data_bytes,omitempty"`
}

type runtimeExecution struct {
	Policy               string  `json:"policy"`
	Provider             string  `json:"provider"`
	ORTReportedVersion   string  `json:"ort_reported_version"`
	CUDAInitialized      bool    `json:"cuda_initialized"`
	StrictEP             bool    `json:"strict_ep"`
	VisionProvider       string  `json:"vision_provider"`
	EmbedProvider        string  `json:"embed_provider"`
	DecoderProvider      string  `json:"decoder_provider"`
	Variant              string  `json:"variant"`
	ActivationDType      string  `json:"activation_dtype"`
	GraphContractVersion string  `json:"graph_contract_version"`
	ModelArtifactID      string  `json:"model_artifact_id"`
	SessionInitSeconds   float64 `json:"session_init_seconds"`
	HashVerifyEnabled    bool    `json:"hash_verify_enabled"`
}

type runtimeCase struct {
	Name              string  `json:"name"`
	MaxNewTokens      int     `json:"max_new_tokens"`
	Tokens            []int   `json:"tokens"`
	PromptTokens      int     `json:"prompt_tokens"`
	ImageTokens       int     `json:"image_tokens"`
	GeneratedTokens   int     `json:"generated_tokens"`
	PrefillChunks     int     `json:"prefill_chunks"`
	FinishReason      string  `json:"finish_reason"`
	PrefillDurationMS float64 `json:"prefill_duration_ms"`
	DecodeDurationMS  float64 `json:"decode_duration_ms"`
	WallSeconds       float64 `json:"wall_seconds"`
}

type runtimeComparison struct {
	Name                string `json:"name"`
	MaxNewTokens        int    `json:"max_new_tokens"`
	BaselineTokens      []int  `json:"baseline_tokens"`
	CandidateTokens     []int  `json:"candidate_tokens"`
	ExactMatch          bool   `json:"exact_match"`
	MatchedPrefixTokens int    `json:"matched_prefix_tokens"`
	FirstMismatchIndex  int    `json:"first_mismatch_index"`
	MatchesFrozenTokens *bool  `json:"matches_frozen_tokens,omitempty"`
}

type benchRun struct {
	Tokens            []int   `json:"tokens"`
	WallSeconds       float64 `json:"wall_seconds"`
	PrefillDurationMS float64 `json:"prefill_duration_ms"`
	DecodeDurationMS  float64 `json:"decode_duration_ms"`
}

type benchmarkInfo struct {
	Repeat                  int        `json:"repeat"`
	Runs                    []benchRun `json:"runs"`
	MedianWallSeconds       float64    `json:"median_wall_seconds"`
	MedianPrefillDurationMS float64    `json:"median_prefill_duration_ms"`
	MedianDecodeDurationMS  float64    `json:"median_decode_duration_ms"`
}

type providerOutcome struct {
	Provider    string              `json:"provider"`
	Policy      string              `json:"policy"`
	Status      string              `json:"status"`
	Error       string              `json:"error,omitempty"`
	Execution   *runtimeExecution   `json:"execution,omitempty"`
	Cases       []runtimeCase       `json:"cases,omitempty"`
	Comparisons []runtimeComparison `json:"comparisons,omitempty"`
	Benchmark   *benchmarkInfo      `json:"benchmark,omitempty"`
}

type runtimeFixture struct {
	Name      string `json:"name"`
	Kind      string `json:"kind"`
	Seed      int    `json:"seed"`
	Width     int    `json:"width"`
	Height    int    `json:"height"`
	Prompt    string `json:"prompt"`
	MaxNew    int    `json:"max_new_tokens"`
	RawRGBSHA string `json:"image_raw_rgb_sha256"`
	PNGSHA    string `json:"fixture_png_sha256"`
	Frozen    []int  `json:"frozen_tokens,omitempty"`
}

type runtimeReport struct {
	Schema                  string                      `json:"schema"`
	ReportType              string                      `json:"report_type"`
	GeneratedAt             string                      `json:"generated_at"`
	Method                  string                      `json:"method"`
	SourceManifestSHA256    string                      `json:"source_manifest_sha256"`
	SourceManifestBytes     int64                       `json:"source_manifest_bytes"`
	ModelFamily             string                      `json:"model_family"`
	ModelRevision           string                      `json:"model_revision"`
	WeightsSHA256           string                      `json:"weights_sha256"`
	GraphContractVersion    string                      `json:"graph_contract_version"`
	ThresholdVersion        string                      `json:"threshold_version"`
	CandidateVariant        string                      `json:"candidate_variant"`
	CandidateManifestSHA256 string                      `json:"candidate_manifest_sha256"`
	CandidateManifestBytes  int64                       `json:"candidate_manifest_bytes"`
	CandidateEvaluationOnly bool                        `json:"candidate_evaluation_only"`
	CandidatePublished      bool                        `json:"candidate_published"`
	Quantization            quantizationInfo            `json:"quantization"`
	FrozenCanonicalTokens   []int                       `json:"frozen_canonical_tokens"`
	Fixtures                []runtimeFixture            `json:"fixtures"`
	Baseline                map[string]*providerOutcome `json:"baseline"`
	Candidate               map[string]*providerOutcome `json:"candidate"`
	Adopted                 bool                        `json:"adopted"`
	AdoptionStatus          string                      `json:"adoption_status"`
	Limitations             []string                    `json:"limitations"`
}

type manifestFile struct {
	SHA256 string `json:"sha256"`
	Bytes  int64  `json:"bytes"`
}

type manifestReport struct {
	SHA256 string `json:"sha256"`
	Bytes  int64  `json:"bytes"`
	Pass   bool   `json:"pass"`
}

type manifestGraph struct {
	Vision  string `json:"vision"`
	Embed   string `json:"embed"`
	Decoder string `json:"decoder"`
}

type manifestDoc struct {
	ModelVersion string `json:"model_version"`
	VLM          struct {
		ModelFamily          string `json:"model_family"`
		ModelRevision        string `json:"model_revision"`
		WeightsSHA256        string `json:"weights_sha256"`
		GraphContractVersion int    `json:"graph_contract_version"`
		Quantization         struct {
			ActiveVariant string              `json:"active_variant"`
			Variants      map[string]struct{} `json:"variants"`
		} `json:"quantization"`
		Graphs struct {
			Variants map[string]manifestGraph `json:"variants"`
		} `json:"graphs"`
		Validation struct {
			ThresholdVersion string                    `json:"threshold_version"`
			Reports          map[string]manifestReport `json:"reports"`
		} `json:"validation"`
		Files map[string]manifestFile `json:"files"`
	} `json:"vlm"`
}

func main() {
	reportPath := flag.String("report", defaultReportPath, "frozen Phase 36 logits or runtime report path")
	expectedSHA := flag.String("expected-sha256", "", "expected report SHA-256 (optional but recommended)")
	manifestPath := flag.String("manifest", "", "published Qwen3-VL-4B manifest path (optional)")
	expectedManifestSHA := flag.String("expected-manifest-sha256", "", "expected manifest SHA-256 (requires -manifest)")
	flag.Parse()
	if err := run(*reportPath, *expectedSHA, *manifestPath, *expectedManifestSHA); err != nil {
		fmt.Fprintf(os.Stderr, "qwen3vl4bquantcheck: %v\n", err)
		os.Exit(1)
	}
}

func run(reportPath, expectedSHA, manifestPath, expectedManifestSHA string) error {
	raw, err := os.ReadFile(reportPath)
	if err != nil {
		return fmt.Errorf("read report: %w", err)
	}
	sha := sha256Hex(raw)
	if expectedSHA != "" && sha != expectedSHA {
		return fmt.Errorf("report sha256=%s want %s", sha, expectedSHA)
	}
	if expectedManifestSHA != "" && strings.TrimSpace(manifestPath) == "" {
		return errors.New("-expected-manifest-sha256 requires -manifest")
	}
	schema, err := peekSchema(raw)
	if err != nil {
		return err
	}
	var variant string
	switch schema {
	case logitsSchema:
		var rep logitsReport
		if err := strictDecode(raw, &rep); err != nil {
			return err
		}
		if err := validateLogits(&rep); err != nil {
			return err
		}
		variant = rep.CandidateVariant
		fmt.Printf("OK schema=%s report_sha256=%s bytes=%d variant=%s candidate_manifest_sha256=%s top1_agreement=%.6f logits_min_cosine=%.6f hidden_max_abs=%.6f\n",
			rep.Schema, sha, len(raw), rep.CandidateVariant, rep.CandidateManifestSHA256,
			rep.Summary.Top1Agreement, rep.Summary.LogitsMinCosine, rep.Summary.HiddenMaxAbs)
	case runtimeSchema:
		var rep runtimeReport
		if err := strictDecode(raw, &rep); err != nil {
			return err
		}
		if err := validateRuntime(&rep); err != nil {
			return err
		}
		variant = rep.CandidateVariant
		fmt.Printf("OK schema=%s report_sha256=%s bytes=%d variant=%s candidate_manifest_sha256=%s adopted=%v status=%s",
			rep.Schema, sha, len(raw), rep.CandidateVariant, rep.CandidateManifestSHA256, rep.Adopted, rep.AdoptionStatus)
		for _, key := range []string{"cpu", "cuda"} {
			fmt.Printf(" baseline_%s=%s candidate_%s=%s", key, rep.Baseline[key].Status, key, rep.Candidate[key].Status)
		}
		fmt.Println()
	default:
		return fmt.Errorf("unsupported report schema %q", schema)
	}
	if strings.TrimSpace(manifestPath) != "" {
		mraw, err := os.ReadFile(manifestPath)
		if err != nil {
			return fmt.Errorf("read manifest: %w", err)
		}
		mSHA := sha256Hex(mraw)
		if expectedManifestSHA != "" && mSHA != expectedManifestSHA {
			return fmt.Errorf("manifest sha256=%s want %s", mSHA, expectedManifestSHA)
		}
		var m manifestDoc
		if err := json.Unmarshal(mraw, &m); err != nil {
			return fmt.Errorf("parse manifest: %w", err)
		}
		if err := bindManifest(&m, variant); err != nil {
			return err
		}
		fmt.Printf("BOUND manifest_sha256=%s model_version=%s active_variant=fp16\n", mSHA, m.ModelVersion)
	}
	return nil
}

func peekSchema(raw []byte) (string, error) {
	var head struct {
		Schema string `json:"schema"`
	}
	if err := json.Unmarshal(raw, &head); err != nil {
		return "", fmt.Errorf("parse report schema: %w", err)
	}
	return head.Schema, nil
}

func strictDecode(raw []byte, v any) error {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(v); err != nil {
		return fmt.Errorf("strict decode: %w", err)
	}
	var trailing any
	if err := dec.Decode(&trailing); err != io.EOF {
		return errors.New("trailing JSON content after report object")
	}
	return nil
}

func validateLogits(r *logitsReport) error {
	if r.Schema != logitsSchema || r.ReportType != logitsReportType || r.Method != logitsMethod {
		return fmt.Errorf("unexpected logits schema/type/method: %q/%q/%q", r.Schema, r.ReportType, r.Method)
	}
	if !validRFC3339(r.GeneratedAt) {
		return fmt.Errorf("invalid generated_at %q", r.GeneratedAt)
	}
	if r.SourceManifestSHA256 != sourceManifestSHA256 || r.SourceManifestBytes != sourceManifestBytes {
		return fmt.Errorf("source manifest binding mismatch: %s/%d", r.SourceManifestSHA256, r.SourceManifestBytes)
	}
	if err := validateVariantFields(r.CandidateVariant, r.CandidateManifestSHA256, r.CandidateManifestBytes, r.QuantizationMode, r.QuantizationAlgorithm, r.CandidateNodesExcluded); err != nil {
		return err
	}
	if err := validateCandidateManifestBinding(r.CandidateVariant, r.CandidateManifestSHA256, r.CandidateManifestBytes); err != nil {
		return err
	}
	if r.AdoptionStatus != "evaluated_not_published" {
		return fmt.Errorf("logits adoption_status=%q want evaluated_not_published", r.AdoptionStatus)
	}
	if len(r.Limitations) != 4 {
		return fmt.Errorf("logits limitations count=%d want 4", len(r.Limitations))
	}
	joined := strings.ToLower(strings.Join(r.Limitations, " | "))
	for _, kw := range []string{"cpuexecutionprovider", "synthetic", "teacher-forced", "no calibration", "non-published"} {
		if !strings.Contains(joined, kw) {
			return fmt.Errorf("logits limitations missing disclosure %q", kw)
		}
	}
	if r.ORT.PythonORTVersion != ortVersion || r.ORT.IntraOpThreads != 8 || !reflect.DeepEqual(r.ORT.Providers, []string{"AzureExecutionProvider", "CPUExecutionProvider"}) {
		return fmt.Errorf("unexpected python ORT info: %+v", r.ORT)
	}
	if !(r.FP16DecoderLoadSeconds > 0) || !(r.CandidateDecoderLoadSecs > 0) {
		return fmt.Errorf("non-positive decoder load seconds: %v/%v", r.FP16DecoderLoadSeconds, r.CandidateDecoderLoadSecs)
	}
	if err := validateLogitsArtifacts(r); err != nil {
		return err
	}
	if len(r.Fixtures) != 3 {
		return fmt.Errorf("fixtures count=%d want 3", len(r.Fixtures))
	}
	expectedFixtures := []struct {
		name   string
		seed   int
		height int
		width  int
		prompt string
		raw    string
		pvSHA  string
		inputs int
		grid   [][]int
		maxPos int
	}{
		{"small_96x64_seed20261234", 20261234, 64, 96, "What is in this image?", canonicalRawSHA, "446a9110669eac7aa7009f536808e6b84a62b67ce6f302b80073fc433fcf4dd8", 86, [][]int{{1, 14, 20}}, 25},
		{"noise_96x64_seed20261235", 20261235, 64, 96, "Describe this image in one word.", "b7d82563b4033f59df883b7c809b76a64735fbe63442a60afa42d5d4f08d066d", "0b2c0aff03792605d774596e2493efb2360fc0436ad4423b8d97eef917f432c2", 87, [][]int{{1, 14, 20}}, 26},
		{"noise_128x96_seed20261236", 20261236, 128, 96, "What is shown in this image?", "412bff1da62c7bfa6a3d2f98501c09f57bb7a6b3252e3aaae5c2600a4d891c78", "320344d864da9b5e336641fac2dacb1f6ea4ec63a9ec8bbed77ea80476013115", 87, [][]int{{1, 20, 14}}, 26},
	}
	var allSteps []*logitsStep
	var allLogits, allHidden []metricPair
	for i := range r.Fixtures {
		f := &r.Fixtures[i]
		ef := expectedFixtures[i]
		if f.Name != ef.name || f.Seed != ef.seed || f.Height != ef.height || f.Width != ef.width || f.Prompt != ef.prompt {
			return fmt.Errorf("fixture[%d] identity mismatch: %+v", i, *f)
		}
		if f.ImageRawRGBSHA256 != ef.raw || f.PixelValuesSHA256 != ef.pvSHA {
			return fmt.Errorf("fixture[%d] hash mismatch", i)
		}
		if !reflect.DeepEqual(f.InputIDsShape, []int{1, ef.inputs}) ||
			!reflect.DeepEqual(f.ImageGridTHW, ef.grid) ||
			!reflect.DeepEqual(f.PixelValuesShape, []int{280, 1536}) ||
			!reflect.DeepEqual(f.RopeDeltas, []float64{-60}) ||
			f.PromptMaxPosition != ef.maxPos {
			return fmt.Errorf("fixture[%d] geometry mismatch: inputs=%v grid=%v pv=%v rope=%v maxpos=%d",
				i, f.InputIDsShape, f.ImageGridTHW, f.PixelValuesShape, f.RopeDeltas, f.PromptMaxPosition)
		}
		if len(f.ReferenceGreedyTokens) != 4 || len(f.CandidateArgmaxTokensOnReferencePrefix) != 4 {
			return fmt.Errorf("fixture[%d] token horizons=%d/%d want 4", i, len(f.ReferenceGreedyTokens), len(f.CandidateArgmaxTokensOnReferencePrefix))
		}
		for _, t := range append(append([]int{}, f.ReferenceGreedyTokens...), f.CandidateArgmaxTokensOnReferencePrefix...) {
			if t < 0 || t >= 151936 {
				return fmt.Errorf("fixture[%d] token id out of vocab: %d", i, t)
			}
		}
		if len(f.Steps) != 4 {
			return fmt.Errorf("fixture[%d] steps=%d want 4", i, len(f.Steps))
		}
		for s := range f.Steps {
			st := &f.Steps[s]
			if st.Step != s {
				return fmt.Errorf("fixture[%d] step index=%d want %d", i, st.Step, s)
			}
			wantPhase := "decode"
			if s == 0 {
				wantPhase = "prefill"
			}
			if st.Phase != wantPhase {
				return fmt.Errorf("fixture[%d] step %d phase=%q want %q", i, s, st.Phase, wantPhase)
			}
			if s == 0 {
				if st.InputToken != nil {
					return fmt.Errorf("fixture[%d] prefill input_token=%d want null", i, *st.InputToken)
				}
			} else {
				if st.InputToken == nil {
					return fmt.Errorf("fixture[%d] step %d input_token=null", i, s)
				}
				if *st.InputToken != f.ReferenceGreedyTokens[s-1] {
					return fmt.Errorf("fixture[%d] step %d input_token=%d want reference token %d", i, s, *st.InputToken, f.ReferenceGreedyTokens[s-1])
				}
			}
			if st.ReferenceArgmaxToken != f.ReferenceGreedyTokens[s] || st.CandidateArgmaxToken != f.CandidateArgmaxTokensOnReferencePrefix[s] {
				return fmt.Errorf("fixture[%d] step %d argmax token mismatch", i, s)
			}
			if !(st.ReferenceRunSeconds > 0) || !(st.CandidateRunSeconds > 0) {
				return fmt.Errorf("fixture[%d] step %d non-positive run seconds", i, s)
			}
			if err := validateMetrics(&st.Logits, st.ReferenceArgmaxToken, st.CandidateArgmaxToken, 151936, "logits"); err != nil {
				return fmt.Errorf("fixture[%d] step %d: %w", i, s, err)
			}
			if err := validateMetrics(&st.Hidden, st.ReferenceArgmaxToken, st.CandidateArgmaxToken, 2560, "hidden"); err != nil {
				return fmt.Errorf("fixture[%d] step %d hidden: %w", i, s, err)
			}
			if st.Logits.Top1Ref != st.ReferenceArgmaxToken || st.Logits.Top1Got != st.CandidateArgmaxToken {
				return fmt.Errorf("fixture[%d] step %d logits top1 does not match argmax", i, s)
			}
			allSteps = append(allSteps, st)
			allLogits = append(allLogits, st.Logits)
			allHidden = append(allHidden, st.Hidden)
		}
	}
	if len(allSteps) != 12 {
		return fmt.Errorf("total steps=%d want 12", len(allSteps))
	}
	sum := r.Summary
	if sum.FixtureCount != 3 || sum.ForwardPassesPerFixture != 4 || sum.TotalForwardPasses != 12 {
		return fmt.Errorf("summary counts mismatch: %+v", sum)
	}
	top1 := 0
	var logitsMax, hiddenMax, logitsMean, hiddenMean, logitsMinCos, hiddenMinCos, logitsMinOverlap float64
	logitsMinCos, hiddenMinCos, logitsMinOverlap = 1, 1, 1
	for i := range allLogits {
		lm, hm := allLogits[i], allHidden[i]
		if lm.Top1Match {
			top1++
		}
		logitsMax = math.Max(logitsMax, lm.MaxAbs)
		hiddenMax = math.Max(hiddenMax, hm.MaxAbs)
		logitsMinCos = math.Min(logitsMinCos, lm.Cosine)
		hiddenMinCos = math.Min(hiddenMinCos, hm.Cosine)
		logitsMinOverlap = math.Min(logitsMinOverlap, lm.Top5Overlap)
		logitsMean += lm.MeanAbs
		hiddenMean += hm.MeanAbs
	}
	logitsMean /= float64(len(allLogits))
	hiddenMean /= float64(len(allHidden))
	if sum.Top1MatchCount != top1 || !closeF(sum.Top1Agreement, float64(top1)/12, 1e-12) {
		return fmt.Errorf("summary top1 mismatch: %+v recomputed count=%d", sum, top1)
	}
	if !closeF(sum.LogitsMaxAbs, logitsMax, 1e-9) || !closeF(sum.HiddenMaxAbs, hiddenMax, 1e-9) ||
		!closeF(sum.LogitsMeanAbs, logitsMean, 1e-9) || !closeF(sum.HiddenMeanAbs, hiddenMean, 1e-9) ||
		!closeF(sum.LogitsMinCosine, logitsMinCos, 1e-9) || !closeF(sum.HiddenMinCosine, hiddenMinCos, 1e-9) ||
		!closeF(sum.LogitsMinTop5Overlap, logitsMinOverlap, 1e-9) {
		return fmt.Errorf("summary numeric aggregation mismatch: %+v", sum)
	}
	return nil
}

func validateLogitsArtifacts(r *logitsReport) error {
	type want struct {
		name       string
		pathSuffix string
		bytes      int64
		sha        string
		dataBytes  int64
		dataSHA    string
	}
	got := []logitsArtifact{r.Artifacts.Vision, r.Artifacts.EmbedTokens, r.Artifacts.FP16Decoder, r.Artifacts.CandidateDecoder}
	wants := []want{
		{"vision", "/fp16/vision.onnx", 936915, "e7a53c23316e78c9caea8b9a04b22a320f1fb0d02bf7b78c140d33f3b043073e", 829947904, "dca70df31b9d478843099287e4f129c04240e8a191c7f7916a711466513ba25f"},
		{"embed_tokens", "/fp16/embed_tokens.onnx", 757, "12f74280efb4e3b55dc1e8416c52fce53ec09cffe312102b4c66c85e4810c7ea", 777912320, "4e813a3ede3816e3b8d2a92378b22e9c11982faadc965151ad4fc5de41dfad65"},
		{"fp16_decoder", "/fp16/decoder.onnx", sourceDecoderBytes, sourceDecoderSHA, sourceDecoderDataLen, sourceDecoderDataSHA},
	}
	for i, w := range wants {
		a := got[i]
		if a.Bytes != w.bytes || a.SHA256 != w.sha || a.DataBytes != w.dataBytes || a.DataSHA256 != w.dataSHA {
			return fmt.Errorf("artifact %s identity mismatch: %+v", w.name, a)
		}
		if !pathEndsWith(a.Path, w.pathSuffix) {
			return fmt.Errorf("artifact %s path=%q does not end with %q", w.name, a.Path, w.pathSuffix)
		}
	}
	cand := got[3]
	if !pathEndsWith(cand.Path, "/"+r.CandidateVariant+"/decoder.onnx") {
		return fmt.Errorf("candidate path=%q mismatch variant %q", cand.Path, r.CandidateVariant)
	}
	if r.CandidateVariant == "int4" {
		if cand.Bytes != int4CandidateBytes || cand.SHA256 != int4CandidateSHA || cand.DataBytes != int4CandidateDataLen || cand.DataSHA256 != int4CandidateDataSHA {
			return fmt.Errorf("int4 candidate decoder identity mismatch: %+v", cand)
		}
	} else if cand.Bytes != int8CandidateBytes || cand.SHA256 != int8CandidateSHA || cand.DataBytes != int8CandidateDataLen || cand.DataSHA256 != int8CandidateDataSHA {
		return fmt.Errorf("int8 candidate decoder identity mismatch: %+v", cand)
	}
	return nil
}

func validateMetrics(m *metricPair, top1RefTok, top1GotTok, length int, kind string) error {
	if m.Length != length {
		return fmt.Errorf("%s length=%d want %d", kind, m.Length, length)
	}
	if m.MaxAbs < 0 || m.MeanAbs < 0 || m.RefL2 < 0 || m.GotL2 < 0 || !isFinite(m.MaxAbs) || !isFinite(m.MeanAbs) || !isFinite(m.Cosine) || !isFinite(m.RefL2) || !isFinite(m.GotL2) {
		return fmt.Errorf("%s non-finite/negative metric: %+v", kind, *m)
	}
	if m.Cosine < -1.0000001 || m.Cosine > 1.0000001 {
		return fmt.Errorf("%s cosine out of range: %v", kind, m.Cosine)
	}
	if m.Top5Overlap < 0 || m.Top5Overlap > 1.0000001 {
		return fmt.Errorf("%s top5_overlap out of range: %v", kind, m.Top5Overlap)
	}
	if m.Top1Match != (m.Top1Ref == m.Top1Got) {
		return fmt.Errorf("%s top1_match inconsistent with top1_ref/got: %d/%d/%v", kind, m.Top1Ref, m.Top1Got, m.Top1Match)
	}
	if kind == "logits" {
		if m.Top1Ref != top1RefTok || m.Top1Got != top1GotTok {
			return fmt.Errorf("logits top1 indices %d/%d do not match step argmax tokens %d/%d", m.Top1Ref, m.Top1Got, top1RefTok, top1GotTok)
		}
	} else {
		if m.Top1Ref < 0 || m.Top1Ref >= length || m.Top1Got < 0 || m.Top1Got >= length {
			return fmt.Errorf("hidden top1 index out of range: %d/%d", m.Top1Ref, m.Top1Got)
		}
	}
	return nil
}

func validateRuntime(r *runtimeReport) error {
	if r.Schema != runtimeSchema || r.ReportType != runtimeReportType || r.Method != runtimeMethod {
		return fmt.Errorf("unexpected runtime schema/type/method: %q/%q/%q", r.Schema, r.ReportType, r.Method)
	}
	if !validRFC3339(r.GeneratedAt) {
		return fmt.Errorf("invalid generated_at %q", r.GeneratedAt)
	}
	if r.SourceManifestSHA256 != sourceManifestSHA256 || r.SourceManifestBytes != sourceManifestBytes {
		return fmt.Errorf("source manifest binding mismatch: %s/%d", r.SourceManifestSHA256, r.SourceManifestBytes)
	}
	if r.ModelFamily != modelFamily || r.ModelRevision != modelRevision || r.WeightsSHA256 != weightsSHA256 ||
		r.GraphContractVersion != graphContract || r.ThresholdVersion != thresholdVersion {
		return fmt.Errorf("model metadata mismatch")
	}
	if err := validateVariantFields(r.CandidateVariant, r.CandidateManifestSHA256, r.CandidateManifestBytes, r.Quantization.Mode, r.Quantization.Algorithm, r.Quantization.NodesExcluded); err != nil {
		return err
	}
	if !r.CandidateEvaluationOnly || r.CandidatePublished || r.Adopted || r.AdoptionStatus != "not_published_evaluation_only" {
		return fmt.Errorf("candidate publication/adoption flags must remain evaluation-only/unpublished/unadopted")
	}
	if r.CandidateVariant == "int4" {
		if r.Quantization.Bits == nil || *r.Quantization.Bits != 4 ||
			r.Quantization.BlockSize == nil || *r.Quantization.BlockSize != 128 ||
			r.Quantization.Symmetric == nil || !*r.Quantization.Symmetric {
			return fmt.Errorf("int4 quantization parameters invalid: bits=%v block=%v sym=%v", r.Quantization.Bits, r.Quantization.BlockSize, r.Quantization.Symmetric)
		}
		if r.CandidateManifestSHA256 != int4CandidateManifestSHA || r.CandidateManifestBytes != int4CandidateManifestLen {
			return fmt.Errorf("int4 candidate manifest binding mismatch: %s/%d", r.CandidateManifestSHA256, r.CandidateManifestBytes)
		}
	} else {
		if r.Quantization.Bits != nil || r.Quantization.BlockSize != nil || r.Quantization.Symmetric != nil {
			return fmt.Errorf("int8 quantization must not carry int4 bits/block/symmetric fields")
		}
		if r.CandidateManifestSHA256 != int8CandidateManifestSHA || r.CandidateManifestBytes != int8CandidateManifestLen {
			return fmt.Errorf("int8 candidate manifest binding mismatch: %s/%d", r.CandidateManifestSHA256, r.CandidateManifestBytes)
		}
	}
	src := r.Quantization.SourceDecoder
	if src.SHA256 != sourceDecoderSHA || src.Bytes != sourceDecoderBytes || src.DataSHA256 != sourceDecoderDataSHA || src.DataBytes != sourceDecoderDataLen {
		return fmt.Errorf("source decoder identity mismatch: %+v", src)
	}
	cand := r.Quantization.Candidate
	if r.CandidateVariant == "int4" {
		if cand.SHA256 != int4CandidateSHA || cand.Bytes != int4CandidateBytes || cand.DataSHA256 != int4CandidateDataSHA || cand.DataBytes != int4CandidateDataLen {
			return fmt.Errorf("int4 candidate decoder identity mismatch: %+v", cand)
		}
	} else if cand.SHA256 != int8CandidateSHA || cand.Bytes != int8CandidateBytes || cand.DataSHA256 != int8CandidateDataSHA || cand.DataBytes != int8CandidateDataLen {
		return fmt.Errorf("int8 candidate decoder identity mismatch: %+v", cand)
	}
	if !reflect.DeepEqual(r.FrozenCanonicalTokens, []int{1986, 2168, 7952}) {
		return fmt.Errorf("frozen canonical tokens mismatch: %v", r.FrozenCanonicalTokens)
	}
	if len(r.Limitations) != 6 {
		return fmt.Errorf("runtime limitations count=%d want 6", len(r.Limitations))
	}
	joined := strings.ToLower(strings.Join(r.Limitations, " | "))
	for _, kw := range []string{"not published", "synthetic", "hash verification", "python ort", "strict ep", "not a task-quality"} {
		if !strings.Contains(joined, kw) {
			return fmt.Errorf("runtime limitations missing disclosure %q", kw)
		}
	}
	if len(r.Fixtures) != 5 {
		return fmt.Errorf("runtime fixtures count=%d want 5", len(r.Fixtures))
	}
	expected := []struct {
		name, kind, prompt string
		seed, maxNew       int
	}{
		{"small_96x64", "embedded_phase34_fixture", "What is in this image?", 20261234, 3},
		{"noise_96x64_seed20261235", "noise", "Describe this image in one word.", 20261235, 4},
		{"stripes_96x64_seed20261236", "stripes", "What colors do you see?", 20261236, 4},
		{"blocks_96x64_seed20261237", "blocks", "Count the colored blocks.", 20261237, 4},
		{"gradient_96x64_seed20261238", "gradient", "Is this image bright or dark?", 20261238, 4},
	}
	seenPNG := map[string]bool{}
	seenRaw := map[string]bool{}
	for i := range r.Fixtures {
		f := &r.Fixtures[i]
		e := expected[i]
		if f.Name != e.name || f.Kind != e.kind || f.Seed != e.seed || f.Width != 96 || f.Height != 64 ||
			f.Prompt != e.prompt || f.MaxNew != e.maxNew {
			return fmt.Errorf("runtime fixture[%d] metadata mismatch: %+v", i, *f)
		}
		if !isSHA256(f.RawRGBSHA) || !isSHA256(f.PNGSHA) {
			return fmt.Errorf("runtime fixture[%d] malformed hash", i)
		}
		if seenPNG[f.PNGSHA] || seenRaw[f.RawRGBSHA] {
			return fmt.Errorf("runtime fixture[%d] duplicate image hash", i)
		}
		seenPNG[f.PNGSHA] = true
		seenRaw[f.RawRGBSHA] = true
		if i == 0 {
			if f.RawRGBSHA != canonicalRawSHA || f.PNGSHA != canonicalPNGSHA || !reflect.DeepEqual(f.Frozen, r.FrozenCanonicalTokens) {
				return fmt.Errorf("runtime canonical fixture hash/frozen tokens mismatch")
			}
		} else if len(f.Frozen) != 0 {
			return fmt.Errorf("runtime fixture[%d] must not declare frozen tokens", i)
		}
	}
	if err := validateOutcomeMap(r); err != nil {
		return err
	}
	return nil
}

func validateOutcomeMap(r *runtimeReport) error {
	if len(r.Baseline) != 2 || len(r.Candidate) != 2 {
		return fmt.Errorf("provider outcome maps must have exactly cpu/cuda entries")
	}
	for _, key := range []string{"cpu", "cuda"} {
		base, ok := r.Baseline[key]
		if !ok || base == nil {
			return fmt.Errorf("missing baseline outcome %q", key)
		}
		if err := validateOutcome(key, "baseline", "fp16", sourceManifestSHA256, base, r.Fixtures, nil); err != nil {
			return fmt.Errorf("baseline.%s: %w", key, err)
		}
		cand, ok := r.Candidate[key]
		if !ok || cand == nil {
			return fmt.Errorf("missing candidate outcome %q", key)
		}
		if err := validateOutcome(key, "candidate", r.CandidateVariant, r.CandidateManifestSHA256, cand, r.Fixtures, base); err != nil {
			return fmt.Errorf("candidate.%s: %w", key, err)
		}
	}
	for key := range r.Baseline {
		if key != "cpu" && key != "cuda" {
			return fmt.Errorf("unexpected baseline provider %q", key)
		}
	}
	for key := range r.Candidate {
		if key != "cpu" && key != "cuda" {
			return fmt.Errorf("unexpected candidate provider %q", key)
		}
	}
	return nil
}

func validateOutcome(provider, role, variant, manifestSHA string, out *providerOutcome, fixtures []runtimeFixture, base *providerOutcome) error {
	if out.Provider != provider {
		return fmt.Errorf("provider=%q want %q", out.Provider, provider)
	}
	wantPolicy := "cpu_only"
	if provider == "cuda" {
		wantPolicy = "require_gpu"
	}
	if out.Policy != wantPolicy {
		return fmt.Errorf("policy=%q want %q", out.Policy, wantPolicy)
	}
	switch out.Status {
	case "passed", "load_failed", "run_failed":
	default:
		return fmt.Errorf("invalid status %q", out.Status)
	}
	if role == "baseline" && out.Status != "passed" {
		return fmt.Errorf("baseline status=%q want passed", out.Status)
	}
	if out.Status == "passed" {
		if out.Error != "" {
			return fmt.Errorf("passed outcome carries error %q", out.Error)
		}
		if out.Execution == nil || len(out.Cases) != len(fixtures) || out.Benchmark == nil {
			return fmt.Errorf("passed outcome missing execution/cases/benchmark")
		}
	} else {
		if out.Error == "" {
			return fmt.Errorf("%s outcome missing error", out.Status)
		}
		if out.Benchmark != nil {
			return fmt.Errorf("%s outcome must not have benchmark", out.Status)
		}
		if out.Status == "load_failed" && (len(out.Cases) > 0 || len(out.Comparisons) > 0) {
			return fmt.Errorf("load_failed outcome must not have cases/comparisons")
		}
		if out.Status == "run_failed" && out.Execution == nil {
			return fmt.Errorf("run_failed outcome missing execution")
		}
	}
	if out.Execution != nil {
		if err := validateExecution(provider, variant, manifestSHA, out.Execution); err != nil {
			return err
		}
	}
	if role == "baseline" && len(out.Comparisons) != 0 {
		return fmt.Errorf("baseline must not carry comparisons")
	}
	if out.Status == "passed" {
		if err := validateCases(fixtures, out, base, role); err != nil {
			return err
		}
		if err := validateBenchmark(out, fixtures); err != nil {
			return err
		}
	}
	return nil
}

func validateExecution(provider, variant, manifestSHA string, ex *runtimeExecution) error {
	wantPolicy := "cpu_only"
	if provider == "cuda" {
		wantPolicy = "require_gpu"
	}
	if ex.Policy != wantPolicy || ex.Provider != provider {
		return fmt.Errorf("execution policy/provider mismatch: %q/%q", ex.Policy, ex.Provider)
	}
	if ex.ORTReportedVersion != ortVersion || !ex.HashVerifyEnabled {
		return fmt.Errorf("execution ORT version/hash verify mismatch: %q/%v", ex.ORTReportedVersion, ex.HashVerifyEnabled)
	}
	if ex.Variant != variant || ex.ActivationDType != "float16" || ex.GraphContractVersion != graphContract {
		return fmt.Errorf("execution variant/dtype/graph mismatch: %q/%q/%q", ex.Variant, ex.ActivationDType, ex.GraphContractVersion)
	}
	if !strings.HasSuffix(ex.ModelArtifactID, "#manifest-sha256:"+manifestSHA) {
		return fmt.Errorf("execution model_artifact_id=%q does not bind manifest %s", ex.ModelArtifactID, manifestSHA)
	}
	if !(ex.SessionInitSeconds > 0) || !isFinite(ex.SessionInitSeconds) {
		return fmt.Errorf("invalid session_init_seconds %v", ex.SessionInitSeconds)
	}
	if provider == "cuda" {
		if !ex.CUDAInitialized || !ex.StrictEP || ex.VisionProvider != "cuda" || ex.DecoderProvider != "cuda" || ex.EmbedProvider != "cpu" {
			return fmt.Errorf("CUDA placement mismatch: %+v", *ex)
		}
	} else {
		if ex.CUDAInitialized || ex.StrictEP || ex.VisionProvider != "cpu" || ex.DecoderProvider != "cpu" || ex.EmbedProvider != "cpu" {
			return fmt.Errorf("CPU placement mismatch: %+v", *ex)
		}
	}
	return nil
}

func validateCases(fixtures []runtimeFixture, out *providerOutcome, base *providerOutcome, role string) error {
	if len(out.Cases) != len(fixtures) {
		return fmt.Errorf("cases count=%d want %d", len(out.Cases), len(fixtures))
	}
	baseTokens := map[string][]int{}
	if base != nil {
		for _, c := range base.Cases {
			baseTokens[c.Name] = c.Tokens
		}
	}
	for i := range out.Cases {
		c := &out.Cases[i]
		fx := fixtures[i]
		if c.Name != fx.Name || c.MaxNewTokens != fx.MaxNew {
			return fmt.Errorf("case[%d] identity mismatch: %+v", i, *c)
		}
		if len(c.Tokens) == 0 || len(c.Tokens) > fx.MaxNew || c.GeneratedTokens != len(c.Tokens) {
			return fmt.Errorf("case %s token count invariant violated: tokens=%d generated=%d max=%d", c.Name, len(c.Tokens), c.GeneratedTokens, fx.MaxNew)
		}
		for _, t := range c.Tokens {
			if t < 0 || t >= 151936 {
				return fmt.Errorf("case %s token out of vocab: %d", c.Name, t)
			}
		}
		if c.PromptTokens <= 0 || c.ImageTokens != 70 || c.PrefillChunks != 1 {
			return fmt.Errorf("case %s usage tokens/chunks mismatch: prompt=%d image=%d prefill_chunks=%d", c.Name, c.PromptTokens, c.ImageTokens, c.PrefillChunks)
		}
		if c.FinishReason == "" {
			return fmt.Errorf("case %s empty finish_reason", c.Name)
		}
		if c.Name == "small_96x64" {
			if c.PromptTokens != 86 || c.GeneratedTokens != 3 || c.FinishReason != "max_new_tokens" {
				return fmt.Errorf("canonical case usage mismatch: %+v", *c)
			}
			if role == "baseline" && !reflect.DeepEqual(c.Tokens, []int{1986, 2168, 7952}) {
				return fmt.Errorf("baseline canonical tokens=%v want frozen", c.Tokens)
			}
		}
		if !(c.PrefillDurationMS > 0) || !(c.DecodeDurationMS > 0) || !(c.WallSeconds > 0) || !isFinite(c.WallSeconds) {
			return fmt.Errorf("case %s non-positive timing", c.Name)
		}
		if c.Name == "small_96x64" && role == "baseline" && c.PrefillChunks != 1 {
			return fmt.Errorf("canonical baseline prefill_chunks=%d", c.PrefillChunks)
		}
	}
	if role == "baseline" {
		return nil
	}
	if len(out.Comparisons) != len(fixtures) {
		return fmt.Errorf("candidate comparisons count=%d want %d", len(out.Comparisons), len(fixtures))
	}
	for i := range out.Comparisons {
		cmp := &out.Comparisons[i]
		fx := fixtures[i]
		if cmp.Name != fx.Name || cmp.MaxNewTokens != fx.MaxNew {
			return fmt.Errorf("comparison[%d] identity mismatch", i)
		}
		bt := baseTokens[cmp.Name]
		if len(bt) == 0 {
			return fmt.Errorf("comparison %s missing baseline tokens", cmp.Name)
		}
		if !reflect.DeepEqual(cmp.BaselineTokens, bt) || !reflect.DeepEqual(cmp.CandidateTokens, out.Cases[i].Tokens) {
			return fmt.Errorf("comparison %s token snapshots mismatch", cmp.Name)
		}
		exact := reflect.DeepEqual(bt, out.Cases[i].Tokens)
		if cmp.ExactMatch != exact {
			return fmt.Errorf("comparison %s exact_match=%v want %v", cmp.Name, cmp.ExactMatch, exact)
		}
		wantPrefix := 0
		for wantPrefix < len(bt) && wantPrefix < len(out.Cases[i].Tokens) && bt[wantPrefix] == out.Cases[i].Tokens[wantPrefix] {
			wantPrefix++
		}
		if cmp.MatchedPrefixTokens != wantPrefix {
			return fmt.Errorf("comparison %s matched_prefix=%d want %d", cmp.Name, cmp.MatchedPrefixTokens, wantPrefix)
		}
		wantMismatch := firstMismatch(bt, out.Cases[i].Tokens)
		if cmp.FirstMismatchIndex != wantMismatch {
			return fmt.Errorf("comparison %s first_mismatch=%d want %d", cmp.Name, cmp.FirstMismatchIndex, wantMismatch)
		}
		if cmp.Name == "small_96x64" {
			if cmp.MatchesFrozenTokens == nil {
				return fmt.Errorf("canonical comparison missing matches_frozen_tokens")
			}
			wantFrozen := reflect.DeepEqual(out.Cases[i].Tokens, []int{1986, 2168, 7952})
			if *cmp.MatchesFrozenTokens != wantFrozen {
				return fmt.Errorf("canonical comparison matches_frozen_tokens mismatch")
			}
		} else if cmp.MatchesFrozenTokens != nil {
			return fmt.Errorf("non-canonical comparison must not carry matches_frozen_tokens")
		}
	}
	return nil
}

func validateBenchmark(out *providerOutcome, fixtures []runtimeFixture) error {
	b := out.Benchmark
	canon := fixtures[0]
	if b.Repeat < 1 || len(b.Runs) != b.Repeat {
		return fmt.Errorf("benchmark repeat=%d runs=%d", b.Repeat, len(b.Runs))
	}
	if b.Repeat < 2 {
		return fmt.Errorf("benchmark repeat=%d want >= 2", b.Repeat)
	}
	walls := make([]float64, 0, len(b.Runs))
	prefill := make([]float64, 0, len(b.Runs))
	decode := make([]float64, 0, len(b.Runs))
	for i := range b.Runs {
		run := &b.Runs[i]
		if len(run.Tokens) == 0 || len(run.Tokens) > canon.MaxNew || !reflect.DeepEqual(run.Tokens, out.Cases[0].Tokens) {
			return fmt.Errorf("benchmark run[%d] tokens differ from canonical case tokens", i)
		}
		if !(run.WallSeconds > 0) || !(run.PrefillDurationMS > 0) || !(run.DecodeDurationMS > 0) || !isFinite(run.WallSeconds) {
			return fmt.Errorf("benchmark run[%d] non-positive timing", i)
		}
		walls = append(walls, run.WallSeconds)
		prefill = append(prefill, run.PrefillDurationMS)
		decode = append(decode, run.DecodeDurationMS)
	}
	if !closeF(b.MedianWallSeconds, median(walls), 1e-9) || !closeF(b.MedianPrefillDurationMS, median(prefill), 1e-9) || !closeF(b.MedianDecodeDurationMS, median(decode), 1e-9) {
		return fmt.Errorf("benchmark medians do not match runs")
	}
	if b.MedianWallSeconds <= 0 || b.MedianPrefillDurationMS <= 0 || b.MedianDecodeDurationMS <= 0 {
		return fmt.Errorf("benchmark non-positive median")
	}
	return nil
}

func validateVariantFields(variant, manifestSHA string, manifestBytes int64, mode, algorithm string, excluded []string) error {
	if variant != "int4" && variant != "int8" {
		return fmt.Errorf("invalid candidate variant %q", variant)
	}
	if !isSHA256(manifestSHA) {
		return fmt.Errorf("candidate manifest sha malformed: %q", manifestSHA)
	}
	if manifestBytes <= 0 {
		return fmt.Errorf("candidate manifest bytes=%d", manifestBytes)
	}
	if variant == "int4" && mode != "int4-decoder" {
		return fmt.Errorf("variant int4 requires mode int4-decoder, got %q", mode)
	}
	if variant == "int8" && mode != "int8-dynamic" {
		return fmt.Errorf("variant int8 requires mode int8-dynamic, got %q", mode)
	}
	if algorithm == "" {
		return errors.New("quantization algorithm empty")
	}
	if len(excluded) != 1 || excluded[0] != "MatMul_03783" {
		return fmt.Errorf("unexpected excluded nodes %v (want lm_head MatMul_03783 only)", excluded)
	}
	return nil
}

func validateCandidateManifestBinding(variant, sha string, bytes int64) error {
	if variant == "int4" {
		if sha != int4CandidateManifestSHA || bytes != int4CandidateManifestLen {
			return fmt.Errorf("int4 candidate manifest binding mismatch: %s/%d", sha, bytes)
		}
		return nil
	}
	if sha != int8CandidateManifestSHA || bytes != int8CandidateManifestLen {
		return fmt.Errorf("int8 candidate manifest binding mismatch: %s/%d", sha, bytes)
	}
	return nil
}

func bindManifest(m *manifestDoc, variant string) error {
	if m.ModelVersion != expectedManifestVer {
		return fmt.Errorf("manifest model_version=%q want %q", m.ModelVersion, expectedManifestVer)
	}
	v := &m.VLM
	if v.ModelFamily != modelFamily || v.ModelRevision != modelRevision || v.WeightsSHA256 != weightsSHA256 ||
		v.GraphContractVersion != 3 || v.Validation.ThresholdVersion != thresholdVersion {
		return fmt.Errorf("manifest model metadata mismatch")
	}
	if v.Quantization.ActiveVariant != "fp16" {
		return fmt.Errorf("manifest active_variant=%q want fp16 (candidate %q must stay unpublished)", v.Quantization.ActiveVariant, variant)
	}
	if len(v.Quantization.Variants) != 1 {
		return fmt.Errorf("manifest quantization variants changed: %d entries", len(v.Quantization.Variants))
	}
	if _, ok := v.Quantization.Variants["fp16"]; !ok {
		return errors.New("manifest quantization variants missing fp16")
	}
	if len(v.Graphs.Variants) != 1 {
		return fmt.Errorf("manifest graph variants changed: %d entries", len(v.Graphs.Variants))
	}
	g, ok := v.Graphs.Variants["fp16"]
	if !ok || g.Vision != "fp16/vision.onnx" || g.Embed != "fp16/embed_tokens.onnx" || g.Decoder != "fp16/decoder.onnx" {
		return fmt.Errorf("manifest fp16 graph paths mismatch: %+v", g)
	}
	if len(v.Validation.Reports) != 2 {
		return fmt.Errorf("manifest validation reports changed: %d entries", len(v.Validation.Reports))
	}
	rep34, ok1 := v.Validation.Reports["fp16_L5_e2e"]
	rep35, ok2 := v.Validation.Reports["fp16_L5_e2e_cuda"]
	if !ok1 || !ok2 || rep34.SHA256 != phase34ReportSHA || rep34.Bytes != phase34ReportBytes || !rep34.Pass ||
		rep35.SHA256 != phase35ReportSHA || rep35.Bytes != phase35ReportBytes || !rep35.Pass {
		return errors.New("manifest frozen Phase 34/35 validation report digests mismatch")
	}
	wantFiles := []string{
		"config.json", "tokenizer.json", "tokenizer_config.json", "preprocessor_config.json",
		"processor_config.json", "chat_template.json", "chat_template.jinja", "generation_config.json",
		"fp16/vision.onnx", "fp16/vision.onnx.data", "fp16/embed_tokens.onnx", "fp16/embed_tokens.onnx.data",
		"fp16/decoder.onnx", "fp16/decoder.onnx.data", "export_record_fp16.json",
		"validation-report-fp16-L5-e2e.json", "debug_record_fp16.json",
		"validation-report-fp16-cuda-L5-e2e.json",
	}
	if len(v.Files) != len(wantFiles) {
		return fmt.Errorf("manifest files count=%d want %d", len(v.Files), len(wantFiles))
	}
	for _, f := range wantFiles {
		if _, ok := v.Files[f]; !ok {
			return fmt.Errorf("manifest missing frozen file %q", f)
		}
	}
	for f := range v.Files {
		if strings.HasPrefix(f, "int4/") || strings.HasPrefix(f, "int8/") || strings.HasPrefix(f, "fp32/") {
			return fmt.Errorf("manifest contains unpublished quantized file %q", f)
		}
		if !contains(wantFiles, f) {
			return fmt.Errorf("manifest contains unexpected file %q", f)
		}
	}
	dec := v.Files["fp16/decoder.onnx"]
	decData := v.Files["fp16/decoder.onnx.data"]
	if dec.SHA256 != sourceDecoderSHA || dec.Bytes != sourceDecoderBytes || decData.SHA256 != sourceDecoderDataSHA || decData.Bytes != sourceDecoderDataLen {
		return errors.New("manifest fp16 decoder digests mismatch")
	}
	return nil
}

func contains(xs []string, s string) bool {
	for _, x := range xs {
		if x == s {
			return true
		}
	}
	return false
}

func pathEndsWith(p, suffix string) bool {
	norm := strings.ReplaceAll(p, "\\", "/")
	return strings.HasSuffix(norm, suffix)
}

func validRFC3339(s string) bool {
	_, err := time.Parse(time.RFC3339, s)
	return err == nil
}

func isFinite(v float64) bool { return !math.IsNaN(v) && !math.IsInf(v, 0) }

func closeF(a, b, tol float64) bool {
	if !isFinite(a) || !isFinite(b) {
		return false
	}
	return math.Abs(a-b) <= tol*math.Max(1, math.Max(math.Abs(a), math.Abs(b)))
}

func median(vals []float64) float64 {
	s := append([]float64(nil), vals...)
	sort.Float64s(s)
	n := len(s)
	if n%2 == 1 {
		return s[n/2]
	}
	return (s[n/2-1] + s[n/2]) / 2
}

func firstMismatch(a, b []int) int {
	n := len(a)
	if len(b) < n {
		n = len(b)
	}
	for i := 0; i < n; i++ {
		if a[i] != b[i] {
			return i
		}
	}
	if len(a) == len(b) {
		return -1
	}
	return n
}

func isSHA256(s string) bool {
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

func sha256Hex(b []byte) string {
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}
