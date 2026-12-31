// Command qwen3vl4bqdqdecode extends Phase 40's static QDQ INT8 evaluation to
// a 64-token greedy long-decode parity check on CPU and strict CUDA EP and
// evaluates a draft quantization gate proposal (v1) against frozen Phase 40
// evidence. The candidate remains temporary, unpublished and not adopted.
package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	_ "embed"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"image"
	"image/png"
	"os"
	"path/filepath"
	"runtime/debug"
	"strings"
	"time"

	"github.com/DavidSche/raven-onnxruntime/vision/qwen3vl"
	"github.com/DavidSche/raven-onnxruntime/vision/vlm"
)

const (
	reportSchema = "m41-qwen3vl-4b-qdq-longdecode-report-v1"
	reportType   = "vlm_m41_qwen3vl_4b_qdq_long_decode_parity_and_gate_v1"
	method       = "live_go_runtime_cpu_and_cuda_strict_ep_inference_published_fp16_baseline_vs_temporary_static_qdq_int8_candidate; 64-token greedy canonical long-decode parity; single run per provider; phase40_frozen_evidence_gate_v1_draft"

	sourceManifestSHA256     = "5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782"
	sourceManifestBytes      = int64(14984)
	candidateManifestSHA256  = "1b51dfd496a4054ba4bce56caad3550a4be704477406f29682b176c3b72a3fd4"
	candidateManifestBytes   = int64(15061)
	logitsReportSHA256       = "d86cfa43d25d14cf7c5b3341fc808b8c50eb3ac89e103a44706daf5ebf8d393b"
	logitsReportBytes        = int64(19223)
	runtimeReportSHA256      = "e7195eb2dbed779138357bebd9244c641a19e4082abccf12bc106773ce2dc30f"
	runtimeReportBytes       = int64(26562)
	modelFamily              = "qwen3-vl"
	modelRevision            = "Qwen/Qwen3-VL-4B-Instruct@ebb281ec70b05090aa6165b016eac8ec08e71b17"
	weightsSHA256            = "0b6fede7f8ae1facb47bac46b1e1e68189aa9a5dacce38a6ce12ddf0966d3209"
	graphContract            = "3"
	thresholdVersion         = "m4-fp16-thresholds-v2"
	gateVersion              = "m41-qdq-int8-gate-v1-draft"
	adoptionStatus           = "not_adopted_pending_owner_signoff_and_task_quality_eval"
	canonicalPNGSHA256       = "c5d4fa12c6cbdd8d6b005c2d1cce889ff589decfe3979760a34de2c5106beb3e"
	canonicalRawSHA256       = "68610c152ba70d29e1dae1e9ac192f191612870d31cbb97e81fa226b35112bbc"
	canonicalName            = "small_96x64"
	sourceDecoderSHA256      = "fbeaa4a7fa493fea9c58c89c814fa1c07345288b3541726da43864d1905f636e"
	sourceDecoderBytes       = int64(765660)
	sourceDecoderDataSHA256  = "40b4528e8b106332adb14aa0602715e2eabea3991785852a78decee58ba89cf7"
	sourceDecoderDataBytes   = int64(8044544000)
	candidateDecoderSHA256   = "acc9f7602bc2779e2e586abef1002dda647200794cb31d7667eec48a88182006"
	candidateDecoderBytes    = int64(457394)
	candidateDecoderDataSHA  = "dfe3abb7d2301c7d2829f2db1ebbe473384949ddf168e89b708af29679fdbf84"
	candidateDecoderDataLen  = int64(4413813760)
	quantizationAlgorithm    = "static QDQ weight-only per-output-channel symmetric int8 (MatMul weights DequantizeLinear->fp16, activations fp16)"
	canonicalPrompt          = "What is in this image?"
	defaultMaxNew            = 64
	defaultReportPath        = "tools/vlm_m41/out/longdecode-report-qdq-int8.json"
	defaultModelDir          = "models/vlm/qwen3-vl-4b-onnx"
	defaultLogitsReportPath  = "tools/vlm_m40/out/logits-report-qdq-int8.json"
	defaultRuntimeReportPath = "tools/vlm_m40/out/runtime-report-qdq-int8.json"
)

//go:embed fixtures/small_96x64.png
var canonicalPNG []byte

type fileHash struct {
	SHA256     string `json:"sha256"`
	Bytes      int64  `json:"bytes,omitempty"`
	DataSHA256 string `json:"data_sha256,omitempty"`
	DataBytes  int64  `json:"data_bytes,omitempty"`
}

type quantRecord struct {
	Mode              string   `json:"mode"`
	Algorithm         string   `json:"algorithm"`
	Bits              int      `json:"bits"`
	BlockSize         int      `json:"block_size"`
	Symmetric         bool     `json:"symmetric"`
	NodesExcluded     []string `json:"nodes_excluded"`
	SourceDecoder     fileHash `json:"source_decoder_info"`
	OutputModel       fileHash `json:"output_model_info"`
	OutputModelPath   string   `json:"output_model"`
	SourceDecoderPath string   `json:"source_decoder"`
}

type evalFileEntry struct {
	SHA256 string `json:"sha256"`
	Bytes  int64  `json:"bytes"`
}

type evalModelRecord struct {
	Schema                  string                   `json:"schema"`
	Published               bool                     `json:"published"`
	SourceManifestSHA256    string                   `json:"source_manifest_sha256"`
	CandidateVariant        string                   `json:"candidate_variant"`
	CandidateManifestSHA256 string                   `json:"candidate_manifest_sha256"`
	CandidateManifestBytes  int64                    `json:"candidate_manifest_bytes"`
	QuantizationRecord      quantRecord              `json:"quantization_record"`
	Files                   map[string]evalFileEntry `json:"files"`
}

type executionInfo struct {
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

type caseOutcome struct {
	Name                  string  `json:"name"`
	MaxNewTokens          int     `json:"max_new_tokens"`
	Tokens                []int   `json:"tokens"`
	PromptTokens          int     `json:"prompt_tokens"`
	ImageTokens           int     `json:"image_tokens"`
	GeneratedTokens       int     `json:"generated_tokens"`
	PrefillChunks         int     `json:"prefill_chunks"`
	FinishReason          string  `json:"finish_reason"`
	PrefillDurationMS     float64 `json:"prefill_duration_ms"`
	DecodeDurationMS      float64 `json:"decode_duration_ms"`
	WallSeconds           float64 `json:"wall_seconds"`
	DecodeTokensPerSecond float64 `json:"decode_tokens_per_second"`
}

type providerOutcome struct {
	Provider  string         `json:"provider"`
	Policy    string         `json:"policy"`
	Status    string         `json:"status"`
	Error     string         `json:"error,omitempty"`
	Execution *executionInfo `json:"execution,omitempty"`
	Case      *caseOutcome   `json:"case,omitempty"`
}

type priorEvidence struct {
	LogitsReportSHA256         string  `json:"logits_report_sha256"`
	LogitsReportBytes          int64   `json:"logits_report_bytes"`
	RuntimeReportSHA256        string  `json:"runtime_report_sha256"`
	RuntimeReportBytes         int64   `json:"runtime_report_bytes"`
	LogitsSchema               string  `json:"logits_schema"`
	RuntimeSchema              string  `json:"runtime_schema"`
	LogitsTotalForwardPasses   int     `json:"logits_total_forward_passes"`
	LogitsTop1MatchCount       int     `json:"logits_top1_match_count"`
	LogitsTop1Agreement        float64 `json:"logits_top1_agreement"`
	LogitsMinCosine            float64 `json:"logits_min_cosine"`
	HiddenMaxAbs               float64 `json:"hidden_max_abs"`
	RuntimeBaselineCPUStatus   string  `json:"runtime_baseline_cpu_status"`
	RuntimeBaselineCUDAStatus  string  `json:"runtime_baseline_cuda_status"`
	RuntimeCandidateCPUStatus  string  `json:"runtime_candidate_cpu_status"`
	RuntimeCandidateCUDAStatus string  `json:"runtime_candidate_cuda_status"`
	RuntimeCandidateCPUExact   int     `json:"runtime_candidate_cpu_exact_fixtures"`
	RuntimeCandidateCUDAExact  int     `json:"runtime_candidate_cuda_exact_fixtures"`
	RuntimeCandidateFixtureCnt int     `json:"runtime_candidate_fixture_count"`
	RuntimeCandidateStrictCUDA bool    `json:"runtime_candidate_strict_cuda"`
}

type longDecodeSummary struct {
	BaselineCPUTokens              []int   `json:"baseline_cpu_tokens"`
	BaselineCUDATokens             []int   `json:"baseline_cuda_tokens"`
	CandidateCPUTokens             []int   `json:"candidate_cpu_tokens"`
	CandidateCUDATokens            []int   `json:"candidate_cuda_tokens"`
	CPUBaselineCandidateExact      bool    `json:"cpu_baseline_candidate_exact"`
	CUDABaselineCandidateExact     bool    `json:"cuda_baseline_candidate_exact"`
	CandidateCPUCUDATokensMatch    bool    `json:"candidate_cpu_cuda_tokens_match"`
	BaselineCPUCUDATokensMatch     bool    `json:"baseline_cpu_cuda_tokens_match"`
	CandidateCPUCanonicalPrefix    bool    `json:"candidate_cpu_canonical_frozen_prefix"`
	CandidateCUDACanonicalPrefix   bool    `json:"candidate_cuda_canonical_frozen_prefix"`
	BaselineCPUCanonicalPrefix     bool    `json:"baseline_cpu_canonical_frozen_prefix"`
	BaselineCUDACanonicalPrefix    bool    `json:"baseline_cuda_canonical_frozen_prefix"`
	CPUMatchedPrefixTokens         int     `json:"cpu_matched_prefix_tokens"`
	CPUFirstMismatchIndex          int     `json:"cpu_first_mismatch_index"`
	CUDAMatchedPrefixTokens        int     `json:"cuda_matched_prefix_tokens"`
	CUDAFirstMismatchIndex         int     `json:"cuda_first_mismatch_index"`
	CandidateCPUGeneratedTokens    int     `json:"candidate_cpu_generated_tokens"`
	CandidateCUDAGeneratedTokens   int     `json:"candidate_cuda_generated_tokens"`
	BaselineCPUGeneratedTokens     int     `json:"baseline_cpu_generated_tokens"`
	BaselineCUDAGeneratedTokens    int     `json:"baseline_cuda_generated_tokens"`
	CandidateCPUFinishReason       string  `json:"candidate_cpu_finish_reason"`
	CandidateCUDAFinishReason      string  `json:"candidate_cuda_finish_reason"`
	BaselineCPUFinishReason        string  `json:"baseline_cpu_finish_reason"`
	BaselineCUDAFinishReason       string  `json:"baseline_cuda_finish_reason"`
	CandidateCPUDecodeTPS          float64 `json:"candidate_cpu_decode_tokens_per_second"`
	CandidateCUDADecodeTPS         float64 `json:"candidate_cuda_decode_tokens_per_second"`
	BaselineCPUDecodeTPS           float64 `json:"baseline_cpu_decode_tokens_per_second"`
	BaselineCUDADecodeTPS          float64 `json:"baseline_cuda_decode_tokens_per_second"`
	TimingSingleRunObservationOnly bool    `json:"timing_single_run_observation_only"`
}

type gateCriterion struct {
	ID          string `json:"id"`
	Description string `json:"description"`
	Threshold   string `json:"threshold"`
	Observed    string `json:"observed"`
	Pass        bool   `json:"pass"`
}

type gateResult struct {
	GateVersion             string          `json:"gate_version"`
	Draft                   bool            `json:"draft"`
	Signed                  bool            `json:"signed"`
	Adopted                 bool            `json:"adopted"`
	AdoptionStatus          string          `json:"adoption_status"`
	Criteria                []gateCriterion `json:"criteria"`
	PassedCount             int             `json:"passed_count"`
	TotalCount              int             `json:"total_count"`
	AllPassed               bool            `json:"all_passed"`
	RecommendedForAdoption  bool            `json:"recommended_for_adoption"`
	RecommendationIsBinding bool            `json:"recommendation_is_binding"`
	BlockingReasons         []string        `json:"blocking_reasons"`
}

type report struct {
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
	Quantization            quantInfo                   `json:"quantization"`
	PriorEvidence           priorEvidence               `json:"prior_evidence"`
	Fixture                 fixtureInfo                 `json:"fixture"`
	MaxNewTokens            int                         `json:"max_new_tokens"`
	Baseline                map[string]*providerOutcome `json:"baseline"`
	Candidate               map[string]*providerOutcome `json:"candidate"`
	LongDecode              longDecodeSummary           `json:"long_decode"`
	Gate                    gateResult                  `json:"gate"`
	Adopted                 bool                        `json:"adopted"`
	AdoptionStatus          string                      `json:"adoption_status"`
	Limitations             []string                    `json:"limitations"`
}

type quantInfo struct {
	Mode          string   `json:"mode"`
	Algorithm     string   `json:"algorithm"`
	Bits          int      `json:"bits"`
	Symmetric     bool     `json:"symmetric"`
	NodesExcluded []string `json:"nodes_excluded"`
	SourceDecoder fileHash `json:"source_decoder"`
	Candidate     fileHash `json:"candidate_decoder"`
}

type fixtureInfo struct {
	Name               string `json:"name"`
	Width              int    `json:"width"`
	Height             int    `json:"height"`
	Prompt             string `json:"prompt"`
	ImageRawRGBSHA256  string `json:"image_raw_rgb_sha256"`
	FixturePNGSHA256   string `json:"fixture_png_sha256"`
	FrozenPrefixTokens []int  `json:"frozen_prefix_tokens"`
	PromptTokens       int    `json:"prompt_tokens"`
	ImageTokens        int    `json:"image_tokens"`
}

type runSpec struct {
	Label               string
	Role                string
	Provider            string
	ModelDir            string
	ORTLib              string
	Variant             string
	Policy              vlm.ExecutionPolicy
	ExpectedManifestSHA string
	AllowFailure        bool
	MaxNew              int
}

type m40LogitsReport struct {
	Schema               string `json:"schema"`
	CandidateVariant     string `json:"candidate_variant"`
	CandidateManifestSHA string `json:"candidate_manifest_sha256"`
	QuantizationMode     string `json:"quantization_mode"`
	Summary              struct {
		TotalForwardPasses int     `json:"total_forward_passes"`
		Top1MatchCount     int     `json:"top1_match_count"`
		Top1Agreement      float64 `json:"top1_agreement"`
		LogitsMinCosine    float64 `json:"logits_min_cosine"`
		HiddenMaxAbs       float64 `json:"hidden_max_abs"`
	} `json:"summary"`
}

type m40ProviderOutcome struct {
	Provider  string `json:"provider"`
	Status    string `json:"status"`
	Execution *struct {
		Provider        string `json:"provider"`
		StrictEP        bool   `json:"strict_ep"`
		CUDAInitialized bool   `json:"cuda_initialized"`
		Variant         string `json:"variant"`
	} `json:"execution"`
	Comparisons []struct {
		Name       string `json:"name"`
		ExactMatch bool   `json:"exact_match"`
	} `json:"comparisons"`
}

type m40RuntimeReport struct {
	Schema               string `json:"schema"`
	CandidateVariant     string `json:"candidate_variant"`
	CandidateManifestSHA string `json:"candidate_manifest_sha256"`
	Quantization         struct {
		Mode      string   `json:"mode"`
		Algorithm string   `json:"algorithm"`
		Excluded  []string `json:"nodes_excluded"`
	} `json:"quantization"`
	Baseline  map[string]*m40ProviderOutcome `json:"baseline"`
	Candidate map[string]*m40ProviderOutcome `json:"candidate"`
	Adopted   bool                           `json:"adopted"`
}

func main() {
	baselineDir := flag.String("baseline-dir", envOr("RAVEN_VLM_MODEL_DIR", defaultModelDir), "published FP16 Qwen3-VL-4B artifact directory")
	candidateDir := flag.String("candidate-dir", "", "temporary Phase 40/41 int8-qdq evaluation model directory")
	variant := flag.String("variant", "int8-qdq", "candidate quantization variant (must be int8-qdq)")
	ortLib := flag.String("ort-lib", envOr("RAVEN_ORT_LIB_PATH", ""), "ONNX Runtime DLL/so (must expose CUDAExecutionProvider)")
	outPath := flag.String("out", defaultReportPath, "output report JSON path")
	maxNew := flag.Int("max-new", defaultMaxNew, "greedy long-decode token count (must be 64 for frozen gate v1)")
	logitsPath := flag.String("logits-report", defaultLogitsReportPath, "frozen Phase 40 logits report path")
	runtimePath := flag.String("runtime-report", defaultRuntimeReportPath, "frozen Phase 40 runtime report path")
	flag.Parse()
	if *candidateDir == "" {
		fatal("-candidate-dir is required")
	}
	if *variant != "int8-qdq" {
		fatal("-variant must be int8-qdq")
	}
	if *maxNew != 64 {
		fatal("-max-new must be 64 for the frozen Phase 41 long-decode report")
	}
	if strings.TrimSpace(*ortLib) == "" {
		fatal("ORT library path is empty (set -ort-lib or RAVEN_ORT_LIB_PATH)")
	}

	baseAbs, err := filepath.Abs(*baselineDir)
	if err != nil {
		fatal("resolve baseline dir: %v", err)
	}
	candAbs, err := filepath.Abs(*candidateDir)
	if err != nil {
		fatal("resolve candidate dir: %v", err)
	}
	baseManifestRaw, err := os.ReadFile(filepath.Join(baseAbs, "manifest.json"))
	if err != nil {
		fatal("read baseline manifest: %v", err)
	}
	baseManifestSHA := sha256Hex(baseManifestRaw)
	if baseManifestSHA != sourceManifestSHA256 || int64(len(baseManifestRaw)) != sourceManifestBytes {
		fatal("baseline manifest sha/bytes=%s/%d want Phase 35 manifest %s/%d", baseManifestSHA, len(baseManifestRaw), sourceManifestSHA256, sourceManifestBytes)
	}
	candManifestRaw, err := os.ReadFile(filepath.Join(candAbs, "manifest.json"))
	if err != nil {
		fatal("read candidate manifest: %v", err)
	}
	candManifestSHA := sha256Hex(candManifestRaw)
	if candManifestSHA != candidateManifestSHA256 || int64(len(candManifestRaw)) != candidateManifestBytes {
		fatal("candidate manifest sha/bytes=%s/%d want %s/%d", candManifestSHA, len(candManifestRaw), candidateManifestSHA256, candidateManifestBytes)
	}
	evalRaw, err := os.ReadFile(filepath.Join(candAbs, "eval_model_record.json"))
	if err != nil {
		fatal("read eval_model_record.json: %v", err)
	}
	var evalRec evalModelRecord
	if err := json.Unmarshal(evalRaw, &evalRec); err != nil {
		fatal("parse eval_model_record.json: %v", err)
	}
	if evalRec.Schema != "m40-qwen3vl-4b-qdq-eval-model-record-v1" || evalRec.Published {
		fatal("unexpected eval_model_record schema/published: %q/%v", evalRec.Schema, evalRec.Published)
	}
	if evalRec.SourceManifestSHA256 != baseManifestSHA {
		fatal("eval record source_manifest_sha256=%s want %s", evalRec.SourceManifestSHA256, baseManifestSHA)
	}
	if evalRec.CandidateVariant != *variant {
		fatal("eval record candidate_variant=%q want %q", evalRec.CandidateVariant, *variant)
	}
	if evalRec.CandidateManifestSHA256 != candManifestSHA || evalRec.CandidateManifestBytes != int64(len(candManifestRaw)) {
		fatal("candidate manifest sha/bytes mismatch: actual=%s/%d record=%s/%d", candManifestSHA, len(candManifestRaw), evalRec.CandidateManifestSHA256, evalRec.CandidateManifestBytes)
	}
	qrec := evalRec.QuantizationRecord
	candidateGraph := filepath.ToSlash(filepath.Join(*variant, "decoder.onnx"))
	candidateData := filepath.ToSlash(filepath.Join(*variant, "decoder.onnx.data"))
	if err := verifyEvalFile(evalRec, candidateGraph, candidateDecoderSHA256, candidateDecoderBytes); err != nil {
		fatal("candidate decoder graph provenance: %v", err)
	}
	if err := verifyEvalFile(evalRec, candidateData, candidateDecoderDataSHA, candidateDecoderDataLen); err != nil {
		fatal("candidate decoder data provenance: %v", err)
	}
	if qrec.SourceDecoder.SHA256 != sourceDecoderSHA256 || qrec.SourceDecoder.Bytes != sourceDecoderBytes ||
		qrec.SourceDecoder.DataSHA256 != sourceDecoderDataSHA256 || qrec.SourceDecoder.DataBytes != sourceDecoderDataBytes {
		fatal("quantization record source decoder hashes do not match published FP16 decoder")
	}
	if qrec.OutputModel.SHA256 != candidateDecoderSHA256 || qrec.OutputModel.Bytes != candidateDecoderBytes ||
		qrec.OutputModel.DataSHA256 != candidateDecoderDataSHA || qrec.OutputModel.DataBytes != candidateDecoderDataLen {
		fatal("quantization record output decoder hashes do not match frozen Phase 40 candidate")
	}
	if qrec.Mode != "int8-qdq-weight-only" || qrec.Algorithm != quantizationAlgorithm ||
		qrec.Bits != 8 || !qrec.Symmetric || len(qrec.NodesExcluded) != 1 || qrec.NodesExcluded[0] != "MatMul_03783" {
		fatal("unexpected quantization record mode/algorithm/bits/symmetric/excluded")
	}

	prior, err := loadPriorEvidence(*logitsPath, *runtimePath)
	if err != nil {
		fatal("prior Phase 40 evidence: %v", err)
	}

	fixture, img, err := loadCanonicalFixture()
	if err != nil {
		fatal("canonical fixture: %v", err)
	}
	frozen := []int{1986, 2168, 7952}

	baseCPU, err := runSide(runSpec{
		Label: "baseline_cpu", Role: "baseline", Provider: "cpu", ModelDir: baseAbs, ORTLib: *ortLib,
		Variant: "fp16", Policy: vlm.ExecutionCPUOnly, ExpectedManifestSHA: baseManifestSHA, MaxNew: *maxNew,
	}, img)
	if err != nil {
		fatal("baseline CPU run: %v", err)
	}
	debug.FreeOSMemory()
	baseCUDA, err := runSide(runSpec{
		Label: "baseline_cuda", Role: "baseline", Provider: "cuda", ModelDir: baseAbs, ORTLib: *ortLib,
		Variant: "fp16", Policy: vlm.ExecutionRequireGPU, ExpectedManifestSHA: baseManifestSHA, MaxNew: *maxNew,
	}, img)
	if err != nil {
		fatal("baseline CUDA run: %v", err)
	}
	debug.FreeOSMemory()
	candCPU, err := runSide(runSpec{
		Label: "candidate_cpu", Role: "candidate", Provider: "cpu", ModelDir: candAbs, ORTLib: *ortLib,
		Variant: *variant, Policy: vlm.ExecutionCPUOnly, ExpectedManifestSHA: candManifestSHA,
		AllowFailure: true, MaxNew: *maxNew,
	}, img)
	if err != nil {
		fatal("candidate CPU harness error: %v", err)
	}
	debug.FreeOSMemory()
	candCUDA, err := runSide(runSpec{
		Label: "candidate_cuda", Role: "candidate", Provider: "cuda", ModelDir: candAbs, ORTLib: *ortLib,
		Variant: *variant, Policy: vlm.ExecutionRequireGPU, ExpectedManifestSHA: candManifestSHA,
		AllowFailure: true, MaxNew: *maxNew,
	}, img)
	if err != nil {
		fatal("candidate CUDA harness error: %v", err)
	}

	if baseCPU.Status != "passed" || baseCPU.Case == nil || !hasPrefix(baseCPU.Case.Tokens, frozen) {
		fatal("baseline CPU did not pass or canonical prefix mismatch")
	}
	if baseCUDA.Status != "passed" || baseCUDA.Case == nil || !hasPrefix(baseCUDA.Case.Tokens, frozen) {
		fatal("baseline CUDA did not pass or canonical prefix mismatch")
	}

	summary := buildLongDecodeSummary(baseCPU, baseCUDA, candCPU, candCUDA, frozen)
	gate := buildGate(prior, summary)
	qinfo := quantInfo{
		Mode: qrec.Mode, Algorithm: qrec.Algorithm, Bits: qrec.Bits, Symmetric: qrec.Symmetric,
		NodesExcluded: append([]string(nil), qrec.NodesExcluded...),
		SourceDecoder: fileHash{SHA256: qrec.SourceDecoder.SHA256, Bytes: qrec.SourceDecoder.Bytes, DataSHA256: qrec.SourceDecoder.DataSHA256, DataBytes: qrec.SourceDecoder.DataBytes},
		Candidate:     fileHash{SHA256: qrec.OutputModel.SHA256, Bytes: qrec.OutputModel.Bytes, DataSHA256: qrec.OutputModel.DataSHA256, DataBytes: qrec.OutputModel.DataBytes},
	}
	rep := report{
		Schema: reportSchema, ReportType: reportType,
		GeneratedAt: time.Now().UTC().Format(time.RFC3339), Method: method,
		SourceManifestSHA256: baseManifestSHA, SourceManifestBytes: int64(len(baseManifestRaw)),
		ModelFamily: modelFamily, ModelRevision: modelRevision, WeightsSHA256: weightsSHA256,
		GraphContractVersion: graphContract, ThresholdVersion: thresholdVersion,
		CandidateVariant: *variant, CandidateManifestSHA256: candManifestSHA,
		CandidateManifestBytes:  int64(len(candManifestRaw)),
		CandidateEvaluationOnly: true, CandidatePublished: false,
		Quantization: qinfo, PriorEvidence: prior, Fixture: fixture,
		MaxNewTokens: *maxNew,
		Baseline:     map[string]*providerOutcome{"cpu": baseCPU, "cuda": baseCUDA},
		Candidate:    map[string]*providerOutcome{"cpu": candCPU, "cuda": candCUDA},
		LongDecode:   summary, Gate: gate,
		Adopted: false, AdoptionStatus: adoptionStatus,
		Limitations: []string{
			"The candidate decoder is a temporary Phase 40/41 static QDQ weight-only INT8 evaluation artifact generated outside the repository; it was not published into the 4B model artifact or manifest, and adopted=false.",
			"Long decode is a single greedy 64-token run on one canonical 64x96 fixture (3-token frozen prefix plus 61 additional tokens where the run does not stop early) per provider (CPU/CUDA); it is a long-horizon parity probe, not a task-quality, multi-image, or full-model accuracy benchmark.",
			"Timing values are single-run cold-session observations on one Windows x64 RTX 4070 Ti host with manifest hash verification enabled; they are not a performance benchmark, tail-latency measurement, or throughput/peak-VRAM claim.",
			"The draft gate v1 (m41-qdq-int8-gate-v1-draft) is a proposal only: it is unsigned by the owner, does not modify published thresholds or manifest, and leaves adopted=false pending owner sign-off plus task-quality/real-dataset evaluation.",
			"Python ORT in the project environment has CPU-only execution providers; CUDA validation is performed exclusively by this Go runtime run with the external GPU ORT DLL and strict CUDA EP placement.",
			"Candidate CPU/CUDA failures are recorded as load_failed/run_failed outcomes rather than silently falling back; strict EP fallback remains disabled and no CUDA Graph capture, concurrency, or cross-platform claim is made.",
		},
	}
	raw, err := json.MarshalIndent(rep, "", "  ")
	if err != nil {
		fatal("marshal report: %v", err)
	}
	raw = append(raw, '\n')
	if err := os.MkdirAll(filepath.Dir(*outPath), 0o755); err != nil {
		fatal("create report dir: %v", err)
	}
	if err := os.WriteFile(*outPath, raw, 0o644); err != nil {
		fatal("write report: %v", err)
	}
	fmt.Printf("OK schema=%s report_sha256=%s bytes=%d gate_all_passed=%v recommended=%v adopted=%v\n",
		reportSchema, sha256Hex(raw), len(raw), gate.AllPassed, gate.RecommendedForAdoption, gate.Adopted)
	for _, label := range []string{"baseline.cpu", "baseline.cuda", "candidate.cpu", "candidate.cuda"} {
		out := map[string]*providerOutcome{"baseline.cpu": baseCPU, "baseline.cuda": baseCUDA, "candidate.cpu": candCPU, "candidate.cuda": candCUDA}[label]
		fmt.Printf("%-15s status=%s error=%q", label, out.Status, out.Error)
		if out.Execution != nil {
			fmt.Printf(" variant=%s provider=%s strict_ep=%v init_s=%.3f", out.Execution.Variant, out.Execution.Provider, out.Execution.StrictEP, out.Execution.SessionInitSeconds)
		}
		if out.Case != nil {
			fmt.Printf(" generated=%d finish=%s decode_tps=%.6f tokens=%v", out.Case.GeneratedTokens, out.Case.FinishReason, out.Case.DecodeTokensPerSecond, out.Case.Tokens)
		}
		fmt.Println()
	}
}

func loadPriorEvidence(logitsPath, runtimePath string) (priorEvidence, error) {
	lraw, err := os.ReadFile(logitsPath)
	if err != nil {
		return priorEvidence{}, fmt.Errorf("read logits report: %w", err)
	}
	if sha256Hex(lraw) != logitsReportSHA256 || int64(len(lraw)) != logitsReportBytes {
		return priorEvidence{}, fmt.Errorf("logits report sha/bytes=%s/%d want %s/%d", sha256Hex(lraw), len(lraw), logitsReportSHA256, logitsReportBytes)
	}
	var lr m40LogitsReport
	if err := json.Unmarshal(lraw, &lr); err != nil {
		return priorEvidence{}, fmt.Errorf("parse logits report: %w", err)
	}
	if lr.Schema != "m40-qwen3vl-4b-qdq-logits-report-v1" || lr.CandidateVariant != "int8-qdq" ||
		lr.CandidateManifestSHA != candidateManifestSHA256 || lr.QuantizationMode != "int8-qdq-weight-only" ||
		lr.Summary.TotalForwardPasses != 12 || lr.Summary.Top1MatchCount != 12 {
		return priorEvidence{}, fmt.Errorf("logits report identity/summary mismatch: %+v", lr)
	}
	rraw, err := os.ReadFile(runtimePath)
	if err != nil {
		return priorEvidence{}, fmt.Errorf("read runtime report: %w", err)
	}
	if sha256Hex(rraw) != runtimeReportSHA256 || int64(len(rraw)) != runtimeReportBytes {
		return priorEvidence{}, fmt.Errorf("runtime report sha/bytes=%s/%d want %s/%d", sha256Hex(rraw), len(rraw), runtimeReportSHA256, runtimeReportBytes)
	}
	var rr m40RuntimeReport
	if err := json.Unmarshal(rraw, &rr); err != nil {
		return priorEvidence{}, fmt.Errorf("parse runtime report: %w", err)
	}
	if rr.Schema != "m40-qwen3vl-4b-qdq-runtime-report-v1" || rr.CandidateVariant != "int8-qdq" ||
		rr.CandidateManifestSHA != candidateManifestSHA256 || rr.Quantization.Mode != "int8-qdq-weight-only" ||
		rr.Quantization.Algorithm != quantizationAlgorithm || rr.Adopted {
		return priorEvidence{}, fmt.Errorf("runtime report identity/quantization mismatch")
	}
	if len(rr.Quantization.Excluded) != 1 || rr.Quantization.Excluded[0] != "MatMul_03783" {
		return priorEvidence{}, fmt.Errorf("runtime report excluded nodes=%v want [MatMul_03783]", rr.Quantization.Excluded)
	}
	bCPU, bCUDA := rr.Baseline["cpu"], rr.Baseline["cuda"]
	cCPU, cCUDA := rr.Candidate["cpu"], rr.Candidate["cuda"]
	if bCPU == nil || bCUDA == nil || cCPU == nil || cCUDA == nil || len(cCPU.Comparisons) == 0 || len(cCPU.Comparisons) != len(cCUDA.Comparisons) {
		return priorEvidence{}, fmt.Errorf("runtime report provider/comparison shape invalid")
	}
	exactCount := func(o *m40ProviderOutcome) int {
		n := 0
		for _, c := range o.Comparisons {
			if c.ExactMatch {
				n++
			}
		}
		return n
	}
	if len(cCPU.Comparisons) != 5 || len(cCUDA.Comparisons) != 5 {
		return priorEvidence{}, fmt.Errorf("runtime report fixture counts cpu=%d cuda=%d want 5/5", len(cCPU.Comparisons), len(cCUDA.Comparisons))
	}
	return priorEvidence{
		LogitsReportSHA256: logitsReportSHA256, LogitsReportBytes: int64(len(lraw)),
		RuntimeReportSHA256: runtimeReportSHA256, RuntimeReportBytes: int64(len(rraw)),
		LogitsSchema: lr.Schema, RuntimeSchema: rr.Schema,
		LogitsTotalForwardPasses: lr.Summary.TotalForwardPasses, LogitsTop1MatchCount: lr.Summary.Top1MatchCount,
		LogitsTop1Agreement: lr.Summary.Top1Agreement, LogitsMinCosine: lr.Summary.LogitsMinCosine,
		HiddenMaxAbs:             lr.Summary.HiddenMaxAbs,
		RuntimeBaselineCPUStatus: bCPU.Status, RuntimeBaselineCUDAStatus: bCUDA.Status,
		RuntimeCandidateCPUStatus: cCPU.Status, RuntimeCandidateCUDAStatus: cCUDA.Status,
		RuntimeCandidateCPUExact: exactCount(cCPU), RuntimeCandidateCUDAExact: exactCount(cCUDA),
		RuntimeCandidateFixtureCnt: len(cCPU.Comparisons),
		RuntimeCandidateStrictCUDA: cCUDA.Execution != nil && cCUDA.Execution.Provider == "cuda" && cCUDA.Execution.StrictEP && cCUDA.Execution.CUDAInitialized && cCUDA.Execution.Variant == "int8-qdq" && cCPU.Execution != nil && cCPU.Execution.Provider == "cpu" && !cCPU.Execution.StrictEP && !cCPU.Execution.CUDAInitialized && cCPU.Execution.Variant == "int8-qdq",
	}, nil
}

func runSide(spec runSpec, img image.Image) (*providerOutcome, error) {
	out := &providerOutcome{Provider: spec.Provider, Policy: policyString(spec.Policy)}
	cfg := qwen3vl.DefaultConfig()
	cfg.SystemPrompt = ""
	cfg.ModelDir = spec.ModelDir
	cfg.OnnxRuntimeLibPath = spec.ORTLib
	cfg.Policy = spec.Policy
	cfg.SkipFileHashVerify = false
	cfg.Variant = spec.Variant
	loadStart := time.Now()
	eng, err := qwen3vl.New(cfg)
	if err != nil {
		if spec.AllowFailure {
			out.Status = "load_failed"
			out.Error = sanitizeError(err, spec.ModelDir)
			return out, nil
		}
		return nil, err
	}
	defer func() { _ = eng.Destroy() }()
	loadSeconds := time.Since(loadStart).Seconds()
	info := eng.ExecutionInfo()
	ex := &executionInfo{
		Policy: policyString(info.Policy), Provider: info.Provider,
		ORTReportedVersion: info.ORTReportedVersion, CUDAInitialized: info.CUDAInitialized,
		StrictEP: info.StrictEP, VisionProvider: info.VisionProvider, EmbedProvider: info.EmbedProvider,
		DecoderProvider: info.DecoderProvider, Variant: info.Variant,
		ActivationDType: info.ActivationDType, GraphContractVersion: info.GraphContractVersion,
		ModelArtifactID: info.ModelArtifactID, SessionInitSeconds: round6(loadSeconds),
		HashVerifyEnabled: true,
	}
	out.Execution = ex
	if err := checkExecution(ex, spec); err != nil {
		if spec.AllowFailure {
			out.Status = "load_failed"
			out.Error = err.Error()
			return out, nil
		}
		return nil, fmt.Errorf("%s execution placement check: %w", spec.Label, err)
	}
	if info.ORTReportedVersion != "1.32.0" {
		if spec.AllowFailure {
			out.Status = "load_failed"
			out.Error = fmt.Sprintf("ORT version=%q want 1.32.0", info.ORTReportedVersion)
			return out, nil
		}
		return nil, fmt.Errorf("%s ORT version=%q want 1.32.0", spec.Label, info.ORTReportedVersion)
	}
	req := qwen3vl.ChatRequest{
		UserPrompt: canonicalPrompt,
		Generation: vlm.Request{MaxNewTokens: spec.MaxNew, Temperature: 0},
	}
	start := time.Now()
	res, err := eng.Chat(context.Background(), img, req)
	wall := time.Since(start).Seconds()
	if err != nil {
		if spec.AllowFailure {
			out.Status = "run_failed"
			out.Error = sanitizeError(err, spec.ModelDir)
			return out, nil
		}
		return nil, fmt.Errorf("%s long decode: %w", spec.Label, err)
	}
	if res.Usage.PromptTokens != 86 || res.Usage.ImageTokens != 70 || res.Usage.PrefillChunks != 1 ||
		res.Usage.GeneratedTokens != len(res.TokenIDs) || len(res.TokenIDs) == 0 ||
		res.Usage.PrefillDuration <= 0 || res.Usage.DecodeDuration <= 0 || wall <= 0 {
		msg := fmt.Sprintf("long decode usage contract mismatch: usage=%+v tokens=%d wall=%v", res.Usage, len(res.TokenIDs), wall)
		if spec.AllowFailure {
			out.Status = "run_failed"
			out.Error = msg
			return out, nil
		}
		return nil, fmt.Errorf("%s %s", spec.Label, msg)
	}
	if res.Usage.GeneratedTokens > spec.MaxNew {
		msg := fmt.Sprintf("generated tokens=%d exceeds max_new_tokens=%d", res.Usage.GeneratedTokens, spec.MaxNew)
		if spec.AllowFailure {
			out.Status = "run_failed"
			out.Error = msg
			return out, nil
		}
		return nil, fmt.Errorf("%s %s", spec.Label, msg)
	}
	decodeMS := durationMS(res.Usage.DecodeDuration)
	tps := 0.0
	if decodeMS > 0 {
		tps = float64(res.Usage.GeneratedTokens) / (decodeMS / 1000.0)
	}
	out.Case = &caseOutcome{
		Name: canonicalName, MaxNewTokens: spec.MaxNew,
		Tokens: append([]int(nil), res.TokenIDs...), PromptTokens: res.Usage.PromptTokens,
		ImageTokens: res.Usage.ImageTokens, GeneratedTokens: res.Usage.GeneratedTokens,
		PrefillChunks: res.Usage.PrefillChunks, FinishReason: string(res.FinishReason),
		PrefillDurationMS: round6(durationMS(res.Usage.PrefillDuration)),
		DecodeDurationMS:  round6(decodeMS), WallSeconds: round6(wall),
		DecodeTokensPerSecond: round6(tps),
	}
	out.Status = "passed"
	return out, nil
}

func buildLongDecodeSummary(baseCPU, baseCUDA, candCPU, candCUDA *providerOutcome, frozen []int) longDecodeSummary {
	s := longDecodeSummary{TimingSingleRunObservationOnly: true}
	getTokens := func(o *providerOutcome) []int {
		if o == nil || o.Case == nil {
			return nil
		}
		return o.Case.Tokens
	}
	bCPU, bCUDA, cCPU, cCUDA := getTokens(baseCPU), getTokens(baseCUDA), getTokens(candCPU), getTokens(candCUDA)
	s.BaselineCPUTokens = append([]int(nil), bCPU...)
	s.BaselineCUDATokens = append([]int(nil), bCUDA...)
	s.CandidateCPUTokens = append([]int(nil), cCPU...)
	s.CandidateCUDATokens = append([]int(nil), cCUDA...)
	s.CPUBaselineCandidateExact = len(bCPU) > 0 && equalInts(bCPU, cCPU)
	s.CUDABaselineCandidateExact = len(bCUDA) > 0 && equalInts(bCUDA, cCUDA)
	s.CandidateCPUCUDATokensMatch = len(cCPU) > 0 && equalInts(cCPU, cCUDA)
	s.BaselineCPUCUDATokensMatch = len(bCPU) > 0 && equalInts(bCPU, bCUDA)
	s.CandidateCPUCanonicalPrefix = hasPrefix(cCPU, frozen)
	s.CandidateCUDACanonicalPrefix = hasPrefix(cCUDA, frozen)
	s.BaselineCPUCanonicalPrefix = hasPrefix(bCPU, frozen)
	s.BaselineCUDACanonicalPrefix = hasPrefix(bCUDA, frozen)
	s.CPUMatchedPrefixTokens = matchedPrefix(bCPU, cCPU)
	s.CPUFirstMismatchIndex = firstMismatch(bCPU, cCPU)
	s.CUDAMatchedPrefixTokens = matchedPrefix(bCUDA, cCUDA)
	s.CUDAFirstMismatchIndex = firstMismatch(bCUDA, cCUDA)
	setCase := func(o *providerOutcome) (int, string, float64) {
		if o == nil || o.Case == nil {
			return 0, "", 0
		}
		return o.Case.GeneratedTokens, o.Case.FinishReason, o.Case.DecodeTokensPerSecond
	}
	s.BaselineCPUGeneratedTokens, s.BaselineCPUFinishReason, s.BaselineCPUDecodeTPS = setCase(baseCPU)
	s.BaselineCUDAGeneratedTokens, s.BaselineCUDAFinishReason, s.BaselineCUDADecodeTPS = setCase(baseCUDA)
	s.CandidateCPUGeneratedTokens, s.CandidateCPUFinishReason, s.CandidateCPUDecodeTPS = setCase(candCPU)
	s.CandidateCUDAGeneratedTokens, s.CandidateCUDAFinishReason, s.CandidateCUDADecodeTPS = setCase(candCUDA)
	return s
}

func buildGate(prior priorEvidence, s longDecodeSummary) gateResult {
	c := make([]gateCriterion, 0, 12)
	add := func(id, desc, threshold, observed string, pass bool) {
		c = append(c, gateCriterion{ID: id, Description: desc, Threshold: threshold, Observed: observed, Pass: pass})
	}
	add("prior_logits_top1_agreement", "Phase 40 frozen logits top1 agreement across 12 teacher-forced forwards", ">= 0.90", fmt.Sprintf("%.6f", prior.LogitsTop1Agreement), prior.LogitsTop1Agreement >= 0.90)
	add("prior_logits_min_cosine", "Phase 40 frozen logits min cosine", ">= 0.99", fmt.Sprintf("%.6f", prior.LogitsMinCosine), prior.LogitsMinCosine >= 0.99)
	add("prior_hidden_max_abs", "Phase 40 frozen hidden max absolute error", "<= 16.0", fmt.Sprintf("%.6f", prior.HiddenMaxAbs), prior.HiddenMaxAbs <= 16.0)
	add("prior_runtime_candidate_cpu", "Phase 40 frozen runtime candidate CPU status and exact fixtures", "passed and 5/5 exact", fmt.Sprintf("%s %d/%d", prior.RuntimeCandidateCPUStatus, prior.RuntimeCandidateCPUExact, prior.RuntimeCandidateFixtureCnt), prior.RuntimeCandidateCPUStatus == "passed" && prior.RuntimeCandidateCPUExact == 5 && prior.RuntimeCandidateFixtureCnt == 5)
	add("prior_runtime_candidate_cuda", "Phase 40 frozen runtime candidate strict CUDA status and exact fixtures", "strict_ep=true, passed and 5/5 exact", fmt.Sprintf("%s %d/%d strict=%v", prior.RuntimeCandidateCUDAStatus, prior.RuntimeCandidateCUDAExact, prior.RuntimeCandidateFixtureCnt, prior.RuntimeCandidateStrictCUDA), prior.RuntimeCandidateCUDAStatus == "passed" && prior.RuntimeCandidateCUDAExact == 5 && prior.RuntimeCandidateFixtureCnt == 5 && prior.RuntimeCandidateStrictCUDA)
	add("long_decode_candidate_cpu_exact", "Candidate CPU long decode matches baseline CPU token-for-token", "exact 64-token sequence", fmt.Sprintf("exact=%v generated=%d finish=%s matched_prefix=%d", s.CPUBaselineCandidateExact, s.CandidateCPUGeneratedTokens, s.CandidateCPUFinishReason, s.CPUMatchedPrefixTokens), s.CPUBaselineCandidateExact)
	add("long_decode_candidate_cuda_exact", "Candidate CUDA long decode matches baseline CUDA token-for-token", "exact 64-token sequence", fmt.Sprintf("exact=%v generated=%d finish=%s matched_prefix=%d", s.CUDABaselineCandidateExact, s.CandidateCUDAGeneratedTokens, s.CandidateCUDAFinishReason, s.CUDAMatchedPrefixTokens), s.CUDABaselineCandidateExact)
	add("long_decode_candidate_cross_provider", "Candidate CPU and CUDA long decode tokens are identical", "identical token sequences", fmt.Sprintf("match=%v cpu_n=%d cuda_n=%d", s.CandidateCPUCUDATokensMatch, len(s.CandidateCPUTokens), len(s.CandidateCUDATokens)), s.CandidateCPUCUDATokensMatch)
	add("long_decode_baseline_cross_provider", "Baseline CPU and CUDA long decode tokens are identical (control)", "identical token sequences", fmt.Sprintf("match=%v cpu_n=%d cuda_n=%d", s.BaselineCPUCUDATokensMatch, len(s.BaselineCPUTokens), len(s.BaselineCUDATokens)), s.BaselineCPUCUDATokensMatch)
	add("long_decode_canonical_frozen_prefix", "Candidate CPU/CUDA long decode starts with the frozen canonical 3-token prefix", "[1986,2168,7952] prefix on both providers", fmt.Sprintf("cpu=%v cuda=%v", s.CandidateCPUCanonicalPrefix, s.CandidateCUDACanonicalPrefix), s.CandidateCPUCanonicalPrefix && s.CandidateCUDACanonicalPrefix)
	add("long_decode_token_coverage", "Candidate long decode generated at least 32 greedy tokens (max_new_tokens=64)", ">= 32 tokens", fmt.Sprintf("cpu=%d cuda=%d", s.CandidateCPUGeneratedTokens, s.CandidateCUDAGeneratedTokens), s.CandidateCPUGeneratedTokens >= 32 && s.CandidateCUDAGeneratedTokens >= 32)
	passed := 0
	var failedIDs []string
	for _, k := range c {
		if k.Pass {
			passed++
		} else {
			failedIDs = append(failedIDs, k.ID)
		}
	}
	all := passed == len(c)
	reasons := []string{
		"gate is a draft proposal and is unsigned by the owner; published thresholds and manifest are unchanged",
		"no task-quality, multi-image, multi-turn, or real-dataset quantization accuracy evaluation has been signed",
	}
	if !all {
		reasons = append([]string{"failed gate criteria: " + strings.Join(failedIDs, ", ")}, reasons...)
	}
	return gateResult{
		GateVersion: gateVersion, Draft: true, Signed: false, Adopted: false,
		AdoptionStatus: adoptionStatus, Criteria: c, PassedCount: passed, TotalCount: len(c),
		AllPassed: all, RecommendedForAdoption: all, RecommendationIsBinding: false,
		BlockingReasons: reasons,
	}
}

func verifyEvalFile(rec evalModelRecord, rel, wantSHA string, wantBytes int64) error {
	entry, ok := rec.Files[rel]
	if !ok {
		return fmt.Errorf("eval record missing file %q", rel)
	}
	if entry.SHA256 != wantSHA || entry.Bytes != wantBytes {
		return fmt.Errorf("eval file %q entry sha/bytes=%s/%d want %s/%d", rel, entry.SHA256, entry.Bytes, wantSHA, wantBytes)
	}
	return nil
}

func loadCanonicalFixture() (fixtureInfo, image.Image, error) {
	img, err := png.Decode(bytes.NewReader(canonicalPNG))
	if err != nil {
		return fixtureInfo{}, nil, fmt.Errorf("decode canonical png: %w", err)
	}
	b := img.Bounds()
	if b.Dx() != 96 || b.Dy() != 64 {
		return fixtureInfo{}, nil, fmt.Errorf("canonical size=%dx%d want 96x64", b.Dx(), b.Dy())
	}
	raw := rawRGB(img)
	rawSHA, pngSHA := sha256Hex(raw), sha256Hex(canonicalPNG)
	if pngSHA != canonicalPNGSHA256 || rawSHA != canonicalRawSHA256 {
		return fixtureInfo{}, nil, fmt.Errorf("canonical fixture sha mismatch raw=%s png=%s", rawSHA, pngSHA)
	}
	rgba := image.NewRGBA(image.Rect(0, 0, 96, 64))
	for i := 0; i < 96*64; i++ {
		rgba.Pix[i*4+0] = raw[i*3+0]
		rgba.Pix[i*4+1] = raw[i*3+1]
		rgba.Pix[i*4+2] = raw[i*3+2]
		rgba.Pix[i*4+3] = 255
	}
	return fixtureInfo{
		Name: canonicalName, Width: 96, Height: 64, Prompt: canonicalPrompt,
		ImageRawRGBSHA256: rawSHA, FixturePNGSHA256: pngSHA,
		FrozenPrefixTokens: []int{1986, 2168, 7952}, PromptTokens: 86, ImageTokens: 70,
	}, rgba, nil
}

func rawRGB(img image.Image) []byte {
	b := img.Bounds()
	out := make([]byte, 0, b.Dx()*b.Dy()*3)
	for y := b.Min.Y; y < b.Max.Y; y++ {
		for x := b.Min.X; x < b.Max.X; x++ {
			r, g, bl, _ := img.At(x, y).RGBA()
			out = append(out, byte(r>>8), byte(g>>8), byte(bl>>8))
		}
	}
	return out
}

func checkExecution(ex *executionInfo, spec runSpec) error {
	if ex.Variant != spec.Variant || ex.ActivationDType != "float16" || ex.GraphContractVersion != graphContract {
		return fmt.Errorf("variant/dtype/graph=%q/%q/%q want %q/float16/%q", ex.Variant, ex.ActivationDType, ex.GraphContractVersion, spec.Variant, graphContract)
	}
	if !strings.HasSuffix(ex.ModelArtifactID, "#manifest-sha256:"+spec.ExpectedManifestSHA) {
		return fmt.Errorf("model_artifact_id=%q does not bind manifest sha %s", ex.ModelArtifactID, spec.ExpectedManifestSHA)
	}
	switch spec.Policy {
	case vlm.ExecutionRequireGPU:
		if ex.Provider != "cuda" || !ex.CUDAInitialized || !ex.StrictEP || ex.VisionProvider != "cuda" || ex.DecoderProvider != "cuda" || ex.EmbedProvider != "cpu" {
			return fmt.Errorf("CUDA placement mismatch: %+v", ex)
		}
	case vlm.ExecutionCPUOnly:
		if ex.Provider != "cpu" || ex.CUDAInitialized || ex.VisionProvider != "cpu" || ex.DecoderProvider != "cpu" || ex.EmbedProvider != "cpu" {
			return fmt.Errorf("CPU placement mismatch: %+v", ex)
		}
	default:
		return fmt.Errorf("unsupported policy %q", spec.Policy)
	}
	return nil
}

func sanitizeError(err error, dirs ...string) string {
	msg := err.Error()
	for i, d := range dirs {
		if d == "" {
			continue
		}
		msg = strings.ReplaceAll(msg, d, fmt.Sprintf("<model-dir-%d>", i))
		msg = strings.ReplaceAll(msg, filepath.ToSlash(d), fmt.Sprintf("<model-dir-%d>", i))
	}
	return msg
}

func hasPrefix(a, prefix []int) bool {
	if len(a) < len(prefix) {
		return false
	}
	for i := range prefix {
		if a[i] != prefix[i] {
			return false
		}
	}
	return true
}

func equalInts(a, b []int) bool {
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

func matchedPrefix(a, b []int) int {
	n := len(a)
	if len(b) < n {
		n = len(b)
	}
	i := 0
	for i < n && a[i] == b[i] {
		i++
	}
	return i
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

func durationMS(d time.Duration) float64 { return float64(d) / float64(time.Millisecond) }

func round6(v float64) float64 {
	return float64(int64(v*1e6+0.5)) / 1e6
}

func policyString(p vlm.ExecutionPolicy) string {
	if p == "" {
		return "auto"
	}
	return string(p)
}

func sha256Hex(b []byte) string {
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}

func envOr(key, fallback string) string {
	if v := strings.TrimSpace(os.Getenv(key)); v != "" {
		return v
	}
	return fallback
}

func fatal(format string, args ...any) {
	fmt.Fprintf(os.Stderr, "qwen3vl4bqdqdecode: "+format+"\n", args...)
	os.Exit(1)
}
