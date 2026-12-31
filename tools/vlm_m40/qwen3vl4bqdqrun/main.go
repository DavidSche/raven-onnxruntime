// Command qwen3vl4bqdqrun evaluates the temporary, non-published Qwen3-VL-4B
// static QDQ weight-only INT8 decoder candidate on CPU and CUDA with the Go
// vision/qwen3vl runtime and records live token-parity + timing evidence.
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
	"sort"
	"strings"
	"time"

	"github.com/DavidSche/raven-onnxruntime/vision/qwen3vl"
	"github.com/DavidSche/raven-onnxruntime/vision/vlm"
)

const (
	reportSchema = "m40-qwen3vl-4b-qdq-runtime-report-v1"
	reportType   = "vlm_m40_qwen3vl_4b_qdq_runtime_evaluation"
	method       = "live_go_runtime_cpu_and_cuda_inference_published_fp16_baseline_vs_temporary_qdq_int8_candidate"

	sourceManifestSHA256 = "5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782"
	modelFamily          = "qwen3-vl"
	modelRevision        = "Qwen/Qwen3-VL-4B-Instruct@ebb281ec70b05090aa6165b016eac8ec08e71b17"
	weightsSHA256        = "0b6fede7f8ae1facb47bac46b1e1e68189aa9a5dacce38a6ce12ddf0966d3209"
	graphContract        = "3"
	thresholdVersion     = "m4-fp16-thresholds-v2"

	canonicalPNGSHA256 = "c5d4fa12c6cbdd8d6b005c2d1cce889ff589decfe3979760a34de2c5106beb3e"
	canonicalRawSHA256 = "68610c152ba70d29e1dae1e9ac192f191612870d31cbb97e81fa226b35112bbc"
	canonicalName      = "small_96x64"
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

type fixtureSpec struct {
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
	img       image.Image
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

type caseComparison struct {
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
	Provider    string           `json:"provider"`
	Policy      string           `json:"policy"`
	Status      string           `json:"status"`
	Error       string           `json:"error,omitempty"`
	Execution   *executionInfo   `json:"execution,omitempty"`
	Cases       []caseOutcome    `json:"cases,omitempty"`
	Comparisons []caseComparison `json:"comparisons,omitempty"`
	Benchmark   *benchmarkInfo   `json:"benchmark,omitempty"`
}

type quantizationInfo struct {
	Mode          string   `json:"mode"`
	Algorithm     string   `json:"algorithm"`
	Bits          int      `json:"bits,omitempty"`
	BlockSize     int      `json:"block_size,omitempty"`
	Symmetric     bool     `json:"symmetric,omitempty"`
	NodesExcluded []string `json:"nodes_excluded"`
	SourceDecoder fileHash `json:"source_decoder"`
	Candidate     fileHash `json:"candidate_decoder"`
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
	Quantization            quantizationInfo            `json:"quantization"`
	FrozenCanonicalTokens   []int                       `json:"frozen_canonical_tokens"`
	Fixtures                []fixtureSpec               `json:"fixtures"`
	Baseline                map[string]*providerOutcome `json:"baseline"`
	Candidate               map[string]*providerOutcome `json:"candidate"`
	Adopted                 bool                        `json:"adopted"`
	AdoptionStatus          string                      `json:"adoption_status"`
	Limitations             []string                    `json:"limitations"`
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
}

func main() {
	baselineDir := flag.String("baseline-dir", envOr("RAVEN_VLM_MODEL_DIR", "models/vlm/qwen3-vl-4b-onnx"), "published FP16 Qwen3-VL-4B artifact directory")
	candidateDir := flag.String("candidate-dir", "", "temporary Phase 36 evaluation model directory")
	variant := flag.String("variant", "", "candidate quantization variant (int8-qdq)")
	ortLib := flag.String("ort-lib", envOr("RAVEN_ORT_LIB_PATH", ""), "ONNX Runtime DLL/so (must expose CUDAExecutionProvider)")
	outPath := flag.String("out", "", "output report JSON path")
	repeat := flag.Int("repeat", 3, "canonical benchmark repeat count per provider (>= 1)")
	flag.Parse()
	if *candidateDir == "" || *outPath == "" || *variant == "" {
		fatal("-candidate-dir, -variant and -out are required")
	}
	if *variant != "int8-qdq" {
		fatal("-variant must be int8-qdq")
	}
	if *repeat < 1 {
		fatal("repeat must be >= 1")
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
	baseManifestPath := filepath.Join(baseAbs, "manifest.json")
	baseManifestRaw, err := os.ReadFile(baseManifestPath)
	if err != nil {
		fatal("read baseline manifest: %v", err)
	}
	baseManifestSHA := sha256Hex(baseManifestRaw)
	if baseManifestSHA != sourceManifestSHA256 {
		fatal("baseline manifest sha256=%s want Phase 35 manifest %s", baseManifestSHA, sourceManifestSHA256)
	}
	candManifestPath := filepath.Join(candAbs, "manifest.json")
	candManifestRaw, err := os.ReadFile(candManifestPath)
	if err != nil {
		fatal("read candidate manifest: %v", err)
	}
	candManifestSHA := sha256Hex(candManifestRaw)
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
	if err := verifyEvalFile(evalRec, candidateGraph, qrec.OutputModel.SHA256, qrec.OutputModel.Bytes); err != nil {
		fatal("candidate decoder graph provenance: %v", err)
	}
	if err := verifyEvalFile(evalRec, candidateData, qrec.OutputModel.DataSHA256, qrec.OutputModel.DataBytes); err != nil {
		fatal("candidate decoder data provenance: %v", err)
	}
	if qrec.SourceDecoder.SHA256 != "fbeaa4a7fa493fea9c58c89c814fa1c07345288b3541726da43864d1905f636e" ||
		qrec.SourceDecoder.DataSHA256 != "40b4528e8b106332adb14aa0602715e2eabea3991785852a78decee58ba89cf7" {
		fatal("quantization record source decoder hashes do not match published FP16 decoder")
	}
	if qrec.Mode != "int8-qdq-weight-only" {
		fatal("unexpected quantization mode %q", qrec.Mode)
	}
	if *variant != "int8-qdq" {
		fatal("variant %q disagrees with quantization mode %q", *variant, qrec.Mode)
	}

	fixtures, err := buildFixtures()
	if err != nil {
		fatal("build fixtures: %v", err)
	}

	baseCPU, err := runProvider(runSpec{
		Label: "baseline_cpu", Role: "baseline", Provider: "cpu", ModelDir: baseAbs, ORTLib: *ortLib,
		Variant: "fp16", Policy: vlm.ExecutionCPUOnly, ExpectedManifestSHA: baseManifestSHA,
	}, fixtures, *repeat)
	if err != nil {
		fatal("baseline CPU run: %v", err)
	}
	debug.FreeOSMemory()
	baseCUDA, err := runProvider(runSpec{
		Label: "baseline_cuda", Role: "baseline", Provider: "cuda", ModelDir: baseAbs, ORTLib: *ortLib,
		Variant: "fp16", Policy: vlm.ExecutionRequireGPU, ExpectedManifestSHA: baseManifestSHA,
	}, fixtures, *repeat)
	if err != nil {
		fatal("baseline CUDA run: %v", err)
	}
	debug.FreeOSMemory()
	candCPU, err := runProvider(runSpec{
		Label: "candidate_cpu", Role: "candidate", Provider: "cpu", ModelDir: candAbs, ORTLib: *ortLib,
		Variant: *variant, Policy: vlm.ExecutionCPUOnly, ExpectedManifestSHA: candManifestSHA,
		AllowFailure: true,
	}, fixtures, *repeat)
	if err != nil {
		fatal("candidate CPU harness error: %v", err)
	}
	debug.FreeOSMemory()
	candCUDA, err := runProvider(runSpec{
		Label: "candidate_cuda", Role: "candidate", Provider: "cuda", ModelDir: candAbs, ORTLib: *ortLib,
		Variant: *variant, Policy: vlm.ExecutionRequireGPU, ExpectedManifestSHA: candManifestSHA,
		AllowFailure: true,
	}, fixtures, *repeat)
	if err != nil {
		fatal("candidate CUDA harness error: %v", err)
	}

	// Baseline canonical must match the frozen Phase 34/35 tokens.
	frozen := []int{1986, 2168, 7952}
	for provider, out := range map[string]*providerOutcome{"cpu": baseCPU, "cuda": baseCUDA} {
		if out.Status != "passed" || len(out.Cases) == 0 {
			fatal("baseline %s did not pass", provider)
		}
		if !equalInts(out.Cases[0].Tokens, frozen) {
			fatal("baseline %s canonical tokens=%v want frozen %v", provider, out.Cases[0].Tokens, frozen)
		}
	}
	annotateComparisons(baseCPU, candCPU, frozen)
	annotateComparisons(baseCUDA, candCUDA, frozen)

	qinfo := quantizationInfo{
		Mode:          qrec.Mode,
		Algorithm:     qrec.Algorithm,
		NodesExcluded: append([]string(nil), qrec.NodesExcluded...),
		SourceDecoder: fileHash{
			SHA256: qrec.SourceDecoder.SHA256, Bytes: qrec.SourceDecoder.Bytes,
			DataSHA256: qrec.SourceDecoder.DataSHA256, DataBytes: qrec.SourceDecoder.DataBytes,
		},
		Candidate: fileHash{
			SHA256: qrec.OutputModel.SHA256, Bytes: qrec.OutputModel.Bytes,
			DataSHA256: qrec.OutputModel.DataSHA256, DataBytes: qrec.OutputModel.DataBytes,
		},
	}
	if qrec.Mode == "int8-qdq-weight-only" {
		qinfo.Bits = qrec.Bits
		qinfo.Symmetric = qrec.Symmetric
	}

	rep := report{
		Schema:                  reportSchema,
		ReportType:              reportType,
		GeneratedAt:             time.Now().UTC().Format(time.RFC3339),
		Method:                  method,
		SourceManifestSHA256:    baseManifestSHA,
		SourceManifestBytes:     int64(len(baseManifestRaw)),
		ModelFamily:             modelFamily,
		ModelRevision:           modelRevision,
		WeightsSHA256:           weightsSHA256,
		GraphContractVersion:    graphContract,
		ThresholdVersion:        thresholdVersion,
		CandidateVariant:        *variant,
		CandidateManifestSHA256: candManifestSHA,
		CandidateManifestBytes:  int64(len(candManifestRaw)),
		CandidateEvaluationOnly: true,
		CandidatePublished:      false,
		Quantization:            qinfo,
		FrozenCanonicalTokens:   frozen,
		Fixtures:                fixtures,
		Baseline:                map[string]*providerOutcome{"cpu": baseCPU, "cuda": baseCUDA},
		Candidate:               map[string]*providerOutcome{"cpu": candCPU, "cuda": candCUDA},
		Adopted:                 false,
		AdoptionStatus:          "not_published_evaluation_only",
		Limitations: []string{
			"The candidate decoder is a temporary Phase 40 static QDQ weight-only INT8 evaluation artifact outside the repository and was not published into the 4B model artifact or manifest; adopted=false and adoption_status is evaluation-only.",
			"Baseline is the published Phase 35 FP16 manifest-bound model (manifest SHA 5d71b019...); the candidate reuses FP16 vision/embed graphs and replaces 252 constant MatMul weights with per-output-channel symmetric INT8 DequantizeLinear nodes (lm_head MatMul_03783 excluded, activations FP16, no calibration/QAT or signed quantization accuracy gate).",
			"Token parity covers one canonical 64x96 fixture (3-step frozen tokens) plus four deterministic synthetic 64x96 fixtures (4 generated tokens each, greedy); this is a sensitivity probe, not a task-quality or full-model accuracy benchmark.",
			"Timing is a cold-session single-image benchmark on one Windows x64 RTX 4070 Ti host with manifest hash verification enabled; it does not measure long-context prefill, multi-image, concurrency, throughput, or peak VRAM.",
			"Python ORT in the project environment has CPU-only execution providers; CUDA validation is performed exclusively by this Go runtime run with the external GPU ORT DLL, and this report records strict-CUDA-EP execution of the static QDQ graph rather than the rejected Phase 36 dynamic QOperator INT8 graph.",
			"Candidate CPU/CUDA failures are recorded as load_failed/run_failed outcomes rather than silently falling back between providers; strict EP fallback remains disabled and no CUDA Graph capture, concurrency, or peak-VRAM claim is made.",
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
	fmt.Printf("OK schema=%s report_sha256=%s variant=%s candidate_manifest_sha256=%s\n",
		reportSchema, sha256Hex(raw), *variant, candManifestSHA)
	for _, label := range []string{"baseline.cpu", "baseline.cuda", "candidate.cpu", "candidate.cuda"} {
		out := map[string]*providerOutcome{
			"baseline.cpu": baseCPU, "baseline.cuda": baseCUDA,
			"candidate.cpu": candCPU, "candidate.cuda": candCUDA,
		}[label]
		fmt.Printf("%-15s status=%s error=%q", label, out.Status, out.Error)
		if out.Execution != nil {
			fmt.Printf(" variant=%s provider=%s strict_ep=%v init_s=%.3f", out.Execution.Variant, out.Execution.Provider, out.Execution.StrictEP, out.Execution.SessionInitSeconds)
		}
		if len(out.Comparisons) > 0 {
			exact := 0
			for _, c := range out.Comparisons {
				if c.ExactMatch {
					exact++
				}
			}
			fmt.Printf(" cases_exact=%d/%d", exact, len(out.Comparisons))
		}
		if out.Benchmark != nil {
			fmt.Printf(" median_wall_s=%.6f", out.Benchmark.MedianWallSeconds)
		}
		fmt.Println()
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

func runProvider(spec runSpec, fixtures []fixtureSpec, repeat int) (*providerOutcome, error) {
	out := &providerOutcome{
		Provider: spec.Provider,
		Policy:   policyString(spec.Policy),
	}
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
		Policy:               policyString(info.Policy),
		Provider:             info.Provider,
		ORTReportedVersion:   info.ORTReportedVersion,
		CUDAInitialized:      info.CUDAInitialized,
		StrictEP:             info.StrictEP,
		VisionProvider:       info.VisionProvider,
		EmbedProvider:        info.EmbedProvider,
		DecoderProvider:      info.DecoderProvider,
		Variant:              info.Variant,
		ActivationDType:      info.ActivationDType,
		GraphContractVersion: info.GraphContractVersion,
		ModelArtifactID:      info.ModelArtifactID,
		SessionInitSeconds:   round6(loadSeconds),
		HashVerifyEnabled:    true,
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

	ctx := context.Background()
	cases := make([]caseOutcome, 0, len(fixtures))
	for _, fx := range fixtures {
		req := qwen3vl.ChatRequest{
			UserPrompt: fx.Prompt,
			Generation: vlm.Request{MaxNewTokens: fx.MaxNew, Temperature: 0},
		}
		start := time.Now()
		res, err := eng.Chat(ctx, fx.img, req)
		wall := time.Since(start).Seconds()
		if err != nil {
			if spec.AllowFailure {
				out.Status = "run_failed"
				out.Error = sanitizeError(err, spec.ModelDir)
				out.Cases = cases
				return out, nil
			}
			return nil, fmt.Errorf("%s case %q: %w", spec.Label, fx.Name, err)
		}
		c := caseOutcome{
			Name:              fx.Name,
			MaxNewTokens:      fx.MaxNew,
			Tokens:            append([]int(nil), res.TokenIDs...),
			PromptTokens:      res.Usage.PromptTokens,
			ImageTokens:       res.Usage.ImageTokens,
			GeneratedTokens:   res.Usage.GeneratedTokens,
			PrefillChunks:     res.Usage.PrefillChunks,
			FinishReason:      string(res.FinishReason),
			PrefillDurationMS: round6(durationMS(res.Usage.PrefillDuration)),
			DecodeDurationMS:  round6(durationMS(res.Usage.DecodeDuration)),
			WallSeconds:       round6(wall),
		}
		if fx.Name == canonicalName {
			if len(fx.Frozen) > 0 && spec.Role == "baseline" && !equalInts(c.Tokens, fx.Frozen) {
				return nil, fmt.Errorf("%s canonical tokens=%v want frozen %v", spec.Label, c.Tokens, fx.Frozen)
			}
			if c.PromptTokens != 86 || c.ImageTokens != 70 || c.GeneratedTokens != 3 ||
				c.PrefillChunks != 1 || c.FinishReason != "max_new_tokens" ||
				c.PrefillDurationMS <= 0 || c.DecodeDurationMS <= 0 || c.WallSeconds <= 0 {
				if spec.AllowFailure {
					out.Status = "run_failed"
					out.Error = fmt.Sprintf("canonical usage contract mismatch: %+v", c)
					out.Cases = cases
					return out, nil
				}
				return nil, fmt.Errorf("%s canonical usage contract mismatch: %+v", spec.Label, c)
			}
		}
		cases = append(cases, c)
	}
	out.Cases = cases
	out.Status = "passed"

	// Warm canonical benchmark within the same session.
	canon := fixtures[0]
	req := qwen3vl.ChatRequest{
		UserPrompt: canon.Prompt,
		Generation: vlm.Request{MaxNewTokens: canon.MaxNew, Temperature: 0},
	}
	runs := make([]benchRun, 0, repeat)
	for i := 0; i < repeat; i++ {
		start := time.Now()
		r, err := eng.Chat(ctx, canon.img, req)
		wall := time.Since(start).Seconds()
		if err != nil {
			if spec.AllowFailure {
				out.Status = "run_failed"
				out.Error = sanitizeError(err, spec.ModelDir)
				return out, nil
			}
			return nil, fmt.Errorf("%s benchmark run %d: %w", spec.Label, i, err)
		}
		if !equalInts(r.TokenIDs, cases[0].Tokens) {
			if spec.AllowFailure {
				out.Status = "run_failed"
				out.Error = fmt.Sprintf("benchmark run %d tokens=%v want %v", i, r.TokenIDs, cases[0].Tokens)
				return out, nil
			}
			return nil, fmt.Errorf("%s benchmark run %d tokens=%v want %v", spec.Label, i, r.TokenIDs, cases[0].Tokens)
		}
		br := benchRun{
			Tokens:            append([]int(nil), r.TokenIDs...),
			WallSeconds:       round6(wall),
			PrefillDurationMS: round6(durationMS(r.Usage.PrefillDuration)),
			DecodeDurationMS:  round6(durationMS(r.Usage.DecodeDuration)),
		}
		if br.WallSeconds <= 0 || br.PrefillDurationMS <= 0 || br.DecodeDurationMS <= 0 {
			if spec.AllowFailure {
				out.Status = "run_failed"
				out.Error = fmt.Sprintf("benchmark run %d non-positive timing: %+v", i, br)
				return out, nil
			}
			return nil, fmt.Errorf("%s benchmark run %d non-positive timing: %+v", spec.Label, i, br)
		}
		runs = append(runs, br)
	}
	out.Benchmark = &benchmarkInfo{
		Repeat:                  repeat,
		Runs:                    runs,
		MedianWallSeconds:       round6(medianRuns(runs, func(r benchRun) float64 { return r.WallSeconds })),
		MedianPrefillDurationMS: round6(medianRuns(runs, func(r benchRun) float64 { return r.PrefillDurationMS })),
		MedianDecodeDurationMS:  round6(medianRuns(runs, func(r benchRun) float64 { return r.DecodeDurationMS })),
	}
	return out, nil
}

func annotateComparisons(base, cand *providerOutcome, frozen []int) {
	if cand == nil || base == nil || len(base.Cases) == 0 || len(cand.Cases) == 0 {
		return
	}
	baseByName := make(map[string]caseOutcome, len(base.Cases))
	for _, c := range base.Cases {
		baseByName[c.Name] = c
	}
	for _, cc := range cand.Cases {
		bc, ok := baseByName[cc.Name]
		if !ok {
			continue
		}
		cmp := caseComparison{
			Name:                cc.Name,
			MaxNewTokens:        cc.MaxNewTokens,
			BaselineTokens:      append([]int(nil), bc.Tokens...),
			CandidateTokens:     append([]int(nil), cc.Tokens...),
			ExactMatch:          equalInts(bc.Tokens, cc.Tokens),
			FirstMismatchIndex:  firstMismatch(bc.Tokens, cc.Tokens),
			MatchedPrefixTokens: matchedPrefix(bc.Tokens, cc.Tokens),
		}
		if cc.Name == canonicalName {
			m := equalInts(cc.Tokens, frozen)
			cmp.MatchesFrozenTokens = &m
		}
		cand.Comparisons = append(cand.Comparisons, cmp)
	}
}

func buildFixtures() ([]fixtureSpec, error) {
	canon, rawSHA, pngSHA, err := loadCanonicalFixture()
	if err != nil {
		return nil, err
	}
	if pngSHA != canonicalPNGSHA256 || rawSHA != canonicalRawSHA256 {
		return nil, fmt.Errorf("canonical fixture sha mismatch raw=%s png=%s", rawSHA, pngSHA)
	}
	fixtures := []fixtureSpec{
		{
			Name: canonicalName, Kind: "embedded_phase34_fixture", Seed: 20261234,
			Width: 96, Height: 64, Prompt: "What is in this image?", MaxNew: 3,
			RawRGBSHA: rawSHA, PNGSHA: pngSHA, Frozen: []int{1986, 2168, 7952}, img: canon,
		},
	}
	generated := []struct {
		name, kind, prompt string
		seed               int
	}{
		{"noise_96x64_seed20261235", "noise", "Describe this image in one word.", 20261235},
		{"stripes_96x64_seed20261236", "stripes", "What colors do you see?", 20261236},
		{"blocks_96x64_seed20261237", "blocks", "Count the colored blocks.", 20261237},
		{"gradient_96x64_seed20261238", "gradient", "Is this image bright or dark?", 20261238},
	}
	for _, g := range generated {
		img := makeProcedural(g.kind, g.seed, 96, 64)
		pngBytes, err := encodePNG(img)
		if err != nil {
			return nil, err
		}
		raw := rawRGB(img)
		fixtures = append(fixtures, fixtureSpec{
			Name: g.name, Kind: g.kind, Seed: g.seed,
			Width: img.Bounds().Dx(), Height: img.Bounds().Dy(),
			Prompt: g.prompt, MaxNew: 4,
			RawRGBSHA: sha256Hex(raw), PNGSHA: sha256Hex(pngBytes), img: img,
		})
	}
	return fixtures, nil
}

func loadCanonicalFixture() (image.Image, string, string, error) {
	img, err := png.Decode(bytes.NewReader(canonicalPNG))
	if err != nil {
		return nil, "", "", fmt.Errorf("decode canonical png: %w", err)
	}
	b := img.Bounds()
	if b.Dx() != 96 || b.Dy() != 64 {
		return nil, "", "", fmt.Errorf("canonical size=%dx%d want 96x64", b.Dx(), b.Dy())
	}
	raw := rawRGB(img)
	rgba := image.NewRGBA(image.Rect(0, 0, 96, 64))
	for i := 0; i < 96*64; i++ {
		rgba.Pix[i*4+0] = raw[i*3+0]
		rgba.Pix[i*4+1] = raw[i*3+1]
		rgba.Pix[i*4+2] = raw[i*3+2]
		rgba.Pix[i*4+3] = 255
	}
	return rgba, sha256Hex(raw), sha256Hex(canonicalPNG), nil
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

func encodePNG(img image.Image) ([]byte, error) {
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

func mix64(x uint64) uint64 {
	x += 0x9e3779b97f4a7c15
	x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9
	x = (x ^ (x >> 27)) * 0x94d049bb133111eb
	return x ^ (x >> 31)
}

func makeProcedural(kind string, seed, w, h int) *image.RGBA {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	palette := [][3]byte{
		{220, 40, 40}, {40, 180, 70}, {40, 90, 220}, {235, 200, 40},
		{200, 60, 200}, {40, 200, 210}, {240, 240, 240}, {25, 25, 25},
	}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			var r, g, b byte
			switch kind {
			case "noise":
				base := uint64(seed)*0x100000001b3 ^ uint64(x)*0x9e3779b97f4a7c15 ^ uint64(y)*0xbf58476d1ce4e5b9
				r = byte(mix64(base+1) >> 56)
				g = byte(mix64(base+2) >> 56)
				b = byte(mix64(base+3) >> 56)
			case "stripes":
				idx := (x/8 + seed) % len(palette)
				c := palette[idx]
				r, g, b = c[0], c[1], c[2]
				if (y/16)%2 == 1 {
					r, g, b = byte(255-int(r))/2+byte(r)/2, byte(255-int(g))/2+byte(g)/2, byte(255-int(b))/2+byte(b)/2
				}
			case "blocks":
				idx := ((x/16)*3 + (y/16)*5 + seed) % len(palette)
				c := palette[idx]
				r, g, b = c[0], c[1], c[2]
			case "gradient":
				r = byte(x * 255 / max(1, w-1))
				g = byte(y * 255 / max(1, h-1))
				b = byte(((x + y) * 255) / max(1, w+h-2))
			default:
				r, g, b = 127, 127, 127
			}
			i := img.PixOffset(x, y)
			img.Pix[i+0] = r
			img.Pix[i+1] = g
			img.Pix[i+2] = b
			img.Pix[i+3] = 255
		}
	}
	return img
}

func max(a, b int) int {
	if a > b {
		return a
	}
	return b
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

func medianRuns(runs []benchRun, pick func(benchRun) float64) float64 {
	vals := make([]float64, len(runs))
	for i, r := range runs {
		vals[i] = pick(r)
	}
	sort.Float64s(vals)
	n := len(vals)
	if n%2 == 1 {
		return vals[n/2]
	}
	return (vals[n/2-1] + vals[n/2]) / 2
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
	fmt.Fprintf(os.Stderr, "qwen3vl4bquantrun: "+format+"\n", args...)
	os.Exit(1)
}
