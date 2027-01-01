// Command wevisone2blongctx produces the Phase 49 WeVisOne-VL-2B
// contract-v4 long-context coverage report: repeat-1000/2000/2500 chunk sweeps
// and exact 8190-token prompts across chunks 256/512/1024, each paired with a
// fresh published contract-v3 baseline.
package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"image"
	_ "image/png"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/DavidSche/raven-onnxruntime/vision/vlm"
	"github.com/DavidSche/raven-onnxruntime/vision/vlm/imageproc"
	"github.com/DavidSche/raven-onnxruntime/vision/vlm/tokenizer"
	"github.com/DavidSche/raven-onnxruntime/vision/wevisone"
)

const (
	schema       = "m49-wevisone-2b-v4-longctx-report-v1"
	reportType   = "vlm_m49_wevisone_2b_v4_long_context_coverage"
	runnerPrefix = "wevisone2blongctx:"

	longPrefix          = "benchmark context token "
	longSuffix          = "What is in this image?"
	exactPromptSuffix   = "What is in this image? Please answer briefly."
	exactPromptRepeat   = 2713
	exactPromptCount    = 8190
	promptBaseTokens    = 47
	promptStepTokens    = 3
	expectedImageTokens = 20
	imageTokenID        = 151655
	maxNewTokens        = 2
	maxTextLen          = 8192
	childTimeout        = 10 * time.Minute
	gpuIntervalMS       = 100
	systemPrompt        = "You are a helpful assistant."

	publishedManifestSHA   = "671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188"
	publishedManifestBytes = 19618
	publishedActiveVariant = "fp32"
	publishedDecoderSHA    = "bfae902a1697816119d5b47e5d264bf8f9dc9be14399159687bfe08e7561fa26"
	publishedDecoderBytes  = 540302
	publishedDataSHA       = "8f72a72ade75fee898d4c99305aff1aebcfe886277ca72befc709ce2f1935282"
	publishedDataBytes     = 3443949568

	candidateManifestSHA   = "1133cac0478182cc6d1d51f3b58f0a76a04030caa9a51f5f68a13d162ae10cd2"
	candidateManifestBytes = 19185
	candidateActiveVariant = "fp16"
	candidateDecoderSHA    = "80ab094c3373bbfa0e563f941d38219282443e111dd759c9dac614c529e5d21a"
	candidateDecoderBytes  = 540786

	conversionRecordSHA   = "4f743db3cb8a74db6d602e0ba8c9f5174352c762068a4acc0023e5ce808792b6"
	conversionRecordBytes = 4638
	conversionSchema      = "m47-dynamic-kv-graph-conversion-v1"

	fixtureSHA          = "c5d4fa12c6cbdd8d6b005c2d1cce889ff589decfe3979760a34de2c5106beb3e"
	chunkCliffFactor    = 3.0
	coordTokenMinID     = 151669
	coordTokenMaxID     = 152669
	coordTokenMaxDelta  = 2
	modelFamilyExpected = "wevisone-vl"
	modelRevisionExpect = "tencent/WeVisOne-VL-2B@fcf8c8ca7fa481b514005ef591c8b72bed39618a"
	weightsSHA256Expect = "5a843ab41b29946a712608a8f27e04149c5923d979d93973dac14ca4565f5f9e"
	thresholdVersion    = "m4-fp16-thresholds-v2"
)

var (
	standardChunks = []int{256, 512, 1024}
	repeatMatrix   = []int{1000, 2000, 2500}
	roleOrder      = []string{"baseline_v3", "candidate_v4"}
)

type fileHash struct {
	SHA256 string `json:"sha256"`
	Bytes  int64  `json:"bytes"`
}

type modelArtifact struct {
	ModelDir             string   `json:"model_dir"`
	Manifest             fileHash `json:"manifest"`
	ActiveVariant        string   `json:"active_variant"`
	Variant              string   `json:"variant"`
	DecoderRel           string   `json:"decoder_rel"`
	Decoder              fileHash `json:"decoder"`
	DecoderDataRel       string   `json:"decoder_data_rel"`
	DecoderData          fileHash `json:"decoder_data"`
	GraphContractVersion int      `json:"graph_contract_version"`
	ManifestUnchanged    bool     `json:"manifest_unchanged"`
	DecoderUnchanged     bool     `json:"decoder_unchanged"`
	DataUnchanged        bool     `json:"data_unchanged"`
}

type conversionRecord struct {
	Schema                  string `json:"schema"`
	Variant                 string `json:"variant"`
	GraphContractVersionIn  int    `json:"graph_contract_version_in"`
	GraphContractVersionOut int    `json:"graph_contract_version_out"`
	SourceManifestSHA256    string `json:"source_manifest_sha256"`
	SourceManifestBytes     int64  `json:"source_manifest_bytes"`
	OutputManifestSHA256    string `json:"output_manifest_sha256"`
	OutputManifestBytes     int64  `json:"output_manifest_bytes"`
	SourceDecoderSHA256     string `json:"source_decoder_sha256"`
	SourceDecoderBytes      int64  `json:"source_decoder_bytes"`
	OutputDecoderSHA256     string `json:"output_decoder_sha256"`
	OutputDecoderBytes      int64  `json:"output_decoder_bytes"`
	DecoderDataRel          string `json:"decoder_data_rel"`
	DecoderDataSHA256       string `json:"decoder_data_sha256"`
	DecoderDataBytes        int64  `json:"decoder_data_bytes"`
	OutputScatterNDNodes    int    `json:"output_scatternd_nodes"`
	OutputDynamicKVNodes    int    `json:"output_dynamic_kv_concat_nodes"`
	ConcatAxis              int    `json:"concat_axis"`
	PublishedArtifactModify bool   `json:"published_artifact_modified"`
	Transformation          string `json:"transformation"`
}

type conversionEvidence struct {
	RecordSHA256            string `json:"record_sha256"`
	RecordBytes             int64  `json:"record_bytes"`
	Schema                  string `json:"schema"`
	Variant                 string `json:"variant"`
	GraphContractVersionIn  int    `json:"graph_contract_version_in"`
	GraphContractVersionOut int    `json:"graph_contract_version_out"`
	SourceManifestSHA256    string `json:"source_manifest_sha256"`
	SourceManifestBytes     int64  `json:"source_manifest_bytes"`
	OutputManifestSHA256    string `json:"output_manifest_sha256"`
	OutputManifestBytes     int64  `json:"output_manifest_bytes"`
	SourceDecoderSHA256     string `json:"source_decoder_sha256"`
	SourceDecoderBytes      int64  `json:"source_decoder_bytes"`
	OutputDecoderSHA256     string `json:"output_decoder_sha256"`
	OutputDecoderBytes      int64  `json:"output_decoder_bytes"`
	DecoderDataRel          string `json:"decoder_data_rel"`
	DecoderDataSHA256       string `json:"decoder_data_sha256"`
	DecoderDataBytes        int64  `json:"decoder_data_bytes"`
	OutputScatterNDNodes    int    `json:"output_scatternd_nodes"`
	OutputDynamicKVNodes    int    `json:"output_dynamic_kv_concat_nodes"`
	ConcatAxis              int    `json:"concat_axis"`
	Transformation          string `json:"transformation"`
	PublishedArtifactModify bool   `json:"published_artifact_modified"`
	SourceBindingsMatch     bool   `json:"source_bindings_match"`
	CandidateBindingsMatch  bool   `json:"candidate_bindings_match"`
}

type gpuMemorySample struct {
	Sampler       string `json:"sampler"`
	IntervalMS    int    `json:"interval_ms"`
	Samples       int    `json:"samples"`
	IdleBeforeMiB int    `json:"idle_before_mib"`
	PeakMiB       int    `json:"peak_mib"`
	PostMiB       int    `json:"post_mib"`
	SamplerError  string `json:"sampler_error"`
}

type childResult struct {
	Success              bool    `json:"success"`
	Error                string  `json:"error"`
	CaseID               string  `json:"case_id"`
	Role                 string  `json:"role"`
	PromptKind           string  `json:"prompt_kind"`
	Repeat               int     `json:"repeat"`
	TargetPromptTokens   int     `json:"target_prompt_tokens"`
	ChunkTokens          int     `json:"prefill_chunk_tokens"`
	MaxNewTokens         int     `json:"max_new_tokens"`
	GraphContractVersion int     `json:"graph_contract_version"`
	Provider             string  `json:"provider"`
	StrictEP             bool    `json:"strict_ep"`
	CUDAInitialized      bool    `json:"cuda_initialized"`
	FallbackReason       string  `json:"fallback_reason"`
	Variant              string  `json:"variant"`
	ActivationDType      string  `json:"activation_dtype"`
	HashVerifyEnabled    bool    `json:"hash_verify_enabled"`
	EngineInitMS         float64 `json:"engine_init_ms"`
	PromptTokens         int     `json:"prompt_tokens"`
	ImageTokens          int     `json:"image_tokens"`
	TextPromptTokens     int     `json:"text_prompt_tokens"`
	GeneratedTokens      int     `json:"generated_tokens"`
	PrefillChunks        int     `json:"prefill_chunks"`
	FinishReason         string  `json:"finish_reason"`
	Tokens               []int   `json:"tokens"`
	TokensSHA256         string  `json:"tokens_sha256"`
	PrefillMS            float64 `json:"prefill_ms"`
	DecodeMS             float64 `json:"decode_ms"`
	TotalMS              float64 `json:"total_ms"`
}

type caseResult struct {
	ID                   string          `json:"id"`
	Group                string          `json:"group"`
	Role                 string          `json:"role"`
	PromptKind           string          `json:"prompt_kind"`
	Repeat               int             `json:"repeat"`
	TargetPromptTokens   int             `json:"target_prompt_tokens"`
	ChunkTokens          int             `json:"prefill_chunk_tokens"`
	ExpectedChunks       int             `json:"expected_prefill_chunks"`
	MaxNewTokens         int             `json:"max_new_tokens"`
	GraphContractVersion int             `json:"graph_contract_version"`
	Provider             string          `json:"provider"`
	StrictEP             bool            `json:"strict_ep"`
	CUDAInitialized      bool            `json:"cuda_initialized"`
	FallbackReason       string          `json:"fallback_reason"`
	Variant              string          `json:"variant"`
	ActivationDType      string          `json:"activation_dtype"`
	HashVerifyEnabled    bool            `json:"hash_verify_enabled"`
	EngineInitMS         float64         `json:"engine_init_ms"`
	PromptTokens         int             `json:"prompt_tokens"`
	ImageTokens          int             `json:"image_tokens"`
	TextPromptTokens     int             `json:"text_prompt_tokens"`
	GeneratedTokens      int             `json:"generated_tokens"`
	PrefillChunks        int             `json:"prefill_chunks"`
	FinishReason         string          `json:"finish_reason"`
	Tokens               []int           `json:"tokens"`
	TokensSHA256         string          `json:"tokens_sha256"`
	PrefillMS            float64         `json:"prefill_ms"`
	DecodeMS             float64         `json:"decode_ms"`
	TotalMS              float64         `json:"total_ms"`
	WallSeconds          float64         `json:"wall_seconds"`
	Completed            bool            `json:"completed"`
	Error                string          `json:"error"`
	GPUMemory            gpuMemorySample `json:"gpu_memory"`
}

type pairedComparison struct {
	PromptKind         string  `json:"prompt_kind"`
	Repeat             int     `json:"repeat"`
	TargetPromptTokens int     `json:"target_prompt_tokens"`
	ChunkTokens        int     `json:"chunk_tokens"`
	BaselineID         string  `json:"baseline_case_id"`
	CandidateID        string  `json:"candidate_case_id"`
	BaselineTotalMS    float64 `json:"baseline_total_ms"`
	CandidateTotalMS   float64 `json:"candidate_total_ms"`
	Speedup            float64 `json:"speedup"`
	TokensClose        bool    `json:"tokens_close"`
	TokensEqual        bool    `json:"tokens_equal"`
	PromptTokensEqual  bool    `json:"prompt_tokens_equal"`
	ImageTokensEqual   bool    `json:"image_tokens_equal"`
	BaselinePeakMiB    int     `json:"baseline_peak_gpu_mib"`
	CandidatePeakMiB   int     `json:"candidate_peak_gpu_mib"`
	CandidateFaster    bool    `json:"candidate_faster"`
}

type chunkPoint struct {
	ChunkTokens int     `json:"chunk_tokens"`
	CaseID      string  `json:"case_id"`
	Completed   bool    `json:"completed"`
	TotalMS     float64 `json:"total_ms"`
	PeakMiB     int     `json:"peak_gpu_mib"`
	Tokens      []int   `json:"tokens"`
}

type chunkSummary struct {
	PromptKind         string       `json:"prompt_kind"`
	Repeat             int          `json:"repeat"`
	TargetPromptTokens int          `json:"target_prompt_tokens"`
	Points             []chunkPoint `json:"points"`
	FastestChunk       int          `json:"fastest_chunk_tokens"`
	FastestTotalMS     float64      `json:"fastest_total_ms"`
	SlowestChunk       int          `json:"slowest_chunk_tokens"`
	SlowestTotalMS     float64      `json:"slowest_total_ms"`
	MaxMinRatio        float64      `json:"max_min_ratio"`
}

type analysis struct {
	Paired           []pairedComparison `json:"paired"`
	ChunkSummariesV4 []chunkSummary     `json:"v4_chunk_summaries"`
	ChunkSummariesV3 []chunkSummary     `json:"v3_chunk_summaries"`
	MaxChunkRatioV4  float64            `json:"v4_max_chunk_ratio"`
	MaxChunkRatioV3  float64            `json:"v3_max_chunk_ratio"`
}

type phaseReference struct {
	Phase47ConversionRecordSHA  string  `json:"phase47_2b_conversion_record_sha256"`
	Phase47OutputDynamicKVNodes int     `json:"phase47_output_dynamic_kv_concat_nodes"`
	Phase47OutputScatterNDNodes int     `json:"phase47_output_scatternd_nodes"`
	ExistingChunkCliffFactor    float64 `json:"existing_chunk_cliff_factor"`
	ProductionDefaultChunkToken int     `json:"production_default_chunk_tokens"`
	ProductionDefaultChanged    bool    `json:"production_default_changed"`
	Phase39ReferenceAvailable   bool    `json:"phase39_2b_longctx_reference_available"`
}

type runConfig struct {
	ModelFamily            string   `json:"model_family"`
	ModelRevision          string   `json:"model_revision"`
	WeightsSHA256          string   `json:"weights_sha256"`
	Variant                string   `json:"variant"`
	Precision              string   `json:"precision"`
	ThresholdVersion       string   `json:"threshold_version"`
	GraphContractBaseline  int      `json:"graph_contract_baseline"`
	GraphContractCandidate int      `json:"graph_contract_candidate"`
	PublishedActiveVariant string   `json:"published_active_variant"`
	CandidateActiveVariant string   `json:"candidate_active_variant"`
	FixtureName            string   `json:"fixture_name"`
	FixtureSHA256          string   `json:"fixture_sha256"`
	PromptPrefix           string   `json:"prompt_prefix"`
	PromptSuffix           string   `json:"prompt_suffix"`
	ExactPromptSuffix      string   `json:"exact_prompt_suffix"`
	ExactPromptRepeat      int      `json:"exact_prompt_repeat"`
	ExactPromptTokens      int      `json:"exact_prompt_tokens"`
	PromptBaseTokens       int      `json:"prompt_base_tokens"`
	PromptStepTokens       int      `json:"prompt_step_tokens"`
	ExpectedImageTokens    int      `json:"expected_image_tokens"`
	RepeatMatrix           []int    `json:"repeat_matrix"`
	ChunkTokens            []int    `json:"chunk_tokens"`
	Roles                  []string `json:"roles"`
	RunsPerCase            int      `json:"runs_per_case"`
	MaxNewTokens           int      `json:"max_new_tokens"`
	MaxTextLen             int      `json:"max_text_len"`
	SystemPrompt           string   `json:"system_prompt"`
	GPUIntervalMS          int      `json:"gpu_sample_interval_ms"`
	CoordTokenMinID        int      `json:"coord_token_min_id"`
	CoordTokenMaxID        int      `json:"coord_token_max_id"`
	CoordTokenMaxDelta     int      `json:"coord_token_max_delta"`
}

type gateCheck struct {
	ID     string `json:"id"`
	Passed bool   `json:"passed"`
	Detail string `json:"detail"`
}

type report struct {
	Schema                    string              `json:"schema"`
	ReportType                string              `json:"report_type"`
	GeneratedAt               string              `json:"generated_at"`
	RunnerPrefix              string              `json:"runner_prefix"`
	Method                    string              `json:"method"`
	Host                      hostInfo            `json:"host"`
	Config                    runConfig           `json:"config"`
	PublishedArtifact         modelArtifact       `json:"published_artifact"`
	CandidateArtifact         modelArtifact       `json:"candidate_artifact"`
	ConversionEvidence        conversionEvidence  `json:"conversion_evidence"`
	RuntimeSources            map[string]fileHash `json:"runtime_sources"`
	Reference                 phaseReference      `json:"reference"`
	Cases                     []caseResult        `json:"cases"`
	Analysis                  analysis            `json:"analysis"`
	GateChecks                []gateCheck         `json:"gate_checks"`
	GateAllPassed             bool                `json:"gate_all_passed"`
	Recommended               bool                `json:"recommended"`
	Adopted                   bool                `json:"adopted"`
	PublishedArtifactModified bool                `json:"published_artifact_modified"`
	ProductionDefaultChanged  bool                `json:"production_default_changed"`
	AdoptionStatus            string              `json:"adoption_status"`
	Limitations               []string            `json:"limitations"`
}

type hostInfo struct {
	OS                string `json:"os"`
	Arch              string `json:"arch"`
	LogicalCPUs       int    `json:"logical_cpus"`
	GoVersion         string `json:"go_version"`
	GPUName           string `json:"gpu_name"`
	GPUTotalMemoryMiB int    `json:"gpu_total_memory_mib"`
	GPUDriverVersion  string `json:"gpu_driver_version"`
}

type casePlan struct {
	ID                 string
	Group              string
	Role               string
	PromptKind         string
	Repeat             int
	TargetPromptTokens int
	ChunkTokens        int
}

func roleLabel(role string) string {
	if role == "baseline_v3" {
		return "baseline_v3"
	}
	return "candidate_v4"
}

func planCases() []casePlan {
	plans := make([]casePlan, 0, 24)
	for _, role := range roleOrder {
		for _, repeat := range repeatMatrix {
			target := promptBaseTokens + promptStepTokens*repeat
			for _, chunk := range standardChunks {
				plans = append(plans, casePlan{
					ID:    fmt.Sprintf("repeat_%d_%s_chunk_%d", repeat, role, chunk),
					Group: fmt.Sprintf("repeat_%d", repeat), Role: role, PromptKind: "repeat",
					Repeat: repeat, TargetPromptTokens: target, ChunkTokens: chunk,
				})
			}
		}
		for _, chunk := range standardChunks {
			plans = append(plans, casePlan{
				ID:    fmt.Sprintf("exact_8190_%s_chunk_%d", role, chunk),
				Group: "exact_8190", Role: role, PromptKind: "exact_8190",
				Repeat: exactPromptRepeat, TargetPromptTokens: exactPromptCount, ChunkTokens: chunk,
			})
		}
	}
	return plans
}

func buildUserPrompt(kind string, repeat int) string {
	if kind == "exact_8190" {
		return strings.Repeat(longPrefix, exactPromptRepeat) + exactPromptSuffix
	}
	return strings.Repeat(longPrefix, repeat) + longSuffix
}

func fatal(format string, args ...any) {
	fmt.Fprintf(os.Stderr, runnerPrefix+" "+format+"\n", args...)
	os.Exit(1)
}

func sha256HexBytes(b []byte) string {
	s := sha256.Sum256(b)
	return hex.EncodeToString(s[:])
}

func sha256File(path string) (fileHash, error) {
	f, err := os.Open(path)
	if err != nil {
		return fileHash{}, err
	}
	defer func() { _ = f.Close() }()
	h := sha256.New()
	n, err := io.Copy(h, f)
	if err != nil {
		return fileHash{}, err
	}
	return fileHash{SHA256: hex.EncodeToString(h.Sum(nil)), Bytes: n}, nil
}

func intsSHA256(ids []int) string {
	if len(ids) == 0 {
		return sha256HexBytes(nil)
	}
	b := make([]byte, len(ids)*4)
	for i, v := range ids {
		binary.LittleEndian.PutUint32(b[i*4:], uint32(int32(v)))
	}
	return sha256HexBytes(b)
}

func readJSONStrict(path string, dst any) error {
	b, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	dec := json.NewDecoder(bytes.NewReader(b))
	dec.DisallowUnknownFields()
	if err := dec.Decode(dst); err != nil {
		return err
	}
	if err := dec.Decode(&struct{}{}); !errors.Is(err, io.EOF) {
		return fmt.Errorf("trailing JSON after first value")
	}
	return nil
}

func writeJSON(path string, v any) error {
	b, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	b = append(b, '\n')
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	return os.WriteFile(path, b, 0o644)
}

func round3(v float64) float64 {
	return float64(int64(v*1000+0.5)) / 1000.0
}

func round6(v float64) float64 {
	return float64(int64(v*1e6+0.5)) / 1e6
}

func loadImage(path string) (image.Image, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer func() { _ = f.Close() }()
	img, _, err := image.Decode(f)
	return img, err
}

func manifestSummaryOf(modelDir string) (fileHash, string, int, string, error) {
	p := filepath.Join(modelDir, "manifest.json")
	h, err := sha256File(p)
	if err != nil {
		return fileHash{}, "", 0, "", err
	}
	var raw map[string]any
	b, err := os.ReadFile(p)
	if err != nil {
		return fileHash{}, "", 0, "", err
	}
	if err := json.Unmarshal(b, &raw); err != nil {
		return fileHash{}, "", 0, "", err
	}
	vlmObj, ok := raw["vlm"].(map[string]any)
	if !ok {
		return fileHash{}, "", 0, "", errors.New("manifest missing vlm object")
	}
	q, _ := vlmObj["quantization"].(map[string]any)
	active, _ := q["active_variant"].(string)
	graphVer, _ := vlmObj["graph_contract_version"].(float64)
	graphs, _ := vlmObj["graphs"].(map[string]any)
	variants, _ := graphs["variants"].(map[string]any)
	variantObj, ok := variants["fp16"].(map[string]any)
	if !ok {
		return fileHash{}, "", 0, "", errors.New("manifest missing fp16 variant")
	}
	decoderRel, _ := variantObj["decoder"].(string)
	return h, active, int(graphVer), filepath.ToSlash(decoderRel), nil
}

func inspectArtifact(modelDir string) (modelArtifact, error) {
	manifest, active, graphVer, decoderRel, err := manifestSummaryOf(modelDir)
	if err != nil {
		return modelArtifact{}, err
	}
	decFh, err := sha256File(filepath.Join(modelDir, filepath.FromSlash(decoderRel)))
	if err != nil {
		return modelArtifact{}, err
	}
	dataRel := decoderRel + ".data"
	dataFh, err := sha256File(filepath.Join(modelDir, filepath.FromSlash(dataRel)))
	if err != nil {
		return modelArtifact{}, err
	}
	return modelArtifact{
		ModelDir: modelDir, Manifest: manifest, ActiveVariant: active, Variant: "fp16",
		DecoderRel: decoderRel, Decoder: decFh, DecoderDataRel: dataRel, DecoderData: dataFh,
		GraphContractVersion: graphVer, ManifestUnchanged: true, DecoderUnchanged: true, DataUnchanged: true,
	}, nil
}

func verifyArtifactUnchanged(a modelArtifact) (modelArtifact, error) {
	manifest, _, _, _, err := manifestSummaryOf(a.ModelDir)
	if err != nil {
		return a, err
	}
	decFh, err := sha256File(filepath.Join(a.ModelDir, filepath.FromSlash(a.DecoderRel)))
	if err != nil {
		return a, err
	}
	dataFh, err := sha256File(filepath.Join(a.ModelDir, filepath.FromSlash(a.DecoderDataRel)))
	if err != nil {
		return a, err
	}
	a.ManifestUnchanged = manifest == a.Manifest
	a.DecoderUnchanged = decFh == a.Decoder
	a.DataUnchanged = dataFh == a.DecoderData
	return a, nil
}

func loadConversionEvidence(path string) (conversionEvidence, error) {
	h, err := sha256File(path)
	if err != nil {
		return conversionEvidence{}, err
	}
	if h.SHA256 != conversionRecordSHA || h.Bytes != conversionRecordBytes {
		return conversionEvidence{}, fmt.Errorf("conversion record sha/bytes=%s/%d want %s/%d", h.SHA256, h.Bytes, conversionRecordSHA, conversionRecordBytes)
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return conversionEvidence{}, err
	}
	var rec conversionRecord
	if err := json.Unmarshal(raw, &rec); err != nil {
		return conversionEvidence{}, fmt.Errorf("parse conversion record: %w", err)
	}
	return conversionEvidence{
		RecordSHA256: h.SHA256, RecordBytes: h.Bytes, Schema: rec.Schema, Variant: rec.Variant,
		GraphContractVersionIn: rec.GraphContractVersionIn, GraphContractVersionOut: rec.GraphContractVersionOut,
		SourceManifestSHA256: rec.SourceManifestSHA256, SourceManifestBytes: rec.SourceManifestBytes,
		OutputManifestSHA256: rec.OutputManifestSHA256, OutputManifestBytes: rec.OutputManifestBytes,
		SourceDecoderSHA256: rec.SourceDecoderSHA256, SourceDecoderBytes: rec.SourceDecoderBytes,
		OutputDecoderSHA256: rec.OutputDecoderSHA256, OutputDecoderBytes: rec.OutputDecoderBytes,
		DecoderDataRel: rec.DecoderDataRel, DecoderDataSHA256: rec.DecoderDataSHA256,
		DecoderDataBytes: rec.DecoderDataBytes, OutputScatterNDNodes: rec.OutputScatterNDNodes,
		OutputDynamicKVNodes: rec.OutputDynamicKVNodes, ConcatAxis: rec.ConcatAxis,
		Transformation: rec.Transformation, PublishedArtifactModify: rec.PublishedArtifactModify,
	}, nil
}

func validateConversionEvidence(ev conversionEvidence, pub, cand modelArtifact) (conversionEvidence, error) {
	ev.SourceBindingsMatch = ev.Schema == conversionSchema && ev.Variant == "fp16" &&
		ev.GraphContractVersionIn == 3 && ev.GraphContractVersionOut == 4 &&
		ev.SourceManifestSHA256 == pub.Manifest.SHA256 && ev.SourceManifestBytes == pub.Manifest.Bytes &&
		ev.SourceDecoderSHA256 == pub.Decoder.SHA256 && ev.SourceDecoderBytes == pub.Decoder.Bytes &&
		ev.DecoderDataSHA256 == pub.DecoderData.SHA256 && ev.DecoderDataBytes == pub.DecoderData.Bytes &&
		!ev.PublishedArtifactModify
	ev.CandidateBindingsMatch = ev.OutputManifestSHA256 == cand.Manifest.SHA256 &&
		ev.OutputManifestBytes == cand.Manifest.Bytes &&
		ev.OutputDecoderSHA256 == cand.Decoder.SHA256 && ev.OutputDecoderBytes == cand.Decoder.Bytes &&
		cand.DecoderData.SHA256 == ev.DecoderDataSHA256 && cand.DecoderData.Bytes == ev.DecoderDataBytes &&
		ev.OutputScatterNDNodes == 0 && ev.OutputDynamicKVNodes == 56 && ev.ConcatAxis == 2
	if !ev.SourceBindingsMatch || !ev.CandidateBindingsMatch {
		return ev, errors.New("conversion record does not bind published and candidate artifacts")
	}
	return ev, nil
}

func newEngine2B(modelDir, ortLib string, chunk int) (*wevisone.Engine, error) {
	cfg := wevisone.DefaultConfig()
	cfg.ModelDir = modelDir
	cfg.OnnxRuntimeLibPath = ortLib
	cfg.Policy = vlm.ExecutionRequireGPU
	cfg.Variant = "fp16"
	cfg.PrefillChunkTokens = chunk
	cfg.MaxTextLen = maxTextLen
	cfg.MaxNewTokens = 64
	return wevisone.NewWeVisOneEngine(cfg)
}

func runChild(flags struct {
	modelDir, ortLib, fixture, caseID, role, promptKind string
	repeat, targetTokens, chunk, maxNew                 int
	outPath                                             string
}) error {
	startInit := time.Now()
	eng, err := newEngine2B(flags.modelDir, flags.ortLib, flags.chunk)
	initMS := float64(time.Since(startInit).Microseconds()) / 1000.0
	res := childResult{
		CaseID: flags.caseID, Role: flags.role, PromptKind: flags.promptKind,
		Repeat: flags.repeat, TargetPromptTokens: flags.targetTokens,
		ChunkTokens: flags.chunk, MaxNewTokens: flags.maxNew, EngineInitMS: round6(initMS),
	}
	if err != nil {
		res.Error = err.Error()
		_ = writeJSON(flags.outPath, res)
		return err
	}
	defer func() { _ = eng.Destroy() }()
	info := eng.ExecutionInfo()
	res.GraphContractVersion = parseGraphContractVersion(info.GraphContractVersion)
	res.Provider = info.Provider
	res.StrictEP = info.StrictEP
	res.CUDAInitialized = info.CUDAInitialized
	res.FallbackReason = info.FallbackReason
	res.Variant = info.Variant
	res.ActivationDType = info.ActivationDType
	res.HashVerifyEnabled = true
	img, err := loadImage(flags.fixture)
	if err != nil {
		res.Error = err.Error()
		_ = writeJSON(flags.outPath, res)
		return err
	}
	userPrompt := buildUserPrompt(flags.promptKind, flags.repeat)
	ctx, cancel := context.WithTimeout(context.Background(), childTimeout)
	defer cancel()
	start := time.Now()
	gen, err := eng.RunPrompt(ctx, img, userPrompt, vlm.Request{MaxNewTokens: flags.maxNew, Temperature: 0})
	res.TotalMS = round6(float64(time.Since(start).Microseconds()) / 1000.0)
	if err != nil {
		res.Error = err.Error()
		_ = writeJSON(flags.outPath, res)
		return err
	}
	res.Success = true
	res.PromptTokens = gen.Usage.PromptTokens
	res.ImageTokens = gen.Usage.ImageTokens
	res.TextPromptTokens = gen.Usage.PromptTokens - gen.Usage.ImageTokens
	res.GeneratedTokens = gen.Usage.GeneratedTokens
	res.PrefillChunks = gen.Usage.PrefillChunks
	res.FinishReason = string(gen.FinishReason)
	res.Tokens = append([]int(nil), gen.TokenIDs...)
	res.TokensSHA256 = intsSHA256(gen.TokenIDs)
	res.PrefillMS = round6(float64(gen.Usage.PrefillDuration.Microseconds()) / 1000.0)
	res.DecodeMS = round6(float64(gen.Usage.DecodeDuration.Microseconds()) / 1000.0)
	return writeJSON(flags.outPath, res)
}

func queryGPUUsedMiB() (int, error) {
	cmd := exec.Command("nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits")
	out, err := cmd.Output()
	if err != nil {
		return 0, err
	}
	lines := strings.Split(strings.TrimSpace(string(out)), "\n")
	if len(lines) == 0 {
		return 0, errors.New("nvidia-smi returned no lines")
	}
	first := strings.TrimSpace(strings.Split(lines[0], ",")[0])
	first = strings.TrimSpace(strings.TrimSuffix(first, "MiB"))
	v, err := strconv.Atoi(first)
	if err != nil {
		return 0, fmt.Errorf("parse nvidia-smi output %q: %w", first, err)
	}
	return v, nil
}

func sampleGPUForCommand(cmd *exec.Cmd) (gpuMemorySample, error) {
	sample := gpuMemorySample{Sampler: "nvidia-smi memory.used", IntervalMS: gpuIntervalMS}
	idle, err := queryGPUUsedMiB()
	if err != nil {
		sample.SamplerError = err.Error()
		return sample, err
	}
	sample.IdleBeforeMiB = idle
	sample.PeakMiB = idle
	if err := cmd.Start(); err != nil {
		return sample, err
	}
	done := make(chan struct{})
	var wg sync.WaitGroup
	var mu sync.Mutex
	var sampleErr string
	wg.Add(1)
	go func() {
		defer wg.Done()
		ticker := time.NewTicker(time.Duration(gpuIntervalMS) * time.Millisecond)
		defer ticker.Stop()
		for {
			select {
			case <-done:
				return
			case <-ticker.C:
				v, qerr := queryGPUUsedMiB()
				if qerr != nil {
					mu.Lock()
					sampleErr = qerr.Error()
					mu.Unlock()
					continue
				}
				mu.Lock()
				sample.Samples++
				if v > sample.PeakMiB {
					sample.PeakMiB = v
				}
				mu.Unlock()
			}
		}
	}()
	waitErr := cmd.Wait()
	close(done)
	wg.Wait()
	if post, err := queryGPUUsedMiB(); err == nil {
		sample.PostMiB = post
		if post > sample.PeakMiB {
			sample.PeakMiB = post
		}
	} else {
		mu.Lock()
		sampleErr = err.Error()
		mu.Unlock()
	}
	mu.Lock()
	sample.SamplerError = sampleErr
	mu.Unlock()
	return sample, waitErr
}

func parseGraphContractVersion(s string) int {
	v, err := strconv.Atoi(strings.TrimSpace(s))
	if err != nil {
		return 0
	}
	return v
}

func collectHostInfo() (hostInfo, error) {
	nameOut, err := exec.Command("nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits").Output()
	if err != nil {
		return hostInfo{}, err
	}
	line := strings.TrimSpace(strings.Split(string(nameOut), "\n")[0])
	parts := strings.Split(line, ",")
	if len(parts) < 3 {
		return hostInfo{}, fmt.Errorf("unexpected nvidia-smi output %q", line)
	}
	totalMiB, err := strconv.Atoi(strings.TrimSpace(parts[1]))
	if err != nil {
		return hostInfo{}, fmt.Errorf("parse GPU total memory %q: %w", parts[1], err)
	}
	return hostInfo{
		OS: runtime.GOOS, Arch: runtime.GOARCH, LogicalCPUs: runtime.NumCPU(), GoVersion: runtime.Version(),
		GPUName: strings.TrimSpace(parts[0]), GPUTotalMemoryMiB: totalMiB, GPUDriverVersion: strings.TrimSpace(parts[2]),
	}, nil
}

func runCaseSubprocess(exe string, plan casePlan, flags struct {
	ortLib, model2B, candidate2B, fixture, workDir string
}) (childResult, gpuMemorySample, error) {
	modelDir := flags.candidate2B
	if plan.Role == "baseline_v3" {
		modelDir = flags.model2B
	}
	outPath := filepath.Join(flags.workDir, plan.ID+".json")
	args := []string{
		"-child",
		"-child-model", modelDir,
		"-child-ort-lib", flags.ortLib,
		"-child-fixture", flags.fixture,
		"-child-case-id", plan.ID,
		"-child-role", plan.Role,
		"-child-prompt-kind", plan.PromptKind,
		"-child-repeat", strconv.Itoa(plan.Repeat),
		"-child-target-tokens", strconv.Itoa(plan.TargetPromptTokens),
		"-child-chunk", strconv.Itoa(plan.ChunkTokens),
		"-child-max-new", strconv.Itoa(maxNewTokens),
		"-child-out", outPath,
	}
	ctx, cancel := context.WithTimeout(context.Background(), childTimeout+time.Minute)
	defer cancel()
	cmd := exec.CommandContext(ctx, exe, args...)
	var childLog bytes.Buffer
	cmd.Stdout = &childLog
	cmd.Stderr = &childLog
	gpu, waitErr := sampleGPUForCommand(cmd)
	var child childResult
	readErr := readJSONStrict(outPath, &child)
	if waitErr != nil {
		if child.Error == "" {
			child.Error = fmt.Sprintf("child process: %v: %s", waitErr, tailString(childLog.String(), 1200))
		}
	}
	if readErr != nil && child.Error == "" {
		child.Error = fmt.Sprintf("read child result: %v: %s", readErr, tailString(childLog.String(), 1200))
	}
	if readErr != nil {
		child.CaseID = plan.ID
		child.Role = plan.Role
		child.PromptKind = plan.PromptKind
		child.Repeat = plan.Repeat
		child.TargetPromptTokens = plan.TargetPromptTokens
		child.ChunkTokens = plan.ChunkTokens
		child.MaxNewTokens = maxNewTokens
	}
	return child, gpu, nil
}

func tailString(s string, max int) string {
	s = strings.TrimSpace(s)
	if len(s) <= max {
		return s
	}
	return s[len(s)-max:]
}

func buildCaseResult(plan casePlan, child childResult, gpu gpuMemorySample) caseResult {
	expectedChunks := 0
	if child.PromptTokens > 0 && plan.ChunkTokens > 0 {
		expectedChunks = (child.PromptTokens + plan.ChunkTokens - 1) / plan.ChunkTokens
	}
	completed := child.Success && child.Error == ""
	return caseResult{
		ID: plan.ID, Group: plan.Group, Role: plan.Role, PromptKind: plan.PromptKind,
		Repeat: plan.Repeat, TargetPromptTokens: plan.TargetPromptTokens, ChunkTokens: plan.ChunkTokens,
		ExpectedChunks: expectedChunks, MaxNewTokens: child.MaxNewTokens,
		GraphContractVersion: child.GraphContractVersion, Provider: child.Provider,
		StrictEP: child.StrictEP, CUDAInitialized: child.CUDAInitialized, FallbackReason: child.FallbackReason,
		Variant: child.Variant, ActivationDType: child.ActivationDType, HashVerifyEnabled: child.HashVerifyEnabled,
		EngineInitMS: child.EngineInitMS, PromptTokens: child.PromptTokens, ImageTokens: child.ImageTokens,
		TextPromptTokens: child.TextPromptTokens, GeneratedTokens: child.GeneratedTokens,
		PrefillChunks: child.PrefillChunks, FinishReason: child.FinishReason,
		Tokens: append([]int(nil), child.Tokens...), TokensSHA256: child.TokensSHA256,
		PrefillMS: child.PrefillMS, DecodeMS: child.DecodeMS, TotalMS: child.TotalMS,
		WallSeconds: round6(child.TotalMS / 1000.0), Completed: completed, Error: child.Error,
		GPUMemory: gpu,
	}
}

func tokensClose(got, want []int, minCoord, maxCoord, maxDelta int) bool {
	if len(got) != len(want) {
		return false
	}
	for i := range got {
		if got[i] == want[i] {
			continue
		}
		if got[i] >= minCoord && got[i] <= maxCoord && want[i] >= minCoord && want[i] <= maxCoord {
			d := got[i] - want[i]
			if d < 0 {
				d = -d
			}
			if d <= maxDelta {
				continue
			}
		}
		return false
	}
	return true
}

type promptPrecheck struct {
	Repeat      int
	Target      int
	Prompt      int
	ImageTokens int
	TextTokens  int
}

func precheckPrompts(modelDir, fixturePath string, plans []casePlan) (map[string]promptPrecheck, error) {
	tok, err := tokenizer.Load(filepath.Join(modelDir, "tokenizer.json"))
	if err != nil {
		return nil, fmt.Errorf("load tokenizer for prompt precheck: %w", err)
	}
	img, err := loadImage(fixturePath)
	if err != nil {
		return nil, fmt.Errorf("load fixture for prompt precheck: %w", err)
	}
	processed, err := imageproc.Process(img, imageproc.DefaultConfig())
	if err != nil {
		return nil, fmt.Errorf("process fixture for prompt precheck: %w", err)
	}
	imageTokens, err := processed.ImageGrid.VisualTokens(imageproc.DefaultConfig().MergeSize)
	if err != nil {
		return nil, fmt.Errorf("visual token count for prompt precheck: %w", err)
	}
	if imageTokens != expectedImageTokens {
		return nil, fmt.Errorf("precheck image tokens=%d want %d", imageTokens, expectedImageTokens)
	}
	seen := map[string]bool{}
	result := map[string]promptPrecheck{}
	for _, plan := range plans {
		key := plan.PromptKind + ":" + strconv.Itoa(plan.Repeat)
		if seen[key] {
			continue
		}
		seen[key] = true
		userPrompt := buildUserPrompt(plan.PromptKind, plan.Repeat)
		inputs, err := wevisone.EncodeChatPrompt(tok, wevisone.ChatTextInput{
			SystemPrompt: systemPrompt, UserPrompt: userPrompt, HasImage: true,
		}, imageTokenID, []int{imageTokens})
		if err != nil {
			return nil, fmt.Errorf("precheck encode prompt %s: %w", key, err)
		}
		pc := promptPrecheck{
			Repeat: plan.Repeat, Target: plan.TargetPromptTokens,
			Prompt: len(inputs.InputIDs), ImageTokens: imageTokens,
			TextTokens: len(inputs.InputIDs) - imageTokens,
		}
		if inputs.Expanded == nil || len(inputs.Expanded.InputIDs) != pc.Prompt || inputs.Expanded.ImageTokens != imageTokens {
			return nil, fmt.Errorf("precheck expanded accounting mismatch for %s", key)
		}
		if pc.Prompt != pc.Target {
			return nil, fmt.Errorf("precheck prompt tokens for %s = %d want %d", key, pc.Prompt, pc.Target)
		}
		if pc.TextTokens <= 0 {
			return nil, fmt.Errorf("precheck text tokens for %s = %d", key, pc.TextTokens)
		}
		result[key] = pc
	}
	return result, nil
}

func runParent(flags struct {
	ortLib, model2B, candidate2B, record2B, out, workDir, fixture, repoRoot string
}) error {
	if flags.ortLib == "" {
		return errors.New("ORT library path is empty")
	}
	host, err := collectHostInfo()
	if err != nil {
		return fmt.Errorf("collect host info: %w", err)
	}
	pub, err := inspectArtifact(flags.model2B)
	if err != nil {
		return fmt.Errorf("inspect published 2b artifact: %w", err)
	}
	if pub.Manifest.SHA256 != publishedManifestSHA || pub.Manifest.Bytes != publishedManifestBytes ||
		pub.Decoder.SHA256 != publishedDecoderSHA || pub.Decoder.Bytes != publishedDecoderBytes ||
		pub.DecoderData.SHA256 != publishedDataSHA || pub.DecoderData.Bytes != publishedDataBytes ||
		pub.GraphContractVersion != 3 || pub.ActiveVariant != publishedActiveVariant {
		return fmt.Errorf("published 2b artifact does not match frozen Phase 44-47 hashes/metadata")
	}
	cand, err := inspectArtifact(flags.candidate2B)
	if err != nil {
		return fmt.Errorf("inspect candidate 2b artifact: %w", err)
	}
	if cand.Manifest.SHA256 != candidateManifestSHA || cand.Manifest.Bytes != candidateManifestBytes ||
		cand.Decoder.SHA256 != candidateDecoderSHA || cand.Decoder.Bytes != candidateDecoderBytes ||
		cand.DecoderData.SHA256 != publishedDataSHA || cand.DecoderData.Bytes != publishedDataBytes ||
		cand.GraphContractVersion != 4 || cand.ActiveVariant != candidateActiveVariant {
		return fmt.Errorf("candidate 2b artifact does not match frozen conversion record hashes/metadata")
	}
	conv, err := loadConversionEvidence(flags.record2B)
	if err != nil {
		return err
	}
	conv, err = validateConversionEvidence(conv, pub, cand)
	if err != nil {
		return err
	}
	fixture, err := sha256File(flags.fixture)
	if err != nil {
		return fmt.Errorf("hash fixture: %w", err)
	}
	if fixture.SHA256 != fixtureSHA {
		return fmt.Errorf("fixture sha=%s want %s", fixture.SHA256, fixtureSHA)
	}
	if err := os.MkdirAll(flags.workDir, 0o755); err != nil {
		return err
	}
	exe, err := os.Executable()
	if err != nil {
		return err
	}
	plans := planCases()
	if _, err := precheckPrompts(flags.model2B, flags.fixture, plans); err != nil {
		return fmt.Errorf("prompt precheck: %w", err)
	}
	cases := make([]caseResult, 0, len(plans))
	for _, plan := range plans {
		fmt.Printf("%s running %s role=%s chunk=%d prompt_kind=%s repeat=%d target=%d\n",
			runnerPrefix, plan.ID, plan.Role, plan.ChunkTokens, plan.PromptKind, plan.Repeat, plan.TargetPromptTokens)
		start := time.Now()
		child, gpu, runErr := runCaseSubprocess(exe, plan, struct {
			ortLib, model2B, candidate2B, fixture, workDir string
		}{flags.ortLib, flags.model2B, flags.candidate2B, flags.fixture, flags.workDir})
		c := buildCaseResult(plan, child, gpu)
		if runErr != nil {
			c.Completed = false
			c.Error = runErr.Error()
		}
		cases = append(cases, c)
		fmt.Printf("%s CASE %s completed=%v prompt=%d chunks=%d/%d total_ms=%.3f peak_mib=%d tokens=%v err=%q elapsed_s=%.3f\n",
			runnerPrefix, plan.ID, c.Completed, c.PromptTokens, c.PrefillChunks, c.ExpectedChunks,
			c.TotalMS, c.GPUMemory.PeakMiB, c.Tokens, c.Error, time.Since(start).Seconds())
	}
	pubAfter, err := verifyArtifactUnchanged(pub)
	if err != nil {
		return fmt.Errorf("verify published artifact: %w", err)
	}
	pubAfter.ModelDir = pub.ModelDir
	candAfter, err := verifyArtifactUnchanged(cand)
	if err != nil {
		return fmt.Errorf("verify candidate artifact: %w", err)
	}
	candAfter.ModelDir = cand.ModelDir
	sources := make(map[string]fileHash)
	for _, rel := range []string{
		"vision/vlm/manifest.go", "vision/vlm/kv_cache.go", "vision/vlm/engine.go",
		"vision/vlm/tokenizer/tokenizer.go", "vision/vlm/tokenizer/expand.go",
		"vision/wevisone/engine.go", "vision/wevisone/chat.go", "vision/wevisone/eval.go",
		"tools/vlm_m49/wevisone2blongctx/main.go",
	} {
		h, err := sha256File(filepath.Join(flags.repoRoot, filepath.FromSlash(rel)))
		if err != nil {
			return fmt.Errorf("hash runtime source %s: %w", rel, err)
		}
		sources[rel] = h
	}
	byID := make(map[string]caseResult, len(cases))
	for _, c := range cases {
		byID[c.ID] = c
	}
	caseID := func(kind string, repeat, chunk int, role string) string {
		if kind == "exact_8190" {
			return fmt.Sprintf("exact_8190_%s_chunk_%d", role, chunk)
		}
		return fmt.Sprintf("repeat_%d_%s_chunk_%d", repeat, role, chunk)
	}
	type promptRow struct {
		Kind   string
		Repeat int
		Target int
	}
	rows := make([]promptRow, 0, 4)
	for _, repeat := range repeatMatrix {
		rows = append(rows, promptRow{Kind: "repeat", Repeat: repeat, Target: promptBaseTokens + promptStepTokens*repeat})
	}
	rows = append(rows, promptRow{Kind: "exact_8190", Repeat: exactPromptRepeat, Target: exactPromptCount})

	paired := make([]pairedComparison, 0, 12)
	for _, row := range rows {
		for _, chunk := range standardChunks {
			base := byID[caseID(row.Kind, row.Repeat, chunk, "baseline_v3")]
			candCase := byID[caseID(row.Kind, row.Repeat, chunk, "candidate_v4")]
			pc := pairedComparison{
				PromptKind: row.Kind, Repeat: row.Repeat, TargetPromptTokens: row.Target, ChunkTokens: chunk,
				BaselineID: base.ID, CandidateID: candCase.ID,
				BaselineTotalMS: base.TotalMS, CandidateTotalMS: candCase.TotalMS,
				TokensClose:       tokensClose(base.Tokens, candCase.Tokens, coordTokenMinID, coordTokenMaxID, coordTokenMaxDelta),
				TokensEqual:       reflect.DeepEqual(base.Tokens, candCase.Tokens),
				PromptTokensEqual: base.PromptTokens == candCase.PromptTokens && base.PromptTokens == row.Target,
				ImageTokensEqual:  base.ImageTokens == candCase.ImageTokens && base.ImageTokens == expectedImageTokens,
				BaselinePeakMiB:   base.GPUMemory.PeakMiB, CandidatePeakMiB: candCase.GPUMemory.PeakMiB,
			}
			if candCase.TotalMS > 0 && base.TotalMS > 0 {
				pc.Speedup = base.TotalMS / candCase.TotalMS
			}
			pc.CandidateFaster = base.Completed && candCase.Completed &&
				base.TotalMS > 0 && candCase.TotalMS > 0 && candCase.TotalMS < base.TotalMS
			paired = append(paired, pc)
		}
	}

	buildSummaries := func(role string) ([]chunkSummary, float64) {
		summaries := make([]chunkSummary, 0, 4)
		maxRatio := 0.0
		for _, row := range rows {
			summary := chunkSummary{PromptKind: row.Kind, Repeat: row.Repeat, TargetPromptTokens: row.Target}
			for _, chunk := range standardChunks {
				c := byID[caseID(row.Kind, row.Repeat, chunk, role)]
				summary.Points = append(summary.Points, chunkPoint{
					ChunkTokens: chunk, CaseID: c.ID, Completed: c.Completed,
					TotalMS: c.TotalMS, PeakMiB: c.GPUMemory.PeakMiB, Tokens: append([]int(nil), c.Tokens...),
				})
			}
			for i, p := range summary.Points {
				if i == 0 || p.TotalMS < summary.FastestTotalMS {
					summary.FastestChunk, summary.FastestTotalMS = p.ChunkTokens, p.TotalMS
				}
				if i == 0 || p.TotalMS > summary.SlowestTotalMS {
					summary.SlowestChunk, summary.SlowestTotalMS = p.ChunkTokens, p.TotalMS
				}
			}
			if summary.FastestTotalMS > 0 {
				summary.MaxMinRatio = summary.SlowestTotalMS / summary.FastestTotalMS
			}
			if summary.MaxMinRatio > maxRatio {
				maxRatio = summary.MaxMinRatio
			}
			summaries = append(summaries, summary)
		}
		return summaries, round6(maxRatio)
	}
	summariesV4, maxRatioV4 := buildSummaries("candidate_v4")
	summariesV3, maxRatioV3 := buildSummaries("baseline_v3")

	rep := report{
		Schema: schema, ReportType: reportType,
		GeneratedAt: time.Now().UTC().Format(time.RFC3339), RunnerPrefix: runnerPrefix,
		Method: "Live Go vision/vlm + vision/wevisone runtime on one Windows x64 host (NVIDIA GeForce RTX 4070 Ti 12 GiB, ONNX Runtime 1.32.0 CUDA EP require_gpu strict) with one independent child subprocess per case, fresh engine per case, greedy max_new=2, default WeVisOne system prompt, max_text_len=8192; candidate graph contract v4 from the repository-external Phase 47 conversion with manifest/decoder/data/conversion-record SHA binding, fresh published contract-v3 paired baseline for all 12 prompt/chunk rows, repeat-1000/2000/2500 chunk sweeps 256/512/1024, exact 8190-token prompt via 2713 repeated prefix plus fixed suffix for chunks 256/512/1024, whole-device nvidia-smi memory.used sampled at 100 ms, single run per case; no production default change.",
		Host:   host,
		Config: runConfig{
			ModelFamily: modelFamilyExpected, ModelRevision: modelRevisionExpect,
			WeightsSHA256: weightsSHA256Expect,
			Variant:       "fp16", Precision: "fp16", ThresholdVersion: thresholdVersion,
			GraphContractBaseline: 3, GraphContractCandidate: 4,
			PublishedActiveVariant: publishedActiveVariant, CandidateActiveVariant: candidateActiveVariant,
			FixtureName: "small_96x64", FixtureSHA256: fixtureSHA,
			PromptPrefix: longPrefix, PromptSuffix: longSuffix,
			ExactPromptSuffix: exactPromptSuffix, ExactPromptRepeat: exactPromptRepeat, ExactPromptTokens: exactPromptCount,
			PromptBaseTokens: promptBaseTokens, PromptStepTokens: promptStepTokens,
			ExpectedImageTokens: expectedImageTokens,
			RepeatMatrix:        append([]int(nil), repeatMatrix...), ChunkTokens: append([]int(nil), standardChunks...),
			Roles:       append([]string(nil), roleOrder...),
			RunsPerCase: 1, MaxNewTokens: maxNewTokens,
			MaxTextLen: maxTextLen, SystemPrompt: systemPrompt, GPUIntervalMS: gpuIntervalMS,
			CoordTokenMinID: coordTokenMinID, CoordTokenMaxID: coordTokenMaxID, CoordTokenMaxDelta: coordTokenMaxDelta,
		},
		PublishedArtifact: pubAfter, CandidateArtifact: candAfter, ConversionEvidence: conv,
		RuntimeSources: sources,
		Reference: phaseReference{
			Phase47ConversionRecordSHA:  conversionRecordSHA,
			Phase47OutputDynamicKVNodes: 56, Phase47OutputScatterNDNodes: 0,
			ExistingChunkCliffFactor:    chunkCliffFactor,
			ProductionDefaultChunkToken: 1024, ProductionDefaultChanged: false,
			Phase39ReferenceAvailable: false,
		},
		Cases: cases,
		Analysis: analysis{
			Paired: paired, ChunkSummariesV4: summariesV4, ChunkSummariesV3: summariesV3,
			MaxChunkRatioV4: maxRatioV4, MaxChunkRatioV3: maxRatioV3,
		},
		Recommended: false, Adopted: false, PublishedArtifactModified: false,
		ProductionDefaultChanged: false, AdoptionStatus: "coverage_evidence_only_candidate_not_published",
		Limitations: []string{
			"Published 2B manifest, decoder ONNX graph, external data, weights, thresholds, M6 golden values and Phase 1-48 frozen reports were not modified; contract v4 remains a repository-external candidate verified on this host, while the published manifest stays contract v3 with active_variant fp32 (the comparison explicitly selects the verified fp16 variant on both sides) and the candidate is not committed or adopted.",
			"Single Windows x64 host with NVIDIA GeForce RTX 4070 Ti 12 GiB; each case runs once in a fresh subprocess, so timings are single-run observations and do not establish tail-latency quantiles, run-to-run jitter, or production throughput.",
			"Coverage uses the canonical 96x64 fixture (20 image tokens), a single image, default WeVisOne system prompt, greedy max_new=2 and synthetic repeated-prefix prompts; it does not cover multi-image, multi-turn, video, long-output decode, task quality (detect/refer/point/count/ocr/segment/matte), batch>1, concurrent/multi-engine calls, CUDA Graph capture, or other platforms/providers.",
			"The exact 8190-token prompt is synthetic: 2713 repetitions of the frozen prefix plus the fixed suffix \"What is in this image? Please answer briefly.\"; actual prompt_tokens=8190 and 8190+2=8192 equals manifest max_text_len, but the token distribution is not natural text.",
			"All 12 prompt/chunk rows have fresh published v3 baseline and candidate v4 runs; no historical Phase 39 or Phase 47 long-context timing is reused as a paired baseline, and the 3x chunk-cliff factor is reused from Phase 38/39 without changing production default (production_default_chunk_tokens=1024 remains).",
			"Whole-device GPU memory is sampled with nvidia-smi memory.used at 100 ms and can miss sub-sample peaks; it is not process/adapter-attributed. Speedups are measured from child-reported total_ms including engine initialization within one subprocess.",
			"Prompt/token parity checks reuse the existing M4 FP16 coordinate-token tolerance (coord token IDs 151669-152669, max delta 2) for baseline-vs-candidate comparisons and require exact equality across chunks within each role for every prompt; token values are observed and frozen in the report rather than hardcoded to Phase 48 4B tokens.",
			"The Phase 49 source manifest hashes vision/vlm, vision/wevisone and tools/vlm_m49 while excluding the self-referential checker package; historical manifests and Phase 48 frozen report/source manifest remain unchanged.",
		},
	}
	add := func(id string, passed bool, detail string) {
		rep.GateChecks = append(rep.GateChecks, gateCheck{ID: id, Passed: passed, Detail: detail})
	}
	add("published_2b_manifest_unchanged",
		pubAfter.ManifestUnchanged && pubAfter.DecoderUnchanged && pubAfter.DataUnchanged,
		fmt.Sprintf("manifest_unchanged=%v decoder_unchanged=%v data_unchanged=%v", pubAfter.ManifestUnchanged, pubAfter.DecoderUnchanged, pubAfter.DataUnchanged))
	add("candidate_2b_artifact_matches_conversion_record",
		conv.SourceBindingsMatch && conv.CandidateBindingsMatch,
		fmt.Sprintf("source_bindings=%v candidate_bindings=%v record_sha=%s", conv.SourceBindingsMatch, conv.CandidateBindingsMatch, conv.RecordSHA256))
	add("candidate_2b_artifact_unchanged_after_runs",
		candAfter.ManifestUnchanged && candAfter.DecoderUnchanged && candAfter.DataUnchanged,
		fmt.Sprintf("manifest_unchanged=%v decoder_unchanged=%v data_unchanged=%v", candAfter.ManifestUnchanged, candAfter.DecoderUnchanged, candAfter.DataUnchanged))
	add("conversion_record_matches_frozen_phase47_sha",
		conv.RecordSHA256 == conversionRecordSHA && conv.RecordBytes == conversionRecordBytes,
		fmt.Sprintf("record_sha=%s bytes=%d", conv.RecordSHA256, conv.RecordBytes))
	add("fixture_matches_phase39_png", fixture.SHA256 == fixtureSHA, fmt.Sprintf("fixture_sha=%s", fixture.SHA256))
	completed := 0
	allVerified, allPromptMatch, allChunksMatch, allMemory, allAccounting := true, true, true, true, true
	for _, c := range rep.Cases {
		if c.Completed {
			completed++
		}
		allVerified = allVerified && c.Completed && c.Provider == "cuda" && c.StrictEP && c.CUDAInitialized &&
			c.FallbackReason == "" && c.Variant == "fp16" && c.ActivationDType == "float16" &&
			c.HashVerifyEnabled && c.GraphContractVersion == map[bool]int{true: 4, false: 3}[c.Role == "candidate_v4"] &&
			c.GeneratedTokens == maxNewTokens && len(c.Tokens) == maxNewTokens &&
			c.TokensSHA256 == intsSHA256(c.Tokens)
		allPromptMatch = allPromptMatch && c.Completed && c.PromptTokens == c.TargetPromptTokens
		allChunksMatch = allChunksMatch && c.Completed && c.ExpectedChunks > 0 && c.PrefillChunks == c.ExpectedChunks
		allMemory = allMemory && c.Completed && c.GPUMemory.Samples > 0 && c.GPUMemory.PeakMiB > 0 && c.GPUMemory.SamplerError == ""
		allAccounting = allAccounting && c.Completed && c.PromptTokens == c.TargetPromptTokens &&
			c.ImageTokens == expectedImageTokens && c.TextPromptTokens == c.TargetPromptTokens-expectedImageTokens &&
			c.MaxNewTokens == maxNewTokens
	}
	add("all_24_cases_completed", len(cases) == 24 && completed == 24,
		fmt.Sprintf("completed=%d/%d", completed, len(cases)))
	add("all_cases_cuda_strict_ep_hash_verified", allVerified, fmt.Sprintf("verified=%v", allVerified))
	add("all_prompt_tokens_match_targets", allPromptMatch, fmt.Sprintf("all_match=%v", allPromptMatch))
	add("all_prefill_chunks_match_target", allChunksMatch, fmt.Sprintf("all_match=%v", allChunksMatch))
	add("all_prompt_token_accounting_matches", allAccounting, fmt.Sprintf("all_match=%v", allAccounting))
	repeatStable := true
	for _, repeat := range repeatMatrix {
		target := promptBaseTokens + promptStepTokens*repeat
		for _, role := range roleOrder {
			var ref []int
			for i, chunk := range standardChunks {
				c := byID[caseID("repeat", repeat, chunk, role)]
				repeatStable = repeatStable && c.Completed && c.PromptKind == "repeat" &&
					c.Repeat == repeat && c.TargetPromptTokens == target &&
					c.PromptTokens == target && c.ImageTokens == expectedImageTokens
				if i == 0 {
					ref = c.Tokens
				} else {
					repeatStable = repeatStable && reflect.DeepEqual(c.Tokens, ref)
				}
			}
		}
		for _, chunk := range standardChunks {
			b := byID[caseID("repeat", repeat, chunk, "baseline_v3")]
			c := byID[caseID("repeat", repeat, chunk, "candidate_v4")]
			repeatStable = repeatStable && b.Completed && c.Completed &&
				tokensClose(b.Tokens, c.Tokens, coordTokenMinID, coordTokenMaxID, coordTokenMaxDelta)
		}
	}
	add("repeat_tokens_stable_across_chunks_and_close_across_roles", repeatStable,
		fmt.Sprintf("stable_and_close=%v", repeatStable))
	exactBoundary := true
	exactClose := true
	for _, role := range roleOrder {
		var ref []int
		for i, chunk := range standardChunks {
			c := byID[caseID("exact_8190", exactPromptRepeat, chunk, role)]
			exactBoundary = exactBoundary && c.Completed && c.PromptKind == "exact_8190" &&
				c.Repeat == exactPromptRepeat && c.TargetPromptTokens == exactPromptCount &&
				c.PromptTokens == exactPromptCount && c.ImageTokens == expectedImageTokens &&
				c.PromptTokens+c.GeneratedTokens == maxTextLen && c.FinishReason == "max_new_tokens"
			if i == 0 {
				ref = c.Tokens
			} else {
				exactClose = exactClose && reflect.DeepEqual(c.Tokens, ref)
			}
		}
	}
	for _, chunk := range standardChunks {
		b := byID[caseID("exact_8190", exactPromptRepeat, chunk, "baseline_v3")]
		c := byID[caseID("exact_8190", exactPromptRepeat, chunk, "candidate_v4")]
		exactClose = exactClose && b.Completed && c.Completed &&
			tokensClose(b.Tokens, c.Tokens, coordTokenMinID, coordTokenMaxID, coordTokenMaxDelta)
	}
	add("exact_8190_prompt_reaches_max_text_len_boundary", exactBoundary,
		fmt.Sprintf("exact_prompt=%d max_new=%d max_text_len=%d boundary=%v", exactPromptCount, maxNewTokens, maxTextLen, exactBoundary))
	add("exact_8190_tokens_stable_across_chunks_and_close_across_roles", exactClose,
		fmt.Sprintf("stable_and_close=%v", exactClose))
	allPairedParity := len(paired) == 12
	allPairedFaster := len(paired) == 12
	allPairedSpeedup := len(paired) == 12
	for _, p := range paired {
		allPairedParity = allPairedParity && p.TokensClose && p.PromptTokensEqual && p.ImageTokensEqual
		allPairedFaster = allPairedFaster && p.CandidateFaster
		allPairedSpeedup = allPairedSpeedup && p.Speedup > 1.0 && p.BaselineTotalMS > 0 && p.CandidateTotalMS > 0
	}
	add("paired_all_12_rows_token_parity_and_candidate_faster", allPairedParity && allPairedFaster,
		fmt.Sprintf("rows=%d parity=%v faster=%v", len(paired), allPairedParity, allPairedFaster))
	add("paired_all_12_rows_speedup_above_1", allPairedSpeedup,
		fmt.Sprintf("rows=%d all_speedup_above_1=%v", len(paired), allPairedSpeedup))
	add("all_cases_gpu_memory_sampled", allMemory, fmt.Sprintf("all_sampled=%v", allMemory))
	add("v4_chunk_ratio_within_existing_3x_cliff_factor", maxRatioV4 > 0 && maxRatioV4 <= chunkCliffFactor,
		fmt.Sprintf("max_ratio=%.3f factor=%.1f", maxRatioV4, chunkCliffFactor))
	add("v3_baseline_chunk_ratio_within_existing_3x_cliff_factor", maxRatioV3 > 0 && maxRatioV3 <= chunkCliffFactor,
		fmt.Sprintf("max_ratio=%.3f factor=%.1f", maxRatioV3, chunkCliffFactor))
	rep.GateAllPassed = true
	failed := 0
	for _, gc := range rep.GateChecks {
		if !gc.Passed {
			failed++
			fmt.Printf("%s FAILED GATE %s: %s\n", runnerPrefix, gc.ID, gc.Detail)
		}
	}
	rep.Recommended = rep.GateAllPassed
	if err := writeJSON(flags.out, &rep); err != nil {
		return err
	}
	h, err := sha256File(flags.out)
	if err != nil {
		return err
	}
	minSpeedup := 0.0
	for i, p := range paired {
		if i == 0 || p.Speedup < minSpeedup {
			minSpeedup = p.Speedup
		}
	}
	fmt.Printf("%s OK schema=%s report_sha256=%s bytes=%d gate_all_passed=%v gates=%d/%d cases=%d min_paired_speedup=%.3f max_chunk_ratio_v4=%.3f max_chunk_ratio_v3=%.3f\n",
		runnerPrefix, rep.Schema, h.SHA256, h.Bytes, rep.GateAllPassed,
		len(rep.GateChecks)-failed, len(rep.GateChecks), len(rep.Cases),
		minSpeedup, maxRatioV4, maxRatioV3)
	if !rep.GateAllPassed {
		return fmt.Errorf("gate failed (%d/%d)", failed, len(rep.GateChecks))
	}
	return nil
}

func main() {
	ortLib := flag.String("ort-lib", os.Getenv("RAVEN_ORT_LIB_PATH"), "ONNX Runtime shared library (CUDA-capable)")
	model2B := flag.String("model-2b", "models/vlm/wevisone-vl-2b-onnx", "published 2B v3 model dir")
	candidate2B := flag.String("candidate-2b", "", "repository-external converted 2B v4 dir")
	record2B := flag.String("record-2b", "", "2B conversion record JSON")
	out := flag.String("out", "tools/vlm_m49/out/long-context-v4-report.json", "output report JSON")
	fixture := flag.String("fixture", "tools/vlm_m39/qwen3vl4bprofile/fixtures/small_96x64.png", "canonical PNG fixture")
	workDir := flag.String("work-dir", "E:/study-place/Davidche/2026/raven/_vlm_m49/run", "temporary child result directory")
	repoRoot := flag.String("repo-root", ".", "repository root")
	child := flag.Bool("child", false, "internal: run one long-context child probe")
	childModel := flag.String("child-model", "", "internal: child model dir")
	childOrtLib := flag.String("child-ort-lib", "", "internal: child ORT library")
	childFixture := flag.String("child-fixture", "", "internal: child fixture PNG")
	childCaseID := flag.String("child-case-id", "", "internal: child case id")
	childRole := flag.String("child-role", "", "internal: child role")
	childPromptKind := flag.String("child-prompt-kind", "", "internal: child prompt kind")
	childRepeat := flag.Int("child-repeat", 0, "internal: child repeat")
	childTargetTokens := flag.Int("child-target-tokens", 0, "internal: child target prompt tokens")
	childChunk := flag.Int("child-chunk", 0, "internal: child chunk size")
	childMaxNew := flag.Int("child-max-new", maxNewTokens, "internal: child max new tokens")
	childOut := flag.String("child-out", "", "internal: child result JSON")
	flag.Parse()
	if *child {
		err := runChild(struct {
			modelDir, ortLib, fixture, caseID, role, promptKind string
			repeat, targetTokens, chunk, maxNew                 int
			outPath                                             string
		}{
			modelDir: *childModel, ortLib: *childOrtLib, fixture: *childFixture,
			caseID: *childCaseID, role: *childRole, promptKind: *childPromptKind,
			repeat: *childRepeat, targetTokens: *childTargetTokens, chunk: *childChunk,
			maxNew: *childMaxNew, outPath: *childOut,
		})
		if err != nil {
			fatal("child %s: %v", *childCaseID, err)
		}
		return
	}
	if *candidate2B == "" || *record2B == "" {
		fatal("-candidate-2b and -record-2b are required")
	}
	if err := runParent(struct {
		ortLib, model2B, candidate2B, record2B, out, workDir, fixture, repoRoot string
	}{
		ortLib: *ortLib, model2B: *model2B, candidate2B: *candidate2B, record2B: *record2B,
		out: *out, workDir: *workDir, fixture: *fixture, repoRoot: *repoRoot,
	}); err != nil {
		fatal("%v", err)
	}
}
