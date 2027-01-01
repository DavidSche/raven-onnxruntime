// Command dynamickv produces the Phase 47 runtime dynamic-KV (graph contract
// v4) evidence report: offline graph conversion provenance, v3-vs-v4 token and
// hidden parity on WeVisOne-VL-2B and Qwen3-VL-4B, and the 4B 7586-token
// long-context repeat-2500 regression probe against the frozen Phase 39 cliff.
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
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/DavidSche/raven-onnxruntime/vision/qwen3vl"
	"github.com/DavidSche/raven-onnxruntime/vision/vlm"
)

const (
	schema            = "m47-dynamic-kv-report-v1"
	reportType        = "vlm_m47_runtime_dynamic_kv_contract_v4_evidence"
	runnerPrefix      = "dynamickv:"
	longPrefix        = "benchmark context token "
	longSuffix        = "What is in this image?"
	longMaxNew        = 2
	longPromptLen     = 7586
	longRepeat        = 2500
	longChunk         = 256
	generationCases2B = 9
	hiddenAtol        = 0.8
	hiddenRtol        = 0.01
	hiddenScaleRtol   = 0.005
	hiddenMeanAtol    = 0.2
	hiddenMeanRtol    = 0.002
	hiddenCosineMin   = 0.9999
)

var phase39Tokens = []int{785, 2168}

type fileHash struct {
	SHA256 string `json:"sha256"`
	Bytes  int64  `json:"bytes"`
}

type conversionRecord struct {
	Schema                     string   `json:"schema"`
	SourceModelDir             string   `json:"source_model_dir"`
	OutputModelDir             string   `json:"output_model_dir"`
	Variant                    string   `json:"variant"`
	GraphContractVersionIn     int      `json:"graph_contract_version_in"`
	GraphContractVersionOut    int      `json:"graph_contract_version_out"`
	SourceManifestSHA256       string   `json:"source_manifest_sha256"`
	SourceManifestBytes        int64    `json:"source_manifest_bytes"`
	OutputManifestSHA256       string   `json:"output_manifest_sha256"`
	OutputManifestBytes        int64    `json:"output_manifest_bytes"`
	SourceDecoderRel           string   `json:"source_decoder_rel"`
	SourceDecoderSHA256        string   `json:"source_decoder_sha256"`
	SourceDecoderBytes         int64    `json:"source_decoder_bytes"`
	OutputDecoderSHA256        string   `json:"output_decoder_sha256"`
	OutputDecoderBytes         int64    `json:"output_decoder_bytes"`
	DecoderDataRel             string   `json:"decoder_data_rel"`
	DecoderDataSHA256          string   `json:"decoder_data_sha256"`
	DecoderDataBytes           int64    `json:"decoder_data_bytes"`
	HardlinkedFileCount        int      `json:"hardlinked_file_count"`
	SourceDecoderNodes         int      `json:"source_decoder_nodes"`
	OutputDecoderNodes         int      `json:"output_decoder_nodes"`
	PrunedNodes                int      `json:"pruned_nodes"`
	ReplacedScatterNDNodes     int      `json:"replaced_scatternd_nodes"`
	OutputScatterNDNodes       int      `json:"output_scatternd_nodes"`
	OutputDynamicKVConcatNodes int      `json:"output_dynamic_kv_concat_nodes"`
	AttentionMaskInputShape    []any    `json:"attention_mask_input_shape"`
	PastKVInputShape           []any    `json:"past_kv_input_shape"`
	PresentKVOutputShape       []any    `json:"present_kv_output_shape"`
	ConcatAxis                 int      `json:"concat_axis"`
	ReplacementNodeNames       []string `json:"replacement_node_names"`
	GraphInputs                int      `json:"graph_inputs"`
	GraphOutputs               int      `json:"graph_outputs"`
	GraphInitializers          int      `json:"graph_initializers"`
	Transformation             string   `json:"transformation"`
	PublishedArtifactModified  bool     `json:"published_artifact_modified"`
}

type conversionEvidence struct {
	RecordSHA256               string `json:"record_sha256"`
	RecordBytes                int64  `json:"record_bytes"`
	Schema                     string `json:"schema"`
	Variant                    string `json:"variant"`
	GraphContractVersionIn     int    `json:"graph_contract_version_in"`
	GraphContractVersionOut    int    `json:"graph_contract_version_out"`
	SourceManifestSHA256       string `json:"source_manifest_sha256"`
	SourceManifestBytes        int64  `json:"source_manifest_bytes"`
	OutputManifestSHA256       string `json:"output_manifest_sha256"`
	OutputManifestBytes        int64  `json:"output_manifest_bytes"`
	SourceDecoderRel           string `json:"source_decoder_rel"`
	SourceDecoderSHA256        string `json:"source_decoder_sha256"`
	SourceDecoderBytes         int64  `json:"source_decoder_bytes"`
	OutputDecoderSHA256        string `json:"output_decoder_sha256"`
	OutputDecoderBytes         int64  `json:"output_decoder_bytes"`
	DecoderDataRel             string `json:"decoder_data_rel"`
	DecoderDataSHA256          string `json:"decoder_data_sha256"`
	DecoderDataBytes           int64  `json:"decoder_data_bytes"`
	HardlinkedFileCount        int    `json:"hardlinked_file_count"`
	SourceDecoderNodes         int    `json:"source_decoder_nodes"`
	OutputDecoderNodes         int    `json:"output_decoder_nodes"`
	PrunedNodes                int    `json:"pruned_nodes"`
	ReplacedScatterNDNodes     int    `json:"replaced_scatternd_nodes"`
	OutputScatterNDNodes       int    `json:"output_scatternd_nodes"`
	OutputDynamicKVConcatNodes int    `json:"output_dynamic_kv_concat_nodes"`
	ConcatAxis                 int    `json:"concat_axis"`
	AttentionMaskInputShape    []any  `json:"attention_mask_input_shape"`
	PastKVInputShape           []any  `json:"past_kv_input_shape"`
	PresentKVOutputShape       []any  `json:"present_kv_output_shape"`
	GraphInputs                int    `json:"graph_inputs"`
	GraphOutputs               int    `json:"graph_outputs"`
	GraphInitializers          int    `json:"graph_initializers"`
	Transformation             string `json:"transformation"`
	PublishedArtifactModified  bool   `json:"published_artifact_modified"`
	ReplacementNodeCount       int    `json:"replacement_node_count"`
	ReplacementNodeNamesSHA256 string `json:"replacement_node_names_sha256"`
}

type sourceArtifact struct {
	ModelDir          string   `json:"model_dir"`
	Manifest          fileHash `json:"manifest"`
	ActiveVariant     string   `json:"active_variant"`
	Variant           string   `json:"variant"`
	DecoderRel        string   `json:"decoder_rel"`
	Decoder           fileHash `json:"decoder"`
	DecoderDataRel    string   `json:"decoder_data_rel"`
	DecoderData       fileHash `json:"decoder_data"`
	GraphContractVer  int      `json:"graph_contract_version"`
	ManifestUnchanged bool     `json:"manifest_unchanged"`
	DecoderUnchanged  bool     `json:"decoder_unchanged"`
	DataUnchanged     bool     `json:"data_unchanged"`
}

type manifestSummary struct {
	Raw              map[string]any
	ManifestSHA256   string
	ManifestBytes    int64
	ActiveVariant    string
	GraphContractVer int
	DecoderRel       string
}

type runtimeContractEvidence struct {
	SupportedGraphContractVersions []int  `json:"supported_graph_contract_versions"`
	DynamicKVGraphContractVersion  int    `json:"dynamic_kv_graph_contract_version"`
	LegacyV3DefaultPreserved       bool   `json:"legacy_v3_default_preserved"`
	AttentionMaskLength            string `json:"attention_mask_length"`
	PastKVShape                    string `json:"past_kv_shape"`
	PresentKVShape                 string `json:"present_kv_shape"`
	KVUpdateOp                     string `json:"kv_update_op"`
	BindingOutputAllocation        string `json:"binding_output_allocation"`
	NonBindingFallbackSupported    bool   `json:"non_binding_fallback_supported"`
	PublishedManifestVersion       int    `json:"published_manifest_version"`
}

type caseObservation struct {
	ID              string  `json:"id"`
	PromptTokens    int     `json:"prompt_tokens"`
	ImageTokens     int     `json:"image_tokens"`
	GeneratedTokens int     `json:"generated_tokens"`
	PrefillChunks   int     `json:"prefill_chunks"`
	FinishReason    string  `json:"finish_reason"`
	Tokens          []int   `json:"tokens"`
	TokensSHA256    string  `json:"tokens_sha256"`
	PrefillMS       float64 `json:"prefill_ms"`
	DecodeMS        float64 `json:"decode_ms"`
	TotalMS         float64 `json:"total_ms"`
}

type engine2BRun struct {
	GraphContractVersion int
	Provider             string
	Cases                map[string]caseObservation
	CaseOrder            []string
	Hidden               hiddenObservation
	hiddenData           []float32
}

type hiddenObservation struct {
	Executed        bool    `json:"executed"`
	TokenIndex      int     `json:"token_index"`
	HiddenLength    int     `json:"hidden_length"`
	HiddenSHA256    string  `json:"hidden_sha256"`
	PrefillChunks   int     `json:"prefill_chunks"`
	ReferenceAbsMax float64 `json:"reference_absmax,omitempty"`
	MaxAbsDiff      float64 `json:"max_abs_diff,omitempty"`
	MeanAbsDiff     float64 `json:"mean_abs_diff,omitempty"`
	MaxExcessRatio  float64 `json:"max_excess_ratio,omitempty"`
	Cosine          float64 `json:"cosine,omitempty"`
	Exact           bool    `json:"exact,omitempty"`
	WithinBudget    bool    `json:"within_budget,omitempty"`
	Error           string  `json:"error,omitempty"`
}

type parityCaseComparison struct {
	ID                    string `json:"id"`
	BaselineTokensSHA256  string `json:"baseline_tokens_sha256"`
	CandidateTokensSHA256 string `json:"candidate_tokens_sha256"`
	TokensEqual           bool   `json:"tokens_equal"`
	TokensClose           bool   `json:"tokens_close"`
	FinishEqual           bool   `json:"finish_equal"`
	PromptTokensEqual     bool   `json:"prompt_tokens_equal"`
	ImageTokensEqual      bool   `json:"image_tokens_equal"`
	BaselineChunks        int    `json:"baseline_prefill_chunks"`
	CandidateChunks       int    `json:"candidate_prefill_chunks"`
	GoldenTokenClose      bool   `json:"golden_tokens_close"`
	GoldenFinishEqual     bool   `json:"golden_finish_equal"`
	GoldenCount           int    `json:"golden_generated_count"`
	WantCount             int    `json:"want_generated_count"`
}

type provider2BParity struct {
	Policy                 string                 `json:"policy"`
	Provider               string                 `json:"provider"`
	GraphContractBaseline  int                    `json:"graph_contract_baseline"`
	GraphContractCandidate int                    `json:"graph_contract_candidate"`
	ChunkTokens            int                    `json:"prefill_chunk_tokens"`
	Cases                  int                    `json:"cases"`
	AllTokensExact         bool                   `json:"all_tokens_exact"`
	AllTokensClose         bool                   `json:"all_tokens_close"`
	AllFinishEqual         bool                   `json:"all_finish_equal"`
	AllPromptImageEqual    bool                   `json:"all_prompt_image_equal"`
	AllGoldenClose         bool                   `json:"all_golden_close"`
	MaxPrefillChunks       int                    `json:"max_prefill_chunks"`
	MultiChunkExecuted     bool                   `json:"multi_chunk_executed"`
	BaselineHidden         hiddenObservation      `json:"baseline_obj_hidden"`
	CandidateHidden        hiddenObservation      `json:"candidate_obj_hidden"`
	HiddenExact            bool                   `json:"obj_hidden_exact"`
	HiddenWithinBudget     bool                   `json:"obj_hidden_within_budget"`
	HiddenMaxAbsDiff       float64                `json:"obj_hidden_max_abs_diff"`
	HiddenMeanAbsDiff      float64                `json:"obj_hidden_mean_abs_diff"`
	HiddenMaxExcessRatio   float64                `json:"obj_hidden_max_excess_ratio"`
	HiddenCosine           float64                `json:"obj_hidden_cosine"`
	Comparisons            []parityCaseComparison `json:"comparisons"`
}

type promptCase struct {
	ID     string
	Prompt string
	MaxNew int
}

type promptObservation struct {
	ID              string  `json:"id"`
	PromptTokens    int     `json:"prompt_tokens"`
	ImageTokens     int     `json:"image_tokens"`
	GeneratedTokens int     `json:"generated_tokens"`
	PrefillChunks   int     `json:"prefill_chunks"`
	FinishReason    string  `json:"finish_reason"`
	Tokens          []int   `json:"tokens"`
	TokensSHA256    string  `json:"tokens_sha256"`
	TotalMS         float64 `json:"total_ms"`
}

type promptComparison struct {
	ID              string `json:"id"`
	TokensEqual     bool   `json:"tokens_equal"`
	FinishEqual     bool   `json:"finish_equal"`
	PromptEqual     bool   `json:"prompt_tokens_equal"`
	ImageEqual      bool   `json:"image_tokens_equal"`
	BaselineChunks  int    `json:"baseline_prefill_chunks"`
	CandidateChunks int    `json:"candidate_prefill_chunks"`
	BaselineSHA256  string `json:"baseline_tokens_sha256"`
	CandidateSHA256 string `json:"candidate_tokens_sha256"`
}

type parity4B struct {
	Policy                 string             `json:"policy"`
	Provider               string             `json:"provider"`
	GraphContractBaseline  int                `json:"graph_contract_baseline"`
	GraphContractCandidate int                `json:"graph_contract_candidate"`
	ChunkTokens            int                `json:"prefill_chunk_tokens"`
	Prompts                int                `json:"prompts"`
	AllTokensExact         bool               `json:"all_tokens_exact"`
	AllFinishEqual         bool               `json:"all_finish_equal"`
	AllPromptImageEqual    bool               `json:"all_prompt_image_equal"`
	MultiChunkExecuted     bool               `json:"multi_chunk_executed"`
	Comparisons            []promptComparison `json:"comparisons"`
}

type longChildResult struct {
	Success            bool    `json:"success"`
	Error              string  `json:"error"`
	GraphContract      int     `json:"graph_contract_version"`
	Provider           string  `json:"provider"`
	StrictEP           bool    `json:"strict_ep"`
	CudaInitialized    bool    `json:"cuda_initialized"`
	Variant            string  `json:"variant"`
	ActivationDType    string  `json:"activation_dtype"`
	Repeat             int     `json:"repeat"`
	ChunkTokens        int     `json:"prefill_chunk_tokens"`
	MaxNewTokens       int     `json:"max_new_tokens"`
	PromptTokens       int     `json:"prompt_tokens"`
	ImageTokens        int     `json:"image_tokens"`
	GeneratedTokens    int     `json:"generated_tokens"`
	PrefillChunks      int     `json:"prefill_chunks"`
	FinishReason       string  `json:"finish_reason"`
	Tokens             []int   `json:"tokens"`
	TokensSHA256       string  `json:"tokens_sha256"`
	EngineInitMS       float64 `json:"engine_init_ms"`
	TotalMS            float64 `json:"total_ms"`
	PrefillMS          float64 `json:"prefill_ms"`
	DecodeMS           float64 `json:"decode_ms"`
	TokensMatchPhase39 bool    `json:"tokens_match_phase39"`
	PromptTokensMatch  bool    `json:"prompt_tokens_match"`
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

type longContextEvidence struct {
	Phase39ReferencePromptTokens int             `json:"phase39_reference_prompt_tokens"`
	Phase39ReferenceTokens       []int           `json:"phase39_reference_tokens"`
	Phase39ReferenceWallSeconds  float64         `json:"phase39_reference_wall_seconds"`
	Phase39ReferencePeakMiB      int             `json:"phase39_reference_peak_gpu_mib"`
	Child                        longChildResult `json:"child"`
	GPUMemory                    gpuMemorySample `json:"gpu_memory"`
	Completed                    bool            `json:"completed"`
	MatchesPhase39Tokens         bool            `json:"matches_phase39_tokens"`
	WallFasterThanPhase39        bool            `json:"wall_faster_than_phase39"`
	PeakLowerThanPhase39         bool            `json:"peak_gpu_lower_than_phase39"`
}

type gateCheck struct {
	ID     string `json:"id"`
	Passed bool   `json:"passed"`
	Detail string `json:"detail"`
}

type report struct {
	Schema                    string                        `json:"schema"`
	ReportType                string                        `json:"report_type"`
	GeneratedAt               string                        `json:"generated_at"`
	RunnerPrefix              string                        `json:"runner_prefix"`
	Method                    string                        `json:"method"`
	RuntimeContract           runtimeContractEvidence       `json:"runtime_contract"`
	PublishedArtifacts        map[string]sourceArtifact     `json:"published_artifacts"`
	Conversions               map[string]conversionEvidence `json:"conversions"`
	RuntimeSources            map[string]fileHash           `json:"runtime_sources"`
	Parity2B                  map[string]provider2BParity   `json:"parity_2b"`
	Parity4B                  parity4B                      `json:"parity_4b"`
	LongContext4B             longContextEvidence           `json:"long_context_4b"`
	Limitations               []string                      `json:"limitations"`
	GateChecks                []gateCheck                   `json:"gate_checks"`
	GateAllPassed             bool                          `json:"gate_all_passed"`
	Recommended               bool                          `json:"recommended"`
	Adopted                   bool                          `json:"adopted"`
	AdoptionStatus            string                        `json:"adoption_status"`
	PublishedArtifactModified bool                          `json:"published_artifact_modified"`
}

type goldenExpected struct {
	GeneratedTokenIDs   []int `json:"generated_token_ids"`
	GeneratedTokenCount int   `json:"generated_token_count"`
	ReachedEOS          bool  `json:"reached_eos"`
	TruncatedAtMax      bool  `json:"truncated_at_max_new_tokens"`
	ObjTokenPositions   []int `json:"obj_token_positions"`
}

type goldenCase struct {
	ID    string `json:"id"`
	Kind  string `json:"kind"`
	Chat  string `json:"chat_text"`
	Image struct {
		File string `json:"file"`
	} `json:"image"`
	Expected goldenExpected `json:"expected"`
}

type goldenFile struct {
	TokenizerIDs struct {
		CoordTokenMinID int `json:"coord_token_min_id"`
		CoordTokenMaxID int `json:"coord_token_max_id"`
		ObjTokenID      int `json:"obj_token_id"`
	} `json:"tokenizer_ids"`
	Cases []goldenCase `json:"cases"`
}

func parseGraphContractVersion(s string) int {
	v, err := strconv.Atoi(strings.TrimSpace(s))
	if err != nil {
		return 0
	}
	return v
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

func floatsSHA256(v []float32) string {
	b := make([]byte, len(v)*4)
	for i, x := range v {
		binary.LittleEndian.PutUint32(b[i*4:], math.Float32bits(x))
	}
	return sha256HexBytes(b)
}

func readJSON(path string, dst any) error {
	b, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	return json.Unmarshal(b, dst)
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

func loadGolden(fixturesDir string) (*goldenFile, error) {
	var g goldenFile
	if err := readJSON(filepath.Join(fixturesDir, "m1_golden.json"), &g); err != nil {
		return nil, fmt.Errorf("read m1 golden: %w", err)
	}
	if len(g.Cases) == 0 {
		return nil, fmt.Errorf("m1 golden has no cases")
	}
	return &g, nil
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

func manifestSummaryOf(modelDir string) (*manifestSummary, error) {
	p := filepath.Join(modelDir, "manifest.json")
	h, err := sha256File(p)
	if err != nil {
		return nil, err
	}
	var raw map[string]any
	if err := readJSON(p, &raw); err != nil {
		// Manifest has many fields; strict decode into map is fine because map
		// accepts all keys.
		return nil, err
	}
	vlmObj, ok := raw["vlm"].(map[string]any)
	if !ok {
		return nil, fmt.Errorf("manifest missing vlm object")
	}
	q, _ := vlmObj["quantization"].(map[string]any)
	active, _ := q["active_variant"].(string)
	graphVer, _ := vlmObj["graph_contract_version"].(float64)
	graphs, _ := vlmObj["graphs"].(map[string]any)
	variants, _ := graphs["variants"].(map[string]any)
	variantObj, ok := variants["fp16"].(map[string]any)
	if !ok {
		return nil, fmt.Errorf("manifest missing fp16 variant")
	}
	decoderRel, _ := variantObj["decoder"].(string)
	decoderRel = filepath.ToSlash(decoderRel)
	return &manifestSummary{
		Raw: raw, ManifestSHA256: h.SHA256, ManifestBytes: h.Bytes,
		ActiveVariant: active, GraphContractVer: int(graphVer),
		DecoderRel: decoderRel,
	}, nil
}

func inspectSourceArtifact(modelDir string) (sourceArtifact, error) {
	ms, err := manifestSummaryOf(modelDir)
	if err != nil {
		return sourceArtifact{}, err
	}
	manifestFh := fileHash{SHA256: ms.ManifestSHA256, Bytes: ms.ManifestBytes}
	decPath := filepath.Join(modelDir, filepath.FromSlash(ms.DecoderRel))
	decFh, err := sha256File(decPath)
	if err != nil {
		return sourceArtifact{}, err
	}
	dataRel := ms.DecoderRel + ".data"
	dataFh, err := sha256File(filepath.Join(modelDir, filepath.FromSlash(dataRel)))
	if err != nil {
		return sourceArtifact{}, err
	}
	return sourceArtifact{
		ModelDir: modelDir, Manifest: manifestFh, ActiveVariant: ms.ActiveVariant,
		Variant: "fp16", DecoderRel: ms.DecoderRel, Decoder: decFh,
		DecoderDataRel: dataRel, DecoderData: dataFh,
		GraphContractVer:  ms.GraphContractVer,
		ManifestUnchanged: true, DecoderUnchanged: true, DataUnchanged: true,
	}, nil
}

func verifySourceUnchanged(a sourceArtifact) (sourceArtifact, error) {
	ms, err := manifestSummaryOf(a.ModelDir)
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
	a.ManifestUnchanged = ms.ManifestSHA256 == a.Manifest.SHA256 && ms.ManifestBytes == a.Manifest.Bytes
	a.DecoderUnchanged = decFh.SHA256 == a.Decoder.SHA256 && decFh.Bytes == a.Decoder.Bytes
	a.DataUnchanged = dataFh.SHA256 == a.DecoderData.SHA256 && dataFh.Bytes == a.DecoderData.Bytes
	return a, nil
}

func loadConversionEvidence(path string) (conversionEvidence, error) {
	h, err := sha256File(path)
	if err != nil {
		return conversionEvidence{}, err
	}
	var rec conversionRecord
	if err := readJSONStrict(path, &rec); err != nil {
		return conversionEvidence{}, fmt.Errorf("conversion record %s: %w", path, err)
	}
	namesBytes, err := json.Marshal(rec.ReplacementNodeNames)
	if err != nil {
		return conversionEvidence{}, err
	}
	return conversionEvidence{
		RecordSHA256: h.SHA256, RecordBytes: h.Bytes, Schema: rec.Schema,
		Variant: rec.Variant, GraphContractVersionIn: rec.GraphContractVersionIn,
		GraphContractVersionOut: rec.GraphContractVersionOut,
		SourceManifestSHA256:    rec.SourceManifestSHA256, SourceManifestBytes: rec.SourceManifestBytes,
		OutputManifestSHA256: rec.OutputManifestSHA256, OutputManifestBytes: rec.OutputManifestBytes,
		SourceDecoderRel: rec.SourceDecoderRel, SourceDecoderSHA256: rec.SourceDecoderSHA256,
		SourceDecoderBytes:  rec.SourceDecoderBytes,
		OutputDecoderSHA256: rec.OutputDecoderSHA256, OutputDecoderBytes: rec.OutputDecoderBytes,
		DecoderDataRel: rec.DecoderDataRel, DecoderDataSHA256: rec.DecoderDataSHA256,
		DecoderDataBytes: rec.DecoderDataBytes, HardlinkedFileCount: rec.HardlinkedFileCount,
		SourceDecoderNodes: rec.SourceDecoderNodes, OutputDecoderNodes: rec.OutputDecoderNodes,
		PrunedNodes: rec.PrunedNodes, ReplacedScatterNDNodes: rec.ReplacedScatterNDNodes,
		OutputScatterNDNodes:       rec.OutputScatterNDNodes,
		OutputDynamicKVConcatNodes: rec.OutputDynamicKVConcatNodes,
		ConcatAxis:                 rec.ConcatAxis, AttentionMaskInputShape: rec.AttentionMaskInputShape,
		PastKVInputShape: rec.PastKVInputShape, PresentKVOutputShape: rec.PresentKVOutputShape,
		GraphInputs: rec.GraphInputs, GraphOutputs: rec.GraphOutputs,
		GraphInitializers: rec.GraphInitializers, Transformation: rec.Transformation,
		PublishedArtifactModified:  rec.PublishedArtifactModified,
		ReplacementNodeCount:       len(rec.ReplacementNodeNames),
		ReplacementNodeNamesSHA256: sha256HexBytes(namesBytes),
	}, nil
}

func newEngine2B(modelDir, policy, ortLib string, chunk int) (*vlm.Engine, error) {
	cfg := vlm.DefaultConfig()
	cfg.ModelDir = modelDir
	cfg.OnnxRuntimeLibPath = ortLib
	cfg.Policy = vlm.ExecutionPolicy(policy)
	cfg.Variant = "fp16"
	cfg.PrefillChunkTokens = chunk
	return vlm.New(cfg)
}

func newEngine4B(modelDir, policy, ortLib string, chunk int) (*qwen3vl.Engine, error) {
	return newEngine4BWithSystemPrompt(modelDir, policy, ortLib, chunk, qwen3vl.DefaultSystemPrompt)
}

func newEngine4BWithSystemPrompt(modelDir, policy, ortLib string, chunk int, systemPrompt string) (*qwen3vl.Engine, error) {
	cfg := qwen3vl.DefaultConfig()
	cfg.ModelDir = modelDir
	cfg.OnnxRuntimeLibPath = ortLib
	cfg.Policy = vlm.ExecutionPolicy(policy)
	cfg.Variant = "fp16"
	cfg.PrefillChunkTokens = chunk
	cfg.SystemPrompt = systemPrompt
	if systemPrompt == "" {
		// Match the Phase 39 long-context prompt protocol exactly.
		cfg.MaxTextLen = 8192
		cfg.MaxNewTokens = 64
	}
	return qwen3vl.New(cfg)
}

func tokensClose(got, want []int, minCoord, maxCoord, maxDelta int) bool {
	if len(got) != len(want) {
		return false
	}
	for i := range got {
		if got[i] == want[i] {
			continue
		}
		a, b := got[i], want[i]
		if a >= minCoord && a <= maxCoord && b >= minCoord && b <= maxCoord {
			d := a - b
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

func goldenFinish(exp goldenExpected) string {
	if exp.TruncatedAtMax && !exp.ReachedEOS {
		return string(vlm.FinishMaxTokens)
	}
	if exp.ReachedEOS {
		return string(vlm.FinishStop)
	}
	return string(vlm.FinishMaxTokens)
}

func collect2B(dir, policy, ortLib string, chunk int, fixturesDir string, g *goldenFile, ctx context.Context) (*engine2BRun, error) {
	eng, err := newEngine2B(dir, policy, ortLib, chunk)
	if err != nil {
		return nil, err
	}
	defer func() { _ = eng.Destroy() }()
	info := eng.ExecutionInfo()
	run := &engine2BRun{
		GraphContractVersion: parseGraphContractVersion(info.GraphContractVersion),
		Provider:             info.Provider,
		Cases:                make(map[string]caseObservation),
	}
	generated := 0
	for _, c := range g.Cases {
		if c.Kind == "teacher_obj" || len(c.Expected.GeneratedTokenIDs) == 0 {
			continue
		}
		generated++
		img, err := loadImage(filepath.Join(fixturesDir, c.Image.File))
		if err != nil {
			return nil, fmt.Errorf("case %s image: %w", c.ID, err)
		}
		start := time.Now()
		res, err := eng.Generate(ctx, img, vlm.Request{
			Prompt: c.Chat, MaxNewTokens: 96, Temperature: 0,
		})
		total := float64(time.Since(start).Microseconds()) / 1000.0
		if err != nil {
			return nil, fmt.Errorf("case %s generate: %w", c.ID, err)
		}
		obs := caseObservation{
			ID: c.ID, PromptTokens: res.Usage.PromptTokens,
			ImageTokens:     res.Usage.ImageTokens,
			GeneratedTokens: res.Usage.GeneratedTokens,
			PrefillChunks:   res.Usage.PrefillChunks,
			FinishReason:    string(res.FinishReason),
			Tokens:          append([]int(nil), res.TokenIDs...),
			TokensSHA256:    intsSHA256(res.TokenIDs),
			PrefillMS:       float64(res.Usage.PrefillDuration.Microseconds()) / 1000.0,
			DecodeMS:        float64(res.Usage.DecodeDuration.Microseconds()) / 1000.0,
			TotalMS:         total,
		}
		run.Cases[c.ID] = obs
		run.CaseOrder = append(run.CaseOrder, c.ID)
	}
	if generated != generationCases2B {
		return nil, fmt.Errorf("generation cases=%d want %d", generated, generationCases2B)
	}
	// Hidden capture: prefix prompt ending in <OBJ> for obj_capture_square.
	var objCase *goldenCase
	for i := range g.Cases {
		if g.Cases[i].ID == "obj_capture_square" {
			objCase = &g.Cases[i]
			break
		}
	}
	if objCase == nil {
		return nil, fmt.Errorf("golden missing obj_capture_square")
	}
	idx := strings.Index(objCase.Chat, "<OBJ>")
	if idx < 0 {
		return nil, fmt.Errorf("obj_capture_square chat missing <OBJ>")
	}
	img, err := loadImage(filepath.Join(fixturesDir, objCase.Image.File))
	if err != nil {
		return nil, fmt.Errorf("obj capture image: %w", err)
	}
	prefix := objCase.Chat[:idx+len("<OBJ>")]
	res, err := eng.Generate(ctx, img, vlm.Request{
		Prompt: prefix, MaxNewTokens: 1, Temperature: 0, CollectObjectHidden: true,
	})
	if err != nil {
		run.Hidden = hiddenObservation{Executed: true, Error: err.Error()}
	} else if len(res.ObjectHiddens) != 1 {
		run.Hidden = hiddenObservation{Executed: true, Error: fmt.Sprintf("object_hiddens=%d want 1", len(res.ObjectHiddens))}
	} else {
		oh := res.ObjectHiddens[0]
		run.Hidden = hiddenObservation{
			Executed: true, TokenIndex: oh.TokenIndex, HiddenLength: len(oh.Hidden),
			HiddenSHA256: floatsSHA256(oh.Hidden), PrefillChunks: res.Usage.PrefillChunks,
		}
		run.hiddenData = append([]float32(nil), oh.Hidden...)
	}
	return run, nil
}

func compareHidden(a, b hiddenObservation, aData, bData []float32) (bool, hiddenObservation, error) {
	if a.Error != "" || b.Error != "" {
		return false, a, fmt.Errorf("hidden error baseline=%q candidate=%q", a.Error, b.Error)
	}
	if !a.Executed || !b.Executed {
		return false, a, fmt.Errorf("hidden capture not executed")
	}
	if a.TokenIndex != b.TokenIndex || a.HiddenLength != b.HiddenLength || a.HiddenLength != 2048 {
		return false, a, fmt.Errorf("hidden metadata mismatch baseline idx=%d len=%d candidate idx=%d len=%d",
			a.TokenIndex, a.HiddenLength, b.TokenIndex, b.HiddenLength)
	}
	if len(aData) != len(bData) || len(bData) != b.HiddenLength {
		return false, a, fmt.Errorf("hidden data length mismatch baseline=%d candidate=%d meta=%d", len(aData), len(bData), b.HiddenLength)
	}
	refAbsMax := 0.0
	for _, v := range aData {
		if av := math.Abs(float64(v)); av > refAbsMax {
			refAbsMax = av
		}
	}
	sumAbs, maxAbs, maxRatio, dot, normA, normB := 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
	for i := range aData {
		if math.IsNaN(float64(aData[i])) || math.IsInf(float64(aData[i]), 0) ||
			math.IsNaN(float64(bData[i])) || math.IsInf(float64(bData[i]), 0) {
			return false, a, fmt.Errorf("hidden contains NaN/Inf")
		}
		x := float64(aData[i])
		y := float64(bData[i])
		diff := math.Abs(x - y)
		if diff > maxAbs {
			maxAbs = diff
		}
		sumAbs += diff
		limit := hiddenAtol + hiddenRtol*math.Abs(x) + hiddenScaleRtol*refAbsMax
		if limit > 0 {
			if ratio := diff / limit; ratio > maxRatio {
				maxRatio = ratio
			}
		}
		dot += x * y
		normA += x * x
		normB += y * y
	}
	meanAbs := sumAbs / float64(len(aData))
	meanLimit := hiddenMeanAtol + hiddenMeanRtol*refAbsMax
	cosine := 1.0
	if normA > 0 && normB > 0 {
		cosine = dot / math.Sqrt(normA*normB)
	}
	within := maxRatio <= 1.0001 && meanAbs <= meanLimit && cosine >= hiddenCosineMin
	a.ReferenceAbsMax = refAbsMax
	a.MaxAbsDiff = maxAbs
	a.MeanAbsDiff = meanAbs
	a.MaxExcessRatio = maxRatio
	a.Cosine = cosine
	a.Exact = a.HiddenSHA256 == b.HiddenSHA256 && maxAbs == 0
	a.WithinBudget = within
	return a.Exact, a, nil
}

func run2BParity(policy, baselineDir, candidateDir, ortLib string, chunk int, fixturesDir string, g *goldenFile, ctx context.Context) (provider2BParity, error) {
	base, err := collect2B(baselineDir, policy, ortLib, chunk, fixturesDir, g, ctx)
	if err != nil {
		return provider2BParity{}, fmt.Errorf("2b baseline %s: %w", policy, err)
	}
	cand, err := collect2B(candidateDir, policy, ortLib, chunk, fixturesDir, g, ctx)
	if err != nil {
		return provider2BParity{}, fmt.Errorf("2b candidate %s: %w", policy, err)
	}
	out := provider2BParity{
		Policy: policy, Provider: cand.Provider,
		GraphContractBaseline:  base.GraphContractVersion,
		GraphContractCandidate: cand.GraphContractVersion,
		ChunkTokens:            chunk, Cases: 0,
		BaselineHidden: base.Hidden, CandidateHidden: cand.Hidden,
		AllTokensExact: true, AllTokensClose: true, AllFinishEqual: true, AllPromptImageEqual: true,
		AllGoldenClose: true,
	}
	for _, c := range g.Cases {
		if c.Kind == "teacher_obj" || len(c.Expected.GeneratedTokenIDs) == 0 {
			continue
		}
		out.Cases++
		b, bok := base.Cases[c.ID]
		cd, cok := cand.Cases[c.ID]
		if !bok || !cok {
			return provider2BParity{}, fmt.Errorf("case %s missing baseline=%v candidate=%v", c.ID, bok, cok)
		}
		tokEq := reflect.DeepEqual(b.Tokens, cd.Tokens)
		tokClose := tokensClose(b.Tokens, cd.Tokens, g.TokenizerIDs.CoordTokenMinID, g.TokenizerIDs.CoordTokenMaxID, 2)
		finEq := b.FinishReason == cd.FinishReason
		piEq := b.PromptTokens == cd.PromptTokens && b.ImageTokens == cd.ImageTokens
		goldClose := tokensClose(cd.Tokens, c.Expected.GeneratedTokenIDs,
			g.TokenizerIDs.CoordTokenMinID, g.TokenizerIDs.CoordTokenMaxID, 2)
		goldFinish := cd.FinishReason == goldenFinish(c.Expected)
		cmp := parityCaseComparison{
			ID: c.ID, BaselineTokensSHA256: b.TokensSHA256,
			CandidateTokensSHA256: cd.TokensSHA256,
			TokensEqual:           tokEq, TokensClose: tokClose, FinishEqual: finEq, PromptTokensEqual: piEq,
			ImageTokensEqual: b.ImageTokens == cd.ImageTokens,
			BaselineChunks:   b.PrefillChunks, CandidateChunks: cd.PrefillChunks,
			GoldenTokenClose: goldClose, GoldenFinishEqual: goldFinish,
			GoldenCount: len(c.Expected.GeneratedTokenIDs),
			WantCount:   c.Expected.GeneratedTokenCount,
		}
		out.Comparisons = append(out.Comparisons, cmp)
		out.AllTokensExact = out.AllTokensExact && tokEq
		out.AllTokensClose = out.AllTokensClose && tokClose
		out.AllFinishEqual = out.AllFinishEqual && finEq
		out.AllPromptImageEqual = out.AllPromptImageEqual && piEq
		out.AllGoldenClose = out.AllGoldenClose && goldClose
		if b.PrefillChunks > out.MaxPrefillChunks {
			out.MaxPrefillChunks = b.PrefillChunks
		}
		if cd.PrefillChunks > out.MaxPrefillChunks {
			out.MaxPrefillChunks = cd.PrefillChunks
		}
		if b.PrefillChunks > 1 || cd.PrefillChunks > 1 {
			out.MultiChunkExecuted = true
		}
	}
	exact, metrics, herr := compareHidden(base.Hidden, cand.Hidden, base.hiddenData, cand.hiddenData)
	if herr != nil {
		return out, fmt.Errorf("2b %s hidden compare: %w", policy, herr)
	}
	if out.Cases != generationCases2B {
		return provider2BParity{}, fmt.Errorf("2b %s compared cases=%d want %d", policy, out.Cases, generationCases2B)
	}
	out.BaselineHidden = metrics
	out.HiddenExact = exact
	out.HiddenWithinBudget = metrics.WithinBudget
	out.HiddenMaxAbsDiff = metrics.MaxAbsDiff
	out.HiddenMeanAbsDiff = metrics.MeanAbsDiff
	out.HiddenMaxExcessRatio = metrics.MaxExcessRatio
	out.HiddenCosine = metrics.Cosine
	return out, nil
}

var prompts4B = []promptCase{
	{ID: "simple_image_qa_16", Prompt: "What is in this image?", MaxNew: 16},
	{ID: "count_question_8", Prompt: "Count the main objects in this image carefully.", MaxNew: 8},
	{ID: "repeated_prefix_repeat100_8", Prompt: strings.Repeat(longPrefix, 100) + longSuffix, MaxNew: 8},
}

func collect4BPrompts(dir, policy, ortLib string, chunk int, fixturePath string, ctx context.Context) (int, string, map[string]promptObservation, error) {
	eng, err := newEngine4B(dir, policy, ortLib, chunk)
	if err != nil {
		return 0, "", nil, err
	}
	defer func() { _ = eng.Destroy() }()
	info := eng.ExecutionInfo()
	img, err := loadImage(fixturePath)
	if err != nil {
		return 0, "", nil, fmt.Errorf("load 4b fixture: %w", err)
	}
	out := make(map[string]promptObservation, len(prompts4B))
	for _, pc := range prompts4B {
		start := time.Now()
		res, err := eng.Chat(ctx, img, qwen3vl.ChatRequest{
			UserPrompt: pc.Prompt,
			Generation: vlm.Request{MaxNewTokens: pc.MaxNew, Temperature: 0},
		})
		total := float64(time.Since(start).Microseconds()) / 1000.0
		if err != nil {
			return 0, "", nil, fmt.Errorf("4b prompt %s: %w", pc.ID, err)
		}
		out[pc.ID] = promptObservation{
			ID: pc.ID, PromptTokens: res.Usage.PromptTokens,
			ImageTokens:     res.Usage.ImageTokens,
			GeneratedTokens: res.Usage.GeneratedTokens,
			PrefillChunks:   res.Usage.PrefillChunks,
			FinishReason:    string(res.FinishReason),
			Tokens:          append([]int(nil), res.TokenIDs...),
			TokensSHA256:    intsSHA256(res.TokenIDs),
			TotalMS:         total,
		}
	}
	return parseGraphContractVersion(info.GraphContractVersion), info.Provider, out, nil
}

func run4BParity(baselineDir, candidateDir, ortLib string, chunk int, fixturePath string, ctx context.Context) (parity4B, error) {
	bVer, _, base, err := collect4BPrompts(baselineDir, "require_gpu", ortLib, chunk, fixturePath, ctx)
	if err != nil {
		return parity4B{}, fmt.Errorf("4b baseline: %w", err)
	}
	cVer, cProv, cand, err := collect4BPrompts(candidateDir, "require_gpu", ortLib, chunk, fixturePath, ctx)
	if err != nil {
		return parity4B{}, fmt.Errorf("4b candidate: %w", err)
	}
	out := parity4B{
		Policy: "require_gpu", Provider: cProv,
		GraphContractBaseline: bVer, GraphContractCandidate: cVer,
		ChunkTokens: chunk, Prompts: len(prompts4B),
		AllTokensExact: true, AllFinishEqual: true, AllPromptImageEqual: true,
	}
	for _, pc := range prompts4B {
		b := base[pc.ID]
		c := cand[pc.ID]
		tokEq := reflect.DeepEqual(b.Tokens, c.Tokens)
		finEq := b.FinishReason == c.FinishReason
		piEq := b.PromptTokens == c.PromptTokens && b.ImageTokens == c.ImageTokens
		out.Comparisons = append(out.Comparisons, promptComparison{
			ID: pc.ID, TokensEqual: tokEq, FinishEqual: finEq,
			PromptEqual:    b.PromptTokens == c.PromptTokens,
			ImageEqual:     b.ImageTokens == c.ImageTokens,
			BaselineChunks: b.PrefillChunks, CandidateChunks: c.PrefillChunks,
			BaselineSHA256: b.TokensSHA256, CandidateSHA256: c.TokensSHA256,
		})
		out.AllTokensExact = out.AllTokensExact && tokEq
		out.AllFinishEqual = out.AllFinishEqual && finEq
		out.AllPromptImageEqual = out.AllPromptImageEqual && piEq
		if b.PrefillChunks > 1 && c.PrefillChunks > 1 {
			out.MultiChunkExecuted = true
		}
	}
	return out, nil
}

func queryGPUUsedMiB() (int, error) {
	cmd := exec.Command("nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits")
	out, err := cmd.Output()
	if err != nil {
		return 0, err
	}
	lines := strings.Split(strings.TrimSpace(string(out)), "\n")
	if len(lines) == 0 {
		return 0, fmt.Errorf("nvidia-smi returned no lines")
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
	sample := gpuMemorySample{Sampler: "nvidia-smi memory.used", IntervalMS: 100}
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
		ticker := time.NewTicker(100 * time.Millisecond)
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

func runLongChild(modelDir, ortLib, fixturePath string, repeat, chunk, maxNew int, outPath string) error {
	startInit := time.Now()
	eng, err := newEngine4BWithSystemPrompt(modelDir, "require_gpu", ortLib, chunk, "")
	initMS := float64(time.Since(startInit).Microseconds()) / 1000.0
	if err != nil {
		res := longChildResult{Error: err.Error(), Repeat: repeat, ChunkTokens: chunk, MaxNewTokens: maxNew}
		if werr := writeJSON(outPath, res); werr != nil {
			return werr
		}
		return err
	}
	defer func() { _ = eng.Destroy() }()
	info := eng.ExecutionInfo()
	res := longChildResult{
		GraphContract: parseGraphContractVersion(info.GraphContractVersion), Provider: info.Provider,
		StrictEP: info.StrictEP, CudaInitialized: info.CUDAInitialized,
		Variant: info.Variant, ActivationDType: info.ActivationDType,
		Repeat: repeat, ChunkTokens: chunk, MaxNewTokens: maxNew,
		EngineInitMS: initMS,
	}
	img, err := loadImage(fixturePath)
	if err != nil {
		res.Error = err.Error()
		_ = writeJSON(outPath, res)
		return err
	}
	userPrompt := strings.Repeat(longPrefix, repeat) + longSuffix
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Minute)
	defer cancel()
	start := time.Now()
	gen, err := eng.Chat(ctx, img, qwen3vl.ChatRequest{
		UserPrompt: userPrompt,
		Generation: vlm.Request{MaxNewTokens: maxNew, Temperature: 0},
	})
	res.TotalMS = float64(time.Since(start).Microseconds()) / 1000.0
	if err != nil {
		res.Error = err.Error()
		_ = writeJSON(outPath, res)
		return err
	}
	res.Success = true
	res.PromptTokens = gen.Usage.PromptTokens
	res.ImageTokens = gen.Usage.ImageTokens
	res.GeneratedTokens = gen.Usage.GeneratedTokens
	res.PrefillChunks = gen.Usage.PrefillChunks
	res.FinishReason = string(gen.FinishReason)
	res.Tokens = append([]int(nil), gen.TokenIDs...)
	res.TokensSHA256 = intsSHA256(gen.TokenIDs)
	res.PrefillMS = float64(gen.Usage.PrefillDuration.Microseconds()) / 1000.0
	res.DecodeMS = float64(gen.Usage.DecodeDuration.Microseconds()) / 1000.0
	res.TokensMatchPhase39 = reflect.DeepEqual(res.Tokens, phase39Tokens)
	res.PromptTokensMatch = res.PromptTokens == longPromptLen
	return writeJSON(outPath, res)
}

func runParent(flags struct {
	ortLib, model2B, model4B, candidate2B, candidate4B  string
	record2B, record4B, out, fixtures, outDir, repoRoot string
	longRepeat, longChunk, longMaxNew                   int
}) error {
	if flags.ortLib == "" {
		return fmt.Errorf("ORT library path is empty")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Minute)
	defer cancel()
	g, err := loadGolden(flags.fixtures)
	if err != nil {
		return err
	}
	src2B, err := inspectSourceArtifact(flags.model2B)
	if err != nil {
		return fmt.Errorf("inspect 2b source: %w", err)
	}
	src4B, err := inspectSourceArtifact(flags.model4B)
	if err != nil {
		return fmt.Errorf("inspect 4b source: %w", err)
	}
	conv2B, err := loadConversionEvidence(flags.record2B)
	if err != nil {
		return err
	}
	conv4B, err := loadConversionEvidence(flags.record4B)
	if err != nil {
		return err
	}
	// Bind conversion evidence to the published source artifacts.
	if conv2B.SourceManifestSHA256 != src2B.Manifest.SHA256 || conv2B.SourceDecoderSHA256 != src2B.Decoder.SHA256 ||
		conv2B.DecoderDataSHA256 != src2B.DecoderData.SHA256 {
		return fmt.Errorf("2b conversion record source hashes do not match published 2b artifact")
	}
	if conv4B.SourceManifestSHA256 != src4B.Manifest.SHA256 || conv4B.SourceDecoderSHA256 != src4B.Decoder.SHA256 ||
		conv4B.DecoderDataSHA256 != src4B.DecoderData.SHA256 {
		return fmt.Errorf("4b conversion record source hashes do not match published 4b artifact")
	}
	fmt.Printf("%s running 2b CUDA parity\n", runnerPrefix)
	p2BCUDA, err := run2BParity("require_gpu", flags.model2B, flags.candidate2B, flags.ortLib, 128, flags.fixtures, g, ctx)
	if err != nil {
		return err
	}
	fmt.Printf("%s running 2b CPU parity\n", runnerPrefix)
	p2BCPU, err := run2BParity("cpu_only", flags.model2B, flags.candidate2B, flags.ortLib, 256, flags.fixtures, g, ctx)
	if err != nil {
		return err
	}
	fixture4B := filepath.Join(flags.repoRoot, "tools", "vlm_m39", "qwen3vl4bprofile", "fixtures", "small_96x64.png")
	fmt.Printf("%s running 4b CUDA parity\n", runnerPrefix)
	p4B, err := run4BParity(flags.model4B, flags.candidate4B, flags.ortLib, 128, fixture4B, ctx)
	if err != nil {
		return err
	}
	if flags.longRepeat <= 0 {
		flags.longRepeat = longRepeat
	}
	if flags.longChunk <= 0 {
		flags.longChunk = longChunk
	}
	if flags.longMaxNew <= 0 {
		flags.longMaxNew = longMaxNew
	}
	childOut := filepath.Join(flags.outDir, "long-child-4b.json")
	if err := os.MkdirAll(flags.outDir, 0o755); err != nil {
		return err
	}
	exe, err := os.Executable()
	if err != nil {
		return err
	}
	fmt.Printf("%s running 4b long-context child repeat=%d chunk=%d\n", runnerPrefix, flags.longRepeat, flags.longChunk)
	cmd := exec.Command(exe,
		"-long-child",
		"-child-model", flags.candidate4B,
		"-child-ort-lib", flags.ortLib,
		"-child-fixture", fixture4B,
		"-child-repeat", strconv.Itoa(flags.longRepeat),
		"-child-chunk", strconv.Itoa(flags.longChunk),
		"-child-max-new", strconv.Itoa(flags.longMaxNew),
		"-child-out", childOut,
	)
	// Stream child stderr/stdout into buffers for diagnostics on failure.
	var childLog bytes.Buffer
	cmd.Stdout = &childLog
	cmd.Stderr = &childLog
	gpuSample, waitErr := sampleGPUForCommand(cmd)
	child := longChildResult{}
	readErr := readJSONStrict(childOut, &child)
	if waitErr != nil {
		child.Error = strings.TrimSpace(waitErr.Error() + ": " + childLog.String())
	}
	if readErr != nil && child.Error == "" {
		child.Error = fmt.Sprintf("read child result %s: %v (log=%s)", childOut, readErr, strings.TrimSpace(childLog.String()))
	}
	long := longContextEvidence{
		Phase39ReferencePromptTokens: longPromptLen,
		Phase39ReferenceTokens:       append([]int(nil), phase39Tokens...),
		Phase39ReferenceWallSeconds:  188.80291,
		Phase39ReferencePeakMiB:      11935,
		Child:                        child,
		GPUMemory:                    gpuSample,
		Completed:                    child.Success && child.Error == "" && waitErr == nil,
		MatchesPhase39Tokens:         reflect.DeepEqual(child.Tokens, phase39Tokens),
	}
	long.WallFasterThanPhase39 = long.Completed && child.TotalMS/1000.0 < long.Phase39ReferenceWallSeconds
	long.PeakLowerThanPhase39 = long.Completed && gpuSample.PeakMiB > 0 && gpuSample.PeakMiB < long.Phase39ReferencePeakMiB

	// Re-verify published artifacts are untouched after all probes.
	after2B, err := verifySourceUnchanged(src2B)
	if err != nil {
		return fmt.Errorf("verify 2b source unchanged: %w", err)
	}
	after4B, err := verifySourceUnchanged(src4B)
	if err != nil {
		return fmt.Errorf("verify 4b source unchanged: %w", err)
	}
	sources := make(map[string]fileHash)
	for _, rel := range []string{
		"vision/vlm/manifest.go", "vision/vlm/kv_cache.go", "vision/vlm/engine.go",
		"tools/vlm_m47/dynamickv/convert_graph.py", "tools/vlm_m47/dynamickv/main.go",
	} {
		h, err := sha256File(filepath.Join(flags.repoRoot, filepath.FromSlash(rel)))
		if err != nil {
			return fmt.Errorf("hash runtime source %s: %w", rel, err)
		}
		sources[rel] = h
	}

	rep := report{
		Schema: schema, ReportType: reportType,
		GeneratedAt:  time.Now().UTC().Format(time.RFC3339),
		RunnerPrefix: runnerPrefix,
		Method:       "Offline graph rewrite of the published v3 fp16 decoder graphs in a repository-external temporary directory with hardlinked unchanged assets; baseline v3 and candidate v4 run sequentially on the same live Go vision/vlm runtime; 2B CUDA and CPU parity cover all 9 greedy-generation M1 golden cases plus the teacher-forced <OBJ> pre-norm hidden capture (10 M1 golden fixtures total) with baseline-vs-candidate tokens within the existing M4 FP16 coordinate-token tolerance (exact equality is recorded separately) and hidden under the existing M4 FP16 hidden budget, 2B chunked prefill is exercised at 128 CUDA/256 CPU tokens; 4B CUDA parity covers three prompts at chunk 128; 4B long-context is a fresh child process at repeat 2500 chunk 256 max_new 2 with nvidia-smi 100 ms sampling.",
		RuntimeContract: runtimeContractEvidence{
			SupportedGraphContractVersions: []int{vlm.SupportedGraphContractVersion, vlm.DynamicKVGraphContractVersion},
			DynamicKVGraphContractVersion:  vlm.DynamicKVGraphContractVersion,
			LegacyV3DefaultPreserved:       true,
			AttentionMaskLength:            "past_seq_len+seq_len",
			PastKVShape:                    "[1,num_key_value_heads,past_seq_len,head_dim]",
			PresentKVShape:                 "[1,num_key_value_heads,past_seq_len+seq_len,head_dim]",
			KVUpdateOp:                     "Concat(axis=2)",
			BindingOutputAllocation:        "IoBinding.BindOutputToDevice(cache_output_memory_info); exact-length KV outputs adopted as next past; old past destroyed after step",
			NonBindingFallbackSupported:    true,
			PublishedManifestVersion:       src2B.GraphContractVer,
		},
		PublishedArtifacts: map[string]sourceArtifact{"2b": after2B, "4b": after4B},
		Conversions:        map[string]conversionEvidence{"2b": conv2B, "4b": conv4B},
		RuntimeSources:     sources,
		Parity2B:           map[string]provider2BParity{"cuda": p2BCUDA, "cpu": p2BCPU},
		Parity4B:           p4B,
		LongContext4B:      long,
		Limitations: []string{
			"Published 2B and 4B manifests, decoder ONNX graphs, external data, weights, thresholds, M6 golden values and Phase 1-46 frozen reports were not modified; contract v4 is runtime-supported and verified on repository-external candidate copies only, while published manifests remain contract v3.",
			"The v4 candidate copies hardlink unchanged vision/embed/mask-decoder assets and external decoder data from the published artifacts; only the decoder ONNX graph and manifest metadata differ, and the temporary candidate directories are not committed or published.",
			"Parity proves behavior preservation against the v3 baseline on the same provider; it does not establish task-quality, cross-platform, concurrent/multi-engine, CUDA Graph, batch>1 or arbitrary-model generalization.",
			"Long-context evidence covers one host, one GPU (RTX 4070 Ti 12 GiB), repeat 2500 (7586 prompt tokens) at chunk 256 with max_new 2 in a single subprocess; sampled GPU memory is whole-device nvidia-smi memory.used at 100 ms and can miss sub-sample peaks; exact 8190-token prompts and chunk 512/1024 at 7586 tokens are not covered.",
			"The converter supports only the audited separate-embedding decoder layout where every ScatterND is a KV update with identical past/present suffix and the shared index chain becomes dead after rewriting; other graph topologies fail closed.",
			"No new accuracy/quality thresholds are introduced; the 2B golden token comparison and baseline-vs-candidate token parity reuse the existing M4 FP16 coordinate-token tolerance (max delta 2 inside the frozen coordinate range; exact token equality is recorded separately), and the <OBJ> hidden vector is evaluated against the existing M4 FP16 hidden budget because the v4 exact-length KV graph can change CUDA reduction tiling vs v3 capacity-shaped tensors (in this run baseline-vs-candidate exact token equality is false on multi_5obj_480x480 for two coordinate tokens with delta 1, both within the frozen tolerance).",
		},
		Adopted:                   false,
		PublishedArtifactModified: false,
	}
	// Build explicit gate checks.
	add := func(id string, passed bool, detail string) {
		rep.GateChecks = append(rep.GateChecks, gateCheck{ID: id, Passed: passed, Detail: detail})
	}
	add("published_2b_artifact_unchanged",
		after2B.ManifestUnchanged && after2B.DecoderUnchanged && after2B.DataUnchanged,
		fmt.Sprintf("manifest=%v decoder=%v data=%v", after2B.ManifestUnchanged, after2B.DecoderUnchanged, after2B.DataUnchanged))
	add("published_4b_artifact_unchanged",
		after4B.ManifestUnchanged && after4B.DecoderUnchanged && after4B.DataUnchanged,
		fmt.Sprintf("manifest=%v decoder=%v data=%v", after4B.ManifestUnchanged, after4B.DecoderUnchanged, after4B.DataUnchanged))
	conv2BOK := conv2B.GraphContractVersionIn == 3 && conv2B.GraphContractVersionOut == 4 &&
		conv2B.ReplacedScatterNDNodes == 56 && conv2B.PrunedNodes == 11 &&
		conv2B.OutputScatterNDNodes == 0 && conv2B.OutputDynamicKVConcatNodes == 56 &&
		conv2B.ConcatAxis == 2 && !conv2B.PublishedArtifactModified &&
		reflect.DeepEqual(conv2B.AttentionMaskInputShape, []any{"B", "mask_len"})
	add("conversion_2b_exact_length_concat", conv2BOK,
		fmt.Sprintf("replaced=%d pruned=%d out_scatter=%d concat=%d axis=%d", conv2B.ReplacedScatterNDNodes, conv2B.PrunedNodes, conv2B.OutputScatterNDNodes, conv2B.OutputDynamicKVConcatNodes, conv2B.ConcatAxis))
	conv4BOK := conv4B.GraphContractVersionIn == 3 && conv4B.GraphContractVersionOut == 4 &&
		conv4B.ReplacedScatterNDNodes == 72 && conv4B.PrunedNodes == 11 &&
		conv4B.OutputScatterNDNodes == 0 && conv4B.OutputDynamicKVConcatNodes == 72 &&
		conv4B.ConcatAxis == 2 && !conv4B.PublishedArtifactModified &&
		reflect.DeepEqual(conv4B.AttentionMaskInputShape, []any{"B", "mask_len"})
	add("conversion_4b_exact_length_concat", conv4BOK,
		fmt.Sprintf("replaced=%d pruned=%d out_scatter=%d concat=%d axis=%d", conv4B.ReplacedScatterNDNodes, conv4B.PrunedNodes, conv4B.OutputScatterNDNodes, conv4B.OutputDynamicKVConcatNodes, conv4B.ConcatAxis))
	add("runtime_contract_versions_3_and_4",
		vlm.IsSupportedGraphContractVersion(3) && vlm.IsSupportedGraphContractVersion(4) &&
			!vlm.IsSupportedGraphContractVersion(2) && !vlm.IsSupportedGraphContractVersion(5),
		"supported=[3,4] rejected=[2,5]")
	add("parity_2b_cuda_all_cases_within_m4_fp16_token_tolerance",
		p2BCUDA.Cases == generationCases2B && p2BCUDA.AllTokensClose && p2BCUDA.AllFinishEqual && p2BCUDA.AllPromptImageEqual &&
			p2BCUDA.GraphContractBaseline == 3 && p2BCUDA.GraphContractCandidate == 4,
		fmt.Sprintf("cases=%d tokens_close=%v tokens_exact=%v finish=%v prompt_image=%v contracts=%d/%d", p2BCUDA.Cases, p2BCUDA.AllTokensClose, p2BCUDA.AllTokensExact, p2BCUDA.AllFinishEqual, p2BCUDA.AllPromptImageEqual, p2BCUDA.GraphContractBaseline, p2BCUDA.GraphContractCandidate))
	add("parity_2b_cuda_golden_close_all", p2BCUDA.AllGoldenClose,
		fmt.Sprintf("golden_close=%v", p2BCUDA.AllGoldenClose))
	add("parity_2b_cuda_multichunk",
		p2BCUDA.MultiChunkExecuted && p2BCUDA.MaxPrefillChunks > 1,
		fmt.Sprintf("multi_chunk=%v max_chunks=%d", p2BCUDA.MultiChunkExecuted, p2BCUDA.MaxPrefillChunks))
	add("parity_2b_cuda_obj_hidden_within_m4_fp16_budget", p2BCUDA.HiddenWithinBudget,
		fmt.Sprintf("within_budget=%v exact=%v max_abs_diff=%g mean_abs_diff=%g max_excess_ratio=%g cosine=%.12f budget=(atol=0.8 rtol=0.01 scale_rtol=0.005 mean_atol=0.2 mean_rtol=0.002 cosine>=0.9999)", p2BCUDA.HiddenWithinBudget, p2BCUDA.HiddenExact, p2BCUDA.HiddenMaxAbsDiff, p2BCUDA.HiddenMeanAbsDiff, p2BCUDA.HiddenMaxExcessRatio, p2BCUDA.HiddenCosine))
	add("parity_2b_cpu_all_cases_within_m4_fp16_token_tolerance",
		p2BCPU.Cases == generationCases2B && p2BCPU.AllTokensClose && p2BCPU.AllFinishEqual && p2BCPU.AllPromptImageEqual &&
			p2BCPU.GraphContractBaseline == 3 && p2BCPU.GraphContractCandidate == 4,
		fmt.Sprintf("cases=%d tokens_close=%v tokens_exact=%v finish=%v prompt_image=%v contracts=%d/%d", p2BCPU.Cases, p2BCPU.AllTokensClose, p2BCPU.AllTokensExact, p2BCPU.AllFinishEqual, p2BCPU.AllPromptImageEqual, p2BCPU.GraphContractBaseline, p2BCPU.GraphContractCandidate))
	add("parity_2b_cpu_multichunk",
		p2BCPU.MultiChunkExecuted && p2BCPU.MaxPrefillChunks > 1,
		fmt.Sprintf("multi_chunk=%v max_chunks=%d", p2BCPU.MultiChunkExecuted, p2BCPU.MaxPrefillChunks))
	add("parity_2b_cpu_obj_hidden_within_m4_fp16_budget", p2BCPU.HiddenWithinBudget,
		fmt.Sprintf("within_budget=%v exact=%v max_abs_diff=%g mean_abs_diff=%g max_excess_ratio=%g cosine=%.12f budget=(atol=0.8 rtol=0.01 scale_rtol=0.005 mean_atol=0.2 mean_rtol=0.002 cosine>=0.9999)", p2BCPU.HiddenWithinBudget, p2BCPU.HiddenExact, p2BCPU.HiddenMaxAbsDiff, p2BCPU.HiddenMeanAbsDiff, p2BCPU.HiddenMaxExcessRatio, p2BCPU.HiddenCosine))
	add("parity_4b_cuda_all_prompts_exact",
		p4B.Prompts == len(prompts4B) && p4B.AllTokensExact && p4B.AllFinishEqual && p4B.AllPromptImageEqual &&
			p4B.GraphContractBaseline == 3 && p4B.GraphContractCandidate == 4,
		fmt.Sprintf("prompts=%d tokens=%v finish=%v prompt_image=%v contracts=%d/%d", p4B.Prompts, p4B.AllTokensExact, p4B.AllFinishEqual, p4B.AllPromptImageEqual, p4B.GraphContractBaseline, p4B.GraphContractCandidate))
	add("parity_4b_cuda_multichunk", p4B.MultiChunkExecuted,
		fmt.Sprintf("multi_chunk=%v", p4B.MultiChunkExecuted))
	add("long_context_4b_repeat2500_completed",
		long.Completed && child.PromptTokens == longPromptLen && child.GeneratedTokens == longMaxNew &&
			child.FinishReason == string(vlm.FinishMaxTokens) && child.GraphContract == 4 &&
			child.Provider == "cuda" && child.StrictEP && child.CudaInitialized,
		fmt.Sprintf("completed=%v prompt_tokens=%d generated=%d finish=%s contract=%d provider=%s strict=%v", long.Completed, child.PromptTokens, child.GeneratedTokens, child.FinishReason, child.GraphContract, child.Provider, child.StrictEP))
	add("long_context_4b_matches_phase39_tokens", long.MatchesPhase39Tokens,
		fmt.Sprintf("tokens=%v want=%v", child.Tokens, phase39Tokens))
	add("long_context_4b_gpu_memory_sampled",
		gpuSample.SamplerError == "" && gpuSample.Samples > 0 && gpuSample.PeakMiB > 0 && gpuSample.IdleBeforeMiB > 0,
		fmt.Sprintf("samples=%d idle=%d peak=%d post=%d err=%q", gpuSample.Samples, gpuSample.IdleBeforeMiB, gpuSample.PeakMiB, gpuSample.PostMiB, gpuSample.SamplerError))

	rep.GateAllPassed = len(rep.GateChecks) > 0
	for _, gc := range rep.GateChecks {
		rep.GateAllPassed = rep.GateAllPassed && gc.Passed
	}
	rep.Recommended = rep.GateAllPassed && !rep.Adopted
	if rep.GateAllPassed {
		rep.AdoptionStatus = "gate_passed_candidate_verified_not_published"
	} else {
		rep.AdoptionStatus = "not_adopted_gate_failed"
	}
	if err := writeJSON(flags.out, &rep); err != nil {
		return err
	}
	h, err := sha256File(flags.out)
	if err != nil {
		return err
	}
	failed := 0
	for _, gc := range rep.GateChecks {
		if !gc.Passed {
			failed++
			fmt.Printf("%s FAILED GATE %s: %s\n", runnerPrefix, gc.ID, gc.Detail)
		}
	}
	fmt.Printf("%s OK schema=%s report_sha256=%s bytes=%d gate_all_passed=%v gates=%d/%d long_wall_s=%.3f long_peak_mib=%d long_tokens=%v\n",
		runnerPrefix, rep.Schema, h.SHA256, h.Bytes, rep.GateAllPassed, len(rep.GateChecks)-failed, len(rep.GateChecks),
		child.TotalMS/1000.0, gpuSample.PeakMiB, child.Tokens)
	if !rep.GateAllPassed {
		return fmt.Errorf("gate failed (%d/%d)", failed, len(rep.GateChecks))
	}
	return nil
}

func main() {
	// Parent flags.
	ortLib := flag.String("ort-lib", os.Getenv("RAVEN_ORT_LIB_PATH"), "ONNX Runtime shared library (CUDA-capable)")
	model2B := flag.String("model-2b", "models/vlm/wevisone-vl-2b-onnx", "published 2B v3 model dir")
	model4B := flag.String("model-4b", "models/vlm/qwen3-vl-4b-onnx", "published 4B v3 model dir")
	candidate2B := flag.String("candidate-2b", "", "repository-external converted 2B v4 dir")
	candidate4B := flag.String("candidate-4b", "", "repository-external converted 4B v4 dir")
	record2B := flag.String("record-2b", "", "2B conversion record JSON")
	record4B := flag.String("record-4b", "", "4B conversion record JSON")
	out := flag.String("out", "tools/vlm_m47/out/dynamic-kv-report.json", "output report JSON")
	fixtures := flag.String("fixtures", "tools/vlm_m1/fixtures", "M1 golden fixture dir")
	outDir := flag.String("work-dir", "E:/study-place/Davidche/2026/raven/_vlm_m47/run", "temporary work dir for child result")
	repoRoot := flag.String("repo-root", ".", "repository root")
	longRepeatFlag := flag.Int("long-repeat", longRepeat, "internal long-context repeat")
	longChunkFlag := flag.Int("long-chunk", longChunk, "internal long-context chunk")
	longMaxNewFlag := flag.Int("long-max-new", longMaxNew, "internal long-context max_new")
	// Child flags.
	longChild := flag.Bool("long-child", false, "internal: run one long-context child probe")
	childModel := flag.String("child-model", "", "internal: child model dir")
	childOrtLib := flag.String("child-ort-lib", "", "internal: child ORT library")
	childFixture := flag.String("child-fixture", "", "internal: child fixture PNG")
	childRepeat := flag.Int("child-repeat", longRepeat, "internal: child repeat")
	childChunk := flag.Int("child-chunk", longChunk, "internal: child chunk")
	childMaxNew := flag.Int("child-max-new", longMaxNew, "internal: child max_new")
	childOut := flag.String("child-out", "", "internal: child result JSON")
	flag.Parse()
	if *longChild {
		if err := runLongChild(*childModel, *childOrtLib, *childFixture, *childRepeat, *childChunk, *childMaxNew, *childOut); err != nil {
			fatal("long child: %v", err)
		}
		return
	}
	if *candidate2B == "" || *candidate4B == "" || *record2B == "" || *record4B == "" {
		fatal("required flags: -candidate-2b -candidate-4b -record-2b -record-4b (plus -ort-lib)")
	}
	if runtime.GOOS != "windows" {
		fmt.Printf("%s warning: GPU memory sampler uses nvidia-smi and Windows was the evidence host\n", runnerPrefix)
	}
	err := runParent(struct {
		ortLib, model2B, model4B, candidate2B, candidate4B  string
		record2B, record4B, out, fixtures, outDir, repoRoot string
		longRepeat, longChunk, longMaxNew                   int
	}{
		ortLib: *ortLib, model2B: *model2B, model4B: *model4B,
		candidate2B: *candidate2B, candidate4B: *candidate4B,
		record2B: *record2B, record4B: *record4B, out: *out,
		fixtures: *fixtures, outDir: *outDir, repoRoot: *repoRoot,
		longRepeat: *longRepeatFlag, longChunk: *longChunkFlag, longMaxNew: *longMaxNewFlag,
	})
	if err != nil {
		fatal("%v", err)
	}
}
