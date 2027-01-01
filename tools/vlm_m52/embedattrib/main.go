// Command embedattrib produces the Phase 52 WeVisOne-VL-2B prefill embed
// provider and chunk attribution report. It compares embedding placement
// (CPU vs CUDA embed_tokens) and cross-feeds precomputed vision features and
// embeddings into CPU/CUDA decoders, and records per-chunk embeddings, logits,
// hidden states, KV observations, and chunk-KV prefixes for chunk sizes
// 64/128/256 against a single-chunk baseline.
package main

import (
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
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/DavidSche/raven-onnxruntime/vision/vlm"
)

const (
	schema       = "m52-prefill-embed-attribution-report-v1"
	reportType   = "vlm_m52_prefill_embed_provider_chunk_attribution"
	runnerPrefix = "embedattrib:"

	goldenCaseID         = "multi_5obj_480x480"
	expectedPromptTokens = 260
	expectedImageTokens  = 225
	expectedKVLayers     = 3
	expectedKVHeads      = 8
	expectedHeadDim      = 128
	expectedTop1ID       = 152670
	expectedHiddenSize   = 2048
	singleChunkTokens    = 8192
	kvLogicalLen         = 260
	kvValuesLen          = 266240
	logitsLen            = 152680
	hiddenLen            = 2048
	visionFeatureLen     = 225 * 2048

	publishedManifestSHA   = "671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188"
	publishedManifestBytes = 19618
	publishedDecoderSHA    = "bfae902a1697816119d5b47e5d264bf8f9dc9be14399159687bfe08e7561fa26"
	publishedDecoderBytes  = 540302
	publishedVisionSHA     = "dbec54746728c7ccf14aa196dd1d62269e4608575708b9845e08e95b09393e66"
	publishedVisionBytes   = 932819
	publishedEmbedSHA      = "e92290a63bbbadeb9e6ea5607c3bbf76aa65cb3e940500d5a73e3501959d5bef"
	publishedEmbedBytes    = 757
	publishedDataSHA       = "8f72a72ade75fee898d4c99305aff1aebcfe886277ca72befc709ce2f1935282"
	publishedDataBytes     = 3443949568
	publishedVisionDataSHA = "8b669350cc59fa5176c6cd31ca4d4b1198f74a2d455ee6e5c06924db1492f778"
	publishedVisionDataB   = 813170688
	publishedEmbedDataSHA  = "b64d9874f795a1f69605cdaa270b3a5bfe6a1cfb305abfa9fb1fb5bbefcf9f64"
	publishedEmbedDataB    = 625377280

	candidateManifestSHA   = "1133cac0478182cc6d1d51f3b58f0a76a04030caa9a51f5f68a13d162ae10cd2"
	candidateManifestBytes = 19185
	candidateDecoderSHA    = "80ab094c3373bbfa0e563f941d38219282443e111dd759c9dac614c529e5d21a"
	candidateDecoderBytes  = 540786
	candidateDataSHA       = "8f72a72ade75fee898d4c99305aff1aebcfe886277ca72befc709ce2f1935282"
	candidateDataBytes     = 3443949568

	conversionRecordSHA   = "4f743db3cb8a74db6d602e0ba8c9f5174352c762068a4acc0023e5ce808792b6"
	conversionRecordBytes = 4638
	conversionSchema      = "m47-dynamic-kv-graph-conversion-v1"
	recordOutputScatterND = 0
	recordOutputDynamicKV = 56
	recordConcatAxis      = 2

	fixtureSHA    = "4178b1726772e1d9821888cefa7e07afe96e8bbe214937917456a9b3c48233b6"
	fixtureBytes  = 3409
	goldenJSONSHA = "16dd06cf8b35a63db94f93872d6180fb27b95f97d9bca548b81640efdf6af99a"

	modelFamily            = "wevisone-vl"
	modelRevision          = "tencent/WeVisOne-VL-2B@fcf8c8ca7fa481b514005ef591c8b72bed39618a"
	weightsSHA256          = "5a843ab41b29946a712608a8f27e04149c5923d979d93973dac14ca4565f5f9e"
	runtimeVariant         = "fp16"
	publishedActiveVariant = "fp32"
	candidateActiveVariant = "fp16"
	publishedGraphVersion  = 3
	candidateGraphVersion  = 4
)

var (
	kvLayers         = []int{0, 13, 27}
	chunkSizes       = []int{64, 128, 256}
	runtimeSourceIDs = []string{
		"tools/vlm_m52/embedattrib/main.go",
		"vision/qwen3vl/qwen3vl.go",
		"vision/vlm/benchmark_prefill.go",
		"vision/vlm/benchmark_prefill_attrib.go",
		"vision/vlm/config.go",
		"vision/vlm/engine.go",
		"vision/vlm/kv_cache.go",
		"vision/vlm/manifest.go",
		"vision/vlm/mrope/mrope.go",
		"vision/vlm/prefill.go",
		"vision/vlm/sessions.go",
	}
)

type fileHash struct {
	SHA256 string `json:"sha256"`
	Bytes  int64  `json:"bytes"`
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

type goldenDoc struct {
	Cases []goldenCase `json:"cases"`
}

type goldenCase struct {
	ID             string `json:"id"`
	ChatText       string `json:"chat_text"`
	ChatTextSHA256 string `json:"chat_text_sha256"`
	Image          struct {
		File   string `json:"file"`
		SHA256 string `json:"sha256"`
		Bytes  int64  `json:"bytes"`
	} `json:"image"`
	InputIDs                  []int `json:"input_ids"`
	NImageTokens              int   `json:"n_image_tokens"`
	NVisualTokens             int   `json:"n_visual_tokens"`
	ExpectedDecodeNextTokenID int   `json:"expected_decode_next_token_id"`
}

type manifestDoc struct {
	VLM struct {
		ModelFamily          string `json:"model_family"`
		ModelRevision        string `json:"model_revision"`
		WeightsSHA256        string `json:"weights_sha256"`
		GraphContractVersion int    `json:"graph_contract_version"`
		Quantization         struct {
			ActiveVariant string `json:"active_variant"`
			Variants      map[string]struct {
				Verified                   bool     `json:"verified"`
				VerifiedExecutionProviders []string `json:"verified_execution_providers"`
				ActivationDType            string   `json:"activation_dtype"`
				WeightDType                string   `json:"weight_dtype"`
				Profile                    string   `json:"profile"`
				Quantized                  bool     `json:"quantized"`
			} `json:"variants"`
		} `json:"quantization"`
		Files map[string]fileHash `json:"files"`
	} `json:"vlm"`
}

type conversionRecordDoc struct {
	Schema                     string `json:"schema"`
	Variant                    string `json:"variant"`
	GraphContractVersionIn     int    `json:"graph_contract_version_in"`
	GraphContractVersionOut    int    `json:"graph_contract_version_out"`
	SourceManifestSHA256       string `json:"source_manifest_sha256"`
	SourceManifestBytes        int64  `json:"source_manifest_bytes"`
	OutputManifestSHA256       string `json:"output_manifest_sha256"`
	OutputManifestBytes        int64  `json:"output_manifest_bytes"`
	SourceDecoderSHA256        string `json:"source_decoder_sha256"`
	SourceDecoderBytes         int64  `json:"source_decoder_bytes"`
	OutputDecoderSHA256        string `json:"output_decoder_sha256"`
	OutputDecoderBytes         int64  `json:"output_decoder_bytes"`
	DecoderDataRel             string `json:"decoder_data_rel"`
	DecoderDataSHA256          string `json:"decoder_data_sha256"`
	DecoderDataBytes           int64  `json:"decoder_data_bytes"`
	OutputScatterNDNodes       int    `json:"output_scatternd_nodes"`
	OutputDynamicKVConcatNodes int    `json:"output_dynamic_kv_concat_nodes"`
	ConcatAxis                 int    `json:"concat_axis"`
	PublishedArtifactModified  bool   `json:"published_artifact_modified"`
	Transformation             string `json:"transformation"`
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
	SourceDecoderSHA256        string `json:"source_decoder_sha256"`
	SourceDecoderBytes         int64  `json:"source_decoder_bytes"`
	OutputDecoderSHA256        string `json:"output_decoder_sha256"`
	OutputDecoderBytes         int64  `json:"output_decoder_bytes"`
	DecoderDataRel             string `json:"decoder_data_rel"`
	DecoderDataSHA256          string `json:"decoder_data_sha256"`
	DecoderDataBytes           int64  `json:"decoder_data_bytes"`
	OutputScatterNDNodes       int    `json:"output_scatternd_nodes"`
	OutputDynamicKVConcatNodes int    `json:"output_dynamic_kv_concat_nodes"`
	ConcatAxis                 int    `json:"concat_axis"`
	PublishedArtifactModified  bool   `json:"published_artifact_modified"`
	Transformation             string `json:"transformation"`
}

type artifactEvidence struct {
	Role                   string   `json:"role"`
	ModelDir               string   `json:"model_dir"`
	Manifest               fileHash `json:"manifest"`
	SourceModelFamily      string   `json:"source_model_family"`
	SourceModelRevision    string   `json:"source_model_revision"`
	SourceWeightsSHA256    string   `json:"source_weights_sha256"`
	GraphContractVersion   int      `json:"graph_contract_version"`
	ActiveVariant          string   `json:"active_variant"`
	RuntimeVariant         string   `json:"runtime_variant"`
	VariantVerified        bool     `json:"variant_verified"`
	VariantProviders       []string `json:"variant_providers"`
	VariantActivationDType string   `json:"variant_activation_dtype"`
	Quantized              bool     `json:"quantized"`
	Decoder                fileHash `json:"decoder"`
	DecoderData            fileHash `json:"decoder_data"`
	Vision                 fileHash `json:"vision"`
	VisionData             fileHash `json:"vision_data"`
	Embed                  fileHash `json:"embed_tokens"`
	EmbedData              fileHash `json:"embed_data"`
	ManifestUnchanged      bool     `json:"manifest_unchanged"`
	DecoderUnchanged       bool     `json:"decoder_unchanged"`
	VisionUnchanged        bool     `json:"vision_unchanged"`
	EmbedUnchanged         bool     `json:"embed_unchanged"`
	DataUnchanged          bool     `json:"data_unchanged"`
}

type fixtureEvidence struct {
	FixturePath               string   `json:"fixture_path"`
	FixtureImage              fileHash `json:"fixture_image"`
	GoldenJSON                fileHash `json:"golden_json"`
	GoldenCaseID              string   `json:"golden_case_id"`
	ChatTextSHA256            string   `json:"chat_text_sha256"`
	InputTokens               int      `json:"input_tokens"`
	ImageTokens               int      `json:"image_tokens"`
	VisualTokens              int      `json:"visual_tokens"`
	ExpectedDecodeNextTokenID int      `json:"expected_decode_next_token_id"`
}

type configEvidence struct {
	ModelFamily            string `json:"model_family"`
	ModelRevision          string `json:"model_revision"`
	WeightsSHA256          string `json:"weights_sha256"`
	Variant                string `json:"variant"`
	Precision              string `json:"precision"`
	PublishedGraphVersion  int    `json:"published_graph_contract_version"`
	CandidateGraphVersion  int    `json:"candidate_graph_contract_version"`
	PublishedActiveVariant string `json:"published_active_variant"`
	CandidateActiveVariant string `json:"candidate_active_variant"`
	ExpectedPromptTokens   int    `json:"expected_prompt_tokens"`
	ExpectedImageTokens    int    `json:"expected_image_tokens"`
	ExpectedTop1ID         int    `json:"expected_top1_id"`
	ExpectedKVLayers       []int  `json:"expected_kv_layers"`
	ExpectedKVHeads        int    `json:"expected_kv_heads"`
	ExpectedHeadDim        int    `json:"expected_head_dim"`
	ExpectedKVLogicalLen   int    `json:"expected_kv_logical_len"`
	ExpectedHiddenSize     int    `json:"expected_hidden_size"`
	SingleChunkTokens      int    `json:"single_chunk_tokens"`
	ChunkTokensSweep       []int  `json:"chunk_tokens_sweep"`
}

type executionInfo struct {
	Policy               string `json:"policy"`
	Provider             string `json:"provider"`
	ORTReportedVersion   string `json:"ort_reported_version"`
	CUDAInitialized      bool   `json:"cuda_initialized"`
	StrictEP             bool   `json:"strict_ep"`
	VisionProvider       string `json:"vision_provider"`
	EmbedProvider        string `json:"embed_provider"`
	DecoderProvider      string `json:"decoder_provider"`
	MaskProvider         string `json:"mask_provider"`
	GraphContractVersion string `json:"graph_contract_version"`
	Variant              string `json:"variant"`
	ActivationDType      string `json:"activation_dtype"`
}

type tensorSummary struct {
	Length  int     `json:"length"`
	SHA256  string  `json:"sha256"`
	Finite  bool    `json:"finite"`
	AbsMax  float64 `json:"abs_max"`
	MeanAbs float64 `json:"mean_abs"`
}

type kvSummary struct {
	Name    string  `json:"name"`
	Layer   int     `json:"layer"`
	Kind    string  `json:"kind"`
	Shape   [3]int  `json:"shape"`
	Length  int     `json:"length"`
	SHA256  string  `json:"sha256"`
	Finite  bool    `json:"finite"`
	AbsMax  float64 `json:"abs_max"`
	MeanAbs float64 `json:"mean_abs"`
}

type chunkRecord struct {
	Index           int           `json:"index"`
	Start           int           `json:"start"`
	End             int           `json:"end"`
	PastLen         int           `json:"past_len"`
	MaskLen         int           `json:"mask_len"`
	Embeddings      tensorSummary `json:"embeddings"`
	Logits          tensorSummary `json:"logits"`
	LogitsTop1ID    int           `json:"logits_top1_id"`
	LogitsTop1Value float64       `json:"logits_top1_value"`
	Hidden          tensorSummary `json:"hidden"`
	KV              []kvSummary   `json:"kv"`
}

type runRecord struct {
	ID                   string          `json:"id"`
	Contract             string          `json:"contract"`
	Provider             string          `json:"provider"`
	Policy               string          `json:"policy"`
	MaxNewTokens         int             `json:"max_new_tokens"`
	PrefillChunkTokens   int             `json:"prefill_chunk_tokens"`
	EmbedOnGPU           bool            `json:"embed_on_gpu"`
	VisionSource         string          `json:"vision_source"`
	VisionInjected       bool            `json:"vision_injected"`
	EmbeddingSource      string          `json:"embedding_source"`
	EmbeddingInjected    bool            `json:"embedding_injected"`
	Execution            executionInfo   `json:"execution"`
	PromptTokens         int             `json:"prompt_tokens"`
	ImageTokens          int             `json:"image_tokens"`
	PrefillChunks        int             `json:"prefill_chunks"`
	KVStorageLen         int             `json:"kv_storage_len"`
	AttentionMaskLengths []int           `json:"attention_mask_lengths"`
	PrefillMS            float64         `json:"prefill_ms"`
	VisionFinite         bool            `json:"vision_finite"`
	VisionFeatures       tensorSummary   `json:"vision_features"`
	VisionDeepstack      []tensorSummary `json:"vision_deepstack"`
	Embeddings           tensorSummary   `json:"embeddings"`
	Logits               tensorSummary   `json:"logits"`
	LogitsTop1ID         int             `json:"logits_top1_id"`
	LogitsTop1Value      float64         `json:"logits_top1_value"`
	Hidden               tensorSummary   `json:"hidden"`
	Chunks               []chunkRecord   `json:"chunks"`
	KV                   []kvSummary     `json:"kv"`
}

type diffSummary struct {
	Exact       bool    `json:"exact"`
	MaxAbsDiff  float64 `json:"max_abs_diff"`
	MeanAbsDiff float64 `json:"mean_abs_diff"`
	Cosine      float64 `json:"cosine"`
}

type logitsDiff struct {
	Exact       bool    `json:"exact"`
	MaxAbsDiff  float64 `json:"max_abs_diff"`
	MeanAbsDiff float64 `json:"mean_abs_diff"`
	Cosine      float64 `json:"cosine"`
	Top1A       int     `json:"top1_a"`
	Top1B       int     `json:"top1_b"`
	Top1Equal   bool    `json:"top1_equal"`
	Top1ValueA  float64 `json:"top1_value_a"`
	Top1ValueB  float64 `json:"top1_value_b"`
}

type kvDiff struct {
	Name        string  `json:"name"`
	Layer       int     `json:"layer"`
	Kind        string  `json:"kind"`
	Exact       bool    `json:"exact"`
	MaxAbsDiff  float64 `json:"max_abs_diff"`
	MeanAbsDiff float64 `json:"mean_abs_diff"`
}

type comparisonRecord struct {
	ID                string      `json:"id"`
	Category          string      `json:"category"`
	A                 string      `json:"a"`
	B                 string      `json:"b"`
	Logits            logitsDiff  `json:"logits"`
	Hidden            diffSummary `json:"hidden"`
	Embeddings        diffSummary `json:"embeddings"`
	VisionFeatures    diffSummary `json:"vision_features"`
	VisionDeepstackEq [3]bool     `json:"vision_deepstack_exact"`
	KV                []kvDiff    `json:"kv"`
	ChunkOutputsExact bool        `json:"chunk_outputs_exact"`
}

type chunkEmbeddingDiff struct {
	Index      int         `json:"index"`
	Start      int         `json:"start"`
	End        int         `json:"end"`
	MaskLen    int         `json:"mask_len"`
	Embeddings diffSummary `json:"embeddings"`
}

type kvPrefixDiff struct {
	Name        string  `json:"name"`
	Layer       int     `json:"layer"`
	Kind        string  `json:"kind"`
	Exact       bool    `json:"exact"`
	MaxAbsDiff  float64 `json:"max_abs_diff"`
	MeanAbsDiff float64 `json:"mean_abs_diff"`
	Cosine      float64 `json:"cosine"`
}

type chunkRow struct {
	Contract             string               `json:"contract"`
	Provider             string               `json:"provider"`
	ChunkTokens          int                  `json:"chunk_tokens"`
	BaseID               string               `json:"base_id"`
	PrefillChunks        int                  `json:"prefill_chunks"`
	AttentionMaskLengths []int                `json:"attention_mask_lengths"`
	Logits               logitsDiff           `json:"logits"`
	Hidden               diffSummary          `json:"hidden"`
	Embeddings           diffSummary          `json:"embeddings"`
	VisionFeatures       diffSummary          `json:"vision_features"`
	KV                   []kvDiff             `json:"kv"`
	ChunkEmbeddings      []chunkEmbeddingDiff `json:"chunk_embeddings"`
	KVChunkPrefix        [][]kvPrefixDiff     `json:"kv_chunk_prefix"`
}

type embedDecomposition struct {
	V3SinglePlacementEmbeddingsExact           bool    `json:"v3_single_placement_embeddings_exact"`
	V3SinglePlacementLogitsExact               bool    `json:"v3_single_placement_logits_exact"`
	V4SinglePlacementEmbeddingsExact           bool    `json:"v4_single_placement_embeddings_exact"`
	V4SinglePlacementLogitsExact               bool    `json:"v4_single_placement_logits_exact"`
	V3Chunk128PlacementEmbeddingsExact         bool    `json:"v3_chunk128_placement_embeddings_exact"`
	V3Chunk128PlacementLogitsExact             bool    `json:"v3_chunk128_placement_logits_exact"`
	V3Chunk128PlacementChunkOutputsExact       bool    `json:"v3_chunk128_placement_chunk_outputs_exact"`
	V3CPUEngineNativeVsInjectedEmbeddingsExact bool    `json:"v3_cpu_engine_native_vs_injected_embeddings_exact"`
	V3CPUEngineNativeVsInjectedLogitsExact     bool    `json:"v3_cpu_engine_native_vs_injected_logits_exact"`
	V3CPUEngineInjectedCPUvsGPUEmbeddingsExact bool    `json:"v3_cpu_engine_injected_cpu_vs_gpu_embeddings_exact"`
	V3CPUEngineInjectedCPUvsGPULogitsExact     bool    `json:"v3_cpu_engine_injected_cpu_vs_gpu_logits_exact"`
	V3CUDAEngineVisionOverrideExact            bool    `json:"v3_cuda_engine_vision_override_exact"`
	V3CUDAEngineInjectedCPUEmbedExact          bool    `json:"v3_cuda_engine_injected_cpu_embed_exact"`
	V3CUDAEngineInjectedGPUEmbedExact          bool    `json:"v3_cuda_engine_injected_gpu_embed_exact"`
	ProviderTotalLogitsMaxAbsDiff              float64 `json:"provider_total_logits_max_abs_diff"`
	ProviderVisionFeaturesMaxAbsDiff           float64 `json:"provider_vision_features_max_abs_diff"`
	VisionContributionOnCPULogitsMaxAbsDiff    float64 `json:"vision_contribution_on_cpu_logits_max_abs_diff"`
	VisionContributionOnCUDALogitsMaxAbsDiff   float64 `json:"vision_contribution_on_cuda_logits_max_abs_diff"`
	CPUChunkExactCount                         int     `json:"cpu_chunk_exact_count"`
	CPUChunkTotal                              int     `json:"cpu_chunk_total"`
	CUDAChunkSensitiveCount                    int     `json:"cuda_chunk_sensitive_count"`
	CUDAChunkTotal                             int     `json:"cuda_chunk_total"`
	ChunkEmbeddingSliceExactCount              int     `json:"chunk_embedding_slice_exact_count"`
	ChunkEmbeddingSliceTotal                   int     `json:"chunk_embedding_slice_total"`
	FirstChunkKVPrefixNonExactCount            int     `json:"first_chunk_kv_prefix_non_exact_count"`
	FirstChunkKVPrefixTotal                    int     `json:"first_chunk_kv_prefix_total"`
	DecoderFixedVisionEmbedLogitsMaxAbsDiff    float64 `json:"decoder_fixed_vision_embed_logits_max_abs_diff"`
	DecoderFixedVisionEmbedLogitsCosine        float64 `json:"decoder_fixed_vision_embed_logits_cosine"`
	DecoderFixedVisionEmbedEmbeddingsExact     bool    `json:"decoder_fixed_vision_embed_embeddings_exact"`
	DecoderFixedVisionEmbedVisionFeaturesExact bool    `json:"decoder_fixed_vision_embed_vision_features_exact"`
	DecoderFixedVisionEmbedKVExact             bool    `json:"decoder_fixed_vision_embed_kv_exact"`
}

type analysisEvidence struct {
	ChunkRows          []chunkRow         `json:"chunk_rows"`
	EmbedDecomposition embedDecomposition `json:"embed_decomposition"`
}

type gateCheck struct {
	ID     string `json:"id"`
	Passed bool   `json:"passed"`
	Detail string `json:"detail"`
}

type runSpec struct {
	ID                 string
	Contract           string
	Provider           string
	MaxNewTokens       int
	PrefillChunkTokens int
	EmbedOnGPU         bool
	VisionSource       string
	EmbeddingSource    string
	VisionOverride     *vlm.PrefillVisionOverride
	Embeddings         []float32
}

type runtimeRun struct {
	record runRecord
	diag   *vlm.PrefillAttribution
}

type report struct {
	Schema                    string              `json:"schema"`
	ReportType                string              `json:"report_type"`
	GeneratedAt               string              `json:"generated_at"`
	RunnerPrefix              string              `json:"runner_prefix"`
	Method                    string              `json:"method"`
	Limitations               []string            `json:"limitations"`
	Host                      hostInfo            `json:"host"`
	Config                    configEvidence      `json:"config"`
	Fixture                   fixtureEvidence     `json:"fixture"`
	PublishedArtifact         artifactEvidence    `json:"published_artifact"`
	CandidateArtifact         artifactEvidence    `json:"candidate_artifact"`
	ConversionEvidence        conversionEvidence  `json:"conversion_evidence"`
	RuntimeSources            map[string]fileHash `json:"runtime_sources"`
	Runs                      []runRecord         `json:"runs"`
	Comparisons               []comparisonRecord  `json:"comparisons"`
	Analysis                  analysisEvidence    `json:"analysis"`
	GateChecks                []gateCheck         `json:"gate_checks"`
	GateAllPassed             bool                `json:"gate_all_passed"`
	Recommended               bool                `json:"recommended"`
	Adopted                   bool                `json:"adopted"`
	PublishedArtifactModified bool                `json:"published_artifact_modified"`
	ProductionDefaultChanged  bool                `json:"production_default_changed"`
	AdoptionStatus            string              `json:"adoption_status"`
}

func sha256Hex(raw []byte) string {
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:])
}

func sha256File(path string) (fileHash, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return fileHash{}, err
	}
	return fileHash{SHA256: sha256Hex(raw), Bytes: int64(len(raw))}, nil
}

func float32SHA256(vals []float32) string {
	buf := make([]byte, len(vals)*4)
	for i, v := range vals {
		binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(v))
	}
	return sha256Hex(buf)
}

func summarizeFloats(vals []float32) tensorSummary {
	s := tensorSummary{Length: len(vals), SHA256: float32SHA256(vals), Finite: true}
	var maxv, sum float64
	for _, v := range vals {
		f := float64(v)
		if math.IsNaN(f) || math.IsInf(f, 0) {
			s.Finite = false
			continue
		}
		a := math.Abs(f)
		if a > maxv {
			maxv = a
		}
		sum += a
	}
	s.AbsMax = maxv
	if len(vals) > 0 {
		s.MeanAbs = sum / float64(len(vals))
	}
	return s
}

func top1(vals []float32) (int, float64) {
	if len(vals) == 0 {
		return -1, 0
	}
	best := 0
	for i := 1; i < len(vals); i++ {
		if vals[i] > vals[best] {
			best = i
		}
	}
	return best, float64(vals[best])
}

func diffFloats(a, b []float32) (diffSummary, error) {
	if len(a) != len(b) || len(a) == 0 {
		return diffSummary{}, fmt.Errorf("diff length mismatch %d vs %d", len(a), len(b))
	}
	eq := true
	var maxd, sum, dot, na, nb float64
	finite := true
	for i := range a {
		fa, fb := float64(a[i]), float64(b[i])
		if math.IsNaN(fa) || math.IsInf(fa, 0) || math.IsNaN(fb) || math.IsInf(fb, 0) {
			finite = false
			eq = false
			continue
		}
		if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
			eq = false
		}
		d := math.Abs(fa - fb)
		if d > maxd {
			maxd = d
		}
		sum += d
		dot += fa * fb
		na += fa * fa
		nb += fb * fb
	}
	if !finite {
		return diffSummary{Exact: false, MaxAbsDiff: math.NaN(), MeanAbsDiff: math.NaN(), Cosine: math.NaN()}, nil
	}
	cos := 0.0
	if na > 0 && nb > 0 {
		cos = dot / math.Sqrt(na*nb)
	} else if eq {
		cos = 1.0
	}
	return diffSummary{
		Exact: eq, MaxAbsDiff: maxd, MeanAbsDiff: sum / float64(len(a)), Cosine: cos,
	}, nil
}

func findGolden(raw []byte, caseID string) (goldenCase, error) {
	var doc goldenDoc
	if err := json.Unmarshal(raw, &doc); err != nil {
		return goldenCase{}, err
	}
	for _, c := range doc.Cases {
		if c.ID == caseID {
			return c, nil
		}
	}
	return goldenCase{}, fmt.Errorf("golden case %q not found", caseID)
}

func inspectManifest(role, dir, variant string, expectedSha string, expectedBytes int64, expectedGraph int, expectedActive string, expectedDecoder, expectedData fileHash) (artifactEvidence, manifestDoc, map[string]os.FileInfo, error) {
	manifestPath := filepath.Join(dir, "manifest.json")
	mh, err := sha256File(manifestPath)
	if err != nil {
		return artifactEvidence{}, manifestDoc{}, nil, fmt.Errorf("hash %s manifest: %w", role, err)
	}
	if mh.SHA256 != expectedSha || mh.Bytes != expectedBytes {
		return artifactEvidence{}, manifestDoc{}, nil, fmt.Errorf("%s manifest sha/bytes=%s/%d want %s/%d", role, mh.SHA256, mh.Bytes, expectedSha, expectedBytes)
	}
	raw, err := os.ReadFile(manifestPath)
	if err != nil {
		return artifactEvidence{}, manifestDoc{}, nil, err
	}
	var doc manifestDoc
	if err := json.Unmarshal(raw, &doc); err != nil {
		return artifactEvidence{}, manifestDoc{}, nil, fmt.Errorf("parse %s manifest: %w", role, err)
	}
	if doc.VLM.ModelFamily != modelFamily || doc.VLM.ModelRevision != modelRevision || doc.VLM.WeightsSHA256 != weightsSHA256 {
		return artifactEvidence{}, manifestDoc{}, nil, fmt.Errorf("%s manifest source metadata mismatch", role)
	}
	if doc.VLM.GraphContractVersion != expectedGraph {
		return artifactEvidence{}, manifestDoc{}, nil, fmt.Errorf("%s graph_contract_version=%d want %d", role, doc.VLM.GraphContractVersion, expectedGraph)
	}
	if doc.VLM.Quantization.ActiveVariant != expectedActive {
		return artifactEvidence{}, manifestDoc{}, nil, fmt.Errorf("%s active_variant=%q want %q", role, doc.VLM.Quantization.ActiveVariant, expectedActive)
	}
	variantInfo, ok := doc.VLM.Quantization.Variants[variant]
	if !ok || !variantInfo.Verified || variantInfo.Profile != variant {
		return artifactEvidence{}, manifestDoc{}, nil, fmt.Errorf("%s variant %s missing or not verified", role, variant)
	}
	providers := append([]string(nil), variantInfo.VerifiedExecutionProviders...)
	sort.Strings(providers)
	if len(providers) != 2 || providers[0] != "cpu" || providers[1] != "cuda" {
		return artifactEvidence{}, manifestDoc{}, nil, fmt.Errorf("%s variant providers=%v want [cpu cuda]", role, providers)
	}
	if variantInfo.Quantized {
		return artifactEvidence{}, manifestDoc{}, nil, fmt.Errorf("%s variant %s unexpectedly quantized", role, variant)
	}
	paths := map[string]string{
		"decoder": "fp16/decoder.onnx",
		"data":    "fp16/decoder.onnx.data",
		"vision":  "fp16/vision.onnx",
		"vdata":   "fp16/vision.onnx.data",
		"embed":   "fp16/embed_tokens.onnx",
		"edata":   "fp16/embed_tokens.onnx.data",
	}
	files := map[string]fileHash{}
	for key, rel := range paths {
		fh, ok := doc.VLM.Files[rel]
		if !ok {
			return artifactEvidence{}, manifestDoc{}, nil, fmt.Errorf("%s manifest missing %s", role, rel)
		}
		files[key] = fh
	}
	if files["decoder"].SHA256 != expectedDecoder.SHA256 || files["decoder"].Bytes != expectedDecoder.Bytes {
		return artifactEvidence{}, manifestDoc{}, nil, fmt.Errorf("%s decoder manifest entry mismatch", role)
	}
	if files["data"].SHA256 != expectedData.SHA256 || files["data"].Bytes != expectedData.Bytes {
		return artifactEvidence{}, manifestDoc{}, nil, fmt.Errorf("%s decoder data manifest entry mismatch", role)
	}
	if files["vision"].SHA256 != publishedVisionSHA || files["vision"].Bytes != publishedVisionBytes ||
		files["embed"].SHA256 != publishedEmbedSHA || files["embed"].Bytes != publishedEmbedBytes ||
		files["vdata"].SHA256 != publishedVisionDataSHA || files["vdata"].Bytes != publishedVisionDataB ||
		files["edata"].SHA256 != publishedEmbedDataSHA || files["edata"].Bytes != publishedEmbedDataB {
		return artifactEvidence{}, manifestDoc{}, nil, fmt.Errorf("%s shared vision/embed manifest entries mismatch", role)
	}
	for _, key := range []string{"decoder", "vision", "embed"} {
		rel := paths[key]
		actual, err := sha256File(filepath.Join(dir, rel))
		if err != nil {
			return artifactEvidence{}, manifestDoc{}, nil, fmt.Errorf("%s hash %s: %w", role, rel, err)
		}
		if actual != files[key] {
			return artifactEvidence{}, manifestDoc{}, nil, fmt.Errorf("%s file %s sha/bytes=%s/%d want %s/%d", role, rel, actual.SHA256, actual.Bytes, files[key].SHA256, files[key].Bytes)
		}
	}
	stats := map[string]os.FileInfo{}
	for _, key := range []string{"data", "vdata", "edata"} {
		rel := paths[key]
		info, err := os.Stat(filepath.Join(dir, rel))
		if err != nil {
			return artifactEvidence{}, manifestDoc{}, nil, fmt.Errorf("%s stat %s: %w", role, rel, err)
		}
		if info.Size() != files[key].Bytes {
			return artifactEvidence{}, manifestDoc{}, nil, fmt.Errorf("%s file %s size=%d want %d", role, rel, info.Size(), files[key].Bytes)
		}
		stats[key] = info
	}
	ev := artifactEvidence{
		Role:                   role,
		ModelDir:               dir,
		Manifest:               mh,
		SourceModelFamily:      doc.VLM.ModelFamily,
		SourceModelRevision:    doc.VLM.ModelRevision,
		SourceWeightsSHA256:    doc.VLM.WeightsSHA256,
		GraphContractVersion:   doc.VLM.GraphContractVersion,
		ActiveVariant:          doc.VLM.Quantization.ActiveVariant,
		RuntimeVariant:         variant,
		VariantVerified:        variantInfo.Verified,
		VariantProviders:       providers,
		VariantActivationDType: variantInfo.ActivationDType,
		Quantized:              variantInfo.Quantized,
		Decoder:                files["decoder"],
		DecoderData:            files["data"],
		Vision:                 files["vision"],
		VisionData:             files["vdata"],
		Embed:                  files["embed"],
		EmbedData:              files["edata"],
	}
	return ev, doc, stats, nil
}

type artifactSnapshot struct {
	manifest  fileHash
	decoder   fileHash
	vision    fileHash
	embed     fileHash
	dataSizes map[string]int64
	dataMods  map[string]int64
}

func takeArtifactSnapshot(dir string) (artifactSnapshot, error) {
	var s artifactSnapshot
	var err error
	if s.manifest, err = sha256File(filepath.Join(dir, "manifest.json")); err != nil {
		return s, err
	}
	if s.decoder, err = sha256File(filepath.Join(dir, "fp16/decoder.onnx")); err != nil {
		return s, err
	}
	if s.vision, err = sha256File(filepath.Join(dir, "fp16/vision.onnx")); err != nil {
		return s, err
	}
	if s.embed, err = sha256File(filepath.Join(dir, "fp16/embed_tokens.onnx")); err != nil {
		return s, err
	}
	s.dataSizes = map[string]int64{}
	s.dataMods = map[string]int64{}
	for _, rel := range []string{"fp16/decoder.onnx.data", "fp16/vision.onnx.data", "fp16/embed_tokens.onnx.data"} {
		info, err := os.Stat(filepath.Join(dir, rel))
		if err != nil {
			return s, err
		}
		s.dataSizes[rel] = info.Size()
		s.dataMods[rel] = info.ModTime().UnixNano()
	}
	return s, nil
}

func markUnchanged(ev *artifactEvidence, pre, post artifactSnapshot) {
	ev.ManifestUnchanged = pre.manifest == post.manifest && pre.manifest == ev.Manifest
	ev.DecoderUnchanged = pre.decoder == post.decoder && pre.decoder == ev.Decoder
	ev.VisionUnchanged = pre.vision == post.vision && pre.vision == ev.Vision
	ev.EmbedUnchanged = pre.embed == post.embed && pre.embed == ev.Embed
	dataOK := true
	for rel, sz := range pre.dataSizes {
		if post.dataSizes[rel] != sz || post.dataMods[rel] != pre.dataMods[rel] {
			dataOK = false
		}
	}
	if pre.dataSizes["fp16/decoder.onnx.data"] != ev.DecoderData.Bytes ||
		pre.dataSizes["fp16/vision.onnx.data"] != ev.VisionData.Bytes ||
		pre.dataSizes["fp16/embed_tokens.onnx.data"] != ev.EmbedData.Bytes {
		dataOK = false
	}
	ev.DataUnchanged = dataOK
}

func validateConversionRecord(path string) (conversionEvidence, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return conversionEvidence{}, fmt.Errorf("read conversion record: %w", err)
	}
	fh := fileHash{SHA256: sha256Hex(raw), Bytes: int64(len(raw))}
	if fh.SHA256 != conversionRecordSHA || fh.Bytes != conversionRecordBytes {
		return conversionEvidence{}, fmt.Errorf("conversion record sha/bytes=%s/%d want %s/%d", fh.SHA256, fh.Bytes, conversionRecordSHA, conversionRecordBytes)
	}
	var rec conversionRecordDoc
	if err := json.Unmarshal(raw, &rec); err != nil {
		return conversionEvidence{}, fmt.Errorf("parse conversion record: %w", err)
	}
	if rec.Schema != conversionSchema || rec.Variant != runtimeVariant ||
		rec.GraphContractVersionIn != publishedGraphVersion || rec.GraphContractVersionOut != candidateGraphVersion ||
		rec.SourceManifestSHA256 != publishedManifestSHA || rec.SourceManifestBytes != publishedManifestBytes ||
		rec.OutputManifestSHA256 != candidateManifestSHA || rec.OutputManifestBytes != candidateManifestBytes ||
		rec.SourceDecoderSHA256 != publishedDecoderSHA || rec.SourceDecoderBytes != publishedDecoderBytes ||
		rec.OutputDecoderSHA256 != candidateDecoderSHA || rec.OutputDecoderBytes != candidateDecoderBytes ||
		rec.DecoderDataRel != "fp16/decoder.onnx.data" ||
		rec.DecoderDataSHA256 != publishedDataSHA || rec.DecoderDataBytes != publishedDataBytes ||
		rec.OutputScatterNDNodes != recordOutputScatterND || rec.OutputDynamicKVConcatNodes != recordOutputDynamicKV ||
		rec.ConcatAxis != recordConcatAxis || rec.PublishedArtifactModified || strings.TrimSpace(rec.Transformation) == "" {
		return conversionEvidence{}, errors.New("conversion record content does not match frozen Phase 47 2B conversion")
	}
	return conversionEvidence{
		RecordSHA256: fh.SHA256, RecordBytes: fh.Bytes, Schema: rec.Schema, Variant: rec.Variant,
		GraphContractVersionIn: rec.GraphContractVersionIn, GraphContractVersionOut: rec.GraphContractVersionOut,
		SourceManifestSHA256: rec.SourceManifestSHA256, SourceManifestBytes: rec.SourceManifestBytes,
		OutputManifestSHA256: rec.OutputManifestSHA256, OutputManifestBytes: rec.OutputManifestBytes,
		SourceDecoderSHA256: rec.SourceDecoderSHA256, SourceDecoderBytes: rec.SourceDecoderBytes,
		OutputDecoderSHA256: rec.OutputDecoderSHA256, OutputDecoderBytes: rec.OutputDecoderBytes,
		DecoderDataRel: rec.DecoderDataRel, DecoderDataSHA256: rec.DecoderDataSHA256, DecoderDataBytes: rec.DecoderDataBytes,
		OutputScatterNDNodes: rec.OutputScatterNDNodes, OutputDynamicKVConcatNodes: rec.OutputDynamicKVConcatNodes,
		ConcatAxis: rec.ConcatAxis, PublishedArtifactModified: rec.PublishedArtifactModified, Transformation: rec.Transformation,
	}, nil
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

func loadImage(path string) (image.Image, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	im, _, err := image.Decode(f)
	return im, err
}

func summarizeKVObs(kv []vlm.PrefillKVObservation) ([]kvSummary, error) {
	out := make([]kvSummary, 0, len(kv))
	for _, obs := range kv {
		if obs.Name == "" || obs.Layer < 0 || obs.Kind == "" {
			return nil, errors.New("invalid KV observation metadata")
		}
		wantLen := obs.Shape[0] * obs.Shape[1] * obs.Shape[2]
		if len(obs.Values) != wantLen || wantLen == 0 {
			return nil, fmt.Errorf("KV %s value length=%d want %d", obs.Name, len(obs.Values), wantLen)
		}
		ts := summarizeFloats(obs.Values)
		out = append(out, kvSummary{
			Name: obs.Name, Layer: obs.Layer, Kind: obs.Kind, Shape: obs.Shape, Length: len(obs.Values),
			SHA256: ts.SHA256, Finite: ts.Finite, AbsMax: ts.AbsMax, MeanAbs: ts.MeanAbs,
		})
	}
	return out, nil
}

func flushChunks(diag *vlm.PrefillAttribution) ([]float32, []chunkRecord, error) {
	if diag == nil {
		return nil, nil, errors.New("nil attribution diagnostics")
	}
	var allEmb []float32
	chunks := make([]chunkRecord, 0, len(diag.Chunks))
	for _, ch := range diag.Chunks {
		tokenCount := ch.End - ch.Start
		if tokenCount <= 0 || len(ch.Embeddings) != tokenCount*expectedHiddenSize {
			return nil, nil, fmt.Errorf("chunk %d embeddings length=%d want %d", ch.Index, len(ch.Embeddings), tokenCount*expectedHiddenSize)
		}
		if len(ch.Logits) != logitsLen || len(ch.Hidden) != hiddenLen {
			return nil, nil, fmt.Errorf("chunk %d logits/hidden length=%d/%d want %d/%d", ch.Index, len(ch.Logits), len(ch.Hidden), logitsLen, hiddenLen)
		}
		topID, topVal := top1(ch.Logits)
		kv, err := summarizeKVObs(ch.KV)
		if err != nil {
			return nil, nil, fmt.Errorf("chunk %d: %w", ch.Index, err)
		}
		allEmb = append(allEmb, ch.Embeddings...)
		chunks = append(chunks, chunkRecord{
			Index: ch.Index, Start: ch.Start, End: ch.End, PastLen: ch.PastLen, MaskLen: ch.MaskLen,
			Embeddings: summarizeFloats(ch.Embeddings), Logits: summarizeFloats(ch.Logits),
			LogitsTop1ID: topID, LogitsTop1Value: topVal, Hidden: summarizeFloats(ch.Hidden), KV: kv,
		})
	}
	return allEmb, chunks, nil
}

func kvRawDiff(ka, kb []vlm.PrefillKVObservation) ([]kvDiff, error) {
	if len(ka) != len(kb) {
		return nil, fmt.Errorf("kv observation count mismatch %d vs %d", len(ka), len(kb))
	}
	out := make([]kvDiff, 0, len(ka))
	for i := range ka {
		a, b := ka[i], kb[i]
		if a.Name != b.Name || a.Layer != b.Layer || a.Kind != b.Kind || a.Shape != b.Shape {
			return nil, fmt.Errorf("kv observation metadata mismatch at %d", i)
		}
		d, err := diffFloats(a.Values, b.Values)
		if err != nil {
			return nil, err
		}
		out = append(out, kvDiff{
			Name: a.Name, Layer: a.Layer, Kind: a.Kind, Exact: d.Exact,
			MaxAbsDiff: d.MaxAbsDiff, MeanAbsDiff: d.MeanAbsDiff,
		})
	}
	return out, nil
}

func diffKVPrefix(chunkKV, baseKV []vlm.PrefillKVObservation) ([]kvPrefixDiff, error) {
	if len(chunkKV) != len(baseKV) {
		return nil, fmt.Errorf("kv prefix observation count mismatch %d vs %d", len(chunkKV), len(baseKV))
	}
	out := make([]kvPrefixDiff, 0, len(chunkKV))
	for i := range chunkKV {
		a, b := chunkKV[i], baseKV[i]
		if a.Name != b.Name || a.Layer != b.Layer || a.Kind != b.Kind {
			return nil, fmt.Errorf("kv prefix metadata mismatch at %d", i)
		}
		heads, aLen, dim := a.Shape[0], a.Shape[1], a.Shape[2]
		bHeads, bLen, bDim := b.Shape[0], b.Shape[1], b.Shape[2]
		if heads != bHeads || dim != bDim || aLen > bLen || aLen <= 0 {
			return nil, fmt.Errorf("kv prefix shape mismatch at %d: %v vs %v", i, a.Shape, b.Shape)
		}
		if len(a.Values) != heads*aLen*dim || len(b.Values) != heads*bLen*dim {
			return nil, fmt.Errorf("kv prefix values length mismatch at %d", i)
		}
		eq := true
		finite := true
		var maxd, sum, dot, na, nb float64
		count := 0
		for h := 0; h < heads; h++ {
			ab := h * aLen * dim
			bb := h * bLen * dim
			for t := 0; t < aLen; t++ {
				for d := 0; d < dim; d++ {
					av := a.Values[ab+t*dim+d]
					bv := b.Values[bb+t*dim+d]
					fa, fb := float64(av), float64(bv)
					if math.IsNaN(fa) || math.IsInf(fa, 0) || math.IsNaN(fb) || math.IsInf(fb, 0) {
						finite = false
						eq = false
						continue
					}
					if math.Float32bits(av) != math.Float32bits(bv) {
						eq = false
					}
					ad := math.Abs(fa - fb)
					if ad > maxd {
						maxd = ad
					}
					sum += ad
					dot += fa * fb
					na += fa * fa
					nb += fb * fb
					count++
				}
			}
		}
		if !finite {
			return nil, fmt.Errorf("kv prefix contains non-finite value at %d", i)
		}
		cos := 0.0
		if na > 0 && nb > 0 {
			cos = dot / math.Sqrt(na*nb)
		} else if eq {
			cos = 1.0
		}
		mean := 0.0
		if count > 0 {
			mean = sum / float64(count)
		}
		out = append(out, kvPrefixDiff{
			Name: a.Name, Layer: a.Layer, Kind: a.Kind, Exact: eq,
			MaxAbsDiff: maxd, MeanAbsDiff: mean, Cosine: cos,
		})
	}
	return out, nil
}

func logitsDiffFloats(a, b []float32) (logitsDiff, error) {
	d, err := diffFloats(a, b)
	if err != nil {
		return logitsDiff{}, err
	}
	topA, valA := top1(a)
	topB, valB := top1(b)
	return logitsDiff{
		Exact: d.Exact, MaxAbsDiff: d.MaxAbsDiff, MeanAbsDiff: d.MeanAbsDiff, Cosine: d.Cosine,
		Top1A: topA, Top1B: topB, Top1Equal: topA == topB, Top1ValueA: valA, Top1ValueB: valB,
	}, nil
}

func deepstackExact(a, b *vlm.PrefillAttribution) ([3]bool, error) {
	var out [3]bool
	for k := 0; k < 3; k++ {
		d, err := diffFloats(a.VisionDeepstack[k], b.VisionDeepstack[k])
		if err != nil {
			return out, err
		}
		out[k] = d.Exact
	}
	return out, nil
}

func chunkOutputsExact(a, b *vlm.PrefillAttribution) (bool, error) {
	if len(a.Chunks) != len(b.Chunks) {
		return false, nil
	}
	for i := range a.Chunks {
		ca, cb := a.Chunks[i], b.Chunks[i]
		if ca.Index != cb.Index || ca.Start != cb.Start || ca.End != cb.End || ca.PastLen != cb.PastLen || ca.MaskLen != cb.MaskLen {
			return false, nil
		}
		for _, pair := range [][2][]float32{{ca.Embeddings, cb.Embeddings}, {ca.Logits, cb.Logits}, {ca.Hidden, cb.Hidden}} {
			d, err := diffFloats(pair[0], pair[1])
			if err != nil {
				return false, err
			}
			if !d.Exact {
				return false, nil
			}
		}
		kv, err := kvRawDiff(ca.KV, cb.KV)
		if err != nil {
			return false, err
		}
		for _, k := range kv {
			if !k.Exact {
				return false, nil
			}
		}
	}
	return true, nil
}

func makeComparison(id, category, aID, bID string, runs map[string]runtimeRun) (comparisonRecord, error) {
	a, ok := runs[aID]
	if !ok {
		return comparisonRecord{}, fmt.Errorf("comparison %s missing run %s", id, aID)
	}
	b, ok := runs[bID]
	if !ok {
		return comparisonRecord{}, fmt.Errorf("comparison %s missing run %s", id, bID)
	}
	embA, _, err := flushChunks(a.diag)
	if err != nil {
		return comparisonRecord{}, err
	}
	embB, _, err := flushChunks(b.diag)
	if err != nil {
		return comparisonRecord{}, err
	}
	ld, err := logitsDiffFloats(a.diag.Logits, b.diag.Logits)
	if err != nil {
		return comparisonRecord{}, err
	}
	hd, err := diffFloats(a.diag.Hidden, b.diag.Hidden)
	if err != nil {
		return comparisonRecord{}, err
	}
	ed, err := diffFloats(embA, embB)
	if err != nil {
		return comparisonRecord{}, err
	}
	vd, err := diffFloats(a.diag.VisionFeatures, b.diag.VisionFeatures)
	if err != nil {
		return comparisonRecord{}, err
	}
	deq, err := deepstackExact(a.diag, b.diag)
	if err != nil {
		return comparisonRecord{}, err
	}
	kv, err := kvRawDiff(a.diag.KV, b.diag.KV)
	if err != nil {
		return comparisonRecord{}, err
	}
	ce, err := chunkOutputsExact(a.diag, b.diag)
	if err != nil {
		return comparisonRecord{}, err
	}
	return comparisonRecord{
		ID: id, Category: category, A: aID, B: bID, Logits: ld, Hidden: hd, Embeddings: ed,
		VisionFeatures: vd, VisionDeepstackEq: deq, KV: kv, ChunkOutputsExact: ce,
	}, nil
}

func executeRun(ctx context.Context, eng *vlm.Engine, img image.Image, prompt string, spec runSpec) (runtimeRun, error) {
	req := vlm.Request{Prompt: prompt, MaxNewTokens: spec.MaxNewTokens, Temperature: 0}
	opts := vlm.PrefillAttributionOptions{KVLayers: kvLayers, Vision: spec.VisionOverride, Embeddings: spec.Embeddings}
	diag, err := eng.BenchmarkPrefillAttribution(ctx, img, req, opts)
	if err != nil {
		return runtimeRun{}, fmt.Errorf("run %s: %w", spec.ID, err)
	}
	info := eng.ExecutionInfo()
	exec := executionInfo{
		Policy: string(info.Policy), Provider: info.Provider, ORTReportedVersion: info.ORTReportedVersion,
		CUDAInitialized: info.CUDAInitialized, StrictEP: info.StrictEP,
		VisionProvider: info.VisionProvider, EmbedProvider: info.EmbedProvider,
		DecoderProvider: info.DecoderProvider, MaskProvider: info.MaskProvider,
		GraphContractVersion: info.GraphContractVersion, Variant: info.Variant,
		ActivationDType: info.ActivationDType,
	}
	visionSummary := summarizeFloats(diag.VisionFeatures)
	deepstackSummaries := make([]tensorSummary, 0, 3)
	visionFinite := visionSummary.Finite
	for k := 0; k < 3; k++ {
		s := summarizeFloats(diag.VisionDeepstack[k])
		visionFinite = visionFinite && s.Finite
		deepstackSummaries = append(deepstackSummaries, s)
	}
	allEmb, chunks, err := flushChunks(diag)
	if err != nil {
		return runtimeRun{}, fmt.Errorf("run %s: %w", spec.ID, err)
	}
	embSummary := summarizeFloats(allEmb)
	logitsSummary := summarizeFloats(diag.Logits)
	hiddenSummary := summarizeFloats(diag.Hidden)
	topID, topVal := top1(diag.Logits)
	kv, err := summarizeKVObs(diag.KV)
	if err != nil {
		return runtimeRun{}, fmt.Errorf("run %s: %w", spec.ID, err)
	}
	rec := runRecord{
		ID: spec.ID, Contract: spec.Contract, Provider: spec.Provider, Policy: exec.Policy,
		MaxNewTokens: spec.MaxNewTokens, PrefillChunkTokens: spec.PrefillChunkTokens,
		EmbedOnGPU: spec.EmbedOnGPU, VisionSource: spec.VisionSource, VisionInjected: diag.VisionInjected,
		EmbeddingSource: spec.EmbeddingSource, EmbeddingInjected: diag.EmbeddingInjected, Execution: exec,
		PromptTokens: diag.PromptTokens, ImageTokens: diag.ImageTokens, PrefillChunks: diag.PrefillChunks,
		KVStorageLen: diag.KVStorageLen, AttentionMaskLengths: append([]int(nil), diag.AttentionMaskLengths...),
		PrefillMS: diag.PrefillMS, VisionFinite: visionFinite, VisionFeatures: visionSummary,
		VisionDeepstack: deepstackSummaries, Embeddings: embSummary, Logits: logitsSummary,
		LogitsTop1ID: topID, LogitsTop1Value: topVal, Hidden: hiddenSummary, Chunks: chunks, KV: kv,
	}
	return runtimeRun{record: rec, diag: diag}, nil
}

func openEngine(ctx context.Context, modelDir, ortLib, contract, provider string, chunk int, embedGPU bool) (*vlm.Engine, error) {
	cfg := vlm.DefaultConfig()
	cfg.ModelDir = modelDir
	cfg.OnnxRuntimeLibPath = ortLib
	if provider == "cpu" {
		cfg.Policy = vlm.ExecutionCPUOnly
	} else {
		cfg.Policy = vlm.ExecutionRequireGPU
	}
	cfg.Variant = runtimeVariant
	cfg.PrefillChunkTokens = chunk
	cfg.EmbedOnGPU = embedGPU
	_ = ctx
	eng, err := vlm.New(cfg)
	if err != nil {
		return nil, fmt.Errorf("open engine contract=%s provider=%s chunk=%d embed_gpu=%v: %w", contract, provider, chunk, embedGPU, err)
	}
	return eng, nil
}

func gateIDList() []string {
	return []string{
		"golden_fixture_binding",
		"runtime_prompt_and_image_tokens_match_golden",
		"all_outputs_finite",
		"expected_top1_token_reproduced",
		"kv_and_chunk_observation_shape_contract",
		"execution_provider_and_embed_placement_verified",
		"embed_placement_invariant_single_v3_v4",
		"embed_placement_invariant_cuda_chunk128",
		"embed_injection_exact_cpu_engine",
		"embed_injection_exact_cuda_engine",
		"vision_and_embedding_injection_provenance",
		"cpu_vs_cuda_vision_feature_delta_observed_and_bounded",
		"decoder_provider_delta_fixed_vision_embed_observed",
		"total_provider_delta_observed",
		"cpu_chunking_invariant_bitwise",
		"cuda_chunking_sensitive_non_invariant",
		"chunk_embeddings_slice_invariant_all_runs",
		"cuda_chunk_final_kv_layer_boundary_pattern",
		"cuda_chunk_first_prefix_divergence_observed",
		"fresh_engine_determinism_exact",
		"published_and_candidate_artifacts_unmodified",
		"source_manifest_inputs_recorded",
	}
}

func kvLayerExact(diffs []kvDiff, layer int) (bool, bool) {
	found := false
	exact := true
	for _, d := range diffs {
		if d.Layer == layer {
			found = true
			exact = exact && d.Exact
		}
	}
	return found, exact
}

func kvAllExactKV(diffs []kvDiff) bool {
	if len(diffs) == 0 {
		return false
	}
	for _, d := range diffs {
		if !d.Exact {
			return false
		}
	}
	return true
}

func comparisonFullyExact(c comparisonRecord) bool {
	if !c.Logits.Exact || !c.Hidden.Exact || !c.Embeddings.Exact || !c.VisionFeatures.Exact || !kvAllExactKV(c.KV) {
		return false
	}
	for _, ok := range c.VisionDeepstackEq {
		if !ok {
			return false
		}
	}
	return true
}

func baseRunID(contract, provider string) string {
	if provider == "cuda" {
		return contract + "_cuda_single_ecpu"
	}
	return contract + "_" + provider + "_single"
}

func makeChunkRows(runs map[string]runtimeRun) ([]chunkRow, error) {
	out := []chunkRow{}
	for _, contract := range []string{"v3", "v4"} {
		for _, provider := range []string{"cpu", "cuda"} {
			baseID := baseRunID(contract, provider)
			base, ok := runs[baseID]
			if !ok {
				return nil, fmt.Errorf("missing base run %s", baseID)
			}
			baseEmb, _, err := flushChunks(base.diag)
			if err != nil {
				return nil, err
			}
			for _, chunkTokens := range chunkSizes {
				runID := fmt.Sprintf("%s_%s_chunk%d", contract, provider, chunkTokens)
				rr, ok := runs[runID]
				if !ok {
					return nil, fmt.Errorf("missing chunk run %s", runID)
				}
				emb, _, err := flushChunks(rr.diag)
				if err != nil {
					return nil, err
				}
				ld, err := logitsDiffFloats(rr.diag.Logits, base.diag.Logits)
				if err != nil {
					return nil, err
				}
				hd, err := diffFloats(rr.diag.Hidden, base.diag.Hidden)
				if err != nil {
					return nil, err
				}
				ed, err := diffFloats(emb, baseEmb)
				if err != nil {
					return nil, err
				}
				vd, err := diffFloats(rr.diag.VisionFeatures, base.diag.VisionFeatures)
				if err != nil {
					return nil, err
				}
				kv, err := kvRawDiff(rr.diag.KV, base.diag.KV)
				if err != nil {
					return nil, err
				}
				chunkEmbs := make([]chunkEmbeddingDiff, 0, len(rr.diag.Chunks))
				prefixes := make([][]kvPrefixDiff, 0, len(rr.diag.Chunks))
				for _, ch := range rr.diag.Chunks {
					if ch.End*expectedHiddenSize > len(baseEmb) || ch.Start < 0 || ch.Start >= ch.End {
						return nil, fmt.Errorf("chunk %s index %d range [%d,%d) outside base embeddings", runID, ch.Index, ch.Start, ch.End)
					}
					cd, err := diffFloats(ch.Embeddings, baseEmb[ch.Start*expectedHiddenSize:ch.End*expectedHiddenSize])
					if err != nil {
						return nil, err
					}
					chunkEmbs = append(chunkEmbs, chunkEmbeddingDiff{
						Index: ch.Index, Start: ch.Start, End: ch.End, MaskLen: ch.MaskLen, Embeddings: cd,
					})
					pref, err := diffKVPrefix(ch.KV, base.diag.KV)
					if err != nil {
						return nil, err
					}
					prefixes = append(prefixes, pref)
				}
				out = append(out, chunkRow{
					Contract: contract, Provider: provider, ChunkTokens: chunkTokens, BaseID: baseID,
					PrefillChunks:        rr.record.PrefillChunks,
					AttentionMaskLengths: append([]int(nil), rr.record.AttentionMaskLengths...),
					Logits:               ld, Hidden: hd, Embeddings: ed, VisionFeatures: vd, KV: kv,
					ChunkEmbeddings: chunkEmbs, KVChunkPrefix: prefixes,
				})
			}
		}
	}
	return out, nil
}

func comparableKVExact(run runtimeRun, expectedKVLen int, expectedHeads, expectedDim int) error {
	for _, kv := range run.diag.KV {
		if kv.Shape[0] != expectedHeads || kv.Shape[2] != expectedDim || kv.Shape[1] != kvLogicalLen {
			return fmt.Errorf("final KV %s shape=%v", kv.Name, kv.Shape)
		}
		if len(kv.Values) != expectedKVLen {
			return fmt.Errorf("final KV %s values=%d want %d", kv.Name, len(kv.Values), expectedKVLen)
		}
	}
	return nil
}

func validateRunInvariants(rr runtimeRun) error {
	r := rr.record
	if r.ID == "" || r.Contract == "" || r.Provider == "" || (r.Provider != "cpu" && r.Provider != "cuda") {
		return fmt.Errorf("invalid run identity")
	}
	if r.Contract != "v3" && r.Contract != "v4" {
		return fmt.Errorf("invalid contract %q", r.Contract)
	}
	if r.MaxNewTokens != 1 || r.PrefillChunkTokens <= 0 {
		return fmt.Errorf("invalid max_new_tokens/prefill chunk tokens")
	}
	if r.PromptTokens != expectedPromptTokens || r.ImageTokens != expectedImageTokens {
		return fmt.Errorf("prompt/image tokens=%d/%d want %d/%d", r.PromptTokens, r.ImageTokens, expectedPromptTokens, expectedImageTokens)
	}
	if r.KVStorageLen != kvLogicalLen {
		return fmt.Errorf("kv storage len=%d want %d", r.KVStorageLen, kvLogicalLen)
	}
	if len(r.VisionDeepstack) != 3 || r.VisionFeatures.Length != visionFeatureLen || !r.VisionFinite {
		return fmt.Errorf("vision summary shape/finite invalid")
	}
	for k := 0; k < 3; k++ {
		if r.VisionDeepstack[k].Length != visionFeatureLen || !r.VisionDeepstack[k].Finite {
			return fmt.Errorf("deepstack %d summary invalid", k)
		}
	}
	if r.Embeddings.Length != expectedPromptTokens*expectedHiddenSize || !r.Embeddings.Finite {
		return fmt.Errorf("embeddings summary invalid len=%d", r.Embeddings.Length)
	}
	if r.Logits.Length != logitsLen || r.Hidden.Length != hiddenLen || !r.Logits.Finite || !r.Hidden.Finite {
		return fmt.Errorf("logits/hidden summary invalid len=%d/%d", r.Logits.Length, r.Hidden.Length)
	}
	if r.PrefillChunks != len(r.Chunks) || r.PrefillChunks <= 0 || len(r.AttentionMaskLengths) != r.PrefillChunks {
		return fmt.Errorf("prefill chunks/mask length mismatch chunks=%d masks=%d", r.PrefillChunks, len(r.AttentionMaskLengths))
	}
	if len(r.KV) != len(kvLayers)*2 || !r.KV[0].Finite {
		return fmt.Errorf("final KV summary count/finite invalid")
	}
	if err := comparableKVExact(rr, kvValuesLen, expectedKVHeads, expectedHeadDim); err != nil {
		return err
	}
	pos := 0
	for i, ch := range r.Chunks {
		if ch.Index != i || ch.Start != pos || ch.End <= ch.Start || ch.End-ch.Start > r.PrefillChunkTokens || ch.PastLen != ch.Start {
			return fmt.Errorf("chunk %d range/order invalid start=%d end=%d past=%d pos=%d", i, ch.Start, ch.End, ch.PastLen, pos)
		}
		if ch.MaskLen != r.AttentionMaskLengths[i] {
			return fmt.Errorf("chunk %d mask_len=%d want %d", i, ch.MaskLen, r.AttentionMaskLengths[i])
		}
		wantMask := ch.End
		if r.Contract == "v3" {
			wantMask = kvLogicalLen
		}
		if ch.MaskLen != wantMask {
			return fmt.Errorf("chunk %d mask_len=%d want %d", i, ch.MaskLen, wantMask)
		}
		if ch.End-ch.Start <= 0 || ch.Embeddings.Length != (ch.End-ch.Start)*expectedHiddenSize || !ch.Embeddings.Finite ||
			ch.Logits.Length != logitsLen || !ch.Logits.Finite || ch.Hidden.Length != hiddenLen || !ch.Hidden.Finite {
			return fmt.Errorf("chunk %d tensor summary invalid", i)
		}
		if len(ch.KV) != len(kvLayers)*2 {
			return fmt.Errorf("chunk %d kv count=%d", i, len(ch.KV))
		}
		for _, kv := range ch.KV {
			if kv.Shape[0] != expectedKVHeads || kv.Shape[1] != ch.End || kv.Shape[2] != expectedHeadDim ||
				kv.Length != expectedKVHeads*ch.End*expectedHeadDim || !kv.Finite {
				return fmt.Errorf("chunk %d kv %s shape=%v len=%d finite=%v", i, kv.Name, kv.Shape, kv.Length, kv.Finite)
			}
		}
		pos = ch.End
	}
	if pos != expectedPromptTokens {
		return fmt.Errorf("chunks end at %d want %d", pos, expectedPromptTokens)
	}
	wantChunks := (expectedPromptTokens + r.PrefillChunkTokens - 1) / r.PrefillChunkTokens
	if r.PrefillChunkTokens >= expectedPromptTokens {
		wantChunks = 1
	}
	if r.PrefillChunks != wantChunks {
		return fmt.Errorf("prefill chunks=%d want %d for chunk tokens=%d", r.PrefillChunks, wantChunks, r.PrefillChunkTokens)
	}
	return nil
}

func validateExecution(r runtimeRun) error {
	rrec := r.record
	e := rrec.Execution
	wantPolicy := "cpu_only"
	wantProvider := "cpu"
	wantStrict := false
	wantCudaInit := false
	if rrec.Provider == "cuda" {
		wantPolicy = "require_gpu"
		wantProvider = "cuda"
		wantStrict = true
		wantCudaInit = true
	}
	wantGraph := "3"
	if rrec.Contract == "v4" {
		wantGraph = "4"
	}
	if e.Policy != wantPolicy || e.Provider != wantProvider || e.StrictEP != wantStrict ||
		e.CUDAInitialized != wantCudaInit || e.ORTReportedVersion != "1.32.0" ||
		e.VisionProvider != rrec.Provider || e.DecoderProvider != rrec.Provider ||
		e.MaskProvider != "cpu" || e.GraphContractVersion != wantGraph ||
		e.Variant != runtimeVariant || e.ActivationDType != "float16" ||
		rrec.Policy != e.Policy {
		return fmt.Errorf("execution info mismatch: %+v", e)
	}
	wantEmbed := "cpu"
	if rrec.Provider == "cuda" && rrec.EmbedOnGPU {
		wantEmbed = "cuda"
	}
	if e.EmbedProvider != wantEmbed {
		return fmt.Errorf("embed provider=%s want %s", e.EmbedProvider, wantEmbed)
	}
	return nil
}

func isHex64(s string) bool {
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

func main() {
	ortLib := flag.String("ort-lib", "", "path to onnxruntime.dll")
	model2B := flag.String("model-2b", "models/vlm/wevisone-vl-2b-onnx", "published WeVisOne-VL-2B model dir (contract v3)")
	candidate2B := flag.String("candidate-2b", "", "candidate 2B contract v4 model dir")
	record2B := flag.String("record-2b", "", "Phase 47 2B conversion record JSON")
	fixture := flag.String("fixture", "tools/vlm_m1/fixtures/images/multi_5obj_480x480.png", "golden fixture image")
	goldenPath := flag.String("golden", "tools/vlm_m1/fixtures/m1_golden.json", "M1 golden JSON")
	repoRoot := flag.String("repo-root", ".", "repository root for source hashing")
	outPath := flag.String("out", "", "output report JSON path")
	flag.Parse()
	fail := func(err error) {
		fmt.Fprintf(os.Stderr, "%s %v\n", runnerPrefix, err)
		os.Exit(1)
	}
	if *ortLib == "" || *candidate2B == "" || *record2B == "" || *outPath == "" {
		fail(errors.New("required flags: -ort-lib -candidate-2b -record-2b -out"))
	}
	if err := runReport(*ortLib, *model2B, *candidate2B, *record2B, *fixture, *goldenPath, *repoRoot, *outPath); err != nil {
		fail(err)
	}
}

func runReport(ortLib, model2B, candidate2B, record2B, fixturePath, goldenPath, repoRoot, outPath string) error {
	host, err := collectHostInfo()
	if err != nil {
		return fmt.Errorf("collect host info: %w", err)
	}
	if _, err := os.Stat(filepath.Join(model2B, "manifest.json")); err != nil {
		return fmt.Errorf("model-2b: %w", err)
	}
	if _, err := os.Stat(filepath.Join(candidate2B, "manifest.json")); err != nil {
		return fmt.Errorf("candidate-2b: %w", err)
	}

	fixtureHash, err := sha256File(fixturePath)
	if err != nil {
		return fmt.Errorf("hash fixture: %w", err)
	}
	if fixtureHash.SHA256 != fixtureSHA || fixtureHash.Bytes != fixtureBytes {
		return fmt.Errorf("fixture sha/bytes=%s/%d want %s/%d", fixtureHash.SHA256, fixtureHash.Bytes, fixtureSHA, fixtureBytes)
	}
	goldenRaw, err := os.ReadFile(goldenPath)
	if err != nil {
		return fmt.Errorf("read golden: %w", err)
	}
	goldenHash := fileHash{SHA256: sha256Hex(goldenRaw), Bytes: int64(len(goldenRaw))}
	if goldenHash.SHA256 != goldenJSONSHA {
		return fmt.Errorf("golden json sha=%s want %s", goldenHash.SHA256, goldenJSONSHA)
	}
	gc, err := findGolden(goldenRaw, goldenCaseID)
	if err != nil {
		return err
	}
	chatHash := sha256Hex([]byte(gc.ChatText))
	if chatHash != gc.ChatTextSHA256 || strings.TrimSpace(gc.ChatText) == "" {
		return fmt.Errorf("golden chat_text sha mismatch: got %s golden %s", chatHash, gc.ChatTextSHA256)
	}
	if gc.Image.SHA256 != fixtureHash.SHA256 || gc.Image.Bytes != fixtureHash.Bytes {
		return fmt.Errorf("golden image metadata does not match fixture")
	}
	if len(gc.InputIDs) != expectedPromptTokens || gc.NVisualTokens != expectedImageTokens ||
		gc.NImageTokens != expectedImageTokens || gc.ExpectedDecodeNextTokenID != expectedTop1ID {
		return fmt.Errorf("golden case metadata mismatch")
	}
	img, err := loadImage(fixturePath)
	if err != nil {
		return fmt.Errorf("load fixture image: %w", err)
	}

	conversion, err := validateConversionRecord(record2B)
	if err != nil {
		return err
	}
	publishedExpectedDecoder := fileHash{SHA256: publishedDecoderSHA, Bytes: publishedDecoderBytes}
	publishedExpectedData := fileHash{SHA256: publishedDataSHA, Bytes: publishedDataBytes}
	publishedEv, _, _, err := inspectManifest("published_2b_v3", model2B, runtimeVariant, publishedManifestSHA, publishedManifestBytes, publishedGraphVersion, publishedActiveVariant, publishedExpectedDecoder, publishedExpectedData)
	if err != nil {
		return err
	}
	candidateExpectedDecoder := fileHash{SHA256: candidateDecoderSHA, Bytes: candidateDecoderBytes}
	candidateExpectedData := fileHash{SHA256: candidateDataSHA, Bytes: candidateDataBytes}
	candidateEv, _, _, err := inspectManifest("candidate_2b_v4", candidate2B, runtimeVariant, candidateManifestSHA, candidateManifestBytes, candidateGraphVersion, candidateActiveVariant, candidateExpectedDecoder, candidateExpectedData)
	if err != nil {
		return err
	}
	prePubSnap, err := takeArtifactSnapshot(model2B)
	if err != nil {
		return fmt.Errorf("snapshot published artifact: %w", err)
	}
	preCandSnap, err := takeArtifactSnapshot(candidate2B)
	if err != nil {
		return fmt.Errorf("snapshot candidate artifact: %w", err)
	}

	runtimeSourceHashes := map[string]fileHash{}
	for _, rel := range runtimeSourceIDs {
		fh, err := sha256File(filepath.Join(repoRoot, filepath.FromSlash(rel)))
		if err != nil {
			return fmt.Errorf("hash runtime source %s: %w", rel, err)
		}
		runtimeSourceHashes[rel] = fh
	}

	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Minute)
	defer cancel()
	runs := map[string]runtimeRun{}
	order := []string{}
	dirFor := func(contract string) string {
		if contract == "v3" {
			return model2B
		}
		return candidate2B
	}

	groups := []struct {
		Contract string
		Provider string
		Chunk    int
		EmbedGPU bool
		Specs    []runSpec
	}{}
	for _, contract := range []string{"v3", "v4"} {
		for _, provider := range []string{"cpu", "cuda"} {
			groups = append(groups, struct {
				Contract string
				Provider string
				Chunk    int
				EmbedGPU bool
				Specs    []runSpec
			}{contract, provider, singleChunkTokens, false, []runSpec{{
				ID: baseRunID(contract, provider), Contract: contract, Provider: provider,
				MaxNewTokens: 1, PrefillChunkTokens: singleChunkTokens,
				VisionSource: "computed", EmbeddingSource: "computed",
			}}})
		}
	}
	for _, contract := range []string{"v3", "v4"} {
		groups = append(groups, struct {
			Contract string
			Provider string
			Chunk    int
			EmbedGPU bool
			Specs    []runSpec
		}{contract, "cuda", singleChunkTokens, true, []runSpec{{
			ID: contract + "_cuda_single_egpu", Contract: contract, Provider: "cuda",
			MaxNewTokens: 1, PrefillChunkTokens: singleChunkTokens, EmbedOnGPU: true,
			VisionSource: "computed", EmbeddingSource: "computed",
		}}})
	}
	for _, contract := range []string{"v3", "v4"} {
		for _, provider := range []string{"cpu", "cuda"} {
			for _, chunkTokens := range chunkSizes {
				groups = append(groups, struct {
					Contract string
					Provider string
					Chunk    int
					EmbedGPU bool
					Specs    []runSpec
				}{contract, provider, chunkTokens, false, []runSpec{{
					ID: fmt.Sprintf("%s_%s_chunk%d", contract, provider, chunkTokens), Contract: contract, Provider: provider,
					MaxNewTokens: 1, PrefillChunkTokens: chunkTokens,
					VisionSource: "computed", EmbeddingSource: "computed",
				}}})
			}
		}
	}
	groups = append(groups, struct {
		Contract string
		Provider string
		Chunk    int
		EmbedGPU bool
		Specs    []runSpec
	}{"v3", "cuda", 128, true, []runSpec{{
		ID: "v3_cuda_chunk128_egpu", Contract: "v3", Provider: "cuda",
		MaxNewTokens: 1, PrefillChunkTokens: 128, EmbedOnGPU: true,
		VisionSource: "computed", EmbeddingSource: "computed",
	}}})

	for _, g := range groups {
		eng, err := openEngine(ctx, dirFor(g.Contract), ortLib, g.Contract, g.Provider, g.Chunk, g.EmbedGPU)
		if err != nil {
			return err
		}
		for _, spec := range g.Specs {
			res, err := executeRun(ctx, eng, img, gc.ChatText, spec)
			if err != nil {
				_ = eng.Destroy()
				return err
			}
			if err := validateRunInvariants(res); err != nil {
				_ = eng.Destroy()
				return fmt.Errorf("run %s invariant: %w", spec.ID, err)
			}
			if err := validateExecution(res); err != nil {
				_ = eng.Destroy()
				return fmt.Errorf("run %s execution: %w", spec.ID, err)
			}
			if _, dup := runs[spec.ID]; dup {
				_ = eng.Destroy()
				return fmt.Errorf("duplicate run id %s", spec.ID)
			}
			runs[spec.ID] = res
			order = append(order, spec.ID)
			fmt.Fprintf(os.Stderr, "%s run %s provider=%s contract=%s chunk=%d embed_gpu=%v chunks=%d logits_sha=%s\n",
				runnerPrefix, spec.ID, g.Provider, g.Contract, g.Chunk, g.EmbedGPU, res.record.PrefillChunks, res.record.Logits.SHA256[:16])
		}
		if err := eng.Destroy(); err != nil {
			return fmt.Errorf("destroy engine: %w", err)
		}
	}

	// Cross-feed CPU and CUDA vision features and embeddings in both decoders.
	makeVisionOverride := func(src runtimeRun) *vlm.PrefillVisionOverride {
		ov := &vlm.PrefillVisionOverride{
			ImageFeatures: append([]float32(nil), src.diag.VisionFeatures...),
		}
		for k := 0; k < 3; k++ {
			ov.Deepstack[k] = append([]float32(nil), src.diag.VisionDeepstack[k]...)
		}
		return ov
	}
	flattenEmb := func(src runtimeRun) ([]float32, error) {
		emb, _, err := flushChunks(src.diag)
		if err != nil {
			return nil, err
		}
		return append([]float32(nil), emb...), nil
	}
	cpuBase := runs["v3_cpu_single"]
	cudaBase := runs["v3_cuda_single_ecpu"]
	cudaGPUBase := runs["v3_cuda_single_egpu"]
	cpuVisionOv := makeVisionOverride(cpuBase)
	cudaVisionOv := makeVisionOverride(cudaBase)
	cudaEmb, err := flattenEmb(cudaBase)
	if err != nil {
		return err
	}
	cudaGPUEmb, err := flattenEmb(cudaGPUBase)
	if err != nil {
		return err
	}

	crossSpecs := []struct {
		GroupContract string
		GroupProvider string
		Spec          runSpec
	}{
		{"v3", "cpu", runSpec{ID: "v3_cpu_vision_cuda", Contract: "v3", Provider: "cpu", MaxNewTokens: 1, PrefillChunkTokens: singleChunkTokens,
			VisionSource: "inject_cuda", EmbeddingSource: "computed", VisionOverride: cudaVisionOv}},
		{"v3", "cpu", runSpec{ID: "v3_cpu_vision_cuda_emb_cpu", Contract: "v3", Provider: "cpu", MaxNewTokens: 1, PrefillChunkTokens: singleChunkTokens,
			VisionSource: "inject_cuda", EmbeddingSource: "inject_cuda_embed", VisionOverride: cudaVisionOv, Embeddings: cudaEmb}},
		{"v3", "cpu", runSpec{ID: "v3_cpu_vision_cuda_emb_gpu", Contract: "v3", Provider: "cpu", MaxNewTokens: 1, PrefillChunkTokens: singleChunkTokens,
			VisionSource: "inject_cuda", EmbeddingSource: "inject_gpu_embed", VisionOverride: cudaVisionOv, Embeddings: cudaGPUEmb}},
		{"v3", "cuda", runSpec{ID: "v3_cuda_vision_cuda", Contract: "v3", Provider: "cuda", MaxNewTokens: 1, PrefillChunkTokens: singleChunkTokens,
			VisionSource: "inject_cuda", EmbeddingSource: "computed", VisionOverride: cudaVisionOv}},
		{"v3", "cuda", runSpec{ID: "v3_cuda_vision_cuda_emb_cpu", Contract: "v3", Provider: "cuda", MaxNewTokens: 1, PrefillChunkTokens: singleChunkTokens,
			VisionSource: "inject_cuda", EmbeddingSource: "inject_cuda_embed", VisionOverride: cudaVisionOv, Embeddings: cudaEmb}},
		{"v3", "cuda", runSpec{ID: "v3_cuda_vision_cuda_emb_gpu", Contract: "v3", Provider: "cuda", MaxNewTokens: 1, PrefillChunkTokens: singleChunkTokens,
			VisionSource: "inject_cuda", EmbeddingSource: "inject_gpu_embed", VisionOverride: cudaVisionOv, Embeddings: cudaGPUEmb}},
		{"v3", "cuda", runSpec{ID: "v3_cuda_vision_cpu", Contract: "v3", Provider: "cuda", MaxNewTokens: 1, PrefillChunkTokens: singleChunkTokens,
			VisionSource: "inject_cpu", EmbeddingSource: "computed", VisionOverride: cpuVisionOv}},
	}
	for _, provider := range []string{"cpu", "cuda"} {
		eng, err := openEngine(ctx, model2B, ortLib, "v3", provider, singleChunkTokens, false)
		if err != nil {
			return err
		}
		for _, cs := range crossSpecs {
			if cs.GroupProvider != provider {
				continue
			}
			res, err := executeRun(ctx, eng, img, gc.ChatText, cs.Spec)
			if err != nil {
				_ = eng.Destroy()
				return err
			}
			if err := validateRunInvariants(res); err != nil {
				_ = eng.Destroy()
				return fmt.Errorf("run %s invariant: %w", cs.Spec.ID, err)
			}
			if err := validateExecution(res); err != nil {
				_ = eng.Destroy()
				return fmt.Errorf("run %s execution: %w", cs.Spec.ID, err)
			}
			if _, dup := runs[cs.Spec.ID]; dup {
				_ = eng.Destroy()
				return fmt.Errorf("duplicate run id %s", cs.Spec.ID)
			}
			runs[cs.Spec.ID] = res
			order = append(order, cs.Spec.ID)
			fmt.Fprintf(os.Stderr, "%s run %s provider=%s cross vision=%s embed=%s\n",
				runnerPrefix, cs.Spec.ID, provider, cs.Spec.VisionSource, cs.Spec.EmbeddingSource)
		}
		if err := eng.Destroy(); err != nil {
			return fmt.Errorf("destroy cross engine: %w", err)
		}
	}

	// Fresh-engine determinism repeat for the CUDA CPU-embed baseline.
	freshEng, err := openEngine(ctx, model2B, ortLib, "v3", "cuda", singleChunkTokens, false)
	if err != nil {
		return err
	}
	freshSpec := runSpec{ID: "v3_cuda_single_ecpu_fresh", Contract: "v3", Provider: "cuda",
		MaxNewTokens: 1, PrefillChunkTokens: singleChunkTokens, VisionSource: "computed", EmbeddingSource: "computed"}
	freshRes, err := executeRun(ctx, freshEng, img, gc.ChatText, freshSpec)
	if err != nil {
		_ = freshEng.Destroy()
		return err
	}
	if err := validateRunInvariants(freshRes); err != nil {
		_ = freshEng.Destroy()
		return fmt.Errorf("run %s invariant: %w", freshSpec.ID, err)
	}
	if err := validateExecution(freshRes); err != nil {
		_ = freshEng.Destroy()
		return fmt.Errorf("run %s execution: %w", freshSpec.ID, err)
	}
	runs[freshSpec.ID] = freshRes
	order = append(order, freshSpec.ID)
	if err := freshEng.Destroy(); err != nil {
		return fmt.Errorf("destroy fresh engine: %w", err)
	}

	comparisonSpecs := []struct {
		ID       string
		Category string
		A        string
		B        string
	}{
		{"det_v3_cuda_ecpu_fresh", "determinism", "v3_cuda_single_ecpu", "v3_cuda_single_ecpu_fresh"},
		{"embed_v3_single_cpu_vs_gpu", "embed_placement", "v3_cuda_single_ecpu", "v3_cuda_single_egpu"},
		{"embed_v4_single_cpu_vs_gpu", "embed_placement", "v4_cuda_single_ecpu", "v4_cuda_single_egpu"},
		{"embed_v3_chunk128_cpu_vs_gpu", "embed_placement", "v3_cuda_chunk128", "v3_cuda_chunk128_egpu"},
		{"provider_v3_total", "provider_decomposition", "v3_cpu_single", "v3_cuda_single_ecpu"},
		{"cross_v3_cpu_native_vs_vision_cuda", "provider_decomposition", "v3_cpu_single", "v3_cpu_vision_cuda"},
		{"cross_v3_cpu_vision_vs_inject_cpu_embed", "cross_feed", "v3_cpu_vision_cuda", "v3_cpu_vision_cuda_emb_cpu"},
		{"cross_v3_cpu_inject_cpu_vs_gpu_embed", "cross_feed", "v3_cpu_vision_cuda_emb_cpu", "v3_cpu_vision_cuda_emb_gpu"},
		{"cross_v3_cuda_vision_override", "cross_feed", "v3_cuda_single_ecpu", "v3_cuda_vision_cuda"},
		{"cross_v3_cuda_inject_cpu_embed", "cross_feed", "v3_cuda_single_ecpu", "v3_cuda_vision_cuda_emb_cpu"},
		{"cross_v3_cuda_inject_gpu_embed", "cross_feed", "v3_cuda_single_ecpu", "v3_cuda_vision_cuda_emb_gpu"},
		{"cross_v3_cuda_with_cpu_vision", "provider_decomposition", "v3_cuda_single_ecpu", "v3_cuda_vision_cpu"},
		{"cross_v3_decoder_fixed_vision_embed", "provider_decomposition", "v3_cpu_vision_cuda_emb_cpu", "v3_cuda_vision_cuda_emb_cpu"},
	}
	for _, contract := range []string{"v3", "v4"} {
		for _, provider := range []string{"cpu", "cuda"} {
			for _, chunkTokens := range chunkSizes {
				comparisonSpecs = append(comparisonSpecs, struct {
					ID       string
					Category string
					A        string
					B        string
				}{
					fmt.Sprintf("chunk_%s_%s_%d", contract, provider, chunkTokens), "chunking",
					baseRunID(contract, provider),
					fmt.Sprintf("%s_%s_chunk%d", contract, provider, chunkTokens),
				})
			}
		}
	}
	comparisons := make([]comparisonRecord, 0, len(comparisonSpecs))
	compMap := map[string]comparisonRecord{}
	for _, cs := range comparisonSpecs {
		c, err := makeComparison(cs.ID, cs.Category, cs.A, cs.B, runs)
		if err != nil {
			return err
		}
		comparisons = append(comparisons, c)
		compMap[c.ID] = c
	}

	chunkRows, err := makeChunkRows(runs)
	if err != nil {
		return err
	}
	embedDec := embedDecomposition{}
	if c, ok := compMap["embed_v3_single_cpu_vs_gpu"]; ok {
		embedDec.V3SinglePlacementEmbeddingsExact = c.Embeddings.Exact
		embedDec.V3SinglePlacementLogitsExact = c.Logits.Exact
	}
	if c, ok := compMap["embed_v4_single_cpu_vs_gpu"]; ok {
		embedDec.V4SinglePlacementEmbeddingsExact = c.Embeddings.Exact
		embedDec.V4SinglePlacementLogitsExact = c.Logits.Exact
	}
	if c, ok := compMap["embed_v3_chunk128_cpu_vs_gpu"]; ok {
		embedDec.V3Chunk128PlacementEmbeddingsExact = c.Embeddings.Exact
		embedDec.V3Chunk128PlacementLogitsExact = c.Logits.Exact
		embedDec.V3Chunk128PlacementChunkOutputsExact = c.ChunkOutputsExact
	}
	if c, ok := compMap["cross_v3_cpu_vision_vs_inject_cpu_embed"]; ok {
		embedDec.V3CPUEngineNativeVsInjectedEmbeddingsExact = c.Embeddings.Exact
		embedDec.V3CPUEngineNativeVsInjectedLogitsExact = c.Logits.Exact
	}
	if c, ok := compMap["cross_v3_cpu_inject_cpu_vs_gpu_embed"]; ok {
		embedDec.V3CPUEngineInjectedCPUvsGPUEmbeddingsExact = c.Embeddings.Exact
		embedDec.V3CPUEngineInjectedCPUvsGPULogitsExact = c.Logits.Exact
	}
	if c, ok := compMap["cross_v3_cuda_vision_override"]; ok {
		embedDec.V3CUDAEngineVisionOverrideExact = comparisonFullyExact(c)
	}
	if c, ok := compMap["cross_v3_cuda_inject_cpu_embed"]; ok {
		embedDec.V3CUDAEngineInjectedCPUEmbedExact = comparisonFullyExact(c)
	}
	if c, ok := compMap["cross_v3_cuda_inject_gpu_embed"]; ok {
		embedDec.V3CUDAEngineInjectedGPUEmbedExact = comparisonFullyExact(c)
	}
	if c, ok := compMap["provider_v3_total"]; ok {
		embedDec.ProviderTotalLogitsMaxAbsDiff = c.Logits.MaxAbsDiff
		embedDec.ProviderVisionFeaturesMaxAbsDiff = c.VisionFeatures.MaxAbsDiff
	}
	if c, ok := compMap["cross_v3_cpu_native_vs_vision_cuda"]; ok {
		embedDec.VisionContributionOnCPULogitsMaxAbsDiff = c.Logits.MaxAbsDiff
	}
	if c, ok := compMap["cross_v3_cuda_with_cpu_vision"]; ok {
		embedDec.VisionContributionOnCUDALogitsMaxAbsDiff = c.Logits.MaxAbsDiff
	}
	if c, ok := compMap["cross_v3_decoder_fixed_vision_embed"]; ok {
		embedDec.DecoderFixedVisionEmbedLogitsMaxAbsDiff = c.Logits.MaxAbsDiff
		embedDec.DecoderFixedVisionEmbedLogitsCosine = c.Logits.Cosine
		embedDec.DecoderFixedVisionEmbedEmbeddingsExact = c.Embeddings.Exact
		embedDec.DecoderFixedVisionEmbedVisionFeaturesExact = c.VisionFeatures.Exact
		embedDec.DecoderFixedVisionEmbedKVExact = kvAllExactKV(c.KV)
	}
	for _, row := range chunkRows {
		if row.Provider == "cpu" {
			embedDec.CPUChunkTotal++
			if row.Logits.Exact && row.Hidden.Exact && row.Embeddings.Exact && row.VisionFeatures.Exact && kvAllExactKV(row.KV) {
				embedDec.CPUChunkExactCount++
			}
		} else {
			embedDec.CUDAChunkTotal++
			if !row.Logits.Exact && row.Logits.Top1Equal && row.Logits.Cosine >= 0.999 &&
				row.Embeddings.Exact && row.VisionFeatures.Exact {
				embedDec.CUDAChunkSensitiveCount++
			}
		}
		for _, ce := range row.ChunkEmbeddings {
			embedDec.ChunkEmbeddingSliceTotal++
			if ce.Embeddings.Exact {
				embedDec.ChunkEmbeddingSliceExactCount++
			}
		}
		if len(row.KVChunkPrefix) > 0 {
			embedDec.FirstChunkKVPrefixTotal++
			anyNonExact := false
			for _, p := range row.KVChunkPrefix[0] {
				if !p.Exact {
					anyNonExact = true
				}
			}
			if anyNonExact {
				embedDec.FirstChunkKVPrefixNonExactCount++
			}
		}
	}

	gateChecks := []gateCheck{}
	addGate := func(id string, passed bool, detail string) {
		gateChecks = append(gateChecks, gateCheck{ID: id, Passed: passed, Detail: detail})
	}
	// Gate: golden fixture binding.
	goldenOK := fixtureHash.SHA256 == fixtureSHA && fixtureHash.Bytes == fixtureBytes &&
		goldenHash.SHA256 == goldenJSONSHA && gc.ChatTextSHA256 == chatHash &&
		gc.Image.SHA256 == fixtureHash.SHA256 && gc.Image.Bytes == fixtureHash.Bytes &&
		len(gc.InputIDs) == expectedPromptTokens && gc.NVisualTokens == expectedImageTokens &&
		gc.NImageTokens == expectedImageTokens && gc.ExpectedDecodeNextTokenID == expectedTop1ID
	addGate("golden_fixture_binding", goldenOK,
		fmt.Sprintf("fixture=%s golden=%s prompt=%d visual=%d expected_top1=%d", fixtureHash.SHA256[:16], goldenHash.SHA256[:16], len(gc.InputIDs), gc.NVisualTokens, gc.ExpectedDecodeNextTokenID))

	// Gate: prompt/image tokens.
	tokenOK := true
	tokenDetail := ""
	for _, id := range order {
		rr := runs[id]
		if rr.record.PromptTokens != expectedPromptTokens || rr.record.ImageTokens != expectedImageTokens {
			tokenOK = false
			tokenDetail = fmt.Sprintf("%s prompt=%d image=%d", id, rr.record.PromptTokens, rr.record.ImageTokens)
			break
		}
	}
	if tokenOK {
		tokenDetail = fmt.Sprintf("all %d runs prompt=%d image=%d", len(order), expectedPromptTokens, expectedImageTokens)
	}
	addGate("runtime_prompt_and_image_tokens_match_golden", tokenOK, tokenDetail)

	// Gate: finiteness.
	finiteOK := true
	finiteDetail := ""
	for _, id := range order {
		rr := runs[id]
		r := rr.record
		ok := r.VisionFinite && r.VisionFeatures.Finite && r.Embeddings.Finite && r.Logits.Finite && r.Hidden.Finite
		for _, ds := range r.VisionDeepstack {
			ok = ok && ds.Finite
		}
		for _, ch := range r.Chunks {
			ok = ok && ch.Embeddings.Finite && ch.Logits.Finite && ch.Hidden.Finite
			for _, kv := range ch.KV {
				ok = ok && kv.Finite
			}
		}
		for _, kv := range r.KV {
			ok = ok && kv.Finite
		}
		if !ok {
			finiteOK = false
			finiteDetail = id
			break
		}
	}
	if finiteOK {
		finiteDetail = fmt.Sprintf("all %d runs and chunk tensors finite", len(order))
	}
	addGate("all_outputs_finite", finiteOK, finiteDetail)

	// Gate: top-1 reproduction.
	topOK := true
	topDetail := ""
	for _, id := range order {
		rr := runs[id]
		if rr.record.LogitsTop1ID != expectedTop1ID {
			topOK = false
			topDetail = fmt.Sprintf("%s top1=%d", id, rr.record.LogitsTop1ID)
			break
		}
	}
	if topOK {
		topDetail = fmt.Sprintf("all %d runs top1=%d", len(order), expectedTop1ID)
	}
	addGate("expected_top1_token_reproduced", topOK, topDetail)

	// Gate: shape contract.
	shapeOK := true
	shapeDetail := ""
	for _, id := range order {
		if err := validateRunInvariants(runs[id]); err != nil {
			shapeOK = false
			shapeDetail = fmt.Sprintf("%s: %v", id, err)
			break
		}
	}
	if shapeOK {
		shapeDetail = fmt.Sprintf("all %d runs KV shape [heads,logical,headDim] and chunk coverage valid", len(order))
	}
	addGate("kv_and_chunk_observation_shape_contract", shapeOK, shapeDetail)

	// Gate: execution providers.
	execOK := true
	execDetail := ""
	for _, id := range order {
		if err := validateExecution(runs[id]); err != nil {
			execOK = false
			execDetail = fmt.Sprintf("%s: %v", id, err)
			break
		}
	}
	if execOK {
		execDetail = fmt.Sprintf("all %d runs strict EP/provider/embed placement verified", len(order))
	}
	addGate("execution_provider_and_embed_placement_verified", execOK, execDetail)

	// Gate: embed placement single v3/v4.
	c3 := compMap["embed_v3_single_cpu_vs_gpu"]
	c4 := compMap["embed_v4_single_cpu_vs_gpu"]
	placeOK := comparisonFullyExact(c3) && comparisonFullyExact(c4)
	placeDetail := fmt.Sprintf("v3 embExact=%v logitsExact=%v max=%g; v4 embExact=%v logitsExact=%v max=%g",
		c3.Embeddings.Exact, c3.Logits.Exact, c3.Logits.MaxAbsDiff, c4.Embeddings.Exact, c4.Logits.Exact, c4.Logits.MaxAbsDiff)
	addGate("embed_placement_invariant_single_v3_v4", placeOK, placeDetail)

	// Gate: embed placement chunk128.
	c128 := compMap["embed_v3_chunk128_cpu_vs_gpu"]
	place128OK := comparisonFullyExact(c128) && c128.ChunkOutputsExact
	addGate("embed_placement_invariant_cuda_chunk128", place128OK,
		fmt.Sprintf("embExact=%v logitsExact=%v chunkOutputsExact=%v max=%g", c128.Embeddings.Exact, c128.Logits.Exact, c128.ChunkOutputsExact, c128.Logits.MaxAbsDiff))

	// Gate: CPU engine injection exact.
	cpuInj1 := compMap["cross_v3_cpu_vision_vs_inject_cpu_embed"]
	cpuInj2 := compMap["cross_v3_cpu_inject_cpu_vs_gpu_embed"]
	cpuInjOK := comparisonFullyExact(cpuInj1) && comparisonFullyExact(cpuInj2)
	addGate("embed_injection_exact_cpu_engine", cpuInjOK,
		fmt.Sprintf("nativeVsInjected emb=%v logits=%v; injectedCpuVsGpu emb=%v logits=%v",
			cpuInj1.Embeddings.Exact, cpuInj1.Logits.Exact, cpuInj2.Embeddings.Exact, cpuInj2.Logits.Exact))

	// Gate: CUDA engine injection exact.
	cudaInjVision := compMap["cross_v3_cuda_vision_override"]
	cudaInjCPU := compMap["cross_v3_cuda_inject_cpu_embed"]
	cudaInjGPU := compMap["cross_v3_cuda_inject_gpu_embed"]
	cudaInjOK := comparisonFullyExact(cudaInjVision) && comparisonFullyExact(cudaInjCPU) && comparisonFullyExact(cudaInjGPU)
	addGate("embed_injection_exact_cuda_engine", cudaInjOK,
		fmt.Sprintf("visionOverride=%v cpuEmbed=%v gpuEmbed=%v",
			comparisonFullyExact(cudaInjVision), comparisonFullyExact(cudaInjCPU), comparisonFullyExact(cudaInjGPU)))

	// Gate: injection provenance.
	provOK := true
	provDetail := ""
	checkVisionProv := func(targetID, sourceID string) bool {
		t, s := runs[targetID], runs[sourceID]
		if !t.record.VisionInjected || t.record.VisionFeatures != s.record.VisionFeatures {
			return false
		}
		for k := 0; k < 3; k++ {
			if t.record.VisionDeepstack[k] != s.record.VisionDeepstack[k] {
				return false
			}
		}
		return true
	}
	checkEmbProv := func(targetID, sourceID string) bool {
		t, s := runs[targetID], runs[sourceID]
		return t.record.EmbeddingInjected && t.record.Embeddings == s.record.Embeddings
	}
	provPairs := []struct {
		target, visionSource, embedSource string
		visionChecks, embedChecks         bool
	}{
		{"v3_cpu_vision_cuda", "v3_cuda_single_ecpu", "", true, false},
		{"v3_cpu_vision_cuda_emb_cpu", "v3_cuda_single_ecpu", "v3_cuda_single_ecpu", true, true},
		{"v3_cpu_vision_cuda_emb_gpu", "v3_cuda_single_ecpu", "v3_cuda_single_egpu", true, true},
		{"v3_cuda_vision_cuda", "v3_cuda_single_ecpu", "", true, false},
		{"v3_cuda_vision_cuda_emb_cpu", "v3_cuda_single_ecpu", "v3_cuda_single_ecpu", true, true},
		{"v3_cuda_vision_cuda_emb_gpu", "v3_cuda_single_ecpu", "v3_cuda_single_egpu", true, true},
		{"v3_cuda_vision_cpu", "v3_cpu_single", "", true, false},
	}
	for _, p := range provPairs {
		if _, ok := runs[p.target]; !ok {
			continue
		}
		if p.visionChecks && !checkVisionProv(p.target, p.visionSource) {
			provOK = false
			provDetail = fmt.Sprintf("%s vision provenance mismatch vs %s", p.target, p.visionSource)
			break
		}
		if p.embedChecks && !checkEmbProv(p.target, p.embedSource) {
			provOK = false
			provDetail = fmt.Sprintf("%s embedding provenance mismatch vs %s", p.target, p.embedSource)
			break
		}
	}
	if provOK {
		provDetail = "all injected vision/embedding summaries exactly match source runs"
	}
	addGate("vision_and_embedding_injection_provenance", provOK, provDetail)

	// Gate: vision feature delta bounded.
	visionDelta := compMap["cross_v3_cpu_native_vs_vision_cuda"]
	visionOK := !visionDelta.VisionFeatures.Exact && visionDelta.VisionFeatures.MaxAbsDiff > 0 &&
		visionDelta.VisionFeatures.MaxAbsDiff < 1.0 && visionDelta.VisionFeatures.Cosine >= 0.999 &&
		visionDelta.Logits.Top1Equal && visionDelta.Logits.Cosine >= 0.999 &&
		!visionDelta.Logits.Exact && visionDelta.Logits.MaxAbsDiff > 0 && visionDelta.Logits.MaxAbsDiff < 1.0
	addGate("cpu_vs_cuda_vision_feature_delta_observed_and_bounded", visionOK,
		fmt.Sprintf("vision max=%g cos=%.9f logits max=%g cos=%.9f top1_equal=%v",
			visionDelta.VisionFeatures.MaxAbsDiff, visionDelta.VisionFeatures.Cosine, visionDelta.Logits.MaxAbsDiff, visionDelta.Logits.Cosine, visionDelta.Logits.Top1Equal))

	// Gate: decoder provider delta with fixed vision features and embeddings.
	decDelta := compMap["cross_v3_decoder_fixed_vision_embed"]
	decOK := !decDelta.Logits.Exact && decDelta.Logits.MaxAbsDiff > 0 && decDelta.Logits.Top1Equal &&
		decDelta.Logits.Cosine >= 0.999 && decDelta.Embeddings.Exact && decDelta.VisionFeatures.Exact
	addGate("decoder_provider_delta_fixed_vision_embed_observed", decOK,
		fmt.Sprintf("logits max=%g cos=%.9f top1_equal=%v embeddings_exact=%v vision_exact=%v",
			decDelta.Logits.MaxAbsDiff, decDelta.Logits.Cosine, decDelta.Logits.Top1Equal, decDelta.Embeddings.Exact, decDelta.VisionFeatures.Exact))

	// Gate: total provider delta.
	totalDelta := compMap["provider_v3_total"]
	totalOK := !totalDelta.Logits.Exact && totalDelta.Logits.MaxAbsDiff > 0 && totalDelta.Logits.Top1Equal &&
		totalDelta.Logits.Cosine >= 0.999 && !totalDelta.VisionFeatures.Exact &&
		!totalDelta.Embeddings.Exact
	addGate("total_provider_delta_observed", totalOK,
		fmt.Sprintf("logits max=%g cos=%.9f embeddings_exact=%v vision max=%g top1_equal=%v",
			totalDelta.Logits.MaxAbsDiff, totalDelta.Logits.Cosine, totalDelta.Embeddings.Exact, totalDelta.VisionFeatures.MaxAbsDiff, totalDelta.Logits.Top1Equal))

	// Gate: CPU chunking exact.
	cpuChunkOK := embedDec.CPUChunkExactCount == embedDec.CPUChunkTotal && embedDec.CPUChunkTotal == 6
	addGate("cpu_chunking_invariant_bitwise", cpuChunkOK,
		fmt.Sprintf("cpu exact chunk rows=%d/%d", embedDec.CPUChunkExactCount, embedDec.CPUChunkTotal))

	// Gate: CUDA chunking sensitive.
	cudaChunkOK := embedDec.CUDAChunkSensitiveCount == embedDec.CUDAChunkTotal && embedDec.CUDAChunkTotal == 6
	addGate("cuda_chunking_sensitive_non_invariant", cudaChunkOK,
		fmt.Sprintf("cuda non-exact top1-equal chunk rows=%d/%d", embedDec.CUDAChunkSensitiveCount, embedDec.CUDAChunkTotal))

	// Gate: chunk embedding slices invariant.
	sliceOK := embedDec.ChunkEmbeddingSliceExactCount == embedDec.ChunkEmbeddingSliceTotal && embedDec.ChunkEmbeddingSliceTotal > 0
	addGate("chunk_embeddings_slice_invariant_all_runs", sliceOK,
		fmt.Sprintf("chunk embedding slices exact=%d/%d", embedDec.ChunkEmbeddingSliceExactCount, embedDec.ChunkEmbeddingSliceTotal))

	// Gate: CUDA chunk final KV layer boundary pattern.
	kvPatternOK := true
	kvPatternDetail := ""
	for _, row := range chunkRows {
		if row.Provider != "cuda" {
			continue
		}
		has0, exact0 := kvLayerExact(row.KV, 0)
		has13, exact13 := kvLayerExact(row.KV, 13)
		has27, exact27 := kvLayerExact(row.KV, 27)
		if !has0 || !has13 || !has27 {
			kvPatternOK = false
			kvPatternDetail = fmt.Sprintf("%s/%s/%d missing layer observation", row.Contract, row.Provider, row.ChunkTokens)
			break
		}
		wantL0 := row.ChunkTokens >= 128
		if exact0 != wantL0 || exact13 || exact27 {
			kvPatternOK = false
			kvPatternDetail = fmt.Sprintf("%s/%d layer_exact=[0:%v,13:%v,27:%v] want [0:%v,13:false,27:false]",
				row.Contract, row.ChunkTokens, exact0, exact13, exact27, wantL0)
			break
		}
	}
	if kvPatternOK {
		kvPatternDetail = "cuda chunks show layer-0 exact only for chunk>=128 and deeper layers non-exact"
	}
	addGate("cuda_chunk_final_kv_layer_boundary_pattern", kvPatternOK, kvPatternDetail)

	// Gate: first chunk KV prefix divergence.
	prefixOK := embedDec.FirstChunkKVPrefixNonExactCount == 6 && embedDec.FirstChunkKVPrefixTotal == 12
	addGate("cuda_chunk_first_prefix_divergence_observed", prefixOK,
		fmt.Sprintf("cuda first-chunk KV prefix non-exact rows=%d/%d", embedDec.FirstChunkKVPrefixNonExactCount, embedDec.FirstChunkKVPrefixTotal))

	// Gate: fresh-engine determinism.
	det := compMap["det_v3_cuda_ecpu_fresh"]
	detOK := comparisonFullyExact(det) && det.ChunkOutputsExact
	addGate("fresh_engine_determinism_exact", detOK,
		fmt.Sprintf("fresh-engine exact logits=%v hidden=%v embeddings=%v kv=%v chunkOutputs=%v",
			det.Logits.Exact, det.Hidden.Exact, det.Embeddings.Exact, kvAllExactKV(det.KV), det.ChunkOutputsExact))

	// Final artifact snapshots and source recording.
	postPubSnap, err := takeArtifactSnapshot(model2B)
	if err != nil {
		return fmt.Errorf("post snapshot published artifact: %w", err)
	}
	postCandSnap, err := takeArtifactSnapshot(candidate2B)
	if err != nil {
		return fmt.Errorf("post snapshot candidate artifact: %w", err)
	}
	markUnchanged(&publishedEv, prePubSnap, postPubSnap)
	markUnchanged(&candidateEv, preCandSnap, postCandSnap)
	artifactsOK := publishedEv.ManifestUnchanged && publishedEv.DecoderUnchanged && publishedEv.VisionUnchanged &&
		publishedEv.EmbedUnchanged && publishedEv.DataUnchanged &&
		candidateEv.ManifestUnchanged && candidateEv.DecoderUnchanged && candidateEv.VisionUnchanged &&
		candidateEv.EmbedUnchanged && candidateEv.DataUnchanged
	addGate("published_and_candidate_artifacts_unmodified", artifactsOK,
		fmt.Sprintf("published unchanged=%v candidate unchanged=%v", artifactsOK, artifactsOK))

	sourceOK := len(runtimeSourceHashes) == len(runtimeSourceIDs)
	for _, rel := range runtimeSourceIDs {
		fh, ok := runtimeSourceHashes[rel]
		if !ok || !isHex64(fh.SHA256) || fh.Bytes <= 0 {
			sourceOK = false
		}
	}
	addGate("source_manifest_inputs_recorded", sourceOK,
		fmt.Sprintf("runtime source hashes recorded=%d want=%d", len(runtimeSourceHashes), len(runtimeSourceIDs)))

	runRecords := make([]runRecord, 0, len(order))
	for _, id := range order {
		runRecords = append(runRecords, runs[id].record)
	}
	gateAll := true
	for _, g := range gateChecks {
		if !g.Passed {
			gateAll = false
		}
	}
	if len(gateChecks) != len(gateIDList()) {
		return fmt.Errorf("gate count=%d want %d", len(gateChecks), len(gateIDList()))
	}
	method := "Live Go vision/vlm prefill attribution diagnostics on one Windows x64 host (NVIDIA GeForce RTX 4070 Ti 12 GiB, ONNX Runtime 1.32.0) with published WeVisOne-VL-2B fp16 contract v3 and repository-external Phase 47 contract v4 candidate, golden case multi_5obj_480x480 (260 prompt tokens, 225 visual tokens), greedy-argmax top-1 only (no decode loop), KV observation layers [0,13,27]; embed placement isolated via Config.EmbedOnGPU=false/true and cross-fed precomputed embeddings from CUDA-engine CPU-embed and CUDA-embed runs into CPU and CUDA decoders, plus CPU/CUDA vision overrides and a fixed-vision/embedding CPU-vs-CUDA decoder comparison; chunk sizes 64/128/256 vs single chunk 8192 with per-chunk embeddings/logits/hidden/KV and chunk-KV prefix comparisons against the single-chunk baseline; fresh-engine determinism repeat; no production default change."
	limitations := []string{
		"One 2B fp16 artifact pair (published contract v3 and repository-external Phase 47 v4 candidate), one golden case (multi_5obj_480x480, 260 prompt tokens), one Windows x64 host (RTX 4070 Ti 12 GiB, ONNX Runtime 1.32.0); no 4B, source-weight, multi-GPU, or cross-platform evidence.",
		"Prefill-only diagnostics with greedy top-1 only; no decode loop, no end-to-end generation, no task-quality or production-default claim.",
		"Embed-placement numerical neutrality is established only for fp16 embed_tokens.onnx on this prompt/chunk matrix; other variants, dtypes, graphs, or input shapes are not covered.",
		"CUDA chunk sensitivity is shown for prompt length 260 and chunk sizes 64/128/256; first-chunk KV prefix comparisons localize the discrepancy boundary but do not instrument CUDA kernels and do not prove the internal kernel mechanism.",
		"Per-chunk logits/hidden are the decoder outputs exposed by BenchmarkPrefillAttribution (final position of each chunk), not token-level logits for every prompt position.",
		"prefill_ms is single-run wall time recorded by the runtime diagnostic helper for embed+decoder prefill chunks (vision tower excluded) and is not a performance benchmark.",
		"Diagnostic evidence only: recommended=false, adopted=false, adoption_status=diagnostic_evidence_only_no_publish; published artifacts and production defaults are unchanged and no contract v4 rollout is performed.",
	}
	rep := report{
		Schema: schema, ReportType: reportType, GeneratedAt: time.Now().UTC().Format(time.RFC3339),
		RunnerPrefix: runnerPrefix, Method: method, Limitations: limitations, Host: host,
		Config: configEvidence{
			ModelFamily: modelFamily, ModelRevision: modelRevision, WeightsSHA256: weightsSHA256,
			Variant: runtimeVariant, Precision: "fp16", PublishedGraphVersion: publishedGraphVersion,
			CandidateGraphVersion: candidateGraphVersion, PublishedActiveVariant: publishedActiveVariant,
			CandidateActiveVariant: candidateActiveVariant, ExpectedPromptTokens: expectedPromptTokens,
			ExpectedImageTokens: expectedImageTokens, ExpectedTop1ID: expectedTop1ID,
			ExpectedKVLayers: append([]int(nil), kvLayers...), ExpectedKVHeads: expectedKVHeads,
			ExpectedHeadDim: expectedHeadDim, ExpectedKVLogicalLen: kvLogicalLen,
			ExpectedHiddenSize: expectedHiddenSize, SingleChunkTokens: singleChunkTokens,
			ChunkTokensSweep: append([]int(nil), chunkSizes...),
		},
		Fixture: fixtureEvidence{
			FixturePath: fixturePath, FixtureImage: fixtureHash, GoldenJSON: goldenHash,
			GoldenCaseID: goldenCaseID, ChatTextSHA256: gc.ChatTextSHA256, InputTokens: len(gc.InputIDs),
			ImageTokens: gc.NImageTokens, VisualTokens: gc.NVisualTokens,
			ExpectedDecodeNextTokenID: gc.ExpectedDecodeNextTokenID,
		},
		PublishedArtifact: publishedEv, CandidateArtifact: candidateEv, ConversionEvidence: conversion,
		RuntimeSources: runtimeSourceHashes, Runs: runRecords, Comparisons: comparisons,
		Analysis:   analysisEvidence{ChunkRows: chunkRows, EmbedDecomposition: embedDec},
		GateChecks: gateChecks, GateAllPassed: gateAll, Recommended: false, Adopted: false,
		PublishedArtifactModified: false, ProductionDefaultChanged: false,
		AdoptionStatus: "diagnostic_evidence_only_no_publish",
	}
	raw, err := json.MarshalIndent(rep, "", "  ")
	if err != nil {
		return fmt.Errorf("marshal report: %w", err)
	}
	raw = append(raw, '\n')
	if err := os.MkdirAll(filepath.Dir(outPath), 0o755); err != nil {
		return fmt.Errorf("mkdir report: %w", err)
	}
	if err := os.WriteFile(outPath, raw, 0o644); err != nil {
		return fmt.Errorf("write report: %w", err)
	}
	fh := sha256Hex(raw)
	fmt.Fprintf(os.Stderr, "%s wrote %s bytes=%d sha256=%s gates=%d/%d gate_all_passed=%v\n",
		runnerPrefix, outPath, len(raw), fh, countPassed(gateChecks), len(gateChecks), gateAll)
	if !gateAll {
		return fmt.Errorf("one or more gate checks failed (%d/%d passed)", countPassed(gateChecks), len(gateChecks))
	}
	return nil
}

func countPassed(gates []gateCheck) int {
	n := 0
	for _, g := range gates {
		if g.Passed {
			n++
		}
	}
	return n
}
