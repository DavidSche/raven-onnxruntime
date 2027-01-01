// Command multifixture produces the Phase 53 WeVisOne-VL-2B multi-fixture
// prefill contract/provider/embed attribution report. It runs all nine M1
// generate golden cases through published contract v3 and the Phase 47 v4
// candidate with CPU/CUDA execution and CUDA embed placement, then isolates
// the decoder provider delta with fixed vision inputs.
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
	"github.com/DavidSche/raven-onnxruntime/vision/vlm/imageproc"
)

const (
	schema       = "m53-prefill-multifixture-attribution-report-v1"
	reportType   = "vlm_m53_wevisone2b_prefill_multifixture_provider_contract_attribution"
	runnerPrefix = "multifixture:"

	expectedTop1ID     = 152670
	expectedKVLayers   = 3
	expectedKVHeads    = 8
	expectedHeadDim    = 128
	expectedHiddenSize = 2048
	singleChunkTokens  = 8192
	logitsLen          = 152680
	hiddenLen          = 2048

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

	goldenJSONSHA = "16dd06cf8b35a63db94f93872d6180fb27b95f97d9bca548b81640efdf6af99a"

	modelFamily            = "wevisone-vl"
	modelRevision          = "tencent/WeVisOne-VL-2B@fcf8c8ca7fa481b514005ef591c8b72bed39618a"
	weightsSHA256          = "5a843ab41b29946a712608a8f27e04149c5923d979d93973dac14ca4565f5f9e"
	runtimeVariant         = "fp16"
	publishedActiveVariant = "fp32"
	candidateActiveVariant = "fp16"
	publishedGraphVersion  = 3
	candidateGraphVersion  = 4

	diagnosticMaxLogitsAbsDiff = 0.25
	diagnosticMinLogitsCosine  = 0.999
	diagnosticMaxVisionAbsDiff = 4.0
	diagnosticMinVisionCosine  = 0.99
)

var (
	kvLayers        = []int{0, 13, 27}
	generateCaseIDs = []string{
		"square_1to1_1obj",
		"seg_square_1obj",
		"wide_2obj_640x320",
		"tall_1obj_320x640",
		"extreme_wide_1024x96",
		"ocr_chinese_512x256",
		"blank_empty_320x192",
		"multi_5obj_480x480",
		"no_match_unicorn_384x384",
	}
	runtimeSourceIDs = []string{
		"tools/vlm_m53/multifixture/main.go",
		"vision/qwen3vl/qwen3vl.go",
		"vision/vlm/benchmark_prefill.go",
		"vision/vlm/benchmark_prefill_attrib.go",
		"vision/vlm/config.go",
		"vision/vlm/engine.go",
		"vision/vlm/imageproc/config.go",
		"vision/vlm/imageproc/process.go",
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
	CaseID                    string   `json:"case_id"`
	FixturePath               string   `json:"fixture_path"`
	FixtureImage              fileHash `json:"fixture_image"`
	GoldenJSON                fileHash `json:"golden_json"`
	ChatTextSHA256            string   `json:"chat_text_sha256"`
	GoldenInputTokens         int      `json:"golden_input_tokens"`
	GoldenImageTokens         int      `json:"golden_image_tokens"`
	GoldenVisualTokens        int      `json:"golden_visual_tokens"`
	InputTokens               int      `json:"input_tokens"`
	ImageTokens               int      `json:"image_tokens"`
	VisualTokens              int      `json:"visual_tokens"`
	ExpectedDecodeNextTokenID int      `json:"expected_decode_next_token_id"`
}

type configEvidence struct {
	ModelFamily            string   `json:"model_family"`
	ModelRevision          string   `json:"model_revision"`
	WeightsSHA256          string   `json:"weights_sha256"`
	Variant                string   `json:"variant"`
	Precision              string   `json:"precision"`
	PublishedGraphVersion  int      `json:"published_graph_contract_version"`
	CandidateGraphVersion  int      `json:"candidate_graph_contract_version"`
	PublishedActiveVariant string   `json:"published_active_variant"`
	CandidateActiveVariant string   `json:"candidate_active_variant"`
	CaseIDs                []string `json:"case_ids"`
	ExpectedTop1ID         int      `json:"expected_top1_id"`
	ExpectedKVLayers       []int    `json:"expected_kv_layers"`
	ExpectedKVHeads        int      `json:"expected_kv_heads"`
	ExpectedHeadDim        int      `json:"expected_head_dim"`
	ExpectedHiddenSize     int      `json:"expected_hidden_size"`
	SingleChunkTokens      int      `json:"single_chunk_tokens"`
	MaxNewTokens           int      `json:"max_new_tokens"`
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
	CaseID               string          `json:"case_id"`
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

type caseRow struct {
	CaseID                             string  `json:"case_id"`
	PromptTokens                       int     `json:"prompt_tokens"`
	ImageTokens                        int     `json:"image_tokens"`
	VisualTokens                       int     `json:"visual_tokens"`
	ExpectedTop1ID                     int     `json:"expected_top1_id"`
	Top1AllMatch                       bool    `json:"top1_all_match"`
	TotalProviderLogitsMaxAbsDiff      float64 `json:"total_provider_logits_max_abs_diff"`
	TotalProviderLogitsCosine          float64 `json:"total_provider_logits_cosine"`
	TotalProviderVisionMaxAbsDiff      float64 `json:"total_provider_vision_max_abs_diff"`
	TotalProviderEmbeddingsExact       bool    `json:"total_provider_embeddings_exact"`
	TotalProviderLogitsExact           bool    `json:"total_provider_logits_exact"`
	ContractCUDALogitsExact            bool    `json:"contract_cuda_logits_exact"`
	ContractCPULogitsExact             bool    `json:"contract_cpu_logits_exact"`
	ContractCPULogitsMaxAbsDiff        float64 `json:"contract_cpu_logits_max_abs_diff"`
	ContractCPULogitsCosine            float64 `json:"contract_cpu_logits_cosine"`
	ContractCPUTop1Equal               bool    `json:"contract_cpu_top1_equal"`
	EmbedV3Exact                       bool    `json:"embed_v3_exact"`
	EmbedV4Exact                       bool    `json:"embed_v4_exact"`
	DecoderFixedVisionLogitsExact      bool    `json:"decoder_fixed_vision_logits_exact"`
	DecoderFixedVisionLogitsMaxAbsDiff float64 `json:"decoder_fixed_vision_logits_max_abs_diff"`
	DecoderFixedVisionLogitsCosine     float64 `json:"decoder_fixed_vision_logits_cosine"`
	DecoderFixedVisionTop1Equal        bool    `json:"decoder_fixed_vision_top1_equal"`
	DecoderFixedVisionEmbeddingsExact  bool    `json:"decoder_fixed_vision_embeddings_exact"`
	DecoderFixedVisionVisionExact      bool    `json:"decoder_fixed_vision_vision_exact"`
	DecoderFixedVisionKVExact          bool    `json:"decoder_fixed_vision_kv_exact"`
	V3CPUTop1ID                        int     `json:"v3_cpu_top1_id"`
	V3CUDATop1ID                       int     `json:"v3_cuda_top1_id"`
	V4CPUTop1ID                        int     `json:"v4_cpu_top1_id"`
	V4CUDATop1ID                       int     `json:"v4_cuda_top1_id"`
}

type matrixSummary struct {
	CaseCount                              int     `json:"case_count"`
	RunCount                               int     `json:"run_count"`
	ComparisonCount                        int     `json:"comparison_count"`
	ExpectedTop1ID                         int     `json:"expected_top1_id"`
	Top1AllMatchCases                      int     `json:"top1_all_match_cases"`
	TotalProviderTop1EqualCases            int     `json:"total_provider_top1_equal_cases"`
	TotalProviderLogitsNonExactCases       int     `json:"total_provider_logits_non_exact_cases"`
	TotalProviderLogitsMaxAbsDiff          float64 `json:"total_provider_logits_max_abs_diff"`
	TotalProviderLogitsMinCosine           float64 `json:"total_provider_logits_min_cosine"`
	TotalProviderVisionNonExactCases       int     `json:"total_provider_vision_non_exact_cases"`
	TotalProviderEmbeddingsNonExactCases   int     `json:"total_provider_embeddings_non_exact_cases"`
	TotalProviderVisionMaxAbsDiff          float64 `json:"total_provider_vision_max_abs_diff"`
	TotalProviderVisionMinCosine           float64 `json:"total_provider_vision_min_cosine"`
	ContractCUDALogitsExactCases           int     `json:"contract_cuda_logits_exact_cases"`
	ContractCPULogitsNonExactCases         int     `json:"contract_cpu_logits_non_exact_cases"`
	ContractCPUTop1EqualCases              int     `json:"contract_cpu_top1_equal_cases"`
	ContractCPULogitsMaxAbsDiff            float64 `json:"contract_cpu_logits_max_abs_diff"`
	ContractCPULogitsMinCosine             float64 `json:"contract_cpu_logits_min_cosine"`
	EmbedV3PlacementExactCases             int     `json:"embed_v3_placement_exact_cases"`
	EmbedV4PlacementExactCases             int     `json:"embed_v4_placement_exact_cases"`
	DecoderFixedVisionLogitsNonExactCases  int     `json:"decoder_fixed_vision_logits_non_exact_cases"`
	DecoderFixedVisionTop1EqualCases       int     `json:"decoder_fixed_vision_top1_equal_cases"`
	DecoderFixedVisionLogitsMaxAbsDiff     float64 `json:"decoder_fixed_vision_logits_max_abs_diff"`
	DecoderFixedVisionLogitsMinCosine      float64 `json:"decoder_fixed_vision_logits_min_cosine"`
	DecoderFixedVisionEmbeddingsExactCases int     `json:"decoder_fixed_vision_embeddings_exact_cases"`
	DecoderFixedVisionVisionExactCases     int     `json:"decoder_fixed_vision_vision_exact_cases"`
	DecoderFixedVisionKVNonExactCases      int     `json:"decoder_fixed_vision_kv_non_exact_cases"`
	CPUEmbedProviderRunCount               int     `json:"cpu_embed_provider_run_count"`
	CUDAEmbedProviderRunCount              int     `json:"cuda_embed_provider_run_count"`
}

type analysisEvidence struct {
	CaseRows []caseRow     `json:"case_rows"`
	Matrix   matrixSummary `json:"matrix"`
}

type gateCheck struct {
	ID     string `json:"id"`
	Passed bool   `json:"passed"`
	Detail string `json:"detail"`
}

type runSpec struct {
	ID                 string
	CaseID             string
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
	Fixtures                  []fixtureEvidence   `json:"fixtures"`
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
		ID: spec.ID, CaseID: spec.CaseID, Contract: spec.Contract, Provider: spec.Provider, Policy: exec.Policy,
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
		"golden_case_expected_top1_id_consistent",
		"runtime_prompt_and_image_tokens_match_manifest_preprocessing",
		"expected_run_matrix_complete",
		"all_outputs_finite",
		"expected_top1_token_reproduced",
		"kv_and_observation_shape_contract",
		"execution_provider_and_embed_placement_verified",
		"embed_placement_neutral_cuda_v3_all_cases",
		"embed_placement_neutral_cuda_v4_all_cases",
		"cuda_v3_v4_exact_capacity_all_cases",
		"cpu_v3_v4_topology_delta_bounded_all_cases",
		"cpu_v3_v4_topology_delta_observed",
		"total_provider_cpu_vs_cuda_top1_equal_all_cases",
		"total_provider_cpu_vs_cuda_delta_bounded_all_cases",
		"total_provider_delta_observed",
		"fixed_vision_embeddings_and_vision_exact_all_cases",
		"decoder_provider_delta_fixed_vision_top1_equal_all_cases",
		"decoder_provider_delta_fixed_vision_bounded_all_cases",
		"decoder_provider_delta_fixed_vision_observed",
		"published_and_candidate_artifacts_unmodified",
		"source_manifest_inputs_recorded",
	}
}

func runID(caseID, contract, provider string, embedGPU bool) string {
	if provider == "cuda" {
		suffix := "_cuda_single_ecpu"
		if embedGPU {
			suffix = "_cuda_single_egpu"
		}
		return caseID + "_" + contract + suffix
	}
	return caseID + "_" + contract + "_" + provider + "_single"
}

func expectedRunIDs() []string {
	ids := []string{}
	for _, caseID := range generateCaseIDs {
		ids = append(ids,
			runID(caseID, "v3", "cpu", false),
			runID(caseID, "v4", "cpu", false),
			runID(caseID, "v3", "cuda", false),
			runID(caseID, "v4", "cuda", false),
			runID(caseID, "v3", "cuda", true),
			runID(caseID, "v4", "cuda", true),
			caseID+"_v3_cpu_vision_cuda",
		)
	}
	return ids
}

type comparisonSpec struct {
	ID       string
	Category string
	A        string
	B        string
}

func comparisonSpecs() []comparisonSpec {
	specs := []comparisonSpec{}
	for _, caseID := range generateCaseIDs {
		specs = append(specs,
			comparisonSpec{"total_provider_" + caseID, "provider_decomposition", runID(caseID, "v3", "cpu", false), runID(caseID, "v3", "cuda", false)},
			comparisonSpec{"contract_cuda_" + caseID, "graph_contract", runID(caseID, "v3", "cuda", false), runID(caseID, "v4", "cuda", false)},
			comparisonSpec{"contract_cpu_" + caseID, "graph_contract", runID(caseID, "v3", "cpu", false), runID(caseID, "v4", "cpu", false)},
			comparisonSpec{"embed_v3_" + caseID, "embed_placement", runID(caseID, "v3", "cuda", false), runID(caseID, "v3", "cuda", true)},
			comparisonSpec{"embed_v4_" + caseID, "embed_placement", runID(caseID, "v4", "cuda", false), runID(caseID, "v4", "cuda", true)},
			comparisonSpec{"decoder_fixed_vision_" + caseID, "provider_decomposition", caseID + "_v3_cpu_vision_cuda", runID(caseID, "v3", "cuda", false)},
		)
	}
	return specs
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
	return c.Logits.Exact && c.Hidden.Exact && c.Embeddings.Exact && c.VisionFeatures.Exact &&
		c.VisionDeepstackEq[0] && c.VisionDeepstackEq[1] && c.VisionDeepstackEq[2] &&
		kvAllExactKV(c.KV) && c.ChunkOutputsExact
}

func comparableKVExact(run runtimeRun, promptTokens, expectedKVLen, expectedHeads, expectedDim int) error {
	for _, kv := range run.diag.KV {
		if kv.Shape[0] != expectedHeads || kv.Shape[2] != expectedDim || kv.Shape[1] != promptTokens {
			return fmt.Errorf("final KV %s shape=%v", kv.Name, kv.Shape)
		}
		if len(kv.Values) != expectedKVLen {
			return fmt.Errorf("final KV %s values=%d want %d", kv.Name, len(kv.Values), expectedKVLen)
		}
	}
	return nil
}

func validateRunInvariants(rr runtimeRun, fx fixtureEvidence) error {
	r := rr.record
	if r.ID == "" || r.CaseID != fx.CaseID || r.Contract == "" || r.Provider == "" || (r.Provider != "cpu" && r.Provider != "cuda") {
		return fmt.Errorf("invalid run identity case=%q", r.CaseID)
	}
	if r.Contract != "v3" && r.Contract != "v4" {
		return fmt.Errorf("invalid contract %q", r.Contract)
	}
	if r.MaxNewTokens != 1 || r.PrefillChunkTokens != singleChunkTokens {
		return fmt.Errorf("invalid max_new_tokens/prefill chunk tokens")
	}
	promptTokens := fx.InputTokens
	visionFeatureLen := fx.VisualTokens * expectedHiddenSize
	kvValuesLen := expectedKVHeads * promptTokens * expectedHeadDim
	if r.PromptTokens != promptTokens || r.ImageTokens != fx.ImageTokens || r.ImageTokens != fx.VisualTokens {
		return fmt.Errorf("prompt/image tokens=%d/%d want %d/%d", r.PromptTokens, r.ImageTokens, promptTokens, fx.ImageTokens)
	}
	if r.KVStorageLen != promptTokens {
		return fmt.Errorf("kv storage len=%d want %d", r.KVStorageLen, promptTokens)
	}
	if len(r.VisionDeepstack) != 3 || r.VisionFeatures.Length != visionFeatureLen || !r.VisionFinite {
		return fmt.Errorf("vision summary shape/finite invalid")
	}
	for k := 0; k < 3; k++ {
		if r.VisionDeepstack[k].Length != visionFeatureLen || !r.VisionDeepstack[k].Finite {
			return fmt.Errorf("deepstack %d summary invalid", k)
		}
	}
	if r.Embeddings.Length != promptTokens*expectedHiddenSize || !r.Embeddings.Finite {
		return fmt.Errorf("embeddings summary invalid len=%d", r.Embeddings.Length)
	}
	if r.Logits.Length != logitsLen || r.Hidden.Length != hiddenLen || !r.Logits.Finite || !r.Hidden.Finite {
		return fmt.Errorf("logits/hidden summary invalid len=%d/%d", r.Logits.Length, r.Hidden.Length)
	}
	if r.PrefillChunks != 1 || len(r.Chunks) != 1 || len(r.AttentionMaskLengths) != 1 {
		return fmt.Errorf("single-chunk invariant violated chunks=%d records=%d masks=%d", r.PrefillChunks, len(r.Chunks), len(r.AttentionMaskLengths))
	}
	if r.AttentionMaskLengths[0] != promptTokens {
		return fmt.Errorf("attention mask length=%d want %d", r.AttentionMaskLengths[0], promptTokens)
	}
	if len(r.KV) != expectedKVLayers*2 || !r.KV[0].Finite {
		return fmt.Errorf("final KV summary count/finite invalid count=%d", len(r.KV))
	}
	if err := comparableKVExact(rr, promptTokens, kvValuesLen, expectedKVHeads, expectedHeadDim); err != nil {
		return err
	}
	ch := r.Chunks[0]
	if ch.Index != 0 || ch.Start != 0 || ch.End != promptTokens || ch.PastLen != 0 || ch.MaskLen != promptTokens {
		return fmt.Errorf("chunk range/order invalid index=%d start=%d end=%d past=%d mask=%d", ch.Index, ch.Start, ch.End, ch.PastLen, ch.MaskLen)
	}
	if ch.Embeddings.Length != promptTokens*expectedHiddenSize || !ch.Embeddings.Finite ||
		ch.Logits.Length != logitsLen || !ch.Logits.Finite || ch.Hidden.Length != hiddenLen || !ch.Hidden.Finite {
		return fmt.Errorf("chunk tensor summary invalid")
	}
	if len(ch.KV) != expectedKVLayers*2 {
		return fmt.Errorf("chunk kv count=%d", len(ch.KV))
	}
	for _, kv := range ch.KV {
		if kv.Shape[0] != expectedKVHeads || kv.Shape[1] != promptTokens || kv.Shape[2] != expectedHeadDim ||
			kv.Length != kvValuesLen || !kv.Finite {
			return fmt.Errorf("chunk kv %s shape=%v len=%d finite=%v", kv.Name, kv.Shape, kv.Length, kv.Finite)
		}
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
	if err := runReport(*ortLib, *model2B, *candidate2B, *record2B, *goldenPath, *repoRoot, *outPath); err != nil {
		fail(err)
	}
}

func runReport(ortLib, model2B, candidate2B, record2B, goldenPath, repoRoot, outPath string) error {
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

	goldenRaw, err := os.ReadFile(goldenPath)
	if err != nil {
		return fmt.Errorf("read golden: %w", err)
	}
	goldenHash := fileHash{SHA256: sha256Hex(goldenRaw), Bytes: int64(len(goldenRaw))}
	if goldenHash.SHA256 != goldenJSONSHA {
		return fmt.Errorf("golden json sha=%s want %s", goldenHash.SHA256, goldenJSONSHA)
	}
	fixtures := make([]fixtureEvidence, 0, len(generateCaseIDs))
	fixtureByCase := map[string]fixtureEvidence{}
	imageByCase := map[string]image.Image{}
	promptByCase := map[string]string{}
	for _, caseID := range generateCaseIDs {
		gc, err := findGolden(goldenRaw, caseID)
		if err != nil {
			return err
		}
		chatHash := sha256Hex([]byte(gc.ChatText))
		if chatHash != gc.ChatTextSHA256 || strings.TrimSpace(gc.ChatText) == "" {
			return fmt.Errorf("golden %s chat_text sha mismatch: got %s golden %s", caseID, chatHash, gc.ChatTextSHA256)
		}
		imagePath := filepath.ToSlash(filepath.Join(filepath.Dir(goldenPath), filepath.FromSlash(gc.Image.File)))
		fixtureHash, err := sha256File(imagePath)
		if err != nil {
			return fmt.Errorf("hash fixture %s: %w", caseID, err)
		}
		if fixtureHash.SHA256 != gc.Image.SHA256 || fixtureHash.Bytes != gc.Image.Bytes {
			return fmt.Errorf("golden %s image metadata does not match fixture: %s/%d vs %s/%d",
				caseID, fixtureHash.SHA256, fixtureHash.Bytes, gc.Image.SHA256, gc.Image.Bytes)
		}
		if len(gc.InputIDs) <= 0 || gc.NImageTokens <= 0 || gc.NVisualTokens <= 0 || gc.NImageTokens != gc.NVisualTokens {
			return fmt.Errorf("golden %s token metadata invalid", caseID)
		}
		img, err := loadImage(imagePath)
		if err != nil {
			return fmt.Errorf("load fixture image %s: %w", caseID, err)
		}
		imgCfg := imageproc.DefaultConfig()
		proc, err := imageproc.Process(img, imgCfg)
		if err != nil {
			return fmt.Errorf("preprocess fixture %s: %w", caseID, err)
		}
		runtimeVisual, err := proc.ImageGrid.VisualTokens(imgCfg.MergeSize)
		if err != nil {
			return fmt.Errorf("count fixture %s visual tokens: %w", caseID, err)
		}
		textTokens := len(gc.InputIDs) - gc.NImageTokens
		if textTokens <= 0 || runtimeVisual <= 0 {
			return fmt.Errorf("golden %s text/runtime visual token count invalid: text=%d visual=%d", caseID, textTokens, runtimeVisual)
		}
		fe := fixtureEvidence{
			CaseID: caseID, FixturePath: imagePath, FixtureImage: fixtureHash, GoldenJSON: goldenHash,
			ChatTextSHA256:    gc.ChatTextSHA256,
			GoldenInputTokens: len(gc.InputIDs), GoldenImageTokens: gc.NImageTokens, GoldenVisualTokens: gc.NVisualTokens,
			InputTokens: textTokens + runtimeVisual, ImageTokens: runtimeVisual, VisualTokens: runtimeVisual,
			ExpectedDecodeNextTokenID: gc.ExpectedDecodeNextTokenID,
		}
		fixtures = append(fixtures, fe)
		fixtureByCase[caseID] = fe
		imageByCase[caseID] = img
		promptByCase[caseID] = gc.ChatText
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

	type groupCfg struct {
		Contract string
		Provider string
		EmbedGPU bool
	}
	groups := []groupCfg{
		{"v3", "cuda", false},
		{"v4", "cuda", false},
		{"v3", "cuda", true},
		{"v4", "cuda", true},
		{"v3", "cpu", false},
		{"v4", "cpu", false},
	}
	recordRun := func(eng *vlm.Engine, caseID, prompt string, spec runSpec) error {
		res, err := executeRun(ctx, eng, imageByCase[caseID], prompt, spec)
		if err != nil {
			return err
		}
		if err := validateRunInvariants(res, fixtureByCase[caseID]); err != nil {
			return fmt.Errorf("run %s invariant: %w", spec.ID, err)
		}
		if err := validateExecution(res); err != nil {
			return fmt.Errorf("run %s execution: %w", spec.ID, err)
		}
		if _, dup := runs[spec.ID]; dup {
			return fmt.Errorf("duplicate run id %s", spec.ID)
		}
		runs[spec.ID] = res
		order = append(order, spec.ID)
		fmt.Fprintf(os.Stderr, "%s run %s case=%s provider=%s contract=%s embed_gpu=%v prompt=%d image=%d top1=%d logits_sha=%s\n",
			runnerPrefix, spec.ID, caseID, spec.Provider, spec.Contract, spec.EmbedOnGPU,
			res.record.PromptTokens, res.record.ImageTokens, res.record.LogitsTop1ID, res.record.Logits.SHA256[:16])
		return nil
	}
	for _, g := range groups {
		eng, err := openEngine(ctx, dirFor(g.Contract), ortLib, g.Contract, g.Provider, singleChunkTokens, g.EmbedGPU)
		if err != nil {
			return err
		}
		for _, caseID := range generateCaseIDs {
			spec := runSpec{
				ID: runID(caseID, g.Contract, g.Provider, g.EmbedGPU), CaseID: caseID,
				Contract: g.Contract, Provider: g.Provider, MaxNewTokens: 1,
				PrefillChunkTokens: singleChunkTokens, EmbedOnGPU: g.EmbedGPU,
				VisionSource: "computed", EmbeddingSource: "computed",
			}
			if err := recordRun(eng, caseID, promptByCase[caseID], spec); err != nil {
				_ = eng.Destroy()
				return err
			}
			if g.Contract == "v3" && g.Provider == "cpu" && !g.EmbedGPU {
				cudaBaseID := runID(caseID, "v3", "cuda", false)
				src, ok := runs[cudaBaseID]
				if !ok {
					_ = eng.Destroy()
					return fmt.Errorf("missing CUDA source %s for vision injection", cudaBaseID)
				}
				ov := &vlm.PrefillVisionOverride{ImageFeatures: append([]float32(nil), src.diag.VisionFeatures...)}
				for k := 0; k < 3; k++ {
					ov.Deepstack[k] = append([]float32(nil), src.diag.VisionDeepstack[k]...)
				}
				inj := runSpec{
					ID: caseID + "_v3_cpu_vision_cuda", CaseID: caseID, Contract: "v3", Provider: "cpu",
					MaxNewTokens: 1, PrefillChunkTokens: singleChunkTokens,
					VisionSource: "injected:" + cudaBaseID, EmbeddingSource: "computed", VisionOverride: ov,
				}
				if err := recordRun(eng, caseID, promptByCase[caseID], inj); err != nil {
					_ = eng.Destroy()
					return err
				}
			}
		}
		if err := eng.Destroy(); err != nil {
			return fmt.Errorf("destroy engine: %w", err)
		}
	}

	compSpecs := comparisonSpecs()
	comparisons := make([]comparisonRecord, 0, len(compSpecs))
	compMap := map[string]comparisonRecord{}
	for _, cs := range compSpecs {
		c, err := makeComparison(cs.ID, cs.Category, cs.A, cs.B, runs)
		if err != nil {
			return err
		}
		comparisons = append(comparisons, c)
		compMap[c.ID] = c
	}

	caseRows := make([]caseRow, 0, len(generateCaseIDs))
	matrix := matrixSummary{
		CaseCount: len(generateCaseIDs), RunCount: len(order), ComparisonCount: len(comparisons),
		ExpectedTop1ID: expectedTop1ID, TotalProviderLogitsMinCosine: 1, TotalProviderVisionMinCosine: 1,
		ContractCPULogitsMinCosine: 1, DecoderFixedVisionLogitsMinCosine: 1,
	}
	for _, caseID := range generateCaseIDs {
		fx := fixtureByCase[caseID]
		rTotal := compMap["total_provider_"+caseID]
		rCC := compMap["contract_cuda_"+caseID]
		rCP := compMap["contract_cpu_"+caseID]
		rEv3 := compMap["embed_v3_"+caseID]
		rEv4 := compMap["embed_v4_"+caseID]
		rDec := compMap["decoder_fixed_vision_"+caseID]
		v3cpu := runs[runID(caseID, "v3", "cpu", false)].record
		v4cpu := runs[runID(caseID, "v4", "cpu", false)].record
		v3cuda := runs[runID(caseID, "v3", "cuda", false)].record
		v4cuda := runs[runID(caseID, "v4", "cuda", false)].record
		topAll := true
		for _, id := range []string{
			runID(caseID, "v3", "cpu", false), runID(caseID, "v4", "cpu", false),
			runID(caseID, "v3", "cuda", false), runID(caseID, "v4", "cuda", false),
			runID(caseID, "v3", "cuda", true), runID(caseID, "v4", "cuda", true),
			caseID + "_v3_cpu_vision_cuda",
		} {
			if runs[id].record.LogitsTop1ID != fx.ExpectedDecodeNextTokenID {
				topAll = false
			}
		}
		decVisionExact := rDec.VisionFeatures.Exact && rDec.VisionDeepstackEq[0] && rDec.VisionDeepstackEq[1] && rDec.VisionDeepstackEq[2]
		decKVExact := kvAllExactKV(rDec.KV)
		row := caseRow{
			CaseID: caseID, PromptTokens: fx.InputTokens, ImageTokens: fx.ImageTokens, VisualTokens: fx.VisualTokens,
			ExpectedTop1ID: fx.ExpectedDecodeNextTokenID, Top1AllMatch: topAll,
			TotalProviderLogitsMaxAbsDiff: rTotal.Logits.MaxAbsDiff, TotalProviderLogitsCosine: rTotal.Logits.Cosine,
			TotalProviderVisionMaxAbsDiff: rTotal.VisionFeatures.MaxAbsDiff,
			TotalProviderEmbeddingsExact:  rTotal.Embeddings.Exact, TotalProviderLogitsExact: rTotal.Logits.Exact,
			ContractCUDALogitsExact: comparisonFullyExact(rCC), ContractCPULogitsExact: rCP.Logits.Exact,
			ContractCPULogitsMaxAbsDiff: rCP.Logits.MaxAbsDiff, ContractCPULogitsCosine: rCP.Logits.Cosine,
			ContractCPUTop1Equal: rCP.Logits.Top1Equal,
			EmbedV3Exact:         comparisonFullyExact(rEv3), EmbedV4Exact: comparisonFullyExact(rEv4),
			DecoderFixedVisionLogitsExact: rDec.Logits.Exact, DecoderFixedVisionLogitsMaxAbsDiff: rDec.Logits.MaxAbsDiff,
			DecoderFixedVisionLogitsCosine: rDec.Logits.Cosine, DecoderFixedVisionTop1Equal: rDec.Logits.Top1Equal,
			DecoderFixedVisionEmbeddingsExact: rDec.Embeddings.Exact, DecoderFixedVisionVisionExact: decVisionExact,
			DecoderFixedVisionKVExact: decKVExact,
			V3CPUTop1ID:               v3cpu.LogitsTop1ID, V3CUDATop1ID: v3cuda.LogitsTop1ID,
			V4CPUTop1ID: v4cpu.LogitsTop1ID, V4CUDATop1ID: v4cuda.LogitsTop1ID,
		}
		caseRows = append(caseRows, row)
		if topAll {
			matrix.Top1AllMatchCases++
		}
		if rTotal.Logits.Top1Equal {
			matrix.TotalProviderTop1EqualCases++
		}
		if !rTotal.Logits.Exact {
			matrix.TotalProviderLogitsNonExactCases++
		}
		if rTotal.Logits.MaxAbsDiff > matrix.TotalProviderLogitsMaxAbsDiff {
			matrix.TotalProviderLogitsMaxAbsDiff = rTotal.Logits.MaxAbsDiff
		}
		if rTotal.Logits.Cosine < matrix.TotalProviderLogitsMinCosine {
			matrix.TotalProviderLogitsMinCosine = rTotal.Logits.Cosine
		}
		if !rTotal.VisionFeatures.Exact {
			matrix.TotalProviderVisionNonExactCases++
		}
		if rTotal.VisionFeatures.MaxAbsDiff > matrix.TotalProviderVisionMaxAbsDiff {
			matrix.TotalProviderVisionMaxAbsDiff = rTotal.VisionFeatures.MaxAbsDiff
		}
		if rTotal.VisionFeatures.Cosine < matrix.TotalProviderVisionMinCosine {
			matrix.TotalProviderVisionMinCosine = rTotal.VisionFeatures.Cosine
		}
		if !rTotal.Embeddings.Exact {
			matrix.TotalProviderEmbeddingsNonExactCases++
		}
		if comparisonFullyExact(rCC) {
			matrix.ContractCUDALogitsExactCases++
		}
		if !rCP.Logits.Exact {
			matrix.ContractCPULogitsNonExactCases++
		}
		if rCP.Logits.Top1Equal {
			matrix.ContractCPUTop1EqualCases++
		}
		if rCP.Logits.MaxAbsDiff > matrix.ContractCPULogitsMaxAbsDiff {
			matrix.ContractCPULogitsMaxAbsDiff = rCP.Logits.MaxAbsDiff
		}
		if rCP.Logits.Cosine < matrix.ContractCPULogitsMinCosine {
			matrix.ContractCPULogitsMinCosine = rCP.Logits.Cosine
		}
		if comparisonFullyExact(rEv3) {
			matrix.EmbedV3PlacementExactCases++
		}
		if comparisonFullyExact(rEv4) {
			matrix.EmbedV4PlacementExactCases++
		}
		if !rDec.Logits.Exact {
			matrix.DecoderFixedVisionLogitsNonExactCases++
		}
		if rDec.Logits.Top1Equal {
			matrix.DecoderFixedVisionTop1EqualCases++
		}
		if rDec.Logits.MaxAbsDiff > matrix.DecoderFixedVisionLogitsMaxAbsDiff {
			matrix.DecoderFixedVisionLogitsMaxAbsDiff = rDec.Logits.MaxAbsDiff
		}
		if rDec.Logits.Cosine < matrix.DecoderFixedVisionLogitsMinCosine {
			matrix.DecoderFixedVisionLogitsMinCosine = rDec.Logits.Cosine
		}
		if rDec.Embeddings.Exact {
			matrix.DecoderFixedVisionEmbeddingsExactCases++
		}
		if decVisionExact {
			matrix.DecoderFixedVisionVisionExactCases++
		}
		if !decKVExact {
			matrix.DecoderFixedVisionKVNonExactCases++
		}
	}
	for _, id := range order {
		switch runs[id].record.Execution.EmbedProvider {
		case "cpu":
			matrix.CPUEmbedProviderRunCount++
		case "cuda":
			matrix.CUDAEmbedProviderRunCount++
		}
	}

	gateChecks := []gateCheck{}
	addGate := func(id string, passed bool, detail string) {
		gateChecks = append(gateChecks, gateCheck{ID: id, Passed: passed, Detail: detail})
	}
	goldenOK := len(fixtures) == len(generateCaseIDs) && goldenHash.SHA256 == goldenJSONSHA
	goldenDetail := fmt.Sprintf("golden=%s fixtures=%d/%d", goldenHash.SHA256[:16], len(fixtures), len(generateCaseIDs))
	for _, fx := range fixtures {
		if fx.FixtureImage.SHA256 == "" || fx.FixtureImage.Bytes <= 0 || fx.ChatTextSHA256 == "" ||
			fx.GoldenInputTokens <= 0 || fx.GoldenImageTokens <= 0 || fx.GoldenVisualTokens <= 0 ||
			fx.GoldenImageTokens != fx.GoldenVisualTokens || fx.InputTokens <= 0 || fx.ImageTokens <= 0 || fx.ImageTokens != fx.VisualTokens || fx.InputTokens <= fx.ImageTokens {
			goldenOK = false
			goldenDetail = fmt.Sprintf("%s metadata invalid", fx.CaseID)
			break
		}
	}
	addGate("golden_fixture_binding", goldenOK, goldenDetail)

	topIDOK := true
	topIDDetail := fmt.Sprintf("all %d golden cases expected_top1=%d", len(fixtures), expectedTop1ID)
	for _, fx := range fixtures {
		if fx.ExpectedDecodeNextTokenID != expectedTop1ID {
			topIDOK = false
			topIDDetail = fmt.Sprintf("%s expected_top1=%d want %d", fx.CaseID, fx.ExpectedDecodeNextTokenID, expectedTop1ID)
			break
		}
	}
	addGate("golden_case_expected_top1_id_consistent", topIDOK, topIDDetail)

	tokenOK := true
	tokenDetail := fmt.Sprintf("all %d runs match manifest image-processor runtime token counts; golden runtime differences recorded per fixture", len(order))
	for _, id := range order {
		rr := runs[id]
		fx := fixtureByCase[rr.record.CaseID]
		if rr.record.PromptTokens != fx.InputTokens || rr.record.ImageTokens != fx.ImageTokens || rr.record.ImageTokens != fx.VisualTokens {
			tokenOK = false
			tokenDetail = fmt.Sprintf("%s prompt=%d image=%d want %d/%d", id, rr.record.PromptTokens, rr.record.ImageTokens, fx.InputTokens, fx.ImageTokens)
			break
		}
	}
	addGate("runtime_prompt_and_image_tokens_match_manifest_preprocessing", tokenOK, tokenDetail)

	matrixOK := len(order) == len(expectedRunIDs()) && len(runs) == len(expectedRunIDs())
	matrixDetail := fmt.Sprintf("runs=%d unique=%d want=%d", len(order), len(runs), len(expectedRunIDs()))
	if matrixOK {
		for _, id := range expectedRunIDs() {
			if _, ok := runs[id]; !ok {
				matrixOK = false
				matrixDetail = "missing run " + id
				break
			}
		}
	}
	addGate("expected_run_matrix_complete", matrixOK, matrixDetail)

	finiteOK := true
	finiteDetail := fmt.Sprintf("all %d runs and single-chunk tensors finite", len(order))
	for _, id := range order {
		r := runs[id].record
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
	addGate("all_outputs_finite", finiteOK, finiteDetail)

	topOK := matrix.Top1AllMatchCases == len(generateCaseIDs)
	topDetail := fmt.Sprintf("top1 matching cases=%d/%d", matrix.Top1AllMatchCases, len(generateCaseIDs))
	for _, id := range order {
		rr := runs[id]
		fx := fixtureByCase[rr.record.CaseID]
		if rr.record.LogitsTop1ID != fx.ExpectedDecodeNextTokenID {
			topOK = false
			topDetail = fmt.Sprintf("%s top1=%d want %d", id, rr.record.LogitsTop1ID, fx.ExpectedDecodeNextTokenID)
			break
		}
	}
	addGate("expected_top1_token_reproduced", topOK, topDetail)

	shapeOK := true
	shapeDetail := fmt.Sprintf("all %d runs single-chunk KV shape [8,promptLen,128] valid", len(order))
	for _, id := range order {
		rr := runs[id]
		if err := validateRunInvariants(rr, fixtureByCase[rr.record.CaseID]); err != nil {
			shapeOK = false
			shapeDetail = fmt.Sprintf("%s: %v", id, err)
			break
		}
	}
	addGate("kv_and_observation_shape_contract", shapeOK, shapeDetail)

	execOK := true
	execDetail := fmt.Sprintf("all %d runs strict EP/provider/embed placement verified", len(order))
	for _, id := range order {
		if err := validateExecution(runs[id]); err != nil {
			execOK = false
			execDetail = fmt.Sprintf("%s: %v", id, err)
			break
		}
	}
	addGate("execution_provider_and_embed_placement_verified", execOK, execDetail)

	addGate("embed_placement_neutral_cuda_v3_all_cases",
		matrix.EmbedV3PlacementExactCases == len(generateCaseIDs),
		fmt.Sprintf("v3 CUDA embed-placement fully exact cases=%d/%d", matrix.EmbedV3PlacementExactCases, len(generateCaseIDs)))
	addGate("embed_placement_neutral_cuda_v4_all_cases",
		matrix.EmbedV4PlacementExactCases == len(generateCaseIDs),
		fmt.Sprintf("v4 CUDA embed-placement fully exact cases=%d/%d", matrix.EmbedV4PlacementExactCases, len(generateCaseIDs)))
	addGate("cuda_v3_v4_exact_capacity_all_cases",
		matrix.ContractCUDALogitsExactCases == len(generateCaseIDs),
		fmt.Sprintf("v3 vs v4 CUDA fully exact cases=%d/%d", matrix.ContractCUDALogitsExactCases, len(generateCaseIDs)))
	cpuBoundOK := matrix.ContractCPULogitsMaxAbsDiff <= diagnosticMaxLogitsAbsDiff && matrix.ContractCPULogitsMinCosine >= diagnosticMinLogitsCosine
	addGate("cpu_v3_v4_topology_delta_bounded_all_cases", cpuBoundOK,
		fmt.Sprintf("CPU v3 vs v4 logits max=%g min_cos=%.9f (bounds max<=%g cos>=%g)",
			matrix.ContractCPULogitsMaxAbsDiff, matrix.ContractCPULogitsMinCosine, diagnosticMaxLogitsAbsDiff, diagnosticMinLogitsCosine))
	addGate("cpu_v3_v4_topology_delta_observed",
		matrix.ContractCPULogitsNonExactCases > 0,
		fmt.Sprintf("CPU v3 vs v4 non-exact logits cases=%d/%d top1_equal_cases=%d/%d",
			matrix.ContractCPULogitsNonExactCases, len(generateCaseIDs), matrix.ContractCPUTop1EqualCases, len(generateCaseIDs)))
	addGate("total_provider_cpu_vs_cuda_top1_equal_all_cases",
		matrix.TotalProviderTop1EqualCases == len(generateCaseIDs),
		fmt.Sprintf("CPU vs CUDA top1 equal cases=%d/%d", matrix.TotalProviderTop1EqualCases, len(generateCaseIDs)))
	totalBoundOK := matrix.TotalProviderLogitsMaxAbsDiff <= diagnosticMaxLogitsAbsDiff &&
		matrix.TotalProviderLogitsMinCosine >= diagnosticMinLogitsCosine &&
		matrix.TotalProviderVisionMaxAbsDiff <= diagnosticMaxVisionAbsDiff &&
		matrix.TotalProviderVisionMinCosine >= diagnosticMinVisionCosine
	addGate("total_provider_cpu_vs_cuda_delta_bounded_all_cases", totalBoundOK,
		fmt.Sprintf("total delta logits max=%g min_cos=%.9f vision max=%g min_cos=%.9f (bounds logits max<=%g cos>=%g vision max<=%g cos>=%g)",
			matrix.TotalProviderLogitsMaxAbsDiff, matrix.TotalProviderLogitsMinCosine,
			matrix.TotalProviderVisionMaxAbsDiff, matrix.TotalProviderVisionMinCosine,
			diagnosticMaxLogitsAbsDiff, diagnosticMinLogitsCosine, diagnosticMaxVisionAbsDiff, diagnosticMinVisionCosine))
	addGate("total_provider_delta_observed",
		matrix.TotalProviderLogitsNonExactCases > 0 || matrix.TotalProviderVisionNonExactCases > 0 || matrix.TotalProviderEmbeddingsNonExactCases > 0,
		fmt.Sprintf("total delta non-exact logits cases=%d/%d vision=%d/%d embeddings=%d/%d",
			matrix.TotalProviderLogitsNonExactCases, len(generateCaseIDs),
			matrix.TotalProviderVisionNonExactCases, len(generateCaseIDs),
			matrix.TotalProviderEmbeddingsNonExactCases, len(generateCaseIDs)))
	addGate("fixed_vision_embeddings_and_vision_exact_all_cases",
		matrix.DecoderFixedVisionEmbeddingsExactCases == len(generateCaseIDs) && matrix.DecoderFixedVisionVisionExactCases == len(generateCaseIDs),
		fmt.Sprintf("fixed-vision decoder cases embeddings_exact=%d/%d vision_exact=%d/%d",
			matrix.DecoderFixedVisionEmbeddingsExactCases, len(generateCaseIDs),
			matrix.DecoderFixedVisionVisionExactCases, len(generateCaseIDs)))
	addGate("decoder_provider_delta_fixed_vision_top1_equal_all_cases",
		matrix.DecoderFixedVisionTop1EqualCases == len(generateCaseIDs),
		fmt.Sprintf("fixed-vision decoder top1 equal cases=%d/%d", matrix.DecoderFixedVisionTop1EqualCases, len(generateCaseIDs)))
	decBoundOK := matrix.DecoderFixedVisionLogitsMaxAbsDiff <= diagnosticMaxLogitsAbsDiff &&
		matrix.DecoderFixedVisionLogitsMinCosine >= diagnosticMinLogitsCosine
	addGate("decoder_provider_delta_fixed_vision_bounded_all_cases", decBoundOK,
		fmt.Sprintf("fixed-vision decoder logits max=%g min_cos=%.9f (bounds max<=%g cos>=%g)",
			matrix.DecoderFixedVisionLogitsMaxAbsDiff, matrix.DecoderFixedVisionLogitsMinCosine,
			diagnosticMaxLogitsAbsDiff, diagnosticMinLogitsCosine))
	addGate("decoder_provider_delta_fixed_vision_observed",
		matrix.DecoderFixedVisionLogitsNonExactCases > 0 || matrix.DecoderFixedVisionKVNonExactCases > 0,
		fmt.Sprintf("fixed-vision decoder non-exact logits cases=%d/%d non-exact KV cases=%d/%d",
			matrix.DecoderFixedVisionLogitsNonExactCases, len(generateCaseIDs),
			matrix.DecoderFixedVisionKVNonExactCases, len(generateCaseIDs)))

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
	publishedOK := publishedEv.ManifestUnchanged && publishedEv.DecoderUnchanged && publishedEv.VisionUnchanged &&
		publishedEv.EmbedUnchanged && publishedEv.DataUnchanged
	candidateOK := candidateEv.ManifestUnchanged && candidateEv.DecoderUnchanged && candidateEv.VisionUnchanged &&
		candidateEv.EmbedUnchanged && candidateEv.DataUnchanged
	artifactsOK := publishedOK && candidateOK
	addGate("published_and_candidate_artifacts_unmodified", artifactsOK,
		fmt.Sprintf("published unchanged=%v candidate unchanged=%v", publishedOK, candidateOK))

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
	method := "Live Go vision/vlm prefill attribution diagnostics on one Windows x64 host (NVIDIA GeForce RTX 4070 Ti 12 GiB, ONNX Runtime 1.32.0) with published WeVisOne-VL-2B fp16 contract v3 and repository-external Phase 47 contract v4 candidate across all 9 M1 generate golden cases (runtime prompt lengths 95-260, runtime visual tokens 60-225; blank_empty_320x192 runs under manifest min_pixels=16384 producing 60 visual tokens vs M1 fixture processor min_pixels=65536 golden 77, golden input_ids=112 vs runtime 95; the other 8 cases match golden token counts), greedy-argmax top-1 only (no decode loop), KV observation layers [0,13,27]; CPU and CUDA single-chunk prefill, CUDA EmbedOnGPU=false/true placement, and CPU-engine execution with CUDA vision features injected to isolate a fixed-vision/embedding CPU-vs-CUDA decoder comparison; diagnostic logits bounds max_abs_diff<=0.25 and cosine>=0.999, vision bounds max_abs_diff<=4.0 and cosine>=0.99; no production default change."
	limitations := []string{
		"One 2B fp16 artifact pair (published contract v3 and repository-external Phase 47 v4 candidate), nine M1 generate golden cases from tools/vlm_m1/fixtures (one case per prompt/image geometry), one Windows x64 host (RTX 4070 Ti 12 GiB, ONNX Runtime 1.32.0); no 4B, source-weight, multi-GPU, or cross-platform evidence.",
		"Prefill-only diagnostics with greedy top-1 only; no decode loop, no end-to-end generation, no task-quality or production-default claim; the tenth M1 case obj_capture_square is not part of the generate-case matrix.",
		"Runtime preprocessing follows manifest image_processor min_pixels=16384/max_pixels=2073600; for blank_empty_320x192 this yields 60 visual tokens (runtime prompt 95), while M1 golden was generated with processor_config min_pixels=65536 yielding 77 visual tokens (golden input_ids=112); the other eight cases match golden token counts. Golden metadata is recorded per fixture and is not asserted equal to runtime tokens for that case.",
		"Diagnostic bounds (logits max_abs_diff<=0.25, cosine>=0.999; vision max_abs_diff<=4.0, cosine>=0.99) are reporting thresholds chosen for this attribution study, not model acceptance gates or production tolerances.",
		"The fixed-vision CPU-engine run injects CUDA Engine v3 vision features into a CPU engine with EmbedOnGPU=false; the comparison isolates the decoder provider delta for this injected-vision configuration only and does not cover other cross-feed combinations.",
		"All runs use a single prefill chunk (PrefillChunkTokens=8192 > prompt length) and MaxNewTokens=1; chunked-prefill and multi-token decode behavior are outside this phase and are covered by Phases 50-52 only on selected cases.",
		"prefill_ms is single-run wall time recorded by the runtime diagnostic helper for embed+decoder prefill (vision tower excluded) and is not a performance benchmark.",
		"Diagnostic evidence only: recommended=false, adopted=false, adoption_status=diagnostic_evidence_only_no_publish; published artifacts and production defaults are unchanged and no contract v4 rollout is performed.",
	}
	rep := report{
		Schema: schema, ReportType: reportType, GeneratedAt: time.Now().UTC().Format(time.RFC3339),
		RunnerPrefix: runnerPrefix, Method: method, Limitations: limitations, Host: host,
		Config: configEvidence{
			ModelFamily: modelFamily, ModelRevision: modelRevision, WeightsSHA256: weightsSHA256,
			Variant: runtimeVariant, Precision: "fp16", PublishedGraphVersion: publishedGraphVersion,
			CandidateGraphVersion: candidateGraphVersion, PublishedActiveVariant: publishedActiveVariant,
			CandidateActiveVariant: candidateActiveVariant, CaseIDs: append([]string(nil), generateCaseIDs...),
			ExpectedTop1ID: expectedTop1ID, ExpectedKVLayers: append([]int(nil), kvLayers...),
			ExpectedKVHeads: expectedKVHeads, ExpectedHeadDim: expectedHeadDim,
			ExpectedHiddenSize: expectedHiddenSize, SingleChunkTokens: singleChunkTokens, MaxNewTokens: 1,
		},
		Fixtures: fixtures, PublishedArtifact: publishedEv, CandidateArtifact: candidateEv,
		ConversionEvidence: conversion, RuntimeSources: runtimeSourceHashes,
		Runs: runRecords, Comparisons: comparisons,
		Analysis:   analysisEvidence{CaseRows: caseRows, Matrix: matrix},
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
