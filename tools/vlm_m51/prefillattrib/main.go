// Command prefillattrib produces the Phase 51 WeVisOne-VL-2B prefill
// numerical attribution report. It isolates the effects of contract v3
// capacity-shaped attention masks, contract v4 dynamic-length KV, CPU vs CUDA
// execution, prefill chunking, and vision-tower feature differences using the
// runtime's BenchmarkPrefillDiagnostics API on one golden fixture.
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
	schema       = "m51-prefill-attribution-report-v1"
	reportType   = "vlm_m51_prefill_capacity_provider_attribution"
	runnerPrefix = "prefillattrib:"

	goldenCaseID                   = "multi_5obj_480x480"
	expectedPromptTokens           = 260
	expectedImageTokens            = 225
	expectedKVLayers               = 3
	expectedKVHeads                = 8
	expectedHeadDim                = 128
	expectedTop1ID                 = 152670
	singleChunkTokens              = 8192
	chunkedTokens                  = 128
	expectedSingleChunks           = 1
	expectedChunkedChunks          = 3
	attentionMaskLengthModulus     = 32
	expectedCapacitySweepMaxNew    = 513
	maxNewTokensCapacitySweepFirst = 1
	maxNewTokensCapacitySweepLast  = 513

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
	recordOutputScatterND  = 0
	recordOutputDynamicKV  = 56
	recordConcatAxis       = 2

	sourceSchema    = "phase51-prefill-attribution-source-manifest-v1"
	sourceRoots     = "vision/vlm,vision/qwen3vl,tools/vlm_m51"
	sourceSuffixes  = ".go,.py"
	checkerExcluded = "prefillattribcheck"
)

var (
	kvLayers       = []int{0, 13, 27}
	runtimeSources = []string{
		"vision/vlm/benchmark_prefill.go",
		"vision/vlm/config.go",
		"vision/vlm/engine.go",
		"vision/vlm/kv_cache.go",
		"vision/vlm/manifest.go",
		"vision/vlm/mrope/mrope.go",
		"vision/vlm/prefill.go",
		"vision/vlm/sessions.go",
		"vision/qwen3vl/qwen3vl.go",
		"tools/vlm_m51/prefillattrib/main.go",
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
	SingleChunkTokens      int    `json:"single_chunk_tokens"`
	ChunkedTokens          int    `json:"chunked_tokens"`
	ExpectedSingleChunks   int    `json:"expected_single_chunks"`
	ExpectedChunkedChunks  int    `json:"expected_chunked_chunks"`
	AttentionMaskModulus   int    `json:"attention_mask_length_modulus"`
	LogicalLenModulus      int    `json:"logical_len_modulus"`
	CapacitySweepMaxNew    []int  `json:"capacity_sweep_max_new_tokens"`
	MaxNewTokensBound      int    `json:"max_new_tokens_context_bound"`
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

type runRecord struct {
	ID                   string          `json:"id"`
	Contract             string          `json:"contract"`
	Provider             string          `json:"provider"`
	Policy               string          `json:"policy"`
	MaxNewTokens         int             `json:"max_new_tokens"`
	PrefillChunkTokens   int             `json:"prefill_chunk_tokens"`
	VisionSource         string          `json:"vision_source"`
	VisionInjected       bool            `json:"vision_injected"`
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
	Logits               tensorSummary   `json:"logits"`
	LogitsTop1ID         int             `json:"logits_top1_id"`
	LogitsTop1Value      float64         `json:"logits_top1_value"`
	Hidden               tensorSummary   `json:"hidden"`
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
	VisionFeatures    diffSummary `json:"vision_features"`
	VisionDeepstackEq [3]bool     `json:"vision_deepstack_exact"`
	KV                []kvDiff    `json:"kv"`
}

type capacityRow struct {
	Contract              string `json:"contract"`
	Provider              string `json:"provider"`
	MaxNewTokens          int    `json:"max_new_tokens"`
	KVStorageLen          int    `json:"kv_storage_len"`
	CapacityMod           int    `json:"capacity_mod32"`
	LogicalMod            int    `json:"logical_mod32"`
	AttentionMaskLenFinal int    `json:"attention_mask_len_final"`
	LogitsExactVsMax1     bool   `json:"logits_exact_vs_max1"`
	HiddenExactVsMax1     bool   `json:"hidden_exact_vs_max1"`
	KVExactVsMax1         bool   `json:"kv_exact_vs_max1"`
}

type providerDecomposition struct {
	VisionFeaturesMaxAbsDiff                 float64 `json:"vision_features_max_abs_diff"`
	VisionFeaturesMeanAbsDiff                float64 `json:"vision_features_mean_abs_diff"`
	VisionFeaturesCosine                     float64 `json:"vision_features_cosine"`
	TotalLogitsMaxAbsDiff                    float64 `json:"total_logits_max_abs_diff"`
	TotalLogitsMeanAbsDiff                   float64 `json:"total_logits_mean_abs_diff"`
	TotalLogitsCosine                        float64 `json:"total_logits_cosine"`
	VisionContributionOnCPULogitsMaxAbs      float64 `json:"vision_contribution_on_cpu_logits_max_abs_diff"`
	VisionContributionOnCPULogitsMeanAbs     float64 `json:"vision_contribution_on_cpu_logits_mean_abs_diff"`
	VisionContributionOnCUDALogitsMaxAbs     float64 `json:"vision_contribution_on_cuda_logits_max_abs_diff"`
	VisionContributionOnCUDALogitsMeanAbs    float64 `json:"vision_contribution_on_cuda_logits_mean_abs_diff"`
	DecoderContributionWithCPUVisionMaxAbs   float64 `json:"decoder_contribution_with_cpu_vision_logits_max_abs_diff"`
	DecoderContributionWithCPUVisionMeanAbs  float64 `json:"decoder_contribution_with_cpu_vision_logits_mean_abs_diff"`
	DecoderContributionWithCUDUVisionMaxAbs  float64 `json:"decoder_contribution_with_cuda_vision_logits_max_abs_diff"`
	DecoderContributionWithCUDUVisionMeanAbs float64 `json:"decoder_contribution_with_cuda_vision_logits_mean_abs_diff"`
}

type analysisEvidence struct {
	CapacitySweep         []capacityRow         `json:"capacity_sweep"`
	ProviderDecomposition providerDecomposition `json:"provider_decomposition"`
	Mod32RuleObserved     bool                  `json:"mod32_rule_observed"`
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
	Limitations               []string            `json:"limitations"`
}

type runSpec struct {
	ID                 string
	Contract           string
	Provider           string
	MaxNewTokens       int
	PrefillChunkTokens int
	VisionSource       string
	Fresh              bool
}

type runtimeRun struct {
	record runRecord
	diag   *vlm.PrefillDiagnostics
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

func diffKV(a, b []kvSummary) ([]kvDiff, error) {
	if len(a) != len(b) {
		return nil, fmt.Errorf("kv observation count mismatch %d vs %d", len(a), len(b))
	}
	out := make([]kvDiff, 0, len(a))
	for i := range a {
		if a[i].Name != b[i].Name || a[i].Layer != b[i].Layer || a[i].Kind != b[i].Kind {
			return nil, fmt.Errorf("kv observation order/name mismatch at %d", i)
		}
		if a[i].SHA256 == b[i].SHA256 {
			out = append(out, kvDiff{Name: a[i].Name, Layer: a[i].Layer, Kind: a[i].Kind, Exact: true})
		} else {
			out = append(out, kvDiff{Name: a[i].Name, Layer: a[i].Layer, Kind: a[i].Kind, Exact: false})
		}
	}
	return out, nil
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

func summarizeKV(diag *vlm.PrefillDiagnostics) ([]kvSummary, error) {
	out := make([]kvSummary, 0, len(diag.KV))
	for _, kv := range diag.KV {
		if kv.Name == "" || kv.Layer < 0 || kv.Kind == "" {
			return nil, errors.New("invalid KV observation metadata")
		}
		wantLen := kv.Shape[0] * kv.Shape[1] * kv.Shape[2]
		if len(kv.Values) != wantLen {
			return nil, fmt.Errorf("KV %s value length=%d want %d", kv.Name, len(kv.Values), wantLen)
		}
		ts := summarizeFloats(kv.Values)
		out = append(out, kvSummary{
			Name: kv.Name, Layer: kv.Layer, Kind: kv.Kind, Shape: kv.Shape, Length: len(kv.Values),
			SHA256: ts.SHA256, Finite: ts.Finite, AbsMax: ts.AbsMax, MeanAbs: ts.MeanAbs,
		})
	}
	return out, nil
}

func executeRun(ctx context.Context, eng *vlm.Engine, img image.Image, prompt string, spec runSpec, override *vlm.PrefillVisionOverride) (runtimeRun, error) {
	req := vlm.Request{Prompt: prompt, MaxNewTokens: spec.MaxNewTokens, Temperature: 0}
	diag, err := eng.BenchmarkPrefillDiagnostics(ctx, img, req, kvLayers, override)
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
	logitsSummary := summarizeFloats(diag.Logits)
	hiddenSummary := summarizeFloats(diag.Hidden)
	topID, topVal := top1(diag.Logits)
	kv, err := summarizeKV(diag)
	if err != nil {
		return runtimeRun{}, fmt.Errorf("run %s: %w", spec.ID, err)
	}
	rec := runRecord{
		ID: spec.ID, Contract: spec.Contract, Provider: spec.Provider, Policy: exec.Policy,
		MaxNewTokens: spec.MaxNewTokens, PrefillChunkTokens: spec.PrefillChunkTokens,
		VisionSource: spec.VisionSource, VisionInjected: diag.VisionInjected, Execution: exec,
		PromptTokens: diag.PromptTokens, ImageTokens: diag.ImageTokens, PrefillChunks: diag.PrefillChunks,
		KVStorageLen: diag.KVStorageLen, AttentionMaskLengths: append([]int(nil), diag.AttentionMaskLengths...),
		PrefillMS: diag.PrefillMS, VisionFinite: visionFinite,
		VisionFeatures: visionSummary, VisionDeepstack: deepstackSummaries,
		Logits: logitsSummary, LogitsTop1ID: topID, LogitsTop1Value: topVal,
		Hidden: hiddenSummary, KV: kv,
	}
	return runtimeRun{record: rec, diag: diag}, nil
}

func openEngine(ctx context.Context, modelDir, ortLib, contract, provider string, chunk int) (*vlm.Engine, error) {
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
	eng, err := vlm.New(cfg)
	if err != nil {
		return nil, fmt.Errorf("open engine contract=%s provider=%s chunk=%d: %w", contract, provider, chunk, err)
	}
	return eng, nil
}

func gateIDList() []string {
	return []string{
		"golden_fixture_binding",
		"runtime_prompt_and_image_tokens_match_golden",
		"all_outputs_finite",
		"expected_top1_token_reproduced",
		"kv_observation_shape_contract",
		"execution_provider_and_graph_contract_verified",
		"v3_cpu_capacity_invariant_bitwise",
		"v4_cpu_capacity_invariant_bitwise",
		"v3_cuda_capacity_mod32_equivalence_rule",
		"v4_cuda_capacity_invariant_bitwise",
		"contract_v3_v4_exact_capacity_cuda_exact_cpu_topology_delta",
		"contract_v4_ignores_max_new_tokens_bitwise",
		"cpu_chunking_invariant_bitwise",
		"cuda_chunking_sensitive_non_invariant",
		"determinism_in_session_bitwise",
		"determinism_fresh_engine_bitwise",
		"provider_vision_feature_delta_observed_and_bounded",
		"vision_override_exact_provenance",
		"cross_feed_isolates_vision_and_decoder_components",
		"provider_total_delta_observed",
		"published_and_candidate_artifacts_unmodified",
		"source_manifest_inputs_recorded",
	}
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

	// Bind fixture and golden metadata before any inference.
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
		return fmt.Errorf("golden image metadata does not match fixture: %s/%d vs %s/%d", gc.Image.SHA256, gc.Image.Bytes, fixtureHash.SHA256, fixtureHash.Bytes)
	}
	if len(gc.InputIDs) != expectedPromptTokens || gc.NVisualTokens != expectedImageTokens || gc.NImageTokens != expectedImageTokens || gc.ExpectedDecodeNextTokenID != expectedTop1ID {
		return fmt.Errorf("golden case metadata mismatch: input=%d visual=%d image=%d expected_top1=%d", len(gc.InputIDs), gc.NVisualTokens, gc.NImageTokens, gc.ExpectedDecodeNextTokenID)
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
	for _, rel := range runtimeSources {
		fh, err := sha256File(filepath.Join(repoRoot, filepath.FromSlash(rel)))
		if err != nil {
			return fmt.Errorf("hash runtime source %s: %w", rel, err)
		}
		runtimeSourceHashes[rel] = fh
	}

	// Base run matrix grouped by engine configuration so only one engine is
	// alive at a time (particularly important on the 12 GiB GPU).
	groups := []struct {
		Contract string
		Provider string
		Chunk    int
		Specs    []runSpec
	}{
		{"v3", "cpu", singleChunkTokens, []runSpec{
			{ID: "v3_cpu_max1", Contract: "v3", Provider: "cpu", MaxNewTokens: 1, PrefillChunkTokens: singleChunkTokens, VisionSource: "computed"},
			{ID: "v3_cpu_max1_repeat", Contract: "v3", Provider: "cpu", MaxNewTokens: 1, PrefillChunkTokens: singleChunkTokens, VisionSource: "computed"},
			{ID: "v3_cpu_max2", Contract: "v3", Provider: "cpu", MaxNewTokens: 2, PrefillChunkTokens: singleChunkTokens, VisionSource: "computed"},
			{ID: "v3_cpu_max33", Contract: "v3", Provider: "cpu", MaxNewTokens: 33, PrefillChunkTokens: singleChunkTokens, VisionSource: "computed"},
			{ID: "v3_cpu_max96", Contract: "v3", Provider: "cpu", MaxNewTokens: 96, PrefillChunkTokens: singleChunkTokens, VisionSource: "computed"},
			{ID: "v3_cpu_max513", Contract: "v3", Provider: "cpu", MaxNewTokens: 513, PrefillChunkTokens: singleChunkTokens, VisionSource: "computed"},
		}},
		{"v3", "cpu", chunkedTokens, []runSpec{
			{ID: "v3_cpu_max1_chunk128", Contract: "v3", Provider: "cpu", MaxNewTokens: 1, PrefillChunkTokens: chunkedTokens, VisionSource: "computed"},
		}},
		{"v3", "cuda", singleChunkTokens, []runSpec{
			{ID: "v3_cuda_max1", Contract: "v3", Provider: "cuda", MaxNewTokens: 1, PrefillChunkTokens: singleChunkTokens, VisionSource: "computed"},
			{ID: "v3_cuda_max1_repeat", Contract: "v3", Provider: "cuda", MaxNewTokens: 1, PrefillChunkTokens: singleChunkTokens, VisionSource: "computed"},
			{ID: "v3_cuda_max2", Contract: "v3", Provider: "cuda", MaxNewTokens: 2, PrefillChunkTokens: singleChunkTokens, VisionSource: "computed"},
			{ID: "v3_cuda_max33", Contract: "v3", Provider: "cuda", MaxNewTokens: 33, PrefillChunkTokens: singleChunkTokens, VisionSource: "computed"},
			{ID: "v3_cuda_max96", Contract: "v3", Provider: "cuda", MaxNewTokens: 96, PrefillChunkTokens: singleChunkTokens, VisionSource: "computed"},
			{ID: "v3_cuda_max513", Contract: "v3", Provider: "cuda", MaxNewTokens: 513, PrefillChunkTokens: singleChunkTokens, VisionSource: "computed"},
		}},
		{"v3", "cuda", chunkedTokens, []runSpec{
			{ID: "v3_cuda_max1_chunk128", Contract: "v3", Provider: "cuda", MaxNewTokens: 1, PrefillChunkTokens: chunkedTokens, VisionSource: "computed"},
		}},
		{"v4", "cpu", singleChunkTokens, []runSpec{
			{ID: "v4_cpu_max1", Contract: "v4", Provider: "cpu", MaxNewTokens: 1, PrefillChunkTokens: singleChunkTokens, VisionSource: "computed"},
			{ID: "v4_cpu_max1_repeat", Contract: "v4", Provider: "cpu", MaxNewTokens: 1, PrefillChunkTokens: singleChunkTokens, VisionSource: "computed"},
			{ID: "v4_cpu_max96", Contract: "v4", Provider: "cpu", MaxNewTokens: 96, PrefillChunkTokens: singleChunkTokens, VisionSource: "computed"},
		}},
		{"v4", "cpu", chunkedTokens, []runSpec{
			{ID: "v4_cpu_max1_chunk128", Contract: "v4", Provider: "cpu", MaxNewTokens: 1, PrefillChunkTokens: chunkedTokens, VisionSource: "computed"},
		}},
		{"v4", "cuda", singleChunkTokens, []runSpec{
			{ID: "v4_cuda_max1", Contract: "v4", Provider: "cuda", MaxNewTokens: 1, PrefillChunkTokens: singleChunkTokens, VisionSource: "computed"},
			{ID: "v4_cuda_max1_repeat", Contract: "v4", Provider: "cuda", MaxNewTokens: 1, PrefillChunkTokens: singleChunkTokens, VisionSource: "computed"},
			{ID: "v4_cuda_max96", Contract: "v4", Provider: "cuda", MaxNewTokens: 96, PrefillChunkTokens: singleChunkTokens, VisionSource: "computed"},
		}},
		{"v4", "cuda", chunkedTokens, []runSpec{
			{ID: "v4_cuda_max1_chunk128", Contract: "v4", Provider: "cuda", MaxNewTokens: 1, PrefillChunkTokens: chunkedTokens, VisionSource: "computed"},
		}},
	}
	ctx, cancel := context.WithTimeout(context.Background(), 45*time.Minute)
	defer cancel()
	runs := map[string]runtimeRun{}
	order := []string{}
	dirFor := func(contract string) string {
		if contract == "v3" {
			return model2B
		}
		return candidate2B
	}
	for _, g := range groups {
		eng, err := openEngine(ctx, dirFor(g.Contract), ortLib, g.Contract, g.Provider, g.Chunk)
		if err != nil {
			return err
		}
		for _, spec := range g.Specs {
			res, err := executeRun(ctx, eng, img, gc.ChatText, spec, nil)
			if err != nil {
				_ = eng.Destroy()
				return err
			}
			runs[spec.ID] = res
			order = append(order, spec.ID)
			fmt.Printf("OK run=%s chunks=%d kv_storage=%d mask=%v logits_top1=%d prefill_ms=%.3f\n",
				res.record.ID, res.record.PrefillChunks, res.record.KVStorageLen, res.record.AttentionMaskLengths,
				res.record.LogitsTop1ID, res.record.PrefillMS)
		}
		if err := eng.Destroy(); err != nil {
			return fmt.Errorf("destroy engine: %w", err)
		}
	}

	// Cross-fed vision runs isolate the vision-tower contribution from the
	// decoder/embed contribution of each execution provider.
	cpuBase := runs["v3_cpu_max1"].diag
	cudaBase := runs["v3_cuda_max1"].diag
	injectedSpecs := []struct {
		Spec   runSpec
		Source *vlm.PrefillDiagnostics
	}{
		{
			Spec:   runSpec{ID: "v3_cpu_max1_inject_cuda_vision", Contract: "v3", Provider: "cpu", MaxNewTokens: 1, PrefillChunkTokens: singleChunkTokens, VisionSource: "inject_cuda"},
			Source: cudaBase,
		},
		{
			Spec:   runSpec{ID: "v3_cuda_max1_inject_cpu_vision", Contract: "v3", Provider: "cuda", MaxNewTokens: 1, PrefillChunkTokens: singleChunkTokens, VisionSource: "inject_cpu"},
			Source: cpuBase,
		},
	}
	for _, item := range injectedSpecs {
		eng, err := openEngine(ctx, dirFor(item.Spec.Contract), ortLib, item.Spec.Contract, item.Spec.Provider, item.Spec.PrefillChunkTokens)
		if err != nil {
			return err
		}
		override := &vlm.PrefillVisionOverride{
			ImageFeatures: append([]float32(nil), item.Source.VisionFeatures...),
		}
		for k := 0; k < 3; k++ {
			override.Deepstack[k] = append([]float32(nil), item.Source.VisionDeepstack[k]...)
		}
		res, err := executeRun(ctx, eng, img, gc.ChatText, item.Spec, override)
		if destroyErr := eng.Destroy(); destroyErr != nil && err == nil {
			err = fmt.Errorf("destroy engine: %w", destroyErr)
		}
		if err != nil {
			return err
		}
		if !res.record.VisionInjected {
			return fmt.Errorf("run %s did not report injected vision", item.Spec.ID)
		}
		runs[item.Spec.ID] = res
		order = append(order, item.Spec.ID)
		fmt.Printf("OK run=%s vision_source=%s injected=%v logits_top1=%d prefill_ms=%.3f\n",
			res.record.ID, res.record.VisionSource, res.record.VisionInjected, res.record.LogitsTop1ID, res.record.PrefillMS)
	}

	// Fresh-engine repeats verify determinism beyond within-session reuse.
	freshSpecs := []runSpec{
		{ID: "v3_cpu_max1_fresh", Contract: "v3", Provider: "cpu", MaxNewTokens: 1, PrefillChunkTokens: singleChunkTokens, VisionSource: "computed", Fresh: true},
		{ID: "v3_cuda_max1_fresh", Contract: "v3", Provider: "cuda", MaxNewTokens: 1, PrefillChunkTokens: singleChunkTokens, VisionSource: "computed", Fresh: true},
	}
	for _, spec := range freshSpecs {
		eng, err := openEngine(ctx, dirFor(spec.Contract), ortLib, spec.Contract, spec.Provider, spec.PrefillChunkTokens)
		if err != nil {
			return err
		}
		res, err := executeRun(ctx, eng, img, gc.ChatText, spec, nil)
		if destroyErr := eng.Destroy(); destroyErr != nil && err == nil {
			err = fmt.Errorf("destroy engine: %w", destroyErr)
		}
		if err != nil {
			return err
		}
		runs[spec.ID] = res
		order = append(order, spec.ID)
		fmt.Printf("OK run=%s fresh=%v logits_top1=%d prefill_ms=%.3f\n",
			res.record.ID, spec.Fresh, res.record.LogitsTop1ID, res.record.PrefillMS)
	}

	// Verify artifacts were not modified by any run.
	postPubSnap, err := takeArtifactSnapshot(model2B)
	if err != nil {
		return fmt.Errorf("post-run snapshot published artifact: %w", err)
	}
	postCandSnap, err := takeArtifactSnapshot(candidate2B)
	if err != nil {
		return fmt.Errorf("post-run snapshot candidate artifact: %w", err)
	}
	markUnchanged(&publishedEv, prePubSnap, postPubSnap)
	markUnchanged(&candidateEv, preCandSnap, postCandSnap)

	runRecords := make([]runRecord, 0, len(order))
	for _, id := range order {
		runRecords = append(runRecords, runs[id].record)
	}

	// Build selected comparisons.
	type pairSpec struct {
		ID, Category, A, B string
	}
	pairs := []pairSpec{
		{"det_v3_cpu_repeat", "determinism", "v3_cpu_max1", "v3_cpu_max1_repeat"},
		{"det_v3_cuda_repeat", "determinism", "v3_cuda_max1", "v3_cuda_max1_repeat"},
		{"det_v4_cpu_repeat", "determinism", "v4_cpu_max1", "v4_cpu_max1_repeat"},
		{"det_v4_cuda_repeat", "determinism", "v4_cuda_max1", "v4_cuda_max1_repeat"},
		{"det_v3_cpu_fresh", "determinism", "v3_cpu_max1", "v3_cpu_max1_fresh"},
		{"det_v3_cuda_fresh", "determinism", "v3_cuda_max1", "v3_cuda_max1_fresh"},

		{"v3_cpu_cap_max2", "cpu_capacity", "v3_cpu_max1", "v3_cpu_max2"},
		{"v3_cpu_cap_max33", "cpu_capacity", "v3_cpu_max1", "v3_cpu_max33"},
		{"v3_cpu_cap_max96", "cpu_capacity", "v3_cpu_max1", "v3_cpu_max96"},
		{"v3_cpu_cap_max513", "cpu_capacity", "v3_cpu_max1", "v3_cpu_max513"},
		{"v4_cpu_cap_max96", "cpu_capacity", "v4_cpu_max1", "v4_cpu_max96"},

		{"v3_cuda_cap_max2", "cuda_capacity", "v3_cuda_max1", "v3_cuda_max2"},
		{"v3_cuda_cap_max33", "cuda_capacity", "v3_cuda_max1", "v3_cuda_max33"},
		{"v3_cuda_cap_max96", "cuda_capacity", "v3_cuda_max1", "v3_cuda_max96"},
		{"v3_cuda_cap_max513", "cuda_capacity", "v3_cuda_max1", "v3_cuda_max513"},
		{"v4_cuda_cap_max96", "cuda_capacity", "v4_cuda_max1", "v4_cuda_max96"},

		{"contract_v3_v4_cpu_exact_cap", "contract_parity", "v3_cpu_max1", "v4_cpu_max1"},
		{"contract_v3_v4_cuda_exact_cap", "contract_parity", "v3_cuda_max1", "v4_cuda_max1"},
		{"contract_v4_cuda_max96_vs_v3_max1", "contract_parity", "v4_cuda_max96", "v3_cuda_max1"},
		{"contract_v4_cuda_max96_vs_v3_max96", "contract_parity", "v4_cuda_max96", "v3_cuda_max96"},
		{"contract_v4_cpu_max96_vs_v3_max1", "contract_parity", "v4_cpu_max96", "v3_cpu_max1"},
		{"contract_v4_cpu_max96_vs_v3_cpu_max96", "contract_parity", "v4_cpu_max96", "v3_cpu_max96"},

		{"chunk_v3_cpu", "chunking", "v3_cpu_max1", "v3_cpu_max1_chunk128"},
		{"chunk_v4_cpu", "chunking", "v4_cpu_max1", "v4_cpu_max1_chunk128"},
		{"chunk_v3_cuda", "chunking", "v3_cuda_max1", "v3_cuda_max1_chunk128"},
		{"chunk_v4_cuda", "chunking", "v4_cuda_max1", "v4_cuda_max1_chunk128"},

		{"provider_total", "provider", "v3_cpu_max1", "v3_cuda_max1"},
		{"provider_cpu_decoder_with_cuda_vision", "cross_feed", "v3_cpu_max1", "v3_cpu_max1_inject_cuda_vision"},
		{"provider_cuda_decoder_with_cpu_vision", "cross_feed", "v3_cuda_max1", "v3_cuda_max1_inject_cpu_vision"},
		{"provider_decoder_with_cpu_vision", "cross_feed", "v3_cpu_max1", "v3_cuda_max1_inject_cpu_vision"},
		{"provider_decoder_with_cuda_vision", "cross_feed", "v3_cuda_max1", "v3_cpu_max1_inject_cuda_vision"},
	}
	comparisons := make([]comparisonRecord, 0, len(pairs))
	byComp := map[string]comparisonRecord{}
	for _, p := range pairs {
		ra, okA := runs[p.A]
		rb, okB := runs[p.B]
		if !okA || !okB {
			return fmt.Errorf("comparison %s references missing run (%s/%s)", p.ID, p.A, p.B)
		}
		logits, err := diffFloats(ra.diag.Logits, rb.diag.Logits)
		if err != nil {
			return fmt.Errorf("comparison %s logits: %w", p.ID, err)
		}
		hidden, err := diffFloats(ra.diag.Hidden, rb.diag.Hidden)
		if err != nil {
			return fmt.Errorf("comparison %s hidden: %w", p.ID, err)
		}
		vision, err := diffFloats(ra.diag.VisionFeatures, rb.diag.VisionFeatures)
		if err != nil {
			return fmt.Errorf("comparison %s vision: %w", p.ID, err)
		}
		var deepEq [3]bool
		for k := 0; k < 3; k++ {
			deepEq[k] = ra.record.VisionDeepstack[k].SHA256 == rb.record.VisionDeepstack[k].SHA256
		}
		kvDiffs := make([]kvDiff, 0, len(ra.record.KV))
		for i := range ra.record.KV {
			ka := ra.record.KV[i]
			kb := rb.record.KV[i]
			if ka.Name != kb.Name || ka.Layer != kb.Layer || ka.Kind != kb.Kind {
				return fmt.Errorf("comparison %s KV metadata mismatch at %d", p.ID, i)
			}
			if ka.SHA256 == kb.SHA256 {
				kvDiffs = append(kvDiffs, kvDiff{Name: ka.Name, Layer: ka.Layer, Kind: ka.Kind, Exact: true})
			} else {
				kvDiffs = append(kvDiffs, kvDiff{Name: ka.Name, Layer: ka.Layer, Kind: ka.Kind, Exact: false})
			}
		}
		comp := comparisonRecord{
			ID: p.ID, Category: p.Category, A: p.A, B: p.B,
			Logits: logitsDiff{
				Exact: logits.Exact, MaxAbsDiff: logits.MaxAbsDiff, MeanAbsDiff: logits.MeanAbsDiff, Cosine: logits.Cosine,
				Top1A: ra.record.LogitsTop1ID, Top1B: rb.record.LogitsTop1ID,
				Top1Equal:  ra.record.LogitsTop1ID == rb.record.LogitsTop1ID,
				Top1ValueA: ra.record.LogitsTop1Value, Top1ValueB: rb.record.LogitsTop1Value,
			},
			Hidden: hidden, VisionFeatures: vision, VisionDeepstackEq: deepEq, KV: kvDiffs,
		}
		comparisons = append(comparisons, comp)
		byComp[comp.ID] = comp
	}

	// Analysis: capacity sweep rows and provider factor decomposition.
	capacity := []capacityRow{}
	for _, contract := range []string{"v3", "v4"} {
		for _, provider := range []string{"cpu", "cuda"} {
			baseID := fmt.Sprintf("%s_%s_max1", contract, provider)
			baseRun := runs[baseID]
			var maxNews []int
			if contract == "v3" {
				maxNews = []int{1, 2, 33, 96, 513}
			} else {
				maxNews = []int{1, 96}
			}
			for _, mn := range maxNews {
				id := fmt.Sprintf("%s_%s_max%d", contract, provider, mn)
				rr, ok := runs[id]
				if !ok {
					return fmt.Errorf("capacity sweep missing run %s", id)
				}
				row := capacityRow{
					Contract: contract, Provider: provider, MaxNewTokens: mn,
					KVStorageLen:          rr.record.KVStorageLen,
					CapacityMod:           int(rr.record.KVStorageLen % attentionMaskLengthModulus),
					LogicalMod:            int(rr.record.PromptTokens % attentionMaskLengthModulus),
					AttentionMaskLenFinal: rr.record.AttentionMaskLengths[len(rr.record.AttentionMaskLengths)-1],
				}
				if id == baseID {
					row.LogitsExactVsMax1 = true
					row.HiddenExactVsMax1 = true
					row.KVExactVsMax1 = true
				} else {
					l, err := diffFloats(baseRun.diag.Logits, rr.diag.Logits)
					if err != nil {
						return err
					}
					h, err := diffFloats(baseRun.diag.Hidden, rr.diag.Hidden)
					if err != nil {
						return err
					}
					kvEq := true
					for i := range baseRun.record.KV {
						if baseRun.record.KV[i].SHA256 != rr.record.KV[i].SHA256 {
							kvEq = false
							break
						}
					}
					row.LogitsExactVsMax1 = l.Exact
					row.HiddenExactVsMax1 = h.Exact
					row.KVExactVsMax1 = kvEq
				}
				capacity = append(capacity, row)
			}
		}
	}
	mod32Rule := true
	for _, row := range capacity {
		if row.Contract != "v3" || row.Provider != "cuda" {
			continue
		}
		wantExact := row.CapacityMod == row.LogicalMod
		if row.LogitsExactVsMax1 != wantExact || row.HiddenExactVsMax1 != wantExact || row.KVExactVsMax1 != wantExact {
			mod32Rule = false
		}
	}
	prov := byComp["provider_total"]
	analysis := analysisEvidence{
		CapacitySweep: capacity,
		ProviderDecomposition: providerDecomposition{
			VisionFeaturesMaxAbsDiff:                 prov.VisionFeatures.MaxAbsDiff,
			VisionFeaturesMeanAbsDiff:                prov.VisionFeatures.MeanAbsDiff,
			VisionFeaturesCosine:                     prov.VisionFeatures.Cosine,
			TotalLogitsMaxAbsDiff:                    prov.Logits.MaxAbsDiff,
			TotalLogitsMeanAbsDiff:                   prov.Logits.MeanAbsDiff,
			TotalLogitsCosine:                        prov.Logits.Cosine,
			VisionContributionOnCPULogitsMaxAbs:      byComp["provider_cpu_decoder_with_cuda_vision"].Logits.MaxAbsDiff,
			VisionContributionOnCPULogitsMeanAbs:     byComp["provider_cpu_decoder_with_cuda_vision"].Logits.MeanAbsDiff,
			VisionContributionOnCUDALogitsMaxAbs:     byComp["provider_cuda_decoder_with_cpu_vision"].Logits.MaxAbsDiff,
			VisionContributionOnCUDALogitsMeanAbs:    byComp["provider_cuda_decoder_with_cpu_vision"].Logits.MeanAbsDiff,
			DecoderContributionWithCPUVisionMaxAbs:   byComp["provider_decoder_with_cpu_vision"].Logits.MaxAbsDiff,
			DecoderContributionWithCPUVisionMeanAbs:  byComp["provider_decoder_with_cpu_vision"].Logits.MeanAbsDiff,
			DecoderContributionWithCUDUVisionMaxAbs:  byComp["provider_decoder_with_cuda_vision"].Logits.MaxAbsDiff,
			DecoderContributionWithCUDUVisionMeanAbs: byComp["provider_decoder_with_cuda_vision"].Logits.MeanAbsDiff,
		},
		Mod32RuleObserved: mod32Rule,
	}

	// Gate checks — derived honestly from observations, never hardcoded.
	gates := []gateCheck{}
	addGate := func(id string, passed bool, format string, args ...any) {
		gates = append(gates, gateCheck{ID: id, Passed: passed, Detail: fmt.Sprintf(format, args...)})
	}
	goldenOK := chatHash == gc.ChatTextSHA256 && fixtureHash.SHA256 == gc.Image.SHA256 &&
		fixtureHash.Bytes == gc.Image.Bytes && len(gc.InputIDs) == expectedPromptTokens &&
		gc.NVisualTokens == expectedImageTokens && gc.NImageTokens == expectedImageTokens &&
		gc.ExpectedDecodeNextTokenID == expectedTop1ID
	addGate("golden_fixture_binding", goldenOK,
		"fixture=%s/%d chat_sha=%s input_tokens=%d visual_tokens=%d expected_top1=%d",
		fixtureHash.SHA256, fixtureHash.Bytes, chatHash, len(gc.InputIDs), gc.NVisualTokens, gc.ExpectedDecodeNextTokenID)

	promptOK := true
	top1OK := true
	finiteOK := true
	kvShapeOK := true
	execOK := true
	for _, rr := range runRecords {
		if rr.PromptTokens != expectedPromptTokens || rr.ImageTokens != expectedImageTokens {
			promptOK = false
		}
		if rr.LogitsTop1ID != expectedTop1ID {
			top1OK = false
		}
		if !rr.Logits.Finite || !rr.Hidden.Finite || !rr.VisionFinite {
			finiteOK = false
		}
		for _, k := range rr.KV {
			if !k.Finite {
				finiteOK = false
			}
			if k.Shape != [3]int{expectedKVHeads, expectedPromptTokens, expectedHeadDim} {
				kvShapeOK = false
			}
		}
		if len(rr.KV) != expectedKVLayers*2 {
			kvShapeOK = false
		}
		wantContract := "3"
		if rr.Contract == "v4" {
			wantContract = "4"
		}
		wantProvider := rr.Provider
		wantPolicy := string(vlm.ExecutionCPUOnly)
		if rr.Provider == "cuda" {
			wantPolicy = string(vlm.ExecutionRequireGPU)
		}
		if rr.Execution.GraphContractVersion != wantContract || rr.Execution.Provider != wantProvider ||
			rr.Execution.Policy != wantPolicy || rr.Execution.Variant != runtimeVariant {
			execOK = false
		}
		reserve := rr.MaxNewTokens - 1
		if reserve > 512 {
			reserve = 512
		}
		wantStorage := expectedPromptTokens + reserve
		if rr.Contract == "v4" {
			wantStorage = expectedPromptTokens
		}
		if rr.KVStorageLen != wantStorage || len(rr.AttentionMaskLengths) != rr.PrefillChunks {
			execOK = false
		}
		if rr.PrefillChunkTokens == singleChunkTokens {
			if rr.PrefillChunks != expectedSingleChunks || len(rr.AttentionMaskLengths) != 1 ||
				rr.AttentionMaskLengths[0] != wantStorage {
				execOK = false
			}
		} else {
			if rr.PrefillChunks != expectedChunkedChunks {
				execOK = false
			}
			wantMask := []int{chunkedTokens, 2 * chunkedTokens, expectedPromptTokens}
			if rr.Contract == "v3" {
				wantMask = []int{wantStorage, wantStorage, wantStorage}
			}
			if len(rr.AttentionMaskLengths) != len(wantMask) {
				execOK = false
			} else {
				for i := range wantMask {
					if rr.AttentionMaskLengths[i] != wantMask[i] {
						execOK = false
					}
				}
			}
		}
		if rr.Provider == "cuda" && (!rr.Execution.StrictEP || !rr.Execution.CUDAInitialized || rr.Execution.DecoderProvider != "cuda" || rr.Execution.VisionProvider != "cuda") {
			execOK = false
		}
		if rr.Provider == "cpu" && (rr.Execution.StrictEP || rr.Execution.CUDAInitialized || rr.Execution.DecoderProvider != "cpu" || rr.Execution.VisionProvider != "cpu") {
			execOK = false
		}
	}
	addGate("runtime_prompt_and_image_tokens_match_golden", promptOK,
		"all %d runs prompt_tokens=%d image_tokens=%d (golden input=%d visual=%d)",
		len(runRecords), expectedPromptTokens, expectedImageTokens, len(gc.InputIDs), gc.NVisualTokens)
	addGate("all_outputs_finite", finiteOK, "logits/hidden/vision/deepstack/KV finite for all %d runs", len(runRecords))
	addGate("expected_top1_token_reproduced", top1OK, "all runs argmax(logits)=%d", expectedTop1ID)
	addGate("kv_observation_shape_contract", kvShapeOK,
		"every run has %d KV observations with shape [%d,%d,%d]", expectedKVLayers*2, expectedKVHeads, expectedPromptTokens, expectedHeadDim)
	addGate("execution_provider_and_graph_contract_verified", execOK,
		"v3 graph_contract=3, v4 graph_contract=4, CPU policy=cpu_only, CUDA policy=require_gpu strict_ep=true")

	exactComp := func(id string) bool {
		c := byComp[id]
		if !c.Logits.Exact || !c.Hidden.Exact {
			return false
		}
		for _, k := range c.KV {
			if !k.Exact {
				return false
			}
		}
		return true
	}
	v3CPUExact := exactComp("v3_cpu_cap_max2") && exactComp("v3_cpu_cap_max33") && exactComp("v3_cpu_cap_max96") && exactComp("v3_cpu_cap_max513")
	addGate("v3_cpu_capacity_invariant_bitwise", v3CPUExact,
		"v3 CPU max1 equals max2/max33/max96/max513 bitwise in logits/hidden/KV")
	v4CPUExact := exactComp("v4_cpu_cap_max96")
	addGate("v4_cpu_capacity_invariant_bitwise", v4CPUExact,
		"v4 CPU max1 equals max96 bitwise in logits/hidden/KV")
	v3CUDARule := true
	for _, id := range []string{"v3_cuda_cap_max2", "v3_cuda_cap_max33", "v3_cuda_cap_max96", "v3_cuda_cap_max513"} {
		c := byComp[id]
		var bRow, cRow capacityRow
		for _, row := range capacity {
			if row.Contract != "v3" || row.Provider != "cuda" {
				continue
			}
			if row.MaxNewTokens == 1 {
				bRow = row
			}
			switch id {
			case "v3_cuda_cap_max2":
				if row.MaxNewTokens == 2 {
					cRow = row
				}
			case "v3_cuda_cap_max33":
				if row.MaxNewTokens == 33 {
					cRow = row
				}
			case "v3_cuda_cap_max96":
				if row.MaxNewTokens == 96 {
					cRow = row
				}
			case "v3_cuda_cap_max513":
				if row.MaxNewTokens == 513 {
					cRow = row
				}
			}
		}
		wantExact := cRow.CapacityMod == bRow.CapacityMod
		if c.Logits.Exact != wantExact || c.Hidden.Exact != wantExact {
			v3CUDARule = false
		}
		kvAllEq := true
		for _, k := range c.KV {
			if !k.Exact {
				kvAllEq = false
			}
		}
		if wantExact {
			if !kvAllEq {
				v3CUDARule = false
			}
		} else if kvAllEq {
			v3CUDARule = false
		}
	}
	addGate("v3_cuda_capacity_mod32_equivalence_rule", v3CUDARule,
		"v3 CUDA capacity %d-modulus alignment predicts exact equality for max2/33/96/513 (layer 0 KV is capacity-invariant; deeper layers diverge when modulus differs)", attentionMaskLengthModulus)
	v4CUDAExact := exactComp("v4_cuda_cap_max96")
	addGate("v4_cuda_capacity_invariant_bitwise", v4CUDAExact,
		"v4 CUDA max1 equals max96 bitwise in logits/hidden/KV")
	cudaContractExact := exactComp("contract_v3_v4_cuda_exact_cap")
	cpuContractDiff := !exactComp("contract_v3_v4_cpu_exact_cap") &&
		byComp["contract_v3_v4_cpu_exact_cap"].Logits.Top1Equal &&
		byComp["contract_v3_v4_cpu_exact_cap"].Logits.MaxAbsDiff > 0 &&
		byComp["contract_v3_v4_cpu_exact_cap"].Logits.Cosine >= 0.999
	addGate("contract_v3_v4_exact_capacity_cuda_exact_cpu_topology_delta", cudaContractExact && cpuContractDiff,
		"at exact prompt capacity max1: CUDA v3==v4 bitwise; CPU v3 vs v4 differs (max=%.6g top1=%d/%d) because ScatterND and Concat graph topologies round differently on CPU even with identical mask length",
		byComp["contract_v3_v4_cpu_exact_cap"].Logits.MaxAbsDiff,
		byComp["contract_v3_v4_cpu_exact_cap"].Logits.Top1A,
		byComp["contract_v3_v4_cpu_exact_cap"].Logits.Top1B)
	v4IgnoresMaxNew := exactComp("v4_cpu_cap_max96") && exactComp("v4_cuda_cap_max96") &&
		exactComp("contract_v4_cuda_max96_vs_v3_max1") &&
		!exactComp("contract_v4_cpu_max96_vs_v3_max1") &&
		!exactComp("contract_v4_cuda_max96_vs_v3_max96") &&
		!exactComp("contract_v4_cpu_max96_vs_v3_cpu_max96")
	addGate("contract_v4_ignores_max_new_tokens_bitwise", v4IgnoresMaxNew,
		"v4 max96 equals v4 max1 bitwise on CPU and CUDA; v4 CUDA max96 equals v3 max1 (same mask+graph path), while v4 CPU differs from v3 max1/max96 due to graph topology")
	cpuChunkExact := exactComp("chunk_v3_cpu") && exactComp("chunk_v4_cpu")
	addGate("cpu_chunking_invariant_bitwise", cpuChunkExact,
		"chunk128 prefill equals single-chunk prefill bitwise on CPU for v3 and v4")
	cudaChunkSensitive := !exactComp("chunk_v3_cuda") && !exactComp("chunk_v4_cuda") &&
		byComp["chunk_v3_cuda"].Logits.MaxAbsDiff > 0 && byComp["chunk_v4_cuda"].Logits.MaxAbsDiff > 0
	addGate("cuda_chunking_sensitive_non_invariant", cudaChunkSensitive,
		"chunk128 differs from single-chunk on CUDA (v3 max=%.6g, v4 max=%.6g)",
		byComp["chunk_v3_cuda"].Logits.MaxAbsDiff, byComp["chunk_v4_cuda"].Logits.MaxAbsDiff)
	detSessionOK := exactComp("det_v3_cpu_repeat") && exactComp("det_v3_cuda_repeat") &&
		exactComp("det_v4_cpu_repeat") && exactComp("det_v4_cuda_repeat")
	addGate("determinism_in_session_bitwise", detSessionOK,
		"repeat runs are bitwise equal within one engine for v3/v4 CPU/CUDA")
	detFreshOK := exactComp("det_v3_cpu_fresh") && exactComp("det_v3_cuda_fresh")
	addGate("determinism_fresh_engine_bitwise", detFreshOK,
		"fresh-engine v3 baseline repeats are bitwise equal on CPU and CUDA")

	provComp := byComp["provider_total"]
	visionDeltaOK := !provComp.VisionFeatures.Exact &&
		provComp.VisionFeatures.MaxAbsDiff > 0 &&
		provComp.VisionFeatures.MaxAbsDiff <= 1.0 &&
		provComp.VisionFeatures.Cosine >= 0.999 &&
		provComp.Logits.Top1Equal
	addGate("provider_vision_feature_delta_observed_and_bounded", visionDeltaOK,
		"CPU vs CUDA vision features differ: max=%.6g mean=%.6g cosine=%.9f",
		provComp.VisionFeatures.MaxAbsDiff, provComp.VisionFeatures.MeanAbsDiff, provComp.VisionFeatures.Cosine)

	cpuInject := byComp["provider_cpu_decoder_with_cuda_vision"]
	cudaInject := byComp["provider_cuda_decoder_with_cpu_vision"]
	visionOverrideOK := runs["v3_cpu_max1_inject_cuda_vision"].record.VisionInjected &&
		runs["v3_cuda_max1_inject_cpu_vision"].record.VisionInjected &&
		!runs["v3_cpu_max1"].record.VisionInjected &&
		!runs["v3_cuda_max1"].record.VisionInjected &&
		runs["v3_cpu_max1_inject_cuda_vision"].record.VisionFeatures.SHA256 == runs["v3_cuda_max1"].record.VisionFeatures.SHA256 &&
		runs["v3_cuda_max1_inject_cpu_vision"].record.VisionFeatures.SHA256 == runs["v3_cpu_max1"].record.VisionFeatures.SHA256 &&
		runs["v3_cpu_max1_inject_cuda_vision"].record.VisionSource == "inject_cuda" &&
		runs["v3_cuda_max1_inject_cpu_vision"].record.VisionSource == "inject_cpu"
	for k := 0; k < 3; k++ {
		if runs["v3_cpu_max1_inject_cuda_vision"].record.VisionDeepstack[k].SHA256 != runs["v3_cuda_max1"].record.VisionDeepstack[k].SHA256 ||
			runs["v3_cuda_max1_inject_cpu_vision"].record.VisionDeepstack[k].SHA256 != runs["v3_cpu_max1"].record.VisionDeepstack[k].SHA256 {
			visionOverrideOK = false
		}
	}
	addGate("vision_override_exact_provenance", visionOverrideOK,
		"injected runs carry bit-identical source-provider vision features and deepstack hashes")
	decWithCPU := byComp["provider_decoder_with_cpu_vision"]
	decWithCUDA := byComp["provider_decoder_with_cuda_vision"]
	crossFeedOK := cpuInject.Logits.MaxAbsDiff > 0 && cpuInject.Hidden.MaxAbsDiff > 0 &&
		cudaInject.Logits.MaxAbsDiff > 0 && cudaInject.Hidden.MaxAbsDiff > 0 &&
		decWithCPU.VisionFeatures.Exact && decWithCUDA.VisionFeatures.Exact &&
		decWithCPU.Logits.MaxAbsDiff > 0 && decWithCUDA.Logits.MaxAbsDiff > 0
	addGate("cross_feed_isolates_vision_and_decoder_components", crossFeedOK,
		"CPU-with-CUDA-vision logits max=%.6g, CUDA-with-CPU-vision max=%.6g, decoder-with-CPU-vision max=%.6g",
		cpuInject.Logits.MaxAbsDiff, cudaInject.Logits.MaxAbsDiff, decWithCPU.Logits.MaxAbsDiff)
	providerTotalOK := !provComp.Logits.Exact && provComp.Logits.MaxAbsDiff > 0 &&
		provComp.Logits.Top1Equal && provComp.Logits.Cosine >= 0.999
	addGate("provider_total_delta_observed", providerTotalOK,
		"CPU vs CUDA logits differ: max=%.6g mean=%.6g cosine=%.9f top1=%d/%d",
		provComp.Logits.MaxAbsDiff, provComp.Logits.MeanAbsDiff, provComp.Logits.Cosine,
		provComp.Logits.Top1A, provComp.Logits.Top1B)

	artifactsOK := publishedEv.ManifestUnchanged && publishedEv.DecoderUnchanged && publishedEv.VisionUnchanged &&
		publishedEv.EmbedUnchanged && publishedEv.DataUnchanged &&
		candidateEv.ManifestUnchanged && candidateEv.DecoderUnchanged && candidateEv.VisionUnchanged &&
		candidateEv.EmbedUnchanged && candidateEv.DataUnchanged &&
		publishedEv.Manifest.SHA256 == publishedManifestSHA && publishedEv.Decoder.SHA256 == publishedDecoderSHA &&
		candidateEv.Manifest.SHA256 == candidateManifestSHA && candidateEv.Decoder.SHA256 == candidateDecoderSHA
	addGate("published_and_candidate_artifacts_unmodified", artifactsOK,
		"published/candidate manifests, ONNX files and data file stats unchanged before/after runs")
	sourceRecordedOK := len(runtimeSourceHashes) == len(runtimeSources)
	for _, rel := range runtimeSources {
		if runtimeSourceHashes[rel].SHA256 == "" {
			sourceRecordedOK = false
		}
	}
	addGate("source_manifest_inputs_recorded", sourceRecordedOK,
		"%d runtime source files hashed before runs", len(runtimeSourceHashes))

	wantGateIDs := gateIDList()
	if len(gates) != len(wantGateIDs) {
		return fmt.Errorf("internal gate count=%d want %d", len(gates), len(wantGateIDs))
	}
	failedGates := 0
	for i := range gates {
		if gates[i].ID != wantGateIDs[i] {
			return fmt.Errorf("internal gate[%d] id=%s want %s", i, gates[i].ID, wantGateIDs[i])
		}
		if !gates[i].Passed {
			failedGates++
		}
	}
	gateAllPassed := failedGates == 0

	rep := report{
		Schema: schema, ReportType: reportType,
		GeneratedAt:  time.Now().UTC().Format("2006-01-02T15:04:05Z"),
		RunnerPrefix: runnerPrefix,
		Method:       "Live Go vision/vlm prefill diagnostics on one Windows x64 host (NVIDIA GeForce RTX 4070 Ti 12 GiB, ONNX Runtime 1.32.0) with published WeVisOne-VL-2B fp16 contract v3 and repository-external Phase 47 contract v4 candidate, golden case multi_5obj_480x480 (260 prompt tokens, 225 visual tokens), greedy-argmax top-1 only (no decode loop), 3 KV observation layers [0,13,27]; capacity sweep max_new_tokens 1/2/33/96/513 on v3 and 1/96 on v4, prefill chunk 8192 single-chunk vs 128 (3 chunks), determinism repeats in-session and fresh-engine, cross-fed precomputed vision features to separate vision-tower and decoder/embed provider contributions; no production default change.",
		Host:         host,
		Config: configEvidence{
			ModelFamily: modelFamily, ModelRevision: modelRevision, WeightsSHA256: weightsSHA256,
			Variant: runtimeVariant, Precision: runtimeVariant,
			PublishedGraphVersion: publishedGraphVersion, CandidateGraphVersion: candidateGraphVersion,
			PublishedActiveVariant: publishedActiveVariant, CandidateActiveVariant: candidateActiveVariant,
			ExpectedPromptTokens: expectedPromptTokens, ExpectedImageTokens: expectedImageTokens,
			ExpectedTop1ID: expectedTop1ID, ExpectedKVLayers: append([]int(nil), kvLayers...),
			ExpectedKVHeads: expectedKVHeads, ExpectedHeadDim: expectedHeadDim,
			ExpectedKVLogicalLen: expectedPromptTokens,
			SingleChunkTokens:    singleChunkTokens, ChunkedTokens: chunkedTokens,
			ExpectedSingleChunks: expectedSingleChunks, ExpectedChunkedChunks: expectedChunkedChunks,
			AttentionMaskModulus: attentionMaskLengthModulus,
			LogicalLenModulus:    expectedPromptTokens % attentionMaskLengthModulus,
			CapacitySweepMaxNew:  []int{1, 2, 33, 96, 513},
			MaxNewTokensBound:    expectedCapacitySweepMaxNew,
		},
		Fixture: fixtureEvidence{
			FixturePath: fixturePath, FixtureImage: fixtureHash, GoldenJSON: goldenHash,
			GoldenCaseID: goldenCaseID, ChatTextSHA256: chatHash,
			InputTokens: len(gc.InputIDs), ImageTokens: gc.NImageTokens,
			VisualTokens: gc.NVisualTokens, ExpectedDecodeNextTokenID: gc.ExpectedDecodeNextTokenID,
		},
		PublishedArtifact:         publishedEv,
		CandidateArtifact:         candidateEv,
		ConversionEvidence:        conversion,
		RuntimeSources:            runtimeSourceHashes,
		Runs:                      runRecords,
		Comparisons:               comparisons,
		Analysis:                  analysis,
		GateChecks:                gates,
		GateAllPassed:             gateAllPassed,
		Recommended:               false,
		Adopted:                   false,
		PublishedArtifactModified: false,
		ProductionDefaultChanged:  false,
		AdoptionStatus:            "diagnostic_evidence_only_no_publish",
		Limitations: []string{
			"Single 2B fp16 artifact pair (published v3 and Phase 47 candidate v4), single golden case multi_5obj_480x480 with a 260-token prompt on one Windows x64 host with an RTX 4070 Ti 12 GiB GPU and ONNX Runtime 1.32.0; no other model, fixture, provider, or platform is exercised.",
			"Prefill-only diagnostics (no autoregressive decode loop); results record final prefill logits and hidden state, not generated token sequences or task quality.",
			"Capacity-shaped attention mask sensitivity is empirically characterized by the tested capacities; the mod-32 equivalence class is consistent with 32-element KV tiling in the CUDA attention execution path but the exact kernel-internal mechanism is not proven.",
			"Cross-fed vision features isolate the vision-tower contribution from the combined embed+decoder execution-provider contribution; embed and decoder are not separated from each other.",
			"Chunked prefill covers only chunk=128 (3 chunks) versus single-chunk 8192 on the 260-token prompt; long-context chunking behavior is not re-tested here.",
			"Timing fields (prefill_ms) are recorded for context and are not a performance benchmark; no GPU memory or latency gate is claimed.",
			"Diagnostic evidence only: contract v4 remains unpublished, no manifest, ONNX graph, weight, tokenizer, golden fixture, or production default was modified.",
		},
	}
	if rep.GateAllPassed != gateAllPassed || rep.Recommended || rep.Adopted {
		return errors.New("internal report flag inconsistency")
	}
	encoded, err := json.MarshalIndent(rep, "", "  ")
	if err != nil {
		return err
	}
	encoded = append(encoded, '\n')
	if err := os.MkdirAll(filepath.Dir(outPath), 0o755); err != nil {
		return err
	}
	if err := os.WriteFile(outPath, encoded, 0o644); err != nil {
		return err
	}
	fmt.Printf("WROTE %s bytes=%d sha256=%s gate_all_passed=%v gates=%d/%d recommended=%v adopted=%v\n",
		outPath, len(encoded), sha256Hex(encoded), gateAllPassed, len(gates)-failedGates, len(gates), false, false)
	if failedGates > 0 {
		for _, g := range gates {
			if !g.Passed {
				fmt.Printf("FAILED_GATE %s: %s\n", g.ID, g.Detail)
			}
		}
	}
	return nil
}
