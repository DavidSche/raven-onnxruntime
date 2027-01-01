// Command cudakernelcheck is the pure-Go offline gate for the Phase 55 CUDA
// kernel internal-mechanism verification report. It verifies the frozen report
// bytes, decodes the report strictly, recomputes structural/consistency
// invariants without requiring ONNX Runtime, CUDA, Python, or a GPU, and
// validates the source manifest binding.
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
	"path/filepath"
	"strings"
	"time"
)

const (
	schema       = "m55-cuda-kernel-verification-report-v1"
	reportType   = "vlm_m55_cuda_kernel_internal_mechanism"
	runnerPrefix = "cudakernel:"

	reportSHA256 = "444829e4d3ef9360cc529ebcf8ab7e750b58bcaf13af4391a8c59254b7ff62d6"
	reportBytes  = 77282

	sourceManifestSchema   = "phase55-cuda-kernel-internal-mechanism-source-manifest-v1"
	sourceManifestRoots    = "tools/vlm_m55"
	sourceManifestSuffixes = ".go,.py"
	sourceManifestAgg      = "f300ad53effe17e41bf3a789ff9a3bf18abacd8477eb25311a74b9b5f98d6523"
	sourceManifestFiles    = 8
	sourceManifestLines    = 2880

	builderScript         = "tools/vlm_m55/01_build_toy_models.py"
	builderScriptSHA256   = "4209756fa1655602de164ea4a3287e3e9e23559a4a551b885763f5ff0909bb98"
	softmaxToyFile        = "softmax_toy.onnx"
	softmaxToySHA256      = "38a7a88e330d0895f3e34709ed804f3fdc9464c79e55f7650e6d3fa7ac1b590a"
	softmaxToyBytes       = 123
	attentionToyFile      = "attn_toy3.onnx"
	attentionToySHA256    = "4249c329f4c9417ecb1dc690d002762116a6e7d50d77415c0db23d56498d1252"
	attentionToyBytes     = 562
	matmulToyFile         = "mm_toy.onnx"
	matmulToySHA256       = "c1953b255467141e3302d07323ca2c60c330708be34d1e3993108a57d5fc01aa"
	matmulToyBytes        = 147
	gemmFixedLDAToyFile   = "gemm_fixed_lda.onnx"
	gemmFixedLDAToySHA256 = "2a255c203a540f362b523b0b3c086d2ee881a9c6095b19317e355632ecd537d7"
	gemmFixedLDAToyBytes  = 184

	realModelDir       = "models/vlm/wevisone-vl-2b-onnx"
	realModelFamily    = "wevisone-vl"
	realModelRevision  = "tencent/WeVisOne-VL-2B@fcf8c8ca7fa481b514005ef591c8b72bed39618a"
	realManifestSHA256 = "671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188"
	realManifestBytes  = 19618
	realDecoderSHA256  = "bfae902a1697816119d5b47e5d264bf8f9dc9be14399159687bfe08e7561fa26"
	realDecoderBytes   = 540302
	fixtureSHA256      = "4178b1726772e1d9821888cefa7e07afe96e8bbe214937917456a9b3c48233b6"
	fixtureBytes       = 3409
	goldenSHA256       = "16dd06cf8b35a63db94f93872d6180fb27b95f97d9bca548b81640efdf6af99a"
	goldenBytes        = 336271
	goldenCaseID       = "multi_5obj_480x480"

	expectedPromptTokens = 260
	expectedImageTokens  = 225
	expectedMaskModulus  = 32
	baselineCapacity     = 260
	tailPerturbationCap  = 276
	expectedTotalLogits  = 1081600
	expectedTotalPvOut   = 532480
	expectedTotalGemmOut = 33280
	expectedLayerNodes   = 28

	attentionEnvelopeMax = 0.02
	gemmEnvelopeMax      = 0.01

	ortVersionExpected = "1.32.0"
	ncuVersionExpected = "Version 2023.2.2.0 (build 33188574) (public-release)"
)

var (
	softmaxCapacities   = []int{260, 261, 262, 288, 292, 293, 320, 355, 772}
	attentionCapacities = []int{260, 261, 262, 288, 292, 293, 320, 355, 772}
	matmulCapacities    = []int{260, 261, 262, 263, 264, 265, 268, 272, 276, 280, 284, 288, 292, 293, 296, 300, 304, 308, 320, 355, 772, 776, 780, 784, 788}
	gemmFixedLDACaps    = []int{260, 261, 262, 264, 268, 272, 276, 280, 288, 292, 300, 320, 355, 772, 784, 788}
	degenerateCaps      = []int{260, 261, 262, 264, 268, 272, 276, 280, 288, 292, 300, 308, 320, 355, 772}
	realModelMaxNew     = []int{1, 2, 33, 96, 513}
	realMaskLengths     = []int{260, 261, 292, 355, 772}

	expectedGateIDs = []string{
		"toy_models_verified",
		"builder_script_verified",
		"host_metadata_present",
		"softmax_cuda_capacity_invariant",
		"attention_rows_complete",
		"attention_logits_probs_prefix_bitwise",
		"attention_tail_probabilities_zero",
		"attention_cpu_pv_capacity_invariant",
		"attention_cuda_pv_capacity_sensitive",
		"matmul_rows_complete",
		"matmul_cpu_capacity_invariant",
		"matmul_cuda_capacity_sensitive",
		"matmul_pairwise_classes_valid",
		"matmul_cpu_cuda_provider_divergent",
		"tail_perturbation_recorded",
		"degenerate_ones_bit_exact",
		"determinism_checks",
		"gemm_fixed_lda_cpu_invariant",
		"gemm_fixed_lda_cuda_k_sensitive",
		"ncu_softmax_launches_complete",
		"ncu_matmul_launches_complete",
		"real_model_artifact_binding",
		"real_model_profiles_capacity_shapes",
		"real_masks_align_phase51_mod32_and_toy_class",
		"real_profile_temp_cleaned",
		"config_provenance_recorded",
	}

	expectedGateDetails = map[string]string{
		"toy_models_verified":                          "models=4",
		"builder_script_verified":                      builderScriptSHA256,
		"host_metadata_present":                        "windows amd64 GPU=NVIDIA GeForce RTX 4070 Ti 12282MiB driver=621.47",
		"softmax_cuda_capacity_invariant":              "rows=9",
		"attention_rows_complete":                      "rows=9",
		"attention_logits_probs_prefix_bitwise":        "",
		"attention_tail_probabilities_zero":            "",
		"attention_cpu_pv_capacity_invariant":          "",
		"attention_cuda_pv_capacity_sensitive":         "exact=3 nonexact=6 max=0.0009765625",
		"matmul_rows_complete":                         "rows=25",
		"matmul_cpu_capacity_invariant":                "",
		"matmul_cuda_capacity_sensitive":               "exact=3 nonexact=22 max=0.0078125",
		"matmul_pairwise_classes_valid":                "classes=11 equal_pairs=28/300",
		"matmul_cpu_cuda_provider_divergent":           "divergent_rows=25",
		"tail_perturbation_recorded":                   "unit_zero_exact=2 both_one_nonzero=1 nan_cases=3",
		"degenerate_ones_bit_exact":                    "rows=15",
		"determinism_checks":                           "exact=6 divergent=2",
		"gemm_fixed_lda_cpu_invariant":                 "rows=16",
		"gemm_fixed_lda_cuda_k_sensitive":              "exact=5 nonexact=11 max=0.00390625",
		"ncu_softmax_launches_complete":                "launches=9 distinct=2",
		"ncu_matmul_launches_complete":                 "launches=25 distinct=4",
		"real_model_artifact_binding":                  "prompt=260 image=225",
		"real_model_profiles_capacity_shapes":          "masks=[260 261 292 355 772]",
		"real_masks_align_phase51_mod32_and_toy_class": "baseline_class=[260 292 772]",
		"real_profile_temp_cleaned":                    "",
		"config_provenance_recorded":                   "",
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

type toyModelEvidence struct {
	Role     string `json:"role"`
	File     string `json:"file"`
	SHA256   string `json:"sha256"`
	Bytes    int64  `json:"bytes"`
	Verified bool   `json:"verified"`
}

type configEvidence struct {
	ToyBuilderScript       string             `json:"toy_builder_script"`
	ToyBuilderScriptSHA256 string             `json:"toy_builder_script_sha256"`
	ToyDir                 string             `json:"toy_dir"`
	ToyModels              []toyModelEvidence `json:"toy_models"`
	SoftmaxCapacities      []int              `json:"softmax_capacities"`
	AttentionCapacities    []int              `json:"attention_capacities"`
	MatmulCapacities       []int              `json:"matmul_capacities"`
	GemmFixedLDACapacities []int              `json:"gemm_fixed_lda_capacities"`
	BaselineCapacity       int                `json:"baseline_capacity"`
	TailPerturbationCap    int                `json:"tail_perturbation_capacity"`
	OracleProvider         string             `json:"oracle_provider"`
	TargetProvider         string             `json:"target_provider"`
	CUDAProviderOptions    map[string]string  `json:"cuda_provider_options"`
	ORTVersion             string             `json:"onnxruntime_version"`
	NCUTool                string             `json:"ncu_tool"`
	NCUVersion             string             `json:"ncu_version"`
	RealModelMaxNewTokens  []int              `json:"real_model_max_new_tokens"`
	RealModelExpectedMasks []int              `json:"real_model_expected_mask_lengths"`
}

type softmaxRow struct {
	Capacity          int     `json:"capacity"`
	TotalBits         int     `json:"total_bits"`
	CPUMaxAbs         float64 `json:"cpu_vs_base_max_abs"`
	CPUExactBits      int     `json:"cpu_vs_base_exact_bits"`
	GPUMaxAbs         float64 `json:"gpu_vs_base_max_abs"`
	GPUExactBits      int     `json:"gpu_vs_base_exact_bits"`
	CPUVsGPUMaxAbs    float64 `json:"cpu_vs_gpu_max_abs"`
	CPUVsGPUExactBits int     `json:"cpu_vs_gpu_exact_bits"`
}

type attentionDiff struct {
	LogitsMaxAbs     float64 `json:"logits_max_abs"`
	LogitsExactBits  int     `json:"logits_exact_bits"`
	Probs16MaxAbs    float64 `json:"probs16_max_abs"`
	Probs16ExactBits int     `json:"probs16_exact_bits"`
	OutMaxAbs        float64 `json:"out_max_abs"`
	OutExactBits     int     `json:"out_exact_bits"`
	TailProbMaxAbs   float64 `json:"tail_prob_max_abs"`
	TailProbNonzero  int     `json:"tail_prob_nonzero"`
	TailLogitMax     float64 `json:"tail_logit_max"`
}

type attentionRow struct {
	Capacity        int           `json:"capacity"`
	TotalLogitsBits int           `json:"total_logits_bits"`
	TotalOutBits    int           `json:"total_pv_output_bits"`
	CUDA            attentionDiff `json:"cuda"`
	CPU             attentionDiff `json:"cpu"`
}

type matmulRow struct {
	Capacity          int     `json:"capacity"`
	Mod8              int     `json:"mod8"`
	Mod16             int     `json:"mod16"`
	Mod32             int     `json:"mod32"`
	TotalBits         int     `json:"total_bits"`
	CPUMaxAbs         float64 `json:"cpu_vs_base_max_abs"`
	CPUExactBits      int     `json:"cpu_vs_base_exact_bits"`
	GPUMaxAbs         float64 `json:"gpu_vs_base_max_abs"`
	GPUExactBits      int     `json:"gpu_vs_base_exact_bits"`
	CPUVsGPUMaxAbs    float64 `json:"cpu_vs_gpu_max_abs"`
	CPUVsGPUExactBits int     `json:"cpu_vs_gpu_exact_bits"`
}

type tailCase struct {
	Name                string  `json:"name"`
	PTail               string  `json:"p_tail"`
	VTail               string  `json:"v_tail"`
	VsZeroTailMaxAbs    float64 `json:"vs_zero_tail_max_abs"`
	VsZeroTailExactBits int     `json:"vs_zero_tail_exact_bits"`
	VsBaselineMaxAbs    float64 `json:"vs_baseline_max_abs"`
	VsBaselineExactBits int     `json:"vs_baseline_exact_bits"`
	NaNCount            int     `json:"nan_count"`
	FiniteCount         int     `json:"finite_count"`
	TotalBits           int     `json:"total_bits"`
}

type tailPerturbation struct {
	Capacity            int        `json:"capacity"`
	ZeroTailVsBaseMax   float64    `json:"zero_tail_vs_baseline_max_abs"`
	ZeroTailVsBaseExact int        `json:"zero_tail_vs_baseline_exact_bits"`
	ZeroTailVsBaseTotal int        `json:"zero_tail_vs_baseline_total_bits"`
	Cases               []tailCase `json:"cases"`
}

type degenerateRow struct {
	Capacity     int     `json:"capacity"`
	MaxAbs       float64 `json:"max_abs"`
	ExactBits    int     `json:"exact_bits"`
	CPUMaxAbs    float64 `json:"cpu_max_abs"`
	CPUExactBits int     `json:"cpu_exact_bits"`
	TotalBits    int     `json:"total_bits"`
}

type degenerateOnes struct {
	Capacities []int           `json:"capacities"`
	Rows       []degenerateRow `json:"rows"`
	AllExact   bool            `json:"all_exact"`
}

type equivalenceClass struct {
	Capacities []int `json:"capacities"`
	Size       int   `json:"size"`
}

type pairwiseEquality struct {
	Classes       []equivalenceClass `json:"classes"`
	BaselineClass []int              `json:"baseline_class"`
	EqualPairs    int                `json:"equal_pairs"`
	TotalPairs    int                `json:"total_pairs"`
}

type determinismCase struct {
	Name      string  `json:"name"`
	Expected  string  `json:"expected"`
	MaxAbs    float64 `json:"max_abs"`
	ExactBits int     `json:"exact_bits"`
	TotalBits int     `json:"total_bits"`
	Passed    bool    `json:"passed"`
}

type gemmRow struct {
	Capacity          int     `json:"capacity"`
	Mod8              int     `json:"mod8"`
	TotalBits         int     `json:"total_bits"`
	CPUMaxAbs         float64 `json:"cpu_vs_base_max_abs"`
	CPUExactBits      int     `json:"cpu_vs_base_exact_bits"`
	GPUMaxAbs         float64 `json:"gpu_vs_base_max_abs"`
	GPUExactBits      int     `json:"gpu_vs_base_exact_bits"`
	CPUVsGPUMaxAbs    float64 `json:"cpu_vs_gpu_max_abs"`
	CPUVsGPUExactBits int     `json:"cpu_vs_gpu_exact_bits"`
}

type ncuLaunch struct {
	Launch             int    `json:"launch"`
	Capacity           int    `json:"capacity"`
	KernelName         string `json:"kernel_name"`
	BlockSize          string `json:"block_size"`
	GridSize           string `json:"grid_size"`
	SharedMemBytes     int    `json:"shared_mem_bytes"`
	RegistersPerThread int    `json:"registers_per_thread"`
}

type ncuSoftmax struct {
	Launches            []ncuLaunch `json:"launches"`
	DistinctKernelNames []string    `json:"distinct_kernel_names"`
	AllCaptured         bool        `json:"all_captured"`
}

type ncuMatmul struct {
	Launches            []ncuLaunch `json:"launches"`
	DistinctKernelNames []string    `json:"distinct_kernel_names"`
	AllCaptured         bool        `json:"all_captured"`
}

type ncuEvidence struct {
	Tool    string     `json:"tool"`
	Version string     `json:"version"`
	Metrics []string   `json:"metrics"`
	Softmax ncuSoftmax `json:"softmax"`
	Matmul  ncuMatmul  `json:"matmul"`
}

type tensorShape struct {
	DType string `json:"dtype"`
	Shape []int  `json:"shape"`
}

type realProfileRow struct {
	MaxNewTokens           int         `json:"max_new_tokens"`
	AttentionMaskLength    int         `json:"attention_mask_length"`
	KVStorageLen           int         `json:"kv_storage_len"`
	PromptTokens           int         `json:"prompt_tokens"`
	ImageTokens            int         `json:"image_tokens"`
	DecoderProfileBytes    int         `json:"decoder_profile_bytes"`
	DecoderProfileEvents   int         `json:"decoder_profile_events"`
	SoftmaxNodeCount       int         `json:"softmax_node_count"`
	FusedMatMulNodeCount   int         `json:"fused_matmul_node_count"`
	PVMatMulNodeCount      int         `json:"pv_matmul_node_count"`
	SoftmaxInputShape      tensorShape `json:"softmax_input_shape"`
	FusedMatMulQShape      tensorShape `json:"fused_matmul_q_shape"`
	FusedMatMulKShape      tensorShape `json:"fused_matmul_k_shape"`
	FusedMatMulOutputShape tensorShape `json:"fused_matmul_output_shape"`
	PVMatMulPShape         tensorShape `json:"pv_matmul_p_shape"`
	PVMatMulVShape         tensorShape `json:"pv_matmul_v_shape"`
	PVMatMulOutputShape    tensorShape `json:"pv_matmul_output_shape"`
	SoftmaxTotalDurUS      float64     `json:"softmax_total_dur_us"`
	FusedMatMulTotalDurUS  float64     `json:"fused_matmul_total_dur_us"`
	PVMatMulTotalDurUS     float64     `json:"pv_matmul_total_dur_us"`
}

type realModelEvidence struct {
	ModelDir            string           `json:"model_dir"`
	ModelFamily         string           `json:"model_family"`
	ModelRevision       string           `json:"model_revision"`
	Manifest            fileHash         `json:"manifest"`
	ManifestVerified    bool             `json:"manifest_verified"`
	Decoder             fileHash         `json:"decoder"`
	DecoderVerified     bool             `json:"decoder_verified"`
	Fixture             fileHash         `json:"fixture"`
	FixtureVerified     bool             `json:"fixture_verified"`
	GoldenJSON          fileHash         `json:"golden_json"`
	GoldenVerified      bool             `json:"golden_verified"`
	GoldenCaseID        string           `json:"golden_case_id"`
	ExpectedPrompt      int              `json:"expected_prompt_tokens"`
	ExpectedImageTokens int              `json:"expected_image_tokens"`
	ObservedPrompt      int              `json:"observed_prompt_tokens"`
	ObservedImageTokens int              `json:"observed_image_tokens"`
	Profiles            []realProfileRow `json:"profiles"`
	ProfileDirRemoved   bool             `json:"profile_dir_removed"`
}

type hypothesis struct {
	Hypothesis string `json:"hypothesis"`
	Verdict    string `json:"verdict"`
	Evidence   string `json:"evidence"`
}

type phase51Link struct {
	AttentionMaskLengthModulus int    `json:"attention_mask_length_modulus"`
	CapacitySweepMaxNewTokens  []int  `json:"capacity_sweep_max_new_tokens"`
	ObservedMaskLengths        []int  `json:"observed_mask_lengths"`
	MatmulSweepCapacityCount   int    `json:"matmul_sweep_capacity_count"`
	Note                       string `json:"note"`
}

type phase52Link struct {
	RerunInPhase55       bool   `json:"rerun_in_phase55"`
	PriorFirstChunkValue string `json:"prior_first_chunk_kv_prefix_non_exact"`
	Note                 string `json:"note"`
}

type analysis struct {
	ConfirmedMechanism           string       `json:"confirmed_mechanism"`
	KernelSelectionVsBitEquality string       `json:"kernel_selection_vs_bit_equality"`
	Findings                     []string     `json:"findings"`
	ExcludedHypotheses           []hypothesis `json:"excluded_hypotheses"`
	Phase51Link                  phase51Link  `json:"phase51_link"`
	Phase52Link                  phase52Link  `json:"phase52_link"`
}

type gateCheck struct {
	ID          string `json:"id"`
	Description string `json:"description"`
	Passed      bool   `json:"passed"`
	Detail      string `json:"detail"`
}

type gateSummary struct {
	Total  int `json:"total"`
	Passed int `json:"passed"`
	Failed int `json:"failed"`
}

type report struct {
	Schema                string            `json:"schema"`
	ReportType            string            `json:"report_type"`
	GeneratedAt           string            `json:"generated_at"`
	RunnerPrefix          string            `json:"runner_prefix"`
	Method                string            `json:"method"`
	Host                  hostInfo          `json:"host"`
	Config                configEvidence    `json:"config"`
	SoftmaxSweep          []softmaxRow      `json:"softmax_sweep"`
	AttentionSweep        []attentionRow    `json:"attention_sweep"`
	MatmulSweep           []matmulRow       `json:"matmul_sweep"`
	TailPerturbation      tailPerturbation  `json:"tail_perturbation"`
	DegenerateOnes        degenerateOnes    `json:"degenerate_ones"`
	MatmulPairwise        pairwiseEquality  `json:"matmul_pairwise_equality"`
	Determinism           []determinismCase `json:"determinism"`
	GemmFixedLDASweep     []gemmRow         `json:"gemm_fixed_lda_sweep"`
	NCU                   ncuEvidence       `json:"ncu"`
	RealModel             realModelEvidence `json:"real_model_profiles"`
	Analysis              analysis          `json:"analysis"`
	GateChecks            []gateCheck       `json:"gate_checks"`
	GateSummary           gateSummary       `json:"gate_summary"`
	GateAllPassed         bool              `json:"gate_all_passed"`
	ProductionCodeChanged bool              `json:"production_code_changed"`
	Recommended           string            `json:"recommended"`
	AdoptionStatus        string            `json:"adoption_status"`
	Limitations           []string          `json:"limitations"`
}

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

func run(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("cudakernelcheck", flag.ContinueOnError)
	fs.SetOutput(stderr)
	reportPath := fs.String("report", "", "path to frozen Phase 55 report JSON")
	expectedSHA := fs.String("expected-sha256", reportSHA256, "expected frozen report SHA-256")
	sourcePath := fs.String("source-manifest", "", "path to source manifest")
	repoRoot := fs.String("repo-root", "", "repository root for source manifest verification")
	manifestPath := fs.String("manifest", "", "optional published 2B model manifest for provenance binding")
	if err := fs.Parse(args); err != nil {
		return 1
	}
	fail := func(err error) int {
		fmt.Fprintf(stderr, "cudakernelcheck: %v\n", err)
		return 1
	}
	if *reportPath == "" {
		return fail(errors.New("required flag -report"))
	}
	raw, err := os.ReadFile(*reportPath)
	if err != nil {
		return fail(fmt.Errorf("read report: %w", err))
	}
	if _, err := validateFrozenBytes(raw, *expectedSHA); err != nil {
		return fail(err)
	}
	rep, err := decodeStrictReport(raw)
	if err != nil {
		return fail(err)
	}
	if err := validateReport(rep); err != nil {
		return fail(err)
	}
	if *sourcePath != "" {
		if err := validateSourceManifestFile(*sourcePath, *repoRoot); err != nil {
			return fail(err)
		}
	}
	if *manifestPath != "" {
		if err := validatePublishedManifest(*manifestPath); err != nil {
			return fail(err)
		}
	}
	fmt.Fprintf(stdout, "cudakernelcheck: OK report=%s sha256=%s source_manifest=%s\n", *reportPath, reportSHA256, *sourcePath)
	return 0
}

func validatePublishedManifest(path string) error {
	raw, err := os.ReadFile(path)
	if err != nil {
		return fmt.Errorf("read manifest: %w", err)
	}
	if len(raw) != realManifestBytes {
		return fmt.Errorf("manifest bytes=%d want %d", len(raw), realManifestBytes)
	}
	sum := sha256.Sum256(raw)
	if hex.EncodeToString(sum[:]) != realManifestSHA256 {
		return fmt.Errorf("manifest sha256=%s want %s", hex.EncodeToString(sum[:]), realManifestSHA256)
	}
	return nil
}

func validateFrozenBytes(raw []byte, expectedSHA string) ([]byte, error) {
	if len(raw) != reportBytes {
		return nil, fmt.Errorf("frozen report bytes=%d want %d", len(raw), reportBytes)
	}
	if bytes.ContainsRune(raw, '\r') {
		return nil, errors.New("frozen report contains CR byte")
	}
	if len(raw) == 0 || raw[len(raw)-1] != '\n' {
		return nil, errors.New("frozen report must end with LF")
	}
	sum := sha256.Sum256(raw)
	got := hex.EncodeToString(sum[:])
	if got != reportSHA256 {
		return nil, fmt.Errorf("frozen report sha256=%s want %s", got, reportSHA256)
	}
	if expectedSHA != "" && got != expectedSHA {
		return nil, fmt.Errorf("report sha256=%s does not match expected-sha256=%s", got, expectedSHA)
	}
	return raw, nil
}

func decodeStrictReport(raw []byte) (*report, error) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	var rep report
	if err := dec.Decode(&rep); err != nil {
		return nil, fmt.Errorf("decode report: %w", err)
	}
	var trailing any
	if err := dec.Decode(&trailing); err != io.EOF {
		return nil, errors.New("report has trailing JSON data")
	}
	return &rep, nil
}

func nonNegFinite(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0) && v >= 0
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

func containsAll(s string, needles ...string) error {
	for _, n := range needles {
		if !strings.Contains(s, n) {
			return fmt.Errorf("missing %q", n)
		}
	}
	return nil
}

func hasShape(s tensorShape, dtype string, dims ...int) bool {
	return s.DType == dtype && sameInts(s.Shape, dims)
}

func validateReport(r *report) error {
	if r == nil {
		return errors.New("nil report")
	}
	if r.Schema != schema {
		return fmt.Errorf("schema=%q want %q", r.Schema, schema)
	}
	if r.ReportType != reportType {
		return fmt.Errorf("report_type=%q want %q", r.ReportType, reportType)
	}
	if r.RunnerPrefix != runnerPrefix {
		return fmt.Errorf("runner_prefix=%q want %q", r.RunnerPrefix, runnerPrefix)
	}
	if _, err := time.Parse(time.RFC3339, r.GeneratedAt); err != nil {
		return fmt.Errorf("generated_at invalid: %w", err)
	}
	if err := containsAll(r.Method,
		"Phase 55",
		"softmax_toy.onnx",
		"capacity columns beyond 260 masked to -10000",
		"attn_toy3.onnx",
		"mm_toy.onnx",
		"gemm_fixed_lda.onnx",
		"CPU EP oracle session",
		"use_tf32=0",
		"BenchmarkPrefillDiagnostics",
		"multi_5obj_480x480",
		"No production code, manifest, threshold, model artifact, or frozen report is modified.",
	); err != nil {
		return fmt.Errorf("method: %w", err)
	}
	if strings.Contains(r.Method, "1e-5 to 1e-4") {
		return errors.New("method contains stale tolerance text")
	}
	if err := validateHost(r.Host); err != nil {
		return err
	}
	if err := validateConfig(r.Config); err != nil {
		return err
	}
	if err := validateSoftmax(r.SoftmaxSweep); err != nil {
		return err
	}
	if err := validateAttention(r.AttentionSweep); err != nil {
		return err
	}
	if err := validateMatmul(r.MatmulSweep); err != nil {
		return err
	}
	if err := validatePairwise(r.MatmulPairwise, r.MatmulSweep); err != nil {
		return err
	}
	if err := validateTail(r.TailPerturbation); err != nil {
		return err
	}
	if err := validateDegenerate(r.DegenerateOnes); err != nil {
		return err
	}
	if err := validateDeterminism(r.Determinism, r.MatmulSweep); err != nil {
		return err
	}
	if err := validateGemm(r.GemmFixedLDASweep); err != nil {
		return err
	}
	if err := validateNCU(r.NCU); err != nil {
		return err
	}
	if err := validateRealModel(r.RealModel, r.MatmulPairwise.BaselineClass); err != nil {
		return err
	}
	if err := validateAnalysis(r.Analysis); err != nil {
		return err
	}
	if err := validateGates(r.GateChecks, r.GateSummary, r.GateAllPassed); err != nil {
		return err
	}
	if r.ProductionCodeChanged {
		return errors.New("production_code_changed must be false")
	}
	if r.AdoptionStatus != "diagnostic_evidence_only_not_adopted" {
		return fmt.Errorf("adoption_status=%q", r.AdoptionStatus)
	}
	if err := containsAll(r.Recommended,
		"Keep the published 2B fp16 contract v3 artifact",
		"not a new gate",
		"deterministic and expected",
	); err != nil {
		return fmt.Errorf("recommended: %w", err)
	}
	if len(r.Limitations) != 12 {
		return fmt.Errorf("limitations=%d want 12", len(r.Limitations))
	}
	for i, l := range r.Limitations {
		if strings.TrimSpace(l) == "" {
			return fmt.Errorf("limitations[%d] empty", i)
		}
	}
	if err := containsAll(r.Limitations[6],
		"attention/PV <= 0.02",
		"2D Gemm <= 0.01",
		"fp16 ULPs",
	); err != nil {
		return fmt.Errorf("limitations[6]: %w", err)
	}
	if err := containsAll(r.Limitations[7], "offline checker verifies frozen bytes", "never reruns the GPU"); err != nil {
		return fmt.Errorf("limitations[7]: %w", err)
	}
	if err := containsAll(r.Limitations[8], "diagnostic evidence only", "no contract v4 adoption"); err != nil {
		return fmt.Errorf("limitations[8]: %w", err)
	}
	return nil
}

func validateHost(h hostInfo) error {
	if h.OS != "windows" || h.Arch != "amd64" {
		return fmt.Errorf("host os/arch=%s/%s want windows/amd64", h.OS, h.Arch)
	}
	if h.LogicalCPUs <= 0 {
		return fmt.Errorf("host logical_cpus=%d", h.LogicalCPUs)
	}
	if strings.TrimSpace(h.GoVersion) == "" || strings.TrimSpace(h.GPUName) == "" || h.GPUTotalMemoryMiB <= 0 || strings.TrimSpace(h.GPUDriverVersion) == "" {
		return errors.New("host metadata incomplete")
	}
	return nil
}

func validateConfig(c configEvidence) error {
	if c.ToyBuilderScript != builderScript {
		return fmt.Errorf("toy_builder_script=%q want %q", c.ToyBuilderScript, builderScript)
	}
	if c.ToyBuilderScriptSHA256 != builderScriptSHA256 {
		return fmt.Errorf("toy_builder_script_sha256=%q want %q", c.ToyBuilderScriptSHA256, builderScriptSHA256)
	}
	if strings.TrimSpace(c.ToyDir) == "" {
		return errors.New("toy_dir empty")
	}
	wantModels := []toyModelEvidence{
		{Role: "softmax", File: softmaxToyFile, SHA256: softmaxToySHA256, Bytes: softmaxToyBytes, Verified: true},
		{Role: "attention", File: attentionToyFile, SHA256: attentionToySHA256, Bytes: attentionToyBytes, Verified: true},
		{Role: "batched_pv_matmul", File: matmulToyFile, SHA256: matmulToySHA256, Bytes: matmulToyBytes, Verified: true},
		{Role: "fixed_lda_gemm", File: gemmFixedLDAToyFile, SHA256: gemmFixedLDAToySHA256, Bytes: gemmFixedLDAToyBytes, Verified: true},
	}
	if len(c.ToyModels) != len(wantModels) {
		return fmt.Errorf("toy_models=%d want %d", len(c.ToyModels), len(wantModels))
	}
	for i := range wantModels {
		if c.ToyModels[i] != wantModels[i] {
			return fmt.Errorf("toy_models[%d]=%+v want %+v", i, c.ToyModels[i], wantModels[i])
		}
	}
	if !sameInts(c.SoftmaxCapacities, softmaxCapacities) {
		return fmt.Errorf("softmax_capacities=%v want %v", c.SoftmaxCapacities, softmaxCapacities)
	}
	if !sameInts(c.AttentionCapacities, attentionCapacities) {
		return fmt.Errorf("attention_capacities=%v want %v", c.AttentionCapacities, attentionCapacities)
	}
	if !sameInts(c.MatmulCapacities, matmulCapacities) {
		return fmt.Errorf("matmul_capacities=%v want %v", c.MatmulCapacities, matmulCapacities)
	}
	if !sameInts(c.GemmFixedLDACapacities, gemmFixedLDACaps) {
		return fmt.Errorf("gemm_fixed_lda_capacities=%v want %v", c.GemmFixedLDACapacities, gemmFixedLDACaps)
	}
	if c.BaselineCapacity != baselineCapacity || c.TailPerturbationCap != tailPerturbationCap {
		return fmt.Errorf("baseline/tail capacity=%d/%d want %d/%d", c.BaselineCapacity, c.TailPerturbationCap, baselineCapacity, tailPerturbationCap)
	}
	if c.OracleProvider != "CPUExecutionProvider" || c.TargetProvider != "CUDAExecutionProvider" {
		return fmt.Errorf("providers oracle=%q target=%q", c.OracleProvider, c.TargetProvider)
	}
	if len(c.CUDAProviderOptions) != 1 || c.CUDAProviderOptions["use_tf32"] != "0" {
		return fmt.Errorf("cuda_provider_options=%v", c.CUDAProviderOptions)
	}
	if c.ORTVersion != ortVersionExpected {
		return fmt.Errorf("onnxruntime_version=%q want %q", c.ORTVersion, ortVersionExpected)
	}
	if strings.TrimSpace(c.NCUTool) == "" {
		return errors.New("ncu_tool empty")
	}
	if c.NCUVersion != ncuVersionExpected {
		return fmt.Errorf("ncu_version=%q want %q", c.NCUVersion, ncuVersionExpected)
	}
	if !sameInts(c.RealModelMaxNewTokens, realModelMaxNew) {
		return fmt.Errorf("real_model_max_new_tokens=%v want %v", c.RealModelMaxNewTokens, realModelMaxNew)
	}
	if !sameInts(c.RealModelExpectedMasks, realMaskLengths) {
		return fmt.Errorf("real_model_expected_mask_lengths=%v want %v", c.RealModelExpectedMasks, realMaskLengths)
	}
	return nil
}

func validateSoftmax(rows []softmaxRow) error {
	if len(rows) != len(softmaxCapacities) {
		return fmt.Errorf("softmax_sweep rows=%d want %d", len(rows), len(softmaxCapacities))
	}
	for i, r := range rows {
		if r.Capacity != softmaxCapacities[i] {
			return fmt.Errorf("softmax_sweep[%d] capacity=%d want %d", i, r.Capacity, softmaxCapacities[i])
		}
		if r.TotalBits != expectedTotalLogits {
			return fmt.Errorf("softmax_sweep[%d] total_bits=%d want %d", i, r.TotalBits, expectedTotalLogits)
		}
		if !nonNegFinite(r.CPUMaxAbs) || !nonNegFinite(r.GPUMaxAbs) || !nonNegFinite(r.CPUVsGPUMaxAbs) {
			return fmt.Errorf("softmax_sweep[%d] non-finite diff", i)
		}
		if r.CPUExactBits < 0 || r.CPUExactBits > r.TotalBits || r.GPUExactBits < 0 || r.GPUExactBits > r.TotalBits || r.CPUVsGPUExactBits < 0 || r.CPUVsGPUExactBits > r.TotalBits {
			return fmt.Errorf("softmax_sweep[%d] exact_bits out of range", i)
		}
		if r.GPUMaxAbs != 0 || r.GPUExactBits != r.TotalBits {
			return fmt.Errorf("softmax_sweep[%d] CUDA not bit-identical to baseline", i)
		}
		if r.CPUMaxAbs != 0 || r.CPUExactBits != r.TotalBits {
			return fmt.Errorf("softmax_sweep[%d] CPU not bit-identical to baseline", i)
		}
	}
	return nil
}

func diffOutOfRange(d attentionDiff, totalLogits, totalOut int) bool {
	return d.LogitsMaxAbs != 0 || d.LogitsExactBits != totalLogits ||
		d.Probs16MaxAbs != 0 || d.Probs16ExactBits != totalLogits ||
		!nonNegFinite(d.OutMaxAbs) || d.OutExactBits < 0 || d.OutExactBits > totalOut ||
		!nonNegFinite(d.TailProbMaxAbs) || d.TailProbNonzero != 0
}

func validateAttention(rows []attentionRow) error {
	if len(rows) != len(attentionCapacities) {
		return fmt.Errorf("attention_sweep rows=%d want %d", len(rows), len(attentionCapacities))
	}
	exact, nonExact := 0, 0
	maxAbs := 0.0
	for i, r := range rows {
		if r.Capacity != attentionCapacities[i] {
			return fmt.Errorf("attention_sweep[%d] capacity=%d want %d", i, r.Capacity, attentionCapacities[i])
		}
		if r.TotalLogitsBits != expectedTotalLogits || r.TotalOutBits != expectedTotalPvOut {
			return fmt.Errorf("attention_sweep[%d] totals=%d/%d", i, r.TotalLogitsBits, r.TotalOutBits)
		}
		for name, d := range map[string]attentionDiff{"cuda": r.CUDA, "cpu": r.CPU} {
			if diffOutOfRange(d, r.TotalLogitsBits, r.TotalOutBits) {
				return fmt.Errorf("attention_sweep[%d] %s logits/probs/tail invariant violated", i, name)
			}
			if d.TailProbMaxAbs != 0 || d.TailProbNonzero != 0 {
				return fmt.Errorf("attention_sweep[%d] %s tail probabilities nonzero", i, name)
			}
			if r.Capacity == baselineCapacity {
				if d.TailLogitMax != 0 {
					return fmt.Errorf("attention_sweep[%d] %s baseline tail logit=%g want 0", i, name, d.TailLogitMax)
				}
			} else if d.TailLogitMax != -10000 {
				return fmt.Errorf("attention_sweep[%d] %s tail logit=%g want -10000", i, name, d.TailLogitMax)
			}
		}
		if r.CPU.OutMaxAbs != 0 || r.CPU.OutExactBits != r.TotalOutBits {
			return fmt.Errorf("attention_sweep[%d] CPU PV output not bit-identical to baseline", i)
		}
		if r.CUDA.OutMaxAbs == 0 && r.CUDA.OutExactBits == r.TotalOutBits {
			exact++
		} else {
			if !(r.CUDA.OutMaxAbs > 0 && r.CUDA.OutExactBits < r.TotalOutBits) {
				return fmt.Errorf("attention_sweep[%d] CUDA PV output diff flags inconsistent", i)
			}
			nonExact++
		}
		if r.CUDA.OutMaxAbs > maxAbs {
			maxAbs = r.CUDA.OutMaxAbs
		}
	}
	if exact != 3 || nonExact != 6 {
		return fmt.Errorf("attention CUDA exact/nonexact=%d/%d want 3/6", exact, nonExact)
	}
	if maxAbs <= 0 || maxAbs > attentionEnvelopeMax {
		return fmt.Errorf("attention CUDA max_abs=%g outside (0, %g]", maxAbs, attentionEnvelopeMax)
	}
	return nil
}

func validateMatmul(rows []matmulRow) error {
	if len(rows) != len(matmulCapacities) {
		return fmt.Errorf("matmul_sweep rows=%d want %d", len(rows), len(matmulCapacities))
	}
	exact, nonExact, divergent := 0, 0, 0
	maxAbs := 0.0
	for i, r := range rows {
		if r.Capacity != matmulCapacities[i] {
			return fmt.Errorf("matmul_sweep[%d] capacity=%d want %d", i, r.Capacity, matmulCapacities[i])
		}
		if r.Mod8 != r.Capacity%8 || r.Mod16 != r.Capacity%16 || r.Mod32 != r.Capacity%32 {
			return fmt.Errorf("matmul_sweep[%d] mod fields mismatch capacity %d", i, r.Capacity)
		}
		if r.TotalBits != expectedTotalPvOut {
			return fmt.Errorf("matmul_sweep[%d] total_bits=%d want %d", i, r.TotalBits, expectedTotalPvOut)
		}
		if !nonNegFinite(r.CPUMaxAbs) || !nonNegFinite(r.GPUMaxAbs) || !nonNegFinite(r.CPUVsGPUMaxAbs) {
			return fmt.Errorf("matmul_sweep[%d] non-finite diff", i)
		}
		if r.CPUExactBits != r.TotalBits || r.CPUMaxAbs != 0 {
			return fmt.Errorf("matmul_sweep[%d] CPU not bit-identical to baseline", i)
		}
		if r.GPUMaxAbs == 0 && r.GPUExactBits == r.TotalBits {
			exact++
		} else {
			if !(r.GPUMaxAbs > 0 && r.GPUExactBits < r.TotalBits) {
				return fmt.Errorf("matmul_sweep[%d] CUDA diff flags inconsistent", i)
			}
			nonExact++
		}
		if r.GPUMaxAbs > maxAbs {
			maxAbs = r.GPUMaxAbs
		}
		if r.CPUVsGPUMaxAbs <= 0 || r.CPUVsGPUExactBits >= r.TotalBits {
			return fmt.Errorf("matmul_sweep[%d] CPU-vs-CUDA row not divergent", i)
		}
		divergent++
	}
	if exact != 3 || nonExact != 22 {
		return fmt.Errorf("matmul CUDA exact/nonexact=%d/%d want 3/22", exact, nonExact)
	}
	if divergent != 25 {
		return fmt.Errorf("matmul divergent rows=%d want 25", divergent)
	}
	if maxAbs <= 0 || maxAbs > attentionEnvelopeMax {
		return fmt.Errorf("matmul CUDA max_abs=%g outside (0, %g]", maxAbs, attentionEnvelopeMax)
	}
	return nil
}

func validatePairwise(p pairwiseEquality, rows []matmulRow) error {
	if len(p.Classes) != 11 {
		return fmt.Errorf("pairwise classes=%d want 11", len(p.Classes))
	}
	seen := map[int]int{}
	sumPairs := 0
	prevFirst := -1
	for i, cl := range p.Classes {
		if len(cl.Capacities) == 0 || cl.Size != len(cl.Capacities) {
			return fmt.Errorf("pairwise class[%d] size=%d caps=%v", i, cl.Size, cl.Capacities)
		}
		if cl.Capacities[0] <= prevFirst {
			return fmt.Errorf("pairwise classes not sorted by first capacity at index %d", i)
		}
		prevFirst = cl.Capacities[0]
		for j, c := range cl.Capacities {
			if j > 0 && c <= cl.Capacities[j-1] {
				return fmt.Errorf("pairwise class[%d] capacities not strictly ascending", i)
			}
			if _, dup := seen[c]; dup {
				return fmt.Errorf("pairwise capacity %d duplicated", c)
			}
			seen[c] = i
		}
		sumPairs += cl.Size * (cl.Size - 1) / 2
	}
	if len(seen) != len(matmulCapacities) {
		return fmt.Errorf("pairwise partition size=%d want %d", len(seen), len(matmulCapacities))
	}
	for _, c := range matmulCapacities {
		if _, ok := seen[c]; !ok {
			return fmt.Errorf("pairwise partition missing capacity %d", c)
		}
	}
	if p.TotalPairs != len(matmulCapacities)*(len(matmulCapacities)-1)/2 {
		return fmt.Errorf("pairwise total_pairs=%d want %d", p.TotalPairs, len(matmulCapacities)*(len(matmulCapacities)-1)/2)
	}
	if p.EqualPairs != sumPairs {
		return fmt.Errorf("pairwise equal_pairs=%d want %d", p.EqualPairs, sumPairs)
	}
	if !sameInts(p.BaselineClass, []int{260, 292, 772}) {
		return fmt.Errorf("pairwise baseline_class=%v want [260 292 772]", p.BaselineClass)
	}
	baseIdx, ok := seen[baselineCapacity]
	if !ok || !sameInts(p.Classes[baseIdx].Capacities, p.BaselineClass) {
		return errors.New("pairwise baseline_class does not match class containing 260")
	}
	derived := make([]int, 0, len(p.BaselineClass))
	for _, r := range rows {
		if r.GPUMaxAbs == 0 && r.GPUExactBits == r.TotalBits {
			derived = append(derived, r.Capacity)
		}
	}
	if !sameInts(derived, p.BaselineClass) {
		return fmt.Errorf("pairwise baseline_class=%v does not match exact CUDA sweep rows %v", p.BaselineClass, derived)
	}
	return nil
}

func validateTail(t tailPerturbation) error {
	if t.Capacity != tailPerturbationCap {
		return fmt.Errorf("tail capacity=%d want %d", t.Capacity, tailPerturbationCap)
	}
	if t.ZeroTailVsBaseTotal != expectedTotalPvOut {
		return fmt.Errorf("tail total_bits=%d want %d", t.ZeroTailVsBaseTotal, expectedTotalPvOut)
	}
	if !nonNegFinite(t.ZeroTailVsBaseMax) || t.ZeroTailVsBaseExact < 0 || t.ZeroTailVsBaseExact > t.ZeroTailVsBaseTotal {
		return errors.New("tail zero-tail baseline diff out of range")
	}
	if t.ZeroTailVsBaseMax <= 0 || t.ZeroTailVsBaseExact >= t.ZeroTailVsBaseTotal {
		return errors.New("tail zero-tail baseline diff must be positive and non-exact")
	}
	if len(t.Cases) != 6 {
		return fmt.Errorf("tail cases=%d want 6", len(t.Cases))
	}
	type spec struct {
		p, v string
		kind string
	}
	specs := map[string]spec{
		"p_tail_one_v_tail_zero":    {"1", "0", "unit_zero"},
		"p_tail_zero_v_tail_one":    {"0", "1", "unit_zero"},
		"p_tail_one_v_tail_one":     {"1", "1", "both_one"},
		"p_tail_nan_v_tail_zero":    {"NaN", "0", "nan"},
		"p_tail_posinf_v_tail_zero": {"+Inf", "0", "nan"},
		"p_tail_zero_v_tail_nan":    {"0", "NaN", "nan"},
	}
	seen := map[string]bool{}
	unitZero, bothOne, nanCount := 0, 0, 0
	for i, c := range t.Cases {
		sp, ok := specs[c.Name]
		if !ok {
			return fmt.Errorf("tail case[%d] unknown name %q", i, c.Name)
		}
		if seen[c.Name] {
			return fmt.Errorf("tail case %q duplicated", c.Name)
		}
		seen[c.Name] = true
		if c.PTail != sp.p || c.VTail != sp.v {
			return fmt.Errorf("tail case %q p/v=%q/%q want %q/%q", c.Name, c.PTail, c.VTail, sp.p, sp.v)
		}
		if c.TotalBits != expectedTotalPvOut {
			return fmt.Errorf("tail case %q total_bits=%d want %d", c.Name, c.TotalBits, expectedTotalPvOut)
		}
		switch sp.kind {
		case "nan":
			if c.NaNCount != c.TotalBits || c.FiniteCount != 0 {
				return fmt.Errorf("tail case %q non-finite counts nan=%d finite=%d", c.Name, c.NaNCount, c.FiniteCount)
			}
			if c.VsBaselineMaxAbs != -1 || c.VsBaselineExactBits != 0 || c.VsZeroTailExactBits != 0 || c.VsZeroTailMaxAbs != 0 {
				return fmt.Errorf("tail case %q non-finite diff fields inconsistent", c.Name)
			}
			nanCount++
		case "unit_zero":
			if c.NaNCount != 0 || c.FiniteCount != c.TotalBits {
				return fmt.Errorf("tail case %q finite counts nan=%d finite=%d", c.Name, c.NaNCount, c.FiniteCount)
			}
			if c.VsZeroTailMaxAbs != 0 || c.VsZeroTailExactBits != c.TotalBits {
				return fmt.Errorf("tail case %q not bit-exact to zero tail", c.Name)
			}
			if c.VsBaselineMaxAbs != t.ZeroTailVsBaseMax || c.VsBaselineExactBits != t.ZeroTailVsBaseExact {
				return fmt.Errorf("tail case %q baseline diff mismatch", c.Name)
			}
			unitZero++
		case "both_one":
			if c.NaNCount != 0 || c.FiniteCount != c.TotalBits {
				return fmt.Errorf("tail case %q finite counts nan=%d finite=%d", c.Name, c.NaNCount, c.FiniteCount)
			}
			if !(c.VsZeroTailMaxAbs > 0 && c.VsZeroTailExactBits < c.TotalBits) {
				return fmt.Errorf("tail case %q expected non-zero tail contribution", c.Name)
			}
			if !(c.VsBaselineMaxAbs > 0 && c.VsBaselineExactBits < c.TotalBits) {
				return fmt.Errorf("tail case %q baseline diff not non-zero", c.Name)
			}
			bothOne++
		}
	}
	if len(seen) != 6 || unitZero != 2 || bothOne != 1 || nanCount != 3 {
		return fmt.Errorf("tail case counts seen=%d unit_zero=%d both_one=%d nan=%d", len(seen), unitZero, bothOne, nanCount)
	}
	return nil
}

func validateDegenerate(d degenerateOnes) error {
	if !d.AllExact {
		return errors.New("degenerate_ones all_exact must be true")
	}
	if !sameInts(d.Capacities, degenerateCaps) {
		return fmt.Errorf("degenerate_ones capacities=%v want %v", d.Capacities, degenerateCaps)
	}
	if len(d.Rows) != len(degenerateCaps) {
		return fmt.Errorf("degenerate_ones rows=%d want %d", len(d.Rows), len(degenerateCaps))
	}
	for i, r := range d.Rows {
		if r.Capacity != degenerateCaps[i] || r.TotalBits != expectedTotalPvOut {
			return fmt.Errorf("degenerate_ones[%d] capacity/total mismatch", i)
		}
		if r.MaxAbs != 0 || r.ExactBits != r.TotalBits || r.CPUMaxAbs != 0 || r.CPUExactBits != r.TotalBits {
			return fmt.Errorf("degenerate_ones[%d] not bit-exact", i)
		}
	}
	return nil
}

func validateDeterminism(rows []determinismCase, matmul []matmulRow) error {
	want := []struct {
		name     string
		expected string
	}{
		{"cuda_same_session_repeat_260", "bit_exact"},
		{"cuda_same_session_repeat_276", "bit_exact"},
		{"cuda_sweep_vs_rerun_260", "bit_exact"},
		{"cuda_sweep_vs_rerun_276", "bit_exact"},
		{"cuda_fresh_session_260", "bit_exact"},
		{"cuda_fresh_session_276", "bit_exact"},
		{"cpu_vs_cuda_260", "provider_divergent"},
		{"cpu_vs_cuda_276", "provider_divergent"},
	}
	if len(rows) != len(want) {
		return fmt.Errorf("determinism rows=%d want %d", len(rows), len(want))
	}
	exact, divergent := 0, 0
	for i, d := range rows {
		if d.Name != want[i].name || d.Expected != want[i].expected {
			return fmt.Errorf("determinism[%d]=%s/%s want %s/%s", i, d.Name, d.Expected, want[i].name, want[i].expected)
		}
		if !d.Passed || d.TotalBits != expectedTotalPvOut {
			return fmt.Errorf("determinism[%d] passed=%v total=%d", i, d.Passed, d.TotalBits)
		}
		if !nonNegFinite(d.MaxAbs) {
			return fmt.Errorf("determinism[%d] non-finite max_abs", i)
		}
		switch d.Expected {
		case "bit_exact":
			if d.MaxAbs != 0 || d.ExactBits != d.TotalBits {
				return fmt.Errorf("determinism[%d] not bit-exact", i)
			}
			exact++
		case "provider_divergent":
			if !(d.MaxAbs > 0 && d.ExactBits < d.TotalBits) {
				return fmt.Errorf("determinism[%d] provider divergence not recorded", i)
			}
			divergent++
		}
	}
	if exact != 6 || divergent != 2 {
		return fmt.Errorf("determinism exact/divergent=%d/%d want 6/2", exact, divergent)
	}
	for _, pair := range []struct {
		idx int
		cap int
	}{{6, 260}, {7, 276}} {
		var m *matmulRow
		for i := range matmul {
			if matmul[i].Capacity == pair.cap {
				m = &matmul[i]
				break
			}
		}
		if m == nil {
			return fmt.Errorf("determinism cross-check missing matmul capacity %d", pair.cap)
		}
		d := rows[pair.idx]
		if d.MaxAbs != m.CPUVsGPUMaxAbs || d.ExactBits != m.CPUVsGPUExactBits {
			return fmt.Errorf("determinism[%d] does not match matmul sweep row C=%d", pair.idx, pair.cap)
		}
	}
	return nil
}

func validateGemm(rows []gemmRow) error {
	if len(rows) != len(gemmFixedLDACaps) {
		return fmt.Errorf("gemm rows=%d want %d", len(rows), len(gemmFixedLDACaps))
	}
	exact, nonExact := 0, 0
	maxAbs := 0.0
	for i, r := range rows {
		if r.Capacity != gemmFixedLDACaps[i] {
			return fmt.Errorf("gemm[%d] capacity=%d want %d", i, r.Capacity, gemmFixedLDACaps[i])
		}
		if r.Mod8 != r.Capacity%8 || r.TotalBits != expectedTotalGemmOut {
			return fmt.Errorf("gemm[%d] mod/total mismatch", i)
		}
		if !nonNegFinite(r.CPUMaxAbs) || !nonNegFinite(r.GPUMaxAbs) || !nonNegFinite(r.CPUVsGPUMaxAbs) {
			return fmt.Errorf("gemm[%d] non-finite diff", i)
		}
		if r.CPUMaxAbs != 0 || r.CPUExactBits != r.TotalBits {
			return fmt.Errorf("gemm[%d] CPU not bit-invariant", i)
		}
		if r.GPUMaxAbs == 0 && r.GPUExactBits == r.TotalBits {
			exact++
		} else {
			if !(r.GPUMaxAbs > 0 && r.GPUExactBits < r.TotalBits) {
				return fmt.Errorf("gemm[%d] CUDA diff flags inconsistent", i)
			}
			nonExact++
		}
		if r.GPUMaxAbs > maxAbs {
			maxAbs = r.GPUMaxAbs
		}
		if r.CPUVsGPUMaxAbs <= 0 || r.CPUVsGPUExactBits >= r.TotalBits {
			return fmt.Errorf("gemm[%d] CPU-vs-CUDA row not divergent", i)
		}
	}
	if exact != 5 || nonExact != 11 {
		return fmt.Errorf("gemm exact/nonexact=%d/%d want 5/11", exact, nonExact)
	}
	if maxAbs <= 0 || maxAbs > gemmEnvelopeMax {
		return fmt.Errorf("gemm max_abs=%g outside (0, %g]", maxAbs, gemmEnvelopeMax)
	}
	return nil
}

func validateNCU(n ncuEvidence) error {
	if strings.TrimSpace(n.Tool) == "" {
		return errors.New("ncu tool empty")
	}
	if n.Version != ncuVersionExpected {
		return fmt.Errorf("ncu version=%q want %q", n.Version, ncuVersionExpected)
	}
	wantMetrics := []string{
		"launch__grid_size",
		"launch__block_size",
		"launch__shared_mem_per_block_allocated",
		"launch__registers_per_thread",
	}
	if len(n.Metrics) != len(wantMetrics) {
		return fmt.Errorf("ncu metrics=%v", n.Metrics)
	}
	for i, m := range wantMetrics {
		if n.Metrics[i] != m {
			return fmt.Errorf("ncu metrics[%d]=%q want %q", i, n.Metrics[i], m)
		}
	}
	if err := validateNCUGroup("softmax", n.Softmax.Launches, n.Softmax.DistinctKernelNames, n.Softmax.AllCaptured, softmaxCapacities, "softmax", 2); err != nil {
		return err
	}
	if err := validateNCUGroup("matmul", n.Matmul.Launches, n.Matmul.DistinctKernelNames, n.Matmul.AllCaptured, matmulCapacities, "gemm", 4); err != nil {
		return err
	}
	return nil
}

func validateNCUGroup(group string, launches []ncuLaunch, distinct []string, allCaptured bool, caps []int, kernelNeedle string, wantDistinct int) error {
	if !allCaptured {
		return fmt.Errorf("ncu %s all_captured must be true", group)
	}
	if len(launches) != len(caps) {
		return fmt.Errorf("ncu %s launches=%d want %d", group, len(launches), len(caps))
	}
	unique := map[string]bool{}
	for i, l := range launches {
		if l.Launch != i || l.Capacity != caps[i] {
			return fmt.Errorf("ncu %s launch[%d]=%d capacity=%d want %d/%d", group, i, l.Launch, l.Capacity, i, caps[i])
		}
		if strings.TrimSpace(l.KernelName) == "" || !strings.Contains(strings.ToLower(l.KernelName), kernelNeedle) {
			return fmt.Errorf("ncu %s launch[%d] kernel=%q lacks %q", group, i, l.KernelName, kernelNeedle)
		}
		if strings.TrimSpace(l.BlockSize) == "" || strings.TrimSpace(l.GridSize) == "" || l.SharedMemBytes <= 0 || l.RegistersPerThread <= 0 {
			return fmt.Errorf("ncu %s launch[%d] metrics incomplete", group, i)
		}
		unique[l.KernelName] = true
	}
	if len(distinct) != wantDistinct || len(unique) != wantDistinct {
		return fmt.Errorf("ncu %s distinct=%d unique=%d want %d", group, len(distinct), len(unique), wantDistinct)
	}
	seen := map[string]bool{}
	for _, name := range distinct {
		if seen[name] || !unique[name] {
			return fmt.Errorf("ncu %s distinct kernel list inconsistent: %q", group, name)
		}
		seen[name] = true
	}
	return nil
}

func validateRealModel(m realModelEvidence, baselineClass []int) error {
	if m.ModelDir != realModelDir || m.ModelFamily != realModelFamily || m.ModelRevision != realModelRevision {
		return fmt.Errorf("real model identity mismatch dir=%q family=%q revision=%q", m.ModelDir, m.ModelFamily, m.ModelRevision)
	}
	if m.Manifest != (fileHash{SHA256: realManifestSHA256, Bytes: realManifestBytes}) || !m.ManifestVerified {
		return errors.New("real manifest binding mismatch")
	}
	if m.Decoder != (fileHash{SHA256: realDecoderSHA256, Bytes: realDecoderBytes}) || !m.DecoderVerified {
		return errors.New("real decoder binding mismatch")
	}
	if m.Fixture != (fileHash{SHA256: fixtureSHA256, Bytes: fixtureBytes}) || !m.FixtureVerified {
		return errors.New("real fixture binding mismatch")
	}
	if m.GoldenJSON != (fileHash{SHA256: goldenSHA256, Bytes: goldenBytes}) || !m.GoldenVerified {
		return errors.New("real golden binding mismatch")
	}
	if m.GoldenCaseID != goldenCaseID || m.ExpectedPrompt != expectedPromptTokens || m.ExpectedImageTokens != expectedImageTokens || m.ObservedPrompt != expectedPromptTokens || m.ObservedImageTokens != expectedImageTokens {
		return errors.New("real token counts or golden case mismatch")
	}
	if !m.ProfileDirRemoved {
		return errors.New("real profile temp dir not marked removed")
	}
	if len(m.Profiles) != len(realModelMaxNew) {
		return fmt.Errorf("real profiles=%d want %d", len(m.Profiles), len(realModelMaxNew))
	}
	baseSet := map[int]bool{}
	for _, c := range baselineClass {
		baseSet[c] = true
	}
	modMasks := make([]int, 0, len(realMaskLengths))
	for i, p := range m.Profiles {
		if p.MaxNewTokens != realModelMaxNew[i] || p.AttentionMaskLength != realMaskLengths[i] || p.KVStorageLen != p.AttentionMaskLength {
			return fmt.Errorf("real profile[%d] max_new/mask/kv mismatch max=%d mask=%d kv=%d", i, p.MaxNewTokens, p.AttentionMaskLength, p.KVStorageLen)
		}
		if p.PromptTokens != expectedPromptTokens || p.ImageTokens != expectedImageTokens {
			return fmt.Errorf("real profile[%d] token counts=%d/%d", i, p.PromptTokens, p.ImageTokens)
		}
		if p.DecoderProfileBytes <= 0 || p.DecoderProfileEvents <= 0 {
			return fmt.Errorf("real profile[%d] profile bytes/events invalid", i)
		}
		if p.SoftmaxNodeCount != expectedLayerNodes || p.FusedMatMulNodeCount != expectedLayerNodes || p.PVMatMulNodeCount != expectedLayerNodes {
			return fmt.Errorf("real profile[%d] node counts=%d/%d/%d want %d", i, p.SoftmaxNodeCount, p.FusedMatMulNodeCount, p.PVMatMulNodeCount, expectedLayerNodes)
		}
		C := p.AttentionMaskLength
		shapes := []struct {
			name  string
			shape tensorShape
			dtype string
			dims  []int
		}{
			{"softmax_input", p.SoftmaxInputShape, "float", []int{1, 8, 2, 260, C}},
			{"fused_q", p.FusedMatMulQShape, "float16", []int{1, 8, 2, 260, 128}},
			{"fused_k", p.FusedMatMulKShape, "float16", []int{1, 8, 1, C, 128}},
			{"fused_out", p.FusedMatMulOutputShape, "float16", []int{1, 8, 2, 260, C}},
			{"pv_p", p.PVMatMulPShape, "float16", []int{1, 8, 2, 260, C}},
			{"pv_v", p.PVMatMulVShape, "float16", []int{1, 8, 1, C, 128}},
			{"pv_out", p.PVMatMulOutputShape, "float16", []int{1, 8, 2, 260, 128}},
		}
		for _, sh := range shapes {
			if !hasShape(sh.shape, sh.dtype, sh.dims...) {
				return fmt.Errorf("real profile[%d] %s=%s%v want %s%v", i, sh.name, sh.shape.DType, sh.shape.Shape, sh.dtype, sh.dims)
			}
		}
		if !(p.SoftmaxTotalDurUS > 0 && p.FusedMatMulTotalDurUS > 0 && p.PVMatMulTotalDurUS > 0) {
			return fmt.Errorf("real profile[%d] durations invalid", i)
		}
		if p.AttentionMaskLength%expectedMaskModulus == baselineCapacity%expectedMaskModulus {
			modMasks = append(modMasks, p.AttentionMaskLength)
			if !baseSet[p.AttentionMaskLength] {
				return fmt.Errorf("real mask %d with baseline mod32 missing from toy baseline class %v", p.AttentionMaskLength, baselineClass)
			}
		}
	}
	if !sameInts(modMasks, baselineClass) {
		return fmt.Errorf("real baseline-mod masks=%v want baseline class %v", modMasks, baselineClass)
	}
	return nil
}

func validateAnalysis(a analysis) error {
	if err := containsAll(a.ConfirmedMechanism,
		"only capacity-dependent numerical difference",
		"second attention MatMul (PV",
		"K equals the padded KV capacity C",
		"CUTLASS/Ampere",
		"deterministic fp16 rounding",
		"observed max_abs 0.0009765625",
		"0.0078125",
		"Single-op Softmax",
		"Fixing K=260",
		"K is the pivot",
	); err != nil {
		return fmt.Errorf("confirmed_mechanism: %w", err)
	}
	if strings.Contains(a.ConfirmedMechanism, "1e-5 to 1e-4") {
		return errors.New("confirmed_mechanism contains stale tolerance text")
	}
	if err := containsAll(a.KernelSelectionVsBitEquality,
		"matmul_pairwise_equality",
		"ncu.matmul.launches",
		"not assumed to be one-to-one",
		"K-tail/alignment/path",
	); err != nil {
		return fmt.Errorf("kernel_selection_vs_bit_equality: %w", err)
	}
	wantFindings := []string{
		"Softmax toy:",
		"Attention toy:",
		"PV MatMul toy:",
		"Tail perturbation at C=276:",
		"Degenerate all-ones toy inputs:",
		"Determinism: 8/8 checks passed",
		"Fixed-LDA 2D Gemm(transA=1) toy:",
		"Real 2B fp16 decoder profiles:",
		"ncu capture:",
	}
	findingNeedles := [][]string{
		{"9 capacities", "all_exact=true", "max_abs=0", "not the source"},
		{"9 capacities", "3 exact and 6 non-exact", "max_abs=0.0009765625", "tail_ok=true"},
		{"25 capacities", "532480 output bits", "max_abs=0.0078125", "3 exact and 22 non-exact", "11 "},
		{"532463/532480", "2 unit-zero tail pairs bit-exact", "1 paired unit-tail case non-zero", "3 cases produced non-finite"},
		{"15 capacities", "all_exact=true"},
		{"in-session repeats", "fresh sessions"},
		{"16 capacities", "0.00390625", "all_exact=true"},
		{"260,261,292,355,772", "max_new_tokens [1 2 33 96 513]", "28 layers"},
		{"9 Softmax launches", "25 PV MatMul launches", "4 distinct kernel variants"},
	}
	if len(a.Findings) != len(wantFindings) {
		return fmt.Errorf("findings=%d want %d", len(a.Findings), len(wantFindings))
	}
	for i, f := range a.Findings {
		if !strings.HasPrefix(f, wantFindings[i]) {
			return fmt.Errorf("findings[%d] prefix mismatch", i)
		}
		if err := containsAll(f, findingNeedles[i]...); err != nil {
			return fmt.Errorf("findings[%d]: %w", i, err)
		}
	}
	if len(a.ExcludedHypotheses) != 4 {
		return fmt.Errorf("excluded_hypotheses=%d want 4", len(a.ExcludedHypotheses))
	}
	hypNeedles := [][]string{
		{"Single-op Softmax", "cast-softmax"},
		{"nonzero probability mass"},
		{"CPU GEMM is also capacity-sensitive"},
		{"non-deterministic noise"},
	}
	evNeedles := [][]string{
		{"Softmax toy CUDA all_exact=true", "PV MatMul output (CUDA max_abs=0.0009765625"},
		{"tail_ok=true"},
		{"CPU PV MatMul all_exact=true", "CPU fixed-LDA Gemm all_exact=true"},
		{"8/8 determinism checks passed"},
	}
	for i, h := range a.ExcludedHypotheses {
		if h.Verdict != "refuted" {
			return fmt.Errorf("excluded_hypotheses[%d] verdict=%q want refuted", i, h.Verdict)
		}
		if err := containsAll(h.Hypothesis, hypNeedles[i]...); err != nil {
			return fmt.Errorf("excluded_hypotheses[%d] hypothesis: %w", i, err)
		}
		if err := containsAll(h.Evidence, evNeedles[i]...); err != nil {
			return fmt.Errorf("excluded_hypotheses[%d] evidence: %w", i, err)
		}
	}
	p51 := a.Phase51Link
	if p51.AttentionMaskLengthModulus != expectedMaskModulus || !sameInts(p51.CapacitySweepMaxNewTokens, realModelMaxNew) || !sameInts(p51.ObservedMaskLengths, realMaskLengths) || p51.MatmulSweepCapacityCount != len(matmulCapacities) {
		return errors.New("phase51_link fields mismatch")
	}
	if err := containsAll(p51.Note, "Phase 51", "32-modulus", "292 and 772", "261 and 355", "Phase 55 does not re-run Phase 51"); err != nil {
		return fmt.Errorf("phase51_link note: %w", err)
	}
	if a.Phase52Link.RerunInPhase55 || a.Phase52Link.PriorFirstChunkValue != "6/12" {
		return errors.New("phase52_link fields mismatch")
	}
	if err := containsAll(a.Phase52Link.Note, "Phase 52", "6/12", "does not re-run Phase 52", "no causal re-attribution"); err != nil {
		return fmt.Errorf("phase52_link note: %w", err)
	}
	return nil
}

func validateGates(checks []gateCheck, sum gateSummary, allPassed bool) error {
	if len(checks) != len(expectedGateIDs) {
		return fmt.Errorf("gate_checks=%d want %d", len(checks), len(expectedGateIDs))
	}
	seen := map[string]bool{}
	passed := 0
	for i, c := range checks {
		if c.ID != expectedGateIDs[i] {
			return fmt.Errorf("gate_checks[%d] id=%q want %q", i, c.ID, expectedGateIDs[i])
		}
		if seen[c.ID] {
			return fmt.Errorf("gate check %q duplicated", c.ID)
		}
		seen[c.ID] = true
		if strings.TrimSpace(c.Description) == "" {
			return fmt.Errorf("gate check %q description empty", c.ID)
		}
		if !c.Passed {
			return fmt.Errorf("gate check %q did not pass", c.ID)
		}
		passed++
		wantDetail, ok := expectedGateDetails[c.ID]
		if !ok {
			return fmt.Errorf("gate check %q missing expected detail", c.ID)
		}
		if c.Detail != wantDetail {
			return fmt.Errorf("gate check %q detail=%q want %q", c.ID, c.Detail, wantDetail)
		}
	}
	total := len(checks)
	if sum.Total != total || sum.Passed != passed || sum.Failed != total-passed {
		return fmt.Errorf("gate_summary=%+v want total=%d passed=%d failed=%d", sum, total, passed, total-passed)
	}
	if allPassed != (sum.Failed == 0 && sum.Total > 0) {
		return fmt.Errorf("gate_all_passed=%v inconsistent with summary", allPassed)
	}
	if !allPassed {
		return errors.New("gate_all_passed must be true")
	}
	return nil
}

func validateSourceManifestFile(path, repoRoot string) error {
	raw, err := os.ReadFile(path)
	if err != nil {
		return fmt.Errorf("read source manifest: %w", err)
	}
	if bytes.ContainsRune(raw, '\r') {
		return errors.New("source manifest contains CR byte")
	}
	if len(raw) == 0 || raw[len(raw)-1] != '\n' {
		return errors.New("source manifest must end with LF")
	}
	lines := strings.Split(strings.TrimSuffix(string(raw), "\n"), "\n")
	if len(lines) < 5 {
		return errors.New("source manifest too short")
	}
	wantHeader := []string{
		"# schema " + sourceManifestSchema,
		"# roots " + sourceManifestRoots,
		"# suffixes " + sourceManifestSuffixes,
		"# aggregate_sha256 " + sourceManifestAgg,
		fmt.Sprintf("# files %d lines %d", sourceManifestFiles, sourceManifestLines),
	}
	for i, want := range wantHeader {
		if lines[i] != want {
			return fmt.Errorf("source manifest header[%d]=%q want %q", i, lines[i], want)
		}
	}
	entries := lines[5:]
	if len(entries) != sourceManifestFiles {
		return fmt.Errorf("source manifest entries=%d want %d", len(entries), sourceManifestFiles)
	}
	var prev string
	perFile := make([]string, 0, sourceManifestFiles)
	totalLines := 0
	for i, line := range entries {
		parts := strings.SplitN(line, "  ", 2)
		if len(parts) != 2 || !isSHA256Hex(parts[0]) || parts[1] == "" {
			return fmt.Errorf("source manifest line %d malformed", i+6)
		}
		p := parts[1]
		if prev != "" && p <= prev {
			return fmt.Errorf("source manifest paths not strictly sorted at %q after %q", p, prev)
		}
		prev = p
		if strings.Contains(p, "\\") || strings.HasPrefix(p, "/") || strings.Contains(p, "..") {
			return fmt.Errorf("source manifest path %q not repo-relative POSIX", p)
		}
		if !underSourceRoots(p) {
			return fmt.Errorf("source manifest path %q outside roots", p)
		}
		if !hasSourceSuffix(p) {
			return fmt.Errorf("source manifest path %q has unsupported suffix", p)
		}
		if strings.Contains(p, "cudakernelcheck") {
			return fmt.Errorf("source manifest path %q is self-referential checker", p)
		}
		perFile = append(perFile, parts[0])
		if repoRoot != "" {
			full := filepath.Join(repoRoot, filepath.FromSlash(p))
			data, err := os.ReadFile(full)
			if err != nil {
				return fmt.Errorf("source manifest file %q: %w", p, err)
			}
			sum := sha256.Sum256(data)
			got := hex.EncodeToString(sum[:])
			if got != parts[0] {
				return fmt.Errorf("source manifest hash mismatch for %s got=%s want=%s", p, got, parts[0])
			}
			totalLines += countSourceLines(data)
		}
	}
	agg := sha256.Sum256([]byte(strings.Join(perFile, "\n") + "\n"))
	if hex.EncodeToString(agg[:]) != sourceManifestAgg {
		return fmt.Errorf("source manifest aggregate sha256=%s want %s", hex.EncodeToString(agg[:]), sourceManifestAgg)
	}
	if repoRoot != "" && totalLines != sourceManifestLines {
		return fmt.Errorf("source manifest recomputed lines=%d want %d", totalLines, sourceManifestLines)
	}
	return nil
}

func underSourceRoots(p string) bool {
	for _, root := range strings.Split(sourceManifestRoots, ",") {
		if strings.HasPrefix(p, root+"/") {
			return true
		}
	}
	return false
}

func hasSourceSuffix(p string) bool {
	for _, suffix := range strings.Split(sourceManifestSuffixes, ",") {
		if strings.HasSuffix(p, suffix) {
			return true
		}
	}
	return false
}

func countSourceLines(data []byte) int {
	n := bytes.Count(data, []byte("\n"))
	if len(data) > 0 && data[len(data)-1] != '\n' {
		n++
	}
	return n
}

func isSHA256Hex(s string) bool {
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
