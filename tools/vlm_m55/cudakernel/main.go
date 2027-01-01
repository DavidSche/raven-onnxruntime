// Command cudakernel produces the Phase 55 CUDA kernel internal-mechanism
// verification report for WeVisOne-VL-2B fp16. It combines deterministic toy
// ONNX probes (Softmax, full attention chain, batched PV MatMul, fixed-leading-
// dimension Gemm), Nsight Compute kernel dispatch capture, determinism checks,
// and a real-model profiler shape capture on the published 2B fp16 artifact.
// It is diagnostic evidence only and does not change production code.
package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"time"
)

const (
	schema       = "m55-cuda-kernel-verification-report-v1"
	reportType   = "vlm_m55_cuda_kernel_internal_mechanism"
	runnerPrefix = "cudakernel:"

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
	fixturePathDefault = "tools/vlm_m1/fixtures/images/multi_5obj_480x480.png"
	fixtureSHA256      = "4178b1726772e1d9821888cefa7e07afe96e8bbe214937917456a9b3c48233b6"
	fixtureBytes       = 3409
	goldenPathDefault  = "tools/vlm_m1/fixtures/m1_golden.json"
	goldenSHA256       = "16dd06cf8b35a63db94f93872d6180fb27b95f97d9bca548b81640efdf6af99a"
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
)

var (
	softmaxCapacities   = []int{260, 261, 262, 288, 292, 293, 320, 355, 772}
	attentionCapacities = []int{260, 261, 262, 288, 292, 293, 320, 355, 772}
	matmulCapacities    = []int{260, 261, 262, 263, 264, 265, 268, 272, 276, 280, 284, 288, 292, 293, 296, 300, 304, 308, 320, 355, 772, 776, 780, 784, 788}
	gemmFixedLDACaps    = []int{260, 261, 262, 264, 268, 272, 276, 280, 288, 292, 300, 320, 355, 772, 784, 788}
	realModelMaxNew     = []int{1, 2, 33, 96, 513}
	realMaskLengths     = []int{260, 261, 292, 355, 772}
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

type options struct {
	ortLib   string
	modelDir string
	fixture  string
	golden   string
	toyDir   string
	ncuPath  string
	outPath  string
}

func main() {
	ortLib := flag.String("ort-lib", "", "path to CUDA-enabled onnxruntime.dll")
	modelDir := flag.String("model-2b", realModelDir, "published WeVisOne-VL-2B model dir (contract v3)")
	fixture := flag.String("fixture", fixturePathDefault, "golden fixture image")
	golden := flag.String("golden", goldenPathDefault, "M1 golden JSON")
	toyDir := flag.String("toy-dir", "", "directory containing toy ONNX models from 01_build_toy_models.py")
	ncuPath := flag.String("ncu", "", "path to ncu.bat / ncu executable")
	outPath := flag.String("out", "", "output report JSON path")
	ncuChild := flag.String("ncu-child", "", "internal child mode: softmax or matmul")
	childToyDir := flag.String("child-toy-dir", "", "internal child toy dir")
	childORTLib := flag.String("child-ort-lib", "", "internal child ORT lib")
	flag.Parse()
	fail := func(err error) {
		fmt.Fprintf(os.Stderr, "%s %v\n", runnerPrefix, err)
		os.Exit(1)
	}
	if *ncuChild != "" {
		if err := runNCUChild(*ncuChild, *childToyDir, *childORTLib); err != nil {
			fail(err)
		}
		return
	}
	if *ortLib == "" || *toyDir == "" || *ncuPath == "" || *outPath == "" {
		fail(errors.New("required flags: -ort-lib -toy-dir -ncu -out"))
	}
	opts := options{
		ortLib: *ortLib, modelDir: *modelDir, fixture: *fixture, golden: *golden,
		toyDir: *toyDir, ncuPath: *ncuPath, outPath: *outPath,
	}
	if err := runReport(opts); err != nil {
		fail(err)
	}
}

func verifyToyModels(dir string) ([]toyModelEvidence, error) {
	specs := []struct {
		role, file, sha string
		bytes           int64
	}{
		{"softmax", softmaxToyFile, softmaxToySHA256, softmaxToyBytes},
		{"attention", attentionToyFile, attentionToySHA256, attentionToyBytes},
		{"batched_pv_matmul", matmulToyFile, matmulToySHA256, matmulToyBytes},
		{"fixed_lda_gemm", gemmFixedLDAToyFile, gemmFixedLDAToySHA256, gemmFixedLDAToyBytes},
	}
	out := make([]toyModelEvidence, 0, len(specs))
	for _, s := range specs {
		fh, err := sha256File(filepath.Join(dir, s.file))
		if err != nil {
			return nil, fmt.Errorf("toy model %s: %w", s.file, err)
		}
		verified := fh.SHA256 == s.sha && fh.Bytes == s.bytes
		if !verified {
			return nil, fmt.Errorf("toy model %s sha/bytes=%s/%d want %s/%d", s.file, fh.SHA256, fh.Bytes, s.sha, s.bytes)
		}
		out = append(out, toyModelEvidence{Role: s.role, File: s.file, SHA256: fh.SHA256, Bytes: fh.Bytes, Verified: verified})
	}
	return out, nil
}

func sha256File(path string) (fileHash, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return fileHash{}, err
	}
	sum := sha256.Sum256(raw)
	return fileHash{SHA256: hex.EncodeToString(sum[:]), Bytes: int64(len(raw))}, nil
}

func sha256Bytes(raw []byte) string {
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:])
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

func diffValues(a, b []float32) (maxAbs float64, exactBits int) {
	for i := range a {
		d := mathAbs(float64(a[i] - b[i]))
		if d > maxAbs {
			maxAbs = d
		}
		if mathBits(a[i]) == mathBits(b[i]) {
			exactBits++
		}
	}
	return maxAbs, exactBits
}

func collectHost() (hostInfo, error) {
	h := hostInfo{
		OS: runtime.GOOS, Arch: runtime.GOARCH, LogicalCPUs: runtime.NumCPU(),
		GoVersion: runtime.Version(),
	}
	out, err := exec.Command("nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader").Output()
	if err != nil {
		return h, fmt.Errorf("query nvidia-smi: %w", err)
	}
	line := strings.TrimSpace(strings.Split(strings.TrimSpace(string(out)), "\n")[0])
	parts := strings.Split(line, ",")
	if len(parts) != 3 {
		return h, fmt.Errorf("unexpected nvidia-smi output %q", line)
	}
	h.GPUName = strings.TrimSpace(parts[0])
	mem := strings.TrimSpace(strings.TrimSuffix(strings.TrimSpace(parts[1]), " MiB"))
	h.GPUTotalMemoryMiB, err = strconv.Atoi(mem)
	if err != nil {
		return h, fmt.Errorf("parse GPU memory %q: %w", parts[1], err)
	}
	h.GPUDriverVersion = strings.TrimSpace(parts[2])
	return h, nil
}

func writeReport(path string, rep *report) error {
	rep.GeneratedAt = time.Now().UTC().Format(time.RFC3339)
	raw, err := json.MarshalIndent(rep, "", "  ")
	if err != nil {
		return fmt.Errorf("marshal report: %w", err)
	}
	raw = append(raw, '\n')
	if strings.ContainsRune(string(raw), '\r') {
		return errors.New("report contains CR byte")
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return fmt.Errorf("create report dir: %w", err)
	}
	if err := os.WriteFile(path, raw, 0o644); err != nil {
		return fmt.Errorf("write report: %w", err)
	}
	return nil
}
