// Command vlm58longruncheck is the pure-Go offline gate for the Phase 58
// VLM long-run resource-stability report. It verifies frozen report bytes,
// decodes strictly, recomputes call baselines, latency/resource/GPU derivations
// and all 18 gates without ONNX Runtime, CUDA, Python, or a GPU, and validates
// the source-manifest and optional published-manifest provenance bindings.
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
	checkerPrefix = "vlm58longruncheck:"

	schema         = "m58-vlm-longrun-100calls-resource-stability-v1"
	reportType     = "vlm_m58_vlm_longrun_resource_stability"
	runnerPrefix   = "vlm58longrun:"
	reportMethod   = "live_go_runtime_windows_x64_cuda12_strict_ep_fp16; 100_sequential_deterministic_requests_per_model_in_isolated_child_process; whole_device_nvidia_smi_memory_polling_100ms_and_windows_psapi_process_memory_handle_sampling_100ms; diagnostic_evidence_only_no_production_change"
	adoptionStatus = "diagnostic_evidence_only_not_adopted"
	ortVersion     = "1.32.0"
	gpuTotalMiB    = 12282
	gpuIntervalMS  = 100
	procIntervalMS = 100
	callsPerModel  = 100
	temperatureReq = 0
	processMaxMiB  = 512.0
	destroyMaxMiB  = 128.0
	handleMaxDelta = 256
	gpuDestroyMax  = 512
	p95P50Max      = 3.0

	reportSHA256 = "8bc21514e9f3369ccd90d0e003eef44f6ebb60763337486b580c1bbb89df98d3"
	reportBytes  = 302811

	sourceManifestSchema   = "phase58-vlm-longrun-resource-stability-source-manifest-v1"
	sourceManifestRoots    = "vision/vlm,tools/vlm_m58"
	sourceManifestSuffixes = ".go,.py"
	sourceManifestAgg      = "1d373067b93a2fff2361ce52b2ea9d9134a4c9c7e6edd544615da30df725cec3"
	sourceManifestFiles    = 82
	sourceManifestLines    = 25827
)

const (
	model2BDir      = "models/vlm/wevisone-vl-2b-onnx"
	manifest2BSHA   = "671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188"
	manifest2BBytes = 19618
	family2B        = "wevisone-vl"
	revision2B      = "tencent/WeVisOne-VL-2B@fcf8c8ca7fa481b514005ef591c8b72bed39618a"
	weights2BSHA    = "5a843ab41b29946a712608a8f27e04149c5923d979d93973dac14ca4565f5f9e"
	active2B        = "fp32"
	visionGraph2B   = "dbec54746728c7ccf14aa196dd1d62269e4608575708b9845e08e95b09393e66"
	visionBytes2B   = 932819
	embedGraph2B    = "e92290a63bbbadeb9e6ea5607c3bbf76aa65cb3e940500d5a73e3501959d5bef"
	embedBytes2B    = 757
	decoderGraph2B  = "bfae902a1697816119d5b47e5d264bf8f9dc9be14399159687bfe08e7561fa26"
	decoderBytes2B  = 540302
	visionData2B    = 813170688
	embedData2B     = 625377280
	decoderData2B   = 3443949568

	model4BDir      = "models/vlm/qwen3-vl-4b-onnx"
	manifest4BSHA   = "5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782"
	manifest4BBytes = 14984
	family4B        = "qwen3-vl"
	revision4B      = "Qwen/Qwen3-VL-4B-Instruct@ebb281ec70b05090aa6165b016eac8ec08e71b17"
	weights4BSHA    = "0b6fede7f8ae1facb47bac46b1e1e68189aa9a5dacce38a6ce12ddf0966d3209"
	active4B        = "fp16"
	visionGraph4B   = "e7a53c23316e78c9caea8b9a04b22a320f1fb0d02bf7b78c140d33f3b043073e"
	visionBytes4B   = 936915
	embedGraph4B    = "12f74280efb4e3b55dc1e8416c52fce53ec09cffe312102b4c66c85e4810c7ea"
	embedBytes4B    = 757
	decoderGraph4B  = "fbeaa4a7fa493fea9c58c89c814fa1c07345288b3541726da43864d1905f636e"
	decoderBytes4B  = 765660
	visionData4B    = 829947904
	embedData4B     = 777912320
	decoderData4B   = 8044544000

	variantFP16      = "fp16"
	graphContract    = "3"
	detectFixtureID  = "detect_multi_5obj"
	detectPath       = "tools/vlm_m1/fixtures/images/multi_5obj_480x480.png"
	detectSHA        = "4178b1726772e1d9821888cefa7e07afe96e8bbe214937917456a9b3c48233b6"
	detectBytes      = 3409
	detectW          = 480
	detectH          = 480
	detectTask       = "detection"
	detectQuery      = "all objects"
	detectMaxNew     = 32
	detectPrompt     = 260
	detectImageToks  = 225
	detectGen        = 31
	detectChunks     = 1
	detectFinish     = "stop"
	detectItems      = 5
	detectTokenSHA   = "3d470f9c5e8413e0c02bc510e2c49288477f34e3d2f75b144ac33740bda3c57a"
	detectTextSHA    = "8855ae6179fb64afe8d7003f15f287a6d1dd3494582f2be48a55f7a21e2cf49a"
	chatFixtureID    = "small_96x64"
	chatPath         = "tools/vlm_m39/qwen3vl4bprofile/fixtures/small_96x64.png"
	chatSHA          = "c5d4fa12c6cbdd8d6b005c2d1cce889ff589decfe3979760a34de2c5106beb3e"
	chatBytes        = 18564
	chatW            = 96
	chatH            = 64
	chatTask         = "chat"
	chatUserPrompt   = "What is in this image?"
	chatMaxNew       = 16
	chatPrompt       = 86
	chatImageToks    = 70
	chatGen          = 16
	chatChunks       = 1
	chatFinish       = "max_new_tokens"
	chatItems        = 0
	chatTokenSHA     = "ce4b05440cb99b05a9a26ecbeaec42c95b9850d4ec183817f46fc619ff3d1193"
	gpuSamplerString = "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits"
)

var (
	expected2BTokens = []int{
		152670, 541, 6171, 152671, 152672, 151740, 151814, 151983, 152068, 11,
		151823, 152173, 152110, 152488, 11, 152065, 151836, 152317, 152080, 11,
		152256, 152190, 152547, 152485, 11, 152387, 151794, 152605, 152067, 152673, 151645,
	}
	expected4BTokens = []int{
		1986, 2168, 7952, 311, 387, 264, 3070, 52218, 5383, 97219, 16626, 3881, 438, 3070, 2073, 1978,
	}
	expectedGateIDs = []string{
		"host_and_gpu_probe",
		"artifact_binding_2b",
		"artifact_binding_4b",
		"execution_strict_cuda_2b",
		"execution_strict_cuda_4b",
		"baseline_2b_exact",
		"baseline_4b_exact",
		"gpu_peak_within_device_2b",
		"gpu_peak_within_device_4b",
		"gpu_destroy_releases_2b",
		"gpu_destroy_releases_4b",
		"process_memory_bounded_2b",
		"process_memory_bounded_4b",
		"process_destroy_releases_2b",
		"process_destroy_releases_4b",
		"latency_p95_bounded_2b",
		"latency_p95_bounded_4b",
		"production_code_unchanged",
	}
)

type artifactSpec struct {
	ModelDir               string
	ManifestSHA            string
	ManifestBytes          int
	ModelFamily            string
	ModelRevision          string
	WeightsSHA             string
	PublishedActiveVariant string
	RuntimeVariant         string
	GraphContractVersion   string
	VisionGraphSHA         string
	VisionGraphBytes       int64
	EmbedGraphSHA          string
	EmbedGraphBytes        int64
	DecoderGraphSHA        string
	DecoderGraphBytes      int64
	VisionDataBytes        int64
	EmbedDataBytes         int64
	DecoderDataBytes       int64
}

type fixtureSpec struct {
	ID              string
	Path            string
	SHA             string
	Bytes           int
	Width           int
	Height          int
	Task            string
	Query           string
	SystemPrompt    string
	UserPrompt      string
	MaxNewTokens    int
	Temperature     int
	PromptTokens    int
	ImageTokens     int
	GeneratedTokens int
	PrefillChunks   int
	FinishReason    string
	ItemCount       int
	TokenSHA        string
	TextSHA         string
}

var spec2B = artifactSpec{
	ModelDir: model2BDir, ManifestSHA: manifest2BSHA, ManifestBytes: manifest2BBytes,
	ModelFamily: family2B, ModelRevision: revision2B, WeightsSHA: weights2BSHA,
	PublishedActiveVariant: active2B, RuntimeVariant: variantFP16, GraphContractVersion: graphContract,
	VisionGraphSHA: visionGraph2B, VisionGraphBytes: visionBytes2B,
	EmbedGraphSHA: embedGraph2B, EmbedGraphBytes: embedBytes2B,
	DecoderGraphSHA: decoderGraph2B, DecoderGraphBytes: decoderBytes2B,
	VisionDataBytes: visionData2B, EmbedDataBytes: embedData2B, DecoderDataBytes: decoderData2B,
}

var spec4B = artifactSpec{
	ModelDir: model4BDir, ManifestSHA: manifest4BSHA, ManifestBytes: manifest4BBytes,
	ModelFamily: family4B, ModelRevision: revision4B, WeightsSHA: weights4BSHA,
	PublishedActiveVariant: active4B, RuntimeVariant: variantFP16, GraphContractVersion: graphContract,
	VisionGraphSHA: visionGraph4B, VisionGraphBytes: visionBytes4B,
	EmbedGraphSHA: embedGraph4B, EmbedGraphBytes: embedBytes4B,
	DecoderGraphSHA: decoderGraph4B, DecoderGraphBytes: decoderBytes4B,
	VisionDataBytes: visionData4B, EmbedDataBytes: embedData4B, DecoderDataBytes: decoderData4B,
}

var detectSpec = fixtureSpec{
	ID: detectFixtureID, Path: detectPath, SHA: detectSHA, Bytes: detectBytes, Width: detectW, Height: detectH,
	Task: detectTask, Query: detectQuery, MaxNewTokens: detectMaxNew, Temperature: temperatureReq,
	PromptTokens: detectPrompt, ImageTokens: detectImageToks, GeneratedTokens: detectGen,
	PrefillChunks: detectChunks, FinishReason: detectFinish, ItemCount: detectItems,
	TokenSHA: detectTokenSHA, TextSHA: detectTextSHA,
}

var chatSpec = fixtureSpec{
	ID: chatFixtureID, Path: chatPath, SHA: chatSHA, Bytes: chatBytes, Width: chatW, Height: chatH,
	Task: chatTask, SystemPrompt: "", UserPrompt: chatUserPrompt, MaxNewTokens: chatMaxNew, Temperature: temperatureReq,
	PromptTokens: chatPrompt, ImageTokens: chatImageToks, GeneratedTokens: chatGen,
	PrefillChunks: chatChunks, FinishReason: chatFinish, ItemCount: chatItems,
	TokenSHA: chatTokenSHA, TextSHA: "",
}

type hostRecord struct {
	OS            string `json:"os"`
	Arch          string `json:"arch"`
	GoVersion     string `json:"go_version"`
	NumCPU        int    `json:"num_cpu"`
	GPUName       string `json:"gpu_name"`
	GPUDriver     string `json:"gpu_driver"`
	GPUTotalMiB   int    `json:"gpu_total_mib"`
	NvidiaSMIPath string `json:"nvidia_smi_path"`
	ORTVersion    string `json:"ort_version"`
}

type executionRecord struct {
	Policy               string `json:"policy"`
	Provider             string `json:"provider"`
	ORTReportedVersion   string `json:"ort_reported_version"`
	CUDAInitialized      bool   `json:"cuda_initialized"`
	StrictEP             bool   `json:"strict_ep"`
	VisionProvider       string `json:"vision_provider"`
	EmbedProvider        string `json:"embed_provider"`
	DecoderProvider      string `json:"decoder_provider"`
	MaskProvider         string `json:"mask_provider"`
	MaskDecodeChunkSize  int    `json:"mask_decode_chunk_size"`
	FallbackReason       string `json:"fallback_reason"`
	ModelArtifactID      string `json:"model_artifact_id"`
	GraphContractVersion string `json:"graph_contract_version"`
	Variant              string `json:"variant"`
	ActivationDType      string `json:"activation_dtype"`
}

type artifactRecord struct {
	ModelDir               string `json:"model_dir"`
	ManifestPath           string `json:"manifest_path"`
	ManifestSHA256         string `json:"manifest_sha256"`
	ManifestBytes          int    `json:"manifest_bytes"`
	ModelFamily            string `json:"model_family"`
	ModelRevision          string `json:"model_revision"`
	WeightsSHA256          string `json:"weights_sha256"`
	PublishedActiveVariant string `json:"published_active_variant"`
	RuntimeVariant         string `json:"runtime_variant"`
	GraphContractVersion   string `json:"graph_contract_version"`
	VisionGraphSHA256      string `json:"vision_graph_sha256"`
	VisionGraphBytes       int64  `json:"vision_graph_bytes"`
	EmbedGraphSHA256       string `json:"embed_graph_sha256"`
	EmbedGraphBytes        int64  `json:"embed_graph_bytes"`
	DecoderGraphSHA256     string `json:"decoder_graph_sha256"`
	DecoderGraphBytes      int64  `json:"decoder_graph_bytes"`
	VisionDataBytes        int64  `json:"vision_data_bytes"`
	EmbedDataBytes         int64  `json:"embed_data_bytes"`
	DecoderDataBytes       int64  `json:"decoder_data_bytes"`
}

type fixtureRecord struct {
	ID              string `json:"id"`
	Path            string `json:"path"`
	SHA256          string `json:"sha256"`
	Bytes           int    `json:"bytes"`
	Width           int    `json:"width"`
	Height          int    `json:"height"`
	Task            string `json:"task"`
	Query           string `json:"query"`
	SystemPrompt    string `json:"system_prompt"`
	UserPrompt      string `json:"user_prompt"`
	MaxNewTokens    int    `json:"max_new_tokens"`
	Temperature     int    `json:"temperature"`
	PromptTokens    int    `json:"prompt_tokens"`
	ImageTokens     int    `json:"image_tokens"`
	GeneratedTokens int    `json:"generated_tokens"`
	PrefillChunks   int    `json:"prefill_chunks"`
	FinishReason    string `json:"finish_reason"`
	ItemCount       int    `json:"item_count"`
	TokenIDsSHA256  string `json:"token_ids_sha256"`
	TextSHA256      string `json:"text_sha256"`
}

type probeConfigRecord struct {
	CallsPerModel           int    `json:"calls_per_model"`
	Temperature             int    `json:"temperature"`
	GPUSampleIntervalMS     int    `json:"gpu_sample_interval_ms"`
	ProcessSampleIntervalMS int    `json:"process_sample_interval_ms"`
	CheckpointCalls         []int  `json:"checkpoint_calls"`
	HashVerifyEnabled       bool   `json:"hash_verify_enabled"`
	DetectQuery             string `json:"detect_query"`
	ChatSystemPrompt        string `json:"chat_system_prompt"`
	ChatUserPrompt          string `json:"chat_user_prompt"`
	DetectMaxNewTokens      int    `json:"detect_max_new_tokens"`
	ChatMaxNewTokens        int    `json:"chat_max_new_tokens"`
}

type callRecord struct {
	Index                 int     `json:"index"`
	LatencyMS             float64 `json:"latency_ms"`
	PrefillMS             float64 `json:"prefill_ms"`
	DecodeMS              float64 `json:"decode_ms"`
	DecodeTokensPerSecond float64 `json:"decode_tokens_per_second"`
	PromptTokens          int     `json:"prompt_tokens"`
	ImageTokens           int     `json:"image_tokens"`
	GeneratedTokens       int     `json:"generated_tokens"`
	PrefillChunks         int     `json:"prefill_chunks"`
	FinishReason          string  `json:"finish_reason"`
	ItemCount             int     `json:"item_count"`
	TokenIDs              []int   `json:"token_ids"`
	TokenCount            int     `json:"token_count"`
	TokenIDsSHA256        string  `json:"token_ids_sha256"`
	Text                  string  `json:"text"`
	TextSHA256            string  `json:"text_sha256"`
	ExactBaseline         bool    `json:"exact_baseline"`
	Error                 string  `json:"error"`
}

type latencyRecord struct {
	Count                     int     `json:"count"`
	MinMS                     float64 `json:"min_ms"`
	P50MS                     float64 `json:"p50_ms"`
	P90MS                     float64 `json:"p90_ms"`
	P95MS                     float64 `json:"p95_ms"`
	P99MS                     float64 `json:"p99_ms"`
	MaxMS                     float64 `json:"max_ms"`
	MeanMS                    float64 `json:"mean_ms"`
	TotalMS                   float64 `json:"total_ms"`
	P95OverP50                float64 `json:"p95_over_p50"`
	DecodeTokensPerSecondMean float64 `json:"decode_tokens_per_second_mean"`
}

type snapshotRecord struct {
	CallsCompleted  int     `json:"calls_completed"`
	WorkingSetBytes uint64  `json:"working_set_bytes"`
	WorkingSetMiB   float64 `json:"working_set_mib"`
	PagefileBytes   uint64  `json:"pagefile_bytes"`
	PagefileMiB     float64 `json:"pagefile_mib"`
	PageFaultCount  uint32  `json:"page_fault_count"`
	HandleCount     uint32  `json:"handle_count"`
	GPUUsedMiB      int     `json:"gpu_used_mib"`
}

type resourceRecord struct {
	ProcessSampleIntervalMS          int              `json:"process_sample_interval_ms"`
	ProcessSamples                   int              `json:"process_samples"`
	PeakWorkingSetBytes              uint64           `json:"peak_working_set_bytes"`
	PeakWorkingSetMiB                float64          `json:"peak_working_set_mib"`
	PeakPagefileBytes                uint64           `json:"peak_pagefile_bytes"`
	PeakPagefileMiB                  float64          `json:"peak_pagefile_mib"`
	PageFaultCount                   uint32           `json:"page_fault_count"`
	AfterLoad                        snapshotRecord   `json:"after_load"`
	PostRun                          snapshotRecord   `json:"post_run"`
	PostDestroy                      snapshotRecord   `json:"post_destroy"`
	Checkpoints                      []snapshotRecord `json:"checkpoints"`
	PostRunGrowthWorkingSetMiB       float64          `json:"post_run_growth_working_set_mib"`
	PostRunGrowthPagefileMiB         float64          `json:"post_run_growth_pagefile_mib"`
	PostDestroyResidualWorkingSetMiB float64          `json:"post_destroy_residual_working_set_mib"`
	PostDestroyDeltaWorkingSetMiB    float64          `json:"post_destroy_delta_working_set_mib"`
	PostDestroyResidualPagefileMiB   float64          `json:"post_destroy_residual_pagefile_mib"`
	PostDestroyDeltaPagefileMiB      float64          `json:"post_destroy_delta_pagefile_mib"`
	PostDestroyHandleDelta           int              `json:"post_destroy_handle_delta"`
	CheckpointWorkingSetSpreadMiB    float64          `json:"checkpoint_working_set_spread_mib"`
	CheckpointPagefileSpreadMiB      float64          `json:"checkpoint_pagefile_spread_mib"`
}

type probeGpuRecord struct {
	Sampler        string `json:"sampler"`
	IntervalMS     int    `json:"interval_ms"`
	Samples        int    `json:"samples"`
	SamplerError   string `json:"sampler_error"`
	IdleBeforeMiB  int    `json:"idle_before_mib"`
	ChildStartMiB  int    `json:"child_start_mib"`
	SampledPeakMiB int    `json:"sampled_peak_mib"`
	PeakMiB        int    `json:"peak_mib"`
	PostExitMiB    int    `json:"post_exit_mib"`
}

type scenarioRecord struct {
	ID             string          `json:"id"`
	Task           string          `json:"task"`
	Success        bool            `json:"success"`
	Error          string          `json:"error"`
	ORTVersion     string          `json:"ort_version"`
	ChildStartMiB  int             `json:"child_start_mib"`
	InitMS         float64         `json:"init_ms"`
	LoopWallMS     float64         `json:"loop_wall_ms"`
	DestroyMS      float64         `json:"destroy_ms"`
	DestroyError   string          `json:"destroy_error"`
	CallsCompleted int             `json:"calls_completed"`
	Execution      executionRecord `json:"execution"`
	Calls          []callRecord    `json:"calls"`
	Latency        latencyRecord   `json:"latency"`
	Resource       resourceRecord  `json:"resource"`
	GPU            probeGpuRecord  `json:"gpu"`
}

type gateCheck struct {
	ID     string `json:"id"`
	Passed bool   `json:"passed"`
	Detail string `json:"detail"`
}

type decisionRecord struct {
	AdoptionStatus            string   `json:"adoption_status"`
	ProductionCodeChanged     bool     `json:"production_code_changed"`
	Recommended               bool     `json:"recommended"`
	Adopted                   bool     `json:"adopted"`
	PublishedArtifactModified bool     `json:"published_artifact_modified"`
	Conclusion                string   `json:"conclusion"`
	Limitations               []string `json:"limitations"`
}

type report struct {
	Schema                string     `json:"schema"`
	ReportType            string     `json:"report_type"`
	GeneratedAt           string     `json:"generated_at"`
	RunnerPrefix          string     `json:"runner_prefix"`
	Method                string     `json:"method"`
	ProductionCodeChanged bool       `json:"production_code_changed"`
	AdoptionStatus        string     `json:"adoption_status"`
	Host                  hostRecord `json:"host"`
	Artifacts             struct {
		Wevisone2B artifactRecord `json:"wevisone_2b"`
		Qwen3VL4B  artifactRecord `json:"qwen3_vl_4b"`
	} `json:"artifacts"`
	Fixtures struct {
		Detect fixtureRecord `json:"detect_multi_5obj"`
		Chat   fixtureRecord `json:"small_96x64"`
	} `json:"fixtures"`
	ProbeConfig   probeConfigRecord `json:"probe_config"`
	Scenarios     []scenarioRecord  `json:"scenarios"`
	Decision      decisionRecord    `json:"decision"`
	GateChecks    []gateCheck       `json:"gate_checks"`
	GateTotal     int               `json:"gate_total"`
	GatePassed    int               `json:"gate_passed"`
	GateFailed    int               `json:"gate_failed"`
	GateAllPassed bool              `json:"gate_all_passed"`
}

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

func run(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("vlm58longruncheck", flag.ContinueOnError)
	fs.SetOutput(stderr)
	reportPath := fs.String("report", "", "path to frozen Phase 58 report JSON")
	expectedSHA := fs.String("expected-sha256", reportSHA256, "expected frozen report SHA-256")
	sourcePath := fs.String("source-manifest", "", "path to source manifest")
	repoRoot := fs.String("repo-root", "", "repository root for source manifest verification")
	manifest4B := fs.String("manifest", "", "optional published 4B model manifest for provenance binding")
	manifest2B := fs.String("manifest-2b", "", "optional published 2B model manifest for provenance binding")
	if err := fs.Parse(args); err != nil {
		return 1
	}
	fail := func(err error) int {
		fmt.Fprintf(stderr, "%s %v\n", checkerPrefix, err)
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
	if *manifest4B != "" {
		if err := validateManifestFile(*manifest4B, manifest4BSHA, manifest4BBytes); err != nil {
			return fail(fmt.Errorf("published 4B manifest: %w", err))
		}
	}
	if *manifest2B != "" {
		if err := validateManifestFile(*manifest2B, manifest2BSHA, manifest2BBytes); err != nil {
			return fail(fmt.Errorf("published 2B manifest: %w", err))
		}
	}
	fmt.Fprintf(stdout, "%s OK report=%s sha256=%s source_manifest=%s\n", checkerPrefix, *reportPath, reportSHA256, *sourcePath)
	return 0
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
	got := sha256Hex(raw)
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

func validateManifestFile(path, wantSHA string, wantBytes int) error {
	raw, err := os.ReadFile(path)
	if err != nil {
		return fmt.Errorf("read manifest: %w", err)
	}
	if len(raw) != wantBytes {
		return fmt.Errorf("manifest bytes=%d want %d", len(raw), wantBytes)
	}
	sum := sha256.Sum256(raw)
	if got := hex.EncodeToString(sum[:]); got != wantSHA {
		return fmt.Errorf("manifest sha256=%s want %s", got, wantSHA)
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
		if strings.Contains(p, "longruncheck") {
			return fmt.Errorf("source manifest path %q is self-referential checker", p)
		}
		perFile = append(perFile, parts[0])
		if repoRoot != "" {
			full := filepath.Join(repoRoot, filepath.FromSlash(p))
			data, err := os.ReadFile(full)
			if err != nil {
				return fmt.Errorf("source manifest file %q: %w", p, err)
			}
			got := sha256Hex(data)
			if got != parts[0] {
				return fmt.Errorf("source manifest hash mismatch for %s got=%s want=%s", p, got, parts[0])
			}
			totalLines += countSourceLines(data)
		}
	}
	agg := sha256SumString(strings.Join(perFile, "\n") + "\n")
	if agg != sourceManifestAgg {
		return fmt.Errorf("source manifest aggregate sha256=%s want %s", agg, sourceManifestAgg)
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

func sha256Hex(raw []byte) string {
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:])
}

func sha256SumString(s string) string {
	sum := sha256.Sum256([]byte(s))
	return hex.EncodeToString(sum[:])
}

func round3(v float64) float64 {
	r := math.Round(v*1000) / 1000
	if r == 0 {
		return 0
	}
	return r
}

func round6(v float64) float64 {
	r := math.Round(v*1e6) / 1e6
	if r == 0 {
		return 0
	}
	return r
}

func bytesToMiB(v uint64) float64 {
	return float64(v) / (1024 * 1024)
}

func signedMiBDelta(a, b uint64) float64 {
	return round3((float64(a) - float64(b)) / (1024 * 1024))
}

func near6(a, b float64) bool {
	return math.Abs(a-b) <= 1e-9
}

func finiteNonNeg(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0) && v >= 0
}

func finitePositive(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0) && v > 0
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

func hashTokenIDs(ids []int) string {
	raw, err := json.Marshal(ids)
	if err != nil {
		return ""
	}
	return sha256Hex(raw)
}

func checkTime(s string) error {
	if _, err := time.Parse(time.RFC3339, s); err != nil {
		return fmt.Errorf("generated_at: %w", err)
	}
	return nil
}
