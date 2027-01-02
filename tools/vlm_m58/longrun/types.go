package main

const (
	schema            = "m58-vlm-longrun-100calls-resource-stability-v1"
	reportType        = "vlm_m58_vlm_longrun_resource_stability"
	runnerPrefix      = "vlm58longrun:"
	reportMethod      = "live_go_runtime_windows_x64_cuda12_strict_ep_fp16; 100_sequential_deterministic_requests_per_model_in_isolated_child_process; whole_device_nvidia_smi_memory_polling_100ms_and_windows_psapi_process_memory_handle_sampling_100ms; diagnostic_evidence_only_no_production_change"
	adoptionStatus    = "diagnostic_evidence_only_not_adopted"
	gpuTotalMiBExpect = 12282
	ortVersionExpect  = "1.32.0"
	gpuPollIntervalMS = 100
	procPollInterval  = 100
	callsPerModel     = 100
	temperatureReq    = 0
	processGrowthMax  = 512.0
	processDestroyMax = 128.0
	processHandleMax  = 256
	gpuDestroyMaxMiB  = 512
	latencyP95P50Max  = 3.0
)

const (
	model2BDirDefault   = "models/vlm/wevisone-vl-2b-onnx"
	manifest2BPath      = model2BDirDefault + "/manifest.json"
	manifest2BRelPath   = manifest2BPath
	manifest2BSHA       = "671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188"
	manifest2BBytes     = 19618
	model2BFamily       = "wevisone-vl"
	model2BRevision     = "tencent/WeVisOne-VL-2B@fcf8c8ca7fa481b514005ef591c8b72bed39618a"
	weights2BSHA        = "5a843ab41b29946a712608a8f27e04149c5923d979d93973dac14ca4565f5f9e"
	activeVariant2B     = "fp32"
	variantFP16         = "fp16"
	graphContract3      = "3"
	visionGraph2BSHA    = "dbec54746728c7ccf14aa196dd1d62269e4608575708b9845e08e95b09393e66"
	visionGraph2BBytes  = 932819
	embedGraph2BSHA     = "e92290a63bbbadeb9e6ea5607c3bbf76aa65cb3e940500d5a73e3501959d5bef"
	embedGraph2BBytes   = 757
	decoderGraph2BSHA   = "bfae902a1697816119d5b47e5d264bf8f9dc9be14399159687bfe08e7561fa26"
	decoderGraph2BBytes = 540302
	visionData2BBytes   = 813170688
	embedData2BBytes    = 625377280
	decoderData2BBytes  = 3443949568

	model4BDirDefault   = "models/vlm/qwen3-vl-4b-onnx"
	manifest4BPath      = model4BDirDefault + "/manifest.json"
	manifest4BRelPath   = manifest4BPath
	manifest4BSHA       = "5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782"
	manifest4BBytes     = 14984
	model4BFamily       = "qwen3-vl"
	model4BRevision     = "Qwen/Qwen3-VL-4B-Instruct@ebb281ec70b05090aa6165b016eac8ec08e71b17"
	weights4BSHA        = "0b6fede7f8ae1facb47bac46b1e1e68189aa9a5dacce38a6ce12ddf0966d3209"
	activeVariant4B     = "fp16"
	visionGraph4BSHA    = "e7a53c23316e78c9caea8b9a04b22a320f1fb0d02bf7b78c140d33f3b043073e"
	visionGraph4BBytes  = 936915
	embedGraph4BSHA     = "12f74280efb4e3b55dc1e8416c52fce53ec09cffe312102b4c66c85e4810c7ea"
	embedGraph4BBytes   = 757
	decoderGraph4BSHA   = "fbeaa4a7fa493fea9c58c89c814fa1c07345288b3541726da43864d1905f636e"
	decoderGraph4BBytes = 765660
	visionData4BBytes   = 829947904
	embedData4BBytes    = 777912320
	decoderData4BBytes  = 8044544000
)

const (
	detectFixtureID     = "detect_multi_5obj"
	detectFixturePath   = "tools/vlm_m1/fixtures/images/multi_5obj_480x480.png"
	detectFixtureSHA    = "4178b1726772e1d9821888cefa7e07afe96e8bbe214937917456a9b3c48233b6"
	detectFixtureBytes  = 3409
	detectFixtureWidth  = 480
	detectFixtureHeight = 480
	detectTask          = "detection"
	detectQuery         = "all objects"
	detectMaxNew        = 32
	detectPromptTokens  = 260
	detectImageTokens   = 225
	detectGenTokens     = 31
	detectPrefillChunks = 1
	detectFinishReason  = "stop"
	detectItemCount     = 5
	detectTokenSHA      = "3d470f9c5e8413e0c02bc510e2c49288477f34e3d2f75b144ac33740bda3c57a"
	detectTextSHA       = "8855ae6179fb64afe8d7003f15f287a6d1dd3494582f2be48a55f7a21e2cf49a"

	chatFixtureID     = "small_96x64"
	chatFixturePath   = "tools/vlm_m39/qwen3vl4bprofile/fixtures/small_96x64.png"
	chatFixtureSHA    = "c5d4fa12c6cbdd8d6b005c2d1cce889ff589decfe3979760a34de2c5106beb3e"
	chatFixtureBytes  = 18564
	chatFixtureWidth  = 96
	chatFixtureHeight = 64
	chatTask          = "chat"
	chatUserPrompt    = "What is in this image?"
	chatMaxNew        = 16
	chatPromptTokens  = 86
	chatImageTokens   = 70
	chatGenTokens     = 16
	chatPrefillChunks = 1
	chatFinishReason  = "max_new_tokens"
	chatItemCount     = 0
	chatTokenSHA      = "ce4b05440cb99b05a9a26ecbeaec42c95b9850d4ec183817f46fc619ff3d1193"
)

var expected2BTokens = []int{
	152670, 541, 6171, 152671, 152672, 151740, 151814, 151983, 152068, 11,
	151823, 152173, 152110, 152488, 11, 152065, 151836, 152317, 152080, 11,
	152256, 152190, 152547, 152485, 11, 152387, 151794, 152605, 152067, 152673, 151645,
}

var expected4BTokens = []int{
	1986, 2168, 7952, 311, 387, 264, 3070, 52218, 5383, 97219, 16626, 3881, 438, 3070, 2073, 1978,
}

type manifestVLMCheck struct {
	ModelFamily          string `json:"model_family"`
	ModelRevision        string `json:"model_revision"`
	WeightsSHA256        string `json:"weights_sha256"`
	GraphContractVersion int    `json:"graph_contract_version"`
	Quantization         struct {
		ActiveVariant string `json:"active_variant"`
	} `json:"quantization"`
}

type manifestCheck struct {
	VLM manifestVLMCheck `json:"vlm"`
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
	PageFaultCount  uint64  `json:"page_fault_count"`
	HandleCount     uint32  `json:"handle_count"`
	GPUUsedMiB      int     `json:"gpu_used_mib"`
}

type processPeakRecord struct {
	Samples             int     `json:"samples"`
	PeakWorkingSetBytes uint64  `json:"peak_working_set_bytes"`
	PeakWorkingSetMiB   float64 `json:"peak_working_set_mib"`
	PeakPagefileBytes   uint64  `json:"peak_pagefile_bytes"`
	PeakPagefileMiB     float64 `json:"peak_pagefile_mib"`
	PageFaultCount      uint64  `json:"page_fault_count"`
}

type resourceRecord struct {
	ProcessSampleIntervalMS          int              `json:"process_sample_interval_ms"`
	ProcessSamples                   int              `json:"process_samples"`
	PeakWorkingSetBytes              uint64           `json:"peak_working_set_bytes"`
	PeakWorkingSetMiB                float64          `json:"peak_working_set_mib"`
	PeakPagefileBytes                uint64           `json:"peak_pagefile_bytes"`
	PeakPagefileMiB                  float64          `json:"peak_pagefile_mib"`
	PageFaultCount                   uint64           `json:"page_fault_count"`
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

type childScenarioResult struct {
	ID            string            `json:"id"`
	Success       bool              `json:"success"`
	Error         string            `json:"error"`
	ORTVersion    string            `json:"ort_version"`
	ChildStartMiB int               `json:"child_start_mib"`
	InitMS        float64           `json:"init_ms"`
	LoopWallMS    float64           `json:"loop_wall_ms"`
	DestroyMS     float64           `json:"destroy_ms"`
	DestroyError  string            `json:"destroy_error"`
	Execution     executionRecord   `json:"execution"`
	Calls         []callRecord      `json:"calls"`
	Checkpoints   []snapshotRecord  `json:"checkpoints"`
	AfterLoad     snapshotRecord    `json:"after_load"`
	PostRun       snapshotRecord    `json:"post_run"`
	PostDestroy   snapshotRecord    `json:"post_destroy"`
	ProcessPeak   processPeakRecord `json:"process_peak"`
}

type childWrapper struct {
	Scenario *childScenarioResult `json:"scenario,omitempty"`
	Error    string               `json:"error,omitempty"`
}

type gpuMemorySample struct {
	IdleBeforeMiB  int
	ChildStartMiB  int
	SampledPeakMiB int
	PostExitMiB    int
	Samples        int
	Err            string
}
