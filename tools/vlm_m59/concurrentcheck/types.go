package main

const (
	schema            = "m59-qwen3vl-4b-concurrency-cancellation-v1"
	reportType        = "vlm_m59_qwen3vl_4b_concurrency_cancellation"
	runnerPrefix      = "vlm59concurrent:"
	reportMethod      = "live_go_runtime_windows_x64_cuda12_strict_ep_fp16; qwen3vl_4b_published_contract_v3_single_engine; multi_fixture_repeat_concurrency_same_engine_and_cancellation_recovery; whole_device_nvidia_smi_memory_polling_100ms; diagnostic_evidence_only_no_production_change"
	adoptionStatus    = "diagnostic_evidence_only_not_adopted"
	gpuTotalMiBExpect = 12282
	ortVersionExpect  = "1.32.0"
	gpuPollIntervalMS = 100
	temperatureReq    = 0
	baselineRepeats   = 2
	longtailCalls     = 10
	sameWorkers       = 4
	mixedWorkers      = 4
	serialMinRatio    = 0.5
	serialMaxRatio    = 3.0
	latencyP95P50Max  = 3.0
	gpuDestroyMaxMiB  = 512
	imageMaxNew       = 16
	textOnlyMaxNew    = 4
	midCancelMaxNew   = 64
	queuedActiveMax   = 64
	midCancelDelayMS  = 300
	queuedDelayMS     = 200
	preCancelMaxMS    = 1000.0
	midCancelMaxMS    = 1500.0
	queuedMinWaitMS   = 300.0
	queuedPromiseMS   = 50.0
)

const (
	model4BDirDefault = "models/vlm/qwen3-vl-4b-onnx"
	manifest4BPath    = model4BDirDefault + "/manifest.json"
	manifest4BSHA     = "5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782"
	manifest4BBytes   = 14984
	model4BFamily     = "qwen3-vl"
	model4BRevision   = "Qwen/Qwen3-VL-4B-Instruct@ebb281ec70b05090aa6165b016eac8ec08e71b17"
	weights4BSHA      = "0b6fede7f8ae1facb47bac46b1e1e68189aa9a5dacce38a6ce12ddf0966d3209"
	activeVariant4B   = "fp16"

	manifest2BSHA       = "671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188"
	manifest2BBytes     = 19618
	model2BFamily       = "wevisone-vl"
	model2BRevision     = "tencent/WeVisOne-VL-2B@fcf8c8ca7fa481b514005ef591c8b72bed39618a"
	weights2BSHA        = "5a843ab41b29946a712608a8f27e04149c5923d979d93973dac14ca4565f5f9e"
	activeVariant2B     = "fp32"
	variantFP16         = "fp16"
	graphContract3      = "3"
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
	systemPrompt    = ""
	imagePrompt     = "What is in this image?"
	textOnlyPrompt  = "Reply with the single word OK."
	gpuSamplerDescr = "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits"

	smallFixtureID     = "small_96x64"
	smallFixturePath   = "tools/vlm_m39/qwen3vl4bprofile/fixtures/small_96x64.png"
	smallFixtureSHA    = "c5d4fa12c6cbdd8d6b005c2d1cce889ff589decfe3979760a34de2c5106beb3e"
	smallFixtureBytes  = 18564
	smallFixtureWidth  = 96
	smallFixtureHeight = 64
	smallTask          = "image_qa"
	smallPromptTokens  = 86
	smallImageTokens   = 70
	smallGenTokens     = 16
	smallPrefillChunks = 1
	smallFinishReason  = "max_new_tokens"
	smallTokenSHA      = "ce4b05440cb99b05a9a26ecbeaec42c95b9850d4ec183817f46fc619ff3d1193"
	smallTextSHA       = "ee83766ca8c03ab537347629317edc8ce2545b9641aab7952727355e88110412"

	squareFixtureID    = "square_384x384"
	squareFixturePath  = "tools/vlm_m1/fixtures/images/square_1to1_1obj.png"
	squareFixtureSHA   = "1eac5098e11f92c90a8f7f6d60ca78968d47b1a2355641844bfc5a908a31a3ff"
	squareFixtureBytes = 1381
	squareWidth        = 384
	squareHeight       = 384

	wideFixtureID    = "wide_640x320"
	wideFixturePath  = "tools/vlm_m1/fixtures/images/wide_2obj_640x320.png"
	wideFixtureSHA   = "d8be0c05fe7d39e1b807618befa7b08ea5f1f79b6fd3bcae71cfe85cc7648747"
	wideFixtureBytes = 2294
	wideWidth        = 640
	wideHeight       = 320

	multiFixtureID    = "multi_480x480"
	multiFixturePath  = "tools/vlm_m1/fixtures/images/multi_5obj_480x480.png"
	multiFixtureSHA   = "4178b1726772e1d9821888cefa7e07afe96e8bbe214937917456a9b3c48233b6"
	multiFixtureBytes = 3409
	multiWidth        = 480
	multiHeight       = 480

	textOnlyFixtureID = "text_only_ok"
	textOnlyTask      = "text_only"
)

var expectedSmallTokens = []int{
	1986, 2168, 7952, 311, 387, 264, 3070, 52218, 5383, 97219, 16626, 3881, 438, 3070, 2073, 1978,
}

// Extra fixture output bindings are filled from the first draft run and frozen
// in the final report. Empty placeholders are rejected by the gates.
var expectedSquareTokens = []int{
	1986, 2168, 4933, 264, 4285, 11, 48204, 1506, 20514, 315, 264, 51424, 1633, 11, 4363, 14064,
}

var expectedWideTokens = []int{
	1986, 2168, 5610, 1378, 4285, 52484, 20816, 389, 264, 14396, 4004, 1447, 12, 362, 3070, 1151,
}

var expectedMultiTokens = []int{
	1986, 2168, 18689, 4236, 12460, 52484, 20816, 27802, 389, 264, 1378, 74635, 291, 4004, 382, 785,
}

var expectedTextOnlyTokens = []int{3925, 151645}

var mixedFixtureIDs = []string{smallFixtureID, wideFixtureID, multiFixtureID, textOnlyFixtureID}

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
	SystemPrompt    string `json:"system_prompt"`
	UserPrompt      string `json:"user_prompt"`
	MaxNewTokens    int    `json:"max_new_tokens"`
	Temperature     int    `json:"temperature"`
	PromptTokens    int    `json:"prompt_tokens"`
	ImageTokens     int    `json:"image_tokens"`
	GeneratedTokens int    `json:"generated_tokens"`
	PrefillChunks   int    `json:"prefill_chunks"`
	FinishReason    string `json:"finish_reason"`
	TokenIDsSHA256  string `json:"token_ids_sha256"`
	TextSHA256      string `json:"text_sha256"`
}

type probeConfigRecord struct {
	BaselineRepeats       int    `json:"baseline_repeats"`
	LongtailCalls         int    `json:"longtail_calls"`
	SameFixtureWorkers    int    `json:"same_fixture_workers"`
	MixedFixtureWorkers   int    `json:"mixed_fixture_workers"`
	GPUSampleIntervalMS   int    `json:"gpu_sample_interval_ms"`
	Temperature           int    `json:"temperature"`
	HashVerifyEnabled     bool   `json:"hash_verify_enabled"`
	SystemPrompt          string `json:"system_prompt"`
	ImagePrompt           string `json:"image_prompt"`
	TextOnlyPrompt        string `json:"text_only_prompt"`
	ImageMaxNewTokens     int    `json:"image_max_new_tokens"`
	TextOnlyMaxNewTokens  int    `json:"text_only_max_new_tokens"`
	MidCancelMaxNewTokens int    `json:"mid_cancel_max_new_tokens"`
	QueuedActiveMaxTokens int    `json:"queued_active_max_new_tokens"`
	MidCancelDelayMS      int    `json:"mid_cancel_delay_ms"`
	QueuedStartDelayMS    int    `json:"queued_start_delay_ms"`
}

type callRecord struct {
	Index                 int     `json:"index"`
	CaseID                string  `json:"case_id"`
	LatencyMS             float64 `json:"latency_ms"`
	PrefillMS             float64 `json:"prefill_ms"`
	DecodeMS              float64 `json:"decode_ms"`
	DecodeTokensPerSecond float64 `json:"decode_tokens_per_second"`
	PromptTokens          int     `json:"prompt_tokens"`
	ImageTokens           int     `json:"image_tokens"`
	GeneratedTokens       int     `json:"generated_tokens"`
	PrefillChunks         int     `json:"prefill_chunks"`
	FinishReason          string  `json:"finish_reason"`
	TokenIDs              []int   `json:"token_ids"`
	TokenCount            int     `json:"token_count"`
	TokenIDsSHA256        string  `json:"token_ids_sha256"`
	Text                  string  `json:"text"`
	TextSHA256            string  `json:"text_sha256"`
	ExactExpected         bool    `json:"exact_expected"`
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

type baselineCaseRecord struct {
	CaseID        string       `json:"case_id"`
	Repeats       []callRecord `json:"repeats"`
	MeanLatencyMS float64      `json:"mean_latency_ms"`
	ExactCount    int          `json:"exact_count"`
	AllExact      bool         `json:"all_exact"`
}

type concurrencyRecord struct {
	Name              string       `json:"name"`
	Mode              string       `json:"mode"`
	Workers           int          `json:"workers"`
	WallMS            float64      `json:"wall_ms"`
	SerialReferenceMS float64      `json:"serial_reference_ms"`
	WallOverSerial    float64      `json:"wall_over_serial"`
	ExactCount        int          `json:"exact_count"`
	AllExact          bool         `json:"all_exact"`
	Calls             []callRecord `json:"calls"`
}

type cancellationRecord struct {
	CutoffMS             int        `json:"cutoff_ms"`
	QueuedStartDelayMS   int        `json:"queued_start_delay_ms"`
	PreCancel            callRecord `json:"pre_cancel"`
	MidDecode            callRecord `json:"mid_decode"`
	QueuedActive         callRecord `json:"queued_active"`
	QueuedCancel         callRecord `json:"queued_cancel"`
	QueuedActiveDoneAtMS float64    `json:"queued_active_done_at_ms"`
	QueuedCancelDoneAtMS float64    `json:"queued_cancel_done_at_ms"`
	Recovery             callRecord `json:"recovery"`
}

type gpuRecord struct {
	Sampler                  string  `json:"sampler"`
	IntervalMS               int     `json:"interval_ms"`
	Samples                  int     `json:"samples"`
	SamplerError             string  `json:"sampler_error"`
	IdleBeforeMiB            int     `json:"idle_before_mib"`
	AfterLoadMiB             int     `json:"after_load_mib"`
	AfterBaselineMatrixMiB   int     `json:"after_baseline_matrix_mib"`
	AfterLongtailMiB         int     `json:"after_longtail_mib"`
	AfterSameConcurrencyMiB  int     `json:"after_same_concurrency_mib"`
	AfterMixedConcurrencyMiB int     `json:"after_mixed_concurrency_mib"`
	AfterCancellationMiB     int     `json:"after_cancellation_mib"`
	PostDestroyMiB           int     `json:"post_destroy_mib"`
	SampledPeakMiB           int     `json:"sampled_peak_mib"`
	PeakMiB                  int     `json:"peak_mib"`
	DestroyMS                float64 `json:"destroy_ms"`
	DestroyError             string  `json:"destroy_error"`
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
	Schema                  string               `json:"schema"`
	ReportType              string               `json:"report_type"`
	GeneratedAt             string               `json:"generated_at"`
	RunnerPrefix            string               `json:"runner_prefix"`
	Method                  string               `json:"method"`
	ProductionCodeChanged   bool                 `json:"production_code_changed"`
	AdoptionStatus          string               `json:"adoption_status"`
	Host                    hostRecord           `json:"host"`
	Artifact                artifactRecord       `json:"artifact"`
	Fixtures                []fixtureRecord      `json:"fixtures"`
	ProbeConfig             probeConfigRecord    `json:"probe_config"`
	Execution               executionRecord      `json:"execution"`
	InitMS                  float64              `json:"init_ms"`
	Warmup                  callRecord           `json:"warmup"`
	BaselineMatrix          []baselineCaseRecord `json:"baseline_matrix"`
	LongtailCalls           []callRecord         `json:"longtail_calls"`
	LongtailLatency         latencyRecord        `json:"longtail_latency"`
	SameFixtureConcurrency  concurrencyRecord    `json:"same_fixture_concurrency"`
	MixedFixtureConcurrency concurrencyRecord    `json:"mixed_fixture_concurrency"`
	Cancellation            cancellationRecord   `json:"cancellation"`
	GPU                     gpuRecord            `json:"gpu"`
	Decision                decisionRecord       `json:"decision"`
	GateChecks              []gateCheck          `json:"gate_checks"`
	GateTotal               int                  `json:"gate_total"`
	GatePassed              int                  `json:"gate_passed"`
	GateFailed              int                  `json:"gate_failed"`
	GateAllPassed           bool                 `json:"gate_all_passed"`
}

func limitations() []string {
	return []string{
		"nvidia-smi samples whole-device memory.used every 100 ms; it is not process-attributed, background desktop usage is included, and sub-100 ms peaks may be missed.",
		"Only whole-device GPU memory is recorded; Windows process working set, pagefile, handles, and native ORT allocation attribution are out of scope for this phase.",
		"Single host/GPU/artifact scope: Windows x64, RTX 4070 Ti 12 GiB, ORT 1.32.0, CUDA 12.9; no cross-platform, multi-GPU, driver, or ORT version coverage.",
		"Deterministic temperature=0 on one published Qwen3-VL-4B fp16 contract-v3 artifact; results are not task-quality, accuracy, or generalization evidence.",
		"Baseline matrix covers four synthetic fixtures and one text-only prompt; images are not real annotated datasets and do not cover OCR, grounding, mask decoder, or segmentation.",
		"Same-engine concurrency is four goroutines sharing one engine; production Generate serializes calls with opMu, so the phase measures serialized correctness and wall-over-serial ratio, not parallel throughput or multi-engine scaling.",
		"Queued cancellation waits for the active request to release opMu before observing the cancelled context; this is documented API behavior, not a non-blocking cancel queue guarantee.",
		"Mid-decode cancellation timing depends on desktop scheduling and model decode speed; the cutoff is wall-clock based and the result records the actually generated token prefix rather than a fixed token boundary.",
		"Graph hash binding verifies manifest SHA/bytes, manifest weights_sha256 field, small .onnx graph SHA-256, and .data file sizes; full .data SHA-256 relies on production engine hash verification (SkipFileHashVerify=false) and manifest-declared hashes.",
		"Latency p95/p50 and serialization bands are simple stability thresholds over a small desktop-host sample, not a production SLA or statistically robust p99 measurement.",
	}
}
