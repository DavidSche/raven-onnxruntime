// Package profilereport defines the closed schema, graph-audit contract,
// profile summary builders and validation gates for the frozen Phase 39
// Qwen3-VL-4B FP16 long-context profiler and memory-cliff report.
package profilereport

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"reflect"
	"sort"
	"strings"
	"time"
)

const (
	ReportSchema = "m39-qwen3vl-4b-fp16-profile-report-v1"
	ReportType   = "vlm_m39_qwen3vl_4b_fp16_profiler_and_memory_cliff"
	Method       = "live_go_runtime_windows_x64_rtx4070ti_12gib: independent_subprocess_per_case, ort_run_level_profiler_with_node_shapes_provider_and_allocator_counters, prefill_chunk_done_callback_timing, whole_device_nvidia_smi_memory_polling, in_process_psapi_memory_sampling, windows_typeperf_gpu_adapter_shared_and_dedicated_memory_sampling; one_run_per_case; no_production_default_change"

	ManifestSHA256        = "5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782"
	ManifestBytes         = 14984
	ExpectedManifestVer   = "1.1.0"
	ModelFamily           = "qwen3-vl"
	ModelRevision         = "Qwen/Qwen3-VL-4B-Instruct@ebb281ec70b05090aa6165b016eac8ec08e71b17"
	WeightsSHA256         = "0b6fede7f8ae1facb47bac46b1e1e68189aa9a5dacce38a6ce12ddf0966d3209"
	ExportRecordSHA256    = "d5946abea1d683044f597859c62a414ba1c34c8cac788d423e2d38f20e250263"
	GraphContractVersion  = "3"
	ThresholdVersion      = "m4-fp16-thresholds-v2"
	ORTVersion            = "1.32.0"
	DecoderONNXSHA256     = "fbeaa4a7fa493fea9c58c89c814fa1c07345288b3541726da43864d1905f636e"
	DecoderONNXBytes      = 765660
	DecoderDataSHA256     = "40b4528e8b106332adb14aa0602715e2eabea3991785852a78decee58ba89cf7"
	DecoderDataBytes      = 8044544000
	NumAttentionHeads     = 32
	NumKeyValueHeads      = 8
	NumLayers             = 36
	HeadDim               = 128
	WeightBytes           = 2
	KVBytesPerTokenPerSet = 147456
	KVBufferSets          = 2
	KVBytesPerTokenTotal  = 294912

	FixtureName     = "small_96x64"
	FixtureSeed     = 20261234
	FixtureHeight   = 64
	FixtureWidth    = 96
	FixturePrompt   = "What is in this image?"
	FixtureRawSHA   = "68610c152ba70d29e1dae1e9ac192f191612870d31cbb97e81fa226b35112bbc"
	FixturePNGSHA   = "c5d4fa12c6cbdd8d6b005c2d1cce889ff589decfe3979760a34de2c5106beb3e"
	FrozenInputLen  = 86
	FrozenImageTok  = 70
	FrozenToken0    = 1986
	FrozenToken1    = 2168
	FrozenToken2    = 7952
	FrozenTokensSHA = "6d46d93d937a1c6bc789da3de5f72bb8a2a8d44f47b30ffc408020734946ab0d"

	LongPromptPrefix = "benchmark context token "
	LongPromptSuffix = "What is in this image?"
	LongRepeatStep   = 3
	LongBaseTokens   = 86
	LongMaxNew       = 2
	LongOutputTokens = 2

	RunsPerCase                   = 1
	MemoryIntervalMS              = 100
	ProcessIntervalMS             = 100
	PostCaseSettleMS              = 300
	ProdDefaultChunk              = 1024
	RecoChunkTokens               = 256
	LimitsCount                   = 10
	MaxPromptExpected             = 7586
	ProfileCaseCount              = 4
	CliffCaseCount                = 4
	ChunkCliffFactor              = 3.0
	AttentionShareGate            = 0.05
	SharedSpillMinDelta           = int64(128 * 1024 * 1024)
	MemoryPressurePagefileDelta   = uint64(256 * 1024 * 1024)
	MemoryPressureWorkingSetDelta = uint64(128 * 1024 * 1024)

	GraphAuditSchema = "m39-qwen3vl-4b-decoder-graph-audit-v1"
	GraphAuditSHA256 = "179fce4f3df43b5e5fa78f7e2664b132ed5a62cc18c76e18a937df7eb0552de8"
	GraphAuditBytes  = 3540
	GraphAuditPath   = "tools/vlm_m39/out/graph-audit.json"

	SourceManifestSchema    = "phase39-qwen3vl-4b-source-manifest-v1"
	SourceManifestPath      = "tools/vlm_m39/out/phase39_source_manifest.txt"
	SourceManifestSHA256    = "6d422e21d60dc2e44fcdda6caa0456a6dc7e3449000a7671fff29e48c516419c"
	SourceManifestBytes     = 7075
	SourceManifestFiles     = 72
	SourceManifestLines     = 23314
	SourceManifestAggregate = "148f58e553ef215c64fad17b7847fd3aa7192ed1078821003abb253b7cc2e07a"
	HistoricalM5Aggregate   = "0fc8d5db825a1421d7eab77f2acfecc61c1294e1418153dd6552284746786045"
	HistoricalM6Aggregate   = "ea22c9077c62bdac622b3a1b7df39c298ed40a5108c5ac10a1059394009241f1"

	ExpectedPrefillProfileFiles = 4
	DefaultProfileReportPath    = "tools/vlm_m39/out/profile-report-fp16.json"
	DefaultModelDir             = "models/vlm/qwen3-vl-4b-onnx"
	ChildChunkFlag              = "case-chunk"
	ChildRepeatFlag             = "case-repeat"
	ChildOutFlag                = "case-out"
	ChildProfileDirFlag         = "case-profile-dir"
	ChildFlagSentinel           = -999999
)

var (
	ProfileChunkTokens = []int{256, 512, 1024}
	ProfileRepeat      = 2000
	CliffRepeats       = []int{2200, 2300, 2400, 2450}
	CliffChunk         = 256
	ExpectedTokens     = []int{785, 2168}
	MaxRecordedTopOps  = 12
)

// Plan describes one isolated benchmark case.
type Plan struct {
	Name   string
	Group  string
	Chunk  int
	Repeat int
	Run    int
}

func ProfileCasePlans() []Plan {
	out := make([]Plan, 0, len(ProfileChunkTokens)+1)
	for _, chunk := range ProfileChunkTokens {
		out = append(out, Plan{
			Name:   fmt.Sprintf("profile_chunk_%d_repeat_%d", chunk, ProfileRepeat),
			Group:  "profile",
			Chunk:  chunk,
			Repeat: ProfileRepeat,
			Run:    1,
		})
	}
	out = append(out, Plan{
		Name:   "profile_chunk_256_repeat_2500",
		Group:  "profile",
		Chunk:  RecoChunkTokens,
		Repeat: 2500,
		Run:    1,
	})
	return out
}

func CliffCasePlans() []Plan {
	out := make([]Plan, 0, len(CliffRepeats))
	for _, repeat := range CliffRepeats {
		out = append(out, Plan{
			Name:   fmt.Sprintf("cliff_chunk_256_repeat_%d", repeat),
			Group:  "cliff",
			Chunk:  CliffChunk,
			Repeat: repeat,
			Run:    1,
		})
	}
	return out
}

func AllPlans() []Plan {
	out := append([]Plan(nil), ProfileCasePlans()...)
	return append(out, CliffCasePlans()...)
}

func IsAllowedRepeat(repeat int) bool {
	if repeat == ProfileRepeat || repeat == 2500 {
		return true
	}
	for _, r := range CliffRepeats {
		if repeat == r {
			return true
		}
	}
	return false
}

func ExpectedPromptTokens(repeat int) int { return LongBaseTokens + LongRepeatStep*repeat }

func ExpectedChunks(promptTokens, chunk int) int {
	if chunk <= 0 || promptTokens <= 0 {
		return 0
	}
	return (promptTokens + chunk - 1) / chunk
}

// GraphAudit types mirror tools/vlm_m39/out/graph-audit.json.

type GraphAudit struct {
	Schema                        string                    `json:"schema"`
	DecoderONNX                   GraphAuditDecoder         `json:"decoder_onnx"`
	Graph                         GraphAuditGraph           `json:"graph"`
	TextContract                  GraphAuditText            `json:"text_contract"`
	KVContract                    GraphAuditKV              `json:"kv_contract"`
	FullCapacityAttentionEvidence GraphFullCapacityEvidence `json:"full_capacity_attention_evidence"`
}

type GraphAuditDecoder struct {
	RelativePath       string `json:"relative_path"`
	SHA256             string `json:"sha256"`
	Bytes              int64  `json:"bytes"`
	DataSHA256         string `json:"data_sha256"`
	DataBytes          int64  `json:"data_bytes"`
	ManifestSHA256     string `json:"manifest_sha256"`
	ManifestDataSHA256 string `json:"manifest_data_sha256"`
}

type GraphAuditGraph struct {
	Nodes        int            `json:"nodes"`
	Initializers int            `json:"initializers"`
	Inputs       int            `json:"inputs"`
	Outputs      int            `json:"outputs"`
	OpCounts     map[string]int `json:"op_counts"`
}

type GraphAuditText struct {
	HiddenSize        int `json:"hidden_size"`
	NumLayers         int `json:"num_layers"`
	NumAttentionHeads int `json:"num_attention_heads"`
	NumKeyValueHeads  int `json:"num_key_value_heads"`
	HeadDim           int `json:"head_dim"`
	WeightBytes       int `json:"weight_bytes"`
}

type GraphAuditKV struct {
	PastKeyValueInputs     int    `json:"past_key_value_inputs"`
	PresentKeyValueOutputs int    `json:"present_key_value_outputs"`
	KVBytesPerTokenPerSet  int    `json:"kv_bytes_per_token_per_set"`
	BoundKVBufferSets      int    `json:"bound_kv_buffer_sets"`
	KVBytesPerTokenTotal   int    `json:"kv_bytes_per_token_total"`
	CapacityReserveTokens  int    `json:"capacity_reserve_tokens"`
	CapacityNote           string `json:"capacity_note"`
}

type GraphNodeRef struct {
	Index   int      `json:"index"`
	Op      string   `json:"op"`
	Inputs  []string `json:"inputs"`
	Outputs []string `json:"outputs"`
}

type GraphFullCapacityEvidence struct {
	AttentionMaskInputDims         []any         `json:"attention_mask_input_dims"`
	PastKey0Dims                   []any         `json:"past_key_0_dims"`
	PresentKey0Dims                []any         `json:"present_key_0_dims"`
	ScatterNDPresentKVNodes        int           `json:"scatternd_present_kv_nodes"`
	ScatterNDFirst                 GraphNodeRef  `json:"scatternd_first"`
	QKMatMulNodesReadingPresentKey int           `json:"qk_matmul_nodes_reading_present_key"`
	QKMatMulFirst                  GraphNodeRef  `json:"qk_matmul_first"`
	SoftmaxNodesAfterQKMatMul      int           `json:"softmax_nodes_after_qk_matmul"`
	SoftmaxFirst                   GraphNodeRef  `json:"softmax_first"`
	SoftmaxInputCastFirst          *GraphNodeRef `json:"softmax_input_cast_first"`
	AttentionScoreBytesFormula     string        `json:"attention_score_bytes_formula"`
	ScatterNDFullCapacityCopyNote  string        `json:"scatternd_full_capacity_copy_note"`
}

type GraphAuditBinding struct {
	FileSHA256 string     `json:"file_sha256"`
	FileBytes  int64      `json:"file_bytes"`
	Audit      GraphAudit `json:"audit"`
}

type SourceManifestBinding struct {
	Schema                      string   `json:"schema"`
	File                        string   `json:"file"`
	FileSHA256                  string   `json:"file_sha256"`
	FileBytes                   int64    `json:"file_bytes"`
	Roots                       []string `json:"roots"`
	Files                       int      `json:"files"`
	Lines                       int      `json:"lines"`
	AggregateSHA256             string   `json:"aggregate_sha256"`
	HistoricalM5AggregateSHA256 string   `json:"historical_m5_aggregate_sha256"`
	HistoricalM6AggregateSHA256 string   `json:"historical_m6_aggregate_sha256"`
	Note                        string   `json:"note"`
}

type ModelInfo struct {
	ModelFamily            string `json:"model_family"`
	ModelRevision          string `json:"model_revision"`
	WeightsSHA256          string `json:"weights_sha256"`
	SourceExportRecordSHA  string `json:"source_export_record_sha256"`
	GraphContractVersion   string `json:"graph_contract_version"`
	Variant                string `json:"variant"`
	Precision              string `json:"precision"`
	ThresholdVersion       string `json:"threshold_version"`
	ManifestSHA256         string `json:"manifest_sha256"`
	ManifestBytes          int64  `json:"manifest_bytes"`
	ManifestModelVersion   string `json:"manifest_model_version"`
	ManifestModelDirectory string `json:"manifest_model_directory"`
}

type HostInfo struct {
	OS                string `json:"os"`
	Arch              string `json:"arch"`
	LogicalCPUs       int    `json:"logical_cpus"`
	GoVersion         string `json:"go_version"`
	GPUName           string `json:"gpu_name"`
	GPUTotalMemoryMiB int    `json:"gpu_total_memory_mib"`
	GPUDriverVersion  string `json:"gpu_driver_version"`
}

type FixtureInfo struct {
	Name                   string  `json:"name"`
	Seed                   int     `json:"seed"`
	Height                 int     `json:"height"`
	Width                  int     `json:"width"`
	Prompt                 string  `json:"prompt"`
	ImageRawRGBSHA256      string  `json:"image_raw_rgb_sha256"`
	FixturePNGSHA256       string  `json:"fixture_png_sha256"`
	FrozenInputIDsShape    []int   `json:"frozen_input_ids_shape"`
	FrozenImageGridTHW     [][]int `json:"frozen_image_grid_thw"`
	FrozenPixelValuesShape []int   `json:"frozen_pixel_values_shape"`
	FrozenE2ETokens        []int   `json:"frozen_e2e_tokens"`
}

type RunConfig struct {
	ProfileChunkTokens           []int    `json:"profile_chunk_tokens"`
	ProfileRepeat                int      `json:"profile_repeat"`
	CliffRepeats                 []int    `json:"cliff_repeats"`
	CliffChunkTokens             int      `json:"cliff_chunk_tokens"`
	RunsPerCase                  int      `json:"runs_per_case"`
	MaxNewTokens                 int      `json:"max_new_tokens"`
	MemoryIntervalMS             int      `json:"memory_interval_ms"`
	ProcessSampleIntervalMS      int      `json:"process_sample_interval_ms"`
	AdapterMemoryIntervalSeconds int      `json:"adapter_memory_interval_seconds"`
	PostCaseSettleMS             int      `json:"post_case_settle_ms"`
	LongPromptPrefix             string   `json:"long_prompt_prefix"`
	LongPromptSuffix             string   `json:"long_prompt_suffix"`
	FrozenInputTokens            int      `json:"frozen_input_tokens"`
	FrozenImageTokens            int      `json:"frozen_image_tokens"`
	RepeatTokenStep              int      `json:"repeat_token_step"`
	ProductionDefaultChunkTokens int      `json:"production_default_chunk_tokens"`
	ProductionDefaultChanged     bool     `json:"production_default_changed"`
	ProfileListDecoderFiles      string   `json:"profile_list_decoder_files"`
	ProfileNodeDurationUnit      string   `json:"profile_node_duration_unit"`
	ProfileMemoryFields          []string `json:"profile_memory_fields"`
	GraphAuditFile               string   `json:"graph_audit_file"`
	SourceManifestFile           string   `json:"source_manifest_file"`
}

type ChunkObservation struct {
	Start     int     `json:"start"`
	End       int     `json:"end"`
	ElapsedMS float64 `json:"elapsed_ms"`
}

type ProfileOpSummary struct {
	OpName     string `json:"op_name"`
	Count      int    `json:"count"`
	DurationUS int64  `json:"duration_us"`
}

type ProfileRunSummary struct {
	Index                           int                `json:"index"`
	Kind                            string             `json:"kind"`
	ChunkStart                      int                `json:"chunk_start"`
	ChunkEnd                        int                `json:"chunk_end"`
	ChunkTokens                     int                `json:"chunk_tokens"`
	ChunkObserverMS                 float64            `json:"chunk_observer_ms"`
	SessionDurationUS               int64              `json:"session_duration_us"`
	NodeDurationUS                  int64              `json:"node_duration_us"`
	NodeCount                       int                `json:"node_count"`
	CUDAProviderNodeCount           int                `json:"cuda_provider_node_count"`
	CPUProviderNodeCount            int                `json:"cpu_provider_node_count"`
	CUDAProviderDurationUS          int64              `json:"cuda_provider_duration_us"`
	CPUProviderDurationUS           int64              `json:"cpu_provider_duration_us"`
	AttentionShapeNodeCount         int                `json:"attention_shape_node_count"`
	AttentionShapeDurationUS        int64              `json:"attention_shape_duration_us"`
	AttentionShapeMaxLastDim        int                `json:"attention_shape_max_last_dim"`
	AttentionMaxOutputBytes         int64              `json:"attention_max_output_bytes"`
	AttentionMaxOutputOp            string             `json:"attention_max_output_op"`
	AttentionMaxOutputShape         []int              `json:"attention_max_output_shape"`
	ExpectedAttentionScoreFP32Bytes int64              `json:"expected_attention_score_fp32_bytes"`
	ScatterNDNodeCount              int                `json:"scatternd_node_count"`
	ScatterNDDurationUS             int64              `json:"scatternd_duration_us"`
	ScatterNDOutputBytesSum         int64              `json:"scatternd_output_bytes_sum"`
	TotalOutputBytesSum             int64              `json:"total_output_bytes_sum"`
	MaxArenaHeldBytes               int64              `json:"max_arena_held_bytes"`
	MaxMemInUsePeakBytes            int64              `json:"max_mem_in_use_peak_bytes"`
	MaxMemBytesInUse                int64              `json:"max_mem_bytes_in_use"`
	MaxMemBytesRequestedInUse       int64              `json:"max_mem_bytes_requested_in_use"`
	MaxActivationSizeBytes          int64              `json:"max_activation_size_bytes"`
	Ops                             []ProfileOpSummary `json:"ops"`
	AttentionShapeOps               []ProfileOpSummary `json:"attention_shape_ops"`
}

type ProfileAggregate struct {
	PrefillRunCount                 int                `json:"prefill_run_count"`
	Capacity                        int                `json:"capacity"`
	PrefillNodeDurationUS           int64              `json:"prefill_node_duration_us"`
	PrefillCUDAProviderDurationUS   int64              `json:"prefill_cuda_provider_duration_us"`
	PrefillCPUProviderDurationUS    int64              `json:"prefill_cpu_provider_duration_us"`
	PrefillAttentionShapeNodeCount  int                `json:"prefill_attention_shape_node_count"`
	PrefillAttentionShapeDurationUS int64              `json:"prefill_attention_shape_duration_us"`
	PrefillScatterNDNodeCount       int                `json:"prefill_scatternd_node_count"`
	PrefillScatterNDDurationUS      int64              `json:"prefill_scatternd_duration_us"`
	PrefillScatterNDOutputBytesSum  int64              `json:"prefill_scatternd_output_bytes_sum"`
	PrefillTotalOutputBytesSum      int64              `json:"prefill_total_output_bytes_sum"`
	AttentionShapeDurationShare     float64            `json:"attention_shape_duration_share"`
	ScatterNDDurationShare          float64            `json:"scatternd_duration_share"`
	MaxArenaHeldBytes               int64              `json:"max_arena_held_bytes"`
	MaxMemInUsePeakBytes            int64              `json:"max_mem_in_use_peak_bytes"`
	MaxMemBytesInUse                int64              `json:"max_mem_bytes_in_use"`
	MaxOutputBytes                  int64              `json:"max_output_bytes"`
	MaxActivationSizeBytes          int64              `json:"max_activation_size_bytes"`
	TopOps                          []ProfileOpSummary `json:"top_ops"`
	TopAttentionShapeOps            []ProfileOpSummary `json:"top_attention_shape_ops"`
}

type ProfileSummary struct {
	DecoderProfileFilesTotal int                 `json:"decoder_profile_files_total"`
	PrefillProfileFiles      int                 `json:"prefill_profile_files"`
	DecodeProfileFiles       int                 `json:"decode_profile_files"`
	ProfileFilesDeleted      bool                `json:"profile_files_deleted"`
	Capacity                 int                 `json:"capacity"`
	PrefillRuns              []ProfileRunSummary `json:"prefill_runs"`
	DecodeRuns               []ProfileRunSummary `json:"decode_runs"`
	Aggregate                ProfileAggregate    `json:"aggregate"`
}

type AdapterMemoryStats struct {
	Available                 bool     `json:"available"`
	Error                     string   `json:"error,omitempty"`
	Sampler                   string   `json:"sampler"`
	Counters                  []string `json:"counters"`
	IntervalSeconds           int      `json:"interval_seconds"`
	Samples                   int      `json:"samples"`
	BaselineDedicatedBytes    int64    `json:"baseline_dedicated_bytes"`
	BaselineSharedBytes       int64    `json:"baseline_shared_bytes"`
	FirstSampleDedicatedBytes int64    `json:"first_sample_dedicated_bytes"`
	FirstSampleSharedBytes    int64    `json:"first_sample_shared_bytes"`
	PeakDedicatedBytes        int64    `json:"peak_dedicated_bytes"`
	PeakSharedBytes           int64    `json:"peak_shared_bytes"`
	DedicatedDeltaBytes       int64    `json:"dedicated_delta_bytes"`
	SharedDeltaBytes          int64    `json:"shared_delta_bytes"`
}

type CaseResult struct {
	Name                    string             `json:"name"`
	Group                   string             `json:"group"`
	Run                     int                `json:"run"`
	ChunkTokens             int                `json:"chunk_tokens"`
	Repeat                  int                `json:"repeat"`
	PromptPrefix            string             `json:"prompt_prefix"`
	PromptSuffix            string             `json:"prompt_suffix"`
	MaxNewTokens            int                `json:"max_new_tokens"`
	Provider                string             `json:"provider"`
	StrictEP                bool               `json:"strict_ep"`
	CUDAInitialized         bool               `json:"cuda_initialized"`
	FallbackReason          string             `json:"fallback_reason"`
	ORTReportedVersion      string             `json:"ort_reported_version"`
	GraphContractVersion    string             `json:"graph_contract_version"`
	Variant                 string             `json:"variant"`
	ActivationDType         string             `json:"activation_dtype"`
	HashVerifyEnabled       bool               `json:"hash_verify_enabled"`
	EngineInitSeconds       float64            `json:"engine_init_seconds"`
	PromptTokens            int                `json:"prompt_tokens"`
	ImageTokens             int                `json:"image_tokens"`
	TextPromptTokens        int                `json:"text_prompt_tokens"`
	PrefillChunks           int                `json:"prefill_chunks"`
	GeneratedTokens         int                `json:"generated_tokens"`
	FinishReason            string             `json:"finish_reason"`
	Tokens                  []int              `json:"tokens"`
	TokensSHA256            string             `json:"tokens_sha256"`
	PrefillDurationMS       float64            `json:"prefill_duration_ms"`
	DecodeDurationMS        float64            `json:"decode_duration_ms"`
	WallSeconds             float64            `json:"wall_seconds"`
	PeakWorkingSetBytes     uint64             `json:"peak_working_set_bytes"`
	PeakPagefileBytes       uint64             `json:"peak_pagefile_bytes"`
	PageFaultCount          uint64             `json:"page_fault_count"`
	PeakWorkingSetMiB       float64            `json:"peak_working_set_mib"`
	PeakPagefileMiB         float64            `json:"peak_pagefile_mib"`
	ChunkObserver           []ChunkObservation `json:"chunk_observer"`
	ChunkObserverSumMS      float64            `json:"chunk_observer_sum_ms"`
	Profile                 *ProfileSummary    `json:"profile,omitempty"`
	SampledPeakGPUMemoryMiB int                `json:"sampled_peak_gpu_memory_mib"`
	PostCaseGPUMemoryMiB    int                `json:"post_case_gpu_memory_mib"`
	AdapterMemory           AdapterMemoryStats `json:"adapter_memory"`
	Pass                    bool               `json:"pass"`
}

type GPUMemoryInfo struct {
	IdleBeforeMiB      int      `json:"idle_before_mib"`
	SampleIntervalMS   int      `json:"sample_interval_ms"`
	PostCaseSettleMS   int      `json:"post_case_settle_ms"`
	AdapterSampler     string   `json:"adapter_sampler"`
	AdapterCounters    []string `json:"adapter_counters"`
	AdapterIntervalSec int      `json:"adapter_interval_seconds"`
}

type AnalysisInfo struct {
	ProductionDefaultChunkTokens         int     `json:"production_default_chunk_tokens"`
	ProductionDefaultChanged             bool    `json:"production_default_changed"`
	RecommendedChunkTokensForLongContext int     `json:"recommended_chunk_tokens_for_long_context"`
	RootCauseConfirmed                   bool    `json:"root_cause_confirmed"`
	ComputeRootCauseConfirmed            bool    `json:"compute_root_cause_confirmed"`
	FullCapacityAttentionConfirmed       bool    `json:"full_capacity_attention_confirmed"`
	FullCapacityKVScatterCopyConfirmed   bool    `json:"full_capacity_kv_scatter_copy_confirmed"`
	AttentionDurationShareGate           float64 `json:"attention_duration_share_gate"`
	AttentionDurationShareMin            float64 `json:"attention_duration_share_min"`
	AttentionDurationShareMax            float64 `json:"attention_duration_share_max"`
	MemoryCliffObserved                  bool    `json:"memory_cliff_observed"`
	MemoryCliffFactor                    float64 `json:"memory_cliff_factor"`
	MemoryCliffEdgeRepeat                int     `json:"memory_cliff_edge_repeat"`
	MemoryCliffBaselinePrefillMS         float64 `json:"memory_cliff_baseline_prefill_ms"`
	MemoryCliffSlowPrefillMS             float64 `json:"memory_cliff_slow_prefill_ms"`
	MemoryCliffSlowOverBaseline          float64 `json:"memory_cliff_slow_over_baseline"`
	MemoryPressureCorrelated             bool    `json:"memory_pressure_correlated"`
	SlowGPUPeakFractionOfTotal           float64 `json:"slow_gpu_peak_fraction_of_total"`
	SlowPagefileDeltaMiB                 float64 `json:"slow_pagefile_delta_mib"`
	SlowWorkingSetDeltaMiB               float64 `json:"slow_working_set_delta_mib"`
	SharedAdapterSpillObserved           bool    `json:"shared_adapter_spill_observed"`
	SharedAdapterSlowDeltaBytes          int64   `json:"shared_adapter_slow_delta_bytes"`
	SharedAdapterFastPeakBytes           int64   `json:"shared_adapter_fast_peak_bytes"`
	SharedAdapterSlowPeakBytes           int64   `json:"shared_adapter_slow_peak_bytes"`
	MaxPromptTokensTested                int     `json:"max_prompt_tokens_tested"`
	MaxProfilePromptTokens               int     `json:"max_profile_prompt_tokens"`
	ProfileCases                         int     `json:"profile_cases"`
	CliffCases                           int     `json:"cliff_cases"`
	TokenParityAcrossAllCases            bool    `json:"token_parity_across_all_cases"`
	RootCauseSummary                     string  `json:"root_cause_summary"`
}

type Report struct {
	Schema         string                `json:"schema"`
	ReportType     string                `json:"report_type"`
	GeneratedAt    string                `json:"generated_at"`
	Method         string                `json:"method"`
	Host           HostInfo              `json:"host"`
	Model          ModelInfo             `json:"model"`
	Fixture        FixtureInfo           `json:"fixture"`
	Config         RunConfig             `json:"config"`
	GraphAudit     GraphAuditBinding     `json:"graph_audit"`
	SourceManifest SourceManifestBinding `json:"source_manifest"`
	MemoryGPU      GPUMemoryInfo         `json:"memory_gpu"`
	ProfileCases   []CaseResult          `json:"profile_cases"`
	CliffCases     []CaseResult          `json:"cliff_cases"`
	Analysis       AnalysisInfo          `json:"analysis"`
	Limitations    []string              `json:"limitations"`
	Pass           bool                  `json:"pass"`
}

func DecodeReport(raw []byte) (*Report, error) {
	var rep Report
	if err := decodeStrict(raw, &rep); err != nil {
		return nil, fmt.Errorf("decode report: %w", err)
	}
	return &rep, nil
}

func DecodeGraphAudit(raw []byte) (*GraphAudit, error) {
	var audit GraphAudit
	if err := decodeStrict(raw, &audit); err != nil {
		return nil, fmt.Errorf("decode graph audit: %w", err)
	}
	return &audit, nil
}

func decodeStrict(raw []byte, dst any) error {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(dst); err != nil {
		return err
	}
	var extra any
	if err := dec.Decode(&extra); !errors.Is(err, io.EOF) {
		if err == nil {
			return errors.New("trailing JSON value")
		}
		return fmt.Errorf("trailing data: %w", err)
	}
	return nil
}

func ValidateGraphAudit(a *GraphAudit) error {
	if a == nil {
		return errors.New("nil graph audit")
	}
	if a.Schema != GraphAuditSchema {
		return fmt.Errorf("graph audit schema=%q want %q", a.Schema, GraphAuditSchema)
	}
	d := a.DecoderONNX
	if d.RelativePath != "fp16/decoder.onnx" || d.SHA256 != DecoderONNXSHA256 || d.Bytes != DecoderONNXBytes ||
		d.DataSHA256 != DecoderDataSHA256 || d.DataBytes != DecoderDataBytes ||
		d.ManifestSHA256 != DecoderONNXSHA256 || d.ManifestDataSHA256 != DecoderDataSHA256 {
		return fmt.Errorf("graph audit decoder identity mismatch: %+v", d)
	}
	g := a.Graph
	if g.Nodes != 3787 || g.Initializers != 1856 || g.Inputs != 79 || g.Outputs != 74 {
		return fmt.Errorf("graph audit graph counts mismatch: %+v", g)
	}
	wantOps := map[string]int{
		"Add": 330, "And": 1, "Cast": 514, "Concat": 220, "Cos": 1, "Equal": 1,
		"Expand": 3, "Gather": 295, "Identity": 2, "LessOrEqual": 1, "MatMul": 325,
		"Mul": 690, "Neg": 72, "Not": 1, "Range": 4, "Reciprocal": 145,
		"ReduceMean": 145, "Reshape": 180, "ScatterND": 72, "Shape": 147,
		"Sigmoid": 36, "Sin": 1, "Slice": 149, "Softmax": 36, "Sqrt": 145,
		"Squeeze": 4, "Transpose": 180, "Unsqueeze": 84, "Where": 3,
	}
	if !reflect.DeepEqual(g.OpCounts, wantOps) {
		return errors.New("graph audit op_counts mismatch")
	}
	t := a.TextContract
	if t.HiddenSize != 2560 || t.NumLayers != NumLayers || t.NumAttentionHeads != NumAttentionHeads ||
		t.NumKeyValueHeads != NumKeyValueHeads || t.HeadDim != HeadDim || t.WeightBytes != WeightBytes {
		return fmt.Errorf("graph audit text contract mismatch: %+v", t)
	}
	kv := a.KVContract
	if kv.PastKeyValueInputs != 72 || kv.PresentKeyValueOutputs != 72 ||
		kv.KVBytesPerTokenPerSet != KVBytesPerTokenPerSet || kv.BoundKVBufferSets != KVBufferSets ||
		kv.KVBytesPerTokenTotal != KVBytesPerTokenTotal || kv.CapacityReserveTokens != 1 ||
		!strings.Contains(kv.CapacityNote, "capacity") {
		return fmt.Errorf("graph audit kv contract mismatch: %+v", kv)
	}
	e := a.FullCapacityAttentionEvidence
	if !dimsEqualString(e.AttentionMaskInputDims, []any{"B", "capacity"}) {
		return fmt.Errorf("attention_mask_input_dims=%v", e.AttentionMaskInputDims)
	}
	wantKV := []any{"B", float64(8), "capacity", float64(128)}
	if !reflect.DeepEqual(e.PastKey0Dims, wantKV) || !reflect.DeepEqual(e.PresentKey0Dims, wantKV) {
		return fmt.Errorf("past/present key dims=%v/%v", e.PastKey0Dims, e.PresentKey0Dims)
	}
	if e.ScatterNDPresentKVNodes != 72 || e.ScatterNDFirst.Index != 123 || e.ScatterNDFirst.Op != "ScatterND" ||
		!reflect.DeepEqual(e.ScatterNDFirst.Outputs, []string{"present_key_values.0.key"}) ||
		len(e.ScatterNDFirst.Inputs) != 3 || e.ScatterNDFirst.Inputs[0] != "past_key_values.0.key" {
		return fmt.Errorf("scatternd evidence mismatch: %+v", e.ScatterNDFirst)
	}
	if e.QKMatMulNodesReadingPresentKey != 36 || e.QKMatMulFirst.Index != 132 || e.QKMatMulFirst.Op != "MatMul" ||
		len(e.QKMatMulFirst.Inputs) != 2 {
		return fmt.Errorf("qk matmul evidence mismatch: %+v", e.QKMatMulFirst)
	}
	if e.SoftmaxNodesAfterQKMatMul != 36 || e.SoftmaxFirst.Index != 136 || e.SoftmaxFirst.Op != "Softmax" {
		return fmt.Errorf("softmax evidence mismatch: %+v", e.SoftmaxFirst)
	}
	if e.SoftmaxInputCastFirst == nil || e.SoftmaxInputCastFirst.Index != 135 || e.SoftmaxInputCastFirst.Op != "Cast" {
		return fmt.Errorf("softmax cast evidence mismatch: %+v", e.SoftmaxInputCastFirst)
	}
	if !strings.Contains(e.AttentionScoreBytesFormula, "num_attention_heads * chunk_tokens") ||
		!strings.Contains(e.ScatterNDFullCapacityCopyNote, "full capacity") {
		return errors.New("graph audit explanatory notes missing")
	}
	return nil
}

func dimsEqualString(got []any, want []any) bool { return reflect.DeepEqual(got, want) }

func ProfileFilesExpected(c *CaseResult) bool {
	if c == nil || c.Profile == nil {
		return false
	}
	return c.Profile.DecoderProfileFilesTotal == c.PrefillChunks+1 &&
		c.Profile.PrefillProfileFiles == c.PrefillChunks &&
		c.Profile.DecodeProfileFiles == 1
}

func ExpectedAttentionScoreFP32Bytes(chunkTokens, capacity int) int64 {
	return int64(NumAttentionHeads) * int64(chunkTokens) * int64(capacity) * 4
}

func ExpectedScatterNDOutputBytes(capacity int) int64 {
	return int64(capacity) * int64(NumKeyValueHeads) * int64(HeadDim) * int64(WeightBytes) * int64(NumLayers*2)
}

func buildOpsTop(ops []ProfileOpSummary, limit int) []ProfileOpSummary {
	if len(ops) == 0 {
		return nil
	}
	cp := append([]ProfileOpSummary(nil), ops...)
	sort.Slice(cp, func(i, j int) bool {
		if cp[i].DurationUS != cp[j].DurationUS {
			return cp[i].DurationUS > cp[j].DurationUS
		}
		return cp[i].OpName < cp[j].OpName
	})
	if limit > 0 && len(cp) > limit {
		cp = cp[:limit]
	}
	return cp
}

func AggregateOps(runs []ProfileRunSummary, attentionOnly bool, limit int) []ProfileOpSummary {
	byName := map[string]*ProfileOpSummary{}
	for i := range runs {
		ops := runs[i].Ops
		if attentionOnly {
			ops = runs[i].AttentionShapeOps
		}
		for _, op := range ops {
			cur := byName[op.OpName]
			if cur == nil {
				cur = &ProfileOpSummary{OpName: op.OpName}
				byName[op.OpName] = cur
			}
			cur.Count += op.Count
			cur.DurationUS += op.DurationUS
		}
	}
	out := make([]ProfileOpSummary, 0, len(byName))
	for _, op := range byName {
		out = append(out, *op)
	}
	return buildOpsTop(out, limit)
}

func BuildPrefillAggregate(runs []ProfileRunSummary, capacity int) ProfileAggregate {
	agg := ProfileAggregate{PrefillRunCount: len(runs), Capacity: capacity}
	for i := range runs {
		r := &runs[i]
		agg.PrefillNodeDurationUS += r.NodeDurationUS
		agg.PrefillCUDAProviderDurationUS += r.CUDAProviderDurationUS
		agg.PrefillCPUProviderDurationUS += r.CPUProviderDurationUS
		agg.PrefillAttentionShapeNodeCount += r.AttentionShapeNodeCount
		agg.PrefillAttentionShapeDurationUS += r.AttentionShapeDurationUS
		agg.PrefillScatterNDNodeCount += r.ScatterNDNodeCount
		agg.PrefillScatterNDDurationUS += r.ScatterNDDurationUS
		agg.PrefillScatterNDOutputBytesSum += r.ScatterNDOutputBytesSum
		agg.PrefillTotalOutputBytesSum += r.TotalOutputBytesSum
		if r.MaxArenaHeldBytes > agg.MaxArenaHeldBytes {
			agg.MaxArenaHeldBytes = r.MaxArenaHeldBytes
		}
		if r.MaxMemInUsePeakBytes > agg.MaxMemInUsePeakBytes {
			agg.MaxMemInUsePeakBytes = r.MaxMemInUsePeakBytes
		}
		if r.MaxMemBytesInUse > agg.MaxMemBytesInUse {
			agg.MaxMemBytesInUse = r.MaxMemBytesInUse
		}
		if r.AttentionMaxOutputBytes > agg.MaxOutputBytes {
			agg.MaxOutputBytes = r.AttentionMaxOutputBytes
		}
		if r.MaxActivationSizeBytes > agg.MaxActivationSizeBytes {
			agg.MaxActivationSizeBytes = r.MaxActivationSizeBytes
		}
	}
	if agg.PrefillNodeDurationUS > 0 {
		agg.AttentionShapeDurationShare = round6(float64(agg.PrefillAttentionShapeDurationUS) / float64(agg.PrefillNodeDurationUS))
		agg.ScatterNDDurationShare = round6(float64(agg.PrefillScatterNDDurationUS) / float64(agg.PrefillNodeDurationUS))
	}
	agg.TopOps = AggregateOps(runs, false, MaxRecordedTopOps)
	agg.TopAttentionShapeOps = AggregateOps(runs, true, 8)
	return agg
}

func validateChunkObserver(c *CaseResult) error {
	if len(c.ChunkObserver) != c.PrefillChunks {
		return fmt.Errorf("chunk observer count=%d want prefill chunks %d", len(c.ChunkObserver), c.PrefillChunks)
	}
	var sum float64
	pos := 0
	for i, ch := range c.ChunkObserver {
		if ch.Start != pos || ch.End <= ch.Start || ch.End > c.PromptTokens {
			return fmt.Errorf("chunk observer[%d]=%+v does not continue at %d", i, ch, pos)
		}
		if !(ch.ElapsedMS > 0) {
			return fmt.Errorf("chunk observer[%d] non-positive elapsed=%v", i, ch.ElapsedMS)
		}
		pos = ch.End
		sum += ch.ElapsedMS
	}
	if pos != c.PromptTokens {
		return fmt.Errorf("chunk observer ends at %d want %d", pos, c.PromptTokens)
	}
	if !(c.ChunkObserverSumMS > 0) || round6(sum) != c.ChunkObserverSumMS {
		return fmt.Errorf("chunk observer sum=%v want %v", c.ChunkObserverSumMS, round6(sum))
	}
	if c.ChunkObserverSumMS > c.PrefillDurationMS+1 {
		return fmt.Errorf("chunk observer sum %v exceeds prefill duration %v", c.ChunkObserverSumMS, c.PrefillDurationMS)
	}
	return nil
}

func validateRunSummary(r *ProfileRunSummary, capacity int, kind string, index int, chunkStart, chunkEnd int, observerMS float64, wantTop bool) error {
	if r == nil {
		return errors.New("nil profile run")
	}
	if r.Index != index || r.Kind != kind {
		return fmt.Errorf("profile run index/kind=%d/%q want %d/%q", r.Index, r.Kind, index, kind)
	}
	switch kind {
	case "prefill_chunk":
		if r.ChunkStart != chunkStart || r.ChunkEnd != chunkEnd || r.ChunkTokens != chunkEnd-chunkStart {
			return fmt.Errorf("profile run[%d] chunk bounds mismatch: got %d..%d (%d) want %d..%d", index, r.ChunkStart, r.ChunkEnd, r.ChunkTokens, chunkStart, chunkEnd)
		}
		if !(r.ChunkObserverMS > 0) || round6(r.ChunkObserverMS) != round6(observerMS) {
			return fmt.Errorf("profile run[%d] observer ms=%v want %v", index, r.ChunkObserverMS, observerMS)
		}
	case "decode_step":
		if r.ChunkStart != -1 || r.ChunkEnd != -1 || r.ChunkTokens != 1 || r.ChunkObserverMS != 0 {
			return fmt.Errorf("profile decode run[%d] bounds mismatch: %+v", index, *r)
		}
	default:
		return fmt.Errorf("unknown profile run kind %q", kind)
	}
	if r.SessionDurationUS <= 0 || r.NodeDurationUS <= 0 || r.NodeCount <= 0 ||
		r.CUDAProviderNodeCount <= 0 || r.CPUProviderNodeCount <= 0 ||
		r.CUDAProviderNodeCount+r.CPUProviderNodeCount != r.NodeCount ||
		r.CUDAProviderDurationUS <= 0 || r.CPUProviderDurationUS <= 0 ||
		r.CUDAProviderDurationUS+r.CPUProviderDurationUS != r.NodeDurationUS {
		return fmt.Errorf("profile run[%d] provider/node duration mismatch: nodes=%d cuda=%d cpu=%d dur=%d cuda_dur=%d cpu_dur=%d session=%d",
			index, r.NodeCount, r.CUDAProviderNodeCount, r.CPUProviderNodeCount, r.NodeDurationUS, r.CUDAProviderDurationUS, r.CPUProviderDurationUS, r.SessionDurationUS)
	}
	if r.NodeDurationUS > r.SessionDurationUS {
		return fmt.Errorf("profile run[%d] node duration %d > session %d", index, r.NodeDurationUS, r.SessionDurationUS)
	}
	if r.AttentionShapeNodeCount < 36 || r.AttentionShapeDurationUS <= 0 || r.AttentionShapeMaxLastDim != capacity {
		return fmt.Errorf("profile run[%d] attention shape evidence invalid: nodes=%d dur=%d max_last=%d capacity=%d",
			index, r.AttentionShapeNodeCount, r.AttentionShapeDurationUS, r.AttentionShapeMaxLastDim, capacity)
	}
	wantAttnBytes := ExpectedAttentionScoreFP32Bytes(r.ChunkTokens, capacity)
	if r.ExpectedAttentionScoreFP32Bytes != wantAttnBytes || r.AttentionMaxOutputBytes != wantAttnBytes {
		return fmt.Errorf("profile run[%d] attention score bytes=%d expected=%d field=%d", index, r.AttentionMaxOutputBytes, wantAttnBytes, r.ExpectedAttentionScoreFP32Bytes)
	}
	if r.AttentionMaxOutputOp == "" || len(r.AttentionMaxOutputShape) < 4 {
		return fmt.Errorf("profile run[%d] missing attention max output op/shape", index)
	}
	if r.AttentionMaxOutputShape[len(r.AttentionMaxOutputShape)-1] != capacity ||
		r.AttentionMaxOutputShape[len(r.AttentionMaxOutputShape)-2] != r.ChunkTokens {
		return fmt.Errorf("profile run[%d] attention max output shape=%v capacity=%d chunk=%d", index, r.AttentionMaxOutputShape, capacity, r.ChunkTokens)
	}
	prod := int64(1)
	for _, d := range r.AttentionMaxOutputShape {
		if d <= 0 {
			return fmt.Errorf("profile run[%d] non-positive shape dim in %v", index, r.AttentionMaxOutputShape)
		}
		prod *= int64(d)
	}
	if prod*4 != r.AttentionMaxOutputBytes {
		return fmt.Errorf("profile run[%d] shape product*4=%d != attention bytes=%d", index, prod*4, r.AttentionMaxOutputBytes)
	}
	if r.ScatterNDNodeCount != 72 || r.ScatterNDDurationUS <= 0 {
		return fmt.Errorf("profile run[%d] scatternd evidence invalid count=%d dur=%d", index, r.ScatterNDNodeCount, r.ScatterNDDurationUS)
	}
	wantScatterBytes := ExpectedScatterNDOutputBytes(capacity)
	if r.ScatterNDOutputBytesSum != wantScatterBytes {
		return fmt.Errorf("profile run[%d] scatternd output bytes=%d want %d", index, r.ScatterNDOutputBytesSum, wantScatterBytes)
	}
	if r.TotalOutputBytesSum <= 0 || r.MaxArenaHeldBytes <= 0 || r.MaxMemInUsePeakBytes <= 0 ||
		r.MaxMemBytesInUse <= 0 || r.MaxMemBytesRequestedInUse <= 0 ||
		r.MaxMemInUsePeakBytes < r.MaxMemBytesInUse || r.MaxActivationSizeBytes <= 0 {
		return fmt.Errorf("profile run[%d] allocator/output statistics invalid", index)
	}
	if len(r.Ops) == 0 || len(r.AttentionShapeOps) == 0 {
		return fmt.Errorf("profile run[%d] ops missing", index)
	}
	if wantTop {
		if !opsSorted(r.Ops) || !opsSorted(r.AttentionShapeOps) {
			return fmt.Errorf("profile run[%d] ops not sorted", index)
		}
	}
	return nil
}

func opsSorted(ops []ProfileOpSummary) bool {
	for i := 1; i < len(ops); i++ {
		if ops[i-1].DurationUS < ops[i].DurationUS {
			return false
		}
		if ops[i-1].DurationUS == ops[i].DurationUS && ops[i-1].OpName > ops[i].OpName {
			return false
		}
	}
	for i := range ops {
		if ops[i].OpName == "" || ops[i].Count <= 0 || ops[i].DurationUS < 0 {
			return false
		}
	}
	return true
}

func validateProfileSummary(c *CaseResult) error {
	p := c.Profile
	if p == nil {
		return errors.New("profile summary missing for profile case")
	}
	capacity := c.PromptTokens + 1
	if p.Capacity != capacity || p.DecoderProfileFilesTotal != c.PrefillChunks+1 ||
		p.PrefillProfileFiles != c.PrefillChunks || p.DecodeProfileFiles != 1 || !p.ProfileFilesDeleted {
		return fmt.Errorf("profile summary header mismatch: %+v want capacity=%d prefill_files=%d", *p, capacity, c.PrefillChunks)
	}
	if len(p.PrefillRuns) != c.PrefillChunks || len(p.DecodeRuns) != 1 {
		return fmt.Errorf("profile runs count prefill=%d decode=%d want %d/1", len(p.PrefillRuns), len(p.DecodeRuns), c.PrefillChunks)
	}
	for i := range p.PrefillRuns {
		ch := c.ChunkObserver[i]
		if err := validateRunSummary(&p.PrefillRuns[i], capacity, "prefill_chunk", i, ch.Start, ch.End, ch.ElapsedMS, true); err != nil {
			return err
		}
	}
	if err := validateRunSummary(&p.DecodeRuns[0], capacity, "decode_step", c.PrefillChunks, -1, -1, 0, true); err != nil {
		return err
	}
	wantAgg := BuildPrefillAggregate(p.PrefillRuns, capacity)
	if !reflect.DeepEqual(p.Aggregate, wantAgg) {
		return errors.New("profile aggregate does not match recomputation from prefill runs")
	}
	if p.Aggregate.AttentionShapeDurationShare < 0 || p.Aggregate.AttentionShapeDurationShare > 1 ||
		p.Aggregate.PrefillNodeDurationUS <= 0 || p.Aggregate.PrefillAttentionShapeDurationUS <= 0 ||
		p.Aggregate.PrefillScatterNDOutputBytesSum != int64(c.PrefillChunks)*ExpectedScatterNDOutputBytes(capacity) ||
		len(p.Aggregate.TopOps) == 0 || len(p.Aggregate.TopAttentionShapeOps) == 0 {
		return errors.New("profile aggregate invariants failed")
	}
	return nil
}

func ValidateCaseBasics(c *CaseResult, requireProfile bool) error {
	if c == nil {
		return errors.New("nil case")
	}
	if c.Variant != "fp16" || c.ActivationDType != "float16" || c.GraphContractVersion != GraphContractVersion {
		return fmt.Errorf("variant/dtype/graph=%q/%q/%q unexpected", c.Variant, c.ActivationDType, c.GraphContractVersion)
	}
	if c.ORTReportedVersion != ORTVersion {
		return fmt.Errorf("ort version=%q want %s", c.ORTReportedVersion, ORTVersion)
	}
	if c.Provider != "cuda" || !c.CUDAInitialized || !c.StrictEP || c.FallbackReason != "" {
		return fmt.Errorf("CUDA placement mismatch: %+v", *c)
	}
	if !c.HashVerifyEnabled || !(c.EngineInitSeconds > 0) {
		return fmt.Errorf("invalid init evidence: init_s=%v hash_verify=%v", c.EngineInitSeconds, c.HashVerifyEnabled)
	}
	if !IsAllowedRepeat(c.Repeat) || c.ChunkTokens <= 0 {
		return fmt.Errorf("case repeat=%d chunk=%d invalid", c.Repeat, c.ChunkTokens)
	}
	if c.PromptPrefix != LongPromptPrefix || c.PromptSuffix != LongPromptSuffix || c.MaxNewTokens != LongMaxNew {
		return fmt.Errorf("case prompt identity mismatch: %+v", *c)
	}
	wantPrompt := ExpectedPromptTokens(c.Repeat)
	if c.PromptTokens != wantPrompt || c.ImageTokens != FrozenImageTok || c.TextPromptTokens != wantPrompt-FrozenImageTok {
		return fmt.Errorf("case repeat=%d token counts prompt=%d image=%d text=%d want prompt=%d", c.Repeat, c.PromptTokens, c.ImageTokens, c.TextPromptTokens, wantPrompt)
	}
	wantChunks := ExpectedChunks(c.PromptTokens, c.ChunkTokens)
	if c.PrefillChunks != wantChunks {
		return fmt.Errorf("case repeat=%d chunk=%d prefill_chunks=%d want %d", c.Repeat, c.ChunkTokens, c.PrefillChunks, wantChunks)
	}
	if c.GeneratedTokens != LongOutputTokens || c.FinishReason != "max_new_tokens" || len(c.Tokens) != LongOutputTokens {
		return fmt.Errorf("case repeat=%d output mismatch gen=%d reason=%q tokens=%v", c.Repeat, c.GeneratedTokens, c.FinishReason, c.Tokens)
	}
	if !reflect.DeepEqual(c.Tokens, ExpectedTokens) || c.TokensSHA256 != FrozenTokensSHA || c.TokensSHA256 != TokensSHA(c.Tokens) {
		return fmt.Errorf("case repeat=%d tokens=%v sha=%s do not match frozen %v/%s", c.Repeat, c.Tokens, c.TokensSHA256, ExpectedTokens, FrozenTokensSHA)
	}
	if !(c.PrefillDurationMS > 0) || !(c.DecodeDurationMS > 0) || !(c.WallSeconds > 0) {
		return fmt.Errorf("case repeat=%d has non-positive timing", c.Repeat)
	}
	if c.PeakWorkingSetBytes == 0 || c.PeakPagefileBytes == 0 || c.PageFaultCount == 0 ||
		c.PeakWorkingSetMiB <= 0 || c.PeakPagefileMiB <= 0 ||
		round3(float64(c.PeakWorkingSetBytes)/(1024*1024)) != round3(c.PeakWorkingSetMiB) ||
		round3(float64(c.PeakPagefileBytes)/(1024*1024)) != round3(c.PeakPagefileMiB) {
		return fmt.Errorf("case repeat=%d invalid process memory samples ws=%d/%v pagefile=%d/%v faults=%d",
			c.Repeat, c.PeakWorkingSetBytes, c.PeakWorkingSetMiB, c.PeakPagefileBytes, c.PeakPagefileMiB, c.PageFaultCount)
	}
	if err := validateChunkObserver(c); err != nil {
		return err
	}
	if requireProfile {
		if err := validateProfileSummary(c); err != nil {
			return err
		}
	} else if c.Profile != nil {
		return errors.New("non-profile case unexpectedly contains profile data")
	}
	return nil
}

func ValidateAdapterMemory(a *AdapterMemoryStats) error {
	if a == nil {
		return errors.New("nil adapter memory stats")
	}
	if !a.Available {
		return fmt.Errorf("GPU adapter memory sampler unavailable: %s", a.Error)
	}
	if a.Error != "" || a.Sampler == "" || len(a.Counters) == 0 || a.IntervalSeconds <= 0 || a.Samples <= 0 {
		return fmt.Errorf("adapter memory sampler metadata invalid: %+v", *a)
	}
	if a.BaselineDedicatedBytes <= 0 || a.BaselineSharedBytes <= 0 ||
		a.PeakDedicatedBytes < a.BaselineDedicatedBytes || a.PeakSharedBytes < a.BaselineSharedBytes ||
		a.FirstSampleDedicatedBytes < a.BaselineDedicatedBytes || a.FirstSampleSharedBytes < a.BaselineSharedBytes ||
		a.PeakDedicatedBytes < a.FirstSampleDedicatedBytes || a.PeakSharedBytes < a.FirstSampleSharedBytes ||
		a.DedicatedDeltaBytes != a.PeakDedicatedBytes-a.BaselineDedicatedBytes ||
		a.SharedDeltaBytes != a.PeakSharedBytes-a.BaselineSharedBytes {
		return fmt.Errorf("adapter memory sampler envelope invalid: %+v", *a)
	}
	return nil
}

func ValidateCaseComplete(c *CaseResult, plan Plan, gpuTotalMiB, idleBefore int, requireProfile bool) error {
	if c == nil {
		return errors.New("nil case")
	}
	if c.Name != plan.Name || c.Group != plan.Group || c.Run != plan.Run ||
		c.ChunkTokens != plan.Chunk || c.Repeat != plan.Repeat {
		return fmt.Errorf("case identity mismatch: got %s/%s run%d %d/%d want %+v", c.Name, c.Group, c.Run, c.ChunkTokens, c.Repeat, plan)
	}
	if err := ValidateCaseBasics(c, requireProfile); err != nil {
		return err
	}
	if c.SampledPeakGPUMemoryMiB <= 0 || c.PostCaseGPUMemoryMiB <= 0 ||
		c.SampledPeakGPUMemoryMiB > gpuTotalMiB || c.PostCaseGPUMemoryMiB >= c.SampledPeakGPUMemoryMiB ||
		c.SampledPeakGPUMemoryMiB < idleBefore {
		return fmt.Errorf("case repeat=%d invalid GPU memory envelope idle=%d peak=%d post=%d total=%d",
			c.Repeat, idleBefore, c.SampledPeakGPUMemoryMiB, c.PostCaseGPUMemoryMiB, gpuTotalMiB)
	}
	if err := ValidateAdapterMemory(&c.AdapterMemory); err != nil {
		return fmt.Errorf("case %s adapter memory: %w", c.Name, err)
	}
	if !c.Pass {
		return fmt.Errorf("case %s pass=false", c.Name)
	}
	return nil
}

func findCase(cases []CaseResult, chunk, repeat int) *CaseResult {
	for i := range cases {
		if cases[i].ChunkTokens == chunk && cases[i].Repeat == repeat {
			return &cases[i]
		}
	}
	return nil
}

func ComputeAnalysis(profileCases, cliffCases []CaseResult, gpuTotalMiB int) AnalysisInfo {
	a := AnalysisInfo{
		ProductionDefaultChunkTokens:         ProdDefaultChunk,
		ProductionDefaultChanged:             false,
		RecommendedChunkTokensForLongContext: RecoChunkTokens,
		AttentionDurationShareGate:           AttentionShareGate,
		MemoryCliffFactor:                    ChunkCliffFactor,
		ProfileCases:                         len(profileCases),
		CliffCases:                           len(cliffCases),
	}
	attentionOK := len(profileCases) == ProfileCaseCount
	kvCopyOK := len(profileCases) == ProfileCaseCount && len(cliffCases) == CliffCaseCount
	firstShare := -1.0
	for i := range profileCases {
		c := &profileCases[i]
		if c.Profile == nil || !ProfileFilesExpected(c) {
			attentionOK = false
			kvCopyOK = false
			continue
		}
		capacity := c.PromptTokens + 1
		agg := c.Profile.Aggregate
		if agg.AttentionShapeDurationShare < AttentionShareGate {
			attentionOK = false
		}
		if firstShare < 0 || agg.AttentionShapeDurationShare < firstShare {
			firstShare = agg.AttentionShapeDurationShare
		}
		if agg.AttentionShapeDurationShare > a.AttentionDurationShareMax {
			a.AttentionDurationShareMax = agg.AttentionShapeDurationShare
		}
		for j := range c.Profile.PrefillRuns {
			r := &c.Profile.PrefillRuns[j]
			wantAttn := ExpectedAttentionScoreFP32Bytes(r.ChunkTokens, capacity)
			if r.AttentionShapeMaxLastDim != capacity || r.AttentionMaxOutputBytes != wantAttn ||
				r.AttentionShapeNodeCount < 36 {
				attentionOK = false
			}
			if r.ScatterNDNodeCount != 72 || r.ScatterNDOutputBytesSum != ExpectedScatterNDOutputBytes(capacity) {
				kvCopyOK = false
			}
		}
		if c.PromptTokens > a.MaxProfilePromptTokens {
			a.MaxProfilePromptTokens = c.PromptTokens
		}
	}
	if firstShare >= 0 {
		a.AttentionDurationShareMin = round6(firstShare)
	}
	a.AttentionDurationShareMax = round6(a.AttentionDurationShareMax)
	a.FullCapacityAttentionConfirmed = attentionOK
	a.FullCapacityKVScatterCopyConfirmed = kvCopyOK
	a.ComputeRootCauseConfirmed = attentionOK && kvCopyOK

	// Union chunk-256 cases sorted by repeat: profile repeat 2000/2500 plus cliff points.
	chunk256 := make([]CaseResult, 0, len(profileCases)+len(cliffCases))
	for i := range profileCases {
		if profileCases[i].ChunkTokens == RecoChunkTokens {
			chunk256 = append(chunk256, profileCases[i])
		}
	}
	for i := range cliffCases {
		if cliffCases[i].ChunkTokens == CliffChunk {
			chunk256 = append(chunk256, cliffCases[i])
		}
	}
	sort.Slice(chunk256, func(i, j int) bool { return chunk256[i].Repeat < chunk256[j].Repeat })
	baseline := findCase(chunk256, RecoChunkTokens, ProfileRepeat)
	slow := findCase(chunk256, RecoChunkTokens, 2500)
	if baseline != nil && slow != nil && baseline.PrefillDurationMS > 0 {
		a.MemoryCliffBaselinePrefillMS = baseline.PrefillDurationMS
		a.MemoryCliffSlowPrefillMS = slow.PrefillDurationMS
		a.MemoryCliffSlowOverBaseline = round6(slow.PrefillDurationMS / baseline.PrefillDurationMS)
		for i := range chunk256 {
			c := &chunk256[i]
			if c.Repeat == ProfileRepeat {
				continue
			}
			if c.PrefillDurationMS > ChunkCliffFactor*baseline.PrefillDurationMS {
				a.MemoryCliffEdgeRepeat = c.Repeat
				break
			}
		}
		if a.MemoryCliffSlowOverBaseline > ChunkCliffFactor {
			a.MemoryCliffObserved = true
		}
		if gpuTotalMiB > 0 {
			a.SlowGPUPeakFractionOfTotal = round6(float64(slow.SampledPeakGPUMemoryMiB) / float64(gpuTotalMiB))
		}
		if slow.PeakPagefileBytes > baseline.PeakPagefileBytes {
			a.SlowPagefileDeltaMiB = round3(float64(slow.PeakPagefileBytes-baseline.PeakPagefileBytes) / (1024 * 1024))
		}
		if slow.PeakWorkingSetBytes > baseline.PeakWorkingSetBytes {
			a.SlowWorkingSetDeltaMiB = round3(float64(slow.PeakWorkingSetBytes-baseline.PeakWorkingSetBytes) / (1024 * 1024))
		}
		if slow.SampledPeakGPUMemoryMiB >= int(0.90*float64(gpuTotalMiB)) &&
			slow.PeakPagefileBytes >= baseline.PeakPagefileBytes+MemoryPressurePagefileDelta &&
			slow.PeakWorkingSetBytes >= baseline.PeakWorkingSetBytes+MemoryPressureWorkingSetDelta {
			a.MemoryPressureCorrelated = true
		}
		if slow.AdapterMemory.Available && baseline.AdapterMemory.Available {
			a.SharedAdapterFastPeakBytes = baseline.AdapterMemory.PeakSharedBytes
			a.SharedAdapterSlowPeakBytes = slow.AdapterMemory.PeakSharedBytes
			a.SharedAdapterSlowDeltaBytes = slow.AdapterMemory.PeakSharedBytes - slow.AdapterMemory.BaselineSharedBytes
			if a.SharedAdapterSlowDeltaBytes >= SharedSpillMinDelta &&
				slow.AdapterMemory.PeakSharedBytes > baseline.AdapterMemory.PeakSharedBytes {
				a.SharedAdapterSpillObserved = true
			}
		}
	}
	a.RootCauseConfirmed = a.ComputeRootCauseConfirmed && a.FullCapacityAttentionConfirmed &&
		a.FullCapacityKVScatterCopyConfirmed && a.MemoryCliffObserved && a.MemoryPressureCorrelated
	parity := true
	for _, list := range [][]CaseResult{profileCases, cliffCases} {
		for i := range list {
			c := &list[i]
			if !reflect.DeepEqual(c.Tokens, ExpectedTokens) || c.TokensSHA256 != FrozenTokensSHA {
				parity = false
			}
			if c.PromptTokens > a.MaxPromptTokensTested {
				a.MaxPromptTokensTested = c.PromptTokens
			}
		}
	}
	a.TokenParityAcrossAllCases = parity
	if slow != nil && baseline != nil {
		a.RootCauseSummary = fmt.Sprintf(
			"Graph audit and per-run profile shapes prove every prefill decoder run computes full-capacity attention scores: the largest attention-shaped output is %d bytes = 32 heads * chunk_tokens * capacity * 4 (float32), with capacity=prompt_tokens+1; 72 ScatterND nodes copy full-capacity past_key_values.* into present_key_values.* on every chunk (aggregate %d bytes of KV outputs per prefill chunk at capacity %d). Attention-shaped operators account for %.4f-%.4f of decoder node duration across the %d profiled cases. At chunk 256, prefill rises from %.3f ms at repeat 2000 (%d prompt tokens) to %.3f ms at repeat 2500 (%d prompt tokens), %.3fx; the first measured chunk-256 point above %.1fx baseline is repeat %d. The slow case reaches %.3f of device memory, with delta pagefile %.3f MiB and working-set %.3f MiB over baseline; adapter shared-memory spill observed=%v (slow peak shared %d bytes vs fast %d bytes).",
			ExpectedAttentionScoreFP32Bytes(slow.ChunkTokens, slow.PromptTokens+1),
			ExpectedScatterNDOutputBytes(slow.PromptTokens+1),
			slow.PromptTokens+1,
			a.AttentionDurationShareMin, a.AttentionDurationShareMax, len(profileCases),
			baseline.PrefillDurationMS, baseline.PromptTokens,
			slow.PrefillDurationMS, slow.PromptTokens,
			a.MemoryCliffSlowOverBaseline,
			ChunkCliffFactor, a.MemoryCliffEdgeRepeat,
			a.SlowGPUPeakFractionOfTotal, a.SlowPagefileDeltaMiB, a.SlowWorkingSetDeltaMiB,
			a.SharedAdapterSpillObserved, a.SharedAdapterSlowPeakBytes, a.SharedAdapterFastPeakBytes,
		)
	} else {
		a.RootCauseSummary = "insufficient chunk-256 baseline/slow cases to compute root-cause summary"
	}
	return a
}

func ValidateReport(rep *Report) error {
	if rep == nil {
		return errors.New("nil report")
	}
	if rep.Schema != ReportSchema || rep.ReportType != ReportType || rep.Method != Method || rep.GeneratedAt == "" {
		return fmt.Errorf("report header mismatch: schema=%q type=%q method=%q generated=%q", rep.Schema, rep.ReportType, rep.Method, rep.GeneratedAt)
	}
	if _, err := time.Parse(time.RFC3339, rep.GeneratedAt); err != nil {
		return fmt.Errorf("invalid generated_at %q: %w", rep.GeneratedAt, err)
	}
	h := rep.Host
	if h.OS != "windows" || h.Arch != "amd64" || h.LogicalCPUs <= 0 || h.GoVersion == "" ||
		h.GPUName != "NVIDIA GeForce RTX 4070 Ti" || h.GPUTotalMemoryMiB != 12282 || h.GPUDriverVersion == "" {
		return fmt.Errorf("host identity mismatch: %+v", h)
	}
	m := rep.Model
	if m.ModelFamily != ModelFamily || m.ModelRevision != ModelRevision || m.WeightsSHA256 != WeightsSHA256 ||
		m.SourceExportRecordSHA != ExportRecordSHA256 || m.GraphContractVersion != GraphContractVersion ||
		m.Variant != "fp16" || m.Precision != "fp16" || m.ThresholdVersion != ThresholdVersion ||
		m.ManifestSHA256 != ManifestSHA256 || m.ManifestBytes != ManifestBytes ||
		m.ManifestModelVersion != ExpectedManifestVer || m.ManifestModelDirectory == "" {
		return fmt.Errorf("model identity mismatch: %+v", m)
	}
	f := rep.Fixture
	if f.Name != FixtureName || f.Seed != FixtureSeed || f.Height != FixtureHeight || f.Width != FixtureWidth ||
		f.Prompt != FixturePrompt || f.ImageRawRGBSHA256 != FixtureRawSHA || f.FixturePNGSHA256 != FixturePNGSHA ||
		!reflect.DeepEqual(f.FrozenInputIDsShape, []int{1, FrozenInputLen}) ||
		!reflect.DeepEqual(f.FrozenImageGridTHW, [][]int{{1, 14, 20}}) ||
		!reflect.DeepEqual(f.FrozenPixelValuesShape, []int{280, 1536}) ||
		!reflect.DeepEqual(f.FrozenE2ETokens, []int{FrozenToken0, FrozenToken1, FrozenToken2}) {
		return fmt.Errorf("fixture identity mismatch: %+v", f)
	}
	cfg := rep.Config
	if !reflect.DeepEqual(cfg.ProfileChunkTokens, ProfileChunkTokens) || cfg.ProfileRepeat != ProfileRepeat ||
		!reflect.DeepEqual(cfg.CliffRepeats, CliffRepeats) || cfg.CliffChunkTokens != CliffChunk ||
		cfg.RunsPerCase != RunsPerCase || cfg.MaxNewTokens != LongMaxNew ||
		cfg.MemoryIntervalMS != MemoryIntervalMS || cfg.ProcessSampleIntervalMS != ProcessIntervalMS ||
		cfg.AdapterMemoryIntervalSeconds != 1 || cfg.PostCaseSettleMS != PostCaseSettleMS ||
		cfg.LongPromptPrefix != LongPromptPrefix || cfg.LongPromptSuffix != LongPromptSuffix ||
		cfg.FrozenInputTokens != FrozenInputLen || cfg.FrozenImageTokens != FrozenImageTok ||
		cfg.RepeatTokenStep != LongRepeatStep || cfg.ProductionDefaultChunkTokens != ProdDefaultChunk ||
		cfg.ProductionDefaultChanged || cfg.ProfileListDecoderFiles == "" || cfg.ProfileNodeDurationUnit != "microseconds" ||
		len(cfg.ProfileMemoryFields) == 0 || cfg.GraphAuditFile != GraphAuditPath || cfg.SourceManifestFile != SourceManifestPath {
		return fmt.Errorf("run config mismatch: %+v", cfg)
	}
	if err := validateGraphAuditBinding(&rep.GraphAudit); err != nil {
		return err
	}
	if err := validateSourceManifestBinding(&rep.SourceManifest); err != nil {
		return err
	}
	if rep.MemoryGPU.IdleBeforeMiB <= 0 || rep.MemoryGPU.SampleIntervalMS != MemoryIntervalMS ||
		rep.MemoryGPU.PostCaseSettleMS != PostCaseSettleMS || rep.MemoryGPU.AdapterSampler == "" ||
		len(rep.MemoryGPU.AdapterCounters) == 0 || rep.MemoryGPU.AdapterIntervalSec != 1 {
		return fmt.Errorf("memory_gpu config mismatch: %+v", rep.MemoryGPU)
	}
	profilePlans := ProfileCasePlans()
	if len(rep.ProfileCases) != len(profilePlans) {
		return fmt.Errorf("profile cases=%d want %d", len(rep.ProfileCases), len(profilePlans))
	}
	for i := range profilePlans {
		if err := ValidateCaseComplete(&rep.ProfileCases[i], profilePlans[i], h.GPUTotalMemoryMiB, rep.MemoryGPU.IdleBeforeMiB, true); err != nil {
			return fmt.Errorf("profile case %d: %w", i, err)
		}
	}
	cliffPlans := CliffCasePlans()
	if len(rep.CliffCases) != len(cliffPlans) {
		return fmt.Errorf("cliff cases=%d want %d", len(rep.CliffCases), len(cliffPlans))
	}
	for i := range cliffPlans {
		if err := ValidateCaseComplete(&rep.CliffCases[i], cliffPlans[i], h.GPUTotalMemoryMiB, rep.MemoryGPU.IdleBeforeMiB, false); err != nil {
			return fmt.Errorf("cliff case %d: %w", i, err)
		}
	}
	wantAnalysis := ComputeAnalysis(rep.ProfileCases, rep.CliffCases, h.GPUTotalMemoryMiB)
	if !reflect.DeepEqual(rep.Analysis, wantAnalysis) {
		return errors.New("analysis does not match recomputation from cases")
	}
	if !rep.Analysis.FullCapacityAttentionConfirmed || !rep.Analysis.FullCapacityKVScatterCopyConfirmed ||
		!rep.Analysis.ComputeRootCauseConfirmed || !rep.Analysis.MemoryCliffObserved ||
		!rep.Analysis.MemoryPressureCorrelated || !rep.Analysis.RootCauseConfirmed ||
		rep.Analysis.MemoryCliffEdgeRepeat == 0 || rep.Analysis.MaxPromptTokensTested != MaxPromptExpected ||
		rep.Analysis.MaxProfilePromptTokens != MaxPromptExpected ||
		!rep.Analysis.TokenParityAcrossAllCases ||
		rep.Analysis.ProductionDefaultChanged || rep.Analysis.ProductionDefaultChunkTokens != ProdDefaultChunk ||
		rep.Analysis.RecommendedChunkTokensForLongContext != RecoChunkTokens {
		return fmt.Errorf("analysis gates failed: %+v", rep.Analysis)
	}
	if len(rep.Limitations) != LimitsCount || !rep.Pass {
		return fmt.Errorf("limitations/pass mismatch: limitations=%d pass=%v", len(rep.Limitations), rep.Pass)
	}
	for i, lim := range rep.Limitations {
		if strings.TrimSpace(lim) == "" {
			return fmt.Errorf("limitation[%d] is empty", i)
		}
	}
	return nil
}

func validateGraphAuditBinding(b *GraphAuditBinding) error {
	if b == nil {
		return errors.New("nil graph audit binding")
	}
	if b.FileSHA256 != GraphAuditSHA256 || b.FileBytes != GraphAuditBytes {
		return fmt.Errorf("graph audit file binding sha=%s bytes=%d want %s/%d", b.FileSHA256, b.FileBytes, GraphAuditSHA256, GraphAuditBytes)
	}
	a := &b.Audit
	if err := ValidateGraphAudit(a); err != nil {
		return err
	}
	return nil
}

func validateSourceManifestBinding(b *SourceManifestBinding) error {
	if b == nil {
		return errors.New("nil source manifest binding")
	}
	if b.Schema != SourceManifestSchema || b.File != SourceManifestPath || b.FileSHA256 != SourceManifestSHA256 ||
		b.FileBytes != SourceManifestBytes || b.Files != SourceManifestFiles || b.Lines != SourceManifestLines ||
		b.AggregateSHA256 != SourceManifestAggregate || b.HistoricalM5AggregateSHA256 != HistoricalM5Aggregate ||
		b.HistoricalM6AggregateSHA256 != HistoricalM6Aggregate || !strings.Contains(b.Note, "historical") {
		return fmt.Errorf("source manifest binding invalid: %+v", *b)
	}
	if !reflect.DeepEqual(b.Roots, []string{"vision/vlm", "vision/qwen3vl"}) {
		return fmt.Errorf("unexpected source manifest roots %v", b.Roots)
	}
	return nil
}

func TokensSHA(tokens []int) string {
	raw, _ := json.Marshal(tokens)
	return SHA256Hex(raw)
}

func SHA256Hex(raw []byte) string {
	return fmt.Sprintf("%x", sha256.Sum256(raw))
}

func round6(v float64) float64 { return float64(int64(v*1e6+0.5)) / 1e6 }

func round3(v float64) float64 { return float64(int64(v*1e3+0.5)) / 1e3 }
