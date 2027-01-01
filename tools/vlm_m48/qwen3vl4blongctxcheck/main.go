// Command qwen3vl4blongctxcheck validates the frozen Phase 48 Qwen3-VL-4B
// contract-v4 long-context coverage report, binds the published 4B manifest
// and optional repository-external candidate evidence, and verifies the
// Phase 48 source manifest.
package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"reflect"
	"strconv"
	"strings"
	"unicode/utf8"
)

const (
	defaultReportPath = "tools/vlm_m48/out/long-context-v4-report.json"

	reportSHA256   = "dd16481b53c2e2a17984bb17c4b8a7cbb4b51ce1f11c926322301b3538fa17a4"
	reportBytes    = int64(36475)
	reportSchema   = "m48-qwen3vl-4b-v4-longctx-report-v1"
	reportType     = "vlm_m48_qwen3vl_4b_v4_long_context_coverage"
	runnerPrefix   = "longctx:"
	checkerPrefix  = "longctxcheck:"
	adoptionStatus = "coverage_evidence_only_candidate_not_published"

	expectedGateCount = 17
	expectedCaseCount = 14

	phase48SourceSchema      = "phase48-qwen3vl4b-v4-longctx-source-manifest-v1"
	phase48SourceRoots       = "vision/vlm,vision/qwen3vl,tools/vlm_m48"
	phase48SourceSuffix      = ".go,.py"
	phase48SourceAggregate   = "f93b6b83c2490ad31a3e046de7d044aff5bb6540d80d379bb58bd571110bf1b6"
	phase48SourceFiles       = 75
	phase48SourceLines       = 24953
	phase48SourceManifestRel = "tools/vlm_m48/out/phase48_source_manifest.txt"

	publishedManifestSHA   = "5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782"
	publishedManifestBytes = int64(14984)
	publishedDecoderSHA    = "fbeaa4a7fa493fea9c58c89c814fa1c07345288b3541726da43864d1905f636e"
	publishedDecoderBytes  = int64(765660)
	publishedDataSHA       = "40b4528e8b106332adb14aa0602715e2eabea3991785852a78decee58ba89cf7"
	publishedDataBytes     = int64(8044544000)

	candidateManifestSHA   = "e69b79bc434e4bc3ae89a5e397d41d8c6eaa279ff8247d05d24b2e800d29d353"
	candidateManifestBytes = int64(14984)
	candidateDecoderSHA    = "6206130dbd2829dcb137c4dcd087daf8d9aa9cb4998b3b80f6d8de1f00d35b0c"
	candidateDecoderBytes  = int64(766560)

	conversionRecordSHA   = "5b8a72ab20c3ea9acc5c947dac46c9b208c966d5806a047359b4d1bca02de016"
	conversionRecordBytes = int64(5435)
	conversionSchema      = "m47-dynamic-kv-graph-conversion-v1"

	fixtureSHA                 = "c5d4fa12c6cbdd8d6b005c2d1cce889ff589decfe3979760a34de2c5106beb3e"
	phase39TokenA              = 785
	phase39TokenB              = 2168
	phase39PiTokens            = 7586
	exactPromptTokens          = 8190
	maxTextLen                 = 8192
	maxNewTokens               = 2
	chunkCliffFactor           = 3.0
	productionDefaultChunkSize = 1024
)

var expectedGateIDs = []string{
	"published_4b_manifest_unchanged",
	"candidate_4b_artifact_matches_conversion_record",
	"candidate_4b_artifact_unchanged_after_runs",
	"conversion_record_matches_frozen_phase47_sha",
	"fixture_matches_phase39_png",
	"v4_matrix_12_cases_completed",
	"v3_paired_baseline_2_cases_completed",
	"all_cases_cuda_strict_ep_hash_verified",
	"all_prompt_tokens_match_targets",
	"all_prefill_chunks_match_target",
	"standard_prompts_match_phase39_tokens",
	"exact_8190_prompt_reaches_max_text_len_boundary",
	"exact_8190_tokens_equal_across_chunks",
	"paired_repeat2500_chunk512_tokens_equal_and_candidate_faster",
	"paired_repeat2500_chunk1024_tokens_equal_and_candidate_faster",
	"all_cases_gpu_memory_sampled",
	"v4_chunk_ratio_within_existing_3x_cliff_factor",
}

type fileHash struct {
	SHA256 string `json:"sha256"`
	Bytes  int64  `json:"bytes"`
}

type modelArtifact struct {
	ModelDir             string   `json:"model_dir"`
	Manifest             fileHash `json:"manifest"`
	ActiveVariant        string   `json:"active_variant"`
	Variant              string   `json:"variant"`
	DecoderRel           string   `json:"decoder_rel"`
	Decoder              fileHash `json:"decoder"`
	DecoderDataRel       string   `json:"decoder_data_rel"`
	DecoderData          fileHash `json:"decoder_data"`
	GraphContractVersion int      `json:"graph_contract_version"`
	ManifestUnchanged    bool     `json:"manifest_unchanged"`
	DecoderUnchanged     bool     `json:"decoder_unchanged"`
	DataUnchanged        bool     `json:"data_unchanged"`
}

type conversionEvidence struct {
	RecordSHA256            string `json:"record_sha256"`
	RecordBytes             int64  `json:"record_bytes"`
	Schema                  string `json:"schema"`
	Variant                 string `json:"variant"`
	GraphContractVersionIn  int    `json:"graph_contract_version_in"`
	GraphContractVersionOut int    `json:"graph_contract_version_out"`
	SourceManifestSHA256    string `json:"source_manifest_sha256"`
	SourceManifestBytes     int64  `json:"source_manifest_bytes"`
	OutputManifestSHA256    string `json:"output_manifest_sha256"`
	OutputManifestBytes     int64  `json:"output_manifest_bytes"`
	SourceDecoderSHA256     string `json:"source_decoder_sha256"`
	SourceDecoderBytes      int64  `json:"source_decoder_bytes"`
	OutputDecoderSHA256     string `json:"output_decoder_sha256"`
	OutputDecoderBytes      int64  `json:"output_decoder_bytes"`
	DecoderDataRel          string `json:"decoder_data_rel"`
	DecoderDataSHA256       string `json:"decoder_data_sha256"`
	DecoderDataBytes        int64  `json:"decoder_data_bytes"`
	OutputScatterNDNodes    int    `json:"output_scatternd_nodes"`
	OutputDynamicKVNodes    int    `json:"output_dynamic_kv_concat_nodes"`
	ConcatAxis              int    `json:"concat_axis"`
	Transformation          string `json:"transformation"`
	PublishedArtifactModify bool   `json:"published_artifact_modified"`
	SourceBindingsMatch     bool   `json:"source_bindings_match"`
	CandidateBindingsMatch  bool   `json:"candidate_bindings_match"`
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

type caseResult struct {
	ID                   string          `json:"id"`
	Group                string          `json:"group"`
	Role                 string          `json:"role"`
	PromptKind           string          `json:"prompt_kind"`
	Repeat               int             `json:"repeat"`
	TargetPromptTokens   int             `json:"target_prompt_tokens"`
	ChunkTokens          int             `json:"prefill_chunk_tokens"`
	ExpectedChunks       int             `json:"expected_prefill_chunks"`
	MaxNewTokens         int             `json:"max_new_tokens"`
	GraphContractVersion int             `json:"graph_contract_version"`
	Provider             string          `json:"provider"`
	StrictEP             bool            `json:"strict_ep"`
	CUDAInitialized      bool            `json:"cuda_initialized"`
	FallbackReason       string          `json:"fallback_reason"`
	Variant              string          `json:"variant"`
	ActivationDType      string          `json:"activation_dtype"`
	HashVerifyEnabled    bool            `json:"hash_verify_enabled"`
	EngineInitMS         float64         `json:"engine_init_ms"`
	PromptTokens         int             `json:"prompt_tokens"`
	ImageTokens          int             `json:"image_tokens"`
	TextPromptTokens     int             `json:"text_prompt_tokens"`
	GeneratedTokens      int             `json:"generated_tokens"`
	PrefillChunks        int             `json:"prefill_chunks"`
	FinishReason         string          `json:"finish_reason"`
	Tokens               []int           `json:"tokens"`
	TokensSHA256         string          `json:"tokens_sha256"`
	PrefillMS            float64         `json:"prefill_ms"`
	DecodeMS             float64         `json:"decode_ms"`
	TotalMS              float64         `json:"total_ms"`
	WallSeconds          float64         `json:"wall_seconds"`
	Completed            bool            `json:"completed"`
	Error                string          `json:"error"`
	GPUMemory            gpuMemorySample `json:"gpu_memory"`
}

type pairedComparison struct {
	ChunkTokens       int     `json:"chunk_tokens"`
	BaselineID        string  `json:"baseline_case_id"`
	CandidateID       string  `json:"candidate_case_id"`
	BaselineTotalMS   float64 `json:"baseline_total_ms"`
	CandidateTotalMS  float64 `json:"candidate_total_ms"`
	Speedup           float64 `json:"speedup"`
	TokensEqual       bool    `json:"tokens_equal"`
	PromptTokensEqual bool    `json:"prompt_tokens_equal"`
	BaselinePeakMiB   int     `json:"baseline_peak_gpu_mib"`
	CandidatePeakMiB  int     `json:"candidate_peak_gpu_mib"`
	CandidateFaster   bool    `json:"candidate_faster"`
}

type chunkPoint struct {
	ChunkTokens int     `json:"chunk_tokens"`
	CaseID      string  `json:"case_id"`
	Completed   bool    `json:"completed"`
	TotalMS     float64 `json:"total_ms"`
	PeakMiB     int     `json:"peak_gpu_mib"`
	Tokens      []int   `json:"tokens"`
}

type chunkSummary struct {
	PromptKind         string       `json:"prompt_kind"`
	Repeat             int          `json:"repeat"`
	TargetPromptTokens int          `json:"target_prompt_tokens"`
	Points             []chunkPoint `json:"points"`
	FastestChunk       int          `json:"fastest_chunk_tokens"`
	FastestTotalMS     float64      `json:"fastest_total_ms"`
	SlowestChunk       int          `json:"slowest_chunk_tokens"`
	SlowestTotalMS     float64      `json:"slowest_total_ms"`
	MaxMinRatio        float64      `json:"max_min_ratio"`
}

type analysis struct {
	Paired              []pairedComparison `json:"paired_repeat_2500"`
	ChunkSummaries      []chunkSummary     `json:"v4_chunk_summaries"`
	MaxChunkRatio       float64            `json:"v4_max_chunk_ratio"`
	Phase39Tokens       []int              `json:"phase39_reference_tokens"`
	Phase47ReferenceMS  float64            `json:"phase47_reference_total_ms"`
	Phase39ReferenceMS  float64            `json:"phase39_reference_total_ms"`
	OnlyPairedBaselines bool               `json:"only_repeat2500_chunks512_1024_have_fresh_v3_baseline"`
}

type phaseReference struct {
	Phase39PromptTokens         int     `json:"phase39_prompt_tokens"`
	Phase39Tokens               []int   `json:"phase39_tokens"`
	Phase39WallSeconds          float64 `json:"phase39_wall_seconds"`
	Phase39PeakMiB              int     `json:"phase39_peak_gpu_mib"`
	Phase47WallSeconds          float64 `json:"phase47_wall_seconds"`
	Phase47PeakMiB              int     `json:"phase47_peak_gpu_mib"`
	Phase47ChunkTokens          int     `json:"phase47_chunk_tokens"`
	ExistingChunkCliffFactor    float64 `json:"existing_chunk_cliff_factor"`
	ProductionDefaultChunkToken int     `json:"production_default_chunk_tokens"`
	ProductionDefaultChanged    bool    `json:"production_default_changed"`
}

type runConfig struct {
	ModelFamily            string `json:"model_family"`
	ModelRevision          string `json:"model_revision"`
	WeightsSHA256          string `json:"weights_sha256"`
	Variant                string `json:"variant"`
	Precision              string `json:"precision"`
	ThresholdVersion       string `json:"threshold_version"`
	GraphContractBaseline  int    `json:"graph_contract_baseline"`
	GraphContractCandidate int    `json:"graph_contract_candidate"`
	FixtureName            string `json:"fixture_name"`
	FixtureSHA256          string `json:"fixture_sha256"`
	PromptPrefix           string `json:"prompt_prefix"`
	PromptSuffix           string `json:"prompt_suffix"`
	ExactPromptFiller      string `json:"exact_prompt_filler"`
	ExactPromptRepeat      int    `json:"exact_prompt_repeat"`
	ExactPromptTokens      int    `json:"exact_prompt_tokens"`
	RepeatMatrix           []int  `json:"repeat_matrix"`
	ChunkTokens            []int  `json:"chunk_tokens"`
	PairedBaselineChunks   []int  `json:"paired_baseline_chunks"`
	RunsPerCase            int    `json:"runs_per_case"`
	MaxNewTokens           int    `json:"max_new_tokens"`
	MaxTextLen             int    `json:"max_text_len"`
	SystemPrompt           string `json:"system_prompt"`
	GPUIntervalMS          int    `json:"gpu_sample_interval_ms"`
}

type gateCheck struct {
	ID     string `json:"id"`
	Passed bool   `json:"passed"`
	Detail string `json:"detail"`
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

type report struct {
	Schema                    string              `json:"schema"`
	ReportType                string              `json:"report_type"`
	GeneratedAt               string              `json:"generated_at"`
	RunnerPrefix              string              `json:"runner_prefix"`
	Method                    string              `json:"method"`
	Host                      hostInfo            `json:"host"`
	Config                    runConfig           `json:"config"`
	PublishedArtifact         modelArtifact       `json:"published_artifact"`
	CandidateArtifact         modelArtifact       `json:"candidate_artifact"`
	ConversionEvidence        conversionEvidence  `json:"conversion_evidence"`
	RuntimeSources            map[string]fileHash `json:"runtime_sources"`
	Reference                 phaseReference      `json:"reference"`
	Cases                     []caseResult        `json:"cases"`
	Analysis                  analysis            `json:"analysis"`
	GateChecks                []gateCheck         `json:"gate_checks"`
	GateAllPassed             bool                `json:"gate_all_passed"`
	Recommended               bool                `json:"recommended"`
	Adopted                   bool                `json:"adopted"`
	PublishedArtifactModified bool                `json:"published_artifact_modified"`
	ProductionDefaultChanged  bool                `json:"production_default_changed"`
	AdoptionStatus            string              `json:"adoption_status"`
	Limitations               []string            `json:"limitations"`
}

const expectedReportJSON = "{\n  \"schema\": \"m48-qwen3vl-4b-v4-longctx-report-v1\",\n  \"report_type\": \"vlm_m48_qwen3vl_4b_v4_long_context_coverage\",\n  \"generated_at\": \"2027-01-01T05:00:23Z\",\n  \"runner_prefix\": \"longctx:\",\n  \"method\": \"Live Go vision/vlm + vision/qwen3vl runtime on one Windows x64 host (NVIDIA GeForce RTX 4070 Ti 12 GiB, ONNX Runtime 1.32.0 CUDA EP require_gpu strict) with one independent child subprocess per case, fresh engine per case, greedy max_new=2, system_prompt empty, max_text_len=8192; candidate graph contract v4 from the repository-external Phase 47 conversion with manifest/decoder/data/conversion-record SHA binding, published contract v3 paired baseline at repeat 2500 chunks 512/1024, repeat-2000/2200/2500 chunk sweeps 256/512/1024 on v4, exact 8190-token prompts via 2700 repeated prefix plus fixed four-token filler for chunks 256/512/1024, whole-device nvidia-smi memory.used sampled at 100 ms, single run per case; no production default change.\",\n  \"host\": {\n    \"os\": \"windows\",\n    \"arch\": \"amd64\",\n    \"logical_cpus\": 24,\n    \"go_version\": \"go1.26.2\",\n    \"gpu_name\": \"NVIDIA GeForce RTX 4070 Ti\",\n    \"gpu_total_memory_mib\": 12282,\n    \"gpu_driver_version\": \"621.47\"\n  },\n  \"config\": {\n    \"model_family\": \"qwen3-vl\",\n    \"model_revision\": \"Qwen/Qwen3-VL-4B-Instruct@ebb281ec70b05090aa6165b016eac8ec08e71b17\",\n    \"weights_sha256\": \"0b6fede7f8ae1facb47bac46b1e1e68189aa9a5dacce38a6ce12ddf0966d3209\",\n    \"variant\": \"fp16\",\n    \"precision\": \"fp16\",\n    \"threshold_version\": \"m4-fp16-thresholds-v2\",\n    \"graph_contract_baseline\": 3,\n    \"graph_contract_candidate\": 4,\n    \"fixture_name\": \"small_96x64\",\n    \"fixture_sha256\": \"c5d4fa12c6cbdd8d6b005c2d1cce889ff589decfe3979760a34de2c5106beb3e\",\n    \"prompt_prefix\": \"benchmark context token \",\n    \"prompt_suffix\": \"What is in this image?\",\n    \"exact_prompt_filler\": \" padding context now\",\n    \"exact_prompt_repeat\": 2700,\n    \"exact_prompt_tokens\": 8190,\n    \"repeat_matrix\": [\n      2000,\n      2200,\n      2500\n    ],\n    \"chunk_tokens\": [\n      256,\n      512,\n      1024\n    ],\n    \"paired_baseline_chunks\": [\n      512,\n      1024\n    ],\n    \"runs_per_case\": 1,\n    \"max_new_tokens\": 2,\n    \"max_text_len\": 8192,\n    \"system_prompt\": \"\",\n    \"gpu_sample_interval_ms\": 100\n  },\n  \"published_artifact\": {\n    \"model_dir\": \"E:/study-place/Davidche/2026/raven/raven-onnxruntime/models/vlm/qwen3-vl-4b-onnx\",\n    \"manifest\": {\n      \"sha256\": \"5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782\",\n      \"bytes\": 14984\n    },\n    \"active_variant\": \"fp16\",\n    \"variant\": \"fp16\",\n    \"decoder_rel\": \"fp16/decoder.onnx\",\n    \"decoder\": {\n      \"sha256\": \"fbeaa4a7fa493fea9c58c89c814fa1c07345288b3541726da43864d1905f636e\",\n      \"bytes\": 765660\n    },\n    \"decoder_data_rel\": \"fp16/decoder.onnx.data\",\n    \"decoder_data\": {\n      \"sha256\": \"40b4528e8b106332adb14aa0602715e2eabea3991785852a78decee58ba89cf7\",\n      \"bytes\": 8044544000\n    },\n    \"graph_contract_version\": 3,\n    \"manifest_unchanged\": true,\n    \"decoder_unchanged\": true,\n    \"data_unchanged\": true\n  },\n  \"candidate_artifact\": {\n    \"model_dir\": \"E:/study-place/Davidche/2026/raven/_vlm_m47/4b-v4\",\n    \"manifest\": {\n      \"sha256\": \"e69b79bc434e4bc3ae89a5e397d41d8c6eaa279ff8247d05d24b2e800d29d353\",\n      \"bytes\": 14984\n    },\n    \"active_variant\": \"fp16\",\n    \"variant\": \"fp16\",\n    \"decoder_rel\": \"fp16/decoder.onnx\",\n    \"decoder\": {\n      \"sha256\": \"6206130dbd2829dcb137c4dcd087daf8d9aa9cb4998b3b80f6d8de1f00d35b0c\",\n      \"bytes\": 766560\n    },\n    \"decoder_data_rel\": \"fp16/decoder.onnx.data\",\n    \"decoder_data\": {\n      \"sha256\": \"40b4528e8b106332adb14aa0602715e2eabea3991785852a78decee58ba89cf7\",\n      \"bytes\": 8044544000\n    },\n    \"graph_contract_version\": 4,\n    \"manifest_unchanged\": true,\n    \"decoder_unchanged\": true,\n    \"data_unchanged\": true\n  },\n  \"conversion_evidence\": {\n    \"record_sha256\": \"5b8a72ab20c3ea9acc5c947dac46c9b208c966d5806a047359b4d1bca02de016\",\n    \"record_bytes\": 5435,\n    \"schema\": \"m47-dynamic-kv-graph-conversion-v1\",\n    \"variant\": \"fp16\",\n    \"graph_contract_version_in\": 3,\n    \"graph_contract_version_out\": 4,\n    \"source_manifest_sha256\": \"5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782\",\n    \"source_manifest_bytes\": 14984,\n    \"output_manifest_sha256\": \"e69b79bc434e4bc3ae89a5e397d41d8c6eaa279ff8247d05d24b2e800d29d353\",\n    \"output_manifest_bytes\": 14984,\n    \"source_decoder_sha256\": \"fbeaa4a7fa493fea9c58c89c814fa1c07345288b3541726da43864d1905f636e\",\n    \"source_decoder_bytes\": 765660,\n    \"output_decoder_sha256\": \"6206130dbd2829dcb137c4dcd087daf8d9aa9cb4998b3b80f6d8de1f00d35b0c\",\n    \"output_decoder_bytes\": 766560,\n    \"decoder_data_rel\": \"fp16/decoder.onnx.data\",\n    \"decoder_data_sha256\": \"40b4528e8b106332adb14aa0602715e2eabea3991785852a78decee58ba89cf7\",\n    \"decoder_data_bytes\": 8044544000,\n    \"output_scatternd_nodes\": 0,\n    \"output_dynamic_kv_concat_nodes\": 72,\n    \"concat_axis\": 2,\n    \"transformation\": \"ScatterND(past, shared_indices, updates) -\\u003e Concat(past, updates, axis=2); prune dead index-generation nodes; annotate past_len/present_len/mask_len\",\n    \"published_artifact_modified\": false,\n    \"source_bindings_match\": true,\n    \"candidate_bindings_match\": true\n  },\n  \"runtime_sources\": {\n    \"tools/vlm_m48/qwen3vl4blongctx/main.go\": {\n      \"sha256\": \"ccc16e2630bc5ab25bb179d6963008d6ce3570a7004aa1823269bbbc286f3be9\",\n      \"bytes\": 53025\n    },\n    \"vision/qwen3vl/qwen3vl.go\": {\n      \"sha256\": \"2a12dc188c4e2bd39f17ec60c502e7dd67b2ce5099d14c467cb5ee0fba53b55a\",\n      \"bytes\": 12521\n    },\n    \"vision/vlm/engine.go\": {\n      \"sha256\": \"7e76b5a01773a96987846042d8d984a781f380e764f514e5e979960fae1101b3\",\n      \"bytes\": 48146\n    },\n    \"vision/vlm/kv_cache.go\": {\n      \"sha256\": \"1974cb986254a0833762e08113e321defbd8c1e7e8e3801ad93217d8ab986d3d\",\n      \"bytes\": 14525\n    },\n    \"vision/vlm/manifest.go\": {\n      \"sha256\": \"23707153623b54cc3d27aaa981b866ec44b71b1a1bb6356f92db4ab0be92405a\",\n      \"bytes\": 39340\n    }\n  },\n  \"reference\": {\n    \"phase39_prompt_tokens\": 7586,\n    \"phase39_tokens\": [\n      785,\n      2168\n    ],\n    \"phase39_wall_seconds\": 188.80291,\n    \"phase39_peak_gpu_mib\": 11935,\n    \"phase47_wall_seconds\": 94.17,\n    \"phase47_peak_gpu_mib\": 11867,\n    \"phase47_chunk_tokens\": 256,\n    \"existing_chunk_cliff_factor\": 3,\n    \"production_default_chunk_tokens\": 1024,\n    \"production_default_changed\": false\n  },\n  \"cases\": [\n    {\n      \"id\": \"repeat_2000_candidate_v4_chunk_256\",\n      \"group\": \"repeat_2000\",\n      \"role\": \"candidate_v4\",\n      \"prompt_kind\": \"repeat\",\n      \"repeat\": 2000,\n      \"target_prompt_tokens\": 6086,\n      \"prefill_chunk_tokens\": 256,\n      \"expected_prefill_chunks\": 24,\n      \"max_new_tokens\": 2,\n      \"graph_contract_version\": 4,\n      \"provider\": \"cuda\",\n      \"strict_ep\": true,\n      \"cuda_initialized\": true,\n      \"fallback_reason\": \"\",\n      \"variant\": \"fp16\",\n      \"activation_dtype\": \"float16\",\n      \"hash_verify_enabled\": true,\n      \"engine_init_ms\": 10786.598,\n      \"prompt_tokens\": 6086,\n      \"image_tokens\": 70,\n      \"text_prompt_tokens\": 6016,\n      \"generated_tokens\": 2,\n      \"prefill_chunks\": 24,\n      \"finish_reason\": \"max_new_tokens\",\n      \"tokens\": [\n        785,\n        2168\n      ],\n      \"tokens_sha256\": \"1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6\",\n      \"prefill_ms\": 22795.124,\n      \"decode_ms\": 45.972,\n      \"total_ms\": 22883.975,\n      \"wall_seconds\": 22.883975,\n      \"completed\": true,\n      \"error\": \"\",\n      \"gpu_memory\": {\n        \"sampler\": \"nvidia-smi memory.used\",\n        \"interval_ms\": 100,\n        \"samples\": 336,\n        \"idle_before_mib\": 312,\n        \"peak_mib\": 11924,\n        \"post_mib\": 311,\n        \"sampler_error\": \"\"\n      }\n    },\n    {\n      \"id\": \"repeat_2000_candidate_v4_chunk_512\",\n      \"group\": \"repeat_2000\",\n      \"role\": \"candidate_v4\",\n      \"prompt_kind\": \"repeat\",\n      \"repeat\": 2000,\n      \"target_prompt_tokens\": 6086,\n      \"prefill_chunk_tokens\": 512,\n      \"expected_prefill_chunks\": 12,\n      \"max_new_tokens\": 2,\n      \"graph_contract_version\": 4,\n      \"provider\": \"cuda\",\n      \"strict_ep\": true,\n      \"cuda_initialized\": true,\n      \"fallback_reason\": \"\",\n      \"variant\": \"fp16\",\n      \"activation_dtype\": \"float16\",\n      \"hash_verify_enabled\": true,\n      \"engine_init_ms\": 10645.671,\n      \"prompt_tokens\": 6086,\n      \"image_tokens\": 70,\n      \"text_prompt_tokens\": 6016,\n      \"generated_tokens\": 2,\n      \"prefill_chunks\": 12,\n      \"finish_reason\": \"max_new_tokens\",\n      \"tokens\": [\n        785,\n        2168\n      ],\n      \"tokens_sha256\": \"1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6\",\n      \"prefill_ms\": 24608.937,\n      \"decode_ms\": 42.831,\n      \"total_ms\": 24690.059,\n      \"wall_seconds\": 24.690059,\n      \"completed\": true,\n      \"error\": \"\",\n      \"gpu_memory\": {\n        \"sampler\": \"nvidia-smi memory.used\",\n        \"interval_ms\": 100,\n        \"samples\": 354,\n        \"idle_before_mib\": 311,\n        \"peak_mib\": 11930,\n        \"post_mib\": 318,\n        \"sampler_error\": \"\"\n      }\n    },\n    {\n      \"id\": \"repeat_2000_candidate_v4_chunk_1024\",\n      \"group\": \"repeat_2000\",\n      \"role\": \"candidate_v4\",\n      \"prompt_kind\": \"repeat\",\n      \"repeat\": 2000,\n      \"target_prompt_tokens\": 6086,\n      \"prefill_chunk_tokens\": 1024,\n      \"expected_prefill_chunks\": 6,\n      \"max_new_tokens\": 2,\n      \"graph_contract_version\": 4,\n      \"provider\": \"cuda\",\n      \"strict_ep\": true,\n      \"cuda_initialized\": true,\n      \"fallback_reason\": \"\",\n      \"variant\": \"fp16\",\n      \"activation_dtype\": \"float16\",\n      \"hash_verify_enabled\": true,\n      \"engine_init_ms\": 11299.679,\n      \"prompt_tokens\": 6086,\n      \"image_tokens\": 70,\n      \"text_prompt_tokens\": 6016,\n      \"generated_tokens\": 2,\n      \"prefill_chunks\": 6,\n      \"finish_reason\": \"max_new_tokens\",\n      \"tokens\": [\n        785,\n        2168\n      ],\n      \"tokens_sha256\": \"1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6\",\n      \"prefill_ms\": 29940.022,\n      \"decode_ms\": 48.538,\n      \"total_ms\": 30042.176,\n      \"wall_seconds\": 30.042176,\n      \"completed\": true,\n      \"error\": \"\",\n      \"gpu_memory\": {\n        \"sampler\": \"nvidia-smi memory.used\",\n        \"interval_ms\": 100,\n        \"samples\": 415,\n        \"idle_before_mib\": 318,\n        \"peak_mib\": 11869,\n        \"post_mib\": 316,\n        \"sampler_error\": \"\"\n      }\n    },\n    {\n      \"id\": \"repeat_2200_candidate_v4_chunk_256\",\n      \"group\": \"repeat_2200\",\n      \"role\": \"candidate_v4\",\n      \"prompt_kind\": \"repeat\",\n      \"repeat\": 2200,\n      \"target_prompt_tokens\": 6686,\n      \"prefill_chunk_tokens\": 256,\n      \"expected_prefill_chunks\": 27,\n      \"max_new_tokens\": 2,\n      \"graph_contract_version\": 4,\n      \"provider\": \"cuda\",\n      \"strict_ep\": true,\n      \"cuda_initialized\": true,\n      \"fallback_reason\": \"\",\n      \"variant\": \"fp16\",\n      \"activation_dtype\": \"float16\",\n      \"hash_verify_enabled\": true,\n      \"engine_init_ms\": 10631.165,\n      \"prompt_tokens\": 6686,\n      \"image_tokens\": 70,\n      \"text_prompt_tokens\": 6616,\n      \"generated_tokens\": 2,\n      \"prefill_chunks\": 27,\n      \"finish_reason\": \"max_new_tokens\",\n      \"tokens\": [\n        785,\n        2168\n      ],\n      \"tokens_sha256\": \"1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6\",\n      \"prefill_ms\": 29804.137,\n      \"decode_ms\": 42.454,\n      \"total_ms\": 29885.536,\n      \"wall_seconds\": 29.885536,\n      \"completed\": true,\n      \"error\": \"\",\n      \"gpu_memory\": {\n        \"sampler\": \"nvidia-smi memory.used\",\n        \"interval_ms\": 100,\n        \"samples\": 407,\n        \"idle_before_mib\": 316,\n        \"peak_mib\": 11945,\n        \"post_mib\": 312,\n        \"sampler_error\": \"\"\n      }\n    },\n    {\n      \"id\": \"repeat_2200_candidate_v4_chunk_512\",\n      \"group\": \"repeat_2200\",\n      \"role\": \"candidate_v4\",\n      \"prompt_kind\": \"repeat\",\n      \"repeat\": 2200,\n      \"target_prompt_tokens\": 6686,\n      \"prefill_chunk_tokens\": 512,\n      \"expected_prefill_chunks\": 14,\n      \"max_new_tokens\": 2,\n      \"graph_contract_version\": 4,\n      \"provider\": \"cuda\",\n      \"strict_ep\": true,\n      \"cuda_initialized\": true,\n      \"fallback_reason\": \"\",\n      \"variant\": \"fp16\",\n      \"activation_dtype\": \"float16\",\n      \"hash_verify_enabled\": true,\n      \"engine_init_ms\": 10673.175,\n      \"prompt_tokens\": 6686,\n      \"image_tokens\": 70,\n      \"text_prompt_tokens\": 6616,\n      \"generated_tokens\": 2,\n      \"prefill_chunks\": 14,\n      \"finish_reason\": \"max_new_tokens\",\n      \"tokens\": [\n        785,\n        2168\n      ],\n      \"tokens_sha256\": \"1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6\",\n      \"prefill_ms\": 32961.881,\n      \"decode_ms\": 41.232,\n      \"total_ms\": 33042.666,\n      \"wall_seconds\": 33.042666,\n      \"completed\": true,\n      \"error\": \"\",\n      \"gpu_memory\": {\n        \"sampler\": \"nvidia-smi memory.used\",\n        \"interval_ms\": 100,\n        \"samples\": 439,\n        \"idle_before_mib\": 312,\n        \"peak_mib\": 11923,\n        \"post_mib\": 312,\n        \"sampler_error\": \"\"\n      }\n    },\n    {\n      \"id\": \"repeat_2200_candidate_v4_chunk_1024\",\n      \"group\": \"repeat_2200\",\n      \"role\": \"candidate_v4\",\n      \"prompt_kind\": \"repeat\",\n      \"repeat\": 2200,\n      \"target_prompt_tokens\": 6686,\n      \"prefill_chunk_tokens\": 1024,\n      \"expected_prefill_chunks\": 7,\n      \"max_new_tokens\": 2,\n      \"graph_contract_version\": 4,\n      \"provider\": \"cuda\",\n      \"strict_ep\": true,\n      \"cuda_initialized\": true,\n      \"fallback_reason\": \"\",\n      \"variant\": \"fp16\",\n      \"activation_dtype\": \"float16\",\n      \"hash_verify_enabled\": true,\n      \"engine_init_ms\": 10575.721,\n      \"prompt_tokens\": 6686,\n      \"image_tokens\": 70,\n      \"text_prompt_tokens\": 6616,\n      \"generated_tokens\": 2,\n      \"prefill_chunks\": 7,\n      \"finish_reason\": \"max_new_tokens\",\n      \"tokens\": [\n        785,\n        2168\n      ],\n      \"tokens_sha256\": \"1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6\",\n      \"prefill_ms\": 33548.684,\n      \"decode_ms\": 42.372,\n      \"total_ms\": 33631.863,\n      \"wall_seconds\": 33.631863,\n      \"completed\": true,\n      \"error\": \"\",\n      \"gpu_memory\": {\n        \"sampler\": \"nvidia-smi memory.used\",\n        \"interval_ms\": 100,\n        \"samples\": 443,\n        \"idle_before_mib\": 312,\n        \"peak_mib\": 11847,\n        \"post_mib\": 312,\n        \"sampler_error\": \"\"\n      }\n    },\n    {\n      \"id\": \"repeat_2500_candidate_v4_chunk_256\",\n      \"group\": \"repeat_2500\",\n      \"role\": \"candidate_v4\",\n      \"prompt_kind\": \"repeat\",\n      \"repeat\": 2500,\n      \"target_prompt_tokens\": 7586,\n      \"prefill_chunk_tokens\": 256,\n      \"expected_prefill_chunks\": 30,\n      \"max_new_tokens\": 2,\n      \"graph_contract_version\": 4,\n      \"provider\": \"cuda\",\n      \"strict_ep\": true,\n      \"cuda_initialized\": true,\n      \"fallback_reason\": \"\",\n      \"variant\": \"fp16\",\n      \"activation_dtype\": \"float16\",\n      \"hash_verify_enabled\": true,\n      \"engine_init_ms\": 10522.658,\n      \"prompt_tokens\": 7586,\n      \"image_tokens\": 70,\n      \"text_prompt_tokens\": 7516,\n      \"generated_tokens\": 2,\n      \"prefill_chunks\": 30,\n      \"finish_reason\": \"max_new_tokens\",\n      \"tokens\": [\n        785,\n        2168\n      ],\n      \"tokens_sha256\": \"1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6\",\n      \"prefill_ms\": 48108.173,\n      \"decode_ms\": 44.393,\n      \"total_ms\": 48194.558,\n      \"wall_seconds\": 48.194558,\n      \"completed\": true,\n      \"error\": \"\",\n      \"gpu_memory\": {\n        \"sampler\": \"nvidia-smi memory.used\",\n        \"interval_ms\": 100,\n        \"samples\": 593,\n        \"idle_before_mib\": 312,\n        \"peak_mib\": 11946,\n        \"post_mib\": 313,\n        \"sampler_error\": \"\"\n      }\n    },\n    {\n      \"id\": \"repeat_2500_candidate_v4_chunk_512\",\n      \"group\": \"repeat_2500\",\n      \"role\": \"candidate_v4\",\n      \"prompt_kind\": \"repeat\",\n      \"repeat\": 2500,\n      \"target_prompt_tokens\": 7586,\n      \"prefill_chunk_tokens\": 512,\n      \"expected_prefill_chunks\": 15,\n      \"max_new_tokens\": 2,\n      \"graph_contract_version\": 4,\n      \"provider\": \"cuda\",\n      \"strict_ep\": true,\n      \"cuda_initialized\": true,\n      \"fallback_reason\": \"\",\n      \"variant\": \"fp16\",\n      \"activation_dtype\": \"float16\",\n      \"hash_verify_enabled\": true,\n      \"engine_init_ms\": 10761.924,\n      \"prompt_tokens\": 7586,\n      \"image_tokens\": 70,\n      \"text_prompt_tokens\": 7516,\n      \"generated_tokens\": 2,\n      \"prefill_chunks\": 15,\n      \"finish_reason\": \"max_new_tokens\",\n      \"tokens\": [\n        785,\n        2168\n      ],\n      \"tokens_sha256\": \"1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6\",\n      \"prefill_ms\": 49397.796,\n      \"decode_ms\": 46.291,\n      \"total_ms\": 49488.236,\n      \"wall_seconds\": 49.488236,\n      \"completed\": true,\n      \"error\": \"\",\n      \"gpu_memory\": {\n        \"sampler\": \"nvidia-smi memory.used\",\n        \"interval_ms\": 100,\n        \"samples\": 607,\n        \"idle_before_mib\": 313,\n        \"peak_mib\": 11929,\n        \"post_mib\": 313,\n        \"sampler_error\": \"\"\n      }\n    },\n    {\n      \"id\": \"repeat_2500_candidate_v4_chunk_1024\",\n      \"group\": \"repeat_2500\",\n      \"role\": \"candidate_v4\",\n      \"prompt_kind\": \"repeat\",\n      \"repeat\": 2500,\n      \"target_prompt_tokens\": 7586,\n      \"prefill_chunk_tokens\": 1024,\n      \"expected_prefill_chunks\": 8,\n      \"max_new_tokens\": 2,\n      \"graph_contract_version\": 4,\n      \"provider\": \"cuda\",\n      \"strict_ep\": true,\n      \"cuda_initialized\": true,\n      \"fallback_reason\": \"\",\n      \"variant\": \"fp16\",\n      \"activation_dtype\": \"float16\",\n      \"hash_verify_enabled\": true,\n      \"engine_init_ms\": 10589.028,\n      \"prompt_tokens\": 7586,\n      \"image_tokens\": 70,\n      \"text_prompt_tokens\": 7516,\n      \"generated_tokens\": 2,\n      \"prefill_chunks\": 8,\n      \"finish_reason\": \"max_new_tokens\",\n      \"tokens\": [\n        785,\n        2168\n      ],\n      \"tokens_sha256\": \"1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6\",\n      \"prefill_ms\": 54756.404,\n      \"decode_ms\": 42.422,\n      \"total_ms\": 54838.742,\n      \"wall_seconds\": 54.838742,\n      \"completed\": true,\n      \"error\": \"\",\n      \"gpu_memory\": {\n        \"sampler\": \"nvidia-smi memory.used\",\n        \"interval_ms\": 100,\n        \"samples\": 658,\n        \"idle_before_mib\": 313,\n        \"peak_mib\": 11853,\n        \"post_mib\": 315,\n        \"sampler_error\": \"\"\n      }\n    },\n    {\n      \"id\": \"exact_8190_candidate_v4_chunk_256\",\n      \"group\": \"exact_8190\",\n      \"role\": \"candidate_v4\",\n      \"prompt_kind\": \"exact_8190\",\n      \"repeat\": 2700,\n      \"target_prompt_tokens\": 8190,\n      \"prefill_chunk_tokens\": 256,\n      \"expected_prefill_chunks\": 32,\n      \"max_new_tokens\": 2,\n      \"graph_contract_version\": 4,\n      \"provider\": \"cuda\",\n      \"strict_ep\": true,\n      \"cuda_initialized\": true,\n      \"fallback_reason\": \"\",\n      \"variant\": \"fp16\",\n      \"activation_dtype\": \"float16\",\n      \"hash_verify_enabled\": true,\n      \"engine_init_ms\": 10578.829,\n      \"prompt_tokens\": 8190,\n      \"image_tokens\": 70,\n      \"text_prompt_tokens\": 8120,\n      \"generated_tokens\": 2,\n      \"prefill_chunks\": 32,\n      \"finish_reason\": \"max_new_tokens\",\n      \"tokens\": [\n        785,\n        2168\n      ],\n      \"tokens_sha256\": \"1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6\",\n      \"prefill_ms\": 62902.976,\n      \"decode_ms\": 75.789,\n      \"total_ms\": 63024.271,\n      \"wall_seconds\": 63.024271,\n      \"completed\": true,\n      \"error\": \"\",\n      \"gpu_memory\": {\n        \"sampler\": \"nvidia-smi memory.used\",\n        \"interval_ms\": 100,\n        \"samples\": 740,\n        \"idle_before_mib\": 315,\n        \"peak_mib\": 11953,\n        \"post_mib\": 317,\n        \"sampler_error\": \"\"\n      }\n    },\n    {\n      \"id\": \"exact_8190_candidate_v4_chunk_512\",\n      \"group\": \"exact_8190\",\n      \"role\": \"candidate_v4\",\n      \"prompt_kind\": \"exact_8190\",\n      \"repeat\": 2700,\n      \"target_prompt_tokens\": 8190,\n      \"prefill_chunk_tokens\": 512,\n      \"expected_prefill_chunks\": 16,\n      \"max_new_tokens\": 2,\n      \"graph_contract_version\": 4,\n      \"provider\": \"cuda\",\n      \"strict_ep\": true,\n      \"cuda_initialized\": true,\n      \"fallback_reason\": \"\",\n      \"variant\": \"fp16\",\n      \"activation_dtype\": \"float16\",\n      \"hash_verify_enabled\": true,\n      \"engine_init_ms\": 10648.854,\n      \"prompt_tokens\": 8190,\n      \"image_tokens\": 70,\n      \"text_prompt_tokens\": 8120,\n      \"generated_tokens\": 2,\n      \"prefill_chunks\": 16,\n      \"finish_reason\": \"max_new_tokens\",\n      \"tokens\": [\n        785,\n        2168\n      ],\n      \"tokens_sha256\": \"1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6\",\n      \"prefill_ms\": 62494.07,\n      \"decode_ms\": 44.904,\n      \"total_ms\": 62579.808,\n      \"wall_seconds\": 62.579808,\n      \"completed\": true,\n      \"error\": \"\",\n      \"gpu_memory\": {\n        \"sampler\": \"nvidia-smi memory.used\",\n        \"interval_ms\": 100,\n        \"samples\": 737,\n        \"idle_before_mib\": 317,\n        \"peak_mib\": 11933,\n        \"post_mib\": 317,\n        \"sampler_error\": \"\"\n      }\n    },\n    {\n      \"id\": \"exact_8190_candidate_v4_chunk_1024\",\n      \"group\": \"exact_8190\",\n      \"role\": \"candidate_v4\",\n      \"prompt_kind\": \"exact_8190\",\n      \"repeat\": 2700,\n      \"target_prompt_tokens\": 8190,\n      \"prefill_chunk_tokens\": 1024,\n      \"expected_prefill_chunks\": 8,\n      \"max_new_tokens\": 2,\n      \"graph_contract_version\": 4,\n      \"provider\": \"cuda\",\n      \"strict_ep\": true,\n      \"cuda_initialized\": true,\n      \"fallback_reason\": \"\",\n      \"variant\": \"fp16\",\n      \"activation_dtype\": \"float16\",\n      \"hash_verify_enabled\": true,\n      \"engine_init_ms\": 10682.119,\n      \"prompt_tokens\": 8190,\n      \"image_tokens\": 70,\n      \"text_prompt_tokens\": 8120,\n      \"generated_tokens\": 2,\n      \"prefill_chunks\": 8,\n      \"finish_reason\": \"max_new_tokens\",\n      \"tokens\": [\n        785,\n        2168\n      ],\n      \"tokens_sha256\": \"1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6\",\n      \"prefill_ms\": 99529.823,\n      \"decode_ms\": 46.47,\n      \"total_ms\": 99616.438,\n      \"wall_seconds\": 99.616438,\n      \"completed\": true,\n      \"error\": \"\",\n      \"gpu_memory\": {\n        \"sampler\": \"nvidia-smi memory.used\",\n        \"interval_ms\": 100,\n        \"samples\": 1108,\n        \"idle_before_mib\": 317,\n        \"peak_mib\": 11857,\n        \"post_mib\": 315,\n        \"sampler_error\": \"\"\n      }\n    },\n    {\n      \"id\": \"repeat_2500_baseline_v3_chunk_512\",\n      \"group\": \"paired_baseline_repeat_2500\",\n      \"role\": \"baseline_v3\",\n      \"prompt_kind\": \"repeat\",\n      \"repeat\": 2500,\n      \"target_prompt_tokens\": 7586,\n      \"prefill_chunk_tokens\": 512,\n      \"expected_prefill_chunks\": 15,\n      \"max_new_tokens\": 2,\n      \"graph_contract_version\": 3,\n      \"provider\": \"cuda\",\n      \"strict_ep\": true,\n      \"cuda_initialized\": true,\n      \"fallback_reason\": \"\",\n      \"variant\": \"fp16\",\n      \"activation_dtype\": \"float16\",\n      \"hash_verify_enabled\": true,\n      \"engine_init_ms\": 10646.666,\n      \"prompt_tokens\": 7586,\n      \"image_tokens\": 70,\n      \"text_prompt_tokens\": 7516,\n      \"generated_tokens\": 2,\n      \"prefill_chunks\": 15,\n      \"finish_reason\": \"max_new_tokens\",\n      \"tokens\": [\n        785,\n        2168\n      ],\n      \"tokens_sha256\": \"1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6\",\n      \"prefill_ms\": 144443.311,\n      \"decode_ms\": 41.855,\n      \"total_ms\": 144550.736,\n      \"wall_seconds\": 144.550736,\n      \"completed\": true,\n      \"error\": \"\",\n      \"gpu_memory\": {\n        \"sampler\": \"nvidia-smi memory.used\",\n        \"interval_ms\": 100,\n        \"samples\": 1551,\n        \"idle_before_mib\": 315,\n        \"peak_mib\": 11927,\n        \"post_mib\": 315,\n        \"sampler_error\": \"\"\n      }\n    },\n    {\n      \"id\": \"repeat_2500_baseline_v3_chunk_1024\",\n      \"group\": \"paired_baseline_repeat_2500\",\n      \"role\": \"baseline_v3\",\n      \"prompt_kind\": \"repeat\",\n      \"repeat\": 2500,\n      \"target_prompt_tokens\": 7586,\n      \"prefill_chunk_tokens\": 1024,\n      \"expected_prefill_chunks\": 8,\n      \"max_new_tokens\": 2,\n      \"graph_contract_version\": 3,\n      \"provider\": \"cuda\",\n      \"strict_ep\": true,\n      \"cuda_initialized\": true,\n      \"fallback_reason\": \"\",\n      \"variant\": \"fp16\",\n      \"activation_dtype\": \"float16\",\n      \"hash_verify_enabled\": true,\n      \"engine_init_ms\": 10616.467,\n      \"prompt_tokens\": 7586,\n      \"image_tokens\": 70,\n      \"text_prompt_tokens\": 7516,\n      \"generated_tokens\": 2,\n      \"prefill_chunks\": 8,\n      \"finish_reason\": \"max_new_tokens\",\n      \"tokens\": [\n        785,\n        2168\n      ],\n      \"tokens_sha256\": \"1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6\",\n      \"prefill_ms\": 177570.297,\n      \"decode_ms\": 42.399,\n      \"total_ms\": 177676.216,\n      \"wall_seconds\": 177.676216,\n      \"completed\": true,\n      \"error\": \"\",\n      \"gpu_memory\": {\n        \"sampler\": \"nvidia-smi memory.used\",\n        \"interval_ms\": 100,\n        \"samples\": 1884,\n        \"idle_before_mib\": 315,\n        \"peak_mib\": 11900,\n        \"post_mib\": 310,\n        \"sampler_error\": \"\"\n      }\n    }\n  ],\n  \"analysis\": {\n    \"paired_repeat_2500\": [\n      {\n        \"chunk_tokens\": 512,\n        \"baseline_case_id\": \"repeat_2500_baseline_v3_chunk_512\",\n        \"candidate_case_id\": \"repeat_2500_candidate_v4_chunk_512\",\n        \"baseline_total_ms\": 144550.736,\n        \"candidate_total_ms\": 49488.236,\n        \"speedup\": 2.9209110625806103,\n        \"tokens_equal\": true,\n        \"prompt_tokens_equal\": true,\n        \"baseline_peak_gpu_mib\": 11927,\n        \"candidate_peak_gpu_mib\": 11929,\n        \"candidate_faster\": true\n      },\n      {\n        \"chunk_tokens\": 1024,\n        \"baseline_case_id\": \"repeat_2500_baseline_v3_chunk_1024\",\n        \"candidate_case_id\": \"repeat_2500_candidate_v4_chunk_1024\",\n        \"baseline_total_ms\": 177676.216,\n        \"candidate_total_ms\": 54838.742,\n        \"speedup\": 3.23997614679053,\n        \"tokens_equal\": true,\n        \"prompt_tokens_equal\": true,\n        \"baseline_peak_gpu_mib\": 11900,\n        \"candidate_peak_gpu_mib\": 11853,\n        \"candidate_faster\": true\n      }\n    ],\n    \"v4_chunk_summaries\": [\n      {\n        \"prompt_kind\": \"repeat\",\n        \"repeat\": 2000,\n        \"target_prompt_tokens\": 6086,\n        \"points\": [\n          {\n            \"chunk_tokens\": 256,\n            \"case_id\": \"repeat_2000_candidate_v4_chunk_256\",\n            \"completed\": true,\n            \"total_ms\": 22883.975,\n            \"peak_gpu_mib\": 11924,\n            \"tokens\": [\n              785,\n              2168\n            ]\n          },\n          {\n            \"chunk_tokens\": 512,\n            \"case_id\": \"repeat_2000_candidate_v4_chunk_512\",\n            \"completed\": true,\n            \"total_ms\": 24690.059,\n            \"peak_gpu_mib\": 11930,\n            \"tokens\": [\n              785,\n              2168\n            ]\n          },\n          {\n            \"chunk_tokens\": 1024,\n            \"case_id\": \"repeat_2000_candidate_v4_chunk_1024\",\n            \"completed\": true,\n            \"total_ms\": 30042.176,\n            \"peak_gpu_mib\": 11869,\n            \"tokens\": [\n              785,\n              2168\n            ]\n          }\n        ],\n        \"fastest_chunk_tokens\": 256,\n        \"fastest_total_ms\": 22883.975,\n        \"slowest_chunk_tokens\": 1024,\n        \"slowest_total_ms\": 30042.176,\n        \"max_min_ratio\": 1.3128040910724645\n      },\n      {\n        \"prompt_kind\": \"repeat\",\n        \"repeat\": 2200,\n        \"target_prompt_tokens\": 6686,\n        \"points\": [\n          {\n            \"chunk_tokens\": 256,\n            \"case_id\": \"repeat_2200_candidate_v4_chunk_256\",\n            \"completed\": true,\n            \"total_ms\": 29885.536,\n            \"peak_gpu_mib\": 11945,\n            \"tokens\": [\n              785,\n              2168\n            ]\n          },\n          {\n            \"chunk_tokens\": 512,\n            \"case_id\": \"repeat_2200_candidate_v4_chunk_512\",\n            \"completed\": true,\n            \"total_ms\": 33042.666,\n            \"peak_gpu_mib\": 11923,\n            \"tokens\": [\n              785,\n              2168\n            ]\n          },\n          {\n            \"chunk_tokens\": 1024,\n            \"case_id\": \"repeat_2200_candidate_v4_chunk_1024\",\n            \"completed\": true,\n            \"total_ms\": 33631.863,\n            \"peak_gpu_mib\": 11847,\n            \"tokens\": [\n              785,\n              2168\n            ]\n          }\n        ],\n        \"fastest_chunk_tokens\": 256,\n        \"fastest_total_ms\": 29885.536,\n        \"slowest_chunk_tokens\": 1024,\n        \"slowest_total_ms\": 33631.863,\n        \"max_min_ratio\": 1.1253558577634344\n      },\n      {\n        \"prompt_kind\": \"repeat\",\n        \"repeat\": 2500,\n        \"target_prompt_tokens\": 7586,\n        \"points\": [\n          {\n            \"chunk_tokens\": 256,\n            \"case_id\": \"repeat_2500_candidate_v4_chunk_256\",\n            \"completed\": true,\n            \"total_ms\": 48194.558,\n            \"peak_gpu_mib\": 11946,\n            \"tokens\": [\n              785,\n              2168\n            ]\n          },\n          {\n            \"chunk_tokens\": 512,\n            \"case_id\": \"repeat_2500_candidate_v4_chunk_512\",\n            \"completed\": true,\n            \"total_ms\": 49488.236,\n            \"peak_gpu_mib\": 11929,\n            \"tokens\": [\n              785,\n              2168\n            ]\n          },\n          {\n            \"chunk_tokens\": 1024,\n            \"case_id\": \"repeat_2500_candidate_v4_chunk_1024\",\n            \"completed\": true,\n            \"total_ms\": 54838.742,\n            \"peak_gpu_mib\": 11853,\n            \"tokens\": [\n              785,\n              2168\n            ]\n          }\n        ],\n        \"fastest_chunk_tokens\": 256,\n        \"fastest_total_ms\": 48194.558,\n        \"slowest_chunk_tokens\": 1024,\n        \"slowest_total_ms\": 54838.742,\n        \"max_min_ratio\": 1.1378617062947232\n      },\n      {\n        \"prompt_kind\": \"exact_8190\",\n        \"repeat\": 2700,\n        \"target_prompt_tokens\": 8190,\n        \"points\": [\n          {\n            \"chunk_tokens\": 256,\n            \"case_id\": \"exact_8190_candidate_v4_chunk_256\",\n            \"completed\": true,\n            \"total_ms\": 63024.271,\n            \"peak_gpu_mib\": 11953,\n            \"tokens\": [\n              785,\n              2168\n            ]\n          },\n          {\n            \"chunk_tokens\": 512,\n            \"case_id\": \"exact_8190_candidate_v4_chunk_512\",\n            \"completed\": true,\n            \"total_ms\": 62579.808,\n            \"peak_gpu_mib\": 11933,\n            \"tokens\": [\n              785,\n              2168\n            ]\n          },\n          {\n            \"chunk_tokens\": 1024,\n            \"case_id\": \"exact_8190_candidate_v4_chunk_1024\",\n            \"completed\": true,\n            \"total_ms\": 99616.438,\n            \"peak_gpu_mib\": 11857,\n            \"tokens\": [\n              785,\n              2168\n            ]\n          }\n        ],\n        \"fastest_chunk_tokens\": 512,\n        \"fastest_total_ms\": 62579.808,\n        \"slowest_chunk_tokens\": 1024,\n        \"slowest_total_ms\": 99616.438,\n        \"max_min_ratio\": 1.5918303552481337\n      }\n    ],\n    \"v4_max_chunk_ratio\": 1.59183,\n    \"phase39_reference_tokens\": [\n      785,\n      2168\n    ],\n    \"phase47_reference_total_ms\": 94170,\n    \"phase39_reference_total_ms\": 188802.91,\n    \"only_repeat2500_chunks512_1024_have_fresh_v3_baseline\": true\n  },\n  \"gate_checks\": [\n    {\n      \"id\": \"published_4b_manifest_unchanged\",\n      \"passed\": true,\n      \"detail\": \"manifest_unchanged=true decoder_unchanged=true data_unchanged=true\"\n    },\n    {\n      \"id\": \"candidate_4b_artifact_matches_conversion_record\",\n      \"passed\": true,\n      \"detail\": \"source_bindings=true candidate_bindings=true record_sha=5b8a72ab20c3ea9acc5c947dac46c9b208c966d5806a047359b4d1bca02de016\"\n    },\n    {\n      \"id\": \"candidate_4b_artifact_unchanged_after_runs\",\n      \"passed\": true,\n      \"detail\": \"manifest_unchanged=true decoder_unchanged=true data_unchanged=true\"\n    },\n    {\n      \"id\": \"conversion_record_matches_frozen_phase47_sha\",\n      \"passed\": true,\n      \"detail\": \"record_sha=5b8a72ab20c3ea9acc5c947dac46c9b208c966d5806a047359b4d1bca02de016 bytes=5435\"\n    },\n    {\n      \"id\": \"fixture_matches_phase39_png\",\n      \"passed\": true,\n      \"detail\": \"fixture_sha=c5d4fa12c6cbdd8d6b005c2d1cce889ff589decfe3979760a34de2c5106beb3e\"\n    },\n    {\n      \"id\": \"v4_matrix_12_cases_completed\",\n      \"passed\": true,\n      \"detail\": \"completed=12/12\"\n    },\n    {\n      \"id\": \"v3_paired_baseline_2_cases_completed\",\n      \"passed\": true,\n      \"detail\": \"completed=2/2\"\n    },\n    {\n      \"id\": \"all_cases_cuda_strict_ep_hash_verified\",\n      \"passed\": true,\n      \"detail\": \"verified=true\"\n    },\n    {\n      \"id\": \"all_prompt_tokens_match_targets\",\n      \"passed\": true,\n      \"detail\": \"all_match=true\"\n    },\n    {\n      \"id\": \"all_prefill_chunks_match_target\",\n      \"passed\": true,\n      \"detail\": \"all_match=true\"\n    },\n    {\n      \"id\": \"standard_prompts_match_phase39_tokens\",\n      \"passed\": true,\n      \"detail\": \"tokens=[785 2168] all_match=true\"\n    },\n    {\n      \"id\": \"exact_8190_prompt_reaches_max_text_len_boundary\",\n      \"passed\": true,\n      \"detail\": \"exact_cases=3 prompt_plus_new=8192 max_text_len=8192\"\n    },\n    {\n      \"id\": \"exact_8190_tokens_equal_across_chunks\",\n      \"passed\": true,\n      \"detail\": \"cases=3 tokens_equal=true\"\n    },\n    {\n      \"id\": \"paired_repeat2500_chunk512_tokens_equal_and_candidate_faster\",\n      \"passed\": true,\n      \"detail\": \"tokens_equal=true prompt_equal=true speedup=2.921 baseline_ms=144550.736 candidate_ms=49488.236\"\n    },\n    {\n      \"id\": \"paired_repeat2500_chunk1024_tokens_equal_and_candidate_faster\",\n      \"passed\": true,\n      \"detail\": \"tokens_equal=true prompt_equal=true speedup=3.240 baseline_ms=177676.216 candidate_ms=54838.742\"\n    },\n    {\n      \"id\": \"all_cases_gpu_memory_sampled\",\n      \"passed\": true,\n      \"detail\": \"all_sampled=true\"\n    },\n    {\n      \"id\": \"v4_chunk_ratio_within_existing_3x_cliff_factor\",\n      \"passed\": true,\n      \"detail\": \"max_ratio=1.592 factor=3.0\"\n    }\n  ],\n  \"gate_all_passed\": true,\n  \"recommended\": true,\n  \"adopted\": false,\n  \"published_artifact_modified\": false,\n  \"production_default_changed\": false,\n  \"adoption_status\": \"coverage_evidence_only_candidate_not_published\",\n  \"limitations\": [\n    \"Published 4B manifest, decoder ONNX graph, external data, weights, thresholds, M6 golden values and Phase 1-47 frozen reports were not modified; contract v4 remains a repository-external candidate verified on this host, while the published manifest stays contract v3 and the candidate is not committed or adopted.\",\n    \"Single Windows x64 host with NVIDIA GeForce RTX 4070 Ti 12 GiB; each case runs once in a fresh subprocess, so timings are single-run observations and do not establish tail-latency quantiles, run-to-run jitter, or production throughput.\",\n    \"Coverage uses the canonical 96x64 fixture (70 image tokens), a single image, system_prompt empty, greedy max_new=2 and synthetic repeated-prefix prompts; it does not cover multi-image, multi-turn, video, long-output decode, task quality, batch\\u003e1, concurrent/multi-engine calls, CUDA Graph capture, or other platforms/providers.\",\n    \"The exact 8190-token prompt is synthetic: 2700 repetitions of the frozen prefix plus the fixed filler \\\" padding context now\\\" and the frozen suffix; actual prompt_tokens=8190 and 8190+2=8192 equals manifest max_text_len, but the token distribution is not natural text.\",\n    \"Fresh published v3 paired baselines are only measured at repeat 2500 chunks 512/1024; v3 chunk 256 at repeat 2500 and the Phase 47 v4 chunk 256 run are frozen historical references only, and repeat-2000/2200 and exact-8190 rows have no fresh v3 baseline in this phase.\",\n    \"Whole-device GPU memory is sampled with nvidia-smi memory.used at 100 ms and can miss sub-sample peaks; it is not process/adapter-attributed. Speedups are measured from child-reported total_ms including engine initialization within one subprocess.\",\n    \"The v4 chunk-ratio gate reuses the existing Phase 38/39 3x chunk-cliff factor without introducing a new accuracy or performance threshold; prompt/token checks assert exact greedy outputs [785,2168] for all repeated-prefix cases and token equality across chunks for the exact-8190 prompt.\",\n    \"No production default was changed (production_default_chunk_tokens=1024 remains), no candidate manifest rollout/adoption was performed, and the Phase 48 source manifest hashes vision/vlm, vision/qwen3vl and tools/vlm_m48 while excluding the self-referential checker package; historical manifests remain unchanged.\"\n  ]\n}\n"

func strictDecode(raw []byte, dst any) error {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(dst); err != nil {
		return fmt.Errorf("decode report: %w", err)
	}
	var extra any
	if err := dec.Decode(&extra); err != io.EOF {
		if err == nil {
			return errors.New("trailing JSON content after report")
		}
		return fmt.Errorf("trailing JSON content after report: %w", err)
	}
	return nil
}

func expectedReport() (report, error) {
	var exp report
	if err := strictDecode([]byte(expectedReportJSON), &exp); err != nil {
		return report{}, fmt.Errorf("decode embedded expected report: %w", err)
	}
	return exp, nil
}

func sha256Hex(b []byte) string {
	s := sha256.Sum256(b)
	return hex.EncodeToString(s[:])
}

func sha256File(path string) (string, int64, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", 0, err
	}
	defer func() { _ = f.Close() }()
	h := sha256.New()
	n, err := io.Copy(h, f)
	if err != nil {
		return "", 0, err
	}
	return hex.EncodeToString(h.Sum(nil)), n, nil
}

func intsSHA256(ids []int) string {
	if len(ids) == 0 {
		return sha256Hex(nil)
	}
	b := make([]byte, len(ids)*4)
	for i, v := range ids {
		binary.LittleEndian.PutUint32(b[i*4:], uint32(int32(v)))
	}
	return sha256Hex(b)
}

func validateReport(rep report) error {
	exp, err := expectedReport()
	if err != nil {
		return err
	}
	if rep.Schema != reportSchema || rep.ReportType != reportType || rep.RunnerPrefix != runnerPrefix {
		return errors.New("report schema/type/runner prefix mismatch")
	}
	if rep.AdoptionStatus != adoptionStatus {
		return fmt.Errorf("unexpected adoption status %q", rep.AdoptionStatus)
	}
	if !rep.GateAllPassed || !rep.Recommended || rep.Adopted || rep.PublishedArtifactModified || rep.ProductionDefaultChanged {
		return errors.New("report gate/adoption flags not in expected passed-candidate state")
	}
	if len(rep.GateChecks) != expectedGateCount {
		return fmt.Errorf("gate count=%d want %d", len(rep.GateChecks), expectedGateCount)
	}
	for i, id := range expectedGateIDs {
		if rep.GateChecks[i].ID != id {
			return fmt.Errorf("gate[%d] id=%q want %q", i, rep.GateChecks[i].ID, id)
		}
		if !rep.GateChecks[i].Passed || strings.TrimSpace(rep.GateChecks[i].Detail) == "" {
			return fmt.Errorf("gate %s not passed or missing detail", id)
		}
	}
	if len(rep.Cases) != expectedCaseCount {
		return fmt.Errorf("case count=%d want %d", len(rep.Cases), expectedCaseCount)
	}
	seenIDs := map[string]bool{}
	exactCases := make([]caseResult, 0, 3)
	for i, c := range rep.Cases {
		if seenIDs[c.ID] {
			return fmt.Errorf("duplicate case id %s", c.ID)
		}
		seenIDs[c.ID] = true
		if !c.Completed || c.Error != "" {
			return fmt.Errorf("case %s incomplete: %q", c.ID, c.Error)
		}
		if c.Provider != "cuda" || !c.StrictEP || !c.CUDAInitialized || c.FallbackReason != "" {
			return fmt.Errorf("case %s not strict CUDA: provider=%s strict=%v cuda=%v fallback=%q", c.ID, c.Provider, c.StrictEP, c.CUDAInitialized, c.FallbackReason)
		}
		if c.Variant != "fp16" || c.ActivationDType != "float16" || !c.HashVerifyEnabled {
			return fmt.Errorf("case %s variant/activation/hash mismatch", c.ID)
		}
		wantContract := 3
		if c.Role == "candidate_v4" {
			wantContract = 4
		}
		if c.GraphContractVersion != wantContract {
			return fmt.Errorf("case %s graph contract=%d want %d", c.ID, c.GraphContractVersion, wantContract)
		}
		if c.PromptTokens != c.TargetPromptTokens || c.PromptTokens <= 0 || c.ImageTokens <= 0 || c.TextPromptTokens <= 0 {
			return fmt.Errorf("case %s prompt token accounting mismatch", c.ID)
		}
		wantChunks := (c.PromptTokens + c.ChunkTokens - 1) / c.ChunkTokens
		if c.ExpectedChunks != wantChunks || c.PrefillChunks != wantChunks {
			return fmt.Errorf("case %s chunks=%d/%d want %d", c.ID, c.PrefillChunks, c.ExpectedChunks, wantChunks)
		}
		if c.MaxNewTokens != maxNewTokens || c.GeneratedTokens != maxNewTokens || len(c.Tokens) != maxNewTokens {
			return fmt.Errorf("case %s generated token count mismatch", c.ID)
		}
		if c.TokensSHA256 != intsSHA256(c.Tokens) {
			return fmt.Errorf("case %s tokens sha mismatch", c.ID)
		}
		if c.PromptKind == "repeat" {
			if !reflect.DeepEqual(c.Tokens, []int{phase39TokenA, phase39TokenB}) {
				return fmt.Errorf("case %s repeat-prefix tokens=%v want %v", c.ID, c.Tokens, []int{phase39TokenA, phase39TokenB})
			}
			if !map[int]bool{2000: true, 2200: true, 2500: true}[c.Repeat] || c.PromptTokens != 86+3*c.Repeat {
				return fmt.Errorf("case %s repeat prompt accounting mismatch", c.ID)
			}
		} else if c.Role == "candidate_v4" {
			if c.PromptKind != "exact_8190" || c.PromptTokens != exactPromptTokens ||
				c.PromptTokens+c.GeneratedTokens != maxTextLen || c.FinishReason != "max_new_tokens" {
				return fmt.Errorf("case %s exact-8190 boundary mismatch", c.ID)
			}
			exactCases = append(exactCases, c)
		} else {
			return fmt.Errorf("case %s has unexpected prompt kind %q", c.ID, c.PromptKind)
		}
		if c.GPUMemory.Sampler != "nvidia-smi memory.used" || c.GPUMemory.IntervalMS != 100 ||
			c.GPUMemory.Samples <= 0 || c.GPUMemory.PeakMiB <= 0 || c.GPUMemory.IdleBeforeMiB <= 0 ||
			c.GPUMemory.SamplerError != "" {
			return fmt.Errorf("case %s GPU memory sampling invalid", c.ID)
		}
		if c.TotalMS <= 0 || c.PrefillMS <= 0 || c.DecodeMS < 0 || c.WallSeconds <= 0 || c.EngineInitMS <= 0 {
			return fmt.Errorf("case %s timing fields invalid", c.ID)
		}
		if i == 0 && c.TokensSHA256 != intsSHA256([]int{785, 2168}) {
			return fmt.Errorf("unexpected first case token digest %s", c.TokensSHA256)
		}
	}
	if len(exactCases) != 3 {
		return fmt.Errorf("exact-8190 case count=%d want 3", len(exactCases))
	}
	for i := 1; i < len(exactCases); i++ {
		if !reflect.DeepEqual(exactCases[i].Tokens, exactCases[0].Tokens) {
			return fmt.Errorf("exact-8190 tokens differ across chunks")
		}
	}
	if len(rep.Analysis.Paired) != 2 {
		return fmt.Errorf("paired comparison count=%d want 2", len(rep.Analysis.Paired))
	}
	for i, p := range rep.Analysis.Paired {
		wantChunk := []int{512, 1024}[i]
		if p.ChunkTokens != wantChunk || !p.TokensEqual || !p.PromptTokensEqual || !p.CandidateFaster || p.Speedup <= 1.0 {
			return fmt.Errorf("paired comparison chunk=%d invalid", p.ChunkTokens)
		}
		if p.BaselineTotalMS <= 0 || p.CandidateTotalMS <= 0 || p.BaselinePeakMiB <= 0 || p.CandidatePeakMiB <= 0 {
			return fmt.Errorf("paired comparison chunk=%d values invalid", p.ChunkTokens)
		}
	}
	if len(rep.Analysis.ChunkSummaries) != 4 {
		return fmt.Errorf("chunk summary count=%d want 4", len(rep.Analysis.ChunkSummaries))
	}
	for _, s := range rep.Analysis.ChunkSummaries {
		if len(s.Points) != 3 {
			return fmt.Errorf("chunk summary points=%d want 3", len(s.Points))
		}
		for _, pt := range s.Points {
			if !pt.Completed || pt.TotalMS <= 0 || pt.PeakMiB <= 0 || len(pt.Tokens) != maxNewTokens {
				return fmt.Errorf("chunk summary point %s invalid", pt.CaseID)
			}
		}
		if s.FastestTotalMS <= 0 || s.SlowestTotalMS <= 0 || s.MaxMinRatio <= 0 || s.MaxMinRatio > chunkCliffFactor {
			return fmt.Errorf("chunk summary ratio invalid: %f", s.MaxMinRatio)
		}
	}
	if rep.Analysis.MaxChunkRatio <= 0 || rep.Analysis.MaxChunkRatio > chunkCliffFactor ||
		!rep.Analysis.OnlyPairedBaselines {
		return fmt.Errorf("analysis max chunk ratio or baseline scope invalid")
	}
	if len(rep.RuntimeSources) != 5 {
		return fmt.Errorf("runtime source count=%d want 5", len(rep.RuntimeSources))
	}
	for _, p := range []string{
		"vision/vlm/manifest.go", "vision/vlm/kv_cache.go", "vision/vlm/engine.go",
		"vision/qwen3vl/qwen3vl.go", "tools/vlm_m48/qwen3vl4blongctx/main.go",
	} {
		f, ok := rep.RuntimeSources[p]
		if !ok || len(f.SHA256) != 64 || f.Bytes <= 0 {
			return fmt.Errorf("runtime source %s missing or malformed", p)
		}
	}
	if rep.PublishedArtifact.Manifest.SHA256 != publishedManifestSHA || rep.PublishedArtifact.Manifest.Bytes != publishedManifestBytes ||
		rep.PublishedArtifact.Decoder.SHA256 != publishedDecoderSHA || rep.PublishedArtifact.Decoder.Bytes != publishedDecoderBytes ||
		rep.PublishedArtifact.DecoderData.SHA256 != publishedDataSHA || rep.PublishedArtifact.DecoderData.Bytes != publishedDataBytes ||
		rep.PublishedArtifact.GraphContractVersion != 3 || rep.PublishedArtifact.ActiveVariant != "fp16" ||
		rep.PublishedArtifact.Variant != "fp16" ||
		!rep.PublishedArtifact.ManifestUnchanged || !rep.PublishedArtifact.DecoderUnchanged || !rep.PublishedArtifact.DataUnchanged {
		return errors.New("published artifact evidence mismatch")
	}
	if rep.CandidateArtifact.Manifest.SHA256 != candidateManifestSHA || rep.CandidateArtifact.Manifest.Bytes != candidateManifestBytes ||
		rep.CandidateArtifact.Decoder.SHA256 != candidateDecoderSHA || rep.CandidateArtifact.Decoder.Bytes != candidateDecoderBytes ||
		rep.CandidateArtifact.DecoderData.SHA256 != publishedDataSHA || rep.CandidateArtifact.DecoderData.Bytes != publishedDataBytes ||
		rep.CandidateArtifact.GraphContractVersion != 4 || rep.CandidateArtifact.ActiveVariant != "fp16" ||
		rep.CandidateArtifact.Variant != "fp16" ||
		!rep.CandidateArtifact.ManifestUnchanged || !rep.CandidateArtifact.DecoderUnchanged || !rep.CandidateArtifact.DataUnchanged {
		return errors.New("candidate artifact evidence mismatch")
	}
	ev := rep.ConversionEvidence
	if ev.RecordSHA256 != conversionRecordSHA || ev.RecordBytes != conversionRecordBytes ||
		ev.Schema != conversionSchema || ev.Variant != "fp16" ||
		ev.GraphContractVersionIn != 3 || ev.GraphContractVersionOut != 4 ||
		!ev.SourceBindingsMatch || !ev.CandidateBindingsMatch || ev.PublishedArtifactModify ||
		ev.SourceManifestSHA256 != publishedManifestSHA || ev.SourceManifestBytes != publishedManifestBytes ||
		ev.SourceDecoderSHA256 != publishedDecoderSHA || ev.SourceDecoderBytes != publishedDecoderBytes ||
		ev.OutputManifestSHA256 != candidateManifestSHA || ev.OutputManifestBytes != candidateManifestBytes ||
		ev.OutputDecoderSHA256 != candidateDecoderSHA || ev.OutputDecoderBytes != candidateDecoderBytes ||
		ev.DecoderDataSHA256 != publishedDataSHA || ev.DecoderDataBytes != publishedDataBytes ||
		ev.OutputScatterNDNodes != 0 || ev.OutputDynamicKVNodes != 72 || ev.ConcatAxis != 2 {
		return errors.New("conversion evidence mismatch")
	}
	if rep.Config.ModelFamily != "qwen3-vl" || rep.Config.Variant != "fp16" || rep.Config.Precision != "fp16" ||
		rep.Config.GraphContractBaseline != 3 || rep.Config.GraphContractCandidate != 4 ||
		rep.Config.FixtureSHA256 != fixtureSHA || rep.Config.ExactPromptTokens != exactPromptTokens ||
		rep.Config.MaxNewTokens != maxNewTokens || rep.Config.MaxTextLen != maxTextLen ||
		rep.Config.SystemPrompt != "" || rep.Config.RunsPerCase != 1 || rep.Config.GPUIntervalMS != 100 ||
		!reflect.DeepEqual(rep.Config.RepeatMatrix, []int{2000, 2200, 2500}) ||
		!reflect.DeepEqual(rep.Config.ChunkTokens, []int{256, 512, 1024}) ||
		!reflect.DeepEqual(rep.Config.PairedBaselineChunks, []int{512, 1024}) {
		return errors.New("run config mismatch")
	}
	if rep.Reference.Phase39PromptTokens != phase39PiTokens ||
		!reflect.DeepEqual(rep.Reference.Phase39Tokens, []int{phase39TokenA, phase39TokenB}) ||
		rep.Reference.ProductionDefaultChunkToken != productionDefaultChunkSize ||
		rep.Reference.ProductionDefaultChanged ||
		rep.Reference.ExistingChunkCliffFactor != chunkCliffFactor {
		return errors.New("reference metadata mismatch")
	}
	if len(rep.Limitations) < 8 {
		return fmt.Errorf("limitations count=%d want >=8", len(rep.Limitations))
	}
	for i, l := range rep.Limitations {
		if strings.TrimSpace(l) == "" {
			return fmt.Errorf("limitation[%d] empty", i)
		}
	}
	if !reflect.DeepEqual(rep, exp) {
		return errors.New("report content does not match frozen Phase 48 expected report")
	}
	return nil
}

type manifestFile struct {
	SHA256 string `json:"sha256"`
	Bytes  int64  `json:"bytes"`
}

type manifestDoc struct {
	VLM struct {
		ModelFamily          string `json:"model_family"`
		ModelRevision        string `json:"model_revision"`
		WeightsSHA256        string `json:"weights_sha256"`
		GraphContractVersion any    `json:"graph_contract_version"`
		Quantization         struct {
			ActiveVariant string         `json:"active_variant"`
			Variants      map[string]any `json:"variants"`
		} `json:"quantization"`
		Files map[string]manifestFile `json:"files"`
	} `json:"vlm"`
}

func bindManifest(role, path string, artifact modelArtifact) error {
	raw, err := os.ReadFile(path)
	if err != nil {
		return fmt.Errorf("read %s manifest: %w", role, err)
	}
	sha := sha256Hex(raw)
	if sha != artifact.Manifest.SHA256 || int64(len(raw)) != artifact.Manifest.Bytes {
		return fmt.Errorf("%s manifest does not match report artifact hash/bytes", role)
	}
	return parseAndValidateManifest(role, raw, artifact)
}

func parseAndValidateManifest(role string, raw []byte, artifact modelArtifact) error {
	var m manifestDoc
	if err := json.Unmarshal(raw, &m); err != nil {
		return fmt.Errorf("parse %s manifest: %w", role, err)
	}
	if m.VLM.ModelFamily != "qwen3-vl" ||
		m.VLM.ModelRevision != "Qwen/Qwen3-VL-4B-Instruct@ebb281ec70b05090aa6165b016eac8ec08e71b17" ||
		m.VLM.WeightsSHA256 != "0b6fede7f8ae1facb47bac46b1e1e68189aa9a5dacce38a6ce12ddf0966d3209" {
		return fmt.Errorf("%s manifest source metadata mismatch", role)
	}
	if m.VLM.GraphContractVersion != float64(artifact.GraphContractVersion) {
		return fmt.Errorf("%s manifest graph_contract_version=%v want %d", role, m.VLM.GraphContractVersion, artifact.GraphContractVersion)
	}
	if m.VLM.Quantization.ActiveVariant != artifact.ActiveVariant {
		return fmt.Errorf("%s manifest active_variant=%q want %q", role, m.VLM.Quantization.ActiveVariant, artifact.ActiveVariant)
	}
	if _, ok := m.VLM.Quantization.Variants["fp16"]; !ok {
		return fmt.Errorf("%s manifest missing fp16 variant", role)
	}
	if role == "published-4b" {
		if _, ok := m.VLM.Quantization.Variants["fp32"]; ok {
			return errors.New("published 4B manifest unexpectedly has fp32 variant")
		}
	} else if _, ok := m.VLM.Quantization.Variants["fp32"]; ok {
		return errors.New("candidate 4B manifest unexpectedly has fp32 variant")
	}
	if _, ok := m.VLM.Quantization.Variants["int8-qdq"]; ok {
		return fmt.Errorf("%s manifest must not publish int8-qdq variant", role)
	}
	if artifact.DecoderRel != "fp16/decoder.onnx" || artifact.DecoderDataRel != "fp16/decoder.onnx.data" {
		return fmt.Errorf("%s report artifact decoder rel mismatch", role)
	}
	dec, ok := m.VLM.Files["fp16/decoder.onnx"]
	if !ok || dec.SHA256 != artifact.Decoder.SHA256 || dec.Bytes != artifact.Decoder.Bytes {
		return fmt.Errorf("%s manifest fp16 decoder entry mismatch", role)
	}
	data, ok := m.VLM.Files["fp16/decoder.onnx.data"]
	if !ok || data.SHA256 != artifact.DecoderData.SHA256 || data.Bytes != artifact.DecoderData.Bytes {
		return fmt.Errorf("%s manifest fp16 decoder data entry mismatch", role)
	}
	return nil
}

type conversionRecordDoc struct {
	Schema                  string `json:"schema"`
	Variant                 string `json:"variant"`
	GraphContractVersionIn  int    `json:"graph_contract_version_in"`
	GraphContractVersionOut int    `json:"graph_contract_version_out"`
	SourceManifestSHA256    string `json:"source_manifest_sha256"`
	SourceManifestBytes     int64  `json:"source_manifest_bytes"`
	OutputManifestSHA256    string `json:"output_manifest_sha256"`
	OutputManifestBytes     int64  `json:"output_manifest_bytes"`
	SourceDecoderSHA256     string `json:"source_decoder_sha256"`
	SourceDecoderBytes      int64  `json:"source_decoder_bytes"`
	OutputDecoderSHA256     string `json:"output_decoder_sha256"`
	OutputDecoderBytes      int64  `json:"output_decoder_bytes"`
	DecoderDataRel          string `json:"decoder_data_rel"`
	DecoderDataSHA256       string `json:"decoder_data_sha256"`
	DecoderDataBytes        int64  `json:"decoder_data_bytes"`
	OutputScatterNDNodes    int    `json:"output_scatternd_nodes"`
	OutputDynamicKVNodes    int    `json:"output_dynamic_kv_concat_nodes"`
	ConcatAxis              int    `json:"concat_axis"`
	PublishedArtifactModify bool   `json:"published_artifact_modified"`
	Transformation          string `json:"transformation"`
}

func bindConversionRecord(path string, rep report) error {
	raw, err := os.ReadFile(path)
	if err != nil {
		return fmt.Errorf("read conversion record: %w", err)
	}
	sha := sha256Hex(raw)
	if sha != conversionRecordSHA || int64(len(raw)) != conversionRecordBytes {
		return fmt.Errorf("conversion record sha/bytes=%s/%d want %s/%d", sha, len(raw), conversionRecordSHA, conversionRecordBytes)
	}
	var rec conversionRecordDoc
	if err := json.Unmarshal(raw, &rec); err != nil {
		return fmt.Errorf("parse conversion record: %w", err)
	}
	return validateConversionRecordDoc(rec, rep.ConversionEvidence)
}

func validateConversionRecordDoc(rec conversionRecordDoc, ev conversionEvidence) error {
	if rec.Schema != ev.Schema || rec.Variant != ev.Variant ||
		rec.GraphContractVersionIn != ev.GraphContractVersionIn || rec.GraphContractVersionOut != ev.GraphContractVersionOut ||
		rec.SourceManifestSHA256 != ev.SourceManifestSHA256 || rec.SourceManifestBytes != ev.SourceManifestBytes ||
		rec.OutputManifestSHA256 != ev.OutputManifestSHA256 || rec.OutputManifestBytes != ev.OutputManifestBytes ||
		rec.SourceDecoderSHA256 != ev.SourceDecoderSHA256 || rec.SourceDecoderBytes != ev.SourceDecoderBytes ||
		rec.OutputDecoderSHA256 != ev.OutputDecoderSHA256 || rec.OutputDecoderBytes != ev.OutputDecoderBytes ||
		rec.DecoderDataRel != ev.DecoderDataRel || rec.DecoderDataSHA256 != ev.DecoderDataSHA256 ||
		rec.DecoderDataBytes != ev.DecoderDataBytes || rec.OutputScatterNDNodes != ev.OutputScatterNDNodes ||
		rec.OutputDynamicKVNodes != ev.OutputDynamicKVNodes || rec.ConcatAxis != ev.ConcatAxis ||
		rec.PublishedArtifactModify != ev.PublishedArtifactModify || rec.Transformation != ev.Transformation {
		return errors.New("conversion record content does not match report conversion evidence")
	}
	return nil
}

type sourceManifestEntry struct {
	Path   string
	SHA256 string
}

func validateSourceManifest(path string, rep report, repoRoot string) error {
	raw, err := os.ReadFile(path)
	if err != nil {
		return fmt.Errorf("read source manifest: %w", err)
	}
	if !utf8.Valid(raw) {
		return errors.New("source manifest is not valid UTF-8")
	}
	text := strings.ReplaceAll(string(raw), "\r\n", "\n")
	lines := strings.Split(strings.TrimSuffix(text, "\n"), "\n")
	if len(lines) < 6 {
		return fmt.Errorf("source manifest too short: %d lines", len(lines))
	}
	if lines[0] != "# schema "+phase48SourceSchema || lines[1] != "# roots "+phase48SourceRoots || lines[2] != "# suffixes "+phase48SourceSuffix {
		return errors.New("source manifest header schema/roots/suffixes mismatch")
	}
	if !strings.HasPrefix(lines[3], "# aggregate_sha256 ") {
		return errors.New("source manifest aggregate header malformed")
	}
	agg := strings.TrimPrefix(lines[3], "# aggregate_sha256 ")
	if len(agg) != 64 {
		return fmt.Errorf("source manifest aggregate length=%d", len(agg))
	}
	if !strings.HasPrefix(lines[4], "# files ") {
		return errors.New("source manifest files header malformed")
	}
	parts := strings.Fields(strings.TrimPrefix(lines[4], "# files "))
	if len(parts) != 3 || parts[1] != "lines" {
		return fmt.Errorf("source manifest files header malformed: %q", lines[4])
	}
	fileCount, err := strconv.Atoi(parts[0])
	if err != nil || fileCount <= 0 {
		return fmt.Errorf("source manifest file count invalid: %q", parts[0])
	}
	manifestLines, err := strconv.Atoi(parts[2])
	if err != nil || manifestLines <= 0 {
		return fmt.Errorf("source manifest lines invalid: %q", parts[2])
	}
	entries := make([]sourceManifestEntry, 0, fileCount)
	perFile := make([]string, 0, fileCount)
	seen := map[string]bool{}
	totalLines := 0
	for i, line := range lines[5:] {
		fields := strings.SplitN(line, "  ", 2)
		if len(fields) != 2 || len(fields[0]) != 64 || fields[1] == "" {
			return fmt.Errorf("source manifest entry[%d] malformed: %q", i, line)
		}
		p := filepath.ToSlash(fields[1])
		if seen[p] {
			return fmt.Errorf("source manifest duplicate path %s", p)
		}
		if i > 0 && p < entries[len(entries)-1].Path {
			return fmt.Errorf("source manifest not sorted at %s", p)
		}
		seen[p] = true
		entries = append(entries, sourceManifestEntry{Path: p, SHA256: fields[0]})
		perFile = append(perFile, fields[0])
	}
	if len(entries) != fileCount {
		return fmt.Errorf("source manifest entries=%d header files=%d", len(entries), fileCount)
	}
	calcAgg := sha256Hex([]byte(strings.Join(perFile, "\n") + "\n"))
	if calcAgg != agg {
		return fmt.Errorf("source manifest aggregate=%s want %s", calcAgg, agg)
	}
	if agg != phase48SourceAggregate || fileCount != phase48SourceFiles || manifestLines != phase48SourceLines {
		return fmt.Errorf("source manifest aggregate/files/lines not frozen: aggregate=%s files=%d lines=%d", agg, fileCount, manifestLines)
	}
	for _, e := range entries {
		if strings.Contains(e.Path, "qwen3vl4blongctxcheck") {
			return fmt.Errorf("source manifest includes self-referential checker path %s", e.Path)
		}
		allowed := false
		for _, root := range strings.Split(phase48SourceRoots, ",") {
			if strings.HasPrefix(e.Path, root+"/") {
				allowed = true
			}
		}
		if !allowed || !strings.HasSuffix(e.Path, ".go") && !strings.HasSuffix(e.Path, ".py") {
			return fmt.Errorf("source manifest path outside roots/suffixes: %s", e.Path)
		}
	}
	byPath := map[string]string{}
	for _, e := range entries {
		byPath[e.Path] = e.SHA256
	}
	for p, h := range rep.RuntimeSources {
		if byPath[p] != h.SHA256 {
			return fmt.Errorf("source manifest runtime source %s sha=%s want %s", p, byPath[p], h.SHA256)
		}
	}
	for _, required := range []string{
		"vision/vlm/engine.go",
		"vision/qwen3vl/qwen3vl.go",
		"tools/vlm_m48/02_hash_sources.py",
		"tools/vlm_m48/qwen3vl4blongctx/main.go",
	} {
		if _, ok := byPath[required]; !ok {
			return fmt.Errorf("source manifest missing required path %s", required)
		}
	}
	if repoRoot != "" {
		for _, e := range entries {
			full := filepath.Join(repoRoot, filepath.FromSlash(e.Path))
			sha, _, err := sha256File(full)
			if err != nil {
				return fmt.Errorf("hash source file %s: %w", e.Path, err)
			}
			if sha != e.SHA256 {
				return fmt.Errorf("source file hash mismatch %s: got %s want %s", e.Path, sha, e.SHA256)
			}
			content, err := os.ReadFile(full)
			if err != nil {
				return fmt.Errorf("read source file %s: %w", e.Path, err)
			}
			totalLines += len(strings.Split(strings.TrimSuffix(strings.ReplaceAll(string(content), "\r\n", "\n"), "\n"), "\n"))
		}
		if totalLines != manifestLines {
			return fmt.Errorf("source manifest total lines=%d actual=%d", manifestLines, totalLines)
		}
	}
	return nil
}

func run(reportPath, expectedSHA, manifest4B, expectedManifest4BSHA, candidateManifest, expectedCandidateSHA, conversionRecord, sourceManifest, repoRoot string) error {
	if expectedSHA == "" {
		expectedSHA = reportSHA256
	}
	raw, err := os.ReadFile(reportPath)
	if err != nil {
		return fmt.Errorf("read report: %w", err)
	}
	if int64(len(raw)) != reportBytes {
		return fmt.Errorf("report bytes=%d want %d", len(raw), reportBytes)
	}
	sha := sha256Hex(raw)
	if sha != reportSHA256 {
		return fmt.Errorf("report sha256=%s want %s", sha, reportSHA256)
	}
	if sha != expectedSHA {
		return fmt.Errorf("report sha256=%s want expected %s", sha, expectedSHA)
	}
	var rep report
	if err := strictDecode(raw, &rep); err != nil {
		return err
	}
	if err := validateReport(rep); err != nil {
		return err
	}
	if manifest4B == "" && expectedManifest4BSHA != "" {
		return errors.New("expected 4b manifest sha provided without -manifest-4b")
	}
	if manifest4B != "" {
		if expectedManifest4BSHA == "" {
			expectedManifest4BSHA = publishedManifestSHA
		}
		if expectedManifest4BSHA != publishedManifestSHA {
			return fmt.Errorf("expected 4b manifest sha=%s want frozen %s", expectedManifest4BSHA, publishedManifestSHA)
		}
		if err := bindManifest("published-4b", manifest4B, rep.PublishedArtifact); err != nil {
			return err
		}
	}
	if candidateManifest == "" && expectedCandidateSHA != "" {
		return errors.New("expected candidate manifest sha provided without -candidate-manifest")
	}
	if candidateManifest != "" {
		if expectedCandidateSHA == "" {
			expectedCandidateSHA = candidateManifestSHA
		}
		if expectedCandidateSHA != candidateManifestSHA {
			return fmt.Errorf("expected candidate manifest sha=%s want frozen %s", expectedCandidateSHA, candidateManifestSHA)
		}
		if err := bindManifest("candidate-4b", candidateManifest, rep.CandidateArtifact); err != nil {
			return err
		}
	}
	if conversionRecord != "" {
		if err := bindConversionRecord(conversionRecord, rep); err != nil {
			return err
		}
	}
	if sourceManifest != "" {
		if err := validateSourceManifest(sourceManifest, rep, repoRoot); err != nil {
			return err
		}
	}
	fmt.Printf("OK schema=%s report_sha256=%s bytes=%d gate_all_passed=%v gates=%d/%d recommended=%v adopted=%v\n",
		rep.Schema, sha, len(raw), rep.GateAllPassed, len(rep.GateChecks), expectedGateCount, rep.Recommended, rep.Adopted)
	if manifest4B != "" {
		fmt.Printf("BOUND manifest_4b_sha256=%s active_variant=%s graph_contract=%d\n",
			rep.PublishedArtifact.Manifest.SHA256, rep.PublishedArtifact.ActiveVariant, rep.PublishedArtifact.GraphContractVersion)
	}
	if candidateManifest != "" {
		fmt.Printf("BOUND candidate_manifest_sha256=%s active_variant=%s graph_contract=%d\n",
			rep.CandidateArtifact.Manifest.SHA256, rep.CandidateArtifact.ActiveVariant, rep.CandidateArtifact.GraphContractVersion)
	}
	if conversionRecord != "" {
		fmt.Printf("BOUND conversion_record_sha256=%s variant=%s contract=%d->%d\n",
			rep.ConversionEvidence.RecordSHA256, rep.ConversionEvidence.Variant,
			rep.ConversionEvidence.GraphContractVersionIn, rep.ConversionEvidence.GraphContractVersionOut)
	}
	if sourceManifest != "" {
		fmt.Printf("BOUND source_manifest=%s schema=%s runtime_sources=%d\n",
			sourceManifest, phase48SourceSchema, len(rep.RuntimeSources))
	}
	return nil
}

func main() {
	reportPath := flag.String("report", defaultReportPath, "frozen Phase 48 report JSON")
	expectedSHA := flag.String("expected-sha256", reportSHA256, "expected report SHA-256")
	manifest4B := flag.String("manifest-4b", "", "published 4B manifest.json to bind")
	expectedManifest4BSHA := flag.String("expected-4b-manifest-sha256", "", "expected published 4B manifest SHA-256")
	candidateManifest := flag.String("candidate-manifest", "", "optional candidate 4B v4 manifest.json to bind")
	expectedCandidateSHA := flag.String("expected-candidate-manifest-sha256", "", "expected candidate manifest SHA-256")
	conversionRecord := flag.String("record-4b", "", "optional Phase 47 4B conversion record JSON to bind")
	sourceManifest := flag.String("source-manifest", "", "Phase 48 source manifest to verify")
	repoRoot := flag.String("repo-root", "", "repository root for source file re-hash verification")
	flag.Parse()
	if err := run(*reportPath, *expectedSHA, *manifest4B, *expectedManifest4BSHA, *candidateManifest, *expectedCandidateSHA, *conversionRecord, *sourceManifest, *repoRoot); err != nil {
		fmt.Fprintf(os.Stderr, "%s %v\n", checkerPrefix, err)
		os.Exit(1)
	}
}
