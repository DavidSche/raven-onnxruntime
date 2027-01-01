// Command wevisone2blongctxcheck validates the frozen Phase 49 WeVisOne-VL-2B
// contract-v4 long-context coverage report and optionally binds it to the
// published/candidate manifests, the Phase 47 2B conversion record and the
// Phase 49 source manifest.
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
	reportSchema           = "m49-wevisone-2b-v4-longctx-report-v1"
	reportType             = "vlm_m49_wevisone_2b_v4_long_context_coverage"
	runnerPrefix           = "wevisone2blongctx:"
	checkerPrefix          = "wevisone2blongctxcheck:"
	reportSHA256           = "117e7e338a60c4558da7bc239db9af98c3d3ce068c333863e4c2004f30c2bddc"
	reportBytes            = 61904
	reportPathDefault      = "tools/vlm_m49/out/long-context-v4-report.json"
	adoptionStatus         = "coverage_evidence_only_candidate_not_published"
	expectedGateCount      = 18
	expectedCaseCount      = 24
	expectedRuntimeSources = 9

	publishedManifestSHA   = "671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188"
	publishedManifestBytes = 19618
	publishedActiveVariant = "fp32"
	publishedDecoderSHA    = "bfae902a1697816119d5b47e5d264bf8f9dc9be14399159687bfe08e7561fa26"
	publishedDecoderBytes  = 540302
	publishedDataSHA       = "8f72a72ade75fee898d4c99305aff1aebcfe886277ca72befc709ce2f1935282"
	publishedDataBytes     = 3443949568

	candidateManifestSHA   = "1133cac0478182cc6d1d51f3b58f0a76a04030caa9a51f5f68a13d162ae10cd2"
	candidateManifestBytes = 19185
	candidateActiveVariant = "fp16"
	candidateDecoderSHA    = "80ab094c3373bbfa0e563f941d38219282443e111dd759c9dac614c529e5d21a"
	candidateDecoderBytes  = 540786

	conversionRecordSHA   = "4f743db3cb8a74db6d602e0ba8c9f5174352c762068a4acc0023e5ce808792b6"
	conversionRecordBytes = 4638
	conversionSchema      = "m47-dynamic-kv-graph-conversion-v1"

	fixtureSHA          = "c5d4fa12c6cbdd8d6b005c2d1cce889ff589decfe3979760a34de2c5106beb3e"
	chunkCliffFactor    = 3.0
	coordTokenMinID     = 151669
	coordTokenMaxID     = 152669
	coordTokenMaxDelta  = 2
	expectedImageTokens = 20
	maxNewTokens        = 2
	maxTextLen          = 8192
	promptBaseTokens    = 47
	promptStepTokens    = 3
	exactPromptRepeat   = 2713
	exactPromptCount    = 8190
	longPrefix          = "benchmark context token "
	longSuffix          = "What is in this image?"
	exactPromptSuffix   = "What is in this image? Please answer briefly."
	systemPrompt        = "You are a helpful assistant."

	phase49SourceSchema    = "phase49-wevisone2b-v4-longctx-source-manifest-v1"
	phase49SourceRoots     = "vision/vlm,vision/wevisone,tools/vlm_m49"
	phase49SourceSuffix    = ".go,.py"
	phase49SourceAggregate = "81bf6f104294848eaf9fbd9febe8f610c4aa3b9bb9f87aa0d5898989814c0a9c"
	phase49SourceFiles     = 85
	phase49SourceLines     = 27296
)

var (
	standardChunks  = []int{256, 512, 1024}
	repeatMatrix    = []int{1000, 2000, 2500}
	roleOrder       = []string{"baseline_v3", "candidate_v4"}
	expectedGateIDs = []string{
		"published_2b_manifest_unchanged",
		"candidate_2b_artifact_matches_conversion_record",
		"candidate_2b_artifact_unchanged_after_runs",
		"conversion_record_matches_frozen_phase47_sha",
		"fixture_matches_phase39_png",
		"all_24_cases_completed",
		"all_cases_cuda_strict_ep_hash_verified",
		"all_prompt_tokens_match_targets",
		"all_prefill_chunks_match_target",
		"all_prompt_token_accounting_matches",
		"repeat_tokens_stable_across_chunks_and_close_across_roles",
		"exact_8190_prompt_reaches_max_text_len_boundary",
		"exact_8190_tokens_stable_across_chunks_and_close_across_roles",
		"paired_all_12_rows_token_parity_and_candidate_faster",
		"paired_all_12_rows_speedup_above_1",
		"all_cases_gpu_memory_sampled",
		"v4_chunk_ratio_within_existing_3x_cliff_factor",
		"v3_baseline_chunk_ratio_within_existing_3x_cliff_factor",
	}
	expectedRuntimeSourcePaths = []string{
		"vision/vlm/manifest.go", "vision/vlm/kv_cache.go", "vision/vlm/engine.go",
		"vision/vlm/tokenizer/tokenizer.go", "vision/vlm/tokenizer/expand.go",
		"vision/wevisone/engine.go", "vision/wevisone/chat.go", "vision/wevisone/eval.go",
		"tools/vlm_m49/wevisone2blongctx/main.go",
	}
)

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
	PromptKind         string  `json:"prompt_kind"`
	Repeat             int     `json:"repeat"`
	TargetPromptTokens int     `json:"target_prompt_tokens"`
	ChunkTokens        int     `json:"chunk_tokens"`
	BaselineID         string  `json:"baseline_case_id"`
	CandidateID        string  `json:"candidate_case_id"`
	BaselineTotalMS    float64 `json:"baseline_total_ms"`
	CandidateTotalMS   float64 `json:"candidate_total_ms"`
	Speedup            float64 `json:"speedup"`
	TokensClose        bool    `json:"tokens_close"`
	TokensEqual        bool    `json:"tokens_equal"`
	PromptTokensEqual  bool    `json:"prompt_tokens_equal"`
	ImageTokensEqual   bool    `json:"image_tokens_equal"`
	BaselinePeakMiB    int     `json:"baseline_peak_gpu_mib"`
	CandidatePeakMiB   int     `json:"candidate_peak_gpu_mib"`
	CandidateFaster    bool    `json:"candidate_faster"`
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
	Paired           []pairedComparison `json:"paired"`
	ChunkSummariesV4 []chunkSummary     `json:"v4_chunk_summaries"`
	ChunkSummariesV3 []chunkSummary     `json:"v3_chunk_summaries"`
	MaxChunkRatioV4  float64            `json:"v4_max_chunk_ratio"`
	MaxChunkRatioV3  float64            `json:"v3_max_chunk_ratio"`
}

type phaseReference struct {
	Phase47ConversionRecordSHA  string  `json:"phase47_2b_conversion_record_sha256"`
	Phase47OutputDynamicKVNodes int     `json:"phase47_output_dynamic_kv_concat_nodes"`
	Phase47OutputScatterNDNodes int     `json:"phase47_output_scatternd_nodes"`
	ExistingChunkCliffFactor    float64 `json:"existing_chunk_cliff_factor"`
	ProductionDefaultChunkToken int     `json:"production_default_chunk_tokens"`
	ProductionDefaultChanged    bool    `json:"production_default_changed"`
	Phase39ReferenceAvailable   bool    `json:"phase39_2b_longctx_reference_available"`
}

type runConfig struct {
	ModelFamily            string   `json:"model_family"`
	ModelRevision          string   `json:"model_revision"`
	WeightsSHA256          string   `json:"weights_sha256"`
	Variant                string   `json:"variant"`
	Precision              string   `json:"precision"`
	ThresholdVersion       string   `json:"threshold_version"`
	GraphContractBaseline  int      `json:"graph_contract_baseline"`
	GraphContractCandidate int      `json:"graph_contract_candidate"`
	PublishedActiveVariant string   `json:"published_active_variant"`
	CandidateActiveVariant string   `json:"candidate_active_variant"`
	FixtureName            string   `json:"fixture_name"`
	FixtureSHA256          string   `json:"fixture_sha256"`
	PromptPrefix           string   `json:"prompt_prefix"`
	PromptSuffix           string   `json:"prompt_suffix"`
	ExactPromptSuffix      string   `json:"exact_prompt_suffix"`
	ExactPromptRepeat      int      `json:"exact_prompt_repeat"`
	ExactPromptTokens      int      `json:"exact_prompt_tokens"`
	PromptBaseTokens       int      `json:"prompt_base_tokens"`
	PromptStepTokens       int      `json:"prompt_step_tokens"`
	ExpectedImageTokens    int      `json:"expected_image_tokens"`
	RepeatMatrix           []int    `json:"repeat_matrix"`
	ChunkTokens            []int    `json:"chunk_tokens"`
	Roles                  []string `json:"roles"`
	RunsPerCase            int      `json:"runs_per_case"`
	MaxNewTokens           int      `json:"max_new_tokens"`
	MaxTextLen             int      `json:"max_text_len"`
	SystemPrompt           string   `json:"system_prompt"`
	GPUIntervalMS          int      `json:"gpu_sample_interval_ms"`
	CoordTokenMinID        int      `json:"coord_token_min_id"`
	CoordTokenMaxID        int      `json:"coord_token_max_id"`
	CoordTokenMaxDelta     int      `json:"coord_token_max_delta"`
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

const expectedReportJSON = `{
  "schema": "m49-wevisone-2b-v4-longctx-report-v1",
  "report_type": "vlm_m49_wevisone_2b_v4_long_context_coverage",
  "generated_at": "2027-01-01T05:17:57Z",
  "runner_prefix": "wevisone2blongctx:",
  "method": "Live Go vision/vlm + vision/wevisone runtime on one Windows x64 host (NVIDIA GeForce RTX 4070 Ti 12 GiB, ONNX Runtime 1.32.0 CUDA EP require_gpu strict) with one independent child subprocess per case, fresh engine per case, greedy max_new=2, default WeVisOne system prompt, max_text_len=8192; candidate graph contract v4 from the repository-external Phase 47 conversion with manifest/decoder/data/conversion-record SHA binding, fresh published contract-v3 paired baseline for all 12 prompt/chunk rows, repeat-1000/2000/2500 chunk sweeps 256/512/1024, exact 8190-token prompt via 2713 repeated prefix plus fixed suffix for chunks 256/512/1024, whole-device nvidia-smi memory.used sampled at 100 ms, single run per case; no production default change.",
  "host": {
    "os": "windows",
    "arch": "amd64",
    "logical_cpus": 24,
    "go_version": "go1.26.2",
    "gpu_name": "NVIDIA GeForce RTX 4070 Ti",
    "gpu_total_memory_mib": 12282,
    "gpu_driver_version": "621.47"
  },
  "config": {
    "model_family": "wevisone-vl",
    "model_revision": "tencent/WeVisOne-VL-2B@fcf8c8ca7fa481b514005ef591c8b72bed39618a",
    "weights_sha256": "5a843ab41b29946a712608a8f27e04149c5923d979d93973dac14ca4565f5f9e",
    "variant": "fp16",
    "precision": "fp16",
    "threshold_version": "m4-fp16-thresholds-v2",
    "graph_contract_baseline": 3,
    "graph_contract_candidate": 4,
    "published_active_variant": "fp32",
    "candidate_active_variant": "fp16",
    "fixture_name": "small_96x64",
    "fixture_sha256": "c5d4fa12c6cbdd8d6b005c2d1cce889ff589decfe3979760a34de2c5106beb3e",
    "prompt_prefix": "benchmark context token ",
    "prompt_suffix": "What is in this image?",
    "exact_prompt_suffix": "What is in this image? Please answer briefly.",
    "exact_prompt_repeat": 2713,
    "exact_prompt_tokens": 8190,
    "prompt_base_tokens": 47,
    "prompt_step_tokens": 3,
    "expected_image_tokens": 20,
    "repeat_matrix": [
      1000,
      2000,
      2500
    ],
    "chunk_tokens": [
      256,
      512,
      1024
    ],
    "roles": [
      "baseline_v3",
      "candidate_v4"
    ],
    "runs_per_case": 1,
    "max_new_tokens": 2,
    "max_text_len": 8192,
    "system_prompt": "You are a helpful assistant.",
    "gpu_sample_interval_ms": 100,
    "coord_token_min_id": 151669,
    "coord_token_max_id": 152669,
    "coord_token_max_delta": 2
  },
  "published_artifact": {
    "model_dir": "models/vlm/wevisone-vl-2b-onnx",
    "manifest": {
      "sha256": "671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188",
      "bytes": 19618
    },
    "active_variant": "fp32",
    "variant": "fp16",
    "decoder_rel": "fp16/decoder.onnx",
    "decoder": {
      "sha256": "bfae902a1697816119d5b47e5d264bf8f9dc9be14399159687bfe08e7561fa26",
      "bytes": 540302
    },
    "decoder_data_rel": "fp16/decoder.onnx.data",
    "decoder_data": {
      "sha256": "8f72a72ade75fee898d4c99305aff1aebcfe886277ca72befc709ce2f1935282",
      "bytes": 3443949568
    },
    "graph_contract_version": 3,
    "manifest_unchanged": true,
    "decoder_unchanged": true,
    "data_unchanged": true
  },
  "candidate_artifact": {
    "model_dir": "../_vlm_m47/2b-v4",
    "manifest": {
      "sha256": "1133cac0478182cc6d1d51f3b58f0a76a04030caa9a51f5f68a13d162ae10cd2",
      "bytes": 19185
    },
    "active_variant": "fp16",
    "variant": "fp16",
    "decoder_rel": "fp16/decoder.onnx",
    "decoder": {
      "sha256": "80ab094c3373bbfa0e563f941d38219282443e111dd759c9dac614c529e5d21a",
      "bytes": 540786
    },
    "decoder_data_rel": "fp16/decoder.onnx.data",
    "decoder_data": {
      "sha256": "8f72a72ade75fee898d4c99305aff1aebcfe886277ca72befc709ce2f1935282",
      "bytes": 3443949568
    },
    "graph_contract_version": 4,
    "manifest_unchanged": true,
    "decoder_unchanged": true,
    "data_unchanged": true
  },
  "conversion_evidence": {
    "record_sha256": "4f743db3cb8a74db6d602e0ba8c9f5174352c762068a4acc0023e5ce808792b6",
    "record_bytes": 4638,
    "schema": "m47-dynamic-kv-graph-conversion-v1",
    "variant": "fp16",
    "graph_contract_version_in": 3,
    "graph_contract_version_out": 4,
    "source_manifest_sha256": "671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188",
    "source_manifest_bytes": 19618,
    "output_manifest_sha256": "1133cac0478182cc6d1d51f3b58f0a76a04030caa9a51f5f68a13d162ae10cd2",
    "output_manifest_bytes": 19185,
    "source_decoder_sha256": "bfae902a1697816119d5b47e5d264bf8f9dc9be14399159687bfe08e7561fa26",
    "source_decoder_bytes": 540302,
    "output_decoder_sha256": "80ab094c3373bbfa0e563f941d38219282443e111dd759c9dac614c529e5d21a",
    "output_decoder_bytes": 540786,
    "decoder_data_rel": "fp16/decoder.onnx.data",
    "decoder_data_sha256": "8f72a72ade75fee898d4c99305aff1aebcfe886277ca72befc709ce2f1935282",
    "decoder_data_bytes": 3443949568,
    "output_scatternd_nodes": 0,
    "output_dynamic_kv_concat_nodes": 56,
    "concat_axis": 2,
    "transformation": "ScatterND(past, shared_indices, updates) -\u003e Concat(past, updates, axis=2); prune dead index-generation nodes; annotate past_len/present_len/mask_len",
    "published_artifact_modified": false,
    "source_bindings_match": true,
    "candidate_bindings_match": true
  },
  "runtime_sources": {
    "tools/vlm_m49/wevisone2blongctx/main.go": {
      "sha256": "72eb63fcab7c61c7b87da4c8684a8e01f86db04158c868aaee988802cad75685",
      "bytes": 59425
    },
    "vision/vlm/engine.go": {
      "sha256": "7e76b5a01773a96987846042d8d984a781f380e764f514e5e979960fae1101b3",
      "bytes": 48146
    },
    "vision/vlm/kv_cache.go": {
      "sha256": "1974cb986254a0833762e08113e321defbd8c1e7e8e3801ad93217d8ab986d3d",
      "bytes": 14525
    },
    "vision/vlm/manifest.go": {
      "sha256": "23707153623b54cc3d27aaa981b866ec44b71b1a1bb6356f92db4ab0be92405a",
      "bytes": 39340
    },
    "vision/vlm/tokenizer/expand.go": {
      "sha256": "2ead0d5ecf88cf7c09f0d750261597dc259dd80cd96e54f4cebc63d923d12730",
      "bytes": 3089
    },
    "vision/vlm/tokenizer/tokenizer.go": {
      "sha256": "a45c22da0380d1c57503376cedd2c72cd34e83452c1d2d6c4326371460d28116",
      "bytes": 18741
    },
    "vision/wevisone/chat.go": {
      "sha256": "df00a303017c58d51e9f941f3db2cb7f81f182d6294766a169f115511f8abe37",
      "bytes": 2147
    },
    "vision/wevisone/engine.go": {
      "sha256": "c21639e3bb3531037ee313fa28727255f354a194742c7ea15a4a4eb4c0054e02",
      "bytes": 9740
    },
    "vision/wevisone/eval.go": {
      "sha256": "3ff6a55cc2b62578556d08571ea301bcd7b65a9db34c334b84c17220ce4f8578",
      "bytes": 1560
    }
  },
  "reference": {
    "phase47_2b_conversion_record_sha256": "4f743db3cb8a74db6d602e0ba8c9f5174352c762068a4acc0023e5ce808792b6",
    "phase47_output_dynamic_kv_concat_nodes": 56,
    "phase47_output_scatternd_nodes": 0,
    "existing_chunk_cliff_factor": 3,
    "production_default_chunk_tokens": 1024,
    "production_default_changed": false,
    "phase39_2b_longctx_reference_available": false
  },
  "cases": [
    {
      "id": "repeat_1000_baseline_v3_chunk_256",
      "group": "repeat_1000",
      "role": "baseline_v3",
      "prompt_kind": "repeat",
      "repeat": 1000,
      "target_prompt_tokens": 3047,
      "prefill_chunk_tokens": 256,
      "expected_prefill_chunks": 12,
      "max_new_tokens": 2,
      "graph_contract_version": 3,
      "provider": "cuda",
      "strict_ep": true,
      "cuda_initialized": true,
      "fallback_reason": "",
      "variant": "fp16",
      "activation_dtype": "float16",
      "hash_verify_enabled": true,
      "engine_init_ms": 12135.525,
      "prompt_tokens": 3047,
      "image_tokens": 20,
      "text_prompt_tokens": 3027,
      "generated_tokens": 2,
      "prefill_chunks": 12,
      "finish_reason": "max_new_tokens",
      "tokens": [
        785,
        2168
      ],
      "tokens_sha256": "1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6",
      "prefill_ms": 780.191,
      "decode_ms": 21.862,
      "total_ms": 837.61,
      "wall_seconds": 0.83761,
      "completed": true,
      "error": "",
      "gpu_memory": {
        "sampler": "nvidia-smi memory.used",
        "interval_ms": 100,
        "samples": 130,
        "idle_before_mib": 437,
        "peak_mib": 5644,
        "post_mib": 437,
        "sampler_error": ""
      }
    },
    {
      "id": "repeat_1000_baseline_v3_chunk_512",
      "group": "repeat_1000",
      "role": "baseline_v3",
      "prompt_kind": "repeat",
      "repeat": 1000,
      "target_prompt_tokens": 3047,
      "prefill_chunk_tokens": 512,
      "expected_prefill_chunks": 6,
      "max_new_tokens": 2,
      "graph_contract_version": 3,
      "provider": "cuda",
      "strict_ep": true,
      "cuda_initialized": true,
      "fallback_reason": "",
      "variant": "fp16",
      "activation_dtype": "float16",
      "hash_verify_enabled": true,
      "engine_init_ms": 12118.489,
      "prompt_tokens": 3047,
      "image_tokens": 20,
      "text_prompt_tokens": 3027,
      "generated_tokens": 2,
      "prefill_chunks": 6,
      "finish_reason": "max_new_tokens",
      "tokens": [
        785,
        2168
      ],
      "tokens_sha256": "1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6",
      "prefill_ms": 708.906,
      "decode_ms": 22.791,
      "total_ms": 768.702,
      "wall_seconds": 0.768702,
      "completed": true,
      "error": "",
      "gpu_memory": {
        "sampler": "nvidia-smi memory.used",
        "interval_ms": 100,
        "samples": 130,
        "idle_before_mib": 437,
        "peak_mib": 5863,
        "post_mib": 436,
        "sampler_error": ""
      }
    },
    {
      "id": "repeat_1000_baseline_v3_chunk_1024",
      "group": "repeat_1000",
      "role": "baseline_v3",
      "prompt_kind": "repeat",
      "repeat": 1000,
      "target_prompt_tokens": 3047,
      "prefill_chunk_tokens": 1024,
      "expected_prefill_chunks": 3,
      "max_new_tokens": 2,
      "graph_contract_version": 3,
      "provider": "cuda",
      "strict_ep": true,
      "cuda_initialized": true,
      "fallback_reason": "",
      "variant": "fp16",
      "activation_dtype": "float16",
      "hash_verify_enabled": true,
      "engine_init_ms": 12044.621,
      "prompt_tokens": 3047,
      "image_tokens": 20,
      "text_prompt_tokens": 3027,
      "generated_tokens": 2,
      "prefill_chunks": 3,
      "finish_reason": "max_new_tokens",
      "tokens": [
        785,
        2168
      ],
      "tokens_sha256": "1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6",
      "prefill_ms": 676.335,
      "decode_ms": 22.753,
      "total_ms": 735.489,
      "wall_seconds": 0.735489,
      "completed": true,
      "error": "",
      "gpu_memory": {
        "sampler": "nvidia-smi memory.used",
        "interval_ms": 100,
        "samples": 129,
        "idle_before_mib": 436,
        "peak_mib": 6321,
        "post_mib": 436,
        "sampler_error": ""
      }
    },
    {
      "id": "repeat_2000_baseline_v3_chunk_256",
      "group": "repeat_2000",
      "role": "baseline_v3",
      "prompt_kind": "repeat",
      "repeat": 2000,
      "target_prompt_tokens": 6047,
      "prefill_chunk_tokens": 256,
      "expected_prefill_chunks": 24,
      "max_new_tokens": 2,
      "graph_contract_version": 3,
      "provider": "cuda",
      "strict_ep": true,
      "cuda_initialized": true,
      "fallback_reason": "",
      "variant": "fp16",
      "activation_dtype": "float16",
      "hash_verify_enabled": true,
      "engine_init_ms": 12311.683,
      "prompt_tokens": 6047,
      "image_tokens": 20,
      "text_prompt_tokens": 6027,
      "generated_tokens": 2,
      "prefill_chunks": 24,
      "finish_reason": "max_new_tokens",
      "tokens": [
        785,
        2168
      ],
      "tokens_sha256": "1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6",
      "prefill_ms": 2209.127,
      "decode_ms": 24.3,
      "total_ms": 2279.639,
      "wall_seconds": 2.279639,
      "completed": true,
      "error": "",
      "gpu_memory": {
        "sampler": "nvidia-smi memory.used",
        "interval_ms": 100,
        "samples": 147,
        "idle_before_mib": 436,
        "peak_mib": 6377,
        "post_mib": 436,
        "sampler_error": ""
      }
    },
    {
      "id": "repeat_2000_baseline_v3_chunk_512",
      "group": "repeat_2000",
      "role": "baseline_v3",
      "prompt_kind": "repeat",
      "repeat": 2000,
      "target_prompt_tokens": 6047,
      "prefill_chunk_tokens": 512,
      "expected_prefill_chunks": 12,
      "max_new_tokens": 2,
      "graph_contract_version": 3,
      "provider": "cuda",
      "strict_ep": true,
      "cuda_initialized": true,
      "fallback_reason": "",
      "variant": "fp16",
      "activation_dtype": "float16",
      "hash_verify_enabled": true,
      "engine_init_ms": 12285.201,
      "prompt_tokens": 6047,
      "image_tokens": 20,
      "text_prompt_tokens": 6027,
      "generated_tokens": 2,
      "prefill_chunks": 12,
      "finish_reason": "max_new_tokens",
      "tokens": [
        785,
        2168
      ],
      "tokens_sha256": "1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6",
      "prefill_ms": 1995.721,
      "decode_ms": 31.445,
      "total_ms": 2074.196,
      "wall_seconds": 2.074196,
      "completed": true,
      "error": "",
      "gpu_memory": {
        "sampler": "nvidia-smi memory.used",
        "interval_ms": 100,
        "samples": 144,
        "idle_before_mib": 436,
        "peak_mib": 6685,
        "post_mib": 436,
        "sampler_error": ""
      }
    },
    {
      "id": "repeat_2000_baseline_v3_chunk_1024",
      "group": "repeat_2000",
      "role": "baseline_v3",
      "prompt_kind": "repeat",
      "repeat": 2000,
      "target_prompt_tokens": 6047,
      "prefill_chunk_tokens": 1024,
      "expected_prefill_chunks": 6,
      "max_new_tokens": 2,
      "graph_contract_version": 3,
      "provider": "cuda",
      "strict_ep": true,
      "cuda_initialized": true,
      "fallback_reason": "",
      "variant": "fp16",
      "activation_dtype": "float16",
      "hash_verify_enabled": true,
      "engine_init_ms": 12315.481,
      "prompt_tokens": 6047,
      "image_tokens": 20,
      "text_prompt_tokens": 6027,
      "generated_tokens": 2,
      "prefill_chunks": 6,
      "finish_reason": "max_new_tokens",
      "tokens": [
        785,
        2168
      ],
      "tokens_sha256": "1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6",
      "prefill_ms": 1909.559,
      "decode_ms": 25.015,
      "total_ms": 1981.875,
      "wall_seconds": 1.981875,
      "completed": true,
      "error": "",
      "gpu_memory": {
        "sampler": "nvidia-smi memory.used",
        "interval_ms": 100,
        "samples": 144,
        "idle_before_mib": 436,
        "peak_mib": 7275,
        "post_mib": 436,
        "sampler_error": ""
      }
    },
    {
      "id": "repeat_2500_baseline_v3_chunk_256",
      "group": "repeat_2500",
      "role": "baseline_v3",
      "prompt_kind": "repeat",
      "repeat": 2500,
      "target_prompt_tokens": 7547,
      "prefill_chunk_tokens": 256,
      "expected_prefill_chunks": 30,
      "max_new_tokens": 2,
      "graph_contract_version": 3,
      "provider": "cuda",
      "strict_ep": true,
      "cuda_initialized": true,
      "fallback_reason": "",
      "variant": "fp16",
      "activation_dtype": "float16",
      "hash_verify_enabled": true,
      "engine_init_ms": 12422.699,
      "prompt_tokens": 7547,
      "image_tokens": 20,
      "text_prompt_tokens": 7527,
      "generated_tokens": 2,
      "prefill_chunks": 30,
      "finish_reason": "max_new_tokens",
      "tokens": [
        1986,
        2168
      ],
      "tokens_sha256": "6d22c74381bd2e1dd87a3529659c6f7be6bcec05aa5cf7f347fcb95965eb18d6",
      "prefill_ms": 3167.902,
      "decode_ms": 27.163,
      "total_ms": 3245.076,
      "wall_seconds": 3.245076,
      "completed": true,
      "error": "",
      "gpu_memory": {
        "sampler": "nvidia-smi memory.used",
        "interval_ms": 100,
        "samples": 157,
        "idle_before_mib": 436,
        "peak_mib": 6903,
        "post_mib": 436,
        "sampler_error": ""
      }
    },
    {
      "id": "repeat_2500_baseline_v3_chunk_512",
      "group": "repeat_2500",
      "role": "baseline_v3",
      "prompt_kind": "repeat",
      "repeat": 2500,
      "target_prompt_tokens": 7547,
      "prefill_chunk_tokens": 512,
      "expected_prefill_chunks": 15,
      "max_new_tokens": 2,
      "graph_contract_version": 3,
      "provider": "cuda",
      "strict_ep": true,
      "cuda_initialized": true,
      "fallback_reason": "",
      "variant": "fp16",
      "activation_dtype": "float16",
      "hash_verify_enabled": true,
      "engine_init_ms": 12265.202,
      "prompt_tokens": 7547,
      "image_tokens": 20,
      "text_prompt_tokens": 7527,
      "generated_tokens": 2,
      "prefill_chunks": 15,
      "finish_reason": "max_new_tokens",
      "tokens": [
        1986,
        2168
      ],
      "tokens_sha256": "6d22c74381bd2e1dd87a3529659c6f7be6bcec05aa5cf7f347fcb95965eb18d6",
      "prefill_ms": 2888.887,
      "decode_ms": 26.206,
      "total_ms": 2969.815,
      "wall_seconds": 2.969815,
      "completed": true,
      "error": "",
      "gpu_memory": {
        "sampler": "nvidia-smi memory.used",
        "interval_ms": 100,
        "samples": 153,
        "idle_before_mib": 436,
        "peak_mib": 7271,
        "post_mib": 436,
        "sampler_error": ""
      }
    },
    {
      "id": "repeat_2500_baseline_v3_chunk_1024",
      "group": "repeat_2500",
      "role": "baseline_v3",
      "prompt_kind": "repeat",
      "repeat": 2500,
      "target_prompt_tokens": 7547,
      "prefill_chunk_tokens": 1024,
      "expected_prefill_chunks": 8,
      "max_new_tokens": 2,
      "graph_contract_version": 3,
      "provider": "cuda",
      "strict_ep": true,
      "cuda_initialized": true,
      "fallback_reason": "",
      "variant": "fp16",
      "activation_dtype": "float16",
      "hash_verify_enabled": true,
      "engine_init_ms": 12282.915,
      "prompt_tokens": 7547,
      "image_tokens": 20,
      "text_prompt_tokens": 7527,
      "generated_tokens": 2,
      "prefill_chunks": 8,
      "finish_reason": "max_new_tokens",
      "tokens": [
        1986,
        2168
      ],
      "tokens_sha256": "6d22c74381bd2e1dd87a3529659c6f7be6bcec05aa5cf7f347fcb95965eb18d6",
      "prefill_ms": 2774.334,
      "decode_ms": 24.986,
      "total_ms": 2849.376,
      "wall_seconds": 2.849376,
      "completed": true,
      "error": "",
      "gpu_memory": {
        "sampler": "nvidia-smi memory.used",
        "interval_ms": 100,
        "samples": 152,
        "idle_before_mib": 436,
        "peak_mib": 8007,
        "post_mib": 436,
        "sampler_error": ""
      }
    },
    {
      "id": "exact_8190_baseline_v3_chunk_256",
      "group": "exact_8190",
      "role": "baseline_v3",
      "prompt_kind": "exact_8190",
      "repeat": 2713,
      "target_prompt_tokens": 8190,
      "prefill_chunk_tokens": 256,
      "expected_prefill_chunks": 32,
      "max_new_tokens": 2,
      "graph_contract_version": 3,
      "provider": "cuda",
      "strict_ep": true,
      "cuda_initialized": true,
      "fallback_reason": "",
      "variant": "fp16",
      "activation_dtype": "float16",
      "hash_verify_enabled": true,
      "engine_init_ms": 12187.224,
      "prompt_tokens": 8190,
      "image_tokens": 20,
      "text_prompt_tokens": 8170,
      "generated_tokens": 2,
      "prefill_chunks": 32,
      "finish_reason": "max_new_tokens",
      "tokens": [
        785,
        2168
      ],
      "tokens_sha256": "1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6",
      "prefill_ms": 3710.762,
      "decode_ms": 28.856,
      "total_ms": 3790.058,
      "wall_seconds": 3.790058,
      "completed": true,
      "error": "",
      "gpu_memory": {
        "sampler": "nvidia-smi memory.used",
        "interval_ms": 100,
        "samples": 161,
        "idle_before_mib": 436,
        "peak_mib": 6931,
        "post_mib": 436,
        "sampler_error": ""
      }
    },
    {
      "id": "exact_8190_baseline_v3_chunk_512",
      "group": "exact_8190",
      "role": "baseline_v3",
      "prompt_kind": "exact_8190",
      "repeat": 2713,
      "target_prompt_tokens": 8190,
      "prefill_chunk_tokens": 512,
      "expected_prefill_chunks": 16,
      "max_new_tokens": 2,
      "graph_contract_version": 3,
      "provider": "cuda",
      "strict_ep": true,
      "cuda_initialized": true,
      "fallback_reason": "",
      "variant": "fp16",
      "activation_dtype": "float16",
      "hash_verify_enabled": true,
      "engine_init_ms": 12346.279,
      "prompt_tokens": 8190,
      "image_tokens": 20,
      "text_prompt_tokens": 8170,
      "generated_tokens": 2,
      "prefill_chunks": 16,
      "finish_reason": "max_new_tokens",
      "tokens": [
        785,
        2168
      ],
      "tokens_sha256": "1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6",
      "prefill_ms": 3376.325,
      "decode_ms": 27.03,
      "total_ms": 3450.493,
      "wall_seconds": 3.450493,
      "completed": true,
      "error": "",
      "gpu_memory": {
        "sampler": "nvidia-smi memory.used",
        "interval_ms": 100,
        "samples": 159,
        "idle_before_mib": 436,
        "peak_mib": 7321,
        "post_mib": 436,
        "sampler_error": ""
      }
    },
    {
      "id": "exact_8190_baseline_v3_chunk_1024",
      "group": "exact_8190",
      "role": "baseline_v3",
      "prompt_kind": "exact_8190",
      "repeat": 2713,
      "target_prompt_tokens": 8190,
      "prefill_chunk_tokens": 1024,
      "expected_prefill_chunks": 8,
      "max_new_tokens": 2,
      "graph_contract_version": 3,
      "provider": "cuda",
      "strict_ep": true,
      "cuda_initialized": true,
      "fallback_reason": "",
      "variant": "fp16",
      "activation_dtype": "float16",
      "hash_verify_enabled": true,
      "engine_init_ms": 12197.641,
      "prompt_tokens": 8190,
      "image_tokens": 20,
      "text_prompt_tokens": 8170,
      "generated_tokens": 2,
      "prefill_chunks": 8,
      "finish_reason": "max_new_tokens",
      "tokens": [
        785,
        2168
      ],
      "tokens_sha256": "1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6",
      "prefill_ms": 3329.204,
      "decode_ms": 25.965,
      "total_ms": 3407.153,
      "wall_seconds": 3.407153,
      "completed": true,
      "error": "",
      "gpu_memory": {
        "sampler": "nvidia-smi memory.used",
        "interval_ms": 100,
        "samples": 157,
        "idle_before_mib": 436,
        "peak_mib": 8116,
        "post_mib": 435,
        "sampler_error": ""
      }
    },
    {
      "id": "repeat_1000_candidate_v4_chunk_256",
      "group": "repeat_1000",
      "role": "candidate_v4",
      "prompt_kind": "repeat",
      "repeat": 1000,
      "target_prompt_tokens": 3047,
      "prefill_chunk_tokens": 256,
      "expected_prefill_chunks": 12,
      "max_new_tokens": 2,
      "graph_contract_version": 4,
      "provider": "cuda",
      "strict_ep": true,
      "cuda_initialized": true,
      "fallback_reason": "",
      "variant": "fp16",
      "activation_dtype": "float16",
      "hash_verify_enabled": true,
      "engine_init_ms": 12171.988,
      "prompt_tokens": 3047,
      "image_tokens": 20,
      "text_prompt_tokens": 3027,
      "generated_tokens": 2,
      "prefill_chunks": 12,
      "finish_reason": "max_new_tokens",
      "tokens": [
        785,
        2168
      ],
      "tokens_sha256": "1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6",
      "prefill_ms": 495.923,
      "decode_ms": 21.982,
      "total_ms": 544.816,
      "wall_seconds": 0.544816,
      "completed": true,
      "error": "",
      "gpu_memory": {
        "sampler": "nvidia-smi memory.used",
        "interval_ms": 100,
        "samples": 128,
        "idle_before_mib": 435,
        "peak_mib": 5562,
        "post_mib": 435,
        "sampler_error": ""
      }
    },
    {
      "id": "repeat_1000_candidate_v4_chunk_512",
      "group": "repeat_1000",
      "role": "candidate_v4",
      "prompt_kind": "repeat",
      "repeat": 1000,
      "target_prompt_tokens": 3047,
      "prefill_chunk_tokens": 512,
      "expected_prefill_chunks": 6,
      "max_new_tokens": 2,
      "graph_contract_version": 4,
      "provider": "cuda",
      "strict_ep": true,
      "cuda_initialized": true,
      "fallback_reason": "",
      "variant": "fp16",
      "activation_dtype": "float16",
      "hash_verify_enabled": true,
      "engine_init_ms": 12108.933,
      "prompt_tokens": 3047,
      "image_tokens": 20,
      "text_prompt_tokens": 3027,
      "generated_tokens": 2,
      "prefill_chunks": 6,
      "finish_reason": "max_new_tokens",
      "tokens": [
        785,
        2168
      ],
      "tokens_sha256": "1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6",
      "prefill_ms": 437.834,
      "decode_ms": 23.705,
      "total_ms": 488.292,
      "wall_seconds": 0.488292,
      "completed": true,
      "error": "",
      "gpu_memory": {
        "sampler": "nvidia-smi memory.used",
        "interval_ms": 100,
        "samples": 127,
        "idle_before_mib": 435,
        "peak_mib": 5642,
        "post_mib": 435,
        "sampler_error": ""
      }
    },
    {
      "id": "repeat_1000_candidate_v4_chunk_1024",
      "group": "repeat_1000",
      "role": "candidate_v4",
      "prompt_kind": "repeat",
      "repeat": 1000,
      "target_prompt_tokens": 3047,
      "prefill_chunk_tokens": 1024,
      "expected_prefill_chunks": 3,
      "max_new_tokens": 2,
      "graph_contract_version": 4,
      "provider": "cuda",
      "strict_ep": true,
      "cuda_initialized": true,
      "fallback_reason": "",
      "variant": "fp16",
      "activation_dtype": "float16",
      "hash_verify_enabled": true,
      "engine_init_ms": 12158.602,
      "prompt_tokens": 3047,
      "image_tokens": 20,
      "text_prompt_tokens": 3027,
      "generated_tokens": 2,
      "prefill_chunks": 3,
      "finish_reason": "max_new_tokens",
      "tokens": [
        785,
        2168
      ],
      "tokens_sha256": "1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6",
      "prefill_ms": 441.325,
      "decode_ms": 23.495,
      "total_ms": 492.624,
      "wall_seconds": 0.492624,
      "completed": true,
      "error": "",
      "gpu_memory": {
        "sampler": "nvidia-smi memory.used",
        "interval_ms": 100,
        "samples": 127,
        "idle_before_mib": 435,
        "peak_mib": 5968,
        "post_mib": 435,
        "sampler_error": ""
      }
    },
    {
      "id": "repeat_2000_candidate_v4_chunk_256",
      "group": "repeat_2000",
      "role": "candidate_v4",
      "prompt_kind": "repeat",
      "repeat": 2000,
      "target_prompt_tokens": 6047,
      "prefill_chunk_tokens": 256,
      "expected_prefill_chunks": 24,
      "max_new_tokens": 2,
      "graph_contract_version": 4,
      "provider": "cuda",
      "strict_ep": true,
      "cuda_initialized": true,
      "fallback_reason": "",
      "variant": "fp16",
      "activation_dtype": "float16",
      "hash_verify_enabled": true,
      "engine_init_ms": 12299.896,
      "prompt_tokens": 6047,
      "image_tokens": 20,
      "text_prompt_tokens": 6027,
      "generated_tokens": 2,
      "prefill_chunks": 24,
      "finish_reason": "max_new_tokens",
      "tokens": [
        785,
        2168
      ],
      "tokens_sha256": "1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6",
      "prefill_ms": 1329.612,
      "decode_ms": 23.717,
      "total_ms": 1389.965,
      "wall_seconds": 1.389965,
      "completed": true,
      "error": "",
      "gpu_memory": {
        "sampler": "nvidia-smi memory.used",
        "interval_ms": 100,
        "samples": 138,
        "idle_before_mib": 435,
        "peak_mib": 6930,
        "post_mib": 435,
        "sampler_error": ""
      }
    },
    {
      "id": "repeat_2000_candidate_v4_chunk_512",
      "group": "repeat_2000",
      "role": "candidate_v4",
      "prompt_kind": "repeat",
      "repeat": 2000,
      "target_prompt_tokens": 6047,
      "prefill_chunk_tokens": 512,
      "expected_prefill_chunks": 12,
      "max_new_tokens": 2,
      "graph_contract_version": 4,
      "provider": "cuda",
      "strict_ep": true,
      "cuda_initialized": true,
      "fallback_reason": "",
      "variant": "fp16",
      "activation_dtype": "float16",
      "hash_verify_enabled": true,
      "engine_init_ms": 12172.486,
      "prompt_tokens": 6047,
      "image_tokens": 20,
      "text_prompt_tokens": 6027,
      "generated_tokens": 2,
      "prefill_chunks": 12,
      "finish_reason": "max_new_tokens",
      "tokens": [
        785,
        2168
      ],
      "tokens_sha256": "1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6",
      "prefill_ms": 1182.382,
      "decode_ms": 24.676,
      "total_ms": 1238.127,
      "wall_seconds": 1.238127,
      "completed": true,
      "error": "",
      "gpu_memory": {
        "sampler": "nvidia-smi memory.used",
        "interval_ms": 100,
        "samples": 135,
        "idle_before_mib": 435,
        "peak_mib": 6808,
        "post_mib": 435,
        "sampler_error": ""
      }
    },
    {
      "id": "repeat_2000_candidate_v4_chunk_1024",
      "group": "repeat_2000",
      "role": "candidate_v4",
      "prompt_kind": "repeat",
      "repeat": 2000,
      "target_prompt_tokens": 6047,
      "prefill_chunk_tokens": 1024,
      "expected_prefill_chunks": 6,
      "max_new_tokens": 2,
      "graph_contract_version": 4,
      "provider": "cuda",
      "strict_ep": true,
      "cuda_initialized": true,
      "fallback_reason": "",
      "variant": "fp16",
      "activation_dtype": "float16",
      "hash_verify_enabled": true,
      "engine_init_ms": 12207.596,
      "prompt_tokens": 6047,
      "image_tokens": 20,
      "text_prompt_tokens": 6027,
      "generated_tokens": 2,
      "prefill_chunks": 6,
      "finish_reason": "max_new_tokens",
      "tokens": [
        785,
        2168
      ],
      "tokens_sha256": "1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6",
      "prefill_ms": 1168.924,
      "decode_ms": 23.799,
      "total_ms": 1225.312,
      "wall_seconds": 1.225312,
      "completed": true,
      "error": "",
      "gpu_memory": {
        "sampler": "nvidia-smi memory.used",
        "interval_ms": 100,
        "samples": 135,
        "idle_before_mib": 435,
        "peak_mib": 7564,
        "post_mib": 435,
        "sampler_error": ""
      }
    },
    {
      "id": "repeat_2500_candidate_v4_chunk_256",
      "group": "repeat_2500",
      "role": "candidate_v4",
      "prompt_kind": "repeat",
      "repeat": 2500,
      "target_prompt_tokens": 7547,
      "prefill_chunk_tokens": 256,
      "expected_prefill_chunks": 30,
      "max_new_tokens": 2,
      "graph_contract_version": 4,
      "provider": "cuda",
      "strict_ep": true,
      "cuda_initialized": true,
      "fallback_reason": "",
      "variant": "fp16",
      "activation_dtype": "float16",
      "hash_verify_enabled": true,
      "engine_init_ms": 12136.52,
      "prompt_tokens": 7547,
      "image_tokens": 20,
      "text_prompt_tokens": 7527,
      "generated_tokens": 2,
      "prefill_chunks": 30,
      "finish_reason": "max_new_tokens",
      "tokens": [
        1986,
        2168
      ],
      "tokens_sha256": "6d22c74381bd2e1dd87a3529659c6f7be6bcec05aa5cf7f347fcb95965eb18d6",
      "prefill_ms": 1848.314,
      "decode_ms": 24.682,
      "total_ms": 1909.48,
      "wall_seconds": 1.90948,
      "completed": true,
      "error": "",
      "gpu_memory": {
        "sampler": "nvidia-smi memory.used",
        "interval_ms": 100,
        "samples": 141,
        "idle_before_mib": 435,
        "peak_mib": 8193,
        "post_mib": 436,
        "sampler_error": ""
      }
    },
    {
      "id": "repeat_2500_candidate_v4_chunk_512",
      "group": "repeat_2500",
      "role": "candidate_v4",
      "prompt_kind": "repeat",
      "repeat": 2500,
      "target_prompt_tokens": 7547,
      "prefill_chunk_tokens": 512,
      "expected_prefill_chunks": 15,
      "max_new_tokens": 2,
      "graph_contract_version": 4,
      "provider": "cuda",
      "strict_ep": true,
      "cuda_initialized": true,
      "fallback_reason": "",
      "variant": "fp16",
      "activation_dtype": "float16",
      "hash_verify_enabled": true,
      "engine_init_ms": 12085.698,
      "prompt_tokens": 7547,
      "image_tokens": 20,
      "text_prompt_tokens": 7527,
      "generated_tokens": 2,
      "prefill_chunks": 15,
      "finish_reason": "max_new_tokens",
      "tokens": [
        1986,
        2168
      ],
      "tokens_sha256": "6d22c74381bd2e1dd87a3529659c6f7be6bcec05aa5cf7f347fcb95965eb18d6",
      "prefill_ms": 1667.678,
      "decode_ms": 24.854,
      "total_ms": 1728.867,
      "wall_seconds": 1.728867,
      "completed": true,
      "error": "",
      "gpu_memory": {
        "sampler": "nvidia-smi memory.used",
        "interval_ms": 100,
        "samples": 139,
        "idle_before_mib": 436,
        "peak_mib": 8047,
        "post_mib": 436,
        "sampler_error": ""
      }
    },
    {
      "id": "repeat_2500_candidate_v4_chunk_1024",
      "group": "repeat_2500",
      "role": "candidate_v4",
      "prompt_kind": "repeat",
      "repeat": 2500,
      "target_prompt_tokens": 7547,
      "prefill_chunk_tokens": 1024,
      "expected_prefill_chunks": 8,
      "max_new_tokens": 2,
      "graph_contract_version": 4,
      "provider": "cuda",
      "strict_ep": true,
      "cuda_initialized": true,
      "fallback_reason": "",
      "variant": "fp16",
      "activation_dtype": "float16",
      "hash_verify_enabled": true,
      "engine_init_ms": 12252.736,
      "prompt_tokens": 7547,
      "image_tokens": 20,
      "text_prompt_tokens": 7527,
      "generated_tokens": 2,
      "prefill_chunks": 8,
      "finish_reason": "max_new_tokens",
      "tokens": [
        1986,
        2168
      ],
      "tokens_sha256": "6d22c74381bd2e1dd87a3529659c6f7be6bcec05aa5cf7f347fcb95965eb18d6",
      "prefill_ms": 1645.808,
      "decode_ms": 24.478,
      "total_ms": 1704.347,
      "wall_seconds": 1.704347,
      "completed": true,
      "error": "",
      "gpu_memory": {
        "sampler": "nvidia-smi memory.used",
        "interval_ms": 100,
        "samples": 141,
        "idle_before_mib": 436,
        "peak_mib": 8541,
        "post_mib": 436,
        "sampler_error": ""
      }
    },
    {
      "id": "exact_8190_candidate_v4_chunk_256",
      "group": "exact_8190",
      "role": "candidate_v4",
      "prompt_kind": "exact_8190",
      "repeat": 2713,
      "target_prompt_tokens": 8190,
      "prefill_chunk_tokens": 256,
      "expected_prefill_chunks": 32,
      "max_new_tokens": 2,
      "graph_contract_version": 4,
      "provider": "cuda",
      "strict_ep": true,
      "cuda_initialized": true,
      "fallback_reason": "",
      "variant": "fp16",
      "activation_dtype": "float16",
      "hash_verify_enabled": true,
      "engine_init_ms": 12166.133,
      "prompt_tokens": 8190,
      "image_tokens": 20,
      "text_prompt_tokens": 8170,
      "generated_tokens": 2,
      "prefill_chunks": 32,
      "finish_reason": "max_new_tokens",
      "tokens": [
        785,
        2168
      ],
      "tokens_sha256": "1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6",
      "prefill_ms": 2101.23,
      "decode_ms": 25.08,
      "total_ms": 2162.78,
      "wall_seconds": 2.16278,
      "completed": true,
      "error": "",
      "gpu_memory": {
        "sampler": "nvidia-smi memory.used",
        "interval_ms": 100,
        "samples": 144,
        "idle_before_mib": 436,
        "peak_mib": 8947,
        "post_mib": 436,
        "sampler_error": ""
      }
    },
    {
      "id": "exact_8190_candidate_v4_chunk_512",
      "group": "exact_8190",
      "role": "candidate_v4",
      "prompt_kind": "exact_8190",
      "repeat": 2713,
      "target_prompt_tokens": 8190,
      "prefill_chunk_tokens": 512,
      "expected_prefill_chunks": 16,
      "max_new_tokens": 2,
      "graph_contract_version": 4,
      "provider": "cuda",
      "strict_ep": true,
      "cuda_initialized": true,
      "fallback_reason": "",
      "variant": "fp16",
      "activation_dtype": "float16",
      "hash_verify_enabled": true,
      "engine_init_ms": 12166.854,
      "prompt_tokens": 8190,
      "image_tokens": 20,
      "text_prompt_tokens": 8170,
      "generated_tokens": 2,
      "prefill_chunks": 16,
      "finish_reason": "max_new_tokens",
      "tokens": [
        785,
        2168
      ],
      "tokens_sha256": "1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6",
      "prefill_ms": 1903.654,
      "decode_ms": 26.391,
      "total_ms": 1963.994,
      "wall_seconds": 1.963994,
      "completed": true,
      "error": "",
      "gpu_memory": {
        "sampler": "nvidia-smi memory.used",
        "interval_ms": 100,
        "samples": 142,
        "idle_before_mib": 436,
        "peak_mib": 9039,
        "post_mib": 436,
        "sampler_error": ""
      }
    },
    {
      "id": "exact_8190_candidate_v4_chunk_1024",
      "group": "exact_8190",
      "role": "candidate_v4",
      "prompt_kind": "exact_8190",
      "repeat": 2713,
      "target_prompt_tokens": 8190,
      "prefill_chunk_tokens": 1024,
      "expected_prefill_chunks": 8,
      "max_new_tokens": 2,
      "graph_contract_version": 4,
      "provider": "cuda",
      "strict_ep": true,
      "cuda_initialized": true,
      "fallback_reason": "",
      "variant": "fp16",
      "activation_dtype": "float16",
      "hash_verify_enabled": true,
      "engine_init_ms": 12131.674,
      "prompt_tokens": 8190,
      "image_tokens": 20,
      "text_prompt_tokens": 8170,
      "generated_tokens": 2,
      "prefill_chunks": 8,
      "finish_reason": "max_new_tokens",
      "tokens": [
        785,
        2168
      ],
      "tokens_sha256": "1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6",
      "prefill_ms": 1868.042,
      "decode_ms": 24.748,
      "total_ms": 1928.797,
      "wall_seconds": 1.928797,
      "completed": true,
      "error": "",
      "gpu_memory": {
        "sampler": "nvidia-smi memory.used",
        "interval_ms": 100,
        "samples": 142,
        "idle_before_mib": 436,
        "peak_mib": 9575,
        "post_mib": 436,
        "sampler_error": ""
      }
    }
  ],
  "analysis": {
    "paired": [
      {
        "prompt_kind": "repeat",
        "repeat": 1000,
        "target_prompt_tokens": 3047,
        "chunk_tokens": 256,
        "baseline_case_id": "repeat_1000_baseline_v3_chunk_256",
        "candidate_case_id": "repeat_1000_candidate_v4_chunk_256",
        "baseline_total_ms": 837.61,
        "candidate_total_ms": 544.816,
        "speedup": 1.5374181374996327,
        "tokens_close": true,
        "tokens_equal": true,
        "prompt_tokens_equal": true,
        "image_tokens_equal": true,
        "baseline_peak_gpu_mib": 5644,
        "candidate_peak_gpu_mib": 5562,
        "candidate_faster": true
      },
      {
        "prompt_kind": "repeat",
        "repeat": 1000,
        "target_prompt_tokens": 3047,
        "chunk_tokens": 512,
        "baseline_case_id": "repeat_1000_baseline_v3_chunk_512",
        "candidate_case_id": "repeat_1000_candidate_v4_chunk_512",
        "baseline_total_ms": 768.702,
        "candidate_total_ms": 488.292,
        "speedup": 1.574267036936915,
        "tokens_close": true,
        "tokens_equal": true,
        "prompt_tokens_equal": true,
        "image_tokens_equal": true,
        "baseline_peak_gpu_mib": 5863,
        "candidate_peak_gpu_mib": 5642,
        "candidate_faster": true
      },
      {
        "prompt_kind": "repeat",
        "repeat": 1000,
        "target_prompt_tokens": 3047,
        "chunk_tokens": 1024,
        "baseline_case_id": "repeat_1000_baseline_v3_chunk_1024",
        "candidate_case_id": "repeat_1000_candidate_v4_chunk_1024",
        "baseline_total_ms": 735.489,
        "candidate_total_ms": 492.624,
        "speedup": 1.4930027769657994,
        "tokens_close": true,
        "tokens_equal": true,
        "prompt_tokens_equal": true,
        "image_tokens_equal": true,
        "baseline_peak_gpu_mib": 6321,
        "candidate_peak_gpu_mib": 5968,
        "candidate_faster": true
      },
      {
        "prompt_kind": "repeat",
        "repeat": 2000,
        "target_prompt_tokens": 6047,
        "chunk_tokens": 256,
        "baseline_case_id": "repeat_2000_baseline_v3_chunk_256",
        "candidate_case_id": "repeat_2000_candidate_v4_chunk_256",
        "baseline_total_ms": 2279.639,
        "candidate_total_ms": 1389.965,
        "speedup": 1.640069354264316,
        "tokens_close": true,
        "tokens_equal": true,
        "prompt_tokens_equal": true,
        "image_tokens_equal": true,
        "baseline_peak_gpu_mib": 6377,
        "candidate_peak_gpu_mib": 6930,
        "candidate_faster": true
      },
      {
        "prompt_kind": "repeat",
        "repeat": 2000,
        "target_prompt_tokens": 6047,
        "chunk_tokens": 512,
        "baseline_case_id": "repeat_2000_baseline_v3_chunk_512",
        "candidate_case_id": "repeat_2000_candidate_v4_chunk_512",
        "baseline_total_ms": 2074.196,
        "candidate_total_ms": 1238.127,
        "speedup": 1.6752691767484273,
        "tokens_close": true,
        "tokens_equal": true,
        "prompt_tokens_equal": true,
        "image_tokens_equal": true,
        "baseline_peak_gpu_mib": 6685,
        "candidate_peak_gpu_mib": 6808,
        "candidate_faster": true
      },
      {
        "prompt_kind": "repeat",
        "repeat": 2000,
        "target_prompt_tokens": 6047,
        "chunk_tokens": 1024,
        "baseline_case_id": "repeat_2000_baseline_v3_chunk_1024",
        "candidate_case_id": "repeat_2000_candidate_v4_chunk_1024",
        "baseline_total_ms": 1981.875,
        "candidate_total_ms": 1225.312,
        "speedup": 1.6174451894701105,
        "tokens_close": true,
        "tokens_equal": true,
        "prompt_tokens_equal": true,
        "image_tokens_equal": true,
        "baseline_peak_gpu_mib": 7275,
        "candidate_peak_gpu_mib": 7564,
        "candidate_faster": true
      },
      {
        "prompt_kind": "repeat",
        "repeat": 2500,
        "target_prompt_tokens": 7547,
        "chunk_tokens": 256,
        "baseline_case_id": "repeat_2500_baseline_v3_chunk_256",
        "candidate_case_id": "repeat_2500_candidate_v4_chunk_256",
        "baseline_total_ms": 3245.076,
        "candidate_total_ms": 1909.48,
        "speedup": 1.6994553491002786,
        "tokens_close": true,
        "tokens_equal": true,
        "prompt_tokens_equal": true,
        "image_tokens_equal": true,
        "baseline_peak_gpu_mib": 6903,
        "candidate_peak_gpu_mib": 8193,
        "candidate_faster": true
      },
      {
        "prompt_kind": "repeat",
        "repeat": 2500,
        "target_prompt_tokens": 7547,
        "chunk_tokens": 512,
        "baseline_case_id": "repeat_2500_baseline_v3_chunk_512",
        "candidate_case_id": "repeat_2500_candidate_v4_chunk_512",
        "baseline_total_ms": 2969.815,
        "candidate_total_ms": 1728.867,
        "speedup": 1.7177810670225067,
        "tokens_close": true,
        "tokens_equal": true,
        "prompt_tokens_equal": true,
        "image_tokens_equal": true,
        "baseline_peak_gpu_mib": 7271,
        "candidate_peak_gpu_mib": 8047,
        "candidate_faster": true
      },
      {
        "prompt_kind": "repeat",
        "repeat": 2500,
        "target_prompt_tokens": 7547,
        "chunk_tokens": 1024,
        "baseline_case_id": "repeat_2500_baseline_v3_chunk_1024",
        "candidate_case_id": "repeat_2500_candidate_v4_chunk_1024",
        "baseline_total_ms": 2849.376,
        "candidate_total_ms": 1704.347,
        "speedup": 1.671828565427111,
        "tokens_close": true,
        "tokens_equal": true,
        "prompt_tokens_equal": true,
        "image_tokens_equal": true,
        "baseline_peak_gpu_mib": 8007,
        "candidate_peak_gpu_mib": 8541,
        "candidate_faster": true
      },
      {
        "prompt_kind": "exact_8190",
        "repeat": 2713,
        "target_prompt_tokens": 8190,
        "chunk_tokens": 256,
        "baseline_case_id": "exact_8190_baseline_v3_chunk_256",
        "candidate_case_id": "exact_8190_candidate_v4_chunk_256",
        "baseline_total_ms": 3790.058,
        "candidate_total_ms": 2162.78,
        "speedup": 1.7524010763924207,
        "tokens_close": true,
        "tokens_equal": true,
        "prompt_tokens_equal": true,
        "image_tokens_equal": true,
        "baseline_peak_gpu_mib": 6931,
        "candidate_peak_gpu_mib": 8947,
        "candidate_faster": true
      },
      {
        "prompt_kind": "exact_8190",
        "repeat": 2713,
        "target_prompt_tokens": 8190,
        "chunk_tokens": 512,
        "baseline_case_id": "exact_8190_baseline_v3_chunk_512",
        "candidate_case_id": "exact_8190_candidate_v4_chunk_512",
        "baseline_total_ms": 3450.493,
        "candidate_total_ms": 1963.994,
        "speedup": 1.7568755301696442,
        "tokens_close": true,
        "tokens_equal": true,
        "prompt_tokens_equal": true,
        "image_tokens_equal": true,
        "baseline_peak_gpu_mib": 7321,
        "candidate_peak_gpu_mib": 9039,
        "candidate_faster": true
      },
      {
        "prompt_kind": "exact_8190",
        "repeat": 2713,
        "target_prompt_tokens": 8190,
        "chunk_tokens": 1024,
        "baseline_case_id": "exact_8190_baseline_v3_chunk_1024",
        "candidate_case_id": "exact_8190_candidate_v4_chunk_1024",
        "baseline_total_ms": 3407.153,
        "candidate_total_ms": 1928.797,
        "speedup": 1.7664653149087228,
        "tokens_close": true,
        "tokens_equal": true,
        "prompt_tokens_equal": true,
        "image_tokens_equal": true,
        "baseline_peak_gpu_mib": 8116,
        "candidate_peak_gpu_mib": 9575,
        "candidate_faster": true
      }
    ],
    "v4_chunk_summaries": [
      {
        "prompt_kind": "repeat",
        "repeat": 1000,
        "target_prompt_tokens": 3047,
        "points": [
          {
            "chunk_tokens": 256,
            "case_id": "repeat_1000_candidate_v4_chunk_256",
            "completed": true,
            "total_ms": 544.816,
            "peak_gpu_mib": 5562,
            "tokens": [
              785,
              2168
            ]
          },
          {
            "chunk_tokens": 512,
            "case_id": "repeat_1000_candidate_v4_chunk_512",
            "completed": true,
            "total_ms": 488.292,
            "peak_gpu_mib": 5642,
            "tokens": [
              785,
              2168
            ]
          },
          {
            "chunk_tokens": 1024,
            "case_id": "repeat_1000_candidate_v4_chunk_1024",
            "completed": true,
            "total_ms": 492.624,
            "peak_gpu_mib": 5968,
            "tokens": [
              785,
              2168
            ]
          }
        ],
        "fastest_chunk_tokens": 512,
        "fastest_total_ms": 488.292,
        "slowest_chunk_tokens": 256,
        "slowest_total_ms": 544.816,
        "max_min_ratio": 1.1157586034585865
      },
      {
        "prompt_kind": "repeat",
        "repeat": 2000,
        "target_prompt_tokens": 6047,
        "points": [
          {
            "chunk_tokens": 256,
            "case_id": "repeat_2000_candidate_v4_chunk_256",
            "completed": true,
            "total_ms": 1389.965,
            "peak_gpu_mib": 6930,
            "tokens": [
              785,
              2168
            ]
          },
          {
            "chunk_tokens": 512,
            "case_id": "repeat_2000_candidate_v4_chunk_512",
            "completed": true,
            "total_ms": 1238.127,
            "peak_gpu_mib": 6808,
            "tokens": [
              785,
              2168
            ]
          },
          {
            "chunk_tokens": 1024,
            "case_id": "repeat_2000_candidate_v4_chunk_1024",
            "completed": true,
            "total_ms": 1225.312,
            "peak_gpu_mib": 7564,
            "tokens": [
              785,
              2168
            ]
          }
        ],
        "fastest_chunk_tokens": 1024,
        "fastest_total_ms": 1225.312,
        "slowest_chunk_tokens": 256,
        "slowest_total_ms": 1389.965,
        "max_min_ratio": 1.1343763874017394
      },
      {
        "prompt_kind": "repeat",
        "repeat": 2500,
        "target_prompt_tokens": 7547,
        "points": [
          {
            "chunk_tokens": 256,
            "case_id": "repeat_2500_candidate_v4_chunk_256",
            "completed": true,
            "total_ms": 1909.48,
            "peak_gpu_mib": 8193,
            "tokens": [
              1986,
              2168
            ]
          },
          {
            "chunk_tokens": 512,
            "case_id": "repeat_2500_candidate_v4_chunk_512",
            "completed": true,
            "total_ms": 1728.867,
            "peak_gpu_mib": 8047,
            "tokens": [
              1986,
              2168
            ]
          },
          {
            "chunk_tokens": 1024,
            "case_id": "repeat_2500_candidate_v4_chunk_1024",
            "completed": true,
            "total_ms": 1704.347,
            "peak_gpu_mib": 8541,
            "tokens": [
              1986,
              2168
            ]
          }
        ],
        "fastest_chunk_tokens": 1024,
        "fastest_total_ms": 1704.347,
        "slowest_chunk_tokens": 256,
        "slowest_total_ms": 1909.48,
        "max_min_ratio": 1.1203587062963118
      },
      {
        "prompt_kind": "exact_8190",
        "repeat": 2713,
        "target_prompt_tokens": 8190,
        "points": [
          {
            "chunk_tokens": 256,
            "case_id": "exact_8190_candidate_v4_chunk_256",
            "completed": true,
            "total_ms": 2162.78,
            "peak_gpu_mib": 8947,
            "tokens": [
              785,
              2168
            ]
          },
          {
            "chunk_tokens": 512,
            "case_id": "exact_8190_candidate_v4_chunk_512",
            "completed": true,
            "total_ms": 1963.994,
            "peak_gpu_mib": 9039,
            "tokens": [
              785,
              2168
            ]
          },
          {
            "chunk_tokens": 1024,
            "case_id": "exact_8190_candidate_v4_chunk_1024",
            "completed": true,
            "total_ms": 1928.797,
            "peak_gpu_mib": 9575,
            "tokens": [
              785,
              2168
            ]
          }
        ],
        "fastest_chunk_tokens": 1024,
        "fastest_total_ms": 1928.797,
        "slowest_chunk_tokens": 256,
        "slowest_total_ms": 2162.78,
        "max_min_ratio": 1.1213103297029186
      }
    ],
    "v3_chunk_summaries": [
      {
        "prompt_kind": "repeat",
        "repeat": 1000,
        "target_prompt_tokens": 3047,
        "points": [
          {
            "chunk_tokens": 256,
            "case_id": "repeat_1000_baseline_v3_chunk_256",
            "completed": true,
            "total_ms": 837.61,
            "peak_gpu_mib": 5644,
            "tokens": [
              785,
              2168
            ]
          },
          {
            "chunk_tokens": 512,
            "case_id": "repeat_1000_baseline_v3_chunk_512",
            "completed": true,
            "total_ms": 768.702,
            "peak_gpu_mib": 5863,
            "tokens": [
              785,
              2168
            ]
          },
          {
            "chunk_tokens": 1024,
            "case_id": "repeat_1000_baseline_v3_chunk_1024",
            "completed": true,
            "total_ms": 735.489,
            "peak_gpu_mib": 6321,
            "tokens": [
              785,
              2168
            ]
          }
        ],
        "fastest_chunk_tokens": 1024,
        "fastest_total_ms": 735.489,
        "slowest_chunk_tokens": 256,
        "slowest_total_ms": 837.61,
        "max_min_ratio": 1.1388477597897453
      },
      {
        "prompt_kind": "repeat",
        "repeat": 2000,
        "target_prompt_tokens": 6047,
        "points": [
          {
            "chunk_tokens": 256,
            "case_id": "repeat_2000_baseline_v3_chunk_256",
            "completed": true,
            "total_ms": 2279.639,
            "peak_gpu_mib": 6377,
            "tokens": [
              785,
              2168
            ]
          },
          {
            "chunk_tokens": 512,
            "case_id": "repeat_2000_baseline_v3_chunk_512",
            "completed": true,
            "total_ms": 2074.196,
            "peak_gpu_mib": 6685,
            "tokens": [
              785,
              2168
            ]
          },
          {
            "chunk_tokens": 1024,
            "case_id": "repeat_2000_baseline_v3_chunk_1024",
            "completed": true,
            "total_ms": 1981.875,
            "peak_gpu_mib": 7275,
            "tokens": [
              785,
              2168
            ]
          }
        ],
        "fastest_chunk_tokens": 1024,
        "fastest_total_ms": 1981.875,
        "slowest_chunk_tokens": 256,
        "slowest_total_ms": 2279.639,
        "max_min_ratio": 1.150243582466099
      },
      {
        "prompt_kind": "repeat",
        "repeat": 2500,
        "target_prompt_tokens": 7547,
        "points": [
          {
            "chunk_tokens": 256,
            "case_id": "repeat_2500_baseline_v3_chunk_256",
            "completed": true,
            "total_ms": 3245.076,
            "peak_gpu_mib": 6903,
            "tokens": [
              1986,
              2168
            ]
          },
          {
            "chunk_tokens": 512,
            "case_id": "repeat_2500_baseline_v3_chunk_512",
            "completed": true,
            "total_ms": 2969.815,
            "peak_gpu_mib": 7271,
            "tokens": [
              1986,
              2168
            ]
          },
          {
            "chunk_tokens": 1024,
            "case_id": "repeat_2500_baseline_v3_chunk_1024",
            "completed": true,
            "total_ms": 2849.376,
            "peak_gpu_mib": 8007,
            "tokens": [
              1986,
              2168
            ]
          }
        ],
        "fastest_chunk_tokens": 1024,
        "fastest_total_ms": 2849.376,
        "slowest_chunk_tokens": 256,
        "slowest_total_ms": 3245.076,
        "max_min_ratio": 1.1388725110339948
      },
      {
        "prompt_kind": "exact_8190",
        "repeat": 2713,
        "target_prompt_tokens": 8190,
        "points": [
          {
            "chunk_tokens": 256,
            "case_id": "exact_8190_baseline_v3_chunk_256",
            "completed": true,
            "total_ms": 3790.058,
            "peak_gpu_mib": 6931,
            "tokens": [
              785,
              2168
            ]
          },
          {
            "chunk_tokens": 512,
            "case_id": "exact_8190_baseline_v3_chunk_512",
            "completed": true,
            "total_ms": 3450.493,
            "peak_gpu_mib": 7321,
            "tokens": [
              785,
              2168
            ]
          },
          {
            "chunk_tokens": 1024,
            "case_id": "exact_8190_baseline_v3_chunk_1024",
            "completed": true,
            "total_ms": 3407.153,
            "peak_gpu_mib": 8116,
            "tokens": [
              785,
              2168
            ]
          }
        ],
        "fastest_chunk_tokens": 1024,
        "fastest_total_ms": 3407.153,
        "slowest_chunk_tokens": 256,
        "slowest_total_ms": 3790.058,
        "max_min_ratio": 1.1123826843115059
      }
    ],
    "v4_max_chunk_ratio": 1.134376,
    "v3_max_chunk_ratio": 1.150244
  },
  "gate_checks": [
    {
      "id": "published_2b_manifest_unchanged",
      "passed": true,
      "detail": "manifest_unchanged=true decoder_unchanged=true data_unchanged=true"
    },
    {
      "id": "candidate_2b_artifact_matches_conversion_record",
      "passed": true,
      "detail": "source_bindings=true candidate_bindings=true record_sha=4f743db3cb8a74db6d602e0ba8c9f5174352c762068a4acc0023e5ce808792b6"
    },
    {
      "id": "candidate_2b_artifact_unchanged_after_runs",
      "passed": true,
      "detail": "manifest_unchanged=true decoder_unchanged=true data_unchanged=true"
    },
    {
      "id": "conversion_record_matches_frozen_phase47_sha",
      "passed": true,
      "detail": "record_sha=4f743db3cb8a74db6d602e0ba8c9f5174352c762068a4acc0023e5ce808792b6 bytes=4638"
    },
    {
      "id": "fixture_matches_phase39_png",
      "passed": true,
      "detail": "fixture_sha=c5d4fa12c6cbdd8d6b005c2d1cce889ff589decfe3979760a34de2c5106beb3e"
    },
    {
      "id": "all_24_cases_completed",
      "passed": true,
      "detail": "completed=24/24"
    },
    {
      "id": "all_cases_cuda_strict_ep_hash_verified",
      "passed": true,
      "detail": "verified=true"
    },
    {
      "id": "all_prompt_tokens_match_targets",
      "passed": true,
      "detail": "all_match=true"
    },
    {
      "id": "all_prefill_chunks_match_target",
      "passed": true,
      "detail": "all_match=true"
    },
    {
      "id": "all_prompt_token_accounting_matches",
      "passed": true,
      "detail": "all_match=true"
    },
    {
      "id": "repeat_tokens_stable_across_chunks_and_close_across_roles",
      "passed": true,
      "detail": "stable_and_close=true"
    },
    {
      "id": "exact_8190_prompt_reaches_max_text_len_boundary",
      "passed": true,
      "detail": "exact_prompt=8190 max_new=2 max_text_len=8192 boundary=true"
    },
    {
      "id": "exact_8190_tokens_stable_across_chunks_and_close_across_roles",
      "passed": true,
      "detail": "stable_and_close=true"
    },
    {
      "id": "paired_all_12_rows_token_parity_and_candidate_faster",
      "passed": true,
      "detail": "rows=12 parity=true faster=true"
    },
    {
      "id": "paired_all_12_rows_speedup_above_1",
      "passed": true,
      "detail": "rows=12 all_speedup_above_1=true"
    },
    {
      "id": "all_cases_gpu_memory_sampled",
      "passed": true,
      "detail": "all_sampled=true"
    },
    {
      "id": "v4_chunk_ratio_within_existing_3x_cliff_factor",
      "passed": true,
      "detail": "max_ratio=1.134 factor=3.0"
    },
    {
      "id": "v3_baseline_chunk_ratio_within_existing_3x_cliff_factor",
      "passed": true,
      "detail": "max_ratio=1.150 factor=3.0"
    }
  ],
  "gate_all_passed": true,
  "recommended": true,
  "adopted": false,
  "published_artifact_modified": false,
  "production_default_changed": false,
  "adoption_status": "coverage_evidence_only_candidate_not_published",
  "limitations": [
    "Published 2B manifest, decoder ONNX graph, external data, weights, thresholds, M6 golden values and Phase 1-48 frozen reports were not modified; contract v4 remains a repository-external candidate verified on this host, while the published manifest stays contract v3 with active_variant fp32 (the comparison explicitly selects the verified fp16 variant on both sides) and the candidate is not committed or adopted.",
    "Single Windows x64 host with NVIDIA GeForce RTX 4070 Ti 12 GiB; each case runs once in a fresh subprocess, so timings are single-run observations and do not establish tail-latency quantiles, run-to-run jitter, or production throughput.",
    "Coverage uses the canonical 96x64 fixture (20 image tokens), a single image, default WeVisOne system prompt, greedy max_new=2 and synthetic repeated-prefix prompts; it does not cover multi-image, multi-turn, video, long-output decode, task quality (detect/refer/point/count/ocr/segment/matte), batch\u003e1, concurrent/multi-engine calls, CUDA Graph capture, or other platforms/providers.",
    "The exact 8190-token prompt is synthetic: 2713 repetitions of the frozen prefix plus the fixed suffix \"What is in this image? Please answer briefly.\"; actual prompt_tokens=8190 and 8190+2=8192 equals manifest max_text_len, but the token distribution is not natural text.",
    "All 12 prompt/chunk rows have fresh published v3 baseline and candidate v4 runs; no historical Phase 39 or Phase 47 long-context timing is reused as a paired baseline, and the 3x chunk-cliff factor is reused from Phase 38/39 without changing production default (production_default_chunk_tokens=1024 remains).",
    "Whole-device GPU memory is sampled with nvidia-smi memory.used at 100 ms and can miss sub-sample peaks; it is not process/adapter-attributed. Speedups are measured from child-reported total_ms including engine initialization within one subprocess.",
    "Prompt/token parity checks reuse the existing M4 FP16 coordinate-token tolerance (coord token IDs 151669-152669, max delta 2) for baseline-vs-candidate comparisons and require exact equality across chunks within each role for every prompt; token values are observed and frozen in the report rather than hardcoded to Phase 48 4B tokens.",
    "The Phase 49 source manifest hashes vision/vlm, vision/wevisone and tools/vlm_m49 while excluding the self-referential checker package; historical manifests and Phase 48 frozen report/source manifest remain unchanged."
  ]
}
`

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

func tokensClose(got, want []int, minCoord, maxCoord, maxDelta int) bool {
	if len(got) != len(want) {
		return false
	}
	for i := range got {
		if got[i] == want[i] {
			continue
		}
		if got[i] >= minCoord && got[i] <= maxCoord && want[i] >= minCoord && want[i] <= maxCoord {
			d := got[i] - want[i]
			if d < 0 {
				d = -d
			}
			if d <= maxDelta {
				continue
			}
		}
		return false
	}
	return true
}

func caseIDFor(kind string, repeat, chunk int, role string) string {
	if kind == "exact_8190" {
		return fmt.Sprintf("exact_8190_%s_chunk_%d", role, chunk)
	}
	return fmt.Sprintf("repeat_%d_%s_chunk_%d", repeat, role, chunk)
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
	expectedIDs := map[string]bool{}
	for _, kind := range []string{"repeat", "exact_8190"} {
		if kind == "repeat" {
			for _, repeat := range repeatMatrix {
				for _, role := range roleOrder {
					for _, chunk := range standardChunks {
						expectedIDs[caseIDFor(kind, repeat, chunk, role)] = true
					}
				}
			}
		} else {
			for _, role := range roleOrder {
				for _, chunk := range standardChunks {
					expectedIDs[caseIDFor(kind, exactPromptRepeat, chunk, role)] = true
				}
			}
		}
	}
	byID := map[string]caseResult{}
	for _, c := range rep.Cases {
		if byID[c.ID].ID != "" {
			return fmt.Errorf("duplicate case id %s", c.ID)
		}
		if !expectedIDs[c.ID] {
			return fmt.Errorf("unexpected case id %s", c.ID)
		}
		if c.Group != map[string]string{"repeat": fmt.Sprintf("repeat_%d", c.Repeat), "exact_8190": "exact_8190"}[c.PromptKind] {
			return fmt.Errorf("case %s group mismatch", c.ID)
		}
		byID[c.ID] = c
		if !c.Completed || c.Error != "" {
			return fmt.Errorf("case %s incomplete: %q", c.ID, c.Error)
		}
		if c.Provider != "cuda" || !c.StrictEP || !c.CUDAInitialized || c.FallbackReason != "" {
			return fmt.Errorf("case %s not strict CUDA", c.ID)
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
		wantTarget := 0
		wantRepeat := 0
		switch c.PromptKind {
		case "repeat":
			if !map[int]bool{1000: true, 2000: true, 2500: true}[c.Repeat] {
				return fmt.Errorf("case %s repeat=%d invalid", c.ID, c.Repeat)
			}
			wantRepeat = c.Repeat
			wantTarget = promptBaseTokens + promptStepTokens*c.Repeat
		case "exact_8190":
			if c.Role != "baseline_v3" && c.Role != "candidate_v4" {
				return fmt.Errorf("case %s role invalid", c.ID)
			}
			wantRepeat = exactPromptRepeat
			wantTarget = exactPromptCount
		default:
			return fmt.Errorf("case %s prompt kind invalid %q", c.ID, c.PromptKind)
		}
		if c.ID != caseIDFor(c.PromptKind, wantRepeat, c.ChunkTokens, c.Role) {
			return fmt.Errorf("case %s id/repeat/chunk/role mismatch", c.ID)
		}
		if c.Repeat != wantRepeat || c.TargetPromptTokens != wantTarget || c.PromptTokens != wantTarget {
			return fmt.Errorf("case %s prompt token accounting mismatch", c.ID)
		}
		if c.ImageTokens != expectedImageTokens || c.TextPromptTokens != wantTarget-expectedImageTokens {
			return fmt.Errorf("case %s image/text token accounting mismatch", c.ID)
		}
		if !map[int]bool{256: true, 512: true, 1024: true}[c.ChunkTokens] {
			return fmt.Errorf("case %s chunk tokens=%d invalid", c.ID, c.ChunkTokens)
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
		if c.PromptKind == "exact_8190" {
			if c.PromptTokens+c.GeneratedTokens != maxTextLen || c.FinishReason != "max_new_tokens" {
				return fmt.Errorf("case %s exact-8190 boundary mismatch", c.ID)
			}
		}
		if c.GPUMemory.Sampler != "nvidia-smi memory.used" || c.GPUMemory.IntervalMS != 100 ||
			c.GPUMemory.Samples <= 0 || c.GPUMemory.PeakMiB <= 0 || c.GPUMemory.IdleBeforeMiB <= 0 ||
			c.GPUMemory.PostMiB <= 0 ||
			c.GPUMemory.SamplerError != "" {
			return fmt.Errorf("case %s GPU memory sampling invalid", c.ID)
		}
		if c.TotalMS <= 0 || c.PrefillMS <= 0 || c.DecodeMS < 0 || c.WallSeconds <= 0 || c.EngineInitMS <= 0 {
			return fmt.Errorf("case %s timing fields invalid", c.ID)
		}
	}
	if len(byID) != expectedCaseCount {
		return fmt.Errorf("case map count=%d want %d", len(byID), expectedCaseCount)
	}
	for _, repeat := range repeatMatrix {
		for _, role := range roleOrder {
			var ref []int
			for i, chunk := range standardChunks {
				c := byID[caseIDFor("repeat", repeat, chunk, role)]
				if i == 0 {
					ref = c.Tokens
				} else if !reflect.DeepEqual(c.Tokens, ref) {
					return fmt.Errorf("repeat %d role %s tokens differ across chunks", repeat, role)
				}
			}
		}
		for _, chunk := range standardChunks {
			b := byID[caseIDFor("repeat", repeat, chunk, "baseline_v3")]
			c := byID[caseIDFor("repeat", repeat, chunk, "candidate_v4")]
			if !tokensClose(b.Tokens, c.Tokens, coordTokenMinID, coordTokenMaxID, coordTokenMaxDelta) {
				return fmt.Errorf("repeat %d chunk %d tokens not close across roles", repeat, chunk)
			}
		}
	}
	for _, role := range roleOrder {
		var ref []int
		for i, chunk := range standardChunks {
			c := byID[caseIDFor("exact_8190", exactPromptRepeat, chunk, role)]
			if i == 0 {
				ref = c.Tokens
			} else if !reflect.DeepEqual(c.Tokens, ref) {
				return fmt.Errorf("exact-8190 role %s tokens differ across chunks", role)
			}
		}
	}
	for _, chunk := range standardChunks {
		b := byID[caseIDFor("exact_8190", exactPromptRepeat, chunk, "baseline_v3")]
		c := byID[caseIDFor("exact_8190", exactPromptRepeat, chunk, "candidate_v4")]
		if !tokensClose(b.Tokens, c.Tokens, coordTokenMinID, coordTokenMaxID, coordTokenMaxDelta) {
			return fmt.Errorf("exact-8190 chunk %d tokens not close across roles", chunk)
		}
	}
	if len(rep.Analysis.Paired) != 12 {
		return fmt.Errorf("paired comparison count=%d want 12", len(rep.Analysis.Paired))
	}
	rowIndex := 0
	for _, kind := range []string{"repeat", "exact_8190"} {
		if kind == "repeat" {
			for _, repeat := range repeatMatrix {
				for _, chunk := range standardChunks {
					p := rep.Analysis.Paired[rowIndex]
					rowIndex++
					if p.PromptKind != kind || p.Repeat != repeat || p.ChunkTokens != chunk ||
						p.TargetPromptTokens != promptBaseTokens+promptStepTokens*repeat ||
						p.BaselineID != caseIDFor(kind, repeat, chunk, "baseline_v3") ||
						p.CandidateID != caseIDFor(kind, repeat, chunk, "candidate_v4") ||
						!p.TokensClose || !p.PromptTokensEqual || !p.ImageTokensEqual || !p.CandidateFaster ||
						p.Speedup <= 1.0 || p.BaselineTotalMS <= 0 || p.CandidateTotalMS <= 0 ||
						p.BaselinePeakMiB <= 0 || p.CandidatePeakMiB <= 0 {
						return fmt.Errorf("paired comparison %s repeat %d chunk %d invalid", kind, repeat, chunk)
					}
					b := byID[p.BaselineID]
					c := byID[p.CandidateID]
					if p.BaselineTotalMS != b.TotalMS || p.CandidateTotalMS != c.TotalMS ||
						p.TokensEqual != reflect.DeepEqual(b.Tokens, c.Tokens) ||
						p.BaselinePeakMiB != b.GPUMemory.PeakMiB || p.CandidatePeakMiB != c.GPUMemory.PeakMiB {
						return fmt.Errorf("paired comparison %s repeat %d chunk %d does not match case rows", kind, repeat, chunk)
					}
				}
			}
		} else {
			for _, chunk := range standardChunks {
				p := rep.Analysis.Paired[rowIndex]
				rowIndex++
				if p.PromptKind != kind || p.Repeat != exactPromptRepeat || p.ChunkTokens != chunk ||
					p.TargetPromptTokens != exactPromptCount ||
					p.BaselineID != caseIDFor(kind, exactPromptRepeat, chunk, "baseline_v3") ||
					p.CandidateID != caseIDFor(kind, exactPromptRepeat, chunk, "candidate_v4") ||
					!p.TokensClose || !p.PromptTokensEqual || !p.ImageTokensEqual || !p.CandidateFaster ||
					p.Speedup <= 1.0 || p.BaselineTotalMS <= 0 || p.CandidateTotalMS <= 0 ||
					p.BaselinePeakMiB <= 0 || p.CandidatePeakMiB <= 0 {
					return fmt.Errorf("paired comparison %s chunk %d invalid", kind, chunk)
				}
				b := byID[p.BaselineID]
				c := byID[p.CandidateID]
				if p.BaselineTotalMS != b.TotalMS || p.CandidateTotalMS != c.TotalMS ||
					p.TokensEqual != reflect.DeepEqual(b.Tokens, c.Tokens) ||
					p.BaselinePeakMiB != b.GPUMemory.PeakMiB || p.CandidatePeakMiB != c.GPUMemory.PeakMiB {
					return fmt.Errorf("paired comparison %s chunk %d does not match case rows", kind, chunk)
				}
			}
		}
	}
	for _, summaries := range [][]chunkSummary{rep.Analysis.ChunkSummariesV4, rep.Analysis.ChunkSummariesV3} {
		if len(summaries) != 4 {
			return fmt.Errorf("chunk summary count=%d want 4", len(summaries))
		}
		for _, s := range summaries {
			if len(s.Points) != 3 {
				return fmt.Errorf("chunk summary points=%d want 3", len(s.Points))
			}
			for i, pt := range s.Points {
				if pt.ChunkTokens != standardChunks[i] || !pt.Completed || pt.TotalMS <= 0 ||
					pt.PeakMiB <= 0 || len(pt.Tokens) != maxNewTokens {
					return fmt.Errorf("chunk summary point %s invalid", pt.CaseID)
				}
			}
			if s.FastestTotalMS <= 0 || s.SlowestTotalMS <= 0 || s.MaxMinRatio <= 0 ||
				s.MaxMinRatio > chunkCliffFactor || s.SlowestTotalMS+s.FastestTotalMS < 0 {
				return fmt.Errorf("chunk summary ratio invalid: %f", s.MaxMinRatio)
			}
		}
	}
	if rep.Analysis.MaxChunkRatioV4 <= 0 || rep.Analysis.MaxChunkRatioV4 > chunkCliffFactor ||
		rep.Analysis.MaxChunkRatioV3 <= 0 || rep.Analysis.MaxChunkRatioV3 > chunkCliffFactor {
		return errors.New("analysis max chunk ratio invalid")
	}
	if len(rep.RuntimeSources) != expectedRuntimeSources {
		return fmt.Errorf("runtime source count=%d want %d", len(rep.RuntimeSources), expectedRuntimeSources)
	}
	for _, p := range expectedRuntimeSourcePaths {
		f, ok := rep.RuntimeSources[p]
		if !ok || len(f.SHA256) != 64 || f.Bytes <= 0 {
			return fmt.Errorf("runtime source %s missing or malformed", p)
		}
	}
	if rep.PublishedArtifact.Manifest.SHA256 != publishedManifestSHA || rep.PublishedArtifact.Manifest.Bytes != publishedManifestBytes ||
		rep.PublishedArtifact.Decoder.SHA256 != publishedDecoderSHA || rep.PublishedArtifact.Decoder.Bytes != publishedDecoderBytes ||
		rep.PublishedArtifact.DecoderData.SHA256 != publishedDataSHA || rep.PublishedArtifact.DecoderData.Bytes != publishedDataBytes ||
		rep.PublishedArtifact.DecoderRel != "fp16/decoder.onnx" || rep.PublishedArtifact.DecoderDataRel != "fp16/decoder.onnx.data" ||
		rep.PublishedArtifact.GraphContractVersion != 3 || rep.PublishedArtifact.ActiveVariant != publishedActiveVariant ||
		rep.PublishedArtifact.Variant != "fp16" ||
		!rep.PublishedArtifact.ManifestUnchanged || !rep.PublishedArtifact.DecoderUnchanged || !rep.PublishedArtifact.DataUnchanged {
		return errors.New("published artifact evidence mismatch")
	}
	if rep.CandidateArtifact.Manifest.SHA256 != candidateManifestSHA || rep.CandidateArtifact.Manifest.Bytes != candidateManifestBytes ||
		rep.CandidateArtifact.Decoder.SHA256 != candidateDecoderSHA || rep.CandidateArtifact.Decoder.Bytes != candidateDecoderBytes ||
		rep.CandidateArtifact.DecoderData.SHA256 != publishedDataSHA || rep.CandidateArtifact.DecoderData.Bytes != publishedDataBytes ||
		rep.CandidateArtifact.DecoderRel != "fp16/decoder.onnx" || rep.CandidateArtifact.DecoderDataRel != "fp16/decoder.onnx.data" ||
		rep.CandidateArtifact.GraphContractVersion != 4 || rep.CandidateArtifact.ActiveVariant != candidateActiveVariant ||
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
		ev.DecoderDataRel != "fp16/decoder.onnx.data" ||
		ev.DecoderDataSHA256 != publishedDataSHA || ev.DecoderDataBytes != publishedDataBytes ||
		ev.OutputScatterNDNodes != 0 || ev.OutputDynamicKVNodes != 56 || ev.ConcatAxis != 2 {
		return errors.New("conversion evidence mismatch")
	}
	cfg := rep.Config
	if cfg.ModelFamily != "wevisone-vl" ||
		cfg.ModelRevision != "tencent/WeVisOne-VL-2B@fcf8c8ca7fa481b514005ef591c8b72bed39618a" ||
		cfg.WeightsSHA256 != "5a843ab41b29946a712608a8f27e04149c5923d979d93973dac14ca4565f5f9e" ||
		cfg.Variant != "fp16" || cfg.Precision != "fp16" || cfg.ThresholdVersion != "m4-fp16-thresholds-v2" ||
		cfg.GraphContractBaseline != 3 || cfg.GraphContractCandidate != 4 ||
		cfg.PublishedActiveVariant != "fp32" || cfg.CandidateActiveVariant != "fp16" ||
		cfg.FixtureName != "small_96x64" || cfg.FixtureSHA256 != fixtureSHA ||
		cfg.PromptPrefix != longPrefix || cfg.PromptSuffix != longSuffix ||
		cfg.ExactPromptSuffix != exactPromptSuffix || cfg.ExactPromptRepeat != exactPromptRepeat ||
		cfg.ExactPromptTokens != exactPromptCount || cfg.PromptBaseTokens != promptBaseTokens ||
		cfg.PromptStepTokens != promptStepTokens || cfg.ExpectedImageTokens != expectedImageTokens ||
		cfg.RunsPerCase != 1 || cfg.MaxNewTokens != maxNewTokens || cfg.MaxTextLen != maxTextLen ||
		cfg.SystemPrompt != systemPrompt || cfg.GPUIntervalMS != 100 ||
		cfg.CoordTokenMinID != coordTokenMinID || cfg.CoordTokenMaxID != coordTokenMaxID ||
		cfg.CoordTokenMaxDelta != coordTokenMaxDelta ||
		!reflect.DeepEqual(cfg.RepeatMatrix, []int{1000, 2000, 2500}) ||
		!reflect.DeepEqual(cfg.ChunkTokens, []int{256, 512, 1024}) ||
		!reflect.DeepEqual(cfg.Roles, []string{"baseline_v3", "candidate_v4"}) {
		return errors.New("run config mismatch")
	}
	ref := rep.Reference
	if ref.Phase47ConversionRecordSHA != conversionRecordSHA || ref.Phase47OutputDynamicKVNodes != 56 ||
		ref.Phase47OutputScatterNDNodes != 0 || ref.ExistingChunkCliffFactor != chunkCliffFactor ||
		ref.ProductionDefaultChunkToken != 1024 || ref.ProductionDefaultChanged || ref.Phase39ReferenceAvailable {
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
		return errors.New("report content does not match frozen Phase 49 expected report")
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

func manifestGraphVersion(v any) int {
	switch x := v.(type) {
	case float64:
		return int(x)
	case int:
		return x
	case string:
		n, _ := strconv.Atoi(x)
		return n
	default:
		return -1
	}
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
	if m.VLM.ModelFamily != "wevisone-vl" ||
		m.VLM.ModelRevision != "tencent/WeVisOne-VL-2B@fcf8c8ca7fa481b514005ef591c8b72bed39618a" ||
		m.VLM.WeightsSHA256 != "5a843ab41b29946a712608a8f27e04149c5923d979d93973dac14ca4565f5f9e" {
		return fmt.Errorf("%s manifest source metadata mismatch", role)
	}
	if manifestGraphVersion(m.VLM.GraphContractVersion) != artifact.GraphContractVersion {
		return fmt.Errorf("%s manifest graph_contract_version=%v want %d", role, m.VLM.GraphContractVersion, artifact.GraphContractVersion)
	}
	if m.VLM.Quantization.ActiveVariant != artifact.ActiveVariant {
		return fmt.Errorf("%s manifest active_variant=%q want %q", role, m.VLM.Quantization.ActiveVariant, artifact.ActiveVariant)
	}
	if _, ok := m.VLM.Quantization.Variants["fp16"]; !ok {
		return fmt.Errorf("%s manifest missing fp16 variant", role)
	}
	if _, ok := m.VLM.Quantization.Variants["int8-qdq"]; ok {
		return fmt.Errorf("%s manifest must not publish int8-qdq variant", role)
	}
	switch role {
	case "published-2b":
		if _, ok := m.VLM.Quantization.Variants["fp32"]; !ok {
			return errors.New("published 2B manifest missing fp32 variant")
		}
	case "candidate-2b":
		if _, ok := m.VLM.Quantization.Variants["fp32"]; ok {
			return errors.New("candidate 2B manifest unexpectedly has fp32 variant")
		}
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
	if lines[0] != "# schema "+phase49SourceSchema || lines[1] != "# roots "+phase49SourceRoots || lines[2] != "# suffixes "+phase49SourceSuffix {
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
	if agg != phase49SourceAggregate || fileCount != phase49SourceFiles || manifestLines != phase49SourceLines {
		return fmt.Errorf("source manifest aggregate/files/lines not frozen: aggregate=%s files=%d lines=%d", agg, fileCount, manifestLines)
	}
	for _, e := range entries {
		if strings.Contains(e.Path, "wevisone2blongctxcheck") {
			return fmt.Errorf("source manifest includes self-referential checker path %s", e.Path)
		}
		allowed := false
		for _, root := range strings.Split(phase49SourceRoots, ",") {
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
		"vision/wevisone/engine.go",
		"tools/vlm_m49/02_hash_sources.py",
		"tools/vlm_m49/wevisone2blongctx/main.go",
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

func run(reportPath, expectedSHA, manifest2B, expectedManifest2BSHA, candidateManifest, expectedCandidateSHA, conversionRecord, sourceManifest, repoRoot string) error {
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
	if manifest2B == "" && expectedManifest2BSHA != "" {
		return errors.New("expected 2b manifest sha provided without -manifest-2b")
	}
	if manifest2B != "" {
		if expectedManifest2BSHA == "" {
			expectedManifest2BSHA = publishedManifestSHA
		}
		if expectedManifest2BSHA != publishedManifestSHA {
			return fmt.Errorf("expected 2b manifest sha=%s want frozen %s", expectedManifest2BSHA, publishedManifestSHA)
		}
		if err := bindManifest("published-2b", manifest2B, rep.PublishedArtifact); err != nil {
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
		if err := bindManifest("candidate-2b", candidateManifest, rep.CandidateArtifact); err != nil {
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
	if manifest2B != "" {
		fmt.Printf("BOUND manifest_2b_sha256=%s active_variant=%s graph_contract=%d\n",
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
			sourceManifest, phase49SourceSchema, len(rep.RuntimeSources))
	}
	return nil
}

func main() {
	reportPath := flag.String("report", reportPathDefault, "frozen Phase 49 report JSON")
	expectedSHA := flag.String("expected-sha256", reportSHA256, "expected report SHA-256")
	manifest2B := flag.String("manifest-2b", "", "published 2B manifest.json to bind")
	expectedManifest2BSHA := flag.String("expected-2b-manifest-sha256", "", "expected published 2B manifest SHA-256")
	candidateManifest := flag.String("candidate-manifest", "", "optional candidate 2B v4 manifest.json to bind")
	expectedCandidateSHA := flag.String("expected-candidate-manifest-sha256", "", "expected candidate manifest SHA-256")
	conversionRecord := flag.String("record-2b", "", "optional Phase 47 2B conversion record JSON to bind")
	sourceManifest := flag.String("source-manifest", "", "Phase 49 source manifest to verify")
	repoRoot := flag.String("repo-root", "", "repository root for source file re-hash verification")
	flag.Parse()
	if err := run(*reportPath, *expectedSHA, *manifest2B, *expectedManifest2BSHA, *candidateManifest, *expectedCandidateSHA, *conversionRecord, *sourceManifest, *repoRoot); err != nil {
		fmt.Fprintf(os.Stderr, "%s %v\n", checkerPrefix, err)
		os.Exit(1)
	}
}
