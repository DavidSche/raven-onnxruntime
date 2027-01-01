// Command qwen3vl4blongctxcheck validates the frozen Phase 50 Qwen3-VL-4B
// contract-v4 long-context coverage report and optionally binds it to the
// published/candidate manifests, the Phase 47 4B conversion record and the
// Phase 50 source manifest.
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
	reportSchema           = "m50-qwen3vl-4b-v4-longctx-report-v1"
	reportType             = "vlm_m50_qwen3vl_4b_v4_long_context_coverage"
	runnerPrefix           = "qwen3vl4blongctx:"
	checkerPrefix          = "qwen3vl4blongctxcheck:"
	reportSHA256           = "88b0b7cf09309cd6d9f6a8a22a04cad6053b0b9e4fa9776c623218a3cf87e1ba"
	reportBytes            = 61647
	reportPathDefault      = "tools/vlm_m50/out/long-context-v4-report.json"
	adoptionStatus         = "coverage_evidence_only_candidate_not_published"
	expectedGateCount      = 18
	expectedCaseCount      = 24
	expectedRuntimeSources = 5

	publishedManifestSHA   = "5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782"
	publishedManifestBytes = 14984
	publishedActiveVariant = "fp16"
	publishedDecoderSHA    = "fbeaa4a7fa493fea9c58c89c814fa1c07345288b3541726da43864d1905f636e"
	publishedDecoderBytes  = 765660
	publishedDataSHA       = "40b4528e8b106332adb14aa0602715e2eabea3991785852a78decee58ba89cf7"
	publishedDataBytes     = 8044544000

	candidateManifestSHA   = "e69b79bc434e4bc3ae89a5e397d41d8c6eaa279ff8247d05d24b2e800d29d353"
	candidateManifestBytes = 14984
	candidateActiveVariant = "fp16"
	candidateDecoderSHA    = "6206130dbd2829dcb137c4dcd087daf8d9aa9cb4998b3b80f6d8de1f00d35b0c"
	candidateDecoderBytes  = 766560

	conversionRecordSHA   = "5b8a72ab20c3ea9acc5c947dac46c9b208c966d5806a047359b4d1bca02de016"
	conversionRecordBytes = 5435
	conversionSchema      = "m47-dynamic-kv-graph-conversion-v1"

	fixtureSHA          = "c5d4fa12c6cbdd8d6b005c2d1cce889ff589decfe3979760a34de2c5106beb3e"
	chunkCliffFactor    = 3.0
	coordTokenMinID     = 151669
	coordTokenMaxID     = 152669
	coordTokenMaxDelta  = 2
	expectedImageTokens = 70
	maxNewTokens        = 2
	maxTextLen          = 8192
	promptBaseTokens    = 86
	promptStepTokens    = 3
	exactPromptRepeat   = 2700
	exactPromptCount    = 8190
	longPrefix          = "benchmark context token "
	longSuffix          = "What is in this image?"
	exactPromptFiller   = " padding context now"
	exactPromptSuffix   = "What is in this image?"
	systemPrompt        = ""

	phase50SourceSchema    = "phase50-qwen3vl4b-v4-longctx-source-manifest-v1"
	phase50SourceRoots     = "vision/vlm,vision/qwen3vl,tools/vlm_m50"
	phase50SourceSuffix    = ".go,.py"
	phase50SourceAggregate = "49d199218e1558e706ab7a2d81722f1ce5637bd0280f1d634ebee4524ea64249"
	phase50SourceFiles     = 75
	phase50SourceLines     = 25066
)

var (
	standardChunks  = []int{256, 512, 1024}
	repeatMatrix    = []int{1000, 2000, 2500}
	roleOrder       = []string{"baseline_v3", "candidate_v4"}
	expectedGateIDs = []string{
		"published_4b_manifest_unchanged",
		"candidate_4b_artifact_matches_conversion_record",
		"candidate_4b_artifact_unchanged_after_runs",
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
		"vision/qwen3vl/qwen3vl.go",
		"tools/vlm_m50/qwen3vl4blongctx/main.go",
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
	Phase47ConversionRecordSHA  string  `json:"phase47_4b_conversion_record_sha256"`
	Phase47OutputDynamicKVNodes int     `json:"phase47_output_dynamic_kv_concat_nodes"`
	Phase47OutputScatterNDNodes int     `json:"phase47_output_scatternd_nodes"`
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
	Phase39ReferenceAvailable   bool    `json:"phase39_4b_longctx_reference_available"`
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
	ExactPromptFiller      string   `json:"exact_prompt_filler"`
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
  "schema": "m50-qwen3vl-4b-v4-longctx-report-v1",
  "report_type": "vlm_m50_qwen3vl_4b_v4_long_context_coverage",
  "generated_at": "2027-01-01T06:53:46Z",
  "runner_prefix": "qwen3vl4blongctx:",
  "method": "Live Go vision/vlm + vision/qwen3vl runtime on one Windows x64 host (NVIDIA GeForce RTX 4070 Ti 12 GiB, ONNX Runtime 1.32.0 CUDA EP require_gpu strict) with one independent child subprocess per case, fresh engine per case, greedy max_new=2, system_prompt empty, max_text_len=8192; candidate graph contract v4 from the repository-external Phase 47 conversion with manifest/decoder/data/conversion-record SHA binding, fresh published contract-v3 paired baseline for all 12 prompt/chunk rows, repeat-1000/2000/2500 chunk sweeps 256/512/1024, exact 8190-token prompt via 2700 repeated prefix plus fixed filler and suffix for chunks 256/512/1024, whole-device nvidia-smi memory.used sampled at 100 ms, single run per case; no production default change.",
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
    "model_family": "qwen3-vl",
    "model_revision": "Qwen/Qwen3-VL-4B-Instruct@ebb281ec70b05090aa6165b016eac8ec08e71b17",
    "weights_sha256": "0b6fede7f8ae1facb47bac46b1e1e68189aa9a5dacce38a6ce12ddf0966d3209",
    "variant": "fp16",
    "precision": "fp16",
    "threshold_version": "m4-fp16-thresholds-v2",
    "graph_contract_baseline": 3,
    "graph_contract_candidate": 4,
    "published_active_variant": "fp16",
    "candidate_active_variant": "fp16",
    "fixture_name": "small_96x64",
    "fixture_sha256": "c5d4fa12c6cbdd8d6b005c2d1cce889ff589decfe3979760a34de2c5106beb3e",
    "prompt_prefix": "benchmark context token ",
    "prompt_suffix": "What is in this image?",
    "exact_prompt_filler": " padding context now",
    "exact_prompt_suffix": "What is in this image?",
    "exact_prompt_repeat": 2700,
    "exact_prompt_tokens": 8190,
    "prompt_base_tokens": 86,
    "prompt_step_tokens": 3,
    "expected_image_tokens": 70,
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
    "system_prompt": "",
    "gpu_sample_interval_ms": 100,
    "coord_token_min_id": 151669,
    "coord_token_max_id": 152669,
    "coord_token_max_delta": 2
  },
  "published_artifact": {
    "model_dir": "models/vlm/qwen3-vl-4b-onnx",
    "manifest": {
      "sha256": "5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782",
      "bytes": 14984
    },
    "active_variant": "fp16",
    "variant": "fp16",
    "decoder_rel": "fp16/decoder.onnx",
    "decoder": {
      "sha256": "fbeaa4a7fa493fea9c58c89c814fa1c07345288b3541726da43864d1905f636e",
      "bytes": 765660
    },
    "decoder_data_rel": "fp16/decoder.onnx.data",
    "decoder_data": {
      "sha256": "40b4528e8b106332adb14aa0602715e2eabea3991785852a78decee58ba89cf7",
      "bytes": 8044544000
    },
    "graph_contract_version": 3,
    "manifest_unchanged": true,
    "decoder_unchanged": true,
    "data_unchanged": true
  },
  "candidate_artifact": {
    "model_dir": "../_vlm_m47/4b-v4",
    "manifest": {
      "sha256": "e69b79bc434e4bc3ae89a5e397d41d8c6eaa279ff8247d05d24b2e800d29d353",
      "bytes": 14984
    },
    "active_variant": "fp16",
    "variant": "fp16",
    "decoder_rel": "fp16/decoder.onnx",
    "decoder": {
      "sha256": "6206130dbd2829dcb137c4dcd087daf8d9aa9cb4998b3b80f6d8de1f00d35b0c",
      "bytes": 766560
    },
    "decoder_data_rel": "fp16/decoder.onnx.data",
    "decoder_data": {
      "sha256": "40b4528e8b106332adb14aa0602715e2eabea3991785852a78decee58ba89cf7",
      "bytes": 8044544000
    },
    "graph_contract_version": 4,
    "manifest_unchanged": true,
    "decoder_unchanged": true,
    "data_unchanged": true
  },
  "conversion_evidence": {
    "record_sha256": "5b8a72ab20c3ea9acc5c947dac46c9b208c966d5806a047359b4d1bca02de016",
    "record_bytes": 5435,
    "schema": "m47-dynamic-kv-graph-conversion-v1",
    "variant": "fp16",
    "graph_contract_version_in": 3,
    "graph_contract_version_out": 4,
    "source_manifest_sha256": "5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782",
    "source_manifest_bytes": 14984,
    "output_manifest_sha256": "e69b79bc434e4bc3ae89a5e397d41d8c6eaa279ff8247d05d24b2e800d29d353",
    "output_manifest_bytes": 14984,
    "source_decoder_sha256": "fbeaa4a7fa493fea9c58c89c814fa1c07345288b3541726da43864d1905f636e",
    "source_decoder_bytes": 765660,
    "output_decoder_sha256": "6206130dbd2829dcb137c4dcd087daf8d9aa9cb4998b3b80f6d8de1f00d35b0c",
    "output_decoder_bytes": 766560,
    "decoder_data_rel": "fp16/decoder.onnx.data",
    "decoder_data_sha256": "40b4528e8b106332adb14aa0602715e2eabea3991785852a78decee58ba89cf7",
    "decoder_data_bytes": 8044544000,
    "output_scatternd_nodes": 0,
    "output_dynamic_kv_concat_nodes": 72,
    "concat_axis": 2,
    "transformation": "ScatterND(past, shared_indices, updates) -\u003e Concat(past, updates, axis=2); prune dead index-generation nodes; annotate past_len/present_len/mask_len",
    "published_artifact_modified": false,
    "source_bindings_match": true,
    "candidate_bindings_match": true
  },
  "runtime_sources": {
    "tools/vlm_m50/qwen3vl4blongctx/main.go": {
      "sha256": "f8ae89952a6ed8d1ed1b0a30e5058ae609d8f14c9880a64866323fce0648d50a",
      "bytes": 57757
    },
    "vision/qwen3vl/qwen3vl.go": {
      "sha256": "2a12dc188c4e2bd39f17ec60c502e7dd67b2ce5099d14c467cb5ee0fba53b55a",
      "bytes": 12521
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
    }
  },
  "reference": {
    "phase47_4b_conversion_record_sha256": "5b8a72ab20c3ea9acc5c947dac46c9b208c966d5806a047359b4d1bca02de016",
    "phase47_output_dynamic_kv_concat_nodes": 72,
    "phase47_output_scatternd_nodes": 0,
    "phase39_prompt_tokens": 7586,
    "phase39_tokens": [
      785,
      2168
    ],
    "phase39_wall_seconds": 188.80291,
    "phase39_peak_gpu_mib": 11935,
    "phase47_wall_seconds": 94.17,
    "phase47_peak_gpu_mib": 11867,
    "phase47_chunk_tokens": 256,
    "existing_chunk_cliff_factor": 3,
    "production_default_chunk_tokens": 1024,
    "production_default_changed": false,
    "phase39_4b_longctx_reference_available": true
  },
  "cases": [
    {
      "id": "repeat_1000_baseline_v3_chunk_256",
      "group": "repeat_1000",
      "role": "baseline_v3",
      "prompt_kind": "repeat",
      "repeat": 1000,
      "target_prompt_tokens": 3086,
      "prefill_chunk_tokens": 256,
      "expected_prefill_chunks": 13,
      "max_new_tokens": 2,
      "graph_contract_version": 3,
      "provider": "cuda",
      "strict_ep": true,
      "cuda_initialized": true,
      "fallback_reason": "",
      "variant": "fp16",
      "activation_dtype": "float16",
      "hash_verify_enabled": true,
      "engine_init_ms": 10230.547,
      "prompt_tokens": 3086,
      "image_tokens": 70,
      "text_prompt_tokens": 3016,
      "generated_tokens": 2,
      "prefill_chunks": 13,
      "finish_reason": "max_new_tokens",
      "tokens": [
        785,
        2168
      ],
      "tokens_sha256": "1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6",
      "prefill_ms": 1692.606,
      "decode_ms": 38.328,
      "total_ms": 1783.553,
      "wall_seconds": 1.783553,
      "completed": true,
      "error": "",
      "gpu_memory": {
        "sampler": "nvidia-smi memory.used",
        "interval_ms": 100,
        "samples": 119,
        "idle_before_mib": 414,
        "peak_mib": 10743,
        "post_mib": 414,
        "sampler_error": ""
      }
    },
    {
      "id": "repeat_1000_baseline_v3_chunk_512",
      "group": "repeat_1000",
      "role": "baseline_v3",
      "prompt_kind": "repeat",
      "repeat": 1000,
      "target_prompt_tokens": 3086,
      "prefill_chunk_tokens": 512,
      "expected_prefill_chunks": 7,
      "max_new_tokens": 2,
      "graph_contract_version": 3,
      "provider": "cuda",
      "strict_ep": true,
      "cuda_initialized": true,
      "fallback_reason": "",
      "variant": "fp16",
      "activation_dtype": "float16",
      "hash_verify_enabled": true,
      "engine_init_ms": 10363.204,
      "prompt_tokens": 3086,
      "image_tokens": 70,
      "text_prompt_tokens": 3016,
      "generated_tokens": 2,
      "prefill_chunks": 7,
      "finish_reason": "max_new_tokens",
      "tokens": [
        785,
        2168
      ],
      "tokens_sha256": "1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6",
      "prefill_ms": 1549.79,
      "decode_ms": 41.206,
      "total_ms": 1638.804,
      "wall_seconds": 1.638804,
      "completed": true,
      "error": "",
      "gpu_memory": {
        "sampler": "nvidia-smi memory.used",
        "interval_ms": 100,
        "samples": 119,
        "idle_before_mib": 414,
        "peak_mib": 11033,
        "post_mib": 414,
        "sampler_error": ""
      }
    },
    {
      "id": "repeat_1000_baseline_v3_chunk_1024",
      "group": "repeat_1000",
      "role": "baseline_v3",
      "prompt_kind": "repeat",
      "repeat": 1000,
      "target_prompt_tokens": 3086,
      "prefill_chunk_tokens": 1024,
      "expected_prefill_chunks": 4,
      "max_new_tokens": 2,
      "graph_contract_version": 3,
      "provider": "cuda",
      "strict_ep": true,
      "cuda_initialized": true,
      "fallback_reason": "",
      "variant": "fp16",
      "activation_dtype": "float16",
      "hash_verify_enabled": true,
      "engine_init_ms": 10193.987,
      "prompt_tokens": 3086,
      "image_tokens": 70,
      "text_prompt_tokens": 3016,
      "generated_tokens": 2,
      "prefill_chunks": 4,
      "finish_reason": "max_new_tokens",
      "tokens": [
        785,
        2168
      ],
      "tokens_sha256": "1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6",
      "prefill_ms": 1491.179,
      "decode_ms": 42.026,
      "total_ms": 1582.302,
      "wall_seconds": 1.582302,
      "completed": true,
      "error": "",
      "gpu_memory": {
        "sampler": "nvidia-smi memory.used",
        "interval_ms": 100,
        "samples": 117,
        "idle_before_mib": 414,
        "peak_mib": 11649,
        "post_mib": 414,
        "sampler_error": ""
      }
    },
    {
      "id": "repeat_2000_baseline_v3_chunk_256",
      "group": "repeat_2000",
      "role": "baseline_v3",
      "prompt_kind": "repeat",
      "repeat": 2000,
      "target_prompt_tokens": 6086,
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
      "engine_init_ms": 10141.962,
      "prompt_tokens": 6086,
      "image_tokens": 70,
      "text_prompt_tokens": 6016,
      "generated_tokens": 2,
      "prefill_chunks": 24,
      "finish_reason": "max_new_tokens",
      "tokens": [
        785,
        2168
      ],
      "tokens_sha256": "1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6",
      "prefill_ms": 4800.497,
      "decode_ms": 41.24,
      "total_ms": 4893.765,
      "wall_seconds": 4.893765,
      "completed": true,
      "error": "",
      "gpu_memory": {
        "sampler": "nvidia-smi memory.used",
        "interval_ms": 100,
        "samples": 150,
        "idle_before_mib": 414,
        "peak_mib": 11589,
        "post_mib": 414,
        "sampler_error": ""
      }
    },
    {
      "id": "repeat_2000_baseline_v3_chunk_512",
      "group": "repeat_2000",
      "role": "baseline_v3",
      "prompt_kind": "repeat",
      "repeat": 2000,
      "target_prompt_tokens": 6086,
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
      "engine_init_ms": 10147.082,
      "prompt_tokens": 6086,
      "image_tokens": 70,
      "text_prompt_tokens": 6016,
      "generated_tokens": 2,
      "prefill_chunks": 12,
      "finish_reason": "max_new_tokens",
      "tokens": [
        785,
        2168
      ],
      "tokens_sha256": "1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6",
      "prefill_ms": 30803.655,
      "decode_ms": 38.955,
      "total_ms": 30899.265,
      "wall_seconds": 30.899265,
      "completed": true,
      "error": "",
      "gpu_memory": {
        "sampler": "nvidia-smi memory.used",
        "interval_ms": 100,
        "samples": 410,
        "idle_before_mib": 414,
        "peak_mib": 11873,
        "post_mib": 414,
        "sampler_error": ""
      }
    },
    {
      "id": "repeat_2000_baseline_v3_chunk_1024",
      "group": "repeat_2000",
      "role": "baseline_v3",
      "prompt_kind": "repeat",
      "repeat": 2000,
      "target_prompt_tokens": 6086,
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
      "engine_init_ms": 10226.369,
      "prompt_tokens": 6086,
      "image_tokens": 70,
      "text_prompt_tokens": 6016,
      "generated_tokens": 2,
      "prefill_chunks": 6,
      "finish_reason": "max_new_tokens",
      "tokens": [
        785,
        2168
      ],
      "tokens_sha256": "1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6",
      "prefill_ms": 76084.374,
      "decode_ms": 39.859,
      "total_ms": 76173.348,
      "wall_seconds": 76.173348,
      "completed": true,
      "error": "",
      "gpu_memory": {
        "sampler": "nvidia-smi memory.used",
        "interval_ms": 100,
        "samples": 864,
        "idle_before_mib": 414,
        "peak_mib": 11897,
        "post_mib": 414,
        "sampler_error": ""
      }
    },
    {
      "id": "repeat_2500_baseline_v3_chunk_256",
      "group": "repeat_2500",
      "role": "baseline_v3",
      "prompt_kind": "repeat",
      "repeat": 2500,
      "target_prompt_tokens": 7586,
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
      "engine_init_ms": 10224.396,
      "prompt_tokens": 7586,
      "image_tokens": 70,
      "text_prompt_tokens": 7516,
      "generated_tokens": 2,
      "prefill_chunks": 30,
      "finish_reason": "max_new_tokens",
      "tokens": [
        785,
        2168
      ],
      "tokens_sha256": "1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6",
      "prefill_ms": 113299.086,
      "decode_ms": 42.31,
      "total_ms": 113396.243,
      "wall_seconds": 113.396243,
      "completed": true,
      "error": "",
      "gpu_memory": {
        "sampler": "nvidia-smi memory.used",
        "interval_ms": 100,
        "samples": 1235,
        "idle_before_mib": 414,
        "peak_mib": 11886,
        "post_mib": 411,
        "sampler_error": ""
      }
    },
    {
      "id": "repeat_2500_baseline_v3_chunk_512",
      "group": "repeat_2500",
      "role": "baseline_v3",
      "prompt_kind": "repeat",
      "repeat": 2500,
      "target_prompt_tokens": 7586,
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
      "engine_init_ms": 10323.244,
      "prompt_tokens": 7586,
      "image_tokens": 70,
      "text_prompt_tokens": 7516,
      "generated_tokens": 2,
      "prefill_chunks": 15,
      "finish_reason": "max_new_tokens",
      "tokens": [
        785,
        2168
      ],
      "tokens_sha256": "1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6",
      "prefill_ms": 142675.405,
      "decode_ms": 43.481,
      "total_ms": 142776.372,
      "wall_seconds": 142.776372,
      "completed": true,
      "error": "",
      "gpu_memory": {
        "sampler": "nvidia-smi memory.used",
        "interval_ms": 100,
        "samples": 1531,
        "idle_before_mib": 411,
        "peak_mib": 11900,
        "post_mib": 411,
        "sampler_error": ""
      }
    },
    {
      "id": "repeat_2500_baseline_v3_chunk_1024",
      "group": "repeat_2500",
      "role": "baseline_v3",
      "prompt_kind": "repeat",
      "repeat": 2500,
      "target_prompt_tokens": 7586,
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
      "engine_init_ms": 10256.03,
      "prompt_tokens": 7586,
      "image_tokens": 70,
      "text_prompt_tokens": 7516,
      "generated_tokens": 2,
      "prefill_chunks": 8,
      "finish_reason": "max_new_tokens",
      "tokens": [
        785,
        2168
      ],
      "tokens_sha256": "1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6",
      "prefill_ms": 182388.053,
      "decode_ms": 40.735,
      "total_ms": 182485.614,
      "wall_seconds": 182.485614,
      "completed": true,
      "error": "",
      "gpu_memory": {
        "sampler": "nvidia-smi memory.used",
        "interval_ms": 100,
        "samples": 1929,
        "idle_before_mib": 411,
        "peak_mib": 11896,
        "post_mib": 411,
        "sampler_error": ""
      }
    },
    {
      "id": "exact_8190_baseline_v3_chunk_256",
      "group": "exact_8190",
      "role": "baseline_v3",
      "prompt_kind": "exact_8190",
      "repeat": 2700,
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
      "engine_init_ms": 10135.224,
      "prompt_tokens": 8190,
      "image_tokens": 70,
      "text_prompt_tokens": 8120,
      "generated_tokens": 2,
      "prefill_chunks": 32,
      "finish_reason": "max_new_tokens",
      "tokens": [
        785,
        2168
      ],
      "tokens_sha256": "1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6",
      "prefill_ms": 149373.616,
      "decode_ms": 43.999,
      "total_ms": 149474.444,
      "wall_seconds": 149.474444,
      "completed": true,
      "error": "",
      "gpu_memory": {
        "sampler": "nvidia-smi memory.used",
        "interval_ms": 100,
        "samples": 1596,
        "idle_before_mib": 411,
        "peak_mib": 11856,
        "post_mib": 415,
        "sampler_error": ""
      }
    },
    {
      "id": "exact_8190_baseline_v3_chunk_512",
      "group": "exact_8190",
      "role": "baseline_v3",
      "prompt_kind": "exact_8190",
      "repeat": 2700,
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
      "engine_init_ms": 10203.251,
      "prompt_tokens": 8190,
      "image_tokens": 70,
      "text_prompt_tokens": 8120,
      "generated_tokens": 2,
      "prefill_chunks": 16,
      "finish_reason": "max_new_tokens",
      "tokens": [
        785,
        2168
      ],
      "tokens_sha256": "1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6",
      "prefill_ms": 193594.612,
      "decode_ms": 44.132,
      "total_ms": 193694.593,
      "wall_seconds": 193.694593,
      "completed": true,
      "error": "",
      "gpu_memory": {
        "sampler": "nvidia-smi memory.used",
        "interval_ms": 100,
        "samples": 2039,
        "idle_before_mib": 415,
        "peak_mib": 11802,
        "post_mib": 415,
        "sampler_error": ""
      }
    },
    {
      "id": "exact_8190_baseline_v3_chunk_1024",
      "group": "exact_8190",
      "role": "baseline_v3",
      "prompt_kind": "exact_8190",
      "repeat": 2700,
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
      "engine_init_ms": 10193.167,
      "prompt_tokens": 8190,
      "image_tokens": 70,
      "text_prompt_tokens": 8120,
      "generated_tokens": 2,
      "prefill_chunks": 8,
      "finish_reason": "max_new_tokens",
      "tokens": [
        785,
        2168
      ],
      "tokens_sha256": "1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6",
      "prefill_ms": 224048.599,
      "decode_ms": 43.05,
      "total_ms": 224146.368,
      "wall_seconds": 224.146368,
      "completed": true,
      "error": "",
      "gpu_memory": {
        "sampler": "nvidia-smi memory.used",
        "interval_ms": 100,
        "samples": 2346,
        "idle_before_mib": 415,
        "peak_mib": 11844,
        "post_mib": 415,
        "sampler_error": ""
      }
    },
    {
      "id": "repeat_1000_candidate_v4_chunk_256",
      "group": "repeat_1000",
      "role": "candidate_v4",
      "prompt_kind": "repeat",
      "repeat": 1000,
      "target_prompt_tokens": 3086,
      "prefill_chunk_tokens": 256,
      "expected_prefill_chunks": 13,
      "max_new_tokens": 2,
      "graph_contract_version": 4,
      "provider": "cuda",
      "strict_ep": true,
      "cuda_initialized": true,
      "fallback_reason": "",
      "variant": "fp16",
      "activation_dtype": "float16",
      "hash_verify_enabled": true,
      "engine_init_ms": 10183.595,
      "prompt_tokens": 3086,
      "image_tokens": 70,
      "text_prompt_tokens": 3016,
      "generated_tokens": 2,
      "prefill_chunks": 13,
      "finish_reason": "max_new_tokens",
      "tokens": [
        785,
        2168
      ],
      "tokens_sha256": "1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6",
      "prefill_ms": 1065.615,
      "decode_ms": 34.813,
      "total_ms": 1136.471,
      "wall_seconds": 1.136471,
      "completed": true,
      "error": "",
      "gpu_memory": {
        "sampler": "nvidia-smi memory.used",
        "interval_ms": 100,
        "samples": 113,
        "idle_before_mib": 415,
        "peak_mib": 10684,
        "post_mib": 415,
        "sampler_error": ""
      }
    },
    {
      "id": "repeat_1000_candidate_v4_chunk_512",
      "group": "repeat_1000",
      "role": "candidate_v4",
      "prompt_kind": "repeat",
      "repeat": 1000,
      "target_prompt_tokens": 3086,
      "prefill_chunk_tokens": 512,
      "expected_prefill_chunks": 7,
      "max_new_tokens": 2,
      "graph_contract_version": 4,
      "provider": "cuda",
      "strict_ep": true,
      "cuda_initialized": true,
      "fallback_reason": "",
      "variant": "fp16",
      "activation_dtype": "float16",
      "hash_verify_enabled": true,
      "engine_init_ms": 10212.051,
      "prompt_tokens": 3086,
      "image_tokens": 70,
      "text_prompt_tokens": 3016,
      "generated_tokens": 2,
      "prefill_chunks": 7,
      "finish_reason": "max_new_tokens",
      "tokens": [
        785,
        2168
      ],
      "tokens_sha256": "1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6",
      "prefill_ms": 1006.923,
      "decode_ms": 34.885,
      "total_ms": 1072.968,
      "wall_seconds": 1.072968,
      "completed": true,
      "error": "",
      "gpu_memory": {
        "sampler": "nvidia-smi memory.used",
        "interval_ms": 100,
        "samples": 113,
        "idle_before_mib": 415,
        "peak_mib": 10800,
        "post_mib": 415,
        "sampler_error": ""
      }
    },
    {
      "id": "repeat_1000_candidate_v4_chunk_1024",
      "group": "repeat_1000",
      "role": "candidate_v4",
      "prompt_kind": "repeat",
      "repeat": 1000,
      "target_prompt_tokens": 3086,
      "prefill_chunk_tokens": 1024,
      "expected_prefill_chunks": 4,
      "max_new_tokens": 2,
      "graph_contract_version": 4,
      "provider": "cuda",
      "strict_ep": true,
      "cuda_initialized": true,
      "fallback_reason": "",
      "variant": "fp16",
      "activation_dtype": "float16",
      "hash_verify_enabled": true,
      "engine_init_ms": 10133.035,
      "prompt_tokens": 3086,
      "image_tokens": 70,
      "text_prompt_tokens": 3016,
      "generated_tokens": 2,
      "prefill_chunks": 4,
      "finish_reason": "max_new_tokens",
      "tokens": [
        785,
        2168
      ],
      "tokens_sha256": "1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6",
      "prefill_ms": 1040.053,
      "decode_ms": 36.649,
      "total_ms": 1108.746,
      "wall_seconds": 1.108746,
      "completed": true,
      "error": "",
      "gpu_memory": {
        "sampler": "nvidia-smi memory.used",
        "interval_ms": 100,
        "samples": 112,
        "idle_before_mib": 415,
        "peak_mib": 11310,
        "post_mib": 415,
        "sampler_error": ""
      }
    },
    {
      "id": "repeat_2000_candidate_v4_chunk_256",
      "group": "repeat_2000",
      "role": "candidate_v4",
      "prompt_kind": "repeat",
      "repeat": 2000,
      "target_prompt_tokens": 6086,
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
      "engine_init_ms": 10187.687,
      "prompt_tokens": 6086,
      "image_tokens": 70,
      "text_prompt_tokens": 6016,
      "generated_tokens": 2,
      "prefill_chunks": 24,
      "finish_reason": "max_new_tokens",
      "tokens": [
        785,
        2168
      ],
      "tokens_sha256": "1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6",
      "prefill_ms": 19569.319,
      "decode_ms": 38.931,
      "total_ms": 19644.969,
      "wall_seconds": 19.644969,
      "completed": true,
      "error": "",
      "gpu_memory": {
        "sampler": "nvidia-smi memory.used",
        "interval_ms": 100,
        "samples": 300,
        "idle_before_mib": 415,
        "peak_mib": 11900,
        "post_mib": 415,
        "sampler_error": ""
      }
    },
    {
      "id": "repeat_2000_candidate_v4_chunk_512",
      "group": "repeat_2000",
      "role": "candidate_v4",
      "prompt_kind": "repeat",
      "repeat": 2000,
      "target_prompt_tokens": 6086,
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
      "engine_init_ms": 10185.349,
      "prompt_tokens": 6086,
      "image_tokens": 70,
      "text_prompt_tokens": 6016,
      "generated_tokens": 2,
      "prefill_chunks": 12,
      "finish_reason": "max_new_tokens",
      "tokens": [
        785,
        2168
      ],
      "tokens_sha256": "1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6",
      "prefill_ms": 21447.797,
      "decode_ms": 39.368,
      "total_ms": 21523.737,
      "wall_seconds": 21.523737,
      "completed": true,
      "error": "",
      "gpu_memory": {
        "sampler": "nvidia-smi memory.used",
        "interval_ms": 100,
        "samples": 319,
        "idle_before_mib": 415,
        "peak_mib": 11888,
        "post_mib": 415,
        "sampler_error": ""
      }
    },
    {
      "id": "repeat_2000_candidate_v4_chunk_1024",
      "group": "repeat_2000",
      "role": "candidate_v4",
      "prompt_kind": "repeat",
      "repeat": 2000,
      "target_prompt_tokens": 6086,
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
      "engine_init_ms": 10201.909,
      "prompt_tokens": 6086,
      "image_tokens": 70,
      "text_prompt_tokens": 6016,
      "generated_tokens": 2,
      "prefill_chunks": 6,
      "finish_reason": "max_new_tokens",
      "tokens": [
        785,
        2168
      ],
      "tokens_sha256": "1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6",
      "prefill_ms": 27632.918,
      "decode_ms": 45.843,
      "total_ms": 27720.224,
      "wall_seconds": 27.720224,
      "completed": true,
      "error": "",
      "gpu_memory": {
        "sampler": "nvidia-smi memory.used",
        "interval_ms": 100,
        "samples": 382,
        "idle_before_mib": 415,
        "peak_mib": 11839,
        "post_mib": 414,
        "sampler_error": ""
      }
    },
    {
      "id": "repeat_2500_candidate_v4_chunk_256",
      "group": "repeat_2500",
      "role": "candidate_v4",
      "prompt_kind": "repeat",
      "repeat": 2500,
      "target_prompt_tokens": 7586,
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
      "engine_init_ms": 10375.68,
      "prompt_tokens": 7586,
      "image_tokens": 70,
      "text_prompt_tokens": 7516,
      "generated_tokens": 2,
      "prefill_chunks": 30,
      "finish_reason": "max_new_tokens",
      "tokens": [
        785,
        2168
      ],
      "tokens_sha256": "1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6",
      "prefill_ms": 43684.875,
      "decode_ms": 71.556,
      "total_ms": 43796.197,
      "wall_seconds": 43.796197,
      "completed": true,
      "error": "",
      "gpu_memory": {
        "sampler": "nvidia-smi memory.used",
        "interval_ms": 100,
        "samples": 546,
        "idle_before_mib": 414,
        "peak_mib": 11916,
        "post_mib": 411,
        "sampler_error": ""
      }
    },
    {
      "id": "repeat_2500_candidate_v4_chunk_512",
      "group": "repeat_2500",
      "role": "candidate_v4",
      "prompt_kind": "repeat",
      "repeat": 2500,
      "target_prompt_tokens": 7586,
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
      "engine_init_ms": 10194.938,
      "prompt_tokens": 7586,
      "image_tokens": 70,
      "text_prompt_tokens": 7516,
      "generated_tokens": 2,
      "prefill_chunks": 15,
      "finish_reason": "max_new_tokens",
      "tokens": [
        785,
        2168
      ],
      "tokens_sha256": "1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6",
      "prefill_ms": 44683.039,
      "decode_ms": 41.079,
      "total_ms": 44762.654,
      "wall_seconds": 44.762654,
      "completed": true,
      "error": "",
      "gpu_memory": {
        "sampler": "nvidia-smi memory.used",
        "interval_ms": 100,
        "samples": 554,
        "idle_before_mib": 411,
        "peak_mib": 11894,
        "post_mib": 411,
        "sampler_error": ""
      }
    },
    {
      "id": "repeat_2500_candidate_v4_chunk_1024",
      "group": "repeat_2500",
      "role": "candidate_v4",
      "prompt_kind": "repeat",
      "repeat": 2500,
      "target_prompt_tokens": 7586,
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
      "engine_init_ms": 10263.155,
      "prompt_tokens": 7586,
      "image_tokens": 70,
      "text_prompt_tokens": 7516,
      "generated_tokens": 2,
      "prefill_chunks": 8,
      "finish_reason": "max_new_tokens",
      "tokens": [
        785,
        2168
      ],
      "tokens_sha256": "1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6",
      "prefill_ms": 50338.683,
      "decode_ms": 42.23,
      "total_ms": 50418.184,
      "wall_seconds": 50.418184,
      "completed": true,
      "error": "",
      "gpu_memory": {
        "sampler": "nvidia-smi memory.used",
        "interval_ms": 100,
        "samples": 611,
        "idle_before_mib": 411,
        "peak_mib": 11886,
        "post_mib": 415,
        "sampler_error": ""
      }
    },
    {
      "id": "exact_8190_candidate_v4_chunk_256",
      "group": "exact_8190",
      "role": "candidate_v4",
      "prompt_kind": "exact_8190",
      "repeat": 2700,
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
      "engine_init_ms": 10329.631,
      "prompt_tokens": 8190,
      "image_tokens": 70,
      "text_prompt_tokens": 8120,
      "generated_tokens": 2,
      "prefill_chunks": 32,
      "finish_reason": "max_new_tokens",
      "tokens": [
        785,
        2168
      ],
      "tokens_sha256": "1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6",
      "prefill_ms": 58903.38,
      "decode_ms": 88.346,
      "total_ms": 59030.992,
      "wall_seconds": 59.030992,
      "completed": true,
      "error": "",
      "gpu_memory": {
        "sampler": "nvidia-smi memory.used",
        "interval_ms": 100,
        "samples": 698,
        "idle_before_mib": 415,
        "peak_mib": 11924,
        "post_mib": 415,
        "sampler_error": ""
      }
    },
    {
      "id": "exact_8190_candidate_v4_chunk_512",
      "group": "exact_8190",
      "role": "candidate_v4",
      "prompt_kind": "exact_8190",
      "repeat": 2700,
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
      "engine_init_ms": 10271.793,
      "prompt_tokens": 8190,
      "image_tokens": 70,
      "text_prompt_tokens": 8120,
      "generated_tokens": 2,
      "prefill_chunks": 16,
      "finish_reason": "max_new_tokens",
      "tokens": [
        785,
        2168
      ],
      "tokens_sha256": "1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6",
      "prefill_ms": 61850.877,
      "decode_ms": 41.467,
      "total_ms": 61935.323,
      "wall_seconds": 61.935323,
      "completed": true,
      "error": "",
      "gpu_memory": {
        "sampler": "nvidia-smi memory.used",
        "interval_ms": 100,
        "samples": 728,
        "idle_before_mib": 415,
        "peak_mib": 11856,
        "post_mib": 415,
        "sampler_error": ""
      }
    },
    {
      "id": "exact_8190_candidate_v4_chunk_1024",
      "group": "exact_8190",
      "role": "candidate_v4",
      "prompt_kind": "exact_8190",
      "repeat": 2700,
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
      "engine_init_ms": 10344.057,
      "prompt_tokens": 8190,
      "image_tokens": 70,
      "text_prompt_tokens": 8120,
      "generated_tokens": 2,
      "prefill_chunks": 8,
      "finish_reason": "max_new_tokens",
      "tokens": [
        785,
        2168
      ],
      "tokens_sha256": "1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6",
      "prefill_ms": 76673.213,
      "decode_ms": 46.333,
      "total_ms": 76759.379,
      "wall_seconds": 76.759379,
      "completed": true,
      "error": "",
      "gpu_memory": {
        "sampler": "nvidia-smi memory.used",
        "interval_ms": 100,
        "samples": 876,
        "idle_before_mib": 415,
        "peak_mib": 11886,
        "post_mib": 415,
        "sampler_error": ""
      }
    }
  ],
  "analysis": {
    "paired": [
      {
        "prompt_kind": "repeat",
        "repeat": 1000,
        "target_prompt_tokens": 3086,
        "chunk_tokens": 256,
        "baseline_case_id": "repeat_1000_baseline_v3_chunk_256",
        "candidate_case_id": "repeat_1000_candidate_v4_chunk_256",
        "baseline_total_ms": 1783.553,
        "candidate_total_ms": 1136.471,
        "speedup": 1.5693783651320625,
        "tokens_close": true,
        "tokens_equal": true,
        "prompt_tokens_equal": true,
        "image_tokens_equal": true,
        "baseline_peak_gpu_mib": 10743,
        "candidate_peak_gpu_mib": 10684,
        "candidate_faster": true
      },
      {
        "prompt_kind": "repeat",
        "repeat": 1000,
        "target_prompt_tokens": 3086,
        "chunk_tokens": 512,
        "baseline_case_id": "repeat_1000_baseline_v3_chunk_512",
        "candidate_case_id": "repeat_1000_candidate_v4_chunk_512",
        "baseline_total_ms": 1638.804,
        "candidate_total_ms": 1072.968,
        "speedup": 1.5273558950499921,
        "tokens_close": true,
        "tokens_equal": true,
        "prompt_tokens_equal": true,
        "image_tokens_equal": true,
        "baseline_peak_gpu_mib": 11033,
        "candidate_peak_gpu_mib": 10800,
        "candidate_faster": true
      },
      {
        "prompt_kind": "repeat",
        "repeat": 1000,
        "target_prompt_tokens": 3086,
        "chunk_tokens": 1024,
        "baseline_case_id": "repeat_1000_baseline_v3_chunk_1024",
        "candidate_case_id": "repeat_1000_candidate_v4_chunk_1024",
        "baseline_total_ms": 1582.302,
        "candidate_total_ms": 1108.746,
        "speedup": 1.427109545378292,
        "tokens_close": true,
        "tokens_equal": true,
        "prompt_tokens_equal": true,
        "image_tokens_equal": true,
        "baseline_peak_gpu_mib": 11649,
        "candidate_peak_gpu_mib": 11310,
        "candidate_faster": true
      },
      {
        "prompt_kind": "repeat",
        "repeat": 2000,
        "target_prompt_tokens": 6086,
        "chunk_tokens": 256,
        "baseline_case_id": "repeat_2000_baseline_v3_chunk_256",
        "candidate_case_id": "repeat_2000_candidate_v4_chunk_256",
        "baseline_total_ms": 4893.765,
        "candidate_total_ms": 19644.969,
        "speedup": 0.2491103447401724,
        "tokens_close": true,
        "tokens_equal": true,
        "prompt_tokens_equal": true,
        "image_tokens_equal": true,
        "baseline_peak_gpu_mib": 11589,
        "candidate_peak_gpu_mib": 11900,
        "candidate_faster": false
      },
      {
        "prompt_kind": "repeat",
        "repeat": 2000,
        "target_prompt_tokens": 6086,
        "chunk_tokens": 512,
        "baseline_case_id": "repeat_2000_baseline_v3_chunk_512",
        "candidate_case_id": "repeat_2000_candidate_v4_chunk_512",
        "baseline_total_ms": 30899.265,
        "candidate_total_ms": 21523.737,
        "speedup": 1.4355901579730321,
        "tokens_close": true,
        "tokens_equal": true,
        "prompt_tokens_equal": true,
        "image_tokens_equal": true,
        "baseline_peak_gpu_mib": 11873,
        "candidate_peak_gpu_mib": 11888,
        "candidate_faster": true
      },
      {
        "prompt_kind": "repeat",
        "repeat": 2000,
        "target_prompt_tokens": 6086,
        "chunk_tokens": 1024,
        "baseline_case_id": "repeat_2000_baseline_v3_chunk_1024",
        "candidate_case_id": "repeat_2000_candidate_v4_chunk_1024",
        "baseline_total_ms": 76173.348,
        "candidate_total_ms": 27720.224,
        "speedup": 2.7479340715284266,
        "tokens_close": true,
        "tokens_equal": true,
        "prompt_tokens_equal": true,
        "image_tokens_equal": true,
        "baseline_peak_gpu_mib": 11897,
        "candidate_peak_gpu_mib": 11839,
        "candidate_faster": true
      },
      {
        "prompt_kind": "repeat",
        "repeat": 2500,
        "target_prompt_tokens": 7586,
        "chunk_tokens": 256,
        "baseline_case_id": "repeat_2500_baseline_v3_chunk_256",
        "candidate_case_id": "repeat_2500_candidate_v4_chunk_256",
        "baseline_total_ms": 113396.243,
        "candidate_total_ms": 43796.197,
        "speedup": 2.589180129041798,
        "tokens_close": true,
        "tokens_equal": true,
        "prompt_tokens_equal": true,
        "image_tokens_equal": true,
        "baseline_peak_gpu_mib": 11886,
        "candidate_peak_gpu_mib": 11916,
        "candidate_faster": true
      },
      {
        "prompt_kind": "repeat",
        "repeat": 2500,
        "target_prompt_tokens": 7586,
        "chunk_tokens": 512,
        "baseline_case_id": "repeat_2500_baseline_v3_chunk_512",
        "candidate_case_id": "repeat_2500_candidate_v4_chunk_512",
        "baseline_total_ms": 142776.372,
        "candidate_total_ms": 44762.654,
        "speedup": 3.189631517380538,
        "tokens_close": true,
        "tokens_equal": true,
        "prompt_tokens_equal": true,
        "image_tokens_equal": true,
        "baseline_peak_gpu_mib": 11900,
        "candidate_peak_gpu_mib": 11894,
        "candidate_faster": true
      },
      {
        "prompt_kind": "repeat",
        "repeat": 2500,
        "target_prompt_tokens": 7586,
        "chunk_tokens": 1024,
        "baseline_case_id": "repeat_2500_baseline_v3_chunk_1024",
        "candidate_case_id": "repeat_2500_candidate_v4_chunk_1024",
        "baseline_total_ms": 182485.614,
        "candidate_total_ms": 50418.184,
        "speedup": 3.619440438394211,
        "tokens_close": true,
        "tokens_equal": true,
        "prompt_tokens_equal": true,
        "image_tokens_equal": true,
        "baseline_peak_gpu_mib": 11896,
        "candidate_peak_gpu_mib": 11886,
        "candidate_faster": true
      },
      {
        "prompt_kind": "exact_8190",
        "repeat": 2700,
        "target_prompt_tokens": 8190,
        "chunk_tokens": 256,
        "baseline_case_id": "exact_8190_baseline_v3_chunk_256",
        "candidate_case_id": "exact_8190_candidate_v4_chunk_256",
        "baseline_total_ms": 149474.444,
        "candidate_total_ms": 59030.992,
        "speedup": 2.5321350520418155,
        "tokens_close": true,
        "tokens_equal": true,
        "prompt_tokens_equal": true,
        "image_tokens_equal": true,
        "baseline_peak_gpu_mib": 11856,
        "candidate_peak_gpu_mib": 11924,
        "candidate_faster": true
      },
      {
        "prompt_kind": "exact_8190",
        "repeat": 2700,
        "target_prompt_tokens": 8190,
        "chunk_tokens": 512,
        "baseline_case_id": "exact_8190_baseline_v3_chunk_512",
        "candidate_case_id": "exact_8190_candidate_v4_chunk_512",
        "baseline_total_ms": 193694.593,
        "candidate_total_ms": 61935.323,
        "speedup": 3.127368739160366,
        "tokens_close": true,
        "tokens_equal": true,
        "prompt_tokens_equal": true,
        "image_tokens_equal": true,
        "baseline_peak_gpu_mib": 11802,
        "candidate_peak_gpu_mib": 11856,
        "candidate_faster": true
      },
      {
        "prompt_kind": "exact_8190",
        "repeat": 2700,
        "target_prompt_tokens": 8190,
        "chunk_tokens": 1024,
        "baseline_case_id": "exact_8190_baseline_v3_chunk_1024",
        "candidate_case_id": "exact_8190_candidate_v4_chunk_1024",
        "baseline_total_ms": 224146.368,
        "candidate_total_ms": 76759.379,
        "speedup": 2.920117006157645,
        "tokens_close": true,
        "tokens_equal": true,
        "prompt_tokens_equal": true,
        "image_tokens_equal": true,
        "baseline_peak_gpu_mib": 11844,
        "candidate_peak_gpu_mib": 11886,
        "candidate_faster": true
      }
    ],
    "v4_chunk_summaries": [
      {
        "prompt_kind": "repeat",
        "repeat": 1000,
        "target_prompt_tokens": 3086,
        "points": [
          {
            "chunk_tokens": 256,
            "case_id": "repeat_1000_candidate_v4_chunk_256",
            "completed": true,
            "total_ms": 1136.471,
            "peak_gpu_mib": 10684,
            "tokens": [
              785,
              2168
            ]
          },
          {
            "chunk_tokens": 512,
            "case_id": "repeat_1000_candidate_v4_chunk_512",
            "completed": true,
            "total_ms": 1072.968,
            "peak_gpu_mib": 10800,
            "tokens": [
              785,
              2168
            ]
          },
          {
            "chunk_tokens": 1024,
            "case_id": "repeat_1000_candidate_v4_chunk_1024",
            "completed": true,
            "total_ms": 1108.746,
            "peak_gpu_mib": 11310,
            "tokens": [
              785,
              2168
            ]
          }
        ],
        "fastest_chunk_tokens": 512,
        "fastest_total_ms": 1072.968,
        "slowest_chunk_tokens": 256,
        "slowest_total_ms": 1136.471,
        "max_min_ratio": 1.0591844304769573
      },
      {
        "prompt_kind": "repeat",
        "repeat": 2000,
        "target_prompt_tokens": 6086,
        "points": [
          {
            "chunk_tokens": 256,
            "case_id": "repeat_2000_candidate_v4_chunk_256",
            "completed": true,
            "total_ms": 19644.969,
            "peak_gpu_mib": 11900,
            "tokens": [
              785,
              2168
            ]
          },
          {
            "chunk_tokens": 512,
            "case_id": "repeat_2000_candidate_v4_chunk_512",
            "completed": true,
            "total_ms": 21523.737,
            "peak_gpu_mib": 11888,
            "tokens": [
              785,
              2168
            ]
          },
          {
            "chunk_tokens": 1024,
            "case_id": "repeat_2000_candidate_v4_chunk_1024",
            "completed": true,
            "total_ms": 27720.224,
            "peak_gpu_mib": 11839,
            "tokens": [
              785,
              2168
            ]
          }
        ],
        "fastest_chunk_tokens": 256,
        "fastest_total_ms": 19644.969,
        "slowest_chunk_tokens": 1024,
        "slowest_total_ms": 27720.224,
        "max_min_ratio": 1.4110596967600202
      },
      {
        "prompt_kind": "repeat",
        "repeat": 2500,
        "target_prompt_tokens": 7586,
        "points": [
          {
            "chunk_tokens": 256,
            "case_id": "repeat_2500_candidate_v4_chunk_256",
            "completed": true,
            "total_ms": 43796.197,
            "peak_gpu_mib": 11916,
            "tokens": [
              785,
              2168
            ]
          },
          {
            "chunk_tokens": 512,
            "case_id": "repeat_2500_candidate_v4_chunk_512",
            "completed": true,
            "total_ms": 44762.654,
            "peak_gpu_mib": 11894,
            "tokens": [
              785,
              2168
            ]
          },
          {
            "chunk_tokens": 1024,
            "case_id": "repeat_2500_candidate_v4_chunk_1024",
            "completed": true,
            "total_ms": 50418.184,
            "peak_gpu_mib": 11886,
            "tokens": [
              785,
              2168
            ]
          }
        ],
        "fastest_chunk_tokens": 256,
        "fastest_total_ms": 43796.197,
        "slowest_chunk_tokens": 1024,
        "slowest_total_ms": 50418.184,
        "max_min_ratio": 1.1512000459765948
      },
      {
        "prompt_kind": "exact_8190",
        "repeat": 2700,
        "target_prompt_tokens": 8190,
        "points": [
          {
            "chunk_tokens": 256,
            "case_id": "exact_8190_candidate_v4_chunk_256",
            "completed": true,
            "total_ms": 59030.992,
            "peak_gpu_mib": 11924,
            "tokens": [
              785,
              2168
            ]
          },
          {
            "chunk_tokens": 512,
            "case_id": "exact_8190_candidate_v4_chunk_512",
            "completed": true,
            "total_ms": 61935.323,
            "peak_gpu_mib": 11856,
            "tokens": [
              785,
              2168
            ]
          },
          {
            "chunk_tokens": 1024,
            "case_id": "exact_8190_candidate_v4_chunk_1024",
            "completed": true,
            "total_ms": 76759.379,
            "peak_gpu_mib": 11886,
            "tokens": [
              785,
              2168
            ]
          }
        ],
        "fastest_chunk_tokens": 256,
        "fastest_total_ms": 59030.992,
        "slowest_chunk_tokens": 1024,
        "slowest_total_ms": 76759.379,
        "max_min_ratio": 1.3003233792852407
      }
    ],
    "v3_chunk_summaries": [
      {
        "prompt_kind": "repeat",
        "repeat": 1000,
        "target_prompt_tokens": 3086,
        "points": [
          {
            "chunk_tokens": 256,
            "case_id": "repeat_1000_baseline_v3_chunk_256",
            "completed": true,
            "total_ms": 1783.553,
            "peak_gpu_mib": 10743,
            "tokens": [
              785,
              2168
            ]
          },
          {
            "chunk_tokens": 512,
            "case_id": "repeat_1000_baseline_v3_chunk_512",
            "completed": true,
            "total_ms": 1638.804,
            "peak_gpu_mib": 11033,
            "tokens": [
              785,
              2168
            ]
          },
          {
            "chunk_tokens": 1024,
            "case_id": "repeat_1000_baseline_v3_chunk_1024",
            "completed": true,
            "total_ms": 1582.302,
            "peak_gpu_mib": 11649,
            "tokens": [
              785,
              2168
            ]
          }
        ],
        "fastest_chunk_tokens": 1024,
        "fastest_total_ms": 1582.302,
        "slowest_chunk_tokens": 256,
        "slowest_total_ms": 1783.553,
        "max_min_ratio": 1.127188741466547
      },
      {
        "prompt_kind": "repeat",
        "repeat": 2000,
        "target_prompt_tokens": 6086,
        "points": [
          {
            "chunk_tokens": 256,
            "case_id": "repeat_2000_baseline_v3_chunk_256",
            "completed": true,
            "total_ms": 4893.765,
            "peak_gpu_mib": 11589,
            "tokens": [
              785,
              2168
            ]
          },
          {
            "chunk_tokens": 512,
            "case_id": "repeat_2000_baseline_v3_chunk_512",
            "completed": true,
            "total_ms": 30899.265,
            "peak_gpu_mib": 11873,
            "tokens": [
              785,
              2168
            ]
          },
          {
            "chunk_tokens": 1024,
            "case_id": "repeat_2000_baseline_v3_chunk_1024",
            "completed": true,
            "total_ms": 76173.348,
            "peak_gpu_mib": 11897,
            "tokens": [
              785,
              2168
            ]
          }
        ],
        "fastest_chunk_tokens": 256,
        "fastest_total_ms": 4893.765,
        "slowest_chunk_tokens": 1024,
        "slowest_total_ms": 76173.348,
        "max_min_ratio": 15.565387385785789
      },
      {
        "prompt_kind": "repeat",
        "repeat": 2500,
        "target_prompt_tokens": 7586,
        "points": [
          {
            "chunk_tokens": 256,
            "case_id": "repeat_2500_baseline_v3_chunk_256",
            "completed": true,
            "total_ms": 113396.243,
            "peak_gpu_mib": 11886,
            "tokens": [
              785,
              2168
            ]
          },
          {
            "chunk_tokens": 512,
            "case_id": "repeat_2500_baseline_v3_chunk_512",
            "completed": true,
            "total_ms": 142776.372,
            "peak_gpu_mib": 11900,
            "tokens": [
              785,
              2168
            ]
          },
          {
            "chunk_tokens": 1024,
            "case_id": "repeat_2500_baseline_v3_chunk_1024",
            "completed": true,
            "total_ms": 182485.614,
            "peak_gpu_mib": 11896,
            "tokens": [
              785,
              2168
            ]
          }
        ],
        "fastest_chunk_tokens": 256,
        "fastest_total_ms": 113396.243,
        "slowest_chunk_tokens": 1024,
        "slowest_total_ms": 182485.614,
        "max_min_ratio": 1.6092738980779107
      },
      {
        "prompt_kind": "exact_8190",
        "repeat": 2700,
        "target_prompt_tokens": 8190,
        "points": [
          {
            "chunk_tokens": 256,
            "case_id": "exact_8190_baseline_v3_chunk_256",
            "completed": true,
            "total_ms": 149474.444,
            "peak_gpu_mib": 11856,
            "tokens": [
              785,
              2168
            ]
          },
          {
            "chunk_tokens": 512,
            "case_id": "exact_8190_baseline_v3_chunk_512",
            "completed": true,
            "total_ms": 193694.593,
            "peak_gpu_mib": 11802,
            "tokens": [
              785,
              2168
            ]
          },
          {
            "chunk_tokens": 1024,
            "case_id": "exact_8190_baseline_v3_chunk_1024",
            "completed": true,
            "total_ms": 224146.368,
            "peak_gpu_mib": 11844,
            "tokens": [
              785,
              2168
            ]
          }
        ],
        "fastest_chunk_tokens": 256,
        "fastest_total_ms": 149474.444,
        "slowest_chunk_tokens": 1024,
        "slowest_total_ms": 224146.368,
        "max_min_ratio": 1.4995631494036532
      }
    ],
    "v4_max_chunk_ratio": 1.41106,
    "v3_max_chunk_ratio": 15.565387
  },
  "gate_checks": [
    {
      "id": "published_4b_manifest_unchanged",
      "passed": true,
      "detail": "manifest_unchanged=true decoder_unchanged=true data_unchanged=true"
    },
    {
      "id": "candidate_4b_artifact_matches_conversion_record",
      "passed": true,
      "detail": "source_bindings=true candidate_bindings=true record_sha=5b8a72ab20c3ea9acc5c947dac46c9b208c966d5806a047359b4d1bca02de016"
    },
    {
      "id": "candidate_4b_artifact_unchanged_after_runs",
      "passed": true,
      "detail": "manifest_unchanged=true decoder_unchanged=true data_unchanged=true"
    },
    {
      "id": "conversion_record_matches_frozen_phase47_sha",
      "passed": true,
      "detail": "record_sha=5b8a72ab20c3ea9acc5c947dac46c9b208c966d5806a047359b4d1bca02de016 bytes=5435"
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
      "passed": false,
      "detail": "rows=12 parity=true faster=false"
    },
    {
      "id": "paired_all_12_rows_speedup_above_1",
      "passed": false,
      "detail": "rows=12 all_speedup_above_1=false"
    },
    {
      "id": "all_cases_gpu_memory_sampled",
      "passed": true,
      "detail": "all_sampled=true"
    },
    {
      "id": "v4_chunk_ratio_within_existing_3x_cliff_factor",
      "passed": true,
      "detail": "max_ratio=1.411 factor=3.0"
    },
    {
      "id": "v3_baseline_chunk_ratio_within_existing_3x_cliff_factor",
      "passed": false,
      "detail": "max_ratio=15.565 factor=3.0"
    }
  ],
  "gate_all_passed": false,
  "recommended": false,
  "adopted": false,
  "published_artifact_modified": false,
  "production_default_changed": false,
  "adoption_status": "coverage_evidence_only_candidate_not_published",
  "limitations": [
    "Published 4B manifest, decoder ONNX graph, external data, weights, thresholds, M6 golden values and Phase 1-49 frozen reports were not modified; contract v4 remains a repository-external candidate verified on this host, while the published manifest stays contract v3 and the candidate is not committed or adopted.",
    "Single Windows x64 host with NVIDIA GeForce RTX 4070 Ti 12 GiB; each case runs once in a fresh subprocess, so timings are single-run observations and do not establish tail-latency quantiles, run-to-run jitter, or production throughput.",
    "Coverage uses the canonical 96x64 fixture (70 image tokens), a single image, system_prompt empty, greedy max_new=2 and synthetic repeated-prefix prompts; it does not cover multi-image, multi-turn, video, long-output decode, task quality, batch\u003e1, concurrent/multi-engine calls, CUDA Graph capture, or other platforms/providers.",
    "The exact 8190-token prompt is synthetic: 2700 repetitions of the frozen prefix plus the fixed filler \" padding context now\" and the frozen suffix \"What is in this image?\"; actual prompt_tokens=8190 and 8190+2=8192 equals manifest max_text_len, but the token distribution is not natural text.",
    "All 12 prompt/chunk rows have fresh published v3 baseline and candidate v4 runs; no historical Phase 39 or Phase 47 long-context timing is reused as a paired baseline, and the 3x chunk-cliff factor is reused from Phase 38/39 without changing production default (production_default_chunk_tokens=1024 remains).",
    "Whole-device GPU memory is sampled with nvidia-smi memory.used at 100 ms and can miss sub-sample peaks; it is not process/adapter-attributed. Speedups are measured from child-reported total_ms including engine initialization within one subprocess.",
    "Prompt/token parity checks reuse the existing M4 FP16 coordinate-token tolerance (coord token IDs 151669-152669, max delta 2) for baseline-vs-candidate comparisons and require exact equality across chunks within each role for every prompt; observed tokens are frozen in the report rather than hardcoded.",
    "The Phase 50 source manifest hashes vision/vlm, vision/qwen3vl and tools/vlm_m50 while excluding the self-referential checker package; historical manifests and Phase 1-49 frozen report/source manifests remain unchanged."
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
	if rep.GateAllPassed || rep.Recommended || rep.Adopted || rep.PublishedArtifactModified || rep.ProductionDefaultChanged {
		return errors.New("report gate/adoption flags not in expected negative-candidate state")
	}
	if len(rep.GateChecks) != expectedGateCount {
		return fmt.Errorf("gate count=%d want %d", len(rep.GateChecks), expectedGateCount)
	}
	failedGates := 0
	for i, id := range expectedGateIDs {
		if rep.GateChecks[i].ID != id {
			return fmt.Errorf("gate[%d] id=%q want %q", i, rep.GateChecks[i].ID, id)
		}
		if strings.TrimSpace(rep.GateChecks[i].Detail) == "" {
			return fmt.Errorf("gate %s missing detail", id)
		}
		if !rep.GateChecks[i].Passed {
			failedGates++
		}
	}
	if rep.GateAllPassed != (failedGates == 0) || rep.Recommended != rep.GateAllPassed {
		return fmt.Errorf("gate flags inconsistent: failed=%d gate_all_passed=%v recommended=%v", failedGates, rep.GateAllPassed, rep.Recommended)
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
						!p.TokensClose || !p.PromptTokensEqual || !p.ImageTokensEqual ||
						p.CandidateFaster != (p.Speedup > 1.0) || p.Speedup <= 0 || p.BaselineTotalMS <= 0 || p.CandidateTotalMS <= 0 ||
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
					!p.TokensClose || !p.PromptTokensEqual || !p.ImageTokensEqual ||
					p.CandidateFaster != (p.Speedup > 1.0) || p.Speedup <= 0 || p.BaselineTotalMS <= 0 || p.CandidateTotalMS <= 0 ||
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
	for si, summaries := range [][]chunkSummary{rep.Analysis.ChunkSummariesV4, rep.Analysis.ChunkSummariesV3} {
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
				s.SlowestTotalMS+s.FastestTotalMS < 0 {
				return fmt.Errorf("chunk summary ratio invalid: %f", s.MaxMinRatio)
			}
			// The candidate v4 cliff factor gate applies to v4 summaries only;
			// the v3 baseline exceeded the 3x observation factor on this 12 GiB host.
			if si == 0 && s.MaxMinRatio > chunkCliffFactor {
				return fmt.Errorf("v4 chunk summary ratio exceeds cliff factor: %f", s.MaxMinRatio)
			}
		}
	}
	if rep.Analysis.MaxChunkRatioV4 <= 0 || rep.Analysis.MaxChunkRatioV4 > chunkCliffFactor ||
		rep.Analysis.MaxChunkRatioV3 <= 0 {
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
		ev.OutputScatterNDNodes != 0 || ev.OutputDynamicKVNodes != 72 || ev.ConcatAxis != 2 {
		return errors.New("conversion evidence mismatch")
	}
	cfg := rep.Config
	if cfg.ModelFamily != "qwen3-vl" ||
		cfg.ModelRevision != "Qwen/Qwen3-VL-4B-Instruct@ebb281ec70b05090aa6165b016eac8ec08e71b17" ||
		cfg.WeightsSHA256 != "0b6fede7f8ae1facb47bac46b1e1e68189aa9a5dacce38a6ce12ddf0966d3209" ||
		cfg.Variant != "fp16" || cfg.Precision != "fp16" || cfg.ThresholdVersion != "m4-fp16-thresholds-v2" ||
		cfg.GraphContractBaseline != 3 || cfg.GraphContractCandidate != 4 ||
		cfg.PublishedActiveVariant != "fp16" || cfg.CandidateActiveVariant != "fp16" ||
		cfg.FixtureName != "small_96x64" || cfg.FixtureSHA256 != fixtureSHA ||
		cfg.PromptPrefix != longPrefix || cfg.PromptSuffix != longSuffix ||
		cfg.ExactPromptFiller != exactPromptFiller || cfg.ExactPromptSuffix != exactPromptSuffix ||
		cfg.ExactPromptRepeat != exactPromptRepeat ||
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
	if ref.Phase47ConversionRecordSHA != conversionRecordSHA || ref.Phase47OutputDynamicKVNodes != 72 ||
		ref.Phase47OutputScatterNDNodes != 0 ||
		ref.Phase39PromptTokens != 7586 || !reflect.DeepEqual(ref.Phase39Tokens, []int{785, 2168}) ||
		ref.Phase39WallSeconds != 188.80291 || ref.Phase39PeakMiB != 11935 ||
		ref.Phase47WallSeconds != 94.170 || ref.Phase47PeakMiB != 11867 || ref.Phase47ChunkTokens != 256 ||
		ref.ExistingChunkCliffFactor != chunkCliffFactor ||
		ref.ProductionDefaultChunkToken != 1024 || ref.ProductionDefaultChanged || !ref.Phase39ReferenceAvailable {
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
		return errors.New("report content does not match frozen Phase 50 expected report")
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
	if m.VLM.ModelFamily != "qwen3-vl" ||
		m.VLM.ModelRevision != "Qwen/Qwen3-VL-4B-Instruct@ebb281ec70b05090aa6165b016eac8ec08e71b17" ||
		m.VLM.WeightsSHA256 != "0b6fede7f8ae1facb47bac46b1e1e68189aa9a5dacce38a6ce12ddf0966d3209" {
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
	if _, ok := m.VLM.Quantization.Variants["fp32"]; ok {
		return fmt.Errorf("%s manifest unexpectedly has fp32 variant", role)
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
	if lines[0] != "# schema "+phase50SourceSchema || lines[1] != "# roots "+phase50SourceRoots || lines[2] != "# suffixes "+phase50SourceSuffix {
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
	if agg != phase50SourceAggregate || fileCount != phase50SourceFiles || manifestLines != phase50SourceLines {
		return fmt.Errorf("source manifest aggregate/files/lines not frozen: aggregate=%s files=%d lines=%d", agg, fileCount, manifestLines)
	}
	for _, e := range entries {
		if strings.Contains(e.Path, "qwen3vl4blongctxcheck") {
			return fmt.Errorf("source manifest includes self-referential checker path %s", e.Path)
		}
		allowed := false
		for _, root := range strings.Split(phase50SourceRoots, ",") {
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
		"vision/qwen3vl/qwen3vl.go",
		"tools/vlm_m50/02_hash_sources.py",
		"tools/vlm_m50/qwen3vl4blongctx/main.go",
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
			sourceManifest, phase50SourceSchema, len(rep.RuntimeSources))
	}
	return nil
}

func main() {
	reportPath := flag.String("report", reportPathDefault, "frozen Phase 50 report JSON")
	expectedSHA := flag.String("expected-sha256", reportSHA256, "expected report SHA-256")
	manifest4B := flag.String("manifest-4b", "", "published 4B manifest.json to bind")
	expectedManifest4BSHA := flag.String("expected-4b-manifest-sha256", "", "expected published 4B manifest SHA-256")
	candidateManifest := flag.String("candidate-manifest", "", "optional candidate 4B v4 manifest.json to bind")
	expectedCandidateSHA := flag.String("expected-candidate-manifest-sha256", "", "expected candidate manifest SHA-256")
	conversionRecord := flag.String("record-4b", "", "optional Phase 47 4B conversion record JSON to bind")
	sourceManifest := flag.String("source-manifest", "", "Phase 50 source manifest to verify")
	repoRoot := flag.String("repo-root", "", "repository root for source file re-hash verification")
	flag.Parse()
	if err := run(*reportPath, *expectedSHA, *manifest4B, *expectedManifest4BSHA, *candidateManifest, *expectedCandidateSHA, *conversionRecord, *sourceManifest, *repoRoot); err != nil {
		fmt.Fprintf(os.Stderr, "%s %v\n", checkerPrefix, err)
		os.Exit(1)
	}
}
