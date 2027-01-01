// Command dynamickvcheck validates the frozen Phase 47 runtime dynamic-length
// KV (graph contract v4) evidence report in pure Go and optionally binds it to
// the unchanged published 2B/4B v3 manifests and the Phase 47 source manifest.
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
	"math"
	"os"
	"path/filepath"
	"reflect"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"
)

const (
	defaultReportPath      = "tools/vlm_m47/out/dynamic-kv-report.json"
	reportSHA256           = "9477d64fdc07bbd045240ec7d9902fc8fb2b09a3861512090ea3be860d8f44c2"
	reportBytes            = 31720
	reportSchema           = "m47-dynamic-kv-report-v1"
	reportType             = "vlm_m47_runtime_dynamic_kv_contract_v4_evidence"
	runnerPrefix           = "dynamickv:"
	reportPassedCount      = 17
	reportTotalCount       = 17
	adoptionStatusPass     = "gate_passed_candidate_verified_not_published"
	method                 = "Offline graph rewrite of the published v3 fp16 decoder graphs in a repository-external temporary directory with hardlinked unchanged assets; baseline v3 and candidate v4 run sequentially on the same live Go vision/vlm runtime; 2B CUDA and CPU parity cover all 9 greedy-generation M1 golden cases plus the teacher-forced <OBJ> pre-norm hidden capture (10 M1 golden fixtures total) with baseline-vs-candidate tokens within the existing M4 FP16 coordinate-token tolerance (exact equality is recorded separately) and hidden under the existing M4 FP16 hidden budget, 2B chunked prefill is exercised at 128 CUDA/256 CPU tokens; 4B CUDA parity covers three prompts at chunk 128; 4B long-context is a fresh child process at repeat 2500 chunk 256 max_new 2 with nvidia-smi 100 ms sampling."
	runtimeSourceCount     = 5
	phase47SourceSchema    = "phase47-dynamic-kv-source-manifest-v1"
	phase47SourceRoots     = "vision/vlm,vision/qwen3vl,tools/vlm_m47"
	phase47SourceSuffix    = ".go,.py"
	phase47SourceFiles     = 76
	phase47SourceLines     = 25500
	phase47SourceAggregate = "ae1f9ecb56457dd3e6da1af2cdcb822004e95ccb909f38a4812d69a172dbec6f"
)

var expectedLimitations = []string{
	"Published 2B and 4B manifests, decoder ONNX graphs, external data, weights, thresholds, M6 golden values and Phase 1-46 frozen reports were not modified; contract v4 is runtime-supported and verified on repository-external candidate copies only, while published manifests remain contract v3.",
	"The v4 candidate copies hardlink unchanged vision/embed/mask-decoder assets and external decoder data from the published artifacts; only the decoder ONNX graph and manifest metadata differ, and the temporary candidate directories are not committed or published.",
	"Parity proves behavior preservation against the v3 baseline on the same provider; it does not establish task-quality, cross-platform, concurrent/multi-engine, CUDA Graph, batch>1 or arbitrary-model generalization.",
	"Long-context evidence covers one host, one GPU (RTX 4070 Ti 12 GiB), repeat 2500 (7586 prompt tokens) at chunk 256 with max_new 2 in a single subprocess; sampled GPU memory is whole-device nvidia-smi memory.used at 100 ms and can miss sub-sample peaks; exact 8190-token prompts and chunk 512/1024 at 7586 tokens are not covered.",
	"The converter supports only the audited separate-embedding decoder layout where every ScatterND is a KV update with identical past/present suffix and the shared index chain becomes dead after rewriting; other graph topologies fail closed.",
	"No new accuracy/quality thresholds are introduced; the 2B golden token comparison and baseline-vs-candidate token parity reuse the existing M4 FP16 coordinate-token tolerance (max delta 2 inside the frozen coordinate range; exact token equality is recorded separately), and the <OBJ> hidden vector is evaluated against the existing M4 FP16 hidden budget because the v4 exact-length KV graph can change CUDA reduction tiling vs v3 capacity-shaped tensors (in this run baseline-vs-candidate exact token equality is false on multi_5obj_480x480 for two coordinate tokens with delta 1, both within the frozen tolerance).",
}

var expectedRuntimeContract = runtimeContractEvidence{
	SupportedGraphContractVersions: []int{3, 4},
	DynamicKVGraphContractVersion:  4,
	LegacyV3DefaultPreserved:       true,
	AttentionMaskLength:            "past_seq_len+seq_len",
	PastKVShape:                    "[1,num_key_value_heads,past_seq_len,head_dim]",
	PresentKVShape:                 "[1,num_key_value_heads,past_seq_len+seq_len,head_dim]",
	KVUpdateOp:                     "Concat(axis=2)",
	BindingOutputAllocation:        "IoBinding.BindOutputToDevice(cache_output_memory_info); exact-length KV outputs adopted as next past; old past destroyed after step",
	NonBindingFallbackSupported:    true,
	PublishedManifestVersion:       3,
}

var expectedPublishedArtifacts = map[string]sourceArtifact{
	"2b": {
		ModelDir:          "models/vlm/wevisone-vl-2b-onnx",
		Manifest:          fileHash{SHA256: "671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188", Bytes: 19618},
		ActiveVariant:     "fp32",
		Variant:           "fp16",
		DecoderRel:        "fp16/decoder.onnx",
		Decoder:           fileHash{SHA256: "bfae902a1697816119d5b47e5d264bf8f9dc9be14399159687bfe08e7561fa26", Bytes: 540302},
		DecoderDataRel:    "fp16/decoder.onnx.data",
		DecoderData:       fileHash{SHA256: "8f72a72ade75fee898d4c99305aff1aebcfe886277ca72befc709ce2f1935282", Bytes: 3443949568},
		GraphContractVer:  3,
		ManifestUnchanged: true,
		DecoderUnchanged:  true,
		DataUnchanged:     true,
	},
	"4b": {
		ModelDir:          "models/vlm/qwen3-vl-4b-onnx",
		Manifest:          fileHash{SHA256: "5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782", Bytes: 14984},
		ActiveVariant:     "fp16",
		Variant:           "fp16",
		DecoderRel:        "fp16/decoder.onnx",
		Decoder:           fileHash{SHA256: "fbeaa4a7fa493fea9c58c89c814fa1c07345288b3541726da43864d1905f636e", Bytes: 765660},
		DecoderDataRel:    "fp16/decoder.onnx.data",
		DecoderData:       fileHash{SHA256: "40b4528e8b106332adb14aa0602715e2eabea3991785852a78decee58ba89cf7", Bytes: 8044544000},
		GraphContractVer:  3,
		ManifestUnchanged: true,
		DecoderUnchanged:  true,
		DataUnchanged:     true,
	},
}

var expectedConversions = map[string]conversionEvidence{
	"2b": {
		RecordSHA256:               "4f743db3cb8a74db6d602e0ba8c9f5174352c762068a4acc0023e5ce808792b6",
		RecordBytes:                4638,
		Schema:                     "m47-dynamic-kv-graph-conversion-v1",
		Variant:                    "fp16",
		GraphContractVersionIn:     3,
		GraphContractVersionOut:    4,
		SourceManifestSHA256:       "671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188",
		SourceManifestBytes:        19618,
		OutputManifestSHA256:       "1133cac0478182cc6d1d51f3b58f0a76a04030caa9a51f5f68a13d162ae10cd2",
		OutputManifestBytes:        19185,
		SourceDecoderRel:           "fp16/decoder.onnx",
		SourceDecoderSHA256:        "bfae902a1697816119d5b47e5d264bf8f9dc9be14399159687bfe08e7561fa26",
		SourceDecoderBytes:         540302,
		OutputDecoderSHA256:        "80ab094c3373bbfa0e563f941d38219282443e111dd759c9dac614c529e5d21a",
		OutputDecoderBytes:         540786,
		DecoderDataRel:             "fp16/decoder.onnx.data",
		DecoderDataSHA256:          "8f72a72ade75fee898d4c99305aff1aebcfe886277ca72befc709ce2f1935282",
		DecoderDataBytes:           3443949568,
		HardlinkedFileCount:        28,
		SourceDecoderNodes:         2963,
		OutputDecoderNodes:         2952,
		PrunedNodes:                11,
		ReplacedScatterNDNodes:     56,
		OutputScatterNDNodes:       0,
		OutputDynamicKVConcatNodes: 56,
		ConcatAxis:                 2,
		GraphInputs:                63,
		GraphOutputs:               58,
		GraphInitializers:          1456,
		Transformation:             "ScatterND(past, shared_indices, updates) -> Concat(past, updates, axis=2); prune dead index-generation nodes; annotate past_len/present_len/mask_len",
		PublishedArtifactModified:  false,
		ReplacementNodeCount:       56,
		ReplacementNodeNamesSHA256: "1d43c047b427fe4057107bf0a7441fa57744713a48b802c8903c6d754d061111",
	},
	"4b": {
		RecordSHA256:               "5b8a72ab20c3ea9acc5c947dac46c9b208c966d5806a047359b4d1bca02de016",
		RecordBytes:                5435,
		Schema:                     "m47-dynamic-kv-graph-conversion-v1",
		Variant:                    "fp16",
		GraphContractVersionIn:     3,
		GraphContractVersionOut:    4,
		SourceManifestSHA256:       "5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782",
		SourceManifestBytes:        14984,
		OutputManifestSHA256:       "e69b79bc434e4bc3ae89a5e397d41d8c6eaa279ff8247d05d24b2e800d29d353",
		OutputManifestBytes:        14984,
		SourceDecoderRel:           "fp16/decoder.onnx",
		SourceDecoderSHA256:        "fbeaa4a7fa493fea9c58c89c814fa1c07345288b3541726da43864d1905f636e",
		SourceDecoderBytes:         765660,
		OutputDecoderSHA256:        "6206130dbd2829dcb137c4dcd087daf8d9aa9cb4998b3b80f6d8de1f00d35b0c",
		OutputDecoderBytes:         766560,
		DecoderDataRel:             "fp16/decoder.onnx.data",
		DecoderDataSHA256:          "40b4528e8b106332adb14aa0602715e2eabea3991785852a78decee58ba89cf7",
		DecoderDataBytes:           8044544000,
		HardlinkedFileCount:        21,
		SourceDecoderNodes:         3787,
		OutputDecoderNodes:         3776,
		PrunedNodes:                11,
		ReplacedScatterNDNodes:     72,
		OutputScatterNDNodes:       0,
		OutputDynamicKVConcatNodes: 72,
		ConcatAxis:                 2,
		GraphInputs:                79,
		GraphOutputs:               74,
		GraphInitializers:          1856,
		Transformation:             "ScatterND(past, shared_indices, updates) -> Concat(past, updates, axis=2); prune dead index-generation nodes; annotate past_len/present_len/mask_len",
		PublishedArtifactModified:  false,
		ReplacementNodeCount:       72,
		ReplacementNodeNamesSHA256: "d4ff030285d40a16460dfe8592bc2085a224dc84153909fa577feb6f2f488557",
	},
}

var expectedRuntimeSources = map[string]fileHash{
	"tools/vlm_m47/dynamickv/convert_graph.py": {SHA256: "6aa1e74597b369aa37c2cfe3befae7272121b4c830da0a2a6da76132c9e89eff", Bytes: 14803},
	"tools/vlm_m47/dynamickv/main.go":          {SHA256: "d74f032337ca42c1bea7944b311d7ee6663e69d951008dae2e6c3e1ad8acd68b", Bytes: 62500},
	"vision/vlm/engine.go":                     {SHA256: "7e76b5a01773a96987846042d8d984a781f380e764f514e5e979960fae1101b3", Bytes: 48146},
	"vision/vlm/kv_cache.go":                   {SHA256: "1974cb986254a0833762e08113e321defbd8c1e7e8e3801ad93217d8ab986d3d", Bytes: 14525},
	"vision/vlm/manifest.go":                   {SHA256: "23707153623b54cc3d27aaa981b866ec44b71b1a1bb6356f92db4ab0be92405a", Bytes: 39340},
}

type comparisonExpectation struct {
	ID              string
	BaselineSHA256  string
	CandidateSHA256 string
	TokensEqual     bool
	TokensClose     bool
	BaselineChunks  int
	CandidateChunks int
	GoldenCount     int
}

var expectedCUDAComparisons = []comparisonExpectation{
	{"square_1to1_1obj", "a655dab781aa90a3b8e8688414b7b22b760bea86692d3b4e73466cc2168d626d", "a655dab781aa90a3b8e8688414b7b22b760bea86692d3b4e73466cc2168d626d", true, true, 2, 2, 16},
	{"seg_square_1obj", "79cd3ddb4c996e560147b36a4dd0d9871fad35b7f58cb579b1e416adf8005ed2", "79cd3ddb4c996e560147b36a4dd0d9871fad35b7f58cb579b1e416adf8005ed2", true, true, 2, 2, 18},
	{"wide_2obj_640x320", "ce1ab92c94755b65b3d3b7fde1ef2b61daa1a2329415ffd326f55efeef903ac3", "ce1ab92c94755b65b3d3b7fde1ef2b61daa1a2329415ffd326f55efeef903ac3", true, true, 2, 2, 16},
	{"tall_1obj_320x640", "fc0a848850602c62cca71e6da75549f7dc6658c246d22257e280af2c7743a148", "fc0a848850602c62cca71e6da75549f7dc6658c246d22257e280af2c7743a148", true, true, 2, 2, 16},
	{"extreme_wide_1024x96", "9a603ec7d4860cc81ea49aa3dea10e920d2c2ded0d697a48e09be4df5327a8d8", "9a603ec7d4860cc81ea49aa3dea10e920d2c2ded0d697a48e09be4df5327a8d8", true, true, 2, 2, 11},
	{"ocr_chinese_512x256", "785fb68cf0317226ed74070c6a666811b6f32f83864c4f23cbb5c38fd70008f9", "785fb68cf0317226ed74070c6a666811b6f32f83864c4f23cbb5c38fd70008f9", true, true, 2, 2, 12},
	{"blank_empty_320x192", "3ad8c470f0e75feb7e65b95d8727048e39129e71ef35bee4df9e92a49e9b1bf3", "3ad8c470f0e75feb7e65b95d8727048e39129e71ef35bee4df9e92a49e9b1bf3", true, true, 1, 1, 11},
	{"multi_5obj_480x480", "5af3f177d9d0cd510c68f8ae62dc6c5a02deae4535ce0340b48682142108e640", "0c0e81b85ee719ea7f1dcfc89ecae23d817cc3e6c73b945e438608c1601b43a0", false, true, 3, 3, 31},
	{"no_match_unicorn_384x384", "be1f734dd7f309bd11d61ab0d3208b132f958e3511416944d2df12b0e4655ff5", "be1f734dd7f309bd11d61ab0d3208b132f958e3511416944d2df12b0e4655ff5", true, true, 2, 2, 7},
}

var expectedCPUComparisons = []comparisonExpectation{
	{"square_1to1_1obj", "a655dab781aa90a3b8e8688414b7b22b760bea86692d3b4e73466cc2168d626d", "a655dab781aa90a3b8e8688414b7b22b760bea86692d3b4e73466cc2168d626d", true, true, 1, 1, 16},
	{"seg_square_1obj", "79cd3ddb4c996e560147b36a4dd0d9871fad35b7f58cb579b1e416adf8005ed2", "79cd3ddb4c996e560147b36a4dd0d9871fad35b7f58cb579b1e416adf8005ed2", true, true, 1, 1, 18},
	{"wide_2obj_640x320", "ce1ab92c94755b65b3d3b7fde1ef2b61daa1a2329415ffd326f55efeef903ac3", "ce1ab92c94755b65b3d3b7fde1ef2b61daa1a2329415ffd326f55efeef903ac3", true, true, 1, 1, 16},
	{"tall_1obj_320x640", "fc0a848850602c62cca71e6da75549f7dc6658c246d22257e280af2c7743a148", "fc0a848850602c62cca71e6da75549f7dc6658c246d22257e280af2c7743a148", true, true, 1, 1, 16},
	{"extreme_wide_1024x96", "9a603ec7d4860cc81ea49aa3dea10e920d2c2ded0d697a48e09be4df5327a8d8", "9a603ec7d4860cc81ea49aa3dea10e920d2c2ded0d697a48e09be4df5327a8d8", true, true, 1, 1, 11},
	{"ocr_chinese_512x256", "785fb68cf0317226ed74070c6a666811b6f32f83864c4f23cbb5c38fd70008f9", "785fb68cf0317226ed74070c6a666811b6f32f83864c4f23cbb5c38fd70008f9", true, true, 1, 1, 12},
	{"blank_empty_320x192", "3ad8c470f0e75feb7e65b95d8727048e39129e71ef35bee4df9e92a49e9b1bf3", "3ad8c470f0e75feb7e65b95d8727048e39129e71ef35bee4df9e92a49e9b1bf3", true, true, 1, 1, 11},
	{"multi_5obj_480x480", "0c0e81b85ee719ea7f1dcfc89ecae23d817cc3e6c73b945e438608c1601b43a0", "0c0e81b85ee719ea7f1dcfc89ecae23d817cc3e6c73b945e438608c1601b43a0", true, true, 2, 2, 31},
	{"no_match_unicorn_384x384", "be1f734dd7f309bd11d61ab0d3208b132f958e3511416944d2df12b0e4655ff5", "be1f734dd7f309bd11d61ab0d3208b132f958e3511416944d2df12b0e4655ff5", true, true, 1, 1, 7},
}

var expectedGates = []gateCheck{
	{ID: "published_2b_artifact_unchanged", Passed: true, Detail: "manifest=true decoder=true data=true"},
	{ID: "published_4b_artifact_unchanged", Passed: true, Detail: "manifest=true decoder=true data=true"},
	{ID: "conversion_2b_exact_length_concat", Passed: true, Detail: "replaced=56 pruned=11 out_scatter=0 concat=56 axis=2"},
	{ID: "conversion_4b_exact_length_concat", Passed: true, Detail: "replaced=72 pruned=11 out_scatter=0 concat=72 axis=2"},
	{ID: "runtime_contract_versions_3_and_4", Passed: true, Detail: "supported=[3,4] rejected=[2,5]"},
	{ID: "parity_2b_cuda_all_cases_within_m4_fp16_token_tolerance", Passed: true, Detail: "cases=9 tokens_close=true tokens_exact=false finish=true prompt_image=true contracts=3/4"},
	{ID: "parity_2b_cuda_golden_close_all", Passed: true, Detail: "golden_close=true"},
	{ID: "parity_2b_cuda_multichunk", Passed: true, Detail: "multi_chunk=true max_chunks=3"},
	{ID: "parity_2b_cuda_obj_hidden_within_m4_fp16_budget", Passed: true, Detail: "within_budget=true exact=false max_abs_diff=1 mean_abs_diff=0.12768614292144775 max_excess_ratio=0.0806924882629108 cosine=0.999996982069 budget=(atol=0.8 rtol=0.01 scale_rtol=0.005 mean_atol=0.2 mean_rtol=0.002 cosine>=0.9999)"},
	{ID: "parity_2b_cpu_all_cases_within_m4_fp16_token_tolerance", Passed: true, Detail: "cases=9 tokens_close=true tokens_exact=true finish=true prompt_image=true contracts=3/4"},
	{ID: "parity_2b_cpu_multichunk", Passed: true, Detail: "multi_chunk=true max_chunks=2"},
	{ID: "parity_2b_cpu_obj_hidden_within_m4_fp16_budget", Passed: true, Detail: "within_budget=true exact=false max_abs_diff=1 mean_abs_diff=0.04900895059108734 max_excess_ratio=0.05250721974271462 cosine=0.999999460606 budget=(atol=0.8 rtol=0.01 scale_rtol=0.005 mean_atol=0.2 mean_rtol=0.002 cosine>=0.9999)"},
	{ID: "parity_4b_cuda_all_prompts_exact", Passed: true, Detail: "prompts=3 tokens=true finish=true prompt_image=true contracts=3/4"},
	{ID: "parity_4b_cuda_multichunk", Passed: true, Detail: "multi_chunk=true"},
	{ID: "long_context_4b_repeat2500_completed", Passed: true, Detail: "completed=true prompt_tokens=7586 generated=2 finish=max_new_tokens contract=4 provider=cuda strict=true"},
	{ID: "long_context_4b_matches_phase39_tokens", Passed: true, Detail: "tokens=[785 2168] want=[785 2168]"},
	{ID: "long_context_4b_gpu_memory_sampled", Passed: true, Detail: "samples=1054 idle=1033 peak=11867 post=1024 err=\"\""},
}

type fileHash struct {
	SHA256 string `json:"sha256"`
	Bytes  int64  `json:"bytes"`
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
	SourceDecoderRel           string `json:"source_decoder_rel"`
	SourceDecoderSHA256        string `json:"source_decoder_sha256"`
	SourceDecoderBytes         int64  `json:"source_decoder_bytes"`
	OutputDecoderSHA256        string `json:"output_decoder_sha256"`
	OutputDecoderBytes         int64  `json:"output_decoder_bytes"`
	DecoderDataRel             string `json:"decoder_data_rel"`
	DecoderDataSHA256          string `json:"decoder_data_sha256"`
	DecoderDataBytes           int64  `json:"decoder_data_bytes"`
	HardlinkedFileCount        int    `json:"hardlinked_file_count"`
	SourceDecoderNodes         int    `json:"source_decoder_nodes"`
	OutputDecoderNodes         int    `json:"output_decoder_nodes"`
	PrunedNodes                int    `json:"pruned_nodes"`
	ReplacedScatterNDNodes     int    `json:"replaced_scatternd_nodes"`
	OutputScatterNDNodes       int    `json:"output_scatternd_nodes"`
	OutputDynamicKVConcatNodes int    `json:"output_dynamic_kv_concat_nodes"`
	ConcatAxis                 int    `json:"concat_axis"`
	AttentionMaskInputShape    []any  `json:"attention_mask_input_shape"`
	PastKVInputShape           []any  `json:"past_kv_input_shape"`
	PresentKVOutputShape       []any  `json:"present_kv_output_shape"`
	GraphInputs                int    `json:"graph_inputs"`
	GraphOutputs               int    `json:"graph_outputs"`
	GraphInitializers          int    `json:"graph_initializers"`
	Transformation             string `json:"transformation"`
	PublishedArtifactModified  bool   `json:"published_artifact_modified"`
	ReplacementNodeCount       int    `json:"replacement_node_count"`
	ReplacementNodeNamesSHA256 string `json:"replacement_node_names_sha256"`
}

type sourceArtifact struct {
	ModelDir          string   `json:"model_dir"`
	Manifest          fileHash `json:"manifest"`
	ActiveVariant     string   `json:"active_variant"`
	Variant           string   `json:"variant"`
	DecoderRel        string   `json:"decoder_rel"`
	Decoder           fileHash `json:"decoder"`
	DecoderDataRel    string   `json:"decoder_data_rel"`
	DecoderData       fileHash `json:"decoder_data"`
	GraphContractVer  int      `json:"graph_contract_version"`
	ManifestUnchanged bool     `json:"manifest_unchanged"`
	DecoderUnchanged  bool     `json:"decoder_unchanged"`
	DataUnchanged     bool     `json:"data_unchanged"`
}

type runtimeContractEvidence struct {
	SupportedGraphContractVersions []int  `json:"supported_graph_contract_versions"`
	DynamicKVGraphContractVersion  int    `json:"dynamic_kv_graph_contract_version"`
	LegacyV3DefaultPreserved       bool   `json:"legacy_v3_default_preserved"`
	AttentionMaskLength            string `json:"attention_mask_length"`
	PastKVShape                    string `json:"past_kv_shape"`
	PresentKVShape                 string `json:"present_kv_shape"`
	KVUpdateOp                     string `json:"kv_update_op"`
	BindingOutputAllocation        string `json:"binding_output_allocation"`
	NonBindingFallbackSupported    bool   `json:"non_binding_fallback_supported"`
	PublishedManifestVersion       int    `json:"published_manifest_version"`
}

type hiddenObservation struct {
	Executed        bool    `json:"executed"`
	TokenIndex      int     `json:"token_index"`
	HiddenLength    int     `json:"hidden_length"`
	HiddenSHA256    string  `json:"hidden_sha256"`
	PrefillChunks   int     `json:"prefill_chunks"`
	ReferenceAbsMax float64 `json:"reference_absmax,omitempty"`
	MaxAbsDiff      float64 `json:"max_abs_diff,omitempty"`
	MeanAbsDiff     float64 `json:"mean_abs_diff,omitempty"`
	MaxExcessRatio  float64 `json:"max_excess_ratio,omitempty"`
	Cosine          float64 `json:"cosine,omitempty"`
	Exact           bool    `json:"exact,omitempty"`
	WithinBudget    bool    `json:"within_budget,omitempty"`
	Error           string  `json:"error,omitempty"`
}

type parityCaseComparison struct {
	ID                    string `json:"id"`
	BaselineTokensSHA256  string `json:"baseline_tokens_sha256"`
	CandidateTokensSHA256 string `json:"candidate_tokens_sha256"`
	TokensEqual           bool   `json:"tokens_equal"`
	TokensClose           bool   `json:"tokens_close"`
	FinishEqual           bool   `json:"finish_equal"`
	PromptTokensEqual     bool   `json:"prompt_tokens_equal"`
	ImageTokensEqual      bool   `json:"image_tokens_equal"`
	BaselineChunks        int    `json:"baseline_prefill_chunks"`
	CandidateChunks       int    `json:"candidate_prefill_chunks"`
	GoldenTokenClose      bool   `json:"golden_tokens_close"`
	GoldenFinishEqual     bool   `json:"golden_finish_equal"`
	GoldenCount           int    `json:"golden_generated_count"`
	WantCount             int    `json:"want_generated_count"`
}

type provider2BParity struct {
	Policy                 string                 `json:"policy"`
	Provider               string                 `json:"provider"`
	GraphContractBaseline  int                    `json:"graph_contract_baseline"`
	GraphContractCandidate int                    `json:"graph_contract_candidate"`
	ChunkTokens            int                    `json:"prefill_chunk_tokens"`
	Cases                  int                    `json:"cases"`
	AllTokensExact         bool                   `json:"all_tokens_exact"`
	AllTokensClose         bool                   `json:"all_tokens_close"`
	AllFinishEqual         bool                   `json:"all_finish_equal"`
	AllPromptImageEqual    bool                   `json:"all_prompt_image_equal"`
	AllGoldenClose         bool                   `json:"all_golden_close"`
	MaxPrefillChunks       int                    `json:"max_prefill_chunks"`
	MultiChunkExecuted     bool                   `json:"multi_chunk_executed"`
	BaselineHidden         hiddenObservation      `json:"baseline_obj_hidden"`
	CandidateHidden        hiddenObservation      `json:"candidate_obj_hidden"`
	HiddenExact            bool                   `json:"obj_hidden_exact"`
	HiddenWithinBudget     bool                   `json:"obj_hidden_within_budget"`
	HiddenMaxAbsDiff       float64                `json:"obj_hidden_max_abs_diff"`
	HiddenMeanAbsDiff      float64                `json:"obj_hidden_mean_abs_diff"`
	HiddenMaxExcessRatio   float64                `json:"obj_hidden_max_excess_ratio"`
	HiddenCosine           float64                `json:"obj_hidden_cosine"`
	Comparisons            []parityCaseComparison `json:"comparisons"`
}

type promptComparison struct {
	ID              string `json:"id"`
	TokensEqual     bool   `json:"tokens_equal"`
	FinishEqual     bool   `json:"finish_equal"`
	PromptEqual     bool   `json:"prompt_tokens_equal"`
	ImageEqual      bool   `json:"image_tokens_equal"`
	BaselineChunks  int    `json:"baseline_prefill_chunks"`
	CandidateChunks int    `json:"candidate_prefill_chunks"`
	BaselineSHA256  string `json:"baseline_tokens_sha256"`
	CandidateSHA256 string `json:"candidate_tokens_sha256"`
}

type parity4B struct {
	Policy                 string             `json:"policy"`
	Provider               string             `json:"provider"`
	GraphContractBaseline  int                `json:"graph_contract_baseline"`
	GraphContractCandidate int                `json:"graph_contract_candidate"`
	ChunkTokens            int                `json:"prefill_chunk_tokens"`
	Prompts                int                `json:"prompts"`
	AllTokensExact         bool               `json:"all_tokens_exact"`
	AllFinishEqual         bool               `json:"all_finish_equal"`
	AllPromptImageEqual    bool               `json:"all_prompt_image_equal"`
	MultiChunkExecuted     bool               `json:"multi_chunk_executed"`
	Comparisons            []promptComparison `json:"comparisons"`
}

type longChildResult struct {
	Success            bool    `json:"success"`
	Error              string  `json:"error"`
	GraphContract      int     `json:"graph_contract_version"`
	Provider           string  `json:"provider"`
	StrictEP           bool    `json:"strict_ep"`
	CudaInitialized    bool    `json:"cuda_initialized"`
	Variant            string  `json:"variant"`
	ActivationDType    string  `json:"activation_dtype"`
	Repeat             int     `json:"repeat"`
	ChunkTokens        int     `json:"prefill_chunk_tokens"`
	MaxNewTokens       int     `json:"max_new_tokens"`
	PromptTokens       int     `json:"prompt_tokens"`
	ImageTokens        int     `json:"image_tokens"`
	GeneratedTokens    int     `json:"generated_tokens"`
	PrefillChunks      int     `json:"prefill_chunks"`
	FinishReason       string  `json:"finish_reason"`
	Tokens             []int   `json:"tokens"`
	TokensSHA256       string  `json:"tokens_sha256"`
	EngineInitMS       float64 `json:"engine_init_ms"`
	TotalMS            float64 `json:"total_ms"`
	PrefillMS          float64 `json:"prefill_ms"`
	DecodeMS           float64 `json:"decode_ms"`
	TokensMatchPhase39 bool    `json:"tokens_match_phase39"`
	PromptTokensMatch  bool    `json:"prompt_tokens_match"`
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

type longContextEvidence struct {
	Phase39ReferencePromptTokens int             `json:"phase39_reference_prompt_tokens"`
	Phase39ReferenceTokens       []int           `json:"phase39_reference_tokens"`
	Phase39ReferenceWallSeconds  float64         `json:"phase39_reference_wall_seconds"`
	Phase39ReferencePeakMiB      int             `json:"phase39_reference_peak_gpu_mib"`
	Child                        longChildResult `json:"child"`
	GPUMemory                    gpuMemorySample `json:"gpu_memory"`
	Completed                    bool            `json:"completed"`
	MatchesPhase39Tokens         bool            `json:"matches_phase39_tokens"`
	WallFasterThanPhase39        bool            `json:"wall_faster_than_phase39"`
	PeakLowerThanPhase39         bool            `json:"peak_gpu_lower_than_phase39"`
}

type gateCheck struct {
	ID     string `json:"id"`
	Passed bool   `json:"passed"`
	Detail string `json:"detail"`
}

type report struct {
	Schema                    string                        `json:"schema"`
	ReportType                string                        `json:"report_type"`
	GeneratedAt               string                        `json:"generated_at"`
	RunnerPrefix              string                        `json:"runner_prefix"`
	Method                    string                        `json:"method"`
	RuntimeContract           runtimeContractEvidence       `json:"runtime_contract"`
	PublishedArtifacts        map[string]sourceArtifact     `json:"published_artifacts"`
	Conversions               map[string]conversionEvidence `json:"conversions"`
	RuntimeSources            map[string]fileHash           `json:"runtime_sources"`
	Parity2B                  map[string]provider2BParity   `json:"parity_2b"`
	Parity4B                  parity4B                      `json:"parity_4b"`
	LongContext4B             longContextEvidence           `json:"long_context_4b"`
	Limitations               []string                      `json:"limitations"`
	GateChecks                []gateCheck                   `json:"gate_checks"`
	GateAllPassed             bool                          `json:"gate_all_passed"`
	Recommended               bool                          `json:"recommended"`
	Adopted                   bool                          `json:"adopted"`
	AdoptionStatus            string                        `json:"adoption_status"`
	PublishedArtifactModified bool                          `json:"published_artifact_modified"`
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

func shapeMatches(got []any, want ...any) bool {
	if len(got) != len(want) {
		return false
	}
	for i := range want {
		if fmt.Sprint(got[i]) != fmt.Sprint(want[i]) {
			return false
		}
	}
	return true
}

func validateHidden(name string, h hiddenObservation, want hiddenObservation, candidate bool) error {
	if h.Executed != want.Executed || h.TokenIndex != want.TokenIndex || h.HiddenLength != want.HiddenLength ||
		h.HiddenSHA256 != want.HiddenSHA256 || h.PrefillChunks != want.PrefillChunks ||
		h.ReferenceAbsMax != want.ReferenceAbsMax || h.MaxAbsDiff != want.MaxAbsDiff ||
		h.MeanAbsDiff != want.MeanAbsDiff || h.MaxExcessRatio != want.MaxExcessRatio ||
		h.Cosine != want.Cosine || h.Exact != want.Exact || h.WithinBudget != want.WithinBudget ||
		h.Error != want.Error {
		return fmt.Errorf("%s hidden mismatch: got=%+v want=%+v", name, h, want)
	}
	if candidate && (h.ReferenceAbsMax != 0 || h.MaxAbsDiff != 0 || h.MeanAbsDiff != 0 || h.MaxExcessRatio != 0 || h.Cosine != 0 || h.WithinBudget || h.Exact) {
		return fmt.Errorf("%s candidate hidden must not carry comparison metrics", name)
	}
	return nil
}

func validate2B(name string, p provider2BParity) error {
	wantCUDA := name == "cuda"
	if wantCUDA {
		if p.Policy != "require_gpu" || p.Provider != "cuda" || p.ChunkTokens != 128 || p.MaxPrefillChunks != 3 || p.AllTokensExact {
			return fmt.Errorf("2B CUDA provider header mismatch")
		}
	} else if name == "cpu" {
		if p.Policy != "cpu_only" || p.Provider != "cpu" || p.ChunkTokens != 256 || p.MaxPrefillChunks != 2 || !p.AllTokensExact {
			return fmt.Errorf("2B CPU provider header mismatch")
		}
	} else {
		return fmt.Errorf("unknown 2B provider %q", name)
	}
	if p.GraphContractBaseline != 3 || p.GraphContractCandidate != 4 || p.Cases != 9 ||
		!p.AllTokensClose || !p.AllFinishEqual || !p.AllPromptImageEqual || !p.AllGoldenClose || !p.MultiChunkExecuted {
		return fmt.Errorf("2B %s parity summary mismatch", name)
	}
	if p.BaselineHidden.Exact || p.CandidateHidden.Exact || p.HiddenExact || !p.HiddenWithinBudget ||
		p.BaselineHidden.Error != "" || p.CandidateHidden.Error != "" ||
		p.BaselineHidden.HiddenSHA256 == p.CandidateHidden.HiddenSHA256 {
		return fmt.Errorf("2B %s hidden summary mismatch", name)
	}
	var baseWant hiddenObservation
	var candSHA string
	if wantCUDA {
		baseWant = hiddenObservation{Executed: true, TokenIndex: 184, HiddenLength: 2048, HiddenSHA256: "cc23b83633d5ad329e94c39bbca6a084313784c05cedaf02d101cb060171aa8b", PrefillChunks: 2, ReferenceAbsMax: 1398, MaxAbsDiff: 1, MeanAbsDiff: 0.12768614292144775, MaxExcessRatio: 0.0806924882629108, Cosine: 0.9999969820690894, WithinBudget: true}
		candSHA = "f22f0c506d1c7b9fc309ba0077738c7e41bf904bf9cc623c8897278abbea9e57"
	} else {
		baseWant = hiddenObservation{Executed: true, TokenIndex: 184, HiddenLength: 2048, HiddenSHA256: "821ca0a0d3463b8c3f1759065549e5ce7c19d03524b665740fe07cbe803f02ec", PrefillChunks: 1, ReferenceAbsMax: 1397, MaxAbsDiff: 1, MeanAbsDiff: 0.04900895059108734, MaxExcessRatio: 0.05250721974271462, Cosine: 0.9999994606058681, WithinBudget: true}
		candSHA = "f81259c0116d8c5112e4eaa514d064afbac8bc9e3e223ff1678ca04158797754"
	}
	if err := validateHidden("2B "+name+" baseline", p.BaselineHidden, baseWant, false); err != nil {
		return err
	}
	candWant := hiddenObservation{Executed: true, TokenIndex: 184, HiddenLength: 2048, HiddenSHA256: candSHA, PrefillChunks: baseWant.PrefillChunks}
	if err := validateHidden("2B "+name+" candidate", p.CandidateHidden, candWant, true); err != nil {
		return err
	}
	if p.HiddenMaxAbsDiff != 1 || p.HiddenMeanAbsDiff != baseWant.MeanAbsDiff ||
		p.HiddenMaxExcessRatio != baseWant.MaxExcessRatio || p.HiddenCosine != baseWant.Cosine {
		return fmt.Errorf("2B %s hidden metric propagation mismatch", name)
	}
	wantComparisons := expectedCUDAComparisons
	if !wantCUDA {
		wantComparisons = expectedCPUComparisons
	}
	if len(p.Comparisons) != len(wantComparisons) {
		return fmt.Errorf("2B %s comparisons len=%d want %d", name, len(p.Comparisons), len(wantComparisons))
	}
	for i, want := range wantComparisons {
		c := p.Comparisons[i]
		tokEq := c.BaselineTokensSHA256 == c.CandidateTokensSHA256
		if c.ID != want.ID || c.BaselineTokensSHA256 != want.BaselineSHA256 || c.CandidateTokensSHA256 != want.CandidateSHA256 ||
			c.TokensEqual != want.TokensEqual || c.TokensClose != want.TokensClose ||
			c.TokensEqual != tokEq || !c.TokensClose || !c.FinishEqual || !c.PromptTokensEqual || !c.ImageTokensEqual ||
			c.BaselineChunks != want.BaselineChunks || c.CandidateChunks != want.CandidateChunks ||
			!c.GoldenTokenClose || !c.GoldenFinishEqual || c.GoldenCount != want.GoldenCount || c.WantCount != want.GoldenCount {
			return fmt.Errorf("2B %s comparison[%d] mismatch: %+v", name, i, c)
		}
	}
	return nil
}

func validate4B(p parity4B) error {
	if p.Policy != "require_gpu" || p.Provider != "cuda" || p.GraphContractBaseline != 3 || p.GraphContractCandidate != 4 ||
		p.ChunkTokens != 128 || p.Prompts != 3 || !p.AllTokensExact || !p.AllFinishEqual || !p.AllPromptImageEqual ||
		!p.MultiChunkExecuted || len(p.Comparisons) != 3 {
		return fmt.Errorf("4B parity header mismatch")
	}
	want := []promptComparison{
		{ID: "simple_image_qa_16", TokensEqual: true, FinishEqual: true, PromptEqual: true, ImageEqual: true, BaselineChunks: 1, CandidateChunks: 1, BaselineSHA256: "cdab19bf2ff7c0ea653108de8dbdbe9816978abce0e04c64ee368b5d163fbb3d", CandidateSHA256: "cdab19bf2ff7c0ea653108de8dbdbe9816978abce0e04c64ee368b5d163fbb3d"},
		{ID: "count_question_8", TokensEqual: true, FinishEqual: true, PromptEqual: true, ImageEqual: true, BaselineChunks: 1, CandidateChunks: 1, BaselineSHA256: "12db26624f98af3aca8b9ded748a0eee5e729164ce560511ff21207fcdfe678d", CandidateSHA256: "12db26624f98af3aca8b9ded748a0eee5e729164ce560511ff21207fcdfe678d"},
		{ID: "repeated_prefix_repeat100_8", TokensEqual: true, FinishEqual: true, PromptEqual: true, ImageEqual: true, BaselineChunks: 4, CandidateChunks: 4, BaselineSHA256: "269dba1e03c3f127ee1f8cb076cd5dfee2c90453616ba098d8f61a019ee55d97", CandidateSHA256: "269dba1e03c3f127ee1f8cb076cd5dfee2c90453616ba098d8f61a019ee55d97"},
	}
	if !reflect.DeepEqual(p.Comparisons, want) {
		return fmt.Errorf("4B parity comparisons mismatch")
	}
	return nil
}

func validateLong(l longContextEvidence) error {
	if l.Phase39ReferencePromptTokens != 7586 || !reflect.DeepEqual(l.Phase39ReferenceTokens, []int{785, 2168}) ||
		l.Phase39ReferenceWallSeconds != 188.80291 || l.Phase39ReferencePeakMiB != 11935 {
		return fmt.Errorf("long-context Phase39 reference mismatch")
	}
	c := l.Child
	wantSHA := intsSHA256([]int{785, 2168})
	if !c.Success || c.Error != "" || c.GraphContract != 4 || c.Provider != "cuda" || !c.StrictEP || !c.CudaInitialized ||
		c.Variant != "fp16" || c.ActivationDType != "float16" || c.Repeat != 2500 || c.ChunkTokens != 256 || c.MaxNewTokens != 2 ||
		c.PromptTokens != 7586 || c.ImageTokens != 70 || c.GeneratedTokens != 2 || c.PrefillChunks != 30 ||
		c.FinishReason != "max_new_tokens" || !reflect.DeepEqual(c.Tokens, []int{785, 2168}) ||
		c.TokensSHA256 != wantSHA || !c.TokensMatchPhase39 || !c.PromptTokensMatch {
		return fmt.Errorf("long-context child result mismatch: %+v", c)
	}
	if !(c.EngineInitMS > 0) || !(c.TotalMS > 0) || !(c.PrefillMS > 0) || !(c.DecodeMS > 0) ||
		c.PrefillMS+c.DecodeMS > c.TotalMS || math.IsNaN(c.TotalMS) || math.IsInf(c.TotalMS, 0) {
		return fmt.Errorf("long-context timing invalid")
	}
	g := l.GPUMemory
	if g.Sampler != "nvidia-smi memory.used" || g.IntervalMS != 100 || g.Samples <= 0 || g.IdleBeforeMiB <= 0 ||
		g.PeakMiB <= 0 || g.PostMiB <= 0 || g.SamplerError != "" || g.PeakMiB < g.IdleBeforeMiB || g.PeakMiB < g.PostMiB {
		return fmt.Errorf("long-context GPU memory sample invalid")
	}
	if g.PeakMiB != 11867 || c.TotalMS/1000.0 >= l.Phase39ReferenceWallSeconds || g.PeakMiB >= l.Phase39ReferencePeakMiB {
		return fmt.Errorf("long-context comparison gate mismatch")
	}
	if !l.Completed || !l.MatchesPhase39Tokens || !l.WallFasterThanPhase39 || !l.PeakLowerThanPhase39 {
		return fmt.Errorf("long-context summary flags mismatch")
	}
	return nil
}

func validateGate(r *report) error {
	if !reflect.DeepEqual(r.GateChecks, expectedGates) || len(r.GateChecks) != reportTotalCount {
		return fmt.Errorf("gate checks mismatch")
	}
	seen := map[string]bool{}
	for _, g := range r.GateChecks {
		if seen[g.ID] || g.ID == "" || g.Detail == "" || !g.Passed {
			return fmt.Errorf("gate duplicate/empty/failed: %q", g.ID)
		}
		seen[g.ID] = true
	}
	if !r.GateAllPassed {
		return fmt.Errorf("gate_all_passed mismatch")
	}
	return nil
}

func validateConversion(name string, c conversionEvidence) error {
	want, ok := expectedConversions[name]
	if !ok {
		return fmt.Errorf("unknown conversion %q", name)
	}
	gotStatic := c
	gotStatic.AttentionMaskInputShape = nil
	gotStatic.PastKVInputShape = nil
	gotStatic.PresentKVOutputShape = nil
	if !reflect.DeepEqual(gotStatic, want) {
		return fmt.Errorf("conversion %s static evidence mismatch", name)
	}
	if c.OutputScatterNDNodes != 0 || c.OutputDynamicKVConcatNodes != c.ReplacedScatterNDNodes ||
		c.ConcatAxis != 2 || c.GraphContractVersionIn != 3 || c.GraphContractVersionOut != 4 ||
		c.PublishedArtifactModified || c.ReplacementNodeCount != c.ReplacedScatterNDNodes ||
		c.Schema != "m47-dynamic-kv-graph-conversion-v1" || c.Variant != "fp16" {
		return fmt.Errorf("conversion %s structural invariants mismatch", name)
	}
	if !shapeMatches(c.AttentionMaskInputShape, "B", "mask_len") ||
		!shapeMatches(c.PastKVInputShape, "B", 8, "past_len", 128) ||
		!shapeMatches(c.PresentKVOutputShape, "B", 8, "present_len", 128) {
		return fmt.Errorf("conversion %s symbolic shapes mismatch", name)
	}
	return nil
}

func validateReport(r *report) error {
	if r.Schema != reportSchema || r.ReportType != reportType || r.RunnerPrefix != runnerPrefix ||
		r.Method != method || !reflect.DeepEqual(r.RuntimeContract, expectedRuntimeContract) {
		return fmt.Errorf("report header/runtime contract mismatch")
	}
	ts, err := time.Parse(time.RFC3339, r.GeneratedAt)
	if err != nil || !strings.HasSuffix(r.GeneratedAt, "Z") || ts.Location() != time.UTC || ts.IsZero() {
		return fmt.Errorf("generated_at invalid: %q", r.GeneratedAt)
	}
	if len(r.PublishedArtifacts) != 2 || !reflect.DeepEqual(r.PublishedArtifacts, expectedPublishedArtifacts) {
		return fmt.Errorf("published artifacts mismatch")
	}
	if len(r.Conversions) != 2 {
		return fmt.Errorf("conversions len=%d want 2", len(r.Conversions))
	}
	for name := range expectedConversions {
		c, ok := r.Conversions[name]
		if !ok {
			return fmt.Errorf("missing conversion %s", name)
		}
		if err := validateConversion(name, c); err != nil {
			return err
		}
	}
	if len(r.RuntimeSources) != runtimeSourceCount || !reflect.DeepEqual(r.RuntimeSources, expectedRuntimeSources) {
		return fmt.Errorf("runtime sources mismatch")
	}
	if len(r.Parity2B) != 2 {
		return fmt.Errorf("parity_2b len=%d want 2", len(r.Parity2B))
	}
	for _, name := range []string{"cuda", "cpu"} {
		p, ok := r.Parity2B[name]
		if !ok {
			return fmt.Errorf("missing parity_2b %s", name)
		}
		if err := validate2B(name, p); err != nil {
			return err
		}
	}
	if err := validate4B(r.Parity4B); err != nil {
		return err
	}
	if err := validateLong(r.LongContext4B); err != nil {
		return err
	}
	if !reflect.DeepEqual(r.Limitations, expectedLimitations) {
		return fmt.Errorf("limitations mismatch")
	}
	if err := validateGate(r); err != nil {
		return err
	}
	if !r.Recommended || r.Adopted || r.AdoptionStatus != adoptionStatusPass || r.PublishedArtifactModified {
		return fmt.Errorf("top-level adoption/state mismatch")
	}
	return nil
}

func bindPublishedManifest(role, path, expectedSHA string, rep *report) error {
	raw, err := os.ReadFile(path)
	if err != nil {
		return fmt.Errorf("read %s manifest: %w", role, err)
	}
	sha := sha256Hex(raw)
	artifact := rep.PublishedArtifacts[role]
	if sha != artifact.Manifest.SHA256 || int64(len(raw)) != artifact.Manifest.Bytes {
		return fmt.Errorf("%s manifest does not match report artifact hash/bytes", role)
	}
	if expectedSHA != "" && sha != expectedSHA {
		return fmt.Errorf("%s manifest sha256=%s want %s", role, sha, expectedSHA)
	}
	var m manifestDoc
	if err := json.Unmarshal(raw, &m); err != nil {
		return fmt.Errorf("parse %s manifest: %w", role, err)
	}
	wantFamily := map[string]string{"2b": "wevisone-vl", "4b": "qwen3-vl"}[role]
	wantRevision := map[string]string{"2b": "tencent/WeVisOne-VL-2B@fcf8c8ca7fa481b514005ef591c8b72bed39618a", "4b": "Qwen/Qwen3-VL-4B-Instruct@ebb281ec70b05090aa6165b016eac8ec08e71b17"}[role]
	wantWeights := map[string]string{"2b": "5a843ab41b29946a712608a8f27e04149c5923d979d93973dac14ca4565f5f9e", "4b": "0b6fede7f8ae1facb47bac46b1e1e68189aa9a5dacce38a6ce12ddf0966d3209"}[role]
	if m.VLM.ModelFamily != wantFamily || m.VLM.ModelRevision != wantRevision || m.VLM.WeightsSHA256 != wantWeights {
		return fmt.Errorf("%s manifest source metadata mismatch", role)
	}
	if m.VLM.GraphContractVersion != float64(3) {
		return fmt.Errorf("%s manifest graph_contract_version=%v want 3", role, m.VLM.GraphContractVersion)
	}
	if m.VLM.Quantization.ActiveVariant != artifact.ActiveVariant {
		return fmt.Errorf("%s manifest active_variant=%q want %q", role, m.VLM.Quantization.ActiveVariant, artifact.ActiveVariant)
	}
	if role == "2b" {
		if _, ok := m.VLM.Quantization.Variants["fp32"]; !ok {
			return errors.New("2B manifest missing fp32 variant")
		}
		if _, ok := m.VLM.Quantization.Variants["fp16"]; !ok {
			return errors.New("2B manifest missing fp16 variant")
		}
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

type sourceManifestEntry struct {
	Path   string
	SHA256 string
}

func validateSourceManifest(path string, rep *report, repoRoot string) error {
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
	if lines[0] != "# schema "+phase47SourceSchema || lines[1] != "# roots "+phase47SourceRoots || lines[2] != "# suffixes "+phase47SourceSuffix {
		return fmt.Errorf("source manifest header schema/roots/suffixes mismatch")
	}
	if !strings.HasPrefix(lines[3], "# aggregate_sha256 ") {
		return fmt.Errorf("source manifest aggregate header malformed")
	}
	agg := strings.TrimPrefix(lines[3], "# aggregate_sha256 ")
	if len(agg) != 64 {
		return fmt.Errorf("source manifest aggregate length=%d", len(agg))
	}
	if !strings.HasPrefix(lines[4], "# files ") {
		return fmt.Errorf("source manifest files header malformed")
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
	if agg != phase47SourceAggregate || fileCount != phase47SourceFiles || manifestLines != phase47SourceLines {
		return fmt.Errorf("source manifest aggregate/files/lines not frozen: aggregate=%s files=%d lines=%d", agg, fileCount, manifestLines)
	}
	for _, e := range entries {
		allowed := false
		for _, root := range strings.Split(phase47SourceRoots, ",") {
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
		"vision/vlm/dynamic_kv_test.go",
		"tools/vlm_m47/02_hash_sources.py",
		"tools/vlm_m47/dynamickv/convert_graph.py",
		"tools/vlm_m47/dynamickv/main.go",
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

func run(reportPath, expectedSHA, manifest2B, expected2BSHA, manifest4B, expected4BSHA, sourceManifest, repoRoot string) error {
	raw, err := os.ReadFile(reportPath)
	if err != nil {
		return fmt.Errorf("read report: %w", err)
	}
	if len(raw) != reportBytes {
		return fmt.Errorf("report bytes=%d want %d", len(raw), reportBytes)
	}
	sha := sha256Hex(raw)
	if expectedSHA != "" && sha != expectedSHA {
		return fmt.Errorf("report sha256=%s want %s", sha, expectedSHA)
	}
	if sha != reportSHA256 {
		return fmt.Errorf("report sha256=%s want frozen %s", sha, reportSHA256)
	}
	var rep report
	if err := strictDecode(raw, &rep); err != nil {
		return err
	}
	if err := validateReport(&rep); err != nil {
		return err
	}
	fmt.Printf("OK schema=%s report_sha256=%s bytes=%d gate_all_passed=%v gates=%d/%d recommended=%v adopted=%v\n",
		rep.Schema, sha, len(raw), rep.GateAllPassed, reportPassedCount, reportTotalCount, rep.Recommended, rep.Adopted)
	if strings.TrimSpace(manifest2B) != "" {
		if err := bindPublishedManifest("2b", manifest2B, expected2BSHA, &rep); err != nil {
			return err
		}
		fmt.Printf("BOUND manifest_2b_sha256=%s active_variant=fp32 graph_contract=3\n", rep.PublishedArtifacts["2b"].Manifest.SHA256)
	} else if expected2BSHA != "" {
		return errors.New("-expected-2b-manifest-sha256 requires -manifest-2b")
	}
	if strings.TrimSpace(manifest4B) != "" {
		if err := bindPublishedManifest("4b", manifest4B, expected4BSHA, &rep); err != nil {
			return err
		}
		fmt.Printf("BOUND manifest_4b_sha256=%s active_variant=fp16 graph_contract=3\n", rep.PublishedArtifacts["4b"].Manifest.SHA256)
	} else if expected4BSHA != "" {
		return errors.New("-expected-4b-manifest-sha256 requires -manifest-4b")
	}
	if strings.TrimSpace(sourceManifest) != "" {
		if err := validateSourceManifest(sourceManifest, &rep, repoRoot); err != nil {
			return err
		}
		fmt.Printf("BOUND source_manifest=%s schema=%s runtime_sources=%d\n", filepath.ToSlash(sourceManifest), phase47SourceSchema, len(rep.RuntimeSources))
	} else if repoRoot != "" {
		return errors.New("-repo-root requires -source-manifest")
	}
	return nil
}

func main() {
	reportPath := flag.String("report", defaultReportPath, "frozen Phase 47 report path")
	expectedSHA := flag.String("expected-sha256", "", "expected report SHA-256 (optional but recommended)")
	manifest2B := flag.String("manifest-2b", "", "published WeVisOne-VL-2B manifest path (optional)")
	expected2BSHA := flag.String("expected-2b-manifest-sha256", "", "expected 2B manifest SHA-256 (requires -manifest-2b)")
	manifest4B := flag.String("manifest-4b", "", "published Qwen3-VL-4B manifest path (optional)")
	expected4BSHA := flag.String("expected-4b-manifest-sha256", "", "expected 4B manifest SHA-256 (requires -manifest-4b)")
	sourceManifest := flag.String("source-manifest", "", "Phase 47 source manifest path (optional)")
	repoRoot := flag.String("repo-root", "", "repository root for verifying source manifest file hashes (optional, requires -source-manifest)")
	flag.Parse()
	if err := run(*reportPath, *expectedSHA, *manifest2B, *expected2BSHA, *manifest4B, *expected4BSHA, *sourceManifest, *repoRoot); err != nil {
		fmt.Fprintf(os.Stderr, "dynamickvcheck: %v\n", err)
		os.Exit(1)
	}
}
