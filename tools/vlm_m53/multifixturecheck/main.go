package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"
)

const (
	reportSchema      = "m53-prefill-multifixture-attribution-report-v1"
	reportType        = "vlm_m53_wevisone2b_prefill_multifixture_provider_contract_attribution"
	runnerPrefix      = "multifixture:"
	checkerPrefix     = "multifixturecheck:"
	reportPathDefault = "tools/vlm_m53/out/prefill-multifixture-attribution-report.json"

	reportSHA256 = "53a70e8a60eeedb5ac52a58eb2806f10bb523602ae87caa1967206aac68f5baf"
	reportBytes  = 740473

	sourceManifestSchema   = "phase53-multifixture-attribution-source-manifest-v1"
	sourceManifestRoots    = "vision/vlm,vision/qwen3vl,tools/vlm_m53"
	sourceManifestSuffixes = ".go,.py"
	sourceManifestAgg      = "0857a523dc20eefb3950852aebd143a4f502388cf6a9bad66d3906309545ed4b"
	sourceManifestFiles    = 79
	sourceManifestLines    = 26602

	modelFamily    = "wevisone-vl"
	modelRevision  = "tencent/WeVisOne-VL-2B@fcf8c8ca7fa481b514005ef591c8b72bed39618a"
	weightsSHA256  = "5a843ab41b29946a712608a8f27e04149c5923d979d93973dac14ca4565f5f9e"
	variant        = "fp16"
	publishedGraph = 3
	candidateGraph = 4

	publishedManifestSHA = "671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188"
	publishedManifestB   = 19618
	candidateManifestSHA = "1133cac0478182cc6d1d51f3b58f0a76a04030caa9a51f5f68a13d162ae10cd2"
	candidateManifestB   = 19185
	conversionRecordSHA  = "4f743db3cb8a74db6d602e0ba8c9f5174352c762068a4acc0023e5ce808792b6"
	conversionRecordB    = 4638
	goldenJSONSHA        = "16dd06cf8b35a63db94f93872d6180fb27b95f97d9bca548b81640efdf6af99a"
	goldenJSONBytes      = 336271
	expectedTop1ID       = 152670
	expectedKVLayersNum  = 3
	expectedKVHeads      = 8
	expectedHeadDim      = 128
	hiddenLen            = 2048
	logitsLen            = 152680
	singleChunkTokens    = 8192
	transformationText   = "ScatterND(past, shared_indices, updates) -> Concat(past, updates, axis=2); prune dead index-generation nodes; annotate past_len/present_len/mask_len"
	adoptionStatus       = "diagnostic_evidence_only_no_publish"

	publishedDecoderSHA    = "bfae902a1697816119d5b47e5d264bf8f9dc9be14399159687bfe08e7561fa26"
	publishedDecoderB      = 540302
	publishedDataSHA       = "8f72a72ade75fee898d4c99305aff1aebcfe886277ca72befc709ce2f1935282"
	publishedDataB         = 3443949568
	publishedVisionSHA     = "dbec54746728c7ccf14aa196dd1d62269e4608575708b9845e08e95b09393e66"
	publishedVisionB       = 932819
	publishedVisionDataSHA = "8b669350cc59fa5176c6cd31ca4d4b1198f74a2d455ee6e5c06924db1492f778"
	publishedVisionDataB   = 813170688
	publishedEmbedSHA      = "e92290a63bbbadeb9e6ea5607c3bbf76aa65cb3e940500d5a73e3501959d5bef"
	publishedEmbedB        = 757
	publishedEmbedDataSHA  = "b64d9874f795a1f69605cdaa270b3a5bfe6a1cfb305abfa9fb1fb5bbefcf9f64"
	publishedEmbedDataB    = 625377280
	candidateDecoderSHA    = "80ab094c3373bbfa0e563f941d38219282443e111dd759c9dac614c529e5d21a"
	candidateDecoderB      = 540786
)

var frozenGateAll = true

const frozenReportJSON = `{
  "schema": "m53-prefill-multifixture-attribution-report-v1",
  "report_type": "vlm_m53_wevisone2b_prefill_multifixture_provider_contract_attribution",
  "generated_at": "2027-01-01T12:25:38Z",
  "runner_prefix": "multifixture:",
  "method": "Live Go vision/vlm prefill attribution diagnostics on one Windows x64 host (NVIDIA GeForce RTX 4070 Ti 12 GiB, ONNX Runtime 1.32.0) with published WeVisOne-VL-2B fp16 contract v3 and repository-external Phase 47 contract v4 candidate across all 9 M1 generate golden cases (runtime prompt lengths 95-260, runtime visual tokens 60-225; blank_empty_320x192 runs under manifest min_pixels=16384 producing 60 visual tokens vs M1 fixture processor min_pixels=65536 golden 77, golden input_ids=112 vs runtime 95; the other 8 cases match golden token counts), greedy-argmax top-1 only (no decode loop), KV observation layers [0,13,27]; CPU and CUDA single-chunk prefill, CUDA EmbedOnGPU=false/true placement, and CPU-engine execution with CUDA vision features injected to isolate a fixed-vision/embedding CPU-vs-CUDA decoder comparison; diagnostic logits bounds max_abs_diff\u003c=0.25 and cosine\u003e=0.999, vision bounds max_abs_diff\u003c=4.0 and cosine\u003e=0.99; no production default change.",
  "limitations": [
    "One 2B fp16 artifact pair (published contract v3 and repository-external Phase 47 v4 candidate), nine M1 generate golden cases from tools/vlm_m1/fixtures (one case per prompt/image geometry), one Windows x64 host (RTX 4070 Ti 12 GiB, ONNX Runtime 1.32.0); no 4B, source-weight, multi-GPU, or cross-platform evidence.",
    "Prefill-only diagnostics with greedy top-1 only; no decode loop, no end-to-end generation, no task-quality or production-default claim; the tenth M1 case obj_capture_square is not part of the generate-case matrix.",
    "Runtime preprocessing follows manifest image_processor min_pixels=16384/max_pixels=2073600; for blank_empty_320x192 this yields 60 visual tokens (runtime prompt 95), while M1 golden was generated with processor_config min_pixels=65536 yielding 77 visual tokens (golden input_ids=112); the other eight cases match golden token counts. Golden metadata is recorded per fixture and is not asserted equal to runtime tokens for that case.",
    "Diagnostic bounds (logits max_abs_diff\u003c=0.25, cosine\u003e=0.999; vision max_abs_diff\u003c=4.0, cosine\u003e=0.99) are reporting thresholds chosen for this attribution study, not model acceptance gates or production tolerances.",
    "The fixed-vision CPU-engine run injects CUDA Engine v3 vision features into a CPU engine with EmbedOnGPU=false; the comparison isolates the decoder provider delta for this injected-vision configuration only and does not cover other cross-feed combinations.",
    "All runs use a single prefill chunk (PrefillChunkTokens=8192 \u003e prompt length) and MaxNewTokens=1; chunked-prefill and multi-token decode behavior are outside this phase and are covered by Phases 50-52 only on selected cases.",
    "prefill_ms is single-run wall time recorded by the runtime diagnostic helper for embed+decoder prefill (vision tower excluded) and is not a performance benchmark.",
    "Diagnostic evidence only: recommended=false, adopted=false, adoption_status=diagnostic_evidence_only_no_publish; published artifacts and production defaults are unchanged and no contract v4 rollout is performed."
  ],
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
    "published_graph_contract_version": 3,
    "candidate_graph_contract_version": 4,
    "published_active_variant": "fp32",
    "candidate_active_variant": "fp16",
    "case_ids": [
      "square_1to1_1obj",
      "seg_square_1obj",
      "wide_2obj_640x320",
      "tall_1obj_320x640",
      "extreme_wide_1024x96",
      "ocr_chinese_512x256",
      "blank_empty_320x192",
      "multi_5obj_480x480",
      "no_match_unicorn_384x384"
    ],
    "expected_top1_id": 152670,
    "expected_kv_layers": [
      0,
      13,
      27
    ],
    "expected_kv_heads": 8,
    "expected_head_dim": 128,
    "expected_hidden_size": 2048,
    "single_chunk_tokens": 8192,
    "max_new_tokens": 1
  },
  "fixtures": [
    {
      "case_id": "square_1to1_1obj",
      "fixture_path": "tools/vlm_m1/fixtures/images/square_1to1_1obj.png",
      "fixture_image": {
        "sha256": "1eac5098e11f92c90a8f7f6d60ca78968d47b1a2355641844bfc5a908a31a3ff",
        "bytes": 1381
      },
      "golden_json": {
        "sha256": "16dd06cf8b35a63db94f93872d6180fb27b95f97d9bca548b81640efdf6af99a",
        "bytes": 336271
      },
      "chat_text_sha256": "61e5a9a485dc1535cc5cbe29ad8da8fd7db4ff0d768843a3c2628285855ca477",
      "golden_input_tokens": 179,
      "golden_image_tokens": 144,
      "golden_visual_tokens": 144,
      "input_tokens": 179,
      "image_tokens": 144,
      "visual_tokens": 144,
      "expected_decode_next_token_id": 152670
    },
    {
      "case_id": "seg_square_1obj",
      "fixture_path": "tools/vlm_m1/fixtures/images/square_1to1_1obj.png",
      "fixture_image": {
        "sha256": "1eac5098e11f92c90a8f7f6d60ca78968d47b1a2355641844bfc5a908a31a3ff",
        "bytes": 1381
      },
      "golden_json": {
        "sha256": "16dd06cf8b35a63db94f93872d6180fb27b95f97d9bca548b81640efdf6af99a",
        "bytes": 336271
      },
      "chat_text_sha256": "5614d8bf9e3f8e5cc1061d680e7435f174bdaf5ba893199ba869a46b302b2f49",
      "golden_input_tokens": 184,
      "golden_image_tokens": 144,
      "golden_visual_tokens": 144,
      "input_tokens": 184,
      "image_tokens": 144,
      "visual_tokens": 144,
      "expected_decode_next_token_id": 152670
    },
    {
      "case_id": "wide_2obj_640x320",
      "fixture_path": "tools/vlm_m1/fixtures/images/wide_2obj_640x320.png",
      "fixture_image": {
        "sha256": "d8be0c05fe7d39e1b807618befa7b08ea5f1f79b6fd3bcae71cfe85cc7648747",
        "bytes": 2294
      },
      "golden_json": {
        "sha256": "16dd06cf8b35a63db94f93872d6180fb27b95f97d9bca548b81640efdf6af99a",
        "bytes": 336271
      },
      "chat_text_sha256": "61e5a9a485dc1535cc5cbe29ad8da8fd7db4ff0d768843a3c2628285855ca477",
      "golden_input_tokens": 235,
      "golden_image_tokens": 200,
      "golden_visual_tokens": 200,
      "input_tokens": 235,
      "image_tokens": 200,
      "visual_tokens": 200,
      "expected_decode_next_token_id": 152670
    },
    {
      "case_id": "tall_1obj_320x640",
      "fixture_path": "tools/vlm_m1/fixtures/images/tall_1obj_320x640.png",
      "fixture_image": {
        "sha256": "e9720db7ce653ad66fbc7408dac55af3acf63396ce527207358712f704ebb38b",
        "bytes": 2401
      },
      "golden_json": {
        "sha256": "16dd06cf8b35a63db94f93872d6180fb27b95f97d9bca548b81640efdf6af99a",
        "bytes": 336271
      },
      "chat_text_sha256": "61e5a9a485dc1535cc5cbe29ad8da8fd7db4ff0d768843a3c2628285855ca477",
      "golden_input_tokens": 235,
      "golden_image_tokens": 200,
      "golden_visual_tokens": 200,
      "input_tokens": 235,
      "image_tokens": 200,
      "visual_tokens": 200,
      "expected_decode_next_token_id": 152670
    },
    {
      "case_id": "extreme_wide_1024x96",
      "fixture_path": "tools/vlm_m1/fixtures/images/extreme_wide_1024x96.png",
      "fixture_image": {
        "sha256": "ff78fcdc673eb478f549b8a09e402df92b7808629fc0416b040852eb7390ac94",
        "bytes": 655
      },
      "golden_json": {
        "sha256": "16dd06cf8b35a63db94f93872d6180fb27b95f97d9bca548b81640efdf6af99a",
        "bytes": 336271
      },
      "chat_text_sha256": "61e5a9a485dc1535cc5cbe29ad8da8fd7db4ff0d768843a3c2628285855ca477",
      "golden_input_tokens": 131,
      "golden_image_tokens": 96,
      "golden_visual_tokens": 96,
      "input_tokens": 131,
      "image_tokens": 96,
      "visual_tokens": 96,
      "expected_decode_next_token_id": 152670
    },
    {
      "case_id": "ocr_chinese_512x256",
      "fixture_path": "tools/vlm_m1/fixtures/images/ocr_chinese_512x256.png",
      "fixture_image": {
        "sha256": "d1a3462a8bcd3b88a34bc4bd2cdbc574dbeaa15d40c62d57de3b1101f9a86f75",
        "bytes": 6976
      },
      "golden_json": {
        "sha256": "16dd06cf8b35a63db94f93872d6180fb27b95f97d9bca548b81640efdf6af99a",
        "bytes": 336271
      },
      "chat_text_sha256": "27306735ca53c2ee5a21890145c278cd0aad306f78080c91bfb76e11fd41aa5f",
      "golden_input_tokens": 157,
      "golden_image_tokens": 128,
      "golden_visual_tokens": 128,
      "input_tokens": 157,
      "image_tokens": 128,
      "visual_tokens": 128,
      "expected_decode_next_token_id": 152670
    },
    {
      "case_id": "blank_empty_320x192",
      "fixture_path": "tools/vlm_m1/fixtures/images/blank_empty_320x192.png",
      "fixture_image": {
        "sha256": "4299af5957882f6ebe16ca94ed5121fc8017c932d067ed9a1774ed08537696ab",
        "bytes": 670
      },
      "golden_json": {
        "sha256": "16dd06cf8b35a63db94f93872d6180fb27b95f97d9bca548b81640efdf6af99a",
        "bytes": 336271
      },
      "chat_text_sha256": "61e5a9a485dc1535cc5cbe29ad8da8fd7db4ff0d768843a3c2628285855ca477",
      "golden_input_tokens": 112,
      "golden_image_tokens": 77,
      "golden_visual_tokens": 77,
      "input_tokens": 95,
      "image_tokens": 60,
      "visual_tokens": 60,
      "expected_decode_next_token_id": 152670
    },
    {
      "case_id": "multi_5obj_480x480",
      "fixture_path": "tools/vlm_m1/fixtures/images/multi_5obj_480x480.png",
      "fixture_image": {
        "sha256": "4178b1726772e1d9821888cefa7e07afe96e8bbe214937917456a9b3c48233b6",
        "bytes": 3409
      },
      "golden_json": {
        "sha256": "16dd06cf8b35a63db94f93872d6180fb27b95f97d9bca548b81640efdf6af99a",
        "bytes": 336271
      },
      "chat_text_sha256": "61e5a9a485dc1535cc5cbe29ad8da8fd7db4ff0d768843a3c2628285855ca477",
      "golden_input_tokens": 260,
      "golden_image_tokens": 225,
      "golden_visual_tokens": 225,
      "input_tokens": 260,
      "image_tokens": 225,
      "visual_tokens": 225,
      "expected_decode_next_token_id": 152670
    },
    {
      "case_id": "no_match_unicorn_384x384",
      "fixture_path": "tools/vlm_m1/fixtures/images/no_match_unicorn_384x384.png",
      "fixture_image": {
        "sha256": "aa091740a2e70074bc9dfff7c793b76ed684b1b397723ca351b3c8e8e214e821",
        "bytes": 2154
      },
      "golden_json": {
        "sha256": "16dd06cf8b35a63db94f93872d6180fb27b95f97d9bca548b81640efdf6af99a",
        "bytes": 336271
      },
      "chat_text_sha256": "4f0652b896188acd08fd329ed5d469f2d8312cf95166d2bebd2fc5e8d3bff6df",
      "golden_input_tokens": 178,
      "golden_image_tokens": 144,
      "golden_visual_tokens": 144,
      "input_tokens": 178,
      "image_tokens": 144,
      "visual_tokens": 144,
      "expected_decode_next_token_id": 152670
    }
  ],
  "published_artifact": {
    "role": "published_2b_v3",
    "model_dir": "models/vlm/wevisone-vl-2b-onnx",
    "manifest": {
      "sha256": "671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188",
      "bytes": 19618
    },
    "source_model_family": "wevisone-vl",
    "source_model_revision": "tencent/WeVisOne-VL-2B@fcf8c8ca7fa481b514005ef591c8b72bed39618a",
    "source_weights_sha256": "5a843ab41b29946a712608a8f27e04149c5923d979d93973dac14ca4565f5f9e",
    "graph_contract_version": 3,
    "active_variant": "fp32",
    "runtime_variant": "fp16",
    "variant_verified": true,
    "variant_providers": [
      "cpu",
      "cuda"
    ],
    "variant_activation_dtype": "float16",
    "quantized": false,
    "decoder": {
      "sha256": "bfae902a1697816119d5b47e5d264bf8f9dc9be14399159687bfe08e7561fa26",
      "bytes": 540302
    },
    "decoder_data": {
      "sha256": "8f72a72ade75fee898d4c99305aff1aebcfe886277ca72befc709ce2f1935282",
      "bytes": 3443949568
    },
    "vision": {
      "sha256": "dbec54746728c7ccf14aa196dd1d62269e4608575708b9845e08e95b09393e66",
      "bytes": 932819
    },
    "vision_data": {
      "sha256": "8b669350cc59fa5176c6cd31ca4d4b1198f74a2d455ee6e5c06924db1492f778",
      "bytes": 813170688
    },
    "embed_tokens": {
      "sha256": "e92290a63bbbadeb9e6ea5607c3bbf76aa65cb3e940500d5a73e3501959d5bef",
      "bytes": 757
    },
    "embed_data": {
      "sha256": "b64d9874f795a1f69605cdaa270b3a5bfe6a1cfb305abfa9fb1fb5bbefcf9f64",
      "bytes": 625377280
    },
    "manifest_unchanged": true,
    "decoder_unchanged": true,
    "vision_unchanged": true,
    "embed_unchanged": true,
    "data_unchanged": true
  },
  "candidate_artifact": {
    "role": "candidate_2b_v4",
    "model_dir": "../_vlm_m47/2b-v4",
    "manifest": {
      "sha256": "1133cac0478182cc6d1d51f3b58f0a76a04030caa9a51f5f68a13d162ae10cd2",
      "bytes": 19185
    },
    "source_model_family": "wevisone-vl",
    "source_model_revision": "tencent/WeVisOne-VL-2B@fcf8c8ca7fa481b514005ef591c8b72bed39618a",
    "source_weights_sha256": "5a843ab41b29946a712608a8f27e04149c5923d979d93973dac14ca4565f5f9e",
    "graph_contract_version": 4,
    "active_variant": "fp16",
    "runtime_variant": "fp16",
    "variant_verified": true,
    "variant_providers": [
      "cpu",
      "cuda"
    ],
    "variant_activation_dtype": "float16",
    "quantized": false,
    "decoder": {
      "sha256": "80ab094c3373bbfa0e563f941d38219282443e111dd759c9dac614c529e5d21a",
      "bytes": 540786
    },
    "decoder_data": {
      "sha256": "8f72a72ade75fee898d4c99305aff1aebcfe886277ca72befc709ce2f1935282",
      "bytes": 3443949568
    },
    "vision": {
      "sha256": "dbec54746728c7ccf14aa196dd1d62269e4608575708b9845e08e95b09393e66",
      "bytes": 932819
    },
    "vision_data": {
      "sha256": "8b669350cc59fa5176c6cd31ca4d4b1198f74a2d455ee6e5c06924db1492f778",
      "bytes": 813170688
    },
    "embed_tokens": {
      "sha256": "e92290a63bbbadeb9e6ea5607c3bbf76aa65cb3e940500d5a73e3501959d5bef",
      "bytes": 757
    },
    "embed_data": {
      "sha256": "b64d9874f795a1f69605cdaa270b3a5bfe6a1cfb305abfa9fb1fb5bbefcf9f64",
      "bytes": 625377280
    },
    "manifest_unchanged": true,
    "decoder_unchanged": true,
    "vision_unchanged": true,
    "embed_unchanged": true,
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
    "published_artifact_modified": false,
    "transformation": "ScatterND(past, shared_indices, updates) -\u003e Concat(past, updates, axis=2); prune dead index-generation nodes; annotate past_len/present_len/mask_len"
  },
  "runtime_sources": {
    "tools/vlm_m53/multifixture/main.go": {
      "sha256": "e803956cb802ed4ace15942edda74ee4a9ff985085a8363abce358e79fddbd3b",
      "bytes": 84945
    },
    "vision/qwen3vl/qwen3vl.go": {
      "sha256": "2a12dc188c4e2bd39f17ec60c502e7dd67b2ce5099d14c467cb5ee0fba53b55a",
      "bytes": 12521
    },
    "vision/vlm/benchmark_prefill.go": {
      "sha256": "106e73f59761477a8b931766a441d5fbe682c4876d3667f2d3bd32ca6d8b0ddb",
      "bytes": 13848
    },
    "vision/vlm/benchmark_prefill_attrib.go": {
      "sha256": "5deb7be218f3705f5e671eda908483b3f66bd6defa1170be2654f2ee87fde812",
      "bytes": 15321
    },
    "vision/vlm/config.go": {
      "sha256": "db943d608a993d074f4105ca11f892775f785f04e30c8cc14203d6daa1aa1636",
      "bytes": 10338
    },
    "vision/vlm/engine.go": {
      "sha256": "7e76b5a01773a96987846042d8d984a781f380e764f514e5e979960fae1101b3",
      "bytes": 48146
    },
    "vision/vlm/imageproc/config.go": {
      "sha256": "5118ad92a0a551f402e26823b419f979b49ae06dbae8a821d78e1635874b3875",
      "bytes": 2294
    },
    "vision/vlm/imageproc/process.go": {
      "sha256": "4c616c0b6443f8b96d51360a4ba40d8888fbad84b3617cbc557ae55670fdef4d",
      "bytes": 6865
    },
    "vision/vlm/kv_cache.go": {
      "sha256": "1974cb986254a0833762e08113e321defbd8c1e7e8e3801ad93217d8ab986d3d",
      "bytes": 14525
    },
    "vision/vlm/manifest.go": {
      "sha256": "23707153623b54cc3d27aaa981b866ec44b71b1a1bb6356f92db4ab0be92405a",
      "bytes": 39340
    },
    "vision/vlm/mrope/mrope.go": {
      "sha256": "a93aef438cb16dfb2b906ae24f457d14dd4d8fca52fefeee491e26911b3cffa2",
      "bytes": 5777
    },
    "vision/vlm/prefill.go": {
      "sha256": "f07fb322ad04a3aa55757c5a2546c5c5e3b12d4c5f48f82b550cad064ef30613",
      "bytes": 5759
    },
    "vision/vlm/sessions.go": {
      "sha256": "fc5c0423f5411c8fea0a0c0828f42e1a7a9d8a7c20deeca088cdf518634f85df",
      "bytes": 42036
    }
  },
  "runs": [
    {
      "id": "square_1to1_1obj_v3_cuda_single_ecpu",
      "case_id": "square_1to1_1obj",
      "contract": "v3",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": false,
      "vision_source": "computed",
      "vision_injected": false,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "require_gpu",
        "provider": "cuda",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": true,
        "strict_ep": true,
        "vision_provider": "cuda",
        "embed_provider": "cpu",
        "decoder_provider": "cuda",
        "mask_provider": "cpu",
        "graph_contract_version": "3",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 179,
      "image_tokens": 144,
      "prefill_chunks": 1,
      "kv_storage_len": 179,
      "attention_mask_lengths": [
        179
      ],
      "prefill_ms": 59.964,
      "vision_finite": true,
      "vision_features": {
        "length": 294912,
        "sha256": "b3168dd15af41eb362a04e3442137676c85318737e39170a7bfb11a81eb2f1bc",
        "finite": true,
        "abs_max": 11.71875,
        "mean_abs": 0.26814364621471515
      },
      "vision_deepstack": [
        {
          "length": 294912,
          "sha256": "e91325ba33003b5c82a7d06bc481be83308fd3d555a9ff9d09e50815f1b57ac3",
          "finite": true,
          "abs_max": 14.4140625,
          "mean_abs": 0.40440916724279913
        },
        {
          "length": 294912,
          "sha256": "abb9c83793bc58ff6c685249e94b36ad63e27e5560cfd58f6972a28889513422",
          "finite": true,
          "abs_max": 9.5390625,
          "mean_abs": 0.3275014526215172
        },
        {
          "length": 294912,
          "sha256": "5f25e81842586472af08b42ee50df50b2039f8a0c5dc297d3cd5dbe153e00c02",
          "finite": true,
          "abs_max": 17.171875,
          "mean_abs": 0.32720293142220824
        }
      ],
      "embeddings": {
        "length": 366592,
        "sha256": "3c412cb1cbd237b3e1fdb0c4ff237dfa93d2ecb1e99e31c9082257a2081e2eb7",
        "finite": true,
        "abs_max": 11.71875,
        "mean_abs": 0.22032551402382178
      },
      "logits": {
        "length": 152680,
        "sha256": "66ec6894722d1fa0df93afc418cc4d0ee3f6d211c3be90721c7335ad1ef922f9",
        "finite": true,
        "abs_max": 23.71875,
        "mean_abs": 5.156974770977824
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.71875,
      "hidden": {
        "length": 2048,
        "sha256": "2f2c105013f3251f70e59124d0d989a6e74f1667c0b28497d0e83ddbaf095145",
        "finite": true,
        "abs_max": 345.75,
        "mean_abs": 82.21641063690186
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 179,
          "past_len": 0,
          "mask_len": 179,
          "embeddings": {
            "length": 366592,
            "sha256": "3c412cb1cbd237b3e1fdb0c4ff237dfa93d2ecb1e99e31c9082257a2081e2eb7",
            "finite": true,
            "abs_max": 11.71875,
            "mean_abs": 0.22032551402382178
          },
          "logits": {
            "length": 152680,
            "sha256": "66ec6894722d1fa0df93afc418cc4d0ee3f6d211c3be90721c7335ad1ef922f9",
            "finite": true,
            "abs_max": 23.71875,
            "mean_abs": 5.156974770977824
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.71875,
          "hidden": {
            "length": 2048,
            "sha256": "2f2c105013f3251f70e59124d0d989a6e74f1667c0b28497d0e83ddbaf095145",
            "finite": true,
            "abs_max": 345.75,
            "mean_abs": 82.21641063690186
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                179,
                128
              ],
              "length": 183296,
              "sha256": "daf69f877f7d4e0c72dfaa23a65585f90cc42401b95dc1c2ad8cc84926c2b323",
              "finite": true,
              "abs_max": 434,
              "mean_abs": 3.8346925686681304
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                179,
                128
              ],
              "length": 183296,
              "sha256": "83df8c1c456c78220a3ab4597f25dcfebb34bf8b753aa680725d5735ad24530f",
              "finite": true,
              "abs_max": 1.5126953125,
              "mean_abs": 0.07640451131916641
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                179,
                128
              ],
              "length": 183296,
              "sha256": "6006390e4bf4b7b97d79b71b03aa5f2f7618b7c19a22ca29129b2c3117635366",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.219302312922651
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                179,
                128
              ],
              "length": 183296,
              "sha256": "555465cf0ca99a98d70e6c37f408f91c40f2d08f5df01cf32c63e1d2c8bcfc63",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 0.9776061125783843
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                179,
                128
              ],
              "length": 183296,
              "sha256": "a53067533e5077a99e11f6e0cbe0573f8581d00867aa9ee96fd18f41ecd6264c",
              "finite": true,
              "abs_max": 43.28125,
              "mean_abs": 1.3767249027388067
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                179,
                128
              ],
              "length": 183296,
              "sha256": "bac335e1dccfc84fc22008ef785d4a76ff4c7a54563066d666ea578ba94dff68",
              "finite": true,
              "abs_max": 184,
              "mean_abs": 14.69085731015114
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            179,
            128
          ],
          "length": 183296,
          "sha256": "daf69f877f7d4e0c72dfaa23a65585f90cc42401b95dc1c2ad8cc84926c2b323",
          "finite": true,
          "abs_max": 434,
          "mean_abs": 3.8346925686681304
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            179,
            128
          ],
          "length": 183296,
          "sha256": "83df8c1c456c78220a3ab4597f25dcfebb34bf8b753aa680725d5735ad24530f",
          "finite": true,
          "abs_max": 1.5126953125,
          "mean_abs": 0.07640451131916641
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            179,
            128
          ],
          "length": 183296,
          "sha256": "6006390e4bf4b7b97d79b71b03aa5f2f7618b7c19a22ca29129b2c3117635366",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.219302312922651
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            179,
            128
          ],
          "length": 183296,
          "sha256": "555465cf0ca99a98d70e6c37f408f91c40f2d08f5df01cf32c63e1d2c8bcfc63",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 0.9776061125783843
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            179,
            128
          ],
          "length": 183296,
          "sha256": "a53067533e5077a99e11f6e0cbe0573f8581d00867aa9ee96fd18f41ecd6264c",
          "finite": true,
          "abs_max": 43.28125,
          "mean_abs": 1.3767249027388067
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            179,
            128
          ],
          "length": 183296,
          "sha256": "bac335e1dccfc84fc22008ef785d4a76ff4c7a54563066d666ea578ba94dff68",
          "finite": true,
          "abs_max": 184,
          "mean_abs": 14.69085731015114
        }
      ]
    },
    {
      "id": "seg_square_1obj_v3_cuda_single_ecpu",
      "case_id": "seg_square_1obj",
      "contract": "v3",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": false,
      "vision_source": "computed",
      "vision_injected": false,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "require_gpu",
        "provider": "cuda",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": true,
        "strict_ep": true,
        "vision_provider": "cuda",
        "embed_provider": "cpu",
        "decoder_provider": "cuda",
        "mask_provider": "cpu",
        "graph_contract_version": "3",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 184,
      "image_tokens": 144,
      "prefill_chunks": 1,
      "kv_storage_len": 184,
      "attention_mask_lengths": [
        184
      ],
      "prefill_ms": 87.379,
      "vision_finite": true,
      "vision_features": {
        "length": 294912,
        "sha256": "b3168dd15af41eb362a04e3442137676c85318737e39170a7bfb11a81eb2f1bc",
        "finite": true,
        "abs_max": 11.71875,
        "mean_abs": 0.26814364621471515
      },
      "vision_deepstack": [
        {
          "length": 294912,
          "sha256": "e91325ba33003b5c82a7d06bc481be83308fd3d555a9ff9d09e50815f1b57ac3",
          "finite": true,
          "abs_max": 14.4140625,
          "mean_abs": 0.40440916724279913
        },
        {
          "length": 294912,
          "sha256": "abb9c83793bc58ff6c685249e94b36ad63e27e5560cfd58f6972a28889513422",
          "finite": true,
          "abs_max": 9.5390625,
          "mean_abs": 0.3275014526215172
        },
        {
          "length": 294912,
          "sha256": "5f25e81842586472af08b42ee50df50b2039f8a0c5dc297d3cd5dbe153e00c02",
          "finite": true,
          "abs_max": 17.171875,
          "mean_abs": 0.32720293142220824
        }
      ],
      "embeddings": {
        "length": 376832,
        "sha256": "17de2617672bd797644ccb0f342e332da0cb67ef32fa6c8b8165f46aa20cf9a2",
        "finite": true,
        "abs_max": 11.71875,
        "mean_abs": 0.21503026612054268
      },
      "logits": {
        "length": 152680,
        "sha256": "1cc31549f590ecd3ccf4a90921372a0d4af3fb18846415e7b721e04a1e18055c",
        "finite": true,
        "abs_max": 23.203125,
        "mean_abs": 5.075733162681329
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.203125,
      "hidden": {
        "length": 2048,
        "sha256": "dfcbbe63b43211c458f502223225582549323eb573d54ca9fdc93f4003068a3f",
        "finite": true,
        "abs_max": 357.5,
        "mean_abs": 80.06438064575195
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 184,
          "past_len": 0,
          "mask_len": 184,
          "embeddings": {
            "length": 376832,
            "sha256": "17de2617672bd797644ccb0f342e332da0cb67ef32fa6c8b8165f46aa20cf9a2",
            "finite": true,
            "abs_max": 11.71875,
            "mean_abs": 0.21503026612054268
          },
          "logits": {
            "length": 152680,
            "sha256": "1cc31549f590ecd3ccf4a90921372a0d4af3fb18846415e7b721e04a1e18055c",
            "finite": true,
            "abs_max": 23.203125,
            "mean_abs": 5.075733162681329
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.203125,
          "hidden": {
            "length": 2048,
            "sha256": "dfcbbe63b43211c458f502223225582549323eb573d54ca9fdc93f4003068a3f",
            "finite": true,
            "abs_max": 357.5,
            "mean_abs": 80.06438064575195
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                184,
                128
              ],
              "length": 188416,
              "sha256": "1f156a315b6382c45c250f7b0a3e476a7bf8a53e2bbce384bfa0556d8fac905d",
              "finite": true,
              "abs_max": 434,
              "mean_abs": 3.808298249694496
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                184,
                128
              ],
              "length": 188416,
              "sha256": "32484ec5de587fb0982bf2ce74daf06340361baf44181ea35e6161eede6cfff7",
              "finite": true,
              "abs_max": 1.5126953125,
              "mean_abs": 0.07663930375976792
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                184,
                128
              ],
              "length": 188416,
              "sha256": "ea3ece87bd875d983b42f4ca6460e43d20ef4c9cbdd37c22e5446f60dd33a0f3",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2226142492268675
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                184,
                128
              ],
              "length": 188416,
              "sha256": "48dce05222b86101c99507607dc8b6bb1bb9317a85c3a11ffc920c367c752413",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 0.9716594393682064
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                184,
                128
              ],
              "length": 188416,
              "sha256": "f6b7909fda03093448e7590cd104549a2a57698ccc3a2a031e92521f9e12a093",
              "finite": true,
              "abs_max": 43.28125,
              "mean_abs": 1.3784942213004916
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                184,
                128
              ],
              "length": 188416,
              "sha256": "9baff30072e5914f6596b03f4151f82d9b48ddcd6f369f57960b4186a6c30100",
              "finite": true,
              "abs_max": 181.625,
              "mean_abs": 14.7249704198374
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            184,
            128
          ],
          "length": 188416,
          "sha256": "1f156a315b6382c45c250f7b0a3e476a7bf8a53e2bbce384bfa0556d8fac905d",
          "finite": true,
          "abs_max": 434,
          "mean_abs": 3.808298249694496
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            184,
            128
          ],
          "length": 188416,
          "sha256": "32484ec5de587fb0982bf2ce74daf06340361baf44181ea35e6161eede6cfff7",
          "finite": true,
          "abs_max": 1.5126953125,
          "mean_abs": 0.07663930375976792
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            184,
            128
          ],
          "length": 188416,
          "sha256": "ea3ece87bd875d983b42f4ca6460e43d20ef4c9cbdd37c22e5446f60dd33a0f3",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.2226142492268675
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            184,
            128
          ],
          "length": 188416,
          "sha256": "48dce05222b86101c99507607dc8b6bb1bb9317a85c3a11ffc920c367c752413",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 0.9716594393682064
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            184,
            128
          ],
          "length": 188416,
          "sha256": "f6b7909fda03093448e7590cd104549a2a57698ccc3a2a031e92521f9e12a093",
          "finite": true,
          "abs_max": 43.28125,
          "mean_abs": 1.3784942213004916
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            184,
            128
          ],
          "length": 188416,
          "sha256": "9baff30072e5914f6596b03f4151f82d9b48ddcd6f369f57960b4186a6c30100",
          "finite": true,
          "abs_max": 181.625,
          "mean_abs": 14.7249704198374
        }
      ]
    },
    {
      "id": "wide_2obj_640x320_v3_cuda_single_ecpu",
      "case_id": "wide_2obj_640x320",
      "contract": "v3",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": false,
      "vision_source": "computed",
      "vision_injected": false,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "require_gpu",
        "provider": "cuda",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": true,
        "strict_ep": true,
        "vision_provider": "cuda",
        "embed_provider": "cpu",
        "decoder_provider": "cuda",
        "mask_provider": "cpu",
        "graph_contract_version": "3",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 235,
      "image_tokens": 200,
      "prefill_chunks": 1,
      "kv_storage_len": 235,
      "attention_mask_lengths": [
        235
      ],
      "prefill_ms": 74.497,
      "vision_finite": true,
      "vision_features": {
        "length": 409600,
        "sha256": "eb3648745b7852c6bcbf7740794f5d2abb01cfe0e239a799f83c1ef75b5c5c88",
        "finite": true,
        "abs_max": 12.5625,
        "mean_abs": 0.29330689201990023
      },
      "vision_deepstack": [
        {
          "length": 409600,
          "sha256": "a27d234584b75b34e27c598b7d1174b6ea9f2f8d91c57d8b712c55a2b16c7d78",
          "finite": true,
          "abs_max": 17.015625,
          "mean_abs": 0.3926503052609041
        },
        {
          "length": 409600,
          "sha256": "7ca09370da1619e7691e581bc0125de6402457b19c93c977772de17f8ecf4544",
          "finite": true,
          "abs_max": 8.890625,
          "mean_abs": 0.3364104261898319
        },
        {
          "length": 409600,
          "sha256": "450a7cca4909e12b6c6953c2c21d192b0f7a23b54f4c91c8915b7072ace32a84",
          "finite": true,
          "abs_max": 17.578125,
          "mean_abs": 0.32906359511835037
        }
      ],
      "embeddings": {
        "length": 481280,
        "sha256": "dd953314cc2d00c402ea8cafbc3ef5947077cb21f9f97cd77c6181f2bd59e038",
        "finite": true,
        "abs_max": 12.5625,
        "mean_abs": 0.25313600152904325
      },
      "logits": {
        "length": 152680,
        "sha256": "e4806d5510981fe56ec1bd3995bb296e4ff53daa9bcedb2472efb71fd5c599e3",
        "finite": true,
        "abs_max": 23.671875,
        "mean_abs": 5.093646978878338
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.671875,
      "hidden": {
        "length": 2048,
        "sha256": "2bd517e97f70261bea97c6469c140da5a1b36bc7dd1681a1f7bbc8cebec495f2",
        "finite": true,
        "abs_max": 344.75,
        "mean_abs": 81.20151162147522
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 235,
          "past_len": 0,
          "mask_len": 235,
          "embeddings": {
            "length": 481280,
            "sha256": "dd953314cc2d00c402ea8cafbc3ef5947077cb21f9f97cd77c6181f2bd59e038",
            "finite": true,
            "abs_max": 12.5625,
            "mean_abs": 0.25313600152904325
          },
          "logits": {
            "length": 152680,
            "sha256": "e4806d5510981fe56ec1bd3995bb296e4ff53daa9bcedb2472efb71fd5c599e3",
            "finite": true,
            "abs_max": 23.671875,
            "mean_abs": 5.093646978878338
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.671875,
          "hidden": {
            "length": 2048,
            "sha256": "2bd517e97f70261bea97c6469c140da5a1b36bc7dd1681a1f7bbc8cebec495f2",
            "finite": true,
            "abs_max": 344.75,
            "mean_abs": 81.20151162147522
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "2da78b01efbdcacdeb4ddcbc306d5512f67425ff789436406d75a3dada5edfae",
              "finite": true,
              "abs_max": 439.5,
              "mean_abs": 3.872731809963799
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "2681ecf6c3887d6bcff464d309ea8a387b5ee8111c3ba14fa3a41d5a4f1e9fd6",
              "finite": true,
              "abs_max": 1.5126953125,
              "mean_abs": 0.07693624988921542
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "a9b28968bb81fce2daad3a007e481c10b6733e4adf4c103b2d6e4f6424adbbde",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2477558882342294
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "7714f5dc827a8fe54c255511b7710ec1859d0b4aa3c09fd4a46c5c82946eb6ae",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 0.9907649157608444
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "7ef9e48b8d94d2468d49e820c7d3e043014c5adb8338e22fd1af8f7d2bc2f1cf",
              "finite": true,
              "abs_max": 45.15625,
              "mean_abs": 1.382732323032031
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "3035250bf1691c5574daadbb7f7d8449cbc0869564d691d6ca109949df251208",
              "finite": true,
              "abs_max": 177.25,
              "mean_abs": 14.162048832152752
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "2da78b01efbdcacdeb4ddcbc306d5512f67425ff789436406d75a3dada5edfae",
          "finite": true,
          "abs_max": 439.5,
          "mean_abs": 3.872731809963799
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "2681ecf6c3887d6bcff464d309ea8a387b5ee8111c3ba14fa3a41d5a4f1e9fd6",
          "finite": true,
          "abs_max": 1.5126953125,
          "mean_abs": 0.07693624988921542
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "a9b28968bb81fce2daad3a007e481c10b6733e4adf4c103b2d6e4f6424adbbde",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.2477558882342294
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "7714f5dc827a8fe54c255511b7710ec1859d0b4aa3c09fd4a46c5c82946eb6ae",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 0.9907649157608444
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "7ef9e48b8d94d2468d49e820c7d3e043014c5adb8338e22fd1af8f7d2bc2f1cf",
          "finite": true,
          "abs_max": 45.15625,
          "mean_abs": 1.382732323032031
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "3035250bf1691c5574daadbb7f7d8449cbc0869564d691d6ca109949df251208",
          "finite": true,
          "abs_max": 177.25,
          "mean_abs": 14.162048832152752
        }
      ]
    },
    {
      "id": "tall_1obj_320x640_v3_cuda_single_ecpu",
      "case_id": "tall_1obj_320x640",
      "contract": "v3",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": false,
      "vision_source": "computed",
      "vision_injected": false,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "require_gpu",
        "provider": "cuda",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": true,
        "strict_ep": true,
        "vision_provider": "cuda",
        "embed_provider": "cpu",
        "decoder_provider": "cuda",
        "mask_provider": "cpu",
        "graph_contract_version": "3",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 235,
      "image_tokens": 200,
      "prefill_chunks": 1,
      "kv_storage_len": 235,
      "attention_mask_lengths": [
        235
      ],
      "prefill_ms": 76.134,
      "vision_finite": true,
      "vision_features": {
        "length": 409600,
        "sha256": "0dca2e59d9c7498bcdd7d76aac82a9cec30916d7f615f36563ae0a764e5521e9",
        "finite": true,
        "abs_max": 12.484375,
        "mean_abs": 0.29499507599932256
      },
      "vision_deepstack": [
        {
          "length": 409600,
          "sha256": "b5c48c616de7ce5ba8b37bca4b74f3117cd5f1da52eea028e35c3b422911ed8f",
          "finite": true,
          "abs_max": 16.03125,
          "mean_abs": 0.408926178967813
        },
        {
          "length": 409600,
          "sha256": "eb27c3bddfc37a13a1869e49727df44410a84f0e5473b140d7d15e1eff1aa938",
          "finite": true,
          "abs_max": 8.5078125,
          "mean_abs": 0.3139669696908095
        },
        {
          "length": 409600,
          "sha256": "dd024391c1feb053f61e0b9ec62ffbe955b7b956a51ea31af2bba75b64ca3fe0",
          "finite": true,
          "abs_max": 16.453125,
          "mean_abs": 0.3317047501160414
        }
      ],
      "embeddings": {
        "length": 481280,
        "sha256": "ee351dfdd9614b62081ed6bfef829b45fccea4846b30cf66a8bdebed4e6beafb",
        "finite": true,
        "abs_max": 12.484375,
        "mean_abs": 0.2545727538519559
      },
      "logits": {
        "length": 152680,
        "sha256": "5b8d193285d8dfcf6eb77fcdcdc117f7cc9ebfa8cdbdecb6f2bc86b1489069ce",
        "finite": true,
        "abs_max": 23.921875,
        "mean_abs": 5.113975595873565
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.921875,
      "hidden": {
        "length": 2048,
        "sha256": "4edf26906aad28738e0b14332b89a2ff0da99d804856f728f330f7c3fc28b2d3",
        "finite": true,
        "abs_max": 342.25,
        "mean_abs": 82.32037734985352
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 235,
          "past_len": 0,
          "mask_len": 235,
          "embeddings": {
            "length": 481280,
            "sha256": "ee351dfdd9614b62081ed6bfef829b45fccea4846b30cf66a8bdebed4e6beafb",
            "finite": true,
            "abs_max": 12.484375,
            "mean_abs": 0.2545727538519559
          },
          "logits": {
            "length": 152680,
            "sha256": "5b8d193285d8dfcf6eb77fcdcdc117f7cc9ebfa8cdbdecb6f2bc86b1489069ce",
            "finite": true,
            "abs_max": 23.921875,
            "mean_abs": 5.113975595873565
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.921875,
          "hidden": {
            "length": 2048,
            "sha256": "4edf26906aad28738e0b14332b89a2ff0da99d804856f728f330f7c3fc28b2d3",
            "finite": true,
            "abs_max": 342.25,
            "mean_abs": 82.32037734985352
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "153272c804c821c6e5a034213a3a759efc44ff61ae95b81df1b53f57f3380ed8",
              "finite": true,
              "abs_max": 432.25,
              "mean_abs": 3.843360217664381
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "8abfcfae21aeef2402475ff1946d4cf08410ee41f1eb027033963ed78857c45e",
              "finite": true,
              "abs_max": 1.5126953125,
              "mean_abs": 0.07607303311691639
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "79a2193386ff0d0598d5a0704f86f009c036398656d7c951fec7c998926e547d",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.21537304087542
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "0d367f5f7799b63df5618b5287ac8397c29881b0ed8877a0018bcda154e65a64",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 0.9514361526836899
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "e7bcb26edf4a209f897ece9f48aca0e5942df0008f560e3ff84713549b673363",
              "finite": true,
              "abs_max": 47.75,
              "mean_abs": 1.3824222945942584
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "e74f086671d184112d0ac265b18595ea2d26f3f496424958061ad3d0fe703193",
              "finite": true,
              "abs_max": 173.5,
              "mean_abs": 14.617477624086623
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "153272c804c821c6e5a034213a3a759efc44ff61ae95b81df1b53f57f3380ed8",
          "finite": true,
          "abs_max": 432.25,
          "mean_abs": 3.843360217664381
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "8abfcfae21aeef2402475ff1946d4cf08410ee41f1eb027033963ed78857c45e",
          "finite": true,
          "abs_max": 1.5126953125,
          "mean_abs": 0.07607303311691639
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "79a2193386ff0d0598d5a0704f86f009c036398656d7c951fec7c998926e547d",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.21537304087542
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "0d367f5f7799b63df5618b5287ac8397c29881b0ed8877a0018bcda154e65a64",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 0.9514361526836899
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "e7bcb26edf4a209f897ece9f48aca0e5942df0008f560e3ff84713549b673363",
          "finite": true,
          "abs_max": 47.75,
          "mean_abs": 1.3824222945942584
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "e74f086671d184112d0ac265b18595ea2d26f3f496424958061ad3d0fe703193",
          "finite": true,
          "abs_max": 173.5,
          "mean_abs": 14.617477624086623
        }
      ]
    },
    {
      "id": "extreme_wide_1024x96_v3_cuda_single_ecpu",
      "case_id": "extreme_wide_1024x96",
      "contract": "v3",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": false,
      "vision_source": "computed",
      "vision_injected": false,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "require_gpu",
        "provider": "cuda",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": true,
        "strict_ep": true,
        "vision_provider": "cuda",
        "embed_provider": "cpu",
        "decoder_provider": "cuda",
        "mask_provider": "cpu",
        "graph_contract_version": "3",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 131,
      "image_tokens": 96,
      "prefill_chunks": 1,
      "kv_storage_len": 131,
      "attention_mask_lengths": [
        131
      ],
      "prefill_ms": 54.808,
      "vision_finite": true,
      "vision_features": {
        "length": 196608,
        "sha256": "6834f47b01207f532fe6286d16ac012dc481215b86574b126d04a21b111d011e",
        "finite": true,
        "abs_max": 10.65625,
        "mean_abs": 0.25305825923593755
      },
      "vision_deepstack": [
        {
          "length": 196608,
          "sha256": "4a7f793d71a80aa1dba3e876e77a200be62550c1d18deca7fe1e8969a978c56e",
          "finite": true,
          "abs_max": 14.109375,
          "mean_abs": 0.3426294748833243
        },
        {
          "length": 196608,
          "sha256": "8cef23348cbf55bb2a49ff8a57fe37e57868d762f37a9fbe6f839ccadf08a5c4",
          "finite": true,
          "abs_max": 7.08203125,
          "mean_abs": 0.33432008091858734
        },
        {
          "length": 196608,
          "sha256": "54f7e80d4b17ef787345c296178b8d46eb20f5862267fc8e2b7dad62a16a56b1",
          "finite": true,
          "abs_max": 10.5859375,
          "mean_abs": 0.2997623438953572
        }
      ],
      "embeddings": {
        "length": 268288,
        "sha256": "daecfdad70f07b73092de4eb5981453a532d1795b876212cb0adcaf1d8bbaf04",
        "finite": true,
        "abs_max": 10.65625,
        "mean_abs": 0.1917494262747719
      },
      "logits": {
        "length": 152680,
        "sha256": "0fc38efcd60e82c0ca8e8ad5db9bd05625eed2a6602869aa5d17c6a61d022aad",
        "finite": true,
        "abs_max": 23.390625,
        "mean_abs": 5.280646835460787
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.390625,
      "hidden": {
        "length": 2048,
        "sha256": "43334b3402a3e5911caa01131a9d3b9458302051f2b3d37dd6436a8de13074e6",
        "finite": true,
        "abs_max": 343.25,
        "mean_abs": 81.97896242141724
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 131,
          "past_len": 0,
          "mask_len": 131,
          "embeddings": {
            "length": 268288,
            "sha256": "daecfdad70f07b73092de4eb5981453a532d1795b876212cb0adcaf1d8bbaf04",
            "finite": true,
            "abs_max": 10.65625,
            "mean_abs": 0.1917494262747719
          },
          "logits": {
            "length": 152680,
            "sha256": "0fc38efcd60e82c0ca8e8ad5db9bd05625eed2a6602869aa5d17c6a61d022aad",
            "finite": true,
            "abs_max": 23.390625,
            "mean_abs": 5.280646835460787
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.390625,
          "hidden": {
            "length": 2048,
            "sha256": "43334b3402a3e5911caa01131a9d3b9458302051f2b3d37dd6436a8de13074e6",
            "finite": true,
            "abs_max": 343.25,
            "mean_abs": 81.97896242141724
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                131,
                128
              ],
              "length": 134144,
              "sha256": "37d677078760baabec4c3d9cba46ed3c6a480ab3ad30c45066e495eca2bb936e",
              "finite": true,
              "abs_max": 449.75,
              "mean_abs": 3.8093866337026747
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                131,
                128
              ],
              "length": 134144,
              "sha256": "ccf810f1d9145f8067d7020707fb770730945f766bf58edda0f72b37d2b286d0",
              "finite": true,
              "abs_max": 1.5126953125,
              "mean_abs": 0.07727761007934268
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                131,
                128
              ],
              "length": 134144,
              "sha256": "e841eae1c3a351011cab150b07087e3ebee0b261540c494332c32bdd1693c956",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2282642355092752
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                131,
                128
              ],
              "length": 134144,
              "sha256": "11e7f716810217e74b1f48b8154c7dd1d70f2cb4ce2700d352991a077d907310",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 0.9990081503638066
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                131,
                128
              ],
              "length": 134144,
              "sha256": "fb00f1b471d4265b3a170650ca284e3ce3289ece0131d585cd75a1dffaf43894",
              "finite": true,
              "abs_max": 44.96875,
              "mean_abs": 1.3518866059265475
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                131,
                128
              ],
              "length": 134144,
              "sha256": "2dc3c849467490b87905417bd4b2e052324019f6f2b4a82950f47cf3e4306450",
              "finite": true,
              "abs_max": 174.25,
              "mean_abs": 15.166907741946794
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            131,
            128
          ],
          "length": 134144,
          "sha256": "37d677078760baabec4c3d9cba46ed3c6a480ab3ad30c45066e495eca2bb936e",
          "finite": true,
          "abs_max": 449.75,
          "mean_abs": 3.8093866337026747
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            131,
            128
          ],
          "length": 134144,
          "sha256": "ccf810f1d9145f8067d7020707fb770730945f766bf58edda0f72b37d2b286d0",
          "finite": true,
          "abs_max": 1.5126953125,
          "mean_abs": 0.07727761007934268
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            131,
            128
          ],
          "length": 134144,
          "sha256": "e841eae1c3a351011cab150b07087e3ebee0b261540c494332c32bdd1693c956",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.2282642355092752
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            131,
            128
          ],
          "length": 134144,
          "sha256": "11e7f716810217e74b1f48b8154c7dd1d70f2cb4ce2700d352991a077d907310",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 0.9990081503638066
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            131,
            128
          ],
          "length": 134144,
          "sha256": "fb00f1b471d4265b3a170650ca284e3ce3289ece0131d585cd75a1dffaf43894",
          "finite": true,
          "abs_max": 44.96875,
          "mean_abs": 1.3518866059265475
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            131,
            128
          ],
          "length": 134144,
          "sha256": "2dc3c849467490b87905417bd4b2e052324019f6f2b4a82950f47cf3e4306450",
          "finite": true,
          "abs_max": 174.25,
          "mean_abs": 15.166907741946794
        }
      ]
    },
    {
      "id": "ocr_chinese_512x256_v3_cuda_single_ecpu",
      "case_id": "ocr_chinese_512x256",
      "contract": "v3",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": false,
      "vision_source": "computed",
      "vision_injected": false,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "require_gpu",
        "provider": "cuda",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": true,
        "strict_ep": true,
        "vision_provider": "cuda",
        "embed_provider": "cpu",
        "decoder_provider": "cuda",
        "mask_provider": "cpu",
        "graph_contract_version": "3",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 157,
      "image_tokens": 128,
      "prefill_chunks": 1,
      "kv_storage_len": 157,
      "attention_mask_lengths": [
        157
      ],
      "prefill_ms": 56.803,
      "vision_finite": true,
      "vision_features": {
        "length": 262144,
        "sha256": "1b1b6cfad22c43ab0d3488780c04754590140fd963c51dd0317d75a5691df4e3",
        "finite": true,
        "abs_max": 9.4140625,
        "mean_abs": 0.30530647789669274
      },
      "vision_deepstack": [
        {
          "length": 262144,
          "sha256": "f9c59d0aaf4b25d05b8109b6fc6d2dd8c0037245d2964e6c6fb875918fda1ada",
          "finite": true,
          "abs_max": 14.25,
          "mean_abs": 0.358685210683916
        },
        {
          "length": 262144,
          "sha256": "df13c0ec35a66339980fff88b7c9a7ae7c3163105058524da8c4c6becc3a6f09",
          "finite": true,
          "abs_max": 7.40234375,
          "mean_abs": 0.31044720150066496
        },
        {
          "length": 262144,
          "sha256": "31bd64ae10a1cf37ceb21894027888d7931e41b7d3a94dc1d89ce323385a33a5",
          "finite": true,
          "abs_max": 12.2734375,
          "mean_abs": 0.2832073035681333
        }
      ],
      "embeddings": {
        "length": 321536,
        "sha256": "eaea91213f0516533c30ec228692a4685b9ade0fccebc55b0de3c75a8479a54c",
        "finite": true,
        "abs_max": 9.4140625,
        "mean_abs": 0.25316364981532896
      },
      "logits": {
        "length": 152680,
        "sha256": "5b835279e0f7ad0c51445b7ec413502e76668ffdb91c984640b787466b15c767",
        "finite": true,
        "abs_max": 22.140625,
        "mean_abs": 5.578964203959958
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 22.140625,
      "hidden": {
        "length": 2048,
        "sha256": "5ae734997f3273c8e4a4069caa06d52e7021c933930f7187c636cc7aa468fbda",
        "finite": true,
        "abs_max": 293,
        "mean_abs": 79.94662523269653
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 157,
          "past_len": 0,
          "mask_len": 157,
          "embeddings": {
            "length": 321536,
            "sha256": "eaea91213f0516533c30ec228692a4685b9ade0fccebc55b0de3c75a8479a54c",
            "finite": true,
            "abs_max": 9.4140625,
            "mean_abs": 0.25316364981532896
          },
          "logits": {
            "length": 152680,
            "sha256": "5b835279e0f7ad0c51445b7ec413502e76668ffdb91c984640b787466b15c767",
            "finite": true,
            "abs_max": 22.140625,
            "mean_abs": 5.578964203959958
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 22.140625,
          "hidden": {
            "length": 2048,
            "sha256": "5ae734997f3273c8e4a4069caa06d52e7021c933930f7187c636cc7aa468fbda",
            "finite": true,
            "abs_max": 293,
            "mean_abs": 79.94662523269653
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                157,
                128
              ],
              "length": 160768,
              "sha256": "c313fbdc6f8b720be2282d4d4a298826f50eb88ffae1b0d0331308b41d84b9f7",
              "finite": true,
              "abs_max": 445.5,
              "mean_abs": 3.8631735207890396
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                157,
                128
              ],
              "length": 160768,
              "sha256": "30597331d03a78c67e57976254bc570cf4145c727a53819434f5b08ca25f006e",
              "finite": true,
              "abs_max": 1.5126953125,
              "mean_abs": 0.07989813655742391
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                157,
                128
              ],
              "length": 160768,
              "sha256": "59b8c48c7560b83e12dde2fc282023b00fcc4b9a123d81a4f6630653f07f7c3f",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.239112974235352
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                157,
                128
              ],
              "length": 160768,
              "sha256": "67b254c4cd90c8d3d2b36b403c9a8e12f5fc06d79931293d3602557896e1d605",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.0405631963546227
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                157,
                128
              ],
              "length": 160768,
              "sha256": "372e77a283304421a478842cc6a0d98f7e9696a417097872c9264f2b388689a2",
              "finite": true,
              "abs_max": 41.59375,
              "mean_abs": 1.3645126291485443
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                157,
                128
              ],
              "length": 160768,
              "sha256": "9a85263f2fe1cd23b530512968fc7d0f1388768c59a123ee7fc7accd1ae9f198",
              "finite": true,
              "abs_max": 164.875,
              "mean_abs": 14.274415713146174
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            157,
            128
          ],
          "length": 160768,
          "sha256": "c313fbdc6f8b720be2282d4d4a298826f50eb88ffae1b0d0331308b41d84b9f7",
          "finite": true,
          "abs_max": 445.5,
          "mean_abs": 3.8631735207890396
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            157,
            128
          ],
          "length": 160768,
          "sha256": "30597331d03a78c67e57976254bc570cf4145c727a53819434f5b08ca25f006e",
          "finite": true,
          "abs_max": 1.5126953125,
          "mean_abs": 0.07989813655742391
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            157,
            128
          ],
          "length": 160768,
          "sha256": "59b8c48c7560b83e12dde2fc282023b00fcc4b9a123d81a4f6630653f07f7c3f",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.239112974235352
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            157,
            128
          ],
          "length": 160768,
          "sha256": "67b254c4cd90c8d3d2b36b403c9a8e12f5fc06d79931293d3602557896e1d605",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 1.0405631963546227
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            157,
            128
          ],
          "length": 160768,
          "sha256": "372e77a283304421a478842cc6a0d98f7e9696a417097872c9264f2b388689a2",
          "finite": true,
          "abs_max": 41.59375,
          "mean_abs": 1.3645126291485443
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            157,
            128
          ],
          "length": 160768,
          "sha256": "9a85263f2fe1cd23b530512968fc7d0f1388768c59a123ee7fc7accd1ae9f198",
          "finite": true,
          "abs_max": 164.875,
          "mean_abs": 14.274415713146174
        }
      ]
    },
    {
      "id": "blank_empty_320x192_v3_cuda_single_ecpu",
      "case_id": "blank_empty_320x192",
      "contract": "v3",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": false,
      "vision_source": "computed",
      "vision_injected": false,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "require_gpu",
        "provider": "cuda",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": true,
        "strict_ep": true,
        "vision_provider": "cuda",
        "embed_provider": "cpu",
        "decoder_provider": "cuda",
        "mask_provider": "cpu",
        "graph_contract_version": "3",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 95,
      "image_tokens": 60,
      "prefill_chunks": 1,
      "kv_storage_len": 95,
      "attention_mask_lengths": [
        95
      ],
      "prefill_ms": 43.16,
      "vision_finite": true,
      "vision_features": {
        "length": 122880,
        "sha256": "05793693c9d56812bb27d1df35d9afb8eae5926a58190cd9e07e299e6080a4ff",
        "finite": true,
        "abs_max": 9.9375,
        "mean_abs": 0.23335737565018158
      },
      "vision_deepstack": [
        {
          "length": 122880,
          "sha256": "21f842b9e369aa58d7e58aca28b7448f87289bd28e92c5d71e462d9522c9e517",
          "finite": true,
          "abs_max": 11.3203125,
          "mean_abs": 0.36617916915323195
        },
        {
          "length": 122880,
          "sha256": "c00f01a879289650ad133c983011febf55a20dd17a79fa1ef5e5442aa693102e",
          "finite": true,
          "abs_max": 5.18359375,
          "mean_abs": 0.36300245130162995
        },
        {
          "length": 122880,
          "sha256": "c8e67af4093545b1aae8fa6499c11137b28be8722400ad42dd69a23b3e41f8d8",
          "finite": true,
          "abs_max": 13.9765625,
          "mean_abs": 0.36032258986282006
        }
      ],
      "embeddings": {
        "length": 194560,
        "sha256": "24fd4464f47a800491d5fb870057b4d13cd55943406733032ba85a6a42f0fcf8",
        "finite": true,
        "abs_max": 9.9375,
        "mean_abs": 0.15607394204585273
      },
      "logits": {
        "length": 152680,
        "sha256": "04dc1b4cb847f362152e7cbfd4a3a4171851f635d2fa0ae4e387cadef09f2bf7",
        "finite": true,
        "abs_max": 23.40625,
        "mean_abs": 5.288996448297759
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.40625,
      "hidden": {
        "length": 2048,
        "sha256": "172f23dcbb1d40d46c928543d033881963cebec6475e4583e7b504680f13e068",
        "finite": true,
        "abs_max": 324.25,
        "mean_abs": 81.5765495300293
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 95,
          "past_len": 0,
          "mask_len": 95,
          "embeddings": {
            "length": 194560,
            "sha256": "24fd4464f47a800491d5fb870057b4d13cd55943406733032ba85a6a42f0fcf8",
            "finite": true,
            "abs_max": 9.9375,
            "mean_abs": 0.15607394204585273
          },
          "logits": {
            "length": 152680,
            "sha256": "04dc1b4cb847f362152e7cbfd4a3a4171851f635d2fa0ae4e387cadef09f2bf7",
            "finite": true,
            "abs_max": 23.40625,
            "mean_abs": 5.288996448297759
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.40625,
          "hidden": {
            "length": 2048,
            "sha256": "172f23dcbb1d40d46c928543d033881963cebec6475e4583e7b504680f13e068",
            "finite": true,
            "abs_max": 324.25,
            "mean_abs": 81.5765495300293
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                95,
                128
              ],
              "length": 97280,
              "sha256": "dd855db2af86148bf069f32647099db3a52cc0abc9e045dcf146d67e0548a23b",
              "finite": true,
              "abs_max": 438.5,
              "mean_abs": 3.6745991814979595
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                95,
                128
              ],
              "length": 97280,
              "sha256": "e19cbacf8c3fd982e35c5ee402fac53c7553ac98218b290c9fcdcdeec53cdaa3",
              "finite": true,
              "abs_max": 1.5126953125,
              "mean_abs": 0.07908572362870664
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                95,
                128
              ],
              "length": 97280,
              "sha256": "3a939d9dba307748ad212f78cd684c050c815f820d521a323cc9e3f2bf8142db",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2271171338010678
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                95,
                128
              ],
              "length": 97280,
              "sha256": "f597c2342b7c163ea690c0c72637f0aefec7d8f33b75fbd129a74570961c3587",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.0197421704780458
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                95,
                128
              ],
              "length": 97280,
              "sha256": "266aaec9afbef65c82597acf3ba15542e5d5227eda6fd2f557d69d95bbb21e42",
              "finite": true,
              "abs_max": 40.78125,
              "mean_abs": 1.3361991434609273
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                95,
                128
              ],
              "length": 97280,
              "sha256": "75e4f5c5e0f378e5a10c0d1c2f4f426913ef507d72d3d875e7d8c403bb55418c",
              "finite": true,
              "abs_max": 183.25,
              "mean_abs": 15.116236248260707
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            95,
            128
          ],
          "length": 97280,
          "sha256": "dd855db2af86148bf069f32647099db3a52cc0abc9e045dcf146d67e0548a23b",
          "finite": true,
          "abs_max": 438.5,
          "mean_abs": 3.6745991814979595
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            95,
            128
          ],
          "length": 97280,
          "sha256": "e19cbacf8c3fd982e35c5ee402fac53c7553ac98218b290c9fcdcdeec53cdaa3",
          "finite": true,
          "abs_max": 1.5126953125,
          "mean_abs": 0.07908572362870664
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            95,
            128
          ],
          "length": 97280,
          "sha256": "3a939d9dba307748ad212f78cd684c050c815f820d521a323cc9e3f2bf8142db",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.2271171338010678
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            95,
            128
          ],
          "length": 97280,
          "sha256": "f597c2342b7c163ea690c0c72637f0aefec7d8f33b75fbd129a74570961c3587",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 1.0197421704780458
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            95,
            128
          ],
          "length": 97280,
          "sha256": "266aaec9afbef65c82597acf3ba15542e5d5227eda6fd2f557d69d95bbb21e42",
          "finite": true,
          "abs_max": 40.78125,
          "mean_abs": 1.3361991434609273
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            95,
            128
          ],
          "length": 97280,
          "sha256": "75e4f5c5e0f378e5a10c0d1c2f4f426913ef507d72d3d875e7d8c403bb55418c",
          "finite": true,
          "abs_max": 183.25,
          "mean_abs": 15.116236248260707
        }
      ]
    },
    {
      "id": "multi_5obj_480x480_v3_cuda_single_ecpu",
      "case_id": "multi_5obj_480x480",
      "contract": "v3",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": false,
      "vision_source": "computed",
      "vision_injected": false,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "require_gpu",
        "provider": "cuda",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": true,
        "strict_ep": true,
        "vision_provider": "cuda",
        "embed_provider": "cpu",
        "decoder_provider": "cuda",
        "mask_provider": "cpu",
        "graph_contract_version": "3",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 260,
      "image_tokens": 225,
      "prefill_chunks": 1,
      "kv_storage_len": 260,
      "attention_mask_lengths": [
        260
      ],
      "prefill_ms": 91.868,
      "vision_finite": true,
      "vision_features": {
        "length": 460800,
        "sha256": "59e8e4f390bff25fe8be4e94ea086a9923d79c19e9fef4b8b40be89bad49dade",
        "finite": true,
        "abs_max": 13.734375,
        "mean_abs": 0.3066906431925276
      },
      "vision_deepstack": [
        {
          "length": 460800,
          "sha256": "fb72c398c934d0143cbb452a5cf9c1df72c971687ccba05fe9d82b0b0f814531",
          "finite": true,
          "abs_max": 16.921875,
          "mean_abs": 0.40947219054162914
        },
        {
          "length": 460800,
          "sha256": "465330e23a0f6aac0e7f16cd767b15faa6d99e521e412be3d7677388965932a3",
          "finite": true,
          "abs_max": 8.2734375,
          "mean_abs": 0.34627151348317664
        },
        {
          "length": 460800,
          "sha256": "fc4f6391bda976db4030d65db1ec969e4eb7a0b585db864014ce53ea85b26960",
          "finite": true,
          "abs_max": 15.0390625,
          "mean_abs": 0.31305673855162847
        }
      ],
      "embeddings": {
        "length": 532480,
        "sha256": "a3014c99110df5a49bb932fcb45dafc0531f490a45f43c68e3668445b484aa18",
        "finite": true,
        "abs_max": 13.734375,
        "mean_abs": 0.26858067951409165
      },
      "logits": {
        "length": 152680,
        "sha256": "110c48e58ab2b7c6946f0d1055f43a41b8c4b88743089ed66d49b7c568d09e95",
        "finite": true,
        "abs_max": 23.71875,
        "mean_abs": 5.147915146074153
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.71875,
      "hidden": {
        "length": 2048,
        "sha256": "bd739b421eaaaff28464bcb436912e07377b18d468b6e78b614f0eebe4da0f1b",
        "finite": true,
        "abs_max": 352.5,
        "mean_abs": 82.24273109436035
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 260,
          "past_len": 0,
          "mask_len": 260,
          "embeddings": {
            "length": 532480,
            "sha256": "a3014c99110df5a49bb932fcb45dafc0531f490a45f43c68e3668445b484aa18",
            "finite": true,
            "abs_max": 13.734375,
            "mean_abs": 0.26858067951409165
          },
          "logits": {
            "length": 152680,
            "sha256": "110c48e58ab2b7c6946f0d1055f43a41b8c4b88743089ed66d49b7c568d09e95",
            "finite": true,
            "abs_max": 23.71875,
            "mean_abs": 5.147915146074153
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.71875,
          "hidden": {
            "length": 2048,
            "sha256": "bd739b421eaaaff28464bcb436912e07377b18d468b6e78b614f0eebe4da0f1b",
            "finite": true,
            "abs_max": 352.5,
            "mean_abs": 82.24273109436035
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                260,
                128
              ],
              "length": 266240,
              "sha256": "b7f377484820fdbe2f54d91802a66ced2e449247856a179d812ab13289643003",
              "finite": true,
              "abs_max": 437.75,
              "mean_abs": 3.898064845493466
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                260,
                128
              ],
              "length": 266240,
              "sha256": "c347eefd3b1989bf0e5f1310b699159166be34e462133de6b58510816177fefa",
              "finite": true,
              "abs_max": 1.5126953125,
              "mean_abs": 0.07694302578568638
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                260,
                128
              ],
              "length": 266240,
              "sha256": "ff387481970486586e9fe6480d51357725c766ae5ee6b406eec75e9e11bbdbe0",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2527275565633318
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                260,
                128
              ],
              "length": 266240,
              "sha256": "d244788ca7cc003404e4a8e1f4c5bfcf893eeb6bb032b29cc247ddee2a4311da",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.0134434469742701
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                260,
                128
              ],
              "length": 266240,
              "sha256": "5b8957c081b09a3fe104c79d6899de259720fb7dd99fda992867c6fde38a4d44",
              "finite": true,
              "abs_max": 45.53125,
              "mean_abs": 1.3917027796358945
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                260,
                128
              ],
              "length": 266240,
              "sha256": "7763c5becd8893c8b2c5d9ad6d5ba384d268e32032fcdc9f68a0a82836b61385",
              "finite": true,
              "abs_max": 173.75,
              "mean_abs": 14.18273450213668
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            260,
            128
          ],
          "length": 266240,
          "sha256": "b7f377484820fdbe2f54d91802a66ced2e449247856a179d812ab13289643003",
          "finite": true,
          "abs_max": 437.75,
          "mean_abs": 3.898064845493466
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            260,
            128
          ],
          "length": 266240,
          "sha256": "c347eefd3b1989bf0e5f1310b699159166be34e462133de6b58510816177fefa",
          "finite": true,
          "abs_max": 1.5126953125,
          "mean_abs": 0.07694302578568638
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            260,
            128
          ],
          "length": 266240,
          "sha256": "ff387481970486586e9fe6480d51357725c766ae5ee6b406eec75e9e11bbdbe0",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.2527275565633318
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            260,
            128
          ],
          "length": 266240,
          "sha256": "d244788ca7cc003404e4a8e1f4c5bfcf893eeb6bb032b29cc247ddee2a4311da",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 1.0134434469742701
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            260,
            128
          ],
          "length": 266240,
          "sha256": "5b8957c081b09a3fe104c79d6899de259720fb7dd99fda992867c6fde38a4d44",
          "finite": true,
          "abs_max": 45.53125,
          "mean_abs": 1.3917027796358945
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            260,
            128
          ],
          "length": 266240,
          "sha256": "7763c5becd8893c8b2c5d9ad6d5ba384d268e32032fcdc9f68a0a82836b61385",
          "finite": true,
          "abs_max": 173.75,
          "mean_abs": 14.18273450213668
        }
      ]
    },
    {
      "id": "no_match_unicorn_384x384_v3_cuda_single_ecpu",
      "case_id": "no_match_unicorn_384x384",
      "contract": "v3",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": false,
      "vision_source": "computed",
      "vision_injected": false,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "require_gpu",
        "provider": "cuda",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": true,
        "strict_ep": true,
        "vision_provider": "cuda",
        "embed_provider": "cpu",
        "decoder_provider": "cuda",
        "mask_provider": "cpu",
        "graph_contract_version": "3",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 178,
      "image_tokens": 144,
      "prefill_chunks": 1,
      "kv_storage_len": 178,
      "attention_mask_lengths": [
        178
      ],
      "prefill_ms": 55.355,
      "vision_finite": true,
      "vision_features": {
        "length": 294912,
        "sha256": "99ba8bc4e41bee5603b8f4d6bf2946292b259fff2334c7a94041ab6ebecf92c2",
        "finite": true,
        "abs_max": 13.7578125,
        "mean_abs": 0.28689425993979967
      },
      "vision_deepstack": [
        {
          "length": 294912,
          "sha256": "200f8786c07bec0c7e8d4627b20773e896791f90c87aab07040d8347e446002b",
          "finite": true,
          "abs_max": 14.2890625,
          "mean_abs": 0.4005112004364896
        },
        {
          "length": 294912,
          "sha256": "3614d565016e0113bbd8ed5c50b8a55169e7b2a93a07d273d9a86f6179e444b2",
          "finite": true,
          "abs_max": 8.890625,
          "mean_abs": 0.311771637604276
        },
        {
          "length": 294912,
          "sha256": "c99802ed33b1f91c8c4897af306b61d9832cb44ca7f4151b2eaf32dbf3f8cba4",
          "finite": true,
          "abs_max": 15.1171875,
          "mean_abs": 0.32651124406705395
        }
      ],
      "embeddings": {
        "length": 364544,
        "sha256": "ce3dd211f4f05bf4cbe67ebed9ac8bdb0480a8db219e37f615dc50ee9ff8221c",
        "finite": true,
        "abs_max": 13.7578125,
        "mean_abs": 0.2365949834604405
      },
      "logits": {
        "length": 152680,
        "sha256": "271d900f537bcf13078066efa87f96fb0592e1a07858feb7c2d53f35ea167c5c",
        "finite": true,
        "abs_max": 23.78125,
        "mean_abs": 5.23522964207905
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.78125,
      "hidden": {
        "length": 2048,
        "sha256": "4cb90ae5fd4f8305c72bd2c5d92cd8d78b03ca10b27e23fad39b0a49f18f2802",
        "finite": true,
        "abs_max": 329.25,
        "mean_abs": 82.1782693862915
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 178,
          "past_len": 0,
          "mask_len": 178,
          "embeddings": {
            "length": 364544,
            "sha256": "ce3dd211f4f05bf4cbe67ebed9ac8bdb0480a8db219e37f615dc50ee9ff8221c",
            "finite": true,
            "abs_max": 13.7578125,
            "mean_abs": 0.2365949834604405
          },
          "logits": {
            "length": 152680,
            "sha256": "271d900f537bcf13078066efa87f96fb0592e1a07858feb7c2d53f35ea167c5c",
            "finite": true,
            "abs_max": 23.78125,
            "mean_abs": 5.23522964207905
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.78125,
          "hidden": {
            "length": 2048,
            "sha256": "4cb90ae5fd4f8305c72bd2c5d92cd8d78b03ca10b27e23fad39b0a49f18f2802",
            "finite": true,
            "abs_max": 329.25,
            "mean_abs": 82.1782693862915
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                178,
                128
              ],
              "length": 182272,
              "sha256": "62748a458ffd2259e3db273c6187c284084bb6c1588228c102a473f2604df23a",
              "finite": true,
              "abs_max": 437,
              "mean_abs": 3.8183408043667115
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                178,
                128
              ],
              "length": 182272,
              "sha256": "7f28590426159b0485a82014f1af7866745f94173c0c53a1f292c07555e0190c",
              "finite": true,
              "abs_max": 1.5126953125,
              "mean_abs": 0.07674598944958122
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                178,
                128
              ],
              "length": 182272,
              "sha256": "917ba68bc9a1f5c4fd814fc52171bd9ac76341625207f7fad93d3c804e67a31f",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2303246368756753
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                178,
                128
              ],
              "length": 182272,
              "sha256": "12ff5ce1233642a75b285110582821a31bf7edbf18a31974756a16951c2e41f2",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 0.9806478419504652
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                178,
                128
              ],
              "length": 182272,
              "sha256": "a47476c174e02b4d0be597f9a925b0e0f5375ac73f1f3fd39d58e4e0f56a9b11",
              "finite": true,
              "abs_max": 44.875,
              "mean_abs": 1.374572995264316
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                178,
                128
              ],
              "length": 182272,
              "sha256": "eaa5bcbe9f74e4a669bec11dd29dcebb612f7c440803b2508c21483a0234e49a",
              "finite": true,
              "abs_max": 178.5,
              "mean_abs": 13.964407490193583
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            178,
            128
          ],
          "length": 182272,
          "sha256": "62748a458ffd2259e3db273c6187c284084bb6c1588228c102a473f2604df23a",
          "finite": true,
          "abs_max": 437,
          "mean_abs": 3.8183408043667115
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            178,
            128
          ],
          "length": 182272,
          "sha256": "7f28590426159b0485a82014f1af7866745f94173c0c53a1f292c07555e0190c",
          "finite": true,
          "abs_max": 1.5126953125,
          "mean_abs": 0.07674598944958122
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            178,
            128
          ],
          "length": 182272,
          "sha256": "917ba68bc9a1f5c4fd814fc52171bd9ac76341625207f7fad93d3c804e67a31f",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.2303246368756753
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            178,
            128
          ],
          "length": 182272,
          "sha256": "12ff5ce1233642a75b285110582821a31bf7edbf18a31974756a16951c2e41f2",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 0.9806478419504652
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            178,
            128
          ],
          "length": 182272,
          "sha256": "a47476c174e02b4d0be597f9a925b0e0f5375ac73f1f3fd39d58e4e0f56a9b11",
          "finite": true,
          "abs_max": 44.875,
          "mean_abs": 1.374572995264316
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            178,
            128
          ],
          "length": 182272,
          "sha256": "eaa5bcbe9f74e4a669bec11dd29dcebb612f7c440803b2508c21483a0234e49a",
          "finite": true,
          "abs_max": 178.5,
          "mean_abs": 13.964407490193583
        }
      ]
    },
    {
      "id": "square_1to1_1obj_v4_cuda_single_ecpu",
      "case_id": "square_1to1_1obj",
      "contract": "v4",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": false,
      "vision_source": "computed",
      "vision_injected": false,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "require_gpu",
        "provider": "cuda",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": true,
        "strict_ep": true,
        "vision_provider": "cuda",
        "embed_provider": "cpu",
        "decoder_provider": "cuda",
        "mask_provider": "cpu",
        "graph_contract_version": "4",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 179,
      "image_tokens": 144,
      "prefill_chunks": 1,
      "kv_storage_len": 179,
      "attention_mask_lengths": [
        179
      ],
      "prefill_ms": 41.315,
      "vision_finite": true,
      "vision_features": {
        "length": 294912,
        "sha256": "b3168dd15af41eb362a04e3442137676c85318737e39170a7bfb11a81eb2f1bc",
        "finite": true,
        "abs_max": 11.71875,
        "mean_abs": 0.26814364621471515
      },
      "vision_deepstack": [
        {
          "length": 294912,
          "sha256": "e91325ba33003b5c82a7d06bc481be83308fd3d555a9ff9d09e50815f1b57ac3",
          "finite": true,
          "abs_max": 14.4140625,
          "mean_abs": 0.40440916724279913
        },
        {
          "length": 294912,
          "sha256": "abb9c83793bc58ff6c685249e94b36ad63e27e5560cfd58f6972a28889513422",
          "finite": true,
          "abs_max": 9.5390625,
          "mean_abs": 0.3275014526215172
        },
        {
          "length": 294912,
          "sha256": "5f25e81842586472af08b42ee50df50b2039f8a0c5dc297d3cd5dbe153e00c02",
          "finite": true,
          "abs_max": 17.171875,
          "mean_abs": 0.32720293142220824
        }
      ],
      "embeddings": {
        "length": 366592,
        "sha256": "3c412cb1cbd237b3e1fdb0c4ff237dfa93d2ecb1e99e31c9082257a2081e2eb7",
        "finite": true,
        "abs_max": 11.71875,
        "mean_abs": 0.22032551402382178
      },
      "logits": {
        "length": 152680,
        "sha256": "66ec6894722d1fa0df93afc418cc4d0ee3f6d211c3be90721c7335ad1ef922f9",
        "finite": true,
        "abs_max": 23.71875,
        "mean_abs": 5.156974770977824
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.71875,
      "hidden": {
        "length": 2048,
        "sha256": "2f2c105013f3251f70e59124d0d989a6e74f1667c0b28497d0e83ddbaf095145",
        "finite": true,
        "abs_max": 345.75,
        "mean_abs": 82.21641063690186
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 179,
          "past_len": 0,
          "mask_len": 179,
          "embeddings": {
            "length": 366592,
            "sha256": "3c412cb1cbd237b3e1fdb0c4ff237dfa93d2ecb1e99e31c9082257a2081e2eb7",
            "finite": true,
            "abs_max": 11.71875,
            "mean_abs": 0.22032551402382178
          },
          "logits": {
            "length": 152680,
            "sha256": "66ec6894722d1fa0df93afc418cc4d0ee3f6d211c3be90721c7335ad1ef922f9",
            "finite": true,
            "abs_max": 23.71875,
            "mean_abs": 5.156974770977824
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.71875,
          "hidden": {
            "length": 2048,
            "sha256": "2f2c105013f3251f70e59124d0d989a6e74f1667c0b28497d0e83ddbaf095145",
            "finite": true,
            "abs_max": 345.75,
            "mean_abs": 82.21641063690186
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                179,
                128
              ],
              "length": 183296,
              "sha256": "daf69f877f7d4e0c72dfaa23a65585f90cc42401b95dc1c2ad8cc84926c2b323",
              "finite": true,
              "abs_max": 434,
              "mean_abs": 3.8346925686681304
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                179,
                128
              ],
              "length": 183296,
              "sha256": "83df8c1c456c78220a3ab4597f25dcfebb34bf8b753aa680725d5735ad24530f",
              "finite": true,
              "abs_max": 1.5126953125,
              "mean_abs": 0.07640451131916641
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                179,
                128
              ],
              "length": 183296,
              "sha256": "6006390e4bf4b7b97d79b71b03aa5f2f7618b7c19a22ca29129b2c3117635366",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.219302312922651
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                179,
                128
              ],
              "length": 183296,
              "sha256": "555465cf0ca99a98d70e6c37f408f91c40f2d08f5df01cf32c63e1d2c8bcfc63",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 0.9776061125783843
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                179,
                128
              ],
              "length": 183296,
              "sha256": "a53067533e5077a99e11f6e0cbe0573f8581d00867aa9ee96fd18f41ecd6264c",
              "finite": true,
              "abs_max": 43.28125,
              "mean_abs": 1.3767249027388067
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                179,
                128
              ],
              "length": 183296,
              "sha256": "bac335e1dccfc84fc22008ef785d4a76ff4c7a54563066d666ea578ba94dff68",
              "finite": true,
              "abs_max": 184,
              "mean_abs": 14.69085731015114
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            179,
            128
          ],
          "length": 183296,
          "sha256": "daf69f877f7d4e0c72dfaa23a65585f90cc42401b95dc1c2ad8cc84926c2b323",
          "finite": true,
          "abs_max": 434,
          "mean_abs": 3.8346925686681304
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            179,
            128
          ],
          "length": 183296,
          "sha256": "83df8c1c456c78220a3ab4597f25dcfebb34bf8b753aa680725d5735ad24530f",
          "finite": true,
          "abs_max": 1.5126953125,
          "mean_abs": 0.07640451131916641
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            179,
            128
          ],
          "length": 183296,
          "sha256": "6006390e4bf4b7b97d79b71b03aa5f2f7618b7c19a22ca29129b2c3117635366",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.219302312922651
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            179,
            128
          ],
          "length": 183296,
          "sha256": "555465cf0ca99a98d70e6c37f408f91c40f2d08f5df01cf32c63e1d2c8bcfc63",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 0.9776061125783843
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            179,
            128
          ],
          "length": 183296,
          "sha256": "a53067533e5077a99e11f6e0cbe0573f8581d00867aa9ee96fd18f41ecd6264c",
          "finite": true,
          "abs_max": 43.28125,
          "mean_abs": 1.3767249027388067
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            179,
            128
          ],
          "length": 183296,
          "sha256": "bac335e1dccfc84fc22008ef785d4a76ff4c7a54563066d666ea578ba94dff68",
          "finite": true,
          "abs_max": 184,
          "mean_abs": 14.69085731015114
        }
      ]
    },
    {
      "id": "seg_square_1obj_v4_cuda_single_ecpu",
      "case_id": "seg_square_1obj",
      "contract": "v4",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": false,
      "vision_source": "computed",
      "vision_injected": false,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "require_gpu",
        "provider": "cuda",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": true,
        "strict_ep": true,
        "vision_provider": "cuda",
        "embed_provider": "cpu",
        "decoder_provider": "cuda",
        "mask_provider": "cpu",
        "graph_contract_version": "4",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 184,
      "image_tokens": 144,
      "prefill_chunks": 1,
      "kv_storage_len": 184,
      "attention_mask_lengths": [
        184
      ],
      "prefill_ms": 37.79,
      "vision_finite": true,
      "vision_features": {
        "length": 294912,
        "sha256": "b3168dd15af41eb362a04e3442137676c85318737e39170a7bfb11a81eb2f1bc",
        "finite": true,
        "abs_max": 11.71875,
        "mean_abs": 0.26814364621471515
      },
      "vision_deepstack": [
        {
          "length": 294912,
          "sha256": "e91325ba33003b5c82a7d06bc481be83308fd3d555a9ff9d09e50815f1b57ac3",
          "finite": true,
          "abs_max": 14.4140625,
          "mean_abs": 0.40440916724279913
        },
        {
          "length": 294912,
          "sha256": "abb9c83793bc58ff6c685249e94b36ad63e27e5560cfd58f6972a28889513422",
          "finite": true,
          "abs_max": 9.5390625,
          "mean_abs": 0.3275014526215172
        },
        {
          "length": 294912,
          "sha256": "5f25e81842586472af08b42ee50df50b2039f8a0c5dc297d3cd5dbe153e00c02",
          "finite": true,
          "abs_max": 17.171875,
          "mean_abs": 0.32720293142220824
        }
      ],
      "embeddings": {
        "length": 376832,
        "sha256": "17de2617672bd797644ccb0f342e332da0cb67ef32fa6c8b8165f46aa20cf9a2",
        "finite": true,
        "abs_max": 11.71875,
        "mean_abs": 0.21503026612054268
      },
      "logits": {
        "length": 152680,
        "sha256": "1cc31549f590ecd3ccf4a90921372a0d4af3fb18846415e7b721e04a1e18055c",
        "finite": true,
        "abs_max": 23.203125,
        "mean_abs": 5.075733162681329
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.203125,
      "hidden": {
        "length": 2048,
        "sha256": "dfcbbe63b43211c458f502223225582549323eb573d54ca9fdc93f4003068a3f",
        "finite": true,
        "abs_max": 357.5,
        "mean_abs": 80.06438064575195
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 184,
          "past_len": 0,
          "mask_len": 184,
          "embeddings": {
            "length": 376832,
            "sha256": "17de2617672bd797644ccb0f342e332da0cb67ef32fa6c8b8165f46aa20cf9a2",
            "finite": true,
            "abs_max": 11.71875,
            "mean_abs": 0.21503026612054268
          },
          "logits": {
            "length": 152680,
            "sha256": "1cc31549f590ecd3ccf4a90921372a0d4af3fb18846415e7b721e04a1e18055c",
            "finite": true,
            "abs_max": 23.203125,
            "mean_abs": 5.075733162681329
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.203125,
          "hidden": {
            "length": 2048,
            "sha256": "dfcbbe63b43211c458f502223225582549323eb573d54ca9fdc93f4003068a3f",
            "finite": true,
            "abs_max": 357.5,
            "mean_abs": 80.06438064575195
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                184,
                128
              ],
              "length": 188416,
              "sha256": "1f156a315b6382c45c250f7b0a3e476a7bf8a53e2bbce384bfa0556d8fac905d",
              "finite": true,
              "abs_max": 434,
              "mean_abs": 3.808298249694496
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                184,
                128
              ],
              "length": 188416,
              "sha256": "32484ec5de587fb0982bf2ce74daf06340361baf44181ea35e6161eede6cfff7",
              "finite": true,
              "abs_max": 1.5126953125,
              "mean_abs": 0.07663930375976792
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                184,
                128
              ],
              "length": 188416,
              "sha256": "ea3ece87bd875d983b42f4ca6460e43d20ef4c9cbdd37c22e5446f60dd33a0f3",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2226142492268675
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                184,
                128
              ],
              "length": 188416,
              "sha256": "48dce05222b86101c99507607dc8b6bb1bb9317a85c3a11ffc920c367c752413",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 0.9716594393682064
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                184,
                128
              ],
              "length": 188416,
              "sha256": "f6b7909fda03093448e7590cd104549a2a57698ccc3a2a031e92521f9e12a093",
              "finite": true,
              "abs_max": 43.28125,
              "mean_abs": 1.3784942213004916
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                184,
                128
              ],
              "length": 188416,
              "sha256": "9baff30072e5914f6596b03f4151f82d9b48ddcd6f369f57960b4186a6c30100",
              "finite": true,
              "abs_max": 181.625,
              "mean_abs": 14.7249704198374
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            184,
            128
          ],
          "length": 188416,
          "sha256": "1f156a315b6382c45c250f7b0a3e476a7bf8a53e2bbce384bfa0556d8fac905d",
          "finite": true,
          "abs_max": 434,
          "mean_abs": 3.808298249694496
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            184,
            128
          ],
          "length": 188416,
          "sha256": "32484ec5de587fb0982bf2ce74daf06340361baf44181ea35e6161eede6cfff7",
          "finite": true,
          "abs_max": 1.5126953125,
          "mean_abs": 0.07663930375976792
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            184,
            128
          ],
          "length": 188416,
          "sha256": "ea3ece87bd875d983b42f4ca6460e43d20ef4c9cbdd37c22e5446f60dd33a0f3",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.2226142492268675
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            184,
            128
          ],
          "length": 188416,
          "sha256": "48dce05222b86101c99507607dc8b6bb1bb9317a85c3a11ffc920c367c752413",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 0.9716594393682064
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            184,
            128
          ],
          "length": 188416,
          "sha256": "f6b7909fda03093448e7590cd104549a2a57698ccc3a2a031e92521f9e12a093",
          "finite": true,
          "abs_max": 43.28125,
          "mean_abs": 1.3784942213004916
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            184,
            128
          ],
          "length": 188416,
          "sha256": "9baff30072e5914f6596b03f4151f82d9b48ddcd6f369f57960b4186a6c30100",
          "finite": true,
          "abs_max": 181.625,
          "mean_abs": 14.7249704198374
        }
      ]
    },
    {
      "id": "wide_2obj_640x320_v4_cuda_single_ecpu",
      "case_id": "wide_2obj_640x320",
      "contract": "v4",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": false,
      "vision_source": "computed",
      "vision_injected": false,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "require_gpu",
        "provider": "cuda",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": true,
        "strict_ep": true,
        "vision_provider": "cuda",
        "embed_provider": "cpu",
        "decoder_provider": "cuda",
        "mask_provider": "cpu",
        "graph_contract_version": "4",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 235,
      "image_tokens": 200,
      "prefill_chunks": 1,
      "kv_storage_len": 235,
      "attention_mask_lengths": [
        235
      ],
      "prefill_ms": 44.057,
      "vision_finite": true,
      "vision_features": {
        "length": 409600,
        "sha256": "eb3648745b7852c6bcbf7740794f5d2abb01cfe0e239a799f83c1ef75b5c5c88",
        "finite": true,
        "abs_max": 12.5625,
        "mean_abs": 0.29330689201990023
      },
      "vision_deepstack": [
        {
          "length": 409600,
          "sha256": "a27d234584b75b34e27c598b7d1174b6ea9f2f8d91c57d8b712c55a2b16c7d78",
          "finite": true,
          "abs_max": 17.015625,
          "mean_abs": 0.3926503052609041
        },
        {
          "length": 409600,
          "sha256": "7ca09370da1619e7691e581bc0125de6402457b19c93c977772de17f8ecf4544",
          "finite": true,
          "abs_max": 8.890625,
          "mean_abs": 0.3364104261898319
        },
        {
          "length": 409600,
          "sha256": "450a7cca4909e12b6c6953c2c21d192b0f7a23b54f4c91c8915b7072ace32a84",
          "finite": true,
          "abs_max": 17.578125,
          "mean_abs": 0.32906359511835037
        }
      ],
      "embeddings": {
        "length": 481280,
        "sha256": "dd953314cc2d00c402ea8cafbc3ef5947077cb21f9f97cd77c6181f2bd59e038",
        "finite": true,
        "abs_max": 12.5625,
        "mean_abs": 0.25313600152904325
      },
      "logits": {
        "length": 152680,
        "sha256": "e4806d5510981fe56ec1bd3995bb296e4ff53daa9bcedb2472efb71fd5c599e3",
        "finite": true,
        "abs_max": 23.671875,
        "mean_abs": 5.093646978878338
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.671875,
      "hidden": {
        "length": 2048,
        "sha256": "2bd517e97f70261bea97c6469c140da5a1b36bc7dd1681a1f7bbc8cebec495f2",
        "finite": true,
        "abs_max": 344.75,
        "mean_abs": 81.20151162147522
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 235,
          "past_len": 0,
          "mask_len": 235,
          "embeddings": {
            "length": 481280,
            "sha256": "dd953314cc2d00c402ea8cafbc3ef5947077cb21f9f97cd77c6181f2bd59e038",
            "finite": true,
            "abs_max": 12.5625,
            "mean_abs": 0.25313600152904325
          },
          "logits": {
            "length": 152680,
            "sha256": "e4806d5510981fe56ec1bd3995bb296e4ff53daa9bcedb2472efb71fd5c599e3",
            "finite": true,
            "abs_max": 23.671875,
            "mean_abs": 5.093646978878338
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.671875,
          "hidden": {
            "length": 2048,
            "sha256": "2bd517e97f70261bea97c6469c140da5a1b36bc7dd1681a1f7bbc8cebec495f2",
            "finite": true,
            "abs_max": 344.75,
            "mean_abs": 81.20151162147522
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "2da78b01efbdcacdeb4ddcbc306d5512f67425ff789436406d75a3dada5edfae",
              "finite": true,
              "abs_max": 439.5,
              "mean_abs": 3.872731809963799
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "2681ecf6c3887d6bcff464d309ea8a387b5ee8111c3ba14fa3a41d5a4f1e9fd6",
              "finite": true,
              "abs_max": 1.5126953125,
              "mean_abs": 0.07693624988921542
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "a9b28968bb81fce2daad3a007e481c10b6733e4adf4c103b2d6e4f6424adbbde",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2477558882342294
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "7714f5dc827a8fe54c255511b7710ec1859d0b4aa3c09fd4a46c5c82946eb6ae",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 0.9907649157608444
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "7ef9e48b8d94d2468d49e820c7d3e043014c5adb8338e22fd1af8f7d2bc2f1cf",
              "finite": true,
              "abs_max": 45.15625,
              "mean_abs": 1.382732323032031
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "3035250bf1691c5574daadbb7f7d8449cbc0869564d691d6ca109949df251208",
              "finite": true,
              "abs_max": 177.25,
              "mean_abs": 14.162048832152752
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "2da78b01efbdcacdeb4ddcbc306d5512f67425ff789436406d75a3dada5edfae",
          "finite": true,
          "abs_max": 439.5,
          "mean_abs": 3.872731809963799
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "2681ecf6c3887d6bcff464d309ea8a387b5ee8111c3ba14fa3a41d5a4f1e9fd6",
          "finite": true,
          "abs_max": 1.5126953125,
          "mean_abs": 0.07693624988921542
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "a9b28968bb81fce2daad3a007e481c10b6733e4adf4c103b2d6e4f6424adbbde",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.2477558882342294
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "7714f5dc827a8fe54c255511b7710ec1859d0b4aa3c09fd4a46c5c82946eb6ae",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 0.9907649157608444
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "7ef9e48b8d94d2468d49e820c7d3e043014c5adb8338e22fd1af8f7d2bc2f1cf",
          "finite": true,
          "abs_max": 45.15625,
          "mean_abs": 1.382732323032031
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "3035250bf1691c5574daadbb7f7d8449cbc0869564d691d6ca109949df251208",
          "finite": true,
          "abs_max": 177.25,
          "mean_abs": 14.162048832152752
        }
      ]
    },
    {
      "id": "tall_1obj_320x640_v4_cuda_single_ecpu",
      "case_id": "tall_1obj_320x640",
      "contract": "v4",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": false,
      "vision_source": "computed",
      "vision_injected": false,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "require_gpu",
        "provider": "cuda",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": true,
        "strict_ep": true,
        "vision_provider": "cuda",
        "embed_provider": "cpu",
        "decoder_provider": "cuda",
        "mask_provider": "cpu",
        "graph_contract_version": "4",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 235,
      "image_tokens": 200,
      "prefill_chunks": 1,
      "kv_storage_len": 235,
      "attention_mask_lengths": [
        235
      ],
      "prefill_ms": 39.226,
      "vision_finite": true,
      "vision_features": {
        "length": 409600,
        "sha256": "0dca2e59d9c7498bcdd7d76aac82a9cec30916d7f615f36563ae0a764e5521e9",
        "finite": true,
        "abs_max": 12.484375,
        "mean_abs": 0.29499507599932256
      },
      "vision_deepstack": [
        {
          "length": 409600,
          "sha256": "b5c48c616de7ce5ba8b37bca4b74f3117cd5f1da52eea028e35c3b422911ed8f",
          "finite": true,
          "abs_max": 16.03125,
          "mean_abs": 0.408926178967813
        },
        {
          "length": 409600,
          "sha256": "eb27c3bddfc37a13a1869e49727df44410a84f0e5473b140d7d15e1eff1aa938",
          "finite": true,
          "abs_max": 8.5078125,
          "mean_abs": 0.3139669696908095
        },
        {
          "length": 409600,
          "sha256": "dd024391c1feb053f61e0b9ec62ffbe955b7b956a51ea31af2bba75b64ca3fe0",
          "finite": true,
          "abs_max": 16.453125,
          "mean_abs": 0.3317047501160414
        }
      ],
      "embeddings": {
        "length": 481280,
        "sha256": "ee351dfdd9614b62081ed6bfef829b45fccea4846b30cf66a8bdebed4e6beafb",
        "finite": true,
        "abs_max": 12.484375,
        "mean_abs": 0.2545727538519559
      },
      "logits": {
        "length": 152680,
        "sha256": "5b8d193285d8dfcf6eb77fcdcdc117f7cc9ebfa8cdbdecb6f2bc86b1489069ce",
        "finite": true,
        "abs_max": 23.921875,
        "mean_abs": 5.113975595873565
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.921875,
      "hidden": {
        "length": 2048,
        "sha256": "4edf26906aad28738e0b14332b89a2ff0da99d804856f728f330f7c3fc28b2d3",
        "finite": true,
        "abs_max": 342.25,
        "mean_abs": 82.32037734985352
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 235,
          "past_len": 0,
          "mask_len": 235,
          "embeddings": {
            "length": 481280,
            "sha256": "ee351dfdd9614b62081ed6bfef829b45fccea4846b30cf66a8bdebed4e6beafb",
            "finite": true,
            "abs_max": 12.484375,
            "mean_abs": 0.2545727538519559
          },
          "logits": {
            "length": 152680,
            "sha256": "5b8d193285d8dfcf6eb77fcdcdc117f7cc9ebfa8cdbdecb6f2bc86b1489069ce",
            "finite": true,
            "abs_max": 23.921875,
            "mean_abs": 5.113975595873565
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.921875,
          "hidden": {
            "length": 2048,
            "sha256": "4edf26906aad28738e0b14332b89a2ff0da99d804856f728f330f7c3fc28b2d3",
            "finite": true,
            "abs_max": 342.25,
            "mean_abs": 82.32037734985352
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "153272c804c821c6e5a034213a3a759efc44ff61ae95b81df1b53f57f3380ed8",
              "finite": true,
              "abs_max": 432.25,
              "mean_abs": 3.843360217664381
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "8abfcfae21aeef2402475ff1946d4cf08410ee41f1eb027033963ed78857c45e",
              "finite": true,
              "abs_max": 1.5126953125,
              "mean_abs": 0.07607303311691639
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "79a2193386ff0d0598d5a0704f86f009c036398656d7c951fec7c998926e547d",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.21537304087542
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "0d367f5f7799b63df5618b5287ac8397c29881b0ed8877a0018bcda154e65a64",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 0.9514361526836899
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "e7bcb26edf4a209f897ece9f48aca0e5942df0008f560e3ff84713549b673363",
              "finite": true,
              "abs_max": 47.75,
              "mean_abs": 1.3824222945942584
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "e74f086671d184112d0ac265b18595ea2d26f3f496424958061ad3d0fe703193",
              "finite": true,
              "abs_max": 173.5,
              "mean_abs": 14.617477624086623
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "153272c804c821c6e5a034213a3a759efc44ff61ae95b81df1b53f57f3380ed8",
          "finite": true,
          "abs_max": 432.25,
          "mean_abs": 3.843360217664381
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "8abfcfae21aeef2402475ff1946d4cf08410ee41f1eb027033963ed78857c45e",
          "finite": true,
          "abs_max": 1.5126953125,
          "mean_abs": 0.07607303311691639
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "79a2193386ff0d0598d5a0704f86f009c036398656d7c951fec7c998926e547d",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.21537304087542
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "0d367f5f7799b63df5618b5287ac8397c29881b0ed8877a0018bcda154e65a64",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 0.9514361526836899
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "e7bcb26edf4a209f897ece9f48aca0e5942df0008f560e3ff84713549b673363",
          "finite": true,
          "abs_max": 47.75,
          "mean_abs": 1.3824222945942584
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "e74f086671d184112d0ac265b18595ea2d26f3f496424958061ad3d0fe703193",
          "finite": true,
          "abs_max": 173.5,
          "mean_abs": 14.617477624086623
        }
      ]
    },
    {
      "id": "extreme_wide_1024x96_v4_cuda_single_ecpu",
      "case_id": "extreme_wide_1024x96",
      "contract": "v4",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": false,
      "vision_source": "computed",
      "vision_injected": false,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "require_gpu",
        "provider": "cuda",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": true,
        "strict_ep": true,
        "vision_provider": "cuda",
        "embed_provider": "cpu",
        "decoder_provider": "cuda",
        "mask_provider": "cpu",
        "graph_contract_version": "4",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 131,
      "image_tokens": 96,
      "prefill_chunks": 1,
      "kv_storage_len": 131,
      "attention_mask_lengths": [
        131
      ],
      "prefill_ms": 38.743,
      "vision_finite": true,
      "vision_features": {
        "length": 196608,
        "sha256": "6834f47b01207f532fe6286d16ac012dc481215b86574b126d04a21b111d011e",
        "finite": true,
        "abs_max": 10.65625,
        "mean_abs": 0.25305825923593755
      },
      "vision_deepstack": [
        {
          "length": 196608,
          "sha256": "4a7f793d71a80aa1dba3e876e77a200be62550c1d18deca7fe1e8969a978c56e",
          "finite": true,
          "abs_max": 14.109375,
          "mean_abs": 0.3426294748833243
        },
        {
          "length": 196608,
          "sha256": "8cef23348cbf55bb2a49ff8a57fe37e57868d762f37a9fbe6f839ccadf08a5c4",
          "finite": true,
          "abs_max": 7.08203125,
          "mean_abs": 0.33432008091858734
        },
        {
          "length": 196608,
          "sha256": "54f7e80d4b17ef787345c296178b8d46eb20f5862267fc8e2b7dad62a16a56b1",
          "finite": true,
          "abs_max": 10.5859375,
          "mean_abs": 0.2997623438953572
        }
      ],
      "embeddings": {
        "length": 268288,
        "sha256": "daecfdad70f07b73092de4eb5981453a532d1795b876212cb0adcaf1d8bbaf04",
        "finite": true,
        "abs_max": 10.65625,
        "mean_abs": 0.1917494262747719
      },
      "logits": {
        "length": 152680,
        "sha256": "0fc38efcd60e82c0ca8e8ad5db9bd05625eed2a6602869aa5d17c6a61d022aad",
        "finite": true,
        "abs_max": 23.390625,
        "mean_abs": 5.280646835460787
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.390625,
      "hidden": {
        "length": 2048,
        "sha256": "43334b3402a3e5911caa01131a9d3b9458302051f2b3d37dd6436a8de13074e6",
        "finite": true,
        "abs_max": 343.25,
        "mean_abs": 81.97896242141724
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 131,
          "past_len": 0,
          "mask_len": 131,
          "embeddings": {
            "length": 268288,
            "sha256": "daecfdad70f07b73092de4eb5981453a532d1795b876212cb0adcaf1d8bbaf04",
            "finite": true,
            "abs_max": 10.65625,
            "mean_abs": 0.1917494262747719
          },
          "logits": {
            "length": 152680,
            "sha256": "0fc38efcd60e82c0ca8e8ad5db9bd05625eed2a6602869aa5d17c6a61d022aad",
            "finite": true,
            "abs_max": 23.390625,
            "mean_abs": 5.280646835460787
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.390625,
          "hidden": {
            "length": 2048,
            "sha256": "43334b3402a3e5911caa01131a9d3b9458302051f2b3d37dd6436a8de13074e6",
            "finite": true,
            "abs_max": 343.25,
            "mean_abs": 81.97896242141724
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                131,
                128
              ],
              "length": 134144,
              "sha256": "37d677078760baabec4c3d9cba46ed3c6a480ab3ad30c45066e495eca2bb936e",
              "finite": true,
              "abs_max": 449.75,
              "mean_abs": 3.8093866337026747
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                131,
                128
              ],
              "length": 134144,
              "sha256": "ccf810f1d9145f8067d7020707fb770730945f766bf58edda0f72b37d2b286d0",
              "finite": true,
              "abs_max": 1.5126953125,
              "mean_abs": 0.07727761007934268
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                131,
                128
              ],
              "length": 134144,
              "sha256": "e841eae1c3a351011cab150b07087e3ebee0b261540c494332c32bdd1693c956",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2282642355092752
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                131,
                128
              ],
              "length": 134144,
              "sha256": "11e7f716810217e74b1f48b8154c7dd1d70f2cb4ce2700d352991a077d907310",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 0.9990081503638066
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                131,
                128
              ],
              "length": 134144,
              "sha256": "fb00f1b471d4265b3a170650ca284e3ce3289ece0131d585cd75a1dffaf43894",
              "finite": true,
              "abs_max": 44.96875,
              "mean_abs": 1.3518866059265475
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                131,
                128
              ],
              "length": 134144,
              "sha256": "2dc3c849467490b87905417bd4b2e052324019f6f2b4a82950f47cf3e4306450",
              "finite": true,
              "abs_max": 174.25,
              "mean_abs": 15.166907741946794
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            131,
            128
          ],
          "length": 134144,
          "sha256": "37d677078760baabec4c3d9cba46ed3c6a480ab3ad30c45066e495eca2bb936e",
          "finite": true,
          "abs_max": 449.75,
          "mean_abs": 3.8093866337026747
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            131,
            128
          ],
          "length": 134144,
          "sha256": "ccf810f1d9145f8067d7020707fb770730945f766bf58edda0f72b37d2b286d0",
          "finite": true,
          "abs_max": 1.5126953125,
          "mean_abs": 0.07727761007934268
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            131,
            128
          ],
          "length": 134144,
          "sha256": "e841eae1c3a351011cab150b07087e3ebee0b261540c494332c32bdd1693c956",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.2282642355092752
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            131,
            128
          ],
          "length": 134144,
          "sha256": "11e7f716810217e74b1f48b8154c7dd1d70f2cb4ce2700d352991a077d907310",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 0.9990081503638066
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            131,
            128
          ],
          "length": 134144,
          "sha256": "fb00f1b471d4265b3a170650ca284e3ce3289ece0131d585cd75a1dffaf43894",
          "finite": true,
          "abs_max": 44.96875,
          "mean_abs": 1.3518866059265475
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            131,
            128
          ],
          "length": 134144,
          "sha256": "2dc3c849467490b87905417bd4b2e052324019f6f2b4a82950f47cf3e4306450",
          "finite": true,
          "abs_max": 174.25,
          "mean_abs": 15.166907741946794
        }
      ]
    },
    {
      "id": "ocr_chinese_512x256_v4_cuda_single_ecpu",
      "case_id": "ocr_chinese_512x256",
      "contract": "v4",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": false,
      "vision_source": "computed",
      "vision_injected": false,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "require_gpu",
        "provider": "cuda",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": true,
        "strict_ep": true,
        "vision_provider": "cuda",
        "embed_provider": "cpu",
        "decoder_provider": "cuda",
        "mask_provider": "cpu",
        "graph_contract_version": "4",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 157,
      "image_tokens": 128,
      "prefill_chunks": 1,
      "kv_storage_len": 157,
      "attention_mask_lengths": [
        157
      ],
      "prefill_ms": 31.982,
      "vision_finite": true,
      "vision_features": {
        "length": 262144,
        "sha256": "1b1b6cfad22c43ab0d3488780c04754590140fd963c51dd0317d75a5691df4e3",
        "finite": true,
        "abs_max": 9.4140625,
        "mean_abs": 0.30530647789669274
      },
      "vision_deepstack": [
        {
          "length": 262144,
          "sha256": "f9c59d0aaf4b25d05b8109b6fc6d2dd8c0037245d2964e6c6fb875918fda1ada",
          "finite": true,
          "abs_max": 14.25,
          "mean_abs": 0.358685210683916
        },
        {
          "length": 262144,
          "sha256": "df13c0ec35a66339980fff88b7c9a7ae7c3163105058524da8c4c6becc3a6f09",
          "finite": true,
          "abs_max": 7.40234375,
          "mean_abs": 0.31044720150066496
        },
        {
          "length": 262144,
          "sha256": "31bd64ae10a1cf37ceb21894027888d7931e41b7d3a94dc1d89ce323385a33a5",
          "finite": true,
          "abs_max": 12.2734375,
          "mean_abs": 0.2832073035681333
        }
      ],
      "embeddings": {
        "length": 321536,
        "sha256": "eaea91213f0516533c30ec228692a4685b9ade0fccebc55b0de3c75a8479a54c",
        "finite": true,
        "abs_max": 9.4140625,
        "mean_abs": 0.25316364981532896
      },
      "logits": {
        "length": 152680,
        "sha256": "5b835279e0f7ad0c51445b7ec413502e76668ffdb91c984640b787466b15c767",
        "finite": true,
        "abs_max": 22.140625,
        "mean_abs": 5.578964203959958
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 22.140625,
      "hidden": {
        "length": 2048,
        "sha256": "5ae734997f3273c8e4a4069caa06d52e7021c933930f7187c636cc7aa468fbda",
        "finite": true,
        "abs_max": 293,
        "mean_abs": 79.94662523269653
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 157,
          "past_len": 0,
          "mask_len": 157,
          "embeddings": {
            "length": 321536,
            "sha256": "eaea91213f0516533c30ec228692a4685b9ade0fccebc55b0de3c75a8479a54c",
            "finite": true,
            "abs_max": 9.4140625,
            "mean_abs": 0.25316364981532896
          },
          "logits": {
            "length": 152680,
            "sha256": "5b835279e0f7ad0c51445b7ec413502e76668ffdb91c984640b787466b15c767",
            "finite": true,
            "abs_max": 22.140625,
            "mean_abs": 5.578964203959958
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 22.140625,
          "hidden": {
            "length": 2048,
            "sha256": "5ae734997f3273c8e4a4069caa06d52e7021c933930f7187c636cc7aa468fbda",
            "finite": true,
            "abs_max": 293,
            "mean_abs": 79.94662523269653
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                157,
                128
              ],
              "length": 160768,
              "sha256": "c313fbdc6f8b720be2282d4d4a298826f50eb88ffae1b0d0331308b41d84b9f7",
              "finite": true,
              "abs_max": 445.5,
              "mean_abs": 3.8631735207890396
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                157,
                128
              ],
              "length": 160768,
              "sha256": "30597331d03a78c67e57976254bc570cf4145c727a53819434f5b08ca25f006e",
              "finite": true,
              "abs_max": 1.5126953125,
              "mean_abs": 0.07989813655742391
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                157,
                128
              ],
              "length": 160768,
              "sha256": "59b8c48c7560b83e12dde2fc282023b00fcc4b9a123d81a4f6630653f07f7c3f",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.239112974235352
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                157,
                128
              ],
              "length": 160768,
              "sha256": "67b254c4cd90c8d3d2b36b403c9a8e12f5fc06d79931293d3602557896e1d605",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.0405631963546227
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                157,
                128
              ],
              "length": 160768,
              "sha256": "372e77a283304421a478842cc6a0d98f7e9696a417097872c9264f2b388689a2",
              "finite": true,
              "abs_max": 41.59375,
              "mean_abs": 1.3645126291485443
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                157,
                128
              ],
              "length": 160768,
              "sha256": "9a85263f2fe1cd23b530512968fc7d0f1388768c59a123ee7fc7accd1ae9f198",
              "finite": true,
              "abs_max": 164.875,
              "mean_abs": 14.274415713146174
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            157,
            128
          ],
          "length": 160768,
          "sha256": "c313fbdc6f8b720be2282d4d4a298826f50eb88ffae1b0d0331308b41d84b9f7",
          "finite": true,
          "abs_max": 445.5,
          "mean_abs": 3.8631735207890396
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            157,
            128
          ],
          "length": 160768,
          "sha256": "30597331d03a78c67e57976254bc570cf4145c727a53819434f5b08ca25f006e",
          "finite": true,
          "abs_max": 1.5126953125,
          "mean_abs": 0.07989813655742391
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            157,
            128
          ],
          "length": 160768,
          "sha256": "59b8c48c7560b83e12dde2fc282023b00fcc4b9a123d81a4f6630653f07f7c3f",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.239112974235352
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            157,
            128
          ],
          "length": 160768,
          "sha256": "67b254c4cd90c8d3d2b36b403c9a8e12f5fc06d79931293d3602557896e1d605",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 1.0405631963546227
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            157,
            128
          ],
          "length": 160768,
          "sha256": "372e77a283304421a478842cc6a0d98f7e9696a417097872c9264f2b388689a2",
          "finite": true,
          "abs_max": 41.59375,
          "mean_abs": 1.3645126291485443
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            157,
            128
          ],
          "length": 160768,
          "sha256": "9a85263f2fe1cd23b530512968fc7d0f1388768c59a123ee7fc7accd1ae9f198",
          "finite": true,
          "abs_max": 164.875,
          "mean_abs": 14.274415713146174
        }
      ]
    },
    {
      "id": "blank_empty_320x192_v4_cuda_single_ecpu",
      "case_id": "blank_empty_320x192",
      "contract": "v4",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": false,
      "vision_source": "computed",
      "vision_injected": false,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "require_gpu",
        "provider": "cuda",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": true,
        "strict_ep": true,
        "vision_provider": "cuda",
        "embed_provider": "cpu",
        "decoder_provider": "cuda",
        "mask_provider": "cpu",
        "graph_contract_version": "4",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 95,
      "image_tokens": 60,
      "prefill_chunks": 1,
      "kv_storage_len": 95,
      "attention_mask_lengths": [
        95
      ],
      "prefill_ms": 29.204,
      "vision_finite": true,
      "vision_features": {
        "length": 122880,
        "sha256": "05793693c9d56812bb27d1df35d9afb8eae5926a58190cd9e07e299e6080a4ff",
        "finite": true,
        "abs_max": 9.9375,
        "mean_abs": 0.23335737565018158
      },
      "vision_deepstack": [
        {
          "length": 122880,
          "sha256": "21f842b9e369aa58d7e58aca28b7448f87289bd28e92c5d71e462d9522c9e517",
          "finite": true,
          "abs_max": 11.3203125,
          "mean_abs": 0.36617916915323195
        },
        {
          "length": 122880,
          "sha256": "c00f01a879289650ad133c983011febf55a20dd17a79fa1ef5e5442aa693102e",
          "finite": true,
          "abs_max": 5.18359375,
          "mean_abs": 0.36300245130162995
        },
        {
          "length": 122880,
          "sha256": "c8e67af4093545b1aae8fa6499c11137b28be8722400ad42dd69a23b3e41f8d8",
          "finite": true,
          "abs_max": 13.9765625,
          "mean_abs": 0.36032258986282006
        }
      ],
      "embeddings": {
        "length": 194560,
        "sha256": "24fd4464f47a800491d5fb870057b4d13cd55943406733032ba85a6a42f0fcf8",
        "finite": true,
        "abs_max": 9.9375,
        "mean_abs": 0.15607394204585273
      },
      "logits": {
        "length": 152680,
        "sha256": "04dc1b4cb847f362152e7cbfd4a3a4171851f635d2fa0ae4e387cadef09f2bf7",
        "finite": true,
        "abs_max": 23.40625,
        "mean_abs": 5.288996448297759
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.40625,
      "hidden": {
        "length": 2048,
        "sha256": "172f23dcbb1d40d46c928543d033881963cebec6475e4583e7b504680f13e068",
        "finite": true,
        "abs_max": 324.25,
        "mean_abs": 81.5765495300293
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 95,
          "past_len": 0,
          "mask_len": 95,
          "embeddings": {
            "length": 194560,
            "sha256": "24fd4464f47a800491d5fb870057b4d13cd55943406733032ba85a6a42f0fcf8",
            "finite": true,
            "abs_max": 9.9375,
            "mean_abs": 0.15607394204585273
          },
          "logits": {
            "length": 152680,
            "sha256": "04dc1b4cb847f362152e7cbfd4a3a4171851f635d2fa0ae4e387cadef09f2bf7",
            "finite": true,
            "abs_max": 23.40625,
            "mean_abs": 5.288996448297759
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.40625,
          "hidden": {
            "length": 2048,
            "sha256": "172f23dcbb1d40d46c928543d033881963cebec6475e4583e7b504680f13e068",
            "finite": true,
            "abs_max": 324.25,
            "mean_abs": 81.5765495300293
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                95,
                128
              ],
              "length": 97280,
              "sha256": "dd855db2af86148bf069f32647099db3a52cc0abc9e045dcf146d67e0548a23b",
              "finite": true,
              "abs_max": 438.5,
              "mean_abs": 3.6745991814979595
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                95,
                128
              ],
              "length": 97280,
              "sha256": "e19cbacf8c3fd982e35c5ee402fac53c7553ac98218b290c9fcdcdeec53cdaa3",
              "finite": true,
              "abs_max": 1.5126953125,
              "mean_abs": 0.07908572362870664
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                95,
                128
              ],
              "length": 97280,
              "sha256": "3a939d9dba307748ad212f78cd684c050c815f820d521a323cc9e3f2bf8142db",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2271171338010678
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                95,
                128
              ],
              "length": 97280,
              "sha256": "f597c2342b7c163ea690c0c72637f0aefec7d8f33b75fbd129a74570961c3587",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.0197421704780458
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                95,
                128
              ],
              "length": 97280,
              "sha256": "266aaec9afbef65c82597acf3ba15542e5d5227eda6fd2f557d69d95bbb21e42",
              "finite": true,
              "abs_max": 40.78125,
              "mean_abs": 1.3361991434609273
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                95,
                128
              ],
              "length": 97280,
              "sha256": "75e4f5c5e0f378e5a10c0d1c2f4f426913ef507d72d3d875e7d8c403bb55418c",
              "finite": true,
              "abs_max": 183.25,
              "mean_abs": 15.116236248260707
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            95,
            128
          ],
          "length": 97280,
          "sha256": "dd855db2af86148bf069f32647099db3a52cc0abc9e045dcf146d67e0548a23b",
          "finite": true,
          "abs_max": 438.5,
          "mean_abs": 3.6745991814979595
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            95,
            128
          ],
          "length": 97280,
          "sha256": "e19cbacf8c3fd982e35c5ee402fac53c7553ac98218b290c9fcdcdeec53cdaa3",
          "finite": true,
          "abs_max": 1.5126953125,
          "mean_abs": 0.07908572362870664
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            95,
            128
          ],
          "length": 97280,
          "sha256": "3a939d9dba307748ad212f78cd684c050c815f820d521a323cc9e3f2bf8142db",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.2271171338010678
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            95,
            128
          ],
          "length": 97280,
          "sha256": "f597c2342b7c163ea690c0c72637f0aefec7d8f33b75fbd129a74570961c3587",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 1.0197421704780458
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            95,
            128
          ],
          "length": 97280,
          "sha256": "266aaec9afbef65c82597acf3ba15542e5d5227eda6fd2f557d69d95bbb21e42",
          "finite": true,
          "abs_max": 40.78125,
          "mean_abs": 1.3361991434609273
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            95,
            128
          ],
          "length": 97280,
          "sha256": "75e4f5c5e0f378e5a10c0d1c2f4f426913ef507d72d3d875e7d8c403bb55418c",
          "finite": true,
          "abs_max": 183.25,
          "mean_abs": 15.116236248260707
        }
      ]
    },
    {
      "id": "multi_5obj_480x480_v4_cuda_single_ecpu",
      "case_id": "multi_5obj_480x480",
      "contract": "v4",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": false,
      "vision_source": "computed",
      "vision_injected": false,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "require_gpu",
        "provider": "cuda",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": true,
        "strict_ep": true,
        "vision_provider": "cuda",
        "embed_provider": "cpu",
        "decoder_provider": "cuda",
        "mask_provider": "cpu",
        "graph_contract_version": "4",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 260,
      "image_tokens": 225,
      "prefill_chunks": 1,
      "kv_storage_len": 260,
      "attention_mask_lengths": [
        260
      ],
      "prefill_ms": 49.225,
      "vision_finite": true,
      "vision_features": {
        "length": 460800,
        "sha256": "59e8e4f390bff25fe8be4e94ea086a9923d79c19e9fef4b8b40be89bad49dade",
        "finite": true,
        "abs_max": 13.734375,
        "mean_abs": 0.3066906431925276
      },
      "vision_deepstack": [
        {
          "length": 460800,
          "sha256": "fb72c398c934d0143cbb452a5cf9c1df72c971687ccba05fe9d82b0b0f814531",
          "finite": true,
          "abs_max": 16.921875,
          "mean_abs": 0.40947219054162914
        },
        {
          "length": 460800,
          "sha256": "465330e23a0f6aac0e7f16cd767b15faa6d99e521e412be3d7677388965932a3",
          "finite": true,
          "abs_max": 8.2734375,
          "mean_abs": 0.34627151348317664
        },
        {
          "length": 460800,
          "sha256": "fc4f6391bda976db4030d65db1ec969e4eb7a0b585db864014ce53ea85b26960",
          "finite": true,
          "abs_max": 15.0390625,
          "mean_abs": 0.31305673855162847
        }
      ],
      "embeddings": {
        "length": 532480,
        "sha256": "a3014c99110df5a49bb932fcb45dafc0531f490a45f43c68e3668445b484aa18",
        "finite": true,
        "abs_max": 13.734375,
        "mean_abs": 0.26858067951409165
      },
      "logits": {
        "length": 152680,
        "sha256": "110c48e58ab2b7c6946f0d1055f43a41b8c4b88743089ed66d49b7c568d09e95",
        "finite": true,
        "abs_max": 23.71875,
        "mean_abs": 5.147915146074153
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.71875,
      "hidden": {
        "length": 2048,
        "sha256": "bd739b421eaaaff28464bcb436912e07377b18d468b6e78b614f0eebe4da0f1b",
        "finite": true,
        "abs_max": 352.5,
        "mean_abs": 82.24273109436035
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 260,
          "past_len": 0,
          "mask_len": 260,
          "embeddings": {
            "length": 532480,
            "sha256": "a3014c99110df5a49bb932fcb45dafc0531f490a45f43c68e3668445b484aa18",
            "finite": true,
            "abs_max": 13.734375,
            "mean_abs": 0.26858067951409165
          },
          "logits": {
            "length": 152680,
            "sha256": "110c48e58ab2b7c6946f0d1055f43a41b8c4b88743089ed66d49b7c568d09e95",
            "finite": true,
            "abs_max": 23.71875,
            "mean_abs": 5.147915146074153
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.71875,
          "hidden": {
            "length": 2048,
            "sha256": "bd739b421eaaaff28464bcb436912e07377b18d468b6e78b614f0eebe4da0f1b",
            "finite": true,
            "abs_max": 352.5,
            "mean_abs": 82.24273109436035
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                260,
                128
              ],
              "length": 266240,
              "sha256": "b7f377484820fdbe2f54d91802a66ced2e449247856a179d812ab13289643003",
              "finite": true,
              "abs_max": 437.75,
              "mean_abs": 3.898064845493466
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                260,
                128
              ],
              "length": 266240,
              "sha256": "c347eefd3b1989bf0e5f1310b699159166be34e462133de6b58510816177fefa",
              "finite": true,
              "abs_max": 1.5126953125,
              "mean_abs": 0.07694302578568638
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                260,
                128
              ],
              "length": 266240,
              "sha256": "ff387481970486586e9fe6480d51357725c766ae5ee6b406eec75e9e11bbdbe0",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2527275565633318
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                260,
                128
              ],
              "length": 266240,
              "sha256": "d244788ca7cc003404e4a8e1f4c5bfcf893eeb6bb032b29cc247ddee2a4311da",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.0134434469742701
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                260,
                128
              ],
              "length": 266240,
              "sha256": "5b8957c081b09a3fe104c79d6899de259720fb7dd99fda992867c6fde38a4d44",
              "finite": true,
              "abs_max": 45.53125,
              "mean_abs": 1.3917027796358945
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                260,
                128
              ],
              "length": 266240,
              "sha256": "7763c5becd8893c8b2c5d9ad6d5ba384d268e32032fcdc9f68a0a82836b61385",
              "finite": true,
              "abs_max": 173.75,
              "mean_abs": 14.18273450213668
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            260,
            128
          ],
          "length": 266240,
          "sha256": "b7f377484820fdbe2f54d91802a66ced2e449247856a179d812ab13289643003",
          "finite": true,
          "abs_max": 437.75,
          "mean_abs": 3.898064845493466
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            260,
            128
          ],
          "length": 266240,
          "sha256": "c347eefd3b1989bf0e5f1310b699159166be34e462133de6b58510816177fefa",
          "finite": true,
          "abs_max": 1.5126953125,
          "mean_abs": 0.07694302578568638
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            260,
            128
          ],
          "length": 266240,
          "sha256": "ff387481970486586e9fe6480d51357725c766ae5ee6b406eec75e9e11bbdbe0",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.2527275565633318
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            260,
            128
          ],
          "length": 266240,
          "sha256": "d244788ca7cc003404e4a8e1f4c5bfcf893eeb6bb032b29cc247ddee2a4311da",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 1.0134434469742701
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            260,
            128
          ],
          "length": 266240,
          "sha256": "5b8957c081b09a3fe104c79d6899de259720fb7dd99fda992867c6fde38a4d44",
          "finite": true,
          "abs_max": 45.53125,
          "mean_abs": 1.3917027796358945
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            260,
            128
          ],
          "length": 266240,
          "sha256": "7763c5becd8893c8b2c5d9ad6d5ba384d268e32032fcdc9f68a0a82836b61385",
          "finite": true,
          "abs_max": 173.75,
          "mean_abs": 14.18273450213668
        }
      ]
    },
    {
      "id": "no_match_unicorn_384x384_v4_cuda_single_ecpu",
      "case_id": "no_match_unicorn_384x384",
      "contract": "v4",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": false,
      "vision_source": "computed",
      "vision_injected": false,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "require_gpu",
        "provider": "cuda",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": true,
        "strict_ep": true,
        "vision_provider": "cuda",
        "embed_provider": "cpu",
        "decoder_provider": "cuda",
        "mask_provider": "cpu",
        "graph_contract_version": "4",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 178,
      "image_tokens": 144,
      "prefill_chunks": 1,
      "kv_storage_len": 178,
      "attention_mask_lengths": [
        178
      ],
      "prefill_ms": 36.051,
      "vision_finite": true,
      "vision_features": {
        "length": 294912,
        "sha256": "99ba8bc4e41bee5603b8f4d6bf2946292b259fff2334c7a94041ab6ebecf92c2",
        "finite": true,
        "abs_max": 13.7578125,
        "mean_abs": 0.28689425993979967
      },
      "vision_deepstack": [
        {
          "length": 294912,
          "sha256": "200f8786c07bec0c7e8d4627b20773e896791f90c87aab07040d8347e446002b",
          "finite": true,
          "abs_max": 14.2890625,
          "mean_abs": 0.4005112004364896
        },
        {
          "length": 294912,
          "sha256": "3614d565016e0113bbd8ed5c50b8a55169e7b2a93a07d273d9a86f6179e444b2",
          "finite": true,
          "abs_max": 8.890625,
          "mean_abs": 0.311771637604276
        },
        {
          "length": 294912,
          "sha256": "c99802ed33b1f91c8c4897af306b61d9832cb44ca7f4151b2eaf32dbf3f8cba4",
          "finite": true,
          "abs_max": 15.1171875,
          "mean_abs": 0.32651124406705395
        }
      ],
      "embeddings": {
        "length": 364544,
        "sha256": "ce3dd211f4f05bf4cbe67ebed9ac8bdb0480a8db219e37f615dc50ee9ff8221c",
        "finite": true,
        "abs_max": 13.7578125,
        "mean_abs": 0.2365949834604405
      },
      "logits": {
        "length": 152680,
        "sha256": "271d900f537bcf13078066efa87f96fb0592e1a07858feb7c2d53f35ea167c5c",
        "finite": true,
        "abs_max": 23.78125,
        "mean_abs": 5.23522964207905
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.78125,
      "hidden": {
        "length": 2048,
        "sha256": "4cb90ae5fd4f8305c72bd2c5d92cd8d78b03ca10b27e23fad39b0a49f18f2802",
        "finite": true,
        "abs_max": 329.25,
        "mean_abs": 82.1782693862915
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 178,
          "past_len": 0,
          "mask_len": 178,
          "embeddings": {
            "length": 364544,
            "sha256": "ce3dd211f4f05bf4cbe67ebed9ac8bdb0480a8db219e37f615dc50ee9ff8221c",
            "finite": true,
            "abs_max": 13.7578125,
            "mean_abs": 0.2365949834604405
          },
          "logits": {
            "length": 152680,
            "sha256": "271d900f537bcf13078066efa87f96fb0592e1a07858feb7c2d53f35ea167c5c",
            "finite": true,
            "abs_max": 23.78125,
            "mean_abs": 5.23522964207905
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.78125,
          "hidden": {
            "length": 2048,
            "sha256": "4cb90ae5fd4f8305c72bd2c5d92cd8d78b03ca10b27e23fad39b0a49f18f2802",
            "finite": true,
            "abs_max": 329.25,
            "mean_abs": 82.1782693862915
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                178,
                128
              ],
              "length": 182272,
              "sha256": "62748a458ffd2259e3db273c6187c284084bb6c1588228c102a473f2604df23a",
              "finite": true,
              "abs_max": 437,
              "mean_abs": 3.8183408043667115
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                178,
                128
              ],
              "length": 182272,
              "sha256": "7f28590426159b0485a82014f1af7866745f94173c0c53a1f292c07555e0190c",
              "finite": true,
              "abs_max": 1.5126953125,
              "mean_abs": 0.07674598944958122
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                178,
                128
              ],
              "length": 182272,
              "sha256": "917ba68bc9a1f5c4fd814fc52171bd9ac76341625207f7fad93d3c804e67a31f",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2303246368756753
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                178,
                128
              ],
              "length": 182272,
              "sha256": "12ff5ce1233642a75b285110582821a31bf7edbf18a31974756a16951c2e41f2",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 0.9806478419504652
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                178,
                128
              ],
              "length": 182272,
              "sha256": "a47476c174e02b4d0be597f9a925b0e0f5375ac73f1f3fd39d58e4e0f56a9b11",
              "finite": true,
              "abs_max": 44.875,
              "mean_abs": 1.374572995264316
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                178,
                128
              ],
              "length": 182272,
              "sha256": "eaa5bcbe9f74e4a669bec11dd29dcebb612f7c440803b2508c21483a0234e49a",
              "finite": true,
              "abs_max": 178.5,
              "mean_abs": 13.964407490193583
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            178,
            128
          ],
          "length": 182272,
          "sha256": "62748a458ffd2259e3db273c6187c284084bb6c1588228c102a473f2604df23a",
          "finite": true,
          "abs_max": 437,
          "mean_abs": 3.8183408043667115
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            178,
            128
          ],
          "length": 182272,
          "sha256": "7f28590426159b0485a82014f1af7866745f94173c0c53a1f292c07555e0190c",
          "finite": true,
          "abs_max": 1.5126953125,
          "mean_abs": 0.07674598944958122
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            178,
            128
          ],
          "length": 182272,
          "sha256": "917ba68bc9a1f5c4fd814fc52171bd9ac76341625207f7fad93d3c804e67a31f",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.2303246368756753
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            178,
            128
          ],
          "length": 182272,
          "sha256": "12ff5ce1233642a75b285110582821a31bf7edbf18a31974756a16951c2e41f2",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 0.9806478419504652
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            178,
            128
          ],
          "length": 182272,
          "sha256": "a47476c174e02b4d0be597f9a925b0e0f5375ac73f1f3fd39d58e4e0f56a9b11",
          "finite": true,
          "abs_max": 44.875,
          "mean_abs": 1.374572995264316
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            178,
            128
          ],
          "length": 182272,
          "sha256": "eaa5bcbe9f74e4a669bec11dd29dcebb612f7c440803b2508c21483a0234e49a",
          "finite": true,
          "abs_max": 178.5,
          "mean_abs": 13.964407490193583
        }
      ]
    },
    {
      "id": "square_1to1_1obj_v3_cuda_single_egpu",
      "case_id": "square_1to1_1obj",
      "contract": "v3",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": true,
      "vision_source": "computed",
      "vision_injected": false,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "require_gpu",
        "provider": "cuda",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": true,
        "strict_ep": true,
        "vision_provider": "cuda",
        "embed_provider": "cuda",
        "decoder_provider": "cuda",
        "mask_provider": "cpu",
        "graph_contract_version": "3",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 179,
      "image_tokens": 144,
      "prefill_chunks": 1,
      "kv_storage_len": 179,
      "attention_mask_lengths": [
        179
      ],
      "prefill_ms": 55.172,
      "vision_finite": true,
      "vision_features": {
        "length": 294912,
        "sha256": "b3168dd15af41eb362a04e3442137676c85318737e39170a7bfb11a81eb2f1bc",
        "finite": true,
        "abs_max": 11.71875,
        "mean_abs": 0.26814364621471515
      },
      "vision_deepstack": [
        {
          "length": 294912,
          "sha256": "e91325ba33003b5c82a7d06bc481be83308fd3d555a9ff9d09e50815f1b57ac3",
          "finite": true,
          "abs_max": 14.4140625,
          "mean_abs": 0.40440916724279913
        },
        {
          "length": 294912,
          "sha256": "abb9c83793bc58ff6c685249e94b36ad63e27e5560cfd58f6972a28889513422",
          "finite": true,
          "abs_max": 9.5390625,
          "mean_abs": 0.3275014526215172
        },
        {
          "length": 294912,
          "sha256": "5f25e81842586472af08b42ee50df50b2039f8a0c5dc297d3cd5dbe153e00c02",
          "finite": true,
          "abs_max": 17.171875,
          "mean_abs": 0.32720293142220824
        }
      ],
      "embeddings": {
        "length": 366592,
        "sha256": "3c412cb1cbd237b3e1fdb0c4ff237dfa93d2ecb1e99e31c9082257a2081e2eb7",
        "finite": true,
        "abs_max": 11.71875,
        "mean_abs": 0.22032551402382178
      },
      "logits": {
        "length": 152680,
        "sha256": "66ec6894722d1fa0df93afc418cc4d0ee3f6d211c3be90721c7335ad1ef922f9",
        "finite": true,
        "abs_max": 23.71875,
        "mean_abs": 5.156974770977824
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.71875,
      "hidden": {
        "length": 2048,
        "sha256": "2f2c105013f3251f70e59124d0d989a6e74f1667c0b28497d0e83ddbaf095145",
        "finite": true,
        "abs_max": 345.75,
        "mean_abs": 82.21641063690186
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 179,
          "past_len": 0,
          "mask_len": 179,
          "embeddings": {
            "length": 366592,
            "sha256": "3c412cb1cbd237b3e1fdb0c4ff237dfa93d2ecb1e99e31c9082257a2081e2eb7",
            "finite": true,
            "abs_max": 11.71875,
            "mean_abs": 0.22032551402382178
          },
          "logits": {
            "length": 152680,
            "sha256": "66ec6894722d1fa0df93afc418cc4d0ee3f6d211c3be90721c7335ad1ef922f9",
            "finite": true,
            "abs_max": 23.71875,
            "mean_abs": 5.156974770977824
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.71875,
          "hidden": {
            "length": 2048,
            "sha256": "2f2c105013f3251f70e59124d0d989a6e74f1667c0b28497d0e83ddbaf095145",
            "finite": true,
            "abs_max": 345.75,
            "mean_abs": 82.21641063690186
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                179,
                128
              ],
              "length": 183296,
              "sha256": "daf69f877f7d4e0c72dfaa23a65585f90cc42401b95dc1c2ad8cc84926c2b323",
              "finite": true,
              "abs_max": 434,
              "mean_abs": 3.8346925686681304
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                179,
                128
              ],
              "length": 183296,
              "sha256": "83df8c1c456c78220a3ab4597f25dcfebb34bf8b753aa680725d5735ad24530f",
              "finite": true,
              "abs_max": 1.5126953125,
              "mean_abs": 0.07640451131916641
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                179,
                128
              ],
              "length": 183296,
              "sha256": "6006390e4bf4b7b97d79b71b03aa5f2f7618b7c19a22ca29129b2c3117635366",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.219302312922651
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                179,
                128
              ],
              "length": 183296,
              "sha256": "555465cf0ca99a98d70e6c37f408f91c40f2d08f5df01cf32c63e1d2c8bcfc63",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 0.9776061125783843
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                179,
                128
              ],
              "length": 183296,
              "sha256": "a53067533e5077a99e11f6e0cbe0573f8581d00867aa9ee96fd18f41ecd6264c",
              "finite": true,
              "abs_max": 43.28125,
              "mean_abs": 1.3767249027388067
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                179,
                128
              ],
              "length": 183296,
              "sha256": "bac335e1dccfc84fc22008ef785d4a76ff4c7a54563066d666ea578ba94dff68",
              "finite": true,
              "abs_max": 184,
              "mean_abs": 14.69085731015114
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            179,
            128
          ],
          "length": 183296,
          "sha256": "daf69f877f7d4e0c72dfaa23a65585f90cc42401b95dc1c2ad8cc84926c2b323",
          "finite": true,
          "abs_max": 434,
          "mean_abs": 3.8346925686681304
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            179,
            128
          ],
          "length": 183296,
          "sha256": "83df8c1c456c78220a3ab4597f25dcfebb34bf8b753aa680725d5735ad24530f",
          "finite": true,
          "abs_max": 1.5126953125,
          "mean_abs": 0.07640451131916641
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            179,
            128
          ],
          "length": 183296,
          "sha256": "6006390e4bf4b7b97d79b71b03aa5f2f7618b7c19a22ca29129b2c3117635366",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.219302312922651
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            179,
            128
          ],
          "length": 183296,
          "sha256": "555465cf0ca99a98d70e6c37f408f91c40f2d08f5df01cf32c63e1d2c8bcfc63",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 0.9776061125783843
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            179,
            128
          ],
          "length": 183296,
          "sha256": "a53067533e5077a99e11f6e0cbe0573f8581d00867aa9ee96fd18f41ecd6264c",
          "finite": true,
          "abs_max": 43.28125,
          "mean_abs": 1.3767249027388067
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            179,
            128
          ],
          "length": 183296,
          "sha256": "bac335e1dccfc84fc22008ef785d4a76ff4c7a54563066d666ea578ba94dff68",
          "finite": true,
          "abs_max": 184,
          "mean_abs": 14.69085731015114
        }
      ]
    },
    {
      "id": "seg_square_1obj_v3_cuda_single_egpu",
      "case_id": "seg_square_1obj",
      "contract": "v3",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": true,
      "vision_source": "computed",
      "vision_injected": false,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "require_gpu",
        "provider": "cuda",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": true,
        "strict_ep": true,
        "vision_provider": "cuda",
        "embed_provider": "cuda",
        "decoder_provider": "cuda",
        "mask_provider": "cpu",
        "graph_contract_version": "3",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 184,
      "image_tokens": 144,
      "prefill_chunks": 1,
      "kv_storage_len": 184,
      "attention_mask_lengths": [
        184
      ],
      "prefill_ms": 49.385,
      "vision_finite": true,
      "vision_features": {
        "length": 294912,
        "sha256": "b3168dd15af41eb362a04e3442137676c85318737e39170a7bfb11a81eb2f1bc",
        "finite": true,
        "abs_max": 11.71875,
        "mean_abs": 0.26814364621471515
      },
      "vision_deepstack": [
        {
          "length": 294912,
          "sha256": "e91325ba33003b5c82a7d06bc481be83308fd3d555a9ff9d09e50815f1b57ac3",
          "finite": true,
          "abs_max": 14.4140625,
          "mean_abs": 0.40440916724279913
        },
        {
          "length": 294912,
          "sha256": "abb9c83793bc58ff6c685249e94b36ad63e27e5560cfd58f6972a28889513422",
          "finite": true,
          "abs_max": 9.5390625,
          "mean_abs": 0.3275014526215172
        },
        {
          "length": 294912,
          "sha256": "5f25e81842586472af08b42ee50df50b2039f8a0c5dc297d3cd5dbe153e00c02",
          "finite": true,
          "abs_max": 17.171875,
          "mean_abs": 0.32720293142220824
        }
      ],
      "embeddings": {
        "length": 376832,
        "sha256": "17de2617672bd797644ccb0f342e332da0cb67ef32fa6c8b8165f46aa20cf9a2",
        "finite": true,
        "abs_max": 11.71875,
        "mean_abs": 0.21503026612054268
      },
      "logits": {
        "length": 152680,
        "sha256": "1cc31549f590ecd3ccf4a90921372a0d4af3fb18846415e7b721e04a1e18055c",
        "finite": true,
        "abs_max": 23.203125,
        "mean_abs": 5.075733162681329
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.203125,
      "hidden": {
        "length": 2048,
        "sha256": "dfcbbe63b43211c458f502223225582549323eb573d54ca9fdc93f4003068a3f",
        "finite": true,
        "abs_max": 357.5,
        "mean_abs": 80.06438064575195
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 184,
          "past_len": 0,
          "mask_len": 184,
          "embeddings": {
            "length": 376832,
            "sha256": "17de2617672bd797644ccb0f342e332da0cb67ef32fa6c8b8165f46aa20cf9a2",
            "finite": true,
            "abs_max": 11.71875,
            "mean_abs": 0.21503026612054268
          },
          "logits": {
            "length": 152680,
            "sha256": "1cc31549f590ecd3ccf4a90921372a0d4af3fb18846415e7b721e04a1e18055c",
            "finite": true,
            "abs_max": 23.203125,
            "mean_abs": 5.075733162681329
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.203125,
          "hidden": {
            "length": 2048,
            "sha256": "dfcbbe63b43211c458f502223225582549323eb573d54ca9fdc93f4003068a3f",
            "finite": true,
            "abs_max": 357.5,
            "mean_abs": 80.06438064575195
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                184,
                128
              ],
              "length": 188416,
              "sha256": "1f156a315b6382c45c250f7b0a3e476a7bf8a53e2bbce384bfa0556d8fac905d",
              "finite": true,
              "abs_max": 434,
              "mean_abs": 3.808298249694496
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                184,
                128
              ],
              "length": 188416,
              "sha256": "32484ec5de587fb0982bf2ce74daf06340361baf44181ea35e6161eede6cfff7",
              "finite": true,
              "abs_max": 1.5126953125,
              "mean_abs": 0.07663930375976792
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                184,
                128
              ],
              "length": 188416,
              "sha256": "ea3ece87bd875d983b42f4ca6460e43d20ef4c9cbdd37c22e5446f60dd33a0f3",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2226142492268675
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                184,
                128
              ],
              "length": 188416,
              "sha256": "48dce05222b86101c99507607dc8b6bb1bb9317a85c3a11ffc920c367c752413",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 0.9716594393682064
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                184,
                128
              ],
              "length": 188416,
              "sha256": "f6b7909fda03093448e7590cd104549a2a57698ccc3a2a031e92521f9e12a093",
              "finite": true,
              "abs_max": 43.28125,
              "mean_abs": 1.3784942213004916
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                184,
                128
              ],
              "length": 188416,
              "sha256": "9baff30072e5914f6596b03f4151f82d9b48ddcd6f369f57960b4186a6c30100",
              "finite": true,
              "abs_max": 181.625,
              "mean_abs": 14.7249704198374
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            184,
            128
          ],
          "length": 188416,
          "sha256": "1f156a315b6382c45c250f7b0a3e476a7bf8a53e2bbce384bfa0556d8fac905d",
          "finite": true,
          "abs_max": 434,
          "mean_abs": 3.808298249694496
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            184,
            128
          ],
          "length": 188416,
          "sha256": "32484ec5de587fb0982bf2ce74daf06340361baf44181ea35e6161eede6cfff7",
          "finite": true,
          "abs_max": 1.5126953125,
          "mean_abs": 0.07663930375976792
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            184,
            128
          ],
          "length": 188416,
          "sha256": "ea3ece87bd875d983b42f4ca6460e43d20ef4c9cbdd37c22e5446f60dd33a0f3",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.2226142492268675
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            184,
            128
          ],
          "length": 188416,
          "sha256": "48dce05222b86101c99507607dc8b6bb1bb9317a85c3a11ffc920c367c752413",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 0.9716594393682064
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            184,
            128
          ],
          "length": 188416,
          "sha256": "f6b7909fda03093448e7590cd104549a2a57698ccc3a2a031e92521f9e12a093",
          "finite": true,
          "abs_max": 43.28125,
          "mean_abs": 1.3784942213004916
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            184,
            128
          ],
          "length": 188416,
          "sha256": "9baff30072e5914f6596b03f4151f82d9b48ddcd6f369f57960b4186a6c30100",
          "finite": true,
          "abs_max": 181.625,
          "mean_abs": 14.7249704198374
        }
      ]
    },
    {
      "id": "wide_2obj_640x320_v3_cuda_single_egpu",
      "case_id": "wide_2obj_640x320",
      "contract": "v3",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": true,
      "vision_source": "computed",
      "vision_injected": false,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "require_gpu",
        "provider": "cuda",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": true,
        "strict_ep": true,
        "vision_provider": "cuda",
        "embed_provider": "cuda",
        "decoder_provider": "cuda",
        "mask_provider": "cpu",
        "graph_contract_version": "3",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 235,
      "image_tokens": 200,
      "prefill_chunks": 1,
      "kv_storage_len": 235,
      "attention_mask_lengths": [
        235
      ],
      "prefill_ms": 59.247,
      "vision_finite": true,
      "vision_features": {
        "length": 409600,
        "sha256": "eb3648745b7852c6bcbf7740794f5d2abb01cfe0e239a799f83c1ef75b5c5c88",
        "finite": true,
        "abs_max": 12.5625,
        "mean_abs": 0.29330689201990023
      },
      "vision_deepstack": [
        {
          "length": 409600,
          "sha256": "a27d234584b75b34e27c598b7d1174b6ea9f2f8d91c57d8b712c55a2b16c7d78",
          "finite": true,
          "abs_max": 17.015625,
          "mean_abs": 0.3926503052609041
        },
        {
          "length": 409600,
          "sha256": "7ca09370da1619e7691e581bc0125de6402457b19c93c977772de17f8ecf4544",
          "finite": true,
          "abs_max": 8.890625,
          "mean_abs": 0.3364104261898319
        },
        {
          "length": 409600,
          "sha256": "450a7cca4909e12b6c6953c2c21d192b0f7a23b54f4c91c8915b7072ace32a84",
          "finite": true,
          "abs_max": 17.578125,
          "mean_abs": 0.32906359511835037
        }
      ],
      "embeddings": {
        "length": 481280,
        "sha256": "dd953314cc2d00c402ea8cafbc3ef5947077cb21f9f97cd77c6181f2bd59e038",
        "finite": true,
        "abs_max": 12.5625,
        "mean_abs": 0.25313600152904325
      },
      "logits": {
        "length": 152680,
        "sha256": "e4806d5510981fe56ec1bd3995bb296e4ff53daa9bcedb2472efb71fd5c599e3",
        "finite": true,
        "abs_max": 23.671875,
        "mean_abs": 5.093646978878338
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.671875,
      "hidden": {
        "length": 2048,
        "sha256": "2bd517e97f70261bea97c6469c140da5a1b36bc7dd1681a1f7bbc8cebec495f2",
        "finite": true,
        "abs_max": 344.75,
        "mean_abs": 81.20151162147522
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 235,
          "past_len": 0,
          "mask_len": 235,
          "embeddings": {
            "length": 481280,
            "sha256": "dd953314cc2d00c402ea8cafbc3ef5947077cb21f9f97cd77c6181f2bd59e038",
            "finite": true,
            "abs_max": 12.5625,
            "mean_abs": 0.25313600152904325
          },
          "logits": {
            "length": 152680,
            "sha256": "e4806d5510981fe56ec1bd3995bb296e4ff53daa9bcedb2472efb71fd5c599e3",
            "finite": true,
            "abs_max": 23.671875,
            "mean_abs": 5.093646978878338
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.671875,
          "hidden": {
            "length": 2048,
            "sha256": "2bd517e97f70261bea97c6469c140da5a1b36bc7dd1681a1f7bbc8cebec495f2",
            "finite": true,
            "abs_max": 344.75,
            "mean_abs": 81.20151162147522
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "2da78b01efbdcacdeb4ddcbc306d5512f67425ff789436406d75a3dada5edfae",
              "finite": true,
              "abs_max": 439.5,
              "mean_abs": 3.872731809963799
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "2681ecf6c3887d6bcff464d309ea8a387b5ee8111c3ba14fa3a41d5a4f1e9fd6",
              "finite": true,
              "abs_max": 1.5126953125,
              "mean_abs": 0.07693624988921542
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "a9b28968bb81fce2daad3a007e481c10b6733e4adf4c103b2d6e4f6424adbbde",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2477558882342294
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "7714f5dc827a8fe54c255511b7710ec1859d0b4aa3c09fd4a46c5c82946eb6ae",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 0.9907649157608444
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "7ef9e48b8d94d2468d49e820c7d3e043014c5adb8338e22fd1af8f7d2bc2f1cf",
              "finite": true,
              "abs_max": 45.15625,
              "mean_abs": 1.382732323032031
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "3035250bf1691c5574daadbb7f7d8449cbc0869564d691d6ca109949df251208",
              "finite": true,
              "abs_max": 177.25,
              "mean_abs": 14.162048832152752
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "2da78b01efbdcacdeb4ddcbc306d5512f67425ff789436406d75a3dada5edfae",
          "finite": true,
          "abs_max": 439.5,
          "mean_abs": 3.872731809963799
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "2681ecf6c3887d6bcff464d309ea8a387b5ee8111c3ba14fa3a41d5a4f1e9fd6",
          "finite": true,
          "abs_max": 1.5126953125,
          "mean_abs": 0.07693624988921542
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "a9b28968bb81fce2daad3a007e481c10b6733e4adf4c103b2d6e4f6424adbbde",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.2477558882342294
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "7714f5dc827a8fe54c255511b7710ec1859d0b4aa3c09fd4a46c5c82946eb6ae",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 0.9907649157608444
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "7ef9e48b8d94d2468d49e820c7d3e043014c5adb8338e22fd1af8f7d2bc2f1cf",
          "finite": true,
          "abs_max": 45.15625,
          "mean_abs": 1.382732323032031
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "3035250bf1691c5574daadbb7f7d8449cbc0869564d691d6ca109949df251208",
          "finite": true,
          "abs_max": 177.25,
          "mean_abs": 14.162048832152752
        }
      ]
    },
    {
      "id": "tall_1obj_320x640_v3_cuda_single_egpu",
      "case_id": "tall_1obj_320x640",
      "contract": "v3",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": true,
      "vision_source": "computed",
      "vision_injected": false,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "require_gpu",
        "provider": "cuda",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": true,
        "strict_ep": true,
        "vision_provider": "cuda",
        "embed_provider": "cuda",
        "decoder_provider": "cuda",
        "mask_provider": "cpu",
        "graph_contract_version": "3",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 235,
      "image_tokens": 200,
      "prefill_chunks": 1,
      "kv_storage_len": 235,
      "attention_mask_lengths": [
        235
      ],
      "prefill_ms": 53.978,
      "vision_finite": true,
      "vision_features": {
        "length": 409600,
        "sha256": "0dca2e59d9c7498bcdd7d76aac82a9cec30916d7f615f36563ae0a764e5521e9",
        "finite": true,
        "abs_max": 12.484375,
        "mean_abs": 0.29499507599932256
      },
      "vision_deepstack": [
        {
          "length": 409600,
          "sha256": "b5c48c616de7ce5ba8b37bca4b74f3117cd5f1da52eea028e35c3b422911ed8f",
          "finite": true,
          "abs_max": 16.03125,
          "mean_abs": 0.408926178967813
        },
        {
          "length": 409600,
          "sha256": "eb27c3bddfc37a13a1869e49727df44410a84f0e5473b140d7d15e1eff1aa938",
          "finite": true,
          "abs_max": 8.5078125,
          "mean_abs": 0.3139669696908095
        },
        {
          "length": 409600,
          "sha256": "dd024391c1feb053f61e0b9ec62ffbe955b7b956a51ea31af2bba75b64ca3fe0",
          "finite": true,
          "abs_max": 16.453125,
          "mean_abs": 0.3317047501160414
        }
      ],
      "embeddings": {
        "length": 481280,
        "sha256": "ee351dfdd9614b62081ed6bfef829b45fccea4846b30cf66a8bdebed4e6beafb",
        "finite": true,
        "abs_max": 12.484375,
        "mean_abs": 0.2545727538519559
      },
      "logits": {
        "length": 152680,
        "sha256": "5b8d193285d8dfcf6eb77fcdcdc117f7cc9ebfa8cdbdecb6f2bc86b1489069ce",
        "finite": true,
        "abs_max": 23.921875,
        "mean_abs": 5.113975595873565
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.921875,
      "hidden": {
        "length": 2048,
        "sha256": "4edf26906aad28738e0b14332b89a2ff0da99d804856f728f330f7c3fc28b2d3",
        "finite": true,
        "abs_max": 342.25,
        "mean_abs": 82.32037734985352
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 235,
          "past_len": 0,
          "mask_len": 235,
          "embeddings": {
            "length": 481280,
            "sha256": "ee351dfdd9614b62081ed6bfef829b45fccea4846b30cf66a8bdebed4e6beafb",
            "finite": true,
            "abs_max": 12.484375,
            "mean_abs": 0.2545727538519559
          },
          "logits": {
            "length": 152680,
            "sha256": "5b8d193285d8dfcf6eb77fcdcdc117f7cc9ebfa8cdbdecb6f2bc86b1489069ce",
            "finite": true,
            "abs_max": 23.921875,
            "mean_abs": 5.113975595873565
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.921875,
          "hidden": {
            "length": 2048,
            "sha256": "4edf26906aad28738e0b14332b89a2ff0da99d804856f728f330f7c3fc28b2d3",
            "finite": true,
            "abs_max": 342.25,
            "mean_abs": 82.32037734985352
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "153272c804c821c6e5a034213a3a759efc44ff61ae95b81df1b53f57f3380ed8",
              "finite": true,
              "abs_max": 432.25,
              "mean_abs": 3.843360217664381
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "8abfcfae21aeef2402475ff1946d4cf08410ee41f1eb027033963ed78857c45e",
              "finite": true,
              "abs_max": 1.5126953125,
              "mean_abs": 0.07607303311691639
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "79a2193386ff0d0598d5a0704f86f009c036398656d7c951fec7c998926e547d",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.21537304087542
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "0d367f5f7799b63df5618b5287ac8397c29881b0ed8877a0018bcda154e65a64",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 0.9514361526836899
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "e7bcb26edf4a209f897ece9f48aca0e5942df0008f560e3ff84713549b673363",
              "finite": true,
              "abs_max": 47.75,
              "mean_abs": 1.3824222945942584
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "e74f086671d184112d0ac265b18595ea2d26f3f496424958061ad3d0fe703193",
              "finite": true,
              "abs_max": 173.5,
              "mean_abs": 14.617477624086623
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "153272c804c821c6e5a034213a3a759efc44ff61ae95b81df1b53f57f3380ed8",
          "finite": true,
          "abs_max": 432.25,
          "mean_abs": 3.843360217664381
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "8abfcfae21aeef2402475ff1946d4cf08410ee41f1eb027033963ed78857c45e",
          "finite": true,
          "abs_max": 1.5126953125,
          "mean_abs": 0.07607303311691639
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "79a2193386ff0d0598d5a0704f86f009c036398656d7c951fec7c998926e547d",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.21537304087542
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "0d367f5f7799b63df5618b5287ac8397c29881b0ed8877a0018bcda154e65a64",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 0.9514361526836899
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "e7bcb26edf4a209f897ece9f48aca0e5942df0008f560e3ff84713549b673363",
          "finite": true,
          "abs_max": 47.75,
          "mean_abs": 1.3824222945942584
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "e74f086671d184112d0ac265b18595ea2d26f3f496424958061ad3d0fe703193",
          "finite": true,
          "abs_max": 173.5,
          "mean_abs": 14.617477624086623
        }
      ]
    },
    {
      "id": "extreme_wide_1024x96_v3_cuda_single_egpu",
      "case_id": "extreme_wide_1024x96",
      "contract": "v3",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": true,
      "vision_source": "computed",
      "vision_injected": false,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "require_gpu",
        "provider": "cuda",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": true,
        "strict_ep": true,
        "vision_provider": "cuda",
        "embed_provider": "cuda",
        "decoder_provider": "cuda",
        "mask_provider": "cpu",
        "graph_contract_version": "3",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 131,
      "image_tokens": 96,
      "prefill_chunks": 1,
      "kv_storage_len": 131,
      "attention_mask_lengths": [
        131
      ],
      "prefill_ms": 42.558,
      "vision_finite": true,
      "vision_features": {
        "length": 196608,
        "sha256": "6834f47b01207f532fe6286d16ac012dc481215b86574b126d04a21b111d011e",
        "finite": true,
        "abs_max": 10.65625,
        "mean_abs": 0.25305825923593755
      },
      "vision_deepstack": [
        {
          "length": 196608,
          "sha256": "4a7f793d71a80aa1dba3e876e77a200be62550c1d18deca7fe1e8969a978c56e",
          "finite": true,
          "abs_max": 14.109375,
          "mean_abs": 0.3426294748833243
        },
        {
          "length": 196608,
          "sha256": "8cef23348cbf55bb2a49ff8a57fe37e57868d762f37a9fbe6f839ccadf08a5c4",
          "finite": true,
          "abs_max": 7.08203125,
          "mean_abs": 0.33432008091858734
        },
        {
          "length": 196608,
          "sha256": "54f7e80d4b17ef787345c296178b8d46eb20f5862267fc8e2b7dad62a16a56b1",
          "finite": true,
          "abs_max": 10.5859375,
          "mean_abs": 0.2997623438953572
        }
      ],
      "embeddings": {
        "length": 268288,
        "sha256": "daecfdad70f07b73092de4eb5981453a532d1795b876212cb0adcaf1d8bbaf04",
        "finite": true,
        "abs_max": 10.65625,
        "mean_abs": 0.1917494262747719
      },
      "logits": {
        "length": 152680,
        "sha256": "0fc38efcd60e82c0ca8e8ad5db9bd05625eed2a6602869aa5d17c6a61d022aad",
        "finite": true,
        "abs_max": 23.390625,
        "mean_abs": 5.280646835460787
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.390625,
      "hidden": {
        "length": 2048,
        "sha256": "43334b3402a3e5911caa01131a9d3b9458302051f2b3d37dd6436a8de13074e6",
        "finite": true,
        "abs_max": 343.25,
        "mean_abs": 81.97896242141724
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 131,
          "past_len": 0,
          "mask_len": 131,
          "embeddings": {
            "length": 268288,
            "sha256": "daecfdad70f07b73092de4eb5981453a532d1795b876212cb0adcaf1d8bbaf04",
            "finite": true,
            "abs_max": 10.65625,
            "mean_abs": 0.1917494262747719
          },
          "logits": {
            "length": 152680,
            "sha256": "0fc38efcd60e82c0ca8e8ad5db9bd05625eed2a6602869aa5d17c6a61d022aad",
            "finite": true,
            "abs_max": 23.390625,
            "mean_abs": 5.280646835460787
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.390625,
          "hidden": {
            "length": 2048,
            "sha256": "43334b3402a3e5911caa01131a9d3b9458302051f2b3d37dd6436a8de13074e6",
            "finite": true,
            "abs_max": 343.25,
            "mean_abs": 81.97896242141724
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                131,
                128
              ],
              "length": 134144,
              "sha256": "37d677078760baabec4c3d9cba46ed3c6a480ab3ad30c45066e495eca2bb936e",
              "finite": true,
              "abs_max": 449.75,
              "mean_abs": 3.8093866337026747
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                131,
                128
              ],
              "length": 134144,
              "sha256": "ccf810f1d9145f8067d7020707fb770730945f766bf58edda0f72b37d2b286d0",
              "finite": true,
              "abs_max": 1.5126953125,
              "mean_abs": 0.07727761007934268
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                131,
                128
              ],
              "length": 134144,
              "sha256": "e841eae1c3a351011cab150b07087e3ebee0b261540c494332c32bdd1693c956",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2282642355092752
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                131,
                128
              ],
              "length": 134144,
              "sha256": "11e7f716810217e74b1f48b8154c7dd1d70f2cb4ce2700d352991a077d907310",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 0.9990081503638066
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                131,
                128
              ],
              "length": 134144,
              "sha256": "fb00f1b471d4265b3a170650ca284e3ce3289ece0131d585cd75a1dffaf43894",
              "finite": true,
              "abs_max": 44.96875,
              "mean_abs": 1.3518866059265475
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                131,
                128
              ],
              "length": 134144,
              "sha256": "2dc3c849467490b87905417bd4b2e052324019f6f2b4a82950f47cf3e4306450",
              "finite": true,
              "abs_max": 174.25,
              "mean_abs": 15.166907741946794
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            131,
            128
          ],
          "length": 134144,
          "sha256": "37d677078760baabec4c3d9cba46ed3c6a480ab3ad30c45066e495eca2bb936e",
          "finite": true,
          "abs_max": 449.75,
          "mean_abs": 3.8093866337026747
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            131,
            128
          ],
          "length": 134144,
          "sha256": "ccf810f1d9145f8067d7020707fb770730945f766bf58edda0f72b37d2b286d0",
          "finite": true,
          "abs_max": 1.5126953125,
          "mean_abs": 0.07727761007934268
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            131,
            128
          ],
          "length": 134144,
          "sha256": "e841eae1c3a351011cab150b07087e3ebee0b261540c494332c32bdd1693c956",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.2282642355092752
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            131,
            128
          ],
          "length": 134144,
          "sha256": "11e7f716810217e74b1f48b8154c7dd1d70f2cb4ce2700d352991a077d907310",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 0.9990081503638066
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            131,
            128
          ],
          "length": 134144,
          "sha256": "fb00f1b471d4265b3a170650ca284e3ce3289ece0131d585cd75a1dffaf43894",
          "finite": true,
          "abs_max": 44.96875,
          "mean_abs": 1.3518866059265475
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            131,
            128
          ],
          "length": 134144,
          "sha256": "2dc3c849467490b87905417bd4b2e052324019f6f2b4a82950f47cf3e4306450",
          "finite": true,
          "abs_max": 174.25,
          "mean_abs": 15.166907741946794
        }
      ]
    },
    {
      "id": "ocr_chinese_512x256_v3_cuda_single_egpu",
      "case_id": "ocr_chinese_512x256",
      "contract": "v3",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": true,
      "vision_source": "computed",
      "vision_injected": false,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "require_gpu",
        "provider": "cuda",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": true,
        "strict_ep": true,
        "vision_provider": "cuda",
        "embed_provider": "cuda",
        "decoder_provider": "cuda",
        "mask_provider": "cpu",
        "graph_contract_version": "3",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 157,
      "image_tokens": 128,
      "prefill_chunks": 1,
      "kv_storage_len": 157,
      "attention_mask_lengths": [
        157
      ],
      "prefill_ms": 41.255,
      "vision_finite": true,
      "vision_features": {
        "length": 262144,
        "sha256": "1b1b6cfad22c43ab0d3488780c04754590140fd963c51dd0317d75a5691df4e3",
        "finite": true,
        "abs_max": 9.4140625,
        "mean_abs": 0.30530647789669274
      },
      "vision_deepstack": [
        {
          "length": 262144,
          "sha256": "f9c59d0aaf4b25d05b8109b6fc6d2dd8c0037245d2964e6c6fb875918fda1ada",
          "finite": true,
          "abs_max": 14.25,
          "mean_abs": 0.358685210683916
        },
        {
          "length": 262144,
          "sha256": "df13c0ec35a66339980fff88b7c9a7ae7c3163105058524da8c4c6becc3a6f09",
          "finite": true,
          "abs_max": 7.40234375,
          "mean_abs": 0.31044720150066496
        },
        {
          "length": 262144,
          "sha256": "31bd64ae10a1cf37ceb21894027888d7931e41b7d3a94dc1d89ce323385a33a5",
          "finite": true,
          "abs_max": 12.2734375,
          "mean_abs": 0.2832073035681333
        }
      ],
      "embeddings": {
        "length": 321536,
        "sha256": "eaea91213f0516533c30ec228692a4685b9ade0fccebc55b0de3c75a8479a54c",
        "finite": true,
        "abs_max": 9.4140625,
        "mean_abs": 0.25316364981532896
      },
      "logits": {
        "length": 152680,
        "sha256": "5b835279e0f7ad0c51445b7ec413502e76668ffdb91c984640b787466b15c767",
        "finite": true,
        "abs_max": 22.140625,
        "mean_abs": 5.578964203959958
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 22.140625,
      "hidden": {
        "length": 2048,
        "sha256": "5ae734997f3273c8e4a4069caa06d52e7021c933930f7187c636cc7aa468fbda",
        "finite": true,
        "abs_max": 293,
        "mean_abs": 79.94662523269653
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 157,
          "past_len": 0,
          "mask_len": 157,
          "embeddings": {
            "length": 321536,
            "sha256": "eaea91213f0516533c30ec228692a4685b9ade0fccebc55b0de3c75a8479a54c",
            "finite": true,
            "abs_max": 9.4140625,
            "mean_abs": 0.25316364981532896
          },
          "logits": {
            "length": 152680,
            "sha256": "5b835279e0f7ad0c51445b7ec413502e76668ffdb91c984640b787466b15c767",
            "finite": true,
            "abs_max": 22.140625,
            "mean_abs": 5.578964203959958
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 22.140625,
          "hidden": {
            "length": 2048,
            "sha256": "5ae734997f3273c8e4a4069caa06d52e7021c933930f7187c636cc7aa468fbda",
            "finite": true,
            "abs_max": 293,
            "mean_abs": 79.94662523269653
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                157,
                128
              ],
              "length": 160768,
              "sha256": "c313fbdc6f8b720be2282d4d4a298826f50eb88ffae1b0d0331308b41d84b9f7",
              "finite": true,
              "abs_max": 445.5,
              "mean_abs": 3.8631735207890396
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                157,
                128
              ],
              "length": 160768,
              "sha256": "30597331d03a78c67e57976254bc570cf4145c727a53819434f5b08ca25f006e",
              "finite": true,
              "abs_max": 1.5126953125,
              "mean_abs": 0.07989813655742391
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                157,
                128
              ],
              "length": 160768,
              "sha256": "59b8c48c7560b83e12dde2fc282023b00fcc4b9a123d81a4f6630653f07f7c3f",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.239112974235352
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                157,
                128
              ],
              "length": 160768,
              "sha256": "67b254c4cd90c8d3d2b36b403c9a8e12f5fc06d79931293d3602557896e1d605",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.0405631963546227
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                157,
                128
              ],
              "length": 160768,
              "sha256": "372e77a283304421a478842cc6a0d98f7e9696a417097872c9264f2b388689a2",
              "finite": true,
              "abs_max": 41.59375,
              "mean_abs": 1.3645126291485443
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                157,
                128
              ],
              "length": 160768,
              "sha256": "9a85263f2fe1cd23b530512968fc7d0f1388768c59a123ee7fc7accd1ae9f198",
              "finite": true,
              "abs_max": 164.875,
              "mean_abs": 14.274415713146174
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            157,
            128
          ],
          "length": 160768,
          "sha256": "c313fbdc6f8b720be2282d4d4a298826f50eb88ffae1b0d0331308b41d84b9f7",
          "finite": true,
          "abs_max": 445.5,
          "mean_abs": 3.8631735207890396
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            157,
            128
          ],
          "length": 160768,
          "sha256": "30597331d03a78c67e57976254bc570cf4145c727a53819434f5b08ca25f006e",
          "finite": true,
          "abs_max": 1.5126953125,
          "mean_abs": 0.07989813655742391
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            157,
            128
          ],
          "length": 160768,
          "sha256": "59b8c48c7560b83e12dde2fc282023b00fcc4b9a123d81a4f6630653f07f7c3f",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.239112974235352
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            157,
            128
          ],
          "length": 160768,
          "sha256": "67b254c4cd90c8d3d2b36b403c9a8e12f5fc06d79931293d3602557896e1d605",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 1.0405631963546227
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            157,
            128
          ],
          "length": 160768,
          "sha256": "372e77a283304421a478842cc6a0d98f7e9696a417097872c9264f2b388689a2",
          "finite": true,
          "abs_max": 41.59375,
          "mean_abs": 1.3645126291485443
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            157,
            128
          ],
          "length": 160768,
          "sha256": "9a85263f2fe1cd23b530512968fc7d0f1388768c59a123ee7fc7accd1ae9f198",
          "finite": true,
          "abs_max": 164.875,
          "mean_abs": 14.274415713146174
        }
      ]
    },
    {
      "id": "blank_empty_320x192_v3_cuda_single_egpu",
      "case_id": "blank_empty_320x192",
      "contract": "v3",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": true,
      "vision_source": "computed",
      "vision_injected": false,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "require_gpu",
        "provider": "cuda",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": true,
        "strict_ep": true,
        "vision_provider": "cuda",
        "embed_provider": "cuda",
        "decoder_provider": "cuda",
        "mask_provider": "cpu",
        "graph_contract_version": "3",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 95,
      "image_tokens": 60,
      "prefill_chunks": 1,
      "kv_storage_len": 95,
      "attention_mask_lengths": [
        95
      ],
      "prefill_ms": 39.399,
      "vision_finite": true,
      "vision_features": {
        "length": 122880,
        "sha256": "05793693c9d56812bb27d1df35d9afb8eae5926a58190cd9e07e299e6080a4ff",
        "finite": true,
        "abs_max": 9.9375,
        "mean_abs": 0.23335737565018158
      },
      "vision_deepstack": [
        {
          "length": 122880,
          "sha256": "21f842b9e369aa58d7e58aca28b7448f87289bd28e92c5d71e462d9522c9e517",
          "finite": true,
          "abs_max": 11.3203125,
          "mean_abs": 0.36617916915323195
        },
        {
          "length": 122880,
          "sha256": "c00f01a879289650ad133c983011febf55a20dd17a79fa1ef5e5442aa693102e",
          "finite": true,
          "abs_max": 5.18359375,
          "mean_abs": 0.36300245130162995
        },
        {
          "length": 122880,
          "sha256": "c8e67af4093545b1aae8fa6499c11137b28be8722400ad42dd69a23b3e41f8d8",
          "finite": true,
          "abs_max": 13.9765625,
          "mean_abs": 0.36032258986282006
        }
      ],
      "embeddings": {
        "length": 194560,
        "sha256": "24fd4464f47a800491d5fb870057b4d13cd55943406733032ba85a6a42f0fcf8",
        "finite": true,
        "abs_max": 9.9375,
        "mean_abs": 0.15607394204585273
      },
      "logits": {
        "length": 152680,
        "sha256": "04dc1b4cb847f362152e7cbfd4a3a4171851f635d2fa0ae4e387cadef09f2bf7",
        "finite": true,
        "abs_max": 23.40625,
        "mean_abs": 5.288996448297759
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.40625,
      "hidden": {
        "length": 2048,
        "sha256": "172f23dcbb1d40d46c928543d033881963cebec6475e4583e7b504680f13e068",
        "finite": true,
        "abs_max": 324.25,
        "mean_abs": 81.5765495300293
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 95,
          "past_len": 0,
          "mask_len": 95,
          "embeddings": {
            "length": 194560,
            "sha256": "24fd4464f47a800491d5fb870057b4d13cd55943406733032ba85a6a42f0fcf8",
            "finite": true,
            "abs_max": 9.9375,
            "mean_abs": 0.15607394204585273
          },
          "logits": {
            "length": 152680,
            "sha256": "04dc1b4cb847f362152e7cbfd4a3a4171851f635d2fa0ae4e387cadef09f2bf7",
            "finite": true,
            "abs_max": 23.40625,
            "mean_abs": 5.288996448297759
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.40625,
          "hidden": {
            "length": 2048,
            "sha256": "172f23dcbb1d40d46c928543d033881963cebec6475e4583e7b504680f13e068",
            "finite": true,
            "abs_max": 324.25,
            "mean_abs": 81.5765495300293
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                95,
                128
              ],
              "length": 97280,
              "sha256": "dd855db2af86148bf069f32647099db3a52cc0abc9e045dcf146d67e0548a23b",
              "finite": true,
              "abs_max": 438.5,
              "mean_abs": 3.6745991814979595
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                95,
                128
              ],
              "length": 97280,
              "sha256": "e19cbacf8c3fd982e35c5ee402fac53c7553ac98218b290c9fcdcdeec53cdaa3",
              "finite": true,
              "abs_max": 1.5126953125,
              "mean_abs": 0.07908572362870664
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                95,
                128
              ],
              "length": 97280,
              "sha256": "3a939d9dba307748ad212f78cd684c050c815f820d521a323cc9e3f2bf8142db",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2271171338010678
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                95,
                128
              ],
              "length": 97280,
              "sha256": "f597c2342b7c163ea690c0c72637f0aefec7d8f33b75fbd129a74570961c3587",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.0197421704780458
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                95,
                128
              ],
              "length": 97280,
              "sha256": "266aaec9afbef65c82597acf3ba15542e5d5227eda6fd2f557d69d95bbb21e42",
              "finite": true,
              "abs_max": 40.78125,
              "mean_abs": 1.3361991434609273
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                95,
                128
              ],
              "length": 97280,
              "sha256": "75e4f5c5e0f378e5a10c0d1c2f4f426913ef507d72d3d875e7d8c403bb55418c",
              "finite": true,
              "abs_max": 183.25,
              "mean_abs": 15.116236248260707
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            95,
            128
          ],
          "length": 97280,
          "sha256": "dd855db2af86148bf069f32647099db3a52cc0abc9e045dcf146d67e0548a23b",
          "finite": true,
          "abs_max": 438.5,
          "mean_abs": 3.6745991814979595
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            95,
            128
          ],
          "length": 97280,
          "sha256": "e19cbacf8c3fd982e35c5ee402fac53c7553ac98218b290c9fcdcdeec53cdaa3",
          "finite": true,
          "abs_max": 1.5126953125,
          "mean_abs": 0.07908572362870664
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            95,
            128
          ],
          "length": 97280,
          "sha256": "3a939d9dba307748ad212f78cd684c050c815f820d521a323cc9e3f2bf8142db",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.2271171338010678
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            95,
            128
          ],
          "length": 97280,
          "sha256": "f597c2342b7c163ea690c0c72637f0aefec7d8f33b75fbd129a74570961c3587",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 1.0197421704780458
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            95,
            128
          ],
          "length": 97280,
          "sha256": "266aaec9afbef65c82597acf3ba15542e5d5227eda6fd2f557d69d95bbb21e42",
          "finite": true,
          "abs_max": 40.78125,
          "mean_abs": 1.3361991434609273
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            95,
            128
          ],
          "length": 97280,
          "sha256": "75e4f5c5e0f378e5a10c0d1c2f4f426913ef507d72d3d875e7d8c403bb55418c",
          "finite": true,
          "abs_max": 183.25,
          "mean_abs": 15.116236248260707
        }
      ]
    },
    {
      "id": "multi_5obj_480x480_v3_cuda_single_egpu",
      "case_id": "multi_5obj_480x480",
      "contract": "v3",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": true,
      "vision_source": "computed",
      "vision_injected": false,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "require_gpu",
        "provider": "cuda",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": true,
        "strict_ep": true,
        "vision_provider": "cuda",
        "embed_provider": "cuda",
        "decoder_provider": "cuda",
        "mask_provider": "cpu",
        "graph_contract_version": "3",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 260,
      "image_tokens": 225,
      "prefill_chunks": 1,
      "kv_storage_len": 260,
      "attention_mask_lengths": [
        260
      ],
      "prefill_ms": 58.56,
      "vision_finite": true,
      "vision_features": {
        "length": 460800,
        "sha256": "59e8e4f390bff25fe8be4e94ea086a9923d79c19e9fef4b8b40be89bad49dade",
        "finite": true,
        "abs_max": 13.734375,
        "mean_abs": 0.3066906431925276
      },
      "vision_deepstack": [
        {
          "length": 460800,
          "sha256": "fb72c398c934d0143cbb452a5cf9c1df72c971687ccba05fe9d82b0b0f814531",
          "finite": true,
          "abs_max": 16.921875,
          "mean_abs": 0.40947219054162914
        },
        {
          "length": 460800,
          "sha256": "465330e23a0f6aac0e7f16cd767b15faa6d99e521e412be3d7677388965932a3",
          "finite": true,
          "abs_max": 8.2734375,
          "mean_abs": 0.34627151348317664
        },
        {
          "length": 460800,
          "sha256": "fc4f6391bda976db4030d65db1ec969e4eb7a0b585db864014ce53ea85b26960",
          "finite": true,
          "abs_max": 15.0390625,
          "mean_abs": 0.31305673855162847
        }
      ],
      "embeddings": {
        "length": 532480,
        "sha256": "a3014c99110df5a49bb932fcb45dafc0531f490a45f43c68e3668445b484aa18",
        "finite": true,
        "abs_max": 13.734375,
        "mean_abs": 0.26858067951409165
      },
      "logits": {
        "length": 152680,
        "sha256": "110c48e58ab2b7c6946f0d1055f43a41b8c4b88743089ed66d49b7c568d09e95",
        "finite": true,
        "abs_max": 23.71875,
        "mean_abs": 5.147915146074153
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.71875,
      "hidden": {
        "length": 2048,
        "sha256": "bd739b421eaaaff28464bcb436912e07377b18d468b6e78b614f0eebe4da0f1b",
        "finite": true,
        "abs_max": 352.5,
        "mean_abs": 82.24273109436035
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 260,
          "past_len": 0,
          "mask_len": 260,
          "embeddings": {
            "length": 532480,
            "sha256": "a3014c99110df5a49bb932fcb45dafc0531f490a45f43c68e3668445b484aa18",
            "finite": true,
            "abs_max": 13.734375,
            "mean_abs": 0.26858067951409165
          },
          "logits": {
            "length": 152680,
            "sha256": "110c48e58ab2b7c6946f0d1055f43a41b8c4b88743089ed66d49b7c568d09e95",
            "finite": true,
            "abs_max": 23.71875,
            "mean_abs": 5.147915146074153
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.71875,
          "hidden": {
            "length": 2048,
            "sha256": "bd739b421eaaaff28464bcb436912e07377b18d468b6e78b614f0eebe4da0f1b",
            "finite": true,
            "abs_max": 352.5,
            "mean_abs": 82.24273109436035
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                260,
                128
              ],
              "length": 266240,
              "sha256": "b7f377484820fdbe2f54d91802a66ced2e449247856a179d812ab13289643003",
              "finite": true,
              "abs_max": 437.75,
              "mean_abs": 3.898064845493466
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                260,
                128
              ],
              "length": 266240,
              "sha256": "c347eefd3b1989bf0e5f1310b699159166be34e462133de6b58510816177fefa",
              "finite": true,
              "abs_max": 1.5126953125,
              "mean_abs": 0.07694302578568638
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                260,
                128
              ],
              "length": 266240,
              "sha256": "ff387481970486586e9fe6480d51357725c766ae5ee6b406eec75e9e11bbdbe0",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2527275565633318
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                260,
                128
              ],
              "length": 266240,
              "sha256": "d244788ca7cc003404e4a8e1f4c5bfcf893eeb6bb032b29cc247ddee2a4311da",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.0134434469742701
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                260,
                128
              ],
              "length": 266240,
              "sha256": "5b8957c081b09a3fe104c79d6899de259720fb7dd99fda992867c6fde38a4d44",
              "finite": true,
              "abs_max": 45.53125,
              "mean_abs": 1.3917027796358945
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                260,
                128
              ],
              "length": 266240,
              "sha256": "7763c5becd8893c8b2c5d9ad6d5ba384d268e32032fcdc9f68a0a82836b61385",
              "finite": true,
              "abs_max": 173.75,
              "mean_abs": 14.18273450213668
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            260,
            128
          ],
          "length": 266240,
          "sha256": "b7f377484820fdbe2f54d91802a66ced2e449247856a179d812ab13289643003",
          "finite": true,
          "abs_max": 437.75,
          "mean_abs": 3.898064845493466
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            260,
            128
          ],
          "length": 266240,
          "sha256": "c347eefd3b1989bf0e5f1310b699159166be34e462133de6b58510816177fefa",
          "finite": true,
          "abs_max": 1.5126953125,
          "mean_abs": 0.07694302578568638
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            260,
            128
          ],
          "length": 266240,
          "sha256": "ff387481970486586e9fe6480d51357725c766ae5ee6b406eec75e9e11bbdbe0",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.2527275565633318
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            260,
            128
          ],
          "length": 266240,
          "sha256": "d244788ca7cc003404e4a8e1f4c5bfcf893eeb6bb032b29cc247ddee2a4311da",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 1.0134434469742701
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            260,
            128
          ],
          "length": 266240,
          "sha256": "5b8957c081b09a3fe104c79d6899de259720fb7dd99fda992867c6fde38a4d44",
          "finite": true,
          "abs_max": 45.53125,
          "mean_abs": 1.3917027796358945
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            260,
            128
          ],
          "length": 266240,
          "sha256": "7763c5becd8893c8b2c5d9ad6d5ba384d268e32032fcdc9f68a0a82836b61385",
          "finite": true,
          "abs_max": 173.75,
          "mean_abs": 14.18273450213668
        }
      ]
    },
    {
      "id": "no_match_unicorn_384x384_v3_cuda_single_egpu",
      "case_id": "no_match_unicorn_384x384",
      "contract": "v3",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": true,
      "vision_source": "computed",
      "vision_injected": false,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "require_gpu",
        "provider": "cuda",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": true,
        "strict_ep": true,
        "vision_provider": "cuda",
        "embed_provider": "cuda",
        "decoder_provider": "cuda",
        "mask_provider": "cpu",
        "graph_contract_version": "3",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 178,
      "image_tokens": 144,
      "prefill_chunks": 1,
      "kv_storage_len": 178,
      "attention_mask_lengths": [
        178
      ],
      "prefill_ms": 50.859,
      "vision_finite": true,
      "vision_features": {
        "length": 294912,
        "sha256": "99ba8bc4e41bee5603b8f4d6bf2946292b259fff2334c7a94041ab6ebecf92c2",
        "finite": true,
        "abs_max": 13.7578125,
        "mean_abs": 0.28689425993979967
      },
      "vision_deepstack": [
        {
          "length": 294912,
          "sha256": "200f8786c07bec0c7e8d4627b20773e896791f90c87aab07040d8347e446002b",
          "finite": true,
          "abs_max": 14.2890625,
          "mean_abs": 0.4005112004364896
        },
        {
          "length": 294912,
          "sha256": "3614d565016e0113bbd8ed5c50b8a55169e7b2a93a07d273d9a86f6179e444b2",
          "finite": true,
          "abs_max": 8.890625,
          "mean_abs": 0.311771637604276
        },
        {
          "length": 294912,
          "sha256": "c99802ed33b1f91c8c4897af306b61d9832cb44ca7f4151b2eaf32dbf3f8cba4",
          "finite": true,
          "abs_max": 15.1171875,
          "mean_abs": 0.32651124406705395
        }
      ],
      "embeddings": {
        "length": 364544,
        "sha256": "ce3dd211f4f05bf4cbe67ebed9ac8bdb0480a8db219e37f615dc50ee9ff8221c",
        "finite": true,
        "abs_max": 13.7578125,
        "mean_abs": 0.2365949834604405
      },
      "logits": {
        "length": 152680,
        "sha256": "271d900f537bcf13078066efa87f96fb0592e1a07858feb7c2d53f35ea167c5c",
        "finite": true,
        "abs_max": 23.78125,
        "mean_abs": 5.23522964207905
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.78125,
      "hidden": {
        "length": 2048,
        "sha256": "4cb90ae5fd4f8305c72bd2c5d92cd8d78b03ca10b27e23fad39b0a49f18f2802",
        "finite": true,
        "abs_max": 329.25,
        "mean_abs": 82.1782693862915
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 178,
          "past_len": 0,
          "mask_len": 178,
          "embeddings": {
            "length": 364544,
            "sha256": "ce3dd211f4f05bf4cbe67ebed9ac8bdb0480a8db219e37f615dc50ee9ff8221c",
            "finite": true,
            "abs_max": 13.7578125,
            "mean_abs": 0.2365949834604405
          },
          "logits": {
            "length": 152680,
            "sha256": "271d900f537bcf13078066efa87f96fb0592e1a07858feb7c2d53f35ea167c5c",
            "finite": true,
            "abs_max": 23.78125,
            "mean_abs": 5.23522964207905
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.78125,
          "hidden": {
            "length": 2048,
            "sha256": "4cb90ae5fd4f8305c72bd2c5d92cd8d78b03ca10b27e23fad39b0a49f18f2802",
            "finite": true,
            "abs_max": 329.25,
            "mean_abs": 82.1782693862915
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                178,
                128
              ],
              "length": 182272,
              "sha256": "62748a458ffd2259e3db273c6187c284084bb6c1588228c102a473f2604df23a",
              "finite": true,
              "abs_max": 437,
              "mean_abs": 3.8183408043667115
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                178,
                128
              ],
              "length": 182272,
              "sha256": "7f28590426159b0485a82014f1af7866745f94173c0c53a1f292c07555e0190c",
              "finite": true,
              "abs_max": 1.5126953125,
              "mean_abs": 0.07674598944958122
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                178,
                128
              ],
              "length": 182272,
              "sha256": "917ba68bc9a1f5c4fd814fc52171bd9ac76341625207f7fad93d3c804e67a31f",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2303246368756753
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                178,
                128
              ],
              "length": 182272,
              "sha256": "12ff5ce1233642a75b285110582821a31bf7edbf18a31974756a16951c2e41f2",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 0.9806478419504652
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                178,
                128
              ],
              "length": 182272,
              "sha256": "a47476c174e02b4d0be597f9a925b0e0f5375ac73f1f3fd39d58e4e0f56a9b11",
              "finite": true,
              "abs_max": 44.875,
              "mean_abs": 1.374572995264316
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                178,
                128
              ],
              "length": 182272,
              "sha256": "eaa5bcbe9f74e4a669bec11dd29dcebb612f7c440803b2508c21483a0234e49a",
              "finite": true,
              "abs_max": 178.5,
              "mean_abs": 13.964407490193583
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            178,
            128
          ],
          "length": 182272,
          "sha256": "62748a458ffd2259e3db273c6187c284084bb6c1588228c102a473f2604df23a",
          "finite": true,
          "abs_max": 437,
          "mean_abs": 3.8183408043667115
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            178,
            128
          ],
          "length": 182272,
          "sha256": "7f28590426159b0485a82014f1af7866745f94173c0c53a1f292c07555e0190c",
          "finite": true,
          "abs_max": 1.5126953125,
          "mean_abs": 0.07674598944958122
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            178,
            128
          ],
          "length": 182272,
          "sha256": "917ba68bc9a1f5c4fd814fc52171bd9ac76341625207f7fad93d3c804e67a31f",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.2303246368756753
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            178,
            128
          ],
          "length": 182272,
          "sha256": "12ff5ce1233642a75b285110582821a31bf7edbf18a31974756a16951c2e41f2",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 0.9806478419504652
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            178,
            128
          ],
          "length": 182272,
          "sha256": "a47476c174e02b4d0be597f9a925b0e0f5375ac73f1f3fd39d58e4e0f56a9b11",
          "finite": true,
          "abs_max": 44.875,
          "mean_abs": 1.374572995264316
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            178,
            128
          ],
          "length": 182272,
          "sha256": "eaa5bcbe9f74e4a669bec11dd29dcebb612f7c440803b2508c21483a0234e49a",
          "finite": true,
          "abs_max": 178.5,
          "mean_abs": 13.964407490193583
        }
      ]
    },
    {
      "id": "square_1to1_1obj_v4_cuda_single_egpu",
      "case_id": "square_1to1_1obj",
      "contract": "v4",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": true,
      "vision_source": "computed",
      "vision_injected": false,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "require_gpu",
        "provider": "cuda",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": true,
        "strict_ep": true,
        "vision_provider": "cuda",
        "embed_provider": "cuda",
        "decoder_provider": "cuda",
        "mask_provider": "cpu",
        "graph_contract_version": "4",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 179,
      "image_tokens": 144,
      "prefill_chunks": 1,
      "kv_storage_len": 179,
      "attention_mask_lengths": [
        179
      ],
      "prefill_ms": 39.2,
      "vision_finite": true,
      "vision_features": {
        "length": 294912,
        "sha256": "b3168dd15af41eb362a04e3442137676c85318737e39170a7bfb11a81eb2f1bc",
        "finite": true,
        "abs_max": 11.71875,
        "mean_abs": 0.26814364621471515
      },
      "vision_deepstack": [
        {
          "length": 294912,
          "sha256": "e91325ba33003b5c82a7d06bc481be83308fd3d555a9ff9d09e50815f1b57ac3",
          "finite": true,
          "abs_max": 14.4140625,
          "mean_abs": 0.40440916724279913
        },
        {
          "length": 294912,
          "sha256": "abb9c83793bc58ff6c685249e94b36ad63e27e5560cfd58f6972a28889513422",
          "finite": true,
          "abs_max": 9.5390625,
          "mean_abs": 0.3275014526215172
        },
        {
          "length": 294912,
          "sha256": "5f25e81842586472af08b42ee50df50b2039f8a0c5dc297d3cd5dbe153e00c02",
          "finite": true,
          "abs_max": 17.171875,
          "mean_abs": 0.32720293142220824
        }
      ],
      "embeddings": {
        "length": 366592,
        "sha256": "3c412cb1cbd237b3e1fdb0c4ff237dfa93d2ecb1e99e31c9082257a2081e2eb7",
        "finite": true,
        "abs_max": 11.71875,
        "mean_abs": 0.22032551402382178
      },
      "logits": {
        "length": 152680,
        "sha256": "66ec6894722d1fa0df93afc418cc4d0ee3f6d211c3be90721c7335ad1ef922f9",
        "finite": true,
        "abs_max": 23.71875,
        "mean_abs": 5.156974770977824
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.71875,
      "hidden": {
        "length": 2048,
        "sha256": "2f2c105013f3251f70e59124d0d989a6e74f1667c0b28497d0e83ddbaf095145",
        "finite": true,
        "abs_max": 345.75,
        "mean_abs": 82.21641063690186
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 179,
          "past_len": 0,
          "mask_len": 179,
          "embeddings": {
            "length": 366592,
            "sha256": "3c412cb1cbd237b3e1fdb0c4ff237dfa93d2ecb1e99e31c9082257a2081e2eb7",
            "finite": true,
            "abs_max": 11.71875,
            "mean_abs": 0.22032551402382178
          },
          "logits": {
            "length": 152680,
            "sha256": "66ec6894722d1fa0df93afc418cc4d0ee3f6d211c3be90721c7335ad1ef922f9",
            "finite": true,
            "abs_max": 23.71875,
            "mean_abs": 5.156974770977824
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.71875,
          "hidden": {
            "length": 2048,
            "sha256": "2f2c105013f3251f70e59124d0d989a6e74f1667c0b28497d0e83ddbaf095145",
            "finite": true,
            "abs_max": 345.75,
            "mean_abs": 82.21641063690186
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                179,
                128
              ],
              "length": 183296,
              "sha256": "daf69f877f7d4e0c72dfaa23a65585f90cc42401b95dc1c2ad8cc84926c2b323",
              "finite": true,
              "abs_max": 434,
              "mean_abs": 3.8346925686681304
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                179,
                128
              ],
              "length": 183296,
              "sha256": "83df8c1c456c78220a3ab4597f25dcfebb34bf8b753aa680725d5735ad24530f",
              "finite": true,
              "abs_max": 1.5126953125,
              "mean_abs": 0.07640451131916641
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                179,
                128
              ],
              "length": 183296,
              "sha256": "6006390e4bf4b7b97d79b71b03aa5f2f7618b7c19a22ca29129b2c3117635366",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.219302312922651
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                179,
                128
              ],
              "length": 183296,
              "sha256": "555465cf0ca99a98d70e6c37f408f91c40f2d08f5df01cf32c63e1d2c8bcfc63",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 0.9776061125783843
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                179,
                128
              ],
              "length": 183296,
              "sha256": "a53067533e5077a99e11f6e0cbe0573f8581d00867aa9ee96fd18f41ecd6264c",
              "finite": true,
              "abs_max": 43.28125,
              "mean_abs": 1.3767249027388067
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                179,
                128
              ],
              "length": 183296,
              "sha256": "bac335e1dccfc84fc22008ef785d4a76ff4c7a54563066d666ea578ba94dff68",
              "finite": true,
              "abs_max": 184,
              "mean_abs": 14.69085731015114
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            179,
            128
          ],
          "length": 183296,
          "sha256": "daf69f877f7d4e0c72dfaa23a65585f90cc42401b95dc1c2ad8cc84926c2b323",
          "finite": true,
          "abs_max": 434,
          "mean_abs": 3.8346925686681304
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            179,
            128
          ],
          "length": 183296,
          "sha256": "83df8c1c456c78220a3ab4597f25dcfebb34bf8b753aa680725d5735ad24530f",
          "finite": true,
          "abs_max": 1.5126953125,
          "mean_abs": 0.07640451131916641
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            179,
            128
          ],
          "length": 183296,
          "sha256": "6006390e4bf4b7b97d79b71b03aa5f2f7618b7c19a22ca29129b2c3117635366",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.219302312922651
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            179,
            128
          ],
          "length": 183296,
          "sha256": "555465cf0ca99a98d70e6c37f408f91c40f2d08f5df01cf32c63e1d2c8bcfc63",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 0.9776061125783843
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            179,
            128
          ],
          "length": 183296,
          "sha256": "a53067533e5077a99e11f6e0cbe0573f8581d00867aa9ee96fd18f41ecd6264c",
          "finite": true,
          "abs_max": 43.28125,
          "mean_abs": 1.3767249027388067
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            179,
            128
          ],
          "length": 183296,
          "sha256": "bac335e1dccfc84fc22008ef785d4a76ff4c7a54563066d666ea578ba94dff68",
          "finite": true,
          "abs_max": 184,
          "mean_abs": 14.69085731015114
        }
      ]
    },
    {
      "id": "seg_square_1obj_v4_cuda_single_egpu",
      "case_id": "seg_square_1obj",
      "contract": "v4",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": true,
      "vision_source": "computed",
      "vision_injected": false,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "require_gpu",
        "provider": "cuda",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": true,
        "strict_ep": true,
        "vision_provider": "cuda",
        "embed_provider": "cuda",
        "decoder_provider": "cuda",
        "mask_provider": "cpu",
        "graph_contract_version": "4",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 184,
      "image_tokens": 144,
      "prefill_chunks": 1,
      "kv_storage_len": 184,
      "attention_mask_lengths": [
        184
      ],
      "prefill_ms": 36.454,
      "vision_finite": true,
      "vision_features": {
        "length": 294912,
        "sha256": "b3168dd15af41eb362a04e3442137676c85318737e39170a7bfb11a81eb2f1bc",
        "finite": true,
        "abs_max": 11.71875,
        "mean_abs": 0.26814364621471515
      },
      "vision_deepstack": [
        {
          "length": 294912,
          "sha256": "e91325ba33003b5c82a7d06bc481be83308fd3d555a9ff9d09e50815f1b57ac3",
          "finite": true,
          "abs_max": 14.4140625,
          "mean_abs": 0.40440916724279913
        },
        {
          "length": 294912,
          "sha256": "abb9c83793bc58ff6c685249e94b36ad63e27e5560cfd58f6972a28889513422",
          "finite": true,
          "abs_max": 9.5390625,
          "mean_abs": 0.3275014526215172
        },
        {
          "length": 294912,
          "sha256": "5f25e81842586472af08b42ee50df50b2039f8a0c5dc297d3cd5dbe153e00c02",
          "finite": true,
          "abs_max": 17.171875,
          "mean_abs": 0.32720293142220824
        }
      ],
      "embeddings": {
        "length": 376832,
        "sha256": "17de2617672bd797644ccb0f342e332da0cb67ef32fa6c8b8165f46aa20cf9a2",
        "finite": true,
        "abs_max": 11.71875,
        "mean_abs": 0.21503026612054268
      },
      "logits": {
        "length": 152680,
        "sha256": "1cc31549f590ecd3ccf4a90921372a0d4af3fb18846415e7b721e04a1e18055c",
        "finite": true,
        "abs_max": 23.203125,
        "mean_abs": 5.075733162681329
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.203125,
      "hidden": {
        "length": 2048,
        "sha256": "dfcbbe63b43211c458f502223225582549323eb573d54ca9fdc93f4003068a3f",
        "finite": true,
        "abs_max": 357.5,
        "mean_abs": 80.06438064575195
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 184,
          "past_len": 0,
          "mask_len": 184,
          "embeddings": {
            "length": 376832,
            "sha256": "17de2617672bd797644ccb0f342e332da0cb67ef32fa6c8b8165f46aa20cf9a2",
            "finite": true,
            "abs_max": 11.71875,
            "mean_abs": 0.21503026612054268
          },
          "logits": {
            "length": 152680,
            "sha256": "1cc31549f590ecd3ccf4a90921372a0d4af3fb18846415e7b721e04a1e18055c",
            "finite": true,
            "abs_max": 23.203125,
            "mean_abs": 5.075733162681329
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.203125,
          "hidden": {
            "length": 2048,
            "sha256": "dfcbbe63b43211c458f502223225582549323eb573d54ca9fdc93f4003068a3f",
            "finite": true,
            "abs_max": 357.5,
            "mean_abs": 80.06438064575195
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                184,
                128
              ],
              "length": 188416,
              "sha256": "1f156a315b6382c45c250f7b0a3e476a7bf8a53e2bbce384bfa0556d8fac905d",
              "finite": true,
              "abs_max": 434,
              "mean_abs": 3.808298249694496
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                184,
                128
              ],
              "length": 188416,
              "sha256": "32484ec5de587fb0982bf2ce74daf06340361baf44181ea35e6161eede6cfff7",
              "finite": true,
              "abs_max": 1.5126953125,
              "mean_abs": 0.07663930375976792
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                184,
                128
              ],
              "length": 188416,
              "sha256": "ea3ece87bd875d983b42f4ca6460e43d20ef4c9cbdd37c22e5446f60dd33a0f3",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2226142492268675
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                184,
                128
              ],
              "length": 188416,
              "sha256": "48dce05222b86101c99507607dc8b6bb1bb9317a85c3a11ffc920c367c752413",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 0.9716594393682064
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                184,
                128
              ],
              "length": 188416,
              "sha256": "f6b7909fda03093448e7590cd104549a2a57698ccc3a2a031e92521f9e12a093",
              "finite": true,
              "abs_max": 43.28125,
              "mean_abs": 1.3784942213004916
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                184,
                128
              ],
              "length": 188416,
              "sha256": "9baff30072e5914f6596b03f4151f82d9b48ddcd6f369f57960b4186a6c30100",
              "finite": true,
              "abs_max": 181.625,
              "mean_abs": 14.7249704198374
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            184,
            128
          ],
          "length": 188416,
          "sha256": "1f156a315b6382c45c250f7b0a3e476a7bf8a53e2bbce384bfa0556d8fac905d",
          "finite": true,
          "abs_max": 434,
          "mean_abs": 3.808298249694496
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            184,
            128
          ],
          "length": 188416,
          "sha256": "32484ec5de587fb0982bf2ce74daf06340361baf44181ea35e6161eede6cfff7",
          "finite": true,
          "abs_max": 1.5126953125,
          "mean_abs": 0.07663930375976792
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            184,
            128
          ],
          "length": 188416,
          "sha256": "ea3ece87bd875d983b42f4ca6460e43d20ef4c9cbdd37c22e5446f60dd33a0f3",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.2226142492268675
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            184,
            128
          ],
          "length": 188416,
          "sha256": "48dce05222b86101c99507607dc8b6bb1bb9317a85c3a11ffc920c367c752413",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 0.9716594393682064
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            184,
            128
          ],
          "length": 188416,
          "sha256": "f6b7909fda03093448e7590cd104549a2a57698ccc3a2a031e92521f9e12a093",
          "finite": true,
          "abs_max": 43.28125,
          "mean_abs": 1.3784942213004916
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            184,
            128
          ],
          "length": 188416,
          "sha256": "9baff30072e5914f6596b03f4151f82d9b48ddcd6f369f57960b4186a6c30100",
          "finite": true,
          "abs_max": 181.625,
          "mean_abs": 14.7249704198374
        }
      ]
    },
    {
      "id": "wide_2obj_640x320_v4_cuda_single_egpu",
      "case_id": "wide_2obj_640x320",
      "contract": "v4",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": true,
      "vision_source": "computed",
      "vision_injected": false,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "require_gpu",
        "provider": "cuda",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": true,
        "strict_ep": true,
        "vision_provider": "cuda",
        "embed_provider": "cuda",
        "decoder_provider": "cuda",
        "mask_provider": "cpu",
        "graph_contract_version": "4",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 235,
      "image_tokens": 200,
      "prefill_chunks": 1,
      "kv_storage_len": 235,
      "attention_mask_lengths": [
        235
      ],
      "prefill_ms": 47.026,
      "vision_finite": true,
      "vision_features": {
        "length": 409600,
        "sha256": "eb3648745b7852c6bcbf7740794f5d2abb01cfe0e239a799f83c1ef75b5c5c88",
        "finite": true,
        "abs_max": 12.5625,
        "mean_abs": 0.29330689201990023
      },
      "vision_deepstack": [
        {
          "length": 409600,
          "sha256": "a27d234584b75b34e27c598b7d1174b6ea9f2f8d91c57d8b712c55a2b16c7d78",
          "finite": true,
          "abs_max": 17.015625,
          "mean_abs": 0.3926503052609041
        },
        {
          "length": 409600,
          "sha256": "7ca09370da1619e7691e581bc0125de6402457b19c93c977772de17f8ecf4544",
          "finite": true,
          "abs_max": 8.890625,
          "mean_abs": 0.3364104261898319
        },
        {
          "length": 409600,
          "sha256": "450a7cca4909e12b6c6953c2c21d192b0f7a23b54f4c91c8915b7072ace32a84",
          "finite": true,
          "abs_max": 17.578125,
          "mean_abs": 0.32906359511835037
        }
      ],
      "embeddings": {
        "length": 481280,
        "sha256": "dd953314cc2d00c402ea8cafbc3ef5947077cb21f9f97cd77c6181f2bd59e038",
        "finite": true,
        "abs_max": 12.5625,
        "mean_abs": 0.25313600152904325
      },
      "logits": {
        "length": 152680,
        "sha256": "e4806d5510981fe56ec1bd3995bb296e4ff53daa9bcedb2472efb71fd5c599e3",
        "finite": true,
        "abs_max": 23.671875,
        "mean_abs": 5.093646978878338
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.671875,
      "hidden": {
        "length": 2048,
        "sha256": "2bd517e97f70261bea97c6469c140da5a1b36bc7dd1681a1f7bbc8cebec495f2",
        "finite": true,
        "abs_max": 344.75,
        "mean_abs": 81.20151162147522
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 235,
          "past_len": 0,
          "mask_len": 235,
          "embeddings": {
            "length": 481280,
            "sha256": "dd953314cc2d00c402ea8cafbc3ef5947077cb21f9f97cd77c6181f2bd59e038",
            "finite": true,
            "abs_max": 12.5625,
            "mean_abs": 0.25313600152904325
          },
          "logits": {
            "length": 152680,
            "sha256": "e4806d5510981fe56ec1bd3995bb296e4ff53daa9bcedb2472efb71fd5c599e3",
            "finite": true,
            "abs_max": 23.671875,
            "mean_abs": 5.093646978878338
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.671875,
          "hidden": {
            "length": 2048,
            "sha256": "2bd517e97f70261bea97c6469c140da5a1b36bc7dd1681a1f7bbc8cebec495f2",
            "finite": true,
            "abs_max": 344.75,
            "mean_abs": 81.20151162147522
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "2da78b01efbdcacdeb4ddcbc306d5512f67425ff789436406d75a3dada5edfae",
              "finite": true,
              "abs_max": 439.5,
              "mean_abs": 3.872731809963799
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "2681ecf6c3887d6bcff464d309ea8a387b5ee8111c3ba14fa3a41d5a4f1e9fd6",
              "finite": true,
              "abs_max": 1.5126953125,
              "mean_abs": 0.07693624988921542
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "a9b28968bb81fce2daad3a007e481c10b6733e4adf4c103b2d6e4f6424adbbde",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2477558882342294
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "7714f5dc827a8fe54c255511b7710ec1859d0b4aa3c09fd4a46c5c82946eb6ae",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 0.9907649157608444
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "7ef9e48b8d94d2468d49e820c7d3e043014c5adb8338e22fd1af8f7d2bc2f1cf",
              "finite": true,
              "abs_max": 45.15625,
              "mean_abs": 1.382732323032031
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "3035250bf1691c5574daadbb7f7d8449cbc0869564d691d6ca109949df251208",
              "finite": true,
              "abs_max": 177.25,
              "mean_abs": 14.162048832152752
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "2da78b01efbdcacdeb4ddcbc306d5512f67425ff789436406d75a3dada5edfae",
          "finite": true,
          "abs_max": 439.5,
          "mean_abs": 3.872731809963799
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "2681ecf6c3887d6bcff464d309ea8a387b5ee8111c3ba14fa3a41d5a4f1e9fd6",
          "finite": true,
          "abs_max": 1.5126953125,
          "mean_abs": 0.07693624988921542
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "a9b28968bb81fce2daad3a007e481c10b6733e4adf4c103b2d6e4f6424adbbde",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.2477558882342294
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "7714f5dc827a8fe54c255511b7710ec1859d0b4aa3c09fd4a46c5c82946eb6ae",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 0.9907649157608444
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "7ef9e48b8d94d2468d49e820c7d3e043014c5adb8338e22fd1af8f7d2bc2f1cf",
          "finite": true,
          "abs_max": 45.15625,
          "mean_abs": 1.382732323032031
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "3035250bf1691c5574daadbb7f7d8449cbc0869564d691d6ca109949df251208",
          "finite": true,
          "abs_max": 177.25,
          "mean_abs": 14.162048832152752
        }
      ]
    },
    {
      "id": "tall_1obj_320x640_v4_cuda_single_egpu",
      "case_id": "tall_1obj_320x640",
      "contract": "v4",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": true,
      "vision_source": "computed",
      "vision_injected": false,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "require_gpu",
        "provider": "cuda",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": true,
        "strict_ep": true,
        "vision_provider": "cuda",
        "embed_provider": "cuda",
        "decoder_provider": "cuda",
        "mask_provider": "cpu",
        "graph_contract_version": "4",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 235,
      "image_tokens": 200,
      "prefill_chunks": 1,
      "kv_storage_len": 235,
      "attention_mask_lengths": [
        235
      ],
      "prefill_ms": 41.215,
      "vision_finite": true,
      "vision_features": {
        "length": 409600,
        "sha256": "0dca2e59d9c7498bcdd7d76aac82a9cec30916d7f615f36563ae0a764e5521e9",
        "finite": true,
        "abs_max": 12.484375,
        "mean_abs": 0.29499507599932256
      },
      "vision_deepstack": [
        {
          "length": 409600,
          "sha256": "b5c48c616de7ce5ba8b37bca4b74f3117cd5f1da52eea028e35c3b422911ed8f",
          "finite": true,
          "abs_max": 16.03125,
          "mean_abs": 0.408926178967813
        },
        {
          "length": 409600,
          "sha256": "eb27c3bddfc37a13a1869e49727df44410a84f0e5473b140d7d15e1eff1aa938",
          "finite": true,
          "abs_max": 8.5078125,
          "mean_abs": 0.3139669696908095
        },
        {
          "length": 409600,
          "sha256": "dd024391c1feb053f61e0b9ec62ffbe955b7b956a51ea31af2bba75b64ca3fe0",
          "finite": true,
          "abs_max": 16.453125,
          "mean_abs": 0.3317047501160414
        }
      ],
      "embeddings": {
        "length": 481280,
        "sha256": "ee351dfdd9614b62081ed6bfef829b45fccea4846b30cf66a8bdebed4e6beafb",
        "finite": true,
        "abs_max": 12.484375,
        "mean_abs": 0.2545727538519559
      },
      "logits": {
        "length": 152680,
        "sha256": "5b8d193285d8dfcf6eb77fcdcdc117f7cc9ebfa8cdbdecb6f2bc86b1489069ce",
        "finite": true,
        "abs_max": 23.921875,
        "mean_abs": 5.113975595873565
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.921875,
      "hidden": {
        "length": 2048,
        "sha256": "4edf26906aad28738e0b14332b89a2ff0da99d804856f728f330f7c3fc28b2d3",
        "finite": true,
        "abs_max": 342.25,
        "mean_abs": 82.32037734985352
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 235,
          "past_len": 0,
          "mask_len": 235,
          "embeddings": {
            "length": 481280,
            "sha256": "ee351dfdd9614b62081ed6bfef829b45fccea4846b30cf66a8bdebed4e6beafb",
            "finite": true,
            "abs_max": 12.484375,
            "mean_abs": 0.2545727538519559
          },
          "logits": {
            "length": 152680,
            "sha256": "5b8d193285d8dfcf6eb77fcdcdc117f7cc9ebfa8cdbdecb6f2bc86b1489069ce",
            "finite": true,
            "abs_max": 23.921875,
            "mean_abs": 5.113975595873565
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.921875,
          "hidden": {
            "length": 2048,
            "sha256": "4edf26906aad28738e0b14332b89a2ff0da99d804856f728f330f7c3fc28b2d3",
            "finite": true,
            "abs_max": 342.25,
            "mean_abs": 82.32037734985352
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "153272c804c821c6e5a034213a3a759efc44ff61ae95b81df1b53f57f3380ed8",
              "finite": true,
              "abs_max": 432.25,
              "mean_abs": 3.843360217664381
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "8abfcfae21aeef2402475ff1946d4cf08410ee41f1eb027033963ed78857c45e",
              "finite": true,
              "abs_max": 1.5126953125,
              "mean_abs": 0.07607303311691639
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "79a2193386ff0d0598d5a0704f86f009c036398656d7c951fec7c998926e547d",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.21537304087542
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "0d367f5f7799b63df5618b5287ac8397c29881b0ed8877a0018bcda154e65a64",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 0.9514361526836899
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "e7bcb26edf4a209f897ece9f48aca0e5942df0008f560e3ff84713549b673363",
              "finite": true,
              "abs_max": 47.75,
              "mean_abs": 1.3824222945942584
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "e74f086671d184112d0ac265b18595ea2d26f3f496424958061ad3d0fe703193",
              "finite": true,
              "abs_max": 173.5,
              "mean_abs": 14.617477624086623
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "153272c804c821c6e5a034213a3a759efc44ff61ae95b81df1b53f57f3380ed8",
          "finite": true,
          "abs_max": 432.25,
          "mean_abs": 3.843360217664381
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "8abfcfae21aeef2402475ff1946d4cf08410ee41f1eb027033963ed78857c45e",
          "finite": true,
          "abs_max": 1.5126953125,
          "mean_abs": 0.07607303311691639
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "79a2193386ff0d0598d5a0704f86f009c036398656d7c951fec7c998926e547d",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.21537304087542
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "0d367f5f7799b63df5618b5287ac8397c29881b0ed8877a0018bcda154e65a64",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 0.9514361526836899
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "e7bcb26edf4a209f897ece9f48aca0e5942df0008f560e3ff84713549b673363",
          "finite": true,
          "abs_max": 47.75,
          "mean_abs": 1.3824222945942584
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "e74f086671d184112d0ac265b18595ea2d26f3f496424958061ad3d0fe703193",
          "finite": true,
          "abs_max": 173.5,
          "mean_abs": 14.617477624086623
        }
      ]
    },
    {
      "id": "extreme_wide_1024x96_v4_cuda_single_egpu",
      "case_id": "extreme_wide_1024x96",
      "contract": "v4",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": true,
      "vision_source": "computed",
      "vision_injected": false,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "require_gpu",
        "provider": "cuda",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": true,
        "strict_ep": true,
        "vision_provider": "cuda",
        "embed_provider": "cuda",
        "decoder_provider": "cuda",
        "mask_provider": "cpu",
        "graph_contract_version": "4",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 131,
      "image_tokens": 96,
      "prefill_chunks": 1,
      "kv_storage_len": 131,
      "attention_mask_lengths": [
        131
      ],
      "prefill_ms": 32.706,
      "vision_finite": true,
      "vision_features": {
        "length": 196608,
        "sha256": "6834f47b01207f532fe6286d16ac012dc481215b86574b126d04a21b111d011e",
        "finite": true,
        "abs_max": 10.65625,
        "mean_abs": 0.25305825923593755
      },
      "vision_deepstack": [
        {
          "length": 196608,
          "sha256": "4a7f793d71a80aa1dba3e876e77a200be62550c1d18deca7fe1e8969a978c56e",
          "finite": true,
          "abs_max": 14.109375,
          "mean_abs": 0.3426294748833243
        },
        {
          "length": 196608,
          "sha256": "8cef23348cbf55bb2a49ff8a57fe37e57868d762f37a9fbe6f839ccadf08a5c4",
          "finite": true,
          "abs_max": 7.08203125,
          "mean_abs": 0.33432008091858734
        },
        {
          "length": 196608,
          "sha256": "54f7e80d4b17ef787345c296178b8d46eb20f5862267fc8e2b7dad62a16a56b1",
          "finite": true,
          "abs_max": 10.5859375,
          "mean_abs": 0.2997623438953572
        }
      ],
      "embeddings": {
        "length": 268288,
        "sha256": "daecfdad70f07b73092de4eb5981453a532d1795b876212cb0adcaf1d8bbaf04",
        "finite": true,
        "abs_max": 10.65625,
        "mean_abs": 0.1917494262747719
      },
      "logits": {
        "length": 152680,
        "sha256": "0fc38efcd60e82c0ca8e8ad5db9bd05625eed2a6602869aa5d17c6a61d022aad",
        "finite": true,
        "abs_max": 23.390625,
        "mean_abs": 5.280646835460787
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.390625,
      "hidden": {
        "length": 2048,
        "sha256": "43334b3402a3e5911caa01131a9d3b9458302051f2b3d37dd6436a8de13074e6",
        "finite": true,
        "abs_max": 343.25,
        "mean_abs": 81.97896242141724
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 131,
          "past_len": 0,
          "mask_len": 131,
          "embeddings": {
            "length": 268288,
            "sha256": "daecfdad70f07b73092de4eb5981453a532d1795b876212cb0adcaf1d8bbaf04",
            "finite": true,
            "abs_max": 10.65625,
            "mean_abs": 0.1917494262747719
          },
          "logits": {
            "length": 152680,
            "sha256": "0fc38efcd60e82c0ca8e8ad5db9bd05625eed2a6602869aa5d17c6a61d022aad",
            "finite": true,
            "abs_max": 23.390625,
            "mean_abs": 5.280646835460787
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.390625,
          "hidden": {
            "length": 2048,
            "sha256": "43334b3402a3e5911caa01131a9d3b9458302051f2b3d37dd6436a8de13074e6",
            "finite": true,
            "abs_max": 343.25,
            "mean_abs": 81.97896242141724
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                131,
                128
              ],
              "length": 134144,
              "sha256": "37d677078760baabec4c3d9cba46ed3c6a480ab3ad30c45066e495eca2bb936e",
              "finite": true,
              "abs_max": 449.75,
              "mean_abs": 3.8093866337026747
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                131,
                128
              ],
              "length": 134144,
              "sha256": "ccf810f1d9145f8067d7020707fb770730945f766bf58edda0f72b37d2b286d0",
              "finite": true,
              "abs_max": 1.5126953125,
              "mean_abs": 0.07727761007934268
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                131,
                128
              ],
              "length": 134144,
              "sha256": "e841eae1c3a351011cab150b07087e3ebee0b261540c494332c32bdd1693c956",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2282642355092752
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                131,
                128
              ],
              "length": 134144,
              "sha256": "11e7f716810217e74b1f48b8154c7dd1d70f2cb4ce2700d352991a077d907310",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 0.9990081503638066
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                131,
                128
              ],
              "length": 134144,
              "sha256": "fb00f1b471d4265b3a170650ca284e3ce3289ece0131d585cd75a1dffaf43894",
              "finite": true,
              "abs_max": 44.96875,
              "mean_abs": 1.3518866059265475
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                131,
                128
              ],
              "length": 134144,
              "sha256": "2dc3c849467490b87905417bd4b2e052324019f6f2b4a82950f47cf3e4306450",
              "finite": true,
              "abs_max": 174.25,
              "mean_abs": 15.166907741946794
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            131,
            128
          ],
          "length": 134144,
          "sha256": "37d677078760baabec4c3d9cba46ed3c6a480ab3ad30c45066e495eca2bb936e",
          "finite": true,
          "abs_max": 449.75,
          "mean_abs": 3.8093866337026747
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            131,
            128
          ],
          "length": 134144,
          "sha256": "ccf810f1d9145f8067d7020707fb770730945f766bf58edda0f72b37d2b286d0",
          "finite": true,
          "abs_max": 1.5126953125,
          "mean_abs": 0.07727761007934268
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            131,
            128
          ],
          "length": 134144,
          "sha256": "e841eae1c3a351011cab150b07087e3ebee0b261540c494332c32bdd1693c956",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.2282642355092752
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            131,
            128
          ],
          "length": 134144,
          "sha256": "11e7f716810217e74b1f48b8154c7dd1d70f2cb4ce2700d352991a077d907310",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 0.9990081503638066
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            131,
            128
          ],
          "length": 134144,
          "sha256": "fb00f1b471d4265b3a170650ca284e3ce3289ece0131d585cd75a1dffaf43894",
          "finite": true,
          "abs_max": 44.96875,
          "mean_abs": 1.3518866059265475
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            131,
            128
          ],
          "length": 134144,
          "sha256": "2dc3c849467490b87905417bd4b2e052324019f6f2b4a82950f47cf3e4306450",
          "finite": true,
          "abs_max": 174.25,
          "mean_abs": 15.166907741946794
        }
      ]
    },
    {
      "id": "ocr_chinese_512x256_v4_cuda_single_egpu",
      "case_id": "ocr_chinese_512x256",
      "contract": "v4",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": true,
      "vision_source": "computed",
      "vision_injected": false,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "require_gpu",
        "provider": "cuda",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": true,
        "strict_ep": true,
        "vision_provider": "cuda",
        "embed_provider": "cuda",
        "decoder_provider": "cuda",
        "mask_provider": "cpu",
        "graph_contract_version": "4",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 157,
      "image_tokens": 128,
      "prefill_chunks": 1,
      "kv_storage_len": 157,
      "attention_mask_lengths": [
        157
      ],
      "prefill_ms": 31.594,
      "vision_finite": true,
      "vision_features": {
        "length": 262144,
        "sha256": "1b1b6cfad22c43ab0d3488780c04754590140fd963c51dd0317d75a5691df4e3",
        "finite": true,
        "abs_max": 9.4140625,
        "mean_abs": 0.30530647789669274
      },
      "vision_deepstack": [
        {
          "length": 262144,
          "sha256": "f9c59d0aaf4b25d05b8109b6fc6d2dd8c0037245d2964e6c6fb875918fda1ada",
          "finite": true,
          "abs_max": 14.25,
          "mean_abs": 0.358685210683916
        },
        {
          "length": 262144,
          "sha256": "df13c0ec35a66339980fff88b7c9a7ae7c3163105058524da8c4c6becc3a6f09",
          "finite": true,
          "abs_max": 7.40234375,
          "mean_abs": 0.31044720150066496
        },
        {
          "length": 262144,
          "sha256": "31bd64ae10a1cf37ceb21894027888d7931e41b7d3a94dc1d89ce323385a33a5",
          "finite": true,
          "abs_max": 12.2734375,
          "mean_abs": 0.2832073035681333
        }
      ],
      "embeddings": {
        "length": 321536,
        "sha256": "eaea91213f0516533c30ec228692a4685b9ade0fccebc55b0de3c75a8479a54c",
        "finite": true,
        "abs_max": 9.4140625,
        "mean_abs": 0.25316364981532896
      },
      "logits": {
        "length": 152680,
        "sha256": "5b835279e0f7ad0c51445b7ec413502e76668ffdb91c984640b787466b15c767",
        "finite": true,
        "abs_max": 22.140625,
        "mean_abs": 5.578964203959958
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 22.140625,
      "hidden": {
        "length": 2048,
        "sha256": "5ae734997f3273c8e4a4069caa06d52e7021c933930f7187c636cc7aa468fbda",
        "finite": true,
        "abs_max": 293,
        "mean_abs": 79.94662523269653
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 157,
          "past_len": 0,
          "mask_len": 157,
          "embeddings": {
            "length": 321536,
            "sha256": "eaea91213f0516533c30ec228692a4685b9ade0fccebc55b0de3c75a8479a54c",
            "finite": true,
            "abs_max": 9.4140625,
            "mean_abs": 0.25316364981532896
          },
          "logits": {
            "length": 152680,
            "sha256": "5b835279e0f7ad0c51445b7ec413502e76668ffdb91c984640b787466b15c767",
            "finite": true,
            "abs_max": 22.140625,
            "mean_abs": 5.578964203959958
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 22.140625,
          "hidden": {
            "length": 2048,
            "sha256": "5ae734997f3273c8e4a4069caa06d52e7021c933930f7187c636cc7aa468fbda",
            "finite": true,
            "abs_max": 293,
            "mean_abs": 79.94662523269653
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                157,
                128
              ],
              "length": 160768,
              "sha256": "c313fbdc6f8b720be2282d4d4a298826f50eb88ffae1b0d0331308b41d84b9f7",
              "finite": true,
              "abs_max": 445.5,
              "mean_abs": 3.8631735207890396
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                157,
                128
              ],
              "length": 160768,
              "sha256": "30597331d03a78c67e57976254bc570cf4145c727a53819434f5b08ca25f006e",
              "finite": true,
              "abs_max": 1.5126953125,
              "mean_abs": 0.07989813655742391
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                157,
                128
              ],
              "length": 160768,
              "sha256": "59b8c48c7560b83e12dde2fc282023b00fcc4b9a123d81a4f6630653f07f7c3f",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.239112974235352
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                157,
                128
              ],
              "length": 160768,
              "sha256": "67b254c4cd90c8d3d2b36b403c9a8e12f5fc06d79931293d3602557896e1d605",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.0405631963546227
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                157,
                128
              ],
              "length": 160768,
              "sha256": "372e77a283304421a478842cc6a0d98f7e9696a417097872c9264f2b388689a2",
              "finite": true,
              "abs_max": 41.59375,
              "mean_abs": 1.3645126291485443
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                157,
                128
              ],
              "length": 160768,
              "sha256": "9a85263f2fe1cd23b530512968fc7d0f1388768c59a123ee7fc7accd1ae9f198",
              "finite": true,
              "abs_max": 164.875,
              "mean_abs": 14.274415713146174
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            157,
            128
          ],
          "length": 160768,
          "sha256": "c313fbdc6f8b720be2282d4d4a298826f50eb88ffae1b0d0331308b41d84b9f7",
          "finite": true,
          "abs_max": 445.5,
          "mean_abs": 3.8631735207890396
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            157,
            128
          ],
          "length": 160768,
          "sha256": "30597331d03a78c67e57976254bc570cf4145c727a53819434f5b08ca25f006e",
          "finite": true,
          "abs_max": 1.5126953125,
          "mean_abs": 0.07989813655742391
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            157,
            128
          ],
          "length": 160768,
          "sha256": "59b8c48c7560b83e12dde2fc282023b00fcc4b9a123d81a4f6630653f07f7c3f",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.239112974235352
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            157,
            128
          ],
          "length": 160768,
          "sha256": "67b254c4cd90c8d3d2b36b403c9a8e12f5fc06d79931293d3602557896e1d605",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 1.0405631963546227
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            157,
            128
          ],
          "length": 160768,
          "sha256": "372e77a283304421a478842cc6a0d98f7e9696a417097872c9264f2b388689a2",
          "finite": true,
          "abs_max": 41.59375,
          "mean_abs": 1.3645126291485443
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            157,
            128
          ],
          "length": 160768,
          "sha256": "9a85263f2fe1cd23b530512968fc7d0f1388768c59a123ee7fc7accd1ae9f198",
          "finite": true,
          "abs_max": 164.875,
          "mean_abs": 14.274415713146174
        }
      ]
    },
    {
      "id": "blank_empty_320x192_v4_cuda_single_egpu",
      "case_id": "blank_empty_320x192",
      "contract": "v4",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": true,
      "vision_source": "computed",
      "vision_injected": false,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "require_gpu",
        "provider": "cuda",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": true,
        "strict_ep": true,
        "vision_provider": "cuda",
        "embed_provider": "cuda",
        "decoder_provider": "cuda",
        "mask_provider": "cpu",
        "graph_contract_version": "4",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 95,
      "image_tokens": 60,
      "prefill_chunks": 1,
      "kv_storage_len": 95,
      "attention_mask_lengths": [
        95
      ],
      "prefill_ms": 28.847,
      "vision_finite": true,
      "vision_features": {
        "length": 122880,
        "sha256": "05793693c9d56812bb27d1df35d9afb8eae5926a58190cd9e07e299e6080a4ff",
        "finite": true,
        "abs_max": 9.9375,
        "mean_abs": 0.23335737565018158
      },
      "vision_deepstack": [
        {
          "length": 122880,
          "sha256": "21f842b9e369aa58d7e58aca28b7448f87289bd28e92c5d71e462d9522c9e517",
          "finite": true,
          "abs_max": 11.3203125,
          "mean_abs": 0.36617916915323195
        },
        {
          "length": 122880,
          "sha256": "c00f01a879289650ad133c983011febf55a20dd17a79fa1ef5e5442aa693102e",
          "finite": true,
          "abs_max": 5.18359375,
          "mean_abs": 0.36300245130162995
        },
        {
          "length": 122880,
          "sha256": "c8e67af4093545b1aae8fa6499c11137b28be8722400ad42dd69a23b3e41f8d8",
          "finite": true,
          "abs_max": 13.9765625,
          "mean_abs": 0.36032258986282006
        }
      ],
      "embeddings": {
        "length": 194560,
        "sha256": "24fd4464f47a800491d5fb870057b4d13cd55943406733032ba85a6a42f0fcf8",
        "finite": true,
        "abs_max": 9.9375,
        "mean_abs": 0.15607394204585273
      },
      "logits": {
        "length": 152680,
        "sha256": "04dc1b4cb847f362152e7cbfd4a3a4171851f635d2fa0ae4e387cadef09f2bf7",
        "finite": true,
        "abs_max": 23.40625,
        "mean_abs": 5.288996448297759
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.40625,
      "hidden": {
        "length": 2048,
        "sha256": "172f23dcbb1d40d46c928543d033881963cebec6475e4583e7b504680f13e068",
        "finite": true,
        "abs_max": 324.25,
        "mean_abs": 81.5765495300293
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 95,
          "past_len": 0,
          "mask_len": 95,
          "embeddings": {
            "length": 194560,
            "sha256": "24fd4464f47a800491d5fb870057b4d13cd55943406733032ba85a6a42f0fcf8",
            "finite": true,
            "abs_max": 9.9375,
            "mean_abs": 0.15607394204585273
          },
          "logits": {
            "length": 152680,
            "sha256": "04dc1b4cb847f362152e7cbfd4a3a4171851f635d2fa0ae4e387cadef09f2bf7",
            "finite": true,
            "abs_max": 23.40625,
            "mean_abs": 5.288996448297759
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.40625,
          "hidden": {
            "length": 2048,
            "sha256": "172f23dcbb1d40d46c928543d033881963cebec6475e4583e7b504680f13e068",
            "finite": true,
            "abs_max": 324.25,
            "mean_abs": 81.5765495300293
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                95,
                128
              ],
              "length": 97280,
              "sha256": "dd855db2af86148bf069f32647099db3a52cc0abc9e045dcf146d67e0548a23b",
              "finite": true,
              "abs_max": 438.5,
              "mean_abs": 3.6745991814979595
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                95,
                128
              ],
              "length": 97280,
              "sha256": "e19cbacf8c3fd982e35c5ee402fac53c7553ac98218b290c9fcdcdeec53cdaa3",
              "finite": true,
              "abs_max": 1.5126953125,
              "mean_abs": 0.07908572362870664
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                95,
                128
              ],
              "length": 97280,
              "sha256": "3a939d9dba307748ad212f78cd684c050c815f820d521a323cc9e3f2bf8142db",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2271171338010678
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                95,
                128
              ],
              "length": 97280,
              "sha256": "f597c2342b7c163ea690c0c72637f0aefec7d8f33b75fbd129a74570961c3587",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.0197421704780458
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                95,
                128
              ],
              "length": 97280,
              "sha256": "266aaec9afbef65c82597acf3ba15542e5d5227eda6fd2f557d69d95bbb21e42",
              "finite": true,
              "abs_max": 40.78125,
              "mean_abs": 1.3361991434609273
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                95,
                128
              ],
              "length": 97280,
              "sha256": "75e4f5c5e0f378e5a10c0d1c2f4f426913ef507d72d3d875e7d8c403bb55418c",
              "finite": true,
              "abs_max": 183.25,
              "mean_abs": 15.116236248260707
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            95,
            128
          ],
          "length": 97280,
          "sha256": "dd855db2af86148bf069f32647099db3a52cc0abc9e045dcf146d67e0548a23b",
          "finite": true,
          "abs_max": 438.5,
          "mean_abs": 3.6745991814979595
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            95,
            128
          ],
          "length": 97280,
          "sha256": "e19cbacf8c3fd982e35c5ee402fac53c7553ac98218b290c9fcdcdeec53cdaa3",
          "finite": true,
          "abs_max": 1.5126953125,
          "mean_abs": 0.07908572362870664
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            95,
            128
          ],
          "length": 97280,
          "sha256": "3a939d9dba307748ad212f78cd684c050c815f820d521a323cc9e3f2bf8142db",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.2271171338010678
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            95,
            128
          ],
          "length": 97280,
          "sha256": "f597c2342b7c163ea690c0c72637f0aefec7d8f33b75fbd129a74570961c3587",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 1.0197421704780458
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            95,
            128
          ],
          "length": 97280,
          "sha256": "266aaec9afbef65c82597acf3ba15542e5d5227eda6fd2f557d69d95bbb21e42",
          "finite": true,
          "abs_max": 40.78125,
          "mean_abs": 1.3361991434609273
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            95,
            128
          ],
          "length": 97280,
          "sha256": "75e4f5c5e0f378e5a10c0d1c2f4f426913ef507d72d3d875e7d8c403bb55418c",
          "finite": true,
          "abs_max": 183.25,
          "mean_abs": 15.116236248260707
        }
      ]
    },
    {
      "id": "multi_5obj_480x480_v4_cuda_single_egpu",
      "case_id": "multi_5obj_480x480",
      "contract": "v4",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": true,
      "vision_source": "computed",
      "vision_injected": false,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "require_gpu",
        "provider": "cuda",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": true,
        "strict_ep": true,
        "vision_provider": "cuda",
        "embed_provider": "cuda",
        "decoder_provider": "cuda",
        "mask_provider": "cpu",
        "graph_contract_version": "4",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 260,
      "image_tokens": 225,
      "prefill_chunks": 1,
      "kv_storage_len": 260,
      "attention_mask_lengths": [
        260
      ],
      "prefill_ms": 45.283,
      "vision_finite": true,
      "vision_features": {
        "length": 460800,
        "sha256": "59e8e4f390bff25fe8be4e94ea086a9923d79c19e9fef4b8b40be89bad49dade",
        "finite": true,
        "abs_max": 13.734375,
        "mean_abs": 0.3066906431925276
      },
      "vision_deepstack": [
        {
          "length": 460800,
          "sha256": "fb72c398c934d0143cbb452a5cf9c1df72c971687ccba05fe9d82b0b0f814531",
          "finite": true,
          "abs_max": 16.921875,
          "mean_abs": 0.40947219054162914
        },
        {
          "length": 460800,
          "sha256": "465330e23a0f6aac0e7f16cd767b15faa6d99e521e412be3d7677388965932a3",
          "finite": true,
          "abs_max": 8.2734375,
          "mean_abs": 0.34627151348317664
        },
        {
          "length": 460800,
          "sha256": "fc4f6391bda976db4030d65db1ec969e4eb7a0b585db864014ce53ea85b26960",
          "finite": true,
          "abs_max": 15.0390625,
          "mean_abs": 0.31305673855162847
        }
      ],
      "embeddings": {
        "length": 532480,
        "sha256": "a3014c99110df5a49bb932fcb45dafc0531f490a45f43c68e3668445b484aa18",
        "finite": true,
        "abs_max": 13.734375,
        "mean_abs": 0.26858067951409165
      },
      "logits": {
        "length": 152680,
        "sha256": "110c48e58ab2b7c6946f0d1055f43a41b8c4b88743089ed66d49b7c568d09e95",
        "finite": true,
        "abs_max": 23.71875,
        "mean_abs": 5.147915146074153
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.71875,
      "hidden": {
        "length": 2048,
        "sha256": "bd739b421eaaaff28464bcb436912e07377b18d468b6e78b614f0eebe4da0f1b",
        "finite": true,
        "abs_max": 352.5,
        "mean_abs": 82.24273109436035
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 260,
          "past_len": 0,
          "mask_len": 260,
          "embeddings": {
            "length": 532480,
            "sha256": "a3014c99110df5a49bb932fcb45dafc0531f490a45f43c68e3668445b484aa18",
            "finite": true,
            "abs_max": 13.734375,
            "mean_abs": 0.26858067951409165
          },
          "logits": {
            "length": 152680,
            "sha256": "110c48e58ab2b7c6946f0d1055f43a41b8c4b88743089ed66d49b7c568d09e95",
            "finite": true,
            "abs_max": 23.71875,
            "mean_abs": 5.147915146074153
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.71875,
          "hidden": {
            "length": 2048,
            "sha256": "bd739b421eaaaff28464bcb436912e07377b18d468b6e78b614f0eebe4da0f1b",
            "finite": true,
            "abs_max": 352.5,
            "mean_abs": 82.24273109436035
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                260,
                128
              ],
              "length": 266240,
              "sha256": "b7f377484820fdbe2f54d91802a66ced2e449247856a179d812ab13289643003",
              "finite": true,
              "abs_max": 437.75,
              "mean_abs": 3.898064845493466
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                260,
                128
              ],
              "length": 266240,
              "sha256": "c347eefd3b1989bf0e5f1310b699159166be34e462133de6b58510816177fefa",
              "finite": true,
              "abs_max": 1.5126953125,
              "mean_abs": 0.07694302578568638
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                260,
                128
              ],
              "length": 266240,
              "sha256": "ff387481970486586e9fe6480d51357725c766ae5ee6b406eec75e9e11bbdbe0",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2527275565633318
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                260,
                128
              ],
              "length": 266240,
              "sha256": "d244788ca7cc003404e4a8e1f4c5bfcf893eeb6bb032b29cc247ddee2a4311da",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.0134434469742701
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                260,
                128
              ],
              "length": 266240,
              "sha256": "5b8957c081b09a3fe104c79d6899de259720fb7dd99fda992867c6fde38a4d44",
              "finite": true,
              "abs_max": 45.53125,
              "mean_abs": 1.3917027796358945
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                260,
                128
              ],
              "length": 266240,
              "sha256": "7763c5becd8893c8b2c5d9ad6d5ba384d268e32032fcdc9f68a0a82836b61385",
              "finite": true,
              "abs_max": 173.75,
              "mean_abs": 14.18273450213668
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            260,
            128
          ],
          "length": 266240,
          "sha256": "b7f377484820fdbe2f54d91802a66ced2e449247856a179d812ab13289643003",
          "finite": true,
          "abs_max": 437.75,
          "mean_abs": 3.898064845493466
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            260,
            128
          ],
          "length": 266240,
          "sha256": "c347eefd3b1989bf0e5f1310b699159166be34e462133de6b58510816177fefa",
          "finite": true,
          "abs_max": 1.5126953125,
          "mean_abs": 0.07694302578568638
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            260,
            128
          ],
          "length": 266240,
          "sha256": "ff387481970486586e9fe6480d51357725c766ae5ee6b406eec75e9e11bbdbe0",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.2527275565633318
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            260,
            128
          ],
          "length": 266240,
          "sha256": "d244788ca7cc003404e4a8e1f4c5bfcf893eeb6bb032b29cc247ddee2a4311da",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 1.0134434469742701
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            260,
            128
          ],
          "length": 266240,
          "sha256": "5b8957c081b09a3fe104c79d6899de259720fb7dd99fda992867c6fde38a4d44",
          "finite": true,
          "abs_max": 45.53125,
          "mean_abs": 1.3917027796358945
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            260,
            128
          ],
          "length": 266240,
          "sha256": "7763c5becd8893c8b2c5d9ad6d5ba384d268e32032fcdc9f68a0a82836b61385",
          "finite": true,
          "abs_max": 173.75,
          "mean_abs": 14.18273450213668
        }
      ]
    },
    {
      "id": "no_match_unicorn_384x384_v4_cuda_single_egpu",
      "case_id": "no_match_unicorn_384x384",
      "contract": "v4",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": true,
      "vision_source": "computed",
      "vision_injected": false,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "require_gpu",
        "provider": "cuda",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": true,
        "strict_ep": true,
        "vision_provider": "cuda",
        "embed_provider": "cuda",
        "decoder_provider": "cuda",
        "mask_provider": "cpu",
        "graph_contract_version": "4",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 178,
      "image_tokens": 144,
      "prefill_chunks": 1,
      "kv_storage_len": 178,
      "attention_mask_lengths": [
        178
      ],
      "prefill_ms": 36.738,
      "vision_finite": true,
      "vision_features": {
        "length": 294912,
        "sha256": "99ba8bc4e41bee5603b8f4d6bf2946292b259fff2334c7a94041ab6ebecf92c2",
        "finite": true,
        "abs_max": 13.7578125,
        "mean_abs": 0.28689425993979967
      },
      "vision_deepstack": [
        {
          "length": 294912,
          "sha256": "200f8786c07bec0c7e8d4627b20773e896791f90c87aab07040d8347e446002b",
          "finite": true,
          "abs_max": 14.2890625,
          "mean_abs": 0.4005112004364896
        },
        {
          "length": 294912,
          "sha256": "3614d565016e0113bbd8ed5c50b8a55169e7b2a93a07d273d9a86f6179e444b2",
          "finite": true,
          "abs_max": 8.890625,
          "mean_abs": 0.311771637604276
        },
        {
          "length": 294912,
          "sha256": "c99802ed33b1f91c8c4897af306b61d9832cb44ca7f4151b2eaf32dbf3f8cba4",
          "finite": true,
          "abs_max": 15.1171875,
          "mean_abs": 0.32651124406705395
        }
      ],
      "embeddings": {
        "length": 364544,
        "sha256": "ce3dd211f4f05bf4cbe67ebed9ac8bdb0480a8db219e37f615dc50ee9ff8221c",
        "finite": true,
        "abs_max": 13.7578125,
        "mean_abs": 0.2365949834604405
      },
      "logits": {
        "length": 152680,
        "sha256": "271d900f537bcf13078066efa87f96fb0592e1a07858feb7c2d53f35ea167c5c",
        "finite": true,
        "abs_max": 23.78125,
        "mean_abs": 5.23522964207905
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.78125,
      "hidden": {
        "length": 2048,
        "sha256": "4cb90ae5fd4f8305c72bd2c5d92cd8d78b03ca10b27e23fad39b0a49f18f2802",
        "finite": true,
        "abs_max": 329.25,
        "mean_abs": 82.1782693862915
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 178,
          "past_len": 0,
          "mask_len": 178,
          "embeddings": {
            "length": 364544,
            "sha256": "ce3dd211f4f05bf4cbe67ebed9ac8bdb0480a8db219e37f615dc50ee9ff8221c",
            "finite": true,
            "abs_max": 13.7578125,
            "mean_abs": 0.2365949834604405
          },
          "logits": {
            "length": 152680,
            "sha256": "271d900f537bcf13078066efa87f96fb0592e1a07858feb7c2d53f35ea167c5c",
            "finite": true,
            "abs_max": 23.78125,
            "mean_abs": 5.23522964207905
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.78125,
          "hidden": {
            "length": 2048,
            "sha256": "4cb90ae5fd4f8305c72bd2c5d92cd8d78b03ca10b27e23fad39b0a49f18f2802",
            "finite": true,
            "abs_max": 329.25,
            "mean_abs": 82.1782693862915
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                178,
                128
              ],
              "length": 182272,
              "sha256": "62748a458ffd2259e3db273c6187c284084bb6c1588228c102a473f2604df23a",
              "finite": true,
              "abs_max": 437,
              "mean_abs": 3.8183408043667115
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                178,
                128
              ],
              "length": 182272,
              "sha256": "7f28590426159b0485a82014f1af7866745f94173c0c53a1f292c07555e0190c",
              "finite": true,
              "abs_max": 1.5126953125,
              "mean_abs": 0.07674598944958122
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                178,
                128
              ],
              "length": 182272,
              "sha256": "917ba68bc9a1f5c4fd814fc52171bd9ac76341625207f7fad93d3c804e67a31f",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2303246368756753
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                178,
                128
              ],
              "length": 182272,
              "sha256": "12ff5ce1233642a75b285110582821a31bf7edbf18a31974756a16951c2e41f2",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 0.9806478419504652
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                178,
                128
              ],
              "length": 182272,
              "sha256": "a47476c174e02b4d0be597f9a925b0e0f5375ac73f1f3fd39d58e4e0f56a9b11",
              "finite": true,
              "abs_max": 44.875,
              "mean_abs": 1.374572995264316
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                178,
                128
              ],
              "length": 182272,
              "sha256": "eaa5bcbe9f74e4a669bec11dd29dcebb612f7c440803b2508c21483a0234e49a",
              "finite": true,
              "abs_max": 178.5,
              "mean_abs": 13.964407490193583
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            178,
            128
          ],
          "length": 182272,
          "sha256": "62748a458ffd2259e3db273c6187c284084bb6c1588228c102a473f2604df23a",
          "finite": true,
          "abs_max": 437,
          "mean_abs": 3.8183408043667115
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            178,
            128
          ],
          "length": 182272,
          "sha256": "7f28590426159b0485a82014f1af7866745f94173c0c53a1f292c07555e0190c",
          "finite": true,
          "abs_max": 1.5126953125,
          "mean_abs": 0.07674598944958122
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            178,
            128
          ],
          "length": 182272,
          "sha256": "917ba68bc9a1f5c4fd814fc52171bd9ac76341625207f7fad93d3c804e67a31f",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.2303246368756753
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            178,
            128
          ],
          "length": 182272,
          "sha256": "12ff5ce1233642a75b285110582821a31bf7edbf18a31974756a16951c2e41f2",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 0.9806478419504652
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            178,
            128
          ],
          "length": 182272,
          "sha256": "a47476c174e02b4d0be597f9a925b0e0f5375ac73f1f3fd39d58e4e0f56a9b11",
          "finite": true,
          "abs_max": 44.875,
          "mean_abs": 1.374572995264316
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            178,
            128
          ],
          "length": 182272,
          "sha256": "eaa5bcbe9f74e4a669bec11dd29dcebb612f7c440803b2508c21483a0234e49a",
          "finite": true,
          "abs_max": 178.5,
          "mean_abs": 13.964407490193583
        }
      ]
    },
    {
      "id": "square_1to1_1obj_v3_cpu_single",
      "case_id": "square_1to1_1obj",
      "contract": "v3",
      "provider": "cpu",
      "policy": "cpu_only",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": false,
      "vision_source": "computed",
      "vision_injected": false,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "cpu_only",
        "provider": "cpu",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": false,
        "strict_ep": false,
        "vision_provider": "cpu",
        "embed_provider": "cpu",
        "decoder_provider": "cpu",
        "mask_provider": "cpu",
        "graph_contract_version": "3",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 179,
      "image_tokens": 144,
      "prefill_chunks": 1,
      "kv_storage_len": 179,
      "attention_mask_lengths": [
        179
      ],
      "prefill_ms": 5454.267,
      "vision_finite": true,
      "vision_features": {
        "length": 294912,
        "sha256": "3a9e9bc89b318c9cec8bc70d5a22112a46b900e0b4f761a75db9545129fa153c",
        "finite": true,
        "abs_max": 11.7265625,
        "mean_abs": 0.26792110254407614
      },
      "vision_deepstack": [
        {
          "length": 294912,
          "sha256": "831108ff93b5d5d98c9d9687cf53746580ad6c2a68f678a1d617e5e7abaa9cee",
          "finite": true,
          "abs_max": 14.40625,
          "mean_abs": 0.4043100134092836
        },
        {
          "length": 294912,
          "sha256": "e8f3b62b3894e2b0069aa9fd22f0ac89af8c0e17f7845eef66c3cf65f8f10c94",
          "finite": true,
          "abs_max": 9.53125,
          "mean_abs": 0.32751464755124793
        },
        {
          "length": 294912,
          "sha256": "2ecb6bd7d4b8d47e52ec7e5426de0e6f9bd09af4e73dc5a8e01aa90937883d54",
          "finite": true,
          "abs_max": 17.125,
          "mean_abs": 0.3273389649972766
        }
      ],
      "embeddings": {
        "length": 366592,
        "sha256": "706fe911bf220e9a33b893c1d8a99a072754ea9096b32a0df3c35da436f1c3f3",
        "finite": true,
        "abs_max": 11.7265625,
        "mean_abs": 0.2201464844787267
      },
      "logits": {
        "length": 152680,
        "sha256": "d986df66dd477a35a6f97890d6ce3516d55c6dddd1605d1cb02ed18b18e2a792",
        "finite": true,
        "abs_max": 23.71875,
        "mean_abs": 5.155350925232498
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.71875,
      "hidden": {
        "length": 2048,
        "sha256": "0dd9d61ab54c52222a1fb12ddaa0249701feaea446b172bf7cf30668b02a59df",
        "finite": true,
        "abs_max": 345.75,
        "mean_abs": 82.20913669466972
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 179,
          "past_len": 0,
          "mask_len": 179,
          "embeddings": {
            "length": 366592,
            "sha256": "706fe911bf220e9a33b893c1d8a99a072754ea9096b32a0df3c35da436f1c3f3",
            "finite": true,
            "abs_max": 11.7265625,
            "mean_abs": 0.2201464844787267
          },
          "logits": {
            "length": 152680,
            "sha256": "d986df66dd477a35a6f97890d6ce3516d55c6dddd1605d1cb02ed18b18e2a792",
            "finite": true,
            "abs_max": 23.71875,
            "mean_abs": 5.155350925232498
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.71875,
          "hidden": {
            "length": 2048,
            "sha256": "0dd9d61ab54c52222a1fb12ddaa0249701feaea446b172bf7cf30668b02a59df",
            "finite": true,
            "abs_max": 345.75,
            "mean_abs": 82.20913669466972
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                179,
                128
              ],
              "length": 183296,
              "sha256": "eef1242a5513bf4b4c94ed9c48fedd87524b9e044196909d2f46ab5e1a4f38bc",
              "finite": true,
              "abs_max": 434,
              "mean_abs": 3.8345779841346275
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                179,
                128
              ],
              "length": 183296,
              "sha256": "8b5144ecac180bd3cccaedc1bf4614a1d7b2426b1d058f955e9ab3d143c756d1",
              "finite": true,
              "abs_max": 1.513671875,
              "mean_abs": 0.07639677403819899
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                179,
                128
              ],
              "length": 183296,
              "sha256": "23dcfb009550b3185f23252a93e9c63613e15a046126dfe2f169616e56060769",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2193985792792625
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                179,
                128
              ],
              "length": 183296,
              "sha256": "1c091a8a744c6e4d290f03a592b86ab06bb9f15f08946048b81d708b0e6c0ddf",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 0.9771490605722322
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                179,
                128
              ],
              "length": 183296,
              "sha256": "64af3b6c82d1fce8dacd98a5591b3be7029b00bae26e48d35d9b9efa1fa68ef7",
              "finite": true,
              "abs_max": 43.375,
              "mean_abs": 1.3766787367464464
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                179,
                128
              ],
              "length": 183296,
              "sha256": "29114c66a564dc4f8d24f443203ef1a65d3b7e668ce962d8c8f7d74bcec2e7ea",
              "finite": true,
              "abs_max": 183.875,
              "mean_abs": 14.688088014677646
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            179,
            128
          ],
          "length": 183296,
          "sha256": "eef1242a5513bf4b4c94ed9c48fedd87524b9e044196909d2f46ab5e1a4f38bc",
          "finite": true,
          "abs_max": 434,
          "mean_abs": 3.8345779841346275
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            179,
            128
          ],
          "length": 183296,
          "sha256": "8b5144ecac180bd3cccaedc1bf4614a1d7b2426b1d058f955e9ab3d143c756d1",
          "finite": true,
          "abs_max": 1.513671875,
          "mean_abs": 0.07639677403819899
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            179,
            128
          ],
          "length": 183296,
          "sha256": "23dcfb009550b3185f23252a93e9c63613e15a046126dfe2f169616e56060769",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.2193985792792625
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            179,
            128
          ],
          "length": 183296,
          "sha256": "1c091a8a744c6e4d290f03a592b86ab06bb9f15f08946048b81d708b0e6c0ddf",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 0.9771490605722322
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            179,
            128
          ],
          "length": 183296,
          "sha256": "64af3b6c82d1fce8dacd98a5591b3be7029b00bae26e48d35d9b9efa1fa68ef7",
          "finite": true,
          "abs_max": 43.375,
          "mean_abs": 1.3766787367464464
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            179,
            128
          ],
          "length": 183296,
          "sha256": "29114c66a564dc4f8d24f443203ef1a65d3b7e668ce962d8c8f7d74bcec2e7ea",
          "finite": true,
          "abs_max": 183.875,
          "mean_abs": 14.688088014677646
        }
      ]
    },
    {
      "id": "square_1to1_1obj_v3_cpu_vision_cuda",
      "case_id": "square_1to1_1obj",
      "contract": "v3",
      "provider": "cpu",
      "policy": "cpu_only",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": false,
      "vision_source": "injected:square_1to1_1obj_v3_cuda_single_ecpu",
      "vision_injected": true,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "cpu_only",
        "provider": "cpu",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": false,
        "strict_ep": false,
        "vision_provider": "cpu",
        "embed_provider": "cpu",
        "decoder_provider": "cpu",
        "mask_provider": "cpu",
        "graph_contract_version": "3",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 179,
      "image_tokens": 144,
      "prefill_chunks": 1,
      "kv_storage_len": 179,
      "attention_mask_lengths": [
        179
      ],
      "prefill_ms": 5247.039,
      "vision_finite": true,
      "vision_features": {
        "length": 294912,
        "sha256": "b3168dd15af41eb362a04e3442137676c85318737e39170a7bfb11a81eb2f1bc",
        "finite": true,
        "abs_max": 11.71875,
        "mean_abs": 0.26814364621471515
      },
      "vision_deepstack": [
        {
          "length": 294912,
          "sha256": "e91325ba33003b5c82a7d06bc481be83308fd3d555a9ff9d09e50815f1b57ac3",
          "finite": true,
          "abs_max": 14.4140625,
          "mean_abs": 0.40440916724279913
        },
        {
          "length": 294912,
          "sha256": "abb9c83793bc58ff6c685249e94b36ad63e27e5560cfd58f6972a28889513422",
          "finite": true,
          "abs_max": 9.5390625,
          "mean_abs": 0.3275014526215172
        },
        {
          "length": 294912,
          "sha256": "5f25e81842586472af08b42ee50df50b2039f8a0c5dc297d3cd5dbe153e00c02",
          "finite": true,
          "abs_max": 17.171875,
          "mean_abs": 0.32720293142220824
        }
      ],
      "embeddings": {
        "length": 366592,
        "sha256": "3c412cb1cbd237b3e1fdb0c4ff237dfa93d2ecb1e99e31c9082257a2081e2eb7",
        "finite": true,
        "abs_max": 11.71875,
        "mean_abs": 0.22032551402382178
      },
      "logits": {
        "length": 152680,
        "sha256": "66ac9fcfc0efbf937c19f53c4472b4353585ddc7a4b23961dc26c7277d99120b",
        "finite": true,
        "abs_max": 23.71875,
        "mean_abs": 5.156944838498068
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.71875,
      "hidden": {
        "length": 2048,
        "sha256": "30a042cc436ab27aa2222b9869c3014c3837117b8d70adcfe3f7c154f9d117ac",
        "finite": true,
        "abs_max": 345.5,
        "mean_abs": 82.19820626825094
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 179,
          "past_len": 0,
          "mask_len": 179,
          "embeddings": {
            "length": 366592,
            "sha256": "3c412cb1cbd237b3e1fdb0c4ff237dfa93d2ecb1e99e31c9082257a2081e2eb7",
            "finite": true,
            "abs_max": 11.71875,
            "mean_abs": 0.22032551402382178
          },
          "logits": {
            "length": 152680,
            "sha256": "66ac9fcfc0efbf937c19f53c4472b4353585ddc7a4b23961dc26c7277d99120b",
            "finite": true,
            "abs_max": 23.71875,
            "mean_abs": 5.156944838498068
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.71875,
          "hidden": {
            "length": 2048,
            "sha256": "30a042cc436ab27aa2222b9869c3014c3837117b8d70adcfe3f7c154f9d117ac",
            "finite": true,
            "abs_max": 345.5,
            "mean_abs": 82.19820626825094
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                179,
                128
              ],
              "length": 183296,
              "sha256": "e9472a578eb0485986acb68ae97eeb20fe2312b13308c9ee40cc706a1702ed58",
              "finite": true,
              "abs_max": 434,
              "mean_abs": 3.834711752098324
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                179,
                128
              ],
              "length": 183296,
              "sha256": "cce032e86aa8f12d7ddd3ef9ba8a1cb80df2944dfd44553cbcdf7cc1eaf678ef",
              "finite": true,
              "abs_max": 1.513671875,
              "mean_abs": 0.07640435071545003
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                179,
                128
              ],
              "length": 183296,
              "sha256": "f2f28aff97f48d32c828fda7632cc8288b0ad5e93df986d1725e1a79a28f9677",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2193178096825164
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                179,
                128
              ],
              "length": 183296,
              "sha256": "9d773b8c62c004be4f809d648506951f8a6f229374494a7112d71ed9506cff52",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 0.9777529026526702
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                179,
                128
              ],
              "length": 183296,
              "sha256": "d4ae7ce3e1370db1995edb05cfa41bfa14d07d853c45eddd8757134d893a2f62",
              "finite": true,
              "abs_max": 43.3125,
              "mean_abs": 1.3767861483307093
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                179,
                128
              ],
              "length": 183296,
              "sha256": "5f24c2c9e984a60cd7d6c080be2e42a2f471764e98bffd981879bc788fcb0e54",
              "finite": true,
              "abs_max": 183.875,
              "mean_abs": 14.692229837923852
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            179,
            128
          ],
          "length": 183296,
          "sha256": "e9472a578eb0485986acb68ae97eeb20fe2312b13308c9ee40cc706a1702ed58",
          "finite": true,
          "abs_max": 434,
          "mean_abs": 3.834711752098324
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            179,
            128
          ],
          "length": 183296,
          "sha256": "cce032e86aa8f12d7ddd3ef9ba8a1cb80df2944dfd44553cbcdf7cc1eaf678ef",
          "finite": true,
          "abs_max": 1.513671875,
          "mean_abs": 0.07640435071545003
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            179,
            128
          ],
          "length": 183296,
          "sha256": "f2f28aff97f48d32c828fda7632cc8288b0ad5e93df986d1725e1a79a28f9677",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.2193178096825164
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            179,
            128
          ],
          "length": 183296,
          "sha256": "9d773b8c62c004be4f809d648506951f8a6f229374494a7112d71ed9506cff52",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 0.9777529026526702
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            179,
            128
          ],
          "length": 183296,
          "sha256": "d4ae7ce3e1370db1995edb05cfa41bfa14d07d853c45eddd8757134d893a2f62",
          "finite": true,
          "abs_max": 43.3125,
          "mean_abs": 1.3767861483307093
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            179,
            128
          ],
          "length": 183296,
          "sha256": "5f24c2c9e984a60cd7d6c080be2e42a2f471764e98bffd981879bc788fcb0e54",
          "finite": true,
          "abs_max": 183.875,
          "mean_abs": 14.692229837923852
        }
      ]
    },
    {
      "id": "seg_square_1obj_v3_cpu_single",
      "case_id": "seg_square_1obj",
      "contract": "v3",
      "provider": "cpu",
      "policy": "cpu_only",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": false,
      "vision_source": "computed",
      "vision_injected": false,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "cpu_only",
        "provider": "cpu",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": false,
        "strict_ep": false,
        "vision_provider": "cpu",
        "embed_provider": "cpu",
        "decoder_provider": "cpu",
        "mask_provider": "cpu",
        "graph_contract_version": "3",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 184,
      "image_tokens": 144,
      "prefill_chunks": 1,
      "kv_storage_len": 184,
      "attention_mask_lengths": [
        184
      ],
      "prefill_ms": 5416.46,
      "vision_finite": true,
      "vision_features": {
        "length": 294912,
        "sha256": "3a9e9bc89b318c9cec8bc70d5a22112a46b900e0b4f761a75db9545129fa153c",
        "finite": true,
        "abs_max": 11.7265625,
        "mean_abs": 0.26792110254407614
      },
      "vision_deepstack": [
        {
          "length": 294912,
          "sha256": "831108ff93b5d5d98c9d9687cf53746580ad6c2a68f678a1d617e5e7abaa9cee",
          "finite": true,
          "abs_max": 14.40625,
          "mean_abs": 0.4043100134092836
        },
        {
          "length": 294912,
          "sha256": "e8f3b62b3894e2b0069aa9fd22f0ac89af8c0e17f7845eef66c3cf65f8f10c94",
          "finite": true,
          "abs_max": 9.53125,
          "mean_abs": 0.32751464755124793
        },
        {
          "length": 294912,
          "sha256": "2ecb6bd7d4b8d47e52ec7e5426de0e6f9bd09af4e73dc5a8e01aa90937883d54",
          "finite": true,
          "abs_max": 17.125,
          "mean_abs": 0.3273389649972766
        }
      ],
      "embeddings": {
        "length": 376832,
        "sha256": "4f05e9f303f58c11d5ea16a63d74e42c4711b585738697b646a17540e8aa8631",
        "finite": true,
        "abs_max": 11.7265625,
        "mean_abs": 0.21485610150873824
      },
      "logits": {
        "length": 152680,
        "sha256": "228184b4394aece2a8f429a9029f121586a7e3b4f8fcf673eb7199ae254afad3",
        "finite": true,
        "abs_max": 23.203125,
        "mean_abs": 5.077572843260655
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.203125,
      "hidden": {
        "length": 2048,
        "sha256": "f2156a0340589eb3e43a082e080ca050f007ae7bf64c57d03dbaf4c3aed9fdcb",
        "finite": true,
        "abs_max": 357.75,
        "mean_abs": 80.12088611721992
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 184,
          "past_len": 0,
          "mask_len": 184,
          "embeddings": {
            "length": 376832,
            "sha256": "4f05e9f303f58c11d5ea16a63d74e42c4711b585738697b646a17540e8aa8631",
            "finite": true,
            "abs_max": 11.7265625,
            "mean_abs": 0.21485610150873824
          },
          "logits": {
            "length": 152680,
            "sha256": "228184b4394aece2a8f429a9029f121586a7e3b4f8fcf673eb7199ae254afad3",
            "finite": true,
            "abs_max": 23.203125,
            "mean_abs": 5.077572843260655
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.203125,
          "hidden": {
            "length": 2048,
            "sha256": "f2156a0340589eb3e43a082e080ca050f007ae7bf64c57d03dbaf4c3aed9fdcb",
            "finite": true,
            "abs_max": 357.75,
            "mean_abs": 80.12088611721992
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                184,
                128
              ],
              "length": 188416,
              "sha256": "b2b976fd7092fe2a3fbeabd205348de18de91159d5dcce8d7d389b1e42a1b80c",
              "finite": true,
              "abs_max": 434,
              "mean_abs": 3.808185450382197
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                184,
                128
              ],
              "length": 188416,
              "sha256": "3fd5c771fe79a24ae37fa3b7d1df89182f8d4c0fbed3cd1b0e8d55d3067b9666",
              "finite": true,
              "abs_max": 1.513671875,
              "mean_abs": 0.07663175100479629
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                184,
                128
              ],
              "length": 188416,
              "sha256": "e1f324a3f193a0b91063950094302df0345f800da0ed58f7a2293ecfea895d2a",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.222701893574634
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                184,
                128
              ],
              "length": 188416,
              "sha256": "0a481b4a4b5767426d6bc835880c48fa187c3a8f284497677400fe9381a19624",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 0.9712090146283078
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                184,
                128
              ],
              "length": 188416,
              "sha256": "1016b9231944692511c3518f0caf93ee758e8d425c713d6088f21aaf72b7ec94",
              "finite": true,
              "abs_max": 43.375,
              "mean_abs": 1.378413666308283
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                184,
                128
              ],
              "length": 188416,
              "sha256": "b9fd811a34ab8f2df78bc2830214e82608cc57a56a6e4667f2dc3dffea1b39aa",
              "finite": true,
              "abs_max": 181.875,
              "mean_abs": 14.720656828152562
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            184,
            128
          ],
          "length": 188416,
          "sha256": "b2b976fd7092fe2a3fbeabd205348de18de91159d5dcce8d7d389b1e42a1b80c",
          "finite": true,
          "abs_max": 434,
          "mean_abs": 3.808185450382197
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            184,
            128
          ],
          "length": 188416,
          "sha256": "3fd5c771fe79a24ae37fa3b7d1df89182f8d4c0fbed3cd1b0e8d55d3067b9666",
          "finite": true,
          "abs_max": 1.513671875,
          "mean_abs": 0.07663175100479629
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            184,
            128
          ],
          "length": 188416,
          "sha256": "e1f324a3f193a0b91063950094302df0345f800da0ed58f7a2293ecfea895d2a",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.222701893574634
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            184,
            128
          ],
          "length": 188416,
          "sha256": "0a481b4a4b5767426d6bc835880c48fa187c3a8f284497677400fe9381a19624",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 0.9712090146283078
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            184,
            128
          ],
          "length": 188416,
          "sha256": "1016b9231944692511c3518f0caf93ee758e8d425c713d6088f21aaf72b7ec94",
          "finite": true,
          "abs_max": 43.375,
          "mean_abs": 1.378413666308283
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            184,
            128
          ],
          "length": 188416,
          "sha256": "b9fd811a34ab8f2df78bc2830214e82608cc57a56a6e4667f2dc3dffea1b39aa",
          "finite": true,
          "abs_max": 181.875,
          "mean_abs": 14.720656828152562
        }
      ]
    },
    {
      "id": "seg_square_1obj_v3_cpu_vision_cuda",
      "case_id": "seg_square_1obj",
      "contract": "v3",
      "provider": "cpu",
      "policy": "cpu_only",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": false,
      "vision_source": "injected:seg_square_1obj_v3_cuda_single_ecpu",
      "vision_injected": true,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "cpu_only",
        "provider": "cpu",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": false,
        "strict_ep": false,
        "vision_provider": "cpu",
        "embed_provider": "cpu",
        "decoder_provider": "cpu",
        "mask_provider": "cpu",
        "graph_contract_version": "3",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 184,
      "image_tokens": 144,
      "prefill_chunks": 1,
      "kv_storage_len": 184,
      "attention_mask_lengths": [
        184
      ],
      "prefill_ms": 5438.413,
      "vision_finite": true,
      "vision_features": {
        "length": 294912,
        "sha256": "b3168dd15af41eb362a04e3442137676c85318737e39170a7bfb11a81eb2f1bc",
        "finite": true,
        "abs_max": 11.71875,
        "mean_abs": 0.26814364621471515
      },
      "vision_deepstack": [
        {
          "length": 294912,
          "sha256": "e91325ba33003b5c82a7d06bc481be83308fd3d555a9ff9d09e50815f1b57ac3",
          "finite": true,
          "abs_max": 14.4140625,
          "mean_abs": 0.40440916724279913
        },
        {
          "length": 294912,
          "sha256": "abb9c83793bc58ff6c685249e94b36ad63e27e5560cfd58f6972a28889513422",
          "finite": true,
          "abs_max": 9.5390625,
          "mean_abs": 0.3275014526215172
        },
        {
          "length": 294912,
          "sha256": "5f25e81842586472af08b42ee50df50b2039f8a0c5dc297d3cd5dbe153e00c02",
          "finite": true,
          "abs_max": 17.171875,
          "mean_abs": 0.32720293142220824
        }
      ],
      "embeddings": {
        "length": 376832,
        "sha256": "17de2617672bd797644ccb0f342e332da0cb67ef32fa6c8b8165f46aa20cf9a2",
        "finite": true,
        "abs_max": 11.71875,
        "mean_abs": 0.21503026612054268
      },
      "logits": {
        "length": 152680,
        "sha256": "b6095bcbe4d243d6de58ed41e19c8b46042cc97bc75af03f07a9f4b25ce4bcab",
        "finite": true,
        "abs_max": 23.203125,
        "mean_abs": 5.075945901940997
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.203125,
      "hidden": {
        "length": 2048,
        "sha256": "d822378784302042c7ea75c640fd9b43ddedd9b1b9bfa1fb2fe080364ce50c2a",
        "finite": true,
        "abs_max": 357.75,
        "mean_abs": 80.11669035255909
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 184,
          "past_len": 0,
          "mask_len": 184,
          "embeddings": {
            "length": 376832,
            "sha256": "17de2617672bd797644ccb0f342e332da0cb67ef32fa6c8b8165f46aa20cf9a2",
            "finite": true,
            "abs_max": 11.71875,
            "mean_abs": 0.21503026612054268
          },
          "logits": {
            "length": 152680,
            "sha256": "b6095bcbe4d243d6de58ed41e19c8b46042cc97bc75af03f07a9f4b25ce4bcab",
            "finite": true,
            "abs_max": 23.203125,
            "mean_abs": 5.075945901940997
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.203125,
          "hidden": {
            "length": 2048,
            "sha256": "d822378784302042c7ea75c640fd9b43ddedd9b1b9bfa1fb2fe080364ce50c2a",
            "finite": true,
            "abs_max": 357.75,
            "mean_abs": 80.11669035255909
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                184,
                128
              ],
              "length": 188416,
              "sha256": "0e563cf6ae09f8d67b265701f1bf7e4e321ff20c808371f2c937935e4d415d53",
              "finite": true,
              "abs_max": 434,
              "mean_abs": 3.8083155833468796
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                184,
                128
              ],
              "length": 188416,
              "sha256": "0540f3b806448c38ab0ec43103707231ab37d0ce47179f2e4156ecd4e91f1223",
              "finite": true,
              "abs_max": 1.513671875,
              "mean_abs": 0.07663912179407856
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                184,
                128
              ],
              "length": 188416,
              "sha256": "753bac9adc9f0d829034c8706696711d2e737979bccdf97f1edad7972568ae75",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2226167110037869
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                184,
                128
              ],
              "length": 188416,
              "sha256": "f9f105b05330f324401cde87aac7cbb743eaffb811b3f1208ba793be7c07e757",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 0.9719357902295482
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                184,
                128
              ],
              "length": 188416,
              "sha256": "2159ca16db6e541be6d56fb34efdd8f45bd6267f733d5e0fe6ebab2de218d476",
              "finite": true,
              "abs_max": 43.3125,
              "mean_abs": 1.3785179991287093
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                184,
                128
              ],
              "length": 188416,
              "sha256": "fc466f319cb9c568ba864977f28264e47b2a2186c526a1f9d1115549f66f1a89",
              "finite": true,
              "abs_max": 181.875,
              "mean_abs": 14.72487152949717
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            184,
            128
          ],
          "length": 188416,
          "sha256": "0e563cf6ae09f8d67b265701f1bf7e4e321ff20c808371f2c937935e4d415d53",
          "finite": true,
          "abs_max": 434,
          "mean_abs": 3.8083155833468796
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            184,
            128
          ],
          "length": 188416,
          "sha256": "0540f3b806448c38ab0ec43103707231ab37d0ce47179f2e4156ecd4e91f1223",
          "finite": true,
          "abs_max": 1.513671875,
          "mean_abs": 0.07663912179407856
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            184,
            128
          ],
          "length": 188416,
          "sha256": "753bac9adc9f0d829034c8706696711d2e737979bccdf97f1edad7972568ae75",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.2226167110037869
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            184,
            128
          ],
          "length": 188416,
          "sha256": "f9f105b05330f324401cde87aac7cbb743eaffb811b3f1208ba793be7c07e757",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 0.9719357902295482
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            184,
            128
          ],
          "length": 188416,
          "sha256": "2159ca16db6e541be6d56fb34efdd8f45bd6267f733d5e0fe6ebab2de218d476",
          "finite": true,
          "abs_max": 43.3125,
          "mean_abs": 1.3785179991287093
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            184,
            128
          ],
          "length": 188416,
          "sha256": "fc466f319cb9c568ba864977f28264e47b2a2186c526a1f9d1115549f66f1a89",
          "finite": true,
          "abs_max": 181.875,
          "mean_abs": 14.72487152949717
        }
      ]
    },
    {
      "id": "wide_2obj_640x320_v3_cpu_single",
      "case_id": "wide_2obj_640x320",
      "contract": "v3",
      "provider": "cpu",
      "policy": "cpu_only",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": false,
      "vision_source": "computed",
      "vision_injected": false,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "cpu_only",
        "provider": "cpu",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": false,
        "strict_ep": false,
        "vision_provider": "cpu",
        "embed_provider": "cpu",
        "decoder_provider": "cpu",
        "mask_provider": "cpu",
        "graph_contract_version": "3",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 235,
      "image_tokens": 200,
      "prefill_chunks": 1,
      "kv_storage_len": 235,
      "attention_mask_lengths": [
        235
      ],
      "prefill_ms": 6909.036,
      "vision_finite": true,
      "vision_features": {
        "length": 409600,
        "sha256": "d60823335ea9c1db3fbc625f50a6a7f594afba445a56f7c2a6139736e0ee0592",
        "finite": true,
        "abs_max": 12.5,
        "mean_abs": 0.2932342777440499
      },
      "vision_deepstack": [
        {
          "length": 409600,
          "sha256": "3d1edf830736f044d180b7bf7ff124f23a8b081f9ce88c610fbb1f7c68b920c9",
          "finite": true,
          "abs_max": 17,
          "mean_abs": 0.392600398358627
        },
        {
          "length": 409600,
          "sha256": "0d97c00d93977574f6e6ad7192eb5e005ece4314fa0b9da74592f6bb2c2d2b7f",
          "finite": true,
          "abs_max": 8.890625,
          "mean_abs": 0.33640275120473234
        },
        {
          "length": 409600,
          "sha256": "6f1584ad6ba34980891d88f3324584d1658c3302f1412b95e6f71db85d7aed27",
          "finite": true,
          "abs_max": 17.546875,
          "mean_abs": 0.32900326526389106
        }
      ],
      "embeddings": {
        "length": 481280,
        "sha256": "8bf7cd411122c1a061b572d43de829753414d9bb58ac81bb2b4114fe1986b98d",
        "finite": true,
        "abs_max": 12.5,
        "mean_abs": 0.2530742021453408
      },
      "logits": {
        "length": 152680,
        "sha256": "78dce10b30f70c9c41d6cc057ba4edb80b353e12ee37fe46aab7815491969547",
        "finite": true,
        "abs_max": 23.671875,
        "mean_abs": 5.095891614554595
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.671875,
      "hidden": {
        "length": 2048,
        "sha256": "c6e4e381f45ac5a37659a68937203da0975425a3d06aefa5333d2626df3e663a",
        "finite": true,
        "abs_max": 345,
        "mean_abs": 81.20761241018772
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 235,
          "past_len": 0,
          "mask_len": 235,
          "embeddings": {
            "length": 481280,
            "sha256": "8bf7cd411122c1a061b572d43de829753414d9bb58ac81bb2b4114fe1986b98d",
            "finite": true,
            "abs_max": 12.5,
            "mean_abs": 0.2530742021453408
          },
          "logits": {
            "length": 152680,
            "sha256": "78dce10b30f70c9c41d6cc057ba4edb80b353e12ee37fe46aab7815491969547",
            "finite": true,
            "abs_max": 23.671875,
            "mean_abs": 5.095891614554595
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.671875,
          "hidden": {
            "length": 2048,
            "sha256": "c6e4e381f45ac5a37659a68937203da0975425a3d06aefa5333d2626df3e663a",
            "finite": true,
            "abs_max": 345,
            "mean_abs": 81.20761241018772
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "837059b8eaffa8bfd8a58eb9d986458e324bddca440cac293cd564874e263409",
              "finite": true,
              "abs_max": 439.5,
              "mean_abs": 3.8726915689858985
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "15b3d3c7b8533901575e1baffe0ca9b5bb616c910a865b1c3e6c0951ec65f10e",
              "finite": true,
              "abs_max": 1.513671875,
              "mean_abs": 0.0769319986389514
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "0728e1f567f94ec7f1767adfb3d595b1844b00a969ebad605d72fc52cef09e59",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2478554231099823
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "f5e7ba9c09be3f1bfbdc89c11bac7e3fe219dfd05c43a07989adea815c8a6856",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 0.9912550997662735
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "370295bbf5e8b3e70222fd6fa47f4660dbb2b57bcde5d7e7eb5bf906900345c3",
              "finite": true,
              "abs_max": 45.1875,
              "mean_abs": 1.382914452476952
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "c179f9ddfe5f39870498869e19270c58b0c5ccae067dc67aae5650e4bc8f7985",
              "finite": true,
              "abs_max": 177.625,
              "mean_abs": 14.167584220446805
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "837059b8eaffa8bfd8a58eb9d986458e324bddca440cac293cd564874e263409",
          "finite": true,
          "abs_max": 439.5,
          "mean_abs": 3.8726915689858985
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "15b3d3c7b8533901575e1baffe0ca9b5bb616c910a865b1c3e6c0951ec65f10e",
          "finite": true,
          "abs_max": 1.513671875,
          "mean_abs": 0.0769319986389514
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "0728e1f567f94ec7f1767adfb3d595b1844b00a969ebad605d72fc52cef09e59",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.2478554231099823
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "f5e7ba9c09be3f1bfbdc89c11bac7e3fe219dfd05c43a07989adea815c8a6856",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 0.9912550997662735
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "370295bbf5e8b3e70222fd6fa47f4660dbb2b57bcde5d7e7eb5bf906900345c3",
          "finite": true,
          "abs_max": 45.1875,
          "mean_abs": 1.382914452476952
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "c179f9ddfe5f39870498869e19270c58b0c5ccae067dc67aae5650e4bc8f7985",
          "finite": true,
          "abs_max": 177.625,
          "mean_abs": 14.167584220446805
        }
      ]
    },
    {
      "id": "wide_2obj_640x320_v3_cpu_vision_cuda",
      "case_id": "wide_2obj_640x320",
      "contract": "v3",
      "provider": "cpu",
      "policy": "cpu_only",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": false,
      "vision_source": "injected:wide_2obj_640x320_v3_cuda_single_ecpu",
      "vision_injected": true,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "cpu_only",
        "provider": "cpu",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": false,
        "strict_ep": false,
        "vision_provider": "cpu",
        "embed_provider": "cpu",
        "decoder_provider": "cpu",
        "mask_provider": "cpu",
        "graph_contract_version": "3",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 235,
      "image_tokens": 200,
      "prefill_chunks": 1,
      "kv_storage_len": 235,
      "attention_mask_lengths": [
        235
      ],
      "prefill_ms": 6925.827,
      "vision_finite": true,
      "vision_features": {
        "length": 409600,
        "sha256": "eb3648745b7852c6bcbf7740794f5d2abb01cfe0e239a799f83c1ef75b5c5c88",
        "finite": true,
        "abs_max": 12.5625,
        "mean_abs": 0.29330689201990023
      },
      "vision_deepstack": [
        {
          "length": 409600,
          "sha256": "a27d234584b75b34e27c598b7d1174b6ea9f2f8d91c57d8b712c55a2b16c7d78",
          "finite": true,
          "abs_max": 17.015625,
          "mean_abs": 0.3926503052609041
        },
        {
          "length": 409600,
          "sha256": "7ca09370da1619e7691e581bc0125de6402457b19c93c977772de17f8ecf4544",
          "finite": true,
          "abs_max": 8.890625,
          "mean_abs": 0.3364104261898319
        },
        {
          "length": 409600,
          "sha256": "450a7cca4909e12b6c6953c2c21d192b0f7a23b54f4c91c8915b7072ace32a84",
          "finite": true,
          "abs_max": 17.578125,
          "mean_abs": 0.32906359511835037
        }
      ],
      "embeddings": {
        "length": 481280,
        "sha256": "dd953314cc2d00c402ea8cafbc3ef5947077cb21f9f97cd77c6181f2bd59e038",
        "finite": true,
        "abs_max": 12.5625,
        "mean_abs": 0.25313600152904325
      },
      "logits": {
        "length": 152680,
        "sha256": "2428ab9c58b1c2034e03f08be46b1d0528072c4ea1a5a032a0d94c2e13887454",
        "finite": true,
        "abs_max": 23.671875,
        "mean_abs": 5.095517516624937
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.671875,
      "hidden": {
        "length": 2048,
        "sha256": "16dbcbc6113fd760ffe05a98dc81de27b2eadf4f763697d600bd9b33ccd03214",
        "finite": true,
        "abs_max": 345,
        "mean_abs": 81.2058134675026
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 235,
          "past_len": 0,
          "mask_len": 235,
          "embeddings": {
            "length": 481280,
            "sha256": "dd953314cc2d00c402ea8cafbc3ef5947077cb21f9f97cd77c6181f2bd59e038",
            "finite": true,
            "abs_max": 12.5625,
            "mean_abs": 0.25313600152904325
          },
          "logits": {
            "length": 152680,
            "sha256": "2428ab9c58b1c2034e03f08be46b1d0528072c4ea1a5a032a0d94c2e13887454",
            "finite": true,
            "abs_max": 23.671875,
            "mean_abs": 5.095517516624937
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.671875,
          "hidden": {
            "length": 2048,
            "sha256": "16dbcbc6113fd760ffe05a98dc81de27b2eadf4f763697d600bd9b33ccd03214",
            "finite": true,
            "abs_max": 345,
            "mean_abs": 81.2058134675026
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "76e89020e5aa2d934d1ea6688a9888656850b9fba5b2d5998ce269e237b0e9ec",
              "finite": true,
              "abs_max": 439.5,
              "mean_abs": 3.872755968664337
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "1bd743d91ff988c75ea4d337d6b2842391e997ed6f19a6e25f1173f1d7f181d5",
              "finite": true,
              "abs_max": 1.513671875,
              "mean_abs": 0.07693605493689748
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "94f083d9c531c1c9d9d8ae45b230be74f388515d4857b058b1c6e268115895e8",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2477711586217257
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "2c15068ed1730b30c0794de69c28a6ca3cbb608b924702e4beaa51e600e6541a",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 0.9909087195962747
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "3905826064b0934b62947f8864982c8cb7def95cef165ed923008e7a5c590cf2",
              "finite": true,
              "abs_max": 45.15625,
              "mean_abs": 1.382772884412639
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "0f8b44b51021dc1cbbfee7a9271a05320c3f0ef8b98531bde527721e6f4dc7aa",
              "finite": true,
              "abs_max": 177.625,
              "mean_abs": 14.163548590828407
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "76e89020e5aa2d934d1ea6688a9888656850b9fba5b2d5998ce269e237b0e9ec",
          "finite": true,
          "abs_max": 439.5,
          "mean_abs": 3.872755968664337
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "1bd743d91ff988c75ea4d337d6b2842391e997ed6f19a6e25f1173f1d7f181d5",
          "finite": true,
          "abs_max": 1.513671875,
          "mean_abs": 0.07693605493689748
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "94f083d9c531c1c9d9d8ae45b230be74f388515d4857b058b1c6e268115895e8",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.2477711586217257
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "2c15068ed1730b30c0794de69c28a6ca3cbb608b924702e4beaa51e600e6541a",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 0.9909087195962747
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "3905826064b0934b62947f8864982c8cb7def95cef165ed923008e7a5c590cf2",
          "finite": true,
          "abs_max": 45.15625,
          "mean_abs": 1.382772884412639
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "0f8b44b51021dc1cbbfee7a9271a05320c3f0ef8b98531bde527721e6f4dc7aa",
          "finite": true,
          "abs_max": 177.625,
          "mean_abs": 14.163548590828407
        }
      ]
    },
    {
      "id": "tall_1obj_320x640_v3_cpu_single",
      "case_id": "tall_1obj_320x640",
      "contract": "v3",
      "provider": "cpu",
      "policy": "cpu_only",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": false,
      "vision_source": "computed",
      "vision_injected": false,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "cpu_only",
        "provider": "cpu",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": false,
        "strict_ep": false,
        "vision_provider": "cpu",
        "embed_provider": "cpu",
        "decoder_provider": "cpu",
        "mask_provider": "cpu",
        "graph_contract_version": "3",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 235,
      "image_tokens": 200,
      "prefill_chunks": 1,
      "kv_storage_len": 235,
      "attention_mask_lengths": [
        235
      ],
      "prefill_ms": 6560.303,
      "vision_finite": true,
      "vision_features": {
        "length": 409600,
        "sha256": "5f9fef5c2561c3b03c7e57b49ba044b2be792568cf5aef458d10b2ad4d6f6ac6",
        "finite": true,
        "abs_max": 12.4921875,
        "mean_abs": 0.29496911498732514
      },
      "vision_deepstack": [
        {
          "length": 409600,
          "sha256": "edf30b27b1eae5eb1269670174c020aca05c76520f58aa8e08d8c0f1ab8579c5",
          "finite": true,
          "abs_max": 16.03125,
          "mean_abs": 0.4088658672512975
        },
        {
          "length": 409600,
          "sha256": "4b18c39072b6e51eabe999e55ea621e0837fe1458156828528de8525411a9906",
          "finite": true,
          "abs_max": 8.5078125,
          "mean_abs": 0.31396859766900886
        },
        {
          "length": 409600,
          "sha256": "6c7794e073b4c4381070ab1d71a443556944cdad64c0bd285e71b74635cbe9fc",
          "finite": true,
          "abs_max": 16.484375,
          "mean_abs": 0.3317494075142895
        }
      ],
      "embeddings": {
        "length": 481280,
        "sha256": "0d6b4d0f4fea5acecaf9f22637399bae1391b28421ea766244b3af4009ae5d58",
        "finite": true,
        "abs_max": 12.4921875,
        "mean_abs": 0.25455065937366017
      },
      "logits": {
        "length": 152680,
        "sha256": "cdaf9dc70fedfa1beb61c53d1948c4216284840be4abb4c92944be7f59fdd4a4",
        "finite": true,
        "abs_max": 23.921875,
        "mean_abs": 5.11221516171706
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.921875,
      "hidden": {
        "length": 2048,
        "sha256": "a26959e618b2834cba0c110ebfcae7775d7cd899a9f6eea366e1ece0865573ef",
        "finite": true,
        "abs_max": 342.25,
        "mean_abs": 82.3428258895874
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 235,
          "past_len": 0,
          "mask_len": 235,
          "embeddings": {
            "length": 481280,
            "sha256": "0d6b4d0f4fea5acecaf9f22637399bae1391b28421ea766244b3af4009ae5d58",
            "finite": true,
            "abs_max": 12.4921875,
            "mean_abs": 0.25455065937366017
          },
          "logits": {
            "length": 152680,
            "sha256": "cdaf9dc70fedfa1beb61c53d1948c4216284840be4abb4c92944be7f59fdd4a4",
            "finite": true,
            "abs_max": 23.921875,
            "mean_abs": 5.11221516171706
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.921875,
          "hidden": {
            "length": 2048,
            "sha256": "a26959e618b2834cba0c110ebfcae7775d7cd899a9f6eea366e1ece0865573ef",
            "finite": true,
            "abs_max": 342.25,
            "mean_abs": 82.3428258895874
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "f968d30c05ef293e3fec433291f49d132d6389a11803feada5895157ededf165",
              "finite": true,
              "abs_max": 432.25,
              "mean_abs": 3.8432915963046748
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "752812659043059aaee27d397dd4ea8d1ed940607338a7e645d79836746ec353",
              "finite": true,
              "abs_max": 1.513671875,
              "mean_abs": 0.07606030135103402
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "b6bff36418e6f9f93a86d25a870136ff8ae9ad75784b506cf23d9c1d215975d4",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2154296451443904
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "eb424d8c7a42c5acc9f3fe38da5a46b4d91b2af7d1141531b50b25989846650f",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 0.9519463782607419
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "301fd84fb9288e2540999712eb7a850231767e70cb5390dedb3694b55b9ecc4e",
              "finite": true,
              "abs_max": 47.9375,
              "mean_abs": 1.382262941631439
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "5b3acdc8e637d8e5754c46fe17a185cad9fede56ad831c6297e919784bf29e03",
              "finite": true,
              "abs_max": 173.375,
              "mean_abs": 14.605725170488647
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "f968d30c05ef293e3fec433291f49d132d6389a11803feada5895157ededf165",
          "finite": true,
          "abs_max": 432.25,
          "mean_abs": 3.8432915963046748
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "752812659043059aaee27d397dd4ea8d1ed940607338a7e645d79836746ec353",
          "finite": true,
          "abs_max": 1.513671875,
          "mean_abs": 0.07606030135103402
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "b6bff36418e6f9f93a86d25a870136ff8ae9ad75784b506cf23d9c1d215975d4",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.2154296451443904
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "eb424d8c7a42c5acc9f3fe38da5a46b4d91b2af7d1141531b50b25989846650f",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 0.9519463782607419
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "301fd84fb9288e2540999712eb7a850231767e70cb5390dedb3694b55b9ecc4e",
          "finite": true,
          "abs_max": 47.9375,
          "mean_abs": 1.382262941631439
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "5b3acdc8e637d8e5754c46fe17a185cad9fede56ad831c6297e919784bf29e03",
          "finite": true,
          "abs_max": 173.375,
          "mean_abs": 14.605725170488647
        }
      ]
    },
    {
      "id": "tall_1obj_320x640_v3_cpu_vision_cuda",
      "case_id": "tall_1obj_320x640",
      "contract": "v3",
      "provider": "cpu",
      "policy": "cpu_only",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": false,
      "vision_source": "injected:tall_1obj_320x640_v3_cuda_single_ecpu",
      "vision_injected": true,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "cpu_only",
        "provider": "cpu",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": false,
        "strict_ep": false,
        "vision_provider": "cpu",
        "embed_provider": "cpu",
        "decoder_provider": "cpu",
        "mask_provider": "cpu",
        "graph_contract_version": "3",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 235,
      "image_tokens": 200,
      "prefill_chunks": 1,
      "kv_storage_len": 235,
      "attention_mask_lengths": [
        235
      ],
      "prefill_ms": 6548.525,
      "vision_finite": true,
      "vision_features": {
        "length": 409600,
        "sha256": "0dca2e59d9c7498bcdd7d76aac82a9cec30916d7f615f36563ae0a764e5521e9",
        "finite": true,
        "abs_max": 12.484375,
        "mean_abs": 0.29499507599932256
      },
      "vision_deepstack": [
        {
          "length": 409600,
          "sha256": "b5c48c616de7ce5ba8b37bca4b74f3117cd5f1da52eea028e35c3b422911ed8f",
          "finite": true,
          "abs_max": 16.03125,
          "mean_abs": 0.408926178967813
        },
        {
          "length": 409600,
          "sha256": "eb27c3bddfc37a13a1869e49727df44410a84f0e5473b140d7d15e1eff1aa938",
          "finite": true,
          "abs_max": 8.5078125,
          "mean_abs": 0.3139669696908095
        },
        {
          "length": 409600,
          "sha256": "dd024391c1feb053f61e0b9ec62ffbe955b7b956a51ea31af2bba75b64ca3fe0",
          "finite": true,
          "abs_max": 16.453125,
          "mean_abs": 0.3317047501160414
        }
      ],
      "embeddings": {
        "length": 481280,
        "sha256": "ee351dfdd9614b62081ed6bfef829b45fccea4846b30cf66a8bdebed4e6beafb",
        "finite": true,
        "abs_max": 12.484375,
        "mean_abs": 0.2545727538519559
      },
      "logits": {
        "length": 152680,
        "sha256": "d4202d0b1fafa38a357bf03457e7a262f5dd61bfb40331205f88a8972cae2fc4",
        "finite": true,
        "abs_max": 23.921875,
        "mean_abs": 5.111956901815914
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.921875,
      "hidden": {
        "length": 2048,
        "sha256": "14a3a460469a8440159242ea872c7bd8a59499fccbe2e9aab3479f69bf1d8a64",
        "finite": true,
        "abs_max": 342.25,
        "mean_abs": 82.34544938802719
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 235,
          "past_len": 0,
          "mask_len": 235,
          "embeddings": {
            "length": 481280,
            "sha256": "ee351dfdd9614b62081ed6bfef829b45fccea4846b30cf66a8bdebed4e6beafb",
            "finite": true,
            "abs_max": 12.484375,
            "mean_abs": 0.2545727538519559
          },
          "logits": {
            "length": 152680,
            "sha256": "d4202d0b1fafa38a357bf03457e7a262f5dd61bfb40331205f88a8972cae2fc4",
            "finite": true,
            "abs_max": 23.921875,
            "mean_abs": 5.111956901815914
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.921875,
          "hidden": {
            "length": 2048,
            "sha256": "14a3a460469a8440159242ea872c7bd8a59499fccbe2e9aab3479f69bf1d8a64",
            "finite": true,
            "abs_max": 342.25,
            "mean_abs": 82.34544938802719
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "56ceb6a87fe46dca19b0cc226e8a02cfa28730c8442ae7769d2b90e10a8ce186",
              "finite": true,
              "abs_max": 432.25,
              "mean_abs": 3.8433622382251804
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "c15709e5ade87682187da6234752cd55e893e8e43d753ae976cfb8165fe584d6",
              "finite": true,
              "abs_max": 1.513671875,
              "mean_abs": 0.07607294392643218
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "2cf09e37eeb5a1e5133f4be231f01e1549243198e67aa6e545118268cb93bb9f",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.215379507655149
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "7d5235c1c86a773d031e1975da1e0954a7864e85dd0855e96322d9f8f2a98bb6",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 0.9517165963146638
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "812e9d12df73cfe488b0b514c522d8cb1a9f2365b7dc067005e7bb1b7d3a794e",
              "finite": true,
              "abs_max": 47.75,
              "mean_abs": 1.3824023333462352
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "3a9fff4dad2ba3e295fc03cdb1a88b8808cdbfe195741106a60ff8633fd5ca49",
              "finite": true,
              "abs_max": 173.375,
              "mean_abs": 14.615839087095686
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "56ceb6a87fe46dca19b0cc226e8a02cfa28730c8442ae7769d2b90e10a8ce186",
          "finite": true,
          "abs_max": 432.25,
          "mean_abs": 3.8433622382251804
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "c15709e5ade87682187da6234752cd55e893e8e43d753ae976cfb8165fe584d6",
          "finite": true,
          "abs_max": 1.513671875,
          "mean_abs": 0.07607294392643218
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "2cf09e37eeb5a1e5133f4be231f01e1549243198e67aa6e545118268cb93bb9f",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.215379507655149
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "7d5235c1c86a773d031e1975da1e0954a7864e85dd0855e96322d9f8f2a98bb6",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 0.9517165963146638
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "812e9d12df73cfe488b0b514c522d8cb1a9f2365b7dc067005e7bb1b7d3a794e",
          "finite": true,
          "abs_max": 47.75,
          "mean_abs": 1.3824023333462352
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "3a9fff4dad2ba3e295fc03cdb1a88b8808cdbfe195741106a60ff8633fd5ca49",
          "finite": true,
          "abs_max": 173.375,
          "mean_abs": 14.615839087095686
        }
      ]
    },
    {
      "id": "extreme_wide_1024x96_v3_cpu_single",
      "case_id": "extreme_wide_1024x96",
      "contract": "v3",
      "provider": "cpu",
      "policy": "cpu_only",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": false,
      "vision_source": "computed",
      "vision_injected": false,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "cpu_only",
        "provider": "cpu",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": false,
        "strict_ep": false,
        "vision_provider": "cpu",
        "embed_provider": "cpu",
        "decoder_provider": "cpu",
        "mask_provider": "cpu",
        "graph_contract_version": "3",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 131,
      "image_tokens": 96,
      "prefill_chunks": 1,
      "kv_storage_len": 131,
      "attention_mask_lengths": [
        131
      ],
      "prefill_ms": 3724.999,
      "vision_finite": true,
      "vision_features": {
        "length": 196608,
        "sha256": "bd9c3a77014fbcd2b67b9f6e3a70b73b9968e70357fac4503200a9abdc70e23a",
        "finite": true,
        "abs_max": 10.6171875,
        "mean_abs": 0.25263990814770904
      },
      "vision_deepstack": [
        {
          "length": 196608,
          "sha256": "5afa6ea3230d7819d2d4de7c40ec5a4b6f96fdfe517d159f54156a943e8c9900",
          "finite": true,
          "abs_max": 14.109375,
          "mean_abs": 0.34270048916429613
        },
        {
          "length": 196608,
          "sha256": "b3e37dac8bbda0aa00c5cffa222e7f65b229a5f3a80eea3839219d51cb07d6e7",
          "finite": true,
          "abs_max": 7.109375,
          "mean_abs": 0.3343553811128004
        },
        {
          "length": 196608,
          "sha256": "dc6b0acede871278afc8703ef159bd6b5faab517a447722e0c75cc6d19dfddf3",
          "finite": true,
          "abs_max": 10.5859375,
          "mean_abs": 0.30010486537715525
        }
      ],
      "embeddings": {
        "length": 268288,
        "sha256": "7e17b432039d945a7401dcdf5380bfdd967b3f8fcf1c5d9225857c619c8aac9c",
        "finite": true,
        "abs_max": 10.6171875,
        "mean_abs": 0.1914428483780548
      },
      "logits": {
        "length": 152680,
        "sha256": "73329b9b60c14fa0b1cb2e8e4da76754d0d65e2344766a7ba1e8c7ee64ab58a6",
        "finite": true,
        "abs_max": 23.375,
        "mean_abs": 5.279044370800218
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.375,
      "hidden": {
        "length": 2048,
        "sha256": "c6b4c247244bf7b28d17aa3882e82937400ef57becc675b85264be4806f660c7",
        "finite": true,
        "abs_max": 343.25,
        "mean_abs": 81.95971965789795
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 131,
          "past_len": 0,
          "mask_len": 131,
          "embeddings": {
            "length": 268288,
            "sha256": "7e17b432039d945a7401dcdf5380bfdd967b3f8fcf1c5d9225857c619c8aac9c",
            "finite": true,
            "abs_max": 10.6171875,
            "mean_abs": 0.1914428483780548
          },
          "logits": {
            "length": 152680,
            "sha256": "73329b9b60c14fa0b1cb2e8e4da76754d0d65e2344766a7ba1e8c7ee64ab58a6",
            "finite": true,
            "abs_max": 23.375,
            "mean_abs": 5.279044370800218
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.375,
          "hidden": {
            "length": 2048,
            "sha256": "c6b4c247244bf7b28d17aa3882e82937400ef57becc675b85264be4806f660c7",
            "finite": true,
            "abs_max": 343.25,
            "mean_abs": 81.95971965789795
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                131,
                128
              ],
              "length": 134144,
              "sha256": "6f4fc94dfee94e58ab014934cbaa514a7494f973cfd35cdfbb1e057ddee9d59c",
              "finite": true,
              "abs_max": 449.5,
              "mean_abs": 3.8093538701464067
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                131,
                128
              ],
              "length": 134144,
              "sha256": "77a162f9d2c1f1b935777b391757e368865be4fd93e361297474c3f63335c505",
              "finite": true,
              "abs_max": 1.513671875,
              "mean_abs": 0.07728328798694949
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                131,
                128
              ],
              "length": 134144,
              "sha256": "3d11b928e7068c9d2ded295fe875b6366f584edc9aa4b368e946524baf5ec1ec",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2283620993368582
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                131,
                128
              ],
              "length": 134144,
              "sha256": "94fd1f8040ee4b059ffbda4bb30601ba1fb995eca3d6f1b6407e96239040f881",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.002284103345556
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                131,
                128
              ],
              "length": 134144,
              "sha256": "acca2497978e691ab7d0bab0924d6e17bad7e2305dbbadef44b5408bb794a071",
              "finite": true,
              "abs_max": 45,
              "mean_abs": 1.3520498201881983
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                131,
                128
              ],
              "length": 134144,
              "sha256": "ad610398b332215aedda4c298fbcd6c23fd8398e1d3a7543636da37f745fca07",
              "finite": true,
              "abs_max": 174.25,
              "mean_abs": 15.175101494996005
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            131,
            128
          ],
          "length": 134144,
          "sha256": "6f4fc94dfee94e58ab014934cbaa514a7494f973cfd35cdfbb1e057ddee9d59c",
          "finite": true,
          "abs_max": 449.5,
          "mean_abs": 3.8093538701464067
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            131,
            128
          ],
          "length": 134144,
          "sha256": "77a162f9d2c1f1b935777b391757e368865be4fd93e361297474c3f63335c505",
          "finite": true,
          "abs_max": 1.513671875,
          "mean_abs": 0.07728328798694949
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            131,
            128
          ],
          "length": 134144,
          "sha256": "3d11b928e7068c9d2ded295fe875b6366f584edc9aa4b368e946524baf5ec1ec",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.2283620993368582
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            131,
            128
          ],
          "length": 134144,
          "sha256": "94fd1f8040ee4b059ffbda4bb30601ba1fb995eca3d6f1b6407e96239040f881",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 1.002284103345556
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            131,
            128
          ],
          "length": 134144,
          "sha256": "acca2497978e691ab7d0bab0924d6e17bad7e2305dbbadef44b5408bb794a071",
          "finite": true,
          "abs_max": 45,
          "mean_abs": 1.3520498201881983
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            131,
            128
          ],
          "length": 134144,
          "sha256": "ad610398b332215aedda4c298fbcd6c23fd8398e1d3a7543636da37f745fca07",
          "finite": true,
          "abs_max": 174.25,
          "mean_abs": 15.175101494996005
        }
      ]
    },
    {
      "id": "extreme_wide_1024x96_v3_cpu_vision_cuda",
      "case_id": "extreme_wide_1024x96",
      "contract": "v3",
      "provider": "cpu",
      "policy": "cpu_only",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": false,
      "vision_source": "injected:extreme_wide_1024x96_v3_cuda_single_ecpu",
      "vision_injected": true,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "cpu_only",
        "provider": "cpu",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": false,
        "strict_ep": false,
        "vision_provider": "cpu",
        "embed_provider": "cpu",
        "decoder_provider": "cpu",
        "mask_provider": "cpu",
        "graph_contract_version": "3",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 131,
      "image_tokens": 96,
      "prefill_chunks": 1,
      "kv_storage_len": 131,
      "attention_mask_lengths": [
        131
      ],
      "prefill_ms": 3712.239,
      "vision_finite": true,
      "vision_features": {
        "length": 196608,
        "sha256": "6834f47b01207f532fe6286d16ac012dc481215b86574b126d04a21b111d011e",
        "finite": true,
        "abs_max": 10.65625,
        "mean_abs": 0.25305825923593755
      },
      "vision_deepstack": [
        {
          "length": 196608,
          "sha256": "4a7f793d71a80aa1dba3e876e77a200be62550c1d18deca7fe1e8969a978c56e",
          "finite": true,
          "abs_max": 14.109375,
          "mean_abs": 0.3426294748833243
        },
        {
          "length": 196608,
          "sha256": "8cef23348cbf55bb2a49ff8a57fe37e57868d762f37a9fbe6f839ccadf08a5c4",
          "finite": true,
          "abs_max": 7.08203125,
          "mean_abs": 0.33432008091858734
        },
        {
          "length": 196608,
          "sha256": "54f7e80d4b17ef787345c296178b8d46eb20f5862267fc8e2b7dad62a16a56b1",
          "finite": true,
          "abs_max": 10.5859375,
          "mean_abs": 0.2997623438953572
        }
      ],
      "embeddings": {
        "length": 268288,
        "sha256": "daecfdad70f07b73092de4eb5981453a532d1795b876212cb0adcaf1d8bbaf04",
        "finite": true,
        "abs_max": 10.65625,
        "mean_abs": 0.1917494262747719
      },
      "logits": {
        "length": 152680,
        "sha256": "84f6b82e84ceefbaf8b4c9c119bb1d7655711d51daf17bfd22d3f25bd24f432c",
        "finite": true,
        "abs_max": 23.390625,
        "mean_abs": 5.281020752891199
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.390625,
      "hidden": {
        "length": 2048,
        "sha256": "628cddf650ebc543b21f5314f010f6618c0a8d0ef005e1b74dc0d73671b7b54c",
        "finite": true,
        "abs_max": 343.5,
        "mean_abs": 81.97392219305038
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 131,
          "past_len": 0,
          "mask_len": 131,
          "embeddings": {
            "length": 268288,
            "sha256": "daecfdad70f07b73092de4eb5981453a532d1795b876212cb0adcaf1d8bbaf04",
            "finite": true,
            "abs_max": 10.65625,
            "mean_abs": 0.1917494262747719
          },
          "logits": {
            "length": 152680,
            "sha256": "84f6b82e84ceefbaf8b4c9c119bb1d7655711d51daf17bfd22d3f25bd24f432c",
            "finite": true,
            "abs_max": 23.390625,
            "mean_abs": 5.281020752891199
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.390625,
          "hidden": {
            "length": 2048,
            "sha256": "628cddf650ebc543b21f5314f010f6618c0a8d0ef005e1b74dc0d73671b7b54c",
            "finite": true,
            "abs_max": 343.5,
            "mean_abs": 81.97392219305038
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                131,
                128
              ],
              "length": 134144,
              "sha256": "2cab157ed547e5b23f7959c8c3a228e38dc0cc01df67c3d98a234d08fc362716",
              "finite": true,
              "abs_max": 449.75,
              "mean_abs": 3.809394368963611
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                131,
                128
              ],
              "length": 134144,
              "sha256": "86e53885d82cde5718475bbe3513d154209fd5042fc70e8d73918aed07bfc2d8",
              "finite": true,
              "abs_max": 1.513671875,
              "mean_abs": 0.07727757947633171
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                131,
                128
              ],
              "length": 134144,
              "sha256": "18ac88fe6b3aad25f44ba62254d1b6f9fadc44ffc886b582edbf01531c50cb2e",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2282334317511858
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                131,
                128
              ],
              "length": 134144,
              "sha256": "288d4ac8662df56f9425e8a97d7152eab258dc8a82454647f3aa70c7d862d9db",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 0.9991815876627149
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                131,
                128
              ],
              "length": 134144,
              "sha256": "3cafafe418c8d1dba7893bb9c8c996531850b31ac3f7d67d0b3c20965f57807b",
              "finite": true,
              "abs_max": 44.96875,
              "mean_abs": 1.3519618580893629
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                131,
                128
              ],
              "length": 134144,
              "sha256": "ac28592ae756ed2151f3fb88d47c0ef1bbaef844ccd0b4025ff3e798020113b7",
              "finite": true,
              "abs_max": 174.25,
              "mean_abs": 15.168482325197099
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            131,
            128
          ],
          "length": 134144,
          "sha256": "2cab157ed547e5b23f7959c8c3a228e38dc0cc01df67c3d98a234d08fc362716",
          "finite": true,
          "abs_max": 449.75,
          "mean_abs": 3.809394368963611
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            131,
            128
          ],
          "length": 134144,
          "sha256": "86e53885d82cde5718475bbe3513d154209fd5042fc70e8d73918aed07bfc2d8",
          "finite": true,
          "abs_max": 1.513671875,
          "mean_abs": 0.07727757947633171
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            131,
            128
          ],
          "length": 134144,
          "sha256": "18ac88fe6b3aad25f44ba62254d1b6f9fadc44ffc886b582edbf01531c50cb2e",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.2282334317511858
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            131,
            128
          ],
          "length": 134144,
          "sha256": "288d4ac8662df56f9425e8a97d7152eab258dc8a82454647f3aa70c7d862d9db",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 0.9991815876627149
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            131,
            128
          ],
          "length": 134144,
          "sha256": "3cafafe418c8d1dba7893bb9c8c996531850b31ac3f7d67d0b3c20965f57807b",
          "finite": true,
          "abs_max": 44.96875,
          "mean_abs": 1.3519618580893629
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            131,
            128
          ],
          "length": 134144,
          "sha256": "ac28592ae756ed2151f3fb88d47c0ef1bbaef844ccd0b4025ff3e798020113b7",
          "finite": true,
          "abs_max": 174.25,
          "mean_abs": 15.168482325197099
        }
      ]
    },
    {
      "id": "ocr_chinese_512x256_v3_cpu_single",
      "case_id": "ocr_chinese_512x256",
      "contract": "v3",
      "provider": "cpu",
      "policy": "cpu_only",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": false,
      "vision_source": "computed",
      "vision_injected": false,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "cpu_only",
        "provider": "cpu",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": false,
        "strict_ep": false,
        "vision_provider": "cpu",
        "embed_provider": "cpu",
        "decoder_provider": "cpu",
        "mask_provider": "cpu",
        "graph_contract_version": "3",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 157,
      "image_tokens": 128,
      "prefill_chunks": 1,
      "kv_storage_len": 157,
      "attention_mask_lengths": [
        157
      ],
      "prefill_ms": 4434.635,
      "vision_finite": true,
      "vision_features": {
        "length": 262144,
        "sha256": "3437db6ad9046bc8dbf6a897fa091b5a7f588f3326494436b78d657a2583bf7d",
        "finite": true,
        "abs_max": 9.4609375,
        "mean_abs": 0.30581971127480756
      },
      "vision_deepstack": [
        {
          "length": 262144,
          "sha256": "9c7be74a0065420801d74c7b3c6e25c295be050823c39a49ab2cacf64ad4c3ba",
          "finite": true,
          "abs_max": 14.25,
          "mean_abs": 0.35858395422860667
        },
        {
          "length": 262144,
          "sha256": "0709bbef30eebb61a10a38e849f1e82f493c1800ad44cea52452abef6a2ef069",
          "finite": true,
          "abs_max": 7.39453125,
          "mean_abs": 0.310243793943755
        },
        {
          "length": 262144,
          "sha256": "af3d323de3444cda6ec4ea16959c821155e408499efc8a1bbd9640944317b2c4",
          "finite": true,
          "abs_max": 12.2421875,
          "mean_abs": 0.28264735001312147
        }
      ],
      "embeddings": {
        "length": 321536,
        "sha256": "d46bfb69a7d2528e92e8245255076466e9378302b1cc54cda8e1ef3aec0600b3",
        "finite": true,
        "abs_max": 9.4609375,
        "mean_abs": 0.25358208212360095
      },
      "logits": {
        "length": 152680,
        "sha256": "93d1dbaff5080b5d7a9b9d4aa4fb9fe978bb005f1ef38fc250201175fa3ab271",
        "finite": true,
        "abs_max": 22.140625,
        "mean_abs": 5.568598784056983
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 22.140625,
      "hidden": {
        "length": 2048,
        "sha256": "5355f0839546efe11b7d2a3c30a6fd9291ee94afb58bfc262089b52dc3e23e2d",
        "finite": true,
        "abs_max": 293,
        "mean_abs": 79.95089358091354
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 157,
          "past_len": 0,
          "mask_len": 157,
          "embeddings": {
            "length": 321536,
            "sha256": "d46bfb69a7d2528e92e8245255076466e9378302b1cc54cda8e1ef3aec0600b3",
            "finite": true,
            "abs_max": 9.4609375,
            "mean_abs": 0.25358208212360095
          },
          "logits": {
            "length": 152680,
            "sha256": "93d1dbaff5080b5d7a9b9d4aa4fb9fe978bb005f1ef38fc250201175fa3ab271",
            "finite": true,
            "abs_max": 22.140625,
            "mean_abs": 5.568598784056983
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 22.140625,
          "hidden": {
            "length": 2048,
            "sha256": "5355f0839546efe11b7d2a3c30a6fd9291ee94afb58bfc262089b52dc3e23e2d",
            "finite": true,
            "abs_max": 293,
            "mean_abs": 79.95089358091354
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                157,
                128
              ],
              "length": 160768,
              "sha256": "f3dbe1aec6534bdd5c6dca55df8ff7d2d73fe55d03ba8ffbd01617fa704242c1",
              "finite": true,
              "abs_max": 445.5,
              "mean_abs": 3.8632706402275256
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                157,
                128
              ],
              "length": 160768,
              "sha256": "059b43f9e3742166570ddc51e46c4f6d6445acfee69907a0dd0ef1ee66ea464d",
              "finite": true,
              "abs_max": 1.513671875,
              "mean_abs": 0.07994524995458259
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                157,
                128
              ],
              "length": 160768,
              "sha256": "df26cd0f806e12097b821654e59b503c9795c62783484287a057e149c48c4924",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.238169733874995
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                157,
                128
              ],
              "length": 160768,
              "sha256": "eca9809226600faa442f7e71277a37f9aaac87b2b6aa8a92a13fa076358d5b80",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.0450711423408086
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                157,
                128
              ],
              "length": 160768,
              "sha256": "3d01db14a53ef4d27bbac89e4f71c0efffe81a1847b479f2949e23d2e0622ad4",
              "finite": true,
              "abs_max": 41.59375,
              "mean_abs": 1.364567969991695
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                157,
                128
              ],
              "length": 160768,
              "sha256": "5c0b558f6fd520c09b975b51d8a445128c9f0b483454eb2f3fb80cdfeeea481c",
              "finite": true,
              "abs_max": 165.75,
              "mean_abs": 14.291663863116305
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            157,
            128
          ],
          "length": 160768,
          "sha256": "f3dbe1aec6534bdd5c6dca55df8ff7d2d73fe55d03ba8ffbd01617fa704242c1",
          "finite": true,
          "abs_max": 445.5,
          "mean_abs": 3.8632706402275256
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            157,
            128
          ],
          "length": 160768,
          "sha256": "059b43f9e3742166570ddc51e46c4f6d6445acfee69907a0dd0ef1ee66ea464d",
          "finite": true,
          "abs_max": 1.513671875,
          "mean_abs": 0.07994524995458259
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            157,
            128
          ],
          "length": 160768,
          "sha256": "df26cd0f806e12097b821654e59b503c9795c62783484287a057e149c48c4924",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.238169733874995
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            157,
            128
          ],
          "length": 160768,
          "sha256": "eca9809226600faa442f7e71277a37f9aaac87b2b6aa8a92a13fa076358d5b80",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 1.0450711423408086
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            157,
            128
          ],
          "length": 160768,
          "sha256": "3d01db14a53ef4d27bbac89e4f71c0efffe81a1847b479f2949e23d2e0622ad4",
          "finite": true,
          "abs_max": 41.59375,
          "mean_abs": 1.364567969991695
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            157,
            128
          ],
          "length": 160768,
          "sha256": "5c0b558f6fd520c09b975b51d8a445128c9f0b483454eb2f3fb80cdfeeea481c",
          "finite": true,
          "abs_max": 165.75,
          "mean_abs": 14.291663863116305
        }
      ]
    },
    {
      "id": "ocr_chinese_512x256_v3_cpu_vision_cuda",
      "case_id": "ocr_chinese_512x256",
      "contract": "v3",
      "provider": "cpu",
      "policy": "cpu_only",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": false,
      "vision_source": "injected:ocr_chinese_512x256_v3_cuda_single_ecpu",
      "vision_injected": true,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "cpu_only",
        "provider": "cpu",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": false,
        "strict_ep": false,
        "vision_provider": "cpu",
        "embed_provider": "cpu",
        "decoder_provider": "cpu",
        "mask_provider": "cpu",
        "graph_contract_version": "3",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 157,
      "image_tokens": 128,
      "prefill_chunks": 1,
      "kv_storage_len": 157,
      "attention_mask_lengths": [
        157
      ],
      "prefill_ms": 4483.111,
      "vision_finite": true,
      "vision_features": {
        "length": 262144,
        "sha256": "1b1b6cfad22c43ab0d3488780c04754590140fd963c51dd0317d75a5691df4e3",
        "finite": true,
        "abs_max": 9.4140625,
        "mean_abs": 0.30530647789669274
      },
      "vision_deepstack": [
        {
          "length": 262144,
          "sha256": "f9c59d0aaf4b25d05b8109b6fc6d2dd8c0037245d2964e6c6fb875918fda1ada",
          "finite": true,
          "abs_max": 14.25,
          "mean_abs": 0.358685210683916
        },
        {
          "length": 262144,
          "sha256": "df13c0ec35a66339980fff88b7c9a7ae7c3163105058524da8c4c6becc3a6f09",
          "finite": true,
          "abs_max": 7.40234375,
          "mean_abs": 0.31044720150066496
        },
        {
          "length": 262144,
          "sha256": "31bd64ae10a1cf37ceb21894027888d7931e41b7d3a94dc1d89ce323385a33a5",
          "finite": true,
          "abs_max": 12.2734375,
          "mean_abs": 0.2832073035681333
        }
      ],
      "embeddings": {
        "length": 321536,
        "sha256": "eaea91213f0516533c30ec228692a4685b9ade0fccebc55b0de3c75a8479a54c",
        "finite": true,
        "abs_max": 9.4140625,
        "mean_abs": 0.25316364981532896
      },
      "logits": {
        "length": 152680,
        "sha256": "24e1cca22259339694d0b7f11ee617cbec15be515bd8346fb26b3de76c28fc71",
        "finite": true,
        "abs_max": 22.140625,
        "mean_abs": 5.576236258923836
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 22.140625,
      "hidden": {
        "length": 2048,
        "sha256": "3bed0a9e4a7178bd650b14441fad94f7f699460e6e5a58c0a6020278a4a39269",
        "finite": true,
        "abs_max": 293,
        "mean_abs": 79.96243965625763
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 157,
          "past_len": 0,
          "mask_len": 157,
          "embeddings": {
            "length": 321536,
            "sha256": "eaea91213f0516533c30ec228692a4685b9ade0fccebc55b0de3c75a8479a54c",
            "finite": true,
            "abs_max": 9.4140625,
            "mean_abs": 0.25316364981532896
          },
          "logits": {
            "length": 152680,
            "sha256": "24e1cca22259339694d0b7f11ee617cbec15be515bd8346fb26b3de76c28fc71",
            "finite": true,
            "abs_max": 22.140625,
            "mean_abs": 5.576236258923836
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 22.140625,
          "hidden": {
            "length": 2048,
            "sha256": "3bed0a9e4a7178bd650b14441fad94f7f699460e6e5a58c0a6020278a4a39269",
            "finite": true,
            "abs_max": 293,
            "mean_abs": 79.96243965625763
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                157,
                128
              ],
              "length": 160768,
              "sha256": "7c5497f9abb4078280f683d8af19d08d12dd9f8dbce8931b4674744892b4fe37",
              "finite": true,
              "abs_max": 445.5,
              "mean_abs": 3.863178948388334
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                157,
                128
              ],
              "length": 160768,
              "sha256": "4985e075270a8fec2d4868c38769a2b538ceccac5ea673f921eec5ca981b2d14",
              "finite": true,
              "abs_max": 1.513671875,
              "mean_abs": 0.0798980268218946
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                157,
                128
              ],
              "length": 160768,
              "sha256": "3c0e20f050d8bcbdd5a78ae3272a602c2c381576fa52f70b174f53651b5f41fc",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.239136248512585
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                157,
                128
              ],
              "length": 160768,
              "sha256": "65d4bcdf235a7d9b12a473c5412891663f87aa1be3f8223f418917bfc081b501",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.0406877554784038
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                157,
                128
              ],
              "length": 160768,
              "sha256": "2f9869ce2d47fb349cf26d5ebe5e675ab7fb4533bb82aa77cd7c47f8de284337",
              "finite": true,
              "abs_max": 41.59375,
              "mean_abs": 1.3645706247337381
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                157,
                128
              ],
              "length": 160768,
              "sha256": "f3d91577b4d2ccb4e14b410b8028a266804abbff230b9ccf88c626016ab3a23a",
              "finite": true,
              "abs_max": 165.25,
              "mean_abs": 14.276469260317741
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            157,
            128
          ],
          "length": 160768,
          "sha256": "7c5497f9abb4078280f683d8af19d08d12dd9f8dbce8931b4674744892b4fe37",
          "finite": true,
          "abs_max": 445.5,
          "mean_abs": 3.863178948388334
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            157,
            128
          ],
          "length": 160768,
          "sha256": "4985e075270a8fec2d4868c38769a2b538ceccac5ea673f921eec5ca981b2d14",
          "finite": true,
          "abs_max": 1.513671875,
          "mean_abs": 0.0798980268218946
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            157,
            128
          ],
          "length": 160768,
          "sha256": "3c0e20f050d8bcbdd5a78ae3272a602c2c381576fa52f70b174f53651b5f41fc",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.239136248512585
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            157,
            128
          ],
          "length": 160768,
          "sha256": "65d4bcdf235a7d9b12a473c5412891663f87aa1be3f8223f418917bfc081b501",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 1.0406877554784038
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            157,
            128
          ],
          "length": 160768,
          "sha256": "2f9869ce2d47fb349cf26d5ebe5e675ab7fb4533bb82aa77cd7c47f8de284337",
          "finite": true,
          "abs_max": 41.59375,
          "mean_abs": 1.3645706247337381
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            157,
            128
          ],
          "length": 160768,
          "sha256": "f3d91577b4d2ccb4e14b410b8028a266804abbff230b9ccf88c626016ab3a23a",
          "finite": true,
          "abs_max": 165.25,
          "mean_abs": 14.276469260317741
        }
      ]
    },
    {
      "id": "blank_empty_320x192_v3_cpu_single",
      "case_id": "blank_empty_320x192",
      "contract": "v3",
      "provider": "cpu",
      "policy": "cpu_only",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": false,
      "vision_source": "computed",
      "vision_injected": false,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "cpu_only",
        "provider": "cpu",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": false,
        "strict_ep": false,
        "vision_provider": "cpu",
        "embed_provider": "cpu",
        "decoder_provider": "cpu",
        "mask_provider": "cpu",
        "graph_contract_version": "3",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 95,
      "image_tokens": 60,
      "prefill_chunks": 1,
      "kv_storage_len": 95,
      "attention_mask_lengths": [
        95
      ],
      "prefill_ms": 2682.797,
      "vision_finite": true,
      "vision_features": {
        "length": 122880,
        "sha256": "f7b87abbb4529a71375f7da4a8be294340127ecabeda536d92b1daf1dbe114ea",
        "finite": true,
        "abs_max": 9.9296875,
        "mean_abs": 0.233534800230215
      },
      "vision_deepstack": [
        {
          "length": 122880,
          "sha256": "7be97ceb88a29b70b2c6fea4b123dff40de711cde958c90d89e9567b7cfa1e58",
          "finite": true,
          "abs_max": 11.3203125,
          "mean_abs": 0.36608547594369156
        },
        {
          "length": 122880,
          "sha256": "5472b2fb5033352fe4aafcd19b0af232f69be965fe1a8ff2051ee433c06ac2bc",
          "finite": true,
          "abs_max": 5.22265625,
          "mean_abs": 0.36309549084301884
        },
        {
          "length": 122880,
          "sha256": "9075bf5b6cf386acc0f62c43c9cb73fe58673b6b1b7caf0fee7ede02f79ae574",
          "finite": true,
          "abs_max": 14.0078125,
          "mean_abs": 0.3602417267684359
        }
      ],
      "embeddings": {
        "length": 194560,
        "sha256": "0d2c57156325553f701635ea6826cf4269266b1b12f28a9650e866352c7e3968",
        "finite": true,
        "abs_max": 9.9296875,
        "mean_abs": 0.15618599967534752
      },
      "logits": {
        "length": 152680,
        "sha256": "1ef1b6183c8bce52cb744cd7a2e30c5d742ab637e7f3b51bc8351e2d46548dd0",
        "finite": true,
        "abs_max": 23.40625,
        "mean_abs": 5.290127737871289
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.40625,
      "hidden": {
        "length": 2048,
        "sha256": "6cbf948cad5fa6aeaee2752430988054378eba59bb50670d374005d412a49dfc",
        "finite": true,
        "abs_max": 324.25,
        "mean_abs": 81.5601806640625
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 95,
          "past_len": 0,
          "mask_len": 95,
          "embeddings": {
            "length": 194560,
            "sha256": "0d2c57156325553f701635ea6826cf4269266b1b12f28a9650e866352c7e3968",
            "finite": true,
            "abs_max": 9.9296875,
            "mean_abs": 0.15618599967534752
          },
          "logits": {
            "length": 152680,
            "sha256": "1ef1b6183c8bce52cb744cd7a2e30c5d742ab637e7f3b51bc8351e2d46548dd0",
            "finite": true,
            "abs_max": 23.40625,
            "mean_abs": 5.290127737871289
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.40625,
          "hidden": {
            "length": 2048,
            "sha256": "6cbf948cad5fa6aeaee2752430988054378eba59bb50670d374005d412a49dfc",
            "finite": true,
            "abs_max": 324.25,
            "mean_abs": 81.5601806640625
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                95,
                128
              ],
              "length": 97280,
              "sha256": "19123e71a19446baaf95a93006314a9b80e5ae97117797a393cc14e6f22aac35",
              "finite": true,
              "abs_max": 438.75,
              "mean_abs": 3.6744223016743107
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                95,
                128
              ],
              "length": 97280,
              "sha256": "068500aef2ee070925819832a1f857badd795d897751ce6bfa3c417e42a55d7b",
              "finite": true,
              "abs_max": 1.513671875,
              "mean_abs": 0.07906297628927093
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                95,
                128
              ],
              "length": 97280,
              "sha256": "7fb3a7cd2ef12a2152dafab821bf30a3579dc213422eef516ca6d545101c6ac0",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2270680457451626
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                95,
                128
              ],
              "length": 97280,
              "sha256": "b6de1670414a0d8b5d8fed2bf0ecaebb454f27f4ef56a26b5b92631a825be5d0",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.0197667147308638
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                95,
                128
              ],
              "length": 97280,
              "sha256": "6756f481dbca46bb355b484eb29ea739b1001b006e6acb7f4654f8995c8b43dc",
              "finite": true,
              "abs_max": 40.75,
              "mean_abs": 1.336108033878018
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                95,
                128
              ],
              "length": 97280,
              "sha256": "a12418c29e3436fa18ae17d18d28224ae506014e1568c351c831528185e3db59",
              "finite": true,
              "abs_max": 183.25,
              "mean_abs": 15.110400808739819
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            95,
            128
          ],
          "length": 97280,
          "sha256": "19123e71a19446baaf95a93006314a9b80e5ae97117797a393cc14e6f22aac35",
          "finite": true,
          "abs_max": 438.75,
          "mean_abs": 3.6744223016743107
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            95,
            128
          ],
          "length": 97280,
          "sha256": "068500aef2ee070925819832a1f857badd795d897751ce6bfa3c417e42a55d7b",
          "finite": true,
          "abs_max": 1.513671875,
          "mean_abs": 0.07906297628927093
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            95,
            128
          ],
          "length": 97280,
          "sha256": "7fb3a7cd2ef12a2152dafab821bf30a3579dc213422eef516ca6d545101c6ac0",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.2270680457451626
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            95,
            128
          ],
          "length": 97280,
          "sha256": "b6de1670414a0d8b5d8fed2bf0ecaebb454f27f4ef56a26b5b92631a825be5d0",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 1.0197667147308638
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            95,
            128
          ],
          "length": 97280,
          "sha256": "6756f481dbca46bb355b484eb29ea739b1001b006e6acb7f4654f8995c8b43dc",
          "finite": true,
          "abs_max": 40.75,
          "mean_abs": 1.336108033878018
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            95,
            128
          ],
          "length": 97280,
          "sha256": "a12418c29e3436fa18ae17d18d28224ae506014e1568c351c831528185e3db59",
          "finite": true,
          "abs_max": 183.25,
          "mean_abs": 15.110400808739819
        }
      ]
    },
    {
      "id": "blank_empty_320x192_v3_cpu_vision_cuda",
      "case_id": "blank_empty_320x192",
      "contract": "v3",
      "provider": "cpu",
      "policy": "cpu_only",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": false,
      "vision_source": "injected:blank_empty_320x192_v3_cuda_single_ecpu",
      "vision_injected": true,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "cpu_only",
        "provider": "cpu",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": false,
        "strict_ep": false,
        "vision_provider": "cpu",
        "embed_provider": "cpu",
        "decoder_provider": "cpu",
        "mask_provider": "cpu",
        "graph_contract_version": "3",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 95,
      "image_tokens": 60,
      "prefill_chunks": 1,
      "kv_storage_len": 95,
      "attention_mask_lengths": [
        95
      ],
      "prefill_ms": 2678.572,
      "vision_finite": true,
      "vision_features": {
        "length": 122880,
        "sha256": "05793693c9d56812bb27d1df35d9afb8eae5926a58190cd9e07e299e6080a4ff",
        "finite": true,
        "abs_max": 9.9375,
        "mean_abs": 0.23335737565018158
      },
      "vision_deepstack": [
        {
          "length": 122880,
          "sha256": "21f842b9e369aa58d7e58aca28b7448f87289bd28e92c5d71e462d9522c9e517",
          "finite": true,
          "abs_max": 11.3203125,
          "mean_abs": 0.36617916915323195
        },
        {
          "length": 122880,
          "sha256": "c00f01a879289650ad133c983011febf55a20dd17a79fa1ef5e5442aa693102e",
          "finite": true,
          "abs_max": 5.18359375,
          "mean_abs": 0.36300245130162995
        },
        {
          "length": 122880,
          "sha256": "c8e67af4093545b1aae8fa6499c11137b28be8722400ad42dd69a23b3e41f8d8",
          "finite": true,
          "abs_max": 13.9765625,
          "mean_abs": 0.36032258986282006
        }
      ],
      "embeddings": {
        "length": 194560,
        "sha256": "24fd4464f47a800491d5fb870057b4d13cd55943406733032ba85a6a42f0fcf8",
        "finite": true,
        "abs_max": 9.9375,
        "mean_abs": 0.15607394204585273
      },
      "logits": {
        "length": 152680,
        "sha256": "2e7a6a37b3cc5854b1ef2e39e4999c4dffd62b034f1231f0fcc9b21f5039ec49",
        "finite": true,
        "abs_max": 23.40625,
        "mean_abs": 5.289890304584137
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.40625,
      "hidden": {
        "length": 2048,
        "sha256": "e720cc53f77a143ac83988877ff3947e71a277b93e582ee7be7e30a3e101485d",
        "finite": true,
        "abs_max": 324.25,
        "mean_abs": 81.56359323859215
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 95,
          "past_len": 0,
          "mask_len": 95,
          "embeddings": {
            "length": 194560,
            "sha256": "24fd4464f47a800491d5fb870057b4d13cd55943406733032ba85a6a42f0fcf8",
            "finite": true,
            "abs_max": 9.9375,
            "mean_abs": 0.15607394204585273
          },
          "logits": {
            "length": 152680,
            "sha256": "2e7a6a37b3cc5854b1ef2e39e4999c4dffd62b034f1231f0fcc9b21f5039ec49",
            "finite": true,
            "abs_max": 23.40625,
            "mean_abs": 5.289890304584137
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.40625,
          "hidden": {
            "length": 2048,
            "sha256": "e720cc53f77a143ac83988877ff3947e71a277b93e582ee7be7e30a3e101485d",
            "finite": true,
            "abs_max": 324.25,
            "mean_abs": 81.56359323859215
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                95,
                128
              ],
              "length": 97280,
              "sha256": "a2bc4074b8878bbf930d50dfc80c7b0720dbaefbc85e00b77ed9fcf9810cf9a0",
              "finite": true,
              "abs_max": 438.5,
              "mean_abs": 3.6745676912667573
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                95,
                128
              ],
              "length": 97280,
              "sha256": "14e808851048477d1408ffe70cdd69612ca4ce1977028b32e3970740c4abc495",
              "finite": true,
              "abs_max": 1.513671875,
              "mean_abs": 0.07908578223953219
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                95,
                128
              ],
              "length": 97280,
              "sha256": "568a2e22c6a30fa43aa836ab9a039cb624238250cb67a4dc4e4a3f6dbf9a49a9",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.227116996652177
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                95,
                128
              ],
              "length": 97280,
              "sha256": "cad1506413f75661f6ec15a4589ef291bc0ab852811c57cffa206cc1f29a7a82",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.0198609961827874
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                95,
                128
              ],
              "length": 97280,
              "sha256": "57554892e099480ef96b50befe56a2847b1c532e1f635b58111743849e25b5d7",
              "finite": true,
              "abs_max": 40.8125,
              "mean_abs": 1.3362351239566985
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                95,
                128
              ],
              "length": 97280,
              "sha256": "07174e25ce3b291be30017134c71d3bdd934e14e97e1c3a59740a13781e583b6",
              "finite": true,
              "abs_max": 183.25,
              "mean_abs": 15.117229973681663
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            95,
            128
          ],
          "length": 97280,
          "sha256": "a2bc4074b8878bbf930d50dfc80c7b0720dbaefbc85e00b77ed9fcf9810cf9a0",
          "finite": true,
          "abs_max": 438.5,
          "mean_abs": 3.6745676912667573
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            95,
            128
          ],
          "length": 97280,
          "sha256": "14e808851048477d1408ffe70cdd69612ca4ce1977028b32e3970740c4abc495",
          "finite": true,
          "abs_max": 1.513671875,
          "mean_abs": 0.07908578223953219
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            95,
            128
          ],
          "length": 97280,
          "sha256": "568a2e22c6a30fa43aa836ab9a039cb624238250cb67a4dc4e4a3f6dbf9a49a9",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.227116996652177
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            95,
            128
          ],
          "length": 97280,
          "sha256": "cad1506413f75661f6ec15a4589ef291bc0ab852811c57cffa206cc1f29a7a82",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 1.0198609961827874
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            95,
            128
          ],
          "length": 97280,
          "sha256": "57554892e099480ef96b50befe56a2847b1c532e1f635b58111743849e25b5d7",
          "finite": true,
          "abs_max": 40.8125,
          "mean_abs": 1.3362351239566985
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            95,
            128
          ],
          "length": 97280,
          "sha256": "07174e25ce3b291be30017134c71d3bdd934e14e97e1c3a59740a13781e583b6",
          "finite": true,
          "abs_max": 183.25,
          "mean_abs": 15.117229973681663
        }
      ]
    },
    {
      "id": "multi_5obj_480x480_v3_cpu_single",
      "case_id": "multi_5obj_480x480",
      "contract": "v3",
      "provider": "cpu",
      "policy": "cpu_only",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": false,
      "vision_source": "computed",
      "vision_injected": false,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "cpu_only",
        "provider": "cpu",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": false,
        "strict_ep": false,
        "vision_provider": "cpu",
        "embed_provider": "cpu",
        "decoder_provider": "cpu",
        "mask_provider": "cpu",
        "graph_contract_version": "3",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 260,
      "image_tokens": 225,
      "prefill_chunks": 1,
      "kv_storage_len": 260,
      "attention_mask_lengths": [
        260
      ],
      "prefill_ms": 7341.43,
      "vision_finite": true,
      "vision_features": {
        "length": 460800,
        "sha256": "0088949330fd97993f8724806da0dcb53ca5393a19b4c36d0b0de28192277dbe",
        "finite": true,
        "abs_max": 13.6953125,
        "mean_abs": 0.30680523606469956
      },
      "vision_deepstack": [
        {
          "length": 460800,
          "sha256": "7a39be301258c8647eaa062455bdc6b3974f20aa7386efeeb1f324a873ab9447",
          "finite": true,
          "abs_max": 16.921875,
          "mean_abs": 0.4093935111284049
        },
        {
          "length": 460800,
          "sha256": "077418d5af7a3c94167cc872a8a1c26041b9b4622216c0d6cebf8492536d2ad8",
          "finite": true,
          "abs_max": 8.28125,
          "mean_abs": 0.3462756563609259
        },
        {
          "length": 460800,
          "sha256": "8839360d5c286be3e5ca8088b53ed646ca82ef9b15fd8c9d0a40f0c1e5786ee5",
          "finite": true,
          "abs_max": 15.046875,
          "mean_abs": 0.31325807705120595
        }
      ],
      "embeddings": {
        "length": 532480,
        "sha256": "268dc7cdc6ff082704a03cf5bbd023a39f3284c2f5d8a6b2a7ce9a30ea26b877",
        "finite": true,
        "abs_max": 13.6953125,
        "mean_abs": 0.268679846422702
      },
      "logits": {
        "length": 152680,
        "sha256": "884089559c9af617b68da5c6752364764886aeaaceb598b0a7d64e19f4969331",
        "finite": true,
        "abs_max": 23.71875,
        "mean_abs": 5.1437148534891675
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.71875,
      "hidden": {
        "length": 2048,
        "sha256": "2d2c41f2f9ebce9f77d493298cd16ddb2b8448536b3f48213952c4a298ead2f2",
        "finite": true,
        "abs_max": 352.5,
        "mean_abs": 82.24150004982948
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 260,
          "past_len": 0,
          "mask_len": 260,
          "embeddings": {
            "length": 532480,
            "sha256": "268dc7cdc6ff082704a03cf5bbd023a39f3284c2f5d8a6b2a7ce9a30ea26b877",
            "finite": true,
            "abs_max": 13.6953125,
            "mean_abs": 0.268679846422702
          },
          "logits": {
            "length": 152680,
            "sha256": "884089559c9af617b68da5c6752364764886aeaaceb598b0a7d64e19f4969331",
            "finite": true,
            "abs_max": 23.71875,
            "mean_abs": 5.1437148534891675
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.71875,
          "hidden": {
            "length": 2048,
            "sha256": "2d2c41f2f9ebce9f77d493298cd16ddb2b8448536b3f48213952c4a298ead2f2",
            "finite": true,
            "abs_max": 352.5,
            "mean_abs": 82.24150004982948
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                260,
                128
              ],
              "length": 266240,
              "sha256": "79e406921e58ffda574bd6802c73c65d5984a491c41adb8e744a1e427f77310c",
              "finite": true,
              "abs_max": 437,
              "mean_abs": 3.8980731080093673
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                260,
                128
              ],
              "length": 266240,
              "sha256": "e6cce24bec82b40516366fc1eb1f6f816e281e5989821882b785ad51b3a59c22",
              "finite": true,
              "abs_max": 1.513671875,
              "mean_abs": 0.07694989889255689
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                260,
                128
              ],
              "length": 266240,
              "sha256": "1ce9e97179eae217ac2fe286b399869008814570052d431e2575258458d4e89b",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2528238113047196
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                260,
                128
              ],
              "length": 266240,
              "sha256": "fa9b33b47b1ef3a06be6ecc847492712fc2a1589829f853a292f9322981f07dd",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.0136507517087292
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                260,
                128
              ],
              "length": 266240,
              "sha256": "5d4ead162f1c455dbfd11537c92a2571ad61dd98cfce54122351bec44ee69113",
              "finite": true,
              "abs_max": 45.59375,
              "mean_abs": 1.391755488776163
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                260,
                128
              ],
              "length": 266240,
              "sha256": "24aa94b548a8c72ea2069d0ecd0e27b354c67b6229e3b2f007189415e49341ab",
              "finite": true,
              "abs_max": 173.75,
              "mean_abs": 14.181078293397038
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            260,
            128
          ],
          "length": 266240,
          "sha256": "79e406921e58ffda574bd6802c73c65d5984a491c41adb8e744a1e427f77310c",
          "finite": true,
          "abs_max": 437,
          "mean_abs": 3.8980731080093673
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            260,
            128
          ],
          "length": 266240,
          "sha256": "e6cce24bec82b40516366fc1eb1f6f816e281e5989821882b785ad51b3a59c22",
          "finite": true,
          "abs_max": 1.513671875,
          "mean_abs": 0.07694989889255689
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            260,
            128
          ],
          "length": 266240,
          "sha256": "1ce9e97179eae217ac2fe286b399869008814570052d431e2575258458d4e89b",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.2528238113047196
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            260,
            128
          ],
          "length": 266240,
          "sha256": "fa9b33b47b1ef3a06be6ecc847492712fc2a1589829f853a292f9322981f07dd",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 1.0136507517087292
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            260,
            128
          ],
          "length": 266240,
          "sha256": "5d4ead162f1c455dbfd11537c92a2571ad61dd98cfce54122351bec44ee69113",
          "finite": true,
          "abs_max": 45.59375,
          "mean_abs": 1.391755488776163
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            260,
            128
          ],
          "length": 266240,
          "sha256": "24aa94b548a8c72ea2069d0ecd0e27b354c67b6229e3b2f007189415e49341ab",
          "finite": true,
          "abs_max": 173.75,
          "mean_abs": 14.181078293397038
        }
      ]
    },
    {
      "id": "multi_5obj_480x480_v3_cpu_vision_cuda",
      "case_id": "multi_5obj_480x480",
      "contract": "v3",
      "provider": "cpu",
      "policy": "cpu_only",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": false,
      "vision_source": "injected:multi_5obj_480x480_v3_cuda_single_ecpu",
      "vision_injected": true,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "cpu_only",
        "provider": "cpu",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": false,
        "strict_ep": false,
        "vision_provider": "cpu",
        "embed_provider": "cpu",
        "decoder_provider": "cpu",
        "mask_provider": "cpu",
        "graph_contract_version": "3",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 260,
      "image_tokens": 225,
      "prefill_chunks": 1,
      "kv_storage_len": 260,
      "attention_mask_lengths": [
        260
      ],
      "prefill_ms": 7373.842,
      "vision_finite": true,
      "vision_features": {
        "length": 460800,
        "sha256": "59e8e4f390bff25fe8be4e94ea086a9923d79c19e9fef4b8b40be89bad49dade",
        "finite": true,
        "abs_max": 13.734375,
        "mean_abs": 0.3066906431925276
      },
      "vision_deepstack": [
        {
          "length": 460800,
          "sha256": "fb72c398c934d0143cbb452a5cf9c1df72c971687ccba05fe9d82b0b0f814531",
          "finite": true,
          "abs_max": 16.921875,
          "mean_abs": 0.40947219054162914
        },
        {
          "length": 460800,
          "sha256": "465330e23a0f6aac0e7f16cd767b15faa6d99e521e412be3d7677388965932a3",
          "finite": true,
          "abs_max": 8.2734375,
          "mean_abs": 0.34627151348317664
        },
        {
          "length": 460800,
          "sha256": "fc4f6391bda976db4030d65db1ec969e4eb7a0b585db864014ce53ea85b26960",
          "finite": true,
          "abs_max": 15.0390625,
          "mean_abs": 0.31305673855162847
        }
      ],
      "embeddings": {
        "length": 532480,
        "sha256": "a3014c99110df5a49bb932fcb45dafc0531f490a45f43c68e3668445b484aa18",
        "finite": true,
        "abs_max": 13.734375,
        "mean_abs": 0.26858067951409165
      },
      "logits": {
        "length": 152680,
        "sha256": "7195528d470d0eed4a01f622bdf8a891024effc170cbf9cb0be1e105c77157a1",
        "finite": true,
        "abs_max": 23.71875,
        "mean_abs": 5.1445971743486485
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.71875,
      "hidden": {
        "length": 2048,
        "sha256": "7dfdedd41ca00fb44aedc6a568648884761e877b73e7c28dd7a6a0577008ba96",
        "finite": true,
        "abs_max": 352.5,
        "mean_abs": 82.23978844285011
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 260,
          "past_len": 0,
          "mask_len": 260,
          "embeddings": {
            "length": 532480,
            "sha256": "a3014c99110df5a49bb932fcb45dafc0531f490a45f43c68e3668445b484aa18",
            "finite": true,
            "abs_max": 13.734375,
            "mean_abs": 0.26858067951409165
          },
          "logits": {
            "length": 152680,
            "sha256": "7195528d470d0eed4a01f622bdf8a891024effc170cbf9cb0be1e105c77157a1",
            "finite": true,
            "abs_max": 23.71875,
            "mean_abs": 5.1445971743486485
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.71875,
          "hidden": {
            "length": 2048,
            "sha256": "7dfdedd41ca00fb44aedc6a568648884761e877b73e7c28dd7a6a0577008ba96",
            "finite": true,
            "abs_max": 352.5,
            "mean_abs": 82.23978844285011
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                260,
                128
              ],
              "length": 266240,
              "sha256": "b73aab822fc1dad55dbe8924870f00f03d88e3e924eb4f5e54f051454d28bc51",
              "finite": true,
              "abs_max": 437.75,
              "mean_abs": 3.898064521381345
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                260,
                128
              ],
              "length": 266240,
              "sha256": "706355a4019cff8c20a7082fca6560259bc479346e72b9363eb1053a7ee1c7e2",
              "finite": true,
              "abs_max": 1.513671875,
              "mean_abs": 0.07694305299978274
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                260,
                128
              ],
              "length": 266240,
              "sha256": "f36710ae473ef93e23920e4cef6ca59843b99f76efb9d1600b6171f6eaefd7cf",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2527609995604367
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                260,
                128
              ],
              "length": 266240,
              "sha256": "d515a70c6b0e5a58ccbbe79396a933cbe88527eef3203b28c3126e07a60379d5",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.0136387597854573
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                260,
                128
              ],
              "length": 266240,
              "sha256": "1e59da1ddde7db60bdf28cf1b46acf53f02a4961a5b5bf55bfbd4e5f9dd50b58",
              "finite": true,
              "abs_max": 45.5625,
              "mean_abs": 1.3917292118347877
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                260,
                128
              ],
              "length": 266240,
              "sha256": "91f9f0cb0376a11d6964c9cf17d0483e36fbd0f5d4b4b4f582b74a50ea9beffc",
              "finite": true,
              "abs_max": 173.75,
              "mean_abs": 14.184507207306496
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            260,
            128
          ],
          "length": 266240,
          "sha256": "b73aab822fc1dad55dbe8924870f00f03d88e3e924eb4f5e54f051454d28bc51",
          "finite": true,
          "abs_max": 437.75,
          "mean_abs": 3.898064521381345
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            260,
            128
          ],
          "length": 266240,
          "sha256": "706355a4019cff8c20a7082fca6560259bc479346e72b9363eb1053a7ee1c7e2",
          "finite": true,
          "abs_max": 1.513671875,
          "mean_abs": 0.07694305299978274
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            260,
            128
          ],
          "length": 266240,
          "sha256": "f36710ae473ef93e23920e4cef6ca59843b99f76efb9d1600b6171f6eaefd7cf",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.2527609995604367
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            260,
            128
          ],
          "length": 266240,
          "sha256": "d515a70c6b0e5a58ccbbe79396a933cbe88527eef3203b28c3126e07a60379d5",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 1.0136387597854573
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            260,
            128
          ],
          "length": 266240,
          "sha256": "1e59da1ddde7db60bdf28cf1b46acf53f02a4961a5b5bf55bfbd4e5f9dd50b58",
          "finite": true,
          "abs_max": 45.5625,
          "mean_abs": 1.3917292118347877
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            260,
            128
          ],
          "length": 266240,
          "sha256": "91f9f0cb0376a11d6964c9cf17d0483e36fbd0f5d4b4b4f582b74a50ea9beffc",
          "finite": true,
          "abs_max": 173.75,
          "mean_abs": 14.184507207306496
        }
      ]
    },
    {
      "id": "no_match_unicorn_384x384_v3_cpu_single",
      "case_id": "no_match_unicorn_384x384",
      "contract": "v3",
      "provider": "cpu",
      "policy": "cpu_only",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": false,
      "vision_source": "computed",
      "vision_injected": false,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "cpu_only",
        "provider": "cpu",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": false,
        "strict_ep": false,
        "vision_provider": "cpu",
        "embed_provider": "cpu",
        "decoder_provider": "cpu",
        "mask_provider": "cpu",
        "graph_contract_version": "3",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 178,
      "image_tokens": 144,
      "prefill_chunks": 1,
      "kv_storage_len": 178,
      "attention_mask_lengths": [
        178
      ],
      "prefill_ms": 4958.031,
      "vision_finite": true,
      "vision_features": {
        "length": 294912,
        "sha256": "0cd9b9db0bbb7dee946e4cb1b2b84ef2063a6c996e42bb679490e060f6b9226c",
        "finite": true,
        "abs_max": 13.734375,
        "mean_abs": 0.28707544117868466
      },
      "vision_deepstack": [
        {
          "length": 294912,
          "sha256": "f7d8bb056846ec4ecd62045b26c80c37b0bd56daa2bdd80d1d39faee763cdb1c",
          "finite": true,
          "abs_max": 14.2890625,
          "mean_abs": 0.4004319920426901
        },
        {
          "length": 294912,
          "sha256": "005986778a53ead782c3cc00089e948389b186b1e0d302690f6215cdbd70e077",
          "finite": true,
          "abs_max": 8.8828125,
          "mean_abs": 0.31171818400151907
        },
        {
          "length": 294912,
          "sha256": "9c4cd5723905d8c799781fd345e32a4af20289418b57ea074995b59064f66139",
          "finite": true,
          "abs_max": 15.109375,
          "mean_abs": 0.32662793952295033
        }
      ],
      "embeddings": {
        "length": 364544,
        "sha256": "929caabf6817dd217b37951700afe3d546c99923f6de772a79688c4eede326f2",
        "finite": true,
        "abs_max": 13.734375,
        "mean_abs": 0.23674155704695418
      },
      "logits": {
        "length": 152680,
        "sha256": "aca8dfda15e63f78db6501ce74fafd781087f8f4affc3db3299c297dfe4adfbf",
        "finite": true,
        "abs_max": 23.78125,
        "mean_abs": 5.2327594479981725
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.78125,
      "hidden": {
        "length": 2048,
        "sha256": "3511e9a9fa86a811c5cba82f2c513605cf88187da3a153a743a3d16c1215630c",
        "finite": true,
        "abs_max": 329.5,
        "mean_abs": 82.18556013703346
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 178,
          "past_len": 0,
          "mask_len": 178,
          "embeddings": {
            "length": 364544,
            "sha256": "929caabf6817dd217b37951700afe3d546c99923f6de772a79688c4eede326f2",
            "finite": true,
            "abs_max": 13.734375,
            "mean_abs": 0.23674155704695418
          },
          "logits": {
            "length": 152680,
            "sha256": "aca8dfda15e63f78db6501ce74fafd781087f8f4affc3db3299c297dfe4adfbf",
            "finite": true,
            "abs_max": 23.78125,
            "mean_abs": 5.2327594479981725
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.78125,
          "hidden": {
            "length": 2048,
            "sha256": "3511e9a9fa86a811c5cba82f2c513605cf88187da3a153a743a3d16c1215630c",
            "finite": true,
            "abs_max": 329.5,
            "mean_abs": 82.18556013703346
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                178,
                128
              ],
              "length": 182272,
              "sha256": "41bc16a889ce576cfe6577c8496f012352d41c72f3c0ea361abfad81f2cce112",
              "finite": true,
              "abs_max": 437,
              "mean_abs": 3.818523692641096
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                178,
                128
              ],
              "length": 182272,
              "sha256": "cc17ae7db9bfddaad49c88e5a50e768151d3a37e3c926d8958c611c1dca41ba5",
              "finite": true,
              "abs_max": 1.513671875,
              "mean_abs": 0.07676603731907265
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                178,
                128
              ],
              "length": 182272,
              "sha256": "a19b7bf5b5be689914f8b6b88b0dd371d2bf408a753101747b8f6286395ffdad",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2300370579962803
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                178,
                128
              ],
              "length": 182272,
              "sha256": "c150e10cd8943d318da6930fa51a4c656bf2a8eaaf6d20d062e9dc1fa0f468c5",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 0.984157532277279
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                178,
                128
              ],
              "length": 182272,
              "sha256": "1790987d587b2234a2427ae1ca930d85c95157d02df9a7dce018834269f86ca7",
              "finite": true,
              "abs_max": 44.96875,
              "mean_abs": 1.3746367352654938
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                178,
                128
              ],
              "length": 182272,
              "sha256": "226931457d27b1b7db453bc72ba9bf40ee10111904fd4e70df487a5aa5700e5b",
              "finite": true,
              "abs_max": 178.375,
              "mean_abs": 13.961944166396279
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            178,
            128
          ],
          "length": 182272,
          "sha256": "41bc16a889ce576cfe6577c8496f012352d41c72f3c0ea361abfad81f2cce112",
          "finite": true,
          "abs_max": 437,
          "mean_abs": 3.818523692641096
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            178,
            128
          ],
          "length": 182272,
          "sha256": "cc17ae7db9bfddaad49c88e5a50e768151d3a37e3c926d8958c611c1dca41ba5",
          "finite": true,
          "abs_max": 1.513671875,
          "mean_abs": 0.07676603731907265
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            178,
            128
          ],
          "length": 182272,
          "sha256": "a19b7bf5b5be689914f8b6b88b0dd371d2bf408a753101747b8f6286395ffdad",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.2300370579962803
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            178,
            128
          ],
          "length": 182272,
          "sha256": "c150e10cd8943d318da6930fa51a4c656bf2a8eaaf6d20d062e9dc1fa0f468c5",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 0.984157532277279
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            178,
            128
          ],
          "length": 182272,
          "sha256": "1790987d587b2234a2427ae1ca930d85c95157d02df9a7dce018834269f86ca7",
          "finite": true,
          "abs_max": 44.96875,
          "mean_abs": 1.3746367352654938
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            178,
            128
          ],
          "length": 182272,
          "sha256": "226931457d27b1b7db453bc72ba9bf40ee10111904fd4e70df487a5aa5700e5b",
          "finite": true,
          "abs_max": 178.375,
          "mean_abs": 13.961944166396279
        }
      ]
    },
    {
      "id": "no_match_unicorn_384x384_v3_cpu_vision_cuda",
      "case_id": "no_match_unicorn_384x384",
      "contract": "v3",
      "provider": "cpu",
      "policy": "cpu_only",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": false,
      "vision_source": "injected:no_match_unicorn_384x384_v3_cuda_single_ecpu",
      "vision_injected": true,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "cpu_only",
        "provider": "cpu",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": false,
        "strict_ep": false,
        "vision_provider": "cpu",
        "embed_provider": "cpu",
        "decoder_provider": "cpu",
        "mask_provider": "cpu",
        "graph_contract_version": "3",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 178,
      "image_tokens": 144,
      "prefill_chunks": 1,
      "kv_storage_len": 178,
      "attention_mask_lengths": [
        178
      ],
      "prefill_ms": 4928.805,
      "vision_finite": true,
      "vision_features": {
        "length": 294912,
        "sha256": "99ba8bc4e41bee5603b8f4d6bf2946292b259fff2334c7a94041ab6ebecf92c2",
        "finite": true,
        "abs_max": 13.7578125,
        "mean_abs": 0.28689425993979967
      },
      "vision_deepstack": [
        {
          "length": 294912,
          "sha256": "200f8786c07bec0c7e8d4627b20773e896791f90c87aab07040d8347e446002b",
          "finite": true,
          "abs_max": 14.2890625,
          "mean_abs": 0.4005112004364896
        },
        {
          "length": 294912,
          "sha256": "3614d565016e0113bbd8ed5c50b8a55169e7b2a93a07d273d9a86f6179e444b2",
          "finite": true,
          "abs_max": 8.890625,
          "mean_abs": 0.311771637604276
        },
        {
          "length": 294912,
          "sha256": "c99802ed33b1f91c8c4897af306b61d9832cb44ca7f4151b2eaf32dbf3f8cba4",
          "finite": true,
          "abs_max": 15.1171875,
          "mean_abs": 0.32651124406705395
        }
      ],
      "embeddings": {
        "length": 364544,
        "sha256": "ce3dd211f4f05bf4cbe67ebed9ac8bdb0480a8db219e37f615dc50ee9ff8221c",
        "finite": true,
        "abs_max": 13.7578125,
        "mean_abs": 0.2365949834604405
      },
      "logits": {
        "length": 152680,
        "sha256": "2055ebcdd008acc274ad5a6687e4eea03ddc76efb46bb273683b4802261dd98f",
        "finite": true,
        "abs_max": 23.78125,
        "mean_abs": 5.235019513804593
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.78125,
      "hidden": {
        "length": 2048,
        "sha256": "18bbcd86ef5220bfd69f96d1053e3f1c7d1226f2d6fb05859a48eefa759e31b7",
        "finite": true,
        "abs_max": 329.5,
        "mean_abs": 82.185975253582
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 178,
          "past_len": 0,
          "mask_len": 178,
          "embeddings": {
            "length": 364544,
            "sha256": "ce3dd211f4f05bf4cbe67ebed9ac8bdb0480a8db219e37f615dc50ee9ff8221c",
            "finite": true,
            "abs_max": 13.7578125,
            "mean_abs": 0.2365949834604405
          },
          "logits": {
            "length": 152680,
            "sha256": "2055ebcdd008acc274ad5a6687e4eea03ddc76efb46bb273683b4802261dd98f",
            "finite": true,
            "abs_max": 23.78125,
            "mean_abs": 5.235019513804593
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.78125,
          "hidden": {
            "length": 2048,
            "sha256": "18bbcd86ef5220bfd69f96d1053e3f1c7d1226f2d6fb05859a48eefa759e31b7",
            "finite": true,
            "abs_max": 329.5,
            "mean_abs": 82.185975253582
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                178,
                128
              ],
              "length": 182272,
              "sha256": "303581097ecd1d67e9271e7a954b22e5668e4801b43f8287147064817b255bed",
              "finite": true,
              "abs_max": 437,
              "mean_abs": 3.81837287711096
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                178,
                128
              ],
              "length": 182272,
              "sha256": "45db1174557d330b2d56e63b06332b6c0c018c437b40fefa6c21208783306d3a",
              "finite": true,
              "abs_max": 1.513671875,
              "mean_abs": 0.07674602346345677
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                178,
                128
              ],
              "length": 182272,
              "sha256": "63cbebdda6373bffe3bb0401b8a3c3a338e3bc6f7fdbf04e0f4e7fe03c14c40d",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2303002986198899
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                178,
                128
              ],
              "length": 182272,
              "sha256": "e332b66f98678e1c3d5badd6c5798d014b79920daa00d05cb5aaff9c1f0f5a9b",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 0.981249689315171
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                178,
                128
              ],
              "length": 182272,
              "sha256": "2ea286435bf1ca24856f50c2cac9c930fd50630d69894078e75820a583ebc490",
              "finite": true,
              "abs_max": 44.875,
              "mean_abs": 1.3746139818486585
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                178,
                128
              ],
              "length": 182272,
              "sha256": "2f986d859973fb7a6dfce6306c385a97a5a0c790db1c09e1cd4dfef595b809d6",
              "finite": true,
              "abs_max": 178.375,
              "mean_abs": 13.964651510060577
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            178,
            128
          ],
          "length": 182272,
          "sha256": "303581097ecd1d67e9271e7a954b22e5668e4801b43f8287147064817b255bed",
          "finite": true,
          "abs_max": 437,
          "mean_abs": 3.81837287711096
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            178,
            128
          ],
          "length": 182272,
          "sha256": "45db1174557d330b2d56e63b06332b6c0c018c437b40fefa6c21208783306d3a",
          "finite": true,
          "abs_max": 1.513671875,
          "mean_abs": 0.07674602346345677
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            178,
            128
          ],
          "length": 182272,
          "sha256": "63cbebdda6373bffe3bb0401b8a3c3a338e3bc6f7fdbf04e0f4e7fe03c14c40d",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.2303002986198899
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            178,
            128
          ],
          "length": 182272,
          "sha256": "e332b66f98678e1c3d5badd6c5798d014b79920daa00d05cb5aaff9c1f0f5a9b",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 0.981249689315171
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            178,
            128
          ],
          "length": 182272,
          "sha256": "2ea286435bf1ca24856f50c2cac9c930fd50630d69894078e75820a583ebc490",
          "finite": true,
          "abs_max": 44.875,
          "mean_abs": 1.3746139818486585
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            178,
            128
          ],
          "length": 182272,
          "sha256": "2f986d859973fb7a6dfce6306c385a97a5a0c790db1c09e1cd4dfef595b809d6",
          "finite": true,
          "abs_max": 178.375,
          "mean_abs": 13.964651510060577
        }
      ]
    },
    {
      "id": "square_1to1_1obj_v4_cpu_single",
      "case_id": "square_1to1_1obj",
      "contract": "v4",
      "provider": "cpu",
      "policy": "cpu_only",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": false,
      "vision_source": "computed",
      "vision_injected": false,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "cpu_only",
        "provider": "cpu",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": false,
        "strict_ep": false,
        "vision_provider": "cpu",
        "embed_provider": "cpu",
        "decoder_provider": "cpu",
        "mask_provider": "cpu",
        "graph_contract_version": "4",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 179,
      "image_tokens": 144,
      "prefill_chunks": 1,
      "kv_storage_len": 179,
      "attention_mask_lengths": [
        179
      ],
      "prefill_ms": 4955.552,
      "vision_finite": true,
      "vision_features": {
        "length": 294912,
        "sha256": "3a9e9bc89b318c9cec8bc70d5a22112a46b900e0b4f761a75db9545129fa153c",
        "finite": true,
        "abs_max": 11.7265625,
        "mean_abs": 0.26792110254407614
      },
      "vision_deepstack": [
        {
          "length": 294912,
          "sha256": "831108ff93b5d5d98c9d9687cf53746580ad6c2a68f678a1d617e5e7abaa9cee",
          "finite": true,
          "abs_max": 14.40625,
          "mean_abs": 0.4043100134092836
        },
        {
          "length": 294912,
          "sha256": "e8f3b62b3894e2b0069aa9fd22f0ac89af8c0e17f7845eef66c3cf65f8f10c94",
          "finite": true,
          "abs_max": 9.53125,
          "mean_abs": 0.32751464755124793
        },
        {
          "length": 294912,
          "sha256": "2ecb6bd7d4b8d47e52ec7e5426de0e6f9bd09af4e73dc5a8e01aa90937883d54",
          "finite": true,
          "abs_max": 17.125,
          "mean_abs": 0.3273389649972766
        }
      ],
      "embeddings": {
        "length": 366592,
        "sha256": "706fe911bf220e9a33b893c1d8a99a072754ea9096b32a0df3c35da436f1c3f3",
        "finite": true,
        "abs_max": 11.7265625,
        "mean_abs": 0.2201464844787267
      },
      "logits": {
        "length": 152680,
        "sha256": "06367d44caf45df378d1d4629efe8e4dd106da1eacb232c0242ebb76f3c985ac",
        "finite": true,
        "abs_max": 23.71875,
        "mean_abs": 5.155663936978896
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.71875,
      "hidden": {
        "length": 2048,
        "sha256": "74e0bd6f49191bf32616388ea322edfaab5c76ea670d438de708b0cdbd32e9ab",
        "finite": true,
        "abs_max": 345.75,
        "mean_abs": 82.20378844439983
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 179,
          "past_len": 0,
          "mask_len": 179,
          "embeddings": {
            "length": 366592,
            "sha256": "706fe911bf220e9a33b893c1d8a99a072754ea9096b32a0df3c35da436f1c3f3",
            "finite": true,
            "abs_max": 11.7265625,
            "mean_abs": 0.2201464844787267
          },
          "logits": {
            "length": 152680,
            "sha256": "06367d44caf45df378d1d4629efe8e4dd106da1eacb232c0242ebb76f3c985ac",
            "finite": true,
            "abs_max": 23.71875,
            "mean_abs": 5.155663936978896
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.71875,
          "hidden": {
            "length": 2048,
            "sha256": "74e0bd6f49191bf32616388ea322edfaab5c76ea670d438de708b0cdbd32e9ab",
            "finite": true,
            "abs_max": 345.75,
            "mean_abs": 82.20378844439983
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                179,
                128
              ],
              "length": 183296,
              "sha256": "4929853c798cc213fc67eb9aa85b215e013916d66f7757cc9d3fd62cb178a0d3",
              "finite": true,
              "abs_max": 434,
              "mean_abs": 3.8345820929301646
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                179,
                128
              ],
              "length": 183296,
              "sha256": "8b5144ecac180bd3cccaedc1bf4614a1d7b2426b1d058f955e9ab3d143c756d1",
              "finite": true,
              "abs_max": 1.513671875,
              "mean_abs": 0.07639677403819899
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                179,
                128
              ],
              "length": 183296,
              "sha256": "01d6823c8d6f553c4318fcc289b5b24acbda57470a7e2b57be4319ec949d6036",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.219402005829635
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                179,
                128
              ],
              "length": 183296,
              "sha256": "5ed0323701ceabc4c573976cd4f05cb3b92c7734b1141b710afa7a1046cf73be",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 0.9770287121268895
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                179,
                128
              ],
              "length": 183296,
              "sha256": "1ae1b6c59fd70bac1e5f389ab209fbf400761c8a919af5bd291b9e78a7e767a2",
              "finite": true,
              "abs_max": 43.375,
              "mean_abs": 1.37667652773027
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                179,
                128
              ],
              "length": 183296,
              "sha256": "2f8361e53806eccd60b5e20f61261daf08d9af4471176604e62a0bcdab14f1ed",
              "finite": true,
              "abs_max": 183.875,
              "mean_abs": 14.688865537454722
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            179,
            128
          ],
          "length": 183296,
          "sha256": "4929853c798cc213fc67eb9aa85b215e013916d66f7757cc9d3fd62cb178a0d3",
          "finite": true,
          "abs_max": 434,
          "mean_abs": 3.8345820929301646
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            179,
            128
          ],
          "length": 183296,
          "sha256": "8b5144ecac180bd3cccaedc1bf4614a1d7b2426b1d058f955e9ab3d143c756d1",
          "finite": true,
          "abs_max": 1.513671875,
          "mean_abs": 0.07639677403819899
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            179,
            128
          ],
          "length": 183296,
          "sha256": "01d6823c8d6f553c4318fcc289b5b24acbda57470a7e2b57be4319ec949d6036",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.219402005829635
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            179,
            128
          ],
          "length": 183296,
          "sha256": "5ed0323701ceabc4c573976cd4f05cb3b92c7734b1141b710afa7a1046cf73be",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 0.9770287121268895
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            179,
            128
          ],
          "length": 183296,
          "sha256": "1ae1b6c59fd70bac1e5f389ab209fbf400761c8a919af5bd291b9e78a7e767a2",
          "finite": true,
          "abs_max": 43.375,
          "mean_abs": 1.37667652773027
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            179,
            128
          ],
          "length": 183296,
          "sha256": "2f8361e53806eccd60b5e20f61261daf08d9af4471176604e62a0bcdab14f1ed",
          "finite": true,
          "abs_max": 183.875,
          "mean_abs": 14.688865537454722
        }
      ]
    },
    {
      "id": "seg_square_1obj_v4_cpu_single",
      "case_id": "seg_square_1obj",
      "contract": "v4",
      "provider": "cpu",
      "policy": "cpu_only",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": false,
      "vision_source": "computed",
      "vision_injected": false,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "cpu_only",
        "provider": "cpu",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": false,
        "strict_ep": false,
        "vision_provider": "cpu",
        "embed_provider": "cpu",
        "decoder_provider": "cpu",
        "mask_provider": "cpu",
        "graph_contract_version": "4",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 184,
      "image_tokens": 144,
      "prefill_chunks": 1,
      "kv_storage_len": 184,
      "attention_mask_lengths": [
        184
      ],
      "prefill_ms": 5067.305,
      "vision_finite": true,
      "vision_features": {
        "length": 294912,
        "sha256": "3a9e9bc89b318c9cec8bc70d5a22112a46b900e0b4f761a75db9545129fa153c",
        "finite": true,
        "abs_max": 11.7265625,
        "mean_abs": 0.26792110254407614
      },
      "vision_deepstack": [
        {
          "length": 294912,
          "sha256": "831108ff93b5d5d98c9d9687cf53746580ad6c2a68f678a1d617e5e7abaa9cee",
          "finite": true,
          "abs_max": 14.40625,
          "mean_abs": 0.4043100134092836
        },
        {
          "length": 294912,
          "sha256": "e8f3b62b3894e2b0069aa9fd22f0ac89af8c0e17f7845eef66c3cf65f8f10c94",
          "finite": true,
          "abs_max": 9.53125,
          "mean_abs": 0.32751464755124793
        },
        {
          "length": 294912,
          "sha256": "2ecb6bd7d4b8d47e52ec7e5426de0e6f9bd09af4e73dc5a8e01aa90937883d54",
          "finite": true,
          "abs_max": 17.125,
          "mean_abs": 0.3273389649972766
        }
      ],
      "embeddings": {
        "length": 376832,
        "sha256": "4f05e9f303f58c11d5ea16a63d74e42c4711b585738697b646a17540e8aa8631",
        "finite": true,
        "abs_max": 11.7265625,
        "mean_abs": 0.21485610150873824
      },
      "logits": {
        "length": 152680,
        "sha256": "ed4da0bed0ba30050d58dbf04a9391f1c207c3588054e51ecbc86feec3b3470c",
        "finite": true,
        "abs_max": 23.21875,
        "mean_abs": 5.077427087610996
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.21875,
      "hidden": {
        "length": 2048,
        "sha256": "000c9d995b8f52159da8d4530e8b3e4fc25fef579162dcfabe7ff7cf8174fe74",
        "finite": true,
        "abs_max": 357.5,
        "mean_abs": 80.11285725235939
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 184,
          "past_len": 0,
          "mask_len": 184,
          "embeddings": {
            "length": 376832,
            "sha256": "4f05e9f303f58c11d5ea16a63d74e42c4711b585738697b646a17540e8aa8631",
            "finite": true,
            "abs_max": 11.7265625,
            "mean_abs": 0.21485610150873824
          },
          "logits": {
            "length": 152680,
            "sha256": "ed4da0bed0ba30050d58dbf04a9391f1c207c3588054e51ecbc86feec3b3470c",
            "finite": true,
            "abs_max": 23.21875,
            "mean_abs": 5.077427087610996
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.21875,
          "hidden": {
            "length": 2048,
            "sha256": "000c9d995b8f52159da8d4530e8b3e4fc25fef579162dcfabe7ff7cf8174fe74",
            "finite": true,
            "abs_max": 357.5,
            "mean_abs": 80.11285725235939
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                184,
                128
              ],
              "length": 188416,
              "sha256": "a4a2f4d98491045a4bae642e62bc50c08bf1da0a707f0d4985ab97e1200ced31",
              "finite": true,
              "abs_max": 434,
              "mean_abs": 3.808189755797882
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                184,
                128
              ],
              "length": 188416,
              "sha256": "3fd5c771fe79a24ae37fa3b7d1df89182f8d4c0fbed3cd1b0e8d55d3067b9666",
              "finite": true,
              "abs_max": 1.513671875,
              "mean_abs": 0.07663175100479629
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                184,
                128
              ],
              "length": 188416,
              "sha256": "bd12aac4aa855a3bb845910156b63ac1b46a49b6ea642cb0ab0ec7452ce2c154",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2227063768748294
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                184,
                128
              ],
              "length": 188416,
              "sha256": "e1a47f138367dfe00ad3c34fd12540e578aba277e0afaea5e2d00185f8a7e7c9",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 0.9710784757388984
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                184,
                128
              ],
              "length": 188416,
              "sha256": "84f9067bb6042fe9d7500a37c89e7dc2648552819c8ba532f02a00bc85a6db10",
              "finite": true,
              "abs_max": 43.375,
              "mean_abs": 1.3784165755281246
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                184,
                128
              ],
              "length": 188416,
              "sha256": "2ac62df17f63c570f3e29b42203981739640f95da3c9635d5e210fbceed0c88e",
              "finite": true,
              "abs_max": 181.875,
              "mean_abs": 14.721190819729362
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            184,
            128
          ],
          "length": 188416,
          "sha256": "a4a2f4d98491045a4bae642e62bc50c08bf1da0a707f0d4985ab97e1200ced31",
          "finite": true,
          "abs_max": 434,
          "mean_abs": 3.808189755797882
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            184,
            128
          ],
          "length": 188416,
          "sha256": "3fd5c771fe79a24ae37fa3b7d1df89182f8d4c0fbed3cd1b0e8d55d3067b9666",
          "finite": true,
          "abs_max": 1.513671875,
          "mean_abs": 0.07663175100479629
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            184,
            128
          ],
          "length": 188416,
          "sha256": "bd12aac4aa855a3bb845910156b63ac1b46a49b6ea642cb0ab0ec7452ce2c154",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.2227063768748294
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            184,
            128
          ],
          "length": 188416,
          "sha256": "e1a47f138367dfe00ad3c34fd12540e578aba277e0afaea5e2d00185f8a7e7c9",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 0.9710784757388984
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            184,
            128
          ],
          "length": 188416,
          "sha256": "84f9067bb6042fe9d7500a37c89e7dc2648552819c8ba532f02a00bc85a6db10",
          "finite": true,
          "abs_max": 43.375,
          "mean_abs": 1.3784165755281246
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            184,
            128
          ],
          "length": 188416,
          "sha256": "2ac62df17f63c570f3e29b42203981739640f95da3c9635d5e210fbceed0c88e",
          "finite": true,
          "abs_max": 181.875,
          "mean_abs": 14.721190819729362
        }
      ]
    },
    {
      "id": "wide_2obj_640x320_v4_cpu_single",
      "case_id": "wide_2obj_640x320",
      "contract": "v4",
      "provider": "cpu",
      "policy": "cpu_only",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": false,
      "vision_source": "computed",
      "vision_injected": false,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "cpu_only",
        "provider": "cpu",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": false,
        "strict_ep": false,
        "vision_provider": "cpu",
        "embed_provider": "cpu",
        "decoder_provider": "cpu",
        "mask_provider": "cpu",
        "graph_contract_version": "4",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 235,
      "image_tokens": 200,
      "prefill_chunks": 1,
      "kv_storage_len": 235,
      "attention_mask_lengths": [
        235
      ],
      "prefill_ms": 6494.935,
      "vision_finite": true,
      "vision_features": {
        "length": 409600,
        "sha256": "d60823335ea9c1db3fbc625f50a6a7f594afba445a56f7c2a6139736e0ee0592",
        "finite": true,
        "abs_max": 12.5,
        "mean_abs": 0.2932342777440499
      },
      "vision_deepstack": [
        {
          "length": 409600,
          "sha256": "3d1edf830736f044d180b7bf7ff124f23a8b081f9ce88c610fbb1f7c68b920c9",
          "finite": true,
          "abs_max": 17,
          "mean_abs": 0.392600398358627
        },
        {
          "length": 409600,
          "sha256": "0d97c00d93977574f6e6ad7192eb5e005ece4314fa0b9da74592f6bb2c2d2b7f",
          "finite": true,
          "abs_max": 8.890625,
          "mean_abs": 0.33640275120473234
        },
        {
          "length": 409600,
          "sha256": "6f1584ad6ba34980891d88f3324584d1658c3302f1412b95e6f71db85d7aed27",
          "finite": true,
          "abs_max": 17.546875,
          "mean_abs": 0.32900326526389106
        }
      ],
      "embeddings": {
        "length": 481280,
        "sha256": "8bf7cd411122c1a061b572d43de829753414d9bb58ac81bb2b4114fe1986b98d",
        "finite": true,
        "abs_max": 12.5,
        "mean_abs": 0.2530742021453408
      },
      "logits": {
        "length": 152680,
        "sha256": "16fb39d539424cf8be9364e7534414a92e9d08998b3714a6a38cbb4bc85bfc45",
        "finite": true,
        "abs_max": 23.671875,
        "mean_abs": 5.094962705595662
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.671875,
      "hidden": {
        "length": 2048,
        "sha256": "ff9c4d30aa242cade1d5be6b92c1b1854e51e4a240b0280e949be49434f4ffda",
        "finite": true,
        "abs_max": 345,
        "mean_abs": 81.20096489787102
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 235,
          "past_len": 0,
          "mask_len": 235,
          "embeddings": {
            "length": 481280,
            "sha256": "8bf7cd411122c1a061b572d43de829753414d9bb58ac81bb2b4114fe1986b98d",
            "finite": true,
            "abs_max": 12.5,
            "mean_abs": 0.2530742021453408
          },
          "logits": {
            "length": 152680,
            "sha256": "16fb39d539424cf8be9364e7534414a92e9d08998b3714a6a38cbb4bc85bfc45",
            "finite": true,
            "abs_max": 23.671875,
            "mean_abs": 5.094962705595662
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.671875,
          "hidden": {
            "length": 2048,
            "sha256": "ff9c4d30aa242cade1d5be6b92c1b1854e51e4a240b0280e949be49434f4ffda",
            "finite": true,
            "abs_max": 345,
            "mean_abs": 81.20096489787102
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "73a7286e44d9018c217b4aca5b4719d90b46d048656a9ce67a5aa37a988da6ac",
              "finite": true,
              "abs_max": 439.5,
              "mean_abs": 3.872696086080705
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "15b3d3c7b8533901575e1baffe0ca9b5bb616c910a865b1c3e6c0951ec65f10e",
              "finite": true,
              "abs_max": 1.513671875,
              "mean_abs": 0.0769319986389514
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "9ca821138b722d1880ad252bddc2fbaa8eaeffb929b40af4a33ec90b9d18587f",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2478546925629688
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "1659c4510ff173b9a7d5633492e6dad0727ebded2be5185114eb01167df6417a",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 0.991259975874539
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "8904961aa167dcb956f81f5f0e874681e65fccb983453245dc7574cd479697e8",
              "finite": true,
              "abs_max": 45.1875,
              "mean_abs": 1.3829018957630552
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "e0e6206165a95fbded92622861dbb89b9e0226b3345ec13e476df4d09e940475",
              "finite": true,
              "abs_max": 177.625,
              "mean_abs": 14.1677383807894
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "73a7286e44d9018c217b4aca5b4719d90b46d048656a9ce67a5aa37a988da6ac",
          "finite": true,
          "abs_max": 439.5,
          "mean_abs": 3.872696086080705
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "15b3d3c7b8533901575e1baffe0ca9b5bb616c910a865b1c3e6c0951ec65f10e",
          "finite": true,
          "abs_max": 1.513671875,
          "mean_abs": 0.0769319986389514
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "9ca821138b722d1880ad252bddc2fbaa8eaeffb929b40af4a33ec90b9d18587f",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.2478546925629688
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "1659c4510ff173b9a7d5633492e6dad0727ebded2be5185114eb01167df6417a",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 0.991259975874539
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "8904961aa167dcb956f81f5f0e874681e65fccb983453245dc7574cd479697e8",
          "finite": true,
          "abs_max": 45.1875,
          "mean_abs": 1.3829018957630552
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "e0e6206165a95fbded92622861dbb89b9e0226b3345ec13e476df4d09e940475",
          "finite": true,
          "abs_max": 177.625,
          "mean_abs": 14.1677383807894
        }
      ]
    },
    {
      "id": "tall_1obj_320x640_v4_cpu_single",
      "case_id": "tall_1obj_320x640",
      "contract": "v4",
      "provider": "cpu",
      "policy": "cpu_only",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": false,
      "vision_source": "computed",
      "vision_injected": false,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "cpu_only",
        "provider": "cpu",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": false,
        "strict_ep": false,
        "vision_provider": "cpu",
        "embed_provider": "cpu",
        "decoder_provider": "cpu",
        "mask_provider": "cpu",
        "graph_contract_version": "4",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 235,
      "image_tokens": 200,
      "prefill_chunks": 1,
      "kv_storage_len": 235,
      "attention_mask_lengths": [
        235
      ],
      "prefill_ms": 6489.995,
      "vision_finite": true,
      "vision_features": {
        "length": 409600,
        "sha256": "5f9fef5c2561c3b03c7e57b49ba044b2be792568cf5aef458d10b2ad4d6f6ac6",
        "finite": true,
        "abs_max": 12.4921875,
        "mean_abs": 0.29496911498732514
      },
      "vision_deepstack": [
        {
          "length": 409600,
          "sha256": "edf30b27b1eae5eb1269670174c020aca05c76520f58aa8e08d8c0f1ab8579c5",
          "finite": true,
          "abs_max": 16.03125,
          "mean_abs": 0.4088658672512975
        },
        {
          "length": 409600,
          "sha256": "4b18c39072b6e51eabe999e55ea621e0837fe1458156828528de8525411a9906",
          "finite": true,
          "abs_max": 8.5078125,
          "mean_abs": 0.31396859766900886
        },
        {
          "length": 409600,
          "sha256": "6c7794e073b4c4381070ab1d71a443556944cdad64c0bd285e71b74635cbe9fc",
          "finite": true,
          "abs_max": 16.484375,
          "mean_abs": 0.3317494075142895
        }
      ],
      "embeddings": {
        "length": 481280,
        "sha256": "0d6b4d0f4fea5acecaf9f22637399bae1391b28421ea766244b3af4009ae5d58",
        "finite": true,
        "abs_max": 12.4921875,
        "mean_abs": 0.25455065937366017
      },
      "logits": {
        "length": 152680,
        "sha256": "8f045c198fb79d5bbf19935589a556a17dc773df8bf6db56654761328f961891",
        "finite": true,
        "abs_max": 23.921875,
        "mean_abs": 5.111624922426327
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.921875,
      "hidden": {
        "length": 2048,
        "sha256": "dccb3b0aa3b48b90b122035f7218bb77c3b8f506dc03305585d6b2d7eb6a5feb",
        "finite": true,
        "abs_max": 342.25,
        "mean_abs": 82.34802112728357
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 235,
          "past_len": 0,
          "mask_len": 235,
          "embeddings": {
            "length": 481280,
            "sha256": "0d6b4d0f4fea5acecaf9f22637399bae1391b28421ea766244b3af4009ae5d58",
            "finite": true,
            "abs_max": 12.4921875,
            "mean_abs": 0.25455065937366017
          },
          "logits": {
            "length": 152680,
            "sha256": "8f045c198fb79d5bbf19935589a556a17dc773df8bf6db56654761328f961891",
            "finite": true,
            "abs_max": 23.921875,
            "mean_abs": 5.111624922426327
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.921875,
          "hidden": {
            "length": 2048,
            "sha256": "dccb3b0aa3b48b90b122035f7218bb77c3b8f506dc03305585d6b2d7eb6a5feb",
            "finite": true,
            "abs_max": 342.25,
            "mean_abs": 82.34802112728357
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "714775a616fcbde8cd6f73683ba42023d68e5e2120cbf30433112638be0f923a",
              "finite": true,
              "abs_max": 432.25,
              "mean_abs": 3.8432942129203433
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "752812659043059aaee27d397dd4ea8d1ed940607338a7e645d79836746ec353",
              "finite": true,
              "abs_max": 1.513671875,
              "mean_abs": 0.07606030135103402
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "4216899aa9ea061379f85ad57d58617db310a0b3d130d8337b8adce8f684d61f",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2154297643829077
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "4b56e80ba68353e1445deef668c50be6685b36b95335adf405bd4d92096d5ea1",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 0.9519522013660382
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "b64124238f48a767b0159b79a349ecebc0f99789ebda1a160fab82b09bcf5e8e",
              "finite": true,
              "abs_max": 47.90625,
              "mean_abs": 1.3822687534335505
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                235,
                128
              ],
              "length": 240640,
              "sha256": "e3b12b2f1063f353123900ba6a5cbc2e9a811099660da6e3c9e6590758b73f02",
              "finite": true,
              "abs_max": 173.25,
              "mean_abs": 14.605912177610222
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "714775a616fcbde8cd6f73683ba42023d68e5e2120cbf30433112638be0f923a",
          "finite": true,
          "abs_max": 432.25,
          "mean_abs": 3.8432942129203433
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "752812659043059aaee27d397dd4ea8d1ed940607338a7e645d79836746ec353",
          "finite": true,
          "abs_max": 1.513671875,
          "mean_abs": 0.07606030135103402
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "4216899aa9ea061379f85ad57d58617db310a0b3d130d8337b8adce8f684d61f",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.2154297643829077
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "4b56e80ba68353e1445deef668c50be6685b36b95335adf405bd4d92096d5ea1",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 0.9519522013660382
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "b64124238f48a767b0159b79a349ecebc0f99789ebda1a160fab82b09bcf5e8e",
          "finite": true,
          "abs_max": 47.90625,
          "mean_abs": 1.3822687534335505
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            235,
            128
          ],
          "length": 240640,
          "sha256": "e3b12b2f1063f353123900ba6a5cbc2e9a811099660da6e3c9e6590758b73f02",
          "finite": true,
          "abs_max": 173.25,
          "mean_abs": 14.605912177610222
        }
      ]
    },
    {
      "id": "extreme_wide_1024x96_v4_cpu_single",
      "case_id": "extreme_wide_1024x96",
      "contract": "v4",
      "provider": "cpu",
      "policy": "cpu_only",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": false,
      "vision_source": "computed",
      "vision_injected": false,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "cpu_only",
        "provider": "cpu",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": false,
        "strict_ep": false,
        "vision_provider": "cpu",
        "embed_provider": "cpu",
        "decoder_provider": "cpu",
        "mask_provider": "cpu",
        "graph_contract_version": "4",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 131,
      "image_tokens": 96,
      "prefill_chunks": 1,
      "kv_storage_len": 131,
      "attention_mask_lengths": [
        131
      ],
      "prefill_ms": 3700.963,
      "vision_finite": true,
      "vision_features": {
        "length": 196608,
        "sha256": "bd9c3a77014fbcd2b67b9f6e3a70b73b9968e70357fac4503200a9abdc70e23a",
        "finite": true,
        "abs_max": 10.6171875,
        "mean_abs": 0.25263990814770904
      },
      "vision_deepstack": [
        {
          "length": 196608,
          "sha256": "5afa6ea3230d7819d2d4de7c40ec5a4b6f96fdfe517d159f54156a943e8c9900",
          "finite": true,
          "abs_max": 14.109375,
          "mean_abs": 0.34270048916429613
        },
        {
          "length": 196608,
          "sha256": "b3e37dac8bbda0aa00c5cffa222e7f65b229a5f3a80eea3839219d51cb07d6e7",
          "finite": true,
          "abs_max": 7.109375,
          "mean_abs": 0.3343553811128004
        },
        {
          "length": 196608,
          "sha256": "dc6b0acede871278afc8703ef159bd6b5faab517a447722e0c75cc6d19dfddf3",
          "finite": true,
          "abs_max": 10.5859375,
          "mean_abs": 0.30010486537715525
        }
      ],
      "embeddings": {
        "length": 268288,
        "sha256": "7e17b432039d945a7401dcdf5380bfdd967b3f8fcf1c5d9225857c619c8aac9c",
        "finite": true,
        "abs_max": 10.6171875,
        "mean_abs": 0.1914428483780548
      },
      "logits": {
        "length": 152680,
        "sha256": "02cf15e3695caba0654b7e71cd2d3914e0c8f934ca404f375afffbb3d7da0b25",
        "finite": true,
        "abs_max": 23.390625,
        "mean_abs": 5.278787182854332
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.390625,
      "hidden": {
        "length": 2048,
        "sha256": "5d63b67da338a77d1bc9f0aeaba17a25c5c5a679d64d6122606cce151c1f4997",
        "finite": true,
        "abs_max": 343.25,
        "mean_abs": 81.96755114197731
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 131,
          "past_len": 0,
          "mask_len": 131,
          "embeddings": {
            "length": 268288,
            "sha256": "7e17b432039d945a7401dcdf5380bfdd967b3f8fcf1c5d9225857c619c8aac9c",
            "finite": true,
            "abs_max": 10.6171875,
            "mean_abs": 0.1914428483780548
          },
          "logits": {
            "length": 152680,
            "sha256": "02cf15e3695caba0654b7e71cd2d3914e0c8f934ca404f375afffbb3d7da0b25",
            "finite": true,
            "abs_max": 23.390625,
            "mean_abs": 5.278787182854332
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.390625,
          "hidden": {
            "length": 2048,
            "sha256": "5d63b67da338a77d1bc9f0aeaba17a25c5c5a679d64d6122606cce151c1f4997",
            "finite": true,
            "abs_max": 343.25,
            "mean_abs": 81.96755114197731
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                131,
                128
              ],
              "length": 134144,
              "sha256": "88582b19407b4d81d22ea8ca2a960840bd35e9cb0c3a5123f0861996f3ee87c7",
              "finite": true,
              "abs_max": 449.5,
              "mean_abs": 3.809353879092613
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                131,
                128
              ],
              "length": 134144,
              "sha256": "77a162f9d2c1f1b935777b391757e368865be4fd93e361297474c3f63335c505",
              "finite": true,
              "abs_max": 1.513671875,
              "mean_abs": 0.07728328798694949
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                131,
                128
              ],
              "length": 134144,
              "sha256": "37263204f6399e70574c9016c299c18a5a98c8fb2f0bc9e3b90dec1e17f006cc",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2283538335259783
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                131,
                128
              ],
              "length": 134144,
              "sha256": "119e2c5405157a567d253ed07c96acf14bc9f92c32b7a84126b719f524ca796e",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.0022518045428024
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                131,
                128
              ],
              "length": 134144,
              "sha256": "62d2ad77f1c58b5d59bb65a60f444cbb9b8de83a717c62b80dd24f1c83c1dfe4",
              "finite": true,
              "abs_max": 45,
              "mean_abs": 1.35206172498119
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                131,
                128
              ],
              "length": 134144,
              "sha256": "3a8637b55fd3d732f4e0c63a476d4fdd065b107d5bd4262dc81b06a8e0282dea",
              "finite": true,
              "abs_max": 174.25,
              "mean_abs": 15.176795186569118
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            131,
            128
          ],
          "length": 134144,
          "sha256": "88582b19407b4d81d22ea8ca2a960840bd35e9cb0c3a5123f0861996f3ee87c7",
          "finite": true,
          "abs_max": 449.5,
          "mean_abs": 3.809353879092613
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            131,
            128
          ],
          "length": 134144,
          "sha256": "77a162f9d2c1f1b935777b391757e368865be4fd93e361297474c3f63335c505",
          "finite": true,
          "abs_max": 1.513671875,
          "mean_abs": 0.07728328798694949
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            131,
            128
          ],
          "length": 134144,
          "sha256": "37263204f6399e70574c9016c299c18a5a98c8fb2f0bc9e3b90dec1e17f006cc",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.2283538335259783
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            131,
            128
          ],
          "length": 134144,
          "sha256": "119e2c5405157a567d253ed07c96acf14bc9f92c32b7a84126b719f524ca796e",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 1.0022518045428024
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            131,
            128
          ],
          "length": 134144,
          "sha256": "62d2ad77f1c58b5d59bb65a60f444cbb9b8de83a717c62b80dd24f1c83c1dfe4",
          "finite": true,
          "abs_max": 45,
          "mean_abs": 1.35206172498119
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            131,
            128
          ],
          "length": 134144,
          "sha256": "3a8637b55fd3d732f4e0c63a476d4fdd065b107d5bd4262dc81b06a8e0282dea",
          "finite": true,
          "abs_max": 174.25,
          "mean_abs": 15.176795186569118
        }
      ]
    },
    {
      "id": "ocr_chinese_512x256_v4_cpu_single",
      "case_id": "ocr_chinese_512x256",
      "contract": "v4",
      "provider": "cpu",
      "policy": "cpu_only",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": false,
      "vision_source": "computed",
      "vision_injected": false,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "cpu_only",
        "provider": "cpu",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": false,
        "strict_ep": false,
        "vision_provider": "cpu",
        "embed_provider": "cpu",
        "decoder_provider": "cpu",
        "mask_provider": "cpu",
        "graph_contract_version": "4",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 157,
      "image_tokens": 128,
      "prefill_chunks": 1,
      "kv_storage_len": 157,
      "attention_mask_lengths": [
        157
      ],
      "prefill_ms": 4486.786,
      "vision_finite": true,
      "vision_features": {
        "length": 262144,
        "sha256": "3437db6ad9046bc8dbf6a897fa091b5a7f588f3326494436b78d657a2583bf7d",
        "finite": true,
        "abs_max": 9.4609375,
        "mean_abs": 0.30581971127480756
      },
      "vision_deepstack": [
        {
          "length": 262144,
          "sha256": "9c7be74a0065420801d74c7b3c6e25c295be050823c39a49ab2cacf64ad4c3ba",
          "finite": true,
          "abs_max": 14.25,
          "mean_abs": 0.35858395422860667
        },
        {
          "length": 262144,
          "sha256": "0709bbef30eebb61a10a38e849f1e82f493c1800ad44cea52452abef6a2ef069",
          "finite": true,
          "abs_max": 7.39453125,
          "mean_abs": 0.310243793943755
        },
        {
          "length": 262144,
          "sha256": "af3d323de3444cda6ec4ea16959c821155e408499efc8a1bbd9640944317b2c4",
          "finite": true,
          "abs_max": 12.2421875,
          "mean_abs": 0.28264735001312147
        }
      ],
      "embeddings": {
        "length": 321536,
        "sha256": "d46bfb69a7d2528e92e8245255076466e9378302b1cc54cda8e1ef3aec0600b3",
        "finite": true,
        "abs_max": 9.4609375,
        "mean_abs": 0.25358208212360095
      },
      "logits": {
        "length": 152680,
        "sha256": "989532ed01ff8b5c49607ca9be666589598d7e1c5b78734fcfd064ce8394fc57",
        "finite": true,
        "abs_max": 22.140625,
        "mean_abs": 5.569812015540662
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 22.140625,
      "hidden": {
        "length": 2048,
        "sha256": "40b202a637bb1022727f3219c6a20456e0d66f5be58364f5c1eb90dbdd959a29",
        "finite": true,
        "abs_max": 293,
        "mean_abs": 79.95113527774811
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 157,
          "past_len": 0,
          "mask_len": 157,
          "embeddings": {
            "length": 321536,
            "sha256": "d46bfb69a7d2528e92e8245255076466e9378302b1cc54cda8e1ef3aec0600b3",
            "finite": true,
            "abs_max": 9.4609375,
            "mean_abs": 0.25358208212360095
          },
          "logits": {
            "length": 152680,
            "sha256": "989532ed01ff8b5c49607ca9be666589598d7e1c5b78734fcfd064ce8394fc57",
            "finite": true,
            "abs_max": 22.140625,
            "mean_abs": 5.569812015540662
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 22.140625,
          "hidden": {
            "length": 2048,
            "sha256": "40b202a637bb1022727f3219c6a20456e0d66f5be58364f5c1eb90dbdd959a29",
            "finite": true,
            "abs_max": 293,
            "mean_abs": 79.95113527774811
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                157,
                128
              ],
              "length": 160768,
              "sha256": "adc08b04d330f9bcac423b8c23a503e64ce5ad7199ca57f4ca84a541c5cc97d8",
              "finite": true,
              "abs_max": 445.5,
              "mean_abs": 3.8632715627184777
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                157,
                128
              ],
              "length": 160768,
              "sha256": "059b43f9e3742166570ddc51e46c4f6d6445acfee69907a0dd0ef1ee66ea464d",
              "finite": true,
              "abs_max": 1.513671875,
              "mean_abs": 0.07994524995458259
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                157,
                128
              ],
              "length": 160768,
              "sha256": "32dd11c31467e603479b55adf2d367e1238c308cb30a50d5cfce68f120c335cd",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2381670255919142
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                157,
                128
              ],
              "length": 160768,
              "sha256": "b83389038ed418738e77f7e164395fb4d8bfdc3f7d555b748e81f2501d0f348b",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.0450872574205463
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                157,
                128
              ],
              "length": 160768,
              "sha256": "8b4b93e152490d100ade59679d752b8f34c1509d9e60eb2c82d3a3c1b296539e",
              "finite": true,
              "abs_max": 41.59375,
              "mean_abs": 1.3645418619334395
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                157,
                128
              ],
              "length": 160768,
              "sha256": "52c9fc6c834726bd131a5da9668a9dd878db578fff6315927d15e3e9623f4b3b",
              "finite": true,
              "abs_max": 166.25,
              "mean_abs": 14.290529666717644
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            157,
            128
          ],
          "length": 160768,
          "sha256": "adc08b04d330f9bcac423b8c23a503e64ce5ad7199ca57f4ca84a541c5cc97d8",
          "finite": true,
          "abs_max": 445.5,
          "mean_abs": 3.8632715627184777
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            157,
            128
          ],
          "length": 160768,
          "sha256": "059b43f9e3742166570ddc51e46c4f6d6445acfee69907a0dd0ef1ee66ea464d",
          "finite": true,
          "abs_max": 1.513671875,
          "mean_abs": 0.07994524995458259
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            157,
            128
          ],
          "length": 160768,
          "sha256": "32dd11c31467e603479b55adf2d367e1238c308cb30a50d5cfce68f120c335cd",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.2381670255919142
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            157,
            128
          ],
          "length": 160768,
          "sha256": "b83389038ed418738e77f7e164395fb4d8bfdc3f7d555b748e81f2501d0f348b",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 1.0450872574205463
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            157,
            128
          ],
          "length": 160768,
          "sha256": "8b4b93e152490d100ade59679d752b8f34c1509d9e60eb2c82d3a3c1b296539e",
          "finite": true,
          "abs_max": 41.59375,
          "mean_abs": 1.3645418619334395
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            157,
            128
          ],
          "length": 160768,
          "sha256": "52c9fc6c834726bd131a5da9668a9dd878db578fff6315927d15e3e9623f4b3b",
          "finite": true,
          "abs_max": 166.25,
          "mean_abs": 14.290529666717644
        }
      ]
    },
    {
      "id": "blank_empty_320x192_v4_cpu_single",
      "case_id": "blank_empty_320x192",
      "contract": "v4",
      "provider": "cpu",
      "policy": "cpu_only",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": false,
      "vision_source": "computed",
      "vision_injected": false,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "cpu_only",
        "provider": "cpu",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": false,
        "strict_ep": false,
        "vision_provider": "cpu",
        "embed_provider": "cpu",
        "decoder_provider": "cpu",
        "mask_provider": "cpu",
        "graph_contract_version": "4",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 95,
      "image_tokens": 60,
      "prefill_chunks": 1,
      "kv_storage_len": 95,
      "attention_mask_lengths": [
        95
      ],
      "prefill_ms": 2680.468,
      "vision_finite": true,
      "vision_features": {
        "length": 122880,
        "sha256": "f7b87abbb4529a71375f7da4a8be294340127ecabeda536d92b1daf1dbe114ea",
        "finite": true,
        "abs_max": 9.9296875,
        "mean_abs": 0.233534800230215
      },
      "vision_deepstack": [
        {
          "length": 122880,
          "sha256": "7be97ceb88a29b70b2c6fea4b123dff40de711cde958c90d89e9567b7cfa1e58",
          "finite": true,
          "abs_max": 11.3203125,
          "mean_abs": 0.36608547594369156
        },
        {
          "length": 122880,
          "sha256": "5472b2fb5033352fe4aafcd19b0af232f69be965fe1a8ff2051ee433c06ac2bc",
          "finite": true,
          "abs_max": 5.22265625,
          "mean_abs": 0.36309549084301884
        },
        {
          "length": 122880,
          "sha256": "9075bf5b6cf386acc0f62c43c9cb73fe58673b6b1b7caf0fee7ede02f79ae574",
          "finite": true,
          "abs_max": 14.0078125,
          "mean_abs": 0.3602417267684359
        }
      ],
      "embeddings": {
        "length": 194560,
        "sha256": "0d2c57156325553f701635ea6826cf4269266b1b12f28a9650e866352c7e3968",
        "finite": true,
        "abs_max": 9.9296875,
        "mean_abs": 0.15618599967534752
      },
      "logits": {
        "length": 152680,
        "sha256": "17ad26236e9d4305c74ca77e6b5517d81eb441821a35949368dc09b63a9103ba",
        "finite": true,
        "abs_max": 23.40625,
        "mean_abs": 5.2902794094096
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.40625,
      "hidden": {
        "length": 2048,
        "sha256": "6c3e54d227a44b3ccaff9e0dec6868a56b611f799c645945c04d7a2fa781ee9f",
        "finite": true,
        "abs_max": 324.25,
        "mean_abs": 81.56271821260452
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 95,
          "past_len": 0,
          "mask_len": 95,
          "embeddings": {
            "length": 194560,
            "sha256": "0d2c57156325553f701635ea6826cf4269266b1b12f28a9650e866352c7e3968",
            "finite": true,
            "abs_max": 9.9296875,
            "mean_abs": 0.15618599967534752
          },
          "logits": {
            "length": 152680,
            "sha256": "17ad26236e9d4305c74ca77e6b5517d81eb441821a35949368dc09b63a9103ba",
            "finite": true,
            "abs_max": 23.40625,
            "mean_abs": 5.2902794094096
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.40625,
          "hidden": {
            "length": 2048,
            "sha256": "6c3e54d227a44b3ccaff9e0dec6868a56b611f799c645945c04d7a2fa781ee9f",
            "finite": true,
            "abs_max": 324.25,
            "mean_abs": 81.56271821260452
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                95,
                128
              ],
              "length": 97280,
              "sha256": "022a9f94f21bd31e3d82c6351b032b7f72afa88b01aaeea788724278174c596b",
              "finite": true,
              "abs_max": 438.75,
              "mean_abs": 3.6744243469524296
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                95,
                128
              ],
              "length": 97280,
              "sha256": "068500aef2ee070925819832a1f857badd795d897751ce6bfa3c417e42a55d7b",
              "finite": true,
              "abs_max": 1.513671875,
              "mean_abs": 0.07906297628927093
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                95,
                128
              ],
              "length": 97280,
              "sha256": "ce88b4bad8e97f2096a7900e241db384537f8b7f0d209c768cccd7c841d91dc5",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2270722327962225
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                95,
                128
              ],
              "length": 97280,
              "sha256": "512e57c2b1ab86888ee4a1c68afaa5cd8871ec8a5c054b07e5c1ee510a08fb58",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.0197733636565605
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                95,
                128
              ],
              "length": 97280,
              "sha256": "992085472ec11796a06d5624a6331f3978cb1c7b9266c5a0e68ba777f88fc59f",
              "finite": true,
              "abs_max": 40.75,
              "mean_abs": 1.3361099559605416
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                95,
                128
              ],
              "length": 97280,
              "sha256": "cf0d0ec09cea7e3b9e3278181813bbc7e40fd22ca9eb623e337cdb2a5e75f96d",
              "finite": true,
              "abs_max": 183.25,
              "mean_abs": 15.11099678034845
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            95,
            128
          ],
          "length": 97280,
          "sha256": "022a9f94f21bd31e3d82c6351b032b7f72afa88b01aaeea788724278174c596b",
          "finite": true,
          "abs_max": 438.75,
          "mean_abs": 3.6744243469524296
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            95,
            128
          ],
          "length": 97280,
          "sha256": "068500aef2ee070925819832a1f857badd795d897751ce6bfa3c417e42a55d7b",
          "finite": true,
          "abs_max": 1.513671875,
          "mean_abs": 0.07906297628927093
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            95,
            128
          ],
          "length": 97280,
          "sha256": "ce88b4bad8e97f2096a7900e241db384537f8b7f0d209c768cccd7c841d91dc5",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.2270722327962225
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            95,
            128
          ],
          "length": 97280,
          "sha256": "512e57c2b1ab86888ee4a1c68afaa5cd8871ec8a5c054b07e5c1ee510a08fb58",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 1.0197733636565605
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            95,
            128
          ],
          "length": 97280,
          "sha256": "992085472ec11796a06d5624a6331f3978cb1c7b9266c5a0e68ba777f88fc59f",
          "finite": true,
          "abs_max": 40.75,
          "mean_abs": 1.3361099559605416
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            95,
            128
          ],
          "length": 97280,
          "sha256": "cf0d0ec09cea7e3b9e3278181813bbc7e40fd22ca9eb623e337cdb2a5e75f96d",
          "finite": true,
          "abs_max": 183.25,
          "mean_abs": 15.11099678034845
        }
      ]
    },
    {
      "id": "multi_5obj_480x480_v4_cpu_single",
      "case_id": "multi_5obj_480x480",
      "contract": "v4",
      "provider": "cpu",
      "policy": "cpu_only",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": false,
      "vision_source": "computed",
      "vision_injected": false,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "cpu_only",
        "provider": "cpu",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": false,
        "strict_ep": false,
        "vision_provider": "cpu",
        "embed_provider": "cpu",
        "decoder_provider": "cpu",
        "mask_provider": "cpu",
        "graph_contract_version": "4",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 260,
      "image_tokens": 225,
      "prefill_chunks": 1,
      "kv_storage_len": 260,
      "attention_mask_lengths": [
        260
      ],
      "prefill_ms": 7373.64,
      "vision_finite": true,
      "vision_features": {
        "length": 460800,
        "sha256": "0088949330fd97993f8724806da0dcb53ca5393a19b4c36d0b0de28192277dbe",
        "finite": true,
        "abs_max": 13.6953125,
        "mean_abs": 0.30680523606469956
      },
      "vision_deepstack": [
        {
          "length": 460800,
          "sha256": "7a39be301258c8647eaa062455bdc6b3974f20aa7386efeeb1f324a873ab9447",
          "finite": true,
          "abs_max": 16.921875,
          "mean_abs": 0.4093935111284049
        },
        {
          "length": 460800,
          "sha256": "077418d5af7a3c94167cc872a8a1c26041b9b4622216c0d6cebf8492536d2ad8",
          "finite": true,
          "abs_max": 8.28125,
          "mean_abs": 0.3462756563609259
        },
        {
          "length": 460800,
          "sha256": "8839360d5c286be3e5ca8088b53ed646ca82ef9b15fd8c9d0a40f0c1e5786ee5",
          "finite": true,
          "abs_max": 15.046875,
          "mean_abs": 0.31325807705120595
        }
      ],
      "embeddings": {
        "length": 532480,
        "sha256": "268dc7cdc6ff082704a03cf5bbd023a39f3284c2f5d8a6b2a7ce9a30ea26b877",
        "finite": true,
        "abs_max": 13.6953125,
        "mean_abs": 0.268679846422702
      },
      "logits": {
        "length": 152680,
        "sha256": "772b0fbb6fc9364992d280d3a997846b83b5d866a9948869ffcd2f27cae3560b",
        "finite": true,
        "abs_max": 23.71875,
        "mean_abs": 5.145504996489723
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.71875,
      "hidden": {
        "length": 2048,
        "sha256": "66dcbef8fb0d1de3a247963501d174ae5f958b1bc7d6f64168a43ae9911b7bd5",
        "finite": true,
        "abs_max": 352.5,
        "mean_abs": 82.24053324759007
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 260,
          "past_len": 0,
          "mask_len": 260,
          "embeddings": {
            "length": 532480,
            "sha256": "268dc7cdc6ff082704a03cf5bbd023a39f3284c2f5d8a6b2a7ce9a30ea26b877",
            "finite": true,
            "abs_max": 13.6953125,
            "mean_abs": 0.268679846422702
          },
          "logits": {
            "length": 152680,
            "sha256": "772b0fbb6fc9364992d280d3a997846b83b5d866a9948869ffcd2f27cae3560b",
            "finite": true,
            "abs_max": 23.71875,
            "mean_abs": 5.145504996489723
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.71875,
          "hidden": {
            "length": 2048,
            "sha256": "66dcbef8fb0d1de3a247963501d174ae5f958b1bc7d6f64168a43ae9911b7bd5",
            "finite": true,
            "abs_max": 352.5,
            "mean_abs": 82.24053324759007
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                260,
                128
              ],
              "length": 266240,
              "sha256": "90e1c478f574c142db8e5c5cec3f3e47f16a5cf6890b85e655738f9429e7ebc5",
              "finite": true,
              "abs_max": 437,
              "mean_abs": 3.8980751516001946
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                260,
                128
              ],
              "length": 266240,
              "sha256": "e6cce24bec82b40516366fc1eb1f6f816e281e5989821882b785ad51b3a59c22",
              "finite": true,
              "abs_max": 1.513671875,
              "mean_abs": 0.07694989889255689
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                260,
                128
              ],
              "length": 266240,
              "sha256": "f5d896de69f1cd2eb5ab1aa7e76dec0d0d22c5f0a3893d5c3558bf837da50168",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2528198219793223
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                260,
                128
              ],
              "length": 266240,
              "sha256": "868091c6257d3e60b7f0a103c6296d54649932e1767f1b02cadff853e9fe6db5",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.013640997044142
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                260,
                128
              ],
              "length": 266240,
              "sha256": "5dfc0754e24f5262025106a4f76048d15ade504e5fb174754127efd3fa39a69a",
              "finite": true,
              "abs_max": 45.59375,
              "mean_abs": 1.3917475307288651
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                260,
                128
              ],
              "length": 266240,
              "sha256": "73b2f8175e4e187e71d1fb05b5b903687eee53a13972d1b81aaf132a05a36e01",
              "finite": true,
              "abs_max": 173.75,
              "mean_abs": 14.180763242361941
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            260,
            128
          ],
          "length": 266240,
          "sha256": "90e1c478f574c142db8e5c5cec3f3e47f16a5cf6890b85e655738f9429e7ebc5",
          "finite": true,
          "abs_max": 437,
          "mean_abs": 3.8980751516001946
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            260,
            128
          ],
          "length": 266240,
          "sha256": "e6cce24bec82b40516366fc1eb1f6f816e281e5989821882b785ad51b3a59c22",
          "finite": true,
          "abs_max": 1.513671875,
          "mean_abs": 0.07694989889255689
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            260,
            128
          ],
          "length": 266240,
          "sha256": "f5d896de69f1cd2eb5ab1aa7e76dec0d0d22c5f0a3893d5c3558bf837da50168",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.2528198219793223
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            260,
            128
          ],
          "length": 266240,
          "sha256": "868091c6257d3e60b7f0a103c6296d54649932e1767f1b02cadff853e9fe6db5",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 1.013640997044142
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            260,
            128
          ],
          "length": 266240,
          "sha256": "5dfc0754e24f5262025106a4f76048d15ade504e5fb174754127efd3fa39a69a",
          "finite": true,
          "abs_max": 45.59375,
          "mean_abs": 1.3917475307288651
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            260,
            128
          ],
          "length": 266240,
          "sha256": "73b2f8175e4e187e71d1fb05b5b903687eee53a13972d1b81aaf132a05a36e01",
          "finite": true,
          "abs_max": 173.75,
          "mean_abs": 14.180763242361941
        }
      ]
    },
    {
      "id": "no_match_unicorn_384x384_v4_cpu_single",
      "case_id": "no_match_unicorn_384x384",
      "contract": "v4",
      "provider": "cpu",
      "policy": "cpu_only",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": false,
      "vision_source": "computed",
      "vision_injected": false,
      "embedding_source": "computed",
      "embedding_injected": false,
      "execution": {
        "policy": "cpu_only",
        "provider": "cpu",
        "ort_reported_version": "1.32.0",
        "cuda_initialized": false,
        "strict_ep": false,
        "vision_provider": "cpu",
        "embed_provider": "cpu",
        "decoder_provider": "cpu",
        "mask_provider": "cpu",
        "graph_contract_version": "4",
        "variant": "fp16",
        "activation_dtype": "float16"
      },
      "prompt_tokens": 178,
      "image_tokens": 144,
      "prefill_chunks": 1,
      "kv_storage_len": 178,
      "attention_mask_lengths": [
        178
      ],
      "prefill_ms": 4964.821,
      "vision_finite": true,
      "vision_features": {
        "length": 294912,
        "sha256": "0cd9b9db0bbb7dee946e4cb1b2b84ef2063a6c996e42bb679490e060f6b9226c",
        "finite": true,
        "abs_max": 13.734375,
        "mean_abs": 0.28707544117868466
      },
      "vision_deepstack": [
        {
          "length": 294912,
          "sha256": "f7d8bb056846ec4ecd62045b26c80c37b0bd56daa2bdd80d1d39faee763cdb1c",
          "finite": true,
          "abs_max": 14.2890625,
          "mean_abs": 0.4004319920426901
        },
        {
          "length": 294912,
          "sha256": "005986778a53ead782c3cc00089e948389b186b1e0d302690f6215cdbd70e077",
          "finite": true,
          "abs_max": 8.8828125,
          "mean_abs": 0.31171818400151907
        },
        {
          "length": 294912,
          "sha256": "9c4cd5723905d8c799781fd345e32a4af20289418b57ea074995b59064f66139",
          "finite": true,
          "abs_max": 15.109375,
          "mean_abs": 0.32662793952295033
        }
      ],
      "embeddings": {
        "length": 364544,
        "sha256": "929caabf6817dd217b37951700afe3d546c99923f6de772a79688c4eede326f2",
        "finite": true,
        "abs_max": 13.734375,
        "mean_abs": 0.23674155704695418
      },
      "logits": {
        "length": 152680,
        "sha256": "61472cd71066706af1240f403901fb94f55d3d76f374cc997f72c561f0c66e38",
        "finite": true,
        "abs_max": 23.78125,
        "mean_abs": 5.233245664422725
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.78125,
      "hidden": {
        "length": 2048,
        "sha256": "944352801b2ae55de0a884e9b58264ea9ab79527370bc2d64d37ab069ccf12f5",
        "finite": true,
        "abs_max": 329.25,
        "mean_abs": 82.18095377087593
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 178,
          "past_len": 0,
          "mask_len": 178,
          "embeddings": {
            "length": 364544,
            "sha256": "929caabf6817dd217b37951700afe3d546c99923f6de772a79688c4eede326f2",
            "finite": true,
            "abs_max": 13.734375,
            "mean_abs": 0.23674155704695418
          },
          "logits": {
            "length": 152680,
            "sha256": "61472cd71066706af1240f403901fb94f55d3d76f374cc997f72c561f0c66e38",
            "finite": true,
            "abs_max": 23.78125,
            "mean_abs": 5.233245664422725
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.78125,
          "hidden": {
            "length": 2048,
            "sha256": "944352801b2ae55de0a884e9b58264ea9ab79527370bc2d64d37ab069ccf12f5",
            "finite": true,
            "abs_max": 329.25,
            "mean_abs": 82.18095377087593
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                178,
                128
              ],
              "length": 182272,
              "sha256": "381ee9c9545d259daa9c335b1ef22a7ad01c85a35da83f0a562abe8b207cc49d",
              "finite": true,
              "abs_max": 437,
              "mean_abs": 3.818527291546539
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                178,
                128
              ],
              "length": 182272,
              "sha256": "cc17ae7db9bfddaad49c88e5a50e768151d3a37e3c926d8958c611c1dca41ba5",
              "finite": true,
              "abs_max": 1.513671875,
              "mean_abs": 0.07676603731907265
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                178,
                128
              ],
              "length": 182272,
              "sha256": "e1fe671e6aa7c08564af29c2af51fc68272d3de9d72d5700685f60689504a76b",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2300319075398016
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                178,
                128
              ],
              "length": 182272,
              "sha256": "61e97ca9c86448a6fa9c0bde58a8426950728a0e9cf1185a09bb8f1cde316c03",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 0.9840979842623444
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                178,
                128
              ],
              "length": 182272,
              "sha256": "15a4018359b18cd6b566c75b02a482b3cc2c2bbe0416ed594032b21ede398739",
              "finite": true,
              "abs_max": 44.96875,
              "mean_abs": 1.3746191387609552
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                178,
                128
              ],
              "length": 182272,
              "sha256": "e3cc0dea8d98cfb369fc87e8be39c2ee39d96970ad29f8debabbb6207fcd6b2f",
              "finite": true,
              "abs_max": 178.375,
              "mean_abs": 13.962337177547004
            }
          ]
        }
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "shape": [
            8,
            178,
            128
          ],
          "length": 182272,
          "sha256": "381ee9c9545d259daa9c335b1ef22a7ad01c85a35da83f0a562abe8b207cc49d",
          "finite": true,
          "abs_max": 437,
          "mean_abs": 3.818527291546539
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "shape": [
            8,
            178,
            128
          ],
          "length": 182272,
          "sha256": "cc17ae7db9bfddaad49c88e5a50e768151d3a37e3c926d8958c611c1dca41ba5",
          "finite": true,
          "abs_max": 1.513671875,
          "mean_abs": 0.07676603731907265
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "shape": [
            8,
            178,
            128
          ],
          "length": 182272,
          "sha256": "e1fe671e6aa7c08564af29c2af51fc68272d3de9d72d5700685f60689504a76b",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.2300319075398016
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "shape": [
            8,
            178,
            128
          ],
          "length": 182272,
          "sha256": "61e97ca9c86448a6fa9c0bde58a8426950728a0e9cf1185a09bb8f1cde316c03",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 0.9840979842623444
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "shape": [
            8,
            178,
            128
          ],
          "length": 182272,
          "sha256": "15a4018359b18cd6b566c75b02a482b3cc2c2bbe0416ed594032b21ede398739",
          "finite": true,
          "abs_max": 44.96875,
          "mean_abs": 1.3746191387609552
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "shape": [
            8,
            178,
            128
          ],
          "length": 182272,
          "sha256": "e3cc0dea8d98cfb369fc87e8be39c2ee39d96970ad29f8debabbb6207fcd6b2f",
          "finite": true,
          "abs_max": 178.375,
          "mean_abs": 13.962337177547004
        }
      ]
    }
  ],
  "comparisons": [
    {
      "id": "total_provider_square_1to1_1obj",
      "category": "provider_decomposition",
      "a": "square_1to1_1obj_v3_cpu_single",
      "b": "square_1to1_1obj_v3_cuda_single_ecpu",
      "logits": {
        "exact": false,
        "max_abs_diff": 0.03515625,
        "mean_abs_diff": 0.005853834199380712,
        "cosine": 0.9999991724340582,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.71875,
        "top1_value_b": 23.71875
      },
      "hidden": {
        "exact": false,
        "max_abs_diff": 1,
        "mean_abs_diff": 0.1748848259449005,
        "cosine": 0.9999974958704418
      },
      "embeddings": {
        "exact": false,
        "max_abs_diff": 0.3046875,
        "mean_abs_diff": 0.0015681295094077668,
        "cosine": 0.9999516977188808
      },
      "vision_features": {
        "exact": false,
        "max_abs_diff": 0.3046875,
        "mean_abs_diff": 0.0019492720984999323,
        "cosine": 0.9999516347189696
      },
      "vision_deepstack_exact": [
        false,
        false,
        false
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 2.75,
          "mean_abs_diff": 0.006955704669983194
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.019775390625,
          "mean_abs_diff": 0.0004493270476489177
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.82421875,
          "mean_abs_diff": 0.005744485865157181
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 1.51953125,
          "mean_abs_diff": 0.006723675440460985
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 1.15625,
          "mean_abs_diff": 0.011206127147778203
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 6.54296875,
          "mean_abs_diff": 0.16604826796420086
        }
      ],
      "chunk_outputs_exact": false
    },
    {
      "id": "contract_cuda_square_1to1_1obj",
      "category": "graph_contract",
      "a": "square_1to1_1obj_v3_cuda_single_ecpu",
      "b": "square_1to1_1obj_v4_cuda_single_ecpu",
      "logits": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.71875,
        "top1_value_b": 23.71875
      },
      "hidden": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "embeddings": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_features": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_deepstack_exact": [
        true,
        true,
        true
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        }
      ],
      "chunk_outputs_exact": true
    },
    {
      "id": "contract_cpu_square_1to1_1obj",
      "category": "graph_contract",
      "a": "square_1to1_1obj_v3_cpu_single",
      "b": "square_1to1_1obj_v4_cpu_single",
      "logits": {
        "exact": false,
        "max_abs_diff": 0.015625,
        "mean_abs_diff": 0.0018677435700169465,
        "cosine": 0.999999875230536,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.71875,
        "top1_value_b": 23.71875
      },
      "hidden": {
        "exact": false,
        "max_abs_diff": 0.25,
        "mean_abs_diff": 0.05827005207538605,
        "cosine": 0.9999996926563126
      },
      "embeddings": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_features": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_deepstack_exact": [
        true,
        true,
        true
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.125,
          "mean_abs_diff": 0.00017389102888361202
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.0703125,
          "mean_abs_diff": 0.000658616543274019
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.5,
          "mean_abs_diff": 0.0008799451144474595
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.046875,
          "mean_abs_diff": 0.0015294431008310084
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.2861328125,
          "mean_abs_diff": 0.02296339637891249
        }
      ],
      "chunk_outputs_exact": false
    },
    {
      "id": "embed_v3_square_1to1_1obj",
      "category": "embed_placement",
      "a": "square_1to1_1obj_v3_cuda_single_ecpu",
      "b": "square_1to1_1obj_v3_cuda_single_egpu",
      "logits": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.71875,
        "top1_value_b": 23.71875
      },
      "hidden": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "embeddings": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_features": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_deepstack_exact": [
        true,
        true,
        true
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        }
      ],
      "chunk_outputs_exact": true
    },
    {
      "id": "embed_v4_square_1to1_1obj",
      "category": "embed_placement",
      "a": "square_1to1_1obj_v4_cuda_single_ecpu",
      "b": "square_1to1_1obj_v4_cuda_single_egpu",
      "logits": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.71875,
        "top1_value_b": 23.71875
      },
      "hidden": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "embeddings": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_features": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_deepstack_exact": [
        true,
        true,
        true
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        }
      ],
      "chunk_outputs_exact": true
    },
    {
      "id": "decoder_fixed_vision_square_1to1_1obj",
      "category": "provider_decomposition",
      "a": "square_1to1_1obj_v3_cpu_vision_cuda",
      "b": "square_1to1_1obj_v3_cuda_single_ecpu",
      "logits": {
        "exact": false,
        "max_abs_diff": 0.03125,
        "mean_abs_diff": 0.005173825482157847,
        "cosine": 0.999999311711574,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.71875,
        "top1_value_b": 23.71875
      },
      "hidden": {
        "exact": false,
        "max_abs_diff": 0.875,
        "mean_abs_diff": 0.16014208644628525,
        "cosine": 0.9999979173498136
      },
      "embeddings": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_features": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_deepstack_exact": [
        true,
        true,
        true
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.25,
          "mean_abs_diff": 0.0007944933906868725
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.0009765625,
          "mean_abs_diff": 0.000023893171702849797
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.06640625,
          "mean_abs_diff": 0.001606376786708478
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.453125,
          "mean_abs_diff": 0.0019197421126957337
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.125,
          "mean_abs_diff": 0.0037045414756603705
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.890625,
          "mean_abs_diff": 0.0575931674570584
        }
      ],
      "chunk_outputs_exact": false
    },
    {
      "id": "total_provider_seg_square_1obj",
      "category": "provider_decomposition",
      "a": "seg_square_1obj_v3_cpu_single",
      "b": "seg_square_1obj_v3_cuda_single_ecpu",
      "logits": {
        "exact": false,
        "max_abs_diff": 0.0546875,
        "mean_abs_diff": 0.008954804266329863,
        "cosine": 0.9999979980524872,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.203125,
        "top1_value_b": 23.203125
      },
      "hidden": {
        "exact": false,
        "max_abs_diff": 1.203125,
        "mean_abs_diff": 0.26850661635398865,
        "cosine": 0.9999941611644121
      },
      "embeddings": {
        "exact": false,
        "max_abs_diff": 0.3046875,
        "mean_abs_diff": 0.001525517294478208,
        "cosine": 0.9999517078016157
      },
      "vision_features": {
        "exact": false,
        "max_abs_diff": 0.3046875,
        "mean_abs_diff": 0.0019492720984999323,
        "cosine": 0.9999516347189696
      },
      "vision_deepstack_exact": [
        false,
        false,
        false
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 2.75,
          "mean_abs_diff": 0.006785855039197486
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.019775390625,
          "mean_abs_diff": 0.00043779023974860576
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.80859375,
          "mean_abs_diff": 0.005687917050913118
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 1.36328125,
          "mean_abs_diff": 0.006548792473040521
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 1.125,
          "mean_abs_diff": 0.011139908883310653
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 6.42578125,
          "mean_abs_diff": 0.1658024413583284
        }
      ],
      "chunk_outputs_exact": false
    },
    {
      "id": "contract_cuda_seg_square_1obj",
      "category": "graph_contract",
      "a": "seg_square_1obj_v3_cuda_single_ecpu",
      "b": "seg_square_1obj_v4_cuda_single_ecpu",
      "logits": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.203125,
        "top1_value_b": 23.203125
      },
      "hidden": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "embeddings": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_features": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_deepstack_exact": [
        true,
        true,
        true
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        }
      ],
      "chunk_outputs_exact": true
    },
    {
      "id": "contract_cpu_seg_square_1obj",
      "category": "graph_contract",
      "a": "seg_square_1obj_v3_cpu_single",
      "b": "seg_square_1obj_v4_cpu_single",
      "logits": {
        "exact": false,
        "max_abs_diff": 0.0234375,
        "mean_abs_diff": 0.003532804915706369,
        "cosine": 0.9999996488676345,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.203125,
        "top1_value_b": 23.21875
      },
      "hidden": {
        "exact": false,
        "max_abs_diff": 0.5,
        "mean_abs_diff": 0.10562068223953247,
        "cosine": 0.9999990311880902
      },
      "embeddings": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_features": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_deepstack_exact": [
        true,
        true,
        true
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.125,
          "mean_abs_diff": 0.00017481299026099884
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.0703125,
          "mean_abs_diff": 0.0006783083638014352
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.5,
          "mean_abs_diff": 0.0008934087242738789
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.046875,
          "mean_abs_diff": 0.0016111627290070908
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.46875,
          "mean_abs_diff": 0.02445912203984335
        }
      ],
      "chunk_outputs_exact": false
    },
    {
      "id": "embed_v3_seg_square_1obj",
      "category": "embed_placement",
      "a": "seg_square_1obj_v3_cuda_single_ecpu",
      "b": "seg_square_1obj_v3_cuda_single_egpu",
      "logits": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.203125,
        "top1_value_b": 23.203125
      },
      "hidden": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "embeddings": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_features": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_deepstack_exact": [
        true,
        true,
        true
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        }
      ],
      "chunk_outputs_exact": true
    },
    {
      "id": "embed_v4_seg_square_1obj",
      "category": "embed_placement",
      "a": "seg_square_1obj_v4_cuda_single_ecpu",
      "b": "seg_square_1obj_v4_cuda_single_egpu",
      "logits": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.203125,
        "top1_value_b": 23.203125
      },
      "hidden": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "embeddings": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_features": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_deepstack_exact": [
        true,
        true,
        true
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        }
      ],
      "chunk_outputs_exact": true
    },
    {
      "id": "decoder_fixed_vision_seg_square_1obj",
      "category": "provider_decomposition",
      "a": "seg_square_1obj_v3_cpu_vision_cuda",
      "b": "seg_square_1obj_v3_cuda_single_ecpu",
      "logits": {
        "exact": false,
        "max_abs_diff": 0.05078125,
        "mean_abs_diff": 0.007880516624322636,
        "cosine": 0.9999984103793013,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.203125,
        "top1_value_b": 23.203125
      },
      "hidden": {
        "exact": false,
        "max_abs_diff": 1.875,
        "mean_abs_diff": 0.24537210166454315,
        "cosine": 0.9999951036235486
      },
      "embeddings": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_features": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_deepstack_exact": [
        true,
        true,
        true
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.25,
          "mean_abs_diff": 0.0007920679794472602
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.0009765625,
          "mean_abs_diff": 0.0000239170669532462
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.09375,
          "mean_abs_diff": 0.0016759753852966242
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.640625,
          "mean_abs_diff": 0.0020586876638370322
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.125,
          "mean_abs_diff": 0.0038841980339898523
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.96875,
          "mean_abs_diff": 0.06105604107142426
        }
      ],
      "chunk_outputs_exact": false
    },
    {
      "id": "total_provider_wide_2obj_640x320",
      "category": "provider_decomposition",
      "a": "wide_2obj_640x320_v3_cpu_single",
      "b": "wide_2obj_640x320_v3_cuda_single_ecpu",
      "logits": {
        "exact": false,
        "max_abs_diff": 0.03515625,
        "mean_abs_diff": 0.005770239641537115,
        "cosine": 0.9999992079033291,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.671875,
        "top1_value_b": 23.671875
      },
      "hidden": {
        "exact": false,
        "max_abs_diff": 0.75,
        "mean_abs_diff": 0.16388235986232758,
        "cosine": 0.9999977431260639
      },
      "embeddings": {
        "exact": false,
        "max_abs_diff": 1.3125,
        "mean_abs_diff": 0.0024754470075540086,
        "cosine": 0.9997000780401709
      },
      "vision_features": {
        "exact": false,
        "max_abs_diff": 1.3125,
        "mean_abs_diff": 0.0029086502338759603,
        "cosine": 0.9996998329505434
      },
      "vision_deepstack_exact": [
        false,
        false,
        false
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 9,
          "mean_abs_diff": 0.007302312400598238
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.0850067138671875,
          "mean_abs_diff": 0.00047853261707945073
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 1.615234375,
          "mean_abs_diff": 0.0057932900002305495
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 1.546875,
          "mean_abs_diff": 0.006429625985192809
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 1.80859375,
          "mean_abs_diff": 0.009765057139187813
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 12.4765625,
          "mean_abs_diff": 0.13959000441146657
        }
      ],
      "chunk_outputs_exact": false
    },
    {
      "id": "contract_cuda_wide_2obj_640x320",
      "category": "graph_contract",
      "a": "wide_2obj_640x320_v3_cuda_single_ecpu",
      "b": "wide_2obj_640x320_v4_cuda_single_ecpu",
      "logits": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.671875,
        "top1_value_b": 23.671875
      },
      "hidden": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "embeddings": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_features": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_deepstack_exact": [
        true,
        true,
        true
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        }
      ],
      "chunk_outputs_exact": true
    },
    {
      "id": "contract_cpu_wide_2obj_640x320",
      "category": "graph_contract",
      "a": "wide_2obj_640x320_v3_cpu_single",
      "b": "wide_2obj_640x320_v4_cpu_single",
      "logits": {
        "exact": false,
        "max_abs_diff": 0.015625,
        "mean_abs_diff": 0.002348681770602789,
        "cosine": 0.9999998346900009,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.671875,
        "top1_value_b": 23.671875
      },
      "hidden": {
        "exact": false,
        "max_abs_diff": 0.375,
        "mean_abs_diff": 0.06753458082675934,
        "cosine": 0.9999995804634636
      },
      "embeddings": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_features": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_deepstack_exact": [
        true,
        true,
        true
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.25,
          "mean_abs_diff": 0.00018061754947647134
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.01953125,
          "mean_abs_diff": 0.000587837364613772
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.03125,
          "mean_abs_diff": 0.000554539542645216
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.046875,
          "mean_abs_diff": 0.0014218314310555603
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.375,
          "mean_abs_diff": 0.020774391377741036
        }
      ],
      "chunk_outputs_exact": false
    },
    {
      "id": "embed_v3_wide_2obj_640x320",
      "category": "embed_placement",
      "a": "wide_2obj_640x320_v3_cuda_single_ecpu",
      "b": "wide_2obj_640x320_v3_cuda_single_egpu",
      "logits": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.671875,
        "top1_value_b": 23.671875
      },
      "hidden": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "embeddings": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_features": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_deepstack_exact": [
        true,
        true,
        true
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        }
      ],
      "chunk_outputs_exact": true
    },
    {
      "id": "embed_v4_wide_2obj_640x320",
      "category": "embed_placement",
      "a": "wide_2obj_640x320_v4_cuda_single_ecpu",
      "b": "wide_2obj_640x320_v4_cuda_single_egpu",
      "logits": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.671875,
        "top1_value_b": 23.671875
      },
      "hidden": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "embeddings": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_features": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_deepstack_exact": [
        true,
        true,
        true
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        }
      ],
      "chunk_outputs_exact": true
    },
    {
      "id": "decoder_fixed_vision_wide_2obj_640x320",
      "category": "provider_decomposition",
      "a": "wide_2obj_640x320_v3_cpu_vision_cuda",
      "b": "wide_2obj_640x320_v3_cuda_single_ecpu",
      "logits": {
        "exact": false,
        "max_abs_diff": 0.03515625,
        "mean_abs_diff": 0.0053364349037744565,
        "cosine": 0.9999993018440725,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.671875,
        "top1_value_b": 23.671875
      },
      "hidden": {
        "exact": false,
        "max_abs_diff": 0.75,
        "mean_abs_diff": 0.1528140902519226,
        "cosine": 0.9999980197283088
      },
      "embeddings": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_features": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_deepstack_exact": [
        true,
        true,
        true
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.25,
          "mean_abs_diff": 0.0009029752720999433
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.0009765625,
          "mean_abs_diff": 0.00002792097325932155
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.041015625,
          "mean_abs_diff": 0.0015532117574772937
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.125,
          "mean_abs_diff": 0.0017230059347174904
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.15625,
          "mean_abs_diff": 0.0035260941880319186
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.96875,
          "mean_abs_diff": 0.0540803963229298
        }
      ],
      "chunk_outputs_exact": false
    },
    {
      "id": "total_provider_tall_1obj_320x640",
      "category": "provider_decomposition",
      "a": "tall_1obj_320x640_v3_cpu_single",
      "b": "tall_1obj_320x640_v3_cuda_single_ecpu",
      "logits": {
        "exact": false,
        "max_abs_diff": 0.03125,
        "mean_abs_diff": 0.005091995662939558,
        "cosine": 0.9999993681795856,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.921875,
        "top1_value_b": 23.921875
      },
      "hidden": {
        "exact": false,
        "max_abs_diff": 0.84375,
        "mean_abs_diff": 0.15141701698303223,
        "cosine": 0.9999981580304571
      },
      "embeddings": {
        "exact": false,
        "max_abs_diff": 0.34765625,
        "mean_abs_diff": 0.0022372591765003,
        "cosine": 0.9999130468355629
      },
      "vision_features": {
        "exact": false,
        "max_abs_diff": 0.34765625,
        "mean_abs_diff": 0.0026287795323878525,
        "cosine": 0.9999129811598525
      },
      "vision_deepstack_exact": [
        false,
        false,
        false
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 4.25,
          "mean_abs_diff": 0.008149007153003774
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.01690673828125,
          "mean_abs_diff": 0.0005229302352551926
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 1.769775390625,
          "mean_abs_diff": 0.008111168354244387
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 1.5,
          "mean_abs_diff": 0.008288017277695
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 1.560546875,
          "mean_abs_diff": 0.012945813224452766
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 15.25,
          "mean_abs_diff": 0.18945903645115011
        }
      ],
      "chunk_outputs_exact": false
    },
    {
      "id": "contract_cuda_tall_1obj_320x640",
      "category": "graph_contract",
      "a": "tall_1obj_320x640_v3_cuda_single_ecpu",
      "b": "tall_1obj_320x640_v4_cuda_single_ecpu",
      "logits": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.921875,
        "top1_value_b": 23.921875
      },
      "hidden": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "embeddings": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_features": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_deepstack_exact": [
        true,
        true,
        true
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        }
      ],
      "chunk_outputs_exact": true
    },
    {
      "id": "contract_cpu_tall_1obj_320x640",
      "category": "graph_contract",
      "a": "tall_1obj_320x640_v3_cpu_single",
      "b": "tall_1obj_320x640_v4_cpu_single",
      "logits": {
        "exact": false,
        "max_abs_diff": 0.015625,
        "mean_abs_diff": 0.0020950964554648514,
        "cosine": 0.9999998563757498,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.921875,
        "top1_value_b": 23.921875
      },
      "hidden": {
        "exact": false,
        "max_abs_diff": 0.3125,
        "mean_abs_diff": 0.06299414485692978,
        "cosine": 0.9999996404824915
      },
      "embeddings": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_features": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_deepstack_exact": [
        true,
        true,
        true
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.25,
          "mean_abs_diff": 0.00017639280029354578
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.0234375,
          "mean_abs_diff": 0.0006077303268768369
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.0390625,
          "mean_abs_diff": 0.0005946467526534453
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.046875,
          "mean_abs_diff": 0.0014576016528967848
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.28125,
          "mean_abs_diff": 0.021686361752143328
        }
      ],
      "chunk_outputs_exact": false
    },
    {
      "id": "embed_v3_tall_1obj_320x640",
      "category": "embed_placement",
      "a": "tall_1obj_320x640_v3_cuda_single_ecpu",
      "b": "tall_1obj_320x640_v3_cuda_single_egpu",
      "logits": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.921875,
        "top1_value_b": 23.921875
      },
      "hidden": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "embeddings": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_features": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_deepstack_exact": [
        true,
        true,
        true
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        }
      ],
      "chunk_outputs_exact": true
    },
    {
      "id": "embed_v4_tall_1obj_320x640",
      "category": "embed_placement",
      "a": "tall_1obj_320x640_v4_cuda_single_ecpu",
      "b": "tall_1obj_320x640_v4_cuda_single_egpu",
      "logits": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.921875,
        "top1_value_b": 23.921875
      },
      "hidden": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "embeddings": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_features": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_deepstack_exact": [
        true,
        true,
        true
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        }
      ],
      "chunk_outputs_exact": true
    },
    {
      "id": "decoder_fixed_vision_tall_1obj_320x640",
      "category": "provider_decomposition",
      "a": "tall_1obj_320x640_v3_cpu_vision_cuda",
      "b": "tall_1obj_320x640_v3_cuda_single_ecpu",
      "logits": {
        "exact": false,
        "max_abs_diff": 0.02734375,
        "mean_abs_diff": 0.005036234001479975,
        "cosine": 0.9999993992810554,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.921875,
        "top1_value_b": 23.921875
      },
      "hidden": {
        "exact": false,
        "max_abs_diff": 0.875,
        "mean_abs_diff": 0.146381676197052,
        "cosine": 0.9999982931220841
      },
      "embeddings": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_features": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_deepstack_exact": [
        true,
        true,
        true
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.5,
          "mean_abs_diff": 0.0008943193398931243
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.0009765625,
          "mean_abs_diff": 0.00002799243963462241
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.115234375,
          "mean_abs_diff": 0.0017479272804500417
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.8125,
          "mean_abs_diff": 0.0021680832047887306
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.09375,
          "mean_abs_diff": 0.0036989042097009084
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.921875,
          "mean_abs_diff": 0.05771823652593934
        }
      ],
      "chunk_outputs_exact": false
    },
    {
      "id": "total_provider_extreme_wide_1024x96",
      "category": "provider_decomposition",
      "a": "extreme_wide_1024x96_v3_cpu_single",
      "b": "extreme_wide_1024x96_v3_cuda_single_ecpu",
      "logits": {
        "exact": false,
        "max_abs_diff": 0.03515625,
        "mean_abs_diff": 0.005880197074546344,
        "cosine": 0.9999991799100388,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.375,
        "top1_value_b": 23.390625
      },
      "hidden": {
        "exact": false,
        "max_abs_diff": 1.5625,
        "mean_abs_diff": 0.17967182397842407,
        "cosine": 0.9999973354212858
      },
      "embeddings": {
        "exact": false,
        "max_abs_diff": 0.36328125,
        "mean_abs_diff": 0.0028270675217775443,
        "cosine": 0.9996708005159183
      },
      "vision_features": {
        "exact": false,
        "max_abs_diff": 0.36328125,
        "mean_abs_diff": 0.0038577692224256075,
        "cosine": 0.9996700349175397
      },
      "vision_deepstack_exact": [
        false,
        false,
        false
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 4.25,
          "mean_abs_diff": 0.010122760943268631
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.04193115234375,
          "mean_abs_diff": 0.0007077632782952363
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 1.939453125,
          "mean_abs_diff": 0.009854678608448679
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 6.578125,
          "mean_abs_diff": 0.013033843990273148
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 1.59375,
          "mean_abs_diff": 0.01631737509404686
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 13.0625,
          "mean_abs_diff": 0.2472294428437337
        }
      ],
      "chunk_outputs_exact": false
    },
    {
      "id": "contract_cuda_extreme_wide_1024x96",
      "category": "graph_contract",
      "a": "extreme_wide_1024x96_v3_cuda_single_ecpu",
      "b": "extreme_wide_1024x96_v4_cuda_single_ecpu",
      "logits": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.390625,
        "top1_value_b": 23.390625
      },
      "hidden": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "embeddings": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_features": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_deepstack_exact": [
        true,
        true,
        true
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        }
      ],
      "chunk_outputs_exact": true
    },
    {
      "id": "contract_cpu_extreme_wide_1024x96",
      "category": "graph_contract",
      "a": "extreme_wide_1024x96_v3_cpu_single",
      "b": "extreme_wide_1024x96_v4_cpu_single",
      "logits": {
        "exact": false,
        "max_abs_diff": 0.015625,
        "mean_abs_diff": 0.0022247699181821793,
        "cosine": 0.9999998444929566,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.375,
        "top1_value_b": 23.390625
      },
      "hidden": {
        "exact": false,
        "max_abs_diff": 0.3125,
        "mean_abs_diff": 0.06955870985984802,
        "cosine": 0.9999995800414537
      },
      "embeddings": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_features": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_deepstack_exact": [
        true,
        true,
        true
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.125,
          "mean_abs_diff": 0.00018226757347015025
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.015625,
          "mean_abs_diff": 0.0006541254968410855
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.03125,
          "mean_abs_diff": 0.0006346576509442721
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.04833984375,
          "mean_abs_diff": 0.0015754687590062448
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.40625,
          "mean_abs_diff": 0.02476529829836813
        }
      ],
      "chunk_outputs_exact": false
    },
    {
      "id": "embed_v3_extreme_wide_1024x96",
      "category": "embed_placement",
      "a": "extreme_wide_1024x96_v3_cuda_single_ecpu",
      "b": "extreme_wide_1024x96_v3_cuda_single_egpu",
      "logits": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.390625,
        "top1_value_b": 23.390625
      },
      "hidden": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "embeddings": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_features": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_deepstack_exact": [
        true,
        true,
        true
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        }
      ],
      "chunk_outputs_exact": true
    },
    {
      "id": "embed_v4_extreme_wide_1024x96",
      "category": "embed_placement",
      "a": "extreme_wide_1024x96_v4_cuda_single_ecpu",
      "b": "extreme_wide_1024x96_v4_cuda_single_egpu",
      "logits": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.390625,
        "top1_value_b": 23.390625
      },
      "hidden": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "embeddings": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_features": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_deepstack_exact": [
        true,
        true,
        true
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        }
      ],
      "chunk_outputs_exact": true
    },
    {
      "id": "decoder_fixed_vision_extreme_wide_1024x96",
      "category": "provider_decomposition",
      "a": "extreme_wide_1024x96_v3_cpu_vision_cuda",
      "b": "extreme_wide_1024x96_v3_cuda_single_ecpu",
      "logits": {
        "exact": false,
        "max_abs_diff": 0.03515625,
        "mean_abs_diff": 0.005509118894288326,
        "cosine": 0.9999992539376625,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.390625,
        "top1_value_b": 23.390625
      },
      "hidden": {
        "exact": false,
        "max_abs_diff": 1.3125,
        "mean_abs_diff": 0.16990023851394653,
        "cosine": 0.9999976559428816
      },
      "embeddings": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_features": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_deepstack_exact": [
        true,
        true,
        true
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.25,
          "mean_abs_diff": 0.0006160911386797048
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.0009765625,
          "mean_abs_diff": 0.000020241980682631942
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.03515625,
          "mean_abs_diff": 0.00166487954343662
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.078125,
          "mean_abs_diff": 0.001826429233943176
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.09423828125,
          "mean_abs_diff": 0.0038767867167977944
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.9375,
          "mean_abs_diff": 0.061909082016857866
        }
      ],
      "chunk_outputs_exact": false
    },
    {
      "id": "total_provider_ocr_chinese_512x256",
      "category": "provider_decomposition",
      "a": "ocr_chinese_512x256_v3_cpu_single",
      "b": "ocr_chinese_512x256_v3_cuda_single_ecpu",
      "logits": {
        "exact": false,
        "max_abs_diff": 0.09375,
        "mean_abs_diff": 0.015365172357717859,
        "cosine": 0.999996440354786,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 22.140625,
        "top1_value_b": 22.140625
      },
      "hidden": {
        "exact": false,
        "max_abs_diff": 5.25,
        "mean_abs_diff": 0.3800380825996399,
        "cosine": 0.9999866404566745
      },
      "embeddings": {
        "exact": false,
        "max_abs_diff": 0.265625,
        "mean_abs_diff": 0.0027645833517430693,
        "cosine": 0.9998470378840943
      },
      "vision_features": {
        "exact": false,
        "max_abs_diff": 0.265625,
        "mean_abs_diff": 0.0033909342673723586,
        "cosine": 0.9998468822374632
      },
      "vision_deepstack_exact": [
        false,
        false,
        false
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 5.0625,
          "mean_abs_diff": 0.010083059845551563
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.0357666015625,
          "mean_abs_diff": 0.0006677473600135203
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 7.60791015625,
          "mean_abs_diff": 0.010021119309547744
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 12.33203125,
          "mean_abs_diff": 0.015196581712218037
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 2.546875,
          "mean_abs_diff": 0.01710584763864613
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 14.882080078125,
          "mean_abs_diff": 0.2761554958945389
        }
      ],
      "chunk_outputs_exact": false
    },
    {
      "id": "contract_cuda_ocr_chinese_512x256",
      "category": "graph_contract",
      "a": "ocr_chinese_512x256_v3_cuda_single_ecpu",
      "b": "ocr_chinese_512x256_v4_cuda_single_ecpu",
      "logits": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 22.140625,
        "top1_value_b": 22.140625
      },
      "hidden": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "embeddings": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_features": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_deepstack_exact": [
        true,
        true,
        true
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        }
      ],
      "chunk_outputs_exact": true
    },
    {
      "id": "contract_cpu_ocr_chinese_512x256",
      "category": "graph_contract",
      "a": "ocr_chinese_512x256_v3_cpu_single",
      "b": "ocr_chinese_512x256_v4_cpu_single",
      "logits": {
        "exact": false,
        "max_abs_diff": 0.02734375,
        "mean_abs_diff": 0.004269952863993556,
        "cosine": 0.9999995895499686,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 22.140625,
        "top1_value_b": 22.140625
      },
      "hidden": {
        "exact": false,
        "max_abs_diff": 0.5625,
        "mean_abs_diff": 0.12562590837478638,
        "cosine": 0.9999986481626616
      },
      "embeddings": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_features": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_deepstack_exact": [
        true,
        true,
        true
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.03125,
          "mean_abs_diff": 0.00017445336302125434
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.0234375,
          "mean_abs_diff": 0.0005843710498350441
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.03125,
          "mean_abs_diff": 0.0005893153372030872
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.0703125,
          "mean_abs_diff": 0.0017418410346522976
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.625,
          "mean_abs_diff": 0.026933585998014944
        }
      ],
      "chunk_outputs_exact": false
    },
    {
      "id": "embed_v3_ocr_chinese_512x256",
      "category": "embed_placement",
      "a": "ocr_chinese_512x256_v3_cuda_single_ecpu",
      "b": "ocr_chinese_512x256_v3_cuda_single_egpu",
      "logits": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 22.140625,
        "top1_value_b": 22.140625
      },
      "hidden": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "embeddings": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_features": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_deepstack_exact": [
        true,
        true,
        true
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        }
      ],
      "chunk_outputs_exact": true
    },
    {
      "id": "embed_v4_ocr_chinese_512x256",
      "category": "embed_placement",
      "a": "ocr_chinese_512x256_v4_cuda_single_ecpu",
      "b": "ocr_chinese_512x256_v4_cuda_single_egpu",
      "logits": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 22.140625,
        "top1_value_b": 22.140625
      },
      "hidden": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "embeddings": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_features": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_deepstack_exact": [
        true,
        true,
        true
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        }
      ],
      "chunk_outputs_exact": true
    },
    {
      "id": "decoder_fixed_vision_ocr_chinese_512x256",
      "category": "provider_decomposition",
      "a": "ocr_chinese_512x256_v3_cpu_vision_cuda",
      "b": "ocr_chinese_512x256_v3_cuda_single_ecpu",
      "logits": {
        "exact": false,
        "max_abs_diff": 0.0546875,
        "mean_abs_diff": 0.00870804460785106,
        "cosine": 0.9999984668080764,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 22.140625,
        "top1_value_b": 22.140625
      },
      "hidden": {
        "exact": false,
        "max_abs_diff": 1.3125,
        "mean_abs_diff": 0.2491457462310791,
        "cosine": 0.9999946886201774
      },
      "embeddings": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_features": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_deepstack_exact": [
        true,
        true,
        true
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.25,
          "mean_abs_diff": 0.0008270436090381614
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.0009765625,
          "mean_abs_diff": 0.000024243394004857276
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.04296875,
          "mean_abs_diff": 0.001543329441756793
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.125,
          "mean_abs_diff": 0.0018013155801150545
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.15625,
          "mean_abs_diff": 0.004242785460727918
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 2,
          "mean_abs_diff": 0.06846843049624211
        }
      ],
      "chunk_outputs_exact": false
    },
    {
      "id": "total_provider_blank_empty_320x192",
      "category": "provider_decomposition",
      "a": "blank_empty_320x192_v3_cpu_single",
      "b": "blank_empty_320x192_v3_cuda_single_ecpu",
      "logits": {
        "exact": false,
        "max_abs_diff": 0.037109375,
        "mean_abs_diff": 0.005926496520509637,
        "cosine": 0.9999991624942017,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.40625,
        "top1_value_b": 23.40625
      },
      "hidden": {
        "exact": false,
        "max_abs_diff": 1.703125,
        "mean_abs_diff": 0.18097293376922607,
        "cosine": 0.9999972844575082
      },
      "embeddings": {
        "exact": false,
        "max_abs_diff": 0.10546875,
        "mean_abs_diff": 0.0014998500875663013,
        "cosine": 0.9999227554139862
      },
      "vision_features": {
        "exact": false,
        "max_abs_diff": 0.10546875,
        "mean_abs_diff": 0.0023747626386466437,
        "cosine": 0.9999224279899644
      },
      "vision_deepstack_exact": [
        false,
        false,
        false
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 3.625,
          "mean_abs_diff": 0.0073363176877855475
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.016510009765625,
          "mean_abs_diff": 0.0004803750639487254
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.203125,
          "mean_abs_diff": 0.00507766685301536
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.1318359375,
          "mean_abs_diff": 0.005158382938488534
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.5550537109375,
          "mean_abs_diff": 0.010109487231085568
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 5.5859375,
          "mean_abs_diff": 0.1574302053679467
        }
      ],
      "chunk_outputs_exact": false
    },
    {
      "id": "contract_cuda_blank_empty_320x192",
      "category": "graph_contract",
      "a": "blank_empty_320x192_v3_cuda_single_ecpu",
      "b": "blank_empty_320x192_v4_cuda_single_ecpu",
      "logits": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.40625,
        "top1_value_b": 23.40625
      },
      "hidden": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "embeddings": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_features": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_deepstack_exact": [
        true,
        true,
        true
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        }
      ],
      "chunk_outputs_exact": true
    },
    {
      "id": "contract_cpu_blank_empty_320x192",
      "category": "graph_contract",
      "a": "blank_empty_320x192_v3_cpu_single",
      "b": "blank_empty_320x192_v4_cpu_single",
      "logits": {
        "exact": false,
        "max_abs_diff": 0.015625,
        "mean_abs_diff": 0.0018684226842897239,
        "cosine": 0.9999998778260868,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.40625,
        "top1_value_b": 23.40625
      },
      "hidden": {
        "exact": false,
        "max_abs_diff": 0.375,
        "mean_abs_diff": 0.05849868059158325,
        "cosine": 0.9999996792514612
      },
      "embeddings": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_features": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_deepstack_exact": [
        true,
        true,
        true
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.0625,
          "mean_abs_diff": 0.00017289534198904508
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.015625,
          "mean_abs_diff": 0.0006760940936050917
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.03125,
          "mean_abs_diff": 0.0006606959057726751
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.033203125,
          "mean_abs_diff": 0.0015100438950436288
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.4375,
          "mean_abs_diff": 0.023400982930079885
        }
      ],
      "chunk_outputs_exact": false
    },
    {
      "id": "embed_v3_blank_empty_320x192",
      "category": "embed_placement",
      "a": "blank_empty_320x192_v3_cuda_single_ecpu",
      "b": "blank_empty_320x192_v3_cuda_single_egpu",
      "logits": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.40625,
        "top1_value_b": 23.40625
      },
      "hidden": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "embeddings": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_features": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_deepstack_exact": [
        true,
        true,
        true
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        }
      ],
      "chunk_outputs_exact": true
    },
    {
      "id": "embed_v4_blank_empty_320x192",
      "category": "embed_placement",
      "a": "blank_empty_320x192_v4_cuda_single_ecpu",
      "b": "blank_empty_320x192_v4_cuda_single_egpu",
      "logits": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.40625,
        "top1_value_b": 23.40625
      },
      "hidden": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "embeddings": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_features": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_deepstack_exact": [
        true,
        true,
        true
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        }
      ],
      "chunk_outputs_exact": true
    },
    {
      "id": "decoder_fixed_vision_blank_empty_320x192",
      "category": "provider_decomposition",
      "a": "blank_empty_320x192_v3_cpu_vision_cuda",
      "b": "blank_empty_320x192_v3_cuda_single_ecpu",
      "logits": {
        "exact": false,
        "max_abs_diff": 0.0390625,
        "mean_abs_diff": 0.005795051658344044,
        "cosine": 0.9999991891795308,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.40625,
        "top1_value_b": 23.40625
      },
      "hidden": {
        "exact": false,
        "max_abs_diff": 1.515625,
        "mean_abs_diff": 0.1795019805431366,
        "cosine": 0.9999973534526669
      },
      "embeddings": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_features": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_deepstack_exact": [
        true,
        true,
        true
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.25,
          "mean_abs_diff": 0.0005801446484646907
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.0009765625,
          "mean_abs_diff": 0.00002038870742054362
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.03125,
          "mean_abs_diff": 0.001697329807364823
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.09375,
          "mean_abs_diff": 0.0018766019370799
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.09375,
          "mean_abs_diff": 0.0037563527505354664
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 1.0625,
          "mean_abs_diff": 0.060422200455918514
        }
      ],
      "chunk_outputs_exact": false
    },
    {
      "id": "total_provider_multi_5obj_480x480",
      "category": "provider_decomposition",
      "a": "multi_5obj_480x480_v3_cpu_single",
      "b": "multi_5obj_480x480_v3_cuda_single_ecpu",
      "logits": {
        "exact": false,
        "max_abs_diff": 0.03515625,
        "mean_abs_diff": 0.006411948984741134,
        "cosine": 0.9999992280865663,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.71875,
        "top1_value_b": 23.71875
      },
      "hidden": {
        "exact": false,
        "max_abs_diff": 0.6796875,
        "mean_abs_diff": 0.1594897210597992,
        "cosine": 0.999997923060821
      },
      "embeddings": {
        "exact": false,
        "max_abs_diff": 0.296875,
        "mean_abs_diff": 0.001860252664930438,
        "cosine": 0.999912066679506
      },
      "vision_features": {
        "exact": false,
        "max_abs_diff": 0.296875,
        "mean_abs_diff": 0.002149625301697395,
        "cosine": 0.9999120074653164
      },
      "vision_deepstack_exact": [
        false,
        false,
        false
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 4.125,
          "mean_abs_diff": 0.006065875028770489
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.0261993408203125,
          "mean_abs_diff": 0.00037918795983736905
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.9169921875,
          "mean_abs_diff": 0.004529040680007221
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.8203125,
          "mean_abs_diff": 0.005130407705571717
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.96875,
          "mean_abs_diff": 0.00777634666458023
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 5.78125,
          "mean_abs_diff": 0.1167105290548464
        }
      ],
      "chunk_outputs_exact": false
    },
    {
      "id": "contract_cuda_multi_5obj_480x480",
      "category": "graph_contract",
      "a": "multi_5obj_480x480_v3_cuda_single_ecpu",
      "b": "multi_5obj_480x480_v4_cuda_single_ecpu",
      "logits": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.71875,
        "top1_value_b": 23.71875
      },
      "hidden": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "embeddings": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_features": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_deepstack_exact": [
        true,
        true,
        true
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        }
      ],
      "chunk_outputs_exact": true
    },
    {
      "id": "contract_cpu_multi_5obj_480x480",
      "category": "graph_contract",
      "a": "multi_5obj_480x480_v3_cpu_single",
      "b": "multi_5obj_480x480_v4_cpu_single",
      "logits": {
        "exact": false,
        "max_abs_diff": 0.015625,
        "mean_abs_diff": 0.0027202134411747868,
        "cosine": 0.9999998243576658,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.71875,
        "top1_value_b": 23.71875
      },
      "hidden": {
        "exact": false,
        "max_abs_diff": 0.3125,
        "mean_abs_diff": 0.06779639422893524,
        "cosine": 0.9999995848957466
      },
      "embeddings": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_features": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_deepstack_exact": [
        true,
        true,
        true
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.25,
          "mean_abs_diff": 0.00018072654851354085
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.0196533203125,
          "mean_abs_diff": 0.0005724453508334521
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.03125,
          "mean_abs_diff": 0.0005618767544197348
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.0625,
          "mean_abs_diff": 0.0014824975561798335
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.34375,
          "mean_abs_diff": 0.021894803599347003
        }
      ],
      "chunk_outputs_exact": false
    },
    {
      "id": "embed_v3_multi_5obj_480x480",
      "category": "embed_placement",
      "a": "multi_5obj_480x480_v3_cuda_single_ecpu",
      "b": "multi_5obj_480x480_v3_cuda_single_egpu",
      "logits": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.71875,
        "top1_value_b": 23.71875
      },
      "hidden": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "embeddings": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_features": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_deepstack_exact": [
        true,
        true,
        true
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        }
      ],
      "chunk_outputs_exact": true
    },
    {
      "id": "embed_v4_multi_5obj_480x480",
      "category": "embed_placement",
      "a": "multi_5obj_480x480_v4_cuda_single_ecpu",
      "b": "multi_5obj_480x480_v4_cuda_single_egpu",
      "logits": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.71875,
        "top1_value_b": 23.71875
      },
      "hidden": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "embeddings": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_features": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_deepstack_exact": [
        true,
        true,
        true
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        }
      ],
      "chunk_outputs_exact": true
    },
    {
      "id": "decoder_fixed_vision_multi_5obj_480x480",
      "category": "provider_decomposition",
      "a": "multi_5obj_480x480_v3_cpu_vision_cuda",
      "b": "multi_5obj_480x480_v3_cuda_single_ecpu",
      "logits": {
        "exact": false,
        "max_abs_diff": 0.03515625,
        "mean_abs_diff": 0.005921838034938886,
        "cosine": 0.99999927181022,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.71875,
        "top1_value_b": 23.71875
      },
      "hidden": {
        "exact": false,
        "max_abs_diff": 0.6875,
        "mean_abs_diff": 0.15690770745277405,
        "cosine": 0.9999980246943938
      },
      "embeddings": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_features": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_deepstack_exact": [
        true,
        true,
        true
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.25,
          "mean_abs_diff": 0.0006357689256009717
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.0009765625,
          "mean_abs_diff": 0.0000201540840162824
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.119140625,
          "mean_abs_diff": 0.0015319413030878283
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.109375,
          "mean_abs_diff": 0.0017597671414618023
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.125,
          "mean_abs_diff": 0.0036236293853457585
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.8046875,
          "mean_abs_diff": 0.0561889878942076
        }
      ],
      "chunk_outputs_exact": false
    },
    {
      "id": "total_provider_no_match_unicorn_384x384",
      "category": "provider_decomposition",
      "a": "no_match_unicorn_384x384_v3_cpu_single",
      "b": "no_match_unicorn_384x384_v3_cuda_single_ecpu",
      "logits": {
        "exact": false,
        "max_abs_diff": 0.0390625,
        "mean_abs_diff": 0.005908639279684847,
        "cosine": 0.9999992259190195,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.78125,
        "top1_value_b": 23.78125
      },
      "hidden": {
        "exact": false,
        "max_abs_diff": 0.828125,
        "mean_abs_diff": 0.16820445656776428,
        "cosine": 0.9999976923787106
      },
      "embeddings": {
        "exact": false,
        "max_abs_diff": 0.3125,
        "mean_abs_diff": 0.0016763701937174465,
        "cosine": 0.9999245186689617
      },
      "vision_features": {
        "exact": false,
        "max_abs_diff": 0.3125,
        "mean_abs_diff": 0.0020721798227896215,
        "cosine": 0.9999244339720328
      },
      "vision_deepstack_exact": [
        false,
        false,
        false
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 2.75,
          "mean_abs_diff": 0.0062377963638916775
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.01804351806640625,
          "mean_abs_diff": 0.00039695077209492746
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 3.7802734375,
          "mean_abs_diff": 0.009477842389213528
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 19.75,
          "mean_abs_diff": 0.021927684868929195
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 2.03125,
          "mean_abs_diff": 0.013205285998665613
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 9.6640625,
          "mean_abs_diff": 0.17511695927058693
        }
      ],
      "chunk_outputs_exact": false
    },
    {
      "id": "contract_cuda_no_match_unicorn_384x384",
      "category": "graph_contract",
      "a": "no_match_unicorn_384x384_v3_cuda_single_ecpu",
      "b": "no_match_unicorn_384x384_v4_cuda_single_ecpu",
      "logits": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.78125,
        "top1_value_b": 23.78125
      },
      "hidden": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "embeddings": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_features": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_deepstack_exact": [
        true,
        true,
        true
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        }
      ],
      "chunk_outputs_exact": true
    },
    {
      "id": "contract_cpu_no_match_unicorn_384x384",
      "category": "graph_contract",
      "a": "no_match_unicorn_384x384_v3_cpu_single",
      "b": "no_match_unicorn_384x384_v4_cpu_single",
      "logits": {
        "exact": false,
        "max_abs_diff": 0.015625,
        "mean_abs_diff": 0.001828542310341447,
        "cosine": 0.9999998831763789,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.78125,
        "top1_value_b": 23.78125
      },
      "hidden": {
        "exact": false,
        "max_abs_diff": 0.25,
        "mean_abs_diff": 0.05434095859527588,
        "cosine": 0.9999997142235708
      },
      "embeddings": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_features": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_deepstack_exact": [
        true,
        true,
        true
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.25,
          "mean_abs_diff": 0.00017595829296951297
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.11328125,
          "mean_abs_diff": 0.0006287878789949451
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.1015625,
          "mean_abs_diff": 0.000672898048945713
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.043487548828125,
          "mean_abs_diff": 0.001394213003621782
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.28125,
          "mean_abs_diff": 0.019951132706921088
        }
      ],
      "chunk_outputs_exact": false
    },
    {
      "id": "embed_v3_no_match_unicorn_384x384",
      "category": "embed_placement",
      "a": "no_match_unicorn_384x384_v3_cuda_single_ecpu",
      "b": "no_match_unicorn_384x384_v3_cuda_single_egpu",
      "logits": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.78125,
        "top1_value_b": 23.78125
      },
      "hidden": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "embeddings": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_features": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_deepstack_exact": [
        true,
        true,
        true
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        }
      ],
      "chunk_outputs_exact": true
    },
    {
      "id": "embed_v4_no_match_unicorn_384x384",
      "category": "embed_placement",
      "a": "no_match_unicorn_384x384_v4_cuda_single_ecpu",
      "b": "no_match_unicorn_384x384_v4_cuda_single_egpu",
      "logits": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.78125,
        "top1_value_b": 23.78125
      },
      "hidden": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "embeddings": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_features": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_deepstack_exact": [
        true,
        true,
        true
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": true,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        }
      ],
      "chunk_outputs_exact": true
    },
    {
      "id": "decoder_fixed_vision_no_match_unicorn_384x384",
      "category": "provider_decomposition",
      "a": "no_match_unicorn_384x384_v3_cpu_vision_cuda",
      "b": "no_match_unicorn_384x384_v3_cuda_single_ecpu",
      "logits": {
        "exact": false,
        "max_abs_diff": 0.03125,
        "mean_abs_diff": 0.0043671747004451755,
        "cosine": 0.9999995039984911,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.78125,
        "top1_value_b": 23.78125
      },
      "hidden": {
        "exact": false,
        "max_abs_diff": 0.671875,
        "mean_abs_diff": 0.13550353050231934,
        "cosine": 0.9999985167413036
      },
      "embeddings": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_features": {
        "exact": true,
        "max_abs_diff": 0,
        "mean_abs_diff": 0,
        "cosine": 1
      },
      "vision_deepstack_exact": [
        true,
        true,
        true
      ],
      "kv": [
        {
          "name": "present_key_values.0.key",
          "layer": 0,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.5,
          "mean_abs_diff": 0.000813418233458455
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.0009765625,
          "mean_abs_diff": 0.00002390154594231104
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.1953125,
          "mean_abs_diff": 0.0016538941087541328
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 1.375,
          "mean_abs_diff": 0.0022747520866850915
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.09375,
          "mean_abs_diff": 0.0035280788067487603
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 1.234375,
          "mean_abs_diff": 0.053227006727201716
        }
      ],
      "chunk_outputs_exact": false
    }
  ],
  "analysis": {
    "case_rows": [
      {
        "case_id": "square_1to1_1obj",
        "prompt_tokens": 179,
        "image_tokens": 144,
        "visual_tokens": 144,
        "expected_top1_id": 152670,
        "top1_all_match": true,
        "total_provider_logits_max_abs_diff": 0.03515625,
        "total_provider_logits_cosine": 0.9999991724340582,
        "total_provider_vision_max_abs_diff": 0.3046875,
        "total_provider_embeddings_exact": false,
        "total_provider_logits_exact": false,
        "contract_cuda_logits_exact": true,
        "contract_cpu_logits_exact": false,
        "contract_cpu_logits_max_abs_diff": 0.015625,
        "contract_cpu_logits_cosine": 0.999999875230536,
        "contract_cpu_top1_equal": true,
        "embed_v3_exact": true,
        "embed_v4_exact": true,
        "decoder_fixed_vision_logits_exact": false,
        "decoder_fixed_vision_logits_max_abs_diff": 0.03125,
        "decoder_fixed_vision_logits_cosine": 0.999999311711574,
        "decoder_fixed_vision_top1_equal": true,
        "decoder_fixed_vision_embeddings_exact": true,
        "decoder_fixed_vision_vision_exact": true,
        "decoder_fixed_vision_kv_exact": false,
        "v3_cpu_top1_id": 152670,
        "v3_cuda_top1_id": 152670,
        "v4_cpu_top1_id": 152670,
        "v4_cuda_top1_id": 152670
      },
      {
        "case_id": "seg_square_1obj",
        "prompt_tokens": 184,
        "image_tokens": 144,
        "visual_tokens": 144,
        "expected_top1_id": 152670,
        "top1_all_match": true,
        "total_provider_logits_max_abs_diff": 0.0546875,
        "total_provider_logits_cosine": 0.9999979980524872,
        "total_provider_vision_max_abs_diff": 0.3046875,
        "total_provider_embeddings_exact": false,
        "total_provider_logits_exact": false,
        "contract_cuda_logits_exact": true,
        "contract_cpu_logits_exact": false,
        "contract_cpu_logits_max_abs_diff": 0.0234375,
        "contract_cpu_logits_cosine": 0.9999996488676345,
        "contract_cpu_top1_equal": true,
        "embed_v3_exact": true,
        "embed_v4_exact": true,
        "decoder_fixed_vision_logits_exact": false,
        "decoder_fixed_vision_logits_max_abs_diff": 0.05078125,
        "decoder_fixed_vision_logits_cosine": 0.9999984103793013,
        "decoder_fixed_vision_top1_equal": true,
        "decoder_fixed_vision_embeddings_exact": true,
        "decoder_fixed_vision_vision_exact": true,
        "decoder_fixed_vision_kv_exact": false,
        "v3_cpu_top1_id": 152670,
        "v3_cuda_top1_id": 152670,
        "v4_cpu_top1_id": 152670,
        "v4_cuda_top1_id": 152670
      },
      {
        "case_id": "wide_2obj_640x320",
        "prompt_tokens": 235,
        "image_tokens": 200,
        "visual_tokens": 200,
        "expected_top1_id": 152670,
        "top1_all_match": true,
        "total_provider_logits_max_abs_diff": 0.03515625,
        "total_provider_logits_cosine": 0.9999992079033291,
        "total_provider_vision_max_abs_diff": 1.3125,
        "total_provider_embeddings_exact": false,
        "total_provider_logits_exact": false,
        "contract_cuda_logits_exact": true,
        "contract_cpu_logits_exact": false,
        "contract_cpu_logits_max_abs_diff": 0.015625,
        "contract_cpu_logits_cosine": 0.9999998346900009,
        "contract_cpu_top1_equal": true,
        "embed_v3_exact": true,
        "embed_v4_exact": true,
        "decoder_fixed_vision_logits_exact": false,
        "decoder_fixed_vision_logits_max_abs_diff": 0.03515625,
        "decoder_fixed_vision_logits_cosine": 0.9999993018440725,
        "decoder_fixed_vision_top1_equal": true,
        "decoder_fixed_vision_embeddings_exact": true,
        "decoder_fixed_vision_vision_exact": true,
        "decoder_fixed_vision_kv_exact": false,
        "v3_cpu_top1_id": 152670,
        "v3_cuda_top1_id": 152670,
        "v4_cpu_top1_id": 152670,
        "v4_cuda_top1_id": 152670
      },
      {
        "case_id": "tall_1obj_320x640",
        "prompt_tokens": 235,
        "image_tokens": 200,
        "visual_tokens": 200,
        "expected_top1_id": 152670,
        "top1_all_match": true,
        "total_provider_logits_max_abs_diff": 0.03125,
        "total_provider_logits_cosine": 0.9999993681795856,
        "total_provider_vision_max_abs_diff": 0.34765625,
        "total_provider_embeddings_exact": false,
        "total_provider_logits_exact": false,
        "contract_cuda_logits_exact": true,
        "contract_cpu_logits_exact": false,
        "contract_cpu_logits_max_abs_diff": 0.015625,
        "contract_cpu_logits_cosine": 0.9999998563757498,
        "contract_cpu_top1_equal": true,
        "embed_v3_exact": true,
        "embed_v4_exact": true,
        "decoder_fixed_vision_logits_exact": false,
        "decoder_fixed_vision_logits_max_abs_diff": 0.02734375,
        "decoder_fixed_vision_logits_cosine": 0.9999993992810554,
        "decoder_fixed_vision_top1_equal": true,
        "decoder_fixed_vision_embeddings_exact": true,
        "decoder_fixed_vision_vision_exact": true,
        "decoder_fixed_vision_kv_exact": false,
        "v3_cpu_top1_id": 152670,
        "v3_cuda_top1_id": 152670,
        "v4_cpu_top1_id": 152670,
        "v4_cuda_top1_id": 152670
      },
      {
        "case_id": "extreme_wide_1024x96",
        "prompt_tokens": 131,
        "image_tokens": 96,
        "visual_tokens": 96,
        "expected_top1_id": 152670,
        "top1_all_match": true,
        "total_provider_logits_max_abs_diff": 0.03515625,
        "total_provider_logits_cosine": 0.9999991799100388,
        "total_provider_vision_max_abs_diff": 0.36328125,
        "total_provider_embeddings_exact": false,
        "total_provider_logits_exact": false,
        "contract_cuda_logits_exact": true,
        "contract_cpu_logits_exact": false,
        "contract_cpu_logits_max_abs_diff": 0.015625,
        "contract_cpu_logits_cosine": 0.9999998444929566,
        "contract_cpu_top1_equal": true,
        "embed_v3_exact": true,
        "embed_v4_exact": true,
        "decoder_fixed_vision_logits_exact": false,
        "decoder_fixed_vision_logits_max_abs_diff": 0.03515625,
        "decoder_fixed_vision_logits_cosine": 0.9999992539376625,
        "decoder_fixed_vision_top1_equal": true,
        "decoder_fixed_vision_embeddings_exact": true,
        "decoder_fixed_vision_vision_exact": true,
        "decoder_fixed_vision_kv_exact": false,
        "v3_cpu_top1_id": 152670,
        "v3_cuda_top1_id": 152670,
        "v4_cpu_top1_id": 152670,
        "v4_cuda_top1_id": 152670
      },
      {
        "case_id": "ocr_chinese_512x256",
        "prompt_tokens": 157,
        "image_tokens": 128,
        "visual_tokens": 128,
        "expected_top1_id": 152670,
        "top1_all_match": true,
        "total_provider_logits_max_abs_diff": 0.09375,
        "total_provider_logits_cosine": 0.999996440354786,
        "total_provider_vision_max_abs_diff": 0.265625,
        "total_provider_embeddings_exact": false,
        "total_provider_logits_exact": false,
        "contract_cuda_logits_exact": true,
        "contract_cpu_logits_exact": false,
        "contract_cpu_logits_max_abs_diff": 0.02734375,
        "contract_cpu_logits_cosine": 0.9999995895499686,
        "contract_cpu_top1_equal": true,
        "embed_v3_exact": true,
        "embed_v4_exact": true,
        "decoder_fixed_vision_logits_exact": false,
        "decoder_fixed_vision_logits_max_abs_diff": 0.0546875,
        "decoder_fixed_vision_logits_cosine": 0.9999984668080764,
        "decoder_fixed_vision_top1_equal": true,
        "decoder_fixed_vision_embeddings_exact": true,
        "decoder_fixed_vision_vision_exact": true,
        "decoder_fixed_vision_kv_exact": false,
        "v3_cpu_top1_id": 152670,
        "v3_cuda_top1_id": 152670,
        "v4_cpu_top1_id": 152670,
        "v4_cuda_top1_id": 152670
      },
      {
        "case_id": "blank_empty_320x192",
        "prompt_tokens": 95,
        "image_tokens": 60,
        "visual_tokens": 60,
        "expected_top1_id": 152670,
        "top1_all_match": true,
        "total_provider_logits_max_abs_diff": 0.037109375,
        "total_provider_logits_cosine": 0.9999991624942017,
        "total_provider_vision_max_abs_diff": 0.10546875,
        "total_provider_embeddings_exact": false,
        "total_provider_logits_exact": false,
        "contract_cuda_logits_exact": true,
        "contract_cpu_logits_exact": false,
        "contract_cpu_logits_max_abs_diff": 0.015625,
        "contract_cpu_logits_cosine": 0.9999998778260868,
        "contract_cpu_top1_equal": true,
        "embed_v3_exact": true,
        "embed_v4_exact": true,
        "decoder_fixed_vision_logits_exact": false,
        "decoder_fixed_vision_logits_max_abs_diff": 0.0390625,
        "decoder_fixed_vision_logits_cosine": 0.9999991891795308,
        "decoder_fixed_vision_top1_equal": true,
        "decoder_fixed_vision_embeddings_exact": true,
        "decoder_fixed_vision_vision_exact": true,
        "decoder_fixed_vision_kv_exact": false,
        "v3_cpu_top1_id": 152670,
        "v3_cuda_top1_id": 152670,
        "v4_cpu_top1_id": 152670,
        "v4_cuda_top1_id": 152670
      },
      {
        "case_id": "multi_5obj_480x480",
        "prompt_tokens": 260,
        "image_tokens": 225,
        "visual_tokens": 225,
        "expected_top1_id": 152670,
        "top1_all_match": true,
        "total_provider_logits_max_abs_diff": 0.03515625,
        "total_provider_logits_cosine": 0.9999992280865663,
        "total_provider_vision_max_abs_diff": 0.296875,
        "total_provider_embeddings_exact": false,
        "total_provider_logits_exact": false,
        "contract_cuda_logits_exact": true,
        "contract_cpu_logits_exact": false,
        "contract_cpu_logits_max_abs_diff": 0.015625,
        "contract_cpu_logits_cosine": 0.9999998243576658,
        "contract_cpu_top1_equal": true,
        "embed_v3_exact": true,
        "embed_v4_exact": true,
        "decoder_fixed_vision_logits_exact": false,
        "decoder_fixed_vision_logits_max_abs_diff": 0.03515625,
        "decoder_fixed_vision_logits_cosine": 0.99999927181022,
        "decoder_fixed_vision_top1_equal": true,
        "decoder_fixed_vision_embeddings_exact": true,
        "decoder_fixed_vision_vision_exact": true,
        "decoder_fixed_vision_kv_exact": false,
        "v3_cpu_top1_id": 152670,
        "v3_cuda_top1_id": 152670,
        "v4_cpu_top1_id": 152670,
        "v4_cuda_top1_id": 152670
      },
      {
        "case_id": "no_match_unicorn_384x384",
        "prompt_tokens": 178,
        "image_tokens": 144,
        "visual_tokens": 144,
        "expected_top1_id": 152670,
        "top1_all_match": true,
        "total_provider_logits_max_abs_diff": 0.0390625,
        "total_provider_logits_cosine": 0.9999992259190195,
        "total_provider_vision_max_abs_diff": 0.3125,
        "total_provider_embeddings_exact": false,
        "total_provider_logits_exact": false,
        "contract_cuda_logits_exact": true,
        "contract_cpu_logits_exact": false,
        "contract_cpu_logits_max_abs_diff": 0.015625,
        "contract_cpu_logits_cosine": 0.9999998831763789,
        "contract_cpu_top1_equal": true,
        "embed_v3_exact": true,
        "embed_v4_exact": true,
        "decoder_fixed_vision_logits_exact": false,
        "decoder_fixed_vision_logits_max_abs_diff": 0.03125,
        "decoder_fixed_vision_logits_cosine": 0.9999995039984911,
        "decoder_fixed_vision_top1_equal": true,
        "decoder_fixed_vision_embeddings_exact": true,
        "decoder_fixed_vision_vision_exact": true,
        "decoder_fixed_vision_kv_exact": false,
        "v3_cpu_top1_id": 152670,
        "v3_cuda_top1_id": 152670,
        "v4_cpu_top1_id": 152670,
        "v4_cuda_top1_id": 152670
      }
    ],
    "matrix": {
      "case_count": 9,
      "run_count": 63,
      "comparison_count": 54,
      "expected_top1_id": 152670,
      "top1_all_match_cases": 9,
      "total_provider_top1_equal_cases": 9,
      "total_provider_logits_non_exact_cases": 9,
      "total_provider_logits_max_abs_diff": 0.09375,
      "total_provider_logits_min_cosine": 0.999996440354786,
      "total_provider_vision_non_exact_cases": 9,
      "total_provider_embeddings_non_exact_cases": 9,
      "total_provider_vision_max_abs_diff": 1.3125,
      "total_provider_vision_min_cosine": 0.9996700349175397,
      "contract_cuda_logits_exact_cases": 9,
      "contract_cpu_logits_non_exact_cases": 9,
      "contract_cpu_top1_equal_cases": 9,
      "contract_cpu_logits_max_abs_diff": 0.02734375,
      "contract_cpu_logits_min_cosine": 0.9999995895499686,
      "embed_v3_placement_exact_cases": 9,
      "embed_v4_placement_exact_cases": 9,
      "decoder_fixed_vision_logits_non_exact_cases": 9,
      "decoder_fixed_vision_top1_equal_cases": 9,
      "decoder_fixed_vision_logits_max_abs_diff": 0.0546875,
      "decoder_fixed_vision_logits_min_cosine": 0.9999984103793013,
      "decoder_fixed_vision_embeddings_exact_cases": 9,
      "decoder_fixed_vision_vision_exact_cases": 9,
      "decoder_fixed_vision_kv_non_exact_cases": 9,
      "cpu_embed_provider_run_count": 45,
      "cuda_embed_provider_run_count": 18
    }
  },
  "gate_checks": [
    {
      "id": "golden_fixture_binding",
      "passed": true,
      "detail": "golden=16dd06cf8b35a63d fixtures=9/9"
    },
    {
      "id": "golden_case_expected_top1_id_consistent",
      "passed": true,
      "detail": "all 9 golden cases expected_top1=152670"
    },
    {
      "id": "runtime_prompt_and_image_tokens_match_manifest_preprocessing",
      "passed": true,
      "detail": "all 63 runs match manifest image-processor runtime token counts; golden runtime differences recorded per fixture"
    },
    {
      "id": "expected_run_matrix_complete",
      "passed": true,
      "detail": "runs=63 unique=63 want=63"
    },
    {
      "id": "all_outputs_finite",
      "passed": true,
      "detail": "all 63 runs and single-chunk tensors finite"
    },
    {
      "id": "expected_top1_token_reproduced",
      "passed": true,
      "detail": "top1 matching cases=9/9"
    },
    {
      "id": "kv_and_observation_shape_contract",
      "passed": true,
      "detail": "all 63 runs single-chunk KV shape [8,promptLen,128] valid"
    },
    {
      "id": "execution_provider_and_embed_placement_verified",
      "passed": true,
      "detail": "all 63 runs strict EP/provider/embed placement verified"
    },
    {
      "id": "embed_placement_neutral_cuda_v3_all_cases",
      "passed": true,
      "detail": "v3 CUDA embed-placement fully exact cases=9/9"
    },
    {
      "id": "embed_placement_neutral_cuda_v4_all_cases",
      "passed": true,
      "detail": "v4 CUDA embed-placement fully exact cases=9/9"
    },
    {
      "id": "cuda_v3_v4_exact_capacity_all_cases",
      "passed": true,
      "detail": "v3 vs v4 CUDA fully exact cases=9/9"
    },
    {
      "id": "cpu_v3_v4_topology_delta_bounded_all_cases",
      "passed": true,
      "detail": "CPU v3 vs v4 logits max=0.02734375 min_cos=0.999999590 (bounds max\u003c=0.25 cos\u003e=0.999)"
    },
    {
      "id": "cpu_v3_v4_topology_delta_observed",
      "passed": true,
      "detail": "CPU v3 vs v4 non-exact logits cases=9/9 top1_equal_cases=9/9"
    },
    {
      "id": "total_provider_cpu_vs_cuda_top1_equal_all_cases",
      "passed": true,
      "detail": "CPU vs CUDA top1 equal cases=9/9"
    },
    {
      "id": "total_provider_cpu_vs_cuda_delta_bounded_all_cases",
      "passed": true,
      "detail": "total delta logits max=0.09375 min_cos=0.999996440 vision max=1.3125 min_cos=0.999670035 (bounds logits max\u003c=0.25 cos\u003e=0.999 vision max\u003c=4 cos\u003e=0.99)"
    },
    {
      "id": "total_provider_delta_observed",
      "passed": true,
      "detail": "total delta non-exact logits cases=9/9 vision=9/9 embeddings=9/9"
    },
    {
      "id": "fixed_vision_embeddings_and_vision_exact_all_cases",
      "passed": true,
      "detail": "fixed-vision decoder cases embeddings_exact=9/9 vision_exact=9/9"
    },
    {
      "id": "decoder_provider_delta_fixed_vision_top1_equal_all_cases",
      "passed": true,
      "detail": "fixed-vision decoder top1 equal cases=9/9"
    },
    {
      "id": "decoder_provider_delta_fixed_vision_bounded_all_cases",
      "passed": true,
      "detail": "fixed-vision decoder logits max=0.0546875 min_cos=0.999998410 (bounds max\u003c=0.25 cos\u003e=0.999)"
    },
    {
      "id": "decoder_provider_delta_fixed_vision_observed",
      "passed": true,
      "detail": "fixed-vision decoder non-exact logits cases=9/9 non-exact KV cases=9/9"
    },
    {
      "id": "published_and_candidate_artifacts_unmodified",
      "passed": true,
      "detail": "published unchanged=true candidate unchanged=true"
    },
    {
      "id": "source_manifest_inputs_recorded",
      "passed": true,
      "detail": "runtime source hashes recorded=13 want=13"
    }
  ],
  "gate_all_passed": true,
  "recommended": false,
  "adopted": false,
  "published_artifact_modified": false,
  "production_default_changed": false,
  "adoption_status": "diagnostic_evidence_only_no_publish"
}
`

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

type manifestDoc struct {
	VLM struct {
		ModelFamily          string `json:"model_family"`
		ModelRevision        string `json:"model_revision"`
		WeightsSHA256        string `json:"weights_sha256"`
		GraphContractVersion int    `json:"graph_contract_version"`
		Quantization         struct {
			ActiveVariant string `json:"active_variant"`
			Variants      map[string]struct {
				Verified                   bool     `json:"verified"`
				VerifiedExecutionProviders []string `json:"verified_execution_providers"`
				ActivationDType            string   `json:"activation_dtype"`
				WeightDType                string   `json:"weight_dtype"`
				Profile                    string   `json:"profile"`
				Quantized                  bool     `json:"quantized"`
			} `json:"variants"`
		} `json:"quantization"`
		Files map[string]fileHash `json:"files"`
	} `json:"vlm"`
}

type conversionRecordDoc struct {
	Schema                     string `json:"schema"`
	Variant                    string `json:"variant"`
	GraphContractVersionIn     int    `json:"graph_contract_version_in"`
	GraphContractVersionOut    int    `json:"graph_contract_version_out"`
	SourceManifestSHA256       string `json:"source_manifest_sha256"`
	SourceManifestBytes        int64  `json:"source_manifest_bytes"`
	OutputManifestSHA256       string `json:"output_manifest_sha256"`
	OutputManifestBytes        int64  `json:"output_manifest_bytes"`
	SourceDecoderSHA256        string `json:"source_decoder_sha256"`
	SourceDecoderBytes         int64  `json:"source_decoder_bytes"`
	OutputDecoderSHA256        string `json:"output_decoder_sha256"`
	OutputDecoderBytes         int64  `json:"output_decoder_bytes"`
	DecoderDataRel             string `json:"decoder_data_rel"`
	DecoderDataSHA256          string `json:"decoder_data_sha256"`
	DecoderDataBytes           int64  `json:"decoder_data_bytes"`
	OutputScatterNDNodes       int    `json:"output_scatternd_nodes"`
	OutputDynamicKVConcatNodes int    `json:"output_dynamic_kv_concat_nodes"`
	ConcatAxis                 int    `json:"concat_axis"`
	PublishedArtifactModified  bool   `json:"published_artifact_modified"`
	Transformation             string `json:"transformation"`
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
	SourceDecoderSHA256        string `json:"source_decoder_sha256"`
	SourceDecoderBytes         int64  `json:"source_decoder_bytes"`
	OutputDecoderSHA256        string `json:"output_decoder_sha256"`
	OutputDecoderBytes         int64  `json:"output_decoder_bytes"`
	DecoderDataRel             string `json:"decoder_data_rel"`
	DecoderDataSHA256          string `json:"decoder_data_sha256"`
	DecoderDataBytes           int64  `json:"decoder_data_bytes"`
	OutputScatterNDNodes       int    `json:"output_scatternd_nodes"`
	OutputDynamicKVConcatNodes int    `json:"output_dynamic_kv_concat_nodes"`
	ConcatAxis                 int    `json:"concat_axis"`
	PublishedArtifactModified  bool   `json:"published_artifact_modified"`
	Transformation             string `json:"transformation"`
}

type artifactEvidence struct {
	Role                   string   `json:"role"`
	ModelDir               string   `json:"model_dir"`
	Manifest               fileHash `json:"manifest"`
	SourceModelFamily      string   `json:"source_model_family"`
	SourceModelRevision    string   `json:"source_model_revision"`
	SourceWeightsSHA256    string   `json:"source_weights_sha256"`
	GraphContractVersion   int      `json:"graph_contract_version"`
	ActiveVariant          string   `json:"active_variant"`
	RuntimeVariant         string   `json:"runtime_variant"`
	VariantVerified        bool     `json:"variant_verified"`
	VariantProviders       []string `json:"variant_providers"`
	VariantActivationDType string   `json:"variant_activation_dtype"`
	Quantized              bool     `json:"quantized"`
	Decoder                fileHash `json:"decoder"`
	DecoderData            fileHash `json:"decoder_data"`
	Vision                 fileHash `json:"vision"`
	VisionData             fileHash `json:"vision_data"`
	Embed                  fileHash `json:"embed_tokens"`
	EmbedData              fileHash `json:"embed_data"`
	ManifestUnchanged      bool     `json:"manifest_unchanged"`
	DecoderUnchanged       bool     `json:"decoder_unchanged"`
	VisionUnchanged        bool     `json:"vision_unchanged"`
	EmbedUnchanged         bool     `json:"embed_unchanged"`
	DataUnchanged          bool     `json:"data_unchanged"`
}

type fixtureEvidence struct {
	CaseID                    string   `json:"case_id"`
	FixturePath               string   `json:"fixture_path"`
	FixtureImage              fileHash `json:"fixture_image"`
	GoldenJSON                fileHash `json:"golden_json"`
	ChatTextSHA256            string   `json:"chat_text_sha256"`
	GoldenInputTokens         int      `json:"golden_input_tokens"`
	GoldenImageTokens         int      `json:"golden_image_tokens"`
	GoldenVisualTokens        int      `json:"golden_visual_tokens"`
	InputTokens               int      `json:"input_tokens"`
	ImageTokens               int      `json:"image_tokens"`
	VisualTokens              int      `json:"visual_tokens"`
	ExpectedDecodeNextTokenID int      `json:"expected_decode_next_token_id"`
}

type configEvidence struct {
	ModelFamily            string   `json:"model_family"`
	ModelRevision          string   `json:"model_revision"`
	WeightsSHA256          string   `json:"weights_sha256"`
	Variant                string   `json:"variant"`
	Precision              string   `json:"precision"`
	PublishedGraphVersion  int      `json:"published_graph_contract_version"`
	CandidateGraphVersion  int      `json:"candidate_graph_contract_version"`
	PublishedActiveVariant string   `json:"published_active_variant"`
	CandidateActiveVariant string   `json:"candidate_active_variant"`
	CaseIDs                []string `json:"case_ids"`
	ExpectedTop1ID         int      `json:"expected_top1_id"`
	ExpectedKVLayers       []int    `json:"expected_kv_layers"`
	ExpectedKVHeads        int      `json:"expected_kv_heads"`
	ExpectedHeadDim        int      `json:"expected_head_dim"`
	ExpectedHiddenSize     int      `json:"expected_hidden_size"`
	SingleChunkTokens      int      `json:"single_chunk_tokens"`
	MaxNewTokens           int      `json:"max_new_tokens"`
}

type executionInfo struct {
	Policy               string `json:"policy"`
	Provider             string `json:"provider"`
	ORTReportedVersion   string `json:"ort_reported_version"`
	CUDAInitialized      bool   `json:"cuda_initialized"`
	StrictEP             bool   `json:"strict_ep"`
	VisionProvider       string `json:"vision_provider"`
	EmbedProvider        string `json:"embed_provider"`
	DecoderProvider      string `json:"decoder_provider"`
	MaskProvider         string `json:"mask_provider"`
	GraphContractVersion string `json:"graph_contract_version"`
	Variant              string `json:"variant"`
	ActivationDType      string `json:"activation_dtype"`
}

type tensorSummary struct {
	Length  int     `json:"length"`
	SHA256  string  `json:"sha256"`
	Finite  bool    `json:"finite"`
	AbsMax  float64 `json:"abs_max"`
	MeanAbs float64 `json:"mean_abs"`
}

type kvSummary struct {
	Name    string  `json:"name"`
	Layer   int     `json:"layer"`
	Kind    string  `json:"kind"`
	Shape   [3]int  `json:"shape"`
	Length  int     `json:"length"`
	SHA256  string  `json:"sha256"`
	Finite  bool    `json:"finite"`
	AbsMax  float64 `json:"abs_max"`
	MeanAbs float64 `json:"mean_abs"`
}

type chunkRecord struct {
	Index           int           `json:"index"`
	Start           int           `json:"start"`
	End             int           `json:"end"`
	PastLen         int           `json:"past_len"`
	MaskLen         int           `json:"mask_len"`
	Embeddings      tensorSummary `json:"embeddings"`
	Logits          tensorSummary `json:"logits"`
	LogitsTop1ID    int           `json:"logits_top1_id"`
	LogitsTop1Value float64       `json:"logits_top1_value"`
	Hidden          tensorSummary `json:"hidden"`
	KV              []kvSummary   `json:"kv"`
}

type runRecord struct {
	ID                   string          `json:"id"`
	CaseID               string          `json:"case_id"`
	Contract             string          `json:"contract"`
	Provider             string          `json:"provider"`
	Policy               string          `json:"policy"`
	MaxNewTokens         int             `json:"max_new_tokens"`
	PrefillChunkTokens   int             `json:"prefill_chunk_tokens"`
	EmbedOnGPU           bool            `json:"embed_on_gpu"`
	VisionSource         string          `json:"vision_source"`
	VisionInjected       bool            `json:"vision_injected"`
	EmbeddingSource      string          `json:"embedding_source"`
	EmbeddingInjected    bool            `json:"embedding_injected"`
	Execution            executionInfo   `json:"execution"`
	PromptTokens         int             `json:"prompt_tokens"`
	ImageTokens          int             `json:"image_tokens"`
	PrefillChunks        int             `json:"prefill_chunks"`
	KVStorageLen         int             `json:"kv_storage_len"`
	AttentionMaskLengths []int           `json:"attention_mask_lengths"`
	PrefillMS            float64         `json:"prefill_ms"`
	VisionFinite         bool            `json:"vision_finite"`
	VisionFeatures       tensorSummary   `json:"vision_features"`
	VisionDeepstack      []tensorSummary `json:"vision_deepstack"`
	Embeddings           tensorSummary   `json:"embeddings"`
	Logits               tensorSummary   `json:"logits"`
	LogitsTop1ID         int             `json:"logits_top1_id"`
	LogitsTop1Value      float64         `json:"logits_top1_value"`
	Hidden               tensorSummary   `json:"hidden"`
	Chunks               []chunkRecord   `json:"chunks"`
	KV                   []kvSummary     `json:"kv"`
}

type diffSummary struct {
	Exact       bool    `json:"exact"`
	MaxAbsDiff  float64 `json:"max_abs_diff"`
	MeanAbsDiff float64 `json:"mean_abs_diff"`
	Cosine      float64 `json:"cosine"`
}

type logitsDiff struct {
	Exact       bool    `json:"exact"`
	MaxAbsDiff  float64 `json:"max_abs_diff"`
	MeanAbsDiff float64 `json:"mean_abs_diff"`
	Cosine      float64 `json:"cosine"`
	Top1A       int     `json:"top1_a"`
	Top1B       int     `json:"top1_b"`
	Top1Equal   bool    `json:"top1_equal"`
	Top1ValueA  float64 `json:"top1_value_a"`
	Top1ValueB  float64 `json:"top1_value_b"`
}

type kvDiff struct {
	Name        string  `json:"name"`
	Layer       int     `json:"layer"`
	Kind        string  `json:"kind"`
	Exact       bool    `json:"exact"`
	MaxAbsDiff  float64 `json:"max_abs_diff"`
	MeanAbsDiff float64 `json:"mean_abs_diff"`
}

type comparisonRecord struct {
	ID                string      `json:"id"`
	Category          string      `json:"category"`
	A                 string      `json:"a"`
	B                 string      `json:"b"`
	Logits            logitsDiff  `json:"logits"`
	Hidden            diffSummary `json:"hidden"`
	Embeddings        diffSummary `json:"embeddings"`
	VisionFeatures    diffSummary `json:"vision_features"`
	VisionDeepstackEq [3]bool     `json:"vision_deepstack_exact"`
	KV                []kvDiff    `json:"kv"`
	ChunkOutputsExact bool        `json:"chunk_outputs_exact"`
}

type caseRow struct {
	CaseID                             string  `json:"case_id"`
	PromptTokens                       int     `json:"prompt_tokens"`
	ImageTokens                        int     `json:"image_tokens"`
	VisualTokens                       int     `json:"visual_tokens"`
	ExpectedTop1ID                     int     `json:"expected_top1_id"`
	Top1AllMatch                       bool    `json:"top1_all_match"`
	TotalProviderLogitsMaxAbsDiff      float64 `json:"total_provider_logits_max_abs_diff"`
	TotalProviderLogitsCosine          float64 `json:"total_provider_logits_cosine"`
	TotalProviderVisionMaxAbsDiff      float64 `json:"total_provider_vision_max_abs_diff"`
	TotalProviderEmbeddingsExact       bool    `json:"total_provider_embeddings_exact"`
	TotalProviderLogitsExact           bool    `json:"total_provider_logits_exact"`
	ContractCUDALogitsExact            bool    `json:"contract_cuda_logits_exact"`
	ContractCPULogitsExact             bool    `json:"contract_cpu_logits_exact"`
	ContractCPULogitsMaxAbsDiff        float64 `json:"contract_cpu_logits_max_abs_diff"`
	ContractCPULogitsCosine            float64 `json:"contract_cpu_logits_cosine"`
	ContractCPUTop1Equal               bool    `json:"contract_cpu_top1_equal"`
	EmbedV3Exact                       bool    `json:"embed_v3_exact"`
	EmbedV4Exact                       bool    `json:"embed_v4_exact"`
	DecoderFixedVisionLogitsExact      bool    `json:"decoder_fixed_vision_logits_exact"`
	DecoderFixedVisionLogitsMaxAbsDiff float64 `json:"decoder_fixed_vision_logits_max_abs_diff"`
	DecoderFixedVisionLogitsCosine     float64 `json:"decoder_fixed_vision_logits_cosine"`
	DecoderFixedVisionTop1Equal        bool    `json:"decoder_fixed_vision_top1_equal"`
	DecoderFixedVisionEmbeddingsExact  bool    `json:"decoder_fixed_vision_embeddings_exact"`
	DecoderFixedVisionVisionExact      bool    `json:"decoder_fixed_vision_vision_exact"`
	DecoderFixedVisionKVExact          bool    `json:"decoder_fixed_vision_kv_exact"`
	V3CPUTop1ID                        int     `json:"v3_cpu_top1_id"`
	V3CUDATop1ID                       int     `json:"v3_cuda_top1_id"`
	V4CPUTop1ID                        int     `json:"v4_cpu_top1_id"`
	V4CUDATop1ID                       int     `json:"v4_cuda_top1_id"`
}

type matrixSummary struct {
	CaseCount                              int     `json:"case_count"`
	RunCount                               int     `json:"run_count"`
	ComparisonCount                        int     `json:"comparison_count"`
	ExpectedTop1ID                         int     `json:"expected_top1_id"`
	Top1AllMatchCases                      int     `json:"top1_all_match_cases"`
	TotalProviderTop1EqualCases            int     `json:"total_provider_top1_equal_cases"`
	TotalProviderLogitsNonExactCases       int     `json:"total_provider_logits_non_exact_cases"`
	TotalProviderLogitsMaxAbsDiff          float64 `json:"total_provider_logits_max_abs_diff"`
	TotalProviderLogitsMinCosine           float64 `json:"total_provider_logits_min_cosine"`
	TotalProviderVisionNonExactCases       int     `json:"total_provider_vision_non_exact_cases"`
	TotalProviderEmbeddingsNonExactCases   int     `json:"total_provider_embeddings_non_exact_cases"`
	TotalProviderVisionMaxAbsDiff          float64 `json:"total_provider_vision_max_abs_diff"`
	TotalProviderVisionMinCosine           float64 `json:"total_provider_vision_min_cosine"`
	ContractCUDALogitsExactCases           int     `json:"contract_cuda_logits_exact_cases"`
	ContractCPULogitsNonExactCases         int     `json:"contract_cpu_logits_non_exact_cases"`
	ContractCPUTop1EqualCases              int     `json:"contract_cpu_top1_equal_cases"`
	ContractCPULogitsMaxAbsDiff            float64 `json:"contract_cpu_logits_max_abs_diff"`
	ContractCPULogitsMinCosine             float64 `json:"contract_cpu_logits_min_cosine"`
	EmbedV3PlacementExactCases             int     `json:"embed_v3_placement_exact_cases"`
	EmbedV4PlacementExactCases             int     `json:"embed_v4_placement_exact_cases"`
	DecoderFixedVisionLogitsNonExactCases  int     `json:"decoder_fixed_vision_logits_non_exact_cases"`
	DecoderFixedVisionTop1EqualCases       int     `json:"decoder_fixed_vision_top1_equal_cases"`
	DecoderFixedVisionLogitsMaxAbsDiff     float64 `json:"decoder_fixed_vision_logits_max_abs_diff"`
	DecoderFixedVisionLogitsMinCosine      float64 `json:"decoder_fixed_vision_logits_min_cosine"`
	DecoderFixedVisionEmbeddingsExactCases int     `json:"decoder_fixed_vision_embeddings_exact_cases"`
	DecoderFixedVisionVisionExactCases     int     `json:"decoder_fixed_vision_vision_exact_cases"`
	DecoderFixedVisionKVNonExactCases      int     `json:"decoder_fixed_vision_kv_non_exact_cases"`
	CPUEmbedProviderRunCount               int     `json:"cpu_embed_provider_run_count"`
	CUDAEmbedProviderRunCount              int     `json:"cuda_embed_provider_run_count"`
}

type analysisEvidence struct {
	CaseRows []caseRow     `json:"case_rows"`
	Matrix   matrixSummary `json:"matrix"`
}

type gateCheck struct {
	ID     string `json:"id"`
	Passed bool   `json:"passed"`
	Detail string `json:"detail"`
}

type report struct {
	Schema                    string              `json:"schema"`
	ReportType                string              `json:"report_type"`
	GeneratedAt               string              `json:"generated_at"`
	RunnerPrefix              string              `json:"runner_prefix"`
	Method                    string              `json:"method"`
	Limitations               []string            `json:"limitations"`
	Host                      hostInfo            `json:"host"`
	Config                    configEvidence      `json:"config"`
	Fixtures                  []fixtureEvidence   `json:"fixtures"`
	PublishedArtifact         artifactEvidence    `json:"published_artifact"`
	CandidateArtifact         artifactEvidence    `json:"candidate_artifact"`
	ConversionEvidence        conversionEvidence  `json:"conversion_evidence"`
	RuntimeSources            map[string]fileHash `json:"runtime_sources"`
	Runs                      []runRecord         `json:"runs"`
	Comparisons               []comparisonRecord  `json:"comparisons"`
	Analysis                  analysisEvidence    `json:"analysis"`
	GateChecks                []gateCheck         `json:"gate_checks"`
	GateAllPassed             bool                `json:"gate_all_passed"`
	Recommended               bool                `json:"recommended"`
	Adopted                   bool                `json:"adopted"`
	PublishedArtifactModified bool                `json:"published_artifact_modified"`
	ProductionDefaultChanged  bool                `json:"production_default_changed"`
	AdoptionStatus            string              `json:"adoption_status"`
}

var expectedCaseIDs = []string{"square_1to1_1obj", "seg_square_1obj", "wide_2obj_640x320", "tall_1obj_320x640", "extreme_wide_1024x96", "ocr_chinese_512x256", "blank_empty_320x192", "multi_5obj_480x480", "no_match_unicorn_384x384"}

var expectedRunIDs = []string{"square_1to1_1obj_v3_cuda_single_ecpu", "seg_square_1obj_v3_cuda_single_ecpu", "wide_2obj_640x320_v3_cuda_single_ecpu", "tall_1obj_320x640_v3_cuda_single_ecpu", "extreme_wide_1024x96_v3_cuda_single_ecpu", "ocr_chinese_512x256_v3_cuda_single_ecpu", "blank_empty_320x192_v3_cuda_single_ecpu", "multi_5obj_480x480_v3_cuda_single_ecpu", "no_match_unicorn_384x384_v3_cuda_single_ecpu", "square_1to1_1obj_v4_cuda_single_ecpu", "seg_square_1obj_v4_cuda_single_ecpu", "wide_2obj_640x320_v4_cuda_single_ecpu", "tall_1obj_320x640_v4_cuda_single_ecpu", "extreme_wide_1024x96_v4_cuda_single_ecpu", "ocr_chinese_512x256_v4_cuda_single_ecpu", "blank_empty_320x192_v4_cuda_single_ecpu", "multi_5obj_480x480_v4_cuda_single_ecpu", "no_match_unicorn_384x384_v4_cuda_single_ecpu", "square_1to1_1obj_v3_cuda_single_egpu", "seg_square_1obj_v3_cuda_single_egpu", "wide_2obj_640x320_v3_cuda_single_egpu", "tall_1obj_320x640_v3_cuda_single_egpu", "extreme_wide_1024x96_v3_cuda_single_egpu", "ocr_chinese_512x256_v3_cuda_single_egpu", "blank_empty_320x192_v3_cuda_single_egpu", "multi_5obj_480x480_v3_cuda_single_egpu", "no_match_unicorn_384x384_v3_cuda_single_egpu", "square_1to1_1obj_v4_cuda_single_egpu", "seg_square_1obj_v4_cuda_single_egpu", "wide_2obj_640x320_v4_cuda_single_egpu", "tall_1obj_320x640_v4_cuda_single_egpu", "extreme_wide_1024x96_v4_cuda_single_egpu", "ocr_chinese_512x256_v4_cuda_single_egpu", "blank_empty_320x192_v4_cuda_single_egpu", "multi_5obj_480x480_v4_cuda_single_egpu", "no_match_unicorn_384x384_v4_cuda_single_egpu", "square_1to1_1obj_v3_cpu_single", "square_1to1_1obj_v3_cpu_vision_cuda", "seg_square_1obj_v3_cpu_single", "seg_square_1obj_v3_cpu_vision_cuda", "wide_2obj_640x320_v3_cpu_single", "wide_2obj_640x320_v3_cpu_vision_cuda", "tall_1obj_320x640_v3_cpu_single", "tall_1obj_320x640_v3_cpu_vision_cuda", "extreme_wide_1024x96_v3_cpu_single", "extreme_wide_1024x96_v3_cpu_vision_cuda", "ocr_chinese_512x256_v3_cpu_single", "ocr_chinese_512x256_v3_cpu_vision_cuda", "blank_empty_320x192_v3_cpu_single", "blank_empty_320x192_v3_cpu_vision_cuda", "multi_5obj_480x480_v3_cpu_single", "multi_5obj_480x480_v3_cpu_vision_cuda", "no_match_unicorn_384x384_v3_cpu_single", "no_match_unicorn_384x384_v3_cpu_vision_cuda", "square_1to1_1obj_v4_cpu_single", "seg_square_1obj_v4_cpu_single", "wide_2obj_640x320_v4_cpu_single", "tall_1obj_320x640_v4_cpu_single", "extreme_wide_1024x96_v4_cpu_single", "ocr_chinese_512x256_v4_cpu_single", "blank_empty_320x192_v4_cpu_single", "multi_5obj_480x480_v4_cpu_single", "no_match_unicorn_384x384_v4_cpu_single"}

var expectedGateIDs = []string{"golden_fixture_binding", "golden_case_expected_top1_id_consistent", "runtime_prompt_and_image_tokens_match_manifest_preprocessing", "expected_run_matrix_complete", "all_outputs_finite", "expected_top1_token_reproduced", "kv_and_observation_shape_contract", "execution_provider_and_embed_placement_verified", "embed_placement_neutral_cuda_v3_all_cases", "embed_placement_neutral_cuda_v4_all_cases", "cuda_v3_v4_exact_capacity_all_cases", "cpu_v3_v4_topology_delta_bounded_all_cases", "cpu_v3_v4_topology_delta_observed", "total_provider_cpu_vs_cuda_top1_equal_all_cases", "total_provider_cpu_vs_cuda_delta_bounded_all_cases", "total_provider_delta_observed", "fixed_vision_embeddings_and_vision_exact_all_cases", "decoder_provider_delta_fixed_vision_top1_equal_all_cases", "decoder_provider_delta_fixed_vision_bounded_all_cases", "decoder_provider_delta_fixed_vision_observed", "published_and_candidate_artifacts_unmodified", "source_manifest_inputs_recorded"}

var expectedRuntimeSourceKeys = []string{"tools/vlm_m53/multifixture/main.go", "vision/qwen3vl/qwen3vl.go", "vision/vlm/benchmark_prefill.go", "vision/vlm/benchmark_prefill_attrib.go", "vision/vlm/config.go", "vision/vlm/engine.go", "vision/vlm/imageproc/config.go", "vision/vlm/imageproc/process.go", "vision/vlm/kv_cache.go", "vision/vlm/manifest.go", "vision/vlm/mrope/mrope.go", "vision/vlm/prefill.go", "vision/vlm/sessions.go"}

var expectedComparisonIDs = []string{"total_provider_square_1to1_1obj", "contract_cuda_square_1to1_1obj", "contract_cpu_square_1to1_1obj", "embed_v3_square_1to1_1obj", "embed_v4_square_1to1_1obj", "decoder_fixed_vision_square_1to1_1obj", "total_provider_seg_square_1obj", "contract_cuda_seg_square_1obj", "contract_cpu_seg_square_1obj", "embed_v3_seg_square_1obj", "embed_v4_seg_square_1obj", "decoder_fixed_vision_seg_square_1obj", "total_provider_wide_2obj_640x320", "contract_cuda_wide_2obj_640x320", "contract_cpu_wide_2obj_640x320", "embed_v3_wide_2obj_640x320", "embed_v4_wide_2obj_640x320", "decoder_fixed_vision_wide_2obj_640x320", "total_provider_tall_1obj_320x640", "contract_cuda_tall_1obj_320x640", "contract_cpu_tall_1obj_320x640", "embed_v3_tall_1obj_320x640", "embed_v4_tall_1obj_320x640", "decoder_fixed_vision_tall_1obj_320x640", "total_provider_extreme_wide_1024x96", "contract_cuda_extreme_wide_1024x96", "contract_cpu_extreme_wide_1024x96", "embed_v3_extreme_wide_1024x96", "embed_v4_extreme_wide_1024x96", "decoder_fixed_vision_extreme_wide_1024x96", "total_provider_ocr_chinese_512x256", "contract_cuda_ocr_chinese_512x256", "contract_cpu_ocr_chinese_512x256", "embed_v3_ocr_chinese_512x256", "embed_v4_ocr_chinese_512x256", "decoder_fixed_vision_ocr_chinese_512x256", "total_provider_blank_empty_320x192", "contract_cuda_blank_empty_320x192", "contract_cpu_blank_empty_320x192", "embed_v3_blank_empty_320x192", "embed_v4_blank_empty_320x192", "decoder_fixed_vision_blank_empty_320x192", "total_provider_multi_5obj_480x480", "contract_cuda_multi_5obj_480x480", "contract_cpu_multi_5obj_480x480", "embed_v3_multi_5obj_480x480", "embed_v4_multi_5obj_480x480", "decoder_fixed_vision_multi_5obj_480x480", "total_provider_no_match_unicorn_384x384", "contract_cuda_no_match_unicorn_384x384", "contract_cpu_no_match_unicorn_384x384", "embed_v3_no_match_unicorn_384x384", "embed_v4_no_match_unicorn_384x384", "decoder_fixed_vision_no_match_unicorn_384x384"}

func sha256Bytes(raw []byte) string {
	sum := sha256.Sum256(raw)
	return fmt.Sprintf("%x", sum[:])
}

func sha256File(path string) (fileHash, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return fileHash{}, err
	}
	return fileHash{SHA256: sha256Bytes(raw), Bytes: int64(len(raw))}, nil
}

func isHex64(s string) bool {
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

func sameStrings(a, b []string) bool {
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

func finite64(v float64) bool { return !math.IsNaN(v) && !math.IsInf(v, 0) }

func decodeStrict(raw []byte) (*report, error) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	var rep report
	if err := dec.Decode(&rep); err != nil {
		return nil, err
	}
	var extra any
	if err := dec.Decode(&extra); err != io.EOF {
		return nil, errors.New("trailing JSON data after report")
	}
	return &rep, nil
}

func validateReport(raw []byte) (*report, error) {
	if len(raw) != reportBytes {
		return nil, fmt.Errorf("report bytes=%d want %d", len(raw), reportBytes)
	}
	if got := sha256Bytes(raw); got != reportSHA256 {
		return nil, fmt.Errorf("report sha256=%s want %s", got, reportSHA256)
	}
	if string(raw) != frozenReportJSON {
		return nil, errors.New("report bytes differ from embedded frozen Phase 53 report")
	}
	rep, err := decodeStrict(raw)
	if err != nil {
		return nil, fmt.Errorf("strict decode: %w", err)
	}
	if err := validateSemantics(rep); err != nil {
		return nil, err
	}
	return rep, nil
}

func checkArtifact(name string, ev artifactEvidence, wantRole string, wantDir string, wantManifestSHA string, wantManifestB int64, wantGraph int, wantActive, wantRuntime, wantDecoderSHA string, wantDecoderB int64, wantDataSHA string, wantDataB int64) error {
	if ev.Role != wantRole || ev.ModelDir != wantDir {
		return fmt.Errorf("%s role/model_dir=%q/%q want %q/%q", name, ev.Role, ev.ModelDir, wantRole, wantDir)
	}
	if ev.Manifest.SHA256 != wantManifestSHA || ev.Manifest.Bytes != wantManifestB {
		return fmt.Errorf("%s manifest mismatch", name)
	}
	if ev.SourceModelFamily != modelFamily || ev.SourceModelRevision != modelRevision || ev.SourceWeightsSHA256 != weightsSHA256 {
		return fmt.Errorf("%s source metadata mismatch", name)
	}
	if ev.GraphContractVersion != wantGraph || ev.ActiveVariant != wantActive || ev.RuntimeVariant != wantRuntime || !ev.VariantVerified || ev.Quantized {
		return fmt.Errorf("%s contract/variant mismatch", name)
	}
	if !sameStrings(ev.VariantProviders, []string{"cpu", "cuda"}) || ev.VariantActivationDType != "float16" {
		return fmt.Errorf("%s providers/activation dtype mismatch", name)
	}
	if ev.Decoder.SHA256 != wantDecoderSHA || ev.Decoder.Bytes != wantDecoderB || ev.DecoderData.SHA256 != wantDataSHA || ev.DecoderData.Bytes != wantDataB {
		return fmt.Errorf("%s decoder/data mismatch", name)
	}
	if ev.Vision.SHA256 != publishedVisionSHA || ev.Vision.Bytes != publishedVisionB ||
		ev.VisionData.SHA256 != publishedVisionDataSHA || ev.VisionData.Bytes != publishedVisionDataB ||
		ev.Embed.SHA256 != publishedEmbedSHA || ev.Embed.Bytes != publishedEmbedB ||
		ev.EmbedData.SHA256 != publishedEmbedDataSHA || ev.EmbedData.Bytes != publishedEmbedDataB {
		return fmt.Errorf("%s vision/embed mismatch", name)
	}
	if !ev.ManifestUnchanged || !ev.DecoderUnchanged || !ev.VisionUnchanged || !ev.EmbedUnchanged || !ev.DataUnchanged {
		return fmt.Errorf("%s unchanged flags false", name)
	}
	return nil
}

func validateFixture(fx fixtureEvidence) error {
	if fx.FixturePath == "" || !strings.HasPrefix(fx.FixturePath, "tools/vlm_m1/fixtures/images/") || !strings.HasSuffix(fx.FixturePath, ".png") {
		return fmt.Errorf("%s fixture_path=%q invalid", fx.CaseID, fx.FixturePath)
	}
	if !isHex64(fx.FixtureImage.SHA256) || fx.FixtureImage.Bytes <= 0 {
		return fmt.Errorf("%s fixture image hash invalid", fx.CaseID)
	}
	if fx.GoldenJSON.SHA256 != goldenJSONSHA || fx.GoldenJSON.Bytes != goldenJSONBytes {
		return fmt.Errorf("%s golden json binding mismatch", fx.CaseID)
	}
	if !isHex64(fx.ChatTextSHA256) {
		return fmt.Errorf("%s chat_text_sha256 invalid", fx.CaseID)
	}
	if fx.ExpectedDecodeNextTokenID != expectedTop1ID {
		return fmt.Errorf("%s expected_top1=%d want %d", fx.CaseID, fx.ExpectedDecodeNextTokenID, expectedTop1ID)
	}
	if fx.GoldenInputTokens <= 0 || fx.GoldenImageTokens <= 0 || fx.GoldenVisualTokens <= 0 ||
		fx.GoldenImageTokens != fx.GoldenVisualTokens || fx.GoldenInputTokens <= fx.GoldenImageTokens {
		return fmt.Errorf("%s golden token metadata invalid", fx.CaseID)
	}
	if fx.InputTokens <= 0 || fx.ImageTokens <= 0 || fx.VisualTokens <= 0 ||
		fx.ImageTokens != fx.VisualTokens || fx.InputTokens <= fx.ImageTokens {
		return fmt.Errorf("%s runtime token metadata invalid", fx.CaseID)
	}
	if fx.CaseID == "blank_empty_320x192" {
		if fx.GoldenInputTokens != 112 || fx.GoldenImageTokens != 77 || fx.GoldenVisualTokens != 77 ||
			fx.InputTokens != 95 || fx.ImageTokens != 60 || fx.VisualTokens != 60 {
			return errors.New("blank_empty_320x192 golden/runtime token counts mismatch")
		}
	} else if fx.GoldenInputTokens != fx.InputTokens || fx.GoldenImageTokens != fx.ImageTokens || fx.GoldenVisualTokens != fx.VisualTokens {
		return fmt.Errorf("%s runtime token counts differ from golden without documented reason", fx.CaseID)
	}
	switch fx.CaseID {
	case "multi_5obj_480x480":
		if fx.FixtureImage.SHA256 != "4178b1726772e1d9821888cefa7e07afe96e8bbe214937917456a9b3c48233b6" || fx.FixtureImage.Bytes != 3409 || fx.ChatTextSHA256 != "61e5a9a485dc1535cc5cbe29ad8da8fd7db4ff0d768843a3c2628285855ca477" ||
			fx.InputTokens != 260 || fx.ImageTokens != 225 || fx.VisualTokens != 225 {
			return errors.New("multi_5obj_480x480 fixture constants mismatch")
		}
	case "blank_empty_320x192":
		if fx.FixtureImage.SHA256 != "4299af5957882f6ebe16ca94ed5121fc8017c932d067ed9a1774ed08537696ab" {
			return errors.New("blank_empty_320x192 fixture image hash mismatch")
		}
	}
	return nil
}

func validateSemantics(rep *report) error {
	if rep.Schema != reportSchema || rep.ReportType != reportType || rep.RunnerPrefix != runnerPrefix {
		return errors.New("schema/report_type/runner_prefix mismatch")
	}
	if _, err := time.Parse(time.RFC3339, rep.GeneratedAt); err != nil {
		return fmt.Errorf("generated_at not RFC3339: %w", err)
	}
	for _, needle := range []string{"Windows x64 host", "published", "v3", "Phase 47", "v4", "all 9 M1 generate golden cases", "blank_empty_320x192", "min_pixels=16384", "greedy-argmax", "diagnostic", "EmbedOnGPU", "fixed-vision/embedding", "no production default change"} {
		if !strings.Contains(rep.Method, needle) {
			return fmt.Errorf("method missing %q", needle)
		}
	}
	if rep.Host.OS != "windows" || rep.Host.Arch != "amd64" || rep.Host.LogicalCPUs != 24 || !strings.HasPrefix(rep.Host.GoVersion, "go") ||
		rep.Host.GPUName != "NVIDIA GeForce RTX 4070 Ti" || rep.Host.GPUTotalMemoryMiB != 12282 || rep.Host.GPUDriverVersion != "621.47" {
		return errors.New("host metadata mismatch")
	}
	c := rep.Config
	if c.ModelFamily != modelFamily || c.ModelRevision != modelRevision || c.WeightsSHA256 != weightsSHA256 ||
		c.Variant != variant || c.Precision != variant || c.PublishedGraphVersion != publishedGraph || c.CandidateGraphVersion != candidateGraph ||
		c.PublishedActiveVariant != "fp32" || c.CandidateActiveVariant != "fp16" ||
		!sameStrings(c.CaseIDs, expectedCaseIDs) || c.ExpectedTop1ID != expectedTop1ID ||
		!sameInts(c.ExpectedKVLayers, []int{0, 13, 27}) || c.ExpectedKVHeads != expectedKVHeads || c.ExpectedHeadDim != expectedHeadDim ||
		c.ExpectedHiddenSize != hiddenLen || c.SingleChunkTokens != singleChunkTokens || c.MaxNewTokens != 1 {
		return errors.New("config evidence mismatch")
	}
	if len(rep.Fixtures) != len(expectedCaseIDs) {
		return fmt.Errorf("fixtures count=%d want %d", len(rep.Fixtures), len(expectedCaseIDs))
	}
	fixtureByCase := map[string]fixtureEvidence{}
	for i, fx := range rep.Fixtures {
		if fx.CaseID != expectedCaseIDs[i] {
			return fmt.Errorf("fixture[%d] case_id=%q want %q", i, fx.CaseID, expectedCaseIDs[i])
		}
		if err := validateFixture(fx); err != nil {
			return err
		}
		fixtureByCase[fx.CaseID] = fx
	}
	if err := checkArtifact("published_artifact", rep.PublishedArtifact, "published_2b_v3", "models/vlm/wevisone-vl-2b-onnx",
		publishedManifestSHA, publishedManifestB, publishedGraph, "fp32", variant, publishedDecoderSHA, publishedDecoderB, publishedDataSHA, publishedDataB); err != nil {
		return err
	}
	if err := checkArtifact("candidate_artifact", rep.CandidateArtifact, "candidate_2b_v4", "../_vlm_m47/2b-v4",
		candidateManifestSHA, candidateManifestB, candidateGraph, "fp16", variant, candidateDecoderSHA, candidateDecoderB, publishedDataSHA, publishedDataB); err != nil {
		return err
	}
	ce := rep.ConversionEvidence
	if ce.RecordSHA256 != conversionRecordSHA || ce.RecordBytes != conversionRecordB ||
		ce.Schema != "m47-dynamic-kv-graph-conversion-v1" || ce.Variant != variant ||
		ce.GraphContractVersionIn != publishedGraph || ce.GraphContractVersionOut != candidateGraph ||
		ce.SourceManifestSHA256 != publishedManifestSHA || ce.SourceManifestBytes != publishedManifestB ||
		ce.OutputManifestSHA256 != candidateManifestSHA || ce.OutputManifestBytes != candidateManifestB ||
		ce.SourceDecoderSHA256 != publishedDecoderSHA || ce.SourceDecoderBytes != publishedDecoderB ||
		ce.OutputDecoderSHA256 != candidateDecoderSHA || ce.OutputDecoderBytes != candidateDecoderB ||
		ce.DecoderDataRel != "fp16/decoder.onnx.data" || ce.DecoderDataSHA256 != publishedDataSHA || ce.DecoderDataBytes != publishedDataB ||
		ce.OutputScatterNDNodes != 0 || ce.OutputDynamicKVConcatNodes != 56 || ce.ConcatAxis != 2 ||
		ce.PublishedArtifactModified || ce.Transformation != transformationText {
		return errors.New("conversion evidence mismatch")
	}
	if len(rep.RuntimeSources) != len(expectedRuntimeSourceKeys) {
		return fmt.Errorf("runtime_sources count=%d want %d", len(rep.RuntimeSources), len(expectedRuntimeSourceKeys))
	}
	for _, key := range expectedRuntimeSourceKeys {
		fh, ok := rep.RuntimeSources[key]
		if !ok || !isHex64(fh.SHA256) || fh.Bytes <= 0 {
			return fmt.Errorf("runtime_sources missing/invalid %s", key)
		}
	}
	if len(rep.Runs) != len(expectedRunIDs) {
		return fmt.Errorf("runs count=%d want %d", len(rep.Runs), len(expectedRunIDs))
	}
	for i, rr := range rep.Runs {
		if rr.ID != expectedRunIDs[i] {
			return fmt.Errorf("run[%d] id=%q want %q", i, rr.ID, expectedRunIDs[i])
		}
		fx, ok := fixtureByCase[rr.CaseID]
		if !ok {
			return fmt.Errorf("run %s unknown case_id %q", rr.ID, rr.CaseID)
		}
		if err := validateRun(rr, fx); err != nil {
			return fmt.Errorf("run %s: %w", rr.ID, err)
		}
	}
	if len(rep.Comparisons) != len(expectedComparisonIDs) {
		return fmt.Errorf("comparisons count=%d want %d", len(rep.Comparisons), len(expectedComparisonIDs))
	}
	comparisonByID := map[string]comparisonRecord{}
	runByID := map[string]runRecord{}
	for _, rr := range rep.Runs {
		runByID[rr.ID] = rr
	}
	for i, cc := range rep.Comparisons {
		if cc.ID != expectedComparisonIDs[i] {
			return fmt.Errorf("comparison[%d] id=%q want %q", i, cc.ID, expectedComparisonIDs[i])
		}
		if err := validateComparison(cc, runByID, fixtureByCase); err != nil {
			return fmt.Errorf("comparison %s: %w", cc.ID, err)
		}
		comparisonByID[cc.ID] = cc
	}
	if err := validateAnalysis(rep, fixtureByCase, runByID, comparisonByID); err != nil {
		return err
	}
	if len(rep.GateChecks) != len(expectedGateIDs) {
		return fmt.Errorf("gate_checks count=%d want %d", len(rep.GateChecks), len(expectedGateIDs))
	}
	failed := []string{}
	for i, g := range rep.GateChecks {
		if g.ID != expectedGateIDs[i] {
			return fmt.Errorf("gate[%d] id=%q want %q", i, g.ID, expectedGateIDs[i])
		}
		if strings.TrimSpace(g.Detail) == "" {
			return fmt.Errorf("gate %s empty detail", g.ID)
		}
		if !g.Passed {
			failed = append(failed, g.ID)
		}
	}
	if rep.GateAllPassed != (len(failed) == 0) {
		return fmt.Errorf("gate_all_passed=%v but failed gates=%v", rep.GateAllPassed, failed)
	}
	if rep.GateAllPassed != frozenGateAll {
		return fmt.Errorf("gate_all_passed=%v want frozen %v", rep.GateAllPassed, frozenGateAll)
	}
	if frozenGateAll && len(failed) != 0 {
		return fmt.Errorf("frozen all-pass report has failed gates %v", failed)
	}
	if rep.Recommended || rep.Adopted || rep.PublishedArtifactModified || rep.ProductionDefaultChanged {
		return errors.New("recommended/adopted/published_artifact_modified/production_default_changed must all be false")
	}
	if rep.AdoptionStatus != adoptionStatus {
		return fmt.Errorf("adoption_status=%q want %q", rep.AdoptionStatus, adoptionStatus)
	}
	if len(rep.Limitations) != 8 {
		return fmt.Errorf("limitations count=%d want 8", len(rep.Limitations))
	}
	for i, s := range rep.Limitations {
		if strings.TrimSpace(s) == "" {
			return fmt.Errorf("limitation[%d] empty", i)
		}
	}
	return nil
}

func validateSummary(s tensorSummary, wantLen int, label string) error {
	if !s.Finite || s.Length != wantLen || !isHex64(s.SHA256) || !finite64(s.AbsMax) || !finite64(s.MeanAbs) || s.AbsMax < 0 || s.MeanAbs < 0 {
		return fmt.Errorf("%s summary invalid", label)
	}
	return nil
}

func validateDiff(ds diffSummary, label string) error {
	if !finite64(ds.MaxAbsDiff) || !finite64(ds.MeanAbsDiff) || !finite64(ds.Cosine) || ds.MaxAbsDiff < 0 || ds.MeanAbsDiff < 0 {
		return fmt.Errorf("%s diff non-finite/negative", label)
	}
	if ds.Cosine < -1.000001 || ds.Cosine > 1.000001 {
		return fmt.Errorf("%s cosine out of range", label)
	}
	if ds.Exact && (ds.MaxAbsDiff != 0 || ds.MeanAbsDiff != 0) {
		return fmt.Errorf("%s exact but max/mean nonzero", label)
	}
	if !ds.Exact && ds.MaxAbsDiff == 0 && ds.MeanAbsDiff == 0 {
		return fmt.Errorf("%s non-exact but max/mean zero", label)
	}
	return nil
}

func runIDFor(caseID, contract, provider string, embedGPU bool) string {
	if provider == "cuda" {
		if embedGPU {
			return caseID + "_" + contract + "_cuda_single_egpu"
		}
		return caseID + "_" + contract + "_cuda_single_ecpu"
	}
	return caseID + "_" + contract + "_cpu_single"
}

func validateRun(rr runRecord, fx fixtureEvidence) error {
	if rr.CaseID != fx.CaseID {
		return fmt.Errorf("case_id=%q want %q", rr.CaseID, fx.CaseID)
	}
	contract := "v3"
	if strings.Contains(rr.ID, "_v4_") {
		contract = "v4"
	}
	provider := "cpu"
	if strings.Contains(rr.ID, "_cuda_") {
		provider = "cuda"
	}
	wantEmbedGPU := strings.HasSuffix(rr.ID, "_egpu")
	injectedVision := strings.HasSuffix(rr.ID, "_v3_cpu_vision_cuda")
	baseID := runIDFor(fx.CaseID, contract, provider, wantEmbedGPU)
	if injectedVision {
		baseID = fx.CaseID + "_v3_cpu_vision_cuda"
	}
	if rr.ID != baseID || rr.Contract != contract || rr.Provider != provider {
		return fmt.Errorf("id/contract/provider=%q/%q/%q inconsistency", rr.ID, rr.Contract, rr.Provider)
	}
	if injectedVision && (contract != "v3" || provider != "cpu" || wantEmbedGPU) {
		return errors.New("injected vision run must be v3 cpu single")
	}
	wantPolicy := "cpu_only"
	wantGraph := "3"
	if provider == "cuda" {
		wantPolicy = "require_gpu"
	}
	if contract == "v4" {
		wantGraph = "4"
	}
	if rr.PrefillChunkTokens != singleChunkTokens || rr.MaxNewTokens != 1 || rr.PrefillChunks != 1 || len(rr.Chunks) != 1 {
		return errors.New("single-chunk/max-new contract mismatch")
	}
	if rr.EmbedOnGPU != wantEmbedGPU {
		return fmt.Errorf("embed_on_gpu=%v want %v", rr.EmbedOnGPU, wantEmbedGPU)
	}
	wantVisionSource := "computed"
	if injectedVision {
		wantVisionSource = "injected:" + fx.CaseID + "_v3_cuda_single_ecpu"
	}
	if rr.VisionSource != wantVisionSource || rr.VisionInjected != injectedVision ||
		rr.EmbeddingSource != "computed" || rr.EmbeddingInjected {
		return fmt.Errorf("vision/embedding provenance mismatch: %q/%v/%q/%v", rr.VisionSource, rr.VisionInjected, rr.EmbeddingSource, rr.EmbeddingInjected)
	}
	wantEmbedProvider := "cpu"
	if provider == "cuda" && wantEmbedGPU {
		wantEmbedProvider = "cuda"
	}
	if rr.Policy != wantPolicy || rr.Execution.Policy != wantPolicy || rr.Execution.Provider != rr.Provider ||
		rr.Execution.ORTReportedVersion != "1.32.0" ||
		rr.Execution.CUDAInitialized != (provider == "cuda") || rr.Execution.StrictEP != (provider == "cuda") ||
		rr.Execution.VisionProvider != provider || rr.Execution.DecoderProvider != provider ||
		rr.Execution.EmbedProvider != wantEmbedProvider || rr.Execution.MaskProvider != "cpu" ||
		rr.Execution.GraphContractVersion != wantGraph || rr.Execution.Variant != variant || rr.Execution.ActivationDType != "float16" {
		return errors.New("execution info mismatch")
	}
	if rr.PromptTokens != fx.InputTokens || rr.ImageTokens != fx.ImageTokens {
		return fmt.Errorf("tokens=%d/%d want %d/%d", rr.PromptTokens, rr.ImageTokens, fx.InputTokens, fx.ImageTokens)
	}
	if rr.KVStorageLen != fx.InputTokens || !sameInts(rr.AttentionMaskLengths, []int{fx.InputTokens}) {
		return fmt.Errorf("kv_storage=%d mask=%v want %d/[%d]", rr.KVStorageLen, rr.AttentionMaskLengths, fx.InputTokens, fx.InputTokens)
	}
	if !finite64(rr.PrefillMS) || rr.PrefillMS <= 0 {
		return fmt.Errorf("prefill_ms=%v", rr.PrefillMS)
	}
	visionLen := fx.ImageTokens * hiddenLen
	if !rr.VisionFinite || validateSummary(rr.VisionFeatures, visionLen, "vision_features") != nil {
		return errors.New("vision_features summary invalid")
	}
	if len(rr.VisionDeepstack) != expectedKVLayersNum {
		return errors.New("vision_deepstack count != 3")
	}
	for i, ds := range rr.VisionDeepstack {
		if err := validateSummary(ds, visionLen, fmt.Sprintf("vision_deepstack[%d]", i)); err != nil {
			return err
		}
	}
	if err := validateSummary(rr.Embeddings, fx.InputTokens*hiddenLen, "embeddings"); err != nil {
		return err
	}
	if err := validateSummary(rr.Logits, logitsLen, "logits"); err != nil {
		return err
	}
	if err := validateSummary(rr.Hidden, hiddenLen, "hidden"); err != nil {
		return err
	}
	if rr.LogitsTop1ID != expectedTop1ID || !finite64(rr.LogitsTop1Value) {
		return errors.New("logits top1 invalid")
	}
	kvLen := expectedKVHeads * fx.InputTokens * expectedHeadDim
	layers := []int{0, 13, 27}
	validateKV := func(kv []kvSummary, label string) error {
		if len(kv) != 2*expectedKVLayersNum {
			return fmt.Errorf("%s kv count=%d want 6", label, len(kv))
		}
		for i, k := range kv {
			layer := layers[i/2]
			kind := "key"
			if i%2 == 1 {
				kind = "value"
			}
			wantName := fmt.Sprintf("present_key_values.%d.%s", layer, kind)
			if k.Name != wantName || k.Layer != layer || k.Kind != kind ||
				k.Shape != [3]int{expectedKVHeads, fx.InputTokens, expectedHeadDim} ||
				k.Length != kvLen || !k.Finite || !isHex64(k.SHA256) || !finite64(k.AbsMax) || !finite64(k.MeanAbs) {
				return fmt.Errorf("%s kv[%d] invalid", label, i)
			}
		}
		return nil
	}
	if err := validateKV(rr.KV, "run"); err != nil {
		return err
	}
	ch := rr.Chunks[0]
	if ch.Index != 0 || ch.Start != 0 || ch.End != fx.InputTokens || ch.PastLen != 0 || ch.MaskLen != fx.InputTokens {
		return errors.New("chunk[0] range/mask invalid")
	}
	if err := validateSummary(ch.Embeddings, fx.InputTokens*hiddenLen, "chunk[0].embeddings"); err != nil {
		return err
	}
	if err := validateSummary(ch.Logits, logitsLen, "chunk[0].logits"); err != nil {
		return err
	}
	if err := validateSummary(ch.Hidden, hiddenLen, "chunk[0].hidden"); err != nil {
		return err
	}
	if ch.LogitsTop1ID < 0 || ch.LogitsTop1ID >= logitsLen || !finite64(ch.LogitsTop1Value) {
		return errors.New("chunk[0] top1 invalid")
	}
	if err := validateKV(ch.KV, "chunk[0]"); err != nil {
		return err
	}
	return nil
}

func allKVExact(kv []kvDiff) bool {
	if len(kv) == 0 {
		return false
	}
	for _, k := range kv {
		if !k.Exact {
			return false
		}
	}
	return true
}

func comparisonFullyExact(c comparisonRecord) bool {
	return c.Logits.Exact && c.Hidden.Exact && c.Embeddings.Exact && c.VisionFeatures.Exact &&
		c.VisionDeepstackEq[0] && c.VisionDeepstackEq[1] && c.VisionDeepstackEq[2] &&
		allKVExact(c.KV) && c.ChunkOutputsExact
}

func validateLogitsDiff(lg logitsDiff) error {
	if lg.Exact && (lg.MaxAbsDiff != 0 || lg.MeanAbsDiff != 0) || lg.Top1Equal != (lg.Top1A == lg.Top1B) ||
		!finite64(lg.MaxAbsDiff) || !finite64(lg.MeanAbsDiff) || !finite64(lg.Cosine) ||
		!finite64(lg.Top1ValueA) || !finite64(lg.Top1ValueB) || lg.MaxAbsDiff < 0 || lg.MeanAbsDiff < 0 {
		return errors.New("logits diff inconsistent")
	}
	if !lg.Exact && lg.MaxAbsDiff == 0 && lg.MeanAbsDiff == 0 {
		return errors.New("logits non-exact with zero diffs")
	}
	if lg.Cosine < -1.000001 || lg.Cosine > 1.000001 {
		return errors.New("logits cosine out of range")
	}
	if lg.Top1A != expectedTop1ID || lg.Top1B != expectedTop1ID || !lg.Top1Equal {
		return errors.New("logits diff top1 mismatch")
	}
	return nil
}

func validateComparison(cc comparisonRecord, runs map[string]runRecord, fixtures map[string]fixtureEvidence) error {
	var caseID, wantCategory, wantA, wantB string
	prefixes := []struct {
		prefix   string
		category string
	}{
		{"total_provider_", "provider_decomposition"},
		{"contract_cuda_", "graph_contract"},
		{"contract_cpu_", "graph_contract"},
		{"embed_v3_", "embed_placement"},
		{"embed_v4_", "embed_placement"},
		{"decoder_fixed_vision_", "provider_decomposition"},
	}
	for _, p := range prefixes {
		if strings.HasPrefix(cc.ID, p.prefix) {
			caseID = strings.TrimPrefix(cc.ID, p.prefix)
			wantCategory = p.category
			break
		}
	}
	if caseID == "" {
		return errors.New("unknown comparison id prefix")
	}
	if _, ok := fixtures[caseID]; !ok {
		return fmt.Errorf("unknown case %q", caseID)
	}
	switch {
	case strings.HasPrefix(cc.ID, "total_provider_"):
		wantA, wantB = runIDFor(caseID, "v3", "cpu", false), runIDFor(caseID, "v3", "cuda", false)
	case strings.HasPrefix(cc.ID, "contract_cuda_"):
		wantA, wantB = runIDFor(caseID, "v3", "cuda", false), runIDFor(caseID, "v4", "cuda", false)
	case strings.HasPrefix(cc.ID, "contract_cpu_"):
		wantA, wantB = runIDFor(caseID, "v3", "cpu", false), runIDFor(caseID, "v4", "cpu", false)
	case strings.HasPrefix(cc.ID, "embed_v3_"):
		wantA, wantB = runIDFor(caseID, "v3", "cuda", false), runIDFor(caseID, "v3", "cuda", true)
	case strings.HasPrefix(cc.ID, "embed_v4_"):
		wantA, wantB = runIDFor(caseID, "v4", "cuda", false), runIDFor(caseID, "v4", "cuda", true)
	case strings.HasPrefix(cc.ID, "decoder_fixed_vision_"):
		wantA, wantB = caseID+"_v3_cpu_vision_cuda", runIDFor(caseID, "v3", "cuda", false)
	}
	if cc.Category != wantCategory || cc.A != wantA || cc.B != wantB || cc.A == cc.B {
		return fmt.Errorf("category/a/b=%q/%q/%q want %q/%q/%q", cc.Category, cc.A, cc.B, wantCategory, wantA, wantB)
	}
	for _, id := range []string{cc.A, cc.B} {
		if _, ok := runs[id]; !ok {
			return fmt.Errorf("references unknown run %q", id)
		}
	}
	if err := validateLogitsDiff(cc.Logits); err != nil {
		return err
	}
	if err := validateDiff(cc.Hidden, "hidden"); err != nil {
		return err
	}
	if err := validateDiff(cc.Embeddings, "embeddings"); err != nil {
		return err
	}
	if err := validateDiff(cc.VisionFeatures, "vision_features"); err != nil {
		return err
	}
	if len(cc.KV) != 2*expectedKVLayersNum {
		return fmt.Errorf("kv diffs count=%d want 6", len(cc.KV))
	}
	layers := []int{0, 13, 27}
	for i, k := range cc.KV {
		layer := layers[i/2]
		kind := "key"
		if i%2 == 1 {
			kind = "value"
		}
		wantName := fmt.Sprintf("present_key_values.%d.%s", layer, kind)
		if k.Name != wantName || k.Layer != layer || k.Kind != kind || !finite64(k.MaxAbsDiff) || !finite64(k.MeanAbsDiff) || k.MaxAbsDiff < 0 || k.MeanAbsDiff < 0 {
			return fmt.Errorf("kv diff[%d] invalid", i)
		}
		if k.Exact && (k.MaxAbsDiff != 0 || k.MeanAbsDiff != 0) {
			return fmt.Errorf("kv diff[%d] exact with nonzero diff", i)
		}
		if !k.Exact && k.MaxAbsDiff == 0 && k.MeanAbsDiff == 0 {
			return fmt.Errorf("kv diff[%d] non-exact with zero diff", i)
		}
	}
	wantChunkExact := cc.Logits.Exact && cc.Hidden.Exact && cc.Embeddings.Exact && allKVExact(cc.KV)
	if cc.ChunkOutputsExact != wantChunkExact {
		return fmt.Errorf("chunk_outputs_exact=%v want %v", cc.ChunkOutputsExact, wantChunkExact)
	}
	return nil
}

func validateAnalysis(rep *report, fixtures map[string]fixtureEvidence, runs map[string]runRecord, comps map[string]comparisonRecord) error {
	if len(rep.Analysis.CaseRows) != len(expectedCaseIDs) {
		return fmt.Errorf("case_rows count=%d want %d", len(rep.Analysis.CaseRows), len(expectedCaseIDs))
	}
	matrix := matrixSummary{
		CaseCount: len(expectedCaseIDs), RunCount: len(expectedRunIDs), ComparisonCount: len(expectedComparisonIDs),
		ExpectedTop1ID: expectedTop1ID, TotalProviderLogitsMinCosine: 1, TotalProviderVisionMinCosine: 1,
		ContractCPULogitsMinCosine: 1, DecoderFixedVisionLogitsMinCosine: 1,
	}
	for i, caseID := range expectedCaseIDs {
		fx, ok := fixtures[caseID]
		if !ok {
			return fmt.Errorf("analysis missing fixture %s", caseID)
		}
		row := rep.Analysis.CaseRows[i]
		if row.CaseID != caseID {
			return fmt.Errorf("case_row[%d] case_id=%q want %q", i, row.CaseID, caseID)
		}
		rt := comps["total_provider_"+caseID]
		rcc := comps["contract_cuda_"+caseID]
		rcp := comps["contract_cpu_"+caseID]
		rev3 := comps["embed_v3_"+caseID]
		rev4 := comps["embed_v4_"+caseID]
		rdec := comps["decoder_fixed_vision_"+caseID]
		v3cpu := runs[runIDFor(caseID, "v3", "cpu", false)]
		v4cpu := runs[runIDFor(caseID, "v4", "cpu", false)]
		v3cuda := runs[runIDFor(caseID, "v3", "cuda", false)]
		v4cuda := runs[runIDFor(caseID, "v4", "cuda", false)]
		topAll := true
		for _, id := range []string{
			runIDFor(caseID, "v3", "cpu", false), runIDFor(caseID, "v4", "cpu", false),
			runIDFor(caseID, "v3", "cuda", false), runIDFor(caseID, "v4", "cuda", false),
			runIDFor(caseID, "v3", "cuda", true), runIDFor(caseID, "v4", "cuda", true),
			caseID + "_v3_cpu_vision_cuda",
		} {
			if runs[id].LogitsTop1ID != fx.ExpectedDecodeNextTokenID {
				topAll = false
			}
		}
		decVisionExact := rdec.VisionFeatures.Exact && rdec.VisionDeepstackEq[0] && rdec.VisionDeepstackEq[1] && rdec.VisionDeepstackEq[2]
		decKVExact := allKVExact(rdec.KV)
		want := caseRow{
			CaseID: caseID, PromptTokens: fx.InputTokens, ImageTokens: fx.ImageTokens, VisualTokens: fx.VisualTokens,
			ExpectedTop1ID: fx.ExpectedDecodeNextTokenID, Top1AllMatch: topAll,
			TotalProviderLogitsMaxAbsDiff: rt.Logits.MaxAbsDiff, TotalProviderLogitsCosine: rt.Logits.Cosine,
			TotalProviderVisionMaxAbsDiff: rt.VisionFeatures.MaxAbsDiff,
			TotalProviderEmbeddingsExact:  rt.Embeddings.Exact, TotalProviderLogitsExact: rt.Logits.Exact,
			ContractCUDALogitsExact: comparisonFullyExact(rcc), ContractCPULogitsExact: rcp.Logits.Exact,
			ContractCPULogitsMaxAbsDiff: rcp.Logits.MaxAbsDiff, ContractCPULogitsCosine: rcp.Logits.Cosine,
			ContractCPUTop1Equal: rcp.Logits.Top1Equal,
			EmbedV3Exact:         comparisonFullyExact(rev3), EmbedV4Exact: comparisonFullyExact(rev4),
			DecoderFixedVisionLogitsExact: rdec.Logits.Exact, DecoderFixedVisionLogitsMaxAbsDiff: rdec.Logits.MaxAbsDiff,
			DecoderFixedVisionLogitsCosine: rdec.Logits.Cosine, DecoderFixedVisionTop1Equal: rdec.Logits.Top1Equal,
			DecoderFixedVisionEmbeddingsExact: rdec.Embeddings.Exact, DecoderFixedVisionVisionExact: decVisionExact,
			DecoderFixedVisionKVExact: decKVExact,
			V3CPUTop1ID:               v3cpu.LogitsTop1ID, V3CUDATop1ID: v3cuda.LogitsTop1ID,
			V4CPUTop1ID: v4cpu.LogitsTop1ID, V4CUDATop1ID: v4cuda.LogitsTop1ID,
		}
		if row != want {
			return fmt.Errorf("case_row %s inconsistent with comparisons/runs/fixtures", caseID)
		}
		if topAll {
			matrix.Top1AllMatchCases++
		}
		if rt.Logits.Top1Equal {
			matrix.TotalProviderTop1EqualCases++
		}
		if !rt.Logits.Exact {
			matrix.TotalProviderLogitsNonExactCases++
		}
		if rt.Logits.MaxAbsDiff > matrix.TotalProviderLogitsMaxAbsDiff {
			matrix.TotalProviderLogitsMaxAbsDiff = rt.Logits.MaxAbsDiff
		}
		if rt.Logits.Cosine < matrix.TotalProviderLogitsMinCosine {
			matrix.TotalProviderLogitsMinCosine = rt.Logits.Cosine
		}
		if !rt.VisionFeatures.Exact {
			matrix.TotalProviderVisionNonExactCases++
		}
		if rt.VisionFeatures.MaxAbsDiff > matrix.TotalProviderVisionMaxAbsDiff {
			matrix.TotalProviderVisionMaxAbsDiff = rt.VisionFeatures.MaxAbsDiff
		}
		if rt.VisionFeatures.Cosine < matrix.TotalProviderVisionMinCosine {
			matrix.TotalProviderVisionMinCosine = rt.VisionFeatures.Cosine
		}
		if !rt.Embeddings.Exact {
			matrix.TotalProviderEmbeddingsNonExactCases++
		}
		if comparisonFullyExact(rcc) {
			matrix.ContractCUDALogitsExactCases++
		}
		if !rcp.Logits.Exact {
			matrix.ContractCPULogitsNonExactCases++
		}
		if rcp.Logits.Top1Equal {
			matrix.ContractCPUTop1EqualCases++
		}
		if rcp.Logits.MaxAbsDiff > matrix.ContractCPULogitsMaxAbsDiff {
			matrix.ContractCPULogitsMaxAbsDiff = rcp.Logits.MaxAbsDiff
		}
		if rcp.Logits.Cosine < matrix.ContractCPULogitsMinCosine {
			matrix.ContractCPULogitsMinCosine = rcp.Logits.Cosine
		}
		if comparisonFullyExact(rev3) {
			matrix.EmbedV3PlacementExactCases++
		}
		if comparisonFullyExact(rev4) {
			matrix.EmbedV4PlacementExactCases++
		}
		if !rdec.Logits.Exact {
			matrix.DecoderFixedVisionLogitsNonExactCases++
		}
		if rdec.Logits.Top1Equal {
			matrix.DecoderFixedVisionTop1EqualCases++
		}
		if rdec.Logits.MaxAbsDiff > matrix.DecoderFixedVisionLogitsMaxAbsDiff {
			matrix.DecoderFixedVisionLogitsMaxAbsDiff = rdec.Logits.MaxAbsDiff
		}
		if rdec.Logits.Cosine < matrix.DecoderFixedVisionLogitsMinCosine {
			matrix.DecoderFixedVisionLogitsMinCosine = rdec.Logits.Cosine
		}
		if rdec.Embeddings.Exact {
			matrix.DecoderFixedVisionEmbeddingsExactCases++
		}
		if decVisionExact {
			matrix.DecoderFixedVisionVisionExactCases++
		}
		if !decKVExact {
			matrix.DecoderFixedVisionKVNonExactCases++
		}
	}
	for _, rr := range rep.Runs {
		switch rr.Execution.EmbedProvider {
		case "cpu":
			matrix.CPUEmbedProviderRunCount++
		case "cuda":
			matrix.CUDAEmbedProviderRunCount++
		}
	}
	if rep.Analysis.Matrix != matrix {
		return fmt.Errorf("analysis matrix=%+v want %+v", rep.Analysis.Matrix, matrix)
	}
	return nil
}

func validateRuntimeSources(rep *report, repoRoot string) error {
	if repoRoot == "" {
		return errors.New("repo-root is required to verify runtime_sources")
	}
	for key, want := range rep.RuntimeSources {
		got, err := sha256File(filepath.Join(repoRoot, filepath.FromSlash(key)))
		if err != nil {
			return fmt.Errorf("runtime source %s: %w", key, err)
		}
		if got != want {
			return fmt.Errorf("runtime source %s sha/bytes=%s/%d want %s/%d", key, got.SHA256, got.Bytes, want.SHA256, want.Bytes)
		}
	}
	return nil
}

func validateSourceManifest(path, repoRoot string) (map[string]fileHash, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if bytes.Contains(raw, []byte("\r")) {
		return nil, errors.New("source manifest contains CR")
	}
	if len(raw) == 0 || raw[len(raw)-1] != '\n' {
		return nil, errors.New("source manifest must end with newline")
	}
	lines := strings.Split(strings.TrimSuffix(string(raw), "\n"), "\n")
	if len(lines) < 5 {
		return nil, errors.New("source manifest too short")
	}
	wantHeaders := []string{
		"# schema " + sourceManifestSchema,
		"# roots " + sourceManifestRoots,
		"# suffixes " + sourceManifestSuffixes,
		fmt.Sprintf("# aggregate_sha256 %s", sourceManifestAgg),
		fmt.Sprintf("# files %d lines %d", sourceManifestFiles, sourceManifestLines),
	}
	for i, want := range wantHeaders {
		if lines[i] != want {
			return nil, fmt.Errorf("header[%d]=%q want %q", i, lines[i], want)
		}
	}
	entries := lines[5:]
	if len(entries) != sourceManifestFiles {
		return nil, fmt.Errorf("entries=%d want %d", len(entries), sourceManifestFiles)
	}
	roots := strings.Split(sourceManifestRoots, ",")
	allowedRoot := func(p string) bool {
		for _, r := range roots {
			if p == r || strings.HasPrefix(p, r+"/") {
				return true
			}
		}
		return false
	}
	seen := map[string]bool{}
	prev := ""
	hashes := make([]string, 0, len(entries))
	totalLines := 0
	out := map[string]fileHash{}
	for i, line := range entries {
		if !strings.Contains(line, "  ") {
			return nil, fmt.Errorf("entry[%d] malformed", i)
		}
		parts := strings.SplitN(line, "  ", 2)
		if len(parts) != 2 || !isHex64(parts[0]) || parts[1] == "" {
			return nil, fmt.Errorf("entry[%d] malformed", i)
		}
		digest, p := parts[0], parts[1]
		if strings.Contains(p, "\\") || !allowedRoot(p) || seen[p] || p < prev {
			return nil, fmt.Errorf("entry[%d] path=%q violates sort/unique/root rules", i, p)
		}
		if !strings.HasSuffix(p, ".go") && !strings.HasSuffix(p, ".py") {
			return nil, fmt.Errorf("entry[%d] suffix not allowed: %s", i, p)
		}
		for _, part := range strings.Split(p, "/") {
			if part == "multifixturecheck" {
				return nil, fmt.Errorf("entry[%d] includes self checker path %s", i, p)
			}
		}
		if repoRoot == "" {
			return nil, errors.New("repo-root required for source manifest verification")
		}
		content, err := os.ReadFile(filepath.Join(repoRoot, filepath.FromSlash(p)))
		if err != nil {
			return nil, fmt.Errorf("source manifest file %s: %w", p, err)
		}
		if got := sha256Bytes(content); got != digest {
			return nil, fmt.Errorf("source manifest %s sha=%s want %s", p, got, digest)
		}
		lineCount := 0
		if len(content) > 0 {
			lineCount = bytes.Count(content, []byte("\n"))
			if content[len(content)-1] != '\n' {
				lineCount++
			}
		}
		totalLines += lineCount
		hashes = append(hashes, digest)
		out[p] = fileHash{SHA256: digest, Bytes: int64(len(content))}
		seen[p] = true
		prev = p
	}
	if totalLines != sourceManifestLines {
		return nil, fmt.Errorf("source manifest lines=%d want %d", totalLines, sourceManifestLines)
	}
	agg := sha256Bytes([]byte(strings.Join(hashes, "\n") + "\n"))
	if agg != sourceManifestAgg {
		return nil, fmt.Errorf("source manifest aggregate=%s want %s", agg, sourceManifestAgg)
	}
	required := append([]string{"vision/vlm/benchmark_prefill_attrib.go", "tools/vlm_m53/02_hash_sources.py"}, expectedRuntimeSourceKeys...)
	for _, p := range required {
		if _, ok := out[p]; !ok {
			return nil, fmt.Errorf("source manifest missing required path %s", p)
		}
	}
	return out, nil
}

func verifyManifestBinding(rep *report, role, dir string) error {
	if dir == "" {
		return nil
	}
	ev := rep.PublishedArtifact
	wantSHA, wantB, wantGraph, wantActive, wantDecoderSHA, wantDecoderB := publishedManifestSHA, int64(publishedManifestB), publishedGraph, "fp32", publishedDecoderSHA, int64(publishedDecoderB)
	if role == "candidate" {
		ev = rep.CandidateArtifact
		wantSHA, wantB, wantGraph, wantActive, wantDecoderSHA, wantDecoderB = candidateManifestSHA, int64(candidateManifestB), candidateGraph, "fp16", candidateDecoderSHA, int64(candidateDecoderB)
	}
	manifestPath := filepath.Join(dir, "manifest.json")
	mh, err := sha256File(manifestPath)
	if err != nil {
		return err
	}
	if mh.SHA256 != wantSHA || mh.Bytes != wantB || ev.Manifest != mh {
		return fmt.Errorf("%s manifest sha/bytes mismatch", role)
	}
	raw, err := os.ReadFile(manifestPath)
	if err != nil {
		return err
	}
	var doc manifestDoc
	if err := json.Unmarshal(raw, &doc); err != nil {
		return fmt.Errorf("parse %s manifest: %w", role, err)
	}
	if doc.VLM.ModelFamily != modelFamily || doc.VLM.ModelRevision != modelRevision || doc.VLM.WeightsSHA256 != weightsSHA256 {
		return fmt.Errorf("%s manifest source metadata mismatch", role)
	}
	if doc.VLM.GraphContractVersion != wantGraph || doc.VLM.Quantization.ActiveVariant != wantActive {
		return fmt.Errorf("%s manifest graph/active mismatch", role)
	}
	vi, ok := doc.VLM.Quantization.Variants[variant]
	if !ok || !vi.Verified || vi.Profile != variant || vi.Quantized {
		return fmt.Errorf("%s manifest variant invalid", role)
	}
	providers := append([]string(nil), vi.VerifiedExecutionProviders...)
	sort.Strings(providers)
	if !sameStrings(providers, []string{"cpu", "cuda"}) {
		return fmt.Errorf("%s manifest variant providers=%v", role, providers)
	}
	paths := map[string]string{
		"decoder": "fp16/decoder.onnx", "data": "fp16/decoder.onnx.data",
		"vision": "fp16/vision.onnx", "vdata": "fp16/vision.onnx.data",
		"embed": "fp16/embed_tokens.onnx", "edata": "fp16/embed_tokens.onnx.data",
	}
	files := map[string]fileHash{}
	for key, rel := range paths {
		fh, ok := doc.VLM.Files[rel]
		if !ok {
			return fmt.Errorf("%s manifest missing %s", role, rel)
		}
		files[key] = fh
	}
	if files["decoder"].SHA256 != wantDecoderSHA || files["decoder"].Bytes != wantDecoderB ||
		files["data"].SHA256 != publishedDataSHA || files["data"].Bytes != publishedDataB ||
		files["vision"].SHA256 != publishedVisionSHA || files["vision"].Bytes != publishedVisionB ||
		files["vdata"].SHA256 != publishedVisionDataSHA || files["vdata"].Bytes != publishedVisionDataB ||
		files["embed"].SHA256 != publishedEmbedSHA || files["embed"].Bytes != publishedEmbedB ||
		files["edata"].SHA256 != publishedEmbedDataSHA || files["edata"].Bytes != publishedEmbedDataB {
		return fmt.Errorf("%s manifest file entries mismatch", role)
	}
	for _, key := range []string{"decoder", "vision", "embed"} {
		actual, err := sha256File(filepath.Join(dir, paths[key]))
		if err != nil {
			return err
		}
		if actual != files[key] {
			return fmt.Errorf("%s file %s mismatch", role, paths[key])
		}
	}
	for _, key := range []string{"data", "vdata", "edata"} {
		info, err := os.Stat(filepath.Join(dir, paths[key]))
		if err != nil {
			return err
		}
		if info.Size() != files[key].Bytes {
			return fmt.Errorf("%s data %s size mismatch", role, paths[key])
		}
	}
	if ev.Decoder != files["decoder"] || ev.DecoderData != files["data"] || ev.Vision != files["vision"] ||
		ev.VisionData != files["vdata"] || ev.Embed != files["embed"] || ev.EmbedData != files["edata"] {
		return fmt.Errorf("%s report artifact evidence differs from manifest", role)
	}
	return nil
}

func verifyConversionRecord(rep *report, path string) error {
	if path == "" {
		return nil
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	if len(raw) != conversionRecordB || sha256Bytes(raw) != conversionRecordSHA {
		return fmt.Errorf("conversion record sha/bytes=%s/%d want %s/%d", sha256Bytes(raw), len(raw), conversionRecordSHA, conversionRecordB)
	}
	var doc conversionRecordDoc
	if err := json.Unmarshal(raw, &doc); err != nil {
		return fmt.Errorf("parse conversion record: %w", err)
	}
	ce := rep.ConversionEvidence
	if doc.Schema != ce.Schema || doc.Variant != ce.Variant ||
		doc.GraphContractVersionIn != ce.GraphContractVersionIn || doc.GraphContractVersionOut != ce.GraphContractVersionOut ||
		doc.SourceManifestSHA256 != ce.SourceManifestSHA256 || doc.SourceManifestBytes != ce.SourceManifestBytes ||
		doc.OutputManifestSHA256 != ce.OutputManifestSHA256 || doc.OutputManifestBytes != ce.OutputManifestBytes ||
		doc.SourceDecoderSHA256 != ce.SourceDecoderSHA256 || doc.SourceDecoderBytes != ce.SourceDecoderBytes ||
		doc.OutputDecoderSHA256 != ce.OutputDecoderSHA256 || doc.OutputDecoderBytes != ce.OutputDecoderBytes ||
		doc.DecoderDataRel != ce.DecoderDataRel || doc.DecoderDataSHA256 != ce.DecoderDataSHA256 || doc.DecoderDataBytes != ce.DecoderDataBytes ||
		doc.OutputScatterNDNodes != ce.OutputScatterNDNodes || doc.OutputDynamicKVConcatNodes != ce.OutputDynamicKVConcatNodes ||
		doc.ConcatAxis != ce.ConcatAxis || doc.PublishedArtifactModified != ce.PublishedArtifactModified ||
		doc.Transformation != ce.Transformation {
		return errors.New("conversion record differs from report conversion_evidence")
	}
	return nil
}

func run(reportPath, expectedSHA, manifest2B, expected2BSHA, candidateManifest, expectedCandidateSHA, conversionRecord, sourceManifest, repoRoot string) error {
	raw, err := os.ReadFile(reportPath)
	if err != nil {
		return err
	}
	if expectedSHA != "" && sha256Bytes(raw) != expectedSHA {
		return fmt.Errorf("report sha256=%s want %s", sha256Bytes(raw), expectedSHA)
	}
	rep, err := validateReport(raw)
	if err != nil {
		return err
	}
	if err := validateRuntimeSources(rep, repoRoot); err != nil {
		return err
	}
	if manifest2B != "" {
		if expected2BSHA != "" && expected2BSHA != publishedManifestSHA {
			return fmt.Errorf("expected published manifest sha=%s want frozen %s", expected2BSHA, publishedManifestSHA)
		}
		if err := verifyManifestBinding(rep, "published", manifest2B); err != nil {
			return err
		}
	}
	if candidateManifest != "" {
		if expectedCandidateSHA != "" && expectedCandidateSHA != candidateManifestSHA {
			return fmt.Errorf("expected candidate manifest sha=%s want frozen %s", expectedCandidateSHA, candidateManifestSHA)
		}
		if err := verifyManifestBinding(rep, "candidate", candidateManifest); err != nil {
			return err
		}
	}
	if conversionRecord != "" {
		if err := verifyConversionRecord(rep, conversionRecord); err != nil {
			return err
		}
	}
	if sourceManifest != "" {
		entries, err := validateSourceManifest(sourceManifest, repoRoot)
		if err != nil {
			return err
		}
		for key, want := range rep.RuntimeSources {
			got, ok := entries[key]
			if !ok || got != want {
				return fmt.Errorf("runtime_sources %s not bound to source manifest", key)
			}
		}
	}
	return nil
}

func main() {
	reportPath := flag.String("report", reportPathDefault, "frozen Phase 53 report JSON")
	expectedSHA := flag.String("expected-sha256", reportSHA256, "expected report SHA-256")
	manifest2B := flag.String("manifest-2b", "", "published 2B manifest.json to bind")
	expectedManifest2BSHA := flag.String("expected-2b-manifest-sha256", "", "expected published 2B manifest SHA-256")
	candidateManifest := flag.String("candidate-manifest", "", "optional candidate 2B v4 manifest.json to bind")
	expectedCandidateSHA := flag.String("expected-candidate-manifest-sha256", "", "expected candidate manifest SHA-256")
	conversionRecord := flag.String("record-2b", "", "optional Phase 47 2B conversion record JSON to bind")
	sourceManifest := flag.String("source-manifest", "", "Phase 53 source manifest to verify")
	repoRoot := flag.String("repo-root", "", "repository root for source file re-hash verification")
	flag.Parse()
	if err := run(*reportPath, *expectedSHA, *manifest2B, *expectedManifest2BSHA, *candidateManifest, *expectedCandidateSHA, *conversionRecord, *sourceManifest, *repoRoot); err != nil {
		fmt.Fprintf(os.Stderr, "%s %v\n", checkerPrefix, err)
		os.Exit(1)
	}
	fmt.Printf("%s OK report=%s sha256=%s source_manifest=%s\n", checkerPrefix, *reportPath, reportSHA256, *sourceManifest)
}
