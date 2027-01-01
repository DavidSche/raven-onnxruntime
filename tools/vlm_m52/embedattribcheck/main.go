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
	reportSchema      = "m52-prefill-embed-attribution-report-v1"
	reportType        = "vlm_m52_prefill_embed_provider_chunk_attribution"
	runnerPrefix      = "embedattrib:"
	checkerPrefix     = "embedattribcheck:"
	reportPathDefault = "tools/vlm_m52/out/prefill-embed-attribution-report.json"

	reportSHA256 = "5d0f9a524b794e6cae3bbad8f393c1c06f88f98da1b9895348a2da19c4cc7596"
	reportBytes  = 544440

	sourceManifestSchema   = "phase52-embed-attribution-source-manifest-v1"
	sourceManifestRoots    = "vision/vlm,vision/qwen3vl,tools/vlm_m52"
	sourceManifestSuffixes = ".go,.py"
	sourceManifestAgg      = "917cef8de0413c427a6a646c4594d046d5344cb2d232b10caf888b23c9080ff0"
	sourceManifestFiles    = 79
	sourceManifestLines    = 26936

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
	fixtureSHA           = "4178b1726772e1d9821888cefa7e07afe96e8bbe214937917456a9b3c48233b6"
	fixtureBytes         = 3409
	goldenJSONSHA        = "16dd06cf8b35a63db94f93872d6180fb27b95f97d9bca548b81640efdf6af99a"
	goldenJSONBytes      = 336271
	chatTextSHA          = "61e5a9a485dc1535cc5cbe29ad8da8fd7db4ff0d768843a3c2628285855ca477"
	expectedPromptTokens = 260
	expectedImageTokens  = 225
	expectedTop1ID       = 152670
	expectedKVLogicalLen = 260
	expectedKVLayersNum  = 3
	expectedKVHeads      = 8
	expectedHeadDim      = 128
	expectedKVLen        = 266240
	visionFeatureLen     = 225 * 2048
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
  "schema": "m52-prefill-embed-attribution-report-v1",
  "report_type": "vlm_m52_prefill_embed_provider_chunk_attribution",
  "generated_at": "2027-01-01T09:16:50Z",
  "runner_prefix": "embedattrib:",
  "method": "Live Go vision/vlm prefill attribution diagnostics on one Windows x64 host (NVIDIA GeForce RTX 4070 Ti 12 GiB, ONNX Runtime 1.32.0) with published WeVisOne-VL-2B fp16 contract v3 and repository-external Phase 47 contract v4 candidate, golden case multi_5obj_480x480 (260 prompt tokens, 225 visual tokens), greedy-argmax top-1 only (no decode loop), KV observation layers [0,13,27]; embed placement isolated via Config.EmbedOnGPU=false/true and cross-fed precomputed embeddings from CUDA-engine CPU-embed and CUDA-embed runs into CPU and CUDA decoders, plus CPU/CUDA vision overrides and a fixed-vision/embedding CPU-vs-CUDA decoder comparison; chunk sizes 64/128/256 vs single chunk 8192 with per-chunk embeddings/logits/hidden/KV and chunk-KV prefix comparisons against the single-chunk baseline; fresh-engine determinism repeat; no production default change.",
  "limitations": [
    "One 2B fp16 artifact pair (published contract v3 and repository-external Phase 47 v4 candidate), one golden case (multi_5obj_480x480, 260 prompt tokens), one Windows x64 host (RTX 4070 Ti 12 GiB, ONNX Runtime 1.32.0); no 4B, source-weight, multi-GPU, or cross-platform evidence.",
    "Prefill-only diagnostics with greedy top-1 only; no decode loop, no end-to-end generation, no task-quality or production-default claim.",
    "Embed-placement numerical neutrality is established only for fp16 embed_tokens.onnx on this prompt/chunk matrix; other variants, dtypes, graphs, or input shapes are not covered.",
    "CUDA chunk sensitivity is shown for prompt length 260 and chunk sizes 64/128/256; first-chunk KV prefix comparisons localize the discrepancy boundary but do not instrument CUDA kernels and do not prove the internal kernel mechanism.",
    "Per-chunk logits/hidden are the decoder outputs exposed by BenchmarkPrefillAttribution (final position of each chunk), not token-level logits for every prompt position.",
    "prefill_ms is single-run wall time recorded by the runtime diagnostic helper for embed+decoder prefill chunks (vision tower excluded) and is not a performance benchmark.",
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
    "expected_prompt_tokens": 260,
    "expected_image_tokens": 225,
    "expected_top1_id": 152670,
    "expected_kv_layers": [
      0,
      13,
      27
    ],
    "expected_kv_heads": 8,
    "expected_head_dim": 128,
    "expected_kv_logical_len": 260,
    "expected_hidden_size": 2048,
    "single_chunk_tokens": 8192,
    "chunk_tokens_sweep": [
      64,
      128,
      256
    ]
  },
  "fixture": {
    "fixture_path": "tools/vlm_m1/fixtures/images/multi_5obj_480x480.png",
    "fixture_image": {
      "sha256": "4178b1726772e1d9821888cefa7e07afe96e8bbe214937917456a9b3c48233b6",
      "bytes": 3409
    },
    "golden_json": {
      "sha256": "16dd06cf8b35a63db94f93872d6180fb27b95f97d9bca548b81640efdf6af99a",
      "bytes": 336271
    },
    "golden_case_id": "multi_5obj_480x480",
    "chat_text_sha256": "61e5a9a485dc1535cc5cbe29ad8da8fd7db4ff0d768843a3c2628285855ca477",
    "input_tokens": 260,
    "image_tokens": 225,
    "visual_tokens": 225,
    "expected_decode_next_token_id": 152670
  },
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
    "tools/vlm_m52/embedattrib/main.go": {
      "sha256": "6e012cef8b836f51e5f2677bf9e7150e7b68c2dacead35e5c62a59a5df89ce26",
      "bytes": 94731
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
      "id": "v3_cpu_single",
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
      "prefill_ms": 7284.869,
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
      "id": "v3_cuda_single_ecpu",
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
      "prefill_ms": 66.224,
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
      "id": "v4_cpu_single",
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
      "prefill_ms": 7293.908,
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
      "id": "v4_cuda_single_ecpu",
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
      "prefill_ms": 47.446,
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
      "id": "v3_cuda_single_egpu",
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
      "prefill_ms": 58.228,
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
      "id": "v4_cuda_single_egpu",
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
      "prefill_ms": 45.681,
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
      "id": "v3_cpu_chunk64",
      "contract": "v3",
      "provider": "cpu",
      "policy": "cpu_only",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 64,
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
      "prefill_chunks": 5,
      "kv_storage_len": 260,
      "attention_mask_lengths": [
        260,
        260,
        260,
        260,
        260
      ],
      "prefill_ms": 8620.423,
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
          "end": 64,
          "past_len": 0,
          "mask_len": 260,
          "embeddings": {
            "length": 131072,
            "sha256": "1df8637d4f1c9496231e1d08a2dea06b4f0e0f4ff6dec707326e066c43e97efa",
            "finite": true,
            "abs_max": 13.6953125,
            "mean_abs": 0.22940108353986943
          },
          "logits": {
            "length": 152680,
            "sha256": "3f5c2776720c4e15d4c3914ad826d63375d1d1efec8fcb8ffedb76f51879b12f",
            "finite": true,
            "abs_max": 22.484375,
            "mean_abs": 5.779503064620767
          },
          "logits_top1_id": 198,
          "logits_top1_value": 20.203125,
          "hidden": {
            "length": 2048,
            "sha256": "2248d3d82794f799053d568c48307b378e2ff93fc21eb2ff0cda8339a3da8851",
            "finite": true,
            "abs_max": 268.25,
            "mean_abs": 18.446862872689962
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                64,
                128
              ],
              "length": 65536,
              "sha256": "702478cf3554983d108401f640ff237b0e8c7f661090351f56bd76a6579a83f1",
              "finite": true,
              "abs_max": 430.25,
              "mean_abs": 3.7699712639569043
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                64,
                128
              ],
              "length": 65536,
              "sha256": "25b622fd1ef31777ca6623c4812c86360619397b50d4026e5ad98ad5b674a3e1",
              "finite": true,
              "abs_max": 1.513671875,
              "mean_abs": 0.07978696506233973
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                64,
                128
              ],
              "length": 65536,
              "sha256": "ade8a4eae99e1500f0f728594a93f87e5f7f964708a617ff67d2a0db53495e85",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.234583786525036
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                64,
                128
              ],
              "length": 65536,
              "sha256": "bed481b5f56c3077ce74922d74fba0db9394fa48bca97dbcf41070ec0602efcc",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.0308257011301976
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                64,
                128
              ],
              "length": 65536,
              "sha256": "000f20f421b618ee0b888ce268a36feefb660a463d68a533e452c672badb36b5",
              "finite": true,
              "abs_max": 43,
              "mean_abs": 1.3439572288434647
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                64,
                128
              ],
              "length": 65536,
              "sha256": "63cc4575516904038ba74cac11b30f249471e496ae2b03dfe383b0e495b5fa38",
              "finite": true,
              "abs_max": 119.8125,
              "mean_abs": 14.308106714648602
            }
          ]
        },
        {
          "index": 1,
          "start": 64,
          "end": 128,
          "past_len": 64,
          "mask_len": 260,
          "embeddings": {
            "length": 131072,
            "sha256": "d023ee206a7a2b88e886281b7f4eb1256b50e6616e8930ac46f7989f9bbb705a",
            "finite": true,
            "abs_max": 9.8671875,
            "mean_abs": 0.30401755933280583
          },
          "logits": {
            "length": 152680,
            "sha256": "a3bcc9879de6f4f1943ae90b5cc4afa9598d3f37229299407efddde412947e25",
            "finite": true,
            "abs_max": 21.984375,
            "mean_abs": 7.355674366354318
          },
          "logits_top1_id": 271,
          "logits_top1_value": 9.3046875,
          "hidden": {
            "length": 2048,
            "sha256": "133d3a7d267972e8d347d03c41f219af329c99c701e36e5968b6639153dabdb5",
            "finite": true,
            "abs_max": 182.625,
            "mean_abs": 14.960429672151804
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                128,
                128
              ],
              "length": 131072,
              "sha256": "b08160b469b0c0c5b5bff7cdaabb0135a69633574ba90a060465f8269745dfa1",
              "finite": true,
              "abs_max": 430.25,
              "mean_abs": 3.9126787368004443
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                128,
                128
              ],
              "length": 131072,
              "sha256": "86a85e15ef30446d9ca87f1334227b9b9fdb7ae026dae4dd16373a76cad71567",
              "finite": true,
              "abs_max": 1.513671875,
              "mean_abs": 0.0764938158622499
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                128,
                128
              ],
              "length": 131072,
              "sha256": "a0d8daa59a2f1eec7cb38d45ade5440c2303200486d45d54ea337072407e1f9d",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2512992979573028
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                128,
                128
              ],
              "length": 131072,
              "sha256": "5a1e4a4c887b41b07d698a82fd6ddfc3aa0d286a3e2cbf1f600babff7c984935",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.0047262588182093
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                128,
                128
              ],
              "length": 131072,
              "sha256": "21e157aa7904b7fdd5c8e0322e8bdd6de4e1d5fe826dddf73c7711815dee0809",
              "finite": true,
              "abs_max": 43,
              "mean_abs": 1.371357065525899
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                128,
                128
              ],
              "length": 131072,
              "sha256": "5f35b09f7bf398c326699feb76044aab756b4a873e81edf746e8f3dcc14cabf9",
              "finite": true,
              "abs_max": 119.8125,
              "mean_abs": 13.786781373690246
            }
          ]
        },
        {
          "index": 2,
          "start": 128,
          "end": 192,
          "past_len": 128,
          "mask_len": 260,
          "embeddings": {
            "length": 131072,
            "sha256": "a90c1ea163c30905c74cb11a63b87dc70f9a403972113fd7f2a1aa8c3015606d",
            "finite": true,
            "abs_max": 12.1953125,
            "mean_abs": 0.3208558013734546
          },
          "logits": {
            "length": 152680,
            "sha256": "8bc725c5e0fe7669080771fd2b56dc37ed57dfe9f094dffa352506186fc4f2ab",
            "finite": true,
            "abs_max": 23.484375,
            "mean_abs": 6.385216152374427
          },
          "logits_top1_id": 24932,
          "logits_top1_value": 20.375,
          "hidden": {
            "length": 2048,
            "sha256": "e6acac9939c6f915ef919657e8cd3e6c3617dcfeef7bb1ebeaa9ad471125015b",
            "finite": true,
            "abs_max": 247.125,
            "mean_abs": 19.277440033853054
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                192,
                128
              ],
              "length": 196608,
              "sha256": "a52ca3d591acd315fbc3d79b8e9f301ab1174a0b276ae25c0a2032ca4db62889",
              "finite": true,
              "abs_max": 430.25,
              "mean_abs": 3.960376174050907
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                192,
                128
              ],
              "length": 196608,
              "sha256": "86a827c43e334e70c6db83aea583d1d480f585e23407e37d9dacb59c3583dae1",
              "finite": true,
              "abs_max": 1.513671875,
              "mean_abs": 0.07589970349878665
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                192,
                128
              ],
              "length": 196608,
              "sha256": "9b83a97b6ad1ea2ed5127042dfdf5d650f878bc2629185eea6adac83fb8a8017",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2632659082607158
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                192,
                128
              ],
              "length": 196608,
              "sha256": "b320a39676ed9b7e6d142ff66e1052f6f0cc4a91a85ae911755f64ebf0a6b375",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 0.99273598651871
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                192,
                128
              ],
              "length": 196608,
              "sha256": "b035d3a5e19391a14ee17646dc067a1782b44dbfb21101208eef61d03a023fd4",
              "finite": true,
              "abs_max": 45.34375,
              "mean_abs": 1.3897544183109858
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                192,
                128
              ],
              "length": 196608,
              "sha256": "b5c3290701f6e4e2f263ae6c6c192ae0e6d0abac07f831f76ab6c90a69853dd3",
              "finite": true,
              "abs_max": 119.8125,
              "mean_abs": 13.719867620047202
            }
          ]
        },
        {
          "index": 3,
          "start": 192,
          "end": 256,
          "past_len": 192,
          "mask_len": 260,
          "embeddings": {
            "length": 131072,
            "sha256": "1639cef616dc17ec0f1244b4b1b4dc3fa1cd87c7e3d6033dad8c5ac635990a92",
            "finite": true,
            "abs_max": 11.5625,
            "mean_abs": 0.23564596440337482
          },
          "logits": {
            "length": 152680,
            "sha256": "cdfaa739a33d838943c04188d94cec2646e3ceb45f9b87320722108f40b024f8",
            "finite": true,
            "abs_max": 20.34375,
            "mean_abs": 5.268067287140127
          },
          "logits_top1_id": 152672,
          "logits_top1_value": 18.390625,
          "hidden": {
            "length": 2048,
            "sha256": "572b319a7eb80f439f2bbc330da7995b9aa842ff3eca9f5d56fe777281307ec4",
            "finite": true,
            "abs_max": 239.125,
            "mean_abs": 58.02838385105133
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "51c06086f874af15784512796c76d166b75883c84fc8e6b983aa8dbba31ff727",
              "finite": true,
              "abs_max": 437,
              "mean_abs": 3.9100331923270915
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "937c17aba5abc45d2b2e5bb85bfae3db5d32152710eb759130b7f652f7f6da2e",
              "finite": true,
              "abs_max": 1.513671875,
              "mean_abs": 0.07671317065614858
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "3c05c99bb9bacd5e7cafbcab360699156be66ca0763ef8f97efade26265237c0",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.254370958714162
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "dfe79efbdbd4b1c66796607504a5e2ce7cf98616da02f1585e9df249964187dd",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.0136353586997302
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "3c0770e381004e1a8ed3b34677715d5e30dc6c25764529830a8a23ce1a38e3e7",
              "finite": true,
              "abs_max": 45.59375,
              "mean_abs": 1.3924438604196894
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "5a174415cfe6a63148612625ca3d23603e20c6afcbec32fd904e295df28ae7ce",
              "finite": true,
              "abs_max": 172.875,
              "mean_abs": 14.018345796030644
            }
          ]
        },
        {
          "index": 4,
          "start": 256,
          "end": 260,
          "past_len": 256,
          "mask_len": 260,
          "embeddings": {
            "length": 8192,
            "sha256": "dea424f1ae3e3c41023b232e45be0a905fb9bca3d6ee3df42910dbefd9a87cbe",
            "finite": true,
            "abs_max": 0.11181640625,
            "mean_abs": 0.025463479083555285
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
      "id": "v3_cpu_chunk128",
      "contract": "v3",
      "provider": "cpu",
      "policy": "cpu_only",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 128,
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
      "prefill_chunks": 3,
      "kv_storage_len": 260,
      "attention_mask_lengths": [
        260,
        260,
        260
      ],
      "prefill_ms": 7960.147,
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
          "end": 128,
          "past_len": 0,
          "mask_len": 260,
          "embeddings": {
            "length": 262144,
            "sha256": "3405c71316892725a20246ca68ff1b1c97459ea6be9ab2047b248a6e9376bd3b",
            "finite": true,
            "abs_max": 13.6953125,
            "mean_abs": 0.26670932143633763
          },
          "logits": {
            "length": 152680,
            "sha256": "a3bcc9879de6f4f1943ae90b5cc4afa9598d3f37229299407efddde412947e25",
            "finite": true,
            "abs_max": 21.984375,
            "mean_abs": 7.355674366354318
          },
          "logits_top1_id": 271,
          "logits_top1_value": 9.3046875,
          "hidden": {
            "length": 2048,
            "sha256": "133d3a7d267972e8d347d03c41f219af329c99c701e36e5968b6639153dabdb5",
            "finite": true,
            "abs_max": 182.625,
            "mean_abs": 14.960429672151804
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                128,
                128
              ],
              "length": 131072,
              "sha256": "b08160b469b0c0c5b5bff7cdaabb0135a69633574ba90a060465f8269745dfa1",
              "finite": true,
              "abs_max": 430.25,
              "mean_abs": 3.9126787368004443
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                128,
                128
              ],
              "length": 131072,
              "sha256": "86a85e15ef30446d9ca87f1334227b9b9fdb7ae026dae4dd16373a76cad71567",
              "finite": true,
              "abs_max": 1.513671875,
              "mean_abs": 0.0764938158622499
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                128,
                128
              ],
              "length": 131072,
              "sha256": "a0d8daa59a2f1eec7cb38d45ade5440c2303200486d45d54ea337072407e1f9d",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2512992979573028
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                128,
                128
              ],
              "length": 131072,
              "sha256": "5a1e4a4c887b41b07d698a82fd6ddfc3aa0d286a3e2cbf1f600babff7c984935",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.0047262588182093
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                128,
                128
              ],
              "length": 131072,
              "sha256": "21e157aa7904b7fdd5c8e0322e8bdd6de4e1d5fe826dddf73c7711815dee0809",
              "finite": true,
              "abs_max": 43,
              "mean_abs": 1.371357065525899
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                128,
                128
              ],
              "length": 131072,
              "sha256": "5f35b09f7bf398c326699feb76044aab756b4a873e81edf746e8f3dcc14cabf9",
              "finite": true,
              "abs_max": 119.8125,
              "mean_abs": 13.786781373690246
            }
          ]
        },
        {
          "index": 1,
          "start": 128,
          "end": 256,
          "past_len": 128,
          "mask_len": 260,
          "embeddings": {
            "length": 262144,
            "sha256": "e75b99b9f1d6d93ed33418a74aa3b119ead8e87ee9afbe77e7a1836a72b76456",
            "finite": true,
            "abs_max": 12.1953125,
            "mean_abs": 0.2782508828884147
          },
          "logits": {
            "length": 152680,
            "sha256": "cdfaa739a33d838943c04188d94cec2646e3ceb45f9b87320722108f40b024f8",
            "finite": true,
            "abs_max": 20.34375,
            "mean_abs": 5.268067287140127
          },
          "logits_top1_id": 152672,
          "logits_top1_value": 18.390625,
          "hidden": {
            "length": 2048,
            "sha256": "572b319a7eb80f439f2bbc330da7995b9aa842ff3eca9f5d56fe777281307ec4",
            "finite": true,
            "abs_max": 239.125,
            "mean_abs": 58.02838385105133
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "51c06086f874af15784512796c76d166b75883c84fc8e6b983aa8dbba31ff727",
              "finite": true,
              "abs_max": 437,
              "mean_abs": 3.9100331923270915
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "937c17aba5abc45d2b2e5bb85bfae3db5d32152710eb759130b7f652f7f6da2e",
              "finite": true,
              "abs_max": 1.513671875,
              "mean_abs": 0.07671317065614858
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "3c05c99bb9bacd5e7cafbcab360699156be66ca0763ef8f97efade26265237c0",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.254370958714162
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "dfe79efbdbd4b1c66796607504a5e2ce7cf98616da02f1585e9df249964187dd",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.0136353586997302
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "3c0770e381004e1a8ed3b34677715d5e30dc6c25764529830a8a23ce1a38e3e7",
              "finite": true,
              "abs_max": 45.59375,
              "mean_abs": 1.3924438604196894
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "5a174415cfe6a63148612625ca3d23603e20c6afcbec32fd904e295df28ae7ce",
              "finite": true,
              "abs_max": 172.875,
              "mean_abs": 14.018345796030644
            }
          ]
        },
        {
          "index": 2,
          "start": 256,
          "end": 260,
          "past_len": 256,
          "mask_len": 260,
          "embeddings": {
            "length": 8192,
            "sha256": "dea424f1ae3e3c41023b232e45be0a905fb9bca3d6ee3df42910dbefd9a87cbe",
            "finite": true,
            "abs_max": 0.11181640625,
            "mean_abs": 0.025463479083555285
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
      "id": "v3_cpu_chunk256",
      "contract": "v3",
      "provider": "cpu",
      "policy": "cpu_only",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 256,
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
      "prefill_chunks": 2,
      "kv_storage_len": 260,
      "attention_mask_lengths": [
        260,
        260
      ],
      "prefill_ms": 7681.11,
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
          "end": 256,
          "past_len": 0,
          "mask_len": 260,
          "embeddings": {
            "length": 524288,
            "sha256": "e8663bd34286309b1a7580a03df402e8374d4a508aad5bce24594b4e5059163e",
            "finite": true,
            "abs_max": 13.6953125,
            "mean_abs": 0.27248010216237617
          },
          "logits": {
            "length": 152680,
            "sha256": "cdfaa739a33d838943c04188d94cec2646e3ceb45f9b87320722108f40b024f8",
            "finite": true,
            "abs_max": 20.34375,
            "mean_abs": 5.268067287140127
          },
          "logits_top1_id": 152672,
          "logits_top1_value": 18.390625,
          "hidden": {
            "length": 2048,
            "sha256": "572b319a7eb80f439f2bbc330da7995b9aa842ff3eca9f5d56fe777281307ec4",
            "finite": true,
            "abs_max": 239.125,
            "mean_abs": 58.02838385105133
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "51c06086f874af15784512796c76d166b75883c84fc8e6b983aa8dbba31ff727",
              "finite": true,
              "abs_max": 437,
              "mean_abs": 3.9100331923270915
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "937c17aba5abc45d2b2e5bb85bfae3db5d32152710eb759130b7f652f7f6da2e",
              "finite": true,
              "abs_max": 1.513671875,
              "mean_abs": 0.07671317065614858
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "3c05c99bb9bacd5e7cafbcab360699156be66ca0763ef8f97efade26265237c0",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.254370958714162
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "dfe79efbdbd4b1c66796607504a5e2ce7cf98616da02f1585e9df249964187dd",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.0136353586997302
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "3c0770e381004e1a8ed3b34677715d5e30dc6c25764529830a8a23ce1a38e3e7",
              "finite": true,
              "abs_max": 45.59375,
              "mean_abs": 1.3924438604196894
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "5a174415cfe6a63148612625ca3d23603e20c6afcbec32fd904e295df28ae7ce",
              "finite": true,
              "abs_max": 172.875,
              "mean_abs": 14.018345796030644
            }
          ]
        },
        {
          "index": 1,
          "start": 256,
          "end": 260,
          "past_len": 256,
          "mask_len": 260,
          "embeddings": {
            "length": 8192,
            "sha256": "dea424f1ae3e3c41023b232e45be0a905fb9bca3d6ee3df42910dbefd9a87cbe",
            "finite": true,
            "abs_max": 0.11181640625,
            "mean_abs": 0.025463479083555285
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
      "id": "v3_cuda_chunk64",
      "contract": "v3",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 64,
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
      "prefill_chunks": 5,
      "kv_storage_len": 260,
      "attention_mask_lengths": [
        260,
        260,
        260,
        260,
        260
      ],
      "prefill_ms": 179.663,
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
        "sha256": "74cc273134a419425afdb2dfb0fa7376cd2e1f8bb2481ac14a630f5a04973e2d",
        "finite": true,
        "abs_max": 23.703125,
        "mean_abs": 5.146680787252543
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.703125,
      "hidden": {
        "length": 2048,
        "sha256": "c081c6c94fec181be03f735ecc8df0790ef3682609372288899bb43f932762ee",
        "finite": true,
        "abs_max": 352.5,
        "mean_abs": 82.24289989471436
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 64,
          "past_len": 0,
          "mask_len": 260,
          "embeddings": {
            "length": 131072,
            "sha256": "83555e1373f38ac396a3325998fb657d46907e907a8c65f020e6a40190aa2440",
            "finite": true,
            "abs_max": 13.734375,
            "mean_abs": 0.22910585437330155
          },
          "logits": {
            "length": 152680,
            "sha256": "0dc57f006a5580d243fb69e9e08c8afa07f61d97c2f824ebb490f94422ae9386",
            "finite": true,
            "abs_max": 22.5,
            "mean_abs": 5.7773738404703225
          },
          "logits_top1_id": 198,
          "logits_top1_value": 20.234375,
          "hidden": {
            "length": 2048,
            "sha256": "f146a147d9ebb2a68470e171a35255a3c1e97c39597979f6ead3ed4a03001e34",
            "finite": true,
            "abs_max": 267,
            "mean_abs": 18.453642934560776
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                64,
                128
              ],
              "length": 65536,
              "sha256": "816b847cc0be593e70c68990dad3c0c4938d3ac5b7a71df464ce8bd7761802b7",
              "finite": true,
              "abs_max": 430.25,
              "mean_abs": 3.7702813608020733
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                64,
                128
              ],
              "length": 65536,
              "sha256": "cb2d9ed51967243a5f0bb00e294063dd6e0b1e1b01aa144f68469d00795c9f7d",
              "finite": true,
              "abs_max": 1.5126953125,
              "mean_abs": 0.07977142998151976
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                64,
                128
              ],
              "length": 65536,
              "sha256": "f381bed4bce3eb616d55f331ce72beb72cc31edafff76a67d3ea922659a8cf21",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2345722253412532
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                64,
                128
              ],
              "length": 65536,
              "sha256": "70b7f1140b1eb49ffe886a51693cb282b20409ed5b277147b11e9e9f5977334d",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.0307807023727946
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                64,
                128
              ],
              "length": 65536,
              "sha256": "71eda425aefb652a0b8a8c3ba76f203e40a4c6e780cba1158b1706ac8d3545bd",
              "finite": true,
              "abs_max": 42.96875,
              "mean_abs": 1.34396171168828
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                64,
                128
              ],
              "length": 65536,
              "sha256": "ec0daa1e3be4b0a76e1c12400a6e1a412554491a4d2cccc28807aebf7a11a707",
              "finite": true,
              "abs_max": 119.8125,
              "mean_abs": 14.306901803505752
            }
          ]
        },
        {
          "index": 1,
          "start": 64,
          "end": 128,
          "past_len": 64,
          "mask_len": 260,
          "embeddings": {
            "length": 131072,
            "sha256": "4792ad75bd7c00392f0bed6372753aceedc51c6a705bb1909e03d377d3b40ece",
            "finite": true,
            "abs_max": 9.875,
            "mean_abs": 0.3039562416129229
          },
          "logits": {
            "length": 152680,
            "sha256": "831eb14af61d7fd088c660446b1887e9bc8d0ec7abf911fa45e1fc25afebb9a0",
            "finite": true,
            "abs_max": 21.859375,
            "mean_abs": 7.334778297751681
          },
          "logits_top1_id": 271,
          "logits_top1_value": 9.234375,
          "hidden": {
            "length": 2048,
            "sha256": "6b5072aae199b1c7013a002d718be24896a3b7e09ae6b085af3f2cc39a243a55",
            "finite": true,
            "abs_max": 181.5,
            "mean_abs": 14.95788860321045
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                128,
                128
              ],
              "length": 131072,
              "sha256": "d98e134ef30f9a0aac919aa0110ae0aa7a7c985938e1e6adc08b96abc22a6bde",
              "finite": true,
              "abs_max": 430.25,
              "mean_abs": 3.9127459695514517
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                128,
                128
              ],
              "length": 131072,
              "sha256": "05ffa559983853f563cb7577700cce18aa6b3f33947bb153fde51b763fcaed26",
              "finite": true,
              "abs_max": 1.5126953125,
              "mean_abs": 0.07648061259578753
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                128,
                128
              ],
              "length": 131072,
              "sha256": "be5aa766887b7574cadb095122dbbbd2af3d29df063aa6ddb3eb001d05c758eb",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2512749711027027
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                128,
                128
              ],
              "length": 131072,
              "sha256": "ae3191f08fa8be40b0af58ef3c4cf998d01c9657b0847777850ace15c25a6c14",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.004655450188693
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                128,
                128
              ],
              "length": 131072,
              "sha256": "4e2b18f0dad86451244b1b436b62c421e7220541902625d111e9222d6c16254e",
              "finite": true,
              "abs_max": 42.96875,
              "mean_abs": 1.371266689263848
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                128,
                128
              ],
              "length": 131072,
              "sha256": "a33a0adba82782a79d2c07b27fbe952e30b184ab90e922e65c874573dee55656",
              "finite": true,
              "abs_max": 119.8125,
              "mean_abs": 13.78387162861145
            }
          ]
        },
        {
          "index": 2,
          "start": 128,
          "end": 192,
          "past_len": 128,
          "mask_len": 260,
          "embeddings": {
            "length": 131072,
            "sha256": "1c3f7af25a32f906452c48e5ea14f5cb11a80fc7a6fdddc43bdb21d1171366bc",
            "finite": true,
            "abs_max": 12.234375,
            "mean_abs": 0.32126552133559017
          },
          "logits": {
            "length": 152680,
            "sha256": "d3a5c3360e49d534997caa951e6d0609462e9a754607f6cba0efdcf31a054c66",
            "finite": true,
            "abs_max": 23.5,
            "mean_abs": 6.393023067952483
          },
          "logits_top1_id": 24932,
          "logits_top1_value": 20.40625,
          "hidden": {
            "length": 2048,
            "sha256": "a2bf280b05f684c750f13b39abf309c54427e7e091d1621652b0034f8bbdfb14",
            "finite": true,
            "abs_max": 246.5,
            "mean_abs": 19.277525305747986
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                192,
                128
              ],
              "length": 196608,
              "sha256": "6c596d6b16248a6ca8bcb400ea64449da5cf37dacbc87e16d5731f0433e870be",
              "finite": true,
              "abs_max": 430.25,
              "mean_abs": 3.9604881653755606
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                192,
                128
              ],
              "length": 196608,
              "sha256": "1c9694b180cae2139216e35c22f036410fc63973fa3b89b0c1775a0f67ebffe7",
              "finite": true,
              "abs_max": 1.5126953125,
              "mean_abs": 0.07589023980866234
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                192,
                128
              ],
              "length": 196608,
              "sha256": "b73399d7ca8eb6b099da5a2d44919f84c1dbb4c17d24efd48e035f764c918bdd",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2632527619449927
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                192,
                128
              ],
              "length": 196608,
              "sha256": "1c6acc7d27c3f2ec290bd9ab4f9512399499edcd3b6ecacda262eb6bbe5c8a87",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 0.9926306363073915
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                192,
                128
              ],
              "length": 196608,
              "sha256": "d7789271fdbb6da009361878c2b5b2cdf73f865f6bfc033e71f077d3567f41df",
              "finite": true,
              "abs_max": 45.375,
              "mean_abs": 1.38970138302678
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                192,
                128
              ],
              "length": 196608,
              "sha256": "d5275480f85e492f4c281a1763b8441b7d461f1ec53e9b29763cf8023f04a36f",
              "finite": true,
              "abs_max": 119.8125,
              "mean_abs": 13.71707685338212
            }
          ]
        },
        {
          "index": 3,
          "start": 192,
          "end": 256,
          "past_len": 192,
          "mask_len": 260,
          "embeddings": {
            "length": 131072,
            "sha256": "275f207871b86e372eb5a323da68c58131e3f04a8bf169f23775d9eeb8f474a7",
            "finite": true,
            "abs_max": 11.625,
            "mean_abs": 0.23518992576146047
          },
          "logits": {
            "length": 152680,
            "sha256": "d73cfd6f250866e06c96be243817437bb42059647c95bdb1c2bc1d1a2a535913",
            "finite": true,
            "abs_max": 20.328125,
            "mean_abs": 5.265982956445308
          },
          "logits_top1_id": 152672,
          "logits_top1_value": 18.40625,
          "hidden": {
            "length": 2048,
            "sha256": "0cd878486076c745ca4ce912735ed1584021b23163403ba24883b49cfd24891c",
            "finite": true,
            "abs_max": 238.75,
            "mean_abs": 58.04828071594238
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "5663b2f784e682f515e74c8a3e45a1182f723d217fea7828a640a349c3bacb01",
              "finite": true,
              "abs_max": 437.75,
              "mean_abs": 3.9100096640183892
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "bd38be29407bff8c1e2f0ab6037f7b753f77ce619a0dd048e3c2353034c9c3ef",
              "finite": true,
              "abs_max": 1.5126953125,
              "mean_abs": 0.07670628239657162
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "8a748738062510cec441a949b88c2e4322fad33410ce2cccd71ff563b71d2403",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.25428931652732
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "8300270a097c44430e0285cefeb82c96195e3c079339c7bbb1eb641f889f7a45",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.0134499009222964
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "e9d0cb685d7b1e28dab78360a8d0e8566735bb7015d473782394ed04577df27f",
              "finite": true,
              "abs_max": 45.5625,
              "mean_abs": 1.3923594316686376
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "387ac54e393006c5d111368bc63048c466fa4155bd479e31153490c1102d1bd0",
              "finite": true,
              "abs_max": 172.875,
              "mean_abs": 14.020596063463927
            }
          ]
        },
        {
          "index": 4,
          "start": 256,
          "end": 260,
          "past_len": 256,
          "mask_len": 260,
          "embeddings": {
            "length": 8192,
            "sha256": "dea424f1ae3e3c41023b232e45be0a905fb9bca3d6ee3df42910dbefd9a87cbe",
            "finite": true,
            "abs_max": 0.11181640625,
            "mean_abs": 0.025463479083555285
          },
          "logits": {
            "length": 152680,
            "sha256": "74cc273134a419425afdb2dfb0fa7376cd2e1f8bb2481ac14a630f5a04973e2d",
            "finite": true,
            "abs_max": 23.703125,
            "mean_abs": 5.146680787252543
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.703125,
          "hidden": {
            "length": 2048,
            "sha256": "c081c6c94fec181be03f735ecc8df0790ef3682609372288899bb43f932762ee",
            "finite": true,
            "abs_max": 352.5,
            "mean_abs": 82.24289989471436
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
              "sha256": "7ea483d483cf3dc34d89863f87d03131cc2ed2ca04eeb4949d04adae99e9f6ee",
              "finite": true,
              "abs_max": 437.75,
              "mean_abs": 3.898052780080784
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
              "sha256": "cf3e3dbfc1363bd6e2936e823523e7f5637fee78e0e5dac9b6c1b25a8faf4d6e",
              "finite": true,
              "abs_max": 1.5126953125,
              "mean_abs": 0.0769431368642612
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
              "sha256": "a97d8a3d93dbd68862057e9a1424c5914e6a42f504c9162d61d93102b615ffe1",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2527431562233966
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
              "sha256": "a01793359e1116314b949876193631132db04162875094cfa6dd2f63d7e43766",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.013470073665331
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
              "sha256": "e391348c6e213350c59aeb3b0aa6898f633b5cf9807292ae8c51289197d3d430",
              "finite": true,
              "abs_max": 45.5625,
              "mean_abs": 1.3916708947004877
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
              "sha256": "a961ebd050f3d2d88460028b934be8709bfd7efa117fc65ae9107ef19f466484",
              "finite": true,
              "abs_max": 173.5,
              "mean_abs": 14.183298319005944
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
          "sha256": "7ea483d483cf3dc34d89863f87d03131cc2ed2ca04eeb4949d04adae99e9f6ee",
          "finite": true,
          "abs_max": 437.75,
          "mean_abs": 3.898052780080784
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
          "sha256": "cf3e3dbfc1363bd6e2936e823523e7f5637fee78e0e5dac9b6c1b25a8faf4d6e",
          "finite": true,
          "abs_max": 1.5126953125,
          "mean_abs": 0.0769431368642612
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
          "sha256": "a97d8a3d93dbd68862057e9a1424c5914e6a42f504c9162d61d93102b615ffe1",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.2527431562233966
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
          "sha256": "a01793359e1116314b949876193631132db04162875094cfa6dd2f63d7e43766",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 1.013470073665331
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
          "sha256": "e391348c6e213350c59aeb3b0aa6898f633b5cf9807292ae8c51289197d3d430",
          "finite": true,
          "abs_max": 45.5625,
          "mean_abs": 1.3916708947004877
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
          "sha256": "a961ebd050f3d2d88460028b934be8709bfd7efa117fc65ae9107ef19f466484",
          "finite": true,
          "abs_max": 173.5,
          "mean_abs": 14.183298319005944
        }
      ]
    },
    {
      "id": "v3_cuda_chunk128",
      "contract": "v3",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 128,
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
      "prefill_chunks": 3,
      "kv_storage_len": 260,
      "attention_mask_lengths": [
        260,
        260,
        260
      ],
      "prefill_ms": 111.644,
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
        "sha256": "e0d794d4fe2d8ecfd937f8f13f9852fc762858b769f4f8378281f5759f51a886",
        "finite": true,
        "abs_max": 23.71875,
        "mean_abs": 5.144230435882325
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.71875,
      "hidden": {
        "length": 2048,
        "sha256": "6fa7e8420e7eff9ea24fa193f16011e5079491f01472b1d2738d0b18be8af877",
        "finite": true,
        "abs_max": 352.75,
        "mean_abs": 82.2435302734375
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 128,
          "past_len": 0,
          "mask_len": 260,
          "embeddings": {
            "length": 262144,
            "sha256": "f26005006c91e77b7b2d10e8fd39b88c6e6c81ffc23bf9f4f055f95b84feaee0",
            "finite": true,
            "abs_max": 13.734375,
            "mean_abs": 0.2665310479931122
          },
          "logits": {
            "length": 152680,
            "sha256": "fe238dd86f623a9ab1ce2b38206a5b1d93d2240026ddff908e7bfffda8b7388a",
            "finite": true,
            "abs_max": 21.859375,
            "mean_abs": 7.334967184095661
          },
          "logits_top1_id": 271,
          "logits_top1_value": 9.2109375,
          "hidden": {
            "length": 2048,
            "sha256": "52f36e95c14ba2c83108425ac2a1a36ec01ce0a6be4ed08b45a0c8206e235fb8",
            "finite": true,
            "abs_max": 180.5,
            "mean_abs": 14.974366664886475
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                128,
                128
              ],
              "length": 131072,
              "sha256": "0ea40db447ddfefb2e0fc864e4c9cee2832d86610d0ebb1fa19f969809509e0d",
              "finite": true,
              "abs_max": 430.25,
              "mean_abs": 3.9127508809301617
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                128,
                128
              ],
              "length": 131072,
              "sha256": "b32b7e72f9b71e6e5d0ad2f8b416d693b9fb73a826fb17e1f19c238f5efccd83",
              "finite": true,
              "abs_max": 1.5126953125,
              "mean_abs": 0.07648061463441991
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                128,
                128
              ],
              "length": 131072,
              "sha256": "dafe148465dbd1c43930336321df67c95b5072c87eee8a75d0672bd73d166a55",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2512714421445708
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                128,
                128
              ],
              "length": 131072,
              "sha256": "47be50b6dc8305218238c403ab9e651da8db8bf9e61226288d7987066ef6193a",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.004682069149112
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                128,
                128
              ],
              "length": 131072,
              "sha256": "508ef7b3a9e34ebbe1770ac4e0c4b63360d2261010e341076142c76925d5d344",
              "finite": true,
              "abs_max": 42.96875,
              "mean_abs": 1.3712869999649229
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                128,
                128
              ],
              "length": 131072,
              "sha256": "cfb1b92ec4f5e9bd823e8ab252c3b942e37c337b5fc8d7d50653dc4cebb285ce",
              "finite": true,
              "abs_max": 119.8125,
              "mean_abs": 13.783600790996388
            }
          ]
        },
        {
          "index": 1,
          "start": 128,
          "end": 256,
          "past_len": 128,
          "mask_len": 260,
          "embeddings": {
            "length": 262144,
            "sha256": "aa7b279c5efd012183febb92ef6a47888d7cc9fc4d11e38ee8ad32e961e41b8b",
            "finite": true,
            "abs_max": 12.234375,
            "mean_abs": 0.2782277235485253
          },
          "logits": {
            "length": 152680,
            "sha256": "fe4e2280f7de954c516124113ced2d4cef9f86e1ace7895a211cb52f4cca94ac",
            "finite": true,
            "abs_max": 20.328125,
            "mean_abs": 5.265734396968598
          },
          "logits_top1_id": 152672,
          "logits_top1_value": 18.40625,
          "hidden": {
            "length": 2048,
            "sha256": "18fcc90d381c0ce777e7c595eafc0549e9ed719f712cad51f5ca9a53487f3985",
            "finite": true,
            "abs_max": 239.375,
            "mean_abs": 58.03302764892578
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "d2adfc1a2d8e53846653c476ee7716b1b77266bf7b616dc4e9895ba658a47b99",
              "finite": true,
              "abs_max": 437.75,
              "mean_abs": 3.910021917953145
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "bf67010c869d117816de77d1592b2e6ab86a358915a51a3cca4bdd95b0b1f396",
              "finite": true,
              "abs_max": 1.5126953125,
              "mean_abs": 0.07670616958239407
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "5f39205b1ef9242b262317859923ee00e629c556178056e22cc183f8872f55f1",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.254286467539032
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "e40d0bccf2a8eadf98cdd61f972c2b752d7f8a8cde0052108789c57d48912481",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.013471950795065
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "841baf4c8c118d60f377d3f565304f4664622a0806a6291d301ec73a58fc2f1f",
              "finite": true,
              "abs_max": 45.53125,
              "mean_abs": 1.3923743067593932
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "0404d6cd391fce6231631a760dcec5b23caf75dcc574a74737dbf3fcdb23f882",
              "finite": true,
              "abs_max": 172.75,
              "mean_abs": 14.02192590638856
            }
          ]
        },
        {
          "index": 2,
          "start": 256,
          "end": 260,
          "past_len": 256,
          "mask_len": 260,
          "embeddings": {
            "length": 8192,
            "sha256": "dea424f1ae3e3c41023b232e45be0a905fb9bca3d6ee3df42910dbefd9a87cbe",
            "finite": true,
            "abs_max": 0.11181640625,
            "mean_abs": 0.025463479083555285
          },
          "logits": {
            "length": 152680,
            "sha256": "e0d794d4fe2d8ecfd937f8f13f9852fc762858b769f4f8378281f5759f51a886",
            "finite": true,
            "abs_max": 23.71875,
            "mean_abs": 5.144230435882325
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.71875,
          "hidden": {
            "length": 2048,
            "sha256": "6fa7e8420e7eff9ea24fa193f16011e5079491f01472b1d2738d0b18be8af877",
            "finite": true,
            "abs_max": 352.75,
            "mean_abs": 82.2435302734375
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
              "sha256": "b0a245b673617c0da20cede6f065dddc5f0611c84093d15d2403b213eccd3d92",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.252743503680372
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
              "sha256": "f40029379f5ba7ae17bb0aedabd6b4bbb492119eb4cd2cc8a3464abf62d7d52d",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.0134909596101631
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
              "sha256": "7ae25466ee8eead786ae6ba39015f07aa0e2890313af8391de5ae76de731eff4",
              "finite": true,
              "abs_max": 45.53125,
              "mean_abs": 1.391686689805759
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
              "sha256": "6b8ab97baea549d4aceb2fc1113fabd4640684a884c4bb26140bd50e9cb3d715",
              "finite": true,
              "abs_max": 173.625,
              "mean_abs": 14.184525694991596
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
          "sha256": "b0a245b673617c0da20cede6f065dddc5f0611c84093d15d2403b213eccd3d92",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.252743503680372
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
          "sha256": "f40029379f5ba7ae17bb0aedabd6b4bbb492119eb4cd2cc8a3464abf62d7d52d",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 1.0134909596101631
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
          "sha256": "7ae25466ee8eead786ae6ba39015f07aa0e2890313af8391de5ae76de731eff4",
          "finite": true,
          "abs_max": 45.53125,
          "mean_abs": 1.391686689805759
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
          "sha256": "6b8ab97baea549d4aceb2fc1113fabd4640684a884c4bb26140bd50e9cb3d715",
          "finite": true,
          "abs_max": 173.625,
          "mean_abs": 14.184525694991596
        }
      ]
    },
    {
      "id": "v3_cuda_chunk256",
      "contract": "v3",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 256,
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
      "prefill_chunks": 2,
      "kv_storage_len": 260,
      "attention_mask_lengths": [
        260,
        260
      ],
      "prefill_ms": 90.046,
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
        "sha256": "d2dc60fcc93bbde4e7db315c577952bb6ac605e1c37445b0b4047f40bf107186",
        "finite": true,
        "abs_max": 23.71875,
        "mean_abs": 5.145944756726991
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.71875,
      "hidden": {
        "length": 2048,
        "sha256": "1c67cbada997b6d5ab21562c2aa4d535749864f015a7c352c4750594163f54eb",
        "finite": true,
        "abs_max": 352.5,
        "mean_abs": 82.24556589126587
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 256,
          "past_len": 0,
          "mask_len": 260,
          "embeddings": {
            "length": 524288,
            "sha256": "40dbe09ff5a68aebe75385b52091b14726a9eb1623b4f691657f1ca3a5521490",
            "finite": true,
            "abs_max": 13.734375,
            "mean_abs": 0.27237938577081877
          },
          "logits": {
            "length": 152680,
            "sha256": "cc4772d00c7194a013a3a49cef6811d7da75855f52b3dcaecc12d24296e8fba8",
            "finite": true,
            "abs_max": 20.359375,
            "mean_abs": 5.268388614888463
          },
          "logits_top1_id": 152672,
          "logits_top1_value": 18.375,
          "hidden": {
            "length": 2048,
            "sha256": "1a49e6c51dca79fa1bbf95b89ddb8374c84137be8538d56512bb885cc0562a8f",
            "finite": true,
            "abs_max": 239.25,
            "mean_abs": 57.99885845184326
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "d2adfc1a2d8e53846653c476ee7716b1b77266bf7b616dc4e9895ba658a47b99",
              "finite": true,
              "abs_max": 437.75,
              "mean_abs": 3.910021917953145
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "bf67010c869d117816de77d1592b2e6ab86a358915a51a3cca4bdd95b0b1f396",
              "finite": true,
              "abs_max": 1.5126953125,
              "mean_abs": 0.07670616958239407
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "fbeae945a4efc898dca019f857a77c201c1fc49d67019af4b35ce8a692510ea9",
              "finite": true,
              "abs_max": 23.984375,
              "mean_abs": 1.2542836229256409
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "dc51add3419bbc43a97c5d0d6f71e7f18d5d3e930b2f34358a2ed70b9d396607",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.0135059856836506
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "d8ac39327b7995474df6d54e4f60b694b1cd3cf139afb319d806836664a114aa",
              "finite": true,
              "abs_max": 45.53125,
              "mean_abs": 1.3923518673584567
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "b0d57612b6dd1d1fdfdfa726fd74739c47b3aba014e4de5be50b7770449cef28",
              "finite": true,
              "abs_max": 172.75,
              "mean_abs": 14.018658257249854
            }
          ]
        },
        {
          "index": 1,
          "start": 256,
          "end": 260,
          "past_len": 256,
          "mask_len": 260,
          "embeddings": {
            "length": 8192,
            "sha256": "dea424f1ae3e3c41023b232e45be0a905fb9bca3d6ee3df42910dbefd9a87cbe",
            "finite": true,
            "abs_max": 0.11181640625,
            "mean_abs": 0.025463479083555285
          },
          "logits": {
            "length": 152680,
            "sha256": "d2dc60fcc93bbde4e7db315c577952bb6ac605e1c37445b0b4047f40bf107186",
            "finite": true,
            "abs_max": 23.71875,
            "mean_abs": 5.145944756726991
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.71875,
          "hidden": {
            "length": 2048,
            "sha256": "1c67cbada997b6d5ab21562c2aa4d535749864f015a7c352c4750594163f54eb",
            "finite": true,
            "abs_max": 352.5,
            "mean_abs": 82.24556589126587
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
              "sha256": "451900345ff649663e89e92a663d00dea7699fa75e0d73e46714c7abfb3a4033",
              "finite": true,
              "abs_max": 23.984375,
              "mean_abs": 1.2527356766730708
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
              "sha256": "8f7768d622cc6cef1251e2cca4a327ccf12c34b9fceade20d1bf5d19f29e3880",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.013525730512517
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
              "sha256": "74f7c0ccd488cea8ee1819d2ca6c22429849ff327d310a336c6e5607dc83b4e7",
              "finite": true,
              "abs_max": 45.53125,
              "mean_abs": 1.3916637073846336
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
              "sha256": "8b45a1afa9ef23ee7736ec284e2e48b65883703dbffd91c619f96a40b9c44dee",
              "finite": true,
              "abs_max": 173.75,
              "mean_abs": 14.181290356514197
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
          "sha256": "451900345ff649663e89e92a663d00dea7699fa75e0d73e46714c7abfb3a4033",
          "finite": true,
          "abs_max": 23.984375,
          "mean_abs": 1.2527356766730708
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
          "sha256": "8f7768d622cc6cef1251e2cca4a327ccf12c34b9fceade20d1bf5d19f29e3880",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 1.013525730512517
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
          "sha256": "74f7c0ccd488cea8ee1819d2ca6c22429849ff327d310a336c6e5607dc83b4e7",
          "finite": true,
          "abs_max": 45.53125,
          "mean_abs": 1.3916637073846336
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
          "sha256": "8b45a1afa9ef23ee7736ec284e2e48b65883703dbffd91c619f96a40b9c44dee",
          "finite": true,
          "abs_max": 173.75,
          "mean_abs": 14.181290356514197
        }
      ]
    },
    {
      "id": "v4_cpu_chunk64",
      "contract": "v4",
      "provider": "cpu",
      "policy": "cpu_only",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 64,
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
      "prefill_chunks": 5,
      "kv_storage_len": 260,
      "attention_mask_lengths": [
        64,
        128,
        192,
        256,
        260
      ],
      "prefill_ms": 8412.759,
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
          "end": 64,
          "past_len": 0,
          "mask_len": 64,
          "embeddings": {
            "length": 131072,
            "sha256": "1df8637d4f1c9496231e1d08a2dea06b4f0e0f4ff6dec707326e066c43e97efa",
            "finite": true,
            "abs_max": 13.6953125,
            "mean_abs": 0.22940108353986943
          },
          "logits": {
            "length": 152680,
            "sha256": "65345fe19d6fd503c94e09b8fb813d0c7c87b4ce2e09093abf7b25eb6adb557f",
            "finite": true,
            "abs_max": 22.484375,
            "mean_abs": 5.7792029473867155
          },
          "logits_top1_id": 198,
          "logits_top1_value": 20.21875,
          "hidden": {
            "length": 2048,
            "sha256": "ff9a4aa010e93030d9a27a3029d5ae85d214f7870e075431b0b2dcfd897e79db",
            "finite": true,
            "abs_max": 268,
            "mean_abs": 18.444707222282887
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                64,
                128
              ],
              "length": 65536,
              "sha256": "ba2b5f02d34ce774cb6f748ddc6e017a10abce64562e21ece4381da7551fc958",
              "finite": true,
              "abs_max": 430.25,
              "mean_abs": 3.7699722007955643
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                64,
                128
              ],
              "length": 65536,
              "sha256": "25b622fd1ef31777ca6623c4812c86360619397b50d4026e5ad98ad5b674a3e1",
              "finite": true,
              "abs_max": 1.513671875,
              "mean_abs": 0.07978696506233973
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                64,
                128
              ],
              "length": 65536,
              "sha256": "a5b3ff3dc4bb71d1489960e7b619172602b8c44b75058d956bd5948bf4d495c3",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2345819905594908
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                64,
                128
              ],
              "length": 65536,
              "sha256": "0359090898413ed13cbb1b63a83a6a849ed98b209836df3a257fc088f5e6f420",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.030805415526629
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                64,
                128
              ],
              "length": 65536,
              "sha256": "3c21212fc9b55ba5493a7c8a7da7bdc2ac60793dc925b0029c6226543c95bfc4",
              "finite": true,
              "abs_max": 42.96875,
              "mean_abs": 1.343944384239876
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                64,
                128
              ],
              "length": 65536,
              "sha256": "c533ce1331cefec5391d4df7f3a17c2a9fb612beaa1dc334905918b818854eb7",
              "finite": true,
              "abs_max": 119.8125,
              "mean_abs": 14.30741840684641
            }
          ]
        },
        {
          "index": 1,
          "start": 64,
          "end": 128,
          "past_len": 64,
          "mask_len": 128,
          "embeddings": {
            "length": 131072,
            "sha256": "d023ee206a7a2b88e886281b7f4eb1256b50e6616e8930ac46f7989f9bbb705a",
            "finite": true,
            "abs_max": 9.8671875,
            "mean_abs": 0.30401755933280583
          },
          "logits": {
            "length": 152680,
            "sha256": "7f599646d504c538145bdfd2f6ce727ee552fba651d926da4a4126d34da0aec0",
            "finite": true,
            "abs_max": 21.984375,
            "mean_abs": 7.356571502450689
          },
          "logits_top1_id": 271,
          "logits_top1_value": 9.3046875,
          "hidden": {
            "length": 2048,
            "sha256": "9b69fb36f657cc2b292133dce4afb22502c8a84fa38f647f00a6742545f1ad61",
            "finite": true,
            "abs_max": 182.5,
            "mean_abs": 14.961493037641048
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                128,
                128
              ],
              "length": 131072,
              "sha256": "2a2ebd5e9f387ce7083ff9abd3ce7fc236839f4b653907cd417eddbc87618556",
              "finite": true,
              "abs_max": 430.25,
              "mean_abs": 3.9126842532355113
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                128,
                128
              ],
              "length": 131072,
              "sha256": "86a85e15ef30446d9ca87f1334227b9b9fdb7ae026dae4dd16373a76cad71567",
              "finite": true,
              "abs_max": 1.513671875,
              "mean_abs": 0.0764938158622499
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                128,
                128
              ],
              "length": 131072,
              "sha256": "8e82e55203ce2b62cc0fa094e2c91077c36f97e3b22f70b6d72d6c72465b9c93",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2512978279141862
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                128,
                128
              ],
              "length": 131072,
              "sha256": "346f390f086dd027315025224e933cf71d8c3a188ea4261443a61dbb65060ca9",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.0047085398950912
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                128,
                128
              ],
              "length": 131072,
              "sha256": "67c1523d02d59ea1755a46c7abffd524b595d01e786fe5898040dd28e809a4ff",
              "finite": true,
              "abs_max": 42.96875,
              "mean_abs": 1.3713472978565733
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                128,
                128
              ],
              "length": 131072,
              "sha256": "7d049c406c9a6e8e22971d59d983b3f9edba4b3637d37fc3faedfbcd0160e9be",
              "finite": true,
              "abs_max": 119.8125,
              "mean_abs": 13.786499476282188
            }
          ]
        },
        {
          "index": 2,
          "start": 128,
          "end": 192,
          "past_len": 128,
          "mask_len": 192,
          "embeddings": {
            "length": 131072,
            "sha256": "a90c1ea163c30905c74cb11a63b87dc70f9a403972113fd7f2a1aa8c3015606d",
            "finite": true,
            "abs_max": 12.1953125,
            "mean_abs": 0.3208558013734546
          },
          "logits": {
            "length": 152680,
            "sha256": "1352f490e19a9dd8a826f96dc62a42fb7c7b975e75f892b412202938671bcee8",
            "finite": true,
            "abs_max": 23.484375,
            "mean_abs": 6.384098500868304
          },
          "logits_top1_id": 24932,
          "logits_top1_value": 20.375,
          "hidden": {
            "length": 2048,
            "sha256": "4549e06e9c6ba967ebcc51723ac8e1f50af25292435cb047c805c53c46afb821",
            "finite": true,
            "abs_max": 247.625,
            "mean_abs": 19.281155236065388
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                192,
                128
              ],
              "length": 196608,
              "sha256": "3ea7b4d81be7d5b8135ea1874765d91c18171f335daac56963f6a9f713bc2c08",
              "finite": true,
              "abs_max": 430.25,
              "mean_abs": 3.960380711616684
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                192,
                128
              ],
              "length": 196608,
              "sha256": "86a827c43e334e70c6db83aea583d1d480f585e23407e37d9dacb59c3583dae1",
              "finite": true,
              "abs_max": 1.513671875,
              "mean_abs": 0.07589970349878665
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                192,
                128
              ],
              "length": 196608,
              "sha256": "d35268451d70131fc26b5c8aa305793b4ed06e0c68eb44f04fc5b1db8fe9a0e2",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.263262420897263
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                192,
                128
              ],
              "length": 196608,
              "sha256": "2b8ec34762b9141a7ec99ec59df057e8a1dc731c9c0fad8628d5ed297b58afc6",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 0.9927246415842698
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                192,
                128
              ],
              "length": 196608,
              "sha256": "a3e180d4d7641f7e1f828d2f5f38b541c1b7654610cfe736c6476cce50550ea9",
              "finite": true,
              "abs_max": 45.34375,
              "mean_abs": 1.3897418173919505
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                192,
                128
              ],
              "length": 196608,
              "sha256": "b01956598e915396dbae9a796c49e767abd64524c4a39b0857387b7ef3bb353f",
              "finite": true,
              "abs_max": 119.8125,
              "mean_abs": 13.719439665313985
            }
          ]
        },
        {
          "index": 3,
          "start": 192,
          "end": 256,
          "past_len": 192,
          "mask_len": 256,
          "embeddings": {
            "length": 131072,
            "sha256": "1639cef616dc17ec0f1244b4b1b4dc3fa1cd87c7e3d6033dad8c5ac635990a92",
            "finite": true,
            "abs_max": 11.5625,
            "mean_abs": 0.23564596440337482
          },
          "logits": {
            "length": 152680,
            "sha256": "f21a72ce1ea69d48ff39bf57893c78c307c0353728233874f714baef0efc2d30",
            "finite": true,
            "abs_max": 20.34375,
            "mean_abs": 5.26876021276282
          },
          "logits_top1_id": 152672,
          "logits_top1_value": 18.390625,
          "hidden": {
            "length": 2048,
            "sha256": "7ce6037b649e1afd349f6a9dc10a6151e38179d10d20eab2de8f67b9c1504d5d",
            "finite": true,
            "abs_max": 239.375,
            "mean_abs": 58.03507873415947
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "b1490758e712f7f75b270bf219b27fee860df4f13549a0a6b79d9b7177645786",
              "finite": true,
              "abs_max": 437,
              "mean_abs": 3.9100353301319046
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "937c17aba5abc45d2b2e5bb85bfae3db5d32152710eb759130b7f652f7f6da2e",
              "finite": true,
              "abs_max": 1.513671875,
              "mean_abs": 0.07671317065614858
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "2dce9ff044572ac02467b0451f6988e8610980115caaf3c6b7ecc65c540eee10",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.254366657673927
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "e16e67a4e4fb7b15e7e0c4042fe392b6e6536d9aa15ad241238790999d2df237",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.0136249089803187
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "eda65d64779068c860e16529ab21c968b7be2936ff214d7ba9426093d73ad901",
              "finite": true,
              "abs_max": 45.59375,
              "mean_abs": 1.392436339216374
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "95bbe229d693067d08f08594726cc7ad0103c4dadd92cc8e6f2067fb1c0fa806",
              "finite": true,
              "abs_max": 172.875,
              "mean_abs": 14.018019037579961
            }
          ]
        },
        {
          "index": 4,
          "start": 256,
          "end": 260,
          "past_len": 256,
          "mask_len": 260,
          "embeddings": {
            "length": 8192,
            "sha256": "dea424f1ae3e3c41023b232e45be0a905fb9bca3d6ee3df42910dbefd9a87cbe",
            "finite": true,
            "abs_max": 0.11181640625,
            "mean_abs": 0.025463479083555285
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
      "id": "v4_cpu_chunk128",
      "contract": "v4",
      "provider": "cpu",
      "policy": "cpu_only",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 128,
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
      "prefill_chunks": 3,
      "kv_storage_len": 260,
      "attention_mask_lengths": [
        128,
        256,
        260
      ],
      "prefill_ms": 7945.468,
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
          "end": 128,
          "past_len": 0,
          "mask_len": 128,
          "embeddings": {
            "length": 262144,
            "sha256": "3405c71316892725a20246ca68ff1b1c97459ea6be9ab2047b248a6e9376bd3b",
            "finite": true,
            "abs_max": 13.6953125,
            "mean_abs": 0.26670932143633763
          },
          "logits": {
            "length": 152680,
            "sha256": "7f599646d504c538145bdfd2f6ce727ee552fba651d926da4a4126d34da0aec0",
            "finite": true,
            "abs_max": 21.984375,
            "mean_abs": 7.356571502450689
          },
          "logits_top1_id": 271,
          "logits_top1_value": 9.3046875,
          "hidden": {
            "length": 2048,
            "sha256": "9b69fb36f657cc2b292133dce4afb22502c8a84fa38f647f00a6742545f1ad61",
            "finite": true,
            "abs_max": 182.5,
            "mean_abs": 14.961493037641048
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                128,
                128
              ],
              "length": 131072,
              "sha256": "2a2ebd5e9f387ce7083ff9abd3ce7fc236839f4b653907cd417eddbc87618556",
              "finite": true,
              "abs_max": 430.25,
              "mean_abs": 3.9126842532355113
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                128,
                128
              ],
              "length": 131072,
              "sha256": "86a85e15ef30446d9ca87f1334227b9b9fdb7ae026dae4dd16373a76cad71567",
              "finite": true,
              "abs_max": 1.513671875,
              "mean_abs": 0.0764938158622499
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                128,
                128
              ],
              "length": 131072,
              "sha256": "8e82e55203ce2b62cc0fa094e2c91077c36f97e3b22f70b6d72d6c72465b9c93",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2512978279141862
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                128,
                128
              ],
              "length": 131072,
              "sha256": "346f390f086dd027315025224e933cf71d8c3a188ea4261443a61dbb65060ca9",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.0047085398950912
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                128,
                128
              ],
              "length": 131072,
              "sha256": "67c1523d02d59ea1755a46c7abffd524b595d01e786fe5898040dd28e809a4ff",
              "finite": true,
              "abs_max": 42.96875,
              "mean_abs": 1.3713472978565733
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                128,
                128
              ],
              "length": 131072,
              "sha256": "7d049c406c9a6e8e22971d59d983b3f9edba4b3637d37fc3faedfbcd0160e9be",
              "finite": true,
              "abs_max": 119.8125,
              "mean_abs": 13.786499476282188
            }
          ]
        },
        {
          "index": 1,
          "start": 128,
          "end": 256,
          "past_len": 128,
          "mask_len": 256,
          "embeddings": {
            "length": 262144,
            "sha256": "e75b99b9f1d6d93ed33418a74aa3b119ead8e87ee9afbe77e7a1836a72b76456",
            "finite": true,
            "abs_max": 12.1953125,
            "mean_abs": 0.2782508828884147
          },
          "logits": {
            "length": 152680,
            "sha256": "f21a72ce1ea69d48ff39bf57893c78c307c0353728233874f714baef0efc2d30",
            "finite": true,
            "abs_max": 20.34375,
            "mean_abs": 5.26876021276282
          },
          "logits_top1_id": 152672,
          "logits_top1_value": 18.390625,
          "hidden": {
            "length": 2048,
            "sha256": "7ce6037b649e1afd349f6a9dc10a6151e38179d10d20eab2de8f67b9c1504d5d",
            "finite": true,
            "abs_max": 239.375,
            "mean_abs": 58.03507873415947
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "b1490758e712f7f75b270bf219b27fee860df4f13549a0a6b79d9b7177645786",
              "finite": true,
              "abs_max": 437,
              "mean_abs": 3.9100353301319046
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "937c17aba5abc45d2b2e5bb85bfae3db5d32152710eb759130b7f652f7f6da2e",
              "finite": true,
              "abs_max": 1.513671875,
              "mean_abs": 0.07671317065614858
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "2dce9ff044572ac02467b0451f6988e8610980115caaf3c6b7ecc65c540eee10",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.254366657673927
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "e16e67a4e4fb7b15e7e0c4042fe392b6e6536d9aa15ad241238790999d2df237",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.0136249089803187
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "eda65d64779068c860e16529ab21c968b7be2936ff214d7ba9426093d73ad901",
              "finite": true,
              "abs_max": 45.59375,
              "mean_abs": 1.392436339216374
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "95bbe229d693067d08f08594726cc7ad0103c4dadd92cc8e6f2067fb1c0fa806",
              "finite": true,
              "abs_max": 172.875,
              "mean_abs": 14.018019037579961
            }
          ]
        },
        {
          "index": 2,
          "start": 256,
          "end": 260,
          "past_len": 256,
          "mask_len": 260,
          "embeddings": {
            "length": 8192,
            "sha256": "dea424f1ae3e3c41023b232e45be0a905fb9bca3d6ee3df42910dbefd9a87cbe",
            "finite": true,
            "abs_max": 0.11181640625,
            "mean_abs": 0.025463479083555285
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
      "id": "v4_cpu_chunk256",
      "contract": "v4",
      "provider": "cpu",
      "policy": "cpu_only",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 256,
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
      "prefill_chunks": 2,
      "kv_storage_len": 260,
      "attention_mask_lengths": [
        256,
        260
      ],
      "prefill_ms": 7691.627,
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
          "end": 256,
          "past_len": 0,
          "mask_len": 256,
          "embeddings": {
            "length": 524288,
            "sha256": "e8663bd34286309b1a7580a03df402e8374d4a508aad5bce24594b4e5059163e",
            "finite": true,
            "abs_max": 13.6953125,
            "mean_abs": 0.27248010216237617
          },
          "logits": {
            "length": 152680,
            "sha256": "f21a72ce1ea69d48ff39bf57893c78c307c0353728233874f714baef0efc2d30",
            "finite": true,
            "abs_max": 20.34375,
            "mean_abs": 5.26876021276282
          },
          "logits_top1_id": 152672,
          "logits_top1_value": 18.390625,
          "hidden": {
            "length": 2048,
            "sha256": "7ce6037b649e1afd349f6a9dc10a6151e38179d10d20eab2de8f67b9c1504d5d",
            "finite": true,
            "abs_max": 239.375,
            "mean_abs": 58.03507873415947
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "b1490758e712f7f75b270bf219b27fee860df4f13549a0a6b79d9b7177645786",
              "finite": true,
              "abs_max": 437,
              "mean_abs": 3.9100353301319046
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "937c17aba5abc45d2b2e5bb85bfae3db5d32152710eb759130b7f652f7f6da2e",
              "finite": true,
              "abs_max": 1.513671875,
              "mean_abs": 0.07671317065614858
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "2dce9ff044572ac02467b0451f6988e8610980115caaf3c6b7ecc65c540eee10",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.254366657673927
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "e16e67a4e4fb7b15e7e0c4042fe392b6e6536d9aa15ad241238790999d2df237",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.0136249089803187
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "eda65d64779068c860e16529ab21c968b7be2936ff214d7ba9426093d73ad901",
              "finite": true,
              "abs_max": 45.59375,
              "mean_abs": 1.392436339216374
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "95bbe229d693067d08f08594726cc7ad0103c4dadd92cc8e6f2067fb1c0fa806",
              "finite": true,
              "abs_max": 172.875,
              "mean_abs": 14.018019037579961
            }
          ]
        },
        {
          "index": 1,
          "start": 256,
          "end": 260,
          "past_len": 256,
          "mask_len": 260,
          "embeddings": {
            "length": 8192,
            "sha256": "dea424f1ae3e3c41023b232e45be0a905fb9bca3d6ee3df42910dbefd9a87cbe",
            "finite": true,
            "abs_max": 0.11181640625,
            "mean_abs": 0.025463479083555285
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
      "id": "v4_cuda_chunk64",
      "contract": "v4",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 64,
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
      "prefill_chunks": 5,
      "kv_storage_len": 260,
      "attention_mask_lengths": [
        64,
        128,
        192,
        256,
        260
      ],
      "prefill_ms": 156.688,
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
        "sha256": "281bd830c566819c772e8c43f2f8b26f5755f3216f80f26d3df7ad8a60aa9cd9",
        "finite": true,
        "abs_max": 23.71875,
        "mean_abs": 5.1459568318531
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.71875,
      "hidden": {
        "length": 2048,
        "sha256": "fefe702b784810cfc812ee4cbca84b605aaad8b0899cece0ec30b911d2ba600c",
        "finite": true,
        "abs_max": 352.5,
        "mean_abs": 82.25962829589844
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 64,
          "past_len": 0,
          "mask_len": 64,
          "embeddings": {
            "length": 131072,
            "sha256": "83555e1373f38ac396a3325998fb657d46907e907a8c65f020e6a40190aa2440",
            "finite": true,
            "abs_max": 13.734375,
            "mean_abs": 0.22910585437330155
          },
          "logits": {
            "length": 152680,
            "sha256": "ffd351a464b163aadc6bf4874076fdf895a96424cf30daa2e1d40b2dd0efe04e",
            "finite": true,
            "abs_max": 22.46875,
            "mean_abs": 5.773559568320733
          },
          "logits_top1_id": 198,
          "logits_top1_value": 20.21875,
          "hidden": {
            "length": 2048,
            "sha256": "bfd0cf1e5a204d0e699eb8cdcc712e3d8d652d5a0167230d56386510ab7cfc5d",
            "finite": true,
            "abs_max": 269.5,
            "mean_abs": 18.452383369207382
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                64,
                128
              ],
              "length": 65536,
              "sha256": "816b847cc0be593e70c68990dad3c0c4938d3ac5b7a71df464ce8bd7761802b7",
              "finite": true,
              "abs_max": 430.25,
              "mean_abs": 3.7702813608020733
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                64,
                128
              ],
              "length": 65536,
              "sha256": "cb2d9ed51967243a5f0bb00e294063dd6e0b1e1b01aa144f68469d00795c9f7d",
              "finite": true,
              "abs_max": 1.5126953125,
              "mean_abs": 0.07977142998151976
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                64,
                128
              ],
              "length": 65536,
              "sha256": "4ffd9110e5ecff8151f9d3c0030cf0b1d2b4e71a5ef795c826b73ed7289e1713",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.234570107365471
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                64,
                128
              ],
              "length": 65536,
              "sha256": "df7826da5bebca4e6a318359b6de5ad21bc9725136a40bedbc581d299750e6f1",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.0307617219368694
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                64,
                128
              ],
              "length": 65536,
              "sha256": "69024b7d0ac0b7612d5a1af796a065af745fbb777d06af4fba343f32b164cafe",
              "finite": true,
              "abs_max": 43,
              "mean_abs": 1.3439263930849847
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                64,
                128
              ],
              "length": 65536,
              "sha256": "f1f164e1922ffb1909d4d69d885be63aab459fe4ba6c54f8a9369d39fe87fa9d",
              "finite": true,
              "abs_max": 119.8125,
              "mean_abs": 14.306474393411918
            }
          ]
        },
        {
          "index": 1,
          "start": 64,
          "end": 128,
          "past_len": 64,
          "mask_len": 128,
          "embeddings": {
            "length": 131072,
            "sha256": "4792ad75bd7c00392f0bed6372753aceedc51c6a705bb1909e03d377d3b40ece",
            "finite": true,
            "abs_max": 9.875,
            "mean_abs": 0.3039562416129229
          },
          "logits": {
            "length": 152680,
            "sha256": "d6a6517808c844887669995f7d42eeb33bb4b17b6453a54dc30f59511b4253d5",
            "finite": true,
            "abs_max": 21.84375,
            "mean_abs": 7.31974832032843
          },
          "logits_top1_id": 271,
          "logits_top1_value": 9.25,
          "hidden": {
            "length": 2048,
            "sha256": "d863863639f42c72581a51aa6db9ca36c59303ef5b12e4fefec1e3520c1bcf1c",
            "finite": true,
            "abs_max": 182.5,
            "mean_abs": 14.95158588886261
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                128,
                128
              ],
              "length": 131072,
              "sha256": "d98e134ef30f9a0aac919aa0110ae0aa7a7c985938e1e6adc08b96abc22a6bde",
              "finite": true,
              "abs_max": 430.25,
              "mean_abs": 3.9127459695514517
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                128,
                128
              ],
              "length": 131072,
              "sha256": "05ffa559983853f563cb7577700cce18aa6b3f33947bb153fde51b763fcaed26",
              "finite": true,
              "abs_max": 1.5126953125,
              "mean_abs": 0.07648061259578753
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                128,
                128
              ],
              "length": 131072,
              "sha256": "d1c7f0aa86d546f4ec4d3cc3c98474909d40c35981de1675db0d3321be95aa3f",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2512644367634493
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                128,
                128
              ],
              "length": 131072,
              "sha256": "b962ba55b1369af0d66f35bd91a2b1b3eb353a93ae08d98790f45dafb0fc5689",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.0046470978631987
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                128,
                128
              ],
              "length": 131072,
              "sha256": "54c3dfce9e7515d200b55b8f96515593fcec867bc1e072b0924d11e63d991e08",
              "finite": true,
              "abs_max": 43,
              "mean_abs": 1.371240956773363
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                128,
                128
              ],
              "length": 131072,
              "sha256": "000275649fdf94c53e301b593e303298503fda32883a1f477047b9856a7c6254",
              "finite": true,
              "abs_max": 119.8125,
              "mean_abs": 13.782565923986112
            }
          ]
        },
        {
          "index": 2,
          "start": 128,
          "end": 192,
          "past_len": 128,
          "mask_len": 192,
          "embeddings": {
            "length": 131072,
            "sha256": "1c3f7af25a32f906452c48e5ea14f5cb11a80fc7a6fdddc43bdb21d1171366bc",
            "finite": true,
            "abs_max": 12.234375,
            "mean_abs": 0.32126552133559017
          },
          "logits": {
            "length": 152680,
            "sha256": "edb5ab65b163fec9cfdd538866734fcee5e1dd9317fde49dca2274e5334c868b",
            "finite": true,
            "abs_max": 23.484375,
            "mean_abs": 6.389996872983242
          },
          "logits_top1_id": 24932,
          "logits_top1_value": 20.390625,
          "hidden": {
            "length": 2048,
            "sha256": "63454e9505f35e4e275381bd3dfcf01a9f6ba5b35e03a2c770045791127d216f",
            "finite": true,
            "abs_max": 247.5,
            "mean_abs": 19.27206254005432
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                192,
                128
              ],
              "length": 196608,
              "sha256": "6c596d6b16248a6ca8bcb400ea64449da5cf37dacbc87e16d5731f0433e870be",
              "finite": true,
              "abs_max": 430.25,
              "mean_abs": 3.9604881653755606
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                192,
                128
              ],
              "length": 196608,
              "sha256": "1c9694b180cae2139216e35c22f036410fc63973fa3b89b0c1775a0f67ebffe7",
              "finite": true,
              "abs_max": 1.5126953125,
              "mean_abs": 0.07589023980866234
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                192,
                128
              ],
              "length": 196608,
              "sha256": "4a68c32c480bf8368f919c0b65d9b041cd4152898bd021aab0701e18fd17ce32",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2632443259766053
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                192,
                128
              ],
              "length": 196608,
              "sha256": "527af49cbeaba6ec959b748c975994812c856c814413116a24efea7101d3e857",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 0.9926224636950186
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                192,
                128
              ],
              "length": 196608,
              "sha256": "2d71bee86df83930343da3f58001a3e2465cf510957563b6d4490e0b024b843b",
              "finite": true,
              "abs_max": 45.375,
              "mean_abs": 1.389691429287268
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                192,
                128
              ],
              "length": 196608,
              "sha256": "ce48e094679da2cdd10be4cb2a8b7cf5b6594f658e651df8f6580eadacfc517d",
              "finite": true,
              "abs_max": 119.8125,
              "mean_abs": 13.71663619723889
            }
          ]
        },
        {
          "index": 3,
          "start": 192,
          "end": 256,
          "past_len": 192,
          "mask_len": 256,
          "embeddings": {
            "length": 131072,
            "sha256": "275f207871b86e372eb5a323da68c58131e3f04a8bf169f23775d9eeb8f474a7",
            "finite": true,
            "abs_max": 11.625,
            "mean_abs": 0.23518992576146047
          },
          "logits": {
            "length": 152680,
            "sha256": "4182916936bb7abf010200110d0a066d0f9c6b2c7eb39be2a78201cf6bf82692",
            "finite": true,
            "abs_max": 20.34375,
            "mean_abs": 5.2717711387034765
          },
          "logits_top1_id": 152672,
          "logits_top1_value": 18.390625,
          "hidden": {
            "length": 2048,
            "sha256": "821f418403a1229609c4ae4eddc01a177faa5e6b6d82578ed79dcdb0f7dcd916",
            "finite": true,
            "abs_max": 239,
            "mean_abs": 58.04080772399902
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "5663b2f784e682f515e74c8a3e45a1182f723d217fea7828a640a349c3bacb01",
              "finite": true,
              "abs_max": 437.75,
              "mean_abs": 3.9100096640183892
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "bd38be29407bff8c1e2f0ab6037f7b753f77ce619a0dd048e3c2353034c9c3ef",
              "finite": true,
              "abs_max": 1.5126953125,
              "mean_abs": 0.07670628239657162
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "7f75b84aaca6ef408d87dbd4576f7d87877bf17b4a61c87b9e3fb9769e7b5e6d",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.254281019215341
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "8f3db8acc9d1784a13aaf15c899b500d595b46c33d3ea2fa5c474ba3b02ae401",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.0134574318581144
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "0e3d3d0d3338a23bbc6a46c50bb63c63f530a1848d91d48d1cfad92b0fc05584",
              "finite": true,
              "abs_max": 45.5625,
              "mean_abs": 1.392322373699244
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "4b9644f4024799ecc88daee03dded8b23aaee7ae88ecfbe0a5d65499f9749339",
              "finite": true,
              "abs_max": 172.75,
              "mean_abs": 14.020367712058942
            }
          ]
        },
        {
          "index": 4,
          "start": 256,
          "end": 260,
          "past_len": 256,
          "mask_len": 260,
          "embeddings": {
            "length": 8192,
            "sha256": "dea424f1ae3e3c41023b232e45be0a905fb9bca3d6ee3df42910dbefd9a87cbe",
            "finite": true,
            "abs_max": 0.11181640625,
            "mean_abs": 0.025463479083555285
          },
          "logits": {
            "length": 152680,
            "sha256": "281bd830c566819c772e8c43f2f8b26f5755f3216f80f26d3df7ad8a60aa9cd9",
            "finite": true,
            "abs_max": 23.71875,
            "mean_abs": 5.1459568318531
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.71875,
          "hidden": {
            "length": 2048,
            "sha256": "fefe702b784810cfc812ee4cbca84b605aaad8b0899cece0ec30b911d2ba600c",
            "finite": true,
            "abs_max": 352.5,
            "mean_abs": 82.25962829589844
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
              "sha256": "7ea483d483cf3dc34d89863f87d03131cc2ed2ca04eeb4949d04adae99e9f6ee",
              "finite": true,
              "abs_max": 437.75,
              "mean_abs": 3.898052780080784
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
              "sha256": "cf3e3dbfc1363bd6e2936e823523e7f5637fee78e0e5dac9b6c1b25a8faf4d6e",
              "finite": true,
              "abs_max": 1.5126953125,
              "mean_abs": 0.0769431368642612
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
              "sha256": "4a3517899fbcb3b1c04ac2004c42ab7f31b8a955017ef28eaf1ed924684598e8",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2527344292029738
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
              "sha256": "c7efae20fade54015153dcd46122b581af06b6011e01aeff20c5725e64eaf56b",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.0134799027125925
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
              "sha256": "7458f68d289008eec059778243516133e3c09b0ea20699e379bdc1326be4a80d",
              "finite": true,
              "abs_max": 45.5625,
              "mean_abs": 1.3916355110767584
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
              "sha256": "ee492150e2c4cb91ab7cab62cfe2578538cabe615894e3240fb4471a757a83cc",
              "finite": true,
              "abs_max": 173.625,
              "mean_abs": 14.183021372685639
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
          "sha256": "7ea483d483cf3dc34d89863f87d03131cc2ed2ca04eeb4949d04adae99e9f6ee",
          "finite": true,
          "abs_max": 437.75,
          "mean_abs": 3.898052780080784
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
          "sha256": "cf3e3dbfc1363bd6e2936e823523e7f5637fee78e0e5dac9b6c1b25a8faf4d6e",
          "finite": true,
          "abs_max": 1.5126953125,
          "mean_abs": 0.0769431368642612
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
          "sha256": "4a3517899fbcb3b1c04ac2004c42ab7f31b8a955017ef28eaf1ed924684598e8",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.2527344292029738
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
          "sha256": "c7efae20fade54015153dcd46122b581af06b6011e01aeff20c5725e64eaf56b",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 1.0134799027125925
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
          "sha256": "7458f68d289008eec059778243516133e3c09b0ea20699e379bdc1326be4a80d",
          "finite": true,
          "abs_max": 45.5625,
          "mean_abs": 1.3916355110767584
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
          "sha256": "ee492150e2c4cb91ab7cab62cfe2578538cabe615894e3240fb4471a757a83cc",
          "finite": true,
          "abs_max": 173.625,
          "mean_abs": 14.183021372685639
        }
      ]
    },
    {
      "id": "v4_cuda_chunk128",
      "contract": "v4",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 128,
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
      "prefill_chunks": 3,
      "kv_storage_len": 260,
      "attention_mask_lengths": [
        128,
        256,
        260
      ],
      "prefill_ms": 101.456,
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
        "sha256": "958a8ced2d16ebe3f56c76ed556db56d0514ffdc2b69ef90d56f7902a35c31a3",
        "finite": true,
        "abs_max": 23.703125,
        "mean_abs": 5.146397022869001
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.703125,
      "hidden": {
        "length": 2048,
        "sha256": "caf8ca8f0c1c0c6a2fd6cbe35f02a850d0d93df600fde0ec88636e49d86eabcd",
        "finite": true,
        "abs_max": 352.75,
        "mean_abs": 82.2386245727539
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 128,
          "past_len": 0,
          "mask_len": 128,
          "embeddings": {
            "length": 262144,
            "sha256": "f26005006c91e77b7b2d10e8fd39b88c6e6c81ffc23bf9f4f055f95b84feaee0",
            "finite": true,
            "abs_max": 13.734375,
            "mean_abs": 0.2665310479931122
          },
          "logits": {
            "length": 152680,
            "sha256": "a8ef0336548f04c58643b0f3d677fba247464825879b99836e2f3e6303dd215d",
            "finite": true,
            "abs_max": 21.859375,
            "mean_abs": 7.329524462632806
          },
          "logits_top1_id": 271,
          "logits_top1_value": 9.203125,
          "hidden": {
            "length": 2048,
            "sha256": "ede9aa797d5c26c31d87a875c36438fbf13b71b2f272731ecf7675732320e7c8",
            "finite": true,
            "abs_max": 182,
            "mean_abs": 14.960102140903473
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                128,
                128
              ],
              "length": 131072,
              "sha256": "0ea40db447ddfefb2e0fc864e4c9cee2832d86610d0ebb1fa19f969809509e0d",
              "finite": true,
              "abs_max": 430.25,
              "mean_abs": 3.9127508809301617
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                128,
                128
              ],
              "length": 131072,
              "sha256": "b32b7e72f9b71e6e5d0ad2f8b416d693b9fb73a826fb17e1f19c238f5efccd83",
              "finite": true,
              "abs_max": 1.5126953125,
              "mean_abs": 0.07648061463441991
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                128,
                128
              ],
              "length": 131072,
              "sha256": "91ad9271d758fbca2c02f7a53f1db45415a505e0d32298191275c96b9978bb80",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.251271844284929
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                128,
                128
              ],
              "length": 131072,
              "sha256": "dc6b87b699b5c1a8fcc5d43c9f23170536a9e8261eaa7f8680f4812feec63f91",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.0046677272789566
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                128,
                128
              ],
              "length": 131072,
              "sha256": "759e26488124a872a4e311e1eb689912a396d5f78ef1fb353870f8594a3d885a",
              "finite": true,
              "abs_max": 42.96875,
              "mean_abs": 1.3712495587978992
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                128,
                128
              ],
              "length": 131072,
              "sha256": "8c20f2ef653c042e2d469e8d2b6b6af88377ab74b6fbc9415a6af5b9b58cd080",
              "finite": true,
              "abs_max": 119.8125,
              "mean_abs": 13.783830348314495
            }
          ]
        },
        {
          "index": 1,
          "start": 128,
          "end": 256,
          "past_len": 128,
          "mask_len": 256,
          "embeddings": {
            "length": 262144,
            "sha256": "aa7b279c5efd012183febb92ef6a47888d7cc9fc4d11e38ee8ad32e961e41b8b",
            "finite": true,
            "abs_max": 12.234375,
            "mean_abs": 0.2782277235485253
          },
          "logits": {
            "length": 152680,
            "sha256": "c2b6a959d8e69264ee4c251300987e344d8373eb4d587cf63768541502f540de",
            "finite": true,
            "abs_max": 20.3125,
            "mean_abs": 5.268694314017466
          },
          "logits_top1_id": 152672,
          "logits_top1_value": 18.40625,
          "hidden": {
            "length": 2048,
            "sha256": "9f8a55853b16312e845a3c9320780970aa4ec4b22e413e2e120e66f6fd91aef1",
            "finite": true,
            "abs_max": 239.75,
            "mean_abs": 58.05224609375
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "d2adfc1a2d8e53846653c476ee7716b1b77266bf7b616dc4e9895ba658a47b99",
              "finite": true,
              "abs_max": 437.75,
              "mean_abs": 3.910021917953145
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "bf67010c869d117816de77d1592b2e6ab86a358915a51a3cca4bdd95b0b1f396",
              "finite": true,
              "abs_max": 1.5126953125,
              "mean_abs": 0.07670616958239407
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "aaa60adb9788043f09113c408f4aa7f878a7f2c3adc49d10e48ff178e46b448d",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2542870529259744
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "521092ad1fd94f0204462f80465cb06e817e3b2c9ad0011707a5d8090d4136d1",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.0134669024744198
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "8b30865d86a48903ea3838506ac0ef9e6f90833f3ffc5d10b297947a352c27cd",
              "finite": true,
              "abs_max": 45.5625,
              "mean_abs": 1.3923640176594745
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "0610d5df134ebb83145b7ddce06bff952f0eb5ad306e3522e2627b8c905c0a8d",
              "finite": true,
              "abs_max": 172.875,
              "mean_abs": 14.021225993448297
            }
          ]
        },
        {
          "index": 2,
          "start": 256,
          "end": 260,
          "past_len": 256,
          "mask_len": 260,
          "embeddings": {
            "length": 8192,
            "sha256": "dea424f1ae3e3c41023b232e45be0a905fb9bca3d6ee3df42910dbefd9a87cbe",
            "finite": true,
            "abs_max": 0.11181640625,
            "mean_abs": 0.025463479083555285
          },
          "logits": {
            "length": 152680,
            "sha256": "958a8ced2d16ebe3f56c76ed556db56d0514ffdc2b69ef90d56f7902a35c31a3",
            "finite": true,
            "abs_max": 23.703125,
            "mean_abs": 5.146397022869001
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.703125,
          "hidden": {
            "length": 2048,
            "sha256": "caf8ca8f0c1c0c6a2fd6cbe35f02a850d0d93df600fde0ec88636e49d86eabcd",
            "finite": true,
            "abs_max": 352.75,
            "mean_abs": 82.2386245727539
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
              "sha256": "489123e0cf1183f9c86311c895e5511cfeff3ed4b1935bce0b00752b5b63715a",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2527467846805498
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
              "sha256": "7e42920d2c236422b76d835b116f60df56529c1ad7499a9e39a545c9d43720a9",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.013486956432238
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
              "sha256": "5a6c33db70a23b5b71a136c349b8cb203a5b7f44813aede5090d496d11e13315",
              "finite": true,
              "abs_max": 45.5625,
              "mean_abs": 1.3916745711041865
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
              "sha256": "b800f147456c280cf2ac6c93fddb246502cbe8a8d683403631605e77894c56a0",
              "finite": true,
              "abs_max": 173.75,
              "mean_abs": 14.18399347526048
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
          "sha256": "489123e0cf1183f9c86311c895e5511cfeff3ed4b1935bce0b00752b5b63715a",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.2527467846805498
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
          "sha256": "7e42920d2c236422b76d835b116f60df56529c1ad7499a9e39a545c9d43720a9",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 1.013486956432238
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
          "sha256": "5a6c33db70a23b5b71a136c349b8cb203a5b7f44813aede5090d496d11e13315",
          "finite": true,
          "abs_max": 45.5625,
          "mean_abs": 1.3916745711041865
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
          "sha256": "b800f147456c280cf2ac6c93fddb246502cbe8a8d683403631605e77894c56a0",
          "finite": true,
          "abs_max": 173.75,
          "mean_abs": 14.18399347526048
        }
      ]
    },
    {
      "id": "v4_cuda_chunk256",
      "contract": "v4",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 256,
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
      "prefill_chunks": 2,
      "kv_storage_len": 260,
      "attention_mask_lengths": [
        256,
        260
      ],
      "prefill_ms": 79.054,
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
        "sha256": "a0eec0041d0245489e1b92696e1c5f9ec9d28143ea67e20b968bfe7c5909d30c",
        "finite": true,
        "abs_max": 23.703125,
        "mean_abs": 5.146664903899872
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.703125,
      "hidden": {
        "length": 2048,
        "sha256": "3d22cf366ae1f2a898da9d7ef66a8ee791c38f13f4a2e2eb77bdeb58784faed1",
        "finite": true,
        "abs_max": 352.25,
        "mean_abs": 82.21958875656128
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 256,
          "past_len": 0,
          "mask_len": 256,
          "embeddings": {
            "length": 524288,
            "sha256": "40dbe09ff5a68aebe75385b52091b14726a9eb1623b4f691657f1ca3a5521490",
            "finite": true,
            "abs_max": 13.734375,
            "mean_abs": 0.27237938577081877
          },
          "logits": {
            "length": 152680,
            "sha256": "25c58859e2a207780d1794f81afd4f65fbb72e9e1fd0854cb4278f6df33f1f75",
            "finite": true,
            "abs_max": 20.34375,
            "mean_abs": 5.2704460016881445
          },
          "logits_top1_id": 152672,
          "logits_top1_value": 18.390625,
          "hidden": {
            "length": 2048,
            "sha256": "364577ef90786b56081655ecbc3d03377659b27b15bafc16e7e1d010e676890c",
            "finite": true,
            "abs_max": 238.75,
            "mean_abs": 58.020708084106445
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "d2adfc1a2d8e53846653c476ee7716b1b77266bf7b616dc4e9895ba658a47b99",
              "finite": true,
              "abs_max": 437.75,
              "mean_abs": 3.910021917953145
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "bf67010c869d117816de77d1592b2e6ab86a358915a51a3cca4bdd95b0b1f396",
              "finite": true,
              "abs_max": 1.5126953125,
              "mean_abs": 0.07670616958239407
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "f356f17d03edc073e7fd3b6f9159997922b9eef1575e6016cf7bf18298485cde",
              "finite": true,
              "abs_max": 23.984375,
              "mean_abs": 1.2542842744896916
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "a0dcf66d8ba6d8bc90b24c701860784ea5161819f7258aedc3eaf89b7da400a4",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.0135274701140133
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "fa7a3d61accac512f12b50e2eb17faf918e988902dc2d13a30e9ebc6d814dc01",
              "finite": true,
              "abs_max": 45.53125,
              "mean_abs": 1.3923690874710246
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "706333fbb0f50d09537d42072bece060a0fe20cf30284176c74b0063566a7304",
              "finite": true,
              "abs_max": 172.875,
              "mean_abs": 14.020713500195143
            }
          ]
        },
        {
          "index": 1,
          "start": 256,
          "end": 260,
          "past_len": 256,
          "mask_len": 260,
          "embeddings": {
            "length": 8192,
            "sha256": "dea424f1ae3e3c41023b232e45be0a905fb9bca3d6ee3df42910dbefd9a87cbe",
            "finite": true,
            "abs_max": 0.11181640625,
            "mean_abs": 0.025463479083555285
          },
          "logits": {
            "length": 152680,
            "sha256": "a0eec0041d0245489e1b92696e1c5f9ec9d28143ea67e20b968bfe7c5909d30c",
            "finite": true,
            "abs_max": 23.703125,
            "mean_abs": 5.146664903899872
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.703125,
          "hidden": {
            "length": 2048,
            "sha256": "3d22cf366ae1f2a898da9d7ef66a8ee791c38f13f4a2e2eb77bdeb58784faed1",
            "finite": true,
            "abs_max": 352.25,
            "mean_abs": 82.21958875656128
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
              "sha256": "017650bebf9e51ab38dc265ed0e1c6504ce27bef4b84491d901cf769bba59267",
              "finite": true,
              "abs_max": 23.984375,
              "mean_abs": 1.252741652437432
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
              "sha256": "740f8f8fe681f7e61d62dedd36461939b8500990d6ea414ee75cc4dc578bdb12",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.0135543592800296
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
              "sha256": "eb674ded42b854b8cf5461b5a327eb4b4d4f1396a0754b734eb81f5cebe3fc17",
              "finite": true,
              "abs_max": 45.53125,
              "mean_abs": 1.3916794976347144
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
              "sha256": "94ffd1fa82732b99110c551954a5d3f0c7a6171bcd60ed76f97883644594025e",
              "finite": true,
              "abs_max": 173.875,
              "mean_abs": 14.183303543764543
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
          "sha256": "017650bebf9e51ab38dc265ed0e1c6504ce27bef4b84491d901cf769bba59267",
          "finite": true,
          "abs_max": 23.984375,
          "mean_abs": 1.252741652437432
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
          "sha256": "740f8f8fe681f7e61d62dedd36461939b8500990d6ea414ee75cc4dc578bdb12",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 1.0135543592800296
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
          "sha256": "eb674ded42b854b8cf5461b5a327eb4b4d4f1396a0754b734eb81f5cebe3fc17",
          "finite": true,
          "abs_max": 45.53125,
          "mean_abs": 1.3916794976347144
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
          "sha256": "94ffd1fa82732b99110c551954a5d3f0c7a6171bcd60ed76f97883644594025e",
          "finite": true,
          "abs_max": 173.875,
          "mean_abs": 14.183303543764543
        }
      ]
    },
    {
      "id": "v3_cuda_chunk128_egpu",
      "contract": "v3",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 128,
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
      "prefill_chunks": 3,
      "kv_storage_len": 260,
      "attention_mask_lengths": [
        260,
        260,
        260
      ],
      "prefill_ms": 111.611,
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
        "sha256": "e0d794d4fe2d8ecfd937f8f13f9852fc762858b769f4f8378281f5759f51a886",
        "finite": true,
        "abs_max": 23.71875,
        "mean_abs": 5.144230435882325
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.71875,
      "hidden": {
        "length": 2048,
        "sha256": "6fa7e8420e7eff9ea24fa193f16011e5079491f01472b1d2738d0b18be8af877",
        "finite": true,
        "abs_max": 352.75,
        "mean_abs": 82.2435302734375
      },
      "chunks": [
        {
          "index": 0,
          "start": 0,
          "end": 128,
          "past_len": 0,
          "mask_len": 260,
          "embeddings": {
            "length": 262144,
            "sha256": "f26005006c91e77b7b2d10e8fd39b88c6e6c81ffc23bf9f4f055f95b84feaee0",
            "finite": true,
            "abs_max": 13.734375,
            "mean_abs": 0.2665310479931122
          },
          "logits": {
            "length": 152680,
            "sha256": "fe238dd86f623a9ab1ce2b38206a5b1d93d2240026ddff908e7bfffda8b7388a",
            "finite": true,
            "abs_max": 21.859375,
            "mean_abs": 7.334967184095661
          },
          "logits_top1_id": 271,
          "logits_top1_value": 9.2109375,
          "hidden": {
            "length": 2048,
            "sha256": "52f36e95c14ba2c83108425ac2a1a36ec01ce0a6be4ed08b45a0c8206e235fb8",
            "finite": true,
            "abs_max": 180.5,
            "mean_abs": 14.974366664886475
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                128,
                128
              ],
              "length": 131072,
              "sha256": "0ea40db447ddfefb2e0fc864e4c9cee2832d86610d0ebb1fa19f969809509e0d",
              "finite": true,
              "abs_max": 430.25,
              "mean_abs": 3.9127508809301617
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                128,
                128
              ],
              "length": 131072,
              "sha256": "b32b7e72f9b71e6e5d0ad2f8b416d693b9fb73a826fb17e1f19c238f5efccd83",
              "finite": true,
              "abs_max": 1.5126953125,
              "mean_abs": 0.07648061463441991
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                128,
                128
              ],
              "length": 131072,
              "sha256": "dafe148465dbd1c43930336321df67c95b5072c87eee8a75d0672bd73d166a55",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2512714421445708
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                128,
                128
              ],
              "length": 131072,
              "sha256": "47be50b6dc8305218238c403ab9e651da8db8bf9e61226288d7987066ef6193a",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.004682069149112
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                128,
                128
              ],
              "length": 131072,
              "sha256": "508ef7b3a9e34ebbe1770ac4e0c4b63360d2261010e341076142c76925d5d344",
              "finite": true,
              "abs_max": 42.96875,
              "mean_abs": 1.3712869999649229
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                128,
                128
              ],
              "length": 131072,
              "sha256": "cfb1b92ec4f5e9bd823e8ab252c3b942e37c337b5fc8d7d50653dc4cebb285ce",
              "finite": true,
              "abs_max": 119.8125,
              "mean_abs": 13.783600790996388
            }
          ]
        },
        {
          "index": 1,
          "start": 128,
          "end": 256,
          "past_len": 128,
          "mask_len": 260,
          "embeddings": {
            "length": 262144,
            "sha256": "aa7b279c5efd012183febb92ef6a47888d7cc9fc4d11e38ee8ad32e961e41b8b",
            "finite": true,
            "abs_max": 12.234375,
            "mean_abs": 0.2782277235485253
          },
          "logits": {
            "length": 152680,
            "sha256": "fe4e2280f7de954c516124113ced2d4cef9f86e1ace7895a211cb52f4cca94ac",
            "finite": true,
            "abs_max": 20.328125,
            "mean_abs": 5.265734396968598
          },
          "logits_top1_id": 152672,
          "logits_top1_value": 18.40625,
          "hidden": {
            "length": 2048,
            "sha256": "18fcc90d381c0ce777e7c595eafc0549e9ed719f712cad51f5ca9a53487f3985",
            "finite": true,
            "abs_max": 239.375,
            "mean_abs": 58.03302764892578
          },
          "kv": [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "d2adfc1a2d8e53846653c476ee7716b1b77266bf7b616dc4e9895ba658a47b99",
              "finite": true,
              "abs_max": 437.75,
              "mean_abs": 3.910021917953145
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "bf67010c869d117816de77d1592b2e6ab86a358915a51a3cca4bdd95b0b1f396",
              "finite": true,
              "abs_max": 1.5126953125,
              "mean_abs": 0.07670616958239407
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "5f39205b1ef9242b262317859923ee00e629c556178056e22cc183f8872f55f1",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.254286467539032
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "e40d0bccf2a8eadf98cdd61f972c2b752d7f8a8cde0052108789c57d48912481",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.013471950795065
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "841baf4c8c118d60f377d3f565304f4664622a0806a6291d301ec73a58fc2f1f",
              "finite": true,
              "abs_max": 45.53125,
              "mean_abs": 1.3923743067593932
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "shape": [
                8,
                256,
                128
              ],
              "length": 262144,
              "sha256": "0404d6cd391fce6231631a760dcec5b23caf75dcc574a74737dbf3fcdb23f882",
              "finite": true,
              "abs_max": 172.75,
              "mean_abs": 14.02192590638856
            }
          ]
        },
        {
          "index": 2,
          "start": 256,
          "end": 260,
          "past_len": 256,
          "mask_len": 260,
          "embeddings": {
            "length": 8192,
            "sha256": "dea424f1ae3e3c41023b232e45be0a905fb9bca3d6ee3df42910dbefd9a87cbe",
            "finite": true,
            "abs_max": 0.11181640625,
            "mean_abs": 0.025463479083555285
          },
          "logits": {
            "length": 152680,
            "sha256": "e0d794d4fe2d8ecfd937f8f13f9852fc762858b769f4f8378281f5759f51a886",
            "finite": true,
            "abs_max": 23.71875,
            "mean_abs": 5.144230435882325
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.71875,
          "hidden": {
            "length": 2048,
            "sha256": "6fa7e8420e7eff9ea24fa193f16011e5079491f01472b1d2738d0b18be8af877",
            "finite": true,
            "abs_max": 352.75,
            "mean_abs": 82.2435302734375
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
              "sha256": "b0a245b673617c0da20cede6f065dddc5f0611c84093d15d2403b213eccd3d92",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.252743503680372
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
              "sha256": "f40029379f5ba7ae17bb0aedabd6b4bbb492119eb4cd2cc8a3464abf62d7d52d",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.0134909596101631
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
              "sha256": "7ae25466ee8eead786ae6ba39015f07aa0e2890313af8391de5ae76de731eff4",
              "finite": true,
              "abs_max": 45.53125,
              "mean_abs": 1.391686689805759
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
              "sha256": "6b8ab97baea549d4aceb2fc1113fabd4640684a884c4bb26140bd50e9cb3d715",
              "finite": true,
              "abs_max": 173.625,
              "mean_abs": 14.184525694991596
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
          "sha256": "b0a245b673617c0da20cede6f065dddc5f0611c84093d15d2403b213eccd3d92",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.252743503680372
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
          "sha256": "f40029379f5ba7ae17bb0aedabd6b4bbb492119eb4cd2cc8a3464abf62d7d52d",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 1.0134909596101631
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
          "sha256": "7ae25466ee8eead786ae6ba39015f07aa0e2890313af8391de5ae76de731eff4",
          "finite": true,
          "abs_max": 45.53125,
          "mean_abs": 1.391686689805759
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
          "sha256": "6b8ab97baea549d4aceb2fc1113fabd4640684a884c4bb26140bd50e9cb3d715",
          "finite": true,
          "abs_max": 173.625,
          "mean_abs": 14.184525694991596
        }
      ]
    },
    {
      "id": "v3_cpu_vision_cuda",
      "contract": "v3",
      "provider": "cpu",
      "policy": "cpu_only",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": false,
      "vision_source": "inject_cuda",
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
      "prefill_ms": 7389.783,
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
      "id": "v3_cpu_vision_cuda_emb_cpu",
      "contract": "v3",
      "provider": "cpu",
      "policy": "cpu_only",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": false,
      "vision_source": "inject_cuda",
      "vision_injected": true,
      "embedding_source": "inject_cuda_embed",
      "embedding_injected": true,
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
      "prefill_ms": 7329.499,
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
      "id": "v3_cpu_vision_cuda_emb_gpu",
      "contract": "v3",
      "provider": "cpu",
      "policy": "cpu_only",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": false,
      "vision_source": "inject_cuda",
      "vision_injected": true,
      "embedding_source": "inject_gpu_embed",
      "embedding_injected": true,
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
      "prefill_ms": 7396.556,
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
      "id": "v3_cuda_vision_cuda",
      "contract": "v3",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": false,
      "vision_source": "inject_cuda",
      "vision_injected": true,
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
      "prefill_ms": 67.59,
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
      "id": "v3_cuda_vision_cuda_emb_cpu",
      "contract": "v3",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": false,
      "vision_source": "inject_cuda",
      "vision_injected": true,
      "embedding_source": "inject_cuda_embed",
      "embedding_injected": true,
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
      "prefill_ms": 57.505,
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
      "id": "v3_cuda_vision_cuda_emb_gpu",
      "contract": "v3",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": false,
      "vision_source": "inject_cuda",
      "vision_injected": true,
      "embedding_source": "inject_gpu_embed",
      "embedding_injected": true,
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
      "prefill_ms": 57.595,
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
      "id": "v3_cuda_vision_cpu",
      "contract": "v3",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "embed_on_gpu": false,
      "vision_source": "inject_cpu",
      "vision_injected": true,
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
      "prefill_ms": 55.955,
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
        "sha256": "52d156c3eb523996956ff13d6c5451a587d4be283e28e7decfde7cc24291c1f7",
        "finite": true,
        "abs_max": 23.703125,
        "mean_abs": 5.145816819451384
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.703125,
      "hidden": {
        "length": 2048,
        "sha256": "dc0e183e70119200eed55fcab5cde0397fd1959498dfed053888544759eda85e",
        "finite": true,
        "abs_max": 352.5,
        "mean_abs": 82.23491287231445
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
            "sha256": "52d156c3eb523996956ff13d6c5451a587d4be283e28e7decfde7cc24291c1f7",
            "finite": true,
            "abs_max": 23.703125,
            "mean_abs": 5.145816819451384
          },
          "logits_top1_id": 152670,
          "logits_top1_value": 23.703125,
          "hidden": {
            "length": 2048,
            "sha256": "dc0e183e70119200eed55fcab5cde0397fd1959498dfed053888544759eda85e",
            "finite": true,
            "abs_max": 352.5,
            "mean_abs": 82.23491287231445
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
              "sha256": "7bbd345357a44b362fe72f38d6ff456cbd75da288cf4f17ac986f5ccca3af6fd",
              "finite": true,
              "abs_max": 436.75,
              "mean_abs": 3.8980720077986075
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
              "sha256": "8bc4db169dcddb151abdd91d8cb6d4df672046a9defcb90ebe97504747026cad",
              "finite": true,
              "abs_max": 1.5126953125,
              "mean_abs": 0.07694982958111303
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
              "sha256": "4ac78232c24bc33c915a54b48aed8dbe4be50df922be0d878affce2bf2914026",
              "finite": true,
              "abs_max": 24,
              "mean_abs": 1.2527985057278643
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
              "sha256": "dd79619cf28f4e25dd56578807d22a365a9cf01948967c89074176413a35c94a",
              "finite": true,
              "abs_max": 71.875,
              "mean_abs": 1.0135141555356453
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
              "sha256": "c8fc35468e4f457ce63de3b508ea36095cec0cc2a8994facdb7a100309c7c5c0",
              "finite": true,
              "abs_max": 45.59375,
              "mean_abs": 1.3917336158241735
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
              "sha256": "d2edd6f1019658b584b17361a01a33bd6139999c6a12ea2dfaa9289a5d8e3b68",
              "finite": true,
              "abs_max": 173.5,
              "mean_abs": 14.18063090427022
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
          "sha256": "7bbd345357a44b362fe72f38d6ff456cbd75da288cf4f17ac986f5ccca3af6fd",
          "finite": true,
          "abs_max": 436.75,
          "mean_abs": 3.8980720077986075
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
          "sha256": "8bc4db169dcddb151abdd91d8cb6d4df672046a9defcb90ebe97504747026cad",
          "finite": true,
          "abs_max": 1.5126953125,
          "mean_abs": 0.07694982958111303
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
          "sha256": "4ac78232c24bc33c915a54b48aed8dbe4be50df922be0d878affce2bf2914026",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.2527985057278643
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
          "sha256": "dd79619cf28f4e25dd56578807d22a365a9cf01948967c89074176413a35c94a",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 1.0135141555356453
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
          "sha256": "c8fc35468e4f457ce63de3b508ea36095cec0cc2a8994facdb7a100309c7c5c0",
          "finite": true,
          "abs_max": 45.59375,
          "mean_abs": 1.3917336158241735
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
          "sha256": "d2edd6f1019658b584b17361a01a33bd6139999c6a12ea2dfaa9289a5d8e3b68",
          "finite": true,
          "abs_max": 173.5,
          "mean_abs": 14.18063090427022
        }
      ]
    },
    {
      "id": "v3_cuda_single_ecpu_fresh",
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
      "prefill_ms": 59.968,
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
    }
  ],
  "comparisons": [
    {
      "id": "det_v3_cuda_ecpu_fresh",
      "category": "determinism",
      "a": "v3_cuda_single_ecpu",
      "b": "v3_cuda_single_ecpu_fresh",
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
      "id": "embed_v3_single_cpu_vs_gpu",
      "category": "embed_placement",
      "a": "v3_cuda_single_ecpu",
      "b": "v3_cuda_single_egpu",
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
      "id": "embed_v4_single_cpu_vs_gpu",
      "category": "embed_placement",
      "a": "v4_cuda_single_ecpu",
      "b": "v4_cuda_single_egpu",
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
      "id": "embed_v3_chunk128_cpu_vs_gpu",
      "category": "embed_placement",
      "a": "v3_cuda_chunk128",
      "b": "v3_cuda_chunk128_egpu",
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
      "id": "provider_v3_total",
      "category": "provider_decomposition",
      "a": "v3_cpu_single",
      "b": "v3_cuda_single_ecpu",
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
      "id": "cross_v3_cpu_native_vs_vision_cuda",
      "category": "provider_decomposition",
      "a": "v3_cpu_single",
      "b": "v3_cpu_vision_cuda",
      "logits": {
        "exact": false,
        "max_abs_diff": 0.015625,
        "mean_abs_diff": 0.002639906411321494,
        "cosine": 0.9999997983738192,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.71875,
        "top1_value_b": 23.71875
      },
      "hidden": {
        "exact": false,
        "max_abs_diff": 0.59375,
        "mean_abs_diff": 0.07773667573928833,
        "cosine": 0.9999994608798404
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
          "mean_abs_diff": 0.005953358855689517
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.02620697021484375,
          "mean_abs_diff": 0.0003755813748844398
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.92041015625,
          "mean_abs_diff": 0.004043535550366729
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.802734375,
          "mean_abs_diff": 0.004543989351189409
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.96875,
          "mean_abs_diff": 0.006502895477639797
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 5.65625,
          "mean_abs_diff": 0.09626669787954037
        }
      ],
      "chunk_outputs_exact": false
    },
    {
      "id": "cross_v3_cpu_vision_vs_inject_cpu_embed",
      "category": "cross_feed",
      "a": "v3_cpu_vision_cuda",
      "b": "v3_cpu_vision_cuda_emb_cpu",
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
      "id": "cross_v3_cpu_inject_cpu_vs_gpu_embed",
      "category": "cross_feed",
      "a": "v3_cpu_vision_cuda_emb_cpu",
      "b": "v3_cpu_vision_cuda_emb_gpu",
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
      "id": "cross_v3_cuda_vision_override",
      "category": "cross_feed",
      "a": "v3_cuda_single_ecpu",
      "b": "v3_cuda_vision_cuda",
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
      "id": "cross_v3_cuda_inject_cpu_embed",
      "category": "cross_feed",
      "a": "v3_cuda_single_ecpu",
      "b": "v3_cuda_vision_cuda_emb_cpu",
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
      "id": "cross_v3_cuda_inject_gpu_embed",
      "category": "cross_feed",
      "a": "v3_cuda_single_ecpu",
      "b": "v3_cuda_vision_cuda_emb_gpu",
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
      "id": "cross_v3_cuda_with_cpu_vision",
      "category": "provider_decomposition",
      "a": "v3_cuda_single_ecpu",
      "b": "v3_cuda_vision_cpu",
      "logits": {
        "exact": false,
        "max_abs_diff": 0.04296875,
        "mean_abs_diff": 0.0067710496491089145,
        "cosine": 0.9999989003355758,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.71875,
        "top1_value_b": 23.703125
      },
      "hidden": {
        "exact": false,
        "max_abs_diff": 1.09375,
        "mean_abs_diff": 0.1936349868774414,
        "cosine": 0.9999968832983228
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
          "mean_abs_diff": 0.005980077768953589
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.026214599609375,
          "mean_abs_diff": 0.00037711908181126304
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.916015625,
          "mean_abs_diff": 0.004641304298330887
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.8203125,
          "mean_abs_diff": 0.00525760064595558
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.9833984375,
          "mean_abs_diff": 0.008181785408613416
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 5.6328125,
          "mean_abs_diff": 0.12357533910678914
        }
      ],
      "chunk_outputs_exact": false
    },
    {
      "id": "cross_v3_decoder_fixed_vision_embed",
      "category": "provider_decomposition",
      "a": "v3_cpu_vision_cuda_emb_cpu",
      "b": "v3_cuda_vision_cuda_emb_cpu",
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
      "id": "chunk_v3_cpu_64",
      "category": "chunking",
      "a": "v3_cpu_single",
      "b": "v3_cpu_chunk64",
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
      "chunk_outputs_exact": false
    },
    {
      "id": "chunk_v3_cpu_128",
      "category": "chunking",
      "a": "v3_cpu_single",
      "b": "v3_cpu_chunk128",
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
      "chunk_outputs_exact": false
    },
    {
      "id": "chunk_v3_cpu_256",
      "category": "chunking",
      "a": "v3_cpu_single",
      "b": "v3_cpu_chunk256",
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
      "chunk_outputs_exact": false
    },
    {
      "id": "chunk_v3_cuda_64",
      "category": "chunking",
      "a": "v3_cuda_single_ecpu",
      "b": "v3_cuda_chunk64",
      "logits": {
        "exact": false,
        "max_abs_diff": 0.048828125,
        "mean_abs_diff": 0.006428273313014895,
        "cosine": 0.9999989696280052,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.71875,
        "top1_value_b": 23.703125
      },
      "hidden": {
        "exact": false,
        "max_abs_diff": 0.875,
        "mean_abs_diff": 0.19191265106201172,
        "cosine": 0.999997032754328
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
          "mean_abs_diff": 0.0004733700397012469
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.0009765625,
          "mean_abs_diff": 0.000010857310217733567
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.0751953125,
          "mean_abs_diff": 0.0017410997043883142
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.0625,
          "mean_abs_diff": 0.0019408681770213521
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.125,
          "mean_abs_diff": 0.004233309170544649
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.859375,
          "mean_abs_diff": 0.06575504238829195
        }
      ],
      "chunk_outputs_exact": false
    },
    {
      "id": "chunk_v3_cuda_128",
      "category": "chunking",
      "a": "v3_cuda_single_ecpu",
      "b": "v3_cuda_chunk128",
      "logits": {
        "exact": false,
        "max_abs_diff": 0.046875,
        "mean_abs_diff": 0.007691299306696736,
        "cosine": 0.9999987160505676,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.71875,
        "top1_value_b": 23.71875
      },
      "hidden": {
        "exact": false,
        "max_abs_diff": 0.875,
        "mean_abs_diff": 0.21257972717285156,
        "cosine": 0.999996388571116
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
          "exact": false,
          "max_abs_diff": 0.06640625,
          "mean_abs_diff": 0.0017337213941993048
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.0625,
          "mean_abs_diff": 0.001939680591189804
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.125,
          "mean_abs_diff": 0.00415510847278011
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.9375,
          "mean_abs_diff": 0.0645366640703287
        }
      ],
      "chunk_outputs_exact": false
    },
    {
      "id": "chunk_v3_cuda_256",
      "category": "chunking",
      "a": "v3_cuda_single_ecpu",
      "b": "v3_cuda_chunk256",
      "logits": {
        "exact": false,
        "max_abs_diff": 0.0390625,
        "mean_abs_diff": 0.00660137644855958,
        "cosine": 0.9999989490739117,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.71875,
        "top1_value_b": 23.71875
      },
      "hidden": {
        "exact": false,
        "max_abs_diff": 0.875,
        "mean_abs_diff": 0.18882513046264648,
        "cosine": 0.9999970506047356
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
          "exact": false,
          "max_abs_diff": 0.0390625,
          "mean_abs_diff": 0.0017731290391216484
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.0625,
          "mean_abs_diff": 0.0019821498659439384
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.1796875,
          "mean_abs_diff": 0.0045452307217951435
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 1.1953125,
          "mean_abs_diff": 0.07055509843003864
        }
      ],
      "chunk_outputs_exact": false
    },
    {
      "id": "chunk_v4_cpu_64",
      "category": "chunking",
      "a": "v4_cpu_single",
      "b": "v4_cpu_chunk64",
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
      "chunk_outputs_exact": false
    },
    {
      "id": "chunk_v4_cpu_128",
      "category": "chunking",
      "a": "v4_cpu_single",
      "b": "v4_cpu_chunk128",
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
      "chunk_outputs_exact": false
    },
    {
      "id": "chunk_v4_cpu_256",
      "category": "chunking",
      "a": "v4_cpu_single",
      "b": "v4_cpu_chunk256",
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
      "chunk_outputs_exact": false
    },
    {
      "id": "chunk_v4_cuda_64",
      "category": "chunking",
      "a": "v4_cuda_single_ecpu",
      "b": "v4_cuda_chunk64",
      "logits": {
        "exact": false,
        "max_abs_diff": 0.052734375,
        "mean_abs_diff": 0.00790092969498211,
        "cosine": 0.9999984948547891,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.71875,
        "top1_value_b": 23.71875
      },
      "hidden": {
        "exact": false,
        "max_abs_diff": 1,
        "mean_abs_diff": 0.23254966735839844,
        "cosine": 0.9999955933567145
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
          "mean_abs_diff": 0.0004733700397012469
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.0009765625,
          "mean_abs_diff": 0.000010857310217733567
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.0859375,
          "mean_abs_diff": 0.001771558233975576
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.078125,
          "mean_abs_diff": 0.0019674920078474457
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.109375,
          "mean_abs_diff": 0.00425273079980308
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.921875,
          "mean_abs_diff": 0.06629715898374203
        }
      ],
      "chunk_outputs_exact": false
    },
    {
      "id": "chunk_v4_cuda_128",
      "category": "chunking",
      "a": "v4_cuda_single_ecpu",
      "b": "v4_cuda_chunk128",
      "logits": {
        "exact": false,
        "max_abs_diff": 0.05078125,
        "mean_abs_diff": 0.007915159144075498,
        "cosine": 0.9999984729542131,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.71875,
        "top1_value_b": 23.703125
      },
      "hidden": {
        "exact": false,
        "max_abs_diff": 1.25,
        "mean_abs_diff": 0.2364940643310547,
        "cosine": 0.9999954243494814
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
          "exact": false,
          "max_abs_diff": 0.130859375,
          "mean_abs_diff": 0.0017537075224726532
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.11328125,
          "mean_abs_diff": 0.001955220845859283
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.203125,
          "mean_abs_diff": 0.00421779483753758
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 1.078125,
          "mean_abs_diff": 0.0657947221316415
        }
      ],
      "chunk_outputs_exact": false
    },
    {
      "id": "chunk_v4_cuda_256",
      "category": "chunking",
      "a": "v4_cuda_single_ecpu",
      "b": "v4_cuda_chunk256",
      "logits": {
        "exact": false,
        "max_abs_diff": 0.0390625,
        "mean_abs_diff": 0.0066049391471624435,
        "cosine": 0.9999989145324623,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.71875,
        "top1_value_b": 23.703125
      },
      "hidden": {
        "exact": false,
        "max_abs_diff": 1.25,
        "mean_abs_diff": 0.2005171775817871,
        "cosine": 0.9999967604675613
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
          "exact": false,
          "max_abs_diff": 0.05078125,
          "mean_abs_diff": 0.0017926655246320968
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0.078125,
          "mean_abs_diff": 0.00201624300030884
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0.1875,
          "mean_abs_diff": 0.0044905752375668205
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 1.21875,
          "mean_abs_diff": 0.06954811113873102
        }
      ],
      "chunk_outputs_exact": false
    }
  ],
  "analysis": {
    "chunk_rows": [
      {
        "contract": "v3",
        "provider": "cpu",
        "chunk_tokens": 64,
        "base_id": "v3_cpu_single",
        "prefill_chunks": 5,
        "attention_mask_lengths": [
          260,
          260,
          260,
          260,
          260
        ],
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
        "chunk_embeddings": [
          {
            "index": 0,
            "start": 0,
            "end": 64,
            "mask_len": 260,
            "embeddings": {
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          },
          {
            "index": 1,
            "start": 64,
            "end": 128,
            "mask_len": 260,
            "embeddings": {
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          },
          {
            "index": 2,
            "start": 128,
            "end": 192,
            "mask_len": 260,
            "embeddings": {
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          },
          {
            "index": 3,
            "start": 192,
            "end": 256,
            "mask_len": 260,
            "embeddings": {
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          },
          {
            "index": 4,
            "start": 256,
            "end": 260,
            "mask_len": 260,
            "embeddings": {
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          }
        ],
        "kv_chunk_prefix": [
          [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          ],
          [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          ],
          [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          ],
          [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          ],
          [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          ]
        ]
      },
      {
        "contract": "v3",
        "provider": "cpu",
        "chunk_tokens": 128,
        "base_id": "v3_cpu_single",
        "prefill_chunks": 3,
        "attention_mask_lengths": [
          260,
          260,
          260
        ],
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
        "chunk_embeddings": [
          {
            "index": 0,
            "start": 0,
            "end": 128,
            "mask_len": 260,
            "embeddings": {
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          },
          {
            "index": 1,
            "start": 128,
            "end": 256,
            "mask_len": 260,
            "embeddings": {
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          },
          {
            "index": 2,
            "start": 256,
            "end": 260,
            "mask_len": 260,
            "embeddings": {
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          }
        ],
        "kv_chunk_prefix": [
          [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          ],
          [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          ],
          [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          ]
        ]
      },
      {
        "contract": "v3",
        "provider": "cpu",
        "chunk_tokens": 256,
        "base_id": "v3_cpu_single",
        "prefill_chunks": 2,
        "attention_mask_lengths": [
          260,
          260
        ],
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
        "chunk_embeddings": [
          {
            "index": 0,
            "start": 0,
            "end": 256,
            "mask_len": 260,
            "embeddings": {
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          },
          {
            "index": 1,
            "start": 256,
            "end": 260,
            "mask_len": 260,
            "embeddings": {
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          }
        ],
        "kv_chunk_prefix": [
          [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          ],
          [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          ]
        ]
      },
      {
        "contract": "v3",
        "provider": "cuda",
        "chunk_tokens": 64,
        "base_id": "v3_cuda_single_ecpu",
        "prefill_chunks": 5,
        "attention_mask_lengths": [
          260,
          260,
          260,
          260,
          260
        ],
        "logits": {
          "exact": false,
          "max_abs_diff": 0.048828125,
          "mean_abs_diff": 0.006428273313014895,
          "cosine": 0.9999989696280052,
          "top1_a": 152670,
          "top1_b": 152670,
          "top1_equal": true,
          "top1_value_a": 23.703125,
          "top1_value_b": 23.71875
        },
        "hidden": {
          "exact": false,
          "max_abs_diff": 0.875,
          "mean_abs_diff": 0.19191265106201172,
          "cosine": 0.999997032754328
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
        "kv": [
          {
            "name": "present_key_values.0.key",
            "layer": 0,
            "kind": "key",
            "exact": false,
            "max_abs_diff": 0.5,
            "mean_abs_diff": 0.0004733700397012469
          },
          {
            "name": "present_key_values.0.value",
            "layer": 0,
            "kind": "value",
            "exact": false,
            "max_abs_diff": 0.0009765625,
            "mean_abs_diff": 0.000010857310217733567
          },
          {
            "name": "present_key_values.13.key",
            "layer": 13,
            "kind": "key",
            "exact": false,
            "max_abs_diff": 0.0751953125,
            "mean_abs_diff": 0.0017410997043883142
          },
          {
            "name": "present_key_values.13.value",
            "layer": 13,
            "kind": "value",
            "exact": false,
            "max_abs_diff": 0.0625,
            "mean_abs_diff": 0.0019408681770213521
          },
          {
            "name": "present_key_values.27.key",
            "layer": 27,
            "kind": "key",
            "exact": false,
            "max_abs_diff": 0.125,
            "mean_abs_diff": 0.004233309170544649
          },
          {
            "name": "present_key_values.27.value",
            "layer": 27,
            "kind": "value",
            "exact": false,
            "max_abs_diff": 0.859375,
            "mean_abs_diff": 0.06575504238829195
          }
        ],
        "chunk_embeddings": [
          {
            "index": 0,
            "start": 0,
            "end": 64,
            "mask_len": 260,
            "embeddings": {
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          },
          {
            "index": 1,
            "start": 64,
            "end": 128,
            "mask_len": 260,
            "embeddings": {
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          },
          {
            "index": 2,
            "start": 128,
            "end": 192,
            "mask_len": 260,
            "embeddings": {
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          },
          {
            "index": 3,
            "start": 192,
            "end": 256,
            "mask_len": 260,
            "embeddings": {
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          },
          {
            "index": 4,
            "start": 256,
            "end": 260,
            "mask_len": 260,
            "embeddings": {
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          }
        ],
        "kv_chunk_prefix": [
          [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "exact": false,
              "max_abs_diff": 0.25,
              "mean_abs_diff": 0.0004455823000171222,
              "cosine": 0.9999999687737257
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "exact": false,
              "max_abs_diff": 0.0009765625,
              "mean_abs_diff": 0.000011240307685511652,
              "cosine": 0.9999999638102414
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "exact": false,
              "max_abs_diff": 0.0234375,
              "mean_abs_diff": 0.0015226092518787482,
              "cosine": 0.9999992392916759
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "exact": false,
              "max_abs_diff": 0.03125,
              "mean_abs_diff": 0.001654748428336461,
              "cosine": 0.9999992438964815
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "exact": false,
              "max_abs_diff": 0.125,
              "mean_abs_diff": 0.003883565318574256,
              "cosine": 0.9999975138413889
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "exact": false,
              "max_abs_diff": 0.859375,
              "mean_abs_diff": 0.06071469645394245,
              "cosine": 0.9999895715867702
            }
          ],
          [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "exact": false,
              "max_abs_diff": 0.5,
              "mean_abs_diff": 0.00048108869941643206,
              "cosine": 0.9999999649245904
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "exact": false,
              "max_abs_diff": 0.0009765625,
              "mean_abs_diff": 0.000011016778898920165,
              "cosine": 0.999999962115793
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "exact": false,
              "max_abs_diff": 0.03125,
              "mean_abs_diff": 0.0015952771314005076,
              "cosine": 0.9999991701552712
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "exact": false,
              "max_abs_diff": 0.03125,
              "mean_abs_diff": 0.0017149844388768543,
              "cosine": 0.9999989416439179
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "exact": false,
              "max_abs_diff": 0.125,
              "mean_abs_diff": 0.003950875775444729,
              "cosine": 0.999997860292432
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "exact": false,
              "max_abs_diff": 0.859375,
              "mean_abs_diff": 0.05994698503354812,
              "cosine": 0.9999894589222119
            }
          ],
          [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "exact": false,
              "max_abs_diff": 0.5,
              "mean_abs_diff": 0.00048516524050986237,
              "cosine": 0.9999999658467476
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "exact": false,
              "max_abs_diff": 0.0009765625,
              "mean_abs_diff": 0.000010913861842709593,
              "cosine": 0.9999999617693682
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "exact": false,
              "max_abs_diff": 0.0390625,
              "mean_abs_diff": 0.0016283288514387095,
              "cosine": 0.9999991439606672
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "exact": false,
              "max_abs_diff": 0.03125,
              "mean_abs_diff": 0.0017453428445151076,
              "cosine": 0.9999987745381393
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "exact": false,
              "max_abs_diff": 0.125,
              "mean_abs_diff": 0.004116276114776459,
              "cosine": 0.9999978857133685
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "exact": false,
              "max_abs_diff": 0.859375,
              "mean_abs_diff": 0.06273550304619373,
              "cosine": 0.9999883433820426
            }
          ],
          [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "exact": false,
              "max_abs_diff": 0.5,
              "mean_abs_diff": 0.00048076644657157885,
              "cosine": 0.9999999662855547
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "exact": false,
              "max_abs_diff": 0.0009765625,
              "mean_abs_diff": 0.000011026955689885654,
              "cosine": 0.9999999618616704
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "exact": false,
              "max_abs_diff": 0.0751953125,
              "mean_abs_diff": 0.001721430137877178,
              "cosine": 0.9999990266246799
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "exact": false,
              "max_abs_diff": 0.0625,
              "mean_abs_diff": 0.0019128981853100413,
              "cosine": 0.9999985406162586
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "exact": false,
              "max_abs_diff": 0.125,
              "mean_abs_diff": 0.004242832216505121,
              "cosine": 0.9999977044266056
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "exact": false,
              "max_abs_diff": 0.859375,
              "mean_abs_diff": 0.06560360868502357,
              "cosine": 0.9999876695622432
            }
          ],
          [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "exact": false,
              "max_abs_diff": 0.5,
              "mean_abs_diff": 0.0004733700397012469,
              "cosine": 0.9999999665639184
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "exact": false,
              "max_abs_diff": 0.0009765625,
              "mean_abs_diff": 0.000010857310217733567,
              "cosine": 0.9999999630373899
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "exact": false,
              "max_abs_diff": 0.0751953125,
              "mean_abs_diff": 0.0017410997043883142,
              "cosine": 0.9999989983408903
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "exact": false,
              "max_abs_diff": 0.0625,
              "mean_abs_diff": 0.0019408681770213521,
              "cosine": 0.9999984833945105
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "exact": false,
              "max_abs_diff": 0.125,
              "mean_abs_diff": 0.004233309170544649,
              "cosine": 0.9999976980540122
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "exact": false,
              "max_abs_diff": 0.859375,
              "mean_abs_diff": 0.06575504238829195,
              "cosine": 0.9999880029992957
            }
          ]
        ]
      },
      {
        "contract": "v3",
        "provider": "cuda",
        "chunk_tokens": 128,
        "base_id": "v3_cuda_single_ecpu",
        "prefill_chunks": 3,
        "attention_mask_lengths": [
          260,
          260,
          260
        ],
        "logits": {
          "exact": false,
          "max_abs_diff": 0.046875,
          "mean_abs_diff": 0.007691299306696736,
          "cosine": 0.9999987160505676,
          "top1_a": 152670,
          "top1_b": 152670,
          "top1_equal": true,
          "top1_value_a": 23.71875,
          "top1_value_b": 23.71875
        },
        "hidden": {
          "exact": false,
          "max_abs_diff": 0.875,
          "mean_abs_diff": 0.21257972717285156,
          "cosine": 0.999996388571116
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
            "exact": false,
            "max_abs_diff": 0.06640625,
            "mean_abs_diff": 0.0017337213941993048
          },
          {
            "name": "present_key_values.13.value",
            "layer": 13,
            "kind": "value",
            "exact": false,
            "max_abs_diff": 0.0625,
            "mean_abs_diff": 0.001939680591189804
          },
          {
            "name": "present_key_values.27.key",
            "layer": 27,
            "kind": "key",
            "exact": false,
            "max_abs_diff": 0.125,
            "mean_abs_diff": 0.00415510847278011
          },
          {
            "name": "present_key_values.27.value",
            "layer": 27,
            "kind": "value",
            "exact": false,
            "max_abs_diff": 0.9375,
            "mean_abs_diff": 0.0645366640703287
          }
        ],
        "chunk_embeddings": [
          {
            "index": 0,
            "start": 0,
            "end": 128,
            "mask_len": 260,
            "embeddings": {
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          },
          {
            "index": 1,
            "start": 128,
            "end": 256,
            "mask_len": 260,
            "embeddings": {
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          },
          {
            "index": 2,
            "start": 256,
            "end": 260,
            "mask_len": 260,
            "embeddings": {
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          }
        ],
        "kv_chunk_prefix": [
          [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "exact": false,
              "max_abs_diff": 0.0234375,
              "mean_abs_diff": 0.0015923350947559811,
              "cosine": 0.9999991852113687
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "exact": false,
              "max_abs_diff": 0.0625,
              "mean_abs_diff": 0.001720810957976937,
              "cosine": 0.9999989283395534
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "exact": false,
              "max_abs_diff": 0.125,
              "mean_abs_diff": 0.003933972193408408,
              "cosine": 0.9999978829161479
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "exact": false,
              "max_abs_diff": 0.78125,
              "mean_abs_diff": 0.05978904856556255,
              "cosine": 0.999989513331848
            }
          ],
          [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "exact": false,
              "max_abs_diff": 0.06640625,
              "mean_abs_diff": 0.001714075546942695,
              "cosine": 0.9999990395527046
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "exact": false,
              "max_abs_diff": 0.0625,
              "mean_abs_diff": 0.001912588588311337,
              "cosine": 0.9999985461885919
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "exact": false,
              "max_abs_diff": 0.125,
              "mean_abs_diff": 0.004166793732110818,
              "cosine": 0.9999977773444431
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "exact": false,
              "max_abs_diff": 0.9375,
              "mean_abs_diff": 0.06437535466238842,
              "cosine": 0.9999879923610518
            }
          ],
          [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "exact": false,
              "max_abs_diff": 0.06640625,
              "mean_abs_diff": 0.0017337213941993048,
              "cosine": 0.999999012106784
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "exact": false,
              "max_abs_diff": 0.0625,
              "mean_abs_diff": 0.001939680591189804,
              "cosine": 0.9999984928739828
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "exact": false,
              "max_abs_diff": 0.125,
              "mean_abs_diff": 0.00415510847278011,
              "cosine": 0.9999977738306863
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "exact": false,
              "max_abs_diff": 0.9375,
              "mean_abs_diff": 0.0645366640703287,
              "cosine": 0.9999883131302639
            }
          ]
        ]
      },
      {
        "contract": "v3",
        "provider": "cuda",
        "chunk_tokens": 256,
        "base_id": "v3_cuda_single_ecpu",
        "prefill_chunks": 2,
        "attention_mask_lengths": [
          260,
          260
        ],
        "logits": {
          "exact": false,
          "max_abs_diff": 0.0390625,
          "mean_abs_diff": 0.00660137644855958,
          "cosine": 0.9999989490739117,
          "top1_a": 152670,
          "top1_b": 152670,
          "top1_equal": true,
          "top1_value_a": 23.71875,
          "top1_value_b": 23.71875
        },
        "hidden": {
          "exact": false,
          "max_abs_diff": 0.875,
          "mean_abs_diff": 0.18882513046264648,
          "cosine": 0.9999970506047356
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
            "exact": false,
            "max_abs_diff": 0.0390625,
            "mean_abs_diff": 0.0017731290391216484
          },
          {
            "name": "present_key_values.13.value",
            "layer": 13,
            "kind": "value",
            "exact": false,
            "max_abs_diff": 0.0625,
            "mean_abs_diff": 0.0019821498659439384
          },
          {
            "name": "present_key_values.27.key",
            "layer": 27,
            "kind": "key",
            "exact": false,
            "max_abs_diff": 0.1796875,
            "mean_abs_diff": 0.0045452307217951435
          },
          {
            "name": "present_key_values.27.value",
            "layer": 27,
            "kind": "value",
            "exact": false,
            "max_abs_diff": 1.1953125,
            "mean_abs_diff": 0.07055509843003864
          }
        ],
        "chunk_embeddings": [
          {
            "index": 0,
            "start": 0,
            "end": 256,
            "mask_len": 260,
            "embeddings": {
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          },
          {
            "index": 1,
            "start": 256,
            "end": 260,
            "mask_len": 260,
            "embeddings": {
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          }
        ],
        "kv_chunk_prefix": [
          [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "exact": false,
              "max_abs_diff": 0.0390625,
              "mean_abs_diff": 0.0017522101568374637,
              "cosine": 0.9999990234460291
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "exact": false,
              "max_abs_diff": 0.0625,
              "mean_abs_diff": 0.0019528268810518057,
              "cosine": 0.9999985675182361
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "exact": false,
              "max_abs_diff": 0.1796875,
              "mean_abs_diff": 0.004564856500337555,
              "cosine": 0.999997325662552
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "exact": false,
              "max_abs_diff": 1.1953125,
              "mean_abs_diff": 0.07061597986103152,
              "cosine": 0.9999855487229995
            }
          ],
          [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "exact": false,
              "max_abs_diff": 0.0390625,
              "mean_abs_diff": 0.0017731290391216484,
              "cosine": 0.9999989911656918
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "exact": false,
              "max_abs_diff": 0.0625,
              "mean_abs_diff": 0.0019821498659439384,
              "cosine": 0.9999985060672827
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "exact": false,
              "max_abs_diff": 0.1796875,
              "mean_abs_diff": 0.0045452307217951435,
              "cosine": 0.9999973301022183
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "exact": false,
              "max_abs_diff": 1.1953125,
              "mean_abs_diff": 0.07055509843003864,
              "cosine": 0.9999860328105799
            }
          ]
        ]
      },
      {
        "contract": "v4",
        "provider": "cpu",
        "chunk_tokens": 64,
        "base_id": "v4_cpu_single",
        "prefill_chunks": 5,
        "attention_mask_lengths": [
          64,
          128,
          192,
          256,
          260
        ],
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
        "chunk_embeddings": [
          {
            "index": 0,
            "start": 0,
            "end": 64,
            "mask_len": 64,
            "embeddings": {
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          },
          {
            "index": 1,
            "start": 64,
            "end": 128,
            "mask_len": 128,
            "embeddings": {
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          },
          {
            "index": 2,
            "start": 128,
            "end": 192,
            "mask_len": 192,
            "embeddings": {
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          },
          {
            "index": 3,
            "start": 192,
            "end": 256,
            "mask_len": 256,
            "embeddings": {
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          },
          {
            "index": 4,
            "start": 256,
            "end": 260,
            "mask_len": 260,
            "embeddings": {
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          }
        ],
        "kv_chunk_prefix": [
          [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          ],
          [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          ],
          [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          ],
          [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          ],
          [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          ]
        ]
      },
      {
        "contract": "v4",
        "provider": "cpu",
        "chunk_tokens": 128,
        "base_id": "v4_cpu_single",
        "prefill_chunks": 3,
        "attention_mask_lengths": [
          128,
          256,
          260
        ],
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
        "chunk_embeddings": [
          {
            "index": 0,
            "start": 0,
            "end": 128,
            "mask_len": 128,
            "embeddings": {
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          },
          {
            "index": 1,
            "start": 128,
            "end": 256,
            "mask_len": 256,
            "embeddings": {
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          },
          {
            "index": 2,
            "start": 256,
            "end": 260,
            "mask_len": 260,
            "embeddings": {
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          }
        ],
        "kv_chunk_prefix": [
          [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          ],
          [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          ],
          [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          ]
        ]
      },
      {
        "contract": "v4",
        "provider": "cpu",
        "chunk_tokens": 256,
        "base_id": "v4_cpu_single",
        "prefill_chunks": 2,
        "attention_mask_lengths": [
          256,
          260
        ],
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
        "chunk_embeddings": [
          {
            "index": 0,
            "start": 0,
            "end": 256,
            "mask_len": 256,
            "embeddings": {
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          },
          {
            "index": 1,
            "start": 256,
            "end": 260,
            "mask_len": 260,
            "embeddings": {
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          }
        ],
        "kv_chunk_prefix": [
          [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          ],
          [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          ]
        ]
      },
      {
        "contract": "v4",
        "provider": "cuda",
        "chunk_tokens": 64,
        "base_id": "v4_cuda_single_ecpu",
        "prefill_chunks": 5,
        "attention_mask_lengths": [
          64,
          128,
          192,
          256,
          260
        ],
        "logits": {
          "exact": false,
          "max_abs_diff": 0.052734375,
          "mean_abs_diff": 0.00790092969498211,
          "cosine": 0.9999984948547891,
          "top1_a": 152670,
          "top1_b": 152670,
          "top1_equal": true,
          "top1_value_a": 23.71875,
          "top1_value_b": 23.71875
        },
        "hidden": {
          "exact": false,
          "max_abs_diff": 1,
          "mean_abs_diff": 0.23254966735839844,
          "cosine": 0.9999955933567145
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
        "kv": [
          {
            "name": "present_key_values.0.key",
            "layer": 0,
            "kind": "key",
            "exact": false,
            "max_abs_diff": 0.5,
            "mean_abs_diff": 0.0004733700397012469
          },
          {
            "name": "present_key_values.0.value",
            "layer": 0,
            "kind": "value",
            "exact": false,
            "max_abs_diff": 0.0009765625,
            "mean_abs_diff": 0.000010857310217733567
          },
          {
            "name": "present_key_values.13.key",
            "layer": 13,
            "kind": "key",
            "exact": false,
            "max_abs_diff": 0.0859375,
            "mean_abs_diff": 0.001771558233975576
          },
          {
            "name": "present_key_values.13.value",
            "layer": 13,
            "kind": "value",
            "exact": false,
            "max_abs_diff": 0.078125,
            "mean_abs_diff": 0.0019674920078474457
          },
          {
            "name": "present_key_values.27.key",
            "layer": 27,
            "kind": "key",
            "exact": false,
            "max_abs_diff": 0.109375,
            "mean_abs_diff": 0.00425273079980308
          },
          {
            "name": "present_key_values.27.value",
            "layer": 27,
            "kind": "value",
            "exact": false,
            "max_abs_diff": 0.921875,
            "mean_abs_diff": 0.06629715898374203
          }
        ],
        "chunk_embeddings": [
          {
            "index": 0,
            "start": 0,
            "end": 64,
            "mask_len": 64,
            "embeddings": {
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          },
          {
            "index": 1,
            "start": 64,
            "end": 128,
            "mask_len": 128,
            "embeddings": {
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          },
          {
            "index": 2,
            "start": 128,
            "end": 192,
            "mask_len": 192,
            "embeddings": {
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          },
          {
            "index": 3,
            "start": 192,
            "end": 256,
            "mask_len": 256,
            "embeddings": {
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          },
          {
            "index": 4,
            "start": 256,
            "end": 260,
            "mask_len": 260,
            "embeddings": {
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          }
        ],
        "kv_chunk_prefix": [
          [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "exact": false,
              "max_abs_diff": 0.25,
              "mean_abs_diff": 0.0004455823000171222,
              "cosine": 0.9999999687737257
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "exact": false,
              "max_abs_diff": 0.0009765625,
              "mean_abs_diff": 0.000011240307685511652,
              "cosine": 0.9999999638102414
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "exact": false,
              "max_abs_diff": 0.025390625,
              "mean_abs_diff": 0.0015619597397744656,
              "cosine": 0.99999919422418
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "exact": false,
              "max_abs_diff": 0.03125,
              "mean_abs_diff": 0.0016769876820035279,
              "cosine": 0.9999992209172504
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "exact": false,
              "max_abs_diff": 0.09375,
              "mean_abs_diff": 0.003833388604107313,
              "cosine": 0.9999976333266428
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "exact": false,
              "max_abs_diff": 0.8125,
              "mean_abs_diff": 0.06016755989548983,
              "cosine": 0.9999899404453509
            }
          ],
          [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "exact": false,
              "max_abs_diff": 0.5,
              "mean_abs_diff": 0.00048108869941643206,
              "cosine": 0.9999999649245904
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "exact": false,
              "max_abs_diff": 0.0009765625,
              "mean_abs_diff": 0.000011016778898920165,
              "cosine": 0.999999962115793
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "exact": false,
              "max_abs_diff": 0.037109375,
              "mean_abs_diff": 0.001625414501177147,
              "cosine": 0.9999991455155538
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "exact": false,
              "max_abs_diff": 0.03125,
              "mean_abs_diff": 0.0017358106360916281,
              "cosine": 0.9999989115073914
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "exact": false,
              "max_abs_diff": 0.09375,
              "mean_abs_diff": 0.003960658842970588,
              "cosine": 0.9999979050247304
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "exact": false,
              "max_abs_diff": 0.8125,
              "mean_abs_diff": 0.0602002134032773,
              "cosine": 0.9999895812613488
            }
          ],
          [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "exact": false,
              "max_abs_diff": 0.5,
              "mean_abs_diff": 0.00048516524050986237,
              "cosine": 0.9999999658467476
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "exact": false,
              "max_abs_diff": 0.0009765625,
              "mean_abs_diff": 0.000010913861842709593,
              "cosine": 0.9999999617693682
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "exact": false,
              "max_abs_diff": 0.037109375,
              "mean_abs_diff": 0.0016603880703769391,
              "cosine": 0.9999991167283712
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "exact": false,
              "max_abs_diff": 0.03125,
              "mean_abs_diff": 0.0017706972342542333,
              "cosine": 0.9999987290994502
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "exact": false,
              "max_abs_diff": 0.09375,
              "mean_abs_diff": 0.0041097234143308015,
              "cosine": 0.9999979235176566
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "exact": false,
              "max_abs_diff": 0.8125,
              "mean_abs_diff": 0.0625919571414973,
              "cosine": 0.9999886371440168
            }
          ],
          [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "exact": false,
              "max_abs_diff": 0.5,
              "mean_abs_diff": 0.00048076644657157885,
              "cosine": 0.9999999662855547
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "exact": false,
              "max_abs_diff": 0.0009765625,
              "mean_abs_diff": 0.000011026955689885654,
              "cosine": 0.9999999618616704
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "exact": false,
              "max_abs_diff": 0.0859375,
              "mean_abs_diff": 0.0017480973733654537,
              "cosine": 0.9999989908308903
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "exact": false,
              "max_abs_diff": 0.078125,
              "mean_abs_diff": 0.0019392245085327886,
              "cosine": 0.999998442882872
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "exact": false,
              "max_abs_diff": 0.109375,
              "mean_abs_diff": 0.004266975787231786,
              "cosine": 0.9999976871122691
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "exact": false,
              "max_abs_diff": 0.921875,
              "mean_abs_diff": 0.06625016739212697,
              "cosine": 0.9999873308296887
            }
          ],
          [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "exact": false,
              "max_abs_diff": 0.5,
              "mean_abs_diff": 0.0004733700397012469,
              "cosine": 0.9999999665639184
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "exact": false,
              "max_abs_diff": 0.0009765625,
              "mean_abs_diff": 0.000010857310217733567,
              "cosine": 0.9999999630373899
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "exact": false,
              "max_abs_diff": 0.0859375,
              "mean_abs_diff": 0.001771558233975576,
              "cosine": 0.9999989546493467
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "exact": false,
              "max_abs_diff": 0.078125,
              "mean_abs_diff": 0.0019674920078474457,
              "cosine": 0.9999983858449046
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "exact": false,
              "max_abs_diff": 0.109375,
              "mean_abs_diff": 0.00425273079980308,
              "cosine": 0.9999976868673923
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "exact": false,
              "max_abs_diff": 0.921875,
              "mean_abs_diff": 0.06629715898374203,
              "cosine": 0.9999877176351416
            }
          ]
        ]
      },
      {
        "contract": "v4",
        "provider": "cuda",
        "chunk_tokens": 128,
        "base_id": "v4_cuda_single_ecpu",
        "prefill_chunks": 3,
        "attention_mask_lengths": [
          128,
          256,
          260
        ],
        "logits": {
          "exact": false,
          "max_abs_diff": 0.05078125,
          "mean_abs_diff": 0.007915159144075498,
          "cosine": 0.9999984729542131,
          "top1_a": 152670,
          "top1_b": 152670,
          "top1_equal": true,
          "top1_value_a": 23.703125,
          "top1_value_b": 23.71875
        },
        "hidden": {
          "exact": false,
          "max_abs_diff": 1.25,
          "mean_abs_diff": 0.2364940643310547,
          "cosine": 0.9999954243494814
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
            "exact": false,
            "max_abs_diff": 0.130859375,
            "mean_abs_diff": 0.0017537075224726532
          },
          {
            "name": "present_key_values.13.value",
            "layer": 13,
            "kind": "value",
            "exact": false,
            "max_abs_diff": 0.11328125,
            "mean_abs_diff": 0.001955220845859283
          },
          {
            "name": "present_key_values.27.key",
            "layer": 27,
            "kind": "key",
            "exact": false,
            "max_abs_diff": 0.203125,
            "mean_abs_diff": 0.00421779483753758
          },
          {
            "name": "present_key_values.27.value",
            "layer": 27,
            "kind": "value",
            "exact": false,
            "max_abs_diff": 1.078125,
            "mean_abs_diff": 0.0657947221316415
          }
        ],
        "chunk_embeddings": [
          {
            "index": 0,
            "start": 0,
            "end": 128,
            "mask_len": 128,
            "embeddings": {
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          },
          {
            "index": 1,
            "start": 128,
            "end": 256,
            "mask_len": 256,
            "embeddings": {
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          },
          {
            "index": 2,
            "start": 256,
            "end": 260,
            "mask_len": 260,
            "embeddings": {
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          }
        ],
        "kv_chunk_prefix": [
          [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "exact": false,
              "max_abs_diff": 0.0390625,
              "mean_abs_diff": 0.0015827558036107803,
              "cosine": 0.999999193158119
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "exact": false,
              "max_abs_diff": 0.0625,
              "mean_abs_diff": 0.0016878429555617913,
              "cosine": 0.9999989726205435
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "exact": false,
              "max_abs_diff": 0.203125,
              "mean_abs_diff": 0.003875741541833122,
              "cosine": 0.9999979075373745
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "exact": false,
              "max_abs_diff": 1.078125,
              "mean_abs_diff": 0.05897662557526928,
              "cosine": 0.9999896482641153
            }
          ],
          [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "exact": false,
              "max_abs_diff": 0.130859375,
              "mean_abs_diff": 0.0017256671753784758,
              "cosine": 0.9999989844575828
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "exact": false,
              "max_abs_diff": 0.11328125,
              "mean_abs_diff": 0.001920335825843722,
              "cosine": 0.9999983769353304
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "exact": false,
              "max_abs_diff": 0.203125,
              "mean_abs_diff": 0.004216365854063042,
              "cosine": 0.9999976990226017
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "exact": false,
              "max_abs_diff": 1.078125,
              "mean_abs_diff": 0.06547543108649734,
              "cosine": 0.9999874039694873
            }
          ],
          [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "exact": false,
              "max_abs_diff": 0.130859375,
              "mean_abs_diff": 0.0017537075224726532,
              "cosine": 0.9999989381447421
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "exact": false,
              "max_abs_diff": 0.11328125,
              "mean_abs_diff": 0.001955220845859283,
              "cosine": 0.9999982985056888
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "exact": false,
              "max_abs_diff": 0.203125,
              "mean_abs_diff": 0.00421779483753758,
              "cosine": 0.9999976793837849
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "exact": false,
              "max_abs_diff": 1.078125,
              "mean_abs_diff": 0.0657947221316415,
              "cosine": 0.9999876670185215
            }
          ]
        ]
      },
      {
        "contract": "v4",
        "provider": "cuda",
        "chunk_tokens": 256,
        "base_id": "v4_cuda_single_ecpu",
        "prefill_chunks": 2,
        "attention_mask_lengths": [
          256,
          260
        ],
        "logits": {
          "exact": false,
          "max_abs_diff": 0.0390625,
          "mean_abs_diff": 0.0066049391471624435,
          "cosine": 0.9999989145324623,
          "top1_a": 152670,
          "top1_b": 152670,
          "top1_equal": true,
          "top1_value_a": 23.703125,
          "top1_value_b": 23.71875
        },
        "hidden": {
          "exact": false,
          "max_abs_diff": 1.25,
          "mean_abs_diff": 0.2005171775817871,
          "cosine": 0.9999967604675613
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
            "exact": false,
            "max_abs_diff": 0.05078125,
            "mean_abs_diff": 0.0017926655246320968
          },
          {
            "name": "present_key_values.13.value",
            "layer": 13,
            "kind": "value",
            "exact": false,
            "max_abs_diff": 0.078125,
            "mean_abs_diff": 0.00201624300030884
          },
          {
            "name": "present_key_values.27.key",
            "layer": 27,
            "kind": "key",
            "exact": false,
            "max_abs_diff": 0.1875,
            "mean_abs_diff": 0.0044905752375668205
          },
          {
            "name": "present_key_values.27.value",
            "layer": 27,
            "kind": "value",
            "exact": false,
            "max_abs_diff": 1.21875,
            "mean_abs_diff": 0.06954811113873102
          }
        ],
        "chunk_embeddings": [
          {
            "index": 0,
            "start": 0,
            "end": 256,
            "mask_len": 256,
            "embeddings": {
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          },
          {
            "index": 1,
            "start": 256,
            "end": 260,
            "mask_len": 260,
            "embeddings": {
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            }
          }
        ],
        "kv_chunk_prefix": [
          [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "exact": false,
              "max_abs_diff": 0.03515625,
              "mean_abs_diff": 0.0017625490759201057,
              "cosine": 0.9999990038237724
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "exact": false,
              "max_abs_diff": 0.078125,
              "mean_abs_diff": 0.0019804953278708126,
              "cosine": 0.9999984220259405
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "exact": false,
              "max_abs_diff": 0.1875,
              "mean_abs_diff": 0.004507533167952715,
              "cosine": 0.999997392037095
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "exact": false,
              "max_abs_diff": 1.21875,
              "mean_abs_diff": 0.06958148534090469,
              "cosine": 0.9999859136641643
            }
          ],
          [
            {
              "name": "present_key_values.0.key",
              "layer": 0,
              "kind": "key",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.0.value",
              "layer": 0,
              "kind": "value",
              "exact": true,
              "max_abs_diff": 0,
              "mean_abs_diff": 0,
              "cosine": 1
            },
            {
              "name": "present_key_values.13.key",
              "layer": 13,
              "kind": "key",
              "exact": false,
              "max_abs_diff": 0.05078125,
              "mean_abs_diff": 0.0017926655246320968,
              "cosine": 0.999998950292482
            },
            {
              "name": "present_key_values.13.value",
              "layer": 13,
              "kind": "value",
              "exact": false,
              "max_abs_diff": 0.078125,
              "mean_abs_diff": 0.00201624300030884,
              "cosine": 0.9999983357636966
            },
            {
              "name": "present_key_values.27.key",
              "layer": 27,
              "kind": "key",
              "exact": false,
              "max_abs_diff": 0.1875,
              "mean_abs_diff": 0.0044905752375668205,
              "cosine": 0.9999973906310438
            },
            {
              "name": "present_key_values.27.value",
              "layer": 27,
              "kind": "value",
              "exact": false,
              "max_abs_diff": 1.21875,
              "mean_abs_diff": 0.06954811113873102,
              "cosine": 0.9999863691813876
            }
          ]
        ]
      }
    ],
    "embed_decomposition": {
      "v3_single_placement_embeddings_exact": true,
      "v3_single_placement_logits_exact": true,
      "v4_single_placement_embeddings_exact": true,
      "v4_single_placement_logits_exact": true,
      "v3_chunk128_placement_embeddings_exact": true,
      "v3_chunk128_placement_logits_exact": true,
      "v3_chunk128_placement_chunk_outputs_exact": true,
      "v3_cpu_engine_native_vs_injected_embeddings_exact": true,
      "v3_cpu_engine_native_vs_injected_logits_exact": true,
      "v3_cpu_engine_injected_cpu_vs_gpu_embeddings_exact": true,
      "v3_cpu_engine_injected_cpu_vs_gpu_logits_exact": true,
      "v3_cuda_engine_vision_override_exact": true,
      "v3_cuda_engine_injected_cpu_embed_exact": true,
      "v3_cuda_engine_injected_gpu_embed_exact": true,
      "provider_total_logits_max_abs_diff": 0.03515625,
      "provider_vision_features_max_abs_diff": 0.296875,
      "vision_contribution_on_cpu_logits_max_abs_diff": 0.015625,
      "vision_contribution_on_cuda_logits_max_abs_diff": 0.04296875,
      "cpu_chunk_exact_count": 6,
      "cpu_chunk_total": 6,
      "cuda_chunk_sensitive_count": 6,
      "cuda_chunk_total": 6,
      "chunk_embedding_slice_exact_count": 40,
      "chunk_embedding_slice_total": 40,
      "first_chunk_kv_prefix_non_exact_count": 6,
      "first_chunk_kv_prefix_total": 12,
      "decoder_fixed_vision_embed_logits_max_abs_diff": 0.03515625,
      "decoder_fixed_vision_embed_logits_cosine": 0.99999927181022,
      "decoder_fixed_vision_embed_embeddings_exact": true,
      "decoder_fixed_vision_embed_vision_features_exact": true,
      "decoder_fixed_vision_embed_kv_exact": false
    }
  },
  "gate_checks": [
    {
      "id": "golden_fixture_binding",
      "passed": true,
      "detail": "fixture=4178b1726772e1d9 golden=16dd06cf8b35a63d prompt=260 visual=225 expected_top1=152670"
    },
    {
      "id": "runtime_prompt_and_image_tokens_match_golden",
      "passed": true,
      "detail": "all 27 runs prompt=260 image=225"
    },
    {
      "id": "all_outputs_finite",
      "passed": true,
      "detail": "all 27 runs and chunk tensors finite"
    },
    {
      "id": "expected_top1_token_reproduced",
      "passed": true,
      "detail": "all 27 runs top1=152670"
    },
    {
      "id": "kv_and_chunk_observation_shape_contract",
      "passed": true,
      "detail": "all 27 runs KV shape [heads,logical,headDim] and chunk coverage valid"
    },
    {
      "id": "execution_provider_and_embed_placement_verified",
      "passed": true,
      "detail": "all 27 runs strict EP/provider/embed placement verified"
    },
    {
      "id": "embed_placement_invariant_single_v3_v4",
      "passed": true,
      "detail": "v3 embExact=true logitsExact=true max=0; v4 embExact=true logitsExact=true max=0"
    },
    {
      "id": "embed_placement_invariant_cuda_chunk128",
      "passed": true,
      "detail": "embExact=true logitsExact=true chunkOutputsExact=true max=0"
    },
    {
      "id": "embed_injection_exact_cpu_engine",
      "passed": true,
      "detail": "nativeVsInjected emb=true logits=true; injectedCpuVsGpu emb=true logits=true"
    },
    {
      "id": "embed_injection_exact_cuda_engine",
      "passed": true,
      "detail": "visionOverride=true cpuEmbed=true gpuEmbed=true"
    },
    {
      "id": "vision_and_embedding_injection_provenance",
      "passed": true,
      "detail": "all injected vision/embedding summaries exactly match source runs"
    },
    {
      "id": "cpu_vs_cuda_vision_feature_delta_observed_and_bounded",
      "passed": true,
      "detail": "vision max=0.296875 cos=0.999912007 logits max=0.015625 cos=0.999999798 top1_equal=true"
    },
    {
      "id": "decoder_provider_delta_fixed_vision_embed_observed",
      "passed": true,
      "detail": "logits max=0.03515625 cos=0.999999272 top1_equal=true embeddings_exact=true vision_exact=true"
    },
    {
      "id": "total_provider_delta_observed",
      "passed": true,
      "detail": "logits max=0.03515625 cos=0.999999228 embeddings_exact=false vision max=0.296875 top1_equal=true"
    },
    {
      "id": "cpu_chunking_invariant_bitwise",
      "passed": true,
      "detail": "cpu exact chunk rows=6/6"
    },
    {
      "id": "cuda_chunking_sensitive_non_invariant",
      "passed": true,
      "detail": "cuda non-exact top1-equal chunk rows=6/6"
    },
    {
      "id": "chunk_embeddings_slice_invariant_all_runs",
      "passed": true,
      "detail": "chunk embedding slices exact=40/40"
    },
    {
      "id": "cuda_chunk_final_kv_layer_boundary_pattern",
      "passed": true,
      "detail": "cuda chunks show layer-0 exact only for chunk\u003e=128 and deeper layers non-exact"
    },
    {
      "id": "cuda_chunk_first_prefix_divergence_observed",
      "passed": true,
      "detail": "cuda first-chunk KV prefix non-exact rows=6/12"
    },
    {
      "id": "fresh_engine_determinism_exact",
      "passed": true,
      "detail": "fresh-engine exact logits=true hidden=true embeddings=true kv=true chunkOutputs=true"
    },
    {
      "id": "published_and_candidate_artifacts_unmodified",
      "passed": true,
      "detail": "published unchanged=true candidate unchanged=true"
    },
    {
      "id": "source_manifest_inputs_recorded",
      "passed": true,
      "detail": "runtime source hashes recorded=11 want=11"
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
	FixturePath               string   `json:"fixture_path"`
	FixtureImage              fileHash `json:"fixture_image"`
	GoldenJSON                fileHash `json:"golden_json"`
	GoldenCaseID              string   `json:"golden_case_id"`
	ChatTextSHA256            string   `json:"chat_text_sha256"`
	InputTokens               int      `json:"input_tokens"`
	ImageTokens               int      `json:"image_tokens"`
	VisualTokens              int      `json:"visual_tokens"`
	ExpectedDecodeNextTokenID int      `json:"expected_decode_next_token_id"`
}

type configEvidence struct {
	ModelFamily            string `json:"model_family"`
	ModelRevision          string `json:"model_revision"`
	WeightsSHA256          string `json:"weights_sha256"`
	Variant                string `json:"variant"`
	Precision              string `json:"precision"`
	PublishedGraphVersion  int    `json:"published_graph_contract_version"`
	CandidateGraphVersion  int    `json:"candidate_graph_contract_version"`
	PublishedActiveVariant string `json:"published_active_variant"`
	CandidateActiveVariant string `json:"candidate_active_variant"`
	ExpectedPromptTokens   int    `json:"expected_prompt_tokens"`
	ExpectedImageTokens    int    `json:"expected_image_tokens"`
	ExpectedTop1ID         int    `json:"expected_top1_id"`
	ExpectedKVLayers       []int  `json:"expected_kv_layers"`
	ExpectedKVHeads        int    `json:"expected_kv_heads"`
	ExpectedHeadDim        int    `json:"expected_head_dim"`
	ExpectedKVLogicalLen   int    `json:"expected_kv_logical_len"`
	ExpectedHiddenSize     int    `json:"expected_hidden_size"`
	SingleChunkTokens      int    `json:"single_chunk_tokens"`
	ChunkTokensSweep       []int  `json:"chunk_tokens_sweep"`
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

type chunkEmbeddingDiff struct {
	Index      int         `json:"index"`
	Start      int         `json:"start"`
	End        int         `json:"end"`
	MaskLen    int         `json:"mask_len"`
	Embeddings diffSummary `json:"embeddings"`
}

type kvPrefixDiff struct {
	Name        string  `json:"name"`
	Layer       int     `json:"layer"`
	Kind        string  `json:"kind"`
	Exact       bool    `json:"exact"`
	MaxAbsDiff  float64 `json:"max_abs_diff"`
	MeanAbsDiff float64 `json:"mean_abs_diff"`
	Cosine      float64 `json:"cosine"`
}

type chunkRow struct {
	Contract             string               `json:"contract"`
	Provider             string               `json:"provider"`
	ChunkTokens          int                  `json:"chunk_tokens"`
	BaseID               string               `json:"base_id"`
	PrefillChunks        int                  `json:"prefill_chunks"`
	AttentionMaskLengths []int                `json:"attention_mask_lengths"`
	Logits               logitsDiff           `json:"logits"`
	Hidden               diffSummary          `json:"hidden"`
	Embeddings           diffSummary          `json:"embeddings"`
	VisionFeatures       diffSummary          `json:"vision_features"`
	KV                   []kvDiff             `json:"kv"`
	ChunkEmbeddings      []chunkEmbeddingDiff `json:"chunk_embeddings"`
	KVChunkPrefix        [][]kvPrefixDiff     `json:"kv_chunk_prefix"`
}

type embedDecomposition struct {
	V3SinglePlacementEmbeddingsExact           bool    `json:"v3_single_placement_embeddings_exact"`
	V3SinglePlacementLogitsExact               bool    `json:"v3_single_placement_logits_exact"`
	V4SinglePlacementEmbeddingsExact           bool    `json:"v4_single_placement_embeddings_exact"`
	V4SinglePlacementLogitsExact               bool    `json:"v4_single_placement_logits_exact"`
	V3Chunk128PlacementEmbeddingsExact         bool    `json:"v3_chunk128_placement_embeddings_exact"`
	V3Chunk128PlacementLogitsExact             bool    `json:"v3_chunk128_placement_logits_exact"`
	V3Chunk128PlacementChunkOutputsExact       bool    `json:"v3_chunk128_placement_chunk_outputs_exact"`
	V3CPUEngineNativeVsInjectedEmbeddingsExact bool    `json:"v3_cpu_engine_native_vs_injected_embeddings_exact"`
	V3CPUEngineNativeVsInjectedLogitsExact     bool    `json:"v3_cpu_engine_native_vs_injected_logits_exact"`
	V3CPUEngineInjectedCPUvsGPUEmbeddingsExact bool    `json:"v3_cpu_engine_injected_cpu_vs_gpu_embeddings_exact"`
	V3CPUEngineInjectedCPUvsGPULogitsExact     bool    `json:"v3_cpu_engine_injected_cpu_vs_gpu_logits_exact"`
	V3CUDAEngineVisionOverrideExact            bool    `json:"v3_cuda_engine_vision_override_exact"`
	V3CUDAEngineInjectedCPUEmbedExact          bool    `json:"v3_cuda_engine_injected_cpu_embed_exact"`
	V3CUDAEngineInjectedGPUEmbedExact          bool    `json:"v3_cuda_engine_injected_gpu_embed_exact"`
	ProviderTotalLogitsMaxAbsDiff              float64 `json:"provider_total_logits_max_abs_diff"`
	ProviderVisionFeaturesMaxAbsDiff           float64 `json:"provider_vision_features_max_abs_diff"`
	VisionContributionOnCPULogitsMaxAbsDiff    float64 `json:"vision_contribution_on_cpu_logits_max_abs_diff"`
	VisionContributionOnCUDALogitsMaxAbsDiff   float64 `json:"vision_contribution_on_cuda_logits_max_abs_diff"`
	CPUChunkExactCount                         int     `json:"cpu_chunk_exact_count"`
	CPUChunkTotal                              int     `json:"cpu_chunk_total"`
	CUDAChunkSensitiveCount                    int     `json:"cuda_chunk_sensitive_count"`
	CUDAChunkTotal                             int     `json:"cuda_chunk_total"`
	ChunkEmbeddingSliceExactCount              int     `json:"chunk_embedding_slice_exact_count"`
	ChunkEmbeddingSliceTotal                   int     `json:"chunk_embedding_slice_total"`
	FirstChunkKVPrefixNonExactCount            int     `json:"first_chunk_kv_prefix_non_exact_count"`
	FirstChunkKVPrefixTotal                    int     `json:"first_chunk_kv_prefix_total"`
	DecoderFixedVisionEmbedLogitsMaxAbsDiff    float64 `json:"decoder_fixed_vision_embed_logits_max_abs_diff"`
	DecoderFixedVisionEmbedLogitsCosine        float64 `json:"decoder_fixed_vision_embed_logits_cosine"`
	DecoderFixedVisionEmbedEmbeddingsExact     bool    `json:"decoder_fixed_vision_embed_embeddings_exact"`
	DecoderFixedVisionEmbedVisionFeaturesExact bool    `json:"decoder_fixed_vision_embed_vision_features_exact"`
	DecoderFixedVisionEmbedKVExact             bool    `json:"decoder_fixed_vision_embed_kv_exact"`
}

type analysisEvidence struct {
	ChunkRows          []chunkRow         `json:"chunk_rows"`
	EmbedDecomposition embedDecomposition `json:"embed_decomposition"`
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
	Fixture                   fixtureEvidence     `json:"fixture"`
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

var expectedRunIDs = []string{
	"v3_cpu_single", "v3_cuda_single_ecpu", "v4_cpu_single", "v4_cuda_single_ecpu",
	"v3_cuda_single_egpu", "v4_cuda_single_egpu",
	"v3_cpu_chunk64", "v3_cpu_chunk128", "v3_cpu_chunk256",
	"v3_cuda_chunk64", "v3_cuda_chunk128", "v3_cuda_chunk256",
	"v4_cpu_chunk64", "v4_cpu_chunk128", "v4_cpu_chunk256",
	"v4_cuda_chunk64", "v4_cuda_chunk128", "v4_cuda_chunk256",
	"v3_cuda_chunk128_egpu",
	"v3_cpu_vision_cuda", "v3_cpu_vision_cuda_emb_cpu", "v3_cpu_vision_cuda_emb_gpu",
	"v3_cuda_vision_cuda", "v3_cuda_vision_cuda_emb_cpu", "v3_cuda_vision_cuda_emb_gpu",
	"v3_cuda_vision_cpu",
	"v3_cuda_single_ecpu_fresh",
}

var expectedGateIDs = []string{
	"golden_fixture_binding",
	"runtime_prompt_and_image_tokens_match_golden",
	"all_outputs_finite",
	"expected_top1_token_reproduced",
	"kv_and_chunk_observation_shape_contract",
	"execution_provider_and_embed_placement_verified",
	"embed_placement_invariant_single_v3_v4",
	"embed_placement_invariant_cuda_chunk128",
	"embed_injection_exact_cpu_engine",
	"embed_injection_exact_cuda_engine",
	"vision_and_embedding_injection_provenance",
	"cpu_vs_cuda_vision_feature_delta_observed_and_bounded",
	"decoder_provider_delta_fixed_vision_embed_observed",
	"total_provider_delta_observed",
	"cpu_chunking_invariant_bitwise",
	"cuda_chunking_sensitive_non_invariant",
	"chunk_embeddings_slice_invariant_all_runs",
	"cuda_chunk_final_kv_layer_boundary_pattern",
	"cuda_chunk_first_prefix_divergence_observed",
	"fresh_engine_determinism_exact",
	"published_and_candidate_artifacts_unmodified",
	"source_manifest_inputs_recorded",
}

var expectedRuntimeSourceKeys = []string{
	"tools/vlm_m52/embedattrib/main.go",
	"vision/qwen3vl/qwen3vl.go",
	"vision/vlm/benchmark_prefill.go",
	"vision/vlm/benchmark_prefill_attrib.go",
	"vision/vlm/config.go",
	"vision/vlm/engine.go",
	"vision/vlm/kv_cache.go",
	"vision/vlm/manifest.go",
	"vision/vlm/mrope/mrope.go",
	"vision/vlm/prefill.go",
	"vision/vlm/sessions.go",
}

var expectedComparisonIDs = []string{
	"det_v3_cuda_ecpu_fresh",
	"embed_v3_single_cpu_vs_gpu",
	"embed_v4_single_cpu_vs_gpu",
	"embed_v3_chunk128_cpu_vs_gpu",
	"provider_v3_total",
	"cross_v3_cpu_native_vs_vision_cuda",
	"cross_v3_cpu_vision_vs_inject_cpu_embed",
	"cross_v3_cpu_inject_cpu_vs_gpu_embed",
	"cross_v3_cuda_vision_override",
	"cross_v3_cuda_inject_cpu_embed",
	"cross_v3_cuda_inject_gpu_embed",
	"cross_v3_cuda_with_cpu_vision",
	"cross_v3_decoder_fixed_vision_embed",
	"chunk_v3_cpu_64", "chunk_v3_cpu_128", "chunk_v3_cpu_256",
	"chunk_v3_cuda_64", "chunk_v3_cuda_128", "chunk_v3_cuda_256",
	"chunk_v4_cpu_64", "chunk_v4_cpu_128", "chunk_v4_cpu_256",
	"chunk_v4_cuda_64", "chunk_v4_cuda_128", "chunk_v4_cuda_256",
}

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
		return nil, errors.New("report bytes differ from embedded frozen Phase 52 report")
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

func validateSemantics(rep *report) error {
	if rep.Schema != reportSchema || rep.ReportType != reportType || rep.RunnerPrefix != runnerPrefix {
		return errors.New("schema/report_type/runner_prefix mismatch")
	}
	if _, err := time.Parse(time.RFC3339, rep.GeneratedAt); err != nil {
		return fmt.Errorf("generated_at not RFC3339: %w", err)
	}
	for _, needle := range []string{"Windows x64 host", "published", "v3", "Phase 47", "v4", "multi_5obj_480x480", "260", "225", "greedy-argmax", "diagnostic", "EmbedOnGPU", "cross-fed", "chunk sizes 64/128/256", "per-chunk"} {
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
		c.ExpectedPromptTokens != expectedPromptTokens || c.ExpectedImageTokens != expectedImageTokens || c.ExpectedTop1ID != expectedTop1ID ||
		!sameInts(c.ExpectedKVLayers, []int{0, 13, 27}) || c.ExpectedKVHeads != expectedKVHeads || c.ExpectedHeadDim != expectedHeadDim ||
		c.ExpectedKVLogicalLen != expectedKVLogicalLen || c.ExpectedHiddenSize != hiddenLen ||
		c.SingleChunkTokens != singleChunkTokens || !sameInts(c.ChunkTokensSweep, []int{64, 128, 256}) {
		return errors.New("config evidence mismatch")
	}
	f := rep.Fixture
	if f.FixturePath != "tools/vlm_m1/fixtures/images/multi_5obj_480x480.png" ||
		f.FixtureImage.SHA256 != fixtureSHA || f.FixtureImage.Bytes != fixtureBytes ||
		f.GoldenJSON.SHA256 != goldenJSONSHA || f.GoldenJSON.Bytes != goldenJSONBytes ||
		f.GoldenCaseID != "multi_5obj_480x480" || f.ChatTextSHA256 != chatTextSHA ||
		f.InputTokens != expectedPromptTokens || f.ImageTokens != expectedImageTokens || f.VisualTokens != expectedImageTokens ||
		f.ExpectedDecodeNextTokenID != expectedTop1ID {
		return errors.New("fixture evidence mismatch")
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
		if err := validateRun(rr); err != nil {
			return fmt.Errorf("run %s: %w", rr.ID, err)
		}
	}
	if len(rep.Comparisons) != len(expectedComparisonIDs) {
		return fmt.Errorf("comparisons count=%d want %d", len(rep.Comparisons), len(expectedComparisonIDs))
	}
	for i, cc := range rep.Comparisons {
		if cc.ID != expectedComparisonIDs[i] {
			return fmt.Errorf("comparison[%d] id=%q want %q", i, cc.ID, expectedComparisonIDs[i])
		}
		if err := validateComparison(cc); err != nil {
			return fmt.Errorf("comparison %s: %w", cc.ID, err)
		}
	}
	if err := validateAnalysis(rep.Analysis, rep.Comparisons); err != nil {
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
	if len(rep.Limitations) != 7 {
		return fmt.Errorf("limitations count=%d want 7", len(rep.Limitations))
	}
	for i, s := range rep.Limitations {
		if strings.TrimSpace(s) == "" {
			return fmt.Errorf("limitation[%d] empty", i)
		}
	}
	return nil
}

func expectedChunkTokens(id string) int {
	switch {
	case strings.Contains(id, "chunk64"):
		return 64
	case strings.Contains(id, "chunk128"):
		return 128
	case strings.Contains(id, "chunk256"):
		return 256
	default:
		return singleChunkTokens
	}
}

func expectedChunkCount(chunk int) int {
	if chunk >= expectedPromptTokens {
		return 1
	}
	return (expectedPromptTokens + chunk - 1) / chunk
}

func expectedMask(contract string, chunk int) []int {
	n := expectedChunkCount(chunk)
	out := make([]int, 0, n)
	for i := 0; i < n; i++ {
		if contract == "v3" {
			out = append(out, expectedKVLogicalLen)
			continue
		}
		end := (i + 1) * chunk
		if end > expectedPromptTokens {
			end = expectedPromptTokens
		}
		out = append(out, end)
	}
	return out
}

func expectedChunkRowBase(contract, provider string) string {
	if provider == "cuda" {
		return contract + "_cuda_single_ecpu"
	}
	return contract + "_" + provider + "_single"
}

func validateSummary(s tensorSummary, wantLen int, label string) error {
	if !s.Finite || s.Length != wantLen || !isHex64(s.SHA256) || !finite64(s.AbsMax) || !finite64(s.MeanAbs) || s.AbsMax < 0 || s.MeanAbs < 0 {
		return fmt.Errorf("%s summary invalid", label)
	}
	return nil
}

func validateRun(rr runRecord) error {
	contract := "v3"
	if strings.HasPrefix(rr.ID, "v4_") {
		contract = "v4"
	}
	provider := "cpu"
	if strings.HasPrefix(rr.ID, "v3_cuda_") || strings.HasPrefix(rr.ID, "v4_cuda_") {
		provider = "cuda"
	}
	if rr.Contract != contract || rr.Provider != provider {
		return fmt.Errorf("contract/provider=%q/%q want %q/%q", rr.Contract, rr.Provider, contract, provider)
	}
	wantPolicy := "cpu_only"
	wantGraph := "3"
	if provider == "cuda" {
		wantPolicy = "require_gpu"
	}
	if contract == "v4" {
		wantGraph = "4"
	}
	chunk := expectedChunkTokens(rr.ID)
	wantChunks := expectedChunkCount(chunk)
	if rr.PrefillChunkTokens != chunk || rr.PrefillChunks != wantChunks {
		return fmt.Errorf("chunk tokens/chunks=%d/%d want %d/%d", rr.PrefillChunkTokens, rr.PrefillChunks, chunk, wantChunks)
	}
	wantEmbedGPU := strings.HasSuffix(rr.ID, "_egpu")
	if rr.EmbedOnGPU != wantEmbedGPU {
		return fmt.Errorf("embed_on_gpu=%v want %v", rr.EmbedOnGPU, wantEmbedGPU)
	}
	wantVisionSource := "computed"
	wantEmbeddingSource := "computed"
	if strings.Contains(rr.ID, "_vision_cuda") {
		wantVisionSource = "inject_cuda"
	}
	if strings.Contains(rr.ID, "_vision_cpu") {
		wantVisionSource = "inject_cpu"
	}
	if strings.Contains(rr.ID, "_emb_cpu") {
		wantEmbeddingSource = "inject_cuda_embed"
	}
	if strings.Contains(rr.ID, "_emb_gpu") {
		wantEmbeddingSource = "inject_gpu_embed"
	}
	if rr.VisionSource != wantVisionSource || rr.VisionInjected != (wantVisionSource != "computed") ||
		rr.EmbeddingSource != wantEmbeddingSource || rr.EmbeddingInjected != (wantEmbeddingSource != "computed") {
		return fmt.Errorf("vision/embedding source/injected=%q/%v/%q/%v", rr.VisionSource, rr.VisionInjected, rr.EmbeddingSource, rr.EmbeddingInjected)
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
	if rr.MaxNewTokens != 1 {
		return fmt.Errorf("max_new_tokens=%d want 1", rr.MaxNewTokens)
	}
	if rr.PromptTokens != expectedPromptTokens || rr.ImageTokens != expectedImageTokens {
		return fmt.Errorf("tokens=%d/%d want %d/%d", rr.PromptTokens, rr.ImageTokens, expectedPromptTokens, expectedImageTokens)
	}
	wantMask := expectedMask(contract, chunk)
	if rr.KVStorageLen != expectedKVLogicalLen || !sameInts(rr.AttentionMaskLengths, wantMask) {
		return fmt.Errorf("kv_storage=%d mask=%v want %d/%v", rr.KVStorageLen, rr.AttentionMaskLengths, expectedKVLogicalLen, wantMask)
	}
	if !finite64(rr.PrefillMS) || rr.PrefillMS <= 0 {
		return fmt.Errorf("prefill_ms=%v", rr.PrefillMS)
	}
	if !rr.VisionFinite || validateSummary(rr.VisionFeatures, visionFeatureLen, "vision_features") != nil {
		return errors.New("vision_features summary invalid")
	}
	if len(rr.VisionDeepstack) != 3 {
		return errors.New("vision_deepstack count != 3")
	}
	for i, ds := range rr.VisionDeepstack {
		if err := validateSummary(ds, visionFeatureLen, fmt.Sprintf("vision_deepstack[%d]", i)); err != nil {
			return err
		}
	}
	if err := validateSummary(rr.Embeddings, expectedPromptTokens*hiddenLen, "embeddings"); err != nil {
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
	if len(rr.KV) != 2*expectedKVLayersNum {
		return fmt.Errorf("kv count=%d want 6", len(rr.KV))
	}
	layers := []int{0, 13, 27}
	for i, kv := range rr.KV {
		layer := layers[i/2]
		kind := "key"
		if i%2 == 1 {
			kind = "value"
		}
		wantName := fmt.Sprintf("present_key_values.%d.%s", layer, kind)
		if kv.Name != wantName || kv.Layer != layer || kv.Kind != kind ||
			kv.Shape != [3]int{expectedKVHeads, expectedKVLogicalLen, expectedHeadDim} ||
			kv.Length != expectedKVLen || !kv.Finite || !isHex64(kv.SHA256) || !finite64(kv.AbsMax) || !finite64(kv.MeanAbs) {
			return fmt.Errorf("kv[%d] invalid", i)
		}
	}
	if len(rr.Chunks) != wantChunks {
		return fmt.Errorf("chunks=%d want %d", len(rr.Chunks), wantChunks)
	}
	pos := 0
	for i, ch := range rr.Chunks {
		if ch.Index != i || ch.Start != pos || ch.End <= ch.Start || ch.End-ch.Start > chunk || ch.PastLen != ch.Start {
			return fmt.Errorf("chunk[%d] range/order invalid", i)
		}
		if ch.MaskLen != wantMask[i] {
			return fmt.Errorf("chunk[%d] mask_len=%d want %d", i, ch.MaskLen, wantMask[i])
		}
		if err := validateSummary(ch.Embeddings, (ch.End-ch.Start)*hiddenLen, fmt.Sprintf("chunk[%d].embeddings", i)); err != nil {
			return err
		}
		if err := validateSummary(ch.Logits, logitsLen, fmt.Sprintf("chunk[%d].logits", i)); err != nil {
			return err
		}
		if ch.LogitsTop1ID < 0 || ch.LogitsTop1ID >= logitsLen || !finite64(ch.LogitsTop1Value) {
			return fmt.Errorf("chunk[%d] top1 invalid", i)
		}
		if err := validateSummary(ch.Hidden, hiddenLen, fmt.Sprintf("chunk[%d].hidden", i)); err != nil {
			return err
		}
		if len(ch.KV) != 2*expectedKVLayersNum {
			return fmt.Errorf("chunk[%d] kv count=%d", i, len(ch.KV))
		}
		for j, kv := range ch.KV {
			layer := layers[j/2]
			kind := "key"
			if j%2 == 1 {
				kind = "value"
			}
			wantName := fmt.Sprintf("present_key_values.%d.%s", layer, kind)
			if kv.Name != wantName || kv.Layer != layer || kv.Kind != kind ||
				kv.Shape != [3]int{expectedKVHeads, ch.End, expectedHeadDim} ||
				kv.Length != expectedKVHeads*ch.End*expectedHeadDim || !kv.Finite || !isHex64(kv.SHA256) {
				return fmt.Errorf("chunk[%d] kv[%d] invalid", i, j)
			}
		}
		pos = ch.End
	}
	if pos != expectedPromptTokens {
		return fmt.Errorf("chunks end at %d want %d", pos, expectedPromptTokens)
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

func validateComparison(cc comparisonRecord) error {
	if cc.Category == "" || cc.A == cc.B || cc.A == "" || cc.B == "" {
		return errors.New("category/self comparison invalid")
	}
	foundA, foundB := false, false
	for _, id := range expectedRunIDs {
		if id == cc.A {
			foundA = true
		}
		if id == cc.B {
			foundB = true
		}
	}
	if !foundA || !foundB {
		return errors.New("comparison references unknown run id")
	}
	lg := cc.Logits
	if lg.Exact && (lg.MaxAbsDiff != 0 || lg.MeanAbsDiff != 0) || lg.Top1Equal != (lg.Top1A == lg.Top1B) ||
		!finite64(lg.MaxAbsDiff) || !finite64(lg.MeanAbsDiff) || !finite64(lg.Cosine) ||
		!finite64(lg.Top1ValueA) || !finite64(lg.Top1ValueB) || lg.MaxAbsDiff < 0 || lg.MeanAbsDiff < 0 {
		return errors.New("logits diff inconsistent")
	}
	if lg.Top1A != expectedTop1ID || lg.Top1B != expectedTop1ID || !lg.Top1Equal {
		return errors.New("logits diff top1 mismatch")
	}
	if lg.Cosine < -1.000001 || lg.Cosine > 1.000001 {
		return errors.New("logits cosine out of range")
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
		return errors.New("kv diff count != 6")
	}
	layers := []int{0, 13, 27}
	for i, kv := range cc.KV {
		layer := layers[i/2]
		kind := "key"
		if i%2 == 1 {
			kind = "value"
		}
		if kv.Name != fmt.Sprintf("present_key_values.%d.%s", layer, kind) || kv.Layer != layer || kv.Kind != kind ||
			(kv.Exact && (kv.MaxAbsDiff != 0 || kv.MeanAbsDiff != 0)) ||
			(!kv.Exact && kv.MaxAbsDiff == 0 && kv.MeanAbsDiff == 0) ||
			!finite64(kv.MaxAbsDiff) || !finite64(kv.MeanAbsDiff) || kv.MaxAbsDiff < 0 || kv.MeanAbsDiff < 0 {
			return fmt.Errorf("kv diff[%d] inconsistent", i)
		}
	}
	return nil
}

func validateAnalysis(an analysisEvidence, comps []comparisonRecord) error {
	byID := map[string]comparisonRecord{}
	for _, c := range comps {
		byID[c.ID] = c
	}
	if len(an.ChunkRows) != 12 {
		return fmt.Errorf("chunk_rows=%d want 12", len(an.ChunkRows))
	}
	rowIdx := 0
	sliceExact, sliceTotal, prefixTotal, firstPrefixNonExact := 0, 0, 0, 0
	cpuExact, cpuTotal, cudaSensitive, cudaTotal := 0, 0, 0, 0
	layers := []int{0, 13, 27}
	for _, contract := range []string{"v3", "v4"} {
		for _, provider := range []string{"cpu", "cuda"} {
			baseID := expectedChunkRowBase(contract, provider)
			for _, chunk := range []int{64, 128, 256} {
				row := an.ChunkRows[rowIdx]
				rowIdx++
				runID := fmt.Sprintf("%s_%s_chunk%d", contract, provider, chunk)
				cmpID := fmt.Sprintf("chunk_%s_%s_%d", contract, provider, chunk)
				cmp, ok := byID[cmpID]
				if !ok {
					return fmt.Errorf("missing comparison %s", cmpID)
				}
				wantMask := expectedMask(contract, chunk)
				if row.Contract != contract || row.Provider != provider || row.ChunkTokens != chunk || row.BaseID != baseID ||
					row.PrefillChunks != expectedChunkCount(chunk) || !sameInts(row.AttentionMaskLengths, wantMask) {
					return fmt.Errorf("chunk_rows[%d] identity/order/mask mismatch", rowIdx-1)
				}
				if cmp.A != baseID || cmp.B != runID {
					return fmt.Errorf("chunk_rows[%d] comparison %s endpoints mismatch", rowIdx-1, cmpID)
				}
				// chunk_row logits diff is chunked-minus-base while comparison A=base,B=chunk.
				rowLogits := row.Logits
				rowLogits.Top1A, rowLogits.Top1B = row.Logits.Top1B, row.Logits.Top1A
				rowLogits.Top1ValueA, rowLogits.Top1ValueB = row.Logits.Top1ValueB, row.Logits.Top1ValueA
				if rowLogits != cmp.Logits || row.Hidden != cmp.Hidden || row.Embeddings != cmp.Embeddings || row.VisionFeatures != cmp.VisionFeatures {
					return fmt.Errorf("chunk_rows[%d] diff summaries differ from comparison %s", rowIdx-1, cmpID)
				}
				if len(row.KV) != len(cmp.KV) {
					return fmt.Errorf("chunk_rows[%d] KV len mismatch", rowIdx-1)
				}
				for i := range row.KV {
					if row.KV[i] != cmp.KV[i] {
						return fmt.Errorf("chunk_rows[%d] KV[%d] differs from comparison", rowIdx-1, i)
					}
				}
				if err := validateDiff(row.VisionFeatures, "row.vision_features"); err != nil {
					return err
				}
				if err := validateDiff(row.Embeddings, "row.embeddings"); err != nil {
					return err
				}
				if err := validateDiff(row.Hidden, "row.hidden"); err != nil {
					return err
				}
				// Chunk embeddings slices.
				if len(row.ChunkEmbeddings) != expectedChunkCount(chunk) || len(row.KVChunkPrefix) != expectedChunkCount(chunk) {
					return fmt.Errorf("chunk_rows[%d] chunk embedding/prefix count mismatch", rowIdx-1)
				}
				pos := 0
				for i, ce := range row.ChunkEmbeddings {
					end := (i + 1) * chunk
					if end > expectedPromptTokens {
						end = expectedPromptTokens
					}
					if ce.Index != i || ce.Start != pos || ce.End != end || ce.MaskLen != wantMask[i] {
						return fmt.Errorf("chunk_rows[%d] chunk_embeddings[%d] identity mismatch", rowIdx-1, i)
					}
					if err := validateDiff(ce.Embeddings, "chunk_embeddings"); err != nil {
						return err
					}
					if !ce.Embeddings.Exact || ce.Embeddings.MaxAbsDiff != 0 || ce.Embeddings.MeanAbsDiff != 0 {
						return fmt.Errorf("chunk_rows[%d] chunk_embeddings[%d] not exact", rowIdx-1, i)
					}
					sliceExact++
					sliceTotal++
					pos = end
				}
				for i, pref := range row.KVChunkPrefix {
					if len(pref) != 2*expectedKVLayersNum {
						return fmt.Errorf("chunk_rows[%d] kv_chunk_prefix[%d] len=%d", rowIdx-1, i, len(pref))
					}
					allExact := true
					for j, pd := range pref {
						layer := layers[j/2]
						kind := "key"
						if j%2 == 1 {
							kind = "value"
						}
						if pd.Name != fmt.Sprintf("present_key_values.%d.%s", layer, kind) || pd.Layer != layer || pd.Kind != kind ||
							(pd.Exact && (pd.MaxAbsDiff != 0 || pd.MeanAbsDiff != 0)) ||
							(!pd.Exact && pd.MaxAbsDiff == 0 && pd.MeanAbsDiff == 0) ||
							!finite64(pd.MaxAbsDiff) || !finite64(pd.MeanAbsDiff) || !finite64(pd.Cosine) ||
							pd.MaxAbsDiff < 0 || pd.MeanAbsDiff < 0 || pd.Cosine < -1.000001 || pd.Cosine > 1.000001 {
							return fmt.Errorf("chunk_rows[%d] kv_chunk_prefix[%d][%d] inconsistent", rowIdx-1, i, j)
						}
						if !pd.Exact {
							allExact = false
						}
					}
					if provider == "cpu" && !allExact {
						return fmt.Errorf("chunk_rows[%d] CPU kv_chunk_prefix[%d] not exact", rowIdx-1, i)
					}
					if i == 0 {
						prefixTotal++
						if !allExact {
							firstPrefixNonExact++
						}
					}
				}
				// Decomposition counters.
				if provider == "cpu" {
					cpuTotal++
					if row.Logits.Exact && row.Hidden.Exact && row.Embeddings.Exact && row.VisionFeatures.Exact && allKVExact(row.KV) {
						cpuExact++
					}
				} else {
					cudaTotal++
					if !row.Logits.Exact && row.Logits.Top1Equal && row.Logits.Cosine >= 0.999 && row.Embeddings.Exact && row.VisionFeatures.Exact {
						cudaSensitive++
					}
				}
			}
		}
	}
	ed := an.EmbedDecomposition
	close := func(a, b float64) bool { return math.Abs(a-b) <= 1e-12 }
	if !ed.V3SinglePlacementEmbeddingsExact || !ed.V3SinglePlacementLogitsExact ||
		!ed.V4SinglePlacementEmbeddingsExact || !ed.V4SinglePlacementLogitsExact ||
		!ed.V3Chunk128PlacementEmbeddingsExact || !ed.V3Chunk128PlacementLogitsExact || !ed.V3Chunk128PlacementChunkOutputsExact ||
		!ed.V3CPUEngineNativeVsInjectedEmbeddingsExact || !ed.V3CPUEngineNativeVsInjectedLogitsExact ||
		!ed.V3CPUEngineInjectedCPUvsGPUEmbeddingsExact || !ed.V3CPUEngineInjectedCPUvsGPULogitsExact ||
		!ed.V3CUDAEngineVisionOverrideExact || !ed.V3CUDAEngineInjectedCPUEmbedExact || !ed.V3CUDAEngineInjectedGPUEmbedExact {
		return errors.New("embed placement/injection exact flags must all be true")
	}
	if ed.CPUChunkExactCount != cpuExact || ed.CPUChunkTotal != cpuTotal || cpuTotal != 6 || cpuExact != 6 {
		return fmt.Errorf("cpu chunk counts=%d/%d computed=%d/%d", ed.CPUChunkExactCount, ed.CPUChunkTotal, cpuExact, cpuTotal)
	}
	if ed.CUDAChunkSensitiveCount != cudaSensitive || ed.CUDAChunkTotal != cudaTotal || cudaTotal != 6 || cudaSensitive != 6 {
		return fmt.Errorf("cuda chunk counts=%d/%d computed=%d/%d", ed.CUDAChunkSensitiveCount, ed.CUDAChunkTotal, cudaSensitive, cudaTotal)
	}
	if ed.ChunkEmbeddingSliceExactCount != sliceExact || ed.ChunkEmbeddingSliceTotal != sliceTotal || sliceTotal != 40 || sliceExact != 40 {
		return fmt.Errorf("chunk embedding slice counts=%d/%d computed=%d/%d", ed.ChunkEmbeddingSliceExactCount, ed.ChunkEmbeddingSliceTotal, sliceExact, sliceTotal)
	}
	if ed.FirstChunkKVPrefixNonExactCount != firstPrefixNonExact || ed.FirstChunkKVPrefixTotal != prefixTotal ||
		prefixTotal != 12 || firstPrefixNonExact != 6 {
		return fmt.Errorf("first chunk kv prefix counts=%d/%d computed=%d/%d want 6/12", ed.FirstChunkKVPrefixNonExactCount, ed.FirstChunkKVPrefixTotal, firstPrefixNonExact, prefixTotal)
	}
	providerTotal := byID["provider_v3_total"]
	cpuVision := byID["cross_v3_cpu_native_vs_vision_cuda"]
	cudaVision := byID["cross_v3_cuda_with_cpu_vision"]
	decFixed := byID["cross_v3_decoder_fixed_vision_embed"]
	if !close(ed.ProviderTotalLogitsMaxAbsDiff, providerTotal.Logits.MaxAbsDiff) ||
		!close(ed.ProviderVisionFeaturesMaxAbsDiff, providerTotal.VisionFeatures.MaxAbsDiff) ||
		!close(ed.VisionContributionOnCPULogitsMaxAbsDiff, cpuVision.Logits.MaxAbsDiff) ||
		!close(ed.VisionContributionOnCUDALogitsMaxAbsDiff, cudaVision.Logits.MaxAbsDiff) {
		return errors.New("embed decomposition deltas inconsistent with comparisons")
	}
	if !close(ed.ProviderTotalLogitsMaxAbsDiff, 0.03515625) || !close(ed.ProviderVisionFeaturesMaxAbsDiff, 0.296875) ||
		!close(ed.VisionContributionOnCPULogitsMaxAbsDiff, 0.015625) || !close(ed.VisionContributionOnCUDALogitsMaxAbsDiff, 0.04296875) {
		return errors.New("embed decomposition delta constants mismatch")
	}
	if !close(ed.DecoderFixedVisionEmbedLogitsMaxAbsDiff, decFixed.Logits.MaxAbsDiff) ||
		!close(ed.DecoderFixedVisionEmbedLogitsCosine, decFixed.Logits.Cosine) ||
		ed.DecoderFixedVisionEmbedEmbeddingsExact != decFixed.Embeddings.Exact ||
		ed.DecoderFixedVisionEmbedVisionFeaturesExact != decFixed.VisionFeatures.Exact ||
		ed.DecoderFixedVisionEmbedKVExact != allKVExact(decFixed.KV) {
		return errors.New("decoder fixed vision/embed decomposition inconsistent")
	}
	if !decFixed.Embeddings.Exact || !decFixed.VisionFeatures.Exact || !decFixed.VisionDeepstackEq[0] || !decFixed.VisionDeepstackEq[1] || !decFixed.VisionDeepstackEq[2] ||
		decFixed.Logits.Exact || decFixed.Logits.MaxAbsDiff <= 0 || !decFixed.Logits.Top1Equal || decFixed.Logits.Cosine < 0.999 {
		return errors.New("fixed vision/embed decoder comparison invariant violated")
	}
	if !close(ed.DecoderFixedVisionEmbedLogitsMaxAbsDiff, 0.03515625) ||
		!close(ed.DecoderFixedVisionEmbedLogitsCosine, 0.99999927181022) ||
		!ed.DecoderFixedVisionEmbedEmbeddingsExact || !ed.DecoderFixedVisionEmbedVisionFeaturesExact ||
		ed.DecoderFixedVisionEmbedKVExact {
		return errors.New("decoder fixed vision/embed constants/flags mismatch")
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
			if part == "embedattribcheck" {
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
	required := append([]string{"vision/vlm/benchmark_prefill_attrib.go", "tools/vlm_m52/02_hash_sources.py"}, expectedRuntimeSourceKeys...)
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
	reportPath := flag.String("report", reportPathDefault, "frozen Phase 52 report JSON")
	expectedSHA := flag.String("expected-sha256", reportSHA256, "expected report SHA-256")
	manifest2B := flag.String("manifest-2b", "", "published 2B manifest.json to bind")
	expectedManifest2BSHA := flag.String("expected-2b-manifest-sha256", "", "expected published 2B manifest SHA-256")
	candidateManifest := flag.String("candidate-manifest", "", "optional candidate 2B v4 manifest.json to bind")
	expectedCandidateSHA := flag.String("expected-candidate-manifest-sha256", "", "expected candidate manifest SHA-256")
	conversionRecord := flag.String("record-2b", "", "optional Phase 47 2B conversion record JSON to bind")
	sourceManifest := flag.String("source-manifest", "", "Phase 52 source manifest to verify")
	repoRoot := flag.String("repo-root", "", "repository root for source file re-hash verification")
	flag.Parse()
	if err := run(*reportPath, *expectedSHA, *manifest2B, *expectedManifest2BSHA, *candidateManifest, *expectedCandidateSHA, *conversionRecord, *sourceManifest, *repoRoot); err != nil {
		fmt.Fprintf(os.Stderr, "%s %v\n", checkerPrefix, err)
		os.Exit(1)
	}
	fmt.Printf("%s OK report=%s sha256=%s source_manifest=%s\n", checkerPrefix, *reportPath, reportSHA256, *sourceManifest)
}
