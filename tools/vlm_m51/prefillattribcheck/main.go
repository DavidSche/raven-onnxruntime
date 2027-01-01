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
	reportSchema      = "m51-prefill-attribution-report-v1"
	reportType        = "vlm_m51_prefill_capacity_provider_attribution"
	runnerPrefix      = "prefillattrib:"
	checkerPrefix     = "prefillattribcheck:"
	reportPathDefault = "tools/vlm_m51/out/prefill-attribution-report.json"

	reportSHA256 = "a3b9ec296d38700983192ac25bb6398b510bfb0949e636fa4e8c5f21d2776835"
	reportBytes  = 211362

	sourceManifestSchema   = "phase51-prefill-attribution-source-manifest-v1"
	sourceManifestRoots    = "vision/vlm,vision/qwen3vl,tools/vlm_m51"
	sourceManifestSuffixes = ".go,.py"
	sourceManifestAgg      = "a8fc47455bc2b96a510a3d87ae07949ad542fb88271061f69295873d9e266e03"
	sourceManifestFiles    = 77
	sourceManifestLines    = 25906

	modelFamily    = "wevisone-vl"
	modelRevision  = "tencent/WeVisOne-VL-2B@fcf8c8ca7fa481b514005ef591c8b72bed39618a"
	weightsSHA256  = "5a843ab41b29946a712608a8f27e04149c5923d979d93973dac14ca4565f5f9e"
	variant        = "fp16"
	publishedGraph = 3
	candidateGraph = 4

	publishedManifestSHA  = "671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188"
	publishedManifestB    = 19618
	candidateManifestSHA  = "1133cac0478182cc6d1d51f3b58f0a76a04030caa9a51f5f68a13d162ae10cd2"
	candidateManifestB    = 19185
	conversionRecordSHA   = "4f743db3cb8a74db6d602e0ba8c9f5174352c762068a4acc0023e5ce808792b6"
	conversionRecordB     = 4638
	fixtureSHA            = "4178b1726772e1d9821888cefa7e07afe96e8bbe214937917456a9b3c48233b6"
	fixtureBytes          = 3409
	goldenJSONSHA         = "16dd06cf8b35a63db94f93872d6180fb27b95f97d9bca548b81640efdf6af99a"
	goldenJSONBytes       = 336271
	chatTextSHA           = "61e5a9a485dc1535cc5cbe29ad8da8fd7db4ff0d768843a3c2628285855ca477"
	expectedPromptTokens  = 260
	expectedImageTokens   = 225
	expectedTop1ID        = 152670
	expectedKVLogicalLen  = 260
	expectedKVLayersNum   = 3
	expectedKVHeads       = 8
	expectedHeadDim       = 128
	expectedKVLen         = 266240
	visionFeatureLen      = 225 * 2048
	hiddenLen             = 2048
	logitsLen             = 152680
	singleChunkTokens     = 8192
	chunkedTokens         = 128
	expectedSingleChunks  = 1
	expectedChunkedChunks = 3
	maskModulus           = 32
	logicalMod            = 4
	transformationText    = "ScatterND(past, shared_indices, updates) -> Concat(past, updates, axis=2); prune dead index-generation nodes; annotate past_len/present_len/mask_len"
	adoptionStatus        = "diagnostic_evidence_only_no_publish"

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
  "schema": "m51-prefill-attribution-report-v1",
  "report_type": "vlm_m51_prefill_capacity_provider_attribution",
  "generated_at": "2027-01-01T07:57:27Z",
  "runner_prefix": "prefillattrib:",
  "method": "Live Go vision/vlm prefill diagnostics on one Windows x64 host (NVIDIA GeForce RTX 4070 Ti 12 GiB, ONNX Runtime 1.32.0) with published WeVisOne-VL-2B fp16 contract v3 and repository-external Phase 47 contract v4 candidate, golden case multi_5obj_480x480 (260 prompt tokens, 225 visual tokens), greedy-argmax top-1 only (no decode loop), 3 KV observation layers [0,13,27]; capacity sweep max_new_tokens 1/2/33/96/513 on v3 and 1/96 on v4, prefill chunk 8192 single-chunk vs 128 (3 chunks), determinism repeats in-session and fresh-engine, cross-fed precomputed vision features to separate vision-tower and decoder/embed provider contributions; no production default change.",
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
    "single_chunk_tokens": 8192,
    "chunked_tokens": 128,
    "expected_single_chunks": 1,
    "expected_chunked_chunks": 3,
    "attention_mask_length_modulus": 32,
    "logical_len_modulus": 4,
    "capacity_sweep_max_new_tokens": [
      1,
      2,
      33,
      96,
      513
    ],
    "max_new_tokens_context_bound": 513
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
    "tools/vlm_m51/prefillattrib/main.go": {
      "sha256": "9a9fdf46fb52e902013fe8045b5761e34f1589b4661933109b9d57eec6d3c0c0",
      "bytes": 78207
    },
    "vision/qwen3vl/qwen3vl.go": {
      "sha256": "2a12dc188c4e2bd39f17ec60c502e7dd67b2ce5099d14c467cb5ee0fba53b55a",
      "bytes": 12521
    },
    "vision/vlm/benchmark_prefill.go": {
      "sha256": "106e73f59761477a8b931766a441d5fbe682c4876d3667f2d3bd32ca6d8b0ddb",
      "bytes": 13848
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
      "id": "v3_cpu_max1",
      "contract": "v3",
      "provider": "cpu",
      "policy": "cpu_only",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "vision_source": "computed",
      "vision_injected": false,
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
      "prefill_ms": 13885.719,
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
    },
    {
      "id": "v3_cpu_max1_repeat",
      "contract": "v3",
      "provider": "cpu",
      "policy": "cpu_only",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "vision_source": "computed",
      "vision_injected": false,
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
      "prefill_ms": 14044.384,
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
    },
    {
      "id": "v3_cpu_max2",
      "contract": "v3",
      "provider": "cpu",
      "policy": "cpu_only",
      "max_new_tokens": 2,
      "prefill_chunk_tokens": 8192,
      "vision_source": "computed",
      "vision_injected": false,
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
      "kv_storage_len": 261,
      "attention_mask_lengths": [
        261
      ],
      "prefill_ms": 11905.996,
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
    },
    {
      "id": "v3_cpu_max33",
      "contract": "v3",
      "provider": "cpu",
      "policy": "cpu_only",
      "max_new_tokens": 33,
      "prefill_chunk_tokens": 8192,
      "vision_source": "computed",
      "vision_injected": false,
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
      "kv_storage_len": 292,
      "attention_mask_lengths": [
        292
      ],
      "prefill_ms": 10506.713,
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
    },
    {
      "id": "v3_cpu_max96",
      "contract": "v3",
      "provider": "cpu",
      "policy": "cpu_only",
      "max_new_tokens": 96,
      "prefill_chunk_tokens": 8192,
      "vision_source": "computed",
      "vision_injected": false,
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
      "kv_storage_len": 355,
      "attention_mask_lengths": [
        355
      ],
      "prefill_ms": 9372.304,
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
    },
    {
      "id": "v3_cpu_max513",
      "contract": "v3",
      "provider": "cpu",
      "policy": "cpu_only",
      "max_new_tokens": 513,
      "prefill_chunk_tokens": 8192,
      "vision_source": "computed",
      "vision_injected": false,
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
      "kv_storage_len": 772,
      "attention_mask_lengths": [
        772
      ],
      "prefill_ms": 8352.846,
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
    },
    {
      "id": "v3_cpu_max1_chunk128",
      "contract": "v3",
      "provider": "cpu",
      "policy": "cpu_only",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 128,
      "vision_source": "computed",
      "vision_injected": false,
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
      "prefill_ms": 8534.38,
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
    },
    {
      "id": "v3_cuda_max1",
      "contract": "v3",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "vision_source": "computed",
      "vision_injected": false,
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
      "prefill_ms": 58.769,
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
    },
    {
      "id": "v3_cuda_max1_repeat",
      "contract": "v3",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "vision_source": "computed",
      "vision_injected": false,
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
      "prefill_ms": 52.94,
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
    },
    {
      "id": "v3_cuda_max2",
      "contract": "v3",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 2,
      "prefill_chunk_tokens": 8192,
      "vision_source": "computed",
      "vision_injected": false,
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
      "kv_storage_len": 261,
      "attention_mask_lengths": [
        261
      ],
      "prefill_ms": 55.368,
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
      "logits": {
        "length": 152680,
        "sha256": "aca840513069e5d6c5b4cb4eb9f9481f732c43b1117e0662195081b4415663d6",
        "finite": true,
        "abs_max": 23.71875,
        "mean_abs": 5.1438228393900225
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.71875,
      "hidden": {
        "length": 2048,
        "sha256": "07d142837bb416fa6c5dc17b442c98cfab076064deb1fae6645429f05b2ce275",
        "finite": true,
        "abs_max": 352.5,
        "mean_abs": 82.24065685272217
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
          "sha256": "977f53e39a47296a1cbd469af2791ea9a6db617d6197158ea5804e6cc68bd0a0",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.2527320198701302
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
          "sha256": "874c486297bb6662267ce298b79f00c29d5bdbbbbe796411f57609408f99f60f",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 1.0134520597283532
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
          "sha256": "1f8d63e68a25e2e5741def8522b66a7e88d87c5e02ae6841dc2b404b1347d289",
          "finite": true,
          "abs_max": 45.5625,
          "mean_abs": 1.3916584844242048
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
          "sha256": "9258c425c909654c3630257e8edde9473b0d999a2153942a2cfe136ac1977ec5",
          "finite": true,
          "abs_max": 173.625,
          "mean_abs": 14.181518421767173
        }
      ]
    },
    {
      "id": "v3_cuda_max33",
      "contract": "v3",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 33,
      "prefill_chunk_tokens": 8192,
      "vision_source": "computed",
      "vision_injected": false,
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
      "kv_storage_len": 292,
      "attention_mask_lengths": [
        292
      ],
      "prefill_ms": 56.449,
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
    },
    {
      "id": "v3_cuda_max96",
      "contract": "v3",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 96,
      "prefill_chunk_tokens": 8192,
      "vision_source": "computed",
      "vision_injected": false,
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
      "kv_storage_len": 355,
      "attention_mask_lengths": [
        355
      ],
      "prefill_ms": 58.399,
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
      "logits": {
        "length": 152680,
        "sha256": "33c279846897ed4f7571ef47ac591629ab58c7e23b1929a59e77f5052b220b82",
        "finite": true,
        "abs_max": 23.703125,
        "mean_abs": 5.147592213511748
      },
      "logits_top1_id": 152670,
      "logits_top1_value": 23.703125,
      "hidden": {
        "length": 2048,
        "sha256": "980b418952a338889c561178022c3c2caabcef1260c1e67cac36a003711635e3",
        "finite": true,
        "abs_max": 352.75,
        "mean_abs": 82.24445152282715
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
          "sha256": "c7eca408d2135f57ff964c20918d403ad695701bc0d074e91774857f97d1c761",
          "finite": true,
          "abs_max": 24,
          "mean_abs": 1.252732117738924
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
          "sha256": "158683f585596cf410084d6ab9a390e24a8e92e0bdb5cc6a8720a51b7c8bbbbf",
          "finite": true,
          "abs_max": 71.875,
          "mean_abs": 1.0135077736002411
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
          "sha256": "b4233478d202ed7fbc03cd29acf624598080890148e6c13e6e1858667e6e984c",
          "finite": true,
          "abs_max": 45.53125,
          "mean_abs": 1.3916718951171227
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
          "sha256": "9de1194b80750159b2d534a944926cf2207ffc7b064df5c099cac065863c5304",
          "finite": true,
          "abs_max": 173.875,
          "mean_abs": 14.182666842332289
        }
      ]
    },
    {
      "id": "v3_cuda_max513",
      "contract": "v3",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 513,
      "prefill_chunk_tokens": 8192,
      "vision_source": "computed",
      "vision_injected": false,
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
      "kv_storage_len": 772,
      "attention_mask_lengths": [
        772
      ],
      "prefill_ms": 87.379,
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
    },
    {
      "id": "v3_cuda_max1_chunk128",
      "contract": "v3",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 128,
      "vision_source": "computed",
      "vision_injected": false,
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
      "prefill_ms": 118.064,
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
    },
    {
      "id": "v4_cpu_max1",
      "contract": "v4",
      "provider": "cpu",
      "policy": "cpu_only",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "vision_source": "computed",
      "vision_injected": false,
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
      "prefill_ms": 9769.448,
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
    },
    {
      "id": "v4_cpu_max1_repeat",
      "contract": "v4",
      "provider": "cpu",
      "policy": "cpu_only",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "vision_source": "computed",
      "vision_injected": false,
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
      "prefill_ms": 7570.235,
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
    },
    {
      "id": "v4_cpu_max96",
      "contract": "v4",
      "provider": "cpu",
      "policy": "cpu_only",
      "max_new_tokens": 96,
      "prefill_chunk_tokens": 8192,
      "vision_source": "computed",
      "vision_injected": false,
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
      "prefill_ms": 7440.138,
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
    },
    {
      "id": "v4_cpu_max1_chunk128",
      "contract": "v4",
      "provider": "cpu",
      "policy": "cpu_only",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 128,
      "vision_source": "computed",
      "vision_injected": false,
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
      "prefill_ms": 8320.289,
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
    },
    {
      "id": "v4_cuda_max1",
      "contract": "v4",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "vision_source": "computed",
      "vision_injected": false,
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
      "prefill_ms": 43.321,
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
    },
    {
      "id": "v4_cuda_max1_repeat",
      "contract": "v4",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "vision_source": "computed",
      "vision_injected": false,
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
      "prefill_ms": 35.885,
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
    },
    {
      "id": "v4_cuda_max96",
      "contract": "v4",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 96,
      "prefill_chunk_tokens": 8192,
      "vision_source": "computed",
      "vision_injected": false,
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
      "prefill_ms": 37.939,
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
    },
    {
      "id": "v4_cuda_max1_chunk128",
      "contract": "v4",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 128,
      "vision_source": "computed",
      "vision_injected": false,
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
      "prefill_ms": 120.834,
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
    },
    {
      "id": "v3_cpu_max1_inject_cuda_vision",
      "contract": "v3",
      "provider": "cpu",
      "policy": "cpu_only",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "vision_source": "inject_cuda",
      "vision_injected": true,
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
      "prefill_ms": 7575.268,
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
    },
    {
      "id": "v3_cuda_max1_inject_cpu_vision",
      "contract": "v3",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "vision_source": "inject_cpu",
      "vision_injected": true,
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
      "prefill_ms": 57.936,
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
    },
    {
      "id": "v3_cpu_max1_fresh",
      "contract": "v3",
      "provider": "cpu",
      "policy": "cpu_only",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "vision_source": "computed",
      "vision_injected": false,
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
      "prefill_ms": 7479.234,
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
    },
    {
      "id": "v3_cuda_max1_fresh",
      "contract": "v3",
      "provider": "cuda",
      "policy": "require_gpu",
      "max_new_tokens": 1,
      "prefill_chunk_tokens": 8192,
      "vision_source": "computed",
      "vision_injected": false,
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
      "prefill_ms": 58.203,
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
  "comparisons": [
    {
      "id": "det_v3_cpu_repeat",
      "category": "determinism",
      "a": "v3_cpu_max1",
      "b": "v3_cpu_max1_repeat",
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
      ]
    },
    {
      "id": "det_v3_cuda_repeat",
      "category": "determinism",
      "a": "v3_cuda_max1",
      "b": "v3_cuda_max1_repeat",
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
      ]
    },
    {
      "id": "det_v4_cpu_repeat",
      "category": "determinism",
      "a": "v4_cpu_max1",
      "b": "v4_cpu_max1_repeat",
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
      ]
    },
    {
      "id": "det_v4_cuda_repeat",
      "category": "determinism",
      "a": "v4_cuda_max1",
      "b": "v4_cuda_max1_repeat",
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
      ]
    },
    {
      "id": "det_v3_cpu_fresh",
      "category": "determinism",
      "a": "v3_cpu_max1",
      "b": "v3_cpu_max1_fresh",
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
      ]
    },
    {
      "id": "det_v3_cuda_fresh",
      "category": "determinism",
      "a": "v3_cuda_max1",
      "b": "v3_cuda_max1_fresh",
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
      ]
    },
    {
      "id": "v3_cpu_cap_max2",
      "category": "cpu_capacity",
      "a": "v3_cpu_max1",
      "b": "v3_cpu_max2",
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
      ]
    },
    {
      "id": "v3_cpu_cap_max33",
      "category": "cpu_capacity",
      "a": "v3_cpu_max1",
      "b": "v3_cpu_max33",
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
      ]
    },
    {
      "id": "v3_cpu_cap_max96",
      "category": "cpu_capacity",
      "a": "v3_cpu_max1",
      "b": "v3_cpu_max96",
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
      ]
    },
    {
      "id": "v3_cpu_cap_max513",
      "category": "cpu_capacity",
      "a": "v3_cpu_max1",
      "b": "v3_cpu_max513",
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
      ]
    },
    {
      "id": "v4_cpu_cap_max96",
      "category": "cpu_capacity",
      "a": "v4_cpu_max1",
      "b": "v4_cpu_max96",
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
      ]
    },
    {
      "id": "v3_cuda_cap_max2",
      "category": "cuda_capacity",
      "a": "v3_cuda_max1",
      "b": "v3_cuda_max2",
      "logits": {
        "exact": false,
        "max_abs_diff": 0.05078125,
        "mean_abs_diff": 0.008333427465052575,
        "cosine": 0.9999985204661757,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.71875,
        "top1_value_b": 23.71875
      },
      "hidden": {
        "exact": false,
        "max_abs_diff": 1,
        "mean_abs_diff": 0.22835063934326172,
        "cosine": 0.9999957675973549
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
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        }
      ]
    },
    {
      "id": "v3_cuda_cap_max33",
      "category": "cuda_capacity",
      "a": "v3_cuda_max1",
      "b": "v3_cuda_max33",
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
      ]
    },
    {
      "id": "v3_cuda_cap_max96",
      "category": "cuda_capacity",
      "a": "v3_cuda_max1",
      "b": "v3_cuda_max96",
      "logits": {
        "exact": false,
        "max_abs_diff": 0.04296875,
        "mean_abs_diff": 0.0067722201144348616,
        "cosine": 0.9999988474314192,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.71875,
        "top1_value_b": 23.703125
      },
      "hidden": {
        "exact": false,
        "max_abs_diff": 1.125,
        "mean_abs_diff": 0.21017837524414062,
        "cosine": 0.9999964694381688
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
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        }
      ]
    },
    {
      "id": "v3_cuda_cap_max513",
      "category": "cuda_capacity",
      "a": "v3_cuda_max1",
      "b": "v3_cuda_max513",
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
      ]
    },
    {
      "id": "v4_cuda_cap_max96",
      "category": "cuda_capacity",
      "a": "v4_cuda_max1",
      "b": "v4_cuda_max96",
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
      ]
    },
    {
      "id": "contract_v3_v4_cpu_exact_cap",
      "category": "contract_parity",
      "a": "v3_cpu_max1",
      "b": "v4_cpu_max1",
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
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        }
      ]
    },
    {
      "id": "contract_v3_v4_cuda_exact_cap",
      "category": "contract_parity",
      "a": "v3_cuda_max1",
      "b": "v4_cuda_max1",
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
      ]
    },
    {
      "id": "contract_v4_cuda_max96_vs_v3_max1",
      "category": "contract_parity",
      "a": "v4_cuda_max96",
      "b": "v3_cuda_max1",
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
      ]
    },
    {
      "id": "contract_v4_cuda_max96_vs_v3_max96",
      "category": "contract_parity",
      "a": "v4_cuda_max96",
      "b": "v3_cuda_max96",
      "logits": {
        "exact": false,
        "max_abs_diff": 0.04296875,
        "mean_abs_diff": 0.0067722201144348616,
        "cosine": 0.9999988474314192,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.71875,
        "top1_value_b": 23.703125
      },
      "hidden": {
        "exact": false,
        "max_abs_diff": 1.125,
        "mean_abs_diff": 0.21017837524414062,
        "cosine": 0.9999964694381688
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
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        }
      ]
    },
    {
      "id": "contract_v4_cpu_max96_vs_v3_max1",
      "category": "contract_parity",
      "a": "v4_cpu_max96",
      "b": "v3_cpu_max1",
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
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        }
      ]
    },
    {
      "id": "contract_v4_cpu_max96_vs_v3_cpu_max96",
      "category": "contract_parity",
      "a": "v4_cpu_max96",
      "b": "v3_cpu_max96",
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
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        }
      ]
    },
    {
      "id": "chunk_v3_cpu",
      "category": "chunking",
      "a": "v3_cpu_max1",
      "b": "v3_cpu_max1_chunk128",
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
      ]
    },
    {
      "id": "chunk_v4_cpu",
      "category": "chunking",
      "a": "v4_cpu_max1",
      "b": "v4_cpu_max1_chunk128",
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
      ]
    },
    {
      "id": "chunk_v3_cuda",
      "category": "chunking",
      "a": "v3_cuda_max1",
      "b": "v3_cuda_max1_chunk128",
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
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        }
      ]
    },
    {
      "id": "chunk_v4_cuda",
      "category": "chunking",
      "a": "v4_cuda_max1",
      "b": "v4_cuda_max1_chunk128",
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
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        }
      ]
    },
    {
      "id": "provider_total",
      "category": "provider",
      "a": "v3_cpu_max1",
      "b": "v3_cuda_max1",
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
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        }
      ]
    },
    {
      "id": "provider_cpu_decoder_with_cuda_vision",
      "category": "cross_feed",
      "a": "v3_cpu_max1",
      "b": "v3_cpu_max1_inject_cuda_vision",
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
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        }
      ]
    },
    {
      "id": "provider_cuda_decoder_with_cpu_vision",
      "category": "cross_feed",
      "a": "v3_cuda_max1",
      "b": "v3_cuda_max1_inject_cpu_vision",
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
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        }
      ]
    },
    {
      "id": "provider_decoder_with_cpu_vision",
      "category": "cross_feed",
      "a": "v3_cpu_max1",
      "b": "v3_cuda_max1_inject_cpu_vision",
      "logits": {
        "exact": false,
        "max_abs_diff": 0.03515625,
        "mean_abs_diff": 0.005780408742432823,
        "cosine": 0.9999992281400555,
        "top1_a": 152670,
        "top1_b": 152670,
        "top1_equal": true,
        "top1_value_a": 23.71875,
        "top1_value_b": 23.703125
      },
      "hidden": {
        "exact": false,
        "max_abs_diff": 0.765625,
        "mean_abs_diff": 0.16674861311912537,
        "cosine": 0.9999977232817039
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
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        }
      ]
    },
    {
      "id": "provider_decoder_with_cuda_vision",
      "category": "cross_feed",
      "a": "v3_cuda_max1",
      "b": "v3_cpu_max1_inject_cuda_vision",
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
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.0.value",
          "layer": 0,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.key",
          "layer": 13,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.13.value",
          "layer": 13,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.key",
          "layer": 27,
          "kind": "key",
          "exact": false,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        },
        {
          "name": "present_key_values.27.value",
          "layer": 27,
          "kind": "value",
          "exact": false,
          "max_abs_diff": 0,
          "mean_abs_diff": 0
        }
      ]
    }
  ],
  "analysis": {
    "capacity_sweep": [
      {
        "contract": "v3",
        "provider": "cpu",
        "max_new_tokens": 1,
        "kv_storage_len": 260,
        "capacity_mod32": 4,
        "logical_mod32": 4,
        "attention_mask_len_final": 260,
        "logits_exact_vs_max1": true,
        "hidden_exact_vs_max1": true,
        "kv_exact_vs_max1": true
      },
      {
        "contract": "v3",
        "provider": "cpu",
        "max_new_tokens": 2,
        "kv_storage_len": 261,
        "capacity_mod32": 5,
        "logical_mod32": 4,
        "attention_mask_len_final": 261,
        "logits_exact_vs_max1": true,
        "hidden_exact_vs_max1": true,
        "kv_exact_vs_max1": true
      },
      {
        "contract": "v3",
        "provider": "cpu",
        "max_new_tokens": 33,
        "kv_storage_len": 292,
        "capacity_mod32": 4,
        "logical_mod32": 4,
        "attention_mask_len_final": 292,
        "logits_exact_vs_max1": true,
        "hidden_exact_vs_max1": true,
        "kv_exact_vs_max1": true
      },
      {
        "contract": "v3",
        "provider": "cpu",
        "max_new_tokens": 96,
        "kv_storage_len": 355,
        "capacity_mod32": 3,
        "logical_mod32": 4,
        "attention_mask_len_final": 355,
        "logits_exact_vs_max1": true,
        "hidden_exact_vs_max1": true,
        "kv_exact_vs_max1": true
      },
      {
        "contract": "v3",
        "provider": "cpu",
        "max_new_tokens": 513,
        "kv_storage_len": 772,
        "capacity_mod32": 4,
        "logical_mod32": 4,
        "attention_mask_len_final": 772,
        "logits_exact_vs_max1": true,
        "hidden_exact_vs_max1": true,
        "kv_exact_vs_max1": true
      },
      {
        "contract": "v3",
        "provider": "cuda",
        "max_new_tokens": 1,
        "kv_storage_len": 260,
        "capacity_mod32": 4,
        "logical_mod32": 4,
        "attention_mask_len_final": 260,
        "logits_exact_vs_max1": true,
        "hidden_exact_vs_max1": true,
        "kv_exact_vs_max1": true
      },
      {
        "contract": "v3",
        "provider": "cuda",
        "max_new_tokens": 2,
        "kv_storage_len": 261,
        "capacity_mod32": 5,
        "logical_mod32": 4,
        "attention_mask_len_final": 261,
        "logits_exact_vs_max1": false,
        "hidden_exact_vs_max1": false,
        "kv_exact_vs_max1": false
      },
      {
        "contract": "v3",
        "provider": "cuda",
        "max_new_tokens": 33,
        "kv_storage_len": 292,
        "capacity_mod32": 4,
        "logical_mod32": 4,
        "attention_mask_len_final": 292,
        "logits_exact_vs_max1": true,
        "hidden_exact_vs_max1": true,
        "kv_exact_vs_max1": true
      },
      {
        "contract": "v3",
        "provider": "cuda",
        "max_new_tokens": 96,
        "kv_storage_len": 355,
        "capacity_mod32": 3,
        "logical_mod32": 4,
        "attention_mask_len_final": 355,
        "logits_exact_vs_max1": false,
        "hidden_exact_vs_max1": false,
        "kv_exact_vs_max1": false
      },
      {
        "contract": "v3",
        "provider": "cuda",
        "max_new_tokens": 513,
        "kv_storage_len": 772,
        "capacity_mod32": 4,
        "logical_mod32": 4,
        "attention_mask_len_final": 772,
        "logits_exact_vs_max1": true,
        "hidden_exact_vs_max1": true,
        "kv_exact_vs_max1": true
      },
      {
        "contract": "v4",
        "provider": "cpu",
        "max_new_tokens": 1,
        "kv_storage_len": 260,
        "capacity_mod32": 4,
        "logical_mod32": 4,
        "attention_mask_len_final": 260,
        "logits_exact_vs_max1": true,
        "hidden_exact_vs_max1": true,
        "kv_exact_vs_max1": true
      },
      {
        "contract": "v4",
        "provider": "cpu",
        "max_new_tokens": 96,
        "kv_storage_len": 260,
        "capacity_mod32": 4,
        "logical_mod32": 4,
        "attention_mask_len_final": 260,
        "logits_exact_vs_max1": true,
        "hidden_exact_vs_max1": true,
        "kv_exact_vs_max1": true
      },
      {
        "contract": "v4",
        "provider": "cuda",
        "max_new_tokens": 1,
        "kv_storage_len": 260,
        "capacity_mod32": 4,
        "logical_mod32": 4,
        "attention_mask_len_final": 260,
        "logits_exact_vs_max1": true,
        "hidden_exact_vs_max1": true,
        "kv_exact_vs_max1": true
      },
      {
        "contract": "v4",
        "provider": "cuda",
        "max_new_tokens": 96,
        "kv_storage_len": 260,
        "capacity_mod32": 4,
        "logical_mod32": 4,
        "attention_mask_len_final": 260,
        "logits_exact_vs_max1": true,
        "hidden_exact_vs_max1": true,
        "kv_exact_vs_max1": true
      }
    ],
    "provider_decomposition": {
      "vision_features_max_abs_diff": 0.296875,
      "vision_features_mean_abs_diff": 0.002149625301697395,
      "vision_features_cosine": 0.9999120074653164,
      "total_logits_max_abs_diff": 0.03515625,
      "total_logits_mean_abs_diff": 0.006411948984741134,
      "total_logits_cosine": 0.9999992280865663,
      "vision_contribution_on_cpu_logits_max_abs_diff": 0.015625,
      "vision_contribution_on_cpu_logits_mean_abs_diff": 0.002639906411321494,
      "vision_contribution_on_cuda_logits_max_abs_diff": 0.04296875,
      "vision_contribution_on_cuda_logits_mean_abs_diff": 0.0067710496491089145,
      "decoder_contribution_with_cpu_vision_logits_max_abs_diff": 0.03515625,
      "decoder_contribution_with_cpu_vision_logits_mean_abs_diff": 0.005780408742432823,
      "decoder_contribution_with_cuda_vision_logits_max_abs_diff": 0.03515625,
      "decoder_contribution_with_cuda_vision_logits_mean_abs_diff": 0.005921838034938886
    },
    "mod32_rule_observed": true
  },
  "gate_checks": [
    {
      "id": "golden_fixture_binding",
      "passed": true,
      "detail": "fixture=4178b1726772e1d9821888cefa7e07afe96e8bbe214937917456a9b3c48233b6/3409 chat_sha=61e5a9a485dc1535cc5cbe29ad8da8fd7db4ff0d768843a3c2628285855ca477 input_tokens=260 visual_tokens=225 expected_top1=152670"
    },
    {
      "id": "runtime_prompt_and_image_tokens_match_golden",
      "passed": true,
      "detail": "all 26 runs prompt_tokens=260 image_tokens=225 (golden input=260 visual=225)"
    },
    {
      "id": "all_outputs_finite",
      "passed": true,
      "detail": "logits/hidden/vision/deepstack/KV finite for all 26 runs"
    },
    {
      "id": "expected_top1_token_reproduced",
      "passed": true,
      "detail": "all runs argmax(logits)=152670"
    },
    {
      "id": "kv_observation_shape_contract",
      "passed": true,
      "detail": "every run has 6 KV observations with shape [8,260,128]"
    },
    {
      "id": "execution_provider_and_graph_contract_verified",
      "passed": true,
      "detail": "v3 graph_contract=3, v4 graph_contract=4, CPU policy=cpu_only, CUDA policy=require_gpu strict_ep=true"
    },
    {
      "id": "v3_cpu_capacity_invariant_bitwise",
      "passed": true,
      "detail": "v3 CPU max1 equals max2/max33/max96/max513 bitwise in logits/hidden/KV"
    },
    {
      "id": "v4_cpu_capacity_invariant_bitwise",
      "passed": true,
      "detail": "v4 CPU max1 equals max96 bitwise in logits/hidden/KV"
    },
    {
      "id": "v3_cuda_capacity_mod32_equivalence_rule",
      "passed": true,
      "detail": "v3 CUDA capacity 32-modulus alignment predicts exact equality for max2/33/96/513 (layer 0 KV is capacity-invariant; deeper layers diverge when modulus differs)"
    },
    {
      "id": "v4_cuda_capacity_invariant_bitwise",
      "passed": true,
      "detail": "v4 CUDA max1 equals max96 bitwise in logits/hidden/KV"
    },
    {
      "id": "contract_v3_v4_exact_capacity_cuda_exact_cpu_topology_delta",
      "passed": true,
      "detail": "at exact prompt capacity max1: CUDA v3==v4 bitwise; CPU v3 vs v4 differs (max=0.015625 top1=152670/152670) because ScatterND and Concat graph topologies round differently on CPU even with identical mask length"
    },
    {
      "id": "contract_v4_ignores_max_new_tokens_bitwise",
      "passed": true,
      "detail": "v4 max96 equals v4 max1 bitwise on CPU and CUDA; v4 CUDA max96 equals v3 max1 (same mask+graph path), while v4 CPU differs from v3 max1/max96 due to graph topology"
    },
    {
      "id": "cpu_chunking_invariant_bitwise",
      "passed": true,
      "detail": "chunk128 prefill equals single-chunk prefill bitwise on CPU for v3 and v4"
    },
    {
      "id": "cuda_chunking_sensitive_non_invariant",
      "passed": true,
      "detail": "chunk128 differs from single-chunk on CUDA (v3 max=0.046875, v4 max=0.0507812)"
    },
    {
      "id": "determinism_in_session_bitwise",
      "passed": true,
      "detail": "repeat runs are bitwise equal within one engine for v3/v4 CPU/CUDA"
    },
    {
      "id": "determinism_fresh_engine_bitwise",
      "passed": true,
      "detail": "fresh-engine v3 baseline repeats are bitwise equal on CPU and CUDA"
    },
    {
      "id": "provider_vision_feature_delta_observed_and_bounded",
      "passed": true,
      "detail": "CPU vs CUDA vision features differ: max=0.296875 mean=0.00214963 cosine=0.999912007"
    },
    {
      "id": "vision_override_exact_provenance",
      "passed": true,
      "detail": "injected runs carry bit-identical source-provider vision features and deepstack hashes"
    },
    {
      "id": "cross_feed_isolates_vision_and_decoder_components",
      "passed": true,
      "detail": "CPU-with-CUDA-vision logits max=0.015625, CUDA-with-CPU-vision max=0.0429688, decoder-with-CPU-vision max=0.0351562"
    },
    {
      "id": "provider_total_delta_observed",
      "passed": true,
      "detail": "CPU vs CUDA logits differ: max=0.0351562 mean=0.00641195 cosine=0.999999228 top1=152670/152670"
    },
    {
      "id": "published_and_candidate_artifacts_unmodified",
      "passed": true,
      "detail": "published/candidate manifests, ONNX files and data file stats unchanged before/after runs"
    },
    {
      "id": "source_manifest_inputs_recorded",
      "passed": true,
      "detail": "10 runtime source files hashed before runs"
    }
  ],
  "gate_all_passed": true,
  "recommended": false,
  "adopted": false,
  "published_artifact_modified": false,
  "production_default_changed": false,
  "adoption_status": "diagnostic_evidence_only_no_publish",
  "limitations": [
    "Single 2B fp16 artifact pair (published v3 and Phase 47 candidate v4), single golden case multi_5obj_480x480 with a 260-token prompt on one Windows x64 host with an RTX 4070 Ti 12 GiB GPU and ONNX Runtime 1.32.0; no other model, fixture, provider, or platform is exercised.",
    "Prefill-only diagnostics (no autoregressive decode loop); results record final prefill logits and hidden state, not generated token sequences or task quality.",
    "Capacity-shaped attention mask sensitivity is empirically characterized by the tested capacities; the mod-32 equivalence class is consistent with 32-element KV tiling in the CUDA attention execution path but the exact kernel-internal mechanism is not proven.",
    "Cross-fed vision features isolate the vision-tower contribution from the combined embed+decoder execution-provider contribution; embed and decoder are not separated from each other.",
    "Chunked prefill covers only chunk=128 (3 chunks) versus single-chunk 8192 on the 260-token prompt; long-context chunking behavior is not re-tested here.",
    "Timing fields (prefill_ms) are recorded for context and are not a performance benchmark; no GPU memory or latency gate is claimed.",
    "Diagnostic evidence only: contract v4 remains unpublished, no manifest, ONNX graph, weight, tokenizer, golden fixture, or production default was modified."
  ]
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
	SingleChunkTokens      int    `json:"single_chunk_tokens"`
	ChunkedTokens          int    `json:"chunked_tokens"`
	ExpectedSingleChunks   int    `json:"expected_single_chunks"`
	ExpectedChunkedChunks  int    `json:"expected_chunked_chunks"`
	AttentionMaskModulus   int    `json:"attention_mask_length_modulus"`
	LogicalLenModulus      int    `json:"logical_len_modulus"`
	CapacitySweepMaxNew    []int  `json:"capacity_sweep_max_new_tokens"`
	MaxNewTokensBound      int    `json:"max_new_tokens_context_bound"`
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

type runRecord struct {
	ID                   string          `json:"id"`
	Contract             string          `json:"contract"`
	Provider             string          `json:"provider"`
	Policy               string          `json:"policy"`
	MaxNewTokens         int             `json:"max_new_tokens"`
	PrefillChunkTokens   int             `json:"prefill_chunk_tokens"`
	VisionSource         string          `json:"vision_source"`
	VisionInjected       bool            `json:"vision_injected"`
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
	Logits               tensorSummary   `json:"logits"`
	LogitsTop1ID         int             `json:"logits_top1_id"`
	LogitsTop1Value      float64         `json:"logits_top1_value"`
	Hidden               tensorSummary   `json:"hidden"`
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
	VisionFeatures    diffSummary `json:"vision_features"`
	VisionDeepstackEq [3]bool     `json:"vision_deepstack_exact"`
	KV                []kvDiff    `json:"kv"`
}

type capacityRow struct {
	Contract              string `json:"contract"`
	Provider              string `json:"provider"`
	MaxNewTokens          int    `json:"max_new_tokens"`
	KVStorageLen          int    `json:"kv_storage_len"`
	CapacityMod           int    `json:"capacity_mod32"`
	LogicalMod            int    `json:"logical_mod32"`
	AttentionMaskLenFinal int    `json:"attention_mask_len_final"`
	LogitsExactVsMax1     bool   `json:"logits_exact_vs_max1"`
	HiddenExactVsMax1     bool   `json:"hidden_exact_vs_max1"`
	KVExactVsMax1         bool   `json:"kv_exact_vs_max1"`
}

type providerDecomposition struct {
	VisionFeaturesMaxAbsDiff                 float64 `json:"vision_features_max_abs_diff"`
	VisionFeaturesMeanAbsDiff                float64 `json:"vision_features_mean_abs_diff"`
	VisionFeaturesCosine                     float64 `json:"vision_features_cosine"`
	TotalLogitsMaxAbsDiff                    float64 `json:"total_logits_max_abs_diff"`
	TotalLogitsMeanAbsDiff                   float64 `json:"total_logits_mean_abs_diff"`
	TotalLogitsCosine                        float64 `json:"total_logits_cosine"`
	VisionContributionOnCPULogitsMaxAbs      float64 `json:"vision_contribution_on_cpu_logits_max_abs_diff"`
	VisionContributionOnCPULogitsMeanAbs     float64 `json:"vision_contribution_on_cpu_logits_mean_abs_diff"`
	VisionContributionOnCUDALogitsMaxAbs     float64 `json:"vision_contribution_on_cuda_logits_max_abs_diff"`
	VisionContributionOnCUDALogitsMeanAbs    float64 `json:"vision_contribution_on_cuda_logits_mean_abs_diff"`
	DecoderContributionWithCPUVisionMaxAbs   float64 `json:"decoder_contribution_with_cpu_vision_logits_max_abs_diff"`
	DecoderContributionWithCPUVisionMeanAbs  float64 `json:"decoder_contribution_with_cpu_vision_logits_mean_abs_diff"`
	DecoderContributionWithCUDUVisionMaxAbs  float64 `json:"decoder_contribution_with_cuda_vision_logits_max_abs_diff"`
	DecoderContributionWithCUDUVisionMeanAbs float64 `json:"decoder_contribution_with_cuda_vision_logits_mean_abs_diff"`
}

type analysisEvidence struct {
	CapacitySweep         []capacityRow         `json:"capacity_sweep"`
	ProviderDecomposition providerDecomposition `json:"provider_decomposition"`
	Mod32RuleObserved     bool                  `json:"mod32_rule_observed"`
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
	Limitations               []string            `json:"limitations"`
}

var expectedRunIDs = []string{
	"v3_cpu_max1", "v3_cpu_max1_repeat", "v3_cpu_max2", "v3_cpu_max33", "v3_cpu_max96", "v3_cpu_max513",
	"v3_cpu_max1_chunk128",
	"v3_cuda_max1", "v3_cuda_max1_repeat", "v3_cuda_max2", "v3_cuda_max33", "v3_cuda_max96", "v3_cuda_max513",
	"v3_cuda_max1_chunk128",
	"v4_cpu_max1", "v4_cpu_max1_repeat", "v4_cpu_max96", "v4_cpu_max1_chunk128",
	"v4_cuda_max1", "v4_cuda_max1_repeat", "v4_cuda_max96", "v4_cuda_max1_chunk128",
	"v3_cpu_max1_inject_cuda_vision", "v3_cuda_max1_inject_cpu_vision",
	"v3_cpu_max1_fresh", "v3_cuda_max1_fresh",
}

var expectedGateIDs = []string{
	"golden_fixture_binding",
	"runtime_prompt_and_image_tokens_match_golden",
	"all_outputs_finite",
	"expected_top1_token_reproduced",
	"kv_observation_shape_contract",
	"execution_provider_and_graph_contract_verified",
	"v3_cpu_capacity_invariant_bitwise",
	"v4_cpu_capacity_invariant_bitwise",
	"v3_cuda_capacity_mod32_equivalence_rule",
	"v4_cuda_capacity_invariant_bitwise",
	"contract_v3_v4_exact_capacity_cuda_exact_cpu_topology_delta",
	"contract_v4_ignores_max_new_tokens_bitwise",
	"cpu_chunking_invariant_bitwise",
	"cuda_chunking_sensitive_non_invariant",
	"determinism_in_session_bitwise",
	"determinism_fresh_engine_bitwise",
	"provider_vision_feature_delta_observed_and_bounded",
	"vision_override_exact_provenance",
	"cross_feed_isolates_vision_and_decoder_components",
	"provider_total_delta_observed",
	"published_and_candidate_artifacts_unmodified",
	"source_manifest_inputs_recorded",
}

var expectedRuntimeSourceKeys = []string{
	"tools/vlm_m51/prefillattrib/main.go",
	"vision/qwen3vl/qwen3vl.go",
	"vision/vlm/benchmark_prefill.go",
	"vision/vlm/config.go",
	"vision/vlm/engine.go",
	"vision/vlm/kv_cache.go",
	"vision/vlm/manifest.go",
	"vision/vlm/mrope/mrope.go",
	"vision/vlm/prefill.go",
	"vision/vlm/sessions.go",
}

var expectedComparisonIDs = []string{
	"det_v3_cpu_repeat", "det_v3_cuda_repeat", "det_v4_cpu_repeat", "det_v4_cuda_repeat",
	"det_v3_cpu_fresh", "det_v3_cuda_fresh",
	"v3_cpu_cap_max2", "v3_cpu_cap_max33", "v3_cpu_cap_max96", "v3_cpu_cap_max513", "v4_cpu_cap_max96",
	"v3_cuda_cap_max2", "v3_cuda_cap_max33", "v3_cuda_cap_max96", "v3_cuda_cap_max513", "v4_cuda_cap_max96",
	"contract_v3_v4_cpu_exact_cap", "contract_v3_v4_cuda_exact_cap",
	"contract_v4_cuda_max96_vs_v3_max1", "contract_v4_cuda_max96_vs_v3_max96",
	"contract_v4_cpu_max96_vs_v3_max1", "contract_v4_cpu_max96_vs_v3_cpu_max96",
	"chunk_v3_cpu", "chunk_v4_cpu", "chunk_v3_cuda", "chunk_v4_cuda",
	"provider_total", "provider_cpu_decoder_with_cuda_vision", "provider_cuda_decoder_with_cpu_vision",
	"provider_decoder_with_cpu_vision", "provider_decoder_with_cuda_vision",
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
		return nil, errors.New("report bytes differ from embedded frozen Phase 51 report")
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
	for _, needle := range []string{"Windows x64 host", "published", "v3", "Phase 47", "v4", "multi_5obj_480x480", "260", "225", "greedy-argmax", "diagnostic"} {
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
		c.ExpectedKVLogicalLen != expectedKVLogicalLen || c.SingleChunkTokens != singleChunkTokens || c.ChunkedTokens != chunkedTokens ||
		c.ExpectedSingleChunks != expectedSingleChunks || c.ExpectedChunkedChunks != expectedChunkedChunks ||
		c.AttentionMaskModulus != maskModulus || c.LogicalLenModulus != logicalMod || c.MaxNewTokensBound != 513 ||
		!sameInts(c.CapacitySweepMaxNew, []int{1, 2, 33, 96, 513}) {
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

func validateRun(rr runRecord) error {
	if rr.Contract != "v3" && rr.Contract != "v4" {
		return fmt.Errorf("contract=%q", rr.Contract)
	}
	if rr.Provider != "cpu" && rr.Provider != "cuda" {
		return fmt.Errorf("provider=%q", rr.Provider)
	}
	wantPolicy := "cpu_only"
	wantGraph := "3"
	if rr.Provider == "cuda" {
		wantPolicy = "require_gpu"
	}
	if rr.Contract == "v4" {
		wantGraph = "4"
	}
	wantChunk := singleChunkTokens
	wantChunks := expectedSingleChunks
	if strings.Contains(rr.ID, "chunk128") {
		wantChunk = chunkedTokens
		wantChunks = expectedChunkedChunks
	}
	if rr.PrefillChunkTokens != wantChunk || rr.PrefillChunks != wantChunks {
		return fmt.Errorf("chunk tokens/chunks=%d/%d want %d/%d", rr.PrefillChunkTokens, rr.PrefillChunks, wantChunk, wantChunks)
	}
	wantSource := "computed"
	if rr.ID == "v3_cpu_max1_inject_cuda_vision" {
		wantSource = "inject_cuda"
	}
	if rr.ID == "v3_cuda_max1_inject_cpu_vision" {
		wantSource = "inject_cpu"
	}
	if rr.VisionSource != wantSource || rr.VisionInjected != (wantSource != "computed") {
		return fmt.Errorf("vision_source/injected=%q/%v want %q", rr.VisionSource, rr.VisionInjected, wantSource)
	}
	if rr.Policy != wantPolicy || rr.Execution.Policy != wantPolicy || rr.Execution.Provider != rr.Provider ||
		rr.Execution.ORTReportedVersion != "1.32.0" ||
		rr.Execution.CUDAInitialized != (rr.Provider == "cuda") || rr.Execution.StrictEP != (rr.Provider == "cuda") ||
		rr.Execution.VisionProvider != rr.Provider || rr.Execution.DecoderProvider != rr.Provider ||
		rr.Execution.EmbedProvider != "cpu" || rr.Execution.MaskProvider != "cpu" ||
		rr.Execution.GraphContractVersion != wantGraph || rr.Execution.Variant != variant || rr.Execution.ActivationDType != "float16" {
		return errors.New("execution info mismatch")
	}
	if rr.PromptTokens != expectedPromptTokens || rr.ImageTokens != expectedImageTokens {
		return fmt.Errorf("tokens=%d/%d want %d/%d", rr.PromptTokens, rr.ImageTokens, expectedPromptTokens, expectedImageTokens)
	}
	wantStorage := expectedPromptTokens
	if rr.Contract == "v3" {
		reserve := rr.MaxNewTokens - 1
		if reserve > 512 {
			reserve = 512
		}
		wantStorage += reserve
	}
	wantMask := []int{wantStorage}
	if wantChunks == expectedChunkedChunks {
		if rr.Contract == "v3" {
			wantMask = []int{wantStorage, wantStorage, wantStorage}
		} else {
			wantMask = []int{chunkedTokens, 2 * chunkedTokens, expectedPromptTokens}
		}
	}
	if rr.KVStorageLen != wantStorage || !sameInts(rr.AttentionMaskLengths, wantMask) {
		return fmt.Errorf("kv_storage=%d mask=%v want %d/%v", rr.KVStorageLen, rr.AttentionMaskLengths, wantStorage, wantMask)
	}
	if !finite64(rr.PrefillMS) || rr.PrefillMS <= 0 {
		return fmt.Errorf("prefill_ms=%v", rr.PrefillMS)
	}
	if !rr.VisionFinite || !rr.VisionFeatures.Finite || rr.VisionFeatures.Length != visionFeatureLen || !isHex64(rr.VisionFeatures.SHA256) {
		return errors.New("vision_features summary invalid")
	}
	if len(rr.VisionDeepstack) != 3 {
		return errors.New("vision_deepstack count != 3")
	}
	for i, ds := range rr.VisionDeepstack {
		if !ds.Finite || ds.Length != visionFeatureLen || !isHex64(ds.SHA256) {
			return fmt.Errorf("vision_deepstack[%d] invalid", i)
		}
	}
	if !rr.Logits.Finite || rr.Logits.Length != logitsLen || !isHex64(rr.Logits.SHA256) ||
		rr.LogitsTop1ID != expectedTop1ID || !finite64(rr.LogitsTop1Value) || !finite64(rr.Logits.AbsMax) || !finite64(rr.Logits.MeanAbs) {
		return errors.New("logits summary/top1 invalid")
	}
	if !rr.Hidden.Finite || rr.Hidden.Length != hiddenLen || !isHex64(rr.Hidden.SHA256) {
		return errors.New("hidden summary invalid")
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
			kv.Length != expectedKVLen || !kv.Finite || !isHex64(kv.SHA256) {
			return fmt.Errorf("kv[%d] invalid", i)
		}
	}
	if rr.MaxNewTokens < 1 || rr.MaxNewTokens > 513 {
		return fmt.Errorf("max_new_tokens=%d", rr.MaxNewTokens)
	}
	return nil
}

func validateComparison(cc comparisonRecord) error {
	if cc.Category == "" || cc.A == cc.B {
		return errors.New("category/self comparison invalid")
	}
	lg := cc.Logits
	if lg.Exact && (lg.MaxAbsDiff != 0 || lg.MeanAbsDiff != 0) || lg.Top1Equal != (lg.Top1A == lg.Top1B) ||
		!finite64(lg.MaxAbsDiff) || !finite64(lg.MeanAbsDiff) || !finite64(lg.Cosine) ||
		!finite64(lg.Top1ValueA) || !finite64(lg.Top1ValueB) || lg.MaxAbsDiff < 0 {
		return errors.New("logits diff inconsistent")
	}
	for _, ds := range []diffSummary{cc.Hidden, cc.VisionFeatures} {
		if ds.Exact && (ds.MaxAbsDiff != 0 || ds.MeanAbsDiff != 0) || !finite64(ds.MaxAbsDiff) || !finite64(ds.MeanAbsDiff) || !finite64(ds.Cosine) || ds.MaxAbsDiff < 0 {
			return errors.New("hidden/vision diff inconsistent")
		}
	}
	if len(cc.KV) != 2*expectedKVLayersNum {
		return errors.New("kv diff count != 6")
	}
	for i, kv := range cc.KV {
		layer := []int{0, 13, 27}[i/2]
		kind := "key"
		if i%2 == 1 {
			kind = "value"
		}
		if kv.Name != fmt.Sprintf("present_key_values.%d.%s", layer, kind) || kv.Layer != layer || kv.Kind != kind ||
			(kv.Exact && (kv.MaxAbsDiff != 0 || kv.MeanAbsDiff != 0)) || !finite64(kv.MaxAbsDiff) || !finite64(kv.MeanAbsDiff) || kv.MaxAbsDiff < 0 {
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
	type wantRow struct {
		contract, provider string
		maxNew, storage    int
		capMod             int
		logits, hidden, kv bool
	}
	wantRows := []wantRow{
		{"v3", "cpu", 1, 260, 4, true, true, true},
		{"v3", "cpu", 2, 261, 5, true, true, true},
		{"v3", "cpu", 33, 292, 4, true, true, true},
		{"v3", "cpu", 96, 355, 3, true, true, true},
		{"v3", "cpu", 513, 772, 4, true, true, true},
		{"v3", "cuda", 1, 260, 4, true, true, true},
		{"v3", "cuda", 2, 261, 5, false, false, false},
		{"v3", "cuda", 33, 292, 4, true, true, true},
		{"v3", "cuda", 96, 355, 3, false, false, false},
		{"v3", "cuda", 513, 772, 4, true, true, true},
		{"v4", "cpu", 1, 260, 4, true, true, true},
		{"v4", "cpu", 96, 260, 4, true, true, true},
		{"v4", "cuda", 1, 260, 4, true, true, true},
		{"v4", "cuda", 96, 260, 4, true, true, true},
	}
	if len(an.CapacitySweep) != len(wantRows) {
		return fmt.Errorf("capacity_sweep rows=%d want %d", len(an.CapacitySweep), len(wantRows))
	}
	for i, got := range an.CapacitySweep {
		w := wantRows[i]
		if got.Contract != w.contract || got.Provider != w.provider || got.MaxNewTokens != w.maxNew ||
			got.KVStorageLen != w.storage || got.CapacityMod != w.capMod || got.LogicalMod != logicalMod ||
			got.AttentionMaskLenFinal != w.storage || got.LogitsExactVsMax1 != w.logits ||
			got.HiddenExactVsMax1 != w.hidden || got.KVExactVsMax1 != w.kv {
			return fmt.Errorf("capacity_sweep[%d]=%+v mismatch", i, got)
		}
	}
	pd := an.ProviderDecomposition
	total := byID["provider_total"]
	cpuVision := byID["provider_cpu_decoder_with_cuda_vision"]
	cudaVision := byID["provider_cuda_decoder_with_cpu_vision"]
	decCPU := byID["provider_decoder_with_cpu_vision"]
	decCUDA := byID["provider_decoder_with_cuda_vision"]
	close := func(a, b float64) bool { return math.Abs(a-b) <= 1e-12 }
	if !close(pd.VisionFeaturesMaxAbsDiff, total.VisionFeatures.MaxAbsDiff) ||
		!close(pd.VisionFeaturesMeanAbsDiff, total.VisionFeatures.MeanAbsDiff) ||
		!close(pd.VisionFeaturesCosine, total.VisionFeatures.Cosine) ||
		!close(pd.TotalLogitsMaxAbsDiff, total.Logits.MaxAbsDiff) ||
		!close(pd.TotalLogitsMeanAbsDiff, total.Logits.MeanAbsDiff) ||
		!close(pd.TotalLogitsCosine, total.Logits.Cosine) ||
		!close(pd.VisionContributionOnCPULogitsMaxAbs, cpuVision.Logits.MaxAbsDiff) ||
		!close(pd.VisionContributionOnCPULogitsMeanAbs, cpuVision.Logits.MeanAbsDiff) ||
		!close(pd.VisionContributionOnCUDALogitsMaxAbs, cudaVision.Logits.MaxAbsDiff) ||
		!close(pd.VisionContributionOnCUDALogitsMeanAbs, cudaVision.Logits.MeanAbsDiff) ||
		!close(pd.DecoderContributionWithCPUVisionMaxAbs, decCPU.Logits.MaxAbsDiff) ||
		!close(pd.DecoderContributionWithCPUVisionMeanAbs, decCPU.Logits.MeanAbsDiff) ||
		!close(pd.DecoderContributionWithCUDUVisionMaxAbs, decCUDA.Logits.MaxAbsDiff) ||
		!close(pd.DecoderContributionWithCUDUVisionMeanAbs, decCUDA.Logits.MeanAbsDiff) {
		return errors.New("provider_decomposition inconsistent with comparisons")
	}
	if !finite64(pd.VisionFeaturesMaxAbsDiff) || pd.VisionFeaturesMaxAbsDiff <= 0 || pd.TotalLogitsMaxAbsDiff <= 0 ||
		pd.VisionContributionOnCPULogitsMaxAbs <= 0 || pd.VisionContributionOnCUDALogitsMaxAbs <= 0 ||
		pd.DecoderContributionWithCPUVisionMaxAbs <= 0 || pd.DecoderContributionWithCUDUVisionMaxAbs <= 0 {
		return errors.New("provider_decomposition deltas must be observed positive")
	}
	if !an.Mod32RuleObserved {
		return errors.New("mod32_rule_observed must be true")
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
			if part == "prefillattribcheck" {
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
	required := append([]string{"vision/vlm/benchmark_prefill_test.go", "tools/vlm_m51/02_hash_sources.py"}, expectedRuntimeSourceKeys...)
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
	reportPath := flag.String("report", reportPathDefault, "frozen Phase 51 report JSON")
	expectedSHA := flag.String("expected-sha256", reportSHA256, "expected report SHA-256")
	manifest2B := flag.String("manifest-2b", "", "published 2B manifest.json to bind")
	expectedManifest2BSHA := flag.String("expected-2b-manifest-sha256", "", "expected published 2B manifest SHA-256")
	candidateManifest := flag.String("candidate-manifest", "", "optional candidate 2B v4 manifest.json to bind")
	expectedCandidateSHA := flag.String("expected-candidate-manifest-sha256", "", "expected candidate manifest SHA-256")
	conversionRecord := flag.String("record-2b", "", "optional Phase 47 2B conversion record JSON to bind")
	sourceManifest := flag.String("source-manifest", "", "Phase 51 source manifest to verify")
	repoRoot := flag.String("repo-root", "", "repository root for source file re-hash verification")
	flag.Parse()
	if err := run(*reportPath, *expectedSHA, *manifest2B, *expectedManifest2BSHA, *candidateManifest, *expectedCandidateSHA, *conversionRecord, *sourceManifest, *repoRoot); err != nil {
		fmt.Fprintf(os.Stderr, "%s %v\n", checkerPrefix, err)
		os.Exit(1)
	}
	fmt.Printf("%s OK report=%s sha256=%s source_manifest=%s\n", checkerPrefix, *reportPath, reportSHA256, *sourceManifest)
}
