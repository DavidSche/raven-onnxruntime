# Phase 52 报告：WeVisOne-VL-2B prefill embed 放置中性、固定 vision/embed 的 decoder provider delta 与 chunked-prefill 归因（27 runs / 25 comparisons / 12 chunk rows；22/22 gate 通过，纯诊断未采纳）

- **日期**：2027-01-01
- **范围**：在 Phase 51 的 CPU↔CUDA / v3-v4 归因基础上，使用真实 Go `vision/vlm` + `vision/wevisone` 运行时新增的 `BenchmarkPrefillAttribution` 诊断入口，完成 27 次 prefill 运行、25 组 pairwise comparison、12 行 chunk sweep（chunk 64/128/256 vs 单 chunk 8192）、40 组 per-chunk embedding slice 对比、embed 放置（`EmbedOnGPU=false/true`）、预计算 embeddings 注入、vision override、固定 vision+embedding 的 CPU-vs-CUDA decoder 对比与 fresh-engine 确定性复跑；产出冻结报告、纯 Go checker、source manifest、ADR 与 CI 校验。
- **结论（诊断通过、未推荐未采纳）**：冻结报告 `gate_all_passed=true`，**22/22 gate 通过**，`recommended=false`、`adopted=false`、`adoption_status=diagnostic_evidence_only_no_publish`、`published_artifact_modified=false`、`production_default_changed=false`。已发布 2B manifest（`671924b9…75188`）仍为 contract v3，候选 v4 仍在仓库外 `_vlm_m47/2b-v4`，未发布；本阶段只提供诊断证据，不改变任何生产默认或既有冻结证据。

## 1. 总体结果

- 环境：Windows x64、Go 1.26.2、24 logical CPUs、NVIDIA GeForce RTX 4070 Ti 12,282 MiB、driver 621.47、ONNX Runtime 1.32.0；CPU run 使用 `RAVEN_VLM_POLICY=cpu_only`，CUDA run 使用 `require_gpu` strict EP（`cuda_initialized=true`、`strict_ep=true`）。
- 方法：单 golden case `multi_5obj_480x480`（fixture SHA `4178b172…33b6` / 3,409 B；golden JSON SHA `16dd06cf…f99a` / 336,271 B；chat text SHA `61e5a9a4…a477`；input 260 tokens、225 image/visual tokens；期望 top-1 `152670`）；仅 prefill、greedy argmax 取 final logits top-1，无自回归 decode loop。所有运行固定 `prompt_tokens=260`、`image_tokens=225`、6 个 KV 观测（层 0/13/27 key/value，最终逻辑 shape `[8,260,128]`）、top-1=`152670`、全部 tensor finite。
- 制品：published 2B v3（manifest `671924b9…75188` / 19,618 B、fp16 decoder `bfae902a…1fa26` / 540,302 B、data `8f72a72a…5282` / 3,443,949,568 B）与 candidate 2B v4（manifest `1133cac0…10cd2` / 19,185 B、decoder `80ab094c…5d21a` / 540,786 B、共享同一 data）；Phase 47 conversion record `4f743db3…792b6` / 4,638 B。运行前后 published/candidate manifest/decoder/vision/embed/data 全部未变。
- 报告：`tools/vlm_m52/out/prefill-embed-attribution-report.json`，**544,440 B / SHA-256 `5d0f9a524b794e6cae3bbad8f393c1c06f88f98da1b9895348a2da19c4cc7596`**，`generated_at=2027-01-01T09:16:50Z`。

### 1.1 27 次运行矩阵

| 组 | 运行 |
| --- | --- |
| 单 chunk（8192）基线 | `v3_cpu_single`、`v3_cuda_single_ecpu`、`v3_cuda_single_egpu`、`v4_cpu_single`、`v4_cuda_single_ecpu`、`v4_cuda_single_egpu`，共 6 |
| chunk sweep | {v3,v4} × {cpu,cuda} × {64,128,256}，共 12（chunks 5/3/2） |
| CUDA chunk128 + embed GPU | `v3_cuda_chunk128_egpu`，1 |
| 交叉注入 | `v3_cpu_vision_cuda`、`v3_cpu_vision_cuda_emb_cpu`、`v3_cpu_vision_cuda_emb_gpu`、`v3_cuda_vision_cuda`、`v3_cuda_vision_cuda_emb_cpu`、`v3_cuda_vision_cuda_emb_gpu`、`v3_cuda_vision_cpu`，共 7 |
| fresh-engine 复跑 | `v3_cuda_single_ecpu_fresh`，1 |

- 命名：`ecpu` = `EmbedOnGPU=false`（embed 在 CPU），`egpu` = `EmbedOnGPU=true`（embed 在 CUDA EP）；`v3_cpu_vision_cuda` 等注入 run 的 vision/embedding 来源由 ID 标明。
- 运行 invariant：v3 固定容量 KV `KVStorageLen=260`、各 chunk mask 均为 `[260]`；v4 动态长度 KV `KVStorageLen=260`、chunk 64 mask 累进 `[64,128,192,256,260]`、chunk 128 `[128,256,260]`、chunk 256 `[256,260]`；单 chunk mask `[260]`。每条 chunk 记录 `index/start/end/past_len/mask_len`、`embeddings` slice、chunk 末位 `logits`/`hidden` 与该 chunk 的 KV 观测。
- `EmbedOnGPU=false` 时 embed provider 恒 `cpu`；`EmbedOnGPU=true` 时 `ExecutionInfo.EmbedProvider=cuda` 且 strict CUDA EP 仍成立；所有 run 的 mask provider 恒 `cpu`（2B mask decoder 不在本阶段改变）。

## 2. 实测结果

### 2.1 embed 放置数值中性（EmbedOnGPU false vs true）

| comparison | embeddings exact | vision exact | logits exact | logits max | chunk outputs exact |
| --- | --- | --- | --- | --- | --- |
| `embed_v3_single_cpu_vs_gpu` | 是 | 是 | 是 | 0 | - |
| `embed_v4_single_cpu_vs_gpu` | 是 | 是 | 是 | 0 | - |
| `embed_v3_chunk128_cpu_vs_gpu` | 是 | 是 | 是 | 0 | 是 |

- 对应的 hidden 与 KV 均 bitwise exact（`max=0`），说明在相同输入（同一 vision features 与同一 prompt token）下，`embed_tokens.onnx` 在 CPU 与 CUDA EP 上的输出逐位相同，embed 放置本身不引入数值差异；`execution_provider_and_embed_placement_verified` 确认 27/27 run 的 provider/placement 记录与期望一致。
- 注入路径同样逐位精确：CPU engine 的 `v3_cpu_vision_cuda` vs `v3_cpu_vision_cuda_emb_cpu`（预计算 CPU-embed 注入）以及 `v3_cpu_vision_cuda_emb_cpu` vs `..._emb_gpu`（注入 CPU-embed vs GPU-embed）embeddings/logits/hidden 全 exact；CUDA engine 的 `cross_v3_cuda_vision_override`、`cross_v3_cuda_inject_cpu_embed`、`cross_v3_cuda_inject_gpu_embed` 相对 `v3_cuda_single_ecpu` 亦全 exact。注入 run 的 vision features/deepstack[0..2] 哈希与源 provider run 逐位相同，embedding 注入摘要与源 run 逐位相同。

### 2.2 关键区分：embed 放置中性 ≠ embeddings 与 vision provider 无关

`embed_tokens.onnx` 的输入包含 image features（vision tower 输出），因此跨 provider 注入 vision 会改变 embeddings：
- `cross_v3_cpu_native_vs_vision_cuda`（CPU 原生 vs 注入 CUDA vision）：vision max `0.296875`、embeddings max `0.296875`、logits max `0.015625`、cosine `0.999999798`、top-1 同；
- `cross_v3_cuda_with_cpu_vision`（CUDA 原生 vs 注入 CPU vision）：vision max `0.296875`、embeddings max `0.296875`、logits max `0.04296875`、cosine `0.999998900`、hidden max `1.09375`、top-1 同；
- 因而 Phase 51 的 "embed+decoder" 分解不能直接等同于 "embed 放置差异 + decoder 差异"：embeddings 的 provider 差异来自其上游 vision features，而 embed 模块本身放置中性。本阶段据此新增固定 vision+embedding 的对比来单独隔离 decoder provider。

### 2.3 decoder provider delta（固定注入 CUDA vision + CUDA-embed embeddings）

`cross_v3_decoder_fixed_vision_embed` = `v3_cpu_vision_cuda_emb_cpu` vs `v3_cuda_vision_cuda_emb_cpu`：两侧注入完全相同的 CUDA vision features 与相同 embeddings，仅 decoder provider 不同（CPU vs CUDA）。

| 指标 | 值 |
| --- | --- |
| embeddings exact / max | 是 / 0 |
| vision features/deepstack exact | 是 / 0 |
| logits exact / max / mean abs / cosine | 否 / `0.03515625` / `0.005921838` / `0.999999272` |
| logits top-1 A/B | 均 `152670`（值 `23.71875`） |
| hidden exact / max / mean abs / cosine | 否 / `0.6875` / `0.156908` / `0.999998025` |
| KV exact | 6/6 非 exact |
| chunk outputs exact | 否 |

- 证明即使 vision 与 embedding 完全相同，decoder provider 自身仍引入有界差异（logits max `0.03515625`、top-1 不变、cosine > 0.999999），且深层层（13/27）KV 的位级差异与该 decoder delta 同时存在。

### 2.4 CPU vs CUDA 总差异与 vision 贡献

| comparison | logits max | logits cosine | hidden max | vision max | embeddings max | top-1 |
| --- | --- | --- | --- | --- | --- | --- |
| `provider_v3_total` | `0.03515625` | `0.999999228` | `0.6796875` | `0.296875` | `0.296875` | 同 152670 |
| `cross_v3_cpu_native_vs_vision_cuda` | `0.015625` | `0.999999798` | `0.59375` | `0.296875` | `0.296875` | 同 152670 |
| `cross_v3_cuda_with_cpu_vision` | `0.04296875` | `0.999998900` | `1.09375` | `0.296875` | `0.296875` | 同 152670 |
| `cross_v3_decoder_fixed_vision_embed` | `0.03515625` | `0.999999272` | `0.6875` | 0 | 0 | 同 152670 |

- 结论：CPU↔CUDA 总差异 = vision tower provider 差异（vision max `0.296875`，经 embeddings 传入）叠加 decoder provider 差异（固定输入下 logits max `0.03515625`）；embed 模块放置不贡献数值差；`total_provider_delta_observed` 的 `embeddings_exact=false` 与 vision delta 一致。

### 2.5 chunked prefill 与 KV 边界

| contract | provider | chunk | chunks | logits max | cosine | top-1 相等 | hidden max | embeddings/vision | final KV |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v3 | cpu | 64/128/256 | 5/3/2 | 0 | 1 | 是 | 0 | exact | 6/6 exact |
| v4 | cpu | 64/128/256 | 5/3/2 | 0 | 1 | 是 | 0 | exact | 6/6 exact |
| v3 | cuda | 64 | 5 | `0.048828125` | `0.999998970` | 是 | `0.875` | exact | 层 0/13/27 全非 exact |
| v3 | cuda | 128 | 3 | `0.046875` | `0.999998716` | 是 | `0.875` | exact | 层 0 exact；层 13/27 非 exact |
| v3 | cuda | 256 | 2 | `0.0390625` | `0.999998949` | 是 | `0.875` | exact | 层 0 exact；层 13/27 非 exact |
| v4 | cuda | 64 | 5 | `0.052734375` | `0.999998495` | 是 | `1.0` | exact | 层 0/13/27 全非 exact |
| v4 | cuda | 128 | 3 | `0.05078125` | `0.999998473` | 是 | `1.25` | exact | 层 0 exact；层 13/27 非 exact |
| v4 | cuda | 256 | 2 | `0.0390625` | `0.999998915` | 是 | `1.25` | exact | 层 0 exact；层 13/27 非 exact |

- **CPU chunk 不变**：v3/v4 × 64/128/256 共 6 行全部 logits/hidden/embeddings/vision/KV 与单 chunk 8192 bitwise exact（`cpu_chunk_exact_count=6/6`）。
- **CUDA chunk 敏感**：6 行全部 logits 非 exact 但 top-1 均 `152670`、cosine ≥ 0.999998（`cuda_chunk_sensitive_count=6/6`）；embeddings 与 vision features 全 exact，说明分块本身不改变 tokenization/preprocess/vision/embed 输出，差异产生于 decoder/KV/chunk 形状执行。
- **逐 chunk embedding slice 不变**：`chunk_embedding_slice_invariant_all_runs` 校验 40/40 个 chunk 的 embedding slice 与单 chunk baseline 对应区间逐位相等（`chunk_embedding_slice_exact_count=40/40`）。
- **final KV 层边界模式**：CUDA chunk 64 时层 0（及 13/27）均非 exact；chunk≥128 时层 0 KV 恒 exact，层 13/27 恒非 exact（v3/v4 一致，均为 key/value 两个观测）；CUDA chunk 敏感性与层 13 以上的深层层差异一致。
- **first-chunk KV prefix**：CUDA 6 行的首 chunk KV 前缀均出现非 exact（`first_chunk_kv_prefix_non_exact_count=6/12`：12 行中 CPU 6 行全 exact、CUDA 6 行全非 exact）；`cuda_chunk_final_kv_layer_boundary_pattern` 独立校验上述层边界模式。
- **确定性**：`det_v3_cuda_ecpu_fresh`（新 engine）与 `v3_cuda_single_ecpu` 的 logits/hidden/embeddings/vision/KV/chunk outputs 全 bitwise exact。

## 3. 实现与门禁

### 3.1 运行时诊断 API 与 runner

- `vision/vlm/benchmark_prefill_attrib.go`：新增 `PrefillAttributionOptions`（`KVLayers []int`、`Vision *PrefillVisionOverride`、`Embeddings []float32`）、`PrefillChunkAttribution`（`Index/Start/End/PastLen/MaskLen`、末位 `Embeddings/Logits/Hidden`、`KV`）、`PrefillAttribution`（内嵌 `PrefillDiagnostics` + `EmbeddingInjected` + `Chunks`）与 `(*Engine).BenchmarkPrefillAttribution(ctx, img, req, opts)`；注入 fail-closed（embeddings 长度必须等于 `seqLen*hiddenSize`、不得含非有限值、vision override 必须带图）；`MaskLen` v3 用 `kvCache.capacity`、v4 用 `chunk.end`；`PastLen=chunk.start`。独立新 API 不改变 `BenchmarkPrefillDiagnostics` 签名，保持 Phase 51 checker 兼容。
- `vision/vlm/benchmark_prefill_attrib_test.go`：4 个单测覆盖错误注入、维度/有限性校验、vision override 无图拒绝、chunk/KV 观测；`go test ./vision/vlm -count=1` 通过。
- `tools/vlm_m52/embedattrib/main.go`：schema `m52-prefill-embed-attribution-report-v1`、report_type `vlm_m52_prefill_embed_provider_chunk_attribution`、runner prefix `embedattrib:`；固化 27 runs、25 comparisons、12 chunk_rows、40 chunk embedding slices、22 gates、11 runtime sources SHA、published/candidate/conversion/fixture 绑定与 7 条 limitations。
- 诚实记录：draft1 因 run ID 命名 bug 作废；draft2 整轮跑完后暴露 3 处 gate 判定口径 bug（`decoder_provider_delta_with_cpu_vision_observed` 与 `total_provider_delta_observed` 错误要求 embeddings exact；`cuda_chunk_first_prefix_divergence_observed` 把 6/12 写成 6/6）。修复方式：新增 `cross_v3_decoder_fixed_vision_embed` 固定 vision+embeddings 隔离 decoder，修正 total/prefix 断言，**整轮重跑 27 次**得到最终 22/22；draft1/draft2 报告与日志仅留仓库外 `_vlm_m52/`，未入库未冻结。

### 3.2 22 项 gate

| # | gate id | 结果 | detail 摘要 |
| --- | --- | --- | --- |
| 1 | `golden_fixture_binding` | 通过 | fixture/golden/prompt=260/visual=225/expected_top1=152670 绑定 |
| 2 | `runtime_prompt_and_image_tokens_match_golden` | 通过 | 27/27 run prompt=260 image=225 |
| 3 | `all_outputs_finite` | 通过 | 27 run 与 chunk tensors 全 finite |
| 4 | `expected_top1_token_reproduced` | 通过 | 27/27 run top1=152670 |
| 5 | `kv_and_chunk_observation_shape_contract` | 通过 | 最终 KV shape `[heads,260,headDim]`、chunk 覆盖与形状合法 |
| 6 | `execution_provider_and_embed_placement_verified` | 通过 | 27/27 run strict EP/provider/embed placement 一致 |
| 7 | `embed_placement_invariant_single_v3_v4` | 通过 | v3/v4 ecpu vs egpu emb/logits exact max=0 |
| 8 | `embed_placement_invariant_cuda_chunk128` | 通过 | emb/logits/chunkOutputs exact max=0 |
| 9 | `embed_injection_exact_cpu_engine` | 通过 | nativeVsInjected 与 injectedCpuVsGpu emb/logits 全 exact |
| 10 | `embed_injection_exact_cuda_engine` | 通过 | visionOverride/cpuEmbed/gpuEmbed 与基线全 exact |
| 11 | `vision_and_embedding_injection_provenance` | 通过 | 注入 vision/deepstack/embedding 摘要与源 run 逐位相同 |
| 12 | `cpu_vs_cuda_vision_feature_delta_observed_and_bounded` | 通过 | vision max=0.296875 cos=0.999912007；logits max=0.015625 cos=0.999999798 top1 同 |
| 13 | `decoder_provider_delta_fixed_vision_embed_observed` | 通过 | logits max=0.03515625 cos=0.999999272 top1 同；embeddings/vision exact |
| 14 | `total_provider_delta_observed` | 通过 | logits max=0.03515625 cos=0.999999228 embeddings_exact=false vision max=0.296875 top1 同 |
| 15 | `cpu_chunking_invariant_bitwise` | 通过 | CPU exact chunk rows=6/6 |
| 16 | `cuda_chunking_sensitive_non_invariant` | 通过 | CUDA non-exact top1-equal chunk rows=6/6 |
| 17 | `chunk_embeddings_slice_invariant_all_runs` | 通过 | chunk embedding slices exact=40/40 |
| 18 | `cuda_chunk_final_kv_layer_boundary_pattern` | 通过 | chunk≥128 层 0 exact、深层非 exact；chunk64 全层非 exact |
| 19 | `cuda_chunk_first_prefix_divergence_observed` | 通过 | first-chunk KV prefix non-exact rows=6/12 |
| 20 | `fresh_engine_determinism_exact` | 通过 | fresh engine logits/hidden/embeddings/kv/chunkOutputs 全 exact |
| 21 | `published_and_candidate_artifacts_unmodified` | 通过 | 运行前后制品哈希/大小未变 |
| 22 | `source_manifest_inputs_recorded` | 通过 | 11/11 runtime source hashes recorded |

### 3.3 纯 Go checker、源码清单与 CI

- `tools/vlm_m52/02_hash_sources.py` 生成 `tools/vlm_m52/out/phase52_source_manifest.txt`：schema `phase52-embed-attribution-source-manifest-v1`、roots `vision/vlm,vision/qwen3vl,tools/vlm_m52`、suffixes `.go,.py`、排除自引用 `embedattribcheck`；**79 文件 / 26,936 行**，7,826 B，SHA-256 `dca76413a8d97bcf1b424d5567838878d3e3cde6588fe095ee3d839f931773e4`，aggregate `917cef8de0413c427a6a646c4594d046d5344cb2d232b10caf888b23c9080ff0`。
- `tools/vlm_m52/embedattribcheck`（纯 Go、无 CGO，fatal prefix `embedattribcheck:`）：内嵌冻结报告并校验 SHA/bytes/schema/report_type/runner prefix、27 run 顺序与全部字段（含 per-chunk `index/start/end/past_len/mask_len/top1` 范围、KV 名称/shape、执行 provider/`EmbedProvider`）、25 comparison 顺序/精确 diff 数值/绝对常量（`0.03515625`、`0.999999272`、`0.6875` 等）、12 chunk row、40 chunk embedding slice、chunk-KV 前缀计数 6/12、22 gate 顺序/detail/`gate_all_passed == (failed == 0)`、7 limitations；严格 `DisallowUnknownFields` + 拒绝尾随 JSON；支持 published/candidate manifest（含冻结 SHA 绑定）、Phase 47 conversion record、source manifest 与 `-repo-root` 逐文件复算绑定。
- checker 由仓库外脚本从冻结报告 + runner 类型定义渲染生成（非手抄）；`main_test.go` 覆盖冻结报告严格校验、未知字段/尾随 JSON 拒绝、**56 项报告 semantic mutation**、**8 项 source manifest 篡改**（CR/无尾换行/aggregate/count/lines/hash/自引用/越界 root）、published/candidate manifest 与 conversion record 绑定、source manifest 与 runtime_sources 绑定、端到端 `run()`；`go test ./tools/vlm_m52/embedattribcheck -count=1` 全部通过。CLI 全绑定（`-report tools/vlm_m52/out/prefill-embed-attribution-report.json -expected-sha256 5d0f… -manifest-2b models/vlm/wevisone-vl-2b-onnx -expected-2b-manifest-sha256 6719… -candidate-manifest ../_vlm_m47/2b-v4 -expected-candidate-manifest-sha256 1133… -record-2b ../_vlm_m47/2b-record.json -source-manifest tools/vlm_m52/out/phase52_source_manifest.txt -repo-root .`）通过。
- CI 在 Phase 51 校验段后、ORT multi-DLL matrix 段前新增 Phase 52 步骤：报告缺失 skip；存在时用冻结 SHA + source manifest + `-repo-root .`，并在本地 2B manifest 存在时条件追加 `-manifest-2b` 与冻结 manifest SHA（仓库外 candidate/record 不在 CI 中要求）。
- `vision/vlm` 新增诊断 API/测试后，若重算历史 m5/m6 源码清单 aggregate 会变化；历史 `tools/vlm_m5/out/m5_source_manifest.txt`、`m6_source_manifest.txt` 保持冻结未修改，本阶段以独立 Phase 52 source manifest + runtime_sources 绑定当前源码。`.golangci.yml` 未新增 Phase 52 豁免；`golangci-lint run ./vision/vlm/... ./tools/vlm_m52/...` 0 issues。

## 4. 结论、限制与复现

- **归因结论**：(a) embed 模块放置（CPU vs CUDA EP）在单 chunk、chunk128 与注入路径上逐位中性；(b) embeddings 随 vision features 变化而非随 embed provider 变化，因此跨 provider 总差异可分解为 vision tower 差异（经 embeddings 传递）与 decoder provider 差异；(c) 固定 vision+embedding 时 decoder provider 自身 logits max `0.03515625`、top-1 不变、cosine > 0.999999；(d) CPU chunked prefill 对所有 chunk 尺寸 bitwise 不变，CUDA chunked prefill 对 64/128/256 全部敏感（top-1 不变、cosine ≥ 0.999998），embeddings/vision/逐 chunk embedding slice 全部不变，差异发生在 decoder/KV 执行，chunk64 连层 0 KV 也非 exact、chunk≥128 时层 0 exact 而层 13/27 非 exact，首 chunk KV 前缀已在 CUDA 上出现分歧；(e) 同 engine fresh-engine 均 bitwise 确定。
- **local 复现命令**（需本机资产与 ORT DLL；运行产物写到仓库外）：
  - runner：`../_vlm_m52_runner_final.exe -ort-lib E:/study-place/Davidche/2026/raven/lib/onnxruntime-win-x64-gpu_cuda12-1.32.0/lib/onnxruntime.dll -model-2b models/vlm/wevisone-vl-2b-onnx -candidate-2b ../_vlm_m47/2b-v4 -record-2b ../_vlm_m47/2b-record.json -fixture tools/vlm_m1/fixtures/images/multi_5obj_480x480.png -golden tools/vlm_m1/fixtures/m1_golden.json -repo-root . -out ../_vlm_m52/report-final.json`（PATH 前置 CUDA v12.9 bin；最终输出即冻结报告）。
  - checker：`go run ./tools/vlm_m52/embedattribcheck -report tools/vlm_m52/out/prefill-embed-attribution-report.json -source-manifest tools/vlm_m52/out/phase52_source_manifest.txt -repo-root .`；有本地模型/仓库外候选时追加 `-manifest-2b models/vlm/wevisone-vl-2b-onnx -candidate-manifest ../_vlm_m47/2b-v4 -record-2b ../_vlm_m47/2b-record.json`。
- **限制（7 条，冻结报告 limitations）**：① 单 2B fp16 制品对/单 golden 260-token/单机 Windows x64 RTX 4070 Ti 12GiB/ORT 1.32.0；无 4B、源权重、多 GPU 或跨平台证据；② 仅 prefill-only 贪心 top-1，无 decode loop/端到端生成/任务质量或生产默认声明；③ embed 放置中性只覆盖 fp16 `embed_tokens.onnx` 与该 prompt/chunk 矩阵，其他 variant/dtype/图/输入形状未覆盖；④ CUDA chunk 敏感性只覆盖 prompt=260 与 chunk 64/128/256，first-chunk KV prefix 只定位差异边界，未 instrument CUDA kernel、不证明内部机制；⑤ per-chunk logits/hidden 是 `BenchmarkPrefillAttribution` 暴露的 chunk 末位 decoder 输出，不是每个 prompt 位置的 token logits；⑥ `prefill_ms` 是运行时诊断 helper 记录的单次 embed+decoder prefill chunk 墙钟时间（不含 vision tower），不是性能基准；⑦ 纯诊断：`recommended=false`、`adopted=false`、`adoption_status=diagnostic_evidence_only_no_publish`，不改已发布制品/生产默认，未做 contract v4 rollout。
- **后续**：CUDA kernel 内部 32-tiling/chunk 机制验证；多 GPU/驱动/ORT 版本/跨平台复测；更细 chunk 尺寸与长上下文/4B 覆盖；contract v4 采纳与 rollout；4B 12 GiB 显存悬崖与 Phase 44–50 遗留、任务质量/人工标注等仍见 `doc/todo.md` 与 ADR 0053。
