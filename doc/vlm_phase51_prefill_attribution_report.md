# Phase 51 报告：WeVisOne-VL-2B prefill capacity/provider attribution（v3/v4、CPU/CUDA、capacity-shaped mask 分歧定位；22/22 gate 通过，纯诊断未采纳）

- **日期**：2027-01-01
- **范围**：在已发布 WeVisOne-VL-2B FP16 contract v3 与仓库外 Phase 47 contract v4 候选上，用真实 Go `vision/vlm` + `vision/wevisone` 1 运行时新增的 prefill 诊断入口，完成 26 次运行、31 组 pairwise comparison、14 行 capacity sweep、vision/decoder provider 交叉注入分解与 chunked prefill/确定性检查；产出冻结报告、纯 Go checker、源码清单、ADR 与 CI 校验。
- **结论（诊断通过、未推荐未采纳）**：冻结报告 `gate_all_passed=true`，**22/22 gate 通过**，`recommended=false`、`adopted=false`、`adoption_status=diagnostic_evidence_only_no_publish`、`published_artifact_modified=false`、`production_default_changed=false`。已发布 2B manifest（`671924b9…75188`）仍为 contract v3，候选 v4 仍在仓库外 `_vlm_m47/2b-v4`，未发布；本阶段只提供归因证据，不改变任何生产默认或既有冻结证据。

## 1. 总体结果

- 环境：Windows x64、Go 1.26.2、24 logical CPUs、NVIDIA GeForce RTX 4070 Ti 12,282 MiB、driver 621.47、ONNX Runtime 1.32.0；CPU run 使用 `RAVEN_VLM_POLICY=cpu_only`，CUDA run 使用 `require_gpu` strict EP（`cuda_initialized=true`、`strict_ep=true`）。
- 方法：单 golden case `multi_5obj_480x480`（fixture SHA `4178b172…33b6` / 3,409 B；golden JSON SHA `16dd06cf…f99a` / 336,271 B；chat text SHA `61e5a9a4…a477`；input 260 tokens、225 image/visual tokens；期望 top-1 `152670`）；仅 prefill 一次、greedy argmax 取 final logits 的 top-1，不做自回归 decode loop。所有运行固定 `prompt_tokens=260`、`image_tokens=225`、6 个 KV 观测（层 0/13/27 的 key/value，逻辑 shape `[8,260,128]`）、top-1=`152670`、全部 tensor finite。
- 冻结核对：published 2B v3（manifest `671924b9…75188` / 19,618 B、fp16 decoder `bfae902a…1fa26` / 540,302 B、data `8f72a72a…5282` / 3,443,949,568 B）与 candidate 2B v4（manifest `1133cac0…10cd2` / 19,185 B、decoder `80ab094c…5d21a` / 540,786 B、共享同一 data）运行前后 manifest/decoder/vision/embed/data 均未变；Phase 47 conversion record `4f743db3…792b6` / 4,638 B 绑定一致（schema `m47-dynamic-kv-graph-conversion-v1`、contract 3→4、0 ScatterND、56 DynamicKVConcat、axis=2）。
- 报告：`tools/vlm_m51/out/prefill-attribution-report.json`，**211,362 B / SHA-256 `a3b9ec296d38700983192ac25bb6398b510bfb0949e636fa4e8c5f21d2776835`**，`generated_at=2027-01-01T07:57:27Z`。

### 1.1 26 次运行矩阵

| 组 | 运行 |
| --- | --- |
| v3 CPU | `max_new=1`、repeat、`max_new=2/33/96/513`、chunk=128（3 chunks），共 7 |
| v3 CUDA | 同矩阵 7 |
| v4 CPU | `max_new=1`、repeat、`max_new=96`、chunk=128，共 4 |
| v4 CUDA | 同矩阵 4 |
| 跨 provider vision 注入 | `v3_cpu_max1_inject_cuda_vision`、`v3_cuda_max1_inject_cpu_vision`，共 2 |
| fresh-engine 复跑 | v3 CPU / CUDA 各 1，共 2 |

- v3 `KVStorageLen = 260 + min(max_new - 1, 512)`、单 chunk mask `[storage]`、chunked v3 每个 chunk mask 均 `[storage]`（实测 `[260,260,260]`）；v4 `KVStorageLen = 260`、单 chunk mask `[260]`、chunked v4 累进 `[128,256,260]`。
- 所有 CUDA run `vision_provider=cuda`、`decoder_provider=cuda`、`embed_provider=cpu`、`mask_provider=cpu`；CPU run 全部 `cpu`；`graph_contract_version` v3=`3`、v4=`4`；`variant=fp16`、`activation_dtype=float16`。

### 1.2 capacity sweep（`max_new_tokens` → KV 容量/mask）

| contract | provider | max_new | KV storage | capacity%32 | logical%32 | final mask len | logits exact vs max1 | hidden exact | KV exact |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v3 | cpu | 1 | 260 | 4 | 4 | 260 | 是 | 是 | 是 |
| v3 | cpu | 2 | 261 | 5 | 4 | 261 | 是 | 是 | 是 |
| v3 | cpu | 33 | 292 | 4 | 4 | 292 | 是 | 是 | 是 |
| v3 | cpu | 96 | 355 | 3 | 4 | 355 | 是 | 是 | 是 |
| v3 | cpu | 513 | 772 | 4 | 4 | 772 | 是 | 是 | 是 |
| v3 | cuda | 1 | 260 | 4 | 4 | 260 | 是 | 是 | 是 |
| v3 | cuda | 2 | 261 | 5 | 4 | 261 | **否** | **否** | **否** |
| v3 | cuda | 33 | 292 | 4 | 4 | 292 | 是 | 是 | 是 |
| v3 | cuda | 96 | 355 | 3 | 4 | 355 | **否** | **否** | **否** |
| v3 | cuda | 513 | 772 | 4 | 4 | 772 | 是 | 是 | 是 |
| v4 | cpu | 1 | 260 | 4 | 4 | 260 | 是 | 是 | 是 |
| v4 | cpu | 96 | 260 | 4 | 4 | 260 | 是 | 是 | 是 |
| v4 | cuda | 1 | 260 | 4 | 4 | 260 | 是 | 是 | 是 |
| v4 | cuda | 96 | 260 | 4 | 4 | 260 | 是 | 是 | 是 |

- **v3 CPU / v4 CPU / v4 CUDA 对容量不敏感**（各自 bitwise 相等）。
- **v3 CUDA 遵循 capacity mod-32 等价类规则**：`capacity%32 == 260%32` 的 max1/max33/max513 与 max1 bitwise 相等；不等价类 max2、max96 出现有界差异：logits max abs `0.05078125` / `0.04296875`、hidden max abs `1.0` / `1.125`、cosine ≥ 0.999998，top-1 仍均为 `152670`；层 0 KV 恒 exact，层 13/27 KV 哈希不一致（数值 max/mean abs diff 均为 0，仅位级/符号零差异）。该等价类与 CUDA attention 路径 32 元素 tiling 一致，但 kernel 内部机制未直接证明。
- **v3 vs v4 @ exact capacity（max1）**：CUDA 上 bitwise 完全相等；CPU 上存在拓扑 delta（logits max `0.015625`、mean `0.0027202`、cosine `0.999999824`、hidden max `0.3125`、top-1 均为 `152670`），与相同 mask 长度下 `ScatterND` 与 `Concat` 图拓扑舍入不同一致。
- **v4 忽略 `max_new_tokens`**：v4 CPU/CUDA 的 max1 与 max96 bitwise 相等；CUDA `v4 max96 == v3 max1`（同 mask + 同图路径）且 `!= v3 max96`；CPU `v4 max96` 与 `v3 max1`/`v3 max96` 均在 logits 上差 `0.015625`（图拓扑 delta）。

### 1.3 chunked prefill / 确定性

| comparison | logits exact | logits max abs | hidden max abs | top-1 |
| --- | --- | --- | --- | --- |
| `chunk_v3_cpu` | 是 | 0 | 0 | 152670/152670 |
| `chunk_v4_cpu` | 是 | 0 | 0 | 152670/152670 |
| `chunk_v3_cuda` | 否 | 0.046875 | 0.875 | 152670/152670 |
| `chunk_v4_cuda` | 否 | 0.05078125 | 1.25 | 152670/152670 |

- CPU 上 chunk=128（3 chunks）与单 chunk 8192 对 v3/v4 均 bitwise 相等；CUDA 上均不等（top-1 相同；层 0 KV exact，层 13/27 KV 位级差异），说明 CUDA 对每 chunk 形状/累积顺序敏感，chunked prefill 本身也是 CUDA 数值差异来源之一。
- 同 engine repeat（`det_v3_cpu_repeat`/`det_v3_cuda_repeat`/`det_v4_cpu_repeat`/`det_v4_cuda_repeat`）与 v3 fresh-engine 复跑（CPU/CUDA）全部 bitwise 相等（logits/hidden/vision/KV 全 exact）。

### 1.4 provider 分解（vision tower vs embed+decoder）

- **CPU vs CUDA vision features**：max abs `0.296875`、mean abs `0.00214963`、cosine `0.999912007`；三个 deepstack 输出同样非 exact（有界），注入 run 的 vision features 与 deepstack[0..2] 哈希与对应源 provider run 逐位相同（`vision_override_exact_provenance` 通过）。
- **CPU vs CUDA 总 logits**：max abs `0.03515625`、mean abs `0.00641195`、cosine `0.999999228`、top-1 均为 `152670`；总 hidden max abs `0.6796875`。
- **交叉注入**：`CPU decoder + CUDA vision` logits max abs `0.015625`（mean `0.00263991`）；`CUDA decoder + CPU vision` logits max abs `0.04296875`（mean `0.00677105`、hidden max `1.09375`）；`decoder with CPU vision` 与 `decoder with CUDA vision` logits max abs 均为 `0.03515625`（mean `0.00578041` / `0.00592184`）。
- 结论：CPU↔CUDA 总差异由 vision tower provider 差异（较小但有界）与 embed+decoder provider 差异（主要贡献，且被 v3 CUDA capacity-shaped mask 进一步调制）叠加；本阶段未继续拆分 embed 与 decoder。

## 2. 实现与门禁

### 2.1 运行时诊断 API 与 runner

- `vision/vlm/benchmark_prefill.go`：新增 `BenchmarkPrefillDiagnostics(ctx, img, req, kvLayers, vision)`、`PrefillDiagnostics`、`PrefillKVObservation`、`PrefillVisionOverride`，暴露 prompt/image token 数、prefill chunk 数/耗时、vision features/deepstack、`VisionInjected`、`KVStorageLen`、`AttentionMaskLengths`、最终 prefill logits/hidden 及按逻辑长度切片的 KV；注入路径长度/有限性 fail-closed。新增 `vision/vlm/benchmark_prefill_test.go` 覆盖 nil engine、destroyed、nil ctx、未初始化四类错误。
- `tools/vlm_m51/prefillattrib/main.go`：schema `m51-prefill-attribution-report-v1`、report_type `vlm_m51_prefill_attribution`、runner prefix `prefillattrib:`；固化 26 次运行、31 组 comparison、14 行 capacity sweep、provider decomposition，并写入 10 项 `runtime_sources` SHA、published/candidate/conversion/fixture 绑定与 7 条 limitations。
- 诚实记录：首轮 runner 因 5 处口径 bug（v3 chunked mask 期望、v3/v4 CPU 位相等断言、v3 CUDA mod-32 判定、v4 max_new 断言、vision override 过严断言）得 17/22；修复 runner 后**整轮重跑 26 次**，第二轮 22/22。首轮草稿/日志仅留仓库外 `_vlm_m51/report-draft1-maskbug.json`、`runner-draft1-maskbug.log`，未入库未冻结。第二轮与首轮确定性数值一致（仅 `prefill_ms` 计时不同）。

### 2.2 22 项 gate

| # | gate id | 结果 | detail 摘要 |
| --- | --- | --- | --- |
| 1 | `golden_fixture_binding` | 通过 | fixture/chat/input/visual/expected top1 绑定 |
| 2 | `runtime_prompt_and_image_tokens_match_golden` | 通过 | 26/26 prompt=260 image=225 |
| 3 | `all_outputs_finite` | 通过 | logits/hidden/vision/deepstack/KV 全 finite |
| 4 | `expected_top1_token_reproduced` | 通过 | 所有 run argmax=152670 |
| 5 | `kv_observation_shape_contract` | 通过 | 每 run 6 KV，shape `[8,260,128]` |
| 6 | `execution_provider_and_graph_contract_verified` | 通过 | v3=3 / v4=4；CPU `cpu_only`；CUDA strict EP |
| 7 | `v3_cpu_capacity_invariant_bitwise` | 通过 | max1 == max2/33/96/513 bitwise |
| 8 | `v4_cpu_capacity_invariant_bitwise` | 通过 | max1 == max96 bitwise |
| 9 | `v3_cuda_capacity_mod32_equivalence_rule` | 通过 | mod-32 等价类预测 max2/33/96/513 是否 exact；层 0 KV 容量不变 |
| 10 | `v4_cuda_capacity_invariant_bitwise` | 通过 | max1 == max96 bitwise |
| 11 | `contract_v3_v4_exact_capacity_cuda_exact_cpu_topology_delta` | 通过 | exact capacity：CUDA v3==v4；CPU 差 max=0.015625、top1 同 |
| 12 | `contract_v4_ignores_max_new_tokens_bitwise` | 通过 | v4 CPU/CUDA max1==max96；CUDA v4max96==v3max1；CPU 呈拓扑 delta |
| 13 | `cpu_chunking_invariant_bitwise` | 通过 | v3/v4 CPU chunk128 == single bitwise |
| 14 | `cuda_chunking_sensitive_non_invariant` | 通过 | v3 max=0.046875、v4 max=0.0507812 |
| 15 | `determinism_in_session_bitwise` | 通过 | 四组合 repeat bitwise 相等 |
| 16 | `determinism_fresh_engine_bitwise` | 通过 | v3 CPU/CUDA fresh repeat bitwise 相等 |
| 17 | `provider_vision_feature_delta_observed_and_bounded` | 通过 | vision max=0.296875 mean=0.00214963 cosine=0.999912 |
| 18 | `vision_override_exact_provenance` | 通过 | 注入 run 与源 provider vision/deepstack 哈希逐位相同 |
| 19 | `cross_feed_isolates_vision_and_decoder_components` | 通过 | CPU+CUDAvision 0.015625；CUDA+CPUvision 0.0429688；decoder with CPU vision 0.0351562 |
| 20 | `provider_total_delta_observed` | 通过 | 总 logits max=0.0351562 mean=0.00641195 cosine=0.999999228 top1 同 |
| 21 | `published_and_candidate_artifacts_unmodified` | 通过 | 运行前后制品哈希/大小未变 |
| 22 | `source_manifest_inputs_recorded` | 通过 | 10 项 runtime sources 已哈希 |

### 2.3 纯 Go checker、源码清单与 CI

- `tools/vlm_m51/02_hash_sources.py` 生成 `tools/vlm_m51/out/phase51_source_manifest.txt`：schema `phase51-prefill-attribution-source-manifest-v1`、roots `vision/vlm,vision/qwen3vl,tools/vlm_m51`、suffixes `.go,.py`、排除自引用 `prefillattribcheck`；**77 文件 / 25,906 行**，aggregate `a8fc47455bc2b96a510a3d87ae07949ad542fb88271061f69295873d9e266e03`（7,615 B）。
- `tools/vlm_m51/prefillattribcheck`（纯 Go、无 CGO，fatal 前缀 `prefillattribcheck:`）：内嵌冻结报告并锁定 SHA/bytes/schema、runner prefix、26 run 顺序与全部字段、31 comparison 顺序/语义、14 capacity row、provider decomposition 与 22 gate 顺序/detail/`gate_all_passed == (failed == 0)`、7 条 limitations；严格 `DisallowUnknownFields` 并拒绝尾随 JSON；支持 published/candidate manifest、conversion record、source manifest 与 `-repo-root` 逐文件复算绑定。
- checker 测试（`main_test.go`）：冻结报告严格校验、未知字段/尾随 JSON 拒绝、44 项语义 mutation、8 项 source manifest 篡改（CR/无尾换行/aggregate/count/lines/hash/自引用/越界 root）、published/candidate manifest 与 conversion record 绑定、source manifest 与 runtime_sources 绑定、端到端 `run()`；`go test ./tools/vlm_m51/prefillattribcheck -count=1` 全部通过。CLI 全绑定（`-manifest-2b models/vlm/wevisone-vl-2b-onnx -candidate-manifest ../_vlm_m47/2b-v4 -record-2b ../_vlm_m47/2b-record.json -source-manifest ... -repo-root .`）通过。
- CI 在 Phase 50 校验段后、ORT multi-DLL matrix 段前新增 Phase 51 步骤：报告缺失 skip；存在时使用冻结 SHA + source manifest + `-repo-root .`，并在本地 2B manifest 存在时条件追加 `-manifest-2b` 与冻结 manifest SHA。仓库外 candidate/record 不在 CI 中要求。
- `vision/vlm` 新增诊断 API/测试后，若重算历史 m5/m6 源码清单 aggregate 会变化；历史 `tools/vlm_m5/out/m5_source_manifest.txt`、`m6_source_manifest.txt` 保持冻结未修改，本阶段以 Phase 51 source manifest 绑定当前源码。`.golangci.yml` 仅对冻结 runner 的未使用只读常量/诊断 helper 加路径豁免；checker 模板修复静态检查后重新生成；`golangci-lint run ./tools/vlm_m51/... ./vision/vlm/...` 0 issues。

## 3. 结论、限制与复现

- **归因结论**：(a) v3 CUDA 的 CPU↔CUDA 容量相关分歧只在 capacity%32 != logical%32 时出现，符合 32-modulus 等价类（层 0 KV 不变、深层分歧）；(b) v4 动态长度 KV 在 CPU/CUDA 上都消除容量敏感性，但 v4 CUDA 与单 chunk 8192 相比，chunked prefill 仍有与图执行顺序相关的有界差异；(c) 即使 mask 长度相同，CPU 上 v3 与 v4 仍有 `0.015625` logits 的图拓扑 delta（`ScatterND` vs `Concat` 舍入）；(d) vision tower provider 差异较小但有界（vision features max 0.296875），embed+decoder 差异是总 logits 差异主要组成（交叉注入分解）；(e) 同一 engine/新 engine 均 bitwise 确定。
- **local 复现命令**（需本机资产与 ORT DLL；运行产物写到仓库外）：
  - runner：`../_vlm_m51/runner2.exe -ort-lib E:/study-place/Davidche/2026/raven/lib/onnxruntime-win-x64-gpu_cuda12-1.32.0/lib/onnxruntime.dll -model-2b models/vlm/wevisone-vl-2b-onnx -candidate-2b ../_vlm_m47/2b-v4 -record-2b ../_vlm_m47/2b-record.json -fixture tools/vlm_m1/fixtures/images/multi_5obj_480x480.png -golden tools/vlm_m1/fixtures/m1_golden.json -repo-root . -out ../_vlm_m51/report-final.json`（PATH 前置 CUDA v12.9 bin；第二轮实际输出即冻结报告）。
  - checker：`go run ./tools/vlm_m51/prefillattribcheck -report tools/vlm_m51/out/prefill-attribution-report.json -source-manifest tools/vlm_m51/out/phase51_source_manifest.txt -repo-root .`；有本地模型/仓库外候选时追加 `-manifest-2b models/vlm/wevisone-vl-2b-onnx -candidate-manifest ../_vlm_m47/2b-v4 -record-2b ../_vlm_m47/2b-record.json`。
- **限制（7 条，冻结报告 limitations）**：① 单 2B 制品对/单 golden 260-token/单机 RTX 4070 Ti 12GiB/ORT 1.32.0；② 仅 prefill final logits/hidden，无 decode loop/生成序列/任务质量；③ mod-32 与 32 元素 tiling 一致但 kernel 内部机制未证；④ 交叉注入只分离 vision tower 与 embed+decoder，不拆分 embed 与 decoder；⑤ chunk 只测 128（3 chunks）vs 8192，不覆盖长上下文 chunk 行为；⑥ `prefill_ms` 仅上下文记录，不是性能门禁；⑦ 纯诊断：contract v4 未发布，未修改任何 manifest/图/权重/tokenizer/golden/生产默认。
- **后续**：把本阶段归因结论用于后续 v4 采纳/rollout 决策与 4B 复测；kernel 级 32-tiling 机制、embed/decoder 进一步拆分、多模型/多 fixture/多平台、4B v4 12 GiB 显存悬崖、Phase 44–50 遗留与任务质量/人工标注等仍见 `doc/todo.md` 与 ADR 0052。
