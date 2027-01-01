# Phase 53 报告：WeVisOne-VL-2B 多 fixture prefill 归因矩阵（9 cases × 7 runs = 63 runs / 54 comparisons；22/22 gate 通过，纯诊断未采纳）

- **日期**：2027-01-01
- **范围**：把 Phase 51/52 的单 fixture prefill 归因扩展到 `tools/vlm_m1/fixtures/m1_golden.json` 中全部 9 个 generate golden case（不同 prompt/视觉 token 长度、分辨率与图像内容），每个 case 运行 7 个配置（v3/v4 × CPU、v3/v4 × CUDA `EmbedOnGPU=false/true`、v3 CPU + 注入 CUDA vision），产出 63 runs、54 comparisons、9 行 case_rows、矩阵汇总、冻结报告、纯 Go checker、source manifest、ADR 与 CI 校验。
- **结论（诊断通过、未推荐未采纳）**：冻结报告 `gate_all_passed=true`，**22/22 gate 通过**，`recommended=false`、`adopted=false`、`adoption_status=diagnostic_evidence_only_no_publish`、`published_artifact_modified=false`、`production_default_changed=false`。已发布 2B manifest（`671924b9…75188`）仍为 contract v3，候选 v4 仍在仓库外 `_vlm_m47/2b-v4`，未发布；本阶段只提供诊断证据，不改变任何生产默认或既有冻结证据。

## 1. 总体结果

- 环境：Windows x64、Go 1.26.2、24 logical CPUs、NVIDIA GeForce RTX 4070 Ti 12,282 MiB、driver 621.47、ONNX Runtime 1.32.0；CPU run 使用 `RAVEN_VLM_POLICY=cpu_only`，CUDA run 使用 `require_gpu` strict EP。
- 方法：`multifixture` runner 直接调用 Go `vision/vlm` 真实推理与诊断入口，单 chunk（`PrefillChunkTokens=8192` > 最大 prompt 260）、`MaxNewTokens=1`、greedy argmax 取 final logits top-1，无自回归 decode loop；KV 观测层 `[0,13,27]`（6 个 key/value 观测，最终逻辑 shape `[8,promptLen,128]`）；所有 63 run 产生 top-1=`152670`、全部 tensor finite。9/9 case 的 golden `expected_decode_next_token_id` 均为 `152670`。
- 制品：published 2B fp16 contract v3（manifest `671924b9…75188` / 19,618 B、decoder `bfae902a…1fa26` / 540,302 B、data `8f72a72a…5282` / 3,443,949,568 B、vision `dbec5474…93e66` / 932,819 B、embed `e92290a6…d5bef` / 757 B）与仓库外 Phase 47 candidate 2B v4（manifest `1133cac0…10cd2` / 19,185 B、decoder `80ab094c…5d21a` / 540,786 B、共享同一 data/vision/embed）；Phase 47 conversion record `4f743db3…792b6` / 4,638 B（`output_scatternd_nodes=0`、`output_dynamic_kv_concat_nodes=56`、`concat_axis=2`）。运行前后 published/candidate manifest/decoder/vision/embed/data 全部未变（`published_and_candidate_artifacts_unmodified`）。
- 报告：`tools/vlm_m53/out/prefill-multifixture-attribution-report.json`，**740,473 B / SHA-256 `53a70e8a60eeedb5ac52a58eb2806f10bb523602ae87caa1967206aac68f5baf`**，`generated_at=2027-01-01T12:25:38Z`，8 条 limitations。

### 1.1 9 个 fixture 与运行时 token 口径

| case | golden input | golden image/visual | runtime input | runtime image/visual | fixture image SHA / bytes |
| --- | ---: | ---: | ---: | ---: | --- |
| `square_1to1_1obj` | 179 | 144 | 179 | 144 | `1eac5098…a3ff` / 1,381 |
| `seg_square_1obj` | 184 | 144 | 184 | 144 | `1eac5098…a3ff` / 1,381 |
| `wide_2obj_640x320` | 235 | 200 | 235 | 200 | `d8be0c05…8747` / 2,294 |
| `tall_1obj_320x640` | 235 | 200 | 235 | 200 | `e9720db7…b38b` / 2,401 |
| `extreme_wide_1024x96` | 131 | 96 | 131 | 96 | `ff78fcdc…0ac94` / 655 |
| `ocr_chinese_512x256` | 157 | 128 | 157 | 128 | `d1a3462a…6f75` / 6,976 |
| `blank_empty_320x192` | **112** | **77** | **95** | **60** | `4299af59…96ab` / 670 |
| `multi_5obj_480x480` | 260 | 225 | 260 | 225 | `4178b172…33b6` / 3,409 |
| `no_match_unicorn_384x384` | 178 | 144 | 178 | 144 | `aa091740…e821` / 2,154 |

- **预处理差异说明**：运行时按 manifest `vlm.image_processor` 的 `min_pixels=16384 / max_pixels=2073600`（`imageproc.DefaultConfig()`，官方 wevisone_vl engine 默认值，覆盖 `processor_config` 的 65536/16777216）计算 token；M1 golden 使用 `processor_config` 的 `min_pixels=65536`，因此 `blank_empty_320x192` 的 golden 为 77 visual / 112 input_ids，而运行时为 60 visual / 95 prompt；其余 8 个 case 完全一致。报告同时记录 golden 与 runtime 两组字段，门禁断言 runtime 与 manifest 预处理一致、golden 仅记录不断言相等，并在 method 与 limitation 显式说明。
- golden JSON `tools/vlm_m1/fixtures/m1_golden.json`：336,271 B / SHA-256 `16dd06cf8b35a63db94f93872d6180fb27b95f97d9bca548b81640efdf6af99a`，10 个 case、8 张图片；本矩阵使用其中 9 个有 expected top-1 的 generate case，`obj_capture_square` 不在矩阵内。

### 1.2 63 次运行矩阵

| 组（每 case 7 个 run，按 case 顺序展开） | 数量 |
| --- | ---: |
| v3 CUDA single ecpu/egpu | 18 |
| v4 CUDA single ecpu/egpu | 18 |
| v3 CPU single + v3 CPU 注入 CUDA vision | 18 |
| v4 CPU single | 9 |
| 合计 | 63 |

- 命名：`<case>_<contract>_<provider>_single[_ecpu|_egpu]`，其中 `ecpu` = `EmbedOnGPU=false`、`egpu` = `EmbedOnGPU=true`；`<case>_v3_cpu_vision_cuda` 的 `VisionSource=injected:<case>_v3_cuda_single_ecpu`，其 vision features/deepstack 来自对应 v3 CUDA run。
- 每条 run 记录 `embed_on_gpu`、`embed_provider`（`EmbedOnGPU=false` 时恒 `cpu`，`EmbedOnGPU=true` 时 `cuda`；63 run 汇总 CPU embed 45、CUDA embed 18）、`VisionSource`、`prompt_tokens`、`image_tokens`、`visual_tokens`、`prefill_chunks=1`、`KVStorageLen=prompt_tokens`、6 个 KV 观测、单 chunk `embeddings/logits/hidden` 摘要与 top-1、`ExecutionInfo`（strict EP、mask provider）、全部 finite 标记。
- 54 组 comparison（每 case 6 组）：`provider_decomposition` 18（`total_provider_*`、`decoder_fixed_vision_*`）、`graph_contract` 18（`contract_cuda_*`、`contract_cpu_*`）、`embed_placement` 18（`embed_v3_*`、`embed_v4_*`）。

## 2. 实测结果

### 2.1 跨 9 个 case 的归因矩阵（每行均为 9/9 case 的汇总门禁）

| 对比 | logits exact | logits max_abs_diff | logits min cosine | top-1 相等 | 其他 |
| --- | ---: | ---: | ---: | ---: | --- |
| `embed_v3_*`（CUDA v3 ecpu vs egpu） | 9/9 | 0 | 1 | 9/9 | embeddings/vision/KV/chunk outputs 全 exact（18/18 组，108/108 KV 观测） |
| `embed_v4_*`（CUDA v4 ecpu vs egpu） | 9/9 | 0 | 1 | 9/9 | 同上 |
| `contract_cuda_*`（CUDA v3 vs v4） | 9/9 | 0 | 1 | 9/9 | embeddings/vision/KV/chunk outputs 全 exact（54/54 KV 观测） |
| `contract_cpu_*`（CPU v3 vs v4） | 0/9 | 0.02734375 | 0.999999590 | 9/9 | embeddings/vision exact；KV 层 0 value exact、层 0 key/层 13/27 非 exact（9/54 观测 exact） |
| `total_provider_*`（CPU vs CUDA） | 0/9 | 0.09375 | 0.999996440 | 9/9 | vision max=1.3125、vision min cosine=0.999670035；embeddings/vision 非 exact 9/9；KV 0/108 exact |
| `decoder_fixed_vision_*`（固定 CUDA vision 的 CPU vs CUDA decoder） | 0/9 | 0.0546875 | 0.999998410 | 9/9 | embeddings/vision exact 9/9；KV 0/54 exact |

- 诊断边界（仅本归因研究报告口径，非模型验收门禁）：logits `max_abs_diff<=0.25 && cosine>=0.999`；vision `max_abs_diff<=4.0 && cosine>=0.99`。全部 9 case 均有界通过。
- 结论与 Phase 51/52 一致并泛化到全部 9 个 generate case：embed 模块放置（CPU vs CUDA EP）数值中性；CUDA 上 v3 与 v4 contract 完全 exact；CPU 上 v3/v4 存在有界拓扑差（最大 logits 差 0.02734375，top-1 全部不变）；CPU↔CUDA 总差异由 vision tower 差异（经 embeddings 传递）与 decoder provider 差异叠加，固定 vision/embedding 后 decoder provider 自身仍有有界差异且 top-1 不变。

### 2.2 各 case 明细

| case | runtime prompt | runtime visual | total logits max | total logits cos | total vision max | CPU v3/v4 logits max | CPU v3/v4 cos | fixed-vision decoder logits max | fixed-vision decoder cos |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `square_1to1_1obj` | 179 | 144 | 0.03515625 | 0.999999172 | 0.3046875 | 0.015625 | 0.999999875 | 0.03125 | 0.999999312 |
| `seg_square_1obj` | 184 | 144 | 0.0546875 | 0.999997998 | 0.3046875 | 0.0234375 | 0.999999649 | 0.05078125 | 0.999998410 |
| `wide_2obj_640x320` | 235 | 200 | 0.03515625 | 0.999999208 | **1.3125** | 0.015625 | 0.999999835 | 0.03515625 | 0.999999302 |
| `tall_1obj_320x640` | 235 | 200 | 0.03125 | 0.999999368 | 0.34765625 | 0.015625 | 0.999999856 | 0.02734375 | 0.999999399 |
| `extreme_wide_1024x96` | 131 | 96 | 0.03515625 | 0.999999180 | 0.36328125 | 0.015625 | 0.999999844 | 0.03515625 | 0.999999254 |
| `ocr_chinese_512x256` | 157 | 128 | **0.09375** | **0.999996440** | 0.265625 | **0.02734375** | **0.999999590** | **0.0546875** | **0.999998467** |
| `blank_empty_320x192` | 95 | 60 | 0.037109375 | 0.999999162 | 0.10546875 | 0.015625 | 0.999999878 | 0.0390625 | 0.999999189 |
| `multi_5obj_480x480` | 260 | 225 | 0.03515625 | 0.999999228 | 0.296875 | 0.015625 | 0.999999824 | 0.03515625 | 0.999999272 |
| `no_match_unicorn_384x384` | 178 | 144 | 0.0390625 | 0.999999226 | 0.3125 | 0.015625 | 0.999999883 | 0.03125 | 0.999999504 |

- 最大差异出现在 `ocr_chinese_512x256`（total logits max 0.09375、cosine 0.999996440；fixed-vision decoder max 0.0546875），全部 case top-1 仍为 `152670`；vision feature 最大差异出现在 `wide_2obj_640x320`（1.3125），仍远在 4.0/0.99 诊断边界内。

## 3. 实现与门禁

### 3.1 runner 与运行时口径

- `tools/vlm_m53/multifixture/main.go`：schema `m53-prefill-multifixture-attribution-report-v1`、report_type `vlm_m53_wevisone2b_prefill_multifixture_provider_contract_attribution`、runner prefix `multifixture:`；固定 9 case、63 run、54 comparison、22 gate、13 runtime sources、8 limitations；按 provider/contract group 复用 engine（每组 9 case，单 engine 以规避 12 GiB 显存），`validateRunInvariants` 按 fixture 校验 prompt/visual、KV shape/长度、embeddings/logits/hidden 大小、top-1、strict EP、`EmbedProvider`、`VisionSource` 与有限性；`golden_fixture_binding` 校验 golden JSON SHA/bytes 与 fixture 绑定。
- runner 诚实性修复记录：draft1 使用的 runner 尚未包含 13 项 runtime source（含 imageproc config/process）与 golden invariant 的恒假断言修复，且 `golden_fixture_binding` 条件有笔误；修正 `runtimeSourceIDs` 13 项、`golden_fixture_binding` 字段一致性/范围检查、`published_and_candidate_artifacts_unmodified` detail 后**整轮重跑 63 run** 得到最终报告；draft1 结果仅留仓库外 `_vlm_m53/`，未入库未冻结。
- 预处理口径采用 `imageproc.DefaultConfig()`（manifest `vlm.image_processor` 的 16384/2073600）而非 `processor_config` 的 65536；`blank_empty_320x192` 的 95/60 vs golden 112/77 已在报告 method、limitations 与 fixture 双字段中显式记录，门禁名称为 `runtime_prompt_and_image_tokens_match_manifest_preprocessing`。

### 3.2 22 项 gate

| # | gate id | 结果 | detail 摘要 |
| --- | --- | --- | --- |
| 1 | `golden_fixture_binding` | 通过 | golden=16dd06cf8b35a63d fixtures=9/9 |
| 2 | `golden_case_expected_top1_id_consistent` | 通过 | all 9 golden cases expected_top1=152670 |
| 3 | `runtime_prompt_and_image_tokens_match_manifest_preprocessing` | 通过 | all 63 runs match manifest image-processor runtime token counts; golden runtime differences recorded per fixture |
| 4 | `expected_run_matrix_complete` | 通过 | runs=63 unique=63 want=63 |
| 5 | `all_outputs_finite` | 通过 | all 63 runs and single-chunk tensors finite |
| 6 | `expected_top1_token_reproduced` | 通过 | top1 matching cases=9/9 |
| 7 | `kv_and_observation_shape_contract` | 通过 | all 63 runs single-chunk KV shape [8,promptLen,128] valid |
| 8 | `execution_provider_and_embed_placement_verified` | 通过 | all 63 runs strict EP/provider/embed placement verified |
| 9 | `embed_placement_neutral_cuda_v3_all_cases` | 通过 | v3 CUDA embed-placement fully exact cases=9/9 |
| 10 | `embed_placement_neutral_cuda_v4_all_cases` | 通过 | v4 CUDA embed-placement fully exact cases=9/9 |
| 11 | `cuda_v3_v4_exact_capacity_all_cases` | 通过 | v3 vs v4 CUDA fully exact cases=9/9 |
| 12 | `cpu_v3_v4_topology_delta_bounded_all_cases` | 通过 | CPU v3 vs v4 logits max=0.02734375 min_cos=0.999999590 (bounds max<=0.25 cos>=0.999) |
| 13 | `cpu_v3_v4_topology_delta_observed` | 通过 | CPU v3 vs v4 non-exact logits cases=9/9 top1_equal_cases=9/9 |
| 14 | `total_provider_cpu_vs_cuda_top1_equal_all_cases` | 通过 | CPU vs CUDA top1 equal cases=9/9 |
| 15 | `total_provider_cpu_vs_cuda_delta_bounded_all_cases` | 通过 | total delta logits max=0.09375 min_cos=0.999996440 vision max=1.3125 min_cos=0.999670035 (bounds logits max<=0.25 cos>=0.999 vision max<=4 cos>=0.99) |
| 16 | `total_provider_delta_observed` | 通过 | total delta non-exact logits cases=9/9 vision=9/9 embeddings=9/9 |
| 17 | `fixed_vision_embeddings_and_vision_exact_all_cases` | 通过 | fixed-vision decoder cases embeddings_exact=9/9 vision_exact=9/9 |
| 18 | `decoder_provider_delta_fixed_vision_top1_equal_all_cases` | 通过 | fixed-vision decoder top1 equal cases=9/9 |
| 19 | `decoder_provider_delta_fixed_vision_bounded_all_cases` | 通过 | fixed-vision decoder logits max=0.0546875 min_cos=0.999998410 (bounds max<=0.25 cos>=0.999) |
| 20 | `decoder_provider_delta_fixed_vision_observed` | 通过 | fixed-vision decoder non-exact logits cases=9/9 non-exact KV cases=9/9 |
| 21 | `published_and_candidate_artifacts_unmodified` | 通过 | published unchanged=true candidate unchanged=true |
| 22 | `source_manifest_inputs_recorded` | 通过 | runtime source hashes recorded=13 want=13 |

### 3.3 纯 Go checker、源码清单与 CI

- `tools/vlm_m53/02_hash_sources.py` 生成 `tools/vlm_m53/out/phase53_source_manifest.txt`：schema `phase53-multifixture-attribution-source-manifest-v1`、roots `vision/vlm,vision/qwen3vl,tools/vlm_m53`、suffixes `.go,.py`、排除自引用 `multifixturecheck`；**79 文件 / 26,602 行**，7,834 B，SHA-256 `a6ceb284248170b872cdb616a128f144223d04b898773a54130aca476443631e`，aggregate `0857a523dc20eefb3950852aebd143a4f502388cf6a9bad66d3906309545ed4b`。
- `tools/vlm_m53/multifixturecheck`（纯 Go、无 CGO，fatal prefix `multifixturecheck:`，811,334 B）：内嵌冻结报告并校验 SHA/bytes/schema/report_type/runner prefix、9 fixture（含 `blank_empty_320x192` 的 golden 112/77/77 与 runtime 95/60/60 特例及 `multi_5obj_480x480` 的固定 image/chat hashes）、63 run 顺序与全部字段（prompt/image/visual tokens、KV 名称/shape/length、`ExecutionInfo`/`EmbedProvider`/`VisionSource`/注入 provenance、chunk 字段、top-1、logits/hidden 长度）、54 comparison 顺序/类别/来源 id/精确 diff 数值/绝对常量、9 行 `case_rows` 与 `matrix` 全字段重算比对、22 gate 顺序/detail/`gate_all_passed == (failed == 0)`、8 条 limitations、13 项 runtime sources；严格 `DisallowUnknownFields` + 拒绝尾随 JSON；支持 published/candidate manifest（含冻结 SHA 绑定）、Phase 47 conversion record、source manifest 与 `-repo-root` 逐文件复算绑定。
- checker 由仓库外脚本 `../_vlm_m53/make_checker.py` 从冻结报告 + runner 类型定义渲染生成（非手抄）；`main_test.go` 覆盖冻结报告严格校验、未知字段/尾随 JSON 拒绝、**67 项报告 semantic mutation**、**8 项 source manifest 篡改**（CR/无尾换行/aggregate/count/lines/hash/自引用/越界 root）、published/candidate manifest 与 conversion record 绑定、source manifest 与 runtime_sources 绑定、端到端 `run()`；`go test ./tools/vlm_m53/multifixturecheck -count=1` 通过。CLI 全绑定（`-report tools/vlm_m53/out/prefill-multifixture-attribution-report.json -expected-sha256 53a7… -manifest-2b models/vlm/wevisone-vl-2b-onnx -expected-2b-manifest-sha256 6719… -candidate-manifest ../_vlm_m47/2b-v4 -expected-candidate-manifest-sha256 1133… -record-2b ../_vlm_m47/2b-record.json -source-manifest tools/vlm_m53/out/phase53_source_manifest.txt -repo-root .`）通过。
- CI 在 Phase 52 校验段后、ORT multi-DLL matrix 段前新增 Phase 53 步骤：报告缺失 skip；存在时用冻结 SHA + source manifest + `-repo-root .`，并在本地 2B manifest 存在时条件追加 `-manifest-2b` 与冻结 manifest SHA（仓库外 candidate/record 不在 CI 中要求）。
- `vision/vlm` 未新增/修改生产逻辑，本阶段 `vision/vlm` 文件与 Phase 52 一致；历史 `tools/vlm_m5/out/m5_source_manifest.txt`、`m6_source_manifest.txt` 保持冻结未修改；本阶段以独立 Phase 53 source manifest + runtime_sources 绑定当前源码。`.golangci.yml` 未新增 Phase 53 豁免；`golangci-lint run ./vision/vlm/... ./tools/vlm_m53/...` 0 issues；全量相关回归 `go test ./vision/vlm/... ./vision/wevisone ./vision/qwen3vl ./tools/vlm_m53/... -count=1` 通过。

## 4. 结论、限制与复现

- **归因结论**：(a) embed 放置（`EmbedOnGPU=false/true`）在全部 9 个 case、v3/v4 下逐位中性（18/18 comparison 全 exact，logits/KV/chunk outputs max=0）；(b) CUDA 上 v3/v4 contract 全部 9 case 完全 exact（embeddings/vision/logits/hidden/KV/chunk outputs）；(c) CPU 上 v3/v4 存在有界拓扑差（9/9 logits 非 exact、top-1 均同、max 0.02734375、cosine≥0.999999590，KV 仅层 0 value exact）；(d) CPU↔CUDA 总差异在 9/9 case 上有界且 top-1 不变（logits max 0.09375/cos≥0.999996440，vision max 1.3125/cos≥0.999670035，embeddings 随 vision 非 exact）；(e) 固定 CUDA vision 的 CPU-vs-CUDA decoder 差异在 9/9 case 上存在且有界（max 0.0546875/cos≥0.999998410，top-1 均同、embeddings/vision exact、KV 非 exact），与 vision/embed 解耦；(f) 63 run 全 finite、全 top-1=`152670`、执行 provider/embed placement 全部校验通过。
- **local 复现命令**（需本机资产与 ORT DLL；运行产物写到仓库外）：
  - runner：`../_vlm_m53_runner_final.exe -ort-lib E:/study-place/Davidche/2026/raven/lib/onnxruntime-win-x64-gpu_cuda12-1.32.0/lib/onnxruntime.dll -model-2b models/vlm/wevisone-vl-2b-onnx -candidate-2b ../_vlm_m47/2b-v4 -record-2b ../_vlm_m47/2b-record.json -golden tools/vlm_m1/fixtures/m1_golden.json -repo-root . -out ../_vlm_m53/report-final.json`（PATH 前置 CUDA v12.9 bin；最终输出即冻结报告）。
  - checker：`go run ./tools/vlm_m53/multifixturecheck -report tools/vlm_m53/out/prefill-multifixture-attribution-report.json -source-manifest tools/vlm_m53/out/phase53_source_manifest.txt -repo-root .`；有本地模型/仓库外候选时追加 `-manifest-2b models/vlm/wevisone-vl-2b-onnx -candidate-manifest ../_vlm_m47/2b-v4 -record-2b ../_vlm_m47/2b-record.json`。
- **限制（8 条，冻结报告 limitations）**：① 单 2B fp16 制品对（published v3 + 仓库外 Phase 47 v4）、9 个 M1 generate golden case（每 case 一种 prompt/image geometry）、单机 Windows x64 RTX 4070 Ti 12 GiB/ORT 1.32.0；无 4B、源权重、多 GPU 或跨平台证据；② 仅 prefill-only 贪心 top-1，无 decode loop/端到端生成/任务质量或生产默认声明；第 10 个 M1 case `obj_capture_square` 不在矩阵内；③ manifest `image_processor` 预处理（min_pixels=16384/max_pixels=2073600）使 `blank_empty_320x192` 得到 60 visual/95 prompt，而 M1 golden（processor_config min_pixels=65536）为 77 visual/112 input_ids；其余 8 case 一致；golden 仅记录不断言相等；④ 诊断边界（logits max≤0.25/cos≥0.999；vision max≤4.0/cos≥0.99）仅为本次归因研究口径，不是模型验收门禁或生产容差；⑤ fixed-vision CPU-engine run 只注入 CUDA Engine v3 vision 到 CPU engine（`EmbedOnGPU=false`），只隔离该注入配置的 decoder provider delta，未覆盖其他 cross-feed 组合；⑥ 所有 run 单 prefill chunk（PrefillChunkTokens=8192 > prompt）与 MaxNewTokens=1；chunked-prefill/多 token decode 不在本阶段，仅在 Phase 50–52 的选定 case 覆盖；⑦ `prefill_ms` 是诊断 helper 记录的 embed+decoder prefill 单次墙钟时间（不含 vision tower），不是性能基准；⑧ 纯诊断：`recommended=false`、`adopted=false`、`adoption_status=diagnostic_evidence_only_no_publish`，不改已发布制品/生产默认，未做 contract v4 rollout。
- **后续**：CUDA kernel 内部机制验证/更细 chunk 与 4B/长上下文；4B v4 12 GiB 显存悬崖与 Phase 44–50 遗留；contract v4 采纳与 rollout；源权重恢复复评；任务质量/人工标注与正式 API；兄弟仓库 raven-go `MaskThreshold` 决策等见 `doc/todo.md` 与 ADR 0054。
