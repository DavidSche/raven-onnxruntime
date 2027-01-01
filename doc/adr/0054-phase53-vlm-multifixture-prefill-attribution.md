# ADR 0054: WeVisOne-VL-2B 多 fixture prefill 归因矩阵（9 golden cases × 7 runs；纯诊断未发布）

- **状态**：Accepted
- **日期**：2027-01-01
- **适用阶段**：Phase 53（承接 Phase 51/52 的单 fixture prefill 归因，扩展到全部 9 个 M1 generate golden case；不修改已发布制品、ONNX 图、权重、M6 golden、阈值与 Phase 1–52 冻结报告）

## 背景

1. Phase 51/52 只在单个 `multi_5obj_480x480`（260 prompt tokens / 225 visual tokens）上拆分 CPU↔CUDA provider、v3↔v4 graph contract、embed 放置与 chunked prefill；需要对不同 geometry/分辨率/OCR/空白图/多目标 case 验证归因结论是否泛化。
2. `tools/vlm_m1/fixtures/m1_golden.json` 共 10 个 case（8 张图片，其中 `obj_capture_square` 无 expected decode token、不属于 generate 矩阵），形成 9 个 generate golden case 的 prompt/visual token 矩阵；本阶段要求不修改冻结 fixture/golden 与已发布制品。
3. 约束：新增独立版本化目录 `tools/vlm_m53/` 与仓库外产物 `_vlm_m53/`；published 2B manifest 保持 contract v3（`671924b9…75188`），候选 v4 保持仓库外 `_vlm_m47/2b-v4` 只读；本阶段是**纯诊断证据**（`recommended=false`、`adopted=false`、`adoption_status=diagnostic_evidence_only_no_publish`）。

## 决策

### 1. 运行矩阵 = 9 case × 7 run = 63 run

- 9 个 generate golden case（顺序冻结）：`square_1to1_1obj`、`seg_square_1obj`、`wide_2obj_640x320`、`tall_1obj_320x640`、`extreme_wide_1024x96`、`ocr_chinese_512x256`、`blank_empty_320x192`、`multi_5obj_480x480`、`no_match_unicorn_384x384`。
- 每 case 7 个 run：
  - v3/v4 × CPU（`<case>_v3_cpu_single`、`<case>_v4_cpu_single`）；
  - v3/v4 × CUDA `EmbedOnGPU=false`（`_v3_cuda_single_ecpu`、`_v4_cuda_single_ecpu`）；
  - v3/v4 × CUDA `EmbedOnGPU=true`（`_v3_cuda_single_egpu`、`_v4_cuda_single_egpu`）；
  - v3 CPU engine 注入 v3 CUDA vision（`_v3_cpu_vision_cuda`），用于固定 vision/embedding 隔离 decoder provider。
- 54 组 pairwise comparison（每 case 6 组）：`total_provider_*`、`contract_cuda_*`、`contract_cpu_*`、`embed_v3_*`、`embed_v4_*`、`decoder_fixed_vision_*`；分三类 `provider_decomposition` 18、`graph_contract` 18、`embed_placement` 18。
- 单 chunk（`PrefillChunkTokens=8192` > 最大 prompt 260）、`MaxNewTokens=1`、greedy top-1；KV 观测层 `[0,13,27]` 的 key/value（6 观测，shape `[8,promptLen,128]`）；每 case 期望 top-1 均为 `152670`。

### 2. 预处理口径（重要且诚实记录）

- runner 与 checker 一律采用 **manifest `vlm.image_processor` 的 `min_pixels=16384 / max_pixels=2073600`**（即运行时 `imageproc.DefaultConfig()`）计算 runtime token 数；这是官方 wevisone_vl engine 默认值，覆盖 `processor_config` 的 65536/16777216。
- 结果：`blank_empty_320x192` 在 manifest 预处理下得到 **60 visual tokens / 95 prompt tokens**，而 M1 golden 用 `processor_config` 的 `min_pixels=65536` 生成，为 **77 visual tokens / 112 input_ids**；其余 8 个 case 的 runtime 与 golden token 数完全一致。
- 报告中每个 fixture 同时记录 `golden_input_tokens/golden_image_tokens/golden_visual_tokens` 与 `input_tokens/image_tokens/visual_tokens`；门禁改为 `runtime_prompt_and_image_tokens_match_manifest_preprocessing`（校验 63 run 与 manifest 预处理一致，golden 差异仅记录不断言相等），并在 `method` 与第 3 条 limitation 中显式说明。未修改 golden/fixture 或 manifest。

### 3. 运行时与报告结构

- 沿用 Phase 51/52 已合入的 `vision/vlm` 诊断入口（`BenchmarkPrefillDiagnostics` / `BenchmarkPrefillAttribution`），不新增生产推理逻辑、不修改 `vision/wevisone`/`vision/vlm/eval`/`vision/qwen3vl` 生产代码。
- 新增 `tools/vlm_m53/multifixture/main.go`：schema `m53-prefill-multifixture-attribution-report-v1`、report_type `vlm_m53_wevisone2b_prefill_multifixture_provider_contract_attribution`、runner prefix `multifixture:`；输出 `fixtures`（9）、`runs`（63）、`comparisons`（54）、`analysis.case_rows`（9）、`analysis.matrix`、`gate_checks`（22）与 8 条 limitations。
- 每 run 记录 case id、contract、provider（cpu/cuda）、`EmbedOnGPU`、`EmbedProvider`、`VisionSource`（`computed` 或 `injected:<source run>`）、prompt/image/visual tokens、KV 观测、单 chunk embeddings/logits/hidden 摘要、top-1、执行信息与有限性校验；每 comparison 记录 logits/hidden/embeddings/vision features/vision deepstack/KV/chunk outputs 的 exact/max/mean/cosine 与 top-1。
- 13 项 `runtime_sources` 锁定当前源码 SHA（包含 runner、`vision/vlm` 路径以及 `vision/vlm/imageproc/config.go`、`process.go`）；`tools/vlm_m53/02_hash_sources.py` 生成独立 source manifest（roots `vision/vlm,vision/qwen3vl,tools/vlm_m53`，suffixes `.go,.py`，排除 checker 自引用目录）。
- 诚实记录：第一轮 draft 在 runner 尚未加入 13 项 runtime source 与 golden invariant 修正前启动，其结果不满足最终 checker/源码清单绑定，按纪律作废；修正后**整轮重跑 63 run**得到最终冻结报告（`draft1` 仅留仓库外 `_vlm_m53/`，未入库）。

### 4. 结果摘要

- 最终冻结报告：`tools/vlm_m53/out/prefill-multifixture-attribution-report.json`，**740,473 B / SHA-256 `53a70e8a60eeedb5ac52a58eb2806f10bb523602ae87caa1967206aac68f5baf`**，`generated_at=2027-01-01T12:25:38Z`，**22/22 gate 通过**、`gate_all_passed=true`；运行前后 published/candidate manifest/decoder/vision/embed/data 全部未变。
- **token/top-1 覆盖**：9/9 case 的 63 run 均产生 expected top-1 `152670`，全部 tensor finite；runtime prompt 长度 95–260、visual tokens 60–225。
- **embed 放置中性（泛化）**：v3/v4 CUDA ecpu vs egpu 共 18 组 comparison 全部 logits/embeddings/vision/KV/chunk outputs bitwise exact（`max=0`）。
- **v3 vs v4 contract（CUDA 完全一致、CPU 有界拓扑差）**：CUDA 9/9 case 全 exact（logits/KV/chunk outputs）；CPU 9/9 case logits 非 exact 但 top-1 相同，最大 `max_abs_diff=0.02734375`、最小 cosine `0.999999590`（均远优于诊断边界 0.25/0.999）；CPU 9 个 case 的 KV 一致模式为层 0 value exact、层 0 key 与层 13/27 key/value 非 exact（CPU 共 9/54 观测 exact），CUDA 9 个 case 54/54 观测 exact。
- **CPU↔CUDA 总差异（泛化）**：9/9 case logits / embeddings / vision 均非 exact 但 top-1 相同；logits 最大 `max_abs_diff=0.09375`（`ocr_chinese_512x256`）、最小 cosine `0.999996440`；vision 最大 `max_abs_diff=1.3125`（`wide_2obj_640x320`）、最小 cosine `0.999670035`；均在诊断边界内（logits≤0.25/cos≥0.999；vision≤4.0/cos≥0.99）。
- **固定 vision/embedding 的 decoder provider delta**：9/9 case 的 `decoder_fixed_vision_*` embeddings/vision features exact，logits 非 exact、top-1 相同、KV 非 exact；最大 `max_abs_diff=0.0546875`（OCR case）、最小 cosine `0.999998410`；证明 decoder provider 自身差异对所有 fixture 存在且与 vision/embed 解耦。
- **22 项 gate**：`golden_fixture_binding`、`golden_case_expected_top1_id_consistent`、`runtime_prompt_and_image_tokens_match_manifest_preprocessing`、`expected_run_matrix_complete`、`all_outputs_finite`、`expected_top1_token_reproduced`、`kv_and_observation_shape_contract`、`execution_provider_and_embed_placement_verified`、`embed_placement_neutral_cuda_v3_all_cases`、`embed_placement_neutral_cuda_v4_all_cases`、`cuda_v3_v4_exact_capacity_all_cases`、`cpu_v3_v4_topology_delta_bounded_all_cases`、`cpu_v3_v4_topology_delta_observed`、`total_provider_cpu_vs_cuda_top1_equal_all_cases`、`total_provider_cpu_vs_cuda_delta_bounded_all_cases`、`total_provider_delta_observed`、`fixed_vision_embeddings_and_vision_exact_all_cases`、`decoder_provider_delta_fixed_vision_top1_equal_all_cases`、`decoder_provider_delta_fixed_vision_bounded_all_cases`、`decoder_provider_delta_fixed_vision_observed`、`published_and_candidate_artifacts_unmodified`、`source_manifest_inputs_recorded`（13/13 runtime sources）。
- **checker 与 CI**：`tools/vlm_m53/out/phase53_source_manifest.txt` 为 79 文件 / 26,602 行 / 7,834 B / SHA-256 `a6ceb284248170b872cdb616a128f144223d04b898773a54130aca476443631e` / aggregate `0857a523dc20eefb3950852aebd143a4f502388cf6a9bad66d3906309545ed4b`；纯 Go checker `tools/vlm_m53/multifixturecheck` 由仓库外脚本从冻结报告+类型定义生成，测试覆盖 67 项报告 semantic mutation、8 项 source manifest 篡改、冻结报告/未知字段/尾随 JSON/资产绑定与端到端 `run()`；CI 在 Phase 52 段后、ORT multi-DLL matrix 段前新增条件校验步骤。`.golangci.yml` 未新增 Phase 53 豁免；`golangci-lint run ./vision/vlm/... ./tools/vlm_m53/...` 0 issues。

## 后果

- 正面：把 Phase 51/52 的单 fixture 归因结论扩展到 9 个几何/分辨率/内容 case，确认 embed 放置中性、CUDA v3/v4 完全一致、CPU v3/v4 拓扑差有界、CPU↔CUDA 总差异与固定 vision/embedding 的 decoder provider 差异均泛化；建立多 fixture 归因矩阵的冻结报告、source manifest、纯 Go checker 与 CI 门禁；显式暴露并诚实记录 M1 golden 与 manifest 运行预处理在 `blank_empty_320x192` 的 `min_pixels` 差异。
- 负面/未解决：仍是单机单 2B fp16 制品对、9 个 M1 fixture（非真实人工标注/任务质量/长上下文）、单 chunk、单 token 贪心诊断，无 4B、多 GPU、跨平台证据；CPU v3/v4 KV 层模式未进一步定位；未做 CUDA kernel 内部机制验证；contract v4 未发布/未采纳、生产默认未改；Phase 44–50 遗留、4B 显存悬崖、源权重缺失与任务质量/人工标注等仍见 `doc/todo.md`。
- 未改变：`vision/wevisone`、`vision/vlm/eval`、`vision/qwen3vl` 生产逻辑、`ort`、`vendor/`、`models/`、tokenizer/golden/阈值、Phase 1–52 冻结报告与历史源码清单、已发布 2B/4B manifest 与 contract v3 默认。
