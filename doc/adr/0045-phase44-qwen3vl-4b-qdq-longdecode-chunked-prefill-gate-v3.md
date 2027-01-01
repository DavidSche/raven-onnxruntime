# ADR 0045: Qwen3-VL-4B 静态 QDQ INT8 256-token 长解码与 chunked prefill parity 门禁 v3（负结果、未通过、未采纳）

- **状态**：Accepted
- **日期**：2027-01-01
- **适用阶段**：Phase 44（承接 Phase 41/42 的 64-token QDQ parity 证据，扩展长解码视野与 chunked prefill 覆盖）

## 背景

Phase 41/42 的 draft 门禁 v1/v2 仅覆盖 canonical 64-token 及 4 夹具 64-token 视野，全部通过（16/16）。但这不足以证明静态 QDQ INT8 候选在更长自回归路径与多 chunk prefill 下的 token 稳定性：

1. 64 token 后是否继续保持 FP16 baseline token parity 未知；
2. candidate CPU↔CUDA 在长序列上是否仍一致未知；
3. `PrefillChunkTokens=256` 强制 2-chunk prefill 的行为与 token parity 未覆盖；
4. 需要把长解码与 chunked prefill 纳入 draft 量化门禁版本 v3，但不修改已发布阈值/manifest，也不在未定位数值问题前采纳量化。

## 决策

### 1. 独立 runner 与 5 夹具设计

- 新增 `tools/vlm_m44/qwen3vl4bqdqlongchunk`（复用 `vision/qwen3vl`、外部 GPU ORT 1.32.0 DLL 与已发布 4B manifest；不改 `vision/vlm`、不改 `vision/wevisone`、不新增 Python 量化代码）。
- 5 个确定性 96×64 fixture：
  - `small_96x64`（embedded Phase 34 fixture，prompt `What is in this image?`，86 prompt tokens，`max_new_tokens=256`）；
  - `noise_96x64_seed20261235`（`Describe this image in one word.`，87 tokens，256）；
  - `stripes_96x64_seed20261236`（改用 `detailedPrompt`，99 tokens，256）；
  - `blocks_96x64_seed20261237`（`Count the colored blocks.`，85 tokens，256）；
  - `longprompt_96x64_chunk256`（canonical 图 + `Describe the image in detail. ` × 36，297 prompt tokens，`max_new_tokens=16`，`expected_prefill_chunks=2`）。
- 强制 `PrefillChunkTokens=256`、`max_new_tokens=256`、`repeat=1`（flag 强约束）；CPU / strict CUDA EP 四条路径逐 fixture 对比 baseline FP16 与临时 eval-only QDQ candidate；每个 provider 额外 1 次 canonical warm benchmark 观察。
- 沿用 Phase 42 的临时静态 QDQ 制品生成路径（Phase 40 脚本输出到 `C:/tmp/m44_qdq`，eval 目录 `C:/tmp/m44_eval_qdq`，用完删除）；不修改 m40 冻结工具与 m42 报告。

### 2. draft 门禁 v3

- 门禁版本：`m44-qdq-int8-gate-v3-draft`；不修改 `m4-fp16-thresholds-v2`、manifests、Phase 1–43 冻结报告或生产代码。
- 18 项标准（顺序固定）：Phase 40 logits top1/cosine/hidden 3 项；Phase 40 runtime CPU/CUDA 2 项；Phase 41 longdecode 1 项；Phase 42 multi-fixture 1 项；5 夹具 CPU/CUDA parity 2 项；candidate cross-provider 1 项；baseline cross-provider control 1 项；canonical 冻结前缀 1 项；chunked prefill 2-chunk 夹具 1 项；20 条 fixture/provider/role 有效终止且 ≥2 夹具满 256 token 1 项；四路径 canonical 重复 4 项。
- 门禁允许失败并要求诚实暴露：`all_passed = passed_count == total_count`、`recommended_for_adoption == all_passed`、`recommendation_is_binding=false`、`draft=true`、`signed=false`、`adopted=false`；阻断理由始终保留 draft 未签署与任务质量/真实数据集未签署，失败时在前附加 failed gate criteria 列表。
- 校验器对 summary 不强制 candidate parity 为 true，但强制结构与对照不变量（5 fixtures、chunk 匹配、canonical 前缀保持、baseline cross-provider 一致、有效终止、≥2 满 256-token fixture、timing observation-only），并重算全部派生字段与 18 项 criteria，防止通过篡改 summary/gate 把失败洗成通过。
- 初始 failure 时已把限制措辞改为不预设门禁通过，并由更新后的 runner 重跑产出冻结报告；禁止手改报告 JSON。

### 3. 冻结报告与纯 Go 校验

- 冻结报告：`tools/vlm_m44/out/longdecode-chunked-prefill-report-qdq-int8.json`（139,860 B，SHA-256 `85f47fe87f1fc7331462c70fad116c80ba027ae652b1efc6bec8eb23177df0fb`，schema `m44-qwen3vl-4b-qdq-longdecode-chunked-prefill-report-v1`，generated_at `2027-01-01T01:14:41Z`），不覆盖任何历史报告。
- 新增 `tools/vlm_m44/qwen3vl4bqdqlongchunkcheck`：封闭 schema（`DisallowUnknownFields()` + 拒绝尾部 JSON），锁定报告 SHA/bytes、5 夹具元数据与 20 条 token SHA、provider/execution/case timing/TPS、candidate comparisons、benchmark 单次中位数/min/max、multi_fixture/repeat_stability 派生字段、18 项 gate criteria 与阻断理由、6 条 limitations、evaluation-only/unpublished/no-adoption 标志；支持 `-expected-sha256` 与 `-manifest`（绑定未变的 Phase 35 4B manifest 并拒绝未发布量化变体）。
- 测试含 722 项报告 mutation、未知字段/尾部 JSON、manifest 未发布化变体与 Phase 34 报告摘要篡改拒绝；`go test`/`go vet`/`golangci-lint` 全部通过。
- CI 在 Phase 43 校验段后、multi-DLL matrix 段前新增 Phase 44 校验步骤：报告缺失 skip，本地 4B manifest 存在时附带 manifest SHA 绑定。

### 4. 结果（负结果）

- gate **15/18 通过**，`all_passed=false`，`recommended_for_adoption=false`，`adopted=false`，`active_variant=fp16`。
- 失败判据：`multi_fixture_cpu_exact`（2/5）、`multi_fixture_cuda_exact`（2/5）、`multi_fixture_candidate_cross_provider`（3/5）。
- baseline FP16 CPU↔CUDA 5/5 一致；candidate 仅 noise（2 token）/blocks（12 token）四路径一致；canonical 在生成索引 70 偏离（baseline token 2613 vs candidate 13673）、stripes 在索引 110 偏离（6303 vs 57888）、longprompt 在索引 2 偏离（374 vs 3897）；candidate CPU 与 CUDA 在 canonical/stripes 上彼此不一致。
- chunked prefill 计数正确（297-token prompt → 四路径 2 chunks，其余 4 夹具 1 chunk，全部匹配预期）；四路径 canonical repeat 1 次与 case 一致；两次独立 live 运行在全部 20 条路径上 token 序列 SHA 相同（排除随机性，确认是确定性数值分歧）。
- 未断言偏离根因；结论是 Phase 41/42 的 64-token 视野不足以证明量化 token 稳定性，必须先定位/修复 QDQ 数值稳定性再谈采纳。

## 后果

- 正面：暴露了 64-token 门禁的盲区，把 256-token 与 chunked prefill 纳入版本化 draft 门禁与冻结证据，且负结果无法被 report-check 静默为通过。
- 负面/后续：4B 静态 QDQ 候选仍不可采纳；需要后续阶段定位量化数值分歧（QDQ 反量化/累加精度、fp16 舍入、图变换位置/层/算子），并扩展更长视野、多图/多轮、任务质量与真实数据集评测后重新按版本化流程签署；任何修图产物必须新阶段版本化，不得改写本报告。
- 未改变：已发布 4B/2B manifest、ONNX 图/权重、M6 golden、阈值、Phase 1–43 冻结报告、仓库外临时量化/评测目录（已清理）与量化 `adopted=false` 状态。
