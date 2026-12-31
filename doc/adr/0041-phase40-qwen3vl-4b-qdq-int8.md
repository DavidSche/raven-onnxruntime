# ADR 0041: Qwen3-VL-4B 静态 QDQ weight-only INT8 量化候选、严格 CUDA EP 可行性验证与未采纳决策

- **状态**：Accepted
- **日期**：2026-12-31
- **适用阶段**：Phase 40（承接 Phase 36 §6 第 2 项“CUDA 兼容 INT8 方案”的可行性验证与数值对拍）

## 背景

Phase 36 使用 ORT `quantize_dynamic` 生成的 QOperator INT8 候选在数值上不达标（Python logits top1 7/12、`logits_min_cosine=0.429251`，Go runtime 2/5 exact），且其 `DynamicQuantizeLinear` 图被严格 CUDA EP 拒绝（`load_failed`）。Phase 40 目标是在**不发布、不采纳量化变体、不改动任何冻结资产**的前提下，验证 CUDA 兼容的静态 QDQ weight-only INT8 图能否：

1. 显著改善 FP16→INT8 的数值漂移；
2. 在严格 CUDA EP 下成功加载并完成与 FP16 baseline 的 greedy token 对拍；
3. 形成独立的、可复核的冻结证据与纯 Go 门禁，为后续量化阈值/采纳决策提供基础。

## 决策

### 1. 手工构造静态 QDQ weight-only INT8 图

- 新增 `tools/vlm_m40/qwen3vl4bqdq/quantize_weight_qdq.py`，直接基于已发布 FP16 decoder 图改写，不调用 `quantize_static`（避免 deepcopy 8 GB ModelProto 与额外临时盘写入风险）。
- 配方：`mode=int8-qdq-weight-only`，仅量化 252 个非 LM head 的常量 `MatMul` 权重；显式排除 `["MatMul_03783"]`（lm_head）；per-output-channel（axis=1）对称 INT8；`scale = max|w_col|/127` 落 FP16 后回读，`q = clip(rint(w/scale), -127, 127)`；插入 `DequantizeLinear(q, scale, axis=1)` 输出 FP16，权重改接 QDQ 输出，激活保持 FP16；无校准、无 QAT、无签署精度阈值。
- 转换规模：1,856 initializers → 保留 1,604 + 新增 252 个 INT8 权重 + 252 个 FP16 scale；3,787 nodes 新增 252 个 `DequantizeLinear`；输出 `decoder.onnx` 457,394 B + `decoder.onnx.data` 4,413,813,760 B（较 FP16 8,044,544,000 B 约减少 45.1%）。
- 冻结候选身份（写入校验器常量）：
  - `decoder.onnx` SHA-256 `acc9f7602bc2779e2e586abef1002dda647200794cb31d7667eec48a88182006`；
  - `decoder.onnx.data` SHA-256 `dfe3abb7d2301c7d2829f2db1ebbe473384949ddf168e89b708af29679fdbf84`；
  - 临时 eval manifest SHA-256 `1b51dfd496a4054ba4bce56caad3550a4be704477406f29682b176c3b72a3fd4`（15,061 B）。
- `quantization_record.json` 必须同时含 `source_decoder_info`（源图 bytes/SHA-256）与 `output_model_info`（输出图 bytes/SHA-256），形成输入→输出双向绑定；`conversion_record.json` 另记 252 个转换明细。

### 2. 候选隔离、不触碰冻结资产

- 量化输出与临时 eval 目录均在仓库外（`C:/tmp/m40_qdq_int8`、`C:/tmp/m40_eval_qdq`），评估完成后删除；仓库仅保留工具源码与冻结 JSON 报告。
- 临时 eval 目录由 `build_eval_dir.py` 生成私有 manifest（`variant=int8-qdq`、`mode=int8-qdq-weight-only`、`verified_execution_providers=["cpu","cuda"]`、`validation_report=phase40_candidate_eval_only_not_published`）与 `eval_model_record.json`（`published=false`）。
- 不修改 4B manifest（SHA-256 `5d71b019…d782` 保持 14,984 B、`model_version=1.1.0`、`active_variant=fp16`、18 个声明文件）、2B manifest（`671924b9…75188`）、Phase 1–39 冻结报告/源码清单、ONNX/权重/M6 golden/阈值/`vision/` 生产代码。

### 3. 独立 runner/checker 与冻结报告

- Phase 36 runner/checker 硬编码 `int4/int8` 与 QOperator 语义，不能复用；Phase 40 新建：
  - `tools/vlm_m40/qwen3vl4bqdqrun`：CPU/CUDA 严格 EP 对拍 + cold-session repeat=3 计时，强制候选 CPU/CUDA 均 `passed` 且 5/5 exact；
  - `tools/vlm_m40/qwen3vl4bqdqcheck`：新 schema `m40-qwen3vl-4b-qdq-{logits,runtime}-report-v1`、`variant=int8-qdq`、`mode=int8-qdq-weight-only`、`algorithm` 精确匹配、`excluded=["MatMul_03783"]`；锁定报告/候选哈希、3×4 步 logits 汇总、5 fixture runtime token/usage/timing/benchmark 中位数、limitations 关键词、evaluation-only/no-adoption 标志；`-manifest` 绑定未变 4B manifest（拒绝 `int4/`/`int8/`/`int8-qdq/`/`fp32/` 路径与新增变体/报告）。
- 两份冻结报告（不覆盖任何历史报告）：
  1. `tools/vlm_m40/out/logits-report-qdq-int8.json`（19,223 B，SHA-256 `d86cfa43d25d14cf7c5b3341fc808b8c50eb3ac89e103a44706daf5ebf8d393b`，schema `m40-qwen3vl-4b-qdq-logits-report-v1`）；
  2. `tools/vlm_m40/out/runtime-report-qdq-int8.json`（26,562 B，SHA-256 `e7195eb2dbed779138357bebd9244c641a19e4082abccf12bc106773ce2dc30f`，schema `m40-qwen3vl-4b-qdq-runtime-report-v1`）。
- 测试覆盖：冻结报告 SHA、63 项 logits mutation、108 项 runtime mutation、16 项 4B manifest mutation、2 项 QDQ 强制 exact/passed 测试、封闭 schema/尾部 JSON、CLI `-expected-sha256`/manifest 绑定；CI 在 Phase 39 后新增 Phase 40 校验段（报告缺失 skip，manifest 存在时绑定 SHA）。

### 4. 结果与未采纳/未发布结论

- **Python CPU logits/hidden 探针**（3 个确定性合成 fixture × 4 步 = 12 个前向）：top1 12/12 = 1.0，`logits_max_abs=1.03125`、`logits_min_cosine=0.996337`、`logits_min_top5_overlap=0.8`、`hidden_max_abs=10.25`、`hidden_min_cosine=0.998250`。
- **Go runtime CPU/CUDA**：候选在 CPU 与 CUDA 上均 `passed`，5/5 fixture exact，canonical 3 步 token `[1986,2168,7952]` 与冻结值一致；严格 CUDA EP 成功加载静态 QDQ 图（session init 14.82 s），未出现 Phase 36 的 `load_failed`。
- **timing（单机 RTX 4070 Ti，cold-session，repeat=3）**：候选 CPU 中位 wall 7.873 s（baseline 10.331 s，prefill 4.928 s vs 5.953 s，decode 0.922 s vs 2.362 s）；候选 CUDA 中位 wall 0.1424 s（baseline 0.1409 s，prefill 68.07 ms vs 50.87 ms，decode 54.71 ms vs 68.64 ms）。**CPU 观察到的优势不能外推，CUDA wall 与基线持平、不构成加速结论**；所有限制均已写入报告 limitations。
- **决策**：静态 QDQ 方案在数值与 CUDA 兼容性上均可行，但当前仍缺少签署的量化精度阈值版本、长输出/长期漂移/任务质量与真实数据集评测，故保持 `candidate_evaluation_only=true`、`candidate_published=false`、`adopted=false`、`adoption_status=not_published_evaluation_only`；4B `active_variant` 仍为 `fp16`。

## 后果

- 解除了“静态 QDQ INT8 是否可在严格 CUDA EP 执行”的可行性阻塞，并证明 weight-only QDQ 在 12 步 teacher-forced 与 5 fixture greedy 上可达到 FP16 token parity；但尚未建立量化采纳门禁或生产默认切换。
- 候选与报告路径仍记录临时目录绝对路径，校验器只绑定 variant 路径后缀与内容哈希；复现需按脚本从已发布 FP16 制品重新生成候选。
- 本阶段未实现：量化精度阈值/签署与采纳、长上下文安全优化与版本化 rollout、完整性能基准（长输出/多图/并发/吞吐/峰值显存/CUDA graph/跨平台）、4B 任务能力与人工评测、2B CUDA 量化复评、混合 CUDA mask decoder 与官方 batch 语义、完整人工标注数据集与能力签署、正式任务 API 与 manifest 全能力签署、评测工程化残留。
