# ADR 0042: Qwen3-VL-4B 静态 QDQ INT8 64-token 长解码 parity 对拍与 draft 量化门禁 v1 提案（未签署、未采纳）

- **状态**：Accepted
- **日期**：2026-12-31
- **适用阶段**：Phase 41（承接 Phase 40 §6 第 1 项量化精度门禁/采纳决策的前置验证，以及第 3 项长输出性能/稳定性缺口中的 token parity 部分）

## 背景

Phase 40 已证明静态 QDQ weight-only INT8 临时候选在 Python 12 步 teacher-forced 探针（top1 12/12、`logits_min_cosine=0.996337`、`hidden_max_abs=10.25`）与 Go runtime 5 fixture（CPU/CUDA 均 5/5 exact，CUDA strict EP 通过）上数值可行；但当时每个 canonical fixture 只生成 3–4 token，未验证更长自回归过程是否累积漂移，也没有任何量化采纳门禁版本。Phase 41 目标是在**不发布候选、不改动任何冻结资产/阈值/manifest** 的前提下：

1. 对 canonical 96×64 fixture 做 64-token greedy CPU/CUDA 严格 EP 解码，验证候选与已发布 FP16 baseline 是否逐 token 漂移；
2. 将 Phase 40 冻结证据与本次长解码结果整理为可复核的 draft 量化门禁 v1 提案；
3. 明确区分“门禁标准全部通过”与“采纳/发布已获签署”，避免把技术验证误读为部署决定。

## 决策

### 1. 独立 runner 与 64-token 长解码对拍

- 新增 `tools/vlm_m41/qwen3vl4bqdqdecode`：
  - 运行前硬校验 Phase 35 4B manifest（SHA `5d71b019…d782`，14,984 B）、临时 eval manifest（SHA `1b51dfd4…3fd4`，15,061 B）、`eval_model_record.json`、QDQ quantization record（源/候选 decoder bytes/SHA-256 双向绑定、mode/algorithm/bits/symmetric/`excluded=["MatMul_03783"]`）以及 Phase 40 两份冻结报告（SHA/bytes/schema/metrics/statuses/adopted）；
  - 依次执行 4 条路径：baseline CPU（`cpu_only`）、baseline CUDA（`require_gpu`，strict CUDA EP）、candidate CPU、candidate CUDA（后两者 `AllowFailure` 显式记录 `load_failed`/`run_failed`，不静默回退）；
  - 使用 canonical `small_96x64` fixture（PNG/raw SHA 冻结、prompt `What is in this image?`、prompt 86 / image 70 / prefill_chunks 1），`max_new_tokens=64`、greedy（temperature=0）、每 provider 单次运行；
  - 对每条路径验证 variant/dtype/graph contract/manifest 绑定、CPU/CUDA 放置断言、usage contract、finish reason 与 TPS 一致性；baseline 必须通过且匹配冻结前缀 `[1986,2168,7952]`；
  - 汇总 `long_decode` 的 token 列表、四条 exact/match/prefix 布尔、matched-prefix/first-mismatch、generated/finish/TPS，并显式写 `timing_single_run_observation_only=true`。

### 2. draft 量化门禁 v1（仅提案、未签署）

- 门禁版本：`m41-qdq-int8-gate-v1-draft`；不修改已发布 `m4-fp16-thresholds-v2`、不修改 manifest、不写回任何历史报告。
- 11 项标准覆盖三类输入：
  1. Phase 40 冻结 logits 探针：`top1_agreement >= 0.90`（实际 1.0）、`logits_min_cosine >= 0.99`（实际 0.996337）、`hidden_max_abs <= 16.0`（实际 10.25）；
  2. Phase 40 冻结 runtime：候选 CPU `passed` 且 5/5 exact；候选 CUDA `strict_ep=true`、`passed` 且 5/5 exact；
  3. 本次 64-token 长解码：CPU/CUDA 各自 baseline-candidate exact、candidate CPU↔CUDA 一致、baseline CPU↔CUDA 一致（control）、候选 CPU/CUDA 均保持 canonical 冻结前缀、两端生成 >= 32 token。
- 门禁输出固定为 `draft=true`、`signed=false`、`adopted=false`、`recommendation_is_binding=false`，并始终保留两条阻断理由（未签署的 draft 提案；缺任务质量/多图/多轮/真实数据集评测）。即使 11/11 通过，也只输出 `recommended_for_adoption=true`（非约束建议），`adoption_status=not_adopted_pending_owner_signoff_and_task_quality_eval`。

### 3. 冻结报告与独立纯 Go 校验

- 冻结报告：`tools/vlm_m41/out/longdecode-report-qdq-int8.json`（21,670 B，SHA-256 `9a58d223dc89a714231217b7e13c1ab8726e3db23187cb0dd84a2774f3c3e7e1`，schema `m41-qwen3vl-4b-qdq-longdecode-report-v1`），不覆盖任何历史报告。
- 新增 `tools/vlm_m41/qwen3vl4bqdqdecodecheck`：封闭 schema（`DisallowUnknownFields()` + 拒绝尾部 JSON），锁定报告 SHA、4 条 64-token 序列 SHA（同一序列 `3d05ca52…b897d`）、provider/execution/case/timing/TPS 一致性、`long_decode` 汇总派生字段、11 项门禁标准逐项重算、limitations 关键词、evaluation-only/unpublished/no-adoption 标志；支持 `-expected-sha256` 与 `-manifest` 绑定未变的 Phase 35 4B manifest（拒绝 `int4/`/`int8/`/`int8-qdq/`/`fp32/` 路径与新增变体）。
- 既有冻结资产保持不变：4B manifest `5d71b019…d782`、2B manifest `671924b9…75188`、Phase 1–40 全部冻结报告、ONNX 图/权重、M6 golden、阈值、`vision/` 生产代码、`tools/vlm_m1`。
- CI 在 Phase 40 段之后、multi-DLL matrix 段之前加入 Phase 41 报告校验步骤：报告缺失 skip，本地 4B manifest 存在时附带 manifest SHA 绑定。

### 4. 结果

- 四条路径均生成 **64/64 完全相同的 greedy token 序列**，finish reason 均为 `max_new_tokens`，canonical 前缀 `[1986,2168,7952]` 一致；`cpu_baseline_candidate_exact=true`、`cuda_baseline_candidate_exact=true`、`candidate_cpu_cuda_tokens_match=true`、`baseline_cpu_cuda_tokens_match=true`，全部 `matched_prefix=64`、`first_mismatch=-1`。
- draft gate v1：11/11 标准通过，`all_passed=true`、`recommended_for_adoption=true`、`recommendation_is_binding=false`、`draft=true`、`signed=false`、`adopted=false`。
- 单次 cold-session timing（非基准）：baseline CPU wall 143.778 s / decode 134.278 s（0.4766 tokens/s）；baseline CUDA wall 2.604 s / decode 2.465 s（25.96 tokens/s）；candidate CPU wall 46.599 s / decode 38.907 s（1.645 tokens/s）；candidate CUDA wall 2.055 s / decode 1.930 s（33.17 tokens/s）。所有数字已写入报告 limitations，明确为单机单次观察，不构成加速/性能门禁结论。
- 结论：64-token 长解码 parity 支持“静态 QDQ INT8 候选在短/中程自回归上保持 FP16 token parity”的判断，但不等于任务质量/长期（上百至上千 token）稳定性，也不等于量化已采纳。

## 后果

- Phase 40 §6 第 1 项（量化精度门禁/采纳）从“无门禁版本”推进到“有可复核的 draft gate v1 提案且 11/11 通过”，但**门禁未签署、候选未采纳、未发布**，`active_variant=fp16` 不变。
- Phase 40 §6 第 3 项“长输出 decode”缺口获得 64-token canonical parity 证据，但仍缺多 fixture、多轮重复、更长输出、尾延迟分位数、多图/并发/吞吐/峰值显存/CUDA graph 与跨平台基准。
- 复现仍依赖仓库外临时量化产物：需按 Phase 40 脚本从已发布 FP16 制品重新生成候选并构造临时 eval 目录；本阶段结束后临时目录可删除，仓库只保留工具源码与冻结 JSON 报告。
- 本阶段未实现：正式量化阈值版本与 owner 签署、manifest 版本化采纳/rollout；4B 安全 KV 优化与版本化 rollout；完整性能基准与稳定性门禁；4B 任务能力与人工标注质量评测；2B CUDA 量化复评（阻塞）；混合 CUDA mask decoder 与官方 `decoder_batch_size=16` batch 语义；完整人工标注数据集与能力签署；正式任务 API 与 manifest 全能力签署；评测工程化残留（llama.cpp/R12/YOLO 变体、groundingdino/groundedsam2/efficientsam3 资产回归、Depth-Anything-3 真实 ONNX 回归、预处理 parity vs OpenCV）；兄弟仓库 raven-go 的 `MaskThreshold` 未提交改动。
