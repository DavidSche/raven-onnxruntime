# ADR 0043: Qwen3-VL-4B 静态 QDQ INT8 多夹具长解码 parity、canonical repeat 稳定性与 draft 量化门禁 v2 提案（未签署、未采纳）

- **状态**：Accepted
- **日期**：2026-12-31
- **适用阶段**：Phase 42（承接 Phase 41 §5 第 1 项量化精度门禁签署前置验证与第 3 项长输出/重复稳定性缺口）

## 背景

Phase 41 已用 canonical `small_96x64` 单 fixture 证明静态 QDQ weight-only INT8 临时候选在 64-token greedy 长解码上保持 FP16 baseline token parity（11/11 draft gate v1 通过但未签署、未采纳）。仍缺：

1. 多 fixture 覆盖，验证 parity 不是单一输入偶然；
2. 重复运行稳定性，验证同一 provider/session/模型在重复解码中不产生 token 漂移；
3. 把门禁从 11 项升级到覆盖多夹具与 repeat 的 draft v2 提案，同时保持不发布候选、不改动任何冻结资产/阈值/manifest。

## 决策

### 1. 独立多夹具/重复稳定性 runner

- 新增 `tools/vlm_m42/qwen3vl4bqdqmulti`：
  - 运行前硬校验已发布 4B manifest（SHA `5d71b019…d782`，14,984 B）、临时 eval manifest（SHA `1b51dfd4…3fd4`，15,061 B）、`eval_model_record.json`、QDQ quantization record（源/候选 decoder bytes/SHA-256 双向绑定、mode/algorithm/bits/symmetric/`excluded=["MatMul_03783"]`）以及 Phase 40 两份冻结报告与 Phase 41 冻结长解码报告（SHA/bytes/schema/metrics/statuses/gate/adopted）。
  - 4 个夹具：canonical `small_96x64`（内嵌 PNG，Phase 34 fixture，prompt `What is in this image?`）与确定性重建 `noise_96x64_seed20261235`、`stripes_96x64_seed20261236`、`blocks_96x64_seed20261237`（prompt 分别为 `Describe this image in one word.`、`What colors do you see?`、`Count the colored blocks.`；不落盘，校验器锁定 raw RGB 与 PNG SHA）。
  - 依次执行 4 条路径：baseline CPU（`cpu_only`）、baseline CUDA（`require_gpu`，strict CUDA EP）、candidate CPU、candidate CUDA（后两者 `AllowFailure` 显式记录 `load_failed`/`run_failed`，不静默回退）；每个 provider 对 4 个 fixture 以 `max_new_tokens=64` greedy 解码各跑 1 次（允许自然 EOS 早停），并在同一 session 内对 canonical case 额外跑 `repeat=2` 次 benchmark 观察（连同原 case 共 3 次 canonical 序列）。
  - 校验执行放置断言、variant/dtype/graph contract/manifest 绑定、usage contract、finish reason 与 TPS 一致性；canonical 四路径必须保持冻结前缀 `[1986,2168,7952]`；candidate comparisons 记录同 provider baseline vs candidate 4 条逐 fixture 比较；benchmark 记录 2 次重复 run 与 median/min/max 汇总，并显式标注 `TimingObservationOnly=true`。

### 2. draft 量化门禁 v2（仅提案、未签署）

- 门禁版本：`m42-qdq-int8-gate-v2-draft`；不修改已发布 `m4-fp16-thresholds-v2`、不修改 manifest、不写回任何历史报告。
- 16 项标准（顺序固定）：
  1. Phase 40 冻结 logits：`top1_agreement >= 0.90`（1.0）、`logits_min_cosine >= 0.99`（0.996337）、`hidden_max_abs <= 16.0`（10.25）；
  2. Phase 40 冻结 runtime：候选 CPU `passed` 且 5/5 exact；候选 CUDA `strict_ep=true`、`passed` 且 5/5 exact；
  3. Phase 41 冻结长解码：draft gate v1 11/11 通过、canonical 64 token、`adopted=false`；
  4. 本次多夹具 parity：CPU/CUDA 各自 baseline-candidate 4/4 exact；candidate CPU↔CUDA 4/4 token 一致；baseline CPU↔CUDA 4/4 一致（control）；canonical 冻结前缀保持；
  5. 有效终止与长窗口覆盖：16/16 fixture/provider/role run 均有效终止（64 token 时必须 `max_new_tokens`，早停时必须 `stop`），且至少 2 个 fixture 达到完整 64-token 窗口（实际 canonical 与 stripes 达 64；noise 2 token、blocks 12 token 自然 EOS 早停）；
  6. canonical 重复稳定性：baseline/candidate CPU/CUDA 各 2 次额外重复均与 canonical case token 完全一致。
- 初始方案曾把“16/16 全部生成 64 token”作为标准，但首轮实跑发现 noise/blocks 在四条路径上均自然 EOS 早停（2/12 token），这属于正常 greedy 行为而非漂移；因此将第 12 项修订为“16/16 有效终止 + >=2 fixture 满 64-token 窗口”，并在报告的 `all_fixtures_valid_termination`/`long_decode_fixtures` 与 limitations 中显式披露，不伪造满长生成。
- 门禁输出固定为 `draft=true`、`signed=false`、`adopted=false`、`recommendation_is_binding=false`，并始终保留两条阻断理由（未签署的 draft 提案；缺任务质量/多图/多轮/真实数据集评测）。即使 16/16 通过，也只输出 `recommended_for_adoption=true`（非约束建议），`adoption_status=not_adopted_pending_owner_signoff_and_task_quality_eval`。

### 3. 冻结报告与独立纯 Go 校验

- 冻结报告：`tools/vlm_m42/out/multifixture-stability-report-qdq-int8.json`（66,144 B，SHA-256 `74e58f753d5afe9c9fdc19aee25a2975a9aa7a21af9a297669b65e64f3b62103`，schema `m42-qwen3vl-4b-qdq-multifixture-stability-report-v1`），不覆盖任何历史报告。
- 新增 `tools/vlm_m42/qwen3vl4bqdqmulticheck`：封闭 schema（`DisallowUnknownFields()` + 拒绝尾部 JSON），锁定报告 SHA、4 夹具元数据与 16 个 token 序列 SHA、4 provider execution/case/timing/comparisons/benchmark 重算、multi_fixture 汇总、repeat_stability、16 项 gate criteria 逐项重算、limitations 关键词与 no-adoption 标志；支持 `-expected-sha256` 与 `-manifest` 绑定未变的 Phase 35 4B manifest（拒绝 `int4/`/`int8/`/`int8-qdq/`/`fp32/` 路径与新增变体）。测试含 621 项 mutation、未知字段/尾部 JSON、manifest 未发布变体与 Phase 34 报告摘要篡改拒绝。
- 既有冻结资产保持不变：4B manifest `5d71b019…d782`、2B manifest `671924b9…75188`、Phase 1–41 全部冻结报告、ONNX 图/权重、M6 golden、阈值、`vision/` 生产代码、`tools/vlm_m1`、所有冻结源码清单。
- CI 在 Phase 41 段之后、multi-DLL matrix 段之前加入 Phase 42 报告校验步骤：报告缺失 skip，本地 4B manifest 存在时附带 manifest SHA 绑定。

### 4. 结果

- 4 夹具 × 4 路径均逐 token 完全一致：canonical 与 stripes 生成 64 token（`max_new_tokens`），noise 2 token、blocks 12 token（`stop` 自然早停）；四条路径在每个 fixture 上 token 序列 SHA 相同（canonical `3d05ca52…b897d`、noise `7f40251c…0ff4`、stripes `1a104d1a…e551`、blocks `3b18ab96…1f04`），所有 comparisons `exact_match=true`、`first_mismatch_index=-1`。
- canonical repeat：4 条路径的 2 次额外同 session 重复均与 canonical case token 完全相同；`all_repeated_runs_token_identical=true`。
- draft gate v2：16/16 标准通过，`all_passed=true`、`recommended_for_adoption=true`、`recommendation_is_binding=false`、`draft=true`、`signed=false`、`adopted=false`。
- 单机单次观察 timing（非基准）：canonical case 首轮 baseline CPU wall 101.069 s / decode 91.272 s（0.7012 tokens/s），baseline CUDA 2.460 s / 2.344 s（27.31 tokens/s），candidate CPU 42.323 s / 34.194 s（1.872 tokens/s），candidate CUDA 1.822 s / 1.711 s（37.40 tokens/s）；2 次 warm 重复 median wall 分别为 101.084 s / 2.445 s / 36.809 s / 1.810 s。所有数字已写入 limitations，明确为单机观察、不是性能验收/尾延迟/峰值显存声明。
- 结论：多夹具与重复运行证据支持“静态 QDQ INT8 候选在短/中程自回归上保持 FP16 token parity 且 canonical 重复稳定”的判断，但不等于任务质量、长期稳定性或量化已采纳。

## 后果

- Phase 41 §5 第 1 项（量化精度门禁签署前置验证）从“单夹具 draft v1”推进到“多夹具 + canonical repeat 稳定的 draft v2（16/16 通过）”，但**门禁未签署、候选未采纳、未发布**，`active_variant=fp16` 不变。
- Phase 41 §5 第 3 项“长输出/重复稳定性”缺口获得 4 夹具 parity 与 canonical warm repeat 证据，但仍缺更长（数百至上千 token）、多图/多轮、尾延迟分位数、并发/多 engine 吞吐、CUDA graph、峰值显存与跨平台基准。
- 复现仍依赖仓库外临时量化产物：需按 Phase 40 脚本从已发布 FP16 制品重新生成候选并构造临时 eval 目录；本阶段结束后临时目录可删除，仓库只保留工具源码与冻结 JSON 报告。
- 本阶段未实现：正式量化阈值版本与 owner 签署、manifest 版本化采纳/rollout；4B 安全 KV 优化与版本化 rollout；完整性能基准与稳定性门禁；4B 任务能力与人工标注质量评测；2B CUDA 量化复评（阻塞）；混合 CUDA mask decoder 与官方 `decoder_batch_size=16` batch 语义；完整人工标注数据集与能力签署；正式任务 API 与 manifest 全能力签署；评测工程化残留（llama.cpp/R12/YOLO 变体、groundingdino/groundedsam2/efficientsam3 资产回归、Depth-Anything-3 真实 ONNX 回归、预处理 parity vs OpenCV）；兄弟仓库 raven-go 的 `MaskThreshold` 未提交改动。
