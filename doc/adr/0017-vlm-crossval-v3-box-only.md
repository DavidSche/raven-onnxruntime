# ADR 0017：跨模型对照报告 v3（显式 mask 解码模式与全量修订 GT 框对照）

- 状态：Accepted
- 日期：2026-12-29
- 关联：`tools/vlm_m16/internal/crossval/report.go`、`tools/vlm_m16/crossval/main.go`、`tools/vlm_m16/crossvalcheck/main.go`、`tools/vlm_m5/out/phase16_crossval.json`、`.github/workflows/ci.yml`、`doc/vlm_phase16_crossval_v3_boxonly_report.md`、ADR 0014、ADR 0016

## 背景

Phase 15 的 `tools/vlm_m15`（schema `m15-vlm-crossval-v2`）已经显式记录 `max_mask_boxes`、`mask_decode_chunk_size`、`mask_decode_threads` 并在 `ship.jpg` Q=49 上完成真实 mask 解码，但 v2 runner 始终执行 mask decoder 路径；当评估目标只是全量修订 GT 框对照（bench200 200 图、extra402 402 图、val602 602 图）时，CPU FP32 mask decoder 约 6.6 s/查询的成本会让 602 图运行不可接受，且这些 mask 指标本来也只是 VLM-vs-YOLO 伪参考、不是人工 GT mask 质量。与此同时，`bench200` 是 `val602` 的子集、`val602` 是 `bench200 ∪ extra402`，重复逐图推理会造成大量浪费。

## 决策

1. **新增第三个版本化工具树 `tools/vlm_m16`，不修改 v1/v2**：定义独立共享 schema `m16-vlm-crossval-v3`（`ToolName="tools/vlm_m16/crossval"`），内部包继续保持纯 Go、只导入标准库与 `vision/vlm/eval`，不导入 `vision/vlm`/ORT。`tools/vlm_m13`（v1）与 `tools/vlm_m15`（v2）的代码、报告、门禁和历史 `phase13_*`/`phase15_*` 证据保持原样，CI 同时保留三个版本的条件校验步骤。
2. **协议新增 `protocol.mask_decode_mode`（`full` | `disabled`）**：runner 新增 `-mask-decode`（默认 `full`），非法值 exit 2，错误文本 `invalid -mask-decode %q (want full or disabled)`；`crossval.ValidMaskDecodeMode` 为唯一校验来源。`disabled` 是显式的 **box-only** 运行：跳过 mask decoder 阶段，记录 `vlm_mask_queries=0`、`vlm_masks=0`、`vlm_mask_decode_ms=0`、`vlm_mask_skip_reason=""`、`mask_pairs=[]`，`max_mask_boxes`/`mask_decode_chunk_size`/`mask_decode_threads` 在该模式下仅为兼容性记录旋钮；不得从该模式推断任何 mask 质量。
3. **`comparison_semantics.mask_scope` 明示质量口径**：full 模式声明 box agreement + VLM-vs-YOLO 伪参考 mask 像素指标（非人工 GT mask 质量）；disabled 模式声明 box-only comparison、mask decoder 已禁用、全部 mask 字段为零且 **NOT a mask quality result**。门禁要求 notes 除 v2 的三个术语外还必须说明 `mask_decode_mode`。
4. **门禁 v3 校验 disabled 契约**：`tools/vlm_m16/crossvalcheck` 校验 `protocol.mask_decode_mode` 合法性、`mask_scope` 与模式一致；disabled 模式下每条记录所有 mask 字段/配对/耗时/skip reason 必须为零值，任何非零即报错 `... has non-zero mask fields in mask_decode_mode=disabled`；full 模式继续执行 v2 的 queries/masks/decode_ms/skip 安全阀规则与全部 summary/baseline/mask-pair 重算（recompute-not-trust）。
5. **全量修订 GT 记录内存复用**：runner 维护以“图像路径 + GT 框 + mask_decode_mode + max_width + max_new_tokens + seed + max_mask_boxes”为键的内存记录缓存；`bench200,extra402,val602` 同时请求时重叠的 200 张 bench200 图像只推理一次，val602 复用已评估记录；每个数据集仍各自持有独立 slice 并由 `crossval.Summarize` 与门禁从原始 records 重算 summary，不共享可变 summary。
6. **真实运行范围与限制**：本轮在 RTX 4070 Ti / ORT 1.32.0 CUDA13 / fp16 strict EP 下以 `-sets examples,bench200,extra402,val602 -mask-decode disabled` 生成 `tools/vlm_m5/out/phase16_crossval.json`（运行时间/指标见 Phase 16 报告 §3）。该证据是全量修订 GT 框对照 + box-only 协议验证，不是 mask 质量结论；extra402 的 1 个越界 GT 框（`05-H06-02-00001.jpeg` x2=1920.84）按 GT 原样保留；不修改模型、ONNX 图、权重、manifest、M6 golden、`vision/wevisone` 生产代码或 `vision/vlm/eval`。

## 后果

- v1/v2/v3 三套 schema、runner 与门禁并存：v1 保留 `max_mask_boxes=8` 的高 Q skip 历史，v2 保留 49 mask 真实解码与耗时证据，v3 提供显式 box-only 模式与全量修订 GT 框对照；`phase13_crossval.json`/`phase15_crossval.json` 及其日志不重写。
- 运行者可以显式选择是否支付 mask decoder 成本，且 disabled 模式无法伪造 mask 质量（门禁强制全零契约）；full 模式仍可用于后续 mask 图优化/量化后的回归对照。
- 记录缓存让 `bench200 ∪ extra402 = val602` 的全量评估只需一次 VLM/YOLO 推理，同时保持每个 dataset 独立记录切片与门禁重算；缓存键包含全部影响单图结果的协议参数，避免跨模式/跨配置误复用。
- 仍未完成：mask decoder 延迟/图优化、mask 质量全量对照（需要 full 模式或更快的解码器）、真实标注数据集能力签署、Qwen3-VL-4B、高分辨率/多模态、CUDA 量化复评、正式任务 API/manifest 签署、评测工程化剩余项、平台扩展、`MaskThreshold` 配置化与代码评审遗留项。
