# ADR 0018：mask decoder 运行时延迟优化与显式 CUDA EP 选择（默认 CPU FP32 契约不变）

- 状态：Accepted
- 日期：2026-12-30
- 关联：`ort/session.go`、`vision/vlm/config.go`、`vision/vlm/sessions.go`、`vision/vlm/mask.go`、`vision/vlm/engine.go`、`vision/vlm/vlm.go`、`vision/vlm/mask_test.go`、`vision/vlm/mask_golden_test.go`、`vision/vlm/engine_real_test.go`、`ort/ort_typed_test.go`、`ort/negative_test.go`、`doc/vlm_phase17_mask_decoder_latency_report.md`、ADR 0015、ADR 0016、ADR 0017

## 背景

Phase 15/16 的真实运行显示 CPU FP32 mask decoder 是 mask 路径的绝对瓶颈：单查询约 7–8 s，Q=3 约 21.5 s，`ship.jpg` Q=49 实测 324.085 s。Phase 17 先以可回退探针对可优化面做了系统测量（全部探针均已恢复，不进入本决策）：

- 线程数不是杠杆：`MaskDecodeThreads=8/16/24` 单对象约 7.92 s / 7.65 s / 8.15 s，Q=3 约 21.5 s / 21.8 s / 21.8 s；
- `ExecutionModeParallel` 与只请求 `mask_logits` 子集各约 6% 收益；
- 将 mask 会话挂到 CUDA EP（同一 FP32 图/权重）单对象约 0.46–0.56 s、Q=3 约 1.1–1.3 s（约 16×），但 **严格 CUDA-only 不可能**：EP 分配中有 433 个 CPU 节点（`Cast/Concat/Gather/Greater/Max/Min/Mul/Or/Slice/Squeeze/Sub/Unsqueeze` 等 shape/int64 元数据运算），根因是图中唯一的 `If_01905`（输出 `fpn_pooled`，65 节点 `then_branch` 做动态池化）以及 96 个 `Shape` 节点派生的 int64/bool 算术；
- CUDA EP 的数值差异为 `max_abs=0.00333`、`mean_abs=2.74e-05`、`iou@0.5=0.999896`，位于 manifest M6 阈值（`prob_max_abs_max=0.005`、`mask_iou_min=0.995`）内，但超出默认 CPU golden 的 2e-3 门槛。

因此不能把 CUDA 变成默认路径，也不能修改模型图/权重/manifest 去伪造严格 CUDA 或放宽既有 2e-3 门禁；生产默认必须保持 CPU FP32 与历史数值契约。

## 决策

1. **ORT 输出子集选择 API**：`ort.Session` 新增 `RunWithOutputs(inputs, outputNames)` 与 `RunWithOptionsAndOutputs(inputs, opts, outputNames)`。输出名必须在 `Session.OutputNames` 中、非空、唯一、不能为空选择；非法输入/选项/输出在调用 ORT 前 fail-closed。该 API 不改变会话 I/O 契约，只让 ORT 裁剪未被请求输出所依赖的图分支；取消/终止/ profiling 通过 `RunWithOptionsAndOutputs` 保持与 `RunWithOptions` 相同的 `RunOptions` 归属与销毁校验。
2. **默认 CPU mask 路径的运行时优化**：`createMaskSession` 在 CPU EP 下使用 `ExecutionModeParallel`（保持 graph optimization All、单 inter-op 线程、禁用 mem pattern/CPU arena、manifest 强制 `cpu_mem_arena=false`/`cpu_mem_pattern=false`）；`DecodeMasks` 通过 `runSessionWithOutputs` 只请求 `mask_logits`，并复用既有 `MaskDecodeChunkSize`/`MaskDecodeThreads`。GPU 或未来图优化路径不改变默认 CPU 的 FP32 数值与 2e-3 parity gate；Phase 17 实测默认 CPU 单对象 `max_abs=7.45e-06`、`iou@0.5=1.000000`，chunked vs 独立块 `max_abs=0`。
3. **显式 opt-in CUDA EP（默认关闭）**：新增 `Config.MaskDecodeProvider`，取值仅允许 `""`/`"cpu"`（默认，CPU FP32）/`"cuda"`（显式 opt-in），常量 `MaskDecodeProviderCPU`/`MaskDecodeProviderCUDA`；`Validate` 拒绝未知值与 `ExecutionCPUOnly` 组合。仅当 `"cuda"` 时 `setupCUDA` 将 CUDA EP 追加到同一 FP32 `mask_decoder.onnx` 会话（不修改图/权重/manifest/graph contract），临时开启 `session.record_ep_graph_assignment_info=1` 与一次性 first-run profiling；CPU-only 策略或 CUDA 不可用时 fail-closed，不回退 CPU。`ExecutionInfo.MaskProvider` 在成功建立 CUDA mask 会话时上报 `"cuda"`，默认仍为 `"cpu"`。
4. **混合会话的首解码认证（fail-closed）**：`DecodeMasks` 在首次 CUDA 运行后、返回任何 mask 前，必须通过 `certifyMaskDecoderCUDA`/`certifyMaskDecoderProfile`：
   - 静态 EP 分配必须包含至少一个 CUDA 节点；所有 CPU 分配节点 op_type 必须属于既有元数据白名单（为 mask 图显式补充 `Greater`、`Or`，并保留既有 `Expand` 等），未知 provider 拒绝；
   - 首次真实 profile 必须至少有一个 CUDA 执行节点；每个实际执行于 CPU 的节点必须按名字匹配静态 CPU 分配且 op_type 一致（不要求节点总数相等，因为 ORT 图优化会消除节点且 profile 不归属 `If` 子图内部），其输入/输出类型只能是 int64/int32/uint8/bool 元数据，且**仅 mask 图**允许由 shape 派生的标量 float（`[]`/单元素）；多元素 float、超大元数据片或任何非元数据张量立即拒绝；
   - 认证失败缓存为 sticky error，后续 `DecodeMasks` 继续失败且不返回 mask；临时 profile 目录在成功、失败和 `destroy()` 时都清理；`verifyStrictCUDA` 在该 opt-in 下同时要求 mask 会话 I/O device 为 CUDA。
5. **数值口径显式化**：默认 CPU golden 仍要求 2e-3；只有显式 `MaskDecodeProvider="cuda"` 的 golden 测试分支才使用 manifest M6 阈值 5e-3，并在测试日志打印所用阈值。该分支是 opt-in 的显式文档决策，不是探针 hack；CUDA 实测 `max_abs=0.00333` 位于 5e-3 内，且默认 CPU 测试仍在 2e-3 下通过。未修改 manifest、M6 golden、阈值版本或 `graph_contract_version=3`。
6. **测试/可观测性**：`realModelConfig` 支持测试环境 `RAVEN_VLM_MASK_PROVIDER`（默认空，仅测试接线）以运行真实 CUDA opt-in 验证；`gating` 环境保持显式，未设置时真实测试干净 skip。`ort` 新增 `tiny_multi_output.onnx` 输出选择正例及 nil/销毁/foreign-engine/空/重复/未知输出拒绝测试；`vision/vlm` 新增配置校验、元数据形状白名单、认证纯函数与 profile 清理单元测试。

## 后果

- 默认生产行为仍是 manifest 声明的 CPU FP32 mask decoder，历史 golden `max_abs=7.45e-06`、`iou=1.000000`、chunked parity 2e-3 门槛不变；Phase 15/16 的 mask 语义与报告无需修改。
- 默认 CPU 路径因 Output 子集选择与 Parallel 调度获得小幅延迟收益且不改变数值；需要 GPU 加速时用户可显式选择 `"cuda"`，但必须接受混合 CPU/GPU 图、首次解码认证，以及位于 manifest M6 阈值内但大于 CPU 2e-3 的数值差异。
- 本阶段不进行图级重导出（例如移除 `If_01905` 动态池化、缩小 `cnn_image_size`）、不修改 `tools/vlm_m13`/`vlm_m15`/`vlm_m16` 或其报告，也不声称已完成全量 mask 质量对照；这些需要单独的模型/M6/协议版本工作。
- 后续任务继续包括：full 模式全量 mask 质量对照（需显式暴露/固定 CUDA opt-in 协议并用新版本工具链避免改写 v3）、真实标注数据集能力签署、Qwen3-VL-4B、高分辨率/多模态、CUDA 量化、正式任务 API、评测工程化、平台扩展、`MaskThreshold` 配置化与代码评审遗留项。
