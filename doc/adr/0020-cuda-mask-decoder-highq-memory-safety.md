# ADR 0020: 混合 CUDA mask decoder 高 Q 内存根因、精确尺寸 BFC arena 与可诊断 OOM

## 状态

Accepted，2026-12-30。

## 背景

Phase 17 引入显式 opt-in `Config.MaskDecodeProvider="cuda"` 后，Phase 18 的全量 mask 对照使用 `-mask-chunk-size 1` 完成，但记录了一个未关闭的运行时缺陷：混合 CUDA mask 会话在 golden 特征下 Q=4/5 约 1 s 量级，Q=6+ 出现严重超线性延迟（实测 17–34 s），Q=16 在 FP32 高分辨率 refine 路径上分配失败（Phase 18 记录 3 GiB 请求；Phase 19 复验以 arena 精确尺寸策略后出现 12 GiB 请求并耗时 33.6 s 才返回错误）。CPU 默认路径、模型、ONNX 图、权重、manifest 与 M6 阈值均未改变；本阶段只处理运行时内存策略、失败可诊断性与可观测性，不改变默认 mask 分块语义。

## 根因分析

1. **高分辨率 refine 张量随 Q 线性增长，而可用显存已被并发会话占用。** mask decoder 的视觉编码与高分辨率 refine 输出空间为 1024×1024，FP32 下单个 `[Q, C, 1024, 1024]` 张量每通道每查询约 4 MiB；Q=16 时单张量已达数 GiB（Phase 18 的 `Sub_02505` 失败请求 3,221,225,472 B，Phase 19 的 `Concat_02529` 失败请求 12,884,901,888 B）。`vision` / `decoder` 的 CUDA 会话与 mask 会话共享 GPU，Q=1 的 49 查询 `ship.jpg` 在 chunk=1 下约 0.15 s/query，而 chunk=4 时每个 chunk 进入显存压力区导致 spill/重试。
2. **BFC arena 默认按 2 的幂增长。** `cudaProviderOptions` 注释原本声明使用精确尺寸增长，但代码未设置 `arena_extend_strategy`（ORT 默认 `kNextPowerOfTwo`）。显存紧张时，一次扩张请求可能远大于实际张量，进一步放大分配失败或慢分配。
3. **失败未分类。** `DecodeMasks` 将 ORT 分配失败与其他运行错误统一包装，调用方无法用 `errors.Is` 区分 OOM，也没有可执行的 chunk 调整提示。

## 决策

1. **启用精确尺寸 BFC arena 扩张。** `cudaProviderOptions()` 显式设置 `"arena_extend_strategy": "kSameAsRequested"`，与既有 `"cudnn_conv_algo_search": "HEURISTIC"`、`"use_tf32": "0"` 并列。该选项作用于 vision/decoder/mask 三个 CUDA 会话，返回独立 map；不改变默认 CPU 路径，也不改变 FP16/无 TF32 精度策略。受控前后对比：`examples` chunk=4 的 `ship.jpg` mask decode 从 Phase 18 的 174,411.623 ms 降至 72,933.384 ms（首次复测，约 2.39×；最终验证脚本重跑为 50,232.299 ms，约 3.47×），`person.jpg` 从 1,107.87 ms 降至 761.382 ms。该改动**不消除** Q>=6 的超线性延迟（独立探针 q6 17.34 s、q8 25.37 s，甚至慢于基线 q8 9.89 s），因此仍把 chunk=1 作为 CUDA mask 的 OOM 安全设置。
2. **新增可诊断 OOM 错误。** 新增 `ErrMaskDecodeOutOfMemory`，`maskDecodeRunError` 识别 ORT 的 `Failed to allocate memory` / `out of memory` / `BFC arena` 分配失败并同时包装哨兵错误、原始 ORT 原因与 `reduce MaskDecodeChunkSize; 1 is the verified OOM-safe CUDA setting` 提示；普通运行错误保持 `vlm: mask decoder run: %w` 的历史包装。真实 GPU Q=16 chunk=16 探针返回 `errors.Is(err, ErrMaskDecodeOutOfMemory)=true`（首次/最终验证耗时 33.615 s/29.828 s，失败节点 `Concat_02529`）。
3. **暴露有效分块大小。** `ExecutionInfo` 新增 `MaskDecodeChunkSize`（无 mask 会话时为 0，否则为配置值或 `DefaultMaskDecodeChunkSize`），并在真实 mask 测试中断言。`Config.MaskDecodeChunkSize` / `MaskDecodeProvider` 文档明确注明 CUDA 高 Q 内存悬崖与 chunk=1 建议。
4. **保持语义默认值不变。** CUDA opt-in 仍默认 `MaskDecodeChunkSize=8`，Q<=8 继续走历史单次运行语义；不静默切换 chunk=1 以免改变 Q=2/3 等既有调用者的 self-attention 上下文。CUDA 调用方需显式设置 `MaskDecodeChunkSize=1`（报告与运行建议中明确）。模型、ONNX 图、权重、manifest、M6 golden 与 M6 阈值均不改动；图级优化（去掉 `If_01905`、缩小 `cnn_image_size`、重导出/INT8）仍需独立阶段与完整 M6 复审。

## 影响与限制

- 默认 CPU mask 路径数值与 2e-3 parity gate 不变；CUDA 5e-3 M6 预算不变。
- `kSameAsRequested` 改变了所有 CUDA 会话的 arena 扩张请求；通过 golden/chunked parity 与真实运行复验，未观察到数值偏差。高 Q=16 的失败请求从 3 GiB 变为 12 GiB 且耗时更长，说明该策略只是内存行为修正而非高 Q 修复，不能据此放宽安全建议。
- Q>=4 在并发会话显存压力下开始明显变慢，Q>=6 为数量级悬崖；本阶段仍不把 Q>=6 标记为已修复，只关闭“根因定位 + 运行时内存策略 + 失败可诊断性”子项。
- 不改变 `chunk=1` 与官方 batch=16 的语义差异判断；任何图级/导出级优化必须重新走 M6 golden、阈值、第二阶段报告与 manifest 版本升级，并保留回退路径。

## 验证摘要

- 纯 Go：`vision/vlm` 新增/扩展 `TestMaskDecodeChunkSize`、`TestCUDAProviderOptionsMemoryAndPrecisionPolicy`、`TestMaskDecodeRunErrorClassification`，`go test`、`go vet`、`golangci-lint` 全部通过（详尽日志见 `tools/vlm_m5/out/phase19_validation.log`）。
- 真实模型 CPU：`TestRealMaskDecoderGoldenParity` `max_abs=7.45e-06`、`iou@0.5=1.000000`；`TestRealMaskDecoderChunkedParity` `chunked_vs_independent max_abs=0`、`full_vs_chunked max_abs=0.21`（仅记录，未放宽容差）。
- 真实模型 CUDA opt-in：`TestRealMaskDecoderGoldenParity` `max_abs=0.00333`、`mean_abs=2.74e-05`、`iou@0.5=0.999896`（在 M6 5e-3 内）；`TestRealMaskDecoderChunkedParity` `chunked_vs_independent max_abs=4.38e-06`；`TestRealMaskDecoderHighQChunkBoundary` Q=9 chunk=8 成功（19.535 s）。
- 真实 GPU OOM 探针：Q=16 chunk=16 返回 `ErrMaskDecodeOutOfMemory`；`examples` chunk=1 复跑 51 masks、mask 指标与 Phase 18 一致（`mask_mean_iou=0.695771`），证明建议的安全路径未被 arena 选项改变。
- 不变量：manifest SHA-256 `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`、`graph_contract_version=3`、`mask_decoder.precision=fp32` 未变；v1/v2/v3 树与历史证据不变。
