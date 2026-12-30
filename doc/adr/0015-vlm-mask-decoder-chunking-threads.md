# ADR 0015：mask decoder 查询分块与独立 CPU 线程配置

- 状态：Accepted
- 日期：2026-12-29
- 关联：`vision/vlm/config.go`、`vision/vlm/mask.go`、`vision/vlm/sessions.go`、`vision/vlm/mask_test.go`、`vision/vlm/mask_golden_test.go`、`vision/vlm/engine_real_test.go`、`doc/vlm_phase14_mask_decoder_chunking_parity_report.md`

## 背景

Phase 13 定位到 FP32 CPU mask decoder 对 Q 个 `<OBJ>` 查询会物化 `Q × 64 × 1024 × 1024` 中间张量（`Concat_02339`）：Q=49 时单张量约 12.25 GiB，在约 15.3 GiB 可用物理内存下触发 `bad allocation`。Phase 13 仅以 `max_mask_boxes=8` 显式跳过保护对照工具，没有修复 `vision/vlm` 库本身的内存上界；同时每个查询约 7–10 s 的 CPU 解码耗时也缺少独立线程配置（主 `NumThreads` 默认 1，不能只为 FP32 mask decoder 调大）。

上游官方推理引擎本身按 `decoder_batch_size`（默认 16）循环调用同一 ONNX mask decoder，说明图契约允许按查询批次调用；Go 侧可在不修改模型图、权重、manifest 或 M6 golden 的前提下，为 `DecodeMasks` 增加库级内存上界。

## 决策

1. **Go 侧查询分块（默认 8）**：`Config` 新增 `MaskDecodeChunkSize`（`<= 0` 取 `DefaultMaskDecodeChunkSize=8`，负值在 `Validate()` 拒绝并返回 `vlm: MaskDecodeChunkSize must be >= 0, got %d`）。`DecodeMasks` 通过 `maskDecodeChunkRanges` 将 Q 个查询切成连续非空块：`Q <= chunkSize` 或非正 chunkSize 时只产生一个 `{0,Q}` 块，保持历史单次 run 路径不变；超限时依次运行 `[0,8),[8,16),...`，结果按原始查询顺序追加。每块只构造 `t_seg`/`boxes`，图像相关的 `cnn_image` 与 4 个 `premerge_features_*` 张量在循环外只构造一次并在块间共享；`consumeMaskChunk` 保持原有输出名/形状/类型/后处理错误语义并在返回前销毁输出值。每块前后检查 `ctx.Err()`，取消语义与错误前缀保持 `vlm: mask decode cancelled: %w`。
2. **明确并记录分块语义边界**：mask decoder transformer 在查询维做自注意力，因此跨块查询不再互相注意；分块结果与“逐块独立单次运行后按序拼接”应数值一致，而与历史全 Q 单次运行可以不同（实测 Q=3、chunk=2、FP32 CPU 下全量 vs 分块 `max_abs=0.21`，分块 vs 逐块独立 `max_abs=0`）。该行为与官方 `decoder_batch_size` 循环语义一致，是超过 chunk 上限时以确定性块边界换取有界内存的有意取舍；`Q <= 8` 的默认路径与历史完全一致，M6 golden（Q=1/Q=3）不受影响。不得通过放宽 2e-3 容差掩盖全量 vs 分块差异。
3. **验证口径**：新增 gated 真实模型测试 `TestRealMaskDecoderChunkedParity`：记录 full-vs-chunked 的语义差异（仅日志、不断言相等），但严格断言 chunked 输出与独立块（`part0` 前 2 框 + `part1` 第 3 框）在形状、框元数据、顺序与概率上 `max_abs <= 2e-3`（沿用 M6 mask golden 容差）。新增 `TestRealMaskDecoderHighQChunkBoundary`：用 golden 3 对象循环构造 Q=9、`MaskDecodeChunkSize=8`，验证越过旧 8 框上限时 `[8,1]` 两块输出 9 个有序、有限、取值在 `[0,1]` 且非全零掩码。测试通过 `RAVEN_VLM_MASK_CHUNK_PARITY=1` 显式开启，未开启时干净 skip。
4. **独立线程配置**：`Config` 新增 `MaskDecodeThreads`（`<= 0` 继承 `NumThreads`，二者都为 0 时默认 1；负值在 `Validate()` 拒绝并返回 `vlm: MaskDecodeThreads must be >= 0, got %d`）。`createMaskSession` 通过 `maskDecodeThreads(cfg)` 只设置 FP32 CPU mask decoder 会话的 intra-op 线程数，其他会话仍用 `NumThreads`；inter-op 保持 1，CPU mem arena/pattern 仍强制关闭。真实测试 helper 支持可选 `RAVEN_VLM_MASK_THREADS`（非负整数，否则 fatal）。

## 后果

- **内存根因**：`DecodeMasks` 不再在进程内物化全 Q 的 `Q × 64 × 1024 × 1024` 中间张量；默认 chunk=8 时单块对应中间张量上界约 2 GiB（`8×64×1024×1024×4 B`），Q=49 不再需要 12.25 GiB 的单张量分配，且图像特征只构造一次。Q=9 真实运行验证了跨块边界；Q=49 的完整 ship 掩码解码仍应在下一次对照报告重跑中实测记录，不把估算当作已完成测量。
- **延迟仍高**：FP32 CPU decoder 仍是主要耗时；实测 threads=8 时单对象约 7.66 s、Q=3 分块约 22.98 s、Q=9 `[8,1]` 约 63.52 s；线程配置相对默认单线程明显缩短，但不改变 CPU 串行解码本质。进一步降低耗时要走模型图重导出（如降低 `cnn_image_size`）或 GPU/量化路线，必须重新走 M6 验证、报告门禁与 manifest 版本变更。
- **Phase 13 对照工具暂保持 v1 语义**：`tools/vlm_m13/crossval` 的 `protocol.max_mask_boxes=8` 与 skip 原因契约仍保留，因此 `tools/vlm_m5/out/phase13_crossval.json` 仍不会为 `ship.jpg` 记录 49 个 mask；本库修复不追溯改写既有 v1 报告与门禁。放开上限、使用新 knob 并重跑高 Q 用例应作为 crossval v2 单独实施，连同 schema/门禁/测试/报告更新。
- **无反例放宽**：未修改模型、ONNX 图、权重、manifest、tokenizer JSON、M6 golden、`vision/wevisone` 生产代码或 `vision/vlm/eval`；`vision/vlm/eval` 仍保持纯 Go，`ort` 仍零 CGO。
