# ADR 0016：跨模型对照报告 v2（显式 mask 分块/线程与高 Q ship 实测）

- 状态：Accepted
- 日期：2026-12-29
- 关联：`tools/vlm_m15/internal/crossval/report.go`、`tools/vlm_m15/crossval/main.go`、`tools/vlm_m15/crossvalcheck/main.go`、`tools/vlm_m5/out/phase15_crossval.json`、`.github/workflows/ci.yml`、`doc/vlm_phase15_crossval_v2_highq_report.md`、ADR 0014、ADR 0015

## 背景

Phase 14 已在 `vision/vlm` 库层实现 mask decoder 查询分块（`MaskDecodeChunkSize` 默认 8，跨块复用图像特征）与独立 CPU 线程（`MaskDecodeThreads`），合成 Q=9 `[8,1]` 与 golden 均通过真实模型验证。但 Phase 13 的对照工具链 `tools/vlm_m13` 仍固定 `protocol.max_mask_boxes=8`，协议中没有显式分块/线程字段，记录中也没有 `vlm_mask_queries`/`vlm_mask_decode_ms`，因此 `examples/ship.jpg` 的 49 个 `<OBJ>` 查询仍被跳过、没有真实 49 mask 解码证据。Phase 13 的 v1 报告、门禁语义与历史证据不得被追溯改写。

## 决策

1. **新增版本化工具链 `tools/vlm_m15`，不修改 `tools/vlm_m13`**：定义独立共享 schema `m15-vlm-crossval-v2`（`ToolName="tools/vlm_m15/crossval"`），内部包仍为纯 Go、只导入 `vision/vlm/eval` 与标准库，不导入 `vision/vlm`/ORT。`tools/vlm_m13` 的 v1 代码、报告与门禁语义保持原样，CI 同时保留 v1 与 v2 两个条件校验步骤。
2. **协议显式记录 mask 解码配置**：`Protocol` 新增 `mask_decode_chunk_size`、`mask_decode_threads`，`max_mask_boxes` 改为显式安全阀（默认 `DefaultMaxMaskBoxes=64`，不再是解码器硬上限）。runner 新增 `-max-mask-boxes`（>0）、`-mask-chunk-size`（>0）、`-mask-threads`（>=0）并在启动前校验（非法 exit 2）；值写入 `vlm.Config.MaskDecodeChunkSize`/`MaskDecodeThreads` 与报告协议。记录新增 `vlm_mask_queries`（实际送入解码阶段的配对查询数）与 `vlm_mask_decode_ms`（该记录 `DecodeMasks` 实测耗时）。仅当查询数超过显式安全阀时跳过解码并写 `vlm_mask_skip_reason`，此时 mask 字段与耗时为 0；VLM 框仍计入框指标。
3. **门禁 v2 重算/一致性规则**：`tools/vlm_m15/crossvalcheck` 保持退出码 0/1/2、严格解码、summary/baseline/mask-pair 重算与可选 `-manifest` 绑定；新增校验协议 `max_mask_boxes>0`、`mask_decode_chunk_size>0`、`mask_decode_threads>=0`；记录 `vlm_mask_queries` 在 `[0,vlm_count]`、`vlm_masks <= vlm_mask_queries`、`vlm_mask_decode_ms` 非负有限且在有 mask 时 >0；skip 必须 `queries > max_mask_boxes` 且 mask/pair/耗时为 0，非 skip 必须 `queries <= max_mask_boxes`；notes 必须说明 `max_mask_boxes`、`MaskDecodeChunkSize`、`MaskDecodeThreads`。
4. **高 Q 真实证据**：在 RTX 4070 Ti / ORT 1.32.0 CUDA13 / fp16 strict EP 下以 `examples,bench200 -limit 8`、`max_mask_boxes=64`、`chunk=8`、`threads=8` 运行 v2 runner（7m25.888s）。`ship.jpg` 的 49 查询在未修改模型/manifest 的前提下成功解码为 49 个 mask（`vlm_mask_decode_ms=324084.788`，约 5m24s；`vlm_run_ms=331048.561`），无 skip、无 error。`bench200` 8/200 子集的全部质量指标与 Phase 13 一致（VLM GT F1 0.857143、mask pair 9 对 mean IoU 0.909097）；`vlm_request_ms_p50` 从 15594.347 ms 降到 9719.714 ms（`MaskDecodeThreads=8` 的观测效果）。examples 仅有 1 对 VLM-YOLO 匹配 mask（YOLO 在 examples 只检出 1 个 person 框），因此 ship 的 49 mask 是“真实解码成功/内存与耗时”证据，不是 mask 质量对照结论。
5. **范围与限制**：本次只闭合 Phase 14 报告 §5 第 1 项（crossval v2 高 Q 实测）；未执行全量 200/402/602 GT 对照、真实标注数据集能力签署、4B、高分辨率/多模态、CUDA 量化等后续任务；不修改模型、ONNX 图、权重、manifest、M6 golden、`vision/wevisone` 生产代码或 `vision/vlm/eval`。

## 后果

- v1 历史报告/门禁与 v2 新报告/门禁并存，`phase13_crossval.json` 的 `ship.jpg` 仍保持 49 框 0 mask + skip 记录（历史事实不被改写）；新规范证据为 `phase15_crossval.json`，manifest SHA 仍为 `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`、graph contract 3。
- 新增显式协议字段与实测 `vlm_mask_decode_ms` 使高 Q 解码成本可审计、可回归；安全阀可配置且由门禁验证，既允许 Q=49 实测，也保留超限 fail-closed skip 契约。
- 真实耗时表明 CPU FP32 mask decoder 仍是主要瓶颈（49 查询约 5.4 分钟）；进一步降低延迟需图重导出/量化/GPU 路线并重新走 M6 验证与 manifest 版本变更。
