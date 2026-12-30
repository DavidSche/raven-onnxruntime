# ADR 0019：跨模型对照报告 v4（显式 mask provider、首次解码认证与全量伪参考 mask 质量）

- 状态：Accepted
- 日期：2026-12-30
- 关联：`tools/vlm_m18/internal/crossval/report.go`、`tools/vlm_m18/crossval/main.go`、`tools/vlm_m18/crossvalcheck/main.go`、`vision/vlm/engine.go`、`vision/vlm/sessions.go`、`doc/vlm_phase18_crossval_v4_mask_quality_report.md`、ADR 0014、ADR 0015、ADR 0016、ADR 0017、ADR 0018

## 背景

Phase 17 关闭了 mask decoder 运行时延迟优化与显式 CUDA opt-in（ADR 0018），但 Phase 16 报告 §5 第 2 项“全量 mask 质量对照”仍未实施：`tools/vlm_m16` 的 v3 报告只记录 box-only（`mask_decode_mode=disabled`）或受最少历史证据约束的 full，不能表达使用哪个 provider、CUDA 首解码认证是否实际成功、数值口径是 CPU 2e-3 还是 CUDA 5e-3。同时 v1/v2/v3 工具树、报告、门禁与历史证据必须保持 byte-identical，不能原地改写。

Phase 18 用独立第四棵树 `tools/vlm_m18/` 新增 v4 协议（`m18-vlm-crossval-v4`），在真实 GPU 上对 `examples`、`bench200`、`extra402`、`val602` 全量执行 `-mask-decode full`。全部 602 张修订 GT 原图（`val602 = bench200 ∪ extra402`，记录在内存中按图像路径/GT 复用）+ 3 张 examples 去重后实际解码 1,332 个 VLM mask（examples 51 + val602 1,281；bench200/extra402 的 602 条记录由 val602 复用），无安全阀跳过、无错误，并由纯 Go 门禁从原始 `records` 重算全部摘要。

## 决策

1. **独立 v4 工具树与 schema**：新增 `tools/vlm_m18/{internal/crossval,crossval,crossvalcheck}`，`SchemaVersion="m18-vlm-crossval-v4"`，`ToolName="tools/vlm_m18/crossval"`；不修改 `tools/vlm_m13`、`tools/vlm_m15`、`tools/vlm_m16` 或任何 `phase13_*`/`phase15_*`/`phase16_*` 产物。包依赖保持标准库 + `vision/vlm/eval`，不导入 `vision/vlm` 或 ORT。
2. **协议显式记录 provider 与数值口径**：
   - `protocol.mask_provider`：`cpu`（默认，历史 CPU FP32 基线）或 `cuda`（显式 opt-in）；runner 新增 `-mask-provider`（默认读取 `RAVEN_VLM_MASK_PROVIDER`，再默认 `cpu`），非法值 exit 2；`-mask-decode disabled` 与 `cuda` 组合在 runner 和门禁都拒绝。
   - `protocol.mask_certification`：`cpu-baseline`（`mask_provider=cpu`）或 `cuda-first-decode-profile`（`mask_provider=cuda`）；由 `MaskCertification(provider)` 单源推导。
   - `protocol.mask_parity_tolerance`：CPU 为 `0.002`（2e-3），CUDA 为 `0.005`（5e-3，manifest M6 `prob_max_abs_max` 预算）；由 `MaskParityTolerance(provider)` 单源推导。
   - `comparison_semantics.mask_numerics` 必须声明对应 provider 的预算/容差和“pseudo-reference（非人工 GT mask 质量）”范围；full 模式 `mask_scope` 必须包含实际 provider。
3. **运行时认证状态可观测**：`vision/vlm` 增加无锁 `Engine.MaskCUDAcertified() bool`（由 `runtimeSessions.maskCertifiedFlag atomic.Bool` 维护，避免与并发 `DecodeMasks` 竞争或修改不可变 `ExecutionInfo` 快照）。runner 在运行后强制要求 `cuda` 报告 `mask_certified=true`，否则 fail-closed 退出 `crossval: CUDA mask decoder was not certified after mask decode`；`models.vlm.mask_certified` 写入报告。
4. **门禁绑定推导关系**（`crossvalcheck` 在重算 summary/baseline/records 之外）：
   - `runtime_fingerprint.mask_provider`、`protocol.mask_provider` 必须为 `cpu`/`cuda` 且互相一致；
   - `mask_certification` 与 `mask_parity_tolerance` 必须与 provider 的推导值一致；
   - `mask_provider=cuda` 时 `models.vlm.mask_certified` 必须为 `true` 且至少有一个已解码 mask（证明首次解码认证实际发生）；`cpu` 时必须为 `false`；
   - notes 必须覆盖 `mask_provider`、`mask_certification`、`mask_parity_tolerance`、`mask_certified`；`mask_numerics` 缺失/口径错误拒绝；v1/v2/v3 既有检查保持。
5. **缓存键包含 provider**：`evalCacheKey` 纳入 `mask_provider`，确保同一次运行中 CPU/CUDA 记录不会碰撞，也不把 CUDA mask 结果复用到 CPU 报告。
6. **CUDA 全量运行的 chunk 策略**：真实运行使用 `-mask-chunk-size 1`。Phase 18 调查与 smoke 实测发现当前混合 CUDA mask 会话在大 Q 时存在严重超线性延迟/分配异常：golden 特征下 Q=4 约 1.3 s、Q=5 约 1.17 s，但 Q=6 约 17.1 s、Q=7 约 9.7 s、Q=8 约 25–26 s，Q=16 在 `Sub_02505` 请求 3 GiB 分配失败；`ship.jpg` Q=49 在 chunk=4 下耗时 174.412 s（examples 总 203 s），chunk=2 耗时 15.292 s，chunk=1 仅 7.263 s（examples 总 21 s）。因此采用 chunk=1 既保留 Phase 14 已接受的查询分块语义（逐块独立、输出按原始查询顺序拼回），又使全量 1,281 个修订 GT 查询 + 51 个 examples 查询可在 1,192 s 完成。`protocol.mask_decode_chunk_size=1` 与相关限制在报告、notes 与 §5 后续任务中显式记录；本决策不称 chunk=1 等同于官方 batch=16 的全批次 mask，亦不把超线性延迟问题标记为已修复。
7. **伪参考口径不变**：full mask 指标仍是 VLM 与 YOLO26s-seg 在工作分辨率下的 pixel 伪参考对照（threshold 0.50、boundary tolerance 2 px、bbox IoU>=0.50 配对），不是人工 GT mask 质量；不修改 `vision/vlm/eval` 算法、阈值或既有 2e-3/5e-3 数值契约。

## 后果

- 全量 mask 质量证据从 Phase 15 的 9 对 bench200 子集扩展到 v4 真实运行：`val602` 1,281 mask / 857 配对，mean IoU 0.862814、mean Dice 0.923724、mean boundary F1 0.774203、mean MAE 0.001508；`bench200` 316 mask / 238 配对，mean IoU 0.894620、mean Dice 0.942587、mean boundary F1 0.749289；`extra402` 965 mask / 619 配对，mean IoU 0.850585、mean Dice 0.916471、mean boundary F1 0.783782；`examples` 51 mask / 1 配对，mean IoU 0.695771。
- box 指标与 Phase 16 v3 完全一致（同一 VLM 框输出）：`bench200` GT F1 0.918836、`extra402` 0.908705、`val602` 0.911313；这证明 v4 的 mask 扩展没有改变 box 阶段或历史 box 口径。
- CPU 基线仍为默认且真实跑通（`phase18_crossval_cpu_subset.json`：examples+bench200 `-limit 2`、`max_mask_boxes=4`、`mask_chunk_size=4`、`mask_certified=false`），但全量 CPU 运行成本约 7–8 s/query，不作为本阶段交付的全量路径；CUDA opt-in 报告的数值仅在 M6 5e-3 预算内，不声称字节等于 CPU。
- 仍需后续工作：混合 CUDA mask decoder 的 Q>=6 超线性延迟/分配失败根因与图级优化（`If_01905`、`cnn_image_size`、图重导出/量化）；chunk=1 与官方 batch 语义差异评估；人工标注 mask 数据集能力签署；其余 Phase 17 §5 未实施项保持待办。
- 历史 v1/v2/v3 代码、报告与门禁保持 byte-identical；`phase13_*`/`phase15_*`/`phase16_*` 产物哈希保持（其历史检查清单中共享文档/source 的旧哈希因后续阶段编辑而变化，属于历史快照而非改写产物）。
