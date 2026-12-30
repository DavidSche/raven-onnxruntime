# Phase 19 报告：混合 CUDA mask decoder 高 Q 内存根因、精确尺寸 BFC arena 与可诊断 OOM

- 日期：2026-12-30
- 前置：Phase 14（ADR 0015）mask 分块；Phase 15（ADR 0016）v2 高 Q；Phase 16（ADR 0017）v3 box-only；Phase 17（ADR 0018）mask 运行时优化与显式 CUDA opt-in；Phase 18（ADR 0019）crossval v4 全量伪参考 mask 质量
- 阶段目标：承接 Phase 18 报告 §5 第 1 项，定位混合 CUDA mask decoder Q>=6 超线性延迟/Q=16 分配失败的根因，落地不改变默认语义的运行时内存修复、OOM 分类与可观测性，并重新验证 CPU/CUDA 数值与安全路径；图级/模型级重导出明确留作后续独立阶段。

## 1. 背景与关键限制

Phase 17/18 已把默认 mask 路径保留为 CPU FP32（2e-3 parity），并提供显式 opt-in CUDA（M6 5e-3 预算，首解码 fail-closed 认证）。Phase 18 的 1,332 个去重 mask 全量报告使用 `-mask-chunk-size 1` 完成，并在 notes 中记录：混合 CUDA 会话在大 Q 时严重超线性延迟/Q=16 分配失败，尚未修复。本阶段**不**修改模型、ONNX 图、权重、manifest、M6 golden/阈值，也不声称已做图级根治；目标是：

1. 给出可复现的根因证据（张量公式、独立 Q 探针、并发会话显存压力下的 chunk 对比）；
2. 修复已声明的 BFC arena 策略未真正生效的问题；
3. 将分配失败分类为可检测的哨兵错误并附带可执行 chunk 建议；
4. 暴露有效 `MaskDecodeChunkSize`，明确 CUDA chunk=1 运行建议；
5. 在真实模型上重新确认 CPU/CUDA golden、chunked parity、高 Q 边界、OOM 分类与安全 chunk=1 指标。

## 2. 根因分析

### 2.1 张量规模与并发显存占用

mask decoder 视觉编码/高分辨率 refine 输出空间为 1024×1024，FP32 单通道单查询为 `1024*1024*4 = 4 MiB`。Phase 18 的 Q=16 失败请求为 `Sub_02505` 的 3,221,225,472 B（3 GiB）；本阶段启用精确尺寸 arena 后，Q=16 chunk=16 在 `Concat_02529` 请求 `12,884,901,888 B`（12 GiB）并耗时约 30–34 s 失败（首次探针 33.615 s，最终验证 29.828 s）。不同节点/不同请求大小说明失败发生在高分辨率多组/拼接张量分配上，其规模随 Q 线性放大；同时 `vision`、`decoder` 两个 CUDA 会话与 mask 会话共享 RTX 4070 Ti 显存，实际可用余量远小于单张量理论值。因此 Q=1 时 49 查询 `ship.jpg` 仅约 7.3 s（≈0.15 s/query），而增大 chunk 后每个 chunk 都落入 spill/分配重试区。

### 2.2 独立 Q 探针（golden 特征，CUDA opt-in，threads=8）

Phase 18 的独立探针结果（历史证据，不改写）：

| 配置 | Q=1 | Q=2 | Q=3 | Q=4 | Q=5 | Q=6 | Q=7 | Q=8 | Q=16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 单次运行耗时 | 0.15 s（认证后） | 0.43–0.47 s | 1.02–1.27 s | 1.32 s | 1.17 s | 17.10 s | 9.70 s | 25.2–26.3 s | OOM（3 GiB 请求） |

Phase 19 复验（arena 策略变更后）：

| 配置 | Q=1 | Q=4（首次/后续） | Q=6 | Q=8 | Q=16 chunk=16 |
|---|---:|---:|---:|---:|---:|
| 单次运行耗时 | 608.0308 ms | 905.5962 ms / 802.8363 ms / 775.6138 ms / 877.3889 ms / 778.3003 ms | 17.3395415 s | 25.3672071 s | 33.6147894 s → `ErrMaskDecodeOutOfMemory` |
| 基线（变更前） | 596.1679 ms | 1.0144646 s / 684.5948 ms / 690.8454 ms / 680.6831 ms / 675.5796 ms | 21.3418748 s | 9.8853146 s | 3 GiB 请求失败 |

结论：精确尺寸 arena 对 Q=4 的稳态有改善、对 chunk=4 的大图有明显收益，但 Q>=6 的超线性/数量级延迟仍存在，Q=8 甚至变慢（9.89 s→25.37 s）；因此**不能**据此把大 chunk 作为 CUDA 推荐值，chunk=1 仍是已观测的 OOM 安全设置。

### 2.3 真实 `examples` 的 chunk 对比（mask decode 毫秒）

| 运行 | 选项 | `person.jpg` Q=2 | `ship.jpg` Q=49 | examples 总 WALL |
|---|---|---:|---:|---:|
| Phase 18 smoke | chunk=1 | 733.655 ms | 7,263.122 ms | 21 s |
| Phase 18 smoke | chunk=2 | 1,150.674 ms | 15,292.342 ms | 41 s |
| Phase 18 smoke | chunk=4，旧 arena | 1,107.870 ms | 174,411.623 ms | 203 s |
| Phase 19 首次复测 | chunk=4，`kSameAsRequested` | 761.382 ms | 72,933.384 ms | 104 s |
| Phase 19 首次复测 | chunk=5，`kSameAsRequested` | 638.403 ms | 106,979.532 ms | 136 s |
| Phase 19 首次复测 | chunk=1，`kSameAsRequested` | 721.342 ms | 7,301.254 ms | 23 s |
| Phase 19 验证脚本重跑 | chunk=4，`kSameAsRequested` | 614.740 ms | 50,232.299 ms | — |
| Phase 19 验证脚本重跑 | chunk=1，`kSameAsRequested` | 675.500 ms | 6,990.244 ms | — |

chunk=4 在 `kSameAsRequested` 下 `ship.jpg` 从 Phase 18 的 174.412 s 降至首次复测 72.933 s（2.39×），验证脚本重跑进一步为 50.232 s（3.47×），但仍是 chunk=1（约 7.0 s）的约 7–10 倍；chunk=5 进一步退化到 107.0 s。计时存在运行间波动，结论只取数量级与方向（大 chunk 仍明显劣于 chunk=1）。chunk=4/5 的 examples mask 伪参考指标为 `mean_iou=0.695948`、`dice=0.820719`、`boundary_f1=0.286193`，chunk=1 为 `mean_iou=0.695771`、`dice=0.820595`、`boundary_f1=0.284262`；差异来自不同 chunk 的 self-attention 上下文，符合 Phase 14 既有语义结论，不放宽容差也不将 chunk=1 等同于官方 batch=16。

## 3. 已实施变更

### 3.1 精确尺寸 BFC arena

- `vision/vlm/sessions.go`：`cudaProviderOptions()` 新增 `"arena_extend_strategy": "kSameAsRequested"`，与 `"cudnn_conv_algo_search": "HEURISTIC"`、`"use_tf32": "0"` 并列；三个 CUDA 会话创建调用点共享该选项（vision/decoder/mask），注释与实现现已一致。
- 不变量：默认 CPU 路径不使用 CUDA provider options；FP16/无 TF32 精度策略不变；未改模型/图/权重/manifest/M6 阈值。

### 3.2 OOM 分类与可诊断错误

- `vision/vlm/vlm.go`：新增 `ErrMaskDecodeOutOfMemory` 哨兵错误。
- `vision/vlm/mask.go`：新增 `maskDecodeRunError(err error) error`，识别 `Failed to allocate memory`、`out of memory`、`BFC arena` 分配失败并返回同时包装哨兵、原始 ORT 错误与 `reduce MaskDecodeChunkSize; 1 is the verified OOM-safe CUDA setting` 提示的错误；其他运行错误继续使用 `vlm: mask decoder run: %w`。`DecodeMasks` 的 chunk 运行失败统一经过该函数。
- `vision/vlm/config.go`：`MaskDecodeChunkSize` 与 `MaskDecodeProvider` 文档补充 CUDA 高 Q 内存悬崖、chunk=1 建议，以及默认值保持 provider 无关以维持输出兼容性的原因。

### 3.3 可观测性与执行信息

- `vision/vlm/vlm.go` / `engine.go`：`ExecutionInfo` 新增 `MaskDecodeChunkSize`（无 mask 会话为 0；否则为配置值或 `DefaultMaskDecodeChunkSize`），`New` 中填充；`performance_real_test.go` 的独立 Engine 构造同步填充；`mask_golden_test.go` 在真实模型测试中断言该字段与配置/默认值一致。
- `vision/vlm/mask_test.go`：扩展 `TestMaskDecodeChunkSize`（含 CUDA 默认仍为 8、显式 1 生效），新增 `TestCUDAProviderOptionsMemoryAndPrecisionPolicy`（选项完全匹配且返回独立 map）与 `TestMaskDecodeRunErrorClassification`（nil、三类 OOM、普通错误）。
- 默认语义保持：CUDA 的 `MaskDecodeChunkSize` 默认仍为 8，Q<=8 继续历史单次运行语义；不静默改变既有调用者的 chunk 行为。

## 4. 验证

完整命令与输出见 `tools/vlm_m5/out/phase19_validation.log`（LF 归一化、`VALIDATION_FAIL=0`）与 `tools/vlm_m5/out/phase19_sha256sums.txt`。验证覆盖：

- 纯 Go/静态检查：`vision/vlm`、`ort`、`vision/vlm/eval`、`vision/vlm/imageproc`、历史 crossval 树与相关工具包测试/编译检查，`go vet`，`golangci-lint`（0 issues）；
- 真实模型 CPU（默认 provider）：`TestRealMaskDecoderGoldenParity` `max_abs=7.45e-06`、`mean_abs=1.85e-08`、`iou@0.5=1.000000`；`TestRealMaskDecoderChunkedParity` `full_vs_chunked max_abs=0.21`、`chunked_vs_independent max_abs=0`（CPU 默认语义未变）；
- 真实模型 CUDA opt-in：`TestRealMaskDecoderGoldenParity` `max_abs=0.00333`、`mean_abs=2.74e-05`、`iou@0.5=0.999896`（M6 5e-3 内）；`TestRealMaskDecoderChunkedParity` `chunked_vs_independent max_abs=4.38e-06`；`TestRealMaskDecoderHighQChunkBoundary` Q=9 chunk=8 成功耗时 19.535 s；
- 真实 GPU OOM 探针（临时测试，运行后删除）：Q=16 chunk=16 返回 `errors.Is(err, ErrMaskDecodeOutOfMemory)=true`，耗时 29.828 s，错误包含 chunk 建议，未导致进程崩溃；
- 真实 `examples` chunk=1 复跑：51 masks、无 error、mask 伪参考指标与 Phase 18 主报告 examples 一致（`mask_mean_iou=0.695771`、`mask_mean_dice=0.820595`、`mask_mean_boundary_f1=0.284262`），`ship.jpg` mask decode 6,990.244 ms（首次复测 7,301.254 ms）；chunk=4/5 对比运行仅作内存/延迟与语义差异证据，不替代 Phase 18 全量报告（examples-only 报告按 v4 门禁规则不是合法全量报告）；
- 不变量检查：manifest SHA-256 `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`、`graph_contract_version=3`、`mask_decoder.precision=fp32` 未变；`tools/vlm_m13`/`vlm_m15`/`vlm_m16`/`vlm_m18` 树、Phase 13/15/16/18 历史报告与门禁协议未改写；验证结束时无残留 `raven-vlm-mask-profile-*` 临时目录与探针测试文件。

关键限制记录：

- 本阶段明确**未**进行图级/模型级根治：尚未移除 `If_01905` 动态池化、缩小 `cnn_image_size`、做算子融合/INT8/QDQ 或 ONNX 重导出；这些变更需要独立 M6 golden/阈值/评测与 manifest 版本/图契约升级及回退路径。
- 真实 GPU Q>=6 超线性延迟仍可复现；`chunk=1` 是当前唯一验证过的 OOM 安全 CUDA 设置，且与官方 batch=16 的 self-attention 上下文不等价。
- `kSameAsRequested` 作用于所有 CUDA 会话；真实 CPU 路径与 CUDA 数值门禁已复验，但跨 CUDA12/13 DLL 构建的 strict-EP golden 仍未运行。

## 5. 下一阶段与未实施任务

（Phase 18 报告 §5 第 1 项拆分为“根因定位 + 运行时内存安全/可诊断性”已由本阶段关闭；“图级/模型级根治与官方 batch 语义”保留为第 1 项；其余继承 Phase 18 §5 并保持优先级）

1. **混合 CUDA mask decoder 的图级/模型级优化与语义边界**：在 M6 可复现导出流程中评估移除 `If_01905` 动态池化、缩小 `cnn_image_size`、高分辨率 refine 的图内分块/算子融合、INT8/QDQ/GPU 量化；任何 ONNX/权重/图契约变更必须重新走 M6 golden/阈值与完整评测、更新 manifest 版本与图契约、保留回退路径；同时评估 chunk=1/小 chunk 与官方 batch=16 的 mask 语义/质量差异并给出可接受的固定 chunk 语义与性能边界。
2. **真实标注数据集与能力签署（环境受限）**：中文 OCR、Referring、Counting、VQA/caption、人工标注 mask/alpha 分割与抠图（当前 mask 指标只是 VLM-vs-YOLO 伪参考）；依据真实计数/空目标数据重评 `RejectWholeImageBoxes`；计数拒识/重试策略；`manifest vlm.capabilities.tasks` 仍为 `detection/segmentation/ocr`，`ship.jpg` 49 幻觉框/300-token 截断未修复。
3. **Qwen3-VL-4B 全链路（阻塞：无 4B ONNX 导出）**：ONNX/manifest 导出、L1–L5 校验、Go CUDA strict-EP golden、VQA/caption 验收。
4. **高分辨率与多模态边界**：1280×1280+ 被 1216×1216 安全边界（`max_image_pixels=1478656`）在 vision 编码前拒绝，bench200/val602 依赖显式缩放到宽 1280；需要 vision encoder 峰值优化（1216×1216 peak GPU 11645 MiB）或新的显式 safety envelope + manifest 声明，并同步能力签署、预检与基准报告；多图/视频依赖同类优化与 manifest 声明。
5. **CUDA 量化复评**：QDQ/静态 INT8 或 CUDA MatMulNBits，在 2B/4B 上做任务指标对比与 manifest 变体签署（FP16 为 GPU 主线，INT8/INT4 为候选且保留回退）。
6. **正式任务 API 与 manifest 签署**：`TaskCount→count_box` 别名已有且 `BuildPrompt` 保持官方白名单；point/referring/counting 正式方法、结果 schema、`count_box` 签署需数据集/能力证据后再开放。
7. **评测工程化剩余项**：llama.cpp 同配置参考基线（当前无 `llama-cli`/`*.gguf`，阻塞）；预处理字节级严格一致；R12 profiling/EP 分配统计文档整理；磁盘清理（`../_vlm_m1/contract_v1_backup/`、`../_vlm_m1/kv_scatter_backup/`、`../_vlm_m0/wheels`、`../_vlm_m1/debug_graphs`/`debug_graphs_fp16`）；可选更多 YOLO 变体（yolo11/yolo26n/x）或额外分割模型，须复用同一 schema/门禁并保持 GT/缩放口径。
8. **健壮性/平台扩展**：`runtime_compat.platforms` 仅 `windows-x64`；`SessionOptions.ANEConversionHint` 非 Apple 平台覆盖/验证；跨 ORT DLL 构建（cuda12/cuda13）的 CUDA strict-EP golden 扩展；各模型预处理重复清理（`edgecrafter/utils.go` 旧 `imagenetMeans/Stds` 死代码、`ltdetr` 归一化多路径统一等）。
9. **仓库遗留 TODO 项**：`doc/todo.md` 第 2 项 `MaskThreshold` 迁入 `ModelConfig`（8 个层级 / 9 个文件，位于兄弟仓库 `../raven-go`）仍未实施。
10. **代码评审遗留项（`doc/code_review_report.md`）**：`edgecrafter/utils.go`、`rfdetr/utils.go` 重复预处理；早退路径 output value 泄漏（如 `yolo26/engine_pose.go:107-109`）；`vision/wevisone/engine.go` 缺少 `Destroy()`；GroundingDINO placeholder token IDs `int64(ch)+1000` 限制需在 README 说明。

## 6. 约束遵守与产物

- 未修改 `vendor/`、第三方 `include/` C 头文件、内置字体、模型、ONNX 图、权重、manifest、tokenizer JSON、M6 golden、`vision/wevisone` 生产代码、`vision/vlm/eval`、`tools/vlm_m13`/`vlm_m15`/`vlm_m16`/`vlm_m18` 代码或历史报告/门禁协议；`ort` 保持零 CGO，默认 CPU mask 行为与 2e-3 parity 不变。
- 新增/修改约束性产物：`vision/vlm/{sessions.go,config.go,mask.go,vlm.go,engine.go,mask_test.go,mask_golden_test.go,performance_real_test.go}`、ADR 0020、本报告、`tools/vlm_m5/out/phase19_validation.log`、`tools/vlm_m5/out/phase19_sha256sums.txt`；状态注记追加到 `doc/adr/README.md`、`doc/todo.md` 与 Phase 18 报告（不重写历史数值）。
- 新文档 UTF-8 LF；既有 CRLF 文档按原行尾追加；工作区未留下临时测试目录/探针源文件；未创建 git commit。
- 真实运行证据来自实际执行的 Go 测试/探针与真实 GPU 运行日志；未修改/冒充 Phase 18 全量报告数值；CUDA 运行均显式标注 `mask_provider=cuda`、chunk 大小与混合会话限制，不声称图级高 Q 已修复或 chunk=1 等价于官方 batch=16。

## 7. Phase 20 状态注记（2026-12-30）

- 本阶段 §5 第 8 项“各模型预处理重复清理”已由 Phase 20 关闭：新增 `vision/internal/onnxmeta` 与 `vision/preprocess_square.go`，六模型方形预处理统一委托并保持字节级 parity，`edgecrafter`/`ltdetr`/`rfdetr`/`dfine` 本地 protobuf 扫描器移除；§5 第 10 项中 `edgecrafter`/`rfdetr` 重复预处理与 `vision/wevisone/engine.go` 缺少 `Destroy()` 已补齐。
- 未修改本报告历史数值/约束中的模型、图、权重、manifest、M6 阈值或运行时 mask 逻辑；剩余图级优化、chunk 语义、真实标注能力签署、Qwen3-VL-4B、高分辨率/多模态、量化、评估工程化与平台扩展仍见 Phase 20 报告 §5。详见 ADR 0021 与 `doc/vlm_phase20_vision_dedup_report.md`。
