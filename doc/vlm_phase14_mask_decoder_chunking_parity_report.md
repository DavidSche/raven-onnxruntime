# Phase 14：mask decoder 查询分块与独立 CPU 线程实施报告

- 日期：2026-12-29
- 范围：`vision/vlm` mask decoder 查询分块、独立 CPU 线程配置、真实模型分块等价/高 Q 边界测试；ADR 0015；`doc/vlm_phase14_mask_decoder_chunking_parity_report.md`；`tools/vlm_m5/out/phase14_validation.log` / `phase14_sha256sums.txt`
- 对应请求：继续实施 Phase 13 报告 §5 第 1 项（mask decoder 内存/性能根因修复），完成后检查完整性、更新任务状态并列出下一阶段及未实施任务
- 结论：**mask decoder 内存根因已在 `vision/vlm` 库层修复**。`DecodeMasks` 默认按 8 个 `<OBJ>` 查询分块运行并跨块复用 `cnn_image`/`premerge_features_*`，Q=49 不再物化约 12.25 GiB 的单张量；Q<=8 保持历史单次运行路径。另新增独立 `MaskDecodeThreads` 配置。真实模型验证通过：golden threads=8 保持 `max_abs=7.45e-6`/IoU 1.0；分块输出与逐块独立运行 `max_abs=0`；Q=9（越过旧 8 框上限）`[8,1]` 分块成功产出 9 个有限有序掩码。**未修改模型/ONNX/权重/manifest/golden**。Phase 13 对照工具 v1 的 `max_mask_boxes=8` 跳过策略仍保留，放开上限并重跑 `ship.jpg` 49 框、以及进一步降低 CPU 解码耗时列入下一阶段。

## 1. 背景与根因确认

Phase 13 报告 §5 第 1 项与 ADR 0014 记录：FP32 CPU `mask_decoder.onnx` 对 Q 个查询在 `Concat_02339` 等节点物化 `Q × 64 × 1024 × 1024` 中间张量，`examples/ship.jpg` 产生 49 个 `<OBJ>` 时单张量约 `49 × 64 × 1024 × 1024 × 4 B = 12.25 GiB`，在本机约 15.3 GiB 可用物理内存下触发 `bad allocation`；Phase 13 仅用 `protocol.max_mask_boxes=8` 显式跳过保护对照报告，未修复库本身。

进一步核对上游实现与导出记录：

- 官方 `../_vlm_m0/official_repo/wevisone_vl/mask_decoder.py` 的 `WeVisOneMaskDecoder.forward` 支持 `[Q, ...]` 批次调用，官方推理引擎按 `decoder_batch_size`（默认 16）循环解码，说明按查询批次调用不违反图契约；但 decoder 内 `transformer` 在查询维做自注意力，因此**同一次 run 的查询集合会影响注意力上下文**。
- ONNX 图输入为 `cnn_image [1,3,1024,1024]`、`premerge_features_0..3 [1,1024,H,W]`、`t_seg ["Q",2048]`、`boxes ["Q",4]`，输出 `mask_logits ["Q",1024,1024]` 等；图像相关张量不随 Q 变化，适合在 Go 侧跨块复用。
- 本机先前 probe：Q=3、chunk=0、threads=0（单线程基准）耗时 30.56 s；chunk=2、threads=8 耗时 22.02 s，且全量 vs 分块 `max_abs=0.21`（超过 2e-3 golden 容差）。这提示不能把“分块结果等同于全量单次结果”作为验收标准，而应验证分块机制与逐块独立运行一致，并明确块边界语义。

## 2. 实施内容

### 2.1 配置与校验（`vision/vlm/config.go`）

- 新增 `MaskDecodeChunkSize int`：一次 mask_decoder run 的最大查询数；`<= 0` 使用 `DefaultMaskDecodeChunkSize=8`；负值被 `Config.Validate()` 拒绝，错误 `vlm: MaskDecodeChunkSize must be >= 0, got %d`。注释说明 `[Q,64,1024,1024]` 中间张量内存风险、跨块共享图像特征、按原始顺序追加、块边界与官方 `decoder_batch_size` 语义及自注意力取舍。
- 新增 `MaskDecodeThreads int`：只覆盖 FP32 CPU mask decoder 会话的 intra-op 线程数；`<= 0` 继承 `NumThreads`（默认 1）；负值被 `Config.Validate()` 拒绝，错误 `vlm: MaskDecodeThreads must be >= 0, got %d`。
- 未改变 `DefaultConfig()`/`NumThreads=1` 默认行为；未改 manifest、图契约版本或模型文件。

### 2.2 分块解码与输出消费（`vision/vlm/mask.go`）

- 新增 `DefaultMaskDecodeChunkSize = 8`、`(*Engine).maskDecodeChunkSize()`（nil-safe，配置正值优先，否则默认 8）、`maskDecodeThreads(cfg Config) int`（`MaskDecodeThreads` → `NumThreads` → 1）。
- 新增 `maskDecodeChunkRange{start,end int}` 与 `maskDecodeChunkRanges(q, chunkSize int)`：q<=0 返回 nil；chunkSize<=0 或 q<=chunkSize 返回单块 `{0,q}`（完整保留历史单次 run 路径）；超限产生连续非空块，例如 `10/4 → {0,4},{4,8},{8,10}`。
- `DecodeMasks` 重写为：
  1. 保留参数校验、manifest 能力检查、取消检查、CNN 图像预处理与 `validateMaskDecodeInput` 错误语义；
  2. 在分块循环外构造 `cnn_image` 与 4 个 `premerge_features_k` ONNX 张量（由 `owned` 统一销毁），块间共享；
  3. 每块只构造该块长度 `cq` 的 `t_seg [cq,2048]` 与 `boxes [cq,4]`，按原始 `ObjectHiddens`/`Boxes` 顺序切片；
  4. 每块调用 `runSession(ctx, "mask_decoder", ...)`，块前/块后检查 `ctx.Err()`（保持 `vlm: mask decode cancelled: %w`）；
  5. 用 `consumeMaskChunk` 校验 `mask_logits` 存在性/形状 `[cq,size,size]`、读取 float32、调用原有 `postprocessMaskLogits`，返回前 `destroyValueMap(outs)`；结果按块顺序追加为最终 `[]MaskMap`。
- 原有错误字符串（缺失 `mask_logits`、shape 不匹配、读取失败、后处理失败、非有限 logits 等）全部保留；取消/销毁/未初始化路径保持不变。

### 2.3 独立 mask 会话线程（`vision/vlm/sessions.go`）

- `createMaskSession` 在创建 ORT `SessionOptions` 后调用 `threads := maskDecodeThreads(cfg)`，再 `SetIntraOpNumThreads(int32(threads))`；inter-op 仍固定 1，CPU mem arena/pattern 仍强制关闭；错误串 `vlm: mask_decoder set intra-op threads: %w` 不变。
- 其他会话仍使用原有 `NumThreads` 逻辑，互不影响。

### 2.4 单元测试与真实模型测试

- `vision/vlm/mask_test.go` 新增 4 个测试：
  - `TestMaskDecodeChunkRanges`：10/4、8/4 整除、chunk∈{0,-1,10,100} 单块、q=0 nil；
  - `TestMaskDecodeChunkSize`：默认 8、配置 16、负值 fallback、nil engine；
  - `TestMaskDecodeThreads`：表驱动 `{}`→1、`NumThreads=3`→3、`MaskDecodeThreads=8`→8、两者同时 8；
  - `TestConfigValidateRejectsNegativeMaskDecodeOptions`：负 chunk/负 threads 拒绝且错误含字段名，默认配置通过。
- `vision/vlm/engine_real_test.go`：`realModelConfig` 支持可选 `RAVEN_VLM_MASK_THREADS`（必须非负整数，否则 fatal），使所有真实模型测试可显式验证线程 knob；`mask_golden_test.go` 新增 2 个 gated 测试：
  - `TestRealMaskDecoderChunkedParity`（`RAVEN_VLM_MASK_CHUNK_PARITY=1`）：Q=3 golden 多对象，比较 full（chunk 默认）、chunked（chunk=2）、独立 `part0`（前 2 框）与 `part1`（第 3 框）；记录 full-vs-chunked 的块边界上下文差异但不要求相等；严格断言 `chunked` 与 `part0+part1` 的宽高/框/概率长度/元数据/顺序一致且概率 `max_abs <= 2e-3`（与 M6 mask golden 同容差）。
  - `TestRealMaskDecoderHighQChunkBoundary`（同一 env）：以 golden 3 对象循环构造 Q=9，`MaskDecodeChunkSize=8`，断言输出 9 个掩码、宽高 384×384、框元数据与输入一致、概率有限且落在 `[0,1]` 且每图存在阈值以上像素。

## 3. 真实运行结果（RTX 4070 Ti / ORT 1.32.0 CUDA13 / fp16 / strict EP）

真实测试命令环境：`RAVEN_VLM_VARIANT=fp16 RAVEN_VLM_SKIP_HASH=1 RAVEN_VLM_POLICY=require_gpu RAVEN_VLM_MODEL_DIR=models/vlm/wevisone-vl-2b-onnx RAVEN_ORT_LIB_PATH=E:/study-place/Davidche/2026/raven/lib/onnxruntime-win-x64-gpu_cuda13-1.32.0/lib/onnxruntime.dll RAVEN_VLM_MASK_THREADS=8`；mask decoder 仍为 manifest 规定的 FP32 CPU 会话。

### 3.1 M6 golden 在 threads=8 下保持对齐

`RAVEN_VLM_MASK_THREADS=8 go test ./vision/vlm -run '^TestRealMaskDecoderGoldenParity$' -count=1 -v`：

- 单对象 Q=1：`duration=7.664452s`，`max_abs=7.45e-06`，`mean_abs=1.85e-08`，`iou@0.5=1.000000`，`gt_pos=19321`，`pred_pos=19321`；
- 多对象 Q=3：`duration=21.97167s`；测试总耗时 33.37 s，PASS。
- 结论：线程 knob 不破坏已有 golden 数值/形状验收；默认 `MaskDecodeThreads=0` 时仍继承默认单线程。

### 3.2 分块等价性

`RAVEN_VLM_MASK_CHUNK_PARITY=1 RAVEN_VLM_MASK_THREADS=8 go test ./vision/vlm -run '^TestRealMaskDecoderChunkedParity$' -count=1 -v`：

| 运行 | 实际 Q | chunk | threads | 耗时 | 说明 |
|---|---:|---:|---:|---:|---|
| full | 3 | 0（默认 8） | 8 | 21.4428668 s | 单一 run，历史路径 |
| chunked | 3 | 2 | 8 | 22.97723 s | `[2,1]` 两块 |
| part0 + part1 | 2 / 1 | 0（默认 8） | 8 | 15.0660805 s / 8.2393528 s | 独立单次运行 |
| full vs chunked | 3 | — | — | — | `max_abs=0.21`（自注意力块边界上下文差异，仅记录） |
| chunked vs independent chunks | 3 | — | — | — | **`max_abs=0`**（形状/框/顺序逐项一致） |

测试 PASS（83.23 s）：分块实现与逐块独立运行在容差 2e-3 内完全一致（实测 0）；full-vs-chunked 差异与既有语义分析一致，未放宽验收阈值。

### 3.3 高 Q 跨块边界

`RAVEN_VLM_MASK_CHUNK_PARITY=1 RAVEN_VLM_MASK_THREADS=8 go test ./vision/vlm -run '^TestRealMaskDecoderHighQChunkBoundary$' -count=1 -v`：

- 合成 Q=9、`MaskDecodeChunkSize=8`、threads=8：`[8,1]` 两块，耗时 `1m3.5215648s`（63.52 s）；9 个掩码的宽高/框/概率长度/顺序/有限性与阈值以上像素断言全部通过；PASS（67.22 s）。
- 该测试直接覆盖“超过旧 `max_mask_boxes=8` 上限”的分块路径，证明库层不再受 8 框上限约束。Q=49 完整 ship 解码估算约 5–6 分钟，本切片未执行，列入下一阶段 crossval v2 重跑实测，不在此报告冒充已完成运行。

### 3.4 内存与耗时结论

- 内存：按默认 chunk=8，单个 `[chunk,64,1024,1024]` FP32 中间张量上界 `8×64×1024×1024×4 B ≈ 2 GiB`，相比 Q=49 的 12.25 GiB 显著下降；图像特征张量 `cnn_image`/`premerge_features_*` 只构造一次并在块间复用。是否达到具体 OS 峰值需后续 profiling，但图内不再要求一次性分配全 Q 中间量。
- 耗时：FP32 CPU decoder 仍是瓶颈；threads=8 下 Q=1 7.66 s、Q=3（2+1 分块）22.98 s、Q=9（8+1 分块）63.52 s，折合约 7–8 s/查询量级。后续可评估图重导出（降低 `cnn_image_size`）、量化或 GPU 会话，但任何图/权重变更必须重新走 M6 验证与 manifest 版本/契约变更，不能静默改产物。

## 4. 验证

完整命令/输出见 `tools/vlm_m5/out/phase14_validation.log`（15 个步骤，全部 `exit_code=0`，LF 行尾，`VALIDATION_FAIL=0`）：

- `gofmt -l ort vision/vlm vision/wevisone vision/qwen3vl vision/tokenizer tools/vlm_m5 tools/vlm_m6/eval_masks tools/vlm_m13` 无输出；
- 纯 Go（`CGO_ENABLED=0`）测试：`go test -count=1 ./vision/vlm/... ./vision/wevisone ./vision/qwen3vl ./vision/tokenizer ./tools/vlm_m5/... ./tools/vlm_m6/eval_masks/... ./tools/vlm_m13/... ./ort` 全部 `ok`；新增 mask 分块/线程/配置校验单测 verbose 全 PASS；
- 真实模型测试：`TestRealMaskDecoderGoldenParity`（threads=8）、`TestRealMaskDecoderChunkedParity`（threads=8，`max_abs=0`）、`TestRealMaskDecoderHighQChunkBoundary`（Q=9）全部 PASS；
- `RAVEN_ORT_LIB_PATH=... go test -count=1 ./ort` 通过；`go test -run '^$' ./...`、`go vet ./...`、`go build ./...` 通过；
- `golangci-lint run ./vision/... ./ort ./tools/vlm_m5/... ./tools/vlm_m6/eval_masks/... ./tools/vlm_m13/...` 输出 `0 issues.`；
- `ci.yml` YAML 解析通过；`go list -f '{{join .Imports "\n"}}' ./vision/vlm/eval` 保持纯 Go/不引入 ORT（仅标准库与 `image` 等）；
- manifest 哈希保持不变：`671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`，`graph_contract_version = 3`；
- 新增 ADR/报告 LF 行尾，既有 `doc/adr/README.md`、`doc/vlm_m5_report.md`、`doc/todo.md` CRLF 行尾保持；
- 校验清单 `tools/vlm_m5/out/phase14_sha256sums.txt`（LF）`sha256sum -c` 全部 OK。

验证范围说明：本轮只修改 `vision/vlm` 库/测试与文档；未修改模型、ONNX 图、权重、manifest、tokenizer JSON、M6 golden、`vision/wevisone` 生产代码或 `vision/vlm/eval`；未伪造真实运行；Phase 13 对照工具 v1 仍按既有 `max_mask_boxes=8` 跳过策略运行，未在本次重跑对照报告。

## 5. 下一阶段与未实施任务

1. **crossval v2：放开 mask box 上限并重跑高 Q 对照（立即后续）**：在 `tools/vlm_m13`（或新版本 `tools/vlm_m15`）中把 `MaskDecodeChunkSize`/`MaskDecodeThreads` 显式写入协议/配置，调整 schema/门禁/测试以支持 Q>8（含 `examples/ship.jpg` 49 框真实 mask 记录与耗时，预计 ~5–6 分钟/图），并更新版本化报告；不得直接改写 phase13 v1 报告与门禁语义。可同时决定是否保留/替换 `max_mask_boxes` 作为安全阀（例如设为显式配置而非硬编码 8）。
2. **mask decoder 延迟/图优化**：当前 FP32 CPU 解码约 7–8 s/查询，Q=49 预计约 5–6 分钟；评估降低 `cnn_image_size` 重导出、算子/内存优化或 GPU 执行/INT8 量化；任何图/权重变更必须重新做 M6 golden/评测、更新 manifest 版本与契约（不能静默替换），并在 v2 对照中复测耗时与 mask 指标。
3. **全量修订 GT 对照**：待 v2 完成后跑完整 bench200（200）、extra402（402）、val602（602）；处理 extra402 越界 GT 框（保留或修正需 GT 侧版本决策）；可选增加 YOLO class-0 标签 GT 与人工复核 GT 双口径视图。当前仅有 bench200 确定性 8/200 子集结果（Phase 13）。
4. **真实标注数据集与能力签署（环境受限）**：中文 OCR、Referring、Counting、VQA/caption、mask/alpha 分割与抠图；依据真实计数/空目标数据重评 `RejectWholeImageBoxes`；计数拒识/重试策略；分割/抠图正式签署。当前 manifest `vlm.capabilities.tasks` 仍为 `detection/segmentation/ocr`。
5. **Qwen3-VL-4B 全链路（阻塞：本环境无 4B ONNX 导出）**：ONNX/manifest 导出、L1–L5 校验、Go CUDA strict-EP golden、VQA/caption 验收。
6. **高分辨率与多模态边界**：1280×1280+ 被安全边界 1216×1216（`max_image_pixels=1478656`）在 vision 编码前拒绝，bench200/val602 依赖显式缩放到宽 1280；需要 vision encoder 峰值优化（1216×1216 peak GPU 11645 MiB）或新的显式 safety envelope + manifest 声明，并同步更新能力签署、运行时预检与基准报告；多图/视频同样依赖此优化与 manifest 声明。
7. **CUDA 量化复评**：QDQ/静态 INT8 或 CUDA MatMulNBits，在 2B/4B 上做任务指标对比与 manifest 变体签署（FP16 为 GPU 主线，INT8/INT4 为候选且保留回退路径）。
8. **正式任务 API 与 manifest 签署**：`TaskCount→count_box` 入口别名已有且 `BuildPrompt` 保持官方白名单；point/referring/counting 正式方法、结果 schema、`count_box` 签署需数据集/能力证据后再开放。
9. **评测工程化剩余项**：
   - llama.cpp 同配置参考基线（当前仓库无 `llama-cli`/`*.gguf`，阻塞）；
   - 预处理字节级严格一致（可选；Phase 9 已复跑审计并建立容差门禁，不阻塞）；
   - R12 profiling/EP 分配统计的文档汇总/链接整理（证据已记录）；
   - 磁盘清理：`../_vlm_m1/contract_v1_backup/`、`../_vlm_m1/kv_scatter_backup/`、`../_vlm_m0/wheels`、`../_vlm_m1/debug_graphs` / `debug_graphs_fp16` 等历史临时目录未删除；
   - 可选：把跨模型对照扩展到更多 YOLO 变体（yolo11/yolo26n/x）或额外分割模型，但必须复用同一 `crossval` schema/门禁并保持 GT/缩放口径一致。
10. **可选健壮性/平台扩展**：跨平台运行时兼容（manifest `runtime_compat.platforms` 仅 `windows-x64`）；`SessionOptions.ANEConversionHint` 非 Apple 平台覆盖/验证；跨 ORT DLL 构建（cuda12/cuda13）的 CUDA strict-EP golden 扩展（Phase 11 矩阵只覆盖 CPU-only fp16 正向与旧版本拒绝）；各模型预处理重复清理（`edgecrafter/utils.go` 旧 `imagenetMeans/Stds` 死代码、`ltdetr` 归一化多路径统一等）。
11. **仓库遗留 TODO 项**：`doc/todo.md` 第 2 项 `MaskThreshold` 迁入 `ModelConfig`（8 个层级 / 9 个文件：`internal/config/config.go`、`internal/inference/models/yolo26.go`、`internal/api/handler_types.go`、`internal/api/model_handler.go`、`internal/store/model/model.go`、`internal/store/common/repository.go`、`internal/store/sqlite/migrate.go`、`internal/store/postgres/migrate.go`、`internal/inference/scanner.go`）仍未实施（位于兄弟仓库 `../raven-go`）。
12. **代码评审遗留项（`doc/code_review_report.md`）**：`edgecrafter/utils.go`、`rfdetr/utils.go` 重复预处理；早退路径 output value 泄漏（如 `yolo26/engine_pose.go:107-109`）；`vision/wevisone/engine.go` 缺少 `Destroy()`；GroundingDINO placeholder token IDs `int64(ch)+1000` 限制需在 README 说明。

## 6. 约束遵守与产物

- 未修改 `vendor/`、第三方 `include/` C 头文件、内置字体、模型、ONNX、权重、manifest、tokenizer JSON、M6 golden、`vision/wevisone` 生产代码或 `vision/vlm/eval`；只改 `vision/vlm` 库/测试、新增 ADR/报告/验证日志/校验和与状态注记。
- `ort` 保持零 CGO；`vision/vlm/eval` 保持纯 Go；未修改兄弟仓库/结果文件/基线摘要；Phase 13 历史报告/证据未改写（仅追加状态注记）。
- 新增文档 UTF-8 LF；历史文档 `doc/adr/README.md`、`doc/vlm_m5_report.md`、`doc/todo.md` 按原 CRLF 追加；历史报告/证据未改写。
- 真实测试均设置 `RAVEN_VLM_MASK_CHUNK_PARITY=1`/`RAVEN_VLM_MASK_THREADS=8` 显式运行并保留命令/输出；未开启 gating 时测试干净 skip；未把 Q=49 估算写成已完成运行。
- 工作区未留下临时测试目录；未创建 git commit；工作区改动保持未提交状态。
## 7. Phase 15 状态注记（2026-12-29）

- **§5 第 1 项 crossval v2 已完成**：新增 `tools/vlm_m15`（schema `m15-vlm-crossval-v2`），显式协议/CLI 配置 `MaskDecodeChunkSize=8`、`MaskDecodeThreads=8` 与安全阀 `max_mask_boxes=64`，记录逐记录 `vlm_mask_queries`/`vlm_mask_decode_ms`；真实重跑 `ship.jpg` 49 框得到 49 mask、无 skip、`vlm_mask_decode_ms=324084.788`（约 5m24s），验证了本报告 §3.3 中“Q=49 完整 ship 解码估算约 5–6 分钟”的实际成本（实测略低于估算），且未改模型/manifest。详见 `doc/vlm_phase15_crossval_v2_highq_report.md` 与 ADR 0016。
- **仍未完成**：§5 第 2 项起（mask decoder 延迟/图优化、全量 bench200/extra402/val602 修订 GT 对照、真实数据集能力签署、Qwen3-VL-4B、高分辨率/多模态、CUDA 量化、正式任务 API、评测工程化、平台/仓库遗留项）保持待办，最新清单见 Phase 15 报告 §5。

## 8. Phase 16 状态注记（2026-12-29）

- **Phase 16 已完成 crossval v3 全量修订 GT 框对照**：新增 `tools/vlm_m16`（schema `m16-vlm-crossval-v3`），显式 `mask_decode_mode=full|disabled` 与 `comparison_semantics.mask_scope`；在 RTX 4070 Ti / ORT 1.32.0 CUDA13 / fp16 strict EP 下以 `-mask-decode disabled` 完成 `examples,bench200,extra402,val602` 全量 602 图（829 s），`val602` 逐字段复用 bench200/extra402 缓存记录，无重复推理；报告与门禁证据见 `tools/vlm_m5/out/phase16_crossval.json`、ADR 0017、`doc/vlm_phase16_crossval_v3_boxonly_report.md`。
- **关闭项**：本报告 §5 的“全量 bench200/extra402/val602 修订 GT 对照”已以 box-only 方式关闭；本报告所解决的 mask 分块/线程能力继续作为 full 模式基础。
- **仍未实施**：mask decoder 延迟/图优化（本报告 §5 第 1 项）、全量 mask 质量对照（需 full 模式）、真实数据集能力签署、Qwen3-VL-4B、高分辨率/多模态、CUDA 量化、正式任务 API、评测工程化、平台/仓库遗留项；最新清单见 Phase 16 报告 §5。
## 9. Phase 17 状态注记（2026-12-30）

- **本报告 §5 第 2 项 mask decoder 延迟/图优化已由 Phase 17 关闭（运行时优化范围）**：`ort` 新增输出子集选择 API（`RunWithOutputs`/`RunWithOptionsAndOutputs`），默认 CPU mask 会话改用 `ExecutionModeParallel` 且 `DecodeMasks` 仅请求 `mask_logits`（约 6%+6% 收益），默认 CPU FP32 2e-3 parity gate 与历史 golden `max_abs=7.45e-06` 保持不变；新增显式 opt-in `Config.MaskDecodeProvider="cuda"`（默认仍 CPU），以首解码 EP 分配/profile 认证保证 CPU 侧仅元数据 int64/bool（及 mask 专用标量 float），失败 fail-closed，实测约 16× 加速且显式 opt-in 分支使用 manifest M6 5e-3 阈值（`max_abs=0.00333`）。未修改模型/ONNX 图/权重/manifest/M6 golden，未做图级重导出或全量 mask 质量对照；详见 ADR 0018 与 `doc/vlm_phase17_mask_decoder_latency_report.md`。
- **仍未实施**：本报告 §5 第 3 项全量修订 GT 对照已由 Phase 16 以 box-only 关闭；其余全量 mask 质量对照（需新版本工具协议显式记录 provider）、真实标注数据集能力签署、Qwen3-VL-4B、高分辨率/多模态、CUDA 量化、正式任务 API、评测工程化、健壮性/平台扩展、仓库 TODO 与代码评审遗留项保持待办，最新清单见 Phase 17 报告 §5。
