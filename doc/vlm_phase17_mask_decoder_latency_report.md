# Phase 17：mask decoder 延迟优化与显式 CUDA EP opt-in 实施报告

- 日期：2026-12-30
- 范围：`ort` 输出子集选择 API；`vision/vlm` mask decoder 运行时优化（默认 CPU 路径）与显式 `MaskDecodeProvider="cuda"` opt-in/首次解码 fail-closed 认证；单元/真实模型测试；ADR 0018
- 前置：Phase 14（ADR 0015）mask 查询分块与线程；Phase 15（ADR 0016）v2 高 Q 实测；Phase 16（ADR 0017）v3 box-only 全量对照
- 约束：不修改模型、ONNX 图、权重、manifest、M6 golden、`graph_contract_version=3`、`vision/wevisone` 生产代码、`tools/vlm_m13`/`vlm_m15`/`vlm_m16` 及其历史代码/协议；默认生产路径仍为 CPU FP32 mask decoder，默认 golden 2e-3 gate 不放宽；不创建 git commit。

## 1. 背景与调查结论

Phase 16 报告 §5 第 1 项要求评估 mask decoder 延迟/图优化。CPU FP32 mask decoder 约 7–8 s/单查询、Q=3 约 21.5 s、`ship.jpg` Q=49 实测 324.085 s。Phase 17 先用可回退的环境门控探针（均在测量后恢复，最终源码不包含探针开关）定位了可优化面：

- **线程数不是杠杆**：`MaskDecodeThreads=8/16/24` 单对象约 7.92 s / 7.65 s / 8.15 s，Q=3 约 21.5 s / 21.8 s / 21.8 s，数值 parity 不变。
- **并行执行模式约 6%**：CPU mask 会话设置 `ExecutionModeParallel`，单对象约 7.92 s → 7.46 s，Q=3 约 21.5 s → 19.5 s。
- **只请求 `mask_logits` 输出子集约 6%**：其余三个辅助输出（`mask_logits_aux`/`mask_logits_coarse`/`mask_logits_lowres`）不被 mask decode 使用；单对象约 7.92 s → 7.38 s。
- **CUDA EP（同一 FP32 图/权重）约 16×**：单对象约 0.46–0.56 s，Q=3 约 1.1–1.3 s；数值差异 `max_abs=0.00333`、`mean_abs=2.74e-05`、`iou@0.5=0.999896`。
- **严格 CUDA-only 不可能**：用 `session.disable_cpu_ep_fallback=1` 直接失败；EP 分配快照为 `CUDAExecutionProvider:1844`、`CPUExecutionProvider:433`。CPU 节点是 int64/bool shape 元数据与分支判断（实际 profile 中 CPU op 为 `Gather/Concat/Slice/Mul/Squeeze/Cast/Max/Greater/Or` 等，大小多为 `[1]`/`[4]`/`[3]`/`[2]`/`[5]`，并有极少数 `float []`/`bool []` 标量）。根因是 mask 图唯一的 `If` 节点 `If_01905`（输入 `or_out_0000`，输出 `fpn_pooled`，65 节点 `then_branch` 做动态池化）以及 96 个 `Shape` 节点派生的 int64/bool 算术（图总计 2656 节点：`Gather 330, Reshape 324, Concat 313, Add 296, Mul 290, ...`）。
- **profile 与分配计数不相等是正常的**：一次真实 profile 有 2202 个 Node 事件（1791 CUDA / 411 CPU），少于静态分配/图节点数，因为 ORT 图优化会消除节点且 profile 不归属 `If` 子图内部节点；因此认证必须检查“每个实际 CPU 执行节点都在静态 CPU 元数据分配中”和 op_type 一致，而不是比较总数。

据此本阶段选择：默认 CPU 路径落地输出子集选择与 Parallel 调度（保持 2e-3 parity）；CUDA EP 以显式 opt-in 落地，并通过首解码 profile+EP 分配认证保证只有元数据节点留在 CPU、失败 fail-closed；不修改图/权重/manifest。

## 2. 实施内容

### 2.1 `ort`：输出子集选择 API（零 CGO）

- `ort/session.go` 新增 `Session.RunWithOutputs(inputs, outputNames)` 与 `Session.RunWithOptionsAndOutputs(inputs, opts, outputNames)`：
  - `outputNames` 必须非空、无空名、无重复、且每个名字都是 `Session.OutputNames` 成员；非法选择在调用 ORT C API 前返回 `session run: ...` 错误（`output selection cannot be empty` / `output tensor name cannot be empty` / `duplicate output tensor name %q` / `unknown output tensor name %q`）；
  - 返回 map 仅包含请求的输出（按请求顺序传给 ORT，逐项按 `Session.OutputNames` 定位名称指针），不改变会话 I/O 契约；
  - `RunWithOptionsAndOutputs` 校验 session valid、`RunOptions` 归属/destroyed 与 `RunWithOptions` 一致，保留取消/`SetTerminate`/profiling 语义；`Run`/`RunWithOptions` 行为与历史等价（内部共享 `runWithRunOptionsAndOutputs`）。
- 测试：`ort/ort_typed_test.go` 新增 `TestTinyMultiOutputRunWithOutputs`，使用既有 `testdata/tiny_multi_output.onnx` 验证全量输出、乱序子集 `["D","C"]`、单输出 `["E"]`、带 `RunOptions` 子集，以及 nil/空/空名/未知/重复选择、nil/销毁/异引擎 RunOptions 的拒绝；`ort/negative_test.go` 补充 nil/销毁 Session 的 `RunWithOutputs` guard，并纳入 `TestSessionDestroyAndUnavailableSymbols`。

### 2.2 `vision/vlm`：默认 CPU mask 路径优化

- `createMaskSession`：CPU EP 下 `ExecutionModeParallel`（历史为 `ExecutionModeSequential`），仍保持 `GraphOptimizationLevelAll`、inter-op=1、`SetMemPattern(false)`、`SetCpuMemArena(false)` 与 manifest `cpu_mem_arena=false`/`cpu_mem_pattern=false` 强制检查。
- `mask.go`：`DecodeMasks` 的每个分块通过新增 `Engine.runSessionWithOutputs` 仅请求 `[]string{"mask_logits"}`；该函数复用 `runWithOptionsContext` 的取消 watcher 与 profiling 路径，取消错误仍为 `vlm: mask decode cancelled: %w`。`consumeMaskChunk` 契约不变（要求 `mask_logits` 存在，缺失时报 `vlm: mask decoder missing output "mask_logits"`）。
- 实测默认 CPU（RTX 4070 Ti 主机、ORT 1.32.0 CUDA13 DLL、fp16 模型、threads=8）：单对象 `7.9731788s`，parity `max_abs=7.45e-06 mean_abs=1.85e-08 iou@0.5=1.000000 gt_pos=19321 pred_pos=19321`（2e-3 gate 通过）；Q=3 `21.4182377s`。分块回归：full Q=3 `24.4116791s`、chunked(2) `21.8402182s`、part0 Q=2 `13.7329468s`、part1 Q=1 `7.470737s`，`full_vs_chunked_batch_context max_abs=0.21`（仅记录，容忍其语义差异），`chunked_vs_independent_chunks max_abs=0`（通过 2e-3 gate）。

### 2.3 `vision/vlm`：显式 `MaskDecodeProvider="cuda"` opt-in 与认证

- **配置**：`Config.MaskDecodeProvider`（JSON/API 字段，默认空）和常量 `MaskDecodeProviderCPU = "cpu"`、`MaskDecodeProviderCUDA = "cuda"`；`Validate` 拒绝其他值（`vlm: unknown MaskDecodeProvider %q`）与 `MaskDecodeProvider="cuda"` + `ExecutionCPUOnly`（`vlm: MaskDecodeProvider="cuda" is incompatible with ExecutionCPUOnly policy`）。默认/空/显式 `"cpu"` 走既有 CPU 会话；`setupCPU` 在要求 `"cuda"` 时 fail-closed 返回 `vlm: MaskDecodeProvider="cuda" requires CUDA execution provider`（`ExecutionAuto` 不会因此静默回退 CPU）。
- **会话创建**：`setupCUDA` 仅在 `"cuda"` 时把 `cudaDev` 追加到 FP32 mask decoder 会话（`AppendExecutionProviderV2(cudaDev, cudaProviderOptions())`），临时设置 `session.record_ep_graph_assignment_info=1` 与 `EnableProfiling(<tempdir>/mask)`；创建独立临时目录，`destroy()` 兜底清理；仍执行 `validateMaskSessionContract`。`ExecutionInfo.MaskProvider` 在 opt-in 成功建会话时上报 `"cuda"`，默认 `"cpu"`；`verifyStrictCUDA` 在 opt-in 下额外要求 mask 会话 I/O device 为 CUDA。
- **首次解码认证**：
  - `DecodeMasks` 在首个分块运行后、返回任何 mask 之前调用 `runtimeSessions.certifyMaskCUDA`；`EndProfiling()` 取得 profile 后调用 `certifyMaskDecoderCUDA` → `certifyMaskDecoderProfile`，然后清理临时目录；
  - 静态分配检查：必须存在 CUDA 节点；CPU 分配节点的 op_type 必须在元数据白名单内（`allowedMetadataCPUOpTypes` 为 mask 图显式补充 `Greater`/`Or`，保留 `Expand` 等）；未知 EP 拒绝；
  - profile 检查：至少一个 CUDA 执行节点；每个 CPU 执行节点按名字（去除 `_kernel_time` 后缀）匹配静态 CPU 分配且 op_type 一致；CPU 节点输入/输出仅允许 `int64/int32/uint8/bool` 元数据且元素总数 <=4096；**仅 mask 图**额外允许标量 `float`（形状 `[]` 或 1 元素，对应 `Cast_00105`/`Max` 等 shape guard），多元素 float 报 `CPU-assigned float tensor is not scalar`；其他 provider/类型/未知节点均拒绝；
  - 认证通过后缓存 `maskCertified=true`；失败缓存 sticky `maskCertErr`（`vlm: certified CUDA mask decoder validation failed: %w` 或 `vlm: end CUDA mask decoder profiling: %w`），后续 `DecodeMasks` 继续失败且不返回 mask；
  - 真实 CUDA opt-in 首次解码已成功通过认证（日志无 certification error）；CUDA golden `max_abs=0.00333` 在显式 opt-in 分支使用 manifest M6 阈值 5e-3 并通过（`mean_abs=2.74e-05`、`iou@0.5=0.999896`），默认 CPU golden 仍严格 2e-3 并 `max_abs=7.45e-06`。
- **测试接线**：`engine_real_test.go` 的 `realModelConfig` 读取测试环境 `RAVEN_VLM_MASK_PROVIDER`（仅测试接线，默认空）用于真实 CUDA 验证；`mask_golden_test.go` 的期望 provider 与 tolerance 按配置分支，CUDA 分支日志打印 `using manifest M6 probability tolerance 0.005`。
- **真实 GPU opt-in 测量**（`RAVEN_VLM_MASK_PROVIDER=cuda`、threads=8、fp16、strict EP）：
  - golden：单对象 `691.3667ms`，parity `max_abs=0.00333 mean_abs=2.74e-05 iou@0.5=0.999896 gt_pos=19321 pred_pos=19321`；Q=3 `1.0434572s`；测试总耗时 `5.54s`；
  - chunked：full Q=3 `1.3205963s`，chunked Q=3 chunk=2 `563.1051ms`，`full_vs_chunked max_abs=0.21`，part0 Q=2 `421.8017ms`，part1 Q=1 `314.5182ms`，`chunked_vs_independent_chunks max_abs=3.34e-06`（通过 2e-3 gate）；
  - high-Q Q=9 chunk=8：`27.9801742s`（首查询 Q=8 包含认证与首次大 Q CUDA 运行，第二块很快；虽显著慢于小 Q CUDA 测量，仍低于 Phase 14 CPU Q=9 的 `1m3.52s`，且结果顺序/尺寸/有限性检查通过）。

### 2.4 测试与契约覆盖

- `vision/vlm/mask_test.go` 新增：`TestMaskDecodeProviderConfigValidation`（默认/`cpu`/`cuda` 合法、未知与 CPUOnly 组合拒绝、`maskDecodeProvider` 归一化）、`TestValidateMaskMetadataTypeShapes`（mask 允许标量 float、decoder 拒绝 float、多元素 float 与超大/未知类型拒绝）、`TestCertifyMaskDecoderProfile`（纯函数覆盖有效 profile、空分配/无 CUDA 分配/空 profile 路径/无 CUDA 执行/未知 provider/禁用 CPU op 非标量 float/未知 CPU 节点/CPU op mismatch 与 nil session）、`TestMaskProviderForInfo`、`TestDestroyRemovesPendingMaskProfileDir`（临时目录清理与认证状态重置）。
- 既有 `TestMaskDecodeChunkRanges`、`TestMaskDecodeChunkSize`、`TestMaskDecodeThreads`、`TestConfigValidateRejectsNegativeMaskDecodeOptions` 与全部 mask decode 生命周期/错误契约测试保持通过。
- `gofmt -l`、`golangci-lint run ./ort ./vision/vlm/...`、`go test` 纯 Go/真实 ORT DLL 测试与 `go test -run '^$' ./...` 编译检查均在验证清单内执行（见 §4）。

## 3. 安全/口径与限制说明

- **默认行为不变**：不设置 `MaskDecodeProvider` 时仍为 CPU FP32；manifest `mask_decoder.precision=fp32`、`graph_contract_version=3`、manifest SHA `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188` 均未改变；Phase 16 的 `phase16_crossval.json`/`phase16_*` 运行证据不改写（其中记录 mask cpu/provider 是 Phase 16 时点真实状态）。
- **CUDA opt-in 不是默认推荐无条件路径**：它是混合 CPU/CUDA 执行，CPU 组件只承担 int64/bool/shape 标量元数据（认证强制）；首次解码多一次 profiling+认证开销，且 `max_abs=0.00333` 大于默认 CPU 2e-3 但位于 manifest M6 阈值内；使用方需显式设置并接受该数值口径。未称其满足 2e-3；未修改 M6 阈值或阈值版本。
- **未完成模型图/权重优化**：本阶段没有删除 `If_01905` 动态池化、没有缩小 `cnn_image_size`、没有重导出 ONNX 或做 INT8/QDQ；这些需要重新走 M6 golden/评测、更新 manifest 版本与 graph contract，不在本阶段范围。
- **未执行全量 mask 质量对照**：`tools/vlm_m16` 的 v3 协议仍只在本阶段未改动（保持 byte-identical）；`-mask-decode full` 全量 bench200/extra402/val602 及跨模型 mask 质量指标尚未运行，mask 质量证据仍仅 Phase 15 的 9 对 bench200 子集。完整运行若需使用本阶段 CUDA opt-in，应先在新版本工具链 v4 显式记录 provider/认证状态与数值口径（不得改写 v3）。
- **调查探针已全部恢复**：Phase 17 开始时的 `sessions.go`/`mask.go`/`mask_golden_test.go`/`ort/session.go` 探针备份未落盘为最终代码；最终行为由正式配置/认证测试覆盖。未留下临时测试目录或模型产物。

## 4. 验证

完整命令/输出见 `tools/vlm_m5/out/phase17_validation.log`（21 个验证步骤，`VALIDATION_FAIL=0`，已归一化 LF）与 `tools/vlm_m5/out/phase17_sha256sums.txt`；首轮落地真实测试日志另保存在临时目录（`phase17_cpu_default.log`、`phase17_gpu_default.log`、`phase17_cpu_chunk_parity.log`、`phase17_gpu_chunk_highq.log`，不提交到工作区）。验证脚本复跑了全部纯 Go/ORT/真实 CPU 与 CUDA opt-in 测试，计时存在正常运行间波动，parity 判据保持稳定：

- 纯 Go 单元/工具链测试：`CGO_ENABLED=0 go test -count=1 ./vision/vlm/... ./vision/tokenizer ./vision/wevisone ./vision/qwen3vl ./tools/vlm_m13/... ./tools/vlm_m15/... ./tools/vlm_m16/... ./ort` 全部 18 个包通过；`go test -count=1 -v` 覆盖新增 `ort`/`vision/vlm` 测试；
- 真实 ORT DLL：`RAVEN_ORT_LIB_PATH=.../onnxruntime.dll go test -count=1 ./ort` 全部通过（`TestTinyMultiOutputRunWithOutputs` 子测试输出子集 `[D C]`/`[E]`/`[C]`，nil/destroyed/foreign-engine/空/重复/未知输出拒绝通过）；
- 真实 CPU gating 测试（验证复跑）：`RAVEN_VLM_MASK_THREADS=8` 下 `TestRealMaskDecoderGoldenParity` 通过（2e-3 gate，单对象 `8.4655696s`，`max_abs=7.45e-06 mean_abs=1.85e-08 iou@0.5=1.000000`，Q=3 `22.3381833s`；首轮落地为 `7.9731788s`/`21.4182377s`）；`RAVEN_VLM_MASK_CHUNK_PARITY=1` 下 `TestRealMaskDecoderChunkedParity` 通过（full Q=3 `21.2099132s`、chunked `22.1328086s`、part0 `13.5503448s`、part1 `7.3623211s`，`full_vs_chunked max_abs=0.21`，`chunked_vs_independent max_abs=0`；首轮落地 full/chunked 为 `24.4116791s`/`21.8402182s`）；
- 真实 GPU opt-in gating 测试（验证复跑）：`RAVEN_VLM_MASK_PROVIDER=cuda RAVEN_VLM_MASK_THREADS=8` 下 `TestRealMaskDecoderGoldenParity` 通过（显式 5e-3 M6 分支，单对象 `601.9275ms`、Q=3 `987.0078ms`，`max_abs=0.00333 mean_abs=2.75e-05 iou@0.5=0.999896`；首轮落地为 `691.3667ms`/`1.0434572s`，`mean_abs=2.74e-05`）、`TestRealMaskDecoderChunkedParity` 通过（full Q=3 `1.3196954s`、chunked `557.295ms`、part0 `413.8539ms`、part1 `305.0696ms`，`chunked_vs_independent max_abs=5.6e-06`，首轮落地为 `3.34e-06`，均通过 2e-3 gate）、`TestRealMaskDecoderHighQChunkBoundary` 通过（Q=9 `29.9103939s`；首轮落地 `27.9801742s`）；
- `gofmt -l` 对 `ort`/`vision/vlm` 无输出；`golangci-lint run ./ort ./vision/vlm/...` 输出 `0 issues.`；
- `go vet ./...`、`go test -run '^$' ./...`、`go build ./...` 通过；manifest 哈希/graph contract 校验不变；`phase16`/`phase15`/`phase13` 历史工具树与核心证据选择性校验通过（详见 validation log）。

## 5. 下一阶段与未实施任务

（Phase 16 报告 §5 第 1 项已由本阶段以运行时优化 + 显式 CUDA opt-in 路径关闭；以下为剩余项，按优先级排列）

1. **全量 mask 质量对照（full 模式）**：在 v4（或独立显式 provider 协议的新版本工具树，避免改写 v1/v2/v3）中记录 mask provider/首次认证状态/数值口径，使用本阶段 CUDA opt-in 或 CPU 路径执行 `-mask-decode full` 对 bench200/extra402/val602 做全量 VLM-vs-YOLO 伪参考 mask 指标与耗时复测；当前证据仍仅 Phase 15 的 9 对子集，必须区分伪参考 mask 质量与真实标注 mask 质量。
2. **图级 mask decoder 优化与量化**：评估移除 `If_01905` 动态池化、缩小 `cnn_image_size`、算子/内存优化、INT8/QDQ 或 GPU 量化；任何 ONNX/权重/图契约变更都必须重新走 M6 golden/阈值与评测、更新 manifest 版本并保持回退路径；高 Q CUDA 首次运行成本（Q=9 实测 27.98 s）需单独 profiling 优化。
3. **真实标注数据集与能力签署（环境受限）**：中文 OCR、Referring、Counting、VQA/caption、mask/alpha 分割与抠图；依据真实计数/空目标数据重评 `RejectWholeImageBoxes`；计数拒识/重试策略；`manifest vlm.capabilities.tasks` 仍为 `detection/segmentation/ocr`，`ship.jpg` 49 幻觉框/300-token 截断未修复。
4. **Qwen3-VL-4B 全链路（阻塞：无 4B ONNX 导出）**：ONNX/manifest 导出、L1–L5 校验、Go CUDA strict-EP golden、VQA/caption 验收。
5. **高分辨率与多模态边界**：1280×1280+ 被 1216×1216 安全边界（`max_image_pixels=1478656`）在 vision 编码前拒绝，bench200/val602 依赖显式缩放到宽 1280；需要 vision encoder 峰值优化（1216×1216 peak GPU 11645 MiB）或新的显式 safety envelope + manifest 声明，并同步能力签署、预检与基准报告；多图/视频依赖同类优化与 manifest 声明。
6. **CUDA 量化复评**：QDQ/静态 INT8 或 CUDA MatMulNBits，在 2B/4B 上做任务指标对比与 manifest 变体签署（FP16 为 GPU 主线，INT8/INT4 为候选且保留回退）。
7. **正式任务 API 与 manifest 签署**：`TaskCount→count_box` 别名已有且 `BuildPrompt` 保持官方白名单；point/referring/counting 正式方法、结果 schema、`count_box` 签署需数据集/能力证据。
8. **评测工程化剩余项**：llama.cpp 同配置参考基线（当前无 `llama-cli`/`*.gguf`，阻塞）；预处理字节级严格一致；R12 profiling/EP 分配统计文档整理；磁盘清理（`../_vlm_m1/contract_v1_backup/`、`../_vlm_m1/kv_scatter_backup/`、`../_vlm_m0/wheels`、`../_vlm_m1/debug_graphs`/`debug_graphs_fp16`）；可选更多 YOLO 变体（yolo11/yolo26n/x）或额外分割模型，须复用同一 schema/门禁并保持 GT/缩放口径。
9. **健壮性/平台扩展**：`runtime_compat.platforms` 仅 `windows-x64`；`SessionOptions.ANEConversionHint` 非 Apple 平台覆盖/验证；跨 ORT DLL 构建（cuda12/cuda13）的 CUDA strict-EP golden 扩展（Phase 11 矩阵只覆盖 CPU-only fp16 正向与旧版本拒绝）；各模型预处理重复清理（`edgecrafter/utils.go` 旧 `imagenetMeans/Stds` 死代码、`ltdetr` 归一化多路径统一等）。
10. **仓库遗留 TODO 项**：`doc/todo.md` 第 2 项 `MaskThreshold` 迁入 `ModelConfig`（8 个层级 / 9 个文件，位于兄弟仓库 `../raven-go`）仍未实施。
11. **代码评审遗留项（`doc/code_review_report.md`）**：`edgecrafter/utils.go`、`rfdetr/utils.go` 重复预处理；早退路径 output value 泄漏（如 `yolo26/engine_pose.go:107-109`）；`vision/wevisone/engine.go` 缺少 `Destroy()`；GroundingDINO placeholder token IDs `int64(ch)+1000` 限制需在 README 说明。

## 6. 约束遵守与产物

- 未修改 `vendor/`、第三方 `include/` C 头文件、内置字体、模型、ONNX、权重、manifest、tokenizer JSON、M6 golden、`vision/wevisone` 生产代码、`vision/vlm/eval`、`tools/vlm_m13`/`vlm_m15`/`vlm_m16` 代码或其历史报告/门禁协议；`ort` 保持零 CGO，`vision/vlm/eval` 保持纯 Go。
- 新增/修改：`ort/session.go`、`ort/ort_typed_test.go`、`ort/negative_test.go`、`vision/vlm/config.go`、`vision/vlm/sessions.go`、`vision/vlm/mask.go`、`vision/vlm/engine.go`、`vision/vlm/vlm.go`、`vision/vlm/mask_test.go`、`vision/vlm/mask_golden_test.go`、`vision/vlm/engine_real_test.go`、ADR 0018、本报告、`phase17_validation.log`、`phase17_sha256sums.txt` 与历史文档状态注记（`doc/adr/README.md`、`doc/vlm_m5_report.md`、`doc/todo.md`、Phase 14/15/16 报告）；历史数值不改写。
- 新增文档 UTF-8 LF；既有 CRLF 文档按原行尾追加；工作区未留下临时测试目录；未创建 git commit。
- 真实运行证据为实际执行日志（见 §4 与报告附表）；未把探针/估算写成正式验证结果；默认 CPU 路径与 CUDA opt-in 的数值口径分别记录，不把 CUDA 结果冒充默认路径或真实标注 mask 质量。
## 7. Phase 18 状态注记（2026-12-30）

- **本报告 §5 第 1 项“全量 mask 质量对照（full 模式）”已由 Phase 18 关闭**：Phase 18 新增独立 v4 工具树 `tools/vlm_m18`（不改写 v1/v2/v3），显式记录 `mask_provider`（`cpu`/`cuda`）、首解码认证状态与明确的 CPU 2e-3 / CUDA M6 5e-3 数值口径；真实 GPU 以 CUDA opt-in 全量运行 examples + bench200 + extra402 + val602（`-mask-decode full -mask-chunk-size 1`，1,192 s、去重 1,332 masks、无 skip），`phase18_crossval.json` 通过绑定 manifest 的 v4 门禁，指标仍为 VLM-vs-YOLO 伪参考。另新增 `Engine.MaskCUDAcertified()` 无锁观测供报告记录 `mask_certified=true`；CPU 基线子集真实运行也通过门禁。
- **新增限制/后续**：混合 CUDA mask 会话在 Q>=6 出现严重超线性延迟、Q=16 触发 3 GiB 分配失败，因此全量运行使用 chunk=1；这不等价于官方 batch=16 上下文，且根因未修复，已列为 Phase 18 报告 §5 第 1 项（混合 CUDA 高 Q 根因与图级/量化优化）。其余未实施项见 Phase 18 报告 §5 与 ADR 0019。
