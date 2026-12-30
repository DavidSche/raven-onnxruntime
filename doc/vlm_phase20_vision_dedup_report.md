# Phase 20 报告：视觉预处理/ONNX 元数据共享化与 `wevisone.Destroy()` 补齐

- 日期：2026-12-30
- 前置：Phase 19（ADR 0020）CUDA mask 内存安全；Phase 18（ADR 0019）crossval v4 全量 mask 对照
- 阶段目标：承接 Phase 19 报告 §5 第 8 项“各模型预处理重复清理”及第 10 项代码评审遗留中的 `edgecrafter`/`rfdetr` 预处理重复、`vision/wevisone/engine.go` 缺少 `Destroy()`，完成共享内部包与单测补齐；保持现有模型输出字节级等价与全部历史 VLM 门禁不变。

## 1. 背景与关键限制

Phase 9/19 的既有约定要求预处理输出字节级严格一致，且 `vision/vlm/eval` 保持纯 Go、`ort` 零 CGO、`ort` 不依赖 `vision`。Phase 20 开始前的审计结论：

- `edgecrafter`、`ltdetr`、`rfdetr`、`dfine` 均内联了结构近似但细节不同的 ONNX protobuf 扫描器（读取 graph input dims、动态 batch、`rfdetr` 的 `resolution` metadata），维护成本高且容易分叉；
- `edgecrafter`、`ltdetr`、`rfdetr`、`dfine`、`groundingdino`、`groundedsam2` 各自实现方形 resize + normalize + CHW 填充；`groundingdino` 与 `groundedsam2` 的 `utils.go` 在重构前甚至逐字节相同；
- `vision/wevisone.Engine` 嵌入 `*vlm.Engine` 却没有显式 `Destroy()`，nil receiver 或 nil 内嵌指针调用会 panic；
- `doc/code_review_report.md` 早先报告的 `yolo26/engine_pose.go:107-109` output value 泄漏经复核已由既有 `defer ort.DestroyValues(outputValues)` 修复，本阶段不再改动，只把该不变量纳入检查。

**限制与不声称事项**：工作区没有 `edgecrafter`/`ltdetr`/`rfdetr`/`dfine`/`groundingdino`/`groundedsam2` 的可用 ONNX 模型与权重，因此本阶段没有对这些模型执行端到端真实推理复验；验证范围是共享函数的参考实现字节级 parity、ONNX 元数据解析单测、包装错误路径、纯 Go 编译与既有 VLM crossval 门禁回归。模型包中仍然存在的其他重复（tokenizer 文本编码流程、`imageParams`、`sigmoid`/`boxCxcywhToXyxy`/`resizeMask`、`colorGray255`）没有被本轮一并抽取，明确保留在 §5。

## 2. 已实施改动

### 2.1 新增 `vision/internal/onnxmeta`（仅标准库 `os`）

- `vision/internal/onnxmeta/onnxmeta.go`：最小分配友好的 protobuf wire 读取器，支持 `ModelProto.graph=7`、`metadata_props=14`、`GraphProto.input=11`、`ValueInfoProto.type=2`、`TypeProto.tensor_type=1`、`TypeProto.Tensor.shape=2`、`TensorShapeProto.dim=1`（`dim_value=1`/`dim_param=2`）；wire type 只处理 0/2/1/5，未知 wire type 停止并返回已解析部分；varint 最多读取 10 字节；截断/畸形输入不 panic。
- 对外 API：
  - `type InputInfo struct { Dims []int64; DynamicBatch bool }`
  - `ParseFile(path string) (InputInfo, error)` / `ParseInputInfo(data []byte) InputInfo`（首维符号维度置 `DynamicBatch=true`，符号维度值记为 `-1`，第一个 graph input 生效）
  - `ParseMetadataStringFromFile(path, key string) (string, bool)` / `ParseMetadataString(data []byte, key string) (string, bool)` / `ParseStringStringEntry(data []byte) (string, string, bool)`（保留原始字符串，重复 key 按 protobuf last-one-wins 语义）
- `vision/internal/onnxmeta/onnxmeta_test.go`：文件内手工构造 protobuf 的构建器与 6 组主测试（含静态维度、动态 batch/非 batch 维度、首 input 生效、缺失/截断不 panic、未知 wire type、metadata 多 key/保留空白/缺失/重复 last-one-wins/截断、`ParseFile`/`ParseMetadataStringFromFile`），共 17 个顶层测试与全部子测试，`-v` 全绿。

### 2.2 新增 `vision/preprocess_square.go`

- `type SquareResizeMode int`：`SquareResizeInterpolation`（使用 `PreprocessConfig.Interpolation` 的 `vision.Resize`）与 `SquareResizeTorchBilinear`（使用 torchvision 兼容双线性 `ResizeTorchBilinear`）。
- `PreprocessSquare(img image.Image, inputSize int, ppCfg PreprocessConfig, mode SquareResizeMode) ([]float32, int, int, error)`：返回 row-major CHW 数据与原始宽高；调用既有 `GetNormalizeParams` 与 `FillCHWFromImage`；错误为 `input image is nil`、`invalid input size: %d`、`failed to fill CHW data: %w`。
- `PreprocessSquareBatch(imgs []image.Image, inputSize int, ppCfg PreprocessConfig, mode SquareResizeMode) ([]float32, [][2]int, error)`：空 batch 返回 `nil, nil, nil`；索引 i 的 nil 图像报 `input image at index %d is nil`；单图填充错误包装 `failed to fill CHW data for image %d: %w`；原始宽高以 `[2]int{w, h}` 返回。
- `vision/preprocess_square_test.go`：镜像重构前每模型实现的参考函数，覆盖图像类型 `rgba`/`nrgba`/`gray`/`subimage` × 输入尺寸 `4`/`8` × 配置 `default`/`imagenet`/`custom`/`nearest` × 模式 `standard`/`torch_bilinear` 的逐元素与尺寸 parity 矩阵，以及 batch parity、默认选项（模式互异、输出长度）与全部错误路径；parity 测试重复 5 次通过。

### 2.3 模型包委托与测试

- `vision/edgecrafter/utils.go`：移除本地 protobuf 扫描与 normalize/resize 实现，`parseOnnxInputSizeAndDynamicBatch` 委托 `onnxmeta.ParseFile`（保留分辨率表/名称探测与默认 640 逻辑）；`preprocess`/`preprocessBatch` 委托 `vision.PreprocessSquare`/`PreprocessSquareBatch`（`SquareResizeInterpolation`）。新增 `utils_test.go` 覆盖名称命中、静态尺寸解析、缺失文件错误、wrapper nil/空 batch/索引错误。
- `vision/ltdetr/utils.go`：同模式委托 `onnxmeta.ParseFile` 与共享预处理（保留 `imageParams` 与 3 维/4 维高度选择逻辑）；新增 `utils_test.go` 覆盖静态尺寸、名称探测、未知名称回退 640、缺失文件、wrapper 错误。
- `vision/rfdetr/utils.go`：`parseOnnxMetadataResolution` 委托 `onnxmeta.ParseMetadataStringFromFile` + `TrimSpace`/`Atoi`；`parseStringStringEntry` 保留为 `onnxmeta.ParseStringStringEntry` 薄封装；输入尺寸委托 `onnxmeta.ParseFile`；`preprocess` 使用 `SquareResizeTorchBilinear`，`preprocessBatch` 同样使用 torch 模式（保持 torchvision `antialias=False` 语义）；既有测试全部通过。
- `vision/dfine/utils.go`：输入尺寸委托 `onnxmeta.ParseFile`；`preprocessBatch` 委托 `vision.PreprocessSquareBatch`（`SquareResizeInterpolation`）；既有测试全部通过。
- `vision/groundingdino/utils.go` 与 `vision/groundedsam2/utils.go`：移除重复的 normalize/resize/CHW 主体，`preprocessImage` 委托 `vision.PreprocessSquare`（`SquareResizeInterpolation`）并直接创建 `[1,3,inputSize,inputSize]` 张量；两包仍保留各自的 `imageParams` 与既有 tokenizer 流程（本轮未改 tokenizer）。
- 删除各模型包的本地 `onnxInputInfo`/`findOnnxInputInfo`/protobuf 扫描器及重复 normalize 代码；`imagenetMeans/Stds` 遗留常量为零；`ltdetr` 现统一走唯一共享归一化路径。

### 2.4 `wevisone.Engine.Destroy()` 与不变量复核

- `vision/wevisone/engine.go`：新增 `func (e *Engine) Destroy() error`，nil receiver 或 `e.Engine == nil` 时返回 nil，否则返回 `e.Engine.Destroy()`；可重复调用。
- `vision/wevisone/engine_destroy_test.go`：`TestEngineDestroyNilSafe` 覆盖 nil receiver、`&Engine{}`、`&Engine{Engine: &vlm.Engine{}}` 及二次调用幂等。
- 复核 `vision/yolo26/engine_pose.go`：早退路径已包含 `defer ort.DestroyValues(outputValues)`，原有泄漏问题不存在，检查脚本固定该字符串不变量，不再做功能改动。
- 复核 `vision/groundingdino/engine.go` 与 `vision/groundedsam2/engine.go`：两者继续使用 `vision/tokenizer.AcquireOrPlaceholder`，本轮不抽取各自 `runTextEncoder`；placeholder 字符 ID 限制（`int64(ch)+1000`）仍需 README 明确说明。

## 3. 验证

完整命令与输出见 `tools/vlm_m5/out/phase20_validation.log`（LF 归一化，`VALIDATION_FAIL=0`），哈希见 `tools/vlm_m5/out/phase20_sha256sums.txt`。验证覆盖：

- **格式/静态/构建**：`gofmt -l` 对全部新增/修改 Go 文件无输出；`go vet ./vision/... ./ort/... ./tools/vlm_m13/... ./tools/vlm_m15/... ./tools/vlm_m16/... ./tools/vlm_m18/...` 通过；`golangci-lint run` 输出 `0 issues.`；`go build ./...` 通过。
- **新增/修改包纯 Go 测试**：`go test -count=5 -run 'TestPreprocessSquareParity$|TestPreprocessSquareBatchParity$|TestPreprocessSquareDefaultOptions$|TestPreprocessSquareErrors$' ./vision` 通过；`go test -count=1 -v ./vision/internal/onnxmeta` 17 个顶层测试及子测试全通过；`go test -count=1 -v ./vision/edgecrafter ./vision/ltdetr ./vision/rfdetr ./vision/dfine` 全通过；`go test -count=1 -v ./vision/wevisone -run 'TestEngineDestroyNilSafe'` 通过；`go test -count=1 ./vision/... ./ort/... ./tools/vlm_m13/... ./tools/vlm_m15/... ./tools/vlm_m16/... ./tools/vlm_m18/...` 所有包 `ok`。
- **分层/依赖不变量**：`go list` 确认 `vision/internal/onnxmeta` 仅导入 `os`；`vision` 不反向导入 `vision/...` 子包；`vision/wevisone` 不导入 `vision/qwen3vl`；`ort` 不导入 `vision`；protobuf 扫描器定义仅存在于 `vision/internal/onnxmeta/onnxmeta.go`；四个模型包不再直接读取 ONNX 文件或调用 `FillCHWFromImage`/`GetNormalizeParams`；`groundingdino`/`groundedsam2` 委托共享预处理并继续调用 `AcquireOrPlaceholder`；`rfdetr` 保留 `SquareResizeTorchBilinear` 与 metadata 解析；`wevisone.Engine.Destroy` 与 `yolo26` `DestroyValues` 不变量存在。
- **门禁回归**：`m18` 主报告与 CPU 子集、`m16`、`m15`、`m13` 的 `crossvalcheck` 全部通过；`phase18_checks.py all`、`phase19_checks.py` 文档/工作区不变量通过；`phase16`/`phase17`/`phase18` 历史 `sha256sum -c` 选择性校验通过（仅排除后续阶段已编辑的目标文件与文档，不重写历史快照）；`phase18_crossval.json`、`phase18_crossval_cpu_subset.json`、`phase18_run.log` 哈希再次核对。
- **模型不变量**：manifest SHA-256 `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`、`graph_contract_version=3`、`vlm.mask_decoder.precision=fp32` 未变；未改写 `tools/vlm_m13`/`vlm_m15`/`vlm_m16`/`vlm_m18` 树或 Phase 13/15/16/18 历史报告/数值。
- **卫生**：无 `zz_phase19_probe_test.go`/`zz_phase18_probe_test.go`，无残留 `raven-vlm-mask-profile-*` 目录；未创建 git commit。

关键限制：

- 未运行 `edgecrafter`/`ltdetr`/`rfdetr`/`dfine`/`groundingdino`/`groundedsam2` 的真实 ONNX 推理（无模型资产）；共享实现与参考实现的字节级 parity 只覆盖图像类型、尺寸、配置与两种 resize 模式的组合测试，不等价于对每个模型真实权重的端到端数值复验。
- `PreprocessSquare` 对 `groundingdino`/`groundedsam2` 的 nil 图像新增了显式错误返回（历史 wrapper 会解引用 panic），此为错误处理改进；非 nil 路径保持原输出。
- 历史 `phaseN_sha256sums.txt` 是各阶段快照：Phase 20 修改了 7 个历史被哈希文件中的部分（`edgecrafter/ltdetr/rfdetr/dfine/groundingdino/groundedsam2/utils.go`、`wevisone/engine.go`），因此旧快照对这些路径的漂移是预期的；本阶段通过选择性校验验证未修改产品代码与证据文件。

## 4. 已关闭与未变更项

- **关闭项**：Phase 19 报告 §5 第 8 项的预处理重复清理（`edgecrafter`/`ltdetr`/`rfdetr`/`dfine`/`groundingdino`/`groundedsam2` 方形预处理统一共享、ONNX 元数据扫描统一 internal 包）；第 10 项中 `edgecrafter`/`rfdetr` 重复预处理与 `vision/wevisone/engine.go` 缺少 `Destroy()`；复核并固定 `yolo26/engine_pose.go` 早退路径 output value 已释放不变量。
- **未变更**：所有 ONNX 模型/权重/图、`manifest.json`、`graph_contract_version`、M6 golden/阈值、`vision/vlm` 运行时与 mask 逻辑、tokenizer JSON、`vendor/`、第三方 `include/` 头文件、`tools/vlm_m13`/`vlm_m15`/`vlm_m16`/`vlm_m18` 代码与历史 artifacts、默认 VLM CPU/CUDA 行为。

## 5. 下一阶段与未实施任务

（继承 Phase 19 报告 §5，扣除本阶段已关闭的预处理共享化与 `wevisone.Destroy()`；优先级保持不变）

1. **混合 CUDA mask decoder 图级/模型级优化与 chunk 语义边界**：评估移除 `If_01905` 动态池化、缩小 `cnn_image_size`、高分辨率 refine 图内分块/融合、INT8/QDQ/GPU 量化；任何 ONNX/权重/图契约变更必须重新走 M6 golden/阈值与完整评测，更新 manifest 版本/图契约并保留回退路径；评估 chunk=1/小 chunk 与官方 batch=16 的 mask 语义/质量差异并给出可接受的固定 chunk 语义与性能边界。
2. **真实标注数据集与能力签署**：中文 OCR、Referring、Counting、VQA/caption、人工标注 mask/alpha 分割；重评 `RejectWholeImageBoxes`；计数拒识/重试策略；`manifest vlm.capabilities.tasks` 仍为 `detection/segmentation/ocr`；`ship.jpg` 49 幻觉框/300-token 截断未修复。
3. **Qwen3-VL-4B 全链路（阻塞：无 4B ONNX 导出）**：导出、manifest、L1–L5 校验、Go CUDA strict-EP golden、VQA/caption 验收。
4. **高分辨率与多模态边界**：1216×1216 安全边界（`max_image_pixels=1478656`）在 vision 编码前拒绝 1280×1280+；峰值 GPU 显存与多图/视频支持需要 vision encoder 优化或新的显式 safety envelope + manifest 声明，并同步能力签署、预检与基准报告。
5. **CUDA 量化复评**：QDQ/静态 INT8 或 CUDA MatMulNBits，在 2B/4B 上做任务指标对比与 manifest 变体签署，保留 FP16 回退。
6. **正式任务 API 与 manifest 签署**：point/referring/counting 正式方法、结果 schema、`count_box` 签署需数据集/能力证据。
7. **评测工程化剩余项**：llama.cpp 同配置参考基线（无 `llama-cli`/`*.gguf`，阻塞）；**端到端**预处理字节级严格一致复验（本阶段仅完成共享方形预处理的单元级 parity）；R12 profiling/EP 分配统计文档整理；磁盘清理（`../_vlm_m1/contract_v1_backup/`、`../_vlm_m1/kv_scatter_backup/`、`../_vlm_m0/wheels`、`../_vlm_m1/debug_graphs`/`debug_graphs_fp16`）；更多 YOLO 变体/额外分割模型（复用同一 schema/门禁并保持 GT/缩放口径）。
8. **健壮性/平台扩展与剩余重复清理**：`runtime_compat.platforms` 仅 `windows-x64`；`SessionOptions.ANEConversionHint` 非 Apple 平台覆盖/验证；跨 ORT DLL 构建（cuda12/cuda13）的 CUDA strict-EP golden 扩展；继续清理仍未抽取的跨包重复：`edgecrafter`/`ltdetr`/`rfdetr`/`dfine`/`groundingdino`/`groundedsam2` 中 `sigmoid`、`boxCxcywhToXyxy`、`resizeMask`、`imageParams`、`colorGray255` 及模型分辨率表/探测包装；GroundingDINO/Grounded-SAM2 的 tokenizer 文本编码与 `runTextEncoder` 抽取；为 `groundingdino`/`groundedsam2` 的 `preprocessImage` 补齐单元测试；模型包真实 ONNX 推理回归（待模型资产）。
9. **仓库遗留 TODO 项**：`doc/todo.md` 第 2 项 `MaskThreshold` 迁入 `ModelConfig`（兄弟仓库 `../raven-go`，8 个层级 / 9 个文件）仍未实施。
10. **代码评审遗留项**：GroundingDINO placeholder token IDs `int64(ch)+1000` 限制仍需在 README 明确记录（并补 `runTextEncoder` 共享化）；`yolo26/engine_pose.go` 早退泄漏已复核修复；`edgecrafter`/`rfdetr` 预处理重复与 `wevisone.Destroy()` 已在本阶段关闭。

## 6. 约束遵守与产物

- 未修改 `vendor/`、第三方 `include/` C 头文件、内置字体、模型、ONNX 图、权重、manifest、tokenizer JSON、M6 golden/阈值、`vision/vlm` 运行时、`vision/vlm/eval`、历史 crossval 树与报告；`ort` 保持零 CGO，`vision/vlm/eval` 保持纯 Go。
- 新增文件：`vision/internal/onnxmeta/{onnxmeta.go,onnxmeta_test.go}`、`vision/preprocess_square.go`、`vision/preprocess_square_test.go`、`vision/edgecrafter/utils_test.go`、`vision/ltdetr/utils_test.go`、`vision/wevisone/engine_destroy_test.go`；修改文件：`vision/{edgecrafter,ltdetr,rfdetr,dfine,groundingdino,groundedsam2}/utils.go`、`vision/wevisone/engine.go`；文档与证据：ADR 0021、本报告、状态注记（`doc/adr/README.md`、`doc/todo.md`、`doc/vlm_m5_report.md`、`doc/vlm_phase19_cuda_mask_memory_safety_report.md`）、`tools/vlm_m5/out/phase20_validation.log`、`tools/vlm_m5/out/phase20_sha256sums.txt`。
- 新文档 UTF-8 LF；既有 CRLF 文档按原行尾追加；未创建 git commit；工作区无临时探针/性能目录。
- 真实证据只来自实际运行的纯 Go 测试/静态检查/门禁；未伪造任何真实模型推理结果或历史报告数值；未声称无模型资产的模型包已完成端到端验证。


## 7. Phase 21 状态注记（2026-12-30）

- 本报告 §5 第 8 项中 GroundingDINO/Grounded-SAM2 tokenizer 文本编码与 `runTextEncoder` 抽取、`preprocessImage` 单元测试，以及第 10 项 placeholder token IDs README 说明已由 Phase 21 关闭；新增内部 `vision/internal/gdinotext` 与 `tokenizer.Bundle.TextEncoderInputs()`，两个引擎 `Destroy()` 增加 nil-receiver 防护。
- **更正**：本报告 §3 关于“六个包无模型资产”的表述只对 `groundingdino`/`groundedsam2` 成立；`models/` 实际存在 edgecrafter/ltdetr/rfdetr/dfine 的 8 个 ONNX 资产，Phase 21 已用 `tools/vlm_m21/visionreg` + `visionregcheck` 完成 11 个真实 CPU 回归 case（含 LTDETR batch 边界 bug 修复），证据见 `tools/vlm_m5/out/phase21_vision_regression.json`、`phase21_validation.log` 与 ADR 0022。
- 未修改本报告历史数值/结论；剩余任务见 `doc/vlm_phase21_vision_dedup_regression_report.md` §5。
