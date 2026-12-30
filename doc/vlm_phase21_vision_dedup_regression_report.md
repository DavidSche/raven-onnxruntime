# Phase 21 报告：GroundingDINO/Grounded-SAM2 文本输入共享、Destroy 幂等与视觉模型真实推理回归

- 日期：2026-12-30
- 范围：Phase 20 后续任务（代码去重、错误/生命周期补齐、真实 ONNX 推理回归与门禁）
- 关联 ADR：`doc/adr/0022-gdino-text-encoder-shared-and-vision-regression.md`

## 1. 背景与阶段目标

Phase 20 完成了六个视觉模型包的方形预处理共享、ONNX 元数据扫描统一以及
`vision/wevisone.Engine.Destroy()`，但留下四项紧密相关的缺口：

1. `vision/groundingdino` 与 `vision/groundedsam2` 仍各自直接调用
   `tokenizer.AcquireOrPlaceholder` 并重复构造相同的五键文本编码器输入映射；
2. 两者的 `Destroy()` 缺少 nil-receiver 防护、销毁后未清空字段（Grounded-SAM-2 幂等语义
   未测试），且缺少 `preprocessImage` wrapper 单测；
3. `vision/preprocess_square_test.go` 只有合成图 parity，未覆盖 `examples/` 中的真实图片；
4. Phase 20 未对 `models/` 中实际存在的 edgecrafter/ltdetr/rfdetr/dfine ONNX 资产做真实
   端到端推理回归，且 Phase 20 报告“六个包均无模型资产”的说法需要更正：`models/` 具备前四个
   包的 ONNX 资产，仅 `groundingdino` 与 `groundedsam2` 仍缺模型资产。

本阶段在不改模型/图/权重/manifest/M6 阈值/VLM 运行时的前提下补齐上述缺口，并用真实
ONNX 推理验证预处理与元数据重构后的端到端行为。

## 2. 实施内容

### 2.1 共享文本编码器输入准备

- 新增内部包 `vision/internal/gdinotext/textencoder.go`：
  - `PrepareInputs(session, captions, maxTextLen, component, modelPath)` 统一调用
    `tokenizer.AcquireOrPlaceholder`；
  - placeholder 回退时输出显式告警日志（组件名由调用方传入：`groundingdino` /
    `groundedsam2`），不再由两个模型包各自实现；
  - 返回 `(*Bundle).TextEncoderInputs()` 与 `Bundle.Destroy`；
  - tokenizer 错误保持未包装返回，调用方保留既有错误前缀：
    `tokenization failed: %w`（GroundingDINO）与 `tokenize captions failed: %w`
    （Grounded-SAM-2）。
- `vision/tokenizer/tokenizer.go` 新增 `func (b *Bundle) TextEncoderInputs() map[string]*ort.Value`：
  - nil `*Bundle` 返回 nil；
  - 非 nil 返回恰好五个键：`input_ids`、`attention_mask`、`token_type_ids`、
    `text_self_attention_masks`、`position_ids`；
  - 文档明确 value 仅在 Bundle 存活期间有效，`Destroy()` 后不可再用。
- 新增测试 `vision/internal/gdinotext/textencoder_test.go`：
  - `TestPrepareInputsReturnsTokenizerErrorUnwrapped` 验证非法 `maxTextLen=0` 时错误原样
    返回且 inputs/cleanup 均为 nil；
  - `TestBundleTextEncoderInputs` 验证 nil Bundle 与五键映射。

### 2.2 `Destroy()` nil 安全与幂等加固

- `vision/groundingdino/engine.go`：`DetEngine.Destroy()` 增加 `if e == nil { return }`，
  逐个销毁 `imageEncoder`/`textEncoder`/`detector` 后置 nil。
- `vision/groundedsam2/engine.go`：`SegEngine.Destroy()` 增加 `if e == nil { return }`
  （字段已置 nil，重复销毁幂等）。
- 新增 `vision/groundingdino/engine_destroy_test.go` 与
  `vision/groundedsam2/engine_destroy_test.go`，覆盖 nil 接收者与空结构体两次 Destroy。

### 2.3 预处理 wrapper 与真实图片 parity 单测

- `vision/preprocess_square_test.go` 新增 `TestPreprocessSquareRealImagesParity`：对
  `examples/test.png`、`examples/ship.jpg`、`examples/person.jpg`（缺失时显式 skip）分别
  验证 `SquareResizeInterpolation` 与 `SquareResizeTorchBilinear` 在 `inputSize=160` 下与
  参考实现逐元素一致，并校验返回的源尺寸 `(gotW, gotH)`。
- 新增 `vision/groundingdino/preprocess_image_test.go` 与
  `vision/groundedsam2/preprocess_image_test.go`：使用 `ort/testdata/tiny_add.onnx` 建立测试
  会话，验证 `preprocessImage` 的张量形状 `[1,3,8,8]`、`origW=13/origH=7`、数据与
  `vision.PreprocessSquare(..., SquareResizeInterpolation)` 完全一致，以及 nil 图/非法输入
  尺寸错误（`RAVEN_ORT_LIB_PATH` 未设置时 skip）。

### 2.4 LTDETR 批处理标签边界缺陷修复

真实回归首次运行时 `ltdetr_det_batch` 出现 `batch_single_parity=false`，但框与分数的最大
差值均为 0；调试定位发现最后一个 batch 槽位的标签切片被旧条件
`len(labelsData) > (i+1)*labelStride`（严格大于）漏掉，导致 `classID=-1`。

- `vision/ltdetr/engine_det.go` 提取 `splitLabelsByBatch(labelsData, batchSize, labelStride)`，
  使用 `start >= len` 与 `end > len` 的安全边界；完整二维 `[batch, numDetections]` 标签
  数组的最后一个槽位现在能正确切出，缺失/过短输入仍保留 nil 回退 `classID=-1` 的既有语义。
- 新增 `vision/ltdetr/engine_det_test.go`：
  - `TestSplitLabelsByBatchIncludesFinalSlot` 验证 `[1,2,3,8,8,8]` 两槽位（含历史回归的
    最后槽位）完整返回；
  - `TestSplitLabelsByBatchPartialAndMissing` 覆盖 nil、过短、截断第二槽位与零 stride。

### 2.5 真实视觉模型回归工具与门禁

- 新增 `tools/vlm_m21/visionreg/main.go`（schema `m21-vision-regression-v1`）：
  - 参数：`-models`（默认 `models`）、`-examples`（默认 `examples`）、`-ort-lib`（默认
    `RAVEN_ORT_LIB_PATH`）、`-out`（默认 `tools/vlm_m5/out/phase21_vision_regression.json`）；
    缺 ORT 库路径 exit 2；
  - 11 个固定 case 覆盖 edgecrafter det/seg、ltdetr det single/batch、rfdetr det
    single/batch、rfdetr seg、dfine det single/batch、dfine_seg det/seg，均在
    `examples/test.png` 上执行；
  - 每个 case 记录模型/图像/预处理/预处理参考/输出 SHA-256、模型字节数、输入尺寸与动态
    batch 图契约、resize 模式、源尺寸、预测数、mask 数/像素数、预测耗时及 batch 对单图
    的框/分数/mask 一致性；
  - 因 Go internal 包规则 `tools/...` 不能导入 `vision/internal/onnxmeta`，工具内用固定
    `caseShape` 表记录图元数据约定（edgecrafter/ltdetr/dfine 为 640 动态 batch，rfdetr det
    为 384 静态 batch、seg 为 312 静态 batch，resize 模式与 Phase 20 一致）；
  - 显式 `known_limitations` 记录两条不可批处理真实图限制：
    - `edgecrafter PredictBatch` 未纳入：`ecdet_s.onnx` batch=2 在 `gemm_input_reshape`
      失败（input `[2,1601,768]` vs requested `[1601,768]`）；
    - `dfine_seg PredictBatch` 未纳入：`dfine_seg_s_1x3x640x640.onnx` batch=2 在
      `/model/decoder/GatherElements` 索引 2 越界失败。
- 新增 `tools/vlm_m21/visionregcheck/`（纯 Go，仅标准库）：
  - 校验 schema/tool/时间戳/根路径/`known_limitations` 数量与关键内容；
  - 校验 11 个 case 的包/任务/模式/输入尺寸/动态 batch/resize 模式/模型后缀/摘要格式/
    模型字节下限/源图尺寸；
  - 强制 `preprocess_sha256 == preprocess_reference_sha256`；
  - 校验 det/seg 字段一致性与预测数 > 0；batch case 要求 `batch_size=2`、
    `batch_single_parity=true`、框差 0..1 px、分数差 <=1e-4、mask 不一致率 <=0.01；
  - 单测覆盖合法报告与 28 项变异（schema/tool/计数/重复/输入尺寸/resize/摘要/预处理/
    字段一致性/batch 容差等），全部拒绝。
- RF-DETR 的 `rf-detr-nano.onnx` 图输入固定 `[1,3,384,384]`，其 `PredictBatch` 走引擎既有
  的逐图回退路径（运行日志有显式告警），本报告只将其作为单图等价性检查，不声称真正
  动态 batch 加速；LTDETR 与 D-FINE 的 batch case 为真实批处理路径。

### 2.6 占位 tokenizer 文档

- `readme.md` 与 `readme_zh.md` 更新 GroundingDINO/Grounded-SAM2 fallback tokenizer 说明：
  每个 caption 字符映射为占位 token ID `int64(rune) + 1000`（位于 CLS `101` 与 SEP `102`
  之间），不是 BERT 词表 ID，不能当作有语义 token；补充 `AcquireOrPlaceholder` 优先缓存并
  在回退时告警、`LoadCachedOnly` 缺失缓存直接报错的显式策略说明。

### 2.7 Phase 20 资产说法更正

Phase 20 报告 §3 称“六模型均无模型资产”；Phase 21 实测 `models/` 存在
`edgecrafter`（ecdet_s/ecseg_s）、`ltdetr`（dinov3_vits16-ltdetr-coco）、`rfdetr`
（rf-detr-nano/rf-detr-seg-nano）、`dfine`（dfine_n_coco/dfine_s_1x3x640x640/
dfine_seg_s_1x3x640x640）共 8 个 ONNX 文件（`groundingdino`/`groundedsam2` 仍无模型资产）。
Phase 20 的结论仅对后两个包成立，本报告已更正。

## 3. 验证结果与证据

### 3.1 真实 ONNX 回归（`phase21_vision_regression.json`）

产物：`tools/vlm_m5/out/phase21_vision_regression.json`，13,128 字节，SHA-256
`110dcc252afdb57007e0d0ec1b0f32ff2ac261a7872e93f977d91d2abb416d6a`，生成时间
`2026-12-30T07:59:43Z`（本地 15:59），ORT 1.32.0 CPU 会话（RTX 4070 Ti 机器上的
`onnxruntime-win-x64-gpu_cuda13-1.32.0/lib/onnxruntime.dll`，`UseCuda=false`）。全部 11 个
case 的 `preprocess_sha256 == preprocess_reference_sha256` 均为 true。

| case | 模型 | 输入 | 预测/掩码/掩码像素 | 预测 ms（本次） | 批处理一致性 |
|---|---|---|---:|---:|---|
| edgecrafter_det_single | ecdet_s.onnx | 640, dynamic | 1 / 0 / 0 | 381.79 | - |
| edgecrafter_seg_single | ecseg_s.onnx | 640, dynamic | 1 / 1 / 338,993 | 514.66 | - |
| ltdetr_det_single | dinov3_vits16-ltdetr-coco.onnx | 640, dynamic | 2 / 0 / 0 | 1,004.29 | - |
| ltdetr_det_batch | dinov3_vits16-ltdetr-coco.onnx | 640, dynamic | 36 / 0 / 0 | 2,175.58 | parity=true, 框差 0, 分数差 0, mask 0 |
| rfdetr_det_single | rf-detr-nano.onnx | 384, static | 1 / 0 / 0 | 92.05 | - |
| rfdetr_det_batch | rf-detr-nano.onnx | 384, static | 1 / 0 / 0 | 160.51 | parity=true（顺序回退路径）, 框差 0, 分数差 0 |
| rfdetr_seg_single | rf-detr-seg-nano.onnx | 312, static | 1 / 1 / 337,286 | 130.39 | - |
| dfine_det_single | dfine_n_coco.onnx | 640, dynamic | 2 / 0 / 0 | 94.99 | - |
| dfine_det_batch | dfine_n_coco.onnx | 640, dynamic | 13 / 0 / 0 | 191.76 | parity=true, 框差 0, 分数差 7.152557373046875e-07 |
| dfine_segdet_single | dfine_s_1x3x640x640.onnx | 640, dynamic | 1 / 0 / 0 | 167.13 | - |
| dfine_seg_single | dfine_seg_s_1x3x640x640.onnx | 640, dynamic | 1 / 1 / 356,030 | 335.13 | - |

说明：预测耗时只是本次 CPU 测量，不作性能承诺；模型 SHA-256 与大小均已写入报告并由门禁
校验结构。LTDETR 修复前曾出现 `batch_single_parity=false`（slot 1 的 classID=-1），修复后
单/批一致且框与分数差均为 0。

### 3.2 门禁与单元测试

- `go run ./tools/vlm_m21/visionregcheck tools/vlm_m5/out/phase21_vision_regression.json`
  → `OK ... schema=m21-vision-regression-v1 cases=11`，`passed=1 failed=0`。
- `go test ./tools/vlm_m21/... -count=1 -v` 通过：`visionregcheck` 合法报告 + 28 个变异
  拒绝用例全绿；`visionreg` 可编译。
- `go test -count=1 ./vision ./vision/tokenizer ./vision/internal/gdinotext ./vision/groundingdino ./vision/groundedsam2 ./vision/ltdetr ./vision/edgecrafter ./vision/rfdetr ./vision/dfine ./vision/wevisone` 通过（真实预处理图片 parity、wrapper 形状/错误、Destroy nil/幂等、tokenizer 共享输入、LTDETR 边界切换必测用例均包含）。
- `gofmt`（显式 Phase 21 文件列表）无输出；`go vet` 通过；`golangci-lint run` 为
  `0 issues.`；`go build ./...` 通过。
- 完整验证日志：`tools/vlm_m5/out/phase21_validation.log`（30 个验证段落，`VALIDATION_FAIL=0`），
  哈希清单 `tools/vlm_m5/out/phase21_sha256sums.txt`。

### 3.3 不变性

- `models/vlm/wevisone-vl-2b-onnx/manifest.json` SHA-256 保持
  `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`，
  `graph_contract_version=3`，`vlm.mask_decoder.precision=fp32`。
- 未修改 ONNX 图/权重、`vision/vlm` 运行时与 mask 逻辑、M6 golden/阈值、历史
  `tools/vlm_m13/m15/m16/m18` 树与报告。
- 导入边界保持：`vision/internal/gdinotext` 仅依赖 `ort`、`ort/ortlog`、
  `vision/tokenizer`；`vision/wevisone` 不导入 `vision/qwen3vl`；`ort` 不导入 `vision`；
  `tools/vlm_m21` 不导入 `vision/internal/*`。

## 4. 已关闭与未变更项

- **关闭项**：
  - Phase 20 报告 §5 第 8 项中 GroundingDINO/Grounded-SAM2 的 tokenizer 文本编码与
    `runTextEncoder` 抽取、`preprocessImage` 单元测试；第 7 项中“端到端预处理字节级一致
    复验”的视觉模型包真实 ONNX 推理部分已补齐（仍不是 VLM 全链路端到端）；
  - Phase 20 报告 §5 第 10 项中 GroundingDINO placeholder token IDs `int64(ch)+1000`
    的 README 说明，以及 GroundingDINO/Grounded-SAM2 tokenization 抽取；
  - 新发现并修复 LTDETR batch 最后槽位标签被丢弃的边界 bug（新增单测）；
  - 更正 Phase 20 关于“六模型无资产”的表述：四个模型包有 ONNX 资产并已完成真实 CPU 回归。
- **未变更**：模型/图/权重/manifest/图契约、VLM 运行时/mask 逻辑、M6 阈值与 golden、
  历史 crossval 树与报告、`vendor/`、第三方 `include/` 头文件、默认 CI 行为；未创建 git commit。

## 5. 下一阶段与未实施任务

（继承 Phase 20 报告 §5，按本阶段关闭项扣减；优先级保持不变）

1. **混合 CUDA mask decoder 图级/模型级优化与 chunk 语义边界**：移除/重构 `If_01905`
   动态池化、缩小 `cnn_image_size`、高分辨率 refine 图内分块/融合、INT8/QDQ/GPU 量化；
   任何 ONNX/权重/图契约变更必须重新走 M6 golden/阈值与完整评测、更新 manifest 版本/图
   契约并保留回退路径；评估 chunk=1/小 chunk 与官方 batch=16 的 mask 语义/质量差异并给出
   可接受的固定 chunk 语义与性能边界。
2. **真实标注数据集与能力签署**：中文 OCR、Referring、Counting、VQA/caption、人工标注
   mask/alpha 分割；重评 `RejectWholeImageBoxes`；计数拒识/重试策略；
   `manifest vlm.capabilities.tasks` 仍为 `detection/segmentation/ocr`；`ship.jpg` 49
   幻觉框/300-token 截断未修复。
3. **Qwen3-VL-4B 全链路（阻塞：无 4B ONNX 导出）**：导出、manifest、L1–L5 校验、Go CUDA
   strict-EP golden、VQA/caption 验收。
4. **高分辨率与多模态边界**：1216×1216 安全边界（`max_image_pixels=1478656`）在 vision
   编码前拒绝 1280×1280+；峰值 GPU 显存与多图/视频支持需要 vision encoder 优化或新的显式
   safety envelope + manifest 声明，并同步能力签署、预检与基准报告。
5. **CUDA 量化复评**：QDQ/静态 INT8 或 CUDA MatMulNBits，在 2B/4B 上做任务指标对比与
   manifest 变体签署，保留 FP16 回退。
6. **正式任务 API 与 manifest 签署**：point/referring/counting 正式方法、结果 schema、
   `count_box` 签署需数据集/能力证据。
7. **评测工程化剩余项**：llama.cpp 同配置参考基线（无 `llama-cli`/`*.gguf`，阻塞）；
   VLM 全链路端到端预处理字节级严格一致复验；R12 profiling/EP 分配统计文档整理；磁盘清理
   （`../_vlm_m1/contract_v1_backup/`、`../_vlm_m1/kv_scatter_backup/`、`../_vlm_m0/wheels`、
   `../_vlm_m1/debug_graphs`/`debug_graphs_fp16`）；更多 YOLO 变体/额外分割模型（复用同一
   schema/门禁并保持 GT/缩放口径）。
8. **健壮性/平台扩展与剩余跨包重复清理**：`runtime_compat.platforms` 仅 `windows-x64`；
   `SessionOptions.ANEConversionHint` 非 Apple 平台覆盖/验证；跨 ORT DLL 构建
   （cuda12/cuda13）的 CUDA strict-EP golden 扩展；剩余去重：`imageParams`、
   `sigmoid`、`boxCxcywhToXyxy`、`resizeMask`、`colorGray255`、模型分辨率表
   （`ecModelResolutions`/`ltdetrModelResolutions`/`rfdetrModelResolutions`）与
   `detectInputSize*` 包装；真实图 batch 限制：edgecrafter `PredictBatch` 在
   `gemm_input_reshape` 失败、dfine_seg `PredictBatch` 在 `GatherElements` 失败
   （见本报告 `known_limitations`，需模型导出/图修复，不可静默绕过）；为
   `groundingdino`/`groundedsam2` 补齐模型资产后的真实推理回归。
9. **仓库遗留 TODO 项**：`doc/todo.md` 第 2 项 `MaskThreshold` 迁入 `ModelConfig`（兄弟
   仓库 `../raven-go`，8 个层级 / 9 个文件）仍未实施。
10. **代码评审遗留项**：`doc/code_review_report.md` 中重复预处理、`wevisone.Destroy()`、
    `yolo26/engine_pose.go` 早退泄漏、GroundingDINO/Grounded-SAM2 tokenization 抽取与
    placeholder token IDs README 说明均已关闭；仍需持续关注其未列出的模型资产/质量类项。

## 6. 约束遵守与产物

- 未修改 `vendor/`、第三方 `include/` C 头文件、内置字体、模型、ONNX 图、权重、
  `manifest.json`、tokenizer JSON、M6 golden/阈值、`vision/vlm` 运行时与 mask 逻辑、
  `tools/vlm_m13/m15/m16/m18` 历史树/报告；`ort` 保持零 CGO，`vision/vlm/eval` 保持纯 Go。
- 新增文件：`vision/internal/gdinotext/{textencoder.go,textencoder_test.go}`、
  `vision/groundingdino/{engine_destroy_test.go,preprocess_image_test.go}`、
  `vision/groundedsam2/{engine_destroy_test.go,preprocess_image_test.go}`、
  `vision/ltdetr/engine_det_test.go`、`tools/vlm_m21/visionreg/main.go`、
  `tools/vlm_m21/visionregcheck/{main.go,main_test.go}`、ADR 0022、本报告。
- 修改文件：`vision/tokenizer/tokenizer.go`、`vision/groundingdino/engine.go`、
  `vision/groundedsam2/engine.go`、`vision/ltdetr/engine_det.go`、
  `vision/preprocess_square_test.go`、`readme.md`、`readme_zh.md`；状态注记追加到
  `doc/adr/README.md`、`doc/todo.md`、`doc/vlm_m5_report.md` 与 Phase 20 报告（不重写历史数值）。
- 证据文件：`tools/vlm_m5/out/phase21_vision_regression.json`、
  `tools/vlm_m5/out/phase21_validation.log`、`tools/vlm_m5/out/phase21_sha256sums.txt`。
- 新文档 UTF-8 LF；既有 CRLF 文档按原行尾追加；真实证据仅来自实际运行的 CPU ONNX
  推理、纯 Go 测试与静态检查；未声称 GPU 视觉回归、不可批处理模型可用或 VLM 质量已由
  本阶段验证；未创建 git commit。

## 7. Phase 22 状态注记（2026-12-30）

- 本报告 §5 第 8 项中六个方形输入模型包的 `imageParams`、`sigmoid`、
  `boxCxcywhToXyxy`/`boxXyxyToOrigScale`、`resizeMask`、`colorGray255`、模型分辨率表与
  输入尺寸探测包装去重已由 Phase 22 关闭；新增 `vision/internal/modelutil` 与
  `vision/internal/sam3util`，逐位参考单测覆盖共享几何/掩码/ONNX 解析与 SAM3 工具，
  并重跑本报告 `visionreg` 11 个真实 CPU ONNX case 与冻结报告核心字段完全一致。
- 剩余任务见 `doc/vlm_phase22_vision_helper_dedup_report.md` §5 与 ADR 0023；未修改本
  报告历史数值/结论。
