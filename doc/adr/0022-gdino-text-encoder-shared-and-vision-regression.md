# 0022 GroundingDINO/Grounded-SAM2 文本编码输入共享、Destroy 幂等与视觉模型真实推理回归门禁

- 状态：Accepted
- 日期：2026-12-30
- 阶段：Phase 21（Phase 20 后续切片）

## 背景

Phase 20 已将六个视觉模型包的方形预处理与 ONNX 元数据扫描统一到共享实现，并补齐
`vision/wevisone.Engine.Destroy()`。但 GroundingDINO 与 Grounded-SAM2 仍各自直接调用
`tokenizer.AcquireOrPlaceholder` 并手写相同的五键文本编码器输入映射；两者的 `Destroy()`
缺少 nil-receiver 防护且销毁后未清空全部会话字段；Phase 20 的单测只覆盖通用预处理 parity，
未验证两个视觉包 wrapper 的真实图像路径，也没有对 `models/` 中实际存在的 edgecrafter、
ltdetr、rfdetr、dfine ONNX 资产做端到端推理回归。

同时，Phase 20 报告曾声称六个模型包均无 ONNX 资产。Phase 21 实测确认该说法只适用于
`groundingdino` 与 `groundedsam2`：`models/` 实际包含另外四个模型包的多份 ONNX 文件，
因此本阶段补齐可复现的真实推理回归，并把真实图上的不可批处理限制显式记录而非绕过。

## 决策

1. **内部文本编码输入共享包**
   - 新增 `vision/internal/gdinotext`，提供
     `PrepareInputs(session *ort.Session, captions []string, maxTextLen int, component, modelPath string) (map[string]*ort.Value, func(), error)`。
   - 该函数调用 `tokenizer.AcquireOrPlaceholder`，在 placeholder 回退时用传入的
     `component` 输出明确告警；返回 `bundle.TextEncoderInputs()` 与 `bundle.Destroy`；
     tokenizer 错误保持原样（不包装）返回，由调用方保留既有错误前缀
     （GroundingDINO `tokenization failed: %w`，Grounded-SAM-2 `tokenize captions failed: %w`）。
   - `vision/tokenizer` 新增 `(*Bundle).TextEncoderInputs() map[string]*ort.Value`，nil Bundle
     返回 nil，非 nil 时固定返回 `input_ids`、`attention_mask`、`token_type_ids`、
     `text_self_attention_masks`、`position_ids` 五个键；映射中的 value 仅在 Bundle 存活期间有效。
   - 放在 `vision/internal` 而非公开 API：这是两个包共享的实现细节，避免扩大公共接口面；
     调用方各自的日志组件名与错误前缀通过参数/包装保留。

2. **Destroy 的 nil 安全与幂等**
   - `vision/groundingdino.DetEngine.Destroy()` 与 `vision/groundedsam2.SegEngine.Destroy()`
     增加 nil receiver 早退；销毁各会话后把字段置 nil，重复调用不重复释放。
   - 新增 `TestDetEngineDestroyNilSafe` / `TestSegEngineDestroyNilSafe`，覆盖 nil 接收者、
     空结构体两次销毁。

3. **LTDETR 批处理标签边界修复**
   - Phase 21 回归首次运行时发现 `ltdetr_det_batch` 的 `batch_single_parity=false` 且
     `batch_max_box_delta=0`、`batch_max_score_delta=0`：最后一个 batch 槽位的标签切片被
     旧的 `len(labelsData) > (i+1)*labelStride` 严格大于判断漏掉，导致 classID 回落为 `-1`。
   - 提取 `splitLabelsByBatch(labelsData, batchSize, labelStride)`，以 `start >= len` /
     `end > len` 的正确边界切分；最后槽位完整保留，缺失/过短标签数组仍保持 nil 回退 `-1`。
   - 新增 `TestSplitLabelsByBatchIncludesFinalSlot` 与 `TestSplitLabelsByBatchPartialAndMissing`，
     防止该边界回归。

4. **真实视觉模型回归工具与纯 Go 门禁**
   - 新增 `tools/vlm_m21/visionreg`（schema `m21-vision-regression-v1`），在
     `examples/test.png` 上实际运行 11 个 case：edgecrafter det/seg、ltdetr det single/batch、
     rfdetr det single/batch、rfdetr seg、dfine det single/batch、dfine_seg det/seg。
   - 报告记录模型/图像 SHA-256、模型字节数、输入尺寸与动态 batch 元数据约定、resize 模式、
     预处理输出摘要与本地参考实现摘要（要求相等）、预测数、mask 数量/像素数、输出摘要、
     预测耗时，以及 batch 对单图结果的最大框像素差/分数差/mask 不一致率。
   - 工具不导入 `vision/internal/*`（Go internal 规则），模型形状/模式表在工具内显式固定；
     `visionregcheck` 作为纯 Go 门禁重算 schema、case 集合、包/任务/模式、形状与动态 batch、
     resize 模式、模型路径后缀、摘要格式、预处理摘要相等、seg/det 字段一致性以及 batch
     容差（框差 0..1 px、分数差 <=1e-4、mask 不一致率 <=0.01）。
   - **不伪造不可批处理模型**：`edgecrafter` `PredictBatch` 在 `ecdet_s.onnx` 上因
     `gemm_input_reshape` 输入 `[2,1601,768]` 对请求 `[1601,768]` 失败；`dfine_seg`
     `PredictBatch` 在 `/model/decoder/GatherElements` 因索引 2 越界失败，两者作为报告的
     `known_limitations` 明确记录，不纳入成功 case，也不在库代码中绕过。RF-DETR 的
     `rf-detr-nano.onnx` 输入固定为 `[1,3,384,384]`，其 batch case 走引擎既有的逐图回退
     路径并记录单图等价性，不声称真正动态 batch 加速。

5. **占位 tokenizer 文档约束**
   - 在 `readme.md` / `readme_zh.md` 明确 GroundingDINO/Grounded-SAM2 的 fallback tokenizer
     使用 `int64(rune) + 1000` 作为占位 token ID（位于 CLS `101` 与 SEP `102` 之间），
     不是 BERT 词表 ID；`AcquireOrPlaceholder` 优先加载缓存并在回退时告警，
     `LoadCachedOnly` 缺失缓存直接报错。该说明不改变既有占位实现与默认行为。

6. **真实图像预处理 parity 单测**
   - `vision/preprocess_square_test.go` 增加 `TestPreprocessSquareRealImagesParity`，对
     `examples/test.png`、`examples/ship.jpg`、`examples/person.jpg` 分别验证
     `SquareResizeInterpolation` 与 `SquareResizeTorchBilinear` 的输出与本地参考实现一致
     （含源尺寸 `(gotW, gotH)`）；缺失图片时显式 skip。
   - `vision/groundingdino/preprocess_image_test.go` 与
     `vision/groundedsam2/preprocess_image_test.go` 验证共享 wrapper 的张量形状、`origW/origH`、
     与 `vision.PreprocessSquare` 的输出逐元素一致，以及 nil 图/非法尺寸错误。

## 影响与边界

- 不修改 `manifest.json`、ONNX 图/权重、`graph_contract_version`、M6 golden/阈值、
  `vision/vlm` 运行时与 mask 逻辑；不修改 `tools/vlm_m13/m15/m16/m18` 的历史树/报告。
- 新的内部包 `vision/internal/gdinotext` 只被 `vision/groundingdino` 与
  `vision/groundedsam2` 使用；`vision/tokenizer` 仍不依赖模型包，`vision/wevisone` 仍不
  导入 `vision/qwen3vl`，`ort` 仍保持零 CGO 且不导入 `vision`。
- 不宣称 `edgecrafter`/`dfine_seg` 的 batch 路径可用；不把 RF-DETR 静态图的顺序回退
  当作真正 batch 推理；不把 `models/` 中的模型推理结果外推为 VLM 质量指标。
- 真实推理证据仅为 `examples/test.png` 的 CPU 执行结果；未做 GPU/CUDA vision 回归、
  未做全部 examples 图片或评测集的全量模型精度评估。

## 备选方案

- 直接导出 `vision` 公共 helper：会扩大公共 API 且暴露 tokenizer 生命周期细节，未采用。
- 将 helper 并入 `vision/tokenizer`：会让 tokenizer 承担模型包日志/组件约定，未采用。
- 在 `visionreg` 中导入 `vision/internal/onnxmeta` 解析形状：违反 Go internal 包规则
  （`tools/...` 无法导入 `vision/internal/...`），故工具内保留固定 case 表并通过门禁校验。
- 把不可批处理的模型从回归中静默跳过：会掩盖真实图限制，未采用；改为显式
  `known_limitations` 并在门禁中要求其存在与关键内容。

## 证据位置

- 代码与测试：`vision/internal/gdinotext/{textencoder.go,textencoder_test.go}`、
  `vision/tokenizer/tokenizer.go`、`vision/groundingdino/{engine.go,engine_destroy_test.go,preprocess_image_test.go}`、
  `vision/groundedsam2/{engine.go,engine_destroy_test.go,preprocess_image_test.go}`、
  `vision/ltdetr/{engine_det.go,engine_det_test.go}`、`vision/preprocess_square_test.go`。
- 工具与门禁：`tools/vlm_m21/visionreg/main.go`、`tools/vlm_m21/visionregcheck/{main.go,main_test.go}`。
- 证据：`tools/vlm_m5/out/phase21_vision_regression.json`、`phase21_validation.log`、
  `phase21_sha256sums.txt`；详细报告 `doc/vlm_phase21_vision_dedup_regression_report.md`。
