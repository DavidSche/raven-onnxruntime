# Phase 22 报告：视觉模型几何/掩码/ONNX 布局共享与 SAM3 工具统一

- 日期：2026-12-30
- 范围：Phase 21 后续任务（跨包类型/helper 去重、行为保持验证与真实 ONNX 回归复跑）
- 关联 ADR：`doc/adr/0023-vision-model-helper-and-sam3-dedup.md`

## 1. 背景与阶段目标

Phase 21 报告 §5 第 8 项仍列出六模型包中 `imageParams`、`sigmoid`、
`boxCxcywhToXyxy`/`boxXyxyToOrigScale`、`resizeMask`、`colorGray255`、模型分辨率表与
`detectInputSize*` 包装的重复，以及 `vision/sam3/utils.go` 与
`vision/efficientsam3/utils.go` 逐行相同的问题。本阶段在不修改模型、ONNX 图、权重、
`manifest.json`、图契约、M6 golden/阈值、`vision/vlm` 运行时与历史 crossval 树的前提下：

1. 将语义完全一致的方形输入几何/掩码/ONNX 布局 helper 抽取到新的
   `vision/internal/modelutil`；
2. 将 `sam3`/`efficientsam3` 的相同工具抽取到 `vision/internal/sam3util`，保留其独有
   的近似 sigmoid 数值语义；
3. 通过逐位参考单测、包既有测试与真实 ONNX 回归重跑证明输出未变化；
4. 明确记录因语义/字段不同而有意保留未合并的类型与后续任务。

## 2. 实施内容

### 2.1 `vision/internal/modelutil`：共享类型与几何/掩码 helper

- 新增 `types.go`：`SquareImageParams{OrigW, OrigH int}`。`edgecrafter`、`ltdetr`、
  `rfdetr`、`dfine`、`groundingdino`、`groundedsam2` 的 `imageParams` 全部改为
  `type imageParams = modelutil.SquareImageParams` 类型别名；统一字段名 `OrigW`/`OrigH`，
  同步迁移 14 个引擎/测试文件的字段访问与字面量（无旧 `.origW`/`.origH` 残留）。
- 新增 `geometry.go`：
  - `Sigmoid` 与历史 `1/(1+exp(-x))` 表达式一致；
  - `BoxCxcywhToXyxy` 与 `BoxXyxyToOrigScale` 保持历史取整/裁剪/缩放算法；
  - `MaskActivation` 枚举（`MaskProbability` / `MaskLogits`）与 `ResizeMask`，
    显式区分 `dfine` 的概率输入与 `edgecrafter`/`rfdetr` 的 logits 输入；阈值判断仍为
    严格 `>`；
  - 删除三个模型包中的 `colorGray255`，统一在 `ResizeMask` 内使用
    `color.Gray{Y: 255}`。
- 新增 `geometry_test.go`：以本地参考实现验证 `Sigmoid` 位级一致、框转换、
  `ResizeMask` 的 6 个子用例（含 `empty_box`、超出图像、负边界 logits）及阈值边界。
- 新增 `onnx.go`：
  - 合并四个模型分辨率表到 `knownResolution(family, modelPath)`（不区分大小写子串匹配，
    条目与取值保持历史口径）；
  - `ParseONNXInputSizeAndDynamicBatch` 支持 `ShapeMode4D`/`ShapeMode3D`/
    `ShapeMode4DOr3D`，分别对应 edgecrafter+rfdetr、ltdetr、dfine 的历史行为；
  - `ParseONNXMetadataResolution` 与 `ResolveModelInputSize` 固定优先级：
    模型名表 → 图输入维度（含动态 batch）→（仅 RF-DETR 且图解析成功时）metadata
    `resolution` → fallback `640, dynamic=false`；metadata 回退保留已解析的动态 batch；
  - 模型包保留测试引用的薄包装；删除 dfine 未被引用的
    `parseOnnxInputSizeAndDynamicBatch`。
- 新增 `onnx_test.go`：以文件内构造的最小 protobuf 模型覆盖 9 个输入形态子用例、缺失
  文件、7 个 metadata 子用例与 13 个 `ResolveModelInputSize` 优先级子用例（含
  `rfdetr_metadata_fallback_keeps_dynamic`、`unknown_family_still_parses`）。
- 依赖边界：`modelutil` 仅导入标准库 `image`、`image/color`、`math`、`strconv`、
  `strings` 与 `vision/internal/onnxmeta`；不被 `tools/` 导入。

### 2.2 `vision/internal/sam3util`：SAM3/EfficientSAM3 工具统一

- 新增 `sam3util.go`：`PreprocessImage`、`Sigmoid`（含私有 10 次平方 `fastExp`）、
  `UpscaleMaskLogits(logits, logitsH, logitsW, dstW, dstH, maskThreshold)`；块边界、
  双线性系数、`> maskThreshold` 判定与退化尺寸返回全零均逐行保持。
- `vision/sam3/utils.go` 与 `vision/efficientsam3/utils.go` 改为只包含对 `sam3util`
  的薄包装，调用各自包级 `maskThreshold`；保留原有函数名与引擎调用点不变。
- 新增 `sam3util_test.go`：参考实现逐位 parity 覆盖预处理（含 RGBA/Gray/SubImage）、
  sigmoid 网格、logits 放大（含高阈值、精确边界、退化高度/宽度与零目标尺寸）。
- `sam3`/`efficientsam3` 的近似 sigmoid 未并入 `modelutil.Sigmoid`，保证 mask 数值不变。

### 2.3 其余标准 sigmoid 与有意保留项

- `vision/yolov11/utils.go`、`vision/yolo26/util.go` 的标准 `sigmoid` 委托给
  `modelutil.Sigmoid`；其 letterbox `imageParams{origW, origH, scale, padX, padY}` 与
  `depth_anything3` 的 `{origW, origH, newW, newH}` 字段语义不同，保持原样。
- `vision/ltdetr` 的 `boxXyxyToOrigScale`、`groundingdino` 的 `sigmoid`/
  `boxCxcywhToXyxy` 直接调用共享实现（移除本地重复定义）；`edgecrafter`/`rfdetr`/
  `dfine` 保留包内薄包装并委托到 `modelutil`（`dfine` 掩码显式传
  `MaskProbability`，`edgecrafter`/`rfdetr` 显式传 `MaskLogits`）。

### 2.4 真实 ONNX 回归复验

- 使用 `RAVEN_ORT_LIB_PATH` 指向 ORT 1.32.0 CUDA13 DLL、CPU 执行，重新运行
  `go run ./tools/vlm_m21/visionreg` 覆盖 edgecrafter/ltdetr/rfdetr/dfine 的 8 个真实
  ONNX 资产共 11 个 case（`examples/test.png`）。
- 新报告通过 `tools/vlm_m21/visionregcheck`；并与冻结的
  `tools/vlm_m5/out/phase21_vision_regression.json`（13,128 B，SHA-256
  `110dcc252afdb57007e0d0ec1b0f32ff2ac261a7872e93f977d91d2abb416d6a`）逐 case 比较
  除 `generated_at`/`predict_ms` 外的全部核心字段（模型/图像/预处理/参考/输出摘要、
  输入尺寸、动态 batch、预测数、mask 数/像素数、batch 一致性），11 个 case 全部一致。

## 3. 验证结果与证据

- 纯 Go 测试：`vision/internal/modelutil`、`vision/internal/sam3util`、
  `vision/internal/onnxmeta`、`vision/{edgecrafter,ltdetr,rfdetr,dfine,groundingdino,
  groundedsam2,yolov11,yolo26,sam3,efficientsam3}` 全部通过（`go test -count=1`）。
- 全量纯 Go/既有真实工具测试：`go test -count=1 ./vision/... ./ort/...` 与
  `./tools/vlm_m13/...`、`./tools/vlm_m15/...`、`./tools/vlm_m16/...`、
  `./tools/vlm_m18/...`、`./tools/vlm_m21/...` 通过。
- 静态检查：`gofmt -l` 无输出；`go vet` 通过；`golangci-lint run` 输出 `0 issues.`；
  `go build ./...` 通过。
- 导入边界：`go list` 确认 `vision/internal/modelutil` 导入集合仅
  `image`、`image/color`、`math`、`strconv`、`strings` 与
  `vision/internal/onnxmeta`；`vision/internal/sam3util` 仅 `image`；
  `tools/vlm_m21/...` 无 `vision/internal/` 导入；`vision` 不导入 `vision/internal`；
  `vision/wevisone` 不导入 `vision/qwen3vl`；`ort` 不导入 `vision`。
- 真实回归：`visionreg` 11 case 通过 `visionregcheck`，与 Phase 21 冻结报告核心字段
  完全一致。
- 历史证据：`manifest.json` SHA-256 仍为
  `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`（图契约 3，
  `mask_decoder.precision=fp32`）；Phase 21 回归报告字节未变；v1–v4 crossval 门禁与
  历史选择性哈希校验通过。
- 完整日志与哈希清单：`tools/vlm_m5/out/phase22_validation.log`（`VALIDATION_FAIL=0`）、
  `tools/vlm_m5/out/phase22_sha256sums.txt`。

## 4. 已关闭与未变更项

已关闭（Phase 21 报告 §5 第 8 项子集）：

- 六方形输入模型包的 `imageParams`、`sigmoid`、`boxCxcywhToXyxy`/
  `boxXyxyToOrigScale`、`resizeMask`、`colorGray255` 去重；
- 四个模型分辨率表与去重后的 `detectInputSize*`/`parseOnnxInputSize*` 核心解析逻辑；
- `yolov11`/`yolo26` 标准 `sigmoid` 去重；
- `sam3`/`efficientsam3` 相同 `utils.go`（预处理、快速 sigmoid、logits 放大）去重；
- 新增逐位 parity 单测并以真实 ONNX 回归证明委托重构未改变输出。

未变更（保持原样或按约束不改）：

- 模型、ONNX 图/权重、`manifest.json`、`graph_contract_version`、M6 golden/阈值、
  `vision/vlm` 运行时与 mask 逻辑、`vision/vlm/eval` 纯 Go 约束、`vendor/`、第三方
  `include/` 头文件、历史 `tools/vlm_m13/m15/m16/m18` 树/报告/证据；
- `edgecrafter`/`dfine_seg` 真实图 batch 限制、`groundingdino`/`groundedsam2` 缺模型
  资产现状、`sam3`/`efficientsam3` 真实模型推理未回归（仅逐位单测）；
- 默认 CI 行为；未创建 git commit。

## 5. 下一阶段与未实施任务

（继承 Phase 21 报告 §5，按本阶段关闭项扣减；优先级保持不变）

1. **混合 CUDA mask decoder 图级/模型级优化与 chunk 语义边界**：移除/重构
   `If_01905` 动态池化、缩小 `cnn_image_size`、高分辨率 refine 图内分块/融合、
   INT8/QDQ/GPU 量化；任何 ONNX/权重/图契约变更必须重新走 M6 golden/阈值与完整评测、
   更新 manifest 版本/图契约并保留回退路径；评估 chunk=1/小 chunk 与官方 batch=16 的
   mask 语义/质量差异并给出可接受的固定 chunk 语义与性能边界。
2. **真实标注数据集与能力签署**：中文 OCR、Referring、Counting、VQA/caption、人工标注
   mask/alpha 分割；重评 `RejectWholeImageBoxes`；计数拒识/重试策略；
   `manifest vlm.capabilities.tasks` 仍为 `detection/segmentation/ocr`；`ship.jpg` 49
   幻觉框/300-token 截断未修复。
3. **Qwen3-VL-4B 全链路（阻塞：无 4B ONNX 导出）**：导出、manifest、L1–L5 校验、Go CUDA
   strict-EP golden、VQA/caption 验收。
4. **高分辨率与多模态边界**：1216×1216 安全边界（`max_image_pixels=1478656`）在 vision
   编码前拒绝 1280×1280+；峰值 GPU 显存与多图/视频支持需要 vision encoder 优化或新的
   显式 safety envelope + manifest 声明，并同步能力签署、预检与基准报告。
5. **CUDA 量化复评**：QDQ/静态 INT8 或 CUDA MatMulNBits，在 2B/4B 上做任务指标对比与
   manifest 变体签署，保留 FP16 回退。
6. **正式任务 API 与 manifest 签署**：point/referring/counting 正式方法、结果 schema、
   `count_box` 签署需数据集/能力证据。
7. **评测工程化剩余项**：llama.cpp 同配置参考基线（无 `llama-cli`/`*.gguf`，阻塞）；
   VLM 全链路端到端预处理字节级严格一致复验；R12 profiling/EP 分配统计文档整理；磁盘
   清理（`../_vlm_m1/contract_v1_backup/`、`../_vlm_m1/kv_scatter_backup/`、
   `../_vlm_m0/wheels`、`../_vlm_m1/debug_graphs`/`debug_graphs_fp16`）；更多 YOLO
   变体/额外分割模型（复用同一 schema/门禁并保持 GT/缩放口径）。
8. **健壮性/平台扩展与剩余跨包重复清理**：`runtime_compat.platforms` 仅
   `windows-x64`；`SessionOptions.ANEConversionHint` 非 Apple 平台覆盖/验证；跨 ORT DLL
   构建（cuda12/cuda13）的 CUDA strict-EP golden 扩展；剩余去重候选：`yolov11`/`yolo26`
   letterbox `imageParams`（`scale/padX/padY`）与 `depth_anything3` `imageParams`
   （`newW/newH`）字段结构不同，需先决定是否扩展共享几何模型；`sam3`/`efficientsam3`
   真实模型推理回归（本阶段仅逐位单测）；真实图 batch 限制：edgecrafter `PredictBatch`
   在 `gemm_input_reshape` 失败、dfine_seg `PredictBatch` 在 `GatherElements` 失败
   （见 Phase 21 报告 `known_limitations`，需模型导出/图修复，不可静默绕过）；为
   `groundingdino`/`groundedsam2` 补齐模型资产后的真实推理回归。
9. **仓库遗留 TODO 项**：`doc/todo.md` 第 2 项 `MaskThreshold` 迁入 `ModelConfig`
   （兄弟仓库 `../raven-go`，8 个层级 / 9 个文件）仍未实施。
10. **代码评审遗留项**：`doc/code_review_report.md` 中重复预处理、`wevisone.Destroy()`、
    `yolo26/engine_pose.go` 早退泄漏、GroundingDINO/Grounded-SAM2 tokenization 抽取、
    placeholder token IDs README 说明与视觉模型 helper 去重均已关闭；仍需持续关注其
    未列出的模型资产/质量类项。

## 6. 约束遵守与产物

- 未修改 `vendor/`、第三方 `include/` C 头文件、内置字体、模型、ONNX 图、权重、
  `manifest.json`、tokenizer JSON、M6 golden/阈值、`vision/vlm` 运行时与 mask 逻辑、
  `tools/vlm_m13/m15/m16/m18` 历史树/报告；`ort` 保持零 CGO，`vision/vlm/eval` 保持纯 Go。
- 新增文件：`vision/internal/modelutil/{types.go,geometry.go,onnx.go,geometry_test.go,onnx_test.go}`、
  `vision/internal/sam3util/{sam3util.go,sam3util_test.go}`、ADR 0023、本报告。
- 修改文件：`vision/{edgecrafter,ltdetr,rfdetr}/utils.go`、`vision/dfine/{utils.go,config.go}`、
  `vision/groundingdino/{utils.go,engine.go}`、`vision/groundedsam2/{utils.go,engine.go}`、
  `vision/sam3/utils.go`、`vision/efficientsam3/utils.go`、`vision/yolov11/utils.go`、
  `vision/yolo26/util.go`；`OrigW`/`OrigH` 字段迁移涉及
  `vision/edgecrafter/{engine_det.go,engine_pose.go,engine_seg.go}`、
  `vision/ltdetr/engine_det.go`、`vision/rfdetr/{engine_det.go,engine_kp.go,engine_seg.go}`、
  `vision/dfine/{engine_det.go,engine_seg.go,dfine_det_test.go,dfine_seg_test.go}`、
  `vision/groundingdino/preprocess_image_test.go`、
  `vision/groundedsam2/{engine.go,preprocess_image_test.go}`；状态注记追加到
  `doc/adr/README.md`、`doc/todo.md`、`doc/vlm_m5_report.md` 与
  `doc/vlm_phase21_vision_dedup_regression_report.md`（不重写历史数值）。
- 证据文件：`tools/vlm_m5/out/phase22_validation.log`、
  `tools/vlm_m5/out/phase22_sha256sums.txt`；Phase 21 冻结回归报告保持不变并作为本次
  真实回归核心字段对照基线。
- 新文档 UTF-8 LF；既有 CRLF 文档按原行尾追加；真实证据仅来自实际运行的纯 Go 测试、
  静态检查、门禁与 CPU ONNX 回归；未声称 GPU 视觉回归、sam3/efficientsam3 真实模型
  回归或 VLM 质量已由本阶段验证；未创建 git commit。

## Phase 23 状态注记（2026-12-30）

- Phase 23 已关闭本报告 §5 第 8 项中剩余 `yolov11`/`yolo26` letterbox `imageParams` 与 `depth_anything3` `imageParams` 字段结构不同而未合并的候选，并补齐 YOLO 真实 CPU ONNX 回归：新增 `modelutil.LetterboxImageParams`/`DepthImageParams`/`LetterboxBoxToOrig`/`LetterboxPointToOrig`，YOLO/depth 字段迁移与等价映射委托保持逐位行为（差异取整/裁剪分支保留并记录），新增 `tools/vlm_m23/{visionreg,visionregcheck}` 与重构前/后冻结报告（核心字段完全一致）。同时实测 DA3 资产静态 `518×518` 与 `518×336` 路径不兼容并记录为 `known_limitations`。详见 ADR 0024 与 `doc/vlm_phase23_vision_geometry_dedup_report.md`。
