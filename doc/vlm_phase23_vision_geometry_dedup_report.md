# Phase 23 报告：视觉 letterbox/depth 几何共享与 YOLO 真实 ONNX 回归基线

- 日期：2026-12-30
- 范围：Phase 22 后续任务（剩余跨包 `imageParams` 字段统一、可等价 box/point 映射委托、
  YOLO11/YOLO26 真实 CPU ONNX 回归与 DA3 几何核查）
- 关联 ADR：`doc/adr/0024-vision-letterbox-depth-geometry-dedup.md`

## 1. 背景与阶段目标

Phase 22 已完成六个方形输入模型包的几何/掩码/ONNX 布局共享与 `sam3`/`efficientsam3`
工具统一，但明确保留了字段结构不同的 `yolov11`/`yolo26` letterbox `imageParams`
（`origW, origH, scale, padX, padY`）与 `depth_anything3` `imageParams`
（`origW, origH, newW, newH`）；当时也没有对 YOLO 做任何真实 ONNX 回归，仅验证了标准
`sigmoid` 委托单测。

本阶段目标：

1. 将两类剩余几何记录收敛为 `vision/internal/modelutil` 中显式命名的共享类型，迁移
   全部字段访问与复合字面量；
2. 仅把与历史公式逐位等价的 box/point 映射委托到共享 helper，差异取整/裁剪语义保留
   原实现并记录原因；
3. 以新增独立工具树 `tools/vlm_m23/` 建立重构前基线，再做重构后真实 CPU ONNX 重跑、
   门禁与核心字段对比；
4. 核查 Depth-Anything-3 真实模型与几何的兼容性，不满足事实的可用性声明一律不写。

约束：不修改 `vendor/`、第三方 `include/` C 头文件、模型/ONNX 图/权重、
`manifest.json`、`graph_contract_version`、M6 golden/阈值、`vision/vlm` 运行时与
mask 逻辑、`tools/vlm_m13/m15/m16/m18` 历史树/报告；不创建 git commit。

## 2. 实施内容

### 2.1 `vision/internal/modelutil` 新类型与几何 helper

- `types.go` 新增：
  - `LetterboxImageParams{OrigW, OrigH int; Scale float32; PadX, PadY int}`；
  - `DepthImageParams{OrigW, OrigH, NewW, NewH int}`。
- `geometry.go` 新增：
  - `LetterboxBoxToOrig(x1, y1, x2, y2, LetterboxImageParams) image.Rectangle`，保持
    det/seg 历史公式（`x1`/`y1` 下界裁剪 0，`x2`/`y2` 上界裁剪到原图尺寸，`int` 截断）；
  - `LetterboxPointToOrig(x, y, LetterboxImageParams) image.Point`，保持历史点映射
    `min(max(0, int((v-pad)/scale)), orig)`。
- `geometry_test.go` 新增逐位参考 parity：
  - `TestLetterboxBoxToOrigParity` 覆盖 4 组 letterbox 参数 × 5 组框（含负坐标、越界、
    反向边界、浮点截断）；
  - `TestLetterboxPointToOrigParity` 覆盖 3 组参数 × 5 个点（含负坐标与越界；
    同时验证 `min(max(...))` 参考实现）。
- `modelutil` 导入集合保持不变：仅 `vision/internal/onnxmeta` + `image`、
  `image/color`、`math`、`strconv`、`strings`。

### 2.2 YOLO11/YOLO26 letterbox 字段迁移与映射委托

- `vision/yolov11/config.go` 与 `vision/yolo26/config.go`：
  `type imageParams = modelutil.LetterboxImageParams`；包内所有字段使用迁移为
  `OrigW`/`OrigH`/`Scale`/`PadX`/`PadY`（含测试夹具与期望值）。
- 委托 `modelutil.LetterboxBoxToOrig`：
  - `vision/yolov11/engine_det.go`、`vision/yolov11/engine_seg.go`；
  - `vision/yolo26/engine_det.go`、`vision/yolo26/engine_pose.go`（两个候选框分支，
    流式与 channel-first 后处理）；
  - `vision/yolo26/engine_seg.go` 的 `mapBoxToOrig` 包装保留函数签名并委托共享 helper。
- 委托 `modelutil.LetterboxPointToOrig`：
  - `vision/yolov11/engine_obb.go` `mapCornersToOrig`；
  - `vision/yolov11/engine_pose.go` 与 `vision/yolo26/engine_pose.go` 的
    `decodeKeyPoints`。
- 有意保留原公式的行为差异（均记录于 ADR 0024）：
  - `vision/yolov11/engine_obb.go` `parseCandidates` 旋转框外接矩形无裁剪 `int` 截断；
  - `vision/yolov11/engine_pose.go` 候选框双侧裁剪与共享 box helper 的单侧裁剪在越界
    输入上不等价；
  - `vision/yolo26/engine_obb.go` `mapCornersToOrig` 使用 `math.Round` 取整；
  - 两代 seg 的 mask 反向投影 `inputX = x*scale + padX` 为逆变换，保持原样。

### 2.3 Depth-Anything-3 字段迁移与几何抽取

- `vision/depth_anything3/config.go`：
  `type imageParams = modelutil.DepthImageParams`；`engine.go` 字段访问迁移为
  `OrigW`/`OrigH`/`NewW`/`NewH`。
- `vision/depth_anything3/engine.go` 新增包内 `upperBoundResize(origW, origH, inputH)`
  抽取长边缩放、`PatchSize` 向下取整与零值回退；`preprocess` 复用该 helper。
- 新增 `vision/depth_anything3/geometry_test.go`：
  - `TestUpperBoundResize` 覆盖 `800×534 → 518×336`（`examples/test.png` 实算）、
    `1280×720 → 518×280`、正方形默认 `518×518`、小图、单像素及短边最小 patch 回退；
  - `TestImageParamsAliasFields` 验证别名导出字段可读写。

### 2.4 真实 ONNX 回归工具树 `tools/vlm_m23/`

- `tools/vlm_m23/visionreg/main.go`：
  - schema `m23-vision-regression-v1`，tool `tools/vlm_m23/visionreg`；
  - CLI：`-models`、`-examples`、`-ort-lib`（默认 `RAVEN_ORT_LIB_PATH`，缺失退出码 2）、
    `-out`（默认 `tools/vlm_m5/out/phase23_vision_regression.json`）；
  - 8 个真实 ONNX case：
    `yolov11_{det,seg,obb,pose}_single` 与 `yolo26_{det,seg,obb,pose}_single`；
    det/seg/pose 使用 `examples/person.jpg`（1280×720），obb 使用 `examples/ship.jpg`
    （963×681）；输入尺寸：yolo11 det/seg/pose 640、obb 1024；yolo26 全部 1280；
    `dynamic_batch` 仅 `vision/yolo26` 为 true；
  - 预处理摘要通过 `vision.FillCHWWithLetterbox(data, img, vision.DefaultPreprocessConfig(), inputSize)`
    计算；记录模型/图像/预处理/输出 SHA-256、模型字节数、源尺寸、预测数、seg mask
    数与像素数、`predict_ms`；
  - `known_limitations` 单条记录 DA3 静态 518×518 与 518×336 路径冲突及纯 Go 几何覆盖，
    不把 DA3 放入真实推理 case。
- `tools/vlm_m23/visionregcheck/{main.go,main_test.go}`：
  - 仅标准库的 fail-closed 重算门禁，校验 schema/tool/timestamp/非空根路径、
    `known_limitations` 数量与术语（`depth-anything-3`、`518x518`、`518x336`、
    `pure-go`，大小写不敏感）、8 个 case 的包/任务/mode/模型后缀/输入尺寸/动态 batch/
    图像/源尺寸/64 位十六进制 SHA-256/模型字节数下限/`predictions > 0`/seg 与非 seg
    mask 字段规则、重复与缺失 case；
  - 退出码 0/1/2；25 个变异子测覆盖所有失败路径。
- 流程顺序：先在重构前运行 `visionreg` 得到预基线并保存为
  `tools/vlm_m5/out/phase23_vision_regression_pre.json`，再完成代码重构并重跑生成
  `tools/vlm_m5/out/phase23_vision_regression.json`；两份 JSON 均通过门禁，且由
  `Temp/phase23_compare.py` 比较除 `generated_at`/`predict_ms` 外的全部核心字段。

### 2.5 质量核查发现的真实模型限制

- **DA3 资产与当前几何不兼容（实测缺陷）**：
  - ONNX 检查（`onnx.load(..., load_external_data=False)`）确认
    `models/da3-small/da3-small_518x518.onnx` 输入 `image [batch_size,1,3,518,518]`，
    输出 `depth`/`depth_conf [batch_size,1,?,?]`；
  - 真实 CPU 探针（`examples/test.png`，`InputHeight=518`）在会话创建后推理失败：
    `ONNX Runtime [INVALID_ARGUMENT(2)]: Got invalid dimensions for input: image for the
    following indices index: 3 Got: 336 Expected: 518`；
  - 根因是 DA3 预处理走 aspect-preserving upper-bound resize 得到 `518×336`，而当前
    发行 ONNX 为静态 `518×518`。本阶段仅用纯 Go 单测锁定几何并记录为
    `known_limitations`，不声称 DA3 真实推理可用；后续需模型导出修复或显式拒绝路径。
- **YOLO 真实 case 图像选择**：`examples/ship.jpg` 在默认置信度下 yolo11/yolo26 det 与
  seg 均输出 0 个预测，因此这些 case 改用 `examples/person.jpg`；obb 保留 `ship.jpg`
  并产生 57/55 个预测。门禁强制 `predictions > 0`，避免空结果通过。

## 3. 验证结果与证据

- 形式检查：`gofmt -l` 对改动文件无输出；`go vet`、`golangci-lint`（`0 issues.`）、
  `go build ./...` 通过。
- 单元测试：
  - `vision/internal/modelutil` 的几何/ONNX 全部测试（含新增
    `TestLetterboxBoxToOrigParity`、`TestLetterboxPointToOrigParity`）通过；
  - `vision/yolov11`、`vision/yolo26`、`vision/depth_anything3` 既有与新增几何测试通过；
  - `tools/vlm_m23/...` 门禁 25 个变异子测通过；
  - 既有 `vision/...`、`ort/...`、`tools/vlm_m13/m15/m16/m18/m21/...` 纯 Go/真实工具
    测试全部通过（含 Phase 20–22 行为保持不变量回归）。
- 真实 CPU ONNX 回归：
  - 构建前基线运行与重构后正式运行均使用 ORT 1.32.0 CUDA13 DLL、CPU 执行、`CGO_ENABLED=0`；
  - 8 个 case 全部 `predictions > 0`：
    `yolov11_det_single=3`、`yolov11_seg_single=2`（2 masks）、
    `yolov11_obb_single=57`、`yolov11_pose_single=2`、
    `yolo26_det_single=2`、`yolo26_seg_single=3`（3 masks）、
    `yolo26_obb_single=55`、`yolo26_pose_single=2`；
  - 重构前后报告均通过 `visionregcheck`；`Temp/phase23_compare.py` 输出
    `visionreg_reproduction_core_fields=ok (8 cases; generated_at/predict_ms excluded)`，
    即模型/图像/预处理/输出摘要与预测/mask 计数全部一致；
  - 冻结报告：
    - 预基线 `phase23_vision_regression_pre.json`（7,178 B / 181 LF，SHA-256
      `960f55fa0eb14c5b537c1439fe20277237245988a4d2ee95ccb7659772c23c26`）；
    - 正式报告 `phase23_vision_regression.json`（7,177 B / 181 LF，SHA-256
      `e34dd0c2ca3819af8871dbd453bdb56802cd7c16bb927c94cd549b655091a56b`，与预基线
      除 `generated_at`/`predict_ms` 外核心字段一致）。
- 回归与不可变校验：
  - v1–v4 `crossvalcheck` 对冻结报告全部通过；`manifest.json` SHA-256 保持
    `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`，
    `graph_contract_version=3`，`vlm.mask_decoder.precision=fp32`；
  - Phase 21 冻结回归报告 SHA-256 保持
    `110dcc252afdb57007e0d0ec1b0f32ff2ac261a7872e93f977d91d2abb416d6a`；
    Phase 22 验证日志保持 `VALIDATION_FAIL=0`；
  - 历史阶段哈希选择性校验通过（排除被本阶段合法编辑的 `yolov11`/`yolo26`/`depth_anything3`
    /`modelutil` 文件及由本阶段追加状态注记的文档；被排除项属于预期的历史快照漂移）。
- 完整证据：`tools/vlm_m5/out/phase23_validation.log`（`VALIDATION_FAIL=0`）与
  `tools/vlm_m5/out/phase23_sha256sums.txt`（逐文件 SHA-256 与字节/行数记录）。

## 4. 约束遵守与产物

- 未修改 `vendor/`、第三方 `include/` C 头文件、内置字体、模型、ONNX 图、权重、
  `manifest.json`、tokenizer JSON、M6 golden/阈值、`vision/vlm` 运行时与 mask 逻辑、
  `tools/vlm_m13/m15/m16/m18/m21` 历史树/报告/证据（历史状态文档仅追加本阶段注记）；
  `ort` 保持零 CGO，`vision/vlm/eval` 保持纯 Go。
- 新增文件：`vision/depth_anything3/geometry_test.go`、`tools/vlm_m23/visionreg/main.go`、
  `tools/vlm_m23/visionregcheck/{main.go,main_test.go}`、
  `tools/vlm_m5/out/phase23_vision_regression_pre.json`、
  `tools/vlm_m5/out/phase23_vision_regression.json`、ADR 0024、本报告。
- 修改文件：`vision/internal/modelutil/{types.go,geometry.go,geometry_test.go}`；
  `vision/yolov11/{config.go,utils.go,engine_det.go,engine_obb.go,engine_pose.go,engine_seg.go,engine_obb_test.go,engine_pose_test.go,engine_seg_test.go}`；
  `vision/yolo26/{config.go,util.go,engine_det.go,engine_obb.go,engine_pose.go,engine_seg.go,util_test.go,engine_obb_test.go,engine_pose_test.go,engine_seg_test.go}`；
  `vision/depth_anything3/{config.go,engine.go}`；状态注记追加到 `doc/adr/README.md`、
  `doc/todo.md`、`doc/vlm_m5_report.md` 与
  `doc/vlm_phase22_vision_helper_dedup_report.md`（不重写历史数值）。
- 真实证据仅来自实际执行的纯 Go 测试、静态检查、门禁与 CPU ONNX 回归；未运行 GPU
  视觉回归、`sam3`/`efficientsam3` 真实模型推理或 DA3 可用性验证；未创建 git commit。

## 5. 下一阶段与未实施任务

1. **混合 CUDA mask decoder 图级/模型级优化与 chunk 语义边界**：去除/重写
   `If_01905`、收缩 `cnn_image_size`、图内高分辨率 refine 分块与融合、INT8/QDQ/GPU
   量化；任何 ONNX/权重/图契约变更需完整 M6 golden/阈值/eval 重跑并更新 manifest 版本
   与回退路径；评估 chunk=1 与官方 batch=16 的 mask 语义/质量差异并给出可接受的固定
   chunk 语义与性能边界。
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
8. **健壮性/平台扩展与剩余跨包清理**：`runtime_compat.platforms` 仅 `windows-x64`；
   `SessionOptions.ANEConversionHint` 非 Apple 平台覆盖/验证；跨 ORT DLL 构建
   （cuda12/cuda13）的 CUDA strict-EP golden 扩展；剩余去重候选：`sam2` 的归一化/最近邻
   upscale 与 `sam3` 不同、`sam3`/`efficientsam3` 真实模型推理回归（目前仅逐位单测）、
   真实图 batch 限制（edgecrafter `PredictBatch` 在 `gemm_input_reshape` 失败、dfine_seg
   `PredictBatch` 在 `GatherElements` 失败，需模型导出/图修复，不可静默绕过）；为
   `groundingdino`/`groundedsam2` 补齐模型资产后的真实推理回归；**DA3 记录成本阶段
   实测缺陷**：`da3-small_518x518.onnx` 静态 `[batch_size,1,3,518,518]` 与当前
   `518×336` 预处理结果冲突，需模型导出修复或新增显式拒绝路径并补真实回归。
9. **仓库遗留 TODO 项**：`doc/todo.md` 第 2 项 `MaskThreshold` 迁入 `ModelConfig`
   （兄弟仓库 `../raven-go`，8 个层级 / 9 个文件）仍未实施。
10. **代码评审遗留项**：`doc/code_review_report.md` 中重复预处理、`wevisone.Destroy()`、
    `yolo26/engine_pose.go` 早退泄漏、GroundingDINO/Grounded-SAM2 tokenization 抽取、
    placeholder token IDs README 说明、视觉模型 helper 去重、YOLO letterbox/depth
    `imageParams` 收敛均已关闭；仍需持续关注其未列出的模型资产/质量类项。

## Phase 24 状态注记（2026-12-30）

- **Phase 24 完成**：`vision/internal/onnxmeta` 新增只读 `GraphIO` 解析
  （`TensorInfo`/`GraphIO`/`ParseGraphIO`/`ParseGraphIOFile`，仍仅导入标准库
  `os`）；`vision/internal/modelutil` 新增类型化 `GraphContractError`、
  `CheckGraphIOContract` 与 `ParseONNXFirstInputShape`；`sam2`/`sam3`/
  `efficientsam3` 的子模型路径解析改为显式报缺 manifest 条目或候选文件不存在
  （`candidate files`），并在 `NewEngine` 创建 ORT 会话前预检必需图 I/O 契约
  （sam2 encoder/decoder；sam3 vision/text/decoder；efficientsam3 vision 输入
  `image`），错误带组件前缀且保留 `errors.As` 类型化错误；`depth_anything3`
  新增导出哨兵 `ErrStaticInputMismatch`，在预处理后按静态 5D 输入 H/W fail-fast
  拒绝非方形输入，不再依赖 ORT `INVALID_ARGUMENT`。
- **真实回归**：新增独立 `tools/vlm_m24/visionreg`（schema
  `m24-vision-regression-v1`，5 个 CPU case）与纯 Go 门禁
  `tools/vlm_m24/visionregcheck`（36 个变异子测）；冻结报告
  `tools/vlm_m5/out/phase24_vision_regression.json`（7,173 B / 195 LF /
  SHA-256 `ae5b348c20a281c0bef3ea23e4c74f417e6e5840608c172b01b465f00107541d`）
  通过门禁，两次重跑除 `generated_at`/`predict_ms` 外核心字段完全一致：DA3
  518×518 正向推理成功（`4c198409…`）、非方形 800×534→518×336 被
  `ErrStaticInputMismatch` 拒绝；sam2 `person.jpg`+前景点得 score≈0.900465 /
  非零 mask 419,700（`a4f9c7a1…`）；legacy `models/sam3` 在契约预检被拒（未
  创建会话）；`models/sam31` `person.jpg`+box 得 score≈0.920213 / 非零 mask
  51,697（`7682e0f0…`）。`known_limitations` 保留 eff 无资产、DA3 非方形拒绝、
  legacy sam3 不兼容三条。
- **验证与未变项**：`gofmt`、`go vet`、`golangci-lint`（`0 issues.`）、
  `go build ./...`、全量相关单测/工具测试、导入边界（`onnxmeta` 仅 `os`；
  `modelutil` 依赖集合不变）、v1–v4 `crossvalcheck`、历史选择性哈希与
  manifest SHA/`graph_contract_version=3` 不变量全部通过；完整证据见
  `tools/vlm_m5/out/phase24_validation.log`（`VALIDATION_FAIL=0`）与
  `phase24_sha256sums.txt`。未改模型/ONNX 图/权重/manifest/M6 golden/阈值，
  未做 GPU 视觉回归；`efficientsam3` 仍无资产仅单测；DA3 仅原生 518×518 可用，
  通用非方形输入仍待导出修复或显式仅方形能力签署。
- **关闭项**：Phase 23 报告 §5 第 8 项中 DA3 显式拒绝路径、sam2 真实 CPU 回归
  与 sam3 真实回归（改为验证 legacy sam3 拒绝 + sam31 正向）；Phase 24 报告
  §5 为最新权威未实施清单。
