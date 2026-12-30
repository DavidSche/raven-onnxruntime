# 0023 视觉模型几何/掩码/ONNX 布局共享与 SAM3 工具统一

- 状态：Accepted
- 日期：2026-12-30
- 阶段：Phase 22（Phase 21 后续切片）

## 背景

Phase 20/21 已完成六个方形输入模型包的预处理与 ONNX 元数据扫描共享、GroundingDINO/
Grounded-SAM2 文本编码输入共享以及真实 ONNX 视觉回归门禁，但跨包仍存在一批同语义 helper：

- `edgecrafter`/`ltdetr`/`rfdetr`/`dfine`/`groundingdino`/`groundedsam2` 各自维护
  `imageParams{origW, origH}`、`sigmoid`、`boxCxcywhToXyxy`/`boxXyxyToOrigScale`、
  `resizeMask` 和 `colorGray255`；
- `edgecrafter`/`ltdetr`/`rfdetr`/`dfine` 各自维护模型名到输入分辨率表以及 3D/4D 输入
  形状解析包装；
- `yolov11`/`yolo26` 各自复制标准 `sigmoid`，`sam3`/`efficientsam3` 的 `utils.go`
  逐行相同（`preprocessImage`、`fastExp` 多项式 `sigmoid`、`upscaleMaskLogits`）。

这些副本中有些必须保持行为差异：`sam3`/`efficientsam3` 使用 10 次平方的近似指数而非
`math.Exp`；`dfine.resizeMask` 输入已是概率，而 `edgecrafter`/`rfdetr` 输入是 logits；
`yolov11`/`yolo26` 的 `imageParams` 带 letterbox 的 `scale/padX/padY`，
`depth_anything3` 的 `imageParams` 带 `newW/newH`。本阶段只抽取真正相同的实现，并把
必须显式保留的语义差异写成参数/独立包，不改模型、图、权重、manifest 或 M6 阈值。

## 决策

1. **新增共享内部包 `vision/internal/modelutil`**
   - 依赖边界：仅标准库（`image`、`image/color`、`math`、`strconv`、`strings`）与
     `vision/internal/onnxmeta`，不导入任何模型包或 `vision` 根包，避免循环依赖；位于
     `vision/internal` 下不扩大公共 API，且遵循 Go internal 规则不被 `tools/` 导入。
   - `types.go`：`SquareImageParams{OrigW, OrigH int}` 作为六个方形输入模型包
     `imageParams` 的类型别名唯一契约；字段名统一为导出 `OrigW`/`OrigH`，同步更新
     14 个引用文件的字段访问与复合字面量。
   - `geometry.go`：
     - `Sigmoid(x float32) float32` 保持 `1/(1+exp(-x))` 原表达式（位级一致）；
     - `BoxCxcywhToXyxy` 与 `BoxXyxyToOrigScale` 保持历史取整/裁剪/坐标缩放算法；
     - `MaskActivation`（`MaskProbability` / `MaskLogits`）使 `ResizeMask` 的激活语义
       显式化：`edgecrafter`/`rfdetr` 传 `MaskLogits`（内部 `Sigmoid`），`dfine` 传
       `MaskProbability`（不再二次 sigmoid），阈值判断保持严格 `>`；
     - `colorGray255` 常量删除，统一由 `ResizeMask` 内部 `color.Gray{Y: 255}` 构造。
   - `onnx.go`：
     - 合并 `ecModelResolutions`/`ltdetrModelResolutions`/`rfdetrModelResolutions`/
       `dfineModelResolutions` 为 `knownResolution(family, modelPath)`，保持不区分大小写的
       子串匹配与既有条目/取值（RF-DETR 含 `seg-nano 312`、`nano 384`、`xlarge 700`、
       `xxlarge 880` 等）；
     - `InputShapeMode` 保留各模型历史解析形态：edgecrafter/rfdetr 为 `ShapeMode4D`、
       ltdetr 为 `ShapeMode3D`、dfine 为 `ShapeMode4DOr3D`；
     - `ResolveModelInputSize(modelPath, family, mode, allowMetadataResolution, fallback)`
       固定优先级为：已知模型名表 → 图输入维度（同时得到动态 batch）→（仅 RF-DETR 且
       图解析成功时）ONNX metadata `resolution` → fallback `640, dynamic=false`；RF-DETR
       的 metadata 回退不改变已解析出的动态 batch 标志；
     - 保留模型包中既有测试使用的薄包装（`detectInputSize*`/`parseOnnxInputSize*` 等），
       删除 dfine 中未被引用的 `parseOnnxInputSizeAndDynamicBatch` 包装。

2. **新增共享内部包 `vision/internal/sam3util`**
   - 合并 `sam3`/`efficientsam3` 逐行相同的 `utils.go`：`PreprocessImage`、`Sigmoid`
     （含私有 10 次平方 `fastExp`）、`UpscaleMaskLogits`，阈值参数由调用包传入其
     `maskThreshold`（当前两者均为 `0.0`，但保持包级常量边界）。
   - 保留 `sam3` 与 `efficientsam3` 各自的包装函数名与输入名/引擎逻辑不变；该近似
     sigmoid 不并入 `modelutil.Sigmoid`，避免改变两个模型的数值输出。
   - 该包仅依赖标准库 `image`，同样不被 `tools/` 导入。

3. **有意的未合并项**
   - `vision/yolov11` 与 `vision/yolo26` 的 `imageParams{origW, origH, scale, padX, padY}`
     属于 letterbox 几何，不是方形输入记录；本次只将两者的标准 `sigmoid` 委托给
     `modelutil.Sigmoid`，不同字段结构暂不强行合并。
   - `vision/depth_anything3` 的 `imageParams{origW, origH, newW, newH}` 语义不同，保持
     原样；`sam2` 的归一化/最近邻 upscale 与 `sam3` 不同，保持原样。

4. **测试与行为回归**
   - `vision/internal/modelutil/geometry_test.go`：以本地参考实现逐位比较
     `Sigmoid`、验证框转换、`ResizeMask` 双激活模式（含 `empty_box`、超出图像、
     负边界 logits）及阈值边界（严格 `>`）。
   - `vision/internal/modelutil/onnx_test.go`：以文件内构造的最小 protobuf 模型覆盖
     3D/4D/4DOr3D 形态、动态 batch、缺失文件、metadata 解析与 `ResolveModelInputSize`
     全部优先级分支（含 RF-DETR metadata 回退保留动态 batch、未知模型族仍可解析）。
   - `vision/internal/sam3util/sam3util_test.go`：参考实现逐位 parity 覆盖预处理、快速
     sigmoid、logits 放大（含退化尺寸、阈值边界）。
   - 既有模型包 `utils_test.go`/`dfine_*_test.go` 与真实 ONNX 回归保持不变并通过。
   - 重新运行 `tools/vlm_m21/visionreg` 生成临时报告，通过 `visionregcheck` 且与冻结的
     `tools/vlm_m5/out/phase21_vision_regression.json` 比较 11 个 case 的全部核心字段
     （排除 `generated_at`/`predict_ms`）完全一致，证明委托重构未改变真实推理输出与
     预处理摘要。

## 影响与边界

- 不修改 `manifest.json`、ONNX 图/权重、`graph_contract_version`、M6 golden/阈值、
  `vision/vlm` 运行时与 mask 逻辑、`tools/vlm_m13/m15/m16/m18` 历史树/报告、`vendor/`、
  第三方 `include/` C 头文件；不创建 git commit。
- 所有新增 helper 均位于 `vision/internal` 或保持包内未导出包装，无公共 API 变化。
- `modelutil` 与 `sam3util` 的依赖仅标准库 + `onnxmeta`，`ort` 保持零 CGO 且不导入
  `vision`，`vision/wevisone` 仍不导入 `vision/qwen3vl`。
- 真实推理证据仅复跑 Phase 21 的 11 个 CPU ONNX case；未新增 GPU 视觉回归，未运行
  `sam3`/`efficientsam3` 真实模型推理（本阶段以逐位参考单测验证共享 helper 等价）；
  `yolov11`/`yolo26` 仅验证纯 Go sigmoid 委托（无真实模型回归变化）。
- 不宣称 `edgecrafter`/`dfine_seg` 的真实图 batch 限制已修复，也不宣称 GroundingDINO/
  Grounded-SAM2 已具备模型资产。

## 备选方案

- 把 helper 导出到 `vision` 公共包：会扩大公共 API 且引入模型包依赖根包的风险，未采用。
- 将 `sam3` 快速 sigmoid 并入 `modelutil.Sigmoid`：数值语义不同，会改变 mask 输出，未采用。
- 用布尔参数替代 `MaskActivation`：可读性差且容易在调用点误传，未采用。
- 强行统一 yolo/depth 的 `imageParams`：字段语义不同，会造成 letterbox/缩放字段伪共享，
  未采用；列为后续候选。
- 为本阶段新增独立回归工具树：无新模型/新能力，直接复用 Phase 21 真实回归与门禁重跑
  足以验证行为保持，未采用。

## 证据位置

- 新包与单测：`vision/internal/modelutil/{types.go,geometry.go,onnx.go,geometry_test.go,onnx_test.go}`、
  `vision/internal/sam3util/{sam3util.go,sam3util_test.go}`。
- 委托改动：`vision/{edgecrafter,ltdetr,rfdetr}/utils.go`、`vision/dfine/{utils.go,config.go}`、
  `vision/groundingdino/{utils.go,engine.go}`、`vision/groundedsam2/{utils.go,engine.go}`、
  `vision/sam3/utils.go`、`vision/efficientsam3/utils.go`、`vision/yolov11/utils.go`、
  `vision/yolo26/util.go`，以及 `OrigW`/`OrigH` 字段迁移涉及的引擎/测试文件。
- 验证证据：`tools/vlm_m5/out/phase22_validation.log`、`tools/vlm_m5/out/phase22_sha256sums.txt`
  （含纯 Go/真实 ONNX 回归/gofmt/go vet/golangci-lint/import 边界/历史哈希选择性校验结果）；
  详细报告 `doc/vlm_phase22_vision_helper_dedup_report.md`。
