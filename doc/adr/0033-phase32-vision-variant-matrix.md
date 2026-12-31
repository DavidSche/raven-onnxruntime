# ADR 0033: 视觉模型变体回归矩阵、冻结资产哈希与纯 Go 门禁

- **状态**：Accepted
- **日期**：2026-12-31
- **适用阶段**：Phase 32（Phase 31 §3 第 6 项“更多 YOLO/分割变体”视觉回归
  矩阵缺口补齐）

## 背景

Phase 21–24 已为 `vision/yolov11`、`vision/yolo26`、`vision/rfdetr` 等视觉
包建立了 live 回归 runner 与 checker 源码；`tools/vlm_m21/out` 与
`tools/vlm_m23/out` 无冻结 JSON，Phase 23 冻结报告位于
`tools/vlm_m5/out/phase23_vision_regression*.json`，仅覆盖 8 个 YOLO n
case（det/seg/obb/pose），RF-DETR segmentation 仅覆盖 small；分类（cls）
任务、其余尺寸（s/m/l/x）、YOLO26 不同尺寸的静态/动态输入适配以及
RF-DETR segmentation 全 7 尺寸没有可重放的冻结基线。Phase 31 报告 §3
第 6 项明确将“更多 YOLO/分割变体”列为未实施任务。

本地 `models/yolo11/`、`models/yolo26/`、`models/rfdetr/` 资产齐全，适合
以真实 live CPU 推理建立 I/O 与确定性输出回归矩阵。本轮严格不修改任何
模型制品/ONNX 图/权重/manifest/阈值/M6 golden/冻结历史报告/既有生产源码
或被 m5/m6 源码哈希引用的文件。

## 决策

### 1. `m32-vision-variant-matrix-v1` 57 case 变体矩阵

- 新增 `tools/vlm_m32/internal/matrix`：
  - `catalog_frozen.go` 由本地资产生成，固定 57 个 ONNX 资产的 SHA-256
    （YOLO11 25 + YOLO26 25 + RF-DETR seg 7）与 3 张示例图的 SHA-256；
  - `report.go` 定义 schema `m32-vision-variant-matrix-v1`，显式声明
    `method="live_cpu_inference_of_available_local_onnx_assets"`、预处理
    契约、范围与 4 条 limitations；`ExpectedCases` 固定 57 条有序 case
    （YOLO11 5 尺寸×5 任务 → YOLO26 5 尺寸×5 任务 → RF-DETR seg 7 尺寸）；
  - `ValidateBasic` 校验 schema/tool/method/RFC3339 时间/根目录/预处理
    契约/范围/limitations 逐句文案/57 case 顺序与字段/frozen 模型与图片
    SHA/`ModelBytes>=1_000_000`/ONNX 输入维度契约（batch/channel/spatial 与
    `InputSize`/`ConfiguredInputSize`/`DynamicBatch`/`DynamicSpatial`
    一致）/预测与掩码计数规则（cls 固定 top-5 且无 mask；seg `SegMasks ==
    Predictions > 0` 且 `MaskPixels > 0`；其他任务无 mask）/SHA-256 格式/
    `PredictMS` 有限且非负。
- **重复资产诚实排除**：`models/yolo26n.onnx` 与
  `models/yolo26/yolo26n-vehicle.onnx` 都与
  `models/yolo26/yolo26n.onnx` 字节完全一致（SHA-256
  `f272a48d9f74741a6e6ad90a46d6088c8b0b10abdb223037fe85b64719512fbb`）。
  因此不将其列为独立变体，也不声称存在自定义单类 vehicle 模型；最终矩阵
  为 57 个互异 ONNX 资产（57 个互异模型 SHA），并在 limitations 与报告中
  如实披露这两个冗余文件。早期草稿曾为 `yolo26n-vehicle.onnx` 以
  `NumClasses=1` 建立单类 case，发现字节重复后已删除并重跑 live 矩阵。
- **输入契约**：YOLO11 全静态（det/seg/pose 640、obb 1024、cls 224）；
  YOLO26 n/s/m/l 输入动态，按 configured 1280（cls 224）运行并标记
  `DynamicBatch=DynamicSpatial=true`、`OnnxInputDims=[-1,3,-1,-1]`；
  YOLO26 x 为静态资产，自动适配 ONNX 静态形状（det/seg/pose 640、obb 1024、
  cls 224），报告保留 `ConfiguredInputSize=1280`、`InputSize=effective`、
  `Dynamic*=false`；RF-DETR seg 为静态资产，尺寸依次为 nano 312、small
  384、medium 432、preview 432、large 504、xlarge 624、xxlarge 768。
- 因 Go internal 规则禁止 `tools/` 导入 `vision/internal/onnxmeta`，且后者
  属既有冻结 `vision/` 包，`matrix/onnxshape.go` 自带最小 protobuf reader
  仅解析 ModelProto input dims（数值 dim 保留，符号维度映射为 -1），在
  runner 与 checker 双侧由 `ValidateBasic` 校验。

### 2. live runner 与预处理/输出哈希

- `tools/vlm_m32/variantmatrix` 逐 case 校验 frozen 模型/图片 SHA、解析
  ONNX input dims、对实际预处理输入 compute `PreprocessSHA256`：
  YOLO 用 `vision.FillCHWWithLetterbox` + `DefaultPreprocessConfig()`（cls
  使用 `examples/test.png`、det/seg/pose 使用 `person.jpg`、obb 使用
  `ship.jpg`）；RF-DETR seg 使用 `vision.PreprocessSquare` +
  `SquareResizeTorchBilinear` + `DefaultImageNetPreprocessConfig()`（输入
  `test.png`）。
- 通过真实生产引擎构造并 `Predict`：`vision/yolov11` 的 Det/Seg/Cls/Pose/
  OBB、`vision/yolo26` 的同五类引擎（cls 指定 top-5）、`vision/rfdetr` 的
  Seg 引擎。每个 case 记录预测数、seg mask 数、mask 非零像素数、输出张量
  哈希与单次 live `predict_ms`；输出哈希函数与 Phase 21/23 现有
  `visionreg` runner 保持同家族口径（`hashDetYOLO11` 等）。
- `method` 明确为 live CPU 推理（`UseCuda=false`），`predict_ms` 是单次
  观测、不是吞吐 benchmark、不保证可复现；本矩阵只验证变体 I/O 与确定性
  输出，不做 mAP/mask 质量/GT 对照或 VLM 基准，不修改任何冻结制品。

### 3. 纯 Go 门禁与 CI

- 新增 `tools/vlm_m32/variantmatrixcheck`：`DisallowUnknownFields()` 封闭
  schema 解码并拒绝尾部 JSON，调用 `matrix.ValidateBasic`，支持
  `-report` 与 `-expected-sha256`；测试锁定冻结报告 SHA、关键 case 断言与
  mutation（含重复 vehicle 不得出现、duplicate limitation 不可改写），以及
  封闭 schema 未知字段/尾部 JSON 拒绝。
- `internal/matrix` 测试覆盖 `ExpectedCases` 数量/顺序/家族-任务分布（每个
  family/task 固定 5，RF-DETR seg 固定 7，无 vehicle task）、合法 fixture
  与 47 项 schema mutation、SHA 格式与 protobuf dims 解析（静态/动态/损坏
  输入）。
- `.github/workflows/ci.yml` 在 Phase 31 步骤之后新增 Phase 32 门禁步骤：
  报告缺失时 skip；存在时运行 `variantmatrixcheck -report`（报告自身绑定
  frozen 资产哈希，不依赖模型 manifest，因此 fork 检出与无资产 CI 均可
  自洽校验）。

## 结果

- 冻结报告 `tools/vlm_m32/out/yolo_family_variant_matrix.json`（62449
  bytes，SHA-256
  `1b11783d839ce859f84f8ad0ee9940474e988eb44b297a0ea0f2fbcd5707faad`，
  `generated_at=2026-12-31T03:03:35Z`）：57/57 case 在 CPU EP 上 live 推理
  成功，runner 写出前 `ValidateBasic` 通过；57 个互异模型
  SHA、57 个互异输出哈希、11 个互异预处理哈希；模型总字节
  5,257,611,267（最小 `yolo26_det_n` 10,416,236 bytes，最大 `yolo26_seg_x`
  251,680,720 bytes）。
- 输出计数：det 10 case 预测 2–4；seg 17 case 预测/mask 1–4，mask 非零像素
  207,879–521,765；cls 10 case 恒为 top-5 且无 mask；pose 10 case 预测 1–2；
  obb 10 case 稠密候选 54–59。YOLO n 尺寸与 Phase 23 既有回归口径一致：
  `yolov11_det_n=3`、`yolov11_seg_n=2`、`yolov11_obb_n=57`、
  `yolov11_pose_n=2`、`yolo26_det_n=2`、`yolo26_seg_n=3`、
  `yolo26_obb_n=55`、`yolo26_pose_n=2`。
- 单次 live `predict_ms` 之和 28,702.214 ms（仅观测值，非 benchmark）：
  YOLO11 25 case 合计 6,715.294 ms（最大 `yolov11_obb_x` 1,246.99 ms）；
  YOLO26 25 case 合计 17,375.781 ms（最大 `yolo26_seg_l` 1,861.27 ms）；
  RF-DETR seg 7 case 合计 4,611.139 ms（最大 `rfdetr_seg_xxlarge`
  2,042.87 ms）。
- 未修改任何模型/ONNX/权重/manifest（SHA 仍 `671924b9…`）/
  `graph_contract_version=3`/M6 golden/阈值/Phase 1–24、27–31 冻结报告或
  既有生产源码；m32 位于 `tools/vlm_m32`，不在 m5/m6 源码哈希 ROOTS 内。
- 剩余任务见 `doc/vlm_phase32_vision_variant_matrix_report.md` §4。
