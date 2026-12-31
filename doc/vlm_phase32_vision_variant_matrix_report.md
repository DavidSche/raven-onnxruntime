# Phase 32 视觉模型变体回归矩阵报告（2026-12-31）

本阶段在**不修改模型制品、ONNX 图、权重、`manifest.json`、M6 golden/阈值、
Phase 1–24 与 Phase 27–31 任何冻结报告，以及既有 `vision/` 生产代码或源码
哈希引用文件**的前提下，补齐 Phase 31 §3 第 6 项遗留的“更多 YOLO/分割
变体”视觉回归矩阵缺口：新增 `tools/vlm_m32`，以 live CPU 推理覆盖本地
YOLO11/YOLO26 全五任务全五尺寸与 RF-DETR segmentation 全七尺寸共 **57 个
互异 ONNX 资产**，并将结果冻结为 `m32-vision-variant-matrix-v1` JSON 报告
与纯 Go CI 门禁。

## 1. 范围与实现

### 1.1 覆盖矩阵与重复资产排除

| family/package | tasks | sizes | cases | 输入/预处理契约 |
|---|---|---|---:|---|
| YOLO11 (`vision/yolov11`) | det/seg/cls/pose/obb | n/s/m/l/x | 25 | 全静态；det/seg/pose 640、obb 1024、cls 224；`FillCHWWithLetterbox` + `DefaultPreprocessConfig()` |
| YOLO26 (`vision/yolo26`) | det/seg/cls/pose/obb | n/s/m/l/x | 25 | n/s/m/l 动态，configured 1280（cls 224）；x 静态自动适配（det/seg/pose 640、obb 1024、cls 224）；同上预处理 |
| RF-DETR seg (`vision/rfdetr`) | seg | nano/small/medium/preview/large/xlarge/xxlarge | 7 | 静态；312/384/432/432/504/624/768；`PreprocessSquare` + `SquareResizeTorchBilinear` + `DefaultImageNetPreprocessConfig()` |

- 图像固定：YOLO det/seg/pose 用 `examples/person.jpg`（1280×720），cls 用
  `examples/test.png`（800×534），obb 用 `examples/ship.jpg`（963×681），
  RF-DETR seg 用 `examples/test.png`（800×534）。3 张图 SHA-256 与 57 个
  ONNX 资产 SHA-256 均冻结在 `internal/matrix/catalog_frozen.go`。
- **重复资产诚实排除**：`models/yolo26n.onnx` 与
  `models/yolo26/yolo26n-vehicle.onnx` 均与
  `models/yolo26/yolo26n.onnx` 字节完全一致（SHA-256
  `f272a48d9f74741a6e6ad90a46d6088c8b0b10abdb223037fe85b64719512fbb`）。
  两者不列为独立变体，也不声称存在自定义单类 vehicle 模型；报告
  limitations 逐句记录该事实。因此矩阵是 57 case（57 个互异模型 SHA），
  不是 58。早期草稿曾为 `yolo26n-vehicle.onnx` 以 `NumClasses=1` 建单类
  case，发现字节重复后删除该 case 并重新运行完整 live 矩阵。
- YOLO26 n/s/m/l 动态资产：`ConfiguredInputSize=1280`（cls 224）、
  `InputSize=1280`（cls 224）、`DynamicBatch=DynamicSpatial=true`、
  `OnnxInputDims=[-1,3,-1,-1]`；YOLO26 x 静态资产：
  `ConfiguredInputSize=1280`（cls 224）、有效 `InputSize` 按任务为
  640/1024/224、`Dynamic*=false`、`OnnxInputDims=[1,3,N,N]`。

### 1.2 Schema 与 runner

- `tools/vlm_m32/internal/matrix/report.go` 定义 schema
  `m32-vision-variant-matrix-v1`，显式声明
  `method="live_cpu_inference_of_available_local_onnx_assets"`、预处理契约、
  范围与 4 条 limitations；`ExpectedCases` 固定 57 条有序 case；
  `ValidateBasic` 校验身份/时间/根目录/契约/limitations 文案/case 逐字段/
  frozen 模型与图片 SHA/`ModelBytes>=1_000_000`/ONNX dims 与输入尺寸及动态
  标记一致/预测与掩码计数规则（cls 固定 `ClassificationTopK=5` 且无 mask；
  seg `SegMasks==Predictions>0`、`MaskPixels>0`；其余任务无 mask）/SHA 格式/
  `PredictMS` 有限非负。
- `tools/vlm_m32/internal/matrix/onnxshape.go` 自带最小 protobuf reader 解析
  ModelProto input dims（数值 dim 保留、符号 dim 映射为 -1）：因 Go
  internal 规则禁止 `tools/` 导入已冻结的 `vision/internal/onnxmeta`，且
  m32 不改既有 `vision/` 包。
- `tools/vlm_m32/variantmatrix` live runner 逐 case 校验 frozen 模型/图片
  SHA、解析 ONNX dims 并校验输入契约、计算实际预处理输入的
  `PreprocessSHA256`、构造生产引擎执行单次 `Predict`、记录
  `predictions/seg_masks/mask_pixels/output_sha256/predict_ms`，写出前再次
  `ValidateBasic`；哈希与掩码像素计数函数沿用 Phase 21/23 visionreg 同家族
  口径。
- `tools/vlm_m32/variantmatrixcheck` 纯 Go 门禁：封闭 schema（
  `DisallowUnknownFields()`）并拒绝尾部 JSON，执行 `ValidateBasic`，支持
  `-report` 和 `-expected-sha256`；测试锁定冻结报告 SHA、关键 case 断言、
  duplicate vehicle 不得出现、47 项 schema mutation、13 项 checker mutation 与封闭
  schema 拒绝。`.github/workflows/ci.yml` 在 Phase 31 步骤后新增门禁：报告
  缺失时 skip，存在时直接校验（报告内已冻结资产哈希，不依赖模型 manifest）。

## 2. 冻结 live 结果

- 报告：`tools/vlm_m32/out/yolo_family_variant_matrix.json`，62,449 bytes，
  SHA-256
  `1b11783d839ce859f84f8ad0ee9940474e988eb44b297a0ea0f2fbcd5707faad`，
  `generated_at=2026-12-31T03:03:35Z`；`method=
  live_cpu_inference_of_available_local_onnx_assets`（显式 live CPU，
  `UseCuda=false`）。
- 57/57 case 完成推理，runner 写出前 `ValidateBasic` 通过；57 个互异模型
  SHA、57 个互异输出哈希、11 个互异预处理哈希；模型总字节
  5,257,611,267（最小 `yolo26_det_n` 10,416,236 bytes，最大 `yolo26_seg_x`
  251,680,720 bytes）。
- YOLO n 尺寸输出计数与 Phase 23 既有 8 个回归用例口径一致：
  `yolov11_det_n=3`、`yolov11_seg_n=2`、`yolov11_obb_n=57`、
  `yolov11_pose_n=2`、`yolo26_det_n=2`、`yolo26_seg_n=3`、
  `yolo26_obb_n=55`、`yolo26_pose_n=2`。分类为 top-5 logits 输出，不包含
  类别语义准确率声明；boxes/masks/poses 无 GT 对照。

### 2.1 家族/任务汇总（单次 live `predict_ms`，非 benchmark）

| family | cases | predict_ms 合计 | 最大 case / ms |
|---|---:|---:|---|
| YOLO11 | 25 | 6,715.294 | `yolov11_obb_x` / 1,246.99 |
| YOLO26 | 25 | 17,375.781 | `yolo26_seg_l` / 1,861.27 |
| RF-DETR seg | 7 | 4,611.139 | `rfdetr_seg_xxlarge` / 2,042.87 |

| task | cases | predictions 范围 | masks / mask_pixels | predict_ms 最小 / 中位 / 最大 |
|---|---:|---|---|---|
| det | 10 | 2–4 | 0 / 0 | 64.82 / 325.78 / 1,423.54 |
| seg | 17 | 1–4 | masks 1–4；mask_pixels 207,879–521,765 | 117.61 / 403.32 / 2,042.87 |
| cls | 10 | 5（固定 top-5） | 0 / 0 | 7.26 / 23.22 / 38.34 |
| pose | 10 | 1–2 | 0 / 0 | 71.44 / 334.56 / 1,424.60 |
| obb | 10 | 54–59 | 0 / 0 | 150.79 / 650.89 / 1,403.94 |

总单次 `predict_ms` 之和 28,702.214 ms（仅单次 live 观测，不构成吞吐
benchmark，也不保证可复现）。RF-DETR seg 7 个尺寸均输出 1 个 mask，mask
非零像素约 33.7–34.0 万；OBB 在 `ship.jpg` 上输出 54–59 个候选（示例图稠密
候选，未做 GT/阈值过滤，不代表精度）。YOLO26 x 静态适配与 n/s/m/l 动态
1280 路径均通过 ONNX dims/输入契约校验。

### 2.2 全部 57 case 明细

| case | package | task | input | dynamic(batch/spatial) | image | preds | masks | mask_px | predict_ms |
|---|---|---|---:|---|---|---:|---:|---:|---:|
| `yolov11_det_n` | `vision/yolov11` | det | 640 | F/F | person.jpg | 3 | 0 | 0 | 64.82 |
| `yolov11_seg_n` | `vision/yolov11` | seg | 640 | F/F | person.jpg | 2 | 2 | 389809 | 117.61 |
| `yolov11_cls_n` | `vision/yolov11` | cls | 224 | F/F | test.png | 5 | 0 | 0 | 8.06 |
| `yolov11_pose_n` | `vision/yolov11` | pose | 640 | F/F | person.jpg | 2 | 0 | 0 | 71.44 |
| `yolov11_obb_n` | `vision/yolov11` | obb | 1024 | F/F | ship.jpg | 57 | 0 | 0 | 150.79 |
| `yolov11_det_s` | `vision/yolov11` | det | 640 | F/F | person.jpg | 3 | 0 | 0 | 102.41 |
| `yolov11_seg_s` | `vision/yolov11` | seg | 640 | F/F | person.jpg | 3 | 3 | 408025 | 165.37 |
| `yolov11_cls_s` | `vision/yolov11` | cls | 224 | F/F | test.png | 5 | 0 | 0 | 13.84 |
| `yolov11_pose_s` | `vision/yolov11` | pose | 640 | F/F | person.jpg | 2 | 0 | 0 | 118.16 |
| `yolov11_obb_s` | `vision/yolov11` | obb | 1024 | F/F | ship.jpg | 57 | 0 | 0 | 247.51 |
| `yolov11_det_m` | `vision/yolov11` | det | 640 | F/F | person.jpg | 4 | 0 | 0 | 215.97 |
| `yolov11_seg_m` | `vision/yolov11` | seg | 640 | F/F | person.jpg | 4 | 4 | 413131 | 366.93 |
| `yolov11_cls_m` | `vision/yolov11` | cls | 224 | F/F | test.png | 5 | 0 | 0 | 25.35 |
| `yolov11_pose_m` | `vision/yolov11` | pose | 640 | F/F | person.jpg | 2 | 0 | 0 | 206.35 |
| `yolov11_obb_m` | `vision/yolov11` | obb | 1024 | F/F | ship.jpg | 57 | 0 | 0 | 635.26 |
| `yolov11_det_l` | `vision/yolov11` | det | 640 | F/F | person.jpg | 3 | 0 | 0 | 227.65 |
| `yolov11_seg_l` | `vision/yolov11` | seg | 640 | F/F | person.jpg | 3 | 3 | 408199 | 356.87 |
| `yolov11_cls_l` | `vision/yolov11` | cls | 224 | F/F | test.png | 5 | 0 | 0 | 22.37 |
| `yolov11_pose_l` | `vision/yolov11` | pose | 640 | F/F | person.jpg | 2 | 0 | 0 | 229.45 |
| `yolov11_obb_l` | `vision/yolov11` | obb | 1024 | F/F | ship.jpg | 56 | 0 | 0 | 666.52 |
| `yolov11_det_x` | `vision/yolov11` | det | 640 | F/F | person.jpg | 4 | 0 | 0 | 393.14 |
| `yolov11_seg_x` | `vision/yolov11` | seg | 640 | F/F | person.jpg | 4 | 4 | 406027 | 614.43 |
| `yolov11_cls_x` | `vision/yolov11` | cls | 224 | F/F | test.png | 5 | 0 | 0 | 35.31 |
| `yolov11_pose_x` | `vision/yolov11` | pose | 640 | F/F | person.jpg | 2 | 0 | 0 | 412.69 |
| `yolov11_obb_x` | `vision/yolov11` | obb | 1024 | F/F | ship.jpg | 56 | 0 | 0 | 1246.99 |
| `yolo26_det_n` | `vision/yolo26` | det | 1280 | T/T | person.jpg | 2 | 0 | 0 | 258.42 |
| `yolo26_seg_n` | `vision/yolo26` | seg | 1280 | T/T | person.jpg | 3 | 3 | 521765 | 403.32 |
| `yolo26_cls_n` | `vision/yolo26` | cls | 224 | T/T | test.png | 5 | 0 | 0 | 7.26 |
| `yolo26_pose_n` | `vision/yolo26` | pose | 1280 | T/T | person.jpg | 2 | 0 | 0 | 271.04 |
| `yolo26_obb_n` | `vision/yolo26` | obb | 1280 | T/T | ship.jpg | 55 | 0 | 0 | 251.62 |
| `yolo26_det_s` | `vision/yolo26` | det | 1280 | T/T | person.jpg | 2 | 0 | 0 | 513.86 |
| `yolo26_seg_s` | `vision/yolo26` | seg | 1280 | T/T | person.jpg | 2 | 2 | 207879 | 749.40 |
| `yolo26_cls_s` | `vision/yolo26` | cls | 224 | T/T | test.png | 5 | 0 | 0 | 13.60 |
| `yolo26_pose_s` | `vision/yolo26` | pose | 1280 | T/T | person.jpg | 2 | 0 | 0 | 541.31 |
| `yolo26_obb_s` | `vision/yolo26` | obb | 1280 | T/T | ship.jpg | 54 | 0 | 0 | 516.88 |
| `yolo26_det_m` | `vision/yolo26` | det | 1280 | T/T | person.jpg | 2 | 0 | 0 | 1065.36 |
| `yolo26_seg_m` | `vision/yolo26` | seg | 1280 | T/T | person.jpg | 3 | 3 | 425712 | 1614.54 |
| `yolo26_cls_m` | `vision/yolo26` | cls | 224 | T/T | test.png | 5 | 0 | 0 | 24.08 |
| `yolo26_pose_m` | `vision/yolo26` | pose | 1280 | T/T | person.jpg | 2 | 0 | 0 | 1205.52 |
| `yolo26_obb_m` | `vision/yolo26` | obb | 1280 | T/T | ship.jpg | 59 | 0 | 0 | 1173.56 |
| `yolo26_det_l` | `vision/yolo26` | det | 1280 | T/T | person.jpg | 4 | 0 | 0 | 1423.54 |
| `yolo26_seg_l` | `vision/yolo26` | seg | 1280 | T/T | person.jpg | 2 | 2 | 248669 | 1861.27 |
| `yolo26_cls_l` | `vision/yolo26` | cls | 224 | T/T | test.png | 5 | 0 | 0 | 25.74 |
| `yolo26_pose_l` | `vision/yolo26` | pose | 1280 | T/T | person.jpg | 1 | 0 | 0 | 1424.60 |
| `yolo26_obb_l` | `vision/yolo26` | obb | 1280 | T/T | ship.jpg | 55 | 0 | 0 | 1403.94 |
| `yolo26_det_x` | `vision/yolo26` | det | 640 | F/F | person.jpg | 4 | 0 | 0 | 404.79 |
| `yolo26_seg_x` | `vision/yolo26` | seg | 640 | F/F | person.jpg | 3 | 3 | 397606 | 598.91 |
| `yolo26_cls_x` | `vision/yolo26` | cls | 224 | F/F | test.png | 5 | 0 | 0 | 38.34 |
| `yolo26_pose_x` | `vision/yolo26` | pose | 640 | F/F | person.jpg | 2 | 0 | 0 | 398.08 |
| `yolo26_obb_x` | `vision/yolo26` | obb | 1024 | F/F | ship.jpg | 58 | 0 | 0 | 1186.82 |
| `rfdetr_seg_nano` | `vision/rfdetr` | seg | 312 | F/F | test.png | 1 | 1 | 337286 | 128.58 |
| `rfdetr_seg_small` | `vision/rfdetr` | seg | 384 | F/F | test.png | 1 | 1 | 338601 | 230.57 |
| `rfdetr_seg_medium` | `vision/rfdetr` | seg | 432 | F/F | test.png | 1 | 1 | 339448 | 333.97 |
| `rfdetr_seg_preview` | `vision/rfdetr` | seg | 432 | F/F | test.png | 1 | 1 | 340097 | 314.45 |
| `rfdetr_seg_large` | `vision/rfdetr` | seg | 504 | F/F | test.png | 1 | 1 | 339069 | 517.33 |
| `rfdetr_seg_xlarge` | `vision/rfdetr` | seg | 624 | F/F | test.png | 1 | 1 | 340062 | 1043.38 |
| `rfdetr_seg_xxlarge` | `vision/rfdetr` | seg | 768 | F/F | test.png | 1 | 1 | 339423 | 2042.87 |

## 3. 校验命令与结果

- `GOCACHE=E:/tmp-gocache go test -count=1 ./tools/vlm_m32/...`
- `GOCACHE=E:/tmp-gocache go run ./tools/vlm_m32/variantmatrixcheck -report tools/vlm_m32/out/yolo_family_variant_matrix.json`
  → OK，报告 SHA `1b11783d…7faad`、cases=57，11 组 package/task 计数输出
  正确。
- live 生成命令（需 ORT DLL 与本地 `models/`/`examples/`）：
  `RAVEN_ORT_LIB_PATH=E:/study-place/Davidche/2026/raven/lib/onnxruntime-win-x64-gpu_cuda12-1.32.0/lib/onnxruntime.dll go run ./tools/vlm_m32/variantmatrix -out tools/vlm_m32/out/yolo_family_variant_matrix.json`
  （CPU EP，`UseCuda=false`）。
- 收尾统一执行 `gofmt -l tools/vlm_m32`、`go vet ./tools/vlm_m32/...`、
  `go build ./...`、`go test -count=1 ./tools/vlm_m32/...`、
  `golangci-lint run --timeout=5m`、`git diff --check` 与 CRLF 扫描。
- 既有冻结报告/制品哈希复核：manifest SHA 仍
  `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`
  （`graph_contract_version=3`）；m27 `9101f485…`、m28 `8dddb0f2…`、m29
  `73f0cdf5…`、m30 `9da93bcd…`、m31 `6b8609dd…` 均未改动。未修改 m5/m6
  源码哈希引用的任何文件（m32 位于 `tools/vlm_m32`，不在
  `02_hash_sources.py` 的 ROOTS 内）。

## 4. 下一阶段未实现任务（截至 Phase 32）

1. **混合 CUDA mask decoder 图级/模型级优化与官方 batch 语义**：Phase 31
   实测单 mask CPU 解码 18.18 s、占 segmentation total 约 96.5%；该瓶颈与
   官方 decoder batch 分块语义评估仍需模型级工作/重导出与冻结报告重签，
   当前全 CPU mask decoder 全量 94 图评测耗时约 21 分钟。
2. **其余真实人工标注数据集与能力签署**：完整 5000 图 COCO benchmark、官方
   mask AP/AR、全部 80 类、OCR、Referring、Counting-points、VQA、Matting
   仍缺人工 GT/资产与签署；现有 mask 指标仅有 person smoke 与既有
   VLM-vs-YOLO 伪参考。
3. **Qwen3-VL-4B 全链路**：阻塞，无 4B ONNX 导出资产。
4. **CUDA 量化复评**：阻塞，需 GPU 上全量 M6 golden/阈值/评测重跑并 bump
   manifest/graph-contract 版本；完整 Python M6 复核受源
   `model.safetensors` 已清理阻塞（Go golden parity 已复核）。
5. **正式任务 API 与 manifest 签署**：将 `vlm.safety` 写入制品、把
   `count_box` 纳入 `capabilities.tasks`、任务层 API 全能力签署仍需下一代
   制品 bump 并同步重签所有 manifest-bound 报告。
6. **评测工程化残留**：llama.cpp 基线（无 `llama-cli`/`*.gguf`）与端到端
   数据集流水线仍缺资产/基础设施；“更多 YOLO/分割变体”矩阵已由 Phase 32
   关闭（本地 YOLO11/YOLO26 五任务全尺寸 + RF-DETR seg 全七尺寸，共 57 个
   互异资产）。
7. **平台真机扩展与剩余资产回归**：`runtime_compat.platforms` 仍仅
   `windows-x64`；`darwin-arm64`/`linux-x64` 真实 ORT/VLM 运行时测试、
   Apple CoreML/ANE 真机成功路径未验证；`groundingdino`/`groundedsam2`/
   `efficientsam3` 模型资产回归仍缺资产/未执行；Depth-Anything-3 真实 ONNX
   回归仍受静态 518×518 与宽高比几何路径差异限制而仅有纯 Go 几何测试。
