# 0024 视觉 letterbox/depth 几何共享与 YOLO 真实 ONNX 回归基线

- 状态：Accepted
- 日期：2026-12-30
- 阶段：Phase 23（Phase 22 后续切片）

## 背景

Phase 22 已将六个方形输入模型包的 `imageParams` 统一为
`modelutil.SquareImageParams`，并刻意保留了字段结构不同的两类几何记录：
`yolov11`/`yolo26` 的 letterbox `imageParams{origW, origH, scale, padX, padY}` 与
`depth_anything3` 的 `imageParams{origW, origH, newW, newH}`。同时，Phase 22 没有新增
任何 YOLO 真实 ONNX 回归，`yolov11`/`yolo26` 仅通过纯 Go sigmoid 委托单测验证。

本阶段在不修改模型、ONNX 图/权重、`manifest.json`、图契约、M6 golden/阈值与历史
crossval 树的前提下完成两件事：

1. 把 letterbox 与 depth 的几何记录分别收敛为 `modelutil` 中的共享类型，并将可逐位
   等价替换的 box/point 映射公式委托到共享 helper；
2. 在重构前先建立 YOLO11/YOLO26 八个真实 ONNX 资产（det/seg/obb/pose × 两代）的 CPU
   回归基线，重构后重跑并与基线比对核心字段，避免“只靠单测证明未改变真实输出”。

## 决策

1. **扩展共享类型而不是复用 `SquareImageParams`**
   - 新增 `LetterboxImageParams{OrigW, OrigH int; Scale float32; PadX, PadY int}`：
     `vision/yolov11/config.go` 与 `vision/yolo26/config.go` 的 `imageParams` 改为
     `type imageParams = modelutil.LetterboxImageParams`，并迁移包内字段访问/复合字面量
     为导出字段 `OrigW`/`OrigH`/`Scale`/`PadX`/`PadY`。
   - 新增 `DepthImageParams{OrigW, OrigH, NewW, NewH int}`：
     `vision/depth_anything3/config.go` 的 `imageParams` 改为
     `type imageParams = modelutil.DepthImageParams`，引擎字段访问迁移为
     `OrigW`/`OrigH`/`NewW`/`NewH`。
   - 字段语义不同，不强行复用 `SquareImageParams`（Phase 22 的保留理由仍成立，但阶段
     目标已从“保留未合并”变为“按语义建立独立共享记录”）。

2. **只委托行为逐位等价的映射公式**
   - `LetterboxBoxToOrig(x1, y1, x2, y2, LetterboxImageParams) image.Rectangle`
     保持历史 det/seg 公式：`x1`/`y1` 下界裁剪为 0，`x2`/`y2` 上界裁剪到原图尺寸，
     全部使用 `int` 截断。
     委托点：`yolov11/engine_det.go`、`yolov11/engine_seg.go`、
     `yolo26/engine_det.go`、`yolo26/engine_pose.go`（两处候选框分支）、
     `yolo26/engine_seg.go` 的 `mapBoxToOrig` 包装（保持供既有回归测试调用）。
   - `LetterboxPointToOrig(x, y, LetterboxImageParams) image.Point`
     保持历史点映射公式：`min(max(0, int((v-pad)/scale)), orig)`。
     委托点：`yolov11/engine_obb.go` 的 `mapCornersToOrig`、
     `yolov11/engine_pose.go` 与 `yolo26/engine_pose.go` 的 `decodeKeyPoints`。
   - **明确保留的差异实现**（避免重构改变边缘像素/取整行为）：
     - `yolov11/engine_obb.go` 的 `parseCandidates` 对旋转框外接矩形使用不带裁剪的
       `int` 截断，与共享 box helper 的裁剪范围不同，保留原公式；
     - `yolov11/engine_pose.go` 的候选框使用双侧 `min(max(0,...), orig)` 裁剪，与本阶段
       box helper 的单侧裁剪在越界输入上不完全等价，保留原公式；
     - `yolo26/engine_obb.go` 的 `mapCornersToOrig` 使用 `math.Round` 取整，与
       `LetterboxPointToOrig` 的截断不同，保留原公式；
     - `yolov11`/`yolo26` 的 seg mask 反向投影（`inputX = x*scale + padX`）为逆变换，
       不属于上述 helper 的逆映射语义，保持原样。
   - `depth_anything3` 将长边缩放 + `PatchSize` 向下取整 + 零值回退逻辑抽取为包内
     `upperBoundResize(origW, origH, inputH)`，保持 518×518 输入下 `800×534 → 518×336`
     的历史几何；该行为只有一个消费者且包含 DA3 专属 patch 回退，不扩大到 `modelutil`。

3. **先建基线、再重构、后复验**
   - 新增独立工具树 `tools/vlm_m23/`（不修改/扩展 `tools/vlm_m21` 与 `tools/vlm_m18`
     等历史门禁）：
     - `tools/vlm_m23/visionreg`：schema `m23-vision-regression-v1`，CPU 运行
       `yolov11`/`yolo26` 的 det/seg/obb/pose 共 8 个真实 ONNX case；记录模型/图像 SHA-256、
       预处理摘要、源尺寸、输入尺寸/动态 batch、预测数、mask 数/像素数、输出摘要与
       `predict_ms`；输出固定字段以便门禁重算。
     - `tools/vlm_m23/visionregcheck`：仅标准库的 fail-closed 重算门禁，校验 schema/tool、
       8 个预期 case 的包/任务/模型后缀/输入尺寸/动态 batch/图像与源尺寸、64 位十六进制
       SHA-256、模型字节数下限、`predictions > 0`、seg 与非 seg 的 mask 字段规则、重复/
       缺失 case 及 `known_limitations` 深度排除条目；含 25 个变异单测，退出码 0/1/2。
   - 重构前先运行 `visionreg`，结果保存为
     `tools/vlm_m5/out/phase23_vision_regression_pre.json`；重构后正式运行保存为
     `tools/vlm_m5/out/phase23_vision_regression.json`，两者均通过 `visionregcheck`，
     并由 `Temp/phase23_compare.py` 比较除 `generated_at`/`predict_ms` 外的核心字段。
   - det/seg/pose case 使用 `examples/person.jpg`、obb case 使用 `examples/ship.jpg`；
     实测 `ship.jpg` 在默认置信度下 det/seg 输出 0 框，门禁强制 `predictions > 0`，避免
     空结果假绿。

4. **Depth-Anything-3 真实模型缺陷按事实记录**
   - 实测 `models/da3-small/da3-small_518x518.onnx` 为静态 5-D 输入
     `[batch_size,1,3,518,518]`；而 `examples/test.png`（800×534）经 DA3 历史
     `upperBoundResize` 得到 `518×336`，ORT 以
     `Got invalid dimensions for input: image for the following indices index: 3 Got: 336 Expected: 518`
     拒绝。该资产与当前预处理几何不兼容，**不宣称 DA3 可用**。
   - DA3 不纳入 `visionreg` 的真实推理 case，而是记录在报告的 `known_limitations`（门禁
     断言包含 `depth-anything-3`、`518x518`、`518x336`、`pure-go` 术语），几何正确性由
     `vision/depth_anything3/geometry_test.go` 的纯 Go 参考用例覆盖；后续需模型导出修复
     或显式拒绝路径。

## 影响与边界

- 不修改 `manifest.json`、ONNX 图/权重、`graph_contract_version`、M6 golden/阈值、
  `vision/vlm` 运行时与 mask 逻辑、`vision/vlm/eval` 纯 Go 约束、历史 crossval 树/报告；
  不创建 git commit。
- `modelutil` 依赖保持仅标准库 `image`/`image/color`/`math`/`strconv`/`strings` +
  `vision/internal/onnxmeta`；`ort` 保持零 CGO 且不导入 `vision`；`vision/wevisone` 仍不
  导入 `vision/qwen3vl`；`tools/vlm_m23` 直接导入列表不含 `vision/internal/`。
- 本阶段真实推理证据仅覆盖 CPU 上的 YOLO11/YOLO26；未做 GPU 视觉回归、未运行
  `sam3`/`efficientsam3` 真实模型推理（仍为 Phase 22 的逐位单测口径）；未修复
  `edgecrafter`/`dfine_seg` batch 限制、GroundingDINO/Grounded-SAM2 资产缺失或 DA3 静态
  输入不匹配。
- 回归报告不记录真实标注精度/Ground Truth F1，仅验证几何重构前后模型输出与预处理摘要
  稳定；不据此声称检测/分割质量已签署。

## 备选方案

- 继续复用未导出的三个包级 `imageParams` 结构、只写注释说明差异：无法消除字段迁移与
  公式漂移，未采用。
- 把 `LetterboxBoxToOrig` 改造成带舍入/裁剪开关的统一盒映射并覆盖所有 YOLO 分支：会
  改变既有边缘取整语义，且增加不必要的模式分支，未采用；差异分支保留并记录。
- 扩展 `tools/vlm_m21/visionreg` 复用现有 11 case 门禁：会改写历史阶段报告/约定，且
  Phase 22 已明确各阶段使用独立树；新增 `tools/vlm_m23` 更利于保留可追溯基线，采用。
- 把 DA3 纳入回归并在 runner 内自动改为 518×518 中央裁剪：会静默改变预处理语义且与
  “未验证不得声称可用”冲突，未采用。
- 新增 `Temp` 外的临时预基线文件或覆盖 Phase 21 报告：不可追溯且破坏历史证据，未采用；
  预/后基线分别冻结在 `tools/vlm_m5/out/`。

## 证据位置

- 代码：`vision/internal/modelutil/{types.go,geometry.go,geometry_test.go}`、
  `vision/yolov11/{config.go,utils.go,engine_det.go,engine_obb.go,engine_pose.go,engine_seg.go,engine_*_test.go}`、
  `vision/yolo26/{config.go,util.go,engine_det.go,engine_obb.go,engine_pose.go,engine_seg.go,util_test.go,engine_*_test.go}`、
  `vision/depth_anything3/{config.go,engine.go,geometry_test.go}`。
- 工具与门禁：`tools/vlm_m23/visionreg/main.go`、
  `tools/vlm_m23/visionregcheck/{main.go,main_test.go}`。
- 真实回归基线：`tools/vlm_m5/out/phase23_vision_regression_pre.json`（重构前同源基线）、
  `tools/vlm_m5/out/phase23_vision_regression.json`（重构后正式报告）。
- 验证证据：`tools/vlm_m5/out/phase23_validation.log`、
  `tools/vlm_m5/out/phase23_sha256sums.txt`；说明报告
  `doc/vlm_phase23_vision_geometry_dedup_report.md`。
