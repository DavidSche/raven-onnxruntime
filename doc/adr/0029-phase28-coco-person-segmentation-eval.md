# ADR 0029: COCO person 人工标注 segmentation 评测、确定性多边形光栅化与报告门禁

- **状态**：Accepted
- **日期**：2026-12-31
- **适用阶段**：Phase 28（真实人工标注 segmentation smoke 评测与 mask 报告门禁）

## 背景

Phase 27 完成了 COCO person 人工标注 detection/count smoke 评测与公开
`TaskResult` JSON schema，但 mask 评测此前仍主要依赖 VLM-vs-YOLO 伪参考，
缺少基于 COCO 人工标注 polygon segmentation 的确定性 mask 指标与冻结点。
本地 COCO val2017 子集 96 张中有 2 张截断 JPEG 需确定性排除；同时 CI 必须在
纯 Go、无 pycocotools/Pillow 依赖、且缺失模型资产时仍可运行。

## 决策

### 1. GT mask 使用纯 Go 确定性扫描线光栅化

- 新增 `tools/vlm_m28/internal/cocomask`：`RasterizePolygons` 将 COCO
  polygon rings 从源图像素尺寸缩放到工作图尺寸，以像素中心 `(x+0.5,y+0.5)`、
  vertical 半开规则、水平 span `[xa,xb)`、even-odd 规则扫描，多 ring 取并集
  并裁剪到工作图，输出 binary `float32` 概率 1/0 与面积。
- 选择纯 Go 实现而非 Python pycocotools：保证 CI 纯 Go 复算、跨平台确定性、
  无需引入 Python mask 依赖；其与 pycocotools 边界像素可能存在的差异在报告
  `protocol.rasterization` 与 `limitations` 中明确披露，指标同时给出 2 px
  boundary tolerance。
- 对非法尺寸、空 polygon、坐标数非法与非有限坐标 fail-closed。

### 2. 报告 schema `m28-coco-person-seg-v1`

- 新增 `tools/vlm_m28/internal/cocosegresult`：报告绑定 `eval.ReportEnvelope`
  （manifest SHA、model/runtime fingerprint、graph contract 3），protocol
  固定 query=`person`、max_new_tokens=300、max_width=1280、JPEG Q85、
  temperature=0、seed=42、mask 阈值 0.5、boundary tolerance 2、match IoU 0.5、
  mask provider cpu、chunk 8、threads 16、rasterization 与 matcher 口径。
- 指标使用 `eval.EvaluateMaskInstances`；TP/FP/FN 跨图求和后算 P/R/F1，
  matched pairs 上求均值；`false_alarm_rate` 分母固定为空 GT 图像数（与 m27
  一致），`missed_gt_images` 定义为 GT 非空且预测实例数为 0 的图像数（逐实例
  漏检仍体现在 FN）。
- 冻结报告生成后复核发现 `false_alarm_rate` 分母曾误用
  `evaluated - empty_gt_images`；已修正为 `empty_gt_images` 并补测区分两种
  分母，随后仅由已保存逐图 records 用修复后的 `Summarize` 重算 summary，
  逐图预测/GT/mask 指标未改动。

### 3. 评测器复用已验证任务 API

- `tools/vlm_m28/cocoseg` 复用 `eval.PreprocessBenchImage`（max_image_pixels
  安全包络 1478656），按 `category_id=1 and iscrowd=0` 读取 COCO 人工标注，
  通过 manifest 已声明且 `mask_decoder=true` 的 `Engine.Segment` 执行
  segmentation，固定 CPU mask decoder（chunk=8、threads=16）与 strict CUDA
  fp16 VLM 放置。
- 两张截断 JPEG 在推理前纯 Go 预检确定性排除并写入
  `dataset.excluded_images`；报告 limitations 明确小规模 smoke evaluation 的
  边界，不声称完成完整 5000 图 COCO benchmark、官方 mask AP 或其他任务能力。

### 4. 纯 Go 冻结报告门禁与 CI

- `tools/vlm_m28/cocosegcheck` 使用封闭 schema 解码（拒绝未知字段和尾部
  JSON）、调用 `ValidateFull` 重算逐图指标/dataset 计数/summary，强制冻结
  manifest SHA `671924b9…`、`graph_contract_version=="3"`、
  `summary.errors==0` 与 evaluated_images 一致，并支持 `-manifest` provenance
  绑定。
- `.github/workflows/ci.yml` 增加
  `Validate frozen Phase 28 COCO person segmentation report` 步骤；报告缺失时
  跳过，manifest 缺失时降级为报告自洽校验。

## 结果

- 冻结报告 `tools/vlm_m28/out/coco_person_seg_staged96.json`（248213 bytes，
  SHA-256 `8dddb0f26df1fdffb5cf7b58ec18f3f48a34d8092bdb753aea5cad85594fefbc`）：
  96 暂存 / 94 评测（2 张截断 JPEG 排除），212 person GT，188 预测 mask，
  TP=139、FP=49、FN=73，P=0.739362、R=0.655660、F1=0.695000，
  mean IoU=0.787273、Dice=0.875019、Boundary F1=0.678666、MAE=0.009500，
  false_alarm_images=6（rate=6/43=0.139535）、missed_gt_images=1，errors=0。
- 未修改模型/ONNX/权重/manifest（SHA
  `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`）、
  M6 golden/阈值或 Phase 1–24 冻结报告。
- 剩余任务见 `doc/vlm_phase28_coco_person_seg_eval_report.md` §3。
