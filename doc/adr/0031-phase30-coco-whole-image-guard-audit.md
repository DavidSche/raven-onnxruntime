# ADR 0031: COCO 整图框 guard 离线对照审计、冻结源重算与默认关闭决策

- **状态**：Accepted
- **日期**：2026-12-31
- **适用阶段**：Phase 30（整图框过滤 opt-in 策略的离线人工标注对照审计）

## 背景

`vision/wevisone` 已提供 opt-in 的整图框过滤
（`TaskRequest.RejectWholeImageBoxes`，`wevisone.IsWholeImageBox`：
归一化框在 `[0,1]` 内、四条边距边界均不超过 `edge_margin=0.02`、面积覆盖率
`>= min_coverage=0.95`），但默认关闭。Phase 27（person）与 Phase 29
（car/bird/donut/book）已冻结 94 图 COCO 人工标注 smoke 评测报告，其中包含
预测框和空 GT 图像的误报/误计数记录。需要在不重新运行模型、不修改任何冻结
报告/manifest/源码的前提下，定量回答：开启整图框过滤是否会改善 detection
与 count 指标，以及默认值是否应保持关闭。

## 决策

### 1. 纯离线确定性重放，不重跑模型

- 新增 `tools/vlm_m30/internal/wholeaudit` 定义
  `m30-coco-whole-image-audit-v1` 报告 schema，直接读取 Phase 27/29 冻结报告
  （经 `wholeaudit.LoadSourceReport` 解码最小字段投影），不加载模型/ORT，
  不生成任何新的模型输出。
- 原始预测框为源图像像素坐标；重放时按源图宽高重新归一化，再调用
  `wevisone.IsWholeImageBox`，与生产 `postprocessTaskItems` 使用同一谓词。
  分类后分别用默认（全部框）与过滤（剔除整图框）记录重算 detection/count
  指标。

### 2. 冻结源绑定与全量精确重算

- 报告 `sources` 固定两份冻结源报告路径与字节 SHA-256：
  - Phase 27 `tools/vlm_m27/out/coco_person_val_staged96.json`
    `9101f4853e7176c54da1aae7e5fdafe21e73e1146bbb0e8816119e3baf3732eb`；
  - Phase 29 `tools/vlm_m29/out/coco_multicat_val_staged96.json`
    `73f0cdf599c95f9630da54e4f9fcaa4851b05b611374d28f4dc8836ceb46572f`。
- `ValidateBasic` 校验 envelope、冻结 manifest SHA `671924b9…`、
  `graph_contract_version=="3"`、源 pin、guard 常量、冻结类别序列
  `person(1)/car(3)/bird(16)/donut(60)/book(84)`、数组非 null 与
  `过滤后预测框数 == 默认预测框数 − 整图框数` 等内部不变量；
  `CompareToSources` 从源报告重新计算全部类别的 `whole_image_boxes`、
  `default`、`reject_whole_image_boxes` 与 `delta` 并要求与报告完全相等。
- 报告还逐整图框记录文件、task（`detection`/`count_box`）、源像素框、
  归一化框、覆盖率、最大边距、GT 数、run 框数/过滤后框数、与 GT 的最大
  IoU 及是否在 IoU>=0.5 匹配 GT，便于解释过滤命中真/假阳性。
- 指标口径沿用 Phase 27/29：`eval.EvaluateImage`（Hungarian，IoU>=0.5），
  TP/FP/FN 跨图求和后再算 P/R/F1；`false_alarm_rate` 分母为空 GT 图像数；
  count 含总体 exact/rate/MAE/pred_total/gt_total 与 4 个 GT-count 桶。

### 3. 纯 Go 门禁与默认策略

- 新增 `tools/vlm_m30/wholeaudit` 生成冻结报告
  `tools/vlm_m30/out/coco_whole_image_guard_audit.json`；新增
  `tools/vlm_m30/wholeauditcheck` 做封闭 schema 解码、冻结源哈希与全量重算
  校验，并支持 `-manifest` provenance 绑定。
- `.github/workflows/ci.yml` 增加 Phase 30 门禁步骤：报告/源报告缺失时
  skip，manifest 缺失时降级为自洽与重算校验。
- 审计结果显示：开启过滤使 person detection F1 由 0.752336 降到 0.746479
  （其整图框实际匹配覆盖全图的 GT 框），car/bird/donut/book detection 不变；
  仅 car/bird 的空 GT 图像 count exact 略有提升（6→9、13→14），person
  count exact 反而 35→34。因此**维持 `RejectWholeImageBoxes` 默认 false**，
  不修改冻结报告、阈值或 `vision/` 生产代码。

## 结果

- 冻结报告 `tools/vlm_m30/out/coco_whole_image_guard_audit.json`
  （26903 bytes，SHA-256
  `9da93bcdd87c01f63431de133a0ea4555d36e7bba5c2de82b5c19739620f5ce2`）：
  94 图 × 5 类，共 8 个整图框（person 4、car 3、bird 1、donut 0、book 0）。
  - person：默认 det P/R/F1=0.745370/0.759434/0.752336（TP/FP/FN=161/55/51），
    过滤后 0.742991/0.750000/0.746479（159/55/53）；count exact 35→34，
    MAE 2.287234→2.308511。
  - car：det 不变（P/R/F1=0.657895/0.694444/0.675676）；count exact 6→9，
    MAE 4.095745→4.063830。
  - bird：det 不变（P/R/F1=0.666667/0.380952/0.484848）；count exact 13→14，
    MAE 3.393617→3.382979。
  - donut/book：无整图框，过滤前后完全一致（F1 0.552381/0.150000）。
- 本审计为离线重放，不构成新的模型推理运行证据；范围仍为本地 96 暂存 /
  94 评测图 COCO smoke 子集，不是完整 COCO benchmark 或正式能力签署。
- 未修改 `models/vlm/wevisone-vl-2b-onnx/manifest.json`（SHA
  `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`）、
  `graph_contract_version=3`、M6 golden/阈值、Phase 1–24 冻结报告、
  Phase 27/28/29 冻结报告/工具/门禁或 `vision/` 生产代码/ONNX 图/权重。
- 剩余任务见 `doc/vlm_phase30_coco_whole_image_guard_audit_report.md` §3。
