# ADR 0030: COCO 多类别人工标注 detection/count 评测、确定性类别选择与报告门禁

- **状态**：Accepted
- **日期**：2026-12-31
- **适用阶段**：Phase 29（真实人工标注多类别 detection/count smoke 评测与报告门禁）

## 背景

Phase 27/28 已基于 COCO 2017 val person 人工标注完成 detection/count 与
segmentation 的纯 Go 报告门禁和冻结评测，但仅覆盖单一 person 类别。为推进
Phase 27/28 §3 第 2 项（真实人工标注数据集与能力签署），需要在**不修改
manifest/ONNX/权重/M6 golden/既有冻结报告**、且 CI 纯 Go 可复算的前提下，
补充非 person 多类别的 detection/count 人工标注 smoke 评测。本地暂存
COCO val2017 子集为 96 张（2 张截断 JPEG 需确定性排除），多数类别实例数很少，
必须用确定性规则固定评测类别集合并如实披露小样本边界。

## 决策

### 1. 确定性类别选择与冻结类别集合

- 过滤 `category_id!=1 and iscrowd==0`，在可解码暂存图（94 张）上统计每个
  非 person 类别的标注实例数，选择所有实例数 `>=20` 的类别并按
  `category_id` 升序排列。
- 该规则在本地子集上确定性地产生并冻结 4 个类别：
  `car(3)` 36 实例、`bird(16)` 21 实例、`donut(60)` 36 实例、
  `book(84)` 23 实例。`-min-instances` 被固定为 20，传其他值直接退出。
- 每个类别遍历同一组 94 张可解码图像（共 376 条 category-image 记录），
  `ValidateFull` 强制跨类别文件列表完全一致、与 `dataset.excluded_images`
  互斥且排除项 SHA-256 为 64 位小写 hex。
- 两张截断 JPEG 沿用纯 Go `image/jpeg` 预检确定性排除并留痕：
  `000000063154.jpg`（106724 B）与 `000000142092.jpg`（72504 B）。

### 2. 报告 schema `m29-coco-multicat-val-v1`

- 新增 `tools/vlm_m29/internal/multicat`：报告嵌 `eval.ReportEnvelope`，
  每类别含完整逐图 `Records` 与 `Summary`（detection + count + 4 个
  GT-count 桶 `gt_0/gt_1_2/gt_3_5/gt_6_plus`）。
- 指标口径沿用 Phase 27：box Hungarian 匹配（IoU>=0.5），TP/FP/FN 跨图求和
  后算 P/R/F1；`false_alarm_rate` 分母为已评测空 GT 图像数；
  `missed_gt_images` 为 GT 非空但预测框数为 0 的图像数；count 为
  exact_images/exact_rate/MAE/pred_total/gt_total。
- `ValidateBasic`/`ValidateCategory`/`ValidateFull`/`RecomputeSummary`
  强制封闭 schema、protocol 常量、类别严格升序且非 person、work 尺寸/安全
  像素包络、GT 框合法且非降序、逐 run token/box/duration 一致性、类别 GT
  统计、summary 全量重算（1e-9 容差）及 `errors==0`。

### 3. 评测器与任务路径

- 新增 `tools/vlm_m29/multicatval`：预处理复用
  `eval.PreprocessBenchImage`（宽度 >1280 才等比缩小 + JPEG Q85，安全包络
  1478656），每类别每条记录记录 `preprocess_ms`。
- Detection 走 manifest 已声明且验证的公开任务 API `Engine.Detect`；
  Count 因 manifest `capabilities.tasks` 尚未声明 `count_box`，沿用
  `BuildPrompt(TaskCountBox)+BuildGenerationChatText+Generate`，并在
  `limitations` 明确披露。与 Phase 27 不同，本阶段新评测实测并校验
  `count.duration_ms > 0`（不修改 Phase 27 冻结报告）。
- 本阶段不做 mask，只评测所选非 person 类别的 detection/count_box，以控制
  时长并与 Phase 28 的 person segmentation 解耦。

### 4. 纯 Go 冻结报告门禁与 CI

- 新增 `tools/vlm_m29/multicatcheck`：封闭 schema 解码（拒绝未知字段和尾部
  JSON）、调用 `ValidateFull`、强制冻结 manifest SHA `671924b9…`、
  `graph_contract_version=="3"`、并硬编码冻结类别集合
  `car(3)/bird(16)/donut(60)/book(84)`；支持 `-manifest` provenance 绑定与
  `-expected-manifest-sha256` 覆盖校验。
- `.github/workflows/ci.yml` 增加
  `Validate frozen Phase 29 COCO multi-category report` 步骤：报告缺失时
  跳过，manifest 缺失时降级为报告自洽校验（保证 fork 检出仍绿）。

## 结果

- 冻结报告 `tools/vlm_m29/out/coco_multicat_val_staged96.json`
  （658802 bytes，SHA-256
  `73f0cdf599c95f9630da54e4f9fcaa4851b05b611374d28f4dc8836ceb46572f`）：
  96 暂存 / 94 评测（2 张截断 JPEG 排除），4 类别 × 94 图 = 376 条记录，
  `errors=0`、所有 `finish_reason=stop`、`invalid_boxes=0`。
  - `car`：det P/R/F1=0.657895/0.694444/0.675676，TP/FP/FN=25/13/11，
    mean IoU=0.844821；count exact=6/94（0.063830）、MAE=4.095745。
  - `bird`：det P/R/F1=0.666667/0.380952/0.484848，TP/FP/FN=8/4/13，
    mean IoU=0.884956；count exact=13/94（0.138298）、MAE=3.393617。
  - `donut`：det P/R/F1=0.420290/0.805556/0.552381，TP/FP/FN=29/40/7，
    mean IoU=0.881354；count exact=58/94（0.617021）、MAE=1.904255。
  - `book`：det P/R/F1=0.176471/0.130435/0.150000，TP/FP/FN=3/14/20，
    mean IoU=0.820932；count exact=4/94（0.042553）、MAE=4.617021。
- 报告与文档明确这是 96 暂存 / 94 评测、每类仅 3–8 张含目标图像的小规模
  smoke evaluation，不是完整 5000 图 COCO benchmark、官方 AP/mask AP 或
  完整能力签署。
- 未修改模型/ONNX/权重/manifest（SHA
  `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`）、
  `graph_contract_version=3`、M6 golden/阈值或 Phase 1–24 冻结报告。
- 剩余任务见 `doc/vlm_phase29_coco_multicat_eval_report.md` §3。
