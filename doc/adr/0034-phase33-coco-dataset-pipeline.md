# ADR 0034: 端到端 COCO 数据集流水线（detection + count + segmentation 单报告）

- **状态**：Accepted
- **日期**：2026-12-31
- **适用阶段**：Phase 33（补齐 Phase 32 §4 第 6 项中的“端到端数据集流水线”
  缺口，仅单类别 96 图 smoke 范围）

## 背景

Phase 27 已落地 COCO person 人工标注 detection/count 评测报告
（`tools/vlm_m27/out/coco_person_val_staged96.json`），Phase 28 落地独立
的 person segmentation 评测报告
（`tools/vlm_m28/out/coco_person_seg_staged96.json`），Phase 29 将
detection/count 扩展到多类别，Phase 30 完成整图框 guard 离线审计，
Phase 31 完成跨任务 profiling 与 EP 诊断，Phase 32 完成 57 个互异 YOLO/
RF-DETR 变体矩阵。但此前的对象级评测分属不同报告、不同进程运行：同一张
COCO 图像在 m27、m28 中各自独立推理，detection/count 与 segmentation
的逐图对齐需要跨报告手工关联，且缺少一个“单次遍历、同一进程、逐图顺序
执行三任务、产出单一报告”的端到端数据集流水线。Phase 32 §4 第 6 项明确
将“端到端数据集流水线”列为遗留缺口。

本地 `models/coco/val2017/`（96 张暂存图）与
`models/coco/annotations/instances_val2017.json` 已具备，适合在严格保持
冻结模型制品/manifest/既有报告与生产代码不变的前提下，新增独立的
`tools/vlm_m33` 端到端流水线及其纯 Go 校验门禁。

## 决策

### 1. `m33-coco-dataset-pipeline-v1` 单一报告 schema

- 新增 `tools/vlm_m33/internal/pipeline/report.go`：
  - 固定 `schema_version="m33-coco-dataset-pipeline-v1"`、
    `tool="tools/vlm_m33/cocodataset"`、
    `method="live_e2e_coco_dataset_pipeline_on_frozen_wevisone_vl_2b_fp16_artifact"`、
    `dataset.name="coco_val2017_e2e_subset"`、默认 `category="person"`；
  - 内嵌 `eval.ReportEnvelope`，顶层包含 `DatasetInfo`、`Protocol`、
    `Records`、`Summary` 与 `Limitations`；
  - 任务顺序固定 `["detection","count_box","segmentation"]`；
  - `Protocol` 冻结 preprocessing（`PreprocessBenchImage`，仅宽于
    max_width 才等比缩小，JPEG Q85 往返，工作图 `max_image_pixels=1478656`）、
    查询词、`max_new_tokens=300`、`max_width=1280`、`temperature=0`、
    `seed=42`、box match IoU 0.5、mask threshold 0.5、boundary tolerance 2、
    mask match IoU 0.5、CPU mask provider、mask chunk 8、mask threads 16、
    GT polygon 纯 Go 光栅化契约、prompt builder 契约、Hungarian 匹配口径与
    response protocol；
  - 逐图 `Record` 合并 m27 的 `file/image_sha256/image_bytes/source_*/
    work_*/resized/preprocess_ms/gt_boxes` 与 m28 的 `gt_annotation_ids/
    gt_mask_areas/mask_instances`，并同时保存 `detection`、`count`、
    `segmentation` 三个 `RunRecord`（文本、finish reason、token 用量、
    耗时、解析项/非法框/数量/掩码数、还原到源图像素坐标的归一化框）；
  - `Summarize` 复算 detection/count（含 4 个 GT 数量分桶）与 mask detection
    汇总；PRF 均采用跨图 TP/FP/FN 求和后再算 P/R/F1（m27/m28 既有口径，
    非官方 COCO AP/AR）；mask 实例级空对空 PRF=1、单边为空 PRF=0；
  - `ValidateBasic`/`ValidateFull`/`ValidateRecord`/`RecomputeSummary`
    校验 protocol 常量、dataset 暂存/排除/类别计数、GT 排序与面积、
    三任务 `parsed_items == count + invalid_boxes`、segmentation
    `masks == count`、逐实例匹配/未匹配索引补集/逐对混淆矩阵与 mask
    指标算术、dataset 计数重算、limitations 逐句一致及 summary 重算
    （标量 1e-9 容差）。
- 只新增 `tools/vlm_m33` 包，位于 m5/m6 源码哈希 ROOTS 之外；不修改
  `vision/` 生产代码、`vision/vlm/eval` 或任何模型制品。

### 2. 端到端 runner 与确定性数据选择

- 新增 `tools/vlm_m33/cocodataset`：
  - 类别选择支持 COCO 类别名称（先精确后大小写不敏感，歧义报错）或正
    `category_id`；仅取 `category_id=<id> and iscrowd=0` 的 polygon
    segmentation 标注（拒绝 RLE/非法坐标），bbox 转为源图像素框并按
    `(bbox, annotation_id)` 确定性排序；
  - 本地图像文件与 COCO `images[].file_name` 按字典序排序求交，`-limit`
    取确定性前缀；任何模型工作之前用纯 Go `image.Decode` 预检，损坏图像
    确定性排除并写入 `dataset.excluded_images`（file/sha256/bytes/reason），
    `staged_images == images + len(excluded_images)`；
  - 复用 `eval.PreprocessBenchImage` 与 m28 同源纯 Go 扫描线 even-odd
    polygon 光栅化代码副本 `tools/vlm_m33/internal/cocomask`（不跨
    module 导入 tools 包，也不改动已冻结的 m28）生成 GT mask；
  - 同一 `wevisone.Engine` 实例内逐图顺序执行：
    `Engine.Detect` → `count_box`（`BuildPrompt`+`BuildGenerationChatText`+
    `Generate`，因 manifest `capabilities.tasks` 尚未声明 `count_box`）→
    `Engine.Segment`（CPU mask decoder，chunk 8、16 threads），随后用
    `eval.EvaluateMaskInstances` 计算实例级 mask 指标；
  - 强制运行时 `require_gpu` strict placement：vision/decoder CUDA、
    embed/mask CPU、`StrictEP=true`、`CUDAInitialized=true`；
  - 写出前执行 `ValidateBasic`（`Errors==0` 时还执行 `ValidateFull`），报告
    序列化为 LF 结尾 JSON；存在错误记录时仍写出报告并以非零状态退出。

### 3. 纯 Go 闭环门禁与 CI

- 新增 `tools/vlm_m33/cocodatasetcheck`：`DisallowUnknownFields()` 封闭
  schema 解码并拒绝尾部 JSON；调用 `pipeline.ValidateFull`，强制
  `manifest_sha256` 等于冻结 Phase 24 manifest
  `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`、
  `graph_contract_version=="3"`、`errors==0`、detection 与 mask_detection
  的 `evaluated_images == len(records)`；支持 `-manifest` 绑定报告
  provenance SHA、`-expected-manifest-sha256` 与 `-expected-sha256`；
- 测试覆盖：`internal/pipeline/report_test.go` 合成合法报告、精确汇总算术、
  summary drift 容差及 39 项 schema/record mutation；`cocodataset/main_test.go`
  类别解析与归一化框像素还原；`cocodatasetcheck/main_test.go` 合成报告
  16 项 checker mutation、封闭 schema 未知字段/尾部 JSON、expected SHA 与 manifest
  provenance 绑定，并锁定冻结报告的 staging/headline 指标；
- `.github/workflows/ci.yml` 在 Phase 32 门禁之后新增 Phase 33 步骤：报告
  缺失时 skip；存在时用 `-expected-sha256` 锁定冻结报告，且本地 manifest
  存在时用 `-manifest` 绑定 provenance SHA（缺失时仅自洽校验）。

## 结果

- 冻结报告 `tools/vlm_m33/out/coco_dataset_pipeline_staged96.json`
  （404350 bytes，SHA-256
  `56355dec7ed4a6dd7fdadccc9c39f01ae07257f1982b1ffc7d567c527996355a`，`generated_at=2026-12-31T03:53:22Z`）：
  96 暂存图 → 94 评测（两张截断 JPEG 在模型工作前确定性排除并留痕），
  `person` GT 共 212 实例（51 张非空、43 张空）、`errors=0`；
  runner 在同一进程中完成 94 图 × 三任务顺序执行并通过 `ValidateFull`。
- Detection：94 图，pred boxes=216、invalid=0、TP/FP/FN=161/55/51、
  P/R/F1=0.745370/0.759434/0.752336、mean IoU=0.827568；Count：
  exact=35/94（0.372340）、MAE=2.287234、pred/GT total=385/212；
  Mask：pred/GT instances=188/212、TP/FP/FN=139/49/73、
  P/R/F1=0.739362/0.655660/0.695000、mean IoU/Dice/Boundary F1/MAE=
  0.787273/0.875019/0.678666/0.009500。三组指标与 Phase 27/28 冻结报告
  逐项一致（逐图核对 94 张图的 GT 框/标注 ID/光栅化面积、detection/count/segmentation 的响应文本、token 用量、解析项与框，以及 mask_instances 均完全一致；summary.detection、summary.count（含 count_by_gt_bucket）与 summary.mask_detection 也完全相等）。
- 运行耗时约 33m35s（preprocess 3.64s、detection 107.40s、count_box 127.97s、segmentation 1764.16s；segmentation 约占三段任务耗时之和的 88.2%）（CPU mask decoder 仍是主要延迟来源）；
  `method` 明确声明 live 端到端流水线，不声称官方 COCO AP/AR，也不覆盖
  完整 5000 图或 person 以外类别。
- 未修改任何模型/ONNX/权重/manifest（SHA 仍 `671924b9…`）/
  `graph_contract_version=3`/M6 golden/阈值/Phase 1–24、27–32 冻结报告或
  既有生产代码。剩余任务见
  `doc/vlm_phase33_coco_dataset_pipeline_report.md` §4。
