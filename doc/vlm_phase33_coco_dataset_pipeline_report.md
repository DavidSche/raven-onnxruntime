# Phase 33 端到端 COCO 数据集流水线报告（2026-12-31）

本阶段在**不修改模型制品、ONNX 图、权重、
`models/vlm/wevisone-vl-2b-onnx/manifest.json`、M6 golden/阈值、Phase 1–24
与 Phase 27–32 任何冻结报告，以及既有 `vision/` 生产代码或源码哈希引用
文件**的前提下，补齐 Phase 32 §4 第 6 项遗留的“端到端数据集流水线”缺口：
新增 `tools/vlm_m33`，在同一进程、单次遍历中对每张 COCO 暂存图顺序执行
detection、count_box、segmentation 三个对象级任务，输出单一
`m33-coco-dataset-pipeline-v1` JSON 报告与纯 Go CI 门禁。当前 manifest
SHA-256 仍为
`671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`
（`graph_contract_version=3`）。

## 1. 本阶段完成项

### 1.1 单一报告 schema（`tools/vlm_m33/internal/pipeline`）

- 新增 `report.go`：固定 `schema_version="m33-coco-dataset-pipeline-v1"`、
  `tool="tools/vlm_m33/cocodataset"`、
  `method="live_e2e_coco_dataset_pipeline_on_frozen_wevisone_vl_2b_fp16_artifact"`、
  `dataset.name="coco_val2017_e2e_subset"`、默认 `category="person"`；内嵌
  `eval.ReportEnvelope`，顶层包含 `dataset`、`protocol`、`records`、
  `summary`、`limitations`。
- 任务顺序固定 `["detection","count_box","segmentation"]`；
  `Protocol` 冻结 preprocessing（`PreprocessBenchImage`，仅宽于
  `max_width=1280` 才等比缩小，JPEG Q85 往返，工作图
  `max_image_pixels=1478656`）、`max_new_tokens=300`、`temperature=0`、
  `seed=42`、box match IoU 0.5、mask threshold 0.5、boundary tolerance 2、
  mask match IoU 0.5、CPU mask provider、mask chunk 8、mask threads 16、
  GT polygon 纯 Go 光栅化、prompt builder、Hungarian 匹配口径与
  `response_protocol="wevisone-native"`。
- 逐图 `Record` 合并 Phase 27 的 `file/image_sha256/image_bytes/
  source_*/work_*/resized/preprocess_ms/gt_boxes` 与 Phase 28 的
  `gt_annotation_ids/gt_mask_areas/mask_instances`，并同时保存
  `detection`、`count`、`segmentation` 三个 `RunRecord`（文本、finish
  reason、token 用量、耗时、解析项/非法框/数量/掩码数，以及还原到源图像素
  坐标的归一化框）。
- `Summarize` 复算 detection/count（含 4 个 GT 数量分桶）与 mask detection
  汇总；PRF 沿用 Phase 27/28 的“逐图最优匹配 TP/FP/FN 跨图求和后再算
  P/R/F1”口径（不是官方 COCO AP/AR）；空 GT 图像的 false alarm 与漏检
  标记、mask 实例级空对空 PRF=1、单边为空 PRF=0 与既有报告一致。
- `ValidateBasic`/`ValidateFull`/`ValidateRecord`/`RecomputeSummary` 校验
  protocol 常量、dataset 暂存/排除/类别计数、GT 排序与面积、三任务
  `parsed_items == count + invalid_boxes`、segmentation `masks == count`、
  逐实例匹配/未匹配索引补集/逐对混淆矩阵与 mask 指标算术、dataset 计数
  重算、limitations 逐句一致及 summary 重算（标量 1e-9 容差）。
- 新增 `report_test.go`：合成合法报告、精确汇总算术、summary drift 与
  1e-9 容差、39 项 schema/record mutation。

### 1.2 端到端 runner 与确定性数据选择（`tools/vlm_m33/cocodataset`）

- 类别选择支持 COCO 类别名称（先精确后大小写不敏感，歧义报错）或正
  `category_id`；仅取 `category_id=<id> and iscrowd=0` 的 polygon
  segmentation 标注（拒绝 RLE/非法坐标），bbox 转源图像素框并按
  `(bbox, annotation_id)` 确定性排序。
- 本地图像文件与 COCO `images[].file_name` 按字典序排序求交，`-limit`
  取确定性前缀；任何模型工作之前用纯 Go `image.Decode` 预检，损坏图像在
  模型工作前确定性排除并写入 `dataset.excluded_images`（file/sha256/
  bytes/reason），并保持
  `staged_images == images + len(excluded_images)`。
- 复用 `vision/vlm/eval.PreprocessBenchImage`；GT mask 复用与 Phase 28
  同源的纯 Go 扫描线 even-odd polygon 光栅化代码副本
  `tools/vlm_m33/internal/cocomask`（不跨 module 导入 tools 包，也不修改
  已冻结的 m28）。
- 同一 `wevisone.Engine` 实例内逐图顺序执行：
  `Engine.Detect` → `count_box`（`wevisone.BuildPrompt` +
  `BuildGenerationChatText` + `Engine.Generate`，因 manifest
  `capabilities.tasks` 尚未声明 `count_box`）→ `Engine.Segment`（CPU mask
  decoder，chunk 8、16 threads），再用 `eval.EvaluateMaskInstances` 计算
  实例级 mask 指标。
- 强制运行时 `require_gpu` strict placement：vision/decoder CUDA、embed/
  mask CPU、`StrictEP=true`、`CUDAInitialized=true`；输出前执行
  `ValidateBasic`（`errors==0` 时还执行 `ValidateFull`）并写 LF 结尾 JSON。
- 新增 `main_test.go`：覆盖类别名称/ID/歧义/缺失解析与归一化框像素还原。
- 两张截断 JPEG 的确定性排除留痕与 Phase 27/28 一致：

| 文件 | bytes | SHA-256 |
|---|---:|---|
| `000000063154.jpg` | 106724 | `4a434782b557be3a7a0edc77d60117efe450cd3fec9369b4e3bf4be93c3bcb6d`|
| `000000142092.jpg` | 72504 | `c033c164d71ba033fa8966d42b5e3d30754b1454765ee3f098e3ea5b4a42e765` |

- 本次冻结报告为 **96 暂存 → 94 评测**（51 张含 person GT、43 张空 GT、
  212 个 person GT 实例、单图最多 13 个，工作分辨率 GT mask 正像素合计
  `2248630`）。报告 limitations 明确写明这是单类别小规模人工标注 smoke
  evaluation，不是完整 5000 图 COCO val2017 benchmark，也不覆盖官方
  COCO AP/AR、其他 79 类、keypoints、OCR、Referring、Counting-points、VQA
  或 Matting。

### 1.3 纯 Go 门禁与 CI（`tools/vlm_m33/cocodatasetcheck`）

- 封闭 schema 解码（`DisallowUnknownFields()` 并拒绝尾部 JSON），调用
  `pipeline.ValidateFull`，强制
  `manifest_sha256 == 671924b9…`、`graph_contract_version == "3"`、
  `summary.errors == 0`、detection 与 mask_detection 的
  `evaluated_images == len(records)`；支持 `-report`、
  `-expected-sha256`、`-manifest` 与 `-expected-manifest-sha256`。
- `main_test.go` 覆盖合成报告 16 项 mutation、封闭 schema 未知字段/尾部 JSON
  拒绝、expected SHA 与 manifest provenance 绑定，以及冻结报告的 staging
  与 headline 指标锁定。
- `.github/workflows/ci.yml` 在 Phase 32 步骤之后新增 `Validate frozen
  Phase 33 COCO dataset pipeline report`：报告缺失时 skip；存在时以
  `-expected-sha256` 锁定冻结报告，且本地 manifest 存在时用 `-manifest`
  绑定 provenance SHA，缺失时仅做自洽校验。

### 1.4 冻结结果（`tools/vlm_m33/out/coco_dataset_pipeline_staged96.json`）

报告：404350 bytes，SHA-256
`56355dec7ed4a6dd7fdadccc9c39f01ae07257f1982b1ffc7d567c527996355a`，`generated_at=2026-12-31T03:53:22Z`；`method=
live_e2e_coco_dataset_pipeline_on_frozen_wevisone_vl_2b_fp16_artifact`。
94 图全部完成三任务顺序执行，`errors=0`，无空响应或解析失败遗留；
运行耗时约 33m35s（preprocess 3.64s、detection 107.40s、count_box 127.97s、segmentation 1764.16s；segmentation 约占三段任务耗时之和的 88.2%）。

| task | 指标 | 值 |
|---|---|---:|
| detection | evaluated_images / predicted_boxes / invalid | 94 / 216 / 0 |
| detection | TP / FP / FN | 161 / 55 / 51 |
| detection | precision / recall / F1 | 0.745370 / 0.759434 / 0.752336 |
| detection | mean_iou | 0.827568 |
| count_box | exact_images / exact_rate | 35 / 0.372340 |
| count_box | mae / pred_total / gt_total | 2.287234 / 385 / 212 |
| segmentation | pred_instances / gt_instances | 188 / 212 |
| segmentation | TP / FP / FN | 139 / 49 / 73 |
| segmentation | precision / recall / F1 | 0.739362 / 0.655660 / 0.695000 |
| segmentation | mean_iou / mean_dice | 0.787273 / 0.875019 |
| segmentation | mean_boundary_f1 / mean_mae | 0.678666 / 0.009500 |

上述 detection/count 指标与 Phase 27 冻结报告、mask 指标与 Phase 28 冻结
报告逐项一致（逐图核对 94 张图的 GT 框/标注 ID/光栅化面积、detection/count/segmentation 的响应文本、token 用量、解析项与框，以及 mask_instances 均完全一致；summary.detection、summary.count（含 count_by_gt_bucket）与 summary.mask_detection 也完全相等）。这些数字只覆盖 COCO person 的端到端
smoke 评测，不代表完整 COCO benchmark、官方 AP/AR、其他类别或其他任务
能力签署。

## 2. 校验命令与结果

- `go test -count=1 ./tools/vlm_m33/...`（`cocodataset`、`cocodatasetcheck`、
  `internal/cocomask`、`internal/pipeline` 全部通过）
- `go run ./tools/vlm_m33/cocodatasetcheck -report
  tools/vlm_m33/out/coco_dataset_pipeline_staged96.json -manifest
  models/vlm/wevisone-vl-2b-onnx/manifest.json`：OK，冻结报告 SHA
  `56355dec7ed4a6dd7fdadccc9c39f01ae07257f1982b1ffc7d567c527996355a`
- `gofmt -l tools/vlm_m33`（空）、`go vet ./tools/vlm_m33/...`、`go build ./...`、`go test -count=1 ./tools/vlm_m33/...`、`git diff --check`、全仓文本文件 LF/CRLF 扫描与 `golangci-lint run --timeout=5m` 均通过

未修改 `models/vlm/wevisone-vl-2b-onnx/manifest.json`（SHA
`671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`
保持不变）、`graph_contract_version=3`、M6 golden/阈值、Phase 1–24、
27–32 冻结报告或任何 ONNX 图/权重；m33 位于 `tools/vlm_m33`，不在
m5/m6 源码哈希 ROOTS 内。

## 3. 改动文件与边界

- 新增 `tools/vlm_m33/internal/pipeline/report.go`、`report_test.go`；
  `tools/vlm_m33/internal/cocomask/raster.go`、`raster_test.go`（Phase 28
  同源代码副本）；`tools/vlm_m33/cocodataset/main.go`、`main_test.go`；
  `tools/vlm_m33/cocodatasetcheck/main.go`、`main_test.go`；
  冻结报告 `tools/vlm_m33/out/coco_dataset_pipeline_staged96.json`。
- 新增 ADR 0034、本报告、`doc/adr/README.md` 行、`doc/todo.md` 注记与
  `.github/workflows/ci.yml` 门禁步骤；未改动 `models/`、`ort/`、
  `vision/` 生产代码、`vision/vlm/eval`、`vendor/`、M6 golden、阈值、既有
  `tools/vlm_m5/out/phase2{2,3,4}_sha256sums.txt` 或 m5/m6 源码哈希引用文件。

## 4. 下一阶段未实现任务（截至 Phase 33）

1. **混合 CUDA mask decoder 图级/模型级优化与官方 batch 语义**：Phase 31
   实测单 mask CPU 解码 18.18 s、占 segmentation total 约 96.5%；该瓶颈与
   官方 decoder batch 分块语义评估仍需模型级工作/重导出与冻结报告重签，
   本次全 94 图三任务流水线实测 33m35s（其中 segmentation 29m24s），CPU mask decoder 仍是主要延迟瓶颈。
2. **其余真实人工标注数据集与能力签署**：完整 5000 图 COCO benchmark、官方
   mask AP/AR、全部 80 类、OCR、Referring、Counting-points、VQA、Matting
   仍缺人工 GT/资产与签署；现有对象级人工标注评测仅为单类别（person/多类
   detection）小规模 smoke 与既有 VLM-vs-YOLO 伪参考。
3. **Qwen3-VL-4B 全链路**：阻塞，无 4B ONNX 导出资产。
4. **CUDA 量化复评**：阻塞，需 GPU 上全量 M6 golden/阈值/评测重跑并 bump
   manifest/graph-contract 版本；完整 Python M6 复核受源
   `model.safetensors` 已清理阻塞（Go golden parity 已复核）。
5. **正式任务 API 与 manifest 签署**：将 `vlm.safety` 写入制品、把
   `count_box` 纳入 `capabilities.tasks`、任务层 API 全能力签署仍需下一代
   制品 bump 并同步重签所有 manifest-bound 报告。
6. **评测工程化残留**：llama.cpp 基线（无 `llama-cli`/`*.gguf`）仍缺资产/
   基础设施；“更多 YOLO/分割变体”矩阵已由 Phase 32 关闭（57 个互异
   资产）；端到端 COCO 数据集流水线（单类别 96 图 smoke）已由 Phase 33
   关闭，但完整 5000 图/全类别/官方 AP/AR 仍属第 2 项。
7. **平台真机扩展与剩余资产回归**：`runtime_compat.platforms` 仍仅
   `windows-x64`；`darwin-arm64`/`linux-x64` 真实 ORT/VLM 运行时测试、
   Apple CoreML/ANE 真机成功路径未验证；`groundingdino`/`groundedsam2`/
   `efficientsam3` 模型资产回归仍缺资产/未执行；Depth-Anything-3 真实 ONNX
   回归仍受静态 518×518 与宽高比几何路径差异限制而仅有纯 Go 几何测试。
