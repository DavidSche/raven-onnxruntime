# Phase 28 真实人工标注 COCO person segmentation 评测报告（2026-12-31）

本阶段在**不修改模型制品、ONNX 图、权重、`models/vlm/wevisone-vl-2b-onnx/manifest.json`、
M6 golden/阈值或任何 Phase 1–24 冻结报告**的前提下，推进 Phase 27 §3 第 2 项
（真实人工标注数据集与能力签署）：落地 COCO 2017 val person 人工标注子集的
segmentation（mask）评测工具、纯 Go 冻结报告门禁与 CI 步骤。当前 manifest
SHA-256 仍为
`671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`
（`graph_contract_version=3`）。

## 1. 本阶段完成项

### 1.1 纯 Go 确定性多边形 GT mask 光栅化（`tools/vlm_m28/internal/cocomask`）

- 新增 `raster.go`：`RasterizePolygons(polys [][]float64, sourceW, sourceH, targetW, targetH int) ([]float32, int, error)`。
  - 将 COCO polygon 坐标按 `sx=targetW/sourceW`、`sy=targetH/sourceH` 缩放到工作图尺寸；
  - 使用确定性扫描线 **even-odd** 规则，以像素中心 `(x+0.5, y+0.5)` 采样，
    垂直方向半开规则、水平 span 为 `[xa, xb)`（`start=ceil(xa-0.5)`，
    `end=ceil(xb-0.5)`）；
  - 多 ring 取并集，结果裁剪到图像边界，输出 binary 概率 `1/0` 的
    `float32` 掩码与正像素面积；
  - 对非法尺寸、空 polygon、坐标数非偶数或 `<6`、非有限坐标明确报错。
  - 该实现不依赖 Pillow/pycocotools，保证 CI 中纯 Go 可复算、跨机确定。
- 新增 `raster_test.go`：覆盖矩形面积、多 ring 并集、图像裁剪、源→目标缩放、
  三角像素中心规则及 6 个退化输入子例。

### 1.2 报告 schema `m28-coco-person-seg-v1`（`tools/vlm_m28/internal/cocosegresult`）

- 新增 `report.go`：嵌 `eval.ReportEnvelope`，包含 `DatasetInfo`、`Protocol`、
  逐图 `Record`、`RunRecord`、`Summary` 与 `MaskDetectionSummary`。
- `Protocol` 固定评测契约：`tasks=["segmentation"]`、`query="person"`、
  `max_new_tokens=300`、`max_width=1280`、`jpeg_quality=85`、`temperature=0`、
  `seed=42`、`mask_threshold=0.5`、`mask_boundary_tolerance=2`、
  `mask_match_iou=0.5`、`mask_decode_provider="cpu"`、`mask_decode_chunk_size=8`、
  `mask_decode_threads=16`、`rasterization` 常量与
  `response_protocol="wevisone-native"`。
- 指标口径：`eval.EvaluateMaskInstances`（二值阈值 0.5、Hungarian 最大基数
  最大 IoU、`MatchThreshold=0.5`）；TP/FP/FN 跨图求和后再算 P/R/F1
  （`optimal_mask_match_tp_fp_fn_summed_then_prf`），pair 级 mean IoU/Dice/
  Boundary F1/MAE 在匹配对上求均值；`false_alarm_images` 为 GT 为空但预测
  非空的图像数，`false_alarm_rate` 分母为已评测空 GT 图像数（与 m27 口径
  一致），`missed_gt_images` 为 GT 非空但预测实例数为 0 的图像数。
- `ValidateBasic` / `ValidateFull` / `ValidateRecord` / `RecomputeSummary`
  校验封闭 schema、protocol、逐图 mask 维度/混淆矩阵/PRF/IoU/Dice/边界指标
  算术、GT 标注 ID 与面积、dataset 计数（含 `gt_mask_pixels_total`）及
  summary 重算（1e-9 容差）。
- 新增 `report_test.go`：合成报告校验、精确指标算术、summary drift 检测、
  33 个字段/记录 mutation、error 与 schema 边界、dataset 计数重算。
- **口径修正留痕**：首轮运行后复核发现 `Summarize` 的 `false_alarm_rate`
  分母一度误用 `evaluated - emptyGT`；已改为 `empty_gt_images`（保证比率落在
  `[0,1]` 且与 m27 一致），并补测区分两种分母。随后仅用修复后的
  `Summarize` 从报告已保存的逐图 records 重算 summary，**逐图预测/GT/掩码
  指标记录未改动**；冻结报告 SHA 见 §1.5。

### 1.3 COCO person segmentation 评测器（`tools/vlm_m28/cocoseg`）

- 读取本地 `models/coco/val2017` 图像与 `instances_val2017.json`
  （SHA-256 `e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f`），
  仅取 `category_id=1 and iscrowd=0` 的人工标注 person 实例（bbox +
  polygon segmentation；本次全部为 polygon list，无 RLE）。
- 预处理复用 `vision/vlm/eval.PreprocessBenchImage`（仅宽度超过
  `max_width=1280` 才等比缩小，随后 JPEG Q85 往返）；对每张工作图强制检查
  `max_image_pixels=1478656` 运行时安全包络。
- GT mask 按每图源尺寸→工作尺寸调用 `cocomask.RasterizePolygons` 生成 binary
  `eval.MaskImage`；GT 实例按 `(bbox, annotation_id)` 确定性排序。
- Segmentation 走 manifest 已声明且已验证的公开任务 API
  `Engine.Segment(ctx, work, TaskRequest{Query:"person", MaxNewTokens:300,
  Generation:{Temperature:0, Seed:42}})`（当前 manifest
  `vlm.capabilities.tasks` 含 `segmentation` 且 `mask_decoder=true`）；
  mask decoder 固定 CPU provider、chunk=8、threads=16。预测 mask 由
  `TaskResult.Masks` 转为 `eval.MaskImage`，归一化框按源图尺寸还原为像素框
  用于记录。
- 与 m27 相同，模型推理前用纯 Go `image.Decode` 预检，确定性排除两张截断
  JPEG 并写入 `dataset.excluded_images`：

| 文件 | bytes | SHA-256 |
|---|---:|---|
| `000000063154.jpg` | 106724 | `4a434782b557be3a7a0edc77d60117efe450cd3fec9369b4e3bf4be93c3bcb6d`|
| `000000142092.jpg` | 72504 | `c033c164d71ba033fa8966d42b5e3d30754b1454765ee3f098e3ea5b4a42e765` |

- 数据集：**96** 暂存 → **94** 评测（51 张含 person，43 张空 GT，212 个
  person GT 实例，单图最多 13 个；工作分辨率 GT mask 正像素合计
  `2248630`）。报告 `limitations` 明确写明是 96 暂存 / 94 评测的小规模
  人工标注 smoke evaluation，不是完整 5000 图 COCO val2017 benchmark，也
  不是官方 COCO mask AP。
- 运行环境：Windows x64、NVIDIA RTX 4070 Ti、fp16、`require_gpu` strict
  CUDA placement（vision/decoder CUDA，embed/mask CPU），ORT 1.32.0
  （cuda12 包，apiVersion 32）。完整 94 图运行约 21 分钟，瓶颈是 CPU mask
  decoder（单 mask 解码约 6–7 秒；空响应图像约 0.3–0.6 秒）。
- 报告 limitations 同时注明：GT mask 为纯 Go 光栅化二进制 mask，与
  pycocotools 多边形光栅化在边界像素上可能略有差异；`duration_ms` 包含
  VLM 生成与 mask 解码总耗时，不是纯生成延迟基准；本次仅评测 person
  segmentation 的实例级 P/R/F1 与 mask 质量，不覆盖 COCO mask AP/AR、其他
  类别、keypoints、OCR、Referring、Counting-points、VQA 或 Matting；
  `count_box` 仍不在 manifest `capabilities.tasks` 中。

### 1.4 纯 Go 门禁与 CI

- 新增 `tools/vlm_m28/cocosegcheck`：封闭 schema 解码（`DisallowUnknownFields`
  + 拒绝尾部 JSON）、调用 `cocosegresult.ValidateFull`、强制 manifest SHA
  等于冻结值 `671924b9…`、`graph_contract_version=="3"`、
  `summary.errors==0`、`evaluated_images==len(records)`；支持 `-manifest`
  绑定报告 provenance 与 `-expected-manifest-sha256` 覆盖校验。
- 新增 `cocosegcheck/main_test.go`：合成有效报告、28 个 mutation（schema、
  manifest、graph contract、summary drift、protocol、limitations、重复文件、
  图像哈希/尺寸、GT 排序、mask 计数/解析、一次性指标、dataset 计数、排除项
  重叠等）、封闭 schema 未知字段/尾部 JSON 拒绝，以及冻结报告的 staging
  计数与 headline 指标锁定。
- `.github/workflows/ci.yml` 新增 `Validate frozen Phase 28 COCO person
  segmentation report` 步骤：报告缺失时跳过，存在时运行 `cocosegcheck`；
  本地有 manifest 时通过 `-manifest` 绑定 provenance SHA，缺失 manifest 时
  仅做自洽校验（保证 fork 检出仍绿）。

### 1.5 冻结结果（`tools/vlm_m28/out/coco_person_seg_staged96.json`）

报告 SHA-256：
`8dddb0f26df1fdffb5cf7b58ec18f3f48a34d8092bdb753aea5cad85594fefbc`
（248213 bytes）。

Mask instance detection（94 图，errors=0）：

| 指标 | 值 |
|---|---:|
| evaluated_images | 94 |
| pred_instances / gt_instances | 188 / 212 |
| TP / FP / FN | 139 / 49 / 73 |
| precision / recall / F1 | 0.739362 / 0.655660 / 0.695000 |
| matched_pairs | 139 |
| mean_iou | 0.787273 |
| mean_dice | 0.875019 |
| mean_boundary_f1 | 0.678666 |
| mean_mae | 0.009500 |
| false_alarm_images / rate | 6 / 0.139535 |
| missed_gt_images | 1 |

（`false_alarm_rate = 6 / 43` 空 GT 图像；`missed_gt_images` 只统计 GT 非空且
预测实例数为 0 的图像，不表示所有漏检实例——逐实例 FN=73。）

上述数字只覆盖 COCO person segmentation 的 smoke 评测，不代表完整 COCO
benchmark、官方 mask AP、其他类别或其他任务能力签署。

## 2. 校验命令与结果

- `go test -count=1 ./tools/vlm_m28/...`（`cocomask`、`cocosegresult`、
  `cocosegcheck` 全部通过）
- `go run ./tools/vlm_m28/cocosegcheck -report
  tools/vlm_m28/out/coco_person_seg_staged96.json -manifest
  models/vlm/wevisone-vl-2b-onnx/manifest.json`：OK，冻结报告 SHA
  `8dddb0f26df1fdffb5cf7b58ec18f3f48a34d8092bdb753aea5cad85594fefbc`
- `gofmt -l`、`go vet ./...`、`go build ./...`、
  `golangci-lint run --timeout=5m` 与既有 reportcheck/preprocesscheck/
  crossvalcheck 门禁（本阶段收尾统一复核）。

未修改 `models/vlm/wevisone-vl-2b-onnx/manifest.json`（SHA
`671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`
保持不变）、`graph_contract_version=3`、M6 golden/阈值、Phase 1–24 冻结报告
或任何 ONNX 图/权重。

## 3. 下一阶段未实现任务（截至 Phase 28）

1. **混合 CUDA mask decoder 图级/模型级优化与官方 batch 语义**：分块边界
   契约已由穷举测试固定，但 Q>=6 超线性与官方 decoder batch 语义评估仍需
   模型级工作/重导出与冻结报告重签；当前全 CPU mask decoder 评测耗时约
   21 分钟，仍待 CUDA 图级优化或官方 batch 口径收敛。
2. **其余真实人工标注数据集与能力签署**：COCO person detection/count/
   segmentation smoke 评测已落地；完整 5000 图 COCO benchmark、官方 mask
   AP/AR、其他类别及 OCR、Referring、Counting-points、VQA、Matting 等
   仍缺人工 GT 签署；现有 mask 指标仅有本次 person smoke 与既有
   VLM-vs-YOLO 伪参考，尚未形成完整 mask 能力人工标注认证。
3. **Qwen3-VL-4B 全链路**：阻塞，无 4B ONNX 导出资产。
4. **CUDA 量化复评**：阻塞，需 GPU 上全量 M6 golden/阈值/评测重跑并 bump
   manifest/graph-contract 版本；完整 Python M6 复核受源
   `model.safetensors` 已清理阻塞（Go golden parity 已复核）。
5. **正式任务 API 与 manifest 签署**：`wevisone-task-result-v1`、
   `Engine.Segment` 及 COCO person detection/count/segmentation 评测已落地；
   `vlm.safety` 写入、`count_box` 纳入 `capabilities.tasks`、任务层 API
   全能力签署仍需下一代制品 bump 并同步重签所有 manifest-bound 报告。
6. **评测工程化**：llama.cpp 基线（无 `llama-cli`/`*.gguf`）、更多 YOLO/
   分割变体与端到端数据集流水线仍缺资产/基础设施。
7. **平台真机扩展与剩余资产回归**：`runtime_compat.platforms` 仍仅
   `windows-x64`；`darwin-arm64`/`linux-x64` 真实 ORT/VLM 运行时测试、
   Apple CoreML/ANE 真机成功路径未验证；`groundingdino`/`groundedsam2`/
   `efficientsam3` 模型资产回归仍缺资产/未执行。
