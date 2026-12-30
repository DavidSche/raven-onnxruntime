# Phase 29 真实人工标注 COCO 多类别 detection/count 评测报告（2026-12-31）

本阶段在**不修改模型制品、ONNX 图、权重、`models/vlm/wevisone-vl-2b-onnx/manifest.json`、
M6 golden/阈值或任何 Phase 1–24 冻结报告**的前提下，继续推进 Phase 27/28 §3
第 2 项（真实人工标注数据集与能力签署）：在 Phase 27 的 person
detection/count 与 Phase 28 的 person segmentation 之外，落地 COCO 2017 val
人工标注子集的**非 person 多类别 detection/count** 评测、纯 Go 冻结报告门禁
与 CI 步骤。当前 manifest SHA-256 仍为
`671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`
（`graph_contract_version=3`）。

## 1. 本阶段完成项

### 1.1 报告 schema `m29-coco-multicat-val-v1`（`tools/vlm_m29/internal/multicat`）

- 新增 `result.go`：嵌 `eval.ReportEnvelope`（manifest SHA、model/runtime
  fingerprint、graph contract 版本），包含 `DatasetInfo`、`Protocol`、
  `CategoryResult`（每个 COCO 类别一份完整 `Records` + `Summary`）、
  `Record`、`RunRecord`、`Summary`、`DetectionSummary`、`CountSummary` 与
  `CountBucket`。
- `DatasetInfo` 固定 `annotation_filter="category_id!=1 and iscrowd=0"`、
  `selection_rule="non-person COCO categories with >= 20 non-crowd instances
  across decodable staged images"`、`min_instances=20`；`excluded_images`
  确定性记录纯 Go JPEG 解码失败的暂存文件（文件名、bytes、SHA-256、原因）。
- `Protocol` 固定 `tasks=["detection","count_box"]`、`queries` 与类别名一一
  对应、`max_new_tokens=300`、`max_width=1280`、`jpeg_quality=85`、
  `temperature=0`、`seed=42`、`box_match_iou=0.5`、
  `response_protocol="wevisone-native"`。
- 指标口径与 Phase 27 保持一致：box detection 使用
  `eval.EvaluateImage`（Hungarian 最大基数最大 IoU，`IOUTh=0.5`），TP/FP/FN
  跨图求和后再计算 P/R/F1（`optimal_match_tp_fp_fn_summed_then_prf`）；
  `false_alarm_images` 为 GT 为空但预测框非空的图像数，`false_alarm_rate`
  分母为已评测空 GT 图像数；`missed_gt_images` 为 GT 非空但预测框数为 0 的
  图像数；`mean_iou` 在匹配对上求均值。Count 指标包含总体
  exact/rate/MAE/pred_total/gt_total 以及 4 个预声明 GT-count 桶
  （`gt_0`、`gt_1_2`、`gt_3_5`、`gt_6_plus`）的 exact/rate/MAE。
- `ValidateBasic` / `ValidateCategory` / `ValidateFull` /
  `RecomputeSummary` 强制封闭 schema、protocol 常量、类别 ID 严格升序且
  非 person、backend JSON 不得为 `null`、GT 框在源图内且有正面积并按
  字典序排序、work 尺寸等于 `eval.BenchTargetSize`、`max_image_pixels`
  安全包络、逐 run token/duration/box 一致性、每类 GT 计数
  （`gt_images`/`empty_gt_images`/`gt_instances`/`max_instances_per_image`）、
  类别选择阈值 >=20、summary 全量重算（1e-9 容差）、`errors==0`，以及跨类别
  文件列表一致且不与排除项重叠。
- 新增 `result_test.go`：精确指标算术、空/error summary 边界、合成有效
  报告、基本字段 34 个 mutation + nil report、类别记录 28 个 mutation、summary drift
  与 `CountGT` 重算测试。

### 1.2 COCO 多类别 detection/count 评测器（`tools/vlm_m29/multicatval`）

- 读取本地 `models/coco/val2017` 与 `instances_val2017.json`
  （SHA-256 `e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f`）；
  推理前用纯 Go `image.Decode` 预检所有暂存图，确定性排除两张截断 JPEG
  并写入 `dataset.excluded_images`（与 Phase 27/28 相同）：

| 文件 | bytes | SHA-256 |
|---|---:|---|
| `000000063154.jpg` | 106724 | `4a434782b557be3a7a0edc77d60117efe450cd3fec9369b4e3bf4be93c3bcb6d` |
| `000000142092.jpg` | 72504 | `c033c164d71ba033fa8966d42b5e3d30754b1454765ee3f098e3ea5b4a42e765` |

- 在 **96 暂存 → 94 可解码**图上，按 `category_id!=1 and iscrowd==0`
  过滤人工标注，并按确定性规则选取所有在可解码暂存图中标注实例数 >=20 的
  非 person 类别。结果（按 category_id 升序）：

| category_id | 类别 | 实例数 | 含该类别的图像数 | 空 GT 图像数 | 单图最多实例 |
|---:|---|---:|---:|---:|---:|
| 3 | car | 36 | 8 | 86 | 11 |
| 16 | bird | 21 | 6 | 88 | 9 |
| 60 | donut | 36 | 5 | 89 | 12 |
| 84 | book | 23 | 3 | 91 | 13 |

- 对每个类别，评测器遍历全部 **94** 张可解码图像（因此每个类别均包含大量
  空 GT 图像，用于度量误报/误计数），共 `4 × 94 = 376` 条 category-image
  记录。预处理复用 `vision/vlm/eval.PreprocessBenchImage`（仅宽度超过
  `max_width=1280` 等比缩小后 JPEG Q85 往返），每条记录强制检查
  `max_image_pixels=1478656` 运行时安全包络；预处理按类别记录重复执行并在
  `preprocess_ms` 记录耗时。
- Detection 走 manifest 已声明且验证的公开任务 API
  `Engine.Detect(ctx, work, TaskRequest{Query: <category_name>,
  Generation:{MaxNewTokens:300, Temperature:0, Seed:42}})`；Count 因当前
  manifest `vlm.capabilities.tasks` 仍为 `["detection","segmentation","ocr"]`
  未声明 `count_box`，沿用 Phase 27 的 `BuildPrompt(TaskCountBox)+
  BuildGenerationChatText+Generate` 路径。两者成功解析出的归一化框按源图
  分辨率还原为像素框，非法/非 box 响应计入 `invalid_boxes` 且不贡献 count。
- 运行环境：Windows x64、NVIDIA RTX 4070 Ti、fp16、`require_gpu` strict
  CUDA placement（vision/decoder CUDA，embed/mask CPU），ORT 1.32.0
  （cuda12 包，apiVersion 32）。全量 4 类别 376 条记录从启动到写出报告约
  6.5 分钟；`errors=0`、所有 run `finish_reason=stop`、所有
  `invalid_boxes=0`、`detection.duration_ms`/`count.duration_ms`/
  `preprocess_ms` 均实测 >0。**本阶段新评测同时测量了 `count_box`
  duration_ms**，填补了 Phase 27 冻结报告中 count 未计时的工程缺口，且
  未改动 Phase 27 冻结报告本身。

### 1.3 纯 Go 门禁与 CI

- 新增 `tools/vlm_m29/multicatcheck`：封闭 schema 解码（`DisallowUnknownFields`
  + 拒绝尾部 JSON）、调用 `multicat.ValidateFull`、强制 manifest SHA 等于
  冻结值 `671924b9…`、`graph_contract_version=="3"`、强制冻结类别集合为
  `car(3)`、`bird(16)`、`donut(60)`、`book(84)`；支持 `-manifest` 绑定报告
  provenance 与 `-expected-manifest-sha256` 覆盖校验。
- 新增 `multicatcheck/main_test.go`：合成有效报告、17 个 checker mutation
  （manifest/graph contract/类别数/类别 ID/类别名/阈值/summary/count/bucket
  drift/跨类别文件不一致/排除项重叠/重复/大写哈希/记录数/protocol query/
  duration 0/run error）、封闭 schema 未知字段与尾部 JSON 拒绝，以及冻结
  报告 staging/排除项/headline 指标锁定测试。
- `.github/workflows/ci.yml` 新增 `Validate frozen Phase 29 COCO multi-category
  report` 步骤：报告缺失时跳过，存在时运行 `multicatcheck`；本地有 manifest
  时通过 `-manifest` 绑定 provenance SHA，缺失 manifest 时仅做自洽校验
  （保证 fork 检出仍绿）。

### 1.4 冻结结果（`tools/vlm_m29/out/coco_multicat_val_staged96.json`）

报告 SHA-256：
`73f0cdf599c95f9630da54e4f9fcaa4851b05b611374d28f4dc8836ceb46572f`
（658802 bytes，94 评测图像 × 4 类别 = 376 条记录，`errors=0`）。

#### Detection（94 图/类别，Hungarian IoU>=0.5，跨图求和后算 PRF）

| 类别 | GT 实例 | 预测框 | TP | FP | FN | P | R | F1 | mean IoU | false_alarm_images/rate | missed_gt_images |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| car | 36 | 38 | 25 | 13 | 11 | 0.657895 | 0.694444 | 0.675676 | 0.844821 | 3 / 0.034884 | 0 |
| bird | 21 | 12 | 8 | 4 | 13 | 0.666667 | 0.380952 | 0.484848 | 0.884956 | 2 / 0.022727 | 1 |
| donut | 36 | 69 | 29 | 40 | 7 | 0.420290 | 0.805556 | 0.552381 | 0.881354 | 1 / 0.011236 | 0 |
| book | 23 | 17 | 3 | 14 | 20 | 0.176471 | 0.130435 | 0.150000 | 0.820932 | 7 / 0.076923 | 0 |

（`false_alarm_rate` 分母分别为该类别的空 GT 图像数：car 86、bird 88、
donut 89、book 91；`missed_gt_images` 只统计 GT 非空且预测框数为 0 的图像，
不表示所有漏检实例——逐实例 FN 见表内。）

#### Count（`count_box` 协议，按类别统计）

| 类别 | exact_images/94 | exact_rate | MAE | pred_total | gt_total |
|---|---:|---:|---:|---:|---:|
| car | 6 | 0.063830 | 4.095745 | 411 | 36 |
| bird | 13 | 0.138298 | 3.393617 | 318 | 21 |
| donut | 58 | 0.617021 | 1.904255 | 215 | 36 |
| book | 4 | 0.042553 | 4.617021 | 457 | 23 |

#### 结果解读与边界

- 这是**小规模人工标注 smoke evaluation**，不是完整 5000 图 COCO val2017
  benchmark，也不产生官方 COCO AP/AR；每个类别虽有 94 图评测，但真实含该类
  目标的图像极少（car 8、bird 6、donut 5、book 3），绝大多数为空 GT 图像，
  因此 per-category 指标方差大且主要反映该本地子集的类别分布。
- 观察到的模型行为：`donut` 的 detection R=0.805556、count exact=0.617021，
  明显高于其他类别；`book` 的 detection P/R/F1 仅 0.176471/0.130435/
  0.150000、count exact 仅 0.042553，且 `car`（pred_total 411 vs gt_total 36）
  与 `book`（pred_total 457 vs gt_total 23）在大量空 GT 图像上产生明显过计数。
  结果按实测原样记录，不做调参或筛选。
- 仅覆盖所选非 person 类别的 detection/count_box，不覆盖 person（已在
  Phase 27/28 覆盖 detection/count/segmentation）、其余类别、keypoints、
  官方 mask AP、OCR、Referring、Counting-points、VQA 或 Matting。
- `count_box` 仍通过 `BuildPrompt+Generate` 执行并如实记录 limitations，未
  修改 manifest capabilities 或 `vlm.safety`。

上述数字只覆盖本次本地 COCO 多类别 detection/count smoke 评测，不代表完整
COCO benchmark、官方指标或其他任务能力签署。

## 2. 校验命令与结果

- `go test -count=1 ./tools/vlm_m29/...`（`multicat`、`multicatcheck` 全部
  通过；`multicatval` 无测试文件）
- `go run ./tools/vlm_m29/multicatcheck -report
  tools/vlm_m29/out/coco_multicat_val_staged96.json -manifest
  models/vlm/wevisone-vl-2b-onnx/manifest.json`：OK，冻结报告 SHA
  `73f0cdf599c95f9630da54e4f9fcaa4851b05b611374d28f4dc8836ceb46572f`
- `gofmt -l`、`go vet ./...`、`go build ./...`、
  `golangci-lint run --timeout=5m` 与既有 reportcheck/preprocesscheck/
  crossvalcheck/cocovalcheck/cocosegcheck 门禁（本阶段收尾统一复核）。

未修改 `models/vlm/wevisone-vl-2b-onnx/manifest.json`（SHA
`671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`
保持不变）、`graph_contract_version=3`、M6 golden/阈值、Phase 1–24 冻结报告
或任何 ONNX 图/权重。

## 3. 下一阶段未实现任务（截至 Phase 29）

1. **混合 CUDA mask decoder 图级/模型级优化与官方 batch 语义**：分块边界
   契约已由穷举测试固定，但 Q>=6 超线性与官方 decoder batch 语义评估仍需
   模型级工作/重导出与冻结报告重签；当前全 CPU mask decoder 评测耗时约
   21 分钟，仍待 CUDA 图级优化或官方 batch 口径收敛。
2. **其余真实人工标注数据集与能力签署**：COCO person detection/count/
   segmentation smoke 与本次非 person 多类别 detection/count smoke 已落地；
   完整 5000 图 COCO benchmark、官方 mask AP/AR、其余 COCO 类别/全部 80 类、
   OCR、Referring、Counting-points、VQA、Matting 等仍缺人工 GT 签署；现有
   mask 指标仅有 person smoke 与既有 VLM-vs-YOLO 伪参考，尚未形成完整 mask
   能力人工标注认证。
3. **Qwen3-VL-4B 全链路**：阻塞，无 4B ONNX 导出资产。
4. **CUDA 量化复评**：阻塞，需 GPU 上全量 M6 golden/阈值/评测重跑并 bump
   manifest/graph-contract 版本；完整 Python M6 复核受源
   `model.safetensors` 已清理阻塞（Go golden parity 已复核）。
5. **正式任务 API 与 manifest 签署**：`wevisone-task-result-v1`、
   `Engine.Segment` 及 COCO person detection/count/segmentation 与多类别
   detection/count 评测已落地；`vlm.safety` 写入、`count_box` 纳入
   `capabilities.tasks`、任务层 API 全能力签署仍需下一代制品 bump 并同步
   重签所有 manifest-bound 报告。
6. **评测工程化**：llama.cpp 基线（无 `llama-cli`/`*.gguf`）、更多 YOLO/
   分割变体与端到端数据集流水线仍缺资产/基础设施；`count_box` 计时已在
   Phase 29 新报告补齐（不修改 Phase 27 冻结报告），但跨任务 profiling/EP
   统计与统一计时字段仍待整理。
7. **平台真机扩展与剩余资产回归**：`runtime_compat.platforms` 仍仅
   `windows-x64`；`darwin-arm64`/`linux-x64` 真实 ORT/VLM 运行时测试、
   Apple CoreML/ANE 真机成功路径未验证；`groundingdino`/`groundedsam2`/
   `efficientsam3` 模型资产回归仍缺资产/未执行。
