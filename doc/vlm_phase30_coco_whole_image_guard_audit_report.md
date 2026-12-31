# Phase 30 COCO 整图框 guard 离线对照审计报告（2026-12-31）

本阶段在**不修改模型制品、ONNX 图、权重、
`models/vlm/wevisone-vl-2b-onnx/manifest.json`、M6 golden/阈值、Phase 1–24
冻结报告，以及 Phase 27/28/29 任何冻结报告或源码**的前提下，对
`vision/wevisone` 已有的 opt-in 整图框过滤（`TaskRequest.RejectWholeImageBoxes`，
`wevisone.IsWholeImageBox`：归一化框在 `[0,1]` 内、四条边距边界均不超过
`edge_margin=0.02`、面积覆盖率 `>= min_coverage=0.95`）做**纯离线确定性重放
审计**：读取 Phase 27（person detection/count）与 Phase 29（car/bird/donut/book
detection/count）两份冻结报告中已经生成的预测框，不重新运行模型，比较默认
解析（`reject=false`）与开启整图框过滤（`reject=true`）在人工标注空 GT/非空
GT 图像上的检测与计数指标变化。当前 manifest SHA-256 仍为
`671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`
（`graph_contract_version=3`）。

## 1. 本阶段完成项

### 1.1 审计 schema `m30-coco-whole-image-audit-v1`（`tools/vlm_m30/internal/wholeaudit`）

- 新增 `audit.go`：定义嵌 `eval.ReportEnvelope` 的离线审计报告，固定
  `method="offline_replay_of_frozen_reports_no_model_rerun"`；`sources`
  逐项记录 Phase 27/29 冻结报告的路径、SHA-256、schema、tool、
  `generated_at`；`guard` 直接引用 `wevisone.WholeImageBoxMinCoverage`
  （0.95）与 `wevisone.WholeImageBoxEdgeMargin`（0.02），避免文档/常量漂移。
- 每个类别输出 `whole_image_boxes` 明细（文件、task、源像素框、归一化框、
  覆盖率、最大边距、GT 数、run 框数、过滤后 run 框数、与 GT 的最大 IoU、
  是否在 IoU>=0.5 匹配 GT）以及 `default` / `reject_whole_image_boxes` /
  `delta` 三组指标；指标包含 detection PRF、mean IoU、false_alarm_images/
  rate、missed_gt_images、count exact/rate/MAE/pred_total/gt_total 与 4 个
  GT-count 桶（`gt_0`/`gt_1_2`/`gt_3_5`/`gt_6_plus`）。
- 复算口径与 Phase 27/29 一致：`eval.EvaluateImage`（Hungarian 最大基数最大
  IoU，`IOUTh=0.5`），TP/FP/FN 跨图求和后算 P/R/F1；`false_alarm_rate` 分母
  为空 GT 图像数；`missed_gt_images` 为 GT 非空且预测框数为 0 的图像数；
  count 桶按 GT 实例数划分。`ValidateBasic` 校验 envelope、manifest SHA、
  graph contract、冻结源哈希、guard 常量、冻结类别序列
  `person(1)/car(3)/bird(16)/donut(60)/book(84)`、数组非 null 以及
  “过滤后预测框数 = 默认预测框数 − 整图框数”等内部不变量；
  `CompareToSources` 从两份源报告逐类别确定性重算并要求与报告完全相等。
- 新增 `audit_test.go`：空 GT 误报框被过滤、非空 GT 正常框保留、整图框与
  小 GT 不匹配的合成样本；guard 边界（0.95 宽度因 edge margin 不触发，
  0.98 宽度满高触发）；`Build`/`ValidateBasic`/`CompareToSources` 与 12 个
  schema mutation。

### 1.2 离线重放工具与门禁

- 新增 `tools/vlm_m30/wholeaudit`：读取两份冻结源报告，校验文件 SHA-256
  精确等于 Phase 27/29 冻结报告哈希及 source envelope 一致，生成
  `tools/vlm_m30/out/coco_whole_image_guard_audit.json`（26903 bytes，
  SHA-256 `9da93bcdd87c01f63431de133a0ea4555d36e7bba5c2de82b5c19739620f5ce2`）。
- 新增 `tools/vlm_m30/wholeauditcheck`：封闭 schema 解码（拒绝未知字段和
  尾部 JSON），校验源报告字节哈希、调用 `ValidateBasic` 与
  `CompareToSources` 精确重算全部 5 个类别，支持 `-manifest` 绑定
  provenance SHA 与 `-expected-manifest-sha256` 覆盖校验。测试覆盖冻结报告
  SHA 与 headline 锁定、20 个 checker mutation、源记录被篡改时拒绝、错误源
  哈希拒绝、封闭 schema 未知字段/尾部 JSON 拒绝。
- `.github/workflows/ci.yml` 新增
  `Validate frozen Phase 30 COCO whole-image guard audit` 步骤：报告或任一
  冻结源报告缺失时 skip；manifest 存在时用 `-manifest` 绑定 provenance SHA，
  缺失时仅做自洽与源重算校验（保证 fork 检出仍绿）。

### 1.3 冻结审计结果

两份来源报告分别为：

- Phase 27：`tools/vlm_m27/out/coco_person_val_staged96.json`，SHA-256
  `9101f4853e7176c54da1aae7e5fdafe21e73e1146bbb0e8816119e3baf3732eb`；
- Phase 29：`tools/vlm_m29/out/coco_multicat_val_staged96.json`，SHA-256
  `73f0cdf599c95f9630da54e4f9fcaa4851b05b611374d28f4dc8836ceb46572f`。

每类均覆盖 94 张可解码图像；全报告共识别出 **8** 个整图框（person 4、car 3、
bird 1、donut 0、book 0）。

| 类别 | 整图框 | 默认 det P/R/F1 | 过滤后 det P/R/F1 | 默认 count exact/MAE | 过滤后 count exact/MAE |
|---|---:|---|---|---:|---:|
| person | 4 | 0.745370 / 0.759434 / 0.752336 | 0.742991 / 0.750000 / 0.746479 | 35 / 2.287234 | 34 / 2.308511 |
| car | 3 | 0.657895 / 0.694444 / 0.675676 | 同左（不变） | 6 / 4.095745 | 9 / 4.063830 |
| bird | 1 | 0.666667 / 0.380952 / 0.484848 | 同左（不变） | 13 / 3.393617 | 14 / 3.382979 |
| donut | 0 | 0.420290 / 0.805556 / 0.552381 | 同左（无整图框） | 58 / 1.904255 | 同左 |
| book | 0 | 0.176471 / 0.130435 / 0.150000 | 同左（无整图框） | 4 / 4.617021 | 同左 |

整图框明细：

| 类别 | 文件 | task | 源像素框 | 覆盖率 | GT 数 | 最大 GT IoU |
|---|---|---|---|---:|---:|---:|
| person | `000000400573.jpg` | detection | `[0, 0.64, 479.04, 638.08]` | 0.994008 | 4 | 0.983238 |
| person | `000000400573.jpg` | count_box | `[0, 0, 480, 640]` | 1.000000 | 4 | 0.981251 |
| person | `000000502737.jpg` | detection | `[0, 0, 480, 638.72]` | 0.998000 | 2 | 0.985527 |
| person | `000000502737.jpg` | count_box | `[0, 0, 480, 640]` | 1.000000 | 2 | 0.983556 |
| car | `000000143931.jpg` | count_box | `[0, 0.96, 640, 480]` | 0.998000 | 0 | 0 |
| car | `000000308394.jpg` | count_box | `[0, 0, 640, 428]` | 1.000000 | 0 | 0 |
| car | `000000514508.jpg` | count_box | `[0, 0, 640, 480]` | 1.000000 | 0 | 0 |
| bird | `000000348881.jpg` | count_box | `[0, 0, 640, 462]` | 1.000000 | 0 | 0 |

#### 结论与政策

- **维持 opt-in 默认关闭**：开启整图框过滤后，person detection TP 由 161
  降到 159、FN 由 51 升到 53、F1 由 0.752336 降到 0.746479（−0.005858），
  `missed_gt_images` 由 1 升到 2；person 的 4 个整图框在 IoU>=0.5 下实际
  匹配到覆盖全图的巨大人为标注 GT 框（`max_gt_iou` 0.98+），因此并非误报。
  car/bird/donut/book 的 detection 指标完全不变（其整图框只出现在
  count_box 输出）。
- **仅对空 GT 计数有微幅收益**：car 的 3 个整图框、bird 的 1 个整图框均出现
  在 GT=0 的图像，过滤后 car count exact 6→9（MAE 4.095745→4.063830），
  bird 13→14（MAE 3.393617→3.382979）；person 过滤反而使 count exact
  35→34、MAE 2.287234→2.308511 变差。因此不改变
  `TaskRequest.RejectWholeImageBoxes` 默认值（false），也不修改任何冻结
  Phase 27/28/29 报告或阈值。
- 该结论只适用于当前本地 94 图 COCO smoke 子集与当前 fp16 制品；本审计为
  **离线重放**，不重新生成任何模型输出，不产生新的真实运行推理证据。

## 2. 校验命令与结果

- `go test -count=1 ./tools/vlm_m30/...`（`wholeaudit`、`wholeauditcheck`
  全通过；顶层工具包无测试文件）
- `go run ./tools/vlm_m30/wholeauditcheck -report
  tools/vlm_m30/out/coco_whole_image_guard_audit.json -m27
  tools/vlm_m27/out/coco_person_val_staged96.json -m29
  tools/vlm_m29/out/coco_multicat_val_staged96.json -manifest
  models/vlm/wevisone-vl-2b-onnx/manifest.json`：OK，报告 SHA
  `9da93bcdd87c01f63431de133a0ea4555d36e7bba5c2de82b5c19739620f5ce2`
- `gofmt -l`、`go vet ./...`、`go build ./...`、
  `golangci-lint run --timeout=5m` 与既有门禁（收尾统一复核）。

未修改 `models/vlm/wevisone-vl-2b-onnx/manifest.json`（SHA
`671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`
保持不变）、`graph_contract_version=3`、M6 golden/阈值、Phase 1–24 冻结报告、
Phase 27/28/29 冻结报告或 `vision/` 生产代码/ONNX 图/权重。

## 3. 下一阶段未实现任务（截至 Phase 30）

1. **混合 CUDA mask decoder 图级/模型级优化与官方 batch 语义**：分块边界
   契约已由穷举测试固定，但 Q>=6 超线性与官方 decoder batch 语义评估仍需
   模型级工作/重导出与冻结报告重签；当前全 CPU mask decoder 评测耗时约
   21 分钟，仍待 CUDA 图级优化或官方 batch 口径收敛。
2. **其余真实人工标注数据集与能力签署**：COCO person detection/count/
   segmentation smoke 与 car/bird/donut/book detection/count smoke 已落地；
   完整 5000 图 COCO benchmark、官方 mask AP/AR、其余 COCO 类别/全部 80 类、
   OCR、Referring、Counting-points、VQA、Matting 等仍缺人工 GT 签署；现有
   mask 指标仅有 person smoke 与既有 VLM-vs-YOLO 伪参考，尚未形成完整 mask
   能力人工标注认证。
3. **Qwen3-VL-4B 全链路**：阻塞，无 4B ONNX 导出资产。
4. **CUDA 量化复评**：阻塞，需 GPU 上全量 M6 golden/阈值/评测重跑并 bump
   manifest/graph-contract 版本；完整 Python M6 复核受源
   `model.safetensors` 已清理阻塞（Go golden parity 已复核）。
5. **正式任务 API 与 manifest 签署**：`wevisone-task-result-v1`、COCO
   person detection/count/segmentation 与多类别 detection/count 评测已落地；
   `vlm.safety` 写入、`count_box` 纳入 `capabilities.tasks`、任务层 API
   全能力签署仍需下一代制品 bump 并同步重签所有 manifest-bound 报告。
6. **评测工程化**：llama.cpp 基线（无 `llama-cli`/`*.gguf`）、更多 YOLO/
   分割变体与端到端数据集流水线仍缺资产/基础设施；`count_box` 计时已在
   Phase 29 新报告补齐（不修改 Phase 27 冻结报告），但跨任务 profiling/EP
   统计与统一计时字段仍待整理。
7. **平台真机扩展与剩余资产回归**：`runtime_compat.platforms` 仍仅
   `windows-x64`；`darwin-arm64`/`linux-x64` 真实 ORT/VLM 运行时测试、
   Apple CoreML/ANE 真机成功路径未验证；`groundingdino`/`groundedsam2`/
   `efficientsam3` 模型资产回归仍缺资产/未执行。
