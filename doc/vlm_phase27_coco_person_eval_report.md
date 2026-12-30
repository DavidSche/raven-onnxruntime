# Phase 27 真实人工标注 COCO person 评测与任务结果 schema 报告（2026-12-30）

本阶段在**不修改模型制品、ONNX 图、权重、`models/vlm/wevisone-vl-2b-onnx/manifest.json`、
M6 golden/阈值或任何 Phase 1–24 冻结报告**的前提下，推进 Phase 26 §3 第 2 项
（真实人工标注数据集与能力签署）与第 5 项（正式任务 API）的一部分：
新增 WeVisOne 任务结果的版本化公开 JSON schema，并落地 COCO 2017 val
person 人工标注子集的 detection/count 评测工具与纯 Go 冻结报告门禁。当前
manifest SHA-256 仍为
`671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`
（`graph_contract_version=3`）。

## 1. 本阶段完成项

### 1.1 `TaskResult` 版本化公开 JSON schema（`wevisone-task-result-v1`）

- `vision/wevisone/engine.go` 的 `TaskResult` 新增 `Task WeVisOneTask` 字段，
  在构造处写入规范化后的任务名。
- 新增 `vision/wevisone/result.go`：公开 schema
  `TaskResultSchemaVersion = "wevisone-task-result-v1"`，`TaskResult.MarshalJSON`
  输出 `TaskResultDocument`：
  - 顶层：`schema_version`、`task`、`count`、`items`、`masks`（空则省略）、
    `text`、`finish_reason`、`usage`；
  - `items`：`{kind, box, point, label}`，`TaskItem.ItemKind()` 用“零值 Box”
    判定 `point`，保留合法的原点 `(0,0)` 点；
  - `masks`：`{box, width, height, probabilities}`；
  - `usage`：`prompt_tokens`、`generated_tokens`、`image_tokens`、
    `prefill_chunks`、`prefill_ms`、`decode_ms`。
- **fail-closed**：`Document()` 对 nil `TaskResult`、未知 item kind、mask
  probabilities 长度不等于 `width*height` 返回错误；`MarshalJSON` 传播该错误。
  测试同时锁定内部张量字段（`ObjectHiddens`、`PremergeFeatures`、`TokenIDs`
  等）不会进入公开 JSON，避免大张量与实现细节泄漏。
- 说明：`json.Marshal((*TaskResult)(nil))` 按标准库约定输出 `null, nil`
  （nil 指针不调用值接收者 `MarshalJSON`），已由 `result_test.go` 显式断言；
  非 nil `TaskResult` 的非法内部状态 fail-closed。

### 1.2 COCO 2017 val person 人工标注子集评测

新增 `tools/vlm_m27`：

- `internal/cocoresult`：报告 schema `m27-coco-person-val-v1`，包含
  `eval.ReportEnvelope` 封套、`DatasetInfo`、`Protocol`、逐图 `Record`、
  `Summary`、`CountByGTBucket`，以及 `Summarize` / `ValidateBasic` /
  `RecomputeSummary`（允许 1e-9 浮点容差、检测 Drift）。
- `cocoeval`：读取本地 COCO val2017 图像与 `instances_val2017.json`
  （SHA-256 `e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f`），
  仅取 `category_id=1 and iscrowd=0` 的 person GT 框；GT 框保留源图像素坐标。
- `cocovalcheck`：纯 Go 冻结报告门禁，使用 `DisallowUnknownFields` 拒未知
  字段与尾部 JSON，强制 manifest SHA 与 `graph_contract_version=="3"`，重算
  dataset 计数与全量 summary，并校验逐图尺寸/哈希/框范围/响应计数。

#### 数据集与损坏 JPEG 处置（诚实披露）

本地 COCO val2017 子集共暂存 **96** 张图像。其中 2 张 JPEG 在暂存时已截断，
Go 标准库 `image/jpeg` 解码报 `invalid JPEG format: short Huffman data`，
Pillow 亦报告 truncated：

| 文件 | bytes | SHA-256 |
|---|---:|---|
| `000000063154.jpg` | 106724 | `4a434782b557be3a7a0edc77d60117efe450cd3fec9369b4e3bf4be93c3bcb6d` |
| `000000142092.jpg` | 72504 | `c033c164d71ba033fa8966d42b5e3d30754b1454765ee3f098e3ea5b4a42e765` |

评测器在模型推理前用纯 Go 解码预检，**确定性排除**这两张并把文件、字节数、
SHA-256、原因写入报告 `dataset.excluded_images`；`cocovalcheck` 强制
`staged_images == images + len(excluded_images)`、排除项 SHA 为 64 位小写
hex、且排除项不得与已评测记录重名。最终 **94** 张图像被评测
（51 张含 person，43 张空 GT，212 个 person 实例，单图最多 13 个）。
报告 `limitations` 如实写明这是 **96 暂存 / 94 评测的小规模人工标注 smoke
evaluation，不是完整 5000 图 COCO val2017 benchmark**。

#### 评测协议与运行时

- 预处理：复用 `vision/vlm/eval.PreprocessBenchImage`（仅宽度超过
  `max_width=1280` 才等比缩小，随后 JPEG Q85 往返）；每张工作图像素均满足
  运行时安全包络 `max_image_pixels=1478656`，超限直接失败而非静默降采样。
- Detection：走已验证任务 API `Engine.Detect`，query=`person`，
  `max_new_tokens=300`、`temperature=0`、`seed=42`。
- 匹配与 PRF 口径：`eval.MatchPairsOpt`（Hungarian 最大基数最大 IoU，
  `box_match_iou=0.5`）逐图匹配，TP/FP/FN **跨图求和后**再计算
  P/R/F1，报告显式标注
  `prf_aggregation="optimal_match_tp_fp_fn_summed_then_prf"`。
- Count：因当前 manifest `vlm.capabilities.tasks` 仅声明
  `["detection","segmentation","ocr"]`（**不含 `count_box`**），不改 manifest，
  改用官方 `count_box` prompt 经 `BuildPrompt(TaskCountBox)` +
  `BuildGenerationChatText` + `Engine.Generate` + `ParseTaskItems`；
  报告 limitations 明确记录该绕行。Count 指标只计有效归一化框，解析异常保留
  在 `invalid_boxes` 并计 0；本次 94 图中仅 `000000039956.jpg` 的 count 响应
  输出 `<point>` 而非 `<box>`，按严格 box 协议记为 0 有效框 + 1 invalid item。
- 运行时：`fp16`、`require_gpu`、strict CUDA placement，vision/decoder 为
  CUDA、embed/mask 为 CPU，ORT 1.32.0（cuda12 包，apiVersion 32），
  RTX 4070 Ti；报告绑定冻结 manifest SHA 与 graph contract 3。

#### 冻结结果（`tools/vlm_m27/out/coco_person_val_staged96.json`）

报告 SHA-256：
`9101f4853e7176c54da1aae7e5fdafe21e73e1146bbb0e8816119e3baf3732eb`
（198555 bytes）。

Detection：

| 指标 | 值 |
|---|---:|
| evaluated_images | 94 |
| predicted_boxes / invalid_boxes | 216 / 0 |
| TP / FP / FN | 161 / 55 / 51 |
| precision / recall / F1 | 0.745370 / 0.759434 / 0.752336 |
| mean_iou | 0.827568 |
| false_alarm_images / rate | 3 / 0.069767 |
| missed_gt_images | 1 |
| matched_pairs | 161 |

Count（`count_box` 有效框口径）：

| 指标 | 值 |
|---|---:|
| exact_images / exact_rate | 35 / 0.372340 |
| mae | 2.287234 |
| pred_total / gt_total | 385 / 212 |

| GT count bucket | images | exact | exact_rate | mae |
|---|---:|---:|---:|---:|
| `gt_0` | 43 | 4 | 0.093023 | 3.860465 |
| `gt_1_2` | 27 | 20 | 0.740741 | 0.592593 |
| `gt_3_5` | 12 | 9 | 0.750000 | 0.416667 |
| `gt_6_plus` | 12 | 2 | 0.166667 | 2.333333 |

上述数字只覆盖 COCO person 的 detection 与 count-box，不代表 mask、keypoints、
其余 79 类、OCR、Referring、Counting-points、VQA、Matting 或完整 COCO
benchmark；这些能力仍未完成真实人工标注签署。

### 1.3 纯 Go 门禁与 CI

- `.github/workflows/ci.yml` 新增 `Validate frozen Phase 27 COCO person report`
  步骤：报告存在时运行 `cocovalcheck`；本地有 manifest 时通过 `-manifest`
  绑定 provenance SHA。
- `tools/vlm_m27/internal/cocoresult` 新增 `report_test.go`，覆盖精确指标
  算术、bucket 边界、错误计数、基本不变量与 summary drift 检测。
- `tools/vlm_m27/cocovalcheck` 新增 `main_test.go`，覆盖合成有效报告、21 个
  字段/计数/协议/排除清单 mutation、封闭 schema 未知字段/尾部 JSON 拒绝，
  以及冻结报告加载与关键 headline 值锁定。

### 1.4 M6 mask decoder golden 复核边界

- 在本地 RTX 4070 Ti + ORT 1.32.0 cuda12 fp16（mask provider 仍 CPU）运行
  `go test -count=1 -run TestRealMaskDecoderGoldenParity -v ./vision/vlm`：
  单目标 `max_abs=7.45e-06`、`mean_abs=1.85e-08`、`iou@0.5=1.000000`
  （GT/pred 正像素均为 19321）；多目标 Q=3 批路径 3 个 mask 元数据/概率
  全部有效（耗时约 38s）。
- Python 全量 `tools/vlm_m6/02_validate_mask_decoder.py` **未能重跑**：其
  `verify_sources()` 需要 `models/vlm/wevisone-vl-2b-source/model.safetensors`，
  该源模型权重已在之前磁盘清理中移除（目录仅剩 `mask_decoder.pt` 等）。
  未修改任何 golden/阈值/权重，也未伪造新报告；Go 侧对冻结 golden 与
  `mask_decoder_single_expected.npz` 的端到端对拍通过。

## 2. 校验命令与结果

- `go test -count=1 ./vision/wevisone ./tools/vlm_m27/...`
- `go run ./tools/vlm_m27/cocoeval -progress-every 32`（94/94 图像，0 errors）
- `go run ./tools/vlm_m27/cocovalcheck -report
  tools/vlm_m27/out/coco_person_val_staged96.json -manifest
  models/vlm/wevisone-vl-2b-onnx/manifest.json`：OK，冻结报告 SHA
  `9101f4853e7176c54da1aae7e5fdafe21e73e1146bbb0e8816119e3baf3732eb`
- `go test -count=1 -run TestRealMaskDecoderGoldenParity -v ./vision/vlm`：
  通过（见 §1.4）
- `gofmt -l`、`go vet ./...`、`golangci-lint run --timeout=5m`、
  `go build ./...` 与既有 reportcheck/preprocesscheck/crossvalcheck 门禁
  （本阶段收尾统一复核）。

未修改 `models/vlm/wevisone-vl-2b-onnx/manifest.json`（SHA
`671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`
保持不变）、`graph_contract_version=3`、M6 golden/阈值、Phase 1–24 冻结报告
或任何 ONNX 图/权重。

## 3. 下一阶段未实现任务（截至 Phase 27）

1. **混合 CUDA mask decoder 图级/模型级优化与官方 batch 语义**：分块边界
   契约已由穷举测试固定，但 Q>=6 超线性与官方 decoder batch 语义评估仍需
   模型级工作/重导出与冻结报告重签。
2. **其余真实人工标注数据集与能力签署**：COCO person detection/count 已完
   成小规模人工标注 smoke 评测；mask/OCR/Referring/Counting-points/VQA/
   Matting 及完整 5000 图 COCO benchmark 仍缺人工 GT 签署（现有 mask 指标
   仍是 VLM-vs-YOLO 伪参考）。
3. **Qwen3-VL-4B 全链路**：阻塞，无 4B ONNX 导出资产。
4. **CUDA 量化复评**：阻塞，需 GPU 上全量 M6 golden/阈值/评测重跑并 bump
   manifest/graph-contract 版本；此外完整 Python M6 复核受源
   `model.safetensors` 已清理阻塞（Go golden parity 已复核）。
5. **正式任务 API 与 manifest 签署**：`wevisone-task-result-v1` 与 COCO
   detection/count 评测已落地；`vlm.safety` 写入、`count_box` 纳入
   `capabilities.tasks`、任务层 API 全能力签署仍需下一代制品 bump 并同步
   重签所有 manifest-bound 报告。
6. **评测工程化**：llama.cpp 基线（无 `llama-cli`/`*.gguf`）、更多 YOLO/
   分割变体与端到端数据集流水线仍缺资产/基础设施。
7. **平台真机扩展与剩余资产回归**：`runtime_compat.platforms` 仍仅
   `windows-x64`；`darwin-arm64`/`linux-x64` 真实 ORT/VLM 运行时测试、
   Apple CoreML/ANE 真机成功路径未验证；`groundingdino`/`groundedsam2`/
   `efficientsam3` 模型资产回归仍缺资产/未执行。
