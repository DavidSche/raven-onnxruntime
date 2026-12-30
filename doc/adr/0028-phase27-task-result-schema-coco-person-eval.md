# ADR 0028: 任务结果版本化 JSON schema 与 COCO person 人工标注评测门禁

- **状态**：Accepted
- **日期**：2026-12-30
- **适用阶段**：Phase 27（任务 API 输出契约与真实人工标注评测）

## 背景

Phase 26 §3 仍有真实人工标注数据集/能力签署与正式任务 API 两项缺口。
此前 `wevisone.TaskResult` 是内部结构体，直接 JSON 编码会暴露
`ObjectHiddens`、`PremergeFeatures` 等大张量内部字段，且没有锁定公开字段
契约；同时缺少基于人工标注（而非 YOLO 伪参考）的可复现评测报告与 CI 门禁。
本地 COCO val2017 子集 96 张中有 2 张暂存 JPEG 截断，纯 Go 解码失败，需要
确定且诚实的排除策略。

## 决策

### 1. 公开任务结果使用版本化 schema `wevisone-task-result-v1`

- 新增 `vision/wevisone/result.go`，`TaskResult.MarshalJSON` 输出
  `TaskResultDocument`（含 `schema_version/task/count/items/masks/text/
  finish_reason/usage`），内部张量字段永不序列化。
- `TaskItem.ItemKind()` 以零值 Box 判断 point，保留原点 `(0,0)` 的合法
  point；`Document()` 对 nil、未知 kind、mask 维度不匹配 fail-closed。
- 非 nil `TaskResult` 编码失败会返回错误；nil 指针的 `json.Marshal` 仍按
  标准库输出 `null`，由单元测试显式锁定。

### 2. COCO 2017 val person 子集评测（`m27-coco-person-val-v1`）

- 新增 `tools/vlm_m27/cocoresult`、`cocoeval`、`cocovalcheck`；只取
  `category_id=1 and iscrowd=0` 的人工标注 person GT，坐标保持源图像素。
- 预处理复用 `eval.PreprocessBenchImage`（JPEG Q85，宽度 >1280 才缩放），
  并强制工作图像素不超过运行时安全包络 `1478656`。
- Detection 走 `Engine.Detect`；`count_box` 因当前 manifest 未声明能力，经
  官方 prompt `BuildPrompt+Generate` 执行并在报告中如实披露，不修改 manifest。
- 匹配使用 `eval.MatchPairsOpt`（Hungarian 最大基数最大 IoU，
  `box_match_iou=0.5`），TP/FP/FN 跨图求和后再算 P/R/F1，报告中显式记录
  `optimal_match_tp_fp_fn_summed_then_prf`。
- Count 只计有效归一化框；解析异常保留在 `invalid_boxes` 并计 0。

### 3. 截断 JPEG 的确定性排除与留痕

- 暂存 96 张中 `000000063154.jpg` 与 `000000142092.jpg` 为截断 JPEG
  （Go `image/jpeg` 报 `short Huffman data`，Pillow 亦报 truncated），在模型
  推理前由纯 Go 解码预检确定性排除，并在报告
  `dataset.excluded_images` 中记录文件名、字节数、SHA-256 与原因。
- 不修改 COCO 数据集文件，不伪造或修复图像字节；门禁强制
  `staged_images == images + len(excluded_images)`、排除项 SHA 合法且与评测
  记录不重叠。
- 报告 `limitations` 必须写明这是 96 暂存 / 94 评测的小规模人工标注 smoke
  evaluation，而非完整 5000 图 benchmark；冻结报告只能覆盖 person
  detection/count，不得声称已签署其他能力。

### 4. 纯 Go 冻结报告门禁

- `cocovalcheck` 使用 `DisallowUnknownFields` 拒绝未知字段/尾部 JSON，强制
  manifest SHA 为冻结值 `671924b9…` 且 `graph_contract_version=="3"`，重算
  dataset 计数与整个 summary，逐图校验哈希、尺寸、框范围和 count/parse 计数。
- 冻结报告 `tools/vlm_m27/out/coco_person_val_staged96.json` 入库并由 CI
  `Validate frozen Phase 27 COCO person report` 步骤校验；本地存在 manifest 时
  通过 `-manifest` 绑定 provenance。

## 结果

- 冻结评测结果（94/96 图，212 person GT）：detection P=0.745370、
  R=0.759434、F1=0.752336、mean IoU=0.827568；count exact=35/94
  （0.372340）、MAE=2.287234。报告 SHA-256
  `9101f4853e7176c54da1aae7e5fdafe21e73e1146bbb0e8816119e3baf3732eb`。
- 未修改模型/ONNX/权重/manifest（SHA
  `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`）、
  M6 golden/阈值或 Phase 1–24 冻结报告。
- 剩余任务见 `doc/vlm_phase27_coco_person_eval_report.md` §3。
