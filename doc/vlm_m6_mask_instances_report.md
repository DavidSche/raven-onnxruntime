# M6 / Phase 2 第六切片报告：多实例 GT 匹配与实例级 Mask 评测

- 日期：2026-12-29
- 状态：**多实例 GT 最优匹配、实例级 mask 指标、多目标合成 GT fixtures、真实模型 gated/CLI 验证与 `RejectWholeImageBoxes` 配对回归已完成；后续切片已完成评测报告封套/schema 校验与 CI 归档（见 `doc/vlm_m6_eval_report_validation_report.md`）；真实带标注 mask 数据集评估、matting 能力签署与其余 Phase 2 项仍未完成（见 §5）**。
- 设计依据：`doc/vlm_inference_design.md` §6.1/§6.2/§7 M6；前置报告：`doc/vlm_m6_mask_eval_report.md`、`doc/vlm_m6_mask_decoder_report.md`、`doc/vlm_phase2_kv_capacity_report.md`。
- 工具链：`go1.26.2 windows/amd64`，`CGO_ENABLED=0`；ONNX Runtime 1.32.0（CUDA 13 GPU 包，`E:/study-place/Davidche/2026/raven/lib/onnxruntime-win-x64-gpu_cuda13-1.32.0/lib/onnxruntime.dll`）；RTX 4070 Ti 12 GiB。
- 制品/契约：本轮**未修改**模型目录、manifest 或 ONNX 图；manifest SHA-256 仍为 `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`，`fp32/mask_decoder.onnx` SHA-256 仍为 `ca38aeead6000edb5f36e1e87e11ec2862352cd878fed0f8b2e864f54431c595`。
- 拓扑约束保持：零 CGO；`vision/vlm/eval` 不导入 `vision/vlm`/ORT；`vision/wevisone` 生产代码不导入 `vision/qwen3vl`；未修改 `vendor/`、第三方 `include/` C 头、字体或模型产物（仅新增 Go/Python 源码、测试与小型 fixture/报告产物）。

## 1. 结论

1. **多实例 GT 最优匹配（`vision/vlm/eval/mask.go`）**
   - `MaskEvalOptions` 新增 `MatchThreshold`（JSON `match_iou_threshold,omitempty`，零值默认 `DefaultMaskMatchThreshold=0.5`），与既有阈值/边界容差一起做有限值与范围校验（fail-closed）。
   - `EvaluateMaskInstances(preds, gts, opts)`：对每个预测/GT mask 先完成非 nil、维度、长度、`[0,1]` 有限概率校验；要求所有 mask 尺寸一致；按二值 IoU (`Threshold`) 构建配对权重，使用匈牙利最优分配，权重含 `(n+1)` 基数奖励，**先最大化匹配数量、再最大化总 IoU**，仅允许 `IoU >= MatchThreshold` 的配对；匹配结果按预测索引再 GT 索引排序，未匹配索引升序。
   - `MaskInstanceResult` 输出 `PredInstances/GTInstances/Matched/MissedGT/ExtraPred/TP/FP/FN`、实例级 `Precision/Recall/F1`、匹配对均值 `MeanIoU/MeanDice/MeanBoundaryF1/MeanMAE`（仅统计匹配对）、逐对 `Metrics` 与未匹配列表。语义明确：双空时 P/R/F1=1，单边为空时 P/R/F1=0，无匹配对时均值为 0。
2. **记录与聚合扩展**
   - `MaskRecord` 新增 `GTMasks`、`MatchThreshold`、`PredFiles`、`Instances`；单 GT 仍保留 `Metrics`（最佳预测/零预测）以兼容既有报告字段。
   - `MaskSummary` 新增 `PredInstances/GTInstances/InstanceTP/InstanceFP/InstanceFN/InstancePrecision/InstanceRecall/InstanceF1`；`IoU/Dice/BoundaryF1/MAE` 对带 `Instances` 的记录按匹配实例对分布统计，否则沿用旧单 mask 指标；实例级 PRF 由汇总 TP/FP/FN 计算（`maskInstancePRF`）。
   - 失败样例分类在实例级新增 `missed_gt_instance` 与 `extra_pred_instance`，优先级保持 `error → empty_prediction → empty_gt_false_positive → missed_gt_instance → extra_pred_instance → low_iou → boundary_miss → alpha_error`；旧 metrics-only 记录语义不变。
3. **多目标合成 GT fixtures（`tools/vlm_m6/gen_mask_fixtures.py`）**
   - 新增 `seg/two_red_squares`（两个不相交红色方块，2 张二值 GT mask）与 `matte/two_green_circles`（两个不相交绿色圆，2 张软 alpha GT mask），manifest 使用 `masks` 数组；fixtures 共 6 个场景（3 segmentation + 3 matting，其中 2 个多实例）。
   - 生成器与文档明确：合成 GT 仅用于工具链/回归验证，**不能替代真实带标注数据集**。
4. **评测工具（`tools/vlm_m6/eval_masks`）**
   - 支持 case 级 `mask`（单 GT）或 `masks`（多 GT），两者同时设置/同时缺失均报错；逐张加载并校验与图像同尺寸；通过 `EvaluateMaskInstances` 做实例级评测。
   - 工具 pass 判定改为实例级严格规则：无漏检/多检（TP=GTInstances 且 FP=FN=0）且匹配对均值 `IoU>=0.5 && BoundaryF1>=0.5 && MAE<=0.1`，双空通过；较上一版“取最佳单个 mask”更严格，多预测/漏实例不再被视为通过。
   - 新增 `-reject-whole-image-boxes`（或 `RAVEN_VLM_REJECT_WHOLE_IMAGE_BOXES=1`）：默认 `false` 保持官方 parse 语义；开启时已验证任务经 `TaskRequest.RejectWholeImageBoxes`，探索性 matting 路径按 `IsWholeImageBox` 同步丢弃整图框与其配对 hidden 后调用 `DecodeMasks`，报告写入 `reject_whole_image_boxes`。
   - 预测 mask 保存：单 mask 沿用 `caseID.png`；多 mask 保存为 `caseID_p{i}.png` 并写入 `pred_files`（`pred_file` 保留首张以兼容）。
5. **真实模型验证通过**
   - CLI 真实运行 6/6 通过：`n=6, errors=0, failures=0`，实例总数预测/GT 均 8，`instance_tp=8, fp=0, fn=0, precision=recall=f1=1`；匹配实例对均值 IoU `0.998516`、Dice `0.999257`、Boundary F1 `1.000000`、MAE `0.000851`。
   - 两个多目标场景分别输出 2 个 `<OBJ>` mask 并完成 2/2 实例匹配：`seg/two_red_squares` 均值 IoU `1.000000` / MAE `0.000627`；`matte/two_green_circles` 均值 IoU `0.996673` / MAE `0.000774`。
   - Gated 测试 `TestRealMaskEvaluationFixtures`（PASS，107.30s，6 个子用例含多实例）与 `TestRealMaskEvalRejectWholeImageBoxesRegression`（PASS，31.07s：默认与开启整图框过滤在正常单目标分割上均输出 1 个 mask、实例匹配 1/1、均值 IoU 1.0000）通过；`ExecutionInfo.MaskProvider=cpu`。
6. **不虚假签署 matting**：真实带 alpha 标注数据集仍缺失，manifest `capabilities.tasks` 仍为 `detection/segmentation/ocr`；matting 继续以 `manifest_verified=false` 探索性评测，不予能力签署。
7. **验证通过**：纯 Go 测试（含新增实例匹配/阈值/空集/异常/聚合/失败样例与工具测试）、`gofmt -l`（无输出）、`CGO_ENABLED=0 go vet ./...`、`CGO_ENABLED=0 go build ./...`、`golangci-lint run ./vision/... ./tools/vlm_m5/... ./tools/vlm_m6/eval_masks/...`（0 issues）、真实 gated 测试均 PASS。

## 2. 变更文件

### 2.1 `vision/vlm/eval`

- `mask.go`：`DefaultMaskMatchThreshold`、`MaskEvalOptions.MatchThreshold` 与归一化校验；`MaskInstanceMatch`、`MaskInstanceResult`、`maskBinaryIoU`、`maskInstancePRF`、`validateMaskMap`、`EvaluateMaskInstances`；`MaskRecord` 新增 `GTMasks/MatchThreshold/PredFiles/Instances`；`MaskSummary` 新增实例级计数字段；`AggregateMasks` 支持实例指标与实例失败分类；`classifyMaskFailure` 增加 `missed_gt_instance`/`extra_pred_instance`。
- `mask_test.go`：新增 `TestEvaluateMaskInstancesOptimalMatching`（乱序预测最优配对、漏检/多检计数与 PRF）、`TestEvaluateMaskInstancesThresholdEmptyAndValidation`（匹配阈值、双空/单边空、非法选项/空 mask/尺寸/长度/概率负向）、`TestAggregateMasksInstancesAndFailureSamples`（实例聚合、实例 PRF 与失败分类）；既有测试保持通过。

### 2.2 `vision/wevisone`

- `mask_eval_real_test.go`：fixture manifest 支持 `mask`/`masks` 与 `match_iou_threshold`；gated 测试改为 `EvaluateMaskInstances` 断言精确实例匹配与匹配对均值阈值；新增 `TestRealMaskEvalRejectWholeImageBoxesRegression` 验证默认/开启整图框过滤对正常分割 mask 配对无回归。
- `task_test.go`：`TestSelectMaskInputs` 明确断言默认 `RejectWholeImageBoxes=false` 保留整图框及其配对 hidden（官方语义）。

### 2.3 工具与 fixtures

- `tools/vlm_m6/gen_mask_fixtures.py`：新增 `seg/two_red_squares`、`matte/two_green_circles` 多实例 GT 场景；共生成 6 个 case（3 segmentation + 3 matting）。
- `tools/vlm_m6/fixtures/mask_eval/`：manifest 更新为 6 cases（新增 2 张图像、4 张 GT mask；原 4 场景文件 SHA 未变）。
- `tools/vlm_m6/eval_masks/main.go`：多 GT 加载与尺寸校验、实例级评测与 pass 规则、`-reject-whole-image-boxes` 开关、多预测 mask 保存、报告字段/notes 更新。
- `tools/vlm_m6/eval_masks/main_test.go`：fixture 数量/多实例非重叠校验、`maskPaths` 负向、`instancePass` 语义、匹配阈值归一化负向与 `runCase` 新签名。

### 2.4 本轮产物

- `tools/vlm_m6/out/mask_eval.json`：真实模型 6-case 评测报告（含 envelope、summary、by_task、逐条 records 与实例匹配）。
- `tools/vlm_m6/out/mask_eval_masks/*.png`：8 张预测 mask（4 个单目标沿用原名，2 个多目标各 `_p0/_p1`）。
- `tools/vlm_m6/out/mask_eval.log`、`mask_eval_gated_test.log`、`mask_instances_pure_test.log`：运行日志。

## 3. 验证记录（本轮实际执行）

### 3.1 静态检查与纯 Go 测试

```bash
gofmt -l vision tools/vlm_m5 tools/vlm_m6/eval_masks   # 无输出
CGO_ENABLED=0 go vet ./...                             # 通过
CGO_ENABLED=0 go build ./...                           # 通过
/e/study-place/go-root/bin/golangci-lint run ./vision/... ./tools/vlm_m5/... ./tools/vlm_m6/eval_masks/...  # 0 issues
env -u RAVEN_VLM_MODEL_DIR -u RAVEN_ORT_LIB_PATH -u RAVEN_VLM_BENCH -u RAVEN_VLM_POLICY -u RAVEN_VLM_VARIANT -u RAVEN_VLM_SKIP_HASH \
  CGO_ENABLED=0 go test -count=1 ./vision/vlm/... ./vision/wevisone ./vision/qwen3vl ./tools/vlm_m5/... ./tools/vlm_m6/eval_masks ./ort
```

纯 Go 测试结果（日志 `tools/vlm_m6/out/mask_instances_pure_test.log`）：`vision/vlm`、`vision/vlm/eval`、`imageproc`、`mrope`、`tokenizer`、`wevisone`、`qwen3vl`、`tools/vlm_m5/capability`、`tools/vlm_m6/eval_masks`、`ort` 全部 `ok`；gated 真实用例在无环境变量时 Skip。

### 3.2 真实模型 gated 评测（`require_gpu` + `fp16` + `RAVEN_VLM_SKIP_HASH=1`）

运行信息：

```text
Policy=require_gpu Provider=cuda StrictEP=true CUDAInitialized=true
VisionProvider=cuda EmbedProvider=cpu DecoderProvider=cuda MaskProvider=cpu
Variant=fp16 ActivationDType=float16 ORT=1.32.0 GraphContractVersion=3
VerifiedTasks=[detection segmentation ocr]
```

CLI 结果（报告 `tools/vlm_m6/out/mask_eval.json`，`policy=require_gpu`、`variant=fp16`、`max_new_tokens=64`、`reject_whole_image_boxes=false`；阈值 0.5 / 边界容差 2 px / 匹配 IoU 0.5；`model_load_ms=3331.219`）：

| Case | Task | manifest_verified | masks/GT | 匹配 | IoU | Dice | Boundary F1 | MAE | 响应 |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `seg/red_square` | segmentation | true | 1/1 | 1/1 | 1.000000 | 1.000000 | 1.000000 | 0.001143 | `<ref>red square</ref><box><168><189><500><814><OBJ></box>` |
| `seg/blue_circle` | segmentation | true | 1/1 | 1/1 | 0.997682 | 0.998840 | 1.000000 | 0.000990 | `<ref>blue circle</ref><box><583><250><876><751><OBJ></box>` |
| `seg/two_red_squares` | segmentation | true | 2/2 | 2/2 | 1.000000 | 1.000000 | 1.000000 | 0.000627 | `<ref>red square</ref><box><84><218><354><812><OBJ>,<604><156><895><781><OBJ></box>` |
| `matte/red_circle` | matting | false（探索） | 1/1 | 1/1 | 0.998513 | 0.999256 | 1.000000 | 0.000551 | `<ref>red circle</ref><box><313><218><688><782><OBJ></box>` |
| `matte/green_triangle` | matting | false（探索） | 1/1 | 1/1 | 0.998591 | 0.999295 | 1.000000 | 0.001318 | `<ref>green triangle</ref><box><253><128><747><846><OBJ></box>` |
| `matte/two_green_circles` | matting | false（探索） | 2/2 | 2/2 | 0.996673 | 0.998334 | 1.000000 | 0.000774 | `<ref>green circle</ref><box><104><250><396><688><OBJ>,<606><218><895><657><OBJ></box>` |

汇总（实例级）：`n=6`、`errors=0`、`failures=0`、`empty_pred_images=0`、`empty_gt_images=0`；`pred_instances=gt_instances=8`、`instance_tp=8`、`instance_fp=0`、`instance_fn=0`、`instance_precision=instance_recall=instance_f1=1`；匹配实例对：IoU `n=8 mean=0.998516 p50=0.998552 p90=1 p95=1 min=0.996317 max=1`，Dice `均值=0.999257`，Boundary F1 `均值=1.000000`，MAE `均值=0.000851 min=0.000551 max=0.001318`。按任务：segmentation 3 图/4 实例 `F1=1`、均值 IoU `0.999420`、MAE `0.000847`；matting 3 图/4 实例 `F1=1`、均值 IoU `0.997612`、MAE `0.000854`。`fixtures_manifest_sha256=3101383b4a14c39a631400f7dfdd5e8a8b78fcf106cece133a2b98a8565681a4`。

Gated 测试（日志 `tools/vlm_m6/out/mask_eval_gated_test.log`）：

```text
TestRealMaskEvaluationFixtures PASS (107.30s)
  seg/red_square           verified=true  masks=1 gt=1 matched=1/1 mean_iou=1.0000 mean_bf1=1.0000 mean_mae=0.001143
  seg/blue_circle          verified=true  masks=1 gt=1 matched=1/1 mean_iou=0.9977 mean_bf1=1.0000 mean_mae=0.000990
  seg/two_red_squares      verified=true  masks=2 gt=2 matched=2/2 mean_iou=1.0000 mean_bf1=1.0000 mean_mae=0.000627
  matte/red_circle         verified=false masks=1 gt=1 matched=1/1 mean_iou=0.9985 mean_bf1=1.0000 mean_mae=0.000551
  matte/green_triangle     verified=false masks=1 gt=1 matched=1/1 mean_iou=0.9986 mean_bf1=1.0000 mean_mae=0.001318
  matte/two_green_circles  verified=false masks=2 gt=2 matched=2/2 mean_iou=0.9967 mean_bf1=1.0000 mean_mae=0.000774
TestRealMaskEvalRejectWholeImageBoxesRegression PASS (31.07s)
  seg/red_square default_masks=1 reject_masks=1 default_matched=1 reject_matched=1 default_mean_iou=1.0000 reject_mean_iou=1.0000
```

注：两个测试对 `seg/red_square` 的响应与指标一致；CLI 与 gated 测试均使用同版本 fixtures（manifest SHA `3101383b…`）与未修改的模型制品。

### 3.3 关键文件 SHA-256

```text
vision/vlm/eval/mask.go                                ae1707e53074883b28041cc9a3444b5b11d7dd48e3c87394cbbe0229882af0e0
vision/vlm/eval/mask_test.go                           98dc0be396689404291eb4d4d427aebecf8597a452f0f22bd0a15e4b2f363eba
tools/vlm_m6/eval_masks/main.go                        7e7871923763610f3322bdf0c6b840d7d0a510a7da0c01621a59211d8c8a2756
tools/vlm_m6/eval_masks/main_test.go                   13d77f54c6214ef587c838fbdead2b60b3566c105e04b6e6b4b37a923c9e5ada
tools/vlm_m6/gen_mask_fixtures.py                      5c93d3f13bc38d0317b6d0d897286d06e62c77e0d4008efd4ae35552bc7b6c3e
vision/wevisone/mask_eval_real_test.go                 ff628f016687a8995205c5f29f718e69ac1ff480c05c09e3a92fbc469d744583
vision/wevisone/task_test.go                           4897b4cee8316b89d9b7ec949bf45f0c5df929f05f693c6773682afe62b8a311
tools/vlm_m6/fixtures/mask_eval/manifest.json          3101383b4a14c39a631400f7dfdd5e8a8b78fcf106cece133a2b98a8565681a4
tools/vlm_m6/out/mask_eval.json                        775b4cf6198cda0f06841431c85853dde4c80726c13a836b543c469b6720a567
tools/vlm_m6/out/mask_eval.log                         6b4c598d54a1f9f0533bcb88f02e71d702233774844ce48124ef1d753bb3de4b
tools/vlm_m6/out/mask_eval_gated_test.log              6ef195fa4fe3d226d67ee6b459f42234ca0a3a6f66f7f5f8a7f8ada7b445f8dd
tools/vlm_m6/out/mask_instances_pure_test.log          4d6761e3dd42f94189fde3b53ecca14bdd75c54103830825383251efc7222332
models/vlm/wevisone-vl-2b-onnx/manifest.json           671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188
models/vlm/wevisone-vl-2b-onnx/fp32/mask_decoder.onnx  ca38aeead6000edb5f36e1e87e11ec2862352cd878fed0f8b2e864f54431c595
```

新增 fixture 图像/掩码 SHA-256（原 4 场景 SHA 与上一轮报告一致，未变化）：

```text
images/seg_two_red_squares.png            1b6b057d320b392c3a1b3fd970f9b35e04878e477b77116bd3288d74989b802f
images/matte_two_green_circles.png        f4aec5a408f6027a187b19451529e670143bd648b869d84ee80b4130ab369fce
masks/seg_two_red_squares_0.png           4e1799f48b1da141991c745bed23dd35b285e0672d6b6c623e2e0bd1152e0299
masks/seg_two_red_squares_1.png           3dea6c0b685d206492f87b414a5780dd8e0d777781c63640f85a18646ff7ce1d
masks/matte_two_green_circles_0.png       182ff1a30128c126048e4b8b8a9748875d015f8b25e0690a302abf85fff96289
masks/matte_two_green_circles_1.png       911667fd6c4d408aa78d16c4c3aaf48ac8810621a0de190de92203c7f13126fb
```

## 4. 完整性自检与已知边界

- **依赖方向**：`vision/vlm/eval/mask.go` 仅依赖标准库与同包 `hungarianAssign`；未导入 `vision/vlm` 或 ORT；`wevisone` 生产代码依赖未变。
- **Fail-closed**：实例匹配对非 nil/维度/长度/NaN/Inf/值域/阈值/容差全部显式报错；工具对 `mask`/`masks` 混用或缺失、GT/预测尺寸不一致、未知任务、非法选项均报错；空预测不做伪造，按未匹配 GT 记录 FN 并归入 `empty_prediction`。
- **匹配语义**：匈牙利权重以 `(n+1)` 基数奖励确保先最大化匹配数量、再最大化总 IoU（默认阈值 0.5 时避免单高 IoU 配对挤掉多条 ≥阈值配对）；匹配对按 `(pred, gt)` 排序，未匹配索引升序，结果确定；均值只统计匹配对，避免漏检/多检被平均掩盖，实例 Precision/Recall/F1 显式计入漏检/多检。
- **行为变更（已显式记录）**：工具 pass 判定从“最佳单个 mask 达标”收紧为“实例精确匹配 + 匹配对均值达标”，多检/漏检不再通过；单 GT 用例指标与此前一致（本轮 4 个旧 fixture 数值未变），报告新增 `instances` 字段并保留 `metrics`。
- **RejectWholeImageBoxes 策略**：默认仍为 `false`（与官方 parse 语义一致），仅在显式开启时同步过滤整图框与配对 hidden；真实回归只验证“正常框不被误删/配对不错位”，合成整图框 + hidden 配对/过滤由纯 Go `TestSelectMaskInputs` 覆盖，未在真实模型上强制触发整图框输出。
- **真实结果解释**：合成多目标图像背景简单、实例不相交且颜色一致，真实模型 6/6 高指标只证明工具链与实例匹配正确，**不能替代真实带标注分割/抠图数据集**；遮挡、透明、小目标、密集多实例与背景混淆表现仍未评测。
- **性能边界**：实例匹配为 O(n²) 全对 IoU 扫描 + 匈牙利 O(n³)，完整逐对指标只对匹配对计算；对当前评测规模足够，超大实例数（数百+）尚未做性能优化/基准。
- **未修改制品/未签署能力**：未修改 manifest、ONNX、权重、导出记录或校验脚本；matting 仍以 `manifest_verified=false` 探索性评测。
- **未在本轮复跑**：其他真实模型 gated 用例（mask decoder golden、WeVisOne 任务层、golden generate）与性能基准本轮未重跑；仅运行新增/更新的 mask 评测 gated 测试与 CLI。旧报告 `doc/vlm_m6_mask_eval_report.md` 中 `mask_eval.json/log/gated` 的历史 SHA 已被本轮 6-case 产物替换，最新哈希以本报告 §3.3 为准。

## 5. 任务状态更新与下一阶段未实现任务

### 5.1 本阶段完成（对应 `vlm_m6_mask_eval_report.md` §5.2 第 1 项部分）

- [x] 多 GT 实例最优匹配（最大匹配数优先、再最大总 IoU，默认匹配阈值 0.5）与实例级 Precision/Recall/F1、漏检/多检列表、匹配对均值。
- [x] 多目标合成 GT fixtures（2 个多实例场景：分割 2 目标、抠图 2 目标）与 manifest `masks` 支持、GT 非重叠/尺寸校验。
- [x] `eval_masks` 多实例报告、严格 pass 规则、多预测 mask 保存与 `-reject-whole-image-boxes` 开关；报告记录匹配阈值与 `reject_whole_image_boxes`。
- [x] 真实模型 gated/CLI 验证（6/6 pass，8/8 实例精确匹配，F1=1，均值 IoU 0.998516）与 `RejectWholeImageBoxes` 默认/开启配对回归。
- [x] 失败样例新增 `missed_gt_instance`、`extra_pred_instance`；聚合摘要新增实例级统计。

### 5.2 下一阶段仍未实现任务（更新自 `vlm_m6_mask_eval_report.md` §5.2 与 `vlm_m6_mask_decoder_report.md` §5）

1. **真实带 mask 标注数据集评估（最高优先级，仍未完成）**：在真实分割/抠图数据集上计算实例级与像素级 IoU/Dice/Boundary F1/MAE 与失败集，覆盖遮挡/透明/小目标/密集实例；基于真实数据评估 `RejectWholeImageBoxes` 默认策略是否调整并做回归。
2. **Matting / OCR mask 能力签署**：确认真实 matting 数据指标与官方 prompt 验证后，按流程更新 manifest、导出/验证记录与 `tools/vlm_m1/08_verify_artifact.py` 期望任务集合，再声明 `matting`；同时决定 OCR 是否需要 masks 输出或保持仅任务解析。
3. **真实中文 OCR、Referring、Counting、VQA 与检测集指标**：补齐 `val602`/`bench200` 数据集统计与长跑评测封套（`tools/vlm_m5/evalrunner`），并补 whole-image/拒识/重试退化回归。
4. **KV 容量化性能/显存收口与长上下文**：优化容量边界步成本；6144/8192 真实推理复测（当前受 12 GiB 显存/安全包络限制）、>100 cycle（500-cycle）内存/handles 曲线与性能基线复测。
5. **Qwen3-VL-4B 与量化/多模态边界**：获取/导出完整 4B ONNX 与 manifest，完成 L1–L5、Go CUDA strict-EP golden、VQA/caption 验收；CUDA 兼容量化复评（QDQ/静态 INT8 或 CUDA MatMulNBits）；1280+/分块注意力/多图/视频能力声明与安全包络。
6. **评测工程化剩余项**：[进展 2026-12-29：评测封套/schema 纯 Go 校验（detection/capability/mask）、`reportcheck` 校验/归档 CLI、历史与新归档报告审计及 CI 校验/归档上传已完成，见 `doc/vlm_m6_eval_report_validation_report.md`；剩余：补 llama.cpp 同配置基线；预处理与 OpenCV 字节级 parity；~~统一 `m1_golden` prompt 侧数组与 manifest `min_pixels=16384` 的 stale 差异~~ **Phase 4 已通过伴随 fixture 显式对齐（历史 golden 保留）**；磁盘清理（`../_vlm_m1/contract_v1_backup/`、`../_vlm_m1/kv_scatter_backup/`、`../_vlm_m0/wheels`、debug 硬链接目录等）仍待做。]
7. **上层任务 API 与健壮性**：扩展计数/点选/指代等的正式任务签名与声明验证；评估修复 `examples.TestAccDetModelsCuda` 既有问题；继续补 `ort` 异常负向用例、DLL 路径 CI 可配置性与长跑 handles 诊断。

## 6. 复现命令

```bash
cd /e/study-place/Davidche/2026/raven/raven-onnxruntime
MODEL='models/vlm/wevisone-vl-2b-onnx'
ORT='E:/study-place/Davidche/2026/raven/lib/onnxruntime-win-x64-gpu_cuda13-1.32.0/lib/onnxruntime.dll'

gofmt -l vision tools/vlm_m5 tools/vlm_m6/eval_masks
CGO_ENABLED=0 go vet ./...
CGO_ENABLED=0 go build ./...
/e/study-place/go-root/bin/golangci-lint run ./vision/... ./tools/vlm_m5/... ./tools/vlm_m6/eval_masks/...
env -u RAVEN_VLM_MODEL_DIR -u RAVEN_ORT_LIB_PATH -u RAVEN_VLM_BENCH -u RAVEN_VLM_POLICY -u RAVEN_VLM_VARIANT -u RAVEN_VLM_SKIP_HASH \
  CGO_ENABLED=0 go test -count=1 ./vision/vlm/... ./vision/wevisone ./vision/qwen3vl ./tools/vlm_m5/... ./tools/vlm_m6/eval_masks ./ort

# 重新生成合成 GT fixtures（需要 Pillow 的 venv）
../_vlm_m0/venv_m0/Scripts/python.exe tools/vlm_m6/gen_mask_fixtures.py

# 真实模型多实例 mask 评测报告
RAVEN_VLM_MODEL_DIR="$MODEL" RAVEN_ORT_LIB_PATH="$ORT" \
RAVEN_VLM_POLICY=require_gpu RAVEN_VLM_VARIANT=fp16 RAVEN_VLM_SKIP_HASH=1 \
CGO_ENABLED=0 go run ./tools/vlm_m6/eval_masks \
  -fixtures tools/vlm_m6/fixtures/mask_eval/manifest.json \
  -out tools/vlm_m6/out/mask_eval.json \
  -pred-dir tools/vlm_m6/out/mask_eval_masks -max-new-tokens 64 \
  > tools/vlm_m6/out/mask_eval.log 2>&1

# 真实模型 gated 回归（含 RejectWholeImageBoxes 配对回归）
RAVEN_VLM_MODEL_DIR="$MODEL" RAVEN_ORT_LIB_PATH="$ORT" \
RAVEN_VLM_POLICY=require_gpu RAVEN_VLM_VARIANT=fp16 RAVEN_VLM_SKIP_HASH=1 \
CGO_ENABLED=0 go test ./vision/wevisone \
  -run '^(TestRealMaskEvaluationFixtures|TestRealMaskEvalRejectWholeImageBoxesRegression)$' -v -count=1 -timeout 15m \
  > tools/vlm_m6/out/mask_eval_gated_test.log 2>&1

# 可选：显式开启整图框过滤进行 CLI 评测
# 追加 -reject-whole-image-boxes 或设置 RAVEN_VLM_REJECT_WHOLE_IMAGE_BOXES=1
```
