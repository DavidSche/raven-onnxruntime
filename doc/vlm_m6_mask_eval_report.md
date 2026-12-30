# M6 / Phase 2 第五切片报告：Mask 评测基础设施与合成 GT 分割/抠图评测

- 日期：2026-12-29
- 状态：**Mask 评测（纯 Go 指标 + 工具 + 带 GT mask 的合成 capability fixtures + 真实模型 gated 验证）已完成；后续切片（2026-12-29）已补齐多实例 GT 最优匹配、实例级指标、多目标合成 GT 与 `RejectWholeImageBoxes` 配对回归，见 `doc/vlm_m6_mask_instances_report.md`；真实标注 mask 数据集指标、matting 能力签署与其余 Phase 2 项仍未完成（见 §5）**。
- 设计依据：`doc/vlm_inference_design.md` §6.1/§6.2/§7 M6；前置报告：`doc/vlm_m6_mask_decoder_report.md`、`doc/vlm_phase2_kv_capacity_report.md`。
- 工具链：`go1.26.2 windows/amd64`，`CGO_ENABLED=0`；ONNX Runtime 1.32.0（CUDA 13 GPU 包，`E:/study-place/Davidche/2026/raven/lib/onnxruntime-win-x64-gpu_cuda13-1.32.0/lib/onnxruntime.dll`）；RTX 4070 Ti 12 GiB。
- 制品/契约：本轮**未修改**模型目录、manifest 或 ONNX 图；manifest SHA-256 仍为 `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`，`fp32/mask_decoder.onnx` SHA-256 仍为 `ca38aeead6000edb5f36e1e87e11ec2862352cd878fed0f8b2e864f54431c595`。
- 拓扑约束保持：零 CGO；`vision/vlm/eval` 不导入 `vision/vlm`/ORT；`vision/wevisone` 生产代码不导入 `vision/qwen3vl`；未修改 `vendor/`、第三方 `include/` C 头、字体或生成产物（仅新增 Go/Python 源码、测试与小型 fixture/报告产物）。

## 1. 结论

1. **纯 Go mask 评测模块（`vision/vlm/eval/mask.go`）**
   - `MaskImage` / `LoadMaskPNG` / `MaskFromImage`：支持 8/16-bit 灰度、alpha、RGBA/NRGBA，值域校验为 `[0,1]`，错误 fail-closed。
   - `EvaluateMask` / `EvaluateMaskImage`：二值阈值（默认 0.5）的 TP/FP/FN/TN、IoU、Dice、Precision、Recall；全像素软 alpha MAE；4-连通边界像素 + 精确欧氏距离变换（Felzenszwalb-Huttenlocher）计算 Boundary Precision/Recall/F1（默认容差 2 px）。空集定义明确：双空 IoU/Dice/边界 F1=1，单边空=0。
   - `MaskRecord` / `MaskSummary` / `AggregateMasks`：均值/分位（复用 `TokenStats`）、错误数、空预测/空 GT 数、失败数；支持是否写入逐条 records。
   - `SelectMaskFailureSamples`：确定性分层失败样例，类别优先级为 `error → empty_prediction → empty_gt_false_positive → low_iou → boundary_miss → alpha_error`。
   - `SortedMaskTaskNames` 提供稳定 task 分组顺序。
2. **报告指纹补齐**：`eval.RuntimeFingerprint` 新增 `mask_provider`（`omitempty` 向后兼容）；`tools/vlm_m5/capability`、`tools/vlm_m5/evalrunner` 与新的 `tools/vlm_m6/eval_masks` 均写入 `ExecutionInfo.MaskProvider`，确认 mask 会话固定 CPU。
3. **带 GT mask 的合成 capability fixtures**：新增 `tools/vlm_m6/gen_mask_fixtures.py`，生成 4 个带精确 GT mask 的 RGB PNG（2 个 segmentation 二值 mask、2 个 matting 软 alpha mask）与 `tools/vlm_m6/fixtures/mask_eval/manifest.json`。生成器明确注明合成 fixtures 不能替代真实标注数据集。
4. **Mask 评测工具（`tools/vlm_m6/eval_masks`）**：读取 fixture manifest，使用 `vision/wevisone` + `vision/vlm/eval`；对 manifest 已验证任务（segmentation）走 `RunTask` 任务层，对未验证任务（当前 matting）按官方 `BuildPrompt` + `Generate(CollectMaskFeatures)` + `DecodeMasks` 走探索性通路并显式标记 `manifest_verified=false`；输出含 `ReportEnvelope`（manifest/model/runtime 指纹、失败样例）、`summary`、`by_task`、逐条 records 与可选预测 mask PNG 的 JSON 报告。
5. **真实模型 gated 评测通过**：`TestRealMaskEvaluationFixtures`（PASS，84.96s）与 CLI 真实运行 4/4 通过（两次运行指标一致）：均值 IoU `0.998696`、Dice `0.999348`、Boundary F1 `1.000000`、MAE `0.001000`；segmentation 与探索性 matting 均产出单个有效 mask，`MaskProvider=cpu`。
6. **不虚假签署 matting**：虽然合成 fixtures 上 matting 指标很高，但当前仍缺少真实带 alpha 标注的数据集验证；因此**未修改 manifest**（`capabilities.tasks` 仍为 `detection/segmentation/ocr`），matting 继续保持探索性，待真实数据验证后再按流程更新 manifest/导出记录/校验脚本。
7. **验证通过**：纯 Go 测试（含新增 mask 指标/PNG/聚合/工具/fixture 测试）、`gofmt -l`（无输出）、`CGO_ENABLED=0 go vet ./...`、`CGO_ENABLED=0 go build ./...`、`golangci-lint run ./vision/... ./tools/vlm_m5/... ./tools/vlm_m6/eval_masks/...`（0 issues）、真实 gated 测试均 PASS。

## 2. 变更文件

### 2.1 `vision/vlm/eval`

- `mask.go`（新）：`DefaultMaskThreshold`、`DefaultMaskBoundaryTolerance`、`MaskEvalOptions`、`DefaultMaskEvalOptions`、`MaskImage`、`LoadMaskPNG`、`MaskFromImage`、`MaskMetrics`、`EvaluateMaskImage`、`EvaluateMask`、边界提取/精确 EDT、`MaskRecord`、`MaskSummary`、`AggregateMasks`、`SelectMaskFailureSamples`、`SortedMaskTaskNames`。
- `mask_test.go`（新）：精确/部分重叠/软 alpha/空集语义、阈值/容差/长度/NaN/维度/图像类型负向用例、边界容差与 EDT 数值、PNG 加载（灰度/alpha/不透明 RGBA/非法路径）、聚合与失败样例确定性。
- `report.go`：`RuntimeFingerprint.MaskProvider`（JSON `mask_provider,omitempty`）。
- `report_test.go`：样本 runtime 指纹包含 `mask_provider=\"cpu\"` 并断言嵌套 JSON 扁平化字段值。

### 2.2 `vision/wevisone`

- `mask_eval_real_test.go`（新）：真实模型 gated 测试 `TestRealMaskEvaluationFixtures`，遍历 4 个 fixture；已验证任务走 `RunTask`、未验证任务走官方 prompt + 探索性 `Generate`/`DecodeMasks`；断言推理响应非空、至少 1 个 mask、`MaskProvider=\"cpu\"`，并设置保守质量阈值（IoU/Dice/BoundaryF1 ≥ 0.95、MAE ≤ 0.02）。

### 2.3 工具与 fixtures

- `tools/vlm_m6/gen_mask_fixtures.py`（新）：使用 Pillow 4× 超采样生成抗锯齿覆盖率并合成 RGB 图像；输出 `seg/red_square`、`seg/blue_circle`（2 个特征区分场景）、`matte/red_circle`、`matte/green_triangle` 及对应 GT mask。
- `tools/vlm_m6/fixtures/mask_eval/`（新）：`manifest.json`、`images/*.png`、`masks/*.png`。
- `tools/vlm_m6/eval_masks/main.go`（新）：评测 CLI，参数含 `-fixtures`/`-out`/`-pred-dir`/`-model-dir`/`-ort-lib`/`-variant`/`-policy`/`-skip-hash`/`-allow-unverified`/`-max-new-tokens`/`-failure-sample-limit`；参考 vlm 报告与 envelope 字段完整。
- `tools/vlm_m6/eval_masks/main_test.go`（新）：fixture manifest/文件/GT 形状与非退化检查、`saveMaskPNG` 往返、选项归一化与非法任务负向用例。
- `tools/vlm_m5/capability/main.go`、`tools/vlm_m5/evalrunner/main.go`：报告 runtime/envelope 增加 `MaskProvider` 透传。

### 2.4 本轮产物

- `tools/vlm_m6/out/mask_eval.json`：真实评测报告（含 envelope、summary、by_task、4 条 records）。
- `tools/vlm_m6/out/mask_eval_masks/*.png`：4 张预测 alpha mask（仅留作证据，非模型产物）。
- `tools/vlm_m6/out/mask_eval.log`、`mask_eval_gated_test.log`、`mask_eval_pure_test.log`：运行日志。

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

纯 Go 测试结果（日志 `tools/vlm_m6/out/mask_eval_pure_test.log`）：`vision/vlm`、`vision/vlm/eval`、`imageproc`、`mrope`、`tokenizer`、`wevisone`、`qwen3vl`、`tools/vlm_m5/capability`、`tools/vlm_m6/eval_masks`、`ort` 全部 `ok`；gated 真实用例在无环境变量时 Skip。

### 3.2 真实模型 gated 评测（`require_gpu` + `fp16` + `RAVEN_VLM_SKIP_HASH=1`）

运行信息：

```text
Policy=require_gpu Provider=cuda StrictEP=true CUDAInitialized=true
VisionProvider=cuda EmbedProvider=cpu DecoderProvider=cuda MaskProvider=cpu
Variant=fp16 ActivationDType=float16 ORT=1.32.0 GraphContractVersion=3
VerifiedTasks=[detection segmentation ocr]
```

CLI 结果（报告 `tools/vlm_m6/out/mask_eval.json`，`policy=require_gpu`、`variant=fp16`、`max_new_tokens=64`，阈值 0.5 / 边界容差 2 px）：

| Case | Task | manifest_verified | masks | IoU | Dice | Boundary F1 | MAE | wall ms | 响应 |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `seg/red_square` | segmentation | true | 1 | 1.000000 | 1.000000 | 1.000000 | 0.001143 | 12223.242 | `<ref>red square</ref><box><168><189><500><814><OBJ></box>` |
| `seg/blue_circle` | segmentation | true | 1 | 0.997682 | 0.998840 | 1.000000 | 0.000990 | 12515.592 | `<ref>blue circle</ref><box><583><250><876><751><OBJ></box>` |
| `matte/red_circle` | matting | false（探索） | 1 | 0.998513 | 0.999256 | 1.000000 | 0.000551 | 12521.867 | `<ref>red circle</ref><box><313><218><688><782><OBJ></box>` |
| `matte/green_triangle` | matting | false（探索） | 1 | 0.998591 | 0.999295 | 1.000000 | 0.001318 | 12048.241 | `<ref>green triangle</ref><box><253><128><747><846><OBJ></box>` |

汇总：`n=4`、`errors=0`、`failures=0`、`empty_pred_images=0`、`empty_gt_images=0`；均值 IoU `0.998696`、Dice `0.999348`、Boundary F1 `1.000000`、MAE `0.001000`；`by_task.matting` 与 `by_task.segmentation` 各 2 条均无失败。`fixtures_manifest_sha256=24aabdf49dfe536a53e1714e6893bb01207c0096ee3235afb6d3234573f4bbea`。

Gated 测试（日志 `tools/vlm_m6/out/mask_eval_gated_test.log`）：

```text
TestRealMaskEvaluationFixtures PASS (84.96s)
  seg/red_square       verified=true  iou=1.0000 dice=1.0000 boundary_f1=1.0000 mae=0.001143
  seg/blue_circle      verified=true  iou=0.9977 dice=0.9988 boundary_f1=1.0000 mae=0.000990
  matte/red_circle     verified=false iou=0.9985 dice=0.9993 boundary_f1=1.0000 mae=0.000551
  matte/green_triangle verified=false iou=0.9986 dice=0.9993 boundary_f1=1.0000 mae=0.001318
```

注：该 gated 测试在 `mask_eval.json` 的第二次刷新之前运行，后续仅修改了 `MaskEvalOptions` JSON tag 与 `records` 预分配（不改变评测数值）；第二次 CLI 运行复测得到相同指标。

### 3.3 关键文件 SHA-256

```text
vision/vlm/eval/mask.go                                30157fdb21c2ebf6a38c1b65682d1aaaf610c5c7f7ae5ab54f4579b91785e605
vision/vlm/eval/mask_test.go                           d00d83539a57b829a8b1783095504e0fc13ff00a9b63e4de7d9d2d3f68bd2903
vision/vlm/eval/report.go                              076e923308395208f681939e357eca8b5015184e5b18ebfbaad65f05a131e4be
vision/vlm/eval/report_test.go                         cf253709846f13847115bc0b6c8334d4c14fc6caa1f94cac52e7c1bf4eb02d91
tools/vlm_m5/capability/main.go                        716b6f4a8c99b643d4ab3995052eb7a8116ce8023fa7170d4d93e94877464d8b
tools/vlm_m5/evalrunner/main.go                        f0a09a6011a95f9314290d989408eeb468cafbc0ef364bad50c80bdbd87181ad
tools/vlm_m6/gen_mask_fixtures.py                      8471802921ff1d36417a37ad4f4bd0f7a87cbc4b66747e7bc7e5e11ba52be5f2
tools/vlm_m6/eval_masks/main.go                        a0c065b6a2764a22a57d0b4c7dbd18f0d5ccda760abbb55f7d10c96e6ed19a21
tools/vlm_m6/eval_masks/main_test.go                   ae6b357b37fc98256533d21a17974a7fba4f7541bdfea7472a23921add2d5382
vision/wevisone/mask_eval_real_test.go                 183e01535c13f58e7abeee92688600235b9acda79292b984047ba3883df5dce7
tools/vlm_m6/fixtures/mask_eval/manifest.json          24aabdf49dfe536a53e1714e6893bb01207c0096ee3235afb6d3234573f4bbea
tools/vlm_m6/out/mask_eval.json                        404596f15e2694ac463e66eddb9ac726c61c92d08a4408e840601bba116d5535
tools/vlm_m6/out/mask_eval.log                         3ff8e5ca0df8e4a3a093eaf369c9f3ab8e3f5e2cfd31fa81d3bc1a7458c9afc1
tools/vlm_m6/out/mask_eval_gated_test.log              f63db8b8dc5285d70521c6e5dcfdfe8589851a0e917a68b6c85322d28b842758
tools/vlm_m6/out/mask_eval_pure_test.log               9a563fb6184dc358184f494fded9a1315b53f93701bc6a8718d135a0d5b37b2e
models/vlm/wevisone-vl-2b-onnx/manifest.json           671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188
models/vlm/wevisone-vl-2b-onnx/fp32/mask_decoder.onnx  ca38aeead6000edb5f36e1e87e11ec2862352cd878fed0f8b2e864f54431c595
```

Fixture GT 图像/掩码 SHA-256（位于 `tools/vlm_m6/fixtures/mask_eval/`）：

```text
images/seg_red_square.png       b751742396dbdaab9618ac9e2d0d832622ca956eb6c03a799c029f0f81b2fd0e
images/seg_blue_circle.png      9322d5f35f8a02c1e27ff274ee7c7a61b79dca79eb63a8dec15a59305d1b94e2
images/matte_red_circle.png     c68b200f6345e91ff0861fe78f5f12da22fa82a63ff1d4bf843941de300337f3
images/matte_green_triangle.png 8abaeb8692078264168b9eb91730a488cc9ff0db4de26d5ad0a3c4efb08b99d7
masks/seg_red_square.png        ec6703c4d855e3936f3f28b481d2f09726032cc1166852df67941a766695bc0c
masks/seg_blue_circle.png       6ea6056ae72584fa3dd141fb8b089d43f61e3ac1ef314ac3adfa0a0446e98067
masks/matte_red_circle.png      0fd2cbf1764aad0159ad92e5752ddf340256ca595b6aed4d21f22bd26a58c126
masks/matte_green_triangle.png  f9e6ad1f3fc609cea9feefd9660e2154a8540c770785f37a22c90a80e25ca396
```

## 4. 完整性自检与已知边界

- **依赖方向**：`vision/vlm/eval/mask.go` 仅依赖标准库（`image/png`、`math`、`os`、`sort` 等），未导入 `vision/vlm` 或 ORT；`tools/vlm_m6/eval_masks` 可导入 `vlm`/`eval`/`wevisone`；`vision/wevisone` 生产代码依赖未变。
- **Fail-closed**：阈值/容差/维度/长度/NaN/Inf/值域/图像类型/PNG 解码均显式报错；空预测会以全零 mask 评测并进入 `empty_prediction` 失败样例，不跳过；matting 未在 manifest 验证时显式标记 `manifest_verified=false`，不伪装为已验证能力。
- **真实结果解释**：合成图片背景简单、单目标、边界清晰，真实模型指标很高（IoU≈0.998）；这只能作为回归与工具链验证，**不能替代真实标注数据集**，也不能据此推断复杂遮挡/透明物体/小目标表现。
- **多实例与匹配策略**：当前每个 fixture 只有单个 GT mask；若模型输出多个 mask，工具/测试按 IoU/Dice 选择最佳单个 mask 计算指标，并记录 `masks` 数量。尚未实现多 GT mask 的 Hungarian/实例级匹配与实例计数指标，列入下一阶段。
- **未修改制品**：未修改 manifest、ONNX、权重、导出记录或校验脚本；因此 matting 仍按 manifest 能力规则被 `RunTask` 拒绝，只有评测工具的探索性路径可运行。
- **未在本轮复跑**：其他真实模型 gated 用例（mask decoder golden、WeVisOne 任务层、golden generate）与性能基准本轮未重跑；仅运行新增 mask 评测 gated 测试与 CLI。

## 5. 任务状态更新与下一阶段未实现任务

### 5.1 本阶段完成（对应 `vlm_m6_mask_decoder_report.md` §5.1 部分项）

- [x] 纯 Go mask 指标（IoU/Dice/Precision/Recall/MAE/边界 F1）、PNG mask 加载、聚合与分层失败样例。
- [x] 评测报告记录 `MaskProvider`，并接入 capability/evalrunner、新建 eval_masks 工具。
- [x] 带精确 GT mask 的合成 capability fixtures（2 segmentation + 2 matting）与真实模型 gated/CLI 验证。
- [x] 明确记录 matting 合成验证结果，但因缺真实标注数据集而暂不签署 manifest 能力。
- [x] 后续切片（2026-12-29，见 `doc/vlm_m6_mask_instances_report.md`）：多实例 GT 最优匹配（Hungarian：最大匹配数优先、再最大总 IoU）、实例级 Precision/Recall/F1、漏检/多检、匹配对均值、多目标合成 GT（6 cases / 8 实例）、`eval_masks` 多 GT/严格 pass/`-reject-whole-image-boxes` 与真实模型 gated 回归；`mask_eval.json/log/gated` 已由 6-case 产物替换，最新哈希见新报告。

### 5.2 下一阶段仍未实现任务（更新自 `vlm_m6_mask_decoder_report.md` §5 与 phase2 §10.5）

1. **真实带 mask 标注数据集评估（最高优先级）**：[进展 2026-12-29：多 GT 实例匹配、实例级指标、多目标合成 GT 验证与 `RejectWholeImageBoxes` 配对回归已实现，见 `doc/vlm_m6_mask_instances_report.md`；真实标注数据集指标仍未完成。] 在真实分割/抠图数据集上计算实例级与像素级 IoU/Dice/Boundary F1/MAE 与失败集，覆盖复杂遮挡/透明/小目标/密集实例；基于真实数据评估 `RejectWholeImageBoxes` 默认策略与回归。
2. **Matting / OCR mask 能力签署**：确认真实 matting 数据指标与官方 prompt 验证后，按流程更新 manifest、导出/验证记录与 `tools/vlm_m1/08_verify_artifact.py` 的期望任务集合，再声明 `matting`；同时决定 OCR 是否需要 masks 输出或保持仅任务解析。
3. **真实中文 OCR、Referring、Counting、VQA 与检测集指标**：补齐 `val602`/`bench200` 数据集统计与长跑评测封套（`tools/vlm_m5/evalrunner`），并补 whole-image/拒识/重试退化回归。
4. **KV 容量化性能/显存收口与长上下文**：优化容量边界步成本；6144/8192 真实推理复测（当前受 12 GiB 显存/安全包络限制）、>100 cycle（500-cycle）内存/handles 曲线与性能基线复测。
5. **Qwen3-VL-4B 与量化/多模态边界**：获取/导出完整 4B ONNX 与 manifest，完成 L1–L5、Go CUDA strict-EP golden、VQA/caption 验收；CUDA 兼容量化复评（QDQ/静态 INT8 或 CUDA MatMulNBits）；1280+/分块注意力/多图/视频能力声明与安全包络。
6. **评测工程化剩余项**：评测封套校验/报告 schema 接入 CI 归档；补 llama.cpp 同配置基线；预处理与 OpenCV 字节级 parity；~~统一 `m1_golden` prompt 侧数组与 manifest `min_pixels=16384` 的 stale 差异~~ **Phase 4 已通过伴随 fixture 显式对齐（历史 golden 保留）**；磁盘清理（`../_vlm_m1/contract_v1_backup/`、`../_vlm_m1/kv_scatter_backup/`、`../_vlm_m0/wheels`、debug 硬链接目录等）仍待做。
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

# 真实模型 mask 评测报告
RAVEN_VLM_MODEL_DIR="$MODEL" RAVEN_ORT_LIB_PATH="$ORT" \
RAVEN_VLM_POLICY=require_gpu RAVEN_VLM_VARIANT=fp16 RAVEN_VLM_SKIP_HASH=1 \
CGO_ENABLED=0 go run ./tools/vlm_m6/eval_masks \
  -fixtures tools/vlm_m6/fixtures/mask_eval/manifest.json \
  -out tools/vlm_m6/out/mask_eval.json \
  -pred-dir tools/vlm_m6/out/mask_eval_masks -max-new-tokens 64 \
  > tools/vlm_m6/out/mask_eval.log 2>&1

# 真实模型 gated 回归测试
RAVEN_VLM_MODEL_DIR="$MODEL" RAVEN_ORT_LIB_PATH="$ORT" \
RAVEN_VLM_POLICY=require_gpu RAVEN_VLM_VARIANT=fp16 RAVEN_VLM_SKIP_HASH=1 \
CGO_ENABLED=0 go test ./vision/wevisone -run '^TestRealMaskEvaluationFixtures$' -v -count=1 -timeout 10m \
  > tools/vlm_m6/out/mask_eval_gated_test.log 2>&1
```
