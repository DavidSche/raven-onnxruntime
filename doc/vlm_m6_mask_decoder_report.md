# M6 / Phase 2 第四切片报告：Mask Decoder Go 运行时与 graph contract v3

- 日期：2026-12-29
- 状态：**Go 侧 Mask Decoder 通路已落地并通过纯 Go 单测、真实模型 mask golden 对拍与 WeVisOne 分割端到端验证；后续（2026-12-29）已补齐 mask 评测基础设施与合成 GT 分割/抠图真实模型验证（见 `doc/vlm_m6_mask_eval_report.md`），并补齐多实例 GT 最优匹配、实例级 mask 指标、多目标合成 GT 与 `RejectWholeImageBoxes` 配对回归（见 `doc/vlm_m6_mask_instances_report.md`）；M6 的真实标注 mask 数据集指标、matting 能力签署、OCR/Referring/Counting 指标与后续 Phase 2 项仍未完成（见 §5）**。
- 设计依据：`doc/vlm_inference_design.md` §3.3、§4.2、§4.3、§5.3、§7 M6；前置报告：`doc/vlm_m6_report.md`、`doc/vlm_m7_report.md`、`doc/vlm_phase2_kv_capacity_report.md`。
- 工具链：`go1.26.2 windows/amd64`，`CGO_ENABLED=0`；ONNX Runtime 1.32.0（CUDA 13 GPU 包，`E:/study-place/Davidche/2026/raven/lib/onnxruntime-win-x64-gpu_cuda13-1.32.0/lib/onnxruntime.dll`）；RTX 4070 Ti 12 GiB。
- 制品/契约：`graph_contract_version=3`；manifest SHA-256 `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`；`fp32/mask_decoder.onnx` SHA-256 `ca38aeead6000edb5f36e1e87e11ec2862352cd878fed0f8b2e864f54431c595`；本轮未修改 manifest、ONNX 图或模型权重。
- 拓扑约束保持：零 CGO；`vision/wevisone` 不导入 `vision/qwen3vl`；`vision/vlm/eval` 不导入 `vision/vlm`/ORT；`vision/vlm` 不导入具体模型业务包；未修改 `vendor/`、第三方 `include/` C 头、字体或生成产物（仅新增 Go 源码/测试源码与一个小型测试 fixture）。

## 1. 结论

Python 侧上一轮已交付 `fp32/mask_decoder.onnx`、vision 的 `premerge_features_0..3`、contract 3 manifest 与 `validation-report-fp32-mask-decoder.json`（pass=true）；本轮补齐了 Go 侧运行时的缺口：

1. **Graph contract v3 支持**：`SupportedGraphContractVersion=3`；manifest 校验新增 `mask_decoder` 段与 `vision.premerge_feature_layers` 严格校验，`capabilities.mask_decoder=true` 时校验 graph 路径/FP32/权重 SHA/seg token/merge size/cnn size/4 层 feature layers/CPU arena 与 mem pattern 必须禁用/threshold_version/validation_report/export_record/sub_models 一致性，并要求 mask graph 在 `vlm.files` 中。
2. **Mask decoder 会话与推理**：新增 FP32 CPU-only mask session（`SetCpuMemArena(false)`、`SetMemPattern(false)`、独立线程配置，不 append CUDA）；校验输入 `cnn_image/premerge_features_0..3/t_seg/boxes` 与输出 `mask_logits/mask_logits_aux/mask_logits_coarse/mask_logits_lowres` 全部存在且为 float32；`DecodeMasks(ctx, MaskDecodeInput)` 在 `opMu` 内串行执行，完整释放所有 ORT Value，失败 fail-closed。
3. **预处理与后处理**：`cnn_image` 用 `imageproc.ProcessCNN(img, md.CNNImageSize)` 生成 `[1,3,1024,1024]` float32 CHW；`premerge_features`/`t_seg`/`boxes` 按 `[1,C,H,W]`/`[Q,hidden]`/`[Q,4]` 输入；只读 `mask_logits [Q,S,S]`，其余输出校验存在后随所有输出一起释放；后处理严格镜像官方 `_masks_from_logits`：逐元素 sigmoid 后 bilinear 缩放到原图 `(width,height)`、`align_corners=False`，返回 `MaskMap{Box, Width, Height, Probabilities}`。
4. **公共 API 扩展**：`Request.CollectMaskFeatures`（隐含 `CollectObjectHidden`；无 mask 能力返回 `ErrMaskDecoderUnavailable`；无图返回错误）；`GenerationResult.PremergeFeatures`；`ExecutionInfo.MaskProvider`（有 mask session 时为 `"cpu"`）；`ModelInfo.MaskDecoder/MaskCNNImageSize/MaskVisionFeatureLayers`；`Engine.MaskDecoderAvailable()`。
5. **WeVisOne 任务层**：`TaskResult.Masks []MaskMap`；`WeVisOne` 接口新增 `Segment`/`Matte`；`RunTask` 对 segmentation/matting 自动设置 `CollectObjectHidden/CollectMaskFeatures`，校验 manifest `mask_decoder=true`，按响应顺序将 `ParseSegBoxes(raw.Text)` 与 `raw.ObjectHiddens` 以 `min(len(boxes), len(hiddens))` 配对（截断时少一个 hidden 不伪造），`RejectWholeImageBoxes` 同时丢弃整图框及其配对 hidden 保持索引对齐，再调用 `DecodeMasks` 写入 `Masks`；无 `<OBJ>`/无框时返回空 masks，不伪造结果。
6. **验证通过**：纯 Go 单测、`go vet ./...`、`golangci-lint run ./vision/...`（0 issues）、`gofmt -l vision`（无输出）、真实模型 mask golden 对拍与 WeVisOne 分割端到端全部 PASS；既有真实模型 `TestRealModelGoldenGenerate` 在本轮回归通过。

## 2. 变更文件

### 2.1 `vision/vlm`

- `vlm.go`：新增 `ErrMaskDecoderUnavailable`、`Request.CollectMaskFeatures`、`VisionFeatureMap`、`MaskMap`、`MaskDecodeInput`、`GenerationResult.PremergeFeatures`、`ExecutionInfo.MaskProvider`、`ModelInfo.MaskDecoder/MaskCNNImageSize/MaskVisionFeatureLayers`。
- `manifest.go`：`SupportedGraphContractVersion=3`；`visionManifest.PremergeFeatureLayers`；`maskDecoderManifest`；`validateMaskDecoderManifest`（覆盖 `capabilities.mask_decoder=true` 的完整约束）；`validatedManifest.MaskGraphPath/HasMaskDecoder`；mask graph 加入 `requiredListed`（必须在 `vlm.files` 声明）。
- `sessions.go`：`runtimeSessions.maskSess` 创建/校验/幂等销毁；`setupCPU` 通过 `createThreeSessions`、`setupCUDA` 在认证路径中创建 mask session，失败经 `fail()` 统一清理 session 与已注册 provider 库；`validateSessionContract` 在 `HasMaskDecoder` 时要求 vision 输出含 `premerge_features_0..3`；`validateMaskSessionContract` 校验 mask 图 I/O 名称与全 float32；`ExecutionInfo.MaskProvider` 按 `maskSess != nil` 填 `"cpu"`。
- `engine.go`：`runVision` 改为返回 `visionOutputs` 结构，仅当请求 `CollectMaskFeatures` 时读取并校验 4 张 premerge 特征（形状 `[1,vision_hidden,gridH,gridW]`、长度、finite）；`Generate` 增加 `CollectMaskFeatures` 能力/图像校验并把 hidden 捕获条件扩展为 `CollectObjectHidden || CollectMaskFeatures`；结果填充 `PremergeFeatures`；`ModelInfo()` 填 mask 字段；新增 `MaskDecoderAvailable()`。
- `mask.go`（新）：`validateMaskDecodeInput`（manifest/box/hidden/premerge 形状、范围、finite、与图像 SmartResize 网格一致）、`DecodeMasks`、`postprocessMaskLogits`、`resizeBilinearAlignCornersFalse`。
- `mask_test.go`（新）：manifest valid/invalid 21 个负向子用例；`validateMaskDecodeInput` 17 个负向子用例；PyTorch 合成 golden 的 sigmoid+bilinear 对拍（2×2→3×3、2×3→4×5、identity）；`DecodeMasks` 生命周期守卫。
- `mask_golden_test.go`（新）：真实模型 gated mask golden 对拍（单对象概率图 + 三对象 batch）。
- `engine_real_test.go`：`checkExecutionInfo` 增加 `MaskProvider` 必须为 `""` 或 `"cpu"` 的约束。

### 2.2 `vision/wevisone`

- `engine.go`：`MaskMap = vlm.MaskMap` 类型别名；`TaskResult.Masks []MaskMap`；`WeVisOne` 接口新增 `Segment`/`Matte`；`RunTask` 分割/抠图 mask 解码与 `selectMaskInputs` 对齐 helper。
- `task_test.go`：`TestSelectMaskInputs`（截断配对、整图框与 hidden 同步过滤）、`TestSegmentMatteValidation`。
- `real_test.go`：真实 segmentation 任务增加 `Masks` 数量/384×384 形状/概率范围与 finite/非空前景/Box 与 Items 对齐/`MaskProvider="cpu"` 断言。

### 2.3 测试 fixture

- `tools/vlm_m6/fixtures/mask_decoder_single_expected.npz`（560,390 bytes，SHA-256 `6c21fe4509a5b9185f85af856ca624ac9dd3d5c8c8ad3e9b52e588bab9815dba`）：`probabilities (1,384,384) float32`，由交付的 `fp32/mask_decoder.onnx` 输出经 PyTorch sigmoid + bilinear resize（`align_corners=False`）到 384×384 生成，用于 Go 侧端到端对拍。

## 3. 验证记录（本轮实际执行）

### 3.1 静态检查与纯 Go 测试

```bash
gofmt -l vision                                            # 无输出
CGO_ENABLED=0 go vet ./...                                # 通过
/e/study-place/go-root/bin/golangci-lint run ./vision/... # 0 issues
CGO_ENABLED=0 go build ./...                              # 通过
CGO_ENABLED=0 go test ./vision/...                        # 全 PASS（无 env 时 real gated 测试 Skip）
```

其中新增纯 Go 测试在 `go test ./vision/vlm ./vision/wevisone` 中 PASS（`ok .../vision/vlm 0.715s`、`ok .../vision/wevisone`）。

### 3.2 PyTorch golden 对齐

- `TestPostprocessMaskLogitsMatchesPyTorchGolden`：2×2→3×3、2×2→2×2（sigmoid 后恒等）与 `resizeBilinearAlignCornersFalse` 的 2×3→4×5 对拍容差 2e-6，全部通过。

### 3.3 真实模型 gated 测试（`require_gpu` + `fp16` + `RAVEN_VLM_SKIP_HASH=1`）

`ExecutionInfo` 实际值：

```text
Policy=require_gpu Provider=cuda ORTReportedVersion=1.32.0 CUDAInitialized=true StrictEP=true
VisionProvider=cuda EmbedProvider=cpu DecoderProvider=cuda MaskProvider=cpu
ModelArtifactID=wevisone-vl@tencent/WeVisOne-VL-2B@fcf8c8ca7fa481b514005ef591c8b72bed39618a#manifest-sha256:671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188
GraphContractVersion=3 Variant=fp16 ActivationDType=float16
```

- `TestRealMaskDecoderGoldenParity`（PASS，45.44s）：
  - 单对象 Q=1：`max_abs=7.45e-06`、`mean_abs=1.85e-08`、`IoU@0.5=1.000000`、`gt_pos=pred_pos=19321`（384×384），推理耗时 11.63s；阈值要求 `max_abs<=2e-3`、`IoU>=0.999`。
  - 多对象 Q=3：输出 3 张 384×384 概率图，形状/范围/finite/前景非空全部通过，耗时 29.05s。
- `TestRealWeVisOneTaskLayer`（PASS，24.78s）：
  - segmentation 返回 2 个 mask，box 分别为 `[0.25 0.312 0.748 0.715]`（area>0.5 = 29605 px）与 `[0.3 0.365 0.448 0.441]`（1593 px），与 Items box 一致；OCR 输出 `停止安全出口`；native prompt 两个框响应正常。
- `TestRealModelGoldenGenerate`（PASS，7.15s）：全部 12 个子用例通过（cancelled 边界、8 个 golden 响应、`obj_capture_square` hidden parity cosine=0.999992556096），确认 contract 3 与新增 premerge 输出未改变既有生成行为。

未在本轮复跑的真实项：fp32 variant 的完整真实生成、`cpu_only` 策略下加载含 mask session 的模型、性能基准与 1280+ 多图/视频（属下一阶段）；本轮只运行了上述 gated 用例。

### 3.4 关键文件 SHA-256

```text
vision/vlm/vlm.go                         d316aa537328c1079cee813214438b5c74c79d76104c51b0fb8a5def7427c509
vision/vlm/manifest.go                    d6c5412988510694e1cc07a539328699121af08a41c1ed305cc77c17c0bbf136
vision/vlm/sessions.go                    523e841d995957302fb04e8fb9a38a2269d26fb881e33fbb05a67e70f0b1a59b
vision/vlm/engine.go                      55af29fbaa4c8ddb5f5fbcbc9633dc5cf17c11c88d96a270cebd31c5a44fbeee
vision/vlm/mask.go                        157cd9b6d4579ea08dead55216e727f54c3d4d8a69ec10a7f24700296d77cdce
vision/vlm/mask_test.go                   0e43a2687aca16b951bb7924da72c211dbecbace5f51c9b8284cd2870d4a6ac9
vision/vlm/mask_golden_test.go            9d7430cab538e6638328559fda2e50f4d6b06411a3a054cf1b3e00937559c014
vision/vlm/engine_real_test.go            b791229849d1802fd283c2d309b278888259391ffc9315c6be71865ba2245939
vision/wevisone/engine.go                 06a1f746babc0f8e6c4de74c169d2fa073ff575175c30b209b9d535c1baa3f63
vision/wevisone/task_test.go              1162818349ec31ad94649f1d9573534a3fd542d1aa5c007914c83496dcbfd3a8
vision/wevisone/real_test.go              87eeddcde944d22205d4a681e6caa2501381d90427e1efc874b0dffb0fef9e91
tools/vlm_m6/fixtures/mask_decoder_single_expected.npz  6c21fe4509a5b9185f85af856ca624ac9dd3d5c8c8ad3e9b52e588bab9815dba
models/vlm/wevisone-vl-2b-onnx/manifest.json             671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188
models/vlm/wevisone-vl-2b-onnx/fp32/mask_decoder.onnx    ca38aeead6000edb5f36e1e87e11ec2862352cd878fed0f8b2e864f54431c595
```

## 4. 完整性自检与已知边界

- **不静默降级/截断**：`CollectMaskFeatures` 无 mask 能力直接报 `ErrMaskDecoderUnavailable`；segment/matte 在能力缺失或任务未声明时显式报错；box/hidden 数量不一致由 `DecodeMasks` fail-closed；生成截断导致 hidden 少于 `<OBJ>` 时按 `min` 只解码可配对项，不伪造 hidden；premerge 形状/网格与图像不一致直接报错。
- **资源生命周期**：mask 输入 Value 与全部输出 Value 在 `DecodeMasks` 内 defer 销毁；mask session 在 `destroy`/`close` 中释放；setupCUDA 失败路径经 `fail()` 释放 session 并注销 provider 库；`Destroy()` 幂等由既有生命周期测试覆盖。
- **Mask 固定 CPU/FP32**：mask session 不 append CUDA，manifest 强制 `precision=="fp32"`、`cpu_mem_arena==false`、`cpu_mem_pattern==false`，`validateMaskSessionContract` 强制全部 I/O 为 float32；`ExecutionInfo.MaskProvider="cpu"` 如实暴露。
- **未声明任务**：当前 manifest `capabilities.tasks=[detection,segmentation,ocr]`，`matting` 尚未声明为已验证任务，因此 `Matte()` 目前会按既有能力规则返回 `task "matting" is not declared verified`；实现已就绪，需连同官方 matting prompt/数据集验证后再签署。
- **未验证项**：真实 mask 数据集指标、matting/OCR 分割指标、whole-image box 默认策略、CPU-only 真实加载与 fp32 全量回归未在本轮执行，列入 §5。

## 5. 下一阶段仍未实现任务（更新自 phase2 §10.5）

### 5.1 M6 真实能力数据集与指标（最高优先级）

1. [进展 2026-12-29：已实现纯 Go mask IoU/Dice/Boundary F1/MAE 指标、聚合/失败样例、`eval_masks` 工具与 4 个合成 GT fixtures，真实模型 4/4 通过（见 `doc/vlm_m6_mask_eval_report.md`）；后续已实现多实例 GT 最优匹配（最大匹配数优先、再最大总 IoU）、实例级 Precision/Recall/F1 与漏检/多检、多目标合成 GT fixtures（6 个 case / 8 实例，真实模型 6/6 通过、实例 F1=1）及 `RejectWholeImageBoxes` 默认/开启配对回归（见 `doc/vlm_m6_mask_instances_report.md`）；真实带 mask 标注数据集与真实数据上的默认策略结论仍未完成。] 用带 mask 标注的数据集验证分割/抠图 IoU、Dice、边界质量与失败集；评估 `RejectWholeImageBoxes` 默认策略与回归。
2. 真实中文 OCR、Referring、Counting 数据集指标与整图框/拒识/重试回归；`val602`/`bench200` 数据集统计与长跑评测封套（`tools/vlm_m5/evalrunner`）。
3. [进展 2026-12-29：合成 GT matting fixture 经官方 prompt 与探索性 mask 通路验证通过，但因缺真实标注数据集尚未修改 manifest/签署能力。] 若确认 `matting` 能力：补齐官方 matting prompt/数据验证后更新 manifest 与导出记录，再声明 `capabilities.tasks` 包含 matting；同时决定 OCR 是否需要 masks 输出或保持仅任务解析。

### 5.2 KV 容量化性能/显存收口与长上下文

1. 优化容量边界步成本（初始容量策略、减少每步全容量 `Concat/Where/Gather`、避免 `ensureCapacity` 同时持有 4 套缓冲）。
2. 6144/8192 真实推理复测（当前 12 GiB 显存不足/未测，默认安全包络拒绝）、>100 cycle 的 handles/内存曲线（500-cycle）。
3. 先确认 GPU 空闲后运行 `tools/vlm_m5/capability` 产出能力封套、bench200 真实评测与性能基线的最终收口。

### 5.3 Qwen3-VL-4B 与量化/多模态边界

1. 获取/导出完整 Qwen3-VL-4B ONNX 与 manifest，完成 L1–L5、Go CUDA strict-EP golden、VQA/caption 验收。
2. CUDA 兼容量化复评（QDQ/静态 INT8 或 CUDA MatMulNBits）；2B/4B 的 FP16/INT8/INT4 任务指标、延迟与内存结论。
3. 1280+ 分辨率/分块注意力、多图与视频（需先更新 manifest 能力声明与安全包络）。

### 5.4 评测工程化、上层 API 与健壮性

1. 评测封套校验/报告 schema 接入 CI 归档；补 llama.cpp 同配置基线；预处理与 OpenCV 字节级 parity；~~统一 `m1_golden` prompt 侧数组与 manifest `min_pixels=16384` 的 stale 差异~~ **Phase 4 已通过伴随 fixture 显式对齐（历史 golden 保留）**。
2. 上层任务签名扩展：~~`TaskCount→count_box` 入口别名~~ **Phase 4 已完成，manifest 未签署 `count_box` 前仍拒绝执行**；`TaskPoint/Referring` 的完整声明与验证仍待能力签署。
3. 健壮性：评估/修复 `examples.TestAccDetModelsCuda`（601s）既有问题；补 `ort` 异常负向用例；`ort` 集成测试 DLL 路径 CI 可配置性；磁盘清理（`../_vlm_m1/contract_v1_backup/`、`../_vlm_m1/kv_scatter_backup/`、`../_vlm_m0/wheels`、debug 硬链接目录等）。

## 6. 复现命令

```bash
cd /e/study-place/Davidche/2026/raven/raven-onnxruntime
export MODEL='models/vlm/wevisone-vl-2b-onnx'
export ORT='E:/study-place/Davidche/2026/raven/lib/onnxruntime-win-x64-gpu_cuda13-1.32.0/lib/onnxruntime.dll'

gofmt -l vision
CGO_ENABLED=0 go vet ./...
/e/study-place/go-root/bin/golangci-lint run ./vision/...
CGO_ENABLED=0 go test ./vision/...

RAVEN_VLM_MODEL_DIR="$MODEL" RAVEN_ORT_LIB_PATH="$ORT" \
RAVEN_VLM_POLICY=require_gpu RAVEN_VLM_VARIANT=fp16 RAVEN_VLM_SKIP_HASH=1 \
CGO_ENABLED=0 go test ./vision/vlm -run '^TestRealMaskDecoderGoldenParity$' -v -timeout 15m

RAVEN_VLM_MODEL_DIR="$MODEL" RAVEN_ORT_LIB_PATH="$ORT" \
RAVEN_VLM_POLICY=require_gpu RAVEN_VLM_VARIANT=fp16 RAVEN_VLM_SKIP_HASH=1 \
CGO_ENABLED=0 go test ./vision/wevisone -run '^TestRealWeVisOneTaskLayer$' -v -timeout 15m

RAVEN_VLM_MODEL_DIR="$MODEL" RAVEN_ORT_LIB_PATH="$ORT" \
RAVEN_VLM_POLICY=require_gpu RAVEN_VLM_VARIANT=fp16 RAVEN_VLM_SKIP_HASH=1 \
CGO_ENABLED=0 go test ./vision/vlm -run '^TestRealModelGoldenGenerate$' -v -timeout 20m
```

注：mask golden 输入默认从 `../_vlm_m6/golden/mask_decoder_single_obj.npz` 与 `mask_decoder_multi_3obj.npz` 读取（可用 `RAVEN_VLM_M6_GOLDEN_DIR` 覆盖），期望概率 fixture 位于 `tools/vlm_m6/fixtures/mask_decoder_single_expected.npz`；无对应环境变量时所有真实模型测试按 gated 规则 Skip，不静默降级。
