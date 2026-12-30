# VLM Phase 7：manifest 能力一致性与请求/提示模态 fail-closed 报告

日期：2026-12-29  
状态：**已完成并验证**（纯 Go 单元测试、静态检查、真实 ORT DLL 测试、`reportcheck` 严格/历史双模式、真机 CUDA FP16 golden 与 mask decoder golden 回归均 PASS；未修改模型、ONNX 图、权重或 manifest）

## 1. 范围与结论

本切片补齐 `manifest.vlm.capabilities` 作为唯一能力声明源在执行入口的缺口：

1. **新增类型化错误 `ErrObjectHiddenUnavailable`**：请求 pre-norm `<OBJ>` hidden（`Request.CollectObjectHidden` 或 `CollectMaskFeatures`）但 manifest 声明 `object_hidden_pre_norm=false` 或 `text.obj_token_id < 0` 时 fail-closed，不再静默返回空 `ObjectHiddens`。
2. **加载期能力一致性校验**（新文件 `vision/vlm/capability.go`）：`mask_decoder=true ⇒ object_hidden_pre_norm=true`；`object_hidden_pre_norm=true ⇒ obj_token_id >= 0`；`tasks` 不得为空/重复；`task_evidence` 不得引用未声明任务。矛盾 manifest 在推理资源初始化前即失败。
3. **`video_token_id` 词表边界**：`-1`/`0` 视为未声明以兼容历史 manifest；正值必须位于 `[0, vocab_size)`。真实模型 `video_token_id=151656` 通过校验。
4. **请求期能力预检与迁移**：`validateRequestCapabilities` 在 tokenize/预处理/推理前检查 `CollectMaskFeatures`（先 mask decoder、再 pre-norm hidden）与 `CollectObjectHidden`；`CollectMaskFeatures` 缺少图像仍保留原错误；`validateMaskDecodeInput` 追加 `object_hidden_pre_norm=true` 复核，覆盖绕过 `Generate` 直接调用 `DecodeMasks` 的路径。
5. **提示模态 fail-closed**：tokenizer 编码后、`ExpandImageTokens`/prefill 前扫描原始 token id；提示含 `video_token_id` 时按 manifest `capabilities.video` 返回 `...capabilities.video=false` 或 `video input is not supported by this runtime`。单图与单轮由公开 API 类型（单 `image.Image` + 单 `Prompt`）静态限定。
6. **测试补齐**：新增 `vision/vlm/capability_test.go`（manifest 一致性、请求能力、提示模态、`Generate` 集成预检）；扩展 `mask_test.go`、`manifest_test.go` 与真实模型子用例 `video_prompt_rejected`。

最终验证：`phase7_validation.log` 纯 Go 全部包 `ok`、真实 ORT DLL `./ort ok 3.431s`、`go vet`/`go build` 通过、`golangci-lint` 0 issues、`reportcheck` 严格 3/3 与 legacy 1/1 通过；真实 CUDA FP16 `TestRealModelGoldenGenerate` **PASS 12.02s（13/13 子用例）**，`TestRealMaskDecoderGoldenParity` **PASS 49.05s**（single `max_abs=7.45e-06`、`mean_abs=1.85e-08`、`iou@0.5=1.0`；multi Q=3 通过）。ADR：`doc/adr/0008-capability-consistency-modality-fail-closed.md`。

## 2. 代码与工件变更

| 文件 | 变更 | SHA-256 |
|---|---|---|
| `vision/vlm/capability.go`（新） | `validateCapabilitiesManifest`、`validateRequestCapabilities`、`validatePromptModalities`：加载期能力一致性、请求期可选能力与 `<OBJ>` 依赖、视频 token fail-closed | 见 `phase7_sha256sums.txt` |
| `vision/vlm/capability_test.go`（新） | manifest/请求/提示三组负向与正向用例，以及用 fixture tokenizer 构造 `Engine` 的 `Generate` 预检集成测试（`<boxy>`=263 作为测试 manifest 的 video token） | 见 `phase7_sha256sums.txt` |
| `vision/vlm/manifest.go` | 加载流程在 mask 校验后调用 `validateCapabilitiesManifest`；`video_token_id` 边界校验（`-2` 拒绝、正值越界拒绝、`-1/0` 兼容） | 见 `phase7_sha256sums.txt` |
| `vision/vlm/vlm.go` | 新增 `ErrObjectHiddenUnavailable`；补充 `Request.CollectObjectHidden` / `CollectMaskFeatures` 契约注释 | 见 `phase7_sha256sums.txt` |
| `vision/vlm/engine.go` | `Generate` 接入 `validateRequestCapabilities`（含 `CollectMaskFeatures` 图像非空检查）与编码后 `validatePromptModalities` | 见 `phase7_sha256sums.txt` |
| `vision/vlm/mask.go` | `validateMaskDecodeInput` 增加 `object_hidden_pre_norm=true` 复核并返回 `ErrObjectHiddenUnavailable` | 见 `phase7_sha256sums.txt` |
| `vision/vlm/mask_test.go` | fixture 声明 `object_hidden_pre_norm=true`；新增 `noPreNorm` 期望 `ErrObjectHiddenUnavailable` | 见 `phase7_sha256sums.txt` |
| `vision/vlm/manifest_test.go` | 新增 `negative_video`（`video_token_id=-2`）与 `video_outside_vocab`（`video_token_id=32`）用例 | 见 `phase7_sha256sums.txt` |
| `vision/vlm/engine_real_test.go` | `TestRealModelGoldenGenerate` 新增 `video_prompt_rejected`：真实 tokenizer 产出 151656 且被 `capabilities.video=false` 拒绝（返回 nil result、无推理） | 见 `phase7_sha256sums.txt` |
| `doc/adr/0008-capability-consistency-modality-fail-closed.md`（新） | 固化能力一致性、`video_token_id` 兼容、请求/提示 fail-closed 与 mask 入口复核决策 | 见 `phase7_sha256sums.txt` |
| 历史文档状态注记 | `doc/vlm_inference_design.md` §9.1/§4.1、`doc/vlm_m6_eval_report_validation_report.md`、`doc/vlm_phase6_robustness_validation_report.md` 追加 Phase 7 注记；旧正文与历史 SHA 保留 | 见 `phase7_sha256sums.txt` |

说明：本轮仅改动 Go 侧能力校验与测试，未修改模型、ONNX 图、权重、manifest、解析策略或历史 golden。

## 3. 验证记录

### 3.1 纯 Go、静态检查、真实 ORT 与 reportcheck（`tools/vlm_m5/out/phase7_validation.log`）

按日志顺序：

- `gofmt -l ort vision/vlm vision/wevisone` → 空输出，`exit_code=0`。
- `CGO_ENABLED=0 go test -count=1 ./vision/vlm/... ./vision/wevisone ./vision/qwen3vl ./tools/vlm_m5/... ./tools/vlm_m6/eval_masks/... ./ort` → 所有包 `ok`，`exit_code=0`（含新增 `capability_test.go`）。
- `RAVEN_ORT_LIB_PATH=.../onnxruntime.dll CGO_ENABLED=0 go test -count=1 ./ort` → `ok 3.431s`，`exit_code=0`。
- `CGO_ENABLED=0 go vet ./...` → `exit_code=0`。
- `CGO_ENABLED=0 go build ./...` → `exit_code=0`。
- `golangci-lint run ./vision/... ./ort ./tools/vlm_m5/... ./tools/vlm_m6/eval_masks/...` → `0 issues.`，`exit_code=0`。
- `reportcheck`（默认严格）校验 `m7_capability_envelope.json`、`m7_evalrunner_bench200.json`、`m6/out/mask_eval.json` → `validated 3 report(s): passed=3 failed=0 legacy_without_envelope=0 require_envelope=true`，`exit_code=0`。
- `reportcheck -require-envelope=false -archive-dir <tmp> tools/vlm_m5/out/m5_capability.json` → `validated 1 report(s): passed=1 failed=0 legacy_without_envelope=1 require_envelope=false` 并归档，`exit_code=0`（临时目录已删除）。
- `models/vlm/wevisone-vl-2b-onnx/manifest.json` SHA-256 = `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`，`graph_contract_version = 3`（未修改）。

### 3.2 真实模型回归（`tools/vlm_m5/out/phase7_real_golden.log`）

环境：RTX 4070 Ti 12282 MiB，ORT 1.32.0 CUDA13，`RAVEN_VLM_POLICY=require_gpu`、`RAVEN_VLM_VARIANT=fp16`、`RAVEN_VLM_SKIP_HASH=1`、`RAVEN_VLM_M6_GOLDEN_DIR=../_vlm_m6/golden`、`CGO_ENABLED=0`。

- `TestRealModelGoldenGenerate` → **PASS 12.02s，13/13 子用例通过**：2 个取消 case、`video_prompt_rejected`、9 个 golden 生成 case、`obj_capture_square` hidden parity。与 Phase 4/5/6 一致，`multi_5obj_480x480` 仍存在既有 fp16 坐标末位容差（398/399），判定标准未改变。
- `TestRealMaskDecoderGoldenParity` → **PASS 49.05s**：single object `max_abs=7.45e-06`、`mean_abs=1.85e-08`、`iou@0.5=1.000000`、`gt_pos=19321 pred_pos=19321`（duration 14.23s）；multi-object Q=3 通过（31.17s）。新能力前置校验未影响真实 mask decoder 解码与数值一致性。

## 4. 决策与边界

- **fail-closed 而非静默降级**：矛盾能力声明在加载期拒绝；未声明的 optional hidden/mask 能力在请求期返回类型化错误；视频 token 不被当作普通文本 token 参与 prefill。
- **向后兼容**：`video_token_id` 为 `-1` 或 `0` 的历史 manifest 不启用视频 token 扫描；真实模型带正值 `151656`，正常图文提示不受影响。
- **不伪造支持**：即使未来 manifest 声明 `video=true`，当前运行时也只有单图 prefill，仍显式返回 `video input is not supported by this runtime`，直到真正实现并验证视频链路后再更新。
- **不改变正常路径结果**：无能力请求的纯文本/单图推理、image preprocessing、prefill/decode、mask 解码数值与 golden 回归结果保持一致；未修改 ORT 调用序列与图契约。
- **验证边界**：仅在 Windows x64 + ORT 1.32.0 CUDA13 环境验证；未声称其他平台、4B、数据集或多模态已验证。

## 5. 下一阶段及未实施任务

以下任务**仍未实施**（接续 Phase 6 §5，并移除已关闭的 manifest 能力声明执行项）：

1. **真实标注数据集与能力签署（最高优先级，环境受限）**：中文 OCR、Referring、Counting、VQA/caption、mask/alpha 分割与抠图；依据真实计数/空目标数据重评 `RejectWholeImageBoxes`；计数拒识/重试策略；分割/抠图正式签署。当前 manifest `vlm.capabilities.tasks` 仍为 `detection/segmentation/ocr`。
2. **Qwen3-VL-4B 全链路（阻塞：本环境无 4B ONNX 导出）**：ONNX/manifest 导出、L1–L5 校验、Go CUDA strict-EP golden、VQA/caption 验收。
3. **高分辨率与多模态边界**：1280x1280 及更大图仍因 12 GiB 显存 OOM（chunked prefill 不降低 vision encoder 峰值）；多图、视频需要 vision encoder 峰值优化或新的显式 safety envelope + manifest 声明，并在实现后更新 `capabilities.video` 等签署与运行时预检。
4. **CUDA 量化复评**：QDQ/静态 INT8 或 CUDA MatMulNBits，在 2B/4B 上做任务指标对比与 manifest 变体签署（FP16 为 GPU 主线，INT8/INT4 为候选且须保留回退路径）。
5. **正式任务 API 与 manifest 签署**：`TaskCount→count_box` 入口别名已有且 `BuildPrompt` 保持官方白名单；point/referring/counting 的正式方法、结果 schema 与 manifest `count_box` 等仍需能力签署后再开放。
6. **评测工程化剩余项**：llama.cpp 同配置参考基线；预处理与 OpenCV 字节级 parity（`03_preprocess_parity.py` 需系统 Python+cv2 与 bench 数据）；磁盘清理（`../_vlm_m1/contract_v1_backup/`、`../_vlm_m1/kv_scatter_backup/`、`../_vlm_m0/wheels`、debug 目录等，本轮未删除文件）。
7. **可选健壮性/平台扩展**：跨平台运行时兼容（manifest `runtime_compat.platforms` 仅 `windows-x64`）；`SessionOptions.ANEConversionHint` 在非 Apple 平台的覆盖/验证；真实多版本 ORT DLL 矩阵回归；M3 EP 分配统计报告 R12。
8. **仓库遗留 TODO 项**：`doc/todo.md` 中的 tokenizer `AcquireOrPlaceholder`/`LoadCachedOnly` 拆分与 `MaskThreshold` 迁入 `ModelConfig` 仍未实施。

## 6. 约束遵守

- `vision/vlm/eval` 保持纯 Go，不导入 `vision/vlm` 或 ORT；`vision/wevisone` 生产代码未导入 `vision/qwen3vl`；`ort` 保持零 CGO（`CGO_ENABLED=0`）。
- 未修改 `vendor/`、第三方 `include/` C 头文件、内置字体、模型/ONNX/权重、历史 `m1_golden.json` 或 manifest；所有改动未修改历史报告正文数值，仅追加状态注记。
- 新增报告/ADR 为 UTF-8；校验清单 `tools/vlm_m5/out/phase7_sha256sums.txt` 使用 LF 换行以便 `sha256sum -c` 通过。
- 本轮验证仅覆盖已运行命令与真实 CUDA FP16 golden / mask golden 回归；未捏造数据集、4B、视频或多平台验证。

## 7. Phase 8 状态注记（2026-12-29）

- Phase 8 在 Phase 7 能力边界切片之后关闭了**报告契约缺口**：纯 Go `reportcheck` / `eval.ValidateReport` 现在可离线校验 7 份模型 artifact validation report 的 §4.5.2 provenance 完整性与 summary 一致性（ADR 0009、`doc/vlm_phase8_artifact_report_provenance_gate_report.md`）。
- Phase 7 的代码、真实 CUDA FP16 golden/mask golden 结果、manifest 能力声明与 fail-closed 语义未被 Phase 8 修改；Phase 7 记录的历史 SHA 仍然有效。
- Phase 7 §5 列出的未实施任务中，数据集/4B/高分辨率/量化/正式任务 API/跨平台/仓库 TODO 等仍保持未实施；Phase 8 未关闭其中任何一项。最新任务清单以 Phase 8 报告 §5 为准。
