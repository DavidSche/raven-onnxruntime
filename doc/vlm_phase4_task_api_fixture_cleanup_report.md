# VLM Phase 4：任务 API 别名、manifest 对齐 fixture 与 ORT 健壮性负向用例报告

日期：2026-12-29  
状态：**已完成并验证**（纯 Go 校验 + 真机 CUDA FP16 golden 回归通过；未修改模型、ONNX 图、权重或 manifest）

## 1. 范围与结论

本切片关闭了上一阶段遗留的三个低风险、可独立验证的工程化缺口：

1. **任务 API 别名对齐**：`TaskCount` 在设计 API 中已定义为计数任务常量，此前 `BuildPrompt` / `RunTask` 只接受官方任务名 `count_box`，导致上层调用 `RunTask(ctx, img, TaskCount, ...)` 报 `unknown task`。本轮在任务入口层将 `TaskCount` 显式解析为 `count_box`，`BuildPrompt` 仍严格保持官方 11 任务集合；由于 manifest `capabilities.tasks` 仍不含 `count_box`，`RunTask(TaskCount)` 仍按 fail-closed 明确拒绝执行，不宣称计数能力已验证。
2. **`m1_golden` stale prompt 数组对齐**：历史 `tools/vlm_m1/fixtures/m1_golden.json` 冻结用于 L1–L5 与真实 golden 回归，保留不改；新增伴随 fixture `tools/vlm_m1/fixtures/m1_manifest_prompt_fixture.json`，按 manifest `min_pixels=16384` / `max_pixels=2073600` 重新生成 prompt 侧数组（`input_ids`、`image_grid_thw`、`pixel_values`、M-RoPE），并在 Go 预处理与 M-RoPE 测试中强制校验。历史 `fixtureConfigFromM1Processor()` 的 HF 默认配置语义保留并显式注释。
3. **`ort` 纯 Go 健壮性负向用例**：补齐 nil/零 handle/销毁后调用、越界 tensor 索引等 fail-closed 校验与测试，全部在调用 ORT C API 前拒绝。

最终验证：纯 Go 测试全通过；`RAVEN_ORT_LIB_PATH` 下 `./ort` 全通过；`go vet`、`go build`、`golangci-lint`（0 issues）通过；`reportcheck` 3/3 通过；真实 CUDA FP16 `TestRealModelGoldenGenerate` 全部子用例 PASS（9.00s）。验证日志：`tools/vlm_m5/out/phase4_validation.log`、`tools/vlm_m5/out/phase4_real_golden.log`。

## 2. 代码与工件变更

| 文件 | 变更 | SHA-256 |
|---|---|---|
| `vision/wevisone/engine.go` | `RunTask` 在官方任务名校验前将 `TaskCount` 解析为 `count_box`；`Count()` 委托 `RunTask(..., TaskCount, ...)`；标记/分割门控使用 canonical task | `b8ce137f286d8cb906a351782efc11f544825a4f695a2759e243384429b79100` |
| `vision/wevisone/task_test.go` | 断言 `RunTask(TaskCount)` 返回 `count_box` 的未验证拒绝且不含 `unknown task`；断言 `BuildPrompt(TaskCount)` 仍拒绝 | `de45b14f70a1b0167f35b7c973d2fade0f95e5ac1733c6ad1e23ce6af7426e23` |
| `tools/vlm_m1/09_prepare_manifest_prompt_fixture.py` | 新生成脚本：显式用 manifest `min_pixels/max_pixels` 与本地 source model 生成伴随 fixture，记录 manifest/legacy SHA 与 chat/input/pixel 校验值 | `bdd33f85cde6c6fc796b0b3bec9f8435de7eb186f6a317a6808d758b7f5c99e6` |
| `tools/vlm_m1/fixtures/m1_manifest_prompt_fixture.json` | 新伴随 fixture（10 cases，172896 bytes，schema `vlm-m1-manifest-prompt-v1`，不覆盖历史 golden） | `91ab8629d76bad170618d76fba8913286f45001e6e0451bf00e90d96017f0d5f` |
| `vision/vlm/imageproc/imageproc_test.go` | 新增 `TestProcessParityWithManifestPromptFixture`：校验 fixture processor limits 与 `DefaultConfig()` 一致，并逐 case 校验 grid/visual token/pixel shape/pixel_values SHA | `2e0c8a2cec120ad4bc66566f78108fec5c50b4f623e820ffbd7c0063db1e2307` |
| `vision/vlm/mrope/mrope_test.go` | 抽取 `checkMropeGolden`；保留 `TestMropeMatchesM1GoldenCases`，新增 `TestMropeMatchesManifestPromptFixture` 校验共享 fixture 的 position_ids/rope_delta | `40ae5a66bae43fbb0a2822597c534b5ed2af7ac59227248a322c32243eb7e466` |
| `ort/value.go` | 增加 `Value.valid()`；`GetShape`/`GetElementCount`/`getTypeAndShapeInfo` 拒绝 nil/零 handle/销毁后 Value；`Destroy()` 对 nil 安全且保持幂等 | `54b9d0861553423003e194f060f5e4061da61cf7516f47bd78a5b182c1eb67a1` |
| `ort/session.go` | 增加 `Session.valid()` 与索引校验；`Run`/`RunWithOptions`/`GetInputShape`/element type 入口拒绝 nil/销毁 Session；负索引与超界索引在 C API 前拒绝 | `999f9ecae3884a53c9cb55b6414783df2b51b66a0c9661cd28a9bb98594c9e20` |
| `ort/negative_test.go` | 新增 `TestValueMethodsRejectNilDestroyedAndUseAfterDestroy`、`TestSessionAndBindingRejectNilDestroyedAndOutOfRange`；覆盖 `GetTensorData`、`IoBinding.BindInput` 的 nil/销毁路径与 `Destroy` 幂等/释放次数 | `d862390551061ce61404b06d867f22d867e3632a959ab8100590b6ea444218bd` |

说明：`ort/iobinding.go` 的空 tensor name 校验为上一阶段已有改动，本轮未修改；`Value.Destroy` 幂等计数通过伪造 `apiFuncs.releaseValue` 在纯 Go 单元测试中验证，不依赖 DLL。

## 3. 验证记录

### 3.1 纯 Go 与静态检查（`tools/vlm_m5/out/phase4_validation.log`，SHA-256 `3254d8efa7a94e09601717fcb035aa9622cb6816cf2b476efbba0377a45a93f7`）

执行命令与结果（按日志顺序）：

- `CGO_ENABLED=0 go test -count=1 ./vision/vlm/... ./vision/wevisone ./vision/qwen3vl ./tools/vlm_m5/... ./tools/vlm_m6/eval_masks/... ./ort` → 所有测试包 `ok`，`exit_code=0`。
- `RAVEN_ORT_LIB_PATH=E:/study-place/Davidche/2026/raven/lib/onnxruntime-win-x64-gpu_cuda13-1.32.0/lib/onnxruntime.dll CGO_ENABLED=0 go test -count=1 ./ort` → `ok`，`exit_code=0`。
- `CGO_ENABLED=0 go vet ./...` → `exit_code=0`。
- `CGO_ENABLED=0 go build ./...` → `exit_code=0`。
- `golangci-lint run ./vision/... ./ort ./tools/vlm_m5/... ./tools/vlm_m6/eval_masks/...` → `0 issues.`，`exit_code=0`。
- `CGO_ENABLED=0 go run ./tools/vlm_m5/reportcheck tools/vlm_m5/out/m7_capability_envelope.json tools/vlm_m5/out/m7_evalrunner_bench200.json tools/vlm_m6/out/mask_eval.json` → `validated 3 report(s): passed=3 failed=0 legacy_without_envelope=0 require_envelope=true`，`exit_code=0`。

### 3.2 真实模型回归（`tools/vlm_m5/out/phase4_real_golden.log`，SHA-256 `a648af4299ed5b9059db3e3b3c8028d378c2fa4f17f1bee89a422665c09e830a`）

- 环境：RTX 4070 Ti 12282 MiB，ORT 1.32.0 CUDA13，`RAVEN_VLM_POLICY=require_gpu`、`RAVEN_VLM_VARIANT=fp16`、`RAVEN_VLM_SKIP_HASH=1`、`CGO_ENABLED=0`。
- 命令：`env RAVEN_VLM_MODEL_DIR=models/vlm/wevisone-vl-2b-onnx RAVEN_ORT_LIB_PATH=.../onnxruntime.dll RAVEN_VLM_POLICY=require_gpu RAVEN_VLM_VARIANT=fp16 RAVEN_VLM_SKIP_HASH=1 CGO_ENABLED=0 go test ./vision/vlm -run '^TestRealModelGoldenGenerate$' -count=1 -v -timeout 25m`
- 结果：`PASS`，`TestRealModelGoldenGenerate` 9.00s，全部 12 个子用例（2 cancellation + 10 golden/capture）通过；fp16 坐标末位允许差异按既有测试断言记录（`multi_5obj_480x480` 的 `398/399` 末位差异为既有 fp16 容差行为），OBJ pre-norm hidden parity `cosine=0.999993`。

### 3.3 模型契约未变

- `models/vlm/wevisone-vl-2b-onnx/manifest.json` SHA-256 保持 `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`，`graph_contract_version=3`，未修改模型目录、ONNX 图或权重。

## 4. 决策与边界

- **历史 golden 不重写**：`m1_golden.json` 是既有 L1–L5 与真机回归的冻结工件，改写会使历史日志/哈希不可复现；采用独立伴随 fixture，并在测试中显式校验 manifest 限值，满足“对齐必须显式”的要求。
- **不静默改变 `fixtureConfigFromM1Processor()`**：该函数明确表示历史 HF 默认 `shortest_edge=65536/longest_edge=16777216`；默认 Go 路径由 `DefaultConfig()` 与 manifest 对齐，两个 fixture 分别锁定各自语义。
- **`TaskCount` 仅作为任务入口别名**：`BuildPrompt` 的官方任务白名单不变；manifest 未签署 `count_box` 前，`RunTask(TaskCount)` 仍 fail-closed，避免把未验证能力误报为可用。
- **ORT 校验纯 Go 前置**：不改变 C API 调用路径、ABI 或正路径行为；销毁后调用与越界索引均返回带类型的明确错误，不触发未定义行为。

## 5. 下一阶段及未实施任务

以下任务**本轮未实施**，保持显式未完成状态：

1. **真实标注数据集与能力签署（最高优先级）**：中文 OCR、Referring、Counting、VQA/caption、mask/alpha 分割与抠图；依据真实计数/空目标数据重评 `RejectWholeImageBoxes`；计数拒识/重试策略；分割/抠图正式签署。当前 manifest `capabilities.tasks` 仍为 `detection/segmentation/ocr`。
2. **Qwen3-VL-4B 全链路**：ONNX/manifest 导出、L1–L5 校验、Go CUDA strict-EP golden、VQA/caption 验收。
3. **高分辨率与多模态边界**：1280x1280 及更大图仍因 12 GiB 显存 OOM（分块 prefill 未降低 vision encoder 峰值）；多图、视频需要 vision encoder 峰值优化或新的显式 safety envelope + manifest 声明。
4. **CUDA 量化复评**：QDQ/静态 INT8 或 CUDA MatMulNBits，在 2B/4B 上做任务指标对比与 manifest 变体签署。
5. **正式任务 API 与 manifest 签署**：本轮已补 `TaskCount→count_box` 入口别名；point/referring/counting 的正式方法、结果 schema 与 manifest `count_box` 等仍需能力签署后再开放。
6. **评测工程化剩余项**：llama.cpp 同配置参考基线；预处理与 OpenCV 字节级 parity（现有 `03_preprocess_parity.py` 仅容差量化，需系统 Python+cv2 与 bench 数据）；磁盘清理（`../_vlm_m1/contract_v1_backup/`、`../_vlm_m1/kv_scatter_backup/`、`../_vlm_m0/wheels`、debug 硬链接目录等，本轮未删除文件）。本轮仅关闭 `m1_golden` manifest prompt fixture 对齐。
7. **可选健壮性/平台扩展**：本轮已补 ORT nil/销毁/越界负向用例；跨平台运行时兼容（manifest `runtime_compat.platforms` 仅 `windows-x64`）；长上下文取消延迟进一步优化（当前仅在 prefill chunk 间检查 context）（**Phase 5 状态更新（2026-12-29）**：已通过 ORT `RunOptions.SetTerminate` 支持在途 ORT Run 取消并完成真机验证，该待办关闭；见 ADR 0006 与 Phase 5 报告）；`reportcheck` 仍无独立 `-require-envelope` 开关（默认强制封套，`-allow-legacy` 放宽）。（**Phase 6 状态更新（2026-12-29）**：已新增独立 `-require-envelope` 开关与冲突/legacy/归档测试；`ort` 公开句柄/符号 fail-closed 校验与负向用例补齐，见 ADR 0007 与 `doc/vlm_phase6_robustness_validation_report.md`。）

## 6. 约束遵守

- `vision/vlm/eval` 保持纯 Go，不导入 `vision/vlm` 或 ORT；`vision/wevisone` 生产代码未导入 `vision/qwen3vl`；`ort` 保持 `CGO_ENABLED=0`。
- 未修改 `vendor/`、第三方 `include/` C 头文件、内置字体、模型/ONNX/权重或生成的历史 golden；未捏造真机/数据集验证；未触碰 manifest。
- 新增脚本与测试通过 `encoding='utf-8'` 显式处理 Windows 文件编码；历史文档中的旧 SHA/数字保留并追加状态说明，未重写历史。
