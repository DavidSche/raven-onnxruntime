# VLM Phase 6：ORT 全句柄 fail-closed 校验与 `reportcheck` 显式封套开关报告

日期：2026-12-29  
状态：**已完成并验证**（纯 Go 负向/回归测试、真实 ORT DLL 测试、静态检查、`reportcheck` 严格/历史双模式及真机 CUDA FP16 golden 回归均 PASS；未修改模型、ONNX 图、权重或 manifest）

## 1. 范围与结论

本切片关闭 Phase 5 报告 §5 第 7 项的两个遗留健壮性缺口：

1. **`tools/vlm_m5/reportcheck` 独立封套开关**：新增 `-require-envelope`（默认 `true`）；`-allow-legacy` 保留并明确为 `-require-envelope=false` 的别名；显式同时指定 `-allow-legacy` 与 `-require-envelope=true` 时返回用法错误（exit 2）。`-require-envelope=false` 允许历史无封套报告，归档 manifest 记录生效的 `RequireEnvelope`，默认严格行为不变。
2. **`ort` 公开 API 统一 fail-closed 校验**：对全部公开句柄与原生 symbol 调用补齐纯 Go 预检，覆盖 `Engine`、`SessionOptions`、`Session`、`Value`、`MemoryInfo`、`IoBinding`、`EPDevice`、EP 查询与 `EPGraphAssignmentInfo`。校验顺序为：对象/引擎/handle 有效性 → 参数有效性（空名称/非法值/归属）→ 目标原生 symbol 非空；缺失 symbol 返回带 `unavailable in this ONNX Runtime build` 的类型化错误。`Destroy` 全部 nil-safe、幂等，且仅在释放 symbol 存在时调用原生释放（缺 symbol 仍清空 Go handle）。
3. **索引边界缺陷修复**：`Session.validateTensorIndex` 改为 `index < 0 || index >= count`，空元数据会话索引 0 现在正确返回 `out of range [0,0)`，不再被 `count > 0` 条件放行。
4. **负向测试补齐**：`ort/negative_test.go` 新增 4 组纯 Go 负向/生命周期测试，覆盖 nil/销毁/foreign/缺 symbol、错误参数优先级、`Destroy` 幂等与释放计数、空会话越界；`reportcheck/main_test.go` 新增独立开关、冲突、legacy 归档测试。

最终验证：`phase6_validation.log` 中纯 Go 全部包 `ok`、真实 ORT DLL `./ort` `ok 3.505s`、`go vet`/`go build` 通过、`golangci-lint`（0 issues）、`reportcheck` 严格 3/3 与 legacy 1/1 通过；真机 CUDA FP16 `TestRealModelGoldenGenerate` PASS 8.53s（12/12 子用例）。ADR：`doc/adr/0007-ort-fail-closed-validation.md`。验证日志：`tools/vlm_m5/out/phase6_validation.log`、`tools/vlm_m5/out/phase6_real_golden.log`。

## 2. 代码与工件变更

| 文件 | 变更 | SHA-256 |
|---|---|---|
| `ort/session.go` | `SessionOptions.valid()` 与所有 setter/getter 的 valid + 缺 symbol 守卫；`NewSessionOptions`/`NewSession` 引擎/ownership/生命周期校验；`Destroy` nil-safe 且缺释放 symbol 也清 handle；`EndProfiling`/`ReleaseCapturedGraph`/`NewTensor` 守卫；`validateTensorIndex` 修复空元数据越界 | `cf486e07ad756809e2ae4a655745357d8117b9c3da66c589dd73e535dadf0ece` |
| `ort/ep.go` | `EPDevice.MemoryInfo` 引擎失效守卫；`requireEPFuncs` 要求 `epDeviceEpName` 且 nil engine fail-closed；`Register/UnregisterExecutionProviderLibrary` nil engine；`AddConfigEntry`/`AppendExecutionProviderV2` 使用 `valid()`；`EPDeviceNamesForInputs/Outputs` 不再容忍 nil engine，`epDeviceNames` 校验 `epDeviceEpName` | `4b9a6e2f4adf9821cc1949e8132e3452f6b9dfe732c6ba21131c471d870f249d` |
| `ort/ep_assignment.go` | `EPGraphAssignmentInfo` 使用 `s.valid()`；必需 symbol 扩展为主查询 + 全部 subgraph/node getter；内层 getter 增加 `fn == nil` 兜底错误 | `88116c4147df24870bd350c972bad8fca43ae34173b9882067ad2e8a0cd4fa24` |
| `ort/iobinding.go` | `CreateMemoryInfo`/`CreateCPUMemoryInfo`/`DefaultCPUMemoryInfo` 缺 symbol 守卫；`MemoryInfo` 方法 valid + 缺 symbol、`Destroy` nil-safe；`Value.MemoryInfo` 使用 `valid()` + `getTensorMemoryInfo` 守卫；`Session.ioMemoryInfos`/`NewIoBinding` valid + symbol；`BindInput/BindOutput/BindOutputToDevice` 参数校验后缺 symbol 守卫；`Clear/Synchronize/RunWithOptions/BoundOutput*` 守卫；`IoBinding.Destroy` nil-safe + 释放 symbol 守卫 | `6a32f3331ebb65b950df6ab9f7bc9885d2bbb1e5fb213cb587dc3de68b594ef2` |
| `ort/value.go` | `NewTensor` 校验 nil engine 与 `createTensorWithDataAsOrtValue` 缺失；`Value.Destroy` 释放 symbol 守卫 | `39a649ac3752281b42e2a419ef134aee3ba72fe993f5f7f418acceb42b2a6114` |
| `ort/device_tensor.go` | `NewEmptyTensorWithMemoryInfo`/`NewTensorView`/`CopyTensors` 增加 `funcs == nil` 守卫；`DataPointer` 使用 `valid()` + `getTensorMutableData` 缺失错误 | `382cb390a5b8ae94bd254323c2bbe5c87deff8d8cc17931f7a488d4c5284d78f` |
| `ort/tensor_typed.go` | `ElementType`/`GetTensorDataFloat32` 使用 `valid()` + 缺 symbol 守卫；`finishTypedTensor`/`NewEmptyTensor` 增加 nil engine 与分配/创建 symbol 守卫 | `60a87cd8a7c5d9080316da56d5dd66979a97652a85e86a78fbb88c0fe19f57b1` |
| `ort/onnxruntime.go` | `AvailableProviders` nil engine/缺 symbol；`GetVersion` nil 安全返回 `"unknown"`；`GetExperimentalFunction` nil engine；`Destroy` nil 安全 | `9ab50a2d9b3e569c64daaa415f6cdecba02b8c5f6c577b55861f86e0d99a98f9` |
| `ort/negative_test.go` | 新增 `TestMemoryInfoValidationAndUnavailableSymbols`、`TestSessionOptionsValidationAndMissingSymbols`、`TestSessionDestroyAndUnavailableSymbols`、`TestIoBindingUnavailableAndLifecycle`；覆盖 nil/销毁/foreign/缺 symbol、空参数优先级、`Destroy` 幂等、空会话索引越界、真实回调计数 | `c312cff99d4e6fa1908d07523d9c753e5f608c6879f698c6e1dc6dc398f2227a` |
| `tools/vlm_m5/reportcheck/main.go` | 新增 `-require-envelope`（默认 true）；`-allow-legacy` 文档化为别名；显式冲突报错；`ReportValidationOptions.RequireEnvelope` 记录生效值 | `43083209524ad741eda6192948aed72ddee03509332cfd71420d5944fe74d25b` |
| `tools/vlm_m5/reportcheck/main_test.go` | 新增 `TestRequireEnvelopeFlagSwitchAndConflict`：legacy 开关、冲突 exit 2、严格默认、归档 manifest `RequireEnvelope=false`、usage 文本 | `d2d71c977db7200d5f56ce9a09d366dca9edaf799a31a7de59ff853d062a3189` |
| `doc/adr/0007-ort-fail-closed-validation.md`（新） | 固化 ORT fail-closed 校验顺序、错误前缀、nil-safe `Destroy`、版本门禁与 `reportcheck` 显式开关决策 | 见 `phase6_sha256sums.txt` |
| 历史文档状态注记 | `doc/vlm_inference_design.md`、`doc/vlm_phase2/4/5_*.md`、`doc/vlm_m6_eval_report_validation_report.md` 追加 Phase 6 注记；旧正文与历史 SHA 保留 | 见 `phase6_sha256sums.txt` |

说明：Phase 6 仅改变 Go 侧预检与 `reportcheck` CLI 选项；正常路径的原生调用序列/ABI 与 VLM 推理行为不变。未修改 `ort/api.go` 绑定表或模型产物。

## 3. 验证记录

### 3.1 纯 Go、静态检查、真实 ORT 与 reportcheck（`tools/vlm_m5/out/phase6_validation.log`，SHA-256 `1a504bd12aa693fbe1e7f48154f6c6a73bf777ec078cf304effafd2cf81f5648`）

按日志顺序：

- `gofmt -l ort vision/vlm vision/wevisone` → 空输出，`exit_code=0`。
- `CGO_ENABLED=0 go test -count=1 ./vision/vlm/... ./vision/wevisone ./vision/qwen3vl ./tools/vlm_m5/... ./tools/vlm_m6/eval_masks/... ./ort` → 所有包 `ok`，`exit_code=0`（含新增 `ort/negative_test.go` 用例与 `reportcheck` 开关测试）。
- `RAVEN_ORT_LIB_PATH=.../onnxruntime.dll CGO_ENABLED=0 go test -count=1 ./ort` → `ok 3.505s`，`exit_code=0`。
- `CGO_ENABLED=0 go vet ./...` → `exit_code=0`。
- `CGO_ENABLED=0 go build ./...` → `exit_code=0`。
- `golangci-lint run ./vision/... ./ort ./tools/vlm_m5/... ./tools/vlm_m6/eval_masks/...` → `0 issues.`，`exit_code=0`。
- `reportcheck`（默认严格）校验 `m7_capability_envelope.json`、`m7_evalrunner_bench200.json`、`m6/out/mask_eval.json` → `validated 3 report(s): passed=3 failed=0 legacy_without_envelope=0 require_envelope=true`，`exit_code=0`。
- `reportcheck -require-envelope=false -archive-dir <tmp> tools/vlm_m5/out/m5_capability.json` → `validated 1 report(s): passed=1 failed=0 legacy_without_envelope=1 require_envelope=false` 并归档，`exit_code=0`。
- `models/vlm/wevisone-vl-2b-onnx/manifest.json` SHA-256 = `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`，`graph_contract_version = 3`（未修改）。

### 3.2 真实模型回归（`tools/vlm_m5/out/phase6_real_golden.log`，SHA-256 `cf19648d34ec8e808251357b5d6744bcab835e5b34db84fed22312e114037cc2`）

环境：RTX 4070 Ti 12282 MiB，ORT 1.32.0 CUDA13，`RAVEN_VLM_POLICY=require_gpu`、`RAVEN_VLM_VARIANT=fp16`、`RAVEN_VLM_SKIP_HASH=1`、`CGO_ENABLED=0`。

`TestRealModelGoldenGenerate` → **PASS 8.53s，12/12 子用例通过**（2 个取消 case、9 个 golden 生成 case、`obj_capture_square` hidden parity）。与 Phase 4/5 一致，唯一日志差异为既有 fp16 坐标末位容差（`multi_5obj_480x480` 的 `398/399`），未改变判定标准。

## 4. 决策与边界

- **fail-closed 而非崩溃**：句柄失效、跨引擎混用、缺 symbol 全部在纯 Go 层拦截；不再依赖 C API 的未定义行为。参数校验保持在缺 symbol 检查之前，以维持既有参数错误语义（如 nil `Value`、空 key）。
- **不改变 happy path**：对有效对象且 symbol 存在的调用仅增加几个 nil/零值比较，不改变 C API 调用参数、返回值或并发模型；`Session` 仍非并发安全。
- **版本门禁显式报错**：高版本 API 缺失时返回含最低 ORT 版本提示的错误；不静默降级、不伪造成功。`Destroy` 缺释放 symbol 时仅清空 Go 侧 handle，避免 use-after-destroy。
- **空元数据索引 fail-closed**：零元素/空元数据 session 的任何输出索引（包括 0）都视为越界。
- **`reportcheck` 兼容性**：默认仍要求 `vlm-eval-report-v1` 封套；历史模式必须显式 opt-in；冲突选项不静默取其一。
- **验证边界**：仅在 Windows x64 + ORT 1.32.0 CUDA13 环境验证；未声称其他平台/旧版本已验证；未修改模型目录、ONNX 图、权重、manifest 或历史 golden。

## 5. 下一阶段及未实施任务

以下任务**仍未实施**（接续 Phase 5 §5，并移除已关闭的 `reportcheck` 开关与 `ort` MemoryInfo/句柄负向用例项）：

1. **真实标注数据集与能力签署（最高优先级，环境受限）**：中文 OCR、Referring、Counting、VQA/caption、mask/alpha 分割与抠图；依据真实计数/空目标数据重评 `RejectWholeImageBoxes`；计数拒识/重试策略；分割/抠图正式签署。当前 manifest `vlm.capabilities.tasks` 仍为 `detection/segmentation/ocr`。
2. **Qwen3-VL-4B 全链路（阻塞：本环境无 4B ONNX 导出）**：ONNX/manifest 导出、L1–L5 校验、Go CUDA strict-EP golden、VQA/caption 验收。
3. **高分辨率与多模态边界**：1280x1280 及更大图仍因 12 GiB 显存 OOM（chunked prefill 不降低 vision encoder 峰值）；多图、视频需要 vision encoder 峰值优化或新的显式 safety envelope + manifest 声明。
4. **CUDA 量化复评**：QDQ/静态 INT8 或 CUDA MatMulNBits，在 2B/4B 上做任务指标对比与 manifest 变体签署。
5. **正式任务 API 与 manifest 签署**：`TaskCount→count_box` 入口别名已有且 `BuildPrompt` 保持官方白名单；point/referring/counting 的正式方法、结果 schema 与 manifest `count_box` 等仍需能力签署后再开放。
6. **评测工程化剩余项**：llama.cpp 同配置参考基线；预处理与 OpenCV 字节级 parity（`03_preprocess_parity.py` 需系统 Python+cv2 与 bench 数据）；磁盘清理（`../_vlm_m1/contract_v1_backup/`、`../_vlm_m1/kv_scatter_backup/`、`../_vlm_m0/wheels`、debug 目录等，本轮未删除文件）。
7. **可选健壮性/平台扩展**：跨平台运行时兼容（manifest `runtime_compat.platforms` 仅 `windows-x64`）；`SessionOptions.ANEConversionHint` 在非 Apple 平台的覆盖/验证；真实多版本 ORT DLL 矩阵回归。`reportcheck -require-envelope` 与 `ort` MemoryInfo/句柄负向用例已在 Phase 6 关闭。

## 6. 约束遵守

- `vision/vlm/eval` 保持纯 Go，不导入 `vision/vlm` 或 ORT；`vision/wevisone` 生产代码未导入 `vision/qwen3vl`；`ort` 保持零 CGO（`CGO_ENABLED=0`）。
- 未修改 `vendor/`、第三方 `include/` C 头文件、内置字体、模型/ONNX/权重、历史 `m1_golden.json` 或 manifest。
- 历史文档保留原文并追加 Phase 6 状态注记；本轮新增报告/ADR 为 UTF-8；校验清单 `tools/vlm_m5/out/phase6_sha256sums.txt` 使用 LF 换行以便 `sha256sum -c` 通过。
- 本轮验证仅覆盖已运行命令与真实 CUDA FP16 golden 回归；未捏造数据集、4B 或多平台验证。

## 7. Phase 7 状态注记（2026-12-29）

Phase 7 已关闭本报告 §5 中隐含的“manifest 能力声明执行”缺口：加载期强制 `capabilities` 一致性（`mask_decoder ⇒ object_hidden_pre_norm`、`object_hidden_pre_norm ⇒ obj_token_id>=0`、`tasks` 非空/去重、`task_evidence` 仅引用已声明任务），请求期 `CollectObjectHidden`/`CollectMaskFeatures` 与 `DecodeMasks` 均按声明 fail-closed（新增 `ErrObjectHiddenUnavailable`），提示词含视频 token 时按 `capabilities.video` 拒绝；真实 golden、mask decoder golden 与全部静态/纯 Go 检查通过。历史正文与 Phase 6 记录保留；详见 `doc/adr/0008-capability-consistency-modality-fail-closed.md` 与 `doc/vlm_phase7_capability_validation_report.md`。
