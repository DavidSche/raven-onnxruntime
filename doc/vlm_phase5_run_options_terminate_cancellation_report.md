# VLM Phase 5：ORT `RunOptions` terminate 与运行中取消报告

日期：2026-12-29  
状态：**已完成并验证**（纯 Go 单测 + real ORT 测试 + 真机 CUDA FP16 真实模型取消/回归/长上下文均 PASS；未修改模型、ONNX 图、权重或 manifest）

## 1. 范围与结论

本切片关闭了 Phase 4 报告遗留的“长上下文取消延迟优化（仅能在 prefill chunk 间检查 context）”缺口：

1. **ORT 层补齐 terminate 绑定**：`RunOptionsSetTerminate`(#46) / `RunOptionsUnsetTerminate`(#47) 按 `ApiVersion25+` 版本门禁绑定；`RunOptions.valid/SetTerminate/UnsetTerminate/Destroy` 在 Go 侧 fail-closed；`NewRunOptions` 在不支持 symbol 的构建上明确报错，不调用 C API。
2. **VLM 层将 context 中断传入 ORT `Run`**：新增 `runWithOptionsContext`，对可取消或 profiling 的运行为单次 `Run` 创建独立 `RunOptions` + watcher 协程，`ctx.Done()` 时调用 `SetTerminate` 打断在途 `Run`；运行结束先 join watcher 再销毁 options。`ctx.Done() == nil` 且未 profiling 时严格保持原始 plain `Run`/`binding.Run` 零开销路径。
3. **取消语义与恢复**：vision / prefill chunk / decode / mask 路径全部透传 context；取消返回 `FinishCancelled` 且不伪造 token/hidden，mask decode 返回带 context 原因的类型化错误；取消后同一 Engine 可继续生成。
4. **确定性真机取消验证**：新增 package 内 test-only `prefillChunkRunObserver`，在首个 prefill chunk decoder `Run` 开始后 50ms 取消，断言 `PrefillChunks == 0`（旧步骤边界实现会完成该 chunk 得到 1）且 `cancel_to_return=102.0ms`；1216x1216 vision 运行中取消总返回 `350.7ms`（完整 vision 约 10s）。

最终验证：纯 Go 及真实 ORT 包测试全通过；`go vet`、`go build`、`golangci-lint`（0 issues）通过；`reportcheck` 3/3 通过；真机 CUDA FP16 golden 12 子用例 PASS，取消测试 PASS，chunked prefill parity/长上下文测试 PASS。验证日志：`tools/vlm_m5/out/phase5_validation.log`、`tools/vlm_m5/out/phase5_real_golden.log`。ADR：`doc/adr/0006-in-flight-ort-run-termination.md`。

## 2. 代码与工件变更

| 文件 | 变更 | SHA-256 |
|---|---|---|
| `ort/api.go` | `apiFuncs` 增加 `runOptionsSetTerminate`(#46) 与 `runOptionsUnsetTerminate`(#47) 字段 | `7e72a62b194bf1d13cf0d678438dbb233bdbb322c9029ef2019c36fcb68dd55e` |
| `ort/onnxruntime.go` | 在 `e.version >= ApiVersion25` 分支注册两个 terminate symbol（与 `createRunOptions`/`releaseRunOptions`/`runOptionsEnableProfiling` 同块） | `374d8591dbac6be71659bc3367c8ea000cfbc73bf0de2694b7fad6588f4d02c2` |
| `ort/session.go` | `NewRunOptions` 缺 symbol 时 fail-closed；`RunOptions.valid()` 纯 Go 校验；新增 `SetTerminate`/`UnsetTerminate`；`EnableProfiling`/`Destroy` 增加 nil/symbol 守卫（`Destroy` 保持幂等） | `7fee20332de2c2c466116e69daf12e87fe8b4640069f970c66ef6dfb0f237869` |
| `ort/ort_typed_test.go` | 新增 `TestRunOptionsTerminateUnset`：先 `SetTerminate` 使真实 `RunWithOptions` 失败，再 `UnsetTerminate` 后运行成功得到 `[1.5 -0.25]` | `a1fb1df267782390c01ffa3d5254ff6b0bce9c7f93cc3a3c6ddfba4fbc4be361` |
| `ort/negative_test.go` | 新增 `TestRunOptionsTerminateValidation`：nil/零句柄/unavailable symbol/`NewRunOptions` 缺失符号/`Destroy` 幂等与释放计数 | `3bd528646516df79d2616bec54c98e05bd7f962228b79e8dcdc94d5559449c77` |
| `ort/iobinding_test.go` | 新增 `TestIoBindingRunWithOptionsTerminate`：绑定路径 `SetTerminate` 失败、`UnsetTerminate` 恢复并得到 `[1.5 -0.25]` | `ee2ad54f4f9d139f5c27a834572954bfbf488b136a9743373068490f15af67ec` |
| `vision/vlm/engine.go` | 新增 `runWithOptionsContext`（plain 零开销路径 + watcher/terminate/join/销毁顺序）；ctx 透传 `runSession`/`runVision`/`runEmbed`/`runDecoderStep`/`runDecoderBinding`；`Generate` 按 `ctx.Err()!=nil` 返回 `FinishCancelled` 且不伪造 token；新增 test-only `prefillChunkRunObserver` | `345e2447307cb085551d5cd6eb6d696399e1b7b8e76eab280f3d927ffd9e3a0c` |
| `vision/vlm/mask.go` | mask decode 改为 `runSession(ctx, "mask_decoder", ...)`；取消返回 `vlm: mask decode cancelled: %w` | `c9bdb350046b838443e7a91f828a5daef5aa1697ce7984e95c650112014a3f38` |
| `vision/vlm/sessions.go` | probe 调用传入 `context.Background()` 以适配新 ctx 参数 | `f726ca74c039702d2ee88095cff3c4fb1baa446e7d2a9c03750fe2d1fc2dbec3` |
| `vision/vlm/toy_binding_test.go` | 绑定单测调用传入 `context.Background()` | `b1df27fdd46a26af3744f25c263ad058ef28391b46a4642f7b77aac6f33e0a55` |
| `vision/vlm/toy_kv_test.go` | KV 单测调用传入 `context.Background()` | `eb698b76634beff93b5f0a8531ff1cda827d475c3d66714bfca81a63671bde13` |
| `vision/vlm/cancel_test.go`（新） | 纯 Go 单测：预取消 context 直接返回 `context.Canceled` 且不触发回调；`nil` context 使用 plain 路径并正确传播错误（用 `nilContextForTest` 规避 staticcheck SA1012） | `ad3116e274f0c6cf836628ba6d0c21ab7fdda2d1f48e48e75d521cbda863e686` |
| `vision/vlm/cancel_real_test.go`（新） | 真机 gated（`RAVEN_VLM_CANCEL_TEST=1`）：6144 prompt 基线（6 chunks）；首 chunk decoder 运行中 50ms 确定性取消 → chunks=0/cancel_to_return；1216x1216 vision 运行中取消 → 350.7ms；取消后同一 Engine 正常生成 | `baf8a7ede98c7c60bb2b203e3bcf164f7eb42e6f080dc3dba9e06f8ead0e4750` |

说明：`RunOptionsTerminate`/`UnsetTerminate` 底层 API 与 `RunOptions` 结构体为 Phase 4 既有；本轮新增历史文档状态注记（`doc/vlm_inference_design.md`、Phase 2/3/4 报告与 M4 报告），旧正文与历史 SHA 未改写。

## 3. 验证记录

### 3.1 纯 Go 与静态检查（`tools/vlm_m5/out/phase5_validation.log`，SHA-256 `31eb647da12f366a37c3ec2459bdd28d07fcf8baf19b59e958d420a06eb29398`）

按日志顺序：

- `gofmt -l ort vision/vlm vision/wevisone` → 空输出，`exit_code=0`。
- `CGO_ENABLED=0 go test -count=1 ./vision/vlm/... ./vision/wevisone ./vision/qwen3vl ./tools/vlm_m5/... ./tools/vlm_m6/eval_masks/... ./ort` → 所有包 `ok`，`exit_code=0`（含新增 `cancel_test.go`、`ort/negative_test.go`、`ort/iobinding_test.go`、`ort/ort_typed_test.go`）。
- `RAVEN_ORT_LIB_PATH=E:/study-place/Davidche/2026/raven/lib/onnxruntime-win-x64-gpu_cuda13-1.32.0/lib/onnxruntime.dll CGO_ENABLED=0 go test -count=1 ./ort` → `ok 3.265s`，`exit_code=0`（真实 DLL 下 terminate/Unset/绑定终止用例通过）。
- `CGO_ENABLED=0 go vet ./...` → `exit_code=0`。
- `CGO_ENABLED=0 go build ./...` → `exit_code=0`。
- `golangci-lint run ./vision/... ./ort ./tools/vlm_m5/... ./tools/vlm_m6/eval_masks/...` → `0 issues.`，`exit_code=0`。
- `CGO_ENABLED=0 go run ./tools/vlm_m5/reportcheck tools/vlm_m5/out/m7_capability_envelope.json tools/vlm_m5/out/m7_evalrunner_bench200.json tools/vlm_m6/out/mask_eval.json` → `validated 3 report(s): passed=3 failed=0 legacy_without_envelope=0 require_envelope=true`，`exit_code=0`。

### 3.2 真实模型回归与取消（`tools/vlm_m5/out/phase5_real_golden.log`，SHA-256 `98321679e3d542bb5d4d1d17c9a3a071d4b7ed70fc8e1fe731cf72b9b40f3757`）

环境：RTX 4070 Ti 12282 MiB，ORT 1.32.0 CUDA13，`RAVEN_VLM_POLICY=require_gpu`、`RAVEN_VLM_VARIANT=fp16`、`RAVEN_VLM_SKIP_HASH=1`、`CGO_ENABLED=0`。

1. **`TestRealModelGoldenGenerate` → PASS 7.09s，12/12 子用例通过**：2 个取消 case、9 个 golden 生成 case、`obj_capture_square` hidden parity。唯一日志差异为既有 fp16 坐标末位容差（`multi_5obj_480x480` 的 `398/399`），保持 Phase 4 既有判定。
2. **`TestRealModelInFlightCancellation`（`RAVEN_VLM_CANCEL_TEST=1`）→ PASS 6.13s**：
   - 基线：`prompt=6144 chunks=6 prefill=1954.0ms wall=1971.1ms`；
   - 首个 prefill chunk decoder 运行中 50ms 取消：`FinishCancelled`，`chunks=0/6`，`prefill=296.9ms`，`latency=399.7ms`，`cancel_to_return=102.0ms`，ORT 日志 `Exiting due to terminate flag being set to true.`（证明在途 Run 被 terminate，而非等待 chunk 结束）；
   - 1216x1216 vision 运行中 300ms 取消：`FinishCancelled`，`prompt=1479 image=1444`，`latency=350.7ms`（完整 vision 约 10s），ORT 日志同样记录 terminate；
   - 取消后复用：`post-cancel ok tokens=[67212 152671 151645] finish=stop`。
3. **`TestRealModelChunkedPrefillParityAndLongContext`（`RAVEN_VLM_LONG_CONTEXT=1 RAVEN_VLM_PREFILL_CHUNK=1024`）→ PASS 24.06s**：
   - 文本 parity：2500 tokens 单跑 vs 分块同结果 `[94 151645]`（`chunks=1/3`）；
   - 图像 parity：同结果 `[152670 541]`（`chunks=1/10`）；
   - 6144 prompt：`chunks=6 prefill=2017.5ms wall=2057.0ms peak_gpu=9606MiB(base=8034)`；
   - 8190 prompt：`chunks=8 prefill=3380.2ms wall=3423.8ms peak_gpu=9835MiB(base=8038)`；
   - 8190 含图：`chunks=8 tokens=[262 576] peak_gpu=9839MiB(base=8043)`；
   - 1216x1216：`prompt=1479 image=1444 chunks=2 tokens=[152670 541] wall=9970.7ms peak_gpu=11942MiB(base=8047)`。
4. `models/vlm/wevisone-vl-2b-onnx/manifest.json` SHA-256 保持 `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`，`graph_contract_version=3`，未修改模型目录、ONNX 图或权重。

## 4. 决策与边界

- **版本门禁 + fail-closed**：terminate symbol 与 `CreateRunOptions` 同属 `ApiVersion25+` 块；`funcs` 缺失时 Go 侧直接返回 `unavailable` 错误，不触发空函数指针调用。
- **零开销不变量**：`!profiling && ctx.Done() == nil` 走原 plain `Run`/`binding.Run`，不创建 `RunOptions`/watcher；只有可取消 context 或 profiling 才承担额外分配/协程开销。所有取消与 profiling 路径共用同一生命周期顺序：`Run` 返回 → `close(stop)` → `<-watchDone` → `RunOptions.Destroy()`。
- **取消判定不依赖错误文本**：`Generate`/`DecodeMasks` 以 `ctx.Err() != nil` 识别取消；`SetTerminate` 自身失败会被包装进错误，但取消仍返回 `FinishCancelled`，不伪造 token/hidden。
- **每次运行独立 `RunOptions`**：避免 terminate 状态跨请求泄漏；真机复测确认取消后 Engine 可直接复用。`UnsetTerminate` 仅作为显式恢复 API，不承诺与并发 `Run` 同时调用。
- **测试确定性**：真实模型取消测试通过 test-only `prefillChunkRunObserver` 精准在首个 decoder `Run` 开始后 50ms 取消，避免依赖固定计时器与 chunk 调度竞态；测试始终 join watcher，避免 goroutine 泄漏与竞态。
- **未改变的能力边界**：取消不支持“回滚已完成的 KV/预填充”，仅保证及时中断并让后续请求重新初始化 KV；1216x1216 峰值显存 11942 MiB（余量约 340 MiB）仍属紧张边界，1280x1280 仍 OOM，不在本切片宣称支持。

## 5. 下一阶段及未实施任务

以下任务**本轮未实施**，保持显式未完成状态（接续 Phase 4 §5，并移除已关闭的取消延迟项）：

1. **真实标注数据集与能力签署（最高优先级）**：中文 OCR、Referring、Counting、VQA/caption、mask/alpha 分割与抠图；依据真实计数/空目标数据重评 `RejectWholeImageBoxes`；计数拒识/重试策略；分割/抠图正式签署。当前 manifest `capabilities.tasks` 仍为 `detection/segmentation/ocr`。
2. **Qwen3-VL-4B 全链路**：ONNX/manifest 导出、L1–L5 校验、Go CUDA strict-EP golden、VQA/caption 验收。
3. **高分辨率与多模态边界**：1280x1280 及更大图仍因 12 GiB 显存 OOM（chunked prefill 不降低 vision encoder 峰值）；多图、视频需要 vision encoder 峰值优化或新的显式 safety envelope + manifest 声明。
4. **CUDA 量化复评**：QDQ/静态 INT8 或 CUDA MatMulNBits，在 2B/4B 上做任务指标对比与 manifest 变体签署。
5. **正式任务 API 与 manifest 签署**：`TaskCount→count_box` 入口别名已有；point/referring/counting 的正式方法、结果 schema 与 manifest `count_box` 等仍需能力签署后再开放。
6. **评测工程化剩余项**：llama.cpp 同配置参考基线；预处理与 OpenCV 字节级 parity（`03_preprocess_parity.py` 需系统 Python+cv2 与 bench 数据）；磁盘清理（`../_vlm_m1/contract_v1_backup/`、`../_vlm_m1/kv_scatter_backup/`、`../_vlm_m0/wheels`、debug 硬链接目录等，本轮未删除文件）。
7. **可选健壮性/平台扩展**：跨平台运行时兼容（manifest `runtime_compat.platforms` 仅 `windows-x64`）；`reportcheck` 仍无独立 `-require-envelope` 开关（默认强制封套，`-allow-legacy` 放宽）；`ort` MemoryInfo 相关负向用例补充。（**Phase 6 状态更新（2026-12-29）**：`reportcheck` 已提供独立 `-require-envelope` 开关；`ort` 的 MemoryInfo/IoBinding/EPDevice/SessionOptions/Session/张量以及缺 symbol 负向用例均已补齐并验证，见 ADR 0007 与 `doc/vlm_phase6_robustness_validation_report.md`。）

## 6. 约束遵守

- `vision/vlm/eval` 保持纯 Go，不导入 `vision/vlm` 或 ORT；`vision/wevisone` 生产代码未导入 `vision/qwen3vl`；`ort` 保持零 CGO（`CGO_ENABLED=0`）。
- 未修改 `vendor/`、第三方 `include/` C 头文件、内置字体、模型/ONNX/权重、历史 `m1_golden.json` 或 manifest；未捏造真机/数据集验证。
- 历史文档保留原文并追加 Phase 5 状态注记；本轮新增/更新文件均为 UTF-8，校验清单 `phase5_sha256sums.txt` 使用 LF 换行以便 `sha256sum -c` 通过。
