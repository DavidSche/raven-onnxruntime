# M6 / Phase 2 迭代报告（第一切片：M5 遗留收尾、IoBinding 与 KV 设备驻留）

> **后续更新（2026-12-24）**：本报告 §7 第 1 项（KV `capacity/logical_len` 分离）已在第三切片落地（`graph_contract_version=2`、manifest SHA `d48c7a79...`）；完整实现、验证与 v2 性能数据见 `doc/vlm_phase2_kv_capacity_report.md`。本报告保留第一切片历史记录。

- 日期：2026-12-23
- 状态：**Phase 2 第一阶段迭代完成，非 M6 全部完成**；本报告只声明已落地并验证的项，未完成的 Phase 2 项列在 §6/§7。
- 设计依据：`doc/vlm_inference_design.md` §5/§6.3/§7，`doc/vlm_m5_report.md` §7.1（M5 遗留）与 §7.2（M6/Phase 2）。
- 机器工具链：`go1.26.2 windows/amd64`，`CGO_ENABLED=0`，RTX 4070 Ti 12,282 MiB（driver 621.47，CUDA 13.5.1 / cuDNN 9.29.0.40），ONNX Runtime 1.32.0（`RAVEN_ORT_LIB_PATH` 指向 CUDA 13 GPU 包）。
- 模型与 variant：`models/vlm/wevisone-vl-2b-onnx/`（manifest SHA-256 `41f1c64a1cb17ea644b097ad09a72ca67c647c00816046a5b827a4c589fb5f35`）；性能与 gated 运行统一使用 **FP16 + CUDA strict EP**。
- 拓扑约束：`vision/wevisone` 不导入 `vision/qwen3vl`；`ort` 保持 `ebitengine/purego` 零 CGO；不修改 `vendor/`、`include/` 第三方 C 头、生成文件与内置字体。

## 1. 结论

本迭代按最佳实践完成可独立验证的第一切片，**没有把未验证项标成通过**：

1. **质量门禁与 M5 遗留收尾**
   - `.golangci.yml` 迁移为 golangci-lint **v2** 格式（保留 v1 语义：`staticcheck` 以 `-ST*` 排除 stylecheck，`examples/` 路径排除，保持 `revive`/`prealloc`/`misspell`）；CI 升级到 `golangci-lint-action@v7` + `v2.5.0`，并新增跨平台 VLM 纯 Go 测试步骤。
   - `go build ./...`、`go vet ./...`、`gofmt -l` 通过；`golangci-lint run ./...` → **0 issues**（全仓，不需要 `--no-config`）。
   - 补齐 gated 覆盖（CPU-only FP16 端到端、fp32/fp16 变体切换、错误契约、取消恢复）、解析/评测异常输入边界；完成整图退化框审计与 opt-in 决策数据。
2. **`ort` 增加 IoBinding / MemoryInfo 绑定**
   - 新增 `ort/iobinding.go`：`MemoryInfo`（借用/自有生命周期）、`Engine.CreateMemoryInfo/CreateCPUMemoryInfo/DefaultCPUMemoryInfo`、`Value.MemoryInfo()`、`Session.InputMemoryInfos()/OutputMemoryInfos()`（1.23+ API guard）、`IoBinding`（BindInput/BindOutput/BindOutputToDevice、Clear/Sync、Run/RunWithOptions、BoundOutputNames/Values、Destroy）。
   - 新增 `ort/iobinding_test.go` 覆盖 CPU round-trip、预分配输出、绑定复用、错误分支与 MemoryInfo 字段/幂等销毁。
3. **decoder 步切换 IoBinding，KV 输出驻留 provider**
   - `vision/vlm/sessions.go` 在创建三个 session 后初始化 `decoderBinding` 与 `decoderOutputMemory`，并在 `destroy()` 中先销毁 binding。
   - `vision/vlm/engine.go` 的 `runDecoderBinding` 将 `logits`/`hidden_last_pre_norm` 绑定到 host 可读的 `DefaultCPUMemoryInfo`，将其余 `present_key_values.*` 绑定到 `Session.OutputMemoryInfos()` 返回的 provider 分配信息（留在 CUDA 设备），避免每步 KV D2H/H2D 往返；保留旧 `runSession` 回退路径与 `profilePrefix` 支持。
4. **性能与稳定性实测（FP16/CUDA strict EP，单机低干扰，skip_hash=1）**
   - 同一 `square_1to1_1obj`（64 tokens）decode：**25.96 → 47.85 tok/s**（decode 2426.55 → 1316.50 ms，prefill 68.59 → 64.75 ms，约 +84% 吞吐）。
   - KV 步延迟（单 step，prefill target 后）：512 `93.05 → 19.86 ms`、1024 `115.09 → 34.03 ms`、2048 `187.03 → 20.98 ms`、4096 `388.14 → 21.89 ms`；5120 首次实测通过（prefill 1386.48 ms，step 25.60 ms，GPU peak 11,533 / 12,282 MiB）。
   - 100-cycle：`tokens_consistent=true`，GPU used 5139→5139 MiB（slope -0.0027 MiB/cycle）；host ws/private 增量约 +8.5/+8.6 MB（M5 clean 为 +53.7/+55.6 MB）；handles 531→613，60–80 cycle 后基本平台化，作为 >100-cycle 长跑观察项记录（未宣称已证明无 handle 泄漏）。
5. **仍未完成（不能算 M6 通过）**：KV `capacity/logical_len` 分离（需重新导出图或改图）、视觉分割/mask decoder、4B ONNX 权重、真实能力数据集、CUDA 量化复评、6144+/方形 1280/多图/视频包络、上层任务签名、完整评测工程化（见 §7）。

## 2. 实施内容

### 2.1 `ort`：IoBinding 与 MemoryInfo

| 文件 | 变更 |
|---|---|
| `ort/iobinding.go`（新） | `MemoryInfoDeviceType`（CPU=0/GPU=1/FPGA=2/NPU=3）；`MemoryInfo` 包装借用与自有两种句柄（`owned` + `sync.Once` 幂等 `Destroy`）；`Engine.CreateMemoryInfo(name, allocType, id, memType)`、`CreateCPUMemoryInfo`、`DefaultCPUMemoryInfo`；`MemoryInfo.Name/ID/MemType/AllocatorType/DeviceType`；`Value.MemoryInfo()`（`GetTensorMemoryInfo` 借用）；`Session.InputMemoryInfos/OutputMemoryInfos`；`IoBinding` 全套方法（`NewIoBinding`、`BindInput`、`BindOutput`、`BindOutputToDevice`、`ClearBoundInputs/Outputs`、`SynchronizeBoundInputs/Outputs`、`Run`、`RunWithOptions`、`BoundOutputNames`、`BoundOutputValues`、`Destroy`）。 |
| `ort/api.go` / `ort/onnxruntime.go` | 新增 handle 类型与函数指针（memory info 组、`getTensorMemoryInfo`、io binding 组）；`SessionGetMemoryInfoForInputs/Outputs` 仅在 `ApiVersion23+` 注册并给出明确版本错误；`BoundOutputNames` 用 `unsafe.Add` 解析长度前缀，避免 `go vet` 的 unsafe.Pointer 转换告警；未修改或重命名既有公开标识符。 |
| `ort/iobinding_test.go`（新） | `TestIoBindingCPURoundTrip`：`tiny_add.onnx`，BindInput×2 + BindOutputToDevice + Sync + Run + `BoundOutputNames=["C"]` + `BoundOutputValues=[1.5,-0.25]`，Clear 后复用绑定得到 `[2.5,4]`；`TestIoBindingPreallocatedOutputAndValidation`：预分配 `BindOutput` 得 `[3,5.5]`，覆盖 nil/foreign Value、nil MemoryInfo、foreign RunOptions、Destroy 后调用报错、`CreateMemoryInfo` 字段与幂等 Destroy、销毁后 `Name` 报错、`CreateCPUMemoryInfo`、`Value.MemoryInfo()`。 |

**所有权语义（实现契约）**：`Session.Input/OutputMemoryInfos` 与 `Engine.DefaultCPUMemoryInfo` 返回**借用**包装（`Destroy` no-op，生命周期随 Session/Engine）；`CreateMemoryInfo/CreateCPUMemoryInfo` 为**自有**包装（必须 `Destroy`，幂等）；`BoundOutputValues` 返回的 `[]*Value` 由调用方持有并逐个 `Destroy`，内部数组由默认 allocator 分配并释放；`BoundOutputNames` 返回的字符串缓冲区和 lengths 数组也由默认 allocator 释放。

### 2.2 `vision/vlm`：decoder 绑定路径

| 文件 | 变更 |
|---|---|
| `vision/vlm/sessions.go` | `runtimeSessions` 增 `decoderBinding *ort.IoBinding`、`decoderOutputMemory map[string]*ort.MemoryInfo`；`initDecoderBinding()` 创建 binding 并缓存 `OutputMemoryInfos()`（校验数量与 nil）；在 CPU 三 session 路径与 strict CUDA 路径均在 `validateSessionContract` 之后初始化（CUDA 路径在建 session 后、`verifyStrictCUDA` 前）；失败路径调用 `rs.destroy()` 清理。`destroy()` 先销毁 binding 并清空 map。 |
| `vision/vlm/engine.go` | 新增 `runDecoderBinding(binding, inputs)`：每次 `ClearBoundInputs/Outputs` → 按 `sess.InputNames` 绑定输入 → `logits`/`hidden_last_pre_norm` 绑 `DefaultCPUMemoryInfo()`，其余输出（KV）绑 `decoderOutputMemory[name]` → `SynchronizeBoundInputs` → `Run()`；`profilePrefix` 时用 `NewRunOptions` + `EnableProfiling(prefix+"_decoder")` + `RunWithOptions`；`SynchronizeBoundOutputs` → `BoundOutputValues()` → 按 session 输出顺序映射；defer Clear。`runDecoderStep` 在 `e.sessions.decoderBinding != nil` 时走绑定路径，否则回退 `runSession`。 |
| `vision/vlm/toy_binding_test.go`（新） | `TestToyDecoderBindingMatchesStandardRun`：CPU toy embed/decoder（hidden 8、28 层、KV 1 head、vocab 32）对比标准 `runDecoderStep` 与绑定路径：logits/hidden 容差 1e-5，28×`{key,value}` 逐元素一致；覆盖 `profilePrefix` 分支。无 `RAVEN_ORT_LIB_PATH` 时 Skip。 |
| `vision/vlm/engine_real_test.go` | 补充 gated 覆盖（与上一迭代一起归档）：`TestRealModelExecutionPolicies`（`require_gpu` 缺失 CUDA 失败不静默回退、`cpu_only` 不加载 CUDA provider、CPU-only FP16 真实生成）、`TestRealModelVariantSwitchFP32FP16`、`TestRealModelErrorContract`（nil ctx、context limit 类型/字段/错误文本、非法 temperature 后恢复）；`TestRealModelGoldenGenerate` 含取消前/中与取消后恢复断言。 |

**关键行为**：IoBinding 是**可选优化**而非替换；若未拿到 binding 或旧运行时/测试场景走原 `runSession`，数值与生命周期不变。KV 输出不经过 host 拷贝，输入 KV 的 `ort.Value` 由 `BoundOutputValues` 返回后由 `destroyValueMap` 释放；binding 清空避免保留旧引用。

### 2.3 解析/评测边界与整图框审计

- `vision/wevisone/task_test.go`：新增 `TestParseTaskItemsBoundaryCases`、`TestResponseSyntaxOKBoundaries`，覆盖缺失/越界/反向框、点项、非法 token、大小写与 `none` 边界。
- `vision/vlm/eval/eval_test.go`：新增 `TestParseResponseEdgeCases`、`TestParseYOLOLabelsEdges`、`TestLoadBenchManifestEdges`、`TestAggregateDetectionEmptyAndParseIssues`，覆盖空响应/异常输入/空记录与 issue 统计。
- `tools/vlm_m5/04_whole_image_box_audit.py` → `m5_whole_image_audit.json`：对归档的 1280/960 native 检测结果做整图框审计；**archived 1280 与 960 的 `bench200`/`val602` 整图预测均为 0**（`images_with_whole_image_box=0`、`whole_image_predictions=0`），过滤前后指标完全一致；decision 明确 `default_reject_whole_image_boxes=false`，仅保留 `TaskRequest.RejectWholeImageBoxes` opt-in；空白图/`count_0` 的收益由 `blankregress`（6/6 filtered empty）与 ADR §3.7 佐证。

### 2.4 Lint 配置与 CI

- `.golangci.yml`：迁移 `version: "2"`；保留 v1 语义的 `staticcheck` 配置（`all` + `-SA1019` + `-ST*`）；开启 `gofmt/goimports` formatter（local prefix 为模块路径）；排除 `examples/`（依赖外部模型/视频的演示程序）并保持库与工具包的阻塞基线。
- `.github/workflows/ci.yml`：golangci-lint-action v7 + 固定 v2.5.0；unit-test job 新增跨平台纯 Go VLM 测试步骤（`CGO_ENABLED=0`，显式置空模型/benchmark/policy 环境变量，使 gated 用例 Skip）；保留原有 examples/通用纯 Go 测试与 `go test -run '^$' ./...` 编译检查。
- 相关 lint 清理：`vision/vlm/eval/summary.go` 预分配 records、`vision/anomaly/config.go` switch 形式、`vision/vlm/engine_real_test.go` 显式 `var nilCtx context.Context`，不改变公共行为。

## 3. 关键决策（ADR）

### 3.1 IoBinding 为可选优化，保持回退路径
- 新 API 只在能创建 decoder binding 时启用；toy/CPU 单测及旧 API 场景回退 `runSession`，不改变 `Engine` 的公开生命周期与错误契约。
- `RunWithOptions` 校验 `RunOptions` 属于同一 `Engine`，跨引擎返回明确错误；Destroy 后调用返回错误（与现有 ort 对象契约一致）。

### 3.2 MemoryInfo 借用/自有分离与输出分流
- `Session.Input/OutputMemoryInfos`、`Engine.DefaultCPUMemoryInfo` 为借用，禁止调用方销毁底层指针；自有 `CreateMemoryInfo/CreateCPUMemoryInfo` 由 `sync.Once` 幂等销毁。销毁顺序为 binding → 自有 MemoryInfo/其他 session 对象（当前代码把 binding 先于 session 销毁）。
- 输出按语义分流：`logits`/`hidden_last_pre_norm` 需要 Go 侧 host 读取，绑定 `DefaultCPUMemoryInfo`；KV 只在下一步作为输入喂回 decoder，绑定 provider 分配的 `OutputMemoryInfos` 将其留在设备侧。该选择把 Phase 1 每步 KV 全量 D2H+H2D 往返降为 0 次 host 往返。

### 3.3 为什么本轮**没有**实现 KV `capacity/logical_len` 分离
当前导出的 `decoder.onnx` 以完整 `past_key_values.*` 为输入，并输出每一步拼接后的完整 `present_key_values.*`（shape 随 `past_seq` 增长）。运行时只用现有 API 无法把一个形状固定的预分配输出 tensor 绑定给一个输出形状会增长的图；要真正实现 capacity/logical_len 分离与预分配 KV 复用，需要重新导出 decoder（改变 KV 输入/输出签名或增加容量缓冲区与相应注意力/concat 逻辑）并提供配套 manifest/图校验。因此本轮把 **IoBinding + KV 设备驻留**作为可独立验收的优化完成，**不把 capacity 分离标记为完成**。

### 3.4 Lint v2 迁移保持语义，CI 增加纯 Go VLM 门禁
- v2 将 stylecheck 的 `ST*` 并入 `staticcheck`，直接用 `all` 会新增大量与 v1 不一致的风格告警；配置用 `-ST*` 显式保持 v1 结果，同时对 `examples/` 路径排除，避免为演示程序阻断库质量门禁。
- gated GPU 测试必须串行包执行（`go test -p 1`），否则多个包同时加载 CUDA 模型会产生显存竞争与超时；纯 Go 测试步骤仍可并行。

### 3.5 整图框默认策略不改变
- 数据化审计显示真实检测集（1280/960 归档）整图框为 0，默认过滤对指标无收益但可能误伤合法大目标；保持默认 `false`，仅在空白/空目标等已知退化场景由调用方 opt-in。

## 4. 验证记录

### 4.1 静态检查与纯 Go 测试

- `CGO_ENABLED=0 go build ./...`、`CGO_ENABLED=0 go vet ./...` 通过；`gofmt -l ort vision/vlm vision/wevisone vision/qwen3vl tools/vlm_m5` 无输出。
- `golangci-lint run ./...` → **0 issues**（全仓，不传 `--no-config`）。
- 纯 Go 测试（未设置模型/ORT 环境变量，gated 用例 Skip）：
  `env -u RAVEN_VLM_MODEL_DIR -u RAVEN_ORT_LIB_PATH -u RAVEN_VLM_BENCH -u RAVEN_VLM_POLICY -u RAVEN_VLM_VARIANT -u RAVEN_VLM_SKIP_HASH CGO_ENABLED=0 go test -v -count=1 ./vision/vlm/... ./vision/wevisone ./vision/qwen3vl ./tools/vlm_m5/... ./ort`
  - 结果：**107 PASS / 10 SKIP / 0 FAIL**；日志 `tools/vlm_m5/out/m6_go_test_pure.log`。
  - Skip 包含 gated 真实模型/benchmark、toy decoder 绑定测试（未设置 `RAVEN_ORT_LIB_PATH` 时按 helper Skip）与 macOS-only 用例；`ort` 的 IoBinding 单测通过。

### 4.2 真实模型 gated 测试（FP16 / CUDA strict EP）

命令：`RAVEN_VLM_MODEL_DIR=models/vlm/wevisone-vl-2b-onnx RAVEN_ORT_LIB_PATH=... RAVEN_VLM_POLICY=require_gpu RAVEN_VLM_VARIANT=fp16 RAVEN_VLM_SKIP_HASH=1 CGO_ENABLED=0 go test -p 1 -v -count=1 -timeout 10m ./vision/vlm/... ./vision/wevisone ./vision/qwen3vl ./tools/vlm_m5/... ./ort`

- 结果：**115 PASS / 2 SKIP / 0 FAIL**；日志 `tools/vlm_m5/out/m6_go_test_gated.log`。
- 2 个 SKIP：`TestRealModelPerformanceBaseline`（未设 `RAVEN_VLM_BENCH=1`）、`TestEnableCoreML_AppleSuccessPath`（仅 macOS 成功路径）。
- 关键新覆盖：
  - `TestToyDecoderBindingMatchesStandardRun` PASS（CPU toy，绑定路径与标准路径数值/KV 逐元素一致，含 profiling 分支）；
  - `TestIoBindingCPURoundTrip`、`TestIoBindingPreallocatedOutputAndValidation` PASS；
  - `TestRealModelExecutionPolicies` PASS（CPU-only FP16 真实生成、`cpu_only_never_loads_cuda_provider`、`require_gpu` 缺 CUDA 库不静默回退、strict CUDA 信息）；
  - `TestRealModelVariantSwitchFP32FP16` PASS（FP32 与 FP16 均生成 golden token，`ModelInfo`/`ExecutionInfo` variant/dtype 一致）；
  - `TestRealModelErrorContract` PASS（nil ctx、context limit、非法 temperature 及错误后恢复）；
  - `TestRealModelGoldenGenerate` PASS（含取消前/中及取消后恢复断言）；`vision/wevisone`/`vision/qwen3vl` 真实任务/薄封装测试通过。
- 包耗时（`-p 1`）：`vision/vlm 53.8s`、`vision/wevisone 5.2s`、`vision/qwen3vl 3.6s`、`ort 2.7s`；完整日志均已归档。

### 4.3 整图框审计与空目标回归

- `m5_whole_image_audit.json`（SHA-256 `5d2da44e…`）：`m5_detection_native_1280.json` 与 `m5_detection_native_960.json` 的 `bench200`/`val602` 全部 `whole_image_predictions=0`，过滤前后 `TP/FP/FN/precision/recall/F1` 不变；`decision.default_reject_whole_image_boxes=false`。
- `m5_blank_prompt_regression.json`（M5 归档）：6/6 空目标响应用不复用默认策略的 opt-in 过滤后为空，`policy_applied_ok=4/4`；默认 false 不变。

## 5. 性能与资源（FP16 / CUDA strict EP，单机独占 GPU）

> 口径说明：以下为同一台机器、同一模型、同一运行策略（`require_gpu`、`fp16`、`skip_hash=1`）下的实测；M5 基线取 `m5_performance_fp16_clean.json`（低干扰 run），新数据为 `m6_iobinding_*.json`。所有数字来自 Go runtime 的 benchmark 报告，非 Python ORT wheel。原始日志中写的 `m5_iobinding_*.json` 是落盘时文件名，归档后统一改名为 `m6_iobinding_*`（JSON 内容未改）。

### 5.1 Decode 吞吐（`square_1to1_1obj`，64 tokens）

| 指标 | M5（标准 Run） | Phase 2（IoBinding） | 变化 |
|---|---:|---:|---:|
| prefill ms | 68.59 | 64.75 | -5.6% |
| decode ms | 2426.55 | **1316.50** | -45.7% |
| decode tok/s | 25.96 | **47.85** | **+84.3%** |
| step p50 / p90 / p95 / max ms | 38.12 / 42.96 / 45.01 / 47.17 | **20.61 / 22.77 / 23.60 / 25.65** | 约 -46% |

### 5.2 KV 长度曲线（prefill 一次 + 1 个 decode step）

| target tokens | M5 prefill ms | M6 prefill ms | M5 step ms | M6 step ms | M6 GPU peak MiB | M6 host peak ws/private MB |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 227.77 | 60.18 | 93.05 | **19.86** | 5,247 | 968.6 / 5,727.5 |
| 1024 | 416.39 | 261.30 | 115.09 | **34.03** | 5,901 | 1,063.3 / 6,483.5 |
| 2048 | 636.71 | 497.40 | 187.03 | **20.98** | 6,925 | 1,188.6 / 7,635.2 |
| 4096 | 1368.82 | 1085.03 | 388.14 | **21.89** | 10,253 | 1,408.6 / 11,192.2 |
| 5120 | —（M5 未跑） | **1386.48** | — | **25.60** | **11,533** | 1,283.6 / 12,341.4 |

- 4096 的 GPU peak 10,253 MiB（M5 clean 10,235 MiB），host peak private 11,192 MB（M5 clean 12,142 MB）；5120 首次在残差 GPU 仅约 749 MiB 的情况下通过，**没有复测 6144/8192**（6144 在 M4 曾 BFCArena OOM，8192 仍受 `max_text_len=8192` 约束）；因此不能据此宣称 6144+ 可用。
- KV 步延迟的大幅下降来自**KV 不再每步 D2H/H2D**（IoBinding 将 `present_key_values.*` 留在设备上；`logits`/`hidden` 仍在 host）；`capacity/logical_len` 分离尚未实现，因此本结果仍每步分配/拷贝图内 present KV，而不是预分配容量 buffer 的最终形态。

### 5.3 100-cycle 稳定性（`square_1to1_1obj`，4 tokens/cycle，warmup 2）

| 指标 | M5 clean | M6 IoBinding |
|---|---:|---:|
| tokens_consistent | true | **true** |
| GPU used start→end MiB | 5378→5378 | **5139→5139** |
| GPU slope MiB/cycle | +0.0109 | **-0.0027** |
| ws start→end MB | 1038.6→1092.3（+53.7） | 974.8→983.3（**+8.5**） |
| private start→end MB | 5979.7→6035.3（+55.6） | 5632.9→5641.5（**+8.6**） |
| handles start→end | 603→627（+24） | 531→613（+82） |
| handles slope（last-half） | — | +0.2114/cycle（60–80 cycle 后基本平台：609→611→613，80–100 仅 +2） |
| cycle elapsed ms | ~115（完整 run 151.6 末轮） | ~114–123（末轮 115.9） |

- 结论：GPU 无增长、输出稳定、host ws/private 漂移显著减小；handles 在早期有增长并在 80 cycle 后趋平，未证明是泄漏，但应纳入 >100 cycle 长跑观察。
- 推理峰值（100-cycle JSON）：GPU peak 5142 MiB（相对 baseline +277 MiB），ws peak 983.3 MB，private peak 5641.5 MB；GPU 利用率采样 avg 28.7%。

## 6. 完整性自检（对照设计/下一阶段清单）

| 项目 | 状态 | 证据/说明 |
|---|---|---|
| M5 遗留：gated 真实变体、CPU-only FP16、错误/取消契约 | **完成** | `m6_go_test_gated.log` 115 PASS；新增/补强测试见 §4.2 |
| M5 遗留：解析/评测异常输入边界 | **完成** | `TestParseTaskItemsBoundaryCases`、`TestResponseSyntaxOKBoundaries`、eval 4 个边界测试 |
| M5 遗留：整图框审计与 opt-in 默认决策 | **完成（默认 false）** | `m5_whole_image_audit.json`；真实归档 1280/960 whole=0；默认策略不改变 |
| M5 遗留：`.golangci.yml` v2 迁移 + CI | **完成** | v2 配置、action v7/v2.5.0、VLM 纯 Go CI 步骤；全仓 0 issues |
| Phase 2：`ort` IoBinding/MemoryInfo 封装 | **完成** | 新增 `ort/iobinding.go` + 单测；1.23+ 版本 guard |
| Phase 2：decoder 步 KV 设备驻留 / 消除每步 KV host 往返 | **完成** | `runDecoderBinding` + toy 数值对拍 + golden/gated PASS |
| Phase 2：KV `capacity/logical_len` 分离 + 预分配缓冲区复用 | **未完成** | 当前导出图输出形状随 past 增长，需重新导出/修改 decoder 图签名；不伪造进度 |
| Phase 2：KV 512–4096/5120 曲线 + 100-cycle | **完成（5120 首次通过）** | §5；6144/8192 未复测 |
| Phase 2：视觉 prompt/分割、mask decoder、premerge_features | **未开始** | manifest `mask_decoder=false`；`vision.onnx` 未导出 premerge 输出；`mask_decoder.onnx` 未导出；需能力签署 |
| 4B 阻塞解除 | **仍阻塞** | 本地无完整 4B ONNX 权重，HF 超时；不伪造指标 |
| 真实 OCR/Referring/Counting/VQA/分割数据集 | **未完成** | 继承 M5 §6.2 缺口；`<OBJ>` 数据集级指标仍缺 |
| CUDA 量化复评（INT8/INT4/QDQ/MatMulNBits） | **未开始** | 沿用 M4 拒绝结论，未做新精度实验 |
| 长上下文/高分辨率/多图/视频 | **部分** | 仅 KV 5120 tokens 包络实测；6144+、方形 1280、多图/视频未测，manifest 仍 `single_image_only=true, video=false, multi_turn=false` |
| 上层任务签名扩展（TaskCount→count_box 等） | **部分完成** | Phase 4 已完成 `RunTask(TaskCount)` 入口别名；manifest 未签署 `count_box` 前仍拒绝执行；正式 point/referring 等签名与能力签署仍待做 |
| 评测工程化（CI 报告模板/每次 manifest 哈希/分层失败样例/llama.cpp 基线） | **部分** | 已接入 lint/CI 纯 Go 测试；报告模板、artifact 自动登记、llama.cpp 参考基线未完成 |
| 可选：预处理与 OpenCV 字节级一致 | **未完成** | 保持 M5 容差声明（mean_abs≤4.0、cosine≥0.995）；当前不阻塞 |

**已知观察项**：100-cycle handles 早期增长后趋平（§5.3）；IoBinding 测试在无 ORT 库环境会 Skip（gated）；GPU 测试必须以 `-p 1` 串行包运行；原始性能日志文件名仍是重命名前的 `m5_iobinding_*`（已在 §5 说明）。

## 7. 下一阶段仍未实现任务（按优先级）

1. **KV capacity/logical_len 分离与预分配缓冲区（Phase 2 核心剩余）**：修改模型导出/图签名以支持容量化 KV（或新增 variant），在 Go 侧复用固定 KV buffer；复测 6144、8192 上限（受 `max_text_len` 约束）、长上下文和 >100-cycle handles/内存曲线。
2. **视觉分割完整通路**：导出 `mask_decoder.onnx`、让 `vision.onnx` 输出 `premerge_features_0..3`，移植官方 `mask_decoder.py`/`feature_bridge.py`/`msda.py` 的 grid/split/反 shuffle 逻辑，接通 visual prompt/参考框与 matting/segmentation 端到端；用带 mask 数据集做指标再签署 manifest `mask_decoder=true`。
3. **解除 Qwen3-VL-4B 阻塞**：获取/导出完整 4B ONNX + manifest，做 L1–L5、Go CUDA strict EP golden、VQA/描述、§6.2 任务与 §6.3 性能验收；当前仅 GGUF 权重且缺 ONNX 导出路径。
4. **真实能力数据集与指标**：真实中文 OCR、Referring、Counting、VQA/描述、`<OBJ>`/mask 数据集；补齐 4B VQA 必跑门禁；评估空目标默认策略（是否将整图过滤设为默认或增加 counting 拒识/重试）并在真实空图/多类别上回归。
5. **CUDA 兼容量化复评**：QDQ/静态 INT8 或 CUDA MatMulNBits 路径；在 §6.2 指标与 §6.3 预算下复评 2B/4B 的 FP16/INT8/INT4 组合。
6. **长上下文/高分辨率/多模态边界**：6144+、方形 1280/更高分辨率、多图/视频（需先更新 manifest 能力声明）；结合 Phase 2 KV 优化给出安全包络。
7. **上层任务 API 与评测工程化**：扩展 `TaskCount` 等正式任务签名（先完成能力签署）；将 `evalrunner`/capability/数据集统计接入 CI 报告模板，自动保存 model/runtime manifest 哈希与分层失败样例；补 llama.cpp 同配置参考基线；可选做预处理字节级一致。
8. **可选健壮性补强**：`BoundOutputNames` 多输出/空名/异常 count 测试；长跑 handles 诊断；`val602` 元数据补全。

## 8. 产物与哈希（SHA-256）

### 8.1 关键产物

```text
tools/vlm_m5/out/m5_whole_image_audit.json                  5d2da44e0845a6aac50faa2e3f5da14c8601ae82c5922b0a83044e409ee0869d
tools/vlm_m5/out/m6_go_test_pure.log                        37312df46aa06b9aaf45603ca00109872230d2c5fbd28ec5338426bcdde1460b
tools/vlm_m5/out/m6_go_test_gated.log                       05bc8e0c709268e57ee587ec0df0da8b9c4d5b75390d2086535379bde6742689
tools/vlm_m5/out/m6_iobinding_decode.json                   f72c7ae92f3260852ae82be55eadc0af8954f7b7aff7753c6bdd7e9ef87e0e8f
tools/vlm_m5/out/m6_iobinding_decode.log                    9c16563657a4f86f2f0c54458ee47a71f50269deaa5242aa62aed4e5cff91525
tools/vlm_m5/out/m6_iobinding_kv.json                       0914eebcd252e4b9d8cf8446f985824e94454b70ba0e3b7a2a5d5ed4dde7a13f
tools/vlm_m5/out/m6_iobinding_kv.log                        55fc04008669ce0994c44bd99dbfded144d74ccaf29338693037a76bad032519
tools/vlm_m5/out/m6_iobinding_kv5120.json                   20ab8c6052d2d43cb405fa4e1a74b34843b4a79af0bbf87ca5c259b15cc004ac
tools/vlm_m5/out/m6_iobinding_kv5120.log                    5fa5b13b230e8e3cfb41fabd20dcb8e5e49bce9d6dc59f6b4f9bca19a1ef2541
tools/vlm_m5/out/m6_iobinding_stability.json                40290e93402de7efb7ac7c9711f6f2858550c180db13fb85e3a3922d8e78f6b8
tools/vlm_m5/out/m6_iobinding_stability.log                 44c3c8a006b7f39a0928b90035b93169070c033c25ac3b38c3a0647b5afa4cbd
tools/vlm_m5/out/m6_source_manifest.txt                     586f50d7daeaa15f65d597d8715ca27838f28f5abce5eb080021fb51499d142b
tools/vlm_m5/out/m5_source_manifest.txt                     4da4bf3114b449f2ba5daa641425469b05f800f6557a99544d3dcc5b0b40e5d0
doc/vlm_m5_report.md                                        7d3001c132ad332a912dde6cc7e8b7bb54b1291da168d9b98a88bbb14c84df2b
```

### 8.2 源码与配置

```text
.golangci.yml                                               270d31d14a1470137488bc3a631d6e26015f866942ce7efb45cfbca8c6a9f7fd
.github/workflows/ci.yml                                    287bf96838bf56cb3ae7358f964f1eb3b0ae6f0cdafeb09f16174d1403fb8e82
ort/iobinding.go                                            7ace06a6e7d4c257bf9e6a19ffa5574918eda3cdb0d4ea7387251d31d39c014c
ort/iobinding_test.go                                       b6ebcbbb49036c38722a4e34f49f787821e2ceaa9d32bed970db1eae6f2703b2
vision/vlm/toy_binding_test.go                              628b3be518de1295292a99cf8f2cc5a7fff7686fa70e4ff2ae2b1e86dc4ec50a
tools/vlm_m5/05_phase2_hashes.py                            89b4d0a2e4040a9c4a2bf33fb251abe952f804b91c30b3c7788bcefaf1d7989e
```

Phase 2 源码集合（`vision/vlm/**`、`vision/wevisone/**`、`vision/qwen3vl/**`、`tools/vlm_m5/**`、`ort/**` 的 `.go`/`.py` 加 `.golangci.yml`、CI 配置）：`source_files=86, source_lines=23,572, aggregate_sha256=ea22c9077c62bdac622b3a1b7df39c298ed40a5108c5ac10a1059394009241f1`；逐文件清单见 `m6_source_manifest.txt`（聚合方式：按路径排序，对每文件 SHA-256 十六进制串换行拼接后再 SHA-256，脚本 `05_phase2_hashes.py`）。

M5 源码集合更新（五包内 `.go/.py`，含 Phase 2 新增测试/脚本）：`files=66, lines=18,701, aggregate_sha256=0fc8d5db825a1421d7eab77f2acfecc61c1294e1418153dd6552284746786045`；清单见 `m5_source_manifest.txt`（`02_hash_sources.py`）。

## 9. 复现命令

```bash
cd /e/study-place/Davidche/2026/raven/raven-onnxruntime
MODEL="models/vlm/wevisone-vl-2b-onnx"
ORT="E:/study-place/Davidche/2026/raven/lib/onnxruntime-win-x64-gpu_cuda13-1.32.0/lib/onnxruntime.dll"
PY="../_vlm_m0/venv_m0/Scripts/python.exe"

# 1) 纯 Go 质量门禁
CGO_ENABLED=0 go build ./...
CGO_ENABLED=0 go vet ./...
gofmt -l ort vision/vlm vision/wevisone vision/qwen3vl tools/vlm_m5
golangci-lint run ./...
env -u RAVEN_VLM_MODEL_DIR -u RAVEN_ORT_LIB_PATH -u RAVEN_VLM_BENCH -u RAVEN_VLM_POLICY -u RAVEN_VLM_VARIANT -u RAVEN_VLM_SKIP_HASH \
  CGO_ENABLED=0 go test -v -count=1 \
  ./vision/vlm/... ./vision/wevisone ./vision/qwen3vl ./tools/vlm_m5/... ./ort \
  | tee tools/vlm_m5/out/m6_go_test_pure.log

# 2) 真实模型 gated（GPU 串行 -p 1，避免跨包显存竞争）
RAVEN_VLM_MODEL_DIR="$MODEL" RAVEN_ORT_LIB_PATH="$ORT" \
RAVEN_VLM_POLICY=require_gpu RAVEN_VLM_VARIANT=fp16 RAVEN_VLM_SKIP_HASH=1 \
CGO_ENABLED=0 go test -p 1 -v -count=1 -timeout 10m \
  ./vision/vlm/... ./vision/wevisone ./vision/qwen3vl ./tools/vlm_m5/... ./ort \
  | tee tools/vlm_m5/out/m6_go_test_gated.log

# 3) IoBinding 性能（OUT 必须为绝对路径；log 内写入旧名 m5_iobinding_* 属原始记录）
OUT="$(cygpath -m "$(pwd)/tools/vlm_m5/out/m6_iobinding_decode.json")"
RAVEN_VLM_BENCH=1 RAVEN_VLM_MODEL_DIR="$MODEL" RAVEN_VLM_VARIANT=fp16 \
RAVEN_ORT_LIB_PATH="$ORT" RAVEN_VLM_POLICY=require_gpu RAVEN_VLM_SKIP_HASH=1 \
RAVEN_VLM_BENCH_SECTIONS=decode RAVEN_VLM_BENCH_OUT="$OUT" \
CGO_ENABLED=0 go test -v -count=1 -timeout 10m ./vision/vlm -run TestRealModelPerformanceBaseline

OUT="$(cygpath -m "$(pwd)/tools/vlm_m5/out/m6_iobinding_kv.json")"
RAVEN_VLM_BENCH=1 RAVEN_VLM_MODEL_DIR="$MODEL" RAVEN_VLM_VARIANT=fp16 \
RAVEN_ORT_LIB_PATH="$ORT" RAVEN_VLM_POLICY=require_gpu RAVEN_VLM_SKIP_HASH=1 \
RAVEN_VLM_BENCH_SECTIONS=kv RAVEN_VLM_BENCH_KV_TARGETS=512,1024,2048,4096 \
RAVEN_VLM_BENCH_OUT="$OUT" \
CGO_ENABLED=0 go test -v -count=1 -timeout 10m ./vision/vlm -run TestRealModelPerformanceBaseline

OUT="$(cygpath -m "$(pwd)/tools/vlm_m5/out/m6_iobinding_kv5120.json")"
RAVEN_VLM_BENCH=1 RAVEN_VLM_MODEL_DIR="$MODEL" RAVEN_VLM_VARIANT=fp16 \
RAVEN_ORT_LIB_PATH="$ORT" RAVEN_VLM_POLICY=require_gpu RAVEN_VLM_SKIP_HASH=1 \
RAVEN_VLM_BENCH_SECTIONS=kv RAVEN_VLM_BENCH_KV_TARGETS=5120 \
RAVEN_VLM_BENCH_OUT="$OUT" \
CGO_ENABLED=0 go test -v -count=1 -timeout 10m ./vision/vlm -run TestRealModelPerformanceBaseline

OUT="$(cygpath -m "$(pwd)/tools/vlm_m5/out/m6_iobinding_stability.json")"
RAVEN_VLM_BENCH=1 RAVEN_VLM_MODEL_DIR="$MODEL" RAVEN_VLM_VARIANT=fp16 \
RAVEN_ORT_LIB_PATH="$ORT" RAVEN_VLM_POLICY=require_gpu RAVEN_VLM_SKIP_HASH=1 \
RAVEN_VLM_BENCH_SECTIONS=stability RAVEN_VLM_BENCH_OUT="$OUT" \
CGO_ENABLED=0 go test -v -count=1 -timeout 10m ./vision/vlm -run TestRealModelPerformanceBaseline

# 4) 哈希清单与审计产物
"$PY" tools/vlm_m5/02_hash_sources.py
"$PY" tools/vlm_m5/05_phase2_hashes.py
# 整图框审计（若重跑会刷新 generated_at，归档哈希以本次 JSON 为准）
# "$PY" tools/vlm_m5/04_whole_image_box_audit.py --out tools/vlm_m5/out/m5_whole_image_audit.json
```

> gated 命令 `go test -p 1` 是硬经验：不加 `-p 1` 时多个包并行加载 CUDA 模型可能互相争用显存并导致工具超时；实际 115 PASS 日志见 `m6_go_test_gated.log`。另，`m6_iobinding_*` 日志由运行时的旧输出路径命名，归档未修改日志正文以保持证据原始性。

---

## 10. 后续补记：Phase 2 KV 容量化性能优化（2026-12-24）

> §1–§9 记录 M6 IoBinding 第一切片及 v2 前的历史证据；Phase 2 将 KV 改为容量化 v2 契约，随后完成容量策略与 ScatterND 写入优化，权威记录见 `doc/vlm_phase2_kv_capacity_report.md` §8。

- 当前 manifest SHA `3c288ddae0a1fde3fe2a8fd266d4b204838a51021b2e92e1a3f44f810385d1c6`（`graph_contract_version=2`、`declared_files=25`），`08_verify_artifact_scatter_v2.log` `pass=true`、`errors=[]`；FP32/FP16 L1–L5 及 6 份报告全部通过。
- decoder KV 写入改为 56×`ScatterND`（`Expand` 索引 `[B,KV_HEADS,S,3]`），移除每层全容量 `Concat/Gather/Where` 与 zero-tail `ConstantOfShape`；新图 Python 2963 节点，Go `EPGraphAssignmentInfo` decoder 2846 节点 = CPU 344（`Concat:114, Gather:230` 元数据白名单）+ CUDA 2502（含 `ScatterND:56`、`Expand:3`、`Where:3`）；strict-EP fail-closed 认证通过。
- Go 容量：精确容量 + 初始 decode 预留 ≤512 + 2× capped need；`ensureCapacity` 峰值 4→2 套。标准 decode 63-step 51.614 tok/s / p50 19.2825ms / p95 20.4236ms（v2 基线 47.019 tok/s / 20.8787ms）；KV MaxNewTokens=2 首个 decode step 512/1024/2048/4096 = 25.4/26.7/24.3/24.8ms（旧 100.5/122.9/213.2/3015.6ms）；4096 GPU peak 11753MiB 仍逼近 12GiB。真实模型 golden/策略/变体切换/错误契约与 toy/容量单测全部 PASS（`go_*_scatter*.log`）。
- FP16 阈值版本 `m4-fp16-thresholds-v2`，新增 `topk_boundary_rtol=0.002` 的边界 near-tie 判定；`tall_1obj_320x640` `top20_overlap=0.95` 由 ref/got 边界 22.044464/22.046875 的相邻 rank 交换解释（~1–2 FP16 ULP），未改实测指标/绝对阈值。
- 未完成项见 phase2 §8.4：6144/8192 与 500-cycle 曲线、mask decoder、Qwen3-VL-4B、真实能力数据集、CUDA 量化/1280+ 边界、评测工程化与健壮性。
