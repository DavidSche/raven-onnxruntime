# ADR 0006：通过 ORT `RunOptions` terminate 在运行中打断取消请求

状态：Accepted  
日期：2026-12-29  
适用阶段：Phase 5（ORT 取消边界与 VLM 取消语义）

## 背景

Phase 1–4 中 `vision/vlm` 只在 prefill/decode 步骤边界检查 `ctx.Done()`：一旦进入 ORT 同步
`Run`（尤其是 1216x1216 vision encoder 或首个 1024-token prefill chunk），取消请求只能等到
该次 `Run` 自然返回后才生效。长上下文/大图场景下这意味着数百毫秒到数秒的不可中断延迟。
ORT 1.32.0 在 `ApiVersion25+` 提供 `CreateRunOptions` / `ReleaseRunOptions` /
`RunOptionsSetTerminate` / `RunOptionsUnsetTerminate`，设计文档已将其列为后续增量。

## 决策

1. **ORT 绑定增量为 add-only 且版本门禁**：在 `ort/api.go` 注册
   `RunOptionsSetTerminate`(#46) 与 `RunOptionsUnsetTerminate`(#47)，并在
   `e.version >= ApiVersion25` 分支注册；`RunOptions.SetTerminate` /
   `UnsetTerminate` 在 `funcs.<sym> == nil` 时 fail-closed 返回
   `"... unavailable in this ONNX Runtime build"`；`Engine.NewRunOptions` 在
   `createRunOptions == nil` 时同样 fail-closed。`RunOptions.valid()` 只做 Go 侧校验
   （nil/引擎 nil/零句柄/funcs nil），允许运行中销毁但要求调用方先 join 终止监听协程。
2. **VLM 统一走 `runWithOptionsContext`**：`nil` context 归一为 `context.Background()`；
   已取消 context 直接返回 `ctx.Err()`；**仅当未启用 profiling 且 `ctx.Done() == nil` 时走
   原始无额外分配的 `Run`/`binding.Run` 路径**（零开销不变量）。其余情况为单次 `Run`
   创建独立 `RunOptions`，可选启用 profiling，并启动一个 watcher 协程在 `ctx.Done()` 时调用
   `SetTerminate`；`Run` 返回后先 `close(stop)` 并 `<-watchDone` 再
   `RunOptions.Destroy()`，保证 watcher 与销毁不并发、不会在销毁后调用
   `SetTerminate`；若取消与 `Run` 自然完成同时发生，watcher 可能设置 terminate
   标志，但该 `RunOptions` 随即销毁且不在请求间复用。
3. **取消结果由调用方依据 `ctx.Err()` 判定**：不依赖 ORT 错误文本；`Generate` 在 vision /
   prefill / decode 任一阶段因 context 取消而失败时返回 `FinishReason: FinishCancelled`，
   不伪造 token 或 `<OBJ>` hidden，`Usage.PromptTokens`/`ImageTokens`/`PrefillChunks`
   只记录已完成的工作；`DecodeMasks` 返回带 `context.Canceled/DeadlineExceeded` 的类型化错误。
   ORT 因 terminate 返回的错误文本只用于日志与错误包装，不作为取消判据。
4. **每次 `Run` 独立 `RunOptions`**：不在请求间共享，避免 terminate 标志残留污染后续请求；
   测试确认取消后同一 Engine 可继续正常生成。
5. **测试钩子仅用于确定性时序**：`Engine.prefillChunkRunObserver` 为 test/benchmark-only
   回调，在 prefill chunk 的 decoder `Run` 之前触发；真实模型取消测试据此在首个 chunk 运行中
   50ms 取消，断言 `PrefillChunks == 0`（旧步骤边界实现会完成该 chunk 得到 1）。

## 后果与验证

- 取消延迟从“等待当前 ORT Run 结束”降为 terminate 响应时间：实测首个 prefill chunk 运行中
  取消 `cancel_to_return=102.0ms`（`chunks=0/6`），1216x1216 vision 运行中取消总返回
  `350.7ms`（含 300ms 计时器，完整 vision 约 10s）。
- 非取消路径无回归：真实 golden 12 子用例、chunked prefill 单跑/分块 parity 与 6144/8190
  长上下文均 PASS；以 `context.Background()` 调用的生产热路径保持原 plain `Run`。
- 失败路径保持类型化：预取消/已取消失败返回 `context.Canceled`；不支持的 ORT 构建在
  Go 侧调用 C API 前拒绝。
- 该能力不改变模型、manifest、图契约（仍为 `graph_contract_version=3`）与安全包络。
