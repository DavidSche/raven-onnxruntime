# ADR 0007：ORT Go 封装 fail-closed 校验与 reportcheck 显式封套开关

- 日期：2026-12-29
- 状态：Accepted
- 适用阶段：Phase 6 健壮性切片

## 背景

`ort` 通过 `purego` 调用动态解析的 ONNX Runtime C API。公开句柄（`SessionOptions`、`Session`、`Value`、`MemoryInfo`、`IoBinding`、`EPDevice` 等）可能在以下情况被误用：nil、已销毁、来自另一个 `Engine`、或在当前 ORT 构建中缺少对应原生 symbol。若在 Go 侧不先做纯 Go 校验而直接解引用函数指针或把零句柄传给 C API，可能触发 panic、段错误或未定义行为。`Session.validateTensorIndex` 还存在 `count > 0` 条件导致空元数据会话允许索引 0 的越界漏洞。

同时，`tools/vlm_m5/reportcheck` 默认强制要求 `vlm-eval-report-v1` 封套，但仅能用 `-allow-legacy` 放宽，缺少独立的显式开关；`-allow-legacy` 与显式要求的组合也没有冲突报错。

## 决策

1. **统一 fail-closed 顺序**：对每个调用原生 symbol 的公开方法，先做纯 Go 状态校验（对象非 nil、且其 `engine` 非 nil、`engine.funcs` 非 nil、原生 handle 非 0、归属引擎一致），再校验目标参数（空名称、空 key、nil/foreign/销毁的 `Value`/`MemoryInfo`/`RunOptions` 等），最后在调用前检查对应 `e.funcs.<symbol> != nil`；缺 symbol 返回包含 `unavailable in this ONNX Runtime build` 的类型化错误。已在参数错误路径上保持既有错误文本与语义（如空 key、nil `Value` 仍优先返回参数错误）。
2. **错误前缀**：方法返回错误时统一带方法名前缀（如 `SetIntraOpNumThreads: %w`、`Session.NewTensor: %w`、`IoBinding run: ...`），便于调用方区分句柄失效、参数错误与构建能力缺失。
3. **`Destroy` 约定**：所有 `Destroy` 保持 nil-safe、幂等（`sync.Once` 语义不变）；只有在 `engine.funcs != nil` 且对应 `releaseX != nil` 时才调用原生释放；即使缺释放 symbol 也清空 Go 侧 handle，防止后续 use-after-destroy。
4. **版本门禁不降级为静默 no-op**：依赖高版本 API 的方法在 symbol 缺失时返回带最低版本提示的错误（如 `requires ONNX Runtime 1.23+ (current API version: %d)`）；`EPGraphAssignmentInfo` 校验全部必需 sub-symbol，并在内层 getter 再兜底 `fn == nil`。`EPDeviceNamesForInputs/Outputs` 不再容忍 nil engine，统一走 `Session.valid()` 的 `Session: invalid or destroyed Session` 路径。
5. **索引边界修复**：`Session.validateTensorIndex` 对所有 `index < 0 || index >= count` 拒绝，包括 `count == 0`，错误文本保持 `"%s index %d out of range [0,%d)"`。
6. **`reportcheck` 显式开关**：新增独立 `-require-envelope`（默认 `true`）；`-allow-legacy` 保留并文档化为 `-require-envelope=false` 的别名。显式同时指定 `-allow-legacy` 与 `-require-envelope=true` 是用法错误（exit 2，错误包含 `conflicts with -require-envelope=true`）；`-require-envelope=false` 时允许历史无封套报告并在摘要中报告 `legacy_without_envelope`；归档 manifest 记录生效的 `RequireEnvelope`。默认行为不变（仍强制封套）。

## 后果

- 正常路径（句柄有效、symbol 存在）行为与 C API 调用序列不变，不改变 ABI 或增加 happy-path 分配。
- 纯 Go 负向测试可在无真实 ORT DLL 环境下覆盖 nil/销毁/foreign/缺 symbol 路径；真实 DLL 测试继续覆盖正常路径与版本门禁。
- 不改变任何模型文件、ONNX 图、权重、manifest（SHA-256 保持 `671924b9…`，`graph_contract_version=3`）或 VLM 解析/能力策略。
- 仍需在真实 ORT 版本矩阵中验证高版本 symbol 的可用性；本 ADR 只保证“缺失时不崩溃、显式报错”，不宣称未验证平台/版本可用。
