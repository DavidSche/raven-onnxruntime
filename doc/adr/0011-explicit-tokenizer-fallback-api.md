# ADR 0011：Tokenizer 显式 fallback API 拆分

- 状态：Accepted
- 日期：2026-12-29
- 适用阶段：Phase 10 遗留 TODO 清理切片（GroundingDINO / Grounded-SAM2 公用 tokenizer）
- 关联：`doc/todo.md` 第 1 项；`vision/tokenizer/tokenizer.go`；`doc/vlm_phase10_tokenizer_explicit_api_report.md`

## 背景

`vision/tokenizer` 的旧入口 `Acquire` 名称没有表达“缓存失败会回退到占位 tokenizer”的策略：它在 `LoadCached` 失败时静默改走 `Placeholder`，调用方只能从返回的 `Bundle.Source` 事后判断是否发生了 fallback。GroundingDINO 与 Grounded-SAM2 目前在 `SourcePlaceholder` 时打印 Warn 日志，但函数名本身仍无法让调用方一眼区分：

- 允许 fallback 的“尽力读取缓存”；
- 必须使用缓存、否则显式失败的严格路径。

此外已有兼容包装 `LoadCached`/`TokenizeCaptions`/`LoadCachedTokenization`/`SimpleTokenize`，需要在不破坏现有调用方的同时让 fallback 策略显式化。

## 决策

1. 新增 `AcquireOrPlaceholder(session, captions, maxTextLen)`：优先读取有效缓存，缓存缺失/损坏/多 caption 不兼容时回退到 `Placeholder`，并通过 `Bundle.Source` 报告实际来源；语义与旧 `Acquire` 完全一致。
2. 新增 `LoadCachedOnly(session, captions, maxTextLen)`：仅从本地缓存加载，失败时直接返回错误，**永不**回退到占位 tokenizer；适用于必须拒绝 fallback 的调用方。
3. `Acquire` 与 `LoadCached` 保留为兼容包装并标记 `Deprecated`，分别委托给 `AcquireOrPlaceholder` 与 `LoadCachedOnly`，不保留第二套行为实现。
4. 仓库内 GroundingDINO（`vision/groundingdino/engine.go`）与 Grounded-SAM2（`vision/groundedsam2/engine.go`）的调用点切换到 `AcquireOrPlaceholder`，保持“缓存优先、失败回退并记录 Warn”的既有行为；占位 fallback 日志保留。
5. 旧原始张量 API 保持各自原有策略并显式化：`TokenizeCaptions` 调用 `AcquireOrPlaceholder`（允许 fallback），`LoadCachedTokenization` 调用 `LoadCachedOnly`（严格失败），`SimpleTokenize` 继续直接调用 `Placeholder`。
6. `LoadCachedOnly` 的单 caption 校验错误文案改为 `LoadCachedOnly only supports a single caption, got %d`，与函数名一致；仓库内无依赖旧前缀的测试或调用方。其他错误文案（`cache not found`、反序列化错误、`maxTextLen must be positive`）保持不变。

## 影响与边界

- GroundingDINO / Grounded-SAM2 的运行时行为不变：缓存命中时 `SourceCached`，否则 `SourcePlaceholder` 且继续打印 Warn 日志；无模型/ONNX/权重/manifest/tokenizer 数据变更。
- 严格调用方现在可以通过 `LoadCachedOnly` 在 API 层面禁止 placeholder fallback，无需依赖调用方事后检查 `Bundle.Source`。
- 兼容入口保留 source compatibility；标记 `Deprecated` 仅作为迁移提示，不改变签名与返回值。
- 本 ADR 仅覆盖 GroundingDINO / Grounded-SAM2 使用的 legacy `vision/tokenizer`；VLM 侧的纯 Go tokenizer（`vision/vlm/tokenizer`）不在范围内，不受影响。
- 验证分为纯 Go 路径（参数/多 caption/缺失缓存/损坏缓存/`Bundle.Destroy` 幂等，无需 ORT）与真实 ORT 路径（`RAVEN_ORT_LIB_PATH` + `ort/testdata/tiny_add.onnx` 真实 session 上验证 placeholder 布局、缓存解码、fallback/strict 分流与兼容包装）。
