# Phase 10：Tokenizer 显式 fallback API 拆分报告

- 日期：2026-12-29
- 状态：**已完成**（显式 API、兼容包装、调用方迁移、纯 Go 与真实 ORT 测试、lint/构建验证、ADR、TODO/历史报告状态注记、验证日志与校验清单全部落地）
- 范围：`vision/tokenizer`、`vision/groundingdino/engine.go`、`vision/groundedsam2/engine.go`、相关测试与文档
- 关联：`doc/todo.md` 第 1 项；ADR 0011；`doc/vlm_phase9_preprocessing_parity_gate_report.md` §7

## 1. 本轮结论

关闭 Phase 9 §5 第 8 项中的 **tokenizer `AcquireOrPlaceholder`/`LoadCachedOnly` 显式 API 拆分**遗留 TODO：

- `vision/tokenizer` 新增两个显式入口：
  - `AcquireOrPlaceholder`：缓存优先，缓存缺失/损坏/多 caption 不兼容时显式回退到 `Placeholder`，由 `Bundle.Source` 报告来源；与旧 `Acquire` 语义一致。
  - `LoadCachedOnly`：仅读取本地缓存，任何失败直接返回错误，**永不**回退到占位 tokenizer。
- 保留 `Acquire`/`LoadCached` 为 `Deprecated` 兼容包装并委托给新入口，不产生第二套行为实现；旧原始张量辅助函数保持原有策略并显式委托（`TokenizeCaptions` → `AcquireOrPlaceholder`、`LoadCachedTokenization` → `LoadCachedOnly`、`SimpleTokenize` → `Placeholder`）。
- GroundingDINO 与 Grounded-SAM2 调用点迁移到 `AcquireOrPlaceholder`，保持“缓存优先、失败回退并记录 Warn 日志”的既有行为。
- 新增 `vision/tokenizer/tokenizer_test.go`：纯 Go 校验参数/多 caption/缺失缓存/损坏缓存/`Bundle.Destroy` 幂等；真实 ORT（`RAVEN_ORT_LIB_PATH` + `ort/testdata/tiny_add.onnx` session）覆盖 placeholder 张量布局、有效缓存解码、fallback vs strict 分流及兼容包装。
- 未修改模型、ONNX、权重、manifest、VLM 纯 Go tokenizer、推理逻辑或历史报告正文；无真实 CUDA 模型 golden 重跑（本轮未触及 VLM 推理路径）。

## 2. 实施明细

| 文件 | 变更 | 说明 |
|---|---|---|
| `vision/tokenizer/tokenizer.go` | 新增显式 API 与兼容包装 | `AcquireOrPlaceholder`/`LoadCachedOnly`；`Acquire`/`LoadCached` 标记 Deprecated 并委托；`LoadCachedTokenization` 改为显式调用 `LoadCachedOnly`；`TokenizeCaptions` 显式调用 `AcquireOrPlaceholder`；`SimpleTokenize` 继续 `Placeholder` |
| `vision/groundingdino/engine.go` | 调用点迁移 | `tokenizer.Acquire(...)` → `tokenizer.AcquireOrPlaceholder(...)`，行为不变，Warn 日志保留 |
| `vision/groundedsam2/engine.go` | 调用点迁移 | `tokenizer.Acquire(...)` → `tokenizer.AcquireOrPlaceholder(...)`，行为不变，Warn 日志保留 |
| `vision/tokenizer/tokenizer_test.go`（新） | 纯 Go + 真实 ORT 测试 | 6 个顶层测试（含 4 个子测试）覆盖 strict 失败、fallback、缓存 payload 布局、多 caption batch、兼容包装与原始张量辅助函数；缺少 `RAVEN_ORT_LIB_PATH` 时真实 ORT 测试干净 `t.Skip` |
| `doc/adr/0011-explicit-tokenizer-fallback-api.md`（新） | ADR | 记录背景、6 项决策与边界（仅 legacy tokenizer、不改变 GroundingDINO/Grounded-SAM2 行为） |
| `doc/adr/README.md`（CRLF） | 新增 ADR 0011 行 | 保持原有表格与 CRLF 风格 |
| `doc/todo.md`（CRLF） | 追加 Phase 10 状态注记 | 第 1 项标记完成；第 2 项 `MaskThreshold` 及其余观察项保持待办；历史正文保留 |
| `doc/vlm_phase9_preprocessing_parity_gate_report.md`（LF） | 追加 §7 Phase 10 状态注记 | 关闭 §5 第 8 项的 tokenizer 拆分部分，`MaskThreshold` 仍未实施 |

## 3. API 语义与新契约

| 入口 | 缓存命中 | 缓存缺失/损坏 | 多 caption | 是否允许 fallback |
|---|---|---|---|---|
| `LoadCachedOnly` | 返回 `SourceCached` | 返回错误（`cache not found` / 反序列化错误） | 返回错误（`got N`） | **否** |
| `AcquireOrPlaceholder` | 返回 `SourceCached` | 回退 `Placeholder`，返回 `SourcePlaceholder` | 回退 `Placeholder`（原生支持 batch） | 是（显式） |
| `Acquire`（Deprecated） | 同 `AcquireOrPlaceholder` | 同 `AcquireOrPlaceholder` | 同 `AcquireOrPlaceholder` | 是（兼容旧调用） |
| `LoadCached`（Deprecated） | 同 `LoadCachedOnly` | 同 `LoadCachedOnly` | 同 `LoadCachedOnly` | 否（兼容旧调用） |
| `TokenizeCaptions` | 同 `AcquireOrPlaceholder` | 同 `AcquireOrPlaceholder` | 同 `AcquireOrPlaceholder` | 是（保持原策略） |
| `LoadCachedTokenization` | 同 `LoadCachedOnly` | 同 `LoadCachedOnly` | 同 `LoadCachedOnly` | 否（保持原策略） |
| `SimpleTokenize` | 不读缓存 | 直接 `Placeholder` | `Placeholder` batch | 仅 Placeholder |

- `LoadCachedOnly` 单 caption 校验错误文案更新为 `LoadCachedOnly only supports a single caption, got %d`；仓库内无旧前缀依赖。
- 真实 ORT 测试确认：Placeholder 的 `input_ids`（101/字符偏移/102）、`attention_mask`、`position_ids` 与 `[B,L,L]` self-attention 布局、有效缓存反序列化数值与原实现一致；`AcquireOrPlaceholder` 在缺失/损坏缓存上返回 Placeholder，而 `LoadCachedOnly` 严格报错。

## 4. 验证记录

核心验证命令记录于 `tools/vlm_m5/out/phase10_validation.log`，所有步骤 `exit_code=0`：

- `gofmt -l` 检查 `ort`、`vision/vlm`、`vision/wevisone`、`vision/tokenizer`、`vision/groundingdino`、`vision/groundedsam2`、`tools/vlm_m5`、`tools/vlm_m6/eval_masks` 空输出。
- 纯 Go（`CGO_ENABLED=0`）测试：`vision/tokenizer`、`vision/groundingdino`、`vision/groundedsam2`、`vision/vlm/...`、`vision/wevisone`、`vision/qwen3vl`、`tools/vlm_m5/...`、`tools/vlm_m6/eval_masks/...`、`ort` 全部通过；真实 ORT 依赖测试在无 `RAVEN_ORT_LIB_PATH` 时干净跳过。
- 真实 ORT（`E:/study-place/Davidche/2026/raven/lib/onnxruntime-win-x64-gpu_cuda13-1.32.0/lib/onnxruntime.dll`）：
  - `go test -count=1 -v ./vision/tokenizer`：全部测试 PASS（含 3 个真实 ORT 集成测试）。
  - `go test -count=1 ./ort`：PASS。
- `CGO_ENABLED=0 go test -run '^$' ./...`：所有测试包编译通过（含本切片涉及的 GroundingDINO/Grounded-SAM2 包）。
- `CGO_ENABLED=0 go vet ./...`、`CGO_ENABLED=0 go build ./...` 通过。
- `golangci-lint run ./vision/... ./ort ./tools/vlm_m5/... ./tools/vlm_m6/eval_masks/...` → `0 issues.`
- manifest 保持未改：SHA-256 `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`，`graph_contract_version=3`。
- 未运行真实模型 CUDA golden（本轮仅修改 legacy tokenizer 封装与调用点，不改变模型/推理/预处理路径）；真实 ORT 部分使用仓库内 `ort/testdata/tiny_add.onnx` fixture 验证真实 session 张量创建与缓存反序列化。

`tools/vlm_m5/out/phase10_sha256sums.txt` 另行生成并已执行 `sha256sum -c` 全量 OK（LF 清单）。

## 5. 下一阶段及未实施任务

本轮关闭了 tokenizer 显式 API 拆分；下列任务**仍未实施**（按优先级）：

1. **真实标注数据集与能力签署（最高优先级，环境受限）**：中文 OCR、Referring、Counting、VQA/caption、mask/alpha 分割与抠图；依据真实计数/空目标数据重评 `RejectWholeImageBoxes`；计数拒识/重试策略；分割/抠图正式签署。当前 manifest `vlm.capabilities.tasks` 仍为 `detection/segmentation/ocr`。
2. **Qwen3-VL-4B 全链路（阻塞：本环境无 4B ONNX 导出）**：ONNX/manifest 导出、L1–L5 校验、Go CUDA strict-EP golden、VQA/caption 验收。
3. **高分辨率与多模态边界**：1280×1280+ 仍因 12 GiB 显存 OOM（chunked prefill 不降低 vision encoder 峰值；1216×1216 峰值 11942 MiB）；多图/视频需 vision encoder 峰值优化或新的显式 safety envelope + manifest 声明，并在实现后更新能力签署与运行时预检。
4. **CUDA 量化复评**：QDQ/静态 INT8 或 CUDA MatMulNBits，在 2B/4B 上做任务指标对比与 manifest 变体签署（FP16 为 GPU 主线，INT8/INT4 为候选且保留回退路径）。
5. **正式任务 API 与 manifest 签署**：`TaskCount→count_box` 入口别名已有且 `BuildPrompt` 保持官方白名单；point/referring/counting 正式方法、结果 schema、`count_box` 签署需数据集/能力证据后再开放。
6. **评测工程化剩余项**：
   - llama.cpp 同配置参考基线（当前仓库无 `llama-cli`/`*.gguf`，阻塞）；
   - 预处理字节级严格一致（可选；Phase 9 已复跑审计并建立容差门禁，不阻塞）；
   - R12 profiling/EP 分配统计：M4 证据已存在（`doc/vlm_m4_report.md`、`m4_profiling_fp16.*`、`m4_profiling_limits_fp16.json`），剩余仅为文档汇总/链接整理；
   - ORT 多版本 DLL 矩阵：`./ort` 已确认在 `../lib/` 5 个 DLL（1.28.0、1.30.0、1.31.1、1.32.0-cuda12、1.32.0-cuda13）通过侦察，但尚未纳入正式验证日志，也未扩展到 VLM 级真实模型回归；
   - 磁盘清理：`../_vlm_m1/contract_v1_backup/`、`../_vlm_m1/kv_scatter_backup/`、`../_vlm_m0/wheels`、`../_vlm_m1/debug_graphs` / `debug_graphs_fp16` 等历史临时目录未删除。
7. **可选健壮性/平台扩展**：跨平台运行时兼容（manifest `runtime_compat.platforms` 仅 `windows-x64`）；`SessionOptions.ANEConversionHint` 非 Apple 平台覆盖/验证；`doc/todo.md` 提到的各模型预处理重复清理（`edgecrafter/utils.go` 旧 `imagenetMeans/Stds` 死代码、`ltdetr` 归一化多路径统一等）；`vision/preprocess.go` 公共预处理文件已存在并有测试，无需重复立项抽取。
8. **仓库遗留 TODO 项**：`doc/todo.md` 第 2 项 `MaskThreshold` 迁入 `ModelConfig`（8 个层级 / 9 个文件：`internal/config/config.go`、`internal/inference/models/yolo26.go`、`internal/api/handler_types.go`、`internal/api/model_handler.go`、`internal/store/model/model.go`、`internal/store/common/repository.go`、`internal/store/sqlite/migrate.go`、`internal/store/postgres/migrate.go`、`internal/inference/scanner.go`）仍未实施。

## 6. 约束遵守

- 未修改 `vendor/`、第三方 `include/` C 头文件、内置字体、模型、ONNX、权重、manifest、tokenizer JSON 或历史 VLM 报告正文；新增文档 UTF-8，历史文档按原 CRLF/LF 风格追加。
- 未破坏 `vision/vlm/eval` 纯 Go、`vision/wevisone` 不导入 `vision/qwen3vl`、`ort` 零 CGO 约束。
- 工作区未残留测试生成的 `.token_cache/`（测试使用 `t.TempDir()` + `t.Chdir`）。
- 未创建 git commit；工作区改动保持未提交状态。

## 7. Phase 11 状态注记（2026-12-29）

- 关闭本报告 §5 第 6 项中的 **ORT 多版本 DLL 矩阵正式化 + VLM 级兼容回归**：新增 `tools/vlm_m5/11_ort_dll_matrix.py`、`tools/vlm_m5/ortprobe`、`tools/vlm_m5/ortmatrixcheck` 与 `vision/vlm/runtime_compat_real_test.go`；5 个 DLL（1.28.0/1.30.0/1.31.1/1.32.0-cuda12/1.32.0-cuda13）全部通过 `./ort`，旧版本被真实 manifest 的 `min_ort_version=1.32.0` 门禁拒绝，两个 1.32.0 构建均通过真实 fp16 CPU-only golden。
- 更正本报告 §5 第 6 项的旧侦察结论：完整 `./ort` 此前在旧 DLL 上并非全部通过，`ort/ort_api_test.go` 有 4 个测试硬编码 1.32 API 断言；Phase 11 已改为版本感知并通过矩阵认证。历史正文保留不改，以本注记和 Phase 11 报告为准。
- 仍未实施项保持：`doc/todo.md` 第 2 项 `MaskThreshold` 迁入 `ModelConfig`、数据集能力签署、4B、高分辨率/多模态、量化复评、R12 文档汇总、磁盘清理、跨平台/ANE 项。最新清单以 `doc/vlm_phase11_ort_dll_compatibility_matrix_report.md` §5 为准。
