# Phase 8：artifact validation report provenance 门禁报告

- 日期：2026-12-29
- 状态：**已完成**（代码、测试、CI 门禁接入、ADR、验证日志、校验清单全部落地）
- 范围：`vision/vlm/eval`、`tools/vlm_m5/reportcheck`、CI workflow、文档/ADR
- 关联：设计 §4.5.2 / §6.4；ADR 0009；`doc/vlm_m1_report.md` §12；`doc/vlm_phase7_capability_validation_report.md` §7

## 1. 本轮结论

关闭了 Phase 7 §5 之后剩余的**报告契约缺口**：设计 §4.5.2 要求的 artifact validation report provenance 字段与跨字段一致性，之前只有 Python `08_verify_artifact.py`（依赖模型目录/导出记录）能完整检查，纯 Go `reportcheck` 只识别三类评测报告 schema，且在默认 `-require-envelope=true` 下会把没有 eval 封套的 7 份模型校验报告判为缺失封套。

本轮完成后：

- `eval.ValidateReport` / `reportcheck` 可**纯 Go、离线**校验 7 份模型 artifact validation report（6 份 M1 L1–L5 + 1 份 M6 mask decoder），无需 eval 封套、模型权重或 ORT DLL。
- 校验覆盖设计 §4.5.2 必需字段：exporter 版本、git commit、模型 revision/哈希、tokenizer/processor/source file 哈希、ORT 版本、EP、精度/reference、输入样例 ID、随机种子、阈值版本、`pass=true`。
- 增加跨字段一致性与 summary 一致性 fail-closed 检查；矛盾、缺失、伪造哈希、`pass=false` 均拒绝。
- 本地与有 artifact 的环境可通过 `reportcheck` 直接校验；CI 增加条件步骤，模型目录不存在时显式跳过而不失败；`reportcheck` 集成测试在模型目录缺失时 `t.Skip`，纯 Go fixture 测试始终运行。
- 未修改模型、ONNX 图、权重、manifest、历史校验报告或推理代码；manifest SHA-256 保持 `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`，`graph_contract_version=3`。

## 2. 实施明细

| 文件 | 变更 | 说明 |
|---|---|---|
| `vision/vlm/eval/artifact_validation_report.go`（新） | 新增 artifact validation report 校验器 | 识别 `vlm_m1_validation` / `vlm_m6_mask_decoder_validation`；要求 `schema_version=1`；校验必需 provenance 字段与格式、哈希交叉一致、model revision、精度/variant、阈值版本、ORT env、样例 ID、seed、`pass=true`；M1 L1/L2、L3/L4、L5 与 M6 cases/summary 一致性；未知 `report_type`、混入 eval 封套字段 fail-closed |
| `vision/vlm/eval/report_validate.go` | 扩展 `ValidateReport` 分发与 `ReportValidation` | 有 `report_type` 的文档先进入 artifact 校验分支；新增 `ReportType`/`Levels`/`Precision`/`Samples`/`Pass` 摘要字段；评测报告既有行为与 `-require-envelope` 语义不变 |
| `vision/vlm/eval/artifact_validation_report_test.go`（新） | 纯 Go 单测 | 覆盖 4 种合法报告形态（M1 L1-L2/L3-L4/L5、M6）、42 个 provenance fail-closed 变异用例、16 个 summary 矛盾用例 |
| `tools/vlm_m5/reportcheck/main.go` | 支持 artifact 报告输出与归档元数据 | 默认严格模式即可校验 artifact 报告；不计入 `legacy_without_envelope`；新增 `artifact_validation_reports` 计数；artifact 报告 stdout 输出 `type/levels/precision/samples/pass`；archive manifest 记录对应字段 |
| `tools/vlm_m5/reportcheck/main_test.go` | 真实报告校验/归档/篡改用例 | 校验 7 份模型报告（默认严格模式）、归档字段、篡改 `pass=false` 拒绝；模型目录缺失时跳过真实报告集成测试 |
| `.github/workflows/ci.yml` | CI 条件门禁 | 当 `models/vlm/wevisone-vl-2b-onnx` 存在时运行 `reportcheck models/vlm/wevisone-vl-2b-onnx/validation-report-*.json`；不存在时输出跳过说明；不依赖 ORT DLL/GPU |
| `doc/adr/0009-artifact-report-provenance-gate.md`（新） | ADR | 固化报告类型识别、provenance 门禁、summary 一致性、`pass=true` 严格性与不替代 Python artifact 门禁的边界 |
| `doc/adr/README.md`（CRLF） | 新增 ADR 0009 行 | 与现有表格格式一致 |
| `doc/vlm_inference_design.md`（CRLF） | §4.5.2 / §6.4 状态注记 | 标注纯 Go 报告门禁已接入，历史正文保留 |
| `doc/vlm_m1_report.md`（CRLF） | 追加 §12 Phase 8 报告门禁补记 | 说明 7 份校验报告已纳入纯 Go §4.5.2 门禁，历史 manifest/报告 SHA 保持原文 |
| `doc/vlm_phase7_capability_validation_report.md`（LF） | 追加 §7 Phase 8 状态注记 | 更新任务状态并保留 Phase 7 历史结论与未实施清单 |

## 3. 验证记录

### 3.1 纯 Go / 静态检查 / 报告门禁 / 发布门禁（`tools/vlm_m5/out/phase8_validation.log`）

全部命令 `exit_code=0`：

- `gofmt -l ort vision/vlm vision/wevisone tools/vlm_m5/reportcheck tools/vlm_m6/eval_masks` → 空输出。
- `CGO_ENABLED=0 go test -count=1 ./vision/vlm/... ./vision/wevisone ./vision/qwen3vl ./tools/vlm_m5/... ./tools/vlm_m6/eval_masks/... ./ort` → 所有包 `ok`。
- `RAVEN_ORT_LIB_PATH=.../onnxruntime-win-x64-gpu_cuda13-1.32.0/lib/onnxruntime.dll CGO_ENABLED=0 go test -count=1 ./ort` → `ok 3.670s`。
- `CGO_ENABLED=0 go vet ./...` → 通过。
- `CGO_ENABLED=0 go build ./...` → 通过。
- `golangci-lint run ./vision/... ./ort ./tools/vlm_m5/... ./tools/vlm_m6/eval_masks/...` → `0 issues.`。
- CI workflow YAML 解析（`yaml.safe_load`）→ `ci.yml parsed OK`（步骤内容为条件执行）。
- `reportcheck` 默认严格模式一次校验 10 份报告：3 份 enveloped 评测报告 + 7 份 artifact validation report → `validated 10 report(s): passed=10 failed=0 legacy_without_envelope=0 artifact_validation_reports=7 require_envelope=true`；7 份 artifact 报告均输出 `type/levels/precision/samples/pass=true`。
- `reportcheck -require-envelope=false -archive-dir <tmp> tools/vlm_m5/out/m5_capability.json` → `validated 1 report(s): passed=1 failed=0 legacy_without_envelope=1 artifact_validation_reports=0 require_envelope=false` 并归档，临时目录已删除。
- `python tools/vlm_m1/08_verify_artifact.py` → `pass=true`，`declared_files=29`，7 份校验报告全部 `pass=true`，`errors=[]`，manifest SHA `671924b9…`（未修改）。
- manifest 哈希复核：`671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188 *models/vlm/wevisone-vl-2b-onnx/manifest.json`，`graph_contract_version = 3`。

### 3.2 测试覆盖说明

- 新增 eval 单测不依赖模型目录/DLL：合法样例 4 组 × 2 种 `RequireEnvelope` 模式；provenance 缺失/格式错误/哈希不一致/封套混用等 42 组；M1/M6 summary 矛盾 16 组。
- `reportcheck` 集成测试验证真实 7 份模型报告在默认严格模式下通过、归档 manifest 记录 artifact 元数据、篡改 `pass=false` 被拒绝；模型目录不存在时按约定 `t.Skip`，不会在无 artifact 的 CI 上误报失败。
- 本轮未运行真实 CUDA golden/mask golden 回归：未改动推理、ORT 绑定、tokenizer/preprocess/mask 逻辑或模型制品；真实模型回归结论沿用 Phase 7 日志与校验和。

### 3.3 文件校验清单

`tools/vlm_m5/out/phase8_sha256sums.txt`（LF 换行，`sha256sum -c` 全量通过）。

## 4. 决策与边界

- **严格 fail-closed**：artifact validation report 作为发布证据，`pass=false`、缺少必需 provenance、哈希/版本自相矛盾、summary 与 `pass` 矛盾均拒绝；若未来需要归档失败报告，应另增显式 allow-failed 模式。
- **与 Python 门禁互补**：Go 门禁校验报告 JSON 契约与跨字段一致性；Python `08_verify_artifact.py` 继续校验 manifest、graph/export record、声明文件哈希/大小、source file 等 artifact 物化证据。
- **不伪造离线证据**：离线 Go 门禁只证明报告字段完整且自洽，不替代真实模型验证；真实模型的 L1–L5 数值、golden、GPU/CUDA 结果仍以实际运行日志与模型目录报告为准。
- **CI 条件执行**：模型目录属于大体积 artifact，不在普通源码 CI checkout 中；条件步骤确保有 artifact 时自动门禁，无 artifact 时明确跳过并保留纯 Go fixture/单测覆盖。

## 5. 下一阶段及未实施任务

以下任务**仍未实施**（接续 Phase 7 §5；本轮仅关闭报告契约缺口，未关闭下列任何一项）：

1. **真实标注数据集与能力签署（最高优先级，环境受限）**：中文 OCR、Referring、Counting、VQA/caption、mask/alpha 分割与抠图；依据真实计数/空目标数据重评 `RejectWholeImageBoxes`；计数拒识/重试策略；分割/抠图正式签署。当前 manifest `vlm.capabilities.tasks` 仍为 `detection/segmentation/ocr`。
2. **Qwen3-VL-4B 全链路（阻塞：本环境无 4B ONNX 导出）**：ONNX/manifest 导出、L1–L5 校验、Go CUDA strict-EP golden、VQA/caption 验收。
3. **高分辨率与多模态边界**：1280x1280 及更大图仍因 12 GiB 显存 OOM（chunked prefill 不降低 vision encoder 峰值；1216x1216 峰值 11942 MiB）；多图、视频需要 vision encoder 峰值优化或新的显式 safety envelope + manifest 声明，并在实现后更新 `capabilities.video` 等签署与运行时预检。
4. **CUDA 量化复评**：QDQ/静态 INT8 或 CUDA MatMulNBits，在 2B/4B 上做任务指标对比与 manifest 变体签署（FP16 为 GPU 主线，INT8/INT4 为候选且须保留回退路径）。
5. **正式任务 API 与 manifest 签署**：`TaskCount→count_box` 入口别名已有且 `BuildPrompt` 保持官方白名单；point/referring/counting 的正式方法、结果 schema 与 manifest `count_box` 等仍需能力签署后再开放。
6. **评测工程化剩余项**：
   - llama.cpp 同配置参考基线（当前仓库无 `llama-cli`/`*.gguf`，阻塞）；
   - 预处理与 OpenCV 字节级 parity：`tools/vlm_m5/03_preprocess_parity.py` 的前置条件已确认可用（系统 Python 3.10.11 + cv2 5.0.0，bench200 路径存在），`m5_preprocess_parity.json` 已有历史输出，但本轮未重跑/未复核差异与签署；
   - R12 profiling/EP 分配统计：M4 证据已存在（`doc/vlm_m4_report.md`、`m4_profiling_fp16.json/log`、`m4_profiling_limits_fp16.json`），剩余仅为文档汇总/链接整理，不重新实现 profiling；
   - ORT 多版本 DLL 矩阵：侦察已确认 `./ort` 在 `../lib/` 的 5 个 DLL（1.28.0、1.30.0、1.31.1、1.32.0-cuda12、1.32.0-cuda13）上通过，但尚未纳入正式验证日志，也未扩展到 VLM 级真实模型回归；
   - 磁盘清理：`../_vlm_m1/contract_v1_backup/`、`../_vlm_m1/kv_scatter_backup/`、`../_vlm_m0/wheels`、`../_vlm_m1/debug_graphs` / `debug_graphs_fp16` 等历史临时目录未删除。
7. **可选健壮性/平台扩展**：跨平台运行时兼容（manifest `runtime_compat.platforms` 仅 `windows-x64`）；`SessionOptions.ANEConversionHint` 在非 Apple 平台的覆盖/验证；核心公共预处理抽取（`doc/implementation_plan.md` 中 `vision/preprocess.go`，尚未立项）。
8. **仓库遗留 TODO 项**：`doc/todo.md` 中的 tokenizer `AcquireOrPlaceholder`/`LoadCachedOnly` 拆分与 `MaskThreshold` 迁入 `ModelConfig`（8 个文件）仍未实施。

## 6. 约束遵守

- `vision/vlm/eval` 保持纯 Go，不导入 `vision/vlm` 或 ORT；`vision/wevisone` 生产代码未导入 `vision/qwen3vl`；`ort` 保持零 CGO（`CGO_ENABLED=0`）。
- 未修改 `vendor/`、第三方 `include/` C 头文件、内置字体、模型/ONNX/权重、manifest、历史报告正文或 `m1_golden.json`；新增文档为 UTF-8，历史文档仅按原换行风格追加状态注记。
- 校验清单 `tools/vlm_m5/out/phase8_sha256sums.txt` 使用 LF 换行；验证日志 `phase8_validation.log` 已归一化为 LF。
- 未创建 git commit；工作区改动保持未提交状态。

## 7. Phase 9 状态注记（2026-12-29）

- Phase 9 已复跑并审计 `tools/vlm_m5/03_preprocess_parity.py` 与 `m5_preprocess_parity.json`（4 样本输出字节一致，SHA-256 `92e1e431…`；全链路 `mean_abs=3.331418 ≤ 4.0`、`min_cosine=0.998698 ≥ 0.995`），并新增纯 Go `tools/vlm_m5/preprocesscheck` 报告门禁与 CI 步骤（ADR 0010、`doc/vlm_phase9_preprocessing_parity_gate_report.md`）。
- 因此 §5 第 6 项中的“预处理与 OpenCV parity 未重跑/未复核”已关闭；但“字节级严格一致”仍未实施（保留已声明容差与残差说明）。其余未实施任务不变，最新清单以 Phase 9 报告 §5 为准。
