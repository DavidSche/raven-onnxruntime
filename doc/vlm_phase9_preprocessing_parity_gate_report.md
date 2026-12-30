# Phase 9：预处理 parity 审计与报告门禁报告

- 日期：2026-12-29
- 状态：**已完成**（OpenCV 对拍复跑复核、纯 Go 报告门禁、单元测试、CI 接入、ADR、文档状态注记、验证日志与校验清单全部落地）
- 范围：`tools/vlm_m5/preprocesscheck`、CI workflow、M5 预处理 parity 产物与文档
- 关联：设计 §6.2 / §6.3；ADR 0010；`doc/vlm_m5_report.md` §4.7 / §10；`doc/vlm_phase8_artifact_report_provenance_gate_report.md` §7

## 1. 本轮结论

关闭 Phase 8 §5 第 6 项中的**预处理 parity 未复跑/未复核、无机器门禁**缺口（对应 Phase 8 清单“评测工程化剩余项”）：

- 使用系统 Python 3.10.11 + OpenCV 5.0.0 在现环境重新运行 `tools/vlm_m5/03_preprocess_parity.py`（输出到临时路径，不改写历史产物）；4 个样本生成结果与既有 `tools/vlm_m5/out/m5_preprocess_parity.json` **字节一致**，SHA-256 仍为 `92e1e431e0dafe0707fda4a6e801edf87f8d63081426bc008fe38fb5446f87d2`。
- 复核结果：4/4 样本输出尺寸一致；隔离的面积缩放差异 `max_abs ≤ 1` 码值；全链路 `full_pipeline` 最大 `mean_abs=3.331418`、最小 `cosine=0.998698`，满足已声明容差 `mean_abs ≤ 4.0` 且 `cosine ≥ 0.995`；残差主要来自 Go 标准库与 OpenCV 的 JPEG 编解码差异，仍非逐字节一致。
- 新增纯 Go CLI `tools/vlm_m5/preprocesscheck`：不依赖 Python/OpenCV/数据集，校验报告 schema/provenance、case 指标范围与尺寸/哈希、summary 必须由 cases 派生、`go_pipeline_changed=false`、`tolerance_declared=true`，并强制全链路容差；任何篡改、矛盾、缺失或超差 fail-closed。
- CI 增加纯 Go 步骤校验 `tools/vlm_m5/out/m5_preprocess_parity.json`。
- 未修改生产预处理管线、模型、ONNX、权重、manifest、tokenizer、推理逻辑或历史报告正文；无真实 CUDA 重跑需求（本轮不涉及推理/模型路径）。

## 2. 实施明细

| 文件 | 变更 | 说明 |
|---|---|---|
| `tools/vlm_m5/preprocesscheck/main.go`（新） | 新增预处理 parity 报告门禁 CLI | 校验 `m5-preprocess-parity-v1` 必需字段与范围；`input_sha256` 64 位小写 hex；`resized`/输出尺寸与 `max_width` 一致；summary 的 `max_abs`/`mean_abs`/`rmse`/`min_cosine` 必须由 cases 重算一致；拒绝 `go_pipeline_changed=true`、`tolerance_declared=false`、缺失 rationale/suggested_tolerance；默认容差 `mean_abs<=4.0`、`min_cosine>=0.995`，支持 `-max-mean-abs`/`-min-cosine` 显式覆盖；退出码 0 通过 / 1 校验失败 / 2 用法或参数错误 |
| `tools/vlm_m5/preprocesscheck/main_test.go`（新） | 纯 Go 单测 | 合法报告通过；27 组报告变异（schema/tool/helper/reference/尺寸/摘要字段/容差/cases/sha/resized/指标范围等）拒绝；malformed JSON 与缺失文件；用法/flag 校验；多报告 passed/failed 计数；窄容差覆盖；cosine 浮点 `1e-9` 余量边界 |
| `.github/workflows/ci.yml` | CI 接入 | VLM 纯 Go 测试后运行 `go run ./tools/vlm_m5/preprocesscheck tools/vlm_m5/out/m5_preprocess_parity.json`，无需 Python/OpenCV/数据集 |
| `doc/adr/0010-preprocessing-parity-report-gate.md`（新） | ADR | 固化报告门禁决策、容差、floating tolerance 边界与“不替代真实 OpenCV 对拍/不证明字节级一致”的边界 |
| `doc/adr/README.md`（CRLF） | 新增 ADR 0010 行 | 保持现有表格与 CRLF 风格 |
| `doc/vlm_m5_report.md`（CRLF） | 追加 §10 Phase 9 状态注记 | 记录复跑结果、门禁与状态更新；§1–§9 历史正文保持原文 |
| `doc/vlm_phase8_artifact_report_provenance_gate_report.md`（LF） | 追加 §7 Phase 9 状态注记 | 标记 §5 第 6 项预处理审计/门禁部分已关闭，其余未实施项不变 |

## 3. 复跑审计结果

### 3.1 环境与命令

- 系统 Python `3.10.11`，OpenCV `5.0.0`，bench 数据路径 `D:/D6-45/20260704_D6_0405-yolo-split/bench200` 可用。
- 复跑命令（输出到临时目录，随后删除）：`python tools/vlm_m5/03_preprocess_parity.py --out <temp>/parity.json`。
- 产物与既有历史报告 JSON 完全相等，SHA-256 均为 `92e1e431e0dafe0707fda4a6e801edf87f8d63081426bc008fe38fb5446f87d2`。

### 3.2 汇总指标（历史产物 = 本次复跑）

| 阶段 | max_abs | mean_abs | rmse | min_cosine |
|---|---:|---:|---:|---:|
| decode | 46 | 0.520872 | 1.236942 | 0.999952 |
| resize_isolated | 1 | 0.000354 | 0.018819 | 0.99999999 |
| resize_full_input | 21 | 0.341450 | 0.723957 | 0.999983 |
| jpeg_isolated | 96 | 3.331323 | 7.478222 | 0.99869806 |
| full_pipeline | 96 | 3.331418 | 7.478297 | 0.99869804 |

全链路 4 样本：

| 样本 | 输入 → 输出 | full mean_abs | full cosine |
|---|---|---:|---:|
| `bench200/04-H01-01-000004.jpeg` | 1920×1088 → 1280×725 | 1.428950 | 0.999816 |
| `bench200/04-H01-01_20260209141753619_1_1.jpg` | 2560×1440 → 1280×720 | 1.176947 | 0.999835 |
| `m1/wide_2obj_640x320.png` | 640×320 → 640×320 | 0.629992 | 0.999938 |
| `synthetic/1921x1081.png` | 1921×1081 → 1280×720 | 3.331418 | 0.998698 |

结论：通过已声明容差 `full mean_abs ≤ 4.0` 且 `full cosine ≥ 0.995`；无尺寸漂移；无新增回归。仍保留 Go 标准库 JPEG 与 OpenCV 编解码的残差，不宣称字节一致。

## 4. 验证记录

核心验证命令记录于 `tools/vlm_m5/out/phase9_validation.log`，所有步骤 `exit_code=0`：

- `gofmt -l` 检查改动 Go 树空输出。
- `CGO_ENABLED=0 go test -count=1 ./vision/vlm/... ./vision/wevisone ./vision/qwen3vl ./tools/vlm_m5/... ./tools/vlm_m6/eval_masks/... ./ort` 全部通过（含新增 `tools/vlm_m5/preprocesscheck`）。
- 真实 ORT DLL（CUDA13 1.32.0）`CGO_ENABLED=0 go test -count=1 ./ort` 通过。
- `CGO_ENABLED=0 go vet ./...`、`CGO_ENABLED=0 go build ./...` 通过。
- `golangci-lint run ./vision/... ./ort ./tools/vlm_m5/... ./tools/vlm_m6/eval_masks/...` → `0 issues.`。
- CI workflow YAML `yaml.safe_load` 解析通过。
- `preprocesscheck tools/vlm_m5/out/m5_preprocess_parity.json` → `OK`，`full_mean_abs=3.331418`、`full_min_cosine=0.998698`，`passed=1 failed=0`。
- `reportcheck` 回归（3 份评测报告 + 7 份 artifact validation report）仍 `passed=10 failed=0 artifact_validation_reports=7`。
- `python tools/vlm_m1/08_verify_artifact.py` 仍 `pass=true`、`errors=[]`，manifest SHA 保持 `671924b9…`。
- Python/OpenCV 复跑脚本成功，临时输出与历史产物哈希一致 `92e1e431…`，临时目录已删除。

`tools/vlm_m5/out/phase9_sha256sums.txt` 另行生成并已执行 `sha256sum -c` 全量 OK（LF 清单）。

## 5. 下一阶段及未实施任务

本轮关闭了预处理 parity 复跑/复核与门禁，下列任务**仍未实施**（保持 Phase 8 结论；下一阶段按优先级排序）：

1. **真实标注数据集与能力签署（最高优先级，环境受限）**：中文 OCR、Referring、Counting、VQA/caption、mask/alpha 分割与抠图；依据真实计数/空目标数据重评 `RejectWholeImageBoxes`；计数拒识/重试策略；分割/抠图正式签署。当前 manifest `vlm.capabilities.tasks` 仍为 `detection/segmentation/ocr`。
2. **Qwen3-VL-4B 全链路（阻塞：本环境无 4B ONNX 导出）**：ONNX/manifest 导出、L1–L5 校验、Go CUDA strict-EP golden、VQA/caption 验收。
3. **高分辨率与多模态边界**：1280×1280+ 仍因 12 GiB 显存 OOM（chunked prefill 不降低 vision encoder 峰值；1216×1216 峰值 11942 MiB）；多图/视频需 vision encoder 峰值优化或新的显式 safety envelope + manifest 声明，并在实现后更新 `capabilities.video` 等签署与运行时预检。
4. **CUDA 量化复评**：QDQ/静态 INT8 或 CUDA MatMulNBits，在 2B/4B 上做任务指标对比与 manifest 变体签署（FP16 为 GPU 主线，INT8/INT4 为候选且保留回退路径）。
5. **正式任务 API 与 manifest 签署**：`TaskCount→count_box` 入口别名已有且 `BuildPrompt` 保持官方白名单；point/referring/counting 正式方法、结果 schema、`count_box` 签署需数据集/能力证据后再开放。
6. **评测工程化剩余项**：
   - llama.cpp 同配置参考基线（当前仓库无 `llama-cli`/`*.gguf`，阻塞）；
   - 预处理字节级严格一致（可选，仅在上游要求时引入兼容 JPEG 编解码或复用参考编码产物；当前已复跑审计并建立容差门禁，不阻塞）；
   - R12 profiling/EP 分配统计：M4 证据已存在（`doc/vlm_m4_report.md`、`m4_profiling_fp16.*`、`m4_profiling_limits_fp16.json`），剩余仅为文档汇总/链接整理；
   - ORT 多版本 DLL 矩阵：`./ort` 已确认在 `../lib/` 5 个 DLL（1.28.0、1.30.0、1.31.1、1.32.0-cuda12、1.32.0-cuda13）通过侦察，但尚未纳入正式验证日志，也未扩展到 VLM 级真实模型回归；
   - 磁盘清理：`../_vlm_m1/contract_v1_backup/`、`../_vlm_m1/kv_scatter_backup/`、`../_vlm_m0/wheels`、`../_vlm_m1/debug_graphs` / `debug_graphs_fp16` 等历史临时目录未删除。
7. **可选健壮性/平台扩展**：跨平台运行时兼容（manifest `runtime_compat.platforms` 仅 `windows-x64`）；`SessionOptions.ANEConversionHint` 非 Apple 平台覆盖/验证；`doc/todo.md` 提到的各模型预处理重复清理（`edgecrafter/utils.go` 旧 `imagenetMeans/Stds` 死代码、`ltdetr` 归一化多路径统一等）；`vision/preprocess.go` 公共预处理文件已存在并有测试，无需重复立项抽取。
8. **仓库遗留 TODO 项**：`doc/todo.md` 中的 tokenizer `AcquireOrPlaceholder`/`LoadCachedOnly` 显式 API 拆分与 `MaskThreshold` 迁入 `ModelConfig`（8 个文件）仍未实施。

## 6. 约束遵守

- 纯 Go 门禁位于 `tools/vlm_m5/preprocesscheck`，不导入 `vision/vlm` 或 ORT，`CGO_ENABLED=0` 可运行；`vision/vlm/eval`、`vision/wevisone`、`ort` 约束未被破坏。
- 未修改 `vendor/`、第三方 `include/` C 头文件、内置字体、模型/ONNX/权重、manifest、历史报告正文；新增文档 UTF-8，历史文档按原 CRLF/LF 风格追加。
- `tools/vlm_m5/out/m5_preprocess_parity.json` 历史产物未改写，复跑输出写入临时目录后删除；验证日志与校验清单为 LF。
- 未创建 git commit；工作区改动保持未提交状态。

## 7. Phase 10 状态注记（2026-12-29）

- Phase 10 已完成 `vision/tokenizer` 显式 fallback API 拆分：新增 `AcquireOrPlaceholder`/`LoadCachedOnly`，保留 `Acquire`/`LoadCached` 兼容包装，GroundingDINO/GroundedSAM2 调用点迁移，并新增纯 Go 与真实 ORT 测试（ADR 0011、`doc/vlm_phase10_tokenizer_explicit_api_report.md`）。
- 因此 §5 第 8 项中的“tokenizer `AcquireOrPlaceholder`/`LoadCachedOnly` 显式 API 拆分”已关闭；同项中的 `MaskThreshold` 迁入 `ModelConfig` 仍未实施。其余未实施任务不变，最新清单以 Phase 10 报告 §5 为准。
