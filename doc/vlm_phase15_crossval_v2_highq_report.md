# Phase 15：跨模型对照 v2（显式 mask 分块/线程与 ship 高 Q 实测）实施报告

- 日期：2026-12-29
- 范围：新增 `tools/vlm_m15/internal/crossval`（schema `m15-vlm-crossval-v2`）、`tools/vlm_m15/crossval` runner、`tools/vlm_m15/crossvalcheck` 纯 Go 门禁；规范证据 `tools/vlm_m5/out/phase15_crossval.json`；运行日志 `tools/vlm_m5/out/phase15_run.log`；验证日志 `tools/vlm_m5/out/phase15_validation.log`；ADR 0016；CI v2 门禁步骤
- 前置：Phase 14（ADR 0015）mask decoder 查询分块与独立线程库能力；Phase 13（ADR 0014）v1 对照工具链与历史报告

## 1. 背景与目标确认

Phase 14 解决了 `vision/vlm` 库层 Q>8 的 mask decoder 内存根因（查询分块 + 图像特征复用）并验证了 Q=9 的 `[8,1]` 分块，但 Phase 13 对照工具 v1 仍然：

- 固定 `protocol.max_mask_boxes=8`，导致 `examples/ship.jpg`（49 个 `<OBJ>` 查询）直接 skip，0 mask；
- 没有在协议中显式写入 `MaskDecodeChunkSize`/`MaskDecodeThreads`；
- 没有记录每条样本实际送入解码的查询数或 mask decoder 耗时，无法量化高 Q 成本。

本阶段目标（Phase 14 报告 §5 第 1 项）：新增版本化 crossval v2 工具链，显式配置并记录 mask 分块/线程，放开安全阀以真实重跑 `ship.jpg` 49 框 mask 解码与耗时，同时不追溯改写 Phase 13 v1 报告、门禁语义与历史证据。

## 2. 实施内容

### 2.1 版本化共享 schema（`tools/vlm_m15/internal/crossval`）

- `SchemaVersion = "m15-vlm-crossval-v2"`，`ToolName = "tools/vlm_m15/crossval"`；包只依赖标准库与 `vision/vlm/eval`（`go list` 仅 `math`、`sort`、`vision/vlm/eval`），不导入 `vision/vlm`/ORT。
- `DefaultMaxMaskBoxes` 从 v1 的 8 改为 **64**，定位为显式安全阀而非解码器上限（49 框在评估范围内，超过 64 才 fail-closed skip）。
- 新增 `DefaultMaskDecodeChunkSize=8`、`DefaultMaskDecodeThreads=8`。
- `Protocol` 新增 `mask_decode_chunk_size`、`mask_decode_threads`；`Record` 新增 `vlm_mask_queries`、`vlm_mask_decode_ms`。其余 report envelope、数据集 provenance、baseline、semantics、summary 结构与重算逻辑继承 v1。
- Phase 13 的 `tools/vlm_m13/**` 文件未做任何修改，v1 schema/报告/门禁语义保持原样。

### 2.2 runner（`tools/vlm_m15/crossval`）

- 新增 CLI：`-max-mask-boxes`（默认 64，>0）、`-mask-chunk-size`（默认 8，>0）、`-mask-threads`（默认 8，>=0，0 表示继承 `NumThreads`）；由 `validateMaskOptions` 启动前校验，非法值 exit 2。
- 将 chunk/threads 显式写入 `vlm.Config.MaskDecodeChunkSize`/`MaskDecodeThreads` 并写入报告 `protocol`；输出默认路径 `tools/vlm_m5/out/phase15_crossval.json`。
- 对每条记录记录 `min(len(boxes), len(hiddens))` 为 `vlm_mask_queries`；仅在 `queries > max_mask_boxes` 时跳过 `DecodeMasks` 并写 `vlm_mask_skip_reason`；未跳过时计时 `DecodeMasks` 写入 `vlm_mask_decode_ms`（毫秒，round3）。`DecodeMasks` 仍经官方任务层组件与 `ParseTaskItems`/`ParseSegBoxes` 之后调用，不经过 `RunTask`，不改变 VLM 框统计。
- 报告 `notes` 明确记录分块自注意力边界语义、`MaskDecodeChunkSize`、`MaskDecodeThreads`、`max_mask_boxes` 安全阀与 `vlm_mask_queries`/`vlm_mask_decode_ms` 口径。

### 2.3 纯 Go 门禁（`tools/vlm_m15/crossvalcheck`）

- 严格 JSON 解码、必填顶层字段、summary/baseline PRF/mask pair 重算、`-manifest` 绑定和退出码语义沿用 v2 新 schema；CI 接入条件步骤（报告不存在则跳过）。
- 新增 v2 协议校验：`max_mask_boxes > 0`、`mask_decode_chunk_size > 0`、`mask_decode_threads >= 0`；`notes` 必须包含 `max_mask_boxes`/`MaskDecodeChunkSize`/`MaskDecodeThreads` 说明。
- 新增记录校验：`0 <= vlm_mask_queries <= vlm_count`；`vlm_masks <= vlm_mask_queries`；`vlm_mask_decode_ms` 非负有限，有 mask 时必须 >0，queries=0 时所有 mask 字段与耗时必须为 0；skip 仅允许 `queries > max_mask_boxes` 且 masks/pairs/decode_ms 为空零；非 skip 必须 `queries <= max_mask_boxes`。
- 单元测试覆盖 v2 正例、high-Q 49 解码记录、超安全阀 skip 记录、mask 查询/耗时/skip 组合 mutation、协议字段 mutation、notes 语义 mutation；v1 门禁测试与 `phase13_crossval.json` 回归仍通过。

### 2.4 CI 与历史隔离

- `.github/workflows/ci.yml` 保留原有 `Validate cross-model comparison report`（v1）步骤，新增 `Validate cross-model comparison v2 report` 条件校验 `phase15_crossval.json`（存在 manifest 时绑定 SHA/graph contract/fp16 dtype）。
- 未修改 `tools/vlm_m13`、`phase13_crossval.json`、`phase13_validation.log`、ADR 0014 或 Phase 13 报告正文（仅追加后续状态注记）。

## 3. 真实高 Q 对照结果（2026-12-29）

环境：RTX 4070 Ti / ORT 1.32.0 CUDA13 DLL / `RAVEN_VLM_VARIANT=fp16` / `RAVEN_VLM_POLICY=require_gpu` / `RAVEN_VLM_SKIP_HASH=1` / `RAVEN_VLM_MODEL_DIR=models/vlm/wevisone-vl-2b-onnx`。runtime fingerprint：policy require_gpu、variant fp16、activation_dtype float16、vision cuda、embed cpu、decoder cuda、mask cpu（FP32 mask decoder 会话）、strict_ep true、cuda_initialized true、ORT 1.32.0。manifest SHA-256 `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`，graph contract 3。

运行命令（约 7m25.888s）：

```bash
go run ./tools/vlm_m15/crossval \
  -sibling-results "D:/workspace/rtsp-monitor-cline-autogit-sophon/results" \
  -sets examples,bench200 -limit 8 \
  -max-mask-boxes 64 -mask-chunk-size 8 -mask-threads 8 \
  -out tools/vlm_m5/out/phase15_crossval.json
```

报告：`tools/vlm_m5/out/phase15_crossval.json`（48,356 B，SHA-256 `60cca8df6d2a414b36f6b7c689d1d6b3d9d2b22486ad363bc7071614fecaf27a`，`generated_at=2026-12-29T15:16:04Z`）；协议：`max_mask_boxes=64`、`mask_decode_chunk_size=8`、`mask_decode_threads=8`、`task=segmentation`、`query=person`、`max_new_tokens=300`、mask eval threshold 0.5 / boundary 2 px / match IoU 0.5。

### 3.1 examples（3 图，无 GT；逐图 mask 解码记录）

| 文件 | VLM 框 | 查询数 | mask 数 | skip 原因 | mask 解码耗时 | 整条 VLM 请求 | 生成 token/结束原因 |
|---|---:|---:|---:|---|---:|---:|---|
| `person.jpg` | 2 | 2 | 2 | — | 14,629.173 ms | 15,706.252 ms | 17 / stop |
| `ship.jpg` | 49 | 49 | **49** | — | **324,084.788 ms**（5m24.085s） | 331,048.561 ms（5m31.049s） | 300 / max_new_tokens |
| `test.png` | 0 | 0 | 0 | — | 0 ms | 448.029 ms | 7 / stop |

examples 汇总：`images=3`、`errors=0`、`vlm_boxes=51`、`vlm_masks=51`、`yolo_boxes=1`、`yolo_masks=1`、`mask_pairs=1`、`vlm_truncated=1`；VLM-vs-YOLO 框 `P=0.019608 R=1 F1=0.038462`；mask 1 对 `mean IoU=0.695943`、`Dice=0.820715`、`MAE=0.067259`、`boundary F1=0.286193`。与 Phase 13 对比：`ship.jpg` 从“49 框、0 mask、skip”变为“49 框、49 mask、无 skip、真实解码 5m24s”；`examples` 的 `vlm_masks` 从 2 增至 51（新增 ship 的 49 个），`vlm_request_ms_p50` 因 ship 高 Q 从 7,823.256 ms 增至 15,706.252 ms。

**质量口径说明**：examples 只有 1 个 YOLO person 框，因此只有 1 对 VLM-YOLO 匹配 mask；`ship.jpg` 的 49 个 mask 没有 YOLO 匹配参考（其 49 个框计入 VLM-vs-YOLO 的 FP），故 49 mask 的真实意义是“Q=49 分块解码成功、无 OOM/错误、耗时实测”，**不是** ship mask 质量指标。ship 的幻觉框/300-token 截断问题仍未修复，继续列在后续任务。

### 3.2 bench200 确定性 8/200 子集（显式宽 1280/JPEG Q85 缩放，修订人工 GT）

- `images=8`、`resized_images=8`、`errors=0`；`vlm_boxes=10`、`vlm_masks=10`、`yolo_boxes=10`、`yolo_masks=10`、`mask_pairs=9`、`vlm_truncated=0`。
- VLM-vs-YOLO 框：`TP=9 FP=1 FN=1`，`P/R/F1=0.9/0.9/0.9`，`mean_iou=0.935811`。
- GT 框（11 框、1 空图）：VLM `TP=9 FP=1 FN=2`，`P=0.9 R=0.818182 F1=0.857143`，`mIoU=0.947925`，`count_mae=0.125`，`exact=0.875`，`false_alarm_imgs=0`；YOLO `TP=10 FP=0 FN=1`，`P=1 R=0.909091 F1=0.952381`，`mIoU=0.907317`，`count_mae=0.125`，`exact=0.875`，`false_alarm_imgs=0`。
- Mask 9 对：`mean_iou=0.909097`、`mean_dice=0.952236`、`mean_mae=0.0023`、`mean_boundary_f1=0.73838`；与 Phase 13 的对应质量指标一致。
- 耗时：`vlm_request_ms_p50=9,719.714 ms`（Phase 13 同子集为 `15,594.347 ms`，约降低 37.7%），`vlm_request_ms_p95=16,372.208 ms`；`preprocess_ms_p50=108.649 ms`，`yolo_request_ms_p50=379.64 ms`。该耗时变化与 Phase 15 显式 `mask_threads=8`（Phase 13 未设置独立线程，走默认单线程）一致；仅作观测记录，不替代专门的性能基准门禁。
- 证据边界：仍是 bench200 的确定性 8/200 子集（`evenly_spaced_sorted`），不可与全量 val602/bench200 兄弟基线直接对比；9 条只读兄弟 baseline 上下文与 Phase 13 相同，未重新执行。

## 4. 验证

完整命令/输出见 `tools/vlm_m5/out/phase15_validation.log`（16 个步骤，全部符合预期，`VALIDATION_FAIL=0`；行尾已规整为 LF（原日志中的 11 个 CR 已归一化））：

- `gofmt -l` 覆盖 `ort vision/vlm vision/wevisone vision/qwen3vl vision/tokenizer tools/vlm_m5 tools/vlm_m6/eval_masks tools/vlm_m13 tools/vlm_m15` 无输出；
- 纯 Go（`CGO_ENABLED=0`）测试：`go test -count=1 ./vision/vlm/... ./vision/wevisone ./vision/qwen3vl ./vision/tokenizer ./tools/vlm_m5/... ./tools/vlm_m6/eval_masks/... ./tools/vlm_m13/... ./tools/vlm_m15/... ./ort` 全部 `ok`；
- `go test -count=1 -v ./tools/vlm_m15/...`：**15 个顶层测试 / 124 个 RUN 全 PASS**，0 FAIL；
- v2 门禁（绑定 manifest）：`go run ./tools/vlm_m15/crossvalcheck -manifest models/vlm/wevisone-vl-2b-onnx/manifest.json tools/vlm_m5/out/phase15_crossval.json` 输出 `OK ... schema=m15-vlm-crossval-v2 datasets=2 baselines=9 manifest_sha256=671924b9...`、`passed=1 failed=0`；
- v2 门禁（自洽模式）通过；篡改 `schema_version` 的临时报告被拒绝且退出码非 0（脚本断言通过）；
- v1 回归：`go run ./tools/vlm_m13/crossvalcheck -manifest ... tools/vlm_m5/out/phase13_crossval.json` 仍通过，Phase 13 schema/门禁未被改写；
- `RAVEN_ORT_LIB_PATH=... go test -count=1 ./ort` 通过；`go test -run '^$' ./...`、`go vet ./...`、`go build ./...` 通过；
- `golangci-lint run ./vision/... ./ort ./tools/vlm_m5/... ./tools/vlm_m6/eval_masks/... ./tools/vlm_m13/... ./tools/vlm_m15/...` 输出 `0 issues.`；
- `ci.yml` YAML 解析通过，jobs 为 `lint/build/unit-test`，v1 与 v2 门禁步骤并存；
- manifest 哈希保持不变：`671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`，`graph_contract_version=3`；
- `go list -f '{{range .Imports}}{{println .}}{{end}}' ./tools/vlm_m15/internal/crossval | sort -u` 仅输出标准库 `math`/`sort` 与 `vision/vlm/eval`；
- 行尾检查：新增 ADR 0016/Phase 15 报告为 LF；既有 `doc/adr/README.md`、`doc/vlm_m5_report.md`、`doc/todo.md` 保持 CRLF；Phase 13/14 历史报告保持 LF；
- 校验清单 `tools/vlm_m5/out/phase15_sha256sums.txt`（LF，27 项，含 v1/v2 工具树与报告、CI、文档、manifest）`sha256sum -c` 全部 OK。

验证范围说明：本阶段只新增 v2 工具链/测试/文档/CI 与真实报告；未修改模型、ONNX 图、权重、manifest、tokenizer JSON、M6 golden、`vision/wevisone` 生产代码、`vision/vlm/eval` 或 `tools/vlm_m13` 既有文件。真实高 Q 运行只执行 `examples,bench200 -limit 8`，未执行全量数据或额外数据集；未把估算写成实测。

## 5. 下一阶段与未实施任务

（Phase 14 报告 §5 第 1 项 crossval v2 高 Q 已由本阶段关闭；以下为剩余项，按优先级排列）

1. **mask decoder 延迟/图优化**：CPU FP32 解码仍约 5–8 s/查询量级（本次 Q=49 实测 324.085 s ≈ 5.4 分钟）；评估降低 `cnn_image_size` 重导出、算子/内存优化、GPU 会话或 INT8/QDQ 量化。任何模型图/权重变更必须重新走 M6 golden/评测、更新 manifest 版本与 graph contract，并在 v2 对照中复测 mask 指标与耗时。
2. **全量修订 GT 对照**：使用 v2 工具跑完整 bench200（200）、extra402（402）、val602（602）；处理 extra402 越界 GT 框（x2=1920.84，需 GT 侧版本决策）；可选增加 YOLO class-0 标签与人工复核 GT 双口径视图。当前只有 bench200 8/200 子集，不能当作全量结果。
3. **真实标注数据集与能力签署（环境受限）**：中文 OCR、Referring、Counting、VQA/caption、mask/alpha 分割与抠图；依据真实计数/空目标数据重评 `RejectWholeImageBoxes`；计数拒识/重试策略；分割/抠图正式签署。当前 manifest `vlm.capabilities.tasks` 仍为 `detection/segmentation/ocr`，`ship.jpg` 49 幻觉框/300-token 截断仍未修复。
4. **Qwen3-VL-4B 全链路（阻塞：本环境无 4B ONNX 导出）**：ONNX/manifest 导出、L1–L5 校验、Go CUDA strict-EP golden、VQA/caption 验收。
5. **高分辨率与多模态边界**：1280×1280+ 被安全边界 1216×1216（`max_image_pixels=1478656`）在 vision 编码前拒绝，bench200/val602 依赖显式缩放到宽 1280；需要 vision encoder 峰值优化（1216×1216 peak GPU 11645 MiB）或新的显式 safety envelope + manifest 声明，并同步更新能力签署、运行时预检与基准报告；多图/视频同样依赖此优化与 manifest 声明。
6. **CUDA 量化复评**：QDQ/静态 INT8 或 CUDA MatMulNBits，在 2B/4B 上做任务指标对比与 manifest 变体签署（FP16 为 GPU 主线，INT8/INT4 为候选且保留回退路径）。
7. **正式任务 API 与 manifest 签署**：`TaskCount→count_box` 入口别名已有且 `BuildPrompt` 保持官方白名单；point/referring/counting 正式方法、结果 schema、`count_box` 签署需数据集/能力证据后再开放。
8. **评测工程化剩余项**：
   - llama.cpp 同配置参考基线（当前仓库无 `llama-cli`/`*.gguf`，阻塞）；
   - 预处理字节级严格一致（可选；Phase 9 已复跑审计并建立容差门禁，不阻塞）；
   - R12 profiling/EP 分配统计的文档汇总/链接整理（证据已记录）；
   - 磁盘清理：`../_vlm_m1/contract_v1_backup/`、`../_vlm_m1/kv_scatter_backup/`、`../_vlm_m0/wheels`、`../_vlm_m1/debug_graphs` / `debug_graphs_fp16` 等历史临时目录未删除；
   - 可选：把跨模型对照扩展到更多 YOLO 变体（yolo11/yolo26n/x）或额外分割模型，但必须复用同一 `crossval` schema/门禁并保持 GT/缩放口径一致。
9. **可选健壮性/平台扩展**：跨平台运行时兼容（manifest `runtime_compat.platforms` 仅 `windows-x64`）；`SessionOptions.ANEConversionHint` 非 Apple 平台覆盖/验证；跨 ORT DLL 构建（cuda12/cuda13）的 CUDA strict-EP golden 扩展（Phase 11 矩阵只覆盖 CPU-only fp16 正向与旧版本拒绝）；各模型预处理重复清理（`edgecrafter/utils.go` 旧 `imagenetMeans/Stds` 死代码、`ltdetr` 归一化多路径统一等）。
10. **仓库遗留 TODO 项**：`doc/todo.md` 第 2 项 `MaskThreshold` 迁入 `ModelConfig`（8 个层级 / 9 个文件：`internal/config/config.go`、`internal/inference/models/yolo26.go`、`internal/api/handler_types.go`、`internal/api/model_handler.go`、`internal/store/model/model.go`、`internal/store/common/repository.go`、`internal/store/sqlite/migrate.go`、`internal/store/postgres/migrate.go`、`internal/inference/scanner.go`）仍未实施（位于兄弟仓库 `../raven-go`）。
11. **代码评审遗留项（`doc/code_review_report.md`）**：`edgecrafter/utils.go`、`rfdetr/utils.go` 重复预处理；早退路径 output value 泄漏（如 `yolo26/engine_pose.go:107-109`）；`vision/wevisone/engine.go` 缺少 `Destroy()`；GroundingDINO placeholder token IDs `int64(ch)+1000` 限制需在 README 说明。

## 6. 约束遵守与产物

- 未修改 `vendor/`、第三方 `include/` C 头文件、内置字体、模型、ONNX、权重、manifest、tokenizer JSON、M6 golden、`vision/wevisone` 生产代码、`vision/vlm/eval` 或 Phase 13 既有 `tools/vlm_m13` 文件；`ort` 保持零 CGO，`vision/vlm/eval` 保持纯 Go。
- 新增 `tools/vlm_m15/` 6 个源码/测试文件、ADR 0016、Phase 15 报告、`phase15_crossval.json`、`phase15_run.log`、`phase15_validation.log`、`phase15_sha256sums.txt` 与 CI 步骤；状态注记追加到 Phase 13/14 报告、`doc/adr/README.md`、`doc/vlm_m5_report.md`、`doc/todo.md`，历史数值不改写。
- 新增文档 UTF-8 LF；既有 CRLF 文档按原行尾追加；工作区未留下临时测试目录，未创建 git commit。
- 真实运行证据：`phase15_crossval.json` SHA-256 `60cca8df...`；`phase15_run.log` 为运行摘要；完整命令/环境与结果见本报告 §3；高 Q 49 mask 为实际执行记录而非估算。

## 7. Phase 16 状态注记（2026-12-29）

- **Phase 16 已完成 crossval v3 与全量修订 GT 框对照**：新增独立 `tools/vlm_m16`（schema `m16-vlm-crossval-v3`），在 v2 基础上增加显式 `protocol.mask_decode_mode`（`full`/`disabled`）、`comparison_semantics.mask_scope` 及 disabled 全零 mask 门禁；以 `-mask-decode disabled` 真实运行 `examples,bench200,extra402,val602`（829 s）生成 `phase16_crossval.json`（2,079,644 B，SHA-256 `35047699...`），602 张修订 GT 图零错误，`val602` 记录与 `bench200∪extra402` 完全一致。v1/v2 工具、报告与门禁保持原样并通过回归。
- **关闭项**：本报告 §5 第 2 项（全量 bench200/extra402/val602 修订 GT 对照）已以显式 box-only 方式完成；Phase 16 报告同时记录 `mask_decode_mode=disabled` 下所有 mask 字段为零且不构成 mask 质量结论。
- **仍未实施**：本报告 §5 第 1 项 mask decoder 延迟/图优化及第 3–11 项（全量 mask 质量对照、真实标注数据集能力签署、Qwen3-VL-4B、高分辨率/多模态、CUDA 量化、正式任务 API、评测工程化、健壮性/平台扩展、仓库 TODO、代码评审遗留）保持待办，最新清单见 `doc/vlm_phase16_crossval_v3_boxonly_report.md` §5。
## 8. Phase 17 状态注记（2026-12-30）

- **本报告 §5 第 1 项 mask decoder 延迟/图优化已由 Phase 17 关闭（运行时优化范围）**：新增 `ort.Session.RunWithOutputs`/`RunWithOptionsAndOutputs`，默认 CPU mask 会话 `ExecutionModeParallel` 并只请求 `mask_logits`；新增显式 opt-in `Config.MaskDecodeProvider="cuda"`（默认 CPU FP32，2e-3 gate 不变），首解码认证仅允许 CPU 元数据节点并 fail-closed，真实 GPU 实测约 16×、opt-in 分支 `max_abs=0.00333` 在 manifest M6 5e-3 阈值内。模型/ONNX/权重/manifest 未改；未做图级重导出或全量 mask 质量对照。详见 ADR 0018 与 `doc/vlm_phase17_mask_decoder_latency_report.md`。
- **仍未实施**：本报告 §5 第 2 项全量 GT 对照已由 Phase 16 以 box-only 关闭；其余全量 mask 质量对照（v4/显式 provider 协议后 `-mask-decode full`）、真实标注数据集能力签署、Qwen3-VL-4B、高分辨率/多模态、CUDA 量化、正式任务 API、评测工程化、健壮性/平台扩展、仓库 TODO 与代码评审遗留项保持待办，最新清单见 Phase 17 报告 §5。
