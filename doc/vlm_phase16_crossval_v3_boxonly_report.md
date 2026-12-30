# Phase 16：跨模型对照 v3（显式 mask 解码模式与全量修订 GT 框对照）实施报告

- 日期：2026-12-29
- 范围：新增 `tools/vlm_m16/internal/crossval`（schema `m16-vlm-crossval-v3`）、`tools/vlm_m16/crossval` runner、`tools/vlm_m16/crossvalcheck` 纯 Go 门禁；规范证据 `tools/vlm_m5/out/phase16_crossval.json`；运行日志 `tools/vlm_m5/out/phase16_run.log`；验证日志 `tools/vlm_m5/out/phase16_validation.log`；ADR 0017；CI v3 门禁步骤
- 前置：Phase 15（ADR 0016）v2 显式 mask 分块/线程与高 Q 实测；Phase 14（ADR 0015）mask decoder 查询分块；Phase 13（ADR 0014）v1 对照工具链

## 1. 背景与目标确认

Phase 15 的 v2 工具链已经可以真实解码高 Q mask，但评估全量修订人工 GT 框（bench200 200 图、extra402 402 图、val602 602 图）时存在两个工程问题：

- v2 runner 没有关闭 mask decoder 的显式协议选项；CPU FP32 mask decoder 约 6.6 s/查询，ship Q=49 实测 324 s，全量 602 图逐图执行 mask 解码成本不可接受；而这些 VLM-vs-YOLO mask 指标本来就是伪参考，不是人工 GT mask 质量。
- `bench200` 是 `val602` 的子集，`val602 = bench200 ∪ extra402`（200 + 402 = 602）；顺序运行三个数据集会重复推理重叠图像。

本阶段目标（Phase 15 报告 §5 第 2 项）：新增版本化 crossval v3 工具链，显式支持 `mask_decode_mode=full|disabled`（disabled 为明确的 box-only 运行，禁止推断 mask 质量），并在一次真实运行中完成全量修订 GT 框对照（bench200/extra402/val602）与内存记录复用，同时不追溯改写 v1/v2 报告、门禁语义与历史证据。

## 2. 实施内容

### 2.1 版本化共享 schema（`tools/vlm_m16/internal/crossval`）

- `SchemaVersion = "m16-vlm-crossval-v3"`，`ToolName = "tools/vlm_m16/crossval"`；包只依赖标准库与 `vision/vlm/eval`（`go list` 仅 `math`、`sort`、`vision/vlm/eval`），不导入 `vision/vlm`/ORT。
- 新增 `MaskDecodeModeFull = "full"`、`MaskDecodeModeDisabled = "disabled"` 与唯一校验函数 `ValidMaskDecodeMode(mode string) bool`；新增 `Protocol.MaskDecodeMode`（JSON `mask_decode_mode`）与 `ComparisonSemantics.MaskScope`（JSON `mask_scope`）。
- 其余 report envelope、数据集 provenance、baseline、semantics、summary 与重算逻辑继承 v2；`DefaultMaxMaskBoxes=64`、`DefaultMaskDecodeChunkSize=8`、`DefaultMaskDecodeThreads=8` 保持 v2 默认值。
- Phase 13/15 的 `tools/vlm_m13/**`、`tools/vlm_m15/**` 文件未做任何修改，v1/v2 schema/报告/门禁语义保持原样；新增 `TestValidMaskDecodeModeAndV3Schema` 覆盖 schema/tool 常量与模式校验。

### 2.2 runner（`tools/vlm_m16/crossval`）

- 新增 CLI：`-mask-decode`（默认 `full`，合法 `full`/`disabled`）；`validateMaskOptions(mode, maxMaskBoxes, chunkSize, threads)` 启动前校验，非法值 exit 2，错误文本 `invalid -mask-decode %q (want full or disabled)`。其余 `-max-mask-boxes`（>0）、`-mask-chunk-size`（>0）、`-mask-threads`（>=0）沿用 v2。
- 输出默认路径 `tools/vlm_m5/out/phase16_crossval.json`；`Protocol.MaskDecodeMode` 写入报告协议，`ComparisonSemantics.MaskScope` 由 `maskScopeText(mode)` 按模式生成；`notes` 新增 `maskDecodeModeNote(mode)` 并说明 `mask_decode_mode`、`max_mask_boxes`、`MaskDecodeChunkSize`、`MaskDecodeThreads`、full/disabled 口径与全量记录复用。
- `disabled` 模式在 `evalOne` 中跳过 `ParseSegBoxes`/`ObjectHiddens` 与整个 `DecodeMasks` 阶段：`vlm_mask_queries=0`、`vlm_masks=0`、`vlm_mask_decode_ms=0`、`vlm_mask_skip_reason=""`、`mask_pairs=[]`；VLM 框与 YOLO26s-seg 框/框指标照常评估。
- 全量修订 GT 记录复用：runner 创建 `cache map[string]crossval.Record`，键由 `evalCacheKey(path, gtBoxes, maskDecodeMode, maxWidth, maxNewTokens, seed, maxMaskBoxes)` 生成；命中时 `cloneRecord` 深拷贝所有 slice 后复用，未命中时才调用 `evalOne` 并打印进度；`bench200`/`extra402`/`val602` 各自持有独立 records slice 与独立 `Summarize`。`TestEvalCacheKeyAndCloneRecord` 覆盖键区分模式与深拷贝隔离；真实报告中 `val602` 602 条记录与 `bench200 ∪ extra402` 对应记录逐字段完全一致（见 §3.4）。

### 2.3 纯 Go 门禁（`tools/vlm_m16/crossvalcheck`）

- 严格 JSON 解码、必填顶层字段、summary/baseline PRF/mask pair 重算、`-manifest` 绑定和退出码 0/1/2 语义沿用；接受 `schema_version="m16-vlm-crossval-v3"`，其他值拒绝。
- 新增协议校验：`protocol.mask_decode_mode` 必须通过 `crossval.ValidMaskDecodeMode`（错误 `protocol.mask_decode_mode=%q (want full or disabled)`）；`comparison_semantics.mask_scope` 必填且与模式匹配（full 必须声明 Full comparison + pseudo-reference；disabled 必须声明 box-only + disabled + not a mask quality）；notes 必须包含 `max_mask_boxes`、`MaskDecodeChunkSize`、`MaskDecodeThreads`、`mask_decode_mode`。
- 新增 disabled 模式记录校验：每条记录 `vlm_mask_queries=0`、`vlm_masks=0`、`vlm_mask_boxes_work=[]`、`mask_pairs=[]`、`vlm_mask_decode_ms=0`、`vlm_mask_skip_reason=""`，任一非零报 `... has non-zero mask fields in mask_decode_mode=disabled`；full 模式继续执行 v2 的 queries/masks/decode_ms/skip 安全阀规则。
- 单元测试覆盖 v3 正例、协议 mode mutation、`mask_scope` mutation、disabled 模式正例与五类非零字段 mutation（queries/masks/decode_ms/skip_reason/mask_pairs）、disabled 使用 full mask_scope 拒绝、notes 缺 `mask_decode_mode` 拒绝；v1/v2 门禁测试与历史报告回归保持通过。

### 2.4 CI 与历史隔离

- `.github/workflows/ci.yml` 保留 `Validate cross-model comparison report`（v1）与 `Validate cross-model comparison v2 report`（v2）两个步骤原文，新增第三个条件步骤 `Validate cross-model comparison v3 report` 校验 `phase16_crossval.json`（存在 manifest 时绑定 SHA/graph contract/fp16 dtype）；报告不存在则 exit 0 跳过。
- 未修改 `tools/vlm_m13`、`tools/vlm_m15`、`phase13_crossval.json`、`phase15_crossval.json`、`phase13_run.log`、`phase15_run.log`、ADR 0014/0015/0016；仅按既有模式追加后续状态注记到历史报告与 `doc/adr/README.md`/`doc/vlm_m5_report.md`/`doc/todo.md`。

## 3. 真实全量修订 GT 框对照结果（2026-12-29）

环境：RTX 4070 Ti / ORT 1.32.0 CUDA13 DLL / `RAVEN_VLM_VARIANT=fp16` / `RAVEN_VLM_POLICY=require_gpu` / `RAVEN_VLM_SKIP_HASH=1` / `RAVEN_VLM_MODEL_DIR=models/vlm/wevisone-vl-2b-onnx`。runtime fingerprint：policy require_gpu、variant fp16、activation_dtype float16、vision cuda、embed cpu、decoder cuda、mask cpu、strict_ep true、cuda_initialized true、ORT 1.32.0。manifest SHA-256 `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`，graph contract 3。

运行命令（实际耗时 `829 s` = 13m49s）：

```bash
go run ./tools/vlm_m16/crossval \
  -sibling-results "D:/workspace/rtsp-monitor-cline-autogit-sophon/results" \
  -sets examples,bench200,extra402,val602 \
  -mask-decode disabled \
  -max-mask-boxes 64 -mask-chunk-size 8 -mask-threads 8 \
  -progress-every 25 \
  -out tools/vlm_m5/out/phase16_crossval.json
```

报告：`tools/vlm_m5/out/phase16_crossval.json`（2,079,644 B，SHA-256 `35047699864705eeff5690618e0b7e8aa53c18738cdd69b188e38e8c60c3037a`，`generated_at=2026-12-29T16:26:40Z`）；协议：`mask_decode_mode=disabled`、`max_mask_boxes=64`、`mask_decode_chunk_size=8`、`mask_decode_threads=8`、`task=segmentation`、`query=person`、`max_new_tokens=300`、mask eval threshold 0.5 / boundary 2 px / match IoU 0.5。`comparison_semantics.mask_scope` 明确为 box-only 且 NOT a mask quality result；所有数据集 `vlm_masks=0`、`mask_pairs=0`、mask 汇总指标为 0。

### 3.1 examples（3 图，无 GT）

| 文件 | VLM 框 | mask 数 | 生成 token/结束原因 | 整条 VLM 请求 | YOLO 框 |
|---|---:|---:|---|---:|---:|
| `person.jpg` | 2 | 0 | 17 / stop | 1,652.337 ms | 1 |
| `ship.jpg` | 49 | 0 | 300 / max_new_tokens | 15,639.132 ms | 0 |
| `test.png` | 0 | 0 | 7 / stop | 828.359 ms | 0 |

examples 汇总：`images=3`、`errors=0`、`vlm_boxes=51`、`vlm_masks=0`、`yolo_boxes=1`、`yolo_masks=1`、`mask_pairs=0`、`vlm_truncated=1`；VLM-vs-YOLO 框 `P=0.019608 R=1 F1=0.038462 mean_iou=0.714688`；耗时 `preprocess_ms_p50=31.264`、`vlm_request_ms_p50=1652.337`、`vlm_request_ms_p95=14240.452`、`yolo_request_ms_p50=196.771`、`total_wall_ms_p50=3105.836`。与 v2 相比：disable mask 后 `ship.jpg` 请求从 331,048.561 ms 降至 15,639.132 ms（约 21.2 倍）；`ship.jpg` 仍是 49 框 / 300 token 截断，幻觉框问题未修复。

### 3.2 bench200 全量（200/200，显式宽 1280/JPEG Q85 缩放，修订人工 GT）

- `images=200`、`resized_images=200`、`errors=0`、`selected_images=available_images=200`、`selection_method=all_sorted`；`vlm_boxes=316`、`vlm_masks=0`、`yolo_boxes=247`、`yolo_masks=247`、`mask_pairs=0`、`vlm_truncated=0`。
- VLM-vs-YOLO 框：`TP=238 FP=78 FN=9`，`P=0.753165 R=0.963563 F1=0.845471`，`mean_iou=0.918558`。
- GT（337 框、14 空图）：VLM `TP=300 FP=16 FN=37`，`P=0.949367 R=0.890208 F1=0.918836`，`mIoU=0.894553`，`count_mae=0.205`，`count_exact_rate=0.82`，`false_alarm_imgs=6`；YOLO `TP=242 FP=5 FN=95`，`P=0.979757 R=0.718101 F1=0.828767`，`mIoU=0.90836`，`count_mae=0.47`，`count_exact_rate=0.62`，`false_alarm_imgs=0`。
- 耗时：`preprocess_ms_p50/p95=120.946/170.214`、`vlm_request_ms_p50/p95=1100.274/1845.572`、`yolo_request_ms_p50/p95=84.075/200.964`、`total_wall_ms_p50/p95=1328.093/2172.813`。

### 3.3 extra402 全量（402/402）与 val602 全量（602/602）

| 数据集 | 图像 | leftover GT 框/空图 | VLM 框 | VLM GT TP/FP/FN | VLM P / R / F1 | VLM mIoU | VLM count_mae/exact | VLM false_alarm_imgs |
|---|---:|---:|---:|---|---|---:|---|---:|
| extra402 | 402 | 919 / 29 | 965 | 856 / 109 / 63 | 0.887047 / 0.931447 / 0.908705 | 0.876586 | 0.273632 / 0.751244 | 15 |
| val602 | 602 | 1256 / 43 | 1281 | 1156 / 125 / 100 | 0.90242 / 0.920382 / 0.911313 | 0.881249 | 0.250831 / 0.774086 | 21 |

- YOLO GT（extra402）：`TP=614 FP=19 FN=305`，`P=0.969984 R=0.668118 F1=0.791237`，`mIoU=0.894555`，`count_mae=0.746269`，`count_exact_rate=0.522388`，`false_alarm_imgs=0`。
- YOLO GT（val602）：`TP=856 FP=24 FN=400`，`P=0.972727 R=0.681529 F1=0.801498`，`mIoU=0.898458`，`count_mae=0.654485`，`count_exact_rate=0.554817`，`false_alarm_imgs=0`。
- VLM-vs-YOLO 框：extra402 `TP=619 FP=346 FN=14`，`P=0.641451 R=0.977883 F1=0.774718`，`mean_iou=0.911275`；val602 `TP=857 FP=424 FN=23`，`P=0.669009 R=0.973864 F1=0.793151`，`mean_iou=0.913298`。
- 耗时：extra402 `vlm_request_ms_p50/p95=1041.387/1409.113`、`preprocess_ms_p50/p95=105.831/147.046`、`yolo_request_ms_p50/p95=63.864/79.783`；val602 `vlm_request_ms_p50/p95=1055.696/1665.857`、`preprocess_ms_p50/p95=114.116/157.019`、`yolo_request_ms_p50/p95=66.094/179.655`。两个数据集均 `errors=0`、`vlm_truncated=0`。
- 口径说明：extra402 的 `05-H06-02-00001.jpeg` 存在 1 个越界修订 GT 框（x2=1920.84 > 1920），本轮按 GT 原样保留并在报告 provenance 中记录；所有预测框仍由门禁校验在图像边界内。`vlm_cap_val602`/`wevis_llama_val602` 等 9 条兄弟 baseline 仍作为只读上下文未重新执行；VLM-vs-GT 指标使用修订人工 GT，与部分兄弟基线（YOLO class=0 标签或点协议）不可直接 apples-to-apples 对比。

### 3.4 全量缓存复用验证与限制

- `bench200` 200 条 + `extra402` 402 条 = 602 条，`val602` 602 条记录集合等于二者并集；逐字段比较 `val602` 中每个文件记录与 `bench200`/`extra402` 对应记录完全相等（`val_records_equal_cached_bench_extra=True`），证明 val602 没有重复推理且复用记录未被可变共享破坏。
- `phase16_run.log` 记录四个数据集汇总、GT 行与 `crossval: wrote ... (4 datasets, 9 baselines)`，运行中 `-progress-every 25` 的进度只在非缓存记录上打印（bench200 200 + extra402 402 共 602 图实际推理，examples 3 图另计）。
- **质量口径**：本轮是显式 box-only 运行（`mask_decode_mode=disabled`），mask 字段与 mask 质量指标全为零，**不是 mask 质量对照结论**；VLM-vs-YOLO mask 质量仍只有 Phase 15 的 9 对 bench200 子集伪参考数据。ship.jpg 的 49 幻觉框/300-token 截断继续列在后续任务。
- 全部 602 张修订 GT 图像原图 1920×1088/2560×1440 超过 1216×1216 安全边界，依 v1/v2 既有声明使用 `eval.PreprocessBenchImage` 显式缩放到宽 1280、JPEG Q85 后进入 runtime；`resized_images` 分别为 200/402/602。

## 4. 验证

完整命令/输出见 `tools/vlm_m5/out/phase16_validation.log`（20 个门禁/验证步骤，全部符合预期，`VALIDATION_FAIL=0`；行尾已规整为 LF）：

- `gofmt -l` 覆盖 `ort vision/vlm vision/wevisone vision/qwen3vl vision/tokenizer tools/vlm_m5 tools/vlm_m6/eval_masks tools/vlm_m13 tools/vlm_m15 tools/vlm_m16` 无输出；
- 纯 Go（`CGO_ENABLED=0`）测试：`go test -count=1 ./vision/vlm/... ./vision/wevisone ./vision/qwen3vl ./vision/tokenizer ./tools/vlm_m5/... ./tools/vlm_m6/eval_masks/... ./tools/vlm_m13/... ./tools/vlm_m15/... ./tools/vlm_m16/... ./ort` 全部 `ok`；
- `go test -count=1 -v ./tools/vlm_m16/...`：**18 个顶层测试 / 138 个 RUN 全 PASS**，0 FAIL；
- v3 门禁（绑定 manifest）：`go run ./tools/vlm_m16/crossvalcheck -manifest models/vlm/wevisone-vl-2b-onnx/manifest.json tools/vlm_m5/out/phase16_crossval.json` 输出 `OK ... schema=m16-vlm-crossval-v3 datasets=4 baselines=9 manifest_sha256=671924b9...`、`passed=1 failed=0`；
- v3 门禁（自洽模式）通过；篡改 `schema_version` 的临时报告被拒绝（`schema_version="tampered-v0" (want "m16-vlm-crossval-v3")`）；disabled 模式记录注入非零 `vlm_mask_queries` 被拒绝（`has non-zero mask fields in mask_decode_mode=disabled`）；
- v2 回归：`go run ./tools/vlm_m15/crossvalcheck -manifest ... tools/vlm_m5/out/phase15_crossval.json` 仍通过；v1 回归：`go run ./tools/vlm_m13/crossvalcheck -manifest ... tools/vlm_m5/out/phase13_crossval.json` 仍通过；`tools/vlm_m13/**`、`tools/vlm_m15/**` 与 `phase13_*`/`phase15_*` 报告/日志在 `phase15_sha256sums.txt` 中的旧哈希逐项校验通过（文档注记更新不改写历史代码/证据）；
- `RAVEN_ORT_LIB_PATH=... go test -count=1 ./ort` 通过；`go test -run '^$' ./...`、`go vet ./...`、`go build ./...` 通过；
- `golangci-lint run ./vision/... ./ort ./tools/vlm_m5/... ./tools/vlm_m6/eval_masks/... ./tools/vlm_m13/... ./tools/vlm_m15/... ./tools/vlm_m16/...` 输出 `0 issues.`；
- `ci.yml` YAML 解析通过，jobs 为 `lint/build/unit-test`，v1/v2/v3 三个门禁步骤并存；
- manifest 哈希保持不变：`671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`，`graph_contract_version=3`；
- `go list -f '{{range .Imports}}{{println .}}{{end}}' ./tools/vlm_m16/internal/crossval | sort -r` 仅输出标准库 `math`/`sort` 与 `vision/vlm/eval`（`pure imports ok`）；
- `phase16_crossval.json` 自描述检查：schema/mode/dataset 名称/全零 mask 字段与 summary 断言全部通过（`box_only_mask_zero_invariants=ok`）；
- 行尾检查：新增 ADR 0017、Phase 16 报告、`phase16_run.log`、`ci.yml`、m16 源码均为 LF；既有 `doc/adr/README.md`、`doc/vlm_m5_report.md`、`doc/todo.md` 保持 CRLF；Phase 13/14/15 历史报告保持 LF；
- 校验清单 `tools/vlm_m5/out/phase16_sha256sums.txt`（LF，37 项，含 v1/v2/v3 工具树与规范证据、CI、文档、manifest）`sha256sum -c` 全部 OK。

验证范围说明：本阶段只新增 v3 工具链/测试/文档/CI 与真实 box-only 全量报告；未修改模型、ONNX 图、权重、manifest、tokenizer JSON、M6 golden、`vision/wevisone` 生产代码、`vision/vlm/eval`、`tools/vlm_m13` 或 `tools/vlm_m15` 既有代码。真实运行只做 `mask_decode_mode=disabled` 框评估，未执行全量 mask 质量对照或模型图优化；未把估算写成实测。

## 5. 下一阶段与未实施任务

（Phase 15 报告 §5 第 2 项“全量修订 GT 对照”已由本阶段关闭；以下为剩余项，按优先级排列）

1. **mask decoder 延迟/图优化**：CPU FP32 解码仍约 5–8 s/查询量级（v2 Q=49 实测 324.085 s ≈ 5.4 分钟）；评估降低 `cnn_image_size` 重导出、算子/内存优化、GPU 会话或 INT8/QDQ 量化。任何模型图/权重变更必须重新走 M6 golden/评测、更新 manifest 版本与 graph contract，并在 v2/v3 full 模式复测 mask 指标与耗时。
2. **全量 mask 质量对照**：在解码器优化后以 `-mask-decode full` 对 bench200/extra402/val602 做全量 VLM-vs-YOLO 伪参考 mask 指标复测；当前 Phase 16 全量仅 box-only，mask 质量证据仍仅 Phase 15 的 9 对子集。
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
   - 可选：把跨模型对照扩展到更多 YOLO 变体（yolo11/yolo26n/x）或额外分割模型，但必须复用同一 `crossval` schema/门禁并保持 GT/缩放口径一致；若复用 v3 需保持 full/disabled 语义兼容。
9. **可选健壮性/平台扩展**：跨平台运行时兼容（manifest `runtime_compat.platforms` 仅 `windows-x64`）；`SessionOptions.ANEConversionHint` 非 Apple 平台覆盖/验证；跨 ORT DLL 构建（cuda12/cuda13）的 CUDA strict-EP golden 扩展（Phase 11 矩阵只覆盖 CPU-only fp16 正向与旧版本拒绝）；各模型预处理重复清理（`edgecrafter/utils.go` 旧 `imagenetMeans/Stds` 死代码、`ltdetr` 归一化多路径统一等）；`doc/adr/README.md` 历史表格行尾早已规整（本轮补全末尾换行并追加 0017 行）。
10. **仓库遗留 TODO 项**：`doc/todo.md` 第 2 项 `MaskThreshold` 迁入 `ModelConfig`（8 个层级 / 9 个文件：`internal/config/config.go`、`internal/inference/models/yolo26.go`、`internal/api/handler_types.go`、`internal/api/model_handler.go`、`internal/store/model/model.go`、`internal/store/common/repository.go`、`internal/store/sqlite/migrate.go`、`internal/store/postgres/migrate.go`、`internal/inference/scanner.go`）仍未实施（位于兄弟仓库 `../raven-go`）。
11. **代码评审遗留项（`doc/code_review_report.md`）**：`edgecrafter/utils.go`、`rfdetr/utils.go` 重复预处理；早退路径 output value 泄漏（如 `yolo26/engine_pose.go:107-109`）；`vision/wevisone/engine.go` 缺少 `Destroy()`；GroundingDINO placeholder token IDs `int64(ch)+1000` 限制需在 README 说明。

## 6. 约束遵守与产物

- 未修改 `vendor/`、第三方 `include/` C 头文件、内置字体、模型、ONNX、权重、manifest、tokenizer JSON、M6 golden、`vision/wevisone` 生产代码、`vision/vlm/eval`、`tools/vlm_m13` 或 `tools/vlm_m15` 既有代码；`ort` 保持零 CGO，`vision/vlm/eval` 保持纯 Go。
- 新增 `tools/vlm_m16/` 6 个源码/测试文件、ADR 0017、Phase 16 报告、`phase16_crossval.json`、`phase16_run.log`、`phase16_validation.log`、`phase16_sha256sums.txt` 与 CI v3 步骤；状态注记追加到 Phase 13/14/15 报告、`doc/adr/README.md`、`doc/vlm_m5_report.md`、`doc/todo.md`，历史数值不改写。
- 新增文档 UTF-8 LF；既有 CRLF 文档按原行尾追加；工作区未留下临时测试目录，未创建 git commit。
- 真实运行证据：`phase16_crossval.json` SHA-256 `35047699864705eeff5690618e0b7e8aa53c18738cdd69b188e38e8c60c3037a`，大小 2,079,644 B；`phase16_run.log` 为运行摘要；完整命令/环境与结果见本报告 §3；全量 602 图 box-only 为实际执行记录而非估算。
## 7. Phase 17 状态注记（2026-12-30）

- **本报告 §5 第 1 项 mask decoder 延迟/图优化已由 Phase 17 关闭（运行时优化范围）**：`ort` 输出子集选择 + 默认 CPU mask 会话 Parallel + 只请求 `mask_logits`，并用显式 opt-in `Config.MaskDecodeProvider="cuda"`（默认仍 CPU，2e-3 gate 不变）实现约 16× 加速；首解码 fail-closed 认证保证 CPU 仅元数据节点，CUDA opt-in 数值 `max_abs=0.00333` 位于 manifest M6 5e-3 阈值内。未修改模型/ONNX/权重/manifest、`tools/vlm_m13`/`vlm_m15`/`vlm_m16` 及其报告/协议。详见 ADR 0018 与 `doc/vlm_phase17_mask_decoder_latency_report.md`。
- **仍未实施**：本报告 §5 第 2 项全量 mask 质量对照（需在新版本工具链显式记录 provider/认证与数值口径后跑 `-mask-decode full`）、图级/量化优化、真实标注数据集能力签署、Qwen3-VL-4B、高分辨率/多模态、CUDA 量化复评、正式任务 API/manifest 签署、评测工程化、健壮性/平台扩展、仓库 TODO 与代码评审遗留项保持待办，最新清单见 Phase 17 报告 §5。
## 8. Phase 18 状态注记（2026-12-30）

- **本报告 §5 第 2 项“全量 mask 质量对照”已由 Phase 18 关闭**：新增独立 `tools/vlm_m18` crossval v4 工具链（schema `m18-vlm-crossval-v4`，不改写 v1/v2/v3），在 v4 中显式记录 `mask_provider`/`mask_certification`/`mask_parity_tolerance`/`models.vlm.mask_certified`/`comparison_semantics.mask_numerics`，并用纯 Go 门禁绑定 provider↔运行时认证↔数值预算。真实 GPU 以 `-mask-decode full -mask-provider cuda -mask-chunk-size 1` 全量跑通 examples + bench200 + extra402 + val602（去重 1,332 masks、无 skip、1,192 s），`phase18_crossval.json` 通过 v4 门禁；`val602` mask mean IoU=0.862814、Dice=0.923724。mask 指标仍为 VLM-vs-YOLO 伪参考而非人工 GT mask 质量，CUDA chunk=1 的限制与高 Q 异常详见 Phase 18 报告 §3。详见 ADR 0019 与 `doc/vlm_phase18_crossval_v4_mask_quality_report.md`。
- **仍未实施**：混合 CUDA mask decoder Q>=6 超线性延迟/分配异常的根因与图级/量化优化、真实人工标注 mask/OCR/Referring/Counting/VQA 能力签署、Qwen3-VL-4B、高分辨率/多模态、CUDA 量化复评、正式任务 API/manifest 签署、评测工程化、平台扩展、仓库 TODO 与代码评审遗留项保持待办，最新清单见 Phase 18 报告 §5。
