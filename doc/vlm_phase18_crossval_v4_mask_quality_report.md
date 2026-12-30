# Phase 18：跨模型对照 v4（显式 mask provider/认证）与全量 mask 质量对照实施报告

- 日期：2026-12-30
- 范围：独立 `tools/vlm_m18` crossval v4 工具链（schema `m18-vlm-crossval-v4`）；`vision/vlm` 的 `Engine.MaskCUDAcertified()` 无锁观测；真实全量 CUDA opt-in full mask 运行 `phase18_crossval.json`；CPU 基线子集运行 `phase18_crossval_cpu_subset.json`；ADR 0019；CI v4 门禁步骤
- 前置：Phase 14（ADR 0015）mask 分块；Phase 15（ADR 0016）v2 高 Q；Phase 16（ADR 0017）v3 box-only 全量；Phase 17（ADR 0018）mask decoder 运行时优化与显式 CUDA EP opt-in
- 约束：不改写 `tools/vlm_m13`/`vlm_m15`/`vlm_m16` 代码、报告、门禁或 `phase13_*`/`phase15_*`/`phase16_*` 产物；不修改模型、ONNX 图、权重、manifest、`graph_contract_version=3`、M6 golden、`vision/wevisone` 生产代码、`vision/vlm/eval`；不创建 git commit

## 1. 背景与目标

Phase 17 报告 §5 第 1 项要求补齐全量 mask 质量对照，同时不能把 CUDA opt-in 的认证/数值口径塞进历史 v1/v2/v3 协议。Phase 18 的目标是：

1. 在独立 v4 工具树中显式记录 `mask_provider`（`cpu`/`cuda`）、`mask_certification`（`cpu-baseline`/`cuda-first-decode-profile`）、`mask_parity_tolerance`（CPU `0.002` = 2e-3，CUDA `0.005` = 5e-3）、`comparison_semantics.mask_numerics` 与 `models.vlm.mask_certified`；
2. 用纯 Go 门禁绑定 provider↔运行时 fingerprint↔认证↔容差推导关系，并拒绝未认证/零 mask 的 CUDA 报告、拒绝 CPU 报告伪造 CUDA 认证；
3. 真实 GPU 上执行 `-mask-decode full` 对 `examples` + `bench200` + `extra402` + `val602` 全量去重 1,332 个 VLM mask 解码（examples 51 + val602 1,281；bench200/extra402 与 val602 重叠记录在内存中复用），产出可重算门禁报告，同时区分 VLM-vs-YOLO 伪参考 mask 指标与人工 GT mask 质量；
4. 保留 CPU 基线真实证据（子集运行），并明确记录 CUDA 全量运行的操作性选择与限制。

## 2. 实施内容

### 2.1 `tools/vlm_m18/internal/crossval`：schema v4

- `SchemaVersion = "m18-vlm-crossval-v4"`、`ToolName = "tools/vlm_m18/crossval"`；新增常量 `MaskProviderCPU="cpu"`、`MaskProviderCUDA="cuda"`、`MaskCertificationCPU="cpu-baseline"`、`MaskCertificationCUDA="cuda-first-decode-profile"`、`MaskCPUGoldenParityTolerance=0.002`、`MaskCUDAGoldenParityTolerance=0.005`；新增单源函数 `ValidMaskProvider`、`MaskCertification(provider)`、`MaskParityTolerance(provider)`。
- `Protocol` 新增 `MaskProvider`/`MaskCertification`/`MaskParityTolerance`；`Models.VLM` 块新增 `MaskCertified bool`（`mask_certified`）；`ComparisonSemantics` 新增 `MaskNumerics`（`mask_numerics`）。
- 依赖保持标准库 + `vision/vlm/eval` 纯 Go，不导入 `vision/vlm`/ORT。

### 2.2 `tools/vlm_m18/crossval`：v4 runner

- 默认输出 `tools/vlm_m5/out/phase18_crossval.json`；新增 `-mask-provider`（默认 `envDefault("RAVEN_VLM_MASK_PROVIDER", "cpu")`），写入 `cfg.MaskDecodeProvider`；`validateMaskOptions` 拒绝非法 provider 及 `disabled+cuda`（exit 2，`invalid -mask-provider %q (want cpu or cuda)` / `invalid -mask-provider %q with -mask-decode %q (CUDA opt-in requires full mask decode)`）；`validateVLMPlacement` 校验实际 `ExecutionInfo.MaskProvider` 与请求一致且 strict require_gpu 布局满足。
- 缓存键 `evalCacheKey(..., maskDecodeMode, maskProvider, ...)` 纳入 provider，CPU/CUDA 记录不碰撞；协议、模型、notes、`mask_scope`/`mask_numerics` 全部按 v4 语义写出；`mask_certified` 来自运行后 `eng.MaskCUDAcertified()`，并在 CUDA 分支强制要求认证成功，否则 `crossval: CUDA mask decoder was not certified after mask decode` fail-closed 退出。
- CUDA notes 明确记录本次观测到的混合会话高 Q 异常，并推荐小 chunk（本次全量运行 `-mask-chunk-size 1`）。

### 2.3 `tools/vlm_m18/crossvalcheck`：v4 纯 Go 门禁

在重算所有记录/summary/mask pair/baseline 与 manifest/envelope 绑定之外，新增：

- `runtime_fingerprint.mask_provider` 必须为 `cpu`/`cuda` 且与 `protocol.mask_provider` 一致；
- `protocol.mask_provider=cuda` 不可与 `protocol.mask_decode_mode=disabled` 组合；
- `protocol.mask_certification`、`protocol.mask_parity_tolerance` 必须等于 provider 单源推导值（浮点按 `1e-12` 容差比较）；
- `models.vlm.mask_certified`：CUDA 必须 `true`（否则 `models.vlm.mask_certified=false is invalid for mask_provider=cuda (first-decode certification is fail-closed)`），CPU 必须 `false`（否则 `models.vlm.mask_certified=true is invalid for mask_provider=cpu (CPU baseline requires no CUDA certification)`）；CUDA 报告必须有至少一个已解码 mask（`mask_provider=cuda requires at least one decoded mask to prove first-decode certification`）；
- full 模式 `mask_scope` 必须包含实际 provider；`mask_numerics` 必须声明该 provider 的预算（CUDA `0.005`/`5e-3` + `opt-in`；CPU `0.002`/`2e-3`）与 `pseudo-reference` 口径；
- notes 必须覆盖 `mask_provider`、`mask_certification`、`mask_parity_tolerance`、`mask_certified`；末尾仍保持 `crossvalcheck: validated %d report(s): passed=%d failed=%d` 与 exit 0/1/2。

### 2.4 `vision/vlm`：认证状态观测

- `runtimeSessions` 新增 `maskCertifiedFlag atomic.Bool`，在 CUDA 认证成功后置位、重置/销毁时清零；`Engine.MaskCUDAcertified() bool` 无锁读取，供 runner 在运行后读取实际认证状态，不修改不可变 `ExecutionInfo` 快照且不引入与 `DecodeMasks` 的数据竞争。默认 CPU 路径行为与 Phase 17 完全一致。

### 2.5 CI 与测试

- `.github/workflows/ci.yml` 在 v3 步骤之后新增 `Validate cross-model comparison v4 report`（仅对 `phase18_crossval.json` 执行 `tools/vlm_m18/crossvalcheck`，manifest 存在时绑定 `-manifest`，缺失时只做自洽校验；v1/v2/v3 步骤不变；属文档化例外，不受历史工具树 byte-identical 约束）。
- `tools/vlm_m18/internal/crossval/report_test.go`：`TestValidMaskDecodeModeAndV4Schema` 校验 v4 schema/tool、`ValidMaskProvider` 接受 `cpu`/`cuda` 并拒绝 `""`/`CPU`/`GPU`/`directml`/`cuda-cpu`、认证与容差推导。
- `tools/vlm_m18/crossval/main_test.go`：`TestValidateMaskOptions` 覆盖 provider 组合（含 `disabled+cuda` 拒绝），`TestMaskProviderHelpers` 校验 scope/notes/numerics 文本，`evalCacheKey` 断言 cpu/cuda/disabled 键互不相同。
- `tools/vlm_m18/crossvalcheck/main_test.go`：正例覆盖 CPU 基线与 CUDA opt-in；新增 9 个 v4 变异行（provider 空/未知、cuda+disabled、认证错误、容差错误、protocol/runtime mismatch、CPU 伪认证、runtime provider 未知、numerics 缺失）与 6 个 CUDA 子例（缺认证、disabled 组合、CPU 容差、numerics 缺预算、scope 缺 provider、零 mask）。变异检查顺序已修正（runtime mismatch 行同时提供合法 CUDA 认证/容差，确保目标错误先触发）。
- 纯 Go 验证：`CGO_ENABLED=0 go test ./tools/vlm_m18/... -count=1` 3 个包全部通过；`go test -count=1 -v ./tools/vlm_m18/...` 共 155 个 `=== RUN`、0 FAIL/SKIP；`go vet` 通过；`golangci-lint run ./tools/vlm_m18/...` 输出 `0 issues.`。

## 3. 真实运行结果与口径

### 3.1 全量 CUDA opt-in full mask 报告（交付主证据）

命令（RTX 4070 Ti、ORT 1.32.0 CUDA13 DLL、fp16、strict require_gpu；实际耗时 1,192 s ≈ 19m52s）：

```bash
go run ./tools/vlm_m18/crossval \
  -sibling-results "D:/workspace/rtsp-monitor-cline-autogit-sophon/results" \
  -sets examples,bench200,extra402,val602 \
  -mask-decode full -mask-provider cuda \
  -max-mask-boxes 64 -mask-chunk-size 1 -mask-threads 8 \
  -progress-every 25 -out tools/vlm_m5/out/phase18_crossval.json
```

产物：`tools/vlm_m5/out/phase18_crossval.json`（2,777,223 B，SHA-256 `24b1cb7c01f32bbfb7d1a3ca4173fd22750302ccfd6d9e1f7ff017e0f8853130`），schema `m18-vlm-crossval-v4`，4 datasets / 9 baselines，`protocol.mask_decode_mode=full`、`mask_provider=cuda`、`mask_certification=cuda-first-decode-profile`、`mask_parity_tolerance=0.005`、`mask_decode_chunk_size=1`、`mask_decode_threads=8`、`max_mask_boxes=64`，`models.vlm.mask_certified=true`。门禁：

```text
OK   tools/vlm_m5/out/phase18_crossval.json schema=m18-vlm-crossval-v4 datasets=4 baselines=9 manifest_sha256=671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188
crossvalcheck: validated 1 report(s): passed=1 failed=0
```

全量实测摘要（均来自实际 runner 输出并由门禁从 records 重算；跨数据集去重后实际解码 1,332 个 mask = examples 51 + val602 1,281，其中 bench200 316 与 extra402 965 恰为 val602 的 1,281 个 mask 的拆分视图，不重复解码）：

| dataset | kind | n | VLM boxes | VLM masks | mask pairs | VLM-vs-YOLO box F1 | mask mean IoU | mask mean Dice | mask mean boundary F1 | mask mean MAE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| examples | examples | 3 | 51 | 51 | 1 | 0.038462 | 0.695771 | 0.820595 | 0.284262 | 0.067459 |
| bench200 | revised_gt | 200 | 316 | 316 | 238 | 0.845471 | 0.894620 | 0.942587 | 0.749289 | 0.002428 |
| extra402 | revised_gt | 402 | 965 | 965 | 619 | 0.774718 | 0.850585 | 0.916471 | 0.783782 | 0.001154 |
| val602 | revised_gt | 602 | 1281 | 1281 | 857 | 0.793151 | 0.862814 | 0.923724 | 0.774203 | 0.001508 |

修订 GT 框指标（与 Phase 16 v3 box-only 完全一致，证明 mask 扩展未改变 box 阶段）：

| dataset | GT boxes | empty GT images | VLM P | VLM R | VLM F1 | VLM count MAE | VLM count exact | VLM false-alarm images |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bench200 | 337 | 14 | 0.949367 | 0.890208 | 0.918836 | 0.205 | 0.820 | 6 |
| extra402 | 919 | 29 | 0.887047 | 0.931447 | 0.908705 | 0.273632 | 0.751244 | 15 |
| val602 | 1256 | 43 | 0.902420 | 0.920382 | 0.911313 | 0.250831 | 0.774086 | 21 |

mask 解码耗时/覆盖：`examples` 51 masks / 2 条记录有 mask / decode_ms 合计 8,076.350 ms；`bench200` 316 masks / 192 记录 / 62,157.694 ms；`extra402` 965 masks / 388 记录 / 185,302.662 ms；`val602` 1,281 masks / 580 记录 / 247,460.356 ms；全量无 error、无 `vlm_mask_skip_reason`；`val602` 记录在内存中复用 `bench200∪extra402`，无重复推理。请求延迟（全量 val602）：`vlm_request_ms_p50=1620.448`、p95=2671.480；`total_wall_ms_p50=1790.165`；`examples` 的 `ship.jpg` 仍为 49 框（300 token 截断）但 masks=49、CHUNK=1 下 decode 7.30 s。

### 3.2 CPU 基线子集报告（真实 CPU 路径验证）

命令（`-mask-provider cpu`、`-sets examples,bench200 -limit 2`、`-max-mask-boxes 4`、`-mask-chunk-size 4`，实际 50 s）：

产物 `tools/vlm_m5/out/phase18_crossval_cpu_subset.json`（34,548 B，SHA-256 `23ed49b46c47d2291a2fb6a0c856918562f70060d3c35f0fce38ae5cad2417b1`），`mask_provider=cpu`、`mask_certification=cpu-baseline`、`mask_parity_tolerance=0.002`、`mask_decode_chunk_size=4`、`mask_certified=false`；`examples` 中 `ship.jpg` 49 框超过 `max_mask_boxes=4` 被安全阀跳过（`vlm_mask_skip_reason` 记录，decode_ms=0），`person.jpg` 解码 2 masks（13,223.187 ms）；`bench200` 2/200 子集解码 3 masks（2 条记录，12,843.003 ms / 7,319.412 ms），mask pairs=2、mean IoU=0.877189；门禁通过（`passed=1 failed=0`）。该子集只用于验证 CPU 基线协议/门禁/真实路径，不作为全量 CPU 性能/质量结论。

### 3.3 CUDA 高 Q 异常与 chunk=1 依据（关键限制）

Phase 18 在正式运行前用一次性临时探针（不留在源码/工作区）测量了混合 CUDA mask 会话的 Q 扩展性：

- golden 特征下：Q=1 约 0.15 s（认证后）、Q=2 约 0.43–0.47 s、Q=3 约 1.02–1.27 s、Q=4 约 1.32 s、Q=5 约 1.17 s，但 **Q=6 约 17.10 s、Q=7 约 9.70 s、Q=8 约 25.2–26.3 s、Q=16 在 `Sub_02505` 请求 3,221,225,472 B（3 GiB）分配失败**；
- `ship.jpg`（Q=49）：chunk=4 下 mask decode 174,411.6 ms（3 个 examples 总 203 s），chunk=2 下 15,292.3 ms（总 41 s），chunk=1 下 7,263.1 ms（总 21 s）；
- 因此本阶段全量 CUDA 报告使用 `mask_decode_chunk_size=1`（`protocol` 与 notes 明确记录），全量 1,281 个 val602 查询平均约 193 ms/query；这避免 Q>=6 的延迟/分配异常，但也意味着每个查询独立解码（无同批查询 self-attention 交互），与官方 batch=16 或较大 chunk 的 mask 数值可能不同。Phase 14 已确认 chunked 输出与独立分块一致、full 与 chunked 的差异只记录不放宽容差；本报告不声称 chunk=1 等价于全批次 mask，也不把 Q>=6 问题标记为已修复——它被列为 §5 第 1 项后续任务。
- 认证状态：本次全量 CUDA 运行首解码通过 `cuda-first-decode-profile` fail-closed 认证，`models.vlm.mask_certified=true`；纯 Go 与真实 golden/chunked 探针也复验了 Phase 17 已落地的 CUDA 数值 `max_abs=0.00333`、`mean_abs=2.74e-05`、`iou@0.5=0.999896` 位于 M6 5e-3 预算内。未修改 M6 阈值或 CPU 2e-3 门禁。

## 4. 验证

完整命令/输出见 `tools/vlm_m5/out/phase18_validation.log`（28 个校验段、`VALIDATION_FAIL=0`，LF 归一化）与 `tools/vlm_m5/out/phase18_sha256sums.txt`；验证范围包括：

- 纯 Go：`CGO_ENABLED=0 go test -count=1 ./tools/vlm_m18/...`（3 包全部通过；verbose 155 RUN/0 FAIL/0 SKIP）、`go vet ./tools/vlm_m18/...`、`golangci-lint run ./tools/vlm_m18/...`（`0 issues.`）；
- 全仓纯 Go 包测试/编译检查：`CGO_ENABLED=0 go test -count=1 ./vision/vlm/... ./vision/tokenizer ./vision/wevisone ./vision/qwen3vl ./tools/vlm_m13/... ./tools/vlm_m15/... ./tools/vlm_m16/... ./tools/vlm_m18/... ./ort` 与 `go test -run '^$' ./...`；
- 真实 ORT DLL：`go test ./ort`（含 Phase 17 输出子集 API 正反例）；
- 真实模型 CPU/CUDA mask gating：`TestRealMaskDecoderGoldenParity`（CPU 2e-3 与 CUDA opt-in 5e-3 分支）、`TestRealMaskDecoderHighQChunkBoundary`（CUDA chunk=8 Q=9 复验）、`TestRealMaskDecoderChunkedParity`（CPU/CUDA 两种 provider 在环境门控下复验）；完整输出均见 `phase18_validation.log`；
- 门禁：`tools/vlm_m18/crossvalcheck -manifest models/vlm/wevisone-vl-2b-onnx/manifest.json` 校验主报告与 CPU 子集报告（均 `passed=1 failed=0`）；
- 历史保护：`tools/vlm_m13`/`vlm_m15`/`vlm_m16` 源码与 `phase13_crossval.json`/`phase15_crossval.json`/`phase16_crossval.json` 哈希与冻结清单一致；manifest SHA `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`、`graph_contract_version=3` 未变；`gofmt -l` 相关目录无输出。

## 5. 下一阶段与未实施任务

（Phase 17 报告 §5 第 1 项“全量 mask 质量对照”已由本阶段以 v4 CUDA opt-in 全量伪参考对照关闭；以下为剩余项，按优先级排列）

1. **混合 CUDA mask decoder 的高 Q 根因与图级优化**：Q=6+ 超线性延迟/Q=16 分配失败需要 profiling 定位并修复；移除 `If_01905` 动态池化、评估缩小 `cnn_image_size`、算子/内存优化、图重导出和 INT8/QDQ。任何模型/图/权重变更必须重新走 M6 golden/阈值与评测、更新 manifest 版本/graph contract、保持回退路径；并评估 chunk=1 与官方 batch=16 的 mask 语义/质量差异，给出可接受的固定 chunk 语义与性能边界。
2. **真实标注数据集与能力签署（环境受限）**：中文 OCR、Referring、Counting、VQA/caption、人工标注 mask/alpha 分割与抠图（当前 mask 指标只是 VLM-vs-YOLO 伪参考，不是人工 GT mask 质量）；依据真实计数/空目标数据重评 `RejectWholeImageBoxes`；计数拒识/重试策略；`manifest vlm.capabilities.tasks` 仍为 `detection/segmentation/ocr`，`ship.jpg` 49 幻觉框/300-token 截断未修复。
3. **Qwen3-VL-4B 全链路（阻塞：无 4B ONNX 导出）**：ONNX/manifest 导出、L1–L5 校验、Go CUDA strict-EP golden、VQA/caption 验收。
4. **高分辨率与多模态边界**：1280×1280+ 被 1216×1216 安全边界（`max_image_pixels=1478656`）在 vision 编码前拒绝，bench200/val602 依赖显式缩放到宽 1280；需要 vision encoder 峰值优化（1216×1216 peak GPU 11645 MiB）或新的显式 safety envelope + manifest 声明，并同步能力签署、预检与基准报告；多图/视频依赖同类优化与 manifest 声明。
5. **CUDA 量化复评**：QDQ/静态 INT8 或 CUDA MatMulNBits，在 2B/4B 上做任务指标对比与 manifest 变体签署（FP16 为 GPU 主线，INT8/INT4 为候选且保留回退）。
6. **正式任务 API 与 manifest 签署**：`TaskCount→count_box` 别名已有且 `BuildPrompt` 保持官方白名单；point/referring/counting 正式方法、结果 schema、`count_box` 签署需数据集/能力证据后再开放。
7. **评测工程化剩余项**：llama.cpp 同配置参考基线（当前无 `llama-cli`/`*.gguf`，阻塞）；预处理字节级严格一致；R12 profiling/EP 分配统计文档整理；磁盘清理（`../_vlm_m1/contract_v1_backup/`、`../_vlm_m1/kv_scatter_backup/`、`../_vlm_m0/wheels`、`../_vlm_m1/debug_graphs`/`debug_graphs_fp16`）；可选更多 YOLO 变体（yolo11/yolo26n/x）或额外分割模型，须复用同一 schema/门禁并保持 GT/缩放口径。
8. **健壮性/平台扩展**：`runtime_compat.platforms` 仅 `windows-x64`；`SessionOptions.ANEConversionHint` 非 Apple 平台覆盖/验证；跨 ORT DLL 构建（cuda12/cuda13）的 CUDA strict-EP golden 扩展（Phase 11 矩阵只覆盖 CPU-only fp16 正向与旧版本拒绝）；各模型预处理重复清理（`edgecrafter/utils.go` 旧 `imagenetMeans/Stds` 死代码、`ltdetr` 归一化多路径统一等）。
9. **仓库遗留 TODO 项**：`doc/todo.md` 第 2 项 `MaskThreshold` 迁入 `ModelConfig`（8 个层级 / 9 个文件，位于兄弟仓库 `../raven-go`）仍未实施。
10. **代码评审遗留项（`doc/code_review_report.md`）**：`edgecrafter/utils.go`、`rfdetr/utils.go` 重复预处理；早退路径 output value 泄漏（如 `yolo26/engine_pose.go:107-109`）；`vision/wevisone/engine.go` 缺少 `Destroy()`；GroundingDINO placeholder token IDs `int64(ch)+1000` 限制需在 README 说明。

## 6. 约束遵守与产物

- 未修改 `vendor/`、第三方 `include/` C 头文件、内置字体、模型、ONNX 图、权重、manifest、tokenizer JSON、M6 golden、`vision/wevisone` 生产代码、`vision/vlm/eval`、`tools/vlm_m13`/`vlm_m15`/`vlm_m16` 代码或历史报告/门禁协议；`ort` 保持零 CGO，`vision/vlm/eval` 与 `tools/vlm_m18` 保持纯 Go。
- 新增约束性产物：`tools/vlm_m18/` 6 个源文件/测试（`internal/crossval/report.go`、`report_test.go`、`crossval/main.go`、`main_test.go`、`crossvalcheck/main.go`、`main_test.go`）、ADR 0019、本报告、`phase18_crossval.json`、`phase18_crossval_cpu_subset.json`、`phase18_run.log`、`phase18_validation.log`、`phase18_sha256sums.txt`；`vision/vlm/sessions.go` 与 `vision/vlm/engine.go` 仅新增认证状态观测字段/方法（Phase 17 行为不变）；`.github/workflows/ci.yml` 新增 v4 条件门禁步骤；状态注记追加到历史文档（不重写历史数值）。
- 新文档 UTF-8 LF；既有 CRLF 文档按原行尾追加；工作区未留下临时测试目录/探针源文件；未创建 git commit。
- 真实运行证据为实际执行日志与产物（主报告 SHA `24b1cb7c...`、CPU 子集 SHA `23ed49b4...`）；CUDA 全量结果明确标注 `mask_provider=cuda`、chunk=1、混合会话与伪参考 mask 口径，不冒充默认 CPU 路径或人工标注 mask 质量。

## 7. Phase 19 状态注记（2026-12-30）

> 本报告 §1–§6 的历史数值、哈希与限制均为 Phase 18 时点的记录，保持原文；本节仅同步 Phase 19 状态。

- **高 Q 根因与运行时策略更新**：Phase 19 定位到高分辨率 refine 张量随 Q 线性增长且并发 CUDA 会话占用显存，叠加 BFC arena 默认 2 的幂扩张；`cudaProviderOptions` 显式启用 `arena_extend_strategy=kSameAsRequested` 后，`examples` chunk=4 的 `ship.jpg` mask decode 从本报告记录的 174,411.623 ms 降至首次复测 72,933.384 ms（2.39×；验证脚本重跑 50,232.299 ms，3.47×），但 Q>=6 超线性延迟与 Q=16 OOM 仍未根治（独立探针 q6≈17.3 s、q8≈25.4 s；Q=16 返回分类后的 `ErrMaskDecodeOutOfMemory`）。因此 chunk=1 仍是当前验证过的 CUDA OOM 安全设置，本报告主运行与 `protocol.mask_decode_chunk_size=1` 结论不变。
- **新增能力与限制**：新增 `ErrMaskDecodeOutOfMemory` 哨兵/错误分类与 chunk 建议、`ExecutionInfo.MaskDecodeChunkSize` 可观测字段；默认 CUDA chunk 仍为 8（不静默改变既有 Q<=8 单次运行语义）；未修改模型/ONNX 图/权重/manifest/M6 golden/阈值，未做图级重导出或量化。详见 ADR 0020 与 `doc/vlm_phase19_cuda_mask_memory_safety_report.md`。
- **任务状态**：本报告 §5 第 1 项拆分为“根因定位 + 运行时内存策略 + OOM 可诊断性”已关闭；“混合 CUDA mask decoder 图级/模型级优化与官方 batch 语义评估”及其他 §5 项仍为未实施任务（最新清单见 Phase 19 报告 §5）。
