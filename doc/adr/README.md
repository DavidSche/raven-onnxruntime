# Architecture Decision Records

| ADR | 标题 | 状态 | 日期 | 适用阶段 |
|---|---|---|---|---|
| [0001](0001-vlm-m1-fp32-outlier-tolerance.md) | Magnitude-aware FP32 tolerance for VLM M1 outlier activations | Accepted (historical v2 basis, extended by 0002) | 2026-12-22 | M1 FP32 L1–L4 |
| [0002](0002-vlm-m1-tensor-scale-tolerance.md) | Tensor-scale-aware FP32 tolerance for VLM M1 hidden/KV tensors | Accepted (current `m1-fp32-thresholds-v3`) | 2026-12-22 | M1 FP32 L1–L4 |
| [0003](0003-eval-report-envelope.md) | 评测报告统一封套与分层失败样例 | Accepted | 2026-12-24 | Phase 2 第二切片 |
| [0004](0004-whole-image-box-default-policy.md) | 整图退化框默认策略与 `RejectWholeImageBoxes` opt-in | Accepted | 2026-12-29 | Phase 2 清理切片 |
| [0005](0005-chunked-prefill-and-long-context-default.md) | 分块 prefill 与默认 8192 文本上下文安全包络 | Accepted | 2026-12-29 | Phase 3 长上下文切片 |
| [0006](0006-in-flight-ort-run-termination.md) | 通过 ORT `RunOptions` terminate 在运行中打断取消请求 | Accepted | 2026-12-29 | Phase 5 取消边界切片 |
| [0007](0007-ort-fail-closed-validation.md) | ORT Go 封装 fail-closed 校验与 reportcheck 显式封套开关 | Accepted | 2026-12-29 | Phase 6 健壮性切片 |
| [0008](0008-capability-consistency-modality-fail-closed.md) | manifest 能力声明一致性与请求/提示模态 fail-closed | Accepted | 2026-12-29 | Phase 7 能力边界切片 |
| [0009](0009-artifact-report-provenance-gate.md) | artifact validation report §4.5.2 provenance 与 summary 一致性门禁 | Accepted | 2026-12-29 | Phase 8 报告门禁切片 |
| [0010](0010-preprocessing-parity-report-gate.md) | 预处理 parity 报告 schema/summary/容差门禁 | Accepted | 2026-12-29 | Phase 9 预处理对拍门禁切片 |
| [0011](0011-explicit-tokenizer-fallback-api.md) | Tokenizer 显式 fallback API（AcquireOrPlaceholder/LoadCachedOnly） | Accepted | 2026-12-29 | Phase 10 遗留 TODO 清理切片 |
| [0012](0012-ort-dll-compatibility-matrix.md) | ORT 多版本 DLL 兼容矩阵与 VLM 运行时兼容门禁 | Accepted | 2026-12-29 | Phase 11 ORT DLL 矩阵切片 |
| [0013](0013-vlm-benchmark-report-gate.md) | VLM 性能/稳定性基准报告 schema 与纯 Go 门禁 | Accepted | 2026-12-29 | Phase 12 基准报告门禁切片 |
| [0014](0014-vlm-cross-model-comparison-gate.md) | 跨模型分割对照工具（WeVisOne-VL/YOLO26s-seg/兄弟基线）与纯 Go 门禁 | Accepted | 2026-12-29 | Phase 13 跨模型对照切片 |
| [0015](0015-vlm-mask-decoder-chunking-threads.md) | mask decoder 查询分块与独立 CPU 线程配置 | Accepted | 2026-12-29 | Phase 14 mask decoder 内存/线程切片 |

当前阈值版本为 `m1-fp32-thresholds-v3`，定义于 `tools/vlm_m1/_common.py::THRESHOLDS`，
并在每份 M1 校验报告（`threshold_version` / `threshold_adrs`）和
`models/vlm/wevisone-vl-2b-onnx/manifest.json`（`vlm.validation`）中记录。
阈值变更必须新增 threshold-version 与 ADR，不得静默放宽；L4 top-k 门槛及未来
FP16/INT 门槛不受上述 ADR 影响。
| [0016](0016-vlm-crossval-v2-highq.md) | 跨模型对照报告 v2（显式 mask 分块/线程与高 Q ship 实测） | Accepted | 2026-12-29 | Phase 15 crossval v2 高 Q 切片 |
| [0017](0017-vlm-crossval-v3-box-only.md) | 跨模型对照报告 v3（显式 mask 解码模式与全量修订 GT 框对照） | Accepted | 2026-12-29 | Phase 16 crossval v3 全量框对照 |
| [0018](0018-vlm-mask-decoder-latency-and-cuda-optin.md) | mask decoder 运行时延迟优化与显式 CUDA EP opt-in | Accepted | 2026-12-30 | Phase 17 mask decoder 延迟优化与 opt-in 认证 |
| [0019](0019-vlm-crossval-v4-mask-quality.md) | 跨模型对照报告 v4（mask provider 认证与全量伪参考 mask 质量） | Accepted | 2026-12-30 | Phase 18 crossval v4 全量 mask 对照 |

| [0020](0020-cuda-mask-decoder-highq-memory-safety.md) | 混合 CUDA mask decoder 高 Q 内存根因、精确尺寸 BFC arena 与可诊断 OOM | Accepted | 2026-12-30 | Phase 19 CUDA mask 内存安全与 OOM 诊断 |

| [0021](0021-vision-preprocessing-and-onnx-metadata-dedup.md) | 视觉预处理/ONNX 元数据共享化与 `wevisone.Destroy()` 补齐 | Accepted | 2026-12-30 | Phase 20 视觉去重与接口补齐 |
| [0022](0022-gdino-text-encoder-shared-and-vision-regression.md) | GroundingDINO/Grounded-SAM2 文本编码输入共享、Destroy 幂等与视觉模型真实推理回归门禁 | Accepted | 2026-12-30 | Phase 21 文本去重与视觉回归 |

| [0023](0023-vision-model-helper-and-sam3-dedup.md) | 视觉模型几何/掩码/ONNX 布局共享与 SAM3 工具统一 | Accepted | 2026-12-30 | Phase 22 视觉 helper 与 SAM3 去重 |
| [0024](0024-vision-letterbox-depth-geometry-dedup.md) | 视觉 letterbox/depth 几何共享与 YOLO 真实 ONNX 回归基线 | Accepted | 2026-12-30 | Phase 23 letterbox/depth 几何去重与 YOLO 回归 |
| [0025](0025-vision-model-contract-preflight-and-da3-static-input.md) | 视觉子模型 ONNX 图 I/O 契约预检与 Depth-Anything-3 静态输入 fail-fast | Accepted | 2026-12-30 | Phase 24 契约预检与 DA3 静态形状 |
| [0026](0026-vlm-safety-envelope-preprocess-parity-platform-scope.md) | 安全边界声明双轨、Pillow 预处理契约取证与平台/CoreML 作用域 | Accepted | 2026-12-30 | Phase 25 遗留任务收口 |
| [0027](0027-phase26-m5-gate-sam2-dedup-and-residual-closure.md) | M5 检测报告门禁、SAM2 工具共享与 Phase 26 遗留收口 | Accepted | 2026-12-30 | Phase 26 遗留任务收口 |
| [0028](0028-phase27-task-result-schema-coco-person-eval.md) | 任务结果版本化 JSON schema 与 COCO person 人工标注评测门禁 | Accepted | 2026-12-30 | Phase 27 任务输出契约与真实标注 smoke 评测 |
| [0029](0029-phase28-coco-person-segmentation-eval.md) | COCO person 人工标注 segmentation 评测、确定性多边形光栅化与报告门禁 | Accepted | 2026-12-31 | Phase 28 mask 光栅化与人工标注 segmentation smoke 评测 |
| [0030](0030-phase29-coco-multicategory-eval.md) | COCO 多类别人工标注 detection/count 评测、确定性类别选择与报告门禁 | Accepted | 2026-12-31 | Phase 29 多类别人工标注 smoke 评测与报告门禁 |
| [0031](0031-phase30-coco-whole-image-guard-audit.md) | COCO 整图框 guard 离线对照审计、冻结源重算与默认关闭决策 | Accepted | 2026-12-31 | Phase 30 整图框过滤 opt-in 策略离线审计 |
| [0032](0032-phase31-cross-task-profiling-ep-diagnostics.md) | 跨任务 profiling 统一计时与 live EP graph-assignment 诊断证据 | Accepted | 2026-12-31 | Phase 31 跨任务 profiling 与 EP 统计证据 |
| [0033](0033-phase32-vision-variant-matrix.md) | YOLO11/YOLO26/RF-DETR 变体回归矩阵、冻结哈希与纯 Go 门禁 | Accepted | 2026-12-31 | Phase 32 扩展视觉回归矩阵 |
| [0034](0034-phase33-coco-dataset-pipeline.md) | 端到端 COCO 数据集流水线（detection + count + segmentation 单一报告）与纯 Go 门禁 | Accepted | 2026-12-31 | Phase 33 端到端 COCO 数据集流水线 |
| [0035](0035-phase34-qwen3vl-4b-self-export.md) | Qwen3-VL-4B-Instruct 独立自建 ONNX 导出、L1–L5 校验与 manifest 门禁 | Accepted | 2026-12-31 | Phase 34 Qwen3-VL-4B 自建导出与校验 |
| [0036](0036-phase35-qwen3vl-4b-cuda-validation.md) | Qwen3-VL-4B FP16 CUDA EP 验证、CPU/CUDA 对拍与独立证据报告 | Accepted | 2026-12-31 | Phase 35 Qwen3-VL-4B CUDA 验证 |
| [0037](0037-phase36-qwen3vl-4b-quant-evaluation.md) | Qwen3-VL-4B decoder INT4/INT8 量化候选评估、CPU/CUDA 严格 EP 对拍与未采纳决策 | Accepted | 2026-12-31 | Phase 36 Qwen3-VL-4B 量化评估 |
| [0038](0038-phase37-qwen3vl-4b-performance-benchmark.md) | Qwen3-VL-4B FP16 长上下文/显存/吞吐基准与冻结报告门禁 | Accepted | 2026-12-31 | Phase 37 Qwen3-VL-4B 性能基准 |
| [0039](0039-phase38-qwen3vl-4b-chunk-sweep-stability.md) | Qwen3-VL-4B FP16 长上下文 chunk sweep 与多轮稳定性冻结证据 | Accepted | 2026-12-31 | Phase 38 Qwen3-VL-4B chunk sweep 与稳定性 |
| [0040](0040-phase39-qwen3vl-4b-long-context-profile.md) | Qwen3-VL-4B FP16 长上下文图审计、ORT profile 与显存悬崖冻结证据 | Accepted | 2026-12-31 | Phase 39 Qwen3-VL-4B 长上下文根因定位 |
| [0041](0041-phase40-qwen3vl-4b-qdq-int8.md) | Qwen3-VL-4B 静态 QDQ weight-only INT8 量化候选、严格 CUDA EP 可行性验证与未采纳决策 | Accepted | 2026-12-31 | Phase 40 Qwen3-VL-4B QDQ INT8 |
| [0042](0042-phase41-qwen3vl-4b-qdq-longdecode-gate.md) | Qwen3-VL-4B 静态 QDQ INT8 64-token 长解码 parity 对拍与 draft 量化门禁 v1 提案（未签署、未采纳） | Accepted | 2026-12-31 | Phase 41 Qwen3-VL-4B QDQ 长解码门禁提案 |
| [0043](0043-phase42-qwen3vl-4b-qdq-multifixture-repeat-stability-gate-v2.md) | Qwen3-VL-4B 静态 QDQ INT8 多夹具长解码 parity、canonical repeat 稳定性与 draft 量化门禁 v2 提案（未签署、未采纳） | Accepted | 2026-12-31 | Phase 42 Qwen3-VL-4B QDQ 多夹具与重复稳定性 |
| [0044](0044-phase43-qwen3vl-4b-fp16-stability-observation-gate.md) | Qwen3-VL-4B FP16 稳定性、尾延迟与多分辨率纯观测 draft 证据门禁（未签署、未采纳） | Accepted | 2026-12-31 | Phase 43 Qwen3-VL-4B FP16 稳定性观测 |
| [0045](0045-phase44-qwen3vl-4b-qdq-longdecode-chunked-prefill-gate-v3.md) | Qwen3-VL-4B 静态 QDQ INT8 256-token 长解码与 chunked prefill parity draft 门禁 v3（负结果，15/18 未通过、未采纳） | Accepted | 2027-01-01 | Phase 44 Qwen3-VL-4B QDQ 长解码与 chunked prefill 负结果 |
| [0046](0046-phase45-wevisone-2b-qdq-int8-gate.md) | WeVisOne-VL-2B 静态 QDQ weight-only INT8 decoder 候选复评与 draft 门禁 v1（负结果，6/16 未通过、未采纳） | Accepted | 2027-01-01 | Phase 45 WeVisOne-VL-2B QDQ INT8 负结果 |
| [0047](0047-phase46-wevisone-2b-blocked-qdq-gate.md) | WeVisOne-VL-2B 分组/blocked（group_size=64, axis=0）对称 INT8 QDQ decoder 候选复评与 draft 门禁 v1（负结果，6/16 未通过、未采纳） | Accepted | 2027-01-01 | Phase 46 WeVisOne-VL-2B blocked QDQ 负结果 |
| [0048](0048-phase47-vlm-runtime-dynamic-kv-contract-v4.md) | 运行时侧动态长度 KV 与 graph contract v4（ScatterND→Concat、2B/4B parity、4B 长上下文证据，17/17 gate 通过且候选未发布） | Accepted | 2027-01-01 | Phase 47 动态长度 KV 与 contract v4 |
| [0049](0049-phase48-qwen3vl-4b-v4-longctx-coverage.md) | Qwen3-VL-4B contract v4 长上下文覆盖补齐（repeat-2000/2200/2500 chunk sweep、精确 8190-token prompt、repeat-2500 配对基线，17/17 gate 通过且候选未发布） | Accepted | 2027-01-01 | Phase 48 Qwen3-VL-4B v4 长上下文覆盖 |
| [0050](0050-phase49-wevisone-2b-v4-longctx-coverage.md) | WeVisOne-VL-2B contract v4 长上下文覆盖补齐（repeat-1000/2000/2500 chunk sweep、精确 8190-token prompt、全 12 行 fresh v3 配对基线，18/18 gate 通过且候选未发布） | Accepted | 2027-01-01 | Phase 49 WeVisOne-VL-2B v4 长上下文覆盖 |
| [0051](0051-phase50-qwen3vl-4b-v4-longctx-coverage.md) | Qwen3-VL-4B contract v4 长上下文覆盖补齐（对齐 Phase 49 的 24 例矩阵与全 12 行 fresh v3 配对；负结果 15/18、3 项 gate 失败、未推荐未采纳） | Accepted | 2027-01-01 | Phase 50 Qwen3-VL-4B v4 长上下文覆盖（负结果） |
| [0052](0052-phase51-vlm-prefill-capacity-provider-attribution.md) | WeVisOne-VL-2B prefill capacity/provider attribution（v3/v4、CPU/CUDA、capacity-shaped mask 分歧定位；22/22 gate 通过但 recommended=false/adopted=false，纯诊断未发布） | Accepted | 2027-01-01 | Phase 51 WeVisOne-VL-2B prefill 归因诊断 |
| [0053](0053-phase52-vlm-embed-provider-chunk-attribution.md) | WeVisOne-VL-2B prefill embed 放置中性、固定 vision/embedding 的 decoder provider delta 与 chunked-prefill 归因（27 runs / 25 comparisons / 12 chunk rows；22/22 gate 通过但 recommended=false/adopted=false，纯诊断未发布） | Accepted | 2027-01-01 | Phase 52 WeVisOne-VL-2B embed/chunk 归因诊断 |
| [0054](0054-phase53-vlm-multifixture-prefill-attribution.md) | WeVisOne-VL-2B 多 fixture prefill 归因矩阵（9 个 M1 generate golden case × 7 run = 63 run / 54 comparison；22/22 gate 通过但 recommended=false/adopted=false，纯诊断未发布） | Accepted | 2027-01-01 | Phase 53 WeVisOne-VL-2B 多 fixture prefill 归因诊断 |
| [0055](0055-phase54-vlm-opencv-preprocess-parity.md) | WeVisOne-VL-2B OpenCV 预处理 parity 残差量化（21 case：9 repo fixture + 12 bench200 JPEG；shape/grid 21/21 一致、8 identity-resize byte-exact、resize case 有界残差；纯诊断未修改 Go 管线） | Accepted | 2027-01-01 | Phase 54 WeVisOne-VL-2B OpenCV 预处理 parity 诊断 |
| [0056](0056-phase55-vlm-cuda-kernel-internal-mechanism.md) | WeVisOne-VL-2B CUDA kernel 内部机制验证（4 个 toy ONNX 图 + ncu launch 元数据 + 真实 2B profile 形状佐证；26/26 gate 通过、diagnostic_evidence_only_not_adopted，纯诊断未改生产代码） | Accepted | 2027-01-01 | Phase 55 WeVisOne-VL-2B CUDA kernel 内部机制验证 |
| [0057](0057-phase56-vlm-concurrency-throughput-resource.md) | WeVisOne-VL-2B 并发/吞吐/资源诊断（同 Engine 4 并发 opMu 串行 ratio 1.0715、双 Engine 并发 ratio 0.9424、混合/长尾 exact、GPU 峰值 10,122/12,282 MiB 与 Destroy 回落；18/18 gate 通过、diagnostic_evidence_only_not_adopted，纯诊断未改生产代码） | Accepted | 2027-01-01 | Phase 56 WeVisOne-VL-2B 并发/吞吐/资源诊断 |
| [0058](0058-phase57-qwen3vl-4b-v4-gpu-memory-profile.md) | Qwen3-VL-4B contract v4 显存分段/边界量化诊断（decoder 权重占载入增量 90.7%、12 GiB 长上下文峰值 11,874 MiB / headroom 408 MiB、chunk 32..256 spread 5 MiB；15/15 gate 通过、memory_profile_evidence_only_not_adopted，纯诊断未改生产代码） | Accepted | 2027-01-02 | Phase 57 Qwen3-VL-4B v4 显存分段诊断 |
| [0059](0059-phase58-vlm-longrun-resource-stability.md) | VLM 长跑资源稳定性诊断（WeVisOne-VL-2B/Qwen3-VL-4B 各 100 次顺序确定性请求：100/100 逐位一致、进程/显存有界、Destroy 回收、p95/p50 1.028/1.084；18/18 gate 通过、diagnostic_evidence_only_not_adopted，纯诊断未改生产代码） | Accepted | 2027-01-02 | Phase 58 VLM 长跑资源稳定性诊断 |
| [0060](0060-phase59-vlm-concurrency-cancellation.md) | VLM 并发/取消/恢复取证（Qwen3-VL-4B fp16 单 engine：baseline 10/10 + long-tail 10/10 exact、same/mixed 4 并发 8/8 exact 且 wall/serial 0.992040/1.002033、取消三态与恢复成立、GPU 峰值 10,102/12,282 MiB 与 Destroy 残余 185 MiB；18/18 gate 通过、diagnostic_evidence_only_not_adopted，纯诊断未改生产代码） | Accepted | 2027-01-02 | Phase 59 Qwen3-VL-4B 并发/取消/恢复取证 |
| [0061](0061-phase60-vlm-config-contract-decisions.md) | VLM 配置契约收口：`MaskThreshold` 纳入 `raven-go` `ModelConfig` 并统一概率分割适配器（Grounded-SAM-2 logit 语义除外）；`min_pixels` 以 manifest 为运行时事实源（2B 16384/2073600、4B 65536/16777216），M1 legacy golden 冻结、manifest 夹具独立绑定与纯 Go `vlm60configcheck` 门禁 | Accepted | 2027-01-02 | Phase 60 VLM 配置契约决策 |
| [0062](0062-phase61-vlm-task-quality-gate.md) | Phase 61 VLM 任务质量纯 Go 门禁：M5 capability 语义复算（28 case/27 pass/唯一失败 count_0，15 个 manifest_verified）、M6 mask PNG 质量复算（6 case/8 实例，IoU 0.998516 / BoundaryF1 1.0 / MAE 0.000851）与夹具入库/CRLF 字节保真策略 | Accepted | 2027-01-02 | Phase 61 VLM 任务质量门禁 |
| [0063](0063-phase62-vlm-protocol-metrics.md) | Phase 62 VLM 协议指标纯 Go 复算库与冻结证据门禁：`vision/protocoleval`（`<OBJ>`、坐标 token、框 IoU 0.5/0.75、空预测/误报、小目标/密集召回、计数分层、OCR Exact/Levenshtein/CER/框），11 个合成协议夹具与冻结报告，`vlm62protoevalcheck` CI 门禁 | Accepted | 2027-01-02 | Phase 62 VLM 协议指标门禁 |
| [0064](0064-phase63-real-capability-protocol-metrics.md) | Phase 63 真实 capability 响应协议指标复算、OCR 词级 WER 与历史 `visionregcheck` CI 接线 | Accepted | 2027-01-02 | Phase 63 真实能力响应协议指标与 WER |
| [0065](0065-phase64-vlm-tokenizer-preprocess-parity-gate.md) | Phase 64 VLM tokenizer 与预处理契约统一纯 Go 冻结门禁：真实 tokenizer 1036 added/69 golden/1500 fuzz + 合成 15 golden/10 decode、M1 legacy/manifest process、BICUBIC 14、smart_resize 14+9 边界、CNN 7 与官方梯度契约，`vlm64contractcheck` CI 门禁 | Accepted | 2027-01-02 | Phase 64 VLM tokenizer 与预处理契约门禁 |
| [0066](0066-phase65-vlm-runtime-contract-gate.md) | Phase 65 VLM runtime 契约纯 Go 冻结门禁：配置校验 16、manifest 变异 13、ORT 兼容矩阵 7、runtime_compat 16、执行策略 25（4 冻结 + 21 合成）、EP 分配 19（4 session + 14 合成）、graph contract 6、API 生命周期 6，共 108 checks / 8 sections，`vlm65runtimecontractcheck` CI 门禁 | Accepted | 2027-01-02 | Phase 65 VLM runtime 契约门禁 |
| [0067](0067-phase66-extended-ocr-protocol-metrics-gate.md) | Phase 66 扩展 OCR 协议指标与纯 Go 冻结门禁：多边形 IoU（0.5/0.75）、bbox 基线、阅读顺序、文本行级匹配与 `rune`/`cjk_bigram`/`cjk_word` 三口径中文分词；5 个合成 case、冻结夹具与报告、`vlm66ocrprotocheck` CI 门禁；既有 Phase 62/63 路径零改动 | Accepted | 2027-01-02 | Phase 66 扩展 OCR 协议指标门禁 |
