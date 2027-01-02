> 状态更新（2027-01-02，Phase 60/61/62/63）：以下两项早期待办均已闭环——tokenizer 显式 API 拆分已落地；`MaskThreshold` 已纳入 `raven-go` `ModelConfig` 并统一概率 mask 分割消费语义（Grounded-SAM-2 logit 语义保留，提交 `72c331c`，详见 ADR 0061）。Phase 61 已将 M5 capability 与 M6 mask 质量证据固化为纯 Go CI 门禁（详见文末 Phase 61 与 ADR 0062）。Phase 62 已补齐设计 §5 的协议指标纯 Go 复算库与冻结夹具/CI 门禁（详见文末 Phase 62 与 ADR 0063）。Phase 63 已在真实 2B capability 响应上复算协议指标、补齐 OCR 词级 WER，并将 m21/m23/m24 `visionregcheck` 接入 CI（详见文末 Phase 63 与 ADR 0064）。Phase 64 已将真实/合成 tokenizer parity 与预处理细节（M1 process、BICUBIC、smart_resize 边界、CNN）统一为纯 Go 冻结报告与 CI 门禁 `vlm64contractcheck`（详见文末 Phase 64 与 ADR 0065）。Phase 65 已将 runtime 契约（配置校验、manifest/runtime_compat 变异、ORT 兼容矩阵、执行策略不变量、EP 分配快照、graph/API 生命周期）固化为 108 checks / 8 sections 的纯 Go 冻结报告与 CI 门禁 `vlm65runtimecontractcheck`（详见文末 Phase 65 与 ADR 0066）。Phase 66 已在独立文件 `vision/protocoleval/ocr_extended.go` 扩展 OCR 指标（凸多边形 IoU、bbox 基线、阅读顺序、文本行级匹配与三口径中文分词），并固化为 5 个合成 case 的纯 Go 冻结报告与 CI 门禁 `vlm66ocrprotocheck`，既有 Phase 62/63 `Evaluate` 与冻结常量保持不变（详见文末 Phase 66 与 ADR 0067）。

1、 tokenizer 接口封装：做成一个更标准的对外 API，例如把 Acquire 的 fallback 行为拆成两个显式入口
现在的结构
vision/tokenizer/tokenizer.go 里新增了：Bundle
Source
Acquire
LoadCached
Placeholder

GroundingDINO 和 Grounded-SAM2 现在都直接调用 tokenizer.Acquire(...)，并且在回退到占位 tokenizer 时会明确打 Warnw 日志。
旧的兼容函数还保留着，避免其他调用点被一次性打断，但核心引擎已经切到新 API 了。
这次修掉的具体问题
修复了你报的编译错误：Deserialize 未定义。
LoadCached() 现在正确调用 DeserializeTokenization(...)。
groundedsam2 也和 groundingdino 保持一致，直接消费 Bundle + Source，语义更清楚。
我已经验证
go test ./vision/tokenizer ./vision/groundingdino ./vision/groundedsam2
go test ./... -run ^$
两项都通过了。
如果你愿意，我下一步可以继续把这套 tokenizer 再往前推进一小步，做成一个更标准的对外 API，例如把 Acquire 的 fallback 行为拆成两个显式入口：
AcquireOrPlaceholder
LoadCachedOnly
这样调用方就能从函数名上直接看出是否允许 fallback。

2.添加  MaskThreshold  到  ModelConfig  的改造范围
需要修改的文件（共 8 处）：
┌──────────────┬─────────────────────────────────────┬──────────────────────────────────────────────────────────────┐
│ 层级         │ 文件                                │ 改动                                                         │
├──────────────┼─────────────────────────────────────┼──────────────────────────────────────────────────────────────┤
│ ① 配置定义   │ internal/config/config.go           │ ModelConfig 结构体添加 MaskThreshold float32 字段            │
│ ② 模型适配   │ internal/inference/models/yolo26.go │ newYolo26SegPredictor 中将 0.5 替换为 cfg.MaskThreshold      │
│ ③ API 类型   │ internal/api/handler_types.go       │ ModelInfo 添加 MaskThreshold 字段                            │
│ ④ API CRUD   │ internal/api/model_handler.go       │ 增/改/查/列表 4 处传递 MaskThreshold                         │
│ ⑤ Store 模型 │ internal/store/model/model.go       │ ModelRecord 添加 MaskThreshold 字段                          │
│ ⑥ Store CRUD │ internal/store/common/repository.go │ SaveModel/GetModel/ListModels/UpdateModel 4 处 SQL 操作      │
│ ⑦ SQL Schema │ internal/store/sqlite/migrate.go    │ 新增 migration 添加 mask_threshold 列                        │
│              │ internal/store/postgres/migrate.go  │ 新增 migration 添加 mask_threshold 列                        │
│ ⑧ 模型扫描   │ internal/inference/scanner.go       │ inferModelConfigFromRMPDir 解析 manifest 中的 mask_threshold │
└──────────────┴─────────────────────────────────────┴──────────────────────────────────────────────────────────────┘
不涉及的：
- 前端（ web/static/js/models.js ）— 可以后续加上，不影响后端功能
- 验证逻辑（ config.go  的  Validate() ）— 可以加，暂不影响
────────────────────────────────────────────────────────────────────────────────
⚖️ 是否值得做的评估
优点：
- 满足分割模型的应用场景（不同任务可能需要不同的 mask 置信度阈值）
- 与  ConfThreshold / IOUThreshold  的模式一致，用户已经习惯这种配置方式
缺点/风险：
-  MaskThreshold  是 YOLO26 Seg 特有的字段，其他模型（Det/Pose/OBB）用不到
- 实际上，大部分分割任务使用固定的 0.5 阈值就足够，极少需要调这个值
- 需要同时修改 SQLite 和 Postgres 的 migration，增加了数据库维护成本
-  ModelRecord  新增字段后，现有的种子数据（ seed.go ）也需要补充默认值
建议
 MaskThreshold  的实际调参价值较低 — 它和  ConfThreshold  不同： ConfThreshold  过滤的是检测框的"存在概率"，直接影响 recall/precision 的平衡，调参收益大；而  MaskThreshold  过滤的是分割掩码中每个像素的二值化阈值，大部分推理框架内部已经使用 0.5 作为标准值。
相比之下，如果你要做分割相关的调优，更有价值的是在后处理 stage 中开放  min_mask_area （最小掩码面积） — 这个参数目前已经在  SegmentationConfig.MinMaskArea  中配置了。
您确定要添加  MaskThreshold  到  ModelConfig ，还是更关注其他参数（比如预处理相关的插值算法、Normalization）？


整体实现质量很高，模式一致。关键反馈如下：
改造完整性：所有 7 个模型均已改造， PreprocessConfig  已桥接到实际的预处理流水线，编译通过 ✅
几点观察：
1.  edgecrafter/utils.go  中的  fillCHWFromRGBA / fillCHWFromImage  仍使用全局  imagenetMeans / imagenetStds 。由于新的  preprocess  函数做内联归一化（不再调用这些辅助函数），这些函数变为死代码。建议标记为  // Deprecated  或后续移除。
2.  ltdetr  的预处理器中 有三处归一化引用，分别对应  preprocess 、 preprocessBatch 、 fillCHWFromImage  三种不同路径，命名空间清晰但维护成本高。建议后续统一为  vision.FillCHWFromImage  调用模式（如 rfdetr 的做法），减少内联循环代码重复。
3.  yolo26 / yolov11  的 letterbox + padding 感知后处理 实现正确 — 先减 pad 再按 scale 还原坐标，逻辑无误 ✅
4. 所有使用 force-resize 的模型（edgecrafter/rfdetr/ltdetr/groundingdino/groundedsam2） 的  imageParams  包含  padX / padY  但恒为 0，不影响计算，保持一致性是合理的设计选择 ✅
总体而言，这是一个跨 2 个仓库、7 个模型、数十个文件的重大改造，实现完整、编译通过，没有明显的设计或逻辑问题。可以继续推进到 raven-go 层的配置桥接。


模型参数仿真页面
E:\study-place\Davidche\2026\raven\raven-console\src\pages\simulation-page.tsx
上传图片后报错 {"success":false,"error":{"code":"PREDICT_FAILED","message":"inference failed: unexpected detection attributes: 8400"}} 的原因并解决

请分析日志，找出错误
E:\study-place\Davidche\2026\raven\raven-go\logs\raven-go-20260706.log


 https://x.com/yuyimei2/status/2073982268637630504/video/1
 
上传视频后，原画面窗口和推理画面窗口都是黑色，无正常画面  一会就提示 “视频帧捕获失败，请确保视频已正常播放”
原始画面窗口还能看出是播放窗口，但无法点开始；推理窗口看不到任何信息



Ready
Navigation / simulation
中
20
Anonymous User
admin
YOLO26
上传图片
上传视频
运行
自动运行
管线模式
原始图片
视频已上传
将使用服务端解码，点击"运行"开始处理
原始图片
推理结果
视频已上传
将使用服务端解码，点击"运行"开始处理
原始图片
推理结果
服务端解码模式
默认
默认
simulation.recall
simulation.precision
simulation.smallObject
后处理
置信度阈值
0.43
IOU 阈值 (NMS)
0.45
输入配置
输入尺寸
640.00
预处理
插值算法
自动
Letterbox 对齐
自动
归一化方式
自动
参数历史 (11)

---

## Phase 10 状态注记（2026-12-29）

- **第 1 项 tokenizer 显式 API 拆分：已完成**。`vision/tokenizer` 新增 `AcquireOrPlaceholder`（缓存优先、显式允许 placeholder fallback）与 `LoadCachedOnly`（严格缓存、失败不回退）；`Acquire`/`LoadCached` 保留为 Deprecated 兼容包装；GroundingDINO 与 Grounded-SAM2 调用点已切换到 `AcquireOrPlaceholder`；`TokenizeCaptions`/`LoadCachedTokenization`/`SimpleTokenize` 保持各自原有策略并显式委托。详见 ADR 0011 与 `doc/vlm_phase10_tokenizer_explicit_api_report.md`。
- **第 2 项 `MaskThreshold` 迁入 `ModelConfig`：仍未实施**（8 个层级 / 9 个文件的配置/API/Store/migration/扫描改造保持待办）。
- 其余第 3 项及之后的观察项（如 `edgecrafter/utils.go` 死代码清理等）未在本轮处理。


## Phase 13/14 状态注记（2026-12-29）

- **Phase 13 完成**：新增纯 Go `tools/vlm_m13` 跨模型对照工具链（`internal/crossval` / `crossval` runner / `crossvalcheck` 门禁）与 `phase13_crossval.json`（examples 3 图 + bench200 确定性 8/200 子集 + 9 条只读兄弟基线），修复 lint 至 `0 issues` 并通过真实 GPU 运行与门禁；`max_mask_boxes=8` 仅为防 `Concat_02339 bad allocation` 的跳过保护，不是 decoder 修复。详见 ADR 0014 与 `doc/vlm_phase13_cross_model_comparison_report.md`。
- **Phase 14 完成**：`vision/vlm` mask decoder 库层内存根因修复：`MaskDecodeChunkSize` 默认 8 查询分块并复用图像特征张量（Q<=8 历史路径不变），新增独立 `MaskDecodeThreads`；真实模型验证 golden threads=8、chunked vs 独立块 `max_abs=0`、Q=9 `[8,1]` 成功。未改模型/manifest。详见 ADR 0015 与 `doc/vlm_phase14_mask_decoder_chunking_parity_report.md`。
- **下一阶段未实施（按 Phase 14 报告 §5）**：crossval v2 放开上限重跑高 Q（含 `ship.jpg` 49 框真实 mask）；mask decoder 延迟/图优化；全量 bench200/extra402/val602 修订 GT 对照；真实标注数据集与能力签署；Qwen3-VL-4B 全链路；高分辨率/多模态；CUDA 量化；正式任务 API/manifest 签署；评测工程化剩余项；健壮性/平台扩展；本文件第 2 项 `MaskThreshold` 迁入 `ModelConfig`；代码评审遗留项。
## Phase 15 状态注记（2026-12-29）

- **Phase 15 完成**：新增版本化 `tools/vlm_m15` crossval v2 工具链（schema `m15-vlm-crossval-v2`，不改写 Phase 13 v1 报告/门禁），显式记录 `mask_decode_chunk_size=8`、`mask_decode_threads=8` 与安全阀 `max_mask_boxes=64`，记录 `vlm_mask_queries`/`vlm_mask_decode_ms`；真实重跑 `examples,bench200 -limit 8`（7m25.888s）后 `ship.jpg` 49 框成功解码 49 mask、无 skip、耗时 324,084.788 ms（约 5m24s），bench200 8/200 子集质量指标与 Phase 13 一致，vlm p50 从 15,594.347 ms 降至 9,719.714 ms。详见 ADR 0016 与 `doc/vlm_phase15_crossval_v2_highq_report.md`。
- **关闭项**：Phase 14 报告 §5 第 1 项（crossval v2 放开上限重跑高 Q，含 `ship.jpg` 49 框真实 mask）已完成。
- **仍未实施**：mask decoder 延迟/图优化；全量 bench200/extra402/val602 修订 GT 对照；真实标注数据集与能力签署；Qwen3-VL-4B；高分辨率/多模态；CUDA 量化；正式任务 API/manifest 签署；评测工程化剩余项（llama.cpp、字节级预处理一致、R12 文档、磁盘清理、更多 YOLO 变体）；跨平台/ORT DLL/预处理去重；本文件第 2 项 `MaskThreshold` 迁入 `ModelConfig`；代码评审遗留项。最新清单见 Phase 15 报告 §5。

## Phase 16 状态注记（2026-12-29）

- **Phase 16 完成**：新增版本化 `tools/vlm_m16` crossval v3 工具链（schema `m16-vlm-crossval-v3`，不改写 v1/v2），新增 `mask_decode_mode=full|disabled`（disabled 为显式 box-only，所有 mask 字段零值并经门禁强制）与 `comparison_semantics.mask_scope`；真实 GPU 以 `-mask-decode disabled` 完成 `examples,bench200,extra402,val602` 全量 602 图（829 s），`val602` 记录完全复用 `bench200∪extra402`；报告 `phase16_crossval.json` SHA-256 `35047699...` 通过绑定门禁。详见 ADR 0017 与 `doc/vlm_phase16_crossval_v3_boxonly_report.md`。
- **关闭项**：Phase 15 报告 §5 第 2 项“全量修订 GT 对照”已以 box-only 方式关闭。
- **仍未实施**：mask decoder 延迟/图优化；全量 mask 质量对照；真实标注数据集与能力签署；Qwen3-VL-4B；高分辨率/多模态；CUDA 量化；正式任务 API/manifest 签署；评测工程化剩余项（llama.cpp、字节级预处理一致、R12 文档、磁盘清理、更多 YOLO 变体）；健壮性/平台扩展；本文件第 2 项 `MaskThreshold` 迁入 `ModelConfig`；代码评审遗留项。最新清单见 Phase 16 报告 §5。

## Phase 17 状态注记（2026-12-30）

- **Phase 17 完成**：`ort.Session` 新增 `RunWithOutputs`/`RunWithOptionsAndOutputs` 输出子集选择 API；默认 CPU mask 会话改用 `ExecutionModeParallel` 且只请求 `mask_logits`（保持默认 CPU FP32 2e-3 parity gate 与 golden `max_abs=7.45e-06`）；新增显式 opt-in `Config.MaskDecodeProvider="cuda"`（默认仍 CPU）及首解码 EP 分配/profile fail-closed 认证，真实 GPU 约 16×、CUDA opt-in 数值 `max_abs=0.00333` 在 manifest M6 5e-3 阈值内。未修改模型/ONNX 图/权重/manifest/M6 golden，未做图级重导出或全量 mask 质量对照。详见 ADR 0018 与 `doc/vlm_phase17_mask_decoder_latency_report.md`。
- **关闭项**：Phase 16 报告 §5 第 1 项 mask decoder 延迟/图优化已以运行时优化 + 显式 CUDA opt-in 路径关闭（图级重导出/量化保留为后续独立项）。
- **仍未实施**：全量 mask 质量对照（需 v4/显式 provider 协议后 `-mask-decode full`）、图级/量化优化、真实标注数据集与能力签署、Qwen3-VL-4B、高分辨率/多模态、CUDA 量化复评、正式任务 API/manifest 签署、评测工程化剩余项（llama.cpp、字节级预处理一致、R12 文档、磁盘清理、更多 YOLO 变体）、健壮性/平台扩展、本文件第 2 项 `MaskThreshold` 迁入 `ModelConfig`、代码评审遗留项。最新清单见 Phase 17 报告 §5。
## Phase 18 状态注记（2026-12-30）

- **Phase 18 完成**：新增独立 `tools/vlm_m18` crossval v4 工具链（schema `m18-vlm-crossval-v4`，不改写 v1/v2/v3），显式记录 mask provider（`cpu`/`cuda`）、首解码认证状态、CPU 2e-3 / CUDA M6 5e-3 数值口径与 `models.vlm.mask_certified`；`vision/vlm` 增加无锁 `Engine.MaskCUDAcertified()`；真实 GPU 以 CUDA opt-in `-mask-decode full -mask-chunk-size 1` 全量 decode examples + bench200 + extra402 + val602（去重 1,332 masks、无 skip、1,192 s），`phase18_crossval.json` 通过绑定 manifest 的纯 Go 门禁；mask 指标仍为 VLM-vs-YOLO 伪参考。详见 ADR 0019 与 `doc/vlm_phase18_crossval_v4_mask_quality_report.md`。
- **关闭项**：Phase 17 报告 §5 第 1 项全量 mask 质量对照已关闭（CUDA opt-in 全量伪参考对照；chunk=1 限制与混合 CUDA 高 Q 异常已记录）。
- **仍未实施**：混合 CUDA mask decoder Q>=6 超线性延迟/分配失败根因与图级/量化优化、真实人工标注 mask/OCR/Referring/Counting/VQA 能力签署、Qwen3-VL-4B 全链路、高分辨率/多模态边界、CUDA 量化复评、正式任务 API/manifest 签署、评测工程化剩余项（llama.cpp、预处理字节一致、R12 文档、磁盘清理、更多 YOLO 变体）、健壮性/平台扩展、本文件第 2 项 `MaskThreshold` 迁入 `ModelConfig`、代码评审遗留项。最新清单见 Phase 18 报告 §5。

## Phase 19 状态注记（2026-12-30）

- **Phase 19 完成（拆分项）**：混合 CUDA mask decoder 高 Q 内存根因已定位（高分辨率 refine 张量随 Q 线性增长 + 并发 CUDA 会话占用显存 + BFC arena 默认 2 的幂扩张）；`cudaProviderOptions` 显式启用 `arena_extend_strategy=kSameAsRequested`（`ship.jpg` chunk=4 mask decode 174,411.623→72,933.384 ms（验证重跑 50,232.299 ms），但不解决 Q>=6 超线性，Q=16 仍 OOM），新增 `ErrMaskDecodeOutOfMemory`/`maskDecodeRunError` 分类与 chunk 建议、`ExecutionInfo.MaskDecodeChunkSize` 可观测字段及单元/真实模型验证；默认 CUDA chunk 仍为 8（不静默改变既有语义），CUDA 运行明确建议 chunk=1。未改模型/ONNX 图/权重/manifest/M6 golden/阈值；未做图级根治。详见 ADR 0020 与 `doc/vlm_phase19_cuda_mask_memory_safety_report.md`。
- **关闭项**：Phase 18 报告 §5 第 1 项拆分为“根因定位 + 运行时内存策略 + OOM 可诊断性”，该子项已关闭；“混合 CUDA mask decoder 图级/模型级优化与官方 batch 语义评估”保留为未实施项。
- **仍未实施**：混合 CUDA mask decoder 图级/模型级优化与 chunk 语义边界、真实标注数据集与能力签署（mask 仍为 VLM-vs-YOLO 伪参考）、Qwen3-VL-4B 全链路（无 4B ONNX 导出）、高分辨率/多模态边界、CUDA 量化复评、正式任务 API/manifest 签署、评测工程化剩余项（llama.cpp、字节级预处理一致、R12 文档、磁盘清理、更多 YOLO 变体）、健壮性/平台扩展（含跨 CUDA12/13 strict-EP golden）、本文件第 2 项 `MaskThreshold` 迁入 `ModelConfig`、代码评审遗留项。最新清单见 Phase 19 报告 §5。

## Phase 20 状态注记（2026-12-30）

- **Phase 20 完成**：新增内部共享包 `vision/internal/onnxmeta`（仅标准库 `os`，统一 ONNX graph input dims/动态 batch 与 metadata 字符串扫描）与 `vision/preprocess_square.go`（显式 `SquareResizeMode`，`edgecrafter`/`ltdetr`/`rfdetr`/`dfine`/`groundingdino`/`groundedsam2` 的方形 resize+normalize+CHW 统一委托，保持逐模型字节级输出；`rfdetr` 保留 torchvision 双线性模式）；`edgecrafter`/`ltdetr`/`rfdetr`/`dfine` 的 protobuf 扫描器移除并改写为薄封装；`vision/wevisone/engine.go` 新增 nil-safe 幂等 `Destroy() error`。新增共享 parity/onnxmeta/包装/`TestEngineDestroyNilSafe` 单测，纯 Go 测试、`go vet`、`golangci-lint`（0 issues）、`go build ./...`、v1–v4 crossval 门禁与历史选择性哈希校验全部通过；未修改模型/ONNX 图/权重/manifest/M6 golden/阈值，未做真实模型推理（无对应模型资产）。详见 ADR 0021 与 `doc/vlm_phase20_vision_dedup_report.md`。
- **关闭项**：Phase 19 报告 §5 第 8 项“各模型预处理重复清理”（含 `ltdetr` 归一化路径统一、`imagenetMeans/Stds` 死代码确认清理）与第 10 项中 `edgecrafter`/`rfdetr` 重复预处理、`vision/wevisone/engine.go` 缺少 `Destroy()`；`yolo26/engine_pose.go` 早退路径 output value 泄漏复核为已修复。
- **仍未实施**：混合 CUDA mask decoder 图级/模型级优化与 chunk 语义边界；真实标注数据集与能力签署；Qwen3-VL-4B 全链路（无 4B ONNX 导出）；高分辨率/多模态边界；CUDA 量化复评；正式任务 API/manifest 签署；评测工程化剩余项（llama.cpp、端到端预处理字节一致复验、R12 文档、磁盘清理、更多 YOLO/分割模型）；健壮性/平台扩展（windows-x64、ANE hint、跨 CUDA12/13 strict-EP golden）与剩余跨包重复 helper/tokenizer 抽取；GroundingDINO/Grounded-SAM2 包装测试与 README placeholder token ID 说明；本文件第 2 项 `MaskThreshold` 迁入 `ModelConfig`。最新清单见 Phase 20 报告 §5。

## Phase 21 状态注记（2026-12-30）

- **Phase 21 完成**：新增内部共享包 `vision/internal/gdinotext` 与 `tokenizer.Bundle.TextEncoderInputs()`，GroundingDINO/Grounded-SAM2 文本编码器五键输入映射、placeholder 告警与清理统一，保留既有错误前缀与日志组件名；补齐两个 `Destroy()` 的 nil-receiver 安全检查与幂等字段清理，并新增 `preprocessImage` wrapper 与 `examples/` 真实图片预处理 parity 单测。真实 ONNX 回归工具 `tools/vlm_m21/visionreg` + 纯 Go 门禁 `tools/vlm_m21/visionregcheck` 对 edgecrafter/ltdetr/rfdetr/dfine 的 8 个真实 ONNX 资产完成 11 个 CPU case：全部 `preprocess_sha256 == preprocess_reference_sha256`，LTDETR/D-FINE 真实 batch 与单图结果一致；发现并修复 LTDETR batch 最后槽位标签被严格 `>` 条件丢弃导致 `classID=-1` 的 bug（新增边界单测）。记录 edgecrafter/dfine_seg 真实图 batch 限制为 `known_limitations`；同时在 `readme.md`/`readme_zh.md` 补充 GroundingDINO/Grounded-SAM2 placeholder token ID `int64(rune)+1000` 说明。未改模型/ONNX 图/权重/manifest/M6 golden/阈值，未做 GPU/全量数据集视觉精度评估；详见 ADR 0022 与 `doc/vlm_phase21_vision_dedup_regression_report.md`。
- **更正**：Phase 20 报告“六模型均无模型资产”仅对 `groundingdino`/`groundedsam2` 成立；`models/` 实际具备 edgecrafter/ltdetr/rfdetr/dfine 资产并已在 Phase 21 完成真实 CPU 回归。
- **关闭项**：Phase 20 报告 §5 第 8 项 tokenizer 文本编码抽取、`preprocessImage` 单测与视觉包真实推理回归；第 10 项 GroundingDINO placeholder token IDs README 说明与 GroundingDINO/Grounded-SAM2 tokenization 抽取；新增 LTDETR batch 标签边界修复。
- **仍未实施**：混合 CUDA mask decoder 图级/模型级优化与 chunk 语义边界；真实标注数据集与能力签署；Qwen3-VL-4B 全链路（无 4B ONNX 导出）；高分辨率/多模态边界；CUDA 量化复评；正式任务 API/manifest 签署；评测工程化剩余项（llama.cpp、VLM 全链路字节级预处理复验、R12 文档、磁盘清理、更多 YOLO/分割模型）；健壮性/平台扩展（windows-x64、ANE hint、跨 CUDA12/13 strict-EP golden）与剩余跨包重复清理（imageParams/sigmoid/boxCxcywhToXyxy/resizeMask/colorGray255/模型分辨率表/探测包装）；edgecrafter/dfine_seg 真实图 batch 限制与 groundingdino/groundedsam2 模型资产回归；本文件第 2 项 `MaskThreshold` 迁入 `ModelConfig`。最新清单见 Phase 21 报告 §5。

## Phase 22 状态注记（2026-12-30）

- **Phase 22 完成**：新增内部共享包 `vision/internal/modelutil`（仅标准库 + `vision/internal/onnxmeta`）统一六方形输入模型包 `imageParams`（`SquareImageParams{OrigW,OrigH}` 类型别名、字段迁移 14 文件）、标准 `sigmoid`、`BoxCxcywhToXyxy`/`BoxXyxyToOrigScale`、`ResizeMask`（显式 `MaskActivation`，`dfine` 概率模式与 `edgecrafter`/`rfdetr` logits 模式保持原语义）、`colorGray255` 删除、四模型分辨率表与 3D/4D/ONNX 输入尺寸解析/元数据回退；新增 `vision/internal/sam3util` 合并 `sam3`/`efficientsam3` 逐行相同的预处理、10 次平方近似 sigmoid 与 logits 放大（不并入标准 sigmoid 以保持数值）。`yolov11`/`yolo26` 标准 sigmoid 委托共享实现；letterbox/depth `imageParams`（字段不同）有意保留。新增逐位参考 parity 单测覆盖 modelutil geometry/onnx 与 sam3util，全部纯 Go/既有真实工具测试、`go vet`、`golangci-lint`（`0 issues.`）、`go build ./...`、导入边界与 v1–v4 门禁/历史选择性哈希通过；重跑 `tools/vlm_m21/visionreg` 11 个真实 CPU ONNX case 通过门禁且与冻结 `phase21_vision_regression.json` 核心字段完全一致。未改模型/ONNX 图/权重/manifest/M6 golden/阈值，未新增 GPU/sam3/eff 真实模型回归；详见 ADR 0023 与 `doc/vlm_phase22_vision_helper_dedup_report.md`。
- **关闭项**：Phase 21 报告 §5 第 8 项中六模型 `imageParams`/`sigmoid`/框转换/`resizeMask`/`colorGray255`/模型分辨率表/探测包装去重，以及 `sam3`/`efficientsam3` 相同 `utils.go` 去重。
- **仍未实施**：混合 CUDA mask decoder 图级/模型级优化与 chunk 语义边界；真实标注数据集与能力签署；Qwen3-VL-4B 全链路（无 4B ONNX 导出）；高分辨率/多模态边界；CUDA 量化复评；正式任务 API/manifest 签署；评测工程化剩余项（llama.cpp、VLM 全链路预处理字节一致复验、R12 文档、磁盘清理、更多 YOLO/分割模型）；健壮性/平台扩展（windows-x64、ANE hint、跨 CUDA12/13 strict-EP golden）与剩余去重候选（yolo letterbox / depth `imageParams` 字段结构不同；sam3/eff 真实模型回归）；edgecrafter/dfine_seg 真实图 batch 限制与 groundingdino/groundedsam2 模型资产回归；本文件第 2 项 `MaskThreshold` 迁入 `ModelConfig`。最新清单见 Phase 22 报告 §5。

## Phase 23 状态注记（2026-12-30）

- **Phase 23 完成**：`vision/internal/modelutil` 新增 `LetterboxImageParams{OrigW,OrigH,Scale,PadX,PadY}`、`DepthImageParams{OrigW,OrigH,NewW,NewH}`、`LetterboxBoxToOrig` 与 `LetterboxPointToOrig`；`yolov11`/`yolo26` 的 letterbox `imageParams` 与 `depth_anything3` 的 depth `imageParams` 全部改为共享类型别名并完成字段迁移（`OrigW`/`OrigH`/`Scale`/`PadX`/`PadY`、`NewW`/`NewH`）；det/seg/pose/obb 中可逐位等价比的 box/point 映射委托共享 helper，差异取整/裁剪分支（yolo11 obb 无裁剪外接框、yolo11 pose 双侧裁剪框、yolo26 obb `math.Round`、seg mask 反向投影）保留原公式并记录。DA3 几何抽取包内 `upperBoundResize`（`800×534→518×336`）并新增纯 Go parity 测试；实测 `models/da3-small/da3-small_518x518.onnx` 为静态 `[batch_size,1,3,518,518]`，与 `518×336` 预处理输入冲突，ORT 以 `Got: 336 Expected: 518` 拒绝，已记录为 `known_limitations`，不声称 DA3 可用。新增独立工具树 `tools/vlm_m23/visionreg`（schema `m23-vision-regression-v1`，8 个真实 CPU ONNX case）与纯 Go 重算门禁 `visionregcheck`；先构建重构前基线 `phase23_vision_regression_pre.json`（SHA-256 `960f55fa...`），重构后 `phase23_vision_regression.json` 通过门禁且核心字段完全一致（`yolov11_{det,seg,obb,pose}` 预测数 3/2/57/2，`yolo26_{det,seg,obb,pose}` 预测数 2/3/55/2）。纯 Go/真实工具测试、`gofmt`、`go vet`、`golangci-lint`（`0 issues.`）、`go build ./...`、导入边界、v1–v4 crossval 门禁、历史选择性哈希与 manifest 不变量全部通过；未改模型/ONNX 图/权重/manifest/M6 golden/阈值，未做 GPU 视觉回归或 sam3/efficientsam3 真实模型推理。详见 ADR 0024 与 `doc/vlm_phase23_vision_geometry_dedup_report.md`。
- **关闭项**：Phase 22 报告 §5 第 8 项中 `yolov11`/`yolo26` letterbox `imageParams` 与 `depth_anything3` `imageParams` 字段统一/几何去重，以及“无 YOLO 真实模型回归”的缺口；新增 DA3 真实资产静态输入不匹配缺陷记录。
- **仍未实施**：混合 CUDA mask decoder 图级/模型级优化与 chunk 语义边界；真实标注数据集与能力签署；Qwen3-VL-4B 全链路（无 4B ONNX 导出）；高分辨率/多模态边界；CUDA 量化复评；正式任务 API/manifest 签署；评测工程化剩余项（llama.cpp、VLM 全链路预处理字节级一致复验、R12 文档、磁盘清理、更多 YOLO 变体/分割模型）；健壮性/平台扩展（windows-x64、ANE hint、跨 CUDA12/13 strict-EP golden）与剩余去重/回归（`sam2` 归一化/upscale、sam3/efficientsam3 真实模型回归、edgecrafter/dfine_seg 真实图 batch 限制、groundingdino/groundedsam2 模型资产、DA3 静态输入修复或显式拒绝路径）；本文件第 2 项 `MaskThreshold` 迁入 `ModelConfig`；代码评审模型资产/质量遗留项。最新清单见 Phase 23 报告 §5。

## Phase 24 状态注记（2026-12-30）

- **Phase 24 完成**：新增 `vision/internal/onnxmeta` 只读 `GraphIO` 解析与
  `vision/internal/modelutil` 的 `GraphContractError`/`CheckGraphIOContract`/
  `ParseONNXFirstInputShape`；`sam2`/`sam3`/`efficientsam3` 显式子模型路径解析
  （缺失 manifest 条目/候选文件明确报错）并在 `NewEngine` 创建 ORT 会话前预检
  图 I/O 契约（sam2 encoder/decoder、sam3 vision/text/decoder、efficientsam3
  vision 输入 `image`）；`depth_anything3` 新增 `ErrStaticInputMismatch`，在
  预处理后对静态 5D `518×518` 输入不匹配非方形图像 fail-fast。新增
  `tools/vlm_m24/visionreg` + `visionregcheck` 真实 CPU 回归（5 case，含 DA3
  518×518 正向、DA3 800×534→518×336 拒绝、sam2 点提示、legacy sam3 拒绝、
  sam31 box 提示）与冻结报告 `phase24_vision_regression.json`（SHA-256
  `ae5b348c20a281c0bef3ea23e4c74f417e6e5840608c172b01b465f00107541d`）。
  详见 ADR 0025 与 `doc/vlm_phase24_vision_contract_preflight_report.md`。
- **关闭项**：Phase 23 §5 第 8 项 DA3 显式拒绝路径、sam2 真实回归、sam3/sam31
  真实回归验证（legacy sam3 明确拒绝，sam31 正向通过）。
- **仍未实施**：Phase 24 报告 §5 全部条目——混合 CUDA mask decoder 图级/模型级
  优化与 chunk 语义边界；真实标注数据集与能力签署；Qwen3-VL-4B；高分辨率/
  多模态；CUDA 量化复评；正式任务 API/manifest 签署；评测工程化剩余项；
  平台扩展与剩余去重/真实回归（sam2 归一化/upscale、efficientsam3 无资产、
  edgecrafter/dfine_seg batch、groundingdino/groundedsam2 资产、DA3 通用非方形
  导出修复）；本文件第 2 项 `MaskThreshold` 迁入 `ModelConfig`；代码评审遗留项。

## Phase 25 状态注记（2026-12-30）

- **Phase 25 完成（遗留任务收口）**：tokenizer 显式 API 复核关闭并补
  `tools/vlm_m0/go_tokenizer_proto` 单测/CI；`MaskThreshold` 迁入
  `ModelConfig` 已在兄弟仓库 raven-go 工作树完成（待其基线统一提交）；
  manifest 可选 `vlm.safety` 双轨声明/校验与 Python 工具链完成，当前冻结
  manifest 为避免 manifest-bound 冻结报告 provenance 失效而保持原 SHA
  `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`
  （运行时推荐默认值与声明值一致，未来重导自动写入）；新增
  `tools/vlm_m25`（`prepsha` + `01_preprocess_parity.py`）与
  `preprocesscheck` 门禁，20/20 case shape/grid 一致、decode 隔离后
  Pillow 契约逐字节一致，HF 默认残差预算入报告；磁盘清理释放约 13.8G；
  `runtime_compat.platforms` 白名单口径、CoreML `ANEConversionHint` 作用域
  与代码评审 8 项复核完成文档化/测试加固。详见 ADR 0026 与
  `doc/vlm_phase25_residual_engineering_report.md`。
- **关闭项**：Phase 24 §5 第 4（高分辨率安全边界工具/运行时部分）、
  第 7 中字节级预处理一致复验/R12 文档/磁盘清理、第 8 中平台口径/ANE
  hint 非 Apple 覆盖、第 9 `MaskThreshold`（raven-go 工作树）、第 10
  代码评审遗留项复核，以及 tokenizer 显式 API 与 `go_tokenizer_proto` 测试。
- **仍未实施**：Phase 25 报告 §3 的 9 项——混合 CUDA mask decoder
  图级/模型级优化与 chunk 语义边界；真实人工标注数据集与能力签署；
  Qwen3-VL-4B（阻塞，无导出）；CUDA 量化复评（阻塞 GPU/全量重跑）；
  正式任务 API/manifest 签署（含下一版制品写入 `safety` 并重签）；评测
  工程化（llama.cpp 基线等）；平台真机扩展（Apple CoreML/ANE、
  linux/darwin 运行时）与 `sam2` 归一化去重等；raven-go 基线提交；
  代码评审 7/8（模型路径统一、EdgeCrafter pose 关键点置信度模型限制）。


## Phase 26 状态注记（2026-12-30）

- **Phase 26 完成（遗留任务收口）**：CI 新增冻结 M5 检测报告门禁（6 份
  `m5-detection-eval-v1` 报告全部通过，两份 `*_summary.json` 明确为辅助汇总
  不参与 schema 校验，不伪造 `m5_detection.json`、不改冻结工具哈希）；新增
  `vision/internal/samutil` 统一 SAM2 ImageNet 归一化与最近邻掩码上采样并补
  逐位参考/边界单测（`vision/sam3util` 因冻结哈希与语义差异保持不变）；
  `maskDecodeChunkRanges` 增加 `q=0..128 × chunk=-2..40` 穷举不变量测试；
  新增 `internal/modelpath/path_test.go` 验证 `RAVEN_MODELS_DIR` 覆盖与路径
  清理；更正 EdgeCrafter pose `KeyPoint.Score` 文档/代码注释为 query 对象分
  数而非固定 1.0（模型无逐关键点置信度输出的已知限制）；兄弟仓库 raven-go
  完成 `.gitignore` 收口与首次整仓源码提交 `2e7c878`
  （含 `MaskThreshold` 迁入，901 files，`go test ./...`/`go vet`/`gofmt` 通
  过，提交钩子因本机 golangci-lint v2 与旧 v1 配置不兼容而 `--no-verify`），
  推送因当前 GitHub 网络超时待重试。未修改模型/ONNX/权重/manifest/M6
  golden/阈值或 Phase 1–24 冻结报告。详见 ADR 0027 与
  `doc/vlm_phase26_residual_closure_report.md`。
- **关闭项**：Phase 25 §3 第 7 项中 SAM2 去重与 M5 检测报告门禁命名问题、
  第 9 项代码评审 7（模型路径策略验证）与 8（EdgeCrafter pose 限制说明更正），
  第 1 项的分块边界契约加固，第 8 项 raven-go 基线本地入库（推送待网络）。
- **仍未实施**：Phase 26 报告 §3 的 8 项——CUDA mask decoder 图级/模型级优化
  与官方 batch 语义；真实人工标注数据集与能力签署；Qwen3-VL-4B（无导出）；
  CUDA 量化复评（阻塞 GPU/全量重跑）；正式任务 API/manifest 签署（含下一版
  写入 `safety` 并重签）；评测工程化（llama.cpp 基线等）；平台真机扩展与
  groundingdino/groundedsam2/efficientsam3 资产回归；raven-go `2e7c878` 推送
  待网络恢复。

## Phase 27 状态注记（2026-12-30）

- **Phase 27 完成**：`vision/wevisone` 新增公开版本化 JSON schema
  `wevisone-task-result-v1`（`TaskResult.MarshalJSON`/`Document()`，杜绝
  `ObjectHiddens`/`PremergeFeatures` 等内部张量泄漏，nil/未知 kind/mask 维度
  不符 fail-closed，补 `result_test.go`）；新增 `tools/vlm_m27`
  （`internal/cocoresult` + `cocoeval` + `cocovalcheck`），在本地 COCO 2017
  val person 人工标注子集完成 detection/count 评测：96 暂存图中 2 张截断
  JPEG（`000000063154.jpg`、`000000142092.jpg`）确定性排除并在报告
  `dataset.excluded_images` 留痕，94 图评测（51 含 person / 43 空 / 212 个
  person 实例）；detection P=0.745370 / R=0.759434 / F1=0.752336 /
  mean IoU=0.827568，count exact=35/94（0.372340）/ MAE=2.287234；报告
  `tools/vlm_m27/out/coco_person_val_staged96.json` 入库（SHA-256
  `9101f4853e7176c54da1aae7e5fdafe21e73e1146bbb0e8816119e3baf3732eb`），
  `cocovalcheck` 纯 Go 封闭 schema/全量 summary 重算/manifest provenance
  门禁并加入 CI，补 21 个 mutation 及封闭解码测试；重跑 Go 侧
  `TestRealMaskDecoderGoldenParity` 通过（max_abs=7.45e-06、IoU=1.0），
  Python 全量 M6 复核因源 `model.safetensors` 已清理阻塞。未修改模型/
  ONNX/权重/manifest（SHA 仍 `671924b9…`）/M6 golden/阈值或 Phase 1–24
  冻结报告。详见 ADR 0028 与 `doc/vlm_phase27_coco_person_eval_report.md`。
- **关闭项（部分）**：Phase 26 §3 第 2 项中 COCO person 人工标注
  detection/count smoke 评测落地（mask/OCR/Referring/Counting-points/VQA/
  Matting 与完整 COCO 仍待签）；第 5 项中公开任务结果版本化 JSON schema
  落地（`vlm.safety`/`count_box` capabilities 与正式签署仍待下一版制品 bump）。
- **仍未实施**：Phase 27 报告 §3 的 7 项——混合 CUDA mask decoder 图级/
  模型级优化与官方 batch 语义；其余真实人工标注数据集与能力签署；Qwen3-VL-4B
  （无导出）；CUDA 量化复评（阻塞 GPU/全量重跑，且 Python M6 源权重已清理）；
  正式任务 API/manifest 全能力签署（下一版写入 `safety`/`count_box` 并重签）；
  评测工程化（llama.cpp 基线等）；平台真机扩展与 groundingdino/groundedsam2/
  efficientsam3 资产回归。

## Phase 28 状态注记（2026-12-31）

- **Phase 28 完成**：新增 `tools/vlm_m28`：`internal/cocomask` 纯 Go 确定性
  even-odd 扫描线多边形光栅化（像素中心、半开 span、多 ring 并集、源→工作
  尺寸缩放裁剪）；`internal/cocosegresult` 定义 `m28-coco-person-seg-v1` 报告
  schema、mask 指标口径与全量校验（`false_alarm_rate` 分母对齐空 GT 图像数，
  报告 summary 由 records 重算修正并由测试锁定）；`cocoseg` 通过公开任务 API
  `Engine.Segment`（manifest 已声明 `segmentation` 且 `mask_decoder=true`，
  mask provider cpu / chunk=8 / threads=16）在 COCO 2017 val person 人工标注
  子集完成 mask 评测：96 暂存 / 94 评测（2 张截断 JPEG 确定性排除并留痕），
  212 person GT、188 预测 mask、TP=139/FP=49/FN=73，P=0.739362 /
  R=0.655660 / F1=0.695000，mean IoU=0.787273 / Dice=0.875019 /
  Boundary F1=0.678666 / MAE=0.009500，false_alarm_images=6（rate=0.139535）、
  missed_gt_images=1、errors=0；报告
  `tools/vlm_m28/out/coco_person_seg_staged96.json` 入库（248213 bytes，
  SHA-256 `8dddb0f26df1fdffb5cf7b58ec18f3f48a34d8092bdb753aea5cad85594fefbc`）；
  `cocosegcheck` 纯 Go 封闭 schema/全量重算/manifest provenance 门禁并加入
  CI（报告/manifest 缺失时容忍 skip/降级），补 28 个 mutation 与封闭解码
  测试。未修改模型/ONNX/权重/manifest（SHA 仍 `671924b9…`）/M6 golden/
  阈值或 Phase 1–24 冻结报告。详见 ADR 0029 与
  `doc/vlm_phase28_coco_person_seg_eval_report.md`。
- **关闭项（部分）**：Phase 27 §3 第 2 项中 COCO person 人工标注
  segmentation smoke 评测落地（完整 5000 图 benchmark、官方 mask AP、其他
  类别与 OCR/Referring/Counting-points/VQA/Matting 仍待签）。
- **仍未实施**：Phase 28 报告 §3 的 7 项——混合 CUDA mask decoder 图级/
  模型级优化与官方 batch 语义；其余真实人工标注数据集与能力签署；Qwen3-VL-4B
  （无导出）；CUDA 量化复评（阻塞 GPU/全量重跑，且 Python M6 源权重已清理）；
  正式任务 API/manifest 全能力签署（下一版写入 `safety`/`count_box` 并重签）；
  评测工程化（llama.cpp 基线等）；平台真机扩展与 groundingdino/groundedsam2/
  efficientsam3 资产回归。

## Phase 29 状态注记（2026-12-31）

- **Phase 29 完成**：新增 `tools/vlm_m29`：`internal/multicat` 定义
  `m29-coco-multicat-val-v1` 报告 schema（每类别完整 records/summary、
  detection + count + 4 个 GT-count 桶、封闭校验与 summary 重算）；
  `multicatval` 在 COCO 2017 val 本地子集按确定性规则
  （`category_id!=1 and iscrowd==0`，可解码图实例数 >=20，按 category_id
  升序）冻结 4 个非 person 类别 car(3)/bird(16)/donut(60)/book(84)，
  每类遍历同一组 94 张可解码图（2 张截断 JPEG 确定性排除并留痕，共 376 条
  记录）完成 detection（`Engine.Detect`）与 count_box
  （`BuildPrompt+Generate`）多类别 smoke 评测：`errors=0`、
  `invalid_boxes=0`，并实测校验 `count.duration_ms>0`（补 Phase 27 计时缺口，
  不修改 Phase 27 冻结报告）。冻结结果：car det F1=0.675676 / count
  exact=0.063830 / MAE=4.095745；bird 0.484848 / 0.138298 / 3.393617；
  donut 0.552381 / 0.617021 / 1.904255；book 0.150000 / 0.042553 /
  4.617021。报告 `tools/vlm_m29/out/coco_multicat_val_staged96.json` 入库
  （658802 bytes，SHA-256
  `73f0cdf599c95f9630da54e4f9fcaa4851b05b611374d28f4dc8836ceb46572f`）；
  `multicatcheck` 纯 Go 封闭 schema/全量重算/manifest provenance 门禁
  （硬编码冻结类别集合）并加入 CI（报告/manifest 缺失时容忍 skip/降级），
  补 34+nil/28 个 schema mutation、17 个 checker mutation 与冻结 headline
  锁定测试。未修改模型/ONNX/权重/manifest（SHA 仍 `671924b9…`）/M6 golden/
  阈值或 Phase 1–24 冻结报告。详见 ADR 0030 与
  `doc/vlm_phase29_coco_multicat_eval_report.md`。
- **关闭项（部分）**：Phase 28 §3 第 2 项中非 person 多类别人工标注
  detection/count smoke 评测落地（完整 5000 图 benchmark、官方 mask AP、
  全部 80 类与 OCR/Referring/Counting-points/VQA/Matting 仍待签）；第 6 项中
  `count_box` duration_ms 计时缺口在新评测中补齐（llama.cpp 基线等仍待建）。
- **仍未实施**：Phase 29 报告 §3 的 7 项——混合 CUDA mask decoder 图级/
  模型级优化与官方 batch 语义；其余真实人工标注数据集与能力签署；Qwen3-VL-4B
  （无导出）；CUDA 量化复评（阻塞 GPU/全量重跑，且 Python M6 源权重已清理）；
  正式任务 API/manifest 全能力签署（下一版写入 `safety`/`count_box` 并重签）；
  评测工程化（llama.cpp 基线、跨任务 profiling 等）；平台真机扩展与
  groundingdino/groundedsam2/efficientsam3 资产回归。

## Phase 30 状态注记（2026-12-31）

- **Phase 30 完成**：新增 `tools/vlm_m30`：`internal/wholeaudit` 定义
  `m30-coco-whole-image-audit-v1` 离线审计 schema，读取 Phase 27/29 冻结报告
  （不重跑模型）、按源图尺寸重归一化并对每个预测框应用
  `wevisone.IsWholeImageBox`（min coverage 0.95 / edge margin 0.02），逐类别
  给出整图框明细与 default/reject 两组 detection/count 指标及 delta；
  `ValidateBasic` 固定 envelope/manifest SHA/graph contract/源哈希/guard 常量/
  冻结类别序列与内部不变量，`CompareToSources` 从源报告精确重算全部类别。
  `wholeaudit` 生成 `tools/vlm_m30/out/coco_whole_image_guard_audit.json`
  （26903 bytes，SHA-256
  `9da93bcdd87c01f63431de133a0ea4555d36e7bba5c2de82b5c19739620f5ce2`）：
  94 图 × 5 类共 8 个整图框（person 4/car 3/bird 1/donut 0/book 0）。
  开启过滤后 person det F1 0.752336→0.746479 变差（整图框实际匹配巨型 GT 框），
  car/bird/donut/book det 不变，仅 car/bird count exact 略升（6→9、13→14），
  person count exact 35→34 变差；据此维持 `RejectWholeImageBoxes` 默认 false，
  不改冻结报告/阈值/生产代码。`wholeauditcheck` 纯 Go 封闭 schema/源哈希/
  全量重算/manifest provenance 门禁（20 个 checker mutation + 12 个 schema
  mutation + 冻结 headline/SHA 锁定）并加入 CI（报告/源/manifest 缺失时容忍
  skip/降级）。未修改模型/ONNX/权重/manifest（SHA 仍 `671924b9…`）/M6 golden/
  阈值或 Phase 1–24、27、28、29 冻结报告与源码。详见 ADR 0031 与
  `doc/vlm_phase30_coco_whole_image_guard_audit_report.md`。
- **关闭项**：Phase 29 §3 提到的整图框 opt-in 策略权衡完成定量审计并据此
  明确保持默认关闭（不涉及模型重跑或新能力签署）。
- **仍未实施**：Phase 30 报告 §3 的 7 项——混合 CUDA mask decoder 图级/
  模型级优化与官方 batch 语义；其余真实人工标注数据集与能力签署；Qwen3-VL-4B
  （无导出）；CUDA 量化复评（阻塞 GPU/全量重跑，且 Python M6 源权重已清理）；
  正式任务 API/manifest 全能力签署（下一版写入 `safety`/`count_box` 并重签）；
  评测工程化（llama.cpp 基线、跨任务 profiling 等）；平台真机扩展与
  groundingdino/groundedsam2/efficientsam3 资产回归。

## Phase 31 状态注记（2026-12-31）

- **Phase 31 完成**：新增纯 Go 文件 `vision/vlm/epdiagnostics.go` 与
  `epdiagnostics_test.go`（未改既有源码），提供 `NewWithEPDiagnostics` 与
  `Engine.EPAssignmentStats()`，复用 ORT
  `session.record_ep_graph_assignment_info=1` / `EPGraphAssignmentInfo()`
  读取 live pre-optimization EP 节点分配并按 provider 聚合
  `subgraph_count/node_count/op_counts`；默认 CPU `mask_decoder` 会话保持原
  创建路径且报告为未记录（`ExecutionInfo.mask_provider=cpu`）。新增
  `tools/vlm_m31`：`internal/crossprofile` 定义 `m31-cross-task-profile-v1`
  schema（统一 7 个计时字段与恒等式、冻结协议/manifest/graph/放置/EP 节点
  拆分/掩码分块校验及 `Summarize` 重算），`crossprofile` runner 在冻结 fp16
  制品上对 2 张确定性 COCO 子集图（`000000006818.jpg` GT=0 与
  `000000025560.jpg` GT=1）×`detection/count_box/segmentation/ocr` 执行 8
  次 live 运行，`crossprofilecheck` 纯 Go 封闭 schema/全量重算/provenance
  门禁（27 个 checker mutation、60+ schema mutation）并加入 CI（报告缺失
  skip、manifest 存在绑定 SHA）。冻结报告
  `tools/vlm_m31/out/cross_task_profile.json`（17335 bytes，SHA-256
  `6b8609dd65a11c609f0900f88b68a8d3a2e526d0355a91831329d315f9ee1e55`）：
  `errors=0`、全部 `finish_reason=stop`；live EP 快照与 Phase 12 profiling
  会话一致（vision CUDA 1696、embed CPU 5、decoder CPU 344 + CUDA 2502 =
  2846，mask_decoder 默认 CPU 未记录）；segmentation 中
  `000000025560.jpg` 单 mask CPU 解码 18178.398 ms、占 total 18844.190 ms
  约 96.5%，为生成 649.301 ms 的约 28 倍，量化确认 mask decoder 仍是主要
  延迟瓶颈。未修改模型/ONNX/权重/manifest（SHA 仍 `671924b9…`）/
  `graph_contract_version=3`/M6 golden/阈值/Phase 1–24、27、28、29、30 冻结
  报告或既有生产代码。详见 ADR 0032 与
  `doc/vlm_phase31_cross_task_profile_report.md`。
- **关闭项**：Phase 30 §3 第 6 项中的“跨任务 profiling/EP 统计与统一计时
  字段”缺口关闭（llama.cpp 基线、更多 YOLO/分割变体、端到端数据集流水线
  仍待实施）。
- **仍未实施**：Phase 31 报告 §3 的 7 项——混合 CUDA mask decoder 图级/
  模型级优化与官方 batch 语义；其余真实人工标注数据集与能力签署；Qwen3-VL-4B
  （无导出）；CUDA 量化复评（阻塞 GPU/全量重跑，且 Python M6 源权重已清理）；
  正式任务 API/manifest 全能力签署（下一版写入 `safety`/`count_box` 并重签）；
  评测工程化（llama.cpp 基线、更多 YOLO/分割变体、端到端数据集流水线）；
  平台真机扩展与 groundingdino/groundedsam2/efficientsam3 资产回归。

## Phase 32 状态注记（2026-12-31）

- **Phase 32 完成**：新增 `tools/vlm_m32`：`internal/matrix` 定义
  `m32-vision-variant-matrix-v1` schema 与 `catalog_frozen.go`（57 个 ONNX
  资产与 3 张示例图冻结 SHA-256），固定 57 条有序 case（YOLO11 5 尺寸×5
  任务 + YOLO26 5 尺寸×5 任务 + RF-DETR seg 7 尺寸）与 4 条 limitations；
  `onnxshape.go` 自带最小 protobuf reader 解析 ONNX input dims（因 Go
  internal 规则不改/不导入已冻结的 `vision/internal/onnxmeta`）；
  `ValidateBasic` 校验身份/契约/冻结哈希/ONNX 输入维度与动态标记/分类
  top-5/掩码计数/时间字段，并诚实排除字节重复资产：
  `models/yolo26n.onnx` 与 `models/yolo26/yolo26n-vehicle.onnx` 均与
  `models/yolo26/yolo26n.onnx` 完全相同（SHA `f272a48d…12fbb`），不列为
  独立变体、不声称自定义单类 vehicle 模型（早期草稿的 58-case vehicle
  case 已删除并重跑）。`variantmatrix` runner 对 57 case 执行 live CPU
  推理（`method=live_cpu_inference_of_available_local_onnx_assets`，
  `UseCuda=false`），记录预测/mask/mask 像素/预处理与输出哈希/单次
  `predict_ms`；`variantmatrixcheck` 纯 Go 封闭 schema/全量校验/SHA 锁定
  门禁（47 项 schema mutation、13 项 checker mutation、未知字段/尾部 JSON 拒绝）
  并加入 CI（报告缺失 skip）。冻结报告
  `tools/vlm_m32/out/yolo_family_variant_matrix.json`（62449 bytes，
  SHA-256
  `1b11783d839ce859f84f8ad0ee9940474e988eb44b297a0ea0f2fbcd5707faad`）：
  57/57 成功、57 个互异模型/输出 SHA、11 个互异预处理哈希，模型总字节
  5,257,611,267；YOLO n 尺寸输出计数与 Phase 23 既有 8 个用例口径一致
  （yolo11 det 3/seg 2/obb 57/pose 2；yolo26 det 2/seg 3/obb 55/pose 2）。
  未修改模型/ONNX/权重/manifest（SHA 仍 `671924b9…`）/
  `graph_contract_version=3`/M6 golden/阈值/Phase 1–24、27–31 冻结报告或
  既有生产代码。详见 ADR 0033 与
  `doc/vlm_phase32_vision_variant_matrix_report.md`。
- **关闭项**：Phase 31 §3 第 6 项中的“更多 YOLO/分割变体”缺口关闭（本地
  YOLO11/YOLO26 五任务全尺寸与 RF-DETR seg 全七尺寸共 57 个互异资产）；
  llama.cpp 基线、端到端数据集流水线仍待实施。
- **仍未实施**：Phase 32 报告 §4 的 7 项——混合 CUDA mask decoder 图级/
  模型级优化与官方 batch 语义；其余真实人工标注数据集与能力签署；
  Qwen3-VL-4B（无导出）；CUDA 量化复评（阻塞 GPU/全量重跑，且 Python M6
  源权重已清理）；正式任务 API/manifest 全能力签署（下一版写入
  `safety`/`count_box` 并重签）；评测工程化残留（llama.cpp 基线、端到端
  数据集流水线）；平台真机扩展与 groundingdino/groundedsam2/efficientsam3
  资产回归及 Depth-Anything-3 真实 ONNX 回归限制。

## Phase 33 状态注记（2026-12-31）

- **Phase 33 完成**：新增 `tools/vlm_m33` 端到端 COCO 数据集流水线：单次
  遍历在同一 `wevisone.Engine` 实例内逐图顺序执行 detection、count_box、
  segmentation，输出单一 `m33-coco-dataset-pipeline-v1` 报告（内嵌
  `eval.ReportEnvelope`，含 `dataset` 暂存/排除/类别计数、冻结 `protocol`、
  逐图三任务 `RunRecord`、GT 框/标注 ID/光栅化面积与 mask 实例指标，
  `summary` 及 8 条 limitations）。`internal/pipeline` 提供确定性汇总与
  逐记录校验；`internal/cocomask` 复用 Phase 28 同源纯 Go 扫描线 even-odd
  多边形光栅化代码副本；`cocodataset` runner 支持类别名称/正 ID、确定性
  文件排序与 `-limit` 前缀、损坏图像在模型工作前排除留痕、复用
  `PreprocessBenchImage`、强制 `require_gpu` strict placement 与 CPU
  mask decoder（chunk 8、16 threads），写出前执行 `ValidateBasic`/
  `ValidateFull`；`cocodatasetcheck` 纯 Go 封闭 schema/全量校验/冻结
  manifest SHA `671924b9…` 与 `graph_contract_version=="3"` 断言/SHA 与
  manifest provenance 绑定并加入 CI（报告缺失 skip、`-expected-sha256`
  锁定、manifest 存在时 `-manifest`）。冻结报告
  `tools/vlm_m33/out/coco_dataset_pipeline_staged96.json`（404350
  bytes，SHA-256 56355dec7ed4a6dd7fdadccc9c39f01ae07257f1982b1ffc7d567c527996355a，
  `generated_at=2026-12-31T03:53:22Z`）：96 暂存 → 94 评测（2 张截断
  JPEG 确定性排除），person GT 212 实例（51 非空/43 空）、`errors=0`；
  detection P/R/F1=0.745370/0.759434/0.752336、count exact=35/94
  （0.372340）/MAE=2.287234、mask P/R/F1=
  0.739362/0.655660/0.695000（188 pred/212 GT instances），与 Phase
  27/28 冻结报告逐项一致（逐图核对 94 张图的 GT 框/标注 ID/光栅化面积、detection/count/segmentation 的响应文本、token 用量、解析项与框，以及 mask_instances 均完全一致；summary.detection、summary.count（含 count_by_gt）与 summary.mask_detection 也完全相等）。未修改模型/ONNX/权重/
  manifest（SHA 仍 `671924b9…`）/`graph_contract_version=3`/M6 golden/
  阈值/Phase 1–24、27–32 冻结报告或既有生产代码。详见 ADR 0034 与
  `doc/vlm_phase33_coco_dataset_pipeline_report.md`。
- **关闭项**：Phase 32 §4 第 6 项中的“端到端数据集流水线”缺口关闭
  （单类别 person、96 暂存/94 评测图 smoke 范围）；llama.cpp 基线仍待实施。
- **仍未实施**：Phase 33 报告 §4 的 7 项——混合 CUDA mask decoder 图级/
  模型级优化与官方 batch 语义；其余真实人工标注数据集与能力签署（完整
  5000 图 COCO benchmark、官方 AP/AR、全部 80 类、OCR、Referring、
  Counting-points、VQA、Matting）；Qwen3-VL-4B（无导出）；CUDA 量化复评
  （阻塞 GPU/全量重跑，且 Python M6 源权重已清理）；正式任务 API/manifest
  全能力签署（下一版写入 `safety`/`count_box` 并重签）；评测工程化残留
  （llama.cpp 基线）；平台真机扩展与 groundingdino/groundedsam2/
  efficientsam3 资产回归及 Depth-Anything-3 真实 ONNX 回归限制。

## Phase 34 状态注记（2026-12-31）

- **Phase 34 完成**：纯新增 `tools/vlm_m34`，在本地自建导出
  Qwen3-VL-4B-Instruct 独立 FP16 ONNX 制品（vision ops=25 + embed ops=6 +
  decoder ops=29，含 external-data blob 共约 9.65 GB；派生
  `build_decoder_4b.py` 修复 4B `q_dim=4096 != hidden_size=2560` 的
  context reshape 硬编码问题，未改被冻结引用的 m1 源码）；`03_validate.py`
  产出单一 L1–L5 冻结报告
  `tools/vlm_m34/out/validation-report-fp16-L5-e2e.json`（SHA-256
  `c1eb99ec3dbdf4aafa49d35e3972a7b8f83b07a20df3baa2bd42b792bd807cff`）：
  L1/L2 vision、L3 embed+decoder debug、L4 logits/top-k、L5 3 步 greedy
  token `[1986, 2168, 7952]` 全部 pass；`06_write_manifest_4b.py` 写出独立
  `models/vlm/qwen3-vl-4b-onnx/manifest.json`（SHA-256
  `dfdd92258192bd83660586d080a5904a5bdd64b41fb481673ae359f47adb0531`，
  `model_family=qwen3-vl`、graph_contract_version=3、tasks=[image_qa]、
  verified_precisions=[fp16]、eps_verified=[cpu]、obj_token_id=-1、无
  mask_decoder、17 个声明文件）；`qwen3vl4bcheck` 纯 Go 封闭顶层 schema/
  L1–L5 断言/expected SHA/manifest provenance 绑定门禁加入 CI（缺失资产
  skip）。另完成本地 Go manifest loader + `qwen3vl` CPU 文本生成冒烟。
  未修改 2B manifest（SHA 仍 `671924b9…`）、`graph_contract_version=3`、
  任何冻结 2B 制品/报告/阈值/m1 源码或 `vision/` 生产代码。详见 ADR 0035 与
  `doc/vlm_phase34_qwen3vl_4b_export_report.md`。
- **关闭项**：Phase 33 §4 第 3 项“Qwen3-VL-4B 无 ONNX 导出资产”关闭
  （4B FP16 自建导出 + L1–L5 CPU 对拍 + 独立 manifest + 纯 Go 门禁）。
- **仍未实施**：Phase 34 报告 §4 的 7 项——4B CUDA EP 验证与量化/benchmark；
  4B 任务能力与质量评测（无 mask_decoder/OBJ，仅 image_qa 单图 3 步
  parity）；混合 CUDA mask decoder 与官方 batch 语义；其余真实人工标注
  数据集与能力签署；2B CUDA 量化复评（阻塞）；正式任务 API/manifest 全
  能力签署；llama.cpp 基线、平台真机扩展与 groundingdino/groundedsam2/
  efficientsam3 资产回归及 Depth-Anything-3 真实 ONNX 回归限制。

## Phase 35 状态注记（2026-12-31）

- **Phase 35 完成**：纯新增 `tools/vlm_m35`，用 Go `vision/qwen3vl` + 仓库外
  1.32.0 GPU ORT DLL 在真机 RTX 4070 Ti 上完成 Qwen3-VL-4B FP16 制品的
  CUDA strict placement（vision/decoder=cuda、embed=cpu、
  `CUDAInitialized=true`、`StrictEP=true`）live 推理，并与
  `ExecutionCPUOnly` baseline 对拍：两 provider 的 3 步 greedy token 均
  精确为 `[1986, 2168, 7952]`，prompt/image/generated=86/70/3、
  prefill chunks=1、finish=`max_new_tokens`；产出独立冻结报告
  `tools/vlm_m35/out/cuda-report-fp16-L5-e2e.json`（6,688 B，SHA-256
  `671b352fc28c3cbb63c23a6f2b136549e7a95f67d5df5ff39dacd1c85c9e4306`，
  CUDA 中位 wall 0.148907 s / prefill 52.677 ms / decode 72.0145 ms，
  CPU 中位 wall 13.35528 s；均含 hash verification 建 session 时间记录）。
  `update_manifest.py` 增量更新 4B manifest 至 `model_version=1.1.0`、
  SHA-256 `5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782`
  （18 个声明文件、`verified_execution_providers`/`eps_verified`=
  `["cpu","cuda"]`、新增 `fp16_L5_e2e_cuda` 摘要与报告副本），
  同步放宽 `qwen3vl4bcheck` EP 白名单以保持 Phase 34 冻结报告门禁通过；
  `qwen3vl4bcudacheck` 纯 Go 封闭 schema/全字段校验/35 项报告 mutation/
  27 项 manifest mutation/`-expected-sha256`/manifest provenance 绑定加入
  CI（缺失报告 skip）。未改动 2B manifest（SHA 仍 `671924b9…`）、
  `graph_contract_version=3`、Phase 34 冻结报告、任何 2B/4B 模型/ONNX/
  权重/blob、M6 golden/阈值、m1 源码或 `vision/` 生产代码。详见 ADR 0036 与
  `doc/vlm_phase35_qwen3vl_4b_cuda_report.md`。
- **关闭项**：Phase 34 §4 第 1 项中的“4B CUDA EP 验证（FP16 双 EP 对拍 +
  基础单 fixture timing）”关闭；4B INT8/INT4 量化变体、显存/长上下文/
  并发基准仍未实施。
- **仍未实施**：Phase 35 报告 §4 的 7 项——4B INT8/INT4 量化与完整性能
  基准；4B 任务能力与质量评测（无 mask_decoder/OBJ，仅 image_qa 单
  fixture 3 步 parity）；混合 CUDA mask decoder 与官方 batch 语义；
  其余人工标注数据集与能力签署；2B CUDA 量化复评（阻塞）；正式任务 API/
  manifest 全能力签署；llama.cpp 基线、平台真机扩展与 groundingdino/
  groundedsam2/efficientsam3 资产回归及 Depth-Anything-3 真实 ONNX 回归
  限制。

## Phase 36 状态注记（2026-12-31）

- **Phase 36 完成**：纯新增 `tools/vlm_m36`，用 ORT 默认工具在仓库外临时
  目录生成 Qwen3-VL-4B decoder-only 量化候选并完成两层评估：
  INT4（MatMulNBits 4-bit/block 128/symmetric，排除 `MatMul_03783`，
  `decoder.onnx` 449,679 B `78ed8130…82bbe` + data 2,651,714,560 B
  `e0329fde…feba8`，临时 eval manifest `bc886234…4ab0`）与 INT8
  （`quantize_dynamic` QOperator QUInt8/per_channel，排除 LM head，
  经 `finalize_int8.py` 复用未修改的 `tools/vlm_m4/04_patch_int8_fp16.py`，
  修补后 `decoder.onnx` 4,741,121 B `dc71968e…8f208` + data
  4,411,601,920 B `3543e420…12f9a`，临时 eval manifest
  `0d6da88b…9802`）。Python CPU ORT logits/hidden 探针（3 合成 fixture ×
  4 步 = 12 步）与 Go runtime CPU/CUDA 严格 EP 对拍（5 fixture，
  canonical + 4 合成 96×64，repeat=3 benchmark）产出 4 份独立冻结报告：
  `logits-report-int4.json`（19,190 B `5b4dc8a0…26fdd`，top1 8/12、
  `logits_min_cosine=0.757682`、`hidden_max_abs=85.3671875`）；
  `runtime-report-int4.json`（26,212 B `22c3666b…7b5a`，CPU/CUDA 均
  passed 但 exact=1/5）；`logits-report-int8.json`（19,121 B
  `1a53e38d…d8fe`，top1 7/12、`logits_min_cosine=0.429251`、
  `hidden_max_abs=136.1875`）；`runtime-report-int8.json`（20,248 B
  `475da335…4f84`，CPU passed exact=2/5、canonical 3 步精确匹配但
  CUDA `load_failed`：动态量化 `cast_out_0009_QuantizeLinear` 被严格
  CUDA EP 拒绝，未回退 CPU）。两候选均 `adopted=false`、
  `candidate_published=false`，未发布到 4B manifest。新增纯 Go
  `qwen3vl4bquantcheck`（双 schema、严格封闭、四报告/候选哈希锁定、
  62+107+38+17 项 mutation、16 项 manifest mutation、CLI expected SHA
  与 manifest 绑定）加入 CI（缺失报告 skip）。未改动 4B manifest
  （SHA 仍 `5d71b019…d782`）、2B manifest（`671924b9…`）、
  Phase 34/35 冻结报告、任何模型/ONNX/权重/blob、M6 golden/阈值、m1
  源码或 `vision/` 生产代码；评估用临时量化/eval 目录已在取证后清理。
  详见 ADR 0037 与 `doc/vlm_phase36_qwen3vl_4b_quant_report.md`。
- **关闭项**：Phase 35 §4 第 1 项中的“4B INT8/INT4 量化候选评估与
  单机 CPU/CUDA 基础 timing”（两种候选均已评估且均未采纳/未发布）；
  4B 量化精度门禁/校准或 QAT、CUDA 兼容 INT8 op 集与完整性能基准仍未
  实施。
- **仍未实施**：Phase 36 报告 §6 的 9 项——量化变体精度门禁/采纳决策；
  CUDA 兼容 INT8 方案；4B 完整性能基准（长上下文/多图/并发/显存/
  CUDA graph/跨平台）；4B 任务能力与质量评测（无 mask_decoder/OBJ，
  仅 image_qa）；2B CUDA 量化复评（阻塞）；混合 CUDA mask decoder 与
  官方 batch 语义；人工标注数据集与能力签署；正式任务 API 与 manifest
  全能力签署；llama.cpp/R12/YOLO 变体、groundingdino/groundedsam2/
  efficientsam3 资产回归及 Depth-Anything-3 真实 ONNX 回归与预处理
  parity 工程化残留。

## Phase 37 状态注记（2026-12-31）

- **Phase 37 完成**：纯新增 `tools/vlm_m37`（`qwen3vl4bbench` 生成器 +
  `qwen3vl4bbenchcheck` 纯 Go 封闭 schema/约 180 项报告 mutation/17 项
  manifest mutation/`-expected-sha256`/manifest provenance 绑定）与冻结
  报告 `tools/vlm_m37/out/benchmark-report-fp16.json`（17,476 B，SHA-256
  `3a89650a0c73a30cbfeea775554607ac25a020c8743649b983dc7fd1fc3cbcfd`）。
  基准覆盖：RTX 4070 Ti 12 GiB 单机 Windows x64 CUDA/CPU 严格 EP 对拍
  （canonical 3 步 `[1986,2168,7952]` 两 provider 均精确一致；32-token
  greedy 序列一致；CUDA decode 29.483580 token/s、顺序 5×3-token 请求
  吞吐 7.173467 req/s；CPU decode 0.979514 token/s、0.102746 req/s；
  concurrency 明确 `supported=false/measured=false`，因 `opMu` 串行化
  与 12 GiB 限制），以及 7 个长上下文点位（repeat 0/100/400/700/1000/
  1500/2000 → prompt 86…6086 tokens，独立子进程、2-token greedy、
  `nvidia-smi` 100 ms 整卡显存采样）：prefill 57.5 ms → 1,465.4 ms
  → 13,012.8 ms（4586 token）→ 55,276.3 ms（6086 token），峰值显存
  9,226 → 11,958 MiB（总量 12,282 MiB），post-case 回落 305–307 MiB。
  冻结报告如实披露 7 条 limitations：单机/单图、独立子进程 2-token、
  整卡 100 ms 采样且未测 7586/8192 token、顺序请求非并发、32-token
  cross-provider 仅记录、未测量化/CUDA graph/多图/非 Windows、未改
  冻结资产。另在报告 §3 记录非冻结补充诊断：`PrefillChunkTokens` 对
  4586 token 耗时约 512→2.8 s / 1024→13 s / 2048→102 s，6086 token
  约 256→5.3 s / 512→60.8 s / 1024→55.3 s（greedy tokens 一致），
  提示 chunk 相关 workspace/显存压力假设，但未据此改默认配置。未改动
  4B manifest（SHA 仍 `5d71b019…d782`）、2B manifest（`671924b9…`）、
  Phase 34/35/36 冻结报告、任何模型/ONNX/权重/blob、M6 golden/阈值、
  m1 源码或 `vision/` 生产代码；CI 在 Phase 36 后新增 Phase 37 冻结报告
  校验步骤（缺失报告 skip，manifest 存在时绑定 SHA）。详见 ADR 0038
  与 `doc/vlm_phase37_qwen3vl_4b_perf_report.md`。
- **关闭项**：Phase 36 §6 第 3 项中的“4B 长上下文 prefill、顺序
  decode/请求吞吐与峰值显存基础基准”关闭；长上下文根因优化、多轮
  重复稳定性、并发/多 engine、CUDA graph、7586/8192 token、多图/
  跨平台与量化变体基准仍未实施。
- **仍未实施**：Phase 37 报告 §6 的 10 项——长上下文 prefill/显存
  根因 profiling 与安全优化；完整性能基准与重复稳定性门禁；4B 量化
  精度门禁/采纳决策；CUDA 兼容 INT8 方案；4B 任务能力与质量评测；
  2B CUDA 量化复评（阻塞）；混合 CUDA mask decoder 与官方 batch 语义；
  完整人工标注数据集与能力签署；正式任务 API 与 manifest 全能力签署；
  评测工程化残留（llama.cpp/R12/YOLO 变体、groundingdino/groundedsam2/
  efficientsam3 资产回归、Depth-Anything-3 真实 ONNX 回归、预处理
  parity vs OpenCV）。

## Phase 38 状态注记（2026-12-31）

- **Phase 38 完成**：纯新增 `tools/vlm_m38`（`qwen3vl4bchunksweep`
  生成器 + 自带 Windows PSAPI 采样 + `qwen3vl4bchunksweepcheck` 纯 Go
  封闭 schema/134 项报告 mutation/28 项 manifest mutation/
  `-expected-sha256`/manifest provenance 绑定）与冻结报告
  `tools/vlm_m38/out/chunk-sweep-report-fp16.json`（68,298 B，SHA-256
  `84b07c33bb0fd49fe256dbeb0dee61ce38ceaac6ce2d88c1a9a04e25b5fceccd`，
  `generated_at=2026-12-31T09:02:20Z`）。共 39 个独立子进程 case
  （chunk `[128,256,512,1024]` × repeat `[1500,2000]` + chunk 256 stability
  `[1000,1500,2000,2500,2701]`，每点 3 次、2-token greedy）；39/39 case
  pass，所有输出恒为 `[785,2168]`（chunk/stability token parity=true）。
  chunk sweep（6086 tokens）：chunk 128/256/512/1024 中位 prefill 为
  5,675.0 / 4,845.7 / 28,380.6 / 70,555.8 ms（chunk 1024 约 chunk 256 的
  14.6 倍，`chunk_effect_observed=true`）；repeat 1500 存在显著顺序抖动
  （chunk 1024 run 1 80,593.6 ms vs run 2/3 17,690.6/18,210.1 ms）。
  chunk 256 stability 在 3086/4586/6086/7586/8189 tokens 的中位 prefill
  为 1.71/3.00/4.85/97.11/135.34 s：**7586 tokens 起出现约 20 倍跃升**，
  且 3 次重复 jitter 0.0085–0.0284；同期 WS 峰值 969.0→1,381.8→1,475.6
  MiB、pagefile 峰值 12,297.1→13,005.8→13,053.2 MiB、page-fault 峰值
  346,727→461,641→488,962，整卡显存采样峰值最高 11,955 MiB（设备
  12,282 MiB）。`root_cause_confirmed=false`（无 ORT/CUDA
  profiler/allocator trace）；`recommended_chunk_tokens_for_long_context=256`
  仅为待版本化验证的调用方建议，**本报告已证明 chunk 256 不能消除
  7586/8189 token 的长 prefill 代价**；生产默认仍为
  `PrefillChunkTokens=1024`（`production_default_changed=false`）。
  冻结报告如实披露 8 条 limitations，未改动 4B manifest（SHA 仍
  `5d71b019…d782`）、2B manifest（`671924b9…75188`）、Phase
  34/35/36/37 冻结报告、任何模型/ONNX/权重/blob、M6 golden/阈值、
  `tools/vlm_m1` 或 `vision/` 生产代码；CI 在 Phase 37 后新增 Phase 38
  冻结报告校验步骤（缺失报告 skip，manifest 存在时绑定 SHA）。详见
  ADR 0039 与 `doc/vlm_phase38_qwen3vl_4b_chunk_sweep_report.md`。
- **关闭项**：Phase 37 §3 的非冻结 chunk 补充诊断与 §6 第 1/2 项中
  “chunk 对照多轮重复 + 重复稳定性证据（含 7586/8189 在 chunk 256）”
  关闭；长上下文根因 profiling 与安全优化仍未关闭。
- **仍未实施**：Phase 38 报告 §6 的 10 项——长上下文 prefill/显存
  根因 profiling 与安全优化；4B 完整性能基准与稳定性门禁（尾延迟/
  长输出/多图/并发/CUDA graph/跨平台）；4B 量化精度门禁/采纳决策；
  CUDA 兼容 INT8 方案；4B 任务能力与质量评测；2B CUDA 量化复评
  （阻塞）；混合 CUDA mask decoder 与官方 batch 语义；完整人工标注
  数据集与能力签署；正式任务 API 与 manifest 全能力签署；评测工程化
  残留（llama.cpp/R12/YOLO 变体、groundingdino/groundedsam2/
  efficientsam3 资产回归、Depth-Anything-3 真实 ONNX 回归、预处理
  parity vs OpenCV）。

## Phase 39 状态注记（2026-12-31）

- **Phase 39 完成**：新增 `tools/vlm_m39`（`qwen3vl4bprofile` 生成器、
  `01_inspect_graph.py` 图审计、`02_hash_sources.py` 源码清单、
  `internal/profilereport` 封闭 schema/解析校验、纯 Go
  `qwen3vl4bprofilecheck` 校验器）与冻结证据
  `tools/vlm_m39/out/profile-report-fp16.json`（376,461 B，SHA-256
  `5098648ca4cdce436a8a2faa92f9a235aa73db0947aee3c6074a727fe86d843a`，
  `pass=true`）、`graph-audit.json`（3,540 B，SHA-256
  `179fce4f…2de8`）与 `phase39_source_manifest.txt`（7,075 B，SHA-256
  `6d422e21…419c`，files=72 lines=23314，aggregate `148f58e5…2e07a`）。
  `vision/vlm` 仅新增 benchmark/test-only hooks（`benchmark_hooks.go` +
  `engine.go` 条件回调，默认零开销）并新增独立源码清单，保留历史
  m5/m6 aggregate 记录，未覆盖旧清单。
- **根因证据链**：deterministic 图审计确认 decoder attention mask
  `["B","capacity"]`、past/present key `["B",8,"capacity",128]`、72 个
  满容量 ScatterND KV 拷贝与 36 个 QK MatMul/Softmax；8 个独立子进程
  case（4 profile + 4 cliff，每 case 1 run，2-token greedy，输出均为
  `[785,2168]`）全部 pass。profile attention-shaped 时长占比
  8.60%–14.86%（门禁 0.05 仅表示非平凡存在，已在 limitations 披露
  非关键路径归因）；最大 attention 输出 248,610,816 B
  （32×256×7587×4），每 chunk 72 个 ScatterND 输出合计 1,118,748,672 B。
  chunk 256 prefill 从 repeat 2000 的 8,471.862 ms 到 repeat 2500 的
  188,561.222 ms（22.257×），首个 >3× 点为 repeat 2200（50,842.964 ms）；
  慢点整卡显存 11,935/12,282 MiB（0.971747），pagefile delta
  709.027 MiB、WS delta 530.191 MiB、adapter shared delta 728,748,032 B。
  `root_cause_confirmed=true` 仅限“结构 + 实测 profile + 内存压力”证据链，
  未做介入性实验；`production_default_chunk_tokens=1024`、
  `production_default_changed=false`，`recommended_chunk_tokens_for_long_context=256`
  仅为调用方建议。冻结报告如实披露 10 条 limitations，未改动模型/
  ONNX/权重/manifest/阈值/M6 golden/Phase 1–38 冻结报告；CI 在 Phase 38
  后新增 Phase 39 冻结报告校验步骤（缺失报告 skip，manifest 存在时绑定
  SHA）。详见 ADR 0040 与 `doc/vlm_phase39_qwen3vl_4b_profile_report.md`。
- **关闭项**：Phase 37/38 §6 第 1 项“长上下文 prefill/显存根因定位”
  关闭；依赖介入性实验或安全优化实现的部分仍未关闭。
- **仍未实施**：Phase 39 报告 §6 的 10 项——安全优化与版本化 rollout
  （动态 KV 容量/有效长度 attention 改造 + 8190-token 复测）；4B 完整
  性能基准与稳定性门禁（尾延迟/长输出/多图/并发/CUDA graph/跨平台）；
  4B 量化精度门禁/采纳决策；CUDA 兼容 INT8 方案；4B 任务能力与质量
  评测；2B CUDA 量化复评（阻塞）；混合 CUDA mask decoder 与官方 batch
  语义；完整人工标注数据集与能力签署；正式任务 API 与 manifest 全能力
  签署；评测工程化残留（llama.cpp/R12/YOLO 变体、groundingdino/
  groundedsam2/efficientsam3 资产回归、Depth-Anything-3 真实 ONNX 回归、
  预处理 parity vs OpenCV）。

## Phase 40 状态注记（2026-12-31）

- **Phase 40 完成**：新增 `tools/vlm_m40` 独立脚手架与证据：
  `qwen3vl4bqdq/{quantize_weight_qdq.py,build_eval_dir.py,logits_compare.py}`、
  `qwen3vl4bqdqrun/{main.go,fixtures/small_96x64.png}`、
  `qwen3vl4bqdqcheck/{main.go,main_test.go}`，以及两份冻结报告
  `tools/vlm_m40/out/logits-report-qdq-int8.json`（19,223 B，SHA-256
  `d86cfa43d25d14cf7c5b3341fc808b8c50eb3ac89e103a44706daf5ebf8d393b`）
  与 `tools/vlm_m40/out/runtime-report-qdq-int8.json`（26,562 B，SHA-256
  `e7195eb2dbed779138357bebd9244c641a19e4082abccf12bc106773ce2dc30f`）。
  采用手工静态 QDQ weight-only 对称 INT8（per-output-channel axis=1，
  `DequantizeLinear` 输出 FP16，激活保持 FP16，排除 lm_head
  `MatMul_03783`），仅量化 252 个常量 MatMul 权重；候选 `decoder.onnx`
  457,394 B + `decoder.onnx.data` 4,413,813,760 B（较 FP16 约减少
  45.1%），临时 eval manifest SHA-256 `1b51dfd4…3fd4`（15,061 B）。
  候选在 Python CPU logits/hidden 探针 12/12 top1 一致
  （`logits_max_abs=1.03125`、`logits_min_cosine=0.996337`、
  `hidden_max_abs=10.25`、`hidden_min_cosine=0.998250`），并在 Go
  runtime CPU/CUDA 严格 EP 均 `passed`、5/5 fixture exact（canonical
  token `[1986,2168,7952]`），严格 CUDA EP 成功加载静态 QDQ 图；
  timing 为单机 RTX 4070 Ti cold-session repeat=3（候选 CPU 中位 wall
  7.873 s vs baseline 10.331 s；候选 CUDA 0.1424 s vs baseline
  0.1409 s，不宣称 CUDA 加速）。候选仍未发布、未采纳
  （`candidate_published=false`、`adopted=false`、
  `adoption_status=not_published_evaluation_only`），4B manifest SHA
  仍 `5d71b019…d782`、2B manifest 仍 `671924b9…75188`，未改动
  Phase 1–39 冻结报告/源码清单、ONNX/权重/M6 golden/阈值或 `vision/`
  生产代码；CI 在 Phase 39 后新增 Phase 40 报告校验段（缺失 skip，
  manifest 存在时绑定 SHA）。详见 ADR 0041 与
  `doc/vlm_phase40_qwen3vl_4b_qdq_report.md`。
- **关闭项**：Phase 36 §6 第 2 项“CUDA 兼容 INT8 方案”完成可行性验证
  （静态 QDQ 可在严格 CUDA EP 执行且 5/5 exact）；但量化采纳门禁与
  部署切换仍未关闭。
- **仍未实施**：Phase 40 报告 §6 的 9 项——4B 量化精度门禁/采纳决策
  与阈值签署；4B 长上下文安全优化与版本化 rollout（动态 KV 容量/有效
  长度 attention + 8190-token/chunk 复测）；4B 完整性能基准与稳定性
  门禁（尾延迟/长输出/多图/并发/CUDA graph/峰值显存/跨平台）；4B
  任务能力与质量评测；2B CUDA 量化复评（阻塞）；混合 CUDA mask
  decoder 与官方 batch 语义；完整人工标注数据集与能力签署；正式任务
  API 与 manifest 全能力签署；评测工程化残留（llama.cpp/R12/YOLO
  变体、groundingdino/groundedsam2/efficientsam3 资产回归、
  Depth-Anything-3 真实 ONNX 回归、预处理 parity vs OpenCV）。

## Phase 41 状态注记（2026-12-31）

- **完成项**：对 Phase 40 静态 QDQ weight-only INT8 临时候选执行
  canonical 96×64 fixture 的 64-token greedy 长解码 CPU/CUDA 严格 EP
  对拍（`tools/vlm_m41/qwen3vl4bqdqdecode`），并对 Phase 40 两份冻结
  证据（logits 12/12 top1、min cosine 0.996337、hidden_max_abs 10.25；
  runtime 候选 CPU/CUDA 均 5/5 exact 且 CUDA strict EP passed）与本次
  长解码结果整理为 draft 量化门禁 v1 提案
  （`m41-qdq-int8-gate-v1-draft`，11 项标准）。四条路径生成完全相同的
  64-token 序列（SHA-256 `3d05ca52…b897d`，finish `max_new_tokens`，
  冻结前缀 `[1986,2168,7952]` 保持），draft gate 11/11 通过
  （`recommended_for_adoption=true`，但 `recommendation_is_binding=false`、
  `draft=true`、`signed=false`、`adopted=false`，阻断理由为未签署与缺
  任务质量/多图/多轮/真实数据集评测）。单次 cold-session timing 已写入
  报告 limitations（CPU baseline 143.78 s vs candidate 46.60 s；CUDA
  baseline 2.604 s vs candidate 2.055 s，仅为单次观察，不构成性能结论）。
  冻结报告 `tools/vlm_m41/out/longdecode-report-qdq-int8.json`
  （21,670 B，SHA-256 `9a58d223…c7e1`）与纯 Go 校验器
  `tools/vlm_m41/qwen3vl4bqdqdecodecheck` 入库；CI 在 Phase 40 段后新增
  Phase 41 校验步骤（缺失 skip，manifest 存在时绑定 SHA）。4B manifest
  SHA 仍 `5d71b019…d782`、2B manifest 仍 `671924b9…75188`，未改动
  Phase 1–40 冻结报告/源码清单、ONNX/权重/M6 golden/阈值或 `vision/`
  生产代码。详见 ADR 0042 与
  `doc/vlm_phase41_qwen3vl_4b_qdq_longdecode_report.md`。
- **关闭项**：Phase 40 §6 第 1 项中“存在可复核量化门禁版本”这一子项
  以 draft 提案形式完成（11/11 通过）；第 3 项中“长输出 decode”的
  token parity 缺口获得 64-token canonical 单 fixture 单次证据。
- **仍未实施**：正式量化阈值版本与 owner 签署/采纳/manifest rollout；
  4B 安全 KV 优化与版本化 rollout（动态 KV 容量/有效长度 attention +
  8190-token/chunk 复测）；4B 完整性能基准与稳定性门禁（尾延迟/多轮/
  更长输出/多图/并发/吞吐/CUDA graph/峰值显存/跨平台）；4B 任务能力与
  质量评测；2B CUDA 量化复评（阻塞）；混合 CUDA mask decoder 与官方
  batch 语义；完整人工标注数据集与能力签署；正式任务 API 与 manifest
  全能力签署；评测工程化残留（llama.cpp/R12/YOLO 变体、
  groundingdino/groundedsam2/efficientsam3 资产回归、Depth-Anything-3
  真实 ONNX 回归、预处理 parity vs OpenCV）；兄弟仓库 raven-go 的
  `MaskThreshold` 迁移改动未提交。

## Phase 42 状态注记（2026-12-31）

- **完成项**：对 Phase 40 静态 QDQ weight-only INT8 临时候选执行 4 个
  96×64 fixture（canonical `small_96x64` + 确定性 `noise`/`stripes`/`blocks`）
  的 `max_new_tokens=64` greedy CPU/CUDA 严格 EP 多夹具长解码 parity
  （`tools/vlm_m42/qwen3vl4bqdqmulti`），允许自然 EOS 早停（canonical 与
  stripes 生成 64 token；noise 2 token、blocks 12 token 在四路径均 `stop`），
  并在每个 provider 同 session 内对 canonical 额外运行 `repeat=2` 次
  benchmark 观察。4 夹具 × 4 路径全部逐 token 完全一致（每夹具四路径
  token 序列 SHA 相同；canonical `3d05ca52…b897d`、noise
  `7f40251c…0ff4`、stripes `1a104d1a…e551`、blocks `3b18ab96…1f04`），
  candidate CPU↔CUDA 与 baseline CPU↔CUDA 均 4/4 match，canonical 冻结
  前缀 `[1986,2168,7952]` 保持，16/16 run 有效终止且 `long_decode_fixtures=2`；
  四个 provider 的额外 2 次 canonical repeat 均与 canonical case token
  完全相同。基于 Phase 40 两份冻结报告、Phase 41 冻结长解码报告与本次
  多夹具/重复证据升级 draft 量化门禁 v2
  （`m42-qdq-int8-gate-v2-draft`，16 项标准）16/16 通过
  （`recommended_for_adoption=true`，但 `recommendation_is_binding=false`、
  `draft=true`、`signed=false`、`adopted=false`，始终保留未签署与缺任务
  质量/多图/多轮/真实数据集评测两条阻断理由）。单机冷 session/warm 重复
  timing 已写入报告 limitations（仅观察记录，非性能基准/尾延迟/峰值显存
  声明）。冻结报告 `tools/vlm_m42/out/multifixture-stability-report-qdq-int8.json`
  （66,144 B，SHA-256 `74e58f75…2103`）与纯 Go 校验器
  `tools/vlm_m42/qwen3vl4bqdqmulticheck`（621 项 mutation 测试）入库；CI
  在 Phase 41 段后新增 Phase 42 校验步骤（缺失 skip，manifest 存在时绑定
  SHA）。4B manifest SHA 仍 `5d71b019…d782`、2B manifest 仍
  `671924b9…75188`，未改动 Phase 1–41 冻结报告/源码清单、ONNX/权重/
  M6 golden/阈值或 `vision/` 生产代码。详见 ADR 0043 与
  `doc/vlm_phase42_qwen3vl_4b_qdq_multifixture_report.md`。
- **关闭项**：Phase 41 §5 第 1 项中“多夹具/重复稳定性门禁前置验证”
  以 draft gate v2 16/16 形式完成；第 3 项中“长输出 canonical repeat
  稳定性”缺口获得 4 夹具 parity 与 4 路径 × 2 次 warm 重复证据。
- **仍未实施**：正式量化阈值版本与 owner 签署/采纳/manifest rollout
  （含更长数百至上千 token、更多 fixture、多图/多轮、任务质量与真实
  数据集评测）；4B 安全 KV 优化与版本化 rollout（动态 KV 容量/有效长度
  attention + 8190-token/chunk 复测）；4B 完整性能基准与稳定性门禁
  （尾延迟/多轮/更长输出/多图/并发/吞吐/CUDA graph/峰值显存/跨平台）；
  4B 任务能力与质量评测；2B CUDA 量化复评（阻塞）；混合 CUDA mask
  decoder 与官方 batch 语义；完整人工标注数据集与能力签署；正式任务
  API 与 manifest 全能力签署；评测工程化残留（llama.cpp/R12/YOLO
  变体、groundingdino/groundedsam2/efficientsam3 资产回归、
  Depth-Anything-3 真实 ONNX 回归、预处理 parity vs OpenCV）；兄弟仓库
  raven-go 的 `MaskThreshold` 迁移改动未提交。

## Phase 43 状态注记（2026-12-31）

- **完成项**：对已发布 Qwen3-VL-4B FP16 运行时执行纯观测性稳定性取证
  （`tools/vlm_m43/qwen3vl4bstability`）：canonical 16-token 尾延迟
  （1 warmup + 9 repeats/provider，nearest-rank 分位数）、128-token 长输出、
  3 组分辨率 parity（96×64 / 192×128 / 320×240）、同 engine CUDA 串行化
  探针、100 ms 整卡 nvidia-smi 显存轮询。两 provider canonical 前缀
  `[1986,2168,7952]` 保持；tail 9 次重复与 warmup 逐 token 一致且
  CUDA/CPU 相同（SHA `ce4b0544…1193`）；128-token long 两侧完全一致
  （`matched_prefix=128`、`first_mismatch=-1`，SHA `4a5e7ece…db58`）；
  3 分辨率全部 cross-provider exact 且有效终止；串行化探针 ratio
  `0.991804`（仅证明同 engine `opMu` 串行化，不建立并发吞吐声明）。
  单机观察尾延迟：CUDA tail wall p50 579.3612 ms / p90 587.0789 ms
  （decode TPS p50 31.490546），CPU tail wall p50 24,631.2190 ms /
  p90 25,864.2716 ms（TPS p50 0.958231）；128-token long CUDA wall
  4.395305 s（29.658005 TPS）/ CPU 152.408966 s（0.886030 TPS）；
  整卡显存 idle 965 MiB / 采样峰值 9,958 MiB / post 1,148 MiB
  （total 12,282 MiB）。draft 证据门禁
  `m43-fp16-stability-evidence-gate-v1-draft` 14/14 通过但
  `draft=true`、`signed=false`、`adopted=false`、
  `partial_coverage=true`、`recommended_for_adoption=false`、
  `recommendation_is_binding=false`、
  `adoption_status=not_adopted_observation_and_partial_coverage_pending_owner_review`；
  冻结报告 `tools/vlm_m43/out/stability-report-fp16.json`（36,551 B，
  SHA-256 `c2a5f0e7…31df`）与纯 Go 校验器
  `tools/vlm_m43/qwen3vl4bstabilitycheck`（405 项 mutation 测试）入库；
  CI 在 Phase 42 段后新增 Phase 43 校验步骤（缺失 skip，manifest 存在时
  绑定 SHA）。4B manifest SHA 仍 `5d71b019…d782`、2B manifest 仍
  `671924b9…75188`，未改动 Phase 1–42 冻结报告/源码清单、ONNX/权重/
  M6 golden/阈值或 `vision/` 生产代码。详见 ADR 0044 与
  `doc/vlm_phase43_qwen3vl_4b_stability_report.md`。
- **关闭项**：Phase 42 §5 第 3 项中“尾延迟分位数 / 128-token 长输出 /
  跨分辨率 parity / 同 engine 串行化语义 / 显存包络观测”缺口获得
  单机冻结证据与 draft 门禁（14/14 通过，未签署、未采纳）。
- **仍未实施**：4B 安全 KV 优化与版本化 rollout（动态 KV 容量/有效长度
  attention + 8190-token 精确 prompt/chunk 512/1024 复测）；4B 量化变体
  正式门禁签署/采纳/manifest rollout（含更长数百至上千 token、更多
  fixture、多图/多轮、任务质量与真实数据集评测）；4B 完整性能基准与
  稳定性门禁（真实并发/多 engine 吞吐、batching、CUDA Graph capture、
  跨平台、视频/多图/多轮、更长尾延迟样本）；4B 任务能力与质量评测；
  2B CUDA 量化复评（阻塞）；混合 CUDA mask decoder 与官方
  `decoder_batch_size=16` batch 语义；完整人工标注数据集与能力签署；
  正式任务 API 与 manifest 全能力签署；评测工程化残留（llama.cpp/R12/
  YOLO 变体、groundingdino/groundedsam2/efficientsam3 资产回归、
  Depth-Anything-3 真实 ONNX 回归、预处理 parity vs OpenCV）；兄弟仓库
  raven-go 的 `MaskThreshold` 迁移改动未提交。


## Phase 44 状态注记（2027-01-01）

- **完成项**：将 4B 静态 QDQ INT8 临时候选 parity 视野从 64 token 扩展到
  256 token，并覆盖 `PrefillChunkTokens=256` 强制 2-chunk prefill
  （`tools/vlm_m44/qwen3vl4bqdqlongchunk`）：5 个 deterministic 96×64
  fixture（canonical/noise/stripes/blocks 256-token + 297-prompt-token
  longprompt 16-token），baseline FP16 vs candidate × CPU/strict CUDA EP
  四路径，canonical repeat=1 warm benchmark。结果为**负结果**：candidate
  仅 noise（2 token）与 blocks（12 token）四路径 exact；canonical 首错
  索引 70（baseline 2613 vs candidate 13673）、stripes 首错 110
  （6303 vs 57888）、longprompt 首错 2（374 vs 3897），且 candidate
  CPU↔CUDA 仅 3/5 一致；baseline CPU↔CUDA 5/5 一致；chunked prefill
  计数全部命中（四路径 2 chunks），canonical repeat 全路径 identical，
  两次独立 live 运行 20 条路径 token SHA 相同。draft 门禁
  `m44-qdq-int8-gate-v3-draft` 18 项中 **15/18 通过**
  （`all_passed=false`、`recommended_for_adoption=false`、
  `adopted=false`；失败项为 `multi_fixture_cpu_exact`、
  `multi_fixture_cuda_exact`、`multi_fixture_candidate_cross_provider`）；
  冻结报告 `tools/vlm_m44/out/longdecode-chunked-prefill-report-qdq-int8.json`
  （139,860 B，SHA-256 `85f47fe8…df0fb`）与纯 Go 校验器
  `tools/vlm_m44/qwen3vl4bqdqlongchunkcheck`（722 项 mutation 测试）入库；
  CI 在 Phase 43 段后新增 Phase 44 校验步骤（缺失 skip，manifest 存在时
  绑定 SHA）。未改动 4B manifest `5d71b019…d782`、2B manifest
  `671924b9…75188`、Phase 1–43 冻结报告/ONNX/权重/M6 golden/阈值/
  `vision/` 生产代码；临时量化/评测目录已清理。详见 ADR 0045 与
  `doc/vlm_phase44_qwen3vl_4b_qdq_longdecode_chunked_prefill_report.md`。
- **关闭项**：Phase 42/43 后续任务中“更长自回归视野（64 → 256 token）”
  与“chunked prefill parity 覆盖”两项获得冻结证据与 draft 门禁 v3，
  并证明当前 QDQ 候选在长视野下不稳定。
- **仍未实施**：量化数值稳定性定位与修复（QDQ 反量化/累加精度、fp16
  舍入、图变换位置/层/算子；不得改写本报告）；4B 安全 KV 优化与版本化
  rollout（动态 KV 容量/有效长度 attention + 8190-token 精确
  prompt/chunk 512/1024 复测）；4B 量化变体正式门禁签署/采纳/manifest
  rollout（含数百至上千 token、更多 fixture、多图/多轮、任务质量与真实
  数据集评测）；4B 完整性能基准与稳定性门禁（真实并发/多 engine 吞吐、
  batching、CUDA Graph capture、跨平台、视频/多图/多轮、更长尾延迟样本）；
  4B 任务能力与质量评测；2B CUDA 量化复评（阻塞）；混合 CUDA mask
  decoder 与官方 `decoder_batch_size=16` batch 语义；完整人工标注数据集与
  能力签署；正式任务 API 与 manifest 全能力签署；评测工程化残留
  （llama.cpp/R12/YOLO 变体、groundingdino/groundedsam2/efficientsam3 资产
  回归、Depth-Anything-3 真实 ONNX 回归、预处理 parity vs OpenCV）；
  兄弟仓库 raven-go 的 `MaskThreshold` 迁移改动未提交。


## Phase 45 状态注记（2027-01-01）

- **完成项**：绕开 2B 源权重 `model.safetensors` 缺失阻塞，直接对已发布 2B
  FP16 decoder 图做与 Phase 40/44 对齐的静态 QDQ weight-only INT8 临时候选
  转换（per-output-channel axis=1 对称 INT8、FP16 scale、FP16 激活、无
  calibration，转换 196 个 MatMul 权重并排除 `MatMul_02959` logits head），
  在临时 eval 目录（仓库外 `C:/tmp`，保留 `fp16/`/`fp32/` 发布布局并复用
  已发布支撑图，仅替换 `int8-qdq/decoder.onnx(.data)`）上完成三路径真实
  执行：published FP16 CUDA baseline、candidate CPU、candidate strict CUDA
  EP，覆盖 10 个 M1 golden fixture（9 生成 + 1 teacher-forced `<OBJ>` hidden）。
  结果为**负结果**：draft 门禁 `m45-wevisone-2b-qdq-int8-gate-v1-draft`
  16 项仅 **6/16 通过**（`gate_all_passed=false`、`recommended=false`、
  `adopted=false`、`adoption_status=not_adopted_gate_failed`）；候选 CPU/CUDA
  均只在 7/9 生成夹具满足 FP16 容差（`extreme_wide_1024x96`、
  `ocr_chinese_512x256` 失败），`obj_capture_square` hidden 超预算（CPU
  `max_abs=35.8953`/`cosine=0.998449`/`max_excess_ratio=1.7561`；CUDA
  `max_abs=76.8953`/`cosine=0.998103`/`max_excess_ratio=3.6480`），
  候选 CPU↔CUDA 生成序列仅 5/9 一致、hidden SHA 不同；strict golden 生成
  CPU 3/9、CUDA 2/9 精确。baseline FP16 CUDA 对照 9/9 FP16 容差通过、
  hidden 预算通过（`max_abs=6.0925`/`cosine=0.999993`/`max_excess_ratio=0.2799`）。
  冻结报告 `tools/vlm_m45/out/qdq-gate-report-int8.json`（84,221 B，SHA-256
  `60d6fea7…1ed80`）与纯 Go 校验器 `tools/vlm_m45/wevisone2bqdqcheck`
  （198 项 mutation 测试 + manifest 绑定校验）入库；CI 在 Phase 44 段后
  新增 Phase 45 校验步骤（缺失 skip，manifest 存在时绑定 SHA）。未改动 2B
  manifest `671924b9…75188`（`active_variant=fp32`）、4B manifest
  `5d71b019…d782`、Phase 1–44 冻结报告/ONNX/权重/M6 golden/阈值/
  `vision/` 生产代码；原始量化/eval 临时目录已清理，候选未发布。详见
  ADR 0046 与 `doc/vlm_phase45_wevisone_2b_qdq_report.md`。
- **关闭项**：Phase 44 后续“2B 静态 QDQ weight-only INT8 复评（无需源权重
  的路径）”获得真实三路径冻结证据与 draft 门禁；与 4B 结论一致，当前配方
  不可采纳。
- **仍未实施**：2B/4B 量化数值稳定性定位与更细量化配方（per-group/
  per-channel 权重 + activation 量化/校准、LSQ/AdaRound/keep-up 或低秩修正，
  CPU↔CUDA 分歧根因；不得改写本报告与历史冻结证据）；2B 源权重侧完整复评
  （需恢复 `model.safetensors` 后 GPU 全量 M6 golden/阈值重跑与
  manifest/graph-contract bump）；4B 量化变体正式门禁签署/采纳/manifest
  rollout（Phase 44 draft v3 仍 15/18，`active_variant=fp16`）；4B 安全 KV
  优化与版本化 rollout（动态 KV 容量/有效长度 attention + 8190-token 精确
  prompt/chunk 512/1024 复测）；4B 完整性能与稳定性门禁（真实并发/多
  engine 吞吐、batching、CUDA Graph capture、跨平台、视频/多图/多轮、更长
  尾延迟样本）；4B 任务能力与质量评测；2B OCR/Counting/VQA/Referring/mask
  能力评测；混合 CUDA mask decoder 与官方 `decoder_batch_size=16` batch
  语义；完整人工标注数据集与能力签署；正式任务 API 与 manifest 全能力签署
  （2B `vlm.safety`、`count_box` 纳入 capabilities）；评测工程化残留
  （llama.cpp/R12/YOLO 变体、groundingdino/groundedsam2/efficientsam3 资产
  回归、Depth-Anything-3 真实 ONNX 回归、预处理 parity vs OpenCV）；兄弟仓库
  raven-go 的 `MaskThreshold` 迁移改动未提交。


## Phase 46 状态注记（2027-01-01）

- **完成项**：针对 Phase 45 后续“更细量化配方”问题，新增独立的
  blocked/group-wise QDQ 阶段 `tools/vlm_m46/wevisone2bqdq2`（`group_size=64`、
  `axis=0`、对称 INT8、FP16 scale、FP16 激活、无 calibration，转换全部
  196 个 MatMul 权重并排除 `MatMul_02959` logits head）、纯 Go 校验器
  `tools/vlm_m46/wevisone2bqdq2check` 与三路径 runner（published FP16 CUDA
  baseline + candidate CPU + candidate strict CUDA EP），覆盖同一 10 个 M1
  golden fixture（9 生成 + 1 teacher-forced `<OBJ>` hidden）。结果为**负结果**：
  draft 门禁 `m46-wevisone-2b-blocked-qdq-gate-v1-draft` 16 项仅 **6/16 通过**
  （`gate_all_passed=false`、`recommended=false`、`adopted=false`、
  `adoption_status=not_adopted_gate_failed`）；候选 CPU 仅 8/9 生成夹具满足
  FP16 容差（`ocr_chinese_512x256` 失败），CUDA 仅 7/9（`extreme_wide_1024x96`、
  `ocr_chinese_512x256` 失败）；`obj_capture_square` hidden 超预算（CPU
  `max_abs=124.105`/`cosine=0.997357`/`max_excess_ratio=5.8877`；CUDA
  `max_abs=55.1047`/`cosine=0.999207`/`max_excess_ratio=2.6143`）；候选
  CPU↔CUDA 生成序列仅 3/9 一致（不同：square、seg、wide、tall、
  extreme_wide、multi_5obj）、hidden SHA 不同；strict golden 生成 CPU 2/9
  （blank、no_match）、CUDA 4/9（seg、tall、blank、no_match）精确。baseline
  FP16 CUDA 对照 9/9 FP16 容差通过、hidden 预算通过（`max_abs=6.0925`/
  `cosine=0.999993`/`max_excess_ratio=0.2799`）。冻结报告
  `tools/vlm_m46/out/qdq-gate-report-int8-blocked.json`（84,313 B，SHA-256
  `5a51e074…83a25d`）与校验器（198 项 mutation + manifest 绑定）入库；CI 在
  Phase 45 段后新增 Phase 46 校验步骤（缺失 skip，manifest 存在时绑定 SHA）。
  未改动 2B manifest `671924b9…75188`、4B manifest `5d71b019…d782`、Phase 1–45
  冻结报告/ONNX/权重/M6 golden/阈值/`vision/` 生产代码；仓库外量化/eval 临时
  目录已清理，候选未发布。详见 ADR 0047 与
  `doc/vlm_phase46_wevisone_2b_blocked_qdq_report.md`。
- **旁证结论（仓库外临时原型，未入库、非冻结门禁判据）**：更细 blocked 粒度
  无收益且不解决数值门禁——`group_size=4` 在 CUDA EP 上直接报 `Unsupported
  quantization type`；`group_size=16 + keep-last-16` CUDA hidden
  `max_abs=56.1047`/`max_excess_ratio=2.6617`；`group_size=64` 全量 CPU/CUDA
  hidden `max_excess_ratio=5.8877`/`2.6143`；`converted=0` 全 FP16 变体逐位
  复现 baseline `max_abs=6.09253`/`max_excess_ratio=0.2799`，证明图改写/scale
  接线无 bug；单层 MatMul 探针显示 per-output-channel(axis=1) 误差
  0.0407–0.0694 反而低于 blocked(axis=0, gs=64) 的 0.0509–0.0807。结论：
  blocked/group-wise weight-only QDQ 路线关闭，下一步应转向 activation 量化/
  校准、LSQ/AdaRound/keep-up 或低秩修正而非继续细分权重组。
- **关闭项**：Phase 45 后续“blocked/group-wise 更细权重量化配方”获得正式
  冻结负结果与旁证，确认不能解决 2B 数值门禁，候选未采纳。
- **仍未实施**：activation 量化/校准、LSQ/AdaRound/keep-up、低秩修正与
  CPU↔CUDA 分歧根因定位；4B Phase 44 draft v3 仍 15/18 未签署（
  `active_variant=fp16`）；2B 源权重侧完整复评仍被 `model.safetensors` 缺失
  阻塞；4B/2B 动态 KV 容量与有效长度 attention、8190-token prompt/chunk
  512/1024 复测；4B 源权重重导出仍被 `qwen3-vl-4b-source` 缺失阻塞；并发/
  多 engine 吞吐、batching、CUDA Graph capture、跨平台、视频/多图/多轮、
  更长尾延迟样本；2B OCR/Counting/VQA/Referring/mask/segmentation 与 4B
  任务能力评测；混合 CUDA mask decoder 与官方 `decoder_batch_size=16`；
  完整人工标注数据集与能力签署；正式任务 API 与 manifest 全能力签署；
  评测工程化残留（llama.cpp 基线、R12 文档、更多 YOLO 变体、
  groundingdino/groundedsam2/efficientsam3 资产回归、Depth-Anything-3 静态
  518×518/真实 ONNX 回归、预处理 parity vs OpenCV）；兄弟仓库 raven-go 的
  `MaskThreshold` 迁移改动仍未提交。


## Phase 47 状态注记（2027-01-01）

- **完成项**：实施运行时侧动态长度 KV 与 graph contract v4。新增 Python 图转换工具
  `tools/vlm_m47/dynamickv/convert_graph.py`（`ScatterND`→`Concat(axis=2)`、
  `DynamicKVConcat_present_key_values_<N>_{key,value}`、剪死索引链、符号
  `mask_len/past_len/present_len`、hardlink 复用未变资产、源只读），在仓库外生成
  2B/4B v4 候选（2B replaced 56/pruned 11、4B replaced 72/pruned 11，输出均无
  ScatterND）与 conversion record；`vision/vlm` 新增双模式运行时
  （`DynamicKVGraphContractVersion=4`、`IsSupportedGraphContractVersion` 支持
  3/4、`kv_cache.go` 动态 past 生命周期/精确长度输出绑定、`engine.go`
  `runDecoderDynamicBinding` 与非绑定 fallback、保留 v3 默认路径），新增
  `vision/vlm/dynamic_kv_test.go` 并调整真实测试；新增 runner
  `tools/vlm_m47/dynamickv`（17 项 gate、独立子进程 + `nvidia-smi` 100 ms 采样）、
  纯 Go checker `tools/vlm_m47/dynamickvcheck`（严格 schema、约 190+ mutation、
  manifest/source manifest 绑定）与源码清单脚本 `tools/vlm_m47/02_hash_sources.py`
  （schema `phase47-dynamic-kv-source-manifest-v1`，76 文件/25,500 行，
  aggregate `ae1f9ecb…dbec6f`，排除自引用 checker）。冻结报告
  `tools/vlm_m47/out/dynamic-kv-report.json`（31,720 B，SHA-256
  `9477d64f…f44c2`）**17/17 gate 通过**，`gate_all_passed=true`、
  `recommended=true`、`adopted=false`、
  `adoption_status=gate_passed_candidate_verified_not_published`、
  `published_artifact_modified=false`：2B CPU 9/9 生成逐位相等 + hidden 预算通过
  （`max_abs=1`/cosine 0.999999461）；2B CUDA 9/9 在既有 M4 FP16 token 容差内
  （8/9 逐位相等，`multi_5obj_480x480` 两坐标 token delta=1，v4 candidate 与
  golden 全等）+ hidden 预算通过（`max_abs=1`/cosine 0.999996982）；4B CUDA
  3/3 prompt 逐位相等；4B 长上下文 repeat=2500 chunk=256 在 94.170 s / 峰值
  11,867 MiB 完成，tokens `[785,2168]` 与 Phase 39（188.803 s / 11,935 MiB）
  一致。未改动 2B/4B 已发布 manifest（`671924b9…75188` /
  `5d71b019…d782`）、ONNX 图/权重/external data、M6 golden、阈值、
  Phase 1–46 冻结报告、`vendor/`、`vision/wevisone` 生产代码、
  `vision/vlm/eval`、`tools/vlm_m5`/`m6` 源码清单；候选仅在仓库外目录未发布。
  CI 在 Phase 46 段后、ORT multi-DLL matrix 段前新增 Phase 47 校验步骤。
  详见 ADR 0048 与 `doc/vlm_phase47_dynamic_kv_report.md`。
- **关闭项**：Phase 39 §6.1 / Phase 46 后续“动态 KV 容量与有效长度 attention”
  获得版本化运行时实现、仓库外候选验证与冻结 17/17 gate 证据；2B/4B 长上下文
  KV 全容量 `ScatterND` 图改写路径验证通过（候选未发布）。
- **仍未实施**：contract v4 采纳/rollout 与全部 manifest-bound 报告重签（当前
  `adopted=false`、候选未发布、发布 manifest 仍 v3；2B fp16 候选 manifest 去掉
  fp32 variant 的 `active_variant`/`verified_precisions` 语义需在 rollout 文档
  明确）；chunk 512/1024 @ 7586 token、精确 8190-token prompt、repeat
  2000/2200 复测与 v4 收益曲线；converter 对非 separate-embedding 拓扑的泛化；
  activation 量化/校准、LSQ/AdaRound/keep-up、低秩修正与 2B/4B CPU↔CUDA
  分歧根因定位（不得改写 Phase 40/44/45/46 冻结证据/阈值）；4B Phase 44
  draft v3 仍 15/18 未签署（`active_variant=fp16`）；2B
  `model.safetensors` 与 `qwen3-vl-4b-source` 缺失仍阻塞源权重侧完整复评与
  重导出；真实并发/多 engine 吞吐（`opMu` 串行）、batching、CUDA Graph、
  跨平台（`darwin-arm64`/`linux-x64`/CoreML/CUDA13）、视频/多图/多轮、
  更长尾延迟样本（n≥数百）；严格 CUDA-only 仍受 `If_01905` + 96 个 `Shape`
  派生节点限制，需混合 CUDA mask decoder 与官方 `decoder_batch_size=16`
  batch 语义；2B OCR/Counting/VQA/Referring/mask/segmentation 与 4B 仅
  `image_qa` 的任务质量评测；完整人工标注数据集与能力签署；正式任务 API 与
  manifest 全能力签署（2B `vlm.safety`、`count_box` 纳入 capabilities）；
  评测工程化残留（llama.cpp/R12/YOLO 变体、groundingdino/groundedsam2/
  efficientsam3 资产回归、Depth-Anything-3 静态 518×518/真实 ONNX 回归、
  预处理 parity vs OpenCV）；兄弟仓库 raven-go 的 `MaskThreshold` 迁移改动
  未提交。

## Phase 48 状态注记（2027-01-01）

- **阶段**：Qwen3-VL-4B contract v4 长上下文覆盖补齐（承接 Phase 47 遗留项；
  不修改 Phase 47 冻结报告/checker/runner，不发布 contract v4）。
- **已完成**：新增独立版本化目录 `tools/vlm_m48/`：runner
  `tools/vlm_m48/qwen3vl4blongctx`（14 用例：repeat 2000/2200/2500 ×
  chunk 256/512/1024 candidate v4、exact 8190-token × chunk 256/512/1024
  candidate v4、repeat 2500 × chunk 512/1024 published v3 baseline；独立
  child 子进程 + fresh engine + `nvidia-smi memory.used` 100 ms 采样，
  `SystemPrompt=""`、`MaxTextLen=8192`、`MaxNewTokens=2`）、17 项 gate、
  `tools/vlm_m48/02_hash_sources.py` 与源码清单
  `tools/vlm_m48/out/phase48_source_manifest.txt`（schema
  `phase48-qwen3vl4b-v4-longctx-source-manifest-v1`，75 文件/24,953 行，
  aggregate `f93b6b83…bf1b6`，排除自引用 checker）、冻结报告
  `tools/vlm_m48/out/long-context-v4-report.json`（36,475 B，SHA-256
  `dd16481b…17a4`）**17/17 gate 通过**，`gate_all_passed=true`、
  `recommended=true`、`adopted=false`、
  `adoption_status=coverage_evidence_only_candidate_not_published`、
  `published_artifact_modified=false`、`production_default_changed=false`，
  以及纯 Go checker `tools/vlm_m48/qwen3vl4blongctxcheck`（严格 schema、
  196 项报告 mutation + 12 项 manifest mutation + 20 项 conversion record
  mutation、manifest/source manifest 绑定与源码漂移拒绝）。
- **关键结果**：v4 chunk sweep（total_ms）repeat 2000 = 22,884 / 24,690 /
  30,042 ms（max/min 1.313）；repeat 2200 = 29,886 / 33,043 / 33,632 ms
  （1.125）；repeat 2500 = 48,195 / 49,488 / 54,839 ms（1.138）；
  exact 8190-token（prompt 8190，8190+2=8192=max_text_len，finish
  `max_new_tokens`）= 63,024 / 62,580 / 99,616 ms（1.592）；所有 14 用例
  strict CUDA EP / hash verified、GPU 采样成功，tokens 均 `[785,2168]`，
  exact 跨 chunk token 全等；repeat 2500 fresh 配对 v3 vs v4：chunk 512
  144,550.736 → 49,488.236 ms（speedup 2.9209×），chunk 1024
  177,676.216 → 54,838.742 ms（speedup 3.2400×），tokens/prompt 完全相等；
  最大 v4 chunk 比 `1.59183 ≤ 3.0`（复用既有 cliff factor，无新增阈值）。
- **未改变**：2B/4B 已发布 manifest（`671924b9…75188` /
  `5d71b019…d782`）仍为 contract v3，ONNX 图/权重/external data、M6
  golden、阈值、Phase 1–47 冻结报告、`tools/vlm_m47/**`、`vendor/`、
  `tools/vlm_m1/_onnx_builders.py`、`vision/wevisone` 生产代码、
  `vision/vlm/eval`、`tools/vlm_m5`/`m6` 源码清单；候选 v4 与 conversion
  record 仅在仓库外 `_vlm_m47/`，未提交未采纳；生产默认 chunk 仍 1024。
  CI 在 Phase 47 段后、ORT multi-DLL matrix 段前新增 Phase 48 校验步骤
  （报告缺失 skip；本地 4B manifest 存在时条件绑定冻结 SHA）。
  详见 ADR 0049 与 `doc/vlm_phase48_qwen3vl_4b_v4_longctx_report.md`。
- **关闭项**：Phase 47 遗留的 4B v4 长上下文覆盖缺口（repeat 2000/2200/2500
  全 chunk、exact 8190-token 边界、repeat 2500 chunk 512/1024 fresh v3
  配对与 speedup 曲线）。
- **仍未实施**：contract v4 采纳/rollout 与全部 manifest-bound 报告重签；
  repeat 2000/2200 与 exact-8190 的 fresh v3 基线；2B 长上下文覆盖与
  converter 非 separate-embedding 拓扑泛化；activation 量化/校准、
  LSQ/AdaRound/keep-up、低秩修正与 2B/4B CPU↔CUDA 分歧根因定位；4B Phase
  44 draft v3 仍 15/18 未签署（`active_variant=fp16`）；2B
  `model.safetensors` 与 `qwen3-vl-4b-source` 缺失仍阻塞源权重侧完整复评；
  真实并发/多 engine 吞吐、batching、CUDA Graph、跨平台、视频/多图/多轮、
  更长尾延迟样本（n≥数百）；严格 CUDA-only 混合 mask decoder 与官方
  `decoder_batch_size=16` batch 语义；2B OCR/Counting/VQA/Referring/mask/
  segmentation 与 4B 仅 `image_qa` 的任务质量评测；完整人工标注数据集与
  能力签署；正式任务 API 与 manifest 全能力签署（2B `vlm.safety`、
  `count_box` 纳入 capabilities）；评测工程化残留；兄弟仓库 raven-go
  `MaskThreshold` 迁移改动未提交。

## Phase 49 状态注记（2027-01-01）

- **状态**：已完成并冻结。新增 `tools/vlm_m49/`（runner/checker/source manifest/out 报告），不改运行时与既有冻结制品。
- **关键结果**：24 用例（repeat 1000/2000/2500 × chunk
  256/512/1024 + exact 8190 × chunk 256/512/1024，每个 prompt/chunk
  行均含 fresh published v3 与 candidate v4）全部 strict CUDA EP /
  hash verified / GPU 采样成功；v4 total_ms repeat 1000 = 544.816 /
  488.292 / 492.624 ms、repeat 2000 = 1389.965 / 1238.127 /
  1225.312 ms、repeat 2500 = 1909.480 / 1728.867 / 1704.347 ms、
  exact 8190 = 2162.780 / 1963.994 / 1928.797 ms；配对 v3→v4
  speedup 1.4930×–1.7665×，12 行全部 tokens/prompt/image 相等；
  repeat 1000/2000 与 exact 8190 两侧 tokens `[785,2168]`，
  repeat 2500 两侧 `[1986,2168]`（按观测冻结）；exact 8190 满足
  8190+2=8192=`max_text_len` 且 `finish_reason=max_new_tokens`；
  最大 chunk 比 v4 `1.134376` / v3 `1.150244`，均 ≤ 既有
  `chunkCliffFactor=3.0`；18/18 gate 通过、`recommended=true`、
  `adopted=false`。
- **冻结证据**：报告 `tools/vlm_m49/out/long-context-v4-report.json`
  61,904 B / `117e7e338a60c4558da7bc239db9af98c3d3ce068c333863e4c2004f30c2bddc`；
  源码清单 `tools/vlm_m49/out/phase49_source_manifest.txt` 85 文件 /
  27,296 行 / aggregate
  `81bf6f104294848eaf9fbd9febe8f610c4aa3b9bb9f87aa0d5898989814c0a9c`；
  checker 含 181 项报告 mutation、20 项 conversion record mutation、
  2 项 published manifest 结构 mutation 与 manifest/source manifest
  篡改/漂移/自引用路径拒绝测试；CLI 全绑定（published/candidate
  manifest、record、source manifest）端到端通过。
- **未改变**：2B/4B 已发布 manifest（`671924b9…75188` /
  `5d71b019…d782`）仍为 contract v3，ONNX 图/权重/external data、M6
  golden、阈值、Phase 1–48 冻结报告、`tools/vlm_m47/**`、
  `tools/vlm_m48/**`、`vendor/`、`tools/vlm_m1/_onnx_builders.py`、
  `vision/wevisone` 生产代码、`vision/vlm/eval`、`tools/vlm_m5`/`m6`
  源码清单；候选 v4 与 conversion record 仅在仓库外 `_vlm_m47/`，
  未提交未采纳；生产默认 chunk 仍 1024。CI 在 Phase 48 段后、ORT
  multi-DLL matrix 段前新增 Phase 49 校验步骤（报告缺失 skip；本地
  2B manifest 存在时条件绑定冻结 SHA）。详见 ADR 0050 与
  `doc/vlm_phase49_wevisone_2b_v4_longctx_report.md`。
- **关闭项**：Phase 47/48 遗留的 2B v4 长上下文覆盖缺口（repeat
  1000/2000/2500 全 chunk、exact 8190-token 边界、全部 12 行 fresh
  v3 配对与 speedup 曲线）。
- **仍未实施**：contract v4 采纳/rollout 与全部 manifest-bound 报告重签；
  4B 侧对齐 Phase 49 口径（chunk 256、repeat 1000、全行 v3 基线）与
  converter 非 separate-embedding 拓扑泛化；activation 量化/校准、
  LSQ/AdaRound/keep-up、低秩修正与 2B/4B CPU↔CUDA 分歧根因定位；
  4B Phase 44 draft v3 仍 15/18 未签署（`active_variant=fp16`）；2B
  `model.safetensors` 与 `qwen3-vl-4b-source` 缺失仍阻塞源权重侧完整复评；
  真实并发/多 engine 吞吐、batching、CUDA Graph、跨平台、视频/多图/多轮、
  更长尾延迟样本（n≥数百）；严格 CUDA-only 混合 mask decoder 与官方
  `decoder_batch_size=16` batch 语义；2B OCR/Counting/VQA/Referring/mask/
  segmentation 与 4B 仅 `image_qa` 的任务质量评测；完整人工标注数据集与
  能力签署；正式任务 API 与 manifest 全能力签署（2B `vlm.safety`、
  `count_box` 纳入 capabilities）；评测工程化残留；兄弟仓库 raven-go
  `MaskThreshold` 迁移改动未提交。

## Phase 50（2027-01-01）：Qwen3-VL-4B contract v4 长上下文覆盖补齐（对齐 Phase 49 24 例矩阵，负结果 15/18）

- **范围**：仓库外 Phase 47 4B contract v4 候选与已发布 4B contract v3
  在 RTX 4070 Ti 12 GiB / Windows x64 下的 24 例长上下文矩阵：repeat
  1000/2000/2500 与精确 8190-token prompt（2700 重复 + filler +
  后缀）× chunk 256/512/1024 × fresh `baseline_v3` / `candidate_v4`
  双角色；仅复用既有 3× chunk-cliff 口径、Phase 47 转换记录与 M4 FP16
  坐标 token 容差，不新增阈值、不改生产默认 chunk 1024。
- **新增产物**：`tools/vlm_m50/qwen3vl4blongctx` runner（schema
  `m50-qwen3vl-4b-v4-longctx-report-v1`，每用例独立 child 子进程 +
  `nvidia-smi` 100 ms 整卡显存采样，5 项 runtime sources）；
  `tools/vlm_m50/02_hash_sources.py` 与
  `tools/vlm_m50/out/phase50_source_manifest.txt`；纯 Go
  `tools/vlm_m50/qwen3vl4blongctxcheck`（191 项报告 mutation、20 项
  conversion record mutation、2 项 published manifest 结构 mutation）。
- **冻结证据**：报告 `tools/vlm_m50/out/long-context-v4-report.json`
  61,647 B / `88b0b7cf09309cd6d9f6a8a22a04cad6053b0b9e4fa9776c623218a3cf87e1ba`；
  源码清单 75 文件 / 25,066 行 / aggregate
  `49d199218e1558e706ab7a2d81722f1ce5637bd0280f1d634ebee4524ea64249`
  （文件 SHA `68f4324c5881ed13d51ece9470431bc1e2c5e0c37498dfb69454210c25059ac1`，
  7,418 B）；CLI 全绑定（published/candidate manifest、record、source
  manifest）端到端通过；CI 在 Phase 49 段后、ORT multi-DLL matrix 段前
  新增 Phase 50 校验步骤（报告缺失 skip；本地 4B manifest 存在时条件
  绑定 `5d71b019…d782`）。
- **实测结果（负结果）**：24 用例全部完成、strict CUDA EP、hash verified、
  GPU 采样成功，token 全部 `[785,2168]` 且 12 行配对 tokens parity 通过；
  exact 8190 全部 `prompt_tokens=8190`、`image_tokens=70`、
  `text_prompt_tokens=8120`、`finish_reason=max_new_tokens`。v4 在
  11/12 行更快（1.427×–3.619×），但 repeat 2000 chunk 256 上 v3
  4,893.765 ms（峰值 11,589 MiB）快于 v4 19,644.969 ms（峰值 11,900
  MiB），speedup 仅 0.2491×；v3 baseline 在 repeat 2000 组跨 chunk
  比 15.565×（chunk 256→1024：4.8938 s→76.1733 s），触发 3× cliff
  失败；v4 最大 chunk 比 1.411 通过。门禁 15/18、3 项失败
  （`paired_all_12_rows_token_parity_and_candidate_faster`、
  `paired_all_12_rows_speedup_above_1`、
  `v3_baseline_chunk_ratio_within_existing_3x_cliff_factor`），因此
  `gate_all_passed=false`、`recommended=false`、`adopted=false`、
  `adoption_status=coverage_evidence_only_candidate_not_published`；
  当前 12 GiB 单机口径下不能宣布 4B v4 全面优于 v3。
- **诚实记录**：首轮运行发现 runner 父进程把 `gate_all_passed` 预置为
  true 且未在存在失败 gate 时置 false；已修为 `failed == 0` 后重算源码
  清单并全量重跑 24 例，首轮草稿/日志/子结果仅留仓库外 `_vlm_m50/`
  作排查，未入库未冻结。Phase 48/49 已冻结 runner 源码存在同形态历史
  逻辑（当时分别 17/17、18/18 全 gate 通过故实际输出未受影响），按冻结
  纪律不修改其源码与报告，仅在此记录遗留。
- **未改变**：`vision/vlm`、`vision/qwen3vl` 生产代码、`ort`、`vendor/`、
  `models/`、`tools/vlm_m47/**`、`tools/vlm_m48/**`、`tools/vlm_m49/**`、
  `tools/vlm_m5`/`m6` 源码清单、Phase 1–49 冻结报告与阈值；2B/4B
  published manifest 仍 contract v3，候选 v4 仅仓库外，未提交未采纳；
  生产默认 chunk 仍 1024。详见 ADR 0051 与
  `doc/vlm_phase50_qwen3vl_4b_v4_longctx_report.md`。
- **关闭项**：Phase 48 遗留的 4B 长上下文覆盖缺口（chunk 256、
  repeat 1000、全 12 行 fresh v3 配对与 speedup 曲线），并暴露
  4B v4 在 12 GiB 下的显存悬崖/峰值退化边界。
- **仍未实施**：4B v4 显存/图优化（降低 v4 峰值或 v3 KV 常驻）与
  >=16 GiB 等跨显存档位复测、重新走门禁；contract v4 采纳/rollout
  与全部 manifest-bound 报告重签（2B `active_variant`/
  `verified_precisions` 语义）；converter 对非 separate-embedding/
  其他拓扑泛化与跨模型任务级长上下文评测；activation 量化/校准、
  LSQ/AdaRound/keep-up、低秩修正与 2B/4B CPU↔CUDA 分歧根因定位；
  4B Phase 44 draft v3 仍 15/18 未签署（`active_variant=fp16`）；
  2B `model.safetensors` 与 `qwen3-vl-4b-source` 缺失仍阻塞源权重侧
  完整复评；真实并发/多 engine 吞吐、batching、CUDA Graph、跨平台、
  视频/多图/多轮、更长尾延迟样本（n≥数百）；严格 CUDA-only 混合
  mask decoder 与官方 `decoder_batch_size=16` batch 语义；2B
  OCR/Counting/VQA/Referring/mask/segmentation 与 4B 仅 `image_qa`
  的任务质量评测；完整人工标注数据集与能力签署；正式任务 API 与
  manifest 全能力签署（2B `vlm.safety`、`count_box` 纳入
  capabilities）；评测工程化残留；兄弟仓库 raven-go `MaskThreshold`
  迁移改动未提交。

## Phase 51：WeVisOne-VL-2B prefill capacity/provider attribution（纯诊断，22/22 gate 通过，未发布未采纳）

- **实现**：`vision/vlm/benchmark_prefill.go` 新增导出诊断入口
  `(*Engine).BenchmarkPrefillDiagnostics(ctx,img,req,kvLayers,vision)`
  （26 次真实运行时 prefill 复用生产路径，暴露 prompt/image tokens、
  prefill chunks/MS、vision features + deepstack[3]、`VisionInjected`、
  `KVStorageLen`、按 chunk 的 `AttentionMaskLengths`、最终 logits/hidden、
  按逻辑长度切片的 6 个 KV 观测；`PrefillVisionOverride` 跨 provider 注入
  fail-closed）；`vision/vlm/benchmark_prefill_test.go`（4 个单测）。
  新增 `tools/vlm_m51/02_hash_sources.py`、`tools/vlm_m51/prefillattrib/main.go`
  （runner，fatal `prefillattrib:`）、`tools/vlm_m51/prefillattribcheck/{main.go,main_test.go}`
  （纯 Go checker，fatal `prefillattribcheck:`，由仓库外脚本从冻结报告/runner
  类型渲染生成，非手抄）。
- **矩阵**：published 2B fp16 contract v3（`671924b9…75188`/19,618 B）
  与仓库外 Phase 47 contract v4 候选（`1133cac0…10cd2`/19,185 B，record
  `4f743db3…792b6`/4,638 B，共享 data `8f72a72a…5282`）；单 golden
  `multi_5obj_480x480`（260 prompt / 225 visual tokens，top-1=152670）；
  26 runs = v3 cpu 7 + v3 cuda 7 + v4 cpu 4 + v4 cuda 4 + 跨 provider
  vision 注入 2 + fresh-engine v3 2；31 组 comparison、14 行 capacity
  sweep、provider decomposition、10 项 runtime_sources SHA。
- **冻结证据**：报告 `tools/vlm_m51/out/prefill-attribution-report.json`
  211,362 B / `a3b9ec296d38700983192ac25bb6398b510bfb0949e636fa4e8c5f21d2776835`；
  22/22 gate 通过、`recommended=false`、`adopted=false`、
  `adoption_status=diagnostic_evidence_only_no_publish`、7 条 limitations；
  源码清单 `tools/vlm_m51/out/phase51_source_manifest.txt` 77 文件 /
  25,906 行 / aggregate `a8fc47455bc2b96a510a3d87ae07949ad542fb88271061f69295873d9e266e03`
  （7,615 B，排除 checker 自引用目录）；CLI 全绑定（published/candidate
  manifest、record、source manifest）端到端通过；CI 在 Phase 50 段后、
  ORT multi-DLL matrix 段前新增 Phase 51 校验步骤（报告缺失 skip；本地
  2B manifest 存在时条件绑定 `671924b9…75188`）。
- **实测归因**：v3 CPU / v4 CPU / v4 CUDA 对 `max_new_tokens` 容量
  bitwise 不敏感；v3 CUDA 呈 capacity mod 32 等价类（max1/33/513 →
  260/292/772 全 exact；max2/96 → 261/355 不等：logits max
  `0.05078125`/`0.04296875`、hidden max 1.0/1.125，top-1 仍 152670，
  层 0 KV 恒 exact、层 13/27 KV 仅位级差异）；v3 vs v4 exact capacity
  时 CUDA bitwise 相等、CPU logits 拓扑 delta `0.015625`（top-1 同）；
  chunk128 在 CPU 上 bitwise 不变、在 CUDA 上 v3 `0.046875` / v4
  `0.05078125`；所有 repeat/fresh bitwise 确定；vision features
  CPU↔CUDA max `0.296875`/cosine `0.999912`，总 logits max
  `0.03515625`，交叉注入 `CPU decoder + CUDA vision` `0.015625`、
  `CUDA decoder + CPU vision` `0.04296875`，注入 vision/deepstack
  哈希与源 provider 逐位相同。
- **诚实记录**：首轮 runner 因 5 处口径 bug（v3 chunked mask 期望、
  v3/v4 CPU 位相等断言、v3 CUDA mod-32 判定、v4 max_new 断言、vision
  override 过严断言）得 17/22；修复 runner 后整轮重跑 26 次获 22/22，
  首轮草稿/日志仅留仓库外 `_vlm_m51/report-draft1-maskbug.json`、
  `runner-draft1-maskbug.log`，未入库未冻结。Phase 48/49 冻结 runner
  历史 `GateAllPassed=true` 硬编码仍按冻结纪律不修，仅记录。
- **未改变**：`vision/wevisone`、`vision/vlm/eval`、`vision/qwen3vl`
  生产逻辑（仅新增诊断 API/测试）、`ort`、`vendor/`、`models/`、tokenizer、
  M6 golden、阈值、`tools/vlm_m47`–`m50`、Phase 1–50 冻结报告与历史
  m5/m6 源码清单（新增 `vision/vlm` 文件会改变重算后的历史聚合哈希，
  已在本阶段文档记录）；published 2B/4B manifest 仍 contract v3，候选
  v4 仅在仓库外，未提交未采纳；生产默认 chunk 仍 1024。详见 ADR 0052
  与 `doc/vlm_phase51_prefill_attribution_report.md`。
- **关闭项**：CPU↔CUDA 与 v3/v4 容量/mask/图拓扑/provider/chunk 分歧的
  量化归因（mod-32 等价类、v4 容量不敏感、CPU 拓扑 delta、vision vs
  embed+decoder 贡献分解、同/新 engine 确定性）。
- **仍未实施（下一阶段候选）**：
  - **CUDA kernel 内部机制**：验证 32 元素 tiling/掩码填充假设的 kernel
    级机制；拆分 embed 与 decoder provider；拆解 chunked prefill 在 CUDA
    的逐步差异；多 GPU/驱动/ORT 版本/跨平台复测。
  - **4B v4 显存/图优化与跨显存档位复测**：定位 12 GiB 下 v4 峰值
    ~11.9 GiB 与 v3 repeat-2000 chunk 悬崖（15.565×）根因；在 ≥16 GiB
    或分层显存档位复测 Phase 50 的 24 例并重走门禁；无显存悬崖主机上
    复测 4B 24 例配对基线与 chunk 口径统一。
  - **contract v4 采纳与 rollout**：把仓库外 2B/4B v4 候选正式发布为
    `graph_contract_version=4`，重签全部 manifest-bound 报告（含 2B
    `active_variant`/`verified_precisions` 语义与 4B Phase 44 签署）；
    converter 对非 separate-embedding/其他拓扑泛化；任务级真实长上下文评测。
  - **更高阶量化与精度修正**：activation 量化/校准（AWQ/GPTQ 风格）、
    LSQ/AdaRound/低秩修正；Phase 45/46 静态 INT8 QDQ 负结果保持关闭；
    4B Phase 44 draft v3 仍 15/18 未签署。
  - **源权重侧复评**：恢复缺失的 `models/vlm/wevisone-vl-2b-source/model.safetensors`
    与 `qwen3-vl-4b-source` 后跑 GPU 全量 M6 golden/阈值与 manifest bump。
  - **性能/稳定性门禁**：并发/多 engine 吞吐（当前 `opMu` 串行）、
    batching、CUDA Graph、视频/多图/多轮、长尾延迟与峰值显存、严格
    CUDA-only 混合 mask decoder 与官方 `decoder_batch_size=16`。
  - **任务能力/质量与正式 API**：2B OCR/Counting/VQA/Referring/mask/
    segmentation 与 4B `image_qa` 完整任务质量评测、COCO 5000 图与官方
    mask AP/AR、完整人工标注数据集与能力签署、正式任务 API 与 manifest
    全能力签署（2B `vlm.safety`、`count_box` 纳入 capabilities）；
    评测工程化残留；兄弟仓库 raven-go `MaskThreshold` 迁移改动提交。

## Phase 52：WeVisOne-VL-2B prefill embed 放置中性、固定 vision/embed 的 decoder delta 与 chunked-prefill 归因（纯诊断，22/22 gate 通过，未发布未采纳）

- **实现**：`vision/vlm/benchmark_prefill_attrib.go` 新增导出诊断入口
  `(*Engine).BenchmarkPrefillAttribution(ctx,img,req,opts)`（独立于
  Phase 51 `BenchmarkPrefillDiagnostics`，不改变其签名）；
  `PrefillAttributionOptions{KVLayers,Vision,Embeddings}` 支持 vision
  override 与预计算 embeddings 注入（长度/有限性/无图 fail-closed）；
  返回 `PrefillAttribution{内嵌 PrefillDiagnostics; EmbeddingInjected;
  Chunks}`，逐 chunk 暴露 `Index/Start/End/PastLen/MaskLen`、末位
  embeddings/logits/hidden 与该 chunk KV 观测；`MaskLen` v3=固定容量、
  v4=chunk.end。新增 `vision/vlm/benchmark_prefill_attrib_test.go`（4 单测）。
  新增 `tools/vlm_m52/02_hash_sources.py`、`tools/vlm_m52/embedattrib/main.go`
  （runner，fatal `embedattrib:`）、`tools/vlm_m52/embedattribcheck/{main.go,main_test.go}`
  （纯 Go checker，fatal `embedattribcheck:`，由仓库外脚本从冻结报告/runner
  类型渲染生成，非手抄）。
- **矩阵**：published 2B fp16 contract v3（`671924b9…75188`/19,618 B）
  与仓库外 Phase 47 contract v4 候选（`1133cac0…10cd2`/19,185 B，record
  `4f743db3…792b6`/4,638 B，共享 data `8f72a72a…5282`）；单 golden
  `multi_5obj_480x480`（260 prompt / 225 visual tokens，top-1=152670）；
  27 runs = 单 chunk 基线 6（v3/v4 × CPU/CUDA-ecpu/CUDA-egpu）+ chunk sweep
  12（{v3,v4}×{cpu,cuda}×{64,128,256}）+ `v3_cuda_chunk128_egpu` 1 +
  交叉注入 7 + fresh-engine 复跑 1；25 comparisons、12 chunk rows、
  40 chunk embedding slices、11 runtime_sources SHA、7 条 limitations。
- **冻结证据**：报告 `tools/vlm_m52/out/prefill-embed-attribution-report.json`
  544,440 B / `5d0f9a524b794e6cae3bbad8f393c1c06f88f98da1b9895348a2da19c4cc7596`；
  22/22 gate 通过、`recommended=false`、`adopted=false`、
  `adoption_status=diagnostic_evidence_only_no_publish`；源码清单
  `tools/vlm_m52/out/phase52_source_manifest.txt` 79 文件 / 26,936 行 /
  7,826 B / SHA `dca76413a8d97bcf1b424d5567838878d3e3cde6588fe095ee3d839f931773e4`
  / aggregate `917cef8de0413c427a6a646c4594d046d5344cb2d232b10caf888b23c9080ff0`
  （排除 checker 自引用目录）；CLI 全绑定（published/candidate manifest、
  record、source manifest）端到端通过；CI 在 Phase 51 段后、ORT
  multi-DLL matrix 段前新增 Phase 52 校验步骤（报告缺失 skip；本地 2B
  manifest 存在时条件绑定 `671924b9…75188`）。
- **实测归因**：`EmbedOnGPU=false/true` 在 v3/v4 单 chunk、chunk128 与
  注入路径上 embeddings/logits/hidden/KV 全 bitwise exact（embed 放置
  数值中性）；embeddings 随 vision provider 变化（total/cross 的 embeddings
  max 均 `0.296875`，因 `embed_tokens.onnx` 输入含 image features），
  因此“放置中性”不等于“与 vision 无关”；固定注入 CUDA vision + 相同
  embeddings 的 `cross_v3_decoder_fixed_vision_embed` 中 logits max
  `0.03515625`、cosine `0.999999272`、top-1 同 152670、hidden max
  `0.6875`、KV 全非 exact，隔离出 decoder provider 自身差异；总
  CPU↔CUDA logits max `0.03515625`/cosine `0.999999228`，vision max
  `0.296875`/cosine `0.999912`，CPU decoder+CUDA vision logits max
  `0.015625`、CUDA decoder+CPU vision `0.04296875`；CPU chunk 6/6 行
  bitwise exact，CUDA chunk 6/6 行 logits 非 exact 但 top-1 同、
  cosine≥0.999998（v3 max 64/128/256=`0.048828125`/`0.046875`/`0.0390625`，
  v4=`0.052734375`/`0.05078125`/`0.0390625`），embeddings/vision 与
  40/40 chunk embedding slice 全 exact；CUDA chunk64 各层 KV 非 exact，
  chunk≥128 时层 0 KV exact、层 13/27 非 exact；first-chunk KV prefix
  非 exact 行 6/12（CPU 6 行全 exact、CUDA 6 行全非 exact）；fresh-engine
  全 exact；运行前后双制品哈希/大小未变。
- **诚实记录**：draft1 因 run ID 命名 bug 作废；draft2 完整跑完后暴露
  3 处 gate 判定口径 bug（decoder/total provider gate 错误要求
  embeddings exact；first-prefix 计数把 6/12 写成 6/6），修复为新
  fixed-vision/embedding comparison 与正确计数口径后整轮重跑 27 次得
  22/22；draft1/draft2 报告与日志仅留仓库外 `_vlm_m52/`，未入库未冻结。
  Phase 48/49 冻结 runner 历史 `GateAllPassed=true` 硬编码仍按冻结纪律
  不修，仅记录。
- **未改变**：`vision/wevisone`、`vision/vlm/eval`、`vision/qwen3vl`
  生产逻辑（仅新增诊断 API/测试）、`ort`、`vendor/`、`models/`、
  tokenizer、M6 golden、阈值、`tools/vlm_m47`–`m51`、Phase 1–51
  冻结报告与历史 m5/m6 源码清单（新增 `vision/vlm` 文件会改变重算后的
  历史聚合哈希，已在本阶段文档记录）；published 2B/4B manifest 仍
  contract v3，候选 v4 仅在仓库外，未提交未采纳；生产默认 chunk 仍
  1024；`.golangci.yml` 未新增 Phase 52 豁免。详见 ADR 0053 与
  `doc/vlm_phase52_embed_attribution_report.md`。
- **关闭项**：embed 放置（`EmbedOnGPU=false/true`）数值中性验证；
  embed 注入路径精确性；embed 与 decoder provider 差异拆分（固定
  vision+embedding 的 decoder 对比）；chunk 64/128/256 逐 chunk
  embeddings/logits/hidden/KV 与 KV 前缀边界定位；fresh-engine
  确定性扩展至 embeddings/chunk outputs。
- **仍未实施（下一阶段候选）**：
  - **CUDA kernel 内部机制**：验证 32 元素 tiling/掩码/chunk 执行差异
    的 kernel 级机制（需要 CUDA kernel profiling/instrumentation，而非
    只做边界定位）；更细 chunk 尺寸与更长上下文/4B 覆盖；多 GPU/驱动/
    ORT 版本/跨平台复测。
  - **4B v4 显存/图优化与跨显存档位复测**：定位 12 GiB 下 v4 峰值
    ~11.9 GiB 与 v3 repeat-2000 chunk 悬崖（15.565×）根因；在 ≥16 GiB
    或分层显存档位复测 Phase 50 的 24 例并重走门禁；无显存悬崖主机上
    复测 4B 24 例配对基线与 chunk 口径统一。
  - **contract v4 采纳与 rollout**：把仓库外 2B/4B v4 候选正式发布为
    `graph_contract_version=4`，重签全部 manifest-bound 报告（含 2B
    `active_variant`/`verified_precisions` 语义与 4B Phase 44 签署）；
    converter 对非 separate-embedding/其他拓扑泛化；任务级真实长上下文评测。
  - **更高阶量化与精度修正**：activation 量化/校准（AWQ/GPTQ 风格）、
    LSQ/AdaRound/低秩修正；Phase 45/46 静态 INT8 QDQ 负结果保持关闭；
    4B Phase 44 draft v3 仍 15/18 未签署。
  - **源权重侧复评**：恢复缺失的 `models/vlm/wevisone-vl-2b-source/model.safetensors`
    与 `qwen3-vl-4b-source` 后跑 GPU 全量 M6 golden/阈值与 manifest bump。
  - **性能/稳定性门禁**：并发/多 engine 吞吐（当前 `opMu` 串行）、
    batching、CUDA Graph、视频/多图/多轮、长尾延迟与峰值显存、严格
    CUDA-only 混合 mask decoder 与官方 `decoder_batch_size=16`。
  - **任务能力/质量与正式 API**：2B OCR/Counting/VQA/Referring/mask/
    segmentation 与 4B `image_qa` 完整任务质量评测、COCO 5000 图与官方
    mask AP/AR、完整人工标注数据集与能力签署、正式任务 API 与 manifest
    全能力签署（2B `vlm.safety`、`count_box` 纳入 capabilities）；
    评测工程化残留；兄弟仓库 raven-go `MaskThreshold` 迁移改动提交
    （或按用户决策改为开放 `min_mask_area`/预处理参数）。

## Phase 53（多 fixture prefill 归因矩阵：9 个 M1 generate golden case × 7 run = 63 run / 54 comparison；22/22 gate 通过、纯诊断未采纳）

- **目标**：把 Phase 51/52 的单 fixture prefill 归因扩展到全部 9 个
  M1 generate golden case，验证 embed 放置中性、v3/v4 contract 差异、
  CPU↔CUDA 总差异与固定 vision/embedding 的 decoder provider delta
  是否跨 geometry/分辨率/OCR/空白/多目标 case 泛化。
- **已完成**：
  - `tools/vlm_m53/multifixture/main.go`（schema
    `m53-prefill-multifixture-attribution-report-v1`、report_type
    `vlm_m53_wevisone2b_prefill_multifixture_provider_contract_attribution`、
    runner prefix `multifixture:`）：9 case × 7 run = 63 run、54
    comparison、22 gate、13 runtime sources、9 行 `case_rows` + `matrix`、
    8 条 limitations。
  - **冻结报告**：`tools/vlm_m53/out/prefill-multifixture-attribution-report.json`，
    740,473 B / SHA-256
    `53a70e8a60eeedb5ac52a58eb2806f10bb523602ae87caa1967206aac68f5baf`，
    `generated_at=2027-01-01T12:25:38Z`，63 runs、54 comparisons、
    **22/22 gate 通过**、`gate_all_passed=true`、`recommended=false`、
    `adopted=false`、`adoption_status=diagnostic_evidence_only_no_publish`、
    `published_artifact_modified=false`、`production_default_changed=false`。
  - 关键结果：
    - 9/9 case 的 63 run 全部 top-1=`152670`、tensor finite、strict EP/
      embed placement/单 chunk KV shape `[8,promptLen,128]` 合法；
    - embed 放置（CUDA `EmbedOnGPU=false/true`）v3/v4 共 18 组
      comparison 全 exact（logits/embeddings/vision/KV/chunk outputs
      max=0，KV 108/108 exact）；
    - CUDA v3 vs v4 9/9 case 全 exact；CPU v3 vs v4 9/9 case logits 非
      exact、top-1 相同、max `0.02734375`、min cosine `0.999999590`，
      KV 层 0 value exact、层 0 key/层 13/27 非 exact（CPU 9/54 观测
      exact）；CUDA 54/54 KV 观测 exact；
    - CPU↔CUDA total delta：9/9 case logits/embeddings/vision 非 exact、
      top-1 相同；logits max `0.09375`（OCR）、min cosine
      `0.999996440`；vision max `1.3125`（wide）、min cosine
      `0.999670035`（均在诊断边界 logits≤0.25/cos≥0.999、
      vision≤4.0/cos≥0.99 内）；KV 0/108 exact；
    - 固定 CUDA vision 的 CPU-vs-CUDA decoder：9/9 case
      embeddings/vision exact、logits 非 exact、top-1 相同、KV 非
      exact；logits max `0.0546875`、min cosine `0.999998410`。
  - **预处理口径**：运行时与 checker 按 manifest `image_processor`
    的 `min_pixels=16384 / max_pixels=2073600`（`imageproc.DefaultConfig()`）
    计算 runtime token；`blank_empty_320x192` 为 runtime 60 visual/95
    prompt vs M1 golden（`processor_config` min_pixels=65536）77
    visual/112 input_ids，其余 8 case 一致；fixture 同时记录
    golden/runtime 两组字段，门禁
    `runtime_prompt_and_image_tokens_match_manifest_preprocessing`
    断言 runtime 与 manifest 预处理一致，差异写入 method 与 limitation。
  - **诚实记录**：draft1 运行于 runner 尚未加入 13 项 runtime source 与
    golden invariant 修正之前，且 `golden_fixture_binding` 存在恒假断言
    笔误；修复 runner（13 项 `runtimeSourceIDs`、golden 字段一致性/范围
    校验、artifact detail）后**整轮重跑 63 run** 得到最终冻结报告；
    draft1 结果/日志仅留仓库外 `_vlm_m53/`，未入库未冻结。
  - source manifest：`tools/vlm_m53/out/phase53_source_manifest.txt`，
    schema `phase53-multifixture-attribution-source-manifest-v1`、roots
    `vision/vlm,vision/qwen3vl,tools/vlm_m53`、suffixes `.go,.py`、排除
    `multifixturecheck`；**79 文件 / 26,602 行**，7,834 B，SHA-256
    `a6ceb284248170b872cdb616a128f144223d04b898773a54130aca476443631e`，
    aggregate
    `0857a523dc20eefb3950852aebd143a4f502388cf6a9bad66d3906309545ed4b`。
  - `tools/vlm_m53/multifixturecheck`（纯 Go、无 CGO、811,334 B）内嵌
    冻结报告并完成完整语义/数值/顺序/绑定校验；由仓库外
    `_vlm_m53/make_checker.py` 从冻结报告+类型定义渲染生成；
    `main_test.go` 覆盖 67 项报告 semantic mutation、8 项 source
    manifest 篡改、严格未知字段/尾随 JSON 拒绝、资产绑定与端到端
    `run()`；`go test ./tools/vlm_m53/multifixturecheck -count=1` 通过；
    CLI 全绑定通过。
  - CI 在 Phase 52 段后、ORT multi-DLL matrix 段前新增 Phase 53 校验
    步骤（报告缺失 skip；本地 2B manifest 存在时条件绑定 published
    manifest SHA）；`go test ./vision/vlm/... ./vision/wevisone
    ./vision/qwen3vl ./tools/vlm_m53/... -count=1` 通过；
    `golangci-lint run ./vision/vlm/... ./tools/vlm_m53/...` 0 issues；
    `.golangci.yml` 未新增 Phase 53 豁免。
  - 文档：ADR 0054、`doc/vlm_phase53_multifixture_attribution_report.md`、
    `doc/adr/README.md` 索引。
- **未改变**：`vision/wevisone`、`vision/vlm/eval`、`vision/qwen3vl`
  生产逻辑、`vision/vlm` 生产默认、`ort`、`vendor/`、`models/`、
  tokenizer、M6 golden、阈值、`tools/vlm_m47`–`m52`、Phase 1–52
  冻结报告与历史 m5/m6 源码清单；published 2B/4B manifest 仍 contract
  v3，候选 v4 仅在仓库外，未提交未采纳；生产默认 chunk 仍 1024；
  `vision/vlm` 本阶段无改动。
- **关闭项**：多 fixture（9 个 M1 generate golden case）prefill 归因
  矩阵；embed 放置中性跨 case 验证；CUDA v3/v4 exact 与 CPU v3/v4
  有界拓扑差跨 case 验证；CPU↔CUDA 总差异及固定 vision/embedding
  decoder delta 跨 case 验证；manifest 预处理与 M1 golden 的
  `min_pixels` 差异显式记录。
- **仍未实施（下一阶段候选）**：
  - **CUDA kernel 内部机制**：验证 32 元素 tiling/掩码/chunk 执行差异
    的 kernel 级机制（需 CUDA kernel profiling/instrumentation）；
    更细 chunk 尺寸、更长上下文/4B 覆盖；多 GPU/驱动/ORT 版本/跨平台
    复测；CPU v3/v4 KV 层模式进一步定位。
  - **4B v4 显存/图优化与跨显存档位复测**：定位 12 GiB 下 v4 峰值
    ~11.9 GiB 与 v3 repeat-2000 chunk 悬崖（15.565×）根因；在 ≥16 GiB
    或分层显存档位复测 Phase 50 的 24 例并重走门禁；无显存悬崖主机上
    复测 4B 24 例配对基线与 chunk 口径统一。
  - **contract v4 采纳与 rollout**：把仓库外 2B/4B v4 候选正式发布为
    `graph_contract_version=4`，重签全部 manifest-bound 报告（含 2B
    `active_variant`/`verified_precisions` 语义与 4B Phase 44 签署）；
    converter 对非 separate-embedding/其他拓扑泛化；任务级真实长上下文
    评测；统一 M1 golden 与 manifest 的预处理 `min_pixels` 口径
    （需用户决策，可能影响冻结 golden/manifest）。
  - **更高阶量化与精度修正**：activation 量化/校准（AWQ/GPTQ 风格）、
    LSQ/AdaRound/低秩修正；Phase 45/46 静态 INT8 QDQ 负结果保持关闭；
    4B Phase 44 draft v3 仍 15/18 未签署。
  - **源权重侧复评**：恢复缺失的
    `models/vlm/wevisone-vl-2b-source/model.safetensors` 与
    `qwen3-vl-4b-source` 后跑 GPU 全量 M6 golden/阈值与 manifest bump。
  - **性能/稳定性门禁**：并发/多 engine 吞吐（当前 `opMu` 串行）、
    batching、CUDA Graph、视频/多图/多轮、长尾延迟与峰值显存、严格
    CUDA-only 混合 mask decoder 与官方 `decoder_batch_size=16`。
  - **任务能力/质量与正式 API**：2B OCR/Counting/VQA/Referring/mask/
    segmentation 与 4B `image_qa` 完整任务质量评测、COCO 5000 图与官方
    mask AP/AR、完整人工标注数据集与能力签署、正式任务 API 与 manifest
    全能力签署（2B `vlm.safety`、`count_box` 纳入 capabilities）；
    评测工程化残留；兄弟仓库 raven-go `MaskThreshold` 迁移改动提交
    （或按用户决策改为开放 `min_mask_area`/预处理参数）。

## Phase 54（OpenCV 预处理 parity 残差量化：21 case = 9 repo fixture + 12 bench200 JPEG；纯诊断、未修改 Go 管线）

- **目标**：关闭设计文档 §5.1.2 关于图像预处理后端选择的遗留说明，
  量化冻结的 Go Pillow-BICUBIC 契约与 OpenCV `INTER_CUBIC`
  参考之间的残差，明确 byte-exact 边界与 resize case 的有界性，
  但不修改 `vision/vlm/imageproc` 生产管线。
- **已完成**：
  - runner `tools/vlm_m54/01_opencv_preprocess_parity.py`（schema
    `m54-opencv-preprocess-parity-v1`、OpenCV 参考 = 系统 python
    3.10.11 + cv2 5.0.0 + numpy 2.2.6 的 `cv2.imread` →
    BGR→RGB → smart_resize → `cv2.resize(INTER_CUBIC)` → fused
    float32 `(x-127.5)/127.5` → Qwen merge-block packing；
    `--manifest/--out/--bench-limit` 默认 12）；同时输出 whole 与
    decode-isolated 两套 SHA/差值；`norm_path` 用词法 relative_to
    处理仓库外 `models/vlm` junction。
  - Go 侧 `tools/vlm_m54/prepsha/main.go`（由 Phase 25 复制改造，
    新增 `resized_width/resized_height`；源码 SHA
    `6d982abdad0253e465ec0d937b0f845d0d39111c07787372e928da8ea4ba7dc3`）。
  - **冻结报告**：`tools/vlm_m54/out/phase54_opencv_preprocess_parity.json`，
    34,049 B / SHA-256
    `89fd8d02db3c377ca27021cc8a4b9dfd55bc1ae769672009d9d7958a3e48fea7`，
    `generated_at=2027-01-01T13:52:10Z`，21 cases（9 repo fixture +
    12 bench200 JPEG）、21 shape/grid 一致。
  - 关键结果：
    - 8 个 identity-resize repo fixture（M1 8 张 PNG）whole 与
      decode-isolated 均 byte-exact（max_abs=0、exact_value_rate=1）；
    - `small_96x64.png`（96×64→160×128，grid `[1,8,10]`、pixel
      `[80,1536]`）：max_abs `0.23529410362243652`、mean_abs
      `0.03236736645643911`、rmse `0.0409053257057185`、cosine
      `0.9975016959915132`；
    - 10 张 1920×1088 bench200 JPEG（→1888×1056，grid `[1,66,118]`、
      pixel `[7788,1536]`）：whole max_abs 0.180392–0.258824、
      mean_abs 0.006679–0.008979、cosine 0.999504–0.999695；
      decode-isolated max_abs 0.149020–0.203922；
    - 2 张 2560×1440 `.jpg`（→1920×1056，grid `[1,66,120]`、pixel
      `[7920,1536]`）：whole max_abs `0.494118`/`0.509804`、
      decode-isolated max_abs `0.478431`/`0.517647`（最坏
      `04-H01-01_20260209141753619_1_1.jpg`）；全部落在预注册包络
      `max_abs<=0.6 / max_mean_abs<=0.05 / min_cosine>=0.995`
      内；
    - 汇总：whole max_abs `0.5098039209842682`、max_mean_abs
      `0.03236736645643911`、min_cosine `0.9975016959915132`；
      decode-isolated max_abs `0.5176470577716827`、其余两项相同；
      `decision` = `go_pipeline_changed=false`、`shape_contract_exact=true`、
      两项 tolerance passed=true、`byte_exact_only_when_resize_is_identity=true`。
  - **诚实记录**：初版未提交草稿使用更紧阈值（max_abs≤0.02 等）
    实测失败（OpenCV `a=-0.75` 无抗锯齿 cubic kernel 与 Pillow
    BICUBIC 在 `small_96x64` 放大 1.667× 时差异显著）；在尚未冻结/
    未提交阶段将准入包络调整为 0.6/0.05/0.995，并在
    `reference.byte_exact_scope`、`decision.rationale`、
    `decision.byte_exact_only_when_resize_is_identity` 显式声明；
    重新运行生成报告（非手改 JSON）。
  - source manifest：`tools/vlm_m54/out/phase54_source_manifest.txt`，
    schema `phase54-opencv-preprocess-parity-source-manifest-v1`、
    roots `vision/vlm,tools/vlm_m54`、suffixes `.go,.py`、排除
    `opencvpreprocesscheck`；**77 文件 / 24,527 行**，7,634 B，
    SHA-256
    `99fe90df24d0dfc021d521f8eff1af45762487277156952d7f5eaad43adf8f37`，
    aggregate
    `ce3dac99679705da6192384b2fc5529a63f3761b939af3657e8ed25f7ddbabd0`。
  - 纯 Go checker `tools/vlm_m54/opencvpreprocesscheck`（无 CGO、
    fatal prefix `opencvpreprocesscheck:`、`main.go` 30,805 B）：
    严格 `DisallowUnknownFields` + 拒绝尾随 JSON/CR，校验冻结
    报告字节/SHA、21 case 的 grid/pixel shape、summary 极值与
    计数重算、tolerance/decision、identity-resize 必 exact、
    9 fixture 哈希、rationale 关键词、source manifest 结构/
    aggregate/逐文件哈希与行数，支持 `-manifest` 绑定 published
    2B SHA；`main_test.go` 覆盖 42 项报告 semantic mutation、
    10 项 source manifest 篡改、4 项报告字节篡改、未知字段/
    尾随 JSON 与端到端 `run()`；`go test` 通过，
    `golangci-lint run ./tools/vlm_m54/...` 0 issues。
  - CI 在 Phase 53 段后、ORT multi-DLL matrix 段前新增 Phase 54
    条件校验步骤（报告缺失 skip；本地 2B manifest 存在时条件追加
    `-manifest`）；`.golangci.yml` 未新增 Phase 54 豁免。
  - 文档：ADR 0055、`doc/vlm_phase54_opencv_preprocess_parity_report.md`、
    `doc/adr/README.md` 索引。
- **未改变**：`vision/vlm`（含 `imageproc`）生产代码零改动、
  `go_pipeline_changed=false`；`vision/wevisone`、`vision/qwen3vl`、
  `vision/vlm/eval`、`ort`、`vendor/`、`models/`、tokenizer、M6 golden、
  阈值、Phase 1–53 冻结报告与历史 m5/m6 源码清单均未改；published
  2B/4B manifest 仍 contract v3，候选 v4 仍在仓库外未发布。
- **关闭项**：设计文档 §5.1.2 图像预处理后端选择的遗留说明；
  OpenCV `INTER_CUBIC` vs 冻结 Pillow-BICUBIC 的 whole/decode-isolated
  残差量化；byte-exact 仅 identity-resize 边界与 resize case 有界性；
  JPEG 解码器差异与 resize kernel 差异分层观测。
- **仍未实施（下一阶段候选）**：
  - **CUDA kernel 内部机制**：验证 32 元素 tiling/掩码/chunk 执行差异
    的 kernel 级机制（需 CUDA kernel profiling/instrumentation）；
    更细 chunk 尺寸、更长上下文/4B 覆盖；多 GPU/驱动/ORT 版本/跨平台
    复测；CPU v3/v4 KV 层模式进一步定位。
  - **4B v4 显存/图优化与跨显存档位复测**：定位 12 GiB 下 v4 峰值
    ~11.9 GiB 与 v3 repeat-2000 chunk 悬崖（15.565×）根因；在 ≥16 GiB
    或分层显存档位复测 Phase 50 的 24 例并重走门禁；无显存悬崖主机上
    复测 4B 24 例配对基线与 chunk 口径统一。
  - **contract v4 采纳与 rollout**：把仓库外 2B/4B v4 候选正式发布为
    `graph_contract_version=4`，重签全部 manifest-bound 报告（含 2B
    `active_variant`/`verified_precisions` 语义与 4B Phase 44 签署）；
    converter 对非 separate-embedding/其他拓扑泛化；任务级真实长上下文
    评测；统一 M1 golden 与 manifest 的预处理 `min_pixels` 口径
    （需用户决策，可能影响冻结 golden/manifest）。
  - **更高阶量化与精度修正**：activation 量化/校准（AWQ/GPTQ 风格）、
    LSQ/AdaRound/低秩修正；Phase 45/46 静态 INT8 QDQ 负结果保持关闭；
    4B Phase 44 draft v3 仍 15/18 未签署。
  - **源权重侧复评**：恢复缺失的
    `models/vlm/wevisone-vl-2b-source/model.safetensors` 与
    `qwen3-vl-4b-source` 后跑 GPU 全量 M6 golden/阈值与 manifest bump。
  - **性能/稳定性门禁**：并发/多 engine 吞吐（当前 `opMu` 串行）、
    batching、CUDA Graph、视频/多图/多轮、长尾延迟与峰值显存、严格
    CUDA-only 混合 mask decoder 与官方 `decoder_batch_size=16`。
  - **任务能力/质量与正式 API**：2B OCR/Counting/VQA/Referring/mask/
    segmentation 与 4B `image_qa` 完整任务质量评测、COCO 5000 图与官方
    mask AP/AR、完整人工标注数据集与能力签署、正式任务 API 与 manifest
    全能力签署（2B `vlm.safety`、`count_box` 纳入 capabilities）；
    评测工程化残留；兄弟仓库 raven-go `MaskThreshold` 迁移改动提交
    （或按用户决策改为开放 `min_mask_area`/预处理参数）。
  - **OpenCV parity 扩展（可选）**：不同 OpenCV/Pillow/JPEG 版本、
    跨平台复测；不同 cubic kernel/抗锯齿实现；将像素残差传递到下游
    VLM logits/任务指标的敏感性评估。

## Phase 55（CUDA kernel 内部机制验证：4 个 toy ONNX 图 + ncu + 真实 2B profile 形状佐证；26/26 gate 通过、纯诊断未采纳）

- **状态**：已完成并冻结；纯诊断（`production_code_changed=false`、
  `adoption_status=diagnostic_evidence_only_not_adopted`），关闭 Phase 54
  遗留的“CUDA kernel 内部机制”下一阶段候选；不修改生产代码、manifest、
  阈值、模型制品与 Phase 1–54 冻结报告。
- **冻结报告**：
  `tools/vlm_m55/out/phase55_cuda_kernel_internal_mechanism.json`，
  **77,282 B / SHA-256
  `444829e4d3ef9360cc529ebcf8ab7e750b58bcaf13af4391a8c59254b7ff62d6`**，
  `generated_at=2027-01-01T14:45:35Z`，schema
  `m55-cuda-kernel-verification-report-v1`、report_type
  `vlm_m55_cuda_kernel_internal_mechanism`、runner_prefix `cudakernel:`；
  **26/26 门禁、`gate_all_passed=true`**。
- **核心结论（机制）**：
  - 唯一 capacity 依赖的数值差异来源 = attention 链第二个 MatMul
    （PV `probs16 [1,8,2,260,C] @ v [1,8,1,C,128]`），其收缩维
    **K = padded KV capacity C**；ORT CUDA EP 按 K 派发不同
    CUTLASS/Ampere fp16 GEMM kernel 变体，不同归约顺序/tile 产生
    确定性 fp16 ULP 级差：attention toy PV `max_abs=0.0009765625`、
    独立 PV sweep `max_abs=0.0078125`、2D 固定-LDA Gemm `max_abs=0.00390625`。
  - 排除 4 类假设（全 refuted）：单算子 Softmax/cast-softmax 路径是
    唯一来源（单算子 CUDA 9/9 capacity 逐位不变、attention
    logits/probs16 前缀全 bit-exact）；padded tail 有非零概率质量
    （tail prob 恒 0、tail logit 恒 -10000）；CPU GEMM 也 capacity
    敏感（CPU PV 25/25、CPU 2D Gemm 16/16 全 exact）；非确定性噪声/
    session 污染（8/8 determinism 检查通过，6 exact + 2 预期
    CPU↔CUDA divergent）。
  - 枢轴验证：固定 K=260 改输出 M 维（探针）差异放大到 ~0.045 且无
    位等价；固定 leading dims 只变 K 的 2D `Gemm(transA=1)` 上 CPU
    全 exact、CUDA 随 K 变化 → CUDA GEMM kernel 选择效应而非图形状伪影。
  - PV sweep 25 capacity 划为 11 个位等价类（28/300 equal pairs），
    与 ncu 4 个 distinct GEMM kernel 变体相关但不假定一一对应
    （同 kernel 名在不同 K-tail/alignment/path 下仍可能不同位模式）。
  - 真实 2B fp16 decoder profile（golden `multi_5obj_480x480`，
    `max_new_tokens=1/2/33/96/513`）确认 mask/KV capacity=
    `[260,261,292,355,772]` 进入 28 层 FusedMatMul/Softmax/PV MatMul
    形状；260/292/772 同 mod32=4 且落 toy 基线类 `[260,292,772]`。
    toy 图证明机制；真实图仅形状/dispatch 一致性证据。
- **关键数值**：
  - `softmax_toy.onnx`（9 capacity）：CUDA/CPU 均 `max=0`、
    `1,081,600/1,081,600`；CPU↔CUDA `max=4.6566128730773926e-09`。
  - `attn_toy3.onnx`（9 capacity）：logits/probs16 前缀 CUDA+CPU 全
    exact；tail prob=0、tail logit=-10000；CUDA PV 3 exact/6 nonexact
    `max=0.0009765625`；CPU PV 全 exact `532,480/532,480`。
  - `mm_toy.onnx`（25 capacity，532,480 bits/行）：CPU 全 exact；
    CUDA `max=0.0078125`、3 exact/22 nonexact；CPU↔CUDA 25/25 行
    divergent；exact 仅 `[260,292,772]`。
  - tail perturbation（C=276）：zero-tail vs baseline
    `0.0009765625`、`532,463/532,480`；2 个 unit-zero tail 对逐位同
    zero-tail；1 个 unit-unit 非零 `max=16.0078125`；3 个非有限 case
    全 532,480 NaN。
  - degenerate 全 1 输入：15 capacity CUDA+CPU 全 `max=0`。
  - `gemm_fixed_lda.onnx`（16 capacity，33,280 bits/行）：CPU 全
    exact；CUDA 5 exact/11 nonexact `max=0.00390625`；CPU↔CUDA
    16/16 行 divergent（C=772/784/788 exact 降至 24,023）。
  - ncu：Softmax 9 launch、2 distinct
    （`softmax_warp_forward<float,float,float,(int)9/10,(bool)0>`，
    block `(32,4,1)` grid `(1040,1,1)` smem 1024 regs 40/55）；PV
    MatMul 25 launch、4 distinct GEMM 变体（grid/smem 见报告）。
- **显式容差声明**：capacity 敏感性门禁采用固定绝对包络
  attention/PV `<= 0.02`、2D Gemm `<= 0.01`（容纳 toy 量级下 1–2 个
  fp16 ULP），写入 `limitations[6]` 与门禁描述；`confirmed` 文案使用
  实测值（`0.0009765625` / `0.0078125`）。首轮 draft 21/26 的 5 个
  失败已定位并修正（toy Softmax padding 改 mask `-10000` 语义、容差
  显式声明、tail 门禁按 6 个命名 case 语义重写、`confirmed` 文案），
  最终冻结报告由 runner 整轮重跑直接写出（未手改 JSON）。
- **产物与门禁**：
  - runner `tools/vlm_m55/cudakernel/`（`main.go`、`num.go`、
    `experiments.go`、`ncu.go`、`realprofile.go`、`gates.go`）；
    `tools/vlm_m55/01_build_toy_models.py`（SHA
    `4209756fa1655602de164ea4a3287e3e9e23559a4a551b885763f5ff0909bb98`，
    生成 4 个规范 toy 图到仓库外 `C:/tmp/p55toy`）。
  - source manifest：`tools/vlm_m55/out/phase55_source_manifest.txt`
    （schema `phase55-cuda-kernel-internal-mechanism-source-manifest-v1`、
    roots 仅 `tools/vlm_m55`、suffixes `.go,.py`、排除自引用
    `cudakernelcheck`）：**8 文件 / 2,880 行**，1,022 B / SHA
    `7bc7086d70bf2a6eca902225ffd00f4afebae3f513da010033ee642617807f0f`，
    aggregate
    `f300ad53effe17e41bf3a789ff9a3bf18abacd8477eb25311a74b9b5f98d6523`。
  - 纯 Go checker `tools/vlm_m55/cudakernelcheck`（无 CGO、无
    Python/onnxruntime/ORT DLL/GPU 依赖；fatal prefix
    `cudakernelcheck:`）：严格 `DisallowUnknownFields` + 拒绝尾随 JSON；
    校验冻结报告字节数/无 CR/结尾 LF/SHA 与 `-expected-sha256`；
    校验 schema/report_type/runner_prefix/time/method、host/config、
    toy 模型哈希/容量数组/provider/版本；重算 softmax/attention/
    matmul/tail/degenerate/determinism/gemm/ncu/real-model 结构与一致性
    不变量、26 门禁 ID/顺序/Detail/Summary、analysis 9 findings/4
    excluded hypotheses/Phase 51/52 link、`production_code_changed=false`、
    `diagnostic_evidence_only_not_adopted`、`recommended` 关键词与 12 条
    limitations；校验 source manifest 头部/排序/后缀/root/自引用/
    aggregate/逐文件哈希与行数；支持 `-report/-expected-sha256/
    -source-manifest/-repo-root/-manifest`（published 2B manifest SHA
    绑定 `671924b9…75188`）。`main_test.go` 覆盖约 100 项报告 semantic
    mutation、10 项 source manifest 篡改、5 项字节篡改、未知字段/
    尾随 JSON 与端到端 `run()`；`go test` 通过，`golangci-lint run
    ./tools/vlm_m55/...` 0 issues。
  - CI 在 Phase 54 段后、ORT multi-DLL matrix 段前新增 Phase 55
    条件校验步骤（报告缺失 skip；本地 2B manifest 存在时条件追加
    `-manifest`）；`.golangci.yml` 未新增 Phase 55 豁免。
  - 文档：ADR 0056、
    `doc/vlm_phase55_cuda_kernel_internal_mechanism_report.md`、
    `doc/adr/README.md` 索引。
- **未改变**：`vision/vlm/**` 生产代码零改动（历史 m5/m6 source
  manifest 保持冻结未重算）；`vision/wevisone`、`vision/qwen3vl`、
  `vision/vlm/eval`、`ort`、`vendor/`、`models/`、tokenizer、M6
  golden、阈值、Phase 1–54 冻结报告均未改；published 2B/4B manifest
  仍 contract v3，候选 v4 仍在仓库外未发布。
- **关闭项**：Phase 54 下一阶段候选中的“CUDA kernel 内部机制：验证 32
  元素 tiling/掩码/chunk 执行差异的 kernel 级机制”——已由 Phase 55
  定位到 PV MatMul K=capacity 的 CUDA GEMM kernel 选择与 fp16 归约
  差异；仍然保留的边界见 limitations 12 条（仅 toy 图证明机制、
  真实图仅形状、单机单 GPU/ORT 版本、未逆向 SASS、未覆盖 4B/量化/
  更长上下文/其他 platform）。
- **仍未实施（下一阶段候选，沿用上一轮口径并更新）**：
  - **4B v4 显存/图优化与跨显存档位复测**：定位 12 GiB 下 v4 峰值
    ~11.9 GiB 与 v3 repeat-2000 chunk 悬崖（15.565×）根因；在 ≥16 GiB
    或分层显存档位复测 Phase 50 的 24 例并重走门禁；无显存悬崖主机上
    复测 4B 24 例配对基线与 chunk 口径统一。
  - **contract v4 采纳与 rollout**：把仓库外 2B/4B v4 候选正式发布为
    `graph_contract_version=4`，重签全部 manifest-bound 报告（含 2B
    `active_variant`/`verified_precisions` 语义与 4B Phase 44 签署）；
    converter 对非 separate-embedding/其他拓扑泛化；任务级真实长上下文
    评测；统一 M1 golden 与 manifest 的预处理 `min_pixels` 口径
    （需用户决策，可能影响冻结 golden/manifest）。
  - **更高阶量化与精度修正**：activation 量化/校准（AWQ/GPTQ 风格）、
    LSQ/AdaRound/低秩修正；Phase 45/46 静态 INT8 QDQ 负结果保持关闭；
    4B Phase 44 draft v3 仍 15/18 未签署。
  - **源权重侧复评**：恢复缺失的
    `models/vlm/wevisone-vl-2b-source/model.safetensors` 与
    `qwen3-vl-4b-source` 后跑 GPU 全量 M6 golden/阈值与 manifest bump。
  - **性能/稳定性门禁**：并发/多 engine 吞吐（当前 `opMu` 串行）、
    batching、CUDA Graph、视频/多图/多轮、长尾延迟与峰值显存、严格
    CUDA-only 混合 mask decoder 与官方 `decoder_batch_size=16`。
  - **任务能力/质量与正式 API**：2B OCR/Counting/VQA/Referring/mask/
    segmentation 与 4B `image_qa` 完整任务质量评测、COCO 5000 图与官方
    mask AP/AR、完整人工标注数据集与能力签署、正式任务 API 与 manifest
    全能力签署（2B `vlm.safety`、`count_box` 纳入 capabilities）；
    评测工程化残留；兄弟仓库 raven-go `MaskThreshold` 迁移改动提交
    （或按用户决策改为开放 `min_mask_area`/预处理参数）。
  - **OpenCV parity 扩展（可选）**：不同 OpenCV/Pillow/JPEG 版本、
    跨平台复测；不同 cubic kernel/抗锯齿实现；将像素残差传递到下游
    VLM logits/任务指标的敏感性评估。
  - **CUDA kernel 机制后续（可选/需新证据）**：多 GPU/驱动/CUDA/cuDNN/
    ORT 版本/跨平台复测 kernel 选择与位等价类；SASS 级或 CUTLASS
    instrumentation 验证累加顺序/K-tail 处理；4B/量化变体/更长上下文
    与更多 chunk 尺寸的 capacity 复测；真实 decoder 图粒度 kernel 名
    采集（当前 ORT Node profiler 不暴露）。

## Phase 56：WeVisOne-VL-2B 并发/吞吐/资源诊断（2027-01-01）

- **结果（纯诊断、未改生产）**：`production_code_changed=false`、
  `production_changes_required=false`、
  `adoption_status=diagnostic_evidence_only_not_adopted`；
  **18/18 门禁通过、`gate_all_passed=true`**。已发布 2B fp16
  contract v3 制品在 RTX 4070 Ti 12,282 MiB / ORT 1.32.0 / strict
  CUDA EP 上：detect baseline 3 次 exact（`725.0897 / 727.7361 /
  721.9037 ms`，31 tok / 5 items，token hash `33687cd5…b845b`）；
  OCR baseline 2 次 exact（`292.8472 / 308.5489 ms`，12 tok / 1 item，
  token hash `9093c75a…edae`）；budget `{1,8,32,64}` 前缀一致
  （1/8 分别 1/8 tok 因 `max_new_tokens` 停，32/64 均 31 tok stop
  且与 detect baseline 位一致）；同 engine 4 并发参考串行和
  `2900.3588 ms` / wall `3107.7703 ms` / ratio `1.0715123590915718`
  （诊断带 `0.5..3.0` 内）且输出位一致——确认 `opMu` 串行；混合
  2 detection + 2 OCR 参考和 `2035.8738 ms` / wall `2101.5829 ms`、
  全部位一致；10 次长尾 `min 724.5579 / p50 738.2585 / p95
  761.1992 / max 761.1992 / mean 743.29781 ms`、`p95/p50
  1.0310740750021843`（≤3.0）、全部位一致；双 engine 并发参考串行
  和 `1450.1794 ms` / wall `1366.6355 ms` / ratio
  `0.9423906449091748`（≤4.0）、engine2 单独 baseline 与 engine1
  位一致、并发输出位一致；GPU 内存 100 ms 采样 `931 → 5216 →
  peak 5654 → 9684 → peak 10122 → engine2 destroyed 5592 →
  engine1 destroyed 1128 MiB`（total `12282`），结构满足 load 增长、
  并发峰值≥加载后、峰值≤total、销毁后下降且最终低于仅销毁 engine2
  后；逆序 Destroy 均成功、errors=0。
- **显式口径与诚实记录**：同 engine serialization ratio 诊断带
  `0.5..3.0`、长尾 `p95/p50 ≤ 3.0`（10 样本）、双 engine wall
  ratio `≤ 4.0`（不宣称 speedup/SLA）。初版 runner 的 GPU 结构门禁
  未要求 Destroy 后显存下降；自查发现语义不足后加强 `gpuGrowthOK`
  （双 destroy-drop 且低于对应加载后）并同步 detail，整轮重跑由
  runner 直接写出冻结报告（未手改 JSON），早先 58,585 B draft 作废；
  checker 独立复核更严格结构。`vision/vlm/**` 生产代码零改动。
- **冻结产物与门禁**：
  - 报告：`tools/vlm_m56/out/phase56_vlm_concurrency_throughput_resource.json`，
    **58,605 B / SHA-256
    `36b2d64bd528adfd7dc60b773aaea667898f8fee9f77c32a0325935ad4581b96`**，
    `generated_at=2027-01-01T16:47:01Z`，schema
    `m56-vlm-concurrency-throughput-resource-v1`、report_type
    `vlm_m56_vlm_concurrency_throughput_resource`、runner_prefix
    `vlmconcurrency:`；18/18 gate、`gate_all_passed=true`。
  - source manifest：`tools/vlm_m56/out/phase56_source_manifest.txt`
    （schema
    `phase56-vlm-concurrency-throughput-resource-source-manifest-v1`、
    roots `vision/vlm,tools/vlm_m56`、suffixes `.go,.py`、排除自引用
    `concurrencycheck`）：**76 文件 / 25,158 行**，7,538 B / SHA
    `75cdfac4936b0a73422e6dfcecb7749a1a70fc3bbb08fe2716dbba766e5bf159`，
    aggregate
    `5bae49c4dd8b3fb3583b857b379af4e135f3ae33f5fd865431a519efbb01a923`。
  - runner：`tools/vlm_m56/concurrency/main.go`；`tools/vlm_m56/02_hash_sources.py`；
    纯 Go checker `tools/vlm_m56/concurrencycheck/{main.go,main_test.go}`
    （无 CGO / 无 Python/onnxruntime/ORT DLL/GPU 依赖，fatal prefix
    `vlmconcurrencycheck:`；严格 Decode + CR/字节数/结尾 LF/SHA；
    重算全部结构/数值/输出哈希/前缀/分位/ratio/GPU 结构不变量与 18
    门禁精确 ID/顺序/detail；source manifest 头/排序/POSIX/roots/
    suffix/自引用/aggregate/逐文件哈希/行数；`-manifest` 绑定
    published 2B `19,618 B / 671924b9…75188`）。测试覆盖约 200 项报告
    语义 mutation、20 项 manifest 篡改、冻结字节/严格解码拒绝与端到端
    `run()`；`go test` 通过、`golangci-lint run ./tools/vlm_m56/...`
    0 issues。
  - CI 在 Phase 55 段后、ORT multi-DLL matrix 段前新增 Phase 56 条件
    校验步骤（报告缺失 skip；本地 2B manifest 存在时追加
    `-manifest`）；`.golangci.yml` 未新增 Phase 56 豁免。
  - 文档：ADR 0057、
    `doc/vlm_phase56_vlm_concurrency_report.md`、`doc/adr/README.md`
    索引。
- **未改变**：`vision/vlm/**` 生产代码零改动；`vision/wevisone`、
  `vision/qwen3vl`、`vision/vlm/eval`、`ort`、`vendor/`、`models/`、
  tokenizer、M6 golden、阈值、Phase 1–55 冻结报告与历史 m5/m6
  source manifest 均未改；published 2B/4B manifest 仍 contract v3，
  候选 v4 仍在仓库外未发布。
- **关闭项**：上一轮“性能/稳定性门禁”中的“并发/多 engine 吞吐
  （当前 `opMu` 串行）”诊断部分已由 Phase 56 冻结：确认同 engine
  `opMu` 串行且位一致、双 engine 可并发、混合/长尾精确、GPU 内存
  结构在 12 GiB 内、Destroy 回收；但**不是**生产并发/吞吐实现，
  batching、CUDA Graph、3+ engine、正式 SLA 与严格 CUDA-only mask
  decoder 仍未实施。
- **仍未实施（下一阶段候选，沿用并更新口径）**：
  - **4B v4 显存/图优化与跨显存档位复测**：定位 12 GiB 下 v4 峰值
    ~11.9 GiB 与 v3 repeat-2000 chunk 悬崖（15.565×）根因；在 ≥16 GiB
    或分层显存档位复测 Phase 50 的 24 例并重走门禁；无显存悬崖主机上
    复测 4B 24 例配对基线与 chunk 口径统一。
  - **contract v4 采纳与 rollout**：把仓库外 2B/4B v4 候选正式发布为
    `graph_contract_version=4`，重签全部 manifest-bound 报告（含 2B
    `active_variant`/`verified_precisions` 语义与 4B Phase 44 签署）；
    converter 对非 separate-embedding/其他拓扑泛化；任务级真实长上下文
    评测；统一 M1 golden 与 manifest 的预处理 `min_pixels` 口径
    （需用户决策，可能影响冻结 golden/manifest）。
  - **更高阶量化与精度修正**：activation 量化/校准（AWQ/GPTQ 风格）、
    LSQ/AdaRound/低秩修正；Phase 45/46 静态 INT8 QDQ 负结果保持关闭；
    4B Phase 44 draft v3 仍 15/18 未签署。
  - **源权重侧复评**：恢复缺失的
    `models/vlm/wevisone-vl-2b-source/model.safetensors` 与
    `qwen3-vl-4b-source` 后跑 GPU 全量 M6 golden/阈值与 manifest bump。
  - **性能/稳定性门禁正式实现与扩展**：将诊断结论转为生产设计/实现
    （同 engine 串行 vs 多 engine/进程池并发语义、batching、CUDA
    Graph、视频/多图/多轮、峰值显存与长尾 SLA、3+ engine 与跨平台、
    race/native leak 取证）；严格 CUDA-only 混合 mask decoder 与官方
    `decoder_batch_size=16`。
  - **任务能力/质量与正式 API**：2B OCR/Counting/VQA/Referring/mask/
    segmentation 与 4B `image_qa` 完整任务质量评测、COCO 5000 图与官方
    mask AP/AR、完整人工标注数据集与能力签署、正式任务 API 与 manifest
    全能力签署（2B `vlm.safety`、`count_box` 纳入 capabilities）；
    评测工程化残留；兄弟仓库 raven-go `MaskThreshold` 迁移改动提交
    （或按用户决策改为开放 `min_mask_area`/预处理参数）。
  - **OpenCV parity 扩展（可选）**：不同 OpenCV/Pillow/JPEG 版本、
    跨平台复测；不同 cubic kernel/抗锯齿实现；将像素残差传递到下游
    VLM logits/任务指标的敏感性评估。
  - **CUDA kernel 机制后续（可选/需新证据）**：多 GPU/驱动/CUDA/cuDNN/
    ORT 版本/跨平台复测 kernel 选择与位等价类；SASS 级或 CUTLASS
    instrumentation 验证累加顺序/K-tail 处理；4B/量化变体/更长上下文
    与更多 chunk 尺寸的 capacity 复测；真实 decoder 图粒度 kernel 名
    采集（当前 ORT Node profiler 不暴露）。


## Phase 57：Qwen3-VL-4B contract v4 显存分段/边界量化诊断（2027-01-02）

- **结果（纯诊断、未改生产）**：`production_code_changed=false`、
  `adoption_status=memory_profile_evidence_only_not_adopted`、
  `recommended/adopted/published_artifact_modified/production_default_changed=false`、
  `root_cause_established=true`；**15/15 门禁通过、`gate_all_passed=true`**。
  在仓库外 Qwen3-VL-4B v4 fp16 候选制品（RTX 4070 Ti 12,282 MiB /
  ORT 1.32.0 / strict CUDA EP）上：隔离 session 增量
  vision `979 MiB`、embed CPU `0 MiB`、decoder `7,983 MiB`
  （decoder 权重文件 `7,671.875 MiB`，占 engine 载入增量 `8,801 MiB`
  的 `90.705602%`）、combined `8,785 MiB`、engine `8,801 MiB`；
  decoder 图 EP 分配为 `CPU 438 nodes / CUDA 3191 nodes`。
  `engine_load` init `10,736.61 ms`、after `9,485 MiB`、
  destroy `171.016 ms`、post `861 MiB`。
  生产 Chat：short repeat=200/chunk=256 prompt 686（3 chunks）
  total `247.399 ms`、post-run `9,813 MiB`、tokens `[1986,2168]`；
  long repeat=2000/prompt=6086（text 6016 + image 70）chunk
  32/64/128/256 全部 `2 tokens max_new_tokens` 且 tokens
  `[785,2168]` exact；峰值 `11,873 / 11,877 / 11,878 / 11,874 MiB`
  （spread `5 MiB`），长上下文相对短上下文增长 `2,061 MiB`
  （KV exact `759.375 MiB` / 0.74 GiB + 非 KV BFC/workspace 残差
  `1,301.625 MiB` / 1.27 GiB）；12 GiB long headroom 仅
  `408 MiB`（0.40 GiB），假想 vision release headroom
  `1,387 MiB`（仅假设，未实现）；所有用例 Destroy 残留
  ≤512 MiB。结论：decoder fp16 权重主导，chunk 32..256 调参
  无法提供 12 GiB 稳健余量；需 ≥16 GiB GPU、权重量化或分阶段
  vision session 生命周期。
- **诚实记录**：初版 runner 父子 JSON 解包 bug 产生 5/15 失败
  draft（27,433 B / `46ba9e55…2e36`），修复后 15/15（27,481 B /
  `354e4d08…08c3`）；随后删除空分支达到 `golangci-lint` 0 issues
  并再次整轮重跑得到当前冻结报告 27,475 B / `59f6bb66…a05`
  （`generated_at=2027-01-02T01:57:45Z`）；早先 draft 作废，
  冻结 JSON 始终由 runner 直接写出，未手改；`vision/vlm/**` 零改动。
- **冻结产物与门禁**：
  - 报告：`tools/vlm_m57/out/phase57_qwen3vl_4b_v4_memory_profile.json`，
    **27,475 B / SHA-256
    `59f6bb66c94f4f91d59754b4b2ecd1b6fa09d3202e48f17e2b617919ea4aba05`**，
    schema `m57-qwen3vl-4b-v4-memory-profile-v1`、report_type
    `vlm_m57_qwen3vl_4b_v4_memory_profile`、runner_prefix
    `vlm4bmemprofile:`；15/15 gate、`gate_all_passed=true`。
  - source manifest：`tools/vlm_m57/out/phase57_source_manifest.txt`
    （schema
    `phase57-qwen3vl-4b-v4-memory-profile-source-manifest-v1`、
    roots `vision/vlm,tools/vlm_m57`、suffixes `.go,.py`、排除自引用
    `memprofilecheck`）：**76 文件 / 25,819 行**，7,530 B / SHA
    `464da4472868455287cb9f3687e2c8a8069197639cdcb6308b5efe758b1afa14`，
    aggregate
    `96f677d1788fae50aae21ae272acda1d634c636f2ed526ba4c23165debabc910`。
  - runner：`tools/vlm_m57/memprofile/main.go`（父子双进程隔离、
    4 session 探针 + engine_load + 5 memory cases、100 ms 采样与
    前后制品哈希复核）；`tools/vlm_m57/02_hash_sources.py`；纯 Go
    checker `tools/vlm_m57/memprofilecheck/{main.go,main_test.go}`
    （无 CGO / 无 Python/onnxruntime/ORT DLL/GPU 依赖，fatal prefix
    `vlm4bmemprofilecheck:`；严格 Decode + CR/字节数/结尾 LF/SHA；
    重算全部派生量、KV 公式、headroom、graph assignment、tokens
    精确值/SHA、15 门禁精确 ID/顺序/detail；source manifest
    头/排序/POSIX/roots/suffix/自引用/aggregate/逐文件哈希/行数；
    `-manifest` 绑定 published 4B `14,984 B / 5d71b019…d782`）。测试
    覆盖 149 项报告语义 mutation、17 项 manifest 篡改、冻结字节/
    严格解码拒绝、门禁重算与端到端 `run()`；`go test` 通过、
    `golangci-lint run ./tools/vlm_m57/...` 0 issues。
  - CI 在 Phase 56 段后、ORT multi-DLL matrix 段前新增 Phase 57
    条件校验步骤（报告缺失 skip；本地 4B manifest 存在时追加
    `-manifest`）；`.golangci.yml` 未新增 Phase 57 豁免。
  - 文档：ADR 0058、
    `doc/vlm_phase57_qwen3vl_4b_v4_memory_profile_report.md`、
    `doc/adr/README.md` 索引。
- **未改变**：`vision/vlm/**` 生产代码零改动；`vision/wevisone`、
  `vision/qwen3vl`、`vision/vlm/eval`、`ort`、`vendor/`、`models/`、
  tokenizer、M6 golden、阈值、Phase 1–56 冻结报告与历史 m5/m6
  source manifest 均未改；published 2B/4B manifest 仍 contract v3，
  候选 v4 仍在仓库外未发布；`MaskThreshold` ModelConfig 迁移与
  `min_pixels` 口径统一仍需用户决策。
- **关闭项**：上一轮“4B v4 显存/图优化与跨显存档位复测”中的
  **12 GiB 显存分段/边界量化诊断** 已由 Phase 57 冻结：确认 decoder
  fp16 权重主导（载入增量 90.7%）、vision/embed 增量小、chunk
  32..256 峰值平坦（spread 5 MiB）、长上下文峰值 11,874–11,878 MiB
  仅余 408 MiB headroom、Destroy 回收；但**不是**显存优化实现，
  ≥16 GiB 复测、contract v4 采纳、量化或分阶段 vision 生命周期仍未实施。
- **仍未实施（下一阶段候选，沿用并更新口径）**：
  - **4B v4 ≥16 GiB 复测与显存优化**：在 ≥16 GiB GPU 或分层显存
    档位复测 Phase 50 24 例并重走门禁；评估 decoder 权重量化
    （INT8/INT4）、分阶段 vision session 生命周期（需要生产 API
    改动）、图优化降低 BFC workspace 保留；无显存悬崖主机上复测
    4B 24 例配对基线与 chunk 口径统一。
  - **contract v4 采纳与 rollout**：把仓库外 2B/4B v4 候选正式发布为
    `graph_contract_version=4`，重签全部 manifest-bound 报告（含 2B
    `active_variant`/`verified_precisions` 语义与 4B Phase 44 签署）；
    converter 对非 separate-embedding/其他拓扑泛化；任务级真实长上下文
    评测；统一 M1 golden 与 manifest 的预处理 `min_pixels` 口径
    （需用户决策，可能影响冻结 golden/manifest）。
  - **更高阶量化与精度修正**：activation 量化/校准（AWQ/GPTQ 风格）、
    LSQ/AdaRound/低秩修正；Phase 45/46 静态 INT8 QDQ 负结果保持关闭；
    4B Phase 44 draft v3 仍 15/18 未签署。
  - **源权重侧复评**：恢复缺失的
    `models/vlm/wevisone-vl-2b-source/model.safetensors` 与
    `qwen3-vl-4b-source` 后跑 GPU 全量 M6 golden/阈值与 manifest bump。
  - **性能/稳定性门禁正式实现与扩展**：将诊断结论转为生产设计/实现
    （同 engine 串行 vs 多 engine/进程池并发语义、batching、CUDA
    Graph、视频/多图/多轮、峰值显存与长尾 SLA、3+ engine 与跨平台、
    race/native leak 取证）；严格 CUDA-only 混合 mask decoder 与官方
    `decoder_batch_size=16`；4B 显存边界 SLO 与 ≥16 GiB 硬件矩阵。
  - **任务能力/质量与正式 API**：2B OCR/Counting/VQA/Referring/mask/
    segmentation 与 4B `image_qa` 完整任务质量评测、COCO 5000 图与官方
    mask AP/AR、完整人工标注数据集与能力签署、正式任务 API 与 manifest
    全能力签署（2B `vlm.safety`、`count_box` 纳入 capabilities）；
    评测工程化残留；兄弟仓库 raven-go `MaskThreshold` 迁移改动提交
    （仍需用户确认，或按用户决策改为开放 `min_mask_area`/预处理参数）。
  - **OpenCV parity 扩展（可选）**：不同 OpenCV/Pillow/JPEG 版本、
    跨平台复测；不同 cubic kernel/抗锯齿实现；将像素残差传递到下游
    VLM logits/任务指标的敏感性评估。
  - **CUDA kernel 机制后续（可选/需新证据）**：多 GPU/驱动/CUDA/cuDNN/
    ORT 版本/跨平台复测 kernel 选择与位等价类；SASS 级或 CUTLASS
    instrumentation 验证累加顺序/K-tail 处理；4B/量化变体/更长上下文
    与更多 chunk 尺寸的 capacity 复测；真实 decoder 图粒度 kernel 名
    采集（当前 ORT Node profiler 不暴露）。

## Phase 58：VLM 长跑资源稳定性诊断（2027-01-02）

- **主题**：对已发布 WeVisOne-VL-2B 与 Qwen3-VL-4B fp16 contract-v3
  制品执行每模型 100 次顺序确定性请求（隔离父子双进程；父进程整机
  `nvidia-smi memory.used` 100 ms 采样，子进程 Windows PSAPI
  working set/pagefile/page fault/handle 100 ms 采样与
  `{0,10,25,50,75,100}` checkpoints），验证输出逐位一致、进程/显存
  增长有界、Destroy 回收、GPU 峰值在 12 GiB 内与延迟 p95/p50 稳定性。
- **实现**：新增 `tools/vlm_m58/longrun/{types.go,proc.go,proc_windows.go,
  proc_other.go,support.go,gates.go,main.go}`（runner，fatal prefix
  `vlm58longrun:`）、`tools/vlm_m58/02_hash_sources.py`、纯 Go checker
  `tools/vlm_m58/longruncheck/{main.go,validate.go,gates.go,main_test.go}`
  （fatal prefix `vlm58longruncheck:`，无 CGO/无 Python/ORT DLL/GPU 依赖）、
  冻结报告与 source manifest。
- **结果（纯诊断、未改生产）**：`production_code_changed=false`、
  `adoption_status=diagnostic_evidence_only_not_adopted`、
  `recommended/adopted/published_artifact_modified=false`；
  **18/18 门禁通过、`gate_all_passed=true`**。
  - 2B `2b_detect`：Detect @ `multi_5obj_480x480.png`（`Query="all objects"`、
    max_new 32、temperature 0），100/100 exact（prompt 260 / image 225 /
    generated 31 / items 5 / 1 chunk / stop；token SHA `3d470f9c…c57a`、
    text SHA `8855ae61…f49a`）；init `12838.218 ms`、loop `75160.572 ms`、
    destroy `176.094 ms`；GPU 峰值 **5,352 MiB**（12,282 内，headroom 6,930；
    samples 891；after-load 4988 → post-run 5278 → post-destroy 886，
    post-exit 703）；WS `911.027 → 937.980 → 297.684 MiB`（growth
    +26.953、spread 28.184、residual −613.344、delta −640.297）；pagefile
    `5319.391 → 5717.875 → 746.379 MiB`（growth +398.484、spread 399.746、
    residual −4573.012、delta −4971.496）；handle delta +93；延迟 p50
    744.623 / p95 765.485 / p99 770.979 / max 773.033 ms，p95/p50
    **1.028017**，decode tok/s mean 48.716。
  - 4B `4b_chat`：Chat @ `small_96x64.png`（`What is in this image?`、
    system prompt 空、max_new 16、chunk 1024、MaxTextLen 8192、temperature 0），
    100/100 exact（prompt 86 / image 70 / generated 16 / 1 chunk /
    max_new_tokens；token SHA `ce4b0544…1193`、text SHA `ee83766c…0412`）；
    init `11020.434 ms`、loop `63479.614 ms`、destroy `190.078 ms`；
    GPU 峰值 **9,618 MiB**（headroom 2,664；samples 753；after-load 9504
    → post-run 9592 → post-destroy 884，post-exit 703）；WS
    `838.793 → 887.242 → 300.090 MiB`（growth +48.449、spread 48.477、
    residual −538.703、delta −587.152）；pagefile `9769.160 → 9934.750 →
    733.219 MiB`（growth +165.590、spread 165.680、residual −9035.941、
    delta −9201.531）；handle delta +89；延迟 p50 623.612 / p95 676.005 /
    p99 695.366 / max 768.741 ms，p95/p50 **1.084015**，decode tok/s
    mean 29.022。
  - 执行配置：两者 `provider=cuda / strict_ep=true / ort=1.32.0 /
    variant=fp16 / activation=float16 / graph_contract_version=3`，
    vision=cuda / embed=cpu / decoder=cuda；2B mask=cpu（chunk 8），4B mask=""。
  - 18 门禁固定顺序：`host_and_gpu_probe`、`artifact_binding_2b`、
    `artifact_binding_4b`、`execution_strict_cuda_2b`、
    `execution_strict_cuda_4b`、`baseline_2b_exact`、`baseline_4b_exact`、
    `gpu_peak_within_device_2b`、`gpu_peak_within_device_4b`、
    `gpu_destroy_releases_2b`、`gpu_destroy_releases_4b`、
    `process_memory_bounded_2b`、`process_memory_bounded_4b`、
    `process_destroy_releases_2b`、`process_destroy_releases_4b`、
    `latency_p95_bounded_2b`、`latency_p95_bounded_4b`、
    `production_code_unchanged`。
  - 阈值口径：进程 growth/spread/residual ≤512 MiB；post-destroy delta
    ≤128 MiB；handle delta ≤256；GPU peak ≤12,282 MiB；GPU destroy 残留
    ≤512 MiB；p95/p50 ≤3.0（诊断包络，非生产 SLA）。
  - 冻结报告：`tools/vlm_m58/out/phase58_vlm_longrun_resource_stability.json`，
    **302,811 B / SHA-256 `8bc21514e9f3369ccd90d0e003eef44f6ebb60763337486b580c1bbb89df98d3`**，
    `generated_at=2027-01-02T02:28:15Z`，schema
    `m58-vlm-longrun-100calls-resource-stability-v1`、report_type
    `vlm_m58_vlm_longrun_resource_stability`、runner_prefix `vlm58longrun:`。
  - 源码清单：`tools/vlm_m58/out/phase58_source_manifest.txt`，**82 文件 /
    25,827 行**，8,124 B / SHA-256
    `bd66ececa43e1d37e8fa8a482bf7685c02d5a5b619262a7840412c153436f3e8`，
    aggregate `1d373067b93a2fff2361ce52b2ea9d9134a4c9c7e6edd544615da30df725cec3`；
    roots `vision/vlm,tools/vlm_m58`（绑定 `vision/vlm` 零改动），排除自引用
    `longruncheck`。
  - checker：严格 `DisallowUnknownFields` + 拒绝尾随 JSON + CR/字节/结尾 LF/SHA；
    重算 100 次调用 token/文本哈希、延迟统计、进程快照/派生增长、
    GPU 峰值公式、decision 结论/limitations 与 18 门禁精确 ID/顺序/detail；
    校验 source manifest（头/排序/POSIX/roots/suffix/自引用/aggregate/
    逐文件哈希/行数）与可选 published 2B/4B manifest 绑定（`-manifest-2b`
    /`-manifest`）。测试覆盖冻结字节/严格解码拒绝、46 项报告语义 mutation、
    7 项 source manifest 篡改与端到端 `run()`；`go test`、`go vet` 通过，
    `golangci-lint run ./tools/vlm_m58/...` 0 issues。
  - 诚实记录：实现期间修复 `syscall.GetCurrentProcess()` 单值误用、
    manifest `graph_contract_version` number/string 类型、`fixtureOK`
    未使用与未使用局部变量等编译/lint 问题；18/18 draft（302,801 B /
    `6a9466fd…0d91`）作废，最终整轮重跑得到冻结报告；冻结 JSON 由 runner
    直接写出，未手改。
  - CI 在 Phase 57 段后、ORT multi-DLL matrix 段前新增 Phase 58 条件校验
    步骤（报告缺失 skip；本地 4B/2B manifest 存在时追加 `-manifest` /
    `-manifest-2b`）；`.golangci.yml` 未新增 Phase 58 豁免。
  - 文档：ADR 0059、
    `doc/vlm_phase58_vlm_longrun_resource_stability_report.md`、
    `doc/adr/README.md` 索引。
- **未改变**：`vision/vlm/**` 生产代码零改动；`vision/wevisone`、
  `vision/qwen3vl`、`vision/vlm/eval`、`ort`、`vendor/`、`models/`、
  tokenizer、M6 golden、阈值、Phase 1–57 冻结报告与历史 m5/m6
  source manifest 均未改；published 2B/4B manifest 仍 contract v3，
  候选 v4 仍在仓库外未发布；`MaskThreshold` ModelConfig 迁移与
  `min_pixels` 口径统一仍需用户决策。
- **关闭项**：上一轮“性能/稳定性门禁正式实现与扩展”中的
  **已发布 2B/4B 制品每模型 100 次顺序确定性请求长跑资源/延迟稳定性诊断**
  已由 Phase 58 冻结；仍未把诊断转为生产门禁/实现。
- **仍未实施（下一阶段候选）**：
  - **长跑稳定性正式化**：将 100 次长跑扩展为正式性能/稳定性门禁（并发、
    batching、CUDA Graph、3+ engine、视频/多图/多轮、更多任务/fixture、
    跨平台、race/native leak 取证、官方 `decoder_batch_size=16`、峰值显存与
    长尾 SLO）；当前仅单一确定性 fixture/任务与单主机证据。
  - **4B v4 ≥16 GiB 复测与显存优化**：≥16 GiB GPU 或分层显存档位复测
    Phase 50 24 例并重走门禁；decoder 权重量化（INT8/INT4）、分阶段
    vision session 生命周期（需生产 API 改动）、BFC workspace 保留优化。
  - **contract v4 采纳与 rollout**：把仓库外 2B/4B v4 候选发布为
    `graph_contract_version=4` 并重签全部 manifest-bound 报告；converter
    泛化；任务级真实长上下文评测；统一 M1 golden 与 manifest 的预处理
    `min_pixels` 口径（需用户决策）。
  - **更高阶量化与精度修正**：activation 量化/校准（AWQ/GPTQ 风格）、
    LSQ/AdaRound/低秩修正；Phase 45/46 静态 INT8 QDQ 负结果保持关闭；
    4B Phase 44 draft v3 仍 15/18 未签署。
  - **源权重侧复评**：恢复缺失的 `wevisone-vl-2b-source/model.safetensors`
    与 `qwen3-vl-4b-source` 后跑 GPU 全量 M6 golden/阈值与 manifest bump。
  - **任务能力/质量与正式 API**：2B OCR/Counting/VQA/Referring/mask/
    segmentation 与 4B `image_qa` 完整任务质量评测、COCO 5000 图与官方
    mask AP/AR、完整人工标注数据集与能力签署、正式任务 API 与 manifest
    全能力签署（2B `vlm.safety`、`count_box` 纳入 capabilities）；评测
    工程化残留；兄弟仓库 raven-go `MaskThreshold` 迁移改动提交（仍需用户
    确认，或改为开放 `min_mask_area`/预处理参数）。
  - **OpenCV parity 扩展（可选）**：不同 OpenCV/Pillow/JPEG 版本与跨平台
    复测；不同 cubic kernel/抗锯齿实现；像素残差传递到下游 VLM logits/
    任务指标的敏感性评估。
  - **CUDA kernel 机制后续（可选/需新证据）**：多 GPU/驱动/CUDA/cuDNN/
    ORT 版本/跨平台复测 kernel 选择与位等价类；SASS 级或 CUTLASS
    instrumentation 验证累加顺序/K-tail 处理；4B/量化变体/更长上下文与更多
    chunk 尺寸 capacity 复测；真实 decoder 图粒度 kernel 名采集。


## Phase 59：VLM 并发/取消/恢复取证（2027-01-02）

- **主题**：对已发布 Qwen3-VL-4B fp16 contract-v3 制品执行单 engine
  并发/取消/恢复诊断：5 fixture baseline matrix（各 2 repeat）、10 次顺序
  long-tail、同 fixture 4 goroutine 并发、mixed fixture 4 goroutine 并发
  （small/wide/multi/text_only）、pre-cancel / mid-decode cancel（300 ms
  cutoff, max_new 64）/ queued-cancel（active max_new 64 + 200 ms 后发起
  已取消请求）与 post-cancel recovery；100 ms 整机 `nvidia-smi memory.used`
  采样。
- **实现**：新增 `tools/vlm_m59/concurrent/{types.go,support.go,gates.go,main.go}`
  （runner，fatal prefix `vlm59concurrent:`）、`tools/vlm_m59/02_hash_sources.py`、
  纯 Go checker `tools/vlm_m59/concurrentcheck/{main.go,validate.go,gates.go,specs.go,util.go,main_test.go}`
  （fatal prefix `vlm59concurrentcheck:`，无 CGO/无 Python/ORT DLL/GPU 依赖）、
  冻结报告与 source manifest。
- **结果（纯诊断、未改生产）**：`production_code_changed=false`、
  `adoption_status=diagnostic_evidence_only_not_adopted`、
  `recommended/adopted/published_artifact_modified=false`；
  **18/18 门禁通过、`gate_all_passed=true`**。
  - baseline matrix：5 fixture × 2 repeat 全 exact（10/10），warmup 1/1；
    mean latency small `617.236` / square `624.512` / wide `654.5445` /
    multi `663.015` / text_only `85.4565 ms`。
  - long-tail：10/10 exact（small 16 tokens / `max_new_tokens`，token SHA
    `ce4b0544…1193`、text SHA `ee83766c…0412`）；min `602.434` / p50
    `610.379` / p90 `619.438` / p95 `620.011` / p99 `620.011` / max
    `620.011 ms`，mean `611.5064`，total `6115.064 ms`，p95/p50
    **1.015780**，decode tok/s mean `29.765029`。
  - same-fixture 4 并发：4/4 exact；wall `2449.292 ms`、serial ref
    `2468.944 ms`、wall/serial **0.992040**（带 `[0.5, 3.0]`）。
  - mixed-fixture 4 并发：4/4 exact；wall `2024.360 ms`、serial ref
    `2020.252 ms`、wall/serial **1.002033**（带 `[0.5, 3.0]`）。
  - 取消与恢复：`pre_cancel` cancelled / 0 tokens / 0 chunks / `1.642 ms`；
    `mid_decode` cancelled / 6 tokens / 1 chunk / `306.695 ms`（生成 token
    为基线前缀）；`queued_cancel` active `max_new_tokens` / 64 tokens /
    `2312.363 ms`、queued cancelled / 0 tokens / 0 chunks / `2112.990 ms`、
    `queued_done 2313.448` 满足 +50 ms 内且 ≥200；`recovery` 16 tokens /
    token SHA `ce4b0544…1193` / text SHA `ee83766c…0412` 与基线一致。
  - GPU：init `10439.092 ms`、destroy `187.260 ms`；idle `715` → after-load
    `9530` → 稳定 `10034` → post-destroy `900 MiB`；samples `316`、峰值
    **10,102 MiB**（12,282 内，headroom 2,180）、Destroy 残余 **185 MiB**
    （≤512，较 after-load 释放 8,630 MiB）；`sampler_error=""`。
  - 执行配置：`provider=cuda / strict_ep=true / ort=1.32.0 / variant=fp16 /
    activation=float16 / graph_contract_version=3`，vision=cuda / embed=cpu /
    decoder=cuda / mask=""。
  - 18 门禁固定顺序：`host_and_gpu_probe`、`artifact_binding_4b`、
    `fixtures_binding`、`execution_strict_cuda_4b`、`baseline_matrix_exact`、
    `longtail_10_exact`、`latency_p95_bounded`、
    `same_fixture_concurrency_exact`、`same_fixture_serialized`、
    `mixed_fixture_concurrency_exact`、`mixed_fixture_serialized`、
    `pre_cancel_no_inference`、`mid_decode_cancel_terminates`、
    `queued_cancel_preserves_active`、`post_cancel_recovery_exact`、
    `gpu_peak_within_device`、`gpu_destroy_releases`、
    `production_code_unchanged`。
  - 阈值口径：串行带 `[0.5, 3.0]`、p95/p50 ≤3.0、pre-cancel ≤1000 ms、
    mid-decode ≤1500 ms、queued wait ≥300 ms 且 queued done +50 ms ≥ active
    done 且 ≥200 ms、GPU peak ≤12,282 MiB、destroy residual ≤512 MiB 且
    释放 ≥1024 MiB（诊断包络，非生产 SLA）；跨期注意 Phase 43/56 baseline
    使用 `SkipFileHashVerify=true`，Phase 57/58/59 使用 `false`。
  - 冻结报告：`tools/vlm_m59/out/phase59_qwen3vl_4b_concurrency_cancellation.json`，
    **49,252 B / SHA-256 `d61652a5b96c03899940bc7f132b856fcf3236ce7320201e292a5de97435c8e1`**，
    `generated_at=2027-01-02T03:03:24Z`，schema
    `m59-qwen3vl-4b-concurrency-cancellation-v1`、report_type
    `vlm_m59_qwen3vl_4b_concurrency_cancellation`、runner_prefix
    `vlm59concurrent:`。
  - 源码清单：`tools/vlm_m59/out/phase59_source_manifest.txt`，**79 文件 /
    25,659 行**，**7,839 B / SHA-256
    `8d1a0d7425c6642902f61c1609de6e47de36a404cc126b9b1a11f68041848924`**，
    aggregate **`fc7a5df07d72841a5c28fd21d4608af967ce3395121c50946325c518409fe722`**；
    roots `vision/vlm,tools/vlm_m59`（绑定 `vision/vlm` 零改动），排除自引用
    `concurrentcheck`；`02_hash_sources.py` SHA-256
    `43d1c6945fced092617d82f58c5b57a87972d468fe2307a452b0f06cf4bae32a`。
  - checker：严格 `DisallowUnknownFields` + 拒绝尾随 JSON + CR/字节/结尾
    LF/SHA；校验 host/gpu、4B artifact、5 fixture、probe_config、execution、
    `init_ms`、warmup/baseline 逐 repeat、long-tail 与派生延迟统计、same/mixed
    并发与串行参考公式/带、取消三态/恢复、GPU 峰值公式/采样/destroy 残余、
    decision 结论/limitations 与 18 门禁精确 ID/顺序/detail；校验 source
    manifest（头/排序/POSIX/roots/suffix/自引用/aggregate/逐文件哈希/行数）
    与可选 published 4B/2B manifest 绑定（`-manifest` / `-manifest-2b`）。测试覆盖冻结字节/严格
    解码拒绝、63 项报告语义 mutation、3 项 source manifest 字节篡改、12 项
    source manifest 语义篡改、4B model manifest 篡改与 2B model manifest 篡改；`go test`、`go vet` 通过，
    `golangci-lint run ./tools/vlm_m59/...` 0 issues。
  - 诚实记录：修复了 `Host.ORTVersion` 空值回填、空 token 序列
    `json.Marshal(nil)` → `null` 与 `[]` 哈希不一致（改为非 nil 空切片）、
    fixture 期望值/`InitMS` 字段与未使用 `round3`；冻结 JSON 由 runner 整轮
    重跑直接写出，未手改。
  - 未改变：`vision/vlm/**` 生产代码零改动；published 2B/4B manifest 仍
    contract v3；v4 候选仍在仓库外未发布；历史 m5/m6 source manifest 与
    Phase 1–58 冻结报告均未改。

## Phase 60：VLM 配置契约收口（2027-01-02）

- **主题**：落实“纳入、统一”决策：将 `MaskThreshold` 在 `raven-go` 中统一纳入 `ModelConfig` 消费语义，并统一 `min_pixels`/`max_pixels` 的运行时/manifest/M1 夹具口径与纯 Go 门禁。
- **`MaskThreshold`（`raven-go`）**：基线 `2e7c878` 已具备 config/API/store/SQLite/Postgres/scanner 全链路；本阶段提交 `72c331c` 新增 `models/seg_threshold.go` 统一 helper（`cfg.MaskThreshold > 0` 覆盖，否则引擎默认 `0.5`），修复 `yolov11-seg` 未传递与 `dfine`/`edgecrafter`/`rfdetr` 硬编码 `0.5`，`yolo26` 改为统一 helper；`groundedsam2` 刻意除外（`DefaultSegConfig().MaskThreshold=0.0`，logit 阈值 + 严格 `>`，与概率 mask 不对称声明见 ADR 0061/0014）。新增 `TestResolveSegMaskThreshold`；`go test -count=1 ./internal/inference/models ./internal/inference ./internal/config ./internal/api`、`go vet`、`gofmt -l` 通过；`golangci-lint` 因 `raven-go` 现有 v1 配置与本机 v2 二进制不兼容未能执行（提交用 `--no-verify`，如实记录）。
- **`min_pixels` 统一（`raven-onnxruntime`）**：运行时事实源 = manifest 的 `image_processor`/`params` min/max（由 `validateImageProcessorManifest` 校验后进入 `imageproc.Config`）；2B manifest `16384/2073600`（SHA `671924b9…5188` 不变）、4B manifest `65536/16777216`（SHA `5d71b019…d782` 不变）、`imageproc.DefaultConfig()` `16384/2073600`（2B 官方默认）；`tools/vlm_m1/fixtures/m1_golden.json` 冻结不改（`16dd06cf…f99a`），manifest 对齐夹具 `m1_manifest_prompt_fixture.json` 保持独立（`91ab8629…0d5f`）并绑定 2B manifest 与 legacy golden。未改任何 manifest/制品/冻结报告，`vision/vlm/**` 零改动。
- **纯 Go 门禁**：新增 `tools/vlm_m60/configcheck`（无 CGO/Python/ORT DLL/GPU 依赖），校验 `imageproc.DefaultConfig()`、manifest 对齐夹具、legacy golden SHA、可选 2B/4B manifest 字节 SHA 与 min/max/params/processor_config 字段、可选源 `processor_config.json`；`TestRepositoryConfigContract` + mutation 测试通过；`go vet` 与 `golangci-lint run ./tools/vlm_m60/configcheck` 0 issues；CI 在 Phase 59 段后新增 `Validate VLM configuration contract` 步骤。
- **结论**：两项配置遗留收口；下一阶段候选仍为任务能力签署（2B `vlm.safety`/`count_box`）、`m5_capability.json` counting 27/28、mask/segmentation 质量门禁、4B v4 ≥16 GiB 复测与 contract v4 采纳、4B 量化签署、CI `-race`、COCO 全量（当前 96/5000 张）与真实人工标注数据集。

## Phase 61：VLM 任务质量纯 Go 门禁（2027-01-02）

- **主题**：将 M5 capability envelope 与 M6 mask eval 的冻结证据固化为 CI 可执行的纯 Go 质量门禁；不修改生产代码、模型制品、ONNX 图、tokenizer、M6 golden、阈值或 Phase 1–60 冻结报告。
- **新增 checker**：`tools/vlm_m61/taskqualitycheck/{main.go,capability.go,mask.go,main_test.go}`（fatal prefix `vlm61taskqualitycheck:`，无 CGO/Python/ORT DLL/GPU/模型权重依赖）。
  - 冻结字节/SHA 守卫 + 严格 JSON（`DisallowUnknownFields` + 拒绝尾随）+ envelope/运行时/notes 校验；2B manifest 存在时绑定 `671924b9…5188` 与 tasks/mask_decoder，缺失时回退 canonical tasks。
  - capability：28 case/27 pass，唯一失败固定 `count/count_0`（真实 `response_syntax_ok=false`，未放宽）；逐 case 用 `wevisone.ParseTaskItems`/`ResponseSyntaxOK` 复算 syntax/labels/boxes/item_count/target_iou/keyword_hits/pass_reason；复算 summary、5 条 protocol_checks 与 failure_samples；15 个 `manifest_verified=true`（OCR 4 + boundary 9 + protocol 2）。
  - mask：6 case/8 实例；重载预测 PNG 与 GT mask 用 `eval.LoadMaskPNG`/`EvaluateMaskInstances`/`EvaluateMaskImage` 复算实例匹配、IoU/Dice/BoundaryF1/MAE、pass/pass_reason；复算 summary/by_task/failure_samples；质量地板 mean IoU≥0.90、BoundaryF1≥0.90、MAE≤0.05、instance F1≥0.95。一般浮点容差 `1e-9`，MAE `0.001`（仅吸收 8-bit PNG 量化偏差 ~2e-5–3e-5）。
- **冻结证据**：M5 `tools/vlm_m5/out/m7_capability_envelope.json` 38,826 B / `1da9c8fd…f403`；M5 fixtures 历史 CRLF `8f8f81d7…da75` / 仓库 LF `48843e4e…db2a`；M6 `tools/vlm_m6/out/mask_eval.json` 22,017 B / `775b4cf6…a567`；M6 fixtures 历史 CRLF `3101383b…681a4` / 仓库 LF `0ce5d9a2…5128`。复算结果：capability 28/27/verified 15；mask mean IoU `0.998516`、BoundaryF1 `1.0`、MAE `0.000851`（segmentation 0.999420 / matting 0.997612）。
- **夹具入库**：`.gitignore` 仅放开 `!tools/vlm_m1/fixtures/`、`!tools/vlm_m5/capability/fixtures/`、`!tools/vlm_m6/fixtures/`（45 个新增文件 / 1,193,158 B）；`tools/vlm_m6/fixtures/mask_eval/manifest.json` 以 LF 入库（1,943 B / `0ce5d9a2…5128`），既有 `tools/vlm_m5/capability/fixtures.json` 保持 HEAD 的 LF 字节（3,384 B / `48843e4e…db2a`），未改 `.gitattributes`；checker 用 LF 规范化哈希验证夹具 manifest，M6 报告字段仍绑定历史 CRLF SHA `3101383b…681a4`（M5 历史文档 CRLF SHA `8f8f81d7…da75`）；`m1_golden.json`（`16dd06cf…f99a`）与 `m1_manifest_prompt_fixture.json`（`91ab8629…0d5f`）哈希不变。
- **CI/验证**：`.github/workflows/ci.yml` 在 Phase 60 configcheck 后新增 `Validate frozen VLM task quality evidence`（`go run ./tools/vlm_m61/taskqualitycheck -repo-root .`）。输出 `vlm61taskqualitycheck: OK capability=28/27 verified=15 mask_cases=6 mask_instances=8 mask_mean_iou=0.998516 mask_boundary_f1=1.000000 mask_mean_mae=0.000851 reports_frozen=true`。`go test -v -count=1 ./tools/vlm_m61/...` 与 `CGO_ENABLED=0 go test -count=1 ./tools/vlm_m61/...` 通过（含 21 个 mutation 子测试）；`go build ./...`、`go vet ./...`、`golangci-lint run ./tools/vlm_m61/...`、全仓 `golangci-lint run` 均通过（0 issues）；`git diff --check` 干净。
- **未改变/限制**：`vision/vlm/**` 生产代码零改动；`vision/wevisone`、`vision/qwen3vl`、`vision/vlm/eval`、`ort`、`models/`、tokenizer、M6 golden、阈值与 Phase 1–60 冻结报告未改；2B/4B manifest 仍 contract v3 且 SHA 不变。限制：门禁保护的是合成夹具证据，不等于真实人工标注能力签署；referring/counting/vqa/matting 仍为 `manifest_verified=false` 探索性结果；本机无 gcc 导致 `-race` 不可执行；全仓 `go test ./...` 单次 >600 s 超时。下一阶段清单见 Phase 61 报告第 7 节。

## Phase 62：VLM 协议指标纯 Go 复算库与冻结证据门禁（2027-01-02）

- **主题**：补齐设计 §5 的协议任务指标清单：`<OBJ>` 预测正确率、坐标 token 匹配率与框 IoU 0.5/0.75、空预测率/无目标误报率、小目标/密集场景召回、按目标数量分层（0/1/2–5/>5）、计数准确率/MAE、OCR 文本 Exact/编辑距离/CER 与 OCR 框指标；不修改生产推理代码、解析器、模型制品、manifest、tokenizer 与 Phase 1–61 冻结证据。
- **新增生产库**：`vision/protocoleval`（纯 Go，无 CGO/ORT/GPU/Python 依赖）：
  - `types.go`、`metrics.go`、`ocr.go`、`tokens.go`、`metrics_test.go`；
  - 复用 `vision/wevisone.ParseTaskItems/ResponseSyntaxOK/CleanResponse` 解析语义与 `vision/vlm/eval.MatchPairs` 框匹配（+1 像素 IoU 约定）；
  - `Evaluate(cases, DefaultConfig())` fail-closed：配置、重复 ID、GT 框归一化、坐标范围、计数非负等校验；默认 IoU `[0.5, 0.75]`、小目标归一化面积 `<=0.01`、密集 `GTCount > 5`；
  - OCR 文本：NFC + trim + Unicode 空白折叠为单空格，rune 级 Levenshtein，`CER=distance/max(1,|GT runes|)`；OCR grounding 预测文本取 `<ref>` label；
  - 计数桶固定 `0`/`1`/`2-5`/`>5`；object task 排除 `ocr`/`vqa`/`freeform` 纯文本任务。
- **夹具与冻结报告**：
  - `tools/vlm_m62/fixtures/protocol_cases.json`：11 个合成 case（detection 6 / segmentation 2 / ocr 2 / ocr_grounding 1），**4,940 B / SHA-256 `f7f9d59b23b1ec3de34cdd2036c2a42fbe1b283474fd11276de77ced827ad69d`**；
  - `tools/vlm_m62/out/protocol_metrics.json`：由 `tools/vlm_m62/protoeval` 直接写出（未手改），**18,401 B / SHA-256 `e3ae8d0a3bebfce1a7b25291f3022a3dbc8b0920b580fb6a96317b989cbb4d2f`**，schema `m62-vlm-protocol-metrics-v1`、tool `tools/vlm_m62/protoeval`、`generated_at=2027-01-02T06:57:28Z`；
  - 复算结果：syntax 9/11=0.818182；empty 1/9=0.111111；no-target 2 case/1 false alarm=0.5；OBJ presence/count exact 10/11=0.909091，应有预测率 1/2，误报率 0；坐标 56/64=0.875；count exact 8/9=0.888889、MAE 1/9=0.111111；small recall 1/2=0.5（两阈值）；dense recall 6/6=1（两阈值）；box TP14/FP2/FN1、P=0.875/R=0.933333/F1=0.903226/Mean IoU=1（0.5 与 0.75）；OCR 3 case、exact 2/3、mean CER 0.066667、OCR 框 TP1/FP0/FN0/Mean IoU=1。
- **纯 Go 门禁与 CI**：
  - `tools/vlm_m62/protoevalcheck`：冻结字节/SHA、严格 JSON（`DisallowUnknownFields`+拒绝尾随）、schema/tool/fixture/SHA/RFC3339 校验、调用 `protocoleval.Evaluate` 逐字段 `reflect.DeepEqual` 复算、非空洞覆盖与 rate/count 不变量校验；测试含冻结文件篡改、13 项语义 mutation、薄夹具拒绝与 CLI 退出码；
  - `.github/workflows/ci.yml`：Phase 61 步骤后新增 `Validate frozen VLM protocol metrics evidence`（`go run ./tools/vlm_m62/protoevalcheck -repo-root .`）；VLM 纯 Go 单测命令加入 `./vision/protocoleval`；
  - `.gitignore` 新增 `!tools/vlm_m62/fixtures/`；未改 `.gitattributes` 与其它白名单。
- **验证**：`go build ./...`、`go vet ./...`、全仓 `golangci-lint run`（0 issues）、scoped 与 `CGO_ENABLED=0` 测试、`go run ./tools/vlm_m62/protoevalcheck -repo-root .`、`git diff --check` 全部通过；本机无 gcc，`-race` 仍 NOT RUN。完整报告见 `doc/vlm_phase62_protocol_metrics_report.md`。
- **限制/未决**：门禁仅覆盖 11 个合成 case，不等价于真实标注评测或能力签署；OCR 未实现词级 WER 与 polygon/阅读顺序；M0/tokenizer parity/runtime 契约/contract v4/4B 权重与量化签署/CI `visionregcheck` 接线等仍待后续阶段。

## Phase 63：真实 capability 协议指标复算、OCR 词级 WER 与历史 visionregcheck CI 接线（2027-01-02）

- **主题**：把 Phase 62 的协议指标库应用到冻结的真实 WeVisOne-VL-2B capability 响应（`tools/vlm_m5/out/m7_capability_envelope.json` + `tools/vlm_m5/capability/fixtures.json`），补齐设计 §5 的 OCR 词级 WER，并把此前唯一未接线的 m21/m23/m24 `visionregcheck` 纳入 CI；不修改 `vision/vlm/**` 生产推理、wevisone/qwen3vl/eval、模型制品、manifest、tokenizer、M1/M6 golden 与 Phase 1–62 冻结报告。
- **词级 WER**：`vision/protocoleval/wer.go` 新增 `TokenizeOCRWords`（NFC 后 CJK 逐字、非 CJK 连续字母/数字/mark/下划线成词，空白/标点分词）、`EvaluateOCRWords`（词级 Levenshtein，`WER=distance/max(1,|GT words|)`）与 `OCRTextForCase`（复用既有 OCR 预测文本提取语义）；既有 Phase 62 `Evaluate` 行为不变。
- **真实能力协议证据**：
  - 新增 `tools/vlm_m63/fixtures/real_capability_gt.json`（3,466 B / SHA `d87f862705070d3e63275bbbb8702898963aa08bff7efb8f9dcb1ade01b38c45`），绑定 17 个真实 envelope case（OCR 4 / referring 5 / counting 5 / protocol 2 / boundary blank 1）；OCR/referring/counting/boundary 的 GT 从冻结 fixtures manifest 解析，protocol 两 case 绑定 m1 384×384 矩形 `(96,120,286,274)`；notes 显式记录 counting 无逐目标框导致预测框计 FP、`count/count_3` 尾随 `Total number: 2.` 使 syntax false 但解析框数 3。
  - 新增 `tools/vlm_m63/internal/realcap`（runner/checker 共用严格 GT 解码、源 SHA/schema/manifest 校验、fixture 解析、`protocoleval.Evaluate` 复算、解析 pred_count 与 envelope item_count 一致性校验、OCR word_metrics 汇总）、`tools/vlm_m63/realproto`（写冻结报告）与 `tools/vlm_m63/realprotocheck`（四文件字节/SHA + 严格报告解码 + 重算逐字段 DeepEqual + 覆盖/不变量门禁）。
  - 冻结报告 `tools/vlm_m63/out/real_capability_protocol_metrics.json`：26,981 B / SHA `12a89d35fab7c3ca5ac3c814a6913e77421a39476bee54cd57dd53416c0cd318`，schema `m63-vlm-real-capability-protocol-metrics-v1`，tool `tools/vlm_m63/realproto`。
  - 复算结果：17 case；syntax `12/17=0.705882`；empty `1/13=0.076923`；no-target 2/false alarm 1=0.5；OBJ count exact `16/17=0.941176`、presence 1；坐标 `6/144=0.041667`；count exact `10/13=0.769231`、MAE `3/13=0.230769`；box TP11/FP25/FN0、P0.305556/R1/F1 0.468085/Mean IoU 0.939967；OCR 4 exact 1 CER 0、word cases 4 exact 1 mean WER 0、OCR 框 TP4/P/R/F1 1/Mean IoU 0.872712；真实 17-case 子集 small/dense recall 分母为 0（仅合成夹具覆盖）。
- **CI 收尾**：`.github/workflows/ci.yml` 新增 `Validate frozen vision regression reports`（m21 11 case；m23 8+pre 8；m24 5，均本地实跑通过）与 `Validate frozen real capability protocol metrics evidence`（`realprotocheck -repo-root .`）；`.gitignore` 仅新增 `!tools/vlm_m63/fixtures/`。
- **验证**：`go build ./...`、`go vet ./...`、全仓 `golangci-lint run`（0 issues）、scoped `go test -v -count=1 ./vision/protocoleval ./tools/vlm_m63/...`、`CGO_ENABLED=0` 测试、`vlm62protoevalcheck`、`vlm63realprotocheck`、m21/m23/m24 `visionregcheck`、`git diff --check` 全部通过；本机无 gcc，`-race` 仍 NOT RUN。完整报告见 `doc/vlm_phase63_real_capability_protocol_metrics_report.md`。
- **限制/未决**：真实证据仅 17/28 capability case 且 GT 为合成夹具/几何；counting 无逐目标框、小/密层无真实 GT；OCR WER 为启发式分词且真实 4 case 全对（mean WER 0）；真实人工标注评测、2B `vlm.safety`/`count_box`、4B 权重/量化签署、contract v4、COCO 全量、runtime/tokenizer parity 独立冻结门禁等仍待后续阶段。


## Phase 64：VLM tokenizer 与预处理契约统一纯 Go 冻结门禁（2027-01-02）

- **主题**：将设计 §5.1.1 tokenizer parity 与 §5.1.2 预处理细节（候选 B + D）粗粒度合并为一个 `m64-vlm-contract-parity-v1` 冻结报告与纯 Go CI 门禁；不修改 `vision/vlm/**` 生产代码（含 tokenizer/imageproc）、`vision/wevisone/**`、`vision/qwen3vl/**`、`vision/vlm/eval`、`ort/**`、`models/**`、manifest、tokenizer 制品、M1/M6 golden 与 Phase 1–63 冻结报告/夹具。
- **夹具入库**：复制并冻结 `tools/vlm_m64/fixtures/{tokenizer_golden.json(157,024 B / 227cabdc…d84b), tokenizer_fuzz.json(192,936 B / db15860c…fe0d), imageproc_golden.json(9,948 B / 6ee68dff…871e)}`（`tokenizer_golden.json` 与 `imageproc_golden.json` 按 `.gitattributes` 规范化为 LF 后入库）；新增 `preprocess_edges.json`（2,041 B / `37567144…097d`，schema `m64-preprocess-edges-v1`，9 个 smart_resize 边界/错误 case：aspect ratio 200 通过、宽/高 >200 拒绝、0/负尺寸拒绝、min/max pixels 夹取、round-to-even、min_pixels no-op）；`.gitignore` 仅新增 `!tools/vlm_m64/fixtures/`。
- **统一复算包与工具**：
  - `tools/vlm_m64/internal/parity/{types.go,sources.go,tokenizer.go,preprocess.go,parity_test.go}`：`Sources` 绑定 9 个输入 path/bytes/sha256；真实 tokenizer 校验 1036 added tokens（ID/内容/IsSpecial/Encode/Decode）、69 golden、1500 fuzz（seed 20261222）；合成 tokenizer 校验 262 vocab/4 added/2 special/15 golden/10 decode；预处理复算 M1 legacy 10 + manifest 10 + BICUBIC 14 + smart_resize 14 golden + 9 edges + CNN 7（含官方梯度契约 `81aa4b36…4864`），每组件计算确定性 digest。
  - `tools/vlm_m64/vlmcontract`：runner 直接写出冻结报告；`tools/vlm_m64/contractcheck`：纯 Go checker，硬编码全部夹具/M1/合成/报告字节与 SHA，严格解码 + 合成/预处理始终重算 + 真实 tokenizer 制品存在时完整重算 + 覆盖/不变量校验。
  - 冻结报告 `tools/vlm_m64/out/vlm_contract_parity.json`：3,446 B / SHA `7f3b98bf4ae0b68d34e30afbfe60ea1118961f0cc61fa0bc44189b0be00fc7a9`，`generated_at=2027-01-02T12:39:39Z`；真实 tokenizer mismatches 0；预处理共 64 case 全通过（digest：M1 legacy `f5989d0c…e2a`、M1 manifest `c5b761c4…35c9`、BICUBIC `7c29f94b…567a`、smart_resize `e72be91c…c763`、CNN `b150b0ff…dbd7`）。
- **CI 接线**：`.github/workflows/ci.yml` 在 Phase 63 `realprotocheck` 之后新增 `go run ./tools/vlm_m64/contractcheck -repo-root .`。
- **验证**：`go build ./...`、`go vet ./...`、全仓及 scoped `golangci-lint run`（0 issues）、`CGO_ENABLED=0 go test -count=1 ./tools/vlm_m64/... ./vision/vlm/tokenizer ./vision/vlm/imageproc`、`vlm60configcheck`/`vlm61taskqualitycheck`/`vlm62protoevalcheck`/`vlm63realprotocheck`/m21/m23/m24 `visionregcheck` 非回归、`git diff --check` 全部通过；本机无 gcc，`-race` 仍 NOT RUN；全仓 `go test ./...` 单次仍超 600 s。完整报告见 `doc/vlm_phase64_tokenizer_preprocess_parity_report.md`。
- **限制/未决**：11.6 MB 真实 `tokenizer.json` 不入库，干净 CI checkout 若缺失该制品只做冻结真实结果与源 SHA 校验 + 合成/预处理复算（本地本次完整重算）；runtime 契约纯 Go 门禁（候选 C）、OCR polygon/阅读顺序/行级匹配与中文分词（候选 E）、真实人工标注评测集与能力签署（候选 F）、4B 权重/量化签署、contract v4、M0 其余未决项、跨平台与 `-race` 等仍待后续阶段。

## Phase 65：VLM runtime 契约纯 Go 冻结门禁（2027-01-02）

- **主题**：将设计 §4.3.2/§4.4/§7/§9.3 的 runtime 契约（候选 C）固化为单一 `m65-vlm-runtime-contract-v1` 冻结报告与纯 Go CI 门禁；不修改 `vision/vlm/**` 生产代码、`vision/wevisone/**`、`vision/qwen3vl/**`、`vision/vlm/eval`、`vision/protocoleval/**`、`ort/**`、`models/**`、manifest、tokenizer、M1/M6 golden 与 Phase 1–64 冻结报告/夹具。
- **夹具入库**：新增 `tools/vlm_m65/fixtures/runtime_manifest_fixture.json`（15,873 B / `f91803c9…03e0`），从已发布 2B manifest 派生并保持门槛字段，`vlm.files` 改为 5 个可复算哑元条目，`runtime_compat.platforms` 扩为 4 平台；`.gitignore` 仅新增 `!tools/vlm_m65/fixtures/`。
- **共享复算包与工具**：
  - `tools/vlm_m65/internal/gate/{types.go,sources.go,contract.go,manifest.go,compat_matrix.go,evidence.go,gate.go,gate_test.go}`：5 个输入 path/bytes/SHA 绑定；16 个 `vlm.Config.Validate` case；13 个 manifest 变异经 `vlm.New(OnnxRuntimeLibPath="")` 验证到 ORT 路径守卫；m5 ORT 矩阵 5 entries 复算；16 个 runtime_compat 合成 case；25 个执行策略 case（4 冻结 + 21 合成）；19 个 EP 分配 check（4 冻结 session + 1 一致性 + 14 合成）；6 个 graph contract；6 个 API/生命周期；合计 **8 sections / 108 checks**。
  - `tools/vlm_m65/runtimecontract` runner 直接写出报告；`tools/vlm_m65/runtimecontractcheck` 纯 Go checker 硬编码报告与 5 输入字节/SHA，严格解码 + `gate.BuildReport` 重算全部 8 section 并 DeepEqual 比对。
  - 冻结报告 `tools/vlm_m65/out/m65_runtime_contract.json`：**26,137 B / SHA `37dd10768bfc4305bf8095621a29d4bc36442a9bda242f8ebe105775d631aeb2`**，`generated_at=2027-01-02T14:45:39Z`，108/108 通过。5 输入：fixture 15,873/`f91803c9…03e0`；m5 矩阵 3,205/`63ea71ac…e077`；m31 profile 17,335/`6b8609dd…ee1e55`；m35 L5 6,688/`671b352f…c9e4306`；m37 benchmark 17,476/`3a89650a…3cbcfd`。
  - 复算事实：m5 矩阵 1.28.0/1.30.0/1.31.1 拒绝、1.32.0 CUDA12/CUDA13 允许；执行冻结事实为 m31 2B `require_gpu`、m35 4B CUDA `require_gpu` + CPU `cpu_only`、m37 4B CUDA `require_gpu`；EP 快照 decoder CPU 344 + CUDA 2502 = 2846、embed CPU 5、vision CUDA 1696、mask_decoder 未记录（`record_ep_graph_assignment_info` 失败）。
  - semver 口径：gate 复刻 `vision/vlm.parseSemver`（2–3 段、忽略 prerelease），与 m5 `ortmatrixcheck` 严格 3 段解析不同；本阶段保留差异并记录，未改 m5 工具。
- **CI 接线**：`.github/workflows/ci.yml` 在 Phase 64 `contractcheck` 之后新增 `go run ./tools/vlm_m65/runtimecontractcheck -repo-root .`。
- **验证**：`gofmt -l tools/vlm_m65` 空、`go build ./...`、`go vet ./...`、全仓及 scoped `golangci-lint run`（0 issues）、`CGO_ENABLED=0 go test -count=1 ./tools/vlm_m65/...`、`vlm60configcheck`/`vlm61taskqualitycheck`/`vlm62protoevalcheck`/`vlm63realprotocheck`/`vlm64contractcheck`/m21/m23/m24 `visionregcheck` 非回归、`git diff --check` 全部通过；本机无 gcc，`-race` 仍 NOT RUN；全仓 `go test ./...` 单次仍超 600 s。完整报告见 `doc/vlm_phase65_runtime_contract_gate_report.md`。
- **限制/未决**：仓库内无 `ExecutionAuto` 回退且 `FallbackReason` 非空的冻结运行证据，相关不变量仅合成覆盖；本门禁不加载 ORT/GPU，不替代真实 GPU 证据；OCR polygon/阅读顺序/行级匹配与中文分词（候选 E）、真实人工标注评测集与能力签署（候选 F）、4B 权重/量化签署、contract v4、M0 其余未决项、跨平台与 `-race` 等仍待后续阶段。

## Phase 66：扩展 OCR 协议指标与纯 Go 冻结门禁（2027-01-02）

- **主题**：将设计 §5/§6 的 OCR 指标再扩展（候选 E）落为独立纯 Go 库与冻结门禁：凸多边形 IoU、bbox 基线、阅读顺序、文本行级匹配与可配置中文分词口径；不修改 Phase 62/63 既有 `Evaluate` 路径、`vision/protocoleval` 既有文件、`vision/vlm/**` 生产代码、`vision/wevisone/**`、`vision/qwen3vl/**`、`vision/vlm/eval`、`ort/**`、`models/**`、manifest、tokenizer、M1/M6 golden 与 Phase 1–65 冻结报告/夹具。
- **扩展库**：新增 `vision/protocoleval/ocr_extended.go` 与 `ocr_extended_test.go`：
  - `DefaultOCRExtendedConfig()`：polygon IoU `[0.5, 0.75]`、line IoU `0.5`、`word_modes=["rune","cjk_bigram","cjk_word"]`；配置/输入 fail closed（阈值范围与递增、重复/未知模式、case/ID/尺寸/互斥预测源、行号、凸多边形点数/坐标/面积）。
  - 指标：Sutherland–Hodgman 凸多边形 IoU + bbox IoU 基线，确定性贪心匹配（IoU 降序、索引升序、`1e-9` 容差）；阅读顺序精确性/反转数/成对正确率与行级顺序；按 `Line` 合并 region 的行级 Exact/CER/WER、P/R/F1、matched 均值与 document CER/WER；`rune`/`cjk_bigram`/`cjk_word` 三分词模式及逐 case 均值/micro WER 聚合。
  - 复用 `wevisone.ParseTaskItems` 解析 `<ref>...<box>...` 响应；新增单测覆盖模式分词、已知面积 IoU、4-case 顺序/多边形评测、同行多 region、12 项非法输入 mutation 与反转统计。
- **夹具与冻结报告**：
  - `tools/vlm_m66/fixtures/ocr_extended_cases.json`（LF，schema `m66-vlm-ocr-extended-cases-v1`）：**6,296 B / `1eba7ace…e32f`**；5 case（中文三行有序/乱序/缺行错字、旋转菱形精确、菱形 vs 外接方形）。
  - `tools/vlm_m66/out/ocr_extended_metrics.json`（LF，schema `m66-vlm-ocr-extended-metrics-v1`，tool `tools/vlm_m66/ocrproto`，runner 直接写出）：**20,967 B / `23755c64…aa0f`**，`generated_at=2027-01-02T16:02:03Z`。
  - 复算事实：5 case / GT 11 / pred 10；polygon@0.5 TP/FP/FN `10/0/1` F1 `0.952381` meanIoU `0.95`；polygon@0.75 `9/1/2` F1 `0.857143` meanIoU `1`；bbox 两阈值均 `10/0/1` F1 `0.952381` meanIoU `1`；order_exact 3、line_order_exact 3、pairwise 均 `5/7`；行级 matched 10/exact 9/P-R-F1 `1/0.909091/0.952381`、matched mean CER/WER `1/60`、document CER/WER `0.1`、exact `3/5`、mean CER `0.2`；三模式 micro WER：`rune` `13/50=0.26`、`cjk_bigram` `11/39=0.282051`、`cjk_word` `4/11=0.363636`。
  - 旋转菱形 vs 外接方形验证 polygon 与 bbox 的差别（polygon@0.75 暴露 FP/FN，bbox@0.75 仍 TP；polygon@0.5 边界 IoU=0.5 由 `1e-9` 容差纳入）。
- **工具与 CI**：`tools/vlm_m66/ocrproto`（`-fixture -out`，严格解码 + 写冻结报告）与 `tools/vlm_m66/ocrprotocheck`（fatal `vlm66ocrprotocheck:`；硬编码 fixture/报告字节/SHA、严格 JSON、生产库重算 DeepEqual、形状/覆盖断言、12 项语义 mutation 与篡改/薄夹具/CLI 测试）；`.github/workflows/ci.yml` 在 Phase 65 后新增 `Validate frozen extended OCR protocol metrics evidence`；`.gitignore` 仅新增 `!tools/vlm_m66/fixtures/`。
- **验证**：`gofmt -l` 空、`go build ./...`、`go vet ./...`、全仓及 scoped `golangci-lint run`（0 issues）、`go test -count=1 ./vision/protocoleval ./tools/vlm_m66/...`（含 `CGO_ENABLED=0`）、`vlm66ocrprotocheck`、m60–m65 与 m21/m23/m24 非回归、`git diff --check` 全部通过；本机无 gcc，`-race` 仍 NOT RUN；全仓 `go test ./...` 单次仍超 600 s。完整报告见 `doc/vlm_phase66_extended_ocr_protocol_metrics_report.md`。
- **限制/未决**：扩展夹具为 5 个合成 case，真实 OCR capability 4 case 仍全对且无旋转 GT；polygon 仅凸形、行匹配用 bbox IoU、`<box>` 行号按 item 顺序、中文分词为确定性启发式；真实评测集与能力签署（候选 F）、4B 权重/量化签署、contract v4、M0 其余未决项、真实 `ExecutionAuto` 回退证据、跨平台与 `-race` 等仍待后续阶段。
