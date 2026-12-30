# ADR 0014：跨模型分割对照工具与纯 Go 报告门禁

- 状态：Accepted
- 日期：2026-12-29
- 关联：`tools/vlm_m13/internal/crossval/report.go`、`tools/vlm_m13/crossval/main.go`、`tools/vlm_m13/crossvalcheck/main.go`、`tools/vlm_m5/out/phase13_crossval.json`、`.github/workflows/ci.yml`

## 背景

Phase 12 的剩余任务中缺少一个可复跑的跨模型对照工具：需要同时覆盖 `examples/` 小图（已在运行时安全包络 1216×1216 内）、YOLO 分割模型（`models/yolo26/yolo26s-seg.onnx`）的伪参考掩码，以及 `wevis_cap`、`wevis_llama`、`_review_bench200`、`_review_bench200_3model` 等只读取证摘要。`bench200` 图像为 1920×1088（`val602` 部分为 2560×1440），全部超过 manifest 预检 `max_image_pixels=1478656`，直接推理会被 fail-closed 拒绝；同时 WeVisOne FP32 CPU mask decoder 对单次多框请求会物化 `Q × 64 × 1024 × 1024` 中间张量，真实运行中 `examples/ship.jpg` 因 query=person 产生 49 个框触发 `Concat_02339 ... bad allocation`。

## 决策

1. **共享 schema 与纯 Go 边界**：新增 `tools/vlm_m13/internal/crossval` 定义 `m13-vlm-crossval-v1` 报告 schema（`Report`、`Dataset`、`Record`、`Protocol`、`PreprocessSpec`、`Models`、`Baseline`、`ComparisonSemantics`、`DatasetSummary`/`GTEval`/`PRFMetrics`、`Summarize`）。该包只导入 `vision/vlm/eval`（以及标准库 `math`/`sort`），不导入 `vision/vlm` 或 ONNX Runtime；报告嵌入 `eval.ReportEnvelope` 复用 provenance 字段。
2. **runner 组合官方任务层而不是绕过契约**：`tools/vlm_m13/crossval` 使用与任务层相同的官方组件（`BuildPrompt(segmentation, query=person)` → `BuildGenerationChatText` → `Generate(CollectObjectHidden=true, CollectMaskFeatures=true)` → `ParseTaskItems`/`ParseSegBoxes` → `DecodeMasks`），而不是调用 `RunTask`。这样高框数响应可以显式跳过 mask decoder，同时 VLM 框仍计入框指标；不修改 `vision/wevisone` 生产代码或模型图。
3. **mask decoder 内存上界**：schema 声明 `protocol.max_mask_boxes=8`（`crossval.DefaultMaxMaskBoxes`）；当配对 `<OBJ>` 框数超过 8 时 runner 不调用 `DecodeMasks`，记录 `vlm_mask_skip_reason`，且 `vlm_masks`/`vlm_mask_boxes_work`/`mask_pairs` 必须为空。门禁强制 `protocol.max_mask_boxes==8`、无 skip 原因时 `len(vlm_boxes)<=8`、有 skip 原因时 `vlm_count>8` 且 mask 相关字段为空。此为边界缓解而非 mask decoder 修复。
4. **参考模型与掩码口径**：YOLO26s-seg 固定配置 `input_size=1280`、`conf/iou/mask=0.45/0.45/0.50`、仅 `class==0`（person）、与 VLM 共用 ORT DLL；YOLO 的二进制 `*image.Gray` 掩码经 `eval.MaskFromImage` 转换，WeVisOne 概率图掩码按 `eval.DefaultMaskThreshold=0.50` 阈值化，两者像素阈值不对称必须在报告中声明。框匹配统一用 `eval.EvaluateImage`/`MatchPairsOpt`（IoU 0.50），掩码配对与像素度量复用 `eval.EvaluateMaskInstances` 语义。
5. **显式缩放与数据 provenance**：`bench200`/`val602` 图像只通过 `vision/vlm/eval.PreprocessBenchImage` 按 `max_width=1280`、JPEG Q85 显式缩放并做往返编码，报告 `preprocess` 段声明 `runtime_envelope_max_pixels=1478656` 且每张工作图必须满足；`examples` 原图已在包络内。GT 使用修订人工框 `_gt_review_bench200/gt_from_xany.json`（337 框/14 空）与 `_gt_review_extra402/gt_from_xany.json`（919 框/29 空，其中 1 个越界框原样保留），不使用 YOLO class-0 标签当 GT；报告记录每个 GT 文件路径/SHA-256/生成时间/计数，并明确 `bench200 ⊂ val602`（200/602）。`-limit` 使用确定性均匀抽样并写入 `selected_images/available_images/requested_limit/selection_method`。
6. **只读兄弟基线**：`wevis_cap_val602_rerun`、`wevis_llama_val602`、`_review_bench200`、`_review_bench200_3model` 的 summary JSON 仅按路径/SHA 只读摄取为 `Baseline` 上下文，不导入 `vlmbench_kit`、不重新执行 Python 基线，也不把不同协议/阈值/全量数据的数值当作 apples-to-apples 排名。
7. **纯 Go 门禁重算而非信任**：`tools/vlm_m13/crossvalcheck`（退出码 0 通过 / 1 报告校验失败 / 2 用法或 manifest 读取错误）严格解码（拒绝未知顶层字段、缺失或 null 必填字段、尾随数据），重算每张工作图尺寸（`eval.BenchTargetSize`）、工作图包络、mask 配对（`MatchPairsOpt`）、baseline PRF（`eval.MakePRF`，容差 1e-3）、数据集 summary（`crossval.Summarize`，容差 1e-7），校验 baseline/semantics/notes 语义约束、`vlm_mask_skip_reason`/`max_mask_boxes` 一致性；可选 `-manifest` 绑定 manifest SHA、graph contract 3 与已验证 fp16 `activation_dtype=float16`。

## 后果

- 形成可复现、可门禁的 `examples` + YOLO26s-seg + 修订 GT + 兄弟基线的对照链路；`tools/vlm_m5/out/phase13_crossval.json` 作为首个规范证据报告（examples 3 图 + bench200 确定性 8 图子集，manifest SHA `671924b9…`）。
- 8 框上限只是防 OOM 的 fail-closed 缓解：`examples/ship.jpg` 仍会输出 49 个幻觉框并在框指标中体现为大量 FP，且达到 `max_new_tokens=300` 截断；这不是模型质量验收。真正修复 mask decoder 的内存/耗时（分块/批处理/降低中间分辨率或改图重导出）属于下一阶段，当前不修改模型产物。
- 本报告只验证报告 JSON 自洽与本次真实 runner 执行产出，不替代真实标注数据集能力签署、4B 链路、CUDA 量化或高分辨率/多图/视频支持。
