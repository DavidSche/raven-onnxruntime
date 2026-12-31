# ADR 0032: 跨任务 profiling 统一计时与 live EP graph-assignment 诊断证据

- **状态**：Accepted
- **日期**：2026-12-31
- **适用阶段**：Phase 31（ADR 0013 §6.3 benchmark report gate 的跨任务
  profiling / EP 统计证据补齐）

## 背景

ADR 0013 要求基准报告记录运行时放置与 EP 分配统计；Phase 12 的
`phase12_performance_fp16.json` 已包含 profiling 会话的
`ep_assignment_info`，但此后 Phase 27（person detection/count）、
Phase 28（person segmentation）、Phase 29（多类别 detection/count）的
人工标注 smoke 评测各自只记录本任务字段，缺少统一跨任务计时字段
（预填充/解码/掩码解码分离）与可复用的 EP graph-assignment 诊断入口。
Phase 30 报告 §3 第 6 项仍将“跨任务 profiling / EP 统计与统一计时字段”
列为未实施任务。

## 决策

### 1. 纯新增 `vision/vlm` EP 诊断 API，不改默认运行时路径

- 新增 `vision/vlm/epdiagnostics.go`（不改既有 `config.go`/`sessions.go`/
  `engine.go`）：
  - `NewWithEPDiagnostics(cfg Config)` 仅把内部 benchmark/test-only 开关
    `recordEPGraph` 置 true 后委托 `New(cfg)`；
  - `Engine.EPAssignmentStats()` 对 vision/embed/decoder 读取 ORT
    `EPGraphAssignmentInfo()`（要求 ORT 1.24+，当前 1.32.0 满足），按 EP
    聚合 `subgraph_count/node_count/op_counts`；默认 CPU `mask_decoder`
    会话不走记录路径，返回 `recorded=false` 与说明，其放置由
    `ExecutionInfo.mask_provider=cpu` 表示；
  - 调用通过 `e.opMu` 与 `Generate`/`DecodeMasks` 串行化；nil/destroyed
    engine 返回空 map。
- 不改变执行 provider 选择、任何影响数值的 session 选项、manifest 契约、
  默认 `vlm.New` 行为或任何既有冻结源码文件。

### 2. `m31-cross-task-profile-v1` live 报告与统一计时字段

- 新增 `tools/vlm_m31/internal/crossprofile` 定义嵌 `eval.ReportEnvelope`
  的报告 schema，显式声明
  `method="live_profile_of_frozen_wevisone_vl_2b_fp16_artifact"`（不是离线
  重放），固定任务序列 `detection/count_box/segmentation/ocr`、查询
  `person`、`Temperature=0`、`Seed=42`、`MaxNewTokens=300`、`MaxWidth=1280`
  与预处理/JPEG 契约。
- 每条记录的 7 个统一计时字段：
  `preprocess_ms`（`PreprocessBenchImage`）、`generate_ms`（`Generate`
  墙钟）、`prefill_ms`/`decode_ms`（`Usage.PrefillDuration/DecodeDuration`）、
  `unaccounted_ms = round3(generate_ms - prefill_ms - decode_ms)`、
  `mask_decode_ms`（`DecodeMasks` 墙钟，非掩码任务固定 0）、
  `total_ms = round3(preprocess_ms + generate_ms + mask_decode_ms)`；全部
  毫秒值保留 3 位小数。`ValidateBasic` 校验恒等式、segmentation
  `mask_chunks=ceil(mask_queries/chunk_size)` 与 summary 确定性重算。
- 确定性选择 2 张本地 COCO val2017 暂存图（按文件名第一张可解码且 person
  GT=0、第一张可解码且 GT=1），每图执行 4 任务，报告固定数据集/图像 SHA、
  `staged_images=96` 与 annotations SHA。`count_box` 因 manifest
  `capabilities.tasks` 未声明该任务，仍走 `BuildPrompt+Generate` 并在
  limitations 中如实披露；OCR 仅用于延迟/解析一致性观察，不声称准确率。

### 3. EP 快照绑定与纯 Go 门禁

- 报告在 `ep_assignment.sessions` 保存 live ORT pre-optimization
  graph-assignment 聚合快照，`ValidateBasic` 固定校验 strict fp16 放置、
  vision 1696 全 CUDA、embed 5 全 CPU、decoder CPU 344 + CUDA 2502 = 2846、
  每个 provider `subgraph_count == node_count` 且 `op_counts` 之和等于
  `node_count`、以及 `mask_decoder` 未记录状态；冻结 manifest SHA
  `671924b9…` 与 `graph_contract_version=3`。
- 新增 `tools/vlm_m31/crossprofile` live runner 与
  `tools/vlm_m31/crossprofilecheck` 纯 Go 封闭 schema/全量校验门禁，并加入
  `.github/workflows/ci.yml`（报告缺失 skip；manifest 存在时绑定
  provenance SHA，缺失时降级自洽校验）。

## 结果

- 冻结报告 `tools/vlm_m31/out/cross_task_profile.json`（17335 bytes，
  SHA-256
  `6b8609dd65a11c609f0900f88b68a8d3a2e526d0355a91831329d315f9ee1e55`）：
  2 图×4 任务，`errors=0`，全部 `finish_reason=stop`；选中
  `000000006818.jpg`（427×640，GT person=0）与
  `000000025560.jpg`（640×480，GT person=1），均未触发 resize。
- live EP 快照与 Phase 12 profiling 会话逐项一致：vision CUDA 1696 nodes、
  embed CPU 5 nodes、decoder CPU 344 nodes + CUDA 2502 nodes（共 2846），
  `mask_decoder` 默认 CPU 会话未记录（`mask_provider=cpu`）。
- 统一计时汇总（毫秒，2 次运行总/均）：
  - detection：generate 1111.960/555.980，total 1144.949/572.475，
    parsed boxes 1；
  - count_box：generate 1595.311/797.656，total 1626.264/813.132，
    parsed boxes 2；
  - segmentation：generate 1078.983/539.492，mask_decode
    18178.398/9089.199，total 19287.591/9643.796，masks 1；
  - ocr：generate 1273.277/636.639，total 1299.883/649.942，parsed boxes 1
    （无准确率声明）。
- `000000025560.jpg` segmentation 单 mask CPU 解码 18178.398 ms，占该记录
  total 18844.190 ms 的约 96.5%，为生成阶段 649.301 ms 的约 28 倍，量化确认
  mask decoder 是 segmentation 延迟主导项、仍是下一阶段优化重点。
- 本报告为单机单次 live smoke profile（RTX 4070 Ti，Windows x64，ORT
  1.32.0，默认 CPU mask decoder），不构成吞吐 benchmark 或完整 COCO 精度
  认证；未修改 manifest SHA（仍 `671924b9…`）、`graph_contract_version=3`、
  M6 golden/阈值、任何冻结历史报告或既有生产源码/ONNX/权重。
- 剩余任务见 `doc/vlm_phase31_cross_task_profile_report.md` §3。
