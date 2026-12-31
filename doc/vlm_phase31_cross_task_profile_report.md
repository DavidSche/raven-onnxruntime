# Phase 31 跨任务 profiling 与 EP graph-assignment 诊断证据报告（2026-12-31）

本阶段在**不修改模型制品、ONNX 图、权重、
`models/vlm/wevisone-vl-2b-onnx/manifest.json`、M6 golden/阈值、Phase 1–24
冻结报告，以及 Phase 27/28/29/30 任何冻结报告**的前提下，补齐 ADR 0013 §6.3
遗留的跨任务 profiling / EP 分配统计证据缺口：

1. 在 `vision/vlm` 纯新增 EP graph-assignment 诊断 API
   （`NewWithEPDiagnostics` + `Engine.EPAssignmentStats`），复用 ORT 现有的
   `session.record_ep_graph_assignment_info=1` 与 `EPGraphAssignmentInfo()`，
   不改变默认 `vlm.New` 路径、不改变任何 session 选项数值语义、不改变执行
   provider 放置，也不修改任何既有文件；
2. 新增 `tools/vlm_m31`（`internal/crossprofile` schema、`crossprofile`
   live runner、`crossprofilecheck` 纯 Go 门禁），在冻结 fp16 制品上对
   `detection` / `count_box` / `segmentation` / `ocr` 四个任务统一采集
   `preprocess_ms`、`generate_ms`、`prefill_ms`、`decode_ms`、
   `unaccounted_ms`、`mask_decode_ms`、`total_ms` 字段，并记录 live ORT
   session 的 pre-optimization EP 节点分配快照；
3. 产出并入库冻结报告
   `tools/vlm_m31/out/cross_task_profile.json`（17335 bytes，SHA-256
   `6b8609dd65a11c609f0900f88b68a8d3a2e526d0355a91831329d315f9ee1e55`），
   当前 manifest SHA-256 仍为
   `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`
   （`graph_contract_version=3`）。

## 1. 本阶段完成项

### 1.1 `vision/vlm` EP 诊断 API（纯新增文件）

- 新增 `vision/vlm/epdiagnostics.go`：
  - `ProviderNodeStats{EPName, SubgraphCount, NodeCount, OpCounts}` 与
    `SessionEPStats{Session, Recorded, Providers, TotalNodes, Error}`；
  - `NewWithEPDiagnostics(cfg Config) (*Engine, error)` 仅设置 benchmark/
    test-only 的 `cfg.recordEPGraph=true` 后调用既有 `New(cfg)`，使 vision、
    embed_tokens、decoder 三个会话在建 session 前开启 EP graph assignment
    记录；默认 CPU `mask_decoder` 保持原创建路径且不记录，报告为
    `recorded=false` 并给出原因，其放置由 `ExecutionInfo.mask_provider` 提供；
  - `Engine.EPAssignmentStats()` 按 session 名（`vision`/`embed`/`decoder`/
    可选 `mask_decoder`）返回聚合统计；对 nil/destroyed engine 返回空 map；
    通过 `e.opMu` 与 `Generate`/`DecodeMasks` 串行化；
  - `summariseEPAssignment` 按 EP 名聚合 ORT pre-optimization 子图节点，
    生成确定性排序的 provider 列表与 `OpCounts`。
- 新增 `vision/vlm/epdiagnostics_test.go`：EP 子图聚合/确定性排序、空输入
  返回非 nil 空切片、nil/destroyed engine 安全返回。

### 1.2 报告 schema `m31-cross-task-profile-v1` 与 runner

- 新增 `tools/vlm_m31/internal/crossprofile`：
  - `report.go` 定义嵌 `eval.ReportEnvelope` 的 live profiling 报告，固定
    `method="live_profile_of_frozen_wevisone_vl_2b_fp16_artifact"`（显式区别于
    离线重放）；固定任务序列 `detection/count_box/segmentation/ocr`、查询
    `person`、预处理契约（`PreprocessBenchImage`，仅宽度超 1280 时 area
    resize 再接 JPEG Q85 round-trip，工作图像像素必须 <=1478656）、prompt
    构造（`wevisone.BuildPrompt` + `BuildGenerationChatText`）、统一计时字段
    及 `mask_decode_ms` 独立计时口径；记录 dataset 选择规则与精确
    provenance（annotations SHA、两图 SHA/bytes/尺寸/GT person 框数）；
    `ep_assignment.sessions` 保存四个 session 的 EP 聚合快照；顶层嵌入
    `eval.ReportEnvelope` 绑定运行环境与 manifest provenance；
  - `ValidateBasic` 校验 schema/tool/method、envelope、冻结 manifest SHA
    `671924b9…`、graph contract `3`、strict fp16 放置
    （`provider/vision/decoder=cuda`、`embed/mask=cpu`、`strict_ep=true`）、
    数据集/协议/honest limitations、EP 节点数固定拆分
    （vision 全 CUDA 1696；embed 全 CPU 5；decoder CPU 344 + CUDA 2502 =
    2846，且每个 provider `subgraph_count == node_count` 与 `op_counts`
    合计一致；`mask_decoder` 未记录且 total_nodes=0）、逐记录时间恒等式
    （`unaccounted_ms = round3(generate_ms - prefill_ms - decode_ms)`、
    `total_ms = round3(preprocess_ms + generate_ms + mask_decode_ms)`）、
    segmentation 掩码分块数 `ceil(Q / effective_mask_decode_chunk_size)` 与
    非掩码任务 `mask_decode_ms=0`，以及 `Summarize` 确定性重算 summary；
  - `report_test.go` 覆盖合法 fixture、任务顺序/均值/掩码汇总，以及 60+ 个
    schema mutation（含 EP 拆分、subgraph_count、计时恒等式、掩码字段、
    summary drift、limitations）。
- 新增 `tools/vlm_m31/crossprofile` runner：
  - 从本地 COCO val2017 暂存 96 图中确定性选择第一张可解码且 person GT=0
    与第一张可解码且 person GT=1 的图像（按文件名排序，纯 Go JPEG 解码；
    截断图确定性跳过）；本次选中 `000000006818.jpg`（427×640，GT=0，77539
    bytes，SHA `99479f61…`）与 `000000025560.jpg`（640×480，GT=1，86329
    bytes，SHA `14ce4ee5…`）；
  - 通过 `vlm.NewWithEPDiagnostics` 加载冻结制品并断言 strict GPU placement，
    固定 `Temperature=0`、`Seed=42`、`MaxNewTokens=300`、`MaxWidth=1280`；
  - 每个（图像×任务）独立 `PreprocessBenchImage` → prompt/chat → 一次
    `Engine.Generate`（segmentation 同时请求 `CollectObjectHidden` 与
    `CollectMaskFeatures`，随后将解析的 `<OBJ>` 框与 hidden 按顺序配对调用
    `Engine.DecodeMasks`）；记录 token/usage、finish reason、响应 SHA/字节、
    解析项/框/点计数、掩码 query/chunk/mask 数与统一计时字段；
    `count_box` 通过 `BuildPrompt+Generate` 走原生提示词并在 limitations
    中如实说明 manifest capabilities.tasks 未声明 `count_box`；报告写出前
    再次执行 `ValidateBasic`。

### 1.3 纯 Go 冻结报告门禁与 CI

- 新增 `tools/vlm_m31/crossprofilecheck`：封闭 schema 解码（拒绝未知字段与
  尾部 JSON），校验 `ValidateBasic`，支持 `-manifest` 绑定 provenance SHA
  与 `-expected-manifest-sha256` 覆盖校验；测试锁定冻结报告 SHA 与关键
  headline、27 个 checker mutation、封闭 schema 未知字段/尾部 JSON 拒绝。
- `.github/workflows/ci.yml` 新增
  `Validate frozen Phase 31 cross-task profiling and EP diagnostics report`
  步骤：报告缺失时 skip；manifest 存在时用 `-manifest` 绑定 provenance SHA，
  缺失时仅做自洽校验（保证 fork 检出仍绿）。

### 1.4 冻结 live profiling 结果

全量 8 条记录（2 图×4 任务）`errors=0`，全部 `finish_reason=stop`，两个
工作图像均未触发 resize（427×640 与 640×480 均未超宽）。统一计时汇总
（毫秒，`total_ms` 含预处理 + 生成 + 掩码解码；均值按 2 次运行计算）：

| task | runs | prompt/image/gen tokens | preprocess 总/均 | generate 总/均 | prefill 总/均 | decode 总/均 | unaccounted 总/均 | mask_decode 总/均 | total 总/均 | parsed boxes |
|---|---:|---|---|---|---|---|---|---|---|---:|
| detection | 2 | 628 / 560 / 17 | 32.989 / 16.495 | 1111.960 / 555.980 | 203.080 / 101.540 | 573.213 / 286.607 | 335.667 / 167.834 | 0 / 0 | 1144.949 / 572.475 | 1 |
| count_box | 2 | 628 / 560 / 32 | 30.953 / 15.477 | 1595.311 / 797.656 | 166.241 / 83.121 | 1132.723 / 566.362 | 296.347 / 148.174 | 0 / 0 | 1626.264 / 813.132 | 2 |
| segmentation | 2 | 638 / 560 / 18 | 30.210 / 15.105 | 1078.983 / 539.492 | 162.619 / 81.310 | 613.104 / 306.552 | 303.260 / 151.630 | 18178.398 / 9089.199 | 19287.591 / 9643.796 | 1 |
| ocr | 2 | 618 / 560 / 19 | 26.606 / 13.303 | 1273.277 / 636.639 | 158.707 / 79.354 | 640.026 / 320.013 | 474.544 / 237.272 | 0 / 0 | 1299.883 / 649.942 | 1 |

关键观察：

- **mask decode 仍是 segmentation 延迟主导项**：空 GT 的
  `000000006818.jpg` 返回 0 个 `<OBJ>`，`mask_decode_ms=0`；GT=1 的
  `000000025560.jpg` 生成阶段 649.301 ms、解析出 1 个框并完成 1 个 mask
  chunk 解码，单 mask 解码耗时 **18178.398 ms**，占该记录
  `total_ms=18844.190` 的约 96.5%，是生成阶段的约 28 倍。这与 Phase 28
  全 CPU mask decoder 评测瓶颈结论一致，进一步量化了剩余
  CUDA mask decoder 图级/模型级优化的优先级。
- **非掩码任务**中 `count_box` 生成耗时最高（均值 797.656 ms，两图均生成
  16 tokens），`detection` 均值 555.980 ms（7/10 tokens），`ocr` 均值
  636.639 ms（7/12 tokens）；`prefill_ms` 均约 79–102 ms，单 chunk 预填充。
  OCR 仅用于延迟与解析一致性观察，**不构成 OCR 准确率声明**。
- `unaccounted_ms`（generate wall 减去 usage prefill/decode）在 105–370 ms
  之间，来自单次 live 运行的主机调度/采样/张量拷贝等未细分开销，未强行
  归因；本报告为单机单次 smoke profile，不作为吞吐 benchmark。

### 1.5 live ORT EP graph-assignment 快照

通过 `vlm.NewWithEPDiagnostics` 创建会话后读取 ORT pre-optimization
EP graph-assignment 快照（`snapshot=
"ort_pre_optimization_EP_graph_assignment_snapshot"`），与 Phase 12
`tools/vlm_m5/out/phase12_performance_fp16.json` 中 profiling 会话快照逐项
一致：

| session | recorded | provider | subgraphs | nodes | 与 Phase 12 快照 |
|---|---:|---|---:|---:|---|
| vision | true | CUDAExecutionProvider | 1696 | 1696 | 一致 |
| embed | true | CPUExecutionProvider | 5 | 5 | 一致 |
| decoder | true | CPUExecutionProvider | 344 | 344 | 一致（Concat 114 + Gather 230） |
| decoder | true | CUDAExecutionProvider | 2502 | 2502 | 一致（28 种算子） |
| mask_decoder | false | —（`ExecutionInfo.mask_provider=cpu`） | 0 | 0 | 默认 CPU 会话未开启记录 |

报告保存了各 provider 完整的 `op_counts`（decoder CPU：Concat 114/Gather 230；
decoder CUDA 28 种算子；vision CUDA 25 种算子；embed CPU 5 种算子），
`ValidateBasic` 校验每个 provider 的 `op_counts` 之和等于 `node_count`、
`subgraph_count == node_count`、总节点数等于固定冻结值，从而把运行时
provider 放置与 EP 图分配诊断固化为可重放校验的证据。

## 2. 校验命令与结果

- `GOCACHE=E:/tmp-gocache go test -count=1 ./tools/vlm_m31/... ./vision/vlm -run 'TestSummariseEPAssignment|TestEPAssignmentStats|...'`
- `go run ./tools/vlm_m31/crossprofilecheck -report
  tools/vlm_m31/out/cross_task_profile.json -manifest
  models/vlm/wevisone-vl-2b-onnx/manifest.json`：OK，报告 SHA
  `6b8609dd65a11c609f0900f88b68a8d3a2e526d0355a91831329d315f9ee1e55`
- live 生成命令（需 CUDA PATH 与 ORT DLL）：
  `go run ./tools/vlm_m31/crossprofile -out tools/vlm_m31/out/cross_task_profile.json`
  实际执行环境为 `RAVEN_ORT_LIB_PATH=E:/study-place/Davidche/2026/raven/lib/onnxruntime-win-x64-gpu_cuda12-1.32.0/lib/onnxruntime.dll`，
  strict `require_gpu` fp16 放置，ORT 1.32.0。
- `gofmt -l`、`go vet ./...`、`go build ./...`、`golangci-lint run --timeout=5m`
  与既有门禁（收尾统一复核）。

未修改 `models/vlm/wevisone-vl-2b-onnx/manifest.json`（SHA
`671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`
保持不变）、`graph_contract_version=3`、M6 golden/阈值、Phase 1–24 冻结报告、
Phase 27/28/29/30 冻结报告，也未修改既有 `vision/` 生产代码/ONNX 图/权重
（`vision/vlm` 仅新增 `epdiagnostics.go` 与 `epdiagnostics_test.go`）。

## 3. 下一阶段未实现任务（截至 Phase 31）

1. **混合 CUDA mask decoder 图级/模型级优化与官方 batch 语义**：本阶段实测
   单 mask CPU 解码 18.18 s、占 segmentation total 约 96.5%，进一步确认这是
   主要延迟瓶颈；但 Q>=6 超线性与官方 decoder batch 语义评估仍需模型级工作/
   重导出与冻结报告重签，当前全 CPU mask decoder 全量 94 图评测耗时约 21
   分钟。
2. **其余真实人工标注数据集与能力签署**：完整 5000 图 COCO benchmark、官方
   mask AP/AR、全部 80 类、OCR、Referring、Counting-points、VQA、Matting
   等仍缺人工 GT/资产与签署；现有 mask 指标仅有 person smoke 与既有
   VLM-vs-YOLO 伪参考。
3. **Qwen3-VL-4B 全链路**：阻塞，无 4B ONNX 导出资产。
4. **CUDA 量化复评**：阻塞，需 GPU 上全量 M6 golden/阈值/评测重跑并 bump
   manifest/graph-contract 版本；完整 Python M6 复核受源
   `model.safetensors` 已清理阻塞（Go golden parity 已复核）。
5. **正式任务 API 与 manifest 签署**：`vlm.safety` 写入、将 `count_box`
   纳入 `capabilities.tasks`、任务层 API 全能力签署仍需下一代制品 bump 并
   同步重签所有 manifest-bound 报告。
6. **评测工程化**：llama.cpp 基线（无 `llama-cli`/`*.gguf`）、更多 YOLO/
   分割变体与端到端数据集流水线仍缺资产/基础设施；本阶段已补齐跨任务
   profiling 统一计时字段与 EP graph-assignment 统计证据（Phase 31），
   不再属于未实施项。
7. **平台真机扩展与剩余资产回归**：`runtime_compat.platforms` 仍仅
   `windows-x64`；`darwin-arm64`/`linux-x64` 真实 ORT/VLM 运行时测试、
   Apple CoreML/ANE 真机成功路径未验证；`groundingdino`/`groundedsam2`/
   `efficientsam3` 模型资产回归仍缺资产/未执行。
