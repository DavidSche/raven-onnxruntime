# Phase 38 报告：Qwen3-VL-4B FP16 长上下文 prefill chunk sweep 与重复稳定性

- **日期**：2026-12-31
- **范围**：已发布 Qwen3-VL-4B-Instruct FP16 ONNX 制品（4B manifest
  SHA-256 `5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782`，
  `model_version=1.1.0`，`active_variant=fp16`）在单机 Windows x64 +
  RTX 4070 Ti 12 GiB 上的 `PrefillChunkTokens` 对照（chunk
  128/256/512/1024）与 chunk 256 多轮重复稳定性证据。
- **结论**：产出冻结报告
  `tools/vlm_m38/out/chunk-sweep-report-fp16.json`（68,298 B，SHA-256
  `84b07c33bb0fd49fe256dbeb0dee61ce38ceaac6ce2d88c1a9a04e25b5fceccd`，
  `generated_at=2026-12-31T09:02:20Z`）。共 39 个独立子进程 case
  （chunk sweep 8 点 + stability 5 点，每点 3 次），全部生成 2 个 greedy
  token 且输出恒为 `[785,2168]`（跨 chunk/重复/运行的 token parity 为
  true）。在 prompt 6086 tokens 的重复 2000 点位，chunk 256 中位 prefill
  4,845.7 ms，chunk 1024 中位 prefill 70,555.8 ms（约 14.6 倍，chunk
  512 为 28,380.6 ms），`chunk_effect_observed=true`。在 chunk 256 的
  5 点稳定性序列中，prompt 3086/4586/6086 tokens 的中位 prefill 分别为
  1.71/3.00/4.85 s，但 **7586 tokens 跃升至 97.11 s、8189 tokens 为
  135.34 s**；峰值整卡显存最高 11,955 MiB（设备总量 12,282 MiB）。
  `root_cause_confirmed=false`：没有 ORT/CUDA profiler 与 allocator
  证据，不声称单一机理；不修改生产默认 `PrefillChunkTokens=1024`、
  任何模型/ONNX/权重、manifest 或历史冻结报告；`recommended_chunk_tokens_for_long_context=256`
  仅是待版本化验证的调用方建议，且本报告已证明 256 并不能消除
  7586/8189 token 的长 prefill 代价。

## 1. 冻结报告身份与运行条件

| 字段 | 值 |
| --- | --- |
| schema | `m38-qwen3vl-4b-fp16-chunk-sweep-report-v1` |
| report_type | `vlm_m38_qwen3vl_4b_fp16_chunk_sweep_and_stability` |
| method | `live_go_runtime_windows_x64_rtx4070ti_12gib: independent_subprocess_per_chunk_sweep_and_stability_case, 3_runs_per_point, greedy_degree_0; whole_device_nvidia_smi_memory_polling_and_in_process_psapi_peak_working_set_pagefile_page_fault_sampling; no_production_code_or_default_change` |
| host | Windows/amd64，24 逻辑 CPU，Go `go1.26.2`，`NVIDIA GeForce RTX 4070 Ti`，总显存 12,282 MiB，driver `621.47` |
| model | `qwen3-vl`，`Qwen/Qwen3-VL-4B-Instruct@ebb281ec70b05090aa6165b016eac8ec08e71b17`，weights SHA-256 `0b6fede7…d3209`，export record SHA-256 `d5946abe…0263`，`graph_contract_version="3"`，`threshold_version="m4-fp16-thresholds-v2"` |
| fixture | canonical `small_96x64`（seed 20261234，64×96 PNG），raw RGB SHA-256 `68610c15…12bbc`，PNG SHA-256 `c5d4fa12…beb3e`，输入 `[1,86]`、grid `[[1,14,20]]`、pixel_values `[280,1536]`、冻结参考 token `[1986,2168,7952]` |
| ORT | `1.32.0`，显式 `cfg.OnnxRuntimeLibPath` 指向仓库外 GPU DLL；每个 case 在新子进程中创建 CUDA engine 并开启 manifest hash verification（`SkipFileHashVerify=false`） |
| memory 采样 | 整卡 `nvidia-smi --query-gpu=memory.used --loop-ms=100`（100 ms），case 前 idle `994 MiB`；case 后 settle 300 ms 再读 post-case；进程级由 m38 自带 Windows PSAPI `GetProcessMemoryInfo` 每 100 ms 采样 |
| config | sweep chunks `[128,256,512,1024]` × repeats `[1500,2000]`；stability chunk `256` × repeats `[1000,1500,2000,2500,2701]`；每点 3 次；`max_new_tokens=2`；prompt 前缀 `"benchmark context token "`、后缀 `"What is in this image?"`；`prompt_tokens = 86 + 3*repeat` |

说明：每个 case 都在独立子进程中重新加载模型、重新做 manifest hash
verification、重新创建 ORT session，随后做一次 2-token greedy 推理并
销毁 session；避免跨 case 的 ORT arena 残留。整个基准由 Phase 38 生成器
驱动，**未修改 `vision/vlm` 生产代码**，以保证 `02_hash_sources.py` 的
冻结源码清单不被改变。

## 2. Chunk sweep（4586 / 6086 tokens）

下表为冻结 JSON `summaries` 中 `group="chunk_sweep"` 的 8 个点位
（每点 3 runs）：

| repeat | prompt tokens | text tokens | chunk | chunks | prefill min ms | median ms | max ms | jitter ratio | median decode ms | median wall s | peak GPU MiB | peak WS MiB | peak pagefile MiB | peak faults | tokens |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1500 | 4,586 | 4,516 | 128 | 36 | 3,717.0 | 3,817.5 | 4,224.7 | 0.1330 | 50.8 | 3.95 | 11,553 | 929.8 | 11,595.4 | 324,924 | `[785,2168]` |
| 1500 | 4,586 | 4,516 | 256 | 18 | 3,273.5 | 7,091.3 | 7,630.1 | 0.6144 | 120.4 | 8.36 | 11,807 | 1,052.8 | 11,878.9 | 365,323 | `[785,2168]` |
| 1500 | 4,586 | 4,516 | 512 | 9 | 6,704.3 | 16,622.8 | 17,902.8 | 0.6737 | 53.9 | 16.77 | 11,922 | 1,179.6 | 12,326.8 | 392,465 | `[785,2168]` |
| 1500 | 4,586 | 4,516 | 1024 | 5 | 17,690.6 | 18,210.1 | 80,593.6 | 3.4543 | 50.6 | 18.33 | 11,955 | 1,734.3 | 13,419.2 | 554,131 | `[785,2168]` |
| 2000 | 6,086 | 6,016 | 128 | 48 | 5,669.4 | 5,675.0 | 5,697.1 | 0.0049 | 47.7 | 5.81 | 11,332 | 938.0 | 11,955.6 | 327,181 | `[785,2168]` |
| 2000 | 6,086 | 6,016 | 256 | 24 | 4,841.8 | 4,845.7 | 4,850.9 | 0.0019 | 50.0 | 4.99 | 11,636 | 962.0 | 12,285.3 | 348,515 | `[785,2168]` |
| 2000 | 6,086 | 6,016 | 512 | 12 | 24,035.2 | 28,380.6 | 28,382.7 | 0.1532 | 44.8 | 28.51 | 11,918 | 1,309.8 | 13,083.0 | 435,510 | `[785,2168]` |
| 2000 | 6,086 | 6,016 | 1024 | 6 | 66,668.4 | 70,555.8 | 71,246.8 | 0.0649 | 46.6 | 70.70 | 11,945 | 2,546.7 | 14,241.3 | 746,851 | `[785,2168]` |

要点（与冻结数值一致）：

- **重复 2000 / 6086 tokens 的 chunk 效应最清晰且抖动很低**：chunk 128
  中位 5,675.0 ms、chunk 256 中位 4,845.7 ms、chunk 512 中位
  28,380.6 ms、chunk 1024 中位 70,555.8 ms；`max median / min median`
  = 70,555.8 / 4,845.7 ≈ 14.56，校验器据此复算
  `chunk_effect_observed=true`。在该点位 chunk 256 优于 chunk 128。
- **重复 1500 / 4586 tokens 存在显著顺序抖动**：chunk 256/512/1024 的
  首轮或部分轮次出现 30–38 s 的 engine init 与更长 prefill（例如
  chunk 1024 run 1 prefill 80,593.6 ms，而 run 2/3 为 17,690.6 /
  18,210.1 ms；summary jitter ratio 3.4543）。报告按事实记录该抖动，
  不把同一运行序列当作独立随机试验，也不据此断言根因。
- 所有 24 个 chunk sweep case 的 2-token 输出均为 `[785,2168]`；
  `token_parity_across_chunk_sizes=true`。
- 峰值整卡显存随 chunk 增大而升高：repeat 2000 时 chunk 128/256/512/1024
  分别为 11,332 / 11,636 / 11,918 / 11,945 MiB；进程 WS 峰值与 pagefile
  峰值也随 chunk 增大（WS 938.0 → 2,546.7 MiB，pagefile 11,955.6 →
  14,241.3 MiB），与“chunk 相关 workspace/显存压力”假设方向一致，但
  **没有 profiler/allocator 证据，不能确认机理**。

## 3. Chunk 256 多轮重复稳定性（3086–8189 tokens）

`group="stability"` 固定 chunk 256，5 个 repeat 点位每点 3 次：

| repeat | prompt tokens | chunks | prefill min ms | median ms | max ms | jitter ratio | median decode ms | median wall s | peak GPU MiB | peak WS MiB | peak pagefile MiB | peak faults | tokens |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1000 | 3,086 | 13 | 1,709.6 | 1,713.0 | 1,736.8 | 0.0159 | 50.5 | 1.84 | 10,786 | 971.5 | 11,432.7 | 342,641 | `[785,2168]` |
| 1500 | 4,586 | 18 | 2,997.3 | 2,997.8 | 3,031.1 | 0.0113 | 46.8 | 3.13 | 11,210 | 961.6 | 11,844.6 | 340,437 | `[785,2168]` |
| 2000 | 6,086 | 24 | 4,842.6 | 4,847.0 | 4,904.9 | 0.0129 | 47.8 | 4.98 | 11,644 | 969.0 | 12,297.1 | 346,727 | `[785,2168]` |
| 2500 | 7,586 | 30 | 96,612.8 | 97,107.6 | 97,433.8 | 0.0085 | 47.0 | 97.25 | 11,941 | 1,381.8 | 13,005.8 | 461,641 | `[785,2168]` |
| 2701 | 8,189 | 32 | 134,709.5 | 135,340.7 | 138,556.5 | 0.0284 | 52.3 | 135.49 | 11,904 | 1,475.6 | 13,053.2 | 488,962 | `[785,2168]` |

要点：

- 在 3086/4586/6086 tokens 上，chunk 256 的 3 次重复抖动很低
  （jitter ratio 0.0113–0.0159），中位 prefill 为 1.71/3.00/4.85 s。
- **在 7586 tokens 出现跃升**：prefill 从 6086 的 4.85 s 增至 97.11 s
  （约 20 倍），8189 tokens 进一步为 135.34 s；3 次重复本身较稳
  （jitter 0.0085 / 0.0284），因此不是单次偶发抖动。同期进程 WS 峰值
  从 969.0 MiB 升至 1,381.8 / 1,475.6 MiB，pagefile 峰值从 12,297.1
  MiB 升至 13,005.8 / 13,053.2 MiB，page-fault 峰值从 346,727 升至
  461,641 / 488,962，而整卡显存采样峰值 11,941 / 11,904 MiB 未超过
  设备总量 12,282 MiB（且略低于 6086 的 11,945 MiB 见 §2 repeat 2000
  chunk 1024 点，与采样/分配时序有关）。
- 这些现象与 WDDM 共享内存/pagefile 压力、workspace 分配回退或算子路径
  差异中的不止一种机制相容；**没有 ONNX Runtime/CUDA profiler 与
  allocator trace，`root_cause_confirmed=false`**。
- 所有 15 个 stability case 的 2-token 输出均为 `[785,2168]`，且与
  §2 的重复 1500/2000 点位一致；跨 repeat 汇总的 token parity 门为
  true。
- **重要限制**：`recommended_chunk_tokens_for_long_context=256` 不是
  “256 已解决长上下文”的结论；本表已证明 chunk 256 在 7586/8189
  tokens 仍有 97 s/135 s 级 prefill 代价，该建议只是等待版本化验证与
  profiler 定位的调用方配置候选；生产默认仍为 1024
  （`production_default_changed=false`）。

## 4. 报告 limitations（8 条，与冻结 JSON 一致）

1. 单一 Windows x64 主机（RTX 4070 Ti 12 GiB）+ canonical 96×64
   fixture + CUDA `require_gpu` 严格 EP 的 live Go `vision/vlm` 基准，
   不是多主机、多图或任务质量证据。
2. 每个 case 在全新子进程中开启 manifest hash verification、完成 session
   init 后生成 2 个 greedy token；每点 3 次顺序运行以
   min/median/max/jitter ratio 表示，**不是尾延迟分位数**。
3. 峰值显存是整卡 `nvidia-smi memory.used` 100 ms 采样，不是进程级
   allocator 峰值；进程峰值 WS/pagefile/page-fault 来自进程内 Windows
   PSAPI `GetProcessMemoryInfo` 100 ms 采样（含 init 与推理阶段）。
4. 未采集 ONNX Runtime 或 CUDA profiler/allocator trace；
   `root_cause_confirmed=false`，chunk 尺寸相关性不能隔离单一机制
   （WDDM 共享内存/pagefile 压力、workspace 分配回退与算子路径效果均仍
   是候选）。
5. chunk 512/1024 只在 prompt 4586 与 6086 tokens 运行；prompt 7586 与
   8189 tokens（repeat 2500/2701）只测了 chunk 256；精确 8190-token
   prompt 未测试（最大测试为 8189 tokens 加 2 个 decode token）。
6. 未修改生产代码、默认 `PrefillChunkTokens=1024` 或任何模型制品；
   `recommended_chunk_tokens_for_long_context=256` 是等待版本化发布与
   profiler 验证的调用方配置建议。
7. 不包含量化、CUDA graph capture、多图/多轮/视频、长输出 decode、
   并发请求吞吐或多 engine 测量；`vlm.Engine.Generate` 通过 `opMu`
   串行化调用。
8. 未修改模型权重、ONNX 图、M6 golden、阈值、已发布 4B manifest 与
   Phase 34–37 冻结报告；报告绑定未变的 4B manifest SHA
   `5d71b019…d782`。

## 5. 冻结证据与纯 Go 门禁

- 冻结报告：`tools/vlm_m38/out/chunk-sweep-report-fp16.json`，68,298 B，
  SHA-256 `84b07c33bb0fd49fe256dbeb0dee61ce38ceaac6ce2d88c1a9a04e25b5fceccd`。
- 工具：
  - `tools/vlm_m38/qwen3vl4bchunksweep/`：live 生成器；每个 case 自调用
    独立子进程（`-case-chunk` / `-case-repeat` / `-case-out`），子进程
    重新创建 CUDA session 并执行 manifest hash verification；Windows
    PSAPI 采样在 m38 自带 `proc_windows.go`（非 Windows 为 stub）。
    生成器要求：所有 case pass、token parity（chunk sweep 同 repeat 及
    stability 全 run 恒等）、GPU 内存包络（`post < peak`、峰值 > 0 且
    不高于设备总量）与 chunk 效应门（repeat 2000 处
    `max median > 3× min median`）全部满足才写报告。
  - `tools/vlm_m38/qwen3vl4bchunksweepcheck/`：纯 Go 校验器（无
    Python/ONNX/ORT 依赖）；`peekSchema` + `DisallowUnknownFields()` +
    拒绝尾部 JSON；锁定报告 schema/method/host/model/fixture/config/
    memory/39 case/13 summary/analysis/8 limitations 关键词；重算
    token SHA、prompt/chunks/generated 公式、PSAPI MiB 换算、timing
    summary min/median/max/mean/jitter、显存/WS/pagefile/fault envelope、
    token parity 与 chunk effect；`-manifest` 时绑定 4B manifest
    （18 文件白名单、禁止 `int4`/`int8`/`fp32`、Phase 34/35 报告摘要、
    `active_variant=fp16`、decoder 与 decoder.data 摘要）。
- 测试：`tools/vlm_m38/qwen3vl4bchunksweepcheck/main_test.go` 锁定冻结
  报告 SHA，覆盖 134 项报告字段 mutation（host/model/fixture/config/
  memory/cases/summaries/analysis/limitations/parity/chunk-effect）、
  28 项 4B manifest mutation、封闭 schema 与尾部 JSON 拒绝、chunk
  effect 与 token parity 辅助函数；`go test ./tools/vlm_m38/...`、
  `go vet ./tools/vlm_m38/...`、`golangci-lint run ./tools/vlm_m38/...`
  通过（0 issues）。
- CI：在 Phase 37 冻结报告步骤之后、ORT multi-DLL matrix 之前新增
  Phase 38 步骤，锁定冻结报告 SHA；本地 4B manifest 存在时附加
  `-manifest` 与 `-expected-manifest-sha256 5d71b019…d782`；报告缺失时
  跳过，保持既有缺失资产容忍。
- 既有冻结哈希复核未变：4B manifest `5d71b019…d782`（14,984 B 未变）、
  2B manifest `671924b9…75188`、Phase 34 报告 `c1eb99ec…807cff`、
  Phase 35 报告 `671b352f…4306`、Phase 36 四份报告 SHA、Phase 37
  报告 `3a89650a…bcfd` 均保持原值。本阶段只新增 `tools/vlm_m38`、
  本文档、ADR 0039、`doc/adr/README.md` 行、`doc/todo.md` 注记与 CI
  步骤；**未触碰 `vision/vlm`、`vision/qwen3vl`、`vision/wevisone`、
  `tools/vlm_m1` 或 `tools/vlm_m5`**，因此冻结源码清单与既有
  manifest-bound 报告不受影响。

## 6. 下一阶段未实现任务

1. **4B 长上下文 prefill/显存根因定位与安全优化（最高优先级）**：本阶段
   补齐了 chunk 对照与多轮重复稳定性证据，但仍缺 ORT/CUDA profiler、
   显存 allocator 与内核级证据；需确认 6086→7586 tokens 跃升及 chunk
   相关代价的机理，实现并验证安全的 chunk/KV/workspace 策略。任何
   `vision/vlm` 或默认配置变更都会影响冻结源码清单/manifest-bound 报告，
   必须版本化 rollout 并复测 4586/6086/7586/8192 tokens；不能用
   `recommended_chunk_tokens_for_long_context=256` 宣称 8192 token 已可用
   （本报告已显示 7586/8189 在 chunk 256 仍需 97/135 s）。
2. **4B 完整性能基准与稳定性门禁**：分位数/尾延迟、长输出 decode、多图/
   多轮/视频、并发与多 engine 吞吐、进程级与整卡显存分布、CUDA graph
   capture、不同 resolution/batch、以及 `darwin-arm64`/`linux-x64`/
   CoreML 平台证据；当前只有单机单图 canonical + 2-token 短 decode。
3. **4B 量化变体精度门禁/采纳决策**：Phase 36 INT4/INT8 均未通过精度
   门禁且 INT8 CUDA `load_failed`；需校准/QAT/分层量化与新阈值版本及
   签署，不可在门禁前发布量化变体。
4. **CUDA 兼容 INT8 方案**：以静态 QDQ 替换 `quantize_dynamic` 产生的
   QOperator，补齐严格 CUDA EP 对拍、timing 与误差元件证据。
5. **4B 任务能力与质量评测**：4B 无 `mask_decoder` 与 `<OBJ>` token
   （`ObjTokenID=-1`），仅 `image_qa`；OCR、Counting/VQA、Referring、
   mask/segmentation 与人工标注质量评测缺数据集与签署。
6. **2B CUDA 量化复评（阻塞）**：Python ORT 无 CUDA provider 且 2B 源
   权重已清理；需恢复源权重并完成 GPU 全量 M6 golden/阈值重跑与
   manifest/graph-contract bump。
7. **混合 CUDA mask decoder 优化与官方 batch 语义**：Phase 31 实测单
   mask CPU 解码 18.18 s 占 segmentation 约 96.5%，
   `decoder_batch_size=16` 高分辨率 refine 约 3 GiB
   `[Q,24,2,1024,1024]` FP32；严格 CUDA-only 不可行，需要混合 CUDA
   设计与正式 batch 语义并重导出/重签报告。
8. **完整人工标注数据集与能力签署**：5000 图 COCO benchmark、官方
   mask AP/AR、80 类、OCR、Referring、Counting-points、VQA、Matting
   缺 GT/资产与签署。
9. **正式任务 API 与 manifest 全能力签署**：下一代制品需写 2B
   `vlm.safety`、把 `count_box` 纳入 `capabilities.tasks` 并重签所有
   manifest-bound 报告；4B 亦需在能力验证后走同版本化签署。
10. **评测工程化残留**：llama.cpp（缺 `llama-cli`/`*.gguf`）、R12 文档、
    更多 YOLO 变体；`groundingdino`/`groundedsam2`/`efficientsam3` 资产
    回归缺资产；Depth-Anything-3 真实 ONNX 回归受静态 518×518 限制；
    预处理 parity vs OpenCV 需系统 Python 3.10 + cv2。

## 7. 复现入口

```bash
export PATH="/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.9/bin:$PATH"
GOCACHE=E:/tmp-gocache go run ./tools/vlm_m38/qwen3vl4bchunksweep \
  -model-dir models/vlm/qwen3-vl-4b-onnx \
  -ort-lib E:/study-place/Davidche/2026/raven/lib/onnxruntime-win-x64-gpu_cuda12-1.32.0/lib/onnxruntime.dll \
  -out tools/vlm_m38/out/chunk-sweep-report-fp16.json

GOCACHE=E:/tmp-gocache go run ./tools/vlm_m38/qwen3vl4bchunksweepcheck \
  -report tools/vlm_m38/out/chunk-sweep-report-fp16.json \
  -expected-sha256 84b07c33bb0fd49fe256dbeb0dee61ce38ceaac6ce2d88c1a9a04e25b5fceccd \
  -manifest models/vlm/qwen3-vl-4b-onnx/manifest.json \
  -expected-manifest-sha256 5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782

GOCACHE=E:/tmp-gocache go test ./tools/vlm_m38/... -count=1
```

单 case 复现：`-case-chunk 128 -case-repeat 1500 -case-out C:/tmp/m38_child.json`。
运行期需在同一 bash 命令内导出 CUDA 12.9 `bin` 到 `PATH`，并显式传入
GPU 版 `onnxruntime.dll`；`vlm.DefaultConfig()` 不读取
`RAVEN_ORT_LIB_PATH`。
