# ADR 0039: Qwen3-VL-4B FP16 长上下文 chunk sweep 与多轮稳定性冻结证据

- **状态**：Accepted
- **日期**：2026-12-31
- **适用阶段**：Phase 38（落地 Phase 37 §3 补充诊断与 §6 第 1/2 项中“chunk 对照 + 多轮重复稳定性”部分）

## 背景

Phase 37 交付了 4B FP16 的 canonical 校验、32-token decode 与顺序请求
吞吐，以及 7 个默认 chunk 1024 长上下文点位；其非冻结补充诊断提示
`PrefillChunkTokens` 对 4586/6086 token 耗时影响巨大，但只做了单次
探针、没有多轮重复与进程级证据，也没有把 chunk 对照写进冻结报告。
Phase 37 §6 明确要求后续性能门禁增加多轮重复与分位数/抖动，并以
profiler 定位 4586/6086/7586/8192 token 的退化。

约束仍然成立：不得修改模型/ONNX/权重/manifest、Phase 1–37 冻结报告、
M6 golden/阈值、`tools/vlm_m1`；`vision/vlm` 等生产源码被
`02_hash_sources.py` 冻结清单引用，因此本阶段也**不改动 `vision/vlm`
或默认配置**，只新增独立的 `tools/vlm_m38` 证据工具与冻结报告。

## 决策

### 1. 新增独立 Phase 38 工具与冻结报告

- 生成器：`tools/vlm_m38/qwen3vl4bchunksweep/`（Go，live CUDA
  `require_gpu` 严格 EP；Windows 自带 `proc_windows.go` 通过 PSAPI
  `GetProcessMemoryInfo` 采样，非 Windows stub）。
- 纯 Go 校验器：`tools/vlm_m38/qwen3vl4bchunksweepcheck/`（封闭 schema、
  拒绝未知字段/尾部 JSON、summary 重算、manifest provenance 绑定）。
- 唯一冻结报告：`tools/vlm_m38/out/chunk-sweep-report-fp16.json`，
  68,298 B，SHA-256
  `84b07c33bb0fd49fe256dbeb0dee61ce38ceaac6ce2d88c1a9a04e25b5fceccd`，
  `generated_at=2026-12-31T09:02:20Z`。
- fixture 复用 canonical `small_96x64`（PNG SHA-256
  `c5d4fa12c6cbdd8d6b005c2d1cce889ff589decfe3979760a34de2c5106beb3e`，以
  `git add -f` 入库）；生成器以独立子进程逐 case 运行，子进程重新创建
  CUDA engine 并开启 manifest hash verification。
- 不改动 4B manifest（SHA-256 `5d71b019…d782`，`model_version=1.1.0`，
  `active_variant=fp16`）、2B manifest（`671924b9…75188`）、Phase
  34/35/36/37 冻结报告，亦不改动 `vision/` 生产代码。

### 2. 测量设计与冻结门禁

- **固定点位**：`sweep_chunk_tokens=[128,256,512,1024]` ×
  `sweep_repeats=[1500,2000]`（prompt 4586/6086 tokens）；固定 chunk 256
  的 `stability_repeats=[1000,1500,2000,2500,2701]`（prompt
  3086/4586/6086/7586/8189 tokens）；每点 3 次，共 39 个独立子进程 case，
  每次生成 2 个 greedy token（`max_new_tokens=2`）。
- **prompt 公式**：`strings.Repeat("benchmark context token ", repeat) +
  "What is in this image?"`，`prompt_tokens=86+3*repeat`，
  `prefill_chunks=ceil(prompt/chunk)`。
- **内存口径**：整卡 `nvidia-smi --query-gpu=memory.used --loop-ms=100`
  采样 100 ms（case 前 idle 994 MiB，case 后 300 ms settle 读 post-case）；
  进程级 PSAPI 峰值 working set/pagefile/page-fault 每 100 ms 采样；校验器
  强制 `idle <= peak <= total`、`post < peak`、MiB 换算与字节一致。
- **门禁**：所有 case pass；跨 chunk（同 repeat）与 stability 全 run 的
  token parity 必须恒等（39 case 输出均为 `[785,2168]`）；chunk 效应门
  要求 repeat 2000 处 `max median > 3 × min median`，
  `chunk_effect_observed=true`；生成器仅在门禁全部满足时写报告。
- **分析常量**：`recommended_chunk_tokens_for_long_context=256`、
  `production_default_chunk_tokens=1024`、
  `production_default_changed=false`、`root_cause_confirmed=false`、
  `max_prompt_tokens_tested=8189`。

### 3. 冻结结果与诚实披露

- **chunk 效应**：repeat 2000 / 6086 tokens 的中位 prefill 为
  chunk 128 5,675.0 ms、chunk 256 4,845.7 ms、chunk 512
  28,380.6 ms、chunk 1024 70,555.8 ms；chunk 1024 约为 chunk 256 的
  14.6 倍（jitter 0.0019–0.1532；repeat 2000 抖动低）。repeat 1500 存在
  明显顺序抖动（如 chunk 1024 run 1 80,593.6 ms，run 2/3 17,690.6 /
  18,210.1 ms，jitter 3.4543），报告如实记录。
- **稳定性**：chunk 256 在 3086/4586/6086/7586/8189 tokens 的中位
  prefill 分别为 1,713.0 / 2,997.8 / 4,847.0 / 97,107.6 /
  135,340.7 ms；6086→7586 出现约 20 倍跃升，且 3 次重复本身较稳
  （jitter 0.0085–0.0284）。同期 WS 峰值 969.0 → 1,381.8 → 1,475.6
  MiB，pagefile 峰值 12,297.1 → 13,005.8 → 13,053.2 MiB，page-fault
  峰值 346,727 → 461,641 → 488,962；整卡显存采样峰值最高 11,955 MiB
  （设备 12,282 MiB）。
- **不声称根因、不越界优化**：实验没有 ORT/CUDA profiler/allocator
  trace，无法在 WDDM 共享内存/pagefile 压力、workspace 分配回退与算子
  路径差异之间隔离单一机理，因此 `root_cause_confirmed=false`。本报告
  同时证明 chunk 256 不能消除 7586/8189 token 的长 prefill 代价：
  `recommended_chunk_tokens_for_long_context=256` 仅为等待版本化
  rollout 与 profiler 验证的调用方建议，生产默认仍为 1024。
- **限制**：8 条 limitations 完整写入 JSON（单机/单 fixture/非质量
  证据；2-token 短 decode、非尾延迟分位数；整卡 100 ms 采样与 PSAPI
  口径；无 profiler；chunk 512/1024 未测 7586/8189，精确 8190-token
  prompt 未测；不改生产代码/默认；不含量化/并发/多 engine/CUDA graph/
  多图；冻结制品未改）。

### 4. 校验器、测试与 CI

- 校验器支持 `-report`、`-expected-sha256`、`-manifest`、
  `-expected-manifest-sha256`；锁定 schema/method/host（Windows/amd64、
  RTX 4070 Ti、总显存区间）、model 身份、fixture 双哈希与 token、config、
  memory 口径、39 case 与 13 summary 全量公式（prompt/chunks/generated/
  token SHA/PSAPI MiB/summary 统计/显存与进程 envelope）、4 analysis
  门禁与 8 limitations 关键词。`-manifest` 绑定 4B manifest：18 文件
  白名单且禁止 `int4`/`int8`/`fp32`、Phase 34/35 报告摘要、`active_variant=fp16`、
  `graph_contract_version=3`、`m4-fp16-thresholds-v2`、decoder/decoder.data
  摘要。
- 测试：冻结报告 SHA 锁定、134 项报告字段 mutation、28 项 4B manifest
  mutation、封闭 schema/尾部 JSON 拒绝、chunk-effect/token-parity 辅助
  函数；`go test ./tools/vlm_m38/...`、`go vet`、`golangci-lint` 0 issues。
- CI 在 Phase 37 步骤之后、ORT multi-DLL matrix 之前新增 Phase 38 步骤，
  锁定报告 SHA；manifest 存在时附加 `-manifest` 与
  `-expected-manifest-sha256 5d71b019…d782`；报告缺失时 skip。

## 后果

- 4B FP16 的 chunk 对照与 chunk 256 多轮稳定性首次成为可复核冻结证据；
  确认 chunk 相关代价在 6086 tokens 上可复现（约 14.6 倍），并确认
  chunk 256 在 7586/8189 tokens 仍存在 97/135 s 级 prefill 跃升；后续
  任何 chunk 默认值或 `vision/vlm` 优化都必须版本化 rollout 并重验冻结
  源码清单/manifest-bound 报告。
- 未关闭 Phase 37 §6 的长上下文根因与优化项：下一步需 ORT/CUDA
  profiler、allocator/内核证据确认机理，再评估安全优化；完整性能门禁、
  4B 量化精度门禁、CUDA 兼容 INT8、任务质量评测、2B CUDA 量化复评、
  混合 mask decoder、人工标注数据集、API/manifest 全能力签署与评测
  工程化残留仍未实施（详见 `doc/vlm_phase38_qwen3vl_4b_chunk_sweep_report.md`
  §6）。
