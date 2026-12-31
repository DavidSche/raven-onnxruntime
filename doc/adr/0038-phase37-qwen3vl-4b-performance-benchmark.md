# ADR 0038: Qwen3-VL-4B FP16 长上下文/显存/吞吐基准与冻结报告门禁

- **状态**：Accepted
- **日期**：2026-12-31
- **适用阶段**：Phase 37（落地 Phase 35 §4 / Phase 36 §6 中“4B 完整性能基准”的第一部分：长上下文 prefill 缩放、顺序请求/decode 吞吐、整卡显存峰值）

## 背景

Phase 35 已交付 Qwen3-VL-4B-Instruct FP16 ONNX 制品的 CPU/CUDA 严格 EP
对拍与单 fixture 3-token timing；Phase 36 完成了 decoder-only INT4/INT8
量化候选评估（均未采纳）。两者都未回答：

1. 4B FP16 在长 prompt 下的 prefill 扩展性与峰值显存；
2. 32-token greedy decode 与顺序 3-token 请求吞吐；
3. 长上下文点位是否会出现接近 12 GiB 显存上限的退化，以及需要怎样的
   冻结证据/复现门禁。

设计文档与既有阶段要求：所有性能结论必须可复核、不得夸大评测规模，
不得修改已发布的 4B manifest / ONNX / 权重、Phase 34/35/36 冻结报告、
2B manifest、M6 golden/阈值；新增证据使用独立工具目录与独立 JSON
报告，并由纯 Go 校验器/CI 锁定 SHA 与 provenance。`vision/` 生产代码
被冻结源码清单引用，本阶段不改动 `vision/vlm` / `vision/qwen3vl`。

## 决策

### 1. 新增独立 Phase 37 工具与冻结报告

- 基准 runner：`tools/vlm_m37/qwen3vl4bbench/`（Go，live CUDA/CPU）。
- 纯 Go 校验器：`tools/vlm_m37/qwen3vl4bbenchcheck/`（封闭 schema、
  拒绝未知字段与尾部 JSON、mutation 测试、manifest 绑定）。
- 唯一冻结报告：`tools/vlm_m37/out/benchmark-report-fp16.json`，
  17,476 B，SHA-256
  `3a89650a0c73a30cbfeea775554607ac25a020c8743649b983dc7fd1fc3cbcfd`；
  `generated_at=2026-12-31T08:10:39Z`。
- fixture：复用 canonical `small_96x64`（PNG SHA-256
  `c5d4fa12c6cbdd8d6b005c2d1cce889ff589decfe3979760a34de2c5106beb3e`），
  以 `git add -f` 强制入库（仓库 `.gitignore` 忽略 `fixtures/`）。
- 不改动 `models/vlm/qwen3-vl-4b-onnx/manifest.json`（SHA-256
  `5d71b019…d782`，`model_version=1.1.0`，`active_variant=fp16`）及任何
  模型/ONNX/权重；不改动 2B manifest（SHA-256 `671924b9…75188`）、
  Phase 34/35/36 冻结报告；不触碰 `vision/` 生产代码，因此
  `02_hash_sources.py` 冻结源码清单保持有效。

### 2. 测量口径

- **长上下文**：prompt 为 `strings.Repeat("benchmark context token ", repeat)
  + "What is in this image?"`，7 个固定点位
  `repeat={0,100,400,700,1000,1500,2000}`，对应 prompt 长度
  `86+3*repeat` = 86/386/1286/2186/3086/4586/6086 tokens，chunks 按
  `ceil(prompt/1024)` = 1/1/2/3/4/5/6。每个点位启动**独立子进程**、
  重新创建 CUDA provider engine 并做 manifest hash verification，
  生成 2 个 greedy token（只测 prefill 缩放），在子进程前后做
  `nvidia-smi` 整卡显存采样。
- **显存**：`nvidia-smi --query-gpu=memory.used --loop-ms=100` 采样
  （100 ms 间隔），报告记录整卡采样峰值、点位前 idle、点位后 300 ms
  settle 后的 post-case 值；不是进程 allocator 峰值。校验器强制
  `idle <= peak <= total` 且 `post < peak`。
- **canonical 校验与吞吐**：每个 provider 在独立进程内创建一个 engine
  （CUDA `require_gpu` 严格 EP、`CUDAInitialized=true`、`StrictEP=true`、
  vision/decoder=cuda、embed=cpu、`fallback_reason=""`；CPU `cpu_only`、
  `CUDAInitialized=false`、`StrictEP=false`、全 cpu），均开启 manifest
  hash verification。先做冻结 canonical 3 步校验（必须精确等于
  `[1986,2168,7952]`，PromptTokens=86、ImageTokens=70、
  PrefillChunks=1、FinishReason=`max_new_tokens`），再做 32-token
  greedy decode，最后做 5 次 canonical 3-token 顺序请求吞吐；任一断言
  失败不写报告。
- **并发**：`vlm.Engine.Generate` 通过 `opMu` 串行化，且 4B session 在
  12 GiB 卡上不适合多 engine 并发；报告显式记录
  `concurrency={supported:false, measured:false, reason:...}`，
  不把顺序请求吞吐包装成并发吞吐。
- **跨 provider parity**：`cross_provider.validation_tokens_match`
  必须为 true 并作为 parity 门；`decode_tokens_match` 如实记录 32-token
  一致性（本次为 true），不作为本阶段额外门禁。
- **结果**：CUDA/CPU validation exact 均 true；32-token greedy 序列一致；
  顺序请求吞吐 CUDA 7.173467 req/s（21.520400 token/s）、CPU
  0.102746 req/s（0.308238 token/s）；decode 吞吐 CUDA
  29.483580 token/s、CPU 0.979514 token/s。长上下文默认 chunk 1024
  的 prefill 从 86 token 57.5 ms 增长到 6086 token 55,276.3 ms；峰值
  整卡显存从 9,226 MiB 增长到 11,958 MiB（设备总量 12,282 MiB），
  repeat 1500/2000 出现显著超线性退化；post-case 回落到 305–307 MiB。

### 3. 校验器、测试与 CI 门禁

- `qwen3vl4bbenchcheck` 支持 `-report`、`-expected-sha256`、
  `-manifest`、`-expected-manifest-sha256`；锁定冻结报告 SHA、schema、
  method、host（Windows/amd64、RTX 4070 Ti、总显存区间）、model
  manifest 身份、fixture 双哈希与 token、CUDA/CPU placement 与 timing
  公式、32-token decode 公式、5 次请求吞吐重算、7 个长上下文点位的
  prompt/chunks/token/timing/显存 envelope、concurrency 不支持声明与
  7 条 limitations 关键词；manifest 绑定还校验 18 文件列表不含
  `int4`/`int8`/`fp32`、Phase 34/35 报告摘要与 FP16 decoder 哈希。
- 测试锁定冻结报告 SHA，加入约 180 项报告字段 mutation（host/model/
  fixture/execution/validation/decode/requests/long_context/memory/
  concurrency/cross_provider/limitations）、封闭 schema/尾部 JSON、
  CLI 选项与 17 项 4B manifest mutation。
- CI 在 Phase 36 步骤之后新增 Phase 37 步骤：锁定报告 SHA；本地 4B
  manifest 存在时附加 `-manifest` 与 manifest SHA 门禁；报告缺失时
  skip，保持与既有阶段一致的缺失资产容忍。

### 4. 根因不声称、优化不越界（诚实性原则）

- 报告只把冻结测量事实与 7 条 limitations 写入 JSON；超线性退化的
  根因没有 ORT/CUDA profiler 与 allocator 级证据，不声称单一机制已
  证实。`vision/vlm` 默认 `PrefillChunkTokens=1024` 不修改，避免破坏
  冻结源码清单及既有 manifest-bound 报告。
- Phase 37 补充诊断（临时探针，不在仓库内，未写入冻结 JSON）显示
  `PrefillChunkTokens` 对耗时影响极大：prompt 4586 tokens 时 chunk
  512 约 2.8–3.1 s、默认 1024 约 13–16 s、chunk 2048 约 102.4 s；
  prompt 6086 tokens 时 chunk 256 约 5.3 s（两次一致）、chunk 128
  约 6.2 s、chunk 512 约 60.8 s、默认 1024 约 55.3 s；各设置下
  2-token greedy 输出一致。该现象与“chunk 相关临时 workspace/arena
  在剩余显存不足时触发换页或分配回退”的假设一致，但仍是单机探针，
  不能据此直接改默认配置；写入报告 §3 作为下一阶段优化线索。
- Phase 37 阶段开发期还观测到同参数抖动（如 reps=900 约 1.327 s 与
  10.478 s 两种结果），报告采用独立子进程 + 固定顺序单次采样并披露
  该事实；后续性能门禁必须增加多轮重复与分位数/显存分布。

## 后果

- 4B FP16 的 canonical 校验、CUDA/CPU decode 与顺序请求吞吐，以及
  86–6086 token 的 prefill/显存曲线首次成为可复核的冻结证据；后续
  性能工作有明确基线，且不会被“仅 3 步单 fixture”误当成完整基准。
- 明确暴露 4B 长上下文当前不可宣称 8192 token 可用：6086 token
  默认 chunk 峰值已接近 12 GiB 上限，prefill 约 55 s，且开发期存在
  抖动；任何性能优化或默认 chunk 变更必须作为后续阶段重新评估并对
  受影响报告/清单做版本化处理。
- 后续未实现项：长上下文根因 profiling 与安全优化、多轮重复稳定性
  门禁、7586/8192 token 与更大显存设备、长输出 decode、多图/多轮/
  视频、并发/多 engine、CUDA graph、量化 CUDA 兼容与精度门禁、2B
  CUDA 量化复评、4B 任务质量评测/签署、数据集/API/manifest 全能力
  签署及评测工程化残留（详见 `doc/vlm_phase37_qwen3vl_4b_perf_report.md`
  §6）。
