# Phase 43 Qwen3-VL-4B FP16 稳定性、尾延迟与多分辨率观测报告

- **阶段**：Phase 43
- **日期**：2026-12-31
- **范围**：对已发布 Qwen3-VL-4B FP16 ONNX 运行时做纯观测性稳定性取证，不修改生产代码、模型制品、ONNX 图、权重、manifest、阈值或 Phase 1–42 冻结报告。
- **冻结报告**：`tools/vlm_m43/out/stability-report-fp16.json`
  - schema：`m43-qwen3vl-4b-fp16-stability-report-v1`
  - report_type：`vlm_m43_qwen3vl_4b_fp16_tail_latency_long_output_and_resolution_stability`
  - 字节数：36,551
  - SHA-256：`c2a5f0e760bed1c3a9fef4ed29f633531b60811416742c562c19e5f7a7e531df`
  - generated_at：`2026-12-31T15:21:46Z`
- **运行环境**：Windows x64（amd64）、Go 1.26.2、24 逻辑 CPU、NVIDIA GeForce RTX 4070 Ti（12,282 MiB，驱动 621.47）、ORT 1.32.0 CUDA12。
- **绑定基线**：已发布 4B manifest SHA-256 `5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782`（14,984 B，model_version `1.1.0`，`active_variant=fp16`），graph_contract_version `3`，thresholds `m4-fp16-thresholds-v2`。
- **校验器**：`tools/vlm_m43/qwen3vl4bstabilitycheck`（纯 Go，405 项 mutation，未知字段/尾部 JSON 拒绝，manifest 绑定拒绝未发布量化变体）。

## 1. 目标

Phase 37/39 的长上下文基准与冻结报告缺少：

1. canonical 16-token 短窗口的尾延迟分位数（warmup + repeated runs）；
2. 128-token 更长自回归输出在 CUDA/CPU 两侧的一致性；
3. 不同分辨率下的 CUDA/CPU token parity；
4. 同一 engine 上并发调用的真实行为声明（`opMu` 串行化）；
5. CUDA 期间的整卡显存包络观测。

本阶段以**零生产改动**的方式补齐上述观测证据，并输出 draft 证据门禁（未签署、未采纳）。动态 KV 容量 / 有效长度 attention 优化仍留作后续版本化 rollout 工作包，不在本阶段改动。

## 2. 实施内容

### 2.1 Runner

新增 `tools/vlm_m43/qwen3vl4bstability`（runner 自校验后再运行）：

- 启动即校验已发布 4B manifest SHA/字节数、canonical 夹具 raw RGB/PNG SHA、`checkExecution` 放置断言（CUDA：`require_gpu`、`strict_ep=true`、vision/decoder 在 CUDA、embed 在 CPU；CPU：`cpu_only` 且 `CUDAInitialized=false`、三图全 CPU）、ORT 版本、`ModelArtifactID` 绑定 `#manifest-sha256:<sha>`、variant `fp16` / activation `float16` / graph contract `3`。
- canonical 夹具：内嵌 `small_96x64.png`（Phase 34 fixture，18,564 B；raw RGB SHA `68610c15…b12bbc`，PNG SHA `c5d4fa12…6beb3e`），prompt `What is in this image?`，prompt tokens 86、image tokens 70、prefill chunks 1，冻结前缀 `[1986,2168,7952]`。
- 两个额外分辨率夹具：运行期确定性生成 `blocks_192x128_seed20261241`（prompt `Count the colored blocks.`）与 `stripes_320x240_seed20261242`（prompt `What colors do you see?`），并硬编码校验 raw/PNG SHA，不打入仓库。
- 依次执行 CUDA（strict EP）与 CPU 两个 provider：
  1. canonical 3-token greedy validation（校验冻结前缀与 usage metadata）；
  2. canonical 16-token greedy tail latency：1 warmup + 9 次重复，nearest-rank 计算 p50/p90/p99/min/max/mean，要求所有运行 token 相同且前缀保持；
  3. canonical 128-token greedy long output；
  4. 3 组分辨率 parity（96×64 / 192×128 / 320×240），每次 `max_new_tokens=3`；
  5. CUDA 同 engine 串行化探针：顺序 2 次 + 并发 2 goroutine，比较 wall time 并校验 token；
  6. 运行期间 `nvidia-smi --query-gpu=memory.used --loop-ms=100` 整卡显存轮询，记录 idle/峰值/CUDA 阶段后值。

### 2.2 判定与门禁

- 观测报告 `method` 明确标注 `observation_only_draft_evidence_gate`，不宣称性能验收或 SLO。
- draft 证据门禁 `m43-fp16-stability-evidence-gate-v1-draft` 共 14 项（顺序固定）：
  1. `canonical_validation_cuda` / `canonical_validation_cpu`
  2. `tail_latency_token_stability_cuda` / `tail_latency_token_stability_cpu`
  3. `tail_latency_summary_consistent_cuda` / `tail_latency_summary_consistent_cpu`
  4. `tail_latency_cross_provider_match`
  5. `long_output_cross_provider_exact`
  6. `resolution_cross_provider_exact`
  7. `resolution_valid_termination`
  8. `canonical_frozen_prefix_all_paths`
  9. `same_engine_serialization_probe`
  10. `gpu_memory_envelope`
  11. `coverage_gaps_declared`
- 门禁状态始终为：`draft=true`、`signed=false`、`adopted=false`、`partial_coverage=true`、`complete_performance_gate=false`、`recommended_for_adoption=false`、`recommendation_is_binding=false`、`adoption_status=not_adopted_observation_and_partial_coverage_pending_owner_review`。
- 固定阻断理由 3 条：draft 未签署且未绑定采纳/manifest 变更；覆盖缺口（CUDA Graph、batching、multi-image/multi-turn/video、真实并发/多 engine 吞吐、跨平台）；n=9 尾延迟样本不足以作生产 p95/p99 声明。

## 3. 结果

### 3.1 一致性

- 两 provider canonical validation 均精确匹配 `[1986,2168,7952]`，prompt=86 / image=70 / chunks=1。
- canonical 16-token tail：CUDA 与 CPU 的 9 次重复均与 warmup token 完全一致，且两侧序列完全相同；tail 序列 SHA-256 = `ce4b05440cb99b05a9a26ecbeaec42c95b9850d4ec183817f46fc619ff3d1193`（16 tokens，前 3 个为冻结前缀）。
- 128-token long output：CUDA 与 CPU 逐 token 完全一致，`matched_prefix=128`、`first_mismatch=-1`，token 序列 SHA-256 = `4a5e7ece195b39283f8d276f145258ec205cc6039a41c460639e26ca4042db58`，均以 `max_new_tokens` 满长结束并保持冻结前缀。
- 3 组分辨率 parity：CUDA/CPU 三组均完全一致，全部生成 3 token / `max_new_tokens`：
  - `small_96x64`：`[1986,2168,7952]`，SHA `4d15e9e5…e7339`（prompt 86 / image 70 / chunks 1）
  - `blocks_192x128_seed20261241`：`[3862,525,3070]`，SHA `8bab5fe8823b31f22ae65b352d5662f55a8abe8db2a26aff9fcaba46eff79407`（prompt 85 / image 70 / chunks 1）
  - `stripes_320x240_seed20261242`：`[28715,389,279]`，SHA `748bc894019b4b1c08886916347c0f0851902bc29ba4cf8d06c5c0ba2e9aef5a`（prompt 96 / image 80 / chunks 1）
- 同 engine CUDA 串行化探针：两个并发调用 token 均为冻结前缀；顺序 wall 0.271590 s，并发 wall 0.269364 s，比值 `0.991804`（>=0.5），判定为 `serialized_by_same_engine_lock=true`。该探针仅说明同 engine 调用被 `opMu` 串行化，不构成并发吞吐声明。

### 3.2 延迟与显存（单机观察，非基准/SLO）

| 指标 | CUDA（RTX 4070 Ti） | CPU |
| --- | --- | --- |
| session init | 10.660294 s | 32.479067 s |
| validation wall / prefill / decode / TPS | 0.203561 s / 77.7832 ms / 70.3537 ms / 42.641681 | 10.682505 s / 6093.2548 ms / 2232.8457 ms / 1.343577 |
| tail wall p50 / p90 / p99 / min / max (ms) | 579.3612 / 587.0789 / 587.0789 / 570.1111 / 587.0789 | 24631.2190 / 25864.2716 / 25864.2716 / 24476.5686 / 25864.2716 |
| tail prefill p50 (ms) | 50.3695 | 5950.1314 |
| tail decode p50 / p90 / max (ms) | 508.0890 / 514.1149 / 514.1149 | 16697.4384 / 17911.3449 / 17911.3449 |
| tail decode TPS p50 / p90 / min | 31.490546 / 32.012991 / 31.121448 | 0.958231 / 0.963077 / 0.893289 |
| 128-token long wall / prefill / decode / TPS | 4.395305 s / 56.5331 ms / 4315.8669 ms / 29.658005 | 152.408966 s / 5983.7668 ms / 144464.6227 ms / 0.886030 |
| resolution walls (96×64 / 192×128 / 320×240) | 0.135134 / 0.144564 / 0.140862 s | 10.166931 / 10.067653 / 10.864175 s |

- 整卡显存（`nvidia-smi` 100 ms 轮询）：idle 965 MiB，CUDA 阶段采样峰值 9,958 MiB，CUDA 阶段后 1,148 MiB；设备总量 12,282 MiB。
- 门禁结果：14/14 通过，但 `draft=true`、`signed=false`、`adopted=false`、`partial_coverage=true`、`recommended_for_adoption=false`、`recommendation_is_binding=false`。

## 4. 冻结与不变性

- 新增冻结报告与工具：
  - `tools/vlm_m43/qwen3vl4bstability/main.go` + embedded `fixtures/small_96x64.png`
  - `tools/vlm_m43/qwen3vl4bstabilitycheck/main.go` + `main_test.go`
  - `tools/vlm_m43/out/stability-report-fp16.json`
- 校验器独立复核：报告 SHA、字节数、schema/method/host/model/fixture 元数据、provider execution/validation/tail/long/resolution 元数据与 token SHA、nearest-rank 分位数、TPS 一致性、cross-provider 与 resolution summary 重算、串行化 ratio 重算、8 项 coverage 缺口、14 项 gate criteria 逐项 DeepEqual、9 条 limitations、manifest 绑定（model_version / fp16 graph / Phase 34、35 报告摘要 / 拒绝未发布量化文件与变体）。
- 未改动：4B manifest `5d71b019…d782`、2B manifest `671924b9…75188`、Phase 34 报告 `c1eb99ec…bd807cff`、Phase 35 报告 `671b352f…e4306`、Phase 42 报告 `74e58f75…2103`、Phase 1–42 其余冻结报告/源码清单、ONNX 图/权重、M6 golden、阈值、`vision/` 生产代码、`tools/vlm_m1`。`production_code_changed=false`、`model_artifacts_changed=false`、`thresholds_changed=false`。

## 5. 限制与未覆盖项

- 单机 Windows x64 / RTX 4070 Ti 12 GiB / 单进程 / 冷 session 观察；greedy temperature=0。
- n=9 时 nearest-rank p90/p99 等于最大值，且无统计显著性检验；不能作为生产 p95/p99 声明或性能验收。
- 显存为整卡 100 ms 轮询，可能漏掉亚 100 ms 尖峰且包含其他设备占用。
- 并发仅覆盖同 engine CUDA 两调用 `opMu` 串行化；未测真实并发/多 engine 吞吐、batching、CUDA Graph capture、请求流水线。
- 分辨率仅 3 个单图夹具（96×64 / 192×128 / 320×240）与 3-token parity；未覆盖多图、多轮、视频、长上下文 8190-token prompt、更多 batch size。
- 无跨平台证据（darwin-arm64 / linux-x64 / CoreML / CUDA13 未测量）。
- 长输出仅单 fixture 单次 128-token greedy，不是任务质量、多 prompt 或真实数据集评测。

## 6. 后续

1. 4B 安全 KV 优化与版本化 rollout（动态 KV 容量 / 有效长度 attention；8190-token 精确 prompt 与 chunk 512/1024 复测；任何 `vision/vlm` 或默认值变更须版本化并重签 manifest-bound 报告）。
2. 4B 量化变体正式门禁签署/采纳决策（gate v2 draft → owner 签署 + 扩 fixture/数百至上千 token 自回归/多图多轮/任务质量/真实数据集）。
3. 4B 跨平台与更高覆盖性能证据（跨平台、CUDA Graph、批处理、多 engine 并发吞吐、视频、多图/多轮）。
4. 4B 任务能力与质量评测（OCR/Counting/VQA/Referring/mask；当前仅 `image_qa`、无 `mask_decoder`、`ObjTokenID=-1`）。
5. 2B CUDA 量化复评（阻塞：源目录缺 `model.safetensors`）；混合 CUDA mask decoder 与官方 `decoder_batch_size=16` batch 语义。
6. 完整人工标注数据集与能力签署；正式任务 API 与 manifest 全能力签署；评测工程化残留；兄弟仓库 raven-go `MaskThreshold` 迁移改动未提交。
