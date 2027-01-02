# ADR 0060: VLM 并发/取消/恢复取证（Qwen3-VL-4B fp16 单 engine 4 并发、取消三态与恢复、18/18 门禁、纯诊断未采纳）

- **状态**：Accepted
- **日期**：2027-01-02
- **适用阶段**：Phase 59（对已发布 Qwen3-VL-4B fp16 contract-v3 制品执行单 engine 并发、取消与恢复诊断；不修改生产代码、已发布制品、manifest、阈值与 Phase 1–58 冻结报告）

## 背景

1. Phase 56 已在 WeVisOne-VL-2B 上验证同 engine 4 并发经 `opMu` 串行与双 engine 并发；Phase 58 已冻结 2B/4B 顺序 100 次长跑稳定性。但 4B 侧仍缺**并发下输出确定性 + 串行性包络、取消语义（pre-cancel / mid-decode / queued-cancel）与取消后恢复**的冻结证据。
2. Phase 59 以纯诊断方式补齐：Qwen3-VL-4B fp16 单 engine 上建立 5 个 fixture 的 baseline matrix（各 2 repeat）、10 次顺序 long-tail、同 fixture 4 goroutine 并发、mixed fixture 4 goroutine 并发、三种取消路径与 post-cancel recovery；全程 100 ms 整机 `nvidia-smi` 采样。
3. 约束：`production_code_changed=false`、`adoption_status="diagnostic_evidence_only_not_adopted"`、`recommended/adopted/published_artifact_modified=false`；仅新增 `tools/vlm_m59/`；冻结报告由 runner 直接写出、禁止手改 JSON；`vision/vlm/**` 零改动；published 4B/2B manifest 保持 contract v3 与既有哈希；历史 m5/m6 source manifest 与 Phase 1–58 冻结报告保持不变。

## 决策

### 1. 工作负载与采集口径（`tools/vlm_m59/concurrent/`）

- 环境：`windows/amd64`、Go 1.26.2、24 logical CPUs、NVIDIA GeForce RTX 4070 Ti 12,282 MiB、driver 621.47、ONNX Runtime 1.32.0、CUDA 12.9、`vlm.ExecutionRequireGPU` strict CUDA EP、`Variant="fp16"`、`PrefillChunkTokens=1024`、`MaxTextLen=8192`、system prompt 空、`SkipFileHashVerify=false`。
- 制品绑定：4B `models/vlm/qwen3-vl-4b-onnx`（manifest `5d71b019…d782` / 14,984 B，published/runtime `active_variant=fp16`，contract v3；vision `e7a53c23…073e`/936,915 B，embed `12f74280…c7ea`/757 B，decoder `fbeaa4a7…636e`/765,660 B；data 829,947,904 / 777,912,320 / 8,044,544,000 B；weights `0b6fede7…3209`）。manifest `vlm.graph_contract_version` 为 JSON number，报告以字符串 `"3"` 记录。
- fixtures（5 个，均逐位绑定路径/SHA/字节/尺寸/参数/期望输出）：
  - `small_96x64`：`tools/vlm_m39/qwen3vl4bprofile/fixtures/small_96x64.png`（18,564 B / `c5d4fa12…eb3e`，96×64），prompt 86（image 70）、生成 16、`max_new_tokens`、1 chunk；token SHA `ce4b0544…1193`、text SHA `ee83766c…0412`。
  - `square_384x384`：`tools/vlm_m1/fixtures/images/square_1to1_1obj.png`（1,381 B / `1eac5098…a3ff`，384×384），prompt 160（144）、16 tokens、`max_new_tokens`；token SHA `970b4071…1a78`、text SHA `911bf6e6…eebe`。
  - `wide_640x320`：`wide_2obj_640x320.png`（2,294 B / `d8be0c05…8747`，640×320），prompt 216（200）、16 tokens；token SHA `70defaa7…f152`、text SHA `be5c9f11…2954`。
  - `multi_480x480`：`multi_5obj_480x480.png`（3,409 B / `4178b172…33b6`，480×480），prompt 241（225）、16 tokens；token SHA `5c0e113e…1067`、text SHA `49704baa…b18b`。
  - `text_only_ok`：无图，prompt `"Reply with the single word OK."`、max_new 4、temperature 0；prompt 15（image 0）、生成 2、`stop`；token SHA `4041f155…1c7c`、text SHA `603d1bfe…96ca`。
- 采集与探针：整机 `nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits` 每 100 ms 采样；每阶段记录 GPU 快照（idle/after-load/after-baseline/after-longtail/after-same/after-mixed/after-cancellation/post-destroy）；`peak_mib = max(sampled_peak, idle_before, after_load, after_baseline_matrix, after_longtail, after_same_concurrency, after_mixed_concurrency, after_cancellation, post_destroy)`。
- 串行性口径：同 fixture 串行参考 = `4 × baselineMatrix[small_96x64].MeanLatencyMS`；mixed 串行参考 = `Σ baselineMatrix[mixed fixtures].MeanLatencyMS`；`wall_over_serial = round6(wall/serial_reference)`；判定带 `[0.5, 3.0]`（同 engine `opMu` 串行，不以加速为预期）。
- 取消口径：`pre_cancel` 使用已取消 context；`mid_decode` 在 300 ms `AfterFunc` 取消，`MaxNewTokens=64`；`queued_cancel` 先在 active 请求（`MaxNewTokens=64`）执行中等待 200 ms，再发起已取消请求，验证 active 完整完成且 queued 不执行推理；最后执行同 `small_96x64` recovery 请求并与基线逐位一致。

### 2. 冻结实测结果（18/18 门禁通过）

- **baseline matrix**：5 fixture × 2 repeat 全部 exact（10/10），warmup 1/1 exact；mean latency：small `617.236`、square `624.512`、wide `654.5445`、multi `663.015`、text_only `85.4565 ms`。
- **long-tail**：10/10 exact（small 16 tokens / `max_new_tokens`）；min `602.434` / p50 `610.379` / p90 `619.438` / p95 `620.011` / p99 `620.011` / max `620.011 ms`，mean `611.5064`，total `6115.064 ms`，**p95/p50 = 1.015780**（阈值 3.0），decode tok/s mean `29.765029`。
- **same-fixture 4-way 并发**：4/4 exact；wall `2449.292 ms`，serial ref `2468.944 ms`，**wall/serial = 0.992040**（带内）；单请求延迟 `614.466 / 1230.045 / 2449.292 / 1837.630 ms`。
- **mixed-fixture 4-way 并发**（small/wide/multi/text_only）：4/4 exact；wall `2024.360 ms`，serial ref `2020.252 ms`，**wall/serial = 1.002033**（带内）；单请求延迟 `693.321 / 1354.387 / 2024.360 / 79.338 ms`。
- **取消与恢复**：
  - `pre_cancel`：`finish_reason=cancelled`、prompt 86 / image 70 / generated 0 / chunks 0、`token_ids_sha256=4f53cda1…b945`（空切片 `[]` 口径）、`text_sha256=e3b0c442…b855`、latency `1.642 ms`（≤1000）。
  - `mid_decode`：`finish_reason=cancelled`、chunks 1、generated **6**（`0<6<64`，生成 token 为 `small_96x64` 基线前缀）、latency `306.695 ms`（≤1500）。
  - `queued_cancel`：active `finish_reason=max_new_tokens`、generated 64（≤64）、latency `2312.363 ms`；queued `finish_reason=cancelled`、generated 0、chunks 0、latency `2112.990 ms`（≥300）；`queued_cancel_done_at_ms=2313.448` 满足 `+50 ms ≥ active_done_at_ms=2312.363` 与 `≥200 ms`；active 未被破坏。
  - `recovery`：`small_96x64` 16 tokens / `max_new_tokens`，token SHA `ce4b0544…1193`、text SHA `ee83766c…0412`，与基线一致。
- **GPU 与初始化**：init `10439.092 ms`、destroy `187.260 ms`；idle `715` → after-load `9530` → baseline/local 稳定 `10034` → post-destroy `900 MiB`；samples `316`、sampled/peak **`10102 MiB`**（12,282 内，headroom `2180 MiB`）；post-destroy residual **`185 MiB`**（≤512，较 after-load 释放 `8630 MiB`）；`sampler_error=""`、`destroy_error=""`。
- **执行配置**：`policy=require_gpu / provider=cuda / ort_reported_version=1.32.0 / cuda_initialized=true / strict_ep=true / vision=cuda / embed=cpu / decoder=cuda / mask="" / mask_decode_chunk_size=0 / fallback_reason="" / variant=fp16 / activation_dtype=float16 / graph_contract_version=3`。
- **结论**：published 4B fp16 contract-v3 单 engine 在 10/10 baseline + 10/10 long-tail 下输出逐位确定性；同 engine 4 并发保持串行（wall/serial 0.992040/1.002033），输出仍全部 exact；三种取消路径语义成立且不破坏恢复请求；GPU 峰值 10,102/12,282 MiB、Destroy 后残留 185 MiB。证据仅诊断，不改变生产默认或已发布制品。

### 3. 门禁与检查（18 门禁，全部通过）

- 18 门禁固定顺序：`host_and_gpu_probe`、`artifact_binding_4b`、`fixtures_binding`、`execution_strict_cuda_4b`、`baseline_matrix_exact`、`longtail_10_exact`、`latency_p95_bounded`、`same_fixture_concurrency_exact`、`same_fixture_serialized`、`mixed_fixture_concurrency_exact`、`mixed_fixture_serialized`、`pre_cancel_no_inference`、`mid_decode_cancel_terminates`、`queued_cancel_preserves_active`、`post_cancel_recovery_exact`、`gpu_peak_within_device`、`gpu_destroy_releases`、`production_code_unchanged`；**18/18 passed，`gate_all_passed=true`**。
- 阈值口径显式记录：串行带 `[0.5, 3.0]`、`latencyP95P50 ≤ 3.0`、mid-cancel latency ≤1500 ms、pre-cancel latency ≤1000 ms、queued cancel wait ≥300 ms 且 queued done +50 ms ≥ active done 且 queued done ≥200 ms、GPU 峰值 ≤12,282 MiB、post-destroy residual ≤512 MiB（`post_destroy - idle_before`）且释放 ≥1024 MiB；均为诊断包络，不是生产 SLA；跨期注意 Phase 59 使用 `SkipFileHashVerify=false`（Phase 43/56 baseline 为 true）。
- **诚实记录**：实现期间修复了 `Host.ORTVersion` 为空（从 `Execution.ORTReportedVersion` 回填）、空 token 序列 `json.Marshal(nil)` 产生 `null` 导致 `pre_cancel`/`queued_cancel` 哈希不符（改为非 nil 空切片 `[]`）、fixture 期望 token 序列/哈希与 `InitMS` 字段等问题；冻结报告由 runner 整轮重跑直接写出，未手改 JSON。
- 冻结报告：`tools/vlm_m59/out/phase59_qwen3vl_4b_concurrency_cancellation.json`，**49,252 B / SHA-256 `d61652a5b96c03899940bc7f132b856fcf3236ce7320201e292a5de97435c8e1`**，`generated_at=2027-01-02T03:03:24Z`，schema `m59-qwen3vl-4b-concurrency-cancellation-v1`、report_type `vlm_m59_qwen3vl_4b_concurrency_cancellation`、runner_prefix `vlm59concurrent:`。
- 源码清单：`tools/vlm_m59/02_hash_sources.py` 生成 `tools/vlm_m59/out/phase59_source_manifest.txt`（schema `phase59-qwen3vl-4b-concurrency-cancellation-source-manifest-v1`、roots `vision/vlm,tools/vlm_m59`（绑定 `vision/vlm` 零改动）、suffixes `.go,.py`、排除自引用 `concurrentcheck`）：**79 文件 / 25,659 行**，**7,839 B / SHA-256 `8d1a0d7425c6642902f61c1609de6e47de36a404cc126b9b1a11f68041848924`**，aggregate **`fc7a5df07d72841a5c28fd21d4608af967ce3395121c50946325c518409fe722`**；`02_hash_sources.py` SHA-256 `43d1c6945fced092617d82f58c5b57a87972d468fe2307a452b0f06cf4bae32a`。
- 纯 Go checker：`tools/vlm_m59/concurrentcheck`（无 CGO / 无 Python/onnxruntime/ORT DLL/GPU 依赖，fatal prefix `vlm59concurrentcheck:`），严格 `DisallowUnknownFields` + 拒绝尾随 JSON + CR/字节长度/结尾 LF/SHA 校验；校验 top-level identity/time/host/gpu 元数据、4B artifact、5 fixtures、probe_config、执行字段、`init_ms`、warmup/baseline matrix（每 repeat 精确输出与均值）、long-tail 调用与派生延迟统计（含 p95/p50 阈值）、same/mixed 并发（call 精确输出、串行参考公式、wall/serial 舍入与带）、取消三态/恢复、GPU 峰值公式/采样/destroy 残余、decision 标志/结论文本/10 条 limitations、18 门禁精确 ID/顺序/passed/detail/counts；校验 source manifest（头/条目数/严格排序/POSIX/roots/suffix/自引用/aggregate/逐文件哈希/行数）；支持 `-report/-expected-sha256/-source-manifest/-repo-root/-manifest/-manifest-2b`（published 4B/2B manifest 绑定）。`main_test.go` 覆盖冻结报告/字节/严格解码拒绝、63 项报告语义 mutation、3 项 source manifest 字节篡改、12 项 source manifest 语义篡改、4B model manifest 篡改与 2B model manifest 篡改。`golangci-lint run ./tools/vlm_m59/...` 0 issues，`go vet` 与 scoped `go test` 通过。
- CI 在 Phase 58 段后、ORT multi-DLL matrix 段前新增 Phase 59 条件步骤：报告缺失 skip；存在时绑定冻结 SHA、source manifest、`-repo-root .`，本地 4B/2B manifest 存在时分别条件追加 `-manifest` / `-manifest-2b`。
- `.golangci.yml` 未新增 Phase 59 豁免。

## 后果

- 正面：首次冻结 published Qwen3-VL-4B fp16 contract-v3 单 engine 的并发/取消/恢复证据：baseline 10/10 + long-tail 10/10 exact、same/mixed 4 并发 8/8 exact 且 wall/serial 0.992040/1.002033、三种取消语义成立、恢复请求逐位一致、GPU 峰值 10,102/12,282 MiB、Destroy 残余 185 MiB；`production_code_changed=false`。
- 负面/边界：单主机单 GPU 单制品（Windows x64 / RTX 4070 Ti 12 GiB / ORT 1.32.0 / CUDA 12.9）；`nvidia-smi` 100 ms 整机采样非进程归因且包含桌面后台占用；同 engine 并发经 `opMu` 串行，不是并行吞吐证明；queued cancellation 必须等待 active 释放 `opMu`，mid-decode 取消时点依赖桌面调度；仅 single-engine、无 batching/CUDA Graph/多 engine/多轮/视频/mask decoder/CPU-only/contract v4/量化变体；延迟/串行带为简单稳定性阈值而非生产 SLA。10 条 limitations 全文见报告。
- 未改变：`vision/vlm/**` 生产代码零改动；`vision/wevisone`、`vision/qwen3vl`、`vision/vlm/eval`、`ort`、`vendor/`、`models/`、tokenizer、M6 golden、阈值、Phase 1–58 冻结报告与历史 m5/m6 源码清单均未改；published 2B/4B manifest 仍 contract v3，候选 v4 仍在仓库外未发布；`MaskThreshold` 迁移与 `min_pixels` 统一仍需用户决策。
