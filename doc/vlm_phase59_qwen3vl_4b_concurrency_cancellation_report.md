# Phase 59 报告：VLM 并发/取消/恢复取证（Qwen3-VL-4B fp16 单 engine、18/18 门禁、纯诊断未采纳）

- **日期**：2027-01-02
- **范围**：对已发布 Qwen3-VL-4B fp16 contract-v3 ONNX 制品执行单 engine 并发/取消/恢复诊断：5 fixture baseline matrix（各 2 repeat）+ 10 次顺序 long-tail + 同 fixture 4 并发 + mixed fixture 4 并发 + pre-cancel / mid-decode cancel / queued-cancel / recovery；全程 100 ms 整机 `nvidia-smi memory.used` 采样；建立冻结报告、source manifest、纯 Go checker、ADR 0060 与 CI 校验。
- **结论（纯诊断、未改生产）**：`production_code_changed=false`、`adoption_status=diagnostic_evidence_only_not_adopted`、`recommended/adopted/published_artifact_modified=false`；**18/18 门禁通过、`gate_all_passed=true`**。baseline 10/10 + long-tail 10/10 exact；same/mixed 4 并发各 4/4 exact，wall/serial **0.992040/1.002033**；三种取消语义成立且恢复请求逐位一致；GPU 峰值 **10,102/12,282 MiB**、Destroy 后残余 **185 MiB**。证据仅诊断。

## 1. 总体结果

- 环境：`windows/amd64`、Go 1.26.2、24 logical CPUs、NVIDIA GeForce RTX 4070 Ti 12,282 MiB、driver 621.47、ONNX Runtime 1.32.0、CUDA 12.9、`require_gpu` strict CUDA EP、`Variant=fp16`、`PrefillChunkTokens=1024`、`MaxTextLen=8192`、system prompt 空、`SkipFileHashVerify=false`。
- 制品绑定：`models/vlm/qwen3-vl-4b-onnx/manifest.json`（`5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782`，14,984 B，contract v3，published/runtime `active_variant=fp16`）；weights `0b6fede7…3209`；vision `e7a53c23…073e`/936,915 B，embed `12f74280…c7ea`/757 B，decoder `fbeaa4a7…636e`/765,660 B；data 829,947,904 / 777,912,320 / 8,044,544,000 B。
- fixture 绑定与期望输出（temperature 0、system prompt 空、`MaxTextLen=8192`、`PrefillChunkTokens=1024`）：

| fixture | 来源 | 字节 / SHA-256 | 尺寸 | prompt（image） | 生成 / finish | token SHA / text SHA |
| --- | --- | --- | --- | ---: | --- | --- |
| `small_96x64` | `tools/vlm_m39/qwen3vl4bprofile/fixtures/small_96x64.png` | 18,564 B / `c5d4fa12…eb3e` | 96×64 | 86（70） | 16 / `max_new_tokens` | `ce4b0544…1193` / `ee83766c…0412` |
| `square_384x384` | `tools/vlm_m1/fixtures/images/square_1to1_1obj.png` | 1,381 B / `1eac5098…a3ff` | 384×384 | 160（144） | 16 / `max_new_tokens` | `970b4071…1a78` / `911bf6e6…eebe` |
| `wide_640x320` | `tools/vlm_m1/fixtures/images/wide_2obj_640x320.png` | 2,294 B / `d8be0c05…8747` | 640×320 | 216（200） | 16 / `max_new_tokens` | `70defaa7…f152` / `be5c9f11…2954` |
| `multi_480x480` | `tools/vlm_m1/fixtures/images/multi_5obj_480x480.png` | 3,409 B / `4178b172…33b6` | 480×480 | 241（225） | 16 / `max_new_tokens` | `5c0e113e…1067` / `49704baa…b18b` |
| `text_only_ok` | 无图，prompt `"Reply with the single word OK."` | — | — | 15（0） | 2 / `stop` | `4041f155…1c7c` / `603d1bfe…96ca` |

- 冻结报告：`tools/vlm_m59/out/phase59_qwen3vl_4b_concurrency_cancellation.json`，**49,252 B / SHA-256 `d61652a5b96c03899940bc7f132b856fcf3236ce7320201e292a5de97435c8e1`**，`generated_at=2027-01-02T03:03:24Z`，schema `m59-qwen3vl-4b-concurrency-cancellation-v1`、report_type `vlm_m59_qwen3vl_4b_concurrency_cancellation`、runner_prefix `vlm59concurrent:`。
- 源码清单：`tools/vlm_m59/out/phase59_source_manifest.txt`，**79 文件 / 25,659 行**，**7,839 B / SHA-256 `8d1a0d7425c6642902f61c1609de6e47de36a404cc126b9b1a11f68041848924`**，aggregate **`fc7a5df07d72841a5c28fd21d4608af967ce3395121c50946325c518409fe722`**；roots `vision/vlm,tools/vlm_m59`（绑定 `vision/vlm` 零改动），排除自引用 `concurrentcheck`；`02_hash_sources.py` SHA-256 `43d1c6945fced092617d82f58c5b57a87972d468fe2307a452b0f06cf4bae32a`。

### 1.1 汇总指标

| 场景 | 调用 | 输出确定性 | 延迟 / 墙钟 (ms) | 参考 / 比值 |
| --- | ---: | --- | --- | --- |
| baseline matrix | 5×2 | 10/10 exact（warmup 1/1） | mean：small 617.236 / square 624.512 / wide 654.5445 / multi 663.015 / text_only 85.4565 | — |
| long-tail | 10 | 10/10 exact（16 tok / `max_new_tokens`） | min 602.434 / p50 610.379 / p90 619.438 / p95 620.011 / p99 620.011 / max 620.011；mean 611.5064；total 6115.064 | p95/p50 **1.015780**（≤3.0） |
| same-fixture 4 并发 | 4 | 4/4 exact（16 tok） | wall 2449.292；单请求 614.466 / 1230.045 / 2449.292 / 1837.630 | serial ref 2468.944；wall/serial **0.992040** |
| mixed-fixture 4 并发 | 4 | 4/4 exact（small/wide/multi 16 tok + text_only 2 tok） | wall 2024.360；单请求 693.321 / 1354.387 / 2024.360 / 79.338 | serial ref 2020.252；wall/serial **1.002033** |
| pre-cancel | 1 | cancelled / 0 tok / 0 chunks | 1.642 | ≤1000 |
| mid-decode cancel | 1 | cancelled / 6 tok / 1 chunk（基线前缀） | 306.695 | ≤1500（cutoff 300） |
| queued-cancel | active 1 + queued 1 | active 64 tok / `max_new_tokens`；queued cancelled / 0 tok / 0 chunks | active 2312.363；queued 2112.990 | queued done 2313.448 / active done 2312.363（+50 ms 内；≥200） |
| recovery | 1 | 16 tok / `max_new_tokens` / `ce4b0544…1193` | 626.742 | 与基线一致 |

### 1.2 逐项实测与口径

- **init / warmup / destroy**：init `10439.092 ms`；warmup `small_96x64` `625.902 ms`、16 tokens / `ee83766c…0412`；destroy `187.260 ms`、`destroy_error=""`。
- **baseline matrix**：每个 fixture 2 次均 exact 且 `mean_latency_ms` 等于两次延迟均值；逐 repeat 延迟：small `606.519 / 627.953`、square `623.816 / 625.208`、wide `653.406 / 655.683`、multi `669.148 / 656.882`、text_only `95.280 / 75.633 ms`。
- **long-tail**：10 次均 `small_96x64` 16 tokens / `max_new_tokens` / token SHA `ce4b0544…1193` / text SHA `ee83766c…0412`；`decode_tokens_per_second_mean=29.765029`；延迟聚合由调用延迟重算校验（min/p50/p90/p95/p99/max/mean/total/p95p50）。
- **并发与串行性**：
  - same-fixture：4 个 goroutine 共享单 engine，4/4 exact；`serial_reference_ms = 4 × 617.236 = 2468.944`，`wall_over_serial = round6(2449.292/2468.944) = 0.992040`，落在 `[0.5, 3.0]`。
  - mixed-fixture：4 个 goroutine 分别使用 `small_96x64`、`wide_640x320`、`multi_480x480`、`text_only_ok`，4/4 exact；`serial_reference_ms = 617.236 + 654.5445 + 663.015 + 85.4565 = 2020.252`，`wall_over_serial = round6(2024.360/2020.252) = 1.002033`，落在 `[0.5, 3.0]`；mixed 调用顺序延迟 `693.321 / 1354.387 / 2024.360 / 79.338 ms`。
  - 口径：同 engine `opMu` 串行是生产运行时既定行为，本阶段验证并发下互不破坏输出与串行包络，不宣称并行加速。
- **取消语义**：
  - `pre_cancel`：使用已取消 context；`finish_reason=cancelled`、prompt 86 / image 70 / generated 0 / chunks 0、`token_ids_sha256=4f53cda1…b945`（空切片 `[]` 的 `json.Marshal` SHA）、`text_sha256=e3b0c442…b855`、latency `1.642 ms`。
  - `mid_decode`：`MaxNewTokens=64`、300 ms `AfterFunc` 取消；`finish_reason=cancelled`、prompt 86 / image 70 / chunks 1、generated **6**（`0<6<64`，token 序列为基线前缀）、`token_ids_sha256=59a1092c…cecf`、`text_sha256=1a8b9a9b…0a0f`、latency `306.695 ms`。
  - `queued_cancel`：active `MaxNewTokens=64` 启动后 200 ms 发起已取消请求；active 完成 `max_new_tokens` / 64 tokens / `2312.363 ms`（token SHA `3d05ca52…97d`），queued `cancelled` / 0 tokens / 0 chunks / `2112.990 ms`（空 token/text SHA 同上）；`queued_cancel_done_at_ms=2313.448 ≥ active_done_at_ms=2312.363 - 50` 且 `≥200`。
  - `recovery`：取消流程后执行 `small_96x64`，`max_new_tokens` / 16 tokens / `626.742 ms`，token/text SHA 与基线一致。
- **GPU 采样**：`nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits`，100 ms 间隔，samples `316`，`sampler_error=""`；`idle_before=715`、`after_load=9530`、`after_baseline_matrix/after_longtail/after_same_concurrency/after_mixed_concurrency/after_cancellation=10034`、`post_destroy=900`、`sampled_peak=10102`、`peak=10102 MiB`；headroom `2180 MiB`；Destroy 后 residual `900-715=185 MiB`（≤512），较 after-load 释放 `8630 MiB`。
- **执行配置**：`policy=require_gpu / provider=cuda / ort_reported_version=1.32.0 / cuda_initialized=true / strict_ep=true / vision=cuda / embed=cpu / decoder=cuda / mask="" / mask_decode_chunk_size=0 / fallback_reason="" / variant=fp16 / activation_dtype=float16 / graph_contract_version=3`；`model_artifact_id=qwen3-vl@Qwen/Qwen3-VL-4B-Instruct@ebb281ec70b05090aa6165b016eac8ec08e71b17#manifest-sha256:5d71b019…d782`。

## 2. 实现与门禁

- runner：`tools/vlm_m59/concurrent/`（`types.go`、`support.go`、`gates.go`、`main.go`，fatal prefix `vlm59concurrent:`）；流程为校验 4B 制品与 5 fixture → 采集 host/idle GPU → 启动 100 ms GPU sampler → `qwen3vl.New`（记录 `init_ms`）→ warmup → baseline matrix → 10 次 long-tail → same/mixed 4 并发 → pre/mid/queued 取消 → recovery → Destroy + post-destroy GPU 快照 → 两次 `computeGates`（第二次在 Decision 填充后）→ 直写 `-out` JSON（`MarshalIndent` + 尾 LF）。报告字段：`schema/report_type/generated_at/runner_prefix/method/production_code_changed/adoption_status/host/artifact/fixtures/probe_config/execution/init_ms/warmup/baseline_matrix/longtail_calls/longtail_latency/same_fixture_concurrency/mixed_fixture_concurrency/cancellation/gpu/decision/gate_checks/gate_total/gate_passed/gate_failed/gate_all_passed`。
- **18 门禁（全部通过，固定顺序）**：`host_and_gpu_probe`、`artifact_binding_4b`、`fixtures_binding`、`execution_strict_cuda_4b`、`baseline_matrix_exact`、`longtail_10_exact`、`latency_p95_bounded`、`same_fixture_concurrency_exact`、`same_fixture_serialized`、`mixed_fixture_concurrency_exact`、`mixed_fixture_serialized`、`pre_cancel_no_inference`、`mid_decode_cancel_terminates`、`queued_cancel_preserves_active`、`post_cancel_recovery_exact`、`gpu_peak_within_device`、`gpu_destroy_releases`、`production_code_unchanged`；明细见冻结报告 `gate_checks` 与 ADR 0060。
- **阈值口径声明**：`serialMinRatio=0.5`、`serialMaxRatio=3.0`、`latencyP95P50Max=3.0`、`preCancelMaxMS=1000`、`midCancelMaxMS=1500`、`queuedMinWaitMS=300`、`queuedPromiseMS=50`、`gpuDestroyMaxMiB=512`（residual = post_destroy − idle_before）且释放 ≥1024 MiB、GPU 峰值 ≤12,282 MiB；均为诊断包络，非生产 SLA。
- **诚实记录（draft 作废 + 整轮重跑）**：实现期间修复了 `Host.ORTVersion` 为空（回填 `Execution.ORTReportedVersion`）、空 token 序列 `json.Marshal(nil)` 产生 `null` 导致空序列哈希与 `[]` 不一致（改为先转为非 nil 空切片再哈希；`null` SHA `74234e98…b90b` vs `[]` SHA `4f53cda1…b945`）、fixture 期望 token 序列/哈希与 `InitMS` 字段补全、删除未使用 `round3` 等问题；最终以冻结 runner 整轮重跑得到冻结报告，未手改 JSON。
- 纯 Go checker `tools/vlm_m59/concurrentcheck`（无 CGO / 无 Python/onnxruntime/ORT DLL/GPU 依赖；fatal prefix `vlm59concurrentcheck:`）：严格 `DisallowUnknownFields` + 拒绝尾随 JSON + CR/字节数/结尾 LF/SHA 与 `-expected-sha256` 校验；校验 schema/report_type/runner_prefix/method/adoption_status/time/host/gpu 元数据；校验 4B artifact 全字段哈希/字节/manifest 绑定；校验 5 fixture 全字段与期望输出；校验 probe_config（2 repeat、10 long-tail、4/4 workers、100 ms、temperature 0、hash verify 开启、prompts/max_new/delays）；校验 execution 字段；校验 `init_ms` 有限正数；校验 warmup 与 baseline matrix 逐 repeat 输出/均值；校验 10 次 long-tail 调用并重算延迟统计与 p95/p50 阈值；校验 same/mixed 并发（4 calls exact、串行参考公式、`wall_over_serial` 舍入与带）；校验取消三态与 recovery（含前缀/空 token 哈希/延迟/排队顺序）；校验 GPU 峰值公式/采样/destroy 残余；校验 decision 标志/结论文本/10 条 limitations 全文；校验 18 门禁精确 ID/顺序/passed/detail/counts/`gate_all_passed`；校验 source manifest 头/条目数/严格排序/POSIX/roots/suffix/自引用/aggregate/逐文件哈希/行数；支持 `-report/-expected-sha256/-source-manifest/-repo-root/-manifest/-manifest-2b`（published 4B/2B manifest 绑定）。
- `main_test.go`：有效冻结报告/字节通过；严格解码拒绝未知字段/尾随 JSON；63 项报告语义 mutation（覆盖 top/host/artifact/fixtures/probe/execution/init/warmup/baseline/longtail/concurrency/cancellation/GPU/decision/gates）；3 项 source manifest 字节篡改 + 12 项语义篡改（头/aggregate/counts/条目 digest/越界 root/checker 自引用/后缀/重复/缺文件/未排序）；4B model manifest 字节与 report artifact 绑定 mutation、2B model manifest 字节 mutation；测试通过，`golangci-lint run ./tools/vlm_m59/...` 0 issues，`go vet` 通过。
- CI 在 Phase 58 段后、ORT multi-DLL matrix 段前新增 Phase 59 条件校验步骤：报告缺失 skip；存在时绑定冻结 SHA、source manifest、`-repo-root .`，本地 4B/2B manifest 存在时分别条件追加 `-manifest` / `-manifest-2b`。
- **未改变**：`vision/vlm/**` 生产代码零改动；`vision/wevisone`、`vision/qwen3vl`、`vision/vlm/eval`、`ort`、`vendor/`、`models/`、tokenizer、M6 golden、阈值、Phase 1–58 冻结报告与历史 m5/m6 source manifest 均未改；published 2B/4B manifest 仍 contract v3，候选 v4 仍在仓库外未发布；`.golangci.yml` 未新增 Phase 59 豁免；`MaskThreshold` ModelConfig 迁移与 `min_pixels` 口径统一仍需用户决策。

## 3. 限制与复现

- **限制（报告 `limitations` 全文 10 条，要点）**：
  1. `nvidia-smi memory.used` 100 ms 整机采样非进程归因、包含桌面后台占用、亚 100 ms 峰值可能漏采。
  2. 仅记录整机 GPU 内存，非进程/分配级归因；无 CUDA memory pool 或 per-allocation 证据。
  3. 单主机/单 GPU/单制品范围：Windows x64、RTX 4070 Ti 12 GiB、ORT 1.32.0、CUDA 12.9；无跨平台/多 GPU/driver/ORT 版本覆盖。
  4. 仅 published Qwen3-VL-4B fp16 contract-v3 单制品与 `temperature=0` 确定性请求；非任务质量、泛化或量化变体证据。
  5. baseline matrix 覆盖 4 个合成图像 fixture 与 1 个 text-only prompt；不代表 COCO/真实人工标注或全部任务。
  6. 同 engine 并发为 4 goroutine 共享一个 engine（经 `opMu` 串行），不是并行吞吐或双 engine 扩展证明。
  7. queued cancellation 需等待 active 请求释放 `opMu`；其延迟包含 active 剩余推理时间。
  8. mid-decode 取消触发时点与生成 token 数依赖桌面调度（300 ms 后取消，实测 6 tokens），非硬实时。
  9. 图哈希绑定验证 manifest SHA/字节、weights 字段与小 `.onnx` 图 SHA；完整 `.data` SHA 依赖生产 engine hash verify（`SkipFileHashVerify=false`）与 manifest 声明，而非 runner 独立哈希。
  10. 延迟 p95/p50 与串行带是简单稳定性阈值，不是生产 SLA 或统计稳健分位数；未覆盖 batching、CUDA Graph、多 engine、多轮/视频、mask decoder、CPU-only、contract v4 候选与量化变体。
- **本地复现命令**（需 ORT 1.32.0 CUDA DLL 与 CUDA 12.9 bin；构建产物写仓库外）：
  - source manifest：`python tools/vlm_m59/02_hash_sources.py`
  - runner：`GOCACHE=E:/tmp-gocache go build -o C:/tmp/p59_concurrent.exe ./tools/vlm_m59/concurrent`；`export PATH="/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.9/bin:$PATH"`；`C:/tmp/p59_concurrent.exe -ort-lib "E:/study-place/Davidche/2026/raven/lib/onnxruntime-win-x64-gpu_cuda12-1.32.0/lib/onnxruntime.dll" -out tools/vlm_m59/out/phase59_qwen3vl_4b_concurrency_cancellation.json`（整轮约 1 分钟量级）；复现后同步 checker SHA/字节常量。
  - checker：`go run ./tools/vlm_m59/concurrentcheck -report tools/vlm_m59/out/phase59_qwen3vl_4b_concurrency_cancellation.json -expected-sha256 d61652a5b96c03899940bc7f132b856fcf3236ce7320201e292a5de97435c8e1 -source-manifest tools/vlm_m59/out/phase59_source_manifest.txt -repo-root . -manifest models/vlm/qwen3-vl-4b-onnx/manifest.json`。
- **后续**：跨期注意 Phase 43/56 baseline 使用 `SkipFileHashVerify=true`，Phase 57/58/59 使用 `false`；后续候选包括 batching/CUDA Graph/多 engine/跨平台/CI `-race`、4B v4 ≥16 GiB 复测与 contract v4 采纳、4B Phase 44 量化签署、任务质量/正式 API 与 `MaskThreshold`/`min_pixels` 用户决策；详见 `doc/todo.md` 与 ADR 0060。
