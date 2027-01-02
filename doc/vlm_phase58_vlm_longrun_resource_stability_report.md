# Phase 58 报告：VLM 长跑资源稳定性诊断（2B/4B 各 100 次顺序确定性请求、18/18 门禁、纯诊断未采纳）

- **日期**：2027-01-02
- **范围**：对已发布 WeVisOne-VL-2B 与 Qwen3-VL-4B fp16 contract-v3 ONNX 制品执行每模型 100 次顺序确定性请求的长跑诊断：验证输出逐位一致、父子进程 100 ms 采样（整机 `nvidia-smi memory.used` + Windows PSAPI 进程 working set/pagefile/page fault/handle）、checkpoint 增长/扩散、GPU 峰值与 Destroy 回收、延迟 p95/p50 稳定性；建立冻结报告、source manifest、纯 Go checker、ADR 0059 与 CI 校验。
- **结论（纯诊断、未改生产）**：`production_code_changed=false`、`adoption_status=diagnostic_evidence_only_not_adopted`、`recommended/adopted/published_artifact_modified=false`；**18/18 门禁通过、`gate_all_passed=true`**。2B/4B 均 100/100 输出逐位一致、零错误；进程 working-set growth 26.953/48.449 MiB、pagefile growth 398.484/165.590 MiB、handle delta +93/+89；GPU 峰值 **5,352/9,618 MiB**（12 GiB 内，headroom 6,930/2,664 MiB）；Destroy 后 GPU 残留 183/181 MiB；延迟 p95/p50 **1.028017/1.084015**（阈值 3.0）。未观察到持续增长或 Destroy 泄漏；证据仅诊断。

## 1. 总体结果

- 环境：`windows/amd64`、Go 1.26.2、24 logical CPUs、NVIDIA GeForce RTX 4070 Ti 12,282 MiB、driver 621.47、ONNX Runtime 1.32.0、CUDA 12.9、`require_gpu` strict CUDA EP、`Variant=fp16`、`SkipFileHashVerify=false`。
- 制品绑定：
  - 2B `models/vlm/wevisone-vl-2b-onnx/manifest.json`（`671924b9…75188`，19,618 B，contract v3，published `active_variant=fp32`，运行时 fp16）；weights `5a843ab4…5f9e`；vision `dbec5474…3e66`/932,819 B，embed `e92290a6…5bef`/757 B，decoder `bfae902a…fa26`/540,302 B；data 813,170,688 / 625,377,280 / 3,443,949,568 B。
  - 4B `models/vlm/qwen3-vl-4b-onnx/manifest.json`（`5d71b019…d782`，14,984 B，contract v3，published/runtime fp16）；weights `0b6fede7…3209`；vision `e7a53c23…073e`/936,915 B，embed `12f74280…c7ea`/757 B，decoder `fbeaa4a7…636e`/765,660 B；data 829,947,904 / 777,912,320 / 8,044,544,000 B。
- fixture 绑定：
  - 2B detect：`tools/vlm_m1/fixtures/images/multi_5obj_480x480.png`（3,409 B / `4178b172…33b6`，480×480），`Query="all objects"`、`MaxNewTokens=32`、`temperature=0`。
  - 4B chat：`tools/vlm_m39/qwen3vl4bprofile/fixtures/small_96x64.png`（18,564 B / `c5d4fa12…eb3e`，96×64），`UserPrompt="What is in this image?"`、system prompt 空、`MaxNewTokens=16`、`PrefillChunkTokens=1024`、`MaxTextLen=8192`、`temperature=0`。
- 冻结报告：`tools/vlm_m58/out/phase58_vlm_longrun_resource_stability.json`，**302,811 B / SHA-256 `8bc21514e9f3369ccd90d0e003eef44f6ebb60763337486b580c1bbb89df98d3`**，`generated_at=2027-01-02T02:28:15Z`，schema `m58-vlm-longrun-100calls-resource-stability-v1`、report_type `vlm_m58_vlm_longrun_resource_stability`、runner_prefix `vlm58longrun:`。
- 源码清单：`tools/vlm_m58/out/phase58_source_manifest.txt`，**82 文件 / 25,827 行**，8,124 B / SHA-256 `bd66ececa43e1d37e8fa8a482bf7685c02d5a5b619262a7840412c153436f3e8`，aggregate `1d373067b93a2fff2361ce52b2ea9d9134a4c9c7e6edd544615da30df725cec3`；roots `vision/vlm,tools/vlm_m58`（绑定 `vision/vlm` 零改动），排除自引用 `longruncheck`。

### 1.1 汇总指标

| 场景 | 调用 | 输出确定性 | GPU 峰值 / 12,282 MiB | GPU destroy 残留 | WS growth / spread | Pagefile growth / spread | Handle delta | 延迟 p50 / p95 / p99 / max (ms) | p95/p50 |
| --- | ---: | --- | ---: | ---: | --- | --- | ---: | --- | ---: |
| 2B `2b_detect` | 100 | 100/100 exact（31 tok / 5 items） | 5,352（headroom 6,930） | 183 MiB | +26.953 / 28.184 MiB | +398.484 / 399.746 MiB | +93 | 744.623 / 765.485 / 770.979 / 773.033 | 1.028017 |
| 4B `4b_chat` | 100 | 100/100 exact（16 tok） | 9,618（headroom 2,664） | 181 MiB | +48.449 / 48.477 MiB | +165.590 / 165.680 MiB | +89 | 623.612 / 676.005 / 695.366 / 768.741 | 1.084015 |

### 1.2 逐项实测与口径

- **2B `2b_detect`**：init `12838.218 ms`、100 次 loop `75160.572 ms`、destroy `176.094 ms`；child start 703 MiB。GPU `idle_before=703`、`child_start=703`、`sampled_peak=5352`、`peak=5352`、`post_exit=703`（samples 891）；after-load 4988 → post-run 5278 → post-destroy 886。进程采样 891 次；working set after-load `911.027 MiB` → post-run `937.980 MiB` → post-destroy `297.684 MiB`（residual −613.344，delta −640.297）；pagefile after-load `5319.391 MiB` → post-run `5717.875 MiB` → post-destroy `746.379 MiB`（residual −4573.012，delta −4971.496）；page fault 916,483；handle 494 → 588 → 587（delta +93）；peak WS `1004.730 MiB`、peak pagefile `5785.379 MiB`。延迟 min `723.163` / p50 `744.623` / p90 `762.646` / p95 `765.485` / p99 `770.979` / max `773.033 ms`，mean `746.536`，total `74653.571 ms`，p95/p50 `1.028017`，decode tok/s mean `48.716`。
- **4B `4b_chat`**：init `11020.434 ms`、100 次 loop `63479.614 ms`、destroy `190.078 ms`；child start 703 MiB。GPU `idle_before=703`、`child_start=703`、`sampled_peak=9618`、`peak=9618`、`post_exit=703`（samples 753）；after-load 9504 → post-run 9592 → post-destroy 884。进程采样 757 次；working set after-load `838.793 MiB` → post-run `887.242 MiB` → post-destroy `300.090 MiB`（residual −538.703，delta −587.152）；pagefile after-load `9769.160 MiB` → post-run `9934.750 MiB` → post-destroy `733.219 MiB`（residual −9035.941，delta −9201.531）；page fault 381,831；handle 508 → 598 → 597（delta +89）；peak WS `929.578 MiB`、peak pagefile `9977.246 MiB`。延迟 min `599.252` / p50 `623.612` / p90 `660.544` / p95 `676.005` / p99 `695.366` / max `768.741 ms`，mean `629.627`，total `62962.678 ms`，p95/p50 `1.084015`，decode tok/s mean `29.022`。
- **Checkpoint 轨迹**（calls `0/10/25/50/75/100`，单位 MiB）：
  - 2B WS `911.027 / 936.059 / 938.703 / 938.422 / 939.211 / 937.980`；pagefile `5319.391 / 5716.164 / 5718.730 / 5718.441 / 5719.137 / 5717.875`；GPU `4988 / 5278 / 5278 / 5278 / 5278 / 5278`；handle `494 / 570 / 588 / 590 / 588 / 588`；page fault `333676 / 404584 / 496110 / 628265 / 782850 / 914993`。
  - 4B WS `838.793 / 884.566 / 885.004 / 885.996 / 887.270 / 887.242`；pagefile `9769.160 / 9931.371 / 9932.531 / 9933.590 / 9934.840 / 9934.750`；GPU `9504 / 9592 / 9592 / 9592 / 9592 / 9592`；handle `508 / 572 / 584 / 600 / 600 / 598`；page fault `297576 / 319734 / 329320 / 345566 / 360947 / 380333`。
- **请求输出**：
  - 2B detect 100 次均为 260 prompt tokens（225 image）、31 generated tokens、5 items、1 chunk、`finish_reason=stop`；token 序列（紧凑 JSON 口径）SHA `3d470f9c5e8413e0c02bc510e2c49288477f34e3d2f75b144ac33740bda3c57a`，文本 SHA `8855ae6179fb64afe8d7003f15f287a6d1dd3494582f2be48a55f7a21e2cf49a`。
  - 4B chat 100 次均为 86 prompt tokens（70 image）、16 generated tokens、`finish_reason=max_new_tokens`、1 chunk；token 序列 SHA `ce4b05440cb99b05a9a26ecbeaec42c95b9850d4ec183817f46fc619ff3d1193`（与 Phase 43 报告 canonical token SHA 一致），文本 SHA `ee83766ca8c03ab537347629317edc8ce2545b9641aab7952727355e88110412`。
- **执行配置**：两者均为 `policy=require_gpu / provider=cuda / ort_reported_version=1.32.0 / cuda_initialized=true / strict_ep=true / vision=cuda / embed=cpu / decoder=cuda / variant=fp16 / activation_dtype=float16 / graph_contract_version=3 / fallback_reason=""`；2B `mask=cpu`、`mask_decode_chunk_size=8`，4B `mask=""`、chunk 0。
- **口径**：`peak_mib = max(sampled_peak, child_start, after_load, post_run, post_destroy, checkpoints)`；`post_run_growth = (post_run − after_load)`；`post_destroy_residual = (post_destroy − after_load)`、`post_destroy_delta = (post_destroy − post_run)`；`checkpoint_spread = max − min`；`post_destroy_handle_delta = post_destroy − after_load`；采样快照前显式 `debug.FreeOSMemory()`，因此 Go heap retention 不计入、native/ORT retention 计入。

## 2. 实现与门禁

- runner：`tools/vlm_m58/longrun/`（`types.go`、`proc.go`、`proc_windows.go`、`proc_other.go`、`support.go`、`gates.go`、`main.go`）；父进程负责 host/制品/fixture 绑定、整机 GPU 100 ms 采样、子进程调度、聚合、门禁、报告写出；子进程（`-child-scenario`）内加载生产 engine、执行 100 次请求、进程内存/handle 100 ms 采样与 checkpoints；每次调用 2 min 超时，整轮 30 min 超时；报告包含 `schema/report_type/generated_at/runner_prefix/method/production_code_changed/adoption_status/host/artifacts/fixtures/probe_config/scenarios/decision/gate_checks/gate_total/gate_passed/gate_failed/gate_all_passed`。
- **18 门禁（全部通过，固定顺序）**：`host_and_gpu_probe`、`artifact_binding_2b`、`artifact_binding_4b`、`execution_strict_cuda_2b`、`execution_strict_cuda_4b`、`baseline_2b_exact`、`baseline_4b_exact`、`gpu_peak_within_device_2b`、`gpu_peak_within_device_4b`、`gpu_destroy_releases_2b`、`gpu_destroy_releases_4b`、`process_memory_bounded_2b`、`process_memory_bounded_4b`、`process_destroy_releases_2b`、`process_destroy_releases_4b`、`latency_p95_bounded_2b`、`latency_p95_bounded_4b`、`production_code_unchanged`；明细见冻结报告 `gate_checks` 与 ADR 0059。
- **阈值口径声明**：进程增长/checkpoint spread/进程 residual ≤512 MiB；post-destroy delta ≤128 MiB；handle delta ≤256；GPU 整机峰值 ≤12,282 MiB；GPU destroy 残留 ≤512 MiB；`latencyP95P50 ≤ 3.0`；进程门禁另要求 6 个 checkpoints、100 ms 间隔、采样数 >0、峰值字段非零、峰值 ≥ post-run；GPU 门禁另要求每 checkpoint GPU ≤ 峰值、after-load/post-run/post-destroy >0、峰值公式自洽。
- **诚实记录（draft 作废 + 整轮重跑）**：实现过程中修复了 `syscall.GetCurrentProcess()` 单值误用、`manifestVLMCheck.GraphContractVersion`（JSON number）与 string 常量比较、`fixtureOK` 未使用、未使用局部变量等编译/lint 问题；先前 18/18 draft（302,801 B / `6a9466fd…0d91`）作废，最终以冻结 runner 整轮重跑得到 302,811 B / `8bc21514…98d3`；冻结 JSON 始终由 runner 直接写出，未手改。
- 纯 Go checker `tools/vlm_m58/longruncheck`（无 CGO / 无 Python/onnxruntime/ORT DLL/GPU 依赖；fatal prefix `vlm58longruncheck:`）：严格 `DisallowUnknownFields` + 拒绝尾随 JSON + CR/字节数/结尾 LF/SHA 与 `-expected-sha256` 校验；校验 schema/report_type/runner_prefix/method/adoption_status/time/host；校验 2B/4B artifacts 与 detect/chat fixtures 全字段哈希/字节/尺寸/参数；校验 probe_config（100 次、temperature 0、100 ms 间隔、checkpoints `{0,10,25,50,75,100}`、hash verify 开启、query/prompts/max_new）；校验两个 scenario 的 ID/task/成功/ORT/child start/timing/mask 配置/执行字段；逐调用校验 index/error/exact_baseline/token 精确序列与紧凑 JSON SHA/文本 SHA/usage/finish/items/chunks；重算并比对延迟统计（min/p50/p90/p95/p99/max/mean/total/p95p50/tps mean）；校验 after-load/post-run/post-destroy/6 checkpoints 的快照字节/MiB 舍入/调用数/单调 page fault、after-load==checkpoint0、post-run==checkpoint100、峰值 ≥ 快照、post-destroy 汇总与派生 growth/residual/delta/spread/handle delta；重算 GPU 峰值公式与采样字段；校验 decision 标志/结论文本/10 条 limitations 关键词；重算校验 18 门禁精确 ID/顺序/passed/detail/counts/`gate_all_passed`；校验 source manifest 头/条目数/严格排序/POSIX/roots/suffix/自引用/aggregate/逐文件哈希/行数；支持 `-report/-expected-sha256/-source-manifest/-repo-root/-manifest/-manifest-2b`（published 4B/2B manifest 绑定）。
- `main_test.go`：有效报告与冻结字节通过；46 项报告语义 mutation（覆盖 schema/host/artifacts/fixtures/probe/execution/calls/latency/resource/checkpoints/GPU/decision/18 gates 各字段）；7 项 source manifest 篡改（空/缺 LF/CR/坏头/坏 aggregate/缺行/checker 自引用路径）；冻结字节篡改（截断/追加 LF/追加 JSON/CRLF/改字节/expected SHA 不符）；严格解码（未知字段/尾随 JSON）；门禁重算；端到端 `run()` 正常与可选 2B/4B manifest 绑定；source manifest 有效与篡改。测试通过，`golangci-lint run ./tools/vlm_m58/...` 0 issues，`go vet` 通过。
- CI 在 Phase 57 段后、ORT multi-DLL matrix 段前新增 Phase 58 条件校验步骤：报告缺失 skip；存在时绑定冻结 SHA、source manifest、`-repo-root .`，本地 4B/2B manifest 存在时条件追加 `-manifest` / `-manifest-2b`。
- **未改变**：`vision/vlm/**` 生产代码零改动；`vision/wevisone`、`vision/qwen3vl`、`vision/vlm/eval`、`ort`、`vendor/`、`models/`、tokenizer、M6 golden、阈值、Phase 1–57 冻结报告与历史 m5/m6 source manifest 均未改；published 2B/4B manifest 仍 contract v3，候选 v4 仍在仓库外未发布；`.golangci.yml` 未新增 Phase 58 豁免；`MaskThreshold` ModelConfig 迁移与 `min_pixels` 口径统一仍需用户决策。

## 3. 限制与复现

- **限制（报告 `limitations` 全文 10 条，要点）**：
  1. `nvidia-smi memory.used` 100 ms 整机采样非进程归因、包含桌面后台占用、亚 100 ms 峰值可能漏采。
  2. PSAPI working set/pagefile/handle 为 OS 级证据，非分配级 native/ORT 归因；有界增长与残差是证据而非零泄漏证明。
  3. 单主机/单 GPU/单制品范围：Windows x64、RTX 4070 Ti 12 GiB、ORT 1.32.0、CUDA 12.9；无跨平台/多 GPU/driver/ORT 版本覆盖。
  4. 每模型仅单一确定性 fixture/任务（2B detection all objects @ multi_5obj_480x480；4B image QA @ small_96x64）；非任务质量或泛化证据。
  5. 100 次顺序调用且单子进程；未覆盖并发、batching、CUDA Graph、多 engine、视频/多图/多轮与其他任务（OCR/Segment/Matte）。
  6. 子进程 checkpoints 额外查询 `nvidia-smi`，checkpoint GPU 值同样为整机口径并可能含瞬时后台负载。
  7. 采样器在子进程 main 起始；快照前显式 `debug.FreeOSMemory()`，不测 Go heap retention，包含 destroy 前 native/ORT retention。
  8. 图哈希绑定验证 manifest SHA/字节、manifest weights_sha256 字段、小 `.onnx` 图 SHA 与 `.data` 文件大小；完整 `.data` SHA 依赖生产 engine hash verify（`SkipFileHashVerify=false`）与 manifest 声明，而非 runner 独立哈希。
  9. 延迟 p95/p50 阈值是 100 次桌面主机调用的简单稳定性包络，非生产 SLA 或统计稳健 p99。
  10. mask decoder、CPU-only、contract v4 候选制品、量化变体与已发布 2B fp32 active variant 不在范围。
- **本地复现命令**（需 ORT 1.32.0 CUDA DLL 与 CUDA 12.9 bin；输出写到仓库外/指定冻结路径）：
  - source manifest：`python tools/vlm_m58/02_hash_sources.py`
  - runner：`GOCACHE=E:/tmp-gocache go build -o C:/tmp/p58_longrun.exe ./tools/vlm_m58/longrun`；`export PATH="/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.9/bin:$PATH"`；`C:/tmp/p58_longrun.exe -ort-lib "E:/study-place/Davidche/2026/raven/lib/onnxruntime-win-x64-gpu_cuda12-1.32.0/lib/onnxruntime.dll" -out C:/tmp/p58_report.json`（整轮约 3.5–4.5 分钟）；复现后将 runner 输出冻结到 `tools/vlm_m58/out/` 并同步 checker SHA/字节常量。
  - checker：`go run ./tools/vlm_m58/longruncheck -report tools/vlm_m58/out/phase58_vlm_longrun_resource_stability.json -expected-sha256 8bc21514e9f3369ccd90d0e003eef44f6ebb60763337486b580c1bbb89df98d3 -source-manifest tools/vlm_m58/out/phase58_source_manifest.txt -repo-root .`，本地存在 manifest 时追加 `-manifest models/vlm/qwen3-vl-4b-onnx/manifest.json -manifest-2b models/vlm/wevisone-vl-2b-onnx/manifest.json`。
- **后续**：将长跑稳定性扩展为正式性能门禁（并发/batching/CUDA Graph/多 engine/更多任务与 fixture/跨平台/race/native leak）；4B v4 ≥16 GiB 复测与显存优化；contract v4 采纳/rollout（仍需 `min_pixels` 用户确认）；4B Phase 44 draft v3 量化签署；源权重侧复评；任务质量/正式 API 见 `doc/todo.md` 与 ADR 0059。
