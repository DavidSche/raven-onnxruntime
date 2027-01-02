# ADR 0059: VLM 长跑资源稳定性诊断（2B/4B 各 100 次顺序确定性请求、18/18 门禁、纯诊断未采纳）

- **状态**：Accepted
- **日期**：2027-01-02
- **适用阶段**：Phase 58（对已发布 WeVisOne-VL-2B 与 Qwen3-VL-4B fp16 contract-v3 制品执行每模型 100 次顺序确定性请求的长跑进程内存/handle/整机显存/延迟稳定性诊断；不修改生产代码、已发布制品、manifest、阈值与 Phase 1–57 冻结报告）

## 背景

1. Phase 51–57 已覆盖 prefill/embed/chunk/fixture 归因、OpenCV 预处理 parity、CUDA kernel 内部机制、2B 并发/吞吐/资源与 4B v4 显存分段；但尚缺**已发布 2B/4B 在同一长跑口径下的稳定性证据**：连续 100 次请求是否逐位确定性、进程 working set/pagefile/handle 是否持续增长、GPU 峰值是否在 12 GiB 内、Destroy 后 GPU/进程资源是否回落、延迟 p95/p50 是否稳定。
2. Phase 58 以纯诊断方式补齐该证据面：父/子双进程隔离，父子各自 100 ms 采样（父进程整机 `nvidia-smi memory.used` + 子进程 Windows PSAPI 进程内存/handle），单轮约 3.5 分钟完成 2 个模型 × 100 次请求。
3. 约束：`production_code_changed=false`、`adoption_status="diagnostic_evidence_only_not_adopted"`、`recommended/adopted/published_artifact_modified=false`；仅新增 `tools/vlm_m58/`；冻结报告由 runner 直接写出、禁止手改 JSON；`vision/vlm/**` 零改动；published 2B/4B manifest 保持 contract v3 与既有哈希；历史 m5/m6 source manifest 与 Phase 1–57 冻结报告保持不变。

## 决策

### 1. 工作负载与采集口径（`tools/vlm_m58/longrun/`）

- 环境：`windows/amd64`、Go 1.26.2、24 logical CPUs、NVIDIA GeForce RTX 4070 Ti 12,282 MiB、driver 621.47、ONNX Runtime 1.32.0、CUDA 12.9、`vlm.ExecutionRequireGPU` strict CUDA EP、`Variant="fp16"`、`SkipFileHashVerify=false`。
- 制品绑定：2B `models/vlm/wevisone-vl-2b-onnx`（manifest `671924b9…75188` / 19,618 B，published `active_variant=fp32`，运行时 fp16；vision `dbec5474…3e66`/932,819 B，embed `e92290a6…5bef`/757 B，decoder `bfae902a…fa26`/540,302 B；data 813,170,688 / 625,377,280 / 3,443,949,568 B；weights `5a843ab4…5f9e`）；4B `models/vlm/qwen3-vl-4b-onnx`（manifest `5d71b019…d782` / 14,984 B，published/runtime fp16；vision `e7a53c23…073e`/936,915 B，embed `12f74280…c7ea`/757 B，decoder `fbeaa4a7…636e`/765,660 B；data 829,947,904 / 777,912,320 / 8,044,544,000 B；weights `0b6fede7…3209`）。两份 manifest 均 contract v3、`graph_contract_version` 为 JSON number。
- 请求协议（100 次顺序、每次 `temperature=0`、逐位比对 baseline）：
  - 2B：`wevisone.Engine.Detect` @ `tools/vlm_m1/fixtures/images/multi_5obj_480x480.png`（3,409 B / `4178b172…33b6`，480×480），`Query="all objects"`、`MaxNewTokens=32`；prompt 260（image 225）、生成 31 tokens/5 items、`finish_reason=stop`、1 chunk；token 序列紧凑 JSON SHA `3d470f9c…c57a`、文本 SHA `8855ae61…f49a`。
  - 4B：`qwen3vl.Engine.Chat` @ `tools/vlm_m39/qwen3vl4bprofile/fixtures/small_96x64.png`（18,564 B / `c5d4fa12…eb3e`，96×64），`UserPrompt="What is in this image?"`、system prompt 空、`MaxNewTokens=16`、`PrefillChunkTokens=1024`、`MaxTextLen=8192`；prompt 86（image 70）、生成 16 tokens、`finish_reason=max_new_tokens`、1 chunk；token 序列紧凑 JSON SHA `ce4b0544…1193`、文本 SHA `ee83766c…0412`。
- 采集：父进程在子进程运行期间 100 ms 采样 `nvidia-smi --query-gpu=memory.used`（整机口径，包含桌面/后台占用与 `nvidia-smi` 自身短暂占用）；子进程在自身进程内用 `GetProcessMemoryInfo` / `GetProcessHandleCount` 100 ms 采样 working set/pagefile/page fault/handle，并在 `{0,10,25,50,75,100}` 次调用检查点与 after-load/post-run/post-destroy 快照前调用 `debug.FreeOSMemory()`。`peak_mib = max(sampled_peak, child_start, after_load, post_run, post_destroy, checkpoints)`；`idle_before` 为采样器初始值。

### 2. 冻结实测结果（18/18 门禁通过）

- **2B `2b_detect`**：init `12838.218 ms`、100 次 loop `75160.572 ms`、destroy `176.094 ms`；child start 703 MiB，GPU after-load 4988 → post-run 5278 → post-destroy 886，整机峰值 **5352 MiB**（samples 891，headroom 6930 MiB，post-exit 703）。进程 working set after-load `911.027 MiB` → post-run `937.980 MiB`（growth **+26.953 MiB**，checkpoint spread 28.184 MiB）→ post-destroy `297.684 MiB`（residual −613.344 MiB，delta −640.297 MiB）；pagefile after-load `5319.391 MiB` → post-run `5717.875 MiB`（growth +398.484 MiB，spread 399.746 MiB）→ post-destroy `746.379 MiB`（residual −4573.012 MiB，delta −4971.496 MiB）；page fault 916,483；handle delta **+93**（494 → 587）。延迟 min `723.163` / p50 `744.623` / p90 `762.646` / p95 `765.485` / p99 `770.979` / max `773.033 ms`，mean `746.536`，**p95/p50 = 1.028017**，decode tok/s mean `48.716`；100/100 输出 bit-identical（31 tokens、文本哈希一致）。
- **4B `4b_chat`**：init `11020.434 ms`、100 次 loop `63479.614 ms`、destroy `190.078 ms`；child start 703 MiB，GPU after-load 9504 → post-run 9592 → post-destroy 884，整机峰值 **9618 MiB**（samples 753，headroom 2664 MiB，post-exit 703）。进程 working set after-load `838.793 MiB` → post-run `887.242 MiB`（growth **+48.449 MiB**，spread 48.477 MiB）→ post-destroy `300.090 MiB`（residual −538.703 MiB，delta −587.152 MiB）；pagefile after-load `9769.160 MiB` → post-run `9934.750 MiB`（growth +165.590 MiB，spread 165.680 MiB）→ post-destroy `733.219 MiB`（residual −9035.941 MiB，delta −9201.531 MiB）；page fault 381,831；handle delta **+89**（508 → 597）。延迟 min `599.252` / p50 `623.612` / p90 `660.544` / p95 `676.005` / p99 `695.366` / max `768.741 ms`，mean `629.627`，**p95/p50 = 1.084015**，decode tok/s mean `29.022`；100/100 输出 bit-identical（16 tokens、文本哈希一致）。
- **执行配置**：两者 `provider=cuda / strict_ep=true / cuda_initialized=true / ort=1.32.0 / variant=fp16 / activation=float16 / graph_contract_version=3`，`vision=cuda`、`embed=cpu`、`decoder=cuda`；2B `mask=cpu` 且 `mask_decode_chunk_size=8`，4B `mask=""` 且 chunk 0。
- **结论**：100 次顺序确定性请求下未观察到持续内存/显存增长或 Destroy 泄漏；延迟 p95/p50 远低于 3.0 阈值；GPU 峰值均在 12 GiB 内。证据仅诊断，不改变生产默认或已发布制品。

### 3. 门禁与检查（18 门禁，全部通过）

- 18 门禁固定顺序：`host_and_gpu_probe`、`artifact_binding_2b`、`artifact_binding_4b`、`execution_strict_cuda_2b`、`execution_strict_cuda_4b`、`baseline_2b_exact`、`baseline_4b_exact`、`gpu_peak_within_device_2b`、`gpu_peak_within_device_4b`、`gpu_destroy_releases_2b`、`gpu_destroy_releases_4b`、`process_memory_bounded_2b`、`process_memory_bounded_4b`、`process_destroy_releases_2b`、`process_destroy_releases_4b`、`latency_p95_bounded_2b`、`latency_p95_bounded_4b`、`production_code_unchanged`；**18/18 passed，`gate_all_passed=true`**。
- 阈值口径显式记录：进程增长/checkpoint spread/进程 residual ≤512 MiB；post-destroy delta ≤128 MiB；handle delta ≤256；GPU 整机峰值 ≤12,282 MiB；GPU destroy 残留（post-destroy − child start）≤512 MiB；`latencyP95P50 ≤ 3.0`。均为诊断包络，不是生产 SLA。
- **诚实记录**：实现期间修复了 `syscall.GetCurrentProcess()` 单值误用、`manifestVLMCheck.GraphContractVersion` number/string 类型不符、`fixtureOK` 未使用与未使用局部变量等编译/lint 问题；先前的 18/18 draft（302,801 B / `6a9466fd…0d91`）作废，随后以冻结 runner 整轮重跑得到最终报告；冻结 JSON 始终由 runner 直接写出，未手改。
- 冻结报告：`tools/vlm_m58/out/phase58_vlm_longrun_resource_stability.json`，**302,811 B / SHA-256 `8bc21514e9f3369ccd90d0e003eef44f6ebb60763337486b580c1bbb89df98d3`**，`generated_at=2027-01-02T02:28:15Z`，schema `m58-vlm-longrun-100calls-resource-stability-v1`、report_type `vlm_m58_vlm_longrun_resource_stability`、runner_prefix `vlm58longrun:`。
- 源码清单：`tools/vlm_m58/02_hash_sources.py` 生成 `tools/vlm_m58/out/phase58_source_manifest.txt`（schema `phase58-vlm-longrun-resource-stability-source-manifest-v1`、roots `vision/vlm,tools/vlm_m58`（绑定 `vision/vlm` 零改动）、suffixes `.go,.py`、排除自引用 `longruncheck`）：**82 文件 / 25,827 行**，8,124 B / SHA-256 `bd66ececa43e1d37e8fa8a482bf7685c02d5a5b619262a7840412c153436f3e8`，aggregate `1d373067b93a2fff2361ce52b2ea9d9134a4c9c7e6edd544615da30df725cec3`；runner（`types.go/proc.go/proc_windows.go/proc_other.go/support.go/gates.go/main.go` + `02_hash_sources.py`）哈希见 manifest。
- 纯 Go checker：`tools/vlm_m58/longruncheck`（无 CGO / 无 Python/onnxruntime/ORT DLL/GPU 依赖，fatal prefix `vlm58longruncheck:`），严格 `DisallowUnknownFields` + 拒绝尾随 JSON + CR/字节长度/结尾 LF/SHA 校验；重算 100 次调用的 tokens/文本哈希/usage、延迟统计（min/p50/p90/p95/p99/max/mean/total/p95p50/tps mean）、进程快照/checkpoint/growth/residual/spread/handle delta、GPU 峰值公式/元数据、决策结论文本、10 条 limitations 关键词与 18 门禁精确 ID/顺序/passed/detail/counts/`gate_all_passed`；校验 source manifest 头/条目数/严格排序/POSIX/roots/suffix/自引用/aggregate/逐文件哈希/行数；支持 `-report/-expected-sha256/-source-manifest/-repo-root/-manifest/-manifest-2b`（published 4B/2B manifest 绑定）。`main_test.go` 覆盖冻结字节/严格解码拒绝、46 项报告语义 mutation、7 项 source manifest 篡改与端到端 `run()`。`golangci-lint run ./tools/vlm_m58/...` 0 issues，`go vet` 与 `go test` 通过。
- CI 在 Phase 57 段后、ORT multi-DLL matrix 段前新增 Phase 58 条件步骤：报告缺失 skip；存在时绑定冻结 SHA、source manifest、`-repo-root .`，本地 2B/4B manifest 存在时分别追加 `-manifest-2b` / `-manifest`。
- `.golangci.yml` 未新增 Phase 58 豁免。

## 后果

- 正面：首次冻结已发布 2B/4B fp16 contract-v3 制品在每模型 100 次顺序确定性请求下的长跑稳定性证据：100/100 bit-identical、无错误、进程 working-set growth ≤48.5 MiB、pagefile growth ≤398.5 MiB、handle delta ≤93、GPU 峰值 5352/9618 MiB（12 GiB 内）、Destroy 后 GPU 残留 183/181 MiB、延迟 p95/p50 1.028/1.084；`production_code_changed=false`。
- 负面/边界：单主机单 GPU 单制品（Windows x64 / RTX 4070 Ti 12 GiB / driver 621.47 / ORT 1.32.0 / CUDA 12.9）；`nvidia-smi` 100 ms 整机采样非进程归因且含桌面背景；PSAPI 为 OS 级 working set/pagefile/handle 证据而非分配级 native/ORT 归因；每模型仅单一确定性 fixture/任务，非任务质量或泛化证据；未覆盖并发、batching、CUDA Graph、多 engine、视频/多图/多轮、mask decoder、CPU-only、contract v4 候选与量化变体；延迟阈值为简单稳定性包络而非生产 SLA。10 条 limitations 全文见报告。
- 未改变：`vision/vlm/**` 生产代码零改动；`vision/wevisone`、`vision/qwen3vl`、`vision/vlm/eval`、`ort`、`vendor/`、`models/`、tokenizer、M6 golden、阈值、Phase 1–57 冻结报告与历史 m5/m6 源码清单均未改；published 2B/4B manifest 仍 contract v3，候选 v4 仍在仓库外未发布；`MaskThreshold` 迁移与 `min_pixels` 统一仍需用户决策。
