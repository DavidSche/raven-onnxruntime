# ADR 0058: Qwen3-VL-4B contract v4 显存分段/边界量化诊断（12 GiB 长上下文峰值 11,874 MiB、headroom 408 MiB、15/15 门禁、纯诊断未采纳）

- **状态**：Accepted
- **日期**：2027-01-02
- **适用阶段**：Phase 57（在仓库外 Qwen3-VL-4B fp16 graph-contract-v4 候选制品上诊断显存分段、隔离 session 载入增量、长上下文 chunk 矩阵峰值与 12 GiB 边界余量；不修改生产代码、已发布制品、manifest、阈值与 Phase 1–56 冻结报告）

## 背景

1. Phase 47–50 已确认候选 contract v4（动态长度 KV）在 4B 上仍出现长上下文高显存占用：12 GiB 单机 repeat=2000/prompt=6086 峰值约 11.9 GiB，v3 repeat-2000 chunk 悬崖与 v4 显存边界尚未分段量化；Phase 50 为 15/18 负结果、未采纳。
2. Phase 51–56 分别完成 prefill 归因、embed/chunk 归因、多 fixture 归因、OpenCV 预处理 parity、CUDA kernel 内部机制与 WeVisOne-VL-2B 并发/吞吐/资源诊断。Phase 57 补上 **4B v4 显存组成与 12 GiB 边界** 的只读诊断：各组件 session 载入、生产 `qwen3vl.New` engine 载入、短/长上下文 Chat 运行、chunk 32..256 峰值矩阵、Destroy 回收与 15 项门禁。
3. 约束：Phase 57 是纯诊断，`production_code_changed=false`、`adoption_status="memory_profile_evidence_only_not_adopted"`、`recommended/adopted/published_artifact_modified/production_default_changed=false`；仅新增版本化目录 `tools/vlm_m57/`；冻结报告由 runner 直接写出，禁止手改 JSON；`vision/vlm/**` 零改动；published 2B/4B manifest 保持 contract v3；候选 v4 仍在仓库外 `_vlm_m47/`，不注册大体积制品；历史 m5/m6 source manifest 与 Phase 1–56 冻结报告保持不变。

## 决策

### 1. 工作负载与进程隔离（`tools/vlm_m57/memprofile/main.go`）

- 环境：`windows/amd64`、Go 1.26.2、24 logical CPUs、NVIDIA GeForce RTX 4070 Ti 12,282 MiB、driver 621.47、ONNX Runtime 1.32.0、CUDA 12.9、`require_gpu` strict CUDA EP。
- 制品：已发布 4B manifest `models/vlm/qwen3-vl-4b-onnx/manifest.json`（`5d71b019…d782`，14,984 B，contract v3）作为来源绑定；运行时使用仓库外候选 `../_vlm_m47/4b-v4`（manifest `e69b79bc…d353`，14,984 B，contract v4；record `5b8a72ab…d016`，5,435 B；decoder 图 `6206130d…5b0c`，766,560 B；decoder 数据 `40b4528e…9cf7`，8,044,544,000 B；vision 数据 829,947,904 B；embed 数据 777,912,320 B；权重 `0b6fede7…d3209`），`variant=fp16`、`model_artifacts.qwen3vl.HashVerify=true` 真实开启。
- fixture：`tools/vlm_m39/qwen3vl4bprofile/fixtures/small_96x64.png`（18,564 B / `c5d4fa12…eb3e`，96×64）。
- **父/子双进程隔离**：每个测量用全新子进程运行（避免 ORT session / CUDA context / allocator 状态泄漏）；父进程负责 100 ms `nvidia-smi memory.used` 整机采样、聚合、门禁与写出报告，并在运行前后复核不可变制品哈希。子进程超时 15 min。
- **探针矩阵（4 + 1 + 5）**：
  1. `session_vision`：vision.onnx strict CUDA session 载入；
  2. `session_embed_cpu`：embed_tokens.onnx CPU session（默认 `EmbedOnGPU=false`）；
  3. `session_decoder`：decoder.onnx certified CUDA session（`session.disable_prepacking=1`、`session.record_ep_graph_assignment_info=1`、profiling 建后 `EndProfiling`）；
  4. `session_combined`：同一 ORT engine 下依次载入 vision 与 decoder；
  5. `engine_load`：生产 `qwen3vl.New`（chunk 1024、max_new 64、MaxTextLen 8192、system prompt 空、embed CPU）；
  6. `short_repeat200_chunk256` 与 `long_repeat2000_chunk{32,64,128,256}`：生产 `Chat`，repeat 构造 `benchmark context token ` 前缀，`temperature=0`、`max_new_tokens=2`。
- session options 三档固定记录：common 7 项（`intra/inter op threads=1`、sequential、GraphOptimizationLevelAll、`memory_pattern=false`、`cpu_memory_arena=false`、`use_device_allocator_for_initializers=1`）；strict CUDA 追加 `append_cuda_ep(arena_extend_strategy=kSameAsRequested,cudnn_conv_algo_search=HEURISTIC,use_tf32=0)`、`session.disable_cpu_ep_fallback=1`、`session.disable_prepacking=1`；decoder 追加 `session.record_ep_graph_assignment_info=1`、`session.disable_prepacking=1`、profiling。CPU embed 使用 `cpu_common`（不注册 CUDA EP）。
- **口径**：`peak_mib = max(sampled_peak, child_start, after_load, post_run, post_destroy)`；`idle_gpu_mib` 取所有探针 `idle_before_mib` 的 median；各载入/运行增量取 `max(0, after_load − idle_before)`（idle 为 0 时退回 child_start）。

### 2. 冻结实测结果（15/15 门禁通过）

- **隔离 session 与 engine 载入（单位 ms / MiB）**：
  - `session_vision`：child 684 → after **1,663** → post 859；load `658.636 ms`；GPU 684→1663（samples 19）；strict EP 已验证、in/out EP 均 CUDA、graph assignment 空（非 certified decoder 会话）。
  - `session_embed_cpu`：684 → **684** → 684；load `4.612 ms`；GPU 恒 684（samples 10）；CPU EP、`strict_ep_verified=false`。
  - `session_decoder`：684 → **8,667** → 859；load `3128.018 ms`；GPU 684→8667（samples 39）；strict EP 已验证；**EP graph assignment = CPU 438 nodes / CUDA 3191 nodes**。
  - `session_combined`：684 → **9,469** → 859；vision load 667.439 ms→1663，decoder load 2983.909 ms→9469；同样的 438/3191 assignment；samples 45。
  - `engine_load`：child 684，init `10736.61 ms`，after **9,485**，destroy `171.016 ms`，post 861；GPU 峰值 9485（samples 113）；执行配置 `provider=cuda / strict_ep=true / vision=cuda / embed=cpu / decoder=cuda / fallback="" / variant=fp16 / activation=float16 / contract=4`。
- **生产 Chat 显存用例（全部成功，输出 2 tokens 精确，`finish_reason=max_new_tokens`）**：
  - `short_repeat200_chunk256`：prompt 686（text 616 + image 70），3 chunks，total `247.399 ms`（prefill `177.018` / decode `36.761` / init `10610.842`），tokens `[1986,2168]`、SHA `6d22c743…b18d6`；child 684 → after 9497 → post-run 9813 → post-destroy 867；GPU peak **9,813**。
  - `long_repeat2000_chunk32`：prompt 6086（text 6016 + image 70），**191 chunks**，total `57651.731 ms`（prefill `57045.484` / decode `566.108`），tokens `[785,2168]`、SHA `1abe344f…c0e6`；child 684 → after 9498 → post-run 11861 → post-destroy 859；GPU peak **11,873**（samples 695）。
  - `long_repeat2000_chunk64`：96 chunks，total `27327.38 ms`（prefill `27146.474` / decode `143.092`）；child 678 → after 9494 → post-run 11877 → post-destroy 861；GPU peak **11,877**（samples 387），tokens 同上 exact。
  - `long_repeat2000_chunk128`：48 chunks，total `23067.692 ms`（prefill `22993.876` / decode `39.533`）；child 678 → after 9491 → post-run 11878 → post-destroy 860；GPU peak **11,878**（samples 345），tokens 同上 exact。
  - `long_repeat2000_chunk256`：24 chunks，total `24391.506 ms`（prefill `24316.513` / decode `39.843`）；child 677 → after 9490 → post-run 11874 → post-destroy 860；GPU peak **11,874**（samples 357），tokens 同上 exact。
- **分段分析（数据驱动，报告 `analysis`）**：
  - idle baseline **684 MiB**；decoder 权重文件 **7671.875 MiB**（7.49 GiB），decoder 载入增量 **7983 MiB**（overhead 311.125 MiB）= engine 载入增量的 **90.705602%**；vision 增量 **979 MiB**；embed CPU 增量 **0 MiB**；combined 增量 **8785 MiB**；engine 增量 **8801 MiB**（相对 combined overhead 16 MiB）。
  - short runtime 增量 **328 MiB**，long runtime 增量 **2389 MiB**；长上下文相对短上下文增长 **2061 MiB**，其中 KV exact **759.375 MiB**（0.74 GiB，36 layers / 8 KV heads / head_dim 128 / fp16 K+V）、非 KV 残差（ORT BFC workspace/fragmentation 推断）**1301.625 MiB**（1.27 GiB）。
  - chunk 32..256 峰值 min **11,873** / max **11,878** / spread **5 MiB**（≤512 MiB 门禁）；long peak **11,874 MiB**，short peak **9,813 MiB**；12 GiB 设备上 long headroom 仅 **408 MiB**（0.40 GiB），short headroom 2469 MiB；假想释放 vision session 后 headroom 为 1387 MiB（仅假设，未实现/未验证）。
  - 结论：长上下文峰值由 decoder fp16 权重大头主导；context 增长为精确 KV + BFC workspace/fragmentation 混合；chunk 32..256 峰值平坦但最慢 chunk prefill 为最快者的约 2.48×；chunk 调参单独无法在 12 GiB 上提供稳健余量。
- **决策**：`recommended=false`、`adopted=false`、`published_artifact_modified=false`、`production_default_changed=false`、`root_cause_established=true`；`next_action` 记录保持 v4 仅诊断、不要把 `PrefillChunkTokens` 当作 12 GiB 显存修复，后续评估 ≥16 GiB 硬件、decoder 权重量化或分阶段 vision session 生命周期。

### 3. 门禁与检查（15 门禁，全部通过）

- 15 门禁固定顺序：`host_and_gpu_probe`、`artifact_binding`、`session_probe_strict_assignments`、`session_probe_production_options`、`embed_cpu_no_gpu_footprint`、`combined_load_matches_components`、`decoder_weights_dominate_load`、`engine_load_strict_gpu_fp16_v4`、`short_context_case_reproducible`、`long_context_chunk_matrix_outputs_exact`、`long_context_chunk_peaks_bounded`、`context_scaling_kv_plus_workspace`、`twelve_gib_peak_fits_device`、`engine_destroy_releases_gpu`、`production_code_unchanged`；**15/15 passed，`gate_all_passed=true`**。
- 阈值口径显式记录：embed 增量 ≤256 MiB；combined 组合差、engine 相对 combined、destroy 残留均 ≤512 MiB；decoder 载入增量 >7000 MiB 且大于 vision/embed；long chunk spread ≤512 MiB；12 GiB 门禁要求所有峰值 ≤12,282 MiB **且** long headroom <1024 MiB；`root_cause_established = passed>=12 && all_passed`（本阶段为 true，仅表示显存分段诊断结论成立，不表示已采纳/已解决 12 GiB 边界）。
- **诚实记录**：① runner 首轮因父子 JSON 解包 bug（未解包 `childResult` wrapper）产生 5/15 失败 draft（27,433 B / `46ba9e55…2e36`），修复后整轮重跑为 15/15（27,481 B / `354e4d08…08c3`）；② 随后为达到 `golangci-lint` 0 issues 删除空分支并再次整轮重跑，得到当前冻结报告 27,475 B / `59f6bb66…a05`（`generated_at=2027-01-02T01:57:45Z`）；③ 所有先前 draft 均作废，冻结报告始终由 runner 直接写出，未手改 JSON；④ checker 对 runner 的会话 options 字段做静态一致性比对，严格 EP 与图分配语义由 `strictAssignmentsOK` 与 graph assignment 结构独立复核。
- 冻结报告：`tools/vlm_m57/out/phase57_qwen3vl_4b_v4_memory_profile.json`，**27,475 B / SHA-256 `59f6bb66c94f4f91d59754b4b2ecd1b6fa09d3202e48f17e2b617919ea4aba05`**，schema `m57-qwen3vl-4b-v4-memory-profile-v1`、report_type `vlm_m57_qwen3vl_4b_v4_memory_profile`、runner_prefix `vlm4bmemprofile:`。
- 源码清单：`tools/vlm_m57/02_hash_sources.py` 生成 `tools/vlm_m57/out/phase57_source_manifest.txt`（schema `phase57-qwen3vl-4b-v4-memory-profile-source-manifest-v1`、roots `vision/vlm,tools/vlm_m57`（绑定 `vision/vlm` 零改动）、suffixes `.go,.py`、排除自引用 `memprofilecheck`）：**76 文件 / 25,819 行**，7,530 B / SHA-256 `464da4472868455287cb9f3687e2c8a8069197639cdcb6308b5efe758b1afa14`，aggregate `96f677d1788fae50aae21ae272acda1d634c636f2ed526ba4c23165debabc910`；`tools/vlm_m57/memprofile/main.go` SHA `b5e79f48…6283`，`tools/vlm_m57/02_hash_sources.py` SHA `323aa019…8e9`。
- 纯 Go checker：`tools/vlm_m57/memprofilecheck`（无 CGO / 无 Python/onnxruntime/ORT DLL/GPU 依赖，fatal prefix `vlm4bmemprofilecheck:`），严格 `DisallowUnknownFields` + 拒绝尾随 JSON + CR/字节长度/结尾 LF/SHA 校验；校验 schema/type/time/host/published/candidate/fixture 全部哈希与字节、probe_config options/engine config/caveat、4 个 session 场景顺序/描述/provider/profile/strict/EP 名/graph assignment、engine_load 执行字段、5 个 memory case ID/顺序/repeat/chunk/prompt/image/text/generated/prefill_chunks=ceilDiv、tokens 精确 `[1986,2168]` / `[785,2168]` 与 token SHA（小端 uint32 重算语义常量绑定）、GPU 采样字段与 peak 公式、analysis 全部派生量重算（median idle、各增量、KV exact `2*36*8*128*2` B/token、非 KV 残差、权重 MiB、headroom、假想 vision release、decoder share）、decision 标志与 next_action、15 门禁精确 ID/顺序/passed/detail/counts/`gate_all_passed`；校验 source manifest 头/条目数/严格排序/POSIX/roots/suffix/自引用/aggregate/逐文件哈希/行数；支持 `-report/-expected-sha256/-source-manifest/-repo-root/-manifest`（published 4B manifest 14,984 B / `5d71b019…d782` 绑定）。`main_test.go` 覆盖 149 项报告语义 mutation、17 项 source manifest 篡改、冻结字节/严格解码拒绝、门禁重算与端到端 `run()`。
- CI 在 Phase 56 段后、ORT multi-DLL matrix 段前新增 Phase 57 条件步骤：报告缺失 skip；存在时绑定冻结 SHA、source manifest、`-repo-root .`，本地 4B manifest 存在时追加 `-manifest`。
- `.golangci.yml` 未新增 Phase 57 豁免；`golangci-lint run ./tools/vlm_m57/...` 0 issues，`go vet` 与 `go test` 通过。

## 后果

- 正面：首次冻结 Qwen3-VL-4B fp16 contract v4 的显存分段证据：decoder fp16 权重占 engine 载入增量 90.7%（7983/8801 MiB）；vision session 仅 979 MiB、CPU embed 0 MiB；长上下文峰值 11,874–11,878 MiB，12 GiB headroom 仅 408 MiB；context 增长 2061 MiB 中 KV exact 759.375 MiB、非 KV 残差 1301.625 MiB；chunk 32..256 峰值 spread 仅 5 MiB；destroy 后残差 ≤512 MiB；全用例输出 token 精确。`production_code_changed=false`、无需生产改动。
- 负面/边界：单主机单 GPU 单制品（Windows x64 / RTX 4070 Ti 12 GiB / driver 621.47 / ORT 1.32.0），无 ≥16 GiB GPU 可复测；`nvidia-smi` 100 ms 整机采样含桌面背景显存占用、不支持进程归因且可能漏采亚 100 ms 尖峰；KV exact 为公式推导，非 KV 为残差推断而非逐分配归因；chunk 仅覆盖 32/64/128/256 与 repeat=2000，短上下文仅 chunk 256；未做量化/kernel profiler；mask decoder、WeVisOne-VL-2B 与 CPU-only 显存不在范围。10 条 limitations 全文见报告。
- 未改变：`vision/vlm/**` 生产代码零改动；`vision/wevisone`、`vision/qwen3vl`、`vision/vlm/eval`、`ort`、`vendor/`、`models/`、tokenizer、M6 golden、阈值、Phase 1–56 冻结报告与历史 m5/m6 源码清单均未改；published 2B/4B manifest 仍 contract v3，候选 v4 仍在仓库外未发布；`MaskThreshold` 迁移与 `min_pixels` 统一仍需用户决策。
