# Phase 57 报告：Qwen3-VL-4B contract v4 显存分段/边界量化诊断（12 GiB 长上下文峰值 11,874 MiB、15/15 门禁、纯诊断未采纳）

- **日期**：2027-01-02
- **范围**：在仓库外 Qwen3-VL-4B fp16 graph-contract-v4 候选制品上，通过父子双进程隔离探针量化：vision/embed/decoder 独立 session 与组合 session 的载入显存、生产 `qwen3vl.New` 载入显存、短/长上下文 Chat 运行时增量、chunk 32..256 峰值矩阵、Destroy 回收、12 GiB 设备 headroom 与分段归因；建立冻结报告、source manifest、纯 Go checker、ADR 0058 与 CI 校验。
- **结论（纯诊断、未改生产）**：`production_code_changed=false`、`adoption_status=memory_profile_evidence_only_not_adopted`、`recommended/adopted/published_artifact_modified/production_default_changed=false`、`root_cause_established=true`；**15/15 门禁通过、`gate_all_passed=true`**。4B v4 长上下文峰值由 decoder fp16 权重主导（7,983 MiB 载入增量，占 engine 载入增量 90.7%）；长上下文峰值 **11,874 MiB**（chunk 矩阵 11,873–11,878 MiB，spread 5 MiB），12 GiB 设备上 headroom 仅 **408 MiB**；context 增长 2,061 MiB 中 KV exact 759.375 MiB、非 KV/BFC 残差 1,301.625 MiB；chunk 32..256 调参无法提供稳健显存余量。需 ≥16 GiB GPU、decoder 权重量化或分阶段 vision session 生命周期。

## 1. 总体结果

- 环境：`windows/amd64`、Go 1.26.2、24 logical CPUs、NVIDIA GeForce RTX 4070 Ti 12,282 MiB、driver 621.47、ONNX Runtime 1.32.0、CUDA 12.9、`require_gpu` strict CUDA EP。
- 制品绑定：published `models/vlm/qwen3-vl-4b-onnx/manifest.json`（`5d71b019…d782`，14,984 B，contract v3）；candidate `../_vlm_m47/4b-v4`（manifest `e69b79bc…d353`，14,984 B，contract v4；record `5b8a72ab…d016`，5,435 B；decoder `6206130d…5b0c`，766,560 B；decoder data `40b4528e…9cf7`，8,044,544,000 B；vision data 829,947,904 B；embed data 777,912,320 B；weights `0b6fede7…d3209`）；model revision `Qwen/Qwen3-VL-4B-Instruct@ebb281ec70b05090aa6165b016eac8ec08e71b17`；`Variant=fp16` 且 manifest hash verify 开启。
- fixture 绑定：`small_96x64.png`（18,564 B / `c5d4fa12…eb3e`，96×64）。
- 冻结报告：`tools/vlm_m57/out/phase57_qwen3vl_4b_v4_memory_profile.json`，**27,475 B / SHA-256 `59f6bb66c94f4f91d59754b4b2ecd1b6fa09d3202e48f17e2b617919ea4aba05`**，`generated_at=2027-01-02T01:57:45Z`，schema `m57-qwen3vl-4b-v4-memory-profile-v1`、report_type `vlm_m57_qwen3vl_4b_v4_memory_profile`、runner_prefix `vlm4bmemprofile:`。
- 源码清单：`tools/vlm_m57/out/phase57_source_manifest.txt`，**76 文件 / 25,819 行**，7,530 B / SHA-256 `464da4472868455287cb9f3687e2c8a8069197639cdcb6308b5efe758b1afa14`，aggregate `96f677d1788fae50aae21ae272acda1d634c636f2ed526ba4c23165debabc910`；roots `vision/vlm,tools/vlm_m57`（绑定 `vision/vlm` 零改动），排除自引用 `memprofilecheck`。

### 1.1 汇总指标

| 实验 | 规模 | 关键实测（MiB / ms） | 结论 |
| --- | ---: | --- | --- |
| `session_vision` | 1 次隔离 session | child `684` → after `1,663` → post `859`；load `658.636 ms`；GPU 684→1663；CUDA EP strict 已验证；assignment 空 | vision session 增量 979 MiB |
| `session_embed_cpu` | 1 次 CPU session | `684` → `684` → `684`；load `4.612 ms`；CPU EP；GPU 恒 684 | embed 增量 0 MiB |
| `session_decoder` | 1 次 certified CUDA session | `684` → `8,667` → `859`；load `3128.018 ms`；CPU 438 / CUDA 3191 nodes | decoder 载入增量 7,983 MiB |
| `session_combined` | vision → decoder 同 engine | `684` → `9,469` → `859`；vision `667.439 ms`→1663；decoder `2983.909 ms`→9469 | combined 增量 8,785 MiB |
| `engine_load` | 生产 `qwen3vl.New` | child `684`；init `10736.61 ms`；after `9,485`；destroy `171.016 ms`；post `861`；GPU peak 9485 | engine 增量 8,801 MiB；strict CUDA fp16 v4 |
| `short_repeat200_chunk256` | 200 repeat / 686 tok / 3 chunks | total `247.399`；prefill `177.018` / decode `36.761`；after 9497 → post-run `9,813` → post-destroy `867`；GPU peak 9813 | tokens `[1986,2168]` exact |
| `long_chunk32` | 2000 repeat / 6086 tok / 191 chunks | prefill `57045.484` / decode `566.108`；after 9498 → post-run `11,861` → post-destroy `859`；GPU peak `11,873` | tokens `[785,2168]` exact |
| `long_chunk64` | 2000 repeat / 6086 tok / 96 chunks | prefill `27146.474` / decode `143.092`；after 9494 → post-run `11,877` → post-destroy `861`；GPU peak `11,877` | exact |
| `long_chunk128` | 2000 repeat / 6086 tok / 48 chunks | prefill `22993.876` / decode `39.533`；after 9491 → post-run `11,878` → post-destroy `860`；GPU peak `11,878` | exact |
| `long_chunk256` | 2000 repeat / 6086 tok / 24 chunks | prefill `24316.513` / decode `39.843`；after 9490 → post-run `11,874` → post-destroy `860`；GPU peak `11,874` | exact |
| 分段汇总 | 12 GiB 设备 | decoder 权重文件 `7,671.875 MiB`（7.49 GiB）；decoder 增量 `7,983`（share 90.705602%）；vision `979`；embed `0`；context 增长 `2,061`（KV exact `759.375`，non-KV `1,301.625`）；chunk spread `5`；long headroom `408` | 权重主导，12 GiB 余量极紧 |

### 1.2 逐组实测与口径

- **进程隔离**：每个 session/engine/memory 测量由父进程 spawn 全新子进程执行，父进程 100 ms 采样 `nvidia-smi --query-gpu=memory.used,memory.total`（整机口径），并在测量前后复核 published/candidate manifest 与 fixture 未变。子进程退出后父进程再采样 post-exit；`peak_mib = max(sampled_peak, child_start, after_load, post_run, post_destroy)`；`idle_gpu_mib` 取全部探针 `idle_before_mib` 的 median（本轮 684）。
- **session options**：common 7 项（`intra/inter threads=1`、sequential、GraphOptimizationLevelAll、`memory_pattern=false`、`cpu_memory_arena=false`、`use_device_allocator_for_initializers=1`）；strict CUDA 追加 `append_cuda_ep(arena_extend_strategy=kSameAsRequested,cudnn_conv_algo_search=HEURISTIC,use_tf32=0)`、`session.disable_cpu_ep_fallback=1`、`session.disable_prepacking=1`；decoder certified 追加 `session.record_ep_graph_assignment_info=1`、`session.disable_prepacking=1`、profiling 建后 `EndProfiling`；CPU embed 用 `cpu_common` 且不注册 CUDA EP。
- **decoder graph assignment**：`session_decoder` 与 `session_combined` 的 decoder 均报告 `{CPUExecutionProvider: 438, CUDAExecutionProvider: 3191}`（排序唯一）；vision/embed 不启用 graph assignment 记录（空数组），与 runner 会话配置一致。
- **生产 engine 执行配置**：`provider=cuda, strict_ep=true, vision=cuda, embed=cpu, decoder=cuda, fallback_reason="", variant=fp16, activation_dtype=float16, graph_contract_version=4`；`engine_load` 使用 chunk 1024、max_new 64、MaxTextLen 8192、system prompt 空、`EmbedOnGPU=false` 且 hash verify 开启。
- **Chat 用例**：所有 5 个用例 `repeat` 构造相同长上下文前缀，`temperature=0`、`max_new_tokens=2`、system prompt 空、`MaxTextLen=8192`、hash verify 开启；prompt tokens 由 text prompt + 70 image tokens 组成（short text 616 → total 686；long text 6016 → total 6086）；`prefill_chunks = ceilDiv(prompt_tokens, chunk)`（3/191/96/48/24）；所有用例生成 2 tokens、`finish_reason=max_new_tokens`，short tokens `[1986,2168]` / long tokens `[785,2168]` 及各自 SHA-256 与 Phase 48/50 一致。
- **显存分段推导**：
  - 12 GiB 总显存 12,282 MiB；decoder 权重文件 `8044544000 / 1024^2 = 7671.875 MiB`，decoder session 载入增量 `7983 MiB`，overhead `311.125 MiB`；engine 载入增量 `8801 MiB`，相对 combined `8785 MiB` 的 overhead 仅 `16 MiB`；decoder 占 engine 载入 `90.705602%`。
  - short runtime 增量 `9813 − 9485 = 328 MiB`；long runtime 增量 `11874 − 9485 = 2389 MiB`；long 相对 short 增长 `11874 − 9813 = 2061 MiB`。KV exact 按 `(6086 − 686) × 2 × 36 × 8 × 128 × 2 B = 759.375 MiB`，剩余非 KV/BFC 残差 `1301.625 MiB`。
  - chunk 峰值 `[11873, 11877, 11878, 11874]`：min `11873`、max `11878`、spread `5 MiB`（≤512 MiB 门禁）；long peak 取 chunk256 `11874`，short headroom `2469 MiB`，long headroom `408 MiB`；假想卸载 vision session 后 headroom `408 + 979 = 1387 MiB`（仅假设，未实现/未验证）。
  - 结论（报告 `analysis.conclusion` 数据驱动）：decoder fp16 权重占主导；context 增长为 KV + BFC workspace/fragmentation 混合；chunk 32..256 峰值平坦但最慢 prefill 约为最快 2.48×；12 GiB 上 chunk 调参无法提供稳健余量。
- **Destroy 回收**：所有 4 个 session 场景、`engine_load`、5 个 Chat 用例均成功销毁；`post_destroy_mib − child_start_mib` 均 ≤512 MiB（实际 0–188 MiB），销毁后进程退出 GPU 回落至 idle 附近（678–861 MiB）。

## 2. 实现与门禁

- runner：`tools/vlm_m57/memprofile/main.go`（父/子双进程、`-child-*` 内部入口、4 session 探针 + engine_load + 5 memory cases、100 ms GPU 采样、report 写出与前后制品校验；仅调用既有公开 API）；`tools/vlm_m57/02_hash_sources.py` 生成 source manifest（roots `vision/vlm,tools/vlm_m57`、suffixes `.go,.py`、排除自引用 `memprofilecheck`）。
- **15 门禁（全部通过，固定顺序）**：`host_and_gpu_probe`、`artifact_binding`、`session_probe_strict_assignments`、`session_probe_production_options`、`embed_cpu_no_gpu_footprint`、`combined_load_matches_components`、`decoder_weights_dominate_load`、`engine_load_strict_gpu_fp16_v4`、`short_context_case_reproducible`、`long_context_chunk_matrix_outputs_exact`、`long_context_chunk_peaks_bounded`、`context_scaling_kv_plus_workspace`、`twelve_gib_peak_fits_device`、`engine_destroy_releases_gpu`、`production_code_unchanged`；明细见冻结报告 `gate_checks` 与 ADR 0058。门禁 detail 例如 combined `combined_increment_mib=8785 decoder_increment_mib=7983 vision_increment_mib=979 engine_increment_mib=8801 tolerance_mib=512`、chunk `chunk_peak_spread_mib=5 max=512`、12 GiB `max_peak_mib=11878 gpu_total_mib=12282 long_headroom_mib=408 threshold_mib=1024`。
- **阈值口径声明**：embed 增量 ≤256 MiB；combined 与组件/engine 差值、destroy 残留 ≤512 MiB；decoder 增量 >7000 MiB 且大于 vision/embed；chunk peak spread ≤512 MiB；12 GiB 门禁要求全部 peak ≤12,282 MiB 且 long headroom <1024 MiB；这些均为诊断包络，不是生产 SLA。`root_cause_established = passed>=12 && all_passed` 仅表示显存分段诊断结论成立。
- **诚实记录（两轮作废 + 整轮重跑）**：① 初版 runner 父子 JSON 解包 bug 导致 5/15 失败 draft（27,433 B / `46ba9e55…2e36`），修复解包并显式拒绝 nil wrapper 后整轮重跑 15/15（27,481 B / `354e4d08…08c3`）；② 为达到 `golangci-lint` 0 issues 删除 runner 空分支后再次整轮重跑，得到当前冻结 27,475 B / `59f6bb66…a05`（`generated_at=2027-01-02T01:57:45Z`）；③ 早先 draft 全部作废，冻结 JSON 始终由 runner 直接写出，未手改；④ checker 对 `probe_config` session options 做静态字段比对，严格 EP/图分配由独立结构校验重算。
- 纯 Go checker `tools/vlm_m57/memprofilecheck`（无 CGO / 无 Python/onnxruntime/ORT DLL/GPU 依赖；fatal prefix `vlm4bmemprofilecheck:`）：严格 `DisallowUnknownFields` + 拒绝尾随 JSON + CR/字节数/结尾 LF/SHA 与 `-expected-sha256` 校验；校验 schema/report_type/runner_prefix/time/host/published/candidate/fixture 全绑定；校验 probe_config 三组 options/engine config/caveat；校验 4 个 session 场景顺序/描述/provider/profile/strict/EP 名/排序 graph assignment（decoder 必须同时含 CPU+CUDA 且 nodes>0）；校验 engine_load 执行字段；校验 5 个 memory case ID/顺序/repeat/chunk/prompt/image/text/generated/prefill_chunks=ceilDiv、tokens 精确值/SHA/GPU peak 公式/执行字段；校验 analysis 全部派生量（median idle、各增量、decoder 权重/overhead/share、KV exact 公式、non-KV 残差、chunk min/max/spread、headroom、假想 vision release）、conclusion 关键词、4 条 recommendations、10 条 limitations 关键词；校验 decision 标志/next_action；校验 15 门禁精确 ID/顺序/passed/detail/counts/`gate_all_passed`；校验 source manifest 头/条目数/严格排序/POSIX/roots/suffix/自引用/aggregate/逐文件哈希/行数；支持 `-report/-expected-sha256/-source-manifest/-repo-root/-manifest`（published 4B manifest 14,984 B / `5d71b019…d782` 绑定）。
- `main_test.go`：有效报告与冻结字节通过；149 项报告语义 mutation（覆盖 schema/host/artifacts/fixture/probe/sessions/engine/cases/analysis/decision/15 gates 各字段）；17 项 source manifest 篡改（CRLF/缺 LF/头 schema/roots/suffix/aggregate/files-lines/条目移除/格式/排序/重复/反斜杠/越界/坏 suffix/自引用/坏路径/坏哈希）；冻结字节篡改与严格解码（未知字段/尾随 JSON/坏 JSON）；门禁重算基准；端到端 `run()` 正常与失败路径；published manifest 绑定（存在时）。测试通过，`golangci-lint run ./tools/vlm_m57/...` 0 issues，`go vet` 通过。
- CI 在 Phase 56 段后、ORT multi-DLL matrix 段前新增 Phase 57 条件校验步骤：报告缺失 skip；存在时绑定冻结 SHA、source manifest、`-repo-root .`，本地 4B manifest 存在时条件追加 `-manifest`。
- **未改变**：`vision/vlm/**` 生产代码零改动；`vision/wevisone`、`vision/qwen3vl`、`vision/vlm/eval`、`ort`、`vendor/`、`models/`、tokenizer、M6 golden、阈值、Phase 1–56 冻结报告与历史 m5/m6 source manifest 均未改；published 2B/4B manifest 仍 contract v3，候选 v4 仍在仓库外未发布；`.golangci.yml` 未新增 Phase 57 豁免。

## 3. 限制与复现

- **限制（报告 `limitations` 全文 10 条，要点）**：
  1. 整机 `nvidia-smi memory.used` 100 ms 采样包含桌面/后台 GPU 占用（本轮 idle 约 0.67–0.69 GiB）且非进程归因；亚 100 ms 尖峰可能漏采。
  2. 单主机/单 GPU/单制品范围：Windows x64、RTX 4070 Ti 12 GiB、ORT 1.32.0、CUDA 12.9；无 ≥16 GiB GPU、多 GPU、driver/ORT 跨版本复测。
  3. 隔离 session 探针复现生产 session options（strict CUDA、disable_prepacking、device allocator for initializers、memory pattern off、CPU arena off、decoder profiling/EP graph record），但省略 post-load embed/decoder probe 运行与 mask session；engine_load 是生产路径参考。
  4. 候选 contract v4 位于仓库外，仅诊断、未发布未采纳、未改生产默认。
  5. KV exact 为 4B 配置（36 layers / 8 KV heads / head_dim 128 / fp16 K+V）公式推导；ORT BFC workspace/fragmentation 为残差推断，未逐分配归因。
  6. chunk 仅覆盖 32/64/128/256 @ repeat=2000（prompt 6086），短上下文仅 repeat=200/chunk=256；512/1024 与其他 repeat 由 Phase 48/50 既有证据覆盖。
  7. 假想 vision-release headroom 仅加上 vision session 实测增量，未实现/未验证卸载/重载；需要生产 API 改动。
  8. 桌面背景 GPU 占用可使绝对 MiB 漂移数百 MiB；门禁使用增量与有界容差而非绝对峰值。
  9. 未运行量化或 kernel profiler；建议由显存分解与 Phase 48/50 既有证据推导。
  10. mask decoder、WeVisOne-VL-2B 与 CPU-only 执行显存不在 Phase 57 范围。
- **本地复现命令**（需 ORT 1.32.0 CUDA DLL 与 CUDA 12.9 bin；输出写到仓库外/指定冻结路径）：
  - source manifest：`python tools/vlm_m57/02_hash_sources.py`
  - runner：`GOCACHE=E:/tmp-gocache go build -o C:/tmp/p57_memprofile.exe ./tools/vlm_m57/memprofile`；`export PATH="/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.9/bin:$PATH"`；`C:/tmp/p57_memprofile.exe -ort-lib "E:/study-place/Davidche/2026/raven/lib/onnxruntime-win-x64-gpu_cuda12-1.32.0/lib/onnxruntime.dll" -out C:/tmp/p57_report.json`（整轮约 4–6 分钟；需仓库外候选 `../_vlm_m47/4b-v4` 与 record）；复现后将 runner 输出冻结到 `tools/vlm_m57/out/` 并同步 SHA/字节常量。
  - checker：`go run ./tools/vlm_m57/memprofilecheck -report tools/vlm_m57/out/phase57_qwen3vl_4b_v4_memory_profile.json -expected-sha256 59f6bb66c94f4f91d59754b4b2ecd1b6fa09d3202e48f17e2b617919ea4aba05 -source-manifest tools/vlm_m57/out/phase57_source_manifest.txt -repo-root .`，本地存在 4B manifest 时追加 `-manifest models/vlm/qwen3-vl-4b-onnx/manifest.json`。
- **后续**：≥16 GiB GPU 或分层显存档位复测 Phase 50 24 例并重走门禁；contract v4 采纳/rollout 决策（仍需用户确认 `min_pixels` 口径）；decoder 权重量化/分阶段 vision session 生命周期；4B Phase 44 draft v3 量化签署；源权重侧复评；任务质量与正式 API 见 `doc/todo.md` 与 ADR 0058。
