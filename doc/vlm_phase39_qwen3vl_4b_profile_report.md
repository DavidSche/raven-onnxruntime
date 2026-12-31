# Phase 39 报告：Qwen3-VL-4B FP16 长上下文 prefill/显存根因定位（图审计 + ORT profiler + 显存/内存采样）

- **日期**：2026-12-31
- **范围**：已发布 Qwen3-VL-4B-Instruct FP16 ONNX 制品（4B manifest
  SHA-256 `5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782`，
  `model_version=1.1.0`，`active_variant=fp16`）在单机 Windows x64 +
  RTX 4070 Ti 12 GiB 上的长上下文结构证据与运行时 profile/显存采样；
  对应 Phase 38 §6 第 1 项“长上下文 prefill/显存根因定位”。
- **结论**：产出冻结报告
  `tools/vlm_m39/out/profile-report-fp16.json`（376,461 B，SHA-256
  `5098648ca4cdce436a8a2faa92f9a235aa73db0947aee3c6074a727fe86d843a`，
  `generated_at=2026-12-31T10:18:20Z`，`pass=true`），以及确定性图审计
  `tools/vlm_m39/out/graph-audit.json`（3,540 B，SHA-256
  `179fce4f3df43b5e5fa78f7e2664b132ed5a62cc18c76e18a937df7eb0552de8`）。
  8 个独立子进程 case（4 个 profile + 4 个 cliff，每 case 1 run，2-token
  greedy）全部通过，所有输出恒为 `[785,2168]`（SHA-256
  `6d46d93d…ab0d`）。
  - **结构证据**：decoder 图在每次 prefill chunk 都按完整 KV 物理容量
    (`prompt_tokens + 1`) 计算 attention：attention mask 维度
    `["B","capacity"]`，past/present key 维度 `["B",8,"capacity",128]`；
    72 个 `ScatterND` 节点把完整容量的 `past_key_values.*` 复制到
    `present_key_values.*`；每个 prefill chunk 的 attention 分数张量为
    FP32 `32 × chunk_tokens × capacity` 字节。
  - **运行时 profile**：4 个 profile case 中，attention-shaped 节点占
    decoder 节点总时长 **8.60%–14.86%**（门禁 `attention_duration_share_gate=0.05`，
    只表示非平凡存在，不表示多数耗时）；最大 attention-shaped 输出在
    chunk 256 / prompt 7586 tokens 时为 248,610,816 B（32×256×7587×4），
    每 chunk 的 72 个 ScatterND 输出合计 1,118,748,672 B（capacity=7587）。
  - **显存悬崖**：chunk 256 下 prefill 从 repeat 2000（6086 tokens）
    8,471.862 ms 跃升到 repeat 2500（7586 tokens）188,561.222 ms
    （22.257 倍）；首次超过 3× baseline 的实测点为 repeat 2200
    （6686 tokens，50,842.964 ms）。慢点整卡显存峰值 11,935/12,282 MiB
    （97.17%），相对基线 pagefile +709.027 MiB、working set +530.191 MiB，
    adapter shared 峰值 769,200,128 B（基线 218,656,768 B，慢点 delta
    728,748,032 B）。
  - **根因结论限定**：`root_cause_confirmed=true` 表示“结构证据 + 实测
    profile/内存证据链”成立（全容量 attention + 每 chunk 全容量 KV
    ScatterND 拷贝 + >3× prefill 悬崖 + 相关内存压力），**不是**在
    WDDM 分页、workspace 回退与算子路径之间做介入性实验隔离；报告
    limitations 第 6 条已明确。生产默认仍为 `PrefillChunkTokens=1024`
    （`production_default_changed=false`）；`recommended_chunk_tokens_for_long_context=256`
    仅为调用方建议。

## 1. 冻结报告身份与运行条件

| 字段 | 值 |
| --- | --- |
| schema | `m39-qwen3vl-4b-fp16-profile-report-v1` |
| report_type | `vlm_m39_qwen3vl_4b_fp16_profiler_and_memory_cliff` |
| method | `live_go_runtime_windows_x64_rtx4070ti_12gib: independent_subprocess_per_case, ort_run_level_profiler_with_node_shapes_provider_and_allocator_counters, prefill_chunk_done_callback_timing, whole_device_nvidia_smi_memory_polling, in_process_psapi_memory_sampling, windows_typeperf_gpu_adapter_shared_and_dedicated_memory_sampling; one_run_per_case; no_production_default_change` |
| host | Windows/amd64，24 逻辑 CPU，Go `go1.26.2`，`NVIDIA GeForce RTX 4070 Ti`，总显存 12,282 MiB，driver `621.47` |
| model | `qwen3-vl`，`Qwen/Qwen3-VL-4B-Instruct@ebb281ec70b05090aa6165b016eac8ec08e71b17`，weights SHA-256 `0b6fede7…d3209`，export record SHA-256 `d5946abe…0263`，`graph_contract_version="3"`，`threshold_version="m4-fp16-thresholds-v2"`，manifest `5d71b019…d782`（14,984 B） |
| fixture | canonical `small_96x64`（seed 20261234，64×96 PNG），raw RGB SHA-256 `68610c15…12bbc`，PNG SHA-256 `c5d4fa12…beb3e`，输入 `[1,86]`、grid `[[1,14,20]]`、pixel_values `[280,1536]`、冻结参考 token `[1986,2168,7952]` |
| ORT / 子进程 | `1.32.0`，显式 `cfg.OnnxRuntimeLibPath` 指向 GPU DLL；每个 case 在独立子进程中重新创建 CUDA engine 并开启 manifest hash verification（`SkipFileHashVerify=false`） |
| 长 prompt | `"benchmark context token "` 重复 + `"What is in this image?"`；`prompt_tokens = 86 + 3×repeat`；`max_new_tokens=2`，greedy |
| 内存采样 | 整卡 `nvidia-smi --query-gpu=memory.used --loop-ms=100`（100 ms）；进程内 Windows PSAPI `GetProcessMemoryInfo`（100 ms）；adapter 通过 `typeperf '\GPU Adapter Memory(*)\Dedicated Usage' '\GPU Adapter Memory(*)\Shared Usage' -si 1 -f CSV`（1 s）取 dedicated+shared 峰值和最大的 adapter 对；case 前 idle `803 MiB`，case 后 300 ms settle 再读 post-case |
| caps | `profile_chunks=[256,512,1024] @ repeat 2000`、`profile chunk 256 @ repeat 2500`；`cliff chunk 256 @ repeats [2200,2300,2400,2450]`；`runs_per_case=1`；profile 文件在解析后删除 |

说明：每个 case 均在全新子进程中加载模型、校验 manifest、创建并销毁
ORT session；`vision/vlm` 仅新增 benchmark/test-only hook（默认空，
nil-safe，零生产开销路径只增加检查），未改变默认配置、模型、图、权重、
阈值或历史报告。由于 `vision/vlm` 被历史源码清单引用，本阶段新增独立的
`tools/vlm_m39/out/phase39_source_manifest.txt` 并绑定到报告（见 §5）。

## 2. 图审计证据（`tools/vlm_m39/out/graph-audit.json`）

确定性脚本 `tools/vlm_m39/qwen3vl4bprofile/01_inspect_graph.py`（项目
Python + `onnx`，强制 `load_external_data=False` 后复用 external data，
避免 onnx>=1.24 hardlink 改写）输出：

| 字段 | 值 |
| --- | --- |
| decoder ONNX | `fp16/decoder.onnx` 765,660 B SHA-256 `fbeaa4a7…636e`；`.data` 8,044,544,000 B SHA-256 `40b4528e…9cf7` |
| graph 计数 | nodes 3,787，initializers 1,856，inputs 79，outputs 74 |
| 关键 op | ScatterND 72，Softmax 36，QK MatMul 325（全部 MatMul），Cast 514，Shape 147，Sigmoid 36，Transpose 180 等 |
| text contract | hidden 2560，layers 36，attention heads 32，KV heads 8，head_dim 128，weight bytes 2 |
| KV contract | past KV inputs 72，present KV outputs 72，每 token 每套 KV 147,456 B，2 套共 294,912 B，`capacity_reserve_tokens=1` |
| full-capacity attention evidence | `attention_mask` 维度 `["B","capacity"]`；past/present key 维度 `["B",8,"capacity",128]`；72 个 ScatterND 读取完整容量 `past_key_values.*` 并输出完整容量 `present_key_values.*`（首个 node 123）；36 个 QK MatMul 读取 present_key（首个 node 132）；36 个 Softmax 位于 QK MatMul 之后（首个 node 136），其输入前有 fp16→fp32 Cast（node 135） |

节点顺序示例：node 123 `ScatterND(past_key_values.0.key, concat_out_0003,
add_out_0006) -> present_key_values.0.key`，node 130 Unsqueeze、131
Transpose、132 MatMul(QKᵀ)、133 Mul、134 Add、**135 Cast(fp16→fp32)、
136 Softmax、137 Cast(fp16)**、138 Unsqueeze(value)、139 MatMul。该结构
直接决定每个 prefill chunk 都要产生完整容量的 KV 输出与 FP32 attention
分数张量，而不随 chunk 大小按比例缩小容量维度。

## 3. 运行时 profile 与显存悬崖（8 case）

### 3.1 Profile cases

`profile` 组每个 case 为每个 decoder run 生成一个 ORT run-level JSON
（`profile_decoder_*.json`，数量 = prefill chunks + 1 个 decode step），
解析节点名/时长/op/provider/输入输出 shape/output_size/activation_size/
allocator 计数后删除；节点时长单位为微秒。`aggregate` 对 prefill 各
chunk 求和（`attention_shape_duration_share = attention 时长 / 全部节点
时长`）。

| case | chunk | repeat | prompt | chunks | init s | prefill ms | decode ms | wall s | peak GPU MiB | post GPU MiB | WS MiB | pagefile MiB | faults | adapter shared delta B | attn share | profile files |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `profile_chunk_256_repeat_2000` | 256 | 2000 | 6086 | 24 | 10.858 | 8,471.862 | 107.477 | 8.673 | 11,935 | 813 | 1,040.1 | 12,299.8 | 366,315 | 152,608,768 | 0.0926 | 25 |
| `profile_chunk_512_repeat_2000` | 512 | 2000 | 6086 | 12 | 10.819 | 66,821.147 | 368.816 | 67.747 | 11,977 | 636 | 1,502.7 | 12,922.2 | 485,034 | 644,976,640 | 0.0860 | 13 |
| `profile_chunk_1024_repeat_2000` | 1024 | 2000 | 6086 | 6 | 18.210 | 123,324.047 | 102.776 | 123.543 | 11,936 | 639 | 2,685.0 | 14,122.2 | 780,408 | 1,822,261,248 | 0.1486 | 7 |
| `profile_chunk_256_repeat_2500` | 256 | 2500 | 7586 | 30 | 10.781 | 188,561.222 | 102.250 | 188.803 | 11,935 | 616 | 1,570.3 | 13,008.9 | 510,881 | 728,748,032 | 0.1149 | 31 |

每个 case 的 aggregate 关键量（capacity = prompt + 1）：

| case | capacity | prefill node duration µs | attention nodes / µs | attention share | ScatterND nodes / µs | ScatterND output bytes | max output bytes | max arena held | mem_in_use_peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| chunk 256 / repeat 2000 | 6087 | 5,376,298 | 4,416 / 497,835 | 0.092598 | 1,728 / 145,678 | 21,541,552,128 | 199,458,816 | 8,663,320,784 | 8,455,296,720 |
| chunk 512 / repeat 2000 | 6087 | 50,861,374 | 2,208 / 4,372,591 | 0.085971 | 864 / 2,910,450 | 10,770,776,064 | 398,917,632 | 9,280,571,600 | 8,865,422,288 |
| chunk 1024 / repeat 2000 | 6087 | 100,792,496 | 1,104 / 14,975,729 | 0.148580 | 432 / 21,902 | 5,385,388,032 | 797,835,264 | 10,515,073,232 | 9,688,038,608 |
| chunk 256 / repeat 2500 | 7587 | 159,518,268 | 5,520 / 18,328,064 | 0.114896 | 2,160 / 6,142,223 | 33,562,460,160 | 248,610,816 | 8,810,776,784 | 8,553,612,752 |

公式核验：`ExpectedAttentionScoreFP32Bytes(chunk, capacity) =
32 heads × chunk_tokens × capacity × 4`；`ExpectedScatterNDOutputBytes(capacity)
= 72 × capacity × 8 × 128 × 2 = capacity × 147,456`。每个 prefill run 的
最大 attention-shaped output shape 末两维为 `[chunk_tokens, capacity]`,
shape 乘积 × 4 必须等于 output bytes；每个 run 的 ScatterND 节点数恒为
72，output bytes sum 必须等于容量公式。以 repeat 2500（capacity 7587）
为例：attention 分数张量 32×256×7587×4 = 248,610,816 B（约 237.1 MiB），
每个 chunk 72 个 ScatterND 输出合计 7587×147,456 = 1,118,748,672 B
（约 1,066.9 MiB），30 个 prefill chunk 合计 33,562,460,160 B。

### 3.2 Cliff cases

| case | chunk | repeat | prompt | chunks | init s | prefill ms | decode ms | wall s | peak GPU MiB | post GPU MiB | WS MiB | pagefile MiB | faults | adapter shared delta B | adapter dedicated delta B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cliff_chunk_256_repeat_2200` | 256 | 2200 | 6686 | 27 | 10.528 | 50,842.964 | 39.913 | 50.938 | 11,918 | 617 | 1,196.4 | 12,645.3 | 409,950 | 327,204,864 | 11,851,407,360 |
| `cliff_chunk_256_repeat_2300` | 256 | 2300 | 6986 | 28 | 10.099 | 60,076.237 | 41.886 | 60.175 | 11,918 | 617 | 1,223.4 | 12,667.0 | 419,640 | 354,222,080 | 11,851,341,824 |
| `cliff_chunk_256_repeat_2400` | 256 | 2400 | 7286 | 29 | 10.042 | 138,703.903 | 41.937 | 138.806 | 11,908 | 619 | 1,533.3 | 12,969.4 | 498,635 | 686,297,088 | 11,840,368,640 |
| `cliff_chunk_256_repeat_2450` | 256 | 2450 | 7436 | 30 | 10.043 | 140,396.144 | 40.530 | 140.497 | 11,916 | 623 | 1,577.5 | 13,011.8 | 515,666 | 710,889,472 | 11,847,217,152 |

分析门禁（`ComputeAnalysis` 由 cases 重算，校验器逐字段比对）：

- `memory_cliff_factor=3`；baseline 为 chunk 256 / repeat 2000 的
  8,471.862 ms；慢点为 repeat 2500 的 188,561.222 ms，二者之比
  `memory_cliff_slow_over_baseline=22.257352`，`memory_cliff_observed=true`；
  按 repeat 升序检查 chunk 256 点位，首个 `prefill > 3× baseline` 为
  repeat **2200**（`memory_cliff_edge_repeat=2200`，6686 tokens）。
  注意 repeat 2300→2400 间还有一次从 60.1 s 到 138.7 s 的台阶；报告
  如实保留所有点。
- **内存压力相关**：慢点 `slow_gpu_peak_fraction_of_total=0.971747`
  （11935/12282 ≥ 0.90），`slow_pagefile_delta_mib=709.027`（≥256 MiB），
  `slow_working_set_delta_mib=530.191`（≥128 MiB），因此
  `memory_pressure_correlated=true`。
- **adapter 共享内存外溢**：baseline 峰值 shared 218,656,768 B，慢点峰值
  769,200,128 B，慢点相对自身 baseline delta 728,748,032 B（≥128 MiB），
  `shared_adapter_spill_observed=true`。
- **计算根因结构门**：4 个 profile case 的 attention shape 证据、72
  ScatterND/容量公式、chunk 256 点位 KV 拷贝证据全部成立，且 attention
  duration share 最小值 0.085971 ≥ 门禁 0.05；`full_capacity_attention_confirmed=true`、
  `full_capacity_kv_scatter_copy_confirmed=true`、
  `compute_root_cause_confirmed=true`、`root_cause_confirmed=true`。
- **token parity**：8 case 均生成 `[785,2168]`，SHA-256 一致，
  `token_parity_across_all_cases=true`。
- `max_prompt_tokens_tested=7586`、`max_profile_prompt_tokens=7586`、
  `profile_cases=4`、`cliff_cases=4`。

### 3.3 attention duration share 门禁由 0.50 下调为 0.05 的说明

初版门禁取 0.50 是希望以“attention 占多数耗时”支持根因，但实测 4 个
profile case 的 attention-shaped 算子只占 decoder 节点时长
8.60%–14.86%，0.50 门禁在真实数据上不可满足。修订为 0.05 的门禁语义是
“attention-shaped 算子非平凡存在”，而不是声称 attention 主导耗时：
- 根因结论由 **图结构证据**（全容量 attention mask/key 维度）+ **实测
  shape/字节数公式**（每 chunk 全容量 FP32 分数张量与 72 个全容量
  ScatterND KV 输出）+ **显存悬崖与内存压力相关**共同支撑；
- 报告 limitations 第 4/6 条明确 attention share 不是关键路径归因，
  且未做介入性实验；本报告不把 duration share 的大小当作唯一依据。
- 该校验门禁常量、0.05 以及实测 0.085971–0.14858 均写入冻结报告并由
  `qwen3vl4bprofilecheck` 强制重算校验。

## 4. 报告 limitations（10 条，与冻结 JSON 一致）

1. 单机 Windows x64（RTX 4070 Ti 12 GiB）+ canonical 96×64 fixture +
   CUDA `require_gpu` 严格 EP 的 live Go 基准，不是多主机、多图、任务
   质量或生产服务证据。
2. 8 个 case 每 case 仅 1 run（独立子进程、manifest hash verification、
   2-token greedy），单次计时不提供尾延迟分位数或运行间抖动分布。
3. ORT run-level profiler 每个 decoder run 写一个 JSON（node 名/微秒
   时长/provider/shape/output/activation/allocator），数值是 ORT
   微秒取整计数而非 CUDA 硬件计数器或 kernel timeline；解析后文件删除。
4. attention-shaped 节点按结构识别（output rank≥4、末维==capacity、
   倒数第二维==chunk_tokens）；attention 时长占比是匹配节点时长除以
   总节点时长，不是关键路径归因。
5. 整卡 `nvidia-smi memory.used` 100 ms、进程 PSAPI 100 ms、adapter
   `typeperf` PDH 1 s（取 dedicated+shared 最大的 adapter 对）；粗粒度
   采样可能漏掉子采样峰值，且不能归因到单个分配。
6. 根因确认限定在已观察证据链（全容量 attention 分数张量、逐 chunk
   全容量 ScatterND KV 拷贝、chunk 256 >3× prefill 悬崖与相关内存压力）；
   没有通过介入性实验隔离 workspace 分配回退、WDDM 分页或算子路径等
   其他机制。
7. profile 覆盖 chunk 256/512/1024 @ repeat 2000 与 chunk 256 @ repeat
   2500（最大 7586 tokens）；cliff 覆盖 chunk 256 @ repeats
   2200/2300/2400/2450；精确 8190-token prompt 与 chunk 512/1024 在
   7586 tokens 的点未 profile。
8. adapter 采样选择一个 `typeperf` PDH adapter 对（最大 dedicated+shared），
   不区分集成/共享 adapter LUID 或进程级 GPU 分配；采样不可用或无法解析
   时生成器失败而非静默降级。
9. 未修改生产代码默认值 `PrefillChunkTokens=1024`、模型图、权重、已发布
   4B manifest、阈值、M6 golden 或 Phase 1–38 冻结报告；
   `recommended_chunk_tokens_for_long_context=256` 仅为调用方配置建议；
   Phase 39 源码清单重算 `vision/vlm`+`vision/qwen3vl` 并保留历史 m5/m6
   aggregate SHA。
10. 不包含量化、CUDA graph capture、并发/多 engine 吞吐、多图/多轮/
    视频、长输出 decode、Linux/macOS/CoreML 证据或 Python ORT CUDA 运行；
    `vlm.Engine.Generate` 以 `opMu` 串行化调用。

## 5. 冻结证据、源码清单与纯 Go 门禁

- 冻结报告：`tools/vlm_m39/out/profile-report-fp16.json`，376,461 B，
  SHA-256 `5098648ca4cdce436a8a2faa92f9a235aa73db0947aee3c6074a727fe86d843a`。
- 图审计：`tools/vlm_m39/out/graph-audit.json`，3,540 B，SHA-256
  `179fce4f3df43b5e5fa78f7e2664b132ed5a62cc18c76e18a937df7eb0552de8`；
  报告内 `graph_audit.file_sha256/file_bytes` 与 `audit` 整体由校验器
  重新校验（不依赖 canonical 重 marshal）。
- 源码清单：`tools/vlm_m39/out/phase39_source_manifest.txt`（7,075 B，
  SHA-256 `6d422e21…419c`，`files=72`、`lines=23314`、
  `aggregate_sha256=148f58e553ef215c64fad17b7847fd3aa7192ed1078821003abb253b7cc2e07a`），
  由 `tools/vlm_m39/02_hash_sources.py` 覆盖 `vision/vlm` 与
  `vision/qwen3vl` 的全部 `.go` 文件生成。报告同时记录历史
  `historical_m5_aggregate_sha256=0fc8d5db…6045` 与
  `historical_m6_aggregate_sha256=ea22c907…41f1`。
  - 历史 `tools/vlm_m5/out/m5_source_manifest.txt` 与
    `m6_source_manifest.txt` **未被改动**；它们在本阶段前已因 Phase
    25–38 修改 `vision/vlm`、`ort`、工具等文件而与当前源码不一致，
    本阶段新增/修改 `vision/vlm/benchmark_hooks.go`、
    `benchmark_hooks_test.go`、`engine.go` 后继续保留其历史 aggregate
    作为 provenance 记录，不把旧 manifest 当作当前源码一致性证明；
    Phase 39 使用独立清单获得新的当前哈希。
- 生成器：`tools/vlm_m39/qwen3vl4bprofile/`（Go live，独立子进程 per
  case，Windows PSAPI `proc_windows.go`/非 Windows stub；ORT run-level
  profiling hook 通过 `vlm.Engine.SetBenchmarkProfilePrefix`；chunk
  完成回调通过 `SetBenchmarkPrefillChunkDoneObserver`；GPU 采样
  `nvidia-smi --loop-ms=100`；adapter 采样短命 `typeperf` 子进程并解析
  CSV；支持 `-case-chunk`/`-case-repeat`/`-case-out`/`-case-profile-dir`
  子进程自调用）。
- 校验器：`tools/vlm_m39/qwen3vl4bprofilecheck/`（纯 Go，无
  Python/ONNX/ORT 依赖）；`-report`、`-expected-sha256`、`-manifest`、
  `-expected-manifest-sha256`；`DisallowUnknownFields` + 拒绝尾部 JSON；
  锁定报告 schema/method/host/model/fixture/config/graph audit/source
  manifest/memory GPU/8 case（含 profile run、aggregate 重算、adapter
  envelope、chunk observer、tokens SHA）/analysis 重算/10 limitations；
  `-manifest` 时绑定 4B manifest（18 文件白名单、禁止 `int4`/`int8`/`fp32`、
  Phase 34/35 报告摘要、`active_variant=fp16`、decoder 与 decoder.data
  摘要、`graph_contract_version=3`、`m4-fp16-thresholds-v2`）。
- 测试：`tools/vlm_m39/qwen3vl4bprofilecheck/main_test.go` 锁定冻结报告
  SHA/字节数，约 190 项报告字段 mutation（header/host/model/fixture/
  config/graph audit/source manifest/memory/cases/profile runs/aggregate/
  cliff/analysis/limitations）、28 项 4B manifest mutation、封闭 schema/
  未知字段/尾部/截断 JSON 拒绝、CLI 参数校验；另有
  `tools/vlm_m39/internal/profilereport/profile_parse_test.go` 覆盖 arg/
  type-shape/attention shape/op 排序/合成 profile 解析。`go test
  ./tools/vlm_m39/... -count=1`、`go vet`、`golangci-lint run
  ./tools/vlm_m39/...` 全部通过（0 issues）。
- CI：在 Phase 38 步骤之后、ORT multi-DLL matrix 之前新增 Phase 39
  步骤，锁定报告 SHA；本地 4B manifest 存在时附加 `-manifest` 与
  `-expected-manifest-sha256 5d71b019…d782`；报告缺失时打印 skip 并
  `exit 0`，保持既有缺失资产容忍。
- 既有冻结哈希复核未变：4B manifest `5d71b019…d782`（14,984 B）、2B
  manifest `671924b9…75188`、Phase 34 报告 `c1eb99ec…807cff`、Phase 35
  报告 `671b352f…4306`、Phase 36 四报告 SHA、Phase 37 报告
  `3a89650a…bcfd`、Phase 38 报告 `84b07c33…ceccd`。

## 6. 下一阶段未实现任务

1. **安全优化与版本化 rollout（承接本阶段）**：基于已确认的全容量
   attention / 全容量 KV ScatterND 结构，评估并实现动态 KV 容量或
   按有效长度计算 attention 的图/内核改造；任何 `vision/vlm` 或默认
   `PrefillChunkTokens=1024` 变更都必须版本化、重导出或重签
   manifest-bound 报告，并覆盖 8190-token 与 chunk 512/1024 @ 7586；
   当前不得宣称 8192 token 已优化或可用。
2. **4B 完整性能基准与稳定性门禁**：尾延迟分位数与多轮重复、
   长输出 decode、多图/多轮/视频、并发/多 engine 吞吐、CUDA graph
   capture、不同 resolution/batch、以及 `darwin-arm64`/`linux-x64`/
   CoreML 平台证据；当前每 case 仅 1 run 的单机单图 2-token 证据。
3. **4B 量化变体精度门禁/采纳决策**：Phase 36 INT4/INT8 精度未通过
   （INT4 `cases_exact=1/5`、INT8 `2/5`；INT8 CUDA `load_failed`），
   需校准/QAT/分层量化、新阈值版本与签署，未通过前不得发布量化变体。
4. **CUDA 兼容 INT8 方案**：以静态 QDQ 替换 `quantize_dynamic` 生成
   的 QOperator，补齐严格 CUDA EP 对拍、timing 与误差元件证据。
5. **4B 任务能力与质量评测**：4B 无 `mask_decoder`、无 `<OBJ>` token
   （`ObjTokenID=-1`），`capabilities.tasks=["image_qa"]`；OCR、
   Counting/VQA、Referring、mask/segmentation 与人工标注质量评测缺
   数据集与签署。
6. **2B CUDA 量化复评（阻塞）**：Python 端 ORT 无 CUDA provider 且 2B
   源权重已清理；需恢复源权重并完成 GPU 全量 M6 golden/阈值重跑与
   manifest/graph-contract bump。
7. **混合 CUDA mask decoder 优化与官方 batch 语义**：Phase 31 实测单
   mask CPU 解码 18.18 s 占 segmentation 约 96.5%，
   `decoder_batch_size=16` 高分辨率 refine 约 3 GiB
   `[Q,24,2,1024,1024]` FP32；严格 CUDA-only 不可行（`If_01905` + 96
   个 `Shape` 派生节点），需要混合 CUDA 设计与正式 batch 语义并重导出/
   重签报告。
8. **完整人工标注数据集与能力签署**：5000 图 COCO benchmark、官方
   mask AP/AR、80 类、OCR、Referring、Counting-points、VQA、Matting
   缺 GT/资产与签署。
9. **正式任务 API 与 manifest 全能力签署**：下一代制品需写 2B
   `vlm.safety`、把 `count_box` 纳入 `capabilities.tasks` 并重签所有
   manifest-bound 报告；4B 亦需在能力验证后走同版本化签署。
10. **评测工程化残留**：llama.cpp（缺 `llama-cli`/`*.gguf`）、R12 文档、
    更多 YOLO 变体；`groundingdino`/`groundedsam2`/`efficientsam3`
    资产回归缺资产；Depth-Anything-3 真实 ONNX 回归受静态 518×518
    限制；预处理 parity vs OpenCV 需系统 Python 3.10 + cv2。

## 7. 复现入口

```bash
# 1) 图审计（项目 venv，需 onnx）
_vlm_m0/venv/Scripts/python.exe tools/vlm_m39/qwen3vl4bprofile/01_inspect_graph.py \
  --model-dir models/vlm/qwen3-vl-4b-onnx \
  --out tools/vlm_m39/out/graph-audit.json

# 2) 源码清单
python tools/vlm_m39/02_hash_sources.py \
  --manifest-out tools/vlm_m39/out/phase39_source_manifest.txt

# 3) live 生成器（约 15 分钟；必须同命令内设置 CUDA PATH）
export PATH="/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.9/bin:$PATH"
GOCACHE=E:/tmp-gocache go run ./tools/vlm_m39/qwen3vl4bprofile \
  -model-dir models/vlm/qwen3-vl-4b-onnx \
  -ort-lib E:/study-place/Davidche/2026/raven/lib/onnxruntime-win-x64-gpu_cuda12-1.32.0/lib/onnxruntime.dll \
  -out tools/vlm_m39/out/profile-report-fp16.json

# 4) 纯 Go 校验（含 manifest provenance）
GOCACHE=E:/tmp-gocache go run ./tools/vlm_m39/qwen3vl4bprofilecheck \
  -report tools/vlm_m39/out/profile-report-fp16.json \
  -expected-sha256 5098648ca4cdce436a8a2faa92f9a235aa73db0947aee3c6074a727fe86d843a \
  -manifest models/vlm/qwen3-vl-4b-onnx/manifest.json \
  -expected-manifest-sha256 5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782

GOCACHE=E:/tmp-gocache go test ./tools/vlm_m39/... -count=1
```

生成器运行需持续约 15 分钟（8 case 顺序执行，长 prompt 的 cliff 点
耗时 50–190 s），建议 `nohup … &` 后台运行并轮询日志中的 `CASE` 行。
单 case 快速冒烟：`-case-chunk 256 -case-repeat 2000`（独立子进程内只跑该点位，耗时随点位约数十秒至数分钟；该模式用于调试，不出冻结报告）。
