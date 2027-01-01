# ADR 0048: 运行时侧动态长度 KV 与 contract v4（精确长度 KV/attention_mask、ScatterND→Concat 图重写、2B/4B parity 与 4B 长上下文证据）

- **状态**：Accepted
- **日期**：2027-01-01
- **适用阶段**：Phase 47（承接 Phase 39 §6.1 与 Phase 46 后续“动态 KV 容量/有效长度 attention”，在仓库外临时候选图与现有 `vision/vlm` 运行时上实现并验证 graph contract v4）

## 背景

1. Phase 39 审计确认已发布的 2B/4B v3 decoder 图在每一层用 `ScatterND(past, indices, updates)` 写入**全容量** KV cache（2B 56 个、4B 72 个），`attention_mask` 为静态 `[B, capacity]`；在 4B repeat=2500（7586 prompt token，chunk 256）长上下文场景中，全容量 KV 写与容量形状注意力导致 prefill 188.803 s、峰值显存 11935 MiB（接近 12 GiB 卡 97.17% 悬崖）。
2. Phase 46 后续清单明确要求“动态 KV 容量或有效长度 attention mask、`present` 只写有效区”，并强调涉及 `vision/vlm` 或默认 chunk 的变更必须版本化、不得改写既有冻结报告/阈值/manifest。
3. 约束：不写 `models/`、不修改 2B/4B 已发布 manifest（`671924b9…75188` / `5d71b019…d782`）、ONNX 图/权重、M6 golden、阈值与 Phase 1–46 冻结报告；所有候选图与临时产物只写仓库外目录；`vision/vlm` 变更版本化为新 graph contract 4，保留 v3 默认行为；`ort` 保持零 CGO；`tools/vlm_m1/_onnx_builders.py` 不改。

## 决策

### 1. graph contract v4 与 Python 图转换工具

- `vision/vlm/manifest.go` 新增 `DynamicKVGraphContractVersion = 4` 与 `IsSupportedGraphContractVersion`（支持 **3 与 4**）；`SupportedGraphContractVersion` 仍为 3（既有 manifest 默认不变），新版本校验仍拒绝其他值（消息 `vlm: unsupported graph_contract_version %d (want %d or %d)`）。
- 新增 `tools/vlm_m47/dynamickv/convert_graph.py`（schema `m47-dynamic-kv-graph-conversion-v1`）：在仓库外目录用 hardlink 复用未变资产，只重写 decoder 图与 manifest 元数据：
  - 将每个 KV 更新的 `ScatterND(past, shared_indices, updates)` 替换为 `Concat(past, updates, axis=2)`（输出名 `DynamicKVConcat_present_key_values_<N>_{key,value}`），并剪除共享索引链中死后端节点；
  - 将 `attention_mask` 输入设为符号形状 `["B", "mask_len"]`，past K/V 输入设为 `["B", 8, "past_len", 128]`，present K/V 输出设为 `["B", 8, "present_len", 128]`；
  - 要求图内所有 ScatterND 均为同后缀 KV 更新、输出图无剩余 ScatterND、转换后 external data 哈希未变；拒绝非 separate-embedding 或未知拓扑（fail closed）；
  - 输出 manifest 置 `graph_contract_version=4`，并收敛为被转换的变体（2B fp16 转换后移除未转换的 fp32 variant、`verified_precisions=["fp16"]`）；源制品只读且不修改。
- 仓库外转换产物（未入库、未发布）：
  - 2B：`decoder.onnx` 540,786 B / `80ab094c…5d21a`，out manifest 19,185 B / `1133cac0…10cd2`；nodes 2963→2952（pruned 11）、replaced 56、output ScatterND 0、Concat 56（axis=2）；conversion record 4,638 B / `4f743db3…792b6`。
  - 4B：`decoder.onnx` 766,560 B / `6206130d…35b0c`，out manifest 14,984 B / `e69b79bc…d353`；nodes 3787→3776（pruned 11）、replaced 72、output ScatterND 0、Concat 72（axis=2）；conversion record 5,435 B / `5b8a72ab…e016`。

### 2. 运行时双模式（v3 全容量 KV + v4 动态长度 KV）

- `vision/vlm/kv_cache.go` 增加动态模式状态（`dynamic` / `pastKV`）、精确长度 KV 输出绑定与旧 past 生命周期管理；`engine.go` 在 `usesDynamicKV()` 时走 `runDecoderDynamicBinding`，以 `IoBinding.BindOutputToDevice(cache_output_memory_info)` 将 KV 输出直接绑定到设备，采用**精确长度** present 作为下一步 past，步骤完成后销毁旧 past；非绑定 fallback 路径同样支持。
- v4 每步固定语义：`attention_mask` 长度 = `past_seq_len + seq_len`，past K/V = `[1,num_kv_heads,past_seq_len,head_dim]`，present K/V = `[1,num_kv_heads,past_seq_len+seq_len,head_dim]`；v3 保留原 `ensureCapacity`/全容量路径与默认行为，未启用 v4 的调用方零变化。
- 运行时对 v4 状态做 fail-closed 校验（`decoder: dynamic KV cache has past state at pastLen=0`、`decoder: dynamic KV cache has no past state at pastLen=%d`、`decoder KV cache: ensureCapacity called in dynamic mode`、missing output memory info 等），并保留 `kvInitialDecodeReserve=512`、v3 `nextKVCapacity` 2× 语义。
- 新增 `vision/vlm/dynamic_kv_test.go`（4 个测试）并调整 `vision/vlm/engine_real_test.go` 的 `checkExecutionInfo` 以接受 3/4 受支持版本；`vision/vlm/...` 全部测试通过。

### 3. 证据口径：不新增阈值，复用既有 M4 FP16 预算

- 2B parity：CUDA（`require_gpu` strict CUDA EP，chunk 128）与 CPU（`cpu_only`，chunk 256）各覆盖 M1 golden 的 **9 个贪心生成夹具**（`teacher_obj` 仅用于 hidden 采集，`generationCases2B=9`）加 1 个 teacher-forced `<OBJ>` pre-norm hidden 采集（`obj_capture_square`，`token_index=184`，len 2048）。
- **token 判定**：复用既有 M4 FP16 坐标 token 容差（坐标区间 `151669..152669`，max delta 2）；`tokens_equal`/`all_tokens_exact` 作为观测字段保留。实测 CUDA 上 8/9 逐位相同，`multi_5obj_480x480` 的 v3 baseline 与候选仅两个坐标 token 差 1（且 v4 candidate 与 golden 31 token 全逐位相同）；CPU 9/9 逐位相同；均 `all_tokens_close=true`、`all_golden_close=true`。
- **hidden 判定**：因 v4 精确长度 KV 可能改变 CUDA reduction tiling，`<OBJ>` hidden 不做逐位 SHA 相等，复用既有 M4 FP16 hidden 预算（`atol=0.8`、`rtol=0.01`、`scale_rtol=0.005`、mean `atol=0.2`/`rtol=0.002`、`cosine>=0.9999`、`max_excess_ratio<=1.0001`；`reference_absmax≈1398`）。实测 baseline/candidate 均 `within_budget=true`（`max_abs_diff=1`；CUDA mean 0.127686 / excess 0.080692 / cosine 0.999996982；CPU mean 0.049009 / excess 0.052507 / cosine 0.999999461）。
- 4B parity：CUDA strict EP、chunk 128，3 个 prompt（`simple_image_qa_16`、`count_question_8`、`repeated_prefix_repeat100_8`）baseline v3 vs candidate v4 全部 token 精确相等，其中 repeat100 强制 4-chunk prefill。
- 4B 长上下文：在**独立子进程**中对齐 Phase 39 同 prompt 口径（`SystemPrompt=""`、`MaxTextLen=8192`、`MaxNewTokens=64`，repeat 2500、chunk 256、max_new 2），由父进程以 `nvidia-smi memory.used` 100 ms 轮询采样整卡显存。
- 冻结报告 `tools/vlm_m47/out/dynamic-kv-report.json`（schema `m47-dynamic-kv-report-v1`，report_type `vlm_m47_runtime_dynamic_kv_contract_v4_evidence`）31,720 B / SHA-256 `9477d64fdc07bbd045240ec7d9902fc8fb2b09a3861512090ea3be860d8f44c2`，`generated_at=2027-01-01T03:25:23Z`。

### 4. 纯 Go 校验器与源码清单版本化

- 新增 `tools/vlm_m47/02_hash_sources.py`（schema `phase47-dynamic-kv-source-manifest-v1`，roots=`vision/vlm,vision/qwen3vl,tools/vlm_m47`，suffixes=`.go,.py`，排除自引用 checker 目录 `dynamickvcheck`），生成 `tools/vlm_m47/out/phase47_source_manifest.txt`（header 5 行 + 76 条目，共 81 行，无 CRLF；聚合 SHA `ae1f9ecb…dbec6f`）。每次修改被哈希源码后必须重跑脚本。
- 新增 `tools/vlm_m47/dynamickvcheck`：纯 Go、无 CGO；严格字段校验（`DisallowUnknownFields` + 拒绝尾部 JSON），锁定报告 SHA/bytes、运行时契约、2B/4B 发布制品身份、2B/4B 全部转换记录字段与符号形状、`runtime_sources` 5 项 SHA、2B CPU/CUDA 9 条比较与 hidden 指标、4B 3 条比较、长上下文 child 结果与 GPU 采样、17 项 gate detail、未采纳/候选状态与 6 条 limitations，并锁定 source manifest schema/files/lines/aggregate 与必需路径；支持 `-expected-sha256`、`-manifest-2b`/`-expected-2b-manifest-sha256`、`-manifest-4b`/`-expected-4b-manifest-sha256`、`-source-manifest`/`-repo-root`。
- `tools/vlm_m47/dynamickvcheck/main_test.go`：冻结报告严格校验、未知字段/尾随 JSON 拒绝、约 190+ 项报告 mutation、2B/4B manifest 绑定与篡改拒绝、source manifest 绑定/篡改/源码漂移拒绝与 helper 断言；`go test` 通过。CI 在 Phase 46 校验段后、ORT multi-DLL matrix 段前新增 Phase 47 步骤：报告缺失 skip，存在时用冻结 SHA + source manifest + `-repo-root .` 校验，并在本地 manifest 存在时附带 SHA 绑定。

### 5. 结果（17/17 gate 通过，候选验证但未发布）

- 冻结报告：`gate_all_passed=true`、17/17 gate 通过、`recommended=true`、`adopted=false`、`adoption_status=gate_passed_candidate_verified_not_published`、`published_artifact_modified=false`。
- 2B CUDA/CPU：9/9 生成在 FP16 token 容差内、golden close 全部通过、multi-chunk 已执行（CUDA max chunks=3，CPU max chunks=2）、hidden 预算通过；2B CUDA 9/9 中 8/9 与 baseline 逐位相同（`multi_5obj_480x480` 仅两个坐标 token 差 1，tolerance 通过），CPU 9/9 逐位相同。
- 4B CUDA：3/3 prompt token 逐位相等、multi-chunk 已执行；长上下文 child 在 10,824.835 ms 初始化后以 93,811.799 ms prefill + 309.732 ms decode 完成（total 94,170.267 ms），tokens `[785,2168]` 与 Phase 39 一致，prompt_tokens=7586、image_tokens=70、prefill_chunks=30、finish_reason=`max_new_tokens`；1054 个 GPU 采样点 peak=11,867 MiB（idle 1033 / post 1024）< Phase 39 的 11,935 MiB，wall 94.170 s < 188.803 s（约 2.0×，此前临时探查 407.8 ms vs 1.395 s 的 3.4× 仅属小规模 decode 观察，不作为冻结门禁判据）。
- 2B/4B 已发布 manifest、decoder 图、external data、权重、阈值、M6 golden 与 Phase 1–46 冻结报告全部未修改；候选图与 manifest 仅在仓库外目录、未提交未发布。

## 后果

- 正面：在不改源模型与已发布制品的前提下提供可版本化的动态长度 KV 图契约与运行时双模式支持，显著降低 4B 长上下文 prefill 时间与峰值显存；全部证据由冻结报告 + 纯 Go checker + 源码清单门禁可复现校验。
- 负面/后续：adoption 仍待独立 rollout 流程（候选未发布、已发布 manifest 仍为 v3）；尚未覆盖 chunk 512/1024 @ 7586 token、精确 8190-token prompt、repeat 2000/2200、并发/多 engine、batch>1、CUDA Graph、跨平台与任意模型拓扑；converter 只支持已审计的 separate-embedding KV ScatterND 拓扑；2B 转换后 fp16 candidate manifest 去掉 fp32 variant，且 `active_variant` 仍保持 fp16 语义仅在候选副本中体现。
- 未改变：`vision/vlm` 对 v3 的默认行为；`ort` 零 CGO；`vendor/`、`tools/vlm_m1/_onnx_builders.py`、`vision/wevisone` 生产代码、`vision/vlm/eval`；`tools/vlm_m5`/`m6` 冻结源码清单；Phase 1–46 报告与阈值。
