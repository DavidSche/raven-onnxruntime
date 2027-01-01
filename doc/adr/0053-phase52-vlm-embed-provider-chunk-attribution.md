# ADR 0053: WeVisOne-VL-2B embed placement neutrality, fixed-vision/embedding decoder delta, and chunked-prefill attribution

- **状态**：Accepted
- **日期**：2027-01-01
- **适用阶段**：Phase 52（承接 Phase 51 的 CPU↔CUDA / v3-v4 归因，进一步拆分 embed 与 decoder provider、注入路径、chunked prefill 与 KV 边界；不修改已发布制品、ONNX 图、权重、M6 golden、阈值与 Phase 1–51 冻结报告）

## 背景

1. Phase 51 已完成 vision tower 与 embed+decoder 的 provider 分解，但未拆分 `embed_tokens.onnx` 与 decoder；也没覆盖 `EmbedOnGPU=true`（embed 走 CUDA EP）与多 chunk 尺寸（64/128/256）的逐 chunk embeddings/logits/hidden/KV 及 KV 前缀边界。
2. Phase 51 还留下两个待确认问题：(a) `EmbedOnGPU` 放置是否数值中性（能否把 embed 从 CPU↔CUDA decoder 差异中排除）；(b) chunked prefill 的 CUDA 敏感性从哪个 chunk/层开始，是否由 tokenization/preprocess/vision/embed 引起。
3. 约束：不修改 `vision/wevisone` 生产代码、`vision/vlm/eval`、任何已发布 manifest/ONNX/权重/tokenizer/golden、Phase 1–51 冻结报告与阈值；候选 v4 制品保持仓库外只读（`_vlm_m47/2b-v4`）；新增独立版本化目录 `tools/vlm_m52/` 与仓库外运行产物 `_vlm_m52/`；本阶段是**纯诊断证据**，不发布、不推荐、不改变生产默认。

## 决策

### 1. 运行时诊断入口（`vision/vlm/benchmark_prefill_attrib.go`）

- 新增独立导出诊断入口 `(*Engine).BenchmarkPrefillAttribution(ctx, img, req, opts)`（不改 `BenchmarkPrefillDiagnostics` 签名，保持 Phase 51 checker 兼容）：
  - `PrefillAttributionOptions{KVLayers []int; Vision *PrefillVisionOverride; Embeddings []float32}`，支持 vision override 与预计算 embeddings 注入；
  - `PrefillAttribution` 内嵌 `PrefillDiagnostics`，新增 `EmbeddingInjected` 与 `Chunks []PrefillChunkAttribution`（每 chunk 的 `Index/Start/End/PastLen/MaskLen`、embedding slice、末位 logits/hidden、该 chunk 后的 KV 观测）；
  - 注入 fail-closed 校验：长度必须为 `seqLen*hiddenSize`、必须全 finite、vision override 必须带图；无图或长度/有限性不合法时直接报错；
  - `MaskLen` 口径：v3 固定容量 `kvCache.capacity`、v4 动态长度 `chunk.end`；`PastLen=chunk.start`。
- 新增 `vision/vlm/benchmark_prefill_attrib_test.go`（4 个单测）覆盖错误注入/形状/有限性/无图 vision override 与 chunk/KV 观测；`go test ./vision/vlm -count=1` 通过。

### 2. Phase 52 runner 与 27 次运行

- 新增 `tools/vlm_m52/embedattrib/main.go`（schema `m52-prefill-embed-attribution-report-v1`、report_type `vlm_m52_prefill_embed_provider_chunk_attribution`、runner prefix `embedattrib:`）：
  - 单 golden case `multi_5obj_480x480` 与 Phase 51 相同（fixture `4178b172…33b6` / 3,409 B；golden `16dd06cf…f99a` / 336,271 B；input 260 tokens、225 visual tokens；期望 top-1 `152670`）。
  - published 2B fp16 contract v3（manifest `671924b9…75188` / 19,618 B、decoder `bfae902a…1fa26` / 540,302 B、data `8f72a72a…5282` / 3,443,949,568 B）与仓库外 Phase 47 contract v4 候选（manifest `1133cac0…10cd2` / 19,185 B、decoder `80ab094c…5d21a` / 540,786 B、共享 data；record `4f743db3…792b6` / 4,638 B），运行前后双制品哈希/大小未变。
  - 共 **27 次运行**（每配置只保留一个 engine 以规避 12 GiB 显存；`MaxNewTokens=1`、greedy top-1）：
    - 单 chunk（8192）基线 6 次：v3 CPU / v3 CUDA-ecpu / v4 CPU / v4 CUDA-ecpu / v3 CUDA-egpu / v4 CUDA-egpu（`ecpu` = `EmbedOnGPU=false`，`egpu` = `EmbedOnGPU=true`）；
    - chunk sweep 12 次：{v3,v4} × {cpu,cuda} × {64,128,256}（chunks 5/3/2）；
    - `v3_cuda_chunk128_egpu` 1 次（chunk 128 + embed CUDA）；
    - 交叉注入 7 次：`v3_cpu_vision_cuda`、`v3_cpu_vision_cuda_emb_cpu`、`v3_cpu_vision_cuda_emb_gpu`、`v3_cuda_vision_cuda`、`v3_cuda_vision_cuda_emb_cpu`、`v3_cuda_vision_cuda_emb_gpu`、`v3_cuda_vision_cpu`；
    - fresh-engine v3 CUDA ecpu 复跑 1 次。
  - 运行 invariant：`prompt_tokens=260`、`image_tokens=225`、`KVStorageLen=260`、6 个 KV 观测（层 0/13/27 key/value，最终 shape `[8,260,128]`，每 chunk shape `[8,chunk.End,128]`）、`len(VisionDeepstack)=3`、embeddings `260×2048`、logits `152680`、hidden `2048`、v3 mask 恒 `[260]×chunks`、v4 mask 累进 `[64,128,192,256,260]`/`[128,256,260]`/`[256,260]`/`[260]`。
  - **25 组 comparison**（12 组基础 + 12 组 `chunk_<contract>_<provider>_<n>` + 新增 `cross_v3_decoder_fixed_vision_embed`）；**12 行 chunk_rows**（每行含 per-chunk embedding 切片、KV 前缀对比）；**40 组 chunk embedding slice diff**；**7 条 limitations**。
  - 11 项 `runtime_sources` 锁定当前源码 SHA（runner 与 `vision/vlm` 诊断/运行路径）；`tools/vlm_m52/02_hash_sources.py` 生成 source manifest（schema `phase52-embed-attribution-source-manifest-v1`、roots `vision/vlm,vision/qwen3vl,tools/vlm_m52`、suffixes `.go,.py`、排除 checker 目录）。
- 诚实性纪律：首轮 draft1 因 run ID 命名 bug（`v3_cuda_single` vs `v3_cuda_single_ecpu`）作废；draft2 完整跑完后暴露 3 处 gate 口径 bug：`decoder_provider_delta_with_cpu_vision_observed` 错误要求 embeddings exact（实际 `embed_tokens.onnx` 以 image_features 为输入，vision 特征不同会传递到 embeddings），`total_provider_delta_observed` 同样错误要求 embeddings exact，`cuda_chunk_first_prefix_divergence_observed` 用 6/6 期望而实际统计口径是 6/12 行（CPU 6 行 exact、CUDA 6 行 non-exact）。修复方式：新增固定 vision+embedding 的 CPU-vs-CUDA decoder 对比 `cross_v3_decoder_fixed_vision_embed`（隔离 decoder provider），修正 total/prefix 口径，**整轮重跑 27 次**得到最终 22/22；draft1/draft2 报告与日志仅留仓库外 `_vlm_m52/`，未入库未冻结。

### 3. 观测结果（冻结报告）

- 冻结报告：`tools/vlm_m52/out/prefill-embed-attribution-report.json`，544,440 B，SHA-256 `5d0f9a524b794e6cae3bbad8f393c1c06f88f98da1b9895348a2da19c4cc7596`；`generated_at=2027-01-01T09:16:50Z`；`gate_all_passed=true`、22/22、`recommended=false`、`adopted=false`、`adoption_status=diagnostic_evidence_only_no_publish`、`published_artifact_modified=false`、`production_default_changed=false`。
- **embed 放置数值中性**：
  - v3/v4 单 chunk：`v3_cuda_single_ecpu` vs `egpu`、`v4_cuda_single_ecpu` vs `egpu` 的 embeddings/logits/hidden/KV/vision 全 bitwise exact（`max=0`）；
  - `v3_cuda_chunk128` vs `v3_cuda_chunk128_egpu` 同样全 exact，且逐 chunk outputs exact；
  - CPU engine：原生计算 embeddings vs 注入等价 embeddings、注入 CPU-embed vs GPU-embed 均全 exact；CUDA engine：vision override 与注入 CPU/GPU embed 均全 exact；
  - `EmbedOnGPU=true` 时 `ExecutionInfo.EmbedProvider=cuda` 且 strict CUDA EP 仍成立；`EmbedOnGPU=false` 时 embed provider 恒 `cpu`；mask provider 恒 `cpu`。
- **注入 provenance**：7 组交叉注入的 vision features + deepstack[0..2] 与对应源 run 哈希逐位相同；embedding 注入时 embeddings 摘要与源 run 逐位相同（`vision_and_embedding_injection_provenance`）。
- **关键修正（embed 与 vision 的依赖关系）**：`embed_tokens.onnx` 的输入包含 vision features，因此跨 provider 注入 vision 后 embeddings 也会随 image_features 变化（`provider_v3_total` embeddings max `0.296875`，与 vision features max 相同）；"embed 放置中性" 只表示在相同输入下 embed 在 CPU/CUDA 上输出逐位相同，不代表 embeddings 与 vision provider 无关。
- **decoder provider delta（固定 vision + embedding）**：`v3_cpu_vision_cuda_emb_cpu` vs `v3_cuda_vision_cuda_emb_cpu`（同一注入 CUDA vision 与同一注入 CUDA-embed embeddings）：embeddings/vision/deepstack 全 exact，logits max `0.03515625`、cosine `0.999999272`、top-1 同 `152670`，hidden max `0.6875`，KV 非 exact；证明 decoder provider 自身差异存在且与 vision/embed 解耦。
- **总 provider delta 与 vision 贡献**：
  - CPU vs CUDA 总 logits max `0.03515625`、cosine `0.999999228`、top-1 同；vision features max `0.296875`、cosine `0.999912`；embeddings 随 vision 非 exact（max `0.296875`）；hidden max `0.6796875`；
  - CPU decoder + CUDA vision logits max `0.015625`（cosine `0.999999798`）；CUDA decoder + CPU vision logits max `0.04296875`（cosine `0.999998900`，hidden max `1.09375`）。
- **chunked prefill**：
  - CPU：v3/v4 × chunk 64/128/256 共 6 行全部与单 chunk baseline bitwise exact（logits/hidden/embeddings/vision/KV 全 exact，`cpu_chunk_exact_count=6/6`）；
  - CUDA：6 行全部 logits 非 exact、top-1 相等、cosine ≥ 0.999（`cuda_chunk_sensitive_count=6/6`），v3 max `0.048828125`(64)/`0.046875`(128)/`0.0390625`(256)，v4 max `0.052734375`(64)/`0.05078125`(128)/`0.0390625`(256)；embeddings/vision 仍全 exact（说明 tokenization/preprocess/vision/embed 与分块无关，差异来自 decoder/KV/chunk 执行）；
  - `chunk_embedding_slice_exact_count=40/40`：每个 chunk 的 embedding slice 与单 chunk baseline 对应区间逐位相等；
  - CUDA final KV 层边界模式：chunk64 时各层（0/13/27）KV 全非 exact；chunk≥128 时层 0 KV exact，层 13/27 恒非 exact（v3/v4 一致）；
  - first-chunk KV prefix：CUDA 6 行首 chunk 前缀均含非 exact 差异；CPU 6 行全 exact（`first_chunk_kv_prefix_non_exact_count=6/12`）。报告只定位到 chunk/层边界，未 instrument CUDA kernel 内部机制。
- **确定性**：fresh-engine `v3_cuda_single_ecpu_fresh` 与基线 logits/hidden/embeddings/vision/KV/chunk outputs 全 exact（`fresh_engine_determinism_exact`）。

### 4. 门禁与冻结资产

- 22 项 gate 全部通过（ID 顺序冻结，detail 非空）：`golden_fixture_binding`、`runtime_prompt_and_image_tokens_match_golden`、`all_outputs_finite`、`expected_top1_token_reproduced`、`kv_and_chunk_observation_shape_contract`、`execution_provider_and_embed_placement_verified`、`embed_placement_invariant_single_v3_v4`、`embed_placement_invariant_cuda_chunk128`、`embed_injection_exact_cpu_engine`、`embed_injection_exact_cuda_engine`、`vision_and_embedding_injection_provenance`、`cpu_vs_cuda_vision_feature_delta_observed_and_bounded`、`decoder_provider_delta_fixed_vision_embed_observed`、`total_provider_delta_observed`、`cpu_chunking_invariant_bitwise`、`cuda_chunking_sensitive_non_invariant`、`chunk_embeddings_slice_invariant_all_runs`、`cuda_chunk_final_kv_layer_boundary_pattern`、`cuda_chunk_first_prefix_divergence_observed`、`fresh_engine_determinism_exact`、`published_and_candidate_artifacts_unmodified`、`source_manifest_inputs_recorded`。
- `tools/vlm_m52/out/phase52_source_manifest.txt`：79 文件 / 26,936 行，7,826 B，SHA-256 `dca76413a8d97bcf1b424d5567838878d3e3cde6588fe095ee3d839f931773e4`，aggregate `917cef8de0413c427a6a646c4594d046d5344cb2d232b10caf888b23c9080ff0`（排除 `tools/vlm_m52/embedattribcheck/` 自引用路径）。
- `tools/vlm_m52/embedattribcheck`（纯 Go、无 CGO，fatal prefix `embedattribcheck:`）：内嵌冻结报告并校验 SHA/bytes/完整语义、严格 `DisallowUnknownFields` + 拒绝尾随 JSON、22 gate 顺序/detail/`gate_all_passed == (failed == 0)`、27 run/25 comparison/12 chunk row/40 chunk embedding slice/11 runtime source 不变量与绝对数值、published/candidate manifest 与 Phase 47 conversion record 绑定、source manifest 逐文件复核；checker CLI flags 与 Phase 51 同形，支持 `-report`、`-expected-sha256`、`-manifest-2b`/`-expected-2b-manifest-sha256`、`-candidate-manifest`/`-expected-candidate-manifest-sha256`、`-record-2b`、`-source-manifest`、`-repo-root`。
- checker 由仓库外脚本从冻结报告 + runner 类型定义渲染生成（避免手抄）；测试覆盖冻结报告、未知字段/尾随 JSON、56 项报告 semantic mutation、8 项 source manifest 篡改、manifest/record 绑定与端到端 `run()`，`go test ./tools/vlm_m52/embedattribcheck -count=1` 通过。CI 在 Phase 51 段后、ORT multi-DLL matrix 段前新增 Phase 52 步骤（报告缺失 skip；本地 2B manifest 存在时条件绑定 published manifest SHA；仓库外 candidate/record 不在 CI 中要求）。
- `vision/vlm` 新增 `benchmark_prefill_attrib.go`/`_test.go` 会改变历史 m5/m6 源码清单若重算的 aggregate（历史 `tools/vlm_m5/out/m5_source_manifest.txt`、`m6_source_manifest.txt` 保持冻结未修改）；本阶段以独立 Phase 52 source manifest + runtime_sources 绑定当前源码。`.golangci.yml` 未新增 Phase 52 豁免；`golangci-lint run ./vision/vlm/... ./tools/vlm_m52/...` 0 issues。

## 后果

- 正面：首次把 embed 放置（CPU vs CUDA）在多配置、多 chunk 下证明为逐位中性，并用固定 vision+embedding 的 CPU-vs-CUDA decoder 对比把 decoder provider delta 从 vision/embed 中解耦；补齐 chunk 64/128/256 的逐 chunk 输出与 KV 前缀证据，定位 CUDA chunk 差异的层/chunk 边界；修正 "embed 放置中性" 与 "embed 对 vision provider 敏感" 两个概念的区分；所有证据可哈希、可纯 Go 校验。
- 负面/未解决：仍是单机、单 2B 制品对、单 golden 260-token、单次诊断 prefill，无 decode loop/任务质量/长上下文/4B/跨平台/多 GPU；CUDA kernel 内部 32-tiling / chunk 敏感机制未 instrument；chunk 只测 prompt=260 的 64/128/256；per-chunk logits/hidden 仅 chunk 末位；`prefill_ms` 非性能基准；contract v4 仍未发布/未采纳（`recommended=false`）、生产默认未改；Phase 45/46/50 负结果、Phase 44 未签署、4B v4 12 GiB 显存悬崖、源权重缺失与任务质量/人工标注等遗留仍按 `doc/todo.md` 后续推进。
- 未改变：`vision/wevisone`、`vision/vlm/eval`、`vision/qwen3vl` 生产逻辑（仅新增诊断 API/测试）、`ort`、`vendor/`、`models/`、tokenizer/golden/阈值、Phase 1–51 冻结报告与源码清单、已发布 2B/4B manifest 与 contract v3 默认。
