# ADR 0050: WeVisOne-VL-2B contract v4 长上下文覆盖补齐（repeat-1000/2000/2500 chunk sweep、精确 8190-token prompt、全 12 行 fresh v3 配对基线）

- **状态**：Accepted
- **日期**：2027-01-01
- **适用阶段**：Phase 49（承接 Phase 47 §“2B v4 parity/候选制品的 rollout 与长上下文覆盖”后续项；不修改 Phase 47/48 冻结报告/checker/runner，不发布 contract v4，不改变生产默认 chunk 1024）

## 背景

1. Phase 47 已完成 `vision/vlm` 运行时 v3/v4 双模式与仓库外 2B/4B contract v4 候选图（`ScatterND`→`Concat(axis=2)`，`output_scatternd_nodes=0`），2B 候选 conversion record `4f743db3…792b6`（4,638 B）绑定已发布 manifest `671924b9…75188`（19,618 B，`active_variant=fp32`、`variants=['fp16','fp32']`、contract v3）与候选 manifest `1133cac0…10cd2`（19,185 B，`active_variant=fp16`、`variants=['fp16']`、contract v4），但 `adopted=false`。
2. Phase 48 补齐了 4B contract v4 长上下文覆盖（repeat 2000/2200/2500、exact 8190、17/17 gate），但 2B 侧仍缺同口径的长上下文 chunk sweep、`max_text_len=8192` 边界验证和 fresh v3 配对基线；2B 与 4B 的 prompt/token 记账、默认 system prompt 和 image token 数都不同（2B：默认 system prompt 非空、20 image tokens、`prompt_tokens=47+3N`）。
3. 约束：不修改 2B/4B 已发布 manifest、ONNX 图、权重、external data、M6 golden、阈值与 Phase 1–48 冻结报告；候选图/manifest/转换记录保持仓库外只读；新增独立版本化目录 `tools/vlm_m49/` 并冻结独立报告；不新增精度/性能阈值，仅复用既有 Phase 38/39 3× chunk-cliff 口径、Phase 47 转换记录与 M4 FP16 坐标 token 容差（151669–152669，max delta 2）。

## 决策

### 1. 独立 Phase 49 runner 与 24 用例矩阵

- 新增 `tools/vlm_m49/wevisone2blongctx/main.go`（schema `m49-wevisone-2b-v4-longctx-report-v1`，`report_type=vlm_m49_wevisone_2b_v4_long_context_coverage`，fatal 前缀 `wevisone2blongctx:`）：父进程为每个用例启动独立 child 子进程（`-child` 内部模式，10 分钟超时），child 内 fresh `wevisone.NewWeVisOneEngine`，`Variant="fp16"`、`Policy=vlm.ExecutionRequireGPU`、`HashVerifyEnabled=true`、`MaxTextLen=8192`、`MaxNewTokens=2`、默认 system prompt `"You are a helpful assistant."`、fixture `tools/vlm_m39/qwen3vl4bprofile/fixtures/small_96x64.png`（20 image tokens）；父进程以 `nvidia-smi --query-gpu=memory.used` 100 ms 轮询整卡显存并记录 idle/peak/post 与采样数。
- 24 个用例（`planCases`；每行均有 fresh v3 baseline 与 v4 candidate 两个角色）：
  - `repeat_{1000,2000,2500}_{baseline_v3,candidate_v4}_chunk_{256,512,1024}`（18 个）：prompt=`repeat("benchmark context token ", N) + "What is in this image?"`，经 `wevisone.EncodeChatPrompt` 展开后目标 prompt token 数 `47+3N`（3047/6047/7547），`image_tokens=20`、`text_prompt_tokens=27+3N`；baseline 使用已发布 contract v3 manifest，candidate 使用仓库外 contract v4 manifest；
  - `exact_8190_{baseline_v3,candidate_v4}_chunk_{256,512,1024}`（6 个）：prompt=`repeat(prefix, 2713) + "What is in this image? Please answer briefly."`，实测 `prompt_tokens=8190`，`8190+max_new(2)=8192=max_text_len`，`finish_reason=max_new_tokens`。
- `precheckPrompts` 在启动 GPU 子进程前用真实 tokenizer/imageproc/`EncodeChatPrompt` 断言 20 image tokens、`InputIDs` 长度等于目标 prompt token 数、`RawInputIDs`/`Expanded` 记账一致，防止 prompt 配方漂移。
- 复用既有字段口径：`prompt_tokens`、`image_tokens`、`text_prompt_tokens`、`prefill_chunks`、`expected_prefill_chunks=ceil(prompt/chunk)`、`finish_reason`、`tokens`/`tokens_sha256`（int32 小端序列）、`engine_init_ms`/`prefill_ms`/`decode_ms`/`total_ms`/`wall_seconds`、`gpu_memory` 采样。
- runner 在运行前后校验 published 2B manifest/decoder/data 与外部 candidate manifest/decoder/data 哈希未变、conversion record（Phase 47 `2b-record.json`，4,638 B / `4f743db3…792b6`）绑定与 fixture SHA（`c5d4fa12…beb3e`），并把 9 项 `runtime_sources` SHA 写入报告（`vision/vlm` 3 项、`vision/vlm/tokenizer` 2 项、`vision/wevisone` 3 项、Phase 49 runner 自身）。
- 说明：已发布 2B manifest 的 `active_variant=fp32`、候选 manifest 的 `active_variant=fp16`，两侧比较时显式选择同一个 `fp16` variant（published `fp16/decoder.onnx` 540,302 B / `bfae902a…fa26`；candidate `fp16/decoder.onnx` 540,786 B / `80ab094c…5d21a`；external data 同为 `8f72a72a…935282` / 3,443,949,568 B）。

### 2. 门禁（18 项，只复用既有阈值/口径）

- 冻结门禁 ID 与语义：
  1. `published_2b_manifest_unchanged`（manifest/decoder/data 不变）；
  2. `candidate_2b_artifact_matches_conversion_record`（source/candidate bindings）；
  3. `candidate_2b_artifact_unchanged_after_runs`；
  4. `conversion_record_matches_frozen_phase47_sha`（`4f743db3…792b6`/4638 B）；
  5. `fixture_matches_phase39_png`；
  6. `all_24_cases_completed`；
  7. `all_cases_cuda_strict_ep_hash_verified`；
  8. `all_prompt_tokens_match_targets`；
  9. `all_prefill_chunks_match_target`；
  10. `all_prompt_token_accounting_matches`（`prompt_tokens=image_tokens+text_prompt_tokens` 且 text 目标一致）；
  11. `repeat_tokens_stable_across_chunks_and_close_across_roles`（每角色跨 chunk token 完全相等，v3/v4 同 repeat/chunk 用坐标容差 `tokensClose`）；
  12. `exact_8190_prompt_reaches_max_text_len_boundary`（prompt+generated=8192，finish=max_new_tokens）；
  13. `exact_8190_tokens_stable_across_chunks_and_close_across_roles`；
  14. `paired_all_12_rows_token_parity_and_candidate_faster`（全部 12 行 tokens/prompt/image token 相等且 candidate 更快）；
  15. `paired_all_12_rows_speedup_above_1`；
  16. `all_cases_gpu_memory_sampled`；
  17. `v4_chunk_ratio_within_existing_3x_cliff_factor`（所有 v4 prompt 组 max/min chunk 时长比 ≤ 3.0）；
  18. `v3_baseline_chunk_ratio_within_existing_3x_cliff_factor`（所有 v3 基线 prompt 组 max/min chunk 时长比 ≤ 3.0）。
- 不新增阈值：chunk 悬崖因子沿用 3.0；exact 8190 边界断言使用 manifest 已有 `max_text_len=8192`；token 输出不硬编码为 Phase 48 4B 结果，而是记录观测值并断言同角色跨 chunk 相等、跨角色坐标容差一致与 12 行配对相等。

### 3. 结果（18/18 gate 通过）

- 冻结报告 `tools/vlm_m49/out/long-context-v4-report.json`（61,904 B / SHA-256 `117e7e338a60c4558da7bc239db9af98c3d3ce068c333863e4c2004f30c2bddc`）：`gate_all_passed=true`、18/18 gate、`recommended=true`、`adopted=false`、`adoption_status=coverage_evidence_only_candidate_not_published`、`published_artifact_modified=false`、`production_default_changed=false`（默认 chunk 1024 不变）；`generated_at=2027-01-01T05:17:57Z`。
- v4 与 v3 chunk sweep（`total_ms`，100% strict CUDA EP + hash verified，tokens 见下）：

| prompt 组 | prompt tokens | v3 256/512/1024 ms | v4 256/512/1024 ms | v4 max/min | v3 max/min | v4 峰值 MiB（256/512/1024） |
| --- | --- | --- | --- | --- | --- | --- |
| repeat 1000 | 3047 | 837.610 / 768.702 / 735.489 | 544.816 / 488.292 / 492.624 | 1.116 | 1.139 | 5562 / 5642 / 5968 |
| repeat 2000 | 6047 | 2279.639 / 2074.196 / 1981.875 | 1389.965 / 1238.127 / 1225.312 | 1.134 | 1.150 | 6930 / 6808 / 7564 |
| repeat 2500 | 7547 | 3245.076 / 2969.815 / 2849.376 | 1909.480 / 1728.867 / 1704.347 | 1.120 | 1.139 | 8193 / 8047 / 8541 |
| exact 8190 | 8190 | 3790.058 / 3450.493 / 3407.153 | 2162.780 / 1963.994 / 1928.797 | 1.121 | 1.112 | 8947 / 9039 / 9575 |

- token 观测：repeat 1000/2000 与 exact 8190 两侧均为 `[785,2168]`；repeat 2500 两侧均为 `[1986,2168]`（2B 与 4B 的 token 演化不同，本阶段按观测冻结而非硬编码）；全部 12 行 `tokens_close=true` 且 `tokens_equal=true`，同角色跨 chunk 完全相等。
- 配对 speedup（v3 published → v4 candidate，全部 tokens/prompt/image 相等）：

| prompt 组 | chunk 256 | chunk 512 | chunk 1024 |
| --- | --- | --- | --- |
| repeat 1000 | 1.5374× | 1.5743× | 1.4930× |
| repeat 2000 | 1.6401× | 1.6753× | 1.6174× |
| repeat 2500 | 1.6995× | 1.7178× | 1.6718× |
| exact 8190 | 1.7524× | 1.7569× | 1.7665× |

- 最大 chunk 比 `v4=1.134376 ≤ 3.0`、`v3=1.150244 ≤ 3.0`；全部 24 用例 strict CUDA EP、hash 校验、显存成功采样（`gpu_memory.sampler_error=""`），全部运行前后 published/candidate 制品未变。

### 4. 纯 Go 校验器与源码清单版本化

- 新增 `tools/vlm_m49/02_hash_sources.py`（schema `phase49-wevisone2b-v4-longctx-source-manifest-v1`，roots=`vision/vlm,vision/wevisone,tools/vlm_m49`，suffixes=`.go,.py`，排除自引用 checker 目录 `wevisone2blongctxcheck`），输出 `tools/vlm_m49/out/phase49_source_manifest.txt`：85 文件 / 27,296 行，aggregate `81bf6f104294848eaf9fbd9febe8f610c4aa3b9bb9f87aa0d5898989814c0a9c`（90 行，文件 SHA `67abda36…c5a4`）；修改任何被哈希源码后必须重跑。
- 新增 `tools/vlm_m49/wevisone2blongctxcheck`（纯 Go、无 CGO，fatal 前缀 `wevisone2blongctxcheck:`）：`DisallowUnknownFields` + 拒绝尾部 JSON；内嵌冻结报告实现严格全量等值校验；锁定报告 SHA/bytes/schema、18 条 gate 顺序/detail、24 用例结构与全部语义不变量、12 行配对 speedup/显存/相等性、exact 边界、published/candidate/conversion 绑定与 9 项 runtime sources、source manifest schema/files/lines/aggregate；支持 `-expected-sha256`、`-manifest-2b`/`-expected-2b-manifest-sha256`、可选 `-candidate-manifest`/`-expected-candidate-manifest-sha256`、`-record-2b`、`-source-manifest`/`-repo-root`。
- `tools/vlm_m49/wevisone2blongctxcheck/main_test.go`：冻结报告严格校验、未知字段/尾随 JSON 拒绝、181 项报告 mutation、20 项 conversion record mutation、2 项 published manifest 结构 mutation、manifest 绑定/篡改拒绝、source manifest 绑定/篡改/源码漂移/自引用路径拒绝、helper 断言；`go test ./tools/vlm_m49/... -count=1` 通过。
- CI 在 Phase 48 校验段后、ORT multi-DLL matrix 段前新增 Phase 49 步骤：报告缺失 skip；存在时使用冻结 SHA + source manifest + `-repo-root .`，并在本地 2B manifest 存在时条件追加 `-manifest-2b` 与冻结 manifest SHA 绑定；仓库外 candidate/record 不在 CI 中要求。

## 后果

- 正面：在不改运行时、不改 published 制品/阈值/既有冻结报告的前提下补齐 Phase 47/48 遗留的 2B v4 长上下文覆盖：repeat 1000/2000/2500 × chunk 256/512/1024 全矩阵、精确 8190-token（`max_text_len` 边界）跨 chunk 验证、全部 12 行 fresh v3 配对（speedup 1.493×–1.767×）；新报告与源码清单可由纯 Go checker 独立复现校验。
- 负面/后续：仅单机 Windows x64 + RTX 4070 Ti 12 GiB、单图 fixture、单次运行、greedy max_new=2、合成重复前缀 prompt；不覆盖尾延迟分位/抖动/吞吐/多图/多轮/视频/长输出/batch>1/并发/CUDA Graph/跨平台；整卡 `nvidia-smi memory.used` 采样不归因进程；contract v4 仍未采纳/发布，生产默认 chunk 仍为 1024；2B published manifest 与 candidate manifest 的 `active_variant`（fp32 vs fp16）差异仍需在正式采纳时通过独立版本化发布流程解决并重签全部 manifest-bound 报告。
- 未改变：`vision/vlm`、`vision/wevisone` 生产代码、`ort`、`vendor/`、`models/`、`tools/vlm_m47/**`、`tools/vlm_m48/**`、`tools/vlm_m5`/`m6` 冻结源码清单、Phase 1–48 冻结报告与阈值；新增目录只包含 Phase 49 runner/checker/source manifest/报告。
