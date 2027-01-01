# ADR 0049: Qwen3-VL-4B contract v4 长上下文覆盖补齐（repeat-2000/2200/2500 chunk sweep、精确 8190-token prompt、repeat-2500 v3 配对基线）

- **状态**：Accepted
- **日期**：2027-01-01
- **适用阶段**：Phase 48（承接 Phase 47 §“长上下文覆盖补齐”后续项；不修改 Phase 47 冻结报告/checker/runner，不发布 contract v4）

## 背景

1. Phase 47 已完成 `vision/vlm` 运行时双模式与仓库外 4B contract v4 候选图（`ScatterND`→`Concat(axis=2)`，输出无 ScatterND，72 个动态 KV Concat），并在 repeat=2500（7586 prompt token）、chunk 256 上得到 17/17 gate 与冻结证据（v4 94.170 s / 峰值 11,867 MiB，对比 Phase 39 v3 188.803 s / 11,935 MiB），但 `adopted=false`、候选仅仓库外、已发布 4B manifest 仍为 contract v3。
2. Phase 47 报告的限制明确列出/遗留：chunk 512/1024 @ 7586 token、精确 8190-token prompt、repeat 2000/2200 复测与 v4 收益曲线尚未由冻结阶段覆盖；`vision/vlm` 运行时已支持 v3/v4，无需再改生产代码。
3. 约束：不修改 2B/4B 已发布 manifest、ONNX 图、权重、external data、M6 golden、阈值与 Phase 1–47 冻结报告；候选图/manifest/转换记录保持仓库外只读；新增独立版本化目录 `tools/vlm_m48/` 并冻结独立报告；不新增精度/性能阈值，仅复用既有 Phase 38/39 3× chunk-cliff 口径与 Phase 39 token 参考。

## 决策

### 1. 独立 Phase 48 runner 与 14 用例矩阵

- 新增 `tools/vlm_m48/qwen3vl4blongctx/main.go`（schema `m48-qwen3vl-4b-v4-longctx-report-v1`，`report_type=vlm_m48_qwen3vl_4b_v4_long_context_coverage`，fatal 前缀 `longctx:`）：父进程为每个用例启动独立 child 子进程（`-child` 内部模式，10 分钟超时），child 内 fresh `qwen3vl.Engine`、`HashVerifyEnabled=true`、`RAVEN_VLM_POLICY`/`require_gpu` strict CUDA EP、`SystemPrompt=""`、`MaxTextLen=8192`、`MaxNewTokens=2`、fixture `tools/vlm_m39/qwen3vl4bprofile/fixtures/small_96x64.png`（70 image tokens）；父进程以 `nvidia-smi --query-gpu=memory.used` 100 ms 轮询整卡显存并记录 idle/peak/post 与采样数。
- 14 个用例：
  - `repeat_{2000,2200,2500}_candidate_v4_chunk_{256,512,1024}`（9 个）：prompt=`repeat("benchmark context token ", N) + "What is in this image?"`，目标 prompt token 数 `86+3N`（6086/6686/7586），candidate contract 4；
  - `exact_8190_candidate_v4_chunk_{256,512,1024}`（3 个）：prompt=`repeat(prefix, 2700) + " padding context now" + suffix`，实测 `prompt_tokens=8190`，`8190+max_new(2)=8192=max_text_len`，合同 4；
  - `repeat_2500_baseline_v3_chunk_{512,1024}`（2 个）：已发布 contract v3 baseline 配对基线。
- 复用既有字段口径：`prompt_tokens`、`image_tokens`、`text_prompt_tokens`、`prefill_chunks`、`expected_prefill_chunks=ceil(prompt/chunk)`、`finish_reason`、`tokens`/`tokens_sha256`（int32 小端序列）、`engine_init_ms`/`prefill_ms`/`decode_ms`/`total_ms`/`wall_seconds`、`gpu_memory` 采样。
- runner 在运行前后校验 published 4B manifest/decoder/data 与外部 candidate manifest/decoder/data 哈希未变、conversion record（Phase 47 `4b-record.json`，5,435 B / `5b8a72ab…e016`）绑定与 fixture SHA（`c5d4fa12…beb3e`），并把 5 项 `runtime_sources` SHA 写入报告。

### 2. 门禁（17 项，只复用既有阈值/口径）

- 冻结门禁 ID 与语义：
  1. `published_4b_manifest_unchanged`（manifest/decoder/data 不变）；
  2. `candidate_4b_artifact_matches_conversion_record`（source/candidate bindings）；
  3. `candidate_4b_artifact_unchanged_after_runs`；
  4. `conversion_record_matches_frozen_phase47_sha`（`5b8a72ab…e016`/5435 B）；
  5. `fixture_matches_phase39_png`；
  6. `v4_matrix_12_cases_completed`；
  7. `v3_paired_baseline_2_cases_completed`；
  8. `all_cases_cuda_strict_ep_hash_verified`；
  9. `all_prompt_tokens_match_targets`；
  10. `all_prefill_chunks_match_target`；
  11. `standard_prompts_match_phase39_tokens`（repeat 用例 token 必须为 `[785,2168]`）；
  12. `exact_8190_prompt_reaches_max_text_len_boundary`（prompt+generated=8192，finish=max_new_tokens）；
  13. `exact_8190_tokens_equal_across_chunks`；
  14. `paired_repeat2500_chunk512_tokens_equal_and_candidate_faster`（tokens/prompt 相等且 candidate 更快、speedup>1）；
  15. `paired_repeat2500_chunk1024_tokens_equal_and_candidate_faster`；
  16. `all_cases_gpu_memory_sampled`；
  17. `v4_chunk_ratio_within_existing_3x_cliff_factor`（所有 v4 prompt 组 max/min chunk 时长比 ≤ Phase 38/39 既有 `chunkCliffFactor=3.0`）。
- 不新增阈值：chunk 悬崖因子沿用 3.0；exact 8190 边界断言使用 manifest 已有 `max_text_len=8192`；token 输出断言为既有重复前缀 greedy 结果 `[785,2168]` 与跨 chunk 相等，不引入任务质量阈值。

### 3. 结果（17/17 gate 通过）

- 冻结报告 `tools/vlm_m48/out/long-context-v4-report.json`（36,475 B / SHA-256 `dd16481b53c2e2a17984bb17c4b8a7cbb4b51ce1f11c926322301b3538fa17a4`）：`gate_all_passed=true`、17/17 gate、`recommended=true`、`adopted=false`、`adoption_status=coverage_evidence_only_candidate_not_published`、`published_artifact_modified=false`、`production_default_changed=false`（默认 chunk 1024 不变）。
- v4 chunk sweep（`total_ms`，100% strict CUDA hash-verified，tokens 均 `[785,2168]`）：

| prompt 组 | prompt tokens | chunk 256 | chunk 512 | chunk 1024 | max/min | 峰值显存 MiB（256/512/1024） |
| --- | --- | --- | --- | --- | --- | --- |
| repeat 2000 | 6086 | 22,883.975 ms | 24,690.059 ms | 30,042.176 ms | 1.313 | 11,924 / 11,930 / 11,869 |
| repeat 2200 | 6686 | 29,885.536 ms | 33,042.666 ms | 33,631.863 ms | 1.125 | 11,945 / 11,923 / 11,847 |
| repeat 2500 | 7586 | 48,194.558 ms | 49,488.236 ms | 54,838.742 ms | 1.138 | 11,946 / 11,929 / 11,853 |
| exact 8190 | 8190 | 63,024.271 ms | 62,579.808 ms | 99,616.438 ms | 1.592 | 11,953 / 11,933 / 11,857 |

- exact 8190：3 个 chunk 全部 `prompt_tokens=8190`、`image_tokens=70`、`text_prompt_tokens=8120`、`generated_tokens=2`、`finish_reason=max_new_tokens`、`tokens=[785,2168]`、chunks 32/16/8，token 跨 chunk 全等。
- 配对基线 repeat 2500（v3 published vs v4 candidate，tokens/prompt 完全相等）：
  - chunk 512：v3 144,550.736 ms / 11,927 MiB vs v4 49,488.236 ms / 11,929 MiB，speedup 2.9209×；
  - chunk 1024：v3 177,676.216 ms / 11,900 MiB vs v4 54,838.742 ms / 11,853 MiB，speedup 3.2400×。
- 最大 v4 chunk 比 `1.59183 ≤ 3.0`；所有 14 用例均 strict CUDA EP、hash 校验、显存成功采样（`gpu_memory.sampler_error=""`），全部运行前后 published/candidate 制品未变。

### 4. 纯 Go 校验器与源码清单版本化

- 新增 `tools/vlm_m48/02_hash_sources.py`（schema `phase48-qwen3vl4b-v4-longctx-source-manifest-v1`，roots=`vision/vlm,vision/qwen3vl,tools/vlm_m48`，suffixes=`.go,.py`，排除自引用 checker 目录 `qwen3vl4blongctxcheck`），输出 `tools/vlm_m48/out/phase48_source_manifest.txt`：75 文件 / 24,953 行，aggregate `f93b6b83c2490ad31a3e046de7d044aff5bb6540d80d379bb58bd571110bf1b6`；修改任何被哈希源码后必须重跑。
- 新增 `tools/vlm_m48/qwen3vl4blongctxcheck`（纯 Go、无 CGO，fatal 前缀 `longctxcheck:`）：`DisallowUnknownFields` + 拒绝旧式尾随 JSON；内嵌冻结报告实现严格全量等值校验；锁定报告 SHA/bytes/schema、17 条 gate 顺序/detail、14 用例结构与全部语义不变量、配对速度/显存/相等性、exact 边界、published/candidate/conversion 绑定与 5 项 runtime sources、source manifest schema/files/lines/aggregate；支持 `-expected-sha256`、`-manifest-4b`/`-expected-4b-manifest-sha256`、可选 `-candidate-manifest`/`-expected-candidate-manifest-sha256`、`-record-4b`、`-source-manifest`/`-repo-root`。
- `tools/vlm_m48/qwen3vl4blongctxcheck/main_test.go`：冻结报告严格校验、未知字段/尾随 JSON 拒绝、196 项报告 mutation、12 项 published manifest mutation（结构直接校验）、20 项 conversion record mutation、manifest 绑定/篡改拒绝、source manifest 绑定/篡改/源码漂移/自引用路径拒绝、helper 断言；`go test` 通过（总计 228 项 mutation 拒绝）。
- CI 在 Phase 47 校验段后、ORT multi-DLL matrix 段前新增 Phase 48 步骤：报告缺失 skip；存在时使用冻结 SHA + source manifest + `-repo-root .`，并在本地 4B manifest 存在时条件追加 `-manifest-4b` 与冻结 manifest SHA 绑定；仓库外 candidate/record 不在 CI 中要求。

## 后果

- 正面：在不改运行时、不改 published 制品/阈值/既有冻结报告的前提下补齐 Phase 47 遗留的 4B v4 长上下文覆盖：repeat 2000/2200/2500 全 chunk sweep、精确 8190-token（`max_text_len` 边界）跨 chunk 验证、repeat 2500 chunk 512/1024 fresh v3 配对与 speedup 2.92×/3.24×；新报告与源码清单可由纯 Go checker 独立复现校验。
- 负面/后续：仅单机 Windows x64 + RTX 4070 Ti 12 GiB、单图 fixture、单次运行、greedy max_new=2、合成重复前缀 prompt；不覆盖尾延迟分位/抖动/吞吐/多图/多轮/视频/长输出/batch>1/并发/CUDA Graph/跨平台；整卡 `nvidia-smi memory.used` 采样不归因进程；fresh v3 配对仅 repeat 2500 chunk 512/1024；contract v4 仍未采纳/发布，生产默认 chunk 仍为 1024；Phase 47 的 2B v4 parity/候选制品的 rollout 与全部 manifest-bound 报告重签仍未执行。
- 未改变：`vision/vlm`、`vision/qwen3vl`、`ort`、`vendor/`、`models/`、`tools/vlm_m47/**`、`tools/vlm_m5`/`m6` 冻结源码清单、Phase 1–47 冻结报告与阈值；新增目录只包含 Phase 48 runner/checker/source manifest/报告。
