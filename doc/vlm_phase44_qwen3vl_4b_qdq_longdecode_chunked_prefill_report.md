# Phase 44 报告：Qwen3-VL-4B 静态 QDQ INT8 256-token 长解码与 256-token chunked prefill parity（draft 门禁 v3，未通过且未采纳）

- **日期**：2027-01-01
- **范围**：Phase 40 静态 QDQ weight-only INT8 临时候选（`variant=int8-qdq`）在 5 个确定性 96×64 fixture 上扩展自回归视野到 `max_new_tokens=256`（4 个 fixture），并新增 297-token prompt 夹具在 `PrefillChunkTokens=256` 下强制观测 2-chunk prefill（`max_new_tokens=16`）；比较 baseline FP16 与 candidate 在 CPU / strict CUDA EP 四条路径的逐 token parity，升级 draft 量化门禁为 v3（18 项标准）。
- **结论（负结果，诚实记录）**：**candidate 静态 QDQ INT8 未能在 256-token 长解码视野保持 FP16 token parity**。5 个 fixture 中仅 `noise_96x64_seed20261235`（2 token 自然 EOS）、`blocks_96x64_seed20261237`（12 token 自然 EOS）在四路径完全一致；`small_96x64` 在生成索引 **70** 首次偏离（baseline token `2613` vs candidate `13673`），`stripes_96x64_seed20261236` 在索引 **110** 首次偏离（`6303` vs `57888`），`longprompt_96x64_chunk256` 在索引 **2** 即偏离（`374` vs `3897`）。此外 candidate CPU↔CUDA 在 `small_96x64` 与 `stripes_96x64_seed20261236` 上 token 序列也不一致（3/5 match），而 baseline CPU↔CUDA 5/5 一致（对照）。draft 门禁 v3 仅 **15/18 通过**（3 项 token parity 判据失败），`recommended_for_adoption=false`、`adopted=false`、`active_variant=fp16` 不变，候选未发布、4B manifest 未改动。本结果说明 Phase 41/42 的 64-token 视野不足以证明量化 token 稳定性，必须在正式采纳前修复/重新评估量化数值稳定性并扩展到更长视野。

## 1. 总体结果

| 项目 | baseline FP16 | candidate `int8-qdq` |
| --- | --- | --- |
| manifest SHA-256 | `5d71b019…d782`（14,984 B，已发布） | `1b51dfd4…3fd4`（15,061 B，临时 eval-only，未发布） |
| CPU 状态 | `passed`（5 夹具 + 1 canonical 重复） | `passed`（5 夹具 + 1 canonical 重复） |
| CUDA 严格 EP 状态 | `passed`（5 夹具 + 1 canonical 重复） | `passed`（5 夹具 + 1 canonical 重复） |
| CPU 逐夹具 token parity vs baseline | — | **2/5 exact**（noise、blocks）；canonical 首错 70、stripes 首错 110、longprompt 首错 2 |
| CUDA 逐夹具 token parity vs baseline | — | **2/5 exact**（noise、blocks）；首错位置同上 |
| CPU↔CUDA token 一致（各自角色内） | **5/5 match**（control） | **3/5 match**（canonical、stripes 不一致） |
| canonical 冻结前缀 | `[1986,2168,7952]` | `[1986,2168,7952]`（四路径均保持 3-token 前缀，后续偏离） |
| canonical 额外 1 次重复 token 稳定性 | 4/4 路径 identical | **4/4 路径 identical** |
| chunked prefill（297 prompt tokens，chunk=256） | 四路径均为 2 chunks | **四路径均为 2 chunks** |
| 采纳状态 | 已发布（`active_variant=fp16`） | `adopted=false`，未发布，未签署，未推荐 |

> 说明：报告中的 timing 为单机 Windows x64 RTX 4070 Ti 冷 session 观察（5 个 fixture 顺序执行），每个 provider 随后在同一 session 内对 canonical case 做 1 次 warm 重复；仅作观察记录（`timing_benchmark_observation_only=true`），不是性能验收基准、尾延迟或峰值显存声明。该冻结报告由更新后的 runner 独立重跑产出；此前同配置的一次独立运行在全部 20 条 fixture/provider/role 路径上产生相同的 token 序列 SHA-256（计时字段随运行变化，故以本冻结报告为准）。

## 2. 五夹具长解码与 chunked prefill

- 报告：`tools/vlm_m44/out/longdecode-chunked-prefill-report-qdq-int8.json`（139,860 B，SHA-256 `85f47fe87f1fc7331462c70fad116c80ba027ae652b1efc6bec8eb23177df0fb`）。
- Schema：`m44-qwen3vl-4b-qdq-longdecode-chunked-prefill-report-v1`；`report_type=vlm_m44_qwen3vl_4b_qdq_long_decode_and_chunked_prefill_parity_v1`；`generated_at=2027-01-01T01:14:41Z`；`method=live_go_runtime_cpu_and_cuda_strict_ep_inference_published_fp16_baseline_vs_temporary_static_qdq_int8_candidate; 5 fixtures with 256-token greedy long-decode horizon on 4 fixtures and 16-token horizon on a 297-token prompt fixture; PrefillChunkTokens=256 forcing a 2-chunk prefill case; canonical repeat=1 additional run per provider; phase40/phase41/phase42_frozen_evidence_gate_v3_draft`。
- 工具：`tools/vlm_m44/qwen3vl4bqdqlongchunk`（复用 `vision/qwen3vl` 与外部 GPU ORT 1.32.0 DLL；RTX 4070 Ti 12 GB 单机；manifest hash verification 开启）。canonical PNG 通过 `//go:embed fixtures/small_96x64.png` 内嵌；noise/stripes/blocks 为运行时确定性重建并在校验器锁定 PNG/raw RGB SHA；longprompt 使用同一 canonical 图加 36 次重复的 `longPrompt`。
- 5 个 fixture（全部 96×64、image_tokens=70）：

| fixture | 来源 / seed | prompt | prompt_tokens | max_new | prefill_chunks（实测四路径） | 生成 token | finish（四路径一致） |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `small_96x64` | embedded Phase 34 fixture / 20261234 | `What is in this image?` | 86 | 256 | 1 | 256 | `max_new_tokens` |
| `noise_96x64_seed20261235` | noise / 20261235 | `Describe this image in one word.` | 87 | 256 | 1 | 2 | `stop` |
| `stripes_96x64_seed20261236` | stripes / 20261236 | `Describe this image in detail, including colors, shapes, spatial layout, and any visible text.` | 99 | 256 | 1 | 256 | `max_new_tokens` |
| `blocks_96x64_seed20261237` | blocks / 20261237 | `Count the colored blocks.` | 85 | 256 | 1 | 12 | `stop` |
| `longprompt_96x64_chunk256` | embedded Phase 34 fixture long prompt / 20261234 | `Describe the image in detail. ` × 36 | 297 | 16 | **2** | 16 | `max_new_tokens` |

- 四条路径（`baseline_cpu`、`baseline_cuda`、`candidate_cpu`、`candidate_cuda`）逐 fixture token 序列 SHA-256：

| fixture | baseline CPU/CUDA（相同） | candidate CPU | candidate CUDA |
| --- | --- | --- | --- |
| `small_96x64` | `c3aeaa4751066898ff1569a9926df4390420c47abfa74851a8d3799778989793` | `0e89e52a26c8802c7e31ba144aa51dccc73cfcef81455285eefa0fd17a14a353` | `43260bd9f303ce2cdd904b5ade4ac43b0cf145df47db1e4e4c913b2d01c93e89` |
| `noise_96x64_seed20261235` | `7f40251c162a03d94cfed4a6ff2b7eae9b621137cd2cac61b7423f20ca060ff4` | 同 baseline | 同 baseline |
| `stripes_96x64_seed20261236` | `675f6d5035a6a9de15c60e0f71bfe4d9c6863f54a89944e7ec9dca4d30a7fd8c` | `6015ce22eebffb6c5a22c634d4ed98b0ef1fe375d55f23b4b0dc30aaa864f7a0` | `4168917d316d8d57e7785bd36e41cbddf1d8cd562d3ad58a3f9514d410ac50b3` |
| `blocks_96x64_seed20261237` | `3b18ab963eff6997b84e89433c7dcfac3ee359fcfb98e8eacbcebbbfabf21f04` | 同 baseline | 同 baseline |
| `longprompt_96x64_chunk256` | `9aec86ccbb1733a63aa5e797ebf43b8f95b3616cf2148d06b7266b710c27d7bf` | `ab892fb1ee669ece9596b75d1f6da296fba82ce529be0adfdcac839d50d3f9ec` | 同 candidate CPU |

- 偏离细节（CPU 与 CUDA 的首错位置与 token 一致）：
  - `small_96x64`：`matched_prefix_tokens=70`、`first_mismatch_index=70`；baseline `[…,23415,315,2613,11,26618,…]` vs candidate `[…,23415,315,13673,11,26618,…]`；candidate CPU 与 CUDA 在更后面的位置彼此继续分叉（序列 SHA 不同）。
  - `stripes_96x64_seed20261236`：`matched_prefix_tokens=110`、`first_mismatch_index=110`；baseline `[…,362,15430,6303,3619,198,…]` vs candidate `[…,362,15430,57888,3619,198,…]`；candidate CPU 与 CUDA 同样互不一致。
  - `longprompt_96x64_chunk256`：`matched_prefix_tokens=2`、`first_mismatch_index=2`；baseline `[…,785,2168,374,264,13794,…]` vs candidate `[…,785,2168,3897,374,264,…]`；candidate CPU 与 CUDA 在该夹具上彼此一致，但均偏离 baseline。
  - `noise`（2 token，`[61819,151645]`）与 `blocks`（12 token，含 EOS `151645`）四路径 exact，`first_mismatch_index=-1`。
- `multi_fixture` 汇总：`fixture_count=5`、`prefill_chunk_tokens=256`、`chunked_prefill_fixtures=1`、`all_observed_prefill_chunks_match_expected=true`、`all_cpu_baseline_candidate_exact=false`、`all_cuda_baseline_candidate_exact=false`、`all_candidate_cross_provider_match=false`、`all_baseline_cross_provider_match=true`、`canonical_frozen_prefix_preserved=true`、`all_fixtures_valid_termination=true`、`long_decode_fixtures=2`（canonical 与 stripes 达到 256-token 满窗口；noise/blocks 自然 EOS 早停属有效终止）、`timing_benchmark_observation_only=true`。
- 执行放置断言：CPU 为 `cpu_only`/`cuda_initialized=false`/`strict_ep=false`、vision/embed/decoder 均为 `cpu`；CUDA 为 `require_gpu`/`cuda_initialized=true`/`strict_ep=true`、vision/decoder 为 `cuda`、`embed_tokens` 为 `cpu`；baseline 绑定已发布 4B manifest `5d71b019…d782`，候选绑定临时 eval manifest `1b51dfd4…3fd4`；`activation_dtype=float16`、`graph_contract_version="3"`、`hash_verify_enabled=true`、ORT `1.32.0`。

### chunked prefill 观测

- `PrefillChunkTokens=256` 下 297-token prompt 被拆为两个 prefill chunk（`prefill_chunks=2`），四路径均与 `expected_prefill_chunks=2` 一致；其余 4 个短 prompt 夹具为 1 chunk，全部 5 个夹具 × 4 条路径 chunk 计数均命中预期（`all_observed_prefill_chunks_match_expected=true`）。该 fixture 的主要发现是 long-prompt 场景下 candidate 自第 3 个生成 token 起即偏离 baseline，提示在更长上下文与量化组合下数值分歧更早出现，需进一步定位（本阶段未断言根因）。

### canonical repeat 稳定性

- 每个 provider 除 5 个 fixture 的单次 case 外，在同一 session 内对 canonical `small_96x64` 再运行 `repeat=1` 次 benchmark 观察（`additional_repeat_per_provider=1`；连同原 canonical case 共 2 次 canonical 解码）。
- 四条路径重复运行 token 与 canonical case 完全一致：`repeat_stability.baseline_cpu_tokens_identical=true`、`baseline_cuda_tokens_identical=true`、`candidate_cpu_tokens_identical=true`、`candidate_cuda_tokens_identical=true`、`all_repeated_runs_token_identical=true`。因此同一路径内 QDQ 复现是稳定的，失败的是 candidate 与 baseline 之间以及 candidate CPU/CUDA 之间的数值一致。

### 单机 timing 观察（非基准）

- 单次 fixture case（冷 session 首轮，后四 fixture 在同一 session 顺序执行）：

| provider | session init | canonical prefill | canonical decode（256 token） | canonical wall | canonical decode tokens/s |
| --- | --- | --- | --- | --- | --- |
| baseline CPU | 33.921985 s | 6532.0773 ms | 310402.1839 ms | 319.188910 s | 0.824736 |
| baseline CUDA | 11.157659 s | 79.2681 ms | 9023.7581 ms | 9.139852 s | 28.369555 |
| candidate CPU | 21.727022 s | 5215.1585 ms | 124317.2986 ms | 131.554777 s | 2.059247 |
| candidate CUDA | 14.938268 s | 92.3258 ms | 6884.8851 ms | 7.009414 s | 37.182901 |

- canonical 1 次 warm benchmark 汇总（median/min/max 退化为单值 wall / decode / tokens/s）：baseline CPU 318.199223 s / 309886.7697 ms / 0.826108；baseline CUDA 9.081159 s / 8984.2079 ms / 28.494443；candidate CPU 132.776312 s / 125536.1664 ms / 2.039253；candidate CUDA 6.907284 s / 6802.9790 ms / 37.630573。noise/blocks/longprompt 的 timing 也已写入报告各 case；全部仅作观察记录，不构成加速或质量承诺。

## 3. 前置冻结证据与 draft 门禁 v3

- 运行前硬校验并绑定 Phase 40 两份冻结报告、Phase 41 与 Phase 42 冻结报告：
  - Phase 40 logits：19,223 B，SHA-256 `d86cfa43…d393b`，top1 12/12、`min_cosine=0.9963372945785522`、`hidden_max_abs=10.25`；
  - Phase 40 runtime：26,562 B，SHA-256 `e7195eb2…c30f`，四路径 `passed`、candidate CPU/CUDA 5/5 exact、候选 CUDA `strict_ep=true`；
  - Phase 41 longdecode：21,670 B，SHA-256 `9a58d223…3e7e1`，draft gate v1 11/11、canonical 64-token SHA `3d05ca52…b897d`、`adopted=false`；
  - Phase 42 multi-fixture：66,144 B，SHA-256 `74e58f75…2103`，draft gate v2 16/16、4 fixtures、`max_new_tokens=64`、`repeat=2`、`long_decode_fixtures=2`、`adopted=false`。
- draft 门禁版本：`m44-qdq-int8-gate-v3-draft`（仅提案，未修改 `m4-fp16-thresholds-v2` 或任何已发布阈值/manifest）。18 项标准：

| # | 标准 ID | 阈值 | 观察值 | 结果 |
| --- | --- | --- | --- | --- |
| 1 | `prior_logits_top1_agreement` | `>= 0.90` | 1.000000 | 通过 |
| 2 | `prior_logits_min_cosine` | `>= 0.99` | 0.996337 | 通过 |
| 3 | `prior_hidden_max_abs` | `<= 16.0` | 10.250000 | 通过 |
| 4 | `prior_runtime_candidate_cpu` | `passed and 5/5 exact` | passed 5/5 | 通过 |
| 5 | `prior_runtime_candidate_cuda` | `strict_ep=true, passed and 5/5 exact` | passed 5/5 strict=true | 通过 |
| 6 | `prior_phase41_longdecode` | draft v1 11/11, 64-token exact, not adopted | all_passed=true recommended=true adopted=false generated=64 | 通过 |
| 7 | `prior_phase42_multifixture` | draft v2 16/16, 4 fixtures, 64-token, repeat=2, not adopted | all_passed=true recommended=true adopted=false fixtures=4 max_new=64 repeat=2 long_decode=2 | 通过 |
| 8 | `multi_fixture_cpu_exact` | all 5 fixtures exact | **2/5 exact** | **失败** |
| 9 | `multi_fixture_cuda_exact` | all 5 fixtures exact (strict CUDA EP) | **2/5 exact** | **失败** |
| 10 | `multi_fixture_candidate_cross_provider` | all 5 fixtures CPU↔CUDA token-identical | **3/5 match** | **失败** |
| 11 | `multi_fixture_baseline_cross_provider` | all 5 fixtures CPU↔CUDA token-identical (control) | 5/5 match | 通过 |
| 12 | `canonical_frozen_prefix` | `[1986,2168,7952]` prefix on all four canonical runs | preserved=true | 通过 |
| 13 | `chunked_prefill_multichunk_fixture` | chunk_tokens=256, >=1 fixture with 2 observed chunks and all expected chunk counts matched | chunk_tokens=256 chunked_fixtures=1 all_expected_matched=true | 通过 |
| 14 | `all_fixtures_valid_termination` | valid termination for 20 runs and >=2 fixtures reaching full 256 tokens | valid_termination=true long_decode_fixtures=2/5 | 通过 |
| 15 | `canonical_repeat_baseline_cpu` | 1 repeated run token-identical | identical=true repeat=1 | 通过 |
| 16 | `canonical_repeat_baseline_cuda` | 1 repeated run token-identical | identical=true repeat=1 | 通过 |
| 17 | `canonical_repeat_candidate_cpu` | 1 repeated run token-identical | identical=true repeat=1 | 通过 |
| 18 | `canonical_repeat_candidate_cuda` | 1 repeated run token-identical | identical=true repeat=1 | 通过 |

- 门禁结构：`passed_count=15`、`total_count=18`、`all_passed=false`、`recommended_for_adoption=false`、`recommendation_is_binding=false`、`draft=true`、`signed=false`、`adopted=false`。
- 阻断理由：
  1. `failed gate criteria: multi_fixture_cpu_exact, multi_fixture_cuda_exact, multi_fixture_candidate_cross_provider`；
  2. 门禁是 draft 提案，未经 owner 签署；已发布阈值与 manifest 未变更；
  3. 尚未签署任务质量、多图、多轮或真实数据集量化精度评测。
- 该 draft 门禁仅作为量化候选评审输入；本次失败结果明确**不支持**进入正式采纳，`adoption_status=not_adopted_pending_owner_signoff_and_task_quality_eval`。

## 4. 冻结证据与校验

| 报告/资产 | 大小 | SHA-256 |
| --- | --- | --- |
| `tools/vlm_m44/out/longdecode-chunked-prefill-report-qdq-int8.json` | 139,860 B | `85f47fe87f1fc7331462c70fad116c80ba027ae652b1efc6bec8eb23177df0fb` |
| Phase 35 4B manifest（只绑定、未改） | 14,984 B | `5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782` |
| 临时 eval manifest（只绑定、不在仓库） | 15,061 B | `1b51dfd496a4054ba4bce56caad3550a4be704477406f29682b176c3b72a3fd4` |
| Phase 44 量化候选 decoder.onnx（临时、不在仓库） | 457,394 B | `acc9f7602bc2779e2e586abef1002dda647200794cb31d7667eec48a88182006` |
| Phase 44 量化候选 decoder.onnx.data（临时、不在仓库） | 4,413,813,760 B | `dfe3abb7d2301c7d2829f2db1ebbe473384949ddf168e89b708af29679fdbf84` |

- 独立纯 Go 校验器：`tools/vlm_m44/qwen3vl4bqdqlongchunkcheck`（封闭 schema `m44-qwen3vl-4b-qdq-longdecode-chunked-prefill-report-v1`，与 Phase 36/40/41/42 校验器解耦）。严格 `DisallowUnknownFields()` 拒绝未知字段与尾部 JSON；锁定报告 SHA、5 夹具 × 4 provider 共 20 个 token 序列 SHA、5 个 fixture 元数据（kind/seed/dimensions/prompt/max_new/expected_prefill_chunks/prompt_tokens/image_tokens/observed prefill_chunks/raw RGB SHA/PNG SHA）、provider/execution/case/usage/finish/timing 与 TPS 一致性、candidate comparisons（同 provider baseline 对比 5 条）、1 次 benchmark 重复与 median/min/max 重算、`multi_fixture` 全部派生字段（含 chunked prefill 与 valid termination / long-decode fixture 计数）、`repeat_stability` 全等重算、draft gate v3 18 项标准逐项重算与阻断理由（允许 gate 失败并要求 `recommended_for_adoption` 与 `all_passed` 一致）、6 条 limitations 关键词、evaluation-only/unpublished/no-adoption 标志；支持 `-expected-sha256` 与 `-manifest` 绑定未变的 4B manifest（拒绝 `int4/`/`int8/`/`int8-qdq/`/`fp32/` 路径与新增变体，校验 Phase 34/35 报告摘要与 `active_variant=fp16`）。
- 测试：冻结报告 SHA 与 manifest binding、722 项报告 mutation（覆盖 schema/method/模型元数据/量化参数/Phase 40+41+42 evidence/5 夹具元数据/4 provider execution/20 个 case 元数据与 timing/token 序列/comparisons/benchmark 重复与汇总/multi_fixture 汇总/repeat_stability/gate 18 标准/adoption/limitations）、未知字段与尾部 JSON 拒绝、manifest 未发布量化变体与 Phase 34 报告摘要篡改拒绝；`go test ./tools/vlm_m44/...`、`go vet ./tools/vlm_m44/...`、`golangci-lint run ./tools/vlm_m44/...` 均通过。
- CI：在 Phase 43 校验段后、multi-DLL matrix 段前新增 Phase 44 校验步骤；报告缺失 skip，存在时用冻结 SHA 校验，并在本地 4B manifest 存在时附带 manifest SHA 绑定。
- 既有冻结哈希复核未变：4B manifest `5d71b019…d782`、2B manifest `671924b9…75188`、Phase 1–43 全部冻结报告、ONNX 图/权重、M6 golden、阈值、`vision/` 生产代码、`tools/vlm_m1`、所有冻结源码清单；未改动 `models/`。

## 5. 仍待实现的任务（Phase 44 之后）

1. **量化数值稳定性定位与修复**：本次发现 QDQ candidate 在 256-token 视野与 297-token chunked prefill 下偏离 FP16 baseline，且 candidate CPU↔CUDA 在长序列上不一致；需要定位根因（QDQ 反量化/累加精度、fp16 舍入、图变换位置、特定层/算子），不得在未修复前推进量化采纳。修图属于新阶段版本化制品，不得改写本报告或既有冻结证据。
2. **量化精度门禁正式签署与采纳决策**：draft gate v3 本次 15/18（token parity 3 项失败），`recommended_for_adoption=false`；需 owner 签署正式阈值版本，扩 fixture、数百至上千 token 自回归、多图/多轮、任务质量与真实数据集评测，并完成 manifest 版本化与全部 manifest-bound 报告重签。在此之前 `active_variant=fp16`。
3. **4B 安全 KV 优化与版本化 rollout**：承接 Phase 39 §6.1，实现动态 KV 容量或按有效长度 attention（全容量 attention / 72 个满容量 ScatterND KV 拷贝为根因证据）；任何 `vision/vlm` 或默认 `PrefillChunkTokens=1024` 变更必须版本化、重导出或重签 manifest-bound 报告，并覆盖 8190-token 精确 prompt 与 chunk 512/1024 @ 7586 token；不得宣称 8192-token 已优化或可用。
4. **4B 完整性能基准与稳定性门禁**：真实并发/多 engine 吞吐、batching、CUDA Graph capture、跨平台（`darwin-arm64`/`linux-x64`/CoreML/CUDA13）、视频/多图/多轮、更长尾延迟样本（n≥数百）与峰值显存；本阶段 timing 仅单机单次/1 次 warm 观察。
5. **4B 任务能力与质量评测**：当前仅 `image_qa`，无 `mask_decoder`、无 `<OBJ>` token（`ObjTokenID=-1`）；OCR、Counting/VQA、Referring、mask/segmentation 与人工标注质量评测仍缺数据集与签署。
6. **2B CUDA 量化复评（阻塞）**：`models/vlm/wevisone-vl-2b-source/` 缺 `model.safetensors`（仅 `mask_decoder.pt` 38,141,525 B），且 Python ORT 无 CUDA provider；需恢复源权重并完成 GPU 全量 M6 golden/阈值重跑 + manifest/graph-contract bump。
7. **混合 CUDA mask decoder 优化与官方 batch 语义**：严格 CUDA-only 受 `If_01905` + 96 个 `Shape` 派生节点限制；需设计混合 CUDA 方案并正式定义 `decoder_batch_size=16` 官方 batch 语义。
8. **完整人工标注数据集与能力签署**：COCO 5000 图、官方 mask AP/AR、80 类、OCR、Referring、Counting-points、VQA、Matting 仍缺 GT/资产与签署。
9. **正式任务 API 与 manifest 全能力签署**：下一代制品 bump 写入 2B `vlm.safety`、把 `count_box` 纳入 2B `capabilities.tasks` 并重签所有 manifest-bound 报告；4B 在能力验证后走同版本化签署流程。
10. **评测工程化与资产回归残留**：llama.cpp 基线（缺 `llama-cli`/`*.gguf`）、R12 文档、更多 YOLO 变体；`groundingdino`/`groundedsam2`/`efficientsam3` 资产回归缺资产；Depth-Anything-3 真实 ONNX 回归受静态 518×518 限制；预处理 parity vs OpenCV 需系统 Python 3.10 + cv2。
11. **兄弟仓库 raven-go**：`MaskThreshold` 迁入 `ModelConfig` 已实现但尚未提交（`?? doc/`、`?? docs/`）。

## 6. 复现入口

- 量化候选（复用 Phase 40 脚本，输出到仓库外临时目录）：
  `python tools/vlm_m40/qwen3vl4bqdq/quantize_weight_qdq.py --model-dir ../models/vlm/qwen3-vl-4b-onnx --out-dir C:/tmp/m44_qdq`
- 构造临时 eval 目录：
  `python tools/vlm_m40/qwen3vl4bqdq/build_eval_dir.py --model-dir ../models/vlm/qwen3-vl-4b-onnx --quant-dir C:/tmp/m44_qdq --out-dir C:/tmp/m44_eval_qdq`
- 5 夹具 256-token 长解码 + chunked prefill（需将 CUDA 12.9 bin 加入 PATH 并传入 GPU ORT DLL）：
  `go run ./tools/vlm_m44/qwen3vl4bqdqlongchunk -baseline-dir models/vlm/qwen3-vl-4b-onnx -candidate-dir C:/tmp/m44_eval_qdq -variant int8-qdq -ort-lib <GPU ORT DLL> -out tools/vlm_m44/out/longdecode-chunked-prefill-report-qdq-int8.json -max-new 256 -repeat 1`
- 校验：
  `go run ./tools/vlm_m44/qwen3vl4bqdqlongchunkcheck -report tools/vlm_m44/out/longdecode-chunked-prefill-report-qdq-int8.json -expected-sha256 85f47fe87f1fc7331462c70fad116c80ba027ae652b1efc6bec8eb23177df0fb -manifest models/vlm/qwen3-vl-4b-onnx/manifest.json -expected-manifest-sha256 5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782`
