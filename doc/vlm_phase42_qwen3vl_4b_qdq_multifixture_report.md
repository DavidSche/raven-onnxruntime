# Phase 42 报告：Qwen3-VL-4B 静态 QDQ INT8 多夹具长解码 parity、canonical repeat 稳定性与 draft 量化门禁 v2

- **日期**：2026-12-31
- **范围**：Phase 40 静态 QDQ weight-only INT8 临时候选（`variant=int8-qdq`）在 4 个确定性 96×64 fixture 上的 CPU/CUDA 严格 EP 长解码 parity（`max_new_tokens=64`，自然早停允许）、每个 provider 的 canonical 额外 2 次重复运行稳定性，以及升级后的 draft 量化门禁 v2 提案
- **结论**：4 个 fixture × 4 条路径（baseline/candidate × CPU/CUDA）全部逐 token 完全一致；candidate CPU↔CUDA、baseline CPU↔CUDA 也全部一致；canonical `small_96x64` 与 `stripes_96x64_seed20261236` 生成完整 64 token，`noise_96x64_seed20261235`（2 token）与 `blocks_96x64_seed20261237`（12 token）在四条路径上均自然 EOS 早停。四个 provider 的 canonical 额外 2 次运行均与 canonical case token 完全相同。draft 门禁 v2 的 **16 项标准全部通过**（`recommended_for_adoption=true`），但门禁仍为 **draft、未签署、建议不具约束力**，`adopted=false`，候选未发布、4B manifest 未改动；不能解读为量化已采纳或已获任务质量/性能验收。

## 1. 总体结果

| 项目 | baseline FP16 | candidate `int8-qdq` |
| --- | --- | --- |
| manifest SHA-256 | `5d71b019…d782`（14,984 B，已发布） | `1b51dfd4…3fd4`（15,061 B，临时 eval-only，未发布） |
| CPU 状态 | `passed`（4 夹具 + 2 canonical 重复） | `passed`（4 夹具 + 2 canonical 重复） |
| CUDA 严格 EP 状态 | `passed`（4 夹具 + 2 canonical 重复） | `passed`（4 夹具 + 2 canonical 重复） |
| CPU 逐夹具 token parity vs baseline | — | **4/4 exact**（matched prefix=generated） |
| CUDA 逐夹具 token parity vs baseline | — | **4/4 exact**（matched prefix=generated） |
| CPU↔CUDA token 一致（各自角色内） | 4/4 match（control） | **4/4 match** |
| canonical 冻结前缀 | `[1986,2168,7952]` | `[1986,2168,7952]` |
| canonical 额外 2 次重复 token 稳定性 | 4/4 路径 identical | **4/4 路径 identical** |
| 采纳状态 | 已发布（`active_variant=fp16`） | `adopted=false`，未发布，未签署 |

> 说明：报告中的 timing 为单机 Windows x64 RTX 4070 Ti 冷 session 观察（4 个 fixture 顺序执行），每个 provider 随后在同一 session 内对 canonical case 做 2 次 warm 重复；仅作观察记录（`timing_benchmark_observation_only=true`），不是性能验收基准、尾延迟或峰值显存声明。

## 2. 四夹具长解码 parity

- 报告：`tools/vlm_m42/out/multifixture-stability-report-qdq-int8.json`（66,144 B，SHA-256 `74e58f753d5afe9c9fdc19aee25a2975a9aa7a21af9a297669b65e64f3b62103`）。
- Schema：`m42-qwen3vl-4b-qdq-multifixture-stability-report-v1`；`report_type=vlm_m42_qwen3vl_4b_qdq_multi_fixture_long_decode_and_repeat_stability_v1`；`method` 明确为 live Go runtime、CPU/CUDA strict EP、published FP16 baseline vs temporary static QDQ INT8 candidate、4 夹具 `max_new_tokens=64` greedy 解码、每 provider 额外 2 次 canonical 重复、Phase 40/41 冻结证据 draft gate v2。
- 工具：`tools/vlm_m42/qwen3vl4bqdqmulti`（复用 Phase 35/40 的 `vision/qwen3vl` 与外部 GPU ORT 1.32.0 DLL；RTX 4070 Ti 12 GB 单机；manifest hash verification 开启）。canonical PNG 通过 `//go:embed fixtures/small_96x64.png` 内嵌；noise/stripes/blocks 为运行时确定性重建并在校验器锁定 PNG/raw RGB SHA，避免额外二进制资产。
- 4 个 fixture（全部 96×64、image_tokens=70、prefill_chunks=1）：

| fixture | 来源 / seed | prompt | prompt_tokens | 生成 token | finish（四路径一致） | 四路径统一 token 序列 SHA-256 |
| --- | --- | --- | --- | --- | --- | --- |
| `small_96x64` | embedded Phase 34 fixture / 20261234 | `What is in this image?` | 86 | 64 | `max_new_tokens` | `3d05ca52977848a640e56ccb1b590d73c619d053fd19a08b14ef79f9ca5b897d` |
| `noise_96x64_seed20261235` | noise / 20261235 | `Describe this image in one word.` | 87 | 2 | `stop` | `7f40251c162a03d94cfed4a6ff2b7eae9b621137cd2cac61b7423f20ca060ff4` |
| `stripes_96x64_seed20261236` | stripes / 20261236 | `What colors do you see?` | 86 | 64 | `max_new_tokens` | `1a104d1a883f58fe58fcf616805b8a75c7e86a245ad35b0c6e3a28b1cc3ae551` |
| `blocks_96x64_seed20261237` | blocks / 20261237 | `Count the colored blocks.` | 85 | 12 | `stop` | `3b18ab963eff6997b84e89433c7dcfac3ee359fcfb98e8eacbcebbbfabf21f04` |

- 每个 fixture 的四条路径（`baseline_cpu`、`baseline_cuda`、`candidate_cpu`、`candidate_cuda`）均产生相同 token 序列及相同 SHA-256；`noise` 的 2-token 序列为 `[61819, 151645]`，`blocks` 的 12-token 序列自然 EOS 早停，四路径完全一致；`matched_prefix_tokens` 分别为 64/2/64/12，`first_mismatch_index=-1`。
- `multi_fixture` 汇总：`fixture_count=4`、`all_cpu_baseline_candidate_exact=true`、`all_cuda_baseline_candidate_exact=true`、`all_candidate_cross_provider_match=true`、`all_baseline_cross_provider_match=true`、`canonical_frozen_prefix_preserved=true`、`all_fixtures_valid_termination=true`、`long_decode_fixtures=2`（canonical 与 stripes 达到 64-token 满窗口；noise/blocks 自然 EOS 早停属有效终止）、`timing_benchmark_observation_only=true`。
- 执行放置断言与 Phase 41 相同：CPU 为 `cpu_only`/`cuda_initialized=false`/`strict_ep=false`、vision/embed/decoder 均为 `cpu`；CUDA 为 `require_gpu`/`cuda_initialized=true`/`strict_ep=true`、vision/decoder 为 `cuda`、`embed_tokens` 为 `cpu`；baseline 绑定已发布 4B manifest `5d71b019…d782`，候选绑定临时 eval manifest `1b51dfd4…3fd4`；`activation_dtype=float16`、`graph_contract_version="3"`、`hash_verify_enabled=true`、ORT `1.32.0`。

### canonical repeat 稳定性

- 每个 provider 除 4 个 fixture 的单次 case 外，在同一 session 内对 canonical `small_96x64` 再运行 `repeat=2` 次 benchmark 观察（`additional_repeat_per_provider=2`；连同原 canonical case 共 3 次 canonical 解码）。
- 四条路径所有候选重复运行 token 与 canonical case 完全一致：`repeat_stability.baseline_cpu_tokens_identical=true`、`baseline_cuda_tokens_identical=true`、`candidate_cpu_tokens_identical=true`、`candidate_cuda_tokens_identical=true`、`all_repeated_runs_token_identical=true`；每次 benchmark run 的 token 序列 SHA 与 canonical case 相同。

### 单机 timing 观察（非基准）

- 单次 fixture case（冷 session 首轮，后三 fixture 在同一 session 顺序执行）：

| provider | session init | canonical prefill | canonical decode（64 token） | canonical wall | canonical decode tokens/s |
| --- | --- | --- | --- | --- | --- |
| baseline CPU | 36.408438 s | 7538.6689 ms | 91272.3904 ms | 101.068683 s | 0.701198 |
| baseline CUDA | 11.179569 s | 77.4893 ms | 2343.7283 ms | 2.459902 s | 27.306919 |
| candidate CPU | 24.975862 s | 5795.8753 ms | 34194.0847 ms | 42.322575 s | 1.871669 |
| candidate CUDA | 14.730673 s | 80.2128 ms | 1711.2099 ms | 1.822235 s | 37.400438 |

- canonical 2 次 warm benchmark 汇总（median wall / median decode / median tokens/s）：baseline CPU 101.083790 s / 92528.803150 ms / 0.691718；baseline CUDA 2.444524 s / 2362.975100 ms / 27.088466；candidate CPU 36.809169 s / 29813.585650 ms / 2.147189；candidate CUDA 1.810010 s / 1714.490850 ms / 37.328900。noise/blocks 的短序列 timing 也已写入报告各 case；它们与 canonical 不可直接横向比较，且全部仅作观察记录，不构成加速承诺。

## 3. 前置冻结证据与 draft 门禁 v2

- 运行前硬校验并绑定 Phase 40 两份冻结报告与 Phase 41 冻结长解码报告：
  - `tools/vlm_m40/out/logits-report-qdq-int8.json`（19,223 B，SHA-256 `d86cfa43d25d14cf7c5b3341fc808b8c50eb3ac89e103a44706daf5ebf8d393b`）：top1 12/12、`logits_min_cosine=0.9963372945785522`、`hidden_max_abs=10.25`；
  - `tools/vlm_m40/out/runtime-report-qdq-int8.json`（26,562 B，SHA-256 `e7195eb2dbed779138357bebd9244c641a19e4082abccf12bc106773ce2dc30f`）：baseline/candidate CPU/CUDA 均 `passed`，候选 CPU/CUDA 5/5 exact，候选 CUDA `strict_ep=true`/`CUDAInitialized=true`；
  - `tools/vlm_m41/out/longdecode-report-qdq-int8.json`（21,670 B，SHA-256 `9a58d223dc89a714231217b7e13c1ab8726e3db23187cb0dd84a2774f3c3e7e1`）：draft gate v1 11/11 通过、canonical 64-token 序列 SHA `3d05ca52…b897d`、`adopted=false`。
- draft 门禁版本：`m42-qdq-int8-gate-v2-draft`（仅提案，未修改 `m4-fp16-thresholds-v2` 或任何已发布阈值/manifest）。16 项标准：

| # | 标准 ID | 阈值 | 观察值 | 结果 |
| --- | --- | --- | --- | --- |
| 1 | `prior_logits_top1_agreement` | `>= 0.90` | 1.000000 | 通过 |
| 2 | `prior_logits_min_cosine` | `>= 0.99` | 0.996337 | 通过 |
| 3 | `prior_hidden_max_abs` | `<= 16.0` | 10.250000 | 通过 |
| 4 | `prior_runtime_candidate_cpu` | `passed and 5/5 exact` | passed 5/5 | 通过 |
| 5 | `prior_runtime_candidate_cuda` | `strict_ep=true, passed and 5/5 exact` | passed 5/5 strict=true | 通过 |
| 6 | `prior_phase41_longdecode` | draft v1 11/11, canonical 64 tokens, not adopted | all_passed=true recommended=true adopted=false generated=64 | 通过 |
| 7 | `multi_fixture_cpu_exact` | 4/4 fixtures exact | 4/4 exact | 通过 |
| 8 | `multi_fixture_cuda_exact` | 4/4 fixtures exact (strict CUDA EP) | 4/4 exact | 通过 |
| 9 | `multi_fixture_candidate_cross_provider` | 4/4 fixtures CPU↔CUDA token-identical | 4/4 match | 通过 |
| 10 | `multi_fixture_baseline_cross_provider` | 4/4 fixtures CPU↔CUDA token-identical (control) | 4/4 match | 通过 |
| 11 | `canonical_frozen_prefix` | `[1986,2168,7952]` prefix on all four canonical runs | preserved=true | 通过 |
| 12 | `all_fixtures_valid_termination` | 16/16 runs valid termination (64 `max_new_tokens` or early EOS `stop`), >=2 fixtures full 64-token horizon | valid_termination=true long_decode_fixtures=2/4 | 通过 |
| 13 | `canonical_repeat_baseline_cpu` | 2 additional runs token-identical | identical=true repeat=2 | 通过 |
| 14 | `canonical_repeat_baseline_cuda` | 2 additional runs token-identical | identical=true repeat=2 | 通过 |
| 15 | `canonical_repeat_candidate_cpu` | 2 additional runs token-identical | identical=true repeat=2 | 通过 |
| 16 | `canonical_repeat_candidate_cuda` | 2 additional runs token-identical | identical=true repeat=2 | 通过 |

- 门禁结构：`passed_count=16`、`total_count=16`、`all_passed=true`、`recommended_for_adoption=true`、`recommendation_is_binding=false`、`draft=true`、`signed=false`、`adopted=false`。
- 阻断理由（始终保留，即使 16/16 通过）：
  1. 门禁是 draft 提案，未经 owner 签署；已发布阈值与 manifest 未变更；
  2. 尚未签署任务质量、多图、多轮或真实数据集量化精度评测。
- 该 draft 门禁仅作为“是否值得进入正式采纳评审”的建议输入，**不构成采纳决定**；`adoption_status=not_adopted_pending_owner_signoff_and_task_quality_eval`。

## 4. 冻结证据与校验

| 报告/资产 | 大小 | SHA-256 |
| --- | --- | --- |
| `tools/vlm_m42/out/multifixture-stability-report-qdq-int8.json` | 66,144 B | `74e58f753d5afe9c9fdc19aee25a2975a9aa7a21af9a297669b65e64f3b62103` |
| Phase 35 4B manifest（只绑定、未改） | 14,984 B | `5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782` |
| 临时 eval manifest（只绑定、不在仓库） | 15,061 B | `1b51dfd496a4054ba4bce56caad3550a4be704477406f29682b176c3b72a3fd4` |

- 独立纯 Go 校验器：`tools/vlm_m42/qwen3vl4bqdqmulticheck`（封闭 schema `m42-qwen3vl-4b-qdq-multifixture-stability-report-v1`，与 Phase 36/40/41 校验器解耦）。严格 `DisallowUnknownFields()` 拒绝未知字段与尾部 JSON；锁定报告 SHA、4 夹具 × 4 provider 共 16 个 token 序列 SHA、4 个 fixture 元数据（kind/seed/dimensions/prompt/prompt_tokens/image_tokens/prefill_chunks/raw RGB SHA/PNG SHA）、provider/execution/case/usage/finish/timing 与 TPS 一致性、candidate comparisons（同 provider baseline 对比 4 条）、2 次 benchmark 重复与 median/min/max 12 字段重算、`multi_fixture` 全部派生字段（含 valid termination 与 long-decode fixture 计数）、`repeat_stability` 全等重算、draft gate v2 16 项标准逐项重算与阻断理由、6 条 limitations 关键词、evaluation-only/unpublished/no-adoption 标志；支持 `-expected-sha256` 与 `-manifest` 绑定未变的 4B manifest（拒绝 `int4/`/`int8/`/`int8-qdq/`/`fp32/` 路径与新增变体，校验 Phase 34/35 报告摘要与 `active_variant=fp16`）。
- 测试：冻结报告 SHA 与 manifest binding、621 项报告 mutation（覆盖 schema/method/模型元数据/量化参数/Phase 40+41 evidence/4 夹具元数据/4 provider execution/16 个 case 元数据与 timing/token 序列/comparisons/benchmark 重复与汇总/multi_fixture 汇总/repeat_stability/gate 16 标准/adoption/limitations）、未知字段与尾部 JSON 拒绝、manifest 未发布变体与 Phase 34 报告摘要篡改拒绝；`go test ./tools/vlm_m42/...`、`go vet ./tools/vlm_m42/...`、`golangci-lint run ./tools/vlm_m42/...` 均通过。
- CI：在 Phase 41 校验段后、multi-DLL matrix 段前新增 Phase 42 校验步骤；报告缺失 skip，存在时用冻结 SHA 校验，并在本地 4B manifest 存在时附带 manifest SHA 绑定。
- 既有冻结哈希复核未变：4B manifest `5d71b019…d782`、2B manifest `671924b9…75188`、Phase 1–41 全部冻结报告、ONNX 图/权重、M6 golden、阈值、`vision/` 生产代码、`tools/vlm_m1`、所有冻结源码清单；未改动 `models/`。

## 5. 仍待实现的任务（Phase 42 之后）

1. **量化精度门禁签署与采纳决策**：Phase 42 的 draft gate v2 仍为未签署提案（`recommendation_is_binding=false`）；需 owner 签署正式量化阈值版本，补充更多 fixture、更长自回归视野（数百至上千 token）、多图/多轮、任务质量与真实数据集评测，并完成 manifest 版本化与全部 manifest-bound 报告重签。在此之前 INT4/INT8/QDQ 均 `adopted=false`，`active_variant=fp16`。
2. **4B 安全优化与版本化 rollout**：承接 Phase 39 §6.1，实现动态 KV 容量或按有效长度 attention（全容量 attention / 72 个满容量 ScatterND KV 拷贝为根因证据）；任何 `vision/vlm` 或默认 `PrefillChunkTokens=1024` 变更必须版本化、重导出或重签 manifest-bound 报告，并覆盖 8190-token 精确 prompt 与 chunk 512/1024 @ 7586 token；不得宣称 8192-token 已优化或可用。
3. **4B 完整性能基准与稳定性门禁**：尾延迟分位数、多轮重复、长输出 decode（本阶段仅 4 夹具单次 + canonical 2 次重复观察）、多图/多轮/视频、并发与多 engine 吞吐、CUDA graph capture、不同 resolution/batch、峰值显存与 `darwin-arm64`/`linux-x64`/CoreML 证据。
4. **4B 任务能力与质量评测**：当前仅 `image_qa`，无 `mask_decoder`、无 `<OBJ>` token（`ObjTokenID=-1`）；OCR、Counting/VQA、Referring、mask/segmentation 与人工标注质量评测仍缺数据集与签署。
5. **2B CUDA 量化复评（阻塞）**：`models/vlm/wevisone-vl-2b-source/` 缺 `model.safetensors`（仅 `mask_decoder.pt` 38,141,525 B），且 Python ORT 无 CUDA provider；需恢复源权重并完成 GPU 全量 M6 golden/阈值重跑 + manifest/graph-contract bump。
6. **混合 CUDA mask decoder 优化与官方 batch 语义**：严格 CUDA-only 受 `If_01905` + 96 个 `Shape` 派生节点限制；需设计混合 CUDA 方案并正式定义 `decoder_batch_size=16` 官方 batch 语义。
7. **完整人工标注数据集与能力签署**：COCO 5000 图、官方 mask AP/AR、80 类、OCR、Referring、Counting-points、VQA、Matting 仍缺 GT/资产与签署。
8. **正式任务 API 与 manifest 全能力签署**：下一代制品 bump 写入 2B `vlm.safety`、把 `count_box` 纳入 2B `capabilities.tasks` 并重签所有 manifest-bound 报告；4B 在能力验证后走同版本化签署流程。
9. **评测工程化与资产回归残留**：llama.cpp 基线（缺 `llama-cli`/`*.gguf`）、R12 文档、更多 YOLO 变体；`groundingdino`/`groundedsam2`/`efficientsam3` 资产回归缺资产；Depth-Anything-3 真实 ONNX 回归受静态 518×518 限制；预处理 parity vs OpenCV 需系统 Python 3.10 + cv2。
10. **兄弟仓库 raven-go**：`MaskThreshold` 迁入 `ModelConfig` 已实现但尚未提交（`?? doc/`、`?? docs/`）。

## 6. 复现入口

- 量化候选（复用 Phase 40 脚本，输出到仓库外临时目录）：
  `python tools/vlm_m40/qwen3vl4bqdq/quantize_weight_qdq.py --model-dir ../models/vlm/qwen3-vl-4b-onnx --out-dir C:/tmp/m42_qdq`
- 构造临时 eval 目录：
  `python tools/vlm_m40/qwen3vl4bqdq/build_eval_dir.py --model-dir ../models/vlm/qwen3-vl-4b-onnx --quant-dir C:/tmp/m42_qdq --out-dir C:/tmp/m42_eval_qdq`
- 多夹具长解码 + canonical repeat（需将 CUDA 12.9 bin 加入 PATH 并传入 GPU ORT DLL）：
  `go run ./tools/vlm_m42/qwen3vl4bqdqmulti -baseline-dir models/vlm/qwen3-vl-4b-onnx -candidate-dir C:/tmp/m42_eval_qdq -variant int8-qdq -ort-lib <GPU ORT DLL> -out tools/vlm_m42/out/multifixture-stability-report-qdq-int8.json -max-new 64 -repeat 2`
- 校验：
  `go run ./tools/vlm_m42/qwen3vl4bqdqmulticheck -report tools/vlm_m42/out/multifixture-stability-report-qdq-int8.json -expected-sha256 74e58f753d5afe9c9fdc19aee25a2975a9aa7a21af9a297669b65e64f3b62103 -manifest models/vlm/qwen3-vl-4b-onnx/manifest.json -expected-manifest-sha256 5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782`
