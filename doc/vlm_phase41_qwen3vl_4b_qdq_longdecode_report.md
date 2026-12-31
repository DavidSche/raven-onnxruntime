# Phase 41 报告：Qwen3-VL-4B 静态 QDQ INT8 64-token 长解码对拍与 draft 量化门禁 v1 提案

- **日期**：2026-12-31
- **范围**：Phase 40 静态 QDQ weight-only INT8 临时候选（`variant=int8-qdq`）在 canonical 96×64 fixture 上的 64-token greedy 长解码 CPU/CUDA 严格 EP 对拍，以及基于 Phase 40 冻结证据的 draft 量化门禁 v1 提案
- **结论**：候选在 CPU 与 CUDA 严格 EP 上均生成了与 FP16 baseline **逐 token 完全一致的 64 个 token**（四条路径同一序列，SHA-256 `3d05ca52977848a640e56ccb1b590d73c619d053fd19a08b14ef79f9ca5b897d`，finish reason 均为 `max_new_tokens`），canonical 冻结前缀 `[1986,2168,7952]` 保持。draft 门禁 v1 的 11 项标准全部通过（`recommended_for_adoption=true`），但门禁**未签署、建议不具约束力**，`adopted=false`，候选仍未发布、manifest 未改动；不能将其解读为量化已采纳或已获性能/任务质量门禁。

## 1. 总体结果

| 项目 | baseline FP16 | candidate `int8-qdq` |
| --- | --- | --- |
| manifest SHA-256 | `5d71b019…d782`（14,984 B，已发布） | `1b51dfd4…3fd4`（15,061 B，临时 eval-only，未发布） |
| CPU 状态 / 生成 token | `passed` / 64，finish `max_new_tokens` | `passed` / 64，finish `max_new_tokens` |
| CUDA 严格 EP 状态 / 生成 token | `passed` / 64，finish `max_new_tokens` | `passed` / 64，finish `max_new_tokens` |
| CPU token parity vs baseline | — | **exact（64/64，`matched_prefix=64`）** |
| CUDA token parity vs baseline | — | **exact（64/64，`matched_prefix=64`）** |
| CPU↔CUDA token 一致（各自角色内） | exact（control） | **exact** |
| canonical 冻结前缀 | `[1986,2168,7952]` | `[1986,2168,7952]` |
| session init（单次） | CPU 36.651788 s / CUDA 12.093462 s | CPU 25.373635 s / CUDA 16.752867 s |
| prefill（单次） | CPU 7151.3669 ms / CUDA 89.7103 ms | CPU 5368.2184 ms / CUDA 88.9005 ms |
| decode（64 token，单次） | CPU 134,278.3553 ms / CUDA 2465.4697 ms | CPU 38,906.6038 ms / CUDA 1929.5062 ms |
| wall（单次） | CPU 143.778259 s / CUDA 2.604393 s | CPU 46.598583 s / CUDA 2.054592 s |
| decode 吞吐（单次，tokens/s） | CPU 0.476622 / CUDA 25.958543 | CPU 1.644965 / CUDA 33.169108 |
| 采纳状态 | 已发布（`active_variant=fp16`） | `adopted=false`，未发布，未签署 |

> 说明：上述 timing 是**每个 provider 仅 1 次 cold-session 观察**，不是性能基准；baseline CPU 的 143.78 s 含 134.28 s 的 64 步 decode（0.48 tokens/s），candidate CPU 为 46.60 s（1.64 tokens/s），CUDA 为 2.05 s vs baseline 2.60 s（33.17 vs 25.96 tokens/s）。这些数字与 Phase 37/40 的多轮基准测量口径不同，不能跨报告拼接，也不构成加速承诺。

## 2. 前置冻结证据与 draft 门禁 v1

- 本阶段在运行前先校验并绑定 Phase 40 两份冻结报告（SHA/bytes/schema/variant/manifest/quantization 参数/核心指标全部硬校验）：
  - `tools/vlm_m40/out/logits-report-qdq-int8.json`（19,223 B，SHA-256 `d86cfa43d25d14cf7c5b3341fc808b8c50eb3ac89e103a44706daf5ebf8d393b`）：12/12 top1 一致，`logits_min_cosine=0.9963372945785522`，`hidden_max_abs=10.25`；`adopted=false`。
  - `tools/vlm_m40/out/runtime-report-qdq-int8.json`（26,562 B，SHA-256 `e7195eb2dbed779138357bebd9244c641a19e4082abccf12bc106773ce2dc30f`）：baseline/candidate CPU/CUDA 均 `passed`，候选 CPU/CUDA 均 5/5 exact，候选 CUDA `strict_ep=true`、`CUDAInitialized=true`。
- draft 门禁版本：`m41-qdq-int8-gate-v1-draft`（**仅提案，未修改 `m4-fp16-thresholds-v2` 或任何已发布阈值/manifest**）。11 项标准：

| # | 标准 ID | 阈值 | 观察值 | 结果 |
| --- | --- | --- | --- | --- |
| 1 | `prior_logits_top1_agreement` | `>= 0.90` | 1.000000 | 通过 |
| 2 | `prior_logits_min_cosine` | `>= 0.99` | 0.996337 | 通过 |
| 3 | `prior_hidden_max_abs` | `<= 16.0` | 10.250000 | 通过 |
| 4 | `prior_runtime_candidate_cpu` | `passed and 5/5 exact` | passed 5/5 | 通过 |
| 5 | `prior_runtime_candidate_cuda` | `strict_ep=true, passed and 5/5 exact` | passed 5/5 strict=true | 通过 |
| 6 | `long_decode_candidate_cpu_exact` | exact 64-token sequence | exact=true generated=64 matched_prefix=64 | 通过 |
| 7 | `long_decode_candidate_cuda_exact` | exact 64-token sequence | exact=true generated=64 matched_prefix=64 | 通过 |
| 8 | `long_decode_candidate_cross_provider` | identical token sequences | match=true cpu_n=64 cuda_n=64 | 通过 |
| 9 | `long_decode_baseline_cross_provider` | identical token sequences | match=true cpu_n=64 cuda_n=64 | 通过 |
| 10 | `long_decode_canonical_frozen_prefix` | `[1986,2168,7952]` prefix on both providers | cpu=true cuda=true | 通过 |
| 11 | `long_decode_token_coverage` | `>= 32 tokens` | cpu=64 cuda=64 | 通过 |

- 门禁结构：`passed_count=11`、`total_count=11`、`all_passed=true`、`recommended_for_adoption=true`、`recommendation_is_binding=false`、`draft=true`、`signed=false`、`adopted=false`。
- 阻断理由（始终保留，即使 11/11 通过）：
  1. 门禁是 draft 提案，未经 owner 签署；已发布阈值与 manifest 未变更；
  2. 尚未签署任务质量、多图、多轮或真实数据集量化精度评测。
- 该 draft 门禁仅把已冻结的 Phase 40 证据与本次 64-token parity 作为“是否值得进入正式采纳评审”的建议输入，**不构成采纳决定**。

## 3. 64-token 长解码对拍

- 报告：`tools/vlm_m41/out/longdecode-report-qdq-int8.json`（21,670 B，SHA-256 `9a58d223dc89a714231217b7e13c1ab8726e3db23187cb0dd84a2774f3c3e7e1`）。
- Schema：`m41-qwen3vl-4b-qdq-longdecode-report-v1`；`report_type=vlm_m41_qwen3vl_4b_qdq_long_decode_parity_and_gate_v1`；`method` 明确记录为 live Go runtime、CPU/CUDA strict EP、published FP16 baseline vs temporary static QDQ INT8 candidate、64-token greedy canonical long-decode parity、每个 provider 单次运行、Phase 40 冻结证据 gate v1 draft。
- 工具：`tools/vlm_m41/qwen3vl4bqdqdecode`（复用 Phase 35/40 的 `vision/qwen3vl` 与外部 GPU ORT 1.32.0 DLL；RTX 4070 Ti 12 GB 单机；manifest hash verification 开启）。
- fixture：canonical `small_96x64`，96×64 PNG（SHA-256 `c5d4fa12c6cbdd8d6b005c2d1cce889ff589decfe3979760a34de2c5106beb3e`），raw RGB SHA-256 `68610c152ba70d29e1dae1e9ac192f191612870d31cbb97e81fa226b35112bbc`，prompt `What is in this image?`，`prompt_tokens=86`，`image_tokens=70`，`prefill_chunks=1`。
- 解码设置：`max_new_tokens=64`，`temperature=0`（greedy），单次运行（非 repeat/benchmark）。四条路径均生成 64 token 并以 `max_new_tokens` 结束；完整 64-token 序列为：

  `[1986, 2168, 7952, 311, 387, 264, 3070, 52218, 5383, 97219, 16626, 3881, 438, 3070, 2073, 1978, 854, 476, 1036, 15653, 11980, 854, 334, 13, 1084, 374, 31871, 553, 264, 4194, 11, 23925, 88, 11, 323, 33866, 2341, 377, 273, 2456, 11, 3545, 3884, 389, 2310, 12425, 15310, 979, 902, 8286, 374, 3949, 382, 14374, 5309, 19710, 510, 12, 3070, 1636, 1262, 2341, 377, 642]`

- 序列 SHA-256（`json.Marshal([]int)` 紧凑形式）：`baseline_cpu`、`baseline_cuda`、`candidate_cpu`、`candidate_cuda` 均为 `3d05ca52977848a640e56ccb1b590d73c619d053fd19a08b14ef79f9ca5b897d`，因此 `cpu_baseline_candidate_exact=true`、`cuda_baseline_candidate_exact=true`、`candidate_cpu_cuda_tokens_match=true`、`baseline_cpu_cuda_tokens_match=true`，全部 `matched_prefix_tokens=64`、`first_mismatch_index=-1`。
- 执行放置断言（报告逐项记录）：
  - CPU：`policy=cpu_only`、`provider=cpu`、`cuda_initialized=false`、`strict_ep=false`、vision/embed/decoder 均为 `cpu`；
  - CUDA：`policy=require_gpu`、`provider=cuda`、`cuda_initialized=true`、`strict_ep=true`、vision/decoder 为 `cuda`、`embed_tokens` 为 `cpu`；
  - baseline 绑定 Phase 35 manifest SHA `5d71b019…d782`，候选绑定临时 eval manifest SHA `1b51dfd4…3fd4`；`execution.variant` 分别为 `fp16` / `int8-qdq`，`activation_dtype=float16`，`graph_contract_version="3"`，`hash_verify_enabled=true`。
- 长解码 timing（单次观察，已写入 `long_decode.timing_single_run_observation_only=true`）：

| provider | session init | prefill | decode（64 token） | wall | decode tokens/s |
| --- | --- | --- | --- | --- | --- |
| baseline CPU | 36.651788 s | 7151.3669 ms | 134278.3553 ms | 143.778259 s | 0.476622 |
| baseline CUDA | 12.093462 s | 89.7103 ms | 2465.4697 ms | 2.604393 s | 25.958543 |
| candidate CPU | 25.373635 s | 5368.2184 ms | 38906.6038 ms | 46.598583 s | 1.644965 |
| candidate CUDA | 16.752867 s | 88.9005 ms | 1929.5062 ms | 2.054592 s | 33.169108 |

- limitations（与冻结 JSON 一致，6 条）：
  1. 候选 decoder 是 Phase 40/41 仓库外临时静态 QDQ weight-only INT8 评估制品，未发布到 4B 模型/manifest，`adopted=false`；
  2. 长解码仅是单次 greedy 64-token、单 canonical 64×96 fixture 探针（3 token 冻结前缀 + 61 个后续 token），不是任务质量、多图或全模型精度基准；
  3. Timing 是单一 Windows x64 RTX 4070 Ti 主机 cold-session 单次观察（hash verification 开启），不是性能基准、尾延迟或吞吐/峰值显存声明；
  4. draft gate v1 仅为提案，未经 owner 签署，不修改已发布阈值/manifest，`adopted=false` 需等待签署与任务质量/真实数据集评测；
  5. 项目 Python ORT 仅有 CPU execution providers，CUDA 验证仅由本 Go runtime 配合外部 GPU ORT DLL 执行；
  6. 候选 CPU/CUDA 失败会记录为 `load_failed`/`run_failed` 而非静默回退，strict EP fallback 保持禁用，不宣称 CUDA Graph capture、并发或跨平台。

## 4. 冻结证据与校验

| 报告/资产 | 大小 | SHA-256 |
| --- | --- | --- |
| `tools/vlm_m41/out/longdecode-report-qdq-int8.json` | 21,670 B | `9a58d223dc89a714231217b7e13c1ab8726e3db23187cb0dd84a2774f3c3e7e1` |
| Phase 35 4B manifest（只绑定、未改） | 14,984 B | `5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782` |
| 临时 eval manifest（只绑定、不在仓库） | 15,061 B | `1b51dfd496a4054ba4bce56caad3550a4be704477406f29682b176c3b72a3fd4` |

- 独立纯 Go 校验器：`tools/vlm_m41/qwen3vl4bqdqdecodecheck`（封闭 schema `m41-qwen3vl-4b-qdq-longdecode-report-v1`，与 Phase 36/40 校验器解耦）。严格 `DisallowUnknownFields()` 拒绝未知字段与尾部 JSON；锁定报告 SHA、4 条 64-token 序列 SHA、provider/execution/case/usage/finish/timing 与 TPS 一致性、`long_decode` 汇总派生字段、draft gate 11 项标准逐项重算与阻断理由、6 条 limitations 披露关键词、`candidate_evaluation_only=true`/`candidate_published=false`/`adopted=false`；传入 `-manifest` 时绑定未变的 4B manifest（sha/bytes、18 个声明文件、无 `int4/`/`int8/`/`int8-qdq/`/`fp32/` 路径、Phase 34/35 报告摘要、`active_variant=fp16`）。
- 测试：冻结报告 SHA 与 manifest binding、184 项报告 mutation（覆盖 schema/method/模型元数据/量化参数/Phase 40 evidence/fixture/provider execution/case timing/token 序列/long_decode 汇总/gate 标准/adoption/limitations）、未知字段与尾部 JSON 拒绝、manifest 未发布变体拒绝；`go test ./tools/vlm_m41/...`、`go vet ./tools/vlm_m41/...`、`golangci-lint run ./tools/vlm_m41/...` 均通过。
- CI：在 Phase 40 校验段后、multi-DLL matrix 段前新增 Phase 41 校验步骤；报告缺失 skip，存在时用冻结 SHA 校验，并在本地 4B manifest 存在时附带 manifest SHA 绑定。
- 既有冻结哈希复核未变：4B manifest `5d71b019…d782`、2B manifest `671924b9…75188`、Phase 34 报告 `c1eb99ec…7cff`、Phase 35 报告 `671b352f…e4306`、Phase 37 报告 `3a89650a…bcfd`、Phase 38 报告 `84b07c33…ceccd`、Phase 39 报告 `5098648c…843a`、Phase 40 两份报告摘要保持不变；未改动 `models/`、`vision/`、`tools/vlm_m1`、M6 golden、阈值、任何 ONNX/权重或历史报告。

## 5. 仍待实现的任务（Phase 41 之后）

1. **量化精度门禁签署与采纳决策**：Phase 41 的 draft gate v1 仅为提案（未签署、非约束）；仍需 owner 签署正式量化阈值版本，补充更多 fixture、更长自回归视野、多图/多轮与任务质量/真实数据集评测，并完成 manifest 版本化与全部 manifest-bound 报告重签。在此之前 INT4/INT8/QDQ 均 `adopted=false`，`active_variant=fp16`。
2. **4B 安全优化与版本化 rollout**：承接 Phase 39 §6.1，实现动态 KV 容量或按有效长度 attention（全容量 attention / 72 个满容量 ScatterND KV 拷贝为根因证据）；任何 `vision/vlm` 或默认 `PrefillChunkTokens=1024` 变更必须版本化、重导出或重签 manifest-bound 报告，并覆盖 8190-token 精确 prompt 与 chunk 512/1024 @ 7586 token；不得宣称 8192-token 已优化或可用。
3. **4B 完整性能基准与稳定性门禁**：尾延迟分位数、多轮重复、长输出 decode（本阶段仅 64-token 单次 parity 探针）、多图/多轮/视频、并发与多 engine 吞吐、CUDA graph capture、不同 resolution/batch、峰值显存与 `darwin-arm64`/`linux-x64`/CoreML 证据。
4. **4B 任务能力与质量评测**：当前仅 `image_qa`，无 `mask_decoder`、无 `<OBJ>` token（`ObjTokenID=-1`）；OCR、Counting/VQA、Referring、mask/segmentation 与人工标注质量评测仍缺数据集与签署。
5. **2B CUDA 量化复评（阻塞）**：`models/vlm/wevisone-vl-2b-source/` 缺 `model.safetensors`（仅 `mask_decoder.pt`），且 Python ORT 无 CUDA provider；需恢复源权重并完成 GPU 全量 M6 golden/阈值重跑 + manifest/graph-contract bump。
6. **混合 CUDA mask decoder 优化与官方 batch 语义**：严格 CUDA-only 受 `If_01905` + 96 个 `Shape` 派生节点限制；需设计混合 CUDA 方案并正式定义 `decoder_batch_size=16` 官方 batch 语义。
7. **完整人工标注数据集与能力签署**：COCO 5000 图、官方 mask AP/AR、80 类、OCR、Referring、Counting-points、VQA、Matting 仍缺 GT/资产与签署。
8. **正式任务 API 与 manifest 全能力签署**：下一代制品 bump 写入 2B `vlm.safety`、把 `count_box` 纳入 2B `capabilities.tasks` 并重签所有 manifest-bound 报告；4B 在能力验证后走同版本化签署流程。
9. **评测工程化与资产回归残留**：llama.cpp 基线（缺 `llama-cli`/`*.gguf`）、R12 文档、更多 YOLO 变体；`groundingdino`/`groundedsam2`/`efficientsam3` 资产回归缺资产；Depth-Anything-3 真实 ONNX 回归受静态 518×518 限制；预处理 parity vs OpenCV 需系统 Python 3.10 + cv2。
10. **兄弟仓库 raven-go**：`MaskThreshold` 迁入 `ModelConfig` 已实现但尚未提交（`?? doc/`、`?? docs/`）。

## 6. 复现入口

- 量化候选（复用 Phase 40 脚本，输出到仓库外临时目录）：
  `python tools/vlm_m40/qwen3vl4bqdq/quantize_weight_qdq.py --model-dir ../models/vlm/qwen3-vl-4b-onnx --out-dir C:/tmp/m41_qdq`
- 构造临时 eval 目录：
  `python tools/vlm_m40/qwen3vl4bqdq/build_eval_dir.py --model-dir ../models/vlm/qwen3-vl-4b-onnx --quant-dir C:/tmp/m41_qdq --out-dir C:/tmp/m41_eval_qdq`
- 64-token 长解码对拍（需将 CUDA 12.9 bin 加入 PATH 并传入 GPU ORT DLL）：
  `go run ./tools/vlm_m41/qwen3vl4bqdqdecode -baseline-dir models/vlm/qwen3-vl-4b-onnx -candidate-dir C:/tmp/m41_eval_qdq -variant int8-qdq -ort-lib <GPU ORT DLL> -out tools/vlm_m41/out/longdecode-report-qdq-int8.json -max-new 64`
- 校验：
  `go run ./tools/vlm_m41/qwen3vl4bqdqdecodecheck -report tools/vlm_m41/out/longdecode-report-qdq-int8.json -expected-sha256 9a58d223dc89a714231217b7e13c1ab8726e3db23187cb0dd84a2774f3c3e7e1 -manifest models/vlm/qwen3-vl-4b-onnx/manifest.json -expected-manifest-sha256 5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782`
