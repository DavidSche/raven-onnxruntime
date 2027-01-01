# Phase 48 报告：Qwen3-VL-4B contract v4 长上下文覆盖补齐（17/17 gate 通过、候选未发布）

- **日期**：2027-01-01
- **范围**：承接 Phase 47 §“长上下文覆盖补齐”，在已发布的 4B contract v3 与仓库外 Phase 47 contract v4 候选上，用真实 Go `vision/vlm` + `vision/qwen3vl` CUDA 运行时完成 repeat-2000/2200/2500 × chunk 256/512/1024 sweep、精确 8190-token prompt × chunk 256/512/1024、repeat-2500 v3 vs v4 配对基线，并固化独立报告、纯 Go checker 与源码清单。
- **结论（覆盖证据通过、候选未发布）**：冻结报告 `gate_all_passed=true`，**17/17 项 gate 通过**，`recommended=true`、`adopted=false`、`adoption_status=coverage_evidence_only_candidate_not_published`、`published_artifact_modified=false`、`production_default_changed=false`。已发布 4B manifest（`5d71b019…d782`）仍为 contract v3，候选 v4 仍在仓库外目录，未提交未采纳；默认 chunk 1024 未变。

## 1. 总体结果

- 环境：Windows x64、Go 1.26.2、24 logical CPUs、NVIDIA GeForce RTX 4070 Ti 12,282 MiB、driver 621.47、ONNX Runtime 1.32.0 CUDA EP `require_gpu` strict EP。
- 方法：每个用例独立 child 子进程 + fresh engine，greedy `max_new=2`、`SystemPrompt=""`、`MaxTextLen=8192`、单图 fixture `small_96x64`（70 image tokens）、`HashVerifyEnabled=true`、单次运行；父进程 `nvidia-smi memory.used` 100 ms 整卡采样。
- 14 用例：v4 candidate 12（9 repeat + 3 exact-8190）+ published v3 baseline 2（repeat 2500 chunk 512/1024）。

### 1.1 contract v4 chunk sweep（candidate，全部 strict CUDA / hash verified）

| prompt 组 | prompt tokens | chunk 256 `total_ms` | chunk 512 `total_ms` | chunk 1024 `total_ms` | max/min | 峰值 GPU MiB（256/512/1024） | tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| repeat 2000 | 6086 | 22,883.975 | 24,690.059 | 30,042.176 | 1.313 | 11,924 / 11,930 / 11,869 | `[785,2168]` |
| repeat 2200 | 6686 | 29,885.536 | 33,042.666 | 33,631.863 | 1.125 | 11,945 / 11,923 / 11,847 | `[785,2168]` |
| repeat 2500 | 7586 | 48,194.558 | 49,488.236 | 54,838.742 | 1.138 | 11,946 / 11,929 / 11,853 | `[785,2168]` |
| exact 8190 | 8190 | 63,024.271 | 62,579.808 | 99,616.438 | 1.592 | 11,953 / 11,933 / 11,857 | `[785,2168]` |

- 所有用例 `provider=cuda`、`strict_ep=true`、`cuda_initialized=true`、`fallback_reason=""`、`variant=fp16`、`activation_dtype=float16`、`hash_verify_enabled=true`、`graph_contract_version=4`、`finish_reason=max_new_tokens`、`generated_tokens=2`、`tokens_sha256` 与 `[785,2168]` 一致。
- 全部 prompt token 命中目标（6086/6686/7586/8190）、`image_tokens=70`、`text_prompt_tokens=6016/6616/7516/8120`、prefill chunk 数等于 `ceil(prompt/chunk)`（repeat: 24/12/6、27/14/7、30/15/8；exact-8190: 32/16/8）。
- max v4 chunk 比 `1.59183 ≤ 3.0`（复用 Phase 38/39 既有 chunk cliff factor，未新增阈值）。
- 每个用例 GPU 采样成功（`sampler_error=""`、samples 336–1108、idle 311–318 MiB、peak 11,847–11,953 MiB、post 311–318 MiB）。

### 1.2 精确 8190-token prompt（`max_text_len` 边界）

- 构造：`strings.Repeat("benchmark context token ", 2700) + " padding context now" + "What is in this image?"`；实测 `prompt_tokens=8190`，`8190 + 2 = 8192 == manifest.max_text_len`，`finish_reason=max_new_tokens`。
- chunk 256/512/1024 全部 `prefill_chunks=32/16/8`、`tokens=[785,2168]` 跨 chunk 完全相等；`prefill_ms=62,902.976 / 62,494.070 / 99,529.823`、`decode_ms=75.789 / 44.904 / 46.470`、`engine_init_ms=10,578.829 / 10,648.854 / 10,682.119`。
- 该 prompt 为合成构造（2700 次重复冻结前缀 + 固定 filler + 固定后缀），token 分布非自然文本；报告 limitations 已显式声明。

### 1.3 repeat 2500 fresh 配对基线（v3 published vs v4 candidate）

| chunk | 角色 | total_ms | prefill_ms | decode_ms | 峰值 GPU MiB | tokens | speedup |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 512 | published v3 | 144,550.736 | 144,443.311 | 41.855 | 11,927 | `[785,2168]` | — |
| 512 | candidate v4 | 49,488.236 | 49,397.796 | 46.291 | 11,929 | `[785,2168]` | **2.9209×** |
| 1024 | published v3 | 177,676.216 | 177,570.297 | 42.399 | 11,900 | `[785,2168]` | — |
| 1024 | candidate v4 | 54,838.742 | 54,756.404 | 42.422 | 11,853 | `[785,2168]` | **3.2400×** |

- 两组配对均 `tokens_equal=true`、`prompt_tokens_equal=true`、`candidate_faster=true`、`speedup>1.0`；total_ms 含子进程内 engine init（约 10.5–10.8 s），两侧同口径。
- 历史参考：Phase 39 v3 chunk 256 repeat 2500 为 188.803 s / 11,935 MiB；Phase 47 v4 chunk 256 repeat 2500 为 94.170 s / 11,867 MiB；本阶段 v4 chunk 256 为 48.195 s / 11,946 MiB（不同阶段独立单次运行，不作为配对门禁）。

## 2. 实现与门禁

### 2.1 runner 与冻结资产绑定

- 新增 `tools/vlm_m48/qwen3vl4blongctx/main.go`（schema `m48-qwen3vl-4b-v4-longctx-report-v1`、report_type `vlm_m48_qwen3vl_4b_v4_long_context_coverage`、runner prefix `longctx:`）：`planCases()` 生成 14 用例，父进程逐用例拉起 child（`-child` 内部模式、10 分钟超时）并启动 `nvidia-smi --query-gpu=memory.used` 100 ms 采样 goroutine。
- 父进程硬绑定并校验：published 4B manifest `5d71b019…d782` / 14,984 B、decoder `fbeaa4a7…636e` / 765,660 B、data `40b4528e…9cf7` / 8,044,544,000 B；candidate v4 manifest `e69b79bc…d353` / 14,984 B、decoder `6206130d…35b0c` / 766,560 B、同一 data；Phase 47 conversion record `5b8a72ab…e016` / 5,435 B（schema `m47-dynamic-kv-graph-conversion-v1`、contract 3→4、72 个 Concat、0 ScatterND、axis=2、source/candidate bindings）；fixture SHA `c5d4fa12…beb3e`；运行前后 published/candidate manifest/decoder/data 未变。
- 报告 `runtime_sources` 锁定 5 项：`vision/vlm/{manifest.go,kv_cache.go,engine.go}`、`vision/qwen3vl/qwen3vl.go`、`tools/vlm_m48/qwen3vl4blongctx/main.go`。
- `generated_at=2027-01-01T05:00:23Z`；`threshold_version=m4-fp16-thresholds-v2`。

### 2.2 17 项 gate

| # | gate id | 结果 | detail 摘要 |
| --- | --- | --- | --- |
| 1 | `published_4b_manifest_unchanged` | 通过 | manifest/decoder/data unchanged |
| 2 | `candidate_4b_artifact_matches_conversion_record` | 通过 | source/candidate bindings=true |
| 3 | `candidate_4b_artifact_unchanged_after_runs` | 通过 | manifest/decoder/data unchanged |
| 4 | `conversion_record_matches_frozen_phase47_sha` | 通过 | sha `5b8a72ab…e016` bytes=5435 |
| 5 | `fixture_matches_phase39_png` | 通过 | sha `c5d4fa12…beb3e` |
| 6 | `v4_matrix_12_cases_completed` | 通过 | completed=12/12 |
| 7 | `v3_paired_baseline_2_cases_completed` | 通过 | completed=2/2 |
| 8 | `all_cases_cuda_strict_ep_hash_verified` | 通过 | verified=true |
| 9 | `all_prompt_tokens_match_targets` | 通过 | all_match=true |
| 10 | `all_prefill_chunks_match_target` | 通过 | all_match=true |
| 11 | `standard_prompts_match_phase39_tokens` | 通过 | tokens `[785 2168]` all_match=true |
| 12 | `exact_8190_prompt_reaches_max_text_len_boundary` | 通过 | exact_cases=3 prompt+new=8192 max_text_len=8192 |
| 13 | `exact_8190_tokens_equal_across_chunks` | 通过 | cases=3 tokens_equal=true |
| 14 | `paired_repeat2500_chunk512_tokens_equal_and_candidate_faster` | 通过 | tokens/prompt equal speedup=2.921 |
| 15 | `paired_repeat2500_chunk1024_tokens_equal_and_candidate_faster` | 通过 | tokens/prompt equal speedup=3.240 |
| 16 | `all_cases_gpu_memory_sampled` | 通过 | all_sampled=true |
| 17 | `v4_chunk_ratio_within_existing_3x_cliff_factor` | 通过 | max_ratio=1.592 factor=3.0 |

### 2.3 纯 Go checker、源码清单与 CI

- `tools/vlm_m48/02_hash_sources.py` 生成 `tools/vlm_m48/out/phase48_source_manifest.txt`：schema `phase48-qwen3vl4b-v4-longctx-source-manifest-v1`、roots `vision/vlm,vision/qwen3vl,tools/vlm_m48`、suffixes `.go,.py`、排除自引用 `qwen3vl4blongctxcheck`；75 文件 / 24,953 行，aggregate `f93b6b83c2490ad31a3e046de7d044aff5bb6540d80d379bb58bd571110bf1b6`。
- `tools/vlm_m48/qwen3vl4blongctxcheck`：纯 Go、`DisallowUnknownFields` + 拒绝尾部 JSON；严格校验报告 SHA/bytes、17 gate 顺序/detail、14 用例全部字段与语义不变量、配对/summary/exact 边界、published/candidate/conversion 绑定与 5 项 runtime sources；并校验 source manifest 头部/排序/聚合哈希/files/lines/必需路径/排除自引用路径，`-repo-root` 时逐文件复算 SHA 与总行数。
- 测试 `main_test.go`：冻结报告校验、未知字段/尾随 JSON 拒绝、196 项报告 mutation、12 项 published manifest 结构 mutation、20 项 conversion record mutation、manifest/source manifest 绑定与篡改/漂移拒绝；`go test ./tools/vlm_m48/qwen3vl4blongctxcheck -count=1` 全部通过（228 项 mutation 拒绝）。
- CLI 全绑定（含仓库外 candidate manifest 与 record）本地端到端通过：
  `go run ./tools/vlm_m48/qwen3vl4blongctxcheck -report tools/vlm_m48/out/long-context-v4-report.json -expected-sha256 dd16481b53c2e2a17984bb17c4b8a7cbb4b51ce1f11c926322301b3538fa17a4 -manifest-4b models/vlm/qwen3-vl-4b-onnx/manifest.json -expected-4b-manifest-sha256 5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782 -candidate-manifest E:/study-place/Davidche/2026/raven/_vlm_m47/4b-v4/manifest.json -expected-candidate-manifest-sha256 e69b79bc434e4bc3ae89a5e397d41d8c6eaa279ff8247d05d24b2e800d29d353 -record-4b E:/study-place/Davidche/2026/raven/_vlm_m47/4b-record.json -source-manifest tools/vlm_m48/out/phase48_source_manifest.txt -repo-root .`
- CI 在 Phase 47 步骤后、ORT multi-DLL matrix 前新增 Phase 48 步骤：报告缺失 skip；存在时冻结 SHA + source manifest + `-repo-root .`，本地 4B manifest 存在时条件绑定 `-manifest-4b` 与冻结 SHA（`models/vlm` 为符号链接/未跟踪资产，沿用条件绑定范式）。

## 3. 冻结证据

| 资产 | 大小 | SHA-256 / aggregate |
| --- | --- | --- |
| `tools/vlm_m48/out/long-context-v4-report.json` | 36,475 B | `dd16481b53c2e2a17984bb17c4b8a7cbb4b51ce1f11c926322301b3538fa17a4` |
| `tools/vlm_m48/out/phase48_source_manifest.txt` | 75 files / 24,953 lines | aggregate `f93b6b83c2490ad31a3e046de7d044aff5bb6540d80d379bb58bd571110bf1b6` |
| 4B 已发布 manifest（未改） | 14,984 B | `5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782` |
| 4B 已发布 decoder（未改） | 765,660 B | `fbeaa4a7fa493fea9c58c89c814fa1c07345288b3541726da43864d1905f636e` |
| 4B 已发布 external data（未改） | 8,044,544,000 B | `40b4528e8b106332adb14aa0602715e2eabea3991785852a78decee58ba89cf7` |
| 仓库外 candidate v4 manifest（未入库） | 14,984 B | `e69b79bc434e4bc3ae89a5e397d41d8c6eaa279ff8247d05d24b2e800d29d353` |
| 仓库外 candidate v4 decoder（未入库） | 766,560 B | `6206130dbd2829dcb137c4dcd087daf8d9aa9cb4998b3b80f6d8de1f00d35b0c` |
| 仓库外 Phase 47 4B conversion record（未入库） | 5,435 B | `5b8a72ab20c3ea9acc5c947dac46c9b208c966d5806a047359b4d1bca02de016` |

- 既有冻结哈希复核未变：2B/4B manifest、ONNX/权重/external data、M6 golden、阈值、Phase 1–47 全部冻结报告（含 Phase 47 报告 `9477d64f…f44c2` 与源码清单 `ae1f9ecb…dbec6f`）、`tools/vlm_m47/**`、`vendor/`、`tools/vlm_m1/_onnx_builders.py`、`vision/wevisone` 生产代码、`vision/vlm/eval`、`tools/vlm_m5`/`m6` 源码清单；未写入 `models/`。

## 4. 限制（报告 limitations 8 条摘要）

1. 已发布 4B manifest/decoder/external data/权重/阈值/M6 golden 与 Phase 1–47 冻结报告未改；contract v4 仍是仓库外候选，published manifest 仍 v3，未提交未采纳。
2. 单机 Windows x64（RTX 4070 Ti 12 GiB）；每用例单次 fresh 子进程，属于单次观测，不建立尾延迟分位/抖动/生产吞吐。
3. 覆盖仅单图 96×64 fixture（70 image tokens）、system prompt 为空、greedy max_new=2、合成重复前缀 prompt；不覆盖多图/多轮/视频/长输出/任务质量/batch>1/并发或多 engine/CUDA Graph/其他平台或 provider。
4. 精确 8190-token prompt 为合成：2700 次冻结前缀 + 固定 filler `" padding context now"` + 冻结后缀；实测 prompt 8190 且 8190+2=8192=max_text_len，但分布非自然文本。
5. fresh published v3 配对基线仅 repeat 2500 chunk 512/1024；repeat 2500 v3 chunk 256 与 Phase 47 v4 chunk 256 仅为历史冻结参考；repeat 2000/2200 与 exact-8190 没有本阶段 fresh v3 基线。
6. GPU 内存为整卡 `nvidia-smi memory.used` 100 ms 采样，可能漏掉子采样尖峰且不归因进程/adapter；speedup 来自 child `total_ms`（含 engine init）。
7. chunk 比例门禁复用既有 3× cliff factor，不新增精度/性能阈值；重复前缀 greedy tokens 断言为 `[785,2168]`，exact-8190 断言跨 chunk token 相等。
8. 未改变生产默认（`production_default_chunk_tokens=1024`），未执行 candidate rollout/adoption；Phase 48 source manifest 仅哈希 `vision/vlm`、`vision/qwen3vl`、`tools/vlm_m48` 并排除自引用 checker 包，历史清单保持未变。

## 5. 仍待实现的任务（Phase 48 之后）

1. **contract v4 采纳与 rollout**：以独立版本化流程把 2B/4B v4 候选发布为新 manifest/图制品（`graph_contract_version=4`），当前 `adopted=false`、候选仅仓库外、published manifest 仍 v3；明确 2B fp16 candidate 移除 fp32 variant 的 `active_variant`/`verified_precisions` 语义；重签全部 manifest-bound 报告（2B/4B、M5/M6 源清单聚合等）。
2. **配对基线与形态补齐**：repeat 2000/2200 与 exact-8190 的 fresh v3 基线；v3 chunk 256 与多 chunk 历史参考统一重测；converter 对非 separate-embedding/其他模型 topology 的泛化；2B 长上下文覆盖。
3. **更高阶量化与精度修正**：activation 量化/校准（AWQ/GPTQ 风格）、LSQ/AdaRound/keep-up、低秩修正；定位 2B/4B CPU↔CUDA 分歧根因（反量化/累加/FP16 舍入/QDQ 节点位置）；新图/新配方必须新阶段版本化制品，不得改写 Phase 40/44/45/46 冻结证据与阈值。
4. **4B 量化门禁正式签署**：Phase 44 draft v3 仍 15/18 未签署（`active_variant=fp16`）；扩展长视野/多图/多轮/真实任务质量评测后再走 manifest rollout 与报告重签。
5. **2B/4B 源权重侧完整复评**：2B `models/vlm/wevisone-vl-2b-source/model.safetensors` 缺失（manifest `present=false`）、4B `qwen3-vl-4b-source` 缺失仍阻塞；恢复后完成 GPU 全量 M6 golden/阈值重跑与 manifest/graph-contract bump。
6. **完整性能与稳定性门禁**：真实并发/多 engine 吞吐（`opMu` 串行）、batching、CUDA Graph capture、跨平台（`darwin-arm64`/`linux-x64`/CoreML/CUDA13）、视频/多图/多轮、更长尾延迟样本（n≥数百）与峰值显存；严格 CUDA-only 仍受 `If_01905` + 96 个 `Shape` 派生节点限制，需混合 CUDA mask decoder 与官方 `decoder_batch_size=16` batch 语义。
7. **任务能力与质量评测**：2B OCR/Counting/VQA/Referring/mask/segmentation，4B 仍仅 `image_qa`；完整人工标注数据集（COCO 5000 图、官方 mask AP/AR、80 类、OCR/Referring/Counting-points/VQA/Matting GT 与签署）。
8. **正式任务 API 与 manifest 全能力签署**：下一代制品 bump 写入 2B `vlm.safety`、把 `count_box` 纳入 2B `capabilities.tasks`。
9. **评测工程化与资产回归残留**：llama.cpp 基线、R12 文档、更多 YOLO 变体、`groundingdino`/`groundedsam2`/`efficientsam3` 资产回归、Depth-Anything-3 静态 518×518 限制与真实 ONNX 回归、预处理 parity vs OpenCV（需 Python 3.10 + cv2）、真实模型测试所需环境变量。
10. **兄弟仓库 raven-go**：`MaskThreshold` 迁入 `ModelConfig` 已实现未提交（`?? doc/`、`?? docs/`）。

## 6. 复现入口

- 构建与运行（仓库外输出；需 CUDA 12.9 bin 进 PATH 并传 GPU ORT DLL；14 用例约 17 分钟）：
  `GOCACHE=E:/tmp-gocache go build -o ../_vlm_m48/longctx.exe ./tools/vlm_m48/qwen3vl4blongctx`
  `E:/study-place/Davidche/2026/raven/_vlm_m48/longctx.exe -ort-lib "E:/study-place/Davidche/2026/raven/lib/onnxruntime-win-x64-gpu_cuda12-1.32.0/lib/onnxruntime.dll" -model-4b models/vlm/qwen3-vl-4b-onnx -candidate-4b E:/study-place/Davidche/2026/raven/_vlm_m47/4b-v4 -record-4b E:/study-place/Davidche/2026/raven/_vlm_m47/4b-record.json -out E:/study-place/Davidche/2026/raven/_vlm_m48/report-draft.json -work-dir E:/study-place/Davidche/2026/raven/_vlm_m48/run -fixture tools/vlm_m39/qwen3vl4bprofile/fixtures/small_96x64.png -repo-root .`
- 校验（CI 同口径；本地存在 published 4B manifest 时附加 manifest SHA 绑定）：
  `go run ./tools/vlm_m48/qwen3vl4blongctxcheck -report tools/vlm_m48/out/long-context-v4-report.json -expected-sha256 dd16481b53c2e2a17984bb17c4b8a7cbb4b51ce1f11c926322301b3538fa17a4 -source-manifest tools/vlm_m48/out/phase48_source_manifest.txt -repo-root .`
- 重算源码清单（任何被哈希 `.go`/`.py` 改动后必须执行）：`python tools/vlm_m48/02_hash_sources.py`
