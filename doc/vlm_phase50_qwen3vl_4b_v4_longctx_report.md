# Phase 50 报告：Qwen3-VL-4B contract v4 长上下文覆盖补齐（对齐 Phase 49 24 例矩阵，负结果 15/18）

- **阶段**：Phase 50（2027-01-01）
- **范围**：Qwen3-VL-4B 已发布 contract v3 与仓库外 Phase 47 contract v4 候选在同 host、同口径下的 24 例长上下文覆盖；不发布/不采纳 v4，不改生产默认 chunk 1024
- **冻结报告**：`tools/vlm_m50/out/long-context-v4-report.json`（61647 B / SHA-256 `88b0b7cf09309cd6d9f6a8a22a04cad6053b0b9e4fa9776c623218a3cf87e1ba`）
- **门禁结果**：15/18 通过，3 项失败；`recommended=false`、`adopted=false`、`gate_all_passed=false`、`adoption_status=coverage_evidence_only_candidate_not_published`
- **ADR**：`doc/adr/0051-phase50-qwen3vl-4b-v4-longctx-coverage.md`

## 1. 方法与矩阵

1. 运行时：live Go `vision/vlm` + `vision/qwen3vl`，ONNX Runtime 1.32.0 CUDA EP（`RAVEN_VLM_POLICY=require_gpu` strict、`HashVerifyEnabled=true`），`Variant=fp16`、`SystemPrompt=""`、`MaxTextLen=8192`、`MaxNewTokens=2`。published 与 candidate 4B manifest 的 `active_variant` 均为 `fp16`、`variants=['fp16']`，并记录两侧 manifest/decoder/data 哈希。
2. 隔离与采样：每个用例一个独立 child 子进程（10 分钟超时）与 fresh engine；父进程用 `nvidia-smi --query-gpu=memory.used` 每 100 ms 轮询整卡显存，记录 idle/peak/post 与样本数。fixture 为 `tools/vlm_m39/qwen3vl4bprofile/fixtures/small_96x64.png`（SHA `c5d4fa12…beb3e`，70 image tokens）。
3. prompt 配方（4B 空 system prompt，`promptBaseTokens=86`、`promptStepTokens=3`）：
| repeat 1000 | 3086 | `repeat("benchmark context token ", 1000) + "What is in this image?"` | image_tokens=70、text_prompt_tokens=3016 |
| repeat 2000 | 6086 | `repeat("benchmark context token ", 2000) + "What is in this image?"` | image_tokens=70、text_prompt_tokens=6016 |
| repeat 2500 | 7586 | `repeat("benchmark context token ", 2500) + "What is in this image?"` | image_tokens=70、text_prompt_tokens=7516 |
| exact 8190 | 8190 | `repeat("benchmark context token ", 2700) + " padding context now" + "What is in this image?"` | image_tokens=70、text_prompt_tokens=8120 |
4. 24 用例 = 4 个 prompt 组 × 3 个 chunk（256/512/1024）× 2 个角色（`baseline_v3` fresh published v3 / `candidate_v4` external Phase 47 v4），全部行都有 fresh 配对基线，不重用历史 Phase 39/47 计时。
5. 相对 Phase 49 移除了 `precheckPrompts` 前置断言；运行前后校验 published/candidate manifest/decoder/data 哈希、conversion record 绑定与 fixture SHA。
6. **汇总修复记录**：首轮运行发现 runner 父进程存在“预置 `gate_all_passed=true` 且失败后未置 false”的汇总缺陷；修复为 `failed == 0` 后重新生成源码清单并全量重跑 24 例。首轮草稿仅在仓库外 `_vlm_m50/` 保留排查，未入库、未冻结；本报告全部数据来自修复后的重跑。

## 2. 结果

### 2.1 24 用例全部完成（strict CUDA EP + hash verified + GPU 采样）

`total_ms` 含 child 内 engine init；全部用例 tokens 为 `[785,2168]`，`image_tokens=70`，repeat 1000/2000/2500 的 `text_prompt_tokens` 分别 3016/6016/7516，exact 8190 为 8120。

| prompt 组 | prompt tokens | v3 256/512/1024 ms | v4 256/512/1024 ms | v4 max/min | v3 max/min |
| --- | --- | --- | --- | --- | --- |
| repeat 1000 | 3086 | 1783.553 / 1638.804 / 1582.302 | 1136.471 / 1072.968 / 1108.746 | 1.059 | 1.127 |
| repeat 2000 | 6086 | 4893.765 / 30899.265 / 76173.348 | 19644.969 / 21523.737 / 27720.224 | 1.411 | 15.565 |
| repeat 2500 | 7586 | 113396.243 / 142776.372 / 182485.614 | 43796.197 / 44762.654 / 50418.184 | 1.151 | 1.609 |
| exact 8190 | 8190 | 149474.444 / 193694.593 / 224146.368 | 59030.992 / 61935.323 / 76759.379 | 1.300 | 1.500 |

### 2.2 12 行 fresh v3→v4 配对

| prompt 组 | chunk | 目标 prompt | v3 total_ms | v4 total_ms | speedup | tokens_close / equal | v3→v4 peak MiB | candidate faster |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| repeat 1000 | 256 | 3086 | 1783.553 | 1136.471 | 1.5694× | true / true | 10743 → 10684 | true |
| repeat 1000 | 512 | 3086 | 1638.804 | 1072.968 | 1.5274× | true / true | 11033 → 10800 | true |
| repeat 1000 | 1024 | 3086 | 1582.302 | 1108.746 | 1.4271× | true / true | 11649 → 11310 | true |
| repeat 2000 | 256 | 6086 | 4893.765 | 19644.969 | 0.2491× | true / true | 11589 → 11900 | false |
| repeat 2000 | 512 | 6086 | 30899.265 | 21523.737 | 1.4356× | true / true | 11873 → 11888 | true |
| repeat 2000 | 1024 | 6086 | 76173.348 | 27720.224 | 2.7479× | true / true | 11897 → 11839 | true |
| repeat 2500 | 256 | 7586 | 113396.243 | 43796.197 | 2.5892× | true / true | 11886 → 11916 | true |
| repeat 2500 | 512 | 7586 | 142776.372 | 44762.654 | 3.1896× | true / true | 11900 → 11894 | true |
| repeat 2500 | 1024 | 7586 | 182485.614 | 50418.184 | 3.6194× | true / true | 11896 → 11886 | true |
| exact 8190 | 256 | 8190 | 149474.444 | 59030.992 | 2.5321× | true / true | 11856 → 11924 | true |
| exact 8190 | 512 | 8190 | 193694.593 | 61935.323 | 3.1274× | true / true | 11802 → 11856 | true |
| exact 8190 | 1024 | 8190 | 224146.368 | 76759.379 | 2.9201× | true / true | 11844 → 11886 | true |

- speedup 定义：`v3 total_ms / v4 total_ms`。11/12 行 candidate 更快（1.427×–3.619×），但 `repeat 2000 / chunk 256` 为 `0.2491×`（v3 4,893.765 ms vs v4 19,644.969 ms）→ 配对 faster 与 speedup>1 两项 gate 失败。
- token parity：24 用例全部 `[785,2168]`；同角色跨 chunk 完全相等，12 行 `tokens_close=true` 且 `tokens_equal=true`；exact 8190 全部满足 `8190+2=8192=max_text_len` 且 `finish_reason=max_new_tokens`。
- 显存悬崖：v4 最大 chunk 比 `1.411` ≤ 3.0，通过；v3 baseline 在 repeat 2000 组 `max/min=15.565`（chunk 256 4,893.765 ms、峰值 11,589 MiB；chunk 512 30,899.265 ms；chunk 1024 76,173.348 ms），超过既有 3.0 factor，失败。观测上 11.84–11.90 GiB 峰值已逼近本机 12,282 MiB 上限并伴随数量级降速（推测为显存压力/换页，未做进一步根因实验）。

### 2.3 门禁（15/18）

| # | gate id | 结果 | detail |
| --- | --- | --- | --- |
| 1 | `published_4b_manifest_unchanged` | 通过 | manifest_unchanged=true decoder_unchanged=true data_unchanged=true |
| 2 | `candidate_4b_artifact_matches_conversion_record` | 通过 | source_bindings=true candidate_bindings=true record_sha=5b8a72ab20c3ea9acc5c947dac46c9b208c966d5806a047359b4d1bca02de016 |
| 3 | `candidate_4b_artifact_unchanged_after_runs` | 通过 | manifest_unchanged=true decoder_unchanged=true data_unchanged=true |
| 4 | `conversion_record_matches_frozen_phase47_sha` | 通过 | record_sha=5b8a72ab20c3ea9acc5c947dac46c9b208c966d5806a047359b4d1bca02de016 bytes=5435 |
| 5 | `fixture_matches_phase39_png` | 通过 | fixture_sha=c5d4fa12c6cbdd8d6b005c2d1cce889ff589decfe3979760a34de2c5106beb3e |
| 6 | `all_24_cases_completed` | 通过 | completed=24/24 |
| 7 | `all_cases_cuda_strict_ep_hash_verified` | 通过 | verified=true |
| 8 | `all_prompt_tokens_match_targets` | 通过 | all_match=true |
| 9 | `all_prefill_chunks_match_target` | 通过 | all_match=true |
| 10 | `all_prompt_token_accounting_matches` | 通过 | all_match=true |
| 11 | `repeat_tokens_stable_across_chunks_and_close_across_roles` | 通过 | stable_and_close=true |
| 12 | `exact_8190_prompt_reaches_max_text_len_boundary` | 通过 | exact_prompt=8190 max_new=2 max_text_len=8192 boundary=true |
| 13 | `exact_8190_tokens_stable_across_chunks_and_close_across_roles` | 通过 | stable_and_close=true |
| 14 | `paired_all_12_rows_token_parity_and_candidate_faster` | 失败 | rows=12 parity=true faster=false |
| 15 | `paired_all_12_rows_speedup_above_1` | 失败 | rows=12 all_speedup_above_1=false |
| 16 | `all_cases_gpu_memory_sampled` | 通过 | all_sampled=true |
| 17 | `v4_chunk_ratio_within_existing_3x_cliff_factor` | 通过 | max_ratio=1.411 factor=3.0 |
| 18 | `v3_baseline_chunk_ratio_within_existing_3x_cliff_factor` | 失败 | max_ratio=15.565 factor=3.0 |

## 3. 纯 Go checker、源码清单与 CI

- `tools/vlm_m50/02_hash_sources.py` 生成 `tools/vlm_m50/out/phase50_source_manifest.txt`：schema `phase50-qwen3vl4b-v4-longctx-source-manifest-v1`、roots `vision/vlm,vision/qwen3vl,tools/vlm_m50`、suffixes `.go,.py`、排除自引用 `qwen3vl4blongctxcheck`；75 文件 / 25,066 行，aggregate `49d199218e1558e706ab7a2d81722f1ce5637bd0280f1d634ebee4524ea64249`（文件 SHA `68f4324c5881ed13d51ece9470431bc1e2c5e0c37498dfb69454210c25059ac1`，7418 B）。
- `tools/vlm_m50/qwen3vl4blongctxcheck`：纯 Go、`DisallowUnknownFields` + 拒绝尾部 JSON；严格校验报告 SHA/bytes、18 gate 顺序/detail 与 15 通过/3 失败负结果状态、24 用例全部字段与语义不变量、12 行配对/summary/exact 边界（允许已冻结的失败行 `candidate_faster == (speedup > 1)`）、published/candidate/conversion 绑定与 5 项 runtime sources；并校验 source manifest 头部/排序/聚合哈希/files/lines/必需路径/排除自引用路径，`-repo-root` 时逐文件复算 SHA 与总行数。
- 测试 `main_test.go`：冻结报告校验、未知字段/尾随 JSON 拒绝、191 项报告 mutation、20 项 conversion record mutation、2 项 published manifest 结构 mutation、manifest/source manifest 绑定与篡改/漂移拒绝；`go test ./tools/vlm_m50/... -count=1` 通过（`golangci-lint run ./tools/vlm_m50/...` 0 issues；runner 两个冻结未使用 helper 的 lint 豁免限定在 `.golangci.yml` 对应包/标识符）。
- CLI 全绑定（含仓库外 candidate manifest 与 record）本地端到端通过：
  `go run ./tools/vlm_m50/qwen3vl4blongctxcheck -report tools/vlm_m50/out/long-context-v4-report.json -expected-sha256 88b0b7cf09309cd6d9f6a8a22a04cad6053b0b9e4fa9776c623218a3cf87e1ba -manifest-4b models/vlm/qwen3-vl-4b-onnx/manifest.json -expected-4b-manifest-sha256 5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782 -candidate-manifest E:/study-place/Davidche/2026/raven/_vlm_m47/4b-v4/manifest.json -expected-candidate-manifest-sha256 e69b79bc434e4bc3ae89a5e397d41d8c6eaa279ff8247d05d24b2e800d29d353 -record-4b E:/study-place/Davidche/2026/raven/_vlm_m47/4b-record.json -source-manifest tools/vlm_m50/out/phase50_source_manifest.txt -repo-root .`
- CI 在 Phase 49 步骤后、ORT multi-DLL matrix 前新增 Phase 50 步骤：报告缺失 skip；存在时冻结 SHA + source manifest + `-repo-root .`，本地 4B manifest 存在时条件绑定 `-manifest-4b` 与冻结 SHA（`models/vlm` 为符号链接/未跟踪资产，沿用条件绑定范式）。

## 4. 冻结证据

| 资产 | 大小 | SHA-256 / aggregate |
| --- | --- | --- |
| `tools/vlm_m50/out/long-context-v4-report.json` | 61647 B | `88b0b7cf09309cd6d9f6a8a22a04cad6053b0b9e4fa9776c623218a3cf87e1ba` |
| `tools/vlm_m50/out/phase50_source_manifest.txt` | 75 files / 25,066 lines / 7418 B | aggregate `49d199218e1558e706ab7a2d81722f1ce5637bd0280f1d634ebee4524ea64249`；文件 `68f4324c5881ed13d51ece9470431bc1e2c5e0c37498dfb69454210c25059ac1` |
| 4B 已发布 manifest（未改） | 14,984 B | `5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782` |
| 4B 已发布 fp16 decoder（未改） | 765,660 B | `fbeaa4a7fa493fea9c58c89c814fa1c07345288b3541726da43864d1905f636e` |
| 4B 已发布 external data（未改） | 8,044,544,000 B | `40b4528e8b106332adb14aa0602715e2eabea3991785852a78decee58ba89cf7` |
| 仓库外 candidate v4 manifest（未入库） | 14,984 B | `e69b79bc434e4bc3ae89a5e397d41d8c6eaa279ff8247d05d24b2e800d29d353` |
| 仓库外 candidate v4 fp16 decoder（未入库） | 766,560 B | `6206130dbd2829dcb137c4dcd087daf8d9aa9cb4998b3b80f6d8de1f00d35b0c` |
| 仓库外 Phase 47 4B conversion record（未入库） | 5,435 B | `5b8a72ab20c3ea9acc5c947dac46c9b208c966d5806a047359b4d1bca02de016` |

- 既有冻结哈希复核未变：2B/4B manifest、ONNX/权重/external data、M6 golden、阈值、Phase 1–49 全部冻结报告（含 Phase 47 报告 `9477d64f…f44c2`、Phase 48 报告 `dd16481b…17a4`、Phase 49 报告 `117e7e33…bddc` 与各自源码清单）、`tools/vlm_m47/**`、`tools/vlm_m48/**`、`tools/vlm_m49/**`、`vendor/`、`tools/vlm_m1/_onnx_builders.py`、`vision/wevisone` 生产代码、`vision/vlm/eval`、`tools/vlm_m5`/`m6` 源码清单；未写入 `models/`。

## 5. 限制（报告 limitations 8 条摘要）

1. 已发布 4B manifest/decoder/external data/权重/阈值/M6 golden 与 Phase 1–49 冻结报告未改；contract v4 仍是仓库外候选，published manifest 仍 v3，未提交未采纳；`recommended=false`。
2. 单机 Windows x64（RTX 4070 Ti 12 GiB）；每用例单次 fresh 子进程，属于单次观测，不建立尾延迟分位/抖动/生产吞吐。
3. 覆盖仅单图 96×64 fixture（70 image tokens）、空 system prompt、greedy max_new=2、合成重复前缀 prompt；不覆盖多图/多轮/视频/长输出/任务质量/batch>1/并发或多 engine/CUDA Graph/其他平台或 provider。
4. 精确 8190-token prompt 为合成：2700 次冻结前缀 + 固定 filler `" padding context now"` + 后缀 `"What is in this image?"`；实测 prompt 8190 且 8190+2=8192=max_text_len，但分布非自然文本。
5. 全部 12 个 prompt/chunk 行都有 fresh published v3 基线与 v4 候选运行；未重用历史 Phase 39/47 计时作为配对基线，复用 Phase 38/39 3× chunk-cliff factor，生产默认 chunk 1024 不变。
6. GPU 内存为整卡 `nvidia-smi memory.used` 100 ms 采样，可能漏掉子采样尖峰且不归因进程/adapter；speedup 来自 child `total_ms`（含 engine init）。
7. prompt/token parity 复用既有 M4 FP16 坐标 token 容差（151669–152669，max delta 2）比较 baseline/candidate，并要求同角色跨 chunk 完全相等；token 值按观测冻结（全部 `[785,2168]`）。
8. Phase 50 source manifest 哈希 `vision/vlm`、`vision/qwen3vl`、`tools/vlm_m50` 并排除自引用 checker 包；历史清单与 Phase 47/48/49 冻结报告/源码清单保持未变。

## 6. 仍待实现的任务（Phase 50 之后）

1. **4B v4 显存/图优化与跨显存档位复测**：当前 12 GiB 下 v4 峰值约 11.9 GiB，repeat 2000 chunk 256 反而慢于 v3 且 v3 出现 15.565× 显存悬崖，导致 3 项 gate 失败；需定位峰值来源（动态 KV Concat 临时缓冲/attention workspace/ORT arena）、降低 v4 峰值或 v3 KV 常驻，并在 >=16 GiB / 其他 chunk 与序列长度上复测后重新走门禁；新图/新配方必须新阶段版本化，不得改写本报告。
2. **contract v4 采纳与 rollout**：以独立版本化流程把 2B/4B v4 候选发布为新 manifest/图制品（`graph_contract_version=4`），当前 `adopted=false`、候选仅仓库外、published manifest 仍 v3；明确 2B fp16 candidate 移除 fp32 variant 的 `active_variant`/`verified_precisions` 语义；重签全部 manifest-bound 报告（2B/4B、M5/M6 源清单聚合等）。
3. **配对基线与形态补齐**：在无显存悬崖的 host 上重测 4B 24 例或以多显存档位分层验证；converter 对非 separate-embedding/其他 topology 的泛化；跨模型/任务级长上下文（非合成前缀）评测。
4. **更高阶量化与精度修正**：activation 量化/校准（AWQ/GPTQ 风格）、LSQ/AdaRound/keep-up、低秩修正；定位 2B/4B CPU↔CUDA 分歧根因（反量化/累加/FP16 舍入/QDQ 节点位置）；新图/新配方必须新阶段版本化制品，不得改写 Phase 40/44/45/46 冻结证据与阈值。
5. **4B 量化门禁正式签署**：Phase 44 draft v3 仍 15/18 未签署（`active_variant=fp16`）；扩展长视野/多图/多轮/真实任务质量评测后再走 manifest rollout 与报告重签。
6. **2B/4B 源权重侧完整复评**：2B `models/vlm/wevisone-vl-2b-source/model.safetensors` 缺失（manifest `present=false`）、4B `qwen3-vl-4b-source` 缺失仍阻塞；恢复后完成 GPU 全量 M6 golden/阈值重跑与 manifest/graph-contract bump。
7. **完整性能与稳定性门禁**：真实并发/多 engine 吞吐（`opMu` 串行）、batching、CUDA Graph capture、跨平台（`darwin-arm64`/`linux-x64`/CoreML/CUDA13）、视频/多图/多轮、更长尾延迟样本（n≥数百）与峰值显存；严格 CUDA-only 仍受 `If_01905` + 96 个 `Shape` 派生节点限制，需混合 CUDA mask decoder 与官方 `decoder_batch_size=16` batch 语义。
8. **任务能力与质量评测**：2B OCR/Counting/VQA/Referring/mask/segmentation，4B 仍仅 `image_qa`；完整人工标注数据集（COCO 5000 图、官方 mask AP/AR、80 类、OCR/Referring/Counting-points/VQA/Matting GT 与签署）。
9. **正式任务 API 与 manifest 全能力签署**：下一代制品 bump 写入 2B `vlm.safety`、把 `count_box` 纳入 2B `capabilities.tasks`。
10. **评测工程化与资产回归残留**：llama.cpp 基线、R12 文档、更多 YOLO 变体、`groundingdino`/`groundedsam2`/`efficientsam3` 资产回归、Depth-Anything-3 静态 518×518 限制与真实 ONNX 回归、预处理 parity vs OpenCV（需 Python 3.10 + cv2）、真实模型测试所需环境变量。
11. **兄弟仓库 raven-go**：`MaskThreshold` 迁入 `ModelConfig` 已实现未提交（`?? doc/`、`?? docs/`）。

## 7. 复现入口

- 构建与运行（仓库外输出；需 CUDA 12.9 bin 进 PATH 并传 GPU ORT DLL；24 用例约 35 分钟）：
  `GOCACHE=E:/tmp-gocache go build -o ../_vlm_m50/runner2.exe ./tools/vlm_m50/qwen3vl4blongctx`
  `E:/study-place/Davidche/2026/raven/_vlm_m50/runner2.exe -ort-lib "E:/study-place/Davidche/2026/raven/lib/onnxruntime-win-x64-gpu_cuda12-1.32.0/lib/onnxruntime.dll" -model-4b models/vlm/qwen3-vl-4b-onnx -candidate-4b E:/study-place/Davidche/2026/raven/_vlm_m47/4b-v4 -record-4b E:/study-place/Davidche/2026/raven/_vlm_m47/4b-record.json -out E:/study-place/Davidche/2026/raven/_vlm_m50/report-draft2.json -work-dir E:/study-place/Davidche/2026/raven/_vlm_m50/run -fixture tools/vlm_m39/qwen3vl4bprofile/fixtures/small_96x64.png -repo-root .`
- 校验（CI 同口径；本地存在 published 4B manifest 时附加 manifest SHA 绑定）：
  `go run ./tools/vlm_m50/qwen3vl4blongctxcheck -report tools/vlm_m50/out/long-context-v4-report.json -expected-sha256 88b0b7cf09309cd6d9f6a8a22a04cad6053b0b9e4fa9776c623218a3cf87e1ba -source-manifest tools/vlm_m50/out/phase50_source_manifest.txt -repo-root .`
- 重算源码清单（任何被哈希 `.go`/`.py` 改动后必须执行）：`python tools/vlm_m50/02_hash_sources.py`
