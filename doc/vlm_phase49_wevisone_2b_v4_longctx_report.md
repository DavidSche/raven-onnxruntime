# Phase 49 报告：WeVisOne-VL-2B contract v4 长上下文覆盖补齐

- **阶段**：Phase 49（2027-01-01）
- **范围**：WeVisOne-VL-2B 已发布 contract v3 与仓库外 Phase 47 contract v4 候选在同 host、同口径下的长上下文覆盖；不发布/不采纳 v4，不改生产默认 chunk 1024
- **冻结报告**：`tools/vlm_m49/out/long-context-v4-report.json`（61,904 B / SHA-256 `117e7e338a60c4558da7bc239db9af98c3d3ce068c333863e4c2004f30c2bddc`）
- **门禁结果**：18/18 通过；`recommended=true`、`adopted=false`、`adoption_status=coverage_evidence_only_candidate_not_published`
- **ADR**：`doc/adr/0050-phase49-wevisone-2b-v4-longctx-coverage.md`

## 1. 方法与矩阵

1. 运行时：live Go `vision/vlm` + `vision/wevisone`，ONNX Runtime 1.32.0 CUDA EP（`RAVEN_VLM_POLICY=require_gpu` strict、`HashVerifyEnabled=true`），`Variant=fp16`、`MaxTextLen=8192`、`MaxNewTokens=2`、默认 system prompt `"You are a helpful assistant."`。published manifest 的 `active_variant=fp32`、candidate manifest 的 `active_variant=fp16`，两侧比较时显式使用同一个 verified `fp16` variant，并记录两侧 manifest/decoder/data 哈希。
2. 隔离与采样：每个用例一个独立 child 子进程（10 分钟超时）与 fresh engine；父进程用 `nvidia-smi --query-gpu=memory.used` 每 100 ms 轮询整卡显存，记录 idle/peak/post 与样本数。fixture 为 `tools/vlm_m39/qwen3vl4bprofile/fixtures/small_96x64.png`（SHA `c5d4fa12…beb3e`，20 image tokens）。
3. prompt 配方：
   - repeat：`repeat("benchmark context token ", N) + "What is in this image?"`，经 `wevisone.EncodeChatPrompt` 展开后 `prompt_tokens=47+3N`（N=1000/2000/2500 → 3047/6047/7547），`image_tokens=20`、`text_prompt_tokens=27+3N`；
   - exact 8190：`repeat(prefix, 2713) + "What is in this image? Please answer briefly."`，实测 `prompt_tokens=8190`，`8190+2=8192=max_text_len`。
4. 24 用例 = 4 个 prompt 组 × 3 个 chunk（256/512/1024）× 2 个角色（`baseline_v3` fresh published v3 / `candidate_v4` external Phase 47 v4），全部行都有 fresh 配对基线，不重用历史 Phase 39/47 计时。
5. 运行前 `precheckPrompts` 以真实 tokenizer/imageproc/EncodeChatPrompt 断言目标 token 与记账；运行前后校验 published/candidate manifest/decoder/data 哈希、conversion record 绑定与 fixture SHA。

## 2. 结果

### 2.1 chunk sweep 与配对 speedup

所有 24 用例 `completed=true`、strict CUDA EP、hash verified、GPU 采样成功；`total_ms` 含 child 内 engine init。

| prompt 组 | prompt tokens | v3 256/512/1024 ms | v4 256/512/1024 ms | v4 max/min | v3 max/min |
| --- | --- | --- | --- | --- | --- |
| repeat 1000 | 3047 | 837.610 / 768.702 / 735.489 | 544.816 / 488.292 / 492.624 | 1.116 | 1.139 |
| repeat 2000 | 6047 | 2279.639 / 2074.196 / 1981.875 | 1389.965 / 1238.127 / 1225.312 | 1.134 | 1.150 |
| repeat 2500 | 7547 | 3245.076 / 2969.815 / 2849.376 | 1909.480 / 1728.867 / 1704.347 | 1.120 | 1.139 |
| exact 8190 | 8190 | 3790.058 / 3450.493 / 3407.153 | 2162.780 / 1963.994 / 1928.797 | 1.121 | 1.112 |

| prompt 组 | chunk | 目标 prompt | v3 total_ms | v4 total_ms | speedup | tokens_close / equal | v3→v4 peak MiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| repeat 1000 | 256 | 3047 | 837.610 | 544.816 | 1.5374× | true / true | 5644 → 5562 |
| repeat 1000 | 512 | 3047 | 768.702 | 488.292 | 1.5743× | true / true | 5863 → 5642 |
| repeat 1000 | 1024 | 3047 | 735.489 | 492.624 | 1.4930× | true / true | 6321 → 5968 |
| repeat 2000 | 256 | 6047 | 2279.639 | 1389.965 | 1.6401× | true / true | 6377 → 6930 |
| repeat 2000 | 512 | 6047 | 2074.196 | 1238.127 | 1.6753× | true / true | 6685 → 6808 |
| repeat 2000 | 1024 | 6047 | 1981.875 | 1225.312 | 1.6174× | true / true | 7275 → 7564 |
| repeat 2500 | 256 | 7547 | 3245.076 | 1909.480 | 1.6995× | true / true | 6903 → 8193 |
| repeat 2500 | 512 | 7547 | 2969.815 | 1728.867 | 1.7178× | true / true | 7271 → 8047 |
| repeat 2500 | 1024 | 7547 | 2849.376 | 1704.347 | 1.6718× | true / true | 8007 → 8541 |
| exact 8190 | 256 | 8190 | 3790.058 | 2162.780 | 1.7524× | true / true | 6931 → 8947 |
| exact 8190 | 512 | 8190 | 3450.493 | 1963.994 | 1.7569× | true / true | 7321 → 9039 |
| exact 8190 | 1024 | 8190 | 3407.153 | 1928.797 | 1.7665× | true / true | 8116 → 9575 |

- token 观测：repeat 1000/2000 与 exact 8190 两侧均输出 `[785,2168]`；repeat 2500 两侧均输出 `[1986,2168]`。同角色跨 chunk token 完全相等，12 行配对 `tokens_close=true` 且 `tokens_equal=true`。
- exact 8190：6 个用例全部 `prompt_tokens=8190`、`image_tokens=20`、`text_prompt_tokens=8170`、`generated_tokens=2`、`finish_reason=max_new_tokens`，满足 `8190+2=8192=max_text_len`。
- `v4_max_chunk_ratio=1.134376`、`v3_max_chunk_ratio=1.150244`，均 ≤ 既有 `chunkCliffFactor=3.0`。

### 2.2 门禁（18/18）

| # | gate id | 结果 | detail |
| --- | --- | --- | --- |
| 1 | `published_2b_manifest_unchanged` | 通过 | manifest/decoder/data unchanged |
| 2 | `candidate_2b_artifact_matches_conversion_record` | 通过 | source/candidate bindings + record sha |
| 3 | `candidate_2b_artifact_unchanged_after_runs` | 通过 | manifest/decoder/data unchanged |
| 4 | `conversion_record_matches_frozen_phase47_sha` | 通过 | `4f743db3…792b6` / 4638 B |
| 5 | `fixture_matches_phase39_png` | 通过 | `c5d4fa12…beb3e` |
| 6 | `all_24_cases_completed` | 通过 | 24/24 |
| 7 | `all_cases_cuda_strict_ep_hash_verified` | 通过 | verified=true |
| 8 | `all_prompt_tokens_match_targets` | 通过 | all_match=true |
| 9 | `all_prefill_chunks_match_target` | 通过 | all_match=true |
| 10 | `all_prompt_token_accounting_matches` | 通过 | all_match=true |
| 11 | `repeat_tokens_stable_across_chunks_and_close_across_roles` | 通过 | stable_and_close=true |
| 12 | `exact_8190_prompt_reaches_max_text_len_boundary` | 通过 | 8190+2=8192 |
| 13 | `exact_8190_tokens_stable_across_chunks_and_close_across_roles` | 通过 | stable_and_close=true |
| 14 | `paired_all_12_rows_token_parity_and_candidate_faster` | 通过 | rows=12 parity/faster=true |
| 15 | `paired_all_12_rows_speedup_above_1` | 通过 | all_speedup_above_1=true |
| 16 | `all_cases_gpu_memory_sampled` | 通过 | all_sampled=true |
| 17 | `v4_chunk_ratio_within_existing_3x_cliff_factor` | 通过 | max_ratio=1.134 factor=3.0 |
| 18 | `v3_baseline_chunk_ratio_within_existing_3x_cliff_factor` | 通过 | max_ratio=1.150 factor=3.0 |

### 2.3 纯 Go checker、源码清单与 CI

- `tools/vlm_m49/02_hash_sources.py` 生成 `tools/vlm_m49/out/phase49_source_manifest.txt`：schema `phase49-wevisone2b-v4-longctx-source-manifest-v1`、roots `vision/vlm,vision/wevisone,tools/vlm_m49`、suffixes `.go,.py`、排除自引用 `wevisone2blongctxcheck`；85 文件 / 27,296 行，aggregate `81bf6f104294848eaf9fbd9febe8f610c4aa3b9bb9f87aa0d5898989814c0a9c`（文件 SHA `67abda3610a7677e2a50906c8e46fb1e59b9c49709000e196abaa134c54ce5a4`，90 行）。
- `tools/vlm_m49/wevisone2blongctxcheck`：纯 Go、`DisallowUnknownFields` + 拒绝尾部 JSON；严格校验报告 SHA/bytes、18 gate 顺序/detail、24 用例全部字段与语义不变量、12 行配对/summary/exact 边界、published/candidate/conversion 绑定与 9 项 runtime sources；并校验 source manifest 头部/排序/聚合哈希/files/lines/必需路径/排除自引用路径，`-repo-root` 时逐文件复算 SHA 与总行数。
- 测试 `main_test.go`：冻结报告校验、未知字段/尾随 JSON 拒绝、181 项报告 mutation、20 项 conversion record mutation、2 项 published manifest 结构 mutation、manifest/source manifest 绑定与篡改/漂移拒绝；`go test ./tools/vlm_m49/... -count=1` 通过（`golangci-lint run ./tools/vlm_m49/...` 0 issues；runner 两个冻结未使用 helper 的 lint 豁免限定在 `.golangci.yml` 对应包/标识符）。
- CLI 全绑定（含仓库外 candidate manifest 与 record）本地端到端通过：
  `go run ./tools/vlm_m49/wevisone2blongctxcheck -report tools/vlm_m49/out/long-context-v4-report.json -expected-sha256 117e7e338a60c4558da7bc239db9af98c3d3ce068c333863e4c2004f30c2bddc -manifest-2b models/vlm/wevisone-vl-2b-onnx/manifest.json -expected-2b-manifest-sha256 671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188 -candidate-manifest E:/study-place/Davidche/2026/raven/_vlm_m47/2b-v4/manifest.json -expected-candidate-manifest-sha256 1133cac0478182cc6d1d51f3b58f0a76a04030caa9a51f5f68a13d162ae10cd2 -record-2b E:/study-place/Davidche/2026/raven/_vlm_m47/2b-record.json -source-manifest tools/vlm_m49/out/phase49_source_manifest.txt -repo-root .`
- CI 在 Phase 48 步骤后、ORT multi-DLL matrix 前新增 Phase 49 步骤：报告缺失 skip；存在时冻结 SHA + source manifest + `-repo-root .`，本地 2B manifest 存在时条件绑定 `-manifest-2b` 与冻结 SHA（`models/vlm` 为符号链接/未跟踪资产，沿用条件绑定范式）。

## 3. 冻结证据

| 资产 | 大小 | SHA-256 / aggregate |
| --- | --- | --- |
| `tools/vlm_m49/out/long-context-v4-report.json` | 61,904 B | `117e7e338a60c4558da7bc239db9af98c3d3ce068c333863e4c2004f30c2bddc` |
| `tools/vlm_m49/out/phase49_source_manifest.txt` | 85 files / 27,296 lines | aggregate `81bf6f104294848eaf9fbd9febe8f610c4aa3b9bb9f87aa0d5898989814c0a9c` |
| 2B 已发布 manifest（未改） | 19,618 B | `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188` |
| 2B 已发布 fp16 decoder（未改） | 540,302 B | `bfae902a1697816119d5b47e5d264bf8f9dc9be14399159687bfe08e7561fa26` |
| 2B 已发布 external data（未改） | 3,443,949,568 B | `8f72a72ade75fee898d4c99305aff1aebcfe886277ca72befc709ce2f1935282` |
| 仓库外 candidate v4 manifest（未入库） | 19,185 B | `1133cac0478182cc6d1d51f3b58f0a76a04030caa9a51f5f68a13d162ae10cd2` |
| 仓库外 candidate v4 fp16 decoder（未入库） | 540,786 B | `80ab094c3373bbfa0e563f941d38219282443e111dd759c9dac614c529e5d21a` |
| 仓库外 Phase 47 2B conversion record（未入库） | 4,638 B | `4f743db3cb8a74db6d602e0ba8c9f5174352c762068a4acc0023e5ce808792b6` |

- 既有冻结哈希复核未变：2B/4B manifest、ONNX/权重/external data、M6 golden、阈值、Phase 1–48 全部冻结报告（含 Phase 47 报告 `9477d64f…f44c2`、Phase 48 报告 `dd16481b…17a4` 与各自源码清单）、`tools/vlm_m47/**`、`tools/vlm_m48/**`、`vendor/`、`tools/vlm_m1/_onnx_builders.py`、`vision/wevisone` 生产代码、`vision/vlm/eval`、`tools/vlm_m5`/`m6` 源码清单；未写入 `models/`。

## 4. 限制（报告 limitations 8 条摘要）

1. 已发布 2B manifest/decoder/external data/权重/阈值/M6 golden 与 Phase 1–48 冻结报告未改；contract v4 仍是仓库外候选，published manifest 仍 v3 且 `active_variant=fp32`（比较两侧显式选已验证的 fp16 variant），未提交未采纳。
2. 单机 Windows x64（RTX 4070 Ti 12 GiB）；每用例单次 fresh 子进程，属于单次观测，不建立尾延迟分位/抖动/生产吞吐。
3. 覆盖仅单图 96×64 fixture（20 image tokens）、默认 WeVisOne system prompt、greedy max_new=2、合成重复前缀 prompt；不覆盖多图/多轮/视频/长输出/任务质量/batch>1/并发或多 engine/CUDA Graph/其他平台或 provider。
4. 精确 8190-token prompt 为合成：2713 次冻结前缀 + 固定后缀 `"What is in this image? Please answer briefly."`；实测 prompt 8190 且 8190+2=8192=max_text_len，但分布非自然文本。
5. 全部 12 个 prompt/chunk 行都有 fresh published v3 基线与 v4 候选运行；未重用历史 Phase 39/47 计时作为配对基线，复用 Phase 38/39 3× chunk-cliff factor，生产默认 chunk 1024 不变。
6. GPU 内存为整卡 `nvidia-smi memory.used` 100 ms 采样，可能漏掉子采样尖峰且不归因进程/adapter；speedup 来自 child `total_ms`（含 engine init）。
7. prompt/token parity 复用既有 M4 FP16 坐标 token 容差（151669–152669，max delta 2）比较 baseline/candidate，并要求同角色跨 chunk 完全相等；token 值按观测冻结（repeat 2500 为 `[1986,2168]`，其余 `[785,2168]`），不硬编码 Phase 48 4B token。
8. Phase 49 source manifest 哈希 `vision/vlm`、`vision/wevisone`、`tools/vlm_m49` 并排除自引用 checker 包；历史清单与 Phase 47/48 冻结报告/源码清单保持未变。

## 5. 仍待实现的任务（Phase 49 之后）

1. **contract v4 采纳与 rollout**：以独立版本化流程把 2B/4B v4 候选发布为新 manifest/图制品（`graph_contract_version=4`），当前 `adopted=false`、候选仅仓库外、published manifest 仍 v3；明确 2B fp16 candidate 移除 fp32 variant 的 `active_variant`/`verified_precisions` 语义；重签全部 manifest-bound 报告（2B/4B、M5/M6 源清单聚合等）。
2. **配对基线与形态补齐**：4B 侧对齐 Phase 49 口径（chunk 256 与 repeat 1000 纳入、全部 prompt/chunk 行 fresh v3 基线）；converter 对非 separate-embedding/其他 topology 的泛化；跨模型/任务级长上下文（非合成前缀）评测。
3. **更高阶量化与精度修正**：activation 量化/校准（AWQ/GPTQ 风格）、LSQ/AdaRound/keep-up、低秩修正；定位 2B/4B CPU↔CUDA 分歧根因（反量化/累加/FP16 舍入/QDQ 节点位置）；新图/新配方必须新阶段版本化制品，不得改写 Phase 40/44/45/46 冻结证据与阈值。
4. **4B 量化门禁正式签署**：Phase 44 draft v3 仍 15/18 未签署（`active_variant=fp16`）；扩展长视野/多图/多轮/真实任务质量评测后再走 manifest rollout 与报告重签。
5. **2B/4B 源权重侧完整复评**：2B `models/vlm/wevisone-vl-2b-source/model.safetensors` 缺失（manifest `present=false`）、4B `qwen3-vl-4b-source` 缺失仍阻塞；恢复后完成 GPU 全量 M6 golden/阈值重跑与 manifest/graph-contract bump。
6. **完整性能与稳定性门禁**：真实并发/多 engine 吞吐（`opMu` 串行）、batching、CUDA Graph capture、跨平台（`darwin-arm64`/`linux-x64`/CoreML/CUDA13）、视频/多图/多轮、更长尾延迟样本（n≥数百）与峰值显存；严格 CUDA-only 仍受 `If_01905` + 96 个 `Shape` 派生节点限制，需混合 CUDA mask decoder 与官方 `decoder_batch_size=16` batch 语义。
7. **任务能力与质量评测**：2B OCR/Counting/VQA/Referring/mask/segmentation，4B 仍仅 `image_qa`；完整人工标注数据集（COCO 5000 图、官方 mask AP/AR、80 类、OCR/Referring/Counting-points/VQA/Matting GT 与签署）。
8. **正式任务 API 与 manifest 全能力签署**：下一代制品 bump 写入 2B `vlm.safety`、把 `count_box` 纳入 2B `capabilities.tasks`。
9. **评测工程化与资产回归残留**：llama.cpp 基线、R12 文档、更多 YOLO 变体、`groundingdino`/`groundedsam2`/`efficientsam3` 资产回归、Depth-Anything-3 静态 518×518 限制与真实 ONNX 回归、预处理 parity vs OpenCV（需 Python 3.10 + cv2）、真实模型测试所需环境变量。
10. **兄弟仓库 raven-go**：`MaskThreshold` 迁入 `ModelConfig` 已实现未提交（`?? doc/`、`?? docs/`）。

## 6. 复现入口

- 构建与运行（仓库外输出；需 CUDA 12.9 bin 进 PATH 并传 GPU ORT DLL；24 用例约 8 分钟）：
  `GOCACHE=E:/tmp-gocache go build -o ../_vlm_m49/longctx2b.exe ./tools/vlm_m49/wevisone2blongctx`
  `E:/study-place/Davidche/2026/raven/_vlm_m49/longctx2b.exe -ort-lib "E:/study-place/Davidche/2026/raven/lib/onnxruntime-win-x64-gpu_cuda12-1.32.0/lib/onnxruntime.dll" -model-2b models/vlm/wevisone-vl-2b-onnx -candidate-2b E:/study-place/Davidche/2026/raven/_vlm_m47/2b-v4 -record-2b E:/study-place/Davidche/2026/raven/_vlm_m47/2b-record.json -out E:/study-place/Davidche/2026/raven/_vlm_m49/report-draft.json -work-dir E:/study-place/Davidche/2026/raven/_vlm_m49/run -fixture tools/vlm_m39/qwen3vl4bprofile/fixtures/small_96x64.png -repo-root .`
- 校验（CI 同口径；本地存在 published 2B manifest 时附加 manifest SHA 绑定）：
  `go run ./tools/vlm_m49/wevisone2blongctxcheck -report tools/vlm_m49/out/long-context-v4-report.json -expected-sha256 117e7e338a60c4558da7bc239db9af98c3d3ce068c333863e4c2004f30c2bddc -source-manifest tools/vlm_m49/out/phase49_source_manifest.txt -repo-root .`
- 重算源码清单（任何被哈希 `.go`/`.py` 改动后必须执行）：`python tools/vlm_m49/02_hash_sources.py`
