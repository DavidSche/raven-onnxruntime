# Phase 47 报告：运行时侧动态长度 KV 与 graph contract v4（2B/4B parity 与 4B 长上下文冻结证据，17/17 gate 通过、候选未发布）

- **日期**：2027-01-01
- **范围**：承接 Phase 39 §6.1 与 Phase 46 后续“动态 KV 容量/有效长度 attention”，在仓库外临时候选图上实现 graph contract v4（`ScatterND`→`Concat(axis=2)` 精确长度 KV、符号 `mask_len/past_len/present_len`），为 `vision/vlm` 运行时新增 v3/v4 双模式，并在真实 Go 运行时上完成 2B CUDA/CPU parity、4B CUDA parity 与 4B 长上下文冻结验证。
- **结论（候选验证通过，未采纳未发布）**：冻结报告 `gate_all_passed=true`，**17/17 项 gate 通过**，`recommended=true`、`adopted=false`、`adoption_status=gate_passed_candidate_verified_not_published`、`published_artifact_modified=false`。2B/4B 已发布 manifest、decoder 图、external data、权重、阈值、M6 golden 与 Phase 1–46 冻结报告均未修改；候选图/manifest 仅存在于仓库外目录，未入库未发布。口径沿用既有 M4 FP16 token/hidden 阈值（不新增阈值），并如实记录 CUDA 上 `multi_5obj_480x480` 的 baseline-vs-candidate 两处坐标 token delta=1（v4 candidate 与 golden 完全一致）。

## 1. 总体结果

| 项目 | 2B CPU | 2B CUDA | 4B CUDA |
| --- | --- | --- | --- |
| baseline / candidate 契约 | v3 / v4 | v3 / v4 | v3 / v4 |
| provider / policy | `cpu` / `cpu_only` | `cuda` / `require_gpu` strict EP | `cuda` / `require_gpu` strict EP |
| 覆盖 | 9 贪心生成 + 1 `<OBJ>` hidden | 9 贪心生成 + 1 `<OBJ>` hidden | 3 prompts（含 repeat100） |
| prefill chunk | 256（max chunks=2） | 128（max chunks=3） | 128（repeat100 max chunks=4） |
| token parity | 9/9 逐位相等（`all_tokens_close=true`） | 8/9 逐位相等，`multi_5obj_480x480` 两坐标 token delta=1、均在 FP16 容差内（`all_tokens_close=true`） | 3/3 逐位相等（`all_tokens_exact=true`） |
| golden close / finish / prompt-image | 全通过 | 全通过 | 全通过 |
| `<OBJ>` hidden（v4 vs golden 预算） | 通过：`max_abs=1`、mean 0.049009、excess 0.052507、cosine 0.999999461 | 通过：`max_abs=1`、mean 0.127686、excess 0.080692、cosine 0.999996982 | — |
| multi-chunk 执行 | 是 | 是 | 是 |

### 4B 长上下文（独立子进程）

| 指标 | Phase 39（v3 参考） | Phase 47（v4 candidate） |
| --- | --- | --- |
| repeat / chunk / max_new | 2500 / 256 / 2 | 2500 / 256 / 2 |
| prompt_tokens / image_tokens | 7586 / 70 | 7586 / 70 |
| prefill_chunks | 30 | 30 |
| generated tokens | `[785, 2168]` | `[785, 2168]`（SHA `1abe344f…ccd0e6`，与 Phase 39 一致） |
| finish_reason | `max_new_tokens` | `max_new_tokens` |
| wall seconds | 188.80291 s | 94.170267 s（engine init 10.824835 s；prefill 93.811799 s；decode 0.309732 s） |
| sampled peak GPU MiB | 11,935 MiB | 11,867 MiB（`nvidia-smi memory.used` 100 ms，1054 样本，idle 1033 / post 1024） |
| 结论 | 参考基线 | tokens 匹配、wall 更快、峰值显存更低 |

> 4B 长上下文为单机 Windows x64（RTX 4070 Ti 12 GiB / CUDA 12.9 / ORT 1.32.0）单次子进程观测；整卡采样可能漏掉子采样尖峰；不覆盖精确 8190-token prompt 与 chunk 512/1024 @ 7586 token。

## 2. 实现

### 2.1 Python 图转换工具（仓库外候选）

- `tools/vlm_m47/dynamickv/convert_graph.py`（schema `m47-dynamic-kv-graph-conversion-v1`）：hardlink 复制未变资产，只重写 decoder 图与 manifest；将 KV `ScatterND` 替换为 `Concat(past, updates, axis=2)`（`DynamicKVConcat_present_key_values_<N>_{key,value}`），剪除共享索引链死节点，标注符号维 `attention_mask=["B","mask_len"]`、past KV `["B",8,"past_len",128]`、present KV `["B",8,"present_len",128]`；断言输出无 ScatterND、external data 未变、源 manifest 为 v3，且未知拓扑 fail closed。
- 2B 转换：nodes 2963→2952（pruned 11）、replaced 56、Concat 56、output ScatterND 0；输出 decoder 540,786 B / `80ab094c3373bbfa0e563f941d38219282443e111dd759c9dac614c529e5d21a`；out manifest 19,185 B / `1133cac0478182cc6d1d51f3b58f0a76a04030caa9a51f5f68a13d162ae10cd2`；record 4,638 B / `4f743db3cb8a74db6d602e0ba8c9f5174352c762068a4acc0023e5ce808792b6`。
- 4B 转换：nodes 3787→3776（pruned 11）、replaced 72、Concat 72、output ScatterND 0；输出 decoder 766,560 B / `6206130dbd2829dcb137c4dcd087daf8d9aa9cb4998b3b80f6d8de1f00d35b0c`；out manifest 14,984 B / `e69b79bc434e4bc3ae89a5e397d41d8c6eaa279ff8247d05d24b2e800d29d353`；record 5,435 B / `5b8a72ab20c3ea9acc5c947dac46c9b208c966d5806a047359b4d1bca02de016`。
- 已发布源制品保持未变：2B manifest `671924b9…75188`（19,618 B，`active_variant=fp32`）、decoder `bfae902a…fa26` / data `8f72a72a…95282`；4B manifest `5d71b019…d782`（14,984 B，`active_variant=fp16`）、decoder `fbeaa4a7…636e` / data `40b4528e…9cf7`。conversion record 完整锁定了这些 source SHA 与输出 SHA。

### 2.2 `vision/vlm` 双模式运行时

- `manifest.go`：`DynamicKVGraphContractVersion=4`、`IsSupportedGraphContractVersion` 支持 3/4；`SupportedGraphContractVersion` 仍为 3；其他版本拒绝（`vlm: unsupported graph_contract_version %d (want %d or %d)`）。
- `kv_cache.go`：动态模式 `dynamic`/`pastKV`、精确长度 KV 输出绑定与旧 past 销毁；沿用 `kvInitialDecodeReserve=512`、v3 2× 扩容逻辑。
- `engine.go`：`usesDynamicKV()` 分流到 `runDecoderDynamicBinding`，`IoBinding.BindOutputToDevice(cache_output_memory_info)` 绑定输出，采用精确长度 present 作为下一步 past，步骤后销毁旧 past；支持非绑定 fallback；v4 每步 `attention_mask` 长度 = `past_seq_len+seq_len`，past/present KV 形状精确到有效长度；状态不变量失败时 fail closed。
- 测试：新增 `vision/vlm/dynamic_kv_test.go`（4 测试），调整 `engine_real_test.go` 接受 v3/v4；`go test ./vision/vlm/... -count=1` 全部通过。

### 2.3 运行时源码清单与纯 Go 校验器

- `tools/vlm_m47/02_hash_sources.py`（schema `phase47-dynamic-kv-source-manifest-v1`，roots `vision/vlm,vision/qwen3vl,tools/vlm_m47`，suffixes `.go,.py`，排除 checker 目录避免自引用）生成 `tools/vlm_m47/out/phase47_source_manifest.txt`：76 文件 / 25,500 行，聚合 SHA `ae1f9ecb56457dd3e6da1af2cdcb822004e95ccb909f38a4812d69a172dbec6f`；任何被哈希源码改动后必须重跑。
- `tools/vlm_m47/dynamickvcheck`：严格 `DisallowUnknownFields` + 拒绝尾部 JSON；锁定报告 SHA/bytes、运行时契约、2B/4B 发布制品、2B/4B conversion 全字段与形状、5 个 `runtime_sources` SHA、2B CPU/CUDA 9 条比较与 hidden 指标、4B 3 条比较、长上下文 child 与 GPU 采样、17 条 gate、未采纳状态与 6 条 limitations；锁定 source manifest schema/files/lines/aggregate 与必需路径；支持 `-expected-sha256`、`-manifest-2b`/`-expected-2b-manifest-sha256`、`-manifest-4b`/`-expected-4b-manifest-sha256`、`-source-manifest`/`-repo-root`。
- 测试：`tools/vlm_m47/dynamickvcheck/main_test.go` 覆盖冻结报告严格校验、未知字段/尾部 JSON 拒绝、约 190+ 项报告 mutation、manifest 绑定与篡改拒绝、source manifest 绑定/源码漂移拒绝；`go test ./tools/vlm_m47/dynamickvcheck -count=1` 通过。
- CI：在 Phase 46 校验段后、ORT multi-DLL matrix 段前新增 Phase 47 校验步骤；报告缺失 skip，存在时使用冻结 SHA + `-source-manifest` + `-repo-root .`，并在本地 2B/4B manifest 存在时附加冻结 manifest SHA 绑定。

## 3. 17 项 gate

| # | gate id | 结果 | detail 摘要 |
| --- | --- | --- | --- |
| 1 | `published_2b_artifact_unchanged` | 通过 | manifest/decoder/data=true |
| 2 | `published_4b_artifact_unchanged` | 通过 | manifest/decoder/data=true |
| 3 | `conversion_2b_exact_length_concat` | 通过 | replaced=56 pruned=11 out_scatter=0 concat=56 axis=2 |
| 4 | `conversion_4b_exact_length_concat` | 通过 | replaced=72 pruned=11 out_scatter=0 concat=72 axis=2 |
| 5 | `runtime_contract_versions_3_and_4` | 通过 | supported=[3,4] rejected=[2,5] |
| 6 | `parity_2b_cuda_all_cases_within_m4_fp16_token_tolerance` | 通过 | cases=9 tokens_close=true tokens_exact=false finish/prompt_image=true contracts=3/4 |
| 7 | `parity_2b_cuda_golden_close_all` | 通过 | golden_close=true |
| 8 | `parity_2b_cuda_multichunk` | 通过 | multi_chunk=true max_chunks=3 |
| 9 | `parity_2b_cuda_obj_hidden_within_m4_fp16_budget` | 通过 | within_budget=true exact=false max_abs=1 mean=0.127686 excess=0.080692 cosine=0.999996982 |
| 10 | `parity_2b_cpu_all_cases_within_m4_fp16_token_tolerance` | 通过 | cases=9 tokens_close=true tokens_exact=true contracts=3/4 |
| 11 | `parity_2b_cpu_multichunk` | 通过 | multi_chunk=true max_chunks=2 |
| 12 | `parity_2b_cpu_obj_hidden_within_m4_fp16_budget` | 通过 | within_budget=true exact=false max_abs=1 mean=0.049009 excess=0.052507 cosine=0.999999461 |
| 13 | `parity_4b_cuda_all_prompts_exact` | 通过 | prompts=3 tokens=true finish/prompt_image=true contracts=3/4 |
| 14 | `parity_4b_cuda_multichunk` | 通过 | multi_chunk=true |
| 15 | `long_context_4b_repeat2500_completed` | 通过 | prompt_tokens=7586 generated=2 finish=max_new_tokens contract=4 provider=cuda strict=true |
| 16 | `long_context_4b_matches_phase39_tokens` | 通过 | tokens=[785 2168] want=[785 2168] |
| 17 | `long_context_4b_gpu_memory_sampled` | 通过 | samples=1054 idle=1033 peak=11867 post=1024 err="" |

- 门禁状态：`gate_all_passed=true`、`recommended=true`、`adopted=false`、`adoption_status=gate_passed_candidate_verified_not_published`、`published_artifact_modified=false`；2B/4B 发布 manifest 仍为 contract v3，候选未发布。

## 4. 冻结证据

| 资产 | 大小 | SHA-256 |
| --- | --- | --- |
| `tools/vlm_m47/out/dynamic-kv-report.json` | 31,720 B | `9477d64fdc07bbd045240ec7d9902fc8fb2b09a3861512090ea3be860d8f44c2` |
| `tools/vlm_m47/out/phase47_source_manifest.txt` | 76 files / 25,500 lines | aggregate `ae1f9ecb56457dd3e6da1af2cdcb822004e95ccb909f38a4812d69a172dbec6f` |
| 2B 已发布 manifest（未改） | 19,618 B | `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188` |
| 4B 已发布 manifest（未改） | 14,984 B | `5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782` |
| 仓库外 2B conversion record（未入库） | 4,638 B | `4f743db3cb8a74db6d602e0ba8c9f5174352c762068a4acc0023e5ce808792b6` |
| 仓库外 4B conversion record（未入库） | 5,435 B | `5b8a72ab20c3ea9acc5c947dac46c9b208c966d5806a047359b4d1bca02de016` |

- 报告 schema `m47-dynamic-kv-report-v1`，`report_type=vlm_m47_runtime_dynamic_kv_contract_v4_evidence`，`generated_at=2027-01-01T03:25:23Z`；`runtime_sources` 锁定 `convert_graph.py`、`dynamickv/main.go`、`vision/vlm/{engine.go,kv_cache.go,manifest.go}` 5 项 SHA。
- 既有冻结哈希复核未变：2B/4B manifest、ONNX/权重/external data、M6 golden、阈值、Phase 1–46 全部冻结报告、`vendor/`、`tools/vlm_m1/_onnx_builders.py`、`vision/wevisone` 生产代码、`vision/vlm/eval`、`tools/vlm_m5`/`m6` 源码清单；未写入 `models/`。

## 5. 限制（报告 limitations 6 条摘要）

1. 已发布 2B/4B manifest、ONNX、external data、权重、阈值、M6 golden 与 Phase 1–46 冻结报告未改；contract v4 仅在仓库外候选副本上验证，已发布 manifest 仍为 v3。
2. v4 候选副本 hardlink 复用未变的 vision/embed/mask-decoder 资产与 external data，仅 decoder 图与 manifest 元数据不同；临时候选目录不提交不发布。
3. parity 仅证明同 provider 上相对 v3 baseline 的行为保持，不构成任务质量、跨平台、并发/多 engine、CUDA Graph、batch>1 或任意模型泛化证据。
4. 长上下文只覆盖单机/单卡（RTX 4070 Ti 12 GiB）、repeat 2500（7586 prompt token）、chunk 256、max_new 2 的单次子进程；整卡 `nvidia-smi memory.used` 100 ms 采样可能漏子采样尖峰；不覆盖精确 8190-token prompt 与 chunk 512/1024 @ 7586 token。
5. 转换器只支持已审计的 separate-embedding decoder 布局（所有 ScatterND 均为同 past/present 后缀 KV 更新且共享索引链重写后死亡），其他拓扑 fail closed。
6. 不新增精度/质量阈值：2B golden token 比较与 baseline-vs-candidate token parity 复用既有 M4 FP16 坐标 token 容差（冻结坐标区间内 max delta 2，精确相等另记）；`<OBJ>` hidden 复用既有 M4 FP16 hidden 预算，因为 v4 精确长度 KV 图可能改变 CUDA reduction tiling（本次 CUDA `multi_5obj_480x480` baseline-vs-candidate 精确 token 相等为 false，仅两个坐标 token delta=1，均在冻结容差内）。

## 6. 仍待实现的任务（Phase 47 之后）

1. **contract v4 采纳与 rollout**：以独立版本化流程将 v4 候选发布为新 manifest/图制品（当前 `adopted=false`、候选仅仓库外、发布 manifest 仍 v3），并重签全部 manifest-bound 报告；说明 2B fp16 candidate manifest 移除 fp32 variant 与 `active_variant`/`verified_precisions` 语义。
2. **长上下文覆盖补齐**：chunk 512/1024 @ 7586 token、精确 8190-token prompt、repeat 2000/2200 复测与 v4 收益曲线；分发/多模型 topology 的 converter 泛化。
3. **更高阶量化与精度修正**：activation 量化/校准（AWQ/GPTQ 风格）、LSQ/AdaRound/keep-up、低秩修正；定位 2B/4B CPU↔CUDA 分歧根因（反量化/累加/FP16 舍入/QDQ 节点位置）；新图/新配方必须新阶段版本化制品，不得改写 Phase 40/44/45/46 报告与阈值。
4. **4B 量化门禁正式签署**：Phase 44 draft v3 仍 15/18 未签署，`active_variant=fp16`；扩展长视野/多图/多轮/真实任务质量评测后再走 manifest rollout 与报告重签。
5. **2B/4B 源权重侧完整复评**：2B `model.safetensors` 缺失、4B `qwen3-vl-4b-source` 缺失仍阻塞；恢复后完成 GPU 全量 M6 golden/阈值重跑与 manifest/graph-contract bump。
6. **完整性能与稳定性门禁**：真实并发/多 engine 吞吐（`opMu` 串行）、batching、CUDA Graph capture、跨平台（`darwin-arm64`/`linux-x64`/CoreML/CUDA13）、视频/多图/多轮、更长尾延迟样本（n≥数百）与峰值显存；严格 CUDA-only 仍受 `If_01905` + 96 个 `Shape` 派生节点限制，需混合 CUDA mask decoder 方案与官方 `decoder_batch_size=16` batch 语义。
7. **任务能力与质量评测**：2B OCR/Counting/VQA/Referring/mask/segmentation，4B 仍仅 `image_qa`；完整人工标注数据集（COCO 5000 图、官方 mask AP/AR、80 类、OCR/Referring/Counting-points/VQA/Matting GT 与签署）。
8. **正式任务 API 与 manifest 全能力签署**：下一代制品 bump 写入 2B `vlm.safety`、把 `count_box` 纳入 2B `capabilities.tasks`。
9. **评测工程化与资产回归残留**：llama.cpp 基线、R12 文档、更多 YOLO 变体、`groundingdino`/`groundedsam2`/`efficientsam3` 资产回归、Depth-Anything-3 静态 518×518 限制与真实 ONNX 回归、预处理 parity vs OpenCV（需 Python 3.10 + cv2）、真实模型测试所需环境变量。
10. **兄弟仓库 raven-go**：`MaskThreshold` 迁入 `ModelConfig` 已实现未提交（`?? doc/`、`?? docs/`）。

## 7. 复现入口

- 转换（输出到仓库外目录；需 Python + onnx/numpy，hardlink 复用资产，不写入 `models/`）：
  `python tools/vlm_m47/dynamickv/convert_graph.py --model-dir models/vlm/wevisone-vl-2b-onnx --variant fp16 --out-dir E:/study-place/Davidche/2026/raven/_vlm_m47/2b-v4 --record E:/study-place/Davidche/2026/raven/_vlm_m47/2b-record.json`
  `python tools/vlm_m47/dynamickv/convert_graph.py --model-dir models/vlm/qwen3-vl-4b-onnx --variant fp16 --out-dir E:/study-place/Davidche/2026/raven/_vlm_m47/4b-v4 --record E:/study-place/Davidche/2026/raven/_vlm_m47/4b-record.json`
- 运行冻结验证 runner（需 CUDA 12.9 bin 加入 PATH 并传入 GPU ORT DLL；耗时约 12 分钟；长上下文 10 分钟超时）：
  `go run ./tools/vlm_m47/dynamickv -ort-lib "E:/study-place/Davidche/2026/raven/lib/onnxruntime-win-x64-gpu_cuda12-1.32.0/lib/onnxruntime.dll" -candidate-2b E:/study-place/Davidche/2026/raven/_vlm_m47/2b-v4 -candidate-4b E:/study-place/Davidche/2026/raven/_vlm_m47/4b-v4 -record-2b E:/study-place/Davidche/2026/raven/_vlm_m47/2b-record.json -record-4b E:/study-place/Davidche/2026/raven/_vlm_m47/4b-record.json -out E:/study-place/Davidche/2026/raven/_vlm_m47/report-draft.json -work-dir E:/study-place/Davidche/2026/raven/_vlm_m47/run`
- 校验：
  `go run ./tools/vlm_m47/dynamickvcheck -report tools/vlm_m47/out/dynamic-kv-report.json -expected-sha256 9477d64fdc07bbd045240ec7d9902fc8fb2b09a3861512090ea3be860d8f44c2 -manifest-2b models/vlm/wevisone-vl-2b-onnx/manifest.json -expected-2b-manifest-sha256 671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188 -manifest-4b models/vlm/qwen3-vl-4b-onnx/manifest.json -expected-4b-manifest-sha256 5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782 -source-manifest tools/vlm_m47/out/phase47_source_manifest.txt -repo-root .`
- 重算源码清单（任何被哈希 `.go`/`.py` 改动后必须执行）：`python tools/vlm_m47/02_hash_sources.py`
