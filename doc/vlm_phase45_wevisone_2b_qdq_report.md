# Phase 45 报告：WeVisOne-VL-2B 静态 QDQ weight-only INT8 decoder 候选复评（draft 门禁 v1，负结果 6/16 未通过且未采纳）

- **日期**：2027-01-01
- **范围**：绕开 2B 源权重 `model.safetensors` 缺失阻塞，直接对已发布 2B FP16 decoder 图做 **静态 QDQ weight-only INT8** 临时候选转换（与 Phase 40/44 的 4B 配方对齐），在现有 10 个 M1 golden fixture（9 个 greedy 生成夹具 + 1 个 teacher-forced `<OBJ>` pre-final-RMSNorm hidden 采集夹具）上比较已发布 FP16 CUDA baseline 与临时候选在 CPU / strict CUDA EP 两条路径的 parity，并按既有 M4 `m4-fp16-thresholds-v2` 阈值提出 16 项 draft 门禁 v1。
- **结论（负结果，诚实记录）**：**2B 静态 QDQ weight-only INT8 候选未通过门禁，draft 门禁 v1 仅 6/16 通过**。3 条身份/产物校验、CPU/CUDA 两条 provider 执行校验、baseline FP16 CUDA 兼容性对照均通过；但候选在 CPU 与 CUDA 上均只在 7/9 生成夹具满足 FP16 生成容差（`extreme_wide_1024x96`、`ocr_chinese_512x256` 坐标 token 超出 ±2 容差），`obj_capture_square` hidden 超出 M4 FP16 预算（CPU `max_abs=35.8953` / `cosine=0.998449` / `max_excess_ratio=1.7561`；CUDA `max_abs=76.8953` / `cosine=0.998103` / `max_excess_ratio=3.6480`，预算 `max_excess_ratio<=1.0`、`cosine>=0.9999`），且候选 CPU↔CUDA 生成序列仅 5/9 完全一致、hidden SHA 不同。`gate_all_passed=false`、`recommended=false`、`adopted=false`、`adoption_status=not_adopted_gate_failed`；2B 已发布 manifest `671924b9…75188`（`active_variant=fp32`）及全部冻结制品未改动，候选未发布。结论：**2B 上当前 weight-only QDQ INT8 配方同样不足以替代 FP16**（与 4B Phase 44 负结果一致）；未来需要更细量化（per-group/per-channel 权重 + activation 量化/LSQ 校准或 keep-up 修正）并重新走版本化评估，本阶段不修改任何既有阈值或冻结证据。

## 1. 总体结果

| 项目 | baseline FP16 CUDA | candidate `int8-qdq` CPU | candidate `int8-qdq` CUDA |
| --- | --- | --- | --- |
| manifest SHA-256 | `671924b9…75188`（19,618 B，已发布） | `9b41fcbb…5908b0`（17,763 B，临时 eval-only，未发布） | 同左 |
| 状态 / 用例数 | `completed` / 10 | `completed` / 10 | `completed` / 10 |
| provider / policy | `cuda` / `require_gpu`（strict EP） | `cpu` / `cpu_only` | `cuda` / `require_gpu`（strict EP） |
| vision / embed / decoder / mask | `cuda` / `cpu` / `cuda` / `cpu` | `cpu` / `cpu` / `cpu` / `cpu` | `cuda` / `cpu` / `cuda` / `cpu` |
| activation dtype / graph contract | `float16` / `3` | `float16` / `3` | `float16` / `3` |
| ORT 版本 | 1.32.0 | 1.32.0 | 1.32.0 |
| FP16 生成容差（9 生成夹具） | **9/9 通过**（control） | **7/9 通过**（失败：extreme_wide、ocr_chinese） | **7/9 通过**（失败：extreme_wide、ocr_chinese） |
| strict golden 生成精确（9 生成夹具） | 8/9 精确（multi_5obj 因 FP16 坐标漂移不精确） | **3/9 精确**（seg、blank、no_match） | **2/9 精确**（blank、no_match） |
| 生成文本逐字节等于 golden | 8/9 | **3/9**（与 CPU strict 相同） | **2/9**（与 CUDA strict 相同） |
| `obj_capture_square` hidden 预算 | **通过**（`max_abs=6.0925`、`cosine=0.999993`、`max_excess_ratio=0.2799`） | **失败**（`max_abs=35.8953`、`cosine=0.998449`、`max_excess_ratio=1.7561`） | **失败**（`max_abs=76.8953`、`cosine=0.998103`、`max_excess_ratio=3.6480`） |
| CPU↔CUDA 生成 token 一致 | —（仅一条 CUDA baseline） | **5/9 一致**（不同：square、seg、wide、tall） | 同左 |
| CPU↔CUDA hidden SHA 一致 | — | **不一致**（CPU `fd591c6b…c6fb4` vs CUDA `30c93ddf…19a0`） | 同左 |
| draft 门禁结果 | — | **6/16 通过**，`gate_all_passed=false`，`recommended=false`，`adopted=false` | 同左 |

> 说明：报告中的 timing 为单机 Windows x64（RTX 4070 Ti / CUDA 12.9 / ORT 1.32.0）单次顺序运行观察，仅作记录（`timing_observation_only=true`），不是吞吐基准、尾延迟或显存声明。候选与 baseline 都由 runner 在同一次运行中通过真实 Go 运行时加载执行；候选目录只包含临时 QDQ decoder，视觉与 embedding 图通过 Windows junction/hardlink 复用已发布 FP16/FP32 文件（保留发布布局 `fp16/`、`fp32/`，仅 `decoder.onnx(.data)` 替换为 `int8-qdq/` 下候选），候选目录与量化目录均在 `C:/tmp` 下并在完成后清理，未写入 `models/`。

## 2. 量化配方、产物与 10 夹具结果

### 量化配方与身份

- 源制品：已发布 `models/vlm/wevisone-vl-2b-onnx`（manifest `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`，19,618 B；`model_family=wevisone-vl`，`model_revision=tencent/WeVisOne-VL-2B@fcf8c8ca7fa481b514005ef591c8b72bed39618a`，`weights_sha256=5a843ab4…5f5f9e`，`graph_contract_version=3`，`active_variant=fp32`；manifest 不含任何 `int8-qdq` 变体/文件）。
- 源 decoder：`fp16/decoder.onnx` 540,302 B / SHA-256 `bfae902a1697816119d5b47e5d264bf8f9dc9be14399159687bfe08e7561fa26`；`fp16/decoder.onnx.data` 3,443,949,568 B / SHA-256 `8f72a72ade75fee898d4c99305aff1aebcfe886277ca72befc709ce2f1935282`。
- 转换：手写 ONNX 图变换（`quantize_static` 会 deepcopy/tempdir 与外部数据 hardlink 冲突，故绕开）——对 2D FP16 MatMul 常量权重按 **per-output-channel（axis=1）对称 INT8** 量化，FP16 scale，插入 `DequantizeLinear(axis=1)` → FP16 权重，激活保持 FP16，无 calibration（`calibration=none_weight_only`）；共转换 **196** 个 MatMul 权重，显式排除 `MatMul_02959`（`d_lm_head_w` `[2048,152680]`，logits head）。
- 候选 decoder：`decoder.onnx` 357,740 B / SHA-256 `c8cce72380770e9c4a9d46c15af62d69b076038d6f79eda01933076035cac3cd`；`decoder.onnx.data` 2,036,043,776 B / SHA-256 `ff90beb734624f56c9a588046ca33f6f352e4e05011cdb64c9af77491ef17745`。
- 记录文件：`conversion_record.json` 26,137 B / SHA-256 `6f99fe71b8ce7be141672521f8295e357f594d7539a3f6b9424b3c29f6883bde`（schema `m45-wevisone-2b-qdq-conversion-record-v1`，mode `int8-qdq-weight-only`，bits 8，symmetric true，nodes_excluded `["MatMul_02959"]`，converted_count 196，source_decoder_path `fp16/decoder.onnx`）；`quantization_record.json` 843 B / SHA-256 `f9337ead6adaaed73acce60b7d4867aea794d52cd4bb2e8257ac02a3f7cfd73b`。
- 候选 eval manifest：17,763 B / SHA-256 `9b41fcbbc9c9ff4f7a1e0668624cac4b4bff80faab131c8d225d4f9c7d5908b0`（`published=false`，eval-only；只在本机 `C:/tmp/m45_eval2` 存在）；候选执行产物标识为 `wevisone-vl@tencent/WeVisOne-VL-2B@fcf8c8ca…#manifest-sha256:9b41fcbb…5908b0`。

### 10 个 M1 golden 夹具

- 冻结 golden：`tools/vlm_m1/fixtures/m1_golden.json` 336,271 B / SHA-256 `16dd06cf8b35a63db94f93872d6180fb27b95f97d9bca548b81640efdf6af99a`；`obj_capture_square` 的 `case_obj_capture_square.npz` 26,461,886 B / SHA-256 `5eaa61cdac82100b5f82d811669ac2fb64d4d960dedbc8ed7f03a3c4265e4b9c`；`vision_image_features` 参考 SHA-256 `20c81bf07c46ba45cb0cbc2a612d15ff7b78b535cc6b14d815de572aae0055a8`；`obj_pre_norm_hidden` 参考 SHA-256 `4fc360cce7984d90de32084a74a6eef83893364577883ff823e6c1e1a539ef89`。
- 9 个生成夹具（`max_new_tokens=96`，全部期望 finish 为 `stop`）：`square_1to1_1obj`（16 token）、`seg_square_1obj`（18）、`wide_2obj_640x320`（16）、`tall_1obj_320x640`（16）、`extreme_wide_1024x96`（11）、`ocr_chinese_512x256`（12）、`blank_empty_320x192`（11）、`multi_5obj_480x480`（31）、`no_match_unicorn_384x384`（7）；每夹具期望 token ID 序列 SHA-256、期望文本 SHA-256、期望 box 数/坐标 token 数/`<OBJ>` 位置/语法结果均冻结在报告 `fixtures` 中。
- 第 10 个夹具 `obj_capture_square` 为 teacher-forced `<OBJ>` hidden 采集（`obj_token_index=184`、`obj_input_token_id=152678`、hidden 长度 2048），不参与生成 token parity 判据，而用于 M4 FP16 hidden 预算判据。

### 逐夹具结果（摘要）

| fixture | expected tokens | baseline FP16 CUDA | candidate CPU | candidate CUDA |
| --- | --- | --- | --- | --- |
| `square_1to1_1obj` | 16 | exact，FP16 通过 | first_mismatch=7，match 13，FP16 close 通过 | first_mismatch=5，match 14，FP16 close 通过 |
| `seg_square_1obj` | 18 | exact，FP16 通过 | exact，strict/text 通过 | first_mismatch=8，match 17，FP16 close 通过 |
| `wide_2obj_640x320` | 16 | exact，FP16 通过 | first_mismatch=6，match 15，FP16 close 通过 | first_mismatch=6，match 14，FP16 close 通过 |
| `tall_1obj_320x640` | 16 | exact，FP16 通过 | first_mismatch=7，match 15，FP16 close 通过 | first_mismatch=7，match 14，FP16 close 通过 |
| `extreme_wide_1024x96` | 11 | exact，FP16 通过 | first_mismatch=6，match 9，**FP16 容差失败** | first_mismatch=6，match 9，**FP16 容差失败** |
| `ocr_chinese_512x256` | 12 | exact，FP16 通过 | first_mismatch=9，match 11，**FP16 容差失败** | first_mismatch=9，match 11，**FP16 容差失败** |
| `blank_empty_320x192` | 11 | exact，FP16 通过 | exact，strict/text 通过 | exact，strict/text 通过 |
| `multi_5obj_480x480` | 31 | first_mismatch=8，match 29，FP16 通过，strict/text 不精确 | first_mismatch=5，match 24，FP16 通过，strict/text 不精确 | first_mismatch=5，match 24，FP16 通过，strict/text 不精确 |
| `no_match_unicorn_384x384` | 7 | exact，FP16 通过 | exact，strict/text 通过 | exact，strict/text 通过 |
| `obj_capture_square` | teacher `<OBJ>` | hidden `max_abs=6.0925`、`cosine=0.999993`、`max_excess_ratio=0.2799`，**通过** | hidden `max_abs=35.8953`、`mean_abs=2.8222`、`cosine=0.998449`、`max_excess_ratio=1.7561`，**失败**（mean pass；max/cosine fail） | hidden `max_abs=76.8953`、`mean_abs=2.7670`、`cosine=0.998103`、`max_excess_ratio=3.6480`，**失败**（mean pass；max/cosine fail） |

- 失败细节：候选 CPU `extreme_wide_1024x96` 生成的坐标 token 与 golden 的 `first_mismatch_index=6`、`token_match_count=9`（同一夹具上 baseline 精确）；`ocr_chinese_512x256` 的 `first_mismatch_index=9`、`token_match_count=11`；两路径整体均存在超出 ±2 的坐标 token 偏差并触发 `fp16_tokens_close=false` 与 `fp16_tolerance_pass=false`。`multi_5obj_480x480` 生成序列在 CPU 与 CUDA 上彼此一致（first=5、match=24），但都与 FP32 golden 不同，说明即使 CPU/CUDA 相同也仍有量化精度损失。
- 候选 CPU↔CUDA 生成序列不一致的 4 个夹具为 `square_1to1_1obj`、`seg_square_1obj`、`wide_2obj_640x320`、`tall_1obj_320x640`；其中 `seg_square_1obj` 是 CPU strict 通过而 CUDA strict 失败的差异点。跨 provider hidden SHA 不同（CPU `fd591c6b…c6fb4`、CUDA `30c93ddf…19a0`），排除了偶然舍入一致的可能。
- 额外 live 验证（不属于冻结报告判据）：在临时 eval 目录上直接运行 `vision/vlm` 的 `TestRealModelGoldenGenerate`（strict CUDA EP，`RAVEN_VLM_VARIANT=int8-qdq`）结果为 9 个生成 case 中 6 PASS、3 FAIL（`extreme_wide_1024x96`、`ocr_chinese_512x256`、`obj_capture_square`），与 runner 独立运行的失败集合一致；`obj_capture_square` 的 hidden 采集和报告路径也在 CPU-only 单 case 下跑通。
- 单机 timing 观察（`timing_observation_only=true`，不构成性能声明）：

| provider | session init | 9 生成 + 1 hidden 总 wall | 备注 |
| --- | --- | --- | --- |
| baseline FP16 CUDA | 12.076 s | 15.506 s | 生成 decode 约 50.8–57.0 tok/s |
| candidate CPU | 11.914 s | 140.557 s | 生成 decode 约 4.11–4.84 tok/s |
| candidate CUDA | 8.240 s | 11.584 s | 生成 decode 约 52.9–63.7 tok/s；候选看似更快但不构成采纳依据 |

> timing 仅来自本机单次运行且候选使用临时 junction/hardlink 目录，不能推导量化吞吐收益或端到端加速；门禁失败所以未做正式性能基准。

## 3. draft 门禁 v1（16 项标准，6/16 通过）

- 门禁版本：`m45-wevisone-2b-qdq-int8-gate-v1-draft`（仅提案，未修改 `m4-fp16-thresholds-v2`、未改任何 manifest 或既有阈值/报告）。
- 阈值来源：直接复用既有 M4 FP16 阈值（`fp16MaxCoordDelta=2`、`fp16BoxTolerance=0.005`、hidden `atol=0.8`、`rtol=0.01`、`scale_rtol=0.005`、mean `atol=0.2`/`rtol=0.002`、`cosine>=0.9999`），未新造宽松阈值。
- 16 项标准：

| # | 标准 ID | 观察值 | 结果 |
| --- | --- | --- | --- |
| 1 | `source_manifest_identity_match` | manifest 19,618 B / `671924b9…75188`，无 `int8-qdq` | 通过 |
| 2 | `source_decoder_identity_match` | decoder 540,302 B / `bfae902a…61fa26`；data 3,443,949,568 B / `8f72a72a…935282` | 通过 |
| 3 | `candidate_artifact_identity_match` | 候选 manifest 17,763 B / `9b41fcbb…5908b0`；decoder 357,740 B / `c8cce723…ac3cd`；data 2,036,043,776 B / `ff90beb7…17745`；196 weights、排除 `MatMul_02959`、两份 record 哈希锁定 | 通过 |
| 4 | `candidate_cpu_provider_and_all_cases_executed` | `cpu_only`/`cpu`/strict=false/10 cases completed | 通过 |
| 5 | `candidate_cuda_strict_provider_and_all_cases_executed` | `require_gpu`/`cuda`/strict=true/vision+decoder cuda/embed cpu/10 cases completed | 通过 |
| 6 | `baseline_fp16_cuda_compatibility_control` | 9 生成全部 FP16 通过、hidden 预算通过 | 通过 |
| 7 | `candidate_cpu_generate_fp16_tolerance` | 失败：`["extreme_wide_1024x96","ocr_chinese_512x256"]` | **失败** |
| 8 | `candidate_cuda_generate_fp16_tolerance` | 失败：`["extreme_wide_1024x96","ocr_chinese_512x256"]` | **失败** |
| 9 | `candidate_cpu_object_hidden_fp16_budget` | `max_excess_ratio=1.7561`、`cosine=0.998449` | **失败** |
| 10 | `candidate_cuda_object_hidden_fp16_budget` | `max_excess_ratio=3.6480`、`cosine=0.998103` | **失败** |
| 11 | `candidate_cross_provider_generate_exact` | 不一致：`["square_1to1_1obj","seg_square_1obj","wide_2obj_640x320","tall_1obj_320x640"]` | **失败** |
| 12 | `candidate_cross_provider_object_hidden_exact` | CPU `fd591c6b…c6fb4` vs CUDA `30c93ddf…19a0` | **失败** |
| 13 | `candidate_cpu_strict_golden_generate_exact` | 失败 6 项：square、wide、tall、extreme_wide、ocr_chinese、multi_5obj | **失败** |
| 14 | `candidate_cuda_strict_golden_generate_exact` | 失败 7 项：square、seg、wide、tall、extreme_wide、ocr_chinese、multi_5obj | **失败** |
| 15 | `candidate_cpu_generate_text_exact_golden` | 失败 6 项（同 CPU strict） | **失败** |
| 16 | `candidate_cuda_generate_text_exact_golden` | 失败 7 项（同 CUDA strict） | **失败** |

- 门禁状态：`gate_version=m45-wevisone-2b-qdq-int8-gate-v1-draft`、`draft=true`、`signed=false`、`adopted=false`、`recommended=false`、`gate_all_passed=false`、`passed_count=6`、`total_count=16`、`adoption_status=not_adopted_gate_failed`。
- 阻断理由（报告 limitations 第 6 条）：门禁失败，未执行任何 manifest 版本 bump、`active_variant` 变更或 manifest-bound 报告重签；2B 已发布制品与 Phase 1–44 冻结报告保持原样。候选标记 `candidate_evaluation_only=true`、`candidate_published=false`；本 draft 门禁仅作为评审输入，不构成采纳。

## 4. 冻结证据与校验

| 报告/资产 | 大小 | SHA-256 |
| --- | --- | --- |
| `tools/vlm_m45/out/qdq-gate-report-int8.json` | 84,221 B | `60d6fea72362739d82d90bd3f990593ae2d007ff63eaddaa534786d2fd81ed80` |
| Phase 45 冻结 manifest（2B 已发布，未改） | 19,618 B | `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188` |
| 临时 eval manifest（不在仓库） | 17,763 B | `9b41fcbbc9c9ff4f7a1e0668624cac4b4bff80faab131c8d225d4f9c7d5908b0` |
| 临时 QDQ decoder.onnx（不在仓库） | 357,740 B | `c8cce72380770e9c4a9d46c15af62d69b076038d6f79eda01933076035cac3cd` |
| 临时 QDQ decoder.onnx.data（不在仓库） | 2,036,043,776 B | `ff90beb734624f56c9a588046ca33f6f352e4e05011cdb64c9af77491ef17745` |
| 临时 conversion_record.json（不在仓库） | 26,137 B | `6f99fe71b8ce7be141672521f8295e357f594d7539a3f6b9424b3c29f6883bde` |
| 临时 quantization_record.json（不在仓库） | 843 B | `f9337ead6adaaed73acce60b7d4867aea794d52cd4bb2e8257ac02a3f7cfd73b` |

- 报告 schema：`m45-wevisone-2b-qdq-report-v1`；`report_type=vlm_m45_wevisone_2b_static_qdq_weight_only_int8_decoder_parity_v1`；`generated_at=2027-01-01T02:01:12Z`。
- 独立纯 Go 校验器：`tools/vlm_m45/wevisone2bqdqcheck`（与 Phase 44 校验器解耦、无 CGO/Python/ORT 依赖）。严格 `DisallowUnknownFields()` 并拒绝尾部 JSON；校验报告 SHA/bytes、源/候选/量化身份、10 夹具元数据与期望 token SHA/文本哈希/坐标数/box 数/`<OBJ>` 位置、三 provider（baseline CUDA + candidate CPU/CUDA）执行与 case 内部一致性（生成 token SHA、首次偏差、match 数、FP16 close 重算、文本哈希一致性、FP16 容差与 strict 公式、hidden 阈值与 pass/within 布尔重算）、跨 provider 生成与 hidden SHA 不一致清单、16 项 gate criteria 及 observed 失败列表、失败负结果标志（拒绝把 `gate_all_passed`/`recommended`/`adopted` 洗成 true）、6 条 limitations 精确匹配；支持 `-expected-sha256` 与 `-manifest`/`-expected-manifest-sha256` 绑定未变的 2B manifest（验证 `active_variant=fp32`、含 fp32/fp16 变体、无 `int8-qdq` 变体/文件、fp16 decoder 身份、graph contract=3）。
- 测试：`go test ./tools/vlm_m45/... -count=1` 通过，含冻结报告 SHA 与 manifest binding、报告 mutation 全集（198 项：schema/method/生成时间/源与候选身份/量化参数与 record/10 夹具元数据/三路径 case 字段与 timing/object hidden 全部指标与阈值/gate 16 项与 observed 列表/负结果与 adoption/limitations 逐条）、未知字段与尾部 JSON 拒绝、manifest 未发布变体与篡改拒绝；`go vet ./tools/vlm_m45/...`、`golangci-lint run ./tools/vlm_m45/...`、`gofmt -l tools/vlm_m45` 均通过。
- CI：在 Phase 44 校验段后、ORT multi-DLL matrix 段前新增 Phase 45 校验步骤；报告缺失时 skip，存在时用冻结 SHA 校验，并在本地 2B manifest 存在时附带 manifest SHA 绑定。
- 既有冻结哈希复核未变：2B manifest `671924b9…75188`、4B manifest `5d71b019…d782`、Phase 1–44 全部冻结报告（含 Phase 44 `85f47fe8…df0fb` 139,860 B）、ONNX 图/权重、M6 golden、阈值、`vision/` 生产代码、`vendor/`、`tools/vlm_m1`、所有冻结源码清单；未改动 `models/`。

## 5. 仍待实现的任务（Phase 45 之后）

1. **量化数值稳定性修复与新配方**：2B/4B 的 weight-only QDQ 均未过 FP16 parity 门禁；后续需评估 per-group/per-channel 粒度的权重非线性量化、静态 activation 量化与校准（避免 N=1 无校准偏差）、LSQ/AdaRound/keep-up 或低秩修正，并定位 2B/4B CPU↔CUDA 分歧根因（QDQ 反量化/累加/FP16 舍入）。任何新图或新配方必须作为新阶段版本化制品，不得改写 Phase 40/44/45 报告与已有阈值。
2. **4B 量化门禁签署与 rollout**：Phase 44 draft v3 仍为 15/18，未签署；需 owner 正式签署、扩展长视野（数百至上千 token）、多图/多轮、任务质量/真实数据集评测后再做 manifest 版本化与全部 manifest-bound 报告重签，当前 `active_variant=fp16`。
3. **2B 源权重侧复评**：恢复 `models/vlm/wevisone-vl-2b-source/model.safetensors` 后完成 GPU 全量 M6 golden/阈值重跑与 manifest/graph-contract bump；本阶段绕开源权重的静态 QDQ 已证明不达标，不能替代完整复评。
4. **2B/4B 安全 KV 优化与版本化 rollout**：承接 Phase 39 §6.1，动态 KV 容量或有效长度 attention；4B 严格 CUDA-only 仍受 `If_01905` + 96 个 `Shape` 派生节点限制，需混合 CUDA mask decoder 方案与 `decoder_batch_size=16` 官方 batch 语义；涉及 `vision/vlm` 或默认 `PrefillChunkTokens=1024` 的变更必须版本化并重签报告、复测 8190-token 精确 prompt 与 chunk 512/1024 @ 7586 token。
5. **完整性能与稳定性门禁**：真实并发/多 engine 吞吐、batching、CUDA Graph capture、跨平台（`darwin-arm64`/`linux-x64`/CoreML/CUDA13）、视频/多图/多轮、更长尾延迟样本（n≥数百）与峰值显存；当前所有 timing 仅单机单次观察。
6. **任务能力与质量评测**：2B OCR、Counting/VQA、Referring、mask/segmentation，4B 仍仅 `image_qa`（无 mask、无 `<OBJ>`）；COCO 5000 图、官方 mask AP/AR、80 类、OCR/Referring/Counting-points/VQA/Matting 的 GT/资产与签署仍缺。
7. **正式任务 API 与 manifest 全能力签署**：下一代制品 bump 写入 2B `vlm.safety`、把 `count_box` 纳入 2B `capabilities.tasks`；4B 走同版本化签署流程。
8. **评测工程化与资产回归残留**：llama.cpp 基线、R12 文档、更多 YOLO 变体；`groundingdino`/`groundedsam2`/`efficientsam3` 资产回归；Depth-Anything-3 静态 518×518 限制；预处理 parity vs OpenCV（需 Python 3.10 + cv2）；真实模型测试所需环境变量。
9. **兄弟仓库 raven-go**：`MaskThreshold` 迁入 `ModelConfig` 已实现但未提交（`?? doc/`、`?? docs/`）。

## 6. 复现入口

- 量化候选（输出到仓库外临时目录；需 Python + onnx/numpy，手工 QDQ 变换，不写入 `models/`）：
  `python tools/vlm_m45/wevisone2bqdq/quantize_weight_qdq.py --model-dir models/vlm/wevisone-vl-2b-onnx --out-dir C:/tmp/m45_qdq`
- 构造临时 eval 目录（保留 `fp16/`、`fp32/` 发布布局，Windows junction/hardlink 复用支撑图，仅替换 `int8-qdq/decoder.onnx(.data)`）：
  `python tools/vlm_m45/wevisone2bqdq/build_eval_dir.py --model-dir models/vlm/wevisone-vl-2b-onnx --quant-dir C:/tmp/m45_qdq --out-dir C:/tmp/m45_eval2`
- 运行 10 夹具 parity runner（需将 CUDA 12.9 bin 加入 PATH 并传入 GPU ORT DLL）：
  `go run ./tools/vlm_m45/wevisone2bqdq -model-dir models/vlm/wevisone-vl-2b-onnx -eval-dir C:/tmp/m45_eval2 -quant-dir C:/tmp/m45_qdq -ort-lib <GPU ORT DLL> -report tools/vlm_m45/out/qdq-gate-report-int8.json -max-new 96`
- 校验：
  `go run ./tools/vlm_m45/wevisone2bqdqcheck -report tools/vlm_m45/out/qdq-gate-report-int8.json -expected-sha256 60d6fea72362739d82d90bd3f990593ae2d007ff63eaddaa534786d2fd81ed80 -manifest models/vlm/wevisone-vl-2b-onnx/manifest.json -expected-manifest-sha256 671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`
- 清理临时目录：`rm -rf C:/tmp/m45_qdq C:/tmp/m45_eval C:/tmp/m45_eval2 C:/tmp/m45_*.log C:/tmp/m45_report*.json`（执行前确认没有需要保留的本地临时产物；冻结报告已在仓库）。
