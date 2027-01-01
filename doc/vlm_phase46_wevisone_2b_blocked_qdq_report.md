# Phase 46 报告：WeVisOne-VL-2B 分组/blocked QDQ weight-only INT8 decoder 候选复评（draft 门禁 v1，负结果 6/16 未通过且未采纳）

- **日期**：2027-01-01
- **范围**：承接 Phase 45 后续“更细量化粒度”，对已发布 2B FP16 decoder 图做 **blocked/group-wise 对称 INT8 QDQ weight-only** 临时候选转换（`group_size=64`、`axis=0`、FP16 scale、FP16 激活、无 calibration），在既有 10 个 M1 golden fixture（9 个 greedy 生成 + 1 个 teacher-forced `<OBJ>` pre-final-RMSNorm hidden 采集）上比较已发布 FP16 CUDA baseline 与候选 CPU / strict CUDA EP 两条路径，并按既有 M4 `m4-fp16-thresholds-v2` 阈值运行 16 项 draft 门禁 v1。
- **结论（负结果，诚实记录）**：**blocked/group-wise QDQ `group_size=64` 候选未通过门禁，draft 门禁 v1 仅 6/16 通过**。3 条身份/产物校验、CPU/CUDA 两条 provider 执行校验、baseline FP16 CUDA 兼容性对照通过；候选 CPU 仅 8/9 生成夹具满足 FP16 容差（`ocr_chinese_512x256` 失败），CUDA 仅 7/9（`extreme_wide_1024x96`、`ocr_chinese_512x256` 失败），`obj_capture_square` hidden 均超 M4 FP16 预算（CPU `max_abs=124.105`/`cosine=0.997357`/`max_excess_ratio=5.8877`；CUDA `max_abs=55.1047`/`cosine=0.999207`/`max_excess_ratio=2.6143`，预算 `max_excess_ratio<=1.0`、`cosine>=0.9999`）；候选 CPU↔CUDA 生成序列仅 3/9 一致、hidden SHA 不同。`gate_all_passed=false`、`recommended=false`、`adopted=false`、`adoption_status=not_adopted_gate_failed`；2B 已发布 manifest `671924b9…75188`（`active_variant=fp32`）及全部冻结制品未改动，候选未发布。**结合仓库外原型旁证（见 §5），blocked/group-wise 更细权重量化路线判定为无收益并关闭**：下一步应转向 activation 量化/校准、LSQ/AdaRound/keep-up 或低秩修正，而非继续细分权重组。

## 1. 总体结果

| 项目 | baseline FP16 CUDA | candidate `int8-qdq` CPU | candidate `int8-qdq` CUDA |
| --- | --- | --- | --- |
| manifest SHA-256 | `671924b9…75188`（19,618 B，已发布） | `dea74693…4a9b0c`（17,763 B，临时 eval-only，未发布） | 同左 |
| 状态 / 用例数 | `completed` / 10 | `completed` / 10 | `completed` / 10 |
| provider / policy | `cuda` / `require_gpu`（strict EP） | `cpu` / `cpu_only` | `cuda` / `require_gpu`（strict EP） |
| vision / embed / decoder / mask | `cuda` / `cpu` / `cuda` / `cpu` | `cpu` / `cpu` / `cpu` / `cpu` | `cuda` / `cpu` / `cuda` / `cpu` |
| activation dtype / graph contract | `float16` / `3` | `float16` / `3` | `float16` / `3` |
| ORT 版本 | 1.32.0 | 1.32.0 | 1.32.0 |
| FP16 生成容差（9 生成夹具） | **9/9 通过**（control） | **8/9 通过**（失败：ocr_chinese） | **7/9 通过**（失败：extreme_wide、ocr_chinese） |
| strict golden 生成精确（9 生成夹具） | 8/9 精确（multi_5obj FP16 坐标漂移） | **2/9 精确**（blank、no_match） | **4/9 精确**（seg、tall、blank、no_match） |
| 生成文本逐字节等于 golden | 8/9 | **2/9**（同 CPU strict） | **4/9**（同 CUDA strict） |
| `obj_capture_square` hidden 预算 | **通过**（`max_abs=6.0925`、`cosine=0.999993`、`max_excess_ratio=0.2799`） | **失败**（`max_abs=124.105`、`cosine=0.997357`、`max_excess_ratio=5.8877`） | **失败**（`max_abs=55.1047`、`cosine=0.999207`、`max_excess_ratio=2.6143`） |
| CPU↔CUDA 生成 token 一致 | —（仅一条 CUDA baseline） | **3/9 一致**（不同：square、seg、wide、tall、extreme_wide、multi_5obj） | 同左 |
| CPU↔CUDA hidden SHA 一致 | — | **不一致**（CPU `3677999c…7b9` vs CUDA `ead22870…da12`） | 同左 |
| draft 门禁结果 | — | **6/16 通过**，`gate_all_passed=false`，`recommended=false`，`adopted=false` | 同左 |

> timing 为单机 Windows x64（RTX 4070 Ti / CUDA 12.9 / ORT 1.32.0）单次顺序运行观察（`timing_observation_only=true`），不是吞吐基准、尾延迟或显存声明。候选与 baseline 由 runner 同次通过真实 Go 运行时加载执行；临时 eval 目录保留 `fp16/`/`fp32/` 发布布局，用 Windows junction/hardlink 复用已发布支撑图，仅 `int8-qdq/decoder.onnx(.data)` 指向仓库外候选，未写入 `models/`。

## 2. 量化配方、产物与 10 夹具结果

### 量化配方与身份

- 源制品：已发布 `models/vlm/wevisone-vl-2b-onnx`（manifest `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`，19,618 B；`model_family=wevisone-vl`，`model_revision=tencent/WeVisOne-VL-2B@fcf8c8ca7fa481b514005ef591c8b72bed39618a`，`weights_sha256=5a843ab4…5f5f9e`，`graph_contract_version=3`，`active_variant=fp32`；manifest 不含任何 `int8-qdq` 变体/文件）。
- 源 decoder：`fp16/decoder.onnx` 540,302 B / SHA-256 `bfae902a1697816119d5b47e5d264bf8f9dc9be14399159687bfe08e7561fa26`；`fp16/decoder.onnx.data` 3,443,949,568 B / SHA-256 `8f72a72ade75fee898d4c99305aff1aebcfe886277ca72befc709ce2f1935282`。
- 转换：手写 ONNX 图变换（绕开 `quantize_static` deepcopy/tempdir 与 external data hardlink 冲突）——对 2D FP16 MatMul 常量权重按 **blocked/group-wise 对称 INT8** 量化：`group_size=64` 沿输入轴 `axis=0` 分组，每组每输出列一个 FP16 scale，插入 `DequantizeLinear(axis=0, block_size=64)` → FP16 权重，`x_zero_point` 省略（对称 0），激活保持 FP16，无 calibration（`calibration=none_weight_only`）；共转换 **196** 个 MatMul 权重，显式排除 `MatMul_02959`（`d_lm_head_w` `[2048,152680]`，logits head），`kept_fp16_count=0`。
- 候选 decoder：`decoder.onnx` 362,334 B / SHA-256 `f250d686dc78b3b3457cb4098c23cb81b308cd9accfbe96cdebc9298a3bbbd03`；`decoder.onnx.data` 2,078,937,088 B / SHA-256 `5366905db781dfce68def8e05065b80cf5d1db3ba02892655b5c997409dd97d7`。
- 记录文件：`conversion_record.json` 34,956 B / SHA-256 `3d2b4e4a991ca24c4ed04f3363d3d51aae11050302f89acaa569547d0c0f9e33`（schema `m46-wevisone-2b-qdq-conversion-record-v1`，mode `int8-qdq-weight-only`，bits 8，symmetric true，group_size 64，block_axis 0，keep_last_layers 0，keep_first_layers 0，converted_count 196，nodes_excluded `["MatMul_02959"]`）；`quantization_record.json` 985 B / SHA-256 `e97d3cd82887d67d7c806c82245b350446cd281249e32d69e85d23531f8fb981`。
- 候选 eval manifest：17,763 B / SHA-256 `dea74693e3e4a0b54fa246b8315c86a078766e35d1e13a043eef6c273c4a9b0c`（`published=false`，eval-only；只在本机 `C:/tmp/m46_eval` 存在）；候选执行产物标识为 `wevisone-vl@tencent/WeVisOne-VL-2B@fcf8c8ca…#manifest-sha256:dea74693…4a9b0c`。

### 10 个 M1 golden 夹具

- 冻结 golden：`tools/vlm_m1/fixtures/m1_golden.json` 336,271 B / SHA-256 `16dd06cf8b35a63db94f93872d6180fb27b95f97d9bca548b81640efdf6af99a`；`obj_capture_square` 的 `case_obj_capture_square.npz` 26,461,886 B / SHA-256 `5eaa61cdac82100b5f82d811669ac2fb64d4d960dedbc8ed7f03a3c4265e4b9c`；`vision_image_features` 参考 SHA-256 `20c81bf07c46ba45cb0cbc2a612d15ff7b78b535cc6b14d815de572aae0055a8`；`obj_pre_norm_hidden` 参考 SHA-256 `4fc360cce7984d90de32084a74a6eef83893364577883ff823e6c1e1a539ef89`。
- 9 个生成夹具（`max_new_tokens=96`，全部期望 finish 为 `stop`）：`square_1to1_1obj`（16 token）、`seg_square_1obj`（18）、`wide_2obj_640x320`（16）、`tall_1obj_320x640`（16）、`extreme_wide_1024x96`（11）、`ocr_chinese_512x256`（12）、`blank_empty_320x192`（11）、`multi_5obj_480x480`（31）、`no_match_unicorn_384x384`（7）；期望 token ID 序列 SHA-256、期望文本 SHA-256、box/坐标 token/`<OBJ>` 位置/语法均冻结在报告 `fixtures` 中。
- 第 10 个夹具 `obj_capture_square` 为 teacher-forced `<OBJ>` hidden 采集（`obj_token_index=184`、`obj_input_token_id=152678`、hidden 长度 2048），不参与生成 token parity 判据，而用于 M4 FP16 hidden 预算判据。

### 逐夹具结果（摘要）

| fixture | expected tokens | baseline FP16 CUDA | candidate CPU | candidate CUDA |
| --- | --- | --- | --- | --- |
| `square_1to1_1obj` | 16 | exact，FP16 通过 | first_mismatch=5，match 14，FP16 通过 | first_mismatch=5，match 14，FP16 通过 |
| `seg_square_1obj` | 18 | exact，FP16 通过 | first_mismatch=8，match 17，FP16 通过 | exact，strict/text 通过 |
| `wide_2obj_640x320` | 16 | exact，FP16 通过 | first_mismatch=7，match 14，FP16 通过 | first_mismatch=11，match 15，FP16 通过 |
| `tall_1obj_320x640` | 16 | exact，FP16 通过 | first_mismatch=5，match 14，FP16 通过 | exact，strict/text 通过 |
| `extreme_wide_1024x96` | 11 | exact，FP16 通过 | first_mismatch=5，match 10，FP16 通过 | first_mismatch=6，match 9，**FP16 容差失败** |
| `ocr_chinese_512x256` | 12 | exact，FP16 通过 | first_mismatch=9，match 11，**FP16 容差失败** | first_mismatch=9，match 11，**FP16 容差失败** |
| `blank_empty_320x192` | 11 | exact，FP16 通过 | exact，strict/text 通过 | exact，strict/text 通过 |
| `multi_5obj_480x480` | 31 | first_mismatch=8，match 29，FP16 通过，strict/text 不精确 | first_mismatch=8，match 27，FP16 通过，strict/text 不精确 | first_mismatch=8，match 26，FP16 通过，strict/text 不精确 |
| `no_match_unicorn_384x384` | 7 | exact，FP16 通过 | exact，strict/text 通过 | exact，strict/text 通过 |
| `obj_capture_square` | teacher `<OBJ>` | hidden `max_abs=6.0925`、`cosine=0.999993`、`max_excess_ratio=0.2799`，**通过** | hidden `max_abs=124.105`、`mean_abs=3.0301`、`cosine=0.997357`、`max_excess_ratio=5.8877`，**失败** | hidden `max_abs=55.1047`、`mean_abs=1.8415`、`cosine=0.999207`、`max_excess_ratio=2.6143`，**失败** |

- 失败细节：候选 CPU 仅 `ocr_chinese_512x256` 触发 `fp16_tokens_close=false` / `fp16_tolerance_pass=false`；候选 CUDA `extreme_wide_1024x96`（first_mismatch=6）与 `ocr_chinese_512x256`（first_mismatch=9）触发 FP16 容差失败。`extreme_wide_1024x96` 在 CPU 上看似 FP16 通过但 strict/text 仍失败，说明与 golden 仍有 token 偏差。
- 候选 CPU↔CUDA 生成序列不一致的 6 个夹具为 `square_1to1_1obj`、`seg_square_1obj`、`wide_2obj_640x320`、`tall_1obj_320x640`、`extreme_wide_1024x96`、`multi_5obj_480x480`；跨 provider hidden SHA 不同（CPU `3677999c93523a4112ef8ec455578525273c36511c120991500588a4a60907b9`、CUDA `ead2287079aea71f8a4e81739c3c211f6b4aad1bf477f8cfc2997a71e941da12`）。
- 单机 timing 观察（`timing_observation_only=true`，不构成性能声明）：

| provider | session init | 9 生成 + 1 hidden 总 wall | 备注 |
| --- | --- | --- | --- |
| baseline FP16 CUDA | 11.900 s | 15.388 s | 生成 decode 约 48.0–58.8 tok/s |
| candidate CPU | 11.799 s | 131.774 s | 生成 decode 约 4.76–5.47 tok/s |
| candidate CUDA | 7.957 s | 11.325 s | 生成 decode 约 57.7–67.9 tok/s；候选看似更快但不构成采纳依据 |

> timing 仅来自本机单次运行且候选使用临时 junction/hardlink 目录，不能推导量化吞吐收益或端到端加速；门禁失败所以未做正式性能基准。

## 3. draft 门禁 v1（16 项标准，6/16 通过）

- 门禁版本：`m46-wevisone-2b-blocked-qdq-gate-v1-draft`（仅提案，未修改 `m4-fp16-thresholds-v2`、未改任何 manifest 或既有阈值/报告）。
- 阈值来源：直接复用既有 M4 FP16 阈值（`fp16MaxCoordDelta=2`、`fp16BoxTolerance=0.005`、hidden `atol=0.8`、`rtol=0.01`、`scale_rtol=0.005`、mean `atol=0.2`/`rtol=0.002`、`cosine>=0.9999`），未新造宽松阈值。
- 16 项标准：

| # | 标准 ID | 观察值 | 结果 |
| --- | --- | --- | --- |
| 1 | `source_manifest_identity_match` | manifest 19,618 B / `671924b9…75188`，无 `int8-qdq` | 通过 |
| 2 | `source_decoder_identity_match` | decoder 540,302 B / `bfae902a…61fa26`；data 3,443,949,568 B / `8f72a72a…935282` | 通过 |
| 3 | `candidate_artifact_identity_match` | 候选 manifest 17,763 B / `dea74693…4a9b0c`；decoder 362,334 B / `f250d686…a3bbbd03`；data 2,078,937,088 B / `5366905d…dd97d7`；196 weights、排除 `MatMul_02959`、group_size 64/axis 0/keep 0 与两份 record 哈希锁定 | 通过 |
| 4 | `candidate_cpu_provider_and_all_cases_executed` | `cpu_only`/`cpu`/strict=false/10 cases completed | 通过 |
| 5 | `candidate_cuda_strict_provider_and_all_cases_executed` | `require_gpu`/`cuda`/strict=true/vision+decoder cuda/embed cpu/10 cases completed | 通过 |
| 6 | `baseline_fp16_cuda_compatibility_control` | 9 生成全部 FP16 通过、hidden 预算通过 | 通过 |
| 7 | `candidate_cpu_generate_fp16_tolerance` | 失败：`["ocr_chinese_512x256"]` | **失败** |
| 8 | `candidate_cuda_generate_fp16_tolerance` | 失败：`["extreme_wide_1024x96","ocr_chinese_512x256"]` | **失败** |
| 9 | `candidate_cpu_object_hidden_fp16_budget` | `max_excess_ratio=5.8877`、`cosine=0.997357` | **失败** |
| 10 | `candidate_cuda_object_hidden_fp16_budget` | `max_excess_ratio=2.6143`、`cosine=0.999207` | **失败** |
| 11 | `candidate_cross_provider_generate_exact` | 不一致：`["square_1to1_1obj","seg_square_1obj","wide_2obj_640x320","tall_1obj_320x640","extreme_wide_1024x96","multi_5obj_480x480"]` | **失败** |
| 12 | `candidate_cross_provider_object_hidden_exact` | CPU `3677999c…7b9` vs CUDA `ead22870…da12` | **失败** |
| 13 | `candidate_cpu_strict_golden_generate_exact` | 失败 7 项：square、seg、wide、tall、extreme_wide、ocr_chinese、multi_5obj | **失败** |
| 14 | `candidate_cuda_strict_golden_generate_exact` | 失败 5 项：square、wide、extreme_wide、ocr_chinese、multi_5obj | **失败** |
| 15 | `candidate_cpu_generate_text_exact_golden` | 失败 7 项（同 CPU strict） | **失败** |
| 16 | `candidate_cuda_generate_text_exact_golden` | 失败 5 项（同 CUDA strict） | **失败** |

- 门禁状态：`gate_version=m46-wevisone-2b-blocked-qdq-gate-v1-draft`、`draft=true`、`signed=false`、`adopted=false`、`recommended=false`、`gate_all_passed=false`、`passed_count=6`、`total_count=16`、`adoption_status=not_adopted_gate_failed`。
- 阻断理由（报告 limitations 第 6 条）：门禁失败，未执行任何 manifest 版本 bump、`active_variant` 变更或 manifest-bound 报告重签；2B 已发布制品与 Phase 1–45 冻结报告保持原样。候选标记 `candidate_evaluation_only=true`、`candidate_published=false`；本 draft 门禁仅作为评审输入，不构成采纳。

## 4. 冻结证据与校验

| 报告/资产 | 大小 | SHA-256 |
| --- | --- | --- |
| `tools/vlm_m46/out/qdq-gate-report-int8-blocked.json` | 84,313 B | `5a51e074b7ef045a33b8ce174db4f2d92edc0b2b88fe71ef117a2dbb4c83a25d` |
| Phase 46 冻结 manifest（2B 已发布，未改） | 19,618 B | `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188` |
| 临时 eval manifest（不在仓库） | 17,763 B | `dea74693e3e4a0b54fa246b8315c86a078766e35d1e13a043eef6c273c4a9b0c` |
| 临时 blocked QDQ decoder.onnx（不在仓库） | 362,334 B | `f250d686dc78b3b3457cb4098c23cb81b308cd9accfbe96cdebc9298a3bbbd03` |
| 临时 blocked QDQ decoder.onnx.data（不在仓库） | 2,078,937,088 B | `5366905db781dfce68def8e05065b80cf5d1db3ba02892655b5c997409dd97d7` |
| 临时 conversion_record.json（不在仓库） | 34,956 B | `3d2b4e4a991ca24c4ed04f3363d3d51aae11050302f89acaa569547d0c0f9e33` |
| 临时 quantization_record.json（不在仓库） | 985 B | `e97d3cd82887d67d7c806c82245b350446cd281249e32d69e85d23531f8fb981` |

- 报告 schema：`m46-wevisone-2b-qdq-report-v1`；`report_type=vlm_m46_wevisone_2b_blocked_qdq_weight_only_int8_decoder_parity_v1`；`generated_at=2027-01-01T02:22:25Z`。
- 独立纯 Go 校验器：`tools/vlm_m46/wevisone2bqdq2check`（与 Phase 45 校验器解耦、无 CGO/Python/ORT 依赖）。严格 `DisallowUnknownFields()` 并拒绝尾部 JSON；校验报告 SHA/bytes、源/候选/量化身份（含 blocked 算法串 group_size=64/axis=0/keep=0）、10 夹具元数据与期望 token SHA/文本哈希/坐标数/box 数/`<OBJ>` 位置、三 provider 执行与 case 内部一致性、跨 provider 生成与 hidden SHA 差异清单、16 项 gate criteria 及 observed 失败列表、负结果标志与 6 条 limitations 精确匹配；支持 `-expected-sha256` 与 `-manifest`/`-expected-manifest-sha256` 绑定未变的 2B manifest（验证 `active_variant=fp32`、含 fp32/fp16 变体、无 `int8-qdq` 变体/文件、fp16 decoder 身份、graph contract=3）。
- 测试：`go test ./tools/vlm_m46/... -count=1` 通过，含冻结报告 SHA 与 manifest binding、报告 mutation 全集（198 项）、未知字段与尾部 JSON 拒绝、manifest 未发布变体与篡改拒绝；`go vet ./tools/vlm_m46/...`、`golangci-lint run ./tools/vlm_m46/...`、`gofmt -l tools/vlm_m46` 均通过。
- CI：在 Phase 45 校验段后、ORT multi-DLL matrix 段前新增 Phase 46 校验步骤；报告缺失时 skip，存在时用冻结 SHA 校验，并在本地 2B manifest 存在时附带 manifest SHA 绑定。
- 既有冻结哈希复核未变：2B manifest `671924b9…75188`、4B manifest `5d71b019…d782`、Phase 1–45 全部冻结报告（含 Phase 45 `60d6fea7…1ed80` 84,221 B）、ONNX 图/权重、M6 golden、阈值、`vision/` 生产代码、`vendor/`、`tools/vlm_m1`、所有冻结源码清单；未改动 `models/`。

## 5. 旁证：仓库外 blocked 原型探索与负结论关闭（非冻结报告判据）

正式冻结报告只覆盖 `group_size=64` 全量 196 权重单配方。仓库外 `C:/tmp` 临时原型（未入库、已清理、不修改任何冻结值）另有以下旁证，用于关闭“更细 blocked 粒度”路线：

- **图改写/接线正确性**：用同一原型生成 `keep-last-layers=28`（全部层保 FP16、`converted=0`）变体，CUDA 上 `obj_capture_square` hidden `max_abs=6.09253`/`mean_abs=0.163178`/`cosine=0.999992556096`/`max_excess_ratio=0.2799`，逐位复现 baseline（`hidden_sha256=3a5ab03d…2d39f`），证明原型 scale 计算、blocked `DequantizeLinear` 构造与图改写无 bug，误差全部来自量化本身。
- **更细粒度与 keep-up 变体均不达标**：`group_size=4` + keep-last-16 在 CUDA EP 上直接报 `Unsupported quantization type`（无法运行）；`group_size=16` + keep-last-16 CUDA hidden `max_abs=56.1047`/`mean_abs=1.48318`/`cosine=0.999361`/`max_excess_ratio=2.6617`；`group_size=64` + keep-last-8 CUDA `max_abs=50.1047`/`max_excess_ratio=2.3771`；`group_size=64` 全量 196 CUDA `max_abs=55.1047`/`max_excess_ratio=2.6143`、CPU `max_abs=124.105`/`max_excess_ratio=5.8877`。所有变体均远未达 FP16 hidden 预算。
- **单层 MatMul 误差探针**：在 `randn` 激活下，per-output-channel(`axis=1`) 的单层输出 maxerr（`q_proj 0.04698`、`k_proj 0.04073`、`gate 0.04812`、`down 0.06943`）在所有测试形状下均**低于** `blocked(axis=0, gs=64)`（对应 `0.05608`/`0.05106`/`0.05086`/`0.08074`）；虽然 blocked 权重重建 rmsrel 更小，但被 FP16 scale 精度与反量化舍入吃掉，与端到端结论一致。
- **结论**：blocked/group-wise weight-only QDQ 路线关闭；后续量化研究应转向 activation 量化与校准（避免 N=1 无校准偏差）、LSQ/AdaRound/keep-up 或低秩修正，并定位 CPU↔CUDA 分歧根因；任何新图/新配方必须新阶段版本化，不得改写本报告与 Phase 40/44/45 冻结证据/阈值。

## 6. 仍待实现的任务（Phase 46 之后）

1. **量化数值稳定性修复与新配方**：2B/4B 的 weight-only QDQ 均未过 FP16 parity 门禁；更细 blocked 粒度已被本阶段证明无收益且 gs=4 CUDA 不支持；后续需评估 static activation 量化与校准、LSQ/AdaRound/keep-up 或低秩修正，并定位 2B/4B CPU↔CUDA 分歧根因（反量化/累加/FP16 舍入/QDQ 节点位置）。任何新图或新配方必须作为新阶段版本化制品，不得改写 Phase 40/44/45/46 报告与已有阈值。
2. **4B 量化门禁签署与 rollout**：Phase 44 draft v3 仍为 15/18，未签署；需 owner 正式签署、扩展长视野（数百至上千 token）、多图/多轮、任务质量/真实数据集评测后再做 manifest 版本化与全部 manifest-bound 报告重签，当前 `active_variant=fp16`。
3. **2B/4B 源权重侧完整复评**：2B 仍被 `models/vlm/wevisone-vl-2b-source/model.safetensors` 缺失阻塞；4B 重导出仍被 `models/vlm/qwen3-vl-4b-source` 缺失阻塞（故长上下文图级修复只能走运行时侧或等价物）；恢复后完成 GPU 全量 M6 golden/阈值重跑与 manifest/graph-contract bump。
4. **2B/4B 安全 KV 优化与版本化 rollout**：承接 Phase 39 §6.1，动态 KV 容量或有效长度 attention mask / `present` 只写有效区（消除 72 个全容量 `ScatterND`）、`past_seq_len` 语义收紧、`PrefillChunkTokens` 默认 1024 取舍；涉及 `vision/vlm` 或默认 chunk 的变更必须版本化并重签报告、复测 8190-token 精确 prompt 与 chunk 512/1024 @ 7586 token（注意峰值显存 97.17% 悬崖）；4B 严格 CUDA-only 仍受 `If_01905` + 96 个 `Shape` 派生节点限制，需混合 CUDA mask decoder 方案与 `decoder_batch_size=16` 官方 batch 语义。
5. **完整性能与稳定性门禁**：真实并发/多 engine 吞吐（当前 `opMu` 串行）、batching、CUDA Graph capture、跨平台（`darwin-arm64`/`linux-x64`/CoreML/CUDA13）、视频/多图/多轮、更长尾延迟样本（n≥数百）与峰值显存；当前所有 timing 仅单机单次观察。
6. **任务能力与质量评测**：2B OCR、Counting/VQA、Referring、mask/segmentation，4B 仍仅 `image_qa`（无 mask、无 `<OBJ>`）；COCO 5000 图、官方 mask AP/AR、80 类、OCR/Referring/Counting-points/VQA/Matting 的 GT/资产与签署仍缺。
7. **正式任务 API 与 manifest 全能力签署**：下一代制品 bump 写入 2B `vlm.safety`、把 `count_box` 纳入 2B `capabilities.tasks`；4B 走同版本化签署流程。
8. **评测工程化与资产回归残留**：llama.cpp 基线、R12 文档、更多 YOLO 变体；`groundingdino`/`groundedsam2`/`efficientsam3` 资产回归；Depth-Anything-3 静态 518×518 限制与真实 ONNX 回归；预处理 parity vs OpenCV（需 Python 3.10 + cv2）；真实模型测试所需环境变量。
9. **兄弟仓库 raven-go**：`MaskThreshold` 迁入 `ModelConfig` 已实现但未提交（`?? doc/`、`?? docs/`）。

## 7. 复现入口

- 量化 blocked 候选（输出到仓库外临时目录；需 Python + onnx/numpy，手工 QDQ 变换，不写入 `models/`）：
  `python tools/vlm_m46/wevisone2bqdq2/quantize_weight_qdq.py --model-dir models/vlm/wevisone-vl-2b-onnx --out-dir C:/tmp/m46_qdq --group-size 64 --keep-last-layers 0 --keep-first-layers 0`
- 构造临时 eval 目录（保留 `fp16/`、`fp32/` 发布布局，Windows junction/hardlink 复用支撑图，仅替换 `int8-qdq/decoder.onnx(.data)`）：
  `python tools/vlm_m46/wevisone2bqdq2/build_eval_dir.py --model-dir models/vlm/wevisone-vl-2b-onnx --quant-dir C:/tmp/m46_qdq --out-dir C:/tmp/m46_eval`
- 运行 10 夹具 parity runner（需将 CUDA 12.9 bin 加入 PATH 并传入 GPU ORT DLL）：
  `go run ./tools/vlm_m46/wevisone2bqdq2 -model-dir models/vlm/wevisone-vl-2b-onnx -eval-dir C:/tmp/m46_eval -quant-dir C:/tmp/m46_qdq -ort-lib <GPU ORT DLL> -report tools/vlm_m46/out/qdq-gate-report-int8-blocked.json -max-new 96`
- 校验：
  `go run ./tools/vlm_m46/wevisone2bqdq2check -report tools/vlm_m46/out/qdq-gate-report-int8-blocked.json -expected-sha256 5a51e074b7ef045a33b8ce174db4f2d92edc0b2b88fe71ef117a2dbb4c83a25d -manifest models/vlm/wevisone-vl-2b-onnx/manifest.json -expected-manifest-sha256 671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`
- 清理临时目录：`rm -rf C:/tmp/m46_qdq C:/tmp/m46_eval C:/tmp/m46_*.log C:/tmp/m46_*.py`（执行前确认没有需要保留的本地临时产物；冻结报告已在仓库）。
