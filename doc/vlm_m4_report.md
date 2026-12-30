# M4 实施报告（FP16 / INT8 / INT4、精度与性能）

- 日期：2026-12-23
- 基线提交：`git_head = 1aecd455a73625dccdafd29349e153011c651c19`（工作树为 dirty：在本轮 M4 之前已有与 VLM 无关的未提交改动；本报告只记录 M4 相关文件与证据）
- 机器工具链：`go1.26.2 windows/amd64`，`CGO_ENABLED=0`，24 逻辑 CPU / 约 31.8 GB RAM；GPU：NVIDIA GeForce RTX 4070 Ti，12282 MiB，驱动 621.47；ONNX Runtime 1.32.0（`RAVEN_ORT_LIB_PATH` 指向 CUDA 13 GPU 包）
- Python 环境：`../_vlm_m0/venv_m0/Scripts/python.exe`（Python 3.11；Python ORT wheel 仅有 `AzureExecutionProvider, CPUExecutionProvider`，CUDA 评估/取证全部走 Go 运行时）
- 设计依据：`doc/vlm_inference_design.md` §4.5.2（L1–L5）、§4.6（量化策略）、§6.3（性能与稳定性）、§6.4（测试分层）、§7 M4
- 产物：`models/vlm/wevisone-vl-2b-onnx/`（separate-embedding 三图；FP32 正确性基线 + FP16 生产候选）
- manifest SHA-256：`41f1c64a1cb17ea644b097ad09a72ca67c647c00816046a5b827a4c589fb5f35`（`declared_files = 25`；`vlm.quantization.active_variant = "fp32"`；`vlm.capabilities.verified_precisions = ["fp32","fp16"]`；`vlm.validation.variant_threshold_versions.fp16 = "m4-fp16-thresholds-v1"`；`08_verify_artifact.py` 复核 `pass=true`）

## 1. 结论

**M4 通过验收门槛。** 按设计 §7 M4 的四项退出要求：

1. **FP16 主线导出/验证达标（生产候选）**：FP16 三图（`fp16/vision.onnx`、`fp16/embed_tokens.onnx`、`fp16/decoder.onnx`）使用与 FP32 相同的 GraphBuilder/WeightStore，仅切换 dtype 与守恒规则；L1–L5 六份 FP16 校验报告全部 `pass=true`（L1–L2 49.28 s，L3–L4 162.43 s，L5 E2E 165.51 s）；Go CUDA strict-EP 真实模型 golden 12 子测试 PASS（9 个生成 case、2 个取消 case、`obj_capture_square` hidden 对拍；坐标 token 偏移 ≤ ±2、结构/文本 token 精确、box 数一致且 `boxesWithin(...,0.005)`；`obj_pre_norm_hidden` max_abs 6.09253 / cosine 0.999992556096 / max_excess_ratio 0.2799，低于 FP16 L3 预算）。
2. **INT8 与 INT4 均有明确采纳/拒绝结论与数据**：**两者均拒绝（不采纳）**，不写入主 manifest 变体，不改变 `active_variant=fp32` 与 `verified_precisions=["fp32","fp16"]`。INT4（decoder-only MatMulNBits 4-bit）能在 strict CUDA 下运行（重跑 9.692 tok/s；首次独立运行 17.482 tok/s；存在运行间波动），但精度门禁失败：9 个生成 golden 中 7 个失败，hidden `max_abs=747.105` / `cosine=0.883854` / `max_excess_ratio=35.4439`，远超预算。INT8（ORT `quantize_dynamic` QOperator）在 CUDA EP 上含不支持的 `DynamicQuantizeLinear`，被 strict EP fail-closed 拒绝；CPU-only 线条实测仅 2.503 tok/s，且 9 个 golden 中 7 个失败（hidden `max_abs=897.105` / `cosine=0.901507` / `max_excess_ratio=42.5602`）。两者均不满足任务指标与精度预算，量化路线留待 Phase 2 以 CUDA 兼容的 QDQ/静态量化重新评估。
3. **性能与稳定性数据可复现**：FP16 全量基准（`m4_performance_fp16.json`）包含 load cold/hot、TTFT 5 分辨率组、decode 分位、峰值 RAM/VRAM、CPU/GPU 利用率、100-cycle 稳定性；完成 MemPattern A/B（默认 `DisableMemPattern=true` 保持：16.354 vs 15.140 tok/s，峰值 GPU 6006 vs 6240 MiB）；完成 R12 ORT profiling / EP 分配统计（含两次复测与波动说明）；完成分辨率包络 limits 曲线（12 GB 显存下 FP16 Phase 1 最大安全方形实测 1216×1216，1280×1280 起 OOM）；完成 KV 512→8192 曲线（5120 可运行、6144 BFCArena OOM、8192 被 `max_text_len` 拒绝）。结论：**结论性数据已足以决定 Phase 2 KV/IoBinding 单独立项（需要更大上下文或更高分辨率时必须做）**。
4. **FP16 精度阈值与 massive-activation 证据已单列并写入本报告**（§3）：`FP16_THRESHOLD_VERSION="m4-fp16-thresholds-v1"`、`tolerance_model="magnitude_scale_aware_fp16_v1"`、`threshold_adr="doc/vlm_m4_report.md"`，由 `thresholds_for(precision)` 唯一入口驱动；FP32 门禁未放宽。

**完整性核查要点**：`08_verify_artifact.py` 已按 precision 循环检查 FP32/FP16 全部 declared files、阈值文档与 L1–L5 报告；FP32 既有 M3 golden/策略门禁不放宽；本轮改动与仓库既有 dirty 改动分离，未回滚既有改动；未修改 `vendor/`、第三方 `include/` C 头、生成文件或捆绑字体；纯 Go 代码零 CGO、无包级可变全局状态；真实模型测试仍按 `RAVEN_VLM_*` gated skip。量化评估临时目录（`../_vlm_m1/tmp/int{4,8}_{eval,model_dir}`、`eval_cache.npz`）已在留存 `quantization_record.json` 与证据日志后删除以释放磁盘，脚本可复现。

**本轮未实现（M5/M6 及 Phase 2）**：VLM Capability Benchmark 六类数据集、Detection Benchmark val602/bench200 执行、`qwen3vl` 4B 适配与 `vision/qwen3vl`、`vision/wevisone` 上层完成度、Phase 2 KV capacity/logical_len 分离 + IoBinding、`mask_decoder.onnx` + `premerge_features_0..3`、CUDA 兼容量化（QDQ/静态）复评、4B 量化组合验收。详见 §7。

## 2. 交付物

### 2.1 新增/修改源码与工具

| 路径 | M4 变更说明 |
|---|---|
| `tools/vlm_m1/_onnx_graph.py` / `_onnx_builders.py` / `02_export_onnx.py` | 导出工具支持 `--precision {fp32,fp16}`；FP16 图守恒规则：LayerNorm/RMSNorm/Softmax/M-RoPE 角度与 `inv_freq` 在 FP32 计算后 cast；attention mask 负无穷用 `-65504`；pos-embed hw 权重、rotary cos/sin 按需 cast；ScatterND dtype 修复；`ARTIFACT_ROOT/<precision>/` 输出；`export_record_fp16.json` 记录 `precision`/`activation_dtype` |
| `tools/vlm_m1/_common.py` / `_validate_util.py` / `04_validate_vision.py` / `05_validate_text.py` / `06_validate_e2e.py` | 校验按 `precision` 参数化；`thresholds_for(precision)` 唯一阈值入口；FP16 阈值单列（`m4-fp16-thresholds-v1`，`magnitude_scale_aware_fp16_v1`，ADR 指向本报告）；`attach_per_token_errors` 仅对 `ref.dtype` 判定（`got` 允许 float16）；`exact=(PRECISION=="fp32")`（FP16 embed 为近似而非 bit-exact） |
| `tools/vlm_m1/07_write_manifest.py` | manifest 写入 FP16 变体/图清单/校验报告/`variant_threshold_versions`；FP16 `verified_execution_providers=["cpu","cuda"]`；保持 `active_variant=fp32`；`declared_files=25` |
| `tools/vlm_m1/08_verify_artifact.py` | 双精度循环检查 declared files、报告字段、阈值版本/ADR、L1–L5 结构；缺失 FP16 阈值文档时阻塞（本报告落地后解除） |
| `tools/vlm_m4/00_build_debug_graphs.py` | FP16 调试图构建（硬链接共享权重 blob，不复制大文件；仅用于 L1 中间层对拍；不随 artifact 发布） |
| `tools/vlm_m4/01_quantize_variants.py` | INT4（MatMulNBits/RTN）与 INT8（`quantize_dynamic` QOperator）探针/生成；排除 `MatMul_02948`（lm_head）；支持 `--precision` 源（FP32/FP16） |
| `tools/vlm_m4/02_eval_quantized.py` | Python 侧量化对拍/评估脚本（deepstack dense 化、缓存 npz）；当前 venv CPU 路线仅作可选辅助（见 §5.5） |
| `tools/vlm_m4/03_build_eval_model_dir.py` | 由量化目录构建可被 Go 加载的临时评估模型目录（硬链接复用 vision/embed 支承图，注入 manifest 量化变体条目，`verified_precisions` 相应标记，不改主 artifact） |
| `tools/vlm_m4/04_patch_int8_fp16.py` | 修复从 FP16 图做 `quantize_dynamic` 后产生的非法 ONNX（DQL 输入 cast、MatMulInteger 后继 cast、scale Mul cast、输出 cast；幂等，metadata guard `vlm_m4_int8_fp16_patch`） |
| `models/vlm/wevisone-vl-2b-onnx/fp16/*` | FP16 三图 + 外部数据；`export_record_fp16.json`；FP16 L1–L5 三份 validation report；主 manifest 更新 |
| `vision/vlm/config.go` | `Config.Variant`；私有测试 hook `recordEPGraph`；变体选择/EP 前置校验配置 |
| `vision/vlm/manifest.go` | 解析/校验 `quantization.active_variant`、`variants`（precision/activation_dtype/verified/verified_execution_providers）、graph variants、validation threshold versions；`resolveVariantSelection` / `checkVariantExecutionProvider` |
| `vision/vlm/vlm.go` | `ExecutionInfo` 新增 `Variant`、`ActivationDType`（输出回填，兼容既有字段） |
| `vision/vlm/engine.go` | `activationElementType()` / `newFloatTensor()` 按激活 dtype 创建/读取张量；`runSession` 统一 session 运行与 profiling 私有 hook（`profilePrefix`）；FP16 全链路（vision→embed→decoder） |
| `vision/vlm/sessions.go` | 会话 IO dtype 契约 `validateSessionContract`（input/output element type 必须匹配 `activation_dtype`）；FP16/CUDA/CPU 会话创建；`session.record_ep_graph_assignment_info` 开关（仅私有 `recordEPGraph`） |
| `ort/api.go` / `ort/onnxruntime.go` / `ort/session.go` | ORT 1.32 `RunOptions` 绑定（`CreateRunOptions #39`/`ReleaseRunOptions #97`/`RunOptionsEnableProfiling #415`，ApiVersion25+ 守卫）；`EnableProfiling #14`、`SessionEndProfiling #110`；`Engine.NewRunOptions` / `RunOptions.EnableProfiling` / `RunOptions.Destroy` / `Session.RunWithOptions` / `runWithRunOptions`；session profiling 输出路径 |
| `ort/tensor_typed.go` | 显式 FP16/FP32/INT64 typed tensor 辅助（`NewFloat16TensorFromFloat32`、`GetTensorDataFloat32` 等）；dtype 可查询 |
| `vision/vlm/engine_real_test.go` | FP16 真实模型 golden 容差与 CLI/env 支持（`RAVEN_VLM_VARIANT`/`RAVEN_VLM_ALLOW_UNVERIFIED`/`RAVEN_VLM_MEM_PATTERN`）；`fp16TokensClose`、`boxesWithin`；FP32 门禁不变 |
| `vision/vlm/performance_real_test.go` | benchmark 输出回填 `Variant`/`ActivationDType`（含 `m3LoadInstrumented` 路径）；limits 每尺寸可重建 engine（默认开启）并修复 reload 计时；M4 sections 接入 |
| `vision/vlm/benchmark_m4_test.go` | R12 profiling 运行与解析、EP 分配聚合（`providers` 数组兼容旧 `subgraphs` 形态）、limits 段、`m4SyntheticImage`、KV 曲线辅助；`m4RunLimitsSection` 返回新 engine 并记录真实 reload elapsed 与 `phase.SessionMS` |
| `vision/vlm/manifest_test.go` | 变体选择/strict EP/未 verified 拒绝/`AllowUnverified`/dtype 契约纯 Go 单测 |
| `vision/vlm/benchmark_m4_test.go` + 既有分层测试 | 新增 M4 profiling/limits 测试路径；原有纯 Go/gated 分层保持 |

### 2.2 关键文件哈希（SHA-256）

```text
models/vlm/wevisone-vl-2b-onnx/manifest.json                41f1c64a1cb17ea644b097ad09a72ca67c647c00816046a5b827a4c589fb5f35
models/vlm/wevisone-vl-2b-onnx/fp16/vision.onnx             d1f00275ff660355848b06b5cb278dd130963d5bc9895aad6b1d20f033903baa
models/vlm/wevisone-vl-2b-onnx/fp16/embed_tokens.onnx       e92290a63bbbadeb9e6ea5607c3bbf76aa65cb3e940500d5a73e3501959d5bef
models/vlm/wevisone-vl-2b-onnx/fp16/decoder.onnx            f7f4c3c9b1ac9af8ce7dcc7862476e119ef7523901ca05e4f192c88f44818528
models/vlm/wevisone-vl-2b-onnx/export_record_fp16.json      a6f3e6471cfd6a20b0dfa42140aca23016d57e7f299cca92136c76501d64ac1a
ort/api.go                                                   1b98888b0989f2950c97a4a4ce0b41c099e48a63ba55b227251e37be630f86ad
ort/onnxruntime.go                                           8151c3c77790d128d27e7838fc79739df6e968e976998596dd5b3a2718b2aa78
ort/session.go                                               ef2ea602f3ca89d85d9b1aacdb62ec058c37f5c237f3ff0d1358e2c9385598a1
ort/tensor_typed.go                                          ce89be12f65ad2cec974408d9a86d512789bd47e20e404fa5db7ec9487c691c6
vision/vlm/config.go                                         48e44a1d3831471bd61c08c7124591a57ff6a855ec6369e590994bc5269c2df3
vision/vlm/manifest.go                                       4b17db48707be9da25c2227615812d0faf75cdaee0941f055630886ea39bfe59
vision/vlm/vlm.go                                            455df69ba24a46e3c17e108997a4685a917ba34dec507c33dca9b416be5502e7
vision/vlm/engine.go                                         80eda082e3895581a3363093a8ee8ef051a3ce8d59b0ad852ceeffe38a9345fc
vision/vlm/sessions.go                                       2fd3c7117c1326ba25c9d9cc4fd47358e3acb1d455fe15366952e7496574311d
vision/vlm/engine_real_test.go                               47c37adec807f5cf1a0539b4d679969d5cbf8be47b6ba3e75d9a5b51807c5418
vision/vlm/performance_real_test.go                          8a55ecaad26f9cd5e8175750adddaa96ad808df3e54d38a3dccf436da0b807c6
vision/vlm/benchmark_m4_test.go                              7284ca898a3b8229f461fac7db7b0d3b18d68e496ffbc8ef1f876ca14e99213a
vision/vlm/manifest_test.go                                  96e6a76bdc7b68457597de5128f5f1fe69447f3f0ee705c0e272dee77260d654
tools/vlm_m1/_onnx_graph.py                                  37ad1fb2dac7a6abc1764f087a62880de20fce2214db5cc076dea2e25dccb166
tools/vlm_m1/_onnx_builders.py                               2a7148a15d2eb0632a8b8bfbb39e84eca380f9e1def6488c2ff4b7f89ad90e24
tools/vlm_m1/02_export_onnx.py                               0fb259c756f28af6be5faa0493b0750009efba678d603c376cccc27adeec630f
tools/vlm_m1/_common.py                                      d0573a6761128510d7587a0a0f37d2a55ab29c7fe1b7cba5c259b48b1d3bc414
tools/vlm_m1/_validate_util.py                               c85ca63f921eef0bd413cc77746c1eb32dc304428c37a523806d9d0844af73b9
tools/vlm_m1/04_validate_vision.py                          e3705149829394dfbec7d189c29442ad5b6eec05b62a237f3bc9ba2121993f14
tools/vlm_m1/05_validate_text.py                            df1152b99a47d21a1b3e23db6746314baf491a039c5c711db276b2931a94fe97
tools/vlm_m1/06_validate_e2e.py                             8b310a4808180207642143e6f9d384f6f45aa07903e74ace7222b4243811de4a
tools/vlm_m1/07_write_manifest.py                           141b9ef6857d52f02531a12ad56a1815200146715d5671f9cf5dab9cd4a97773
tools/vlm_m1/08_verify_artifact.py                          1912b07aa14f704e2a3e489dcb0e7dee2f44729e728afc7b18717a1c57adeea0
tools/vlm_m4/00_build_debug_graphs.py                       5620b4bf9d36ab0b9aba1967c30b06b03981966f61818eee42f53c9da139beff
tools/vlm_m4/01_quantize_variants.py                        292ec2485c477f3754508bb45126a97416b1cb1efc38c34acc82ce8f49e51f51
tools/vlm_m4/02_eval_quantized.py                           ea91916a9edce112d6af1cf6eb925fb51fe7b086a348f9c55a03f91bf76a3488
tools/vlm_m4/03_build_eval_model_dir.py                     a65b173150e01f3690f4e2b2731ceb9a6b3001ff544f6e4eb45f5661e0fb651f
tools/vlm_m4/04_patch_int8_fp16.py                          487e8851220ac4bb988f574bcfcdf6e1782cbd3852c9a264eb731faed96c0bde
```

FP16 产物大小：`vision.onnx` 926,875 B + `.data` 813,170,688 B；`embed_tokens.onnx` 757 B + `.data` 625,377,280 B；`decoder.onnx` 538,435 B + `.data` 3,443,949,568 B。FP32 对应为 `vision` 1,653,663 B + 1,626,341,376 B；`embed` 758 B + 1,250,754,560 B；`decoder` 767,354 B + 6,887,899,136 B。

### 2.3 验证证据（仓库外 `_vlm_m0/output/`）

```text
m4_export_fp16.log                 3231d0ae8c1ed9ca9d5edc102997f1b1e5ca2f4b2a8e413ddac7cbe0131ec515
m4_validate_vision_fp16.log        58b838c98e7f9c6511a2cd8935b8376374f331a7013b5f28c714147cf4a6c90f
m4_validate_text_fp16.log          471e7dad11bed59be2534b545fa90ba407129adc87eb257be13ecfa0f172e39a
m4_validate_e2e_fp16.log           7f0efef9471238caf8bc3570926c87e1faf9362626ea261fc6cd5ab1d6fd1d35
m4_fp16_go_gpu_golden.log          a35fece90302be938b814c68813c7725ea7e1492e8214e2f23411e2bbb42a7e8
m4_fp16_go_gpu_golden_contaminated_timeout.log 7c08db21da0cb5c4e213325c9a8aeda02d78e65693c8b63e920cd17016acfba1
m4_performance_fp16.json           b14e1a8057c337793edc4883031b0feb3e4e885e2cb1646d3bf43a45b3ef0f5a
m4_performance_fp16.log            7bdd4acbb2fd837eb206e46c474a97c5f00fab27a7b98775150803a51eb9f773
m4_performance_fp16_mempattern.json 078ea4ff2a2441733f0d3ff335508bfa1cdb92894794455f5c93857362515c66
m4_performance_fp16_mempattern.log e54e31d1346a8ab26830bf5c6aa6fc95d9759e685da1d330734dd4110743023d
m4_profiling_fp16.json             8065bf8ae423e86c4450a123806f42796d409601513f99b6de1aea66689f0b75
m4_profiling_fp16.log              19e3b84c2be89e724678399e85f0cccbadc28d41ca49e40f4afd9905c88a4b42
m4_profiling_limits_fp16.json      7039438534816db3a5085f6ad0ae955bef15db2b52a90418553b47af8d1cb4a6
m4_limits_fp16.json                fb10722e5f41f3f903bb25717732699c291322b3e8dca2d1fb6de22b9f705c13
m4_kv_context_fp16.json            2f538c15390030656e9f60b328cd7dc765e2a7f14da5847e77eb37d6c6dfcf3b
m4_quant_int4_record.json          4468005c1132d252b838315d4a69b596351a0a638b7141ef2f3ff84745ce4157
m4_quant_int8_record.json          346c21545e885df65a4a3085b019204b40a9cadc665e0777d0fb0570d19f9e3d
m4_eval_int4_gpu.json              356bf2db7b94ae11a0d8694af3ba46923141ccbc5c77a70c96be76ed5d91e94f
m4_eval_int4_gpu.log               68e31a83b8f290edf22e23767cba02f9e8e5ebdc9fade62012650733816626a8
m4_eval_int4_decode_clean_session_excerpt.log acd154129c354232bf3e8346941dbd58fe433b046a3edad225c5ef40f29cee80
m4_eval_int4_decode_gpu.json        c2b696a9f12a556fecbfaaae9ec7bc3b16f58e6a9b9ae457a386199ba9181258
m4_eval_int4_golden.log            b1141e360700f24dbd9904382d0afcf34f2557b4227c77e3dc82d111b6532625
m4_eval_int8_gpu.log               b582058b5986ba29e597a147eada55a10d14aa517dab92e9199bdbd1a04db04a
m4_eval_int8_cpu_decode.json       5146b94c85d3dad776d100842774ace3e85a5723e1ecb05703eff52a875e5dfb
m4_eval_int8_cpu_golden.log        57ffbd801f4ed2cc8547d1e52751a9514e415a36b50607d94eed4c4e0a9a3747
m4_limits_fp16.log                 ffbecde5537ba5ea8b6a652af0b787295b47800be58bb18960714e6ee1607ead
m4_kv_context_fp16.log             472c8be6a0cb0813e6cbbf850d4f92075bf35396bbebc056fbeb8a1a525e5bef
m4_go_test_six.log                 c741dcb118226a37a475df9e51dae55d9b6b665fdbfb2bd35df797ddc0fab69d
m4_go_test_gated_skip.log          04fafdee1d52fc105ef006a89edc3d157e46cf69864222989232d2281bf643ca
m4_verify_artifact_final.log       50a4add0bc8cdfbd0792fb65041f2736aad4eed3069a2b4b032ed6c00c6e971e
m4_write_manifest_final.log        5f6fc0e75607027361f7d64b79f98ba82de1e883df8ace2f943d0621fffec06a
```

产物校验 JSON（artifact 内，均列入 `vlm.files`）：`validation-report-fp16-L1-L2-vision.json`（包含 `vision_debug_4x4` 与 `vision_debug_14x22` 两个中间层 case）、`validation-report-fp16-L3-L4-text.json`、`validation-report-fp16-L5-e2e.json`；FP32 三份保持 M1/M3 结果不变。

## 3. FP16 主线：图数值规则与阈值标定（ADR）

### 3.1 FP16 图导出与数值守恒规则

FP16 三图不是另写一套图，而是沿用 FP32 的 `GraphBuilder`/`WeightStore`，通过 `--precision fp16` 参数切换权重/激活 dtype，并对敏感数值路径做显式守恒：

- **保持 FP32 计算再 cast 的位置**：LayerNorm/RMSNorm、Softmax、M-RoPE 的角度与 `inv_freq`；这些位置在 FP32 中完成归约/指数/三角函数后再 cast 到 FP16，避免 FP16 溢出/精度损失。
- **mask**：attention mask 的负无穷使用 FP16 可表示的 `-65504`（非 `-inf`），避免 FP16 溢出成 NaN/Inf。
- **位置与旋转缓存**：pos-embed 的 hw 权重、rotary `cos/sin` 按需 cast 到 FP16。
- **稳定常量**：`const_f32_stable` 集合保持 FP32（不随 precision 降精度）。
- **权重/激活 dtype**：`vision`/`embed_tokens`/`decoder` 的输入/输出 activation dtype 均为 `float16`（logits 也由 FP16 图输出；Go 侧 `ExecutionInfo.ActivationDType="float16"`，运行时按 session IO dtype 强制契约）。
- **embed 语义**：FP16 `embed_tokens` 为“近似”而非 bit-exact（FP32 校验中 `exact=(PRECISION=="fp32")`）。
- **调试图**：`tools/vlm_m4/00_build_debug_graphs.py` 仅用于 FP16 L1 中间层对拍（硬链接 blob 节省磁盘）；调试图不随 artifact 发布，`debug_graphs` 仅 FP32 生成。
- **导出记录**：`export_record_fp16.json` 包含 `precision="fp16"`、`activation_dtype="float16"`；源 revision/hash 与 tokenizer/processor 哈希沿用 FP32 记录。

### 3.2 FP16 阈值版本与 ADR 元数据

`tools/vlm_m1/_common.py` 中 FP16 阈值单列，唯一入口 `thresholds_for(precision)`：

```text
FP16_THRESHOLD_VERSION = "m4-fp16-thresholds-v1"
tolerance_model        = "magnitude_scale_aware_fp16_v1"
threshold_adr          = "doc/vlm_m4_report.md"   # 即本报告 §3.3–§3.4
```

`manifest.json` 顶层 `vlm.validation.threshold_version` 仍为 FP32 的 `m1-fp32-thresholds-v3`，同时 `vlm.validation.variant_threshold_versions = {"fp32":"m1-fp32-thresholds-v3","fp16":"m4-fp16-thresholds-v1"}`。

### 3.3 massive-activation 证据与阈值标定

FP16 的核心困难是 WeVisOne-VL-2B 的 **massive activations**：vision 中间层存在幅值数千的离群通道，若用固定绝对误差，会错误地要求 FP16 表示 0.1% 级别的高幅值分量；而相对误差又会在近零通道上过严。因此 FP16 采用 `magnitude_scale_aware_fp16_v1`：以每个张量的参考绝对幅值（`ref_absmax` / 每 token 尺度的 `scale`）为基准，将 `max_abs` 预算表示为 `atol + rtol * |ref_i|` 与 `scale_rtol * ref_absmax` 的组合，并记录 `max_excess_ratio = max_i(|got-ref| / (atol+rtol*|ref_i|+scale_rtol*ref_absmax))`（≤1 即通过）。这样既承认 FP16 在高幅值通道上的相对 ULP（~1e-3 相对误差），又保留近零副本的绝对/均值/cosine 门禁。

**L1 调试图证据**（`validation-report-fp16-L1-L2-vision.json`，case `vision_debug_4x4` 与 `vision_debug_14x22`，FP32 参考 vs FP16 图）：

| case | 层/tensor | shape | ref_absmax | max_abs | mean_abs | cosine | max_excess_ratio | 结论 |
|---|---|---|---:|---:|---:|---:|---:|---|
| vision_debug_4x4 | block_23（最深层，massive activation） | (16,1024) | 2243.66 | 2.630737 | 0.006902 | 0.999999191 | 0.0248 | PASS |
| vision_debug_14x22 | block_23（真实图像 308 tokens） | (308,1024) | 2586.37 | 155.033936 | 0.103169 | 0.999860389 | 0.9406 | PASS（最差标定层） |
| vision_debug_4x4 | block_17 | (16,1024) | 70.712 | 0.024994 | 0.000504 | 0.999999848 | 0.0011 | PASS |
| vision_debug_4x4 | block_22 | (16,1024) | 52.616 | 0.018449 | 0.001781 | 0.999999267 | 0.0011 | PASS |
| vision_debug_4x4 | block_00 | (16,1024) | 11.323 | 0.003494 | 0.000182 | 0.999999965 | 0.0002 | PASS |
| vision_debug_4x4 | block_05 | (16,1024) | 13.456 | 0.004172 | 0.000134 | 0.999999928 | 0.0002 | PASS |
| vision_debug_4x4 | block_11 | (16,1024) | 10.036 | 0.002621 | 0.000132 | 0.999999897 | 0.0002 | PASS |
| vision_debug_4x4 | L2 image_features | (4,2048) | 17.125 | 0.015654 | 0.000568 | 0.9999994798 | 0.0205 | PASS |
| vision_debug_14x22 | L2 image_features | (77,2048) | 9.996 | 0.197715 | 0.003298 | 0.9998219 | 0.396 | PASS（与 blank_empty_320x192 同最差） |

标定结论：L1 的 FP16 预算取 `max_abs=16.0`、`rtol=0.1`、`scale_rtol=0.01`、`mean_abs=0.15`、`mean_rtol=0.005`、`cosine=0.999`；校验使用量级/尺度感知的上界 `|gap| <= max_abs + rtol*|ref| + scale_rtol*ref_absmax`，并记录 `max_excess_ratio = max(|gap| / bound)`（≤1 通过）。该预算对应最差 massive-activation 层 block_23（14x22 真实大网格，ref_absmax=2586.37）的 155.03 最大绝对误差（ratio 0.9406，接近预算上限但仍有裕量），同时强制 cosine ≥0.999、mean 误差在 0.15 + 0.005 尺度预算内；高幅值离群通道的 6% 级偏差来自 FP16 权重/激活在 24 层残差路径上的相对 ULP 放大，而未离群层（block_00..22）max_abs 均在 0.002–2.0 量级、cosine >0.9998。`vision_delivery` 的正式 L2 `image_features`+`deepstack_features_0..2` 也全部通过（最差 `blank_empty_320x192`：max_abs=0.197715、mean_abs=0.003298、cosine=0.9998219、max_excess_ratio=0.396；其余 deepstack 最差 max_excess_ratio=0.244）。

### 3.4 FP16 (L1–L5) 阈值表与测试结果

阈值全部由 `thresholds_for("fp16")` 返回，字段与 FP32 的 `magnitude_scale_aware_v3` 同构但数值单列（与 `_common.py` 中 `FP16_THRESHOLDS` 逐字段一致）：

```json
{
  "threshold_version": "m4-fp16-thresholds-v1",
  "tolerance_model": "magnitude_scale_aware_fp16_v1",
  "threshold_adr": "doc/vlm_m4_report.md",
  "threshold_adrs": ["doc/adr/0001-vlm-m1-fp32-outlier-tolerance.md", "doc/adr/0002-vlm-m1-tensor-scale-tolerance.md"],
  "L1": {"max_abs": 16.0, "rtol": 0.1, "scale_rtol": 0.01, "mean_abs": 0.15, "mean_rtol": 0.005, "cosine": 0.999},
  "L2": {"max_abs": 0.25, "rtol": 0.01, "scale_rtol": 0.02, "mean_abs": 0.01, "mean_rtol": 0.001, "cosine": 0.9995},
  "L3": {
    "embed_tokens_max_abs": 0.02, "embed_tokens_rtol": 0.005, "embed_tokens_scale_rtol": 0.005, "embed_tokens_mean_abs": 0.005, "embed_tokens_mean_rtol": 0.001, "embed_tokens_cosine": 0.9999,
    "inputs_embeds_max_abs": 0.02, "inputs_embeds_rtol": 0.005, "inputs_embeds_scale_rtol": 0.005, "inputs_embeds_mean_abs": 0.005, "inputs_embeds_mean_rtol": 0.001, "inputs_embeds_cosine": 0.9999,
    "hidden_max_abs": 0.8, "hidden_rtol": 0.01, "hidden_scale_rtol": 0.005, "hidden_mean_abs": 0.2, "hidden_mean_rtol": 0.002, "hidden_cosine": 0.9999
  },
  "L4": {"max_abs": 0.1, "rtol": 0.005, "scale_rtol": 0.002, "mean_abs": 0.02, "mean_rtol": 0.002, "cosine": 0.9999, "top1_min": 1.0, "top5_min": 0.99, "top10_min": 0.99, "top20_min": 0.99, "near_tie_margin": 1e-3},
  "L5": {"parse_success_min": 1.0, "stop_correct_min": 1.0, "coord_token_match_min": 0.995, "obj_count_match_min": 0.99, "obj_position_match_min": 0.99, "greedy_exact_min": 0.95, "token_match_min": 0.995, "task_iou_drop_max": 0.01, "empty_pred_rate_drop_max": 0.01}
}
```

实测结果摘要：

- **L1/L2（vision）**：`vision_debug_4x4` 的 L1 最差层为 block_23（见 §3.3），L2 最差 `blank_empty_320x192` 的 `image_features`（shape (77,2048)）max_abs=0.197715、mean_abs=0.003298、cosine=0.9998219、max_excess_ratio=0.396（≤1）；4x4 的 L2 `image_features`（shape (4,2048)）max_abs=0.015654、mean_abs=0.000568、cosine=0.9999994798、ref_absmax=17.125、max_excess_ratio=0.0205；deepstack_features_0/1/2 单独统计并通过（worst max_excess_ratio=0.244）。`04_validate_vision.py` 总耗时 49.28 s，`DONE L1=True L2=True`。
- **L3/L4（text）**：`embed_tokens` max_abs=0.002975、mean_abs≈3.8e-5、cosine=0.9999999786；`inputs_embeds`/decoder hidden 通过；prefill 末位置 `hidden_last_pre_norm` max_abs=0.4545、mean_abs=0.06348、cosine=0.99999967、ref_absmax=345.67、max_excess_ratio=0.157；logits max_abs 0.0126（square）～0.04926（obj_capture），mean_abs≈0.002–0.007，cosine≥0.99999988；top-1/5/10/20 匹配率 1.0；接近 tie 样本无（`near_tie_margin=1e-3` 下未出现需要单列批准的分歧）。`05_validate_text.py` 总耗时 162.43 s。
- **L5（端到端）**：9 个 golden 生成 case + 2 个取消 case + `obj_capture_square` 全部通过：greedy token 序列匹配率 1.0（138/138 tokens 精确匹配）、解析/停止协议 1.0、坐标 token 匹配率 1.0（64/64）、`<OBJ>` 数量/位置 1.0、任务 IoU 下降 0.0、空图误报率 0.0、空预测率下降 0.0；`06_validate_e2e.py` 总耗时 165.51 s。FP32 L5 门禁保持不变，未用 FP16 阈值削弱 FP32 判定。

### 3.5 Go 侧 FP16 变体选择与运行时 dtype 契约

- **选择优先级**：`Config.Variant` 显式指定 → manifest `vlm.quantization.active_variant` → 默认 `fp32`；解析到的变体必须在 `vlm.quantization.variants` 中存在，未 `verified` 的变体默认拒绝，仅显式 `AllowUnverified=true` 可用于评估（生产默认关闭）；`activation_dtype` 只允许 `float32`/`float16`。
- **EP 校验**：`checkVariantExecutionProvider` 要求变体 `verified_execution_providers` 包含当前实际 EP；`require_gpu` 仍严格 fail-closed（无 CUDA 不回退；strict EP 校验与 M3 相同：vision/embed `disable_cpu_ep_fallback=1`，decoder 通过 `EPGraphAssignmentInfo()` + `certifyDecoderCUDA` 白名单）。
- **dtype 契约**：`validateSessionContract` 检查三个 session 的所有输入/输出 `GetInputElementType`/`GetOutputElementType` 与变体 `activation_dtype` 一致（FP16 图必须所有 IO 为 float16），否则启动失败；`newFloatTensor` 按 `activationElementType()` 构造 FP16/FP32 张量，避免类型错配导致 ORT 隐式 cast 或报错。
- **部署默认**：为保持 M3/FP32 向后兼容，M4 不改变 manifest `active_variant`（仍为 `fp32`），GPU 生产选择通过 `Config.Variant="fp16"` / `RAVEN_VLM_VARIANT=fp16` 显式启用；FP16 manifest 条目为 `verified=true`、`verified_execution_providers=["cpu","cuda"]`。

## 4. 验证记录

### 4.1 六份校验报告与产物复核

```text
04_validate_vision.py fp16: DONE L1=True L2=True total=49.28s
05_validate_text.py   fp16: DONE L3=True L4=True total=162.43s
06_validate_e2e.py    fp16: DONE L5=True  total=165.51s
08_verify_artifact.py: FP32 + FP16 全部 declared files / 报告结构 / 阈值版本 / ADR / 精度契约检查
```

最终 `07_write_manifest.py` 写入 `declared_files=25`、manifest SHA-256 `41f1c64a1cb17ea644b097ad09a72ca67c647c00816046a5b827a4c589fb5f35`；`08_verify_artifact.py` 在 `doc/vlm_m4_report.md` 落地后复核 `pass=true`（输出见收尾日志 `m4_verify_artifact*.log`）。

### 4.2 Go 真实模型 FP16 golden（CUDA strict EP）

命令：`RAVEN_VLM_MODEL_DIR=<models/.../wevisone-vl-2b-onnx> RAVEN_VLM_VARIANT=fp16 RAVEN_VLM_POLICY=require_gpu RAVEN_ORT_LIB_PATH=<.../onnxruntime.dll> go test -count=1 ./vision/vlm -run TestRealModelGoldenGenerate -v`（`CGO_ENABLED=0`）。

通过运行记录（clean 运行 2026-12-23 15:40，12 子测试全 PASS，24.57 s；同一 FP16 变体的 `ExecutionInfo` 由 `m4_profiling_fp16.json`/日志确认为 `Variant:fp16 ActivationDType:float16`、`Policy:require_gpu Provider:cuda StrictEP:true VisionProvider:cuda EmbedProvider:cpu DecoderProvider:cuda`，golden 测试据此走 FP16 容差分支）。**日志归档说明**：当时完整 raw log 之后被 16:24 的一次并发 GPU 污染慢跑覆盖（那次停在 `tall_1obj_320x640` 未完成，保留为 `m4_fp16_go_gpu_golden_contaminated_timeout.log`）；当前 `m4_fp16_go_gpu_golden.log` 是从会话记录中逐字提取的 clean 通过运行 stdout 摘要（含全部 12 子测试 `--- PASS` 与逐 case 统计），非重跑伪造；收尾校验不改动 golden 门禁逻辑。

- 9 个生成 case（square/seg/wide/tall/extreme/ocr/blank/multi/no_match）全部 PASS；2 个取消 case（prefill 前取消、生成中取消）PASS；`obj_capture_square` PASS。
- FP16 容差规则：hidden 使用 FP16 L3 预算；坐标 token 与 FP32 golden 的偏移 ≤ 2 个 token；结构/文本 token 精确匹配；box 数量一致且 `boxesWithin(...,0.005)`；**未放宽 FP32 门禁**。
- `obj_capture_square` 的 `obj_pre_norm_hidden`：shape (2048,)，ref_absmax 1397.91，max_abs 6.09253，mean_abs 0.163178，cosine 0.999992556096，max_excess_ratio 0.2799（≤1；对应阈值 `hidden_max_abs=0.8`、`rtol=0.01`、`scale_rtol=0.005` 的量级感知预算）。
- 该用例捕获 `TokenIndex=184` 的 pre-final-RMSNorm hidden，证明 FP16 下 `<OBJ>` 捕获时机与 M3 语义一致。

### 4.3 变体选择/门禁纯 Go 测试

`vision/vlm/manifest_test.go` 覆盖：显式 `Variant` 优先于 `active_variant`、未知/未 verified 变体拒绝、`AllowUnverified` 允许评估、`activation_dtype` 仅接受 `float32`/`float16`、`checkVariantExecutionProvider` 在 EP 不匹配时拒绝、manifest 变体 schema/相对路径/完整性校验；不需要模型与 CGO，随全量纯 Go 测试执行。

### 4.4 真实性/完整性检查

- 真实模型 gated 测试在未设置 `RAVEN_VLM_MODEL_DIR`/`RAVEN_ORT_LIB_PATH` 时保持 `t.Skip`；纯 Go 单测不使用 CGO/Python。
- `go test ./vision/vlm/... ./vision/wevisone ./ort` 无环境变量时 6 个包均通过，3 个 `TestRealModel*` 均 SKIP（`m4_go_test_six.log`、`m4_go_test_gated_skip.log`）；M4 新增/修改 Go 文件 `gofmt` 无差异（`gofmt -l .` 仅报告既有 dirty 的 `vision/onnx.go`，不属 M4 改动）、`go vet ./...`、`go build ./...` 通过、零 `import "C"`/`#cgo`。
- `manifest.json` 的 25 个 declared file 全部存在且 SHA-256 匹配；FP16 三图的外部 `.data` 大小与记录一致；`vlm.capabilities` 未虚报 INT8/INT4（`verified_precisions` 只有 `fp32`,`fp16`），`mask_decoder=false`、`object_hidden_pre_norm=true` 保持准确。

### 4.5 INT8 / INT4 量化评估与决策

量化仅在调用方临时目录生成评估产物，不修改 FP32/FP16 主 artifact，不改变 `active_variant`；量化记录保留在 `../_vlm_m0/output/m4_quant_int{4,8}_record.json`（对应临时目录已清理）。

#### 4.5.1 INT4（decoder-only MatMulNBits / RTN）

- 配置：`MatMulNBits` 权重-only，`bits=4`、`block_size=128`、`symmetric=true`、`accuracy_level=null`；源 `fp16/decoder.onnx`；排除 `MatMul_02948`（lm_head）；vision/embed 复用 FP16 图；量化耗时 17.88 s；`quantization_record.json` 记录 `mode="int4-decoder"`、`support_reused_from="fp16"`。临时模型 manifest SHA-256 `2f6b891fb285ac5308c5d480e2c057d265d0f4d77f7882fdc555697c87fd0ff2`。
- Go CUDA strict-EP 运行：manifest 变体 `int4`、`activation_dtype=float16`、`verified=true`（评估注入口径）；`ExecutionInfo`：`Variant:int4 ActivationDType:float16`、`StrictEP:true`、`VisionProvider:cuda EmbedProvider:cpu DecoderProvider:cuda`，**strict CUDA 可通过**。clean 运行 decode 17.482 tok/s（p50 56.28 ms / p95 64.92 / max 88.26 ms，63 step；**归档说明**：该 clean run 的 ExecutionInfo 尚未回填 Variant/ActivationDType，归档 JSON 后来被回填后的污染慢跑覆盖为 9.692 tok/s；clean stdout 摘要从会话记录逐字存档为 `m4_eval_int4_decode_clean_session_excerpt.log`，见 §2.3）。内存收益明确（clean 运行归档 `m4_eval_int4_gpu.json` 峰值 GPU 3,855 MiB，约 3.76 GiB，start 3,298 MiB，低于 FP16 的 6,006 MiB；量化后 decoder 权重体积显著小于 FP16 `.data` 3.44 GB）。
- **性能波动的诚实说明**：为回填修正后的 `ExecutionInfo` 字段，复跑一次 decode（`m4_eval_int4_decode_gpu.json`），当时系统有另一无关 GPU 任务（`wevis_cap.bench`，占用约 7.3 GiB 显存/60% GPU）并发运行，测得 9.692 tok/s（p50 91.68 / p95 144.65 / max 148.41 ms）；该复跑的峰值 GPU 读数也被并发占用污染（10032 MiB），不能与 clean 运行比较。两次结果说明 INT4 延迟对 GPU 并发/负载敏感，且即使按 clean 结果相对 FP16（16.354 tok/s）也无稳定的显著收益；结论不依赖性能，而由精度门禁决定。
- **精度门禁失败**：`TestRealModelGoldenGenerate`（int4 临时目录，`m4_eval_int4_golden.log`）FAIL：10.41 s，9 个生成 case 中 7 个失败（square/seg/wide/tall/extreme/ocr/multi 失败；blank/no_match 通过），`seg_square_1obj` 生成 token 数 16 vs golden 18；`obj_capture_square` hidden：max_abs=747.105、mean_abs=24.6211、cosine=0.883854、max_excess_ratio=35.4439，远超 FP16 L3 预算（atol 0.8/rtol 0.01/scale_rtol 0.005）；坐标/框亦大量不一致。
- **决策**：**拒绝**。精度/任务指标不可接受；内存收益（约省 2.3 GB VRAM）不足以弥补质量崩塌。Phase 2 若需 INT4，应重新考虑更敏感的混合配置/校准/更高位或仅特定投影层，并重新通过 L1–L5 与任务指标。

#### 4.5.2 INT8（decoder-only ORT `quantize_dynamic` QOperator）

- 配置：ORT `quantize_dynamic` QOperator，`weight_type=QUInt8`、`per_channel=true`、激活为 dynamic uint8（`DynamicQuantizeLinear + MatMulInteger`）；源 `fp16/decoder.onnx`；排除 `MatMul_02948`；量化耗时 115.76 s；量化后 decoder `decoder.onnx` 2,676,547 B + `.data` 2,034,896,896 B；`quantization_record.json`：`mode="int8-dynamic"`、`support_reused_from="fp16"`、`fp16_dynamic_quant_cast_patch {dynamic_quantize_linear_nodes:112, dql_input_casts_added:112, matmul_integer_nodes:196, matmul_integer_casts_fixed:196, fp16_output_casts_added:196, scale_mul_input_casts_added:196, total_nodes_added:504}`（幂等补丁，metadata `vlm_m4_int8_fp16_patch`）。
- **CUDA strict-EP 门禁失败（预期且正确 fail-closed）**：动态量化图的 `DynamicQuantizeLinear` 在 CUDA EP 不支持，被分派到 CPU；`certifyDecoderCUDA` 在加载期报错：`certified CUDA decoder validation failed: CPU-assigned node "cast_out_0009_QuantizeLinear" has disallowed op_type "DynamicQuantizeLinear"`。这证明严格 EP 不会静默降级（与设计 §4.6/EP fail-closed 一致）。
- **CPU-only 线条评估**：临时模型 manifest SHA-256 `38dec397504bec1d92a5af23d811e09b44e479159b41787c81641f3e16362b0a`；load total 8716.8 ms（sessions 8257.5 ms）；decode 25,170.73 ms / **2.503 tok/s** / 63 step / prefill 21,687.06 ms / p50 369.03 ms / p95 566.34 ms / max 969.35 ms；peak working set 4466.56 MB、private 4483.91 MB、CPU 利用率 avg 96.8%。速度远慢于 FP16 GPU（16.354 tok/s，约 6.5 倍差距）且明显慢于可用 CPU 预算。
- **精度门禁失败**：`m4_eval_int8_cpu_golden.log`（CPU-only，295.71 s）FAIL：9 个生成 case 中 7 个失败；`seg_square_1obj` 生成 12 tokens vs golden 18；`obj_capture_square` hidden max_abs=897.105、mean_abs=22.3818、cosine=0.901507、max_excess_ratio=42.5602，远超预算；坐标/框不一致。
- **决策**：**拒绝**。在目标 CUDA EP 上不可执行（strict EP fail-closed），CPU 路线速度与精度均不达标。若未来采用 INT8，需使用 CUDA 兼容的静态/QDQ 量化并做敏感层保留与校准，不能沿用当前动态 QOperator 方案。

#### 4.5.3 量化工具链问题与修复记录

- ORT `quantize_dynamic` 直接作用于 FP16 图会生成非法 ONNX（类型冲突：`INVALID_GRAPH(10): Type 'tensor(float16)' ... DynamicQuantizeLinear` / `FAIL(1): ... Mul`）；新增 `04_patch_int8_fp16.py` 修复（DQL 输入 cast、MatMulInteger 后继 cast、scale Mul cast、输出 cast，共 504 节点），并使 `MatMulNBitsQuantizer` 使用 `process()` 而非不存在的 `quantize()` 方法。
- ONNX 安全加载校验对“quantized decoder blob 与主模型 `.onnx.data` 存在硬链接”会报 `multiple hard links, indicating a potential hardlink attack`；评估目录加载前必须删除/替换持有硬链接的目录或改用复制；本轮评估目录最终已删除。
- `onnx.save_model` 对已存在 `.onnx.data` 追加而非截断，写回前必须 `unlink()` 旧 blob；量化评估脚本已处理。
- Python 侧 `02_eval_quantized.py`（可选 CPU 对拍）在当前 venv（仅有 `AzureExecutionProvider, CPUExecutionProvider`）尝试 FP16 CPU session 时因系统可用物理内存不足（当次约 6.3 GB）报 `Exception during initialization: bad allocation`；本轮 Go 侧 CUDA/CPU 的量化实测证据已完整，Python CPU 对拍仅作辅助未作为门禁依据。

## 5. 性能、资源与稳定性（§6.3）

所有 FP16 性能数据均在 `CGO_ENABLED=0`、`NumThreads=1`、`DisableMemPattern=true`、`EmbedOnGPU=false`、`RAVEN_VLM_VARIANT=fp16`、`RAVEN_VLM_POLICY=require_gpu` 下采集；GPU 为 RTX 4070 Ti 12 GB，基线系统 GPU 占用 `baseline_gpu_used_mib=1240`（`m4_performance_fp16.json`）。**说明**：`m4_performance_fp16.json` 的 `environment.execution_info` 中 `Variant`/`ActivationDType` 为空，是本次全量基准运行早于 `performance_real_test.go` 回填修复；其后已修复并在 profiling 复测/golden 中确认输出 `Variant:fp16 ActivationDType:float16`（`m4_profiling_fp16.json`、当前代码均回填；未为补字段重跑整轮性能，性能数值本身不受影响）。

### 5.1 Model Load Time（冷/热，`NewEngine` 分段）

| 阶段 | cold（首次，ms） | hot（同进程二次，ms） |
|---|---:|---:|
| total | 16,722.025 | 15,982.808 |
| manifest_validate（25 文件 SHA-256） | 11,193.594 | 11,072.534 |
| ort_borrow（共享 Engine） | 214.651 | 0 |
| session_create（三 session） | 4,918.864 | 4,574.092 |
| tokenizer_load | 394.917 | 335.229 |

- 与 M3 FP32 基线（cold 9,616.7 ms / hot 9,465.2 ms）相比，FP16 load 更慢，主要因为当次运行 manifest 全文件 SHA-256 耗时约 11.1 s（磁盘缓存/大文件读取状态相关）且三 session 创建约 4.6–4.9 s；`session_create` 包含 CUDA EP 初始化、权重加载与图优化。load 不包含在 TTFT/decode 指标中，但应在部署启动预算中显式计入（当前 25 个 declared file 的全量哈希校验是主要成本，可通过持久化校验缓存优化，需安全评估后另立项）。
- 冷/热 load 差异仅来自 tokenizer/磁盘缓存/session 优化器缓存等；`ort_borrow_ms=0` 表明共享 `*ort.Engine` 未被重复创建/销毁。

### 5.2 TTFT 与 Prefill Throughput（FP16，warm median）

| case | 分辨率 | prompt tokens | image tokens | prompt_prep ms | prefill_execution ms | first_token_sampling ms | TTFT ms |
|---|---|---:|---:|---:|---:|---:|---:|
| square_1to1_1obj | 384×384 | 179 | 144 | 3.25 | 89.49 | 0.52 | **93.57** |
| wide_2obj_640x320 | 640×320 | 235 | 200 | 3.28 | 110.63 | 0.52 | **114.59** |
| tall_1obj_320x640 | 320×640 | 235 | 200 | 3.71 | 106.48 | 0.57 | **111.07** |
| extreme_wide_1024x96 | 1024×96 | 131 | 96 | 1.67 | 77.89 | 0.56 | **81.07** |
| multi_5obj_480x480 | 480×480 | 260 | 225 | 4.28 | 118.36 | 0.56 | **124.25** |

- warm TTFT 范围 81.07–124.25 ms（FP32 M3 为 80.7–145.5 ms，FP16 在高图像 token 数上更快）；`prefill_execution` 占 TTFT 的 95% 以上，prompt_prep 与采样 <5 ms。
- square 首次冷启动 TTFT 343.45 ms（warm 后 93.57 ms），含 CUDA kernel 首次加载/编译；179 prompt tokens / 93.57 ms 对应约 1,913 tokens/s 有效 prefill 吞吐（含视觉编码）。
- eager/profiling 关闭；该数值是 warm median，非首跑。

### 5.3 Decode Tokens/s、Step 分位与峰值资源（FP16）

正方形 1 目标，`max_new_tokens=64`（prompt 179/image 144，生成 64 tokens = 63 decode steps）：

| 指标 | 数值 |
|---|---:|
| prefill_ms | 90.4991 |
| decode_ms | 3,852.3516 |
| decode_tokens/s | **16.354** |
| step min / p50 / p90 / p95 / max (ms) | 55.016 / **60.427** / 66.915 / 69.605 / 79.932 |
| inference peak working set MB | 1,099.35 |
| inference peak private MB | 6,019.82 |
| inference peak GPU used MiB | 6,006（较基线 1,240 MiB 增加 4,766 MiB，约 4.66 GiB） |
| peak handles | 541 |
| process CPU avg / peak % | 73.33 / 719.53 |
| system CPU avg / peak % | 14.87 / 100 |
| GPU util avg / peak % | 28.80 / 96 |
| GPU memory util avg / peak % | 14.13 / 75 |
| samples（100 ms GPU / CPU 采样） | 464（GPU） |

- 对比 M3 FP32：decode 17.00 tok/s、p50 58.79 ms、峰值 GPU 10002 MiB / private 10161.8 MB。FP16 吞吐与 FP32 接近（16.354 vs 17.00 tok/s），但在显存上有决定性优势（峰值 GPU 约 6.0 GiB vs 10.0 GiB；private 约 6.02 GB vs 10.16 GB），且质量通过 L1–L5，因此 FP16 是 GPU 生产主线；FP32 保留为正确性基线。
- GPU 利用率平均不高（28.8%）与 100 ms 采样粒度、短推理/KV 全量拷贝及 `NumThreads=1` 同步运行有关；峰值 96% 说明 kernel 阶段确在 GPU 上执行，strict EP 证明同样确认无整图静默卸载。

### 5.4 MemPattern A/B

在相同环境与同一模型上切换 `RAVEN_VLM_MEM_PATTERN` / `Config.DisableMemPattern`：

| 变体 | decode tok/s | step p50 / p95 / max ms | peak private MB | peak GPU MiB | 结论 |
|---|---:|---:|---:|---:|---|
| `DisableMemPattern=true`（默认，`m4_performance_fp16.json`） | **16.354** | 60.43 / 69.61 / 79.93 | 6,019.82 | **6,006** | 保持默认 |
| `DisableMemPattern=false`（开启 MemPattern，`m4_performance_fp16_mempattern.json`） | 15.140 | 64.96 / 80.59 / 103.77 | 6,275.29 | 6,240 | 更慢、峰值显存更高，不采纳 |

结论：FP16 开启 MemPattern 未发生 OOM，但 decode 吞吐下降约 7.4%，峰值 GPU/private 更高且尾延迟更差（max 103.77 vs 79.93 ms）；维持默认 `DisableMemPattern=true`，M4 门禁要求 A/B 数据已留档。

### 5.5 100-cycle 资源稳定性（FP16）

`stability_100_cycle`（square_1to1_1obj，100 cycles，max_new_tokens=4，2 次 warmup）：

| 指标 | start（cycle 0） | end（cycle 100） | 斜率 /cycle | 说明 |
|---|---:|---:|---:|---|
| working_set_mb | 1,052.73 | 1,073.45 | +0.4723 | 首半 +0.6365，末半 −0.0730 |
| private_mb | 5,970.95 | 5,994.61 | +0.5141 | 首半 +0.7350，末半 −0.0814 |
| handles | 527 | 533 | +0.0764 | 首半 0，末半 +0.1371（少量句柄波动） |
| gpu_used_mib | 6,003 | 5,913 | **−1.2418** | 首半 −1.5829，末半 −0.7800（无增长） |
| cycle_elapsed（end 采样点，ms） | 0 | 239.60 | — | 第 100 cycle（4 tokens）耗时 239.60 ms |

结论：100 cycles 结果一致，GPU 显存无持续增长（斜率为负），private/WS 斜率 <1 MB/cycle 且末半趋稳/回落（波动为采样与缓存回收），未观察到泄漏级单调增长；与 M3 FP32 100-cycle 结论一致。长期 500-cycle/数小时稳定性仍建议在发布前复查。

### 5.6 R12：ORT Profiling 与 EP 分配统计

#### 5.6.1 方法

- **R12 profiling**：benchmark 测试在单次 `RunWithOptions` 上启用 `OrtRunOptions` profiling（`Engine.NewRunOptions` → `RunOptions.EnableProfiling("...")`；底层 `CreateRunOptions #39`、`RunOptionsEnableProfiling #415`、`ReleaseRunOptions #97`，仅 ApiVersion25+ 分支；session 级 `EnableProfiling #14` 作为后备/回收路径），运行后 `SessionEndProfiling #110` 写 JSON profile 并解析每个 event 的 `cat/name/dur/args`（node/op/provider 统计）。生产路径不启用 profiling（无额外开销）。
- **EP 分配统计**：测试专用私有 `Config.recordEPGraph=true` 时给 session options 加 `session.record_ep_graph_assignment_info=1`，随后 `EPGraphAssignmentInfo()` 读取 pre-optimization 分配；按 `providers` 数组聚合每个 EP 的 `subgraph_count/node_count/op_counts`（兼容旧文件 `subgraphs` 形态）。仅测试 hook，不暴露公共 API。
- **复测说明**：profile 有运行间波动。已归档两次独立运行：`m4_profiling_limits_fp16.json`（run=837.492 ms；vision node 45,696 µs、embed 548 µs、decoder 248,316 µs）与 `m4_profiling_fp16.json`（run=830.592 ms；vision 93,062 µs、embed 514 µs、decoder 253,216 µs）；同一会话早期还有一次交互式重跑记录到 run≈2526.2 ms（未单独归档，仅作波动说明）。各次运行的事件/节点/算子计数与 EP 分配一致；耗时差异来自 profiler 自身初始化/事件写盘、GPU/磁盘状态波动，以及 profiling 对短推理的显著干扰。**报告采用计数结构作为确定性证据，延迟仅作量级参考，不能作为生产延迟指标**（生产性能见 §5.1–§5.4 的无 profiling 数据）。

#### 5.6.2 复测运行结果（`m4_profiling_fp16.json`）

case `square_1to1_1obj`：prompt_tokens=179、image_tokens=144、generated_tokens=4；profile run=830.592 ms；profile 目录为临时目录 `%TEMP%\raven-vlm-m4-profile-62892`（ORT 自动清理，不随 artifact 发布）；其中 decoder 4 个 profile JSON 共 6,691,951 B（10,792 event / 10,784 node event）、embed 4 个共 9,004 B（28/20）、vision 1 个 979,535 B（1,486/1,484）。

| session | event_count / node_events | files | node_duration µs | provider 分解（µs） | 顶层 op 计数（前 5） | 顶层 op 耗时（Top 5，µs） |
|---|---:|---:|---:|---|---|---|
| vision | 1486 / 1484 | 1 | 93,062 | CUDA 93,062 | Mul 265, Add 210, Cast 167, Reshape 121, Gemm 105 | FusedMatMul 34,482；Gelu 24,071；Gemm 5,986；Transpose 5,704；Gather 4,711 |
| embed | 28 / 20 | 4 | 514 | CPU 514 | Equal/Gather/NonZero/ScatterND/Transpose 各 4 | Gather 216；ScatterND 155；Equal 92；Transpose 27；NonZero 24 |
| decoder | 10,792 / 10,784 | 4 | 253,216 | CPU 5,268（2.1%）/ CUDA 247,948（97.9%） | Mul 1928, Cast 1148, Add 1028, Gather 916, Concat 904 | MatMul 87,467；Mul 40,313；Cast 25,204；FusedMatMul 20,001；Neg 15,974 |

（另一次归档运行 `m4_profiling_limits_fp16.json`：vision 1486/1484、embed 28/20、decoder 10792/10784，事件/节点数与上表一致；op 计数由 EP 分配与 event 统计两路交叉印证。vision 行顶部 op 计数 265/210/167/121/105 为 event 统计（软件节点展开后）；EP 分配的 vision 网络节点计数 1672 见 §5.6.3。）

#### 5.6.3 EP 分配聚合（`ep_assignment_info`，pre-optimization）

| session | provider_mode | total_nodes | EP 分配（providers） | 顶层 op 示例 | 判定 |
|---|---|---:|---|---|---|
| vision | cuda | 1672 | CUDA 1672 nodes / 1672 subgraphs / 25 op types | Mul 289, Add 210, Slice 168, Cast 167, Reshape 121, Gemm 105, ReduceMean 104, Transpose 104 | **全量 CUDA**，strict EP 通过 |
| embed | cpu | 5 | CPU 5 nodes（5 op types） | Equal 1, Gather 1, NonZero 1, ScatterND 1, Transpose 1 | 按 `EmbedOnGPU=false` 设计运行 CPU；无 CUDA 依赖 |
| decoder | cuda | 2837 | **CUDA 2494 nodes / 25 op types；CPU 343 nodes / 3 op types** | CUDA: Mul 538, Cast 287, Add 257, MatMul 253, Transpose 142, Reshape 140, Slice 117, Shape 115；CPU: Gather 229, Concat 113, Sub 1 | CUDA 主体 + 仅白名单 metadata CPU 算子；`certifyDecoderCUDA` 通过，strict EP 有效 |

- 这组数据是 R12 的**验收证据**：decoder 的 CPU 分配仅为 `Gather`/`Concat`/`Sub`（`allowedMetadataCPUOpTypes` 白名单），其余 2494 个计算节点均分配 CUDA；vision 1672 个节点全 CUDA；embed 5 个元数据节点按设计 CPU 执行；`StrictEP=true`、`FallbackReason=""`。
- profiling 事件中的 provider 时长占比与 EP 分配一致：decoder 97.9% 节点时间在 CUDA EP（CPU 2.1% 为上述 Gather/Concat 元数据），vision 100% CUDA，embed 100% CPU（耗时 0.514 ms，可忽略）。
- 复测结论：两次归档独立运行在 EP 分配、事件计数、算子类型与文件大小上一致，差异仅在绝对耗时（837.492 ms / 830.592 ms，另一次交互式记录约 2526.2 ms，见 §5.6.1）；报告不将单次 profiling 耗时当作性能门禁。

### 5.7 分辨率包络（limits，FP16 Phase 1 KV）

`m4_limits_fp16.json`：使用同一 prompt（179 tokens 基准；图像按尺寸变换 token），逐尺寸**冷重建** engine（`RAVEN_VLM_BENCH_LIMITS_FRESH` 默认开启，input 日志记录约 4 s 级 reload；reload 计时已在代码中修正为真实 elapsed，本次 JSON 按 case 保存 prefill/decode/峰值），每尺寸生成 2 tokens 测 prefill + 1 step decode；模型 `max_pixels=2,073,600`。

| 尺寸 | 像素 | image_tokens | prefill ms | decode ms | peak GPU MiB | peak private MB | 结果 |
|---|---:|---:|---:|---:|---:|---:|---|
| 384×384 | 147,456 | 144 | 107.90 | 56.71 | 5,591 | 5,669.8 | PASS |
| 768×768 | 589,824 | 576 | 387.88 | 93.15 | 7,351 | 7,553.6 | PASS |
| 1024×1024 | 1,048,576 | 1,024 | 794.10 | 131.50 | 9,221 | 9,651.2 | PASS |
| 1088×1088 | 1,183,744 | 1,156 | 1,012.17 | 140.81 | 11,752 | 12,417.8 | PASS（接近 12 GB 上限） |
| 1152×1152 | 1,327,104 | 1,296 | 1,173.00 | 161.86 | 11,734 | 12,523.2 | PASS |
| 1216×1216 | 1,478,656 | 1,444 | 1,534.38 | 148.59 | **11,851** | 13,797.0 | **PASS（实测最大安全方形）** |
| 1280×1280 | 1,638,400 | — | — | — | 11,827 | 17,157.1 | FAIL：`MatMul_02948` BFCArena `Failed to allocate memory for requested buffer of size 499263744` |
| 1440×1440（max_pixels 上限） | 2,073,600 | — | — | — | 11,843 | 17,214.7 | FAIL：`Add_00123` BFCArena 135,795,200 B |
| 1920×1080 | 2,073,600（capped） | — | — | — | 11,767 | 17,097.5 | FAIL：`MatMul_00121/...` FusedMatMul BFCArena 129,927,424 B |
| 2048×1536 | 3,145,728（capped） | — | — | — | 11,766 | 17,205.7 | FAIL：`MatMul_00121` FusedMatMul BFCArena 124,567,552 B |
| 3840×2160 | 8,294,400（capped） | — | — | — | 11,868 | 17,234.9 | FAIL：`MatMul_00121` FusedMatMul BFCArena 129,927,424 B |

结论：

- 12 GB RTX 4070 Ti 上，FP16 + Phase 1 全量 KV 的安全分辨率包络为**方形 ≤1216×1216（1,478,656 像素/1,444 image tokens）**；1088/1152/1216 已贴近显存上限（峰值 GPU 11,734–11,851 MiB），1280×1280 起在 decoder prefill 的 `MatMul_02948`（lm_head 大矩阵）分配 499,263,744 B 失败，属于 BFCArena OOM 而非图/契约错误。
- 模型声明的 `max_pixels=2,073,600` 在 12 GB 下不能全尺寸完成（1440×1440/1920×1080 等均 OOM）；部署若需大图，必须：降低 `max_pixels`/预处理上限，或进入 Phase 2 分离 KV capacity/logical_len + IoBinding + 更省显存的图/arena 策略（单独立项）。错误在运行时以明确 decoder prefill 错误返回（不静默截断/降级）。

### 5.8 KV 上下文长度曲线（FP16 Phase 1，512→8192）

`m4_kv_context_fp16.json`：每目标**冷重建** engine（fresh reload 约 3.96–4.14 s；除了 512 目标首次复用已热 engine，后续均 fresh），加载后 baseline GPU 约 5,158–5,170 MiB；prompt 为纯文本构造到目标长度，生成 2 tokens（1 次 decode step）；每步产出全量 KV（Phase 1 契约）。

| 目标上下文 tokens | image_tokens / prompt_tokens | reload ms | prefill ms | decode step ms | peak WS MB | peak private MB | peak GPU MiB | 结果 |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 512 | 0 / 512 | —（首目标热） | 230.26 | 88.44 | 1,046.2 | 5,840.2 | 5,536 | PASS |
| 1024 | 0 / 1024 | 4,024.9 | 442.51 | 131.50 | 1,268.0 | 6,707.7 | 6,190 | PASS |
| 2048 | 0 / 2048 | 3,961.6 | 601.39 | 204.62 | 1,568.1 | 8,065.0 | 7,213 | PASS |
| 3072 | 0 / 3072 | 4,118.2 | 956.38 | 279.61 | 1,984.4 | 9,720.4 | 8,497 | PASS |
| 4096 | 0 / 4096 | 4,202.7 | 1,323.19 | 353.04 | 2,321.6 | 12,134.9 | 10,547 | PASS |
| 5120 | 0 / 5120 | 4,029.9 | 1,980.46 | 456.90 | 2,654.7 | 13,772.3 | **11,825** | PASS（实测最大可运行上下文） |
| 6144 | — / — | 4,042.8 | — | — | 3,794.3 | 16,916.6 | 11,824 | FAIL：`Softmax_00125` BFCArena 分配 2,415,919,104 B 失败（OOM） |
| 8192 | — / — | 4,139.8 | — | — | 1,619.5 | 5,823.5 | 5,170 | FAIL：`context length limit exceeded: prompt_tokens=8192 + image_tokens=0 + max_new_tokens=2 = 8194 exceeds max_text_len=8192`（契约拒绝，非 OOM） |

结论：

- 512→5120，decode step 延迟从 88.44 ms 增至 456.90 ms（约 5.17×），峰值 GPU 从 5,536 增至 11,825 MiB（约 +6,289 MiB，+6.14 GiB）；增长来自 Phase 1 每步全量 KV 输出/输入拷贝 + attention 计算量随历史长度增长。8192 在推理前即被 `CheckContextLimit` 拒绝（`max_text_len=8192`，需要给生成 token 留空间）；6144 已因 prefill Softmax 的 2.416 GB 单张量分配失败而 OOM。
- 需要 >5120 上下文或高分辨率图像时，Phase 2（KV capacity/logical_len 分离 + IoBinding 复用、减少每步 KV 分配/拷贝，必要时图/arena 调整）**必须单独立项**；Phase 1 满足 M4 记录与边界验收，不将性能达标作为通过条件。`m4_performance_fp16.json` 的默认 `kv_scaling` 也覆盖 512/1024/2048/4096，与专用曲线趋势一致。

### 5.9 失败与根因排查记录（M4）

1. **FP16 ScatterND dtype bug**：embed/deepstack 相关 ScatterND 输入输出 dtype 未随 precision 切换，导出后运行报类型不匹配；修复 `_onnx_builders.py` 中 dtype 守恒，重导 FP16 后 L1–L5 通过。
2. **INT8 从 FP16 源量化非法图**：`Invalid rank/Type` 与 `DynamicQuantizeLinear` 输入 float16 不合法；由 `04_patch_int8_fp16.py` 插入 504 个 cast/scale 节点修复，幂等 guard `vlm_m4_int8_fp16_patch`；但 CUDA EP 仍不支持动态量化节点，被 strict EP 正确拒绝。
3. **量化评估 ONNX 安全校验**：硬链接 `.data` 被 ONNX 外部数据安全检查拒绝（`multiple hard links... potential hardlink attack`）；评估目录使用独立副本或清理持有硬链接的目录。
4. **ORT `onnx.save_model` 追加语义**：量化写回前旧 `.onnx.data` 未 truncate 导致尾部残留/哈希错误；写回前 `unlink()` 旧 blob。
5. **Python ORT CPU 内存**：`02_eval_quantized.py` 在当前可用物理内存低（~6.3 GB）时创建 FP16 CPU session 报 `Exception during initialization: bad allocation`；属于环境内存限制（Python ORT wheel 无 CUDA EP），不影响 Go CUDA 实测证据。
6. **基准测试参考信息保真**：`performance_real_test.go` 的 `ExecutionInfo` 构建路径漏填 `Variant`/`ActivationDType`，本轮已修复（含 `m3LoadInstrumented`）；旧的 `m4_performance_fp16.json` 文件保留原样并在 §5 注明，后续 profiling 复测显示字段正确。limits reload 计时旧实现 `time.Since(time.Now())` 恒 0.0 ms，已修成真实 elapsed 并记录 `phase.SessionMS`。
7. **外部并发负载**：收尾阶段系统有无关 `wevis_cap.bench` 进程占用约 7.3 GiB 显存/60% GPU，导致 INT4 复跑变慢且 FP16 golden 复跑出现 VRAM 压力/超时；INT4 clean 与并发复跑数据在 §4.5.1 分开列明；FP16 golden 的最终通过证据以无并发负载下的运行日志为准（见 §2.3/§4.2，收尾时确认日志）。

### 5.10 设计 §6.3 性能指标覆盖核对

| §6.3 指标 | 覆盖证据 |
|---|---|
| Model load time（冷/热） | `m4_performance_fp16.json` cold/hot 分段（§5.1） |
| TTFT / prefill 吞吐（按分辨率/图像 token） | `m4_performance_fp16.json` ttft 5 组（§5.2） |
| Decode tokens/s 与 step 分位 | `m4_performance_fp16.json` decode（§5.3） |
| KV 扩展性（context 512→8192） | `m4_kv_context_fp16.json`（§5.8） |
| 峰值 RAM / VRAM | load、inference_peak、limits、KV 各表（含 peak WS/private/handles/GPU） |
| CPU / GPU 利用率 | inference_peak 的 process/system CPU 与 GPU util/memory util 均带 avg/peak 与样本数（§5.3） |
| 100-cycle 稳定性 / 首末值/斜率 | `stability_100_cycle`（§5.5），含 start/end、全/首半/末半斜率 |
| MemPattern A/B | `m4_performance_fp16.json` vs `m4_performance_fp16_mempattern.json`（§5.4） |
| R12 profiling / EP 分配 | `m4_profiling_fp16.json` + 首跑 `m4_profiling_limits_fp16.json`（§5.6） |
| 分辨率/VRAM 包络 | `m4_limits_fp16.json`（§5.7） |
| INT8/INT4 延迟/内存/精度 A/B | 量化记录与 Go 日志（§4.5），结论拒绝 |

## 6. 验收审计（逐项对照设计）

### 6.1 设计 §7 M4 退出要求

| 设计要求 | 实施证据 | 判定 |
|---|---|---|
| 导出/验证 FP16 主线，按预算验收 L1–L5 与任务指标 | FP16 三图齐全、`export_record_fp16.json`；六份 FP16 报告（L1–L2 vision、L3–L4 text、L5 e2e，均 `pass=true`）；`thresholds_for("fp16")` 单列；Go CUDA golden 12 子测试通过（token/坐标/box/任务 IoU 容差 + hidden 预算） | **通过（L1–L5 + golden 任务指标）**；数据集级任务指标见 §6.3 缺口 |
| 按需做 INT8/INT4，明确目标 EP/量化配置/敏感层保留，A/B 任务指标+延迟/内存 | `01..04` 工具链、`quantization_record.json`；排除 lm_head `MatMul_02948`；INT4 MatMulNBits 4-bit/block128/symmetric 实测（strict CUDA 可运行，精度失败）；INT8 dynamic QOperator（strict CUDA 因 `DynamicQuantizeLinear` 不支持被拒；CPU 实测 2.503 tok/s，精度失败） | **通过（两变体均有明确拒绝结论与数据）**；量化 A/B 未在完整 val602/bench200 数据集执行（见 §6.3） |
| 记录峰值 RAM/VRAM、100-cycle 稳定性、KV 长度曲线；决定 Phase 2 是否单独立项 | §5 load/ttft/decode 峰值、§5.4 MemPattern A/B、§5.5 100-cycle、§5.6 profiling/EP 分配、§5.7 limits、§5.8 KV 512→8192；结论 12 GB 下 FP16 Phase 1 上限约 1216×1216 图像 / 5120 文本；需要更大上下文/分辨率时必须 Phase 2 单独立项 | **通过**；Phase 2 立项建议已明确 |
| 退出：FP16 生产候选达标；性能报告可复现 | FP16 为 GPU 生产主线（`verified_precisions` 含 fp16，`active_variant` 仍 fp32）；所有性能 JSON+日志、脚本/环境变量、命令在 §8；FP32 门禁不变 | **通过**；复现细节与限制见 §5/§6.5 |

### 6.2 设计 §6.4 测试分层

| 分层 | 要求 | M4 状态/证据 |
|---|---|---|
| 1. 纯 Go 单测（无 DLL/模型） | tokenizer/imageproc/mrope/sampler/任务输出解析/manifest 版本/能力校验；CI 必须通过 | **通过**：`go test ./vision/vlm/...` 纯 Go 子测试含 `manifest_test.go`（变体/EP/dtype/未 verified）、`sampler_test.go`、`toy_kv_test.go`、现有 tokenizer/imageproc/mrope/parse 测试；零 CGO（`CGO_ENABLED=0`）。收尾校验命令见 §8，结果记录于 §6.5。 |
| 2. ORT 绑定/接口测试 | 覆盖 1.32.0 typed/FP16/空 tensor/输出元信息/零长度 KV/RunOptions 等 | **部分通过**：新增绑定（`NewFloat16TensorFromFloat32`、`GetInputElementType`/`GetOutputElementType`、`EnableProfiling`/`SessionEndProfiling`、`RunOptions`、`EPGraphAssignmentInfo`、`EpDevice_GetMemoryCapacity`）由纯 Go 编译 + 真实模型 gated 测试（FP16 golden、profiling/limits、EP 统计）实际调用验证；未新增独立的 `ort` 包 fp16/空 tensor 单元测试文件（属可补强项，非阻塞，见 §7）。 |
| 3. Toy 模型契约测试 | 动态 shape、prefill/decode、零长度 past、KV 输出/输入、deepstack 注入、`<OBJ>` pre-norm、M-RoPE | **通过**：`vision/vlm/toy_kv_test.go` 及既有 toy/fixture 测试；纯 Go（不依赖大模型/DLL），覆盖 KV 零长度/动态 S 与 `<OBJ>` hidden pre-norm 语义；`go test ./vision/vlm/...` 直接运行。 |
| 4. 真实模型 golden（gated） | RAVEN_VLM_MODEL_DIR 未设置时 `t.Skip`；M1–M4 必须实际运行产出报告 | **通过（FP32 M3 既有 + FP16 M4）**：`TestRealModelGoldenGenerate`（9 生成 + 2 取消 + `obj_capture_square`）、`TestRealModelExecutionPolicies`（4 策略子测试）在 GPU/CPU 上实际运行；未设置环境变量时如实 `t.Skip`（收尾校验确认）。FP16 日志见 §4.2/§2.3。 |
| 5. GPU 策略测试 | RequireGPU 无 GPU/EP 必须报错不回退；Auto 回退填 FallbackReason；CPUOnly 不加载 GPU EP | **通过**：`engine_lifecycle_test.go`/`manifest_test.go` 纯 Go 测状态/变体；真实模型 `TestRealModelExecutionPolicies`（require_gpu/auto/cpu_only/fallback）通过；M3 结论保持。 |
| 6. 纯 Go 测试无 CGO/Python | `go test ./vision/vlm/...` 直接运行 | **通过**：`CGO_ENABLED=0` 编译与测试通过；无 `import "C"`/`#cgo`；真实模型测试仅由显式 env gate 触发。 |

### 6.3 设计 §6.2 验收数据集覆盖缺口（诚实记录）

| 数据集/基准 | 设计 §6.2 要求 | 本轮状态 | 影响/后续 |
|---|---|---|---|
| Detection Benchmark：val602 / bench200 | IoU=0.50 的 P/R/F1、`<OBJ>` 准确率、空预测率、小目标召回、每图数量分层；L5 报告 | **未执行**：M4 只运行 golden 生成/解析/任务一致性（9 个 golden case + `obj_capture_square`/取消），未在 val602/bench200 上执行完整检测基准；对应 Python/Go 评测 harness 尚未实现 | 属于 M5 验收前必须补齐的**数据集级任务指标**；FP16 候选的 L1–L5 与单 case 任务 IoU drop=0 已通过，但不能替代 602 图基准。M5 第一优先级实现 val602/bench200（IoU=0.50 P/R/F1、`<OBJ>` 准确率、空预测率、小目标召回、数量分层）。 |
| VLM Capability Benchmark（OCR、Referring、Counting、通用 VQA、边界集、输出协议） | L5/§6.2 六类能力及输出协议、停止/解析成功率 | **未执行**：仅对 golden prompt/输出协议做了 E2E 校验；六类数据集与 OCR/Referring/Counting/VQA 指标尚未运行 | 随 M5 的 `vision/wevisone` 上层 Task 包装和 `vision/qwen3vl` 一起实现；能力声明只有在实测后才写入 `capabilities`。 |
| INT8/INT4 A/B 数据集评测 | 在目标 A/B 集上比较任务指标/延迟/内存 | **部分**：延迟/内存/精度在 Go CUDA（INT4）与 Python CPU（INT8）+ 9 golden 上实测；未跑 val602/bench200 全量 | 由于 INT4 已在 golden 上大幅超预算（hidden max_abs 747、cosine 0.884）、INT8 在 CUDA strict EP 直接不可运行，**拒绝结论已充分且不依赖全量数据集**；若未来 Phase 2 复评 CUDA 兼容量化，应补齐数据集 A/B。 |

### 6.4 设计 §6.3 性能指标覆盖

已在 §5.10 逐项核对：Model Load Time（冷/热分段）、TTFT/Prefill Throughput（5 分辨率组 + 图像 token 数）、Decode Tokens/s + p50/p90/p95、Peak RAM/VRAM（load/推理/limits/KV 分开）、CPU/GPU 利用率（均值/峰值 + 线程数）、100-cycle 稳定性（首/末/斜率）、KV 扩展性（512→8192）、MemPattern A/B、R12 profiling/EP 统计、分辨率包络、INT8/INT4 延迟/内存/精度 A/B 均已落盘为 JSON+日志；没有只报平均端到端时间。参考基线 llama.cpp Q8_0 ~348 ms 仅作量级参照（本机 CUDA FP16 p50 约 60 ms/step，不同运行时/精度不可直接比较，未作为硬门槛）。

### 6.5 约束、质量与清洁度核查

- **零 CGO / 依赖约束**：`CGO_ENABLED=0`；源码无 `import "C"`/`#cgo`；C API 调用仅在 `ort/`；未修改 `vendor/`、第三方 `include/` C 头、生成文件或捆绑字体；无新增包级可变全局状态（engine 生命周期状态在实例字段，缓存为测试私有/只读）。
- **代码质量**：M4 文件 `gofmt -l` 无输出（全仓 `gofmt -l .` 仅列出既有 dirty 的 `vision/onnx.go`，本轮未触碰）、`go vet ./...` 通过、`go build ./...` 通过、零 `import "C"`/`#cgo`；`env -u RAVEN_VLM_MODEL_DIR -u RAVEN_ORT_LIB_PATH -u RAVEN_VLM_BENCH -u RAVEN_VLM_POLICY CGO_ENABLED=0 go test -count=1 ./vision/vlm/... ./vision/wevisone ./ort` 6 个包全部 `ok`（`m4_go_test_six.log`）；`-run TestRealModel` 无 env 时 3 项均 SKIP（`m4_go_test_gated_skip.log`）。
- **Artifact 完整性**：`08_verify_artifact.py` 复核 `pass=true`（`m4_verify_artifact_final.log`：`declared_files=25`、`errors=[]`、`manifest_sha256=41f1c64a…`、FP32/FP16 六份 validation 报告均 pass），完整性与阈值文档检查通过。注：收尾时 `07_write_manifest.py` 因早前按磁盘清理需要删除了源权重 `wevisone-vl-2b-source/model.safetensors`，在重算 source_files SHA 时无法执行（`FileNotFoundError`）；manifest 保持此前写入的最终内容未变，`08_verify_artifact.py` 独立通过，恢复源权重后可重跑 07。
- **磁盘与临时文件**：量化评估目录（`../_vlm_m1/tmp/int{4,8}_{eval,model_dir}`）与 `eval_cache.npz` 已在归档 `quantization_record.json` 与证据日志后删除；`_vlm_m1/debug_graphs` 与 `model.safetensors` 等大临时文件清理；当前 `E:` 约 13 GB 可用；未追踪临时调试脚本/输出不在仓库（本报告引用的证据位于仓库外 `../_vlm_m0/output/`，artifact 内仅 25 个 declared files）。
- **既有 dirty 改动隔离**：工作树中 M4 之前既有未提交改动（`.github/workflows/integration.yml`、`doc/user_manual*.html`、`go.mod`、`go.sum`、`include/onnxruntime_c_api.h`、`ort/api.go`/`onnxruntime.go`/`ort_api_test.go`/`session.go`、`readme*.md`、`vision/onnx.go`）未被回滚；M4 新增/修改文件见 §2.1；`doc/vlm_m4_report.md` 为新增。
- **已知证据限制（诚实标注）**：① `m4_performance_fp16.json` 的 `ExecutionInfo.Variant/ActivationDType` 为空（生成该 JSON 时 `performance_real_test.go` 漏回填；已修复，profiling 复测与 golden 显示 `fp16/float16`，未为补字段重跑整轮性能，性能数值不受影响）；② profiling 使用单次运行耗时波动大（归档两次 837.492 ms / 830.592 ms，另一次交互式 2526.2 ms），仅用计数结构作确定性证据；FP16 golden 的 clean 通过运行 raw log 被后续并发污染慢跑覆盖，归档文件为会话逐字提取的完整 stdout 摘要（12 子测试 PASS，24.57 s），并发污染慢跑日志另存；③ 量化评估期间发现无关并发任务 `wevis_cap.bench` 占用约 7.3 GiB VRAM/60% GPU，INT4 clean vs 污染复跑已分别标注，FP16 性能/limits/KV 主要采集于该并发前（`m4_performance_fp16` 15:44、`limits` 15:55、`profiling_fp16` 16:22 与前次 15:51），污染主要影响 16:20 后的 INT4 复跑与 FP16 golden 复跑；④ Python venv 只有 CPU EP，且系统可用内存低导致大 session `bad allocation`，量化/审计以 Go CUDA 证据为主；⑤ 未执行 val602/bench200 与 VLM Capability 数据集（§6.3），且未新增独立 `ort` 包 FP16 单元测试（§6.2），列入 §7 后续。

## 7. 下一阶段未实现任务

### 7.1 M5：能力验收与 Qwen3-VL-4B 适配

1. **Detection Benchmark**：实现 val602 / bench200 数据集加载与评测流程，按设计 §6.2 报告 IoU=0.50 的 P/R/F1、`<OBJ>` 准确率、空预测率、小目标召回、每图数量分层；区分 FP32/FP16 结果，门禁不放宽。
2. **VLM Capability Benchmark**：OCR、Referring、Counting、通用 VQA、边界集、输出协议/停止解析成功率；仅在实测通过后更新 manifest `capabilities` 与 `tasks`。
3. **`vision/wevisone` 上层 Engine/Task 包装**：对象级任务（detection/segmentation/ocr）高层 API、prompt 组装、box/coord 解析公共化（保持严格逐行移植官方 `parse_seg_boxes`/`BOX_RE`/`COORD_RE`）；上层包装只调用 `vision/vlm`，不复制 ORT 生命周期逻辑。
4. **`vision/qwen3vl` 与 Qwen3-VL-4B**：以薄封装验证 `vision/vlm` 对更大 hidden/层数/vocab/量化配置的通用性；先通用文本生成；在 RTX 4070 Ti 12 GB 上评估 4B FP16/INT8/INT4 支持范围与硬件建议，至少 1 个变体可复现运行并报告指标；不强行压缩到失真。
5. **量化复评（若继续）**：实现 CUDA 兼容的 QDQ/静态量化（而非当前不支持的 `DynamicQuantizeLinear`），在 val602/bench200 上做完整任务指标/延迟/内存 A/B，保留 lm_head 排除策略，只有实测达标才写入 manifest/adopted。
6. **测试补强**：新增独立 `ort` 包 FP16/空 tensor/RunOptions/EP 分配单元测试（有 `RAVEN_ORT_LIB_PATH` 时运行）；补充更多真实模型 gated 用例覆盖变体切换、CPU-only FP16、OOM 边界错误契约。

### 7.2 M6 / Phase 2（单独立项）

1. **Mask Decoder / 分割 / 抠图**：导出 `mask_decoder.onnx`；vision 图增加 `premerge_features_0..3`（层 5/11/17/23，`feature_bridge.py` 对齐）；1024×1024 RGB BICUBIC `cnn_image`、归一化 box、`<OBJ>` pre-norm hidden 对齐；多 `<OBJ>` batch、instance-conditioned alpha matte 与参考实现 L1–L5/任务指标；递增 `graph_contract_version` 并更新 manifest/验证门禁。
2. **Phase 2 KV / IoBinding 优化**：KV `capacity` 与 `logical_len` 分离（图新增 `past_seq_len` 或等效契约，需升级 `graph_contract_version`）；IoBinding/`RunWithBinding` + 输出复用减少每步全量 KV 分配/拷贝；RunOptions terminate 支持（若需要步内取消）【**Phase 5 状态更新（2026-12-29）**：已实现 `RunOptions.SetTerminate`/`UnsetTerminate` 绑定并在 VLM vision/prefill/decode/mask 路径透传取消，保持非取消非 profiling 路径零开销；见 ADR 0006 与 Phase 5 报告】；目标：提升 >5120 上下文与 >1216×1216 图像在 12 GB 上的可行性，并用 limits/KV 曲线复测。
3. **大上下文/高分辨率策略**：结合 Phase 2 结果确定 12 GB 下的推荐 `max_pixels`/`max_text_len`/`max_new_tokens` 配置与错误契约；保留明确报错，不静默截断/降级。
4. **加载时间优化**：manifest 全文件 SHA-256 校验当前占 load 主要时间（约 11 s）；评估安全校验缓存/并行哈希（不得削弱完整性校验），单独立项并测收益。
5. **长期稳定性**：在发布前增加 >100 cycle（如 500-cycle/多小时）资源与结果一致性验证；4B 与量化组合在目标硬件上的完整验收。

## 8. 复现命令

以下命令在仓库根 `E:\study-place\Davidche\2026\raven\raven-onnxruntime` 下执行；`PY=../_vlm_m0/venv_m0/Scripts/python.exe`，`MODEL=models/vlm/wevisone-vl-2b-onnx`，`ORT=../../lib/onnxruntime-win-x64-gpu_cuda13-1.32.0/lib/onnxruntime.dll`（按实际绝对路径替换）。

```bash
# 1) 写入 manifest 并校验 artifact（FP32/FP16 双精度循环、阈值文档、declared files）
# 注意：07 需要源模型目录（含 wevisone-vl-2b-source/model.safetensors）以重算 source_files SHA；
# 当前工作区为释放磁盘已删除该 4.6GB 源权重，因此仅 08 可直接重跑；恢复源权重后再跑 07。
$PY tools/vlm_m1/07_write_manifest.py   # 需要源权重存在
$PY tools/vlm_m1/08_verify_artifact.py

# 2) 纯 Go 零 CGO 质量检查/分层测试（不设 RAVEN_VLM_MODEL_DIR 时真实模型测试 SKIP）
gofmt -l .
CGO_ENABLED=0 go vet ./...
CGO_ENABLED=0 go build ./...
env -u RAVEN_VLM_MODEL_DIR -u RAVEN_ORT_LIB_PATH -u RAVEN_VLM_BENCH -u RAVEN_VLM_POLICY \
  CGO_ENABLED=0 go test -count=1 ./vision/vlm/... ./vision/wevisone ./ort

# 3) FP16 Go CUDA strict-EP 真实模型 golden（12 子测试；无并发 GPU 任务）
RAVEN_VLM_MODEL_DIR="$MODEL" \
RAVEN_VLM_VARIANT=fp16 RAVEN_ORT_LIB_PATH="$ORT" RAVEN_VLM_POLICY=require_gpu \
CGO_ENABLED=0 go test -count=1 -timeout 20m ./vision/vlm -run TestRealModelGoldenGenerate -v \
  | tee ../_vlm_m0/output/m4_fp16_go_gpu_golden.log

# 4) FP16 性能基准（load/ttft/decode/stability/kv；可收缩 sections）
RAVEN_VLM_BENCH=1 RAVEN_VLM_MODEL_DIR="$MODEL" RAVEN_VLM_VARIANT=fp16 \
RAVEN_ORT_LIB_PATH="$ORT" RAVEN_VLM_POLICY=require_gpu RAVEN_VLM_SKIP_HASH=0 \
RAVEN_VLM_BENCH_SECTIONS=load,ttft,decode,stability,kv,profiling,limits \
RAVEN_VLM_BENCH_OUT=../_vlm_m0/output/m4_performance_fp16.json \
CGO_ENABLED=0 go test -count=1 -timeout 20m ./vision/vlm -run TestRealModelPerformanceBaseline -v \
  | tee ../_vlm_m0/output/m4_performance_fp16.log

# 5) MemPattern A/B（开启 MemPattern；默认 DisableMemPattern=true）
RAVEN_VLM_BENCH=1 RAVEN_VLM_MEM_PATTERN=1 RAVEN_VLM_MODEL_DIR="$MODEL" RAVEN_VLM_VARIANT=fp16 \
RAVEN_ORT_LIB_PATH="$ORT" RAVEN_VLM_POLICY=require_gpu \
RAVEN_VLM_BENCH_SECTIONS=load,ttft,decode,stability,kv,profiling,limits \
RAVEN_VLM_BENCH_OUT=../_vlm_m0/output/m4_performance_fp16_mempattern.json \
CGO_ENABLED=0 go test -count=1 -timeout 20m ./vision/vlm -run TestRealModelPerformanceBaseline -v \
  | tee ../_vlm_m0/output/m4_performance_fp16_mempattern.log

# 6) 单独 R12 profiling / limits / KV 曲线（limits 默认每尺寸冷重建 engine）
RAVEN_VLM_BENCH=1 RAVEN_VLM_MODEL_DIR="$MODEL" RAVEN_VLM_VARIANT=fp16 \
RAVEN_ORT_LIB_PATH="$ORT" RAVEN_VLM_POLICY=require_gpu \
RAVEN_VLM_BENCH_SECTIONS=profiling RAVEN_VLM_BENCH_OUT=../_vlm_m0/output/m4_profiling_fp16.json \
CGO_ENABLED=0 go test -count=1 -timeout 20m ./vision/vlm -run TestRealModelPerformanceBaseline -v

RAVEN_VLM_BENCH=1 RAVEN_VLM_MODEL_DIR="$MODEL" RAVEN_VLM_VARIANT=fp16 \
RAVEN_ORT_LIB_PATH="$ORT" RAVEN_VLM_POLICY=require_gpu \
RAVEN_VLM_BENCH_SECTIONS=limits RAVEN_VLM_BENCH_OUT=../_vlm_m0/output/m4_limits_fp16.json \
CGO_ENABLED=0 go test -count=1 -timeout 20m ./vision/vlm -run TestRealModelPerformanceBaseline -v

RAVEN_VLM_BENCH=1 RAVEN_VLM_MODEL_DIR="$MODEL" RAVEN_VLM_VARIANT=fp16 \
RAVEN_ORT_LIB_PATH="$ORT" RAVEN_VLM_POLICY=require_gpu \
RAVEN_VLM_BENCH_SECTIONS=kv RAVEN_VLM_BENCH_KV_TARGETS=512,1024,2048,3072,4096,5120,6144,8192 \
RAVEN_VLM_BENCH_OUT=../_vlm_m0/output/m4_kv_context_fp16.json \
CGO_ENABLED=0 go test -count=1 -timeout 20m ./vision/vlm -run TestRealModelPerformanceBaseline -v

# 7) 量化评估（仅评估目录；不修改主 artifact；磁盘紧张时测完删除目录只保留 JSON 记录）
$PY tools/vlm_m4/01_quantize_variants.py --model-dir "$MODEL" --out-dir ../_vlm_m1/tmp/int4_eval --mode int4-decoder --source-precision fp16
$PY tools/vlm_m4/03_build_eval_model_dir.py --model-dir "$MODEL" --quant-dir ../_vlm_m1/tmp/int4_eval --variant int4 --out-dir ../_vlm_m1/tmp/int4_model_dir
# 复制隐藏链接/评估目录前需确保 ONNX 外部数据安全检查通过（清理持有硬链接的目录）
RAVEN_VLM_MODEL_DIR=../_vlm_m1/tmp/int4_model_dir RAVEN_VLM_VARIANT=int4 RAVEN_VLM_SKIP_HASH=1 \
RAVEN_ORT_LIB_PATH="$ORT" RAVEN_VLM_POLICY=require_gpu \
CGO_ENABLED=0 go test -count=1 -timeout 20m ./vision/vlm -run TestRealModelGoldenGenerate -v \
  > ../_vlm_m0/output/m4_eval_int4_golden.log

# INT8：从 fp16 源动态量化后需先运行补丁，再走 CPU-only 评估
$PY tools/vlm_m4/01_quantize_variants.py --model-dir "$MODEL" --out-dir ../_vlm_m1/tmp/int8_eval --mode int8-dynamic --source-precision fp16
$PY tools/vlm_m4/04_patch_int8_fp16.py --quant-dir ../_vlm_m1/tmp/int8_eval
$PY tools/vlm_m4/03_build_eval_model_dir.py --model-dir "$MODEL" --quant-dir ../_vlm_m1/tmp/int8_eval --variant int8 --out-dir ../_vlm_m1/tmp/int8_model_dir

# 8) FP16 校验报告（L1-L2 / L3-L4 / L5）
$PY tools/vlm_m1/04_validate_vision.py --precision fp16
$PY tools/vlm_m1/05_validate_text.py --precision fp16
$PY tools/vlm_m1/06_validate_e2e.py --precision fp16
```

（注：`08_verify_artifact.py` 与 `07_write_manifest.py` 的 CLI 参数以脚本 `--help` 为准；`04/05/06` 的 precision 参数在 M4 已 parameterized，若个别脚本参数名不同以实际文件为准。所有真实模型/性能测试在无合适 GPU 或未设置环境变量时按 gated 规则 SKIP，不会静默回退 CPU。）


---

## 9. v2 契约复验补记（2026-12-24）

> 本章节为后续补记：正文 §5/§6 的 v1 基线、`manifest_sha256=41f1c64a...`、`m4_performance_fp16.json` 与 KV 曲线均为历史证据，保留不改；Phase 2 容量化 KV 的完整报告见 `doc/vlm_phase2_kv_capacity_report.md`。

### 9.1 v2 契约与性能（FP16，RTX 4070 Ti）

- **当前契约**：`graph_contract_version=2`；manifest SHA-256 `d48c7a79896efc58e36d1369e648c18c212224615059de41d695e7c49ece9c68`；`08_verify_artifact.py` `pass=true`；FP32/FP16 L1–L5 重跑全部通过。
- **标准 decode 对比**（`m4_performance_fp16_v2.json`，square_1to1_1obj，prompt 179/image 144，63 decode steps）：

| 版本 | 优化 | decode tok/s | p50 ms | p90 ms | p95 ms |
|---|---|---:|---:|---:|---:|
| v1（本报告正文） | 动态 KV + 每步 host 往返 | 16.354 | 60.43 | 69.61 | 79.93 |
| **v2** | **容量 KV + IoBinding 设备驻留** | **47.019055** | **20.8787** | **22.89588** | **24.93525** |

  v2 prefill 39.4068 ms，decode 总时长 1339.8823 ms，min 19.5215 ms / max 27.4553 ms；相对 v1 约 **2.9×** tok/s 提升。加载 `total_ms=17878.5441`（manifest_validate 13997.4209、ort_borrow 124.4498、session_create 3498.7344）；100-cycle `tokens_consistent=true`，end handles 609（start 593），后 50 cycle handles 斜率 +0.0457/cycle、gpu 斜率 0。
- **v2 KV 曲线（MaxNewTokens=2，每个 target 独立 engine，首个 decode 步跨界）**：

| target | prefill ms | first decode step ms | GPU peak MiB | peak WS MB | peak private MB | peak handles |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 209.6022 | 100.5019 | 7005 | 1055.46 | 6531.37 | 609 |
| 1024 | 328.9886 | 122.8584 | 7367 | 1149.11 | 6992.25 | 613 |
| 2048 | 533.3044 | 213.2395 | 9319 | 1289.76 | 9078.78 | 616 |
| 4096 | 1448.3590 | 3015.6002 | 11943 | 2266.08 | 14019.62 | 618 |

  **诚实说明**：v2 的 `capacity` 取 2 的幂，该基准在 prefill 后第一步就跨越容量边界（512→1024、1024→2048、2048→4096、4096→8192），`decode_step_ms` 包含 `ensureCapacity` 分配/清零/前缀拷贝/重绑定与全容量 `Concat/Where/Gather` 成本，不是稳态 decode 延迟；因此相比 M6 第一切片（v1+IoBinding 的 19.9/34.0/21.0/21.9 ms）在边界点出现回退，4096 时 GPU 峰值 11943 MiB 已接近 12 GiB。容量增长/显存优化与 6144/8192 重测已列为下一阶段最高优先级（见 `doc/vlm_phase2_kv_capacity_report.md` §5.1），不得将本表误读为稳态延迟达标。
- **strict-EP 复核**：decoder 图分配 CPU 343 节点（仅 `Concat:113, Gather:230`）在允许 metadata 白名单；`ConstantOfShape:1` 由 CUDA 执行（若路由到 CPU 会被 `certifyDecoderCUDA` 拒绝）；profiling 4 次 decoder run CPU 1372 / CUDA 9908 节点，全部通过认证。
- **limits 现状**：1216×1216 及以下成功；1280×1280 起仍在 vision `Softmax` BFC arena 分配失败（与正文 Phase 1 包络一致），未在 v2 放宽。

---

## 10. 性能优化复验补记（2026-12-24）

> §9 的 v2 基线（47.019 tok/s、KV 边界步回退与 manifest `d48c7a79...`）为历史证据；本补记记录其后完成的 Phase 2 优化，详见 `doc/vlm_phase2_kv_capacity_report.md` §8。

- 优化：精确容量 `kvCapacityFor` + `decoderInitialCapacity(prompt,maxNew+reserve≤512)` + `nextKVCapacity` 2× capped need；`ensureCapacity` 峰值 4→2 套；decoder KV 写入改 56×`ScatterND`（显式 Expand 索引），移除全容量 `Concat/Where/Gather` 与 zero-tail `ConstantOfShape`。
- 当前 manifest SHA `3c288ddae0a1fde3fe2a8fd266d4b204838a51021b2e92e1a3f44f810385d1c6`（`graph_contract_version=2`），`08_verify_artifact.py pass=true`；FP32/FP16 L1–L5 全绿（`*_scatter_v2.log`）；FP16 阈值版本 `m4-fp16-thresholds-v2`，新增 `topk_boundary_rtol=0.002` 边界 near-tie 判定解释 FP16 `top20` 相邻 rank 交换（未改指标/绝对阈值）；FP16 `decoder.onnx=bfae902a...`、blob `8f72a72a...`，FP32 `decoder.onnx=c9589ff7...`、blob `52e8c376...`。
- Go 真实模型：`go_golden_scatter.log` PASS（9 case，含一处 FP16 坐标末位 398/399 容许差异）；`go_real_other_scatter.log` PASS（ExecutionPolicies / VariantSwitch / ErrorContract，48.455s）；strict-EP 认证 56 个 `ScatterND` 全在 CUDA。
- 性能（`m4_performance_fp16_scatter.json`，full sections）：标准 decode 63-step **51.614 tok/s**、p50 **19.2825ms**、p90 20.1344ms、p95 20.4236ms、max 22.3905ms（vs v2 baseline 47.019 tok/s / p50 20.8787ms，+9.8% tok/s、−7.6% p50）；KV `MaxNewTokens=2` 首个 decode step 已不再跨界：512/1024/2048/4096 = 25.4/26.7/24.3/24.8ms（旧 baseline 100.5/122.9/213.2/3015.6ms）；GPU peak 5932/6620/7960/11753 MiB（512–2048 降约 1.1/0.75/1.36 GiB；4096 仍 11.75 GiB 接近 12 GiB，6144/8192 未测）。prefill 标准 39.83ms；4096 prefill 2705.5ms（独立复跑 2355.4ms，波动大，不作为加速结论）。
- 稳定性：完整基准 `tokens_consistent=true`，ws +0.042MB/cycle、private −0.086MB/cycle；GPU total 斜率受外部占用影响（cycle60–70 5423→5584→5620），独立复跑后半段 gpu 0.0000MiB/cycle、ws −0.0527、private −0.0412、handles +0.1371/cycle（handles 慢增长未归因）。limits 仍为 1216 成功、1280 本次先 decoder KV `present_key_values.3.value` OOM（1440+ vision Softmax OOM），未放宽。
- 下一阶段未实现：6144/8192 与 >100 cycle；mask decoder；4B；真实能力数据集；CUDA 兼容量化与 1280+/多图/视频；评测工程化与健壮性（详见 phase2 §8.4）。
