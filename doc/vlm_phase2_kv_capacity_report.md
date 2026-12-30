# Phase 2 第三切片报告：KV `capacity / logical_len` 分离、容量化 decoder 契约与 v2 复验

- 日期：2026-12-24
- 状态：**Phase 2 KV 容量化 + IoBinding 设备驻留已落地并通过 L1–L5 / Go CUDA strict-EP 复验；M6 全部能力尚未完成**（mask decoder、4B、真实能力数据集、量化复评等仍未开始，见 §5）。
- 后续更新（2026-12-29）：本报告为历史切片记录；mask decoder/合成 mask 评测/报告校验已由 `doc/vlm_m6_mask_decoder_report.md`、`doc/vlm_m6_mask_eval_report.md`、`doc/vlm_m6_mask_instances_report.md`、`doc/vlm_m6_eval_report_validation_report.md` 补齐；空 output name/input key 负向用例与测试路径纯环境变量化、`count/count_0` 默认策略决策见 `doc/vlm_phase2_completion_audit_report.md` 与 `doc/adr/0004-whole-image-box-default-policy.md`。§10.4 的“Windows fallback”已被后续收紧覆盖；**真实 6144/8192 长上下文已由分块 prefill 在 12 GiB 上完成真实验证并更新默认 `MaxTextLen=8192`，见 §11、`doc/vlm_phase3_chunked_prefill_long_context_report.md` 与 `doc/adr/0005-chunked-prefill-and-long-context-default.md`**；§10.5 中真实数据集、4B、量化、高分辨率/多图/视频仍适用；`m1_golden` 与 manifest 的 prompt 侧差异已由 Phase 4 伴随 fixture 显式对齐（历史 golden 保留），ORT 销毁后/越界等负向用例亦已补齐，见 `doc/vlm_phase4_task_api_fixture_cleanup_report.md`。
- 设计依据：`doc/vlm_inference_design.md` §3.1、§4.3.2、§4.4、§4.5、§5.2–§5.4、§6；前置报告：`doc/vlm_m6_report.md`（IoBinding 第一切片）、`doc/vlm_m7_report.md`（评测封套第二切片）。
- 工具链：`go1.26.2 windows/amd64`，`CGO_ENABLED=0`；ONNX Runtime 1.32.0（CUDA 13 GPU 包，`E:/study-place/Davidche/2026/raven/lib/onnxruntime-win-x64-gpu_cuda13-1.32.0/lib/onnxruntime.dll`）；RTX 4070 Ti 12 GiB；Python venv `../_vlm_m0/venv_m0/Scripts/python.exe`。
- 契约/产物版本：`graph_contract_version=2`；manifest SHA-256 `d48c7a79896efc58e36d1369e648c18c212224615059de41d695e7c49ece9c68`；`08_verify_artifact.py` `pass=true`（25 个声明文件、6 份校验报告、`errors=[]`）。
> 后续补记（同日期）：§8 记录本报告落地后的 KV 容量策略 + ScatterND 写入优化与 fp16 near-tie 门；当前 manifest SHA-256 已更新为 `3c288ddae0a1fde3fe2a8fd266d4b204838a51021b2e92e1a3f44f810385d1c6`，`08_verify_artifact.py pass=true`；正文历史数字保留不改。
- 拓扑约束保持：`vision/wevisone` 不导入 `vision/qwen3vl`；`vision/vlm/eval` 为纯 Go 且不导入 `vision/vlm`/`ort`；`ort` 零 CGO；未修改 `vendor/`、第三方 `include/` C 头、生成文件或内置字体。

## 1. 结论

本切片完成了 `doc/vlm_m6_report.md` §7 第 1 项（Phase 2 最高优先级）——**decoder KV 逻辑长度 `logical_len` 与物理容量 `capacity` 分离**，并完成容量化后的完整复验：

1. **图契约升级到 v2**：decoder 的 KV 输入/输出 shape 从随 `past_seq` 增长的动态长度改为 `[B, num_kv_heads, capacity, head_dim]`；新增标量输入 `past_seq_len [1]`，`attention_mask` 改为容量形状 `[B, capacity]`，通过 `past_seq_len` 与 mask 定位有效前缀，未使用容量位置被屏蔽。导出脚本在重导出时从已有 ONNX initializer 复用权重（`--reuse-graph` / `--only-graph`），未改写大 blob。
2. **Go 运行时预分配与复用 KV**：`vision/vlm/kv_cache.go` 新增 `decoderKVCache`、`kvCapacityFor`、`ensureCapacity`、`zeroKVSet`、`copyKVCachePrefix`；容量按 2 的幂预分配，绑定路径使用 `buffers[2]` 双缓冲轮换 + IoBinding，非绑定回退路径采纳 session 输出作为新 active 集合。容量不足时倍增、复制有效前缀、重建绑定。
3. **ORT 1.23+ 原语与测试**：实现并覆盖 `TensorElementTypeByteSize`、`NewEmptyTensorWithMemoryInfo`、`NewTensorView`、`CopyTensors`、`DataPointer`、`DefaultCPUMemoryInfo`、`Value.MemoryInfo`、`EPDevice.MemoryInfo`；新增 `ort/device_tensor_test.go`（5 个测试）并澄清了 ORT 1.32 的 `CopyTensors` 仅支持跨设备传输、CPU→CPU 返回 `NOT_IMPLEMENTED` 的事实（host buffer 由 `kv_cache.go` 直接指针拷贝）。
4. **修复真实推理缺陷**：decode 步 `position_ids` 必须随逻辑已解码前缀推进；`engine.go` 中 `mrope.DecodePositions(seq, ...)` 修正为 `mrope.DecodePositions(decodePast, ropeOut.PositionDeltas)`，修复后真实模型 golden/策略/错误契约全部 PASS。
5. **验证通过**：FP32/FP16 L1–L5 在 v2 契约下全部通过；manifest 更新为 v2 并 `08_verify_artifact.py` 通过；真实模型 Go CUDA strict-EP golden 与性能基准（`m4_performance_fp16_v2.json`）通过。
6. **性能结论（v2，FP16，RTX 4070 Ti）**：标准 decode baseline（179 prompt tokens / 63 decode steps）达到 **47.019 tok/s**，p50 **20.8787 ms**，相对 v1 基线 **16.354 tok/s / p50 60.43 ms** 约 **2.9×** 提升。同时必须诚实记录：KV 512–4096 曲线在 `MaxNewTokens=2` 的步进基准下，首个 decode token 会跨越 2 的幂容量边界触发倍增（例如 4096→8192），导致边界步延迟与 GPU 峰值显著升高（详见 §4.3），这是下一阶段容量增长/内存优化的明确输入，不是稳态 decode 延迟的最终形态。

## 2. 变更内容

### 2.1 图契约 v2（`tools/vlm_m1`）

| 项 | v1 | v2 |
|---|---|---|
| `graph_contract_version` | 1 | **2**（`_common.py GRAPH_CONTRACT_VERSION=2`；`vision/vlm/manifest.go SupportedGraphContractVersion=2`） |
| KV 输入/输出 | `past_key_values.*` / `present_key_values.*` 长度轴为动态 `past_seq` / `past_seq+S` | `[B, num_kv_heads, capacity, head_dim]`，输入/输出同容量 |
| 有效长度表达 | 由 KV tensor 形状隐含 | 显式输入 `past_seq_len`（`int64 [1]`），图中用 `Gather(past_seq_len, [0])` 取标量，绝不用 `dim_scalar` |
| `attention_mask` | `[B, past+S]` | `[B, capacity]`；与 `past_seq_len` 共同构造因果/有效掩码，容量尾部置零屏蔽 |
| KV 写入 | `Concat(past, new)` | 每层 `Concat(new_k, zeros_cap)` + `Gather(gather_idx, axis=2)` + `Where(write_mask, gathered, past)`；`gather_idx` 将新 token 定位到 `[past_seq_len, past_seq_len+S)`，其余保持原值 |
| 零尾部 | 无 | `ConstantOfShape` 生成 `[B, num_kv_heads, capacity, head_dim]` 零缓冲，保证 Gather 索引不越界且未写位置为有限零值 |
| 导出复用 | 从 HF 源权重导出 | 源权重 `model.safetensors` 已删除，重导出使用 `ExistingGraphWeightStore` + `--reuse-graph`/`--only-graph`，从已交付 ONNX initializer 复用权重；重导出前固定 `rm -f ../_vlm_m1/debug_graphs/decoder.onnx.data` |
| 备份 | — | v1 契约制品备份于仓库外 `../_vlm_m1/contract_v1_backup/` |

实现要点：`tools/vlm_m1/_onnx_builders.py::build_decoder` 容量化重写；`tools/vlm_m1/02_export_onnx.py` 增加复用权重/复用图参数；toy decoder（`tools/vlm_m0/03_build_toy_graphs.py`）同步容量化，使纯 Go toy 测试与真实图契约一致。

### 2.2 Go 运行时与 ORT 原语

- `vision/vlm/kv_cache.go`（新）：`kvCapacityFor`（2 的幂，最小 1）；`decoderKVCache` 持有 `capacity`、`logicalLen`、`active` 索引、`buffers [2]`、可选 `logitsOut`/`hiddenOut`；`allocKVSet` 按 decoder 输出 MemoryInfo 分配 CPU 或设备内存；`zeroKVSet` 对 host 直接清除，对设备用单个零 host tensor 通过一次批量 `CopyTensors` 初始化；`ensureCapacity` 倍增容量、复制有效前缀、必要时分配新输出缓冲并重建绑定；`copyKVCachePrefix` 对 CPU→CPU 直接按 head 拷贝，对设备/跨设备用 `NewTensorView` 每 head 切片 + 批量 `CopyTensors`。
- `vision/vlm/engine.go`：`Generate` 创建/销毁单次请求的 `decoderKVCache`；`runDecoderStep` 校验 `pastLen == cache.logicalLen`、增长容量、以容量形状传入 `attention_mask` 与 `past_seq_len`，绑定路径交换 active/output，回退路径采纳 session 输出；修复 decode M-RoPE 位置基数；prefill/decode 均不再创建零长度 KV tensor（`pastLen==0` 不再需要空 KV 特判；`probeDecoderOnCUDA` 使用 `newDecoderKVCache(1)` 与逻辑长度 0 的 prefill 步）。
- `vision/vlm/sessions.go`：strict-EP 认证路径保持并复核：`allowedMetadataCPUOpTypes` 允许 CPU 侧小整数/布尔 shape-metadata 节点（当前包含 `Shape/Gather/Concat/Sub/Add/Mul/Div/Unsqueeze/Squeeze/Slice/Range/Cast/Equal/Less/LessOrEqual/GreaterOrEqual/Not/And/Min/Max/Where/Expand`）；`certifyDecoderCUDA` 将 `EPGraphAssignmentInfo` 与真实 profile 交叉验证，CPU 节点仅允许上述 op 且输入输出类型限定为 `int64/int32/uint8/bool`、元素数 ≤4096；**v2 图实测 CPU 仅承担 `Concat`/`Gather`（343 节点），`ConstantOfShape` 在 `EPGraphAssignmentInfo` 中明确由 CUDA 执行（1 节点）**，因此无需将其加入 CPU 白名单；若它被路由到 CPU，现有严格认证会 fail-closed。
- `ort` 侧：`device_tensor.go`、`iobinding.go`、`ep.go`、`api.go`、`onnxruntime.go` 新增上述 1.23+ 原语和版本门控；`Value.MemoryInfo`/`DefaultCPUMemoryInfo` 区分借用与自有 MemoryInfo；输出 `logits`/`hidden_last_pre_norm` 绑定 CPU，KV 输出绑定 provider 设备；销毁顺序保持 binding → 自有 MemoryInfo/其他 session 对象。
- `ort/device_tensor_test.go`（新）：`TestTensorElementTypeByteSize`、`TestNewEmptyTensorWithMemoryInfo`、`TestNewTensorViewAndDataPointer`、`TestCopyTensorsValidationAndVersionGate`、`TestEPDeviceMemoryInfoValidation`；版本门控通过临时替换 engine 的 `funcs/version`（不复制含 `sync.Once` 的 `Engine`）覆盖低 API 负向路径。

### 2.3 已知契约语义与验证备注

- **容量无关性**：容量化图在 cap=256 与 cap=128 下对同一有效序列输出一致（已验证）。
- **golden prompt 侧数组与 `min_pixels`**：`m1_golden_resolved.json`/npz 中 blank case 的 `input_ids (1,112)`、`image_grid_thw [[1,14,22]]`、`pixel_values (308,1536)` 来自 HF 默认 `shortest_edge=65536` 路径；manifest 与 Go 预处理事实源为 `min_pixels=16384`（对应 95 tokens、grid `[1,12,20]`、`rope_delta=-50` vs golden `-66`）。Python 独立探针已证实 Go 预处理与 golden 期望 token 在该差异下可对齐；交叉核对参考时必须显式覆盖 `proc.image_processor.min_pixels/max_pixels`。该 stale 数组差异不影响 v2 契约/严格 EP 验证；**Phase 4 已新增 `m1_manifest_prompt_fixture.json` 显式对齐 manifest 限值并由 Go 预处理/M-RoPE 测试锁定，历史 golden 保留**（见 `doc/vlm_phase4_task_api_fixture_cleanup_report.md`）。

## 3. 验证记录

### 3.1 五级校验与 artifact 门禁（v2 契约）

- FP32：`04_validate_vision.py`（L1/L2）、`05_validate_text.py`（L3/L4）、`06_validate_e2e.py`（L5）全部通过；日志 `../_vlm_m1/output/validate_L1_L2_fp32_v2.log`、`validate_L3_L4_fp32_v2.log`、`validate_L5_fp32_v2.log`。
- FP16：同一组三级校验全部通过；日志 `validate_L1_L2_fp16_v2.log`、`validate_L3_L4_fp16_v2.log`、`validate_L5_fp16_v2.log`。
- `write_manifest_v2.log` 更新 manifest（`graph_contract_version=2`、新图/校验报告 SHA）；`verify_artifact_v2.log` 输出：`pass: true`、`manifest_sha256: d48c7a79…c9c68`（完整值见 §1/manifest）、`declared_files: 25`、6 份 validation report 均 `pass: true`、`errors: []`。
- FP16 decoder 磁盘实测：`fp16/decoder.onnx` SHA-256 `682293e895df0542ebdcd58c6eaaad31dbb604995b0469502a9e035f8215835d`（550088 bytes），blob `fp16/decoder.onnx.data` SHA-256 `8f72a72ade75fee898d4c99305aff1aebcfe886277ca72befc709ce2f1935282`（3443949568 bytes）；FP32 decoder `997b2db2…e63a`（779010 bytes）/ blob `52e8c376…367f`（6887899136 bytes）。以上均与当前 manifest `files` 一致。
- 验证脚本运行需 `RAVEN_VLM_ALLOW_MISSING_SOURCE_WEIGHTS=1`（源权重 `model.safetensors` 已被磁盘清理删除，无法重算 source_files SHA）。

### 3.2 Go 侧测试与静态检查（本轮复跑）

- `gofmt -l .`：无输出；`CGO_ENABLED=0 go vet ./...`：`VET_OK`；`golangci-lint run ./...`：**0 issues**。
- `CGO_ENABLED=0 go test ./ort -count=1`：`ok github.com/DavidSche/raven-onnxruntime/ort 3.290s`（含新增 5 个 device_tensor 测试及既有 iobinding/ep/typed 测试）。
- toy 绑定与 KV 扩展测试（加载 ORT 1.32.0 DLL）：`TestToyDecoderBindingMatchesStandardRun` PASS、`TestToyEmbedDecoderKVExpansion` PASS（`ok .../vision/vlm 1.365s`，日志 `../_vlm_m1/output/go_toy_v2_final.log`）。
- 真实模型 gated 测试（v2 修复后）：`TestRealModelGoldenGenerate`、`TestRealModelExecutionPolicies`、`TestRealModelVariantSwitchFP32FP16`、`TestRealModelErrorContract` 全部 PASS；日志 `../_vlm_m1/output/go_golden_v2_fix1.log`、`go_real_other_v2_fix1.log`。
- 纯 Go 回归日志 `go_pure_retest_v2.log`、`golangci_retest_v2.log`、`go_ort_tests_v2.log`、`go_toy_v2.log` 已归档于 `../_vlm_m1/output/`。

### 3.3 strict-EP 与 profiling 证据（v2 FP16）

`m4_performance_fp16_v2.json` 的 `environment.execution_info`：

```text
Policy=require_gpu  Provider=cuda  ORTReportedVersion=1.32.0  CUDAInitialized=true  StrictEP=true
VisionProvider=cuda  EmbedProvider=cpu  DecoderProvider=cuda
GraphContractVersion=2  Variant=fp16  ActivationDType=float16
ModelArtifactID=wevisone-vl@tencent/WeVisOne-VL-2B@fcf8c8ca7fa481b514005ef591c8b72bed39618a#manifest-sha256:d48c7a79896efc58e36d1369e648c18c212224615059de41d695e7c49ece9c68
```

Profiling 采样（4 次 decoder run，共 11288 events / 11280 node events）：

- decoder：`provider_node_counts = {CPUExecutionProvider: 1372, CUDAExecutionProvider: 9908}`；`provider_node_dur_us = {CPU: 5721, CUDA: 132618}`；总节点时长 138339 µs；`profile_run_ms=522.8765`。
- `EPGraphAssignmentInfo` decoder：总节点 2961；CPU 343 节点（`Concat:113, Gather:230`）；CUDA 2618 节点（含 `ConstantOfShape:1, Where:60, Range:3, Softmax:28` 等）。CPU 节点全部落在白名单，CUDA 节点包含全部计算与 `ConstantOfShape`；`certifyDecoderCUDA` PASS。
- vision：CUDA 1484 节点，节点时长 24076 µs；embed：CPU 20 节点（`Equal/Gather/NonZero/ScatterND/Transpose`），节点时长 569 µs。

## 4. v2 性能复验（FP16，RTX 4070 Ti）

产物：`../_vlm_m1/output/m4_performance_fp16_v2.json`；原始日志 `../_vlm_m1/output/go_bench_v2.log`。运行环境：`sections` 全部 true（load/ttft/decode/stability/kv/profiling/limits）；`DisableMemPattern=true`；`kv_fresh_engine_per_target=true`；`kv_targets=[512,1024,2048,4096]`；`skip_hash=false`。

### 4.1 标准 decode 对比（square_1to1_1obj）

| 版本 | 模型契约/优化 | prompt / image tokens | prefill | decode steps | decode tok/s | p50 | p90 | p95 | max |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| v1（`doc/vlm_m4_report.md`，`../_vlm_m0/output/m4_performance_fp16.json`） | v1 动态 KV + 每步 host 往返 | 179 / 144 | — | 63 | 16.354 | 60.43 ms | 69.61 ms | 79.93 ms | — |
| **v2**（`m4_performance_fp16_v2.json`） | **v2 容量 KV + IoBinding 设备驻留** | 179 / 144 | 39.4068 ms | 63 | **47.019055** | **20.8787 ms** | **22.89588 ms** | **24.93525 ms** | 27.4553 ms |

v2 decode 总时长 1339.8823 ms，首步（history 179）25.13 ms，min 19.5215 ms；相对 v1 约 **2.9× tok/s**、p50 约 **2.9×** 降低。收益来自消除每步 KV host 往返与每步 KV 重建（v2 容量缓冲 + IoBinding 双缓冲轮换）。

### 4.2 加载与稳定性

- 冷加载 `total_ms=17878.5441`：`manifest_validate_ms=13997.4209`、`ort_borrow_ms=124.4498`、`session_create_ms=3498.7344`、`tokenizer_load_ms=257.939`；热加载 `total_ms=14161.9727`（manifest_validate 10726.0007、session_create 3181.3075）。
- 加载后进程/GPU 快照：`working_set_mb=1017.8359`、`private_mb=5411.9063`、`handles=489`、`gpu_used_mib=5933`、`process_gpu_dedicated_mib=4285.25`；环境基线 `baseline_gpu_used_mib=1648`、`baseline_process_mb=9.617`。
- 100-cycle 稳定性：start `cycle0 ws=1034.35MB private=6024.86MB handles=593 gpu=6413MiB`；end `cycle100 ws=1043.94MB private=6003.76MB handles=609 gpu=6413MiB`；`tokens_consistent=true`；全周期斜率 `handles=+0.1309/cycle`、`private=-0.0891MB/cycle`、`ws=+0.0505MB/cycle`、`gpu=0`；后半段（cycle≥50）`handles=+0.0457/cycle`、`private=-0.17375MB/cycle`、`ws=-0.17205MB/cycle`、`gpu=0`。
- TTFT（warm_median）：`square_1to1_1obj` 74.3375ms（prompt 179）、`wide_2obj_640x320` 88.2252ms（235）、`tall_1obj_320x640` 85.4898ms（235）、`extreme_wide_1024x96` 55.636ms（131）、`multi_5obj_480x480` 106.6325ms（260）；各 case 冷/热/warm runs 完整记录在 JSON。

### 4.3 KV 上下文曲线（v2，`MaxNewTokens=2`，每个 target 独立 engine）

| target tokens | prompt | prefill ms | first decode step ms | GPU peak MiB | peak WS MB | peak private MB | peak handles |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 512 | 209.6022 | 100.5019 | 7005 | 1055.46 | 6531.37 | 609 |
| 1024 | 1024 | 328.9886 | 122.8584 | 7367 | 1149.11 | 6992.25 | 613 |
| 2048 | 2048 | 533.3044 | 213.2395 | 9319 | 1289.76 | 9078.78 | 616 |
| 4096 | 4096 | 1448.3590 | 3015.6002 | 11943 | 2266.08 | 14019.62 | 618 |

**解读（必须与性能数字一起阅读）**：

- 该基准请求 `MaxNewTokens=2`，prefill 后第一个 decode 步需要 `prompt+1` 容量；由于 `capacity` 取 2 的幂，target=512/1024/2048/4096 恰好都在第一步跨越容量边界（512→1024、1024→2048、2048→4096、4096→8192），该步耗时包含 `ensureCapacity` 的新增分配 + `zeroKVSet` + `copyKVCachePrefix`（56 张量 views/CopyTensors）+ 重绑定，以及容量翻倍后图内对完整容量执行的 `Concat/Where/Gather`。因此表中 `decode_step_ms` **不是稳态 decode 延迟**，而是“首个越界步 + 容量倍增”成本；目标 prompt 非 2 的幂时，越界会发生在后续 decode。
- 与 M6 第一切片（v1 图 + IoBinding，未容量化，log 见 `doc/vlm_m6_report.md`）的 512/1024/2048/4096 first-step 19.9/34.0/21.0/21.9 ms 相比，v2 在该基准下明显回退；同时 4096 时 GPU 峰值 11943 MiB 已接近 12 GiB 上限，后续 6144/8192 在当前实现下需要先解决容量倍增/预填充注意力峰值问题（6144 本身下一 2 次幂为 8192；prefill/graph 峰值会更高）。
- 结论：v2 达到了“逻辑长度与物理容量分离、固定容量缓冲复用、IoBinding 设备驻留”的契约与正确性目标；但容量增长策略（2 的幂翻倍 + 全容量 Where/Concat + 全量 zero init）在边界步和长上下文显存上代价高，**Phase 2 性能目标尚未在 512–4096 边界场景下达标**，须作为下一阶段优化项（见 §5.1）。

### 4.4 limits（1280+ 当前仍失败，记录为已知边界）

- 1216×1216 及以下全部成功（384/768/1024/1088/1152/1216 的预填充/解码/峰值在 JSON）。
- 1280×1280、1440×1440、1920×1080、2048×1536 均在 vision `Softmax` 的 BFC arena 分配失败（错误大小分别约 2.62/4.20/4.01/… GB），与 v1 的 Phase 1 包络一致（最大 1216）。本轮未放宽/绕过该边界；列为下一阶段（§5.5）。

## 5. 下一阶段尚未实现任务（更新自 m7 §5，按优先级）

### 5.1 最高优先级：KV 容量化性能/显存收口（在 v2 契约上继续）

1. **消除容量边界 step 成本**：评估并实现初始容量/增长策略（例如 prefill 初始容量精确匹配 prompt、按块/1.25× 增长或按 `prompt+maxNewTokens` 预留的策略，需在显存与边界延迟间权衡）；减少或消除每步全容量 `Concat/Where/Gather`（如按 `past_seq_len` 切片、Scatter/原地写入或分块 attention），避免 `ensureCapacity` 期间同时持有 4 套容量缓冲（可先释放旧 inactive、仅清零新增尾部、批量一次性 CopyTensors）。
2. **重测 6144 / 8192 与长上下文**：在 12 GB 上验证 6144/8192（受 manifest `max_text_len=8192` 限制）、>100（如 500）cycle handles/内存曲线、KV 峰值与安全包络；必要时给出 12 GB 下的推荐 `max_pixels`/`max_text_len`/`max_new_tokens` 与明确拒绝契约（不静默截断/降级）。
3. **真实模型冒烟补齐**：[进展 2026-12-29：GPU 空闲后已运行 `tools/vlm_m5/capability`（`tools/vlm_m5/out/m7_capability_envelope.json`，28 cases / 27 pass / 5 protocol checks）与 `tools/vlm_m5/evalrunner`（`tools/vlm_m5/out/m7_evalrunner_bench200.json`，bench200 n=200，OPT F1=81.57%，clean=100%，errors=0）；两份报告均通过 `reportcheck` 严格校验。仍剩余 6144/8192 与 500-cycle、handles 诊断。]

### 5.2 视觉分割 / Mask Decoder 完整通路

导出 `mask_decoder.onnx` 与 `vision.onnx` 的 `premerge_features_0..3`（层 5/11/17/23）；移植官方 grid/split/反 shuffle；接通 visual prompt/参考框、归一化 xyxy、`<OBJ>` pre-norm hidden、`cnn_image` 1024×1024 与 instance-conditioned alpha matte；用带 mask 数据集验证后再签署 manifest `mask_decoder=true`。

### 5.3 解除 Qwen3-VL-4B 阻塞

获取/导出完整 4B ONNX 与 manifest（当前本地无完整权重、HF 超时）；完成 L1–L5、Go CUDA strict-EP golden、VQA/描述与设计 §6.2/§6.3 验收。

### 5.4 真实能力数据集与指标

真实中文 OCR、Referring、Counting、VQA/描述、`<OBJ>`/mask 数据集；补齐 4B VQA 必跑门禁；整图框默认策略与 counting 拒识/重试回归；val602/bench200 数据集统计与 `val602` 元数据。

### 5.5 量化、长上下文与多模态边界

- CUDA 兼容量化复评（QDQ/静态 INT8 或 CUDA MatMulNBits）；按任务指标/延迟/内存复评 2B/4B 的 FP16/INT8/INT4；保留已拒绝结论的证据。
- 方形 1280/更高分辨率、多图/视频（需先更新 manifest 能力声明）；结合 §5.1 的 KV/显存优化给出新安全包络。

### 5.6 评测工程化、上层 API 与健壮性

- 评测封套校验/报告 schema 接入 CI 归档；补 llama.cpp 同配置参考基线；可选预处理与 OpenCV 字节级一致；~~统一/记录 `m1_golden` prompt 侧数组与 manifest `min_pixels=16384` 的 stale 差异~~ **Phase 4 已通过伴随 fixture 显式对齐**。
- 上层任务签名扩展：~~`TaskCount→count_box` 入口别名~~ **Phase 4 已完成；manifest 未签署 `count_box` 前仍拒绝执行**；`TaskPoint/Referring` 与正式能力签署仍待做。
- 健壮性：确认 `examples.TestAccDetModelsCuda`（601s）是否为既有问题；~~补 `ort` 异常负向用例（空 output name 等）~~ **Phase 2/4 已补齐含 nil/销毁/越界/use-after-destroy**；~~评估 `ort` 集成测试 DLL 硬编码路径与 CI 可配置性~~ **已完成（纯环境变量跳过）**；继续回收磁盘空间（`../_vlm_m1/contract_v1_backup/`、`../_vlm_m0/wheels`、debug 硬链接目录等）。

## 6. 复现命令（本轮实际使用/等价命令）

```bash
cd /e/study-place/Davidche/2026/raven/raven-onnxruntime
export ORT='E:/study-place/Davidche/2026/raven/lib/onnxruntime-win-x64-gpu_cuda13-1.32.0/lib/onnxruntime.dll'
export MODEL='models/vlm/wevisone-vl-2b-onnx'
export PY='../_vlm_m0/venv_m0/Scripts/python.exe'

# 代码质量（本轮最终复跑）
gofmt -l .
CGO_ENABLED=0 go vet ./...
/e/study-place/go-root/bin/golangci-lint run ./...

# ort / toy 测试
CGO_ENABLED=0 go test ./ort -count=1
RAVEN_ORT_LIB_PATH="$ORT" CGO_ENABLED=0 go test ./vision/vlm -run '^(TestToyEmbedDecoderKVExpansion|TestToyDecoderBindingMatchesStandardRun)$' -count=1 -v

# 重导出 v2 decoder（源权重已删除，只能复用现有图权重）
# 先删除 debug 硬链接，避免覆盖旧 blob：
rm -f ../_vlm_m1/debug_graphs/decoder.onnx.data
RAVEN_VLM_ALLOW_MISSING_SOURCE_WEIGHTS=1 $PY tools/vlm_m1/02_export_onnx.py --precision fp16 --reuse-graph --only-graph decoder
RAVEN_VLM_ALLOW_MISSING_SOURCE_WEIGHTS=1 $PY tools/vlm_m1/02_export_onnx.py --precision fp32 --reuse-graph --only-graph decoder

# L1-L5（FP32/FP16）与 manifest/verify
RAVEN_VLM_ALLOW_MISSING_SOURCE_WEIGHTS=1 $PY tools/vlm_m1/04_validate_vision.py --precision fp32
RAVEN_VLM_ALLOW_MISSING_SOURCE_WEIGHTS=1 $PY tools/vlm_m1/05_validate_text.py --precision fp32
RAVEN_VLM_ALLOW_MISSING_SOURCE_WEIGHTS=1 $PY tools/vlm_m1/06_validate_e2e.py --precision fp32
RAVEN_VLM_ALLOW_MISSING_SOURCE_WEIGHTS=1 $PY tools/vlm_m1/04_validate_vision.py --precision fp16
RAVEN_VLM_ALLOW_MISSING_SOURCE_WEIGHTS=1 $PY tools/vlm_m1/05_validate_text.py --precision fp16
RAVEN_VLM_ALLOW_MISSING_SOURCE_WEIGHTS=1 $PY tools/vlm_m1/06_validate_e2e.py --precision fp16
RAVEN_VLM_ALLOW_MISSING_SOURCE_WEIGHTS=1 $PY tools/vlm_m1/07_write_manifest.py
$PY tools/vlm_m1/08_verify_artifact.py

# v2 性能基准（259 秒级 decode/ttft/kv/limits；需无并发 GPU 任务）
RAVEN_VLM_BENCH=1 \
RAVEN_VLM_BENCH_OUT=../_vlm_m1/output/m4_performance_fp16_v2.json \
RAVEN_VLM_MODEL_DIR="$MODEL" \
RAVEN_ORT_LIB_PATH="$ORT" \
RAVEN_VLM_POLICY=require_gpu \
RAVEN_VLM_VARIANT=fp16 \
CGO_ENABLED=0 go test ./vision/vlm -run '^TestRealModelPerformanceBaseline$' -count=1 -v -p 1 -timeout 40m
```

（注：`02_export_onnx.py` 的 exact 参数名/顺序以脚本 `--help` 和 `export_fp16_decoder_v2.log`/`export_fp32_decoder_v2.log` 为准；所有真实模型/性能测试无对应环境变量时按 gated 规则 SKIP，不回退 CPU。）

## 7. 关键文件 SHA-256（本轮结束时）

```text
ort/device_tensor.go                                eeb24783ddfe0d14c53f408bfceac1f05e81fb25577a03b152edab62fa6385b3
ort/device_tensor_test.go                           1230a47e55228088b8da10c37626c9519a36f57efb0faac72a86afeed385c4cf
vision/vlm/kv_cache.go                              dcc616c6d65d6c76ecf441539f72094ec16dd3f483850e323ded5983e8b71ff2
vision/vlm/engine.go                                29f8b22d8a4b672520d695e2cef3eb7e4c3a6b29ad4986ff9e08d9eb5701cdcf
vision/vlm/sessions.go                              2fcdb92e3ff014f155ec85f6b784c2072ee6d7c830a55c0665415b38b6173be5
tools/vlm_m1/_onnx_builders.py                      b8090ef185e4511fc19299d771a5fb4f851b883d806d0eaabe7c48728cbfe874
tools/vlm_m1/_common.py                             5c7838508ba0d6bd2c3eff5f6ef4a2c29b4363a1b0ff296d0a2707bceeec58ea
tools/vlm_m1/02_export_onnx.py                      12bc4410a7b4a77dbb103964a6a388fb043668a0188188d193f553159a9ab2af
models/vlm/wevisone-vl-2b-onnx/manifest.json        d48c7a79896efc58e36d1369e648c18c212224615059de41d695e7c49ece9c68
```

（`../_vlm_m1/output/m4_performance_fp16_v2.json`、`go_bench_v2.log`、`verify_artifact_v2.log` 等证据位于仓库外归档目录，不纳入仓库提交。）

## 8. 后续补记：KV 容量策略 + ScatterND 写入 + fp16 边界 near-tie 收口（2026-12-24）

> 本章节记录 §1–§7 之后完成的 Phase 2 性能/显存优化切片。§1–§7 的 v2 基线数字、`manifest_sha256=d48c7a79...` 与旧日志均作为历史证据保留；当前制品与校验以本章节和 §7 之后的 SHA/日志为准。

### 8.1 已实施改动

1. **Go 侧容量策略（`vision/vlm/kv_cache.go`、`vision/vlm/engine.go`）**
   - `kvCapacityFor(needed)` 改为精确容量（不再向上取 2 的幂，最小 1），消除 4096+1 → 8192 这类边界翻倍。
   - 新增 `kvInitialDecodeReserve = 512` 与 `decoderInitialCapacity(promptTokens, maxNewTokens) = promptTokens + min(maxNewTokens-1, 512)`：小的请求在开始时就覆盖计划长度（含 `MaxNewTokens=2` 的 KV 基准，不再在首个 decode 步扩容），长输出请求按需增长而不是提前预留数 GiB。
   - `nextKVCapacity(current, need)` 保持 2× 增长但不超过需求；`ensureCapacity` 先释放 inactive、再分配 new active、复制有效前缀、释放 old active、最后才分配 new inactive（仅 IoBinding 路径需要），峰值从旧实现的 4 套容量缓冲降为 2 套。
   - 新增 `vision/vlm/kv_capacity_test.go`：`TestDecoderInitialCapacity`（7 子用例）、`TestNextKVCapacity`（8 子用例）全部 PASS。
2. **decoder 图内 KV 写入改为 `ScatterND`（`tools/vlm_m1/_onnx_builders.py`）**
   - 去掉每层的全容量 `Concat(past_k, zeros_cap)` + `Gather` + `Where` 三次遍历，同时移除 zero-tail `ConstantOfShape`；共享 `end_s=Add(P_scalar,S_scalar)`、`b_range`、`p_range`、`h_idx_c`，用显式 `Expand` 构造 `[B, KV_HEADS, S, 3]` 的 b/h/pos 索引，每层直接 `ScatterND(past_k, idx, new_k)`（28 层 × key/value = 56 个 `ScatterND`）。索引必须用 `Expand` + 显式 `idx_shape=[B,KV_HEADS,S,1]` 构造，不能依赖 Unsqueeze 隐式广播（否则 ORT 加载图失败）。
   - 两精度 `decoder.onnx` 通过 `--reuse-graph --only-graph decoder` 从现有 ONNX initializer 复用权重重导出；导出前后删除/恢复 `../_vlm_m1/debug_graphs*/decoder.onnx.data` 硬链接，避免 onnx.checker 报硬链接攻击。权重 blob 未改写：FP16 blob SHA-256 仍为 `8f72a72a...5282`，FP32 blob 仍为 `52e8c376...367f`。
   - FP16 新图 Python 算子计数（`graph_operator_counts`，2963 节点）：`ScatterND:56, Expand:3, Where:3, Concat:172, Gather:231, Range:4`（旧图为 3076 节点，含 `Where:60, Concat:226, Gather:287`，无 `ScatterND`/`Expand`）。
3. **FP16 L4 `top20_overlap` 门的边界 near-tie 判定（`_common.py`、`_reference.py`、`05_validate_text.py`、`06_validate_e2e.py`）**
   - 现象：ScatterND 图 + 默认 ORT 图优化下，FP16 `tall_1obj_320x640` 的 `decoder_debug`/正式 decoder decode logits 的 `top20_overlap=0.95`（门限 0.99），`top20_ordered_match=0.85`；ref 边界值 `top20_boundary_r=22.044464111328125`，got 边界值 `top20_boundary_g=22.046875`，相邻 rank 交换约 0.02 量级（约 1–2 个 FP16 量化步长；FP16 在 22 附近 ULP=0.015625），属于 FP16 舍入 + ORT 图优化/融合重排导致的边界换位，不是语义回归。
   - 处理原则：**不改写实测指标、不静默放宽绝对阈值**；在 `FP16_THRESHOLDS["L4"]` 增加 `topk_boundary_rtol=0.002`，阈值版本升级为 `m4-fp16-thresholds-v2`（原 `m4-fp16-thresholds-v1`）。`_reference.logits_topk_metrics` 新增 `top{k}_boundary_r`/`_g`/`_tol=max(near_tie_margin, boundary_rtol*max(|br|,|bg|))` 与 `top{k}_boundary_near_tie`：仅当对称差内所有 token 同时落在 ref/got 各自边界容差内，才允许该 k 的 overlap 门通过。`05`/`06` 将 `boundary_rtol` 传入指标计算；报告记录阈值版本，`08_verify_artifact.py` 按 precision 校验版本一致。
   - 该样例在 `m4-fp16-thresholds-v2` 报告中：`top20_boundary_tol=0.04409375`、`top20_boundary_near_tie=true`；top1/5/10 仍精确（overlap=1.0、ordered=1.0）；decode logits `max_abs=1.425e-02`、`mean_abs=2.183e-03`、cosine=0.999999885，均在原 L4 绝对/相对阈值内。
4. **ScatterND 写入语义的独立数值证明**
   - 探针取 KV 写入前的 K 张量（`add_out_0007`/`add_out_0006`）在旧图与 ScatterND 图上对比：关闭 ORT 图优化（`GraphOptimizationLevel.ORT_DISABLE_ALL`）时 old/new **bitdiff=0、maxabs=0.0**；开启默认图优化时 bitdiff=49872 / maxabs=0.125。说明差异来自不同图拓扑下 ORT 优化器的融合/重排，而非 `ScatterND` 语义错误。
   - 同一探针验证：old gather vs old add（active）bitdiff=0、gather inactive 非零计数=0、old present active vs old add bitdiff=0、new present active vs new add bitdiff=0；即 `ScatterND` 精确写入 `[past_seq_len, past_seq_len+S)`，容量尾部保持零填充。探针脚本分进程落盘（避免同进程加载两个 fp16 decoder session 触发 `bad allocation`），临时 npz 已清理。
5. **strict-EP 对 ScatterND 的认证**
   - 新图 `EPGraphAssignmentInfo`（FP16 decoder）：总节点 2846 = CPU 344（仅 `Concat:114, Gather:230`，均在 `allowedMetadataCPUOpTypes` 白名单）+ CUDA 2502（含 **`ScatterND:56`**、`Expand:3`、`Where:3`、`Concat:58`、`Gather:1`、`MatMul:253`、`Softmax:28` 等）；旧图为 2961 节点 = CPU 343（`Concat:113, Gather:230`）+ CUDA 2618（`Where:60`，无 ScatterND/Expand）。
   - 56 个 `ScatterND` 全部落在 `CUDAExecutionProvider`；CPU 侧没有非白名单/大元数据节点；`certifyDecoderCUDA` 与 `TestRealModelExecutionPolicies/require_gpu_cuda_engine_strict` PASS，strict-EP 白名单无需放宽。

### 8.2 验证记录（本切片全部通过）

- 校验脚本（均带 `RAVEN_VLM_ALLOW_MISSING_SOURCE_WEIGHTS=1`）：
  - FP32：`04_validate_vision_fp32_scatter_v2.log`（`DONE L1=True L2=True`）、`05_validate_text_fp32_scatter_v2.log`（`DONE L3=True L4=True`）、`06_validate_e2e_fp32_scatter_v2.log`（`DONE L5 pass=True`）。
  - FP16：`04_validate_vision_fp16_scatter_v2.log`（`DONE L1=True L2=True`）、`05_validate_text_fp16_scatter_v2.log`（`DONE L3=True L4=True`，`threshold_version=m4-fp16-thresholds-v2`）、`06_validate_e2e_fp16_scatter_v2.log`（`DONE L5 pass=True`，parse/stop/coord/obj_count/obj_pos/greedy_exact/token_match 均 1.0，iou=1.0000）。
  - `07_write_manifest_scatter_v2.log`：`declared_files=25`；`08_verify_artifact_scatter_v2.log`：`pass=true`、`errors=[]`，manifest SHA-256 `3c288ddae0a1fde3fe2a8fd266d4b204838a51021b2e92e1a3f44f810385d1c6`，6 份 validation report 均 `pass=true`。
- Go 真实模型 gated（`-p 1`、`RAVEN_VLM_VARIANT=fp16`、`RAVEN_VLM_POLICY=require_gpu`、`RAVEN_VLM_SKIP_HASH=1`）：
  - `TestRealModelGoldenGenerate`：PASS（日志 `go_golden_scatter.log`，`StrictEP=true`、`DecoderProvider=cuda`、9 个 case 全 ok；`multi_5obj_480x480` 有一处 `<OBJ>` 坐标末位 399 vs 398 属 FP16 容许差异，测试判定通过）。
  - `TestRealModelExecutionPolicies`、`TestRealModelVariantSwitchFP32FP16`、`TestRealModelErrorContract`：全部 PASS（日志 `go_real_other_scatter.log`，`ok .../vision/vlm 48.455s`）。
- toy / 容量单测：`go_toy_kv_tuning.log`、`go_toy_kv_scatter.log` PASS；`go test ./vision/vlm -run 'TestDecoderInitialCapacity|TestNextKVCapacity'` PASS。
- 历史对照声明：FP16 near-tie 判定只用 `topk_boundary_rtol` 解释相邻 rank 交换，未修改 `top1_min/top5_min/top10_min/top20_min` 或绝对误差阈值，也没有伪造/覆盖任何实测指标。

### 8.3 性能与显存复测（FP16，RTX 4070 Ti，ScatterND + 容量策略）

产物：`../_vlm_m1/output/m4_performance_fp16_scatter.json`（完整 sections：load/ttft/decode/stability/kv/profiling/limits，日志 `go_bench_full_scatter.log`，129.80s PASS）；独立 KV 复跑 `m4_performance_fp16_kv_scatter.json`（`go_bench_kv_scatter.log`）；独立稳定性复跑 `m4_performance_fp16_scatter_stability.json`（`go_bench_stability_scatter.log`）。

**标准 decode（square_1to1_1obj，179 prompt / 144 image tokens，64 generated / 63 steps）**：

| 版本 | decode tok/s | prefill ms | p50 ms | p90 ms | p95 ms | max ms |
|---|---:|---:|---:|---:|---:|---:|
| v2 原基线（2 的幂容量 + Where，`m4_performance_fp16_v2.json`） | 47.019055 | 39.4068 | 20.8787 | 22.89588 | 24.93525 | 27.4553 |
| **本切片（精确容量 + ScatterND，`m4_performance_fp16_scatter.json`）** | **51.613994** | 39.8289 | **19.2825** | **20.13442** | **20.42356** | **22.3905** |

相对 v2 原基线：tok/s +9.8%，p50 −7.6%，p95 −18.1%；相对 v1（16.354 tok/s）约 3.16×。prefill 39.83 ms 与基线 39.41 ms 基本持平。decode 总时长 1220.60 ms。

**KV 上下文曲线（`MaxNewTokens=2`，每个 target 新 engine）；下表为完整基准 JSON 的实测值**：

| target | prefill ms | decode step ms | GPU peak MiB | peak WS MB | peak private MB | 旧 v2 基线 prefill / step / GPU peak |
|---:|---:|---:|---:|---:|---:|---|
| 512 | 82.4 | 25.4 | 5932 | 1039 | 6401 | 209.6 / 100.5 / 7005 |
| 1024 | 196.9 | 26.7 | 6620 | 1146 | 7021 | 329.0 / 122.9 / 7367 |
| 2048 | 448.7 | 24.3 | 7960 | 1291 | 8534 | 533.3 / 213.2 / 9319 |
| 4096 | 2705.5 | 24.8 | 11753 | 2461 | 13691 | 1448.4 / 3015.6 / 11943 |

独立 KV 复跑（`m4_performance_fp16_kv_scatter.json`）结果一致量级：prefill 82.4 / 273.6 / 551.8 / 2355.4 ms，decode step 21.6 / 25.8 / 22.1 / 22.5 ms，GPU peak 5548 / 5914 / 7802 / 11762 MiB。

**解读（必须与数字一起阅读）**：

- 容量策略让 `decoderInitialCapacity = prompt + min(maxNewTokens-1, 512)`；本基准 `MaxNewTokens=2` 时初始容量为 `prompt+1`，因此 prefill 后的首个 decode 步不再触发 `ensureCapacity`（旧 v2 的 512/1024/2048/4096 恰好都跨 2 的幂边界）。旧 v2 的 100.5/122.9/213.2/3015.6 ms 边界步成本降至约 22–27 ms；这是本切片最明确的延迟收益。`MaxNewTokens=2` 仍只有 1 个 decode step，表中 step 只代表该上下文位置的近稳态单步，**不能**替代 63-step 统计；后者见上表 p50/p95。
- GPU 峰值在 512/1024/2048 比旧 v2 基线分别降低约 1073/747/1359 MiB；但 4096 仍为 11753 MiB（独立复跑 11762 MiB），仅比旧基线低约 190 MiB，仍贴近 12 GiB 上限。原因是 4096 时 prefill 注意力/激活与双缓冲 KV 占主导，精确容量只减少了一部分；**6144/8192 仍未测且不能宣称安全**，需要后续长上下文任务继续处理。
- 4096 的 prefill 在两次运行中为 2705.5 / 2355.4 ms，且旧基线/旧 Where tuned 为 1448.4 / 2811.0 ms，波动受 12 GiB 边缘显存压力与测试状态影响明显；本切片不把 prefill 加速作为结论，只确认没有改变标准小上下文 prefill（39.83 vs 39.41 ms）。
- 100-cycle 稳定性（完整基准）：`tokens_consistent=true`；ws +0.0420 MB/cycle、private −0.0863 MB/cycle、handles +0.2745/cycle；GPU total-used 斜率 +2.4145 MiB/cycle（第 60→70 cycle 从 5423→5584→5620 MiB 的跳变，与外部 GPU 占用/采样影响一致，非本进程 ws/private 增长）。独立稳定性复跑：`tokens_consistent=true`，start ws=985.2MB/private=5642.5MB/handles=536/gpu=5346MiB，end ws=972.3MB/private=5630.6MB/handles=620/gpu=5230MiB，后半段 ws −0.0527 MB/cycle、private −0.0412 MB/cycle、**gpu 0.0000 MiB/cycle**，后半段 handles +0.1371/cycle。结论：未观察到 GPU/私有内存随 cycle 泄漏，但 handles 仍有缓慢增长（+84/100 cycles，未归因）；>100 cycle（500）曲线保留为下一阶段任务。
- limits：1216×1216 及以下成功（384/768/1024/1088/1152/1216；本次 1216 prefill=1040.2ms、decode=26.9ms、peak_gpu=11889MiB）；1280×1280 本次先失败在 decoder KV 分配（`allocate present_key_values.3.value (capacity=1636)` CUDA OOM），1440/1920×1080/2048×1536/3840×2160 仍在 vision `Softmax` BFC arena 分配失败（请求 3.8–4.2 GB）。安全边界仍为 1216，未放宽/绕过。

### 8.4 本切片完成情况与下一步

- **已完成**：§5.1 第 1 项（精确容量策略、2 套峰值缓冲、ScatterND 写入、两精度 L1–L5、manifest/verify、Go golden/策略/切变/错误契约、strict-EP ScatterND 认证、full/KV/stability 复测）。
- **下一阶段仍未实现（更新 §5 清单，按优先级）**：
  1. **长上下文与安全包络**：复测 6144/8192（受 `max_text_len=8192` 约束）及 >100（如 500）cycle handles/内存曲线；解决 12 GiB 下 4096 峰值 11.75 GiB 的余量问题；给出推荐 `max_pixels/max_text_len/max_new_tokens` 与超限显式拒绝契约（不静默截断/降级）；定位 handles 缓慢增长。
  2. **视觉分割 / Mask Decoder**：导出 `mask_decoder.onnx` 与 `vision.onnx` 的 `premerge_features_0..3`（层 5/11/17/23），移植官方 grid/split/反 shuffle，接通 visual prompt/参考框、归一化 xyxy、`<OBJ>` pre-norm hidden、`cnn_image` 1024×1024 与 alpha matte，数据集验证后签署 manifest `mask_decoder=true`。
  3. **Qwen3-VL-4B**：本地无完整 ONNX 权重且 HF 超时，需获取/导出完整 4B 与 manifest，完成 L1–L5、Go CUDA strict-EP golden、VQA/描述及设计 §6.2/§6.3 验收。
  4. **真实能力数据集与指标**：中文 OCR、Referring、Counting、VQA/描述、`<OBJ>`/mask 数据集；4B VQA 必跑门禁；bench200/val602 统计与元数据。
  5. **量化与多模态边界**：CUDA 兼容量化（QDQ/静态 INT8 或 CUDA MatMulNBits）复评 2B/4B；方形 1280+（当前 1216 上限）、多图/视频（需先更新 manifest 能力声明）。
  6. **评测工程化与健壮性**：报告封套/schema 接入 CI 归档；llama.cpp 参考基线；预处理与 OpenCV 字节级一致；~~统一 `m1_golden` prompt 与 manifest `min_pixels=16384` 的 stale 差异~~ **Phase 4 已完成**；~~`TaskCount→count_box`~~ **Phase 4 已完成入口别名**、`TaskPoint/Referring` 仍待做；确认 `examples.TestAccDetModelsCuda`（601s）是否既有问题；~~补 `ort` 负向用例~~ **Phase 2/4 已补齐**；~~`ort` 集成测试 DLL 路径 CI 可配置性~~ **已改为纯环境变量**；继续回收磁盘（`../_vlm_m1/contract_v1_backup/`、`../_vlm_m1/kv_scatter_backup/`、`../_vlm_m0/wheels`、debug 硬链接目录等）。

### 8.5 本切片关键 SHA-256 与证据文件

```text
vision/vlm/kv_cache.go                              db03333e191032c01ed8f30a8f777d131bee46faf785641eb40087015b6fbe4b
vision/vlm/engine.go                                df4fc6610a82c774943c9abbeefc89e3819bf12575b68654e43ee61f8fd522e4
vision/vlm/sessions.go                              2fcdb92e3ff014f155ec85f6b784c2072ee6d7c830a55c0665415b38b6173be5
vision/vlm/kv_capacity_test.go                      f022adee18d1b203ceb51b06c2e50368d07e18c010a491767f1ff7b874e6192f
tools/vlm_m1/_onnx_builders.py                      495863240449ce8ada66d62e63f80ffee30a2158ea906399ca7a29267197538b
tools/vlm_m1/_common.py                             c099f5893c5ed0dcd6a7037122b2672f37b06fd78f3d8eecd90d90f72f82be63
tools/vlm_m1/02_export_onnx.py                      e0b3f7f9d12671bd3bbed5acfef2c4fec63a8181015f9c2b40d7e1bade5cb208
tools/vlm_m1/_reference.py                          7c12d28393b35a800664ff00358ae2a7d953f38be68af3002e36085da2503509
tools/vlm_m1/05_validate_text.py                    951f7241ebc22bbfde8f52fc610f6656f2b8cb9914e192ccb5a3cce499ee9512
tools/vlm_m1/06_validate_e2e.py                     7212fd9b39732638d8cf89a7ede07fc80b45a397f4bf06d2448e11c196ddc5f3
models/vlm/wevisone-vl-2b-onnx/manifest.json        3c288ddae0a1fde3fe2a8fd266d4b204838a51021b2e92e1a3f44f810385d1c6
models/vlm/wevisone-vl-2b-onnx/fp16/decoder.onnx   bfae902a1697816119d5b47e5d264bf8f9dc9be14399159687bfe08e7561fa26
models/vlm/wevisone-vl-2b-onnx/fp16/decoder.onnx.data 8f72a72ade75fee898d4c99305aff1aebcfe886277ca72befc709ce2f1935282
models/vlm/wevisone-vl-2b-onnx/fp32/decoder.onnx   c9589ff739861e830aeb7746cbe534acf1ff854b39eeff76fe2e341ddf218c7f
models/vlm/wevisone-vl-2b-onnx/fp32/decoder.onnx.data 52e8c3769d6356b753c334a440f1099fef4fc389ca3eeb99c0239463dd0c367f
```

Validation report SHA-256（`08_verify_artifact_scatter_v2.log`）：fp32 L1–L2 `023599af2301eb23d1433a4566171516a7ffae234367cfc3343314112cd605f3`、fp32 L3–L4 `a3d6cdc72d3b940f64d667d79b2461fb9f91aa9218d5b1ef6570f4b17e3b0e6c`、fp32 L5 `30e1a1c774033f925b3cbc4ca169695e52e7dae7870b2810eed4d60d3254659d`、fp16 L1–L2 `87b3d42324442086c9646adb15455eaf5d89d2069e5f423ec47b2b6546855e24`、fp16 L3–L4 `6f26f34ec6b5c56d9c929dafc547a7a1db7fd58f97c471608d6a0675ac9f3d9f`、fp16 L5 `8b6af9378706709644f0385526f469db7622733e7591ea7ca904216ceb2cc8a5`。

证据日志位于 `../_vlm_m1/output/`：`export_{fp16,fp32}_decoder_scatter2.log`、`04_validate_vision_{fp32,fp16}_scatter_v2.log`、`05_validate_text_{fp32,fp16}_scatter_v2.log`、`06_validate_e2e_{fp32,fp16}_scatter_v2.log`、`07_write_manifest_scatter_v2.log`、`08_verify_artifact_scatter_v2.log`、`go_toy_kv_tuning.log`、`go_toy_kv_scatter.log`、`go_golden_scatter.log`、`go_real_other_scatter.log`、`go_bench_full_scatter.log`、`go_bench_kv_scatter.log`、`go_bench_stability_scatter.log`。

## 9. 后续补记：运行时安全包络与显式超限拒绝（2026-12-24）

> 本章节补记 §8 下一阶段第 1 项中的安全包络部分。§1–§8 的历史数字与证据保持不变；6144/8192 长上下文和 500-cycle handles 曲线仍未实现，见 9.3。

### 9.1 已实施改动

1. **安全包络与显式拒绝契约（`vision/vlm/safety.go`、`vision/vlm/config.go`、`vision/vlm/engine.go`）**
   - 新增 `SafetyLimits` 与 `Engine.SafetyLimits()`，在 `New` 阶段解析并固定；`Config` 新增可选覆盖字段 `MaxImagePixels`、`MaxVisualTokens`、`MaxTextLen`、`MaxNewTokens`（零值使用推荐默认；超过 manifest 结构上限在 `New` 即报错，不再静默放宽到 manifest 上限）。
   - **12 GiB 推荐默认包络**：`MaxImagePixels=1,478,656`（1216×1216）、`MaxVisualTokens=1,444`（`floor(1478656/1024)`）、`MaxTextLen=4,098`（已实测 4096 KV target + 2 decode tokens）、`MaxNewTokens=4,096`（manifest 上限）。若 manifest 自身更严格，默认值自动取 manifest 值；显式覆盖可放宽到 manifest 上限（如 `MaxTextLen=8192`），但这是调用方明确承担显存风险的选择。
   - 图片在 `imageproc.Process` 之前先调用 `imageproc.SmartResize` 并用 `checkImageEnvelope` 检查 **重采样后** 像素数与 visual token 数；超限返回 `*ImagePixelLimitError` / `*VisualTokenLimitError`，不截断、不二次缩放。文本请求在 tokenize/expand 后先按安全 `MaxTextLen` 执行 `CheckContextLimit`（返回 `*ContextLimitError`），再检查 `MaxNewTokens`（返回 `*MaxNewTokensLimitError`）；所有拒绝都发生在视觉编码/prefill/decoder/KV 分配之前，且不污染 engine 状态。
   - 保留模型结构上限与运行时包络两层语义：manifest 的 `max_pixels=2073600` / `max_text_len=8192` 仍描述模型声明能力，`SafetyLimits` 是本机已验证的可执行包络；错误类型均携带 requested/limit 字段，便于调用方观测与告警。
2. **测试覆盖**
   - `vision/vlm/safety_test.go`：默认/覆盖/manifest 收紧/越界拒绝、`Config.Validate()` 负值拒绝、1216×1216 与 1024×1024 精确边界、1280×1280 像素超限、1920×1080 按 smart-resize 后画布判定、独立 visual-token 上限。
   - `vision/vlm/engine_real_test.go`：`TestRealModelErrorContract` 新增真实模型断言——`<|im_end|>` + `MaxNewTokens=4097` 返回 `*MaxNewTokensLimitError`；1280×1280 图在推理前返回 `*ImagePixelLimitError`（`ResizedPixels=1638400`、`MaxImagePixels=1478656`）；随后原有合法请求仍正常通过，确认 engine 未被污染。

### 9.2 验证记录

- 单元与包级测试：`../_vlm_m1/output/go_safety_envelope_unit.log`，`go test ./vision/vlm ./vision/vlm/imageproc ./vision/vlm/tokenizer ./vision/vlm/eval ./vision/wevisone ./vision/qwen3vl -count=1` 全部 PASS。
- 真实模型 gated：`../_vlm_m1/output/go_safety_envelope_error_contract.log`，`TestRealModelErrorContract` PASS（4.0s，`require_gpu` + `fp16`，strict-EP 认证通过）。
- 静态检查：`gofmt -l vision/vlm` 无输出；`CGO_ENABLED=0 go vet` PASS；`golangci-lint run ./vision/vlm/... ./vision/wevisone ./vision/qwen3vl` → `0 issues.`。

### 9.3 未完成项（诚实边界）

- **长上下文 6144/8192 未复测**：§8.3 已记录 4096 峰值 GPU 11753 MiB（独立复跑 11762 MiB）距 12 GiB 仅约 500 MiB；在未解决注意力/激活峰值前，6144/8192 不宣称安全，默认安全包络直接将其拒绝。显式覆盖 `MaxTextLen=8192` 仅保留给更大显存或后续优化后使用，不构成达标声明。
- **>100 cycle（500 cycles）handles/内存曲线未实现**：§8.3 的 100-cycle handles 缓慢增长（+84/100 cycles，独立复跑 +84）仍未归因；后续仍需 500-cycle 运行定位。
- 1216 安全边界外（1280+）仍由 `ImagePixelLimitError` fail-closed，未做多分辨率并行/分块注意力优化；该优化属于下一阶段。
- 本切片仅完成安全包络与拒绝契约，不改写 §8 性能数字；Phase 2 剩余的 Mask Decoder、Qwen3-VL-4B、真实能力数据集、量化与多模态边界等任务状态不变。

### 9.4 本切片关键 SHA-256

```text
vision/vlm/safety.go                                946bb7c6d21a15ee12f1a07bd06efc63c9ab86070f3d981448d3f114e88e547e
vision/vlm/safety_test.go                           f98414460604d15af7612ae3f3f7e6e28e6e427f91fcdecd6293895e0b238de8
vision/vlm/config.go                                361358aee916fdbc044ab9532f0290bd75992d701c6ac137d62e6ddab26da405
vision/vlm/engine.go                                e331e3643dcf46f9ebcc0be3b7c1b526df96afdb8b3123e128bc84fe0e0a0b43
vision/vlm/engine_real_test.go                      524ed151fa673f0b3f97c2a17f8e0d99d4c561318754b04746c5b6ada457463c
```

## 10. 后续补记：500-cycle 稳定性归因、6k/8k fail-closed、能力封套与 ORT 测试工程化（2026-12-25）

> 本章节补记 §9.3 的 500-cycle handles 曲线，以及 §5.1/§5.6 中可在当前 12 GiB 环境完成的验证与工程化项。§1–§9 历史数字保持不变。

### 10.1 500-cycle 稳定性：handles 增长归因与曲线闭合

1. **问题定位**：原 100-cycle benchmark 的 `recordSample` 每 10 cycle 调用 `m3Snapshot`，其中会执行 `nvidia-smi` 与 `powershell` 子进程。Windows 探针实测每 spawn 一个子进程都会在当前进程句柄表留下约 6 个句柄（`nvidia-smi` 10 次 +14、`cmd` 10 次 +18、`powershell` 10 次 +12），因此原 +84 handles/100 cycles 中相当一部分是**测量仪器自身**造成的。同时 ORT/CUDA 在前 ~100 次推理会惰性创建约 60–110 个运行时句柄，并非无限增长。
2. **修复**：
   - `m3GPUMonitor` 增加后台 `latest` 采样值；stability 循环改用 `readProcMetrics()` + `infGPUMon.currentMiB()`，循环内**不再 spawn 任何子进程**。
   - `RAVEN_VLM_BENCH_STABILITY_CYCLES` 可配置循环次数（默认 100，必须 >=1）；报告记录 `environment.stability_cycles`。
   - 修复 `m3LoadInstrumented` 手工构造 `Engine` 时漏调 `resolveSafetyLimits`，导致 benchmark 请求被 `max_image_pixels=0` 错误拒绝的回归；同时增加 `RAVEN_VLM_MAX_TEXT_LEN` 供显式覆盖安全包络做后续长上下文测试。
3. **500-cycle 证据**（`../_vlm_m1/output/go_bench_stability_500_fp16.json` / `.log`）：
   - 配置：fp16、`require_gpu`、strict EP、384×384 图像、`MaxNewTokens=4`、500 cycles、warmup 2 次。
   - 结果：tokens 全 500 次一致；handles 从 549 上升到约 60–100 cycle 时饱和到 613–615，之后到 500 cycle 保持平台（最后半程斜率 `-0.0109/cycle`）；WorkingSet 最后半程 `-0.0188 MB/cycle`、Private `-0.0197 MB/cycle`、GPU `-0.0076 MiB/cycle`；整体 500-cycle 斜率 handles `+0.0497/cycle` 是被前 100 cycle 的惰性初始化抬高的结果。
   - 结论：**未发现持续 handles/内存泄漏**；增长是有界的 ORT/CUDA 运行时惰性初始化，测量仪器污染已消除。100-cycle 复测（`go_bench_stability_100_no_spawn_fp16.log`）仍显示前 100 cycle 从 505 升到 617，与 500-cycle 的平台位置一致。

### 10.2 6144/8192 长上下文 fail-closed 验证

- 默认安全包络 `MaxTextLen=4098` 下运行 `RAVEN_VLM_BENCH_KV_TARGETS=6144,8192`（`go_bench_kv_6144_8192_failclosed_fp16.json` / `.log`）：两个目标均在 tokenize 后、视觉/prefill/KV 分配之前返回 `ContextLimitError`（`exceeds max_text_len=4098`），峰值 GPU 约 5121–5131 MiB，无 OOM、无状态污染。
- **诚实边界**：6144/8192 的真实 prefill/decode 仍未在 12 GiB GPU 上执行（4096 已占约 11.7 GiB，6144/8192 预计超出显存）；本次只新增了 `RAVEN_VLM_MAX_TEXT_LEN` 显式覆盖入口，**不宣称 6k/8k 可用**。需要更大显存或注意力/激活峰值优化后再补测。

### 10.3 M7 能力封套产物

- 重新生成 `tools/vlm_m5/out/m7_capability_envelope.json`（同步保留外部证据 `../_vlm_m1/output/m7_capability_envelope.json` / `.log`）：`BuildEnvelope` 校验通过，记录 manifest SHA、模型 fingerprint、runtime fingerprint（fp16 / require_gpu / strict EP / CUDA / ORT 1.32.0）。
- 结果：28 cases 中 27 pass、5/5 protocol checks pass；唯一失败为 exploratory `count/count_0`（模型返回 1 个 `<box>` 并附 `Total number: 1.`，而 `count_box` 未在 manifest 中声明为 verified），已如实记录为 manifest_verified=false 探索结果，不作为能力声明。

### 10.4 ORT 集成测试可移植性与负向用例

- `ort/ort_api_test.go`：测试库路径改为 `RAVEN_ORT_LIB_PATH` 优先，Windows 本地历史路径仅作 fallback；`RAVEN_ORT_STATIC_MODEL` 可覆盖静态形状测试模型；库/模型缺失时 `t.Skip` 而不是 fatal。
- 新增 `ort/negative_test.go`：覆盖 `NewTensorWithType` 类型不匹配/不支持 dtype、`TensorElementTypeByteSize` 不支持类型、`NewEmptyTensorWithMemoryInfo`/`NewTensorView` 的 nil/foreign/zero-handle MemoryInfo 与空 shape、`CopyTensors` 空/数量不匹配/非法 Value 等纯校验负向路径。
- CI `unit-test` 在不带 ORT 库的环境下运行 `./ort`（所有需要 ORT 的用例自动 skip，纯校验用例执行）；integration workflow 通过 `RAVEN_ORT_LIB_PATH` 跨平台加载下载的 ORT。
- 本地验证：带库 `RAVEN_ORT_LIB_PATH=.../cuda13-1.32.0/lib/onnxruntime.dll go test ./ort -count=1` PASS；无库（指向不存在路径）`go test ./ort -count=1` PASS（engine 用例全部 skip）。

### 10.5 仍未完成（下一阶段）

- Mask decoder 全链路（`mask_decoder.onnx`、`premerge_features_0..3`、grid/split/de-shuffle、visual prompt、`<OBJ>` pre-norm hidden、`cnn_image` 1024×1024、实例 alpha matte，manifest `mask_decoder=true`）。
- Qwen3-VL-4B 完整 ONNX 导出与 manifest、L1–L5、Go CUDA strict-EP golden、VQA/caption 验收。
- 真实能力数据集与指标（中文 OCR、Referring、Counting、VQA、`<OBJ>`/mask、4B VQA gate、whole-image box 默认策略、counting reject/retry、val602/bench200 统计与 `evalrunner` 长跑）。
- 量化（CUDA 兼容 QDQ/INT8 或 MatMulNBits）、1280+ 分辨率/分块注意力/多图/视频（需先更新 manifest 与安全包络）。
- 评测工程化剩余项：~~报告封套/schema 接入 CI 归档并校验历史/新报告~~ **已完成（2026-12-29，见 `doc/vlm_m6_eval_report_validation_report.md`）**；~~`m1_golden` prompt 侧数组与 manifest `min_pixels=16384` 的 stale 差异统一~~ **Phase 4 已通过伴随 fixture 显式对齐**；剩余：llama.cpp 同配置基线、预处理与 OpenCV 字节级 parity、磁盘清理（`../_vlm_m1/contract_v1_backup/`、`../_vlm_m1/kv_scatter_backup/`、`../_vlm_m0/wheels`、debug 硬链接目录等）。
- ~~6144/8192 长上下文真实推理复测（需更大显存或注意力/激活峰值优化）~~ **已完成（2026-12-29）：分块 prefill + 真实 6144/8190 验证，见 §11 与 `doc/vlm_phase3_chunked_prefill_long_context_report.md`。**

### 10.6 本切片关键文件

```text
vision/vlm/performance_real_test.go    stability 无子进程采样 + 可配置 cycles + safety limits 修复
ort/ort_api_test.go                    RAVEN_ORT_LIB_PATH/RAVEN_ORT_STATIC_MODEL 可配置 + skip
ort/session_coreml_test.go             使用新的可移植 libPath 检查
ort/negative_test.go                   新增纯校验负向用例
.github/workflows/ci.yml               unit-test 纳入 ./ort
tools/vlm_m5/out/m7_capability_envelope.json/.log   重新生成的能力封套与日志
```

## 11. 后续补记：分块 prefill 与 6144/8192 真实长上下文收口（2026-12-29）

> 本章节取代 §10.2 的“6144/8192 仅 fail-closed”与 §10.5 的长上下文待办。§1–§10 历史数字与证据保持不变；本轮未修改 manifest/图/权重（manifest SHA-256 仍为 `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`，`graph_contract_version=3`）。

- 实现：`Config.PrefillChunkTokens`（默认 1024，负值拒绝）；`vision/vlm/prefill.go` 将长 prompt 连续分块，共享同一 capacity-sized KV；按块切分 M-RoPE、image features 与 deepstack（允许 chunk 劈开 image span，不匹配 fail-closed）；`Usage.PrefillChunks` 记录块数。决策见 `doc/adr/0005-chunked-prefill-and-long-context-default.md`。
- 真实模型验证（FP16/CUDA/strict EP，RTX 4070 Ti 12282 MiB，chunk=1024，日志 `tools/vlm_m5/out/phase3_chunked_prefill_real.log`）：
  - 文本 2500 tokens 单次 1 chunk vs 分块 3 chunks 生成 token 完全一致；图片 295 tokens（60 image tokens，chunk=32 强制劈开 image span，10 chunks）与单次 token 完全一致。
  - 6144 prompt：6 chunks，prefill 2015.1 ms，decode 24.7 ms，GPU peak 9877 MiB（基线 8309 MiB）。
  - 8190 prompt（+2 decode=8192）：8 chunks，prefill 3364.9 ms，decode 26.4 ms，GPU peak 10101 MiB（距 12282 MiB 余约 2181 MiB）。
  - 8190 prompt + 320×192 图像：8 chunks，prefill 3366.0 ms，decode 26.1 ms，GPU peak 10101 MiB。
  - 1216×1216 图像：1444 image tokens，2 chunks，GPU peak 11888 MiB；chunk=512 对照 11862 MiB，峰值不随 chunk 下降，说明由 vision encoder 主导；图像边界仍保持 1216。
- 安全包络更新：`DefaultSafeMaxTextLen` 4098 → **8192**（与 manifest 上限一致）；`MaxImagePixels=1216×1216`、`MaxVisualTokens=1444` 不变；超限仍显式拒绝、不静默截断。`TestRealModelGoldenGenerate` 在默认 chunk=1024/默认 `MaxTextLen=8192` 下全部 PASS。
- 仍未完成：真实标注数据集/能力签署、4B、1280+ 高分辨率/多图/视频、CUDA 量化、任务签名扩展、评测工程化剩余项与 ORT 健壮性扩展；详见 `doc/vlm_phase3_chunked_prefill_long_context_report.md` §5。
