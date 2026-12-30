# M3 实施报告（Go Runtime / KV Cache / Decoder，FP32 端到端）

- 日期：2026-12-23
- 基线提交：`git_head = 1aecd455a73625dccdafd29349e153011c651c19`（工作树为 dirty：本轮之前已存在与 VLM 无关的未提交改动；本报告只记录 M3 相关文件与证据）
- 机器工具链：`go1.26.2 windows/amd64`，`CGO_ENABLED=0`，24 逻辑 CPU；GPU：NVIDIA GeForce RTX 4070 Ti，12282 MiB，驱动 621.47；ONNX Runtime 1.32.0
- 设计依据：`doc/vlm_inference_design.md` §4、§5、§6、§7 M3；模型产物：`models/vlm/wevisone-vl-2b-onnx/`（separate-embedding 三图，FP32）
- 产物 manifest SHA-256：`b7d337799e7a0af5c3ca89435d43043a956aeb3c43483b07df14d053215ed57f`（`eps_verified = ["cpu","cuda"]`，`08_verify_artifact.py` 复核 `pass=true`）

## 1. 结论

**M3（Go Runtime + KV Cache + Decoder，FP32 端到端）通过。**

- 三个 ONNX 子图（`vision.onnx` / `embed_tokens.onnx` / `decoder.onnx`）通过 Go 运行时完成端到端 prefill + decode；共享 `*ort.Engine` 借用而非二次创建或销毁。
- 真实模型 gated E2E：`TestRealModelGoldenGenerate` 12 个子测试全 PASS（9 个生成 case、2 个取消 case、`obj_capture_square` 的 pre-norm hidden 对拍），最终一致性日志 `m3_require_gpu_all10_final.log`（21.88s，当前 manifest `b7d337…`）。
- 执行策略：`require_gpu` / `auto` / `cpu_only` 全部按契约工作；`require_gpu` 缺 CUDA 时 fail-closed 不回退，`auto` 回退时 `FallbackReason` 非空，`cpu_only` 不加载 CUDA EP；`TestRealModelExecutionPolicies` 4 个子测试全 PASS（65.76s，完整哈希校验，`m3_policies_full.log`）。
- 生命周期/并发：`Destroy()` 幂等且可返回释放错误；销毁后 `Generate` 返回 `ErrEngineDestroyed`；一个 Engine 内 `Generate` 用互斥锁串行化（8 goroutine 并发测试通过）。
- 性能基线（RTX 4070 Ti / CUDA / FP32 / `NumThreads=1` / `DisableMemPattern=true` / `EmbedOnGPU=false`，日志 `m3_performance.json` SHA `721b0dd1…`）：
  - Load cold 9616.7 ms / hot 9465.2 ms；manifest 全文件 SHA 校验约 5.9 s（~61%），sessions 3.35 s（~35%），tokenizer 0.24–0.28 s。
  - TTFT warm（按分辨率）80.7–145.5 ms，prefill 执行占 >95%；square cold first 334.21 ms（预热后 96.00 ms）。
  - Decode（正方形 1 目标，63 step）17.00 tok/s，step p50 58.79 ms / p90 62.99 / p95 63.86 / max 70.22 ms；KV 第一步延迟随上下文 512→1024→2048 为 83.3→145.2→448.2 ms，4096 在 12 GB GPU 上 OOM（见 §4.4）。
  - 推理期 GPU 峰值显存增量约 +782 MiB（总 GPU 从 9220→10002 MiB）；KV 2048 峰值 GPU 11841 MiB；100-cycle 结果一致，显存无持续增长，CPU 进程/GPU 利用率与 20 ms/100 ms 采样方法已记录。
- 纯 Go 全量校验：`gofmt` 空、`go vet ./...` 通过、`go build ./...` 通过、零 `import "C"`/`#cgo`；`go test -count=1`（未设置 `RAVEN_VLM_*` / `RAVEN_ORT_LIB_PATH` 时）6 个包全绿，3 个真实模型测试按 `t.Skip` 跳过。

本轮**未实现**（属于 M4/M5/M6）：FP16/INT8/INT4 变体、ORT profiling/EP 分配统计（R12）、MemPattern A/B 性能门禁、WeVisOne 检测 benchmark（val602/bench200）执行、VLM Capability Benchmark、Qwen3-VL-4B 通用生成与 `vision/qwen3vl`、Phase 2 KV capacity/logical_len 分离 + IoBinding、`mask_decoder.onnx` 与预合并特征、Phase 2/mask 相关能力。

## 2. 交付物

### 2.1 新增/修改源码

| 路径 | 说明 |
|---|---|
| `vision/vlm/config.go` | `Config`、默认行为、`Validate()`（模型目录、策略、路径、线程、GPU/EP 选项等） |
| `vision/vlm/manifest.go` | 加载并严格校验 `manifest.json`（VLM schema 1 / graph contract 1、文件 SHA-256、相对路径拒绝绝对路径/盘符/`..` 越界、runtime compat `min_ort_version>=1.32.0`/`ort_api_version=32`/平台/EP、generation 与 text 契约） |
| `vision/vlm/sessions.go` | 三图 session 生命周期、共享 ORT Engine 借用、EP 选择与 fail-closed：CUDA EP options（`use_tf32=0`、`cudnn_conv_algo_search=HEURISTIC`）、严格 EP 验证（`disable_cpu_ep_fallback=1` + `EPGraphAssignmentInfo()` + profiling probe `certifyDecoderCUDA`）、provider-library 反注册、`runtimeSessions.destroy()` nil-safe |
| `vision/vlm/engine.go` | `Engine`：`New`/`Generate`/`Destroy`、`opMu` 串行化、prefill（vision→embed→decoder）、decode step、KV 透传、sampling/stop/Usage、`<OBJ>` pre-norm hidden 捕获、`CheckContextLimit`、私有性能观测钩子 `decodeStepObserver`/`firstTokenObserver`、`ErrEngineDestroyed` |
| `vision/vlm/sampler.go` | 采样/停止：`temperature=0` greedy、top-k/top-p（先 top-p 后 temperature）、repetition penalty（HF 语义）、确定性 RNG/seed；拆出 `filterTopKTopP`/`sample`；无包级可变状态（移除 `nowUnixNano`） |
| `vision/vlm/vlm.go` | 公共契约（M2 已引入，本轮按 M3 实现/验证）：`ExecutionPolicy`、`Request`、`GenerationResult`、`Usage`、`ObjectHidden`、`ExecutionInfo`、`FinishReason`、`ContextLimitError`、`ErrEngineDestroyed` 等 |
| `vision/vlm/engine_lifecycle_test.go` | 纯 Go 生命周期/错误/并发测试：`Destroy()` 幂等、销毁后 `Generate` 返回 `ErrEngineDestroyed`、8 goroutine 并发 `Generate` 串行化 |
| `vision/vlm/sampler_test.go` | sampler 边界/语法/贪心/随机行为测试 |
| `vision/vlm/manifest_test.go` | manifest 相对路径/兼容性/契约校验测试 |
| `vision/vlm/toy_kv_test.go` | toy ONNX KV expansion 契约测试（`[1,1,5,8]`→`[1,1,6,8]`），无需真实模型 |
| `vision/vlm/golden_npz_test.go` | NPZ/NPY float32 解析、`goldenArray`、`float32RawLE`、`sha256Hex`、`compareGoldenTensor`（小端 float32 tobytes SHA 语义） |
| `vision/vlm/engine_real_test.go` | gated 真实模型 golden：`TestRealModelGoldenGenerate`（12 子测试）与 `TestRealModelExecutionPolicies`（4 子测试）；支持 `RAVEN_VLM_POLICY`/`RAVEN_VLM_SKIP_HASH`/`RAVEN_VLM_ONLY_CASE`/`RAVEN_VLM_MODEL_DIR` |
| `vision/vlm/performance_real_test.go` | gated Phase 1 性能基线：load cold/hot 分段、TTFT（分辨率分组/首轮与预热分列/prefill 与采样拆分）、decode 分位、KV 512/1024/2048/4096 曲线、100-cycle 稳定性（整体/前半/后半斜率）、inference 峰值与 CPU/GPU 利用率、section/fresh-engine 过滤 |
| `vision/vlm/proc_metrics_windows_test.go` / `proc_metrics_other_test.go` | 无 CGO 分平台进程内存指标（Windows `psapi.GetProcessMemoryInfo` + `kernel32.GetProcessHandleCount`；非 Windows `/proc/self/statm`） |
| `vision/vlm/proc_cpu_windows_test.go` / `proc_cpu_other_test.go` | 无 CGO 分平台 CPU 时间/利用率采样（Windows `GetProcessTimes`/`GetSystemTimes`，自写 `filetimeDuration` 读取 100 ns ticks；非 Windows `/proc/self/stat` + `/proc/stat`），带物理守卫防 >100% 抖动 |
| `ort/ep.go` | ORT 1.32 EP 设备 API 绑定（`GetEpDevices`、`EpDevice_GetMemoryCapacity`、设备/内存类型枚举等） |
| `ort/ep_assignment.go` | `EPGraphAssignmentInfo` 绑定，用于 decoder 严格 CUDA EP 证明 |
| `ort/tensor_typed.go` | 显式 dtype typed tensor 读写（FP32/FP16/INT64 等），含 FP16 读取/写入与 unsupported element type 错误 |
| `ort/api.go` / `ort/onnxruntime.go` / `ort/session.go` / `ort/ort_api_test.go` | ORT 1.32 新 API 偏移/绑定、`SessionOptions.Destroy`/`Session.Destroy`（void）、`Engine.Destroy()` 等；扩展测试 `TestNewApis_Ort131Bindings`/`TestNewApis_Ort132Bindings`/`TestSessionOptionsDestroyIdempotent`/`TestEngineDestroyIdempotent` 等 |
| `models/vlm/wevisone-vl-2b-onnx/manifest.json` | M3 门禁更新：`runtime_compat.eps_verified` 增加 `"cuda"` 并写入 `ep_notes`（保留 RMP 1.0 顶层与 `vlm` schema 1 / graph contract 1 不变） |
| `tools/vlm_m1/07_write_manifest.py` | 与 manifest 同步写入 `eps_verified=["cpu","cuda"]` 与 `ep_notes`，避免再次导出回退 |
| `doc/vlm_m3_report.md` | 本报告 |

### 2.2 文件哈希（SHA-256）

```text
models/vlm/wevisone-vl-2b-onnx/manifest.json                 b7d337799e7a0af5c3ca89435d43043a956aeb3c43483b07df14d053215ed57f
tools/vlm_m1/07_write_manifest.py                            f24769d61ff270791f5cc8e5ed1449407714b16146c23efe7c4b4331c92365fd
tools/vlm_m1/08_verify_artifact.py                           85c78f333899d6fbdf1e90795225bca515965c46feea54f0d945411db6172015
vision/vlm/config.go                                         a6a4cef67aa68e0c57c6a2f6a1b489d874663f372b5969b122f1f8974cff2500
vision/vlm/manifest.go                                       00d437e6a772c6908845d52c29833fca853470d3cedd6751b4f62ed599378ccf
vision/vlm/sessions.go                                       8de357a2f264589ff52ca5f66535763acb4ce7817d49615274558816b9d0a7d8
vision/vlm/engine.go                                         82ab6383a106fa74be1838ec0362ca7634ab30e70b1f0f1641cd63194fbf89df
vision/vlm/sampler.go                                        a37dc13cac9a24d40971dfe6fa5ad36cad8b4e8e950118301fa2ce303e70630b
vision/vlm/vlm.go                                            db087882425a829948e399d6a3b5613236103a63d665dbabd5129f996a53c94f
vision/vlm/engine_lifecycle_test.go                           b8add4f7f3d982be8e9cef7aa42a9dcb8488d4eccc8a38afc6749ae1e77e26e1
vision/vlm/sampler_test.go                                   9bf3d72be43838e28c7ba4f26baeeedca68c146b94f9a74a7dbe05fc0eef9e6b
vision/vlm/manifest_test.go                                  689ed61a71096e3bf6beb3dad3fe6fcaec06178018a3169b83f7ee2436173b0f
vision/vlm/toy_kv_test.go                                    986029e99eab842ef15153a863495fe4de5ee4d439e0e8c588ec709f218bdf8d
vision/vlm/golden_npz_test.go                                 3d680d654f0fd7b64b6d7df2b36858725485a1fbdbfb818b6aa9b34b34058ec7
vision/vlm/engine_real_test.go                               d1ec405ed679c4ae065c559a63149b1146858252009a062cbd8566562f1d5fd9
vision/vlm/performance_real_test.go                          eb7e7e334efc1411d3a13f0e6595314ff6664f8930f708b458d27a1a6e0bcc06
vision/vlm/proc_metrics_windows_test.go                      5898db038f0d2eb61ee8cc9a721d59079d00b160c46c72134a25941fd02bd1c7
vision/vlm/proc_metrics_other_test.go                        96decdcb9ea10bbd58ebe7b536f2176ab1743e8c7218c114be85d5cd50b5211de
vision/vlm/proc_cpu_windows_test.go                           e640d004cb0e15562f5946f7d886d936fe911b70d81111a7686a6ed34b3edfb3
vision/vlm/proc_cpu_other_test.go                            fa04ca4d8dd2a0beea53582f522cb958892144a732db4efd1dbcd880ad25d242
ort/api.go                                                   774764108749b568a51190ec37d1699f744b03c7b8346fa1999567f89820299b
ort/ep.go                                                    3635d84d66f99168afe474b746e0b7159b176c814d7a4a648b0168be258c572b
ort/ep_assignment.go                                         90ad252391b82f08e65be1d9dcae20a62ecaf9e4504d188c8614dc42db3a65b1
ort/tensor_typed.go                                          3bc578e00ca7e3d2f50ba9864a3790524902e86b368d6673b137b870f6ffbc09
ort/onnxruntime.go                                           212778545a87aeb118bae57e654728296bcae4a28c7950153208ccb32a60e595
ort/session.go                                               aa34b4073518f553f492ceabd34ef1373d97767e3614457fddd54fd71a431fb2
ort/ort_api_test.go                                          4fc1f11ccf248f2cd1bccfbdc0fe4555faf7c5bb0d14401572cf345889ee9009
docs (baseline): doc/vlm_inference_design.md                  b1fac8f5815952ca13375157917bf2336d2c9da7bc22e04778bb5fb7e943545f
doc/vlm_m0_report.md                                         5b75b2a75b97a2f9b9cd417be623f144defee8c33a8892bd73ecc7b15f9f5365
doc/vlm_m1_report.md                                         34c5957809c687a136d602894a38e2c6f6664e610c096759078d7141d5b0ec0a
doc/vlm_m2_report.md                                         8ad89ab038ff8c14030de6578e33a333796f568aa6b50d90d4f267fc2de6bc51
```

### 2.3 验证证据（仓库外 `_vlm_m0/output/`）

```text
../_vlm_m0/output/m3_require_gpu_all10_final.log   97892004ffb33566d3a6e57d5f0323d410e89b0bed60961c38542dd9a06db214  479627 bytes
../_vlm_m0/output/m3_policies_full.log             51e4411e28309cfba8536d09fca2fad9b96e89954687fc7305e8c051de3fb26e   28362 bytes
../_vlm_m0/output/m3_performance.json              721b0dd1b16771d1ac9d528e5980dc1ff0127e88750c0427ba5af44a81aba0db   38971 bytes
../_vlm_m0/output/m3_performance.log               c897476a2fdf93778abc717b1b062c65d5db315f496e17d5b7b26f0fbcbff5b2 1797056 bytes
../_vlm_m0/output/m3_cpu_all10.log                  711c7bbaf25483bc3199720aea97e588a52d8bbfb89c829225537b2c6ee5bc5c  468448 bytes
../_vlm_m0/output/m3_cuda_all10_arpow2.log          cee36d4c020419a4969ec4db0f048e3ec3f8068cd4dbd336d3398185aeccbde2  471715 bytes
```

## 3. 关键实现与设计对齐

### 3.1 三图调度与共享 Engine 借用

- 默认 `separate-embedding`：`vision.onnx`（`pixel_values`, `image_grid_thw` → `image_features`, `deepstack_features_0..2`）、`embed_tokens.onnx`（`input_ids`, `image_features` → `inputs_embeds`）、`decoder.onnx`（`inputs_embeds`, `attention_mask`, `position_ids[3,B,S]`, `deepstack_0..2`, 28 层 `past_key_values.{i}.{key,value}` → `logits`, `hidden_last_pre_norm`, 28 层 `present_key_values`）。
- 共享 ORT Engine 通过 `vision.OnnxConfig` 借用 `*ort.Engine`：VLM 不创建第二个全局单例、不销毁共享 Engine；`runtimeSessions.close` 只反注册自己注册的 EP provider library。
- 启动严格校验 session 输入输出名/数量/类型/shape 契约、manifest 文件 SHA（15 个 declared files，9.11 GiB）、runtime compat（ORT 版本 >= `1.32.0`、API 32、平台 windows-x64）；不满足即报错不静默降级。
- KV 采用 Phase 1 契约：每步 decoder 输入完整 `past_key_values`，输出完整 `present_key_values` 再传入下一步；无隐式 KV 重排或 capacity 复用。Phase 2（M4 之后）再引入 capacity/logical_len 分离与 IoBinding，并升级 `graph_contract_version`。

### 3.2 执行策略与 strict EP

- `require_gpu`：注册/初始化 CUDA EP 失败即报错，不回退 CPU；CUDA Engine 额外通过严格证明（vision/embed session `disable_cpu_ep_fallback=1`；decoder 使用 `EPGraphAssignmentInfo()` 检查节点分配 + profiling probe `certifyDecoderCUDA`）。
- `auto`：CUDA 初始化失败时回退 CPU，并在 `ExecutionInfo.Provider=cpu` / `CUDAInitialized=false` 的同时填充非空 `FallbackReason`；若 CPU 回退也失败，错误同时包含 CUDA 与 CPU 失败原因。
- `cpu_only`：不注册、不加载 CUDA provider library。
- `ExecutionInfo` 在本设计字段外额外暴露 `StrictEP`/`VisionProvider`/`EmbedProvider`/`DecoderProvider`（观测扩展，不改变 `Usage`/生成结果语义）。
- 默认 `DisableMemPattern=true`：动态 shape decoder 在 CUDA memory pattern 下按 2 的幂预留 workspace，曾导致 12 GB GPU OOM；默认关闭。`EmbedOnGPU=false`：FP32 embedding 矩阵约 1.16 GiB 放 CPU（`EmbedProvider=cpu`），vision/decoder 在 CUDA。M4 MemPattern A/B 门禁时再显式打开并记录。

### 3.3 TF32 数值缺陷与修复（关键）

- 参考 golden 由真 FP32（`torch.backends.cuda.matmul.fp32_precision='ieee'`、`cudnn.conv.fp32_precision='ieee'`，关闭 TF32）生成。
- 修复前 Go CUDA E2E 的 `<OBJ>` pre-norm hidden 偏差：`max_abs=0.239258`、`mean_abs=0.0297205`，超出 L3 阈值；根因是 ONNX Runtime CUDA EP 默认启用 TF32（`use_tf32` 仅存在于 `onnxruntime_providers_cuda.dll`）。
- 在 `sessions.go::cudaProviderOptions()` 增加 `"use_tf32": "0"` 后：
  - `shape=2048`，`ref_absmax=1397.91`，`max_abs=0.00146484`，`mean_abs=9.57077e-05`，`cosine=0.999999999998`，`max_excess_ratio=0.0054`；
  - Go `obj_pre_norm_hidden` 小端 float32 `tobytes` SHA-256 = `05a924a65e3bc8ae535c7357701f9809d0cc97e81d06d0cc1860b1e6feff0de4`。
- 所有生成 case、策略严格 CUDA 检查与性能基线均在 `use_tf32=0` 条件下运行。

### 3.4 Sampling / 停止 / `<OBJ>` 捕获

- `temperature==0` 时直接 greedy argmax，top-k/top-p 不改变结果且不消耗 RNG；`repetition_penalty` 在 argmax/采样前施加（HF `RepetitionPenaltyLogitsProcessor` 语义）；top-p 在 temperature 缩放前施加，与 transformers `do_sample=False` 不施加 warper 的语义一致。
- 停止：EOS/stop_token_ids、`MaxNewTokens`、context 取消、正常结束均映射到 `FinishReason`；`Usage` 记录 `PromptTokens`/`ImageTokens`/`GenerationTokens`/`PrefillDuration`/`DecodeDuration` 等。
- `<OBJ>`（152678）捕获：仅在 `CollectObjectHidden=true` 时填充；每步输入 token == `<OBJ>` 时捕获该步 decoder 的 `hidden_last_pre_norm`（final RMSNorm 之前）；多次 `<OBJ>` 按出现顺序记录绝对 `TokenIndex`；prefill 末 token 为 `<OBJ>` 时同样捕获；预测 `<OBJ>` 后若已达 `MaxNewTokens`/取消，则无对应 hidden，不伪造；调用方通过 `FinishReason`/数量区分。
- 上下文限制：`CheckContextLimit` 在请求前检查 `prompt_tokens + image_tokens + max_new_tokens <= max_text_len(8192)`，超限返回 `*ContextLimitError`，不截断 prompt、不超发。

### 3.5 ORT 1.32 绑定与生命周期

- 新增 EP 设备查询/容量（`EpDevice_GetMemoryCapacity`、`DeviceMemoryTypeDefault=0`、`HostAccessible=5`）、显式 typed tensor（含 FP16），并核对 profiling API 偏移（`EnableProfiling #14`、`SessionEndProfiling #110`、`RunOptionsEnableProfiling #415`）。
- `SessionOptions.Destroy()` 与 `Session.Destroy()` 为 void；`Engine.Destroy()` 返回释放错误且幂等；VLM `Engine.Destroy()` 同样幂等并保护 nil；销毁后 `Generate` 返回 `ErrEngineDestroyed`。
- 修复：`sampler.go` 删除包级可变的 `nowUnixNano`；`validateRelativePath` 显式拒绝绝对路径/盘符/前导斜杠；`runtimeSessions.destroy()`/`close()` nil 守卫。

## 4. 验证记录

### 4.1 命令与结果

| 检查 | 命令 | 结果 |
|---|---|---|
| 格式化 | `gofmt -l vision/vlm vision/wevisone ort` | 无输出（全已格式化） |
| 静态检查 | `go vet ./...` | PASS |
| 全仓编译 | `go build ./...` | PASS |
| 零 CGO | `grep -R '^import "C"' vision/vlm vision/wevisone ort`（另查 `#cgo`） | 无匹配；`CGO_ENABLED=0` |
| 纯 Go 离线全测（无 env） | `env -u RAVEN_VLM_MODEL_DIR -u RAVEN_ORT_LIB_PATH -u RAVEN_VLM_BENCH -u RAVEN_VLM_POLICY go test -count=1 ./vision/vlm/... ./vision/wevisone ./ort` | **PASS**（6 包全 ok；68 顶层测试 PASS，5 SKIP 均为无模型/非 macOS 等 gated 项，3 个 `TestRealModel*` 为 `t.Skip`） |
| 真实模型 golden E2E（最终 manifest） | `RAVEN_VLM_POLICY=require_gpu go test -count=1 -run TestRealModelGoldenGenerate -v ./vision/vlm` | **PASS**，`TestRealModelGoldenGenerate` 12 子测试全 PASS（21.88s，日志 `m3_require_gpu_all10_final.log`） |
| 真实模型策略整组（完整哈希） | `RAVEN_VLM_POLICY=require_gpu go test -count=1 -run TestRealModelExecutionPolicies -v ./vision/vlm` | **PASS**，4 子测试全 PASS（65.76s，日志 `m3_policies_full.log`） |
| 策略整组（skip hash 复现） | 同上带 `RAVEN_VLM_SKIP_HASH=1` | **PASS**（50.84s，日志 `m3_policies_retry2.log`） |
| 性能基线（完整） | `RAVEN_VLM_BENCH=1 RAVEN_VLM_POLICY=require_gpu RAVEN_VLM_BENCH_OUT=<abs>/m3_performance.json go test -count=1 -timeout 20m ./vision/vlm -run TestRealModelPerformanceBaseline -v` | **PASS**；JSON SHA `721b0dd1…`，日志 `m3_performance.log` |
| 产物 manifest 复核 | `python tools/vlm_m1/08_verify_artifact.py` | `"pass": true`、`declared_files: 15`、`errors: []`、`manifest_sha256: b7d337799e7a0af5c3ca89435d43043a956aeb3c43483b07df14d053215ed57f` |
| CPU E2E | 历史日志 `m3_cpu_all10.log` | 9 case 生成全部 OK（CPU policy；用于 M1 CPU 对齐/回退验证） |
| CUDA E2E 契约 | 历史日志 `m3_cuda_all10_arpow2.log` | decoder `inputCount 62 outputCount 58`；确认 CUDA 三图可执行 |

### 4.2 真实模型 golden / 策略细节

**生成 case（9 个，全部 PASS，`finish=stop`）：**

| case | tokens | prompt | image | prefill | decode |
|---|---:|---:|---:|---:|---:|
| square_1to1_1obj | 16 | 179 | 144 | 90.20 ms | 800.51 ms |
| seg_square_1obj | 18 | 184 | 144 | 97.37 ms | 910.46 ms |
| wide_2obj_640x320 | 16 | 235 | 200 | 137.86 ms | 931.68 ms |
| tall_1obj_320x640 | 16 | 235 | 200 | 124.19 ms | 934.71 ms |
| extreme_wide_1024x96 | 11 | 131 | 96 | 76.40 ms | 457.49 ms |
| ocr_chinese_512x256 | 12 | 157 | 128 | 84.74 ms | 543.56 ms |
| blank_empty_320x192 | 11 | 95 | 60 | 60.88 ms | 410.61 ms |
| multi_5obj_480x480 | 31 | 260 | 225 | 134.10 ms | 1943.42 ms |
| no_match_unicorn_384x384 | 7 | 178 | 144 | 90.45 ms | 296.25 ms |

另含 `cancelled_before_prefill`、`cancelled_during_generate`（均正确取消/无伪造 hidden）与 `obj_capture_square`（`TokenIndex=184`，hidden SHA `05a924a6…`，parity 指标见 §3.3）。

**执行策略 4 子测试：**

| 子测试 | 断言 | 结果 |
|---|---|---|
| `require_gpu_missing_cuda_fails_without_fallback` | 缺失 CUDA provider library 时 `require_gpu` 返回错误，不回退 CPU | PASS |
| `auto_missing_cuda_falls_back_with_reason` | `auto` 回退 CPU，`Provider=cpu`、`CUDAInitialized=false`、`FallbackReason` 非空且包含缺失 CUDA 原因 | PASS |
| `cpu_only_never_loads_cuda_provider` | `cpu_only` 不注册/不加载 CUDA EP，可正常加载 CPU sessions | PASS |
| `require_gpu_cuda_engine_strict` | `require_gpu` CUDA engine：`StrictEP=true`、`VisionProvider=cuda`、`EmbedProvider=cpu`、`DecoderProvider=cuda`、`FallbackReason=""` | PASS |

注意：一次早先运行在系统提交内存紧张（committed ≈46.6 GB / commit limit ≈59.9 GB）时，`auto_missing_cuda_falls_back_with_reason` 的 CPU fallback 遇到 ORT `bad allocation`；随后带/不带 `RAVEN_VLM_SKIP_HASH=1` 的完整运行均 PASS（见日志）。真实模型测试建议串行执行并留足系统提交内存。

### 4.3 §6.3 性能指标实测（最终 run，`m3_performance.json` SHA `721b0dd1…`）

环境快照：`policy=require_gpu`、`Provider=cuda`、`ORT=1.32.0`、`StrictEP=true`、`VisionProvider=cuda`、`EmbedProvider=cpu`、`DecoderProvider=cuda`、`num_cpu=24`、`configured_threads=1`、`DisableMemPattern=true`、`EmbedOnGPU=false`、`baseline_gpu_used_mib=881`（空闲 `nvidia-smi` 另测 825 MiB / util 21–22% / mem util 12%）、`baseline_process_mb=9.60`。

#### 4.3.1 Model Load Time（冷/热，`NewEngine` 分段）

| 阶段 | cold (首次) | hot (立即重载) | 说明 |
|---|---:|---:|---|
| manifest 校验 | 5893.07 ms | 5871.86 ms | 15 个文件 SHA-256 全量（9.11 GiB；约 1.7 GB/s，OS 文件缓存热）；占 load ~61% |
| ORT 借用/版本 | 101.86 ms | 0 ms | 共享 Engine 已存在时热加载为 0 |
| compat 检查 | 0 ms | 0 ms | 版本/平台/契约检查 |
| sessions 创建 | 3345.12 ms | 3347.95 ms | vision+embed+decoder session 初始化/权重加载；主要 VRAM 分配发生在此 |
| tokenizer 加载 | 276.64 ms | 244.57 ms | 11.6 MB `tokenizer.json` 解析校验 |
| **总计** | **9616.70 ms** | **9465.19 ms** | cold-hot 差 151.5 ms；跨轮 cold 9616.7–12817.6 ms |

补充：若显式 `RAVEN_VLM_SKIP_HASH=1` 跳过 manifest 全文件哈希，一次单 load 测得 4654.6 ms（sessions 4268.7 ms，日志 `m3_performance_utilcheck.log`），印证 manifest 哈希是 load 主耗时。外部数据影响：模型为本地 ONNX `.data` 外置权重，无网络；测量在 Windows OS 文件缓存未显式清空、无管理员 cache flush 的条件下进行，因此“cold”是**进程冷**而非磁盘冷；若要量化磁盘冷读需另行使用系统缓存清理/独立盘测法。

#### 4.3.2 TTFT 与 Prefill Throughput

预热后 5 个分辨率/任务样本（`warm_median`，每个样本取多次中位数；`cold_first` 仅首个 case 有值）：

| case | 输入尺寸 | prompt tok | image tok | prep | prefill exec | sample | TTFT | wall | image tok/s | prompt tok/s | total prefill tok/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| square_1to1_1obj | 384×384 | 179 | 144 | 1.55 ms | 93.75 ms | 0.50 ms | **96.00 ms** | 98.05 ms | 1536.0 | 373.3 | 1909.3 |
| wide_2obj | 640×320 | 235 | 200 | 2.12 ms | 126.38 ms | 0.51 ms | **129.67 ms** | 132.24 ms | 1582.6 | 276.9 | 1859.5 |
| tall_1obj | 320×640 | 235 | 200 | 2.54 ms | 130.93 ms | 0.50 ms | **133.47 ms** | 136.57 ms | 1527.6 | 267.3 | 1794.9 |
| extreme_wide_1024x96 | 1024×96 | 131 | 96 | 1.03 ms | 79.37 ms | 0.50 ms | **80.69 ms** | 82.72 ms | 1209.6 | 441.0 | 1650.6 |
| multi_5obj | 480×480 | 260 | 225 | 2.68 ms | 141.36 ms | 0.50 ms | **145.48 ms** | 148.68 ms | 1591.6 | 247.6 | 1839.2 |

首轮（cold first，square）：TTFT **334.21 ms**（prep 1.09 / prefill 332.60 / sample 0.52 / wall 336.78），image tok/s **433.0**、prompt tok/s 105.2、total prefill tok/s 538.2；预热后 TTFT 96.00 ms（约 3.5×），image tok/s 1536.0。所有 case prefill 执行占 TTFT >95%；采样耗时 ~0.50 ms。

#### 4.3.3 Decode Tokens/s 与上下文关系

- `square_1to1_1obj`（短上下文，prompt 179 + image 144）：`MaxNewTokens=64`，实际 decode step 63 步，decode 总耗时 3706.25 ms → **16.998 tok/s**；step p50 **58.79 ms** / p90 62.99 / p95 63.86 / max 70.22 ms；跨轮波动 13.98–17.77 tok/s（受主机/缓存/GPU 状态影响）。
- 上下文长度关系（KV scaling 段的单步 decode，见 4.3.4）：512→83.3 ms，1024→145.2 ms，2048→448.2 ms（均排除首 token，取 prefill 后首个 decode step；Phase 1 每步输出全量 KV，且 attention 随上下文增长）。趋势随上下文单调上升；长上下文 decode 吞吐会显著低于短上下文值，不能用短上下文 17 tok/s 代表 4k 场景。

#### 4.3.4 KV 扩展性与 Phase 1 限制

`kv_targets = [512,1024,2048,4096]`；除首个 target 复用已加载 Engine 外，后续每个 target 重建 Engine（`kv_fresh_engine_per_target=true`）以避免 OOM 污染；`actual_prompt` 用文本 token 填充到目标（零 image token 合法）。

| target | reload | actual prompt | prefill | decode step | peak WS | peak private | peak GPU | error |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 512 | 复用 | 512 | 315.6 ms | 83.3 ms | 1089.7 MB | 10897.6 MB | 10496 MiB | - |
| 1024 | 3457.2 ms | 1024 | 423.3 ms | 145.2 ms | 1328.9 MB | 11339.9 MB | 10740 MiB | - |
| 2048 | 3360.5 ms | 2048 | 1011.5 ms | 448.2 ms | 3298.0 MB | 14466.8 MB | 11841 MiB | - |
| 4096 | 3399.0 ms | - | - | - | 2236.9 MB | 14985.8 MB | 11842 MiB | `MatMul_02664` 分配 2,501,509,120 bytes (~2.33 GiB) 失败（GPU/主机内存不足） |

说明：理论 KV 仅 28×8×128×FP16 ≈112 KiB/token（4096 ≈448 MiB），但 Phase 1 每步输出/输入全量 KV 且 decoder 图内 attention/中间张量随序列长度增长；2048 已在 12 GB 卡边缘（另一次早期运行在 2048 也出现过 OOM，最终 run 通过，说明余量很小）；4096 需要 Phase 2（capacity/logical_len 分离 + IoBinding/避免全量 KV 输出/中间量优化）或更大显存。该曲线作为 M4 决定是否需要 Phase 2 优化的依据。

#### 4.3.5 Peak RAM / Peak VRAM（加载 vs 推理分开）

测量方法（无 CGO）：进程 Working Set / Private bytes / HandleCount 由 `GetProcessMemoryInfo` + `GetProcessHandleCount` 每 20 ms 轮询；GPU 全卡 `memory.used`、`utilization.gpu`、`utilization.memory` 由 `nvidia-smi --query-gpu=memory.used,utilization.gpu,utilization.memory --format=csv,noheader,nounits -lms 100` 子进程流式采样；进程级 GPU dedicated 由系统计数器快照；推理峰值 monitor 覆盖 TTFT/decode/stability（KV 段单独记录 peak）。

| 阶段 | Working Set | Private bytes | Handles | GPU 全卡 used | 说明 |
|---|---:|---:|---:|---:|---|
| 进程基线（加载前） | - | ~9.60 MB | - | 881 MiB（系统基线） | 空闲 GPU 另测 825 MiB |
| 加载后（sessions 就绪） | 780.1 MB | 9224.8 MB | 503 | 9220 MiB | 进程 GPU dedicated 8339.28 MB；模型权重/上下文 |
| 推理峰值（TTFT+decode+stability） | 931.0 MB (+146.7) | 10161.8 MB (+932.5) | 611 | 10002 MiB (+782) | 相对推理起点；CPU working set 增量较小 |
| KV 2048 峰值 | 3298.0 MB | 14466.8 MB | - | 11841 MiB | KV 扩展测试阶段 |
| KV 4096 失败时 | 2236.9 MB | 14985.8 MB | - | 11842 MiB | 分配失败前记录 |

#### 4.3.6 CPU / GPU Utilization（推理期间）

采样覆盖 TTFT+decode+stability 推理期，最终 run：`intra_op_threads=1`（配置线程数 1；机器 24 逻辑 CPU），`gpu_samples=454`（100 ms 间隔）。

| 指标 | 平均 | 峰值 |
|---|---:|---:|
| Process CPU（占单核 100% 计） | 68.1% | 1153.0% |
| System CPU（占整机 100% 计） | 16.7% | 100.0% |
| GPU compute utilization | 44.1% | 99.0% |
| GPU memory bandwidth utilization | 23.4% | 74.0% |

说明：`GetProcessTimes` 的 100 ns 粒度与短采样窗口会放大瞬时峰值；进程 CPU 峰值 >100% 对应多线程（ORT 内部/Windows 调度/短时并行）瞬时叠加，平均 68.1%（`NumThreads=1` 下单逻辑核量级）更代表持续占用；system CPU 已用守卫限制在 [0,100]%。只跑 TTFT+decode 的调试段（约 63 个 GPU 样本、无 stability）曾测得 process avg 90.3%、GPU compute avg 64.1% / peak 84.0%，说明 100-cycle 尾部拉低了整窗均值。

#### 4.3.7 100-cycle 资源稳定性

每 cycle 运行一次固定生成请求（prefill+decode 4 token），共 100 cycles；记录 cycle 0/10/…/100 的 ws/private/handles/GPU，按全部点与前半/后半线性回归计算斜率（单位：每 cycle）：

| 指标 | cycle 0 | cycle 100 | 整体斜率 | 前半斜率 | 后半斜率 |
|---|---:|---:|---:|---:|---:|
| Working Set (MB) | 832.1 | 903.1 | +0.9495 | +0.6790 | +0.2506 |
| Private bytes (MB) | 10061.0 | 10143.4 | +1.0952 | +0.8406 | +0.2526 |
| Handles | 571 | 597 | +0.2855 | +0.3086 | +0.2286 |
| GPU used (MiB) | 9988 | 9984 | -0.0436 | 0.0000 | -0.1029 |

- 结果一致性：100 cycles 生成 token 完全一致（`tokens_consistent=true`）。
- GPU：全程 9984–9992 MiB 波动，无持续增长。
- RAM：在 cycle 40→50 出现一次性台阶（ws 820.5→887.9 MB，+67.4 MB；private 10049.8→10127.9 MB，+78.1 MB），之后在 ~896–905 MB / 10136–10145 MB 平台波动；斜率下降（前半→后半约 2.7× / 3.3×）符合 ORT/CUDA arena/工作区一次性扩容，而非线性泄漏，但严格来说后半仍有约 +0.25 MB/cycle 的小正斜率（受台阶点影响）。
- 句柄：cycle 0→70 由 571 增至 597（+26），cycle 70→100 保持 597 不再增长，符合线程/句柄池预热；未观察到持续泄漏。
- 结论与后续：M3 门禁维度通过（结果一致、显存稳定、无持续句柄增长、RAM 有解释的一次性台阶）；建议 M4 增加 500-cycle 长稳/重复运行确认平台，并排查是否可通过 SessionOptions/arena 配置消除该台阶。

### 4.4 失败与根因排查记录（重要）

1. **CUDA memory pattern OOM**：动态 shape decoder 使用 CUDA memory pattern 时按 2 的幂预留 workspace，在 12 GB GPU 上 OOM；设置 `DisableMemPattern=true` 解决（`m3_cuda_all10_arpow2.log`）。同时关闭 `cudnn_conv_algo_search=HEURISTIC`、保持 `EmbedOnGPU=false`。
2. **TF32 数值超阈值**：见 §3.3；`use_tf32=0` 后通过全部 golden。
3. **CPU 采样 >100% 峰值**：初版用 `syscall.Filetime.Nanoseconds()` 计算 elapsed 时长，该函数按 1601 绝对时间返回，对 elapsed FILETIME 下溢 → 负时长/异常百分比；改为直接读 100 ns ticks 的 `filetimeDuration()`。另加物理守卫：计数器单调、`wall>=10ms`、process ∈ [0, NumCPU*100]、system ∈ [0,100]，并修正 `readCPUTimes().OK` 要求两次 API 均成功。
4. **策略测试 `bad allocation`**：系统提交内存紧张时 CPU fallback 偶发失败；通过串行/降内存占用后带与不带 skip-hash 完整运行均 PASS（日志见 §2.3）。
5. **临时诊断文件清理**：`vision/vlm/tmp_cpu_test.go` 与 `/tmp/performance_real_test.go.bak` 为诊断用，均已删除/恢复，未入库。

## 5. 逐项审计

### 5.1 设计 §7 M3 门禁

| 要求 | 状态 | 证据/缺口 |
|---|---|---|
| Go Runtime 三图调度 + KV Cache + Decoder FP32 端到端 | **完成** | `engine.go`/`sessions.go`；9 生成 case PASS；CUDA/CPU 历史日志 |
| 真实模型 gated E2E（未设置 env `t.Skip`） | **完成** | `engine_real_test.go`；无 env 时 3 个 `TestRealModel*` SKIP；设置后 PASS |
| Toy ONNX 契约测试（无需大模型） | **完成** | `toy_kv_test.go` KV expansion PASS |
| 生命周期、并发、销毁后错误、幂等 | **完成** | `engine_lifecycle_test.go`：Destroy 幂等、ErrEngineDestroyed、8 goroutine 串行化 |
| GPU 策略测试：require_gpu 不回退 / auto FallbackReason / cpu_only 不加载 GPU EP | **完成** | `TestRealModelExecutionPolicies` 4 子测试 PASS（完整哈希 65.76s） |
| strict EP fail-closed | **完成** | vision/embed `disable_cpu_ep_fallback=1`；decoder `EPGraphAssignmentInfo` + profiling probe；`StrictEP=true` |
| manifest 兼容性与能力门禁 | **完成** | `validateGenerationManifest`/`validateTextManifest`/`validateRelativePath`/`checkManifestRuntimeCompat`；`eps_verified=["cpu","cuda"]`；`object_hidden_pre_norm=true`；`08_verify_artifact.py` pass |
| `<OBJ>` pre-norm hidden（final RMSNorm 前）捕获与 golden | **完成** | `TokenIndex=184`；`max_abs 0.00146484 / mean_abs 9.57077e-05 / cosine 0.999999999998`；SHA `05a924a6…` |
| 采样语义（temperature=0 greedy、无 RNG、repetition penalty、top-p/top-k） | **完成** | `sampler.go` + `sampler_test.go`；真实生成 greedy 与 golden 一致 |
| Phase 1 基线性能：TTFT / Decode tok/s / KV 扩展 / 100-cycle | **完成** | §4.3；100-cycle 残留一次性 RAM 台阶与建议见 §4.3.7 |
| 峰值 RAM/VRAM、CPU/GPU 利用率、线程数记录 | **完成** | §4.3.5–4.3.6；测量方法已记录 |
| ORT 1.32 绑定扩展（EP 分配/设备查询/typed tensor/profiling 偏移） | **完成（绑定）** | `ort/ep.go`/`ep_assignment.go`/`tensor_typed.go`/`api.go` 及单测；profiling 仅完成 API 绑定，性能 profiling/EP 分配统计报告属 M4（R12） |
| 决定是否需要 Phase 2 优化 | **已给结论** | KV 2048 接近 12 GB 上限、4096 OOM；建议 M4 后实施 Phase 2（capacity/logical_len 分离 + IoBinding/中间量优化） |
| 能力声明可追溯 | **完成** | `task_evidence` 逐 case 列出 detection/segmentation/ocr 证据；`eps_verified` 附 `ep_notes` |

### 5.2 设计 §6.4 测试分层

| 层级 | 要求 | 本轮覆盖 |
|---|---|---|
| ① 纯 Go 单测（无 DLL/模型，CI 必过） | 无 CGO/Python | PASS：`engine_lifecycle_test`、`sampler_test`、`manifest_test`、`toy_kv_test`、`vlm_test`、tokenizer/imageproc/mrope/wevisone/ort 各测试；无 env 时模型测试 `t.Skip` |
| ② ORT 绑定测试（需 `RAVEN_ORT_LIB_PATH`） | 1.32 API 新绑定/生命周期 | PASS：`ort/*_test.go`（`TestNewApis_Ort131Bindings`、`TestNewApis_Ort132Bindings`、`TestEngineDestroyIdempotent` 等）；未设 env 时相关测试跳过 |
| ③ Toy 模型契约测试 | 不提交大模型 | PASS：`toy_kv_test.go`（KV expansion）；仓库外 toy ONNX 模型仅本地使用，未入库 |
| ④ 真实模型 golden（gated） | 未设 env `t.Skip`；M1–M4 验收必须实际运行并出报告 | PASS：本轮实际运行 `m3_require_gpu_all10_final.log`（12 子测试）、`m3_policies_full.log`（4 子测试）、`m3_performance.json/.log`；均 gated |
| ⑤ GPU 策略测试 | require_gpu 报错不回退 / auto FallbackReason / cpu_only 不加载 GPU EP | PASS：4 子测试全 PASS（§4.2） |
| ⑥ 新纯 Go 测试禁止 CGO/Python | `CGO_ENABLED=0`，无 `import "C"`/`#cgo` | PASS（grep 无命中；所有单测零 CGO） |

### 5.3 设计 §6.2 两套数据集逐条核对（M3 缺口说明）

| 数据集/要求 | 本轮状态 | 缺口 / 后续 |
|---|---|---|
| **A. Detection Benchmark**：val602（602 图 / 1264 person / 42 空图）或本地实际清单+哈希 | **未执行**（M3 不含评测集打分；WeVisOne wrapper/prompt/parse 已就绪，M1 golden 9 case 已覆盖 E2E 生成协议） | 需要在 M4/M5 接入本地 val602/bench200 清单、哈希与检测评测脚本（沿用现有 `opt`/匹配约定）；M3 不伪称已完成 |
| A-metrics：IoU=0.50 P/R/F1、`<OBJ>` 预测准确率、空预测率、小目标召回、每图目标数分层、图像分辨率/resize token 记录 | **未执行** | 指标脚本与数据集清单元数据待 M4/M5 实现并写入报告 |
| **B. VLM Capability Benchmark**（新增，不能用 val602 替代） | **未构建** | 需新建数据集清单/来源/划分/标注/脚本版本：1) OCR 中文印刷/小字/倾斜/低对比度+框定位；2) Referring localization 单/多目标/属性/空间；3) Counting 0/1/少量/密集；4) 通用 VQA/描述（尤其 M5 4B）；5) 边界集（遮挡、暗光/过曝、无目标、极端长宽比、超大/超小分辨率、截断 prompt、max_new_tokens 截断）；6) 输出协议（`<OBJ>` 数量与 `<box>` 匹配率、坐标 token 合法性、空/重复输出/停止符） |
| B 数据集清单/来源/划分/标注/评测脚本版本写入报告 | **未完成** | 留待 M4/M5 报告；本轮 §5.4/§4.3 仅提供性能与单测证据，不覆盖 B 集能力验收 |

### 5.4 设计 §6.3 性能指标覆盖核对

| 指标 | 是否记录 | 位置 |
|---|---|---|
| Model Load Time（tokenizer/manifest/sessions 三段，冷/热，磁盘缓存/外部数据） | 是 | §4.3.1（额外含 ORT/compat 段） |
| TTFT（prefill vs sample，分辨率分组，首轮/预热） | 是 | §4.3.2 |
| Prefill Throughput（image tok/s、prompt tok/s、总 tok/s、图像 token 数） | 是 | §4.3.2（image/prompt/total 三列均直接输出，含图像 token 数） |
| Decode Tokens/s（平均/p50/p90/p95，排除首 token，与上下文关系） | 是 | §4.3.3–4.3.4 |
| Peak RAM / Peak VRAM（进程/设备，加载 vs 推理，测量方法） | 是 | §4.3.5（KV 阶段单独列出） |
| CPU / GPU Utilization（平均值/峰值、线程数、compute/memory） | 是 | §4.3.6 |
| 100-cycle 稳定性（首/末、斜率） | 是 | §4.3.7（并发/结果一致；残留一次性 RAM 台阶，见说明） |
| KV 扩展性（512/1024/2048/4096 decode latency 与峰值内存） | 是 | §4.3.4（4096 OOM，明确记录） |

## 6. 未完成 / 风险与说明

- **M3 范围外但设计 §6.2/§6.3 仍待补**：A/B 两套评测数据集尚未建立/运行；profiling/EP 分配统计报告（R12）未输出（仅 ORT profiling API 绑定）。
- **KV 4096 OOM 与 2048 余量小**：12 GB GPU 上 Phase 1 全量 KV 无法覆盖 4k 上下文；2048 也曾在资源紧张时失败；M4 需 A/B Phase 2 或明确硬件下限/量化后重测。
- **100-cycle RAM 台阶与后半小正斜率**：虽解释为 arena 一次性扩容且 GPU 无增长、句柄平台化，仍建议 M4 长稳（500-cycle 或多次重复）确认。
- **系统提交内存敏感**：多个测试/GPU 进程并发或本机其他进程占用高时，ORT 分配可能 `bad allocation`；真实模型测试/benchmark 应串行。
- **manifest 哈希耗时**：每次 `New` 对 9.11 GiB 文件做 SHA-256 约 5.9 s；当前设计要求严格校验，建议后续（M4）评估可选缓存校验/仅校验头部与大小等策略时保持安全门禁与可追溯性。
- **执行策略扩展字段**：`ExecutionInfo` 比设计多 `StrictEP/VisionProvider/EmbedProvider/DecoderProvider`，属于 M3 已记录的兼容扩展。
- **CPU 峰值 >100%**：采样瞬时峰值受 Windows 调度/多线程抖动影响，报告已同时给平均与峰值并说明含义，不应解读为单线程超 100%。

## 7. 下一阶段未实现任务（M4 及以后）

### M4 — 量化变体、性能优化与基准门禁

1. **FP16 主线**：导出/加载 `fp16` 变体，按 M0 §8.2 阈值对 FP32 参考做 L1–L5 与 `<OBJ>` hidden 验证；KV 改 FP16 typed tensor；manifest 增加 `verified_precisions` 与证据。
2. **INT8 / INT4**：量化方案评估、精度/任务指标预算与 golden，明确是否保留。
3. **MemPattern A/B 门禁**：在固定 shape/动态 shape 下对 `DisableMemPattern` 做 A/B，记录显存/延迟/稳定性，默认值按结果锁定。
4. **ORT profiling 与 EP 分配统计（R12）**：每次 benchmark 输出节点/EP allocation profiling 摘要、`SessionEndProfiling` 文件、各 EP 节点计数；`ort` 侧 profiling API 已绑定，但尚未产出报告/benchmark 集成。
5. **性能优化与 Phase 2 评估**：基于 KV 2048/4096 曲线决定并实施 Phase 2（KV capacity/logical_len 分离、IoBinding 复用、减少每步 KV 输出/拷贝，升级 `graph_contract_version`）；必要时调整 Decoder 图/内存 arena。
6. **长时间稳定性**：500-cycle/多次 100-cycle 复核 RAM 台阶与句柄行为。
7. **性能报告自动化**：把 `m3_performance` section 与 warm/cold、系统基线、GPU 采样纳入可重复脚本/门禁；补充 prompt-only prefill tok/s 字段。

### M5 — 通用模型与能力基准

1. **VLM Capability Benchmark（§6.2 B）**：建立 OCR、Referring localization、Counting、通用 VQA/描述、边界集、输出协议六类数据集清单/来源/划分/标注/评测脚本版本并实际运行报告。
2. **Detection Benchmark（§6.2 A）**：接入 val602（602 图/1264 person/42 空图）与 bench200，输出 IoU=0.50 P/R/F1、`<OBJ>` 相关、空预测、小目标召回、每图数量分层与分辨率/token 统计。
3. **Qwen3-VL-4B 通用生成**：`vision/qwen3vl` 模型适配/生成接口与多模态融合回归（M5 通用 VQA/描述）。
4. **WeVisOne 任务包装完整化**：`vision/wevisone` Engine/Task 上层（detection/segmentation/ocr 等）与评测脚本衔接；本轮已有 prompt/chat/parse/wrapper 基础但未跑两套数据集。
5. **能力声明补齐**：仅在实际验证后更新 manifest `capabilities`/`task_evidence`/`verified_precisions`。

### M6 / Phase 2

1. `mask_decoder.onnx`（分割/抠图）及 vision `premerge_features_0..3` 预合并特征（设计 §4.2 Phase 2 预留）。
2. `<OBJ>` hidden 与 mask decoder 的接口契约、golden 与能力声明（当前仅声明 `object_hidden_pre_norm=true`，`mask_decoder=false`）。
3. Phase 2 KV capacity/logical_len 分离 + IoBinding 复用与新 `graph_contract_version` 的完整 golden/性能验证。
4. `qwen3vl` 4B 及其他模型/量化变体的组合验收。

## 8. 复现命令（M3）

```powershell
# 环境（Windows PowerShell 示例）
cd E:/study-place/Davidche/2026/raven/raven-onnxruntime
$env:RAVEN_VLM_MODEL_DIR = 'E:/study-place/Davidche/2026/raven/raven-onnxruntime/models/vlm/wevisone-vl-2b-onnx'
$env:RAVEN_ORT_LIB_PATH = 'E:/study-place/Davidche/2026/raven/lib/onnxruntime-win-x64-gpu_cuda13-1.32.0/lib/onnxruntime.dll'
$env:RAVEN_VLM_POLICY = 'require_gpu'

# 纯 Go 单测（无模型/env 时真实模型测试 skip）
$env:CGO_ENABLED = '0'
go test -count=1 ./vision/vlm/... ./vision/wevisone ./ort

# 真实模型 golden（12 子测试）
go test -count=1 -timeout 10m ./vision/vlm -run TestRealModelGoldenGenerate -v

# 执行策略（4 子测试，完整哈希 ~66s；可加 RAVEN_VLM_SKIP_HASH=1 加快）
go test -count=1 -timeout 10m ./vision/vlm -run TestRealModelExecutionPolicies -v

# 性能基线（JSON 输出用绝对路径；可加 RAVEN_VLM_BENCH_SECTIONS=load,ttft,decode,stability,kv）
$env:RAVEN_VLM_BENCH = '1'
$env:RAVEN_VLM_BENCH_OUT = 'E:/study-place/Davidche/2026/raven/_vlm_m0/output/m3_performance.json'
go test -count=1 -timeout 20m ./vision/vlm -run TestRealModelPerformanceBaseline -v

# 产物复核（不加载权重）
python tools/vlm_m1/08_verify_artifact.py
```
