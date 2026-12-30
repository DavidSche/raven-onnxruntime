# Phase 3 长上下文切片报告：分块 prefill、6144/8192 真实推理与默认包络更新

- 日期：2026-12-29
- 状态：**已完成**：分块 prefill 实现、纯 Go 单测、真实模型 parity 与 6144/8192 长上下文真实 prefill/decode 验证通过；默认文本安全包络提升到 manifest 上限 8192。1280+ 高分辨率、多图/视频、真实数据集、4B 与量化仍未完成（见 §5）。
- 工具链：`go1.26.2 windows/amd64`，`CGO_ENABLED=0`；ONNX Runtime 1.32.0（CUDA 13 GPU 包）；RTX 4070 Ti 12282 MiB。
- 制品/契约：本轮**未修改模型目录、manifest、ONNX 图或权重**；manifest SHA-256 仍为 `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`，`graph_contract_version=3`。决策记录见 `doc/adr/0005-chunked-prefill-and-long-context-default.md`。
- 拓扑约束保持：零 CGO；`vision/vlm/eval` 不导入 `vision/vlm`/ORT；`vision/wevisone` 生产代码不导入 `vision/qwen3vl`；未修改 `vendor/`、第三方 `include/` C 头、字体或既有生成产物。

## 1. 背景与目标

Phase 2 审计中，真实 6144/8192 长上下文仍是阻塞项：单次 decoder prefill 会把完整 prompt 的 `[S,V]` lm_head 投影与 `[S,T]` attention 激活一次性放入显存，12 GiB 下 4096 峰值已约 11.75 GiB，6144/8192 只能走默认 `MaxTextLen=4098` 的 fail-closed 拒绝路径。容量化 KV（graph contract v3：`capacity/logical_len` + `past_seq_len`）已就绪，使分块 prefill 共用同一 KV 成为可能。

本切片目标：

1. 在**不修改图契约/权重**的前提下实现受限 chunk 的 decoder prefill，降低长 prompt 激活峰值。
2. 用真实模型证明分块与历史单次 prefill 生成结果一致，并在此 12 GiB GPU 上完成真实 6144/8192 prefill+decode。
3. 根据实测证据更新默认安全包络与文档，同时保持“超限显式拒绝、不静默截断/降采样”的契约。

## 2. 实现

| 文件 | 变更 |
|---|---|
| `vision/vlm/config.go` | 新增 `Config.PrefillChunkTokens`（`<=0` 用默认 `1024`，负值由 `Validate` 拒绝）；更新安全包络注释默认 `MaxTextLen=8192` |
| `vision/vlm/vlm.go` | `Usage` 新增 `PrefillChunks` 记录实际 decoder prefill 块数 |
| `vision/vlm/prefill.go`（新） | `DefaultPrefillChunkTokens=1024`；`prefillChunkRanges` 连续分块；`sliceMRopeForChunk` 切分 channel-major `[3*seq]` M-RoPE；`chunkImageFeatures` 按 image span 交集切分 image features；`chunkDeepstack` 生成零填充块并按交集拷贝 deepstack 行；`Engine.prefillChunkSize` |
| `vision/vlm/engine.go` | `Generate` prefill 改为按块循环：共享同一个 `decoderKVCache`，每块设置 `pastLen=chunk.start`，逐块 `embed_tokens` + `decoder.onnx`；最后一块产出 logits 与 `hidden_last_pre_norm`；块间检查 `ctx.Err()`；校验 prompt 非空、单一 image span 长度与 deepstack 长度；`<OBJ>` hidden 仍取最终块最后位置 |
| `vision/vlm/safety.go` | `DefaultSafeMaxTextLen` 4098 → **8192**（与 manifest `max_text_len` 一致）；`DefaultSafeMaxImagePixels=1216×1216`、`DefaultSafeMaxVisualTokens=1444` 不变；注释记录实测依据 |
| `vision/vlm/safety_test.go` | 默认包络断言更新为 `MaxTextLen=8192` |
| `vision/vlm/prefill_test.go`（新） | 纯 Go 单测：默认/配置 chunk、范围划分、M-RoPE 切片、image features 跨 span 切分与占位符/长度 fail-closed、deepstack 对齐、负 `PrefillChunkTokens` 拒绝 |
| `vision/vlm/prefill_real_test.go`（新） | `RAVEN_VLM_LONG_CONTEXT=1` 门控真实模型测试：文本/图片 parity、6144/8190 文本、8190 带图、1216×1216 边界图 |
| `doc/adr/0005-chunked-prefill-and-long-context-default.md`（新） | 记录决策、实测依据与复评触发条件 |
| `doc/adr/README.md` | 登记 ADR 0005 |

分块语义要点：

- 分块**不改变 KV 容量策略**：`decoderInitialCapacity(seq, maxNew)` 仍按完整 prompt+decode 预留，块间 `cache.logicalLen` 逐步推进，`runDecoderStep` 校验 `pastLen == cache.logicalLen`。
- 一个 chunk 可以劈开 image span：`chunkImageFeatures` 校验块内 placeholder 数等于 `[chunkStart,chunkEnd)` 与 `[span.Start,span.End)` 的交集长度，并取对应连续 feature 行；`chunkDeepstack` 将交集放到块内正确位置，其余文本行保持全零。任何不匹配在推理前报错（fail-closed）。
- 纯文本 chunk 不加载 image features，`chunkDeepstack` 返回全零；空 prompt 在进入 decoder 前报 `prompt produced no tokens`。
- 默认 `PrefillChunkTokens=1024`：不超过 1024 token 的普通请求仍走单 chunk（`Usage.PrefillChunks=1`），保持历史行为。

## 3. 验证记录

### 3.1 真实模型测试命令与结果

命令（日志 `tools/vlm_m5/out/phase3_chunked_prefill_real.log`，chunk=1024）：

```bash
env RAVEN_VLM_LONG_CONTEXT=1 \
  RAVEN_VLM_MODEL_DIR=models/vlm/wevisone-vl-2b-onnx \
  RAVEN_ORT_LIB_PATH=E:/study-place/Davidche/2026/raven/lib/onnxruntime-win-x64-gpu_cuda13-1.32.0/lib/onnxruntime.dll \
  RAVEN_VLM_POLICY=require_gpu RAVEN_VLM_VARIANT=fp16 RAVEN_VLM_SKIP_HASH=1 \
  RAVEN_VLM_PREFILL_CHUNK=1024 CGO_ENABLED=0 \
  go test ./vision/vlm -run '^TestRealModelChunkedPrefillParityAndLongContext$' -count=1 -v -timeout 25m
```

结果：PASS，strict EP / CUDA / FP16，实测：

| 场景 | prompt/image tokens | chunks | prefill | decode | GPU peak（基线 8309 MiB） | 其他 |
|---|---:|---:|---:|---:|---:|---|
| 文本 parity 单次 | 2500 / 0 | 1 | — | — | — | tokens `[94 151645]` |
| 文本 parity 分块 | 2500 / 0 | 3 | — | — | — | tokens `[94 151645]`，与单次一致 |
| 图片 parity 单次 | 295 / 60 | 1 | — | — | — | tokens `[152670 541]` |
| 图片 parity 分块（chunk=32 劈开 image span） | 295 / 60 | 10 | — | — | — | tokens `[152670 541]`，与单次一致 |
| 文本长上下文 | 6144 / 0 | 6 | 2015.1 ms | 24.7 ms | 9877 MiB（+1568） | finish=`max_new_tokens` |
| 文本长上下文 | 8190 / 0 | 8 | 3364.9 ms | 26.4 ms | 10101 MiB（+1792） | 8190+2=8192 上限；tokens `[94 151645]` |
| 图像长上下文 | 8190 / 60 | 8 | 3366.0 ms | 26.1 ms | 10101 MiB（+1792） | tokens `[262 576]` |
| 1216×1216 图像边界 | 1479 / 1444 | 2 | 1263.2 ms | 63.1 ms | 11888 MiB（+3579） | wall 11.89 s（vision encoder 主导） |

chunk=512 对照（日志 `tools/vlm_m5/out/phase3_chunked_prefill_chunk512_real.log`）：

- 6144：12 chunks，prefill 2141.5 ms，GPU peak 9894 MiB；8190 文本：16 chunks，prefill 3378.6 ms，GPU peak 10118 MiB；8190 带图：16 chunks，prefill 3400.8 ms，GPU peak 10118 MiB；1216×1216：3 chunks，GPU peak **11862 MiB**（与 chunk=1024 的 11888 MiB 基本一致）。
- 结论：chunk=512 与 1024 在长文本上峰值/耗时接近，而 1216 边界峰值不随 chunk 缩小下降，说明 1216 峰值由 vision encoder 阶段主导；因此保持默认 chunk=1024，图像边界仍为 1216×1216。

### 3.2 历史路径回归

- `TestRealModelGoldenGenerate`（同样的 ORT/FP16/require_gpu 环境）在默认 chunk=1024、默认 `MaxTextLen=8192` 下 **全部 PASS**：取消前/生成中取消、9 个历史 golden case 与 `<OBJ>` hidden 捕获均通过；`ExecutionInfo` 确认 strict EP `/ CUDA / FP16 / graph_contract_version=3 / manifest SHA 671924b9…75188`。
- 纯 Go 测试（`vision/vlm/...`、`vision/wevisone`、`vision/qwen3vl`、`tools/vlm_m5/...`、`tools/vlm_m6/eval_masks/...`、`ort`）、`go vet`、`go build`、`golangci-lint` 在最终验证日志 `tools/vlm_m5/out/phase3_validation.log` 中记录（见 §6）。

### 3.3 安全包络与边界说明

- 默认 `MaxTextLen=8192` 与 manifest 结构上限一致；上下文校验仍未改变：`CheckContextLimit` 在 tokenize/expand 后、视觉/prefill/KV 分配前检查 `prompt + image + max_new_tokens <= 8192`，超限返回 `*ContextLimitError`，不截断。
- 默认 `MaxImagePixels=1216×1216`、`MaxVisualTokens=1444` 不变；1280×1280 及以上仍在预处理后 fail-closed，不宣称可用；本轮 1216 实测峰值 11888 MiB，余量仍小（约 394 MiB），调用方需注意同机其他 GPU 占用。
- 8190+2 实测 GPU peak 10101 MiB（距 12282 MiB 余约 2181 MiB）；该结果依赖默认 `PrefillChunkTokens=1024`。调用方显式设置极大的 `PrefillChunkTokens` 会失去该保护，需自行承担风险。

## 4. 关键文件 SHA-256

```text
vision/vlm/config.go                         ec4db5ccd29b87fad23fd4280924ec01dce9b01b4d39fb9df1d89093b2efcc9e
vision/vlm/engine.go                         b26b69a55f7ab07d604917113492021c591f01da8c93b2da2befec16d1469506
vision/vlm/prefill.go                        f07fb322ad04a3aa55757c5a2546c5c5e3b12d4c5f48f82b550cad064ef30613
vision/vlm/prefill_test.go                   2f1f3b96732837f64d5c8c87d8775a15cb7fc32d107acbe7f71cabbf4281e865
vision/vlm/prefill_real_test.go              bc0168b70e2a8e0ada7fbb832fff6f0a18baa2ab19e8e11abdfd88b25c070f40
vision/vlm/safety.go                         f6c34c468d7f0259843514562bb95b707b85e254c46a02e984f26e1212315c48
vision/vlm/safety_test.go                    92d0f78cbf66e5bbc5bcb3c4fced5dd248a00cb95a1e16e6df8794b26d0fc048
vision/vlm/vlm.go                            b5eed36383a6e398b6d05f76be3016650a05eabb21310ebee14881d8af070654
tools/vlm_m5/out/phase3_chunked_prefill_real.log        9a02dfb32005c1673e30e08ef709b1d09c909a9bca7f64864340a4ad727266e5
tools/vlm_m5/out/phase3_chunked_prefill_chunk512_real.log 24f16fa48199d13f777ae05e6551deda3e15b205539f5b3dcbb7322b470489a8
tools/vlm_m5/out/phase3_validation.log                 4d8c1ef7a2353c760480236f575152c9791fa2acaee12ba5f4cd8dcfbef1f5f5
```

## 5. 下一阶段仍未实现任务（更新）

1. **真实标注数据集与能力签署（最高优先级）**：真实中文 OCR、Referring、Counting、VQA/描述、带 mask/alpha 标注的分割与抠图；`RejectWholeImageBoxes` 默认策略复评与 counting 拒识/重试；matting/segmentation 能力签署与 manifest 更新。
2. **Qwen3-VL-4B 完整通路**：完整 ONNX/manifest 导出、L1–L5、Go CUDA strict-EP golden、VQA/caption 验收。
3. **高分辨率/多模态边界**：1280+ 方形/分块注意力、多图、视频（需先优化 vision encoder 峰值或明确新安全包络，并更新 manifest 能力声明）；当前默认图像边界仍为 1216×1216。
4. **CUDA 兼容量化复评**：QDQ/静态 INT8 或 CUDA MatMulNBits，2B/4B 任务指标与显存/性能复验。
5. **上层任务签名扩展**：~~`TaskCount→count_box`~~ **Phase 4 已完成 `RunTask(TaskCount)` 入口别名；manifest 未签署 `count_box` 前仍 fail-closed**；point/referring/segmentation/matting 正式签名与能力签署仍需先完成。
6. **评测工程化剩余项**：llama.cpp 同配置参考基线、预处理与 OpenCV 字节级 parity；~~统一 `m1_golden` stale prompt 数组与 manifest `min_pixels=16384`~~ **Phase 4 已新增伴随 fixture 并测试，历史 golden 保留**；磁盘清理仍待做（`../_vlm_m1/contract_v1_backup/`、`../_vlm_m1/kv_scatter_backup/`、`../_vlm_m0/wheels`、debug 硬链接目录等）。
7. **可选健壮性扩展**：~~更多 `ort` null pointer/越界/销毁后调用等负向用例~~ **Phase 4 已补齐**；跨平台运行时兼容（manifest `runtime_compat.platforms` 当前仅 `windows-x64`）；长上下文取消延迟进一步优化（当前仅在 chunk 间检查 context）仍待做。（**Phase 5 状态更新（2026-12-29）**：已通过 ORT `RunOptions.SetTerminate` 在首个 prefill chunk/vision Run 运行中打断取消并完成真机验证，该待办关闭；见 ADR 0006 与 Phase 5 报告。）

## 6. 最终验证

完整命令与输出：`tools/vlm_m5/out/phase3_validation.log`（本轮最终收口运行，SHA-256 `4d8c1ef7a2353c760480236f575152c9791fa2acaee12ba5f4cd8dcfbef1f5f5`）。结果：所有步骤 `exit_code=0`（无模型/ORT 环境变量的纯 Go 测试与 gated skip；带 ORT 动态库的 `./ort`；vet；build；golangci-lint `0 issues`；reportcheck 严格模式 3/3 通过、`require_envelope=true`、`legacy_without_envelope=0`）。验证内容：

- 纯 Go 测试（不带模型/ORT 环境变量，gated 用例 Skip）。
- 带 ORT 动态库的 `./ort` 测试。
- `CGO_ENABLED=0 go vet ./...`、`CGO_ENABLED=0 go build ./...`。
- `golangci-lint run ./vision/... ./ort ./tools/vlm_m5/... ./tools/vlm_m6/eval_masks/...`。
- `reportcheck` 严格模式校验既有归档报告并归档。
