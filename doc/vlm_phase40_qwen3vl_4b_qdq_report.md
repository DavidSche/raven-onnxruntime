# Phase 40 报告：Qwen3-VL-4B 静态 QDQ weight-only INT8 量化候选与 CPU/CUDA 严格 EP 对拍

- **日期**：2026-12-31
- **范围**：Qwen3-VL-4B-Instruct FP16 制品的 decoder-only 静态 QDQ weight-only INT8 临时量化候选
- **结论**：以静态 QDQ（per-output-channel 对称 INT8 权重 + `DequantizeLinear` 输出 FP16，激活保持 FP16，排除 LM head `MatMul_03783`）替代 Phase 36 的动态 QOperator INT8。候选在 Python CPU logits/hidden 探针与 Go runtime CPU/CUDA 严格 EP 均通过，canonical 5 fixture 在 CPU 与 CUDA 上都达到 5/5 exact；**但该候选仍是仓库外临时评估制品，未发布、未采纳（`adopted=false`）**。4B manifest、2B manifest 与 Phase 1–39 冻结报告/哈希均未改动。

## 1. 总体结果

| 项目 | Phase 36 INT8 (`int8-dynamic`) | Phase 40 QDQ INT8 (`int8-qdq`) | FP16 baseline |
| --- | --- | --- | --- |
| 量化图 | QOperator 动态量化（QuantizeLinear/DynamicQuantizeLinear） | 静态 QDQ weight-only（252 个 `DequantizeLinear`，权重 INT8，激活/输出 FP16） | 已发布 FP16 |
| 候选 manifest SHA-256（临时、未发布） | `0d6da88b…79702`（15,007 B） | `1b51dfd496a4054ba4bce56caad3550a4be704477406f29682b176c3b72a3fd4`（15,061 B） | `5d71b019…d782`（14,984 B） |
| decoder `.onnx` / `.data` | 4,741,121 B / 4,411,601,920 B | 457,394 B / 4,413,813,760 B | 765,660 B / 8,044,544,000 B |
| Python logits top1 一致率（12 步 teacher-forced） | 7/12 = 0.583333 | **12/12 = 1.000000** | — |
| `logits_min_cosine` | 0.429251 | **0.996337** | — |
| `hidden_max_abs` | 136.1875 | **10.25** | — |
| Go runtime 5 fixture exact（CPU / CUDA） | 2/5 / CUDA `load_failed` | **5/5 / 5/5** | 5/5 / 5/5 |
| canonical 3 步 greedy token | `[1986,2168,7952]`（与冻结一致） | `[1986,2168,7952]`（与冻结一致） | `[1986,2168,7952]` |
| CPU benchmark 中位 wall（repeat=3） | 6.639376 s | 7.873251 s（baseline 10.330818 s） | 9.795977–10.330818 s |
| CUDA benchmark 中位 wall（repeat=3） | —（`load_failed`） | 0.142387 s（baseline 0.140943 s） | 0.138057–0.140943 s |
| 采纳状态 | `adopted=false`，未发布 | `adopted=false`，未发布 | 已发布（`active_variant=fp16`） |

> 说明：Phase 36 与 Phase 40 是不同量化图、不同运行时测量轮次，表中的 baseline 数字是各自报告内的独立 FP16 复测，不应跨报告拼接。Phase 40 候选在 CUDA 上加载与 5/5 exact 通过，解除了“静态 QDQ INT8 能否在严格 CUDA EP 执行”的可行性阻塞；但单机 repeat=3 的 CUDA wall 中位与 FP16 基线基本持平（0.1424 s vs 0.1409 s，prefill 68.07 ms vs 50.87 ms，decode 54.71 ms vs 68.64 ms），**不构成可信的 CUDA 加速结论**，更不构成量化精度门禁的签署结论。

## 2. 量化实现与产物

### 2.1 转换配方

- 工具：`tools/vlm_m40/qwen3vl4bqdq/quantize_weight_qdq.py`（手工构造 ONNX QDQ 图，不调用会 deepcopy/落盘临时文件的 `quantize_static`）。
- 源图：`fp16/decoder.onnx`（765,660 B，SHA-256 `fbeaa4a7fa493fea9c58c89c814fa1c07345288b3541726da43864d1905f636e`）+ `fp16/decoder.onnx.data`（8,044,544,000 B，SHA-256 `40b4528e8b106332adb14aa0602715e2eabea3991785852a78decee58ba89cf7`）。
- 检查结果：源图 opset 21 / ir 10 / 79 inputs / 74 outputs / 3,787 nodes / 1,856 initializers（INT64 1309、FP16 401、FP32 146）；共 325 个 `MatMul` 节点，其中 253 个常量权重 `MatMul`，72 个非常量 QK^T。
- 量化对象：全部 252 个非 LM head 的常量 `MatMul` 权重，排除 `["MatMul_03783"]`（lm_head，input `d_lm_head_w`，产出 `logits` 的路径为 `Identity_03786`）。
- 算法：对每个权重 `(out, in)` 沿**输出通道 axis=1**（即 ONNX 权重第二维，per-output-channel）计算 `scale = max|w_col| / 127`；将 scale 落为 FP16 后回读 FP32；`q = clip(rint(w / scale), -127, 127)` 存为 INT8；插入 `DequantizeLinear(q, scale)`（axis=1, block_size 省略）将权重还原为 FP16；原 `MatMul` 的第二个输入改接 QDQ 输出；激活保持 FP16。无校准、无 QAT、无 signed quantization accuracy threshold。
- 转换记录：`converted=252`、`new_nodes=252`（即 252 个 `DequantizeLinear`）、`kept_inits=1604`（1,856 − 252 个被替换的 FP16 权重），新增 252 个 INT8 权重 + 252 个 FP16 scale initializer。
- 转换耗时：约 49.6 s 完成图改写，约 59.1 s 保存完成（本机）。
- 输出身份（已写入校验器常量）：
  - `decoder.onnx` 457,394 B，SHA-256 `acc9f7602bc2779e2e586abef1002dda647200794cb31d7667eec48a88182006`；
  - `decoder.onnx.data` 4,413,813,760 B，SHA-256 `dfe3abb7d2301c7d2829f2db1ebbe473384949ddf168e89b708af29679fdbf84`。
- 体积变化：decoder `.onnx` + `.data` 合计由 8,045,309,660 B 降至 4,414,271,154 B（约减少 45.1%），其中 `.data` 由 8,044,544,000 B 降至 4,413,813,760 B。

### 2.2 转换记录文件

- `quantize_weight_qdq.py` 同时写出 `conversion_record.json`（schema `m40-qwen3vl-4b-qdq-conversion-record-v1`，含参数、源图哈希、excluded 节点、252 个转换明细）与 `quantization_record.json`：
  - `mode=int8-qdq-weight-only`；
  - `algorithm="static QDQ weight-only per-output-channel symmetric int8 (MatMul weights DequantizeLinear->fp16, activations fp16)"`；
  - `bits=8`、`symmetric=true`、`nodes_excluded=["MatMul_03783"]`；
  - `source_decoder_info` 绑定源 `fp16/decoder.onnx`/`.data` 的 bytes/SHA-256；
  - `output_model_info` 绑定转换后 `decoder.onnx`/`.data` 的 bytes/SHA-256（双向绑定，避免报告绑定旧图）。

### 2.3 候选隔离与清理

- 临时量化目录为 `C:/tmp/m40_qdq_int8`；临时候选 eval 目录为 `C:/tmp/m40_eval_qdq`，由 `tools/vlm_m40/qwen3vl4bqdq/build_eval_dir.py --model-dir models/vlm/qwen3-vl-4b-onnx --quant-dir C:/tmp/m40_qdq_int8 --out-dir C:/tmp/m40_eval_qdq` 生成。
- 候选 eval 目录使用私有 manifest（`variant=int8-qdq`，`mode=int8-qdq-weight-only`，`verified_execution_providers=["cpu","cuda"]`，`validation_report=phase40_candidate_eval_only_not_published`）、复用 FP16 `vision.onnx`/`embed_tokens.onnx`，并写 `eval_model_record.json`（schema `m40-qwen3vl-4b-qdq-eval-model-record-v1`，`published=false`）。临时目录与量化输出在评估完成后已删除，仓库只保留工具源码与冻结 JSON 报告。
- 4B 已发布 manifest 未增加 `int8-qdq` 变体（仍为 18 个声明文件、`active_variant=fp16`、`model_version=1.1.0`）；2B manifest 仍为 SHA-256 `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`。

## 3. Python CPU logits/hidden 数值探针

- 报告：`tools/vlm_m40/out/logits-report-qdq-int8.json`（19,223 B，SHA-256 `d86cfa43d25d14cf7c5b3341fc808b8c50eb3ac89e103a44706daf5ebf8d393b`）。
- Schema：`m40-qwen3vl-4b-qdq-logits-report-v1`；`method=live_python_cpu_ort_fp16_vision_embed_decoder_vs_static_qdq_int8_candidate_decoder_on_deterministic_fixtures`。
- 工具：`tools/vlm_m40/qwen3vl4bqdq/logits_compare.py`（Python ORT CPU-only，`providers=["AzureExecutionProvider","CPUExecutionProvider"]`，ORT 1.32.0，`intra_op_threads=8`）。
- 探针：3 个确定性合成 fixture × 4 个前向步（prefill + 3 decode，teacher-forced on FP16 greedy prefix）= 12 个前向比较；对每步比较 logits 与 `hidden_last_pre_norm`。`hidden` 指标的 `top1_ref/top1_got` 是 hidden 通道索引，不是 token id；`summary.top1_match_count` 只统计 logits argmax token 一致。
- 结果：3 个 fixture 的参考 greedy 前缀与候选 argmax token 在全部 12 步完全一致（top1 12/12）。

| 指标 | Phase 40 QDQ INT8 | Phase 36 INT8（对照） |
| --- | --- | --- |
| `top1_match_count` / `top1_agreement` | 12 / 1.000000 | 7 / 0.583333 |
| `logits_max_abs` / `logits_mean_abs` | 1.03125 / 0.13899720584352812 | 12.5 / 1.951382 |
| `logits_min_cosine` / `logits_min_top5_overlap` | 0.9963372945785522 / 0.8 | 0.429251 / 0.6 |
| `hidden_max_abs` / `hidden_mean_abs` | 10.25 / 0.25640533740321797 | 136.1875 / 2.210842 |
| `hidden_min_cosine` | 0.9982497692108154 | 0.630721 |
| FP16 decoder load / 候选 decoder load | 45.716457 s / 31.585776 s | 22.981924 s / 10.467918 s |

- limitations（与冻结 JSON 一致，4 条）：
  1. 项目 venv 的 Python ORT 仅暴露 CPUExecutionProvider；该报告只测 CPU decoder 数值，不验证候选的 CUDA 执行。
  2. 使用 3 个确定性合成 noise fixture（seed 20261234/5/6）与每 fixture 4 步 teacher-forced greedy 前向，只是数值敏感性探针，不是任务质量或全模型精度基准。
  3. 候选步在 FP16 greedy 前缀上 teacher-forced；`candidate_argmax_tokens_on_reference_prefix` 给出每步 top-1 决策，但不测量超过 4 步视野的长期自回归漂移。
  4. 候选是未发布的临时静态 QDQ weight-only 对称 INT8 评估制品（排除 lm_head `MatMul_03783`、激活保持 FP16、无校准/QAT/签署精度阈值）。

## 4. Go runtime CPU/CUDA 严格 EP 对拍与 timing

- 报告：`tools/vlm_m40/out/runtime-report-qdq-int8.json`（26,562 B，SHA-256 `e7195eb2dbed779138357bebd9244c641a19e4082abccf12bc106773ce2dc30f`）。
- Schema：`m40-qwen3vl-4b-qdq-runtime-report-v1`；`method=live_go_runtime_cpu_and_cuda_inference_published_fp16_baseline_vs_temporary_qdq_int8_candidate`。
- 工具：`tools/vlm_m40/qwen3vl4bqdqrun`（Go `vision/qwen3vl` + 外部 GPU ORT 1.32.0 DLL；RTX 4070 Ti 12 GB 单机）。候选与 baseline 均执行同一套 5 fixture（1 个 canonical `small_96x64` 3 步冻结 token `[1986,2168,7952]` + 4 个确定性合成 96×64 fixture：noise/stripes/blocks/gradient，各 4 步 greedy），并由校验器强制候选 CPU/CUDA 均 `passed` 且所有对比 `exact_match=true`。
- 严格 EP 断言（报告内逐项记录）：CPU provider=`cpu_only`（`CUDAInitialized=false`、`StrictEP=false`、vision/embed/decoder=cpu）；CUDA provider=`require_gpu`（`CUDAInitialized=true`、`StrictEP=true`、vision/decoder=cuda、embed=cpu）；session 创建开启 manifest hash verification。候选 `execution.variant=int8-qdq`、`activation_dtype=float16`、`graph_contract_version="3"`，并绑定候选 eval manifest SHA。

| provider | 状态 | session init | exact | 中位 wall / prefill / decode（repeat=3） |
| --- | --- | --- | --- | --- |
| baseline CPU | passed | 106.609931 s | 5/5 | 10.330818 s / 5953.1953 ms / 2361.842 ms |
| baseline CUDA | passed | 13.329731 s | 5/5 | 0.140943 s / 50.8733 ms / 68.6392 ms |
| candidate CPU | passed | 23.679957 s | **5/5** | 7.873251 s / 4928.2991 ms / 922.2315 ms |
| candidate CUDA | passed | 14.815029 s | **5/5** | 0.142387 s / 68.0687 ms / 54.7128 ms |

- 候选在 CPU 与 CUDA 上生成的 5 个 fixture token 序列与 FP16 baseline 完全相同；canonical 3 步 token 精确等于冻结 `[1986,2168,7952]`，其余 4 个 fixture 也全部 exact（noise `[61819,151645]`、stripes `[28715,389,279,2168]`、blocks `[3862,525,220,17]`、gradient `[1986,2168,374,3070]`）。
- CUDA 路径：候选会话在严格 CUDA EP 下成功加载（session init 14.82 s）并完成 5/5 对拍，未出现 Phase 36 动态 QOperator INT8 的 `load_failed`；这证明静态 QDQ 图对严格 CUDA EP 兼容，但不代表已经完成 CUDA 性能门禁（candidate CUDA wall 中位 0.1424 s 略高于 baseline 0.1409 s，prefill 68.07 ms 高于 baseline 50.87 ms，仅 decode 54.71 ms 低于 baseline 68.64 ms）。
- CPU 路径：候选中位 wall 7.87 s 低于 baseline 10.33 s（prefill 4.93 s vs 5.95 s，decode 0.92 s vs 2.36 s），但仅单机 repeat=3 单图 cold-session 观察，不能外推为通用加速结论；baseline CPU 的 session init 106.61 s 为本次冷启动/磁盘状态下的实测值，明显高于历史轮次，已在 limitations 中披露为单机测量限制而非性能结论。
- limitations（与冻结 JSON 一致，6 条）：
  1. 候选 decoder 是 Phase 40 静态 QDQ weight-only INT8 临时评估产物，未发布到 4B 模型/manifest；`adopted=false`，`adoption_status=not_published_evaluation_only`。
  2. baseline 是已发布 Phase 35 FP16 manifest-bound 模型（manifest SHA `5d71b019...`）；候选复用 FP16 vision/embed 图，把 252 个常量 MatMul 权重替换为 per-output-channel 对称 INT8 `DequantizeLinear`（排除 lm_head `MatMul_03783`，激活 FP16，无校准/QAT/签署量化精度门禁）。
  3. Token parity 覆盖 1 个 canonical 64×96 fixture（3 步冻结 token）+ 4 个确定性合成 64×96 fixture（各 4 步 greedy），是敏感性探针，不是任务质量或全模型精度基准。
  4. Timing 是单一 Windows x64 RTX 4070 Ti 主机上的 cold-session 单图 benchmark（manifest hash verification 开启），不测长上下文 prefill、多图、并发/吞吐或峰值显存。
  5. 项目 Python ORT 只有 CPU providers；CUDA 验证只能由 Go runtime 用外部 GPU ORT DLL 执行；本报告记录的是静态 QDQ 图在严格 CUDA EP 的执行，而非 Phase 36 被拒绝的动态 QOperator INT8 图。
  6. 候选 CPU/CUDA 失败会记录为 `load_failed`/`run_failed` 而非静默回退；strict EP fallback 保持禁用，且不宣称 CUDA Graph capture、并发或峰值显存。

## 5. 冻结证据与校验

| 报告 | 大小 | SHA-256 |
| --- | --- | --- |
| `tools/vlm_m40/out/logits-report-qdq-int8.json` | 19,223 B | `d86cfa43d25d14cf7c5b3341fc808b8c50eb3ac89e103a44706daf5ebf8d393b` |
| `tools/vlm_m40/out/runtime-report-qdq-int8.json` | 26,562 B | `e7195eb2dbed779138357bebd9244c641a19e4082abccf12bc106773ce2dc30f` |

- 独立校验器：`tools/vlm_m40/qwen3vl4bqdqcheck`（新 schema、新 variant/mode，与 Phase 36 校验器解耦）。严格 `DisallowUnknownFields()` 拒绝未知字段与尾部 JSON；锁定 2 份报告 SHA、3×4 步 logits 汇总、5 fixture runtime token/usage/timing/benchmark 中位数、源/候选 manifest 与 decoder 哈希、limitations 披露关键词、`candidate_evaluation_only=true`/`candidate_published=false`/`adopted=false`；对 `int8-qdq` 额外强制 CPU 与 CUDA 候选均 `passed` 且全部 comparison exact；传入 `-manifest` 时绑定未变的 4B manifest（SHA `5d71b019…d782`、18 个声明文件、无 `int4/`/`int8/`/`int8-qdq/`/`fp32/` 路径、Phase 34/35 报告摘要、`active_variant=fp16`）。
- 测试：冻结报告 SHA、63 项 logits mutation、108 项 runtime mutation、16 项 4B manifest mutation、2 项 QDQ 强制 exact/passed 测试、封闭 schema/尾部 JSON、`-expected-sha256` 与 manifest binding CLI 路径；`go test ./tools/vlm_m40/qwen3vl4bqdqcheck`、`go vet`、`golangci-lint run ./tools/vlm_m40/...` 均为 0 issues。
- CI：在 Phase 39 步骤后新增 Phase 40 段（`check_report` 逐份检查 2 份报告，缺失则 skip；存在时用冻结 SHA 校验，并在本地 4B manifest 存在时附带 manifest SHA 绑定）。
- 既有冻结哈希复核未变：4B manifest `5d71b019…d782`、2B manifest `671924b9…75188`、Phase 34 报告 `c1eb99ec…7cff`、Phase 35 报告 `671b352f…e4306`、Phase 37 报告 `3a89650a…bcfd`、Phase 38 报告 `84b07c33…ceccd`、Phase 39 报告 `5098648c…843a`；未改动 `models/`、`vision/`、`tools/vlm_m1`、M6 golden、阈值、任何 ONNX/权重或历史报告。

## 6. 仍待实现的任务（Phase 40 之后）

1. **4B 量化变体精度门禁/采纳决策**：Phase 40 已证明静态 QDQ INT8 数值与 token parity 显著优于 Phase 36，但当前仍没有签署的量化精度阈值版本，也没有 12 步之外的长期自回归/任务质量/真实数据集评测；`adopted=false`，4B manifest `active_variant` 仍为 `fp16`。采纳前需定义新的阈值版本、覆盖更多 fixture/长输出/任务能力，并完成 manifest 版本化与全部 manifest-bound 报告重签。
2. **4B 安全优化与版本化 rollout**：Phase 39 已定位长上下文 prefill/显存悬崖的结构根因（全容量 attention + 72 个满容量 ScatterND KV 拷贝）；尚需实现动态 KV 容量/按有效长度 attention 等安全优化，重导出或重签 manifest-bound 报告，并覆盖 8190-token 精确 prompt 与 chunk 512/1024 @ 7586 token 复测；当前不得宣称 8192-token 已优化或可用，生产默认仍为 `PrefillChunkTokens=1024`。
3. **4B 完整性能基准与稳定性门禁**：尾延迟分位数、多轮重复、长输出 decode、多图/多轮/视频、并发与多 engine 吞吐、CUDA graph capture、不同 resolution/batch、峰值显存与 `darwin-arm64`/`linux-x64`/CoreML 证据；本阶段只有 5 个 96×64 单图、repeat=3、cold-session 计时。
4. **4B 任务能力与质量评测**：4B 制品无 `mask_decoder` 权重、无 `<OBJ>` token（`ObjTokenID=-1`），仅支持 `image_qa`；OCR、Counting/VQA、Referring、mask/segmentation 与人工标注质量评测缺数据集与签署。
5. **2B CUDA 量化复评（阻塞）**：`models/vlm/wevisone-vl-2b-source/` 缺 `model.safetensors`（仅 `mask_decoder.pt`），且 Python ORT 无 CUDA provider；需恢复 2B 源权重并完成 GPU 全量 M6 golden/阈值重跑 + manifest/graph-contract bump。
6. **混合 CUDA mask decoder 优化与官方 batch 语义**：严格 CUDA-only 不可能（`If_01905` + 96 个 `Shape` 派生节点）；需设计混合 CUDA 方案并正式定义 `decoder_batch_size=16` 官方 batch 语义。
7. **完整人工标注数据集与能力签署**：COCO 5000 图、官方 mask AP/AR、80 类、OCR、Referring、Counting-points、VQA、Matting 仍缺 GT/资产与签署；需先完成数据集、指标口径与人工质量门禁。
8. **正式任务 API 与 manifest 全能力签署**：需下一代制品 bump 写入 2B `vlm.safety`、把 `count_box` 纳入 2B `capabilities.tasks`，并重签所有 manifest-bound 报告；4B 亦需在能力验证后走同版本化签署流程。
9. **评测工程化与资产回归残留**：llama.cpp 基线（缺 `llama-cli`/`*.gguf`）、R12 文档、更多 YOLO 变体；`groundingdino`/`groundedsam2`/`efficientsam3` 资产回归缺资产；Depth-Anything-3 真实 ONNX 回归受静态 518×518 限制；预处理 parity vs OpenCV 需系统 Python 3.10 + cv2。

## 7. 复现入口

- 量化：`python tools/vlm_m40/qwen3vl4bqdq/quantize_weight_qdq.py --model-dir ../models/vlm/qwen3-vl-4b-onnx --out-dir <临时目录>`（写出 `decoder.onnx`、`decoder.onnx.data`、`conversion_record.json`、`quantization_record.json`）。
- 构造临时 eval 目录：`python tools/vlm_m40/qwen3vl4bqdq/build_eval_dir.py --model-dir ../models/vlm/qwen3-vl-4b-onnx --quant-dir <临时目录> --out-dir <eval 临时目录>`。
- logits 探针：`python tools/vlm_m40/qwen3vl4bqdq/logits_compare.py --artifact-dir ../models/vlm/qwen3-vl-4b-onnx --eval-dir <eval 临时目录> --variant int8-qdq --out <报告路径> --steps 4 --threads 8`。
- runtime：`go run ./tools/vlm_m40/qwen3vl4bqdqrun -baseline-dir models/vlm/qwen3-vl-4b-onnx -candidate-dir <eval 临时目录> -variant int8-qdq -ort-lib <GPU ORT DLL> -out <报告路径> -repeat 3`（需将 CUDA 12.9 bin 加入 PATH）。
- 校验：`go run ./tools/vlm_m40/qwen3vl4bqdqcheck -report tools/vlm_m40/out/logits-report-qdq-int8.json -expected-sha256 d86cfa43d25d14cf7c5b3341fc808b8c50eb3ac89e103a44706daf5ebf8d393b`；runtime 同理（SHA `e7195eb2…c30f`）。
