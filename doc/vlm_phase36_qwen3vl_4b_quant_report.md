# Phase 36 报告：Qwen3-VL-4B INT4/INT8 量化候选评估与 CPU/CUDA 严格 EP 对拍

- **日期**：2026-12-31
- **范围**：Qwen3-VL-4B-Instruct FP16 制品的 decoder-only INT4/INT8 临时量化候选
- **结论**：完成两种量化候选的 Python logits/hidden 探针与 Go runtime CPU/CUDA 单机对拍；**两种候选均未满足精度门禁，且 INT8 候选 CUDA 严格 EP 加载失败；均未采纳、未发布**。4B manifest、2B manifest、Phase 34/35 冻结报告及所有既有冻结哈希未改动。

## 1. 总体结果

| 项目 | INT4 (`int4-decoder`) | INT8 (`int8-dynamic`) | FP16 baseline |
| --- | --- | --- | --- |
| 量化范围 | decoder MatMul 权重（排除 LM head） | decoder MatMul（动态 uint8 激活，排除 LM head） | 已发布 FP16 |
| 候选 manifest SHA-256（临时、未发布） | `bc8862344063c540de7d270868a6cf3343362497247d322466704fee729a4ab0`（15,006 B） | `0d6da88bdabd55c7d31cb3847040203618bfc04cd14f1504018fb9d99dc79702`（15,007 B） | `5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782`（14,984 B） |
| decoder `.onnx` / `.data` | 449,679 B / 2,651,714,560 B | 4,741,121 B / 4,411,601,920 B | 765,660 B / 8,044,544,000 B |
| Python logits top1 一致率（12 步 teacher-forced） | 8/12 = 0.666667 | 7/12 = 0.583333 | — |
| `logits_min_cosine` | 0.757682 | 0.429251 | — |
| `hidden_max_abs` | 85.3671875 | 136.1875 | — |
| Go runtime 5 fixture exact（CPU / CUDA） | 1/5 / 1/5 | 2/5 / CUDA `load_failed` | 5/5 / 5/5 |
| canonical 3 步 greedy token | `[1986,2168,374]`（与冻结 `[1986,2168,7952]` 不符） | `[1986,2168,7952]`（与冻结一致） | `[1986,2168,7952]` |
| CPU benchmark 中位 wall（repeat=3） | 11.172295 s | 6.639376 s | 9.795977–9.831414 s |
| CUDA benchmark 中位 wall（repeat=3） | 0.124107 s | —（`load_failed`） | 0.138057–0.139101 s |
| 采纳状态 | `adopted=false`，未发布 | `adopted=false`，未发布 | 已发布（`active_variant=fp16`） |

> 说明：baseline 数字在两份 runtime 报告中是两次独立运行（FP16 基线复测），token 完全一致但时延存在正常的单机测量波动；表格中给出区间，不把两次运行拼接成同一次运行结果。所有量化候选与 baseline 在各自报告内使用同一套 fixture、同一套 Go 运行时和严格 EP 断言。

## 2. 量化实现与产物

### 2.1 INT4

- 工具：`tools/vlm_m36/qwen3vl4bquant/quantize.py`（`mode=int4`）。
- 算法：`MatMulNBitsQuantizer`，`MatMulNBits/RTN default weight-only`，`bits=4`、`block_size=128`、`symmetric=true`、无校准/无 QAT；排除节点 `["MatMul_03783"]`（LM head）。
- 量化耗时：19.89 s（本机）。
- 冻结候选身份（已写入校验器常量）：
  - `decoder.onnx` 449,679 B，SHA-256 `78ed813088dd22f39f18cd533dd64b08bc8899d723aca35bb4e0f9b6a1882bbe`；
  - `decoder.onnx.data` 2,651,714,560 B，SHA-256 `e0329fdee5b8044686d74d6f8117258a3609b04513332035bdb172a6bc4feba8`。

### 2.2 INT8

- 工具：`tools/vlm_m36/qwen3vl4bquant/quantize.py`（`mode=int8-dynamic`） +
  `tools/vlm_m36/qwen3vl4bquant/finalize_int8.py`（薄包装，复用未修改的
  `tools/vlm_m4/04_patch_int8_fp16.py`）。
- 算法：`quantize_dynamic` QOperator，`weight_type=QUInt8`、`per_channel=true`、
  动态 uint8 激活，仅 MatMul；排除 `MatMul_03783`；无校准/无 QAT。
- FP16↔INT8 类型修补统计：新增 144 个 `DynamicQuantizeLinear` 输入 Cast、
  252 个 scale Mul 输入 Cast、修正 252 个 `MatMulInteger` 输出 Cast、
  新增 252 个 FP16 输出 Cast，共新增 648 个节点。
- 量化耗时：188.52 s（本机）。
- 冻结候选身份：
  - `decoder.onnx` 4,741,121 B，SHA-256 `dc71968e7286301af6553e144c52b5b5db55b183c13f444a4f7f6ac04868f208`；
  - `decoder.onnx.data` 4,411,601,920 B，SHA-256 `3543e420c0d806184db5da287fe1a1edc690e19af5c31ed70acdb8ffa0a12f9a`。
- `finalize_int8.py` 额外校验预修补量化记录与 `decoder.onnx` 实际哈希一致，
  并把修补后 `output_model_info` 写回量化记录，避免报告绑定到修补前旧图。

### 2.3 候选隔离与清理

- 候选 eval 目录为仓库外临时目录（INT4：`_vlm_m1/tmp/m36_eval_int4`；
  INT8：`C:\tmp\m36_eval_int8`），内含私有 manifest（标记
  `phase36_candidate_eval_only_not_published`）与
  `eval_model_record.json`（`published=false`）。评估完成后临时目录和
  量化输出目录已删除，仓库仅保留工具源码与冻结 JSON 报告。
- 4B 已发布 manifest 未增加 `int4`/`int8`/`fp32` 变体，仍为 18 个声明
  文件、`active_variant=fp16`、`model_version=1.1.0`；2B manifest 仍为
  SHA-256 `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`。

## 3. Python CPU logits/hidden 数值探针

报告 schema 为 `m36-qwen3vl-4b-quant-logits-report-v1`；`method` 字段显式为
Python ORT CPU-only teacher-forced 探针，
3 个确定性合成 fixture × 4 个前向步（prefill + 3 decode step）= 12 步，
对每个参考前缀步比较 logits 与 `hidden_last_pre_norm`。

| fixture | 参考 greedy 前缀 | INT4 候选 argmax 前缀 | INT8 候选 argmax 前缀 |
| --- | --- | --- | --- |
| `small_96x64_seed20261234` | `[1986,2168,7952,311]` | `[1986,2168,374,311]` | `[1986,2168,7952,311]` |
| `noise_96x64_seed20261235` | `[61819,151645,198,151643]` | `[11690,151645,198,151643]` | `[2753,13,198,151643]` |
| `noise_128x96_seed20261236` | `[1986,2168,4933,279]` | `[1986,2168,374,264]` | `[785,2168,374,264]` |

汇总指标（均锁定在对应冻结报告中）：

| 指标 | INT4 | INT8 |
| --- | --- | --- |
| `top1_match_count` / `top1_agreement` | 8 / 0.666667 | 7 / 0.583333 |
| `logits_max_abs` / `logits_mean_abs` | 8.923828 / 1.154544 | 12.5 / 1.951382 |
| `logits_min_cosine` / `logits_min_top5_overlap` | 0.757682 / 0.8 | 0.429251 / 0.6 |
| `hidden_max_abs` / `hidden_mean_abs` | 85.367188 / 1.763842 | 136.1875 / 2.210842 |
| `hidden_min_cosine` | 0.836150 | 0.630721 |
| FP16 decoder load / 候选 decoder load | 22.966661 s / 4.946867 s | 22.981924 s / 10.467918 s |
| logits 报告大小 / SHA-256 | 19,190 B / `5b4dc8a0…26fdd` | 19,121 B / `1a53e38d…d8fe` |

注意：`hidden` 指标的 `top1_ref/top1_got` 是 hidden 通道索引，不是 token id；
`summary` 中的 `top1_match_count` 只统计 logits 的 argmax token 匹配。两个变体在
`small_96x64` 上 prefill 或 decode 的 hidden top1 也可能不匹配（已在报告
steps 中逐项记录），不能只看 token 一致就宣称隐藏态一致。

## 4. Go runtime CPU/CUDA 严格 EP 对拍与 timing

报告 schema 为 `m36-qwen3vl-4b-quant-runtime-report-v1`；工具
`tools/vlm_m36/qwen3vl4bquantrun` 使用 Go `vision/qwen3vl` + 仓库外 GPU
ORT 1.32.0 DLL（INT4 在本机 RTX 4070 Ti 上完成 CPU/CUDA 双 provider；
INT8 候选 CUDA 加载失败被如实记录，未回退 CPU）。所有报告均强制：

- 严格 EP：CPU provider=`cpu_only`（`CUDAInitialized=false`、
  vision/embed/decoder=cpu）；CUDA provider=`require_gpu`
  （`CUDAInitialized=true`、`StrictEP=true`、vision/decoder=cuda、
  embed=cpu）；session 创建启用 manifest hash verification。
- 5 个 fixture：canonical `small_96x64`（PNG fixture，冻结 3 步 token
  `[1986,2168,7952]`，PromptTokens=86、ImageTokens=70、
  GeneratedTokens=3、PrefillChunks=1、FinishReason=`max_new_tokens`）+
  4 个确定性合成 96×64 fixture（noise/stripes/blocks/gradient，各生成 4 步）。
- 候选 `execution.variant` 必须为 `int4`/`int8`，
  `activation_dtype=float16`、`graph_contract_version="3"`，且
  `model_artifact_id` 绑定候选 eval manifest SHA；baseline 绑定已发布
  FP16 manifest SHA。
- 候选失败若被 `AllowFailure=true` 捕获，记录为 `load_failed`/`run_failed`
  并携带错误，不得伪装成 `passed` 或悄悄切换 provider。

### 4.1 INT4 runtime（报告 26,212 B，SHA-256 `22c3666b…7b5a`）

| provider | 状态 | session init | exact | 中位 wall / prefill / decode（repeat=3） |
| --- | --- | --- | --- | --- |
| baseline CPU | passed | 30.969357 s | 5/5 | 9.831414 s / 5785.9538 ms / 2054.719 ms |
| baseline CUDA | passed | 10.892214 s | 5/5 | 0.138057 s / 48.5712 ms / 68.2773 ms |
| candidate CPU | passed | 9.310814 s | 1/5 | 11.172295 s / 6839.2878 ms / 2362.2805 ms |
| candidate CUDA | passed | 4.960926 s | 1/5 | 0.124107 s / 60.1848 ms / 43.9471 ms |

INT4 候选 CPU 与 CUDA 生成的 token 序列完全一致，但只有 `stripes_96x64_seed20261236`
（`[28715,389,279,2168]`）与 baseline 完全一致；canonical 在第 3 个 token
为 `374` 而非冻结 `7952`。CPU 中位 wall 反而比 FP16 慢（11.17 s vs 9.83 s），
CUDA 中位 wall 仅小幅下降（0.124 s vs 0.138 s，且 prefill 中位 60.18 ms 高于
baseline 48.57 ms，decode 中位 43.95 ms 低于 baseline 68.28 ms）；单机 repeat=3
下不构成可信的加速结论。

### 4.2 INT8 runtime（报告 20,248 B，SHA-256 `475da335…4f84`）

| provider | 状态 | session init | exact | 中位 wall / prefill / decode（repeat=3） |
| --- | --- | --- | --- | --- |
| baseline CPU | passed | 31.144044 s | 5/5 | 9.795977 s / 5801.3343 ms / 2062.0928 ms |
| baseline CUDA | passed | 10.899886 s | 5/5 | 0.139101 s / 47.1995 ms / 70.3992 ms |
| candidate CPU | passed | 11.901805 s | 2/5 | 6.639376 s / 4015.7012 ms / 705.2896 ms |
| candidate CUDA | **load_failed** | — | — | — |

INT8 候选 CPU 的 canonical token 与冻结 `[1986,2168,7952]` 精确一致，且
`stripes_96x64_seed20261236` 也精确；但 noise/blocks/gradient 三例失败
（如 noise 候选 `[1978,13,151645]` 对比 baseline `[61819,151645]`），总计
2/5 exact。CPU 中位 wall 6.64 s（较 FP16 9.80 s 约快 32%），但该速度优势
不能抵消精度门禁与 CUDA 不可用问题。

候选 CUDA 加载失败错误为严格 CUDA EP 校验拒绝 CPU 分配节点
`"cast_out_0009_QuantizeLinear"`（动态量化图 `DynamicQuantizeLinear` 相关），
因此 INT8 只有 CPU-only 证据。错误已原样记录在
`candidate.cuda.error`，`candidate.cuda.status="load_failed"`，未发生 CPU 回退。

### 4.3 报告 limitations（6 条，与冻结 JSON 一致）

1. 候选 decoder 是 Phase 36 临时评估产物，未发布到 4B 模型制品/manifest；
   `adopted=false`，`adoption_status=not_published_evaluation_only`。
2. baseline 是已发布 Phase 35 FP16 manifest-bound 模型；候选复用 FP16
   vision/embed 图，仅用默认 ORT 工具量化 decoder（无校准/QAT 或签署的
   量化精度门禁）。
3. Token parity 覆盖 1 个 canonical 64×96 fixture（3 步冻结 token）+ 4 个
   确定性合成 64×96 fixture（各 4 步 greedy），属于敏感性探针，不是任务质量
   或全模型精度基准。
4. Timing 是单一 Windows x64 RTX 4070 Ti 主机上的 cold-session 单图
   benchmark（manifest hash verification 开启），不测长上下文 prefill、
   多图、并发/吞吐、峰值显存或 CUDA graph capture。
5. 项目 Python 环境 ORT 只有 CPU providers，CUDA 验证只能由 Go runtime
   用外部 GPU ORT DLL 执行；INT8 动态 QOperator 图可能被严格 CUDA EP 拒绝。
6. 候选 CUDA 失败记录为 `load_failed`/`run_failed`，不会静默回退 CPU；
   strict EP fallback 保持禁用。

## 5. 冻结证据与校验

| 报告 | 大小 | SHA-256 |
| --- | --- | --- |
| `tools/vlm_m36/out/logits-report-int4.json` | 19,190 B | `5b4dc8a0e6c2782c8fa369b4711be2e3b9b9645067c2c4bc9c40c32169426fdd` |
| `tools/vlm_m36/out/runtime-report-int4.json` | 26,212 B | `22c3666b1da4a4dc63dac4346e7110b0a3e1fcaf07e44d016e64d8ddc3267b5a` |
| `tools/vlm_m36/out/logits-report-int8.json` | 19,121 B | `1a53e38d2617885ee8cad4a3167bd6eba7c8bd0517b06c8f41a58c82b152d8fe` |
| `tools/vlm_m36/out/runtime-report-int8.json` | 20,248 B | `475da335047678525409d62ea0c2e395510ee494ea77ecedb88b0b143f624f84` |

- 纯 Go 校验器：`tools/vlm_m36/qwen3vl4bquantcheck`，支持两种 schema、
  两 variant，严格封闭 schema/拒绝尾部 JSON，锁定全部报告与候选哈希，
  重算 logits 汇总与 runtime token/usage/timing/benchmark 中位数，并在
  `-manifest` 时绑定 4B manifest（SHA `5d71b019…d782`）。
- 测试：冻结报告 SHA、62 项 INT4 logits mutation、107 项 INT4 runtime
  mutation、38 项 INT8 logits mutation、17 项 INT8 runtime mutation、
  16 项 4B manifest mutation，以及 CLI `-expected-sha256`/manifest 绑定
  路径测试；`go test ./tools/vlm_m36/qwen3vl4bquantcheck`、`go vet`、
  `golangci-lint run ./tools/vlm_m36/...` 均为 0 issues。
- CI：在 Phase 35 校验后新增 Phase 36 步骤，逐份报告锁定 SHA 并在本地
  4B manifest 存在时附加 manifest SHA 绑定；缺失报告/资产时 skip。
- 既有冻结哈希复核未变：4B manifest `5d71b019…d782`、2B manifest
  `671924b9…bb75188`、Phase 34 报告 `c1eb99ec…07cff`、Phase 35 报告
  `671b352f…4306`；未改动 `models/`、`vision/`、`tools/vlm_m1`、M6
  golden、阈值、任何 ONNX/权重或历史报告。

## 6. 下一阶段未实现任务

以下任务在 Phase 36 后仍**未实现**，需后续阶段或签署决策：

1. **量化变体精度门禁/采纳决策**：INT4（top1 8/12、runtime 1/5 exact）与
   INT8（top1 7/12、runtime 2/5 exact、CPU-only）均未达到可采纳标准；
   需决定是否引入校准/QAT、分层量化或新阈值版本，并为量化变体建立可签署
   的精度门禁；在此之前不得将任何量化变体发布到 4B manifest。
2. **CUDA 兼容 INT8 方案**：当前 `quantize_dynamic` QOperator 的
   `DynamicQuantizeLinear` 被严格 CUDA EP 拒绝；需改用 CUDA 兼容 op 集
   （如静态 QDQ/其他量化图）并补齐 GPU 对拍、timing 与误差元件证据。
3. **4B 完整性能基准**：仅完成 5 个 96×64 单图 fixture、cold-session、
   repeat=3 的 CPU/CUDA wall/prefill/decode 计时；仍缺长上下文 prefill、
   多图、并发/吞吐、峰值显存、CUDA graph capture、不同 batch/分辨率与
   `darwin-arm64`/`linux-x64`/CoreML 等平台证据。
4. **4B 任务能力与质量评测**：4B 制品无 `mask_decoder` 权重、无 `<OBJ>`
   token（`ObjTokenID=-1`），仅支持 `image_qa`；OCR、Counting/VQA、
   Referring、mask/segmentation 与人工标注质量评测均缺数据集与签署，
   不得对外声明未验证能力。
5. **2B CUDA 量化复评**：受 Python ORT 无 CUDA provider、2B 源权重已清理
   阻塞；需 GPU 全量 M6 golden/阈值重跑与 manifest/graph-contract bump。
6. **混合 CUDA mask decoder 优化与官方 batch 语义**：Phase 31 实测单 mask
   CPU 解码 18.18 s 占 segmentation 总时延约 96.5%，
   `decoder_batch_size=16`、高分辨率 refine 约 3 GiB
   `[Q,24,2,1024,1024]` FP32 张量；严格 CUDA-only 不可能
   （`If_01905` + 96 个 `Shape` 派生 int64/bool 节点），需单独设计混合
   CUDA 方案并正式定义官方 batch 语义。
7. **完整人工标注数据集与能力签署**：5000 图 COCO benchmark、官方 mask
   AP/AR、80 类、OCR、Referring、Counting-points、VQA、Matting 仍缺 GT/
   资产与签署；需先完成数据集、指标口径与人工质量门禁。
8. **正式任务 API 与 manifest 全能力签署**：需下一代制品 bump 写入
   2B `vlm.safety`、把 `count_box` 纳入 2B `capabilities.tasks`
   （当前 `[detection, segmentation, ocr]`）并重签所有 manifest-bound
   报告；4B 亦需在能力验证后走同版本化签署流程。
9. **评测工程化与资产回归残留**：llama.cpp 基线（缺 `llama-cli`/`*.gguf`）、
   R12 文档、更多 YOLO 变体；`groundingdino`/`groundedsam2`/
   `efficientsam3` 资产回归缺资产；Depth-Anything-3 真实 ONNX 回归受
   静态 518×518 限制；预处理 parity vs OpenCV 需系统 Python 3.10 + cv2。

## 7. 复现入口

- 量化：`python tools/vlm_m36/qwen3vl4bquant/quantize.py --model-dir ../models/vlm/qwen3-vl-4b-onnx --out-dir <临时目录> --variant int4|int8`，
  INT8 再执行 `--record <...>/quantization_record.json` 的
  `python tools/vlm_m36/qwen3vl4bquant/finalize_int8.py`。
- 构造临时 eval 目录：`build_eval_dir.py --model-dir ../models/vlm/qwen3-vl-4b-onnx --quant-dir <临时目录> --out-dir <eval 临时目录> --variant int4|int8`。
- logits 探针：`logits_compare.py`（Python ORT CPU-only）；runtime：
  `go run ./tools/vlm_m36/qwen3vl4bquantrun -baseline-dir ../models/vlm/qwen3-vl-4b-onnx -candidate-dir <eval 临时目录> -variant int4|int8 -ort-lib <GPU ORT DLL> -out tools/vlm_m36/out/runtime-report-<variant>.json -repeat 3`。
- 校验：`go run ./tools/vlm_m36/qwen3vl4bquantcheck -report tools/vlm_m36/out/<report>.json -expected-sha256 <冻结 SHA> [-manifest ../models/vlm/qwen3-vl-4b-onnx/manifest.json -expected-manifest-sha256 5d71b019…d782]`。
- 注意：临时量化产物与 eval 目录在 Phase 36 评估后已删除；复现需重新生成，且 INT8 CUDA 预期仍会被严格 EP 拒绝直到第 6 节第 2 项解决。
