# ADR 0037: Qwen3-VL-4B Decoder INT4/INT8 量化候选评估、CPU/CUDA 严格 EP 对拍与未采纳决策

- **状态**：Accepted
- **日期**：2026-12-31
- **适用阶段**：Phase 36（落地 Phase 35 §4 第 1 项中的 4B INT8/INT4 量化候选评估与单机基础性能基准部分）

## 背景

Phase 34/35 已交付 Qwen3-VL-4B-Instruct FP16 ONNX 制品与 CPU/CUDA
双 EP 对拍（4B manifest SHA-256
`5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782`，
`model_version=1.1.0`，`active_variant=fp16`）。Phase 35 报告 §4 第 1 项
明确列出“4B INT8/INT4 量化变体与完整性能基准”尚未实施；同时要求
不得改写 Phase 34/35 冻结报告、2B manifest/报告或任何既有冻结哈希。

本轮目标是在**不发布、不采纳任何量化变体**的前提下，用默认可用的
ORT 量化工具生成临时候选图，补齐两类量化候选的：

1. Python CPU ORT 的 teacher-forced logits/hidden 数值探针（3 个确定性
   合成 fixture × 4 个前向步 = 12 步）；
2. Go 运行时 `vision/qwen3vl` 的 CPU/CUDA 严格 EP greedy token 对拍与
   单图 cold-session timing（1 个冻结 canonical fixture + 4 个确定性
   合成 96×64 fixture，每 provider 重复 3 次 benchmark）。

## 决策

### 1. 量化与评估全部落在仓库外临时目录，不修改已发布制品

- 不修改 `models/vlm/qwen3-vl-4b-onnx/manifest.json`（SHA-256
  `5d71b019…d782` 保持不变）、不写入 `int4/`/`int8/` 变体、不把
  `quantization.active_variant` 从 `fp16` 改成其他值。
- 量化候选、临时 eval 模型目录均放在仓库外 `_vlm_m1/tmp/` 或
  `C:\tmp\`；评估结束后删除临时大文件，仓库只冻结 JSON 证据报告与
  可复现工具源码。
- 候选 eval 目录使用私有 manifest 与 `eval_model_record.json`
  （`published=false`，`schema=m36-qwen3vl-4b-eval-model-record-v1`），
  manifest 的验证报告标记为 `phase36_candidate_eval_only_not_published`。
  运行时候选通过显式 `cfg.Variant="int4"` 或 `"int8"` 选择，baseline
  始终是已发布 FP16 manifest-bound 模型（`cfg.Variant="fp16"`）。

### 2. 两种候选量化配方

- **INT4 (`int4-decoder`)**：使用 ORT `MatMulNBitsQuantizer` 默认
  weight-only RTN 设置，`bits=4`、`block_size=128`、
  `symmetric=true`；排除 LM head `MatMul_03783`，不做校准或 QAT。
  - 源：`fp16/decoder.onnx`（765,660 B，SHA-256 `fbeaa4a7…f636e`）+
    `decoder.onnx.data`（8,044,544,000 B，SHA-256 `40b4528e…89cf7`）。
  - 产出：`decoder.onnx` 449,679 B（SHA-256 `78ed8130…82bbe`）+
    `decoder.onnx.data` 2,651,714,560 B（SHA-256 `e0329fde…feba8`）。
  - 临时 eval manifest SHA-256
    `bc8862344063c540de7d270868a6cf3343362497247d322466704fee729a4ab0`
    （15,006 B）。
- **INT8 (`int8-dynamic`)**：使用 ORT `quantize_dynamic`，仅量化
  `MatMul`，`weight_type=QUInt8`、`per_channel=true`、动态 uint8
  激活，排除 `MatMul_03783`；再复用未修改的
  `tools/vlm_m4/04_patch_int8_fp16.py` 修补 FP16 图与动态量化算子的
  类型不匹配（新增 144 个 DQL 输入 Cast、252 个 scale Mul 输入 Cast、
  修正 252 个 MatMulInteger 输出 Cast 并补 252 个 FP16 输出 Cast，
  共 648 个节点）。
  - Phase 36 新增薄包装 `tools/vlm_m36/qwen3vl4bquant/finalize_int8.py`：
    调用既有 M4 修补脚本后重新计算并写回最终
    `quantization_record.output_model_info`（既有 M4 脚本只记录修补前
    哈希，不足以绑定实际被评估的修补后产物）。
  - 产出：`decoder.onnx` 4,741,121 B（SHA-256 `dc71968e…8f208`）+
    `decoder.onnx.data` 4,411,601,920 B（SHA-256 `3543e420…12f9a`）。
  - 临时 eval manifest SHA-256
    `0d6da88bdabd55c7d31cb3847040203618bfc04cd14f1504018fb9d99dc79702`
    （15,007 B）。

### 3. 四份独立冻结报告与纯 Go 校验门禁

- 新增 4 份独立报告（均不覆盖任何历史报告）：
  1. `tools/vlm_m36/out/logits-report-int4.json`（19,190 B，SHA-256
     `5b4dc8a0e6c2782c8fa369b4711be2e3b9b9645067c2c4bc9c40c32169426fdd`）；
  2. `tools/vlm_m36/out/runtime-report-int4.json`（26,212 B，SHA-256
     `22c3666b1da4a4dc63dac4346e7110b0a3e1fcaf07e44d016e64d8ddc3267b5a`）；
  3. `tools/vlm_m36/out/logits-report-int8.json`（19,121 B，SHA-256
     `1a53e38d2617885ee8cad4a3167bd6eba7c8bd0517b06c8f41a58c82b152d8fe`）；
  4. `tools/vlm_m36/out/runtime-report-int8.json`（20,248 B，SHA-256
     `475da335047678525409d62ea0c2e395510ee494ea77ecedb88b0b143f624f84`）。
- 新增纯 Go `tools/vlm_m36/qwen3vl4bquantcheck`：以 `peekSchema` 分派
  两种 schema，严格 `DisallowUnknownFields()` 并拒绝尾部 JSON；锁定
  4 份报告对应 SHA、源/候选 manifest 与解码器哈希、3×4 步 logits 探针
  汇总重算、5 fixture runtime token/usage/timing/benchmark 中位数重算、
  limitations 披露关键词、evaluation-only 标志；传入
  `-manifest` 时绑定未变的 4B manifest（18 个声明文件、无
  `int4/`/`int8/`/`fp32/` 路径、Phase 34/35 报告摘要、`active_variant=fp16`）。
- 测试覆盖：冻结报告 SHA 锁定、62 项 INT4 logits mutation、107 项 INT4
  runtime mutation、38 项 INT8 logits mutation、17 项 INT8 runtime
  mutation、16 项 4B manifest mutation、封闭 schema/尾部 JSON、
  `-expected-sha256` 与 manifest binding CLI 路径。
- CI 在 Phase 35 步骤之后新增 Phase 36 校验步骤：四份报告逐份检查，
  缺失则 skip；存在时以对应冻结 SHA 校验，并在本地 4B manifest 存在
  时附加 manifest SHA 锁定绑定。

### 4. 不采纳/不发布结论（诚实记录）

- **INT4**：Python logits top1 一致率 8/12（0.666667），`logits_min_cosine=0.757682`、
  `hidden_max_abs=85.3671875`；Go runtime 两 provider 仅 1/5 fixture
  exact，canonical fixture 与冻结 token `[1986,2168,7952]` 在第 3 位
  分歧（候选 `374` 而非 `7952`），不满足任何可签署精度门禁。
- **INT8**：虽然 Go runtime canonical 3 步 token 与冻结值精确一致，且
  CPU timing 优于 FP16，但 Python logits top1 一致率仅 7/12
  （0.583333）、`logits_min_cosine=0.429251`、`hidden_max_abs=136.1875`，
  Go runtime 仅 2/5 fixture exact；同时动态 QOperator 的
  `DynamicQuantizeLinear` 被严格 CUDA EP 拒绝，GPU 路径
  `load_failed`，不满足 CUDA 制品要求。
- 因此两份量化候选均保持 `candidate_published=false`、
  `adopted=false`，`adoption_status` 分别为
  `evaluated_not_published`（logits）与 `not_published_evaluation_only`
  （runtime）；后续若采纳量化，必须重新设计精度阈值/校准方案、修正
  CUDA 兼容性、更新 manifest 版本并重签所有 manifest-bound 门禁。

## 后果

- 4B 量化候选的数值精度风险与 CUDA 兼容性被量化为可复核的冻结证据，
  而不是仅凭单 fixture 宣称“量化可用”；已发布 4B FP16 制品与所有历史
  报告/哈希保持字节不变。
- 两份 JSON 报告记录了临时 eval 目录的绝对路径，但校验器只绑定其
  variant 路径后缀与内容哈希；临时目录已在评估后删除，复现需按脚本
  重新从已发布 FP16 制品生成候选。
- 本阶段未实现：可签署的量化精度门禁/校准或 QAT、CUDA 兼容 INT8
  op 集、完整性能基准（长上下文、多图、并发吞吐、峰值显存、CUDA
  graph capture、跨平台）、4B 任务能力与人工评测、2B CUDA 量化复评等。
