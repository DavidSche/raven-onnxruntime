# ADR 0056: WeVisOne-VL-2B CUDA kernel 内部机制验证（toy 图 26/26 门禁，纯诊断未采纳、未改生产代码）

- **状态**：Accepted
- **日期**：2027-01-01
- **适用阶段**：Phase 55（定位 Phase 51/52/53 观测到的 CUDA capacity-shaped 数值差异的 kernel 级机制；不修改已发布制品、ONNX 图、权重、manifest、M6 golden、阈值与 Phase 1–54 冻结报告）

## 背景

1. Phase 51 发现 2B prefill 的 CUDA 结果随 attention mask 长度（KV capacity，32 对齐）变化：同 mod 32 的 292/772 与 260 逐位相同，261/355 则非 exact；CPU 在五个 capacity 上全部 exact。Phase 52/53 进一步确认差异来自 decoder provider delta、`EmbedOnGPU` 中性、chunk 归因，但均未能回答“**graph 中哪一步、因何机制**产生 capacity 依赖的 fp16 舍入差”。
2. 公开的 2B fp16 decoder 图 (contract v3) 中 attention 链为 `FusedMatMul(QK^T+scale)` → `Add(mask)` → `Cast(fp16→fp32)` → `Softmax(fp32)` → `Cast(fp32→fp16)` → `MatMul(probs16 @ v)`；PV MatMul 的收缩维 K 正好等于 padded KV capacity C，且 ORT CUDA EP 按 K 选择不同 CUTLASS/Ampere GEMM kernel 变体。
3. 约束：Phase 55 是**纯诊断**，`production_code_changed=false`；新增独立版本化目录 `tools/vlm_m55/`，所有 toy ONNX 图与临时 profile 产物写在仓库外（`C:/tmp/p55toy`、临时目录），不产出大体积仓库制品；`vision/vlm` 生产代码零改动，历史 m5/m6 source manifest 保持冻结未重算；published 2B manifest 保持 `671924b9…75188`（contract v3）。

## 决策

### 1. 实验设计：四个规范 toy 图 + 真实图形状佐证

- **toy 图（`tools/vlm_m55/01_build_toy_models.py`，SHA-256 `4209756f…bb98`，opset 13 / ir_version 9）**：
  - `softmax_toy.onnx`（123 B）：单个 `Softmax(axis=4)`，输入 `[1,8,2,260,C]` fp32，capacity 列 `c>=260` 掩码为 `-10000`（与 attention 链 mask 一致，padded 概率严格为 0）；
  - `attn_toy3.onnx`（562 B）：完整 attention 链（QK^T+scale 0.08838834764831845 + mask + Cast fp32 + Softmax + Cast fp16 + PV MatMul），输出 `out`(fp16)、`logits`(fp32)、`probs16`(fp16)；
  - `mm_toy.onnx`（147 B）：独立 batched PV MatMul `[1,8,2,260,C] @ [1,8,1,C,128]`，仅 K=C 变化；
  - `gemm_fixed_lda.onnx`（184 B）：2D `Gemm(transA=1)`，`a[C,260]` × `b[C,128]`，leading dimensions 固定 260×128，仅 K=C 变化。
- **同一 Go ORT 进程**内对每个 toy 模型同时建 CPU EP oracle session（同一 engine、不 append EP）与 CUDA EP session（`cuda_provider_options={"use_tf32":"0"}`，ORT 1.32.0），sweep C=260..788，对 C=260 基线做逐位/数值对比、padded tail probability/logit 检查、合成 tail 扰动、全 1 退化输入、同 session repeat / rerun / fresh-session 确定性、CUDA 位等价类划分。
- **ncu 佐证**：Nsight Compute `2023.2.2.0 (build 33188574)` 采集 toy Softmax 9 launch 与 toy PV MatMul 25 launch 的 `launch__grid_size/block_size/shared_mem_per_block_allocated/registers_per_thread`。
- **真实 2B fp16 图**：打开 published contract v3 artifact，在 GPU 上对 golden fixture `multi_5obj_480x480` 跑 `BenchmarkPrefillDiagnostics`（`max_new_tokens={1,2,33,96,513}`），解析 ORT profiler JSON，确认 28 层中 FusedMatMul/Softmax/PV MatMul 的张量形状携带 attention_mask/KV capacity C（260/261/292/355/772）。**toy 图证明机制；真实图只做形状/dispatch 一致性证据。**

### 2. 机制结论（`analysis.confirmed_mechanism`）

- **唯一 capacity 依赖的数值差来源 = 第二个 attention MatMul（PV）**：其收缩维 K 等于 padded KV capacity C；ORT CUDA EP 按 K 派发不同 CUTLASS/Ampere fp16 GEMM 变体，这些变体以不同归约顺序/tile 方案累加 K，产生确定性的 fp16 ULP 级差（toy 实测 attention PV `max_abs=0.0009765625`、独立 PV sweep `max_abs=0.0078125`）。
- **排除的假设（全部 refuted）**：① 单算子 Softmax 或其 cast-softmax 路径是唯一差异来源——单算子 CUDA 全 9 capacity 逐位不变、attention logits/probs16 前缀全部逐位不变；② padded KV tail 分配了非零概率质量——tail probability 严格 0、tail logit 严格 `-10000`；③ CPU GEMM 也 capacity 敏感——CPU PV/2D Gemm 全部逐位不变；④ 非确定性噪声或 session 污染——8/8 确定性检查通过（6 项 exact + 2 项预期 CPU↔CUDA divergent）。
- **K 是枢轴**：固定 K=260 而改变输出 M 维（探针 12）差异放大到 ~0.045 且无位等价；固定 leading dims 只变 K 的 2D Gemm（`gemm_fixed_lda.onnx`）上 CPU 全部 exact、CUDA 随 K 变化（`max_abs=0.00390625`），证实是 CUDA GEMM kernel 选择效应而非图形状伪影。
- **位等价类与 kernel 并非假定一一对应**：CUDA PV sweep 25 capacity 划为 11 个位等价类（28/300 equal pairs），与 ncu 4 个 distinct GEMM kernel 变体相关但不同 K-tail/alignment/path 下同一 kernel 名亦可能给出不同位模式；因此不以 kernel identity 作为位相等的证明。
- **真实图与 Phase 51/52 一致性引用**：真实 2B profile 的 mask 长度 260/261/292/355/772 与 Phase 51 capacity sweep 一致；其中 260/292/772 同 mod32=4 且落在 toy PV 基线位等价类 `[260,292,772]`。Phase 55 不重跑 Phase 51 logits/KV 数值，也不重跑 Phase 52，故 Phase 51/52 仅作一致性参考、不做因果重归因。

### 3. 容差与判定（显式声明）

- capacity 敏感性门禁采用**显式固定绝对包络**：attention/PV `<= 0.02`、2D Gemm `<= 0.01`，容纳这些 toy 输出量级下实测的 1–2 个 fp16 ULP（实测 0.0009765625 / 0.0078125 / 0.00390625）；不采用零差异或更紧的 `1e-4` 阈值。该口径已写入报告 `limitations[6]` 与各门禁描述。
- **诚实记录**：首轮 draft 曾因 toy Softmax padding 列填正弦导致 `softmax_cuda_capacity_invariant` 失败、并以 `1e-4` 阈值导致 attention/PV 与 gemm 门禁失败（21/26）；修正为 mask 语义 `-10000`、显式声明上述包络、将 tail 门禁改为按名 case 语义、并同步 `confirmed` 文案后整轮重跑，最终冻结报告由 runner 直接写出（未手改 JSON）。
- 最终 `adoption_status="diagnostic_evidence_only_not_adopted"`、`recommended` 保持已发布 2B fp16 contract v3 制品与全部既有阈值不变；capacity 依赖的 CUDA fp16 PV MatMul 舍入视为可解释的 kernel-dispatch 机制而非新增门禁。

### 4. 冻结报告、源码清单与门禁

- 冻结报告：`tools/vlm_m55/out/phase55_cuda_kernel_internal_mechanism.json`，**77,282 B / SHA-256 `444829e4d3ef9360cc529ebcf8ab7e750b58bcaf13af4391a8c59254b7ff62d6`**，`generated_at=2027-01-01T14:45:35Z`，schema `m55-cuda-kernel-verification-report-v1`、report_type `vlm_m55_cuda_kernel_internal_mechanism`、runner_prefix `cudakernel:`；**26/26 gate、`gate_all_passed=true`**。
- 源码清单：`tools/vlm_m55/02_hash_sources.py` 生成 `tools/vlm_m55/out/phase55_source_manifest.txt`（schema `phase55-cuda-kernel-internal-mechanism-source-manifest-v1`、roots 仅 `tools/vlm_m55`（因 `vision/vlm` 零改动）、suffixes `.go,.py`、排除自引用 `cudakernelcheck`）：**8 文件 / 2,880 行**，1,022 B，SHA-256 `7bc7086d70bf2a6eca902225ffd00f4afebae3f513da010033ee642617807f0f`，aggregate `f300ad53effe17e41bf3a789ff9a3bf18abacd8477eb25311a74b9b5f98d6523`。
- runner 拆分：`tools/vlm_m55/cudakernel/{main.go,num.go,experiments.go,ncu.go,realprofile.go,gates.go}`；纯 Go checker：`tools/vlm_m55/cudakernelcheck`（无 CGO / 无 Python/onnxruntime/ORT DLL/GPU 依赖，fatal prefix `cudakernelcheck:`），严格 `DisallowUnknownFields` + 拒绝尾随 JSON + CR/字节长度/SHA 校验；重算软/硬结构不变量、26 门禁 ID/顺序/详情/summary、ncu launch/去重/形状、真实 profile 形状/sha/容量、tail/determinism/gemm/pairwise 语义、analysis 关键词、source manifest 头部/排序/suffix/root/自引用/aggregate/逐文件哈希与行数；支持 `-report/-expected-sha256/-source-manifest/-repo-root/-manifest`（published 2B manifest SHA 绑定）。`main_test.go` 覆盖 ~100 项报告 semantic mutation、10 项 source manifest 篡改、5 项冻结报告字节篡改、未知字段/尾随 JSON 拒绝与端到端 `run()`。
- CI 在 Phase 54 段后、ORT multi-DLL matrix 段前新增 Phase 55 条件步骤：报告缺失 skip；存在时绑定冻结 SHA、source manifest、`-repo-root .`，本地 2B manifest 存在时追加 `-manifest`。
- `.golangci.yml` 未新增 Phase 55 豁免。

## 后果

- 正面：用四个确定性 toy ONNX 图 + ncu kernel 元数据 + 真实 2B profile 形状佐证，首次把 Phase 51/52/53 的 CUDA capacity 依赖差异定位到 **PV MatMul 的 K=capacity 收缩维及 ORT CUDA EP GEMM kernel 选择**，排除了 Softmax 单算子、tail 非零质量、CPU 共享漂移与非确定性噪声四种假设；建立冻结报告 + source manifest + 纯 Go checker + CI 门禁。
- 负面/未解决：机制仅在 toy 图上完整证明，真实 2B 图只做形状/dispatch 一致性证据（ORT Node profiler 不暴露实际 CUDA GEMM kernel 名，Phase 55 不重跑 Phase 51/52）；未逆向 SASS 或 instrument CUTLASS 内部，累加顺序/tile/K-tail 处理由位模式与 ncu 元数据推断；仅单 Windows x64 主机（RTX 4070 Ti 12 GiB、driver 621.47、ORT 1.32.0），未覆盖 4B、量化变体、其他 GPU/驱动/ORT 版本/平台、更长上下文或更多 chunk 尺寸；ncu 仅采集 launch 级 4 项指标。12 条 limitations 全文见报告。
- 未改变：`vision/vlm/**`（含 `imageproc`、`benchmark_*`）生产代码零改动、`production_code_changed=false`；`vision/wevisone`、`vision/qwen3vl`、`vision/vlm/eval`、`ort`、`vendor/`、`models/`、tokenizer、M6 golden、阈值、Phase 1–54 冻结报告与历史 m5/m6 源码清单均未改；published 2B/4B manifest 仍 contract v3，候选 v4 仍在仓库外未发布。
