# Phase 55 报告：WeVisOne-VL-2B CUDA kernel 内部机制验证（toy 图机制证明 + 真实图形状佐证，纯诊断未采纳）

- **日期**：2027-01-01
- **范围**：在四个仓库外确定性 toy ONNX 图（`softmax_toy.onnx`、`attn_toy3.onnx`、`mm_toy.onnx`、`gemm_fixed_lda.onnx`）上以 CPU EP oracle session 与 CUDA EP session（`use_tf32=0`）同进程对拍，隔离并证明 Phase 51/52/53 观测到的 CUDA capacity-shaped 数值差异的 kernel 级机制；Nsight Compute 采集 Softmax/PV MatMul launch 元数据；对 published 2B fp16 contract v3 artifact 在 golden fixture `multi_5obj_480x480` 上采集 5 个 `max_new_tokens` 的真实 decoder profile 形状作佐证；建立冻结报告、source manifest、纯 Go checker、ADR 与 CI 校验。
- **结论（纯诊断、未改生产）**：`production_code_changed=false`、`adoption_status=diagnostic_evidence_only_not_adopted`；26/26 门禁通过、`gate_all_passed=true`。唯一 capacity 依赖的数值差异来自**第二个 attention MatMul（PV `probs16 @ v`）的收缩维 K=capacity**：ORT CUDA EP 按 K 派发不同 CUTLASS/Ampere fp16 GEMM kernel 变体，产生确定性 fp16 ULP 级差（toy PV `max_abs=0.0009765625`、独立 PV sweep `0.0078125`、2D Gemm `0.00390625`）；单算子 Softmax、QK^T+softmax 链前缀、CPU PV/2D Gemm、tail 概率质量与非确定性噪声均被排除。

## 1. 总体结果

- 环境：`windows/amd64`、24 logical CPUs、Go 1.26.2、NVIDIA GeForce RTX 4070 Ti 12,282 MiB、driver 621.47、ONNX Runtime 1.32.0、CUDA EP `use_tf32=0`；Nsight Compute `2023.2.2.0 (build 33188574)`。
- toy 图：位于仓库外 `C:/tmp/p55toy`，由 `tools/vlm_m55/01_build_toy_models.py`（SHA-256 `4209756f…bb98`）确定性生成；4 个图均经嵌入 SHA-256 与字节数校验（123 / 562 / 147 / 184 B）。
- 冻结报告：`tools/vlm_m55/out/phase55_cuda_kernel_internal_mechanism.json`，**77,282 B / SHA-256 `444829e4d3ef9360cc529ebcf8ab7e750b58bcaf13af4391a8c59254b7ff62d6`**，`generated_at=2027-01-01T14:45:35Z`，schema `m55-cuda-kernel-verification-report-v1`。
- 源码清单：`tools/vlm_m55/out/phase55_source_manifest.txt`，**8 文件 / 2,880 行**，1,022 B / SHA-256 `7bc7086d70bf2a6eca902225ffd00f4afebae3f513da010033ee642617807f0f`，aggregate `f300ad53effe17e41bf3a789ff9a3bf18abacd8477eb25311a74b9b5f98d6523`；roots 仅 `tools/vlm_m55`（`vision/vlm` 零改动）。
- published 2B 绑定：manifest `671924b9…75188`（19,618 B，contract v3）、decoder `bfae902a…fa26`（540,302 B）、fixture `4178b172…33b6`（3,409 B）、golden JSON `16dd06cf…f99a`（336,271 B）；golden case `multi_5obj_480x480`，prompt=260 / image=225。

### 1.1 汇总指标

| 实验（toy / 真实） | capacity 数 / 规模 | 关键实测 | 结论 |
| --- | ---: | --- | --- |
| `softmax_toy.onnx`（单算子 Softmax，padding 列 mask `-10000`） | 9（260…772） | CUDA 全部 `max_abs=0`、`exact=1,081,600/1,081,600`；CPU 同；CPU↔CUDA `max=4.6566128730773926e-09` | 单算子 Softmax 无 capacity 依赖 |
| `attn_toy3.onnx`（完整 attention 链） | 9 | logits/probs16 前缀 CUDA+CPU 全部 `max=0`、`1,081,600/1,081,600`；tail prob=0、tail logit=-10000；CUDA PV 3 exact / 6 nonexact、`max=0.0009765625`；CPU PV 全 exact `532,480/532,480` | 差异只在 PV 输出 |
| `mm_toy.onnx`（独立 batched PV MatMul） | 25（260…788） | CPU 全 exact（`max=0`）；CUDA `max=0.0078125`、3 exact / 22 nonexact；同 C CPU↔CUDA 25/25 行全 divergent（`max=0.0078125`）；11 个位等价类、28/300 equal pairs | K=capacity 的 CUDA GEMM 敏感 |
| `tail_perturbation`（C=276） | 6 named cases | zero-tail vs C=260 `max=0.0009765625`、`532,463/532,480`；2 个 unit-zero tail 对逐位同 zero-tail；1 个 unit-unit 非零 `max=16.0078125`；3 个非有限 case 全 532,480 NaN | padded K 位置被 kernel 读取；零乘积无贡献，NaN/Inf 传播 |
| `degenerate_ones` | 15 | CUDA 与 CPU 全部 `max=0`、`532,480/532,480`；`all_exact=true` | 全等项归约顺序在该特例下不敏感 |
| `determinism` | 8 checks | 6 项 bit-exact（in-session repeat、sweep-vs-rerun、fresh session）；2 项预期 CPU↔CUDA divergent（`max=0.0078125`） | 结果确定性；非噪声 |
| `gemm_fixed_lda.onnx`（2D `Gemm(transA=1)`，固定 LDA） | 16 | CPU 全 exact（`33,280/33,280`、`max=0`）；CUDA 5 exact / 11 nonexact、`max=0.00390625`；CPU↔CUDA 16/16 行 divergent | capacity 敏感性是 CUDA GEMM kernel 选择效应 |
| ncu（Softmax / PV MatMul） | 9 / 25 launches | Softmax 2 个 distinct kernel（`softmax_warp_forward<float,float,float,(int)9/10,(bool)0>`，block `(32,4,1)` grid `(1040,1,1)` smem 1024 regs 40/55）；PV MatMul 4 个 distinct GEMM 变体 | kernel 派发随 K 变化 |
| 真实 2B fp16 decoder profiles | 5 个 `max_new_tokens`（1/2/33/96/513） | mask/KV capacity `[260, 261, 292, 355, 772]`；28 层 Softmax/FusedMatMul/PV MatMul 节点数各 28；形状携带 C；260/292/772 同 mod32=4 且落 toy 基线类 `[260,292,772]` | 真实图走同一形状/dispatch 链；仅形状佐证 |

### 1.2 逐组实测

- **Softmax toy**：9 个 capacity（260, 261, 262, 288, 292, 293, 320, 355, 772），CUDA 与 CPU 对 C=260 基线均 `max_abs=0`、`exact_bits=1,081,600/1,081,600`；CPU↔CUDA 恒 `max_abs=4.6566128730773926e-09`、`exact=452,888/1,081,600`（provider 固有差，不随 C 变化）。
- **Attention toy**（输出 532,480 bits；logits/probs16 各 1,081,600 bits）：
  - CUDA PV：C=260 `0/532480`、261 `0.00048828125/532346`、262 `0.0009765625/532339`、288 `0.0009765625/532331`、292 `0/532480`、293 `0.00048828125/532346`、320 `0.0009765625/532331`、355 `0.0009765625/532352`、772 `0/532480`。
  - CPU PV：全部 9 行 `0/532480`；CUDA 与 CPU 的 logits/probs16 全部 exact；所有 capacity>260 时 tail logit 恒 `-10000`、tail prob `max=0/nonzero=0`。
- **PV MatMul toy（25 capacities，532,480 bits/行）**：
  - CPU 对 C=260 全 `0/532480`；CUDA 对 C=260 仅 `[260,292,772]` 为 exact，其余有 4 种非零差：`0.000244140625`（268/300/780）、`0.0009765625`（276/308/788）、`0.00390625`（261/262/263/284/293/355）、`0.0078125`（264/265/272/280/288/296/304/320/776/784）；`max=0.0078125`。
  - CPU↔CUDA 25/25 行 divergent（`max=0.0078125`，exact 计数 531,281–531,332）；C=260 已有 `531,287/532,480` 位差。
  - 位等价类（11 类，28/300 pairs）：`[260,292,772]`、`[261,293]`、`[262]`、`[263]`、`[264,272,280]`、`[265]`、`[268,300,780]`、`[276,308,788]`、`[284]`、`[288,296,304,320,776,784]`、`[355]`。
- **Tail perturbation（C=276）**：zero-tail vs baseline `0.0009765625`、`532,463/532,480`；`p_tail_one_v_tail_zero` 与 `p_tail_zero_v_tail_one` 对 zero-tail 逐位相同（`0/532480`）；`p_tail_one_v_tail_one` 对 zero-tail `max=16.0078125`、`exact=0`；`p_tail_nan_v_tail_zero` / `p_tail_posinf_v_tail_zero` / `p_tail_zero_v_tail_nan` 全部 `nan_count=532,480`、`finite_count=0`。
- **Fixed-LDA 2D Gemm（16 capacities，33,280 bits/行）**：CPU 全 `0/33280`；CUDA 仅 C=260/268/276/292/300 五个 exact（`0/33280`），261/262/264/272/280/288/320/355/772 等 11 行非 exact（`0.00390625`，exact 计数：261 `33274`、262 `33271`、264/272/280/288/320 `33268`、355 `33273`、772/784/788 `24023`）；CPU↔CUDA 恒 `0.00390625`（772/784/788 的 exact 降至 24,033，其余 33,206–33,209）。
- **ncu kernel 元数据**：
  - Softmax 9 launch：C=260…355 为 `softmax_warp_forward<float,float,float,(int)9,(bool)0>` block `(32,4,1)` grid `(1040,1,1)` smem 1024 regs 40；C=772 为 `(int)10` 变体、regs 55（block/grid/smem 同）。
  - PV MatMul 25 launch、4 个 distinct 变体：`cutlass_80_tensorop_f16_s16816gemm_f16_128x64_64x3_nn_align2`（block `(128,1,1)` grid `(5,1,16)` smem 74752 regs 152）、`cutlass_75_tensorop_f16_s1688gemm_f16_128x64_nn_align1`（grid `(5,1,16)` smem 25600 regs 158）、`ampere_fp16_s1688gemm_fp16_128x128_ldg8_f2f_stages_32x1_nn`（grid `(1,3,16)` smem 33792 regs 234）、`cutlass_80_tensorop_f16_s16816gemm_f16_128x128_32x4_nn_align2`（grid `(3,1,16)` smem 66560 regs 220）。
- **真实 2B profile**：5 行 `max_new_tokens` / `attention_mask_length` / `kv_storage_len` 分别 `1/260/260`、`2/261/261`、`33/292/292`、`96/355/355`、`513/772/772`；每行 `prompt_tokens=260`、`image_tokens=225`、`decoder_profile_events=2709`、`decoder_profile_bytes≈1,700,349–1,702,934`、Softmax/FusedMatMul/PV MatMul 节点各 28。形状：Softmax input fp32 `[1,8,2,260,C]`；FusedMatMul q fp16 `[1,8,2,260,128]` × k `[1,8,1,C,128]` → `[1,8,2,260,C]`；PV p fp16 `[1,8,2,260,C]` × v `[1,8,1,C,128]` → `[1,8,2,260,128]`。解析后临时 profile 目录已删除（`profile_dir_removed=true`）。

## 2. 实现与门禁

- runner：`tools/vlm_m55/cudakernel/`（`main.go` 类型/常量/IO/host、`num.go` 数值/位统计、`experiments.go` toy 探针与 sweep/tail/pairwise/determinism/gemm、`ncu.go` ncu CSV 表头定位与解析、`realprofile.go` 真实 profile 采集/解析、`gates.go` 分析/26 门禁/报告写出）；`01_build_toy_models.py` 生成 4 个 toy 图写到仓库外。
- 26 门禁（全部通过）：`toy_models_verified(models=4)`、`builder_script_verified(4209756f…bb98)`、`host_metadata_present`、`softmax_cuda_capacity_invariant(rows=9)`、`attention_rows_complete(rows=9)`、`attention_logits_probs_prefix_bitwise`、`attention_tail_probabilities_zero`、`attention_cpu_pv_capacity_invariant`、`attention_cuda_pv_capacity_sensitive(exact=3 nonexact=6 max=0.0009765625)`、`matmul_rows_complete(rows=25)`、`matmul_cpu_capacity_invariant`、`matmul_cuda_capacity_sensitive(exact=3 nonexact=22 max=0.0078125)`、`matmul_pairwise_classes_valid(classes=11 equal_pairs=28/300)`、`matmul_cpu_cuda_provider_divergent(divergent_rows=25)`、`tail_perturbation_recorded(unit_zero_exact=2 both_one_nonzero=1 nan_cases=3)`、`degenerate_ones_bit_exact(rows=15)`、`determinism_checks(exact=6 divergent=2)`、`gemm_fixed_lda_cpu_invariant(rows=16)`、`gemm_fixed_lda_cuda_k_sensitive(exact=5 nonexact=11 max=0.00390625)`、`ncu_softmax_launches_complete(launches=9 distinct=2)`、`ncu_matmul_launches_complete(launches=25 distinct=4)`、`real_model_artifact_binding(prompt=260 image=225)`、`real_model_profiles_capacity_shapes(masks=[260 261 292 355 772])`、`real_masks_align_phase51_mod32_and_toy_class(baseline_class=[260 292 772])`、`real_profile_temp_cleaned`、`config_provenance_recorded`。
- **显式容差声明**：attention/PV `<= 0.02`、2D Gemm `<= 0.01`（容纳 toy 量级下 1–2 个 fp16 ULP），写入 `limitations[6]` 与门禁描述；`analysis.confirmed_mechanism` 使用实测值（`0.0009765625` / `0.0078125`）并措辞为 “one or a few fp16 ULPs”。
- **诚实记录（runner 修正与整轮重跑）**：首轮 draft 21/26，5 个失败门禁根因：toy Softmax padding 列用正弦填充（改为与 attention 链一致的 `-10000` mask 语义）、`1e-4` 阈值未容纳 fp16 ULP（改为显式声明包络）、tail 门禁未按 6 个命名 case 的语义判定（重写为 unit-zero/both-one/nan 三类按名检查）、`confirmed` 文案精度声明；修正后由 runner 端到端整轮重跑直接写出冻结报告（未手改 JSON）。
- source manifest：`tools/vlm_m55/02_hash_sources.py` 生成 `phase55_source_manifest.txt`（schema `phase55-cuda-kernel-internal-mechanism-source-manifest-v1`、roots `tools/vlm_m55`、suffixes `.go,.py`、排除自引用 `cudakernelcheck`）；8 文件 / 2,880 行、1,022 B、SHA `7bc7086d70bf2a6eca902225ffd00f4afebae3f513da010033ee642617807f0f`、aggregate `f300ad53…6523`。
- 纯 Go checker `tools/vlm_m55/cudakernelcheck`（无 CGO、无 Python/onnxruntime/ORT DLL/GPU 依赖；fatal prefix `cudakernelcheck:`）：严格 `DisallowUnknownFields` + 拒绝尾随 JSON；校验冻结报告字节数/无 CR/结尾 LF/SHA 与 `-expected-sha256`；校验 schema/report_type/runner_prefix/time/method 关键词、host/config、4 toy 模型哈希/字节/容量数组/provider 选项/ORT 与 ncu 版本；重算 softmax/attention/matmul/tail/degenerate/determinism/gemm/ncu/real-model 的结构与一致性不变量（含计数、极值包络、位等价类划分与 equal_pairs、CPU↔CUDA 分歧、ncu launch 连续性与 distinct 集合、真实 profile 形状/节点数/容量/mod32 对齐、临时目录清理标志）；校验 analysis 9 findings / 4 excluded hypotheses / Phase 51/52 link、26 门禁 ID/顺序/Detail/Summary/`gate_all_passed`、`production_code_changed=false`、`adoption_status`、`recommended` 关键词与 12 条 limitations；校验 source manifest 头部/排序/后缀/root/自引用/aggregate/逐文件哈希与行数；支持 `-report/-expected-sha256/-source-manifest/-repo-root/-manifest`（published 2B manifest SHA 绑定）。
- `main_test.go`：冻结报告通过、字节篡改（5）、未知字段/尾随 JSON 拒绝、约 100 项报告 semantic mutation、10 项 source manifest 篡改、端到端 `run()`（含本地 2B manifest 存在时条件绑定）；`go test ./tools/vlm_m55/... -count=1` 通过；`golangci-lint run ./tools/vlm_m55/...` 0 issues。
- CI 在 Phase 54 段后、ORT multi-DLL matrix 段前新增 Phase 55 条件校验步骤：报告缺失 skip；存在时绑定冻结 SHA、source manifest、`-repo-root .`，并在本地 2B manifest 存在时条件追加 `-manifest`。
- **未改变**：`vision/vlm/**` 生产代码零改动；历史 `tools/vlm_m5/out/m5_source_manifest.txt`、`m6_source_manifest.txt` 保持冻结未重算；未改 `vision/wevisone`、`vision/qwen3vl`、`vision/vlm/eval`、`ort`、`vendor/`、`models/`、tokenizer、M6 golden、阈值与 Phase 1–54 冻结报告；published 2B/4B manifest 仍 contract v3，候选 v4 仍在仓库外未发布。

## 3. 限制与复现

- **限制（报告 `limitations` 全文 12 条）**：
  1. 机制只在 4 个确定性 toy ONNX 图上证明；未逆向 SASS 或 instrument CUTLASS 内部，精确累加顺序/tile schedule/K-tail 处理由输出位模式与 ncu launch 元数据推断，而非读取 kernel 源码。
  2. 真实 2B 阶段只是单 fixture、五 capacity、28 层的 ORT profiler 形状/节点计数证据；ORT Node profiler 不暴露所选 CUDA GEMM kernel 名，未重跑 Phase 51 数值归因或 Phase 52 KV 前缀测量，Phase 51/52 仅为一致性引用、非因果重归因。
  3. 仅单 Windows x64 主机（RTX 4070 Ti 12 GiB、driver 621.47、bundled CUDA 12 provider、ORT 1.32.0）；其他 GPU 架构/驱动/CUDA/cuDNN/ORT 版本/平台可能不同。
  4. toy 图只隔离 attention 组件，省略 RMSNorm/MLP/Gather-Concat CPU fallback/ScatterND KV 写入/deepstack 注入，toy 数值效应不等同于整模型 logit delta。
  5. tail 扰动用合成 +1/-1/NaN/+Inf 验证 padded 收缩位置是否被读取；NaN/Inf 传播是 IEEE 必然结果，不代表已发布模型会提供非有限 padding（其 padded K/V 为有限零）。
  6. ncu 只采集 toy Softmax 与 toy PV MatMul sweep 的 launch grid/block/shared-memory/register 指标，不含 SASS 指令数、bank conflict、内存 trace 或真实整图。
  7. toy 输入为确定性正弦与全 1 矩阵；其他 fixture 可能有不同舍入 tie/量级，特定位等价类与 exact 计数仅对冻结 toy 输入成立。capacity 敏感性门禁采用显式固定绝对包络（attention/PV `<= 0.02`、2D Gemm `<= 0.01`）以容纳 toy 输出量级下 1–2 个 fp16 ULP，而非零差异或更紧 `1e-4`。
  8. ncu 路径/主机路径/工具版本为机器特定；离线 checker 只校验冻结字节与结构/一致性不变量，不重跑 GPU、不要求 ORT/CUDA。
  9. 纯诊断证据：不新增生产代码、不采纳 contract v4、不改 manifest/阈值、不重新量化、不改运行时行为。
  10. 未覆盖 WeVisOne-VL-4B、量化/QDQ 变体、其他模型族/fixture、>772 capacity 或更长多 chunk/decoding 上下文。
  11. 真实 profile 的节点耗时（µs）仅作 provenance/context，受 profiler 开销影响，不是延迟/性能基准。
  12. CPU oracle session 与 CUDA 同进程同主机、默认 CPU EP 设置；CPU 位模式不保证跨平台一致；预期 CPU↔CUDA 分歧不是门禁失败。
- **本地复现命令**（toy 图需 venv python + onnx 1.24.0；runner 需 ORT 1.32.0 CUDA DLL 与 CUDA 12.9 bin；ncu 需本机安装；输出写到仓库外）：
  - toy 图：`/e/study-place/Davidche/2026/raven/_vlm_m0/venv/Scripts/python.exe tools/vlm_m55/01_build_toy_models.py --out C:/tmp/p55toy`（生成 4 个规范图）。
  - runner：`GOCACHE=E:/tmp-gocache go build -o C:/tmp/p55_cudakernel_v3.exe ./tools/vlm_m55/cudakernel`；`export PATH="/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.9/bin:$PATH"`；`C:/tmp/p55_cudakernel_v3.exe -ort-lib "E:/study-place/Davidche/2026/raven/lib/onnxruntime-win-x64-gpu_cuda12-1.32.0/lib/onnxruntime.dll" -toy-dir "C:/tmp/p55toy" -ncu "/c/Program Files/NVIDIA Corporation/Nsight Compute 2023.2.2/ncu.bat" -out tools/vlm_m55/out/phase55_cuda_kernel_internal_mechanism.json`；最终冻结报告即由该 runner 整轮跑出的 26/26 结果。
  - source manifest：`python tools/vlm_m55/02_hash_sources.py`。
  - checker：`go run ./tools/vlm_m55/cudakernelcheck -report tools/vlm_m55/out/phase55_cuda_kernel_internal_mechanism.json -expected-sha256 444829e4d3ef9360cc529ebcf8ab7e750b58bcaf13af4391a8c59254b7ff62d6 -source-manifest tools/vlm_m55/out/phase55_source_manifest.txt -repo-root .`，本地存在 2B manifest 时追加 `-manifest models/vlm/wevisone-vl-2b-onnx/manifest.json`。
- **后续**：4B v4 显存/图优化与跨显存档位复测、contract v4 采纳与 rollout、更高阶量化、源权重恢复复评、性能/稳定性门禁、任务质量与正式 API、兄弟仓库 raven-go `MaskThreshold` 决策等见 `doc/todo.md` 与 ADR 0056。
