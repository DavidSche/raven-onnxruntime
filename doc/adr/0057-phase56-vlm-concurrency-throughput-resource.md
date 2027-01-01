# ADR 0057: WeVisOne-VL-2B 并发/吞吐/资源诊断（单 Engine opMu 串行、双 Engine 并发与显存结构，18/18 门禁，纯诊断未采纳）

- **状态**：Accepted
- **日期**：2027-01-01
- **适用阶段**：Phase 56（诊断已发布 WeVisOne-VL-2B fp16 contract v3 制品的运行时并发语义、token budget 前缀一致性、长尾延迟与 GPU 内存结构；不修改生产代码、已发布制品、manifest、阈值与 Phase 1–55 冻结报告）

## 背景

1. 设计文档 §3.4 明确规定单个 `vlm.Engine` 的推理调用由 `opMu` 串行化；尚未有冻结证据回答：同一 Engine 上并发调用是否确实串行且输出位一致、多个独立 Engine 是否能真正并发、混合任务与长尾请求是否精确、两个 Engine 的显存峰值是否落在 12 GiB 设备内、Destroy 是否释放验证可见显存。
2. Phase 51–55 已完成 prefill 归因、embed/chunk 归因、多 fixture 归因、OpenCV 预处理 parity 与 CUDA kernel 内部机制验证；Phase 56 补上并发/吞吐/资源维度的**只读诊断**。不改 `vision/vlm/**` 生产代码（`vision/vlm` 本轮零改动），不新增生产 API，不注册较大仓库制品。
3. 约束：Phase 56 是纯诊断，`production_code_changed=false`、`production_changes_required=false`、`adoption_status="diagnostic_evidence_only_not_adopted"`；仅新增版本化目录 `tools/vlm_m56/`；冻结报告由 runner 直接写出，禁止手改 JSON；published 2B manifest 保持 `671924b9…75188`（19,618 B，contract v3）；历史 m5/m6 source manifest 与 Phase 1–55 冻结报告保持不变。

## 决策

### 1. 工作负载与实验设计（`tools/vlm_m56/concurrency/main.go`）

- 全程在同一个 Go 进程内使用 ORT 1.32.0 CUDA EP（`require_gpu` / strict EP，CUDA 12.9 provider）与已发布 2B fp16 contract v3 制品（`models/vlm/wevisone-vl-2b-onnx`，manifest SHA `671924b9…75188`，19,618 B；`active_variant=fp32`，运行时显式 `Variant=fp16`）。
- 固定两个仓库 fixture：`multi_5obj_480x480.png`（3,409 B / `4178b172…33b6`）用于 `detection`（query `all objects`，prompt 260 / image 225 tokens），`ocr_chinese_512x256.png`（6,976 B / `d1a3462a…8f75`）用于 `ocr`（prompt 157 / image 128 tokens）；`temperature=0`、`max_new_tokens=32`。
- 顺序执行：
  1. **warmup**（16 token）后建立 engine1；
  2. **baseline 可复现性**：detection 3 次（exact：`725.0897 / 727.7361 / 721.9037 ms`，31 tokens、5 items、token hash `33687cd5…b845b`），OCR 2 次（exact：`292.8472 / 308.5489 ms`，12 tokens、1 item、token hash `9093c75a…edae`）；逐次比对 token IDs/text hash/输出计数与位一致；
  3. **token budget sweep**：`max_new_tokens ∈ {1, 8, 32, 64}`（4 run）；1/8 分别生成 1/8 tokens 且 `finish_reason=max_new_tokens`、0 items，32/64 均生成 31 tokens 并 stop 且 5 items；预算之间 token 前缀一致，32/64 与 detect baseline 位一致；
  4. **同 Engine 4 并发**（`opMu` 串行）：4 个 detection 请求同时在 engine1 上发起；参考串行和 `4 × baseline[0] = 2900.3588 ms`，实际 wall `3107.7703 ms`，serialization ratio `1.0715123590915718`（诊断带 `0.5..3.0` 内）；全部输出与 baseline 位一致、errors=0；
  5. **混合任务并发**：2 个 detection + 2 个 OCR 同时在 engine1 上发起；参考串行和 `2×detect + 2×ocr = 2035.8738 ms`，wall `2101.5829 ms`；输出与各自 baseline 位一致、errors=0；
  6. **长尾延迟**：10 次顺序 detection；`min=724.5579 ms, p50=738.2585 ms, p95=761.1992 ms, max=761.1992 ms, mean=743.29781 ms`，`p95/p50=1.0310740750021843`（≤3.0）；全部与 baseline 位一致、errors=0；
  7. **双 Engine 并发**：销毁顺序前的第二 engine（engine2）先单独跑一次 detection baseline（`760.0477 ms`，与 engine1 位一致），再让两个独立 Engine 各跑 1 个 detection 并发；参考串行和 `1450.1794 ms`，wall `1366.6355 ms`，wall ratio `0.9423906449091748`（≤4.0）；全部位一致、errors=0；
  8. **GPU 内存 100 ms 采样**（`nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits`，总显存 12,282 MiB）：加载前 `931` → engine1 加载后 `5216` → 单 engine 并发峰值 `5654` → engine2 加载后 `9684` → 双 engine 并发峰值 `10122` → 逆序销毁 engine2 后 `5592` → 销毁 engine1 后 `1128` MiB；结构满足 load 增长、并发峰值≥加载值、销毁下降且不超过总显存；
  9. **逆序 Destroy**：engine2、engine1 均成功且无错误。

### 2. 判定口径与门禁（18 门禁，全部通过）

- **显式诊断带**：同 Engine serialization ratio 使用 `0.5..3.0`（设计预期为串行而非并行加速，同时防异常放大）；长尾 `p95/p50 ≤ 3.0`（10 样本最小秩估计，仅诊断）；双 Engine wall ratio `≤ 4.0`（仅排除严重退化，不宣称 speedup）；GPU 结构检查要求 `after_engine1_load > before_load`、`single_peak ≥ after_engine1_load`、`after_engine2_load > after_engine1_load`、`multi_peak ≥ after_engine2_load`、`multi_peak ≤ total`、`after_engine2_destroy < after_engine2_load`、`after_engine1_destroy < after_engine1_load` 且 `after_engine1_destroy < after_engine2_destroy`。
- 18 门禁（`gate_checks` 顺序固定）：`host_and_gpu_probe`、`model_manifest_fixture_binding`、`engine1_strict_gpu_fp16_v3`、`engine2_strict_gpu_fp16_v3`、`detect_baseline_reproducible`、`ocr_baseline_reproducible`、`token_budget_prefix_consistent`、`same_engine_concurrency_outputs_exact`、`same_engine_serialization_observed`、`mixed_task_concurrency_outputs_exact`、`long_tail_outputs_exact`、`long_tail_p95_over_p50_bounded`、`multi_engine_baseline_matches_engine1`、`multi_engine_concurrency_outputs_exact`、`multi_engine_wall_ratio_bounded`、`gpu_memory_growth_structured`、`engine_destroy_clean`、`production_code_unchanged`；**18/18 passed，`gate_all_passed=true`**。
- **诚实记录**：初版 runner 的 GPU 结构门禁只检查了加载增长/峰值范围，未检查 Destroy 后显存确实下降（`destroy_drop`）。自查发现该门禁语义不足后，增强了 `gpuGrowthOK`（要求两个 destroy-drop 且销毁后低于对应加载后）与 detail 文案，并**重跑整轮**由 runner 重新写出冻结报告（未手改 JSON）；早先 draft 作废。随后纯 Go checker 也同步按更严格结构校验。

### 3. 冻结报告、源码清单与门禁

- 冻结报告：`tools/vlm_m56/out/phase56_vlm_concurrency_throughput_resource.json`，**58,605 B / SHA-256 `36b2d64bd528adfd7dc60b773aaea667898f8fee9f77c32a0325935ad4581b96`**，`generated_at=2027-01-01T16:47:01Z`，schema `m56-vlm-concurrency-throughput-resource-v1`、report_type `vlm_m56_vlm_concurrency_throughput_resource`、runner_prefix `vlmconcurrency:`；**18/18 gate、`gate_all_passed=true`**。
- 源码清单：`tools/vlm_m56/02_hash_sources.py` 生成 `tools/vlm_m56/out/phase56_source_manifest.txt`（schema `phase56-vlm-concurrency-throughput-resource-source-manifest-v1`、roots `vision/vlm,tools/vlm_m56`（绑定 `vision/vlm` 零改动）、suffixes `.go,.py`、排除自引用 `concurrencycheck`）：**76 文件 / 25,158 行**，7,538 B，SHA-256 `75cdfac4936b0a73422e6dfcecb7749a1a70fc3bbb08fe2716dbba766e5bf159`，aggregate `5bae49c4dd8b3fb3583b857b379af4e135f3ae33f5fd865431a519efbb01a923`。
- runner：`tools/vlm_m56/concurrency/main.go`（Go + ORT Go binding，CUDA EP；只读已发布制品与 fixture；无生产代码改动）；02 hash 脚本纯 Python 标准库。
- 纯 Go checker：`tools/vlm_m56/concurrencycheck`（无 CGO / 无 Python/onnxruntime/ORT DLL/GPU 依赖，fatal prefix `vlmconcurrencycheck:`），严格 `DisallowUnknownFields` + 拒绝尾随 JSON + CR/字节长度/SHA 校验；重算 baseline/budget/同 Engine/混合/长尾/双 Engine/GPU 内存/Destroy 结构不变量、输出 token/text 哈希与总数、前缀一致、p50/p95/均值/最小最大、ratio 与显式边界、analysis 标志/数值/结论/12 条 limitations、decision、18 门禁 ID/顺序/detail/counts/`gate_all_passed`；校验 source manifest 头部/条目数/严格排序/POSIX 相对路径/roots/suffix/自引用/aggregate/逐文件哈希/总行数；支持 `-report/-expected-sha256/-source-manifest/-repo-root/-manifest`（published 2B manifest SHA/bytes 绑定）。`main_test.go` 覆盖 200+ 项报告语义 mutation、20 项 source manifest 篡改、冻结字节/严格解码拒绝与端到端 `run()`。
- CI 在 Phase 55 段后、ORT multi-DLL matrix 段前新增 Phase 56 条件步骤：报告缺失 skip；存在时绑定冻结 SHA、source manifest、`-repo-root .`，本地 2B manifest 存在时追加 `-manifest`。
- `.golangci.yml` 未新增 Phase 56 豁免。

## 后果

- 正面：首次冻结了已发布 2B fp16 contract v3 制品的并发/吞吐/资源诊断证据：同 Engine 4 并发确实在 `opMu` 上串行（ratio 1.0715，输出位一致）；两个独立 Engine 可并发（wall ratio 0.9424，输出位一致）且峰值显存 10,122 MiB 落在 12,282 MiB 设备内；混合任务与 10 次长尾均 exact（p95/p50 1.0311）；逆序 Destroy 后显存回落；token budget 1/8/32/64 前缀一致。`production_code_changed=false`、无需生产改动。
- 负面/边界：单主机单 GPU 单制品（Windows x64 / RTX 4070 Ti 12 GiB / driver 621.47 / ORT 1.32.0）；计时是单轮诊断样本，非 SLA；同 Engine 并发不声称并行加速；双 Engine 已接近 12 GiB 上限，3+ Engine、batching、CUDA Graph 未验证；未覆盖视频/多图/多轮、跨平台、多 GPU、不同版本或 4B；无 race detector/valgrind；`nvidia-smi` 100 ms 采样含桌面其他显存占用；任务仅 detection+OCR 两个 fixture，不是任务质量或正式能力签署。12 条 limitations 全文见报告。
- 未改变：`vision/vlm/**` 生产代码零改动；`vision/wevisone`、`vision/qwen3vl`、`vision/vlm/eval`、`ort`、`vendor/`、`models/`、tokenizer、M6 golden、阈值、Phase 1–55 冻结报告与历史 m5/m6 源码清单均未改；published 2B/4B manifest 仍 contract v3，候选 v4 仍在仓库外未发布。
