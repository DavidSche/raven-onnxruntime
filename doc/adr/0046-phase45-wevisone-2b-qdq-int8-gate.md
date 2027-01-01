# ADR 0046: WeVisOne-VL-2B 静态 QDQ weight-only INT8 decoder 候选复评与 draft 门禁 v1（负结果 6/16，未通过、未采纳）

- **状态**：Accepted
- **日期**：2027-01-01
- **适用阶段**：Phase 45（承接 Phase 40/44 的 4B QDQ 负结果，绕开 2B 源权重缺失，直接对已发布 2B FP16 decoder 做同配方静态 QDQ weight-only INT8 复评）

## 背景

1. 2B 源权重侧复评仍被 `models/vlm/wevisone-vl-2b-source/model.safetensors` 缺失阻塞（仅有 `mask_decoder.pt`），但已发布 2B 制品具备完整 2B FP16 decoder 图、10 个 M1 golden fixture（含 9 个生成夹具与 1 个 teacher-forced `<OBJ>` hidden 夹具）以及既有 M4 `m4-fp16-thresholds-v2` 阈值，可直接对 decoder 做静态 QDQ weight-only INT8 临时候选验证，绕开源权重阻塞。
2. Phase 40/44 已证明 4B 上静态 QDQ weight-only INT8 在 64/256-token 视野与 chunked prefill 下不满足 FP16 parity（Phase 44 draft v3 15/18）；需要回答同一 weight-only 配方在 2B（Qwen3-VL 架构，不同层数/尺寸）上是否可达标。
3. 要求不写 `models/`、不改 2B/4B manifest、不修改任何 Phase 1–44 冻结报告/阈值/ONNX/M6 golden，量化与 eval 目录只在仓库外临时目录生成并记录 provenance，门禁失败必须诚实保留负结果且不得手改报告。

## 决策

### 1. 配方严格对齐 Phase 40/44

- 新增 `tools/vlm_m45/wevisone2bqdq/quantize_weight_qdq.py`：手写 ONNX 图变换（绕开 `quantize_static` 的 deepcopy/tempdir 与 external data hardlink 冲突），仅对 2D FP16 MatMul 常量权重做 **per-output-channel（axis=1）对称 INT8** 量化，FP16 scale，插入 `DequantizeLinear(axis=1)` → FP16 权重，激活保持 FP16，无 calibration（`calibration=none_weight_only`）。
- 显式排除 `MatMul_02959`（`d_lm_head_w` `[2048,152680]`，logits head）；实测转换 196 个权重（与源图 197 个 2D FP16 常量权重减 1 一致），converted_count=196，source `fp16/decoder.onnx(.data)` 身份冻结，输出到 `C:/tmp/m45_qdq`。
- 新增 `tools/vlm_m45/wevisone2bqdq/build_eval_dir.py`：构造临时 eval 目录（`C:/tmp/m45_eval2`），保留发布精度布局 `fp16/`、`fp32/`（Windows junction/hardlink 复用已发布支撑图，避免 Go manifest 校验缺 `fp32/mask_decoder.onnx`），仅将 decoder 指向临时 `int8-qdq/decoder.onnx(.data)`；候选 manifest 明确 `published=false`，不写入仓库/不覆盖已发布 manifest。
- 候选制品身份：decoder.onnx 357,740 B / `c8cce72380770e9c4a9d46c15af62d69b076038d6f79eda01933076035cac3cd`；decoder.onnx.data 2,036,043,776 B / `ff90beb734624f56c9a588046ca33f6f352e4e05011cdb64c9af77491ef17745`；conversion_record.json 26,137 B / `6f99fe71b8ce7be141672521f8295e357f594d7539a3f6b9424b3c29f6883bde`；quantization_record.json 843 B / `f9337ead6adaaed73acce60b7d4867aea794d52cd4bb2e8257ac02a3f7cfd73b`；临时 eval manifest 17,763 B / `9b41fcbbc9c9ff4f7a1e0668624cac4b4bff80faab131c8d225d4f9c7d5908b0`。

### 2. 16 项 draft 门禁 v1 与真实性约束

- 新增 `tools/vlm_m45/wevisone2bqdq/main.go`（fatal 前缀 `wevisone2bqdq:`，schema `m45-wevisone-2b-qdq-report-v1`，report_type `vlm_m45_wevisone_2b_static_qdq_weight_only_int8_decoder_parity_v1`，门禁版本 `m45-wevisone-2b-qdq-int8-gate-v1-draft`，强制 `-max-new 96`）。
- 三条真实执行路径：`baseline_fp16_cuda`（已发布 2B fp16，`require_gpu` strict CUDA EP）、`candidate_cpu`（临时候选，`cpu_only`，验证可移植/可加载）、`candidate_cuda`（临时候选，`require_gpu` strict CUDA EP）；每路径独立创建 engine，执行全部 10 fixture（9 生成 + 1 teacher-forced `<OBJ>` hidden），不共享 session。
- 16 项判据（顺序固定）：身份 3 项（源 manifest、源 decoder、候选举证/record）；provider/execution 2 项（CPU、CUDA strict）；baseline FP16 CUDA compatibility control 1 项；FP16 生成容差 2 项（CPU/CUDA，复用 M4 `m4-fp16-thresholds-v2`：coord delta ≤2、box tolerance 0.005）；hidden FP16 预算 2 项（CPU/CUDA，复用 M4：atol 0.8 / rtol 0.01 / scale_rtol 0.005 / mean atol 0.2 / mean rtol 0.002 / cosine ≥0.9999 / token index match）；跨 provider 生成精确 1 项；跨 provider hidden 精确 1 项；strict golden 精确 2 项（CPU/CUDA）；生成文本逐字节 golden 2 项（CPU/CUDA）。
- 沿用 Phase 44 诚实负结果策略：不手改 token、不放宽阈值、不修改发布制品；`adoption_status=not_adopted_gate_failed`、`recommended=false`、`adopted=false`、`draft=true`、`signed=false`、`candidate_evaluation_only=true`、`candidate_published=false`、`timing_observation_only=true`；6 条 limitations 明确临时候选仅在 `C:/tmp`、只覆盖 10 个 M1 golden、timing 仅观察、门禁失败未做任何 manifest bump/重签。

### 3. 冻结报告与纯 Go 校验

- 冻结报告：`tools/vlm_m45/out/qdq-gate-report-int8.json`（84,221 B，SHA-256 `60d6fea72362739d82d90bd3f990593ae2d007ff63eaddaa534786d2fd81ed80`，`generated_at=2027-01-01T02:01:12Z`），入库但不覆盖任何历史报告。
- 新增 `tools/vlm_m45/wevisone2bqdqcheck`：封闭 schema（`DisallowUnknownFields()` + 拒绝尾部 JSON），锁定报告 SHA/bytes、源/候选/量化身份、10 夹具元数据与期望 token/text/box/coord/`<OBJ>` 元数据；逐 case 重算 token SHA、首次偏差、match 数、FP16 close、文本哈希一致、FP16 容差/strict 公式、valid termination、syntax；逐路径校验 execution/provider/strict/artifact id/timing 正数；hidden 重算 mean_limit 与 pass/within_budget 布尔；校验跨 provider 生成与 hidden 差异清单、16 项 gate criteria 与 observed 失败列表、负结果/未采纳状态、6 条 limitations 精确文本；支持 `-expected-sha256` 与 `-manifest`/`-expected-manifest-sha256` 绑定未变的 2B manifest（验证 `active_variant=fp32`、fp32/fp16 变体存在、无 `int8-qdq` 变体/文件、fp16 decoder 身份、graph contract=3）。
- 测试：198 项报告 mutation（覆盖 schema/method/UTC generated_at/源与候选身份/量化参数与两份 record/10 fixture 元数据/三路径 execution 与 case 字段/object hidden 指标与阈值/gate 16 项与 observed 列表/负结果 adoption/limitations 逐条）、未知字段与尾部 JSON 拒绝、manifest 未发布量化变体与篡改拒绝、错误 SHA/错误 manifest binding 拒绝；`go test`/`go vet`/`golangci-lint` 均通过。
- CI 在 Phase 44 校验段后、ORT multi-DLL matrix 段前新增 Phase 45 校验步骤：报告缺失 skip，存在时用冻结 SHA 校验，并在本地 2B manifest 存在时附带 manifest SHA 绑定。

### 4. 结果（负结果，诚实记录）

- draft 门禁 v1 **6/16 通过**，`gate_all_passed=false`、`recommended=false`、`adopted=false`、`adoption_status=not_adopted_gate_failed`；2B 已发布 manifest `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`（`active_variant=fp32`）及全部冻结制品/报告保持未变。
- 通过的 6 项：三条身份校验、CPU/CUDA 候选 provider 与 10 用例全部执行、baseline FP16 CUDA 兼容性对照（9 生成 FP16 容差全部通过 + hidden 预算通过：`max_abs=6.0925`、`cosine=0.999993`、`max_excess_ratio=0.2799`）。
- 失败的 10 项：
  - 候选 CPU/CUDA FP16 生成容差均在 `extreme_wide_1024x96`（first_mismatch=6）与 `ocr_chinese_512x256`（first_mismatch=9）失败；
  - 候选 CPU/CUDA hidden 均超预算：CPU `max_abs=35.8953`/`cosine=0.998449`/`max_excess_ratio=1.7561`；CUDA `max_abs=76.8953`/`cosine=0.998103`/`max_excess_ratio=3.6480`；
  - 候选 CPU↔CUDA 生成序列仅 5/9 一致（不同：square、seg、wide、tall），hidden SHA 不同（CPU `fd591c6b…c6fb4` vs CUDA `30c93ddf…19a0`）；
  - strict golden 生成精确 CPU 3/9（seg、blank、no_match）、CUDA 2/9（blank、no_match）；生成文本逐字节 golden 同集合失败；baseline 生成 strict 精确 8/9（multi_5obj 存在 FP16 坐标漂移但 FP16 容差通过）。
- 旁证：在临时候选目录上直接运行 `vision/vlm` 的 `TestRealModelGoldenGenerate`（strict CUDA EP，`RAVEN_VLM_VARIANT=int8-qdq`）得 9 个生成 case 中 6 PASS / 3 FAIL（`extreme_wide_1024x96`、`ocr_chinese_512x256`、`obj_capture_square`），与 runner 失败集合一致；候选在 strict CUDA EP 下可加载执行（`Provider:cuda`、`CUDAInitialized:true`、`StrictEP:true`、`VisionProvider:cuda`、`EmbedProvider:cpu`、`DecoderProvider:cuda`、`MaskProvider:cpu`），失败是量化精度而非加载/放置问题。
- 未断言失败根因（可能来源：per-output-channel weight-only 量化误差、FP16 激活/累加舍入、QDQ 节点插入位置/反量化 dtype、CPU/CUDA kernel 差异）；结论是 **2B 上当前 weight-only QDQ INT8 配方同样不足以替代 FP16**。

## 后果

- 正面：在 2B 源权重缺失情况下完成真实三路径（CPU + strict CUDA + published FP16 CUDA baseline）量化候选复评并冻结负结果证据；与 4B Phase 44 负结果互相印证；门禁失败无法被 report-check 静默为通过；量化/eval 临时目录在仓库外且已清理。
- 负面/后续：2B weight-only QDQ INT8 不可采纳；需要新阶段研究更细量化（per-group/per-channel 权重 + activation 量化/校准、LSQ/AdaRound/keep-up 或低秩修正）并定位 CPU↔CUDA 分歧根因；2B 源权重侧复评仍需恢复 `model.safetensors` 后完成 GPU 全量 M6 golden/阈值重跑与 manifest/graph-contract bump；任何新图/新配方必须版本化，不得改写本报告、Phase 40/44 报告与已有阈值。
- 未改变：2B/4B 已发布 manifest、ONNX 图/权重、M6 golden、阈值、Phase 1–44 冻结报告、`vision/` 生产代码、`vendor/`、所有冻结源码清单；`active_variant` 2B 仍为 `fp32`、4B 仍为 `fp16`；候选 `adopted=false`。
