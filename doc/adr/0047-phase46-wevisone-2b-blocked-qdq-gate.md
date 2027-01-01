# ADR 0047: WeVisOne-VL-2B 分组/blocked QDQ（group_size=64, axis=0）对称 INT8 decoder 候选复评与 draft 门禁 v1（负结果 6/16，未通过、未采纳）

- **状态**：Accepted
- **日期**：2027-01-01
- **适用阶段**：Phase 46（承接 Phase 45 的 2B per-output-channel QDQ 负结果与后续“更细量化配方”问题，验证 blocked/group-wise 对称 INT8 是否可解决 2B 数值门禁）

## 背景

1. Phase 45 在 2B 上完成 per-output-channel(`axis=1`) 静态 QDQ weight-only INT8 复评，draft 门禁 6/16 未通过；其“仍未实施”清单将“更细/per-group 权重量化”列为下一步量化稳定性候选。需要在不依赖缺失的 2B 源权重、不修改 Phase 40/44/45 冻结证据与阈值的前提下，回答 blocked/group-wise QDQ 是否带来收益。
2. 2B 源权重 `models/vlm/wevisone-vl-2b-source/model.safetensors` 仍缺失；4B 源权重重导出仍被 `models/vlm/qwen3-vl-4b-source` 缺失阻塞。因此本阶段继续在已发布 2B FP16 decoder 图上做仓库外临时候选图变换与真实三路径对比。
3. 约束：不写 `models/`、不改 2B/4B manifest、不修改 Phase 1–45 任何冻结报告/阈值/ONNX/M6 golden/`vision/` 生产代码/冻结源码清单；量化与 eval 目录只在 `C:/tmp` 生成；门禁失败必须诚实冻结负结果且不得手改报告制造通过。

## 决策

### 1. blocked/group-wise QDQ 配方（新阶段版本化）

- 新增 `tools/vlm_m46/wevisone2bqdq2/quantize_weight_qdq.py`：手写 ONNX 图变换，对 2D FP16 MatMul 常量权重做 **blocked/group-wise 对称 INT8** 量化：`group_size=64`、`axis=0`（输入维分组），每组每输出列一个 FP16 scale（形状 `[din/64, dout]`），`x_zero_point` 省略（对称 0，且 ORT per-block/per-axis 约束要求 zero_point 可空），插入 `DequantizeLinear(axis=0, block_size=64)` → FP16 权重，激活保持 FP16，无 calibration；显式排除 `MatMul_02959`（`d_lm_head_w` logits head）；共转换 **196** 个权重、`kept_fp16_count=0`。
- 脚本保留 `--keep-last-layers`/`--keep-first-layers` 作为仓库外 keep-up 探索入口（参数与 `kept_fp16_layers` 写入 conversion record），但 Phase 46 冻结报告只覆盖默认 `0/0` 全量 196 权重配方；实验性变体不进入冻结证据。
- 新增 `tools/vlm_m46/wevisone2bqdq2/build_eval_dir.py`：在 `C:/tmp/m46_eval` 构造临时 eval 目录（保留 `fp16/`、`fp32/` 发布布局，Windows junction/hardlink 复用已发布支撑图，仅 `int8-qdq/decoder.onnx(.data)` 指向仓库外候选）；从 `quantization_record.json` 校验 `mode=int8-qdq-weight-only`、源/候选文件哈希与大小；候选 manifest 标记 `published=false`（17,763 B / `dea74693e3e4a0b54fa246b8315c86a078766e35d1e13a043eef6c273c4a9b0c`）。
- 候选制品身份：decoder.onnx 362,334 B / `f250d686dc78b3b3457cb4098c23cb81b308cd9accfbe96cdebc9298a3bbbd03`；decoder.onnx.data 2,078,937,088 B / `5366905db781dfce68def8e05065b80cf5d1db3ba02892655b5c997409dd97d7`；conversion_record.json 34,956 B / `3d2b4e4a991ca24c4ed04f3363d3d51aae11050302f89acaa569547d0c0f9e33`；quantization_record.json 985 B / `e97d3cd82887d67d7c806c82245b350446cd281249e32d69e85d23531f8fb981`。
- 源身份保持不变：2B 已发布 manifest `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188` 19,618 B；`fp16/decoder.onnx` 540,302 B / `bfae902a…61fa26`；`.data` 3,443,949,568 B / `8f72a72a…935282`。

### 2. 16 项 draft 门禁 v1 与真实性约束

- 新增 `tools/vlm_m46/wevisone2bqdq2/main.go`（fatal 前缀 `wevisone2bqdq2:`，schema `m46-wevisone-2b-qdq-report-v1`，report_type `vlm_m46_wevisone_2b_blocked_qdq_weight_only_int8_decoder_parity_v1`，门禁版本 `m46-wevisone-2b-blocked-qdq-gate-v1-draft`，强制 `-max-new 96`）；除锁定源/候选/record 身份外，还解析并校验 `group_size=64`、`block_axis=0`、`converted_count=196`、`kept_fp16_count=0`、keep-last/first=0 与算法串，防止静默替换配方。
- 三条真实执行路径：`baseline_fp16_cuda`（已发布 2B fp16，`require_gpu` strict CUDA EP）、`candidate_cpu`（临时候选，`cpu_only`）、`candidate_cuda`（临时候选，`require_gpu` strict CUDA EP）；每路径独立创建 engine，执行全部 10 个 M1 golden fixture（9 生成 + 1 teacher-forced `<OBJ>` hidden），不共享 session。
- 16 项判据顺序与 Phase 45 相同：身份 3 项；provider/execution 2 项；baseline FP16 CUDA compatibility control 1 项；FP16 生成容差 2 项（复用 M4 `m4-fp16-thresholds-v2`：coord delta ≤2、box tolerance 0.005）；hidden FP16 预算 2 项（复用 M4：atol 0.8 / rtol 0.01 / scale_rtol 0.005 / mean atol 0.2 / mean rtol 0.002 / cosine ≥0.9999 / token index match）；跨 provider 生成精确 1 项；跨 provider hidden 精确 1 项；strict golden 生成精确 2 项；生成文本逐字节 golden 2 项。
- 诚实负结果策略：不手改 token、不放宽阈值、不修改发布制品；`adoption_status=not_adopted_gate_failed`、`recommended=false`、`adopted=false`、`draft=true`、`signed=false`、`candidate_evaluation_only=true`、`candidate_published=false`、`timing_observation_only=true`；6 条 limitations 明确临时候选仅在 `C:/tmp`、只覆盖 10 个 M1 golden、timing 仅观察、门禁失败未做任何 manifest bump/重签。

### 3. 冻结报告与纯 Go 校验

- 冻结报告：`tools/vlm_m46/out/qdq-gate-report-int8-blocked.json`（84,313 B，SHA-256 `5a51e074b7ef045a33b8ce174db4f2d92edc0b2b88fe71ef117a2dbb4c83a25d`，`generated_at=2027-01-01T02:22:25Z`），入库但不覆盖任何历史报告。
- 新增 `tools/vlm_m46/wevisone2bqdq2check`：封闭 schema（`DisallowUnknownFields()` + 拒绝尾部 JSON），锁定报告 SHA/bytes、源/候选/量化身份（含 blocked 算法串）、10 夹具元数据、逐 case 重算 token/FP16/strict/text/hidden 指标、provider/execution/artifact、跨 provider 差异清单、16 项 gate criteria 与 observed 失败列表、负结果/未采纳状态与 6 条 limitations 精确文本；支持 `-expected-sha256` 与 `-manifest`/`-expected-manifest-sha256` 绑定未变 2B manifest（`active_variant=fp32`、含 fp32/fp16、无 `int8-qdq` 变体/文件、fp16 decoder 身份、graph contract=3）。
- 测试：198 项报告 mutation（schema/method/UTC generated_at/源与候选身份/量化算法与参数/两份 record/10 fixture 元数据/三路径 execution 与 case 字段/object hidden 指标与阈值/gate 16 项与 observed 列表/负结果 adoption/limitations 逐条）、未知字段与尾部 JSON 拒绝、manifest 未发布量化变体与篡改拒绝、错误 SHA/错误 manifest binding 拒绝；`go test`/`go vet`/`golangci-lint` 均通过。
- CI 在 Phase 45 校验段后、ORT multi-DLL matrix 段前新增 Phase 46 校验步骤：报告缺失 skip，存在时用冻结 SHA 校验，并在本地 2B manifest 存在时附带 manifest SHA 绑定。

### 4. 结果（负结果，诚实记录）

- draft 门禁 v1 **6/16 通过**，`gate_all_passed=false`、`recommended=false`、`adopted=false`、`adoption_status=not_adopted_gate_failed`；2B 已发布 manifest `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`（`active_variant=fp32`）及全部冻结制品/报告保持未变。
- 通过的 6 项：三条身份校验、CPU/CUDA 候选 provider 与 10 用例全部执行、baseline FP16 CUDA 兼容性对照（9 生成 FP16 容差全部通过 + hidden 预算通过：`max_abs=6.0925`、`cosine=0.999993`、`max_excess_ratio=0.2799`）。
- 失败的 10 项：
  - 候选 CPU 仅 8/9 生成夹具满足 FP16 容差（`ocr_chinese_512x256` 失败：first_mismatch=9、match 11）；CUDA 仅 7/9（`extreme_wide_1024x96` first_mismatch=6、`ocr_chinese_512x256` first_mismatch=9 失败）；
  - 候选 CPU/CUDA hidden 均超预算：CPU `max_abs=124.1047`/`mean_abs=3.0301`/`cosine=0.997357`/`max_excess_ratio=5.8877`；CUDA `max_abs=55.1047`/`mean_abs=1.8415`/`cosine=0.999207`/`max_excess_ratio=2.6143`；
  - 候选 CPU↔CUDA 生成序列仅 3/9 一致（不同：square、seg、wide、tall、extreme_wide、multi_5obj），hidden SHA 不同（CPU `3677999c…7b9` vs CUDA `ead22870…da12`）；
  - strict golden 生成精确 CPU 2/9（blank、no_match）、CUDA 4/9（seg、tall、blank、no_match）；生成文本逐字节 golden 同集合失败；baseline 生成 strict 精确 8/9（multi_5obj 存在 FP16 坐标漂移但 FP16 容差通过）。
- 与 Phase 45 per-output-channel 配方对比：blocked gs=64 在 CPU/CUDA 的 hidden `max_excess_ratio`（5.8877/2.6143）均劣于 Phase 45（1.7561/3.6480 中 CPU 明显恶化、CUDA 改善但仍远超 1.0），且 CPU 跨 provider 分歧扩大到 6/9；blocked 更细权重组并未带来可用 parity。
- 未断言失败根因（可能来源：blocked 量化误差、FP16 scale/反量化舍入、FP16 激活/累加、QDQ 节点位置、CPU/CUDA kernel 差异）；结论是 **2B 上 blocked/group-wise weight-only QDQ `group_size=64` 同样不足以替代 FP16**。

### 5. 仓库外原型旁证（非冻结报告判据）

- `keep-last-layers=28`（`converted=0`）全 FP16 变体在 CUDA 上逐位复现 baseline hidden（`max_abs=6.09253`/`max_excess_ratio=0.2799`，SHA `3a5ab03d…2d39f`），证明原型图变换/scale/`DequantizeLinear(axis=0, block_size)` 构造无 bug，误差来自量化本身。
- 探索变体均未过 FP16 hidden 预算：`group_size=4` + keep-last-16 CUDA 直接 `Unsupported quantization type`；`group_size=16` + keep-last-16 CUDA `max_abs=56.1047`/`max_excess_ratio=2.6617`；`group_size=64` + keep-last-8 CUDA `max_abs=50.1047`/`max_excess_ratio=2.3771`；`group_size=64` 全量 CPU `124.105`/5.8877、CUDA `55.1047`/2.6143。
- 单层 MatMul 探针：per-output-channel(`axis=1`) maxerr（0.0407–0.0694）在所有测试权重形状下均低于 blocked(axis=0, gs=64)（0.0509–0.0807），尽管 blocked 权重重建 rmsrel 更小；说明 blocked 粒度优势被 FP16 scale 精度/反量化舍入抵消。
- 决策：**blocked/group-wise weight-only QDQ 路线关闭**；后续量化研究不应继续细分权重组，而应转向 activation 量化/校准、LSQ/AdaRound/keep-up 或低秩修正，并定位 CPU↔CUDA 分歧根因。

## 后果

- 正面：获得 blocked/group-wise QDQ 在 2B 上的真实三路径冻结负结果与仓库外变体旁证；明确关闭“更细权重组”路线，避免后续重复投入；冻结报告与纯 Go 校验器保证负结果不可被静默为通过；仓库外量化/eval 临时目录已清理。
- 负面/后续：blocked/group-wise weight-only QDQ 不可采纳；需要新阶段研究 activation 量化/校准、LSQ/AdaRound/keep-up、低秩修正并定位 CPU↔CUDA 分歧；2B/4B 源权重缺失仍阻塞完整复评与图级重导出；2B/4B 安全 KV 优化、性能/稳定性、任务质量与正式能力签署等仍未实施。
- 未改变：2B/4B 已发布 manifest、ONNX 图/权重、M6 golden、阈值、Phase 1–45 冻结报告、`vision/` 生产代码、`vendor/`、所有冻结源码清单；`active_variant` 2B 仍为 `fp32`、4B 仍为 `fp16`；候选 `adopted=false`。
