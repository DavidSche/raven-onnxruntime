# ADR 0052: WeVisOne-VL-2B prefill capacity/provider attribution（v3/v4、CPU/CUDA、capacity-shaped mask 数值分歧定位）

- **状态**：Accepted
- **日期**：2027-01-01
- **适用阶段**：Phase 51（承接 Phase 47–50 的 CPU↔CUDA 分歧与 contract v3/v4 差异定位；不修改已发布制品、ONNX 图、权重、M6 golden、阈值与 Phase 1–50 冻结报告）

## 背景

1. Phase 35/44–50 反复观测到 WeVisOne-VL-2B 与 Qwen3-VL-4B 在同一个 FP16 制品上 CPU EP 与 CUDA EP 的 prefill logits/hidden/KV 存在有界数值差异，且在旧式 contract v3（固定容量 KV + `ScatterND` 写回）中该差异随 `MaxNewTokens` 推导出的 KV 容量变化；contract v4（`Concat` 动态 KV）在 2B 上已由 Phase 47 验证，但尚未采纳/发布。
2. 既有证据只比较最终生成 token 或 logits 摘要，未分离：(a) vision tower provider 差异；(b) embed+decoder provider 差异；(c) contract v3 固定容量 attention mask 长度与 KV 存储长度差异；(d) contract v4 图拓扑（`ScatterND` vs `Concat`）差异；(e) chunked prefill 差异；(f) 会话内/新 engine 确定性。
3. 约束：不修改 `vision/wevisone` 生产代码、`vision/vlm/eval`、任何已发布 manifest/ONNX/权重/tokenizer/golden、Phase 1–50 冻结报告与阈值；候选 v4 制品保持仓库外只读（`_vlm_m47/2b-v4`）；新增独立版本化目录 `tools/vlm_m51/` 与仓库外运行产物 `_vlm_m51/`；本阶段是**纯诊断证据**，不发布、不推荐、不改变生产默认。

## 决策

### 1. 运行时诊断入口（`vision/vlm/benchmark_prefill.go`）

- 新增导出但仅用于诊断的 `(*Engine).BenchmarkPrefillDiagnostics(ctx, img, req, kvLayers, vision)`，复用生产 `vision/vlm` prefill 路径（vision tower → embed → decoder → KV），返回：
  - `PromptTokens`/`ImageTokens`/`PrefillChunks`/`PrefillMS`；
  - `VisionFeatures`/`VisionDeepstack[3]`（可经 `PrefillVisionOverride` 跨 provider 注入已有特征）；
  - `KVStorageLen`、`AttentionMaskLengths`（按每个 prefill chunk 记录实际 `attention_mask` 长度）；
  - 最终 prefill `Logits`、`Hidden` 以及按逻辑长度切片后的 KV（`PrefillKVObservation`，`[heads, logical_len, head_dim]`）。
- 新增 `PrefillVisionOverride` 注入路径：长度/有限性 fail-closed 校验；无图但注入时拒绝；注入时 `VisionInjected=true` 且报告 vision source。注入仅替代 vision tower 输出（含 deepstack），不改变 decoder/embed 图或 KV 路径。
- `BenchmarkPrefillDiagnostics` 参数/状态检查顺序固定为 nil engine → lock/destroyed → nil ctx → initialized，避免 nil 指针和解引用竞态；并新增 `vision/vlm/benchmark_prefill_test.go` 覆盖四类错误路径。

### 2. Phase 51 runner 与 26 次运行

- 新增 `tools/vlm_m51/prefillattrib/main.go`（schema `m51-prefill-attribution-report-v1`、report_type `vlm_m51_prefill_attribution`、runner prefix `prefillattrib:`）：
  - 单一 golden case `multi_5obj_480x480`（fixture SHA `4178b172…33b6` / 3,409 B；golden JSON SHA `16dd06cf…f99a` / 336,271 B；chat text SHA `61e5a9a4…a477`；input 260 tokens、225 image/visual tokens；期望 top-1 `152670`）。
  - 已发布 2B contract v3（manifest `671924b9…75188` / 19,618 B、fp16 decoder `bfae902a…1fa26` / 540,302 B、data `8f72a72a…5282` / 3,443,949,568 B）与仓库外 Phase 47 contract v4 候选（manifest `1133cac0…10cd2` / 19,185 B、decoder `80ab094c…5d21a` / 540,786 B、共享同一 data；conversion record `4f743db3…792b6` / 4,638 B，0 ScatterND / 56 DynamicKVConcat / axis=2）。运行前后校验两者 manifest/decoder/vision/embed/data 未变。
  - 每配置内同一时刻只保留一个 engine（规避 12 GiB 显存），共 **26 次运行**：
    - v3 CPU（`cpu_only`）：`max_new=1`、repeat、`max_new=2/33/96/513`、chunk=128（3 chunks）共 7 次；
    - v3 CUDA（`require_gpu` strict EP）：同矩阵 7 次；
    - v4 CPU：`max_new=1`、repeat、`max_new=96`、chunk=128 共 4 次；
    - v4 CUDA：同矩阵 4 次；
    - 跨 provider vision 注入：`v3_cpu_max1_inject_cuda_vision`、`v3_cuda_max1_inject_cpu_vision` 共 2 次；
    - fresh-engine v3 复跑：CPU/CUDA 各 1 次，共 2 次。
  - 全部运行锁定 `prompt_tokens=260`、`image_tokens=225`、6 个 KV 观测（层 `[0,13,27]` 的 key/value，shape `[8,260,128]`，逻辑切片长度 260）、top-1=`152670`、所有 tensor finite。
  - 31 组 pairwise comparison（含 6 组确定性、10 组容量、6 组 v3/v4、4 组 chunk、5 组 provider/交叉分解；其中部分组合共享关系）、14 行 capacity sweep 分析、provider decomposition 与 `mod32_rule_observed`。
- 复现支出：`runtime_sources` 锁定 10 项当前源码 SHA（`tools/vlm_m51/prefillattrib/main.go`、`vision/qwen3vl/qwen3vl.go`、`vision/vlm/{benchmark_prefill,config,engine,kv_cache,manifest,prefill,sessions}.go`、`vision/vlm/mrope/mrope.go`）；`tools/vlm_m51/02_hash_sources.py` 生成 source manifest（schema `phase51-prefill-attribution-source-manifest-v1`、roots `vision/vlm,vision/qwen3vl,tools/vlm_m51`、suffixes `.go,.py`、排除 checker 目录）。
- 诚实性纪律：首轮运行因 runner 的 v3 chunked mask 期望口径、v3/v4 CPU 位相等断言、v3 CUDA mod-32 判定、vision override 断言过严等 bug 出现 5 条失败 gate；修复 runner 后**整轮重跑**（不是修补报告）。首轮草稿/日志仅留仓库外 `_vlm_m51/report-draft1-maskbug.json`、`runner-draft1-maskbug.log` 作排查记录，未入库未冻结。第二轮 `gate_all_passed=true`、22/22 gates。

### 3. 观测结果（冻结报告）

- 冻结报告：`tools/vlm_m51/out/prefill-attribution-report.json`，211,362 B，SHA-256 `a3b9ec296d38700983192ac25bb6398b510bfb0949e636fa4e8c5f21d2776835`；`generated_at=2027-01-01T07:57:27Z`；`gate_all_passed=true`、22/22、`recommended=false`、`adopted=false`、`adoption_status=diagnostic_evidence_only_no_publish`、`published_artifact_modified=false`、`production_default_changed=false`。
- 容量与掩码：
  - v3/v4 的 `KVStorageLen` 与 `AttentionMaskLengths` 严格按实现口径：v3 `storage=prompt+min(max_new-1,512)`，单 chunk mask `[storage]`，chunked v3 mask 每 chunk 均 `[storage]`（实测 `[260,260,260]`）；v4 `storage=260`，单 chunk `[260]`，chunked 累进 `[128,256,260]`。
  - **v3 CPU**：`max1 == max2 == max33 == max96 == max513`（logits/hidden/KV 全 bitwise 相等）；storage 从 260 变到 772 不影响结果。
  - **v4 CPU / v4 CUDA**：`max1 == max96` bitwise 相等（v4 忽略 `max_new_tokens` 引起的容量变化）。
  - **v3 CUDA**：呈现 **capacity mod 32 等价类规则**：`capacity%32 == 260%32`（max1: 260%32=4、max33: 292%32=4、max513: 772%32=4）时与 max1 bitwise 相等；`max2`（261%32=5）与 `max96`（355%32=3）不等：logits max abs diff 分别为 `0.05078125` / `0.04296875`，hidden max abs diff `1.0` / `1.125`，cosine ≥ 0.999998；层 0 KV 恒 exact，层 13/27 KV 哈希不一致（数值 max/mean abs diff 均为 0，仅位级/符号零差异）。该 mod-32 现象与 CUDA attention 路径 32 元素 tiling 一致，但 kernel 内部机制未直接证明（写入 limitations）。
  - **v3 vs v4 @ exact capacity (max1)**：CUDA 上 bitwise 完全相等；CPU 上有界差异（logits max diff `0.015625`、hidden max diff `0.3125`、top-1 均为 `152670`、logits cosine `0.999999824`），归因于 `ScatterND` 与 `DynamicKVConcat` 图拓扑在 CPU 上的舍入路径不同（不是容量/掩码长度差异）。
  - **chunked prefill（chunk=128，3 chunks vs 单 chunk 8192）**：CPU 上 v3/v4 均与单 chunk bitwise 相等；CUDA 上均不等（v3 logits max `0.046875`、hidden max `0.875`；v4 logits max `0.05078125`、hidden max `1.25`；top-1 仍相同；层 13/27 KV 位级差异），说明 CUDA 对每 chunk 形状/累积顺序敏感。
  - **确定性**：同 engine repeat 与 fresh-engine 复跑在 v3 CPU/CUDA 上 bitwise 相等（所有确定性 comparison 的 logits/hidden/vision/KV exact）。
- provider 分解（`max_new=1`，fixed golden）：
  - CPU vs CUDA vision features 差异有界：max abs `0.296875`、mean abs `0.00214963`、cosine `0.999912007`；deepstack[0..2] 均非 exact 但同量级（报告中记录 `vision_deepstack_exact`）。
  - 总 logits（CPU vs CUDA）差异：max abs `0.03515625`、mean abs `0.00641195`、cosine `0.999999228`、top-1 均为 `152670`；hidden max abs 总差异 `0.6796875`（交叉分解中最大为 CUDA decoder + CPU vision 的 `1.09375`）。
  - 交叉注入证明 vision tower 与 decoder 各自贡献均存在且可分离：`CPU decoder + CUDA vision` logits max `0.015625`、`CUDA decoder + CPU vision` logits max `0.04296875`；`decoder with CPU vision` 与 `decoder with CUDA vision` 的 logits max 均为 `0.03515625`。注入 run 的 vision features 与 deepstack[0..2] 哈希与对应源 provider run 逐位相同（`vision_override_exact_provenance` 通过）。
  - 结论：CPU↔CUDA 总差异由 vision tower provider 差异（较小但有界）与 embed+decoder provider 差异（主要，且受 v3 CUDA capacity-shaped mask 调制）叠加；本阶段未把 embed 与 decoder 进一步拆分。

### 4. 门禁与冻结资产

- 22 项 gate 全部通过（ID 顺序冻结，detail 非空）：`golden_fixture_binding`、`runtime_prompt_and_image_tokens_match_golden`、`all_outputs_finite`、`expected_top1_token_reproduced`、`kv_observation_shape_contract`、`execution_provider_and_graph_contract_verified`、`v3_cpu_capacity_invariant_bitwise`、`v4_cpu_capacity_invariant_bitwise`、`v3_cuda_capacity_mod32_equivalence_rule`、`v4_cuda_capacity_invariant_bitwise`、`contract_v3_v4_exact_capacity_cuda_exact_cpu_topology_delta`、`contract_v4_ignores_max_new_tokens_bitwise`、`cpu_chunking_invariant_bitwise`、`cuda_chunking_sensitive_non_invariant`、`determinism_in_session_bitwise`、`determinism_fresh_engine_bitwise`、`provider_vision_feature_delta_observed_and_bounded`、`vision_override_exact_provenance`、`cross_feed_isolates_vision_and_decoder_components`、`provider_total_delta_observed`、`published_and_candidate_artifacts_unmodified`、`source_manifest_inputs_recorded`。
- `tools/vlm_m51/out/phase51_source_manifest.txt`：77 文件 / 25,906 行，aggregate-`a8fc47455bc2b96a510a3d87ae07949ad542fb88271061f69295873d9e266e03`（7,615 B；排除 `tools/vlm_m51/prefillattribcheck/` 自引用路径）。
- `tools/vlm_m51/prefillattribcheck`（纯 Go、无 CGO，fatal prefix `prefillattribcheck:`）：内嵌冻结报告并校验 SHA/bytes/完整语义、严格 `DisallowUnknownFields` + 拒绝尾随 JSON、22 gate 顺序/detail/`gate_all_passed == (failed == 0)`、26 run/31 comparison/14 capacity row/provider decomposition 不变量、published/candidate manifest 与 Phase 47 conversion record 绑定、10 项 runtime_sources 与 source manifest 逐文件复核；支持 `-expected-sha256`、`-manifest-2b`/`-expected-2b-manifest-sha256`、`-candidate-manifest`/`-expected-candidate-manifest-sha256`、`-record-2b`、`-source-manifest`、`-repo-root`。
- checker 由仓库外脚本从冻结报告 + runner 类型定义渲染生成（避免手抄），测试覆盖冻结报告、未知字段/尾随 JSON、44 项报告 semantic mutation、8 项 source manifest 篡改、manifest/record 绑定与 CI 端到端路径；`go test ./tools/vlm_m51/prefillattribcheck -count=1` 通过。CI 在 Phase 50 段后、ORT multi-DLL matrix 段前新增校验步骤（报告缺失 skip；本地 2B manifest 存在时条件绑定 published manifest SHA）。
- `vision/vlm` 新增 `benchmark_prefill.go`/`benchmark_prefill_test.go` 会改变历史 m5/m6 源码清单若重算的 aggregate（历史 `tools/vlm_m5/out/m5_source_manifest.txt`、`m6_source_manifest.txt` 保持冻结未修改）；本阶段以独立 Phase 51 source manifest + runtime_sources 绑定当前源码，不改历史冻结 manifest-bound 报告。
- `.golangci.yml` 仅对已冻结 runner 的未使用只读常量/诊断 helper（`sourceSchema`/`sourceRoots`/`sourceSuffixes`/`checkerExcluded`/`diffKV`）加精确路径豁免；checker 侧静态检查问题在模板修复后重新生成，`golangci-lint run ./tools/vlm_m51/... ./vision/vlm/...` 0 issues。

## 后果

- 正面：首次用真实运行时诊断 API 将 CPU↔CUDA 差异拆成可复现、可哈希、可纯 Go 校验的容量/mask/图拓扑/provider/chunk 因子；证明 v3 CUDA 的 capacity-shaped mask 敏感性符合 32-modulus 等价类，v4 动态 KV 消除了该容量敏感性（CPU/CUDA 均 `max1==max96`），并量化 v3/v4 CPU 图拓扑 delta 与 vision tower provider delta。
- 负面/未解决：仍是单机、单 2B 制品对、单 golden 260-token 夹具、单次诊断 prefill、无 decode loop/任务质量/长上下文/4B 复测；mod-32 kernel 内部机制未证；embed 与 decoder provider 未拆分；chunked 只测 128×3；未做跨平台/GPU 型号/驱动复验；contract v4 仍未发布/未采纳（`recommended=false`）、生产默认未改；Phase 45/46/50 负结果、Phase 44 未签署、4B v4 12 GiB 显存悬崖、源权重缺失与任务质量/人工标注等遗留仍按 `doc/todo.md` 后续推进。
- 未改变：`vision/wevisone`、`vision/vlm/eval`、`vision/qwen3vl` 生产逻辑（仅新增诊断 API/测试）、`ort`、`vendor/`、`models/`、tokenizer/golden/阈值、Phase 1–50 冻结报告与源码清单、已发布 2B/4B manifest 与 contract v3 默认。
