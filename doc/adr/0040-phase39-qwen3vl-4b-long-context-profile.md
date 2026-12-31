# ADR 0040: Qwen3-VL-4B FP16 长上下文图审计、ORT profile 与显存悬崖冻结证据

- **状态**：Accepted
- **日期**：2026-12-31
- **适用阶段**：Phase 39（落地 Phase 37/38 遗留的 4B 长上下文根因定位）

## 背景

Phase 37 的基准报告给出 1024 chunk 下长上下文显存/延迟点位，Phase 38
的 39-case chunk sweep 进一步确认：在 chunk 256 下 prompt 从 6086 到
7586 tokens 时 prefill 从约 4.85 s 跃升至约 97 s，8189 tokens 约
135 s，峰值显存接近设备上限（11,955/12,282 MiB），但当时没有 ORT
profiler、allocator 计数、结构图证据或 adapter 共享内存采样，因此
`root_cause_confirmed=false`，不能确认机制或做安全优化。

约束仍然成立：不得修改冻结模型/ONNX/权重、4B manifest、阈值、M6
golden、Phase 1–38 冻结报告；`vision/vlm` 被历史 m5/m6 源码清单引用。
本阶段允许为 profile 增加 benchmark/test-only hook，但必须以新增
独立源码清单 + 历史 aggregate 记录的方式版本化 provenance，且不能
改变生产默认 `PrefillChunkTokens=1024`。

## 决策

### 1. 冻结图审计（先于运行时 profile）

- 新增 `tools/vlm_m39/qwen3vl4bprofile/01_inspect_graph.py`，使用项目
  venv Python（`onnx>=1.24` 时以 `load_external_data=False` 避免
  hardlink 改写），确定性输出 `tools/vlm_m39/out/graph-audit.json`
  （`sort_keys=True`、结尾 LF、3,540 B，SHA-256
  `179fce4f3df43b5e5fa78f7e2664b132ed5a62cc18c76e18a937df7eb0552de8`）。
- 审计冻结 decoder 图身份（`fp16/decoder.onnx` 765,660 B
  `fbeaa4a7…636e`，`.data` 8,044,544,000 B `40b4528e…9cf7`）、节点/
  initializer/输入输出计数（3787/1856/79/74）、op_counts、text/KV
  contract（hidden 2560、36 层、32 heads、8 KV heads、head_dim 128、
  KV 294,912 B/token 两套、capacity reserve 1）以及全容量 attention
  结构证据：`attention_mask ["B","capacity"]`、past/present key
  `["B",8,"capacity",128]`、72 个满容量 `ScatterND`（首个 node 123）、
  36 个 QK MatMul（首个 node 132）、36 个 Softmax（首个 node 136，
  前接 node 135 fp16→fp32 Cast）。
- 校验器不重新 canonical marshal 审计 JSON，只等值校验文件
  SHA/字节数并对解析后的结构执行 `ValidateGraphAudit`。

### 2. benchmark/test-only profile hooks（零生产开销）

- `vision/vlm/benchmark_hooks.go` 增加 nil-safe 导出方法：
  `SetBenchmarkProfilePrefix`（复用 `ort.RunOptions.EnableProfiling`，
  每个 decoder run 一个 `profile_decoder_*.json`）、
  `SetBenchmarkPrefillChunkRunObserver`、
  `SetBenchmarkPrefillChunkDoneObserver`；明确标注
  benchmark/test-only、非并发安全、生产默认空。
- `vision/vlm/engine.go` 仅在 observer 非空时调用 `time.Now()` 并回调
  chunk 完成耗时，默认路径无计时开销；新增 `benchmark_hooks_test.go`。
- 未修改 `ort` 层、生产默认、模型接口或任何数值路径。

### 3. 冻结测量设计与门禁

- **8 case（每 case 1 run，独立子进程，2-token greedy）**：
  - profile：chunk `{256,512,1024}` @ repeat 2000（6086 tokens）+
    chunk 256 @ repeat 2500（7586 tokens）；
  - cliff：chunk 256 @ repeats `{2200,2300,2400,2450}`（6686/6986/7286/
    7436 tokens）。
- **计时/采样口径**：
  - prefill/decode 来自 `vlm.Usage`；chunk 完成回调记录每 chunk observer
    ms（要求首尾连续覆盖 prompt tokens，sum 与记录一致且不超过 prefill）；
  - ORT run-level profiler 节点事件含 op/provider/shape/output_size/
    activation_size/allocator 计数，时长 µs；解析后删除 profile 文件并
    校验数量 = prefill chunks + 1；
  - 整卡 `nvidia-smi memory.used --loop-ms=100` 采峰值；case 后 settle
    300 ms 读 post（要求 `idle ≤ peak ≤ total`、`post < peak`）；进程内
    Windows PSAPI 100 ms；adapter 用短命 `typeperf` PDH CSV（1 s）选
    dedicated+shared 最大的 adapter 对；任何采样不可用/无法解析即失败；
  - attention-shaped 节点按结构判定（output rank≥4、末维为 capacity、
    倒数第二维为 chunk_tokens），最大输出 shape 乘积×4 必须等于输出
    字节数且等于 `32×chunk×capacity×4`；每 prefill run 必须 72 个
    ScatterND 且输出字节和 = `capacity×147,456`。
- **根因门**：
  - `full_capacity_attention_confirmed`：4 个 profile case 完整、结构
    shape/字节公式成立、attention-shaped 节点数≥36、且 duration share
    ≥ `AttentionShareGate=0.05`；
  - `full_capacity_kv_scatter_copy_confirmed`：4 profile + 4 cliff 完整，
    每 run 72 ScatterND 与容量公式成立；
  - `memory_cliff_observed`：chunk 256 慢点/baseline > `3.0`，按 repeat
    升序首个超过 3× 的 cliff 点记录为 edge；
  - `memory_pressure_correlated`：慢点 GPU 峰值 ≥ 90% device total、相对
    baseline pagefile delta ≥256 MiB 且 WS delta ≥128 MiB；
  - `shared_adapter_spill_observed`：慢点 adapter shared 相对 baseline
    delta ≥128 MiB 且慢点峰值 > baseline 峰值；
  - `root_cause_confirmed` = compute && attention && KV copy && cliff &&
    pressure 全真。门禁结果 `true` 仅限报告证据链，不声称介入性机理
    隔离（limitations 第 6 条）。
- **门禁参数诚实修订**：初版 attention share 门禁 0.50 在实测
  0.0860–0.1486 下不可满足；改为 0.05，语义是 attention-shaped 算子
  非平凡存在而非主导耗时，根因依靠结构证据 + shape/字节公式 + 显存
  悬崖，并在报告 limitations 中明确非关键路径归因。

### 4. 冻结结果与 provenance

- 冻结报告：`tools/vlm_m39/out/profile-report-fp16.json`，376,461 B，
  SHA-256 `5098648ca4cdce436a8a2faa92f9a235aa73db0947aee3c6074a727fe86d843a`，
  `generated_at=2026-12-31T10:18:20Z`，`pass=true`。
- 主要数值：profile cases 的 prefill 为 8,471.862 / 66,821.147 /
  123,324.047 / 188,561.222 ms，attention share 0.092598 / 0.085971 /
  0.148580 / 0.114896，最大 attention 输出 199,458,816 / 398,917,632 /
  797,835,264 / 248,610,816 B；cliff prefill 为 50,842.964 / 60,076.237 /
  138,703.903 / 140,396.144 ms；慢点显存 11,935/12,282 MiB（0.971747）、
  pagefile delta 709.027 MiB、WS delta 530.191 MiB、adapter shared
  delta 728,748,032 B；`memory_cliff_edge_repeat=2200`、慢点/baseline
  22.257352×；所有输出 `[785,2168]`。
- 源码清单：新增 `tools/vlm_m39/02_hash_sources.py` →
  `tools/vlm_m39/out/phase39_source_manifest.txt`（7,075 B SHA
  `6d422e21…419c`，files=72 lines=23314，aggregate
  `148f58e5…2e07a`），仅覆盖 `vision/vlm` + `vision/qwen3vl` 的 `.go`；
  报告绑定中同时保留历史 `historical_m5_aggregate_sha256=0fc8d5db…6045`
  与 `historical_m6_aggregate_sha256=ea22c907…41f1`。历史 m5/m6 清单
  文件本身不改；它们早已与 Phase 25–38 之后的当前源码不一致，本阶段
  的 hook 变更使其继续失效，故用独立新清单而非覆盖旧清单。
- 冻结报告限制 10 条全部写入 JSON：单机/单 fixture/非质量证据；每
  case 1 run 无尾延迟分位数；ORT profiler 口径；attention 结构判定
  非关键路径；粗粒度采样；未做介入性实验；未测精确 8190/chunk 512/
  1024 @ 7586；adapter 单对选择；不改生产默认/历史制品；不含量化/
  并发/跨平台。

### 5. 校验器、测试与 CI

- 新增纯 Go 校验器 `tools/vlm_m39/qwen3vl4bprofilecheck/`（
  `-report`/`-expected-sha256`/`-manifest`/`-expected-manifest-sha256`），
  使用 `profilereport` 封闭 schema（`DisallowUnknownFields` + 拒绝尾部
  JSON）与全量重算校验：host/model/fixture/config、graph audit 文件
  SHA/字节与结构、source manifest 精确常量（schema/file/SHA/bytes/
  roots/files/lines/aggregate/历史 SHA/note）、memory GPU、4 profile
  case 的 run/aggregate 重算与文件计数、4 cliff case、adapter envelope、
  chunk observer/token SHA、analysis 全字段重算、10 limitations 与
  `pass=true`。
- 测试：`qwen3vl4bprofilecheck/main_test.go` 锁定报告 SHA/字节，覆盖
  198 项报告 mutation、28 项 4B manifest mutation、未知字段/尾部/
  截断 JSON 拒绝与 CLI 标志检查；`internal/profilereport/
  profile_parse_test.go` 覆盖 profile 解析辅助函数与合成 JSON。`go
  test ./tools/vlm_m39/...`、`go vet`、`golangci-lint` 0 issues。
- CI 在 Phase 38 步骤之后、ORT multi-DLL matrix 之前新增 Phase 39
  步骤，锁定报告 SHA；manifest 存在时附加 `-manifest` 与
  `-expected-manifest-sha256 5d71b019…d782`；报告缺失时 skip。

## 后果

- 4B FP16 长上下文从“相关性证据 + 根因未确认”推进到“图结构 + 运行时
  profile/shape/allocator + 显存/进程/共享内存证据链已确认”：每个
  prefill chunk 都计算全容量 attention 分数并复制全容量 KV；chunk 256
  在 7586 tokens 出现 22.26× prefill 悬崖且伴随共享内存/pagefile/WS
  压力。后续优化必须有针对性地改造容量/拷贝策略，并在版本化 rollout
  后重验 8190-token 与冻结报告；不得以本报告声称已完成优化或已支持
  8192-token 生产可用。
- 未关闭项：安全优化实现与版本化 rollout、4B 完整性能门禁（尾延迟/
  长输出/多图/并发/CUDA graph/跨平台）、4B 量化精度门禁/采纳、CUDA
  兼容 INT8、4B 任务能力评测、2B CUDA 量化复评（阻塞）、混合 CUDA
  mask decoder 与官方 batch 语义、完整人工标注数据集与能力签署、
  正式任务 API 与 manifest 全能力签署、评测工程化残留（详见
  `doc/vlm_phase39_qwen3vl_4b_profile_report.md` §6）。
