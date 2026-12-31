# ADR 0044: Qwen3-VL-4B FP16 稳定性、尾延迟与多分辨率纯观测门禁（未签署、未采纳）

- **状态**：Accepted
- **日期**：2026-12-31
- **适用阶段**：Phase 43（承接 Phase 37/39 缺失的尾延迟分位数、128-token 长输出、跨分辨率 parity、串行化语义与显存包络观测）

## 背景

Phase 37/39 已建立 Qwen3-VL-4B FP16 的长上下文/显存悬崖与根因证据，但缺少：

1. canonical 16-token 短窗口的重复尾延迟分位数（p50/p90/p99 等）；
2. 128-token 更长自回归输出在 CUDA/CPU 两侧的一致性；
3. 不同分辨率输入的 CUDA/CPU token parity；
4. 同 engine 并发调用的真实语义（`opMu` 串行化）声明；
5. CUDA 阶段的整卡显存包络采样。

同时，动态 KV 容量 / 有效长度 attention 属于会改变 `vision/vlm` 语义的实现性优化，需要版本化 rollout 与重签 manifest-bound 报告，不宜与本轮观测混做。因此本阶段选择**纯观测、零生产改动**的稳定性证据门禁。

## 决策

### 1. 独立稳定性 runner

- 新增 `tools/vlm_m43/qwen3vl4bstability`：
  - 启动即硬校验已发布 4B manifest（SHA `5d71b019…d782`，14,984 B）、canonical 夹具 raw/PNG SHA、`checkExecution` 放置断言（CUDA strict EP、vision/decoder 在 CUDA、embed 在 CPU；CPU 全 CPU 且 `CUDAInitialized=false`）、ORT 1.32.0、variant `fp16`、activation `float16`、graph contract `3` 与 `ModelArtifactID` 的 `#manifest-sha256:<sha>` 绑定。
  - canonical 内嵌 `small_96x64.png`（Phase 34 fixture）；运行期确定性生成 `blocks_192x128_seed20261241` 与 `stripes_320x240_seed20261242`（硬编码 raw/PNG SHA，不落盘）。
  - 两 provider（CUDA `require_gpu` / CPU `cpu_only`）依次执行：canonical 3-token validation、16-token tail（1 warmup + 9 repeats，nearest-rank 分位数）、128-token long output、3 组分辨率 parity（`max_new_tokens=3`）；CUDA 侧另做同 engine 顺序/并发两调用探针与 100 ms `nvidia-smi` 整卡显存采样。
  - 明确标注 `ConcurrentThroughputSupported=false`、`MultiEngineTested=false`；串行化探针仅证明同 engine `opMu` 串行化，不建立并发吞吐声明。
  - 所有计时与显存数字标记为单机 observation-only，不宣称性能验收或 SLO。

### 2. draft 证据门禁

- 门禁版本：`m43-fp16-stability-evidence-gate-v1-draft`；不修改 `m4-fp16-thresholds-v2`、manifests、历史报告或生产代码。
- 14 项标准（顺序固定）：canonical validation CUDA/CPU；tail token stability CUDA/CPU；tail percentile consistency CUDA/CPU；tail cross-provider match；128-token long cross-provider exact；3 分辨率 cross-provider exact；分辨率有效终止；canonical 冻结前缀全路径保持；同 engine 串行化探针；显存包络（`0 < idle <= peak <= total` 且 post>0，interval=100 ms）；8 项 coverage 缺口显式声明。
- 状态固定：`draft=true`、`signed=false`、`adopted=false`、`partial_coverage=true`、`complete_performance_gate=false`、`recommended_for_adoption=false`、`recommendation_is_binding=false`、`adoption_status=not_adopted_observation_and_partial_coverage_pending_owner_review`；始终保留 3 条阻断理由（未签署 draft；覆盖缺口；n=9 尾延迟样本不足）。
- 判定诚实性优先：额外两个分辨率夹具实测 prompt/image tokens 与 chunks 为 85/70/1 与 96/80/1，均满足冻结校对；不把它们假设为与 canonical 相同的 86/70/1。

### 3. 冻结报告与纯 Go 校验

- 冻结报告：`tools/vlm_m43/out/stability-report-fp16.json`（36,551 B，SHA-256 `c2a5f0e760bed1c3a9fef4ed29f633531b60811416742c562c19e5f7a7e531df`，schema `m43-qwen3vl-4b-fp16-stability-report-v1`，generated_at `2026-12-31T15:21:46Z`），不覆盖任何历史报告。
- 新增 `tools/vlm_m43/qwen3vl4bstabilitycheck`：封闭 schema（`DisallowUnknownFields()` + 拒绝尾部 JSON），锁定报告 SHA/bytes、host/model/fixture 元数据、canonical/长输出/分辨率 token SHA 与 prompt/image/chunk 计数；独立重算 nearest-rank 分位数、TPS、cross-provider、resolution summary 与串行化 ratio；14 项 gate criteria 逐项 DeepEqual；9 条 limitations 锁定；支持 `-expected-sha256` 与 `-manifest`（绑定未变的 Phase 35 4B manifest，校验 Phase 34/35 报告摘要并拒绝 `int4/`/`int8/`/`int8-qdq/`/`fp32/` 或未知文件/变体）。测试含 405 项 mutation、未知字段/尾部 JSON、manifest 未发布量化变体拒绝。
- 既有冻结资产保持不变：4B manifest `5d71b019…d782`、2B manifest `671924b9…75188`、Phase 1–42 全部冻结报告、ONNX 图/权重、M6 golden、阈值、`vision/` 生产代码、`tools/vlm_m1` 与冻结源码清单。
- CI 在 Phase 42 段之后、multi-DLL matrix 段之前新增 Phase 43 报告校验步骤：报告缺失 skip，本地 4B manifest 存在时附带 manifest SHA 绑定。

### 4. 结果

- 一致性：两 provider validation 均为 `[1986,2168,7952]`；16-token tail 9 次重复均与 warmup 一致且 CUDA/CPU 完全相同（SHA `ce4b0544…1193`）；128-token long 两侧完全一致（`matched_prefix=128`、`first_mismatch=-1`，SHA `4a5e7ece…db58`）；3 分辨率 parity 全部一致且保持冻结前缀（96×64 `[1986,2168,7952]`、192×128 `[3862,525,3070]`、320×240 `[28715,389,279]`）。
- 同 engine CUDA 串行化探针：顺序 0.271590 s / 并发 0.269364 s，比值 `0.991804`，token 均为冻结前缀；`serialized_by_same_engine_lock=true`。
- 尾延迟（单机观察）：CUDA tail wall p50 579.3612 ms / p90=p99=max 587.0789 ms，decode TPS p50 31.490546 / p90 32.012991；CPU tail wall p50 24,631.2190 ms / p90=p99=max 25,864.2716 ms，decode TPS p50 0.958231 / p90 0.963077。128-token long：CUDA wall 4.395305 s（29.658005 TPS），CPU wall 152.408966 s（0.886030 TPS）。
- 显存：idle 965 MiB、采样峰值 9,958 MiB、CUDA 后 1,148 MiB（total 12,282 MiB，interval 100 ms）。
- draft gate 14/14 通过，但 `recommended_for_adoption=false`、`adoption_status=not_adopted_observation_and_partial_coverage_pending_owner_review`、`active_variant=fp16` 不变。

## 后果

- 补齐 Phase 37/39 缺失的短窗口尾延迟分位数、128-token 长输出跨 provider parity、3 组分辨率 parity、同 engine 串行化语义与显存包络观测；所有新证据以 draft gate 14/14 记录，不改变生产默认值、不签署/采纳任何量化变体、不改动 manifest 或阈值。
- 仍未覆盖：真实并发/多 engine 吞吐、batching、CUDA Graph capture、跨平台（darwin-arm64/linux-x64/CoreML/CUDA13）、多图/多轮/视频、8190-token 精确 prompt、更长（数百至上千 token）输出与真实任务质量评测；n=9 尾延迟样本不足以作生产 p95/p99 声明。
- 本阶段未实现：4B 安全 KV 优化与版本化 rollout（动态 KV 容量/有效长度 attention + 8190-token/chunk 复测）；4B 量化变体正式门禁签署/采纳/manifest rollout；完整性能基准与稳定性门禁；4B 任务能力与质量评测；2B CUDA 量化复评（阻塞）；混合 CUDA mask decoder 与官方 `decoder_batch_size=16` batch 语义；完整人工标注数据集与能力签署；正式任务 API 与 manifest 全能力签署；评测工程化残留（llama.cpp/R12/YOLO 变体、groundingdino/groundedsam2/efficientsam3 资产回归、Depth-Anything-3 真实 ONNX 回归、预处理 parity vs OpenCV）；兄弟仓库 raven-go 的 `MaskThreshold` 未提交改动。
