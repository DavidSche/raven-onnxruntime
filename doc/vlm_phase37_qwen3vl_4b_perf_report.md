# Phase 37 报告：Qwen3-VL-4B FP16 长上下文 prefill、显存与吞吐基准

- **日期**：2026-12-31
- **范围**：已发布 Qwen3-VL-4B-Instruct FP16 ONNX 制品（4B manifest SHA-256
  `5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782`，
  `model_version=1.1.0`，`active_variant=fp16`）在单机 Windows x64 +
  RTX 4070 Ti 12 GiB 上的长上下文 prefill / 显存压力侦察、32-token decode
  吞吐与顺序请求吞吐。
- **结论**：产出冻结基准报告
  `tools/vlm_m37/out/benchmark-report-fp16.json`（17,476 B，SHA-256
  `3a89650a0c73a30cbfeea775554607ac25a020c8743649b983dc7fd1fc3cbcfd`）。
  CUDA/CPU 的 canonical 3 步 L5 校验与 32 步 greedy 序列均精确一致；
  顺序 3-token 请求吞吐与 decode 吞吐被量化记录；**长上下文在 4586 与
  6086 token 出现显著超线性退化（prefill 13.01 s / 55.28 s），且峰值
  整卡显存达到 11.96 GiB / 12.28 GiB 上限附近**。本阶段只冻结性能证据与
  问题定位，不修改模型、推理实现或任何历史冻结制品，也不宣称长上下文
  已优化或已支持 8192 token。

## 1. 冻结报告身份与运行条件

| 字段 | 值 |
| --- | --- |
| schema | `m37-qwen3vl-4b-fp16-benchmark-report-v1` |
| report_type | `vlm_m37_qwen3vl_4b_fp16_performance_benchmark` |
| method | `live_go_runtime_windows_x64_rtx4070ti_12gib: subprocess_per_long_context_point, one_in_process_cuda_engine_and_one_cpu_engine_for_validation_decode_and_sequential_request_throughput; greedy_degree_0; whole_device_nvidia_smi_memory_polling` |
| generated_at | `2026-12-31T08:10:39Z` |
| host | Windows/amd64，24 逻辑 CPU，Go `go1.26.2`，`NVIDIA GeForce RTX 4070 Ti`，总显存 12,282 MiB，driver `621.47` |
| model | `qwen3-vl`，`Qwen/Qwen3-VL-4B-Instruct@ebb281ec70b05090aa6165b016eac8ec08e71b17`，weights SHA-256 `0b6fede7…d3209`，export record SHA-256 `d5946abe…0263`，`graph_contract_version="3"`，`threshold_version="m4-fp16-thresholds-v2"` |
| fixture | canonical `small_96x64`（seed 20261234，64×96 PNG），raw RGB SHA-256 `68610c15…12bbc`，PNG SHA-256 `c5d4fa12…beb3e`，输入 `[1,86]`、grid `[[1,14,20]]`、pixel_values `[280,1536]`、冻结 token `[1986,2168,7952]` |
| ORT | `1.32.0`，显式 `cfg.OnnxRuntimeLibPath` 指向仓库外 GPU DLL；CPU 与 CUDA session 均开启 manifest hash verification（`SkipFileHashVerify=false`） |

说明：4B long-context 点位使用独立子进程逐点运行（每个点位重新初始化
engine、重新做 manifest hash verification、重新创建 ORT session），避免
同一进程内 ORT arena 残留/释放不完整影响显存峰值；canonical 校验、
32-token decode 与顺序请求吞吐则在每个 provider 的同一个进程内完成。
GPU 显存采样使用整卡 `nvidia-smi --query-gpu=memory.used --loop-ms=100`，
记录的是整卡采样峰值，不是进程级 allocator 峰值。

## 2. Canonical 校验、decode 与顺序请求吞吐

两份 provider report 均要求严格 EP 放置与无 fallback：

| provider | policy / placement | session init | hash verify | 3 步校验 | 3 步 prompt/image/chunks | 3 步 prefill/decode/wall |
| --- | --- | --- | --- | --- | --- | --- |
| CUDA (`require_gpu`) | `cuda`，`CUDAInitialized=true`，`StrictEP=true`，vision/decoder=`cuda`，embed=`cpu`，`fallback_reason=""` | 9.821975 s | true | exact=true，`[1986,2168,7952]` | 86 / 70 / 1 | 58.018 ms / 68.277 ms / 0.161807 s |
| CPU (`cpu_only`) | `cpu`，`CUDAInitialized=false`，`StrictEP=false`，vision/embed/decoder=`cpu` | 32.301333 s | true | exact=true，`[1986,2168,7952]` | 86 / 70 / 1 | 6,096.004 ms / 2,050.499 ms / 10.525398 s |

- **32-token greedy decode（canonical fixture，Temperature=0）**：
  - CUDA：`decode_tokens_per_second=29.483580`，生成 32 token，finish=
    `max_new_tokens`；decode tokens 前 5 个 `[1986,2168,7952,311,387]`。
  - CPU：`decode_tokens_per_second=0.979514`，生成 32 token，finish=
    `max_new_tokens`。
  - `cross_provider.decode_tokens_match=true`：CUDA 与 CPU 的 32 token
    序列完全一致。该字段被如实记录，但本阶段只把冻结的 canonical 3 步
    L5 校验作为 parity 门禁。
- **顺序请求吞吐（5 次 canonical 3-token 请求，单 engine 串行）**：
  - CUDA：total wall `0.697013 s`，`requests_per_second=7.173467`，
    `generated_tokens_per_second=21.520400`。
  - CPU：total wall `48.663477 s`，`requests_per_second=0.102746`，
    `generated_tokens_per_second=0.308238`。
  - 每次请求的 token 都必须精确等于冻结 `[1986,2168,7952]`；任一请求不
    精确匹配时 runner 拒绝写报告。
- **并发/吞吐限制**：`concurrency.supported=false`、`measured=false`，
  `reason` 明确记录 `vlm.Engine.Generate` 用 `opMu` 串行化调用，因此
  并发请求吞吐当前不支持/未测量，且不会在 12 GiB 卡上尝试多 engine 并发
  4B session。

## 3. 长上下文 prefill 与整卡显存

长上下文 prompt 为
`strings.Repeat("benchmark context token ", repeat) + "What is in this image?"`，
每个点位生成 2 个 greedy token（MaxNewTokens=2，Temperature=0），返回
`finish_reason="max_new_tokens"`。每个点位都重新创建 CUDA engine。

| repeat | prompt tokens | text tokens | prefill chunks | prefill ms | decode ms | wall s | sampled peak GPU MiB | post-case GPU MiB | 2-token sequence |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 86 | 16 | 1 | 57.544 | 41.500 | 0.126 | 9,226 | 305 | `[1986,2168]` |
| 100 | 386 | 316 | 1 | 108.303 | 39.329 | 0.179 | 9,396 | 305 | `[1986,2168]` |
| 400 | 1,286 | 1,216 | 2 | 426.763 | 36.925 | 0.503 | 10,600 | 305 | `[1986,2168]` |
| 700 | 2,186 | 2,116 | 3 | 867.126 | 38.419 | 0.948 | 11,225 | 306 | `[785,2168]` |
| 1,000 | 3,086 | 3,016 | 4 | 1,465.399 | 35.591 | 1.543 | 11,551 | 306 | `[785,2168]` |
| 1,500 | 4,586 | 4,516 | 5 | 13,012.754 | 38.737 | 13.098 | 11,958 | 307 | `[785,2168]` |
| 2,000 | 6,086 | 6,016 | 6 | 55,276.331 | 38.562 | 55.365 | 11,914 | 307 | `[785,2168]` |

关键观察：

1. **86 → 3086 token（1 → 4 chunks）prefill 近似随 token 数增长**：
   57.5 ms → 108.3 ms → 426.8 ms → 867.1 ms → 1,465.4 ms；decode 基本
   恒定在 35–41 ms（2 token，报告 `decode_duration_ms` 包含之间开销），
   说明 4 chunks 以内的长 prompt 仍处于可接受区间。
2. **3086 → 4586 → 6086 token 出现数量级跳变**：prefill 从 1.47 s 跳至
   13.01 s，再跳至 55.28 s；同时整卡显存峰值从 11,551 MiB 上升到
   11,958 MiB（5 chunks）与 11,914 MiB（6 chunks），距离 12,282 MiB
   设备上限仅余约 300–370 MiB。6 chunks 的峰值没有继续单调升高，符合
   “接近显存上限后部分分配/工作集被换页或回退到共享内存/主机侧”的
   可能表现，但本阶段没有 ORT/CUDA profiler 或 allocator 级证据，
   **不能把根因断言为单一机制**；候选原因包括显存压力导致的 WDDM
   共享内存/主机换页、长 past 的 attention/workspace 分配失败回退、
   或 chunk 边界下的算子路径变化。
3. **显存释放**：每个点位子进程退出并等待 300 ms 后，整卡显存回落到
   305–307 MiB（`idle_before_mib=305`），说明当前没有跨点位残留泄漏；
   但进程内峰值已逼近整卡上限，6086 token 是本次在不冒 OOM 风险前提下
   测量的最大点位（**7586/8192 token 未基准**，不能宣称 8192 可用）。
4. **点位 token 差异**：repeat 0/100/400 的 2-token 输出为
   `[1986,2168]`，repeat 700 及以上变为 `[785,2168]`；该差异按输入
   上下文变化如实记录，报告锁定实际 token 与 `tokens_sha256`，不把它
   当成错误或跨点位 parity 门禁。
5. **开发期抖动观察（非冻结 JSON 字段）**：Phase 37 侦察阶段曾用临时
   探针在相同参数下观测到不同结果（例如 reps=900 曾出现约 1.327 s 与
   10.478 s 的两次 wall），因此本报告采用“每点位独立子进程 + 固定顺序
   + 单次采样”的可复现口径，并明确记录该抖动现象；后续性能门禁必须
   增加重复采样分布（中位数/分位数/显存峰值区间），不能只凭单次结果
   宣称稳定。
6. **补充诊断：PrefillChunkTokens 对长上下文耗时有决定性影响（非冻结
   JSON 字段）**：为区分“长 past 的 attention FLOPs 超线性”与“chunk
   相关临时 workspace/显存压力”，Phase 37 另用临时探针（不在仓库内，
   未写入冻结 JSON）对同一 prompt 做了 chunk 大小对照，greedy 输出均与
   对应报告点位一致：
   - prompt 4586 tokens（repeat=1500）：默认 chunk 1024 = 13.01 s
     （报告）/ 15.67 s（侦察期另一次）；chunk 512 = 2.82 s、3.11 s；
     chunk 2048 = 102.40 s；
   - prompt 6086 tokens（repeat=2000）：默认 chunk 1024 = 55.28 s；
     chunk 512 = 60.82 s；chunk 256 = 5.28–5.31 s；chunk 128 = 6.15 s。
   上述结果与“剩余显存不足以容纳某一 chunk 尺寸的临时 workspace/arena，
   触发 WDDM 共享内存换页或分配回退”一致：当 KV/past 增长使剩余显存
   进一步缩小时，4586 tokens 下仍快的 chunk 512 在 6086 tokens 下也
   退化到 60.8 s，而更小的 chunk 256 仍保持约 5 s。该证据仍是单机单次
   探针（部分点位重复 2 次），**不是根因定论**；需要在下一阶段用
   ORT/CUDA profiler、显存 allocator 与 `PrefillChunkTokens` 多轮对照
   确认，并评估默认 chunk 调整对冻结源码清单/manifest 的影响。

## 4. 报告 limitations（7 条，与冻结 JSON 一致）

1. 单一 Windows x64 主机（RTX 4070 Ti 12 GiB）上的 live Go `vision/vlm`
   基准，使用 canonical 96×64 fixture；不是任务质量或多图证据。
2. 每个长上下文点位在独立子进程中开启 manifest hash verification 并
   生成 2 个 greedy token；计时反映单图 prefill 扩展性，不是长输出
   decode；独立子进程用于避免 ORT arena 跨点位残留。
3. 峰值显存是整卡 `nvidia-smi memory.used` 100 ms 采样，不是进程级
   allocator 峰值；6086 token 已接近 12 GiB 设备上限且耗时约 55 s，
   因此未测 7586/8192 token。
4. 32-token decode 吞吐与 5 次 canonical 3-token 顺序请求吞吐均在单
   engine 上测量；`vlm.Engine.Generate` 通过 `opMu` 串行化调用，因此
   并发请求吞吐不支持/未测量，也不在 12 GiB 卡上尝试多 engine 并发。
5. 跨 provider 32-token 一致性记录在
   `cross_provider.decode_tokens_match`，但只有冻结 canonical 3 步
   validation 是 parity 门禁；CPU FP16 是对照基线，不是优化后的 CPU
   部署目标。
6. INT8/INT4 变体、CUDA graph capture、多图/多轮/视频、超过 6086 token
   的长上下文以及非 Windows/CoreML 平台均未在本报告中测量。
7. 未修改模型权重、ONNX 图、M6 golden、阈值或 Phase 35 已发布 manifest；
   报告绑定未变的 4B manifest SHA `5d71b019…d782`。

## 5. 冻结证据与纯 Go 门禁

- 报告：`tools/vlm_m37/out/benchmark-report-fp16.json`，17,476 B，SHA-256
  `3a89650a0c73a30cbfeea775554607ac25a020c8743649b983dc7fd1fc3cbcfd`。
- 工具：
  - `tools/vlm_m37/qwen3vl4bbench/`：live 基准 runner（manifest SHA /
    fixture 哈希 / execution placement / token 与 timing / 显存采样全部
    强制校验；验证失败不写报告）。
  - `tools/vlm_m37/qwen3vl4bbenchcheck/`：纯 Go 校验器；`peekSchema` +
    `DisallowUnknownFields()` + 拒绝尾部 JSON；锁定报告 schema/method/
    host/model/fixture/execution/validation/decode/request 吞吐/长上下文
    机位与显存 envelope；重算 token SHA、decode TPS、请求吞吐公式、跨
    provider token 一致性；校验 7 条 limitations 披露关键词；`-manifest`
    时绑定 4B manifest（18 文件、无量化路径、Phase 34/35 报告摘要、
    `active_variant=fp16`、decoder 摘要）。
- 测试：冻结报告 SHA 锁定、约 180 项报告字段 mutation（含两类 provider、
   校验、decode、请求吞吐、长上下文、显存、并发、limitations）、封闭
   schema/尾部 JSON、CLI `-expected-sha256`/manifest 绑定路径、17 项
   4B manifest mutation；`go test ./tools/vlm_m37/...`、`go vet`、
   `golangci-lint run ./tools/vlm_m37/...` 通过（0 issues）。
- CI：在 Phase 36 步骤后新增 Phase 37 校验步骤，锁定报告 SHA；本地
   4B manifest 存在时附加 `-manifest` 与
   `-expected-manifest-sha256 5d71b019…d782`；报告/manifest 缺失时按
   既有策略跳过对应检查。
- 既有冻结哈希复核未变：4B manifest `5d71b019…d782`、2B manifest
  `671924b9…75188`、Phase 34 报告 `c1eb99ec…07cff`、Phase 35 报告
  `671b352f…4306`、Phase 36 四份报告 SHA 不变。本阶段仅新增
  `tools/vlm_m37` 与文档/CI，**未改动 `vision/` 生产代码**，因此
  `02_hash_sources.py` 的冻结源码清单不受影响。

## 6. 下一阶段未实现任务

1. **4B 长上下文 prefill/显存根因与优化（最高优先级）**：需要用
   ORT/CUDA profiling（kernel/allocator/显存分配与 page-fault/共享内存
   证据）确认补充诊断中 chunk 尺寸相关的 workspace/显存压力假设；实现并
   验证安全的 chunk/KV/workspace 策略（不能把临时探针的 chunk 256 直接
   当成生产默认），并在 12 GiB / 更大显存设备上以多轮重复复测
   4586/6086/7586/8192 token。当前冻结证据证明默认 1024 chunk 在
   3086→4586→6086 出现约 10 s/40 s 级额外代价，且 6086 token 峰值已
   逼近 12 GiB 上限；不能宣称 8192 token 长上下文可用，也不能在未验证
   前发布默认配置变更。
2. **4B 完整性能基准与稳定性门禁**：需多点重复采样（中位数/分位数/
   抖动区间）、decode 长输出、多图/多轮/视频、并发与多 engine 吞吐、
   峰值显存（进程级 + 整卡）、CUDA graph capture、不同 resolution/batch、
   以及 `darwin-arm64`/`linux-x64`/CoreML 平台证据；当前仅单机单图
   canonical + 单次长上下文点位。
3. **4B 量化变体精度门禁/采纳决策**：Phase 36 的 INT4/INT8 均未通过
   精度门禁且 INT8 CUDA `load_failed`；需校准/QAT/分层量化与新阈值版本，
   不可在门禁前发布量化变体。
4. **CUDA 兼容 INT8 方案**：将动态 QOperator 替换为严格 CUDA EP 兼容的
   op 集（如静态 QDQ），补齐 GPU 对拍、timing 与误差元件证据。
5. **4B 任务能力与质量评测**：4B 无 `mask_decoder` 与 `<OBJ>` token
   （`ObjTokenID=-1`），仅 `image_qa`；OCR、Counting/VQA、Referring、
   mask/segmentation 与人工标注质量评测缺数据集与签署。
6. **2B CUDA 量化复评**：Python ORT 无 CUDA provider 且 2B 源权重已
   清理；需恢复源权重/GPU 全量 M6 golden 与阈值重跑，并完成
   manifest/graph-contract bump。
7. **混合 CUDA mask decoder 优化与官方 batch 语义**：Phase 31 实测单
   mask CPU 解码 18.18 s 占 segmentation 约 96.5%，
   `decoder_batch_size=16`、高分辨率 refine 约 3 GiB
   `[Q,24,2,1024,1024]` FP32 张量；严格 CUDA-only 不可行，需要混合
   CUDA 设计与正式 batch 语义。
8. **完整人工标注数据集与能力签署**：5000 图 COCO benchmark、官方
   mask AP/AR、80 类、OCR、Referring、Counting-points、VQA、Matting
   缺 GT/资产与签署。
9. **正式任务 API 与 manifest 全能力签署**：下一代制品需写 2B
   `vlm.safety`、把 `count_box` 纳入 `capabilities.tasks` 并重签所有
   manifest-bound 报告；4B 亦需在能力验证后走同版本化签署。
10. **评测工程化残留**：llama.cpp（缺 `llama-cli`/`*.gguf`）、R12 文档、
    更多 YOLO 变体；`groundingdino`/`groundedsam2`/`efficientsam3` 资产
    回归缺资产；Depth-Anything-3 真实 ONNX 回归受静态 518×518 限制；
    预处理 parity vs OpenCV 需系统 Python 3.10 + cv2。

## 7. 复现入口

```bash
export PATH="/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.9/bin:$PATH"
GOCACHE=E:/tmp-gocache go run ./tools/vlm_m37/qwen3vl4bbench \
  -model-dir ../models/vlm/qwen3-vl-4b-onnx \
  -ort-lib E:/study-place/Davidche/2026/raven/lib/onnxruntime-win-x64-gpu_cuda12-1.32.0/lib/onnxruntime.dll \
  -out tools/vlm_m37/out/benchmark-report-fp16.json

GOCACHE=E:/tmp-gocache go run ./tools/vlm_m37/qwen3vl4bbenchcheck \
  -report tools/vlm_m37/out/benchmark-report-fp16.json \
  -expected-sha256 3a89650a0c73a30cbfeea775554607ac25a020c8743649b983dc7fd1fc3cbcfd \
  -manifest ../models/vlm/qwen3-vl-4b-onnx/manifest.json \
  -expected-manifest-sha256 5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782
```

> 重新生成会刷新 `generated_at`、session init 与 timing 实测值，因此新报告
> 的 SHA 不同；需要更新校验器测试中的冻结 SHA 常量并在确认数值/披露仍
> 真实完整后重新入库。仓库内已入库的冻结报告是上述 SHA 的单一基线。
