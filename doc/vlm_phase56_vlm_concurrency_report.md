# Phase 56 报告：WeVisOne-VL-2B 并发/吞吐/资源诊断（同 Engine 串行、双 Engine 并发与显存结构，18/18 门禁，纯诊断未采纳）

- **日期**：2027-01-01
- **范围**：对已发布 WeVisOne-VL-2B fp16 contract v3 制品在真实 CUDA EP 上诊断：detection/OCR baseline 可复现性、token budget 前缀一致性、同 Engine 4 并发串行语义、混合任务并发、10 次长尾延迟、双 Engine 并发、GPU 显存 100 ms 采样与逆序 Destroy；建立冻结报告、source manifest、纯 Go checker、ADR 0057 与 CI 校验。
- **结论（纯诊断、未改生产）**：`production_code_changed=false`、`production_changes_required=false`、`adoption_status=diagnostic_evidence_only_not_adopted`；**18/18 门禁通过、`gate_all_passed=true`**。同一个 Engine 上 4 并发请求在 `opMu` 上串行且输出逐位一致（wall ratio `1.0715`，诊断带 `0.5..3.0`）；两个独立 Engine 可并发且输出逐位一致（wall ratio `0.9424`，≤4.0），双 Engine 并发峰值显存 `10,122 MiB` 落在 12,282 MiB 设备内；混合任务与长尾均 exact（10 次 p95/p50 `1.0311` ≤3.0）；token budget 1/8/32/64 前缀一致；逆序 Destroy 后显存回落。计时/显存为单轮诊断样本，不构成 SLA 或生产改动依据。

## 1. 总体结果

- 环境：`windows/amd64`、Go 1.26.2、24 logical CPUs、NVIDIA GeForce RTX 4070 Ti 12,282 MiB、driver 621.47、ONNX Runtime 1.32.0、`require_gpu` strict CUDA EP（provider 分配：vision=`cuda`、embed=`cpu`、decoder=`cuda`、mask=`cpu`；`variant=fp16`、`activation_dtype=float16`、`graph_contract_version=3`）。
- 制品绑定：`models/vlm/wevisone-vl-2b-onnx`，manifest SHA-256 `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`（19,618 B，contract v3）；published `active_variant=fp32`，运行时显式选择 fp16；model revision `tencent/WeVisOne-VL-2B@fcf8c8ca7fa481b514005ef591c8b72bed39618a`。
- fixture 绑定：`multi_5obj_480x480.png`（3,409 B / `4178b172…33b6`，480×480，detection prompt 260 / image 225 tokens）；`ocr_chinese_512x256.png`（6,976 B / `d1a3462a…8f75`，512×256，OCR prompt 157 / image 128 tokens）。
- 冻结报告：`tools/vlm_m56/out/phase56_vlm_concurrency_throughput_resource.json`，**58,605 B / SHA-256 `36b2d64bd528adfd7dc60b773aaea667898f8fee9f77c32a0325935ad4581b96`**，`generated_at=2027-01-01T16:47:01Z`，schema `m56-vlm-concurrency-throughput-resource-v1`。
- 源码清单：`tools/vlm_m56/out/phase56_source_manifest.txt`，**76 文件 / 25,158 行**，7,538 B / SHA-256 `75cdfac4936b0a73422e6dfcecb7749a1a70fc3bbb08fe2716dbba766e5bf159`，aggregate `5bae49c4dd8b3fb3583b857b379af4e135f3ae33f5fd865431a519efbb01a923`；roots `vision/vlm,tools/vlm_m56`（绑定 `vision/vlm` 零改动）。

### 1.1 汇总指标

| 实验 | 规模 | 关键实测 | 结论 |
| --- | ---: | --- | --- |
| engine 加载 | 2 engines | engine1 `3234.0943 ms`、engine2 `2852.2042 ms`；两者执行配置与 model execution 相同（cuda/strict/fp16/contract 3） | 严格 GPU fp16 v3 绑定 |
| detect baseline | 3 次 × detection | `725.0897 / 727.7361 / 721.9037 ms`；31 tokens、5 items、prompt 260 / image 225；token hash `33687cd5…b845b` | 3/3 逐位一致 |
| OCR baseline | 2 次 × ocr | `292.8472 / 308.5489 ms`；12 tokens、1 item、prompt 157 / image 128；token hash `9093c75a…edae` | 2/2 逐位一致 |
| token budget sweep | budgets `{1,8,32,64}` | 1→`101.3036 ms`/1 tok/0 items/`max_new_tokens`；8→`256.2407 ms`/8 tok/0 items/`max_new_tokens`；32→`732.5382 ms`/31 tok/5 items/`stop`；64→`755.0475 ms`/31 tok/5 items/`stop`；32/64 与 detect baseline 位一致 | 前缀一致 |
| 同 Engine 4 并发 | 4 detection | 参考串行和 `2900.3588 ms`；wall `3107.7703 ms`；serialization ratio `1.0715123590915718`（带 `0.5..3.0`）；errors=0；输出全部位一致 | `opMu` 串行确认 |
| 混合任务并发 | 2 detection + 2 OCR | 参考串行和 `2035.8738 ms`；wall `2101.5829 ms`；errors=0；4 个输出与各自 baseline 位一致 | 混合精确 |
| 长尾延迟 | 10 次顺序 detection | `min=724.5579, p50=738.2585, p95=761.1992, max=761.1992, mean=743.29781 ms`；`p95/p50=1.0310740750021843`（≤3.0）；errors=0；全部位一致 | 小样本长尾有界 |
| 双 Engine 并发 | 2 engines × 1 detection | engine2 单独 baseline `760.0477 ms` 与 engine1 位一致；参考串行和 `1450.1794 ms`；wall `1366.6355 ms`；wall ratio `0.9423906449091748`（≤4.0）；errors=0；2 输出位一致 | 两 Engine 可并发 |
| GPU 内存（100 ms 采样） | 7 个阶段点 | before `931` → after engine1 `5216` → single peak `5654` → after engine2 `9684` → multi peak `10122` → after engine2 destroy `5592` → after engine1 destroy `1128` MiB（总 `12282`） | 增长/峰值/销毁结构成立 |
| 逆序 Destroy | engine2 → engine1 | 均成功、errors=0、无错误信息 | 生命周期干净 |

### 1.2 逐组实测

- **Baseline exact 校验**：detection 三次的 token IDs、token hash、text hash、item count 完全相同；OCR 两次同样完全相同；baseline 记录与首轮 run 的 token/text hash 一致。
- **Token budget**：1 和 8 精确生成预算上限并因 `max_new_tokens` 停止（尚无完整对象输出，item_count=0）；32 和 64 在 31 token 处 EOS stop，与 detect baseline 的 token IDs 逐位一致；相邻 budget 的输出满足前缀关系。
- **同 Engine 并发**：4 个 goroutine 同时进入 engine1；每个结果均与 detect baseline 的 token IDs/text hash/item_count 一致；实际 wall 与 4×单次 baseline 的差约 +7.15%（包含排队与调度），落在显式串行诊断带内，不声称并行加速。
- **混合任务**：结果 ID/顺序为 `mixed_detect_0/1`、`mixed_ocr_2/3`；detection 结果匹配 detect baseline，OCR 结果匹配 OCR baseline；参考串行和由 2×detect + 2×OCR baseline 计算。
- **长尾**：10 个 latency 样本及 summary 的 count/min/p50/p95/max/mean 与排序最小秩重算一致；所有 run 匹配 detect baseline。
- **双 Engine**：engine2 的独立 baseline 匹配 engine1 位模式；并发两个请求分别匹配 detect baseline；wall 与 2×baseline 的比值 `0.9424` 远低于 4.0 的宽松上界，但因仅双 engine 且显存接近上限，不宣称吞吐上限或 3+ engine 可扩展性。
- **GPU 内存与销毁**：100 ms 轮询包含桌面其他显存占用，值随环境变化；结构检查全部通过（加载增长、并发峰值不低于加载后、峰值 ≤ 总显存、销毁后双 engine 均下降且最终低于 engine2 销毁后、仍 >0）；逆序 Destroy 均无错误。

## 2. 实现与门禁

- runner：`tools/vlm_m56/concurrency/main.go`（单文件，无生产代码调用之外的改动；仅从 `vision/vlm`、`vision/wevisone`、`vision/vlm/imageproc` 等既有公开 API 调用；ort provider 配置与已有诊断一致）；`tools/vlm_m56/02_hash_sources.py` 生成 source manifest（roots `vision/vlm,tools/vlm_m56`、suffixes `.go,.py`、排除自引用 `concurrencycheck`）。
- 18 门禁（全部通过）：`host_and_gpu_probe`、`model_manifest_fixture_binding`、`engine1_strict_gpu_fp16_v3`、`engine2_strict_gpu_fp16_v3`、`detect_baseline_reproducible`、`ocr_baseline_reproducible`、`token_budget_prefix_consistent`、`same_engine_concurrency_outputs_exact`、`same_engine_serialization_observed`、`mixed_task_concurrency_outputs_exact`、`long_tail_outputs_exact`、`long_tail_p95_over_p50_bounded`、`multi_engine_baseline_matches_engine1`、`multi_engine_concurrency_outputs_exact`、`multi_engine_wall_ratio_bounded`、`gpu_memory_growth_structured`、`engine_destroy_clean`、`production_code_unchanged`；明细见冻结报告 `gate_checks` 与 ADR 0057。
- **显式口径声明**：同 Engine serialization ratio 诊断带 `0.5..3.0`；长尾 `p95/p50 ≤ 3.0`（10 样本）；双 Engine wall ratio `≤ 4.0`；GPU 结构门禁要求加载增长、单/多并发放宽、峰值 ≤ total、销毁后下降且双引擎最终低于仅销毁 engine2 后。上述阈值均为诊断性包络，不是生产 SLA。`gpu_memory_growth_structured` 的 detail 明确记录 `observed=true load_growth=true multi_ge_single=true destroy_drop=true within_total=true`。
- **诚实记录（门禁加强 + 整轮重跑）**：初版 runner 的 GPU 内存门禁未强制 Destroy 后显存下降；自查发现语义不足后，加强 `gpuGrowthOK` 并要求 `usedAfterEngine2Destroy < usedAfterEngine2`、`usedAfterEngine1Destroy < usedAfterEngine1`、`usedAfterEngine1Destroy < usedAfterEngine2Destroy`，同步 detail；重跑 runner 整轮并由 runner 直接写出冻结报告（未手改 JSON），早先 draft 58,585 B 作废。checker 亦独立按更严格结构重算。
- 纯 Go checker `tools/vlm_m56/concurrencycheck`（无 CGO、无 Python/onnxruntime/ORT DLL/GPU 依赖；fatal prefix `vlmconcurrencycheck:`）：严格 `DisallowUnknownFields` + 拒绝尾随 JSON + CR/字节数/结尾 LF/SHA 与 `-expected-sha256` 校验；校验 schema/report_type/runner_prefix/time/host/GPU/model/execution/fixtures/workload；校验 detect/OCR baseline 次数、prompt/image/generated/item token 数、token/text SHA 重算与 repeat 位一致；校验 budget 值/前缀/item/finish/32/64 对齐；校验同 Engine、混合、长尾、双 Engine 的 reference sum、wall、ratio 一致性、结果 token/text/item/finish/error、长尾 summary 重算与边界；校验 GPU 内存七阶段结构与 Destroy；校验 analysis 标志/数值/结论关键词/12 条 limitations 与 decision；校验 18 门禁精确 ID/顺序/detail/counts 与 `gate_all_passed`；校验 source manifest 头部/条目/排序/POSIX/roots/suffix/自引用/aggregate/逐文件哈希/行数；支持 `-report/-expected-sha256/-source-manifest/-repo-root/-manifest`（published 2B manifest 19,618 B / `671924b9…75188` 绑定）。
- `main_test.go`：有效报告与冻结字节通过；约 200 项报告语义 mutation（覆盖所有关键分支、12 条 limitations 与 18 个 gate detail）；20 项 source manifest 篡改（CRLF/缺 LF/头/条目数/格式/排序/路径/root/suffix/自引用/文件哈希/repo-root）；冻结字节篡改与严格解码（未知字段/尾随 JSON/坏 JSON）；published manifest 篡改；端到端 `run()` 正常与失败路径。测试通过，`golangci-lint run ./tools/vlm_m56/...` 0 issues。
- CI 在 Phase 55 段后、ORT multi-DLL matrix 段前新增 Phase 56 条件校验步骤：报告缺失 skip；存在时绑定冻结 SHA、source manifest、`-repo-root .`，本地 2B manifest 存在时条件追加 `-manifest`。
- **未改变**：`vision/vlm/**` 生产代码零改动；历史 `tools/vlm_m5/out/m5_source_manifest.txt`、`m6_source_manifest.txt` 保持冻结未重算；`vision/wevisone`、`vision/qwen3vl`、`vision/vlm/eval`、`ort`、`vendor/`、`models/`、tokenizer、M6 golden、阈值、Phase 1–55 冻结报告均未改；published 2B/4B manifest 仍 contract v3，候选 v4 仍在仓库外未发布。

## 3. 限制与复现

- **限制（报告 `limitations` 全文 12 条）**：
  1. 单主机/单 GPU/单制品范围：Windows x64、RTX 4070 Ti 12 GiB、ORT 1.32.0、driver 621.47、已发布 WeVisOne-VL-2B fp16 contract v3 manifest。
  2. 计时是单轮诊断样本，不是统计 SLA 或生产基准；主机负载、GPU 时钟、桌面显存占用和调度均会影响。
  3. 同 Engine 并发按设计 §3.4 由 `Engine.opMu` 串行；不声称同 Engine 并行加速，wall ratio 仅验证落在冻结的 `0.5..3.0` 诊断带内。
  4. 多 Engine 只覆盖 2 个实例；每个 engine 加载完整 fp16 运行时（约 3.3 GiB 权重）且双 engine 峰值接近 12 GiB 上限，3+ engine、batching、CUDA Graph 未验证。
  5. 未实现或验证视频、多图、多轮或动态 batching；manifest capabilities 仍 `single_image_only=true`、`multi_turn=false`。
  6. 未改生产代码、manifest、ONNX 图、权重、阈值、tokenizer 资产、M6 golden 或历史冻结报告；graph-contract v4 仍是仓库外未采纳候选。
  7. 任务输出仅覆盖两个仓库 fixture（`multi_5obj_480x480.png`、`ocr_chinese_512x256.png`）上的确定性 `temperature=0` detection 与 OCR；不是任务质量或正式能力签署评估。
  8. 不含跨平台、多 GPU、不同 ORT/CUDA/driver 版本或 4B 复现。
  9. 长尾延迟是单 prompt 10 次顺序请求；p95/p50 是小样本诊断估计，不是生产流量百分位保证。
  10. 未包含 race detector 或原生 leak/valgrind（Windows CGO 约束）；生命周期安全仅由成功 Destroy 与 nvidia-smi 内存快照佐证。
  11. nvidia-smi 每 100 ms 轮询并包含其他桌面 GPU 消费者；短时分配尖峰可能漏采，内存值依赖进程环境。
  12. 开放决策不在范围：`MaskThreshold` ModelConfig 迁移、`min_pixels` manifest/golden 统一、published manifest safety/count_box 能力签署、4B 量化签署、源权重复评与完整人工标注数据集评测。
- **本地复现命令**（需 ORT 1.32.0 CUDA DLL 与 CUDA 12.9 bin；输出写到仓库外/指定冻结路径）：
  - source manifest：`python tools/vlm_m56/02_hash_sources.py`
  - runner：`GOCACHE=E:/tmp-gocache go build -o C:/tmp/p56_concurrency.exe ./tools/vlm_m56/concurrency`；`export PATH="/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.9/bin:$PATH"`；`C:/tmp/p56_concurrency.exe -ort-lib "E:/study-place/Davidche/2026/raven/lib/onnxruntime-win-x64-gpu_cuda12-1.32.0/lib/onnxruntime.dll" -out tools/vlm_m56/out/phase56_vlm_concurrency_throughput_resource.json`
  - checker：`go run ./tools/vlm_m56/concurrencycheck -report tools/vlm_m56/out/phase56_vlm_concurrency_throughput_resource.json -expected-sha256 36b2d64bd528adfd7dc60b773aaea667898f8fee9f77c32a0325935ad4581b96 -source-manifest tools/vlm_m56/out/phase56_source_manifest.txt -repo-root .`，本地存在 2B manifest 时追加 `-manifest models/vlm/wevisone-vl-2b-onnx/manifest.json`。
- **后续**：并发/多 engine 吞吐正式化、batching、CUDA Graph、长尾 SLA、严格 CUDA-only mask decoder；4B v4 显存/图优化、contract v4 采纳、量化精度、源权重复评、任务质量与正式 API 等见 `doc/todo.md` 与 ADR 0057。
