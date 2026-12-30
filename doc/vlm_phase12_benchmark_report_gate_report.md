# Phase 12：VLM 性能/稳定性基准报告 schema 与纯 Go 门禁报告

- 日期：2026-12-29
- 范围：`vision/vlm/performance_real_test.go`、新增 `tools/vlm_m5/benchcheck`、`tools/vlm_m5/out/phase12_performance_fp16.json`、`tools/vlm_m5/out/phase12_benchmark.log`、CI 门禁
- 对应任务：`doc/vlm_inference_design.md` §6.3 性能指标与稳定性记录工程化；`doc/vlm_phase11_ort_dll_compatibility_matrix_report.md` §5 第 6 项中“评测工程化剩余项”的性能/稳定性报告门禁部分
- 结论：性能/稳定性 JSON 报告现在自描述（`schema=tools/vlm-bench-v1` 字段见下），由纯 Go `benchcheck` 从原始样本重算全部汇总指标并校验完整分节与 manifest 绑定；已用真实 RTX 4070 Ti + ORT 1.32.0 CUDA13 + fp16 重跑基准（180.83s）生成与当前 manifest（SHA-256 `671924b9…`、graph contract 3）绑定的规范报告，门禁通过。

## 1. 背景与问题确认

`vision/vlm/performance_real_test.go` 的 `TestRealModelPerformanceBaseline` 已输出设计 §6.3 所需分节（`model_load`、`ttft`、`decode`、`kv_scaling`、`stability_100_cycle`、`inference_peak`、`profiling`、`limits`），但存在两个工程化缺口：

1. 报告没有 `schema` / `tool` 自描述字段，无法像预处理 parity（`m5-preprocess-parity-v1`）或 ORT DLL 矩阵（`m5-ort-dll-matrix-v1`）那样被独立门禁识别；
2. 报告中的中位数、decode 分位数和稳定性回归斜率等汇总量没有被独立复算，字段缺失或汇总被篡改时 CI 无法发现；此外历史报告（`m5_performance_fp16*.json`、`m6_iobinding_stability.json`、`_vlm_m0/_vlm_m1` 下 `m4_*`）生成于旧 manifest（graph contract 1/2、旧 manifest SHA），不能作为当前 manifest 的门禁证据。

历史文件保持原样，不作为本轮门禁输入；本轮重新运行真实基准生成新报告，不修改历史数值。

## 2. 实施内容

### 2.1 报告自描述字段

- `vision/vlm/performance_real_test.go` 新增常量 `m3BenchSchema = "m5-vlm-bench-v1"`、`m3BenchTool = "vision/vlm/performance_real_test.go"`；
- `m3BenchReport` 顶层新增必填字段 `schema`、`tool`，并由报告字面量写入。本次仅改测试报告元数据，未改推理路径、预处理、tokenizer、模型或 manifest。

### 2.2 纯 Go 门禁 `tools/vlm_m5/benchcheck`

- 入口 `run(args, stdout, stderr) int` + 薄 `main`；退出码 0 通过 / 1 报告校验失败 / 2 用法或 manifest 读取错误，支持多报告混合统计；
- 纯 Go 实现（无 CGO/ORT/Python/OpenCV 依赖），校验：
  - 顶层 12 个字段及 `environment` 21 个字段存在且非 null；`schema`/`tool`/RFC3339 `timestamp` 正确；
  - 环境约束：`cgo_enabled=0`、`policy=require_gpu`、`variant=fp16`、`allow_unverified=false`、`embed_on_gpu=false`、`disable_mem_pattern=true`、`record_ep_graph=true`、7 个 `sections` 均为 true；
  - `execution_info` 与 `execution_info_cold` 必须完全一致且合法：CUDA strict EP、vision/decoder=cuda、embed=cpu、ORT 版本合法、`GraphContractVersion=3`、`Variant=fp16`、`ActivationDType=float16`、artifact ID 以 `#manifest-sha256:<64 位小写 hex>` 结尾；
  - 从原始样本重算而非信任汇总：TTFT 各字段 5 次 warm run 的中位数与首条样本的整数/字符串字段、decode 步骤延迟 min/p50/p90/p95/max、稳定性 4 个指标的全体/前半段（cycle ≤ cycles/2）/后半段（cycle ≥ cycles/2）最小二乘回归斜率；
  - 设计 §6.3 全部分节：cold/hot 加载阶段（负值拒绝、分项不得超过 total）；5 个固定 TTFT 图像用例（必含 `square_1to1_1obj` 等 5 个、warm_runs ≥5、首用例必须有 cold_first）；decode（`max_new_tokens ≥2`、生成数=步数+1、history_len=prompt+step、prompt=text+image、速率与 prefill/decode 时长一致、分位数单调）；稳定性（cycles ≥100、环境 cycles 一致、采样序列 0+每10+终点、start/end 与样本一致、tokens_consistent=true、耗时/句柄/GPU 为正）；KV（环境目标必含 512/1024/2048/4096、每档 success、prompt_tokens=target、预填充/单步/步数/内存/GPU 计数为正、前后快照合法）；profiling（vision/embed/decoder 会话文件/事件/节点时长/算子计数非空，EP 分配 provider_mode 与 provider 名称匹配、节点数等于 providers 求和）；limits（`model_max_pixels>0`、成功与失败用例字段合法、1216×1216 必须成功、1280×1280 必须 fail-closed、超过 1216 边界的成功用例拒绝）；`inference_peak`（峰值不低于起始、线程数等于环境配置、CPU/GPU 利用率 avg ≤ peak 且在物理上限内、GPU 采样 >0）；
  - 可选 `-manifest PATH` 绑定：读取并校验 manifest `format_version=1.0`、graph contract、`params.max_pixels`、`runtime_compat` 与已验证 fp16 变体，要求报告 artifact SHA 等于 manifest SHA、graph contract 与 max_pixels 一致、`ORTReportedVersion >= min_ort_version`。
- 单测 `tools/vlm_m5/benchcheck/main_test.go`：7 个顶层测试、179 个 RUN（含 123 个 report mutation、34 个 missing-field、12 个 manifest binding 子测试，其余为顶层与用法/多报告测试），覆盖合法报告、字段缺失/null/非法值、汇总篡改、manifest 绑定与用法/IO/多报告退出码。

### 2.3 真实基准重跑与 CI

- 使用当前环境重新运行 `TestRealModelPerformanceBaseline`（`RAVEN_VLM_VARIANT=fp16`、`RAVEN_VLM_POLICY=require_gpu`、`RAVEN_VLM_BENCH_STABILITY_CYCLES=500`、`RAVEN_VLM_BENCH_SECTIONS=load,ttft,decode,stability,kv,profiling,limits`），生成 `tools/vlm_m5/out/phase12_performance_fp16.json`（63,748 字节，timestamp `2026-12-29T17:08:29+08:00`，`PASS` 180.83s）；精简后的跑测输出（过滤 ORT DEBUG/INFO 行）保存于 `tools/vlm_m5/out/phase12_benchmark.log`；
- `.github/workflows/ci.yml` 在“Validate ORT DLL compatibility matrix”之后新增“Validate VLM benchmark report”：规范报告不存在时打印跳过说明并退出 0；本地存在 manifest 时执行 `benchcheck -manifest ...`，否则仅做报告自洽校验；YAML 已通过 `yaml.safe_load` 验证；
- 旧报告不纳入 CI 门禁，不回写；在 `doc/vlm_m5_report.md` 追加 Phase 12 状态注记说明历史数值与当前规范报告的关系。

## 3. 新报告结果（2026-12-29，RTX 4070 Ti 12 GiB + ORT 1.32.0 CUDA13 + fp16）

报告：`tools/vlm_m5/out/phase12_performance_fp16.json`；manifest SHA-256 `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`，graph contract 3，artifact ID `wevisone-vl@tencent/WeVisOne-VL-2B@fcf8c8ca…#manifest-sha256:671924b9…`；`go1.26.2 windows/amd64`，`CGO_ENABLED=0`，24 CPU，configured_threads=1，strict EP（vision=cuda、embed=cpu、decoder=cuda），7 个 sections 全开。

- **模型加载**：cold total 4175.26ms（manifest 0.70 / ort borrow 106.40 / compat 0 / sessions 3764.17 / tokenizer 303.99）；hot total 3184.57ms（manifest 0.50 / sessions 2944.83 / tokenizer 238.60）。
- **TTFT（warm median）**：`square_1to1_1obj` 70.84ms（prep 28.51 / prefill 41.91 / sample 0.50，image 3436.1 tok/s，total 4271.3 tok/s）；`wide_2obj_640x320` 94.98ms（image 4016.1 / total 4719.0）；`tall_1obj_320x640` 96.29ms（image 3795.5 / total 4459.7）；`extreme_wide_1024x96` 55.80ms（image 2672.5 / total 3646.9）；`multi_5obj_480x480` 109.11ms（image 3882.7 / total 4486.7）。
- **Decode**：`square_1to1_1obj` 63 步 / 64 tokens，1372.87ms，45.889 tokens/s；步延迟 p50/p90/p95/max = 21.48 / 23.97 / 24.31 / 28.09 ms。
- **KV 扩展（fresh engine per target）**：512 → prefill 81.9ms / step 21.5ms / peak WS 1102MB / private 6474MB / GPU 6427MiB；1024 → 417.5 / 22.5 / 1202MB / 7077MB / 7187MiB；2048 → 544.1 / 22.5 / 1287MB / 7450MB / 7473MiB；4096 → 1243.0 / 24.1 / 1402MB / 9048MB / 8943MiB。四档全部成功，`tokens_consistent=true`（稳定性分节）。
- **稳定性（500 cycles，强于设计要求的 100）**：起始 ws 1094.7MB / private 6056.1MB / handles 603 / GPU 6149MiB；结束 ws 1096.5MB / private 6027.6MB / handles 615 / GPU 6249MiB；斜率（每 cycle）ws +0.0017MB、private -0.0110MB、handles +0.0133、GPU +0.1007MiB；前半段 GPU +0.5926、handles +0.0602，后半段 GPU -0.3377、handles -0.0060，句柄在 cycle 100–340 平台约 617 后回落至 615，未观察到单调泄漏。
- **推理峰值/利用率**：peak ws 1119.8MB（起始 1072.8）、peak private 6082.9MB（起始 5476.8）、peak handles 619、peak GPU 6319MiB（起始 5629，delta +690）；process CPU avg 114.0% / peak 1558.8%，system CPU avg 22.5% / peak 100.0%，GPU util avg 58.9% / peak 95.0%，GPU mem util avg 30.0% / peak 73.0%（753 GPU samples）。
- **分辨率边界（limits）**：384/768/1024/1088/1152/1216 全部成功（1216×1216：prompt 1479 / image 1444，prefill 355.4ms，decode 44.9ms，peak GPU 11645MiB，peak WS 2154MB，peak private 13130MB）；1280×1280、1440×1440、1920×1080、2048×1536、3840×2160 在 vision 编码前被 `vlm: image pixel limit exceeded: ... exceeds max_image_pixels=1478656` 拒绝（1280 峰值 GPU 仅 4907MiB）。历史 `m4` 报告中 1280+ 曾进入 vision 编码并 OOM；当前运行时预检按 manifest `max_pixels=2073600` 与安全边界 1216×1216（1,478,656 像素）提前 fail-closed，因此本轮不再触发显存 OOM；底层高分辨率 OOM 路径未在本轮单独复现。
- **Profiling / EP 分配**：`square_1to1_1obj` profile run 421.7ms；vision 1512 events / 1696 nodes（全部 CUDA）；embed 28 events / 5 nodes（全部 CPU）；decoder 10836 events / 2846 nodes（CPU 344 + CUDA 2502）；节点数合计与 EP 分配一致。
- **门禁输出**：`OK   tools/vlm_m5/out/phase12_performance_fp16.json schema=m5-vlm-bench-v1 cycles=500 manifest_sha256=671924b9…`，`benchcheck: validated 1 report(s): passed=1 failed=0 min_cycles=100`。历史无 schema 的 `m5_performance_fp16.json` 被明确拒绝（exit 1）。

## 4. 验证

完整命令与输出见 `tools/vlm_m5/out/phase12_validation.log`（14 个步骤：13 个 `exit_code=0` + 1 个预期的旧报告拒绝断言 `exit_code=1 (expected non-zero; assertion ok)`，LF 行尾）：

- `gofmt -l` 对 `ort vision/vlm vision/wevisone vision/qwen3vl vision/tokenizer tools/vlm_m5 tools/vlm_m6/eval_masks` 无输出；
- 纯 Go 测试：`go test -count=1 ./vision/vlm/... ./vision/wevisone ./vision/qwen3vl ./vision/tokenizer ./tools/vlm_m5/... ./tools/vlm_m6/eval_masks/... ./ort` 全部 `ok`；`benchcheck` 7 个顶层测试 / 179 个 RUN 全 PASS；
- 规范报告在 `-manifest` 绑定与无 manifest 自洽两种模式下均通过；历史 schema-less 报告被拒绝；
- 真实 ORT DLL：`RAVEN_ORT_LIB_PATH=E:/study-place/Davidche/2026/raven/lib/onnxruntime-win-x64-gpu_cuda13-1.32.0/lib/onnxruntime.dll go test -count=1 ./ort` 通过；
- `CGO_ENABLED=0 go test -run '^$' ./...` 全量编译通过；`go vet ./...`、`go build ./...` 通过；`golangci-lint` 输出 `0 issues.`；`ci.yml` YAML 解析通过；
- manifest 哈希保持不变：`671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`，`graph_contract_version = 3`；
- 真实基准命令（180.83s，`PASS`）输出记录于 `tools/vlm_m5/out/phase12_benchmark.log`（仅过滤 ORT DEBUG/INFO 行）。

验证范围说明：本轮只修改基准测试报告 schema 元数据，未修改模型/ONNX/权重/manifest/tokenizer JSON/推理路径；真实基准重跑仅用于性能/稳定性/边界测量，不构成对真实标注数据集的 OCR/Referring/Counting/VQA/分割能力验收，也不替代 CUDA strict-EP 数值 golden（后者由既有 Phase 7 证据承担）。历史报告文件未被改写。

## 5. 下一阶段与未实施任务

1. **真实标注数据集与能力签署（最高优先级，环境受限）**：中文 OCR、Referring、Counting、VQA/caption、mask/alpha 分割与抠图；依据真实计数/空目标数据重评 `RejectWholeImageBoxes`；计数拒识/重试策略；分割/抠图正式签署。当前 manifest `vlm.capabilities.tasks` 仍为 `detection/segmentation/ocr`。
2. **Qwen3-VL-4B 全链路（阻塞：本环境无 4B ONNX 导出）**：ONNX/manifest 导出、L1–L5 校验、Go CUDA strict-EP golden、VQA/caption 验收。
3. **高分辨率与多模态边界**：当前 1280×1280+ 被安全边界 1216×1216（`max_image_pixels=1478656`）在 vision 编码前拒绝；若需支持更高分辨率或稳定越过显存 OOM，需要 vision encoder 峰值优化（当前 1216×1216 peak GPU 11645MiB）或新的显式 safety envelope + manifest 声明，并同步更新能力签署、运行时预检与基准报告；多图/视频同样依赖此优化与 manifest 声明。
4. **CUDA 量化复评**：QDQ/静态 INT8 或 CUDA MatMulNBits，在 2B/4B 上做任务指标对比与 manifest 变体签署（FP16 为 GPU 主线，INT8/INT4 为候选且保留回退路径）。
5. **正式任务 API 与 manifest 签署**：`TaskCount→count_box` 入口别名已有且 `BuildPrompt` 保持官方白名单；point/referring/counting 正式方法、结果 schema、`count_box` 签署需数据集/能力证据后再开放。
6. **评测工程化剩余项**：
   - llama.cpp 同配置参考基线（当前仓库无 `llama-cli`/`*.gguf`，阻塞）；
   - 预处理字节级严格一致（可选；Phase 9 已复跑审计并建立容差门禁，不阻塞）；
   - R12 profiling/EP 分配统计：M4 证据与 Phase 12 新 profiling 证据均已记录（`doc/vlm_m4_report.md`、`m4_profiling_fp16.*`、Phase 12 报告 §3），剩余仅为文档汇总/链接整理；
   - 磁盘清理：`../_vlm_m1/contract_v1_backup/`、`../_vlm_m1/kv_scatter_backup/`、`../_vlm_m0/wheels`、`../_vlm_m1/debug_graphs` / `debug_graphs_fp16` 等历史临时目录未删除。
7. **可选健壮性/平台扩展**：跨平台运行时兼容（manifest `runtime_compat.platforms` 仅 `windows-x64`）；`SessionOptions.ANEConversionHint` 非 Apple 平台覆盖/验证；跨 ORT DLL 构建（cuda12/cuda13）的 CUDA strict-EP golden 扩展（Phase 11 矩阵只覆盖 CPU-only fp16 正向与旧版本拒绝）；`doc/todo.md` 提到的各模型预处理重复清理（`edgecrafter/utils.go` 旧 `imagenetMeans/Stds` 死代码、`ltdetr` 归一化多路径统一等）；`vision/preprocess.go` 公共预处理文件已存在并有测试，无需重复立项抽取。
8. **仓库遗留 TODO 项**：`doc/todo.md` 第 2 项 `MaskThreshold` 迁入 `ModelConfig`（8 个层级 / 9 个文件：`internal/config/config.go`、`internal/inference/models/yolo26.go`、`internal/api/handler_types.go`、`internal/api/model_handler.go`、`internal/store/model/model.go`、`internal/store/common/repository.go`、`internal/store/sqlite/migrate.go`、`internal/store/postgres/migrate.go`、`internal/inference/scanner.go`）仍未实施。
9. **代码评审遗留项（`doc/code_review_report.md`）**：`edgecrafter/utils.go`、`rfdetr/utils.go` 重复预处理；早退路径 output value 泄漏（如 `yolo26/engine_pose.go:107-109`）；`vision/wevisone/engine.go` 缺少 `Destroy()`；GroundingDINO placeholder token IDs `int64(ch)+1000` 限制需在 README 说明。

## 6. 约束遵守与产物

- 未修改 `vendor/`、第三方 `include/` C 头文件、内置字体、模型、ONNX、权重、manifest、tokenizer JSON 或历史报告正文；新增文档 UTF-8，历史文档按原 CRLF/LF 风格追加。
- `ort` 保持零 CGO；`vision/vlm/eval` 纯 Go 未被破坏；未修改 `vision/wevisone`、`vision/qwen3vl` 导入边界。
- 仓库内未硬编码机器路径（验证日志按既有惯例记录本机路径）；测试使用 `t.TempDir()`，工作区未残留临时报告、benchmark 输出目录或 `.token_cache/`；旧 benchmark 临时目录已由测试自身清理。
- 未创建 git commit；工作区改动保持未提交状态。

## 7. Phase 13 状态注记：跨模型分割对照

> §1–§6 为 Phase 12 时点记录，保持原文。

- Phase 13 按新需求新增跨模型分割对照工具链（`tools/vlm_m13/internal/crossval` + `crossval` runner + `crossvalcheck` 纯 Go 门禁），复用 `vision/vlm/eval` 的框/掩码指标，真实运行 `examples` 3 图与 `bench200` 确定性 8/200 子集，并只读摄取 `wevis_cap`/`wevis_llama`/review 兄弟基线；规范报告为 `tools/vlm_m5/out/phase13_crossval.json`，详情见 `doc/vlm_phase13_cross_model_comparison_report.md` 与 ADR 0014。
- Phase 12 §5 清单仍有效；其中“评测工程化剩余项”新增跨模型对照后续项：mask decoder 内存/性能根因修复、全量 bench200/extra402/val602 对照（当前仅 8 图子集）、以及可选更多 YOLO/分割模型扩展。最新完整清单见 Phase 13 报告 §5。
