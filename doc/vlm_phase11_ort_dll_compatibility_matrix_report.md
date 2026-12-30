# Phase 11：ONNX Runtime 多版本 DLL 兼容矩阵与 VLM 运行时门禁报告

- 日期：2026-12-29
- 范围：`ort/ort_api_test.go`、`vision/vlm/runtime_compat_real_test.go`、新增 `tools/vlm_m5/ortprobe`、`tools/vlm_m5/ortmatrixcheck`、`tools/vlm_m5/11_ort_dll_matrix.py`、`tools/vlm_m5/out/m5_ort_dll_matrix.json`、CI 门禁
- 对应任务：`doc/vlm_phase10_tokenizer_explicit_api_report.md` §5 第 6 项“ORT 多版本 DLL 矩阵正式化 + VLM 级真实模型回归”
- 结论：5 个仓库同级 DLL（1.28.0 / 1.30.0 / 1.31.1 / 1.32.0-cuda12 / 1.32.0-cuda13）全部通过 `./ort` 绑定测试；低于 `min_ort_version=1.32.0` 的 3 个旧 DLL 被真实 manifest 的 VLM 运行时门禁以 typed error 拒绝；2 个 1.32.0 构建均通过真实 fp16 CPU-only golden 生成用例。矩阵报告由纯 Go `ortmatrixcheck` 校验，并已接入 CI。

## 1. 背景与问题确认

此前只记录过“`./ort` 在 5 个 DLL 上通过侦察”，但没有正式脚本、报告和门禁。Phase 11 复跑发现该侦察结论并不完整：`ort/ort_api_test.go` 中存在 4 处固定按 1.32 API 断言/调用，导致完整 `./ort` 套件在旧 DLL 上失败：

- `TestEngineVersion` 原先硬编码断言 `apiV == ApiVersion31`，既不能覆盖 1.32，也无法适配旧 DLL；
- `TestNewApis_Ort131Bindings` / `TestNewApis_Ort132Bindings` 在 API < 31 / < 32 的 DLL 上直接执行新符号断言；
- `TestNewApis_SetWeightlessSourceModelBuffer` 的非空 buffer 路径需要 ORT 1.29+ API，旧 DLL 上会失败（空 buffer 参数校验是版本无关的，应继续执行）。

同时，manifest `vlm.runtime_compat` 已声明 `min_ort_version=1.32.0`、`ort_api_version=32`、`strict_ep_fallback_disabled=true`，但此前没有真实 manifest 的跨 DLL 负向回归，也没有证明两个 1.32.0 DLL 构建（CUDA12 / CUDA13）都能实际跑通 VLM fp16 路径。历史 Phase 10 报告 §5 第 6 项的旧侦察结论保留原文，以本报告与 Phase 10 §7 注记为准。

## 2. 实施内容

### 2.1 绑定层测试版本感知化

- `ort/ort_api_test.go`：
  - 测试库路径继续只从 `RAVEN_ORT_LIB_PATH` 读取，未设置时 `t.Skip`，仓库内不硬编码机器路径；
  - 新增 `expectedNegotiatedAPIVersion`：对 `1.<minor>.<patch>` 运行库计算 `min(minor, DefaultApiVersion)`，`TestEngineVersion` 断言实际协商 API 等于该值（未知版本仅要求 1..`DefaultApiVersion`）；
  - 新增 `skipIfAPIBelow(t, eng, required)`：`TestNewApis_Ort131Bindings` 要求 API >= 31，`TestNewApis_Ort132Bindings` 要求 >= 32，`TestNewApis_SetWeightlessSourceModelBuffer` 仅非空路径要求 >= 29；
  - `SetWeightlessSourceModelBuffer(empty)` 的参数校验不跳过，旧 DLL 上仍断言 fail-closed；新 DLL 上原有断言强度未降低；
  - `TestEngineDestroyIdempotent` / `TestEngineIsAlive` 改为复用 `newTestEngine`，保持跳过语义一致。

### 2.2 真实 manifest VLM 运行时兼容负向测试

- 新增 `vision/vlm/runtime_compat_real_test.go`：
  - `TestRealModelRuntimeCompatRejectBelowMinORT` 仅在 `RAVEN_VLM_EXPECT_RUNTIME_REJECT=1` 时运行，常规测试默认干净跳过；
  - 使用 `realModelConfig(t)` 读取真实 manifest，将 `Policy` 设为 `require_gpu` 并把 CUDA provider 路径置为不存在的临时 DLL，确保版本门禁若回归会以“CUDA provider 缺失”等不同错误快速失败，而不是加载 session；
  - 断言 `vlm.New` 返回包含 `vlm: ONNX Runtime ` 与 ` is older than manifest min_ort_version ` 的 typed 错误（实际证据：`vlm: ONNX Runtime 1.28.0 is older than manifest min_ort_version 1.32.0`）。

### 2.3 DLL 探针与矩阵脚本

- 新增 `tools/vlm_m5/ortprobe`：
  - `ortprobe -lib PATH` 加载单个 DLL，通过 `ortlog.SetLogger` 丢弃绑定日志，stdout 仅输出一行 JSON：`{"library","version","api_version","alive"}`；
  - 退出码：0 成功 / 1 加载或状态错误 / 2 用法错误；不加载模型，不凭目录名猜测版本。
  - 纯 Go 单测 `main_test.go` 覆盖用法错误与缺库错误；真实版本探测证据见矩阵报告各条目（例如 1.28.0 报告 `reported_api_version=28`，不依赖目录名推断）。
- 新增 `tools/vlm_m5/11_ort_dll_matrix.py`：
  - 遍历 `--lib-root` 下 `onnxruntime-*/lib/onnxruntime.dll`，计算 SHA-256，调用 `ortprobe` 获取真实版本/API；
  - 每个 DLL 执行 `go test -count=1 ./ort`；
  - 按 manifest `min_ort_version` 判定预期并执行 VLM 真实模型回归：
    - `reported_version < min_ort_version`：`expected="reject_below_min"`，运行 `TestRealModelRuntimeCompatRejectBelowMinORT`；
    - `reported_version >= min_ort_version`：`expected="allow"`，运行 `TestRealModelExecutionPolicies/cpu_only_never_loads_cuda_provider` 真实 fp16 CPU-only golden；
  - 脚本清除宿主机 `RAVEN_*` 变量并设置 `CGO_ENABLED=0`，VLM 测试使用 `RAVEN_VLM_VARIANT=fp16`、`RAVEN_VLM_SKIP_HASH=1`；矩阵报告绑定 manifest SHA/契约版本/min/API；
  - `models/` 可能是仓库指向同级 artifact 树的符号链接：脚本用 `logical_path` 保留仓库逻辑路径用于报告（`models/vlm/wevisone-vl-2b-onnx/manifest.json`），避免把外部真实路径写进报告；
  - 报告 schema `m5-ort-dll-matrix-v1`，按 `(reported_version, dll)` 排序，包含 summary 计数；任一测试失败时报告仍落盘但脚本返回 1，便于门禁定位。

### 2.4 纯 Go 报告门禁

- 新增 `tools/vlm_m5/ortmatrixcheck`：
  - `run(args, stdout, stderr) int` + 薄 `main`；退出码 0 通过 / 1 报告校验失败 / 2 用法或 manifest 读取错误；
  - 校验 schema/tool/probe/generated_at(RFC3339)/go_version/goos/goarch/vlm_variant；
  - 校验 manifest：相对 POSIX 路径且以 `/manifest.json` 结尾、SHA-256 小写 64 位、semver 合法、API 1..32、graph contract > 0；
  - 校验 entries：非空、dll 相对 POSIX 路径以 `/lib/onnxruntime.dll` 结尾、去重、按 `(semver, dll)` 严格排序、SHA-256 合法、reported API 1..32，且 `reported_api_version` 与 `reported_version` 协商规则一致（1.x 取 `min(minor, 32)`）；
  - 由 manifest `min_ort_version` 推导每个条目的 `expected`（`allow` / `reject_below_min`）与必须测试名，拒绝错误归类；要求 `ort_tests.passed=true`、`failed_tests` 字段存在且为空、无 `error`，`vlm_compat.passed=true`、无 `error`；允许条目要求 `reported_api_version >= manifest.ort_api_version`；
  - 从 entries 重算 `summary.total/passed/allow/reject_below_min`，不信任报告 summary 字段；
  - `-manifest PATH` 绑定本地 manifest 文件（SHA、min_ort_version、ort_api_version、graph_contract_version），不匹配 fail-closed。
  - 单测 `main_test.go`：5 个顶层测试、70 个 RUN（含 4 个 manifest binding 子测试与 61 个 report mutation 子测试），覆盖合法报告、各字段非法值、排序/重复/路径/API 版本一致性/分类/测试名/summary 篡改、manifest 绑定不一致、用法与 IO 错误、多报告混合退出码。

### 2.5 CI 与文档

- `.github/workflows/ci.yml` 在“Validate preprocessing parity report”之后新增“Validate ORT DLL compatibility matrix”：有 `models/vlm/wevisone-vl-2b-onnx/manifest.json` 时执行 `ortmatrixcheck -manifest ...`，否则仅做报告自洽校验并打印跳过说明；YAML 已通过 `yaml.safe_load` 验证。
- 新增 ADR 0012 并登记到 `doc/adr/README.md`（保留 CRLF 风格）；`doc/vlm_phase10_tokenizer_explicit_api_report.md` 追加 Phase 11 状态注记并更正旧侦察结论。

## 3. 矩阵结果（2026-12-29）

报告：`tools/vlm_m5/out/m5_ort_dll_matrix.json`（`generated_at=2026-12-29T08:59:40Z`，`go_version=go version go1.26.2 windows/amd64`，`vlm_variant=fp16`，manifest SHA-256 `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`，`graph_contract_version=3`，`min_ort_version=1.32.0`，`ort_api_version=32`）。

| DLL（相对 `../lib/`） | SHA-256（前 16 位） | 报告版本 / API | `./ort` 全量 | VLM 兼容预期 | VLM 真实模型结果 |
| --- | --- | --- | --- | --- | --- |
| `onnxruntime-win-x64-gpu_cuda12-1.28.0/lib/onnxruntime.dll` | `26f031bfda1d4c5e` | 1.28.0 / 28 | PASS | `reject_below_min` | PASS（版本门禁拒绝） |
| `onnxruntime-win-x64-gpu_cuda12-1.30.0/lib/onnxruntime.dll` | `86d54e2175d2ec0e` | 1.30.0 / 30 | PASS | `reject_below_min` | PASS（版本门禁拒绝） |
| `onnxruntime-win-x64-gpu_cuda12-1.31.1/lib/onnxruntime.dll` | `51c002601f22ecb7` | 1.31.1 / 31 | PASS | `reject_below_min` | PASS（版本门禁拒绝） |
| `onnxruntime-win-x64-gpu_cuda12-1.32.0/lib/onnxruntime.dll` | `b46362ff74fba5e7` | 1.32.0 / 32 | PASS | `allow` | PASS（fp16 CPU-only golden） |
| `onnxruntime-win-x64-gpu_cuda13-1.32.0/lib/onnxruntime.dll` | `482ef0ced4d3dd03` | 1.32.0 / 32 | PASS | `allow` | PASS（fp16 CPU-only golden） |

Summary：`total=5 passed=5 allow=2 reject_below_min=3`。门禁输出：`OK ... entries=5 allow=2 reject_below_min=3 manifest_sha256=671924b9...`、`ortmatrixcheck: validated 1 report(s): passed=1 failed=0`。

## 4. 验证

完整命令与输出见 `tools/vlm_m5/out/phase11_validation.log`（13 个步骤全部 `exit_code=0`，LF 行尾）：

- `gofmt -l` 对 `ort vision/vlm vision/wevisone vision/tokenizer vision/groundingdino vision/groundedsam2 tools/vlm_m5 tools/vlm_m6/eval_masks` 无输出；
- 纯 Go 测试：`env CGO_ENABLED=0 go test -count=1 ./vision/vlm/... ./vision/wevisone ./vision/qwen3vl ./tools/vlm_m5/... ./tools/vlm_m6/eval_masks/... ./ort` 全部 `ok`（含 `ortmatrixcheck`、`ortprobe`）；
- 脚本语法检查与 `ci.yml` YAML 解析通过；
- 矩阵脚本重跑写出 5/5 PASS 报告，`ortmatrixcheck -manifest` 校验通过；
- 独立真实模型证据：1.28.0 上 `TestRealModelRuntimeCompatRejectBelowMinORT` 通过（0.7s 内 fail-closed）；1.32.0-cuda12 上 `TestRealModelExecutionPolicies/cpu_only_never_loads_cuda_provider` 通过（24.1s）；
- `CGO_ENABLED=0 go test -run '^$' ./...` 全量编译通过；`go vet ./...`、`go build ./...` 通过；`golangci-lint` 输出 `0 issues.`；
- manifest 哈希未变：`671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`，`graph_contract_version = 3`。

验证范围说明：本轮矩阵的 VLM 正向路径刻意使用 CPU-only fp16，以便在 CUDA12 与 CUDA13 两种 ORT 构建上不依赖匹配的 CUDA 运行库即可验证真实模型加载、tokenizer 与 golden；未重跑 Phase 7 的 CUDA strict-EP golden，也未修改模型/ONNX/权重/manifest/tokenizer JSON/推理路径，因此不宣称新的 CUDA EP 数值或显存结论。旧 DLL 仅通过绑定层测试，VLM 仍按 manifest 门禁失败关闭，不构成对旧 DLL 的 VLM 支持声明。

## 5. 下一阶段与未实施任务

1. **真实标注数据集与能力签署（最高优先级，环境受限）**：中文 OCR、Referring、Counting、VQA/caption、mask/alpha 分割与抠图；依据真实计数/空目标数据重评 `RejectWholeImageBoxes`；计数拒识/重试策略；分割/抠图正式签署。当前 manifest `vlm.capabilities.tasks` 仍为 `detection/segmentation/ocr`。
2. **Qwen3-VL-4B 全链路（阻塞：本环境无 4B ONNX 导出）**：ONNX/manifest 导出、L1–L5 校验、Go CUDA strict-EP golden、VQA/caption 验收。
3. **高分辨率与多模态边界**：1280×1280+ 仍因 12 GiB 显存 OOM（chunked prefill 不降低 vision encoder 峰值；1216×1216 峰值 11942 MiB）；多图/视频需 vision encoder 峰值优化或新的显式 safety envelope + manifest 声明，并在实现后更新能力签署与运行时预检。
4. **CUDA 量化复评**：QDQ/静态 INT8 或 CUDA MatMulNBits，在 2B/4B 上做任务指标对比与 manifest 变体签署（FP16 为 GPU 主线，INT8/INT4 为候选且保留回退路径）。
5. **正式任务 API 与 manifest 签署**：`TaskCount→count_box` 入口别名已有且 `BuildPrompt` 保持官方白名单；point/referring/counting 正式方法、结果 schema、`count_box` 签署需数据集/能力证据后再开放。
6. **评测工程化剩余项**：
   - llama.cpp 同配置参考基线（当前仓库无 `llama-cli`/`*.gguf`，阻塞）；
   - 预处理字节级严格一致（可选；Phase 9 已复跑审计并建立容差门禁，不阻塞）；
   - R12 profiling/EP 分配统计：M4 证据已存在（`doc/vlm_m4_report.md`、`m4_profiling_fp16.*`、`m4_profiling_limits_fp16.json`），剩余仅为文档汇总/链接整理；
   - 磁盘清理：`../_vlm_m1/contract_v1_backup/`、`../_vlm_m1/kv_scatter_backup/`、`../_vlm_m0/wheels`、`../_vlm_m1/debug_graphs` / `debug_graphs_fp16` 等历史临时目录未删除。
7. **可选健壮性/平台扩展**：跨平台运行时兼容（manifest `runtime_compat.platforms` 仅 `windows-x64`）；`SessionOptions.ANEConversionHint` 非 Apple 平台覆盖/验证；跨 ORT DLL 构建（cuda12/cuda13）的 CUDA strict-EP golden 扩展（当前矩阵只覆盖 CPU-only fp16 正向与旧版本拒绝）；`doc/todo.md` 提到的各模型预处理重复清理（`edgecrafter/utils.go` 旧 `imagenetMeans/Stds` 死代码、`ltdetr` 归一化多路径统一等）；`vision/preprocess.go` 公共预处理文件已存在并有测试，无需重复立项抽取。
8. **仓库遗留 TODO 项**：`doc/todo.md` 第 2 项 `MaskThreshold` 迁入 `ModelConfig`（8 个层级 / 9 个文件：`internal/config/config.go`、`internal/inference/models/yolo26.go`、`internal/api/handler_types.go`、`internal/api/model_handler.go`、`internal/store/model/model.go`、`internal/store/common/repository.go`、`internal/store/sqlite/migrate.go`、`internal/store/postgres/migrate.go`、`internal/inference/scanner.go`）仍未实施。

## 6. 约束遵守与产物

- 未修改 `vendor/`、第三方 `include/` C 头文件、内置字体、模型、ONNX、权重、manifest、tokenizer JSON 或历史 VLM 报告正文；新增文档 UTF-8，历史文档按原 CRLF/LF 风格追加。
- `ort` 保持零 CGO；`vision/vlm/eval` 纯 Go 未被破坏；未修改 `vision/wevisone`、`vision/qwen3vl` 导入边界。
- 仓库内未硬编码机器路径（仅验证日志按既有惯例记录本机 DLL 路径）；测试产物使用临时目录，工作区未残留临时报告、probe 二进制或 `.token_cache/`。
- 未创建 git commit；工作区改动保持未提交状态。

## 7. Phase 12 状态注记（2026-12-29）

- Phase 12 已将 VLM 性能/稳定性基准报告升级为自描述 `m5-vlm-bench-v1`，并新增纯 Go `tools/vlm_m5/benchcheck` 门禁；重新生成的真实 fp16 CUDA13 规范报告为 `tools/vlm_m5/out/phase12_performance_fp16.json`（绑定当前 manifest SHA `671924b9…`、graph contract 3）。
- 上表 §5 第 6 项“评测工程化剩余项”中的性能/稳定性报告门禁部分已完成；最新下一阶段任务以 `doc/vlm_phase12_benchmark_report_gate_report.md` §5 为准。
- Phase 12 新 limits 结果表明 1280×1280+ 目前被运行时像素安全边界（`max_image_pixels=1478656`）在 vision 编码前拒绝，历史 OOM 结论保持为历史记录；第 3 项高分辨率边界仍待 vision encoder 峰值优化或显式 safety envelope 变更。

