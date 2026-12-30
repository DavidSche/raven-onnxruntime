# ADR 0012：ORT 多版本 DLL 兼容矩阵与 VLM 运行时兼容门禁

- 状态：Accepted
- 日期：2026-12-29
- 适用阶段：Phase 11 ORT 多版本 DLL 兼容性矩阵切片
- 关联：`tools/vlm_m5/11_ort_dll_matrix.py`；`tools/vlm_m5/ortprobe`；`tools/vlm_m5/ortmatrixcheck`；`ort/ort_api_test.go`；`vision/vlm/runtime_compat_real_test.go`；`doc/vlm_phase11_ort_dll_compatibility_matrix_report.md`

## 背景

仓库同级 `../lib/` 维护了 5 个 ONNX Runtime DLL（1.28.0、1.30.0、1.31.1、1.32.0-cuda12、1.32.0-cuda13）。此前只说“侦察过各 DLL”，但没有正式矩阵报告与门禁；实际复跑发现 `ort/ort_api_test.go` 中有 4 个测试固定按 1.32 断言，导致完整 `./ort` 套件在旧 DLL 上失败：

- `TestEngineVersion` 硬编码要求 API version 32；
- `TestNewApis_Ort131Bindings` / `TestNewApis_Ort132Bindings` 未按运行库 API 版本跳过；
- `TestNewApis_SetWeightlessSourceModelBuffer` 在 1.29+ API 不存在的旧库上直接失败。

同时 manifest `vlm.runtime_compat` 声明 `min_ort_version=1.32.0`、`ort_api_version=32`，需要真实模型 manifest 级的负向回归证据，证明旧 DLL 在创建 VLM session 前被 fail-closed 拒绝，并证明两个 1.32.0 DLL 构建都能运行真实 VLM fp16 路径。

## 决策

1. `ort/ort_api_test.go` 版本感知化：
   - `TestEngineVersion` 验证 `NewEngine` 的协商契约：对 `1.<minor>.<patch>` 运行库，协商 API = `min(minor, DefaultApiVersion)`；对未知版本仅要求 1..`DefaultApiVersion`，不硬编码 32。
   - 新增 `skipIfAPIBelow`：`TestNewApis_Ort131Bindings`（<31）、`TestNewApis_Ort132Bindings`（<32）、`TestNewApis_SetWeightlessSourceModelBuffer` 非空路径（<29）按实际协商 API 跳过；新库上的断言强度不变。
   - 版本无关的 fail-closed 参数校验（如 `SetWeightlessSourceModelBuffer(nil)` 空 buffer 拒绝）在旧 DLL 上仍执行，不随 API 测试跳过。
2. 新增 `tools/vlm_m5/ortprobe`：加载单个 DLL，设置丢弃型 `ortlog` logger 保持 stdout 纯 JSON，输出 `{"library","version","api_version","alive"}`；版本不依赖目录名猜测，不加载模型。
3. 新增 `tools/vlm_m5/11_ort_dll_matrix.py`：发现 `--lib-root` 下 `onnxruntime-*/lib/onnxruntime.dll`，逐个计算 SHA-256、探针版本、执行完整 `go test -count=1 ./ort`，并执行真实模型 VLM 兼容回归：
   - `reported_version < manifest.min_ort_version`：`expected="reject_below_min"`，运行 `TestRealModelRuntimeCompatRejectBelowMinORT`（脚本设置 `RAVEN_VLM_EXPECT_RUNTIME_REJECT=1`），断言 `vlm.New` 返回 `vlm: ONNX Runtime <v> is older than manifest min_ort_version 1.32.0`；
   - `reported_version >= manifest.min_ort_version`：`expected="allow"`，运行真实 fp16 CPU-only golden 用例 `TestRealModelExecutionPolicies/cpu_only_never_loads_cuda_provider`（真实模型、真实 tokenizer、真实 ORT session 与 golden token 校验）。
   - 报告 schema 为 `m5-ort-dll-matrix-v1`，包含 manifest 路径/SHA/契约版本/最小版本/API 版本、Go 版本/GOOS/GOARCH、每个 DLL 的 SHA/版本/API/ORT 测试结果/VLM 兼容结果及由条目重算的 `summary`。
   - 为隔离兼容性变量，脚本对 VLM 测试设置 `RAVEN_VLM_SKIP_HASH=1` 并清除宿主机策略/变体环境变量；模型文件完整性仍由 manifest 校验与 Phase 8 artifact provenance 门禁负责，矩阵报告同时绑定 manifest SHA-256。
4. 新增 `vision/vlm/runtime_compat_real_test.go`：
   - 新增 `TestRealModelRuntimeCompatRejectBelowMinORT`，仅在 `RAVEN_VLM_EXPECT_RUNTIME_REJECT=1` 时运行，默认在常规 `RAVEN_VLM_MODEL_DIR` 测试中干净跳过；
   - 测试把 `Policy` 设为 `require_gpu` 且 CUDA provider 路径故意缺失，使版本门禁若回归会快速以不同错误失败，而不会加载真实 session。
5. 新增纯 Go 门禁 `tools/vlm_m5/ortmatrixcheck`：
   - 校验 schema/tool/probe/generated_at/go_version/goos/goarch/vlm_variant/manifest 字段；
   - 校验每个条目 dll 路径安全且唯一、SHA-256 小写 64 位、semver/API 范围合法且 `reported_api_version` 与 `reported_version` 协商规则一致（1.x 取 `min(minor, 32)`）、按 `(reported_version, dll)` 严格排序；
   - 由 manifest `min_ort_version` 推导每个条目必须的 `vlm_compat.expected` 与测试名；要求所有 `ort_tests.passed=true`、`failed_tests` 字段存在且为空、`vlm_compat.passed=true`、无错误字段；允许条目 `reported_api_version >= manifest.ort_api_version`；
   - 从 entries 重算 `summary.total/passed/allow/reject_below_min`（不信任 summary 字段）；
   - `-manifest PATH` 可选绑定真实 manifest 文件（SHA、min、api、graph contract），CI 在 manifest 存在时启用绑定，缺失时仅做自洽校验并打印说明；
   - 退出码沿用门禁约定：0 通过 / 1 报告校验失败 / 2 用法或 manifest 读取错误。
6. CI 在“Validate preprocessing parity report”之后增加“Validate ORT DLL compatibility matrix”步骤，运行 `go run ./tools/vlm_m5/ortmatrixcheck`，不依赖 ORT DLL 或 Python/OpenCV。

## 影响与边界

- 旧 DLL（1.28.0/1.30.0/1.31.1）现在能完整通过 `./ort` 绑定测试，但 VLM 仍按 manifest 要求被 fail-closed 拒绝；1.32.0-cuda12 与 1.32.0-cuda13 两个构建都能跑通真实 fp16 CPU-only golden。
- 矩阵没有替代 Phase 7 的 CUDA strict-EP golden：VLM 正向兼容测试刻意选用 CPU-only fp16，以便在不同 CUDA 构建的 DLL 上无需匹配 CUDA12/13 运行库即可执行；CUDA EP ABI/数值回归仍以 Phase 7 的 cuda13 结果为证据，未在本轮重跑。
- 报告是环境相关产物；manifest 或 Go 工具链变更后需故意重跑脚本更新报告，`ortmatrixcheck -manifest` 会在 SHA/字段不匹配时失败。
- 未修改模型、ONNX、权重、manifest、tokenizer JSON、历史报告正文；未创建 git commit。
