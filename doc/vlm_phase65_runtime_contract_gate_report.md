# Phase 65：VLM runtime 契约纯 Go 冻结门禁报告

- 日期：2027-01-02
- 对应 ADR：`doc/adr/0066-phase65-vlm-runtime-contract-gate.md`
- 对应设计：`doc/vlm_inference_design.md` §4.3.2、§4.4、§7 执行策略/运行时门禁、§9.3
- 生产代码改动：**无**（未修改 `vision/vlm/**`、`vision/wevisone/**`、`vision/qwen3vl/**`、`vision/vlm/eval`、`vision/protocoleval/**`、`ort/**`、`models/**`、2B/4B manifest、tokenizer、M1/M6 golden、历史冻结报告）
- 新增工具：`tools/vlm_m65/{fixtures,internal/gate,runtimecontract,runtimecontractcheck,out}`

## 1. 背景与目标

Phase 62–64 已补齐协议指标、真实 capability 响应、tokenizer 与预处理 parity 的纯 Go 门禁，但设计文档的 runtime 契约仍缺少统一、可离线复算的仓库内证据：

1. `vlm.Config.Validate()` 的 `ExecutionPolicy` / `MaskDecodeProvider` / 数值参数行为没有冻结 case；
2. manifest `runtime_compat` 与文件表（存在性/大小/SHA、`SkipFileHashVerify`）没有纯 Go 变异门禁；
3. Phase 5 的 ORT multi-DLL 兼容矩阵未与发布 manifest 的 `min_ort_version=1.32.0` / `ort_api_version=32` 门槛在同一纯 Go 报告中复算；
4. `ExecutionInfo` / `EPAssignmentStats` / `MaskCUDAcertified` / `Destroy` 生命周期及三种 `ExecutionPolicy` 不变量缺少统一证据；仓库内没有 `ExecutionAuto` 回退且 `FallbackReason` 非空的冻结运行事实；
5. Phase 31/35/37 的冻结执行事实与 EP 分配快照需要纳入同一报告并防止漂移。

Phase 65 以候选 C（Runtime 契约纯 Go 门禁）落地单报告 schema `m65-vlm-runtime-contract-v1`、单 runner、单 checker；不改生产代码、不重跑 GPU/ORT、不触碰 Phase 1–64 冻结资产与 m5/m6 源清单。

## 2. 实现内容

### 2.1 冻结夹具与输入 provenance

新增夹具 `tools/vlm_m65/fixtures/runtime_manifest_fixture.json`：**15,873 B / SHA-256 `f91803c919490ad3426f3d13f6ac8745046abdf7f25eafe7a36409eb0a2003e0`**。

- 从已发布 2B manifest 派生，保持运行时段字段/任务声明/`runtime_compat` 门槛（`min_ort_version=1.32.0`、`ort_api_version=32`、`strict_ep_fallback_disabled=true`）一致；
- `vlm.files` 改为 5 个可复算哑元条目，测试运行到临时目录后写入哑元内容，不依赖也不复制 11 MB 模型制品：

| 条目 | 字节数 | SHA-256 |
| --- | ---: | --- |
| `fp32/vision.onnx` | 38 | `f98664cb369bd5e441b5ab7a933d02df4c35d0a27eb38e2f46e548c59c0da8fe` |
| `fp32/embed_tokens.onnx` | 44 | `462d7d60056181748a727da6c0fa069e705ee29dc5b391a19c16cb65db1e272a` |
| `fp32/decoder.onnx` | 39 | `c8f5b5e029d63dccea5c857fca2475b2283730990d9486605fdabeaed18df46e` |
| `tokenizer.json` | 36 | `351571ae9314f46c41f63f8367273fc6a1bfb352ff7983357d7fa2171fdc0aa7` |
| `fp32/mask_decoder.onnx` | 44 | `882a00f616b09f6fb2dc807c1e1c32b0adf6248df9c0539f1bec6a3ba66a3f90` |

- `runtime_compat.platforms` 扩为 `["windows-x64","linux-x64","darwin-x64","darwin-arm64"]`，使跨平台 CI 也能运行同一 case；
- `.gitignore` 仅新增 `!tools/vlm_m65/fixtures/`。

冻结输入（由报告 `sources` 显式记录，checker 硬编码字节数/SHA-256）：

| 输入 | 字节数 | SHA-256 |
| --- | ---: | --- |
| `tools/vlm_m65/fixtures/runtime_manifest_fixture.json` | 15,873 | `f91803c919490ad3426f3d13f6ac8745046abdf7f25eafe7a36409eb0a2003e0` |
| `tools/vlm_m5/out/m5_ort_dll_matrix.json` | 3,205 | `63ea71ac4da91d3c69cc4e8ac57897af8b469da12e3bbecdddf93c5542d0e077` |
| `tools/vlm_m31/out/cross_task_profile.json` | 17,335 | `6b8609dd65a11c609f0900f88b68a8d3a2e526d0355a91831329d315f9ee1e55` |
| `tools/vlm_m35/out/cuda-report-fp16-L5-e2e.json` | 6,688 | `671b352fc28c3cbb63c23a6f2b136549e7a95f67d5df5ff39dacd1c85c9e4306` |
| `tools/vlm_m37/out/benchmark-report-fp16.json` | 17,476 | `3a89650a0c73a30cbfeea775554607ac25a020c8743649b983dc7fd1fc3cbcfd` |

### 2.2 共享复算包 `tools/vlm_m65/internal/gate`

- `types.go`：`ReportSchema="m65-vlm-runtime-contract-v1"`、`ReportTool="tools/vlm_m65/runtimecontract"` 及 8 个 section 的类型。
- `sources.go`：`buildSources` 读取 5 个固定输入并计算 path/bytes/SHA-256；`readSource` 做 regular-file、大小上限与读取后大小校验。
- `contract.go`：
  - `parseSemverLikeRuntime` 复刻 `vision/vlm.parseSemver`（2–3 段、忽略 prerelease）；`compareSemver`；
  - `EvaluateVersionAndAPI`：manifest 最低版本/API 与运行时描述符对照；`EvaluateRuntimeCompat`：平台、EP 已验证/预期、strict fallback 等组合判定；
  - `ValidateExecution`：policy 枚举、provider 枚举、`mask_provider` 枚举、ORT 版本/制品/variant/activation/graph contract 合法性、`strict_ep` 必须 CUDA 且无回退、`fallback_reason` 仅允许 `auto` + CPU、`require_gpu` 必须 CUDA+strict+无 fallback+vision/decoder CUDA、`cpu_only` 必须全 CPU/无 CUDA/strict=false/无 fallback 且 mask 不得 CUDA；
  - `ValidateEPSession` / provider 列表校验。
- `manifest.go`：13 个 manifest case（baseline + 12 变异），经 `vlm.New(vlm.Config{ModelDir, OnnxRuntimeLibPath:"", SkipFileHashVerify})` 执行；以错误文本是否包含 `OnnxRuntimeLibPath must not be empty` 区分“manifest 校验通过并到达 ORT 路径守卫”（`manifest_passed_ort_guard`）、“manifest 被拒绝”（`manifest_rejected`）与“意外成功”（`unexpected_success`）；`SkipFileHashVerify` 两条 case 验证损坏 SHA 仍检查文件大小的语义。
- `compat_matrix.go`：校验 m5 矩阵 schema/manifest 字段/5 条 entry 的版本、API、兼容标记与期望结果，并以 `EvaluateVersionAndAPI` 复算；同时校验 summary 与 entry 结果一致性。
- `evidence.go`：
  - `execution_policy`：校验 4 个冻结执行事实（m31 2B `require_gpu`；m35 4B CUDA `require_gpu`、CPU `cpu_only`；m37 4B CUDA `require_gpu`）并执行 21 个合成不变量 case；
  - `ep_assignment`：校验 m31 的 4 个 session 快照（decoder recorded，CPU 344 + CUDA 2502 = 2846 nodes；embed recorded，CPU 5；vision recorded，CUDA 1696；mask_decoder 未记录、节点 0 且错误含 `record_ep_graph_assignment_info`），再执行 14 个合成 session 变异；
  - `graph_contract`：版本 0..5 与生产 `DynamicKVGraphContractVersion` / `IsSupportedGraphContractVersion` 对照；
  - `api_contract`：常量检查 + 5 个 `nil`/零值 `Engine` 生命周期与 `ExecutionInfo`/`MaskCUDAcertified`/`EPAssignmentStats`/`Destroy` 检查。
- `gate.go`：16 个 `vlm.Config.Validate()` case；`BuildReport(repoRoot, generatedAt)` 组装 8 个 section 与 summary，任一 check 未通过时返回 `(report, error)`（错误 `runtime contract gate failed: X/108 checks passed`）。
- `gate_test.go`：验证 108/108、8 sections、各 section 计数、baseline outcome、版本/兼容/执行策略负例与缺源拒绝。

### 2.3 8 个 section 与 108 项 check

| section | checks | 结果 |
| --- | ---: | --- |
| `config_validation` | 16 | 16/16 |
| `manifest_checks` | 13 | 13/13（baseline + 12 变异） |
| `ort_compat_matrix` | 7 | 7/7（5 entries + 2 一致性标记） |
| `runtime_compat` | 16 | 16/16（3 正例 + 13 负例） |
| `execution_policy` | 25 | 25/25（4 冻结 + 21 合成） |
| `ep_assignment` | 19 | 19/19（4 session + 1 一致性 + 14 合成） |
| `graph_contract` | 6 | 6/6 |
| `api_contract` | 6 | 6/6（1 常量 + 5 生命周期） |
| **合计** | **108** | **108/108，`all_passed=true`** |

m5 ORT 矩阵复算结果：`1.28.0/API28`、`1.30.0/API30`、`1.31.1/API31` 均为 `reject_below_min`；`1.32.0/API32` CUDA12 与 CUDA13 两个 DLL 均为 `allow`；`summary_consistent=true`、`entry_outcomes_all_consistent=true`。

### 2.4 runner、checker、CI 与冻结报告

- `tools/vlm_m65/runtimecontract`：`-repo-root`、`-out`；直接写出缩进 JSON（`SetEscapeHTML(false)`），stdout 摘要行含 `checks=108/108 sections=8 report_sha256=...`；参数/写入错误退出码 2，门禁失败退出码 1。
- `tools/vlm_m65/runtimecontractcheck`：`-repo-root`（默认 `.`），失败前缀 `vlm65runtimecontractcheck:`：
  - 硬编码报告与 5 个输入的文件字节数/SHA-256 并先行守卫；
  - 严格解码（`DisallowUnknownFields` + 拒绝尾随）、校验 schema/tool/RFC3339/sources/section 形状与计数；
  - 调用 `gate.BuildReport` 以冻结报告的 `generated_at` 重算全部 8 section，`reflect.DeepEqual` 逐字段比对；
  - 测试覆盖冻结文件等长 SHA 篡改/报告追加篡改、13 项报告语义 mutation、尾随/未知字段拒绝、CLI 退出码 0/1/2。
- `.github/workflows/ci.yml` 在 Phase 64 `contractcheck` 步骤之后新增：
  `go run ./tools/vlm_m65/runtimecontractcheck -repo-root .`。
- 冻结报告 `tools/vlm_m65/out/m65_runtime_contract.json`：**26,137 B / SHA-256 `37dd10768bfc4305bf8095621a29d4bc36442a9bda242f8ebe105775d631aeb2`**，`generated_at=2027-01-02T14:45:39Z`，由 runner 直接写出，未手改。

## 3. 验证记录

在仓库根执行：

- `gofmt -l tools/vlm_m65`：空；
- `go build ./...`：通过；
- `go vet ./...`：通过；
- `golangci-lint run ./tools/vlm_m65/...` 与全仓 `golangci-lint run`：均 `0 issues.`；
- `CGO_ENABLED=0 go test -count=1 ./tools/vlm_m65/...`：三包全部通过（`internal/gate`、`runtimecontract`、`runtimecontractcheck`）；
- `go run ./tools/vlm_m65/runtimecontractcheck -repo-root .`：
  `vlm65runtimecontractcheck: OK sections=8 checks=108/108 config=16 manifest=13 matrix_entries=5 compat=16 execution=25 ep_sessions=4 ep_cases=14 graph=6 lifecycle=5 report_sha256=37dd10768bfc4305bf8095621a29d4bc36442a9bda242f8ebe105775d631aeb2`；
- 非回归复跑：`vlm60configcheck`、`vlm61taskqualitycheck`、`vlm62protoevalcheck`、`vlm63realprotocheck`、`vlm64contractcheck`、m21/m23/m24 `visionregcheck` 全部通过；
- `git diff --check`：干净；
- 本机无 gcc：`go test -race` **NOT RUN**（环境限制，并非失败）；
- 全仓 `go test -count=1 ./...` 单次仍超过 600 s，未作为本阶段收尾依据；使用 scoped 测试 + 全量 build/vet/lint。

## 4. 未改变项与诚实限制

- `vision/vlm/**`（含 config/engine/epdiagnostics/manifest/benchmark）、`vision/wevisone/**`、`vision/qwen3vl/**`、`vision/vlm/eval`、`vision/protocoleval/**`、`ort/**`、`models/**`、tokenizer、2B/4B manifest（SHA `671924b9…5188` / `5d71b019…d782`）、M1/M6 golden、阈值与 Phase 1–64 冻结报告/夹具均未修改；`tools/vlm_m5`/`m6` 源清单与 `02_hash_sources.py` 未触碰（本阶段仅新增 `tools/vlm_m65/**`）。
- **无真实 `ExecutionAuto` 回退冻结证据**：仓库内没有 `policy=auto` 且 `fallback_reason` 非空的冻结报告（grep 无命中）；相关不变量仅通过 21 个合成 case 验证，属于契约覆盖而非真实 GPU 回退实验。`execution_policy` 的 4 个冻结事实覆盖的是 `require_gpu` 与 `cpu_only` 真实报告，不能外推为 `auto` 运行时行为已验证。
- **semver 口径差异**：gate 的 `parseSemverLikeRuntime` 复刻 `vision/vlm.parseSemver`（接受 2–3 段、忽略 prerelease），与 `tools/vlm_m5/ortmatrixcheck` 的严格 3 段解析不同；本阶段保留差异并在文档记录，未修改 m5 工具。
- 本门禁不加载 ORT DLL、不运行 GPU、不触发真实推理；它验证纯 Go 配置/manifest/执行信息/EP 快照与冻结矩阵契约，不替代 Phase 31/35/37/55–59 的真实 GPU 证据，也不验证 CUDA EP 实际初始化。
- 合成夹具通过 5 个哑元 ONNX 文件使 manifest 校验走到 ORT 路径守卫；不验证真实 ONNX 图内容或推理数值。
- 仍缺少 `ExecutionAuto` 运行时回退实验、OCR polygon/阅读顺序/文本行级匹配与中文分词、真实人工标注数据集与能力签署（2B `vlm.safety` / `count_box`）、4B 权重/量化签署、contract v4 采纳、M0 其余未决项、跨平台与 CI `-race`。

## 5. 下一阶段仍未完成 / 仍需实现的清单

1. **Runtime 真实行为证据**：
   - `ExecutionAuto` 在有/无 CUDA EP 下的真实回退实验与 `FallbackReason` 冻结证据；
   - `MaskProvider`/`MaskCUDAcertified` 在真实 CUDA mask decoder 上的运行验证；CGO/`-race` CI 步骤（本机无 gcc，当前 NOT RUN）。
2. **OCR 指标再扩展（候选 E）**：
   - 文本框 polygon/多边形 IoU、阅读顺序、文本行级匹配与可配置中文分词口径；扩展后需重跑真实 capability runner 并同步 checker 冻结常量。
3. **真实评测集与能力签署（候选 F）**：
   - VLM Capability Benchmark（OCR / referring / counting / 通用 VQA / 边界集 / 输出协议）与 Detection Benchmark val602 全量真实人工标注数据；
   - 2B `vlm.safety` / `count_box` 能力声明、真实能力签署；当前 COCO 仅 96 张、真实标注与模型输出尚未闭合；capability `count/count_0` 仍失败。
4. **Tokenizer/M0 与制品阻塞**：
   - 干净 CI 缺少 11.6 MB 真实 tokenizer 制品时无法重算完整真实 parity（建议后续在 CI 资产阶段可选挂载并绑定 SHA）；
   - M0 其余未决阻塞项（导出工具链环境、动态/零长度 KV、方案 A/B、FP16 等）仍需逐项关闭；
   - contract v4 候选仍在仓库外且 `adopted=false`，已发布 2B/4B manifest 仍为 v3；4B 量化精度门禁未签署、4B 权重不可下载、源权重 `model.safetensors` 缺失；无 ≥16 GiB GPU 复测显存结论。
5. **性能/运行时与平台残余**：
   - batching、CUDA Graph、3+ engine、跨平台（当前仅 `windows-x64` 发布 manifest）、CI `-race` 步骤未落地；`OnnxConfig`/`UseCuda` 静默 CUDA→CPU 回退与 §9.3/`RequireGPU` 冲突仍未修改；
   - Phase 45/46 门禁为技术性负结果；Phase 55–59 仅诊断证据，不构成生产 SLA。
6. **其它历史证据审计**：
   - m21/m23/m24 已由 Phase 63 接入 CI；剩余尚未纳入纯 Go CI 的历史冻结证据需继续审计接线；
   - mask 门禁仅 6 合成 fixture/8 实例，OpenCV parity 仅 21 case/8 exact，DA3 静态 518×518，均未扩展。
