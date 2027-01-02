# ADR 0066: Phase 65 VLM runtime 契约纯 Go 冻结门禁

- 状态：Accepted
- 日期：2027-01-02
- 阶段：Phase 65
- 关联：`doc/vlm_inference_design.md` §4.3.2、§4.4、§7 执行策略/运行时门禁、§9.3；ADR 0006、ADR 0032、ADR 0037、ADR 0038、ADR 0060、ADR 0061、ADR 0064、ADR 0065；`vision/vlm` 配置/执行/EP 诊断 API；`tools/vlm_m5/out/m5_ort_dll_matrix.json`；`tools/vlm_m31/out/cross_task_profile.json`；`tools/vlm_m35/out/cuda-report-fp16-L5-e2e.json`；`tools/vlm_m37/out/benchmark-report-fp16.json`；`tools/vlm_m65`

## 背景

设计文档的 runtime 契约要求（§7 / §9.3）此前没有形成仓库内可离线复算的统一门禁：

1. `vlm.Config.Validate()` 的 `ExecutionPolicy` / `MaskDecodeProvider` / 数值参数校验行为没有冻结 case；
2. `manifest.runtime_compat`（`min_ort_version`、`ort_api_version`、`platforms`、`strict_ep` 等）与文件表（存在性/大小/SHA、`SkipFileHashVerify` 语义）没有纯 Go 变异门禁；
3. Phase 5 的 ORT multi-DLL 兼容矩阵已有冻结报告，但没有把 manifest 的 `1.32.0 / API 32` 门槛与每条 entry 的 `reported_version` / `reported_api_version` 用纯 Go 重新复算并绑定；
4. `vlm.ExecutionInfo` / `vlm.EPAssignmentStats` / `MaskCUDAcertified` / `Destroy` 生命周期及 `ExecutionAuto`、`RequireGPU`、`CPUOnly` 不变量缺少统一证据；仓库内也无 `ExecutionAuto` 回退且 `FallbackReason` 非空的冻结运行证据（grep 无命中）；
5. Phase 31/35/37 已有冻结执行事实（2B `require_gpu`、4B `require_gpu`/`cpu_only` 与 EP 分配快照），需要纳入同一报告并防止漂移。

本阶段遵守“纯 Go、无 CGO/ORT DLL/GPU/Python、`vision/vlm/**` 生产代码零改动、不修改已冻结 manifest/模型制品/Phase 1–64 冻结报告/夹具、不触碰 `tools/vlm_m5` 与 `m6` 源清单”的边界，把上述内容聚合成候选 C 的单一报告与 CI checker。

## 决策

### 1. 报告与源 provenance

- 新增 `tools/vlm_m65/internal/gate`（runner/checker 共用）：
  - schema `m65-vlm-runtime-contract-v1`、tool `tools/vlm_m65/runtimecontract`；
  - 顶层顺序：`schema_version, tool, generated_at, sources, config_validation, manifest_checks, ort_compat_matrix, runtime_compat, execution_policy, ep_assignment, graph_contract, api_contract, summary`；
  - `BuildReport(repoRoot, generatedAt)` 读取 5 个固定输入并计算 path/bytes/SHA-256，然后执行 8 个 section；任何 check 未通过时仍返回报告但返回非 nil 错误（fail-closed）。
- 5 个冻结输入（全部只读，不复制模型制品）：

| 输入 | 字节数 | SHA-256 |
| --- | ---: | --- |
| `tools/vlm_m65/fixtures/runtime_manifest_fixture.json` | 15,873 | `f91803c919490ad3426f3d13f6ac8745046abdf7f25eafe7a36409eb0a2003e0` |
| `tools/vlm_m5/out/m5_ort_dll_matrix.json` | 3,205 | `63ea71ac4da91d3c69cc4e8ac57897af8b469da12e3bbecdddf93c5542d0e077` |
| `tools/vlm_m31/out/cross_task_profile.json` | 17,335 | `6b8609dd65a11c609f0900f88b68a8d3a2e526d0355a91831329d315f9ee1e55` |
| `tools/vlm_m35/out/cuda-report-fp16-L5-e2e.json` | 6,688 | `671b352fc28c3cbb63c23a6f2b136549e7a95f67d5df5ff39dacd1c85c9e4306` |
| `tools/vlm_m37/out/benchmark-report-fp16.json` | 17,476 | `3a89650a0c73a30cbfeea775554607ac25a020c8743649b983dc7fd1fc3cbcfd` |

### 2. 冻结夹具策略

- `runtime_manifest_fixture.json` 从已发布 2B manifest 派生，但 `vlm.files` 改为 5 个可复算的哑元文件条目（`fp32/vision.onnx`、`fp32/embed_tokens.onnx`、`fp32/decoder.onnx`、`tokenizer.json`、`fp32/mask_decoder.onnx`），`runtime_compat.platforms` 扩为 `["windows-x64","linux-x64","darwin-x64","darwin-arm64"]`，使跨平台 CI 也能通过；不携带任何 11 MB 制品、不改发布 manifest。
- 哑元内容为 `"vlm_m65_fixture_file:"+rel+"\n"`，测试运行时写入临时目录再变异 manifest，不落仓库临时文件。
- `.gitignore` 仅新增 `!tools/vlm_m65/fixtures/`。

### 3. 8 个 section 与 108 项 check

| section | checks | 内容 |
| --- | ---: | --- |
| `config_validation` | 16 | 直接调用生产 `vlm.Config.Validate()`：默认配置、缺失/非法 policy、`require_gpu`、`cpu_only`、`mask_provider` 空/`cpu`/`cuda`/非法值、`cpu_only` + `MaskDecodeProviderCUDA` 非法、阈值/温度/重复惩罚等边界 |
| `manifest_checks` | 13 | baseline + 12 个变异：`min_ort_version` 非法、`ort_api_version=0`、`platforms=[]`、当前平台不在列表、`strict_ep_fallback_disabled=false`、未列文件、`sha256` 非 hex、文件缺失/大小不符/SHA 不符、`SkipFileHashVerify` 下损坏 SHA 通过但大小仍校验；全部经 `vlm.New(Config{OnnxRuntimeLibPath:""})` 走到纯 Go ORT 路径守卫 |
| `ort_compat_matrix` | 7 | 重新校验 m5 报告 schema/5 条 entry（1.28.0/1.30.0/1.31.1 拒绝，1.32.0 CUDA12/CUDA13 允许），用 manifest 门槛 `1.32.0/API 32` 复算 `allow`/`reject_below_min`、兼容标记与 summary 一致性 |
| `runtime_compat` | 16 | 3 个允许 + 13 个拒绝的合成组合：低于最低版本、API 低于声明、API 高于支持上限、平台不匹配、EP 未验证/非预期、strict fallback 违规等，经 `EvaluateRuntimeCompat` 与 `EvaluateVersionAndAPI` 判定 |
| `execution_policy` | 25 | 4 个冻结事实（m31 2B `require_gpu`；m35 4B CUDA `require_gpu`、CPU `cpu_only`；m37 4B CUDA `require_gpu`）+ 21 个合成不变量 case（非法 policy/provider、CPU 却 `cuda_initialized`、`strict_ep` 与 fallback、`require_gpu` 非 CUDA/非 strict/带 fallback、`cpu_only` 非 CPU/带 CUDA/带 fallback/混入 CUDA mask、`auto` CPU fallback 必须带非空 `fallback_reason` 等） |
| `ep_assignment` | 19 | 4 个冻结 session 快照（decoder 2846 nodes = CPU 344 + CUDA 2502、embed 5 nodes CPU、vision 1696 nodes CUDA、mask_decoder 未记录且 `record_ep_graph_assignment_info` 失败）+ 1 个快照一致性标记 + 14 个合成 session 变异（缺 provider、非法 provider、节点计数不一致、recorded/error 矛盾、decoder 缺 CPU/CUDA、vision 混 CPU、embed 混 CUDA、mask_decoder 记录到节点等） |
| `graph_contract` | 6 | 版本 0..5 与生产 `vlm.DynamicKVGraphContractVersion` / `IsSupportedGraphContractVersion` 对照 |
| `api_contract` | 6 | 1 组常量检查（policy/provider/graph 常量）+ 5 个生命周期检查（nil engine `ExecutionInfo()` 零值、`MaskCUDAcertified()==false`、`EPAssignmentStats()` 非 nil 且空、nil engine `Destroy()` 幂等返回 nil、零值 `&vlm.Engine{}` `Destroy()` 幂等且 `ExecutionInfo()` 稳定） |
| **合计** | **108** | `sections=8 / total_checks=108 / passed_checks=108 / all_passed=true` |

### 4. semver 口径

- gate 内 `parseSemverLikeRuntime` 复刻 `vision/vlm.parseSemver` 行为：接受 2–3 段版本、忽略 prerelease 后缀，并比较数值段；
- 不复用 `tools/vlm_m5/ortmatrixcheck` 的严格 3 段解析；两者口径差异已记录，m5 冻结报告本身仍由既有 `ortmatrixcheck` 严格校验，本阶段未修改该工具。

### 5. runner、checker 与 CI

- `tools/vlm_m65/runtimecontract`：`-repo-root PATH -out PATH`，直接写出冻结 JSON（`SetEscapeHTML(false)` + 2 空格缩进），stdout 打印 `checks=108/108` 与 `report_sha256`；参数/写入失败退出码 2，门禁失败退出码 1。
- `tools/vlm_m65/runtimecontractcheck`：`-repo-root PATH`（默认 `.`），失败前缀 `vlm65runtimecontractcheck:`；硬编码报告与 5 个输入的文件字节数/SHA-256，读取前做 regular-file 与大小上限校验；严格解码（`DisallowUnknownFields` + 拒绝尾随），校验 schema/tool/RFC3339/sources/section 形状与计数，再调用 `gate.BuildReport` 以报告原 `generated_at` 重算全部 8 个 section 并 `reflect.DeepEqual` 比对；测试覆盖冻结文件等长篡改/追加篡改、13 项报告语义 mutation、尾随/未知字段拒绝与 CLI 退出码 0/1/2。
- `.github/workflows/ci.yml` 在 Phase 64 `contractcheck` 步骤之后新增：
  `go run ./tools/vlm_m65/runtimecontractcheck -repo-root .`。
- 冻结报告：`tools/vlm_m65/out/m65_runtime_contract.json`，**26,137 B / SHA-256 `37dd10768bfc4305bf8095621a29d4bc36442a9bda242f8ebe105775d631aeb2`**，`generated_at=2027-01-02T14:45:39Z`，由 runner 直接写出，未手改。

### 6. 不修改范围

- 不修改 `vision/vlm/**`（含 config/engine/epdiagnostics/manifest/benchmark）生产代码，不修改 `vision/wevisone/**`、`vision/qwen3vl/**`、`vision/vlm/eval`、`vision/protocoleval/**`、`ort/**`、`models/**`、2B/4B manifest、tokenizer、M1/M6 golden、阈值、Phase 1–64 冻结报告与夹具。
- 不重跑 GPU/ORT，不修改 `tools/vlm_m5`/`m6` 源清单与 `02_hash_sources.py`；Phase 65 只新增 `tools/vlm_m65/**`（以及 `.gitignore`、CI、文档）。

## 后果

### 正面

- runtime 契约（配置校验、manifest/runtime_compat 变异、ORT 兼容矩阵、执行策略不变量、EP 分配快照、graph/API 生命周期）首次形成单一纯 Go 冻结报告与 CI 门禁，共 108 项 check；
- 全部 5 个输入与报告本身都有字节数/SHA-256 绑定，checker 以生产库重新计算并逐字段比对，不依赖模型制品、ORT DLL、GPU、Python 或网络；
- 明确区分“仓库内真实冻结执行证据”（Phase 31/35/37 的 4 个执行 case 与 4 个 EP session）与“合成不变量覆盖”（`ExecutionAuto` 回退等无冻结运行证据的场景），避免把合成通过夸大为真实 GPU 行为已验证。

### 限制与未决

- 仓库内无 `ExecutionAuto` 回退且 `FallbackReason` 非空的冻结运行证据；相关不变量仅由 21 个合成 case 覆盖，不能替代真实 GPU 回退实验。
- `runtime_compat` 门禁仅检验 `vision/vlm` 的 semver 解析口径与冻结矩阵；未修改 m5 严格 3 段解析器，两者口径差异保留。
- 本门禁不运行真实 ORT/GPU，不验证 CUDA EP 实际初始化或 `MaskProvider` 运行时分配，只验证纯 Go 配置/manifest/执行信息契约；真实 GPU 行为仍由 Phase 31/35/37/55–59 等证据覆盖。
- OCR polygon/阅读顺序/文本行级匹配与中文分词（候选 E）、真实人工标注评测集与能力签署（候选 F）、4B 权重/量化签署、contract v4 采纳、跨平台与 CI `-race`、M0 其余未决项仍待后续阶段。
- 本机无 gcc，`go test -race` 仍 NOT RUN；全仓 `go test -count=1 ./...` 单次仍可能超过 600 s，收尾采用 scoped 测试 + 全量 build/vet/lint。
