# Phase 64：VLM tokenizer 与预处理契约统一纯 Go 冻结门禁报告

- 日期：2027-01-02
- 对应 ADR：`doc/adr/0065-phase64-vlm-tokenizer-preprocess-parity-gate.md`
- 对应设计：`doc/vlm_inference_design.md` §5.1.1（Tokenizer 设计要求）、§5.1.2（图像预处理契约）、§7 M0 退出条件
- 生产代码改动：**无**（未修改 `vision/vlm/**`、`vision/wevisone/**`、`vision/qwen3vl/**`、`vision/vlm/eval`、`ort/**`、`models/**`、tokenizer 制品、2B/4B manifest、M1/M6 golden、历史冻结报告）
- 新增工具：`tools/vlm_m64/{internal/parity,vlmcontract,contractcheck,fixtures,out}`

## 1. 背景与目标

Phase 62/63 已补齐协议指标与真实 capability 响应门禁，但设计 §5.1.1 / §5.1.2 仍缺少统一、可离线复算的 CI 证据：

1. 真实 tokenizer golden 位于未入库的 `tools/vlm_m0/fixtures/`，1500-case fuzz 夹具只在仓库外 `../_vlm_m0/output/`；`vision/vlm/tokenizer` 的测试依赖仓库外 fuzz 路径，CI 未统一验证 1036 added tokens / 69 golden / 1500 fuzz。
2. `vision/vlm/imageproc` 的 golden 夹具位于被忽略的 `tools/vlm_m2/fixtures/`；M1 legacy/manifest 两套 process、Pillow-BICUBIC resize、smart_resize 与 CNN 缺少统一冻结报告与纯 Go CI 复算；smart_resize 的边界/错误语义也没有独立冻结夹具。

Phase 64 将候选 B（tokenizer parity）与 D（预处理细节 parity）粗粒度合并，形成单一报告 schema `m64-vlm-contract-parity-v1`、单一 runner 与单一 checker；不改生产代码、不改既有冻结资产、不重跑 GPU。

## 2. 实现内容

### 2.1 共享复算包 `tools/vlm_m64/internal/parity`

- `types.go`：`ReportSchema="m64-vlm-contract-parity-v1"`、`ReportTool="tools/vlm_m64/vlmcontract"`、`PreprocessEdgesSchema="m64-preprocess-edges-v1"`；`FileRef{Path,Bytes,SHA256}`、`Sources`（9 个输入）、`TokenizerCheck`、`TokenizerSyntheticCheck`、`CheckSummary`、`SmartSummary`、`CNNSummary`、`PreprocessSection`、`Report`。
- `sources.go`：`BuildSources(repoRoot, tokenizerPath)` 校验引用路径与声明一致；`BuildReport(repoRoot, tokenizerPath, generatedAt)` 依次调用真实/合成 tokenizer 与预处理复算；`readLimitedFile` 做 regular file、大小上限（64 MiB）与读取后大小一致性校验。
- `tokenizer.go`：
  - `EvaluateRealTokenizer`：校验 golden 头（`tokenizer_version=1.0`、`model_type=BPE`、vocab 151643、base max 151642、added 1036、special 8、`added_failures=[]`、69 cases、fuzz 1500/seed 20261222），逐项验证 1036 个 added token 的 ID/内容/`IsSpecial`/`TokenID`/`Token`/`Encode`/`Decode`（含 skip special），并复算 69 个 golden `Normalize`/`Encode`/tokens/`Decode` 与 1500 个 fuzz `Encode`。
  - `EvaluateSyntheticTokenizer`：复算 `vision/vlm/tokenizer/testdata/{tokenizer.json,golden.json}` 的 vocab 262、added 4（special 2）、4 个 added token、15 golden 与 10 decode case。
- `preprocess.go`：
  - `evaluateM1Golden`：复算 M1 legacy（`65536/16777216`）与 M1 manifest/default（`16384/2073600`）各 10 case，校验源图 SHA、尺寸、grid、visual tokens、pixel shape 与 `pixel_values_sha256`。
  - `evaluateBicubic`：14 个 Pillow-BICUBIC resize case，校验目标尺寸、RGB 字节数与 SHA。
  - `evaluateSmartResize`：14 个 golden（含错误 case）+ 9 个 `preprocess_edges.json` 边界/错误 case，共 23 case。
  - `evaluateCNN`：7 个 CNN case（6 张 M1 图 + 1 个 320×192 官方梯度合成图），校验 `Size`、CHW shape、float32 数量、有限 `[0,1]` 与 SHA；额外校验官方梯度契约 SHA。
  - 各组按确定性行摘要计算 `digest_sha256`，`*_test.go` 覆盖真证据、合成/预处理篡改拒绝。

### 2.2 冻结夹具与源 provenance

新增/复制到 `tools/vlm_m64/fixtures/`（原路径文件不改）：

| 文件 | 字节数 | SHA-256 | 来源 |
| --- | ---: | --- | --- |
| `tokenizer_golden.json` | 157,024 | `227cabdc3f969544ee9e389ff5e506222d4cf95551d97e604e4fad8e2310d84b` | 复制自 `tools/vlm_m0/fixtures/tokenizer_golden.json`（规范化为 LF） |
| `tokenizer_fuzz.json` | 192,936 | `db15860c03ab5074d126ee1ab73b5256d26833e96256c066e85d024f0c85fe0d` | 复制自仓库外 `../_vlm_m0/output/tokenizer_fuzz.json` |
| `imageproc_golden.json` | 9,948 | `6ee68dff6dc20322a17f913d02d39e530e48bfde559031cb3cff0e1b40f1871e` | 复制自 `tools/vlm_m2/fixtures/imageproc_golden.json`（规范化为 LF） |
| `preprocess_edges.json` | 2,041 | `37567144b52b58b31eafd0145f98f7fe92e12048d3a549372bffeac6495f097d` | 新增，schema `m64-preprocess-edges-v1`，9 个 smart_resize 边界/错误 case |

其它冻结输入（由报告 `sources` 显式记录并在 checker 中硬编码字节数/SHA）：

| 输入 | 字节数 | SHA-256 |
| --- | ---: | --- |
| `models/vlm/wevisone-vl-2b-onnx/tokenizer.json` | 11,607,393 | `3bb172429b952469b51c64783f52fa01c26d1b30f1f31a4693e385a43f9cfc5e` |
| `tools/vlm_m1/fixtures/m1_golden.json` | 336,271 | `16dd06cf8b35a63db94f93872d6180fb27b95f97d9bca548b81640efdf6af99a` |
| `tools/vlm_m1/fixtures/m1_manifest_prompt_fixture.json` | 172,896 | `91ab8629d76bad170618d76fba8913286f45001e6e0451bf00e90d96017f0d5f` |
| `vision/vlm/tokenizer/testdata/tokenizer.json` | 6,657 | `d36d55575fe48bfe70de3f630f9e7440697a0ccd792d4da1b743fc3c5273e687` |
| `vision/vlm/tokenizer/testdata/golden.json` | 6,601 | `153b2b33ab66c6c9d89bb5b4eb9d09c47ae006bdd677aeed5885fc148bd0f6c5` |

原 Windows 工作区的 `tokenizer_golden.json`（169,808 B）与 `imageproc_golden.json`（10,344 B）为 CRLF；入库前按仓库 `.gitattributes` 的 `*.json text eol=lf` 规范化为 LF，因此上表记录的是最终 LF 版本的字节数/SHA（JSON 语义完全一致）。`tokenizer_fuzz.json` 为单行无换行，无需转换。

`preprocess_edges.json` 覆盖：aspect ratio 精确 200 通过（96×19200）、宽/高 >200 拒绝（100×20001、20001×100）、0 高度与负宽度拒绝、1×1 min_pixels 夹取到 128×128、4000×4000 max_pixels 夹取到 1440×1440、112×112 round-to-even 到 128×128、128×128 min_pixels 精确 no-op。

### 2.3 runner、checker、CI 与 `.gitignore`

- `tools/vlm_m64/vlmcontract`：`-repo-root`、`-tokenizer`、`-out`，由 runner 直接写冻结 JSON；`main_test.go` 覆盖报告形状与参数/缺失 tokenizer 错误。
- `tools/vlm_m64/contractcheck`：`-repo-root`（默认 `.`），纯 Go CI checker：
  - 硬编码全部夹具/M1 两夹具/合成两夹具/报告的字节与 SHA，先做冻结文件守卫；
  - 严格解码报告（`DisallowUnknownFields` + 尾随拒绝）、校验 schema/tool/RFC3339/`sources`；
  - 与冻结真实/合成 tokenizer 预期值比对；合成 tokenizer 与预处理始终重算并 `reflect.DeepEqual` 比对；真实 tokenizer 制品存在时额外校验其字节/SHA 并完整重算；
  - 校验预处理覆盖计数与 5 组 digest 非空；测试覆盖冻结文件追加/等长篡改、9 项报告语义 mutation、尾随/未知字段拒绝、CLI 退出码 0/1/2。
- `.github/workflows/ci.yml` 新增步骤（Phase 63 `realprotocheck` 之后、ORT multi-DLL matrix 之前）：
  `go run ./tools/vlm_m64/contractcheck -repo-root .`。
- `.gitignore` 仅新增 `!tools/vlm_m64/fixtures/`。

### 2.4 冻结报告

`tools/vlm_m64/out/vlm_contract_parity.json`：**3,446 B / SHA-256 `7f3b98bf4ae0b68d34e30afbfe60ea1118961f0cc61fa0bc44189b0be00fc7a9`**，`generated_at=2027-01-02T12:39:39Z`，schema `m64-vlm-contract-parity-v1`，tool `tools/vlm_m64/vlmcontract`。

| 指标 | 复算结果 |
| --- | --- |
| 真实 tokenizer | vocab 151643；base_vocab_max_id 151642；added 1036（special 8）；added_failures 0；added checks 1036；golden 69；fuzz 1500/seed 20261222；mismatches 0 |
| 合成 tokenizer | vocab 262；added 4（special 2）；added checks 4；golden 15；decode 10；mismatches 0 |
| M1 legacy process | cases 10 / passed 10；digest `f5989d0c3fde2c1ae5a60b117cdd10c8bbe56ba642ec3d43a57431ab23ff8e2a` |
| M1 manifest process | cases 10 / passed 10；digest `c5b761c4aea45ae3cc48bb701c46f39489f9bf144e93aa0d3c14091ba78135c9` |
| Pillow-BICUBIC resize | cases 14 / passed 14；digest `7c29f94b8f5375534eb2010e6f7bc26af4aa526e3e65d08512b34c67f28e567a` |
| smart_resize | golden 14 / edge 9 / passed 23；digest `e72be91c51155b44209d9f1ba456cd0ca71e9b7608a0c4c044b7d59d0957c763` |
| CNN | cases 7 / passed 7；digest `b150b0ff0f09d59bab339dfe383bf68d8e18e6465d249d2cb9d01d73a73dbd7c`；官方梯度契约 `81aa4b361feef89ee82793e759b45a5e5f82d703420dec7ff66570d309d34864` |
| 预处理合计 | 64 case 全通过 |

## 3. 验证记录

在仓库根执行：

- `go build ./...`：通过；
- `go vet ./...`：通过；
- `golangci-lint run ./tools/vlm_m64/...` 与全仓 `golangci-lint run`：均 `0 issues.`；
- `CGO_ENABLED=0 go test -count=1 ./tools/vlm_m64/... ./vision/vlm/tokenizer ./vision/vlm/imageproc`：全部通过（contractcheck、parity、vlmcontract、tokenizer、imageproc 五包 ok）；
- `go run ./tools/vlm_m64/contractcheck -repo-root .`：
  `vlm64contractcheck: OK tokenizer_added=1036 golden=69 fuzz=1500 synthetic=15 m1_legacy=10 m1_manifest=10 bicubic=14 smart_golden=14 smart_edge=9 smart_passed=23 cnn=7 real_tokenizer_rechecked=true report_sha256=7f3b98bf4ae0b68d34e30afbfe60ea1118961f0cc61fa0bc44189b0be00fc7a9`；
- 非回归复跑：`vlm60configcheck`、`vlm61taskqualitycheck`、`vlm62protoevalcheck`、`vlm63realprotocheck`、m21/m23/m24 `visionregcheck` 全部通过；
- `git diff --check`：干净；
- 本机无 gcc：`go test -race` **NOT RUN**（环境限制，并非失败）；
- 全仓 `go test -count=1 ./...` 单次仍超过 600 s，未作为本阶段收尾依据；使用 scoped 测试 + 全量 build/vet/lint。

## 4. 未改变项与诚实限制

- `vision/vlm/**`（含 tokenizer/imageproc）、`vision/wevisone/**`、`vision/qwen3vl/**`、`vision/vlm/eval`、`ort/**`、`models/**`、tokenizer JSON、2B/4B manifest（SHA `671924b9…5188` / `5d71b019…d782`）、M1 golden（`16dd06cf…f99a`）、M1 manifest 对齐夹具（`91ab8629…0d5f`）、M6 golden、Phase 1–63 冻结报告与夹具均未修改。
- 真实 11.6 MB `tokenizer.json` 不入库：本地存在时 checker 完整重算真实 parity（本次 `real_tokenizer_rechecked=true`）；干净 CI checkout 若缺失该制品，只校验冻结报告中的真实结果与源 SHA，并始终运行合成 tokenizer、预处理与全部夹具字节/SHA 门禁。
- 预处理门禁验证 Go `imageproc` 与冻结 goldens/误差语义的一致性；不替代真实数据评测、GPU 端到端 SLA 或跨平台数值复测。
- 本阶段没有修复 `vision/vlm/tokenizer` 既有 fuzz 测试对仓库外路径的读取逻辑（仍可通过环境变量覆盖）；Phase 64 以冻结复制夹具 + 新 checker 提供 CI 门禁，生产/既有测试代码不动。

## 5. 下一阶段仍未完成 / 仍需实现的清单

1. **Runtime 契约纯 Go 门禁（候选 C）**：
   - `ExecutionInfo`/`EPAssignmentStats` 的严格 EP 契约、`MaskProvider` 合法/非法组合、`ExecutionCPUOnly` + `MaskDecodeProviderCUDA` 非法组合；
   - `runtime_compat` 版本范围、平台/文件 hash 拒绝的纯 Go 单测与 CI 门禁。
2. **OCR 指标再扩展（候选 E）**：
   - OCR 文本框 polygon/多边形 IoU、阅读顺序、文本行级匹配与可配置中文分词口径；扩展后需重跑真实 capability runner 并同步 checker 冻结常量。
3. **真实评测集与能力签署（候选 F）**：
   - VLM Capability Benchmark（OCR / referring / counting / 通用 VQA / 边界集 / 输出协议）与 Detection Benchmark val602 全量真实人工标注数据；
   - 2B `vlm.safety` / `count_box` 能力声明、真实能力签署；当前 COCO 仅 96 张、真实标注与模型输出尚未闭合。
4. **Tokenizer/M0 与制品阻塞**：
   - 干净 CI 环境缺少 11.6 MB 真实 tokenizer 制品时无法重算完整真实 parity（建议后续在 CI 资产阶段可选挂载并绑定 SHA）；
   - M0 其余未决阻塞项（导出工具链环境、动态/零长度 KV、方案 A/B、FP16 等）仍需逐项关闭；
   - contract v4 候选仍在仓库外且 `adopted=false`，已发布 2B/4B manifest 仍为 v3；4B 量化精度门禁未签署、4B 权重不可下载、源权重 `model.safetensors` 缺失；无 ≥16 GiB GPU 复测显存结论。
5. **性能/运行时与平台残余**：
   - batching、CUDA Graph、3+ engine、跨平台（当前仅 `windows-x64`）、CI `-race` 步骤未落地；`OnnxConfig`/`UseCuda` 静默 CUDA→CPU 回退与 §9.3/`RequireGPU` 冲突仍未修改；
   - Phase 45/46 门禁为技术性负结果；Phase 55–59 仅诊断证据，不构成生产 SLA。
6. **其它历史证据审计**：
   - m21/m23/m24 已由 Phase 63 接入 CI；剩余尚未纳入纯 Go CI 的历史冻结证据需继续审计接线；
   - mask 门禁仅 6 合成 fixture/8 实例，OpenCV parity 仅 21 case/8 exact，DA3 静态 518×518，均未扩展。
