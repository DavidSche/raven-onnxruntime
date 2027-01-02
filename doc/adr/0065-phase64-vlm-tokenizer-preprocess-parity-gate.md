# ADR 0065: Phase 64 VLM tokenizer 与预处理契约统一纯 Go 冻结门禁

- 状态：Accepted
- 日期：2027-01-02
- 阶段：Phase 64
- 关联：`doc/vlm_inference_design.md` §5.1.1（Tokenizer 设计要求）、§5.1.2（图像预处理契约）、§7 M0 退出条件；ADR 0060、ADR 0061、ADR 0063、ADR 0064；`vision/vlm/tokenizer`；`vision/vlm/imageproc`；`tools/vlm_m1/fixtures`；`tools/vlm_m2/fixtures/imageproc_golden.json`；`tools/vlm_m64`

## 背景

Phase 62/63 已把协议指标与真实 capability 响应纳入纯 Go 冻结门禁，但设计 §5.1.1 / §5.1.2 仍有两块证据没有形成仓库内统一门禁：

1. **Tokenizer parity 证据分散且依赖仓库外文件**：
   - 真实 `tokenizer_golden.json` 位于 `tools/vlm_m0/fixtures/`（未被 `.gitignore` 白名单），`tokenizer_fuzz.json` 只在仓库外 `../_vlm_m0/output/`；
   - `vision/vlm/tokenizer` 的 golden/fuzz 测试仍直接读取仓库外 fuzz 路径（可用环境变量覆盖），CI 没有把 1036 个 added tokens、69 个 golden case 与 1500 个 fuzz case 统一绑定到冻结报告；
   - 合成 tokenizer 夹具（`vision/vlm/tokenizer/testdata`）虽有单测，但没有和真实 tokenizer 一起进入统一报告与 CI 门禁。
2. **预处理细节门禁不完整**：
   - `tools/vlm_m2/fixtures/imageproc_golden.json` 只存在于未入库的 `tools/vlm_m2`（被 `.gitignore` 忽略），CI 缺少对 M1 legacy/M1 manifest 两套 process、Pillow-BICUBIC resize、smart_resize golden 与 CNN 梯度契约的统一复算；
   - `smart_resize` 的边界/错误语义（aspect ratio 200 边界与 >200 拒绝、0/负尺寸拒绝、min/max pixels 夹取、round-to-even）此前没有完整冻结夹具。

本阶段遵守“纯 Go、无 CGO/ORT DLL/GPU/Python、不修改 `vision/vlm/**` 生产代码、不改已冻结 manifest/tokenizer/M1/M6 golden 与 Phase 1–63 冻结报告”的边界，将候选 B（tokenizer parity）与 D（预处理细节 parity）粗粒度合并为一个阶段。

## 决策

### 1. 统一报告与源 provenance

- 新增 `tools/vlm_m64/internal/parity`（runner/checker 共用）：
  - `types.go`：报告 schema `m64-vlm-contract-parity-v1`、tool `tools/vlm_m64/vlmcontract`、`PreprocessEdgesSchema=m64-preprocess-edges-v1`；包含 `Sources`（9 个输入 path/bytes/sha256）、`Tokenizer`（real/synthetic）、`Preprocess` 五组摘要与 digest。
  - `sources.go`：`BuildSources`/`BuildReport` 读取并校验受限文件大小，统一计算 SHA-256；`Sources` 显式绑定真实 tokenizer、4 个 Phase 64 夹具、M1 golden、M1 manifest 对齐夹具及合成 tokenizer/golden。
- 报告由 runner 直接写出，禁止手改；checker 对全部冻结文件（含 4 个 Phase 64 夹具、M1 两夹具、合成两夹具、报告本身）做字节数 + SHA-256 硬编码守卫，并以 `reflect.DeepEqual` 复算比对。
- 将仓库外/未入库夹具**复制**到 `tools/vlm_m64/fixtures/` 并冻结，原文件路径与内容不改：
  - `tokenizer_golden.json`（157,024 B / `227cabdc…d84b`，内容等同 `tools/vlm_m0/fixtures/tokenizer_golden.json`，按 `.gitattributes` 规范化为 LF）；
  - `tokenizer_fuzz.json`（192,936 B / `db15860c…fe0d`，等同仓库外 `_vlm_m0/output/tokenizer_fuzz.json`）；
  - `imageproc_golden.json`（9,948 B / `6ee68dff…871e`，内容等同 `tools/vlm_m2/fixtures/imageproc_golden.json`，按 `.gitattributes` 规范化为 LF）；
  - 新增 `preprocess_edges.json`（2,041 B / `37567144…097d`，schema `m64-preprocess-edges-v1`，9 个 `smart_resize` 边界/错误 case）。
- `.gitignore` 仅增加 `!tools/vlm_m64/fixtures/`，不放宽其它路径白名单。
- 原 Windows 工作区的 `tokenizer_golden.json` / `imageproc_golden.json` 为 CRLF；复制入仓时按 `.gitattributes` 的 `*.json text eol=lf` 转换为 LF（JSON 语义不变），下表字节数/SHA 均为最终 LF 版本；`tokenizer_fuzz.json` 为单行无换行，无需转换。

### 2. Tokenizer parity 契约

- 真实 tokenizer（`models/vlm/wevisone-vl-2b-onnx/tokenizer.json`，11,607,393 B / `3bb17242…fc5e`）由 `EvaluateRealTokenizer` 校验：
  - 冻结 golden 头（`tokenizer_version=1.0`、`model_type=BPE`、`vocab_size=151643`、`base_vocab_max_id=151642`、`added_token_count=1036`、`special_added_count=8`、`added_failures=[]`、69 cases、1500 fuzz cases/seed 20261222）；
  - 逐个检查全部 1036 个 added token：ID、内容、`IsSpecial` 标记、`TokenID`、`Token`、`Encode`、`Decode`（含 `skipSpecialTokens` 语义）、JSON 标记的 special 计数；
  - 复算 69 个 golden case 的 `Normalize` / `Encode` / token 序列 / `Decode`，以及 1500 个 fuzz case 的 `Encode`，全部零 mismatch。
- 合成 tokenizer 契约由 `EvaluateSyntheticTokenizer` 校验：
  - 读取 `vision/vlm/tokenizer/testdata/tokenizer.json` 与 `golden.json`（6,657 B / `d36d5557…e687`、6,601 B / `153b2b33…f6c5`）；
  - 校验 `vocab_size=262`、`added_token_count=4`、`special_added_count=2`、4 个 added token、15 个 golden case 与 10 个 decode case，全部零 mismatch；不依赖模型制品，CI 始终可复算。
- 真实 tokenizer 制品在本地存在时，checker 还会读取其字节/SHA 并完整重算真实 tokenizer parity；制品缺失（如干净 CI checkout 未下载模型）时，checker 仍校验冻结报告里真实 tokenizer 的预期结果与源 SHA 绑定，并始终运行合成 tokenizer、预处理与全部夹具字节/SHA 门禁。

### 3. 预处理细节 parity 契约

`EvaluatePreprocess` 统一复算 64 个 case，并按确定性行格式（`id|shape/geometry|sha`）计算每组 `digest_sha256`：

| 组别 | case 数 | 复算内容 |
| --- | --- | --- |
| M1 legacy process | 10 | 384×384 附近 10 张 M1 夹具图，legacy 配置 `65536/16777216`，校验 grid、图像尺寸、visual token 数、pixel shape 与 `pixel_values_sha256` |
| M1 manifest process | 10 | 同 10 张图，默认配置 `16384/2073600`（校验与 manifest prompt fixture 声明一致），校验同上 |
| Pillow-BICUBIC resize | 14 | `imageproc.ResizeBicubic`，校验目标尺寸、RGB 字节数与 `rgb_sha256` |
| smart_resize golden + edges | 14 + 9 = 23 | 14 个 golden（含错误 case）+ 新增 9 个边界：aspect ratio 200 精确通过、>200 宽/高拒绝、0 高度/负宽度拒绝、1×1 min_pixels 夹取到 128×128、4000×4000 max_pixels 夹取到 1440×1440、112×112 round-to-even 到 128×128、128×128 min_pixels 精确 no-op |
| CNN | 7 | 6 张 M1 图 + 1 个官方梯度合成图 case，校验 `Size`、CHW shape、float32 数量、有限 `[0,1]` 范围与 `sha256_float32_chw`；另对 320×192 官方梯度图校验 `official_contract_sha256=81aa4b36…4864` |

- 既有 M1 图像由 `tools/vlm_m1/fixtures/images/*.png` 提供，相关图像 SHA 由 `m1_golden.json` / `m1_manifest_prompt_fixture.json` 声明，工具不修改这些既有夹具。
- `imageproc_golden.json` 的 resize/CNN 图像路径与夹具内容不改；新增边界夹具仅约束 `imageproc.SmartResize` 公开错误与取整语义。

### 4. CLI、CI 与文件

- `tools/vlm_m64/vlmcontract`：`-repo-root PATH [-tokenizer PATH] -out PATH`，写出冻结报告并打印各计数与 `report_sha256`。
- `tools/vlm_m64/contractcheck`：`-repo-root PATH`（默认 `.`），纯 Go 校验器，失败前缀 `vlm64contractcheck:`。
- `.github/workflows/ci.yml` 在 Phase 63 `realprotocheck` 步骤之后、ORT multi-DLL compatibility matrix 之前新增步骤：
  `go run ./tools/vlm_m64/contractcheck -repo-root .`。
- 新增冻结报告：`tools/vlm_m64/out/vlm_contract_parity.json`，`3,446 B / SHA-256 7f3b98bf4ae0b68d34e30afbfe60ea1118961f0cc61fa0bc44189b0be00fc7a9`，`generated_at=2027-01-02T12:39:39Z`。
- 新增测试：`internal/parity/parity_test.go`、`vlmcontract/main_test.go`、`contractcheck/main_test.go`（含冻结文件追加/等长篡改、报告语义 mutation、尾随/未知字段拒绝与 CLI 退出码 0/1/2）。

### 5. 冻结值

| 指标 | 结果 |
| --- | --- |
| 真实 tokenizer | vocab 151643、base_vocab_max_id 151642、added 1036（special 8）、added_failures 0、golden 69、fuzz 1500/seed 20261222、mismatches 0 |
| 合成 tokenizer | vocab 262、added 4（special 2）、golden 15、decode 10、mismatches 0 |
| M1 legacy process | 10/10，digest `f5989d0c…e2a` |
| M1 manifest process | 10/10，digest `c5b761c4…35c9` |
| BICUBIC resize | 14/14，digest `7c29f94b…567a` |
| smart_resize | golden 14 + edges 9 = 23/23，digest `e72be91c…c763` |
| CNN | 7/7，digest `b150b0ff…dbd7`；官方梯度契约 `81aa4b36…4864` |
| 预处理合计 | 64 case 全通过 |

### 6. 不修改范围

- 不修改 `vision/vlm/**` 生产代码（含 tokenizer/imageproc）、`vision/wevisone/**`、`vision/qwen3vl/**`、`vision/vlm/eval`、`ort/**`、`models/**`、2B/4B manifest、tokenizer 制品、M1/M6 golden、阈值、Phase 1–63 冻结报告与夹具。
- 复制的 3 个夹具与新建的 `preprocess_edges.json` 仅新增于 `tools/vlm_m64/fixtures/`，原路径文件保持原样；`vision/vlm/tokenizer` 与 `vision/vlm/imageproc` 既有单测不改。
- 不重跑 GPU/ORT，不修改 `tools/vlm_m5`/`m6` 源清单与 `02_hash_sources.py`。

## 后果

### 正面

- 设计 §5.1.1 的真实/合成 tokenizer parity 与 §5.1.2 的预处理细节首次统一进入仓库内纯 Go 冻结报告与 CI 门禁，覆盖 1036 added tokens、69 golden、1500 fuzz、15 synthetic golden、10 decode、64 个预处理 case。
- 仓库外/被忽略的夹具被冻结复制入仓，CI 与本地结果一致；报告含 9 个输入的 path/bytes/sha256 provenance，checker 字节/SHA + 语义双重复算。
- 新增 `smart_resize` 边界夹具补齐 aspect ratio 200、非法尺寸与 min/max pixels/round-to-even 的错误与取整证据。

### 限制与未决

- 真实 11.6 MB `tokenizer.json` 制品不入库；干净 CI 环境若没有该制品，只做冻结真实结果校验与合成 tokenizer 复算，不能完整重跑 1036 added token / fuzz parity；本地或带模型制品的 CI 会完整重算。
- 仍未实现 runtime 契约纯 Go 门禁（`ExecutionInfo`/`EPAssignmentStats` 严格 EP、MaskProvider 组合、`runtime_compat` 版本范围/文件 hash 拒绝）、OCR polygon/阅读顺序/文本行级匹配与中文分词口径，以及真实人工标注评测集；4B 权重/量化签署、contract v4 采纳、跨平台与 `-race` 仍受限。
- 预处理门禁验证的是 Go `imageproc` 与冻结 goldens/误差语义的契约，不替代真实数据评测或 GPU 端到端推理 SLA。
- 本机无 gcc，`go test -race` 仍 NOT RUN；全仓 `go test ./...` 单次仍可能超过 600 s，本阶段以 scoped 测试 + 全量 build/vet/lint 收尾。
