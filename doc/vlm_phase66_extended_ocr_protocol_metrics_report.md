# Phase 66：扩展 OCR 协议指标与纯 Go 冻结门禁报告

- 日期：2027-01-02
- 对应 ADR：`doc/adr/0067-phase66-extended-ocr-protocol-metrics-gate.md`
- 对应设计：`doc/vlm_inference_design.md` §5、§6
- 生产代码改动：新增 `vision/protocoleval/ocr_extended.go` 与 `ocr_extended_test.go`；未修改 `vision/protocoleval` 既有文件、`vision/vlm/**`、`vision/wevisone/**`、`vision/qwen3vl/**`、`vision/vlm/eval`、`ort/**`、`models/**`、manifest、tokenizer、M1/M6 golden、历史冻结报告/夹具
- 新增工具：`tools/vlm_m66/{fixtures,ocrproto,ocrprotocheck,out}`

## 1. 背景与目标

Phase 62/63 的 OCR 指标只覆盖文本 Exact/CER、rune 词级 WER 与轴对齐框 IoU；缺少设计 §5/§6 所需的旋转文本框 polygon IoU、阅读顺序、文本行级匹配和可配置中文分词口径。Phase 65 报告将候选 E（OCR 指标再扩展）列为下一阶段待办，并要求扩展 `vision/protocoleval` 时以新 ADR 记录边界。

本阶段以独立文件 `ocr_extended.go` 实现扩展 API，保持既有 `Evaluate` 与 Phase 62/63 冻结资产不变，并新增 5 个合成几何 case、单 runner、单 checker 与纯 Go CI 门禁。

## 2. 实现内容

### 2.1 扩展库 `vision/protocoleval/ocr_extended.go`

- **配置**：`DefaultOCRExtendedConfig()` = polygon IoU `[0.5, 0.75]`、line 匹配 IoU `0.5`、`word_modes=["rune","cjk_bigram","cjk_word"]`；阈值必须 `(0,1]` 且 polygon 严格递增，模式不得为空/重复/未知，全部 fail closed。
- **输入校验**：case 非空/ID 唯一/图像尺寸正/GT 非空/`pred_regions` 与 `response` 互斥；region 行号 `>=1`；凸多边形 `>=3` 点、坐标 `0..1` 非 NaN/Inf、面积非零；预测可由显式 `pred_regions` 或 `<box>` 响应经 `wevisone.ParseTaskItems` 解析（行号按响应顺序）。
- **指标**：
  - 凸多边形 IoU（Sutherland–Hodgman 裁剪）与 bbox IoU 基线，阈值匹配采用确定性贪心（IoU 降序、GT/Pred 索引升序，`1e-9` 浮点容差）；
  - 阅读顺序：`order_exact` 要求匹配数等于 GT 与预测总数且无反转，并输出反转数、成对正确率与行级顺序；
  - 文本行级匹配：按 `Line` 合并 region（bbox 并集、文本空格连接），行级 Exact/CER/WER、P/R/F1、matched 均值 CER/WER、document CER/WER；
  - 三种分词模式：`rune`（沿用 Phase 63）、`cjk_bigram`（重叠双字/单字兜底）、`cjk_word`（连续 CJK 整串）；CJK 覆盖 Han/Hiragana/Katakana/Hangul，非 CJK 连续字母/数字/mark/下划线；
  - 词模式聚合：逐 case WER 均值、micro WER、总编辑距离与总词数。
- **单测** `ocr_extended_test.go`：模式分词/词级 WER、polygon IoU 已知面积（含菱形/方形 0.5 边界）、4-case 多边形与顺序评测、多 region 同行合并、12 项非法输入 mutation、顺序反转统计。

### 2.2 冻结夹具与报告

夹具 `tools/vlm_m66/fixtures/ocr_extended_cases.json`（LF，schema `m66-vlm-ocr-extended-cases-v1`）：

- **6,296 B / SHA-256 `1eba7ace9ba8fde16c3d92d0eba68c988d64502154b54ee56e3ceed96769e32f`**；
- 5 case：`ocr_chinese_three_lines_ordered`、`ocr_chinese_three_lines_swapped`、`ocr_chinese_missing_line_typo`、`ocr_rotated_diamond_exact`、`ocr_rotated_diamond_half_box`；
- 其中 3 个中文行 case 使用 `<ref>...</ref><box>...</box>` 响应，2 个旋转 case 使用显式 `pred_regions`。

报告 `tools/vlm_m66/out/ocr_extended_metrics.json`（LF，schema `m66-vlm-ocr-extended-metrics-v1`，tool `tools/vlm_m66/ocrproto`，由 runner 直接写出，未手改）：

- **20,967 B / SHA-256 `23755c64858a7c249eceaf34618689dfdea6fa3c84c1fdb7df16d1963dd9aa0f`**；
- `generated_at=2027-01-02T16:02:03Z`；含 fixture 路径与 SHA、完整 config/summary/cases。

复算事实：

| 指标 | 结果 |
| --- | --- |
| cases / GT regions / pred regions | 5 / 11 / 10 |
| polygon@0.5 TP/FP/FN, F1, meanIoU | 10/0/1, 0.952381, 0.95 |
| polygon@0.75 TP/FP/FN, F1, meanIoU | 9/1/2, 0.857143, 1 |
| bbox@0.5 / @0.75 | 均 10/0/1, F1 0.952381, meanIoU 1 |
| reading order | order_exact_cases 3；matched 10；unmatched GT 1；pairwise 5/7=0.714286 |
| line order | line_order_exact_cases 3；line pairwise 5/7=0.714286 |
| 行级 | GT 11 / pred 10；matched 10；exact 9；P/R/F1 1/0.909091/0.952381；matched mean CER/WER 1/60；document CER/WER 0.1 |
| 文本 | exact 3/5=0.6；mean CER 0.2 |
| `rune` word | exact 3/5；edit 13；GT words 50；micro WER 0.26；mean WER 13/70 |
| `cjk_bigram` word | exact 3/5；edit 11；GT words 39；micro WER 0.282051；mean WER 0.2 |
| `cjk_word` word | exact 3/5；edit 4；GT words 11；micro WER 0.363636；mean WER 4/15 |

关键差异：

- `ocr_rotated_diamond_half_box`：GT 菱形与预测外接方形在 polygon@0.75 下失配（TP 0/FP 1/FN 1），但 bbox@0.75 仍匹配（TP 1）；polygon@0.5 因交集=菱形/并集=方形，IoU 恰为 0.5，被 `1e-9` 容差正确纳入匹配；
- `ocr_chinese_three_lines_swapped`：行匹配仍 3/3 且 CER=0，但 reading order/line order 均 `order_exact=false`、反转 2、pairwise 1/3，文本 CER=0.625；
- `ocr_chinese_missing_line_typo`：matched 2、unmatched GT 1、行级 exact 1、matched mean CER 1/60（仅首行 1 字替换）、document CER/WER 0.1（未匹配行以空预测计入）。

### 2.3 runner、checker、CI

- `tools/vlm_m66/ocrproto`：`-fixture PATH -out PATH`；读取上限 4 MiB、严格解码 fixture（schema/非空 cases）；调用 `EvaluateOCRExtended` 写出缩进 JSON（`SetEscapeHTML(false)`）；stdout 输出 `cases=5` 与 fixture SHA；参数错误退出码 2，读取/解码/评测/写入错误退出码 1；单测覆盖报告结构、provenance、非法参数与 fixture 拒绝。
- `tools/vlm_m66/ocrprotocheck`：`-repo-root PATH`（默认 `.`）；硬编码 fixture 与报告字节数/SHA-256（上限 8 MiB）；严格 JSON（`DisallowUnknownFields` + 拒绝尾随）；校验 schema/tool/fixture 路径/fixture SHA/RFC3339；以生产库重算 config/summary/cases 并 `reflect.DeepEqual` 比对；形状校验覆盖 case 顺序/计数、阈值指标、阅读顺序、行级与三模式聚合及逐 case 关键断言；测试覆盖真实冻结证据、等长/追加篡改、12 项报告语义 mutation、fixture mutation、尾随/错误 JSON、薄夹具拒绝与 CLI 退出码 0/1/2。
- `.github/workflows/ci.yml` 在 Phase 65 `runtimecontractcheck` 之后新增 `Validate frozen extended OCR protocol metrics evidence`（`go run ./tools/vlm_m66/ocrprotocheck -repo-root .`）；`.gitignore` 新增 `!tools/vlm_m66/fixtures/`。

## 3. 验证记录

在仓库根执行（详见最终复核输出）：

- `gofmt -l vision/protocoleval tools/vlm_m66`：空；
- `go build ./...`：通过；
- `go vet ./...`：通过；
- `golangci-lint run ./vision/protocoleval/... ./tools/vlm_m66/...` 与全仓 `golangci-lint run`：均为 `0 issues.`；
- `go test -count=1 ./vision/protocoleval ./tools/vlm_m66/...`（及 `CGO_ENABLED=0`）：全部通过；
- `go run ./tools/vlm_m66/ocrprotocheck -repo-root .`：
  `vlm66ocrprotocheck: OK cases=5 regs_gt=11 regs_pred=10 polygon05=10/0/1 polygon075=9/1/2 box05=10/0/1 box075=10/0/1 order_exact=3 line_exact=9 word_modes=3 fixture_sha256=1eba7ace9ba8fde16c3d92d0eba68c988d64502154b54ee56e3ceed96769e32f report_sha256=23755c64858a7c249eceaf34618689dfdea6fa3c84c1fdb7df16d1963dd9aa0f`；
- 非回归：`vlm60configcheck`、`vlm61taskqualitycheck`、`vlm62protoevalcheck`、`vlm63realprotocheck`、`vlm64contractcheck`、`vlm65runtimecontractcheck`、m21/m23/m24 `visionregcheck` 通过；
- `git diff --check`：干净；
- 本机无 gcc：`go test -race` **NOT RUN**（环境限制）；全仓 `go test -count=1 ./...` 单次仍可能超过 600 s，采用 scoped 测试 + 全量 build/vet/lint。

## 4. 未改变项与诚实限制

- 既有 `vision/protocoleval/{types.go,metrics.go,ocr.go,tokens.go,wer.go}` 未改，`Evaluate`/`EvaluateOCR`/`TokenizeOCRWords`/`EvaluateOCRWords` 行为与 Phase 62/63 冻结报告/checker 常量保持不变；`tools/vlm_m62`、`tools/vlm_m63` 未触碰。
- `vision/vlm/**`、`vision/wevisone/**`、`vision/qwen3vl/**`、`vision/vlm/eval`、`ort/**`、`models/**`、tokenizer、2B/4B manifest、M1/M6 golden、阈值与 Phase 1–65 冻结资产未修改；`tools/vlm_m5`/`m6` 源清单未修改（`vision/protocoleval` 不在其覆盖范围）。
- 5 个扩展 case 均为合成夹具；真实 capability 的 4 个 OCR case 仍全对且无旋转多边形 GT，因此本报告不能替代真实人工标注 OCR 数据集与能力签署。
- polygon 仅支持凸多边形；行级匹配依赖 bbox IoU；`<box>` 响应行号按 item 顺序推断；中文分词为确定性启发式，未对齐真实人工分词。
- 未重跑真实模型推理；Phase 62/63 仍保留原先的 rune WER 与轴对齐框指标路径，本阶段只新增独立扩展 API 与门禁。
- 尚未解决：真实评测集与能力签署（候选 F）、4B 权重/量化签署、contract v4 采纳、M0 其余未决项、真实 `ExecutionAuto` 回退证据、跨平台与 CI `-race`。

## 5. 下一阶段仍未完成 / 仍需实现清单

1. **真实 Runtime 行为证据**：`ExecutionAuto` 有/无 CUDA EP 的真实回退与 `FallbackReason` 冻结实验；真实 CUDA mask decoder 的 `MaskProvider`/`MaskCUDAcertified`；CI `-race`（本机无 gcc）。
2. **真实 OCR/协议评测集**：带旋转/倾斜文本框多边形 GT 与人工分词的 OCR 数据集，重跑真实 capability runner 并同步 checker 冻结常量；扩充 polygon/reading-order/行级覆盖与真实负例。
3. **真实评测集与能力签署（候选 F）**：Capability Benchmark（OCR/referring/counting/通用 VQA/边界集/输出协议）与 Detection val602 全量人工标注；2B `vlm.safety`/`count_box` 能力声明；当前 COCO 仅 96 张、capability `count/count_0` 仍失败。
4. **Tokenizer/M0 与制品阻塞**：干净 CI 缺少 11.6 MB 真实 tokenizer 制品；M0 其余未决项（导出工具链环境、动态/零长度 KV、方案 A/B、FP16）；contract v4 仍在仓库外且 `adopted=false`；4B 权重不可下载、量化精度门禁未签署、源权重 `model.safetensors` 缺失；无 ≥16 GiB GPU 复测显存结论。
5. **性能/平台残余**：batching、CUDA Graph、3+ engine、跨平台发布 manifest（当前仅 `windows-x64`）未落地；Phase 45/46 为技术性负结果；Phase 55–59 仅诊断证据；`OnnxConfig`/`UseCuda` 静默 CUDA→CPU 回退与 §9.3/`RequireGPU` 冲突未改。
6. **其它历史证据审计**：剩余尚未纳入纯 Go CI 的历史冻结证据需继续审计接线；mask 门禁仅 6 合成 fixture/8 实例，OpenCV parity 仅 21 case/8 exact，DA3 静态 518×518。
