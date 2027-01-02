# ADR 0067: Phase 66 扩展 OCR 协议指标与纯 Go 冻结门禁

- 状态：Accepted
- 日期：2027-01-02
- 阶段：Phase 66
- 关联：`doc/vlm_inference_design.md` §5、§6；ADR 0063、ADR 0064、ADR 0065、ADR 0066；`vision/protocoleval`；`wevisone.ParseTaskItems`；`tools/vlm_m66`

## 背景

Phase 62 在 `vision/protocoleval` 中实现了协议指标复算库，Phase 63 在其上增加 OCR 词级 WER，并保留 Phase 62 的 `Evaluate` 与 `protocol_metrics.json` 冻结常量不变。当时的 OCR 指标仍只有：

- 文本 Exact、rune 级编辑距离与 CER；
- 词级 WER（`TokenizeOCRWords`：CJK 逐字 + 非 CJK 连续词）；
- 轴对齐框 IoU（0.5/0.75）匹配，预测框来自响应或 `<box>` 坐标解析。

这不足以表达设计 §5/§6 中 OCR 场景的几个关键问题：

1. 旋转或倾斜文本框需要**多边形 IoU**，而不是轴对齐包围盒近似；
2. 需要**阅读顺序**指标（匹配区域的顺序反转、成对正确率，以及文本行级顺序）；
3. 需要**文本行级匹配**（按行归属合并 region，行级 CER/WER、精确率/召回率/F1，以及文档级 CER/WER）；
4. 中文分词口径存在多种合理选择，不能把“逐字”当作唯一事实，需要可配置且确定性的 `rune` / `cjk_bigram` / `cjk_word` 三种口径并显式报告差异。

Phase 65 报告已将“OCR 指标再扩展（候选 E）”列为后续待办；ADR 0066 也明确若后续扩展 `vision/protocoleval` 需以新 ADR 说明边界。本阶段新增 `ocr_extended.go` 与独立 runner/checker，并保持 Phase 62/63 既有代码与冻结报告零改动。

## 决策

### 1. 独立扩展 API，不改变既有评测路径

新增 `vision/protocoleval/ocr_extended.go`（及 `ocr_extended_test.go`），不修改 `metrics.go`、`ocr.go`、`wer.go`、`types.go` 的既有行为：

- 既有 `Evaluate`、`EvaluateOCR`、`TokenizeOCRWords`、`EvaluateOCRWords`、`OCRTextForCase` 及其返回结构与错误语义保持不变；
- Phase 62/63 冻结报告、夹具、checker 常量与 `tools/vlm_m62`/`tools/vlm_m63` 不修改；
- 扩展 API 独立入口为 `EvaluateOCRExtended(cases, cfg)`，输入 `[]OCRGeometryCase`，输出 `*OCRExtendedResult`。

`vision/protocoleval` 仍为纯 Go、零 CGO、无 ORT/Python/GPU/网络依赖；不修改 `vision/wevisone` 生产代码，复用其 `ParseTaskItems` 解析 `<box>` 响应。

### 2. 扩展配置与 fail-closed 校验

`DefaultOCRExtendedConfig()`：

- `polygon_iou_thresholds = [0.5, 0.75]`；
- `line_match_iou_threshold = 0.5`；
- `word_modes = ["rune", "cjk_bigram", "cjk_word"]`。

校验规则（失败即返回 `protocoleval:` 前缀错误）：

- polygon 阈值非空、每个在 `(0,1]`、严格递增；
- line 阈值在 `(0,1]`；
- word modes 非空、无重复、必须是已知三模式之一；
- cases 非空、ID 非空且唯一、图像宽高为正、GT regions 非空、`pred_regions` 与 `response` 不得同时设置；
- region 文本允许为空但行号必须 `>=1`；多边形点数 `>=3`、坐标在 `0..1` 且非 NaN/Inf、面积非零、必须凸（凹多边形拒绝）。

### 3. 指标语义

- **多边形 IoU**：对凸多边形做 Sutherland–Hodgman 裁剪求交，`IoU = intersection / union`；匹配采用确定性 1-1 贪心：候选按 IoU 降序、并列按 GT 索引/预测索引升序，阈值比较带 `1e-9` 浮点容差；每个阈值独立输出 TP/FP/FN、Precision/Recall/F1 与平均 IoU。
- **bbox 基线**：对同一区域集合用轴对齐包围盒 IoU 做同样的阈值匹配，便于与多边形结果对照。
- **阅读顺序**：以最低 polygon 阈值产生的匹配对为序列，统计匹配数、未匹配 GT/预测数、顺序精确性（匹配数等于 GT 与预测总数且无反转）、反转数、成对正确数与准确率；行级顺序使用匹配文本行的行号序列做同样统计。
- **文本行级匹配**：按 `Line` 分组，Box 取 region 并集，Text 用空格连接；GT 行与预测行按 bbox IoU + `line_match_iou_threshold` 贪心匹配置信；输出行级 Exact/CER/WER、匹配行均值 CER/WER、行级 Precision/Recall/F1；未匹配 GT 行以空预测计入文档级 CER/WER（匹配行的 CER/WER 均值仅统计已匹配行）。
- **中文分词三模式**：
  - `rune`：沿用 Phase 63 `TokenizeOCRWords` 语义，CJK 逐字；
  - `cjk_bigram`：连续 CJK 串取相邻双字（单字兜底）；
  - `cjk_word`：连续 CJK 整串作为一个词；
  - CJK 判定覆盖 Han / Hiragana / Katakana / Hangul；非 CJK 为连续字母/数字/mark/下划线；空白与标点分隔；未知模式 fail closed。
- **word 聚合**：逐 case WER 的算术均值、micro WER（总编辑距离 / max(1, 总 GT 词数)）、总编辑距离与 GT/预测词数均显式输出。

### 4. 冻结夹具与报告

新增 `tools/vlm_m66/fixtures/ocr_extended_cases.json`（LF），schema `m66-vlm-ocr-extended-cases-v1`，**6,296 B / SHA-256 `1eba7ace9ba8fde16c3d92d0eba68c988d64502154b54ee56e3ceed96769e32f`**。共 5 个 case：

| case | 覆盖点 |
| --- | --- |
| `ocr_chinese_three_lines_ordered` | 3 行中文、3 个 `<box>` 响应、顺序正确 |
| `ocr_chinese_three_lines_swapped` | 同 3 行但预测顺序反转，阅读顺序/行顺序/文本 CER 退化 |
| `ocr_chinese_missing_line_typo` | 缺 1 行且首行 1 字替换，覆盖未匹配 GT 行与文档级 CER/WER |
| `ocr_rotated_diamond_exact` | GT/预测均为旋转菱形多边形，polygon 与 bbox 均 IoU=1 |
| `ocr_rotated_diamond_half_box` | GT 为菱形、预测为其外接方形，polygon@0.75 失配而 bbox 基线仍匹配 |

新增 `tools/vlm_m66/ocrproto` runner，直接写出 `tools/vlm_m66/out/ocr_extended_metrics.json`（LF），schema `m66-vlm-ocr-extended-metrics-v1`、tool `tools/vlm_m66/ocrproto`，**20,967 B / SHA-256 `23755c64858a7c249eceaf34618689dfdea6fa3c84c1fdb7df16d1963dd9aa0f`**，`generated_at=2027-01-02T16:02:03Z`；报告记录 fixture 路径、字节 SHA 与完整 config/summary/cases。

复算事实：

- 5 case；GT region/行 11、预测 region/行 10；
- polygon@0.5 TP/FP/FN `10/0/1`、F1 `0.952381`、mean IoU `0.95`；polygon@0.75 `9/1/2`、F1 `0.857143`、mean IoU `1`；
- bbox@0.5 与 @0.75 均 `10/0/1`、F1 `0.952381`、mean IoU `1`；
- reading order：`order_exact_cases=3`、matched regions 10、unmatched GT 1、pairwise `5/7=0.714286`；line order 同为 `3` 个精确 case、`5/7`；
- 行级：GT 11 / pred 10、matched 10、exact 9、P/R/F1 `1/0.909091/0.952381`、matched mean CER/WER `1/60`、document CER/WER `0.1`；
- 文本：exact `3/5=0.6`、mean CER `0.2`；三模式 WER 差异：`rune` micro `13/50=0.26`、`cjk_bigram` `11/39=0.282051`、`cjk_word` `4/11=0.363636`。

### 5. checker、CI 与边界

- `tools/vlm_m66/ocrprotocheck`（fatal 前缀 `vlm66ocrprotocheck:`）：纯 Go；硬编码 fixture 与报告的文件字节数/SHA-256 先行守卫（上限 8 MiB）；严格 JSON 解码（`DisallowUnknownFields` + 拒绝尾随）；校验 schema/tool/fixture 路径/fixture SHA/RFC3339；用生产库 `EvaluateOCRExtended` + `DefaultOCRExtendedConfig` 重算并 `reflect.DeepEqual` 逐字段比对 config/summary/cases；再校验非空洞覆盖形状（case ID/顺序、阈值计数、reading order、行级与三模式聚合、逐 case 关键断言）。
- `.github/workflows/ci.yml` 在 Phase 65 `runtimecontractcheck` 之后新增 `go run ./tools/vlm_m66/ocrprotocheck -repo-root .`；`.gitignore` 仅新增 `!tools/vlm_m66/fixtures/`。
- 不修改 `vision/vlm/**`、`vision/wevisone/**`、`vision/qwen3vl/**`、`vision/vlm/eval`、`ort/**`、`models/**`、2B/4B manifest、tokenizer、M1/M6 golden、阈值、Phase 1–65 冻结报告/夹具；`tools/vlm_m5`/`m6` 源清单不覆盖 `vision/protocoleval`，本阶段未修改其文件与清单。

## 后果

### 正面

- OCR 指标从“文本 + 轴对齐框”扩展为 polygon IoU、bbox 基线、阅读顺序、文本行级匹配与三口径中文分词，并形成可离线复算的单一冻结报告与 CI 门禁；
- 旋转菱形案例明确展示 polygon IoU 与 bbox 基线的差异：bbox@0.75 仍 TP，而 polygon@0.75 正确暴露 FP/FN；
- 三模式 WER 差异在合成案例上被显式冻结，避免用单一中文分词口径掩盖评测敏感性；
- 独立文件实现使 Phase 62/63 既有 `Evaluate`、冻结报告与 checker 常量完全不受影响。

### 限制与未决

- 5 个 case 均为合成几何/文本夹具；真实 4 个 OCR capability case 仍全对且无旋转 GT，不能替代真实人工标注 OCR 数据集与能力签署；
- polygon 仅支持凸多边形，凹形/多部件文本行需待后续；行级匹配复用 bbox IoU，尚未做行间多对多或分割 IoU；
- `response` 的行归属依赖响应 item 顺序，不解析额外行号标注；
- 中文三模式仍为确定性启发式，不是词典/模型分词，也未与真实人工分词标注对齐；
- 未重跑真实 capability runner，也未改变 Phase 62/63 的 rune 级 WER/框指标；
- 真实评测集与能力签署（候选 F）、4B 权重/量化签署、contract v4 采纳、M0 其余未决项、真实 `ExecutionAuto` 回退证据、跨平台与 CI `-race` 仍待后续阶段。
