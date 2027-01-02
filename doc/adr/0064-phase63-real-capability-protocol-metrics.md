# ADR 0064: Phase 63 真实能力响应协议指标复算、词级 WER 与历史 visionregcheck CI 接线

- 状态：Accepted
- 日期：2027-01-02
- 阶段：Phase 63
- 关联：`doc/vlm_inference_design.md` §5（任务评测指标清单）、§6（评测集与分层验收）；ADR 0062、ADR 0063；`vision/protocoleval`；`vision/wevisone`；`tools/vlm_m5/out/m7_capability_envelope.json`；`tools/vlm_m5/capability/fixtures.json`；`tools/vlm_m21/m23/m24/visionregcheck`

## 背景

Phase 62 已落地纯 Go 协议指标库 `vision/protocoleval` 与 11 个合成 case 的冻结门禁，但仍有两个缺口：

1. **未在真实模型响应上复算协议指标**：`tools/vlm_m5/out/m7_capability_envelope.json` 已冻结 WeVisOne-VL-2B 真实 capability 运行（28 case / 27 pass / 1 fail），包含 OCR、referring、counting、protocol 与 boundary 的真实模型 `response` 与 `item_count`，但 Phase 62 的协议指标只在合成夹具上运行，未把真实响应与 `tools/vlm_m5/capability/fixtures.json` 的 GT 绑定复算。
2. **OCR 词级 WER 仍缺失**：Phase 62 只实现 rune 级 CER；且全仓 CI 仍遗漏 `tools/vlm_m21/visionregcheck`、`tools/vlm_m23/visionregcheck`、`tools/vlm_m24/visionregcheck` 三个历史视觉回归门禁（三个 checker 目录均无独立 `out/`，其报告实际位于 `tools/vlm_m5/out/phase2{1,3,4}_vision_regression*.json`）。

本阶段仍遵守“纯 Go、无 CGO/ORT DLL/GPU/Python、不修改 `vision/vlm/**` 生产推理代码、不改已冻结报告/manifest/tokenizer/M1/M6 golden”的边界。

## 决策

### 1. OCR 词级 WER 纳入 `vision/protocoleval`

新增 `vision/protocoleval/wer.go`（不改 Phase 62 既有 `Evaluate` 路径）：

- `TokenizeOCRWords(s)`：先复用 `NormalizeOCRText`（NFC + trim + Unicode 空白折叠为单空格）；随后按确定性规则分词：
  - CJK 字符（`unicode.Han` / `Hiragana` / `Katakana` / `Hangul`）每个 rune 单独成词；
  - 非 CJK 连续字母/数字/`unicode.Mark`/下划线组成一个词；
  - 空白、标点与符号作为分隔符丢弃。
- `EvaluateOCRWords(gtText, predText)`：对词序列做 Levenshtein 编辑距离；`Exact = distance == 0`；`WER = distance / max(1, |GT words|)`；输出 `edit_distance`、`gt_word_count`、`pred_word_count`。
- `OCRTextForCase(c Case)`：复用 `Evaluate` 的 OCR 预测文本提取语义（`ocr`/`ocr_grounding` 优先解析 `<ref>` label，否则 `CleanResponse`），保证文本指标口径一致。

### 2. 真实 capability 响应协议指标复算

新增：

- `tools/vlm_m63/fixtures/real_capability_gt.json`（3,466 B / SHA-256 `d87f862705070d3e63275bbbb8702898963aa08bff7efb8f9dcb1ade01b38c45`）：
  - 显式列出 17 个真实 envelope case 与 GT 来源：OCR 4、referring 5、counting 5、protocol detection/segmentation 各 1、boundary blank 1；
  - OCR/referring/counting/boundary 的 GT 从冻结 fixture manifest 解析（不复制/重写 GT 文本与框）；
  - `protocol/detection_native` 与 `protocol/segmentation_obj` 绑定 `tools/vlm_m1/01_prepare_fixtures.py` 的 384×384 单目标矩形 `(96,120,286,274)`；
  - 显式 note 记录：counting fixture 只提供标量 count、无逐目标框，故其预测框会作为 FP 进入全局 `box_metrics`；`count/count_3` 响应带尾随 `Total number: 2.` 使 `ResponseSyntaxOK=false`，但解析出的 item 数为 3。
- `tools/vlm_m63/internal/realcap`：runner 与 checker 共用纯 Go 构造/复算包：
  - GT JSON 严格解码（`DisallowUnknownFields` + 拒绝尾随 + schema/重复 ID 校验）；
  - 校验 envelope/fixtures 原始字节 SHA 与 GT 声明值一致；
  - 校验 envelope `envelope_version=vlm-eval-report-v1`、`schema_version=m5-capability-v1`、`tool=tools/vlm_m5/capability`、2B manifest SHA `671924b9…5188`；
  - 解析 fixture 像素框并归一化（fail-closed 校验 finite/范围/宽高）；
  - 调用 `protocoleval.Evaluate(cases, DefaultConfig())` 复算协议指标；
  - 校验每个 case 解析出的 `pred_count` 与冻结 envelope 的 `item_count` 一致（防止解析器/响应漂移）；
  - 对 4 个 OCR case 追加 `word_metrics`（`ocr_word_cases`、`ocr_word_exact_rate`、`ocr_word_mean_wer` 与逐 case 明细）。
- `tools/vlm_m63/realproto`：CLI 参数 `-envelope`、`-fixtures`、`-gt`、`-out`，由 runner 直接写出冻结报告（禁止手改），报告 schema `m63-vlm-real-capability-protocol-metrics-v1`、tool `tools/vlm_m63/realproto`；包含源路径/SHA、`generated_at`、`config`、`summary`、`cases`、`word_metrics`；严格检查源输入并写出 SHA。
- `tools/vlm_m63/realprotocheck`：纯 Go CI 门禁：
  - 冻结字节/SHA 守卫四个文件：envelope `38,826 B / 1da9c8fd…f403`、fixtures `3,384 B / 48843e4e…db2a`、GT `3,466 B / d87f8627…b45c`、report `26,981 B / 12a89d35…c318`；
  - 严格解码报告，校验 schema/tool/源路径/SHA/RFC3339；
  - 调用 `realcap.Evaluate` 重算并逐字段 `reflect.DeepEqual` 比对 `config`/`summary`/`cases`/`word_metrics`；
  - 校验非空洞覆盖与不变量：17 case、5 类 task 计数、OCR 4/word 4、count 13、object 13、no-target 2/false alarm 1、coordinate cases 16 / matches 6 / total 144、syntax 12/17、count exact 10/13 / MAE 3/13、box TP11/FP25/FN0、OCR box TP4、四计数桶与 OCR word 明细逐项为 0 编辑距离。

### 3. 冻结值（真实能力响应复算结果）

冻结报告 `tools/vlm_m63/out/real_capability_protocol_metrics.json`：`26,981 B / SHA-256 12a89d35fab7c3ca5ac3c814a6913e77421a39476bee54cd57dd53416c0cd318`，`generated_at=2027-01-02T11:07:09Z`。

| 指标 | 结果 |
| --- | --- |
| 用例 / task | 17 case；`counting 5 / detection 2 / ocr 4 / referring 5 / segmentation 1` |
| 响应语法 | `syntax_ok_rate = 12/17 = 0.705882`（5 个 counting 响应均带尾随 `Total number` 文本；`count_0` 另因预测 1 框失败） |
| 空预测 / 无目标 | object cases 13；empty prediction `1/13 = 0.076923`；no-target 2、false alarms 1、rate `0.5` |
| `<OBJ>` | OBJ count exact `16/17 = 0.941176`（唯一失败 `protocol/segmentation_obj` 期望 1 预测 2）；presence accuracy `1` |
| 坐标 token | coordinate cases 16；matches `6/144 = 0.041667` |
| 计数 | count cases 13；exact `10/13 = 0.769231`；MAE `3/13 = 0.230769`；桶 `0`(2 case, exact 0.5, MAE 0.5) / `1`(8, 0.75, 0.25) / `2-5`(1, 1, 0) / `>5`(2, 1, 0) |
| 框 IoU 0.5 / 0.75 | 两阈值相同：TP 11、FP 25、FN 0；P `0.305556`、R `1`、F1 `0.468085`、Mean IoU `0.939967` |
| OCR 文本 | OCR 4 case；exact rate `1`；mean CER `0`；word cases 4；word exact rate `1`；mean WER `0`；逐 case 词数 6/6/6/4 |
| OCR 框 | 两阈值相同：TP 4、FP 0、FN 0；P/R/F1 `1`、Mean IoU `0.872712` |
| 小目标 / 密集召回 | 真实 17-case 子集 GT 中无小目标（面积 ≤1%）且无 `GTCount > 5` 且带 GT 框的 case，故两个分层 recalled GT 均为 0（未由真实子集验证，仅由 Phase 62 合成夹具覆盖） |

### 4. 历史 `visionregcheck` 接入 CI（关闭最后缺口）

在 `.github/workflows/ci.yml` Phase 62 步骤后新增：

- `Validate frozen vision regression reports`：
  - `go run ./tools/vlm_m21/visionregcheck tools/vlm_m5/out/phase21_vision_regression.json`（11 case）
  - `go run ./tools/vlm_m23/visionregcheck tools/vlm_m5/out/phase23_vision_regression.json tools/vlm_m5/out/phase23_vision_regression_pre.json`（8 + 8 case）
  - `go run ./tools/vlm_m24/visionregcheck tools/vlm_m5/out/phase24_vision_regression.json`（5 case）
- `Validate frozen real capability protocol metrics evidence`：
  `go run ./tools/vlm_m63/realprotocheck -repo-root .`

`.gitignore` 仅新增 `!tools/vlm_m63/fixtures/`；新增文件均为 LF；`.gitattributes` 未改。

### 5. 不修改范围

- 不修改 `vision/vlm/**` 生产代码、`vision/wevisone/**`、`vision/qwen3vl/**`、`vision/vlm/eval`、`ort/**`、`models/**`、tokenizer、2B/4B manifest、M1/M6 golden、阈值、任何 Phase 1–62 冻结报告/夹具/源清单。
- 不修改 Phase 62 冻结 `protocol_metrics.json` 与 `tools/vlm_m62`；`vision/protocoleval` 既有函数行为不变，仅新增 `wer.go`/`wer_test.go`。

## 后果

### 正面

- 协议指标首次在**真实 WeVisOne-VL-2B 模型响应**上复算并有冻结报告/CI 门禁，不再只依赖合成夹具。
- 补齐 OCR 词级 WER（含中文逐字分词），并使 runner/checker 共享同一纯 Go 构造器，避免双份逻辑漂移。
- 关闭此前 CI 唯一未接线的 checker 缺口：`vlm_m21/m23/m24 visionregcheck` 全部纳入 CI。

### 限制与未决

- 真实证据仍只覆盖 28 个 capability case 中的 17 个，且 GT 来自合成 fixture manifest / m1 几何，不是人工标注真实评测集；`boundary` 其余 6 个与 `vqa`/protocol checks 等未纳入协议复算。
- counting fixture 只有标量 count、没有逐目标框；其预测框按协议库统一规则计为 FP，因此全局 box Precision/F1 不代表纯定位质量；小目标/密集分层在该真实子集中没有 GT 覆盖。
- OCR 词级 WER 的分词是确定性启发式（中文逐字、拉丁连续词），不是中文词库/官方分词标准；4 个真实 OCR case 均为精确匹配，故 mean WER=0，尚未有真实错误文本的 WER 非零证据。
- `count/count_3` 的 `Total number: 2.` 与解析框数 3 不一致仍按解析框计数，未“修绿”语法口径（沿用 Phase 61/62 诚实语义）。
- 2B `vlm.safety`、`count_box`、真实人工标注数据集、4B 权重/量化签署、contract v4 采纳、跨平台与 `-race` 等仍在后续阶段；全仓 `go test ./...` 单次仍 >600 s，本机无 gcc 使 `-race` 仍 NOT RUN。
