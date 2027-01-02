# ADR 0063: Phase 62 VLM 协议指标纯 Go 复算库与冻结证据门禁

- 状态：Accepted
- 日期：2027-01-02
- 阶段：Phase 62
- 关联：`doc/vlm_inference_design.md` §5（任务评测指标清单）、§6（评测集与分层验收）、§11（设计 vs 现有代码审查）；ADR 0062；`vision/vlm/eval`；`vision/wevisone/parse.go`、`vision/wevisone/prompts.go`

## 背景

设计文档 §5 已列出 VLM 协议层评测指标：

- `<OBJ>` 预测正确率（应有/不应有、数量一致率）；
- 坐标 token `<0..1000>` 匹配率与框 IoU（0.5 / 0.75）；
- 空预测率 / 误报率；
- 小目标召回率、密集场景（多目标）召回率；
- 按目标数量分层（0 / 1 / 2–5 / >5）；
- OCR（含中文）文本与框指标、计数绝对误差 / 准确率。

但仓库现有实现只有 `vision/vlm/eval` 的 detection（`IOUTh=0.5`）与 mask 指标；协议层的 `<OBJ>`、坐标 token、空预测/误报、小目标/密集分层、计数字段与 OCR 文本指标（CER / 编辑距离）均无统一纯 Go 实现（Phase 61 前 grep 确认 `CER`/`WER`/`CharacterError`/`EditDistance`/`Levenshtein` 在 `vision` 与 `tools/vlm_m27..m61` 中无命中）。

同时，已有解析基础设施 `vision/wevisone`
`ParseTaskItems` / `ParseSegBoxes` / `ResponseSyntaxOK` / `CleanResponse` 与 `encodeBoxTokens` 已冻结并覆盖协议语义；本阶段不应修改 `vision/wevisone` 生产代码，也不应把指标实现绑定到 Python/OpenCV/ORT DLL/GPU。

## 决策

### 1. 新增纯 Go 指标包 `vision/protocoleval`

- 包只依赖 Go 标准库、`golang.org/x/text/unicode/norm`（既有纯 Go 依赖）以及 `vision/wevisone`（解析）和 `vision/vlm/eval`（框匹配 `MatchPairs` / `Pair.IOU`）。
- 不导入 ORT、不依赖 CGO、不读取模型权重或数据集；CI 可直接在任意平台运行。
- `Evaluate(cases []Case, cfg Config) (*Result, error)` 对输入做 fail-closed 校验：
  - 配置：`box_iou_thresholds` 非空、有限、严格递增且在 `(0,1]`；`small_object_area_ratio ∈ (0,1)`；`dense_gt_threshold >= 0`；
  - 用例：非空、ID 非空且唯一、Task 非空、图像尺寸为正、`gt_count >= 0`、`gt_count >= len(gt_boxes)`、归一化 GT box 合法（`0<=x1<x2<=1`、`0<=y1<y2<=1`）、`expected_coordinates ∈ [0,1000]`、`predicted_count/expected_obj_count >= 0`。
- 默认配置 `DefaultConfig()`：IoU 阈值 `[0.5, 0.75]`；小目标阈值 `<= 1%` 图像归一化面积；密集场景 `GTCount > 5`。

### 2. 协议指标口径（明确、可复算）

| 指标 | 口径 |
| --- | --- |
| 响应语法 | `wevisone.ResponseSyntaxOK(response)`；`none`/空响应按既有协议语义 |
| 预测文本/框/点 | `wevisone.ParseTaskItems(response)`（停于 `<|im_end|>`；框为归一化 xyxy，点为归一化 xy） |
| 预测数量 | 默认解析后的 item 数（框 + 点）；可用 `predicted_count` 显式覆盖（自由计数响应） |
| `<OBJ>` 存在/数量 | `CleanResponse` 后大小写不敏感统计字面 `<OBJ>`；`expected_obj_count` 显式给出，否则 `segmentation`/`matting` 派生为 `len(gt_boxes)`，其余任务为 0 |
| 坐标 token | 从 `CleanResponse(response)` 抽取 1–4 位 Unicode Nd 数字的 `<n>`；期望值优先 `expected_coordinates`，否则由 GT 框按 `encodeBoxTokens` 口径（`trunc(v*1000)` 后 clamp 0..1000）派生；按位置逐 token 比较，`total = max(len(expected), len(predicted))`；`total=0` 的 case 不进入汇总分母 |
| 框匹配 | GT/预测归一化框乘以图像宽高后调用 `eval.MatchPairs(..., threshold)`（贪心匹配，沿用现有 `eval` 的 +1 像素 IoU 约定）；分别汇总 0.5/0.75 的 TP/FP/FN、Precision/Recall/F1、匹配框 Mean IoU |
| 空预测/误报 | 仅对 “object task”（排除 `ocr`、`vqa`、`freeform` 纯文本任务）统计：`empty_prediction = pred_count == 0`；`false_alarm = gt_count == 0 && pred_count > 0` |
| 小目标召回 | `object` 任务的 GT 框中归一化面积 `<= small_object_area_ratio` 的子集，在每个 IoU 阈值下计算 matched/GT |
| 密集场景召回 | `object` 任务中 `gt_count > dense_gt_threshold` 的 case 内全部 GT 框，在每个 IoU 阈值下计算 matched/GT |
| 计数分层 | `object` 任务按 `gt_count` 分入 `0` / `1` / `2-5` / `>5`（固定四桶），输出每桶 cases、count exact rate、count MAE、empty rate、bucket0 误报数与框指标；`count_exact_rate` / `count_mae` 在全局与桶内均以 eligible cases 为分母 |
| OCR 文本 | OCR 任务（`ocr` / `ocr_grounding`）：预测文本优先 `predicted_text`，`ocr_grounding` 取解析 item 的 `<ref>` label，普通 `ocr` 取 `CleanResponse(response)`；比较前做 NFC + trim + 内部 Unicode 空白折叠为单个 ASCII 空格（保留大小写和标点）；输出 Exact、rune 级 Levenshtein 编辑距离与 `CER = distance / max(1, |GT runes|)`；汇总 exact rate 与 mean CER |
| OCR 框 | 对 OCR 任务单独汇总 0.5/0.75 的 TP/FP/FN/Precision/Recall/F1/Mean IoU |
| 无数据分母 | 所有 rate 在分母为 0 时返回 0；`coordinate_match_rate` 单 case `total=0` 时为 1.0，但该 case 不进入汇总 |

### 3. 冻结夹具、runner 与证据报告

- `tools/vlm_m62/fixtures/protocol_cases.json`：11 个合成协议 case，覆盖 detection（6）、segmentation（2）、ocr（2）、ocr_grounding（1），显式覆盖：
  - 两框精确匹配、小目标漏检/命中、无目标干净/误报、`<OBJ>` 缺失、6 目标密集场景、中文 OCR 精确/错字、中文 OCR grounding；
  - OBJ 应有/不应有、坐标 token 匹配和缺失、空预测、计数误差、各计数分层、OCR CER 与 OCR 框。
- `tools/vlm_m62/protoeval`：从 fixture 严格解码（`DisallowUnknownFields` + 拒绝尾随 JSON + schema 校验），调用 `protocoleval.Evaluate` 写出报告；冻结报告由 runner 直接生成，禁止手改。
- 冻结报告 `tools/vlm_m62/out/protocol_metrics.json`：
  - fixture：4,940 B / SHA-256 `f7f9d59b23b1ec3de34cdd2036c2a42fbe1b283474fd11276de77ced827ad69d`；
  - report：18,401 B / SHA-256 `e3ae8d0a3bebfce1a7b25291f3022a3dbc8b0920b580fb6a96317b989cbb4d2f`；
  - schema `m62-vlm-protocol-metrics-v1`，tool `tools/vlm_m62/protoeval`，`generated_at=2027-01-02T06:57:28Z`。

### 4. 纯 Go CI 门禁

- `tools/vlm_m62/protoevalcheck`：
  - 冻结文件字节数/SHA 精确守卫（夹具与报告），严格 JSON 解码；
  - 校验 schema/tool/fixture 路径/fixture SHA/RFC3339 时间；
  - 重新调用 `protocoleval.Evaluate(fx.Cases, DefaultConfig())`，逐字段 `reflect.DeepEqual` 比对 `config`、`summary`、`cases`；
  - 校验非空洞覆盖（11 case、4 task、OBJ 应有/不应有、无目标、坐标 token、OCR、小目标、密集、四计数桶）与全部 rate/count 不变量。
- CI 在 Phase 61 后新增：
  `go run ./tools/vlm_m62/protoevalcheck -repo-root .`；
  同时在 VLM 纯 Go 单测列表加入 `./vision/protocoleval`。
- `.gitignore` 仅放开 `!tools/vlm_m62/fixtures/`，避免受既有 `fixtures/` 忽略规则影响。

### 5. 不修改范围

- 不修改 `vision/vlm/**`、`vision/wevisone/**`、`vision/qwen3vl/**`、`vision/vlm/eval`、`ort/**`、`models/**`、tokenizer 文件、2B/4B manifest、M1/M6 golden、任何 Phase 1–61 冻结报告/阈值/源清单。
- 不修改 `.gitattributes`；新增 JSON/Go/Markdown 均以 LF 入库。

## 后果

### 正面

- 协议层指标首次拥有纯 Go、无 ORT/GPU/Python 依赖的单一可复算实现，可直接在 CI 与后续真实评测数据上复用。
- 冻结夹具覆盖设计 §5 的全部指标族（除词级 WER），checker 从原始响应和 GT 复算并拒绝任何报告/夹具漂移。
- 与现有 `vision/wevisone` 解析器、`vision/vlm/eval` 框匹配语义保持一致，不复制第二套协议解析器。

### 限制与未决

- 本阶段冻结证据来自 11 个合成 case，是“指标实现与门禁”证据，不等价于真实人工标注评测集或模型能力签署；真实 COCO val602 全量、VLM Capability Benchmark（OCR/referring/counting/VQA/边界集）仍需补齐标注与运行权重。
- OCR 文本指标已实现 Exact / rune Levenshtein / CER；未实现词级 WER（中文等无空格语言通常以 CER 为主，后续如需要可按分词/空格定义单独增加）。
- `expected_obj_count` 默认仅在 `segmentation`/`matting` 由 GT 框数派生；其它任务如要验证 `<OBJ>` 语义必须显式给出 `expected_obj_count`。
- 坐标 token 采用位置逐一比较，不做集合匹配或框重排；这与“协议逐 token 生成匹配”目标一致，但不等价于框级 F1（框级指标由 `box_metrics` 给出）。
- 小目标阈值基于归一化面积，不按绝对像素面积；密集阈值固定按 `GTCount > 5` 分类，扩展数据规模时需在配置中显式声明。
- 本机无 gcc，`-race` 仍无法执行（NOT RUN）；全仓 `go test ./...` 单次仍超 600 s，日常收尾使用 scoped 测试。
