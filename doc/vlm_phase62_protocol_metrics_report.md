# Phase 62：VLM 协议指标纯 Go 复算库与冻结证据门禁报告

- 日期：2027-01-02
- 对应 ADR：`doc/adr/0063-phase62-vlm-protocol-metrics.md`
- 对应设计：`doc/vlm_inference_design.md` §5（评测指标清单）、§6（评测集与分层验收）、§11（设计 vs 现有代码审查）
- 生产代码改动：**无**（未修改 `vision/vlm/**`、`vision/wevisone/**`、`vision/qwen3vl/**`、`vision/vlm/eval`、`ort/**`、`models/**`、tokenizer、manifest、golden、历史冻结报告）
- 新增生产库：`vision/protocoleval`（纯 Go，无 CGO/ORT/GPU/Python 依赖）
- 新增工具：`tools/vlm_m62/{protoeval,protoevalcheck,fixtures,out}`

## 1. 背景与目标

Phase 61 前，设计 §5 的协议指标清单中：

- 已有：`vision/vlm/eval` 的 detection（IoU 0.5）与 mask 指标；`vision/wevisone` 的协议解析器（`ParseTaskItems`/`ParseSegBoxes`/`ResponseSyntaxOK`/`CleanResponse`）。
- 缺失：`<OBJ>` 存在/数量正确率、坐标 token `<0..1000>` 匹配率、空预测率/无目标误报率、小目标召回率、密集场景召回率、按目标数量分层（0/1/2–5/>5）、计数绝对误差/准确率、OCR 文本 CER/编辑距离与 OCR 框指标。此前全仓搜索确认 `CER/WER/CharacterError/EditDistance/Levenshtein` 无命中。

Phase 62 目标：

1. 用纯 Go 实现上述协议指标，复用既有 `vision/wevisone` 解析语义和 `vision/vlm/eval` 框匹配语义，不复制第二套解析器、不引入 Python/ORT/GPU 依赖。
2. 建立可复现的合成协议夹具、冻结报告与纯 Go CI 门禁，证明指标实现与冻结证据一致、不可静默漂移。
3. 明确口径、限制与下一阶段仍未完成的协议/评测任务。

## 2. 实现内容

### 2.1 `vision/protocoleval` 包

文件：

- `types.go`：`Config`、`GTBox`、`Case`、`Result`、`Summary`、`CaseResult`、`BoxThresholdResult`、`RecallMetric`、`CountBucket`、`OCRResult`。
- `metrics.go`：`Evaluate(cases, cfg)`、配置/用例校验、框匹配聚合、OBJ/坐标/计数/分层/OCR 汇总。
- `ocr.go`：`NormalizeOCRText`、`EvaluateOCR`（rune 级 Levenshtein 与 CER）。
- `tokens.go`：Unicode Nd 坐标 token 抽取（`ExtractCoordinateTokens`）、大小写不敏感 `<OBJ>` 计数（`CountOBJTokens`）、按 `encodeBoxTokens` 口径派生坐标、位置匹配。
- `metrics_test.go`：核心指标、密集/小目标召回、校验失败、OCR/令牌 helper 测试。

默认配置：

```go
Config{
    BoxIoUThresholds:     []float64{0.5, 0.75},
    SmallObjectAreaRatio: 0.01,
    DenseGTThreshold:     5,
}
```

主要 API：

```go
result, err := protocoleval.Evaluate(cases, protocoleval.DefaultConfig())
ocr := protocoleval.EvaluateOCR("你好，世界！", "你好，世") // Exact=false, EditDistance=2, CER=2/6
coords := protocoleval.ExtractCoordinateTokens(cleanResponse)
```

指标口径摘要：

| 指标 | 口径 |
| --- | --- |
| 解析 | `wevisone.ParseTaskItems`（停止于 `<|im_end|>`；框为归一化 xyxy；点为归一化 xy） |
| 语法 | `wevisone.ResponseSyntaxOK` |
| 预测数量 | 默认解析 item 数；支持 `predicted_count` 覆盖 |
| `<OBJ>` | `CleanResponse` 后大小写不敏感计数；期望优先 `expected_obj_count`，否则 `segmentation`/`matting` 取 `len(gt_boxes)`，其余为 0 |
| 坐标 token | `CleanResponse` 后抽取 1–4 位 Unicode Nd 数字 `<n>`；期望优先 `expected_coordinates`，否则由 GT 框 `trunc(v*1000)` 后 clamp 到 `0..1000`；按位置比较，分母 `max(len(expected), len(predicted))`；分母为 0 的 case 不计入汇总 |
| 框 IoU | 归一化框乘图像宽高，调用 `eval.MatchPairs`（沿用现有 +1 像素 IoU 约定），分别汇总 0.5 / 0.75 |
| 空预测/误报 | 仅 object task（排除 `ocr`/`vqa`/`freeform`）：`pred_count==0`；无目标且预测非空为误报 |
| 小目标召回 | object task 中归一化面积 `<= 0.01` 的 GT 框，在各阈值下 matched/GT |
| 密集场景召回 | object task 中 `gt_count > 5` 的 case 内全部 GT 框，在各阈值下 matched/GT |
| 计数分层 | 固定桶 `0`/`1`/`2-5`/`>5`；全局与桶内的 exact rate / MAE 以 eligible cases 为分母 |
| OCR 文本 | OCR 任务（`ocr`/`ocr_grounding`）：预测文本取 `predicted_text`（若给出）、OCR grounding 的 `<ref>` label，否则 `CleanResponse`；NFC + trim + Unicode 空白折叠为单空格后比较；输出 Exact、Levenshtein 编辑距离、CER=`distance/max(1, |GT runes|)`、mean CER |
| OCR 框 | 对 OCR 任务单独汇总 0.5/0.75 框指标 |
| 零分母 | 汇总 rate 分母为 0 时返回 0；单 case 坐标 `total=0` 时 rate=1.0 但不进入汇总 |

### 2.2 runner 与冻结证据

- `tools/vlm_m62/protoeval`：
  - 严格解码 fixture（`DisallowUnknownFields` + 拒绝尾随 JSON + `schema_version=m62-vlm-protocol-cases-v1`）；
  - 调用 `protocoleval.Evaluate`，写出带 `schema_version/tool/generated_at/fixture/fixture_sha256` 的报告；
  - `main_test.go` 覆盖报告形状、输出路径、错误输入与未知字段拒绝。
- 夹具：`tools/vlm_m62/fixtures/protocol_cases.json`
  - 11 个合成 case：detection 6、segmentation 2、ocr 2、ocr_grounding 1；
  - 覆盖：两框精确匹配、小目标漏检/命中、无目标干净/误报、`<OBJ>` 缺失、6 目标密集场景、中文 OCR 精确/错字、中文 OCR grounding。
  - 4,940 B / SHA-256 `f7f9d59b23b1ec3de34cdd2036c2a42fbe1b283474fd11276de77ced827ad69d`。
- 冻结报告：`tools/vlm_m62/out/protocol_metrics.json`（由 runner 直接写出，未手改）
  - 18,401 B / SHA-256 `e3ae8d0a3bebfce1a7b25291f3022a3dbc8b0920b580fb6a96317b989cbb4d2f`；
  - schema `m62-vlm-protocol-metrics-v1`，tool `tools/vlm_m62/protoeval`，`generated_at=2027-01-02T06:57:28Z`。

### 2.3 冻结报告复算结果

| 指标 | 结果 |
| --- | --- |
| cases / task_counts | 11；detection 6、segmentation 2、ocr 2、ocr_grounding 1 |
| syntax_ok_rate | `9/11 = 0.818182` |
| object_cases / empty_prediction_rate | 9 / `1/9 = 0.111111` |
| no_target_cases / false_alarms / rate | 2 / 1 / `0.5` |
| OBJ cases / presence accuracy / count exact | 11 / `10/11 = 0.909091` / `10/11 = 0.909091` |
| OBJ 应有 / 预测存在率；不应有 / 误报率 | 2 / `0.5`；9 / `0` |
| 坐标 cases / token matches / total / rate | 8 / 56 / 64 / `0.875` |
| count cases / exact rate / MAE | 9 / `8/9 = 0.888889` / `1/9 = 0.111111` |
| 小目标召回（0.5 / 0.75） | GT 2，matched 1，`0.5` / `0.5` |
| 密集场景召回（0.5 / 0.75） | GT 6，matched 6，`1` / `1` |
| 框指标（0.5 与 0.75 相同） | TP 14、FP 2、FN 1、Precision `0.875`、Recall `0.933333`、F1 `0.903226`、Mean IoU `1` |
| OCR cases / exact rate / mean CER | 3 / `2/3 = 0.666667` / `0.066667` |
| OCR 框门禁（0.5 / 0.75） | TP 1、FP 0、FN 0、Precision/Recall/F1 `1`、Mean IoU `1` |
| 计数分层（0 / 1 / 2-5 / >5） | cases 2/3/3/1；exact 0.5/1/1/1；MAE 0.5/0/0/0；empty 0.5/0/0/0；bucket0 误报 1 |

### 2.4 纯 Go CI 门禁

- `tools/vlm_m62/protoevalcheck`：
  - 冻结文件字节数/SHA 精确校验（夹具 4,940 B / report 18,401 B）；
  - 严格 JSON（`DisallowUnknownFields` + 拒绝尾随）+ 元数据（schema/tool/fixture 路径/fixture SHA/RFC3339 时间）校验；
  - 调用 `protocoleval.Evaluate(fx.Cases, DefaultConfig())`，逐字段 `reflect.DeepEqual` 复算 `config`/`summary`/`cases`；
  - 校验非空洞覆盖（11 case、4 task、OBJ 应有/不应有、无目标、坐标、OCR、小目标、密集、四计数桶）与 rate/count 不变量；
  - 测试覆盖：真证据通过、冻结文件追加/等长篡改、13 项报告/夹具语义 mutation（schema/tool/fixture/fixture_sha/generated_at/unknown field/missing summary/summary/case/config/trailing/malformed/fixture mutation）、薄夹具拒绝、CLI 退出码 0/1/2。
- CI：
  - 新增步骤 `Validate frozen VLM protocol metrics evidence`：
    `go run ./tools/vlm_m62/protoevalcheck -repo-root .`（位于 Phase 61 步骤之后、ORT multi-DLL matrix 之前）；
  - 既有 VLM 纯 Go 单测命令加入 `./vision/protocoleval`。
- `.gitignore` 仅增加 `!tools/vlm_m62/fixtures/`，不改变其它夹具白名单与 `.gitattributes`。

## 3. 验证记录

在仓库根执行：

- `go build ./...`：通过；
- `go vet ./...`：通过；
- `golangci-lint run`：`0 issues.`；
- `go test -v -count=1 ./vision/protocoleval ./tools/vlm_m62/...`：全部通过（`vision/protocoleval` 4 个测试；`protoeval` 2 个测试；`protoevalcheck` 含 13 个 mutation 子测试）；
- `CGO_ENABLED=0 go test -count=1 ./vision/protocoleval ./tools/vlm_m62/...`：全部通过；
- `go run ./tools/vlm_m62/protoevalcheck -repo-root .`：
  `vlm62protoevalcheck: OK cases=11 tasks=4 syntax_ok_rate=0.818182 obj_presence_accuracy=0.909091 coordinate_token_match_rate=0.875000 count_mae=0.111111 ocr_mean_cer=0.066667 box_tp05=14 box_fp05=2 box_fn05=1 fixture_sha256=f7f9d59b... report_sha256=e3ae8d0a...`；
- `git diff --check`：干净；
- 本机无 gcc：`go test -race` **NOT RUN**（环境限制，并非失败）；
- 全仓 `go test -count=1 ./...` 仍单次超 600 s，未作为本阶段收尾依据；使用 scoped 测试与全量 build/vet/lint。

## 4. 未改变项与诚实限制

- `vision/vlm/**`、`vision/wevisone/**`、`vision/qwen3vl/**`、`vision/vlm/eval`、`ort/**`、`models/**`、tokenizer JSON、2B/4B manifest（SHA `671924b9…5188` / `5d71b019…d782`）、M1 golden（`16dd06cf…f99a`）、M1 manifest 对齐夹具（`91ab8629…0d5f`）、M6 golden、Phase 1–61 冻结报告与阈值均未修改。
- 本阶段证据是 11 个合成 case 的“指标实现与门禁”证据，**不是**模型能力评测结论，也不替代真实人工标注评测集。
- OCR 文本已实现 Exact / 编辑距离 / CER；未实现词级 WER。
- 坐标指标为位置逐一 token 匹配，不等价于框级 F1；框级 TP/FP/FN 由 `box_metrics` 给出。
- 小目标按归一化面积 `<=1%`；密集场景按 `GTCount > 5`；如后续真实协议改变，需在 `Config` 与冻结证据中显式版本化。

## 5. 协议阶段仍未完成 / 仍需实现的清单

1. **真实评测集与能力签署**：
   - Detection Benchmark val602 全量（当前本地 COCO 仅 96/5000 图）与 2B `vlm.safety`/`count_box` 能力声明；
   - VLM Capability Benchmark（OCR / referring localization / counting / 通用 VQA / 边界集 / 输出协议）真实数据与模型输出复算；
   - 2B/4B 真实标注上的 `<OBJ>`、坐标、框、OCR、计数指标签署（当前仅合成夹具门禁）。
2. **OCR 文本指标扩展**：
   - 词级 WER（以及中文是否按字/词分词的正式口径）；
   - OCR 文本框 polygon/多边形 IoU、阅读顺序与文本行级匹配（当前仅矩形框 IoU 与整段文本 CER）。
3. **协议解析与评测的更多边界**：
   - 点任务（point / count_point）专属指标与点匹配阈值；
   - referring localization 独立指标；
   - 框重排/集合匹配与重复框语义的评测口径（当前位置 token 匹配 + `eval.MatchPairs` 贪心框匹配）；
   - `none` 响应的统一空预测/语法判定（当前 `ResponseSyntaxOK` 仅在 `<box>none</box>` 内接受 `none`，裸文本 `none` 为语法失败，若任务协议需要裸 `none` 应在设计与解析层统一）。
4. **Tokenizer parity 与设计 §5.1.1 / M0 未决项**：
   - `tokenizer.json` 纯 Go 解析与 `regexp2`/手写 splitter 的 HF tokenizer parity 门禁（当前 Phase 62 未改动 tokenizer）；
   - 导出工具链环境、动态/零长度 KV 与空 `image_features`、方案 A/B、Pillow bicubic 数值对齐、FP16 等 M0 未决阻塞项。
5. **Runtime 契约与性能门禁**：
   - `ExecutionInfo`/`EPAssignmentStats` 运行时契约（`StrictEP`、`MaskProvider`、`MaskDecodeChunkSize`、`ExecutionCPUOnly` + `MaskDecodeProviderCUDA` 非法组合）与 `runtime_compat` 版本范围/文件 hash 拒绝的纯 Go 单测/门禁；
   - 预处理 parity 细节（`smart_resize` rounding、`max_pixels`/`min_pixels`、宽高比 >200 错误）；
   - Phase 55–59 仅诊断证据，尚非生产 SLA；batching/CUDA Graph/3+ engine/跨平台/CI `-race` 步骤未落地；
   - `OnnxConfig`/`UseCuda` 静默 CUDA→CPU 回退与 §9.3/`RequireGPU` 冲突尚未修改（需另行评审）。
6. **制品与量化阻塞**：
   - contract v4 候选仍在仓库外、`adopted=false`；已发布 2B/4B manifest 仍 contract v3；
   - 4B 量化精度门禁未签署（Phase 44 draft v3 15/18）；4B 权重不可下载阻塞全链路签署；源权重侧复评缺少本地 `model.safetensors`；
   - 无 ≥16 GiB GPU 复测 Phase 50/57 显存结论；4B v4 ≥16 GiB 复测与采纳未完成。
7. **CI 覆盖缺口（Phase 62 未处理）**：
   - `tools/vlm_m21/m23/m24` 的 `visionregcheck` 仍未在 `ci.yml` 接线（其 CLI 仅位置参数）；
   - 其他尚未纳入纯 Go CI 的历史冻结证据需后续审计与接线。
