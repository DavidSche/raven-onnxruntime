# Phase 63 报告：真实能力响应协议指标复算、词级 WER 与历史 visionregcheck CI 接线

- 日期：2027-01-02
- 关联 ADR：`doc/adr/0064-phase63-real-capability-protocol-metrics.md`
- 设计依据：`doc/vlm_inference_design.md` §5、§6

## 1. 目标与背景

Phase 62 落地 `vision/protocoleval` 与 11 个合成协议夹具的纯 Go 门禁后，仍有三个明确缺口：

1. `tools/vlm_m5/out/m7_capability_envelope.json` 中已冻结真实 WeVisOne-VL-2B capability 响应（28 case / 27 pass / 唯一失败 `count/count_0`），但协议层指标未在真实响应上复算；
2. 设计 §5 的 OCR 文本指标只实现了 CER/编辑距离，词级 WER 缺失；
3. `tools/vlm_m21/m23/m24/visionregcheck` 三个历史视觉回归门禁仍是 `ci.yml` 中唯一未接线的 checker（三者报告实际存放在 `tools/vlm_m5/out/`，不在自身目录）。

本阶段在不修改 `vision/vlm/**` 推理生产代码、模型制品、manifest、tokenizer、M1/M6 golden 与 Phase 1–62 冻结证据的前提下补齐上述三项。

## 2. 实现内容

### 2.1 词级 WER：`vision/protocoleval/wer.go`

- `TokenizeOCRWords`：`NormalizeOCRText`（NFC + trim + Unicode 空白折叠）后，CJK rune 逐字成词，非 CJK 连续字母/数字/mark/下划线成词，空白/标点/符号分词。
- `EvaluateOCRWords`：词级 Levenshtein；`WER = edit_distance / max(1, gt_word_count)`；同时输出 `exact`、`gt_word_count`、`pred_word_count`。
- `OCRTextForCase`：复用既有 OCR 预测文本提取语义（`<ref>` label 优先，否则 `CleanResponse`）。
- 既有 Phase 62 `Evaluate` 路径未改，`tools/vlm_m62/out/protocol_metrics.json` 保持不变。

### 2.2 真实 capability 协议指标

新增文件：

- `tools/vlm_m63/fixtures/real_capability_gt.json`
- `tools/vlm_m63/internal/realcap/{realcap.go,report.go,realcap_test.go}`
- `tools/vlm_m63/realproto/{main.go,main_test.go}`
- `tools/vlm_m63/realprotocheck/{main.go,validate.go,main_test.go}`
- `tools/vlm_m63/out/real_capability_protocol_metrics.json`

用例选择（17/28）：OCR 4（`ocr_lowcontrast/normal/rotated/small`）、referring 5（`refer_two_shapes` 2 + `refer_attributes` 3）、counting 5（`count_0/1/3/6/12`）、protocol detection/segmentation 各 1、boundary blank 1。GT 解析：

- OCR/referring/counting/boundary 从冻结 `tools/vlm_m5/capability/fixtures.json` 取像素框/文本/count，并校验 envelope 的 `fixture` 字段一致；
- protocol 两 case 使用 `tools/vlm_m1/01_prepare_fixtures.py` 的单目标矩形 `(96,120,286,274)` / 384×384；
- `realcap.Evaluate` 校验 envelope/fixtures SHA 与 GT 声明值、envelope 头（`vlm-eval-report-v1` / `m5-capability-v1` / `tools/vlm_m5/capability` / 2B manifest SHA `671924b9…5188`）、fixture JSON schema、`pred_count == envelope.item_count`。

GT 显式记录两个口径事实：

- counting fixture 只提供标量 count，没有逐目标框，因此其预测框按协议框匹配规则成为 FP；
- `count/count_3` 响应尾随 `Total number: 2.` 使 `ResponseSyntaxOK=false`，但解析 item 数为 3，计数指标仍按解析框数算。

### 2.3 冻结报告与门禁

- `tools/vlm_m63/fixtures/real_capability_gt.json`：3,466 B / SHA-256 `d87f862705070d3e63275bbbb8702898963aa08bff7efb8f9dcb1ade01b38c45`。
- `tools/vlm_m63/out/real_capability_protocol_metrics.json`：由 `realproto` 直接写出（未手改），26,981 B / SHA-256 `12a89d35fab7c3ca5ac3c814a6913e77421a39476bee54cd57dd53416c0cd318`；schema `m63-vlm-real-capability-protocol-metrics-v1`，tool `tools/vlm_m63/realproto`。
- 输入冻结哈希：envelope 38,826 B / `1da9c8fd…f403`；fixtures 3,384 B / `48843e4e…db2a`。
- `realprotocheck`：冻结四文件字节/SHA、严格 JSON（`DisallowUnknownFields` + 拒绝尾随）、schema/tool/路径/SHA/RFC3339、重算后逐字段 `reflect.DeepEqual`（`config`/`summary`/`cases`/`word_metrics`）、覆盖形状与不变量校验；测试覆盖冻结文件篡改、语义 mutation、GT 源篡改与 CLI 退出码。

## 3. 复算结果

| 指标 | 冻结值 |
| --- | --- |
| cases | 17 |
| task counts | counting 5, detection 2, ocr 4, referring 5, segmentation 1 |
| syntax_ok_rate | 12/17 = 0.705882（5 个 counting 响应均含尾随 `Total number` 文本） |
| object_cases / empty_prediction_rate | 13 / 1/13 = 0.076923 |
| no_target_cases / false_alarms / rate | 2 / 1 / 0.5 |
| OBJ count exact / presence accuracy | 16/17 = 0.941176 / 1 |
| coordinate cases / matches / total / rate | 16 / 6 / 144 / 0.041667 |
| count cases / exact / MAE | 13 / 10/13 = 0.769231 / 3/13 = 0.230769 |
| count buckets | `0`: 2 case, exact 0.5, MAE 0.5; `1`: 8, 0.75, 0.25; `2-5`: 1, 1, 0; `>5`: 2, 1, 0 |
| box IoU 0.5/0.75 | TP 11, FP 25, FN 0, P 0.305556, R 1, F1 0.468085, Mean IoU 0.939967（两阈值相同） |
| OCR cases / exact / mean CER | 4 / 1 / 0 |
| OCR word cases / exact / mean WER | 4 / 1 / 0（逐 case 词数 6/6/6/4） |
| OCR box IoU 0.5/0.75 | TP 4, FP 0, FN 0, P/R/F1 1, Mean IoU 0.872712（两阈值相同） |
| small/dense recall | 真实 17-case 子集 GT 中均为 0（未覆盖，仅 Phase 62 合成夹具验证） |

## 4. CI 接线与历史门禁收尾

`.github/workflows/ci.yml` 在 Phase 62 步骤之后新增：

```yaml
- name: Validate frozen vision regression reports
  run: |
    go run ./tools/vlm_m21/visionregcheck tools/vlm_m5/out/phase21_vision_regression.json
    go run ./tools/vlm_m23/visionregcheck tools/vlm_m5/out/phase23_vision_regression.json tools/vlm_m5/out/phase23_vision_regression_pre.json
    go run ./tools/vlm_m24/visionregcheck tools/vlm_m5/out/phase24_vision_regression.json

- name: Validate frozen real capability protocol metrics evidence
  run: go run ./tools/vlm_m63/realprotocheck -repo-root .
```

`visionregcheck` 本地实跑全部通过：m21 11 case、m23 8 + pre 8、m24 5。此前后“CI 唯一未接线 checker”清单项关闭。

`.gitignore` 仅新增 `!tools/vlm_m63/fixtures/`；`.gitattributes` 未改；新文件均 LF。

## 5. 验证记录

- `go build ./...` 通过。
- `go vet ./...` 通过。
- `golangci-lint run` 全仓 `0 issues.`；scoped `./vision/protocoleval ./tools/vlm_m63/...` 亦 `0 issues.`。
- `go test -count=1 ./vision/protocoleval ./tools/vlm_m63/...` 通过；`CGO_ENABLED=0 go test -count=1 ...` 通过。
- 门禁实跑：
  - `vlm63realprotocheck: OK cases=17 protocol_tasks=5 count_cases=13 ocr_cases=4 ocr_word_cases=4 syntax_ok_rate=0.705882 obj_count_exact_rate=0.941176 coordinate_token_match_rate=0.041667 count_mae=0.230769 box_tp05=11 box_fp05=25 box_fn05=0 ocr_box_tp05=4 gt_sha256=d87f…b45c report_sha256=12a8…c318`
  - `vlm62protoevalcheck` 输出与 Phase 62 冻结值一致（未改动 Phase 62）。
  - m21/m23/m24 `visionregcheck` 全部 passed。
- `git diff --check` 干净。
- 本机无 gcc，`go test -race` 仍 NOT RUN；全仓 `go test -count=1 ./...` 单次仍 >600 s（采用 scoped 测试）。

## 6. 未改变项

- `vision/vlm/**` 生产代码、`vision/wevisone/**`、`vision/qwen3vl/**`、`vision/vlm/eval`、`ort/**`、`models/**`、tokenizer、2B/4B manifest、M1/M6 golden、阈值与 Phase 1–62 冻结报告/夹具/源清单全部未改。
- 2B manifest SHA 仍 `671924b9…5188`、4B `5d71b019…d782`；`m1_golden.json` 仍 `16dd06cf…f99a`；`m1_manifest_prompt_fixture.json` 仍 `91ab8629…0d5f`；Phase 62 报告仍 `e3ae8d0a…b4d2f`。
- `vision/protocoleval` 既有行为仅新增词级 WER 文件，未改 Phase 62 指标语义。

## 7. 下一阶段仍未完成 / 待实现清单

1. **真实人工标注评测**：补齐 VLM Capability Benchmark（OCR / referring / counting / VQA / 边界集）与 Detection Benchmark val602（602 图 / 1264 person / 42 空图）的人工标注/全量运行；当前真实协议证据仍只有 17 个合成 fixture case。
2. **计数框级 GT 与分层覆盖**：补充 counting 逐目标框 GT、真实小目标（≤1% 面积）与密集（>5 目标）带框样本；当前真实子集这两层 recall 分母为 0。
3. **OCR 文本指标深化**：官方/可配置中文分词与 `NormalizeOCRText` 口径确认；polygon/阅读顺序/文本行级匹配；真实错误 OCR 文本的 WER/CER 非零证据。
4. **Runtime 契约纯 Go 门禁**：`ExecutionInfo`/`EPAssignmentStats` 严格 EP、MaskProvider 组合、`runtime_compat` 版本范围/文件 hash 拒绝（当前多为运行时/测试断言，未独立冻结门禁）。
5. **Tokenizer parity 独立冻结门禁**：现有 `TestTokenizerGolden` / `TestTokenizerFuzzParity`（1500 例）/ `TestCommittedFixtureGolden` 可跑通，但尚需 frozen output/checker 形式纳入 CI 证据链。
6. **预处理 parity 细节**：`smart_resize` rounding、`max_pixels`/`min_pixels` 边界、aspect-ratio >200 错误语义的独立纯 Go 冻结门禁（Phase 25/54/60 已覆盖部分）。
7. **模型能力与制品签署**：2B manifest 缺 `vlm.safety` 与 `count_box`；capability `count/count_0` 仍失败（模型能力限制，未放宽语法）；4B 权重缺失、量化精度门禁未签署；contract v4 未采纳；COCO 全量仍缺（96/5000 张）。
8. **性能/平台**：Phase 55–59 仅诊断证据，非生产 SLA/性能门禁；batching/CUDA Graph/3+ engine/跨平台/CI `-race` 未落地；M0 未决项（导出工具链、动态/零长度 KV、方案 A/B、tokenizer splitter parity、Pillow bicubic 数值对齐、FP16）仍在。
