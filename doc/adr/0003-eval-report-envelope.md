# ADR 0003：评测报告统一封套与分层失败样例

- 日期：2026-12-24
- 状态：Accepted（Phase 2 第二切片）
- 相关：`doc/vlm_inference_design.md` §6.3、§7；`doc/vlm_m6_report.md` §7 第 7/8 项

## 1. 背景

M5/M6 的检测评测（`tools/vlm_m5/evalrunner`）与能力评测（`tools/vlm_m5/capability`）各自输出 JSON 报告，但报告未统一记录 `manifest.json` 哈希与模型/运行时指纹，也没有结构化的失败样例，导致归档报告难以追溯 artifact 与运行时状态，CI 也缺少可校验的报告契约。设计文档 §6.3 要求语义报告包含运行时/精度/模型版本等可复现证据，§7（M6 遗留）要求评测工程化补齐“每次 manifest 哈希与分层失败样例”。

## 2. 决策

### 2.1 共享报告封套：`vision/vlm/eval.ReportEnvelope`

- 新增纯 Go 的 `ReportEnvelope`（`vision/vlm/eval/report.go`），包含：
  - `envelope_version: "vlm-eval-report-v1"`
  - `manifest_sha256`：`<modelDir>/manifest.json` 原始字节的 SHA-256（小写 64 位十六进制）
  - `model`：`family`、`revision`、`artifact_id`、`graph_contract_version`
  - `runtime_fingerprint`：`policy`、`variant`、`activation_dtype`、各子图 provider、`strict_ep`、`cuda_initialized`、`ort_reported_version`
  - `failure_samples`：分层失败样例
- `BuildEnvelope` 读取并校验 manifest 哈希；`ValidateEnvelope` 对必填字段与哈希格式做 fail-fast 校验。评测工具在加载模型后、运行数据集/能力用例前构造封套，字段缺失/格式错误直接退出。
- **兼容策略**：评测工具以匿名嵌入（JSON 扁平化）方式接入封套，保留原有 `schema_version`、`runtime` 等工具字段与全部旧键；新增键为 `envelope_version`、`manifest_sha256`、`model`、`runtime_fingerprint`、`failure_samples`。不改变既有报告解析器对旧字段的读取。

### 2.2 分层失败样例

- 检测评测按互斥优先级将失败记录归类：`error` → `truncated` → `parse_issue` → `format_not_clean` → `empty_with_gt` → `localization_miss` → `false_positive` → `count_mismatch`；正常记录不采样。
- 每个类别默认最多保存 5 条（`-failure-sample-limit` 默认为 5，0 关闭），按记录输入顺序确定性选取，避免全文响应淹没报告；`response_preview` 去除首尾空白并截断到 240 个 Unicode rune。
- 能力评测按用例类别（ocr/referring/counting/vqa/boundary/protocol）对失败用例做同样的每类上限采样，保留 `pass_reason` 与截断后的 `response_preview`。

### 2.3 `ort` 多输出绑定稳健性

- 新增最小多输出 fixture `ort/testdata/tiny_multi_output.onnx`（输入 A/B，输出 C=A+B、D=A−B、E=A×B），固定 `BoundOutputNames` / `BoundOutputValues` 在多输出、部分重绑（反序 E→D，含预分配输出）与空绑定下的行为，作为后续 IoBinding 优化（例如 KV capacity 绑定）的回归保护。

## 3. 后果

- 归档的检测/能力报告可通过 `manifest_sha256` 与 `vlm-eval-report-v1` 字段追踪到确切 manifest 与运行时配置；失败样例可直接用于分层归因，无需重跑或翻全量记录。
- 封套不依赖 `vision/vlm` 包，保持 `vision/vlm/eval` 的纯 Go、无 ORT 依赖属性。
- 未在 CI 中新增“校验已归档 JSON 报告”的门禁（旧归档缺少新字段），后续可将封套校验接入报告归档流程或新增报告 schema 校验步骤。
