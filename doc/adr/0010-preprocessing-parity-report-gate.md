# ADR 0010：预处理 parity 报告门禁

- 状态：Accepted
- 日期：2026-12-29
- 适用阶段：Phase 9 评测预处理 parity 审计与门禁切片
- 关联：设计 §6.2 / §6.3；`doc/vlm_m5_report.md` §4.7 / §10；`doc/vlm_phase9_preprocessing_parity_gate_report.md`

## 背景

M5 已用系统 Python 3.10.11 + OpenCV 5.0.0 对拍 Go 预处理流水线（`vision/vlm/eval/preprocess.go`），产物为 `tools/vlm_m5/out/m5_preprocess_parity.json`，并声明了回归容差：`full_pipeline.mean_abs <= 4.0` 且 `full_pipeline.min_cosine >= 0.995`。但此前：

- 对拍产物只是历史 JSON，CI 没有校验其 schema、summary 或容差；
- 报告中的聚合 summary 未与逐 case 指标做交叉一致性检查，篡改或陈旧 summary 不会被发现；
- 重新运行需要 Python + OpenCV + bench200 数据集，普通纯 Go CI 无法执行；
- 若 Go 预处理管线发生变化但报告未重跑，门禁无法显式拒绝旧证据。

## 决策

1. 新增纯 Go CLI `tools/vlm_m5/preprocesscheck`，不依赖 Python、OpenCV、模型或数据集，仅消费 `m5-preprocess-parity-v1` 报告。
2. 严格校验 schema/provenance 字段：`schema_version`、`tool`、`go_helper`、`reference`、`max_width`、`jpeg_quality`、`units`、`cases`、`decision` 必填且合法；case 的 `input_sha256` 必须为 64 位小写十六进制；resized/output 尺寸需与 `max_width` 一致；各指标必须是有限数并处于 8-bit/概率合理范围。
3. 强制 summary 由 cases 派生：`summary[stage].max_abs/mean_abs/rmse` 必须等于对应 case 指标的最大值，`min_cosine` 必须等于最小值；任何不一致 fail-closed。
4. 门禁固定要求 `decision.go_pipeline_changed == false` 且 `decision.tolerance_declared == true`。若 Go 管线变化，必须重新运行 OpenCV 对拍并更新报告与证据，旧报告将被拒绝。
5. 默认容差为 `mean_abs <= 4.0`、`min_cosine >= 0.995`；CLI 提供 `-max-mean-abs` / `-min-cosine` 显式覆盖，覆盖值会打印在摘要行。参数校验失败退出码 2，报告校验失败退出码 1。
6. 在 CI 的 VLM 纯 Go 步骤中运行 `go run ./tools/vlm_m5/preprocesscheck tools/vlm_m5/out/m5_preprocess_parity.json`；Python/OpenCV 对拍的可复现性仍由脚本与日志证明，门禁不替代真实对拍。

## 影响与边界

- 该门禁验证的是**报告契约与已声明容差**，不是重新执行 OpenCV，也不证明逐字节一致。Go 标准库 JPEG 编解码与 OpenCV 的残差仍存在：2026-12-29 复跑 4 样本结果与历史产物字节一致（SHA-256 `92e1e431e0dafe0707fda4a6e801edf87f8d63081426bc008fe38fb5446f87d2`），`full_pipeline` 最大 `mean_abs=3.331418`、最小 `cosine=0.998698`，在容差内。
- 数值范围对 cosine 允许 `1e-9` 的浮点舍入余量（OpenCV/Python 计算可能出现 `1.0000000000000002`），但超过该余量仍拒绝。
- 若上游要求与 OpenCV/参考脚本字节级一致，仍需引入兼容 JPEG 编解码或复用参考编码产物；本 ADR 不改变当前生产预处理管线，也不放宽既有容差。
- 不修改模型、ONNX 图、权重、manifest、tokenizer、VLM 推理逻辑或历史 M5 报告正文；仅在历史报告追加状态注记。
