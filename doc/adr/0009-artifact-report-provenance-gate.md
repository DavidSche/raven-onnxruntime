# ADR 0009: Artifact Validation Report Provenance Gate in `reportcheck`

- 状态：Accepted
- 日期：2026-12-29
- 适用阶段：Phase 8（评测/报告契约切片）
- 相关文档：`doc/vlm_inference_design.md` §4.5.2、§6.4；`tools/vlm_m1/08_verify_artifact.py`；`doc/vlm_phase8_artifact_report_provenance_gate_report.md`

## 背景

设计 §4.5.2 要求每份 L1–L5 校验报告必须包含 exporter 版本、git commit、模型 revision/哈希、tokenizer/processor 哈希、ORT 版本、EP、精度、每级输入样例 ID、随机种子与阈值版本，并由 CI/发布门禁检查 JSON 字段完整性。

此前仓库已有：

- Python 发布门禁 `tools/vlm_m1/08_verify_artifact.py`（需要模型目录中的 artifact/export record 等文件，做 artifact 级校验）；
- 纯 Go `vision/vlm/eval.ValidateReport` + `tools/vlm_m5/reportcheck`，但只识别三类评测报告 schema（`m5-detection-eval-v1`、`m5-capability-v1`、`m6-mask-eval-v1`），不识别 7 份 artifact validation report（6 份 M1 L1–L5 + 1 份 M6 mask decoder）。

因此，单靠纯 Go CI 无法在不依赖 Python/模型权重的情况下校验这 7 份校验报告的 §4.5.2 provenance 完整性与跨字段一致性；历史 `reportcheck` 对未知 `schema_version` 会直接拒绝，且默认 `-require-envelope=true` 会把没有 eval 封套的 artifact validation report 误判为缺失封套。

## 决策

1. **在 `vision/vlm/eval.ValidateReport` 中自动识别 artifact validation report**：当文档存在 `report_type` 字段时，走专用校验分支，支持 `vlm_m1_validation`（`levels` 为 `L1,L2` / `L3,L4` / `L5`）与 `vlm_m6_mask_decoder_validation`（`levels` 为 `M6`），要求 `schema_version == 1`。
2. **不要求 eval 报告封套，但禁止混用**：artifact validation report 使用 `report_type`/`script`/`levels` 等字段，不携带 `vlm-eval-report-v1` 封套；若同时出现 `envelope_version`/`manifest_sha256`/`model`/`runtime_fingerprint`/`failure_samples` 任一字段，直接 fail-closed。
3. **fail-closed provenance 完整性校验**：
   - 必需 provenance 字段：`report_type`、`schema_version`、`script`、`script_sha256`、`exporter_version`、`git_head`、`model_id`、`model_commit`、`model_revision`、`model_weights_sha256`、`weights_sha256`、`tokenizer_hashes`、`processor_hashes`、`source_files`、`ort_version`、`execution_provider`、`precision`、`reference_precision`、`reference_device`、`graph_contract_version`、`validation_seed`、`sample_ids`、`fixture_version`、`threshold_version`、`thresholds`、`env`、`pass`、`levels`、`generated_at_unix`。
   - 哈希格式统一为 64 位小写十六进制；`git_head`/`model_commit` 为 40 或 64 位小写十六进制；`model_revision == model_id + "@" + model_commit`；`weights_sha256 == model_weights_sha256 == source_files.model.safetensors.sha256`；`tokenizer_hashes`/`processor_hashes` 中每个文件必须在 `source_files` 存在且 SHA-256 一致。
   - `precision ∈ {fp32, fp16, int8, int4}`；非 FP32 必须声明 `variant == precision`，若声明了 `variant` 则必须与 `precision` 一致。
   - `threshold_version == thresholds.threshold_version`；`ort_version == env.onnxruntime`；`sample_ids` 非空、非空白、无重复；`levels` 非空且无重复。
   - `pass == true`（发布门禁报告必须通过）；`pass` 缺失/null/非布尔均拒绝。
4. **报告级 summary 一致性**（强化而非替代 Python artifact 门禁）：
   - M1 L1/L2：要求 `summary` 中 `L1_pass`、`L2_pass`、`vision_debug_L1_pass`、`vision_debug_L2_pass`、`vision_delivery_L1_diagnostics_pass`、`vision_delivery_L2_pass` 均为 true；`script == tools/vlm_m1/04_validate_vision.py`。
   - M1 L3/L4：要求 `L3_pass`、`L4_pass`、`embed_tokens_pass`、`decoder_debug_L3_pass`、`decoder_debug_L4_pass`、`decoder_delivery_L3_pass`、`decoder_delivery_L4_pass` 均为 true，且 `L3_failed`/`L4_failed` 为空数组；`script == tools/vlm_m1/05_validate_text.py`。
   - M1 L5：要求 `summary.checks` 非空且所有布尔值均为 true，`failed_checks` 为空数组，`metrics` 与 `thresholds` 非空；`script == tools/vlm_m1/06_validate_e2e.py`。
   - M6 mask decoder：`cases` 非空且每个 case 的 `pass == true`，`summary.pass == true`，`summary.failed_cases` 为空数组，`summary.case_count == len(cases)`；`script == tools/vlm_m6/02_validate_mask_decoder.py`。
5. **`reportcheck` 保持向后兼容并输出 artifact 元数据**：artifact validation report 不计入 `legacy_without_envelope`，新增 `artifact_validation_reports` 计数 stdout/stderr 摘要；归档 manifest 记录 `report_type`/`levels`/`precision`/`samples`/`pass` 等字段。评测报告校验与 `-require-envelope`/`-allow-legacy` 行为不变。

## 影响与边界

- **纯 Go、离线可用**：`vision/vlm/eval` 仍不导入 `vision/vlm` 或 ORT；无模型权重/DLL 的 CI 也可校验 7 份校验报告的字段完整性与一致性。
- **不修改历史报告与模型制品**：本轮只新增校验器与测试，未重写 `models/vlm/wevisone-vl-2b-onnx/validation-report-*.json`、manifest、ONNX 图或权重。
- **不替代 Python artifact 门禁**：Python `08_verify_artifact.py` 仍负责 manifest/export record/graph hash/source file 大小与物化文件等 artifact 级检查；Go 门禁负责报告 JSON provenance 与 summary 一致性。两者互补。
- **严格性选择**：将 `pass=false` 的 artifact validation report 视为无效发布门禁输入（与其作为发布证据的语义一致）；若未来需要归档失败报告，应另增显式 allow-failed 模式，而不是放宽默认门禁。
- **兼容未来报告**：新增 `report_type` 必须显式加入校验器并补测试，未知 `report_type` fail-closed。
