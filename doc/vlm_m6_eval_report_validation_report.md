# M6 / Phase 2 第七切片报告：评测报告封套与 Schema 校验、历史/新报告审计与 CI 归档

- 日期：2026-12-29
- 状态：**评测报告的纯 Go 封套/schema 校验、`reportcheck` 校验/归档 CLI、历史与当前归档报告审计、CI 归档校验步骤与测试已完成；真实数据集、4B、长上下文优化、matting 能力签署等其余 Phase 2 项仍未完成（见 §5）**。
- 设计依据：`doc/vlm_inference_design.md` §6.1/§6.2/§6.4/§7；前置报告：`doc/vlm_m7_report.md`、`doc/vlm_m6_mask_instances_report.md`、`doc/vlm_phase2_kv_capacity_report.md`。
- 工具链：`go1.26.2 windows/amd64`，`CGO_ENABLED=0`；本切片为纯 Go 逻辑/测试，不需要 ONNX Runtime 动态库、模型权重或 GPU。
- 制品/契约：本轮**未修改**模型目录、manifest、ONNX 图、权重或导出/校验脚本；manifest SHA-256 仍为 `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`。
- 拓扑约束保持：零 CGO；`vision/vlm/eval` 仅依赖标准库、不导入 `vision/vlm`/ORT；`tools/vlm_m5/reportcheck` 仅导入标准库与 `vision/vlm/eval`；未修改 `vendor/`、第三方 `include/` C 头、字体或模型产物。

## 1. 结论

1. **评测报告封套 + schema 纯 Go 校验（`vision/vlm/eval/report_validate.go`）**
   - 新增 `ValidateReport(raw []byte, opts ReportValidationOptions) (ReportValidation, error)` 与 `ReportValidationOptions{RequireEnvelope}`；识别并校验当前三个报告 schema：
     - `m5-detection-eval-v1` / `tools/vlm_m5/evalrunner`
     - `m5-capability-v1` / `tools/vlm_m5/capability`
     - `m6-mask-eval-v1` / `tools/vlm_m6/eval_masks`
   - 任意已知 schema 字段不匹配、未知 schema、非对象/非法 JSON/`null`、缺失必填字段、非法时间戳、空 `notes`、空/非法 runtime 字段均显式报错（fail-closed）。
   - **封套校验**：`RequireEnvelope=true` 时缺失封套直接拒绝；只要出现任意封套字段（`envelope_version`/`manifest_sha256`/`model`/`runtime_fingerprint`/`failure_samples`）即要求完整封套并通过既有 `ValidateEnvelope`；`failure_samples` 每项要求非空 `category`/`case_id`/`reason`。
   - **runtime 与封套一致性**：校验 `runtime.policy/variant/activation_dtype/provider/vision_provider/embed_provider/decoder_provider/ort_reported_version/strict_ep` 与 `runtime_fingerprint` 一致；`mask_provider` 非空时一致；`cuda_initialized` 存在时一致；`artifact_id/graph_contract_version/model_family/model_revision` 非空时与 `model` 一致。
   - **报告工具级一致性（防篡改/防漂移）**：
     - `evalrunner`：校验 protocol、prompt/prompt_name、预处理宽度/JPEG 质量、`max_new_tokens`、temperature、`model_load_ms`、datasets 非空；每个 dataset 的 key/dataset/prompt 一致，N/GTTotal/PredTotal/Empty/Errors 边界，Optimal/Greedy 的 `TP+FN==GTTotal`、`TP+FP==PredTotal` 与 Precision/Recall/F1 重算一致；有 `records` 时校验长度与逐条 file/GT/Pred 计数，并调用生产 `AggregateDetection` 重算核心汇总（N/totals/empty/error/rates/Optimal/Greedy/parse 计数/size recall/count buckets/resolution）后比对。
     - `capability`：校验 fixtures、summary 的 total/pass/by_category_total/by_category_pass 与 cases 重算一致；case 的 id/category/fixture/protocol/via/pass_reason 必填、ID 唯一、通过用例不得带 error 且 `finish_reason` 非空；`protocol_checks` 非空且 ID/check/expected/actual 必填、ID 唯一。
     - `mask`：校验 fixtures SHA（64 位小写 hex）、`max_new_tokens`、`reject_whole_image_boxes` 字段存在、`thresholds` 三个键及范围、`runtime.mask_provider` 非空；`summary.records` 必须存在且长度等于 `summary.n`；逐条校验唯一正整数 ID、file/task/gt_file、error→`!pass`、无 error 必须携带 `instances`、尺寸/阈值/容差范围；实例级校验 `Matched==TP==len(matches)`、`MissedGT==FN==len(unmatched_gts)`、`ExtraPred==FP==len(unmatched_preds)`、`PredInstances==TP+FP`、`GTInstances==TP+FN`、PRF 与均值重算、匹配对按 `(pred,gt)` 排序且索引不重复、未匹配索引严格升序；逐对 `MaskMetrics` 校验尺寸/面积/混淆矩阵与 `[0,1]` 指标；最后用生产 `AggregateMasks` 重算完整 `summary` 与每个 `by_task`（含 task 覆盖）并比对。
   - **历史报告兼容**：`RequireEnvelope=false`（CLI `-allow-legacy`）允许封套出现前的历史报告缺少封套字段，但仍执行全部结构性/一致性校验；封套存在时始终完整校验。旧版检测报告缺少 `protocol` 字段时仅在无封套历史模式下允许，带封套的新报告仍要求 `protocol`。
2. **`reportcheck` 校验/归档 CLI（`tools/vlm_m5/reportcheck`）**
   - 默认严格模式（要求 `vlm-eval-report-v1` 封套）；`-allow-legacy` 允许历史无封套报告；支持显式文件路径与目录扫描（非递归、仅 `.json`、排序保证确定性）。（**Phase 6 状态更新（2026-12-29）**：新增独立 `-require-envelope` 开关（默认 true）；`-allow-legacy` 成为 `-require-envelope=false` 的别名，显式同时指定 `-allow-legacy` 与 `-require-envelope=true` 返回用法错误 exit 2；见 `doc/vlm_phase6_robustness_validation_report.md`。**Phase 7 状态更新（2026-12-29）**：mask 解码入口已增加 `object_hidden_pre_norm=true` 复核并返回类型化 `ErrObjectHiddenUnavailable`；真实 mask decoder golden 回归仍 PASS，见 `doc/vlm_phase7_capability_validation_report.md`。）
   - 输出逐文件 `OK`/`FAIL` 与汇总（passed/failed/legacy_without_envelope/require_envelope）；任何失败退出码 1，用法错误退出码 2，全部通过退出码 0。
   - `-archive-dir DIR`：仅当全部报告通过校验时才复制原始字节到归档目录并写 `archive_manifest.json`（`schema_version=vlm-report-archive-v1`，记录 `source`（斜杠规范化）、`archived`、`sha256`、`bytes`、schema/tool/envelope/计数）；任何校验失败跳过归档；归档文件名冲突、文件名占用 `archive_manifest.json` 等显式报错，不写半套归档。
3. **CI 归档接入（`.github/workflows/ci.yml`）**
   - `unit-test` job 在 VLM 纯 Go 测试后新增：
     - `go run ./tools/vlm_m5/reportcheck -archive-dir .ci-report-archive tools/vlm_m5/out/m7_capability_envelope.json tools/vlm_m6/out/mask_eval.json`
     - `actions/upload-artifact@v4` 上传 `.ci-report-archive`（`if-no-files-found: error`，artifact 名按 OS 区分）。
   - 未改变既有测试过滤/门禁；本地用 PyYAML 解析 workflow 确认 YAML 合法且步骤顺序正确（未在 GitHub Actions 上实际执行）。
4. **历史/新报告审计通过**
   - 严格模式校验当前 2 份带封套报告：`m7_capability_envelope.json`（28 cases）与 `mask_eval.json`（6 records）全部通过（2/2，legacy=0）。
   - `-allow-legacy` 模式校验 10 份归档报告（6 份 detection、2 份 capability、2 份 mask）：全部通过（10/10，其中 8 份历史无封套）。
   - 归档演练生成 `report_validation_archive_manifest.json`（2 份报告，含 SHA-256/bytes/计数）。
5. **测试与静态检查通过**：新增 `vision/vlm/eval/report_validate_test.go` 覆盖三个 schema 有效文档、历史封套兼容、畸形输入/未知 schema、错误封套/runtime/失败样例、三类报告的多项一致性负向；`tools/vlm_m5/reportcheck/main_test.go` 覆盖归档报告严格/历史校验、目录扫描、归档往返（字节/SHA/清单）、同名冲突、失败跳过归档、用法/缺失文件错误。`gofmt -l` 无输出、`CGO_ENABLED=0 go vet ./...`、`go build ./...`、`golangci-lint run ./vision/... ./tools/vlm_m5/... ./tools/vlm_m6/eval_masks/...`（0 issues）、纯 Go 测试全部 `ok`。

## 2. 变更文件

### 2.1 `vision/vlm/eval`

- `report_validate.go`（新）：`Evaluation report schema_version`/工具常量、`ReportValidationOptions`、`ReportValidation`、`ValidateReport`；公共字段/封套/失败样例/runtime 校验；detection/capability/mask 三类 schema 校验与一致性重算；`validateReportPRF`、`validateDetectionSummaryConsistency`、`validateMaskRecord`、`validateMaskInstanceResult`、`validateReportMaskMetrics` 等内部辅助。
- `report_validate_test.go`（新）：有效文档三 schema 通过、历史无封套兼容与严格拒绝、非对象/`null`/非法 JSON/未知 schema、错误工具/时间戳/notes/runtime/失败样例、detection/capability/mask 多组篡改负向用例。

### 2.2 工具与 CI

- `tools/vlm_m5/reportcheck/main.go`（新）：`run`/`collectReportPaths`/`writeArchive`；严格/legacy 模式、逐文件结果、退出码、全通过才归档、归档清单与冲突/保留名校验。
- `tools/vlm_m5/reportcheck/main_test.go`（新）：归档报告校验、legacy 行为、归档往返与冲突/失败跳过、目录扫描/用法/缺失文件。
- `.github/workflows/ci.yml`：`unit-test` 新增报告校验步骤与 `upload-artifact@v4` 归档上传。

### 2.3 本轮产物

- `tools/vlm_m5/out/report_validation_pure_test.log`：纯 Go 全量回归日志。
- `tools/vlm_m5/out/report_validation_check.log`：严格模式归档报告校验日志。
- `tools/vlm_m5/out/report_validation_legacy_check.log`：历史报告 `-allow-legacy` 校验日志。
- `tools/vlm_m5/out/report_validation_archive_manifest.json`：归档演练清单（`-archive-dir` 在临时目录生成后留存的清单证据）。
- `doc/vlm_m6_eval_report_validation_report.md`：本报告。

## 3. 验证记录（本轮实际执行）

### 3.1 静态检查与纯 Go 测试

```bash
gofmt -l vision tools/vlm_m5 tools/vlm_m6/eval_masks   # 无输出
CGO_ENABLED=0 go vet ./...                             # 通过
CGO_ENABLED=0 go build ./...                           # 通过
/e/study-place/go-root/bin/golangci-lint run ./vision/... ./tools/vlm_m5/... ./tools/vlm_m6/eval_masks/...  # 0 issues
env -u RAVEN_VLM_MODEL_DIR -u RAVEN_ORT_LIB_PATH -u RAVEN_VLM_BENCH -u RAVEN_VLM_POLICY -u RAVEN_VLM_VARIANT -u RAVEN_VLM_SKIP_HASH \
  CGO_ENABLED=0 go test -count=1 \
  ./vision/vlm/... ./vision/wevisone ./vision/qwen3vl ./tools/vlm_m5/... ./tools/vlm_m6/eval_masks ./ort \
  > tools/vlm_m5/out/report_validation_pure_test.log 2>&1
```

结果（退出码 0）：`vision/vlm`、`vision/vlm/eval`、`imageproc`、`mrope`、`tokenizer`、`wevisone`、`qwen3vl`、`tools/vlm_m5/capability`、`tools/vlm_m5/reportcheck`、`tools/vlm_m6/eval_masks`、`ort` 全部 `ok`；`blankregress`/`evalrunner`/`prepsample` 无测试文件。gated 真实用例在环境变量清空时 Skip。

### 3.2 归档报告校验

严格模式（日志 `tools/vlm_m5/out/report_validation_check.log`，退出码 0）：

```text
OK   tools\vlm_m5\out\m7_capability_envelope.json schema=m5-capability-v1 tool=tools/vlm_m5/capability envelope=true datasets=0 cases=28 records=0 failure_samples=1
OK   tools\vlm_m6\out\mask_eval.json schema=m6-mask-eval-v1 tool=tools/vlm_m6/eval_masks envelope=true datasets=0 cases=0 records=6 failure_samples=0
reportcheck: validated 2 report(s): passed=2 failed=0 legacy_without_envelope=0 require_envelope=true
```

历史模式（日志 `tools/vlm_m5/out/report_validation_legacy_check.log`，退出码 0）：

```text
m5_detection_native_1280.json            m5-detection-eval-v1   datasets=2 records=802
m5_detection_native_960.json             m5-detection-eval-v1   datasets=2 records=802
m5_detection_native_1280_limit1.json     m5-detection-eval-v1   datasets=1 records=1
m5_detection_native_640_limit1.json      m5-detection-eval-v1   datasets=1 records=1
m5_detection_json_960_limit1.json        m5-detection-eval-v1   datasets=1 records=1
m5_detection_json_1216_contended_fail.json m5-detection-eval-v1 datasets=1 records=1
m5_capability.json                       m5-capability-v1       cases=28
m5_capability_v1_strict_syntax.json      m5-capability-v1       cases=28
mask_eval.json                           m6-mask-eval-v1        records=6
mask_eval_trial.json                     m6-mask-eval-v1        records=6
reportcheck: validated 10 report(s): passed=10 failed=0 legacy_without_envelope=8 require_envelope=false
```

归档演练（`-archive-dir` 输出清单留存为 `tools/vlm_m5/out/report_validation_archive_manifest.json`，退出码 0）：

```text
schema_version=vlm-report-archive-v1 tool=tools/vlm_m5/reportcheck require_envelope=true
reports[0] m7_capability_envelope.json sha256=b16cc395965c3a5af8730c5ab6f8606fd4c91d39af0269e5c5f41a51a2e68f1c bytes=38827 schema=m5-capability-v1 cases=28 failure_samples=1
reports[1] mask_eval.json              sha256=775b4cf6198cda0f06841431c85853dde4c80726c13a836b543c469b6720a567 bytes=22017 schema=m6-mask-eval-v1 records=6
```

负向覆盖（均由单元测试执行）：非对象/`null`/非法 JSON/空文档、未知 schema、错误工具、非法时间戳、缺失 notes、runtime/封套不一致、失败样例缺 reason；detection 的 optimal 计数/prompt 名称/errors 边界/records 长度/gt_count/summary rate/缺 protocol；capability 的 summary pass/total/分类映射、通过用例带 error/缺 finish_reason、重复 case ID、缺 pass_reason、空/重复 protocol_checks；mask 的 summary n/均值篡改、by_task 缺项/值不一致、pass 无 instances、实例计数不一致、error 与 pass 冲突、记录阈值非法、thresholds 边界非法、fixtures SHA 非法、mask_provider 为空；CLI 的同名归档冲突、失败跳过归档、空目录/缺参/未知 flag/缺失文件。

### 3.3 关键文件 SHA-256

```text
vision/vlm/eval/report_validate.go                             9d584cf56eaf702485dc9e93ddc92d5d0737bb52fcbe0521404fef5e95411fed
vision/vlm/eval/report_validate_test.go                        ef76ce1b5b13e76464c088078e2fb16850b97508b1cd7cd24c3313981a8f2f1b
tools/vlm_m5/reportcheck/main.go                               ed562d20a9f46ad67f7b9c47de1eb8764dac2734b1abe6973a22d48ff695f5fc
tools/vlm_m5/reportcheck/main_test.go                          1e2ed8da6c6dd17312d79db6c112138d2b62bce9eae2b50eacf7a0dc95517387
.github/workflows/ci.yml                                       e73af94acd720fb32fe9c62dd8b3af9672287d9e83ccfe3d20797b704090e9d6
tools/vlm_m5/out/report_validation_pure_test.log               8bf9278bed7fe07b8d009358af7061180bb1c6207b1777de90b4bd622bd31f14
tools/vlm_m5/out/report_validation_check.log                   f244585b71b8c396d54fa03657db64e52ce17710e61b20282c86b3013abf7689
tools/vlm_m5/out/report_validation_legacy_check.log            7632aa367cd5eb683ca683893cb451415041ab926d6380d393249220e59010b6
tools/vlm_m5/out/report_validation_archive_manifest.json       a6ddb9b47ac8a2bbc24098c5205e45c764780f701fa29cb7c44c19c5cb4da078
tools/vlm_m5/out/m7_capability_envelope.json                   b16cc395965c3a5af8730c5ab6f8606fd4c91d39af0269e5c5f41a51a2e68f1c
tools/vlm_m6/out/mask_eval.json                                775b4cf6198cda0f06841431c85853dde4c80726c13a836b543c469b6720a567
models/vlm/wevisone-vl-2b-onnx/manifest.json                   671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188
```

## 4. 完整性自检与已知边界

- **依赖方向**：`vision/vlm/eval/report_validate.go` 仅依赖标准库与同包函数（`ValidateEnvelope`、`MakePRF`、`AggregateDetection`、`AggregateMasks`、`maskInstancePRF`、`manifestSHA256Pattern`），未导入 `vision/vlm`/ORT；`reportcheck` 仅依赖标准库与 `vision/vlm/eval`。未修改推理路径与模型制品。
- **Fail-closed**：JSON 非对象/`null`/截断、未知 schema、工具名不匹配、字段缺失/为 null、时间戳/数值越界、封套不完整、runtime/封套不一致、失败样例缺字段、报告内部计数/汇总不自洽、归档重名或失败时写归档均显式拒绝；历史模式只放宽封套存在性（以及旧检测报告的 `protocol` 缺省），不放宽字段结构与一致性。
- **共享聚合逻辑说明**：detection/mask 的汇总一致性通过调用生产聚合函数重算验证，可捕获报告序列化/手工修改/字段漂移；若聚合函数自身有 bug，报告与重算会同时一致地错误——仍由既有聚合单元测试覆盖。capability 汇总由本校验器独立重算。
- **Schema 版本演进**：当前仅识别 3 个已交付 schema；新增 schema 必须同步扩展校验器与测试，未知 schema 故意拒绝，避免未校验报告混入 CI 归档。
- **CI 边界**：`.github/workflows/ci.yml` 仅新增校验与上传步骤；本地验证了 YAML 可解析、步骤顺序正确、CLI 行为与归档清单，但当前环境无法实际运行 GitHub Actions，首次远端运行仍需观察 `upload-artifact` 权限/行为。
- **未在本轮复跑**：真实模型 gated/CLI 推理与性能基准未重跑（本切片未改推理路径与模型制品）；其余真实数据集、4B、matting 能力签署等阻塞项保持不变。

## 5. 任务状态更新与下一阶段未实现任务

### 5.1 本阶段完成（对应 `vlm_m6_mask_instances_report.md` §5.2 第 6 项与 `vlm_m7_report.md` §5 第 7 项部分）

- [x] 评测报告封套与 schema 的纯 Go 校验：detection / capability / mask 三类报告，封套、runtime/模型指纹交叉一致、失败样例与工具级一致性（含生产聚合函数重算）。
- [x] 历史兼容策略：`RequireEnvelope=false`/`-allow-legacy` 支持无封套历史报告结构校验，同时带封套报告始终严格校验。
- [x] `reportcheck` 校验/归档 CLI：严格默认、目录扫描、归档清单（SHA-256/bytes/指纹）、失败跳过归档、重名/保留名 fail-closed。
- [x] CI 归档接入：`.github/workflows/ci.yml` 新增报告校验与 artifact 上传步骤。
- [x] 历史/新报告实测通过（2 份严格 + 10 份 legacy）与归档演练清单；单元测试/静态检查/纯 Go 回归全部通过。

### 5.2 下一阶段仍未实现任务（更新自 `vlm_m6_mask_instances_report.md` §5.2、`vlm_m7_report.md` §5 与 phase2 §10.5）

1. **真实带 mask 标注数据集评估（最高优先级，仍未完成）**：在真实分割/抠图数据集上计算实例级与像素级 IoU/Dice/Boundary F1/MAE 与失败集，覆盖遮挡/透明/小目标/密集实例；基于真实数据评估 `RejectWholeImageBoxes` 默认策略是否调整并做回归。
2. **Matting / OCR mask 能力签署**：确认真实 matting 数据指标与官方 prompt 验证后，按流程更新 manifest、导出/验证记录与 `tools/vlm_m1/08_verify_artifact.py` 期望任务集合，再声明 `matting`；同时决定 OCR 是否需要 masks 输出或保持仅任务解析。
3. **真实中文 OCR、Referring、Counting、VQA 与检测集指标**：补齐 `val602`/`bench200` 数据集统计与长跑评测封套，并补 whole-image/拒识/重试退化回归；补齐真实场景能力集与 4B VQA 必跑门禁。
4. **KV 容量化性能/显存收口与长上下文**：优化容量边界步成本；6144/8192 真实推理复测（当前受 12 GiB 显存/安全包络限制）、>100 cycle（500-cycle）已闭合但长上下文峰值仍待解；性能基线复测。
5. **Qwen3-VL-4B 与量化/多模态边界**：获取/导出完整 4B ONNX 与 manifest，完成 L1–L5、Go CUDA strict-EP golden、VQA/caption 验收；CUDA 兼容量化复评（QDQ/静态 INT8 或 CUDA MatMulNBits）；1280+/分块注意力/多图/视频能力声明与安全包络。
6. **评测工程化剩余项**：~~评测封套校验/报告 schema 接入 CI 归档并校验历史/新报告~~ **已完成（本报告）**；~~统一 `m1_golden` prompt 侧数组与 manifest `min_pixels=16384` 的 stale 差异~~ **Phase 4 已通过伴随 fixture 显式对齐并测试（历史 golden 保留）**；剩余：补 llama.cpp 同配置基线；预处理与 OpenCV 字节级 parity（当前有容差声明）；磁盘清理（`../_vlm_m1/contract_v1_backup/`、`../_vlm_m1/kv_scatter_backup/`、`../_vlm_m0/wheels`、debug 硬链接目录等，本轮未删除任何文件）。
7. **上层任务 API 与健壮性**：~~`TaskCount` 入口别名~~ **Phase 4 已完成（manifest 未签署前仍拒绝执行）**；计数/点选/指代等的正式任务签名与声明验证仍需先完成能力签署与 manifest 更新；评估修复 `examples.TestAccDetModelsCuda` 既有问题；~~继续补 `ort` 异常负向用例~~ **Phase 2/4 已补齐**；~~长跑 handles 诊断~~ **已完成归因**；~~DLL 路径 CI 可配置性~~ **已改为纯环境变量跳过**。

## 6. 复现命令

```bash
cd /e/study-place/Davidche/2026/raven/raven-onnxruntime

gofmt -l vision tools/vlm_m5 tools/vlm_m6/eval_masks
CGO_ENABLED=0 go vet ./...
CGO_ENABLED=0 go build ./...
/e/study-place/go-root/bin/golangci-lint run ./vision/... ./tools/vlm_m5/... ./tools/vlm_m6/eval_masks/...

env -u RAVEN_VLM_MODEL_DIR -u RAVEN_ORT_LIB_PATH -u RAVEN_VLM_BENCH -u RAVEN_VLM_POLICY -u RAVEN_VLM_VARIANT -u RAVEN_VLM_SKIP_HASH \
  CGO_ENABLED=0 go test -count=1 \
  ./vision/vlm/... ./vision/wevisone ./vision/qwen3vl ./tools/vlm_m5/... ./tools/vlm_m6/eval_masks ./ort \
  > tools/vlm_m5/out/report_validation_pure_test.log 2>&1

# 严格校验当前带封套报告
CGO_ENABLED=0 go run ./tools/vlm_m5/reportcheck \
  tools/vlm_m5/out/m7_capability_envelope.json tools/vlm_m6/out/mask_eval.json \
  > tools/vlm_m5/out/report_validation_check.log 2>&1

# 校验历史报告（允许无封套）
CGO_ENABLED=0 go run ./tools/vlm_m5/reportcheck -allow-legacy \
  tools/vlm_m5/out/m5_detection_native_1280.json \
  tools/vlm_m5/out/m5_detection_native_960.json \
  tools/vlm_m5/out/m5_detection_native_1280_limit1.json \
  tools/vlm_m5/out/m5_detection_native_640_limit1.json \
  tools/vlm_m5/out/m5_detection_json_960_limit1.json \
  tools/vlm_m5/out/m5_detection_json_1216_contended_fail.json \
  tools/vlm_m5/out/m5_capability.json \
  tools/vlm_m5/out/m5_capability_v1_strict_syntax.json \
  tools/vlm_m6/out/mask_eval.json tools/vlm_m6/out/mask_eval_trial.json \
  > tools/vlm_m5/out/report_validation_legacy_check.log 2>&1

# 校验并归档（CI 步骤等价；本地可把归档目录换为临时目录）
CGO_ENABLED=0 go run ./tools/vlm_m5/reportcheck -archive-dir .ci-report-archive \
  tools/vlm_m5/out/m7_capability_envelope.json tools/vlm_m6/out/mask_eval.json
```
