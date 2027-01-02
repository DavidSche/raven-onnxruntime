# Phase 61 报告：VLM 任务质量纯 Go 门禁（M5 capability 语义复算与 M6 mask PNG 质量复算）

- **日期**：2027-01-02
- **范围**：把 Phase 5/6 已冻结的任务能力与 mask 质量证据从“报告 + 文档”升级为 CI 可重复执行的纯 Go 门禁；把 checker 需要的小体积合成夹具纳入版本控制；不修改生产代码、模型制品、ONNX 图、权重、tokenizer、M6 golden、阈值或 Phase 1–60 冻结报告。
- **结论**：`tools/vlm_m61/taskqualitycheck` 已实现并通过本地测试、`go build ./...`、`go vet ./...`、`golangci-lint run`（全仓与 scoped 均 0 issues）；CI 已新增 `Validate frozen VLM task quality evidence` 步骤；夹具入库与跨平台行尾规范化策略已落地。详见 ADR 0062。

## 1. 冻结证据与常量

| 证据 | 路径 | 字节 | SHA-256 |
|---|---|---:|---|
| M5 capability 报告 | `tools/vlm_m5/out/m7_capability_envelope.json` | 38,826 | `1da9c8fd5bc134a5b8f8f4d71a5c434b1ad422dc0143d2c4be0c733a0606f403` |
| M5 capability 夹具 manifest（仓库 LF） | `tools/vlm_m5/capability/fixtures.json` | 3,384 | `48843e4eacf59ac203c27f6d5abf24851e9210811771e2a83a1015153671db2a`（历史 CRLF `8f8f81d7…da75`） |
| M6 mask eval 报告 | `tools/vlm_m6/out/mask_eval.json` | 22,017 | `775b4cf6198cda0f06841431c85853dde4c80726c13a836b543c469b6720a567` |
| M6 mask 夹具 manifest（仓库 LF；报告字段绑定历史 CRLF） | `tools/vlm_m6/fixtures/mask_eval/manifest.json` | 1,943 | `0ce5d9a28fc71e5ab0cda7865903d1e36d4f39ffbca3ee30efcfd53be1f25128`（历史 CRLF `3101383b…681a4`） |
| 2B manifest（可选条件绑定） | `models/vlm/wevisone-vl-2b-onnx/manifest.json` | 19,618 | `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188` |

夹具 manifest 说明：历史报告/文档生成于 Windows，记录的是 CRLF 原始字节 SHA（`8f8f81d7…da75`、`3101383b…681a4`）；仓库按 `*.json text eol=lf` 以 LF 入库。checker 对文件按 LF 规范化字节哈希验证（跨平台兼容），M6 报告字段 `fixtures_manifest_sha256` 继续校验历史 CRLF 哈希，不修改冻结报告。

其他固定口径：模型 `wevisone-vl` @ `tencent/WeVisOne-VL-2B@fcf8c8ca7fa481b514005ef591c8b72bed39618a`、graph contract `3`、ORT `1.32.0`、policy `require_gpu`、variant `fp16`、provider `cuda`、strict EP、vision/decoder=cuda、embed/mask=cpu、2B 已签署任务 `["detection","segmentation","ocr"]`。质量地板：capability 28 case / 27 pass / 唯一失败 `count/count_0` / 15 个 `manifest_verified=true`；mask 6 case / 8 实例 / mean IoU ≥0.90 / mean BoundaryF1 ≥0.90 / mean MAE ≤0.05 / instance F1 ≥0.95。浮点容差：一般指标 `1e-9`，MAE `0.001`（仅吸收 8-bit PNG 量化误差）。

## 2. 门禁实现

`tools/vlm_m61/taskqualitycheck`（纯 Go，无 CGO/Python/ORT DLL/GPU/模型权重依赖）：

- `main.go`：CLI `-repo-root`（默认 `.`，拒绝位置参数）；冻结文件字节/SHA 守卫；严格 JSON 解码（`DisallowUnknownFields` + 拒绝尾随数据）；报告 envelope 校验（模型指纹、artifact id 绑定 2B manifest SHA、graph contract、运行时策略）；2B manifest 存在时绑定 SHA/tasks/mask_decoder，缺失时回退 canonical tasks；成功输出固定机器可读行。
- `capability.go`：
  - 校验 `m5-capability-fixtures-v1` schema、generator、各 section 非空，逐 fixture 读取 PNG 尺寸与 manifest 对比（19 张图）；
  - 校验 `m5-capability-v1` 报告 schema/tool/时间/夹具路径/runtime/notes；notes 必须披露 synthetic、`manifest_verified=false`、`Qwen3-VL-4B` 阻塞、`response_syntax_ok`；
  - 逐 case 用 `wevisone.ResponseSyntaxOK` / `wevisone.ParseTaskItems` 复算 syntax、labels、归一化/像素框、item count、target IoU、keyword hits、count/text 标志、pass/pass_reason 与部分 notes；
  - 复算 summary 分类统计、5 条 `protocol_checks`（`protocol/empty_none`、`protocol/duplicate_native`、`protocol/duplicate_json`、`protocol/invalid_coordinate`、`protocol/stop_token`）和 `failure_samples`（唯一失败固定 `count/count_0`）；
  - 校验 15 个 `manifest_verified=true` case 的任务归属（OCR 4 + boundary 9 + protocol 2），其余 referring/counting/vqa/freeform 探索性 case 必须为 false。
- `mask.go`：
  - 校验 `m6-mask-eval-fixtures-v1` schema、note（synthetic 且非真实标注替代品）、6 个 case 与 GT mask/输入图存在及尺寸；
  - 校验 `m6-mask-eval-v1` 报告字段、默认阈值 `0.5/2/0.5`、runtime、notes；
  - 逐 record 核对 metadata、阈值、manifest_verified、GT/预测文件与尺寸、finish_reason、content、generation trace/timing；重新加载预测 PNG 与 GT mask，调用 `eval.EvaluateMaskInstances` / `eval.EvaluateMaskImage` 复算实例匹配与指标；离散字段与计数精确比对；镜像 runner `instancePass` 重新计算 pass/pass_reason（未验证任务追加 `; exploratory (task not manifest-verified)`）；
  - 重新聚合 `summary`、`by_task`、`failure_samples` 并精确比对；校验 summary counts 与质量地板。
- `main_test.go`：仓库基线运行、缺失 manifest 回退、冻结字节守卫、LF 规范化行尾兼容、严格 JSON 尾随拒绝、9 项 capability mutation、12 项 mask mutation。

### 容差实测依据

M6 runner 的 `MeanMAE` 由内存中 float32 概率图直接计算，而报告保存后的预测 mask 以 8-bit PNG 存储；从 PNG 重载复算时，IoU/Dice/BoundaryF1 与报告逐位一致，MAE 存在恒定约 `2e-5`–`3e-5` 的量化偏差（例如 report `0.001143` vs PNG 重算 `0.001113`）。因此 checker 对 MAE 使用 `0.001` 容差，且 `pass_reason` 中的 `mean_mae` 文本用“报告数组字段已通过 PNG 复算交叉验证后的记录值”重新格式化，避免 4 位小数舍入差异误报；IoU/Dice/BoundaryF1 与离散计数保持严格容差。

## 3. 证据复算结果

### 3.1 M5 capability envelope

- 总计 28 case，通过 27；分类 total/pass：boundary 11/11、counting 5/4、ocr 4/4、protocol 2/2、referring 5/5、vqa 1/1。
- 唯一失败 `count/count_0` 保持真实失败：模型输出为 `<ref>red circles</ref><box><0><0><1000><1000></box>Total number: 1.<|im_end|>`，严格 `response_syntax_ok=false` 仅因 `</box>` 后追加非协议文本；`ParseTaskItems` 仍解析出 1 个框（期望 0），故 `pass=false`，`failures=[count/count_0]`。未放宽 syntax 口径。
- `manifest_verified=true` 共 15 个：OCR 4 + boundary detection/OCR 9 + protocol 2；referring/counting/vqa 与 freeform boundary 均为探索性 `manifest_verified=false`。
- 5 条 protocol checks 全部按预期复算通过，其中 duplicate_native 保留重复框（对齐官方 `parse_seg_boxes` 不去重）、duplicate_json 去重、invalid_coordinate 被拒绝、stop_token 由 live finish_reason=stop 覆盖。

### 3.2 M6 mask eval

- summary：`n=6`、`errors=0`、`failures=0`、`empty_pred_images=0`、`pred_instances=gt_instances=8`、`instance_tp=8`、`instance_fp=fn=0`、`instance_f1=1.0`。
- 指标均值：IoU `0.9985163465004288`、Dice `0.9992571727987167`、BoundaryF1 `1.0`、MAE `0.0008505011610988921`。
- 逐 case（1–6）全部通过 PNG 复算：IoU 分别为 `1.000000` / `0.997682` / `1.000000` / `0.998513` / `0.998591` / `0.996673`，实例匹配数为 `1/1/2/1/1/2`；matting 3 条（case 4–6）为 `manifest_verified=false`，`pass_reason` 带探索性后缀。
- 按任务：segmentation 3 图/4 实例，IoU `0.999420`、BoundaryF1 `1.0`、MAE `0.000847`；matting 3 图/4 实例，IoU `0.997612`、BoundaryF1 `1.0`、MAE `0.000854`；两组 instance_f1 均为 `1`。

## 4. 夹具入库与跨平台行尾策略

- `.gitignore`：保留通用 `fixtures/` 忽略规则，仅新增三个目录的反向规则 `!tools/vlm_m1/fixtures/`、`!tools/vlm_m5/capability/fixtures/`、`!tools/vlm_m6/fixtures/`；不放开 `tools/vlm_m0/fixtures`、`tools/vlm_m2/fixtures` 或其他目录。
- 本次新增入库夹具 45 文件 / 1,193,158 B（约 1.14 MiB）：`tools/vlm_m1/fixtures` 10 文件 / 529,107 B、`tools/vlm_m5/capability/fixtures` 19 文件 / 55,875 B、`tools/vlm_m6/fixtures` 16 文件 / 608,176 B（含以 LF 入库的 `mask_eval/manifest.json` 1,943 B / `0ce5d9a2…5128`）。
- 既有 `tools/vlm_m5/capability/fixtures.json` 保持仓库 HEAD 的 LF 字节不变（3,384 B / `48843e4e…db2a`）；其历史 Windows CRLF 哈希为 `8f8f81d7…da75`，JSON 内容语义一致。未修改 `.gitattributes`（保持仓库 `*.json text eol=lf` 统一规范）。
- 历史冻结夹具字节未变：`m1_golden.json` SHA `16dd06cf8b35a63db94f93872d6180fb27b95f97d9bca548b81640efdf6af99a`、`m1_manifest_prompt_fixture.json` SHA `91ab8629d76bad170618d76fba8913286f45001e6e0451bf00e90d96017f0d5f`。
- 跨平台校验：checker 对两个夹具 manifest 用 `CRLF→LF` 规范化后的字节计算 SHA-256 并与仓库 LF 哈希比对（工作区 LF/CRLF 均可）；M6 报告字段 `fixtures_manifest_sha256` 单独绑定历史 CRLF 哈希 `3101383b…681a4`。这样既保留冻结报告字段不动，又避免 CRLF 文本入库破坏仓库行尾规范或触发 `git diff --check`。

## 5. CI 接入与本地验证

- `.github/workflows/ci.yml` 在 `Validate VLM configuration contract` 后新增：
  - `Validate frozen VLM task quality evidence` → `go run ./tools/vlm_m61/taskqualitycheck -repo-root .`。
- 本地验证（2027-01-02）：
  - `go run ./tools/vlm_m61/taskqualitycheck -repo-root .`：
    `vlm61taskqualitycheck: OK capability=28/27 verified=15 mask_cases=6 mask_instances=8 mask_mean_iou=0.998516 mask_boundary_f1=1.000000 mask_mean_mae=0.000851 reports_frozen=true`
  - `go test -v -count=1 ./tools/vlm_m61/...`：全部通过（含 21 个子 mutation 测试与 LF 规范化行尾测试；全套约 1.4 s）。
  - `CGO_ENABLED=0 go test -count=1 ./tools/vlm_m61/...`：通过（确认纯 Go 编译路径）。
  - `gofmt -l tools/vlm_m61`：空。
  - `go build ./...`：通过。
  - `go vet ./...`：通过。
  - `golangci-lint run ./tools/vlm_m61/...`：`0 issues.`；全仓 `golangci-lint run`：`0 issues.`。
  - `git diff --check`：干净。
- 诚实记录：本机无 gcc，`go test -race` 不可执行；全仓 `go test -count=1 ./...` 单次超过本地 600 s 超时；`tools/vlm_m59` source manifest 与 Phase 1–60 冻结报告未触碰。

## 6. 未改变与限制

- 未改变：`vision/vlm/**` 生产代码零改动（含 `vision/vlm/eval`）；`vision/wevisone`、`vision/qwen3vl`、`ort`、`vendor/`、`models/`、tokenizer、M6 golden、阈值、2B/4B manifest（仍 contract v3，SHA 不变）及 Phase 1–60 冻结报告均未修改；`tools/vlm_m5/out/*`、`tools/vlm_m6/out/*` 冻结 JSON 未修改。
- 限制：
  - 本门禁保护的是合成夹具上的任务解析/语义与 mask 质量证据，不是真实人工标注数据集上的能力签署；`m5_capability.json` 的 counting 27/28、2B 缺 `vlm.safety`/`count_box` capabilities、matting/segmentation 仅 6 个合成 fixture 等限制仍在。
  - `count/count_0` 作为已知真实失败被固定，不表示 counting 任务通过正式能力签署。
  - 质量地板只针对当前冻结的 6 个 mask fixture / 8 个实例；未来新增真实标注数据或调整阈值时必须新开阶段并重新冻结报告/常数。
  - 若未来重新生成 M5/M6 报告、替换预测 PNG 或修改夹具，必须同步更新 checker 常量、ADR 与本报告，禁止手改冻结 JSON。

## 7. 下一阶段未完成/仍需实现清单

- **任务能力正式签署**：2B manifest 补 `vlm.safety` 与 `count_box` capabilities（改变 manifest SHA，牵连大量绑定报告）；counting 真实缺口（`count/count_0` 格式失败）修复与重测；referring/VQA/OCR 在真实标注集上的质量评测；M5 capability 探索性结果转为 manifest-verified 的正式能力声明。
- **M6/真实分割质量**：用真实人工标注数据集评测 segmentation/matting，扩展当前仅 6 个合成 fixture / 8 实例的门禁；COCO val2017 全量 5000 图当前仅 96 张可用；官方 mask AP/AR 评测补齐；Mask Decoder 正式能力签署。
- **Qwen3-VL-4B 链路**：4B 权重/下载阻塞（`qwen3vl_4b_blocker`）；4B v4 ≥16 GiB 复测与 contract v4 采纳/rollout；4B Phase 44 量化 draft v3（15/18）签署；4B manifest 能力签署。
- **性能/工程化**：把 Phase 55–59 的诊断证据推进为生产性能 SLA/性能门禁（当前均为 diagnostic only）；batching、CUDA Graph、3+ engine 并发、跨平台支持、CI `-race` 步骤与真实 GPU CI。
- **配置/兼容性残留**：`raven-go` `golangci-lint` 配置版本与 pre-commit 问题；OpenCV parity 扩展（当前 21 case / 8 exact，依赖本机 bench200 JPEG）；DA3 静态 518×518 输入支持路线（`ErrStaticInputMismatch`）；Phase 45/46 QDQ 负结果保持关闭；源权重目录缺失导致无法重跑 GPU 全量 M6 golden/阈值。
- **本阶段遗留小项**：`C:/tmp/p61probe/` 临时探针清理；`raven-go` 提交 `72c331c` 尚未 `git push`；本地无 gcc 导致 `-race` 仅能记录 NOT RUN。
