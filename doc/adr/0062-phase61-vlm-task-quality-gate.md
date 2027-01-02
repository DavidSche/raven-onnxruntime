# ADR 0062: Phase 61 VLM 任务质量门禁（M5 capability 语义复算、M6 mask PNG 质量复算与夹具入库策略）

- **状态**：Accepted
- **日期**：2027-01-02
- **适用阶段**：Phase 61（把 M5 任务能力证据与 M6 mask 质量证据固化为 CI 可执行的纯 Go 门禁；不修改生产代码、已发布模型制品、ONNX 图、权重、tokenizer、M6 golden、阈值与 Phase 1–60 冻结报告）

## 背景

1. Phase 60 收口后，下一阶段候选中的“任务能力/质量”证据目前只由冻结 JSON 报告与人工文档记录：
   - M5 capability envelope：`tools/vlm_m5/out/m7_capability_envelope.json`（38,826 B / SHA-256 `1da9c8fd5bc134a5b8f8f4d71a5c434b1ad422dc0143d2c4be0c733a0606f403`），28 case，27 通过，唯一失败 `count/count_0`；`manifest_verified=true` 仅覆盖 15 个 case，其余（referring/counting/vqa 与 freeform boundary）是 `manifest_verified=false` 的探索性输出。
   - M6 mask eval：`tools/vlm_m6/out/mask_eval.json`（22,017 B / SHA-256 `775b4cf6198cda0f06841431c85853dde4c80726c13a836b543c469b6720a567`），6 case、8 GT/预测实例全部匹配，mean IoU `0.998516`、Boundary F1 `1.000000`、MAE `0.000851`；其中 matting 3 case 属 `manifest_verified=false` 的探索性任务，且全部为合成夹具而非真实人工标注数据集。
2. 已有 `tools/vlm_m5/reportcheck` 与 `vision/vlm/eval` 报告校验只覆盖报告 schema、哈希与基础字段，不重算任务解析语义与 mask 指标；因此无法阻止以下悄悄退化：
   - 篡改冻结报告中的 `pass`/`pass_reason`、`boxes_pixels`、`target_iou`、`failure_samples` 或 summary/by_task；
   - 在报告仍显示 pass 的情况下换掉预测 PNG 或 GT mask；
   - 把 `count/count_0` 的真实模型格式问题通过放宽 syntax 口径“修绿”。
3. 夹具目录（`tools/vlm_m1/fixtures`、`tools/vlm_m5/capability/fixtures`、`tools/vlm_m6/fixtures`）中的文件此前被 `.gitignore` 的通用 `fixtures/` 规则忽略（`tools/vlm_m5/capability/fixtures.json` 除外，其已在仓库跟踪），本地存在但 CI 干净检出后缺失，导致任何读取夹具 PNG 的纯 Go 门禁在 CI 上必然失败。
4. 设计文档要求纯 Go 门禁不依赖 Python/OpenCV/ORT DLL/GPU/数据集；因此本阶段选择“只读冻结报告 + 仓库内合成夹具 + 纯 Go 复算”的路线，而不是修改 manifest 或重新在 GPU 上跑模型生成新的冻结证据。

## 决策

### 1. 门禁形态与信任边界

- 新增纯 Go checker `tools/vlm_m61/taskqualitycheck`（fatal prefix `vlm61taskqualitycheck:`），无 CGO、无 Python、无 ORT 动态库加载、无 GPU、无模型权重依赖。
- 输入只包含仓库内文件：
  - 冻结报告：`tools/vlm_m5/out/m7_capability_envelope.json`、`tools/vlm_m6/out/mask_eval.json`；
  - 夹具元数据：`tools/vlm_m5/capability/fixtures.json`、`tools/vlm_m6/fixtures/mask_eval/manifest.json`；
  - 夹具 PNG：capability 19 张合成图、mask eval 6 张输入图与 8 张 GT mask、protocol 引用的 `tools/vlm_m1/fixtures/images/square_1to1_1obj.png`；
  - M6 预测 PNG：`tools/vlm_m6/out/mask_eval_masks/*.png`（已随 `tools/vlm_m6/out` 入库的冻结证据）。
- 先做冻结字节守卫：报告与 2B manifest 校验字节数/原始 SHA-256；夹具 manifest 按 LF 规范化后的字节校验 SHA-256（兼容跨平台行尾，其历史 CRLF SHA 在 M6 报告字段中单独绑定）；随后严格解码 JSON（`DisallowUnknownFields` + 拒绝尾随 JSON；2B manifest 因包含大量历史字段使用宽松字段解码但同样拒绝尾随 JSON）。
- 2B manifest 条件绑定：`models/vlm/wevisone-vl-2b-onnx/manifest.json` 存在时校验字节 SHA-256 恰为 `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`，并核对 `capabilities.tasks=["detection","segmentation","ocr"]`、`mask_decoder=true`；文件缺失时退化为 canonical tasks 列表并按 `t.Skip` 式资产容忍语义继续校验（与既有 CI 对 `models/` 的条件绑定一致）。
- 校验报告 envelope 的模型指纹与运行时策略：`wevisone-vl`、`tencent/WeVisOne-VL-2B@fcf8c8ca7fa481b514005ef591c8b72bed39618a`、artifact id 绑定 2B manifest SHA、graph contract `"3"`、`require_gpu`/`fp16`/CUDA strict EP 与 ORT `1.32.0`；同时要求来源说明包含必要的诚实性声明（synthetic、`manifest_verified=false`、Qwen3-VL-4B 阻塞说明、`response_syntax_ok` 等）。

### 2. M5 capability envelope 语义复算

- 从 `fixtures.json` 建立 fixture 元数据表，读取每张 PNG 的尺寸并与 manifest 声明比对（`image.DecodeConfig`，不加载模型）。
- 逐 case 复算（28 条，ID 去重，按固定顺序）：
  - `wevisone.ResponseSyntaxOK(response)` 与 `wevisone.ParseTaskItems(response)`；
  - fixture 路径/元数据/查询词/`via` 与 fixture manifest 的一致性；
  - labels、归一化框、像素框、`item_count`、`expected_count`、`count_match`、`text_exact`/`text_contains`、`target_iou`、`keyword_hits`、`generated_tokens`/`finish_reason` 等字段；
  - OCR 通过条件 = syntax ok + 期望文本子串 + 至少一个有效框；referring = 最佳框 IoU≥0.3；counting = 解析计数与期望一致（严格 `response_syntax_ok` 单列）；VQA = 非空响应 + 至少一个关键词命中；boundary 与 protocol 的分支条件与 `pass_reason` 文案逐字复算。
- 唯一允许的失败固定为 `count/count_0`：严格 `response_syntax_ok=false` 仅因模型在 `</box>` 后追加 `Total number: 1.`；解析仍提取到 1 个框，故 `pass=false`、`pass_reason` 与 notes 必须保持冻结原文。该失败是**真实模型能力/格式限制**，不得通过放宽 syntax 口径来消除。
- `manifest_verified` 必须与 2B manifest 的 capabilities/任务解析语义一致（`task=count_box`、`freeform` 等非 manifest 任务必须为 false）；总计 28 case、27 pass、15 个 `manifest_verified=true`（OCR 4 + boundary detection/OCR 9 + protocol 2）。
- 复算 summary（total/pass/by_category_total/by_category_pass）与 5 条 protocol_checks（`protocol/empty_none`、`protocol/duplicate_native`、`protocol/duplicate_json`、`protocol/invalid_coordinate`、`protocol/stop_token`）并与冻结报告逐位比对；`failure_samples` 用报告记录与同样规则重建后比对，空/非空切片视为等价。
- 报告 notes 必须包含 synthetic / `manifest_verified=false` / `Qwen3-VL-4B` / `response_syntax_ok` 四类诚实性声明。

### 3. M6 mask 报告 PNG 复算与质量地板

- 校验 `mask_eval.json`：schema `m6-mask-eval-v1`、tool `tools/vlm_m6/eval_masks`、`fixtures_manifest_sha256`、`max_new_tokens=64`、`reject_whole_image_boxes=false`、`runtime`（CUDA/fp16/strict、`mask_decoder=true`）、默认阈值（threshold `0.5`、boundary tolerance `2`、match threshold `0.5`）、notes 诚实性声明。
- 校验 `tools/vlm_m6/fixtures/mask_eval/manifest.json`（仓库 LF 字节 SHA-256 `0ce5d9a28fc71e5ab0cda7865903d1e36d4f39ffbca3ee30efcfd53be1f25128`；冻结报告内历史 CRLF SHA-256 `3101383b4a14c39a631400f7dfdd5e8a8b78fcf106cece133a2b98a8565681a4`）：schema `m6-mask-eval-fixtures-v1`、note 明确 synthetic 且非真实标注替代品、6 个 case（segmentation/matting）、每条 fixture 的 GT mask 与输入图存在、PNG 尺寸与 manifest 一致。
- 逐 record（6 条）：
  - 核对 metadata/阈值/manifest_verified/GT 路径/预测 PNG 路径/尺寸/finish_reason/content/generation trace 与 timing；
  - 用 `eval.LoadMaskPNG` 重新读取 GT mask 与预测 PNG，调用 `eval.EvaluateMaskInstances` 与（单 GT 时）`eval.EvaluateMaskImage` 复算全部指标和实例匹配，并镜像 runner 的 `instancePass` 规则复算 `pass`/`pass_reason`（未验证任务追加 `; exploratory (task not manifest-verified)`）；
  - 离散字段（TP/FP/FN/TN、面积、匹配对、实例计数）精确比对；IoU/Dice/BoundaryF1 等浮点用 `1e-9` 容差；**MAE 使用 `0.001` 容差**，因为报告值由 runner 内存中的 float32 概率计算，而从 8-bit PNG 重载会产生约 `2e-5`–`3e-5` 的量化偏差（本阶段实测约 `2e-5`–`3e-5`，容差仅覆盖 PNG 量化，不用于放宽质量门槛）。
  - 质量地板（汇总）：6/6 record 通过、`instance_tp=gt_instances=8`、FP=FN=0、`instance_f1≥0.95`、mean IoU `≥0.90`、mean BoundaryF1 `≥0.90`、mean MAE `≤0.05`。
- 重新聚合 `summary` 与 `by_task`（`segmentation`、`matting`）并与报告精确比对；重新生成 `failure_samples` 并比对（空集与 nil 等价）。

### 4. 夹具入库与行尾规范化策略

- `.gitignore` 在保留异常检测大夹具规则（`fixtures/`）的同时，仅对以下三个受控小体积目录添加反向规则：
  - `!tools/vlm_m1/fixtures/`（10 文件 / 529,107 B，含冻结的 `m1_golden.json` 与 `m1_manifest_prompt_fixture.json`，SHA 保持 `16dd06cf…f99a` 与 `91ab8629…0d5f`）；
  - `!tools/vlm_m5/capability/fixtures/`（19 文件 / 55,875 B）；
  - `!tools/vlm_m6/fixtures/`（16 文件 / 608,176 B，含 mask eval 夹具与 `mask_decoder_single_expected.npz`）。
  - 合计 45 个新增跟踪文件 / 1,193,158 B（约 1.14 MiB）；`tools/vlm_m0/fixtures`、`tools/vlm_m2/fixtures` 与其他 `fixtures/` 仍保持忽略。
- 仓库文本统一 LF（`.gitattributes` 已规定 `*.json text eol=lf`），**不新增 `.gitattributes` 例外**：
  - `tools/vlm_m5/capability/fixtures.json` 此前已在仓库跟踪，保持 HEAD 的 LF 字节不变（3,384 B / SHA-256 `48843e4eacf59ac203c27f6d5abf24851e9210811771e2a83a1015153671db2a`）；历史 Windows 文档中的 `8f8f81d72c26b1c0f0427583bada548c517d4067c3bfb4ee02e62b3fc5a5da75` 是其 CRLF 字节哈希，JSON 内容语义一致。
  - `tools/vlm_m6/fixtures/mask_eval/manifest.json` 本次以 LF 字节入库（1,943 B / SHA-256 `0ce5d9a28fc71e5ab0cda7865903d1e36d4f39ffbca3ee30efcfd53be1f25128`）；冻结报告 `mask_eval.json` 中的 `fixtures_manifest_sha256` 仍为历史 CRLF 哈希 `3101383b4a14c39a631400f7dfdd5e8a8b78fcf106cece133a2b98a8565681a4`，不手改冻结报告。
  - checker 对两个夹具 manifest 计算 `sha256(CRLF→LF 规范化字节)` 与仓库 LF SHA 比对（Linux/Windows 工作区一致），并对 `mask_eval.json` 的 `fixtures_manifest_sha256` 字段单独绑定历史哈希 `3101383b…681a4`；`m1_golden.json`（`16dd06cf…f99a`）与 `m1_manifest_prompt_fixture.json`（`91ab8629…0d5f`）字节未变。

### 5. CI 与测试

- `.github/workflows/ci.yml` 在 Phase 60 `Validate VLM configuration contract` 之后、ORT multi-DLL matrix 之前新增步骤：
  - `Validate frozen VLM task quality evidence`：`go run ./tools/vlm_m61/taskqualitycheck -repo-root .`。
- 单测 `tools/vlm_m61/taskqualitycheck/main_test.go`：
  - 仓库级基线运行（验证 28/27/15、6/8 与质量地板）；
  - 缺失 2B manifest 时 canonical tasks 回退；
  - 冻结字节守卫（大小/哈希）；
  - 严格 JSON 拒绝尾随数据；
  - capability 变异：summary、response_syntax_ok、manifest_verified、runtime、notes、protocol_checks、failure_samples、target_iou、fixture manifest hash；
  - mask 变异：pass、pass_reason、metrics IoU、instances TP、manifest_verified、threshold、缺失预测 PNG、summary、by_task、runtime、notes、fixture manifest hash。
- 校验输出：
  `vlm61taskqualitycheck: OK capability=28/27 verified=15 mask_cases=6 mask_instances=8 mask_mean_iou=0.998516 mask_boundary_f1=1.000000 mask_mean_mae=0.000851 reports_frozen=true`。

## 后果

- 正面：
  - M5 任务能力证据与 M6 mask 质量证据从“文档 + 冻结 JSON”升级为 CI 可重复的纯 Go 门禁，任何篡改报告字段、summary、failure sample、预测 PNG/GT mask 或 fixture manifest 都会失败；
  - 夹具入库后，CI 干净检出即可执行；夹具 manifest 按仓库 LF 规范入库，checker 用 LF 规范化哈希验证文件、报告字段保留历史 CRLF 哈希，跨平台结果一致且不引入 CRLF 文本例外；
  - 不触碰 `vision/vlm/**` 生产代码、`vision/wevisone`、`vision/qwen3vl`、`vision/vlm/eval`、`ort`、`vendor/`、`models/`、tokenizer、M6 golden、阈值及 Phase 1–60 冻结报告，也不改变 2B/4B manifest 的 contract v3 状态与 SHA。
- 边界/限制（如实声明）：
  - 门禁质量地板只覆盖 6 个合成 mask fixture（8 个实例）与 28 个合成 capability case，**不等于真实人工标注数据集上的任务质量签署**；`referring`/`counting`/`vqa`/`matting` 仍是 `manifest_verified=false` 的探索性结果，2B manifest 仍缺 `vlm.safety` 与 `count_box` 能力声明；
  - `count/count_0` 的 1 个失败被固定为预期真实失败，不代表 counting 任务已签署；
  - MAE `0.001` 容差仅吸收 PNG 8-bit 量化误差；若未来更换预测存储精度或预测 PNG，需要重新以 runner 实测校准容差并在新 ADR 中记录；
  - checker 常量绑定当前冻结报告字节/SHA、夹具 manifest 的 LF 规范化哈希与 M6 历史 CRLF 报告字段；若重新生成 M5/M6 报告或修改夹具，必须同步更新常数、文档与 ADR，禁止手改冻结 JSON；
  - 本机无 gcc，`go test -race` 仍不可执行（由 CI 或后续具备 cgo 的环境承担）；全仓 `go test -count=1 ./...` 单次耗时超过本地 600 s 超时，本阶段以 scoped 测试 + 全仓 build/vet/lint 验证。
