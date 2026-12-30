# Phase 13：跨模型分割对照（examples + YOLO26s-seg + 兄弟测试报告）实施报告

- 日期：2026-12-29
- 范围：新增 `tools/vlm_m13/internal/crossval`、`tools/vlm_m13/crossval`、`tools/vlm_m13/crossvalcheck`；规范证据 `tools/vlm_m5/out/phase13_crossval.json`；运行日志 `tools/vlm_m5/out/phase13_run.log`；CI 门禁；ADR 0014
- 对应请求：结合 `examples/` 图片、YOLO 分割模型数据以及 `D:/workspace/rtsp-monitor-cline-autogit-sophon/docs` 相关测试报告/`wevis_llama`/`wevis_cap`/`vlmbench_kit` 对照，按最佳实践实施下一阶段并更新任务状态
- 结论：完成跨模型对照工具链与纯 Go 门禁，并用真实 RTX 4070 Ti + ORT 1.32.0 CUDA13 + fp16 跑出 `examples` 3 图与 `bench200` 确定性 8/200 子集的真实对照报告（manifest SHA `671924b9…`、graph contract 3）；门禁通过。对照报告是报告自洽/回归证据，不构成全量数据集或模型质量验收。已定位并缓解 `examples/ship.jpg` 触发的 FP32 CPU mask decoder `Concat_02339 bad allocation`（`max_mask_boxes=8` 显式跳过并记录原因），但 decoder 内存/耗时根因修复仍留待下一阶段。

## 1. 背景与问题确认

用户要求结合 `examples/` 的图片、其他模型（如 YOLO 分割模型）的分割数据，以及 `D:/workspace/rtsp-monitor-cline-autogit-sophon/results` 下已有测试报告（`wevis_cap_val602_rerun`、`wevis_llama_val602`、`_review_bench200`、`_review_bench200_3model`）与 `vlmbench_kit` 做对照。探查后确认以下约束与风险：

1. **输入安全包络**：`examples/person.jpg`（1280×720）、`ship.jpg`（963×681）、`test.png`（800×534）均在运行时 `max_image_pixels=1478656`（1216×1216）内；`bench200`/`val602` 图像为 1920×1088 或 2560×1440，全部超过包络，直接推理会被 pre-vision fail-closed 拒绝。任何对照必须显式声明缩放；本切片统一复用 `vision/vlm/eval.PreprocessBenchImage`（仅宽度 >1280 时按面积缩放到宽 1280，再做 JPEG Q85 往返），不静默降采样、不修改 manifest/processor 配置。
2. **GT 口径差异**：`bench200` 的 YOLO `class==0` 标签只有 235 个实例，而人工复核 GT（`_gt_review_bench200/gt_from_xany.json`）有 337 框/14 空图；`extra402` GT 有 919 框/29 空图，其中 `05-H06-02-00001.jpeg` 有 1 个越界框（x2=1920.84>1920）。对照报告必须写明使用哪个 GT、越界框如何处理；本切片采用人工复核 GT 原样保留越界框，不以 YOLO 标签冒充 GT。另 `bench200/images ⊂ val602/images`（200/602 重叠），bench200 指标本身是 val602 的子集，必须注明。
3. **掩码语义不对称**：YOLO26s-seg 输出二进制 `*image.Gray` 掩码（`sigmoid(dot) > MaskThreshold`），WeVisOne 输出软概率 `MaskMap.Probabilities`；两者都按阈值 0.50 在 `vision/vlm/eval` 中阈值化后比较，边界像素存在阈值化不对称，不能把 mask IoU 当作真实 alpha 抠图 GT 精度。
4. **兄弟基线只读**：`wevis_cap`/`wevis_llama`/`vlmbench_kit` 的 Python 依赖与 GT/掩码代理不在本仓库可复跑范围内，其 `summary.json` 仅作为只读上下文摄取；按兄弟工具自身文档，`vlmbench_kit` 不被新工具导入，仅确认其 `config.local.json` 数据路径配置。其协议/阈值/模型不同（point/JSON/cascade、llama 无 mask decoder、yolo26s baseline conf 0.65），不能与本次子集结果做 apples-to-apples 排名。
5. **mask decoder 内存问题**：首次用 `RunTask` 跑 `examples/ship.jpg` 时，`query=person` 产生 49 个 `<OBJ>` 框，FP32 CPU mask decoder 在 `Concat_02339` 节点报 `Non-zero status code returned while running Concat node. Name:'Concat_02339' Status Message: bad allocation`，且 `RunTask` 整体失败导致 VLM 框/文本也丢失。按 decoder 物化 `Q × 64 × 1024 × 1024` 中间张量估算，Q=49 时单张量约 12.25 GiB（49×64×1024×1024×4 B），与当时约 15.3 GiB 可用物理内存下仍分配失败强相关；尚未用 ORT 内存剖析证实为唯一原因。`person.jpg`（Q=2）可以成功，说明是框数放大内存问题而非权重/显存损坏。

## 2. 实施内容

### 2.1 共享 schema 与纯 Go 边界

- 新增 `tools/vlm_m13/internal/crossval/report.go`（及 `report_test.go`），定义 `m13-vlm-crossval-v1`：
  - 顶层 `Report` 嵌入 `eval.ReportEnvelope`，并含 `schema_version`、`tool`、`generated_at`、`protocol`、`preprocess`、`models`、`datasets`、`baselines`、`comparison_semantics`、`notes`；
  - `Protocol` 记录 `task=segmentation`、`query=person`、`max_new_tokens=300`、`max_mask_boxes=8`、`temperature=0`、`seed=42`、`reject_whole_image_boxes=false`、`response_protocol=wevisone-native`、`box_match_iou=0.5` 与 `mask_eval`（threshold 0.5 / boundary_tolerance 2 / match_iou_threshold 0.5）；
  - `Record` 记录源/工作图尺寸、是否缩放、预处理/VLM/YOLO 耗时、VLM 文本/框/掩码/跳过原因、YOLO 框/掩码、掩码配对明细（`MaskPair`：bbox IoU、mask IoU/Dice/MAE/boundary F1）、GT 框与错误；空切片统一序列化为 `[]`；
  - `Summarize(kind, records)` 在共享包内用 `eval.EvaluateImage`/`eval.MakePRF`/`eval.Percentiles` 重算框匹配、GT 评估、掩码均值/中位数与耗时 p50/p95；`report.go` 仅导入标准库 `math`、`sort` 与 `vision/vlm/eval`，不导入 ORT 或 `vision/vlm`。
- 单测覆盖 examples/revised_gt 两类汇总、空记录/错误记录与 `SortedUnique`。

### 2.2 runner：`tools/vlm_m13/crossval`

- 入口参数：`-sets`（`examples`、`bench200`、`extra402`、`val602` 逗号列表）、`-limit`、`-images-dir`、`-bench-gt`、`-extra-gt`、`-examples-dir`、`-vlm-config`、`-yolo-model`、`-sibling-results`（也支持 `RAVEN_SIBLING_RESULTS_DIR`）、`-out`、`-policy`（默认 `require_gpu`）、`-max-width`（拒绝 >1280）、`-max-new-tokens`、`-seed` 等；默认路径是本机环境默认值（可按现有 `evalrunner` 习惯用 flag 覆盖），不依赖工作区外写操作。
- **VLM 调用**：不经过 `RunTask`，而是组合官方任务层组件 `BuildPrompt(segmentation, query=person)` → `BuildGenerationChatText` → `eng.Generate(... CollectObjectHidden=true, CollectMaskFeatures=true)` → `ParseTaskItems`/`ParseSegBoxes` → `eng.DecodeMasks`。配对 `<OBJ>` 框数超过 `DefaultMaxMaskBoxes=8` 时不调用 `DecodeMasks`，写入 `vlm_mask_skip_reason="paired <OBJ> boxes N exceed max_mask_boxes=8; mask decoder skipped to bound memory"`，但 VLM 框仍计入框指标；未超上限时记录每个 mask（宽高/概率图/框）并与 YOLO 掩码按工作图坐标配对。
- **YOLO 参考**：`models/yolo26/yolo26s-seg.onnx`（SHA-256 `1e23390f…`），`input_size=1280`、`conf=0.45`、`iou=0.45`、`mask=0.50`、`class_filter=[0]`、`use_cuda=true`，阈值在报告中按 `round3` 归一化后记录；只保留 `ClassID==0` 实例，掩码经 `eval.MaskFromImage` 转换；与 VLM 共用同一 ORT 库（但从 `vision/yolo26` 配置记录 `configured_cuda=true`，不冒充运行时 EP 剖析）。
- **位置校验**：`-policy=require_gpu` 默认强制 strict EP + `vision=cuda/embed=cpu/decoder=cuda/mask=cpu` + CUDA initialized，否则退出非零；`-max-width > 1280` 直接拒绝（exit 2）。
- **数据集与 provenance**：
  - `examples` 固定 3 图，`selection_method=fixed_examples`，无 GT，`gt_files=[]`；
  - `bench200`/`extra402`/`val602` 读取对应 GT JSON 并记录路径/SHA-256/generated_at/source/dataset/images/boxes/empty；`-limit` 在 1..N-1 时按排序文件名均匀抽样（`evenly_spaced_sorted`），记录 `selected_images/available_images/requested_limit`；
  - 图像统一经 `eval.PreprocessBenchImage` 到工作图，记录 `source_*`/`work_*`/`resized`/`image_sha256`/`image_bytes`；工作图像素必须 ≤ `RuntimeEnvelopeMax=1478656`；
  - GT 框保存在源图坐标，VLM/YOLO 框换算到源图后与 GT 评估；掩码框与掩码像素配对在工作图坐标（工作分辨率）比较。
- **只读兄弟基线**：从 `-sibling-results` 读取 9 个入口：`wevis_cap_val602/{count_box,segmentation_box,segmentation_mask}`、`wevis_llama_val602/{count_box,segmentation_box}`、`review_bench200/{WeVisOne-2B,Qwen3-VL-4B,YOLO+Qwen3-VL-4B}`、`review_bench200_3model/yolo26s`；解析器兼容 `dataset` 为字符串或 `{selected_set:...}`，`matched_mask_stats` 映射到 `metrics`，记录源路径/SHA/程序/版本/时间/配置/L/P/R/F1 等，不重新执行。
- **指标与报告**：VLM 与 YOLO 框用 `eval.EvaluateImage` Hungarian 匹配（IoU 0.5）；revised GT 下分别汇总 VLM/YOLO 对 GT 的 TP/FP/FN、P/R/F1、mIoU、count MAE/exact rate、空 GT 假报警图像数；掩码用 `eval.MatchPairsOpt`（工作图 bbox IoU ≥0.50）后统计 `EvaluateMask` 的 IoU/Dice/MAE/boundary F1；输出写入 `tools/vlm_m5/out/phase13_crossval.json`。

### 2.3 纯 Go 门禁：`tools/vlm_m13/crossvalcheck`

- 退出码约定：0 通过 / 1 报告校验失败 / 2 用法或 manifest 读取错误；支持多报告混合统计；输出 `OK   <path> schema=... datasets=... baselines=... manifest_sha256=...` 与 `crossvalcheck: validated N report(s): passed=X failed=Y`，失败输出 `FAIL <path>: <err>`。
- 严格解码：`DisallowUnknownFields`、拒绝尾随数据、顶层 14 个必填字段缺失或 `null` 均失败；对每个 dataset 记录重算而非信任：
  - 工作图尺寸必须等于 `eval.BenchTargetSize(srcW, srcH, 1280)` 且 `work_width*work_height == work_pixels`、≤ 1216×1216 包络；`resized` 标记与源/工作尺寸一致；文件路径必须无遍历；
  - VLM 框/VLM 计数/YOLO 框/掩码数一致；`vlm_mask_skip_reason` 契约：设置时 `vlm_count>8` 且 mask 字段全空，未设置时 `len(vlm_boxes)<=8`；`mask_pairs` 必须与 `eval.MatchPairsOpt` 在协议阈值下逐字节/逐值一致；GT 框合法且 examples 不得有 GT；
  - 数据集 summary 必须与 `crossval.Summarize(kind, records)` 在 1e-7 内一致；baseline 的 `precision`/`recall`/`f1` 必须与 `eval.MakePRF(tp,fp,fn)` 在 1e-3 内一致，baseline 必填字段/路径/SHA/notes 校验；`comparison_semantics` 关键词守卫；
  - 可选 `-manifest PATH` 绑定：manifest `format_version=1.0`、SHA-256 等于报告 `manifest_sha256`、graph contract 3、fp16 变体存在且 `verified=true`/`activation_dtype=float16`、`mask_decoder=true`；不匹配 fail-closed。
- 单测：新增 `report_test.go` 4 测试、`crossval/main_test.go` 4 测试、`crossvalcheck/main_test.go` 5 个顶层测试；`go test -v ./tools/vlm_m13/...` 共 **13 个顶层测试 / 110 个 RUN 全 PASS**（其中 `crossvalcheck` 5 顶层/102 RUN：93 个报告 mutation + 4 个顶层 JSON 检查子测试 + 5 顶层；`internal/crossval` 4、`crossval` 4）。新增 skip 原因 4 个 mutation 覆盖 `protocol.max_mask_boxes`、低于上限却设置 skip、设置 skip 但有 masks、超 8 框无 skip 原因。

### 2.4 CI 与证据产物

- `.github/workflows/ci.yml` 在性能基准报告门禁之后新增 `Validate cross-model comparison report`：报告不存在时打印跳过说明并退出 0；存在 manifest 时执行 `crossvalcheck -manifest ...`，否则仅自洽校验；YAML 经 `yaml.safe_load` 验证。
- 运行命令（RTX 4070 Ti / ORT 1.32.0 CUDA13 / fp16 / strict EP）：
  `go run ./tools/vlm_m13/crossval -sets examples,bench200 -limit 8 -sibling-results "D:/workspace/rtsp-monitor-cline-autogit-sophon/results" -out tools/vlm_m5/out/phase13_crossval.json`
  运行输出（过滤 ORT DEBUG/INFO 行）保存为 `tools/vlm_m5/out/phase13_run.log`（4 行摘要）；规范报告 43,180 B，`generated_at=2026-12-29T09:46:11Z`。

## 3. 真实对照结果（2026-12-29）

报告：`tools/vlm_m5/out/phase13_crossval.json`；manifest SHA-256 `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`，graph contract 3，runtime `policy=require_gpu`、`variant=fp16`、`activation_dtype=float16`、vision=cuda、embed=cpu、decoder=cuda、mask=cpu、strict_ep=true、cuda_initialized=true、ORT 1.32.0。

### 3.1 examples（3 图，无 GT，仅 VLM-vs-YOLO 与 VLM-vs-YOLO 掩码）

- `person.jpg`（1280×720，未缩放）：VLM 2 框/2 掩码，17 tokens，`finish=stop`，`vlm_ms=25206.611`；文本 `<ref>person</ref><box><91><279><901><1000><OBJ>,<584><57><894><999><OBJ></box><|im_end|>`；YOLO 1 框/1 掩码；mask pair 1。
- `ship.jpg`（963×681，未缩放）：VLM 49 框/0 掩码，`finish=max_new_tokens`（300 tokens 截断），`vlm_ms=7823.256`，触发 `vlm_mask_skip_reason="paired <OBJ> boxes 49 exceed max_mask_boxes=8; mask decoder skipped to bound memory"`；YOLO 0 框/0 掩码。该图无 person，49 个框是模型幻觉/协议失效在框指标中的直接体现（examples 汇总 FP=50、P=0.0196、F1=0.0385 主要由此产生），不是有效 person 检出。
- `test.png`（800×534，未缩放）：VLM 0 框/0 掩码，7 tokens，`finish=stop`，`vlm_ms=443.631`；YOLO 0 框/0 掩码。
- `examples` 汇总：images=3、errors=0、vlm_boxes=51、vlm_masks=2、yolo_boxes=1、yolo_masks=1、vlm_truncated=1、mask_pairs=1；VLM-vs-YOLO P=0.019608 / R=1.000 / F1=0.038462 / mean_iou=0.714688；mask mean IoU=0.695943、Dice=0.820715、MAE=0.067259、boundary F1=0.286193（仅 1 对）；耗时 p50：preprocess 25.261ms、VLM 7823.256ms、YOLO 107.442ms。

### 3.2 bench200 确定性 8/200 子集（修订人工 GT，显式缩放宽 1280）

- 抽样：排序后均匀取 8 图（`04-H01-01-000004.jpeg`、`04-H01-01-0121.jpeg`、`04-H01-02-0022.jpeg`、`04-H02-01-0120.jpeg`、`04-H02-02-0106.jpeg`、`04-H02-03-0140.jpeg`、`04-H02-04-000073.jpeg`、`04-H03-01-000031.jpeg`）；全部 1920×1088 → 工作图 1280×725（`resized=true`）；GT 共 11 框、1 张空图。
- 汇总：errors=0；VLM 10 框/10 掩码、YOLO 10 框/10 掩码、mask_pairs=9（1 对未匹配）。
  - VLM vs GT：TP/FP/FN=9/1/2，P=0.900000、R=0.818182、F1=0.857143、mIoU=0.947925；count MAE=0.125000、exact=0.875000、空 GT 假报警图像=0；
  - YOLO vs GT：TP/FP/FN=10/0/1，P=1.000000、R=0.909091、F1=0.952381、mIoU=0.907317；count MAE=0.125000、exact=0.875000、空 GT 假报警图像=0；
  - VLM vs YOLO：TP/FP/FN=9/1/1，P=0.900000、R=0.900000、F1=0.900000、mIoU=0.935811；
  - 掩码配对：mean IoU=0.909097、Dice=0.952236、MAE=0.002300、boundary F1=0.738380；p50 IoU=0.910628、p50 Dice=0.953224；
  - 耗时 p50/p95：preprocess 91.588/113.796ms，VLM 15594.347/25295.505ms，YOLO 358.813/431.987ms，total 16127.341/25674.987ms。
- 解读限制：这是 8 图确定性回归/冒烟子集，不是 bench200 或 val602 全量精度；全部图像经过显式宽 1280/JPEG Q85 缩放；YOLO 掩码是伪参考不是 GT；1 个 mask 未配对及 ship 幻觉框说明框/掩码指标必须结合失败案例看。

### 3.3 只读兄弟基线上下文（9 条，来自 `results/` summary JSON）

| 入口 | 数据集 | 关键指标（原样摄取） | 说明 |
|---|---|---|---|
| `wevis_cap_val602/count_box` | val602 (602 图, GT 1256) | P 0.8410 / R 0.9268 / F1 0.8818；count MAE 0.4402、exact 0.6279 | 全量 count_box 协议 |
| `wevis_cap_val602/segmentation_box` | val602 | P 0.8819 / R 0.9212 / F1 0.9011；range_ok 0.8495 | 全量 person-level box |
| `wevis_cap_val602/segmentation_mask` | val602 | mask-level P 0.8628 / R 0.9013 / F1 0.8816；matched bbox IoU mean 0.8657、outside leak mean 0.0192、leak≤0.10 rate 0.9426 | 全量 mask 代理指标 |
| `wevis_llama_val602/count_box` | val602 | P 0.8706 / R 0.9323 / F1 0.9004；count MAE 0.4070、exact 0.6362 | llama GGUF，无 mask decoder |
| `wevis_llama_val602/segmentation_box` | val602 | P 0.8781 / R 0.9116 / F1 0.8945 | 仅 box 代理 |
| `review_bench200/WeVisOne-2B` | bench200 (200 图, GT 337) | P 0.9564 / R 0.9110 / F1 0.9331；iou_med 0.9473 | point 协议 |
| `review_bench200/Qwen3-VL-4B` | bench200 | P 0.9897 / R 0.8576 / F1 0.9189 | 不同模型，JSON 协议 |
| `review_bench200/YOLO+Qwen3-VL-4B` | bench200 | P 0.9962 / R 0.7745 / F1 0.8715 | 级联协议 |
| `review_bench200_3model/yolo26s` | bench200 | P 0.9956 / R 0.6647 / F1 0.7972 | conf 0.65 baseline |

上述基线仅作上下文，不同协议、阈值、模型与全量/子集范围不可直接排名；`vlmbench_kit` 仅作数据路径参考，未导入或重跑。

## 4. 验证

完整命令/输出见 `tools/vlm_m5/out/phase13_validation.log`（15 个步骤：14 个 `exit_code=0` + 1 个预期篡改报告拒绝断言 `exit_code=1 (expected non-zero; assertion ok)`，LF 行尾，`VALIDATION_FAIL=0`）：

- `gofmt -l` 对 `ort vision/vlm vision/wevisone vision/qwen3vl vision/tokenizer tools/vlm_m5 tools/vlm_m6/eval_masks tools/vlm_m13` 无输出；
- 纯 Go 测试（`CGO_ENABLED=0`）：`go test -count=1 ./vision/vlm/... ./vision/wevisone ./vision/qwen3vl ./vision/tokenizer ./tools/vlm_m5/... ./tools/vlm_m6/eval_masks/... ./tools/vlm_m13/... ./ort` 全部 `ok`；`tools/vlm_m13/...` 13 顶层 / 110 RUN 全 PASS；
- `crossvalcheck` 在真实报告 `-manifest models/vlm/wevisone-vl-2b-onnx/manifest.json` 与无 manifest 自洽两种模式均输出 `passed=1 failed=0`；篡改 `schema_version` 的临时副本被拒绝（exit 1，`schema_version` 错误）；
- `RAVEN_ORT_LIB_PATH=E:/study-place/Davidche/2026/raven/lib/onnxruntime-win-x64-gpu_cuda13-1.32.0/lib/onnxruntime.dll go test -count=1 ./ort` 通过；
- `go test -run '^$' ./...` 全量编译通过；`go vet ./...`、`go build ./...` 通过；`golangci-lint run ./vision/... ./ort ./tools/vlm_m5/... ./tools/vlm_m6/eval_masks/... ./tools/vlm_m13/...` 输出 `0 issues.`；`ci.yml` YAML 解析通过；
- manifest 哈希保持不变：`671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`，`graph_contract_version = 3`；
- `go list -f '{{join .Imports "\n"}}' ./tools/vlm_m13/internal/crossval` 仅输出 `math`、`sort`、`github.com/DavidSche/raven-onnxruntime/vision/vlm/eval`（纯 Go/无 ORT 边界成立）；
- 真实 runner 命令（约 3 分钟，输出见 `tools/vlm_m5/out/phase13_run.log`）生成规范报告，`crossvalcheck` 输出 `OK tools/vlm_m5/out/phase13_crossval.json schema=m13-vlm-crossval-v1 datasets=2 baselines=9 manifest_sha256=671924b9…`。

验证范围说明：本轮未修改模型、ONNX 图、权重、manifest、tokenizer JSON、`vision/wevisone` 生产代码或 `vision/vlm/eval`；未伪造真实运行结果；`ship.jpg` 仍存在模型幻觉与截断，mask decoder 仅做了框数上限保护而非修复。

## 5. 下一阶段与未实施任务

1. **mask decoder 内存/性能修复（Phase 13 直接后续，最高优先）**：当前 FP32 CPU decoder 对 Q 个框物化 `Q × 64 × 1024 × 1024` 中间张量，`max_mask_boxes=8` 仅防止 OOM；需要分块/批处理、按框解码复用中间特征、或与模型侧重新导出降低 `cnn_image_size`/算子内存（任何改图/权重必须走 M6 验证与 manifest 版本变更，不能静默改产物）。修复后应能对高框数回归用例（如 `examples/ship.jpg` 的 49 框）记录真实 mask 行为而不是跳过，并重新评估单记录 10–50s 的耗时。
2. **全量修订 GT 对照**：当前仅 `bench200` 8/200 子集；待 decoder 内存/性能问题解决后，运行完整 bench200（200 图）、extra402（402 图）以及 val602（602 图）对照，并明确是否增加 YOLO class-0 标签 GT 与人工复核 GT 的双口径视图；同时处理 extra402 越界 GT 框（保留或修正需在 GT 侧决策并记录版本）。
3. **真实标注数据集与能力签署（环境受限）**：中文 OCR、Referring、Counting、VQA/caption、mask/alpha 分割与抠图；依据真实计数/空目标数据重评 `RejectWholeImageBoxes`；计数拒识/重试策略；分割/抠图正式签署。当前 manifest `vlm.capabilities.tasks` 仍为 `detection/segmentation/ocr`。
4. **Qwen3-VL-4B 全链路（阻塞：本环境无 4B ONNX 导出）**：ONNX/manifest 导出、L1–L5 校验、Go CUDA strict-EP golden、VQA/caption 验收。
5. **高分辨率与多模态边界**：当前 1280×1280+ 被安全边界 1216×1216（`max_image_pixels=1478656`）在 vision 编码前拒绝，bench200/val602 依赖显式缩放到宽 1280；若需原生高分辨率或稳定越过显存 OOM，需要 vision encoder 峰值优化（1216×1216 peak GPU 11645MiB）或新的显式 safety envelope + manifest 声明，并同步更新能力签署、运行时预检与基准报告；多图/视频同样依赖此优化与 manifest 声明。
6. **CUDA 量化复评**：QDQ/静态 INT8 或 CUDA MatMulNBits，在 2B/4B 上做任务指标对比与 manifest 变体签署（FP16 为 GPU 主线，INT8/INT4 为候选且保留回退路径）。
7. **正式任务 API 与 manifest 签署**：`TaskCount→count_box` 入口别名已有且 `BuildPrompt` 保持官方白名单；point/referring/counting 正式方法、结果 schema、`count_box` 签署需数据集/能力证据后再开放。
8. **评测工程化剩余项**：
   - llama.cpp 同配置参考基线（当前仓库无 `llama-cli`/`*.gguf`，阻塞）；
   - 预处理字节级严格一致（可选；Phase 9 已复跑审计并建立容差门禁，不阻塞）；
   - R12 profiling/EP 分配统计的文档汇总/链接整理（证据已记录）；
   - 磁盘清理：`../_vlm_m1/contract_v1_backup/`、`../_vlm_m1/kv_scatter_backup/`、`../_vlm_m0/wheels`、`../_vlm_m1/debug_graphs` / `debug_graphs_fp16` 等历史临时目录未删除；
   - 可选：把跨模型对照扩展到更多 YOLO 变体（yolo11/yolo26n/x）或额外分割模型，但必须复用同一 `crossval` schema/门禁并保持 GT/缩放口径一致。
9. **可选健壮性/平台扩展**：跨平台运行时兼容（manifest `runtime_compat.platforms` 仅 `windows-x64`）；`SessionOptions.ANEConversionHint` 非 Apple 平台覆盖/验证；跨 ORT DLL 构建（cuda12/cuda13）的 CUDA strict-EP golden 扩展（Phase 11 矩阵只覆盖 CPU-only fp16 正向与旧版本拒绝）；各模型预处理重复清理（`edgecrafter/utils.go` 旧 `imagenetMeans/Stds` 死代码、`ltdetr` 归一化多路径统一等）。
10. **仓库遗留 TODO 项**：`doc/todo.md` 第 2 项 `MaskThreshold` 迁入 `ModelConfig`（8 个层级 / 9 个文件：`internal/config/config.go`、`internal/inference/models/yolo26.go`、`internal/api/handler_types.go`、`internal/api/model_handler.go`、`internal/store/model/model.go`、`internal/store/common/repository.go`、`internal/store/sqlite/migrate.go`、`internal/store/postgres/migrate.go`、`internal/inference/scanner.go`）仍未实施（位于兄弟仓库 `../raven-go`）。
11. **代码评审遗留项（`doc/code_review_report.md`）**：`edgecrafter/utils.go`、`rfdetr/utils.go` 重复预处理；早退路径 output value 泄漏（如 `yolo26/engine_pose.go:107-109`）；`vision/wevisone/engine.go` 缺少 `Destroy()`；GroundingDINO placeholder token IDs `int64(ch)+1000` 限制需在 README 说明。

## 6. 约束遵守与产物

- 未修改 `vendor/`、第三方 `include/` C 头文件、内置字体、模型、ONNX、权重、manifest、tokenizer JSON、`vision/wevisone` 生产代码或 `vision/vlm/eval`；只新增 `tools/vlm_m13/` 工具、报告/日志/文档与 CI 步骤。
- `ort` 保持零 CGO；`vision/vlm/eval` 纯 Go；共享 schema 包仅导入标准库与 `vision/vlm/eval`；未导入 `vlmbench_kit`，未修改兄弟仓库/结果文件。
- 新增文档 UTF-8 LF；历史文档 `doc/adr/README.md`、`doc/vlm_m5_report.md` 按原 CRLF 追加；历史报告/证据未改写。
- 测试使用 `t.TempDir()`，篡改报告断言使用 `mktemp -d` 并在断言后删除；工作区未留下本工具生成的临时目录；报告与日志作为预期证据保留在 `tools/vlm_m5/out/`。
- 未创建 git commit；工作区改动保持未提交状态。


## 7. Phase 14 状态注记（2026-12-29）

- **§5 第 1 项 mask decoder 内存/耗时根因：库层内存根因已完成**。`vision/vlm` 新增 `MaskDecodeChunkSize`（默认 8，Q<=8 保持历史单次 run，Q>8 连续分块并跨块复用 `cnn_image`/`premerge_features_*`）与独立 `MaskDecodeThreads`（仅 FP32 CPU mask decoder 会话）；真实模型验证 golden threads=8 `max_abs=7.45e-6`、分块 vs 逐块独立 `max_abs=0`、合成 Q=9 `[8,1]` 成功产出 9 个掩码。详见 ADR 0015 与 `doc/vlm_phase14_mask_decoder_chunking_parity_report.md`。
- **仍未完成（下一阶段首要项）**：本 Phase 13 工具 v1 的 `protocol.max_mask_boxes=8` 跳过策略保持不变，故 `phase13_crossval.json` 中 `ship.jpg` 仍为 49 框 0 mask + skip 原因；放开上限并重跑高 Q/ship、更新 schema/门禁/测试列为 crossval v2，同时继续评估降低 `cnn_image_size`/GPU/量化以降低 CPU 解码耗时。
- Phase 13 报告 §5 其余第 2–11 项（全量修订 GT 对照、真实标注数据集能力签署、4B、高分辨率/多模态、CUDA 量化、正式任务 API、评测工程化、健壮性/平台、仓库 TODO、代码评审遗留）仍未实施；最新完整清单见 `doc/vlm_phase14_mask_decoder_chunking_parity_report.md` §5。
## 8. Phase 15 状态注记（2026-12-29）

- **Phase 15 已完成 crossval v2**：新增独立版本化工具链 `tools/vlm_m15`（schema `m15-vlm-crossval-v2`，不改写本报告与 `tools/vlm_m13` v1 语义），协议显式记录 `max_mask_boxes=64` 安全阀、`mask_decode_chunk_size=8`、`mask_decode_threads=8`，记录 `vlm_mask_queries`/`vlm_mask_decode_ms`；真实 GPU 重跑 `examples,bench200 -limit 8`（7m25.888s）后 `ship.jpg` 49 框成功解码 49 mask、无 skip（`vlm_mask_decode_ms=324084.788`，约 5m24s），bench200 8/200 子集质量指标与本报告 §3 一致，vlm p50 从 15,594.347 ms 降至 9,719.714 ms。本报告 §5 第 1 项已关闭；最新剩余任务见 `doc/vlm_phase15_crossval_v2_highq_report.md` §5 与 ADR 0016，Phase 13 v1 报告 `phase13_crossval.json` 仍按历史 `max_mask_boxes=8` 保留 `ship.jpg` skip 记录。

## 9. Phase 16 状态注记（2026-12-29）

- **Phase 16 已完成 crossval v3 与全量修订 GT 框对照**：新增独立版本化 `tools/vlm_m16`（schema `m16-vlm-crossval-v3`，不改写本报告与 `tools/vlm_m13` v1）；协议新增 `mask_decode_mode`（`full`/`disabled`）与 `comparison_semantics.mask_scope`；完整运行 `examples,bench200,extra402,val602` 且 `-mask-decode disabled`（829 s），`val602` 602 图复用 `bench200∪extra402` 记录，报告 `phase16_crossval.json` SHA-256 `35047699...` 通过 v3 绑定门禁（`datasets=4 baselines=9`）。详见 ADR 0017 与 `doc/vlm_phase16_crossval_v3_boxonly_report.md`。
- **关闭项**：本报告 §5 第 2 项（全量修订 GT 对照）已以显式 box-only 方式完成；mask 质量全量对照仍待 mask decoder 优化后以 full 模式执行。
- **仍未实施**：mask decoder 延迟/图优化；全量 mask 质量对照；真实标注数据集与能力签署；Qwen3-VL-4B；高分辨率/多模态；CUDA 量化；正式任务 API/manifest 签署；评测工程化剩余项；健壮性/平台扩展；仓库遗留 TODO；代码评审遗留项。最新清单见 `doc/vlm_phase16_crossval_v3_boxonly_report.md` §5。
