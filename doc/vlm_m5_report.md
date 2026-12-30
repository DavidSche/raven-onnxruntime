# M5 实施报告（Qwen3-VL 通用生成适配、Detection/Capability 能力验收与上层封装）

- 日期：2026-12-23
- 后续迭代：本报告 §1–§8 为 M5 交付时点记录；M5 遗留收尾与 Phase 2 第一切片（lint v2/CI、gated 补强、整图框审计、IoBinding/KV 设备驻留）见 `doc/vlm_m6_report.md` 与本文 §9；测试计数、lint 命令与源码聚合哈希以 §9 为准。
- 基线提交：`git_head = 1aecd455a73625dccdafd29349e153011c651c19`（工作树为 dirty：在本轮 M5 之前已有与 VLM 无关的未提交改动；本报告只记录 M5 相关文件与证据）
- 机器工具链：`go1.26.2 windows/amd64`，`CGO_ENABLED=0`，24 逻辑 CPU / 约 31.8 GB RAM；GPU：NVIDIA GeForce RTX 4070 Ti，12282 MiB，驱动 621.47，CUDA 13.5.1 / cuDNN 9.29.0.40；ONNX Runtime 1.32.0（`RAVEN_ORT_LIB_PATH` 指向 CUDA 13 GPU 包）
- Python 环境：`../_vlm_m0/venv_m0/Scripts/python.exe`（Python 3.11；Python ORT wheel 仅有 `AzureExecutionProvider, CPUExecutionProvider`，CUDA 取证全部走 Go 运行时；`sys.path` 需加入 `E:\vlm_bench` 才能导入参考评测模块）；预处理逐像素对拍使用系统 `python` 3.10.11 + OpenCV 5.0.0（venv 无 cv2）。
- 设计依据：`doc/vlm_inference_design.md` §3.3（上层 API）、§5、§6.2（两套评测数据集）、§6.3（性能与稳定性）、§6.4（测试分层）、§7 M5
- 产物：`models/vlm/wevisone-vl-2b-onnx/`（FP32 正确性基线 + FP16 生产候选；本轮未修改 artifact 文件）
- manifest SHA-256：`41f1c64a1cb17ea644b097ad09a72ca67c647c00816046a5b827a4c589fb5f35`（`declared_files = 25`；`active_variant = "fp32"`；`verified_precisions = ["fp32","fp16"]`）
- **4B 权重阻塞**：本机仅有 `Qwen3-VL-4B-Instruct-FP8` 的 config/tokenizer 与一个未完成的 `.incomplete` blob（766 MB，无 safetensors）；HuggingFace 下载超时。Qwen3-VL-4B ONNX 无法导出或端到端运行，本报告如实记录该缺口，**不把 4B 退出项标记为通过**。

## 1. 结论

**M5 的 2B 能力验收、评测基础设施与通用 Qwen3-VL 适配代码已完成并通过验证；Qwen3-VL-4B 运行时退出项因权重不可得而阻塞。**

1. **Detection Benchmark（native 协议）完成全量验收**：在 `/e/vlm_bench` 参考预处理契约默认的 1280px 宽度（主口径）和 960px 宽度（低时延对照）下分别跑完 `val602`（602 张）与 `bench200`（200 张），Go CUDA strict-EP FP16 全量运行 `errors=0`、`format_clean_rate=100%`、全部 `finish_reason=stop`，无截断、无 OOM。1280 主口径：bench200 `P=70.37% R=97.02% F1=81.57%`（TP/FP/FN=228/96/7），val602 `P=57.77% R=96.26% F1=72.21%`（747/546/29）；960 对照：bench200 F1=81.14%，val602 F1=72.20%。两版完整分层见 §4.2/§4.3。
2. **VLM Capability Benchmark 完成 28 个用例与 5 项输出协议检查**：`27/28` 通过；唯一失败是合成空图中的 `count_0`（模型输出整图退化框 `red circles`）。严格 JSON/ResponseSyntax 判据的早期运行也归档为 23/28；报告明确区分 `manifest_verified` 任务（detection/segmentation/ocr 为 true）与探索性任务（referring/count_box/freeform 为 false）。4B 通用 VQA/描述能力未执行，记为缺口。
3. **通用 Qwen3-VL 适配落地**：`vision/vlm` 的 chat 模板单一真源 `BuildChatText`；manifest 放宽到通用 Qwen3-VL 几何（含 4B 的 `head_dim*heads != hidden_size`、可选 `obj_token_id`、KV heads 校验、`ModelDir`/`ModelInfo`）；`vision/qwen3vl` 薄封装完成 `config.json` ↔ manifest 契约校验、图像/纯文本单轮 chat 与生命周期透传，并用本地 2B Qwen3-VL 结构真实模型完成通用文本+图像生成验证；4B config 用纯 Go fixture 验证通过。
4. **上层 `vision/wevisone` 完成 Engine/Task 包装与评测导出**：`TaskRequest/TaskItem/TaskResult`、`NewWeVisOneEngine`、`RunTask`（Detect/Segment/OCR/Count 等）、`RunPrompt`、`ParseTaskItems`/`ParseDetectionResponse`、`VerifiedTasks`/`SupportsTask`；`vision/wevisone` 不导入 `vision/qwen3vl`。
5. **评测基础设施移植为纯 Go**：`vision/vlm/eval` 完成 JSON 解析（15 个与参考实现对拍用例）、IoU/贪心+匈牙利最优匹配、YOLO/bench200 数据加载、分层汇总与报告结构；Go `evalrunner` 保证 CUDA 证据来自 Go runtime。
6. **质量门禁**：`go build ./...`、`go vet ./...` 通过；`golangci-lint run --no-config` 在 M5 相关全部包 `0 issues`（含清理 `vision/vlm` 及 imageproc/tokenizer 既有 issue）；纯 Go 测试全绿（99 PASS / 7 SKIP / 0 FAIL）；真实模型 gated 测试通过（104 PASS / 2 SKIP / 0 FAIL，见 §4.1）。仓库 `.golangci.yml` 是 v1 格式而本机为 golangci-lint 2.5.0，本轮未改配置，统一使用 `--no-config` 记录该工具链差异；**后续 Phase 2 已迁移 v2 并全仓 `golangci-lint run ./...` → 0 issues，见 §9 与新报告**。
7. **基准预处理单一真源与逐像素对拍**：1280px area 缩放 + JPEG Q85 往返收敛到 `vision/vlm/eval/preprocess.go` 并接入 `evalrunner`；与 OpenCV 对拍 4 样本显示尺寸全一致、面积缩放差异 ≤1 码值，主要残差为 JPEG 编解码器（自然图 mean 0.63–1.43，高频合成图 3.33；全链 cosine ≥0.9987），已声明回归容差（§4.7）。空目标多提示词回归完成并新增 opt-in 整图退化框过滤（§4.8、ADR §3.7）。

**未达到的退出要求**：设计 §7 M5 退出项“至少 1 个 4B 变体在声明硬件/精度下可复现运行并报告指标”未达成（权重阻塞）；`<OBJ>` 数据集级准确率未单独计分（只在 capability `protocol/segmentation_obj` 与 golden 中验证 `<OBJ>` 数量/框匹配/语法）；真实场景 OCR/Referring/VQA 数据与 4B VQA 缺失；详见 §6、§7。

## 2. 交付物

### 2.1 新增/修改源码与工具

| 路径 | M5 变更说明 |
|---|---|
| `vision/vlm/chat.go` / `chat_test.go` | 新增通用 Qwen3-VL chat 模板构建 `ChatTextInput`/`BuildChatText`（system/user/image block/assistant 续写；拒绝用户 prompt 中的裸 `<\|image_pad\|>`）；`TestBuildChatText` 固化模板 golden 与错误分支 |
| `vision/vlm/manifest.go` | 支持 `ModelDir` 暴露；放宽 `head_dim*num_attention_heads == hidden_size`（支持 Qwen3-VL-4B 的 128×32≠2560 等结构）；`obj_token_id >= -1` 可选；新增 `num_key_value_heads exceeds num_attention_heads` 校验；保留 FP32/FP16 变体/strict EP 契约 |
| `vision/vlm/vlm.go` / `engine.go` | `ModelInfo()` 暴露已加载 manifest/config 几何与能力信息（供 `wevisone`/`qwen3vl` 校验/报告）；生命周期与已知生成逻辑不变 |
| `vision/wevisone/chat.go` | `BuildChatText` 别名与 `BuildGenerationChatText`；`EncodeChatPrompt` 统一 tokenize + image token 展开；依赖 `vision/vlm`，不导入 `vision/qwen3vl` |
| `vision/wevisone/eval.go` | `RunPrompt(ctx, img, userPrompt, gen)`（任意评测 prompt，强制 `gen.Prompt==""`）与 `ParseDetectionResponse`（JSON 契约，复用 `vlm/eval`） |
| `vision/wevisone/parse.go` | 原生 `<ref>/<box>/<OBJ>/<point>` 解析（`ParseTaskItems`/`ParsePoints`/`ResponseSyntaxOK`）与坐标范围/反向框校验；供任务层与检测评测共用 |
| `vision/wevisone/postprocess.go` / `engine.go` / `task_test.go` | 新增 opt-in 整图退化框守卫：`IsWholeImageBox`（覆盖率≥0.95 且四边距边界≤0.02）、`FilterWholeImageBoxes`、`TaskRequest.RejectWholeImageBoxes`（默认 false 保持官方解析语义）；纯 Go 单测覆盖真/假边界、点项保留与输入不修改 |
| `vision/wevisone/real_test.go` / `task_test.go` / `wevisone_test.go` | 真实模型测试改为 native 检测提示词（与发现的原生协议一致），记录解析 items；任务 API 校验与解析单测；相对 `RAVEN_VLM_MODEL_DIR` 在包工作目录下回退到仓库根解析 |
| `vision/qwen3vl/qwen3vl.go` / `qwen3vl_test.go` / `qwen3vl_real_test.go` | Qwen3-VL 薄封装：`Config` 嵌入 `vlm.Config` + `SystemPrompt`、`LoadModelConfig`、`EffectiveRope`、`ValidateModelConfig`（arch/model_type/token IDs/文本与视觉几何/deepstack/M-RoPE）、`Chat`/`GenerateText`、`Engine` 透传生命周期；4B config fixture 纯 Go 测试与 2B 真实模型 gated 测试 |
| `vision/vlm/eval/prompts.go` | `PromptV1`（参考 `/e/vlm_bench` 的检测 JSON 提示词）与 `PromptV2`（仅 A/B，明确禁止默认） |
| `vision/vlm/eval/parse.go` | 容错 JSON 框解析（fenced/flat/dict/loose/auto/去重/坐标校验/issue 统计），与参考 `parse.py` 对拍 |
| `vision/vlm/eval/metrics.go` | IOU（+1 像素参考约定）、`MatchPairs` greedy、`MatchPairsOpt` 匈牙利最大权匹配、PRF、分位数 |
| `vision/vlm/eval/dataset.go` | bench200 manifest 加载/路径解析、YOLO 标签加载与 class 过滤、图像文件枚举、数据集统计累加 |
| `vision/vlm/eval/summary.go` | `DetectionRecord`/`DetectionSummary`、`AggregateDetection`（整体/数量分桶/场景/scale/occlusion/crowd/priority/resolution/size recall/token 与耗时统计） |
| `vision/vlm/eval/eval_test.go` / `testdata/parse_parity.json` | 15 个解析对拍用例 + IOU/匹配/分位数/YOLO/manifest/文件枚举/汇总单测 |
| `vision/vlm/eval/preprocess.go` / `preprocess_test.go` | 基准预处理单一真源：`DefaultPreprocessWidth=1280`、`PreprocessJPEGQuality=85`、`BenchTargetSize`、`PreprocessBenchImage/Source/File`、`AreaResize`（separated area）、`RoundTripJPEG`；单测覆盖尺寸/默认宽度/错误分支/面积平均 |
| `tools/vlm_m5/evalrunner/main.go` | Go Detection Benchmark runner：native/json 协议、`-preprocess-width`（默认 1280）、`-progress-every`、GT/预测像素映射、分层报告、记录协议与运行环境；预处理改调 `eval.PreprocessBenchFile` 共享实现，删除重复实现 |
| `tools/vlm_m5/prepsample/main.go` / `tools/vlm_m5/03_preprocess_parity.py` | 分阶段导出 original/resized/final RGB 字节；与系统 Python 3.10 + OpenCV 5.0.0 参考 `imdecode→resize(INTER_AREA)→imencode(Q85)→imdecode` 做逐像素差异量化（输出 `m5_preprocess_parity.json`） |
| `tools/vlm_m5/blankregress/main.go` | 空目标/多提示词回归 runner：空白图与 count_0 上跑 detect(prompt=person/all objects/red circles) 与 count_box，记录 raw 响应/原始 items/整图框数/filtered 结果，并验证 `RejectWholeImageBoxes` 任务层端到端生效 |
| `tools/vlm_m5/capability/gen_fixtures.py` / `fixtures.json` / `fixtures/*.png` | 确定性合成能力集 19 张 PNG（OCR 4、Referring 2、Counting 5、VQA 1、Boundary 7；加 VQA/boundary 复用与 truncation 用例构成 28 个评测 case）；使用 `C:\Windows\Fonts\msyh.ttc` |
| `tools/vlm_m5/capability/main.go` / `main_test.go` | 能力评测 runner：28 cases（OCR/Referring/Counting/VQA/Boundary/Protocol）、`manifest_verified` 标记、5 项协议检查（empty_none/duplicate_native/duplicate_json/invalid_coordinate/stop_token）、汇总与 JSON 输出；纯 Go 单测 |
| `tools/vlm_m5/00_dataset_stats.py` | 从磁盘 YOLO 标签与 bench200 manifest 复算并写出 `m5_dataset_stats.json`（可复现） |
| `tools/vlm_m5/01_summarize_detection.py` | 从 evalrunner 报告抽取紧凑汇总（去掉 records，保留聚合指标与 finish/error 统计） |
| `vision/vlm/tokenizer/tokenizer_test.go` | gated tokenizer 测试的相对 `RAVEN_VLM_MODEL_DIR` 在包工作目录下回退到仓库根解析，避免 `go test ./vision/vlm/tokenizer` 误 Skip |
| `ort/ort_typed_test.go` / `ort/testdata/tiny_add_fp16.onnx`（及既有 `ort` 测试） | ORT 绑定测试覆盖 typed tensor/FP16 读写与输出元信息（纯 Go/ORT 库，无模型） |
| `vision/vlm/engine.go`、`sessions.go`、`manifest.go`、`engine_real_test.go`、`golden_npz_test.go`、`performance_real_test.go`、`proc_metrics_windows_test.go`、`toy_kv_test.go`；`vision/vlm/imageproc/rgb.go`、`imageproc_test.go`；`vision/vlm/tokenizer/tokenizer.go` | 清理 `golangci-lint` 既有 issue（errcheck 显式 `_ =`、tagged switch、错误字符串小写），不改变公共行为；`gofmt` 无差异 |

### 2.2 关键文件哈希（SHA-256）

```text
models/vlm/wevisone-vl-2b-onnx/manifest.json                 41f1c64a1cb17ea644b097ad09a72ca67c647c00816046a5b827a4c589fb5f35
tools/vlm_m5/out/m5_dataset_stats.json                       b0d8274124dee6b528699b8001042aa55521902f4cdf370bb5d6c7011f7f270f
tools/vlm_m5/out/m5_detection_native_960.json                bd8c6983d51e6b511f3232b87b1a227ae4122dfacd21a45228fd10df412e4bd6
tools/vlm_m5/out/m5_detection_960_summary.json               b464cf122dfe4fca173f6ebd408d24282020cc136b6a4fb9d1fa3cd9adaec191
tools/vlm_m5/out/m5_detection_native_1280.json               d38ea72ef10889876752207c5412e8023ffe8cebe479ae24ddd84806a7b30c81
tools/vlm_m5/out/m5_detection_1280_summary.json              e5e3d2be132fc27091c012a64d862c079f2802b8fc28490c02df19c200faa8c0
tools/vlm_m5/out/m5_capability.json                          1182a201089997cd8869ce9ad988a35153dc567c7f5c6bc03ae3d46f70895aeb
tools/vlm_m5/out/m5_capability_v1_strict_syntax.json         54f4f5dbada00e554ce6f85b04a44854bd3e397e1bbd0cc5bfc310af250252c2
tools/vlm_m5/capability/fixtures.json                        8f8f81d72c26b1c0f0427583bada548c517d4067c3bfb4ee02e62b3fc5a5da75
vision/vlm/eval/testdata/parse_parity.json                   1b6627d077521293955149e5bc9ead84158361224e2280c4c8c2d3f63bbe4308
tools/vlm_m5/out/m5_performance_fp16_clean.json              00518493cbd658f8b9e746aae378621d82681fb50554db24d2e5fcf3458c0cef
tools/vlm_m5/out/m5_performance_fp16_clean.log               1c2ffc24329128e8c262f8539993799aaecc7d6caf6dcbabf3f9844d890f0ecd
tools/vlm_m5/out/m5_performance_fp16.json                    937291fd462061e66057c69cba1c21d2d1fa568aadfcedf260983dcfb402ec8b
tools/vlm_m5/out/m5_performance_fp16.log                     850466982505fda079eebeafaece44e491f229379e528623f8b887dd7cd443e5
tools/vlm_m5/out/m5_diag_load_nohash.json                    948834c00a933783489d637d2dd8a8575377b2825c6a9fca25e393efcb08d774
tools/vlm_m5/out/m5_diag_decode.json                         9dae805e569d50dc313b1e5f61bf50dac2c6b3c87e81aa484bb0f6c7ad85d217
tools/vlm_m5/out/m5_preprocess_parity.json                 92e1e431e0dafe0707fda4a6e801edf87f8d63081426bc008fe38fb5446f87d2
tools/vlm_m5/out/m5_blank_prompt_regression.json          530783f629f44d003e921cc868514789955775fcb122f1683206a1027713b252
tools/vlm_m5/out/m5_blank_prompt_regression.log           1a86a29a7cf75c6e14e07b1144014be8c93aeb339f103b93e70ece528b34eb57
tools/vlm_m5/out/m5_go_test_pure.log                         a477d5d4db287e48b9a36f99fa0b04c35b2fae7f87dc4da9ab3ca0cbeadb7ab5
tools/vlm_m5/out/m5_go_test_real.log                         990686f108ce2748543d48a34a8d146fddbab93dfee04417147068ea29425e09
tools/vlm_m5/out/m5_1280_gpu_samples.csv                     f857d3848019813e146687103b8dbbb1e431d0749c1d064da5112f7b6bbfac8f
tools/vlm_m5/out/m5_detection_native_1280_progress.log       3c4d8d17b2eac6f2a3fcf658604a8cc05e6f97aefc42828293baf4c2bd1cd056
tools/vlm_m5/out/m5_source_manifest.txt                     4da4bf3114b449f2ba5daa641425469b05f800f6557a99544d3dcc5b0b40e5d0
```

M5 涉及四个包（`vision/vlm/...`、`vision/wevisone/...`、`vision/qwen3vl`、`tools/vlm_m5`）全部 `.go`/`.py` 源码与测试（不含 `testdata`/`fixtures`/`out` 二进制或 JSON 产物）：**Phase 2 更新后** `files=66, lines=18,701, aggregate_sha256=0fc8d5db825a1421d7eab77f2acfecc61c1294e1418153dd6552284746786045`（M5 交付时点为 `files=63, lines=17,628, aggregate_sha256=9ca652b1…`；逐文件清单见 `tools/vlm_m5/out/m5_source_manifest.txt`；聚合方式为按路径排序后对每文件 SHA-256 十六进制串换行拼接再 SHA-256，见 §8 复现脚本 `02_hash_sources.py`）。

## 3. 关键决策（ADR）

### 3.1 检测输出协议：native 为主口径，JSON PROMPT_V1 仅作对照

**背景**：`/e/vlm_bench` 参考实现使用 `PROMPT_V1` 要求模型输出 JSON `{"count":N,"boxes":[...]}`。实测 WeVisOne-VL-2B 在该 prompt 下仍回答其训练时的原生协议 `<ref>...</ref><box>...</box>`，导致 JSON 解析器得到 0 个框（`fmt=none, issues=['no_box_array']`）。相反，原生检测任务提示 `Locate all the instances that match the following description: person.` 与 `ParseTaskItems` 能稳定解析。

**决策**：
- Detection Benchmark 主证据固定为 `-protocol native`：`TaskDetection(Query="person")` + `ParseTaskItems`，归一化 `0..1000` 坐标还原到原图像素；GT 仍来自 YOLO class 0 像素框。
- JSON `PROMPT_V1` 保留为契约/历史对照（`-protocol json`），明确不作为 WeVisOne 默认，也不得据此选择 `PROMPT_V2`（M3 已记录 V2 F1 退化）。
- 原生协议重复框**不去重**（与官方 `parse_seg_boxes` 一致）；JSON 解析器去重；该差异在 `protocol_checks` 中显式固化（`TestProtocolChecksPass`）。
- 反例记录：早期评测曾把 greedy 匹配误标为 optimal，已修正为 `primary_match=opt` 且报告中同时保留 greedy；960 结果中两种匹配恰好同值，仍保留双口径。

### 3.2 预处理分辨率与显存包络

- 参考 `/e/vlm_bench` 契约：仅当原图宽度 > `-preprocess-width` 时按面积插值缩放到指定宽度，再 JPEG Q85；默认 `1280`。本轮已将整条预处理收敛到 `vision/vlm/eval/preprocess.go` 单一真源，并用系统 Python/OpenCV 对拍量化差异（详见 §4.7）：Go 面积缩放与 OpenCV `INTER_AREA` 差异 ≤1 码值，主要残差来自 JPEG 编解码器（自然图 mean_abs 0.6–1.4，高频合成图 3.33；全链路 cosine ≥0.9987），未改动生产管线，容差与结论已归档。
- 960 与 1280 均全量跑通（见 §4）；1280px 宽度输入在 16:9 数据上产生 `image_tokens p50 = 510`（960）→ `920`（1280），`errors=0`、无 `bad allocation`/OOM。
- **与 M4 §5.7 “≤1216×1216 安全”的关系澄清**：M4 limits 测的是**方形** `W×W` 输入，1280×1280 产生约 1444 个 image tokens 并在 decoder prefill 分配 499 MB 失败；M5 的 1280 宽输入实际为 1280×~720/736，像素面积与 image token 数（920）均低于 1216×1216 方形（≈1444 tokens），因此显存包络的约束量是**图像像素/image tokens 总量**而不是单一宽度。M5 不据此宣称 1280×1280 方形安全。
- 早期 1216/1280 的 `bad allocation` 已定位为同机另一 GPU 竞争任务（`run_prompt_exp.py`）所致；竞争结束后单图 1280 native 实测成功，随后完成全量 1280 运行。保留 `m5_detection_json_1216_contended_fail.json` 作为该排查过程记录，不作为模型/显存失败证据。

### 3.3 Capability 判据与 `manifest_verified` 边界

- WeVisOne-VL-2B manifest 仅声明验证任务 `detection/segmentation/ocr`；capability 用例对这些任务标 `manifest_verified=true`，对 `referring/count_box/freeform` 标 `false` 并走通用 `Generate`/`RunPrompt` 路径，报告明确标注为**探索性**，不宣称 manifest 能力。
- Counting 用例的 pass 判据经 ADR 调整为**解析框数 == 期望数量**；严格 `ResponseSyntaxOK` 单独记录且允许 false（模型常在 `</box>` 后追加 `Total number: N` 文本）。两版报告均归档：`m5_capability_v1_strict_syntax.json`（23/28，严格语法）与最终 `m5_capability.json`（27/28，计数判据）。
- Boundary 用例主要验证“不崩溃、协议语法有效、空图不应出框”的鲁棒性，不等价于真实场景语义准确率；报告不把 boundary 11/11 解读为语义全对。
- 空图/空目标发现：golden `blank_empty_320x192` 在检测提示下出现整图退化框 `<box><0><1><1000><1000></box>`（`task_boxes [[0.0,0.001,1.0,1.0]]`、`parse_seg_boxes []`）；最终 capability 的 `TaskDetection(Query="person")` 对空白图输出 `<box>none</box>`，但探索性 `count_box` 的 `count/count_0` 仍输出整图框并判失败。说明空图行为**依赖提示词任务**，不能只靠单一 fixture 断言；该风险记录在 §6.2 覆盖缺口。

### 3.4 数据集口径：以本地文件为准并记录文档差异

- 设计文档 §6.2 写 val602 为“602 张 / 1264 个 person 实例 / 42 张空图”；实际磁盘（`D:\D6-45\20260704_D6_0405-yolo-split\val`）为 **602 张 / 776 实例 / 123 个空标签文件**（classes 全为 0）。
- bench200 manifest 实际为 200 条 / **235 GT 框** / **33 张空 GT 图**，场景 `H01=66,H02=126,H03=8`，无缺失图片。
- 决策：不修改原数据集，以本地标注为权威并在 `m5_dataset_stats.json` 与报告中显式记录差异；所有指标均基于上述实际 GT 计算。

### 3.5 Qwen3-VL 通用适配与 4B 阻塞

- 通用化集中在 `vision/vlm` 与 `vision/qwen3vl`：manifest 放宽 4B 必需的几何契约、保留严格校验；chat 模板只由 `vlm.BuildChatText` 维护，`wevisone` 与 `qwen3vl` 共用，避免模板漂移；`vision/wevisone` 不导入 `vision/qwen3vl`（设计 §1 约束）。
- 本地 Qwen3-VL-4B config（`Qwen3VLForConditionalGeneration`、hidden 2560/36 层/32 heads/8 KV/head_dim 128/vocab 151936、vision hidden 1024/depth 24/merge 2/out 2560/deepstack `[5,11,17]`、`rope_parameters`/`rope_scaling`（规范化后 `mrope_interleaved:true, mrope_section:[24,20,20]`））通过纯 Go 校验 fixture。
- 4B ONNX 权重缺失且网络超时，无法导出/对拍/运行；报告在 capability `runtime.qwen3vl_4b_blocker` 与 §6 记录，不伪造指标。`vision/qwen3vl` 的通用 wrapper 已用本地 2B Qwen3-VL 结构真实模型验证文本与图像 chat 路径。

### 3.6 Lint 工具链

- M5 时点仓库 `.golangci.yml` 为 golangci-lint v1 格式，本机为 v2.5.0，直接运行会因配置版本不兼容失败；M5 交付时统一使用 `golangci-lint run --no-config <包路径>`，并清理 M5 包及依赖子包中全部既有 issue（含 `vision/vlm` 17 项及 imageproc/tokenizer 3 项），结果为 `0 issues`。**Phase 2 后续已完成迁移**：`.golangci.yml` 改为 v2 格式，以 `staticcheck: checks: [all, -SA1019, -ST*]` 保持 v1 语义并排除 `examples/`；CI 固定 `golangci-lint-action@v7` + `v2.5.0` 并新增 VLM 纯 Go 测试步骤；`golangci-lint run ./...` 全仓 **0 issues**（见 `doc/vlm_m6_report.md` §2.4/§4.1）。

### 3.7 整图退化框后处理：opt-in 过滤，不改变默认解析语义

- 多提示词空图回归（§4.8）确认：空白图/`count_0` 在 `all objects`、`count_box` 等提示下会输出 `<0><1><1000><1000>` 或 `<0><0><1000><1000>` 整图退化框；而在 `person`/`red circles` 检测提示下输出 `<box>none</box>`。空目标行为依赖提示任务，单一 fixture 无法覆盖。
- 决策：新增 `vision/wevisone.IsWholeImageBox`（归一化框四边距边界 ≤0.02 且面积覆盖 ≥0.95 才算整图框；越界/反向/点项不匹配）与 `FilterWholeImageBoxes`，并通过 `TaskRequest.RejectWholeImageBoxes` 提供 **opt-in** 开关，默认 `false` 保持与官方 `wevisone_vl` 解析逐行兼容；`Detect`/`RunTask` 在开关开启时过滤整图框并保留非整图框与点项。
- 默认策略不擅自变更：是否将过滤设为默认、是否对 counting 任务加入拒识/重试策略需结合真实空图与多类别数据另行评估（列入 §7.1 剩余任务）。纯 Go 单测 `TestWholeImageBoxPostprocess` 覆盖阈值与任务层开关，真实端到端验证见 §4.8。

## 4. 验证记录

### 4.1 测试与静态检查

- 纯 Go 零 CGO 测试（未设置 `RAVEN_VLM_MODEL_DIR`/`RAVEN_ORT_LIB_PATH`/`RAVEN_VLM_BENCH`，gated 真实用例 Skip）：`go test -v -count=1 ./vision/vlm/... ./vision/wevisone ./vision/qwen3vl ./tools/vlm_m5/... ./ort` 全部通过（99 PASS / 7 SKIP / 0 FAIL；日志 `tools/vlm_m5/out/m5_go_test_pure.log`，含 `eval`/`imageproc`/`mrope`/`tokenizer` 子包及新增 `TestPreprocessBench*`/`TestBenchTargetSize`/`TestWholeImageBoxPostprocess`）；仓库 `examples` 包依赖外部示例模型/视频，不属于 M5 门禁范围，未纳入本次日志。
- `go build ./...`、`go vet ./...`、`gofmt -l`（无输出）通过。
- `golangci-lint run --no-config ./vision/vlm/... ./vision/wevisone/... ./vision/qwen3vl/... ./tools/vlm_m5/... ./ort/...` → `0 issues`。
- 真实模型 gated 测试（CUDA strict EP、FP16、`RAVEN_VLM_SKIP_HASH=1`，相对 `RAVEN_VLM_MODEL_DIR`）：**104 PASS / 2 SKIP / 0 FAIL**（`vision/vlm` 包含 `TestRealModelGoldenGenerate`、`TestRealModelExecutionPolicies`；`vision/wevisone` `TestRealWeVisOneTaskLayer`；`vision/qwen3vl` `TestRealModelQwen3VLThinWrapper`；修复相对模型目录解析后 tokenizer 3 项与 `TestEncodeChatPromptGolden` 不再误 Skip；`ort` 真实绑定/FP16 tensor 测试通过。2 个 SKIP 是未设置 `RAVEN_VLM_BENCH` 的 `TestRealModelPerformanceBaseline` 与仅 macOS 的 CoreML Apple 成功路径）
- 完整日志：`tools/vlm_m5/out/m5_go_test_pure.log`、`tools/vlm_m5/out/m5_go_test_real.log`。

### 4.2 Detection Benchmark（native，960px 宽度，低时延对照）

产物：`tools/vlm_m5/out/m5_detection_native_960.json`（哈希 `bd8c6983…`），紧凑汇总：`m5_detection_960_summary.json`。960 用于观察降采样代价；与参考契约一致的 1280 主结果见 §4.3。运行环境：`policy=require_gpu`、`variant=fp16`、`dtype=float16`、`provider=cuda`、`strict_ep=true`、ORT 1.32.0；预处理宽度 960、JPEG Q85、`max_new_tokens=300`、temperature=0，native 协议。

| 数据集 | n | GT | Pred | 最优匹配 P/R/F1 | TP/FP/FN | Greedy F1 | Count exact | Count MAE | Empty GT/Pred | Format clean | Errors |
|---|---:|---:|---:|---|---|---:|---:|---:|---|---:|---:|
| bench200 | 200 | 235 | 327 | 69.72% / 97.02% / **81.14%** | 228/99/7 | 81.14% | 64.0% | 0.46 | 33 / 8 (4.0%) | 100.0% | 0 |
| val602 | 602 | 776 | 1271 | 58.14% / 95.23% / **72.20%** | 739/532/37 | 72.20% | 48.3% | 0.83 | 123 / 20 (3.3%) | 100.0% | 0 |

**分层指标（optimal 匹配；除 GT/Pred/样本数外为 P/R/F1）**

bench200：
- 数量桶：`0`: n=33, gt=0, pred=32, P/R/F1=0/0/0, exact=24.2%, empty_pred=8/33；`1`: n=113, gt=113, pred=155, 71.0/97.3/82.1, exact=71.7%；`2-3`: n=53, gt=118, pred=136, 83.8/96.6/89.8, exact=71.7%；`4-7`: n=1, gt=4, pred=4, 100/100/100, exact=100%。
- 场景：`H01`: n=66, gt=79, pred=108, 69.4/94.9/80.2, exact=62.1%；`H02`: n=126, gt=146, pred=205, 69.8/97.9/81.5, exact=65.1%；`H03`: n=8, gt=10, pred=14, 71.4/100/83.3, exact=62.5%。
- Scale：`far`: n=10, gt=15, pred=22, 54.5/80.0/64.9, exact=40.0%；`mid`: n=37, gt=51, pred=65, 73.8/94.1/82.8；`near`: n=120, gt=169, pred=208, 80.8/99.4/89.1, exact=76.7%；`none`: n=33（空图）。
- Occlusion：`严重`: n=18, gt=45, pred=49, 89.8/97.8/93.6；`明显`: n=6, gt=15, pred=17, 82.4/93.3/87.5；`轻`: n=5, gt=10, pred=12, 83.3/100/90.9；`无`: n=171, gt=165, pred=249, 64.3/97.0/77.3（含 33 张空图导致低 P）。
- Crowd：`0`: n=33（空图，pred=32）；`1`: n=113, gt=113, pred=155, 71.0/97.3/82.1；`2-3`: n=53, gt=118, pred=136, 83.8/96.6/89.8；`4+`: n=1, gt=4, pred=4, 100/100/100。
- Priority：`normal`: n=165, gt=159, pred=238, 65.5/98.1/78.6；`priority`: n=35, gt=76, pred=89, 80.9/94.7/87.3。
- Resolution（原图长边）：`1025-1920`: n=177, gt=202, pred=276, 71.0/97.0/82.0；`>1920`: n=23, gt=33, pred=51, 62.7/97.0/76.2。
- Size recall（GT 框相对高度，optimal）：small (<0.10) 2/3=66.7%；medium (0.10–0.25) 44/49=89.8%；large (>=0.25) 182/183=99.5%。
- 协议/生成：`parse_fmt_counts={"native":200}`、`parse_issues={}`、`finish=stop` 200/200、`truncated=0`、`errors=0`；image tokens 恒 510，prompt tokens 恒 544；generated tokens mean 13.3 / p50 10 / p95 25 / max 30；preprocess p50 126.7ms、prefill p50 740.6ms、decode p50 2055.0ms、wall p50 3122.0ms / p95 7190.1ms；decode 平均 4.79 tok/s（排除首 token）。

val602：
- 数量桶：`0`: n=123, gt=0, pred=163, P/R/F1=0/0/0, exact=16.3%, empty_pred=20/123；`1`: n=266, gt=266, pred=437, 58.6/96.2/72.8, exact=59.8%；`2-3`: n=198, gt=445, pred=595, 71.1/95.1/81.3, exact=52.5%；`4-7`: n=15, gt=65, pred=76, 78.9/92.3/85.1, exact=53.3%。
- Resolution：`1025-1920`: n=392, gt=429, pred=710, 58.7/97.2/73.2, exact=51.3%；`>1920`: n=210, gt=347, pred=561, 57.4/92.8/70.9, exact=42.9%。
- Size recall：small 21/35=60.0%；medium 294/316=93.0%；large 424/425=99.8%。
- 协议/生成：`parse_fmt_counts={"native":602}`、`parse_issues={}`、`finish=stop` 602/602、`truncated=0`、`errors=0`；image tokens 恒 510，prompt tokens 恒 544；generated tokens mean 15.6 / p50 15 / p95 25 / max 50；preprocess p50 115.3ms、prefill p50 256.7ms、decode p50 1087.5ms、wall p50 1501.4ms / p95 2520.6ms；decode 平均 12.72 tok/s（排除首 token）。
- val602 的 `scene/scale/occlusion/crowd` 分组为空（数据集无这些标注），仅 `priority`（normal=全部 602）与 `resolution` 有值；已在 §6.2 覆盖缺口记录。

### 4.3 Detection Benchmark（native，1280px 宽度，主口径）与 960 对比

产物：`tools/vlm_m5/out/m5_detection_native_1280.json`（哈希 `d38ea72ef10889876752207c5412e8023ffe8cebe479ae24ddd84806a7b30c81`），汇总：`m5_detection_1280_summary.json`。运行：`-protocol native -preprocess-width 1280`，其余同 §4.2。

运行环境与 §4.2 相同（FP16、CUDA strict EP、ORT 1.32.0、`policy=require_gpu`、`max_new_tokens=300`、temperature=0、native 协议、预处理宽度 1280、JPEG Q85）。

| 数据集 | n | GT | Pred | 最优匹配 P/R/F1 | TP/FP/FN | Greedy F1 | Count exact | Count MAE | Empty GT/Pred | Format clean | Errors |
|---|---:|---:|---:|---|---|---:|---:|---:|---|---:|---:|
| bench200 | 200 | 235 | 324 | 70.37% / 97.02% / **81.57%** | 228/96/7 | 81.57% | 64.5% | 0.45 | 33 / 11 (5.5%) | 100.0% | 0 |
| val602 | 602 | 776 | 1293 | 57.77% / 96.26% / **72.21%** | 747/546/29 | 72.21% | 47.7% | 0.87 | 123 / 28 (4.6%) | 100.0% | 0 |

**分层指标（optimal 匹配；除 GT/Pred/样本数外为 P/R/F1）**

bench200：
- 数量桶：`0`: n=33, pred=29, empty_pred=11, exact=33.3%；`1`: n=113, gt=113, pred=154, 71.4/97.3/82.4, exact=69.9%；`2-3`: n=53, gt=118, pred=137, 83.2/96.6/89.4, exact=71.7%；`4-7`: n=1, gt=4, pred=4, 100/100/100, exact=100%。
- 场景：`H01`: n=66, gt=79, pred=109, 68.8/94.9/79.8, exact=62.1%；`H02`: n=126, gt=146, pred=201, 71.1/97.9/82.4, exact=65.9%；`H03`: n=8, gt=10, pred=14, 71.4/100/83.3, exact=62.5%。
- Scale：`far`: n=10, gt=15, pred=23, 52.2/80.0/63.2, exact=30.0%；`mid`: n=37, gt=51, pred=64, 73.4/92.2/81.7, exact=64.9%；`near`: n=120, gt=169, pred=208, 81.3/100/89.7, exact=75.8%；`none`: n=33, pred=29。
- Occlusion：`严重`: n=18, gt=45, pred=49, 89.8/97.8/93.6；`明显`: n=6, gt=15, pred=17, 82.4/93.3/87.5；`轻`: n=5, gt=10, pred=12, 83.3/100/90.9；`无`: n=171, gt=165, pred=246, 65.0/97.0/77.9。
- Crowd：`0`: n=33；`1`: n=113；`2-3`: n=53；`4+`: n=1, gt=4, pred=4, 100/100/100。
- Priority：`normal`: n=165, gt=159, pred=234, 66.7/98.1/79.4, exact=64.2%；`priority`: n=35, gt=76, pred=90, 80.0/94.7/86.7, exact=65.7%。
- Resolution：`1025-1920`: n=177, gt=202, pred=273, 71.8/97.0/82.5, exact=66.7%；`>1920`: n=23, gt=33, pred=51, 62.7/97.0/76.2, exact=47.8%。
- Size recall：small 2/3=66.7%；medium 43/49=87.8%；large 183/183=100%。
- 协议/生成：`parse_fmt_counts={"native":200}`、`parse_issues={}`、`finish=stop` 200/200、`truncated=0`、`errors=0`；image tokens mean 915.4 / p50 920 / min 880 / max 920；prompt tokens mean 949.4 / p50 954 / min 914 / max 954；generated tokens mean 13.21 / p50 10 / p95 25 / max 30；preprocess p50 113.2ms、prefill p50 550.6ms、decode p50 1122.7ms（max 3432.1ms）、wall p50 1869.5ms / p95 2644.5ms；decode 平均 10.53 tok/s（排除首 token）。

val602：
- 数量桶：`0`: n=123, pred=166, empty_pred=28, exact=22.8%；`1`: n=266, gt=266, pred=447, 57.7/97.0/72.4, exact=57.9%；`2-3`: n=198, gt=445, pred=598, 71.7/96.4/82.3, exact=50.0%；`4-7`: n=15, gt=65, pred=82, 73.2/92.3/81.6, exact=40.0%。
- Resolution：`1025-1920`: n=392, gt=429, pred=724, 57.6/97.2/72.3, exact=52.3%；`>1920`: n=210, gt=347, pred=569, 58.0/95.1/72.1, exact=39.0%。
- Size recall：small 24/35=68.6%；medium 298/316=94.3%；large 425/425=100%。
- 协议/生成：`parse_fmt_counts={"native":602}`、`parse_issues={}`、`finish=stop` 602/602、`truncated=0`、`errors=0`；image tokens mean 906.0 / p50 920 / min 880 / max 920；prompt tokens mean 940.0 / p50 954 / min 914 / max 954；generated tokens mean 15.83 / p50 15 / p95 30 / min 7 / max 50；preprocess p50 153.8ms、prefill p50 583.7ms、decode p50 1513.9ms（max 4716.9ms）、wall p50 2332.3ms / p95 3546.7ms；decode 平均 9.66 tok/s（排除首 token）。
- 与 960 相同，val602 的 `scene/scale/occlusion/crowd` 为空（仅 `priority` 与 `resolution` 有值）。

**分辨率权衡（1280 vs 960）**：**精度**：1280 相对 960 的整体 F1 基本持平（bench200 81.14%→81.57%，+0.43pt；val602 72.20%→72.21%，+0.01pt），但召回略升、精确率略降：
- val602：Recall 95.23%→96.26%（FN 37→29），Precision 58.14%→57.77%（FP 532→546）；小/中/大目标召回 60.0%/93.0%/99.8%→68.6%/94.3%/100%；空图误出框率 3.3%→4.6%（20→28/602）。
- bench200：Recall 97.02% 持平，Precision 69.72%→70.37%（FP 99→96），空图误出框率 4.0%→5.5%（8→11/200）。

**成本**：1280 的 image tokens p50 从 510 增至 920（约 1.8×；均值 915.4/906.0，范围 880–920），prompt tokens p50 从 544 增至 954；val602 同口径下 prefill p50 256.7→583.7ms（2.27×）、decode p50 1087.5→1513.9ms（1.39×）、wall p50 1501.4→2332.3ms（+55.4%），decode 平均吞吐 12.72→9.66 tok/s。bench200 的 1280 wall p50（1869.5ms）反而低于 960 记录（3122.0ms），但 960 的 bench200 耗时明显高于同 run 的 val602（1501.4ms），而 1280 下 bench200 低于 val602；两次运行的跨数据集耗时不可直接对比（960 bench200 受当时运行/GPU 状态影响），**只采用同一数据集 960 vs 1280 的精度与 token 变化做结论，不据此宣称 1280 更快**。
**资源**：1280 全量运行期间采样 589 次（1309s），整卡 `memory.used` 8625–8788 MiB（均值 8691.5 MiB），GPU util 平均 49.0%/峰值 100%；运行结束后空闲基线 715 MiB，故进程模型+推理占用约 7.9–8.1 GiB（整卡读数含桌面/其他进程，未用 ORT 内部分配统计）。1280 宽输入面积/image tokens 低于 1216×1216 方形（§3.2），与 M4 “方形 ≤1216×1216”包络不矛盾。

### 4.4 VLM Capability Benchmark 与协议检查

产物：`tools/vlm_m5/out/m5_capability.json`（哈希 `1182a201…`）与严格语法历史版 `m5_capability_v1_strict_syntax.json`（哈希 `54f4f5db…`）。环境：WeVisOne-VL-2B、`policy=require_gpu`、`variant=fp16`、CUDA strict EP、模型加载 13,841ms；fixtures 来自 `tools/vlm_m5/capability/gen_fixtures.py`（确定性合成，manifest 哈希 `8f8f81d7…`）。

| 类别 | 用例数 | 通过 | 覆盖内容 |
|---|---:|---:|---|
| OCR | 4 | 4 | 正常中文印刷体、小字、旋转、低对比度；要求语法有效 + 期望文本子串 + 至少一个有效框 |
| Referring | 2 | 2 | 双目标指代、属性区分（IoU≥0.3，探索性 `manifest_verified=false`） |
| Counting | 5 | 4 | 0/1/3/6/12 红圆，解析框数==期望数（探索性）；失败：`count/count_0` 输出整图框 |
| VQA | 1 | 1 | 合成图形+文本描述，非空且关键词命中（探索性） |
| Boundary | 11 | 11 | 暗光/过曝/密集/极端长宽比/32×32 与 1280×960 分辨率/空图/OCR 边界/截断 prompt/max_new_tokens=8；自合成；其中 blank 要求空输出，其余主要验证无崩溃+语法有效（语义准确率未计分） |
| Protocol | 2 | 2 | `detection_native`（`TaskDetection` 原生语法/items>0/finish=stop）与 `segmentation_obj`（每个 `<OBJ>` 产生一框且数量一致、finish=stop） |

- 汇总：total 28 / pass 27；唯一失败 `count/count_0`（`response_syntax_ok=false`，解析 1 框 0..1000 整图，期望 0）。counting 其余用例均通过框数判据，但严格语法均为 false（尾部 `Total number: N.`）；因此严格语法版为 23/28，最终报告把语法与计数正确性分开记录（ADR §3.3）。
- 5 项 `protocol_checks` 全部 pass：`empty_none`（`<box>none</box>` → 0 items, syntax=true）、`duplicate_native`（保留 2 框，与官方 `parse_seg_boxes` 一致）、`duplicate_json`（JSON 去重为 1 框，count=2）、`invalid_coordinate`（越界/非法坐标 syntax=false）、`stop_token`（真实生成在 WeVisOne EOS `151645` 处停止，`finish_reason=stop`）。
- 归档说明：`m5_capability.json` 的 `notes` 保留了生成时点“qwen3vl 仅纯 Go 测试覆盖”的描述；其后新增的 `vision/qwen3vl` 真实模型 gated 测试结果见 §4.1（不修改既有能力产物哈希）。
- 能力结论仅限合成集与 2B 已验证任务；4B 通用 VQA/描述未运行（见 §6.2）。

### 4.5 数据集统计与 manifest 校验

- `tools/vlm_m5/out/m5_dataset_stats.json`（哈希 `b0d82741…`），由 `tools/vlm_m5/00_dataset_stats.py` 从磁盘复算：val602 602 图/602 标签/776 实例/123 空标签/扩展名 `.jpeg=392,.jpg=201,.png=9`/stem 不匹配 0；bench200 200 条/235 GT/33 空 GT/场景 `H01=66,H02=126,H03=8`/缺图 0。记录与设计文档宣称的 1264 实例/42 空图差异。
- 本轮未修改 `models/vlm/wevisone-vl-2b-onnx/manifest.json` 或模型图文件；manifest 哈希保持 `41f1c64a…`，`declared_files=25`。`08_verify_artifact.py` 复核结果：`pass=true`，`errors=[]`，manifest SHA-256 `41f1c64a…`，`declared_files=25`，6 份 L1–L5 校验报告全部 `pass=true`

### 4.6 仓库内其他 M5 产物（探索/校准，非主证据）

| 产物 | 用途/说明 |
|---|---|
| `tools/vlm_m5/out/m5_detection_native_640_limit1.json` | 640px 单图校准/退化对照（非全量） |
| `tools/vlm_m5/out/m5_detection_native_1280_limit1.json` | 竞争解除后 1280 单图 smoke |
| `tools/vlm_m5/out/m5_detection_json_960_limit1.json` | JSON PROMPT_V1 协议不符证据（pred=0/`no_box_array`） |
| `tools/vlm_m5/out/m5_detection_json_1216_contended_fail.json` | GPU 竞争期间 `bad allocation` 排查记录（已解除，不作失败结论） |
| `tools/vlm_m5/out/m5_capability_v1_strict_syntax.json` | 严格 `ResponseSyntaxOK` 判据历史运行（23/28），与最终判据版本并列归档 |
| `tools/vlm_m5/out/m5_preprocess_parity.json` | Go 预处理与 OpenCV 参考逐像素对拍（4 样本，§4.7） |
| `tools/vlm_m5/out/m5_blank_prompt_regression.json` / `.log` | 空目标多提示词回归与 opt-in 整图框过滤端到端验证（6 用例，§4.8） |

### 4.7 评测预处理逐像素对拍（Go vs OpenCV）

产物：`tools/vlm_m5/out/m5_preprocess_parity.json`（哈希 `92e1e431…`）。实现：`vision/vlm/eval/preprocess.go` 作为唯一生产预处理实现；`tools/vlm_m5/prepsample` 分阶段导出 `original.rgb`/`resized.rgb`/`final.rgb` 与尺寸；`tools/vlm_m5/03_preprocess_parity.py` 用系统 Python 3.10.11 + **OpenCV 5.0.0**（venv 无 cv2）按参考契约 `cv2.imdecode(IMREAD_COLOR) → cv2.resize(INTER_AREA, width=1280 if wider) → cv2.imencode(.jpg, Q85) → cv2.imdecode` 生成对照并计算 8-bit RGB 码值差。

样本 4 个：bench200 原图 1920×1088（`04-H01-01-000004.jpeg`）、bench200 原图 2560×1440（`04-H01-01_20260209141753619_1_1.jpg`）、M1 `wide_2obj_640x320.png`（不缩放）、确定性合成 `1921×1081` PNG（非整除比例 1280×720）。

| 阶段 | max abs（码值） | mean abs 最大值 | 最小 cosine | 结论 |
|---|---:|---:|---:|---|
| decode（Go `image.Decode` vs cv2） | 46 | 0.521 | 0.999952 | JPEG 解码器 IDCT/色度舍入差异；PNG 为 0 |
| resize_isolated（同一 Go 解码像素） | 1 | 0.00035 | 0.99999999 | Go 分离式 area 与 OpenCV `INTER_AREA` 仅整数舍入差 |
| JPEG isolated（同一 Go 缩放像素 Q85 往返） | 96（合成高频图） | 3.331 | 0.998698 | 差异主要来自 Go stdlib 与 OpenCV JPEG 编解码器；自然图 mean 0.63–0.89，合成高频图 3.33 |
| full_pipeline（Go 全链 vs cv2 全链） | 96 | 3.331 | 0.998698 | 自然图 mean 0.63–1.43 / cosine ≥0.9998；合成高频图最差 mean 3.33 / cosine 0.9987 |

各样本 full_pipeline mean_abs / cosine：bench200 1920×1088 = 1.429 / 0.999816；bench200 2560×1440 = 1.177 / 0.999835；M1 640×320 = 0.630 / 0.999938；合成 1921×1081 = 3.331 / 0.998698。尺寸与缩放网格全部一致（1920×1088→1280×725、2560×1440→1280×720、1921×1081→1280×720、640×320 不缩放），且图像 token 数与检测运行一致（1280 宽 p50 920）。

**容差声明**（写入 JSON `decision`）：不宣称逐字节一致；回归对比建议 `full_pipeline mean_abs ≤ 4.0 且 cosine ≥ 0.995`（8-bit RGB 0..255），本轮 4 样本均满足。Detect 评测指标由 Go 生产管线自身产生，该残差只影响与外部 OpenCV 参考脚本的跨实现可比性；若后续要求字节级一致，需引入兼容 JPEG 编码或直接复用参考编码产物，列为可选优化而非当前阻塞。

### 4.8 空目标多提示词回归（§7.1 遗留项 3）

产物：`tools/vlm_m5/out/m5_blank_prompt_regression.json`（哈希 `530783f6…`）与 `.log`（哈希 `1a86a29a…`）。运行：`tools/vlm_m5/blankregress`，WeVisOne-VL-2B、`variant=fp16`、`policy=require_gpu`、CUDA strict EP、`SKIP_HASH=1`、`temperature=0`，模型加载 2,812.0ms，`errors=0`，`finish_reason=stop` 6/6。`TaskDetection` 用例开启 `RejectWholeImageBoxes=true` 验证端到端策略应用（`policy_applied_ok=true` 4/4），并从响应重新解析 raw items 对照。

| 用例 | 路径/提示 | 响应（摘要） | raw items / 整图框 | filtered items | 严格语法 |
|---|---|---|---:|---:|---|
| blank/detect_person | TaskDetection, query=person | `<ref>person</ref><box>none</box>` | 0 / 0 | 0 | true |
| blank/detect_all_objects | TaskDetection, query=all objects | `<ref>all objects</ref><box><0><1><1000><1000></box>` | 1 / 1 | 0 | true |
| blank/detect_red_circles | TaskDetection, query=red circles | `<ref>red circles</ref><box>none</box>` | 0 / 0 | 0 | true |
| m1_blank/detect_all_objects | TaskDetection on `blank_empty_320x192.png` | `<ref>all objects</ref><box><0><1><1000><1000></box>` | 1 / 1 | 0 | true |
| count0/count_box_red_circles | Generate(BuildPrompt(count_box)) | `<ref>red circles</ref><box><0><0><1000><1000></box>Total number: 1.` | 1 / 1 | 0 | false |
| count0/count_box_person | Generate(BuildPrompt(count_box)) | `<ref>person</ref><box><0><0><1000><1000></box>Total number: 1.` | 1 / 1 | 0 | false |

汇总：total 6 / errors 0 / raw_non_empty 4 / cases_with_whole_image_box 4 / filtered_empty 6。结论：空白图与 `count_0` 在 `all objects` 与 `count_box` 下稳定输出整图退化框，在 `person`/`red circles` 检测提示下输出 `<box>none</box>`；启用 opt-in 整图框过滤后 6/6 用例均得到空结果，任务层开关端到端生效。默认 `RejectWholeImageBoxes=false` 不变（ADR §3.7），因此既有检测评测结果与官方解析语义不受影响。

## 5. 性能、资源与稳定性（§6.3）

### 5.1 M5 复测（FP16，CUDA strict EP）

**运行与干扰说明（重要）**：为同时保留制品完整性校验成本与低干扰性能数据，归档了两次完整五段运行及两次隔离诊断：

| 运行 | 配置 | 系统 CPU 均值 | 结论/用途 |
|---|---|---:|---|
| **主性能 run** `m5_performance_fp16_clean.json` | `sections=load,ttft,decode,stability,kv`，`SKIP_HASH=1`，`variant=fp16`，`policy=require_gpu` | 19.96% | 低干扰主性能数据（decode 25.963 tok/s） |
| 完整性 run `m5_performance_fp16.json` | 同上但 `SKIP_HASH=0`（全量 14GB 制品 SHA-256） | 93.68% | 保留全量哈希 load 证据；该 run 受系统 CPU 并发干扰（decode 14.404 tok/s、stability cycle 422.9ms），**不用于性能主结论** |
| 诊断 `m5_diag_load_nohash.json` | 仅 `load`，`SKIP_HASH=1` | — | 冷/热 3136.9/2884.8ms，与主 run 2965.1/2683.5ms 相符 |
| 诊断 `m5_diag_decode.json` | 仅 `decode`，`SKIP_HASH=1` | 22.33% | 26.541 tok/s（p50 37.07ms），与主 run 25.963 相符 |

**Model Load（冷/热，`NewEngine` 分段，ms）**

| 条件 | cold total | cold manifest / ort_borrow / compat / session / tokenizer | hot total | hot manifest / ort_borrow / compat / session / tokenizer |
|---|---:|---|---:|---|
| 含全量哈希（`m5_performance_fp16.json`，skip_hash=false） | 23,310.6 | 17,272.2 / 222.9 / 0 / 5,363.0 / 451.5 | 20,569.0 | 15,012.3 / 0.5 / 0 / 5,113.7 / 442.5 |
| **跳过哈希（主 run，skip_hash=true）** | **2,965.1** | 0 / 102.0 / 0 / 2,607.0 / 256.1 | **2,683.5** | 1.4 / 0 / 0 / 2,435.3 / 246.8 |
| 诊断 skip_hash=true（`m5_diag_load_nohash.json`） | 3,136.9 | 0.6 / 104.7 / 0 / 2,760.7 / 270.9 | 2,884.8 | 0.5 / 0 / 0 / 2,624.2 / 258.3 |
| M4 参考（`doc/vlm_m4_report.md` §5.1） | 16,722 | 当时全量哈希约 11.1s | 15,983 | — |

- 结论：当前 `skip_hash=false` 的冷/热启动约 20–23s，其中 14GB declared files 的 SHA-256 占 15–17s（本次比 M4 记录的约 11.1s 更慢，受磁盘缓存/Defender 等状态影响）；关闭哈希后冷/热降至约 2.7–3.0s（三 session 创建约 2.4–2.6s）。**部署启动预算必须计入全量校验**；哈希校验缓存应在安全评估后另立项优化。
- 对比 M4 decode 16.354 tok/s：本次低干扰主 run 为 25.963 tok/s（约 +59%），但包含 ORT 1.32/驱动/GPU 状态差异，且未做同条件跨版本 AB，因此只作为当前环境可复现实测，不作版本提升承诺。

**TTFT 与 Prefill Throughput（warm median，5 runs；cold-first 为引擎创建后首次 Generate）**

| case | 尺寸 | prompt tokens (image+text) | prep ms | prefill ms | TTFT ms | wall ms | image tok/s | total tok/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| square_1to1_1obj | 384×384 | 179 (144+35) | 2.06 | 64.09 | **65.65** | 67.19 | 2,247.0 | 2,793.1 |
| wide_2obj_640x320 | 640×320 | 235 (200+35) | 3.10 | 81.23 | **85.52** | 87.56 | 2,462.1 | 2,893.0 |
| tall_1obj_320x640 | 320×640 | 235 (200+35) | 2.59 | 80.81 | **83.41** | 85.54 | 2,475.0 | 2,908.1 |
| extreme_wide_1024x96 | 1024×96 | 131 (96+35) | 1.05 | 50.42 | **51.45** | 52.48 | 1,904.1 | 2,598.3 |
| multi_5obj_480x480 | 480×480 | 260 (225+35) | 3.21 | 90.37 | **93.83** | 96.44 | 2,489.7 | 2,877.0 |

- 首次（cold-first，square_1to1_1obj）TTFT=370.15ms（prep 1.53ms + prefill 368.62ms；wall 370.68ms），热态后降至 65.65ms；首 token 采样耗时 <0.6ms。极端宽图因 token 数少 TTFT 更低，不同分辨率 prefill 吞吐约 1,904–2,490 image tok/s（总 prompt 2,598–2,908 tok/s）。

**Decode（square_1to1_1obj，prompt 179/image 144，max_new_tokens=64，63 decode steps）**

| 指标 | 主 run（clean） | 受干扰 run（完整性 run） |
|---|---:|---:|
| decode_ms | 2,426.55 | 4,373.66 |
| decode_tokens/s（排除首 token） | **25.963** | 14.404 |
| step latency min / p50 / p90 / p95 / max（ms） | 32.88 / **38.12** / 42.96 / 45.01 / 47.17 | 37.46 / 71.35 / 92.28 / 97.36 / 104.05 |
| prefill_ms | 68.59 | 121.99 |

**Peak RAM/VRAM 与利用率（加载 vs 推理分离，主 run）**

- 基线：整卡 GPU used 565 MiB，benchmark 进程 working set 9.64 MB。
- **加载后**（推理监控 start）：working set 1,013.3 MB、private 5,437.2 MB、handles 517、GPU used 4,850 MiB（其中本进程 CUDA dedicated 4,285.25 MiB；相对基线增量 4,285 MiB）。
- **推理峰值**：working set 1,096.6 MB、private 6,039.6 MB、handles 639、GPU used **5,380 MiB**（相对空闲基线增量约 4,815 MiB，相对加载后 +530 MiB）；`intra_op_threads=1`；process CPU avg 63.48%/peak 1,501.9%，system CPU avg 19.96%/peak 100%，GPU util avg 33.70%/peak 83%，GPU memory util avg 15.87%/peak 70%，GPU 采样 357 次。
- 与 M4 参考（峰值 GPU 约 6,006 MiB，含当时基线 1,240 MiB）相比，本 run 总 used 5,380 MiB、基线 565 MiB；两者基线与采样窗口不同，不能直接作同条件回归结论。

**100-cycle 资源稳定性（square_1to1_1obj，max_new_tokens=4，warmup=2）**

| 指标 | cycle 0 | cycle 100 | 斜率 |
|---|---:|---:|---:|
| GPU used（MiB） | 5,378 | 5,378 | +0.0109/cycle（基本持平） |
| working set（MB） | 1,038.6 | 1,092.3 | +0.436/cycle（总计 +53.7 MB） |
| private（MB） | 5,979.7 | 6,035.3 | +0.442/cycle（总计 +55.6 MB；后半段 +0.889/cycle） |
| handles | 603 | 627 | +24 |
| 最后 cycle 耗时（ms） | — | 151.62 | tokens_consistent=true（100 轮 token 完全一致） |

- 结论：GPU 显存无增长，100 轮 token 一致；host private/working set 有约 +54–56 MB 缓慢上漂、handles +24（可能包含监控/运行时缓存与采样波动），**未发现 GPU 泄漏**，但应纳入 M6 长跑（>100 cycles）观察项。受干扰完整性 run 的 cycle 耗时 422.9ms、GPU 5284→5379 MiB，属于系统 CPU 干扰样本，不作稳定性主证据。

**KV 长度曲线（Phase 1，fresh engine per target；512 复用首引擎，其余记录 reload）**

| target tokens | reload ms | prefill ms | decode step ms | peak GPU MiB（baseline） | peak private MB | peak working set MB |
|---:|---:|---:|---:|---|---:|---:|
| 512 | — | 227.8 | 93.0 | 5,634（5,378） | 6,404.2 | 1,182.4 |
| 1024 | 2,919.9 | 416.4 | 115.1 | 5,873（4,844） | 6,802.7 | 1,367.9 |
| 2048 | 2,775.6 | 636.7 | 187.0 | 6,905（4,857） | 8,151.7 | 1,679.3 |
| 4096 | 2,730.6 | 1,368.8 | 388.1 | 10,235（4,859） | 12,141.6 | 2,346.3 |

- 12,282 MiB 卡上 4096 已占 peak 10,235 MiB（约剩 2 GiB），与 M4 的边界一致：M4 实测 5120 可运行、6144 在 `Softmax_00125` BFCArena OOM、8192 被 `max_text_len=8192` 拒绝；本 M5 run 未重复 6144/8192（默认 KV 目标到 4096），沿用 M4 记录作为上限证据。KV 步延迟随长度非线性增长（4096 时 388ms），是 Phase 2 KV capacity/IoBinding 优化依据。

### 5.2 检测评测实测时延与 1280 宽度资源

- 960 运行：见 §4.2 的分位数（bench200 wall p50 3122.0ms / p95 7190.1ms，val602 wall p50 1501.4ms / p95 2520.6ms；decode 4.79 / 12.72 tok/s，排除首 token；image_tokens=510）。
- 1280 运行：见 §4.3；GPU 显存采样方法：运行期间每约 2s 调用 `nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits` 记录（589 采样/1309s，日志 `tools/vlm_m5/out/m5_1280_gpu_samples.csv`），观测峰值 **8,788 MiB**（整卡 used min/avg/max=8,625/8,691.5/8,788 MiB，GPU util avg 49.0%/peak 100%；运行结束后空闲基线 715 MiB，差值约 7.9–8.1 GiB）。该值为整卡 used，包含桌面/其他进程基线；模型自身占用需结合加载前后差值解读。
- M4 基线参考（`doc/vlm_m4_report.md` §5，产物在 `../_vlm_m0/output/m4_*.json`）：FP16 load 冷 16,722ms / 热 15,983ms；decode 16.354 tok/s（默认 `DisableMemPattern=true`）；峰值 GPU 约 6,006 MiB（MemPattern A/B 对比 6,006 vs 6,240 MiB）；100-cycle 稳定；KV 512/1024/2048/3072/4096/5120 可运行，6144 `Softmax_00125` BFCArena OOM，8192 被 `max_text_len=8192` 拒绝；分辨率包络为方形 ≤1216×1216（1280×1280 OOM）。M5 未重复 INT8/INT4 量化（M4 已拒绝：INT8 CUDA 不支持 DQL、CPU-only 2.503 tok/s；INT4 精度门禁失败）。

### 5.3 设计 §6.3 指标覆盖核对

| 指标 | 状态 | 证据/说明 |
|---|---|---|
| Model Load Time（冷/热三段） | 已测 | M5 复测 JSON 与 §5.1；M4 对照；含 manifest/tokenizer/session 分段 |
| TTFT（prefill 执行+采样，按分辨率） | 已测 | M5 benchmark `ttft` 段 + evalrunner prefill/wall 分位 |
| Prefill Throughput | 已测 | `ttft` 段 prompt/image token per s；evalrunner 960 固定 544/510，1280 image tokens 880–920（p50 920）/prompt tokens 914–954（p50 954） |
| Decode Tokens/s（均值/分位，排除首 token） | 已测 | M5 `decode` 段分位 + evalrunner 平均；与 KV/上下文长度关系见 KV 段 |
| Peak RAM / Peak VRAM（加载 vs 推理） | 已测 | M5 `inference_peak` 与加载段；1280 宽度另用 nvidia-smi 采样；记录方法与基线 |
| CPU / GPU Utilization | 已测 | M5 benchmark `inference_peak`：线程数、process CPU、system CPU、GPU util/mem util 平均/峰值/采样数 |
| 100-cycle 资源稳定性 | 已测 | M5 `stability` 段：首末值、后半段斜率、句柄、tokens 一致性 |
| KV 扩展性（512/1024/2048/4096） | 已测 | M5 `kv` 段（fresh engine per target），含 prefill/decode latency 与峰值显存；M4 已扩展到 8192 失败边界 |
| 同配置 llama.cpp Q8_0 348ms 参考 | 未测 | 仅参考基线，非硬门槛；本环境无可比 Q8_0 运行时/权重 |

## 6. 验收审计（逐项对照设计）

### 6.1 设计 §7 M5 退出要求

| 要求 | 状态 | 说明 |
|---|---|---|
| Detection Benchmark val602/bench200 可复现运行并报告指标 | **通过** | native 960 与 1280 全量完成，errors=0；JSON 协议对照与原因记录 |
| VLM Capability Benchmark 六类覆盖 | **部分通过** | 28 用例 27/28 + 5 协议检查完成；真实 OCR/Referring/计数/VQA 数据缺失，4B VQA 阻塞；synthetic fixtures 可复现 |
| Qwen3-VL-4B 通用生成适配 | **代码完成，验证阻塞** | manifest/chat/qwen3vl wrapper/2B 真实通用生成通过；4B ONNX 权重不可得，4B 端到端未运行 |
| `vision/wevisone` 上层 Edge/Task 与 `vision/qwen3vl` 薄封装 | **通过** | Task API + RunPrompt + eval 导出；qwen3vl 配置校验/chat/生命周期透传；纯 Go + 2B 真实测试 |
| 至少 1 个 4B 变体可复现运行并报告指标 | **未通过（阻塞）** | 无 4B ONNX 权重；HF 下载超时；不伪造数据，列为 M6 前需解除的外部依赖 |
| 零 CGO、无包级可变全局、生命周期契约 | **通过** | `CGO_ENABLED=0` 构建测试；无全局可变状态（正则仅在函数内）；`DefaultConfig→New→Generate→Destroy` |

### 6.2 设计 §6.2 数据集覆盖缺口（诚实记录）

1. **val602 元数据缺口**：本地 val602 无 `scene/scale/occlusion/crowd/priority` 标注，报告中这四组为空（仅 `priority=normal` 与 `resolution` 可由图像推断）；分层 scale/occlusion/crowd 分析只在 bench200 有效。val602 GT 行数 776、空标签 123 与设计文档旧数字（1264/42）不一致，以磁盘为准。
2. **`<OBJ>` 准确率未数据集级计分**：val602/bench200 只有 person 检测框，无分割/`<OBJ>` 标注；capability `protocol/segmentation_obj` 验证了 `<OBJ>` 数量与框数一致/语法，但未在 602+200 图上运行 segmentation 统计 `<OBJ>` 准确率。后续需补带 `<OBJ>`/mask 标注的数据集或在人框上定义 `<OBJ>` 匹配口径。
3. **Capability 数据集规模小且为合成图**：OCR 4、Referring 2、Counting 5、VQA 1、Boundary 11、Protocol 2，共 28；真实场景中文印刷体/小字/倾斜/低对比度、复杂指代、密集计数与通用 VQA 覆盖不足；`manifest_verified=false` 的用例不证明模型已签署这些任务。
4. **Qwen3-VL-4B 通用 VQA/描述缺失**：§6.2 B.4 无法执行，无法验证 4B 文本能力与多模态融合未损坏；仅纯 Go 4B config 校验与 2B 通用生成替代验证。
5. **边界集语义判据有限**：Boundary 主要检查不崩溃/协议语法/空图，暗光/过曝/极端比例/密集的真实召回率未标注计分；截断 prompt 与 max_new_tokens 仅验证 finish/容错。
6. **空目标行为依赖 prompt（已做回归与 opt-in 过滤，默认策略待定）**：`blank_empty_320x192` 与 `count_0` 的整图退化框已在 §4.8 多提示词回归复现；新增 opt-in `RejectWholeImageBoxes` 过滤可稳定得到空结果（ADR §3.7），但默认仍保持官方解析语义。剩余：是否改默认、为 counting 增加拒识/重试策略，以及扩充真实空图/多类别回归集。
7. **预处理数值对齐（已量化与容差声明）**：§4.7 用系统 Python/OpenCV 对拍 4 样本（含 1920×1088、2560×1440、不缩放图、非整除合成图）：尺寸全一致，面积缩放差异 ≤1 码值，主要残差为 JPEG 编解码器（自然图 mean 0.63–1.43、高频合成图 3.33，全链 cosine ≥0.9987）；已声明回归容差 `mean_abs≤4.0 且 cosine≥0.995`。仍非逐字节一致；若要求字节级一致需引入兼容 JPEG 编码或复用参考编码产物。

### 6.3 设计 §6.3 性能覆盖缺口

- 已覆盖 §6.3 表格全部硬指标（load、TTFT/prefill、decode 分位、峰值 RAM/VRAM、CPU/GPU util、100-cycle、KV 512–4096）；主性能采用低干扰 `m5_performance_fp16_clean.json`，含全量哈希 load 与干扰敏感性记录在 `m5_performance_fp16.json`（系统 CPU 93.7% 时 decode 降至 14.40 tok/s）；KV 8192 上限/6144 OOM 用 M4 数据补充；1280 宽度的 GPU 峰值仅用 `nvidia-smi` 采样（非 ORT 内部统计），并与桌面基线混在一起。
- 未测同配置 llama.cpp Q8_0 348ms 参考基线（非硬门槛）；不同 CPU/GPU 线程配置未做系统扫参；INT8/INT4 性能沿用 M4 拒绝结论。
- KV 5120+ 及高分辨率/方形 1280 的显存包络需 Phase 2 KV capacity/IoBinding 优化后再评估。**Phase 2 第一切片已完成 IoBinding/KV 设备驻留**：decode 25.96→47.85 tok/s；KV 512–4096 step 延迟 93.0→19.9 / 115.1→34.0 / 187.0→21.0 / 388.1→21.9 ms；5120 首次通过（GPU peak 11,533 MiB），6144+/方形 1280/多图/视频仍未测；`capacity/logical_len` 分离需重新导出图，尚未实现（见 `doc/vlm_m6_report.md`）。

### 6.4 约束、质量与清洁度核查

- 未修改 `vendor/`、`include/` 第三方 C 头、生成文件、内置字体；未修改 artifact manifest/ONNX 大文件；仅修改 Go/Python 工具与文档/报告。
- 纯 Go 代码零 CGO；无包级可变全局（`regexp.MustCompile` 只在函数调用内）；引擎生命周期契约保持；错误处理清理不改变公共行为。
- M5 交付时 `.golangci.yml` v1 与 golangci-lint 2.5.0 不兼容，使用 `--no-config`；**Phase 2 已迁移 v2 且全仓 `golangci-lint run ./...` → 0 issues**（见 §9 与新报告）。
- 未回滚工作树中既有与本轮 M5 无关的 dirty 改动（ort 绑定/readme 等）；M5 证据按文件/哈希单列。

## 7. 下一阶段未实现任务

### 7.1 M5 遗留 / 解除阻塞

1. **Qwen3-VL-4B ONNX 权重获取与导出**：解除 HuggingFace 超时/磁盘限制，导出 FP16/FP32 三图与 manifest，完成 L1–L5 对拍、Go CUDA strict EP golden、`vision/qwen3vl` 4B 真实文本/图像/VQA 能力验收与 §6.3 性能记录。
2. **真实能力数据集扩充**：真实中文 OCR（印刷/小字/倾斜/低对比度）、Referring（单/多目标、属性、空间关系）、Counting（0/1/少量/密集、多类别）、真实 VQA/描述、带 `<OBJ>`/mask 标注的分割集；把 4B VQA 纳入必跑门禁。
3. **空目标/退化框默认策略**：本轮已完成多提示词回归（§4.8）与 opt-in 过滤（ADR §3.7）；剩余：评估是否将整图框过滤设为默认或为 counting/detect 增加拒识/重试规则，并在真实空图与多类别数据上回归，避免误伤合法大目标。
4. **预处理严格对齐（可选优化）**：本轮已完成与 OpenCV 的逐像素量化并声明容差（§4.7）；若上游要求与参考脚本字节级一致，再引入兼容 JPEG 编解码或直接使用参考编码产物，当前不阻塞。
5. ~~**`.golangci.yml` 迁移 v2**~~：**已完成（Phase 2）**——v2 配置、CI action v7/v2.5.0、全仓 lint 0 issues，见 `doc/vlm_m6_report.md` §2.4/§4.1。
6. ~~**补充 gated 覆盖**~~：**已完成（Phase 2）**——已补 fp32/fp16 变体切换端到端、CPU-only FP16 端到端、错误/取消契约、`eval` 异常输入与 `ParseTaskItems` 边界；当前 gated 115 PASS / 2 SKIP / 0 FAIL（`m6_go_test_gated.log`），见新报告 §4.2。

### 7.2 M6 / Phase 2（单独立项）

1. **KV capacity/logical_len 分离 + IoBinding/缓冲区复用**：**Phase 2 第一切片已完成 IoBinding/MemoryInfo + decoder KV 设备驻留**，decode 25.96→47.85 tok/s、KV 512–5120 曲线与 100-cycle 重跑完成（见新报告 §5）；**剩余：capacity/logical_len 分离与预分配 KV buffer（需重新导出/修改 decoder 图签名）**。
2. **视觉 prompt/分割完整能力**：`mask_decoder.onnx` + `premerge_features_0..3`、visual prompt/参考框通路、matting/segmentation 端到端；把 `segmentation/<OBJ>` 能力从协议检查扩展到数据集指标。
3. **CUDA 兼容量化复评**：QDQ/静态 INT8 或 CUDA MatMulNBits 支持路径；4B 量化组合（FP16/INT8/INT4）在 §6.2 任务指标与 §6.3 延迟/内存预算下重新验收。
4. **长上下文/高分辨率包络**：在 Phase 2 KV 优化后评估 6144+、方形 1280/更高分辨率与多图/视频（manifest 当前 `single_image_only=true`, `video=false`, `multi_turn=false`）。
5. **上层任务签名扩展**：当前 manifest 仅验证 detection/segmentation/ocr；~~`TaskCount` 映射 count_box 仍被 `RunTask` 拒绝~~ **Phase 4 已完成 `RunTask(TaskCount)` 入口别名，但 manifest 未签署 `count_box`，仍 fail-closed 拒绝执行**；若要把 referring/counting/freeform 作为正式任务，需要先完成模型能力签署与 manifest 更新。
6. **评测工程化**：**Phase 2 已接入 lint/CI 与 VLM 纯 Go 测试步骤**；**后续已完成评测报告封套/schema 纯 Go 校验、`reportcheck` 校验/归档 CLI 与 CI 归档上传，并校验历史/新归档报告**（见 `doc/vlm_m6_eval_report_validation_report.md`）；**Phase 4 已通过 `m1_manifest_prompt_fixture.json` 显式对齐 manifest prompt 数组（历史 `m1_golden` 保留）**；剩余：把 `evalrunner`/capability/数据集统计的新报告持续纳入归档流程、补齐 llama.cpp 同配置参考基线（如环境可得）、预处理与 OpenCV 字节级一致。

## 8. 复现命令

```bash
cd /e/study-place/Davidche/2026/raven/raven-onnxruntime
MODEL="models/vlm/wevisone-vl-2b-onnx"
ORT="E:/study-place/Davidche/2026/raven/lib/onnxruntime-win-x64-gpu_cuda13-1.32.0/lib/onnxruntime.dll"
PY="../_vlm_m0/venv_m0/Scripts/python.exe"

# 1) 纯 Go 质量门禁与测试（不加载模型/ORT）
CGO_ENABLED=0 go build ./...
CGO_ENABLED=0 go vet ./...
gofmt -l vision/vlm vision/wevisone vision/qwen3vl tools/vlm_m5 ort
golangci-lint run --no-config ./vision/vlm/... ./vision/wevisone/... ./vision/qwen3vl/... ./tools/vlm_m5/... ./ort/...
env -u RAVEN_VLM_MODEL_DIR -u RAVEN_ORT_LIB_PATH -u RAVEN_VLM_BENCH -u RAVEN_VLM_POLICY -u RAVEN_VLM_VARIANT -u RAVEN_VLM_SKIP_HASH \
  CGO_ENABLED=0 go test -v -count=1 \
  ./vision/vlm/... ./vision/wevisone ./vision/qwen3vl ./tools/vlm_m5/... ./ort \
  | tee tools/vlm_m5/out/m5_go_test_pure.log

# 2) 数据集统计（脚本重写与现有 JSON 同哈希）
"$PY" tools/vlm_m5/00_dataset_stats.py --out tools/vlm_m5/out/m5_dataset_stats.json

# 2b) 预处理逐像素对拍（需系统 Python 3.10 + OpenCV 5.0.0；venv 无 cv2）
python tools/vlm_m5/03_preprocess_parity.py --out tools/vlm_m5/out/m5_preprocess_parity.json

# 3) 构建 evalrunner
CGO_ENABLED=0 go build -o /tmp/m5evalrunner.exe ./tools/vlm_m5/evalrunner

# 4) Detection Benchmark native 960 / 1280（单机独占 GPU；约 40 / 60 分钟）
RAVEN_VLM_MODEL_DIR="$MODEL" RAVEN_ORT_LIB_PATH="$ORT" \
RAVEN_VLM_POLICY=require_gpu RAVEN_VLM_VARIANT=fp16 RAVEN_VLM_SKIP_HASH=1 \
/tmp/m5evalrunner.exe -datasets bench200,val602 -protocol native -preprocess-width 960 \
  -out tools/vlm_m5/out/m5_detection_native_960.json -progress-every 20
RAVEN_VLM_MODEL_DIR="$MODEL" RAVEN_ORT_LIB_PATH="$ORT" \
RAVEN_VLM_POLICY=require_gpu RAVEN_VLM_VARIANT=fp16 RAVEN_VLM_SKIP_HASH=1 \
/tmp/m5evalrunner.exe -datasets val602,bench200 -protocol native -preprocess-width 1280 \
  -out tools/vlm_m5/out/m5_detection_native_1280.json -progress-every 20
"$PY" tools/vlm_m5/01_summarize_detection.py tools/vlm_m5/out/m5_detection_native_960.json tools/vlm_m5/out/m5_detection_960_summary.json
"$PY" tools/vlm_m5/01_summarize_detection.py tools/vlm_m5/out/m5_detection_native_1280.json tools/vlm_m5/out/m5_detection_1280_summary.json

# 5) Capability Benchmark（28 cases + 5 protocol checks）
CGO_ENABLED=0 go run ./tools/vlm_m5/capability \
  -model-dir "$MODEL" -ort-lib "$ORT" -policy require_gpu -variant fp16 -skip-hash \
  -out tools/vlm_m5/out/m5_capability.json

# 5b) 空目标多提示词回归（6 cases，含 opt-in 整图框过滤验证）
CGO_ENABLED=0 go run ./tools/vlm_m5/blankregress \
  -model-dir "$MODEL" -ort-lib "$ORT" -policy require_gpu -variant fp16 -skip-hash \
  -out tools/vlm_m5/out/m5_blank_prompt_regression.json \
  2>&1 | tee tools/vlm_m5/out/m5_blank_prompt_regression.log

# 6) Gated 真实模型测试（CUDA strict EP FP16）
RAVEN_VLM_MODEL_DIR="$MODEL" RAVEN_ORT_LIB_PATH="$ORT" \
RAVEN_VLM_POLICY=require_gpu RAVEN_VLM_VARIANT=fp16 RAVEN_VLM_SKIP_HASH=1 \
CGO_ENABLED=0 go test -v -count=1 -timeout 30m \
  ./vision/vlm/... ./vision/wevisone ./vision/qwen3vl ./tools/vlm_m5/... ./ort \
  | tee tools/vlm_m5/out/m5_go_test_real.log

# 7) M5 §6.3 性能与稳定性复测（FP16，CUDA strict EP）
# 注意：go test 的工作目录是包目录，OUT 必须用绝对路径，否则 JSON 会写到 vision/vlm/tools/...
OUT="$(cygpath -m "$(pwd)/tools/vlm_m5/out/m5_performance_fp16.json")"
RAVEN_VLM_BENCH=1 RAVEN_VLM_MODEL_DIR="$MODEL" RAVEN_VLM_VARIANT=fp16 \
RAVEN_ORT_LIB_PATH="$ORT" RAVEN_VLM_POLICY=require_gpu RAVEN_VLM_SKIP_HASH=0 \
RAVEN_VLM_BENCH_SECTIONS=load,ttft,decode,stability,kv \
RAVEN_VLM_BENCH_OUT="$OUT" \
CGO_ENABLED=0 go test -v -count=1 -timeout 30m ./vision/vlm -run TestRealModelPerformanceBaseline \
  | tee tools/vlm_m5/out/m5_performance_fp16.log
# 7b) 低干扰主性能 run（SKIP_HASH=1；系统 CPU 空闲时运行）
OUT="$(cygpath -m "$(pwd)/tools/vlm_m5/out/m5_performance_fp16_clean.json")"
RAVEN_VLM_BENCH=1 RAVEN_VLM_MODEL_DIR="$MODEL" RAVEN_VLM_VARIANT=fp16 \
RAVEN_ORT_LIB_PATH="$ORT" RAVEN_VLM_POLICY=require_gpu RAVEN_VLM_SKIP_HASH=1 \
RAVEN_VLM_BENCH_SECTIONS=load,ttft,decode,stability,kv \
RAVEN_VLM_BENCH_OUT="$OUT" \
CGO_ENABLED=0 go test -v -count=1 -timeout 30m ./vision/vlm -run TestRealModelPerformanceBaseline \
  | tee tools/vlm_m5/out/m5_performance_fp16_clean.log

# 8) 生成 M5 源码聚合哈希清单（写 m5_source_manifest.txt）
"$PY" tools/vlm_m5/02_hash_sources.py

# 9) 可选：复用 M4 artifact 校验（artifact 未变时预期 pass=true）
"$PY" tools/vlm_m1/08_verify_artifact.py "$MODEL"
```

## 9. 后续迭代进展（Phase 2 第一切片）

> 详细记录、ADR、性能表与完整哈希见 `doc/vlm_m6_report.md`；本节仅同步 M5 报告中的状态与复现口径变化。

- **已完成（M5 遗留）**：`.golangci.yml` v2 迁移 + CI（`golangci-lint-action@v7`、v2.5.0、纯 Go VLM 测试步骤），全仓 `golangci-lint run ./...` → 0 issues；gated 补强（fp32/fp16 变体切换、CPU-only FP16、错误/取消契约）、`eval`/`ParseTaskItems` 边界测试；整图框审计 `m5_whole_image_audit.json`（归档 1280/960 检测结果整图框均为 0，默认 `RejectWholeImageBoxes=false` 决策不变）。
- **已完成（Phase 2 第一批）**：`ort/iobinding.go`（IoBinding/MemoryInfo/1.23+ API guard）、`vision/vlm` decoder 绑定路径（KV 输出留设备，logits/hidden 回 host）、toy 数值对拍、真实 FP16 golden/gated 验证；decode 25.96→47.85 tok/s；KV 512/1024/2048/4096 step 93.05→19.86、115.09→34.03、187.03→20.98、388.14→21.89 ms；5120 首次通过（GPU peak 11,533 MiB）；100-cycle GPU 稳定、host 漂移约 +8.5/+8.6 MB（handles 平台化观察项）。日志哈希与源码哈希见新报告 §8。
- **仍未完成**：KV `capacity/logical_len` 分离（当前图输出 shape 随 past 增长，需重新导出/改图）、视觉分割/mask decoder/premerge、4B ONNX 权重、真实能力数据集、CUDA 量化复评、6144+/方形 1280/多图/视频、上层任务签名扩展、评测工程化报告模板与 llama.cpp 基线。
- **更新后的当前门禁与哈希**：
  - 纯 Go：`m6_go_test_pure.log` **107 PASS / 10 SKIP / 0 FAIL**；
  - 真实 gated（FP16/CUDA strict EP，必须 `-p 1` 串行包）：`m6_go_test_gated.log` **115 PASS / 2 SKIP / 0 FAIL**；
  - 当前 `golangci-lint run ./...` → 0 issues；复现命令以新报告 §9 为准（不再需要 `--no-config`）；
  - `m5_source_manifest.txt` 已按当前文件重算（`files=66, lines=18,701, aggregate_sha256=0fc8d5db…`，manifest SHA-256 `4da4bf31…`），旧 `9ca652b1…` 为 M5 交付时点历史值；Phase 2 全量源码/产物清单与哈希见新报告 §8。

## 10. Phase 9 状态注记：预处理 parity 审计与纯 Go 门禁（2026-12-29）

> §1–§9 的数值、哈希与“剩余任务”均为相应时点的历史记录，保持原文；本节仅同步 Phase 9 的实施状态。详细记录见 `doc/vlm_phase9_preprocessing_parity_gate_report.md` 与 ADR 0010。

- **复跑审计**：使用系统 Python 3.10.11 + OpenCV 5.0.0 重新运行 `python tools/vlm_m5/03_preprocess_parity.py`（输出至临时路径对比，未改写历史产物），4 个样本的 JSON 与 `tools/vlm_m5/out/m5_preprocess_parity.json` 字节一致，SHA-256 保持 `92e1e431e0dafe0707fda4a6e801edf87f8d63081426bc008fe38fb5446f87d2`。
- **结果复核**：尺寸 4/4 一致；面积缩放差异 max_abs ≤ 1 码值；全链路 `full_pipeline` 最大 `mean_abs=3.331418`、最小 `cosine=0.998698`，满足 §4.7 已声明容差 `mean_abs ≤ 4.0` 且 `cosine ≥ 0.995`（自然图 mean 0.630–1.429，高频合成图 3.331；残差主体仍为 Go stdlib 与 OpenCV JPEG 编解码差异，非逐字节一致）。
- **新增门禁**：纯 Go `tools/vlm_m5/preprocesscheck` 校验 `m5-preprocess-parity-v1` 报告字段/范围、case 尺寸与 `input_sha256`、summary 必须由 cases 派生、`go_pipeline_changed=false`、`tolerance_declared=true` 及全链路容差；CI 已接入该步骤（无需 Python/OpenCV/数据集）。
- **状态更新**：§9“仍未完成”中“预处理与 OpenCV 对拍未重跑/未复核”一项已关闭；§6/§7 的可选“字节级严格一致”仍保持未实施（当前为已量化残差 + 容差门禁），其余 Phase 8 报告的下一阶段任务仍有效，最新清单见 Phase 9 报告 §5。

## 11. Phase 12 状态注记：性能/稳定性基准报告门禁（2026-12-29）

> §1–§10 的性能数值、哈希与剩余任务均为相应时点的历史记录，保持原文；本节仅同步 Phase 12 状态。

- **报告 schema**：`vision/vlm/performance_real_test.go` 发出的报告新增 `schema="m5-vlm-bench-v1"` 与 `tool="vision/vlm/performance_real_test.go"`。
- **新门禁**：纯 Go `tools/vlm_m5/benchcheck` 从原始样本重算 TTFT 中位数、decode 分位数与稳定性回归斜率，校验设计 §6.3 全部分节、profiling/EP 分配与 limits 的 1216 成功/1280 fail-closed 边界，并可用 `-manifest` 绑定 manifest SHA/max_pixels/graph contract/min_ort_version；CI 已接入规范报告校验。
- **新证据**：真实重跑生成 `tools/vlm_m5/out/phase12_performance_fp16.json`（RTX 4070 Ti + ORT 1.32.0 CUDA13 + fp16，500 cycles，manifest SHA `671924b9…`、graph contract 3）。§5 中的历史 `m5_performance_fp16*.json` / `m6_iobinding_stability.json` 及 `_vlm_m0/_vlm_m1` 下 `m4_*` 均为无 schema 且绑定旧 manifest（graph contract 1/2）的历史证据，未改写，也不作为当前门禁输入。
- **状态更新**：性能/稳定性报告门禁已完成；最新下一阶段清单见 `doc/vlm_phase12_benchmark_report_gate_report.md` §5。


## 12. Phase 13 状态注记：跨模型分割对照（2026-12-29）

> §1–§11 的历史数值、哈希与剩余任务均为相应时点的记录，保持原文；本节仅同步 Phase 13 状态。

- **新工具链**：新增 `tools/vlm_m13/internal/crossval`（schema `m13-vlm-crossval-v1`，纯 Go，仅依赖 `vision/vlm/eval`）、`tools/vlm_m13/crossval`（真实 WeVisOne-VL + YOLO26s-seg 对照 runner，并把兄弟 `wevis_cap`/`wevis_llama`/review 摘要只读摄取为 9 条 baseline 上下文）与 `tools/vlm_m13/crossvalcheck`（从 records 重算 summary/work dims/mask pairs/baseline PRF 的纯 Go 门禁）；CI 已接入条件校验步骤。
- **新证据**：`tools/vlm_m5/out/phase13_crossval.json`（RTX 4070 Ti + ORT 1.32.0 CUDA13 + fp16；manifest SHA `671924b9…`、graph contract 3）覆盖 `examples` 3 图与 `bench200` 确定性 8/200 子集（显式宽 1280/JPEG Q85 缩放，修订人工 GT）；运行摘要见 `phase13_run.log`，完整验证见 `phase13_validation.log`。
- **关键发现**：`examples/ship.jpg` 在 query=person 下输出 49 个幻觉框并触发 300-token 截断；FP32 CPU mask decoder 因此物化 `Q×64×1024×1024` 中间张量触发 `Concat_02339 bad allocation`。当前用 `max_mask_boxes=8` 显式跳过 mask decode 并记录 `vlm_mask_skip_reason`（VLM 框仍计入指标），属于 fail-closed 缓解而非 decoder 修复。8 图子集 VLM/YOLO 对 GT 的 F1 为 0.857/0.952，mask pair 9 对 mean IoU 0.909，仅作回归/冒烟证据，不是全量或能力签署。
- **状态更新**：跨模型对照工具与首个规范报告已完成；最新下一阶段与未实施任务见 `doc/vlm_phase13_cross_model_comparison_report.md` §5（含 mask decoder 根因修复、全量 bench200/extra402/val602 对照及原 Phase 8–12 遗留项）。


## 13. Phase 14 状态注记：mask decoder 查询分块与线程配置（2026-12-29）

> §1–§12 的既有结论/数值保留；本节记录 Phase 13 后续 Phase 14 的新增事实。

- **新增库能力**：`vision/vlm` 的 `Config` 新增 `MaskDecodeChunkSize`（默认 8；Q<=8 保持历史单次 run，Q>8 按块解码并复用 `cnn_image`/`premerge_features_*`；负值拒绝）与 `MaskDecodeThreads`（仅 FP32 CPU mask decoder 会话，默认继承 `NumThreads`/1；负值拒绝）。详见 ADR 0015 与 `doc/vlm_phase14_mask_decoder_chunking_parity_report.md`。
- **真实验证**：threads=8 M6 golden 通过（单对象 `max_abs=7.45e-6`、IoU 1.0）；Q=3 分块 vs 逐块独立 `max_abs=0`（full vs chunked `max_abs=0.21` 属于 decoder 查询自注意力的块边界语义差异，仅记录不放宽容差）；合成 Q=9 `[8,1]` 分块成功（63.52 s）。验证日志 `tools/vlm_m5/out/phase14_validation.log`、校验和 `phase14_sha256sums.txt`。
- **仍待完成**：Phase 13 对照工具 v1 仍按 `max_mask_boxes=8` 跳过策略（`ship.jpg` 49 框仍不记录 mask）；crossval v2 放开上限重跑、降低 CPU 解码耗时（重导出/GPU/量化）、全量 GT 对照、真实数据集能力签署、4B、高分辨率/多模态、CUDA 量化、正式任务 API、评测工程化与平台/仓库遗留项见 Phase 14 报告 §5。
## 14. Phase 15 状态注记：跨模型对照 v2 与高 Q ship 实测（2026-12-29）

> §1–§13 的历史数值、哈希与剩余任务均为相应时点的记录，保持原文；本节仅同步 Phase 15 状态。

- **新版本化工具链**：新增 `tools/vlm_m15/internal/crossval`（schema `m15-vlm-crossval-v2`，纯 Go 仅依赖 `vision/vlm/eval`）、`tools/vlm_m15/crossval` runner 与 `tools/vlm_m15/crossvalcheck` 门禁；`tools/vlm_m13` v1 文件/报告/门禁语义保持不变，CI 同时校验 v1 与 v2 报告。
- **显式协议与记录**：协议新增 `mask_decode_chunk_size`、`mask_decode_threads`，`max_mask_boxes` 作为可配置安全阀默认 64；runner 新增 `-max-mask-boxes`/`-mask-chunk-size`/`-mask-threads` 并写入 `vlm.Config`；每条记录新增 `vlm_mask_queries` 与实测 `vlm_mask_decode_ms`；门禁重算 summary/baseline/mask pair 并校验协议、查询/耗时/skip 一致性与 notes 语义。
- **真实证据**：`tools/vlm_m5/out/phase15_crossval.json`（48,356 B，SHA-256 `60cca8df...`；RTX 4070 Ti + ORT 1.32.0 CUDA13 + fp16，manifest SHA `671924b9...`，graph contract 3）由 `examples,bench200 -limit 8` 运行 7m25.888s 生成。`ship.jpg`（query=person，49 框）成功解码 49 mask、无 skip、`vlm_mask_decode_ms=324084.788`（约 5m24s）；bench200 8/200 子集质量指标与 Phase 13 一致（VLM GT F1 0.857143、mask 9 对 mean IoU 0.909097），`vlm_request_ms_p50` 从 15,594.347 ms 降至 9,719.714 ms。
- **口径限制**：examples 只有 1 对 VLM-YOLO 匹配 mask，ship 的 49 mask 证明高 Q 分块解码成功与耗时，不是 mask 质量对照；bench200 仍为 8/200 确定性子集，不是全量结果；ship 的 49 幻觉框/300-token 截断问题未修复。验证日志 `phase15_validation.log`（16 步，`VALIDATION_FAIL=0`）与校验和 `phase15_sha256sums.txt` 已生成。
- **状态更新**：Phase 14 报告 §5 第 1 项 crossval v2 高 Q 已关闭；剩余 mask decoder 延迟/图优化、全量 GT 对照、真实数据集能力签署、4B、高分辨率/多模态、CUDA 量化、正式任务 API、评测工程化与平台/仓库遗留项见 `doc/vlm_phase15_crossval_v2_highq_report.md` §5。

## 15. Phase 16 状态注记：跨模型对照 v3（显式 mask 解码模式）与全量修订 GT 框对照（2026-12-29）

> §1–§14 的历史数值、哈希与剩余任务均为相应时点的记录，保持原文；本节仅同步 Phase 16 状态。

- **新版本化工具链**：新增 `tools/vlm_m16/internal/crossval`（schema `m16-vlm-crossval-v3`，纯 Go 仅依赖 `vision/vlm/eval`）、`tools/vlm_m16/crossval` runner 与 `tools/vlm_m16/crossvalcheck` 门禁；v1/v2 工具树、报告与门禁保持原样，CI 并存 v1/v2/v3 三个条件校验步骤（报告缺失时跳过）。
- **显式协议与门禁**：协议新增 `protocol.mask_decode_mode`（`full`|`disabled`，runner `-mask-decode` 默认 `full`；非法值 exit 2）与 `comparison_semantics.mask_scope`；`disabled` 是显式 box-only 运行，禁用 mask decoder 阶段且所有 mask 字段/配对/耗时/skip reason 必须为零，门禁逐记录校验并拒绝任何非零值，notes 必须说明 `mask_decode_mode`；full 模式保留 v2 安全阀规则。
- **真实全量证据**：`tools/vlm_m5/out/phase16_crossval.json`（2,079,644 B，SHA-256 `35047699864705eeff5690618e0b7e8aa53c18738cdd69b188e38e8c60c3037a`）由 RTX 4070 Ti + ORT 1.32.0 CUDA13 + fp16 strict EP 下 `examples,bench200,extra402,val602 -mask-decode disabled` 运行 829 s（13m49s）生成；`bench200` 全量 200 图 VLM GT P=0.949367 R=0.890208 F1=0.918836 mIoU=0.894553，`extra402` 全量 402 图 F1=0.908705，`val602` 全量 602 图 F1=0.911313；`val602` 602 条记录逐字段等于 `bench200∪extra402` 复用记录，无重复推理；`ship.jpg` 在 disabled 下 VLM 请求从 v2 的 331,048.561 ms 降至 15,639.132 ms（仍为 49 框 / 300 token 截断）。
- **口径限制**：本轮是 box-only 全量修订 GT 对照，不是 mask 质量结论（所有 mask 指标为 0）；mask 质量证据仍仅 Phase 15 的 9 对 bench200 子集；全部 602 张原图依既有声明缩放到宽 1280/JPEG Q85（1216×1216 安全边界不变）；extra402 的 1 个越界 GT 框按原样保留。
- **状态更新**：Phase 15 报告 §5 第 2 项（全量修订 GT 对照）已由 Phase 16 关闭；mask decoder 延迟/图优化、全量 mask 质量对照、真实标注数据集能力签署、Qwen3-VL-4B、高分辨率/多模态、CUDA 量化、正式任务 API、评测工程化、平台/仓库遗留项见 `doc/vlm_phase16_crossval_v3_boxonly_report.md` §5 与 ADR 0017。

## 16. Phase 17 状态注记：mask decoder 延迟优化与显式 CUDA EP opt-in（2026-12-30）

> §1–§15 的历史数值、哈希与剩余任务均为相应时点的记录，保持原文；本节仅同步 Phase 17 状态。

- **运行时优化 API**：`ort.Session` 新增 `RunWithOutputs`/`RunWithOptionsAndOutputs`，严格校验空选择/空名/重复/未知输出与 RunOptions 归属/销毁状态，返回请求子集并保持取消/profiling 语义；`ort/ort_typed_test.go` 与 `ort/negative_test.go` 补齐正反例。默认 CPU mask 会话改用 `ExecutionModeParallel` 且 `DecodeMasks` 仅请求 `mask_logits`，保持默认 CPU FP32 2e-3 gate：真实测试单对象 `7.9731788s`、`max_abs=7.45e-06`、`iou@0.5=1.000000`；chunked vs 独立块 `max_abs=0`。
- **显式 opt-in CUDA**：新增 `Config.MaskDecodeProvider`（默认空/`"cpu"` 为 CPU FP32，`"cuda"` 为显式 opt-in；拒绝未知值与 `ExecutionCPUOnly` 组合）。CUDA 会话使用同一 FP32 图/权重并开启 EP 分配记录与一次性首解码 profiling；`certifyMaskDecoderCUDA` 要求至少一个 CUDA 节点、所有 CPU 执行节点属于静态 CPU 元数据分配且 op_type 一致、CPU 张量仅 int64/int32/uint8/bool 元数据（mask 图额外允许标量 float），失败 sticky fail-closed 且不返回 mask；`ExecutionInfo.MaskProvider` 上报 `"cpu"`/`"cuda"`，`verifyStrictCUDA` 在该 opt-in 下同时校验 mask 会话。真实 GPU 单对象 `691.3667ms`、Q=3 `1.0434572s`，`max_abs=0.00333`、`mean_abs=2.74e-05`、`iou@0.5=0.999896`（仅在显式 opt-in 分支使用 manifest M6 `prob_max_abs_max=0.005` 阈值并通过；默认 CPU 仍严格 2e-3）；chunked Q=3 `563.1051ms`、`chunked_vs_independent max_abs=3.34e-06`；high-Q Q=9 chunk=8 `27.9801742s`。
- **根因与边界**：mask 图唯一的 `If_01905` 动态池化（65 节点 `then_branch`）与 96 个 `Shape` 派生的 int64/bool 算术导致 433 个 CPU 元数据节点，严格 CUDA-only 不可行；本阶段明确接受混合会话并经认证限制 CPU 元数据范围。未修改模型/ONNX 图/权重/manifest/M6 golden/`graph_contract_version=3`，未做图级重导出/INT8 量化或全量 mask 质量对照。
- **状态更新**：Phase 16 报告 §5 第 1 项 mask decoder 延迟/图优化已以运行时优化 + 显式 CUDA opt-in 路径关闭；全量 mask 质量对照（需新版本工具链显式记录 provider）、图级/量化优化、真实数据集能力签署、Qwen3-VL-4B、高分辨率/多模态、CUDA 量化、正式任务 API、评测工程化、平台/仓库遗留项见 `doc/vlm_phase17_mask_decoder_latency_report.md` §5 与 ADR 0018。
## 17. Phase 18 状态注记：跨模型对照 v4（mask provider 认证）与全量 mask 质量对照（2026-12-30）

> §1–§16 的历史数值、哈希与剩余任务均为相应时点的记录，保持原文；本节仅同步 Phase 18 状态。

- **新版本化工具链**：新增独立 `tools/vlm_m18/internal/crossval`（schema `m18-vlm-crossval-v4`，纯 Go 仅依赖标准库 + `vision/vlm/eval`）、`tools/vlm_m18/crossval` runner 与 `tools/vlm_m18/crossvalcheck` 门禁；v1/v2/v3 工具树、报告、门禁保持原样；CI 并存 v1/v2/v3/v4 四个条件校验步骤。
- **显式协议与门禁**：协议新增 `protocol.mask_provider`（`cpu` 默认基线 / `cuda` 显式 opt-in）、`mask_certification`（`cpu-baseline` / `cuda-first-decode-profile`）、`mask_parity_tolerance`（CPU `0.002`=2e-3 / CUDA `0.005`=5e-3 M6 预算）、`models.vlm.mask_certified` 与 `comparison_semantics.mask_numerics`；门禁绑定 provider↔runtime fingerprint↔认证↔容差，CUDA 必须 `mask_certified=true` 且至少解码 1 个 mask，CPU 必须 `mask_certified=false`；`disabled+cuda` 拒绝；`evalCacheKey` 纳入 provider。`vision/vlm` 新增 lock-free `Engine.MaskCUDAcertified()`（atomic.Bool），不改变默认 CPU 路径。
- **真实全量证据**：`tools/vlm_m5/out/phase18_crossval.json`（2,777,223 B，SHA-256 `24b1cb7c01f32bbfb7d1a3ca4173fd22750302ccfd6d9e1f7ff017e0f8853130`）由 RTX 4070 Ti + ORT 1.32.0 CUDA13 + fp16 strict EP 下 `examples,bench200,extra402,val602 -mask-decode full -mask-provider cuda -mask-chunk-size 1 -mask-threads 8` 实际运行 1,192 s 生成；4 datasets / 9 baselines、去重 1,332 masks（examples 51 + val602 1,281）、0 error、0 skip；`val602` 1,281 masks / 857 对，mask mean IoU=0.862814、Dice=0.923724、boundary F1=0.774203、MAE=0.001508；`bench200` mask IoU=0.894620、`extra402`=0.850585、`examples`=0.695771；box 指标与 Phase 16 v3 一致（val602 GT F1=0.911313）。CPU 基线子集报告 `phase18_crossval_cpu_subset.json`（34,548 B，SHA-256 `23ed49b46c47d2291a2fb6a0c856918562f70060d3c35f0fce38ae5cad2417b1`）真实运行 50 s 并通过门禁。
- **口径限制与新发现**：mask 指标是工作分辨率 VLM-vs-YOLO 伪参考（threshold 0.50、boundary 2 px、bbox IoU>=0.50 配对），**不是人工 GT mask 质量**；混合 CUDA mask 会话 Q=6+ 出现超线性延迟（Q=6 约 17 s、Q=8 约 25 s）、Q=16 在 `Sub_02505` 请求 3 GiB 分配失败，`ship.jpg` Q=49 在 chunk=4/2/1 下分别 174.412 s / 15.292 s / 7.263 s，因此全量采用 chunk=1，并不等价于官方 batch=16；该高 Q 问题与 chunk 语义差异保留为后续任务。
- **状态更新**：Phase 17 报告 §5 第 1 项全量 mask 质量对照已由本阶段关闭（伪参考口径、CUDA opt-in、chunk=1）；混合 CUDA 高 Q 根因与图级/量化优化、真实人工标注 mask/OCR/Referring/Counting/VQA 能力签署、Qwen3-VL-4B、高分辨率/多模态、CUDA 量化复评、正式任务 API、评测工程化、平台扩展、仓库 TODO 与代码评审遗留项见 `doc/vlm_phase18_crossval_v4_mask_quality_report.md` §5、ADR 0019。

## 18. Phase 19 状态注记：混合 CUDA mask decoder 内存根因、精确尺寸 arena 与可诊断 OOM（2026-12-30）

> §1–§17 的历史数值、哈希与剩余任务均为相应时点的记录，保持原文；本节仅同步 Phase 19 状态。

- **运行时内存修复**：`cudaProviderOptions` 新增 `arena_extend_strategy=kSameAsRequested`（与既有 HEURISTIC/no-TF32 并列，作用于 vision/decoder/mask CUDA 会话）；`examples` chunk=4 的 `ship.jpg` mask decode 从 Phase 18 的 174,411.623 ms 降至首次复测 72,933.384 ms（2.39×；验证脚本重跑 50,232.299 ms，3.47×），但 Q>=6 超线性延迟和 Q=16 OOM 仍存在，不能据此放宽 chunk 建议。
- **可诊断性与可观测性**：新增 `ErrMaskDecodeOutOfMemory` 哨兵与 `maskDecodeRunError`（识别 ORT 分配失败并同时包装原因与“reduce MaskDecodeChunkSize; 1 is the verified OOM-safe CUDA setting”提示；真实 Q=16 chunk=16 探针 `errors.Is` 为 true）；`ExecutionInfo` 新增 `MaskDecodeChunkSize`；`Config` 文档明确 CUDA 高 Q 内存悬崖与 chunk=1 建议；默认 CUDA chunk 仍为 8，不静默改变 Q<=8 历史语义。
- **真实复验**：CPU golden `max_abs=7.45e-06`、`iou@0.5=1.000000`、chunked_vs_independent `max_abs=0`；CUDA golden `max_abs=0.00333`、`mean_abs=2.74e-05`、`iou@0.5=0.999896`（M6 5e-3 内）、chunked_vs_independent `max_abs=4.38e-06`、Q=9 chunk=8 成功（19.535 s）；`examples` chunk=1 复跑 51 masks 且 mask 伪参考指标与 Phase 18 一致（IoU 0.695771/Dice 0.820595/bF1 0.284262）；未改模型/ONNX 图/权重/manifest/M6 golden/阈值。
- **状态更新**：Phase 18 报告 §5 第 1 项拆分为“根因定位 + 运行时内存策略 + OOM 可诊断性”已关闭；图级/模型级优化与 chunk=1 vs 官方 batch=16 语义差异、真实标注数据集能力签署、Qwen3-VL-4B、高分辨率/多模态、CUDA 量化复评、正式任务 API、评测工程化、平台扩展、仓库 TODO 与代码评审遗留项见 `doc/vlm_phase19_cuda_mask_memory_safety_report.md` §5、ADR 0020。

## 19. Phase 20 状态注记：视觉预处理/ONNX 元数据共享化与 `wevisone.Destroy()` 补齐（2026-12-30）

> §1–§18 的历史数值、哈希与剩余任务均为相应时点的记录，保持原文；本节仅同步 Phase 20 状态。

- **共享化改动**：新增 `vision/internal/onnxmeta`（仅 stdlib `os`）统一 ONNX graph input dims/动态 batch 与 metadata 字符串解析，`edgecrafter`/`ltdetr`/`rfdetr`/`dfine` 薄封装委托；新增 `vision/preprocess_square.go`（`SquareResizeMode`: `SquareResizeInterpolation` / `SquareResizeTorchBilinear`）统一六模型方形预处理，`rfdetr` 保持 torchvision 双线性语义，其余保持各自配置；`vision/wevisone.Engine.Destroy() error` nil-safe 幂等补齐。移除模型包本地 protobuf 扫描器与重复 normalize 主体，保留薄 wrapper 签名与错误字符串。
- **验证证据**：`gofmt -l` 无输出、`go vet` 通过、`golangci-lint` `0 issues.`、`go build ./...` 通过；共享预处理 64 组合 parity 与 batch/错误测试重复 5 次通过，`onnxmeta` 17 顶层测试全通过，`edgecrafter`/`ltdetr`/`rfdetr`/`dfine` 既有与新增测试、`TestEngineDestroyNilSafe` 通过；`vision/...`、`ort/...`、`tools/vlm_m13/m15/m16/m18` 纯 Go 测试全绿；v1–v4 `crossvalcheck` 与历史选择性哈希/manifest 不变量通过。完整日志见 `tools/vlm_m5/out/phase20_validation.log`（`VALIDATION_FAIL=0`）与 `phase20_sha256sums.txt`。
- **限制与状态更新**：未改模型/ONNX 图/权重/manifest/M6 golden/阈值，未做六模型真实 ONNX 推理（无模型资产），只在单元级验证共享路径字节级等价；关闭 Phase 19 报告 §5 第 8 项预处理重复清理与第 10 项 `edgecrafter`/`rfdetr` 预处理/`wevisone.Destroy()`；剩余任务见 `doc/vlm_phase20_vision_dedup_report.md` §5 与 ADR 0021。

## 20. Phase 21 状态注记：GroundingDINO/Grounded-SAM2 文本输入共享、Destroy 幂等与视觉模型真实推理回归（2026-12-30）

> §1–§19 的历史数值、哈希与剩余任务均为相应时点的记录，保持原文；本节仅同步 Phase 21 状态。

- **文本编码去重与生命周期**：新增 `vision/internal/gdinotext.PrepareInputs` 与 `tokenizer.Bundle.TextEncoderInputs()`，GroundingDINO/Grounded-SAM2 共用五键输入映射与 placeholder 告警/cleanup，保留各自错误前缀（`tokenization failed: %w`、`tokenize captions failed: %w`）与日志组件名；两个模型引擎 `Destroy()` 增加 nil-receiver 防护并置 nil 幂等。补齐 `preprocessImage` wrapper 单测与真实 `examples/` 图片预处理 parity 单测。
- **真实 ONNX 回归与门禁**：新增 `tools/vlm_m21/visionreg`（schema `m21-vision-regression-v1`）与纯 Go `visionregcheck`；在 `examples/test.png` 上以 CPU 实测 edgecrafter/ltdetr/rfdetr/dfine 的 8 个真实 ONNX 资产、11 个 case，全部 `preprocess_sha256 == preprocess_reference_sha256`；LTDETR/D-FINE batch 与单图一致（LTDETR 修复最后槽位标签 `>` 边界 bug，框/分数差 0；D-FINE 分数差 `7.15e-07`），RF-DETR 静态图走既有逐图回退。`phase21_vision_regression.json` 13,128 B / SHA-256 `110dcc252afdb57007e0d0ec1b0f32ff2ac261a7872e93f977d91d2abb416d6a` 通过门禁；`gofmt`、`go vet`、`golangci-lint`（`0 issues.`）、`go build ./...` 与真实/纯 Go 测试通过，完整证据见 `tools/vlm_m5/out/phase21_validation.log`（`VALIDATION_FAIL=0`）与 `phase21_sha256sums.txt`。
- **限制与更正**：edgecrafter `ecdet_s.onnx` batch=2 在 `gemm_input_reshape` 失败、dfine_seg `dfine_seg_s_1x3x640x640.onnx` batch=2 在 `GatherElements` 越界失败，均记录为 `known_limitations` 而非绕过；Phase 20 “六模型无资产”更正为仅 groundingdino/groundedsam2 无资产；`readme.md`/`readme_zh.md` 补充 placeholder token ID `int64(rune)+1000` 说明。未改模型/图/权重/manifest/M6 阈值；剩余任务见 `doc/vlm_phase21_vision_dedup_regression_report.md` §5 与 ADR 0022。

## 21. Phase 22 状态注记：视觉模型几何/掩码/ONNX 布局共享与 SAM3 工具统一（2026-12-30）

> §1–§20 的历史数值、哈希与剩余任务均为相应时点的记录，保持原文；本节仅同步 Phase 22 状态。

- **共享化改动**：新增 `vision/internal/modelutil`（stdlib + `vision/internal/onnxmeta`）统一 `SquareImageParams{OrigW,OrigH}`（六模型 `imageParams` 别名，迁移 14 文件字段）、标准 `sigmoid`、`boxCxcywhToXyxy`/`boxXyxyToOrigScale`、显式 `MaskActivation` 的 `ResizeMask`（dfine 概率 / edgecrafter+rfdetr logits 语义不变）、`colorGray255` 移除、模型分辨率表与 3D/4D/元数据回退输入尺寸解析；新增 `vision/internal/sam3util` 合并 sam3/efficientsam3 相同 `utils.go`（保留 10 次平方近似 sigmoid）；yolov11/yolo26 标准 sigmoid 委托共享实现。新增 `vision/internal/modelutil/{geometry_test.go,onnx_test.go}` 与 `vision/internal/sam3util/sam3util_test.go` 逐位参考 parity 单测。
- **验证证据**：纯 Go 新包与既有包测试、`vision/...`/`ort/...` 与 m13/m15/m16/m18/m21 工具测试通过；`gofmt -l` 无输出、`go vet`、`golangci-lint`（`0 issues.`）、`go build ./...` 与导入边界检查通过；重跑 `tools/vlm_m21/visionreg` CPU 真实 ONNX 11 case 通过 `visionregcheck` 且与冻结 `phase21_vision_regression.json`（SHA-256 `110dcc252afdb57007e0d0ec1b0f32ff2ac261a7872e93f977d91d2abb416d6a`）除 `generated_at`/`predict_ms` 外核心字段完全一致。完整日志见 `tools/vlm_m5/out/phase22_validation.log`（`VALIDATION_FAIL=0`）与 `phase22_sha256sums.txt`。
- **限制与状态更新**：未改模型/ONNX 图/权重/manifest/M6 golden/阈值，未新增 GPU/sam3/eff 真实模型回归；关闭 Phase 21 报告 §5 第 8 项六模型几何/mask/helper 与 SAM3 utils 去重；剩余任务见 `doc/vlm_phase22_vision_helper_dedup_report.md` §5 与 ADR 0023。

## 22. Phase 23 状态注记：视觉 letterbox/depth 几何共享与 YOLO 真实 ONNX 回归基线（2026-12-30）

> §1–§21 的历史数值、哈希与剩余任务均为相应时点的记录，保持原文；本节仅同步 Phase 23 状态。

- **共享化改动**：`vision/internal/modelutil` 新增 `LetterboxImageParams{OrigW,OrigH,Scale,PadX,PadY}`、`DepthImageParams{OrigW,OrigH,NewW,NewH}`、`LetterboxBoxToOrig` 与 `LetterboxPointToOrig`；`yolov11`/`yolo26` letterbox `imageParams` 与 `depth_anything3` depth `imageParams` 改为共享类型别名并完成字段迁移；可逐位等价比的 box/point 映射委托共享 helper，差异取整/裁剪分支（yolo11 obb 无裁剪外接框、yolo11 pose 双侧裁剪框、yolo26 obb `math.Round`、seg mask 反向投影）保留原公式并记录于 ADR 0024。DA3 几何抽取包内 `upperBoundResize` 并新增纯 Go `geometry_test.go`。
- **真实 ONNX 回归与限制**：新增 `tools/vlm_m23/visionreg`（schema `m23-vision-regression-v1`）与 `visionregcheck`（25 个变异子测）；先冻结重构前基线 `phase23_vision_regression_pre.json`（SHA-256 `960f55fa...`），重构后 `phase23_vision_regression.json` 通过门禁且由 `Temp/phase23_compare.py` 验证除 `generated_at`/`predict_ms` 外 8 个 case 核心字段完全一致（yolo11 det/seg/obb/pose 预测数 3/2/57/2，yolo26 det/seg/obb/pose 预测数 2/3/55/2，seg mask 2/3）。实测 DA3 `da3-small_518x518.onnx` 静态 `[batch_size,1,3,518,518]` 与当前 `518×336` 预处理冲突，ORT 以 `Got: 336 Expected: 518` 拒绝，记录为 `known_limitations` 且不纳入真实推理 case，不声称 DA3 可用。
- **验证与状态更新**：`gofmt -l` 无输出、`go vet`、`golangci-lint`（`0 issues.`）、`go build ./...`、导入边界、纯 Go/真实工具测试、v1–v4 `crossvalcheck` 与历史选择性哈希/manifest 不变量通过；完整证据见 `tools/vlm_m5/out/phase23_validation.log`（`VALIDATION_FAIL=0`）与 `phase23_sha256sums.txt`。未改模型/ONNX 图/权重/manifest/M6 golden/阈值，未做 GPU 视觉回归或 sam3/efficientsam3 真实模型推理；关闭 Phase 22 报告 §5 第 8 项 letterbox/depth `imageParams` 去重与 YOLO 真实回归缺口；剩余任务见 `doc/vlm_phase23_vision_geometry_dedup_report.md` §5 与 ADR 0024。

## 23. Phase 24 状态注记：视觉子模型 ONNX 图 I/O 契约预检与 DA3 静态输入 fail-fast（2026-12-30）

> §1–§22 的历史数值、哈希与剩余任务均为相应时点的记录，保持原文；本节仅同步 Phase 24 状态。

- **契约预检与路径解析**：`vision/internal/onnxmeta` 新增只读 `GraphIO` 解析（仅标准库 `os`：`TensorInfo`、`GraphIO`、`ParseGraphIO`、`ParseGraphIOFile`，截断/畸形字节安全不 panic）；`vision/internal/modelutil` 新增 `GraphContractError`、`CheckGraphIOContract`（缺名称返回类型化错误，文件读取/解析失败不误报契约不匹配）与 `ParseONNXFirstInputShape`。`sam2`/`sam3`/`efficientsam3` 的 `resolveSubModelPaths` 显式报告缺失 manifest 条目或候选文件不存在（`candidate files`），并在 `NewEngine` 创建 ORT 会话前预检图 I/O 契约（sam2 encoder/decoder、sam3 vision/text/decoder、efficientsam3 vision 输入 `image`），错误带组件前缀且可用 `errors.As` 取到类型化错误。`depth_anything3` 新增 `ErrStaticInputMismatch`，在预处理后对静态 5D `518×518` 输入形状不匹配的图像 fail-fast（错误含模型/原图/预处理尺寸）。
- **真实 CPU 回归与门禁**：新增 `tools/vlm_m24/visionreg`（schema `m24-vision-regression-v1`，5 case）与纯 Go `visionregcheck`（36 个变异子测）；冻结报告 `tools/vlm_m5/out/phase24_vision_regression.json`（7,173 B / 195 LF / SHA-256 `ae5b348c20a281c0bef3ea23e4c74f417e6e5840608c172b01b465f00107541d`）通过门禁，两次独立重跑除 `generated_at`/`predict_ms` 外核心字段完全一致：DA3 518×518 正向得到 depth/conf 268,324 值（`4c198409…`）、800×534→518×336 被 `ErrStaticInputMismatch` 拒绝；sam2 `person.jpg` 点提示 score≈0.900465 / 非零 mask 419,700（`a4f9c7a1…`）；legacy `models/sam3` 在 vision encoder 契约预检被拒（未创建会话）；`models/sam31` box 提示 score≈0.920213 / 非零 mask 51,697（`7682e0f0…`）。
- **验证与限制**：`gofmt`、`go vet`、`golangci-lint`（`0 issues.`）、`go build ./...`、相关单测/工具测试、导入边界（`onnxmeta` 仅 `os`、`modelutil` 依赖集合不变）、v1–v4 crossval 门禁、历史选择性哈希与 manifest SHA/图契约不变量全部通过；完整证据见 `tools/vlm_m5/out/phase24_validation.log`（`VALIDATION_FAIL=0`）与 `phase24_sha256sums.txt`。未改模型/ONNX 图/权重/manifest/M6 golden/阈值，未做 GPU 视觉回归；`efficientsam3` 无资产仅单测，DA3 仅原生 518×518 可执行；legacy sam3 被明确拒绝，sam31 为可用 SAM3 资产。剩余任务见 `doc/vlm_phase24_vision_contract_preflight_report.md` §5 与 ADR 0025。
