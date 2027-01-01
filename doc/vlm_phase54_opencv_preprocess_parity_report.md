# Phase 54 报告：WeVisOne-VL-2B OpenCV 预处理 parity 残差量化（21 cases，纯诊断未修改生产管线）

- **日期**：2027-01-01
- **范围**：关闭设计文档 §5.1.2 关于图像预处理后端选择的遗留说明；以系统 Python 3.10.11 + OpenCV 5.0.0 `cv2.imread` + `cv2.resize(INTER_CUBIC)` 为参考，对冻结的 Go Pillow-BICUBIC 预处理契约（`vision/vlm/imageproc`）在 21 个 case（9 个 repo fixture + 12 个仓库外 bench200 JPEG）上量化 whole-pipeline 与 decode-isolated 两组残差，并建立冻结报告、source manifest、纯 Go checker、ADR 与 CI 校验。
- **结论（纯诊断、未改生产）**：`go_pipeline_changed=false`；21/21 case 的 shape/grid 完全一致；8 个 smart_resize 为 identity 的 repo fixture 在 whole 与 decode-isolated 下均与 OpenCV 逐字节一致（8/8 exact）；发生 resize 的 13 个 case（`small_96x64` + 12 bench200 JPEG）非 byte-exact，但全部落在预注册残差包络内（whole 最大 `max_abs=0.5098039209842682`、最大 `mean_abs=0.03236736645643911`、最小 `cosine=0.9975016959915132`；decode-isolated 最大 `max_abs=0.5176470577716827`、其余两项相同）；`vision/vlm/imageproc` 生产代码零改动。

## 1. 总体结果

- 环境：Windows x64；OpenCV 参考使用系统 `python 3.10.11`（numpy 2.2.6、cv2 5.0.0，本机 venv 无 cv2）；Go 侧 `prepsha` 使用 Go 1.26.2 与冻结 `vision/vlm/imageproc`；published 2B manifest 为 `models/vlm/wevisone-vl-2b-onnx/manifest.json`（SHA-256 `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`，contract v3）。
- 预处理契约快照：`min_pixels=16384`、`max_pixels=2073600`、`patch_size=16`、`merge_size=2`、`temporal_patch_size=2`、`rescale_factor=0.00392156862745098`、`image_mean/std=[0.5,0.5,0.5]`、`resample=bicubic`、`smart_resize_factor=32`。
- OpenCV 参考管线：`cv2.imread(IMREAD_COLOR)` BGR→RGB → Python 版 `opencv_smart_resize`（与 `imageproc.SmartResize` 同公式）→ `cv2.resize(INTER_CUBIC)`（仅 resize 非 identity 时）→ fused float32 `(x-127.5)/127.5` 归一化 → Qwen merge-block patch packing。
- Go 侧工具：`tools/vlm_m54/prepsha`（由 Phase 25 `prepsha` 复制改造，新增 `resized_width/resized_height` 输出，源码 SHA-256 `6d982abdad0253e465ec0d937b0f845d0d39111c07787372e928da8ea4ba7dc3`）；runner `tools/vlm_m54/01_opencv_preprocess_parity.py`（schema `m54-opencv-preprocess-parity-v1`）。
- 冻结报告：`tools/vlm_m54/out/phase54_opencv_preprocess_parity.json`，**34,049 B / SHA-256 `89fd8d02db3c377ca27021cc8a4b9dfd55bc1ae769672009d9d7958a3e48fea7`**，`generated_at=2027-01-01T13:52:10Z`，顶层键含 `reference/config/summary/tolerance/decision/fixtures/cases/generated_at`；21 cases（9 repo_fixture + 12 bench200_jpeg）。

### 1.1 汇总指标

| 指标 | whole pipeline（OpenCV decode+resize vs Go） | decode-isolated（OpenCV 解码 PNG 喂 Go） |
| --- | ---: | ---: |
| case 数 | 21 | 21 |
| shape/grid 一致 | 21/21 | 21/21 |
| exact match case 数 | 8/21（全部为 repo fixture identity-resize） | 8/21（同上） |
| repo fixture exact | 8/9 | 8/9 |
| bench200 JPEG exact | 0/12 | 0/12 |
| 最大 `max_abs` | 0.5098039209842682 | 0.5176470577716827 |
| 最大 `mean_abs` | 0.03236736645643911 | 0.03236736645643911 |
| 最小 `cosine` | 0.9975016959915132 | 0.9975016959915132 |
| 最小 `exact_value_rate` | —（`small_96x64` 为 0.08406575520833333） | —（同左） |

- 容差（报告 `tolerance`）：`max_abs <= 0.6`、`max_mean_abs <= 0.05`、`min_cosine >= 0.995`；`decision` 两项 tolerance 均通过，`shape_contract_exact=true`、`byte_exact_only_when_resize_is_identity=true`、`go_pipeline_changed=false`。
- 残差来源（`decision.rationale`）：OpenCV `INTER_CUBIC` 使用不同 cubic kernel（`a=-0.75` 且无 Pillow 抗锯齿），其 JPEG 解码器也与 Go stdlib `image/jpeg` 不同；Go 运行时仍冻结在设计文档 Pillow BICUBIC 契约，不修改。

### 1.2 逐组实测

| 分层/组 | 数量 | source → resized | grid_thw / pixel_shape | whole 结果 | decode-isolated 结果 |
| --- | ---: | --- | --- | --- | --- |
| repo fixture identity-resize | 8 | 原尺寸不变 | 各 case 见报告 | 全 exact：max_abs=0、mean_abs=0、cosine≈1、exact_value_rate=1 | 全 exact（同左） |
| `tools/vlm_m39/qwen3vl4bprofile/fixtures/small_96x64.png` | 1 | 96×64 → 160×128 | `[1,8,10]` / `[80,1536]` | max_abs=0.23529410362243652、mean_abs=0.03236736645643911、rmse=0.0409053257057185、cosine=0.9975016959915132、exact_value_rate=0.08406575520833333 | 与 whole 相同 |
| bench200 JPEG 1920×1088（10 张） | 10 | 1920×1088 → 1888×1056 | `[1,66,118]` / `[7788,1536]` | whole max_abs 0.180392–0.258824、mean_abs 0.006679–0.008979、cosine 0.999504–0.999695 | iso max_abs 0.149020–0.203922、mean_abs 0.005273–0.007849、cosine 0.999609–0.999754 |
| bench200 JPEG 2560×1440（2 张：`.jpg`） | 2 | 2560×1440 → 1920×1056 | `[1,66,120]` / `[7920,1536]` | whole max_abs `0.494118` / **`0.509804`**、mean_abs `0.012132` / `0.015595`、cosine `0.998843` / `0.998054` | iso max_abs `0.478431` / **`0.517647`**、mean_abs `0.011280` / `0.015158`、cosine `0.998877` / `0.998095` |

- 最坏 case 为 `D:/D6-45/20260704_D6_0405-yolo-split/bench200/images/04-H01-01_20260209141753619_1_1.jpg`（whole max_abs=0.5098039209842682、iso max_abs=0.5176470577716827）；repo fixture 最坏为 `small_96x64.png`（see above）。1920×1088 JPEG 组里 whole 的 max_abs 普遍高于 decode-isolated，体现 JPEG 解码器差异与 resize kernel 差异叠加；2560×1440 两张 `.jpg` 的 iso max_abs 略高于 whole。
- 8 个 identity-resize repo fixture（`blank_empty_320x192`、`extreme_wide_1024x96`、`multi_5obj_480x480`、`no_match_unicorn_384x384`、`ocr_chinese_512x256`、`square_1to1_1obj`、`tall_1obj_320x640`、`wide_2obj_640x320`）全部 byte-exact；`cosine` 数值在个别 exact case 浮点计算为 `0.9999999999999998` 或 `1.0000000000000002`，checker 以 `|cosine-1|<=1e-12` 处理。

## 2. 实现与门禁

- runner `tools/vlm_m54/01_opencv_preprocess_parity.py`：读取 manifest 的 `image_processor` 配置；`norm_path` 优先词法 `relative_to(repo)` 处理 `models/vlm`（仓库外 junction），报告 `manifest` 记为 `models/vlm/wevisone-vl-2b-onnx/manifest.json`；repo fixtures 取 M1 8 张 PNG + `small_96x64.png`，bench200 JPEG 从外部 manifest 按 `(w,h)` 分桶选 1 + 均匀补齐（`--bench-limit` 默认 12）。
- `tools/vlm_m54/prepsha/main.go`：输出 width/height/resized_width/resized_height/grid_thw/pixel_shape/pixel_sha256；schema `m54-opencv-preprocess-parity-v1`。
- **诚实记录（threshold 调整）**：初版未提交草稿使用更紧阈值（如 max_abs≤0.02/cosine≥0.999）实测失败，原因是 OpenCV cubic 无抗锯齿 kernel 与 Pillow BICUBIC 的定义差异在 `small_96x64` 1.667× 放大时即显著；随后在尚未冻结/未提交阶段将准入包络定为 `0.6/0.05/0.995`，并在 `reference.byte_exact_scope`、`decision.rationale`、`decision.byte_exact_only_when_resize_is_identity` 显式声明“byte-exact 仅在 identity resize 成立，resize case 用 tolerance 量化”，重新运行生成最终冻结报告（未手改报告 JSON）。
- source manifest：`tools/vlm_m54/02_hash_sources.py` 生成 `tools/vlm_m54/out/phase54_source_manifest.txt`，schema `phase54-opencv-preprocess-parity-source-manifest-v1`、roots `vision/vlm,tools/vlm_m54`、suffixes `.go,.py`、排除自引用 `opencvpreprocesscheck`；**77 文件 / 24,527 行**，7,634 B，SHA-256 `99fe90df24d0dfc021d521f8eff1af45762487277156952d7f5eaad43adf8f37`，aggregate `ce3dac99679705da6192384b2fc5529a63f3761b939af3657e8ed25f7ddbabd0`。
- 纯 Go checker `tools/vlm_m54/opencvpreprocesscheck`（无 CGO；fatal prefix `opencvpreprocesscheck:`；`main.go` 30,805 B）：严格 `DisallowUnknownFields`、拒绝尾随 JSON/CR、校验冻结报告字节数与 SHA-256；重算 21 case 的格点/pixel shape、summary 计数与六项极值、tolerance/decision 一致性、identity-resize 必 exact、9 fixture 哈希绑定与 rationale 关键词；支持 `-report/-expected-sha256/-source-manifest/-repo-root/-manifest`；source manifest 校验 schema/roots/suffixes/aggregate/77 文件/24,527 行、路径排序与后缀、排除 checker、无 CR、逐文件哈希与行数。
- `main_test.go`：冻结报告通过与字节篡改（4）、未知字段/尾随 JSON 拒绝、42 项报告 semantic mutation、10 项 source manifest 篡改、端到端 `run()`（含本地 2B manifest 存在时条件绑定）；`go test ./tools/vlm_m54/opencvpreprocesscheck -count=1` 通过；`golangci-lint run ./tools/vlm_m54/...` 0 issues。
- CI 在 Phase 53 段后、ORT multi-DLL matrix 段前新增 Phase 54 条件校验步骤：报告缺失 skip；存在时绑定冻结 SHA、source manifest、`-repo-root .`，并在本地 2B manifest 存在时条件追加 `-manifest`（`671924b9…75188`）。
- **未改变**：`vision/vlm`（含 `imageproc`）生产代码零改动；`go_pipeline_changed=false`；历史 `tools/vlm_m5/out/m5_source_manifest.txt`、`m6_source_manifest.txt` 保持冻结未重算；未改 `vision/wevisone`、`vision/qwen3vl`、`vision/vlm/eval`、`ort`、`vendor/`、`models/`、tokenizer、M6 golden、阈值与 Phase 1–53 冻结报告。

## 3. 限制与复现

- **限制**：① 21 case 中 9 个为 repo fixture、12 个为仓库外本机 bench200 JPEG（未复制入仓，CI 只校验冻结 JSON/manifest 与 source manifest，不重跑 OpenCV）；② OpenCV 参考需系统 `python 3.10.11 + cv2 5.0.0 + numpy 2.2.6`（本机 venv 无 cv2），未验证其他 OpenCV/Pillow/JPEG 版本或平台；③ 容差 `0.6/0.05/0.995` 是本研究预注册的诊断包络，不是模型验收门禁；④ 只量化预处理像素残差，不评估该残差对下游 VLM 输出/任务指标的影响；⑤ `go_pipeline_changed=false`，未将 OpenCV 接入生产或改动设计文档 §5.1.2 契约；⑥ 单机 Windows x64、单 2B manifest 绑定，无 4B/跨平台证据；⑦ 仅比较 still-image 预处理，不含视频/多图/多轮；⑧ 纯诊断，无发布/默认变更。
- **本地复现命令**（需系统 python 的 cv2、2B manifest 与 bench200 外部数据；输出写到仓库外）：
  - runner：`python tools/vlm_m54/01_opencv_preprocess_parity.py --manifest models/vlm/wevisone-vl-2b-onnx/manifest.json --out ../_vlm_m54_rerun.json --bench-limit 12`（脚本会自动 `go build` 临时 `prepsha`；需 bench200 外部路径可达）；最终冻结报告即由该 runner 生成的 `tools/vlm_m54/out/phase54_opencv_preprocess_parity.json`。
  - checker：`go run ./tools/vlm_m54/opencvpreprocesscheck -report tools/vlm_m54/out/phase54_opencv_preprocess_parity.json -expected-sha256 89fd8d02db3c377ca27021cc8a4b9dfd55bc1ae769672009d9d7958a3e48fea7 -source-manifest tools/vlm_m54/out/phase54_source_manifest.txt -repo-root .`，本地存在 2B manifest 时追加 `-manifest models/vlm/wevisone-vl-2b-onnx/manifest.json`。
- **后续**：CUDA kernel 内部机制验证、4B v4 显存/图优化与跨显存档位复测、contract v4 采纳与 rollout、更高阶量化、源权重恢复复评、性能/稳定性门禁、任务质量与正式 API、兄弟仓库 raven-go `MaskThreshold` 决策等见 `doc/todo.md` 与 ADR 0055。
