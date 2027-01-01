# ADR 0055: WeVisOne-VL-2B OpenCV 预处理 parity 残差量化（21 case，纯诊断未修改生产管线）

- **状态**：Accepted
- **日期**：2027-01-01
- **适用阶段**：Phase 54（关闭设计文档 §5.1.2 关于图像预处理后端选择的遗留说明；不修改已发布制品、ONNX 图、权重、M6 golden、阈值与 Phase 1–53 冻结报告）

## 背景

1. 冻结设计文档 §5.1.2 规定预处理契约为 **Pillow BICUBIC + `pixel * rescale_factor` → `(x - 0.5) / 0.5` float32**；Go 运行时 `vision/vlm/imageproc` 已实现该契约并通过 Phase 25 的 Pillow/HF parity 校验。
2. Phase 25 遗留说明：若换成 OpenCV（`cv2`）作为参考或替代后端，数值会因 cubic kernel（OpenCV `INTER_CUBIC` 的 `a=-0.75` 且无 Pillow 抗锯齿）、JPEG 解码器（OpenCV libjpeg vs Go stdlib `image/jpeg`）与 resize 路径而不同；需要把该差值量化为可审查的冻结证据，而不是口头假设“等价”。
3. 约束：Phase 54 是**纯诊断**，`go_pipeline_changed=false`，不修改 `vision/vlm/imageproc` 生产代码；新增独立版本化目录 `tools/vlm_m54/`，仓库外临时产物仅放 `_vlm_m54*`；published 2B manifest 保持 `671924b9…75188`（contract v3），所有既有冻结报告与历史 m5/m6 源码清单不变。

## 决策

### 1. 参考实现与对照口径

- 参考后端 = 系统 `python`（3.10.11）+ `cv2 5.0.0` + `numpy 2.2.6`（本机 venv 无 cv2，因此 runner 脚本必须用系统 python；结果与版本在报告 `reference` 中冻结）。
- OpenCV 参考管线（whole pipeline）：`cv2.imread(IMREAD_COLOR)`（BGR）→ BGR→RGB → Python 版 `opencv_smart_resize`（与 `imageproc.SmartResize` 同公式：32 对齐、`max_pixels=2073600` / `min_pixels=16384`、ratio>200 报错）→ `cv2.resize(INTER_CUBIC)`（仅尺寸变化时）→ fused float32 `(x-127.5)/127.5` 归一化 → Qwen merge-block patch packing（`blockY, blockX, intraY, intraX, c, temporal, py, px`）。
- 两套对照：
  - **whole pipeline**：OpenCV 解码 + OpenCV resize/normalize/packing vs Go `image.Decode` + `imageproc.Process`；
  - **decode-isolated**：OpenCV 解码 PNG 后再喂给 Go（`tools/vlm_m54/prepsha`），隔离 JPEG/PNG 解码器差异，仅比较 resize/normalize/packing。
- 报告同时记录每个 case 的 `grid_thw`、`pixel_shape`、`resized_width/height`、OpenCV/Go pixel SHA-256、max_abs/mean_abs/rmse/cosine/exact_value_rate 与 exact match 标记。

### 2. 数据集与分层（21 case）

- **repo fixtures（9）**：`tools/vlm_m1/fixtures/images/` 8 张 M1 golden PNG（`blank_empty_320x192`、`extreme_wide_1024x96`、`multi_5obj_480x480`、`no_match_unicorn_384x384`、`ocr_chinese_512x256`、`square_1to1_1obj`、`tall_1obj_320x640`、`wide_2obj_640x320`）+ `tools/vlm_m39/qwen3vl4bprofile/fixtures/small_96x64.png`。
- **bench200 JPEG（12）**：从 `D:\D6-45\20260704_D6_0405-yolo-split\bench200\manifest.json` 按 `(w,h)` 分桶各取 1 并均匀补齐，作为异构 JPEG/解码器覆盖；这些路径为仓库外本机数据，报告仅记录路径、source SHA 与像素统计，不复制大图入仓。
- 目录：`tools/vlm_m54/01_opencv_preprocess_parity.py`（runner，schema `m54-opencv-preprocess-parity-v1`，`--manifest/--out/--bench-limit`，默认 12）与 `tools/vlm_m54/prepsha/main.go`（Go 侧像素/形状/哈希导出，由 Phase 25 `prepsha` 复制改造，新增 `resized_width/resized_height`，`go_tool_source_sha256=6d982abd…7dc3`）。
- 路径口径：`models/vlm` 是仓库外 junction，脚本 `norm_path` 先做词法 `relative_to(repo)` 再回退 resolve，报告 `manifest` 记录为 `models/vlm/wevisone-vl-2b-onnx/manifest.json`（与 Phase 53 一致）。

### 3. 容差与判定（预注册并显式声明）

- shape/grid contract **处处精确一致**：21/21 case 的 `grid_thw` 与 `pixel_shape` 完全一致（`all_shapes_and_grid_match=true`）。
- **byte-exact 只在 smart_resize 为 identity 时成立**：8 个 repo fixture 未触发 resize（`resized == source`），OpenCV whole 与 decode-isolated 均与 Go 逐字节相同（max_abs=0、exact_value_rate=1）；`small_96x64`（96×64 → 160×128）与 12 个 bench200 JPEG 发生 resize，均非 byte-exact。
- 残差包络（冻结在报告 `tolerance`）：`max_abs <= 0.6`、`max_mean_abs <= 0.05`、`min_cosine >= 0.995`；21 case 的 Go whole vs OpenCV 实测最大 `max_abs=0.5098039209842682`、最大 `mean_abs=0.03236736645643911`、最小 `cosine=0.9975016959915132`；decode-isolated 最大 `max_abs=0.5176470577716827`、其他两项相同，均在包络内。
- **诚实记录**：初版在尚未提交的 runner 草稿中曾尝试 `max_abs<=0.02`/`min_cosine>=0.999` 等更紧阈值，实测立即失败（`small_96x64` 放大 1.667× 时 OpenCV 无抗锯齿 cubic 与 Pillow BICUBIC 差异显著），原因是阈值未考虑 kernel 定义差异；随后在尚未冻结/未提交阶段将容差调整为上述包络，并在报告 `reference.byte_exact_scope` 与 `decision.rationale` 显式声明“byte-exact 仅 identity-resize；resized 用 tolerance 量化”，重新运行生成最终冻结报告（非手改 JSON）。
- 最终 `decision`：`go_pipeline_changed=false`、`shape_contract_exact=true`、`opencv_decode_isolated_tolerance_passed=true`、`opencv_whole_pipeline_tolerance_passed=true`、`byte_exact_only_when_resize_is_identity=true`。

### 4. 冻结报告、源码清单与门禁

- 冻结报告：`tools/vlm_m54/out/phase54_opencv_preprocess_parity.json`，**34,049 B / SHA-256 `89fd8d02db3c377ca27021cc8a4b9dfd55bc1ae769672009d9d7958a3e48fea7`**，`generated_at=2027-01-01T13:52:10Z`，21 cases（9 repo fixture / 12 bench200 JPEG）、21 shapes/grid match、8 whole exact、8 isolated exact、max_abs/mean_abs/cosine 如上述。
- 源码清单：`tools/vlm_m54/02_hash_sources.py` 生成 `tools/vlm_m54/out/phase54_source_manifest.txt`（schema `phase54-opencv-preprocess-parity-source-manifest-v1`、roots `vision/vlm,tools/vlm_m54`、suffixes `.go,.py`、排除自引用 `opencvpreprocesscheck`）：**77 文件 / 24,527 行**，7,634 B，SHA-256 `99fe90df24d0dfc021d521f8eff1af45762487277156952d7f5eaad43adf8f37`，aggregate `ce3dac99679705da6192384b2fc5529a63f3761b939af3657e8ed25f7ddbabd0`。
- 纯 Go checker：`tools/vlm_m54/opencvpreprocesscheck`（无 CGO / 无 Python/OpenCV/ORT/DLL/数据集依赖，fatal prefix `opencvpreprocesscheck:`，30,805 B），严格 `DisallowUnknownFields` + 拒绝尾随 JSON + CR/字节长度/SHA 校验；重算 21 case 的 grid/pixel shape、summary 计数与六项极值、tolerance 判定、byte-scope 一致性、9 fixture 哈希绑定、decision rationale 关键词，并校验 source manifest 头部/排序/后缀/root/自引用/aggregate/逐文件哈希与行数；支持 `-report/-expected-sha256/-source-manifest/-repo-root/-manifest`（published 2B manifest SHA 绑定）。`main_test.go` 覆盖 42 项报告 semantic mutation、10 项 source manifest 篡改、4 项冻结报告字节篡改、未知字段/尾随 JSON 拒绝与端到端 `run()`。
- CI 在 Phase 53 步骤后、ORT multi-DLL matrix 前新增条件步骤：报告缺失 skip；存在时绑定冻结 SHA、source manifest、`-repo-root .`，并在本地 2B manifest 存在时追加 `-manifest`。
- `vision/vlm` 生产代码零改动，`go_pipeline_changed=false`；历史 m5/m6 源码清单保持冻结未重算；`.golangci.yml` 未新增 Phase 54 豁免。

## 后果

- 正面：用可重复的 OpenCV 参考实现量化了设计文档 §5.1.2 的 Pillow-BICUBIC 契约与常见替代后端 OpenCV `INTER_CUBIC` 的残差；明确 shape/grid 完全一致、identity resize 全 byte-exact、resize 场景有界（max_abs≈0.510、mean_abs≈0.0324、cosine≈0.9975），并记录了 JPEG 解码器与 resize 路径的分层贡献；建立冻结报告 + source manifest + 纯 Go checker + CI 门禁。
- 负面/未解决：21 case 中 12 个是仓库外本机 bench200 JPEG，CI 只校验冻结 JSON/source manifest，不重跑 OpenCV（OpenCV 参考需系统 python 3.10 + cv2 5.0.0，venv 无 cv2）；容差包络是本研究预注册的诊断口径，不是模型验收门禁；未改动 Go 预处理管线，也未将 OpenCV 后端引入生产；未做跨平台/不同 OpenCV 版本/不同 Pillow 版本的 kernel 复测。
- 未改变：`vision/vlm/imageproc` 与其余生产代码、`vision/wevisone`、`vision/qwen3vl`、`vision/vlm/eval`、`ort`、`vendor/`、`models/`、tokenizer、M6 golden、阈值、Phase 1–53 冻结报告与历史源码清单；published 2B/4B manifest 仍 contract v3，候选 v4 仍在仓库外未发布。
