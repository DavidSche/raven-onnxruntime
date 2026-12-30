# M1 实施报告（WeVisOne-VL-2B FP32 ONNX 导出与 L1–L5 校验）

> 状态：**PASS（FP32，L1–L5 全部门禁通过）** — M1 产物目录与 `manifest.json` 已生成，只读复核脚本 `tools/vlm_m1/08_verify_artifact.py` 返回 `pass=true`。
>
> 范围：设计文档 `doc/vlm_inference_design.md` §4、§7 的 M1 交付物：三张 FP32 ONNX 图（`vision` / `embed_tokens` / `decoder`）、10 个 golden fixtures、L1–L5 五级校验报告、`manifest.json`（RMP 1.0 + `vlm.schema_version=1`）与阈值 ADR。M1 不包含 Go 业务实现（M2/M3）、FP16/INT 变体（M4）与 mask decoder（M6/Phase 2）。
>
> 代码基线：`git_head = 1aecd455a73625dccdafd29349e153011c651c19`（报告生成时工作树为 dirty：`git_worktree_dirty=true`，脚本目录逐文件 SHA-256 已写入每份报告头的 `tools_vlm_m1_sha256`）。未提交的基线改动与本轮 M1 工具/文档/产物并存，交付 M2 前建议按范围拆分提交（不夹带无关改动）。
>
> 证据目录：`../_vlm_m1/`（`debug_graphs/`、`golden/`、`output/`、`tmp/`）；产物目录：`models/vlm/wevisone-vl-2b-onnx/`；工具：`tools/vlm_m1/`；ADR：`doc/adr/`。

---

## 1. 结论摘要

| M1 退出条件 | 结果 | 关键证据 |
|---|---|---|
| 三张 FP32 ONNX 图导出、加载成功 | **PASS** | `fp32/vision.onnx`、`fp32/embed_tokens.onnx`、`fp32/decoder.onnx` + `.onnx.data` 外部权重；契约版本 1、opset 21 / IR 10；三图 ORT 加载并执行通过 |
| 标准算子、无贡献/自定义算子、无 `ai.onnx.ml` | **PASS** | 导出仅使用 opset 21 标准算子；attention mask 用 float 4D mask 自建（0 / `np.finfo(np.float32).min`）；外部数据确定性写出（64 B 对齐、固定顺序、临时文件 + `os.replace` + `fsync`） |
| 真 FP32 HF golden（禁止 bf16 冒充）+ 样例覆盖 | **PASS** | meta-device 构造 + 自写 safetensors 流式加载，真 FP32 权重/激活，固定 IEEE precision 开关；10 个 case（含 2 个诊断 vision fixture + 10 个 golden case，其中 1 个 teacher-forced `<OBJ>` capture） |
| L1 视觉子图数值对齐 | **PASS** | `vision_debug_4x4` 27/27 tensors，worst `max_abs=5.737e-03`、ratio `2.549e-03`；`vision_debug_14x22` 27/27，worst `max_abs=0.3317`、ratio `0.1275` |
| L2 视觉 delivery 数值对齐 | **PASS** | 两个 debug 图 `4/4`；`fp32/vision.onnx` 10 case 全通过，worst `max_abs=5.107e-04`、`cos>=0.99999999946`、worst excess ratio `0.3228`（`ocr_chinese_512x256`） |
| L3 文本隐藏/KV 数值对齐 + `<OBJ>` pre-norm 捕获 | **PASS** | `embed_tokens` 10 case `max_abs=0.0`（逐位一致）+ 空 `image_features` smoke；L3 worst excess ratio `0.0649`（`prefill_kv_27_value`）；`<OBJ>` debug/delivery 双路径 `max_abs=4.616e-04` |
| L4 文本 logits top-k 对齐 | **PASS** | 10 case 全部 top1 match、top5/10/20 overlap = 1.0，near-tie = 0，min top1 margin `1.6179`，worst excess ratio `1.334e-02` |
| L5 端到端 greedy 生成 | **PASS** | 9 个 generate case 全 `greedy_exact=True`；138/138 token、64/64 坐标 token 匹配；9 case 的 task boxes IoU 全为 `1.0000`；parse/stop/OBJ count/position 全 1.0；空预测率差 0.0 |
| 报告字段/哈希/版本可审计 + manifest 能力诚实声明 | **PASS** | 三份报告均有 provenance header（模型/权重/tokenizer/processor/脚本/工具哈希、ORT 1.32.0、CPU EP、seed、threshold version、ADR）；`manifest.json` 仅声明已验证的 `fp32` / `separate-embedding` / 3 个 task / `eps_verified=["cpu"]` |
| 阈值变更文档化、不静默放宽 | **PASS** | v1→v2（ADR 0001）→v3（ADR 0002，current `m1-fp32-thresholds-v3`）；L4 top-k 门槛与未来 FP16/INT 门槛不变；报告保留 raw 指标与 normalization 指标 |

**总体结论：M1 通过，可进入 M2（Go 前端：tokenizer / 图像预处理 / M-RoPE / prompt 与解析）与 M3（Go runtime：严格 EP、三 session 调度、greedy/sampling、KV 复用）。**

---

## 2. Provenance（精确版本与哈希）

### 2.1 模型与上游文件

| 项目 | 值 |
|---|---|
| 源模型 | `tencent/WeVisOne-VL-2B`，revision `fcf8c8ca7fa481b514005ef591c8b72bed39618a`（`model_revision = tencent/WeVisOne-VL-2B@fcf8c8ca...`） |
| 源模型目录（本地只读） | `models/vlm/wevisone-vl-2b-source/` |
| `model.safetensors` | SHA-256 `5a843ab41b29946a712608a8f27e04149c5923d979d93973dac14ca4565f5f9e`（4,883,565,184 B，BF16 源权重，加载时扩宽为 FP32） |
| `tokenizer.json` | SHA-256 `3bb172429b952469b51c64783f52fa01c26d1b30f1f31a4693e385a43f9cfc5e`（11,607,393 B） |
| `processor_config.json` | 哈希记录于 `export_record_fp32.json` / 各报告 `processor_hashes`（`Qwen3VLProcessor` + `Qwen2VLImageProcessor`） |
| 官方 `wevisone_vl` 源码 pin | 仓库 `../_vlm_m0/official_repo/wevisone_vl/`，commit `80ecbdddb9526727c312f2c837d97e0ddf04e01f` |
| 导出器版本 | `raven-vlm-onnx-exporter/1.0.0`（`tools/vlm_m1/02_export_onnx.py`） |
| 图契约版本 | `graph_contract_version = 1`；VLM manifest schema `vlm.schema_version = 1` |
| 阈值版本 | `m1-fp32-thresholds-v3`（`tools/vlm_m1/_common.py`）；ADR 0001/0002；索引 `doc/adr/README.md` |

### 2.2 工具链与执行环境

| 项目 | 值 |
|---|---|
| 仓库基线 | `git_head = 1aecd455a73625dccdafd29349e153011c651c19`；`git_worktree_dirty = true` |
| 独立 venv | `../_vlm_m0/venv_m0/Scripts/python.exe`，Python **3.11.9**（Win32） |
| 数值/导出栈 | torch `2.11.0+cu130`、transformers `5.12.1`、tokenizers `0.22.2`、onnx `1.24.0`、onnxscript `0.7.2`、pillow `12.2.0`、numpy `2.2.6`、safetensors `0.8.0` |
| ONNX Runtime（校验） | **1.32.0**，Python wheel；`CPUExecutionProvider`（Python wheel 仅暴露 Azure/CPU EP） |
| GPU | NVIDIA GeForce RTX 4070 Ti（12,878,086,144 B，driver 621.47，CUDA 13.5.1，cuDNN 9.29.0.40） |
| 参考实现 | 真 FP32（非 bf16）；固定 `torch.backends.cuda.matmul.fp32_precision='ieee'`、`torch.backends.cudnn.conv.fp32_precision='ieee'`（同时关闭 TF32）；`reference_precision="fp32"`、`reference_device="cuda:0"`（L1/L2 子模块加载避免整模 CPU 内存不足；所有 golden 由同一 FP32 参考生成） |
| 校验 seed | `20261223`（`M1_SEED`） |
| 校验脚本 | `04_validate_vision.py`（L1/L2）、`05_validate_text.py`（L3/L4）、`06_validate_e2e.py`（L5）；装配/复核 `07_write_manifest.py`、`08_verify_artifact.py` |

报告头的 `tools_vlm_m1_sha256` 是各校验脚本运行时对 `tools/vlm_m1/*.py` 的快照；
本轮最终一次重跑已把全部 13 个工具脚本（含 `07_write_manifest.py`、`08_verify_artifact.py`）纳入快照，
并已逐文件核对快照哈希与当前工作树一致。`07`/`08` 不参与数值判定。

---

## 3. 产物目录与 manifest

产物目录：`models/vlm/wevisone-vl-2b-onnx/`（体积见下表）

| 文件 | 大小（约） | SHA-256（关键项） |
|---|---|---|
| `manifest.json` | 12 KB | `984edc52ed6a1076a5ccaf2ad63a2c53efbe2c32cbfc04a553b9505c3c3bcd5a`（15 个声明文件校验通过） |
| `tokenizer.json` | 12 MB | `3bb172429b952469b51c64783f52fa01c26d1b30f1f31a4693e385a43f9cfc5e` |
| `tokenizer_config.json` / `processor_config.json` / `config.json` / `chat_template.jinja` | — | 哈希列入 `vlm.files` |
| `fp32/vision.onnx` | 1.6 MB | `0bb6d7c313b0812e4bbe542a7d0a0518aa85549b6b64f40315bb20ac9032d8bf` |
| `fp32/vision.onnx.data` | 1,626,341,376 B | `e2588957c647b8fcc5444ab131a18cb06c6040dafba83e408614c50789358bab` |
| `fp32/embed_tokens.onnx` | 758 B | `8c5f9eabd520403fcdd36462ad285d1528c8febdd42d9c427b515dcbfcf4f9d5f` |
| `fp32/embed_tokens.onnx.data` | 1,250,754,560 B | `2c440d4ee7e1a6938884de042659f811ac097abfd5087d06143b6a845ce90072` |
| `fp32/decoder.onnx` | 767,354 B | `7e89f3ad62545a7cd6b2829fc9ed9b522e2c38d35aa59fd7e57e86a38f8f3338` |
| `fp32/decoder.onnx.data` | 6,887,899,136 B | `52e8c3769d6356b753c334a440f1099fef4fc389ca3eeb99c0239463dd0c367f` |
| `export_record_fp32.json` | 214 KB | 记录 environment、source files、每张图 opset/IR、输入输出、节点统计、blob 哈希与导出耗时 |
| `validation-report-fp32-L1-L2-vision.json` | 419 KB | `489420ad878ef62f2eb0ed17f6a00dff1fb671e9f277a27ad8cbdf8847f38364` |
| `validation-report-fp32-L3-L4-text.json` | 1.5 MB | `3d3a2edf4c15a66d6af33b8cc3f19325438ee6bb45213e2305d6653aeca94c77` |
| `validation-report-fp32-L5-e2e.json` | 159 KB | `7f9ef31a88c8dea389894dba649a342b177423624124b9c7ff28c7ec08f46408` |

`manifest.json` 要点（完整值见文件）：

- RMP 1.0 基础字段：`format_version="1.0"`、`model_type="vlm"`、`model_version="1.0.0"`、`task="vlm"`、`runtime="onnxruntime"`、`sub_models={vision,embed_tokens,decoder}`、`params.precision="fp32"`、`params.max_text_len=8192`。
- `vlm.schema_version=1`、`model_revision`、`weights_sha256`、`graph_contract_version=1`、`exporter_version`、`git_head`。
- `vlm.runtime_compat`：`min_ort_version="1.32.0"`、`ort_api_version=32`、`platforms=["windows-x64"]`、`eps_verified=["cpu"]`、`eps_m0_probe_verified=["cuda"]`、`eps_intended=["cuda","cpu"]`、`strict_ep_fallback_disabled=true`。
  - 说明：M1 L1–L5 数值校验在 CPU EP 上完成；M0 Go probe 已验证 CUDA provider 注册 → `GetEpDevices` → 严格 `SessionOptions`（`disable_cpu_ep_fallback=1`）→ CUDA 执行（embed 图）。**完整三图的 CUDA EP L1–L5 校验是 M3 门禁**，通过后才把 `cuda` 加入 `eps_verified`。
- `vlm.capabilities`：`tasks=["detection","segmentation","ocr"]`（各有 M1 L5 fixture 证据，见 `task_evidence`）、`max_text_len=8192`、`single_image_only=true`、`video=false`、`multi_turn=false`、`mask_decoder=false`、`object_hidden_pre_norm=true`、`verified_precisions=["fp32"]`、`graph_layouts=["separate-embedding"]`。
- `vlm.text` / `vlm.vision` / `vlm.image_processor` / `vlm.generation`：完整记录架构参数、特殊 token ID、M-RoPE `[24,20,20]` interleaved、resample=3（bicubic）、patch 排列顺序、官方 engine 默认 `min_pixels=16384` / `max_pixels=2073600`（覆盖 processor_config 的 65536/16777216）、生成默认 `max_new_tokens=4096 / temperature=0.0 / top_p=0.95 / top_k=50 / repetition_penalty=1.05 / stop_token_ids=[151645]`。
- `vlm.quantization`：当前仅 `fp32` 变体 `verified=true`；FP16/INT8/INT4 未导出、未列入 `verified_precisions`，运行时应默认拒绝（除非显式允许未验证变体）。
- `vlm.files`：15 个文件的相对路径 → `{sha256, bytes}`；`08_verify_artifact.py` 逐文件重算哈希/大小，并校验报告字段、阈值版本、源文件哈希、export record 图/blob 哈希、task/精度/能力声明、L2 逐 token 误差字段、L3 position 检查字段、ONNX 标准域/opset/IR/外部数据 64B 对齐与路径不逃逸、以及 ADR 文件存在性。独立 ONNX 审计确认三图仅有默认域 `""`、opset `21`、IR `10`，无 contrib/custom/`ai.onnx.ml`，外部权重仅用相对路径（64B 对齐）。

> Debug 图（`vision_debug.onnx`、`decoder_debug.onnx`）位于仓库外 `../_vlm_m1/debug_graphs/`，与 FP32 产物共享 `.onnx.data`（hardlink），**不随产物分发**；`onnx.checker` 对 hardlink 外部数据的限制已通过 `check=False` + `onnx.load(..., load_external_data=False)` 规避，ORT 正常加载。

---

## 4. ONNX 图契约（契约版本 1）

| 图 | 输入 | 输出 | 备注 |
|---|---|---|---|
| `vision.onnx` / `vision_debug.onnx` | `pixel_values float32 [N_patch,1536]`、`image_grid_thw int64 [1,3]` | delivery：`image_features`、`deepstack_features_0..2`（`[N_merged,2048]`）；debug 另含 `debug_pos_embeds`、`debug_rotary_cos/sin`、`block_00..block_23`（共 31 输出） | 24 层 ViT，patch embed 为 `Conv3d(3,1024,kernel=[2,16,16],stride=[2,16,16])` 展平；`Gelu(approximate="tanh")`；跨 patch 全注意力（非 causal，scale `head_dim**-0.5`）；deepstack 取 `[5,11,17]` 层 merger 输出；图像 T=2 复制帧、S=4 合并布局由上游预处理保证 |
| `embed_tokens.onnx` | `input_ids int64 [B,S]`、`image_features float32 [N_vis,2048]` | `inputs_embeds float32 [B,S,2048]` | 纯 gather + 按 `input_ids == 151655` 的行写入视觉特征；支持 `N_vis=0` 空输入（空 `image_features` smoke 通过） |
| `decoder.onnx` / `decoder_debug.onnx` | 62 输入：`inputs_embeds [B,S,2048]`、`attention_mask int64 [B,total]`、`position_ids int64 [3,B,S]`、`deepstack_0..2 [B,S,2048]`、`past_key_values.{0..27}.{key,value} [B,8,past,128]` | delivery 58 输出：`logits [B,152680]`（last-token slice）、`hidden_last_pre_norm [B,1,2048]`、`present_key_values.{0..27}.{key,value}`；debug 65 输出另含 `layer27_out`、`layer{0,1,2}_{pre,post}` | `deepstack_0..2` 注入 decoder 层 0/1/2；`layer{i}_post` 语义为残差/MLP 之后、deepstack 注入之前；`hidden_last_pre_norm` 取最后 hidden 在 final RMSNorm **之前**；**lm_head 在全序列 final norm 后计算再 slice**（遵守 R5，不做 last-token 前切片）；decoder 输入**不含** `mm_token_type_ids` |

- m-RoPE：`position_ids` 为 `[3,B,S]`；mask 构造复刻 HF `apply_interleaved_mrope` 3 步长交错语义（h/w 阈值 60）；decode 步三轴取 `prompt_max_pos + 1`（由 `rope_delta` 推出，L3/L5 已核验）。
- 图内不含 `ai.onnx.ml`、contrib 或 custom op；外部权重确定性写出（64 B 对齐、固定顺序、临时文件 + `fsync` + `os.replace`）；`onnx.checker` 使用 `check_model(path)` 校验外部数据位于模型目录内。
- 方案 A（`separate-embedding`）为默认布局；方案 B 未导出、未验证，不列入 manifest。

---

## 5. Fixtures 与 FP32 golden

- 原始图像 fixtures：`tools/vlm_m1/fixtures/images/*.png`；配置/输入 IDs/position_ids/golden 引用：`tools/vlm_m1/fixtures/m1_golden.json`。
- Golden NPZ：`../_vlm_m1/golden/`（328 MB，10 个 `case_*.npz` + `vision_debug_4x4.npz` + `vision_debug_14x22.npz`；含完整视觉特征/deepstack、prefill/decode logits & hidden & KV、`obj_pre_norm_hidden` 等）。
- 生成设置（HF golden）：`do_sample=False`、`max_new_tokens=96`、`repetition_penalty=1.05`、`eos=[151645,151643]`、`use_cache=True`；`temperature=0` 为 greedy，transformers 不应用 TopK/TopP/Temperature warper，不消耗 RNG；L5 仅复现 repetition penalty。
- 参考校验：L1/L2 视觉校验按子模块加载 `Qwen3VLVisionModel`，避免整模 FP32 CPU 内存不足；所有参考计算固定 IEEE FP32 precision（非 TF32/bf16）。
- Fixture 覆盖（`m1_golden.json`）：1:1 单目标（`square_1to1_1obj`）、segmentation/`<OBJ>` 路径（`seg_square_1obj`）、宽图双目标（`wide_2obj_640x320`）、高图单目标（`tall_1obj_320x640`）、极端宽高比（`extreme_wide_1024x96`）、中文 OCR（`ocr_chinese_512x256`）、空白图（`blank_empty_320x192`）、多目标 5 boxes（`multi_5obj_480x480`）、无匹配（`no_match_unicorn_384x384`）、teacher-forced `<OBJ>` capture（`obj_capture_square`）。
- 官方协议移植：`_common.py` 逐行移植 `parse_seg_boxes` / `BOX_RE` / `SEG_RE` / `COORD_RE`（坐标 0..1000、`x2>x1`、`y2>y1`），并对官方实现做 7 条 parity 断言；`01_prepare_fixtures.py` 校验坐标 token 映射漂移（`<0>`=151669 … `<1000>`=152669）。
- Fixture/Golden 事实：`<OBJ>` token id `152678`；detection task 不输出 `<OBJ>`，segmentation 才输出 `<OBJ>`（例如 `no_match_unicorn` 生成 `[152670, 92357, 152671, 152672, 6697, 152673, 151645]`，`obj_count=0`）；`seg_square_1obj` 的 `<OBJ>` 位置为 `[9, 15]`。
- 说明：golden 的生成文本/boxes 是 FP32 HF greedy 参考输出，用于实现一致性（parity）验证，不是人工标注的模型质量基准。

---

## 6. 五级校验结果（当前阈值版本 `m1-fp32-thresholds-v3`）

### 6.1 L1 / L2（`validation-report-fp32-L1-L2-vision.json`）

| Fixture | 级别 | 张量数 | 通过 | worst `max_abs` | worst `mean_abs` | worst `cosine` | worst excess ratio |
|---|---|---:|---:|---:|---:|---:|---:|
| `vision_debug_4x4` | L1（debug 激活） | 27 | 27 | `5.737e-03` | `1.847e-05` | `0.999999999995` | `2.549e-03` |
| `vision_debug_14x22` | L1（debug 激活） | 27 | 27 | `0.3317` | `2.112e-04` | `0.999999999312` | `0.1275` |
| `vision_debug_4x4` | L2（merger/deepstack 输出） | 4 | 4 | `6.008e-05` | `2.264e-06` | `0.999999999990` | `1.670e-02` |
| `vision_debug_14x22` | L2（merger/deepstack 输出） | 4 | 4 | `2.666e-04` | `5.823e-06` | `0.999999999467` | `0.1243` |

Delivery `fp32/vision.onnx`：10 个 case 的 4 个输出（`image_features` + 3 个 `deepstack_features_*`）全部通过；`image_features` 的 `max_abs` 范围 `1.078e-04 .. 3.881e-04`，4 个张量总体 `max_abs` 范围 `5.722e-06 .. 5.107e-04`，`cosine >= 0.99999999946`；worst excess ratio = `0.3228`（`ocr_chinese_512x256` 的 `deepstack_features_1`），其余 <= `0.2472`。
- **L2 逐 token 与 deepstack 分项统计**：每个 `[N_tokens, 2048]` 张量都在报告中记录 `per_token_max_abs`（每 token 最大绝对误差列表）、`per_token_count`、`per_token_max_abs_worst`、`per_token_max_abs_mean`、`per_token_max_abs_argmax`；3 个 deepstack 特征分别作为独立 tensor 条目统计（tensor 数量 4 = `image_features` + `deepstack_features_{0,1,2}`）。delivery worst per-token `max_abs = 5.107e-04`（`ocr_chinese_512x256` 的 `deepstack_features_1`，token `109`）；debug worst per-token `max_abs = 2.666e-04`（`vision_debug_14x22` 的 `image_features`，token `54`）。
- 视觉注意力修复（全注意力非 causal / 正确 scale）与激活修复（`Gelu(approximate="tanh")`）均已落入导出图与本轮报告。

### 6.2 L3 / L4（`validation-report-fp32-L3-L4-text.json`）

- **L3 `embed_tokens`**：10/10 case 的 `inputs_embeds` 逐位一致（`max_abs=0.0`、`mean_abs=0.0`，保留 `cosine` 近 1 的浮点记录但按 exact 特例判定）；空 `image_features` smoke（`shape=[1,3,2048]`）通过。
- **L3 position/shape 完全一致检查**：每个 case 的报告新增 `position_checks` 并纳入 L3 通过门禁：prefill `position_ids` 为 `[3,1,S]` int64 且与 fixture 完全逐位相等、`attention_mask` `[1,S]` 与 fixture 一致；generate case 的 decode `position_ids` 为 `[3,1,1]` int64、三轴与 batch 均等于 `prompt_max_pos + 1`（由 `rope_delta` 复核）；debug/delivery 两条路径全部 case 通过。
- **L3 decoder**：debug 与 delivery 双路径的 prefill/decode hidden、所有 28 层 KV、`obj_capture_square` 的 `<OBJ>` pre-norm hidden 全部通过；最差 excess ratio = **`0.0649`**（`seg_square_1obj` 的 `prefill_kv_27_value`：`max_abs=1.320e-03`、`mean_abs=4.291e-05`、`ref_absmax=181.87`）。其他代表值：`prefill_hidden_last_pre_norm` worst `max_abs=1.266e-03`（ratio `3.50e-02`）、`prefill_layer27_out` worst `max_abs=2.051e-02`（`ref_absmax=2483`，ratio `4.68e-02`）、`decode_hidden_last_pre_norm` worst `max_abs=1.099e-03`（ratio `4.48e-02`）、deepstack-off `hidden_last_pre_norm` worst `max_abs=1.694e-03`（ratio `4.39e-02`）。
- **`<OBJ>` pre-norm 捕获**：debug 路径取 `layer27_out[0,obj_index]`，delivery 路径用因果前缀截断取 `hidden_last_pre_norm[0,0,:]`；二者数值相同：`max_abs=4.616e-04`、`mean_abs=8.600e-05`、ratio `3.28e-03`（`ref_absmax ~1.4e3`）。期望 SHA-256 `4fc360cc...` 与 ORT SHA-256 `80fd21a4...` **不相等属预期**（FP32 非 bit-exact；哈希仅作信息记录，门禁采用数值阈值），且捕获点在 final RMSNorm **之前**。
- **deepstack on/off 对比**：HF on vs off 的 logits `max_abs=2.2979`；ORT on vs HF on 误差 `4.625e-05`，ORT off vs HF off 误差 `4.959e-05`，误差远小于 deepstack 效应（`on_error_much_smaller_than_deepstack_effect=true`），证明注入路径生效且语义正确。
- **L4 logits**：debug/delivery 双路径、prefill/decode 全通过；`top1_overlap`、`top5_overlap`、`top10_overlap`、`top20_overlap` 全部 = `1.0`，`near_tie` 次数 = 0，最小 top1 margin `1.6179`（`decoder_debug/obj_capture_square/prefill_logits`），最差 excess ratio `1.334e-02`（logits 绝对误差与 cosine 均远优于门槛；L4 top-k 门槛未变）。

### 6.3 L5 端到端 greedy（`validation-report-fp32-L5-e2e.json`）

流程：`vision.onnx → embed_tokens.onnx → decoder.onnx` prefill，随后 `embed_tokens.onnx → decoder.onnx` 增量 decode；`MAX_NEW_TOKENS=96`、`PENALTY=1.05`、`EOS_IDS={151645,151643}`；严格实现 `RepetitionPenaltyLogitsProcessor`（`v<0 ? v*penalty : v/penalty`），无 temperature/top-k/top-p warper。decode 步 `position_ids` 三轴 = `prompt_max_pos + len(decoded)`，`attention_mask` 追加 1；契约检查 `vision=True / embed_tokens=True / decoder=True`。

| Case | Task | 生成 tokens | 预测 boxes | OBJ count | EOS | min margin | 耗时 (s) |
|---|---|---:|---:|---:|---|---:|---:|
| `square_1to1_1obj` | detection | 16 | 2 | 0 | ✓ | 0.0589 | 14.97 |
| `seg_square_1obj` | segmentation | 18 | 2 | 2 | ✓ | 0.0385 | 15.55 |
| `wide_2obj_640x320` | detection | 16 | 2 | 0 | ✓ | 0.0559 | 15.66 |
| `tall_1obj_320x640` | detection | 16 | 2 | 0 | ✓ | 0.0580 | 15.30 |
| `extreme_wide_1024x96` | detection | 11 | 1 | 0 | ✓ | 0.0186 | 9.43 |
| `ocr_chinese_512x256` | ocr | 12 | 1 | 0 | ✓ | 0.0271 | 10.65 |
| `blank_empty_320x192` | detection | 11 | 1 | 0 | ✓ | 0.5008 | 8.93 |
| `multi_5obj_480x480` | detection | 31 | 5 | 0 | ✓ | 0.0102 | 24.28 |
| `no_match_unicorn_384x384` | detection | 7 | 0 | 0 | ✓ | 7.6400 | 8.45 |

汇总指标（`summary.metrics`）：
- `parse_success_rate=1.0`、`stop_correct_rate=1.0`（全部 EOS 且未截断）、`greedy_exact_rate=1.0`；
- `token_match_rate=1.0`（138/138）、`coord_token_match_rate=1.0`（64/64）；
- `obj_count_match_rate=1.0`、`obj_position_match_rate=1.0`（`seg_square_1obj` positions `[9,15]`）；
- `task_iou_mean=1.0`、`task_iou_min=1.0`、`task_iou_drop=0.0`（贪心最佳配对，9 case boxes 与 golden 完全一致；`no_match_unicorn` 为空预测且与空期望一致）；
- `empty_pred_rate=1/9`、`golden_empty_rate=1/9`、`empty_pred_rate_drop=0.0`、`false_empty_rate=0.0`、`missed_empty_rate=0.0`（`blank_empty` 的 golden 本身输出整图 box，不算空；仅 `no_match_unicorn` 为空）；
- `prefill_next_token_match_rate=1.0`、`decode_step1_logits_pass_rate=1.0`。

其他 L5 观测：
- prefill logits vs golden：`max_abs` `4.197e-05 .. 6.771e-05`（全 pass）；decode step1 logits vs golden：worst `max_abs=1.683e-04`、`mean_abs=2.467e-05`（`ocr_chinese_512x256`，全 pass）；decode step1 hidden worst `max_abs=8.926e-04`、`mean_abs=1.988e-04`（端到端链路误差累积，仍在 v3 门禁内）。
- 生成全程 min margin = `0.0102`（`multi_5obj_480x480`），远高于 near-tie 阈值 `0.001`；`near_tie_samples=[]`。
- **空集合分母修正**：`no_match_unicorn_384x384` 的期望/预测坐标 token 列表均为空；列表比对型比率显式规定 `both empty → rate 1.0, denom 0`，避免 `max(len,len,1)` 把空集合误记为 0 匹配（修正仅影响指标定义，不涉及阈值放宽；修正后整体 coord/token 指标为 1.0）。

### 6.4 阈值模型与 ADR

- **ADR 0001（v2 基础）**：针对模型固有大振幅通道（vision block 23 `|x|~2.6e3`、decoder layer 2 单通道 `~1.35e4`、layer 27 `~1.9e3`），在保留 v1 绝对门槛的基础上增加 `|gap_i| <= atol + rtol*|ref_i|` 与 `mean_abs <= mean_atol + mean_rtol*mean(|ref|)`；`embed_tokens` 仍要求 `max_abs==0`。
- **ADR 0002（当前 v3）**：v2 冻结为历史，新增张量尺度项 `|gap_i| <= atol + rtol*|ref_i| + scale_rtol*max_j|ref_j|`（L1 `scale_rtol=1e-3`、L2 `2e-4`、L3 hidden/KV `1e-4`，L4 `0.0`）；L1/L2 `mean_rtol=1e-4`，L3 `hidden_mean_rtol=2e-5`；报告保留 raw `max_abs`/`mean_abs`/`cosine` 并新增 `ref_absmax`、`max_excess_ratio`、`mean_limit`；主判定字段 `pass_threshold_model`（兼容别名 `pass_v2`）。
- L4 top-k/overlap/margin 门槛与未来 FP16/INT 门槛保持不变；任何未来放宽必须再次新增 threshold-version + ADR，不得静默修改。

---

## 7. 完整性检查与已知边界

### 7.1 设计文档 M1 要求核对

- [x] M0 门禁结论（GO 带条件）已在 `doc/vlm_m0_report.md` 固化；M1 仅实现上述条件范围内的 FP32 产物。
- [x] 三张独立图（Plan A）接口名、动态轴、`graph_contract_version=1` 固化；无 `ai.onnx.ml`/contrib/custom。
- [x] 真 FP32 HF golden（非 bf16）、10 case 覆盖（含 segmentation `<OBJ>`、OCR、空白、多目标、无匹配、极端宽高比、teacher capture）；`lm_head` 全序列计算后 slice；`<OBJ>` pre-final-RMSNorm 双路径。
- [x] L1–L5 全部 JSON 报告：含 provenance、样例 ID、阈值版本、raw + normalized 指标、逐 tensor 判定；L2 含逐 token 最大误差与 3 个 deepstack 分项统计，L3 含显式 prefill/decode position/shape 与 attention mask 完全一致检查；已随产物目录保存。
- [x] `manifest.json` 含 RMP 1.0 基础字段 + `vlm.schema_version=1`、模型 revision/weights/tokenizer/processor 哈希、图契约、runtime_compat、capabilities、生成/预处理参数、quantization、files 哈希清单、validation 报告索引与 ADR 引用。
- [x] `08_verify_artifact.py` 只读门禁 PASS（15 个文件哈希/大小、报告 27 个必需字段、阈值版本、源哈希、export record 一致性、能力声明、L2 逐 token/L3 position 字段、ONNX 标准域/opset/IR/外部数据对齐与路径约束、ADR 存在性）；独立 ONNX 审计结果一致。
- [x] 官方 prompt/parse 语义与 tokenizer 事实沿用 M0 pin（Go tokenizer 原型 0 mismatch；Python `parse_seg_boxes` 7 条 parity 断言；M-RoPE 位置自算并校验 `rope_delta`）。

### 7.2 边界/未完成项（明确不纳入 M1 PASS 声明）

1. **CUDA EP 全模型数值验证**：M1 报告是 CPU EP 数值结论；`manifest.json` 中 `eps_verified` 仅 `["cpu"]`。M0 Go probe 已验证 CUDA 注册/严格 SessionOptions/设备查询/embed 图执行；M3 需在 CUDA EP 上复跑三图契约与 L3–L5 关键用例，通过后更新 manifest 才可将 `cuda` 标为 verified。若 CUDA EP 遇到不支持的 op，应在 M3 记录并决定是否调整图/回退策略（不得静默 CPU fallback）。
2. **FP16 变体尚未导出**：`verified_precisions=["fp32"]`；FP16/INT8/INT4 的导出、FP16 typed read、L1–L5 FP16 阈值与验证属于 M4。当前 E: 盘仅余约 13 GiB，导出 FP16 前必须规划/清理空间（FP32 blob 与 debug hardlink 共享，勿误删）。
3. **Go 实现尚未编写**：M2 tokenizer/imageproc/mrope/prompt/parse 与 M3 runtime 是下一阶段；M1 的 Python 工具是数值/契约证据，不随产品分发。
4. **Plan B（合并 embedding）未导出**：默认 Plan A；如后续需要 Plan B 需单独导出/验证/契约版本升级。
5. **能力声明范围**：官方 11 个 task 中仅 `detection/segmentation/ocr` 在当前 L5 fixtures 中验证并声明；其余 task（referring/point/count_box/count_point/matting/ocr_grounding/visual_prompt/freeform）需补充 fixtures 后再写入 manifest。
6. **golden 语义**：L5 是 FP32 HF greedy parity 校验，不是模型精度/质量评测；`obj_pre_norm_hidden` 哈希不等是 FP32 非 bit-exact 的预期现象，数值门禁通过。
7. **工作树状态**：报告头 `git_worktree_dirty=true`；M1 工具/文档/产物尚未提交。各报告已记录脚本/工具文件哈希，保证 dirty 状态可审计；建议在 M2 前将 M1 变更按范围提交并重跑必要的报告生成以取得 clean 记录。

---

## 8. 复现步骤

```bash
# 环境（与 M0 相同）
cd E:/study-place/Davidche/2026/raven/raven-onnxruntime
PY=../_vlm_m0/venv_m0/Scripts/python.exe

# 1) fixtures（图像 + M-RoPE position_ids + token 映射断言）
$PY tools/vlm_m1/01_prepare_fixtures.py

# 2) 导出 FP32 三图（产物写 models/vlm/wevisone-vl-2b-onnx/fp32/；debug 图写仓库外）
$PY tools/vlm_m1/02_export_onnx.py

# 3) 生成真 FP32 HF golden（写 ../_vlm_m1/golden/ 并回填 fixture JSON）
$PY tools/vlm_m1/03_generate_golden.py

# 4) 五级校验（各自写 ../_vlm_m1/output/ 并返回 EXIT=0）
$PY tools/vlm_m1/04_validate_vision.py   # L1/L2: L1=True L2=True
$PY tools/vlm_m1/05_validate_text.py     # L3/L4: L3=True L4=True
$PY tools/vlm_m1/06_validate_e2e.py      # L5: pass=True, 9/9 greedy_exact

# 5) 复制报告/前沿文件并生成 manifest.json
$PY tools/vlm_m1/07_write_manifest.py    # manifest sha: 984edc52...

# 6) 只读 CI 复核（不加载模型权重，退出码 0）
$PY tools/vlm_m1/08_verify_artifact.py
```

本轮实际执行结果（最终一次重跑日志在 `../_vlm_m1/tmp/validate_{vision,text,e2e}.log`）：`04` EXIT=0（`L1=True L2=True`，36.78 s）；`05` EXIT=0（`L3=True L4=True`，145.17 s）；`06` EXIT=0（`L5 pass=True`，156.98 s）；`07` 写 manifest 成功（24.74 s，manifest sha `984edc52...`）；`08` EXIT=0（`pass=true`、`errors=[]`、15 个声明文件与三份报告哈希复核通过）。

---

## 9. 下一阶段任务（M2–M5）

### M2 — Go 前端（纯 Go，zero-CGO）
1. **Tokenizer**（`vision/vlm/tokenizer` 或按设计包路径）：基于 `tools/vlm_m0/go_tokenizer_proto` 落地正式实现；以 `tokenizer.json` 为唯一事实源；启动时显式检查 normalizer/pre-tokenizer 配置（仅支持已验证的 NFC + 正则，否则返回可识别错误，不静默降级）；覆盖 1036 added tokens、特殊 token、chat template/prompt 拼接；与 `tokenizers==0.22.2` parity 测试（含 fuzz）入库。
2. **图像预处理**（`vision/vlm/imageproc`）：纯 Go 解码 PNG/JPEG/WS；实现与 Pillow `Image.Resampling.BICUBIC`（resample=3）数值兼容的双三次缩放（`x/image/draw` CatmullRom 不保证一致），以 golden 像素/特征比对验收（必要时量化误差预算并报告）；`smart_resize`、`min_pixels=16384`/`max_pixels=2073600`、factor 32、RGB + rescale/std、T=2 复制帧、patch 排列 `[block_y, block_x, intra_y, intra_x]`、`image_grid_thw`/`n_visual_tokens`。
3. **M-RoPE**（`vision/vlm/mrope`）：严格 `[3,B,S]` + `rope_delta` + decode 广播（`prompt_max_pos+1`），禁止自行简化；与 M1 golden `position_ids`/`rope_delta` 对齐测试。
4. **Prompt / 解析**：移植官方 `TASKS`/system prompt/chat template/`parse_seg_boxes`（`BOX_RE`/`COORD_RE`，0..1000、`x2>x1`、`y2>y1`、`<OBJ>` 在 `</box>` 外忽略）与 response syntax 校验；`max_text_len=8192` 超出直接报错不截断；先支持已验证 3 task，其余 task 补 fixtures 后开放。
5. **门禁**：`go test -v -count=1 ./...` 全绿；`go vet ./...` + `golangci-lint run`；不引入 CGO/`#cgo`；不修改 `vendor/`、`*.pb.go`、第三方 `include/`。

### M3 — Go runtime / engine（三图调度 + 严格 EP）
1. **ORT 绑定扩展**（仅 `ort/` 内接触 C 指针）：新增 typed read/FP16 支持（`uint16` → float32，`GetTensorData` 无 FP16 分支），错误类型化；`ort/` 外不暴露 C 指针；`Value`/`ctx` 显式 `Destroy()`。
2. **严格 EP SessionOptions**：VLM 自建 SessionOptions，顺序固定为**注册 CUDA provider library → `GetEpDevices` → 创建 SessionOptions**；设 `disable_cpu_ep_fallback=1`；创建后校验 `SessionGetEpForInputs`/`SessionGetEpForOutputs`；fail-closed（`vision.OnnxConfig` 的 fail-open 降级不可用）；按 `engineState` 固定检查顺序：stale 检测先行 → M1 不同路径拒绝 → 同路径复用/缺失重建；单例用 `sync.Mutex`（不用 `sync.Once`），禁止 package 级可变全局状态。
3. **Engine**：`DefaultXxxConfig()` → `New()` → `Predict()/PredictBatch()` → 显式 `Destroy()`；统一生命周期；三 session 顺序执行（vision → embed → decoder）；支持单图、greedy 与采样链（repetition penalty 默认 1.05 → top-k/top-p → temperature/采样；`temperature=0` greedy 不消耗 RNG）；EOS/stop 与 4096 默认上限；KV 动态增长/prefill+decode 增量复用。
4. **验证与性能**：在 CUDA EP 上复跑 L1–L5 关键契约（通过后更新 manifest `eps_verified` + verified 字段）与 CPU EP 对照；补齐 `--` 基线 profiling（prefill/decode、vision、首次加载、显存/内存）；按步释放检查无泄漏；manifest 兼容性/未验证精度默认拒绝（除非显式 `AllowUnverified`）。

### M4 — 量化变体与性能
1. 先做磁盘规划/清理（当前 E: 约 13 GiB 可用；FP32 blob 与 debug hardlink 共享，禁止误删）；导出 FP16 变体并复用确定性权重写出与导出记录；扩展 FP16 typed read 与 FP16 L1–L5 阈值/报告（独立 threshold-version + 验证报告 + manifest 变体）；评估 INT8/INT4（受限场景、默认拒绝未验证变体）。
2. 多分辨率与 batch/视觉 token 上限压测、端到端延迟与内存基线；记录每次发布的 artifact 体积、哈希、ORT/EP 版本。

### M5 — 扩展模型与 Phase 2
1. Qwen3-VL-4B / 其他变体接入与新 golden；mask decoder（Phase 2）先关闭上游参数计数差异，再导出/校验并更新 manifest 能力声明。
2. 仅在对应阶段验证通过后更新 `manifest.capabilities` / `verified_precisions` / `eps_verified`；保持阈值、ADR、报告、manifest 四者同步。


---

## 10. v2 KV 容量化复验补记（2026-12-24）

> 本章节为后续补记：本报告正文中的 L1–L5、manifest SHA（`984edc52...`）与 `graph_contract_version=1` 记录的是 M1 v1 契约历史结果；Phase 2 已将 decoder 升级为容量化 KV 的 **`graph_contract_version=2`** 契约，详细实现与证据见 `doc/vlm_phase2_kv_capacity_report.md`。

- **契约变更**：decoder KV 输入/输出改为固定容量 `[B, num_kv_heads, capacity, head_dim]`，新增输入 `past_seq_len [1]`，`attention_mask` 为 `[B, capacity]`；v1 制品备份于 `../_vlm_m1/contract_v1_backup/`。
- **manifest 更新**：当前 `models/vlm/wevisone-vl-2b-onnx/manifest.json` SHA-256 为 `d48c7a79896efc58e36d1369e648c18c212224615059de41d695e7c49ece9c68`（`vlm.graph_contract_version=2`）；`08_verify_artifact.py` `pass=true`、`declared_files=25`、6 份 validation report 通过、`errors=[]`（`../_vlm_m1/output/verify_artifact_v2.log`）。
- **v2 五级复验**：FP32/FP16 的 L1–L2 vision、L3–L4 text、L5 e2e 全部重跑通过（日志 `../_vlm_m1/output/validate_*_v2.log`）；FP16 decoder 当前图 SHA-256 `682293e8...835d`、blob SHA-256 `8f72a72a...5282`，以当前 manifest 声明为准。
- **golden 语义备注**：`m1_golden_resolved.json`/npz 的 prompt 侧数组（112 tokens、grid `[1,14,22]`、308 patches）来自 HF 默认 `shortest_edge=65536`；Go 预处理与 manifest 事实源为 `min_pixels=16384`（95 tokens、grid `[1,12,20]`）。交叉核对时须显式覆盖 `image_processor.min_pixels/max_pixels`；该 stale 数组差异不影响 v2 正确性门禁；**Phase 4 已新增 `m1_manifest_prompt_fixture.json` 按 manifest 限值显式对齐并在 Go 预处理/M-RoPE 测试中校验，历史 golden 保持冻结**（见 `doc/vlm_phase4_task_api_fixture_cleanup_report.md`）。
- **重导出方式**：源权重 `model.safetensors` 已删除，v2 图为 `--reuse-graph` + `ExistingGraphWeightStore` 从交付 ONNX initializer 复用权重重导出；验证/写 manifest 需 `RAVEN_VLM_ALLOW_MISSING_SOURCE_WEIGHTS=1`。重导出 decoder 前必须先 `rm -f ../_vlm_m1/debug_graphs/decoder.onnx.data`。

---

## 11. KV 写入 ScatterND 与 fp16 near-tie 门补记（2026-12-24）

> 后续补记：正文 §3/§6 的 manifest SHA `984edc52...` 与 v1 结果保持历史不变。Phase 2 KV 容量化后的当前 manifest 为 `3c288ddae0a1fde3fe2a8fd266d4b204838a51021b2e92e1a3f44f810385d1c6`（`graph_contract_version=2`），详见 `doc/vlm_phase2_kv_capacity_report.md` §8。

- v2 decoder 图写入进一步从每层全容量 `Concat/Gather/Where` 改为 56 个 `ScatterND`（显式 `Expand` 索引 `[B,KV_HEADS,S,3]`），权重 blob 不变；Python 新图 2963 节点（`ScatterND:56, Expand:3, Where:3, Concat:172, Gather:231`），旧图 3076 节点（`Where:60, Concat:226, Gather:287`）。
- 两精度 L1–L5 在 ScatterND 图上重新通过：FP32/FP16 的 `04/05/06` `*_scatter_v2.log`；`07` 重写 manifest（`declared_files=25`），`08_verify_artifact_scatter_v2.log` `pass=true`、`errors=[]`。
- FP16 L4 阈值版本升级 `m4-fp16-thresholds-v2`：`topk_boundary_rtol=0.002` + `top{k}_boundary_near_tie` 解释 `tall_1obj_320x640` decode `top20_overlap=0.95`（边界 ref 22.044464 / got 22.046875，相邻 rank 交换 ~0.02 ≈ 1–2 FP16 ULP）；未修改实测指标或绝对阈值。报告 `validation-report-fp16-L3-L4-text.json` SHA `6f26f34e...`。
- ScatterND 写入正确性：关闭 ORT 图优化时 old/new KV 写入前 K bitdiff=0、maxabs=0；默认优化下差异为 ORT 融合/重排。Go strict-EP 认证 56 个 `ScatterND` 全在 CUDA，CPU 仅 metadata `Concat:114, Gather:230`（344 节点）。
- 当前 decoder SHA：fp16 `decoder.onnx=bfae902a...`、blob `8f72a72a...`；fp32 `decoder.onnx=c9589ff7...`、blob `52e8c376...`；manifest `3c288dda...`。

---

## 12. Phase 8 报告门禁补记（2026-12-29）

> 后续补记：§1–§11 的 manifest SHA、报告 SHA 与 M1 当时结果均为历史记录，保持原文不变。当前 manifest 以 Phase 7 记录为准（SHA-256 `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`，`graph_contract_version=3`）。

- 纯 Go `vision/vlm/eval.ValidateReport` 与 `tools/vlm_m5/reportcheck` 已自动识别 7 份 artifact validation report（`validation-report-{fp32,fp16}-L1-L2-vision.json` / `-L3-L4-text.json` / `-L5-e2e.json` + `validation-report-fp32-mask-decoder.json`），按设计 §4.5.2 校验 provenance 字段与 summary 一致性，无需 eval 封套、模型权重或 ORT DLL。
- 门禁包含：exporter 版本、git commit、model revision/hash、tokenizer/processor/source file 哈希交叉一致、ORT 版本与 env 一致、EP/精度/reference、输入样例 ID、随机种子、阈值版本、`pass=true` 及 L1–L5/M6 summary 全通过；`pass=false` 或字段矛盾 fail-closed。
- Python `tools/vlm_m1/08_verify_artifact.py` 继续负责 artifact/manifest/graph/export record/声明文件级检查；两者互补。详细决策见 ADR 0009，实施与验证见 `doc/vlm_phase8_artifact_report_provenance_gate_report.md`。
