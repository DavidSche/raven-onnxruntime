# ADR 0035: Qwen3-VL-4B-Instruct 独立自建 ONNX 导出、L1–L5 校验与 manifest 门禁

- **状态**：Accepted
- **日期**：2026-12-31
- **适用阶段**：Phase 34（解阻 Phase 33 §4 第 3 项“Qwen3-VL-4B 无 ONNX 导出资产”）

## 背景

截至 Phase 33，Qwen3-VL-4B-Instruct 仍只有官方 PyTorch 权重，没有可用的
ONNX 导出资产；本地冻结的 WeVisOne-VL-2B manifest
（SHA-256 `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`）
与 `graph_contract_version=3` 不能被扰动，也不能改动
`tools/vlm_m1` 中被 m5/m6 源码哈希清单引用的任何文件。因此 Phase 34
采用纯新增目录 `tools/vlm_m34` 与独立制品目录
`models/vlm/qwen3-vl-4b-onnx/`：只读复用 m1 的图构建模块，导出后单独完成
L1–L5 校验与独立 manifest。

## 决策

### 1. 4B 专属导出链与派生 decoder builder

- `tools/vlm_m34/qwen3vl4b/spec.py` 固定上游
  `Qwen/Qwen3-VL-4B-Instruct@ebb281ec70b05090aa6165b016eac8ec08e71b17`、
  两个 safetensors 分片的 LFS SHA-256/字节、全部元数据文件哈希、4B 几何
  参数、tokenizer/token id、阈值版本 `m4-fp16-thresholds-v2`、安全包络
  与 4B artifact 路径；`weight_sha256` 定义为两个分片 SHA 的确定性拼接
  （`sha256(concat(sorted(shard_sha256)))`）。
- `01_export_onnx.py` 只读 import `tools/vlm_m1` 的 `_onnx_graph.py`/
  `_onnx_builders.py` 等模块，在内存用 `spec.configure_m1_builders()` 覆盖
  全局常量；分别导出 `fp16/vision.onnx`、`fp16/embed_tokens.onnx`、
  `fp16/decoder.onnx` 及 external-data blob。4B 的
  `tie_word_embeddings=true` 通过 `ShardedSafeTensors.TIE_ALIAS` 将
  `lm_head.weight` 解析为 `embed_tokens` 别名，图中保留 `d_lm_head_w`。
- m1 的 `build_decoder` 把 attention context reshape 宽度硬编码为
  `T_HIDDEN`（2B 的 `hidden_size == q_dim`）；4B 的
  `q_dim=32×128=4096 != hidden_size=2560`，会触发 ORT
  `Reshape_00142` 错误。为此新增派生副本
  `tools/vlm_m34/qwen3vl4b/build_decoder_4b.py`，仅将 context reshape 宽度
  改为 `Q_DIM = T_HEADS*T_HEAD_DIM`，不改 m1 原文件；vision/embed 图仍
  用 m1 builder + spec 常量特化。
- 导出后补齐/规范化 artifact 根目录元数据：在 `config.json` 补写顶层
  `pad_token_id`/`bos_token_id=151643`，复制 `tokenizer.json`、
  `tokenizer_config.json`、`preprocessor_config.json`、`generation_config.json`、
  `chat_template.json`，生成与 `chat_template.json` 内容一致的
  `chat_template.jinja`，并生成 `processor_config.json`（等于
  `preprocessor_config.json` 字节副本）。导出耗时约 90.9s，三图共 25/6/29
  个 op，fp16 交付物合计约 9.65 GB；`export_record_fp16.json` 记录每个图/
  blob/源文件哈希与版本。

### 2. Debug 图与统一 L1–L5 校验（`03_validate.py`）

- `02_build_debug.py --precision fp16` 在 `debug_fp16/` 生成
  `vision_debug.onnx`（带 `debug_pos_embeds/debug_rotary_cos/sin` 与各
  vision block 输出）和 `decoder_debug.onnx`（带 `layer27_out`/逐层 KV
  debug 输出）；debug 图以 hardlink 共享交付 blob，不额外占用磁盘。
  对 36 层 4B 模型，名称为 `layer27_out` 的 debug 输出语义是最后一层
  （layer 35）pre-norm hidden，已在 `debug_record_fp16.json` 与报告
  `name_note`/limitations 中明确说明。
- `reference4b.py` 使用官方 Transformers 5.5.4 `Qwen3VL*` 模块，按层
  物化 FP32 参考权重以适配 12 GiB 主机/显存（`_materialize_layer` +
  释放上一层），并直接调用 `visual.fast_pos_embed_interpolate(grid)` /
  `visual.rot_pos_emb(grid)`（5.5.4 无 `transformers.vision_utils`）。
  M-RoPE 位置由官方 `get_rope_index` 产生，逐元素对拍 position_ids。
- `03_validate.py` 以单一 stage 化脚本产出唯一报告
  `m34-qwen3vl-4b-validation-report-v1`：
  - 两个确定性 fixture：`small_96x64`（grid `[1,14,20]`，输入序列
    86）与 `large_384x512`（grid `[1,24,32]`，输入序列 208、pixel_values
    `(768,1536)`、vision 输出 192 个视觉 token）；prompt
    `<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>What is in this image?<|im_end|>\n<|im_start|>assistant\n`。
  - L1 视觉 debug 图（27 个张量：`image_features`、3 个
    `deepstack_features_i`、4 个 `premerge_features_i`、position/rotary
    debug、24 个 block 输出）；L2 交付图（8 个公开输出）逐 fixture 对比
    FP32 参考，沿用 `m4-fp16-thresholds-v2` 的 magnitude/scale-aware
    判据；L3 包含 embed_tokens 与 decoder debug 契约/逐张量校验、prefill/
    decode KV 与 position 检查、off-branch 区分度断言（ONNX 必须跟随
    deepstack 开分支而非关闭分支）；L4 为 prefill/off/decode 三组 logits
    的数值 + top-k 门禁（top1=1.0、top5/10/20 overlap ≥0.99）；
    L5 为 `small_96x64` 上 3 步贪婪 token 与参考逐 token 一致。
  - HF 参考 KV 输出键名为 `present_key`/`present_value`（不是 `key`/
    `value`）；每次关闭 ORT session 后显式 `del session; gc.collect()`，
    避免同进程参考激活 + 8 GB decoder blob 导致 `bad allocation`。
  - 报告记录 `threshold_version`、`precision=fp16`、
    `expected_dtype=float16`、`reference_precision=fp32`、
    `execution_provider=CPUExecutionProvider`、`onnxruntime_version=1.32.0`、
    `model_id/model_revision/model_family`、`graph_contract_version=3`、
    `exporter_version`、源分片哈希、`tool_hashes`（6 个脚本）、
    `source_export_record_sha256`、fixture/report 哈希、逐 stage 结果、
    limitations 与生成时间。

### 3. 独立 4B manifest 与能力诚实声明

- 新增 `06_write_manifest_4b.py`：只写
  `models/vlm/qwen3-vl-4b-onnx/manifest.json`，原子写（`.json.tmp` +
  `fsync` + `os.replace`）并在写后重新解析、逐声明文件复算 SHA/字节。
  它校验 export record（schema/precision/dtype/version/图与 blob 哈希/源
  文件哈希）、冻结报告（schema/levels/pass/阈值/模型身份/源文件/工具
  哈希/逐 stage/e2e token 一致性）与复制后报告字节哈希。
- manifest 固定：
  - `format_version=1.0`、`model_type=vlm`、`task=vlm`、
    `runtime=onnxruntime`、`params.precision=fp16`；
  - `sub_models={vision,embed_tokens,decoder}`（**无** `mask_decoder`）；
  - `vlm.schema_version=1`、`model_family=qwen3-vl`、
    `graph_contract_version=3`、`exporter_version=raven-vlm-onnx-exporter/1.0.0`；
  - `vlm.quantization.active_variant=fp16`，仅声明 fp16 verified，且
    `verified_execution_providers=["cpu"]`；`runtime_compat.eps_verified=["cpu"]`、
    `eps_intended=["cuda","cpu"]`、`eps_m0_probe_verified=[]`、
    `platforms=["windows-x64"]`、`min_ort_version=1.32.0`、`ort_api_version=32`；
  - `capabilities.tasks=["image_qa"]`（唯一证据
    `small_96x64_e2e_greedy_3_tokens`），`single_image_only=true`、
    `video=false`、`multi_turn=false`、`mask_decoder=false`、
    `object_hidden_pre_norm=false`、`verified_precisions=["fp16"]`、
    `graph_layouts=["separate-embedding"]`；`text.obj_token_id=-1`
    且 box/ref 等 WeVisOne 协议 token id 均为 -1；
  - `image_processor` 镜像上游 `preprocessor_config.json` 的
    `min_pixels=65536`/`max_pixels=16777216`，Pillow-BICUBIC（code 3）、
    mean/std 0.5、patch 16/merge 2/temporal 2、`smart_resize_factor=32`、
    `patch_layout=block_y_block_x_intra_y_intra_x`；`vlm.safety` 写入
    12 GiB 消费级边界包络（`max_image_pixels=1216×1216`、
    `max_visual_tokens=1478656/1024=1444`、`max_text_len=8192`、
    `max_new_tokens=4096`）；
  - `vlm.generation` 使用确定性贪婪默认（temperature=0、top_p=0.8、
    top_k=20、repetition_penalty=1.0、stop=[151645]、eos=[151645,151643]、
    pad=151643、do_sample=false），并在 `sampling_rule` 如实说明上游
    `generation_config.json` 为 do_sample=true/temperature=0.7，而 Phase 34
    校验使用贪婪解码；
  - `vlm.files` 声明 17 个文件（8 个根元数据、6 个图/blob、export/debug
    record、验证报告），全部带 SHA-256/字节；不声明 hardlink debug 图。
- 4B 的 `models/vlm/qwen3-vl-4b-onnx/` 与 2B 一样位于仓库外（`models/`
  为符号链接），不入 Git；入库的是脚本、冻结报告与文档。

### 4. 纯 Go 门禁、真实 Go 运行时冒烟与 CI

- 新增 `tools/vlm_m34/qwen3vl4bcheck`：`DisallowUnknownFields()` 顶层封闭
  schema 并拒绝尾部 JSON；校验 schema/report_type、L1–L5 全 pass、
  `m4-fp16-thresholds-v2`、精度/dtype、模型身份、graph contract 3、
  exporter version、权重/export-record SHA、10 个源文件、6 个
  `tool_hashes`、limitations、vision/decoder/e2e stage、3 步 e2e 贪婪 token
  逐步相等、`greedy_exact=1.0` 与阈值 0.95；支持 `-expected-sha256`、
  `-manifest` 与 `-expected-manifest-sha256`。传入 `-manifest` 时绑定：
  manifest 身份/哈希/active variant/EP 白名单/能力/文本几何/图 variant/
  阈值/报告摘要 SHA 与字节/manifest files 中报告与 export record 哈希/
  源文件哈希。
- `main_test.go` 覆盖冻结报告 SHA 锁定、16 项报告 mutation、封闭 schema
  未知字段/尾部 JSON、约定 SHA 错误，以及 17 项 manifest 绑定 mutation。
- `.github/workflows/ci.yml` 在 Phase 33 步骤后新增 Phase 34 步骤：报告
  缺失时 skip；存在时以 `-expected-sha256
  c1eb99ec3dbdf4aafa49d35e3972a7b8f83b07a20df3baa2bd42b792bd807cff`
  锁定冻结报告；本地 `models/vlm/qwen3-vl-4b-onnx/manifest.json` 存在时
  追加 `-manifest` 绑定 provenance（缺失时仅自洽校验）。
- 另外在本地以 `vision/qwen3vl` 薄封装与 `vision/vlm` manifest loader
  做了 Go 运行时冒烟（`cpu_only`、`SkipFileHashVerify=true`）：manifest
  通过全部内置校验（含 17 个声明文件哈希）、config↔manifest 交叉校验通过，
  文本 prompt `Reply OK.`（22 prompt tokens）生成 1 token（id=3925，
  文本 `"OK"`，prefill 约 4.76s，decoder session 加载约 38s）；该冒烟是
  本机补充证据，不改变冻结报告仅记录 Python ORT CPU L1–L5 的范围。

## 结果

- 4B 导出：`weights_sha256=0b6fede7f8ae1facb47bac46b1e1e68189aa9a5dacce38a6ce12ddf0966d3209`；
  vision onnx 936915 B + blob 829947904 B、embed_tokens onnx 757 B +
  blob 777912320 B、decoder onnx 765660 B + blob 8044544000 B。
- 冻结报告 `tools/vlm_m34/out/validation-report-fp16-L5-e2e.json`
  （SHA-256
  `c1eb99ec3dbdf4aafa49d35e3972a7b8f83b07a20df3baa2bd42b792bd807cff`，
  `generated_at=2026-12-31T05:02:10Z`，耗时 331.46s）：L1–L5 全 pass；
  Vision L1 worst_max 12.364/29.075（small/large，27 张量），L2
  worst_max 同值但只查 8 个公开输出；Decoder L1 debug 8/8 通过
  （worst_max 2.213e+00、worst_cosine 0.9999981）；L3 13/13 张量通过
  （worst_max 0.4607、worst_cosine 0.9999961），embed_tokens 通过；
  L4 3 组 logits 通过（worst_max 0.02108、worst_cosine 0.9999989，
  top1=1.0/top5/10/20 overlap=1.0）；L5 3 步 greedy token
  `[1986, 2168, 7952]` 与 FP32 参考完全一致。
- 4B manifest：`models/vlm/qwen3-vl-4b-onnx/manifest.json`（SHA-256
  `dfdd92258192bd83660586d080a5904a5bdd64b41fb481673ae359f47adb0531`，
  17 个声明文件）。
- 未改动冻结 2B manifest（SHA 仍 `671924b9…`）、`graph_contract_version=3`、
  2B ONNX/权重、M6 golden/阈值、Phase 1–24/27–33 冻结报告、
  `tools/vlm_m1` 源码、`vision/` 生产代码或 `doc/` 以外任何冻结资产；
  `tools/vlm_m34` 不在 m5/m6 源码哈希 ROOTS 内。
