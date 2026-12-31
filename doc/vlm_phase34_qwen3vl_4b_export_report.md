# Phase 34 Qwen3-VL-4B-Instruct 自建 ONNX 导出与 L1–L5 校验报告（2026-12-31）

本阶段在不改动冻结的 WeVisOne-VL-2B 制品（manifest SHA-256
`671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`，
`graph_contract_version=3`）、任何 2B ONNX/权重、M6 golden/阈值、
Phase 1–24/27–33 冻结报告、`tools/vlm_m1` 源码或 `vision/` 生产代码的
前提下，纯新增 `tools/vlm_m34`，在本地导出 Qwen3-VL-4B-Instruct 的独立
FP16 ONNX 制品并完成 L1–L5 对拍与 manifest。这补上了 Phase 33 §4 第 3 项
“Qwen3-VL-4B 无 ONNX 导出资产”的阻塞缺口。

## 1. 本阶段完成项

### 1.1 4B 专属导出链（`tools/vlm_m34/qwen3vl4b`）

- `spec.py` 固定上游
  `Qwen/Qwen3-VL-4B-Instruct@ebb281ec70b05090aa6165b016eac8ec08e71b17`、
  两个 safetensors 分片的 LFS SHA-256/字节（4,967,229,296 +
  3,908,490,048 B）以及全部元数据哈希，并定义 4B 几何参数、token id、
  `m4-fp16-thresholds-v2`、安全包络与独立 artifact 路径。
- `01_export_onnx.py --precision fp16` 只读复用 m1 `_onnx_graph.py`/
  `_onnx_builders.py`，通过 `spec.configure_m1_builders()` 在内存覆盖
  常量；导出 `fp16/vision.onnx`（ops=25，936,915 B + blob 829,947,904 B）、
  `fp16/embed_tokens.onnx`（ops=6，757 B + blob 777,912,320 B）、
  `fp16/decoder.onnx`（ops=29，765,660 B + blob 8,044,544,000 B）；
  `tie_word_embeddings=true` 的 `lm_head.weight` 通过
  `ShardedSafeTensors.TIE_ALIAS` 解析为别名，图中保留 `d_lm_head_w`。
- m1 decoder builder 将 attention context reshape 宽度硬编码为
  `T_HIDDEN`（2B 中 `q_dim==hidden_size`）；4B 的
  `q_dim=32×128=4096 != hidden_size=2560` 会触发 ORT
  `Reshape_00142` 错误。新增 `build_decoder_4b.py` 仅替换该 reshape 宽度为
  `Q_DIM`，不修改被冻结哈希引用的 m1 原文件；vision/embed 仍用 m1 builder。
- 导出记录 `export_record_fp16.json` 记录模型/revision/两分片合并
  `weights_sha256=0b6fede7f8ae1facb47bac46b1e1e68189aa9a5dacce38a6ce12ddf0966d3209`、
  图/blob/元数据/源文件哈希、版本与 git head；同时规范化 artifact 根元数据
  （config 顶层补 `pad_token_id=bos_token_id=151643`，生成与
  `chat_template.json` 一致的 `chat_template.jinja` 和
  `processor_config.json` 字节副本）。

### 1.2 Debug 图与 L1–L5 参考校验

- `02_build_debug.py --precision fp16` 生成 `debug_fp16/vision_debug.onnx`
  （ops=25，含 pos/rotary 与 24 block debug 输出）与
  `debug_fp16/decoder_debug.onnx`（ops=29，含逐层 KV debug 与最后层
  pre-norm hidden 输出 `layer27_out`）；debug 图通过 hardlink 共享交付
  blob，不额外占用磁盘。对 4B 的 36 层，`layer27_out` 是最后一层
  （layer 35）pre-norm hidden 的历史命名，已在 debug record 与报告中标注。
- `reference4b.py` 使用官方 Transformers 5.5.4 `Qwen3VL*` 模块，按层物化
  FP32 权重并释放上一层以适配本机约 12 GiB 显存/13 GB 空闲物理内存；
  5.5.4 无 `transformers.vision_utils`，直接调用
  `visual.fast_pos_embed_interpolate(grid)` / `visual.rot_pos_emb(grid)`；
  M-RoPE 位置由官方 `get_rope_index` 产生并逐元素核对 position ids。
- `03_validate.py` 单脚本分 stage 运行并写出唯一冻结报告
  `m34-qwen3vl-4b-validation-report-v1`：
  - fixture：`small_96x64`（grid `[1,14,20]`、pixel_values `(280,1536)`、
    序列 86）与 `large_384x512`（grid `[1,24,32]`、pixel_values
    `(768,1536)`、序列 208），文本
    `<|vision_start|><|image_pad|><|vision_end|>` 与上游 chat template 一致；
  - L1：vision debug 图 27 个张量（image_features、3 个 deepstack、
    4 个 premerge、position/rotary debug、24 个 block 输出）逐 fixture
    对比 FP32 参考；L2：交付 vision 图 8 个公开输出；
  - L3：embed_tokens 与 decoder debug 契约/张量/位置/KV 对拍；校验
    prefill、off-branch 与 decode 的 `hidden_last_pre_norm`、KV（键名
    `present_key`/`present_value`，首层 0 与末层 35）、position 增量和
    off-branch 区分度（ONNX 必须跟随 deepstack 开分支）；
  - L4：prefill/off/decode 三组 logits 的数值阈值与 top-k 门禁
    （top1 必须匹配；top5/10/20 overlap ≥0.99）；
  - L5：`small_96x64` 上 3 步贪婪 token 与 FP32 参考逐 token 一致。
  - 每次关闭 ORT session 后显式 `del session; gc.collect()`，避免参考
    激活与 8 GB decoder blob 同进程导致 ORT `bad allocation`。

### 1.3 独立 manifest（`06_write_manifest_4b.py`）

- 仅写 `models/vlm/qwen3-vl-4b-onnx/manifest.json`（原子写 + `fsync` +
  `os.replace` + 写后逐文件复算 SHA/字节）；严格校验 export record 与冻结
  报告的 schema、版本、模型身份、阈值、源文件、工具哈希与 e2e token。
- 关键声明：`model_family=qwen3-vl`、`graph_contract_version=3`、
  `sub_models` 仅 vision/embed_tokens/decoder（**无 mask_decoder**）、
  `params.precision=fp16`、`verified_precisions=["fp16"]`、
  `active_variant=fp16`、`capabilities.tasks=["image_qa"]`、
  `mask_decoder=false`、`object_hidden_pre_norm=false`、
  `text.obj_token_id=-1`、`eps_verified=["cpu"]`、
  `eps_intended=["cuda","cpu"]`、`eps_m0_probe_verified=[]`、
  `platforms=["windows-x64"]`、`min_ort_version=1.32.0`、`ort_api_version=32`；
  写入 `vlm.safety`、`vlm.image_processor`、`vlm.generation`（贪婪默认）与
  17 个 `vlm.files`。CUDA 未被声明为已验证（4B 仅做过 CPU EP 对拍）。
- manifest 明确如实记录：上游 `generation_config.json` 是
  `do_sample=true,temperature=0.7`，而冻结校验使用确定性贪婪默认；
  `image_processor` 的 65536/16777216 来自上游
  `preprocessor_config.json`；`safety` 额外把推理图像上限收紧到
  1216×1216（12 GiB 消费级边界）。

### 1.4 纯 Go 门禁、CI 与本地 Go 运行时冒烟

- 新增 `tools/vlm_m34/qwen3vl4bcheck`：顶层 `DisallowUnknownFields()` +
  尾部 JSON 拒绝；锁定报告 schema/type、L1–L5 全 pass、阈值版本、精度、
  模型身份、graph contract 3、权重/export record SHA、10 个源文件、6 个
  工具哈希、limitations、stage 结果与 3 步 e2e token 逐步一致；支持
  `-expected-sha256`、`-manifest`、`-expected-manifest-sha256`，并在有
  manifest 时绑定身份、能力、EP、阈值、报告摘要/files/源文件哈希。
- 新增 `main_test.go`：锁定冻结报告 SHA、16 项报告 mutation、封闭
  schema/尾部 JSON 拒绝、expected SHA 错误，以及 17 项 manifest 绑定
  mutation。
- `.github/workflows/ci.yml` 在 Phase 33 后新增 Phase 34 步骤：报告缺失
  时 skip；存在时以 `-expected-sha256
  c1eb99ec3dbdf4aafa49d35e3972a7b8f83b07a20df3baa2bd42b792bd807cff`
  校验；本地 4B manifest 存在时追加 `-manifest` 绑定（缺失时自洽校验）。
- 本地补充 Go 运行时冒烟（非冻结报告范围）：`vision/vlm` manifest
  loader 通过 4B manifest 全部内置校验（17 文件哈希、能力/EP/图像配置等）；
  `vision/qwen3vl` 以 `cpu_only` 创建三 session 并通过 config↔manifest
  交叉校验，文本 prompt `Reply OK.` 生成 1 token（id=3925，文本 `"OK"`，
  prefill 约 4.76s，decoder session 加载约 38s）。

## 2. 校验结果

冻结报告 `tools/vlm_m34/out/validation-report-fp16-L5-e2e.json`
（SHA-256 `c1eb99ec3dbdf4aafa49d35e3972a7b8f83b07a20df3baa2bd42b792bd807cff`，
`generated_at=2026-12-31T05:02:10Z`，总耗时 331.46s）：

| 级别 | 结果 | 关键指标 |
|---|---|---|
| L1 vision debug | PASS | small worst_max=12.364、large worst_max=29.075；各 27 张量全通过 |
| L2 vision 交付 | PASS | small/large 各 8 个公开输出全通过；worst_max 12.364/29.075 |
| L3 embed+decoder debug | PASS | embed 通过；decoder 13/13 张量通过，worst_max=0.4607、worst_cosine=0.9999961；prefill/off/decode KV 与 position 全通过 |
| L4 logits/top-k | PASS | 3 组 logits，worst_max=0.02108、worst_cosine=0.9999989；top1=1.0、top5/10/20 overlap=1.0 |
| L5 e2e greedy | PASS | 3 步 token `[1986, 2168, 7952]` 与 FP32 参考完全一致，`greedy_exact=1.0` |

- 4B manifest：`models/vlm/qwen3-vl-4b-onnx/manifest.json`
  （SHA-256 `dfdd92258192bd83660586d080a5904a5bdd64b41fb481673ae359f47adb0531`，
  17 个声明文件）。
- 复现校验命令：

```bash
python tools/vlm_m34/qwen3vl4b/06_write_manifest_4b.py
go run ./tools/vlm_m34/qwen3vl4bcheck \
  -report tools/vlm_m34/out/validation-report-fp16-L5-e2e.json \
  -expected-sha256 c1eb99ec3dbdf4aafa49d35e3972a7b8f83b07a20df3baa2bd42b792bd807cff \
  -manifest models/vlm/qwen3-vl-4b-onnx/manifest.json
go test -count=1 ./tools/vlm_m34/...
```

- 冻结报告 limitations 已如实声明：4B 为自建导出（无官方上游 ONNX）；
  FP32 参考按层物化；仅 CPUExecutionProvider 验证；L5 仅一张 64×96 图的
  3 步贪婪 token 对拍、不是任务/能力基准；该 Instruct checkpoint 无
  mask_decoder 且无 `<OBJ>` token；`layer27_out` 是 36 层最后层 pre-norm
  hidden 的历史名。

## 3. 改动文件与边界

- 新增 `tools/vlm_m34/qwen3vl4b/{spec.py,01_export_onnx.py,reference4b.py,
  02_build_debug.py,build_decoder_4b.py,03_validate.py,06_write_manifest_4b.py}`；
  新增 `tools/vlm_m34/qwen3vl4bcheck/{main.go,main_test.go}`；
  新增冻结报告 `tools/vlm_m34/out/validation-report-fp16-L5-e2e.json`。
- 新增 ADR 0035、本报告、`doc/adr/README.md` 行、`doc/todo.md` Phase 34
  注记与 `.github/workflows/ci.yml` Phase 34 门禁步骤。
- 4B artifact 位于仓库外 `models/vlm/qwen3-vl-4b-onnx/`（与 2B 一致不入 Git）；
  未改动 2B manifest（SHA 仍 `671924b9…`）、`graph_contract_version=3`、
  2B 任何模型/ONNX/权重、M6 golden/阈值、Phase 1–24/27–33 冻结报告、
  `tools/vlm_m1` 源码、`vision/` 生产代码、`tools/vlm_m5/out/phase2{2,3,4}_sha256sums.txt`
  或 m5/m6 源码哈希引用文件；`tools/vlm_m34` 不在 m5/m6 ROOTS 内。

## 4. 下一阶段未实现任务（截至 Phase 34）

1. **4B CUDA EP 验证与量化/benchmark**：当前 4B 仅验证 CPUExecutionProvider；
   `eps_verified` 仅 `["cpu"]`、`verified_precisions` 仅 `["fp16"]`。CUDA
   strict placement、FP16 CUDA 对拍、INT8/INT4 量化变体与吞吐/显存基准
   仍需在 GPU 上重跑并更新 manifest（bump 版本/重签报告）。
2. **4B 任务能力与质量评测**：4B 是通用 Instruct checkpoint，无 mask_decoder、
   无 `<OBJ>` 及 WeVisOne box/ref token；当前仅声明 `image_qa` 并只做了
   单图 3 步贪婪 token parity。真实图像问答质量、OCR/Counting/VQA/
   Referring 等任务与人工标注 benchmark 仍需数据集与能力签署。
3. **混合 CUDA mask decoder 图级/模型级优化与官方 batch 语义**：Phase 31
   实测单 mask CPU 解码 18.18 s、占 segmentation total 约 96.5%；该瓶颈
   与官方 `decoder_batch_size=16` 分块语义仍需模型级工作/重导出与冻结
   报告重签（主要影响 2B WeVisOne artifact，4B 无 mask decoder）。
4. **其余真实人工标注数据集与能力签署**：完整 5000 图 COCO benchmark、
   官方 mask AP/AR、全部 80 类、OCR、Referring、Counting-points、VQA、
   Matting 仍缺人工 GT/资产与签署；现有对象级人工标注评测仅为单类别
   小规模 smoke 与既有 VLM-vs-YOLO 伪参考。
5. **CUDA 量化复评（2B）**：阻塞，需 GPU 上全量 M6 golden/阈值/评测重跑
   并 bump manifest/graph-contract 版本；完整 Python M6 复核受源
   `model.safetensors` 已清理阻塞（Go golden parity 已复核）。
6. **正式任务 API 与 manifest 签署**：将 2B `vlm.safety` 写入制品、把
   `count_box` 纳入 `capabilities.tasks`、任务层 API 全能力签署仍需下一代
   制品 bump 并同步重签所有 manifest-bound 报告。
7. **评测工程化残留、平台真机扩展与剩余资产回归**：llama.cpp 基线仍缺
   `llama-cli`/`*.gguf`；`runtime_compat.platforms` 仅 `["windows-x64"]`，
   `darwin-arm64`/`linux-x64` 与 Apple CoreML/ANE 真机未验证；
   `groundingdino`/`groundedsam2`/`efficientsam3` 模型资产回归仍缺资产；
   Depth-Anything-3 真实 ONNX 回归仍受静态 518×518 与宽高比几何差异限制。
