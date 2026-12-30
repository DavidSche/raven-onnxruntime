# M0 可行性验证报告（WeVisOne-VL-2B / ONNX Runtime 1.32.0）

> 状态：**GO（带条件）** — 允许进入 M1–M5；M6 / Phase 2（mask decoder）需先解决上游 checkpoint 参数计数差异（见 §4.4）。
>
> 范围：设计文档 `doc/vlm_inference_design.md` §7 的 M0 全部 7 项。M0 是门禁，本报告产出前未编写 M1–M6 业务代码。
>
> 证据目录（仓库外工作区）：`../_vlm_m0/`；脚本与 fixture 在仓库 `tools/vlm_m0/`；全部数值均由脚本生成、可重复执行。证据清单（含 SHA-256）见 `../_vlm_m0/output/m0_evidence_manifest.json`。

---

## 1. 结论摘要

| M0 项 | 结果 | 关键证据 |
|---|---|---|
| 1. 环境隔离与依赖锁定 | **PASS** | `_vlm_m0/venv_m0`（Python 3.11.9，45 个冻结点，隔离 venv）；torch 2.11.0+cu130 / transformers 5.12.1 / ORT 1.32.0；精确 DLL + 驱动 + cuDNN 证据见 §2 |
| 2. 官方权重 forward hook / `<OBJ>` / deepstack / M-RoPE 证据 | **PASS** | `official_hooks.json`；deepstack 3×`[77,2048]` 与直接 merger 输出 `max_abs=0.0`；M-RoPE delta `-66`、16 步 decode 100% 一致；`<OBJ>` 位于 117，pre-final-RMSNorm `[1,2048]` bf16；见 §4 |
| 3. ONNX Runtime 动态 KV / 零长度输入 / 空 `image_features` / FP16 绑定 | **PASS（有约束）** | CPU toy contract + Go GPU probe；动态 S、零长度 past、0 行 image_features、FP16 raw-bit 读写均验证；**约束**：FP16 读取须新增 typed read（现 `GetTensorData` 不支持 elem type 10），lm_head 必须全序列计算后再切片，strict EP 需自建 SessionOptions 并注册 CUDA provider library；见 §5 |
| 4. 计划 A（embedding 独立）vs 计划 B（合入 decoder）对比 | **PASS → 默认计划 A** | 数值等价 `max_abs=0`；toy CPU 1.024 vs 1.018 ms、CUDA 4.132 vs 4.094 ms；真实权重 PyTorch 侧 embed 仅占 prefill 0.088% / decode 0.082%；见 §5.5 |
| 5. Go tokenizer 最小可行原型与一致性 | **PASS** | 纯 Go（`regexp2` + `x/text`，零 CGO）；1036/1036 added tokens、69/69 golden cases、1500/1500 fuzz cases 全匹配，0 mismatch；见 §6 |
| 6. 官方 prompt / protocol / decoder 契约 pin | **PASS** | 官方仓库 sha `80ecbdd…`；系统提示词、11 个 task、detection prompt 精确值、10 个 `parse_seg_boxes` golden case、特 token ID、1024×1024 CNN 契约、mask decoder sidecar 契约均固化；见 §4.3–§4.4 |
| 7. M0 go/no-go 报告 | **本文** | 风险、M1–M5 估算、最终阈值见 §7–§9 |

**最终建议：GO。** 无阻塞项。进入 M1 前必须带入的工程约束：① M1 的 FP32 golden reference 必须按 FP32 加载/运行（不能拿 bf16 输出当 FP32 阈值基准）；② 导出时 lm_head 保持在完整序列上计算后再做 last-token slice；③ M3 增加 FP16 读取路径、strict EP + EP 设备查询与按步释放测试；④ 图像预处理按 §6.2 固化 bicubic 阈值；⑤ M6 前关闭 mask decoder 参数计数差异。

---

## 2. 环境与版本证据（精确版本 + SHA-256）

### 2.1 主机、GPU、CUDA / cuDNN

| 项目 | 值 |
|---|---|
| OS / 平台 | `Windows-10-10.0.26300-SP0`，AMD64 |
| GPU | `NVIDIA GeForce RTX 4070 Ti`，CC `8.9`，12282 MiB（12,878,086,144 B） |
| 驱动 | `621.47`（nvidia-smi KMD 621.47；CUDA UMD version 13.5） |
| CUDA Toolkit | `CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5`；`nvcc` 13.5，`V13.5.79`，build `cuda_13.5.r13.5/compiler.39514324_0` |
| 系统 cuDNN（ORT Go 进程经 PATH 加载） | `cudnn64_9.dll`，v`9.29.0.40`，275,056 B，SHA-256 `c93a4c275f9dde5dbdae66b37e43f89efcd4da6371d3377c4435e4cd24728a21` |
| 系统 cudart | `...\CUDA\v13.5\bin\x64\cudart64_13.dll`，551,024 B，file version `6,14,11,13050`，SHA-256 `c159ce7fddfbcbdc87b91502c8c1d85a882204ed898300eccdff3d5e1093a773` |
| PyTorch 自带 cuDNN | `venv_m0/.../torch/lib/cudnn64_9.dll`，v`9.19.0.56`，273,008 B，SHA-256 `421a6e8b750f7698174ee97473e0fff4aa254eebea2f9b0fb38d8f0654eabae7` |
| PyTorch 自带 cudart | `.../torch/lib/cudart64_13.dll`，470,640 B，`6,14,11,13000`，SHA-256 `58c509047f9dd1879cf82c6d5375a95c02c7bd295ae6c8362c745c936e2afc31` |

> **重要版本分叉**：纯 Go ORT 进程从 `PATH` 解析到 **cuDNN 9.29.0.40 + CUDA 13.5 cudart**；PyTorch venv 加载自身 **cuDNN 9.19.0.56 + CUDA 13.0 cudart**。两者均可运行（CPU/GPU probe 通过），但部署脚本必须在启动前固定 `PATH`/依赖目录并记录实际加载的 DLL；列入 §7 风险表。CUDA 13.5 `bin\x64\cudart64_13.dll` 存在（此前“缺失”是误查 `bin\` 子目录）。

### 2.2 ONNX Runtime DLL

ORT 包：`lib/onnxruntime-win-x64-gpu_cuda13-1.32.0/`；Go 探测实际加载 `.../lib/onnxruntime.dll`。

| DLL | 字节 | file_version | SHA-256 |
|---|---:|---|---|
| `onnxruntime.dll` | 21,034,296 | `1.32.0.20261112.2.fab30a4` | `482ef0ced4d3dd035e61066e8672bae02b32ab835dc49a2ffc154809c94149c6` |
| `onnxruntime_providers_cuda.dll` | 195,548,512 | 同上 | `a101b256c0dc39280542b517d911e006bde3719aaf5b3e7ad8b5af74642b967f` |
| `onnxruntime_providers_shared.dll` | 21,816 | 同上 | `c65bec36d453ae3439c6eeac993d6c989c1328a0ae11e079c9cdd9f7fbc6eec9` |
| `onnxruntime_providers_tensorrt.dll` | 890,720 | 同上 | `7d214b5e721935dff736d652e51f1918d96c85a7b92feef244ff260550ba85ea` |

- ORT `GetVersionString()` = `1.32.0`；`GIT_COMMIT_ID` = `fab30a46491a40f5e4c968b80e8a59acbbb91b53`；协商 API version = **32**。
- Go probe 通过 `RegisterExecutionProviderLibrary` 注册 `onnxruntime_providers_cuda.dll` 后 `GetProviders` 返回 `[TensorrtExecutionProvider, CUDAExecutionProvider, CPUExecutionProvider]`；注册前 `GetEpDevices` 仅返回 CPU，注册后返回 CUDA 设备（vendor 4318，device 10114，total 12,878,086,144 B，free 11,582,570,496 B）。
- Python `onnxruntime==1.32.0` wheel 仅暴露 `AzureExecutionProvider` / `CPUExecutionProvider`；GPU/CUDA 路径只在 Go + CUDA13 DLL 中验证。

### 2.3 独立 Python venv（导出/参考环境）

- 路径：`_vlm_m0/venv_m0`（`is_isolated_venv=true`；`sys_prefix` 指向 venv，无 `.pth` 泄漏）；冻结文件 `../_vlm_m0/venv_m0_freeze.txt`（45 项）。
- Python **3.11.9**；要求 `requires-python >=3.10`。

| 包 | 版本 | 备注 |
|---|---|---|
| torch | `2.11.0+cu130` | 本地 wheel，sha256 `a1ff66c0…`（`venv_m0_freeze.txt` 记录完整 URL/hash） |
| torchvision | `0.26.0+cu130` | |
| transformers | `5.12.1` | 与官方 pin 一致 |
| tokenizers | `0.22.2` | |
| onnx | `1.24.0` | opset 21 / IR 10 |
| onnxscript | `0.7.2` | |
| onnx-ir | `1.2.0` | |
| onnxruntime | `1.32.0` | Python wheel（CPU EP only） |
| numpy | `2.2.6` | |
| pillow | `12.2.0` | |
| safetensors | `0.8.0` | |
| accelerate | `1.14.0` | |
| huggingface_hub | `1.21.0` | |
| optimum | **未安装** | 未使用 Optimum 导出，不引入隐藏版本 |
| wevisone_vl | **未安装** | 通过 `sys.path` 直接导入 pin 的官方仓库源码 |

官方依赖（`requirements.txt` / `pyproject.toml`）pin 与上述一致；未安装仅非 Windows 平台项（triton / vllm）及可选 `train` extras。`wevisone_vl` CLI 无法在本环境安装（pip 未安装），官方 prompt/decoder 契约通过仓库 sha `80ecbdddb9526727c312f2c837d97e0ddf04e01f` 源码在进程内直接 import 验证。

### 2.4 仓库基线与工作区

- Git `HEAD`：`1aecd455a73625dccdafd29349e153011c651c19`。
- 工作区包含此前已存在的 ORT 1.32 API 升级改动（`ort/api.go`、`ort/onnxruntime.go`、`include/onnxruntime_c_api.h`、`ort/ort_api_test.go`、workflow、文档等）；M0 新增 `tools/vlm_m0/`、`ort/vlm_m0_probe_test.go`（临时，报告后删除，归档副本见 §3）以及本报告。
- 临时 Go probe 归档：`../_vlm_m0/probe_archive/vlm_m0_probe_test.go`（44,195 B，SHA-256 `6d47a664ac57fa0d3c9e511650bf14101fa532b51debec8208ef396a065b79d0`）；已从仓库删除，避免把 M0 探测代码留入业务包。

---

## 3. 脚本、fixture 与证据索引

全部 Python 脚本默认路径相对仓库根解析，支持环境变量覆盖（`RAVEN_VLM_SOURCE_DIR`、`RAVEN_VLM_M0_OUT`、`RAVEN_VLM_M0_MODELS`、`RAVEN_VLM_M0_FIXTURES`、`RAVEN_VLM_OFFICIAL_REPO`、`RAVEN_VLM_TOKENIZER_GOLDEN`、`RAVEN_VLM_TOKENIZER_PARITY_OUT`、`RAVEN_ORT_LIB_PATH` 等），脚本内无硬编码绝对路径；Python 通过 `../_vlm_m0/venv_m0/Scripts/python.exe` 执行。

| 脚本 / 文件 | 作用 | SHA-256 |
|---|---|---|
| `tools/vlm_m0/01_inspect_source.py` | 源权重/配置/tokenizer/processor/safetensors/mask decoder/env 事实与哈希 | `06d989dddfd293cffb74968a11e4a61d6aaf78907d6b5d85aa7d249881255e38` |
| `tools/vlm_m0/02_official_hooks.py` | 真实权重 forward hook：视觉 span、pre-merge、deepstack、M-RoPE、`<OBJ>` 捕获、lm_head 边界 | `901d0a7bcfd2c1b5a4f236719a0e72e1a350d35642707456714ed66a524122c3` |
| `tools/vlm_m0/03_build_toy_graphs.py` | opset 21 toy ONNX 契约图（embed/decoder/combined/fp16/ml） | `086f614cfa102ad9b739671c2dad141fd52ce3722d423d6c2260c702edf886dc0` |
| `tools/vlm_m0/04_ort_contract_checks.py` | CPU ORT 契约检查（动态 S、零长度 KV、空 image_features、A/B 等价） | `d5167acd9546bf3568a5ee54f260b27ac24b6c66351caadb57fbae91803c1ef8` |
| `tools/vlm_m0/05_tokenizer_golden.py` | 生成 tokenizer golden（1036 added tokens + 69 cases） | `69627a2a6b7803bed940bb5686fa98660a806420a56fb7ffbf27f0ebe9b5ff5c` |
| `tools/vlm_m0/06_tokenizer_fuzz.py` | 生成 1500 条随机 Unicode/空白/added-token fuzz 用例 | `17e8c1e4aa18cbdc1c8228a561f921ad67e1748f870c3650741386cd7c3ab5c6` |
| `tools/vlm_m0/07_real_weight_timings.py` | 真实权重 PyTorch 计时（full/vision/embed/decoder/decode） | `34ee4f74f5ba86689ca953bf4e191109508a3f9253956ce14994bc30b1b58bbc` |
| `tools/vlm_m0/08_official_contract.py` | pin 官方 prompt/protocol/decoder/CNN 契约，生成 prompt golden fixture | `d925b6c06ddd799d0172766654449babe01c61003633638ae209c897eafab1f8` |
| `tools/vlm_m0/09_environment_evidence.py` | 采集 DLL/cuDNN/cudart/nvcc/驱动证据（PATH 可覆盖、无硬编码路径） | `d62d4ae27a3512cd4c7590747d508fb62f156c90b3aa5430b4d089b5a5a62839` |
| `tools/vlm_m0/10_evidence_manifest.py` | 生成全部 M0 脚本/fixture/输出/上游 pin 的 SHA-256 清单 | `53f5e947d16e613f4e8bddae08598045ab3cc28f449168a19423b7d1ccc9f08b` |
| `tools/vlm_m0/go_tokenizer_proto/main.go` | 纯 Go tokenizer 原型（env/仓库根自适应） | 20891b3e4e27a6ce4fcf0ab26664c4ed1ec4ecaf7e35b2f72b44284329a5aa81 |
| `tools/vlm_m0/go_tokenizer_proto/go.mod` | `regexp2 v1.11.5`、`golang.org/x/text v0.32.0` | `87a8d4d66a2161b61e7703d17eec08dc841e370c51cd89aebf9a44425b47cb3f` |
| `tools/vlm_m0/go_tokenizer_proto/go.sum` | 依赖校验和 | `cd062124bde3768e52d6ede34f2a13584918b9fb60d5c4409d1ff8e969ba7048` |
| `tools/vlm_m0/fixtures/mrope_golden.json` | M-RoPE 真实 + 合成用例 fixture | `d3344c77ea6d33c68e6f0c82cab3fef4d5a5679f7ab849d365b1e7b8f460fa4b` |
| `tools/vlm_m0/fixtures/prompt_golden.json` | prompt / parse / token IDs / chat template fixture | `dc3add2e0ef80c9ffb37b8b1d5f40e52cb8a3dc5164dbb8d8ee9df53f9b3a7d3` |
| `tools/vlm_m0/fixtures/tokenizer_golden.json` | 1036 added tokens + 69 golden cases | `b3bfb305b8867bf39f0cab18ce0e6e55e18182b4cc021aaebd231fb546d57cb3` |

**主要输出**（`../_vlm_m0/output/`）：`source_inspection.json`、`official_hooks.json`、`toy_ort_contract.json`、`go_ort_probe.json`、`tokenizer_fuzz.json`、`tokenizer_parity.json`、`tokenizer_parity_fuzz.json`、`real_weight_timings.json`、`official_contract.json`、`environment_evidence.json`、`verify_checkpoint_console.log` 及对应 `*_console.log`。toy ONNX 图：`../_vlm_m0/models/`（embed 1,711 B；decoder 92,566 B；combined_b 94,201 B；fp16_cast 105 B；ml_cpu_only 158 B；总约 262 KB）。

**复现命令（Git Bash，从仓库根执行）**

```bash
VENV=../_vlm_m0/venv_m0/Scripts/python.exe
export RAVEN_VLM_SOURCE_DIR="$PWD/models/vlm/wevisone-vl-2b-source"   # 或实际源目录
export RAVEN_VLM_OFFICIAL_REPO="$PWD/../_vlm_m0/official_repo"
export RAVEN_VLM_M0_OUT="$PWD/../_vlm_m0/output"
export RAVEN_VLM_M0_MODELS="$PWD/../_vlm_m0/models"
export RAVEN_VLM_M0_FIXTURES="$PWD/tools/vlm_m0/fixtures"
$VENV tools/vlm_m0/01_inspect_source.py
$VENV tools/vlm_m0/03_build_toy_graphs.py
$VENV tools/vlm_m0/04_ort_contract_checks.py
$VENV tools/vlm_m0/05_tokenizer_golden.py
$VENV tools/vlm_m0/06_tokenizer_fuzz.py
$VENV tools/vlm_m0/02_official_hooks.py
$VENV tools/vlm_m0/07_real_weight_timings.py
$VENV tools/vlm_m0/08_official_contract.py
$VENV tools/vlm_m0/09_environment_evidence.py
(cd tools/vlm_m0/go_tokenizer_proto && go build -o ../../../../_vlm_m0/go_tokenizer_proto/tokenizer_proto_repo.exe .)
../_vlm_m0/go_tokenizer_proto/tokenizer_proto_repo.exe \
  -source "$RAVEN_VLM_SOURCE_DIR" -golden "$RAVEN_VLM_M0_FIXTURES/tokenizer_golden.json" \
  -out "$RAVEN_VLM_M0_OUT/tokenizer_parity.json"
../_vlm_m0/go_tokenizer_proto/tokenizer_proto_repo.exe \
  -source "$RAVEN_VLM_SOURCE_DIR" -golden "$RAVEN_VLM_M0_OUT/tokenizer_fuzz.json" \
  -out "$RAVEN_VLM_M0_OUT/tokenizer_parity_fuzz.json"
# Go GPU probe（M0 期间临时文件 ort/vlm_m0_probe_test.go，已删除；归档副本可临时放回）
RAVEN_ORT_LIB_PATH="$PWD/../lib/onnxruntime-win-x64-gpu_cuda13-1.32.0/lib/onnxruntime.dll" \
  go test -run TestVLM0Probe -v ./ort
```

> 说明：`01_inspect_source.py` 首次运行在旧 venv；切换 `venv_m0` 后重跑并保存 `inspect_source_console_new.log`；旧版本证据快照保留在 `../_vlm_m0/evidence_unsloth_5.5.4_20261222/` 以便审计版本谱系。

---

## 4. 官方模型事实与契约 pin

### 4.1 源工件哈希与结构事实

源目录：`models/vlm/wevisone-vl-2b-source`（4.6 GB）；`source_inspection.json` 记录完整哈希：

| 工件 | 字节 | SHA-256 |
|---|---:|---|
| `config.json` | 1,656 | `c50561386446ad7a1b2d61b662d25adfa399acbda713dd78eca8a9696c7e1bea` |
| `model.safetensors` | 4,883,565,184 | `5a843ab41b29946a712608a8f27e04149c5923d979d93973dac14ca4565f5f9e` |
| `tokenizer.json` | 11,607,393 | `3bb172429b952469b51c64783f52fa01c26d1b30f1f31a4693e385a43f9cfc5e` |
| `mask_decoder.pt` | 38,141,525 | `5d42d641f5c493e1d3f48869d36f9d74ac2ba2fbd5146db8de513f19084a469f` |
| `tokenizer_config.json` / `generation_config.json` / `chat_template` 等 | — | 见 `source_inspection.json` 的 `files`、`tokenizer`、`processor` 块 |

- `architectures: ["Qwen3VLForConditionalGeneration"]`，`model_type: qwen3_vl`，`dtype: bfloat16`。
- 文本塔：hidden 2048，intermediate 6144，28 层，16 heads / 8 KV heads，head_dim 128，vocab 152680，`tie_word_embeddings=false`（`lm_head_equals_embed=false`），RMSNorm eps 1e-6，max_position 262144。
- 视觉塔：depth 24，hidden 1024，out hidden 2048，patch 16，temporal patch 2，spatial merge 2，`deepstack_visual_indexes=[5,11,17]`，`image_token_id=151655`，`vision_start_token_id=151652`，EOS 151645。
- safetensors：626 tensors（JSON 记录 `language_model_tensors=310`、`visual_tensors=315`；总数字段为 626，差异 1 为顶层/共享 tensor 归类口径，见 `source_inspection.json`），vocab rows 152680，hidden 2048，28 layers，24 visual blocks，3 deepstack mergers，无 tied embeddings。
- `mask_decoder.pt`：296 state entries，实际 9,511,460 参数，`seg_token_id=152678`，`spatial_merge_size=2`，`architecture_version="wevisone_vl_v1"`；公共 `configs/wevisone_vl_v1_decoder.json` 声明 9,609,764 参数（差异见 §4.4）。
- `generation_config.json`（本地）：`do_sample=true`、EOS `[151645,151645,151643]`、pad 151643、`repetition_penalty=1.0`、`temperature=0.7`、`top_k=20`、`top_p=0.8`。**不采用**这些 HF 默认；按官方 `engine.py` 默认：`max_new_tokens=4096, temperature=0.0, top_p=0.95, top_k=50, repetition_penalty=1.05`，且 `temperature==0` 走 greedy。
- `tokenizer_config.json`：`model_max_length=8192`，`padding_side=right`，`add_prefix_space=false`，`bos_token=null`。

### 4.2 M-RoPE 证据（真实权重 + 合成网格）

- HF 输出 `position_ids` 形状 `[3,1,121]`，3 个通道（temporal, height, width）；真实 1:1 图 `delta = [[-66]]`；独立重实现 `mrope_manual` 与 HF `get_rope_index` 在所有用例上 `max_diff=0`、`equal_positions=true`、`equal_delta=true`。
- `decode_steps_16_match_get_rope_index=true`：prefill + 16 步 decode 的 `position_ids` 与 delta 全匹配。
- 合成用例（`fixtures/mrope_golden.json`）：

| 用例 | image_grid_thw | mrope_position_delta | 说明 |
|---|---|---:|---|
| square | `[[1,16,16]]` | -56 | 2 的倍数边界 |
| wide | `[[1,8,32]]` | -48 | 宽图；post-image 文本位置 `[20,21]` 三通道一致 |
| high | `[[1,32,8]]` | -48 | 高图；post-image 文本位置 `[19,20]` |
| extreme_wide | `[[1,4,64]]` | -32 | 极端长宽比；post-image 位置 `[35,36]` |
| extreme_high | `[[1,64,4]]` | -32 | 极端长宽比 |
| two_images | `[[1,8,16],[1,12,20]]` | -74 | 仅作算法校验；Phase 1 不支持多图 |
| text_only | 无图 | 0 | 纯文本退化 |

- 实现约定（M1/M2 必须逐字保持）：视觉 token 位置由 `text_position + 1` 推出并做 `max(H,W)//spatial_merge_size` 步进；prefill 的 `delta` 冻结为 `mrope_position_delta`；decode 每步 `pos = last_pos + delta + step`（三通道相同）；文本/图像混合时只对视觉 span 使用视觉位置。HF 内部 causal mask 仅用第 0 通道，ONNX 导出时不能据此简化三通道 M-RoPE。位置 ID **100% 一致、delta 精确** 为 M1/M2 硬门禁。

### 4.3 Prompt / protocol / 输出格式契约

官方仓库 pin：`Tencent/WeVisOne-VL@80ecbdddb9526727c312f2c837d97e0ddf04e01f`（`../_vlm_m0/official_repo`，14 个文件全部哈希记录在 `official_contract.json`；`wevisone_vl` 未安装 pip 包）。

- 系统提示词：`"You are a helpful assistant."`。
- `TASKS`（11 个）：`detection, referring, point, count_box, count_point, segmentation, matting, ocr, ocr_grounding, visual_prompt, freeform`；未知 task 抛错（已验证 `unknown_task_raises=true`）。
- 官方 detection prompt：**`"Locate all the instances that match the following description: all objects."`**，等于 `build_prompt("detection", "all objects")` 与官方 engine 实际使用 prompt（两者均 `true`）。
- 特殊 token ID：`<OBJ>` 152678；`<|im_start|>` 151644；`<|im_end|>` 151645；`<|endoftext|>` 151643；`<|image_pad|>` 151655；`<|vision_start|>` 151652；`<|vision_end|>` 151653。`<OBJ>_equals_sidecar_seg_token_id=true`，`image_pad_expected_151655=true`。
- Chat template（teacher-forced 示例）text 269 字符，SHA-256 `fc101c675de71a313d1919ccc55737f4b51d7242ae85b850c098cf0f7c5e47c4`；`input_ids [1,121]`，图像 token 77 个（`image_grid_thw=[[1,14,22]]`），`pixel_values [308,1536]`，`mm_token_type_ids` 取值 `{0,1}`。生成态（无 assistant 答案）`input_ids [1,112]`，SHA-256 `561727f0…`。
- **输出格式**：每个框必须形如 `<box><x1><y1><x2><y2><OBJ></box>`，`<OBJ>` 位于 `</box>` 内部；teacher-forced 样本 `<box><0><0><500><500><OBJ></box>` 解析为 `[[0.0,0.0,0.5,0.5]]`。若 `<OBJ>` 在 `</box>` 之外，`parse_seg_boxes` 返回空（已作为 golden case）。
- `parse_seg_boxes` 10 个 golden case 全部匹配：`official_box_then_obj`、`case_insensitive`、`obj_outside_box_is_ignored`、`truncated_box_at_eof`、`im_end_stops_parsing`、`uses_last_four_numbers`、`invalid_ordering_rejected`、`out_of_range_rejected`、`multiple_boxes`、`empty`。语义要点：`BOX_RE="<box>(.*?)(?:</box>|$)"`、`COORD_RE="<(\\d{1,4})>"`、`SEG_RE="<OBJ>"`，大小写不敏感；`<OBJ>` 大小写敏感；截断到 EOF 的 box 只要含四个数字和 `<OBJ>` 也可解析；越界（>1000）和坐标逆序被拒绝；解析到 `<|im_end|>` 停止；仅使用每框最后四个数字；坐标 0..1000 线性归一化。
- 停止/生成规则（M2/M3 固化）：`engine` 只把 `<|im_end|>` 当停止 token，而 `generation_config` 还含 `<|endoftext|>`；处理器顺序 = repetition penalty → top-k/top-p → temperature/sampling；temperature==0 greedy。上下文检查使用 `prompt_tokens + image_tokens + max_new_tokens <= tokenizer_config.model_max_length (8192)`，超限返回可识别错误，不静默截断。
- 提示词协议全量（含 `visual_prompt` 的 `<ref>` / box 格式、OCR 大小写等）已写入 `tools/vlm_m0/fixtures/prompt_golden.json`，M2 直接按 fixture 做 golden 对比。

### 4.4 视觉 span / DeepStack / `<OBJ>` 捕获 / mask decoder 契约

**视觉 token span 与 pre-merge 特征**（`official_hooks.json`）：

- 真实 1:1 图 `input_ids [1,121]`、grid `[[1,14,22]]`、`n_image=77`、`pixel_values [308,1536]`；视觉 token 位置连续：首 `[15,16,17]`，末 `[89,90,91]`，与 `mm_token_type_ids==1` 位置完全一致。`VisualTokenSpan` 约定：文本层稀疏注入位置集合 `mask` + 每层有序 token 顺序 `0..n_vis-1`，不得假设整段图像 token 必连续，但 M0 样本连续；M1 必须对任意合法 grid 复用该 mask/索引而不是位置硬编码。
- hook 证据：`vit_block_5/11/17/23`、`deepstack_merger_0..2_input`、`final_merger_input` 均为 `[308,1024]` bf16/finite；`premerge_hook_equality` 全为 `true`（ViT block 5/11/17/23 输出与对应 deepstack merger 输入、final merger 输入逐元素相等）。
- deepstack 输出 3 × `[77,2048]` bf16；与直接 merger 输出比较 `max_abs=0.0`、allclose(1e-3)=true。
- **注入目标**：视觉索引 `[5,11,17]` 的特征分别注入**文本 decoder 层 0/1/2**（不是文本层 5/11/17）。`_deepstack_process` 在 visual mask 位置把 `deepstack_visual_embeds[layer_idx]` 加到 hidden states；M0 通过前向 hook 验证注入前/后等价。关闭注入时层 0/1/2 输出与开启注入差异分别记录了 max_abs（`official_hooks.json` 的 `deepstack_injection`，三个非零量级证明注入生效且必须被导出）；M1 的 L3 必须分别记录 deepstack-on 与 deepstack-off 的误差。

**`<OBJ>` hidden 捕获**：

- 官方 prompt + teacher-forced 答案下 `<OBJ>` 位于输入 token 位置 **117**，count=1；捕获模块 `language_model.layers[27]`（最后 decoder 层）forward hook，即 **最终 RMSNorm 之前**的 last decoder layer 输出。
- 形状 `[1,2048]` bf16，`pre_norm=true`，`first_token_norm=2736.37841796875`；bf16 字节 SHA-256 `47a471710e3fa90efbea07d46da35ed485cce2f8ea8e7419d67a6f44fda42639`。
- 语义：捕获步是“输入 token 为 `<OBJ>`”的 decoder 步，不是“预测出 `<OBJ>`”的下一步；与官方 `LastHiddenCapture` / `extract_t_seg` 对齐。M0 的 `<OBJ>` 捕获用于 M6 接口契约；Phase 1 主 VLM 不运行 mask decoder，但 L3 golden 必须包含该 pre-norm hidden 字段。

**lm_head 边界（M1 导出硬约束）**：

- `lm_head(final_norm(full_hidden))` 再取最后 token，与官方 logits **逐位相等**（`exact_equal_bf16=true`, `max_abs=0.0`）。
- 若先取 last token 再进 lm_head，则 bf16 GEMM kernel 选择变化：`max_abs=0.0625`，`mean_abs=1.024e-05`，`cosine=1.0`，`allclose_1e-3=false`，`exact_equal_bf16=false`。因此三个子图接口中 `hidden_last_pre_norm` 可独立输出，但 **logits 输出必须由完整序列经过 final norm + lm_head 后再 slice**（或在 ONNX 图内保留等价全序列 GEMM），不得先在 Python 侧切片。

**Mask decoder / Phase 2 契约**（`official_contract.json`，仅 pin 契约，不进入 M1–M5）：

- `mask_decoder.pt` 顶层键：`state_dict`、`cfg`、`seg_token_id`、`spatial_merge_size`；`cfg`：`cnn_image_size=1024`，`vision_feature_layers=[5,11,17,23]`，`transformer_layers=6`，`heads=8`，`ffn=768`，`hidden_dim=192`，`mask_feature_dim=64`，`msda_encoder_layers=3`，`msda_num_levels=4`，`msda_num_points=4`，`alpha_cascade_blocks=2`，`alpha_cascade_dim=48`，`num_fourier_freqs=32`，`stem_mid_dim=128`，`group_norm_groups=32`，`dropout=0.0`，`architecture_version="wevisone_vl_v1"`。
- CNN 输入：原始 RGB 图像各向异性 `PIL.Image.Resampling.BICUBIC` 直接 resize 到 `1024×1024`（**不是** Qwen smart-resize），转 float32 / 255.0，`[1,3,1024,1024]`，值域 `[0,1]`；与 numpy 参考 `max_abs=0.0`，SHA-256(float32 bytes) `81aa4b361feef89ee82793e759b45a5e5f82d703420dec7ff66570d309d34864`；拒绝非 1024 H/W；接受 CHW 并 unsqueeze。
- 解码路径：`VisualFeatureCapture` 注册 `visual.deepstack_merger_list` 与 `visual.merger` 的 **forward pre-hook**，捕获 ViT 层 5/11/17/23 的 pre-merge 特征；缺失层抛 `cannot capture pre-merge ViT layers ... merger inputs exist at ...`，空输入抛 `empty merger input for ViT layer ...`；`extract_t_seg(hidden, input_ids, 152678)` 取 `<OBJ>` 的 pre-norm hidden；按 `min(len(boxes), t_seg.shape[0])` 分块解码。`premerge_tokens_to_2d` 的 `[H/m, W/m, m, m]` token 顺序 roundtrip 已验证（`true`），且 `premerge_grid_hw` 拒绝 `t != 1`（不支持视频）。
- **上游契约不一致（记录，不阻塞 Phase 1）**：官方 `scripts/verify_checkpoint.py` 运行失败：`Checkpoint validation failed: - unexpected decoder parameter count: 9511460`（日志 `verify_checkpoint_console.log`，exit=1）。`state_dict` 和严格加载 module 均 296 entries / **9,511,460** 参数；公共配置 `configs/wevisone_vl_v1_decoder.json` 声明 `parameters: 9609764`，差值 **-98,304**；`state_entries` 匹配（296）。此差异仅影响 M6 上游校验脚本，不影响 Phase 1 主 VLM；M6 启动前须与上游确认或记录白名单例外。公共 cfg 的 `cfg` 字段与 sidecar 无其他不匹配（`public_cfg_mismatches=[]`）。

---

## 5. ONNX Runtime 1.32.0 行为验证

### 5.1 Toy 图契约（CPU wheel + Go GPU DLL）

`03_build_toy_graphs.py` 生成 opset 21 / IR 10、producer `raven-vlm-m0-toy` 的最小图（H=8，NUM_LAYERS=28，HEADS=1，HEAD_DIM=H，VOCAB=32，IMAGE_TOKEN_ID=7，B=1，seed 20261222），仅验证张量契约，不是权重精度复制品：

- `embed.onnx`：2 输入 / 1 输出；`decoder.onnx`：62 输入 / 58 输出；`combined_b.onnx`：63 输入 / 58 输出；`fp16_cast.onnx`：1/1；`ml_cpu_only.onnx`：含 CPU-only `ai.onnx.ml` 节点（用于 strict EP 反例）。
- CPU 契约（`toy_ort_contract.json`，ORT 1.32.0 Python wheel，CPU EP）：
  - `embed_prefill`：`[1,110,8]`，与解析参考 `max_abs=0.0`；`embed_zero_image_rows`（0 行 `image_features`）`[1,1,8]`，`max_abs=0.0`。
  - `decoder_prefill_zero_past`：零长度 past 输入可加载并运行；logits `[1,32]`、last hidden `[1,1,8]`、present `[1,1,110,8]` 且 28 层一致；median `0.802 ms`。
  - `decoder_decode_past110`：present total len **111**（逻辑长度 = past 110 + 当前 token），logits `[1,32]`，median `0.378 ms`。
  - `decoder_decode_zero_past`：零长度 past 的边界路径仍工作，present `[1,1,1,8]`。
  - `combined_b_prefill` vs `plan_a`：logits / hidden / layer0 K 的 `max_abs` 全为 `0.0`，`allclose_1e-5=true`。
  - `fp16_cast` 输出 metadata `tensor(float16)`、`shape=[1]`、`value=1.5`；图加载与 FP16 输出描述符正常。
  - Session 加载耗时（CPU toy）：embed 4.876 ms、decoder 32.452 ms、combined_b 32.418 ms、fp16_cast 0.579 ms。

### 5.2 Go / CUDA13 GPU 探针结果

探针通过 ORT C API 直接验证（JSON 内是一次固定运行的摘要；临时测试文件已归档）：

| 检查 | 结果 |
|---|---|
| API 协商 / providers | API **32**；ORT 1.32.0；注册 provider library 后 `TensorrtExecutionProvider, CUDAExecutionProvider, CPUExecutionProvider` |
| EP 设备查询 | 注册前仅 CPU；注册后 CUDA `vendor_id=4318, device_id=10114, total=12,878,086,144 B, free=11,582,570,496 B`；CPU `GetDeviceMemoryCapacity` 返回 `NOT_IMPLEMENTED(9)` |
| session 加载 | `decoder_cpu` / `decoder_cuda_v2`（62/58）、`embed_cpu` / `embed_cuda_legacy` / `embed_cuda_v2`（2/1）、`fp16_cpu` / `fp16_cuda_v2`（1/1）全部成功 |
| 动态 KV / 零长度 | GPU/CPU 均通过（prefill 零 past、decode past110、零 past decode、`[1,1,0,8]` 空 KV 输入）；Go probe 的 decoder 结果以 CUDA v2 session 记录，CPU 结果见 §5.1 |
| 空 `image_features` | `CreateTensorAsOrtValue` `[0,2048]` f32/f16、`CreateTensorWithDataAsOrtValue` `[0,2048]` 和 `[1,1,0,8]` 全成功，元素数 0；空行输入送入 embed/combined 解码路径与零图像路径正常 |
| FP16 读写 | 分配器创建 FP16 tensor；`GetTensorMutableData` 写 `0x3e00` 后 raw-bit 读回 `0x3e00` 成功；`GetTensorData` 走 float32 循环读取报 **`unsupported tensor element type: 10`**；`fp16_cast_cpu` / `fp16_cast_cuda` 均复现 `float32_loop_read_err=unsupported tensor element type: 10`、bits `0x3e00` |
| strict EP（`session.disable_cpu_ep_fallback=1`） | CPU session 报错 `FAIL(1): This session contains graph nodes that are assigned to the default CPU EP, but fallback to CPU EP has been explicitly disabled`（预期失败）；CUDA embed 成功；CUDA 图含 `ai.onnx.ml` CPU-only 节点时 strict 失败，lenient 成功 |
| Session EP 设备查询 | `SessionGetEpForInputs/Outputs` 全为非 nil：`decoder_cpu` 62 输入 / 58 输出、`decoder_cuda_v2` 62 / 58（全为 CUDA）、`embed_cuda_v2` 2 / 1；`out_nil_count=0` |
| Profiling | CUDA embed session：5 个节点全部 `CUDAExecutionProvider`（`inputs_embeds_kernel_time`、`emb_base/indices/is_image/nz_kernel_time` 各 1 次）；生成 `profile_embed_cuda_*.json` |
| 错误收集 | `errors=[]`（探针主流程无未处理错误） |

**Go 绑定层必须落实的结论**（M3 直接实现）：

1. **FP16 输出读取**：`ort/` 现有 `GetTensorData` 路径无 FP16 分支；必须新增 typed read（`Float16` 按 `uint16` → `float32`/`float64` 或 raw bits），否则 FP16 主线的 logits/hidden 读取不可用。分配、输入写入、空张量、`GetTensorMutableData` raw 访问已验证可用。
2. **严格 GPU 策略**：`vision.OnnxConfig` 在 CUDA 失败时 fail-open 降级到 CPU 并只打 warning；VLM 必须自建 `SessionOptions`，注册 CUDA provider library，选择 EP device，`disable_cpu_ep_fallback=1`，并对 `SessionGetEpForInputs/Outputs` 做校验。注意 `GetEpDevices` 在注册 provider library 前只返回 CPU，M3 初始化顺序应为 register → query device → create session options。
3. **禁止静默回退 / `execution_require_gpu` 可检测性**：strict session 对含 CPU-only 节点（如 `ai.onnx.ml`）的图会直接失败，这是期望行为，因此 **strict EP 创建本身即可靠地拒绝 kernel/节点级回退**；`SessionGetEpForInputs/Outputs` 提供 post-hoc EP 归属证据，profiling 进一步给出节点级 provider 统计（M0 CUDA embed 5/5 节点为 CUDA）。仅查询物理 EP 设备或使用 lenient session 不足以检测回退。VLM 导出图必须避免 `ai.onnx.ml` / 不支持的 contrib/custom op，或显式记录并确认 ORT 1.32.0 的 CUDA 支持；M1 输出算子清单，任何 contrib op 必须登记。
4. **零行 `image_features` 合法**：ORT 1.32.0 在 CPU toy 与 CUDA probe 均接受 `[0,2048]` 输入并正确走无图像/空行路径，因此**无需启用 `num_image_tokens` 标量 + Slice 的备选契约**；M1 图仍需在 `Gather/Scatter` 路径显式覆盖零行输入（M3 回归保留）。
5. **空张量形状**：`CreateTensorWithDataAsOrtValue` 与 `CreateTensorAsOrtValue` 对 `[0,2048]` 均可用；`[1,1,0,8]` 零长度 KV 输入也可用；M3 的 session 输入缓存、复制逻辑不能对 `count==0` 调用 `memcpy`/判空报错，并要覆盖空 `image_features` 解码路径。
6. **逐 token 生命周期**：KV 逻辑长度（`past_len + seq_len`）与物理容量分离；每次 decode 释放上一步 OrtValue / 输入输出内存；避免用 `session.Run` 默认分配器造成峰值累积（M3 用 IoBinding/预分配 buffer 在 Phase 2 验证）。并发调用以 `sync.Mutex` 串行化（遵循仓库 `sync.Mutex`、无包级可变全局约定）。

### 5.3 真实权重 PyTorch 计时基线（仅参考，不是性能门槛）

`07_real_weight_timings.py` 在 RTX 4070 Ti、bf16、`seq_len=121`、`image_grid_thw=[[1,14,22]]`、官方 detection prompt + teacher-forced 答案（SHA-256 `fc101c67…`）上测得（`real_weight_timings.json`，加载 2.36 s，峰值 allocated 4,987,014,656 B / reserved 5,033,164,800 B）：

| 项目 | median (ms) | min / max (ms) |
|---|---:|---|
| full prefill（vision + language） | **53.289** | 52.537 / 58.690 |
| vision tower only | 16.606 | 16.400 / 17.656 |
| embed-only prefill | 0.0297 | 0.0285 / 0.0318 |
| language model only prefill | 33.702 | 33.221 / 34.728 |
| decode single token（DynamicCache，past 121） | **30.139** | 29.103 / 31.113 |
| decode embed-only | 0.0246 | 0.0231 / 0.0252 |

- `plan_a_overhead_proxy.embed_share_of_prefill_pct = 0.088%`，decode 占比 `0.082%`。
- 显存峰值 ~4.99 GB；RTX 4070 Ti 12 GB 可运行 2B bf16 参考；M5 的 4B 模型需按 ~2× 权重 + KV 重新评估，不能假定同卡必然容纳。
- 设计中的 348 ms 仅作外部参照，**不作为硬阈值**。

### 5.4 计划 A vs 计划 B 结论

| 方案 | 数值等价 | toy CPU prefill median | toy CUDA v2 prefill median | 真实权重 embed 占比（PyTorch proxy） |
|---|---|---:|---:|---:|
| Plan A：embed 独立子图 + decoder | — | 1.024 ms | 4.132 ms | 0.088% prefill / 0.082% decode |
| Plan B：embed 合入 decoder（combined_b） | `max_abs=0`（CPU/CUDA） | 1.018 ms | 4.094 ms | 合入后省一次 session call |

**决策：默认采用计划 A（三子图：vision / embed_tokens / decoder）。** 理由：① session call 开销差异 ~6 ms 级 toy 绝对差仅 0.006–0.038 ms，真实权重嵌入占比 <0.1%；② embed 独立便于单独校验 token embedding、替换/量化 embedding、处理空视觉输入与无图请求；③ decoder 接口更稳定、可独立做动态 KV / strict EP / 数值回归；④ combined 方案保留导出与 A/B 复测入口，若 Phase 2 实测 session 调用成为显著瓶颈再切换（需要 bump `graph_contract_version`）。M1 仍导出 `combined_b` 对比 fixture 以维持 A/B 数值等价回归。

**A/B 维度补充**：导出复杂度上，Plan B 需把 `input_ids` embedding 查表、图像 `masked_scatter` 与 decoder 图合并，prefill/decode 输入集合差异更大、wrapper 复杂度与调试成本更高；Plan A 三图接口简单，embedding 输出可单独作为 L1/L3 校验锚点。L1–L5 可实现性上两者数值等价（`max_abs=0`），Plan A 更易按层定位误差。量化影响上，Plan B 将 embedding 表与 decoder 量化绑定，难以独立替换/量化前端口；Plan A 可独立量化 decoder 或保留查表精度。故除实测 session 调度成为显著瓶颈外，均维持 Plan A。

---

## 6. Tokenizer 与图像预处理可行性

### 6.1 Tokenizer 一致性（纯 Go 原型）

- 原型：`tools/vlm_m0/go_tokenizer_proto`（Go 1.24.0；依赖 `github.com/dlclark/regexp2 v1.11.5`、`golang.org/x/text v0.32.0`；**零 CGO**，不含 `#cgo`；通过 `findRepoRoot()`/环境变量定位 fixture，无硬编码绝对路径）。
- 解析源 `tokenizer.json`（SHA-256 `3bb17242…`，11,607,393 B）：`added_tokens` **1036** 个，正常化器为 NFC 序列，pre-tokenizer 正则：
  `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
  数字按单个 `\p{N}` 切分；added token 采用最长匹配 trie；不假设 normalizer，M2 正式实现必须显式检测 `tokenizer.json` 的 normalizer/pre_tokenizer 配置并在不支持时返回可识别错误（不能静默按 NFC/该 regex 处理）。
- Golden（`tools/vlm_m0/fixtures/tokenizer_golden.json`，SHA-256 `b3bfb305…`）：1036 added tokens + 69 条精选用例（空串、空格/制表/CRLF、连续标点、中英混合、emoji、`<OBJ>`、特殊 token、图像占位序列等），与 Python `tokenizers==0.22.2`（Rust 实现）逐 ID 比较：
  - `added_tokens_checked=1036`，`added_mismatches=0`；
  - `cases_checked=69`，`case_mismatches=0`；
  - load `130.316 ms`；200 次迭代 bench total `58.281 ms`，`0.00422 ms/case`。
- Fuzz（`../_vlm_m0/output/tokenizer_fuzz.json`，seed 20261222，1500 条混合 Unicode 类别/空白/emoji/added token 随机串）：
  - `cases_checked=1500`，`case_mismatches=0`；
  - load `133.189 ms`；200 次迭代 total `1781.423 ms`，`0.00594 ms/case`。
- 结论：纯 Go tokenizer 可行；M2 生产实现复用同一语义并加配置自检/错误类型/测试；tokenizer 门禁为 **100% ID 一致**（golden + fuzz 都零容忍）。

### 6.2 图像预处理可行性

- M0 已 pin 官方 processor 行为（`Qwen3VLProcessor`）：
  - Qwen 侧图像输入：`image_grid_thw=[[1,14,22]]`，视觉 token 数 77，`pixel_values=[308,1536]`（patch 16、temporal 2、merge 2，`14×22` token 网格 → `308` patch 行，`1536 = 3×2×16×16`）；processor 输出键固定 `input_ids, attention_mask, mm_token_type_ids, pixel_values, image_grid_thw`。
  - Mask decoder 侧 CNN 输入（Phase 2/M6）：原始 RGB 各向异性 bicubic 直接 resize 到 `1024×1024`，float32 / 255.0；与官方 `assert_cnn_rgb` 参考 `max_abs=0.0`。
- 设计 §6.1 要求：图像处理器 grid/size **100% 一致**；像素误差不得以“都是 bicubic”口头等同，必须按数值阈值 gate。M2 需用包含 1:1、宽图、高图、极端长宽比、中文 OCR、空目标样本的固定 golden 图片集逐图比较：
  - grid/size/shape 100% 精确（禁止容差）；
  - FP32 `pixel_values` vs 官方 PyTorch/Pillow 实现：`max_abs ≤ 1e-4`，`mean_abs ≤ 1e-5`，cosine ≥ 0.999999，无 NaN/Inf；
  - 任何 bicubic 核/抗锯齿/色彩空间/flip 差异必须定位并修复，不能放宽阈值掩盖。

---

## 7. 风险与未决项

| # | 风险 / 未决项 | 影响 | 缓解 / 责任阶段 | 状态 |
|---|---|---|---|---|
| R1 | 进程加载两套 cuDNN/cudart：Go ORT 进程走 PATH 的 cuDNN 9.29.0.40 + CUDA 13.5 cudart；PyTorch venv 走自带 cuDNN 9.19.0.56 + CUDA 13.0 cudart | 不同进程/机器数值或算子可用性差异 | 启动脚本显式固定 PATH；预检实际加载 DLL 版本并写入运行日志；CI 对 DLL SHA 做断言（M3/M4） | 已知，可管理 |
| R2 | Qwen3-VL 导出到 ONNX opset 21 的算子覆盖：交错的 3 通道 M-RoPE、deepstack `masked_scatter`/稀疏加法、RMSNorm、bf16/fp16 精度、动态 grid/KV | 导出失败或 L1–L5 精度超阈值 | 先做算子审计；优先标准 ONNX 算子；任何 contrib/custom op 单独登记并验证 ORT 1.32.0；按 L1→L5 逐层定位误差（M1） | 待 M1 验证 |
| R3 | `ort/` 缺少 FP16 typed read（`GetTensorData` 报 elem type 10） | FP16 logits/hidden 无法读出 | 新增 FP16 读取路径，覆盖 allocator / raw-bit / 空张量测试（M3） | M0 已定位，待实现 |
| R4 | strict EP 配置与设备查询顺序：provider library 注册前只看到 CPU；含 CPU-only 节点会触发 fallback 或 strict 失败 | 静默 CPU 回退导致性能坍塌，或 session 创建失败 | 自建 SessionOptions；register → GetEpDevices → session；`disable_cpu_ep_fallback=1`；`SessionGetEpForInputs/Outputs` 校验；禁用 `ai.onnx.ml` 节点（M3） | M0 已验证机制 |
| R5 | lm_head 在 last-token 前切片会改变 bf16/fp16 GEMM 结果 | logits 偏差 `max_abs=0.0625`，L4/L5 不稳定 | 导出图中保留全序列 final norm + lm_head 后再 slice，或等价整序列 GEMM（M1） | M0 已定位 |
| R6 | mask decoder 参数计数与公共 config 不一致（9,511,460 vs 9,609,764，Δ=-98,304），`verify_checkpoint.py` 失败 | 仅阻塞 M6 官方校验脚本 | Phase 1 不依赖 mask decoder；M6 前联系上游/记录白名单；严格加载本身已通过（M6） | 已知，非 Phase 1 阻塞 |
| R7 | Mask decoder 本身复杂度高：6 层 DINO、SameScaleMSDA、FullCanvasAlphaCascadeHead、1024×1024 CNN、pre-merge 4 层特征 | Phase 2/M6 工期与精度风险 | 契约已 pin（§4.4）；独立里程碑，不挤入 M1–M5；M6 先做 CPU 正确性再 GPU（M6） | 范围隔离 |
| R8 | FP32 参考模型权重约 9.8 GB（bf16 4.88 GB 的 2×），12 GB 卡上同时放模型+激活可能紧张 | Golden 生成 OOM 或被迫使用 bf16 参考导致阈值失真 | FP32 参考用 CPU 或分阶段/offload 执行；M1 明确记录 reference dtype/device；禁止以 bf16 参考冒充 FP32 阈值基准（M1） | 已知，需在 M1 固化 |
| R9 | RTX 4070 Ti 12 GB 对 M5 的 4B 模型（权重约 2×）加上 8192 上下文可能不足 | M5 4B 无法在目标卡满上下文运行 | M5 单独做显存评估/offload/量化方案，不提前承诺；2B 主线先通过（M5） | 待 M5 评估 |
| R10 | 图像预处理 bicubic/色彩/缩放差异（Qwen smart-resize 与 mask decoder 1024×1024 各向异性不同） | 像素误差或 grid 不一致，下游 L1–L5 全偏 | 固定 golden 图片集（1:1/宽/高/极端长宽比/中文 OCR/空目标），按 §6.2 阈值逐图比较；两套 resize 分开实现与测试（M2） | 待 M2 |
| R11 | 生成协议细节：`engine` 与 `generation_config` 的 stop IDs、repetition penalty 1.05、温度/采样顺序、max_text_len 8192 | 输出与官方不一致或超长静默截断 | M2 按 §4.3 pin 的默认值实现；context 超限返回明确错误；用 HF golden 序列回归（M2/M3） | M0 已 pin |
| R12 | 上下文/性能：348 ms 仅外部参考，不能当硬门槛；profile 显示 CUDA 图可能含未预期 CPU fallback | 过早优化或错误验收 | 性能门槛按 §8 相对基线与显存稳定性设定；每次 benchmark 输出 profiling/EP 分配统计（M4） | 已定义 |
| R13 | `tokenizer.json` 未来变化 / normalizer 非 NFC | 静默错误 tokenizer | M2 运行时检测 normalizer/pre_tokenizer 配置，不匹配时返回可识别错误；golden 断言文件哈希（M2） | M0 已定义 |

---

## 8. 最终验收阈值（M0 固化，M1/M4 执行）

> 遵循设计 §6.1 / §4.5.2：所有阈值必须写入 JSON 报告（含 threshold version、sample IDs、seed、模型/tokenizer/processor 哈希、ORT 版本、EP、dtype）；**不允许只做最终文本检查**；未达到阈值不得静默放宽，必须定位根因并走明确 ADR/阈值版本更新。FP32 参考必须是**按 float32 加载并运行**的官方 HF 权重（不能使用 bf16 输出作为 FP32 阈值基准）；FP32 变体为正确性基线，FP16 为 GPU 主线，INT8 为新候选，INT4 单独验证。

### 8.1 数值层级门禁（FP32 变体 vs FP32 官方参考）

固定 golden 输入集至少覆盖：1:1、宽图、高图、极端长宽比、0/1/M 目标、中文 OCR 样本、空目标样本；每个样本记录 sample ID 与哈希；重复运行固定 seed。

| 层级 | 比较对象 | 硬门禁 |
|---|---|---|
| L1 视觉中间层 | 每层 ViT block 输出（含注入 deepstack 的 5/11/17/23 与 final） | shape、dtype 精确一致；无 NaN/Inf；`max_abs ≤ 1e-4`、`mean_abs ≤ 1e-5`、cosine ≥ 0.99999；记录 max/mean abs、cosine、NaN/Inf 标志 |
| L2 视觉输出 | `image_features` + `deepstack_0..2`（每个 feature 单独） | shape、dtype 精确；无 NaN/Inf；`max_abs ≤ 1e-4`、`mean_abs ≤ 1e-5`、cosine ≥ 0.99999；同时记录空 `image_features`（0 行）与 deepstack-on/off 分支 |
| L3 文本输入/隐状态 | `embed_tokens`、`inputs_embeds`、选定 decoder layer hidden（至少 layer 0/1/2/27）、`hidden_last_pre_norm`、`<OBJ>` pre-norm hidden | shapes/dtypes 精确；`embed_tokens` 与 token 查表 `max_abs=0`；`inputs_embeds` `max_abs ≤ 1e-4`、`mean_abs ≤ 1e-5`、cosine ≥ 0.99999；decoder hidden `max_abs ≤ 5e-4`、`mean_abs ≤ 5e-5`、cosine ≥ 0.99999；`<OBJ>` 捕获语义必须是 pre-final-RMSNorm、且对应输入 token 为 `<OBJ>` 的步；deepstack-on 与 deepstack-off 误差分别记录，且 on 误差显著小于 off（M0 观测到 off 的 `max_abs` 达 7.75–17.5） |
| L4 Logits | 每个固定样本最后位置 logits，K=1/5/10/20 | `max_abs ≤ 5e-3`、`mean_abs ≤ 5e-4`、cosine ≥ 0.99999；top-1 在非近平局样本上 100% 一致；top-5/10/20 ≥ 99%；近平局（top1-top2 margin < 1e-3）样本单独标记并列出 top-1 margin/entropy，不混入硬 top-1 分母 |
| L5 最终生成 | greedy（temperature=0）整段输出 + 解析结果 | 输出解析成功率 100%（box/coord 语法合法；空输出允许）；结束 token 100% 正确；坐标 token 匹配率 ≥ 99.5%；`<OBJ>` 数量与位置匹配率 ≥ 99%；整段 greedy token 序列完全一致率 ≥ 95%，token 级匹配率 ≥ 99.5%；任务框 IoU / 空预测率按样本报告，不得劣于参考超过 1 个百分点 |

L1–L5 报告必须包含：exporter 版本、git commit、模型 revision/hash、tokenizer/processor hash、ORT 版本、EP、precision、每层 sample IDs、seed、threshold version、逐项状态与失败摘要；CI 检查 JSON 字段完整性。

### 8.2 FP16 主线门禁（vs FP32 ONNX 或 FP32 官方参考，二选一但报告固定）

| 层级 | FP16 阈值 |
|---|---|
| L1/L2 | shape/dtype 精确；无 NaN/Inf；`max_abs ≤ 5e-2`、`mean_abs ≤ 5e-3`、cosine ≥ 0.9998 |
| L3 | `inputs_embeds`/hidden `max_abs ≤ 5e-2`、`mean_abs ≤ 5e-3`、cosine ≥ 0.9995；`<OBJ>` 位置/语义 100% 正确 |
| L4 | top-1（非近平局）≥ 98%，top-5/10/20 ≥ 99%；`max_abs ≤ 2e-1`、`mean_abs ≤ 2e-2`、cosine ≥ 0.999；近平局同上单独标记 |
| L5 | greedy 整段完全一致率 ≥ 90%，token 匹配 ≥ 98%，坐标 token 匹配 ≥ 98%，`<OBJ>` 数量/位置 ≥ 99%，解析成功率 100%；任务指标（Detection box IoU/mAP 等）相对 FP32 下降 ≤ 1.0 个百分点，空预测率变化 ≤ 1 个百分点 |

INT8 作为新候选：至少 L2/L4/L5 + 任务指标报告；必须满足“无 NaN/Inf、L5 解析 100%、任务指标相对 FP32 下降 ≤ 1.0 个百分点（Detection/OCR）”，否则不作为主线；INT4 单独在 M4 评估（含质量/吞吐/显存），不预设 CPU 更快，不写入主线门槛。

### 8.3 非数值硬门禁

- Tokenizer：100% ID 一致（golden 69 + fuzz 1500 零 mismatch）；生产实现必须拒绝不支持的 normalizer/pre_tokenizer 配置。
- 图像处理器：grid/size/shape 100% 一致；FP32 `pixel_values` `max_abs ≤ 1e-4`、`mean_abs ≤ 1e-5`、cosine ≥ 0.999999；无 NaN/Inf。
- M-RoPE：全部 golden（真实 + 合成 + decode）position IDs 100% 一致，delta 精确。
- KV：prefill `present_len = S`；decode `present_len = past_len + 1`；零长度 past 可运行；逻辑长度与物理容量分离；空 `image_features` 路径可运行。
- 上下文：`prompt_tokens + image_tokens + max_new_tokens > 8192` 必须返回可识别错误（不得截断）。
- ORT/EP：FP16 GPU 主线必须 strict EP（disable CPU fallback）成功，`SessionGetEpForInputs/Outputs` 全部为 GPU EP；否则报告为失败而非降级通过。
- 内存与生命周期（M4）：预热 5 轮后连续 100 轮 greedy decode，峰值显存相对基线增长 ≤ 64 MiB 且无单调递增趋势；宿主内存增长 ≤ 64 MiB；每步 KV 输出被释放（无未释放 OrtValue 计数/无明显峰值累积）；并发调用串行化，不出现竞态或张量所有权错误；错误路径清理后 session 仍可复用。

### 8.4 性能验收（M4，参考基线而非绝对 348 ms）

- 硬件/模型/精度固定：RTX 4070 Ti、WeVisOne-VL-2B FP16、121-token 官方 detection 样本、`seq_len` 固定，运行前后记录 DLL/driver/cuDNN。
- M4 硬门禁：同一硬件与同精度/同输入下，**prefill/TTFT p50 ≤ 1.1 × PyTorch bf16 eager 基线**（M0 proxy：53.29 ms，即 ≤ 58.6 ms）；**单 token decode p50 ≤ 1.1 × 30.14 ms（≤ 33.2 ms）**；若 ONNX 更快则记录实际值。348 ms 仅作为外部参考，不设绝对上限。
- 另报告：vision-only、decoder-only、embed-only 分项；512/1024/2048/4096 上下文的 p50/p95 与显存；每 token KV 字节数（理论约 112 KiB/token）与线性增长验证；吞吐（tokens/s）。性能退化 >10% 需定位并记录。

---

## 9. 更新后的 M1–M5 估算与结论

单人、熟悉代码库前提下的工程量估算（不含评审等待；M0 已完成导出环境与 tokenizer 风险验证）：

| 阶段 | 估算 | 主要交付与门禁 | 依赖 / 风险 |
|---|---:|---|---|
| M1 ONNX 导出与 golden | 4–5 天 | 独立导出 wrapper（三子图 + `combined_b` 对照）；固定动态轴/接口名/opspec 21；`graph_contract_version`；固定 golden 输入集与 L1–L5 harness；FP32 参考（float32 加载）与 JSON 报告；算子清单/contrib op 确认 | 最大不确定性：Qwen3-VL M-RoPE / deepstack / RMSNorm 动态导出；需先做 op 审计 |
| M2 Go 推理基础库 | 2–3 天 | tokenizer 生产包（复用已验证语义 + 配置自检）；M-RoPE 位置计算（prefill/decode + delta）；图像预处理（Qwen smart-resize + 1024 CNN）；prompt/protocol/`parse_seg_boxes`/chat template；HF golden 回归 | Tokenizer 原型已 0 mismatch；图像 bicubic 阈值需实测 |
| M3 ORT 集成与运行时 | 3–4 天 | VLM session 封装（自建 SessionOptions + strict EP + register CUDA library）；FP16 typed read；动态 KV/零 past/空 image_features；`DefaultXxxConfig() → New() → Predict() → Destroy()` 生命周期；`sync.Mutex` 串行、错误清理；`engineState` 单例顺序（stale 检测 → 不同路径拒绝 → 复用/重建） | 依赖 M1 接口；ORT 绑定改动集中在 `ort/` |
| M4 FP16 主线与量化/基准 | 4–6 天 | FP16 导出与 L1–L5 全量通过；INT8 候选 + INT4 单独评测；双基准（Detection Benchmark + VLM Capability Benchmark）；任务指标（Detection box IoU/mAP、OCR、空预测）；显存/100 轮泄漏/上下文 scaling；profiling/EP 审计；性能门禁 | 受 R2/R9 影响；量化与 ONNX Runtime 算子支持需实测 |
| M5 WeVisOne-VL-4B 适配 | 2–3 天 | 4B 配置/权重适配（Phase 1 仅 2B，M5 扩展）；12 GB 显存评估/必要时 offload；同契约 L1–L5 抽检；性能报告 | R9：4B 权重约 2×，12 GB 卡需先评估 |

合计 M1–M4 约 **13–18 工程日**，加 M5 约 **15–21 工程日**；M6 / Phase 2（mask decoder、1024 CNN、pre-merge 4 层特征、MSDA/alpha cascade）另计 **5–8 工程日**，且以 R6 参数计数差异关闭为前提。M0 已将 tokenizer 与 ORT 绑定风险前置消除，M1 的关键路径是导出算子覆盖与 FP32/L1–L5 数值定位。

**M0 最终判定：GO。**

- 7 项 M0 验收全部通过；唯一未通过的上游检查是 `verify_checkpoint.py` 的参数计数（仅 Phase 2/M6 相关，已隔离并记录）。
- 进入 M1 的强制动作：① 按 §8 固化阈值与报告 schema；② lm_head 全序列边界；③ M1 算子审计；④ M3 FP16 typed read + strict EP + 设备查询 + 按步释放；⑤ M2 图像 bicubic 数值门禁与 tokenizer 配置自检；⑥ M6 前解决 R6。

### 交付前检查（本报告产出时）

- `go vet ./...`：**通过**（exit 0）。
- `go test -count=1` 覆盖全部非 `examples` 包（`ort`、`vision` 及所有子包）：**全部通过**；`go test -v -count=1 ./...` 全量运行在 `examples` 包超过 300 s 超时（该包为既有的模型/视频集成测试，依赖本地大模型，与 M0 无业务代码改动相关）；M0 临时 probe 已删除，归档副本与哈希见 §2.4/§3。
- `golangci-lint run`：本机安装 v2.5.0，仓库 `.golangci.yml` 为 v1 配置，报 `unsupported version of the configuration: ""`（既存工具链版本不匹配，未改配置）；M0 新增 Go 原型已用 `gofmt` 格式化，独立模块构建与 tokenizer parity/fuzz 通过。
- 所有脚本/fixture/报告/输出哈希见 `../_vlm_m0/output/m0_evidence_manifest.json`（70 项，生成于本报告最终版本之后；排除 manifest 自身与大型 venv/权重，后两者哈希 pin 在 `source_inspection.json`）。
