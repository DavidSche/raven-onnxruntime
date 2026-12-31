# Phase 35 Qwen3-VL-4B FP16 CUDA EP 验证与 CPU/CUDA 对拍报告（2026-12-31）

本阶段在不改动冻结的 2B 制品（manifest SHA-256 `671924b9…`，
`graph_contract_version=3`）、4B Phase 34 冻结报告（SHA-256
`c1eb99ec…807cff`）、任何 2B/4B ONNX/权重/blob、M6 golden/阈值、
Phase 1–34 冻结报告、`tools/vlm_m1` 源码或 `vision/` 生产代码的前提下，
纯新增 `tools/vlm_m35`，完成 Qwen3-VL-4B-Instruct FP16 ONNX 制品在真机
CUDA EP 上的实时 Go 运行时验证、与 CPU baseline 的 token 对拍及基础 timing
benchmark，并产出独立冻结报告与纯 Go 门禁。

## 1. 本阶段完成项

### 1.1 live Go runner（`tools/vlm_m35/qwen3vl4bcuda`）

- 固定 Phase 34 `small_96x64` fixture（seed 20261234、64×96×3 uint8），
  PNG 以 `//go:embed fixtures/small_96x64.png` 入库（SHA-256
  `c5d4fa12c6cbdd8d6b005c2d1cce889ff589decfe3979760a34de2c5106beb3e`），
  运行前解码并校验 raw RGB SHA-256
  `68610c152ba70d29e1dae1e9ac192f191612870d31cbb97e81fa226b35112bbc`。
- 使用 Go `vision/qwen3vl` + Phase 34 FP16 制品，显式设置
  `cfg.OnnxRuntimeLibPath`（仓库外 GPU ORT DLL 1.32.0）、
  `cfg.SystemPrompt=""` 与 `SkipFileHashVerify=false`，以
  `ExecutionRequireGPU`（CUDA）和 `ExecutionCPUOnly`（CPU baseline）各跑
  1 次验证性推理（`MaxNewTokens=3, Temperature=0`）+ 默认 3 次 benchmark。
- Pass 条件：模型身份（`ModelArtifactID` 绑定 base manifest SHA
  `dfdd9225…`）、variant/dtype/graph contract 3、ORT 1.32.0、CUDA
  strict placement（vision/decoder=cuda、embed=cpu、
  `CUDAInitialized=true`、`StrictEP=true`）以及 CPU 侧
  `StrictEP=false`/`CUDAInitialized=false`/三子图 cpu；两 provider 的
  greedy tokens 必须精确等于 Phase 34 冻结序列 `[1986, 2168, 7952]`，
  且 `PromptTokens=86`、`ImageTokens=70`、`GeneratedTokens=3`、
  `PrefillChunks=1`、`FinishReason=max_new_tokens`；validation 与全部
  benchmark run 的 prefill/decode/wall 时长均为正。
- 报告 `method` 显式声明
  `live_go_runtime_cpu_and_cuda_inference_on_phase34_fp16_artifact`，
  写出 `generated_at`、`execution.session_init_seconds`（包含建 session 与
  哈希校验）、`hash_verify_enabled=true`、benchmark runs 与 6 位小数中位数；
  失败不落盘。limitations 如实说明：仅单 fixture、3 token、单机单次、
  非完整质量评测；未测长上下文/多图/并发/吞吐/峰值显存；CPU 为 FP16 图
  慢速参考；仅 fp16 的 CPU/CUDA，INT8/INT4 与 CUDA graph capture、显存测量、
  非 Windows 平台未实现。

### 1.2 独立增量更新 4B manifest

- 新增 `tools/vlm_m35/qwen3vl4bcuda/update_manifest.py`（幂等、原子写、LF）：
  仅在 manifest SHA 仍为 Phase 34 base `dfdd9225…` 时更新，把
  `model_version` 从 `1.0.0` 升为 `1.1.0`；把 fp16 variant 与
  `runtime_compat` 的已验证 EP 扩为 `["cpu","cuda"]`；重写 `ep_notes`
  如实记录 CPU/CUDA 双 EP 验证范围、INT8/INT4 与非 Windows 未实现；
  新增 `vlm.validation.reports.fp16_L5_e2e_cuda` 摘要与
  `vlm.files["validation-report-fp16-cuda-L5-e2e.json"]`，并将报告副本复制
  进 artifact 根目录供生产 manifest 哈希校验。Phase 34 的报告摘要、
  export record 与全部图/blob/源文件哈希保持原值。
- 更新后 4B manifest：14,984 B，18 个声明文件，SHA-256
  `5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782`；
  报告副本 SHA-256 与仓库内冻结报告一致
  `671b352fc28c3cbb63c23a6f2b136549e7a95f67d5df5ff39dacd1c85c9e4306`。
- 同步放宽 Phase 34 `qwen3vl4bcheck` 的 EP 白名单断言为 `["cpu"]` 或
  `["cpu","cuda"]`，使 Phase 34 冻结报告门禁在新 manifest 下仍可通过，
  且未改动 Phase 34 报告/测试锁定 SHA。

### 1.3 纯 Go 门禁与 CI

- 新增 `tools/vlm_m35/qwen3vl4bcudacheck/{main.go,main_test.go}`：顶层
  `DisallowUnknownFields()` + 尾部 JSON 拒绝；校验报告 schema/type/method/
  时间/base manifest SHA、模型与 fixture 身份/哈希、CUDA 与 CPU baseline
  的 execution/validation/benchmark 全部字段、中位数重算与 limitations
  披露；支持 `-expected-sha256`、`-manifest`、
  `-expected-manifest-sha256`。传入 manifest 时绑定 4B 身份/能力/文本几何/
  图 variant/阈值/Phase 34 报告摘要/新增 CUDA 报告摘要/18 个声明文件与
  10 个源文件。
- 测试覆盖：冻结报告 SHA 锁定、35 项报告 mutation、封闭 schema/尾部
  JSON、expected SHA 错误、27 项 manifest 绑定 mutation，以及本地 4B
  manifest 存在时的 SHA `5d71b019…` 锁定与真实绑定。
- `.github/workflows/ci.yml` 在 Phase 34 后新增 Phase 35 步骤：报告缺失
  skip；存在时以 `-expected-sha256 671b352f…4306` 锁定；4B manifest 存在
  时追加 `-manifest ... -expected-manifest-sha256 5d71b019…d782`，缺失时
  仅做报告自洽校验。

## 2. 实测结果

冻结报告 `tools/vlm_m35/out/cuda-report-fp16-L5-e2e.json`（6,688 B，
SHA-256 `671b352fc28c3cbb63c23a6f2b136549e7a95f67d5df5ff39dacd1c85c9e4306`，
`generated_at=2026-12-31T06:21:22Z`，`pass=true`）：

| 项目 | CUDA（ExecutionRequireGPU） | CPU baseline（ExecutionCPUOnly） |
|---|---|---|
| EP 断言 | `strict_ep=true`、CUDA 初始化、vision/decoder=cuda、embed=cpu | `strict_ep=false`、CUDA 未初始化、三子图 cpu |
| session init（含哈希） | 11.426087 s | 40.714961 s |
| 验证性 tokens | `[1986, 2168, 7952]`（exact=true） | `[1986, 2168, 7952]`（exact=true） |
| prompt/image/generated | 86 / 70 / 3 | 86 / 70 / 3 |
| prefill chunks / finish | 1 / `max_new_tokens` | 1 / `max_new_tokens` |
| 验证性 prefill / decode / wall | 72.7176 ms / 72.9587 ms / 0.192371 s | 9479.9308 ms / 3583.7315 ms / 18.39702 s |
| 3 次 benchmark 中位数 wall | 0.148907 s | 13.35528 s |
| 3 次 benchmark 中位数 prefill | 52.677 ms | 6627.3526 ms |
| 3 次 benchmark 中位数 decode | 72.0145 ms | 2508.6614 ms |

- 复现命令（本机 GPU 环境）：

```bash
export PATH="/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.9/bin:$PATH"
export RAVEN_ORT_LIB_PATH="E:/study-place/Davidche/2026/raven/lib/onnxruntime-win-x64-gpu_cuda12-1.32.0/lib/onnxruntime.dll"
go run ./tools/vlm_m35/qwen3vl4bcuda \
  -model-dir models/vlm/qwen3-vl-4b-onnx \
  -ort-lib "$RAVEN_ORT_LIB_PATH" \
  -repeat 3
python tools/vlm_m35/qwen3vl4bcuda/update_manifest.py
go run ./tools/vlm_m35/qwen3vl4bcudacheck \
  -report tools/vlm_m35/out/cuda-report-fp16-L5-e2e.json \
  -expected-sha256 671b352fc28c3cbb63c23a6f2b136549e7a95f67d5df5ff39dacd1c85c9e4306 \
  -manifest models/vlm/qwen3-vl-4b-onnx/manifest.json \
  -expected-manifest-sha256 5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782
go run ./tools/vlm_m34/qwen3vl4bcheck \
  -report tools/vlm_m34/out/validation-report-fp16-L5-e2e.json \
  -expected-sha256 c1eb99ec3dbdf4aafa49d35e3972a7b8f83b07a20df3baa2bd42b792bd807cff \
  -manifest models/vlm/qwen3-vl-4b-onnx/manifest.json
go test -count=1 ./tools/vlm_m34/qwen3vl4bcheck ./tools/vlm_m35/qwen3vl4bcudacheck
```

- 补充本地生产 loader 验证（非冻结报告范围）：`vision/qwen3vl` 对更新后 manifest 以 `SkipFileHashVerify=false` 创建 CUDA 引擎，11.38 s 通过，`ModelArtifactID` 结尾绑定 `#manifest-sha256:5d71b019…`，`strict_ep=true`、`CUDAInitialized=true`。
- 结果解释边界：CUDA benchmark 中位数 wall（含 prefill+decode+采样）约
  0.149 s 仅代表该 64×96 单图、86 prompt token、3 generated token 的
  短序列场景，不是吞吐/长上下文/显存基准；CPU baseline 使用 FP16 图在
  CPU 上执行，仅作对拍与相对参考，不代表优化后的 CPU 部署性能。

## 3. 改动文件与边界

- 新增 `tools/vlm_m35/qwen3vl4bcuda/{main.go,update_manifest.py,
  fixtures/small_96x64.png}`、`tools/vlm_m35/qwen3vl4bcudacheck/
  {main.go,main_test.go}`、冻结报告
  `tools/vlm_m35/out/cuda-report-fp16-L5-e2e.json`。
- 小改 `tools/vlm_m34/qwen3vl4bcheck/main.go`（EP 白名单兼容 Phase 35
  更新 manifest；Phase 34 报告 SHA 测试不变）。
- 新增 ADR 0036、本报告、`doc/adr/README.md` 行、`doc/todo.md` Phase 35
  注记与 `.github/workflows/ci.yml` Phase 35 门禁步骤。
- 4B artifact 位于仓库外 `models/vlm/qwen3-vl-4b-onnx/`，仅更新其
  `manifest.json` 并新增报告副本；未改动 2B manifest（SHA 仍 `671924b9…`）、
  `graph_contract_version=3`、2B/4B 任何模型/ONNX/权重/blob、M6 golden/
  阈值、Phase 1–34 冻结报告、`tools/vlm_m1` 源码、`vision/` 生产代码、
  `tools/vlm_m5/out/phase2{2,3,4}_sha256sums.txt` 或 m5/m6 源码哈希引用
  文件；`tools/vlm_m35` 不在 m5/m6 ROOTS 内。

## 4. 下一阶段未实现任务（截至 Phase 35）

1. **4B INT8/INT4 量化变体与完整性能基准**：当前仅验证 FP16 的 CPU+CUDA；
   4B INT8/INT4 导出/校验、CUDA graph capture、长上下文 prefill、多图、
   并发吞吐、峰值显存与跨平台基准仍未实现，需要新变体与新报告（涉及
   manifest 再次 bump 时须同步重签门禁）。
2. **4B 任务能力与质量评测**：4B 为通用 Instruct checkpoint，无
   mask_decoder、无 `<OBJ>`/WeVisOne box/ref token；当前仅声明
   `image_qa` 并只做了单 fixture 3 步 greedy parity。真实图像问答质量、
   OCR/Counting/VQA/Referring 等任务与人工标注 benchmark 仍缺数据集与
   能力签署。
3. **混合 CUDA mask decoder 图级/模型级优化与官方 batch 语义**：Phase 31
   实测单 mask CPU 解码 18.18 s、占 segmentation total 约 96.5%；该瓶颈
   与官方 `decoder_batch_size=16` 分块语义仍需模型级工作/重导出与冻结
   报告重签（主要影响 2B WeVisOne artifact，4B 无 mask decoder）。
4. **完整人工标注数据集与能力签署**：完整 5000 图 COCO benchmark、官方
   mask AP/AR、全部 80 类、OCR、Referring、Counting-points、VQA、Matting
   仍缺人工 GT/资产与签署；现有对象级人工标注评测仅为单类别小规模 smoke
   与既有 VLM-vs-YOLO 伪参考。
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
