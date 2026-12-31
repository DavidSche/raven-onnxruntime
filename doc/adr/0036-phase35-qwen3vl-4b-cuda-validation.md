# ADR 0036: Qwen3-VL-4B FP16 CUDA EP 验证、CPU/CUDA 对拍与独立证据报告

- **状态**：Accepted
- **日期**：2026-12-31
- **适用阶段**：Phase 35（落地 Phase 34 §4 第 1 项中的 4B CUDA EP 验证部分）

## 背景

Phase 34 自建导出了 Qwen3-VL-4B-Instruct FP16 ONNX 制品并用 Python
`onnxruntime==1.32.0` 的 **CPUExecutionProvider** 完成 L1–L5 对拍，写入
`models/vlm/qwen3-vl-4b-onnx/manifest.json`（SHA-256
`dfdd92258192bd83660586d080a5904a5bdd64b41fb481673ae359f47adb0531`）。
当时 `verified_execution_providers=["cpu"]` 且 `runtime_compat.ep_notes`
明示 CUDA 未验证；Phase 34 冻结报告（SHA-256 `c1eb99ec…807cff`）与
`qwen3vl4bcheck` 又要求该 manifest 的 `verified_execution_providers`
精确等于 `["cpu"]`。

本轮本机环境（Windows x64 + RTX 4070 Ti 12 GiB + ORT GPU DLL 1.32.0）具备
CUDA EP 条件，但 Python venv 的 `onnxruntime` 只编译了
`AzureExecutionProvider`/`CPUExecutionProvider`，无法在 Python 侧跑
CUDA；因此 CUDA 验证必须走 Go `vision/vlm` + 外部 GPU
`onnxruntime.dll`。同时不能改写 Phase 34 冻结报告、不能破坏 2B
manifest/报告或第 1–34 阶段任何冻结哈希。

## 决策

### 1. 独立新增 Phase 35 报告，不重写 Phase 34 报告

- 新增 `tools/vlm_m35/qwen3vl4bcuda`，以 Go 运行时在真机 GPU 上执行
  Phase 34 的同一个 FP16 制品，产出**独立**冻结报告
  `tools/vlm_m35/out/cuda-report-fp16-L5-e2e.json`；Phase 34 报告
  `tools/vlm_m34/out/validation-report-fp16-L5-e2e.json` 保持字节不变。
- runner 开头强制断言当前 manifest SHA-256 等于 Phase 34 base
  `dfdd9225…`，否则 fatal 并提示必须从 Phase 34 base manifest 重新生成
  Phase 35 报告；报告内 `base_manifest_sha256` 与
  `model.base_manifest_sha256` 均记录该 base。
- 生成报告后再由
  `tools/vlm_m35/qwen3vl4bcuda/update_manifest.py` 幂等更新 4B manifest：
  仅把 `model_version` 从 `1.0.0` 升到 `1.1.0`，把
  `quantization.variants.fp16.verified_execution_providers` 与
  `runtime_compat.eps_verified` 扩为 `["cpu","cuda"]`，重写
  `runtime_compat.ep_notes` 说明 CPU/CUDA 双 EP 验证范围及 INT8/INT4 与
  非 Windows 平台仍未实现，新增
  `vlm.validation.reports.fp16_L5_e2e_cuda` 摘要和
  `vlm.files["validation-report-fp16-cuda-L5-e2e.json"]`（SHA-256/字节），
  并把报告副本复制进 artifact 根目录供生产 manifest 哈希校验；不修改
  任何图/blob/权重/源文件/Phase 34 报告摘要。
- 4B manifest 更新后 SHA-256 为
  `5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782`
  （14,984 B，18 个声明文件，全 LF）。
- 同步放宽 `tools/vlm_m34/qwen3vl4bcheck` 对 4B manifest 的
  `verified_execution_providers`/`eps_verified` 断言：接受 `["cpu"]`
  （Phase 34 原 manifest）或 `["cpu","cuda"]`（Phase 35 更新 manifest），
  以保留 Phase 34 冻结报告/门禁在两种 manifest 状态下的可通过性；未修改
  Phase 34 冻结报告、`tools/vlm_m1` 或任何冻结源码哈希引用文件。

### 2. 固化 fixture 与 CPU/CUDA 对拍规则

- fixture 为 Phase 34 冻结 `small_96x64`：`np.random.default_rng(20261234)`
  生成的 64×96×3 uint8 随机图，PNG 固化在
  `tools/vlm_m35/qwen3vl4bcuda/fixtures/small_96x64.png`
  （SHA-256 `c5d4fa12c6cbdd8d6b005c2d1cce889ff589decfe3979760a34de2c5106beb3e`）
  并通过 `//go:embed` 打包；每次运行解码 PNG 后校验 raw RGB SHA-256
  `68610c152ba70d29e1dae1e9ac192f191612870d31cbb97e81fa226b35112bbc`。
- prompt 固定 `"What is in this image?"`，必须显式设置
  `qwen3vl.Config.SystemPrompt=""` 才能复现 Phase 34 的 86-token prompt；
  `SkipFileHashVerify=false` 开启 manifest/文件哈希校验；显式设置
  `cfg.OnnxRuntimeLibPath` 指向仓库外 GPU ORT DLL（`vlm.DefaultConfig()`
  不读取 `RAVEN_ORT_LIB_PATH`）。
- 依次运行 CUDA（`ExecutionRequireGPU`）与 CPU（`ExecutionCPUOnly`）：
  每个 provider 先跑 1 次验证性推理（`MaxNewTokens=3, Temperature=0`），
  再跑 `-repeat`（默认 3）次 benchmark；CPU 侧在 CUDA 证据产出后释放
  session 并 `debug.FreeOSMemory()`。Pass 要求两 provider：
  - `ModelArtifactID` 后缀为 `#manifest-sha256:dfdd9225…`，
    `variant=fp16`、`activation_dtype=float16`、
    `graph_contract_version=3`、ORT 版本 `1.32.0`；
  - CUDA：`policy=require_gpu`、`provider=cuda`、`cuda_initialized=true`、
    `strict_ep=true`、`vision=decoder=cuda`、`embed=cpu`；CPU：
    `policy=cpu_only`、`provider=cpu`、`cuda_initialized=false`、
    `strict_ep=false`、三子图均 `cpu`；
  - tokens 精确等于 Phase 34 冻结序列 `[1986, 2168, 7952]`，且
    `PromptTokens=86`、`ImageTokens=70`、`GeneratedTokens=3`、
    `PrefillChunks=1`、`FinishReason=max_new_tokens`；
  - validation 与全部 benchmark run 的 prefill/decode/wall 时长均为正，
    benchmark 中位数由 runs 以 6 位小数舍入重算核对。
- 失败时不写报告；成功时缩进 JSON + 末尾 LF 落盘并打印 report SHA-256。
- 报告 limitations 如实声明：单 fixture/3 token 非完整评测；冷 session
  单机单图，未测长上下文、多图、并发、吞吐和峰值显存；CPU 基线是 FP16
  图在 CPU 上的慢速参考；仅 fp16 的 CPU/CUDA，INT8/INT4、CUDA graph
  capture、显存测量和非 Windows 平台未实现；hash verification 开启且
  `session_init_seconds` 含建 session 与文件哈希，benchmark 为 session 内
  预热后执行。

### 3. 纯 Go 门禁、mutation 测试与 CI

- 新增 `tools/vlm_m35/qwen3vl4bcudacheck`：`DisallowUnknownFields()` 顶层
  封闭 schema 并拒绝尾部 JSON；校验 schema/report_type/method/RFC3339
  时间、base manifest SHA、model/fixture 身份与哈希、两 provider 的
  execution/validation/benchmark 全部字段与中位数重算、limitations
  数量及 INT8/INT4 披露。支持 `-expected-sha256`、`-manifest`、
  `-expected-manifest-sha256`；传入 manifest 时断言其仍为
  `model_version=1.1.0`、`verified_execution_providers`/
  `eps_verified=["cpu","cuda"]`、`mask_decoder` 不存在、能力仅
  `image_qa`、`obj_token_id=-1`、Phase 34 报告摘要不变，新增
  `fp16_L5_e2e_cuda` 摘要（路径/SHA/字节/levels/precision/script/schema/
  provider/ORT/时间/greedy_exact/e2e_steps）与 18 个 `vlm.files`、10 个
  源文件。
- `main_test.go` 覆盖冻结报告 SHA 锁定、35 项报告 mutation、封闭 schema/
  尾部 JSON、expected SHA 约定，以及 27 项 manifest 绑定 mutation；本地
  manifest 存在时校验其 SHA `5d71b019…` 并通过真实绑定。
- `.github/workflows/ci.yml` 在 Phase 34 步骤之后新增 Phase 35 步骤：
  报告缺失 skip；存在时以 `-expected-sha256
  671b352fc28c3cbb63c23a6f2b136549e7a95f67d5df5ff39dacd1c85c9e4306`
  锁定报告，4B manifest 存在时追加 `-manifest ... -expected-manifest-sha256
  5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782`
  （缺失时仅自洽校验）。

## 结果

- 冻结报告 `tools/vlm_m35/out/cuda-report-fp16-L5-e2e.json`：6,688 B，
  SHA-256 `671b352fc28c3cbb63c23a6f2b136549e7a95f67d5df5ff39dacd1c85c9e4306`，
  `generated_at=2026-12-31T06:21:22Z`，`pass=true`。
  - CUDA：`strict_ep=true`、`CUDAInitialized=true`、vision/decoder=cuda、
    embed=cpu；session init 11.426087s（含哈希校验）；验证性推理
    tokens `[1986, 2168, 7952]`、prefill 72.7176ms、decode 72.9587ms、
    wall 0.192371s；3 次 benchmark 中位数 wall 0.148907s、prefill
    52.677ms、decode 72.0145ms。
  - CPU baseline：`StrictEP=false`、`CUDAInitialized=false`、三子图
    cpu；session init 40.714961s；验证性推理 tokens 相同、prefill
    9479.9308ms、decode 3583.7315ms、wall 18.39702s；3 次 benchmark
    中位数 wall 13.35528s、prefill 6627.3526ms、decode 2508.6614ms。
  - 两 provider 的 tokens、prompt/image/generated token 计数、
    prefill chunk 与 finish reason 全部一致。
- 4B manifest 更新为 `model_version=1.1.0`，SHA-256
  `5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782`，
  17→18 个声明文件；报告副本
  `models/vlm/qwen3-vl-4b-onnx/validation-report-fp16-cuda-L5-e2e.json`
  与仓库内冻结报告字节一致。
- 补充本地生产 loader 验证（非冻结报告范围）：以 `vision/qwen3vl` 对更新后 4B manifest 执行 `SkipFileHashVerify=false` 的 CUDA `New` 冒烟，11.38 s 通过，`ModelArtifactID` 绑定新 manifest SHA `5d71b019…` 且 `strict_ep=true`/CUDA 初始化，证明新增报告副本纳入生产哈希校验后仍可加载。
- 未改动 2B manifest（SHA 仍 `671924b9…`）、`graph_contract_version=3`、
  2B/4B 任何 ONNX/权重/blob、M6 golden/阈值、Phase 1–34 冻结报告、
  `tools/vlm_m1` 源码、`vision/` 生产代码或 `tools/vlm_m5/out/phase2{2,3,4}_sha256sums.txt`
  引用的文件；`tools/vlm_m35` 不在 m5/m6 源码哈希 ROOTS 内。
