# Phase 25 遗留任务收口与取证报告（2026-12-30）

- 范围：Phase 24 §5 中可离线/本地完成的遗留项，以及 Phase 24/25 之间新增的
  manifest safety envelope、预处理 Pillow 契约 parity、平台扩展口径、CoreML
  ANE hint 覆盖与代码评审遗留复核。
- 约束：**不修改当前冻结模型制品/manifest/ONNX 图/权重/M6 golden/阈值**；
  保持既有 manifest-bound 冻结报告全部可离线通过门禁。

## 1. 本轮完成项

### 1.1 Tokenizer 显式 fallback API 复核（关闭）

`vision/tokenizer` 的 `AcquireOrPlaceholder`（缓存优先、显式允许 placeholder
fallback）与 `LoadCachedOnly`（严格缓存、无 fallback）已落地，唯一运行期
caller 为 `vision/internal/gdinotext/textencoder.go`；`vision/vlm/tokenizer`
以 `tokenizer.json` 为唯一事实源，保留 `TestTokenizerGolden` 与
`TestTokenizerFuzzParity`。本阶段补 `tools/vlm_m0/go_tokenizer_proto/main_test.go`
并接入 CI（独立 module 的 trie 最长匹配、byte-unicode 双射、NFC/切片相等、
added-token 分段），原型不再无测试裸奔。生产 tokenizer 的 golden/fuzz 契约
未改变。

### 1.2 `MaskThreshold` 迁入 `ModelConfig`（关闭，raven-go）

兄弟仓库 `/e/study-place/Davidche/2026/raven/raven-go` 已完成 8 个层级 /
9 个文件改造：`config`/`yolo26`/API/store/scanner、sqlite 迁移 V29 与
postgres 迁移 V16、测试夹具同步列；语义保持 `0 = 使用引擎默认 0.5`，
旧配置兼容。该仓库当前仅有 `7390cd5 Initial commit`，其余源码处于未跟踪
工作树状态，按“不夹带无关大提交”原则未在本次代提交；改动仍完整保留在
`raven-go` 工作树，待维护者按仓库基线统一提交。

### 1.3 manifest `vlm.safety` envelope 与运行时安全边界（关闭）

- Go：`vision/vlm/manifest.go` 新增可选 `vlm.safety`
  `{max_image_pixels,max_visual_tokens,max_text_len,max_new_tokens}` 与
  `validateSafetyManifest`；`vision/vlm/safety.go` 的 `resolveSafetyLimits`
  将 manifest 声明作为权威上界，声明超出内置推荐值/相互不一致时 fail-closed；
  旧制品无 `safety` 块时回落到推荐默认值（与当前制品标定一致）：
  `1216×1216=1478656`、`1444`、`8192`、`4096`。新增
  `TestResolveSafetyLimitsManifestDeclaration` / `TestValidateSafetyManifest`。
- Python：`tools/vlm_m1/_common.py` 定义同一组常量，
  `07_write_manifest.py` 写出可选 `safety`（位于 `capabilities` 前），
  `08_verify_artifact.py` 校验已声明 `safety` 的字段与一致性。
- **关键取舍（保留旧 manifest SHA）**：重签带 `safety` 块后 manifest SHA-256
  从 `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188` 变为
  `3dc949fe2b910a766f3cd783b66a126b7ec522fb6d6fbfc0437345e5ea91f877`，
  导致所有绑定 manifest provenance 的冻结报告（`m5_ort_dll_matrix.json`、
  `phase12_performance_fp16.json`、`phase13/15/16/18_crossval.json` 以及
  `.ci-report-archive`/ADR/报告中的 `artifact_id`）全部校验失败。已验证：
  去掉 `safety` 并保持原 `git_head=1aecd455…` 可逐字节复现旧 SHA
  `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`。因此本轮将**当前冻结 manifest 恢复为旧 SHA**，
  以保持 Phase 1–24 全部冻结 provenance 可复验；Go 运行时对无 `safety` 块
  使用同一组推荐默认值，实际安全边界等价。未来重新导出制品时
  `07_write_manifest.py` 会自动写入 `safety` 块，并要求同步更新所有绑定报告。
- 验证：`08_verify_artifact.py` → `pass: true`、`declared_files=29`；
  `ortmatrixcheck`/`benchcheck`/`crossvalcheck`（v1/v2/v3/v4）全部通过。

### 1.4 Phase 25 预处理 Pillow 契约 parity 取证与门禁（关闭）

- 新增 `tools/vlm_m25/prepsha/main.go`（读 manifest `vlm.image_processor`
  覆盖 `imageproc.DefaultConfig()`，输出 `grid_thw`/`pixel_shape`/float32 LE
  SHA-256，并支持 `-dump-dir` 导出逐 case 原始字节）、
  `tools/vlm_m25/01_preprocess_parity.py`（设计契约 Pillow BICUBIC + 融合
  float32 normalize + Qwen patch packing、官方 HF 5.12.1
  `Qwen2VLImageProcessor`/torchvision backend、结构 grid/shape 三路对比，
  并做 decode-isolated 复算）。
- 冻结报告：`tools/vlm_m25/out/phase25_vlm_preprocess_parity.json`
  （schema `m25-vlm-preprocess-parity-v1`，SHA-256 `b266b215bb38700f0b2b07658f122e271d0efb7ce0f5407259a9cd9c06496888`，
  `manifest_sha256=671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`）。覆盖 8 个 M1 fixture PNG + 12 张
  bench200 真实 JPEG，确定性按 `(w,h)` 抽样。
- 结果：`cases=20`、`shape_and_grid_matches=20/20`、
  `pillow_contract_exact_matches=20/20`（decode 隔离后逐字节相等）、
  `fixture_hf_default_exact_matches=8/8`、`all_shapes_and_pillow_contract_exact=true`。
  HF 默认整链路残差：
  `max_abs=0.2509803920984268`、`max_mean_abs=0.003590366618469531`、
  `min_cosine=0.9998616425641681`；decode 隔离后
  `max_abs=0.01568630337715149`、`max_mean_abs=4.178065415163299e-05`。
  Go 与 Pillow 契约全链路 `max_mean_abs=0.003584383148228139`、
  `min_cosine=0.9998617560082892`（差异来自 Go stdlib JPEG IDCT 与
  libjpeg 的一位码值舍入；decode 隔离后为 0）。
- 处置：`decision.go_pipeline_changed=false`。Pillow 是设计文档 §5.1.2
  的数值参考，Go pipeline 不改；HF torchvision 后端的抗锯齿 resize 与
  libjpeg IDCT 移植成本高且残差远低于下游 L1 容差。回归预算写入
  `decision.tolerance` 并由新增纯 Go 门禁
  `tools/vlm_m25/preprocesscheck` 强制：shape/grid 全 exact、
  Pillow 契约 decode-isolated 全零残差、HF 整链路
  `max_mean_abs<=0.02`、`min_cosine>=0.999`、decode-isolated
  `max_abs<=0.02`；`go_pipeline_changed` 不得为 true。门禁已接入
  `.github/workflows/ci.yml`，带 mutation 单测。
- 工具/门禁 SHA-256：`01_preprocess_parity.py=9c99f692d6b31f35cf1ef7318fbbf732ad8b79ae8a9b7cbdd3fde05f30c834f6`、
  `prepsha/main.go=6ef957d42f22eecee4e6f13036555aba28865c90c5a3a237324ced3638d449f4`、`preprocesscheck/main.go=99f452443811c72b646c62c9a209824ea6b4043db2f8e5fa80c51780f463bfbb`。

### 1.5 磁盘清理（关闭）

删除 `../_vlm_m1/contract_v1_backup`（2.3M）、`../_vlm_m1/kv_scatter_backup`
（5.5M）、`../_vlm_m0/wheels`（1.8G）、`../_vlm_m1/debug_graphs`（8.0G）、
`../_vlm_m1/debug_graphs_fp16`（4.0G），共释放约 13.8G；
`raven-onnxruntime` 工作树约 535M。模型制品与冻结报告未触碰。

### 1.6 `runtime_compat.platforms` 扩展口径（关闭文档项）

`runtime_compat.platforms` 是**已验证运行时平台白名单**，不是交叉编译目标
列表；`vision/vlm/manifest.go` 启动校验要求当前 `GOOS/GOARCH` 映射平台在列
（`windows-x64` 等）。CI 的跨平台 `go build` 仅证明可编译，不代表目标平台
已完成 ORT/VLM 真实推理验证。新增平台（例如 `darwin-arm64`/`linux-x64`）
必须同时提供该平台 ORT DLL/动态库、真实制品 golden/CPU 路径证据（如有 GPU
则含 strict-EP 证据），再更新 manifest 并重签/provenance 对齐；在此之前
manifest 保持 `["windows-x64"]` 并在不匹配平台 fail-closed。本轮不改变该
策略，也不虚报未验证平台。

### 1.7 CoreML `ANEConversionHint` 作用域与无 EP 失败路径（关闭文档/测试项）

- `CoreMLProviderOptions` 三个键 `MLComputeUnits`/`ModelFormat`/
  `ANEConversionHint` 按 ONNX Runtime CoreML EP 的 provider option
  字符串键透传（generic `SessionOptionsAppendExecutionProvider`），空值省略，
  由 ORT 侧解释/校验；Go 不伪造枚举校验。
- 作用域限定 Apple/CoreML EP 构建：非 Apple 平台该 EP 未编译进运行时，
  `EnableCoreML` 返回 ORT 错误且不破坏 `SessionOptions`。单测
  `TestCoreMLProviderOptions_BuildKeyValues` 覆盖 nil/零值/全键/部分键顺序，
  `TestEnableCoreML_NoProviderFailsCleanly` 覆盖含 `ANEConversionHint` 的完整
  键值 marshal 与连续两次失败后 `Destroy()` 安全；Apple 成功路径保留
  `TestEnableCoreML_AppleSuccessPath`（无 Apple/CoreML 运行时自动 skip）。
  本机无 Apple 硬件，**不声称已完成 ANE 真机验证**，仅证明跨平台契约与
  fail-closed 行为。

### 1.8 代码评审遗留项复核（关闭复核项）

对 `doc/code_review_report.md`（v1.0，2026-06-25）8 项逐条复核：

1. 预处理重复：`vision/preprocess.go` + `vision/preprocess_square.go` +
   `vision/internal/modelutil` / `sam3util` 已统一，Phase 20–23 真实回归
   覆盖；剩余 `letterbox`/`depth`/`sam2` 属于结构差异或已有独立待办。
2. `yolo26/engine_pose.go` 错误路径 output 泄漏：已在早退前统一释放，
   Phase 20 复核确认。
3. `sam3` `fmt.Printf` 调试输出：当前 `vision/sam3`/`efficientsam3` 无残留
   `[SAM3` stdout 打印。
4. GroundingDINO placeholder tokenization：已改共享 `vision/internal/gdinotext`，
   README 中英文明确 `int64(rune)+1000` 限制与预缓存建议。
5. GroundingDINO/Grounded-SAM2 tokenization 复制：已抽取 `gdinotext`，两包
   仅薄封装，错误前缀与组件名保持。
6. 单元测试覆盖不足：Phase 20–24 增加大量纯 Go parity/契约/真实 CPU 回归
   与 v1–v4 冻结门禁（CI 全覆盖）。
7. 模型路径配置分散：生产默认路径仍集中在 `internal/modelpath` 与各模型
   `DefaultConfig`，属可维护性增强项而非功能缺陷，保留到下一阶段统一模型
   资产目录/路径策略。
8. EdgeCrafter pose 关键点置信度：模型本身不输出 keypoint confidence，
   当前固定 `Score=1.0` 为已知模型能力限制；保留记录，不伪造置信度。

结论：评审 1–6 已关闭，7–8 为明确的非阻塞后续/模型能力限制，不再作为
“未复核”项悬挂。

## 2. 校验摘要

- `go test ./vision/vlm/... ./vision/wevisone ./vision/qwen3vl ./tools/vlm_m5/... ./tools/vlm_m15/... ./tools/vlm_m16/... ./tools/vlm_m18/... ./tools/vlm_m21/... ./tools/vlm_m23/... ./tools/vlm_m24/... ./tools/vlm_m25/... ./ort`
- `go test ./tools/vlm_m0/go_tokenizer_proto`
- `go run ./tools/vlm_m25/preprocesscheck tools/vlm_m25/out/phase25_vlm_preprocess_parity.json`
- `08_verify_artifact.py`、`ortmatrixcheck`/`benchcheck`/`crossvalcheck` 绑定当前
  manifest SHA 全部通过
- CUDA 四组合 golden 复核（cuda12/cuda13 × fp32/fp16）此前均已通过并记录
- 未修改模型/ONNX 图/权重/manifest/`phase13–18` 冻结报告。

## 3. 下一阶段未实现任务（截至 Phase 25）

1. **混合 CUDA mask decoder 图级/模型级优化与 chunk 语义边界**：Phase 19
   已定位高 Q 内存根因并加 OOM 分类，但 Q>=6 超线性与图级根治未做。
2. **真实人工标注数据集与能力签署**：mask/OCR/Referring/Counting/VQA 仍缺
   人工 GT 签署（现有 mask 指标是 VLM-vs-YOLO 伪参考）。
3. **Qwen3-VL-4B 全链路**：阻塞，无 4B ONNX 导出资产。
4. **CUDA 量化复评**：阻塞，需要 GPU 上全量 M6 golden/阈值/评测重跑并
   bump manifest/graph-contract 版本。
5. **正式任务 API 与 manifest 签署**：任务层契约/签署流程未完成；下一版
   制品 bump 时应写入 `vlm.safety` 并同步重签所有 manifest-bound 报告。
6. **评测工程化**：llama.cpp 基线（无 `llama-cli`/`*.gguf`）、更多 YOLO/
   分割变体与端到端数据集流水线仍缺资产/基础设施。
7. **健壮性与平台扩展剩余项**：`runtime_compat.platforms` 策略已文档化，
   但 `darwin-arm64`/`linux-x64` 尚无真实 ORT/VLM 运行时验证；Apple
   CoreML/ANE 真机成功路径未验证；`vision/preprocess` 剩余 `sam2`
   归一化/upscale 去重与 `groundingdino`/`groundedsam2`/`efficientsam3`
   资产回归仍未做；`tools/vlm_m5/out/m5_detection.json` 门禁引用的旧文件名
   不存在（实际为带尺寸后缀的 4 份报告），待统一命名/门禁引用。
8. **`MaskThreshold` 迁入 `ModelConfig`**：已在 raven-go 工作树完成实现与
   迁移/测试，待 raven-go 仓库基线统一提交推送（非阻塞本仓库）。
9. **代码评审遗留项**：1–6 已复核关闭；7（模型路径配置统一）与 8
   （EdgeCrafter pose 关键点置信度模型限制）保留为下一阶段增强/已知限制。

高分辨率/多模态安全边界本身已关闭：`resolveSafetyLimits` +
`checkImageEnvelope` + `MaxNewTokensLimitError`/`ImagePixelLimitError`/
`VisualTokenLimitError` 已接入 `Engine.Generate`（预处理/视觉推理前拒绝），
单元边界测试与真实模型 golden 拒绝路径（`engine_real_test.go`）均已覆盖。
