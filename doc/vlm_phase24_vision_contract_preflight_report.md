# Phase 24 报告：视觉子模型 ONNX 图 I/O 契约预检与 DA3 静态输入 fail-fast

- 日期：2026-12-30
- 关联 ADR：`doc/adr/0025-vision-model-contract-preflight-and-da3-static-input.md`
- 阶段目标：在不修改模型/图/权重/manifest 的前提下，把 Phase 23 真实探查发现
  的视觉子模型契约不匹配、子模型路径静默缺失与 DA3 静态输入形状冲突，收敛为
  **构造期只读预检 + 类型化错误 + 真实 CPU 回归基线**。

## 1. 本阶段完成内容

1. **`vision/internal/onnxmeta/graphio.go`**：新增只读 `GraphIO` 解析
   （`TensorInfo{Name,Dims,ElemType}`、`GraphIO.Input/Output`、
   `ParseGraphIO`、`ParseGraphIOFile`），仅导入标准库 `os`；解析
   `ModelProto.graph` 的 input/output 名称、维度与 elem_type，符号维记为
   `-1`；截断/畸形字节安全停止且不 panic。
2. **`vision/internal/modelutil/onnx.go`**：新增类型化
   `GraphContractError`、`CheckGraphIOContract` 与
   `ParseONNXFirstInputShape`；缺失名称返回类型化契约错误，文件不可读/畸形
   返回底层错误而不误报契约不匹配；依赖集合不扩张。
3. **子模型路径与构造期契约预检**：`sam2`/`sam3`/`efficientsam3` 的
   `resolveSubModelPaths` 显式报缺 manifest 条目或候选文件不存在（错误提示
   `candidate files`），`NewEngine` 在创建任何 ORT 会话前预检必需输入/输出
   名称并用组件前缀包装；sam2/sam3/efficientsam3 候选名兼容导出命名
   （sam2 `vision_encoder.onnx`/`prompt_encoder_mask_decoder.onnx`，sam3
   `sam31_*`，eff `efficientsam3_*`）；sam3 保留 vision 输入 `images`，
   efficientsam3 为 `image`。
4. **DA3 静态输入形状校验**：`NewEngine` 解析第一输入 5D 形状并记录静态
   H/W，非 5D 与解析失败均有明确错误；新增导出哨兵
   `ErrStaticInputMismatch`，预处理得到 `newW/newH` 后在不匹配时返回包含
   模型尺寸/原图尺寸/计算尺寸的类型化错误（`errors.Is` 可判定）。
5. **真实回归工具与门禁**：新增 `tools/vlm_m24/visionreg`（schema
   `m24-vision-regression-v1`，5 个 CPU case）与 stdlib-only
   `tools/vlm_m24/visionregcheck`（重算结构/语义不变量、36 个变异测试、
   退出码 0/1/2）；新增 `examples/depth_anything3_test.go` 非方形拒绝与方形
   518×518 真实路径（仍由 `RUN_DEPTH_ANYTHING3_E2E=1` 门控）。
6. **单测与回归覆盖**：`onnxmeta` GraphIO 截断/文件、`modelutil` 契约/缺失
   文件/首输入拷贝、sam2/sam3/efficientsam3 路径回退与 legacy 拒绝、DA3
   `validateStaticInputShape` 6 场景（静态方形匹配/动态放行/800×534→518×336/
   1280×720→518×280/单侧动态/高度不匹配）。

## 2. 真实 CPU ONNX 回归结果

命令（ORT 1.32.0 CPU provider，DLL 来自 CUDA13 构建）：

```
RAVEN_ORT_LIB_PATH=.../onnxruntime.dll go run ./tools/vlm_m24/visionreg \
  -models models -examples examples -out .../phase24_vision_regression.json
```

| case | 结果 | 关键观测 |
|---|---|---|
| `da3_square_static_ok` | PASS | 518×518 渐变图 → depth/conf 各 268,324 值，无 NaN/Inf，518×518，输出 SHA-256 `4c198409…86c437` |
| `da3_nonsquare_rejected` | PASS（预期拒绝） | `examples/test.png` 800×534→518×336，`errors.Is(ErrStaticInputMismatch)=true`，错误含 `518x518`/`518x336` |
| `sam2_person_point` | PASS | 1280×720，前景点 (320,240)，score≈0.900465，非零 mask 419,700 像素，1280×720 mask 921,600 像素 |
| `sam3_legacy_rejected` | PASS（预期拒绝） | `models/sam3/sam3_image_encoder.onnx` 缺 `images` 与 `fpn_feat_0/1/2,fpn_pos_2`，以 `vision encoder model contract mismatch` 拒绝；未创建 ORT 会话 |
| `sam31_person_box` | PASS | 1280×720，box (300,80)-(650,700)，score≈0.920213，非零 mask 51,697 像素，mask 921,600 像素 |

- 冻结报告：`tools/vlm_m5/out/phase24_vision_regression.json`（7,173 B / 195 LF /
  SHA-256 `ae5b348c20a281c0bef3ea23e4c74f417e6e5840608c172b01b465f00107541d`）。
- `visionregcheck`：`passed=1 failed=0`；两次独立重跑由
  `Temp/phase24_compare.py` 验证除 `generated_at`/`predict_ms` 外全部核心字段
  完全一致（含模型/输入/输出哈希、mask 非零数、分数、拒绝错误文本）。
- 模型 SHA-256（报告内）：DA3 `7e530df7…`（100,535,138 B）；sam2 encoder
  `cd26d8b4…`（467,440 B）/decoder `6745c161…`（213,114 B）；sam3 legacy
  encoder `c6f3769e…`/language `b3b46593…`/decoder `bbc216db…`；sam31 vision
  `f6bad515…`（1,876,084,327 B）/text `ee5166a7…`（1,413,350,995 B）/decoder
  `3c69c72f…`（130,577,090 B）。

## 3. 验证与证据

- 单元与工具测试：`go test -count=1 ./vision/internal/onnxmeta
  ./vision/internal/modelutil ./vision/sam2 ./vision/sam3
  ./vision/efficientsam3 ./vision/depth_anything3 ./tools/vlm_m24/...` 全绿；
  `vision`/`ort` 既有测试与 `tools/vlm_m13|m15|m16|m18|m21|m23` 纯 Go 测试全绿。
- 质量门：显式文件列表 `gofmt -l` 无输出、`go vet` 通过、
  `golangci-lint run` `0 issues.`、`go build ./...` 通过。
- 导入边界：`vision/internal/onnxmeta` 仍只导入标准库 `os`；
  `vision/internal/modelutil` 依赖集合保持 `onnxmeta` + `image`,`image/color`,
  `math`,`strconv`,`strings`（无新增第三方/内部包）；`vision` 根不导入
  `vision/internal/`；`vision/wevisone` 不导入 `vision/qwen3vl`；`ort` 不导入
  `vision`；`tools/vlm_m21`/`m23`/`m24` 不包含 `vision/internal/` 导入。
- 回归门：v1–v4 crossval 门禁在冻结报告上通过；Phase 21/22 等历史快照按既定
  选择性排除列表 `sha256sum -c` 通过；`manifest.json` SHA-256 保持
  `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`、
  `graph_contract_version=3` 未变。
- 完整校验日志：`tools/vlm_m5/out/phase24_validation.log`（`VALIDATION_FAIL=0`），
  校验和清单：`tools/vlm_m5/out/phase24_sha256sums.txt`。

## 4. 限制与明确未做项

- 未修改模型/ONNX 图/权重/manifest/M6 golden/阈值；未做 GPU 视觉回归。
- `efficientsam3` 无 `models/efficientsam3` 资产：路径解析、候选缺失与契约预检
  仅由单元测试覆盖，**未做真实推理**，不声称可用。
- legacy `models/sam3/*` 张量命名与引擎契约不兼容：已由构造期预检明确拒绝；
  当前可用的 SAM3 资产为 `models/sam31/*`（真实 CPU 回归已覆盖编码+解码）。
- DA3 仅原生 518×518 输入可执行；800×534 等非方形输入被
  `ErrStaticInputMismatch` 显式拒绝，仍需要模型导出修复或单独的几何/能力签署
  才能支持通用分辨率。
- 真实回归未覆盖 `sam2` 多 prompt/框路径、SAM31 多 prompt/文本 prompt、
  `Decode()` 图像封装路径或 CUDA provider；这些仍属后续真实模型扩展。
- 未修复：混合 CUDA mask decoder Q>=6 超线性/OOM；edgecrafter/dfine_seg
  batch 限制；groundingdino/groundedsam2 无模型资产；其余长期项。

## 5. 下一阶段及未实施任务（截至 Phase 24）

1. **混合 CUDA mask decoder 图级/模型级优化与 chunk 语义边界**：消除或重排
   `If_01905`、缩小 `cnn_image_size`、图内高分辨率 refine 分块/融合、
   INT8/QDQ/GPU 量化；任何模型/图/权重变更都需要完整 M6 golden/阈值/评测
   重跑 + manifest 版本/图契约 bump + 回滚路径；并评估 chunk=1 与官方
   batch=16 的 mask 语义/质量差异。
2. **真实标注数据集与能力签署**：中文 OCR、Referring、Counting、VQA/caption、
   人工标注 mask/alpha；重新评估 `RejectWholeImageBoxes`；counting 拒答/重试
   策略；`manifest vlm.capabilities.tasks` 仍仅 `detection/segmentation/ocr`；
   `ship.jpg` 49 幻觉框/300-token 截断未修复。
3. **Qwen3-VL-4B 全链路（阻塞：无 4B ONNX 导出）**：导出、manifest、L1–L5
   校验、Go CUDA strict-EP golden、VQA/caption 验收。
4. **高分辨率与多模态边界**：1216×1216 安全包络（`max_image_pixels=1478656`）
   在 vision 编码前拒绝 1280×1280+；峰值 GPU 显存与多图/视频支持需要 vision
   encoder 优化或新的显式 safety envelope + manifest 声明，并同步预检与基准
   报告。
5. **CUDA 量化复评**：QDQ/静态 INT8 或 CUDA MatMulNBits，在 2B/4B 上做任务
   指标对比与 manifest 变体签署，保留 FP16 回退。
6. **正式任务 API 与 manifest 签署**：point/referring/counting 正式方法、
   结果 schema、`count_box` 签署需数据集/能力证据。
7. **评测工程化剩余项**：llama.cpp 同配置参考基线（无 `llama-cli`/`*.gguf`，
   阻塞）；VLM 全链路端到端预处理字节级严格一致复验；R12 profiling/EP 分配
   统计文档整理；磁盘清理（`../_vlm_m1/contract_v1_backup/`、
   `../_vlm_m1/kv_scatter_backup/`、`../_vlm_m0/wheels`、
   `../_vlm_m1/debug_graphs`/`debug_graphs_fp16`）；更多 YOLO 变体/额外分割
   模型（复用同一 schema/门禁并保持 GT/缩放口径）。
8. **健壮性/平台扩展与剩余跨包清理**：`runtime_compat.platforms` 仅
   `windows-x64`；`SessionOptions.ANEConversionHint` 非 Apple 平台覆盖/验证；
   跨 ORT DLL 构建（cuda12/cuda13）的 CUDA strict-EP golden；剩余去重候选：
   `sam2` 的归一化/最近邻 upscale 与 `sam3` 不同；efficientsam3 真实推理回归
   （无资产，仅单测）；edgecrafter/dfine_seg 真实图 batch 限制（需模型导出/
   图修复，不可静默绕过）；groundingdino/groundedsam2 补齐模型资产后的真实
   推理回归；DA3 静态 518×518 导出与通用保比例预处理冲突（当前为显式拒绝，
   需导出修复或明确仅支持方形）。
9. **仓库遗留 TODO 项**：`doc/todo.md` 第 2 项 `MaskThreshold` 迁入
   `ModelConfig`（兄弟仓库 `../raven-go`，8 个层级 / 9 个文件）仍未实施。
10. **代码评审遗留项**：`doc/code_review_report.md` 中已关闭项见 Phase 20–24
    报告；仍需持续关注其未列出的模型资产/质量类项。
