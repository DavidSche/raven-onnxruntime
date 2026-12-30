# 0025 视觉子模型 ONNX 图 I/O 契约预检与 Depth-Anything-3 静态输入 fail-fast

- 状态：Accepted
- 日期：2026-12-30
- 阶段：Phase 24（Phase 23 后续切片）

## 背景

Phase 23 的真实 ONNX 探查发现两个运行时缺陷：

1. `models/sam3` 下的旧版图使用 `tokens`/`language_mask`/`box_coords`/`boxes`/
   `scores`/`masks` 等张量名，与 `vision/sam3` 引擎注册的输入输出契约不一致，
   但旧实现只在 ORT 会话创建后、甚至首次推理时才暴露问题；同时
   `sam2`/`sam3`/`efficientsam3` 在无 `manifest.json` 时若候选子模型文件缺失，
   `resolveSubModelPaths` 会静默返回空路径，把真正的“文件不存在”误报成后续
   ORT 或契约错误。
2. `models/da3-small/da3-small_518x518.onnx` 声明静态 5D 输入
   `[batch_size,1,3,518,518]`，而 `depth_anything3` 的保比例预处理对
   `examples/test.png`（800×534）得到 `518×336`，ORT 在推理时以
   `Got: 336 Expected: 518` 拒绝；此前只在 Phase 23 作为 `known_limitations`
   记录，调用方无法得到明确、可判定的失败信号。

本阶段在不修改模型、ONNX 图/权重、`manifest.json`、图契约、M6 golden/阈值与
历史 crossval 树的前提下完成：只读 ONNX 图元数据解析、引擎构造期子模型 I/O
契约预检、显式子模型路径解析错误、DA3 静态输入形状类型化拒绝，并用真实
ONNX 资产建立新的 CPU 回归基线（包含 SAM2 与 SAM3.1 正向推理路径）。

## 决策

1. **在 `vision/internal/onnxmeta` 增加只读 `GraphIO` 解析**
   - 新增 `graphio.go`，仍只导入标准库 `os`（与 Phase 20 的 `onnxmeta.go`
     相同层规则，绝不触发 ORT 加载或 CGO）。
   - `TensorInfo{Name string; Dims []int64; ElemType int64}` 描述图输入/输出；
     符号维或缺失维记录为 `-1`，`Dims` 保持 ONNX 声明顺序。
   - `GraphIO{Inputs, Outputs []TensorInfo}` 通过 `Input(name)`/`Output(name)`
     查询；`ParseGraphIOFile(path)` 读取模型字节并解析（读文件错误原样返回）；
     `ParseGraphIO(data)` 对截断/畸形字节安全停止扫描而不 panic。
   - 手写 protobuf 扫描扩展 `ModelProto.graph=7`、`GraphProto.input=11`、
     `GraphProto.output=12`、`ValueInfoProto.name=1/type=2`、
     `TypeProto.tensor_type=1`、`Tensor.elem_type=1/shape=2`、
     `TensorShapeProto.dim=1`（`dim_value=1`/`dim_param=2`）。

2. **在 `vision/internal/modelutil` 提供契约检查与首输入形状读取**
   - `CheckGraphIOContract(modelPath, requiredInputs, requiredOutputs) error`：
     缺失名称返回带类型的 `*GraphContractError{ModelPath, MissingInputs,
     MissingOutputs, AvailableInputs, AvailableOutputs}`；文件不可读/畸形则
     返回底层读取/解析错误，**不能**误报为契约不匹配。
   - `GraphContractError.Error()` 输出缺失输入/输出与可用输入/输出集合，便于
     直接定位导出命名差异；`ParseONNXFirstInputShape(modelPath)` 返回第一
     输入维度的防御性拷贝（无输入时 `nil, nil`），供 DA3 等模型识别静态形状。
   - `modelutil` 的依赖集合保持 `onnxmeta` + `strconv`/`strings` 等既有标准库
     不变；所有 ORT 引擎仍在 `NewEngine` 中调用这些只读检查，**先于**
     `oc.New()` 与 `NewSession`，因此拒绝路径不会创建 ORT 会话或加载权重。

3. **显式子模型路径解析与构造期契约预检（sam2 / sam3 / efficientsam3）**
   - 三个包的 `resolveSubModelPaths` 均改为：有 `manifest.json` 时必须存在对应
     子模型条目，缺失返回 `manifest %q missing sub-model %q`；无 manifest 时
     通过 `pickExistingFile` 在候选名中取第一个存在的文件，全部不存在返回
     `none of the candidate files exists: %v`，并由调用方包装为
     `resolve encoder model: %w` / `resolve decoder model: %w`（sam2）或
     `resolve vision encoder model` / `resolve text encoder model` /
     `resolve decoder model`（sam3/efficientsam3）。
   - 候选名兼容：sam2 为 `sam2_image_encoder.onnx`→`vision_encoder.onnx`、
     `sam2_mask_decoder.onnx`→`prompt_encoder_mask_decoder.onnx`；sam3 为
     `sam3_*`→`sam31_*`；efficientsam3 为 `efficientsam3_*`。缺失文件错误明确
     提示 `candidate files`，不再产生空路径。
   - 编码引擎在创建 ORT 会话前检查：
     - sam2 encoder 必需输入 `pixel_values`、输出 `image_embeddings.0/.1/.2`；
       decoder 必需输入 `input_points`,`input_labels`,`input_boxes`,
       `image_embeddings.0/.1/.2`、输出 `iou_scores`,`pred_masks`。
     - sam3 vision 必需输入 `images`、输出 `fpn_feat_0/1/2`,`fpn_pos_2`；
       text 输入 `input_ids`,`attention_mask`、输出 `text_features`,`text_mask`；
       decoder 输入上述特征加 `input_boxes`,`input_boxes_labels`、输出
       `pred_masks`,`pred_logits`,`presence_logits`。
     - efficientsam3 仅 vision 必需输入名为 `image`（其余契约与 sam3 相同）。
   - 错误由引擎按组件加前缀包装：`encoder model contract mismatch: %w`、
     `decoder model contract mismatch: %w`、`vision encoder model contract
     mismatch: %w`、`text encoder model contract mismatch: %w`，保留
     `errors.As` 可取到 `*modelutil.GraphContractError` 的能力。

4. **Depth-Anything-3 静态输入形状 fail-fast**
   - `NewEngine` 在创建 ORT 会话前用 `ParseONNXFirstInputShape` 读取输入形状：
     解析失败为 `failed to parse model input shape: %w`；非 5D 为
     `unexpected model input rank %d (want 5D B,1,3,H,W): %v`；记录静态 H/W
     （`inputDims[3]`/`inputDims[4]`，`<=0` 视为动态，0 表示不约束）。
   - 新增 `ErrStaticInputMismatch = errors.New("depth_anything3: static model
     input size mismatch")`。预处理完成 `upperBoundResize` 后调用
     `validateStaticInputShape`；当静态 H/W 与计算出的 `newW/newH` 不一致时
     返回包装该哨兵的明确错误，消息包含模型要求尺寸、原图尺寸、实际预处理
     尺寸以及“aspect-preserving preprocessing cannot satisfy the static input
     contract”，不再把不透明 ORT `INVALID_ARGUMENT` 抛给调用方。
   - 这是对 Phase 23 `known_limitations` 的收敛：不静默改成 center-crop，也不
     修改模型；原生 518×518 输入可正常执行并已纳入真实回归。

5. **新增独立 Phase 24 真实回归树与纯 Go 门禁**
   - 新工具树 `tools/vlm_m24/visionreg`（schema
     `m24-vision-regression-v1`）生成 5 个 CPU case：
     `da3_square_static_ok`（518×518 渐变图正向）、`da3_nonsquare_rejected`
     （`examples/test.png` 期望 `ErrStaticInputMismatch`）、
     `sam2_person_point`（`person.jpg` + 前景点）、
     `sam3_legacy_rejected`（`models/sam3` 期望契约不匹配）、
     `sam31_person_box`（`person.jpg` + box prompt）。
   - 报告记录每个子模型文件的 SHA-256/字节数、输入 SHA-256、输出尺寸、
     depth/confidence/mask 像素数、非零 mask 数、分数、输出 SHA-256 与
     `predict_ms`；`known_limitations` 精确记录 eff 无资产、DA3 非方形拒绝、
     legacy sam3 不兼容三条限制。
   - 新纯 Go 门禁 `tools/vlm_m24/visionregcheck`（stdlib-only）重算所有结构、
     模型后缀/角色/大小、哈希格式、模态像素计数、拒绝分支错误关键字以及
     sam2/sam31 共享输入哈希一致性；退出码 0/1/2；变异单测覆盖 36 个字段/
     关系破坏场景。
   - 不修改 Phase 23 的 `tools/vlm_m23` 报告/门禁/工具；历史快照只做选择性
     哈希校验，不重写旧报告。

## 被拒方案

- 只在首次推理时捕获 ORT 错误：延迟暴露、错误不可判定、且可能已加载/创建
  多个昂贵会话；不符合 fail-closed。
- 预检直接调用 ORT 读取图元数据：需要加载动态库并承担 C API 生命周期，且
  会把“只读契约检查”变成运行时会话依赖；与 Phase 20 的纯 Go `onnxmeta`
  分层冲突。
- 让 `tools/` 直接导入 `vision/internal/modelutil`：违反 Go internal 包规则；
  引擎自身完成预检即可，工具只记录真实结果。
- DA3 非方形输入静默 center-crop 到 518×518：改变几何语义与深度输出，且无
  人工验收；因此保留显式 `ErrStaticInputMismatch`，待模型导出修复后再评估。
- 把 legacy `models/sam3` 当作 sam31 自动重映射：张量命名与语义均不同，
  静默映射会掩盖错误资产；显式拒绝并指示 `models/sam31` 更安全。

## 结果与验证

- 真实 CPU ONNX 回归（ORT 1.32.0，CUDA13 DLL 的 CPU provider）：
  - `da3_square_static_ok`：518×518→518×518，depth/conf 各 268,324 值，
    无 NaN/Inf，输出 SHA-256
    `4c19840956fb668a04757c6a4552316ebe12adee48c4c6e851faa2fc4286c437`；
  - `da3_nonsquare_rejected`：800×534 预处理为 518×336 被
    `ErrStaticInputMismatch` 类型化拒绝；
  - `sam2_person_point`：1280×720，前景点 (320,240) 得 score≈0.900465，
    非零 mask 419,700 像素，输出 SHA-256
    `a4f9c7a12843b43c2b3745978beedac483a4cd965bd70a67b182ac67fc5c1b93`；
  - `sam3_legacy_rejected`：`models/sam3/sam3_image_encoder.onnx` 缺失
    `images` 与 `fpn_feat_0/1/2,fpn_pos_2`，以
    `vision encoder model contract mismatch` 拒绝，未创建会话；
  - `sam31_person_box`：1280×720，box (300,80)-(650,700) 得 score≈0.920213，
    非零 mask 51,697 像素，输出 SHA-256
    `7682e0f012a1c1c7320eed6f2afe7da5206eec9dbf4907eeb09edccff4a91109`。
- `tools/vlm_m5/out/phase24_vision_regression.json`：7,173 B / 195 LF /
  SHA-256 `ae5b348c20a281c0bef3ea23e4c74f417e6e5840608c172b01b465f00107541d`，
  通过 `visionregcheck`（`passed=1 failed=0`）；两次独立重跑除 `generated_at`
  与 `predict_ms` 外核心字段完全一致（`Temp/phase24_compare.py`）。
- 新增单测：`onnxmeta` GraphIO 解析/截断安全/文件读取、`modelutil`
  `CheckGraphIOContract`/缺失文件不误报/`ParseONNXFirstInputShape` 拷贝语义、
  sam2/sam3/efficientsam3 路径顺序/缺候选/缺 manifest/legacy 拒绝、DA3
  `validateStaticInputShape` 6 个子场景与 `ErrStaticInputMismatch`；
  `examples/depth_anything3_test.go` 改为验证非方形拒绝并增加方形 518×518
  真实路径。
- 完整验证（gofmt 明确文件列表、`go vet`、`golangci-lint run` `0 issues.`、
  `go build ./...`、全量相关单测/工具测试、导入边界、v1–v4 crossval 门禁、
  历史选择性 `sha256sum -c`、manifest SHA/图契约不变量）记录于
  `tools/vlm_m5/out/phase24_validation.log` 与 `phase24_sha256sums.txt`。

## 影响与未变项

- 未修改任何模型文件、ONNX 图、权重、`manifest.json`（SHA-256 保持
  `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`）、
  `graph_contract_version=3`、M6 golden/阈值、Phase 1–23 crossval 树与报告。
- 现有 `sam2`/`sam3`/`efficientsam3` 在子模型满足契约时的推理语义不变；新增
  失败路径均为显式提前拒绝，不改变成功路径输出。
- `sam3` 的成功资产为 `models/sam31/*`；legacy `models/sam3/*` 仍不可用并被
  明确拒绝。`efficientsam3` 仍无模型资产，仅完成路径与契约单测；其真实推理
  回归仍为后续项。
- `depth_anything3` 仅原生 518×518 可执行；非方形图像因当前导出静态形状仍被
  拒绝，需要模型导出修复后才能支持。

## 后续

按 Phase 24 报告 §5 继续：混合 CUDA mask decoder 图级/模型级优化与 chunk
语义边界、真实标注数据集与能力签署、Qwen3-VL-4B 全链路、高分辨率/多模态、
CUDA 量化复评、正式任务 API/manifest 签署、评测工程化剩余项、平台扩展与剩余
跨包去重（含 `sam2` 归一化/upscale、efficientsam3 真实回归、groundingdino/
groundedsam2 资产与 batch 限制）、仓库 `MaskThreshold` TODO 与代码评审遗留项。
