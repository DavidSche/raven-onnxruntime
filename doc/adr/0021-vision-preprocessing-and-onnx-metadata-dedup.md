# ADR 0021: 视觉预处理与 ONNX 元数据扫描共享化，以及 `wevisone.Engine.Destroy()` 补齐

## 状态

Accepted，2026-12-30。

## 背景

Phase 19 报告 §5 第 8/10 项与 `doc/code_review_report.md` 记录了视觉模型包的重复实现与接口缺口：

1. `edgecrafter`、`ltdetr`、`rfdetr`、`dfine`、`groundingdino`、`groundedsam2` 各自维护方形 resize + 归一化 + CHW 填充代码；`rfdetr` 还必须保持 torchvision `F.resize(antialias=False)` 的双线性语义，不能与其他模型混用插值模式。
2. `edgecrafter`、`ltdetr`、`rfdetr`、`dfine` 各自内联 protobuf 扫描器读取 ONNX 输入尺寸/动态 batch 元数据，逻辑相近但容错细节分散，且每次修改都需要四处同步。
3. `vision/wevisone.Engine` 嵌入 `*vlm.Engine`，但未显式实现 `Destroy() error`，在 nil receiver/nil 内嵌指针场景存在 panic 风险，也不满足 `vlm.Generator` 的显式契约检查。
4. 代码评审中提到的 `yolo26/engine_pose.go` 早退路径 output value 泄漏已在本阶段开始前由 `defer ort.DestroyValues(outputValues)` 修复；本阶段只复核并固定不变量，不重复改动。

本阶段属于纯 Go 内部重构与测试补齐：不修改任何 ONNX 模型、权重、图契约、manifest、评测数据或 VLM 数值路径。

## 决策

1. **新增内部共享 ONNX 元数据扫描包 `vision/internal/onnxmeta`。** 该包位于 `vision/internal/`，只依赖标准库 `os`，不扩大 `vision` 公共 API；提供：
   - `ParseFile(path string) (InputInfo, error)` / `ParseInputInfo(data []byte) InputInfo`，返回 `InputInfo{Dims []int64, DynamicBatch bool}`；符号维度记为 `-1`，首维符号维度置 `DynamicBatch=true`，第一个 graph input 生效，截断/未知 wire type 返回部分结果且不 panic；
   - `ParseMetadataStringFromFile(path, key string) (string, bool)` / `ParseMetadataString(data []byte, key string) (string, bool)` / `ParseStringStringEntry(data []byte) (string, string, bool)`，保留原始字符串值（不做 trim，调用方按需处理），重复 key 按 protobuf last-one-wins 语义处理。
   - `edgecrafter`、`ltdetr`、`rfdetr`、`dfine` 的本地解析函数保留为薄封装，调用方与既有包内测试不变；`rfdetr` 的 `resolution` 元数据仍通过 `TrimSpace` + `strconv.Atoi` 解析。
2. **新增共享方形预处理 `vision/preprocess_square.go`。** 提供显式 `SquareResizeMode` 枚举：
   - `SquareResizeInterpolation`：使用 `PreprocessConfig.Interpolation`（`vision.Resize`），供 `edgecrafter`、`ltdetr`、`dfine`、`groundingdino`、`groundedsam2` 使用；
   - `SquareResizeTorchBilinear`：使用 torchvision 兼容的双线性 resize，供 `rfdetr` 使用。
   - `PreprocessSquare` 与 `PreprocessSquareBatch` 复用既有 `GetNormalizeParams` / `FillCHWFromImage`，输出 row-major CHW 与原始宽高；错误字符串保持历史语义（`input image is nil`、`invalid input size: %d`、`input image at index %d is nil`、`failed to fill CHW data...`）。
   - 模型包保留薄 `preprocess` / `preprocessBatch` / `preprocessImage` 封装，调用点和签名不变；`groundingdino` 与 `groundedsam2` 的 `preprocessImage` 也改为共享函数（仍保留各自 `imageParams` 与 tokenizer 调用）。
   - **字节级等价是最重要约束**：`preprocess_square_test.go` 用镜像重构前实现的参考函数覆盖 `rgba`/`nrgba`/`gray`/`subimage`、两种输入尺寸、四种归一化配置与两种 resize 模式，逐元素比较输出与原始尺寸；还要覆盖 batch 路径与错误路径。
3. **补齐 `vision/wevisone.Engine.Destroy() error`。** 在 nil receiver、`e.Engine == nil` 时安全返回 nil；否则委托 `e.Engine.Destroy()`；可重复调用。新增纯 Go `TestEngineDestroyNilSafe` 覆盖 nil receiver、空结构体、nil 内嵌与幂等性。
4. **保留不变量，不做超出评审范围的改动。** 本阶段明确未做：GroundingDINO/Grounded-SAM2 tokenizer 文本编码提取（两包仍调用既有共享 `vision/tokenizer.AcquireOrPlaceholder`，各自 `runTextEncoder` 仍保留）、`imageParams` / `sigmoid` / `boxCxcywhToXyxy` / `resizeMask` / `colorGray255` 进一步跨包合并、ONNX 模型/权重/manifest/graph contract/M6 golden/阈值修改、任何真实模型重新导出或量化。相关剩余项列入 Phase 20 报告 §5。

## 影响与限制

- 模型包预处理路径改为共享实现，但每个模式与配置均通过字节级 parity 单测；`rfdetr` 保持 torchvision 双线性语义，其他模型保持既有插值配置。
- `vision/internal/onnxmeta` 是 internal 包，不增加公共 API；`vision` 根包不反向依赖它（仅模型包引用），`ort` 仍不依赖 `vision`。
- `wevisone.Engine.Destroy()` 补全后，nil receiver 不再 panic；既有 `Destroy()` 幂等语义不变。
- 本阶段没有可用模型资产覆盖 `edgecrafter`/`ltdetr`/`rfdetr`/`dfine`/`groundingdino`/`groundedsam2` 的端到端推理，因此验证结论限定为单元测试、共享路径字节级 parity、编译/vet/lint 与既有 VLM crossval 门禁回归；不声称这些模型已做真实推理复验。
- 未修改 `models/vlm/wevisone-vl-2b-onnx/manifest.json`（SHA-256 `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`、`graph_contract_version=3`、`mask_decoder.precision=fp32` 均保持）。

## 验证摘要

- `gofmt -l` 对全部新增/修改 Go 文件无输出；`go vet` 覆盖 `vision/...`、`ort/...` 与 v1–v4 crossval 工具；`golangci-lint run` 输出 `0 issues.`；`go build ./...` 通过。
- 纯 Go 测试覆盖新增与修改包：`vision` 共享方形预处理 parity/batch/默认值/错误测试重复 5 次通过，`vision/internal/onnxmeta` 全部 protobuf/元数据/截断测试通过，`edgecrafter`/`ltdetr`/`rfdetr`/`dfine` 包装与元数据测试通过，`vision/wevisone` `TestEngineDestroyNilSafe` 通过；`vision/...`、`ort/...`、`tools/vlm_m13`/`m15`/`m16`/`m18` 包列表全绿。
- 门禁回归：`m18` 主报告与 CPU 子集、`m16`、`m15`、`m13` `crossvalcheck` 全部通过；历史 phase13/16/17/18 选择性和校验与 manifest 不变量检查通过；完整记录见 `tools/vlm_m5/out/phase20_validation.log` 与 `tools/vlm_m5/out/phase20_sha256sums.txt`。
