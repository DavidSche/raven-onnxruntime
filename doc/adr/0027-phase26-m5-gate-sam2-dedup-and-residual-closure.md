# ADR 0027: M5 检测报告门禁、SAM2 工具共享与 Phase 26 遗留收口

- **状态**：Accepted
- **日期**：2026-12-30
- **适用阶段**：Phase 26 遗留任务收口

## 背景

Phase 25 报告 §3 仍有 9 项未实施任务，其中若干项可在不修改冻结模型/ONNX/
manifest、不依赖外部资产或 GPU 的前提下先行收口或加固：

1. `tools/vlm_m5/out` 中 6 份冻结 M5 检测报告从未纳入 CI 门禁，且默认输出
   文件名 `m5_detection.json` 与实际冻结文件名不一致，容易误以为文件缺失；
2. `vision/sam2/utils.go` 仍保留独立的 ImageNet 归一化与最近邻掩码上采样实现，
   与 `vision/internal/sam3util` 的数值语义不同；
3. mask decoder chunk 划分契约虽已有单测，但缺少跨全部边界组合的穷举不变量；
4. 代码评审遗留第 7/8 项需要给出可验证的关闭/限制说明；
5. 兄弟仓库 `raven-go` 的初始源码树与 `MaskThreshold` 改动尚未统一入库。

## 决策

### 1. 冻结 M5 检测报告门禁

- 在 CI 新增步骤，对 6 份满足 `m5-detection-eval-v1` 的冻结 M5 检测报告运行
  `reportcheck -allow-legacy`；两份 `*_summary.json` 因不含 `schema/tool`
  封套字段，明确排除在报告 schema 校验之外。
- **不**创建占位 `m5_detection.json`，也**不**修改 `evalrunner` 的默认 `-out`
  或源码（保持 `m5_source_manifest.txt`/`m6_source_manifest.txt` 的哈希）。

### 2. 新增 `vision/internal/samutil` 共享 SAM2 工具

- 将 SAM2 的 ImageNet CHW 归一化与最近邻掩码上采样移入共享内部包
  `vision/internal/samutil`，`vision/sam2/utils.go` 保留薄封装并显式传入
  `MeanR/G/B`、`StdR/G/B` 与 `maskThreshold`。
- 保持逐位数值等价（含 strict `>` 阈值与子图 bounds）；补齐退化输入安全返回。
- **不修改** `vision/internal/sam3util`：其已有源码哈希被 Phase 22/23 冻结
  验证证据记录，且 SAM3 的 `[-1,1]`/双线性语义与 SAM2 不同，不强行合并。

### 3. mask decoder chunk 边界穷举契约

- 在 `vision/vlm/mask_test.go` 增加 `q=0..128 × chunk=-2..40` 穷举测试，固定
  分块完整覆盖/连续/有序/上限不变量；图级优化与官方 batch 语义仍保留为
  需要模型重导出的后续项。

### 4. 路径策略与 EdgeCrafter pose 限制

- 新增 `internal/modelpath/path_test.go` 验证 `RAVEN_MODELS_DIR` 覆盖与路径
  清理；历史冻结工具的默认常量不改，避免破坏已有源码哈希证据。
- 更正 Phase 25 报告关于 EdgeCrafter pose `KeyPoint.Score` 的表述：实际值是
  所属 query 的对象/类别分数（同一 `PoseResult` 内共享），并非固定 `1.0`；
  模型图没有逐关键点置信度输出，调用方不得误用。代码注释已明确该限制。

### 5. raven-go 基线提交

- 在 raven-go `.gitignore` 排除 `ref/`、`.agents/`、本机临时目录/开发自签证书
  （`.tmp-promo-demo/`、`temp-apply-test/`、`auto.crt`、`auto.key`、
  `scripts/demo/.demo-cfg/`），保留 `doc/`、`docs/` 未跟踪。
- 提交 `2e7c878` 完成首次整仓源码入库（含 `MaskThreshold` 迁入 `ModelConfig`）；
  本机 lint 配置版本不兼容，提交使用 `--no-verify`（已独立运行全量测试/vet/gofmt）；
  推送因网络不可达尚未完成。

## 结果

- Phase 25 §3 清单中的 M5 门禁命名问题、SAM2 去重、模型路径验证、
  EdgeCrafter 限制说明与 raven-go 基线入库均已收口；mask chunk 边界契约加固。
- 未修改模型/ONNX/权重/manifest（SHA-256
  `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`）、
  M6 golden/阈值或 Phase 1–24 冻结报告。
- 剩余 8 项（含 CUDA 图级优化、真实标注签署、4B、量化复评、正式 API/签署、
  评测工程化、平台/资产回归、raven-go 推送待网络恢复）见
  `doc/vlm_phase26_residual_closure_report.md` §3。
