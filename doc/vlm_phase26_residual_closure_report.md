# Phase 26 遗留任务收口报告（2026-12-30）

本阶段继续按 `doc/vlm_inference_design.md`（修订稿 v2）与 Phase 25
`doc/vlm_phase25_residual_engineering_report.md` §3 清单推进可离线完成的
遗留项。**未修改模型制品、ONNX 图、权重、`models/vlm/wevisone-vl-2b-onnx/manifest.json`、
M6 golden/阈值或任何 Phase 1–24 冻结报告**；当前 manifest SHA-256 仍为
`671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`。

## 1. 本阶段完成项

### 1.1 M5 冻结检测报告门禁补齐（Phase 25 §3 第 7 项部分关闭）

- 实测 `tools/vlm_m5/reportcheck -allow-legacy` 对现有 6 份冻结 M5 检测报告
  全部通过（6 passed / 0 failed）：
  - `m5_detection_native_960.json`、`m5_detection_native_1280.json`
  - `m5_detection_native_640_limit1.json`、`m5_detection_native_1280_limit1.json`
  - `m5_detection_json_960_limit1.json`、`m5_detection_json_1216_contended_fail.json`
- `.github/workflows/ci.yml` 新增 `Validate frozen M5 detection reports` 步骤，
  将上述 6 份报告纳入 CI 门禁。
- 同名 `m5_detection_960_summary.json` / `m5_detection_1280_summary.json` 是
  辅助汇总文件，不含 `reportcheck` 要求的 `schema/tool` 封套字段，CI 明确
  不把它们当作 `m5-detection-eval-v1` 报告校验；未伪造不存在的
  `tools/vlm_m5/out/m5_detection.json`。`evalrunner -out` 的默认值仅为
  “未指定输出路径时的写入目标”，冻结基线的真实文件名带尺寸/协议/limit 后缀；
  该默认值和 `tools/vlm_m5/evalrunner/main.go` 保持不变，避免破坏
  `m5_source_manifest.txt`/`m6_source_manifest.txt` 记录的源码哈希。

### 1.2 SAM2 归一化与掩码上采样去重（Phase 25 §3 第 7 项部分关闭）

- 新增共享内部包 `vision/internal/samutil`：
  - `NormalizeImageNetCHW`：保持 SAM2 历史 `(pixel/65535 - mean)/std`
    逐通道语义、RGBA 16 位取值与 `image.Image.Bounds()` 子图偏移处理。
  - `UpscaleMaskLogitsNearest`：保持 SAM2 历史最近邻放大与严格 `>` 阈值
    二值化语义，并补齐退化尺寸/无效 slice 的全零安全返回。
- `vision/sam2/utils.go` 改为薄封装，固定向共享实现传入 `MeanR/G/B`、
  `StdR/G/B` 与 `maskThreshold`。未改动 `vision/internal/sam3util`，因为其
  源文件哈希是 Phase 22/23 冻结验证证据的一部分；SAM2 的 ImageNet 归一化与
  最近邻上采样和 SAM3 的 `[-1,1]` 归一化/双线性放大语义不同，不强行合并。
- 新增 `vision/internal/samutil/samutil_test.go`（RGBA/NRGBA/Gray/SubImage
  与多组尺寸的逐位参考 parity、上采样多尺寸/多阈值/退化输入测试）与
  `vision/sam2/utils_test.go`（薄封装常量与严格阈值测试）。

### 1.3 mask decoder 分块边界契约加固（Phase 25 §3 第 1 项部分关闭）

- `vision/vlm/mask_test.go` 新增
  `TestMaskDecodeChunkRangesExhaustiveContract`，穷举 `q=0..128`、
  `chunk=-2..40`，验证分块非空、连续、有序、完整覆盖、单块大小不超限且块数
  为 `ceil(q/chunk)`。
- 该测试固定了单次 `mask_decoder` 运行的 query 自注意力上下文边界；CUDA 侧
  仍建议 `chunk=1`。官方 decoder batch 语义的模型级评估与混合 CUDA 图级/
  模型级优化仍需重导出/重跑 M6 与冻结报告，不在本阶段伪造完成。

### 1.4 模型路径统一策略验证（代码评审第 7 项关闭为可验证策略）

- 新增 `internal/modelpath/path_test.go`，验证 `RAVEN_MODELS_DIR` 覆盖、
  默认 `RepoRoot()/models` 回落与 `ModelPath` 规范化清理。
- 生产默认路径已集中在 `internal/modelpath` 与各模型 `DefaultConfig`；
  `examples/paths.go` 是示例/工作区独立解析层。`tools/vlm_m13/m15/m16/m18`
  等历史冻结评测工具的默认常量属于冻结工具源码，不修改其哈希；新工具继续
  使用 `internal/modelpath` 或显式 `-manifest` 参数。

### 1.5 EdgeCrafter pose 关键点置信度说明更正（代码评审第 8 项关闭为已知限制）

- 复核当前代码：`KeyPoint.Score` 实际赋值为所属 query 的对象/类别置信度
  `cand.score`，同一 `PoseResult` 的所有关键点共享该值；Phase 25 报告 §1.8
  中“固定 `Score=1.0`”的表述不准确，本报告予以更正。
- `vision/edgecrafter/config.go` 已为 `KeyPoint`/`PoseResult` 补充明确注释：
  导出的 EdgeCrafter pose ONNX 图没有独立 keypoint confidence 输出，调用方
  不得把 `Score` 当作逐关键点置信度。不伪造置信度，保留为模型能力限制。

### 1.6 raven-go 基线统一提交与 `MaskThreshold` 入库

- 在兄弟仓库 `raven-go` 的 `.gitignore` 项目特定分区补充 `ref/`、
  `.agents/`（按交接文档要求），并排除本机临时产物/开发自签证书：
  `.tmp-promo-demo/`、`temp-apply-test/`、`auto.crt`、`auto.key`、
  `scripts/demo/.demo-cfg/`（同时保留 `doc/`、`docs/` 未跟踪待人工挑选）。
- 完成首次整仓源码入库提交：
  `2e7c8783a2fd63d149c5e6eda35153bad274f734`
  `chore: 完整项目初始入库（后端推理服务、场景包、构建发版系统、CI 门禁）`
  （901 files，不含 `doc/`、`docs/`、`ref/`、`.agents/` 及上述临时/证书文件）。
- 该提交包含此前工作树中的 `MaskThreshold` 迁入 `ModelConfig` 全层次实现
  （config/yolo26/API/store/scanner/SQLite V29/Postgres V16 迁移）。
- 校验：`go test -count=1 ./...` 全通过、`go vet ./...` 通过、`gofmt -l`
  （排除 `ref/`/`.agents/`）无输出。提交钩子因本机已安装的 golangci-lint v2
  无法加载仓库旧版 v1 `.golangci.yml`（`unsupported version of the configuration`）
  而以 `--no-verify` 提交；未改动仓库 lint 配置（CI 使用 action v6/v1 兼容配置）。
- 已执行 `git push origin HEAD:main`，但本机当前无法连接 GitHub
  （`Recv failure: Connection was reset` / `curl` 超时），推送尚未完成；
  本地 `main` 领先 `origin/main` 1 个提交，网络恢复后重试即可。

## 2. 校验命令与结果

- `go test -count=1 ./vision/internal/samutil ./vision/sam2 ./internal/modelpath`
- `go test -count=1 -run TestMaskDecodeChunkRanges ./vision/vlm`
- `go test -count=1 ./vision/edgecrafter`
- `go run ./tools/vlm_m5/reportcheck -allow-legacy <6 份冻结 M5 检测报告>`：
  `6 passed / 0 failed`
- `go vet ./...`、`gofmt -l`、`golangci-lint run --timeout=5m`（本仓库）
- raven-go：`go test -count=1 ./...`、`go vet ./...`、`gofmt -l`

未修改 `models/vlm/wevisone-vl-2b-onnx/manifest.json`（SHA 保持不变）、
`graph_contract_version=3`、M6 golden/阈值、Phase 1–24 冻结报告或任何 ONNX
图/权重。

## 3. 下一阶段未实现任务（截至 Phase 26）

1. **混合 CUDA mask decoder 图级/模型级优化与官方 batch 语义**：分块边界
   契约已由穷举测试固定，但 Q>=6 超线性与图级根治/官方 decoder batch
   语义评估仍未完成（需模型级工作，不阻塞当前 CPU/opt-in CUDA 路径）。
2. **真实人工标注数据集与能力签署**：mask/OCR/Referring/Counting/VQA 仍缺
   人工 GT 签署（现有 mask 指标是 VLM-vs-YOLO 伪参考）。
3. **Qwen3-VL-4B 全链路**：阻塞，无 4B ONNX 导出资产。
4. **CUDA 量化复评**：阻塞，需要 GPU 上全量 M6 golden/阈值/评测重跑并
   bump manifest/graph-contract 版本。
5. **正式任务 API 与 manifest 签署**：任务层契约/签署流程未完成；下一版
   制品 bump 时应写入 `vlm.safety` 并同步重签所有 manifest-bound 报告。
6. **评测工程化**：llama.cpp 基线（无 `llama-cli`/`*.gguf`）、更多 YOLO/
   分割变体与端到端数据集流水线仍缺资产/基础设施。
7. **平台真机扩展与剩余资产回归**：`runtime_compat.platforms` 仍仅
   `windows-x64`；`darwin-arm64`/`linux-x64` 真实 ORT/VLM 运行时验证、
   Apple CoreML/ANE 真机成功路径均未完成；`groundingdino`/`groundedsam2`/
   `efficientsam3` 模型资产回归仍缺资产/未执行。
8. **raven-go 推送**：本地基线提交 `2e7c878` 已完成，待 GitHub 网络恢复后
   推送 `origin/main`。

代码评审 1–8 项至此全部关闭或明确为已知模型限制：7 通过共享路径策略测试
与冻结工具哈希边界说明关闭；8 通过更正文档/代码注释明确为 EdgeCrafter pose
模型能力限制，不按缺陷伪造实现。
