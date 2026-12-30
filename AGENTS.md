# raven-onnxruntime

纯 Go 的 ONNX Runtime 视觉模型推理库：通过 `ebitengine/purego` 以 **zero-CGO** 调用 ONNX Runtime 共享库，并提供 YOLO26/YOLOv11、RF-DETR、LTDETR、EdgeCrafter、DFINE、SAM2/SAM3、Depth-Anything-3 等视觉模型封装。技术栈：Go 1.24+ + purego + `golang.org/x/image` + `up-zero/gotool`，模块 `github.com/DavidSche/raven-onnxruntime`。

## Commands
- Install: `go mod download`（或 `go mod tidy` 同步 go.mod / go.sum；无 Makefile，直接用 Go 工具链）
- Dev / Build: `go build ./...`
- Lint + Typecheck: `golangci-lint run`（配置 `.golangci.yml`）+ `go vet ./...`
- Test（纯 Go 单测，不需要 ORT 动态库）:
  ```
  go test -v -count=1 -run 'TestFillCHW|TestNMS|TestComputeIOU|TestDrawer_DrawText' ./...
  ```
- Test（全量，需要 ONNX Runtime 动态库）: `go test -v -count=1 ./...`
- Bench: `go test -bench . ./examples`
- 环境变量：`RAVEN_ORT_LIB_PATH`（ORT 动态库路径）、`RAVEN_MODELS_DIR`（模型根目录，默认仓库 `models/`）

## Architecture
- ONNX Runtime 底层绑定：`ort/`（C API structs、purego 绑定、Session/Value、`ortlog/` 日志、`internal/sys/` 动态库加载）
- 模型封装：`vision/`（`onnx.go` 全局 Engine 单例 + SessionOptions；子包 `yolo26/` `yolov11/` `rfdetr/` `ltdetr/` `edgecrafter/` `dfine/` `sam2/` `sam3/` `groundingdino/` 等）
- 路径解析：`internal/modelpath/`（`RepoRoot` / `ModelsRoot` / `ModelPath`，支持 `RAVEN_MODELS_DIR`）
- 头文件与示例：`include/`（ORT C API 头）、`examples/`（基于真实模型的测试与基准）、`doc/`
- 平台适配：`ort/utils_unix.go` / `utils_windows.go`、`ort/internal/sys/dll_unix.go` / `dll_windows.go`（build tag 隔离）
- **不要修改**：`vendor/`（若有）、生成文件（如 `*.pb.go`）、`include/` 下的第三方 C 头文件、捆绑字体

## Code Conventions
- 保持 **纯 Go / zero-CGO**：不引入 cgo、C 工具链或 `#cgo`；C 调用一律封装在 `ort/` 内，业务包不直接碰 C 指针
- 模型统一生命周期：`DefaultXxxConfig()` → 配置上 `New()` 初始化 → `Predict()/PredictBatch()` 推理 → 显式 `Destroy()`；`Value` / `ctx` 等也需 `Destroy()`
- 禁止 package 级可变全局状态（尤其 Engine）以避免数据竞争；单例用 `sync.Mutex`（参照 `vision/onnx.go`），不用 `sync.Once`（这样 DLL 加载失败可重试、`Destroy()` 后可重建）
- **engineState 单例生命周期契约（2026-08 修复）**：`OnnxConfig.New()` 的检查顺序固定为 **stale 检测先行 → M1 不同路径拒绝 → 同路径复用 / 缺失重建**。单例引擎被 `Destroy()` 后（`IsAlive()==false`）必须**先行丢弃残留引用**（置 nil + path 清空），再走 M1——否则残留指针会让用户换路径重建被 M1 误拒绝、甚至复用已销毁引擎（use-after-free，回退实验曾触发 native 崩溃）；M2 失败回滚（`createdEngine` 后置步骤失败）保持单例干净可重试。`OnnxConfig.Destroy()` 只释放 SessionOptions，不销毁单例引擎（进程级常驻为有意设计）。**消费方契约（2026-08 核查）**：raven-go 生产代码零处直接引用 `OnnxConfig`/`engineState`/`SessionOptions`（全仓 grep 验证），`Destroy()` 仅 session 级（`predictorEngine.Destroy` → `DetEngine.Destroy`），单例只在外部因素（DLL 替换/库重载）下变 stale——stale 前移对服务端链路为纯增强无回归（raven-go 全量 64 包测试验证）。回归测试：`vision/onnx_engine_state_test.go`（`TestEngineState_*`，DLL gating）
- 错误处理：所有返回 error 的调用（尤其 `CopyProperties`、SessionOptions setter）必须检查，用 `fmt.Errorf("...: %w", err)` 包装，保留失败回滚逻辑
- 日志统一走 `ort/ortlog`（`Debugw/Infow/Warnw/Errorw`），不要用 `fmt.Println` / `log` 直接输出
- 热路径（`Session.Run`、preprocess）避免分配：复用预分配缓冲、用 `sync.Map` 缓存 input 名指针、`fillCHW()` 对 `*image.RGBA`/`*image.NRGBA` 直接读像素字节，仅不支持的类型走慢路径
- 边界 / 可靠性：所有 bbox 坐标 clamp 到图像范围；输出 value 访问前先检查存在性；空输入 `Session.Run()` 返回 error 而非 panic
- I/O 名称动态获取，不硬编码 `"images"` / `"output0"`；NMS 用泛型 `nms[T nmsCandidate]()`，各模型实现 `GetBox()` / `GetScore()`
- 格式与命名：导出标识符需 doc 注释（`.golangci.yml` 的 `revive exported`）；提交前跑 `gofmt -s` + `goimports`（local-prefixes `github.com/DavidSche/raven-onnxruntime`）
- **并发字段锁归属（2026-08 审计）**：每个可变字段的**全部读写必须在同一把锁下**（单锁归属），禁止跨锁读写（一处持锁 A 写、另一处持锁 B 读 = 数据竞争，`-race` 可检出）；不可变字段构造后禁止再写（防御性补默认值也要持锁）；锁序严格单向、无嵌套取锁。已审计结论（代码侧锚点为各结构注释）：① `vision/onnx.go` 全局 `engineState`（全部持 mu）；② **上下文缓存类** `vision/sam{2,3}/engine.go` 与 `vision/efficientsam3/engine.go` 的 `ImageContext`（`isDestroyed` 与 `ort.Value` 字段经 `ctx.mu`，`Destroy`/`DecodeRaw` 互斥防 use-after-free / double-free）；③ **单次推理引擎类**（`groundedsam2`/`groundingdino`/`yolo26`/`yolov11`/`rfdetr`/`ltdetr`/`dfine`/`edgecrafter`/`depth_anything3`）：字段构造后只读、Predict 路径零字段写、零共享可变状态（`GetInputShape` 自适应与 protobuf 解析均为局部量），**无需加锁**；各引擎 `runCount` 计数用 atomic；`manifest` / tokenizer 缓存无状态或纯读；`vision/predictor.go` 为纯数据结构（`Detection`/`Prompt`/`DepthMap` 等，`ErrBatchNotSupported` 不可变）。**引擎级 Predict∥Destroy 并发由调用方串行化**（raven-go 经 EngineCache 的 ce.mu），引擎自身不承诺并发 Destroy。④ **工具类** `vision/draw.go` `TextDrawer`：`face`/`fontSize` 经 `mu`（SetSize 重建、DrawText 读、Close 关闭置 nil 互斥），Close 幂等、DrawText 空操作防御——生产当前零调用点（仅测试用），作为可并发使用的导出 API 按上下文缓存类同等对待。新增共享可变字段须补并发压力测试并纳入 CI `-race` 门控。

## Testing
- 新功能 / Bug 修复必须包含对应测试
- 单元测试用标准库 `testing`；纯 Go 逻辑（`fillCHW`、NMS、`ComputeIOU`、绘制文本、preprocess）必须配**不依赖 ORT 动态库**的单测，以便 CI 直接运行
- 依赖具体模型 / DLL 的测试（`vision/*/engine_*_test.go`、`examples/*_test.go`）用环境标记 / gating 在缺少 DLL 或模型时跳过，而不是无条件 panic
- 外部依赖（ONNX Runtime 动态库、模型文件）不外发；基准放 `examples/bench_test.go` 作测量参考
- 并发共享字段改动：须补并发压力测试（范式：`TestImageContext_Destroy_Concurrent`、`TestImageContext_Destroy_Idempotent`、`TestImageContext_DecodeRaw_AfterDestroy_FailsFast`，零值构造无需 ORT 动态库；`TestTextDrawer_Concurrent_SetSizeDrawClose` 等纯 Go 对象需真实字体文件），并纳入 CI `-race` 门控（`go test -race ./vision/sam2/ ./vision/sam3/ ./vision/efficientsam3/ ./vision/`）
- 提交前保证纯 Go 单测通过，另确保 `golangci-lint run` + `go vet ./...` 通过

## Boundaries（禁止事项）
- 禁止自动执行 `git push`、删除文件、修改生产配置
- 不要静默改动 CI 行为（`.github/workflows/*`：lint / build / unit-test / integration 等）
- 禁止修改或提交第三方 / 许可文件：`LICENSE`、`NOTICE`、`THIRD_PARTY_NOTICES.md`、捆绑字体（`vision/fonts/NotoSansSC-Regular.ttf`）、`include/` 下 ORT C 头文件
- `models/` 是符号链接：不要把模型二进制提交进仓库，本地用 `RAVEN_MODELS_DIR` 覆盖
- 禁止提交生成 / 缓存产物（`*.pb.go`、下载的 ORT 动态库、`vendor/`）
- 禁止大规模重构或「顺手优化」未要求的代码；保持 zero-CGO 与向后兼容的 deprecated API 用法（lint 已 `-SA1019` 放行）
- 禁止共享可变字段跨锁读写（数据竞争）；禁止破坏既有锁序（`ImageContext` 单锁无嵌套，勿在持锁的 `DecodeRaw` 内再取其他锁）；勿「优化」回只锁 isDestroyed 检查（会重开 use-after-free 竞态）；`ort.Value` 销毁后禁止再使用（所有权移交模式：返回值移交 `ImageContext.Destroy` 统一释放，勿提前 `DestroyValues`）
- 需求不清晰时先提问，不要假设

## PR & Commit
- Commit 信息使用 Conventional Commits：`feat:`, `fix:`, `chore:`, `test:`, `docs:` 等
- PR 标题简洁描述变更，描述中说明测试情况；提交前走评审自查清单（zero-CGO 边界 / 生命周期 `Destroy()` 完整 / 并发字段单锁归属与锁序 / 纯 Go 单测 + `-race` 门控）
- 改动前先阅读相关现有代码和测试；提交前自检 `golangci-lint run` + `go vet ./...` + 纯 Go 单测

## Security
- 所有输入校验（模型字段、图像尺寸、路径、环境变量）
- 动态库路径 / 模型路径来自可信配置，启动时校验存在性与格式
- 不在日志中输出密钥、token、敏感路径或用户数据（日志走 `ortlog`）
