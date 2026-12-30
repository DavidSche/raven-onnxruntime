# raven-onnxruntime

**[English](./readme.md)** | 中文

纯 Go 语言的 ONNX Runtime 视觉模型推理共享库，通过 [purego](https://github.com/ebitengine/purego) 零 CGO 调用 ONNX Runtime 共享库。三大核心设计目标：**高性能**、**高可靠性**、**开箱即用**。

## 核心特性

### 🚀 高性能

- **批量推理**：`PredictBatch(imgs []image.Image)` 充分利用 GPU 并行能力 — 一次 ONNX `Run` 调用处理整个批次，避免逐帧开销
- **热路径零分配**：`Session.Run()` 复用预分配的输出名称缓冲区，通过 `sync.Map` 缓存输入名称指针，消除高频推理场景（如视频流）下的 GC 压力
- **快速预处理**：`fillCHW()` 快速路径直接读取 `*image.RGBA` / `*image.NRGBA` 底层像素字节，绕过 `image.At().RGBA()` 颜色转换开销；慢速路径仅用于不支持的图像类型
- **完整 SessionOptions**：完整配置 ONNX Runtime — `GraphOptimizationLevel(ALL)`、`MemPattern`、`ExecutionMode(Sequential)`、`InterOpNumThreads`、`CpuMemArena` — 最大化推理吞吐量
- **分段耗时埋点**：每 60 帧输出一次分阶段耗时日志（预处理 / 推理 / 后处理），方便快速定位瓶颈

### 🛡️ 高可靠性

- **Engine 竞争安全**：`NewTensor` 是 `Engine` 方法（无全局变量），消除多引擎场景下的数据竞争
- **输入校验**：`Session.Run()` 对空输入返回错误而非 panic；所有输出值访问前均检查存在性
- **坐标边界约束**：所有模型引擎的边界框坐标均 clamp 到图像边界内，防止越界绘制
- **动态库生命周期**：`Engine.Destroy()` 通过 `FreeLibrary`/`Dlclose` 正确卸载共享库；`Value.Destroy()` 清空缓存元数据防止过期数据访问
- **可重试单例**：`sync.Mutex` + 状态判断替代 `sync.Once`，DLL 加载失败可重试；`Destroy()` 后的过期单例自动检测并重建
- **错误处理**：所有 `CopyProperties` 调用均检查并返回错误；SAM2 embedding key 动态构建而非硬编码；ONNX 错误码可读映射（`ortErrorCodeDesc()`）
- **API 版本自动协商**：Functional Options + 自动降级 — 请求的 API 版本不可用时，自动使用最高兼容版本并输出 Warn 日志

### 📦 开箱即用

- **零 CGO**：纯 Go 实现，无需 C 工具链 — 只需 ONNX Runtime 共享库即可运行
- **动态 I/O 名称**：自动从 ONNX session 获取输入/输出名称，兼容不同模型导出工具链（不再硬编码 `"images"` / `"output0"`）
- **泛型 NMS**：统一 `nms[T nmsCandidate]()` 函数 — 检测、姿态、OBB 模型只需实现 `GetBox()` 和 `GetScore()`
- **多格式输出**：姿态后处理根据 shape 动态计算 `numObjects` / `attributes`；同时支持 `[1, anchors, attributes]` 和 `[1, channels, anchors]` 两种格式
- **自动输入尺寸检测**：RF-DETR 引擎解析 ONNX protobuf 检测原生输入分辨率，内置全变体分辨率表
- **动态 Batch 检测**：RF-DETR 引擎自动检测模型是否支持动态 batch 维度，静态 batch 模型优雅退化为逐帧推理
- **可插拔日志**：通过 `ortlog.SetLogger()` 注入任何实现 `ortlog.Logger` 接口的日志器

## 支持的模型

| 模型 | 任务 | 包路径 | 批量推理 | CUDA |
|------|------|--------|----------|------|
| YOLO26 | 检测 | `vision/yolo26` | ✅ PredictBatch | ✅ |
| YOLO26 | 分割 | `vision/yolo26` | ✅ | ✅ |
| YOLO26 | 姿态估计 | `vision/yolo26` | ✅ PredictBatch | ✅ |
| YOLO26 | OBB | `vision/yolo26` | ✅ | ✅ |
| YOLO26 | 分类 | `vision/yolo26` | ✅ | ✅ |
| YOLOv11 | 检测 | `vision/yolov11` | ✅ | ✅ |
| YOLOv11 | 分割 | `vision/yolov11` | ✅ | ✅ |
| YOLOv11 | 姿态估计 | `vision/yolov11` | ✅ | ✅ |
| YOLOv11 | OBB | `vision/yolov11` | ✅ | ✅ |
| YOLOv11 | 分类 | `vision/yolov11` | ✅ | ✅ |
| RF-DETR | 检测 | `vision/rfdetr` | ✅ PredictBatch | ✅ |
| RF-DETR | 分割 | `vision/rfdetr` | ✅ PredictBatch | ✅ |
| LTDETR | 检测 | `vision/ltdetr` | ✅ PredictBatch | ✅ |
| EdgeCrafter | 检测 | `vision/edgecrafter` | ✅ PredictBatch | ✅ |
| EdgeCrafter | 分割 | `vision/edgecrafter` | ✅ PredictBatch | ✅ |
| EdgeCrafter | 姿态估计 | `vision/edgecrafter` | ✅ PredictBatch | ✅ |
| SAM2 | 图像分割 | `vision/sam2` | — | ✅ |
| SAM3 / SAM3H / SAM3.1 | 图像分割 | `vision/sam3` | — | ✅ |
| Depth-Anything-3 | 深度估计 | `vision/depth_anything3` | — | ✅ |

> 注意：`vision/groundingdino` 和 `vision/groundedsam2` 当前提供的是本地测试用的轻量级 fallback tokenizer，属于按字符映射的占位实现，不是生产级 BERT tokenizer：每个 caption 字符（rune）映射为占位 token ID `int64(rune) + 1000`（位于 CLS `101` 与 SEP `102` 之间），这些 ID 不是 BERT 词表 ID，不能当作有语义的 token 使用。`AcquireOrPlaceholder` 优先加载缓存 tokenization 文件，回退时会输出显式告警日志；`LoadCachedOnly` 在缓存缺失时直接报错而不回退。正式的开放词汇场景建议先用 Python 预先 tokenize，再加载缓存的 tokenization 文件。

## 项目结构

```
raven-onnxruntime/
├── ort/                        # ONNX Runtime 底层封装
│   ├── api.go                  # ONNX C API 结构体与 purego 函数绑定
│   ├── onnxruntime.go          # Engine 初始化、API 注册、错误码映射
│   ├── session.go              # Session / SessionOptions 管理
│   ├── value.go                # Tensor 创建与数据读取
│   ├── utils.go                # 通用工具函数
│   ├── utils_unix.go           # Unix 平台适配
│   ├── utils_windows.go        # Windows 平台适配
│   ├── internal/sys/           # 动态库加载（跨平台）
│   │   ├── dll_unix.go
│   │   └── dll_windows.go
│   └── ortlog/                 # 结构化日志包
│       └── ortlog.go
├── vision/                     # 计算机视觉模型封装
│   ├── onnx.go                 # OnnxConfig 全局 Engine 单例与 Session 选项配置
│   ├── draw.go                 # 检测框/标签绘制
│   ├── fonts/                  # 绘制字体
│   ├── yolo26/                 # YOLO26 模型（det/seg/pose/obb/cls）
│   ├── yolov11/                # YOLOv11 模型（det/seg/pose/obb/cls）
│   ├── rfdetr/                 # RF-DETR 模型（det/seg）
│   ├── ltdetr/                 # LTDETR 模型（det）
│   ├── edgecrafter/            # EdgeCrafter 模型（det/seg/pose）
│   ├── sam2/                   # SAM2 图像分割
│   ├── sam3/                   # SAM3H / SAM3.1 图像分割
│   └── depth_anything3/        # Depth-Anything-3 深度估计
├── include/                    # ONNX Runtime C API 头文件
├── examples/                   # 使用示例
├── assets/                     # 项目资源
├── go.mod
└── go.sum
```

## 快速开始

### 安装

```bash
go get github.com/DavidSche/raven-onnxruntime
```

### 前置条件

- Go 1.24+
- ONNX Runtime 共享库（`onnxruntime.dll` / `libonnxruntime.so` / `libonnxruntime.dylib`）
- 模型统一放在仓库根目录 `models/`，可通过 `RAVEN_MODELS_DIR` 覆盖
- ONNX Runtime 路径可通过 `RAVEN_ORT_LIB_PATH` 覆盖

### GPU 加速

`OnnxConfig` 支持可选的 CUDA 和 CoreML 执行提供器（Execution Provider）。NVIDIA
平台使用 CUDA，Apple 平台使用 CoreML；除非确认运行库同时提供这两种 Provider，
否则不要同时启用。

```go
import (
    "runtime"

    "github.com/DavidSche/raven-onnxruntime/ort"
)

cfg := yolo26.DefaultDetConfig()
cfg.OnnxRuntimeLibPath = "lib/onnxruntime.dll"

switch runtime.GOOS {
case "darwin":
    // Apple GPU / Apple Neural Engine
    cfg.UseCoreML = true
    cfg.CoreMLOpts = &ort.CoreMLProviderOptions{
        MLComputeUnits: "cpuAndGPU", // all | cpuAndGPU | cpuAndNeuralEngine | cpuOnly
    }
case "windows", "linux":
    // NVIDIA GPU
    cfg.UseCuda = true
}
```

CUDA 需要使用 ONNX Runtime GPU 构建版本，并安装该构建要求的 CUDA/cuDNN 运行
时。较新的官方包通常对应 CUDA 12.x + cuDNN 9.x；ONNX Runtime 1.27+ 的 GPU 包
默认使用 CUDA 13.0。请确保 CUDA 与 cuDNN 共享库位于 Windows `PATH`，或 Unix/
macOS 的 `LD_LIBRARY_PATH`/`DYLD_LIBRARY_PATH`。

CoreML 需要使用带 CoreML 执行提供器的 macOS 共享库（构建参数
`--use_coreml`）。CoreML 要求 macOS 10.15+；建议使用搭载 Apple Neural Engine
的设备以获得最佳性能。

如果 `AvailableProviders()` 中没有所选执行提供器，`OnnxConfig.New()` 会直接返
回错误。如果 Provider 已检测到但启用失败，初始化会记录 Warn 日志并降级到 CPU。
`cfg.New()` 后可确认实际检测到的 Provider：

```go
providers, err := cfg.OnnxEngine.AvailableProviders()
if err != nil {
    panic(err)
}
log.Printf("available providers: %v", providers)
```

更多算子支持范围和 Provider 专属选项，请参考官方
[CUDA](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)
和 [CoreML](https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html)
文档。

### YOLO26 检测

```go
package main

import (
    "image"
    "os"

    "github.com/DavidSche/raven-onnxruntime/vision/yolo26"
)

func main() {
    cfg := yolo26.DefaultDetConfig()
    cfg.ModelPath = "models/yolo26/yolo26m.onnx"
    cfg.OnnxRuntimeLibPath = "lib/onnxruntime.dll"
    cfg.UseCuda = true

    engine, err := yolo26.NewDetEngine(cfg)
    if err != nil {
        panic(err)
    }
    defer engine.Destroy()

    img := loadImage("test.jpg")
    results, err := engine.Predict(img)
    // 或批量推理：
    // batchResults, err := engine.PredictBatch([]image.Image{img1, img2, img3})
}
```

### YOLO26 姿态

```go
cfg := yolo26.DefaultConfig()
cfg.ModelPath = "models/yolo26/yolo26m-pose.onnx"
cfg.OnnxRuntimeLibPath = "lib/onnxruntime.dll"
cfg.NumKeyPoints = 17

engine, err := yolo26.NewPoseEngine(cfg)
defer engine.Destroy()

results, err := engine.Predict(img)
// results[i].KeyPoints 包含 17 个关键点坐标与置信度
```

### RF-DETR 检测

```go
cfg := rfdetr.DefaultDetConfig()
cfg.ModelPath = "models/rf-detr/rf-detr-base-coco.onnx"
cfg.OnnxRuntimeLibPath = "lib/onnxruntime.dll"

engine, err := rfdetr.NewDetEngine(cfg)
defer engine.Destroy()

results, err := engine.Predict(img)
// 或批量推理（自动检测动态 batch 支持）：
// batchResults, err := engine.PredictBatch([]image.Image{img1, img2})
```

### LTDETR 检测

```go
cfg := ltdetr.DefaultDetConfig()
cfg.ModelPath = "models/ltdetr/dinov3_vits16-ltdetr-coco.onnx"
cfg.OnnxRuntimeLibPath = "lib/onnxruntime.dll"

engine, err := ltdetr.NewDetEngine(cfg)
defer engine.Destroy()

results, err := engine.Predict(img)
// 或批量推理：
// batchResults, err := engine.PredictBatch([]image.Image{img1, img2})
```

### EdgeCrafter 检测

```go
cfg := edgecrafter.DefaultDetConfig()
cfg.ModelPath = "models/ecdet/ecdet_s.onnx"
cfg.OnnxRuntimeLibPath = "lib/onnxruntime.dll"

engine, err := edgecrafter.NewDetEngine(cfg)
defer engine.Destroy()

results, err := engine.Predict(img)
// 或批量推理：
// batchResults, err := engine.PredictBatch([]image.Image{img1, img2})
```

### EdgeCrafter 分割

```go
cfg := edgecrafter.DefaultSegConfig()
cfg.ModelPath = "models/ecdet/ecseg_s.onnx"
cfg.OnnxRuntimeLibPath = "lib/onnxruntime.dll"

engine, err := edgecrafter.NewSegEngine(cfg)
defer engine.Destroy()

results, err := engine.Predict(img)
// results[i].Mask 包含实例分割掩码
```

### EdgeCrafter 姿态估计

```go
cfg := edgecrafter.DefaultPoseConfig()
cfg.ModelPath = "models/ecdet/ecpose_s.onnx"
cfg.OnnxRuntimeLibPath = "lib/onnxruntime.dll"

engine, err := edgecrafter.NewPoseEngine(cfg)
defer engine.Destroy()

results, err := engine.Predict(img)
// results[i].KeyPoints 包含关键点坐标
```

### SAM2 分割

```go
cfg := sam2.DefaultConfig()
cfg.ModelPath = "models/sam2"
cfg.OnnxRuntimeLibPath = "lib/onnxruntime.dll"

engine, err := sam2.NewEngine(cfg)
defer engine.Destroy()

ctx, err := engine.EncodeImage(img)
defer ctx.Destroy()

points := []sam2.Point{{X: 320, Y: 240, Label: 1}}
mask, score, err := ctx.Decode(points)
```

### SAM3 分割

```go
cfg := sam3.DefaultConfig()
cfg.ModelPath = "models/sam3"
cfg.OnnxRuntimeLibPath = "lib/onnxruntime.dll"

engine, err := sam3.NewEngine(cfg)
defer engine.Destroy()

ctx, err := engine.EncodeImage(img)
defer ctx.Destroy()

points := []sam3.Point{{X: 320, Y: 240, Label: sam3.LabelForeground}}
mask, score, err := ctx.Decode(points)
```

### Depth-Anything-3 深度估计

```go
cfg := depth_anything3.DefaultConfig()
cfg.ModelPath = "models/da3-small/da3-small_518x518.onnx"
cfg.OnnxRuntimeLibPath = "lib/onnxruntime.dll"

engine, err := depth_anything3.NewEngine(cfg)
defer engine.Destroy()

result, err := engine.Predict(img)
// result.Depth 包含深度图 (H, W)
// result.Confidence 包含深度置信度图 (H, W)

// 可视化：伪彩色深度图
colorImg := depth_anything3.DepthToColormap(result)
// 可视化：深度图叠加到原图
overlayImg := depth_anything3.DrawDepthOverlay(img, result, 0.5)
// 可视化：带置信度过滤的深度图
confImg := depth_anything3.DrawDepthWithConfidence(result, 0.3)
```

## 日志配置

默认使用标准库 `log` 输出。可通过 `ortlog.SetLogger()` 注入自定义 Logger：

```go
import "github.com/DavidSche/raven-onnxruntime/ort/ortlog"

ortlog.SetLogger(myZapLogger) // 实现 ortlog.Logger 接口
```

## ONNX Runtime 1.29 / 1.30 / 1.31 / 1.32 新增 API

绑定已对齐 ONNX Runtime 1.32.0（ORT_API_VERSION 32）。默认 API 版本现为 **32**（原 28）；新增五个 C API 绑定：

| ORT 版本 | C API（OrtApi 索引） | Go 绑定 |
|----------|---------------------|---------|
| 1.29 | `SessionOptionsSetWeightlessSourceModelBuffer`（#424） | `SessionOptions.SetWeightlessSourceModelBuffer` |
| 1.30 | `KernelContext_GetPreallocatedOutput`（#425） | 底层 `ortApi.KernelContext_GetPreallocatedOutput` |
| 1.31 | `SessionOptionsSetEpContextDataReadFunc`（#426） | 底层 `ortApi.SessionOptionsSetEpContextDataReadFunc` |
| 1.31 | `GetModelPackageApi`（#427） | 底层 `ortApi.GetModelPackageApi` |
| 1.32 | `EpDevice_GetMemoryCapacity`（#428） | 底层 `ortApi.EpDevice_GetMemoryCapacity` |

### 版本协商（自动降级）

引擎兼容旧版运行时：若请求（或默认）版本不可用，自动降级到所加载库支持的最高版本并输出警告。

```go
engine, err := ort.NewEngine(libPath, ort.WithApiVersion(ort.ApiVersion32))
if err != nil {
    log.Fatal(err)
}
defer engine.Destroy()

// 实际协商到的版本（1.32+ 库上为 32，旧库自动降低）
apiver := engine.GetApiVersion()
ortVersion := engine.GetVersion() // 例如 "1.32.0"
```

### 1.29：无权重 EPContext 的内存源模型

从**无权重 EPContext 模型**创建 session 时，EP 可能需要源模型的初始化器数据。`SetWeightlessSourceModelBuffer` 以内存字节缓冲提供——适用于源模型不在磁盘上的场景（如打包内嵌或网络下载）：

```go
opts, err := engine.NewSessionOptions()
if err != nil {
    log.Fatal(err)
}
defer opts.Destroy()

// sourceOnnx：原始（带权重）模型的字节内容
if err := opts.SetWeightlessSourceModelBuffer(sourceOnnx); err != nil {
    // 需要 ONNX Runtime 1.29+；旧库返回错误
    log.Fatal(err)
}

session, err := engine.NewSession("model.ep.context.onnx", opts)
if err != nil {
    log.Fatal(err)
}
defer session.Destroy()
```

注意事项：

- 调用方保留缓冲区所有权；其必须在 **session 生命周期内保持有效**。
- 若同时提供缓冲（本调用）与文件路径（session 配置 `ep.context_source_model_path`），EP 优先使用缓冲。
- 需要 ONNX Runtime 1.29+；旧版库上该方法返回描述性错误。

### 1.30：自定义 kernel 的预分配输出

`KernelContext_GetPreallocatedOutput`（OrtApi #425）允许自定义 Op kernel 在 `Compute` 内借用调用方预分配的输出 `OrtValue`，避免输出拷贝。本仓在 `ortApi` 结构体层面完成绑定（`KernelContext_GetPreallocatedOutput`，API 版本 ≥ 30 时注册），供通过原始 API 函数表开发 kernel 的作者使用；本仓高层 vision/session API 不直接使用它。字段为 nil 表示所加载运行时早于 1.30。

### 1.31：外部 EPContext 数据回调与 Model Package API

ORT 1.31 在 `OrtApi` 末尾追加两个函数，API 版本 ≥ 31 时注册（字段为 nil 表示所加载运行时早于 1.31）：

- `SessionOptionsSetEpContextDataReadFunc`（#426）——注册应用自行管理的外部 EPContext 二进制数据读取回调（`OrtReadNamedBufferFunc`），用于 session 初始化阶段。传 NULL 清除已注册的回调。声明 `OrtEpContextDataCallbackSupportFlags_READ` 的 EP 会从其 `OrtEpContextConfig` 取用该回调；若外部 EPContext 节点被分配到不支持 READ 的 EP，session 初始化会在该 EP 的 `Compile()` 前直接失败。
- `GetModelPackageApi`（#427）——返回稳定的 `OrtModelPackageApi` 表（Model Package 选项/上下文检视、组件与变体选择、以及按选中变体创建 session）。该表由 ONNX Runtime 拥有，不需释放。

两者均仅在 `ortApi` 结构体层面绑定（沿用 1.30 的做法）：本仓高层 vision/session API 目前尚未使用 Model Package。

### 1.32：设备显存容量查询

ORT 1.32 在 `OrtApi` 末尾追加 `EpDevice_GetMemoryCapacity`（#428），API 版本 ≥ 32 时注册（字段为 nil 表示所加载运行时早于 1.32）。它向执行提供者查询指定设备的显存总容量和/或当前可用量：设备显存传 `DeviceMemoryTypeDefault`，共享/锁页主机可访问内存传 `DeviceMemoryTypeHostAccessible`；两个输出指针可为 nil，但至少一个必须非 nil。具体支持情况取决于 EP，所选内存类型不支持时返回 `ORT_NOT_IMPLEMENTED`。

沿用 1.30/1.31 的做法，仅在 `ortApi` 结构体层面绑定：本仓高层 vision/session API 目前尚未使用显存容量查询。

## 依赖

- [ebitengine/purego](https://github.com/ebitengine/purego) — 零 CGO 调用 C 共享库
- [up-zero/gotool](https://github.com/up-zero/gotool) — 图像处理与工具函数
- [golang.org/x/image](https://pkg.go.dev/golang.org/x/image) — 图像格式支持


## 致谢

本项目代码最初来源于 [go-vision](https://github.com/GetcharZp/go-vision) 和 [onnxruntime_purego](https://github.com/GetcharZp/onnxruntime_purego) 两个独立仓库，在此对 GetcharZp 表示感谢！

## 许可与声明

- 本仓库采用 Apache 2.0 许可，见 [`LICENSE`](./LICENSE)。
- 第三方声明已汇总到 [`NOTICE`](./NOTICE) 和 [`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md)。
- 随仓库附带的 `NotoSansSC-Regular.ttf` 字体采用 SIL Open Font License 1.1。
- 如果你在分发本项目时同时分发 ONNX Runtime 二进制文件，请一并附带其上游许可与声明。
