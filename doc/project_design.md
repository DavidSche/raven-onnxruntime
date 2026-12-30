# raven-onnxruntime 项目设计文档

> 版本: v1.1  
> 日期: 2026-07-28  
> 项目: [raven-onnxruntime](https://github.com/DavidSche/raven-onnxruntime)

---

## 1. 项目概述

### 1.1 项目定位

raven-onnxruntime 是一个**纯 Go 语言**实现的 ONNX Runtime 视觉模型推理库。通过 [purego](https://github.com/ebitengine/purego) 技术实现了**零 CGO** 调用 ONNX Runtime 共享库（DLL/.so/.dylib），从而避免了 CGO 带来的交叉编译复杂性。

### 1.2 设计目标

| 目标 | 说明 |
|------|------|
| 🚀 高性能 | 批量推理、零分配热路径、快速图像预处理 |
| 🛡️ 高可靠性 | 线程安全、资源生命周期管理、自动版本协商 |
| 📦 开箱即用 | 自动 I/O 名称解析、泛型 NMS、自动输入尺寸检测 |

### 1.3 技术栈

| 技术 | 用途 |
|------|------|
| Go 1.24+ | 开发语言 |
| [purego](https://github.com/ebitengine/purego) | 零 CGO 调用 C 共享库 |
| ONNX Runtime | 模型推理引擎 |
| [gotool](https://github.com/up-zero/gotool) | 图像处理工具集 |
| golang.org/x/image | TrueType 字体渲染 |

---

## 2. 系统架构

### 2.1 分层架构图

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              User Application                                │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  vision/  (视觉模型层 - Computer Vision Model Layer)                         │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                     Predictor 接口层                                  │   │
│  │  Predictor (统一推理) | BatchPredictor (批量) | DepthPredictor (深度) │   │
│  │  Prompt (运行时提示)   | Detection (统一结果类型)                     │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
│  ┌───────┐ ┌────────┐ ┌────────┐ ┌────────┐ ┌─────────┐ ┌─────────┐       │
│  │YOLO26 │ │YOLOv11 │ │RF-DETR │ │LTDETR  │ │EdgeCra- │ │ SAM2/3 │       │
│  │det/   │ │det/    │ │det/seg/│ │det     │ │fter     │ │ seg    │       │
│  │seg/   │ │seg/    │ │kp      │ │        │ │det/seg/ │ │        │       │
│  │pose/  │ │pose/   │ │        │ │        │ │pose     │ │        │       │
│  │obb/cls│ │obb/cls │ │        │ │        │ │         │ │        │       │
│  └───────┘ └────────┘ └────────┘ └────────┘ └─────────┘ └─────────┘       │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                   基础设施层                                           │   │
│  │  OnnxConfig (全局 Engine 单例) | SessionOptions (会话配置)            │   │
│  │  manifest (模型包规范) | modelpath (路径解析)                        │   │
│  │  draw/TextDrawer (可视化) | ortlog (结构化日志)                      │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ort/  (绑定层 - ONNX Runtime Binding Layer)                                │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  Engine                                                             │   │
│  │  ├── handle: uintptr          ← dlopen / LoadLibrary 句柄           │   │
│  │  ├── api: *ortApi             ← ONNX C API 函数表指针               │   │
│  │  ├── funcs: *apiFuncs         ← purego 注册的 Go 函数包装           │   │
│  │  ├── envHandle: EnvHandle     ← ONNX Runtime Environment            │   │
│  │  └── memInfo: MemoryInfoHandle← CPU MemoryInfo                      │   │
│  │                                                                     │   │
│  │  Session                                                           │   │
│  │  ├── handle: SessionHandle                                          │   │
│  │  ├── InputNames / OutputNames  ← 自动从 ONNX 模型元数据读取          │   │
│  │  ├── cachedInputNamePtrs: sync.Map ← 输入名称指针缓存               │   │
│  │  └── outputNameSlices / outputNamePtrs  ← 输出名称预分配缓冲区       │   │
│  │                                                                     │   │
│  │  Value (Tensor)                                                    │   │
│  │  ├── handle: ValueHandle                                            │   │
│  │  ├── shape: []int64           ← 缓存 (首次查询后)                   │   │
│  │  ├── elementCount: int        ← 缓存 (首次查询后)                   │   │
│  │  └── dataRef: any             ← 防止 GC 回收原始数据                │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
│  ┌─────────────────┐ ┌──────────────────┐ ┌──────────────────────────┐     │
│  │  purego bindings │  │ ortlog.Logger    │ │ internal/sys (跨平台)    │     │
│  │  api.go          │  │ (可插拔日志接口)  │ │ dlopen / LoadLibrary   │     │
│  └─────────────────┘ └──────────────────┘ └──────────────────────────┘     │
│                                                                             │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  examples/ (测试与示例层 - Benchmark & Test Layer)                           │
│                                                                             │
│  ┌──────────────┐ ┌───────────────┐ ┌──────────────┐ ┌──────────────┐     │
│  │ 基准测试      │ │ 精度评估      │ │ 模型对比测试  │ │ 视频推理测试  │     │
│  │ bench_*.go   │ │ accuracy_*.go │ │ compare_*.go │ │ video_*.go   │     │
│  └──────────────┘ └───────────────┘ └──────────────┘ └──────────────┘     │
│                                                                             │
├─────────────────────────────────────────────────────────────────────────────┤
│                          ONNX Runtime 共享库                                 │
│                   onnxruntime.dll / libonnxruntime.so / .dylib              │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 2.2 模块依赖关系

```
ort/
├── api.go               ← [独立] ONNX C API 结构体定义
├── onnxruntime.go       ← [依赖 api.go] Engine 实现
├── session.go           ← [依赖 onnxruntime.go] Session 管理
├── value.go             ← [依赖 onnxruntime.go] Tensor 操作
├── utils.go             ← [独立] 工具函数 (cStringToString 等)
├── utils_unix.go        ← [独立] Unix 平台适配
├── utils_windows.go     ← [独立] Windows 平台适配
├── internal/sys/        ← [独立] 动态库加载 (跨平台)
└── ortlog/              ← [独立] 结构化日志

vision/
├── onnx.go              ← [依赖 ort/] OnnxConfig + 全局 Engine 单例
├── predictor.go         ← [独立] 统一接口定义
├── draw.go              ← [独立] 可视化 (依赖 fonts/)
├── manifest/            ← [独立] 模型包规范
├── internal/modelpath/  ← [独立] 模型路径解析
├── yolo26/              ← [依赖 vision/onnx.go, ort/]
├── yolov11/             ← [依赖 vision/onnx.go, ort/]
├── rfdetr/              ← [依赖 vision/onnx.go, ort/]
├── ltdetr/              ← [依赖 vision/onnx.go, ort/]
├── edgecrafter/         ← [依赖 vision/onnx.go, ort/]
├── groundingdino/       ← [依赖 vision/onnx.go, ort/, manifest/]
├── groundedsam2/        ← [依赖 vision/onnx.go, ort/, manifest/]
├── sam2/                ← [依赖 vision/onnx.go, ort/, manifest/]
├── sam3/                ← [依赖 vision/onnx.go, ort/, manifest/]
├── efficientsam3/       ← [依赖 vision/onnx.go, ort/, manifest/]
└── depth_anything3/     ← [依赖 vision/onnx.go, ort/]
```

---

## 3. 核心模块详解

### 3.1 `ort/` — ONNX Runtime 底层绑定

#### 3.1.1 Engine — 引擎生命周期管理

```go
type Engine struct {
    handle  uintptr             // 动态库句柄 (dlopen/LoadLibrary)
    version ApiVersion          // 当前使用的 ONNX API 版本
    api     *ortApi             // ONNX C API 函数表 (429 个函数指针, v1.32)
    funcs   *apiFuncs           // purego 注册的 Go 函数包装 (~60 个)
    envHandle EnvHandle         // ONNX Runtime 环境
    memInfo   MemoryInfoHandle  // CPU 内存信息
}
```

**核心流程:**

```
NewEngine(libPath)
  ├── resolveApiVersion()          ← 1. 解析 API 版本 (参数 > 环境变量 > 默认值)
  ├── sys.LoadLibrary(libPath)     ← 2. 加载动态库
  ├── initApi()                    ← 3. 注册 purego 函数绑定
  │   ├── OrtGetApiBase()          ← 获取 API 基指针
  │   ├── getApi(version)          ← 请求指定版本 API
  │   └── auto-negotiation         ← 失败则自动降级
  ├── initEnv()                    ← 4. 创建 ONNX Environment
  ├── initMemInfo()                ← 5. 创建 CPU MemoryInfo
  └── return Engine

Destroy()
  ├── releaseMemoryInfo()          ← 释放 MemoryInfo
  ├── releaseEnv()                 ← 释放 Environment
  └── sys.FreeLibrary()            ← 卸载动态库
```

**API 版本协商策略:**
1. 优先使用 `WithApiVersion` 选项指定的版本
2. 其次读取 `ORT_API_VERSION` 环境变量
3. 默认使用 `DefaultApiVersion` (当前为 31)
4. 如果请求版本不可用，自动降级到支持的最高版本
5. 降级时输出 Warn 日志

**版本守卫注册 (v1.1 新增):**
- ORT 1.27+ API (`GetMemPatternEnabled`, `GetSessionExecutionMode`, `SessionReleaseCapturedGraph`) 仅在协商版本 ≥ 27 时注册
- ORT 1.28+ API (`GetExperimentalFunction`) 仅在协商版本 ≥ 28 时注册
- ORT 1.29+ API (`SessionOptionsSetWeightlessSourceModelBuffer`) 仅在协商版本 ≥ 29 时注册
- ORT 1.30+ API (`KernelContext_GetPreallocatedOutput`) 仅在协商版本 ≥ 30 时注册
- ORT 1.31+ API (`SessionOptionsSetEpContextDataReadFunc`, `GetModelPackageApi`) 仅在协商版本 ≥ 31 时注册
- ORT 1.32+ API (`EpDevice_GetMemoryCapacity`) 仅在协商版本 ≥ 32 时注册
- 避免在低版本库上访问超出结构体实际大小的函数指针（未定义行为）

#### 3.1.2 Session — 推理会话管理

```go
type Session struct {
    handle           SessionHandle       // ONNX Session 句柄
    engine           *Engine             // 所属 Engine
    InputNames       []string            // 自动读取的输入名称列表
    OutputNames      []string            // 自动读取的输出名称列表
    outputNameSlices [][]byte            // 预分配的输出名称 C 字符串
    outputNamePtrs   []unsafe.Pointer    // 输出名称指针 (避免每次分配)
    cachedInputNamePtrs sync.Map        // 输入名称指针缓存 (线程安全)
}
```

**核心流程 — Run:**

```
Run(inputs map[string]*Value)
  ├── 验证输入/输出数量
  ├── 构建 inputNamePtrs (从 sync.Map 缓存)
  ├── 使用预分配的 outputNamePtrs
  ├── funcs.run()                    ← ONNX Runtime 推理调用
  ├── runtime.KeepAlive()            ← 保护切片不被 GC
  ├── 检查 Status
  └── 返回 map[string]*Value
```

**性能优化:**
- 输出名称 C 字符串在 `initMetadata()` 时预分配，后续 Run 零分配
- 输入名称 C 字符串通过 `sync.Map` 缓存
- `runtime.KeepAlive()` 确保调用期间 Go 对象不被 GC

#### 3.1.3 Value — Tensor 操作

```go
type Value struct {
    handle       ValueHandle    // ONNX Value 句柄
    engine       *Engine        // 所属 Engine
    shape        []int64        // 缓存的形状 (首次查询后)
    elementCount int            // 缓存元素数量 (首次查询后)
    dataRef      any            // 防止 GC 回收原始数据
}
```

**核心流程 — NewTensor:**

```
NewTensor(shape, data)
  ├── parseInputData(data)      ← type switch 解析类型和指针
  ├── createTensorWithDataAsOrtValue  ← C API 调用
  └── return Value{handle, engine, dataRef}

GetTensorData[T](v)
  ├── GetElementCount()
  ├── getTensorTypeAndShapeInfo()
  ├── getTensorElementType()    ← 验证类型匹配
  ├── getTensorMutableData()    ← 获取 C 层数据指针
  ├── unsafe.Slice()            ← 转为 Go 切片
  └── type assert to []T        ← 返回目标类型
```

**支持的数据类型:**
`float32`, `float64`, `int64`, `int32`, `int16`, `int8`, `uint64`, `uint32`, `uint16`, `uint8`, `bool`

#### 3.1.4 SessionOptions — 会话配置

```go
type SessionOptions struct {
    handle      SessionOptionsHandle
    engine      *Engine
    destroyOnce sync.Once          // v1.1: 保证 Destroy 线程安全
}

// 支持的方法:
SetIntraOpNumThreads(n)      // 设置 intra-op 线程数
SetInterOpNumThreads(n)      // 设置 inter-op 线程数
SetExecutionMode(mode)       // 顺序/并行模式
SetMemPattern(enabled)       // 内存模式优化
SetGraphOptimizationLevel(l) // 图优化级别 (ALL/BASIC/EXTENDED)
SetCpuMemArena(useArena)     // CPU 内存 Arena
EnableCUDA()                 // 启用 CUDA Execution Provider

// v1.1 新增 (ORT 1.27+):
GetMemPatternEnabled()       // 查询内存模式是否启用
GetExecutionMode()           // 查询当前执行模式

// v1.1 新增 (ORT 1.28+):
GetExperimentalFunction(name) // 获取实验性函数指针 (Engine 方法)

// v1.2 新增 (ORT 1.29+):
SetWeightlessSourceModelBuffer(data) // 为无权重 EPContext 源模型提供初始化器字节
```

**默认配置 (OnnxConfig.New):**

| 选项 | 值 |
|------|-----|
| IntraOpNumThreads | CPU 核心数 (由 caller 设置) |
| InterOpNumThreads | 1 |
| ExecutionMode | Sequential |
| MemPattern | true |
| GraphOptimizationLevel | ALL |
| CpuMemArena | false (默认禁用，立即归还内存) |
| CUDA | 可选，默认不启用 |

---

### 3.2 `vision/` — 视觉模型层

#### 3.2.1 统一接口体系

```go
// ── Predictor 接口 ──
// 覆盖: 检测 / 分割 / 姿态 / OBB / 开放词汇
type Predictor interface {
    Predict(img image.Image, prompt Prompt) ([]Detection, error)
    Destroy()
}

// ── BatchPredictor 接口 ──
// 可选: 支持动态批量的模型实现此接口
type BatchPredictor interface {
    PredictBatch(imgs []image.Image, prompt Prompt) ([][]Detection, error)
    MaxBatch() int
}

// ── DepthPredictor 接口 ──
// 独立: 深度估计使用独立接口
type DepthPredictor interface {
    PredictDepth(img image.Image) (*DepthMap, error)
    Destroy()
}

// ── Prompt 机制 ──
// 解决不同模型需要不同运行时输入的问题
type Prompt struct {
    Texts  []string          // 文本提示 (开放词汇模型)
    Points []image.Point     // 点提示 (SAM 系列)
    Boxes  []image.Rectangle // 框提示 (未来扩展)
}

func NoPrompt() Prompt          // 标准模型
func TextPrompt(texts...) Prompt // 开放词汇模型
```

#### 3.2.2 统一结果类型

```go
type Detection struct {
    ClassID   int               // 类别 ID
    ClassName string            // 类别名称
    Score     float32           // 置信度
    Box       image.Rectangle   // 检测框
    Mask      *image.Gray       // 实例分割 mask (nil 表示非分割任务)
    KeyPoints []KeyPoint        // 姿态关键点 (nil 表示非姿态任务)
    Corners   []Corner          // OBB 旋转框顶点 (nil 表示非 OBB 任务)
}
```

**设计原则:**
- 使用 `nil` 区分"不适用"与"空列表"
- `ClassName` 由 vision 层填充（开放词汇模型）或由上层调用者填充（COCO 类标签）
- OCR/VLM/Depth 使用独立接口，不纳入此结构

#### 3.2.3 模型引擎工厂模式

每个模型包遵循相同的创建模式：

```
1. Config 结构体     ← 初始化参数
   ├── ModelPath, OnnxRuntimeLibPath  ← 必需
   ├── 推理参数 (ConfThreshold, IOUThreshold 等)
   └── 运行时选项 (UseCuda, NumThreads, ApiVersion 等)

2. DefaultConfig()    ← 默认配置工厂函数
   └── DefaultDetConfig(), DefaultSegConfig() 等 ← 任务特定默认值

3. NewXxxEngine(cfg)  ← 引擎构造函数
   ├── CopyProperties(cfg → OnnxConfig)   ← 反射复制属性
   ├── OnnxConfig.New()                    ← 初始化全局 Engine 单例
   ├── Engine.NewSession()                 ← 创建 ONNX Session
   └── Destroy()                           ← 资源释放
```

#### 3.2.4 全局 Engine 单例

```go
// vision/onnx.go
var engineState struct {
    mu   sync.Mutex
    eng  *ort.Engine
    path string
}

func (cfg *OnnxConfig) New() error {
    // 1. 检查是否已有相同路径的 Engine
    // 2. 检查 Engine 是否存活 (IsAlive)
    // 3. 创建 SessionOptions (配置线程/优化等)
    // 4. 可选启用 CUDA
}
```

**设计要点:**
- `sync.Mutex` + 状态判断替代 `sync.Once`，允许 DLL 加载失败后重试
- `Destroy()` 后的过期单例自动检测并重建
- 跨平台支持: 同一进程只加载一个 DLL

#### 3.2.5 模型包规范 (RMP)

```go
// vision/manifest/manifest.go
// Raven Model Package (RMP) 规范
//
// model_package/
// ├── manifest.json       ← 模型自描述文件
// ├── *.onnx              ← ONNX 模型文件
// └── labels.txt          ← (可选) 标签文件

// manifest.json 格式:
type Manifest struct {
    FormatVersion string            // "1.0"
    ModelType     string            // "grounded-sam2", "yolo26" 等
    ModelVersion  string            // "1.0.0"
    Task          string            // "segmentation", "detection"
    Runtime       string            // "onnxruntime"
    InputSize     []int             // [800, 800]
    Labels        string            // labels.txt
    SubModels     map[string]string // 子模型路径映射
    Params        map[string]any    // 模型参数
}
```

#### 3.2.6 onnx.go — OnnxConfig

```go
type OnnxConfig struct {
    SessionOptions    *ort.SessionOptions
    OnnxEngine        *ort.Engine
    OnnxRuntimeLibPath string
    UseCuda            bool
    NumThreads         int
    ApiVersion         ort.ApiVersion
    EnableCpuMemArena  bool
}
```

**核心功能:**
1. 管理全局 Engine 单例
2. 创建并配置 SessionOptions
3. 可选启用 CUDA（CUDA Execution Provider 不存在时返回错误）

---

### 3.3 支持的模型矩阵

| 模型 | 包路径 | 检测 | 分割 | 姿态 | OBB | 分类 | 深度 | 开放词汇 |
|------|--------|:----:|:----:|:----:|:---:|:----:|:----:|:--------:|
| YOLO26 | `vision/yolo26` | ✅ | ✅ | ✅ | ✅ | ✅ | — | — |
| YOLOv11 | `vision/yolov11` | ✅ | ✅ | ✅ | ✅ | ✅ | — | — |
| RF-DETR | `vision/rfdetr` | ✅ | ✅ | ✅(kp) | — | — | — | — |
| LTDETR | `vision/ltdetr` | ✅ | — | — | — | — | — | — |
| EdgeCrafter | `vision/edgecrafter` | ✅ | ✅ | ✅ | — | — | — | — |
| SAM2 | `vision/sam2` | — | ✅ | — | — | — | — | — |
| SAM3/SAM3.1 | `vision/sam3` | — | ✅ | — | — | — | — | ✅ |
| EfficientSAM3 | `vision/efficientsam3` | — | ✅ | — | — | — | — | ✅ |
| Depth-Anything-3 | `vision/depth_anything3` | — | — | — | — | — | ✅ | — |
| GroundingDINO | `vision/groundingdino` | ✅ | — | — | — | — | — | ✅ |
| Grounded-SAM2 | `vision/groundedsam2` | ✅ | ✅ | — | — | — | — | ✅ |

---

## 4. 关键数据流设计

### 4.1 检测推理数据流 (YOLO26 Det)

```
┌──────────┐
│ Input    │ image.Image
│ Image    │
└────┬─────┘
     │
     ▼
┌──────────┐    1. Resize (保持宽高比)
│preprocess│    2. Normalize (÷255.0 → [0,1])
│          │    3. CHW 排列 (HWC → CHW)
└────┬─────┘    4. CreateTensor (NCHW float32)
     │
     ▼
┌──────────┐    5. ONNX Runtime Run
│Session   │    Input:  [1,3,640,640] float32
│.Run()    │    Output: [1,300,6] float32
└────┬─────┘           [x1,y1,x2,y2,score,class_id]
     │
     ▼
┌──────────┐    6. 过滤低置信度 (ConfThreshold)
│postpro-  │    7. 坐标映射回原图 (÷scale)
│cess      │    8. 边界框 Clamp 到图像范围
└────┬─────┘
     │
     ▼
┌──────────┐
│ Results  │ []DetResult{ClassID, Score, Box}
└──────────┘
```

### 4.2 SAM3 分割数据流 (两阶段)

```
Phase 1 — EncodeImage()
┌──────────┐
│ Image    │
└────┬─────┘
     │
     ├──→ Vision Encoder ──→ {fpn_feat_0, fpn_feat_1, fpn_feat_2, fpn_pos_2}
     │
     └──→ Text Encoder  ──→ {text_features, text_mask}
                            (dummy text encoding for SAM3)
     │
     ▼
┌──────────┐
│ImageCtx  │ 缓存所有特征 + 图像尺寸参数
└──────────┘

Phase 2 — Decode(points)
┌──────────┐
│ Points   │ 用户交互点 [{X,Y,Label}]
└────┬─────┘
     │
     ▼
┌──────────┐  1. pointsToBoxes() — 坐标归一化 + box 格式转换
│ Decoder  │  2. Decoder Session Run
│          │     Input: fpn_feats + text_feats + boxes
└────┬─────┘     Output: {pred_masks, pred_logits, presence_logits}
     │
     ▼
┌──────────┐  3. 选择最佳 mask (sigmoid(pred_logits) × presence_score)
│ postpro- │  4. 双线性插值 upscale 到原图尺寸
│ cess     │  5. 阈值化 (maskThreshold=0.0)
└────┬─────┘
     │
     ▼
┌──────────┐
│ Result   │ image.Image (binary mask) + Score
└──────────┘
```

### 4.3 Grounded-SAM2 数据流 (四阶段)

```
Phase 1: GroundingDINO Image Encoder
  Input Image ──→ Resize(800×800) ──→ ImgNet Normalize ──→ GDINO Image Encoder
                                                              ↓
                                                    Multiscale Features {src_0, pos_0, ...}

Phase 2: GroundingDINO Text Encoder
  Captions ──→ Tokenize (BERT style) ──→ GDINO Text Encoder
                                              ↓
                                    {encoded_text, text_token_mask, ...}

Phase 3: GroundingDINO Detector
  Image Features + Text Features ──→ GDINO Detector
                                          ↓
                                    {pred_boxes, pred_logits}
                                          ↓
                                    Postprocess (sigmoid, filter, sort)

Phase 4: SAM-2 Segmentation
  Input Image ──→ Resize(1024×1024) ──→ SAM2 Image Encoder
                                            ↓
                                    {image_embed, high_res_feat_0/1}
                                            ↓
                              + Detection Boxes ──→ SAM2 Mask Decoder
                                                        ↓
                                                  {masks, iou_predictions}
```

### 4.4 NMS 算法流程

```
Input: []nmsCandidate (score desc sorted)
         ↓
         for each candidate i:
           if suppressed[i]: continue
           keep = append(keep, i)
           for each candidate j > i:
             if suppressed[j]: continue
             iou = computeIOU(box_i, box_j)
             if iou > threshold: suppressed[j] = true
         ↓
Output: []int (kept indices)
```

---

## 5. 结果类型设计

### 5.1 模型专有结果类型

每个模型包定义自己的专有结果类型：

```go
// yolo26 — 5 种任务的结果类型
type DetResult   struct { ClassID int; Score float32; Box image.Rectangle }
type SegResult   struct { ClassID int; Score float32; Box image.Rectangle; Mask *image.Gray }
type PoseResult  struct { ClassID int; Score float32; Box image.Rectangle; KeyPoints []KeyPoint }
type OBBResult   struct { ClassID int; Score float32; Corners [4]image.Point; Center image.Point; Angle float32 }
type ClassResult struct { ClassID int; Score float32 }

// rfdetr — 3 种任务的结果类型
type DetResult      struct { ClassID int; Score float32; Box image.Rectangle }
type SegResult      struct { ClassID int; Score float32; Box image.Rectangle; Mask *image.Gray }
type KpResult       struct { ClassID int; Score float32; Box image.Rectangle; KeyPoints []KeypointResult }

// depth_anything3 — 深度估计结果
type DepthResult struct {
    Depth      []float32   // H×W depth values
    Confidence []float32   // H×W confidence
    Width, Height int
}
```

### 5.2 统一结果类型

```go
type Detection struct {
    ClassID   int
    ClassName string
    Score     float32
    Box       image.Rectangle
    Mask      *image.Gray
    KeyPoints []KeyPoint
    Corners   []Corner
}
```

**设计原则:**
- 使用 `nil` 区分"不适用"与"空列表"（如 Mask==nil 表示非分割任务）
- 开放词汇模型直接填充 ClassName；COCO 标签由上层调用者根据 ID 查表
- Predictor 只负责 Detection 家族（detect/seg/pose/obb/open-vocab）
- OCR/VLM/Depth 使用独立接口

---

## 6. 工程实践

### 6.1 代码组织规范

每个模型包遵循的结构：

```
vision/<model_name>/
├── config.go          ← Config 结构体 + DefaultConfig 工厂函数
├── engine_det.go      ← DetEngine 实现
├── engine_seg.go      ← SegEngine 实现 (可选)
├── engine_pose.go     ← PoseEngine 实现 (可选)
├── engine_obb.go      ← OBBEngine 实现 (可选)
├── engine_cls.go      ← ClsEngine 实现 (可选)
├── engine_kp.go       ← KpEngine 实现 (可选)
├── utils.go           ← 预处理/后处理/NMS 等工具函数
```

### 6.2 错误处理规范

1. 所有外部调用均检查错误
2. 错误信息包含上下文，使用 `%w` 包装
3. 资源释放失败记录 Warn 日志而非 panic
4. 使用 `ortlog.Errorw` 记录结构化错误日志

### 6.3 并发安全规范

1. `Engine.NewTensor` 是 Engine 方法（无全局变量），消除多引擎竞争
2. `sync.Map` 缓存输入名称指针
3. `sync.Mutex` 保护全局 Engine 单例
4. `sync.Once` 保护所有 `Destroy()` 方法（Engine / Session / SessionOptions / Value），确保并发安全且幂等
5. `runtime.KeepAlive()` 保护 GC 期间的 C 数据访问（覆盖 initEnv、NewSession、GetExperimentalFunction、Run、NewTensor 等关键路径）

### 6.4 资源管理规范

1. 每个 `NewXxx` 必须有对应的 `Destroy`
2. `Destroy()` 方法可安全多次调用
3. 初始化失败时使用 `defer` 清理已分配的资源
4. `Value.Destroy()` 清空缓存防止过期访问

### 6.5 环境变量

| 变量名 | 用途 | 默认值 |
|--------|------|--------|
| `RAVEN_MODELS_DIR` | 模型根目录 | `<repo_root>/models/` |
| `RAVEN_ORT_LIB_PATH` | ONNX Runtime 动态库路径 | `<repo_root>/lib/onnxruntime.dll` |
| `ORT_API_VERSION` | ONNX C API 版本 | 31 (自动协商) |
| `RAVEN_USE_CUDA` | 启用 CUDA | false |
| `RAVEN_BENCH_ARTIFACTS_DIR` | 基准测试输出目录 | `<repo_root>/artifacts/benchmarks/` |
| `RAVEN_COCO_DIR` | COCO 数据集图片目录 | `<models>/coco/val2017` |
| `RAVEN_COCO_ANN` | COCO 标注文件路径 | `<models>/coco/annotations/instances_val2017.json` |
| `RAVEN_ACC_MAX_IMAGES` | 精度评估最大图片数 | 100 |

---

## 7. 项目结构

```
raven-onnxruntime/
├── ort/                        # ONNX Runtime 底层绑定
│   ├── api.go                  # ONNX C API 结构体与 purego 函数绑定
│   ├── onnxruntime.go          # Engine 初始化、API 注册、错误码映射
│   ├── session.go              # Session / SessionOptions 管理
│   ├── value.go                # Tensor 创建与数据读取
│   ├── utils.go                # 通用工具函数 (cStringToString 等)
│   ├── utils_unix.go           # Unix 平台适配 (stringToPathPtr)
│   ├── utils_windows.go        # Windows 平台适配 (stringToPathPtr)
│   ├── internal/sys/           # 动态库加载 (跨平台)
│   │   ├── dll_unix.go         # Linux/macOS: dlopen/dlsym/dlclose
│   │   └── dll_windows.go      # Windows: LoadLibrary/GetProcAddress/FreeLibrary
│   └── ortlog/                 # 结构化日志包
│       └── ortlog.go           # Logger 接口 + fallback 实现
│
├── vision/                     # 计算机视觉模型封装
│   ├── onnx.go                 # OnnxConfig 全局 Engine 单例 + Session 选项
│   ├── predictor.go            # 统一推理接口 (Predictor/BatchPredictor/DepthPredictor)
│   ├── draw.go                 # 检测框/标签渲染 (TextDrawer)
│   ├── draw_test.go            # 渲染测试
│   ├── fonts/                  # 渲染字体 (NotoSansSC-Regular.ttf)
│   ├── manifest/               # 模型包规范 (RMP)
│   │   └── manifest.go         # Manifest 结构 + JSON 解析
│   ├── internal/modelpath/     # 模型路径解析
│   │   └── path.go             # RepoRoot/ModelsRoot/ModelPath
│   ├── yolo26/                 # YOLO26 模型 (det/seg/pose/obb/cls)
│   ├── yolov11/                # YOLOv11 模型 (det/seg/pose/obb/cls)
│   ├── rfdetr/                 # RF-DETR 模型 (det/seg/kp)
│   ├── ltdetr/                 # LTDETR 模型 (det)
│   ├── edgecrafter/            # EdgeCrafter 模型 (det/seg/pose)
│   ├── groundingdino/          # GroundingDINO 开放词汇检测
│   ├── groundedsam2/           # Grounded-SAM2 开放词汇分割
│   ├── sam2/                   # SAM2 交互式分割
│   ├── sam3/                   # SAM3/SAM3.1 交互式分割
│   ├── efficientsam3/          # EfficientSAM3 分割
│   └── depth_anything3/        # Depth-Anything-3 深度估计
│
├── internal/
│   └── modelpath/              # 模型路径工具 (公共接口)
│       └── path.go
│
├── include/                    # ONNX Runtime C API 头文件
│   └── onnxruntime_c_api.h     # 参考头文件 (非编译必需)
│
├── models/                     # ONNX 模型文件仓库
│   ├── yolo26/                 # YOLO26 模型 (n/s/m/l 多种尺度)
│   ├── yolo11/                 # YOLOv11 模型
│   ├── rf-detr/                # RF-DETR 模型
│   ├── ltdetr/                 # LTDETR 模型
│   ├── ecdet/                  # EdgeCrafter 模型
│   ├── ecseg/                  # EdgeCrafter 分割模型
│   ├── edgecrafter/            # EdgeCrafter 模型 (备用)
│   ├── sam2/                   # SAM2 模型 (子模型 + manifest)
│   ├── sam3/                   # SAM3 模型 (子模型 + manifest)
│   ├── sam31/                  # SAM3.1 模型
│   ├── da3-small/              # Depth-Anything-3 Small
│   └── yolo26n.onnx            # 示例模型
│
├── examples/                   # 基准测试与示例
│   ├── bench_engine.go         # 基准引擎适配器 (统一接口)
│   ├── bench_runner.go         # 基准运行器 (图片/视频/批量)
│   ├── bench_report.go         # 基准报告生成 (表格/CSV)
│   ├── bench_test.go           # 基准测试用例 (det/seg/pose)
│   ├── accuracy_coco.go        # COCO 数据集 + mAP 计算
│   ├── accuracy_engine.go      # 精度评估引擎适配器
│   ├── accuracy_test.go        # 精度评估测试用例
│   ├── compare_test.go         # 模型对比测试 (YOLO26 vs RF-DETR)
│   ├── compare_video_test.go   # 视频推理对比测试
│   ├── model_specs.go          # 模型规格定义
│   ├── paths.go                # 路径解析工具
│   └── test_helpers.go         # 测试辅助函数
│
├── doc/                        # 文档目录
│   ├── code_review_report.md   # 代码走查报告
│   ├── project_design.md       # 项目设计文档 (本文档)
│   ├── user_manual.html        # 用户手册 (HTML)
│   ├── user_manual_zh.html     # 用户手册中文版 (HTML)
│   ├── api_test.http           # API 测试请求
│   ├── 性能测试使用指南.md      # 性能测试指南
│   └── benchmarking-raven-onnxruntime.html  # 基准测试报告
│
├── go.mod                      # Go 模块定义
├── go.sum                      # Go 依赖锁文件
├── readme.md                   # 项目 README (英文)
├── readme_zh.md                # 项目 README (中文)
├── LICENSE                     # Apache 2.0 许可证
├── NOTICE                      # 第三方声明
└── THIRD_PARTY_NOTICES.md      # 第三方许可详情
```

---

## 8. 依赖管理

### 8.1 外部依赖

| 依赖 | 用途 | 许可证 |
|------|------|--------|
| [ebitengine/purego](https://github.com/ebitengine/purego) | 零 CGO 调用 C 共享库 | Apache 2.0 |
| [up-zero/gotool](https://github.com/up-zero/gotool) | 图像处理 (Resize, Draw) 与工具函数 | MIT |
| [golang.org/x/image](https://pkg.go.dev/golang.org/x/image) | TrueType 字体渲染 | BSD |

### 8.2 版本要求

- Go 1.24+ (泛型支持)
- ONNX Runtime 1.17+ (API 版本自动协商支持 17–28)

---

## 9. 部署指南

### 9.1 前置条件

1. ONNX Runtime 共享库（`onnxruntime.dll` / `libonnxruntime.so` / `libonnxruntime.dylib`）
2. 模型文件（`models/` 目录，可通过 `RAVEN_MODELS_DIR` 覆盖）
3. Go 1.24+

### 9.2 快速启动

```go
package main

import (
    "github.com/DavidSche/raven-onnxruntime/vision/yolo26"
)

func main() {
    cfg := yolo26.DefaultDetConfig()
    cfg.OnnxRuntimeLibPath = "path/to/onnxruntime.dll"
    cfg.UseCuda = true

    engine, err := yolo26.NewDetEngine(cfg)
    if err != nil { panic(err) }
    defer engine.Destroy()

    results, err := engine.Predict(image)
    // 或批量推理:
    // results, err := engine.PredictBatch([]image.Image{img1, img2, img3})
}
```

### 9.3 配置覆盖

```bash
# 指定模型目录
export RAVEN_MODELS_DIR=/data/models

# 指定 ONNX Runtime 路径
export RAVEN_ORT_LIB_PATH=/usr/lib/libonnxruntime.so

# 启用 CUDA
export RAVEN_USE_CUDA=1

# 指定 ONNX API 版本
export ORT_API_VERSION=23
```

---

## 10. 扩展指南

### 10.1 添加新模型

添加新模型遵循以下步骤：

1. **在 `vision/` 下创建包目录**

```
vision/newmodel/
├── config.go          ← Config + DefaultConfig
├── engine.go          ← NewEngine + Predict + Destroy
└── utils.go           ← 预处理/后处理
```

2. **实现必要接口**
   - 实现 `Predictor` 接口（单帧推理）
   - 可选实现 `BatchPredictor` 接口（批量推理）
   - 实现 `Destroy()` 方法

3. **注册到基准测试**
   - 在 `examples/model_specs.go` 中添加模型规格
   - 在 `examples/bench_engine.go` 中添加适配器

### 10.2 自定义 Logger

```go
import "github.com/DavidSche/raven-onnxruntime/ort/ortlog"

// 实现 Logger 接口
type MyLogger struct{}
func (l *MyLogger) Debugw(msg string, keysAndValues ...interface{}) {}
func (l *MyLogger) Infow(msg string, keysAndValues ...interface{}) {}
func (l *MyLogger) Warnw(msg string, keysAndValues ...interface{}) {}
func (l *MyLogger) Errorw(msg string, keysAndValues ...interface{}) {}

// 注入全局 Logger
ortlog.SetLogger(&MyLogger{})
```

---

## 11. 版本规划

| 版本 | 计划内容 |
|------|----------|
| v1.0 | 初始版本 — 支持 10 个模型家族、20+ 视觉任务，ONNX Runtime 1.26.0 |
| v1.1 | 升级至 ONNX Runtime 1.28.0，新增 1.27/1.28 API 封装，`sync.Once` 统一资源管理，`runtime.KeepAlive` 内存安全加固 |
| v1.2 | 当前版本 — 升级至 ONNX Runtime 1.32.0（C API 32），新增 1.29/1.30/1.31/1.32 API 封装（weightless source model buffer、kernel 预分配输出、EPContext 数据读取回调、Model Package API、设备显存容量查询） |
| v1.3 | GroundingDINO 生产级 tokenization |
| v2.0 | 多 Engine 支持、Tensor 池化、视频流流水线 |

---

*本文档基于 raven-onnxruntime 源码分析，覆盖全部核心模块的设计与实现细节。*
