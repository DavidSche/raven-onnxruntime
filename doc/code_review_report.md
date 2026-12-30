# raven-onnxruntime 代码走查报告

> 版本: v1.0  
> 日期: 2026-06-25  
> 审查范围: 全部源代码（`ort/`, `vision/`, `internal/`, `examples/`）

---

## 1. 审查结论

| 维度 | 评分 | 说明 |
|------|------|------|
| 架构设计 | ★★★★☆ 4.5/5 | 三层架构清晰，接口抽象合理 |
| 代码质量 | ★★★★☆ 4.0/5 | 错误处理完善，但存在一定代码重复 |
| 性能优化 | ★★★★★ 5.0/5 | 零分配热路径、批量推理、快速预处理 |
| 可靠性 | ★★★★★ 4.5/5 | 资源管理、并发安全、错误检查到位 |
| 可测试性 | ★★★☆☆ 3.0/5 | 基准测试丰富，但单元测试覆盖不足 |
| 文档 | ★★★★☆ 4.0/5 | README 完善，有中英文版本 |

**总体评分: ★★★★☆ (4.2/5)**

---

## 2. 架构评估

### 2.1 整体架构

```
┌─────────────────────────────────────────────────────────────┐
│                    User Application                          │
├─────────────────────────────────────────────────────────────┤
│                   vision/ (Model Layer)                      │
│   Predictor / BatchPredictor / DepthPredictor 接口            │
│   OnnxConfig 全局 Engine 单例                                 │
│   manifest 模型包规范                                         │
├─────────────────────────────────────────────────────────────┤
│                   ort/ (Binding Layer)                        │
│   Engine (DLL/API/环境) → Session (I/O/Run) → Value (Tensor) │
├─────────────────────────────────────────────────────────────┤
│                    ONNX Runtime DLL/.so/.dylib               │
└─────────────────────────────────────────────────────────────┘
```

### 2.2 架构评分: ★★★★☆ (4.5/5)

**优势：**
- 三层架构职责明确，`ort/` 层封装 ONNX Runtime 底层，`vision/` 层提供高级视觉模型接口
- `Predictor` / `BatchPredictor` / `DepthPredictor` 的统一接口抽象设计良好
- `Prompt` 机制优雅解决了不同模型（标准检测 vs 开放词汇）的运行时输入差异

**改进建议：**
- 部分模型（如 GroundingDINO 和 Grounded-SAM2）的 tokenization 逻辑完全复制，应抽取到公共包

---

## 3. 代码质量详细分析

### 3.1 优秀实践 ✅

#### 3.1.1 错误处理
所有 `CopyProperties` 调用均检查并返回错误，无一遗漏。

```go
// vision/yolo26/engine_det.go
oc := new(vision.OnnxConfig)
if err := convertutil.CopyProperties(cfg, oc); err != nil {
    return nil, fmt.Errorf("failed to copy config properties: %w", err)
}
```

#### 3.1.2 内存安全
`runtime.KeepAlive()` 确保 C 调用期间 GC 不会回收 Go 切片：

```go
// ort/session.go
runtime.KeepAlive(inputNameSlices)
runtime.KeepAlive(s.outputNameSlices)
```

#### 3.1.3 资源管理
`Value.Destroy()` 清空缓存的 `shape`, `dataRef` 等元数据，防止过期访问：

```go
// ort/value.go
func (v *Value) Destroy() {
    if v.handle != 0 {
        v.engine.funcs.releaseValue(v.handle)
        v.handle = 0
    }
    v.dataRef = nil
    v.shape = nil
    v.elementCount = 0
}
```

#### 3.1.4 并发安全
- `sync.Map` 缓存输入名称指针，避免高并发下 map 竞争
- `sync.Mutex` 替代 `sync.Once` 实现可重试单例（DLL 加载失败可重试）

#### 3.1.5 API 版本协商
自动降级到 ONNX Runtime 支持的最高 API 版本：

```go
// ort/onnxruntime.go
for _, candidate := range supportedApiVersions {
    if candidate >= e.version { continue }
    candidateApi := getApi(candidate)
    if candidateApi != nil {
        e.api = candidateApi
        e.version = candidate
        break
    }
}
```

#### 3.1.6 泛型复用
统一 NMS 函数，各模型只需实现 `nmsCandidate` 接口：

```go
// vision/yolo26/util.go
type nmsCandidate interface {
    GetBox() [4]float32
    GetScore() float32
}

func nms[T nmsCandidate](cands []T, iouThresh float32) []int { ... }
```

#### 3.1.7 性能监控
每 60 帧输出一次分段耗时日志，方便定位瓶颈：

```go
// vision/yolo26/engine_det.go
func (e *DetEngine) logPredictTimings(...) {
    count := atomic.AddUint64(&e.runCount, 1)
    if count%60 != 0 { return }
    ortlog.Infow("yolo26 det timings",
        "preprocess", preprocessElapsed,
        "run", runElapsed,
        "postprocess", postprocessElapsed,
        "total", totalElapsed)
}
```

#### 3.1.8 环境变量覆盖
丰富的环境变量支持，便于在不同部署环境中覆盖配置：

| 变量 | 用途 |
|------|------|
| `RAVEN_MODELS_DIR` | 覆盖模型目录 |
| `RAVEN_ORT_LIB_PATH` | 覆盖 ONNX Runtime 动态库路径 |
| `ORT_API_VERSION` | 强制指定 ONNX C API 版本 |
| `RAVEN_USE_CUDA` | 启用 CUDA |
| `RAVEN_ACC_MAX_IMAGES` | 精度评估最大图片数 |

---

### 3.2 潜在问题 ⚠️

#### 问题 1: 代码重复 — 预处理逻辑大量复制

多个模型包中 CHW 格式转换代码几乎完全相同，但分散在各自包中：

| 文件 | 行数 | 内容 |
|------|------|------|
| `vision/yolo26/util.go` | ~80 行 | fillCHWFromRGBA, fillCHWFromRGB24 |
| `vision/yolov11/utils.go` | ~60 行 | 同上，参数略有不同 |
| `vision/rfdetr/utils.go` | ~60 行 | 增加了 ImageNet 归一化 |
| `vision/edgecrafter/utils.go` | ~60 行 | 同样增加了归一化 |
| `vision/ltdetr/utils.go` | ~60 行 | 同上 |

**影响:** 维护成本高，新模型或预处理逻辑变更需要修改所有包。

**建议:** 提取公共预处理工具函数到 `vision/` 包，例如 `vision/preprocess.go`：

```go
package vision

// CHWFromRGBA converts *image.RGBA pixels to CHW float32 format with optional normalization
func CHWFromRGBA(data []float32, pix []byte, stride, inputSize int, means, stds *[3]float32) { ... }

// CHWFromImage converts any image.Image to CHW format with fast path for RGBA/NRGBA
func CHWFromImage(data []float32, img image.Image, inputSize int, means, stds [3]float32) { ... }
```

#### 问题 2: Resource Leak — 错误路径可能漏释放 outputValues

多个引擎的 `Predict` 方法在错误检查后直接 `return`，未释放已分配的资源：

```go
// yolo26/engine_pose.go:107-109
if !ok || outputValue == nil {
    return nil, fmt.Errorf("output %q does not exist", outputName)
    // ⚠️ outputValues 中其他 Value 未释放！
}
```

**影响:** 高频推理场景下可能造成 C 层资源泄漏。

**修复建议:** 使用辅助函数确保统一释放：

```go
func safeDestroyAll(values map[string]*ort.Value) {
    for _, v := range values {
        if v != nil { v.Destroy() }
    }
}

// 在函数入口 defer
defer safeDestroyAll(outputValues)
```

#### 问题 3: 硬编码调试输出 — SAM3

```go
// sam3/engine.go:93-107
fmt.Printf("[SAM3 VIS] %s shape=%v range=[%.4f,%.4f]\n", name, shape, vmin, vmax)
// sam3/engine.go:167
fmt.Printf("[SAM3 TEXT] features shape=%v mask shape=%v\n", textFeatShape, textMaskShape)
```

**影响:** 生产环境产生不必要的 stdout 输出，可能干扰日志系统。

**建议:** 改用 `ortlog.Infow()` 结构化日志，或加入构建标签控制。

#### 问题 4: GroundingDINO Tokenization 不安全

```go
// groundingdino/utils.go:60
inputIdsData[i*seqLen+j+1] = int64(ch) + 1000  // ⚠️ 字符哈希不等于 BERT token ID
```

**影响:** 这种简陋的 tokenization 会导致文本理解严重错误，开放词汇检测功能不可用。

**建议:** 在 README 中明确标注此限制，推荐使用 Python 预 tokenize + 缓存机制（代码中已有 `loadCachedTokenization` 支持）。

#### 问题 5: GroundingDINO 与 Grounded-SAM2 Tokenization 完全复制

`groundingdino/utils.go` 和 `groundedsam2/utils.go` 中的以下函数完全相同：

- `tokenizeCaptions()`
- `simpleTokenize()`
- `loadCachedTokenization()`
- `deserializeTokenization()`
- `sanitizeFilename()`

**建议:** 提取到公共包如 `vision/tokenizer/`。

#### 问题 6: 单元测试覆盖不足

`vision/` 下仅 `draw_test.go` 一个测试文件：

| 包 | 测试文件 | 覆盖内容 |
|----|----------|----------|
| `vision/` | 1 个 | TextDrawer |
| `ort/` | 0 个 | — |
| `yolo26/` | 0 个 | — |
| `yolov11/` | 0 个 | — |
| `rfdetr/` | 0 个 | — |

对比之下 `examples/` 下的基准测试非常丰富（bench_test.go, accuracy_test.go, compare_test.go 等），但基准测试不能替代单元测试。

**建议:** 为核心算法（NMS、IOU 计算、坐标转换、预处理）添加单元测试。

#### 问题 7: 模型路径配置分散

模型默认路径通过多种方式配置，但不够统一：

- `modelpath.ModelPath()` — `internal/modelpath/path.go`
- `ExampleModelPath()` — `examples/paths.go`
- 各模型的 `DefaultConfig()` 中内联路径

各默认配置中模型的文件名可能不同（如 `yolo26m.onnx` vs `yolo26s.onnx`），用户在替换模型时需要手动修改多处。

#### 问题 8: EdgeCrafter 姿态估计缺少关键点置信度

```go
// edgecrafter/engine_pose.go:221
Score: 1.0, // Raw model doesn't output keypoint confidence
```

**影响:** 姿态估计结果无法过滤低质量的关键点，影响下游应用的可靠性。

---

## 4. 性能分析

### 4.1 当前性能特征

| 特性 | 状态 | 说明 |
|------|------|------|
| 批量推理 | ✅ | `PredictBatch` 单次 ONNX Run 处理整个 batch |
| 零分配热路径 | ✅ | 输出名称缓冲区复用，`sync.Map` 缓存输入指针 |
| 快速预处理 | ✅ | 直接读取 `*image.RGBA` 像素字节，绕过 `image.At()` |
| 线程配置 | ✅ | `IntraOpNumThreads` / `InterOpNumThreads` 可配置 |
| CUDA 支持 | ✅ | CUDA Execution Provider |
| 内存 Arena | ✅ | `CpuMemArena` 可选，默认关闭（立即归还内存） |
| 图优化 | ✅ | `GraphOptimizationLevelAll` |
| 分段耗时 | ✅ | 每 60 帧输出预处理/推理/后处理耗时 |

### 4.2 优化建议

1. **考虑添加 `imageutil.Resize` 的 fast path**：对于大量帧推理，Resize 是预处理中的主要瓶颈
2. **模型预热支持**：在 `NewEngine` 中添加可选的 warmup 推理，避免首次推理的冷启动延迟
3. **Tensor 池化**：高频场景下可复用 Tensor 对象减少 GC

---

## 5. 安全分析

### 5.1 安全特性检查清单

| 检查项 | 状态 | 说明 |
|--------|------|------|
| 边界框坐标 Clamp | ✅ | 所有引擎的坐标均 clamp 到图像边界 |
| 空输入检查 | ✅ | `Session.Run()` 返回 error 而非 panic |
| 空指针检查 | ✅ | 所有输出值访问前检查 nil |
| 类型推导安全 | ✅ | `parseInputData` 使用 type switch |
| GC 安全 | ✅ | `runtime.KeepAlive()` 保护 C 调用期间的 Go 对象 |
| CGO 安全 | ✅ | 纯 `purego` 零 CGO，无 C 工具链依赖 |

### 5.2 潜在安全问题

- `unsafe.Pointer` 的大量使用需要确保内存对齐和生命周期正确，当前实现已通过 `KeepAlive` 和 `dataRef` 保护

---

## 6. 覆盖率统计

### 6.1 文件统计

| 目录 | Go 源文件数 | 测试文件数 | 测试覆盖率(估计) |
|------|-------------|-----------|------------------|
| `ort/` | 8 | 0 | ~0% |
| `vision/` | >40 | 1 | ~2% |
| `internal/` | 1 | 0 | ~0% |
| `examples/` | ~12 | 7 | N/A(基准测试) |

### 6.2 建议优先添加测试的模块

1. **NMS 算法** (`yolo26/util.go`, `yolov11/utils.go`) — 核心后处理逻辑
2. **IOU 计算** (`yolo26/util.go`, `yolov11/utils.go`) — 关键度量函数
3. **坐标转换** (`rfdetr/utils.go` — `boxCxcywhToXyxy`, `ltdetr/utils.go` — `boxXyxyToOrigScale`)
4. **预处理** (`yolo26/util.go` — `preprocess`, `fillCHW`)
5. **Mask 解码** (`yolo26/engine_seg.go` — `decodeMask`)
6. **SessionOptions** 配置验证

---

## 7. 改进建议优先级排序

| 优先级 | 问题 | 影响范围 | 建议工作量 |
|--------|------|----------|-----------|
| 🔴 P0 | tokenization 问题 (问题4) | GroundingDINO 功能不可用 | 中 |
| 🔴 P0 | 资源泄漏 (问题2) | 潜在 C 层泄漏 | 小 |
| 🟡 P1 | 代码重复 - 预处理 (问题1) | 所有模型包 | 中 |
| 🟡 P1 | 代码重复 - tokenization (问题5) | 2 个包 | 小 |
| 🟡 P1 | 调试输出 (问题3) | SAM3 | 极小 |
| 🟢 P2 | 单元测试 (问题6) | 全项目 | 大 |
| 🟢 P2 | 路径配置 (问题7) | 所有模型 | 中 |
| 🟢 P2 | 姿态置信度 (问题8) | EdgeCrafter-pose | 小 |

---

*本报告基于 raven-onnxruntime 源码静态分析生成，覆盖 `ort/`, `vision/`, `internal/`, `examples/` 目录下所有 Go 源文件。*
