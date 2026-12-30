# VLM ONNX 推理能力设计方案（修订稿 v2）

- 状态：**仅设计，不实施业务代码**。本稿已逐条吸收《VLM-ONNX-推理能力设计方案-专家评审意见1.md》的 P0/P1/P2 意见，并完成一轮“设计 vs 实际代码库”核查。
- 评审门槛：先确认本稿决策与 M0 验证方案；**M0 技术可行性通过后**再进入 M1–M3 编码。
- 适用范围：先以 WeVisOne-VL-2B（Qwen3-VL 架构）的**对象级**任务为目标，同时保持 `vision/vlm` 对 Qwen3-VL 通用文本生成的复用能力；Mask Decoder（分割/抠图）属于 Phase 2 设计，不阻塞 M0–M4。
- 参考基线：`raven-onnxruntime` 当前已升级到 ONNX Runtime 1.32.0（`DefaultApiVersion = 32`）；本机 GPU 环境已具备 driver 621.47 + CUDA 13.5.1 + cuDNN 9.29.0.40（CUDA 13）与 `onnxruntime-win-x64-gpu_cuda13-1.32.0`。

## 0. 评审意见处置摘要

| 评审条目 | 结论 | 处置位置 |
|---|---|---|
| P0 §3.1 KV Cache / 动态序列长度 | 采纳。明确“逻辑长度 vs 物理容量”，Phase 1 先正确返回完整 KV，Phase 2 再复用/扩容；M0 必须验证动态 KV 与零长度 past | §4.4、§5.4、§7 M0 |
| P0 §3.2 DeepStack 位置映射 | 采纳。定义 `VisualTokenSpan` 与稀疏注入契约；明确 deepstack 特征来自视觉层 `[5,11,17]`，注入文本解码器**前 3 层（0/1/2）**，不是文本层 5/11/17 | §4.3、§5.3 |
| P0 §3.3 M-RoPE | 采纳并校正细节。依据 transformers 5.5.4 源码写明 rotary 使用 `[3,B,S]` position_ids（text channel 仅 HF 内部 causal mask 使用）、prefill 计算与 `mrope_position_delta`、decode 广播规则；禁止自行简化 | §5.2、§6.1 |
| P0 §3.4 `<OBJ>` hidden state 捕获时机 | 采纳。捕获**输入 token 为 `<OBJ>` 的该步**、最后一层 decoder 输出且**在 final RMSNorm 之前**的 hidden；与官方 `LastHiddenCapture` 对齐；同时记录 Phase 2 所需 pre-merge 特征与 1024×1024 CNN 图像证据 | §4.3、§5.3、§7 M0/M6 |
| P0 §3.5 Tokenizer 一致性 | 采纳。以 `tokenizer.json` 为唯一事实源，不假设 normalizer；允许少量纯 Go 依赖（`x/text` 已有、必要时 `regexp2`）；建立 tokenizer parity 门禁 | §5.1、§6.1、§11 |
| P1 §4.1 三个子图边界/Session 开销 | 采纳。三图分离为默认；M0 对比“embedding 分离 vs 合入 decoder”两种方案；明确每个子图边界（final norm、lm_head、last-token slice、deepstack、M-RoPE） | §4.2、§7 M0 |
| P1 §4.2 导出一致性门禁 | 采纳。L1–L5 五级校验 + JSON 报告 + 哈希/版本记录；不得只看最终文本 | §4.5、§6.1 |
| P1 §4.3 量化划分 | 采纳并修正原方案。FP32 只作正确性基线；FP16 为 GPU 生产主线；**新增 INT8 候选**；INT4 单独验证、不假设 CPU 默认更快；增加 WeVisOne 任务级指标 | §4.6、§6.2 |
| P1 §4.4 ORT 内存管理 | 采纳。明确 tensor 所有权、每步释放、生命周期、并发串行化、错误清理；Phase 2 引入 IoBinding/共享缓冲 | §5.4、§10 |
| §5.1 依赖方向 | 采纳。`vision/wevisone` 与 `vision/qwen3vl` 都依赖 `vision/vlm`；WeVisOne 不反向依赖 Qwen3-VL 业务接口 | §3.2 |
| §5.2 API / 结果 / 任务接口 | 采纳。`Request`/`GenerationResult`/`Usage`，`Destroy() error`，分离通用 `Generate` 与任务接口，并纳入 `context.Context` 取消 | §3.3、§3.4 |
| §5.3 收窄首个模型范围 | 采纳。Phase 1 聚焦 WeVisOne-VL-2B；Qwen3-VL-4B 仅保留通用文本生成适配，放在 M5 | §1.2、§7 M5 |
| §6.1–6.3 验证/性能/阈值 | 采纳。验收按对象拆分，不以“FP32 token 完全一致”作为唯一标准；Detection Benchmark 与 VLM Capability Benchmark 双基准；性能逐项度量，348 ms 仅作同配置参考而非硬门槛 | §6 |
| §7 里程碑 M0–M5 | 采纳。先做 M0 可行性门禁，再实施 M1–M3；细化每阶段退出条件 | §7 |
| §9.1–9.3 模型能力声明、版本兼容、硬件探测/EP | 采纳。分别设计能力声明、artifact/runtime 兼容矩阵、`ExecutionPolicy` 与执行信息上报；指出并规避现有 `vision.OnnxConfig` 的静默 CUDA→CPU 回退 | §9、§11 |
| 额外代码核查发现 | 需在评审中确认：现有 `ort.GetTensorData` 是**拷贝**语义且未覆盖 FP16；`ort` 尚无 IoBinding/EP 设备查询 Go 封装；`vision/manifest` 使用 `format_version: "1.0"` 而非 `schemaVersion: 1`；`vision/tokenizer` 仅服务 GroundingDINO，不能直接复用。本稿已相应校正。**Phase 6 状态更新（2026-12-29）**：`ort` 的公开句柄/EP/MemoryInfo/IoBinding/张量封装已统一 fail-closed 校验（nil/销毁/foreign/缺 symbol），`reportcheck` 已提供独立 `-require-envelope` 开关；历史核查表述保留，见 ADR 0007 与 `doc/vlm_phase6_robustness_validation_report.md`。 | §10、§11 |

## 1. 背景、目标与非目标

### 1.1 背景

- 仓库现有视觉模型以检测/深度/SAM 为主，接口集中在 `vision.Predictor` / `BatchPredictor` / `DepthPredictor`。
- `doc/project_design.md` 已明确：**OCR/VLM/Depth 使用独立接口，不纳入 `Predictor`**。因此 VLM 必须是独立包与独立生命周期，不应为了复用而污染现有检测接口。
- WeVisOne-VL-2B 基于 Qwen3-VL，除了对象级结构化输出（框、点、计数、OCR），还带一个 9.6M 参数 Mask Decoder 做分割/抠图。本机已有的是 GGUF/FP8 权重，**没有可直接使用的完整 ONNX 导出**；公开社区 ONNX 仅有不完整子图（vocab 151936≠152680、无 deepstack、且只是 Qwen3-VL，不含 WeVisOne 任务头）。

### 1.2 目标与非目标

**本期目标（设计范围）**

1. 定义独立、可演进的 `vision/vlm` 运行时：纯 Go、零 CGO，基于现有 `ort` 绑定与 `vision.OnnxConfig` 单例机制。
2. 为 WeVisOne-VL-2B 定义一套**可导出自定义 ONNX artifact** 的逻辑契约与校验门禁。
3. 定义 tokenizer、图像预处理、M-RoPE、KV Cache、DeepStack、`<OBJ>` 捕获、采样、任务输出解析的 Go 侧实现边界。
4. 给出 M0–M5 里程碑、验收指标、性能指标、硬件/EP 策略与版本兼容机制。
5. 明确 Phase 2（Mask Decoder、分割/抠图）所需但暂不实施的接口预留。

**非目标（本期不做）**

- 不改 `vision.Predictor` 接口；不把 VLM 塞进现有检测流水线。
- 不做视频/多图/多轮对话/动态 batching（接口预留扩展点，M0–M5 只支持单图单轮）。
- 不承诺在缺少模型文件与 ORT DLL 的 CI 中执行真实模型推理；纯 Go 层（tokenizer/imageproc/M-RoPE/采样/解析）必须可离线单测。
- 不在 M0 之前承诺 INT4 在 CPU 上更快、也不承诺 Qwen3-VL-4B 首期完成。
- Mask Decoder 只在 Phase 2 设计；但本期 `<OBJ>` 捕获和视觉特征导出必须为 Phase 2 留出正确数据边界。

## 2. 本地事实核验与关键结论

| 事实 | 核验结果 | 对设计的影响 |
|---|---|---|
| ORT 版本/ABI | 已升级 1.32.0；`include/onnxruntime_c_api.h` 为 LF、`ORT_API_VERSION 32`；`ort.ApiVersion32` 为默认；`EpDevice_GetMemoryCapacity`、`WeightlessSupport`、Float6 类型已绑定；`OrtApi` C 函数表 429 个函数指针（v1.32），`apiFuncs` 约 60 个 Go 包装 | VLM 只依赖 1.32.0 已有/可加性绑定的 API；不要求修改现有模型代码 |
| 执行库 | `lib/onnxruntime-win-x64-gpu_cuda13-1.32.0/lib/onnxruntime.dll`；顶层 `lib/onnxruntime.dll` 仍为 1.30.0；`RAVEN_ORT_LIB_PATH` 可覆盖 | 所有真实模型测试必须显式设置 `RAVEN_ORT_LIB_PATH`；CI 默认按 workflow 的 ORT_VERSION 下载 |
| 本机 GPU 环境 | driver 621.47；CUDA Toolkit 13.5.1；cuDNN 9.29.0.40（CUDA 13）；RTX 4070 Ti 12GB；ORT 1.32.0 CUDA13 probe 通过（yolo26s 1280 warm ~46–66 ms） | 可执行 M0 GPU/KV/动态 shape 实测；需记录精确 DLL/驱动/cuDNN 版本到 M0 报告 |
| 官方权重/配置 | `tencent/WeVisOne-VL-2B` 本地探测：text 28 层 / hidden 2048 / 16 heads / 8 KV / head_dim 128 / vocab 152680 / `tie_word_embeddings=false`；vision 24 层 / hidden 1024 / out 2048 / patch 16 / merge 2 / temporal 2 / `deepstack_visual_indexes=[5,11,17]`；dtype bfloat16 | 决定 KV 每 token ~112 KiB、deepstack 3 路、视觉输出维度 2048 |
| Tokenizer | `tokenizer.json`：normalizer = `{"type":"NFC"}`；pre_tokenizer = Qwen regex Split + ByteLevel；vocab=151643，merges=151387，added_tokens=1036；`<OBJ>`=152678；endoftext=151643；im_start=151644；im_end=151645；`image_token_id`=151655 | Go tokenizer 必须由 JSON 驱动，不能凭经验写死；NFC 是当前官方事实，但要按文件解析并在不匹配时明确报错 |
| Processor | `processor_config.json`：`Qwen2VLImageProcessor`，merge_size=2，patch_size=16，temporal_patch_size=2，mean/std=0.5，resize=3（Pillow BICUBIC），size={shortest_edge:65536,longest_edge:16777216}；官方 engine 默认 `min_pixels=16384`、`max_pixels=2073600` | Go 图像预处理需要 smart_resize（factor=patch_size*merge_size=32）、Pillow BICUBIC 兼容实现、patch 顺序与 grid 记录；manifest 显式保存 min/max pixels |
| 官方生成默认值 | engine：`max_new_tokens=4096, temperature=0.0, top_p=0.95, top_k=50, repetition_penalty=1.05`，stop=im_end token；`generation_config.json` 是另一组值（temperature 0.7 等） | 任务默认值以 engine 配置为准并写入 manifest；不要直接读取 HF generation_config 默认值；API 显式传参优先 |
| 上下文长度 | `tokenizer_config.json` 中 `model_max_length=8192`；engine `max_model_len=8192` | 必须校验 prompt+image tokens+max_new_tokens 不超过上限，禁止静默截断 |
| WeVisOne 任务协议 | `evaluation/utils/prompt_builder.py` 的 `TMPL_*` 与 `build_prompt` 是任务 prompt 事实源；`engine.py` 定义 `<box>...</box>`、`<0..1000>`、`<OBJ>`、`parse_seg_boxes`；`<OBJ>` 数量必须与 teacher-forced response 中数量一致 | 任务封装只做 prompt 构造与响应解析；解析规则需 golden 测试锁定，不能自行发明 tag |
| Mask Decoder（Phase 2） | 官方依赖：pre-merge ViT 特征、`<OBJ>` hidden、归一化 box、CNN 图像缩放到 `cnn_image_size`（默认 1024×1024、BICUBIC）；sidecar `mask_decoder.pt` 校验 `<OBJ>` id；视觉特征层见 `feature_bridge.py`/config `(5,11,17,23)` | 本期导出 vision 图时可选预 merge 输出或 M6 扩展；`<OBJ>` hidden 语义必须与官方一致 |
| 上游 transformers 事实 | transformers 5.5.4 `modeling_qwen3_vl.py`：`get_rope_index` 生成 `[3,B,S]` rotary positions 与 `mrope_position_deltas`；文本 `forward` 将 4 通道拆成 text channel 0 + rotary channels 1–3；`_deepstack_process` 把 deepstack 特征加到指定 visual 位置；decoder 在 layer_idx 0..len(deepstack)-1 注入 | §5.2、§5.3 的精确契约；验收需直接对拍 transformers 中间量 |
| 社区 ONNX 现状 | `onnx-community/Qwen3-VL-*` 的 vision.onnx 仅输出 image_features，无 deepstack；vocab 151936；`nnopt-dev/...QNN` 仅 mask 阶段 | 不能复用社区图作为交付；必须从官方 safetensors 自定义导出 |
| 缺失工具链 | 本地 Python 3.11.9 有 torch/transformers/tokenizers/gguf，但缺 `onnx`/`onnxruntime`/`optimum`/`onnxscript`/`onnxconverter_common` | M0 第一步建立独立 venv 并锁定版本；导出脚本不得依赖系统全局包隐式状态 |
| 参考文章 | 知乎链接在本环境不可直接访问；原文不可得 | 不阻塞设计；如后续拿到原文，仅作为 M0 导出技巧补充，不作为契约依据 |
| 参考性能 | 现有 benchmark 文档（相同机器、llama.cpp Q8_0、~945 image tokens、1280 long edge）p50≈348 ms | 仅作数量级参考，不作为硬性阈值；VLM 性能以 §6.3 逐项指标与同配置基线记录为准 |

### 2.1 本机硬件与环境事实带来的约束

- RTX 4070 Ti 12GB：WeVisOne-VL-2B FP16 权重 + KV 增长 + ORT workspace 需要实测峰值 VRAM；M4 必须记录 12GB 下最大支持上下文与图像分辨率，而不是只看短 prompt。
- CUDA 13/cuDNN 9.29 可用，但 CI 不能假设本机环境；测试分层为纯 Go、ORT 接口测试、GPU 可选/必需测试。
- 顶层 `lib/onnxruntime.dll` 仍为 1.30.0，任何“未显式设置库路径”的成功都可能误用旧库；VLM 文档/示例必须展示 `RAVEN_ORT_LIB_PATH`，运行时 `ExecutionInfo` 记录真实 ORT 版本。

## 3. 总体架构与包边界

### 3.1 总体数据流

```text
image.Image + Request(Prompt/任务/生成参数)
        │
        ├─ imageproc: RGB → smart_resize(min/max pixels) → bicubic → normalize → patch/grid
        │
        ├─ tokenizer: chat template → 文本 token IDs + 图像展开 token 数量/位置
        │
        ├─ mrope: input_ids + mm_token_type_ids + image_grid_thw
        │             → prefill position_ids [3,B,S] + mrope_position_delta
        │
        ├─ vision.onnx: pixel_values → image_features + deepstack_features_0..2
        │
        ├─ embed_tokens.onnx: input_ids + image_features → inputs_embeds
        │
        ├─ decoder.onnx (prefill): inputs_embeds + attention_mask + position_ids
        │             + deepstack dense inputs + past KV(空)
        │             → logits[last] + hidden_last_pre_norm[last] + present KV
        │
        └─ 采样/停止判断 → decode 循环（每步 1 token，KV 复用/返回完整 KV）
                     → GenerationResult(Text/TokenIDs/FinishReason/Usage/OBJ hidden)
```

### 3.2 包依赖方向（评审 §5.1）

```text
vision/wevisone ─┐
vision/qwen3vl  ─┴──▶ vision/vlm ──▶ ort
                         │
                         ├──▶ vision/vlm/tokenizer   (纯 Go)
                         ├──▶ vision/vlm/imageproc   (纯 Go，依赖 x/image)
                         ├──▶ vision/vlm/mrope       (纯 Go)
                         └──▶ vision/vlm/sampler     (纯 Go)
vision/vlm ──▶ vision/onnx.go (仅借用 OnnxConfig 单例获取 *ort.Engine)
vision/vlm ──▶ vision/manifest / internal/modelpath (只读配置/路径)
```

约束：

- **`vision/wevisone` 不导入 `vision/qwen3vl`**。WeVisOne 通过 `vision/vlm` 的通用 `ModelSpec`/`Generate` 能力工作；`qwen3vl` 只是面向 Qwen3-VL 通用文本生成的薄封装，不能成为 WeVisOne 的业务依赖。
- `vision/vlm` 不导入任何具体模型子包，不引用 `vision.Predictor`、`vision.Detection` 等检测类型。
- `vision/vlm/tokenizer` 与现有 `vision/tokenizer` 是**不同包路径**；后者服务 GroundingDINO 的缓存/占位 token 结构，不能混用（见 §11.2）。
- 所有子包保持零 package 级可变全局状态；引擎状态、缓存都挂在实例上。

### 3.3 对外 API（评审 §5.2）

建议的最小 API（实现时可细化为导出类型，但语义冻结如下）：

```go
type ExecutionPolicy string

const (
    ExecutionAuto        ExecutionPolicy = "auto"        // 优先 GPU，初始化失败时回退 CPU 并记录原因
    ExecutionRequireGPU  ExecutionPolicy = "require_gpu" // 任一 GPU 必需条件不满足即报错，禁止回退
    ExecutionCPUOnly     ExecutionPolicy = "cpu_only"
)

type Request struct {
    Prompt            string  // 已按任务模板组装好的文本（或由任务方法内部构造）
    MaxNewTokens      int     // 0 使用 manifest 默认值
    Temperature       float32 // 0 表示 greedy
    TopK              int     // 0 使用默认/关闭
    TopP              float32 // 0 使用默认/关闭
    RepetitionPenalty float32 // 0 使用 manifest 默认值
    Seed              int64   // 非零时用于可复现采样；greedy 不使用
    StopTokenIDs      []int   // 为空时使用模型默认 stop token IDs
    CollectObjectHidden bool  // 是否返回 <OBJ> 位置 hidden（Phase 1 默认 false）
}

type FinishReason string

const (
    FinishStop        FinishReason = "stop"
    FinishMaxTokens   FinishReason = "max_new_tokens"
    FinishCancelled   FinishReason = "cancelled"
)

type Usage struct {
    PromptTokens     int
    GeneratedTokens  int           // 仅生成的 token 数（不含 prompt）
    ImageTokens      int
    PrefillDuration  time.Duration
    DecodeDuration   time.Duration
}

type ObjectHidden struct {
    TokenIndex int       // 在完整序列中的位置（从 0 开始，prompt 之后按绝对位置）
    Hidden     []float32 // final RMSNorm 之前的最后一层 decoder hidden，长度 hidden_size
}

type GenerationResult struct {
    Text            string
    TokenIDs        []int
    FinishReason    FinishReason
    Usage           Usage
    ObjectHiddens   []ObjectHidden // 仅 CollectObjectHidden=true 且捕获到 <OBJ> 时非空
}

type ExecutionInfo struct {
    Policy              ExecutionPolicy
    Provider            string // "cpu" / "cuda" / ...（实际会话使用的 EP）
    ORTReportedVersion  string // 来自 OrtApi.GetVersionString
    CUDAInitialized     bool
    FallbackReason      string // Provider 非预期时的原因说明
    ModelArtifactID     string // manifest 标识/哈希摘要
    GraphContractVersion string
}
```

通用接口与任务接口分离：

```go
// 通用生成器（Qwen3-VL / WeVisOne 共用）
type Generator interface {
    Generate(ctx context.Context, img image.Image, req Request) (*GenerationResult, error)
    ExecutionInfo() ExecutionInfo
    Destroy() error
}

// WeVisOne 任务层独立接口，不混入 vision.Predictor
type WeVisOneTask string
const (
    TaskDetection WeVisOneTask = "detection"
    TaskReferring WeVisOneTask = "referring"
    TaskPoint     WeVisOneTask = "point"
    TaskCount     WeVisOneTask = "count"
    TaskOCR       WeVisOneTask = "ocr"
)

type TaskRequest struct {
    Query string // 类别名/指代表达/OCR 词表等；具体为空时的行为按 prompt_builder 校验
    Generation Request
}

type TaskItem struct {
    Box   [4]float64 // 归一化 0..1 xyxy（无框任务为空）
    Point [2]float64 // 归一化 0..1（无点任务为空）
    Label string     // 如任务协议需要
}

type TaskResult struct {
    Raw      *GenerationResult
    Items    []TaskItem
    Count    int
}

type WeVisOne interface {
    Generator
    Detect(ctx context.Context, img image.Image, req TaskRequest) (*TaskResult, error)
    Refer(ctx context.Context, img image.Image, req TaskRequest) (*TaskResult, error)
    Point(ctx context.Context, img image.Image, req TaskRequest) (*TaskResult, error)
    Count(ctx context.Context, img image.Image, req TaskRequest) (*TaskResult, error)
    OCR(ctx context.Context, img image.Image, req TaskRequest) (*TaskResult, error)
}
```

API 决策说明：

- `Destroy() error`：VLM 新接口使用返回 error 的可幂等销毁；不修改既有 `Predictor.Destroy()` 签名。
- `ctx`：`Generate` 在每个 prefill/decode 步骤边界检查 `ctx.Done()`；若在 ORT 同步 `Run` 内无法打断，文档明确取消粒度到步骤边界；后续如需要可在 `ort` 增量支持 `RunOptionsTerminate` 后改进。 **Phase 5 状态更新（2026-12-29）**：取消现已在 ORT `Run` 运行中通过 `RunOptions.SetTerminate` 打断（非取消/非 profiling 路径保持零开销 plain `Run`），详情见 ADR 0006 与 `doc/vlm_phase5_run_options_terminate_cancellation_report.md`；上述历史描述保留不改。
- `Request.Prompt` 与任务方法：任务方法内部用 `prompt_builder` 等价模板构造 prompt，再调用通用生成；高级调用者可直接 `Generate` 传已组装 prompt。
- `Usage` 的耗时拆分为 prefill 与 decode；首 token 时延由调用者或 `Usage.PrefillDuration` 记录，不伪造成 decode 时间。
- 不在 API 暴露 ORT 的 `*ort.Value` / 原始句柄，避免调用方破坏生命周期。

### 3.4 生命周期与并发契约

- `NewWeVisOneEngine(cfg Config)`：读取 manifest → 校验版本/兼容性/文件存在 → 获取共享 `ort.Engine` → 创建 sessions → 加载 tokenizer；任何一步失败时按逆序释放已创建资源，不泄漏 session/value 句柄。
- 一个 Engine 实例内部用互斥锁串行化 `Generate`（ORT Session 不是并发安全；KV 缓冲也按实例独占）。并发调用者排队；不承诺多次 `Generate` 并发。
- `Destroy()` 与 `Generate` 的竞态规则：
  1. `Destroy()` 获取实例生命周期锁，等待正在进行的 `Generate` 完成（或取消边界退出）。
  2. 标记 `destroyed`，释放 session、tokenizer、缓冲；重复 `Destroy()` 返回 nil（幂等）。
  3. 销毁后 `Generate` 返回 `ErrEngineDestroyed`；`ExecutionInfo` 仍可返回最后已知的不可变信息（或按实现返回 zero + destroyed 标记）。
- `Destroy()` 返回释放过程中遇到的错误（首个或聚合）；正常通常为 nil。
- 单例 DLL 层仍完全遵循仓库既有 `vision.OnnxConfig` 契约（先 stale 检测 → 拒绝不同路径 → 同路径复用/missing 重建；`Destroy()` 后先清理旧引用）。VLM **不新建第二个 `ort.Engine` 全局单例**，只从 `vision.OnnxConfig` 借用已创建的 `*ort.Engine` 指针，且不持有/销毁该 Engine 的所有权。

## 4. 模型 Artifact、导出契约与量化

### 4.1 Artifact 目录与 manifest（兼容现有 RMP）

目录约定（模型文件不入库，按 `RAVEN_MODELS_DIR`/`RAVEN_VLM_MODEL_DIR` 定位）：

```text
models/vlm/wevisone-vl-2b-onnx/
  manifest.json
  tokenizer.json
  tokenizer_config.json
  processor_config.json
  chat_template.jinja（可选；默认内置等价模板并校验哈希）
  fp32/{vision.onnx, embed_tokens.onnx, decoder.onnx}
  fp16/{vision.onnx, embed_tokens.onnx, decoder.onnx}
  int8/{...}            # 候选，按 M4 结果决定是否发布
  int4/{...}            # 仅内存受限场景，单独验证
  mask_decoder.onnx     # Phase 2；本期不要求
  validation-report-*.json
```

**与现有 `vision/manifest` 的关系（代码审查发现）**：现有 RMP 清单使用字段 `format_version: "1.0"`、`model_type`、`sub_models`、`params`，不是 `schemaVersion: 1`。因此 VLM 不另造冲突字段，采用**向后兼容的扩展**：

- 保留 RMP 1.0 基础结构，VLM additional 顶层字段以独立对象 `vlm` 挂载；
- `vlm.schema_version: 1` 表示 VLM 扩展版本（避免与原 `format_version` 混淆）；
- 新增可选字段（`capabilities`、`vlm`、`runtime_compat`）只对 VLM 生效，旧检测模型解析不受影响；
- 若后续选择由 `vision/vlm` 自己解析独立 manifest，也必须先检查 `format_version == "1.0"` 再读取 `vlm`，不静默忽略版本。

manifest 中必须包含（示例字段）：

```json
{
  "format_version": "1.0",
  "model_type": "vlm",
  "vlm": {
    "schema_version": 1,
    "model_family": "wevisone-vl",
    "model_revision": "tencent/WeVisOne-VL-2B@<revision>",
    "weights_sha256": "...",
    "graph_contract_version": 1,
    "runtime_compat": {
      "min_ort_version": "1.32.0",
      "ort_api_version": 32,
      "platforms": ["windows-x64"],
      "eps_verified": ["cuda", "cpu"]
    },
    "capabilities": {
      "tasks": ["detection", "referring", "point", "count", "ocr"],
      "max_text_len": 8192,
      "single_image_only": true,
      "video": false,
      "multi_turn": false,
      "mask_decoder": false,
      "object_hidden_pre_norm": true,
      "verified_precisions": ["fp16", "fp32"],
      "graph_layouts": ["separate-embedding"]
    },
    "text": {
      "hidden_size": 2048, "num_layers": 28,
      "num_attention_heads": 16, "num_key_value_heads": 8,
      "head_dim": 128, "vocab_size": 152680,
      "tie_word_embeddings": false,
      "eos_token_ids": [151645, 151643],
      "image_token_id": 151655, "obj_token_id": 152678,
      "mrope_section": [24, 20, 20], "mrope_interleaved": true
    },
    "vision": {
      "patch_size": 16, "merge_size": 2, "temporal_patch_size": 2,
      "hidden_size": 1024, "out_hidden_size": 2048,
      "deepstack_visual_indexes": [5, 11, 17],
      "deepstack_inject_decoder_layers": [0, 1, 2]
    },
    "image_processor": {
      "type": "Qwen2VLImageProcessor",
      "min_pixels": 16384, "max_pixels": 2073600,
      "rescale_factor": 0.00392156862745098,
      "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
      "resample": "bicubic",
      "patch_layout": "block_y_block_x_intra_y_intra_x"
    },
    "generation": {
      "max_new_tokens": 4096, "temperature": 0.0,
      "top_p": 0.95, "top_k": 50, "repetition_penalty": 1.05,
      "stop_token_ids": [151645]
    },
    "graphs": {
      "embedding_mode": "separate",
      "opset": 21,
      "variants": {
        "fp32": {"vision": "fp32/vision.onnx", "embed": "fp32/embed_tokens.onnx", "decoder": "fp32/decoder.onnx"},
        "fp16": {"vision": "fp16/vision.onnx", "embed": "fp16/embed_tokens.onnx", "decoder": "fp16/decoder.onnx"}
      }
    }
  }
}
```

规则：

- manifest 的 `capabilities` 中每一项只能在对应验证完成后由导出流程写入；不要凭配置推导成“已验证”。 **Phase 7 状态更新（2026-12-29）**：加载期已强制能力声明一致性（`mask_decoder ⇒ object_hidden_pre_norm`、`object_hidden_pre_norm ⇒ obj_token_id>=0`、`tasks` 非空/去重、`task_evidence` 仅引用已声明任务），请求 pre-norm `<OBJ>` hidden / mask 能力与提示视频 token 均 fail-closed（ADR 0008，`doc/vlm_phase7_capability_validation_report.md`）。
- 启动时执行兼容性检查（§9.2）；未知/不满足兼容条件直接报错，不静默降级。
- 模型路径解析走现有 `internal/modelpath`/`RAVEN_MODELS_DIR` 约定；测试可通过 `RAVEN_VLM_MODEL_DIR` 指向任意布局。

### 4.2 三个子图的清晰边界（评审 §4.1）

默认采用 **A：vision + embed_tokens + decoder 三图分离**；**M0 必须同时实测方案 B（embedding 合入 decoder）**，再依据 Session 调度/小张量开销/内存决定是否提供第二种 `embedding_mode`。设计不为单一路径锁死。

#### 图 1：`vision.onnx`

- 输入：`pixel_values`，形状 `[N_patch, C*T*patch*patch]`（Qwen3-VL 单图时 T=2 复制帧，patch=16，C=3，即每行 3*2*16*16=1536；`N_patch = grid_t*grid_h*grid_w`，单图 `grid_t=1`）。
- 输出：
  - `image_features`：`[N_patch, out_hidden_size=2048]`，经过最终 spatial merger（merge_size=2，因此逻辑 token 数 `N_patch/4 = (grid_h/2)*(grid_w/2)`）；
  - `deepstack_features_0..2`：各 `[N_merged, 2048]`（与 `image_features` 同逻辑长度，`N_merged = N_patch/4 = (GridH/2)*(GridW/2)`），对应视觉层 `deepstack_visual_indexes=[5,11,17]` 经各自 `deepstack_merger`（同样执行 spatial merge）后的结果；M0 对拍确认 shape/顺序并写入 manifest。注意：视觉层的 5/11/17 是 **ViT 层**，不是文本解码器层；文本侧注入层是 decoder 的第 0/1/2 层。
- Phase 2 预留（M6，不在本期强制）：`premerge_features_0..3`，对应官方 `feature_bridge.py` 的视觉 pre-merge 特征层 `(5,11,17,23)`，供 Mask Decoder 使用；M0 可先验证不改交付期图，但需在导出脚本中保留开关，避免未来重新设计整个 vision 图。
- 图内必须包含：patch embedding、位置/rotary、24 层 ViT、最终 merger 与 deepstack mergers；不含采样和图像预处理。

#### 图 2：`embed_tokens.onnx`（方案 A）

- 输入：
  - `input_ids`：`int64 [B, S]`（Phase 1 B=1，但轴保持动态以支持未来）；
  - `image_features`：`[N_vis, 2048]`，类型与变体一致；单图时 `N_vis = grid_h/2 * grid_w/2`；decode 步骤无视觉 token 时为 `[0, 2048]`；
- 语义：按 `input_ids == image_token_id`（151655）的位置，将 `image_features` 依次 scatter 进 token embedding；其余位置为词嵌入。
- 输出：`inputs_embeds [B, S, 2048]`。
- **M0 必须验证**：ORT 在 `image_features` 第一维为 0 时，`ScatterND/Where` 路径是否合法（存在零长度输入/空 tensor 的坑）；若不合法，契约备选为增加 `num_image_tokens` 标量 + `Slice(0, num_image_tokens)`，或拆出 decode 专用 embedding 图。无论哪种方案，必须保证 prefill/decode 输出与 HF 对齐。

#### 图 3：`decoder.onnx`（prefill 与 decode 共用一张图）

- 输入：
  - `inputs_embeds`：`[B, S, 2048]`（prefill 为整段，decode 为 S=1）；
  - `attention_mask`：`int64 [B, total]`，1 表示有效 token，0 表示 mask/padding（Phase 1 单图无 padding，prefill total=S，decode total=past+1）；
  - `position_ids`：`int64 [3, B, S]`，三轴依次为 temporal/height/width（与 HF rotary 使用的 channels 1–3 对齐；text 轴 channel 0 不参与 rotary，见 §5.2 说明）；
  - `deepstack_0..2`：`[B, S, 2048]` 稠密张量，视觉 token 位置填对应视觉特征，其他位置为 0；
  - `past_key_values.{i}.key/value`，`i=0..27`：`[B, 8, past_seq, 128]`，类型随变体（fp16/fp32）；prefill 时 `past_seq=0`（必须验证零长度输入）；decode 时传入上一步 KV；
  - 若未来 KV 物理容量 > 逻辑长度，预留可选 `past_seq_len` 标量（`int64 [1]`）或由图中 `Shape` 推导；**本期契约以实际形状轴 `past_seq=逻辑长度` 为准**（Phase 2 若为复用物理缓冲需要改图/加输入，必须在 manifest 升级 `graph_contract_version`）。
- 图内必须包含：
  1. 28 层文本 decoder（Qwen3-VL 的 RMSNorm、attention、MLP）；
  2. M-RoPE 旋转的完整实现：使用输入 `position_ids [3,B,S]` 与 `mrope_interleaved=true`、`mrope_section` 配置；**禁止**把 M-RoPE 简化成单一标量位置；
  3. DeepStack 注入：在 decoder layer 0、1、2 的 hidden 输出之后（进入下一层之前）分别加上 `deepstack_0/1/2`（稠密零填充加法数学上等价于只加 visual 位置，避免依赖动态 boolean index，且必须保证文本位置不引入数值噪声）；
  4. 最后一层 RMSNorm、LM head（`tie_word_embeddings=false`，独立 `lm_head.weight`）；
  5. 仅输出**最后一个位置**的 logits：`logits [B, vocab_size=152680]`（只对 S 的最后一个 token 做 LM head/slice，减少输出；若导出为 `[B,S,vocab]` 必须在 M0 修正）；
  6. 输出当前序列最后位置的普适 hidden：`hidden_last_pre_norm [B, 1, 2048]`，定义是**最后一层 decoder 的输出、在 final RMSNorm 之前**（与 `<OBJ>` 捕获和 Phase 2 mask decoder 对齐）；建议 logits 由 `lm_head(rms_norm(hidden_last_pre_norm[last]))` 生成，确保两输出语义一致；
  7. 输出 `present_key_values.{i}.key/value`，形状 `[B, 8, total_seq, 128]`，其中 `total_seq = past_seq + S`。
- **明确不包含在图内**：tokenizer、图像预处理、M-RoPE position 生成算法、DeepStack 位置映射、采样/停止逻辑、KV 分配策略、`<OBJ>` 解析/任务输出。这些在 Go 侧做，确保可单元测试、可替换导出实现。
- 方案 B（仅 M0 评估）：`decoder.onnx` 接收 `input_ids` + `image_features`，内部做 embedding/scatter；可减少一次 Go/ORT 调用但增大导出复杂度、使 prefill/decode 两阶段输入差异更大、量化时 embedding 表与 decoder 绑定。只有当 M0 证明 A 的调度开销显著影响 TTFT/Decode 且 B 能通过全部 L1–L5 时，才在 manifest 中同时支持。

### 4.3 DeepStack 与 `<OBJ>` 数据契约

#### 4.3.1 DeepStack 位置映射（评审 §3.2）

定义逻辑视觉 token span（Go 侧预处理与 tokenizer 共同生成）：

```go
type VisualTokenSpan struct {
    Start    int // 在完整 input_ids 中的起始位置（含）
    End      int // 结束位置（不含）
    GridT    int // 单图时为 1
    GridH    int // 在 image processor 输出中的时间/高/宽网格数（未除 merge_size）
    GridW    int
    MergedH  int // GridH / merge_size
    MergedW  int // GridW / merge_size
    Tokens   int // MergedH * MergedW，等于 <|image_pad|> 扩展数量
}
```

映射契约：

1. tokenizer 按 chat template 生成带 `<|vision_start|>`、N 个 `<|image_pad|>`、`<|vision_end|>` 的 `input_ids`；`mm_token_type_ids` 标记 text=0、image=1（具体导出必须与 transformers `mm_token_type_ids` 的约定一致，M0 用官方 tokenizer/processor 输出核对）。
2. `N = MergedH * MergedW`，必须与 `vision.onnx` 的 `image_features` 行数完全相等，否则启动/请求前直接报错。
3. 对 prefill 第 k 路 deepstack 特征 `deepstack_features_k`（`k=0,1,2` 对应视觉索引 [5,11,17]），`decoder.onnx` 输入 `deepstack_k[b, span.Start:span.End, :] = features_k[:]`，其他位置为 0；必须显式检查 token 顺序与图像 patch 顺序一致（Qwen patch 顺序为 `[block_y, block_x, intra_y, intra_x]`，需 M0 对拍）。
4. decode 步骤 `S=1` 且无视觉 token：`deepstack_0..2` 全零 `[B,1,2048]`；`inputs_embeds` 来自下一 token 嵌入。
5. 多个图像/未来多图时用 span 列表逐一映射；本期单图只允许一个 span，重叠/数量不符报错。
6. **禁止**在 Go 侧先对视觉 token 做隐式重排；所有重排若存在，必须在导出脚本/预处理中以同一顺序固定并有 golden 校验。

#### 4.3.2 `<OBJ>` hidden 捕获时机（评审 §3.4）

- 官方依据：WeVisOne `feature_bridge.py` 的 `LastHiddenCapture` 捕获最后一个 language layer 输出（**final RMSNorm 之前**），在 teacher-forced response 中取 `<OBJ>` token 对应的 hidden；`mask_decoder` 使用该 hidden 初始化实例 query。
- 运行时规则：
  1. 生成循环每步调用 decoder 都返回 `hidden_last_pre_norm [B,1,2048]`，它对应**本步输入序列的最后一个位置**；
  2. 当且仅当本步**输入 token**（即上一步预测并送入当前步的 token）等于 `<OBJ>`（152678）时，捕获该 `hidden_last_pre_norm` 为该 `<OBJ>` occurrence 的特征；
  3. 若 prefill 最后一个 token 本身是 `<OBJ>`（例如 teacher forcing/特殊调用），也应捕获；普通生成中 `<OBJ>` 不是停止 token，下一 decode 步输入 `<OBJ>` 时捕获，符合“先预测 `<OBJ>`，再将其作为输入”的因果顺序；
  4. 若恰好在预测 `<OBJ>` 之后达到 `MaxNewTokens` 或取消，未送入模型的那个 `<OBJ>` 不存在对应 hidden，`ObjectHiddens` 数量可能少于文本中 `<OBJ>` 数量；API 不伪造，调用方需结合 `FinishReason` 判断；
  5. 多次 `<OBJ>` 按出现顺序收集，`TokenIndex` 记录绝对位置；
  6. 只有 `Request.CollectObjectHidden=true` 时向结果填充，避免默认拷贝 hidden；但内部捕获逻辑/输出图始终存在 `hidden_last_pre_norm` 以验证契约。
- Phase 2 Mask Decoder 还需：pre-merge 视觉特征（层 `(5,11,17,23)`）、归一化 xyxy box（由 `<OBJ>` 前最近 `<box>` 解析）、`cnn_image`（RGB 双三次缩放到 `cnn_image_size`，默认 1024×1024）及 `<OBJ>` hidden。这些在 §7 M6 设计，不在 M0–M4 交付。

### 4.4 KV Cache 数据与逻辑契约（评审 §3.1）

基础数学：WeVisOne-VL-2B 为 28 层、8 KV heads、head_dim=128、FP16：

- 每 token KV 字节数 = `28 layers × 2 (K,V) × 8 heads × 128 dim × 2 bytes = 114,688 bytes ≈ 112 KiB/token`。
- 4k 上下文仅 KV 即约 448 MiB；因此 decode 每步把完整 `[past+1]` KV 从 ORT 拷出/拷入并非免费，必须与性能指标一起度量。

**Phase 1（M1–M3，正确性优先）**：

- decoder 图每步输出完整 `present_key_values.{i}.{key,value}`；Go 侧把上一步输出作为下一步输入；
- Go 侧持有 `KVState`，每步创建/销毁 Go 可见的 `*ort.Value`，严格执行所有权与释放；
- 必须监控每步 KV 全量返回的拷贝/分配开销，并在 §6.3 中报告 decode 时延随上下文长度的增长；Phase 1 不以性能达标作为通过条件，但必须采集基线。

**Phase 2（M4 之后优化，需重新导出/加 contract version）**：

- 逻辑长度 `logical_len` 与物理容量 `capacity` 分离；KV 缓冲按容量预分配并在 ORT 内通过 IoBinding 复用；容量不足时按倍数增长，重新绑定输出到新缓冲；
- decoder 图需支持容量 > 逻辑长度（attention mask 通过长度/有效长度屏蔽未用位置，或图按 `past_seq_len` 切片）；Go 侧只更新实际有效前缀；
- 目标：减少每 token 的 KV 分配/拷贝，并在 512/1024/2048/4096 上下文测 `decode_latency(history_len)` 与峰值内存；
- 即使 Phase 2 未实施，Phase 1 的图与运行时也必须能通过 `past_seq` 动态轴验证（否则后续改造代价过大）。

### 4.5 导出、校验与一致性门禁（评审 §4.2）

#### 4.5.1 导出流程

- 独立 Python venv（建议 Python 3.11，锁定 torch/transformers/onnx/onnxruntime/onnxscript 版本，具体版本写入 M0 报告）；导出脚本放在仓库的系统目录（实现阶段再定，如 `tools/vlm_export/`），不把大权重提交进库。
- 输入权重来自官方 `tencent/WeVisOne-VL-2B` safetensors/revision（不用社区 ONNX 拼装，不用 GGUF 近似替代）；记录 source revision、safetensors 文件哈希、tokenizer/processor 配置哈希。
- 导出时用 wrapper 固定动态轴与接口名；禁止依赖不可复现的随机 tracing。opset 初始 21；若引入 ORT contrib/custom op 必须记录并在 Go 端确认 ORT 1.32.0 支持；优先使用标准 ONNX ops。
- 相同 exporter 版本/参数重导出的图必须能复现 `graph_contract_version` 与接口签名；接口/语义变化必须递增 `graph_contract_version`。

#### 4.5.2 L1–L5 五级校验

每个 variant（至少 FP32、FP16；INT8/INT4 另见 §4.6）在固定 golden 输入集（至少：1:1、宽图、高图、极端长宽比、0/1/M 个目标、含中文 OCR 样例、空目标样例）上产生 JSON 报告：

| 级别 | 对齐对象 | 指标（必须记录） | 通过条件（建议；M0 确认具体数值） |
|---|---|---|---|
| L1 | vision encoder 中间层/grid/位置 | 每层/指定层 tensor shape、dtype、max/mean abs error、cosine similarity、NaN/Inf | FP32：无 NaN/Inf；误差低于设定阈值（如 max_abs ≤ 1e-4 或按量级记录并说明）；shape/dtype 完全一致 |
| L2 | vision 最终 `image_features` + `deepstack_0..2` | shape、dtype、max/mean abs、cosine、逐 token 最大误差 | FP32 阈值同上；FP16 阈值单独设定并记录；`deepstack` 每个通道单独统计 |
| L3 | `embed_tokens` + decoder 隐藏层（prefill/decode） | `inputs_embeds`、选定 decoder 层 hidden、`hidden_last_pre_norm` 的误差/cosine；position/shape 完全一致 | shape/dtype/position 完全一致；FP32 数值误差阈值；deepstack 注入前后误差分开记录 |
| L4 | logits | 最后位置 top-K（K=1/5/10/20）匹配、max/mean abs、cosine、top-1 margin/概率熵 | 记录 top-K 匹配率与误差；不能只写“最大误差”；对接近 tie 的样本单独标记 |
| L5 | 最终生成 | greedy token 序列匹配率、结束符、坐标 token 匹配率、`<OBJ>` 数量/位置、任务框 IoU/空预测率 | 目标为高匹配率；不要求所有样本 bit-exact；数值边界（top1/top2 接近）样本单独分析并在报告列出 |

报告必须包含：exporter 版本、git commit、模型 revision/哈希、tokenizer/processor 哈希、ORT 版本、EP、精度、每级输入样例 ID、随机种子、阈值版本。报告随 artifact 保存，CI/发布门禁检查 JSON 字段完整性；禁止用“最终输出看起来对”替代中间层校验。

**Phase 8 状态更新（2026-12-29）**：纯 Go `vision/vlm/eval.ValidateReport` + `tools/vlm_m5/reportcheck` 已自动识别 `vlm_m1_validation` / `vlm_m6_mask_decoder_validation` 报告，并执行上述 §4.5.2 provenance 字段、哈希/版本交叉一致性与 summary 一致性门禁（不要求 eval 封套；`pass=false`、缺字段、哈希不匹配、阈值版本不一致、summary 矛盾均 fail-closed）；Python `tools/vlm_m1/08_verify_artifact.py` 仍保留 artifact/graph/manifest 级检查。见 ADR 0009 与 `doc/vlm_phase8_artifact_report_provenance_gate_report.md`。

### 4.6 量化策略（评审 §4.3 修订）

| 变体 | 定位 | 导出/执行建议 | 验证要求 |
|---|---|---|---|
| FP32 | 正确性基线、导出对拍、调试 | 不追求生产速度；GPU/CPU 均可 | L1–L5 全量；作为 FP16/INT 的数值参照 |
| FP16 | **GPU 生产主线** | GPU 上优先；权重/激活 fp16，注意 softmax/norm/位置频率等敏感算子的数值稳定；logits 输出可为 fp32（见 contract） | L1–L5 + 任务指标；与 FP32 的偏差在预算内 |
| INT8 | **新增候选**：CPU/GPU 都需实测，不默认 CPU 一定更快 | 明确动态/静态量化算法、权重/激活粒度、是否保留敏感层 fp16（lm_head、embedding、vision 首尾、attention 等）；记录 ORT 1.32.0 EP 支持 | 在目标 EP 上测任务指标 + 端到端延迟/内存；不通过则降级到 FP16/FP32 |
| INT4 | 仅内存受限/特定硬件候选 | 不预设 CPU 默认性能更好；记录 MatMulNBits/group size 等参数与 EP 支持；可能仅 decoder 权重，vision 保持 FP16/INT8 | 单独验证；与 FP16 比较内存收益与精度/延迟代价；失败不影响主线 |

quantization 划分不只看整体 PPL/文本生成：对 WeVisOne 额外验收：

- `<OBJ>` 预测正确率（应有/不应有、数量一致率）；
- 坐标 token `<0..1000>` 匹配率与框 IoU（0.5/0.75）；
- 空预测率/误报率（无目标图片）；
- 小目标召回率、密集场景（多目标）召回率；
- 按目标数量分层（0/1/2–5/>5）的任务指标；
- OCR（含中文）文本/框指标、计数绝对误差/准确率。

## 5. Go 运行时设计

### 5.1 Tokenizer 与图像预处理

#### 5.1.1 Tokenizer（评审 §3.5）

实现位置建议 `vision/vlm/tokenizer`（纯 Go，无 ORT 依赖），由 `tokenizer.json` 驱动，禁止照搬旧 `vision/tokenizer`。

- **文件解析**：加载 `tokenizer.json`（11.6MB，运行期从模型目录读取，不提交到仓库）；解析 `version`、`normalizer`、`pre_tokenizer`、`post_processor`、`decoder`、`added_tokens`、`model`（BPE vocab/merges）；对不支持的 normalizer/pre_tokenizer 类型直接报错，不静默按默认行为继续。
- **Normalizer**：读取 JSON 中的类型。官方 WeVisOne-VL-2B 当前为 `{"type":"NFC"}`（已核验），使用 `golang.org/x/text/unicode/norm` 做 NFC；若 JSON 为其它类型（如 NFKC/Sequence）必须在 M2 前支持或显式拒绝并升级实现，不能硬编码 NFC 忽略配置。
- **Added tokens**：共 1036 个，包含 `<|endoftext|>`=151643、`<|im_start|>`=151644、`<|im_end|>`=151645、`<|image_pad|>`=151655、`<OBJ>`=152678 以及坐标/结构 token。按 tokenizer 规则（`special`、`normalized`、`lstrip`、`rstrip`、`single_word`）匹配；因为 `<OBJ>` 等为普通 added token（非 special），匹配优先级和切分行为必须与 HuggingFace `tokenizers` 实测对拍；不得把 `<OBJ>` 当 special token 跳过。
- **Pre-tokenizer**：官方是 `Split`（Regex）后接 `ByteLevel(add_prefix_space=false, trim_offsets=true, use_regex=false)`。
  - Regex 含大小写不敏感和 lookahead：`(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`。
  - Go 标准库 `regexp`（RE2）不支持 lookahead，不能直接等价替换；采用**手写确定性切分器**，或用纯 Go 的 `github.com/dlclark/regexp2`（.NET 正则语义、支持 lookahead/Unicode 类别）从 JSON regex 驱动。设计倾向：先以 `regexp2` 快速达到语义一致，若性能/依赖评审不通过再替换为通过全部 parity 的手写器；两者都保持纯 Go、零 CGO。
  - ByteLevel：标准 GPT-2 字节到可打印 Unicode 映射；`add_prefix_space=false`；BPE 在字节级 token 文本上执行；merges 按文件顺序/rank 合并（不是任意贪心）。
  - Post-processor/Decoder：当前 `ByteLevel(add_prefix_space=false, trim_offsets=false, use_regex=false)` post；decoder 为 `ByteLevel(add_prefix_space=true, trim_offsets=true, use_regex=true)`；Go 侧 `Decode` 必须正确处理 UTF-8 与 added tokens（输出文本包含 `<OBJ>`/`<box>` 等原样，不能误删）。
- **性能**：`tokenizer.json` 11.6MB 解析应使用流式/一次性预构建哈希表，避免每次请求扫描全部 added tokens；配置加载只在 Engine 初始化做一次；不引入包级全局缓存。
- **一致性门禁**：与 Python `tokenizers`（读取同一 `tokenizer.json`）比对：
  1. 全部 1036 个 added token 的单个/边界/与普通文本拼接编码 100% 一致；
  2. 英文/中文/数字/标点/emoji/组合字符/换行/连续空格/云形代理/NFD 输入等 corpora token IDs 100% 一致；`<OBJ>`、`<box>`、`<0..1000>` 坐标 token 全部覆盖；
  3. encode→decode（非特殊/跳过规则）一致性；
  4. 空字符串、超长文本、非法 UTF-8 字节处理策略与 tokenizer 配置一致（Go 输入字符串本身应验证合法 UTF-8 或按既定替换策略）。
- 纯 Go CI 不要求 11.6MB 官方 tokenizer 文件：提交一个小型 `testdata` fixture tokenizer（覆盖 NFC、regex split、ByteLevel、added tokens、BPE merges 的全部结构）+ 由官方生成的小型 golden JSON；真实 WeVisOne tokenizer 全量 parity 测试通过 `RAVEN_VLM_MODEL_DIR`/显式路径 gating，在 M2 验收必须执行并输出报告。

#### 5.1.2 图像预处理（Qwen2VLImageProcessor 契约）

- 输入：`image.Image`（调用方负责解码/EXIF 处理；VLM 不关心路径来源）；输出：`pixel_values` 与 `ImageGrid{GridT=1, GridH, GridW}`、逻辑 token span。
- 步骤与 `processor_config.json` 对齐：
  1. 转 RGB（忽略 alpha，按 Pillow `convert("RGB")` 规则）；
  2. `smart_resize`：factor = `patch_size * merge_size = 32`；初始 `h_bar = round(h/factor)*factor`、`w_bar = round(w/factor)*factor`（需在 Go 中复现 Python `round` 的四舍五入/银行家舍入规则，不能直接用不同舍入）；
     - 若 `max(h,w)/min(h,w) > 200`：报错（M0 确认是否允许调用方预先 resize，VLM 本身不静默放行）；
     - 若 `h_bar*w_bar > max_pixels`：`beta = sqrt((h*w)/max_pixels)`，`h_bar = max(factor, floor(h/beta/factor)*factor)`，`w_bar` 同理；
     - 若 `h_bar*w_bar < min_pixels`：`beta = sqrt(min_pixels/(h*w))`，`h_bar = ceil(h*beta/factor)*factor`，`w_bar` 同理；
     - 默认 `min_pixels=16384`、`max_pixels=2073600`（来自官方 engine 默认，写入 manifest；processor_config 的 65536/16777216 不直接作为官方推理默认）。
  3. 使用与 Pillow `Image.Resampling.BICUBIC`（resample=3）**数值兼容的双三次缩放**。`golang.org/x/image/draw` 的 CatmullRom 不保证与 Pillow 一致；实现专用 separable bicubic（含边界/clamp 与 Pillow 抗锯齿/相位规则需对照），并用 golden 像素/特征比对验收；若无法在 Go 达到像素级一致，必须量化误差预算并报告，不能假设“都是 bicubic 就一样”。
  4. rescale：`pixel * rescale_factor`（1/255），再按 mean/std=[0.5,0.5,0.5] 归一化：`(x - 0.5)/0.5`；float32（或按变体 fp16，M0 确认预处理 dtype 与图输入契约）。
  5. patch 重排：按 Qwen 顺序 `[block_y, block_x, intra_y, intra_x]` 形成 patch 序列；`grid_t=1`，`temporal_patch_size=2` 复制同一帧；`pixel_values` 形状 `[grid_t*grid_h*grid_w, 3*temporal_patch_size*patch_size*patch_size]`；记录 `GridH=h_bar/patch_size`、`GridW=w_bar/patch_size`。
- 纯 Go 测试：smart_resize/网格/span 逻辑不依赖 ORT；像素级测试用小型 PNG golden fixture；完整 processor parity（含不同长宽比/分辨率）在 M2/M4 用官方 Python processor 对照，报告记录 max/mean abs error 和下游 L1 特征误差。

### 5.2 M-RoPE 精确实现（评审 §3.3）

依据 transformers 5.5.4 `modeling_qwen3_vl.py` 的 `get_rope_index` / `get_vision_position_ids` / `compute_3d_position_ids` / `Qwen3VLTextModel.forward`：

1. **位置通道语义**：`Qwen3VLModel.forward` 接受最多 4 通道 `[text, temporal, height, width]` 的 position_ids；其中 channel 0 仅用于 HF 内部 causal mask 的位置信息，rotary 实际消费 channels 1–3（即 `[temporal, height, width]`）。`get_rope_index` 返回的形状是 **`[3, B, S]`**（temporal/height/width），不是 4 通道。我们的 `decoder.onnx` 输入 `position_ids` 固定为 `[3,B,S]`；因为 `attention_mask` 是显式输入并由图内构造 causal mask，不需要传 text channel 0。
2. **Prefill 计算（单图/单 batch 为特例，但算法按通用 batch 设计）**：
   - 用 `mm_token_type_ids`（text=0、image=1；本期不支持 video=2）把有效 token 按连续同类型分组；padding 位置按 `attention_mask` 忽略；
   - 维护 `current_pos`（按每组内容推进）：
     - **text 组**（长度 `text_len`）：三轴都取 `arange(text_len) + current_pos`；`current_pos += text_len`；
     - **image 组**：读取对应 `image_grid_thw = [T=1, H, W]`（未除 merge 的网格）；`llm_grid_t = T // temporal_merge_size(1) = 1`，`llm_grid_h = H // spatial_merge_size(2)`，`llm_grid_w = W // spatial_merge_size(2)`；
       - `temporal = start_position + arange(llm_grid_t)`（单图恒为 `current_pos`）；
       - `height = current_pos + arange(llm_grid_h)`；
       - `width = current_pos + arange(llm_grid_w)`；
       - 三轴按 `indexing="ij"`（T 最外层、H 次之、W 最内层）meshgrid 展开并与逻辑视觉 token 顺序对齐；
       - **`current_pos += max(H, W) // spatial_merge_size`**（注意：推进量是最大空间边的一半，不是视觉 token 数 `(H/2)*(W/2)`；这是 Qwen3-VL 的关键细节）。
   - 拼接所有组得到 `llm_positions [3, S]`；`mrope_position_delta = llm_positions.max() + 1 - S_valid`（`S_valid` 为去 padding 后有效长度；单图无 padding 时为 `max+1 - len(input_ids)`）。
   - 若存在 multimodal 但缺少 `mm_token_type_ids`，必须像 transformers 一样报错，不能退回普通 1D RoPE。
3. **Decode 计算**：
   - prefill 后保存 `mrope_position_delta`（单 batch 标量）；decode 步的 position_ids 三轴相同，值为绝对位置索引 + delta：
     - 无 padding/单样本：`pos = past_seq + delta`，广播成 `[3,B,1]`；
     - 有 padding/未来 batch：`base = attention_mask.cumsum(-1) - 1`（masked 位置置 0），三轴广播后 `pos = base + delta`，形状 `[3,B,S_decode]`；
   - **不是**每个 decode 步分别递增 H/W 轴，也**不是**对每个轴单独计算；三轴共享同一增量（transformers `compute_3d_position_ids` 的增量语义）。
   - `Qwen3VLModel.forward` 中 text channel（若使用 4 通道）与 rotary channels 的拆分必须在导出 wrapper 中复现；如果导出直接调用内部 text model，确认其 rotary embedding 行为等价于上述 3 轴输入。
4. **验收**：纯 Go `mrope` 单测覆盖：无图像纯文本（三轴相同）、1:1/宽/高/极端长宽比图像、图像前后均有文本、文本内多段、不同 `GridH/GridW`、prefill+16+ decode 步；与 HF `get_rope_index`/`compute_3d_position_ids` 逐元素 100% 匹配；特别测试 `current_pos` 使用 `max(H,W)/merge` 的差异用例，防止实现成 `H*W/4`。

### 5.3 DeepStack 与 `<OBJ>` 在运行时的流程

1. `imageproc` 得到 `GridH/GridW`；tokenizer 展开 `<|image_pad|>` 得 `N_image_tokens`，得到 `VisualTokenSpan`；校验 `N_image_tokens == (GridH/2)*(GridW/2)`。
2. 运行 `vision.onnx` 得 `image_features [N,2048]` 与 `deepstack_0..2 [N,2048]`；检查 NaN/Inf 与 shape（失败返回明确错误，不继续）。
3. 组装 `embed_tokens.onnx` 输入（`input_ids` 含 `<|image_pad|>` 占位，`image_features`），得到 `inputs_embeds [1,S,2048]`（prefill）。
4. 组装 `decoder.onnx` prefill 输入：`attention_mask` 全 1 `[1,S]`、`position_ids [3,1,S]`（§5.2）、`deepstack_k` 在 `span.Start:span.End` 填入对应特征其余 0、past KV 空（`past_seq=0`）；执行 prefill 得到 `logits`、`hidden_last_pre_norm`、`present KV`；统计 `Usage.PrefillDuration`、`PromptTokens`、`ImageTokens`。
5. 采样/停止；生成 token 追加 `TokenIDs`；decode 步：
   - 输入为上一 token（S=1）；
   - `position_ids` 按 §5.2 decode 规则；`attention_mask` 长度 `past_seq+1`；
   - `deepstack_0..2` 全零 `[1,1,2048]`；
   - 若本步输入 token == `<OBJ>` 且请求收集，记录 `hidden_last_pre_norm` 与该 token 绝对位置；
   - 取上一步 `present KV` 作为 past，运行 decoder 得新 logits/hidden/present KV；释放上一步 KV 与不再使用的输出 Value；
   - 统计 `DecodeDuration` 与 `GeneratedTokens`；
   - 每步检查 `ctx.Done()`、stop token、`MaxNewTokens`。
6. 结束：按 manifest 的 stop IDs 返回 `FinishReason`（注意官方 engine stop 只列 `<|im_end|>`，`generation_config` 还列 `<|endoftext|>`；manifest 记录默认 stop 列表，API 可覆盖；测试需分别验证）；解析任务输出（如 `<box>..</box>`、坐标 0..1000、`<OBJ>`）只依赖 `GenerationResult.Text`/`TokenIDs`，不依赖 ORT。

### 5.4 采样、停止与解析

- **Greedy**：`Temperature==0` 或任务默认值为 0 时取 argmax；top-k/top-p 不改变 greedy 结果。采样用 Go 标准库/明确 RNG，`Seed` 独立传入（不要全局随机源）；`temperature=0` 不消耗 RNG。
- **Repetition penalty**：按 HF `RepetitionPenaltyLogitsProcessor` 的语义对已出现 token（prompt+已生成；具体是否包含 prompt 需 M2 用 HF golden 确认）施加 `logits>0 ? logits/penalty : logits*penalty`；官方 engine 默认 1.05；如果实现选择只作用于生成段，必须在 golden 报告中说明差异并确认不影响任务验收。
- **Top-k / Top-p**：与 HF 5.5.4 generate 的 logits processor 顺序一致（先 repetition penalty，再 top-k/top-p，再 temperature/采样）；`temperature=0` 时避免除零。
- **坐标/任务解析**：复用官方 `engine.py::parse_seg_boxes`/`BOX_RE`/`COORD_RE` 与 `prompt_builder.py` 的模板和数据集规则，逐行移植并用 golden 测试；注意 `<OBJ>` 正则大小写不敏感、`</box>` 可选到文本结尾、坐标范围校验（0..1000 且 x2>x1/y2>y1）、空目标返回明确空结果而非报错。
- **上下文限制**：请求前计算 `prompt_tokens + image_tokens + max_new_tokens`；若超过 manifest `max_text_len`（8192）直接返回可识别错误（错误类型/信息包含计数）；不静默截断 prompt 或超发；`MaxNewTokens<=0` 使用 manifest 默认，仍受上下文上限约束。

## 6. 验证、基准与验收

### 6.1 分层验收（评审 §6.1）

不把“FP32 生成 token 完全一致”作为唯一或最高标准。按对象拆分：

| 对象 | 验收方式 | 通过标准（建议；M0 固化数值/版本） |
|---|---|---|
| Tokenizer | 与 HF `tokenizers` 对拍，纯 Go 单测 + 官方 tokenizer 全量（gated） | token IDs 100% 一致；全部 added tokens/坐标 token 覆盖；差异为 0 |
| Image Processor | 与官方 Python processor 对拍 smart_resize/grid/pixel_values | 网格与尺寸 100% 一致；像素/特征误差在阈值内并记录 max/mean abs、cosine；不得用“都是 bicubic”代替数值验收 |
| M-RoPE Position IDs | 与 HF `get_rope_index`/`compute_3d_position_ids` 逐元素对拍，prefill + decode | position IDs 100% 一致；`mrope_position_delta` 完全一致；覆盖多分辨率/长宽比/多步 decode |
| FP32 中间张量 | L1–L3：vision 中间、image/deepstack、embed、decoder 层/hidden | 无 NaN/Inf；shape/dtype 完全一致；误差阈值 + cosine 达 M0 设定值；deepstack 与 `<OBJ>` hidden 单独校验 |
| FP32 logits | L4：最后位置 logits | max/mean abs、cosine、top-K（1/5/10/20）匹配；对 top1/top2 接近的边界样本单独列出并分析数值原因，不要求“零误差” |
| FP32 生成 | L5：greedy 输出序列 | 以高匹配率为目标；对数值边界样本、长序列累积误差、不同 stop 规则分别统计；报告 token match rate 与任务级指标；不亮红灯的唯一条件不能是“整体看起来对” |
| FP16 / INT8 / INT4 | 端到端任务指标 + 延迟/内存（不强制逐 token 与 FP32 相同） | 任务指标在预算内（建议 F1 drop <1pt 作为检测参考，具体按任务分层设定）；`<OBJ>` 数量/位置、框 IoU、OCR、空预测率、小目标/密集召回均不退化超预算 |

### 6.2 两套评测数据集（评审 §6.2）

**A. Detection Benchmark（复用现有 WeVisOne 检测评测）**

- val602：602 张图 / 1264 个 person 实例 / 42 张空图（以本地实际数据集清单和哈希为准）；也可加 bench200 做速度回归。
- 指标：box IoU=0.50 下的 P/R/F1（沿用现有评测 `opt`/匹配约定），`<OBJ>` 预测准确率、空预测率、小目标召回、每图目标数量分层指标；记录图像分辨率与 resize 后 token 数。

**B. VLM Capability Benchmark（新增，不能用 val602 替代）**

至少覆盖：

1. OCR：中文印刷体/小字/倾斜/低对比度，文本+框定位；
2. Referring localization：单/多目标指代、属性区分、空间关系；
3. Counting：0/1/少量/密集目标、不同类别；
4. 通用 VQA/描述：验证 Qwen3-VL 文本能力与多模态融合未损坏（尤其 M5 的 4B）；
5. 边界集：密集遮挡、暗光/过曝、无目标、极端长宽比、超大/超小分辨率、截断 prompt、达到 max_new_tokens 的样本；
6. 输出协议：`<OBJ>` 数量与 `<box>` 匹配率、坐标 token 合法性、空输出/重复输出/停止符行为。

数据集清单、来源、划分、标注与评测脚本版本写入报告；A 集仅作任务回归，B 集用于能力/风险验收。

### 6.3 性能指标与稳定性（评审 §6.3）

逐项记录（禁止只报一个平均端到端时间）：

| 指标 | 定义/测法 | 备注 |
|---|---|---|
| Model Load Time | `NewEngine` 从开始到可用（分 tokenizer/manifest/session 创建三段） | 冷/热各测；记录磁盘缓存/外部数据影响 |
| First Token Latency (TTFT) | 请求开始到首个生成 token 可用；拆 prefill 执行与采样 | 图像分辨率分组；首轮/预热后分别报告 |
| Prefill Throughput | 图像 token/s、prompt token/s、总 prefill tokens/s | 记录图像 token 数 |
| Decode Tokens/s | 稳定 decode 段平均/分位（p50/p90/p95），排除首 token | 与上下文长度关系必须报告 |
| Peak RAM / Peak VRAM | 进程级/设备级峰值，模型加载 vs 推理分开 | 用系统/ORT 可观测值；记录测量方法 |
| CPU / GPU Utilization | 推理期间平均值/峰值与线程数 | CPU 线程数、GPU compute/memory 利用率 |
| 100-cycle 资源稳定性 | 连续 100 次推理后 RAM/VRAM 无持续增长、无句柄泄漏、结果一致 | 记录首/末与斜率；任何增长趋势需解释 |
| KV 扩展性 | 上下文 512/1024/2048/4096 的 decode latency 与峰值内存 | 验证 §4.4 复制/分配开销；作为 Phase 2 优化基线 |

参考：llama.cpp Q8_0 ~348 ms p50 仅作**同配置参考基线**，不是硬性门槛；硬门槛在 M0/M4 与负责人确认，可先定“不显著劣于同精度/同硬件基线且趋势合理”。

### 6.4 测试分层与 CI 约束

1. **纯 Go 单测（无 DLL/模型）**：tokenizer（fixture + golden）、imageproc（网格/算法）、mrope、sampler、任务输出解析、manifest 版本/能力校验；CI 必须通过。 **Phase 8 状态更新（2026-12-29）**：`reportcheck`/`eval.ValidateReport` 已在纯 Go 测试中覆盖 artifact validation report 的 §4.5.2 provenance 完整性与一致性门禁（7 份模型校验报告可离线校验）。
2. **ORT 绑定/接口测试（需要 `RAVEN_ORT_LIB_PATH`）**：现有 `ort/ort_api_test.go` 覆盖 1.32.0；新增绑定测试覆盖 `CreateTensorAsOrtValue`/空 tensor/FP16 读取/输出元信息（若新增），以及零长度 KV 输入可行性。
3. **Toy 模型契约测试**：小型 Qwen3-VL 结构 toy ONNX（随机权重）验证：动态 shape、prefill/decode、零长度 past、KV 输出/输入、deepstack 注入、`<OBJ>` hidden（pre-norm）与 M-RoPE 输入通路；可作为所有 ORT/UI 测试的离线夹具（不提交大模型）。
4. **真实模型 golden 测试（gated）**：由 `RAVEN_VLM_MODEL_DIR` 或显式路径启用；未设置时 `t.Skip` 而非失败；M1/M2/M3/M4 验收必须实际运行并产出 L1–L5 报告与性能报告。
5. **GPU 策略测试**：`ExecutionRequireGPU` 无 GPU/驱动/EP 不满足时必须报错而非回退 CPU；`ExecutionAuto` 回退时 `ExecutionInfo.FallbackReason` 非空；`ExecutionCPUOnly` 不得加载 GPU EP。
6. 所有新纯 Go 测试使用 `go test ./vision/vlm/...` 可直接运行；禁止依赖 CGO 或 Python 运行时。

## 7. 里程碑（评审 §7 修订）

原则：**M0 是 go/no-go 门禁；M0 未通过不写 M1–M3 业务代码**。周期估算待 M0 实测后重排（原估算偏乐观）。

### M0：环境、官方权重与导出/运行时可行性验证（当前阶段）

任务与必须回答的问题：

1. 建立独立导出 venv，锁定 Python/torch/transformers/onnx/onnxruntime/onnxscript 版本；记录 GPU 环境（driver 621.47、CUDA 13.5.1、cuDNN 9.29.0.40、ORT 1.32.0 CUDA13）；确认能加载官方 WeVisOne-VL-2B（含 `mask_decoder.pt` 仅作只读证据提取，不必实现 mask 推理）。
2. 验证官方模型前向可产出：任意选定文本层 hidden、最后一层 pre-final-norm hidden、ViT layers 5/11/17/23 pre-merge 特征、deepstack 特征、`<OBJ>` token hidden；记录 tensor 名/shape/dtype/语义，作为导出契约依据。
3. 导出最小 toy/官方子图，验证三项关键 ORT 1.32.0 行为（CUDA 与 CPU 至少各一次）：
   - 动态 S / prefill 与 decode、`past_key_values` 零长度输入、28 层 KV 输出/下一步输入；
   - `image_features` 零行输入（decode embedding）是否合法，决定方案 A 细节；
   - `decoder.onnx` 输出 `hidden_last_pre_norm` 与 logits 的语义可导出（final norm/lm_head/last-token slice 正确）。
4. 对比三图方案 A（embed_tokens 独立）与方案 B（embedding 合入 decoder）：导出复杂度、Session 调度开销、L1–L5 可实现性、量化影响；至少用真实权重测 prefill/单步 decode 的调用开销占比。
5. 验证 Go 侧最小可行性：
   - `CreateTensorWithDataAsOrtValue` 是否能创建空 tensor；如否则验证 `CreateTensorAsOrtValue` 的增量绑定方案；
   - FP16 输出 tensor 读取路径（现有 `GetTensorData` 无 FP16 分支）；
   - 现有 `vision.OnnxConfig` 的 CUDA 静默回退问题是否必须由 VLM 自建 SessionOptions 绕过；
   - `execution_require_gpu` 能否可靠检测 GPU EP 实际生效/是否存在 kernel 级回退（测试 EP 设备查询或 profiling/日志方案）。
6. Tokenizer 依赖与 parity 原型：验证 `x/text/unicode/norm` + `regexp2`（或手写 splitter）对官方 `tokenizer.json` 的 token IDs 是否可达到 100%；评估依赖/性能。
7. 输出 M0 报告：环境版本、脚本/哈希、官方模型事实、A/B 对比、每项可行性结论与风险、更新后的 M1–M5 估算及最终具体阈值（L1–L5、性能）。

**M0 退出条件**：上述 1–7 有可复现证据（脚本/命令/报告/必要的小型 fixture），且 A/B 方案、tokenizer 依赖、EP 严格模式、空 tensor/KV/FP16 读取路线均有明确结论。

### M1：WeVisOne FP32 三子图导出与 L1–L5 对齐

- 导出 `vision/embed_tokens/decoder`（FP32），固定接口名/动态轴/`graph_contract_version=1`；
- 实现导出对拍与 L1–L5 JSON 报告；覆盖规定 golden 集（分辨率/长宽比/空目标/中文 OCR/多目标）；
- 输出 manifest v1（含能力声明占位、兼容性字段、哈希）；
- 退出：L1–L4 阈值达标、L5 greedy 报告完成、报告可由 CI 校验字段结构。

### M2：Go 前端（Tokenizer / ImageProcessor / M-RoPE / 任务解析）

- 实现 `vision/vlm/tokenizer`、`imageproc`、`mrope`、任务 prompt/parse；
- 纯 Go golden/fixture 测试 + 真实 tokenizer/processor gated 全量对拍；
- 完成上下文上限/错误处理/UTF-8/极端图像边界测试；
- 退出：Tokenizer/M-RoPE 100% 对齐；ImageProcessor 网格/尺寸对齐且误差达标；解析 golden 全过。

### M3：Go Runtime + KV Cache + Decoder（FP32 端到端）

- 实现 `vision/vlm` Engine/Generator：manifest 校验、严格 EP 选择、session 生命周期、prefill/decode 循环、采样/停止、Usage、`<OBJ>` hidden、`Destroy() error`；
- 增加最小 `ort` 绑定（显式 dtype/FP16 张量、空张量、必要输出元信息；若 M0 决定需要）；
- 实现 toy ONNX 测试与真实模型 gated E2E；测 Phase 1 基线（TTFT、Decode tok/s、KV 扩展、100-cycle）；
- 退出：FP32 端到端 L5 达标/报告完整；生命周期/并发/leak 测试通过；`RequireGPU`/`Auto`/`CPUOnly` 策略测试通过。

### M4：FP16/INT8/INT4、精度与性能

- 导出/验证 FP16 主线，按预算验收 L1–L5 与任务指标；
- 按需做 INT8 与 INT4（明确目标 EP、量化配置、敏感层保留），用 A/B 集评测任务指标与延迟/内存；
- 记录峰值 RAM/VRAM、100-cycle 稳定性、KV 长度曲线；决定是否需要 Phase 2 KV 复用/IoBinding 优化并单独立项；
- 退出：FP16 生产候选达标；INT8/INT4 有明确采纳/拒绝结论与数据；性能报告可复现。

### M5：Qwen3-VL-4B 通用生成适配与进一步优化

- 以 `vision/qwen3vl` 薄封装验证 `vision/vlm` 对更大模型/不同 hidden/层数/vocab/量化配置的通用性；先做通用文本生成，不要求 WeVisOne 任务；
- 视内存情况验证 4B 的 FP16/INT8/INT4；量化/图融合/Attention 优化另行评估；
- 若性能与内存不满足 RTX 4070 Ti 12GB，记录支持范围与建议硬件，不强行压缩到失真；
- 退出：至少 1 个 4B 变体在声明硬件/精度下可复现运行并报告指标。

### M6（Phase 2，单独立项）：Mask Decoder / 分割 / 抠图

- 导出 `mask_decoder.onnx`；对齐官方 `visual_feature_layers=(5,11,17,23)` pre-merge 特征、`cnn_image` 1024×1024 RGB BICUBIC、归一化 box、`<OBJ>` pre-norm hidden；
- 验证多 `<OBJ>` batch、instance-conditioned alpha matte 输出与参考实现；
- 必须继承 `graph_contract_version` 递增、L1–L5/任务指标与生命周期约束。

## 8. 风险与应对

| 风险 | 影响 | 应对/验证点 |
|---|---|---|
| 无现成完整 WeVisOne ONNX，导出定制子图复杂 | 可能阻塞 M1 | M0 先做最小导出/A-B 对比；保留 pre-merge 输出开关；对官方模型 forward 模块做 hook 对齐 |
| M-RoPE/DeepStack 语义复现错误 | 输出位置/融合错，任务指标骤降且难定位 | L1–L5 逐级对拍；M2 纯 Go golden；文档明确 `max(H,W)/merge`、decode delta 广播、注入层 0/1/2 |
| 动态 KV/动态 shape 与 ORT 优化器冲突 | 导出成功但运行失败或性能差 | M0 实测零长度/动态 S；考虑 attention mask/动态轴；M4 测 KV 扩展与优化器设置（如 MemPattern） |
| 现有 `vision.OnnxConfig` CUDA 静默降级 | 声称 GPU 却实际跑 CPU | VLM 自建选项并实现 `ExecutionPolicy`/`ExecutionInfo`；M0 验证检测方式；不改现有检测行为 |
| Tokenizer/正则语义差异（尤其 lookahead/Unicode/added tokens） | 文本/坐标 token 错位 | JSON 驱动 + `regexp2`/手写 splitter 对拍 + 全量 added token/corpus golden；不假设 normalizer |
| Pillow BICUBIC 与 Go 库不一致 | 视觉特征偏差、框精度下降 | 专用 bicubic 实现 + 像素/特征误差预算 + gated 官方 processor 对拍；不以“同名为 bicubic”验收 |
| INT8/INT4 精度或速度不达预期 | 内存/性能目标落空 | 不预设变体收益；按任务指标决策；保留 FP16 主线；记录 EP/算子支持 |
| 12GB VRAM 不足（长上下文/高分辨率/4B） | OOM 或需要在 CPU 降级 | M3/M4 记录峰值与上下文曲线；设置明确 `max_pixels`/`max_new_tokens` 上限并报错；4B 单独评估 |
| `<OBJ>` hidden 语义/数量错位 | Phase 2 mask 质量错误 | 明确 pre-norm/捕获步；golden 验证每个 `<OBJ>`；Phase 2 前再做 teacher-forcing 全量对拍 |
| 参考文章不可得/环境差异 | 导出技巧缺失 | 不阻塞；以 transformers/官方代码为事实源；如拿到原文仅补充 M0 |
| 当前环境磁盘紧张 | 导出大模型/转换临时文件失败 | M0 前清理缓存/检查磁盘；导出使用临时目录并分变体生成；不把大模型入库 |
| 顶层 `lib/onnxruntime.dll` 为 1.30.0 | 误用旧 API/DLL | 文档/测试强制 `RAVEN_ORT_LIB_PATH`；`ExecutionInfo` 校验 ORT 版本；CI 固定 ORT_VERSION 1.32.0 |

## 9. 三项新增设计（评审 §9）

### 9.1 模型兼容性与能力声明

- manifest `vlm.capabilities` 作为唯一能力声明源：任务列表、输入模态（单图/多图/视频/多轮）、最大上下文、支持精度、是否支持 mask decoder、是否输出 pre-norm hidden、已验证 EP/平台、图布局与 contract 版本。
- 运行时启动/执行前校验：
  - 任务接口调用前检查 `tasks` 是否声明并**已验证**（不能仅凭模型权重存在推断支持）；
  - 不支持的模态/多轮/mask decoder 直接返回“不支持”错误；**Phase 7 状态更新（2026-12-29）**：提示中出现 `video_token_id` 时已按 `capabilities.video` fail-closed（真实模型为 `<|video_pad|>`=151656；即使声明 video=true，当前运行时仍明确拒绝未实现的视频输入）。
  - `object_hidden_pre_norm` 未声明时禁止使用 Phase 2/mask 相关能力；**Phase 7 状态更新（2026-12-29）**：已返回类型化 `ErrObjectHiddenUnavailable`，且 `DecodeMasks` 入口同步复核该声明。
  - 量化变体若未列入 `verified_precisions`，默认拒绝（除非显式 `AllowUnverified` 开发开关，并在日志/API 返回警告；生产默认关闭）。
- 能力声明在 M0/M1/M3/M4 之后才写入/更新对应项，并在 `validation-report` 中可追溯。

### 9.2 Runtime 与 Artifact 版本兼容机制

至少以下版本/标识进入 manifest 与启动检查：

- `format_version: "1.0"`（RMP 兼容基础）+ `vlm.schema_version: 1`（VLM 扩展）；
- `graph_contract_version`（图接口/语义变化递增）；
- `runtime_compat.min_ort_version`（当前要求 `>= 1.32.0`）与 `ort_api_version`（32）以及需要的平台/架构；
- `model_revision`、`weights_sha256`、tokenizer/processor/chat template 哈希、`exporter_version`、`quantization` 配置；
- manifest 与 tokenizer/processor 文件引用清单（路径/哈希/大小）；加载时验证，缺失/不匹配拒绝启动；
- 兼容矩阵规则：Go 运行时声明支持的 `schema_version`/`graph_contract_version` 范围；artifact 低于最低 ORT 版本或高于运行时支持的 contract 版本时返回明确错误，禁止“先跑跑看”；
- 升级策略：图签名不变但权重/量化变化可保持 contract；接口/语义变化必须新 contract 版本，且运行时同时支持旧版本由实现阶段决定（至少明确拒绝策略）。

### 9.3 硬件能力探测与 EP 选择

- 保留 `ExecutionAuto`/`ExecutionRequireGPU`/`ExecutionCPUOnly`（§3.3）：
  - `CPUOnly`：不注册 GPU EP，不加载 CUDA provider DLL；
  - `RequireGPU`：必须同时满足：① CUDA EP 可用且成功 appends；② session 创建成功；③ 首次 probe 推理在 GPU 上执行（不能只看 `AvailableProviders()` 或 append 返回值）；若任一失败，返回错误并附带最后检测到原因，不回退 CPU；
  - `Auto`：优先尝试 GPU；失败则重建 CPU session，`ExecutionInfo.Provider="cpu"` 且 `FallbackReason` 非空；不能悄悄回退而不上报。
- `ExecutionInfo` 由 VLM 记录并返回：请求策略、实际 EP、ORT 报告版本、CUDA 初始化状态、回退原因、模型 artifact 标识/contract 版本。
- 当前 `vision.OnnxConfig` 的 `UseCuda` 行为是“预检查后用 Warnw 记录并回退 CPU”（见 §11），不能满足 `RequireGPU` 语义；VLM 需从共享 `ort.Engine` 自行创建 `ort.SessionOptions`，不依赖该回退逻辑。
- 硬件探测依赖的 ORT C API（`GetEpDevices`、`SessionGetEpDeviceForInputs/Outputs` 等）目前仅在 `OrtApi` 结构声明、未进入 `apiFuncs` 绑定；M0 评估是补齐这些绑定还是采用日志/profiling/独立 GPU 探针检测 kernel 级回退，结论写入 M0 报告。
- 线程/内存选项：VLM options 显式设置 `ExecutionModeSequential`、`IntraOpNumThreads`、`GraphOptimizationLevel`；`MemPattern` 在动态 KV/动态 shape 下需 M0 对比开启/关闭（现有 `vision.OnnxConfig` 默认开启），由 M0 实测后写入 VLM 默认配置。
- CUDA 设备 ID/显存限制：当前 `ort.SessionOptions.EnableCUDA()` 只做默认 append，未调用 CUDA provider options 更新；VLM 首期默认设备 0，如需多卡/显存限制再增量绑定，不在本期假支持。

## 10. 决策清单（评审 §8 更新）

| # | 决策项 | 本稿结论/建议 | 状态 |
|---|---|---|---|
| 1 | 首个交付模型与范围 | WeVisOne-VL-2B 对象级（detection/referring/point/count/OCR）优先；Mask Decoder Phase 2；Qwen3-VL-4B 放 M5 且只要求通用生成 | 建议确认 |
| 2 | 包/接口边界 | 独立 `vision/vlm` + `vision/wevisone`/`vision/qwen3vl` 薄封装；不纳入 `vision.Predictor`；依赖方向按 §3.2 | 建议确认 |
| 3 | 图拆分 | 默认 A（vision/embed/decoder 三图）；M0 对比 B；manifest 记录 `embedding_mode`；接口/语义变更升 `graph_contract_version` | 建议确认 |
| 4 | 导出方案 | 从官方 safetensors 自定义导出，禁止社区 ONNX 拼装；L1–L5 + JSON 报告 + 版本/哈希；opset 21 起步 | 建议确认 |
| 5 | 量化路线 | FP32 基线；FP16 GPU 生产主线；INT8 候选；INT4 单独验证、不预设 CPU 默认优；任务指标按 §4.6 | 建议确认 |
| 6 | 精度验收标准 | 按对象分层（§6.1）；不以 FP32 token 完全一致作为唯一标准；阈值在 M0 固化并写版本 | 建议确认 |
| 7 | 性能验收 | 记录 §6.3 全指标 + KV 扩展 + 100-cycle；348 ms 仅参考非硬门槛；具体门槛 M0/M4 与负责人确认 | 建议确认 |
| 8 | Tokenizer 依赖 | 允许纯 Go 小依赖：`x/text/unicode/norm`（已有）+ `regexp2`（必要时，需评审/性能确认）或手写 splitter；零 CGO | 需确认 `regexp2` 依赖 |
| 9 | API 形态 | `Request`/`GenerationResult`/`Usage`、`Destroy() error`、任务接口独立、`context` 取消到步骤边界、`ExecutionPolicy`/`ExecutionInfo`<br>**Phase 5 状态更新（2026-12-29）**：`context` 取消已支持在途 ORT Run 通过 `RunOptions.SetTerminate` 打断（ADR 0006），历史表述保留 | 建议确认 |
| 10 | 上下文/默认参数 | 默认 `max_new_tokens=4096`、`temp=0`、`top_p=.95`、`top_k=50`、`rep_penalty=1.05`、stop=[151645]、`min_pixels=16384`、`max_pixels=2073600`、`max_text_len=8192`，全部由 manifest 声明 | 建议确认 |
| 11 | Manifest 扩展 | 沿用 RMP `format_version:"1.0"`，新增 `vlm.schema_version:1`、能力/兼容性/图布局字段；不破坏旧模型加载 | 建议确认 |
| 12 | 参考文章 | 当前不可得，不阻塞；拿到后仅补 M0 导出技巧 | 知情即可 |

## 11. 设计 vs 现有代码库全面审查

> 审查范围：`ort/`（`api.go`、`onnxruntime.go`、`session.go`、`value.go`、`utils_windows/unix.go`）、`vision/onnx.go`、`vision/predictor.go`、`vision/manifest`、`vision/tokenizer`、`vision/depth_anything3`、`vision/yolo26`、`internal/modelpath`、`examples`、`go.mod`、`.github/workflows/integration.yml`、现有测试与 `doc/project_design.md` 约束。本轮未修改任何 VLM 业务代码，仅修改本文档。

### 11.1 现有 `ort` 绑定能力与 VLM 需求对照

| 需求 | 现有代码事实 | 结论/行动 |
|---|---|---|
| ORT 1.32.0 / API 32 | `ort.ApiVersion32`、`DefaultApiVersion=ApiVersion32`；`ortApi` 函数表 429 项；`apiFuncs` 约 60 个包装，按 `e.version >= ApiVersion*` 注册新函数 | VLM 要求 ORT ≥1.32.0；新增绑定必须按既有版本门禁模式追加，保持纯 Go/purego |
| 单例 Engine/DLL | `vision/onnx.go` 的 `engineState`（Mutex，非 sync.Once）；`OnnxConfig.New` 顺序：stale 检测 → M1 不同路径拒绝 → 同路径复用/缺失创建；创建失败回滚；`OnnxConfig.Destroy` 仅销毁 `SessionOptions`，不销毁 `Engine` | VLM 不新建全局 Engine 单例；通过 `OnnxConfig` 取得共享 `*ort.Engine` 且不拥有其生命周期；仍需遵守 stale/M1/M2 契约，不绕过 DLL 单例 |
| SessionOptions 精细控制 | `SessionOptions` 提供 SetIntra/InterOp、ExecutionMode、MemPattern、GraphOptLevel、CpuMemArena、EnableCUDA/CoreML等；`EnableCUDA()` 只创建默认 `CUDAProviderOptionsV2` 并 append，未调用 `updateCUDAProviderOptions`（不支持 device id/arena 等 CUDA 选项）；`OnnxConfig.New` 写死 `InterOp=1`、`Sequential`、`MemPattern(true)`、`GraphOptAll`、`CpuMemArena=EnableCpuMemArena` | VLM 自行构建 SessionOptions（从共享 Engine）以控制 `MemPattern`（动态 KV 需 M0 实测）、线程、EP 策略；首期不支持多卡/显存限制并明确声明 |
| 严格 GPU 语义 | `OnnxConfig.New`：`UseCuda` 先检查 `AvailableProviders` 含 CUDA；但 `EnableCUDA()` 失败时仅 `ortlog.Warnw` 后销毁并重建 CPU options（静默回退，只留日志）；CoreML 同语义 | 与评审 §9.3/`RequireGPU` 冲突；VLM 不走 `UseCuda` 回退路径（例如以 `UseCuda=false` 借用 Engine 后自建 options 并自行 append/检测，失败即报错）；不修改现有检测模型行为除非另行评审 |
| EP 能力/设备探测 | `Engine.AvailableProviders()` 存在（只返回已编译 provider 列表）；`GetEpDevices`、`SessionGetEpDeviceForInputs/Outputs`、`EpDevice_GetMemoryCapacity` 等 C API 指针在 `ort/api.go` 但前两者仅有字段无 `apiFuncs`/Go 包装；`EpDevice_GetMemoryCapacity` 已登记为 1.32 新绑定 | M0 决定是否补齐 `GetEpDevices`/`SessionGetEpDevice*` 绑定，或采用 profiling/日志/GPU 探针检测 kernel 级回退；至少 append 失败与 session 创建失败必须显式报错 |
| 张量创建 | `Engine.NewTensor(shape, data any)` → `parseInputData`（仅数值 bool/整型/浮点切片）→ `CreateTensorWithDataAsOrtValue`；支持 float32/float64/int64/int32/int16/int8/uint64/uint32/uint16/uint8/bool；**不支持 Float16/BFloat16**；空切片时 `dataPtr=nil`、长度 0 | VLM 需新增显式 dtype/FP16 创建（如 `NewTensorWithType`/`NewTensorFloat16`）；`CreateTensorAsOrtValue` 字段存在但未注册/包装；零长度 tensor 的 ORT 行为必须 M0 实测（尤其 image_features `[0,2048]`、past KV `past_seq=0`） |
| 张量读取 | `GetTensorData[T]` 明确返回**拷贝**（ORT 内存对调用方安全）；switch 仅处理数值类型（含 Uint16），**Float16（元素类型 10）/BFloat16 会落入 unsupported error**；即使 `T=uint16` 也因 enum 不匹配而失败；`Destroy` 后缓存清空；无零拷贝 view API | 需要新增 FP16/BF16 读取或转换为 float32 的 helper；logits 读取为拷贝（约 0.6MB/步），Phase 1 接受并记录，Phase 2 评估专用/零拷贝读取；注意其他文档中“零拷贝”表述不代表当前实现 |
| Shape/类型元信息 | `Value.GetShape` 缓存非空 shape；`Value.GetElementCount` 零元素不缓存（重复查询，不是错误）；`Session.GetInputShape(index)` 仅输入，返回符号 dim 为 -1；未包装 `GetOutputShape`/输出元素类型查询；`getTypeAndShapeInfo` 内部；`Session.GetInputShape` 正确不释放 borrowed tensorInfo | VLM 启动可用 `Session.InputNames/OutputNames` 校验名字，形状/类型首跑校验或在 M0 决定是否补最小输出元信息绑定；不要误用已释放 info |
| Session Run / 输出选择 | `Session.Run(inputs map[string]*Value)` 返回所有 `s.OutputNames` 对应的 map；每次调用分配 names/handles/output map；错误时释放部分 output handles；输入 name ptr 有 sync.Map 缓存；无输出子集选择；无 `RunOptions`/terminate；`RunWithBinding` 等仅字段无绑定 | Phase 1 decoder 每步会返回 28×2 KV + logits + hidden，Go 必须全量接收并逐个 Destroy；每步 map/slice 分配是基线成本；取消只能在步骤边界；Phase 2 再引入 IoBinding/输出复用与可能的 RunOptions terminate<br>**Phase 5 状态更新（2026-12-29）**：IoBinding 已在 M6/Phase 2 落地，`RunOptions` terminate 绑定及 VLM 在途取消已在 Phase 5 补齐（ADR 0006），历史表述保留 |
| IoBinding | `ort/api.go` 有 `RunWithBinding`(133)、`CreateIoBinding`(134)、`ReleaseIoBinding`(135)、`BindInput`(136)、`BindOutput`(137)、`BindOutputToDevice`(138) 等字段，但 `apiFuncs` 与 Go API 尚未暴露 | 列为 Phase 2 KV/缓冲复用增量；不阻塞 Phase 1；届时按既有 `apiFuncs` 模式绑定并加测试。**Phase 6 状态更新（2026-12-29）**：IoBinding 绑定早已在 M6/Phase 2 落地；Phase 6 补齐其 nil/销毁/foreign/缺 symbol 校验与负向用例（ADR 0007），历史表述保留 |
| 生命周期安全 | `Value.Destroy`/`Session.Destroy`/`SessionOptions.Destroy` 均 `sync.Once`；`DestroyValueSlice`/`DestroyValues` 提供批量释放；无运行期并发安全保护（Session 本身不可并发 Run） | VLM Engine 需自行串行化 Generate 与 Destroy 竞态；每步/错误路径用统一清理函数释放所有 Value，防泄漏；不依赖 GC finalizer。**Phase 6 状态更新（2026-12-29）**：`Destroy` 全部 nil-safe 且仅在释放 symbol 存在时调用原生释放，即使缺 symbol 也清空 Go handle；索引越界（含零元素元数据）已 fail-closed（ADR 0007），历史表述保留 |
| API 版本可降级测试 | `ort` 当前支持 `WithApiVersion` 降级，新增 1.32 绑定在 `e.version >= ApiVersion32` 时注册；`ort/ort_api_test.go` 当前硬编码 CUDA13-1.32.0 DLL 路径并断言版本/Api32 | 新增 VLM 所需绑定必须版本门禁；测试不要新增硬编码本机绝对路径（或沿用现有 env/跳过策略）；保持旧版本兼容测试可通过 |

### 11.2 既有 `vision` 包约定与 VLM 对照

1. **`vision/onnx.go` Engine 单例约束**：`OnnxConfig.New()` 已实现 2026-08 修复的 `engineState` 生命周期契约（stale 检测先行 → 不同路径 M1 拒绝 → 同路径复用/缺失重建），并仅在创建新 Engine 时设置 `cfg.OnnxEngine`。VLM 设计必须复用该入口/契约；不得新建第二个 package 级 Engine 单例，也不得调用 `OnnxConfig.Destroy()` 误以为销毁了 Engine。
2. **`OnnxConfig.New` 的 CUDA 回退限制**：其注释明确“边界设备韧性”，CUDA/CoreML enable 失败仅 WARN 回退 CPU；同时还写死 `MemPattern(true)`、`InterOp=1`、`ExecutionModeSequential`、`GraphOptimizationLevelAll`。这与 VLM 的 `RequireGPU`、动态 KV/MemPattern 调优、显式回退报告要求不兼容。设计采用：VLM 取得共享 Engine 后**自建** `ort.SessionOptions`（已确认 `NewSessionOptions`、`EnableCUDA` 等均为公开可用），不调用 `OnnxConfig.New` 产生的 options（若借用时已创建，需销毁回收）；M0 实测该路径并决定是否未来增加 `vision` 辅助函数。
3. **模型包工程模式**：`vision/depth_anything3`（`Config{ModelPath, OnnxRuntimeLibPath, UseCuda, UseCoreML, NumThreads, EnableCpuMemArena, ApiVersion}` + `DefaultConfig()` + `NewEngine(cfg)` → `convertutil.CopyProperties` 到 `vision.OnnxConfig` → `oc.New()` → `NewSession` → `oc.Destroy()`）与 `vision/yolo26`（`DetEngine` + `staticSquareInputSize(session)` 自适应输入尺寸）是现有独立/检测模型范式。VLM 建议沿用命名的 `Config`/`DefaultConfig`/`NewEngine` + `Engine` 实例、`Destroy()` 释放 session；但 API 为 `Generate`/任务接口，不伪装成 `vision.Predictor`；`Destroy() error` 是 VLM 新增约定，不修改已有 `Predictor.Destroy()`。
4. **`vision/tokenizer` 不可复用**：其 `Bundle` 是 GroundingDINO 所需的 `InputIds/AttentionMask/TokenTypeIds/TextSelfAttnMasks/PositionIds` 五个 `*ort.Value`；`Acquire` 优先读 `.token_cache/*.bin`，回退到 `Placeholder`（占位 tokenization），`LoadCached` 还拒绝 `len(captions)!=1`。它没有 BPE/ByteLevel/added tokens/chat template 能力，也不适合 VLM 文本解码。因此新设计在 `vision/vlm/tokenizer` 从零实现，保留 `vision/tokenizer` 不动。
5. **`vision/manifest` 当前结构有限**：`Manifest` 字段为 `format_version`/`model_type`/`model_version`/`task`/`runtime`/`input_size`/`labels`/`sub_models`/`params`；`Load` 只做 `json.Unmarshal`（未知字段被忽略，无格式版本/能力校验）；提供 `SubModelPath`（path traversal 防护）、`ParamInt/Bool/Float/Map`、`InputSizeAt`。因此 VLM 的 `schema_version` 不能伪装成已有字段，本稿改为 `vlm.schema_version` 扩展；若在 `vision/manifest` 上扩展字段，必须保持旧结构兼容并补测试（或由 `vision/vlm` 独立解析但校验 `format_version`）。
6. **`vision/predictor.go` 边界明确**：`Detection`/`Prompt`/`Predictor`/`BatchPredictor`/`DepthPredictor` 只服务检测/深度；注释与 `doc/project_design.md` 均声明 OCR/VLM/Depth 使用独立接口，不纳入 `Predictor`。本设计不导入、不修改这些类型。
7. **路径/环境约定**：模型根通过 `RAVEN_MODELS_DIR`/`models`（当前 `models` 为指向共享模型目录的链接）与 `internal/modelpath` 解析；示例使用 `examples/paths.go` 的 `ExampleModelPath`；测试使用环境变量 gating（现有 `ort`/`vision` 测试里可见 DLL 路径/hardware gating 模式）。VLM 建议新增 `RAVEN_VLM_MODEL_DIR` 作为显式模型目录覆盖，所有真实模型测试无变量时 `t.Skip`，纯 Go 测试不依赖任何环境变量。
8. **依赖与代码风格**：`go.mod` 为 `go 1.24.4`、纯 Go `purego`、`x/image`、`x/text`（当前 indirect）。新 VLM 代码必须零 CGO、无 package 级可变全局状态；若引入 `regexp2` 为纯 Go 依赖且需在评审确认；`x/text/unicode/norm` 可直接从 indirect 提升为 direct。不要修改 `vendor/`（若有）、生成文件、`include/` 第三方 C 头、字体等。
9. **构建/测试/CI**：`go build ./...`、`go vet ./...` 当前通过；纯 Go 测试命令（不依赖 ORT DLL）如 `go test -v -count=1 -run 'TestFillCHW|TestNMS|TestComputeIOU|TestDrawer_DrawText' ./...`；`go test -v -count=1 ./ort/...` 需要真实 ORT 1.32.0 DLL（当前 `ort_api_test.go` 指向 CUDA13-1.32.0）；CI `.github/workflows/integration.yml` 已把 `ORT_VERSION` 设为 1.32.0。VLM 新增测试需继续区分纯 Go 与需要 DLL/模型的测试，避免污染现有 CI 稳定性；本地 `golangci-lint` 版本与 `.golangci.yml` 不兼容属于既有问题，与本设计无关。
10. **当前代码库没有 VLM 实现/资产**：`vision/` 下无 `vlm/wevisone/qwen3vl` 包；本地无 WeVisOne ONNX artifact；Python 环境缺导出工具链；公开社区 ONNX 已验证不满足 vocab/deepstack 契约。因此 M0 是实际编码前的必要门禁。

### 11.3 审查结论（必须带入后续实现的差异清单）

1. **设计总体与仓库约束一致**：独立包/独立接口、依赖方向、Engine 单例复用、纯 Go、manifest 路径、测试分层均符合现有项目结构；无需改动 `vision.Predictor` 或现有检测模型代码即可新增 VLM。
2. **Phase 1 需要的最小 `ort` 增量绑定**（均应为 add-only、按 API 版本门禁，避免破坏旧版本）：
   - 显式 dtype / FP16 张量创建与读取（FP16/BF16→float32 helper），或等价最小接口；
   - 零长度 tensor 创建（先验证现有 `CreateTensorWithDataAsOrtValue` + nil ptr 是否可用；否则注册并绑定 `CreateTensorAsOrtValue`）；
   - 如 M0 证明需要，输出 shape/type 查询（用于启动/首次运行契约校验）；
   - M0 决定是否补齐 EP 设备查询绑定用于严格 GPU 检测。
3. **Phase 2 再增加**：IoBinding/RunWithBinding 绑定与 KV 缓冲复用、可选 RunOptions 取消/terminate；不把这些塞入 Phase 1 以免扩大风险。 **Phase 5 状态更新（2026-12-29）**：IoBinding 与 `RunOptions` terminate/在途取消均已实现并验证（ADR 0006、Phase 5 报告），历史计划文本保留。
4. **现有 `OnnxConfig` 的 CUDA 静默回退与 `MemPattern(true)` 不能直接用于 VLM 的严格 GPU/动态 shape 语义**；设计已要求 VLM 自建 SessionOptions 并上报 `ExecutionInfo`。这属于新增 VLM 运行时行为，不修改现有 `UseCuda` 兼容语义。
5. **代码事实已反过来修正了设计细节**：
   - `GetTensorData` 是拷贝语义且无 FP16 分支 → 写入 §5.4/§11.1 与 M0/M3 行动项；
   - `vision/manifest` 实际字段是 `format_version` 而非 `schemaVersion` → §4.1 改为兼容扩展；
   - 现有 `vision/tokenizer` 不是 BPE tokenizer → §3.2/§5.1 明确新包；
   - `Session.Run` 无输出过滤且无 IoBinding 包装 → §4.4/§5.4 明确全量 KV 释放与 Phase 2 优化；
   - `OrtApi` C 函数表（429）与 `apiFuncs` Go 包装（约 60）不是一个数量级 → §2 已更正表述。
6. **M0 未决阻塞项**：导出工具链环境、动态/零长度 KV 与空 `image_features`、方案 A/B、tokenizer splitter 依赖与 parity、Pillow bicubic 数值对齐、FP16 读取/空 tensor 绑定、严格 GPU/回退检测、manifest 扩展与测试 fixture 策略。这些均已在 §7 M0 列出退出条件；在 M0 完成前不进入 M1–M3 实现。

## 12. 关键 Token / 常量 / 公式速查

### 12.1 Token IDs（WeVisOne-VL-2B `tokenizer.json` 核验）

| 名称 | ID | 备注 |
|---|---:|---|
| endoftext / pad | 151643 | eos_token_id 之一（HF generation_config 列在末尾，官方 engine stop 仅 im_end） |
| im_start | 151644 | chat template |
| im_end | 151645 | 官方默认 stop / eos |
| vision_start | 151652 | 图像序列起点 |
| vision_end | 151653 | 图像序列终点 |
| image_pad | 151655 | `image_token_id`；展开数量 = `(GridH/2)*(GridW/2)` |
| `<OBJ>` | 152678 | 每预测 box 后输出；sidecar 校验 token id |
| 坐标 token | `<0>` ... `<1000>` | 归一化坐标；解析时范围 0..1000 且满足 box 合法 |
| vocab_size | 152680 | config 声明；实际 BPE vocab 151643（0..151642）+ added_tokens 1036（151643..152678），embedding/lm_head 最后两行差需 M0 核对（不共享权重） |
| added_tokens | 1036 | 含 `<box>`、`</box>`、`<point>`、`<polygon>`、`<OBJ>` 等 |

### 12.2 模型结构常量（2B）

- Text：28 layers，hidden 2048，16 attention heads，8 KV heads，head_dim 128，vocab 152680，`tie_word_embeddings=false`，dtype bfloat16（导出 FP32/FP16 需显式转换）。
- Vision：24 layers，hidden 1024，out hidden 2048，patch 16，temporal patch 2，spatial merge 2，`deepstack_visual_indexes=[5,11,17]`，decoder deepstack 注入层 `[0,1,2]`；Phase 2 pre-merge 视觉层 `(5,11,17,23)`，CNN size 1024。
- M-RoPE：`config.json` 的 `text_config.rope_parameters` 中 `mrope_section=[24,20,20]`、`mrope_interleaved=true`、`rope_theta=5000000`（M0 再核对）；`decoder.onnx` `position_ids` 为 `[3,B,S]`（temporal,height,width）。
- KV 每 token（FP16）：`28 × 2(K,V) × 8 heads × 128 × 2 bytes = 114688 bytes ≈ 112 KiB/token`；4k 上下文约 448 MiB。

### 12.3 图像/上下文/生成默认值

- `min_pixels=16384`、`max_pixels=2073600`（官方 engine 默认）；`processor_config` 的 65536/16777216 不作为默认。
- resize factor = `patch_size * merge_size = 16 * 2 = 32`；Pillow resample=3（BICUBIC）；mean/std=0.5；rescale=1/255。
- 最大序列长度 `model_max_length=8192`；请求需满足 `prompt_tokens + image_tokens + max_new_tokens <= 8192`，否则报错。
- 官方 engine 生成默认：`max_new_tokens=4096`、`temperature=0.0`、`top_p=0.95`、`top_k=50`、`repetition_penalty=1.05`、`stop=["<|im_end|>"]`。
- M-RoPE：text 组三轴 `arange(len)+current_pos`，`current_pos+=len`；image 组（单图 T=1）T=`current_pos`，H=`current_pos+arange(H/2)`，W=`current_pos+arange(W/2)`，`current_pos += max(H,W)/2`；`delta = max(position_ids)+1 - S_valid`；decode 三轴 `pos = 位置索引 + delta`（单样本 `past_seq + delta`，广播成 `[3,B,1]`）。

### 12.4 运行环境与命令提醒

- ORT 1.32.0 CUDA13：`E:\study-place\Davidche\2026\raven\lib\onnxruntime-win-x64-gpu_cuda13-1.32.0\lib\onnxruntime.dll`；通过 `RAVEN_ORT_LIB_PATH` 指定（顶层 `lib/onnxruntime.dll` 仍是 1.30.0）。
- 模型根：`RAVEN_MODELS_DIR` / `models` 链接；VLM 测试计划使用 `RAVEN_VLM_MODEL_DIR`；CI workflow `ORT_VERSION=1.32.0`。
- Python 参考环境（仅导出/M0 对拍用）：`/e/unsloth/studio/unsloth_studio/Scripts/python.exe`（Python 3.11.9，已有 torch/transformers 5.5.4/tokenizers/gguf，缺 onnx/onnxruntime/optimum/onnxscript/onnxconverter_common，需独立 venv 安装并锁版本）。
- WeVisOne 官方探测临时目录已在设计修订完成后清理（不依赖临时文件；后续 M0 从官方仓库/模型重新获取并做哈希记录）；参考文章链接在本环境不可访问。

### 12.5 事实源清单

- 官方模型/代码：`tencent/WeVisOne-VL-2B`（`config.json`、`tokenizer.json`、`processor_config.json`、`tokenizer_config.json`、`generation_config.json`）；`Tencent/WeVisOne-VL`（`wevisone_vl/engine.py`、`feature_bridge.py`、`decoder.py`、`prompts.py`、`config.py`、`mask_decoder.py`、`evaluation/utils/prompt_builder.py`、`parser.py`）。
- Transformers 5.5.4：`transformers/models/qwen3_vl/modeling_qwen3_vl.py`（`get_vision_position_ids`、`get_rope_index`、`compute_3d_position_ids`、`Qwen3VLTextModel.forward`、`_deepstack_process`）、`processing_qwen3_vl.py`、`models/qwen2_vl/image_processing_qwen2_vl.py`（smart_resize / Qwen2VLImageProcessor）。
- 仓库：`ort/`、`vision/onnx.go`、`vision/manifest`、`vision/tokenizer`、`vision/depth_anything3`、`vision/yolo26`、`vision/predictor.go`、`doc/project_design.md`、`AGENTS.md`。

---

**评审请求确认项**：先确认 §10 决策（尤其模型范围、A/B 图方案、tokenizer 依赖、验收阈值）与 §7 M0 退出条件；M0 产出报告后再启动 M1–M3。
