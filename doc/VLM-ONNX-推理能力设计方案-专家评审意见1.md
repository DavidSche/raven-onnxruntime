# **VLM ONNX 推理能力设计方案——专家评审意见**

总体方向认可

有条件通过

设计阶段，暂不实施

我从 **模型架构、ONNX 导出、ORT 推理运行时、纯 Go 实现、推理精度、性能、工程可维护性及后续扩展** 八个方面进行评审。

## **一、总体评价**

这份设计文档整体质量较高，已经不是简单的 ONNX 模型接入方案，而是在设计一个独立的 VLM 推理运行时。

尤其值得肯定的是以下几个决策：

1. **VLM 与现有 Detection Predictor 分离。** 不强行把图文生成、结构化输出塞进 `vision.Predictor`，符合接口职责分离原则。
    
2. **纯 Go 运行时。** Tokenizer、图片预处理、M-RoPE、采样、KV Cache 均由 Go 实现，保持 raven-onnxruntime 的 purego、零 CGO 技术路线。
    
3. **没有直接套用社区 ONNX。** 已经发现社区 Qwen3-VL ONNX 缺失 deepstack 特征注入，这个判断非常重要。
    
4. **采用官方 safetensors 作为导出源。** 避免 GGUF 二次转换带来的精度和结构信息损失。
    
5. **模型 manifest 驱动。** 将模型架构差异从运行时代码中抽离，便于后续扩展。
    
6. **重视端到端精度，而不仅是 ONNX 图能否运行。** 特别是 WeVisOne 的坐标 token、`<OBJ>` 和检测指标。
    
7. **ORT 增量扩展原则。** 没有为了 VLM 一次性引入复杂的 IoBinding 和大量全局状态。
    

我的总体判断：

**技术方向正确，架构边界合理，工程思路成熟，但当前版本还存在几个需要在实施前解决的关键问题。**

其中有些不是文档细节，而是会直接影响最终能否实现、推理是否正确、以及是否能够达到预期性能的架构问题。

我建议不要直接批准 M1～M3 全面实施，而是先完成下面的 P0 设计修订和 M0 技术可行性验证。

## **二、最重要的评审结论**

## **问题优先级**

**P0：必须解决**

阻塞实施

1. Decoder 的 KV Cache 与动态序列长度设计。
    
2. DeepStack 特征在文本序列中的位置映射。
    
3. M-RoPE Prefill/Decode 位置计算。
    
4. WeVisOne `<OBJ>` hidden state 的采集时机。
    
5. 纯 Go Tokenizer 与模型官方实现的一致性。
    
    **P1：建议修订**
    
    重要
    
6. ONNX 图拆分及 Session 执行效率。
    
7. CPU/GPU EP 和量化策略。
    
8. 内存管理、并发与模型生命周期。
    
9. 精度及性能验收指标。
    
    **P2：后续优化**
    
    非阻塞
    
10. IoBinding、KV Buffer 复用。
    
11. 多图、多轮对话。
    
12. Mask Decoder、分割与 Matting。
    
13. 动态 Batch。
    

下面逐项说明。

## **三、P0：需要优先解决的架构问题**

### **3.1 Decoder KV Cache 设计：当前方案存在潜在的性能和图兼容性风险**

**对应文档：4.2、5.1**

当前设计：

- Prefill：`past_seq=0`
    
- Decode：每轮将上一轮 `present_key_values` 作为下一轮 `past_key_values`
    
- 输出完整的 `present_key_values`
    
- 每轮释放旧 KV
    

逻辑上是成立的，但有一个非常重要的问题：

**每次 Decode 都重新输出完整 KV Cache，意味着每生成一个 token，就可能复制整个历史 KV。**

假设 WeVisOne-2B：

- 28 层
    
- 8 个 KV Heads
    
- Head Dim 128
    
- FP16
    
- Batch 1
    

KV Cache 每个 token 的理论存储量：

\[ 28\times2\times8\times128\times2 =114688\ bytes \]

即约 112 KiB/token。

K 和 V 各一份，尚未计算对齐及运行时额外开销。

|序列长度|KV Cache 大小|
|---|---|
|1,000|约 109 MiB|
|2,000|约 219 MiB|
|4,000|约 438 MiB|

如果每轮 Decode 都重新生成完整 KV，那么生成 500 个 token 时，会产生大量重复内存读写。

此外，ONNX 图中的动态维度、空 KV 输入和 KV 输出拼接必须实际验证，不能只根据静态 Tensor Shape 判断可行。

**建议修改：**

Phase 1 可以保留当前完整 KV 输出方案，但必须把它定义为正确性优先的初始实现，而不是最终性能架构。

增加三个验收要求：

1. 测量每 token 的 KV 分配和复制量。
    
2. 分别测试 512、1024、2048、4096 序列长度。
    
3. 记录 Decode 延迟随历史序列长度的变化。
    

另外，建议在 M0 明确验证 ORT 1.32 对动态 KV Shape、零长度输入及动态输出的支持情况。

Phase 2 再根据 profiling 评估 KV Buffer 复用和 IoBinding。

P0

**这里建议补充一个关键设计：KV Cache 的逻辑长度与物理容量分离。**

否则后续想实现预分配 KV Buffer，会受到现有接口设计限制。

### **3.2 DeepStack 特征映射：dense 方案方向正确，但需要明确索引契约**

**对应文档：4.2、5.1**

当前设计将三个 DeepStack 特征扩展为：

```
deepstack_0 [B, S, hidden]
deepstack_1 [B, S, hidden]
deepstack_2 [B, S, hidden]
```

非视觉 token 位置补零。

我认可这种设计。

它比在 Go 侧实现复杂的 Scatter/Gather 更容易保证正确性，也有利于后续 ORT 图的稳定性。

但目前缺少一个关键定义：

**视觉特征在最终文本序列中的位置，必须与官方 Qwen3-VL 的视觉 token 展开及特征注入位置完全一致。**

建议增加明确的中间数据结构：

```
type VisualTokenSpan struct {
    Start       int
    End         int
    GridT       int
    GridH       int
    GridW       int
    TokenCount  int
}
```

并要求：

- `image_features` 数量与 image token 展开数量一致。
    
- 三层 deepstack 特征数量与 image token 数量一致。
    
- DeepStack 注入位置与官方 PyTorch 实现逐位置一致。
    
- 文本 token 位置必须全部为零。
    
- Prefill 与 Decode 的 DeepStack 输入行为分别验证。
    

尤其需要注意：不能仅验证 Tensor Shape 相同，还必须验证每个视觉 token 的特征对应关系。

### **3.3 M-RoPE：需要进一步明确 Decode 的位置计算**

**对应文档：5.1**

文档提出：

```
mrope_position_delta = max(position_ids)+1 - S
```

然后 Decode 阶段根据 delta 递增。

这个方向可以作为实现参考，但需要注意 Qwen3-VL 的 M-RoPE 并不是简单的三维坐标自增。

图像部分的 T/H/W 位置计算、文本部分的位置延续、生成阶段的位置偏移，需要严格复现 Hugging Face 的 `get_rope_index` 和模型实际 Decode 逻辑。

建议：

1. 不要独立推导一个简化版 M-RoPE。
    
2. 以官方 Transformers 实现作为唯一参考。
    
3. 将 Prefill 和 Decode 分开建立 golden fixture。
    
4. 覆盖不同分辨率、不同宽高比及不同视觉 token 数。
    
5. 验证连续生成多个 token 时的 position_ids，而不是只验证第一个 Decode token。
    

这里我建议把 M-RoPE 测试提升为 P0 门禁。

### **3.4** `<OBJ>` **hidden state：当前设计的描述不够准确**

**对应文档：5.1 第 200 行**

原文：

> 若当前喂入/生成的 token 是 `<OBJ>`，保存其最终隐藏态。

这里容易产生实现错误。

自回归模型的 logits 是由当前输入序列最后一个位置的 hidden state 计算得到的。

如果模型在某一步预测出 `<OBJ>`，此时得到的是预测 `<OBJ>` 之前那个位置的 hidden state，而不是 `<OBJ>` 自身的 hidden state。

必须将 `<OBJ>` 作为下一轮输入 token，再从对应位置取得 hidden state。

建议明确：

- 预测 `<OBJ>` 的 Decode Step 不采集其 hidden state。
    
- 将 `<OBJ>` 送入下一轮 Decoder。
    
- 从该轮 `hidden_last` 获取 `<OBJ>` 对应的 hidden state。
    
- 明确 hidden state 所处的层及是否经过最终 LayerNorm。
    
- 与官方 WeVisOne mask decoder 所要求的输入特征进行对照。
    

还有一个需要进一步核验的地方：`mask_decoder.pt` 是否只需要这一处 hidden state，还是需要其他 pre-merger ViT 特征。文档目前已经注意到 pre-merging 特征问题，但建议在 Phase 2 前取得官方实现的完整数据依赖证据。

**结论：Phase 1 不实现 Mask Decoder 是正确的，但** `<OBJ>` **采集接口应保留准确的语义。**

### **3.5 Tokenizer：建议改变实现策略，避免手写实现成为长期维护负担**

**对应文档：3.1、5.1**

这是我认为当前方案中容易被低估的工程工作。

Qwen3-VL Tokenizer 不只是普通 BPE：

- Added Tokens。
    
- 特殊 Token 匹配。
    
- ByteLevel 编解码。
    
- 预分词正则表达式。
    
- Unicode 字符处理。
    
- Token ID 与模型词表严格对应。
    

文档提出 NFC 归一化，但这里需要特别修正：

**不能因为中文文本处理需要，就默认执行 NFC。必须严格遵循官方** `tokenizer.json` **中实际定义的 Normalizer。**

如果官方没有配置 NFC，Go 侧擅自增加 NFC，可能导致部分输入产生不同 Token ID。

我的建议：

|实现方案|评价|
|---|---|
|手写完整 Tokenizer|不推荐，维护成本高|
|手写 splitter + BPE|可行，但需要较多测试|
|regexp2 + x/text|可以作为过渡方案|
|严格实现 HF Tokenizers JSON 契约|最推荐|

建议把 tokenizer 实现分成两个独立部分：

1. JSON 配置解析和 tokenizer 规则执行。
    
2. BPE、AddedToken、ByteLevel 等基础算法。
    

同时建立一套 Python Tokenizers Golden 测试集，覆盖：

- 中文、英文、混合语言。
    
- Emoji、特殊 Unicode。
    
- 前后空格和换行。
    
- `<OBJ>`、`<box>`、`<point>`。
    
- `<0>`～`<1000>` 全部坐标 Token。
    
- 特殊 Token 与普通文本相邻。
    
- 长文本和边界输入。
    

验收不能仅比较最终解码文本，必须比较完整 Token ID 序列。

**我的倾向：允许引入少量纯 Go 依赖，不必为了零依赖而牺牲正确性。**

## **四、P1：ONNX 导出和运行时架构改进**

### **4.1 三个 ONNX 子图的设计基本合理，但建议重新审视图边界**

目前方案采用：

**vision.onnx**

图片编码 + Merger + DeepStack

**embed****_****tokens.onnx**

文本 Embedding + 视觉特征替换

**decoder.onnx**

Transformer + M-RoPE + DeepStack 注入 + KV Cache + LM Head

**Go Sampler**

Greedy / Top-K / Top-P / Stop 条件

整体思路合理，但需要明确一个问题：

`embed_tokens.onnx` 是否应该独立成为第三个 Session？

从职责划分来看，它是合理的，但实际执行中，Decode 每生成一个 Token 都要调用一次 embedding Session，再调用 decoder Session。

这会带来额外的 Session 调度、Tensor 创建和数据传递开销。

建议 M0 阶段比较两种实现：

- A：保留三个独立 ONNX 图。
    
- B：将 Embedding 集成到 Decoder 内部，Go 只传 `input_ids`，视觉 embedding 仍通过独立输入传入。
    

我更倾向于：

**Phase 1 保留三个图作为默认设计，但导出器应允许调整图边界。**

这样不会把模型导出策略与 Go 运行时永久绑定。

另外，需要明确 decoder 图内部是否包含：

- 最终 LayerNorm。
    
- LM Head。
    
- Logits 的最后位置切片。
    
- DeepStack 对应层的特征注入。
    
- M-RoPE 的具体实现。
    

这些都必须进入图契约，不能仅靠 manifest 中的 Shape 描述。

### **4.2 建议增加 ONNX 导出一致性门禁**

当前文档强调了 PyTorch 与 ONNX 的 Golden 对比，我建议进一步细化为五级验证：

|层级|验证内容|目的|
|---|---|---|
|L1|Vision Encoder 中间层|视觉计算正确|
|L2|Image Features + DeepStack|视觉特征正确|
|L3|Embedding + Decoder Hidden|文本与视觉融合正确|
|L4|Logits|模型输出正确|
|L5|最终生成结果|完整推理正确|

其中 L3 很重要。

仅仅验证 logits 接近，并不能快速定位是视觉特征注入、M-RoPE 还是 Decoder 内部产生了误差。

建议导出脚本自动生成一份 JSON 验证报告，包含：

- Tensor Shape。
    
- Dtype。
    
- 最大绝对误差。
    
- 平均绝对误差。
    
- Cosine Similarity。
    
- Top-K Logits 匹配情况。
    
- Golden Token 匹配率。
    

每次修改导出器都生成新的报告，保留导出版本和模型来源。

### **4.3 量化方案：FP32 / FP16 / INT4 的划分需要调整**

目前方案：

- FP32：黄金对照。
    
- FP16：CUDA 生产首选。
    
- INT4：CPU 回退、12GB GPU 上的 4B。
    

基本方向正确，但 INT4 不应直接定义为 CPU 回退的首选。

原因：

1. CPU 上 FP16 算子不一定有高效实现。
    
2. INT4 虽然权重体积小，但需要反量化和矩阵运算支持。
    
3. ORT CPU EP 对 `MatMulNBits` 的性能取决于具体硬件及算子实现。
    
4. CUDA EP 是否支持相应 INT4 路径，必须单独验证。
    

建议调整为：

|变体|主要用途|建议|
|---|---|---|
|FP32|导出正确性验证|保留|
|FP16|GPU 基准与生产|优先|
|INT8|CPU/GPU 量化候选|增加评估|
|INT4|显存受限场景|单独验证|

另外，量化范围不应只比较模型总体 F1。

WeVisOne 应增加以下指标：

- `<OBJ>` 预测准确率。
    
- 坐标 Token 匹配率。
    
- Bounding Box IoU。
    
- 空预测率。
    
- 小目标召回率。
    
- 不同目标数量下的检测表现。
    

**特别提醒：INT4 的模型体积减少，不代表推理延迟一定降低。** 必须实测。

### **4.4 ORT 的内存管理需要进一步完善**

目前已经考虑 `ort.Value` 显式销毁，这很好。

但建议增加以下设计：

1. `Engine.Destroy()` 必须幂等。
    
2. Destroy 与 Generate 并发时必须有明确行为。
    
3. `NewEngine()` 中途失败时释放已创建 Session。
    
4. 所有 Tensor 的生命周期必须明确归属。
    
5. 错误返回时也必须释放临时 Tensor。
    
6. Decode 循环应避免大量小对象重复分配。
    

建议定义：

```
type Engine interface {
    Generate(
        img image.Image,
        req Request,
    ) (*GenerationResult, error)

    Destroy() error
}
```

这里我建议将原来的 `Destroy()` 改成 `Destroy() error`，以便上层能够感知资源释放失败。

另外，建议增加：

```
type GenerationResult struct {
    Text         string
    TokenIDs     []int
    FinishReason string
    Usage        Usage
}
```

其中 Usage 可以记录：

- Prompt Tokens。
    
- Generated Tokens。
    
- Image Tokens。
    
- Prefill Duration。
    
- Decode Duration。
    

这对后续 Raven 的模型评测、性能分析和模型对比非常有价值。

## **五、接口和产品化设计建议**

### **5.1 不建议让 WeVisOne 完全依赖 Qwen3-VL 包**

目前：

```
vision/wevisone
    └── vision/qwen3vl
          └── vision/vlm
```

这种依赖关系有一定合理性，但需要注意：

**WeVisOne 虽然基于 Qwen3-VL 架构微调，但它是独立的模型产品，不应该让 WeVisOne 的实现细节污染 Qwen3-VL 通用运行时。**

我建议将依赖方向明确为：

```
vision/wevisone ─────┐
                    ├── vision/vlm
vision/qwen3vl ─────┘
                         │
                         └── ort
```

其中：

- `vision/vlm`：通用 VLM Runtime。
    
- `vision/qwen3vl`：Qwen3-VL 模型配置和包装。
    
- `vision/wevisone`：WeVisOne 任务模板、解析器及专属能力。
    

WeVisOne 可以复用 Qwen3-VL 的配置和模型实现，但不应反向依赖 `vision/qwen3vl` 的具体业务接口。

这样未来接入其他 Qwen3-VL 微调模型时，不需要修改 WeVisOne。

### **5.2 建议将通用生成接口与模型专属任务接口区分**

目前：

```
type Generator interface {
    Generate(img image.Image, req Request) (*GenerationResult, error)
    Destroy()
}
```

这个接口过于简化，后续可能出现参数不断扩展的问题。

建议 Phase 1 至少明确：

```
type Request struct {
    Prompt       string
    MaxNewTokens int
    Temperature  float32
    TopK         int
    TopP         float32
    Seed         int64
}

type GenerationResult struct {
    Text         string
    TokenIDs     []int
    FinishReason string
}
```

模型专属任务通过 WeVisOne 包装：

```
type Task string

const (
    TaskDetection Task = "detection"
    TaskReferring Task = "referring"
    TaskPoint     Task = "point"
    TaskCount     Task = "count"
    TaskOCR       Task = "ocr"
)
```

业务调用：

```
result, err := engine.Detect(img)
```

或：

```
result, err := engine.Generate(img, req)
```

两者职责清晰：

- 通用 VLM：图文生成。
    
- WeVisOne：视觉任务化调用和结构化结果解析。
    

另外，建议考虑 Context 取消机制。VLM 推理时间较长，业务调用方应能取消尚未完成的推理任务。

### **5.3 Qwen3-VL-4B 的范围建议先收窄**

我赞同 Phase 1 将 WeVisOne 作为主要验证对象，Qwen3-VL-4B 先提供通用图文生成。

不建议同时要求 4B 完成结构化检测、指代、计数、OCR 等全部能力。

否则会显著扩大：

- Golden 测试集。
    
- Prompt 验证。
    
- 量化验证。
    
- 模型精度验收。
    
- 运行时适配工作量。
    

建议先证明：

1. 同一个 Runtime 能加载两个不同参数规模的模型。
    
2. 两个模型的 tokenizer、manifest 和视觉配置能够独立适配。
    
3. 两个模型均可完成图文生成。
    
4. WeVisOne 能完成目标任务的结构化解析。
    

之后再考虑把 Qwen3-VL-4B 加入检测任务评测。

## **六、验证体系：建议提高精度验收标准的可操作性**

当前设计的验收标准：

- FP32 greedy token 完全一致。
    
- FP16/INT4 报告匹配率。
    
- F1 回退小于 1pt。
    
- 空预测率漂移小于 1pt。
    

我认为方向正确，但还需要补充。

### **6.1 FP32 Token 完全一致不应作为唯一的数值验收标准**

浮点计算顺序、算子融合和不同 EP 可能造成细微误差。

即使输出 logits 的数值非常接近，也可能因为两个候选 Token 的 logits 原本非常接近而发生 Top-1 翻转。

因此建议分开：

|验收对象|建议标准|
|---|---|
|Tokenizer|Token ID 100% 一致|
|Image Processor|与 Python Golden 在约定数值容差内一致|
|M-RoPE|Position IDs 100% 一致|
|FP32 中间 Tensor|误差阈值 + Cosine Similarity|
|FP32 Logits|最大误差、平均误差、Top-K 一致率|
|FP32 生成结果|Greedy Token 完全一致作为目标；数值临界样本单独分析|
|FP16/INT4|端到端精度与任务指标验收|

### **6.2 现有 val602 数据集不够支撑所有场景的结论**

当前 val602：

- 602 张图。
    
- 1264 persons。
    
- 42 empty。
    

这是一个很好的基础测试集，但对于 VLM 来说还应补充：

- 多人密集场景。
    
- 单人和小目标场景。
    
- 遮挡场景。
    
- 不同光照场景。
    
- 无目标场景。
    
- 不同宽高比。
    
- 极端分辨率。
    
- 中文 OCR。
    
- 复杂指代和计数。
    

建议将评测分成两个独立数据集：

**A. Detection Benchmark**

复用 val602，主要验证 WeVisOne 的检测能力。

**B. VLM Capability Benchmark**

增加 OCR、指代、计数、通用图文问答等任务。

这样不会因为检测任务表现好，就误以为 VLM 的通用能力也已经得到验证。

### **6.3 增加性能验收的分项门槛**

建议除了当前的 p50/p95，还要增加：

|指标|目的|
|---|---|
|Model Load Time|模型加载效率|
|First Token Latency|首 Token 延迟|
|Prefill Throughput|Prompt 处理能力|
|Decode Tokens/s|生成速度|
|Peak RAM|系统内存|
|Peak VRAM|显存|
|CPU Utilization|CPU 负载|
|GPU Utilization|GPU 利用率|
|100 次循环资源稳定性|资源泄漏检测|

特别是 VLM，建议将 First Token Latency 与 Decode Tokens/s 分开。

两者反映的是不同瓶颈。

此外，348ms 的 llama.cpp p50 只能作为同一图片、同一 prompt、同一生成配置下的参考值，不能直接当成 ONNX 的强制验收门槛。

## **七、里程碑和工程实施顺序**

当前 M0～M4 的划分合理，但我认为工作量估计偏乐观。

特别是自定义 WeVisOne ONNX 导出，涉及：

- Vision Tower。
    
- DeepStack。
    
- 自定义词表。
    
- 非绑定 Embedding。
    
- Decoder。
    
- KV Cache。
    
- 动态 Shape。
    
- 多种精度。
    

这不是简单的 `torch.onnx.export()` 工作。

建议重新组织里程碑：

|阶段|核心工作|退出条件|
|---|---|---|
|M0|环境、官方权重、Toy 图、导出可行性|证明关键图能够导出并被 ORT 加载|
|M1|WeVisOne FP32 三子图导出|PyTorch 与 ORT 中间结果对齐|
|M2|Go Tokenizer、Processor、M-RoPE|Golden 全部通过|
|M3|Go Runtime、KV Cache、Decoder|WeVisOne FP32 端到端运行|
|M4|FP16/INT4、性能、精度|完成基准报告及验收|
|M5|Qwen3-VL-4B、进一步优化|第二个模型完成适配|

这样有一个好处：

**先证明最难的模型导出问题，再投入完整 Go Runtime 开发。**

否则容易出现前面几天已经完成 Tokenizer、Processor、Runtime 框架，最后发现 Decoder 图无法按预期导出，导致大量返工。

我建议将 M0 的首要任务从「导出真实 FP32 子图」进一步明确为：

1. Vision 图能否完整保留 DeepStack。
    
2. Decoder 能否同时支持 Prefill 和 Decode。
    
3. KV Cache 是否可以使用动态序列维度。
    
4. ORT CPU EP 是否能完整运行。
    
5. 输出 logits 是否与 PyTorch 参考结果一致。
    

这五项才是整个项目的真正技术风险。

## **八、对文档第 8 节七项决策的逐项建议**

这是我建议你作为项目负责人最终确认的口径。

|决策|我的建议|结论|
|---|---|---|
|1. Phase 1 范围|WeVisOne-2B 检测、点、OCR、计数；Qwen3-VL-4B 通用图文生成；Mask Decoder 留 Phase 2|同意|
|2. 权重与分发|仓库只保存代码、导出脚本、Manifest Schema、Toy/G​​olden Fixture；模型权重外置|同意|
|3. GPU 前置条件|先完成 CPU 功能验证；另行安排 CUDA/ORT 兼容环境，GPU 性能验收不得省略|有条件同意|
|4. Tokenizer|优先纯 Go，允许引入少量成熟依赖；不强求手写所有正则实现|修改|
|5. 精度验收|增加中间 Tensor、Logits、任务指标三级验证|修改|
|6. Qwen3-VL-4B|先做通用图文生成，不扩展为检测模型|同意|
|7. 知乎文章|如果文章包含特定技术要求，补充正文后再评估|暂不阻塞|

其中第 2 项还建议增加一个细节：模型下载、导出和分发都要记录权重来源、Revision、文件 Hash、导出器版本和量化配置，保证模型 artifact 可追溯。

## **九、我认为还应增加的三个设计内容**

### **9.1 增加模型兼容性与能力声明**

目前 manifest 主要描述模型结构和运行参数。

建议增加能力声明，例如：

```
{
  "capabilities": {
    "image_input": true,
    "text_generation": true,
    "object_detection": true,
    "point_prediction": true,
    "ocr": true,
    "counting": true,
    "segmentation": false,
    "video_input": false
  }
}
```

注意：能力声明不能仅由模型架构推断，应由对应模型的验证结果决定。

这样上层业务可以根据模型能力选择推理引擎，而不需要硬编码模型名称。

### **9.2 增加 Runtime 与 Artifact 的版本兼容机制**

建议 Manifest 明确：

- Schema Version。
    
- Runtime API Version。
    
- Minimum ORT Version。
    
- Exporter Version。
    
- Model Revision。
    
- Graph Contract Version。
    

避免未来导出器升级后，旧模型 artifact 被新 Runtime 错误加载。

尤其是 raven-onnxruntime，需要保证已有 Detection 模型不受 VLM 新增能力影响。

### **9.3 增加硬件能力探测和 EP 选择机制**

目前设计提到了 `RequireGPU/AllowCPUFallback`，我建议进一步明确。

不能只判断是否存在 CUDA Provider，还要判断 CUDA Provider 是否真正成功初始化，以及模型所需算子是否能在目标 EP 上运行。

建议支持：

```
type ExecutionPolicy int

const (
    ExecutionAuto ExecutionPolicy = iota
    ExecutionRequireGPU
    ExecutionCPUOnly
)
```

并在 Engine 初始化时返回明确的执行环境信息：

- 实际使用的 Execution Provider。
    
- ORT 版本。
    
- 模型精度。
    
- CUDA 初始化状态。
    
- CPU 回退原因。
    

**禁止 GPU 请求静默回退 CPU 并仍然报告 GPU 推理成功。**

这对后续 Raven 的模型性能评测尤其重要。

## **十、最终评审结论**

**设计评审结果**

有条件通过

**可以保留的核心架构：**

- 独立 `vision/vlm`。
    
- WeVisOne、Qwen3-VL 模型包装层。
    
- 三个 ONNX 子图的初始设计。
    
- 纯 Go Tokenizer、Image Processor、M-RoPE。
    
- 模型 Manifest 驱动。
    
- ORT purego 增量扩展。
    
- PyTorch Golden + 端到端评测。
    

**实施前必须完成：**

1. 修正 Tokenizer 的 Normalizer 一致性要求。
    
2. 明确 DeepStack 的位置映射契约。
    
3. 完善 M-RoPE Decode 位置计算。
    
4. 修正 `<OBJ>` hidden state 采集时机。
    
5. 验证动态 KV Cache 与零长度 Tensor。
    
6. 明确 Decoder 图的内部计算边界。
    
7. 调整 M0～M5 的实施顺序。
    

### **我的一个更重要的建议：不要把这个项目做成单纯的 WeVisOne ONNX 适配工程**

从长期看，raven-onnxruntime 应该具备两种相互独立的视觉推理能力：

|推理体系|主要任务|输出|
|---|---|---|
|Detection Runtime|YOLO、RF-DETR、LTDETR 等|Detection、Boxes、Scores|
|VLM Runtime|WeVisOne、Qwen3-VL 等|文本、结构化视觉结果、坐标、对象引用|

两者可以共享 ORT、Session 管理、模型 Artifact 管理、性能监控等基础设施，但不应该强行统一推理接口。

特别是：

- YOLO 更适合高频、低延迟、确定性目标检测。
    
- VLM 更适合开放式视觉理解、复杂指代、OCR、语义分析及需要语言推理的任务。
    
- VLM 不应该因为具有目标检测能力，就默认取代专用检测模型。
    

这也为 Raven 后续实现 Detection + VLM 组合推理留下了合理空间。

例如：

```
业务请求
   │
   ├── Detection Runtime
   │       └── 快速目标检测
   │
   └── VLM Runtime
           └── 复杂视觉理解与语义分析
```

这比将两者统一包装成一个 Predictor 更有长期价值。

**最终建议：保留当前设计的总体方向，但先完成 P0 修订，再批准 M0。M0 成功证明真实模型的 ONNX 导出、DeepStack、Decoder 和 KV Cache 可行后，再全面投入 Go Runtime 开发。**

这样能够最大限度降低 raven-onnxruntime 后续的架构返工风险。

粘贴的文本 (1).txt

下一步建议先让开发团队根据这次评审形成一份 **VLM ONNX 推理能力设计方案 v2 修订清单**，逐条标记接受、调整或暂缓，不要直接开始编码。