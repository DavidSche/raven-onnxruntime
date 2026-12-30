# M2 实施报告（Go 前端：tokenizer / imageproc / M-RoPE / prompt / parse）

- 日期：2026-12-23
- 基线提交：`git_head = 1aecd455a73625dccdafd29349e153011c651c19`（工作树为 dirty：本轮之前已存在与 VLM 无关的未提交改动；本报告只记录 M2 相关文件与证据）
- 机器工具链：`go1.26.2 windows/amd64`，`go.mod` 声明 `go 1.24.4`；Go 前端验证使用 `CGO_ENABLED=0`
- 设计依据：`doc/vlm_inference_design.md` §3、§5、§6、§7 M2；M1 交付基线：`models/vlm/wevisone-vl-2b-onnx/` 与 `tools/vlm_m0|m1/fixtures/`

## 1. 结论

**M2（纯 Go 前端层）通过。** `vision/vlm` 根契约、`vision/vlm/tokenizer`、`vision/vlm/imageproc`、`vision/vlm/mrope`、`vision/wevisone`（prompt / chat template / parse / clean）均已落地并通过纯 Go 测试；`go test -count=1` 下 5 个包全绿（顶层 38 个测试、含 168 个子测试 PASS），`go vet` 通过，无新增 CGO / `#cgo`，模型缺失时相关真实模型测试按 `t.Skip` 跳过而纯 Go fixture 测试仍全绿。

本轮**未实现**（属于下一阶段 M3 或 Phase 2/M6）：ORT binding 扩展、strict EP session、三图调度 runtime、FP16 typed read、KV 动态缓存、sampling/generation loop、真实模型 CUDA/CPU E2E、WeVisOne Engine/Task 包装器、mask decoder。`vision/qwen3vl` 通用文本生成接口也保持未动，但根包 `Generator` / `Request` / `GenerationResult` 契约已为两者共享而设计。

## 2. 交付物

### 2.1 新增/修改源码

| 路径 | 说明 |
|---|---|
| `vision/vlm/vlm.go` | 模型无关公共契约：`ExecutionPolicy`、`Request`、`FinishReason`、`Usage`、`ObjectHidden`、`GenerationResult`、`ExecutionInfo`、`Generator`、`ContextLimitError`、`CheckContextLimit`、`ErrEngineDestroyed` |
| `vision/vlm/vlm_test.go` | context limit 边界/超限/非法输入、错误字符串、枚举值测试 |
| `vision/vlm/tokenizer/tokenizer.go` | JSON 驱动 tokenizer：官方 `tokenizer.json` 严格校验（NFC、Split regex、ByteLevel、BPE、added token trie、special flags），不支持的组件 load 阶段报错；`Encode/Normalize/Token/IsSpecial/TokenID/VocabSize/AddedTokenCount` |
| `vision/vlm/tokenizer/decode.go` | `Decode(ids, skipSpecialTokens)`；ByteLevel 字节还原与 Rust `tokenizers 0.22.2` 一致的 lossy UTF-8 替换（U+FFFD）；不误删 `<OBJ>`/`<box>` 等非 special added tokens |
| `vision/vlm/tokenizer/expand.go` | `ExpandImageTokens`：placeholder 数量与每个图像 token 数严格匹配，生成 `InputIDs/MMTokenTypeIDs/ImageSpans/PromptTokens/TextPromptTokens/ImageTokens` |
| `vision/vlm/tokenizer/tokenizer_test.go` | 最小合成 tokenizer、legacy string merges、28 个不支持配置拒绝用例、lossy decode、expand 错误、真实 artifact golden/fuzz parity、commit fixture golden、坐标/特殊 token |
| `vision/vlm/tokenizer/testdata/{tokenizer.json,golden.json}` | 提交进仓库的小型 fixture tokenizer（NFC + Split regex + ByteLevel + BPE merges + 4 个 added token）与由官方 `tokenizers` 生成的小型 golden；纯 Go CI 不依赖 11.6 MB artifact |
| `vision/vlm/imageproc/config.go` | `DefaultConfig()`（官方 engine 默认 `min_pixels=16384/max_pixels=2073600`、factor 32、patch 16、temporal 2、merge 2），配置校验 |
| `vision/vlm/imageproc/rgb.go` | `ToRGB`：NRGBA 丢 alpha 保留 RGB（与 Pillow `convert("RGB")` 一致）；预乘 RGBA 在 alpha=0 为黑、半透明解预乘；支持 Gray/YCbCr/SubImage |
| `vision/vlm/imageproc/resize.go` | Pillow `Resampling.BICUBIC` 数值兼容的 separable bicubic（22-bit 定点系数、舍入、边界 clamp；未使用 `x/image/draw` CatmullRom） |
| `vision/vlm/imageproc/process.go` | `SmartResize`（banker's rounding、>=200 aspect ratio 报错、min/max pixels 分支）与 `Process`（RGB → smart_resize → bicubic → f32 `(x-127.5)/127.5` → merge block patch 排列 → pixel_values / grid / visual tokens） |
| `vision/vlm/imageproc/cnn.go` | Phase-2 预置：`ProcessCNN(img, size)` 原始 RGB 直接各向异性 BICUBIC resize 到 1024×1024，float32 CHW /255.0（与官方 `assert_cnn_rgb` 的 M0 contract 对齐；与 Qwen smart-resize 明确分开） |
| `vision/vlm/imageproc/imageproc_test.go` | M1 全部 case pixel SHA 对拍、Pillow resize golden、smart_resize golden、CNN golden 与 M0 官方 contract SHA、边界图像/配置/错误/子图/YCbCr 测试 |
| `vision/vlm/mrope/mrope.go` | 严格 `[3,B,S]` M-RoPE（`Compute` / `DecodePositions`），支持 prefill 视觉 span、attention_mask padding、decode delta 广播；错误显式拒绝视频/非法 grid/未消费 grid/负 prefill |
| `vision/vlm/mrope/mrope_test.go` | HF/M1 golden（`position_ids` + `rope_delta`）、合成 case、batch/padding、错误输入 |
| `vision/wevisone/prompts.go` | 官方 11 个 task 的 system prompt/任务映射、`PromptOptions`、`BuildPrompt`（复现 Python strip/splitlines/visual_prompt box 归一化）；`TaskCount` 不被接受 |
| `vision/wevisone/chat.go` | 官方 chat template 文本（system/user/image/assistant）、generation/teacher-forced、`EncodeChatPrompt` 与图像 expand 失败显式报错 |
| `vision/wevisone/parse.go` | `ParseSegBoxes`（大小写不敏感 box/OBJ、EOF 截断、最后 4 个数字、0..1000、顺序校验、`<|im_end|>` 截断、Unicode Nd digits）、`CleanResponse`、`FindTokenPositions` |
| `vision/wevisone/wevisone_test.go` | 11 task prompt golden + 16 个边界 case、chat template SHA、generation/teacher golden（112/121 tokens、77 image tokens、`<OBJ>`@117）、parse 10 golden + 8 Unicode/边界、`CleanResponse`、错误测试 |
| `tools/vlm_m2/01_generate_imageproc_golden.py` | Pillow 12.2.0 / transformers 5.12.1 生成 `imageproc_golden.json`（resize 14、smart_resize 14、CNN 7，含 M0 官方 gradient contract SHA `81aa4b36…`） |
| `tools/vlm_m2/02_generate_tokenizer_fixture.py` | 用官方 `tokenizers` 生成 committed fixture `tokenizer.json` 与 `golden.json`（15 encode cases、10 decode cases） |
| `tools/vlm_m2/fixtures/imageproc_golden.json` | 本轮新增 fixture，schema_version=1, fixture_version=`vlm-m2-imageproc-golden-v2` |
| `go.mod` / `go.sum` | 将 `github.com/dlclark/regexp2 v1.11.5` 提为直接依赖（此前已在 go.sum）；`golang.org/x/text`、`golang.org/x/image` 为既有直接依赖 |

### 2.2 文件哈希（SHA-256）

```text
go.mod                                                         6541df4ab03dfd83d155311dd3b2b47ae60f64a8fecbb7931cfa4b64d0c93610
go.sum                                                         750897d980c818e0db0f5860cdd76a3b10c0c3c44dcdc5a19bc6234466280ad1
vision/vlm/vlm.go                                              daa8968be863f80e6eb159a1f19a24238edc3a82f2d1fb681f497dd2e1e0ef99
vision/vlm/vlm_test.go                                         194adeecd65fc42d9914f6c3f476add11beaf2fc3b7e6f19574319a8cc65f7e2
vision/vlm/tokenizer/tokenizer.go                              eb24843fad5b40b575cc8b60d59882573b777bd241cf9d358cd04fc26a8f9fea
vision/vlm/tokenizer/decode.go                                 1e4fa0d04798c14cb8d859d528b98cd785c3f8ef88570b2a15e072afad22bfaf
vision/vlm/tokenizer/expand.go                                 2ead0d5ecf88cf7c09f0d750261597dc259dd80cd96e54f4cebc63d923d12730
vision/vlm/tokenizer/tokenizer_test.go                         c46685c7f9ba5175f4dba03d1916bc515360ca84b944b0affb30e1c78cc346da
vision/vlm/tokenizer/testdata/tokenizer.json                   d36d55575fe48bfe70de3f630f9e7440697a0ccd792d4da1b743fc3c5273e687
vision/vlm/tokenizer/testdata/golden.json                      153b2b33ab66c6c9d89bb5b4eb9d09c47ae006bdd677aeed5885fc148bd0f6c5
vision/vlm/imageproc/config.go                                 5118ad92a0a551f402e26823b419f979b49ae06dbae8a821d78e1635874b3875
vision/vlm/imageproc/rgb.go                                    5095ea00972e4f34432caf51798cc75b3eb5d79b5469c7e9708e703d7ab075bb
vision/vlm/imageproc/resize.go                                 dd8f28905abf8610c92e84dcb1b592ae2d2bbfae77ba15a6ac3da4d49fc822b5
vision/vlm/imageproc/process.go                                4c616c0b6443f8b96d51360a4ba40d8888fbad84b3617cbc557ae55670fdef4d
vision/vlm/imageproc/cnn.go                                    3c8788f585aaf2f33d9a231608ecc101b351960e21161c6f95ac3554c647a0b2
vision/vlm/imageproc/imageproc_test.go                         e0fb3c0c45803278682fe6cb51bca7df4c3e9790004d8f04f3dc64047fda0a48
vision/vlm/mrope/mrope.go                                      a93aef438cb16dfb2b906ae24f457d14dd4d8fca52fefeee491e26911b3cffa2
vision/vlm/mrope/mrope_test.go                                 ab6d0beb96a00a300af0f7acdddc13ceb0e3de78c759fded24d2680cf7a8bf8b
vision/wevisone/prompts.go                                     d41c8477d0023a80e6fe44783ac065504450c8958c911fa58a32122c81914207
vision/wevisone/chat.go                                        be8f947ee3918fb737477601975c35bfeac8219e0e00e73c5fbef40c4758de18
vision/wevisone/parse.go                                       6d57205fc102e3df1bc002ca268ed6304512ac070c4b21993243675848739ed5
vision/wevisone/wevisone_test.go                               febebf57654bd9fc638d9dc208dabbf487581d7e58f94d5e47d987c06d6eb1ba
tools/vlm_m2/01_generate_imageproc_golden.py                   5a1d2e278712b48065239037e912089914fb14c710ec5d63d75a52a0eaf579d0
tools/vlm_m2/02_generate_tokenizer_fixture.py                  c2a0444fc8c771d18f55c8085b5e53653ae7d44bad24232595e20f15289aedb4
tools/vlm_m2/fixtures/imageproc_golden.json                    888a71dd85c13b16229211c0894c36a6a01f9f8dcaf593838227104aaca8d0d6
models/vlm/wevisone-vl-2b-onnx/tokenizer.json                  3bb172429b952469b51c64783f52fa01c26d1b30f1f31a4693e385a43f9cfc5e
models/vlm/wevisone-vl-2b-onnx/manifest.json                   984edc52ed6a1076a5ccaf2ad63a2c53efbe2c32cbfc04a553b9505c3c3bcd5a
tools/vlm_m0/fixtures/tokenizer_golden.json                    b3bfb305b8867bf39f0cab18ce0e6e55e18182b4cc021aaebd231fb546d57cb3
tools/vlm_m0/fixtures/prompt_golden.json                       dc3add2e0ef80c9ffb37b8b1d5f40e52cb8a3dc5164dbb8d8ee9df53f9b3a7d3
tools/vlm_m0/fixtures/mrope_golden.json                        d3344c77ea6d33c68e6f0c82cab3fef4d5a5679f7ab849d365b1e7b8f460fa4b
tools/vlm_m1/fixtures/m1_golden.json                           16dd06cf8b35a63db94f93872d6180fb27b95f97d9bca548b81640efdf6af99a
../_vlm_m0/output/tokenizer_fuzz.json                         db15860c03ab5074d126ee1ab73b5256d26833e96256c066e85d024f0c85fe0d
../_vlm_m0/output/tokenizer_fuzz_parity.json                   8a0a90c9bff380b945e7c669d4fa21eabdfbc2b2b8af3ff36b046078595f2d47
../_vlm_m0/output/official_contract.json                       590322a0cdd618f28404b488c89837398f680ccb6be4050013db7f187966e85d
```

## 3. 关键实现与设计对齐

### 3.1 依赖方向与边界

- `vision/vlm` 根包只保留公共类型/context limit，不依赖 ORT、不依赖模型子包。
- `vision/wevisone` 只依赖 `vision/vlm/tokenizer`（以及后续可依赖 `vision/vlm` 根契约），不依赖 `vision/qwen3vl`；`go list -deps ./vision/wevisone` 中无 `vision/qwen3vl`、无旧 `vision/tokenizer`。
- `vision/vlm/tokenizer` 未复用旧 `vision/tokenizer`（GroundingDINO 占位 cache）。旧包未修改。
- 全部 M2 源码无 `#cgo`；`CGO_ENABLED=0 go test` 通过。

### 3.2 Tokenizer

- `tokenizer.json` 为唯一事实源；load 时校验 version、normalizer（仅 `NFC`）、pre_tokenizer（仅 `Split(regex, Isolated)` + `ByteLevel(add_prefix_space=false,use_regex=false)` 序列）、post_processor（仅 ByteLevel）、decoder（仅 ByteLevel）、BPE 不支持选项（dropout/unk/fuse_unk/byte_fallback/ignore_merges/prefix/suffix）、added token flags/重复/ID 冲突；不支持即返回错误，不静默降级。
- 真实 artifact 校验：vocab 151643、added tokens 1036（8 special）、特殊 token/坐标 token ID 与 M0 pin 一致；`Decode` 与 Rust `tokenizers` 一致，包括逐字节不完整 UTF-8 的 U+FFFD 行为；坐标 token 非 special，`skip_special_tokens` 后仍保留。
- committed fixture（`testdata/`）6.6 KB tokenizer + 6.6 KB golden，覆盖 NFC、Split regex、ByteLevel、BPE merges、added token 前缀重叠；离线 CI 不依赖 11.6 MB 模型 artifact。

### 3.3 Imageproc

- 严格不使用 `x/image/draw` CatmullRom；自实现 Pillow 12.2.0 BICUBIC 定点 separable（22-bit 系数、accumulator 舍入、clip8、单轴不变时短路、identity 返回 deep copy）。
- 与 M1 golden 10 个 case 的 `pixel_values` 比较使用 **float32 little-endian 全字节 SHA-256 完全一致**（即 `max_abs = 0`、`mean_abs = 0`、`cosine = 1.0`），远严于设计阈值 `max_abs ≤ 1e-4 / mean_abs ≤ 1e-5 / cosine ≥ 0.999999`。
- Pillow 14 个 resize case RGB raw SHA 完全一致；smart_resize 14 个 case（含 banker's rounding、ratio=200 边界、min/max 分支、异常）完全一致。
- 真实样本覆盖 M1 固定图集：1:1、宽图、高图、极端长宽比、中文 OCR、多目标、空目标等（M1 golden 10 个 case + Pillow golden 14 个 case）。
- `Process` 使用官方 engine 默认 `min_pixels=16384/max_pixels=2073600`；M1 fixture 的 processor_config 默认（65536/16777216）在测试中用 `fixtureConfigFromM1Processor()` 单独区分，避免混淆两条口径。
- Phase-2 CNN 预处理已预置并通过 7 个 golden（含 M0 官方 320×192 gradient contract SHA `81aa4b361feef89ee82793e759b45a5e5f82d703420dec7ff66570d309d34864`）；明确与 Qwen smart-resize 分离。

### 3.4 M-RoPE

- 严格 `[3,B,S]` 输出（temporal/height/width），不简化通道；视觉 token span 按 text_position + max(H,W)//merge 步进；prefill 冻结 `PositionDeltas`；decode 按 `last_pos + delta + step` 三通道广播。
- 与 `mrope_golden.json` 及 M1 golden case（含 `rope_delta = -132` case）对齐；对 video token type=2、未消费/不足 image_grid、非整除 grid、attention mask 不一致、负 prefill 等显式报错。

### 3.5 Prompt / Chat / Parse

- 11 个 task 名称与官方顺序一致；`BuildPrompt` 对 `detection/referring/point/count_box/count_point/segmentation/matting/ocr/ocr_grounding/visual_prompt/freeform` 全量通过 `prompt_golden.json` golden；边界测试覆盖 list query、`\u2028`/`\r\n`、C0 strip、referring 标点/空 query、count_box 默认、OCR internal whitespace、visual_prompt clamping/空 boxes/width 0 等。
- chat template generation/teacher-forced 文本 SHA 分别匹配 `61e5a9a485dc1535cc5cbe29ad8da8fd7db4ff0d768843a3c2628285855ca477` 与 `fc101c675de71a313d1919ccc55737f4b51d7242ae85b850c098cf0f7c5e47c4`；generation 112 tokens/77 image tokens，teacher 121 tokens、`<OBJ>` 位置 `[117]`；raw 文本含恰好 1 个占位符且 raw IDs 与 `tok.Encode(text)` 完全相等。
- `ParseSegBoxes` 10 个官方 golden 全 match，另有 8 个 Unicode digit/五位数/多行/越界/EOF 边界 case；`CleanResponse`/`FindTokenPositions` 覆盖控制 token；`max_text_len` 通过 `CheckContextLimit` 显式返回 `*ContextLimitError`，不截断（校验 `prompt_tokens + image_tokens + max_new_tokens`，边界精确允许，超 1 报错，负值/零 max_len 显式报错）。

## 4. 验证记录

### 4.1 命令与结果

| 检查 | 命令 | 结果 |
|---|---|---|
| Go 前端全测（正常 artifact present） | `go test -count=1 -v ./vision/vlm ./vision/vlm/tokenizer ./vision/vlm/imageproc ./vision/vlm/mrope ./vision/wevisone` | **PASS**，5 包 ok；38 个顶层测试 + 168 个子测试 PASS |
| 日志 | `../_vlm_m0/output/m2_go_test.log` | RC=0 |
| 纯 Go 离线（无模型 + 无 CGO） | `CGO_ENABLED=0 RAVEN_VLM_MODEL_DIR=Z:/nonexistent go test -count=1 ./vision/vlm/... ./vision/wevisone` | **PASS**；真实模型 tokenizer/chat 测试按 `t.Skip` 跳过，fixture/parse/prompt/imageproc/mrope 仍全跑 |
| gofmt | `gofmt -l vision/vlm vision/wevisone` | 空（全部已格式化） |
| go vet | `go vet ./vision/vlm/... ./vision/wevisone/...` | PASS（无输出） |
| 全 vision 编译 | `go test -run '^$' ./vision/...` | PASS（所有 vision 包可编译；未运行 examples） |
| manifest 包编译 | `go test -count=1 ./vision/manifest` | ok（无测试文件） |
| CGO 自检 | `grep -R "#cgo" -n vision/vlm vision/wevisone` | 无匹配 |
| golangci-lint | `golangci-lint run ./vision/vlm/... ./vision/wevisone/...` | **被仓库既有 `.golangci.yml` 阻塞**：`can't load config: unsupported version of the configuration: ""`（v2.5.0 与现有 v1 配置不兼容，pre-existing；本轮未改 `.golangci.yml`） |

### 4.2 数值/一致性统计

- Tokenizer：
  - 真实 artifact：`VocabSize=151643`、`AddedTokenCount=1036`、special=8；load 时强制校验 artifact SHA-256 `3bb172429b952469b51c64783f52fa01c26d1b30f1f31a4693e385a43f9cfc5e` 与 `tokenizer_golden.json` SHA-256 `b3bfb305b8867bf39f0cab18ce0e6e55e18182b4cc021aaebd231fb546d57cb3`（R13 golden 哈希断言）；`tokenizer_golden.json` 69 cases 全匹配；`tokenizer_fuzz.json` 1500 cases（seed 20261222）全匹配；M0 parity 报告 `added_mismatches=0, case_mismatches=0`。
  - committed fixture：base vocab 262 + 4 added tokens（2 special），15 encode cases + 10 decode cases 全匹配。
- Imageproc：
  - M1 golden 10 cases：`pixel_values` float32 SHA 全部精确相等（max_abs=0.0, mean_abs=0.0, cosine=1.0）；
  - Pillow resize golden 14 cases：RGB raw SHA 全部精确相等；
  - smart_resize golden 14 cases：全部精确一致（含报错 case）；
  - CNN golden 7 cases（含官方 contract gradient）：float32 CHW SHA 全部精确相等。
- M-RoPE：全部 golden + synthetic + batch/padding + error case 通过。
- WeVisOne：11 prompt golden + 16 edges；chat template 2 个 SHA；parse 10 golden + 8 edge；context limit 边界测试通过。

## 5. 未完成 / 风险与说明

1. **M3 runtime 尚未实现**（由设计里程碑明确归属 M3）：`vision/vlm` 目前只有契约类型与 `CheckContextLimit`，没有 `Engine` 实现；下一步必须在 `ort/` 扩展 typed read/FP16、strict EP `SessionOptions`、三 session 调度、KV 动态缓存与生成循环，并运行 toy ONNX + 真实模型 gated E2E。M2 不把未实现的 runtime 计入通过范围。
2. **`golangci-lint`**：仓库根 `.golangci.yml` 是 v1 格式，本机 v2.5.0 无法加载；这是基线已存在的问题，不在 M2 变更范围。CI 门禁可先使用 `gofmt` + `go vet` + 上述测试；若必须启用 lint，需单独做 `.golangci.yml` 迁移（不要在 M2 夹带）。
3. **工作树 dirty**：`git_head` 基线之外存在既有未提交修改（根目录文档、ort、examples、models 等）。本报告对本轮文件逐一记录 SHA-256；建议在进入 M3 前按范围拆分提交，避免把无关改动混入 VLM 提交。
4. **EXIF/解码**：按设计 §5.1.2，`imageproc` 输入是 `image.Image`，由调用方解码/处理 EXIF；`Process` 不读文件路径。PNG/JPEG 走标准库，WebP 可由调用方引入 `golang.org/x/image/webp` 解码后传入（设计未要求 VLM 内置文件解码）。
5. **Phase 2 mask decoder**：`cnn.go` 仅预置官方 1024×1024 CNN RGB 预处理；pre-merge 特征提取、box 归一化、`<OBJ>` hidden 捕获、`mask_decoder` sidecar/ONNX 导出与推理属于 M6，当前不在 M2 交付范围。
6. **Qwen3-VL 通用文本**：本轮到目前只实现 WeVisOne 任务 prompt/parse 与通用 tokenizer/imageproc/mrope；`vision/qwen3vl` 业务包装器将在 M3 runtime 就绪后复用 `vision/vlm` 契约实现，不能反向让 WeVisOne 依赖 Qwen3-VL 业务接口。
7. **版本引用**：设计文档 §5.2/§6 标注的 transformers 版本与本机锁定 venv 版本存在差异；本轮所有 Python golden 均由当前锁定环境生成并记录（Pillow 12.2.0、transformers 5.12.1、tokenizers 0.22.2），M2 Go 实现按实际 artifact/golden 对齐；进入 M3 前保持同一锁定环境，避免版本漂移。

## 6. 下一阶段任务

### M3 — Go Runtime / Engine（下一步主线，按设计 §7 M3）

1. **ORT 绑定与张量类型**（仅 `ort/` 内接触 C 指针/句柄）：
   - 新增 typed read / FP16（ONNX elem type 10，`uint16` 位模式按 IEEE half 转 float32；覆盖 allocator/raw-bit/空张量测试；现有 `GetTensorData` 不支持 elem type 10）。
   - 错误类型化；`Value`/`SessionOptions`/session/`ctx` 显式 `Destroy()`；任何 `ort/` 外的 VLM/WeVisOne API 不暴露 C 指针。
2. **严格 EP SessionOptions**：
   - VLM 不用 `vision.OnnxConfig` 的 fail-open 降级；顺序固定：注册 CUDA provider library → `GetEpDevices` → 创建 `SessionOptions`。
   - 设置 `disable_cpu_ep_fallback=1`；创建后校验 `SessionGetEpForInputs/Outputs`；对 CPU-only 节点/无法证明 GPU 执行 fail-closed。
   - 实现 `ExecutionPolicy`：`auto/require_gpu/cpu_only` 的明确行为与 `ExecutionInfo` 记录；按 `engineState` 顺序 stale 检测 → 不同路径拒绝 → 同路径复用/缺失重建；单例用 `sync.Mutex`，避免 package 级可变全局状态。
3. **Engine 生命周期与三图调度**：
   - `DefaultXxxConfig() → New() → Generate()/GenerateBatch() → Destroy()`；重复 Destroy/销毁后调用返回 `ErrEngineDestroyed`；`sync.Mutex` 串行化并发调用。
   - 顺序执行 `vision.onnx` → `embed_tokens.onnx` → `decoder.onnx`；输入输出与 manifest 契约绑定，兼容性/未验证精度默认拒绝（除非显式 `AllowUnverified`）；记录 `ModelArtifactID`/`GraphContractVersion`。
   - `image_features` 零行 `[0,2048]` 合法；空张量不能 `memcpy`/判空报错；`deepstack_features_0..2` 来自视觉层 `[5,11,17]` 并注入 decoder 前 3 层（层 0/1/2；不要错误注入文本层 5/11/17）。
   - `<OBJ>` hidden：捕获输入 token 为 `<OBJ>` 的该步、最后一层 decoder 输出且**在 final RMSNorm 之前**的 hidden；`CollectObjectHidden` 关闭时不额外拷贝/分配。
4. **KV cache / prefill / decode**：
   - 动态 KV 长度与物理容量分离；支持零长度 past（prefill）和增量 decode；`position_ids` 严格来自 M-RoPE（prefill `[3,B,S]` + 冻结 delta；decode `last_pos+delta+step` 广播）。
   - 每步释放上一步 OrtValue/输入输出内存；用循环/泄漏测试验证无峰值累积；Phase 2 可评估 IoBinding/预分配 buffer。
   - `Usage` 统计 `PromptTokens/GeneratedTokens/ImageTokens/PrefillDuration/DecodeDuration`。
5. **生成协议 / sampling**：
   - 默认 greedy（`Temperature == 0` 不消耗 RNG）；采样链严格按 `repetition_penalty（默认 1.05，logits>0 除、<0 乘）→ top-k/top-p → temperature/采样`；显式 stop/eos（默认 stop `[151645]`、eos `[151645,151643]`、pad 151643），`max_new_tokens=4096`，`ctx.Done()` 取消返回 `FinishCancelled`；上下文检查接入 `CheckContextLimit`（8192，不静默截断）。
6. **WeVisOne Task 包装器**：
   - 基于 M2 `BuildPrompt/EncodeChatPrompt/Process/Compute/ParseSegBoxes` 与 M3 `Generator` 提供 task API；先完成并验证对象级任务（detection/referring/point/count_box/count_point/ocr/ocr_grounding 等）；每 task 需要 fixtures 后才开放，不允许“假装支持”。
   - 保持 `vision/vlm` 可被通用 Qwen3-VL 文本生成复用；WeVisOne 不依赖 Qwen3-VL 业务接口。
7. **测试与门禁**（按设计 §6.4 分层）：
   - (1) 纯 Go 单测继续在无 DLL/模型/CGO 的 CI 全绿（已具备 M2 基础）。
   - (2) ORT binding 测试由 `RAVEN_ORT_LIB_PATH` gating。
   - (3) toy Qwen3-VL ONNX 契约测试：随机权重、动态 shape、prefill/decode、零长度 past、deepstack、`<OBJ>` hidden、M-RoPE、空 image_features。
   - (4) 真实模型 golden 测试由 `RAVEN_VLM_MODEL_DIR` gating（缺失 `t.Skip`）；CUDA EP 上复跑 L1–L5 关键契约，通过后才更新 manifest `eps_verified` + verified 字段；CPU EP 对照保留。
   - (5) GPU 策略测试（fail-closed、fallback 记录、provider 顺序、显式 Destroy）；按步释放/100 轮泄漏测试；性能 profiling（TTFT、Decode tok/s、预填充/解码、显存）。
   - `go test -v -count=1`（不含长时间 `examples`）、`go vet ./...`、`gofmt`；lint 配置迁移另行处理。

### M4 / M5 / M6 概要（M3 之后）

- **M4**：FP16 导出与 L1–L5 阈值/验证报告、manifest 变体；INT8 候选 + INT4 单独评测；多分辨率/batch/视觉 token 压测；记录 artifact 哈希/体积/ORT/EP 版本；性能门禁与上下文 scaling。
- **M5**：WeVisOne-VL-4B 配置/权重适配（12 GB 显存评估，必要时 offload）、通用 Qwen3-VL 生成任务抽检、同契约 L1–L5。
- **M6（Phase 2，单独立项）**：mask decoder（1024×1024 CNN、视觉 pre-merge 特征 `(5,11,17,23)`、`<OBJ>` pre-norm hidden、归一化 box、sidecar/ONNX 导出），先解决 R6 参数计数差异；仅在验证通过后更新 manifest capabilities。
