# ADR 0008：manifest 能力声明一致性与请求/提示模态 fail-closed

- 日期：2026-12-29
- 状态：Accepted
- 适用阶段：Phase 7 能力声明边界切片

## 背景

`manifest.json` 的 `vlm.capabilities` 是运行时能力的唯一声明源，但加载与请求入口此前只校验了字段自身格式和 mask decoder 的数值参数：

- `mask_decoder=true` 与 `object_hidden_pre_norm=false` 的矛盾组合可在不报错的情况下加载，直到执行 mask 解码才暴露问题；
- `object_hidden_pre_norm=true` 却没有 `<OBJ>` token（`text.obj_token_id < 0`）时，`Request.CollectObjectHidden=true` 会静默返回空 `ObjectHiddens`；
- `Request.CollectMaskFeatures=true` 只检查了 `mask_decoder`，未检查其依赖的 `object_hidden_pre_norm`，也没有统一的 `ErrObjectHiddenUnavailable`；
- 提示词直接包含视频 token（真实模型为 `<|video_pad|>` = 151656）时，此前会被当作普通文本 token 参与 prefill，而不是按 `capabilities.video=false` 拒绝；`video_token_id` 也未进入词表边界校验；
- `vlm.capabilities.tasks` 允许空/重复任务名，`task_evidence` 可指向未声明任务。

## 决策

1. **新增 `ErrObjectHiddenUnavailable`**：当 `CollectObjectHidden` 或 `CollectMaskFeatures` 请求 pre-norm `<OBJ>` hidden，而 manifest 声明 `object_hidden_pre_norm=false` 或 `text.obj_token_id < 0` 时返回该类型化错误，不再静默返回空结果。
2. **manifest 加载期一致性校验**：`validateCapabilitiesManifest` 在任何推理资源初始化前强制：
   - `mask_decoder=true` ⇒ `object_hidden_pre_norm=true`；
   - `object_hidden_pre_norm=true` ⇒ `text.obj_token_id >= 0`；
   - `tasks` 不允许空白或重复项；
   - `task_evidence` 的每个 key 必须已在 `tasks` 中声明。
3. **`video_token_id` 边界校验**：允许 `-1`/`0` 表示“旧 manifest 未声明视频 token”（保持向后兼容），正值必须位于 `[0, vocab_size)` 内，否则加载失败。
4. **请求期能力预检**：`validateRequestCapabilities` 在 tokenize/预处理/推理前执行：
   - `CollectMaskFeatures` 先要求 `mask_decoder=true`（`ErrMaskDecoderUnavailable`），再要求 `object_hidden_pre_norm=true`（`ErrObjectHiddenUnavailable`）；
   - `CollectObjectHidden` 要求 `object_hidden_pre_norm=true`；
   - 两者均要求存在 `<OBJ>` token（`obj_token_id >= 0`）。
5. **提示模态 fail-closed**：`validatePromptModalities` 在 tokenizer 编码后、`ExpandImageTokens`/prefill 前扫描原始 token id：
   - 命中 `video_token_id>0` 且 `capabilities.video=false` → 返回包含 `prompt contains video token id <id> but manifest capabilities.video=false` 的错误；
   - 命中且 `capabilities.video=true` → 返回 `video input is not supported by this runtime`（当前运行时只有单图 prefill，未实现视频输入，不伪造支持）；
   - `video_token_id<=0` 时不启用该检查，兼容未声明该字段的历史 manifest。
6. **mask 解码入口复核**：`validateMaskDecodeInput` 除 `HasMaskDecoder` 外，再复核 `object_hidden_pre_norm=true`，防止绕过 `Generate` 直接调用 `DecodeMasks` 时接受矛盾能力。
7. **结构化能力边界**：公开 API 只接受单个 `image.Image` 与单条 `Prompt`，没有多图列表、视频帧或历史轮次字段，因此 `single_image_only`/`multi_turn` 在类型层面静态成立；视频 token 额外由上述提示级检查显式拒绝。

## 后果

- 能力声明不一致在加载期即失败，不再延迟到 mask 解码或静默产生空 hidden；全部错误为类型化错误或可判定的明确错误文本。
- 正常路径（声明一致、无 `<OBJ>`/mask 可选请求、纯文本或单图提示）行为与现有输出不变；未修改 ORT 调用顺序、图契约或解析默认策略。
- 真实模型 manifest（`tasks=[detection,segmentation,ocr]`、`mask_decoder=true`、`object_hidden_pre_norm=true`、`video=false`、`video_token_id=151656`）通过新校验；真实 golden、`obj_capture_square` 与 mask decoder golden 回归全部 PASS。
- 仅拒绝视频提示，不宣称已支持视频/多图/多轮；这些能力仍须在实现并验证后由 manifest 签署。
