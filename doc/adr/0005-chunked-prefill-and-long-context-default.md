# ADR 0005：分块 prefill 与默认 8192 文本上下文安全包络

- 日期：2026-12-29
- 状态：Accepted（Phase 3 长上下文切片）
- 相关：`doc/vlm_inference_design.md` §3.1/§5.2/§6；`doc/vlm_phase2_kv_capacity_report.md` §10.2/§11；`doc/vlm_phase3_chunked_prefill_long_context_report.md`；`vision/vlm/config.go`；`vision/vlm/prefill.go`；`vision/vlm/engine.go`；`vision/vlm/safety.go`

## 1. 背景

- manifest 结构上限为 `max_text_len=8192`、`max_pixels=2073600`；设计文档要求请求满足 `prompt_tokens + image_tokens + max_new_tokens <= 8192`，超限显式失败、禁止静默截断。
- Phase 2 的单次 decoder prefill 一次性输入全部 prompt tokens，长 prompt 会放大 `[S,V]` lm_head 投影与 `[S,T]` attention 激活；12 GiB RTX 4070 Ti 上 4096 峰值已约 11.75 GiB，因此 `DefaultSafeMaxTextLen` 被保守设为 4098，6144/8192 仅验证了 fail-closed 拒绝路径。
- Phase 2 已把 decoder KV 改为容量化 `[B,num_kv_heads,capacity,head_dim]` + `past_seq_len`，并采用精确容量增长，使多个 prefill chunk 共享同一 capacity-sized KV 成为可能，无需修改图契约或权重。

## 2. 决策

1. **新增 `Config.PrefillChunkTokens`**（默认 `DefaultPrefillChunkTokens=1024`，`<=0` 使用默认，负值在 `Config.Validate` 拒绝）。长 prompt 按连续区间拆块，逐块调用 `embed_tokens` 与 `decoder.onnx`：
   - 共享同一个 `decoderKVCache`，通过 `past_seq_len = chunk.start` 推进逻辑前缀；KV 容量仍按完整 prompt+decode 预留，分块不改变最终 KV 内容。
   - 按 chunk 切分 channel-major M-RoPE（`[3*n]`），按 image span 交集切分 image features；chunk 边界允许劈开 image span，不移动行偏移。
   - `deepstack_0..2` 按 chunk 生成并仅拷贝与 image span 交集的行，纯文本行保持零填充。
   - 输出 logits / `hidden_last_pre_norm` 取最后一个 chunk；`Usage.PrefillChunks` 记录实际执行块数；在 chunk 间检查 `ctx.Err()`。
2. **默认文本安全包络提升到 manifest 上限 `8192`**：`DefaultSafeMaxTextLen = 8192`；`MaxImagePixels=1216×1216`（1,478,656）、`MaxVisualTokens=1444` 保持不变；`MaxNewTokens` 默认仍为 manifest `4096`。上下文超限仍返回 `*ContextLimitError`，不静默截断。
3. **不改变模型制品与图契约**：manifest SHA-256 仍为 `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`，`graph_contract_version=3`；不修改 ONNX 图、权重、manifest 或 capabilities 签名。
4. **增加真实模型门控验收测试**：`TestRealModelChunkedPrefillParityAndLongContext`（`RAVEN_VLM_LONG_CONTEXT=1`），覆盖单次/分块 parity、6144/8190 prompt、带图 8190 prompt 与 1216×1216 边界图像。

## 3. 验证摘要

- 纯 Go 单测：`prefill_test.go` 覆盖分块范围、M-RoPE 切片、image features/deepstack 跨 span 切分、占位符/跨度不匹配 fail-closed、配置校验；全套 `vision/vlm/...` 通过。
- 真实模型（FP16，CUDA，strict EP，RTX 4070 Ti 12282 MiB，默认 chunk=1024）：
  - 文本 2500 tokens：单次 prefill（1 chunk）与分块（3 chunks）生成 token 完全一致 `[94 151645]`。
  - 图片 295 tokens（60 image tokens，chunk=32 强制劈开 image span，10 chunks）与单次（1 chunk）生成 token 完全一致 `[152670 541]`。
  - 6144 prompt：6 chunks，prefill 2015.1 ms，decode 24.7 ms，GPU peak 9877 MiB（基线 8309 MiB，+1568 MiB）。
  - 8190 prompt（+2 decode = 8192）：8 chunks，prefill 3364.9 ms，decode 26.4 ms，GPU peak 10101 MiB（+1792 MiB，距 12282 MiB 余约 2181 MiB）。
  - 8190 prompt + 320×192 图像（60 image tokens）：8 chunks，prefill 3366.0 ms，decode 26.1 ms，GPU peak 10101 MiB。
  - 1216×1216 图像（1444 image tokens，2 chunks）：GPU peak 11888 MiB（chunk=512 复测 11862 MiB，峰值基本不变，说明该边界由 vision encoder 阶段主导）；图像安全包络仍保持 1216，不宣称 1280+ 可用。
- 完整日志：`tools/vlm_m5/out/phase3_chunked_prefill_real.log`、`tools/vlm_m5/out/phase3_chunked_prefill_chunk512_real.log`。

## 4. 后果与复评触发条件

- 8192 默认上下文在默认 1024 chunk 下经真实模型验证；正常短 prompt（<=1024）保持单 chunk，历史 golden 生成结果不变（`TestRealModelGoldenGenerate` 全 PASS）。
- 调用方若显式把 `PrefillChunkTokens` 调到很大（如 8192），需自行承担激活显存峰值上升风险；默认值不建议修改。
- 满足以下任一条件时重新评估本 ADR、默认 chunk 或安全包络：
  1. 更换模型、图契约、量化/精度或 ORT 版本导致显存/数值特性变化；
  2. `DefaultPrefillChunkTokens` 或 `DefaultSafeMaxTextLen` 调整；
  3. 多图/视频/1280+ 高分辨率导致 vision encoder 峰值策略变更；
  4. 需要把 1216×1216 + 8192 组合作为默认最坏场景做进一步余量优化。
