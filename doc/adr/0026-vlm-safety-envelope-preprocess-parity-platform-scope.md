# 0026 安全边界声明双轨、Pillow 预处理契约取证与平台作用域

- 状态：Accepted
- 日期：2026-12-30
- 阶段：Phase 25（Phase 24 后续遗留任务收口）

## 背景

Phase 24 之后剩余 10 项未实施任务中，若干项涉及跨层契约而非模型图变更：
高分辨率/多模态安全边界需要声明式上限、VLM 预处理与设计文档 Pillow
数值参考的最终 parity 口径、平台兼容声明与 CoreML 选项的作用域，以及
冻结 manifest provenance 与重新签发之间的冲突。本轮在不修改模型/ONNX/
权重/M6 golden 的前提下完成可离线/本地收口，并建立回归门禁。

## 决策

1. **manifest `vlm.safety` 可选声明 + 推荐默认值双轨制**
   - `vision/vlm/manifest.go` 解析可选 `vlm.safety`
     `{max_image_pixels,max_visual_tokens,max_text_len,max_new_tokens}` 并校验
     与内建推荐值/相互一致；`resolveSafetyLimits` 以声明为权威，旧制品缺省
     时回落推荐值 `1216×1216=1478656`、`1444`、`8192`、`4096`。
   - `tools/vlm_m1/_common.py`/`07_write_manifest.py`/`08_verify_artifact.py`
     同步常量、写入与校验；未来重新导出自动带 `safety` 块。
   - **当前冻结 manifest 不写入 `safety`**：实测再次签名会改变 manifest
     SHA-256（`671924b9…` → `3dc949fe…`），连带使全部 manifest-bound 冻结
     报告 provenance 失效；恢复旧字节可复现原 SHA，且运行时默认值与
     `safety` 声明值相同。故保留旧 SHA，避免伪造/改写历史冻结证据；待下一次
     正式制品版本 bump 时统一写入并同步重签绑定报告。

2. **预处理数值契约为 Pillow BICUBIC，官方 HF 默认仅作残差对照**
   - 新增 `tools/vlm_m25`（`prepsha` + `01_preprocess_parity.py`）以 manifest
     `image_processor` 配置驱动，20 case（8 fixture PNG + 12 bench200 JPEG）
     验证：shape/grid 20/20 一致；decode 隔离后 Go 输出与设计契约 Pillow
     输出逐字节 20/20 相等；HF 5.12.1 Qwen2VLImageProcessor torchvision
     backend 残差限定为整链路 `max_mean_abs<=0.02`、`min_cosine>=0.999`、
     decode-isolated `max_abs<=0.02`。
   - 不移植 torchvision 抗锯齿 resize 或 libjpeg IDCT；新增纯 Go 门禁
     `tools/vlm_m25/preprocesscheck`（schema/摘要重算/决策防翻转/容差）并接入
     CI，冻结报告入库。

3. **`runtime_compat.platforms` 为已验证运行时平台白名单**
   - 交叉编译不等于平台已验证；`manifest` 启动校验按当前 `GOOS/GOARCH`
     fail-closed。当前仅 `windows-x64`；新增平台必须附带真实 ORT 库与
     VLM golden/CPU（及适用 GPU strict-EP）证据后才能更新 manifest 并处理
     provenance。文档明确该策略，不虚报未验证平台。

4. **CoreML 选项为 ORT provider option 透传，作用域限 Apple/CoreML 构建**
   - `MLComputeUnits`/`ModelFormat`/`ANEConversionHint` 原样按平行键值数组
     传给 generic provider appender；空值省略，枚举由 ORT 解释。
   - 单测补齐全键 marshal 与非 Apple 两次失败后 `SessionOptions` 仍可安全
     `Destroy()`；Apple/ANE 真机成功路径无硬件不声称已验证。

5. **Phase 25 门禁与冻结报告不改变既有 manifest-bound 证据**
   - 新工具测试、`phase25_vlm_preprocess_parity.json` 与
     `tools/vlm_m0/go_tokenizer_proto` 单测纳入 CI；恢复旧 manifest SHA 后，
     `reportcheck`/`ortmatrixcheck`/`benchcheck`/`crossvalcheck` 全部继续通过。

## 影响

- 新增文件：`tools/vlm_m25/{prepsha/main.go,01_preprocess_parity.py,preprocesscheck/{main.go,main_test.go},out/phase25_vlm_preprocess_parity.json}`、
  `tools/vlm_m0/go_tokenizer_proto/main_test.go`、本 ADR 与 Phase 25 报告。
- 修改文件：`vision/vlm/{manifest.go,manifest_test.go,safety.go,safety_test.go}`、
  `tools/vlm_m1/{_common.py,07_write_manifest.py,08_verify_artifact.py}`、
  `ort/session_coreml_test.go`、`.github/workflows/ci.yml`、`doc/todo.md`、
  `doc/adr/README.md`。
- 高分辨率安全边界：运行时默认/声明上限、预处理前拒绝与 typed error 已由
  单元测试与真实 golden 错误路径覆盖（本轮复核确认，不另列未实现）。
- 未修改：模型制品、ONNX 图/权重、`manifest.json`（保持 SHA-256
  `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`）、`phase13–18` 冻结报告与 M6 golden/阈值。
