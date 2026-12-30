# Phase 2 收口审计与清理切片报告

- 日期：2026-12-29
- 状态：**Phase 2 可在当前环境/数据完成的工程化与验证切片已收口；Phase 3 已补齐真实 6144/8192 分块 prefill 长上下文（见 `doc/vlm_phase3_chunked_prefill_long_context_report.md` 与 ADR 0005）；真实数据集、4B、高分辨率/多图/视频与量化仍是下一阶段阻塞项**（见 §5）。
- 工具链：`go1.26.2 windows/amd64`，`CGO_ENABLED=0`；ONNX Runtime 1.32.0（CUDA 13 GPU 包）；RTX 4070 Ti 12 GiB。
- 制品/契约：本轮未修改模型目录、manifest、ONNX 图或模型权重；manifest SHA-256 仍为 `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`，`graph_contract_version=3`。
- 拓扑约束保持：零 CGO；`vision/vlm/eval` 不导入 `vision/vlm`/ORT；`vision/wevisone` 生产代码不导入 `vision/qwen3vl`；未修改 `vendor/`、第三方 `include/` C 头、字体或生成产物。

## 1. 当前实施情况确认（对照先前任务清单）

| 任务 | 现状 | 证据 |
|---|---|---|
| 真实模型能力/bench 冒烟与报告校验 | 已完成 | `tools/vlm_m5/out/m7_capability_envelope.json`（28 cases / 27 pass / 5 protocol checks）、`m7_evalrunner_bench200.json`（n=200，OPT P=70.37% R=97.02% F1=81.57%，TP/FP/FN=228/96/7，clean=100%，errors=0）、`tools/vlm_m6/out/mask_eval.json`（6/6，实例 P/R/F1=1）；`reportcheck` 严格模式 3/3 PASS |
| 500-cycle handles/内存曲线与归因 | 已完成 | `doc/vlm_phase2_kv_capacity_report.md` §10.1；`../_vlm_m1/output/go_bench_stability_500_fp16.json`：handles 前 60–100 cycle 饱和到 613–615，后半程斜率 `-0.0109/cycle`；已定位旧 +84/100 中测量子进程污染并修复无子进程采样 |
| 6144/8192 长上下文 | **已完成（Phase 3，2026-12-29）** | `doc/vlm_phase3_chunked_prefill_long_context_report.md`：分块 prefill（默认 chunk=1024，共享 KV）真实 6144（GPU peak 9877 MiB）/8190（peak 10101 MiB）prefill+decode 通过与单次 parity；默认 `MaxTextLen` 提升到 8192；日志 `tools/vlm_m5/out/phase3_chunked_prefill_real.log`；ADR 0005 |
| `count/count_0` 整图退化框默认策略 | 本轮补齐决策与样例回归 | 新增 `doc/adr/0004-whole-image-box-default-policy.md` 与 `vision/wevisone.TestCountZeroWholeImageSamplePolicy`；默认 `RejectWholeImageBoxes=false` 保持官方解析兼容，任务层显式 opt-in；样例分析与复评触发条件落到 ADR |
| `ort` 负向用例（空 output name/input key） | 已完成并扩展 | 上一阶段：`ort/iobinding.go` 拒绝空 tensor name；`ort/session.go` 拒绝空 input key、nil/destroyed/foreign Value；`ort/negative_test.go` 新增 `TestEmptyTensorNamesRejected`、`TestSessionRunRejectsInvalidInputValues`。Phase 4 追加 nil/销毁/越界/use-after-destroy 与调用后状态校验（见 `doc/vlm_phase4_task_api_fixture_cleanup_report.md`）。 |
| 集成测试硬编码 DLL 路径可配置性 | 本轮收紧为纯环境变量 | `ort/ort_api_test.go` 删除 Windows 绝对路径 fallback 与静态模型绝对路径，仅使用 `RAVEN_ORT_LIB_PATH`/`RAVEN_ORT_STATIC_MODEL`，未配置时 `t.Skip` |
| Mask decoder / mask 评测 / 多实例匹配 | 已完成（合成/真实模型回归） | `doc/vlm_m6_mask_decoder_report.md`、`vlm_m6_mask_eval_report.md`、`vlm_m6_mask_instances_report.md`；真实带标注 mask 数据集与 matting 签署仍未完成 |
| 报告封套/schema CI 归档校验 | 已完成 | `doc/vlm_m6_eval_report_validation_report.md`；CI `unit-test` 已运行 `reportcheck` 并上传 validated archive |
| 评测工程化剩余项 | 部分完成 | 已完成封套/schema/CI；Phase 4 新增 manifest 对齐 prompt fixture（历史 `m1_golden` 保持冻结）；llama.cpp 同配置基线、OpenCV 字节级 parity、磁盘清理仍待做 |

## 2. 本轮变更

| 文件 | 变更 |
|---|---|
| `ort/iobinding.go` | `BindInput`/`BindOutput`/`BindOutputToDevice` 在调用 ORT C API 前拒绝空 tensor name |
| `ort/session.go` | `runWithRunOptions` 拒绝空 input key，以及 nil/零 handle/跨 engine 的 input `Value`，fail-closed |
| `ort/negative_test.go` | 新增空 name/key 与非法 input Value 的纯 Go 校验用例（不依赖 ORT 动态库） |
| `ort/ort_api_test.go` | 测试库/模型路径仅从 `RAVEN_ORT_LIB_PATH`/`RAVEN_ORT_STATIC_MODEL` 读取，移除本机绝对路径硬编码 |
| `vision/wevisone/task_test.go` | 新增 `TestCountZeroWholeImageSamplePolicy`，固定 `count_0` 原始响应、默认保留、opt-in 过滤与严格语法失败断言 |
| `doc/adr/0004-whole-image-box-default-policy.md`（新） | 记录整图退化框默认策略、样例分析、后果与复评触发条件 |
| `doc/adr/README.md` | 补登 ADR 0003、0004 |

## 3. 样例分析：`count/count_0`

- 原始响应：`<ref>red circles</ref><box><0><0><1000><1000></box>Total number: 1.<|im_end|>`，期望 0 boxes。
- `ParseTaskItems` 解析出 1 个 `[0,0,1,1]` 框，命中 `IsWholeImageBox`（边界距 ≤ 0.02 且覆盖率 ≥ 0.95）。
- 默认 `RejectWholeImageBoxes=false` 保留 1 框（官方 `wevisone_vl` 解析兼容）；显式 opt-in 后过滤为 0 项，与期望数量一致。
- 尾部 `Total number: 1.` 使严格 `ResponseSyntaxOK=false`，与整图框过滤相互独立；`count_box` 尚未写入 manifest，因此该用例仍为 `manifest_verified=false` 探索结果，不作为能力签署。
- 归档 detection（1280/960）整图预测为 0，过滤前后 TP/FP/FN 不变（228/96/7）；6 个空白回归中 4 个出现整图框，opt-in 后 6/6 为空。

## 4. 验证记录

完整命令与输出：`tools/vlm_m5/out/phase2_cleanup_validation.log`。

- `RAVEN_ORT_LIB_PATH=<ORT 1.32.0 CUDA13 dll> CGO_ENABLED=0 go test -count=1 ./ort`：PASS。
- 无 `RAVEN_ORT_LIB_PATH`/`RAVEN_ORT_STATIC_MODEL` 时 `go test -count=1 ./ort`：PASS（gated 用例 clean skip）。
- 纯 Go：`go test -count=1 ./vision/vlm/... ./vision/wevisone ./vision/qwen3vl ./tools/vlm_m5/... ./tools/vlm_m6/eval_masks/... ./ort`：全部 PASS。
- `golangci-lint run ./ort ./vision/... ./tools/vlm_m5/... ./tools/vlm_m6/eval_masks/...`：`0 issues`。
- `CGO_ENABLED=0 go vet ./...`、`CGO_ENABLED=0 go build ./...`：通过。
- `reportcheck` 严格模式（默认 require envelope）校验 3 份报告：`passed=3 failed=0 legacy_without_envelope=0 require_envelope=true`，并归档到 `.ci-report-archive`。
- 本轮未重跑真实模型推理；上述真实模型证据来自已有归档产物，未修改推理路径与模型。

### 关键文件 SHA-256

```text
ort/iobinding.go                                    1c91125f54676419e881ff05cbb458cc9af8aeb70fdeda1ec5616d3c5ad8b213
ort/session.go                                      e820d5b16928b75ff457dedfcbc7bfcd6fbafe284a16347e2496bd9b192d72da
ort/ort_api_test.go                                 3f80f987c3540988543a5772a0221c9b8f423e4927009a7cf100b95b47809598
ort/negative_test.go                                ab5d62eb59922b0974ea248e39231c87c06b054a89b5805dc5c433000d3f1abe
vision/wevisone/task_test.go                        401f8c4890df413422e820c2b5e6c676bd7bc1b05df7a601ea598b73701119de
doc/adr/0004-whole-image-box-default-policy.md      51898982780eee83a20f9ebe0b93cb156dd6a60e3c007b11eedb8ea69eb33792
doc/adr/README.md                                   9fdf9a96af14e7b483628ba3c815a466e60ad056eb91c8cacb9d525fcfee890e
tools/vlm_m5/out/phase2_cleanup_validation.log      e6df06f0475bf515125f569b4c397e8079c0600bec7973fa09e57f5db73dff55
```

## 5. 下一阶段仍未实现任务（按优先级）

1. **真实标注数据集与能力签署（最高优先级）**
   - 真实中文 OCR、Referring、Counting、VQA/描述、带 mask/alpha 标注的分割与抠图数据集；计算 2B 任务指标与失败集。
   - 基于真实数据评估 `RejectWholeImageBoxes` 默认策略是否调整（覆盖空目标拒识、误过滤率）与 counting 拒识/重试；完成 matting/segmentation 能力签署并更新 manifest/导出记录（当前 `capabilities.tasks` 仍为 `detection/segmentation/ocr`）。
   - 补计数/检测/能力长跑评测与 val602/bench200 数据集统计元数据。
2. **Qwen3-VL-4B 完整通路**
   - 获取/导出完整 4B ONNX 与 manifest，完成 L1–L5、Go CUDA strict-EP golden、VQA/caption 验收与 4B VQA 必跑门禁。
3. **高分辨率与多模态边界**
   - ~~6144/8192 真实长上下文~~ **已完成（Phase 3，见 `doc/vlm_phase3_chunked_prefill_long_context_report.md`）**：分块 prefill 默认 chunk=1024，真实 8190+2 与带图 8190 通过，默认 `MaxTextLen=8192`。
   - 方形 1280+/分块注意力、多图、视频（需先优化 vision encoder 峰值或更新 manifest 能力声明与安全包络；1216×1216 仍为当前图像边界）。
4. **CUDA 兼容量化复评**
   - QDQ/静态 INT8 或 CUDA MatMulNBits；按任务指标与性能/内存预算复评 2B/4B 的 FP16/INT8/INT4 组合。
5. **上层任务签名扩展**
   - ~~`TaskCount→count_box`~~ **Phase 4 已完成 `RunTask(TaskCount)` 入口别名并保持 `BuildPrompt` 官方 11 任务白名单；manifest 未签署 `count_box` 时仍拒绝执行**；正式 point/referring/segmentation/matting 签名与 manifest 能力签署仍待完成。
6. **评测工程化剩余项**
   - llama.cpp 同配置参考基线；预处理与 OpenCV 字节级 parity；~~统一 `m1_golden` prompt 侧数组与 manifest `min_pixels=16384` 的 stale 差异~~ **Phase 4 已通过独立伴随 fixture 显式对齐并测试，历史 golden 保留不改**；磁盘清理仍待做（`../_vlm_m1/contract_v1_backup/`、`../_vlm_m1/kv_scatter_backup/`、`../_vlm_m0/wheels`、debug 硬链接目录等）。
7. **可选健壮性扩展**
   - ~~更多 `ort` 异常负向用例（如 null pointer/越界索引/关闭后调用）~~ **Phase 4 已补齐并测试**；跨平台运行时兼容（当前 manifest `runtime_compat.platforms` 仅 `windows-x64`）与长上下文取消延迟优化仍待做。（**Phase 5 状态更新（2026-12-29）**：已通过 ORT `RunOptions.SetTerminate` 支持在途 Run 取消并完成真机验证，该待办关闭；见 ADR 0006 与 Phase 5 报告。）（**Phase 6 状态更新（2026-12-29）**：进一步补齐 `SessionOptions`/`Session`/`Value`/`MemoryInfo`/`IoBinding`/`EPDevice`/EP 查询等全部公开句柄与缺 symbol fail-closed 校验及纯 Go 负向用例，并修复零元素 tensor 索引越界；见 ADR 0007 与 Phase 6 报告。）
