# Phase 2 第二切片报告：评测报告封套、分层失败样例与 ort 多输出绑定稳健性

> **后续更新（2026-12-24）**：本报告写于 v1 契约，文中 manifest SHA `41f1c64a...` 为当时值；Phase 2 KV 容量化第三切片已将 `graph_contract_version` 升为 2，当前 manifest SHA-256 为 `d48c7a79896efc58e36d1369e648c18c212224615059de41d695e7c49ece9c68`，见 `doc/vlm_phase2_kv_capacity_report.md`。§5 第 1 项 KV 分离现已完成，其余未完成项仍适用。
>
> **后续更新（2026-12-29）**：当前 manifest 已升至 `graph_contract_version=3`、SHA-256 `671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188`；真实模型能力/bench200 冒烟已补齐并通过严格 `reportcheck`，500-cycle handles 归因完成，空 output name/input key 负向用例、集成测试路径纯环境变量化与 `count/count_0` 整图框策略决策已关闭，见 `doc/vlm_phase2_completion_audit_report.md` 与 `doc/adr/0004-whole-image-box-default-policy.md`。§5 中真实 6k/8k 长上下文已由 Phase 3 分块 prefill 完成真实验证并更新默认 `MaxTextLen=8192`（见 `doc/vlm_phase3_chunked_prefill_long_context_report.md`、ADR 0005）；剩余真实数据集、4B、高分辨率/多图/视频、量化等仍适用。

- 日期：2026-12-24
- 状态：**Phase 2 可独立验证的第二切片完成，非 M6 全部完成**；未完成项见 §5。
- 设计依据：`doc/vlm_inference_design.md` §6.3、§7；`doc/vlm_m6_report.md` §7 第 7/8 项；决策记录见 `doc/adr/0003-eval-report-envelope.md`。
- 机器工具链：`go1.26.2 windows/amd64`，`CGO_ENABLED=0`，ONNX Runtime 1.32.0（CUDA 13 GPU 包）；本轮**未修改**模型产物与 `models/vlm/wevisone-vl-2b-onnx/manifest.json`（manifest SHA-256 仍为 `41f1c64a1cb17ea644b097ad09a72ca67c647c00816046a5b827a4c589fb5f35`）。
- 拓扑约束：`vision/vlm/eval` 保持纯 Go、不导入 `vision/vlm`/ORT；`vision/wevisone` 不导入 `vision/qwen3vl`；`ort` 保持 zero-CGO。

## 1. 结论

本轮完成两项可纯 Go/CPU 验证的 Phase 2 工程化与健壮性任务，**没有改动推理路径，也没有伪造真实模型验证**：

1. **统一评测报告封套与 manifest 自动登记**
   - 新增 `vision/vlm/eval.ReportEnvelope`、`BuildEnvelope`、`ValidateEnvelope`、`ManifestSHA256`；
   - `evalrunner` 与 `capability` 以匿名嵌入方式输出 `envelope_version`、`manifest_sha256`、`model`、`runtime_fingerprint`、`failure_samples`，旧有 JSON 字段与工具级 `schema_version` 保持不变；
   - 封套在模型加载完成后、评测执行前构造并 fail-fast 校验，自动登记 manifest 原始字节 SHA-256、模型 fingerprint（family/revision/artifact_id/graph_contract_version）与运行时 fingerprint（policy/variant/dtype/provider/strict_ep/cuda_initialized/ORT 版本）。
2. **分层失败样例**
   - 检测评测新增互斥优先级分类（`error` → `truncated` → `parse_issue` → `format_not_clean` → `empty_with_gt` → `localization_miss` → `false_positive` → `count_mismatch`），每类默认上限 5 条（`-failure-sample-limit`，0 关闭），按记录顺序确定性采样，响应预览截断为 240 Unicode rune；
   - 能力评测按用例类别（ocr/referring/counting/vqa/boundary/protocol）对失败用例做同样的每类上限采样。
3. **`ort` 多输出绑定回归保护**
   - 新增最小多输出 fixture `ort/testdata/tiny_multi_output.onnx`（178 bytes，3 输出）；
   - 新增 `TestIoBindingMultipleOutputsAndRebinding`：空绑定返回空切片、三输出 `BoundOutputNames`/`BoundOutputValues` 顺序与数值、清理后反序部分重绑（E→D，E 预分配）与输出值一致性。

## 2. 实施内容

| 文件 | 变更 |
|---|---|
| `vision/vlm/eval/report.go`（新） | 报告封套契约与实现：`ReportEnvelopeVersion = "vlm-eval-report-v1"`、`DefaultFailureSampleLimit = 5`；`ModelFingerprint`/`RuntimeFingerprint`/`FailureSample`/`ReportEnvelope`；`ManifestSHA256`（读取 `<modelDir>/manifest.json` 原始字节）、`BuildEnvelope`、`ValidateEnvelope`（版本/64 位小写 hex/模型/runtime 必填字段校验）；`SelectFailureSamples`（互斥分类 + 每类上限 + 确定性顺序）、`TruncatePreview`（TrimSpace + rune 截断 240）。 |
| `vision/vlm/eval/report_test.go`（新） | 覆盖 manifest 哈希与缺失/空目录错误、封套必填字段逐项拒绝、8 类失败分层/上限/截断/确定性/禁用、Unicode 预览截断、封套匿名嵌入后的 JSON 扁平化键名与旧键兼容。 |
| `tools/vlm_m5/evalrunner/main.go` | `report` 匿名嵌入 `eval.ReportEnvelope`；新增 `-failure-sample-limit`（默认 5）；加载模型后构造并校验封套；每个数据集聚合后按类别采样失败样例并写入 `failure_samples`；notes 增加封套说明。 |
| `tools/vlm_m5/capability/main.go` | `capReport` 匿名嵌入 `eval.ReportEnvelope`；新增 `-failure-sample-limit`；加载模型后构造并校验封套；`buildFailureSamples` 按用例类别采样失败用例（保留 error/pass_reason/finish_reason/响应预览）；notes 增加封套说明。 |
| `tools/vlm_m5/capability/main_test.go` | 新增 `TestBuildFailureSamplesStratified`：通过/失败过滤、每类上限、空类别归类、错误字段与默认原因、禁用与空输入返回 nil。 |
| `ort/testdata/tiny_multi_output.onnx`（新） | 确定性最小 3 输出 ONNX（opset 13，IR 7）：C=A+B、D=A−B、E=A×B，输入/输出均为 float32 `[2]`。 |
| `ort/iobinding_test.go` | 追加 `TestIoBindingMultipleOutputsAndRebinding`（多输出 + 空绑定 + 反序部分重绑 + 预分配输出）。 |

### 输出 JSON 示例（新增字段）

```json
{
 "envelope_version": "vlm-eval-report-v1",
 "manifest_sha256": "<manifest.json 原始字节的小写 SHA-256>",
 "model": {
  "family": "wevisone-vl-2b",
  "revision": "<model_revision>",
  "artifact_id": "wevisone-vl-2b-onnx",
  "graph_contract_version": "1"
 },
 "runtime_fingerprint": {
  "policy": "require_gpu",
  "variant": "fp16",
  "activation_dtype": "float16",
  "provider": "CUDAExecutionProvider",
  "strict_ep": true,
  "cuda_initialized": true,
  "ort_reported_version": "1.32.0"
 },
 "failure_samples": [
  {"category": "parse_issue", "dataset": "bench200", "case_id": "12", "file": "xxx.jpg", "reason": "fmt=flat issues=count_mismatch", "response_preview": "..."}
 ],
 "schema_version": "m5-detection-eval-v1",
 "tool": "tools/vlm_m5/evalrunner",
 "...": "原有字段全部保留"
}
```

## 3. 验证记录

### 3.1 静态检查

- `CGO_ENABLED=0 go build ./...`、`CGO_ENABLED=0 go vet ./...` 通过。
- `gofmt -l ort vision/vlm vision/wevisone vision/qwen3vl tools/vlm_m5` 无输出。
- `golangci-lint run ./vision/... ./ort ./tools/vlm_m5/...` → **0 issues**。
- 全仓 `golangci-lint run ./...` 仍仅报告预先存在、未跟踪实验目录 `tmp_maskproto/main.go` 的 gofmt 告警（本轮未修改该无关文件）；变更涉及包均为 0 issues。

### 3.2 纯 Go 测试（无模型/无 ORT 环境变量，gated 用例 Skip）

命令：
```bash
env -u RAVEN_VLM_MODEL_DIR -u RAVEN_ORT_LIB_PATH -u RAVEN_VLM_BENCH \
  -u RAVEN_VLM_POLICY -u RAVEN_VLM_VARIANT -u RAVEN_VLM_SKIP_HASH \
  CGO_ENABLED=0 go test -v -count=1 \
  ./vision/vlm/... ./vision/wevisone ./vision/qwen3vl ./tools/vlm_m5/... \
  > tools/vlm_m5/out/m7_go_test_pure.log
```
- 结果：**90 PASS / 9 SKIP / 0 FAIL**（日志 `m7_go_test_pure.log`）。
- 新增 `vision/vlm/eval` 封套与分层失败样例测试、`tools/vlm_m5/capability` 失败样例测试全部通过。

### 3.3 `ort` 测试（CPU EP，加载 ORT 1.32.0 动态库）

命令：
```bash
RAVEN_ORT_LIB_PATH="E:/study-place/Davidche/2026/raven/lib/onnxruntime-win-x64-gpu_cuda13-1.32.0/lib/onnxruntime.dll" \
  CGO_ENABLED=0 go test -v -count=1 ./ort > tools/vlm_m5/out/m7_go_test_ort.log
```
- 结果：**24 PASS / 1 SKIP（macOS-only `TestEnableCoreML_AppleSuccessPath`） / 0 FAIL**。
- 新增 `TestIoBindingMultipleOutputsAndRebinding` 与既有 `TestIoBindingCPURoundTrip`、`TestIoBindingPreallocatedOutputAndValidation` 全部通过。

### 3.4 真实模型 gated 冒烟（**未完成，环境阻塞**）

- 尝试运行：`RAVEN_VLM_MODEL_DIR=models/vlm/wevisone-vl-2b-onnx RAVEN_ORT_LIB_PATH=... RAVEN_VLM_POLICY=require_gpu RAVEN_VLM_VARIANT=fp16 CGO_ENABLED=0 go run ./tools/vlm_m5/capability -out tools/vlm_m5/out/m7_capability_envelope.json`。
- [进展 2026-12-29：GPU 空闲后已成功运行 `tools/vlm_m5/capability`，生成 `tools/vlm_m5/out/m7_capability_envelope.json`（28 cases，27 pass，1 个已知 `count/count_0` 整图退化框失败；5 个 protocol checks 全通过；`reportcheck` 严格校验 PASS）。失败日志 `m7_capability_envelope.log` 保留为历史阻塞证据。]
- 因此本轮**不宣称**已完成真实模型下的报告生成冒烟；`evalrunner`/`capability` 的封套序列化、校验与失败样例逻辑由纯 Go 单测覆盖，推理路径未改动。待 GPU 空闲时可直接重跑上述命令补齐真机证据。

## 4. 产物与哈希（SHA-256）

```text
vision/vlm/eval/report.go                         e8cc18fe013f93f6d58b5cda9291837448f13003f13a5d97c9f4891749389e73
vision/vlm/eval/report_test.go                    7cb8b72b6454eff3da728283e1bd6a8d338744bf99224b5d993134a95bef8266
tools/vlm_m5/evalrunner/main.go                   869a6c1fd6521b3fccc58ff57f4e4cf142f8e633354f1d5a7650ea20226d8310
tools/vlm_m5/capability/main.go                   ef93f75e39243982c5710e246cf6dc3edbd99b5ccb00f6e7df4ca85b714e364c
tools/vlm_m5/capability/main_test.go              0a6052ec70ed4f5ff7d626543df2c964610bc67659163ece4e0c490dd69ff224
ort/iobinding_test.go                             b5a4bbc2760413007f428fd36c624d6165a4b1d5aeca8162e41938cda9bb01ce
ort/testdata/tiny_multi_output.onnx               c2cfec3a1820e43731c5a7ef9ae8fc97262f3b3c51194949f1823fb2edc0b2da
tools/vlm_m5/out/m7_go_test_pure.log              6415abf9de501e99e283c0ef9fe784362c651d5af81d9d86702b3c1ee1baa56b
tools/vlm_m5/out/m7_go_test_ort.log               8ca0727822fb545c2ce38d30c84025a19994fd11e441e560fbb79cab002655ba
tools/vlm_m5/out/m7_capability_envelope.log       2de5dd19a68596ac5f6bc0023ae065447c072682183a4f49c29a63576557bedc
doc/adr/0003-eval-report-envelope.md              78dce702a68fccd8c07c65126ef8cef9d3d19dceaa651f311238a733d5f998c8
```

## 5. 下一阶段仍未实现任务（更新自 m6 §7，按优先级）

1. **KV `capacity/logical_len` 分离与预分配 KV 复用（Phase 2 核心剩余，最高优先级）**：修改 decoder 导出签名/图（容量化 KV 输入输出、Scatter/定位写入、容量掩码），递增 `graph_contract_version` 并提供 L1–L5 校验与 manifest 变体；Go 侧复用固定 KV buffer 与 IoBinding 绑定；复测 6144/8192（受 `max_text_len=8192` 约束）、长上下文与 >100-cycle handles/内存曲线。
2. **视觉分割/Mask Decoder 完整通路**：导出 `mask_decoder.onnx` 与 `vision.onnx` 的 `premerge_features_0..3`；移植官方 grid/split/反 shuffle 逻辑，接通 visual prompt/参考框、instance-conditioned alpha matte 与分割/抠图端到端；用带 mask 数据集验证再签署 manifest `mask_decoder=true`。
3. **解除 Qwen3-VL-4B 阻塞**：获取/导出完整 4B ONNX 与 manifest，完成 L1–L5、Go CUDA strict EP golden、VQA/描述及 §6.2/§6.3 验收。
4. **真实能力数据集与指标**：真实中文 OCR、Referring、Counting、VQA/描述、`<OBJ>`/mask 数据集；补齐 4B VQA 必跑门禁；用真实空图/多类别回归评估整图框默认策略与 counting 拒识/重试。
5. **CUDA 兼容量化复评**：QDQ/静态 INT8 或 CUDA MatMulNBits；按任务指标与性能/内存预算复评 2B/4B 的 FP16/INT8/INT4 组合。
6. **长上下文/高分辨率/多模态边界**：6144+、方形 1280/更高分辨率、多图/视频（需先更新 manifest 能力声明）；结合 KV capacity 给出安全包络。
7. **评测工程化剩余项**：[进展 2026-12-29：封套校验/报告 schema 已以纯 Go `eval.ValidateReport` + `tools/vlm_m5/reportcheck` 接入 CI 归档流程，并完成历史/新归档报告校验（2 份严格 + 10 份 legacy 通过），见 `doc/vlm_m6_eval_report_validation_report.md`；剩余：补 llama.cpp 同配置参考基线；补数据集统计与 val602 元数据；可选预处理与 OpenCV 字节级一致。]
8. **上层任务签名扩展**：~~`TaskCount→count_box` 入口别名~~ **Phase 4 已完成；manifest 未签署 `count_box` 前 `RunTask` 仍拒绝执行**；`TaskPoint/Referring` 等正式签名仍需先完成能力签署与 manifest 更新。
9. **健壮性剩余项**：真实模型下重跑 `evalrunner`/`capability` 生成 `m7_capability_envelope.json` 等真机报告已完成；~~>100-cycle handles 诊断~~ **已完成归因**；~~空 output name 等 `ort` 异常负向用例~~ **Phase 2/4 已补齐（含 nil/销毁/越界/use-after-destroy）**。

---

## 6. 后续补记：KV 容量化与性能收口后的报告状态（2026-12-24）

> 本节补记在 §1–§5 之后：§3.4 的真实模型冒烟阻塞记录保留为历史；当前已完成 Phase 2 KV 容量化 v2 + 精确容量 + ScatterND 优化，详细证据见 `doc/vlm_phase2_kv_capacity_report.md` §8。

- 当前制品：manifest SHA-256 `3c288ddae0a1fde3fe2a8fd266d4b204838a51021b2e92e1a3f44f810385d1c6`（`graph_contract_version=2`），`08_verify_artifact_scatter_v2.log` `pass=true`、`errors=[]`；两精度 L1–L5 全部通过（`*_scatter_v2.log`），FP16 报告阈值版本 `m4-fp16-thresholds-v2`（`topk_boundary_rtol=0.002` 解释相邻 rank near-tie，未修改实测指标）。
- Go 真实模型 gated 在 ScatterND 图上复跑：`TestRealModelGoldenGenerate` 9 case PASS（含一处 FP16 坐标末位 399/398 容许差异）；`TestRealModelExecutionPolicies`、`TestRealModelVariantSwitchFP32FP16`、`TestRealModelErrorContract` PASS（`go_real_other_scatter.log`）；strict-EP 认证 decoder CPU 仅 `Concat:114, Gather:230`，56 个 `ScatterND` 全在 CUDA。
- 性能：标准 decode 51.614 tok/s / p50 19.2825ms（v2 原基线 47.019 / 20.8787）；KV 首个 decode step 25.4/26.7/24.3/24.8ms（旧 100.5/122.9/213.2/3015.6ms），4096 GPU peak 11753MiB 仍逼近 12GiB；stability 独立复跑 gpu last-half 0MiB/cycle，handles 慢增长未归因。
- §3.4 的真实 `m7_capability_envelope.json` / `evalrunner` bench200 冒烟仍未完成（当前 12GiB 边缘显存 + 真实数据集/4B 阻塞），列入下一阶段；其余未完成项：6144/8192 与 500-cycle、mask decoder、4B、真实能力数据集、CUDA 量化与 1280+/多图/视频、评测工程化与健壮性（见 phase2 §8.4）。
