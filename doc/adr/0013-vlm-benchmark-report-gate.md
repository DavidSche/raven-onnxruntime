# ADR 0013：VLM 性能/稳定性基准报告自描述 schema 与纯 Go 门禁

- 状态：Accepted
- 日期：2026-12-29
- 关联：`vision/vlm/performance_real_test.go`、`tools/vlm_m5/benchcheck`、`.github/workflows/ci.yml`、`tools/vlm_m5/out/phase12_performance_fp16.json`

## 背景

`doc/vlm_inference_design.md` §6.3 要求性能报告逐项记录模型加载、TTFT、prefill 吞吐、decode p50/p90/p95、峰值内存/显存、CPU/GPU 利用率、100-cycle 稳定性和 512/1024/2048/4096 KV 扩展。`vision/vlm/TestRealModelPerformanceBaseline` 已产出这些字段，但历史 JSON 报告没有 schema/tool 标识，summary 派生字段（TTFT 中位数、decode 分位数、稳定性回归斜率）只能靠人工目测；且旧报告（`m5_performance_fp16*.json`、`m6_iobinding_stability.json` 及 `_vlm_m0/_vlm_m1` 下的 `m4_*`）生成于旧 manifest（graph contract 1/2），不能作为当前 manifest 的门禁证据。

## 决策

1. **报告自描述**：`m3BenchReport` 顶层新增必填 `schema="m5-vlm-bench-v1"` 与 `tool="vision/vlm/performance_real_test.go"`，由基准测试直接写出。
2. **纯 Go 门禁**：新增 `tools/vlm_m5/benchcheck`（退出码 0 通过 / 1 报告校验失败 / 2 用法或 manifest 读取错误），校验：
   - 顶层与 `environment` 必填字段存在且非 null；schema/tool/timestamp、环境（`CGO_ENABLED=0`、policy=require_gpu、variant=fp16、`allow_unverified=false`、`embed_on_gpu=false`、`disable_mem_pattern=true`、`record_ep_graph=true`、7 个 sections 均为 true）；
   - `execution_info` / `execution_info_cold` 必须一致：CUDA strict EP、vision/decoder=cuda、embed=cpu、ORT 版本合法、`GraphContractVersion=3`、`Variant=fp16`、`ActivationDType=float16`、artifact ID 带 `#manifest-sha256:<64 lower hex>`；
   - 不信任报告汇总值：从原始样本重算 TTFT 各项 `warm_median`、decode 步骤延迟 min/p50/p90/p95/max、稳定性 4 个指标的全量/前半段/后半段回归斜率，并要求报告声明值与重算值一致；
   - 要求设计 §6.3 全部分节：cold/hot load、5 个固定 TTFT 图像用例、decode 步数/历史长度/速率、100-cycle 以上稳定性（采样点序列为 0 + 每 10 周期 + 终点，`tokens_consistent=true`）、KV 四档 512/1024/2048/4096 全部成功且 prompt 长度等于目标、profiling（vision/embed/decoder 事件与 EP 分配节点数一致）、limits（1216×1216 成功、1280×1280 fail-closed、超过 1216 边界的用例必须报错）、inference_peak 与利用率区间；
   - `-manifest PATH` 可选绑定：校验 manifest SHA-256、graph contract 3、`params.max_pixels`、fp16 activation dtype 和 `ORTReportedVersion >= min_ort_version`；不匹配 fail-closed。
3. **历史报告不改写**：旧报告保持原文件不变，在文档中标注为 Phase 12 之前的非自描述/旧 manifest 证据；CI 门禁只校验新的规范报告 `tools/vlm_m5/out/phase12_performance_fp16.json`，本地存在 manifest 时启用绑定校验。
4. **重新生成真实报告**：使用 RTX 4070 Ti + ORT 1.32.0 CUDA13 + fp16 重新运行 `TestRealModelPerformanceBaseline`（stability cycles=500），生成绑定当前 manifest SHA-256 `671924b9…` / graph contract 3 的规范报告，不伪造重跑。

## 后果

- 任何性能/稳定性报告必须可被 `benchcheck` 独立复算；篡改 summary、丢失分节、缺少 fail-closed 限制证据或绑定旧 manifest 都会被拒绝。
- 门禁只验证报告 JSON 的自洽与 provenance，不重新执行模型推理，也不替代真实能力数据集验收；历史报告中的数值仅作历史对照。
