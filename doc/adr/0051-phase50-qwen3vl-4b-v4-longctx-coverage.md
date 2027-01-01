# ADR 0051: Qwen3-VL-4B contract v4 长上下文覆盖补齐（对齐 Phase 49 的 24 例矩阵、负结果 15/18、未通过未采纳）

- **状态**：Accepted
- **日期**：2027-01-01
- **适用阶段**：Phase 50（承接 Phase 48 的 4B v4 长上下文覆盖与 Phase 49 的 2B 24 例配对矩阵；不修改 Phase 47/48/49 冻结报告/checker/runner，不发布 contract v4，不改变生产默认 chunk 1024）

## 背景

1. Phase 47 已完成 `vision/vlm` 运行时 v3/v4 双模式与仓库外 2B/4B contract v4 候选图（`ScatterND`→`Concat(axis=2)`，`output_scatternd_nodes=0`）；4B 候选 conversion record `5b8a72ab…e016`（5,435 B）绑定已发布 manifest `5d71b019…d782`（14,984 B，`active_variant=fp16`、contract v3）与候选 manifest `e69b79bc…d353`（14,984 B，`active_variant=fp16`、contract v4），但 `adopted=false`。
2. Phase 48 已给出 4B contract v4 的 14 例长上下文覆盖（17/17 gate），但矩阵未对齐 Phase 49：缺 chunk 256、repeat 1000，且仅 repeat 2500 两档有 fresh v3 配对基线；Phase 49 在 2B 上完成了 repeat 1000/2000/2500 × chunk 256/512/1024 + exact 8190 × 3 chunk、全 12 行 fresh v3 配对的 24 例矩阵（18/18 gate）。
3. 约束：不修改 2B/4B 已发布 manifest、ONNX 图、权重、external data、M6 golden、阈值与 Phase 1–49 冻结报告；候选图/manifest/转换记录保持仓库外只读；新增独立版本化目录 `tools/vlm_m50/` 并冻结独立报告；不新增精度/性能阈值，仅复用既有 Phase 38/39 3× chunk-cliff 口径、Phase 47 转换记录与 M4 FP16 坐标 token 容差（151669–152669，max delta 2）。

## 决策

### 1. 独立 Phase 50 runner 与 24 用例矩阵（对齐 Phase 49）

- 新增 `tools/vlm_m50/qwen3vl4blongctx/main.go`（schema `m50-qwen3vl-4b-v4-longctx-report-v1`，`report_type=vlm_m50_qwen3vl_4b_v4_long_context_coverage`，fatal 前缀 `qwen3vl4blongctx:`）：父进程为每个用例启动独立 child 子进程（`-child` 内部模式，10 分钟超时），child 内 fresh `qwen3vl.New`，`Variant="fp16"`、`Policy=vlm.ExecutionRequireGPU`、`HashVerifyEnabled=true`、`SystemPrompt=""`、`MaxTextLen=8192`、`MaxNewTokens=2`、fixture `tools/vlm_m39/qwen3vl4bprofile/fixtures/small_96x64.png`（70 image tokens）；父进程以 `nvidia-smi --query-gpu=memory.used` 100 ms 轮询整卡显存并记录 idle/peak/post 与采样数。
- 24 个用例（`planCases`；每行均有 fresh v3 baseline 与 v4 candidate 两个角色）：
  - `repeat_{1000,2000,2500}_{baseline_v3,candidate_v4}_chunk_{256,512,1024}`（18 个）：prompt=`repeat("benchmark context token ", N) + "What is in this image?"`，4B（空 system prompt、70 image tokens）目标 prompt token 数 `86+3N`（3086/6086/7586），`text_prompt_tokens=3016/6016/7516`；
  - `exact_8190_{baseline_v3,candidate_v4}_chunk_{256,512,1024}`（6 个）：prompt=`repeat(prefix, 2700) + " padding context now" + "What is in this image?"`，实测 `prompt_tokens=8190`、`text_prompt_tokens=8120`，`8190+max_new(2)=8192=max_text_len`，`finish_reason=max_new_tokens`。
- 相对 Phase 49 移除了 `precheckPrompts` 前置 tokenizer 断言（4B prompt 记账由 child 输出逐用例校验）；`runtime_sources` 收敛为 5 项（`vision/vlm/{manifest.go,kv_cache.go,engine.go}`、`vision/qwen3vl/qwen3vl.go`、Phase 50 runner 自身）。
- runner 在运行前后校验 published 4B manifest/decoder/data 与外部 candidate manifest/decoder/data 哈希未变、conversion record 绑定与 fixture SHA（`c5d4fa12…beb3e`），并在 `reference` 中记录 Phase 39/47 4B 长上下文历史参考值（prompt 7586、tokens `[785,2168]`、wall 188.80291 s、peak 11,935 MiB；Phase 47 wall 94.170 s、peak 11,867 MiB、chunk 256）。
- **汇总修复与诚实重跑**：首轮运行时发现 runner 父进程在遍历 gate 后仅累加 `failed` 却把 `gate_all_passed` 预置为 `true`，导致存在失败 gate 时报告仍错误标记通过；修复为 `rep.GateAllPassed = failed == 0` 后重新生成源码清单并全量重跑 24 例。首轮草稿/日志/子结果仅保留在仓库外 `_vlm_m50/` 作为排查记录，未入库、未用于冻结证据；冻结报告来自修复后的完整重跑。

### 2. 门禁（18 项，只复用既有阈值/口径）

- 冻结门禁 ID 与语义与 Phase 49 同构：身份/转换/夹具 5 项、24 用例完成/严格 CUDA/hash 3 项、prompt token/分块/记账 3 项、token 稳定性 2 项、exact 8190 边界 1 项、12 行配对 parity+faster 1 项、speedup>1 1 项、显存采样 1 项、v4/v3 chunk-cliff 各 1 项。
- 不新增阈值：chunk 悬崖因子沿用 3.0；exact 8190 边界使用 manifest 已有 `max_text_len=8192`；token 输出按观测记录并断言同角色跨 chunk 完全相等、跨角色坐标容差一致与 12 行配对相等。

### 3. 结果（负结果：15/18 gate 通过，3 项失败，`recommended=false`、`adopted=false`）

- 冻结报告 `tools/vlm_m50/out/long-context-v4-report.json`（61,647 B / SHA-256 `88b0b7cf09309cd6d9f6a8a22a04cad6053b0b9e4fa9776c623218a3cf87e1ba`）：`gate_all_passed=false`、15/18 gate、`recommended=false`、`adopted=false`、`adoption_status=coverage_evidence_only_candidate_not_published`、`published_artifact_modified=false`、`production_default_changed=false`；`generated_at=2027-01-01T06:53:46Z`。
- 24 用例全部完成、strict CUDA EP、hash verified、GPU 采样成功；token 全部为 `[785,2168]`，同角色跨 chunk 完全相等、12 行配对 `tokens_close=true` 且 `tokens_equal=true`；exact 8190 全部 `prompt_tokens=8190`、`image_tokens=70`、`text_prompt_tokens=8120`、`generated_tokens=2`、`finish_reason=max_new_tokens`。
- 通过的 15 项包含：身份/转换/夹具、24 用例完成与严格 CUDA/hash、prompt token/分块/记账、token 稳定性、exact 边界、显存采样、`v4_chunk_ratio_within_existing_3x_cliff_factor`（`max_ratio=1.411`）。
- 失败的 3 项：
  1. `paired_all_12_rows_token_parity_and_candidate_faster`：parity=true 但 faster=false；
  2. `paired_all_12_rows_speedup_above_1`：11/12 行 candidate 更快（1.427×–3.619×），但 `repeat_2000` chunk 256 上 v3 baseline（4,893.765 ms、峰值 11,589 MiB）快于 v4 candidate（19,644.969 ms、峰值 11,900 MiB），speedup 仅 `0.2491×`；
  3. `v3_baseline_chunk_ratio_within_existing_3x_cliff_factor`：v3 baseline 在 repeat 2000 组跨 chunk 出现 `15.565×` 悬崖（chunk 256 为 4,893.765 ms，chunk 1024 为 76,173.348 ms），远超既有 3.0 因子；v4 最大 chunk 比 `1.411`。
- 观测解释（不作未经验证的因果断言）：本机 RTX 4070 Ti 仅 12,282 MiB，v3 在 repeat 2000 chunk 256 峰值 11,589 MiB 尚未触发明显降速，而 chunk 512/1024 与 v4 chunk 256 峰值约 11,839–11,900 MiB，均接近显存上限并出现数倍至十余倍降速，表现为显存悬崖；4B v4 在长上下文/大 chunk 上受益（repeat 2500 与 exact 8190 的 6 行 speedup 2.53×–3.62×），但在 repeat 2000 chunk 256 边界因峰值略高反而慢于未溢出的 v3。因此**当前 12 GiB 单机口径下不能宣布 4B v4 全面优于 v3，也不满足全 12 行配对门禁**。

### 4. 纯 Go 校验器与源码清单版本化

- 新增 `tools/vlm_m50/02_hash_sources.py`（schema `phase50-qwen3vl4b-v4-longctx-source-manifest-v1`，roots=`vision/vlm,vision/qwen3vl,tools/vlm_m50`，suffixes=`.go,.py`，排除自引用 checker 目录 `qwen3vl4blongctxcheck`），输出 `tools/vlm_m50/out/phase50_source_manifest.txt`：75 文件 / 25,066 行，aggregate `49d199218e1558e706ab7a2d81722f1ce5637bd0280f1d634ebee4524ea64249`（文件 SHA `68f4324c5881ed13d51ece9470431bc1e2c5e0c37498dfb69454210c25059ac1`，7418 B）；修改任何被哈希源码后必须重跑。
- 新增 `tools/vlm_m50/qwen3vl4blongctxcheck`（纯 Go、无 CGO，fatal 前缀 `qwen3vl4blongctxcheck:`）：`DisallowUnknownFields` + 拒绝尾部 JSON；内嵌冻结报告实现严格全量等值校验；锁定报告 SHA/bytes/schema、18 条 gate 顺序/detail 与“15 通过 / 3 失败”的诚实负结果状态、24 用例结构与全部语义不变量、12 行配对 speedup/显存/相等性（允许 `candidate_faster == (speedup > 1)` 的失败行）、exact 边界、published/candidate/conversion 绑定与 5 项 runtime sources、source manifest schema/files/lines/aggregate；支持 `-expected-sha256`、`-manifest-4b`/`-expected-4b-manifest-sha256`、可选 `-candidate-manifest`/`-expected-candidate-manifest-sha256`、`-record-4b`、`-source-manifest`/`-repo-root`。
- `tools/vlm_m50/qwen3vl4blongctxcheck/main_test.go`：冻结报告严格校验、未知字段/尾随 JSON 拒绝、191 项报告 mutation、20 项 conversion record mutation、2 项 published manifest 结构 mutation、manifest 绑定/篡改拒绝、source manifest 绑定/篡改/源码漂移/自引用路径拒绝、helper 断言；`go test ./tools/vlm_m50/... -count=1` 通过。
- CI 在 Phase 49 校验段后、ORT multi-DLL matrix 段前新增 Phase 50 步骤：报告缺失 skip；存在时使用冻结 SHA + source manifest + `-repo-root .`，并在本地 4B manifest 存在时条件追加 `-manifest-4b` 与冻结 manifest SHA 绑定；仓库外 candidate/record 不在 CI 中要求。

## 后果

- 正面：在不改运行时、不改 published 制品/阈值/既有冻结报告的前提下，把 4B 长上下文覆盖补齐到与 Phase 49 2B 同构的 24 例矩阵（含 chunk 256、repeat 1000、全 12 行 fresh v3 配对）；明确了 4B v4 当前在 12 GiB 主机上的真实边界——长上下文大 chunk 明显更快，但 repeat 2000 chunk 256 和 v3 内存悬崖使全 12 行“candidate faster”与 v3 cliff 门禁失败；同时修复了 runner 在失败 gate 下错误标记 `gate_all_passed=true` 的缺陷并完整重跑冻结。
- 负面/后续：仅单机 Windows x64 + RTX 4070 Ti 12 GiB、单图 fixture、单次运行、greedy max_new=2、合成重复前缀 prompt；不覆盖尾延迟分位/抖动/吞吐/多图/多轮/视频/长输出/batch>1/并发/CUDA Graph/跨平台；整卡 `nvidia-smi memory.used` 采样不归因进程；contract v4 仍未采纳/发布，生产默认 chunk 仍为 1024；`recommended=false` 意味着不能仅凭本阶段推动 4B v4 rollout，需先做显存/图优化（降低 v4 峰值或 v3 KV 常驻）、跨显存档位复测与正式采纳流程（重签全部 manifest-bound 报告）。
- 未改变：`vision/vlm`、`vision/qwen3vl` 生产代码、`ort`、`vendor/`、`models/`、`tools/vlm_m47/**`、`tools/vlm_m48/**`、`tools/vlm_m49/**`、`tools/vlm_m5`/`m6` 冻结源码清单、Phase 1–49 冻结报告与阈值；新增目录只包含 Phase 50 runner/checker/source manifest/报告。
