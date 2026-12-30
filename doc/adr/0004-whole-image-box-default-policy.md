# ADR 0004：整图退化框默认策略与 `RejectWholeImageBoxes` opt-in

- 日期：2026-12-29
- 状态：Accepted（Phase 2 清理切片）
- 相关：`doc/vlm_inference_design.md` §4.2/§5.3/§6.2；`doc/vlm_phase2_kv_capacity_report.md` §10.3；`tools/vlm_m5/out/m5_whole_image_audit.json`；`tools/vlm_m5/out/m7_capability_envelope.json`；`vision/wevisone/postprocess.go`

## 1. 背景

模型在空目标/探索性 counting prompt 下可能输出覆盖近乎全图的退化 `<box>`（例如 `<0><0><1000><1000>`）。已归档真实模型证据：

- `m7_capability_envelope.json` 的 `count/count_0`（`count_0.png`，query `red circles`，期望 0 boxes）响应为：
  `<ref>red circles</ref><box><0><0><1000><1000></box>Total number: 1.<|im_end|>`
  解析得到 1 个 `[0,0,1,1]` 框；同时尾部 `Total number: 1.` 使严格 `ResponseSyntaxOK=false`，这是独立于框过滤的协议问题。
- `m5_whole_image_audit.json`：已归档 1280/960 native detection 输出中整图预测为 0；greedy/optimal 指标过滤前后相同（TP=228 / FP=96 / FN=7）。
- `m5_blank_prompt_regression.json`：6 个空目标回归中 4 个出现整图框，opt-in 过滤后 6/6 为空；其中 `count0/count_box_*` 两个样例同样被过滤为空。
- `m6_mask_instances_report.md` 的 `TestRealMaskEvalRejectWholeImageBoxesRegression` 已验证过滤同时丢弃配对的 object hidden，正常单目标分割在默认/开启下均 1/1 匹配、无回归。

## 2. 决策

1. **默认保持 `TaskRequest.RejectWholeImageBoxes=false`**，解析行为继续与官方 `wevisone_vl` 逐行兼容；不静默改变默认输出。
2. **在任务层提供显式 opt-in** `RejectWholeImageBoxes=true`：使用 `IsWholeImageBox`（每边距图像边界 ≤ `0.02` 且面积覆盖 ≥ `0.95`）过滤整图框；`FilterWholeImageBoxes` 不修改输入；分割/抠图路径同步过滤配对的 object hidden，保持索引对齐。
3. **能力/评测报告显式标注探索性**：`count_box` 未签署前，`capability` 中 `count/count_0` 失败保留为 `manifest_verified=false` 探索结果；`eval_masks` 通过 `-reject-whole-image-boxes` 或 `RAVEN_VLM_REJECT_WHOLE_IMAGE_BOXES=1` 记录该开关。
4. **样例回归固化**：`vision/wevisone.TestCountZeroWholeImageSamplePolicy` 固定 `count_0` 原始响应，断言默认保留 1 框、opt-in 过滤为 0、严格语法仍为 false，防止策略被静默改写。

## 3. 理由

- 当前证据只覆盖合成/小规模空目标与合成 mask fixtures；真实标注 counting/空目标数据未评估前，直接改默认会破坏与官方引擎的兼容契约，并可能误过滤合法的“占满画面”目标。
- 整图框守卫是安全的可逆策略开关；默认 false + 任务层显式开启，让调用方按风险选择，不牺牲已有认真实检测结果（归档检测集中 0 个整图框）。
- `count_0` 的严格语法失败与整图框是两个独立问题：仅开启过滤可得到期望的 0 框，但不会把响应变成严格合法协议；后续 counting 能力签署需同时处理尾部非协议文本（解析/提示词/拒识重试）与真实数据集指标。

## 4. 后果与复评触发条件

- 不改变既有检测指标与官方兼容默认值；需要空目标拒识的调用方须显式设置 `RejectWholeImageBoxes`。
- 满足以下任一条件时重新评估默认值，并同步更新本 ADR、测试与版本记录：
  1. 在真实带标注 counting/空目标数据集上完成误过滤率与拒识收益评估；
  2. 出现合法整图框被误过滤的真实案例；
  3. 官方协议/解析器变更新增对应语义，或 `count_box` 任务签署进 manifest。
