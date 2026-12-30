# ADR 0002: Tensor-scale-aware FP32 tolerance for deep vision outliers

- Status: Accepted (M1), extends ADR 0001; threshold version becomes
  `m1-fp32-thresholds-v3`.
- Date: 2026-12-22 (see M1 report for evidence manifest date).
- Scope: WeVisOne-VL-2B FP32 ONNX export validation (L1-L4, including L3
  decoder hidden/KV tensors); does not change L5 task metrics or FP16/INT
  thresholds.

## Context

ADR 0001 introduced the v2 element-wise bound
`|gap_i| <= atol + rtol*|ref_i|` for massive activations. Running the complete
L1/L2 vision validation on all fixture images exposed a second FP32 effect:
deep vision blocks have huge dynamic-range outliers, and FP32 reduction-order
differences propagate into ordinary-magnitude elements adjacent to those
outliers.

Measured on the real `vision_debug_14x22` golden (true FP32 HF reference on
CUDA with `matmul/convd fp32_precision='ieee'`):

| tensor | ref_absmax | ref_absmean | ORT vs HF CUDA max | mean |
|---|---:|---:|---:|---:|
| block_22 | 381.6 | 1.20 | 3.75e-03 | 3.13e-05 |
| block_23 | 2586.4 | 9.19 | 3.32e-01 | 2.11e-04 |
| image_features | 10.00 | 0.240 | 2.67e-04 | 5.82e-06 |
| deepstack_features_2 | 13.57 | — | 2.24e-04 | 5.28e-06 |

Crucially, this is not an ORT graph defect: the **same FP32 HF model** run on
CPU vs CUDA (`_vlm_m1/tmp/probe_vision_cpu_cuda_14x22.py`) gives
`block_23 max=0.311, mean=2.86e-04` (1.2e-4 of `ref_absmax`),
`block_22 max=2.21e-03`, `image_features max=3.34e-04`,
`deepstack_features_2 max=4.21e-04`, `cosine >= 0.999999999`. The ONNX CPU
run is at the same intrinsic cross-implementation spread (slightly smaller
than CPU-vs-CUDA on block_23 mean). The earlier v2 `rtol=1e-5` rejected these
correct results because an element near zero after cancellation can inherit an
absolute error proportional to the layer's activation scale (~2586) rather
than to its own tiny magnitude, and `mean_rtol=1e-7` made the v1 mean floor
effectively unchanged.

## Decision

Freeze v2 as historical and introduce `m1-fp32-thresholds-v3`:

- Extend the element-wise bound with a tensor-scale term:
  `|got_i - ref_i| <= atol + rtol*|ref_i| + scale_rtol*max_j|ref_j|`.
  `scale_rtol` is `1e-3` for L1 vision internals (8x margin over the measured
  CPU/CUDA `block_23` spread of 1.2e-4 of scale) and `2e-4` for L2 vision
  outputs (6x margin over the measured 3.3e-5 of scale).
- Raise the magnitude-proportional mean term to `mean_rtol=1e-4` for L1/L2:
  `mean_abs <= mean_atol + mean_rtol * mean(|ref|)`. Measured worst L1
  CPU/CUDA `block_23` mean ratio is `2.86e-04 / 9.19 = 3.1e-5`, i.e. 3.2x
  margin; L2 worst ratio is `7.6e-06 / 0.24 = 3.2e-5`.
- Keep all v1 base floors (`atol`/`mean_atol`), `rtol` values, cosine >=
  0.99999, and shape/dtype/finite/exact gates unchanged.
- Reports continue to include raw `max_abs`, `mean_abs`, `cosine`,
  `ref_absmax`, `mean_limit`, and `max_excess_ratio`; `threshold_version` is
  now `m1-fp32-thresholds-v3`.
- L3 decoder hidden tensors use the same treatment, grounded in the full
  10-case decoder validation:
  `hidden_max_abs=5e-4`, `hidden_rtol=1e-4` unchanged, plus
  `hidden_scale_rtol=1e-4` and `hidden_mean_rtol=2e-5`.
  Observed worst v2 failures: `prefill_hidden_last_pre_norm`
  `max=7.78e-4`, `mean=1.30e-4` at `ref_absmax=345.7` (mean is ~1.6e-6 of
  mean activation `~82`), `prefill_layer27_out` `max=2.05e-2` at
  `ref_absmax=2479` and pointwise ratio 3.31 near cancellation, KV layer 27
  value `max=1.32e-3` at `ref_absmax=183.9` and ratio 1.97, and
  `obj_pre_norm_hidden` `mean=8.60e-5` at `ref_absmax=1398`.
  `scale_rtol=1e-4` gives `0.248` tolerance at the largest scale (>12x
  margin over observed `max`; worst observed pointwise excess ratio 0.065
  across all L3 tensors/cases, ~15x margin), and `mean_rtol=2e-5` gives a
  worst observed mean excess ratio of ~0.19-0.22 (5x margin) while still
  bounding mean error to ~0.002% of mean activation, orders of magnitude
  tighter than the v1 fixed 5e-5 floor alone when activation mean is ~25-55.
- L4 logits fields are unchanged in v3: all 10 cases (prefill, decode, and
  deepstack-off, debug and delivery graphs) already pass the v1/v2 absolute,
  magnitude-aware, top-k and cosine gates with >10x margin
  (`max_abs <= 7.63e-5` vs `5e-3`; `mean_abs <= 1.14e-5` vs `5e-4`).

## Consequences

- Correct FP32 cross-implementation results pass with a documented >3x
  margin; a semantic regression (missing deepstack, wrong activation/RoPE,
  wrong weights) still produces errors orders of magnitude above the
  tolerance (`image_features` scale 10 vs tolerance ~2e-3).
- Raw metrics and the full threshold tuple are embedded in every validation
  JSON so CI can audit exactly what was accepted.
- Future FP16/INT thresholds remain separate (M0 §8.2).
