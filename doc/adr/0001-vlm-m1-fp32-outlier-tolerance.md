# ADR 0001: Magnitude-aware FP32 tolerance for VLM M1 outlier activations

- Status: Accepted (M1); historical basis for
  `m1-fp32-thresholds-v2`, extended by ADR 0002 to the current
  `m1-fp32-thresholds-v3` (v2 remains frozen as history).
- Date: 2026-12-22 (see M1 report for evidence manifest date).
- Scope: WeVisOne-VL-2B FP32 ONNX export validation (L1-L4, including L3
  decoder hidden/KV tensors), not FP16/INT.

## Context

M0 (`doc/vlm_m0_report.md` §8.1) froze the FP32 numeric gates as absolute
`max_abs` / `mean_abs` plus cosine similarity. During M1 vision/decoder parity
work with a true FP32 Hugging Face reference (weights widened from the official
BF16 safetensors, PyTorch 2.11 `cuda.matmul.fp32_precision='ieee'` and
`cudnn.conv.fp32_precision='ieee'`) we observed two legitimate model properties:

1. Vision block 23 outputs reach `|x| ~= 2.2e3`. The FP32 ULP at that magnitude
   is `2^-10 = 9.77e-4`. A max_abs of ~6.6e-3 (a few ULPs accumulated through
   24 blocks) is expected even when the computation is numerically faithful;
   the v1 L1 gate of `max_abs <= 1e-4` is smaller than one ULP.
2. Qwen3-VL text decoder hidden states contain massive-activation channels.
   In a real-prompt FP32 run, layer 2 post-attention/MLP hidden states reach
   `1.35e4` at a single channel (one FP32 ULP = `9.77e-4`, larger than the v1
   L3 `hidden_max_abs = 5e-4`), and layer 27 pre-final-norm hidden states reach
   `1.93e3`. Across the full 27-layer chain, elements with magnitude ~91 can
   accumulate ~6e-3 error (relative ~6e-5) due to cancellation/GEMM reduction
   order, while mean absolute error remains ~2.6e-5 for the last token and
   ~5.3e-5 over all tokens.

The reference and ONNX implementations agree to cosine 1.000000 and on
`hidden_last_pre_norm` (`max_abs=3.05e-4`, `mean_abs=2.69e-5`, i.e. inside the
v1 gate) for the same case. The failures above are bounded by the floating
point dynamic range, not by a semantic mismatch. Disabling deepstack increases
errors to `max_abs` 7.7-17.5 (M0 observation), proving the graphs do implement
the injection.

M0 explicitly requires that thresholds are not silently relaxed: any change
must be a documented threshold-version update grounded in root cause.

## Decision

Freeze `m1-fp32-thresholds-v1` as historical and introduce
`m1-fp32-thresholds-v2` (implemented in `tools/vlm_m1/_common.py`):

- Keep all v1 shape/dtype/NaN/Inf/cosine gates and the v1 absolute `max_abs`
  and `mean_abs` values as the base tolerance.
- Add an element-wise magnitude-aware bound:
  `|got_i - ref_i| <= atol + rtol * |ref_i|`, where `atol` is the v1
  `max_abs` and `rtol` is:
  - `1e-5` for L1/L2 vision tensors and L3 `inputs_embeds`;
  - `1e-4` for L3 decoder hidden states;
  - `1e-4` for L4 logits.
- Add a scale-aware mean bound:
  `mean_abs <= mean_atol + mean_rtol * mean(|ref|)` with
  `mean_rtol = 1e-7` and `mean_atol` equal to the v1 `mean_abs` value.
  This only adds a term proportional to the tensor's own mean magnitude.
- `embed_tokens` (pure gather) remains exact: `max_abs == 0`.
- Every report records raw `max_abs`, `mean_abs`, cosine, plus the new
  `max_excess_ratio = max_i |gap_i| / (atol + rtol*|ref_i|)` and
  `mean_limit`; the gate requires `max_excess_ratio <= 1` and
  `mean_abs <= mean_limit`. The v1 absolute numbers remain in the JSON so a
  reviewer can see where the raw tensor exceeds the legacy floor and why.

No other threshold was changed. L5 task metrics and all non-numeric gates stay
exactly as frozen in M0.

## Consequences

- Legitimate massive-activation tensors can pass only if they stay within a
  tight relative bound (<= 1e-4 for hidden/logits, <= 1e-5 for vision), so a
  real semantic regression (e.g. missing deepstack, wrong RMSNorm/RoPE, wrong
  weight) is still rejected by a huge margin (the observed off-branch error is
  ~10^3 times the tolerance).
- Reports keep both raw and normalized metrics; CI schema validation checks
  the threshold version and the v2 fields.
- Future FP16/INT8/INT4 thresholds remain governed by M0 §8.2 and are not
  affected by this ADR.
