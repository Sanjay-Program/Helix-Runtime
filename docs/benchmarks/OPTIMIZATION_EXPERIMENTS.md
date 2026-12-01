# Optimization experiments

No production inference optimization was made for this benchmark. The only
code changes were isolated benchmark instrumentation, result aggregation, and
reporting. The benchmark executable is not on the normal inference path.

| Experiment | Status | Result |
|---|---|---|
| Native baseline, repeated F32 benchmark | Measured | Raw per-run samples retained |
| PyTorch thread counts 1/2/4/8 | Measured | Four-thread prefill led the tested 128-byte case; 8-thread performance regressed |
| Scalar vs optimized GEMM | Not run | No isolated backend experiment |
| AVX2 vs scalar | Not run | No separate dispatch comparison |
| Blocking / prepacking / allocation reuse | Not run | Requires profiling and a correctness-gated isolated change |
| Attention / fused-operator changes | Not run | No operator profile yet |
| Quantized inference | Unsupported / not run | No validated quantized loader |

## Proposed sequence

1. Establish stable repeated baselines with recorded host-idle/load checks.
2. Obtain operator-level profiles and memory/allocation attribution.
3. Select one measured dominant operator.
4. Implement one isolated experiment and retain the baseline build.
5. Run native tests, pinned PyTorch parity, sanitizer checks, then the same
   benchmark matrix.
6. Keep the change only if the intended workload improves without a
   correctness failure or unacceptable regression.

No expected speedup is estimated because the dominant operator is not yet
known. Serving, GPU, and quantization work should follow reliable single-request
measurements rather than be mixed into this baseline.
