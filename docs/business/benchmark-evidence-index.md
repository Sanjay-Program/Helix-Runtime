# Benchmark Evidence Index

All benchmark claims in `README.md` and acquisition docs map directly to preserved raw JSON artifacts:

| Artifact | Scope | Reference |
|---|---|---|
| [helix34_results.json](../../benchmarks/results/helix34_results.json) | `Qwen3-0.6B` Helix 3.4 `1T/2T/4T`, `pp32/128/512`, `tg64/128`, dynamic KV, `HELIX_PROFILE=1`, adaptive spec (`6` workloads), same-session `llama-bench` | `llama.cpp` `009a11332` |
| [qwen3_1_7b_helix34.json](../../benchmarks/results/qwen3_1_7b_helix34.json) | `Qwen3-1.7B` `2T/4T` throughput, generation, RSS, parity vs `llama-bench` | `llama.cpp` `009a11332` |
| [qwen3_4b_helix34.json](../../benchmarks/results/qwen3_4b_helix34.json) | `Qwen3-4B` (tied) `4T` throughput, generation, RSS, `top5=5/5` parity vs `llama-bench` | `llama.cpp` `009a11332` |
| [logit_parity_100_helix32.json](../../benchmarks/results/logit_parity_100_helix32.json) | `100`-case direct logit parity (`91/100` top-1, `cos mean=0.998020`) | `llama.cpp` `009a11332` |
| [parity_investigation_helix33.json](../../benchmarks/results/parity_investigation_helix33.json) | `9/9` mismatch margin analysis + `10`-config ablations | `llama.cpp` `009a11332` |
| [concurrency_longctx_helix33.json](../../benchmarks/results/concurrency_longctx_helix33.json) | `48/48` irregular token counts, partial attention tiles, `ctx=512/2048/4096` | Internal invariance |
| [qwen3_helix33_20261228.json](../../benchmarks/results/qwen3_helix33_20261228.json) | Historical Helix 3.3 `~2.00 GHz` baseline | `llama.cpp` `009a11332` |
| [qwen3_helix32_20261228.json](../../benchmarks/results/qwen3_helix32_20261228.json) | Historical Helix 3.2 `1.20–1.30 GHz` baseline | `llama.cpp` `009a11332` |
