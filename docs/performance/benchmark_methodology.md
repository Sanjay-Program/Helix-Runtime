# Benchmark Methodology

## Hardware & Environment Controls
Every benchmark record must capture:
- OS, kernel, CPU model, core/thread count, cache hierarchy, scaling governor, thermal zone temperatures.
- Exact model path, byte size, quantization designation, and SHA-256 checksum.
- Compiler version, CMake build type (`Release`), exact thread count, context size, batch size, and KV-cache type.
- Separate prefill (`pp`) and decode (`tg`) throughput, TTFT, and peak RSS / PSS / USS / anonymous / file-backed memory via `/proc/self/smaps_rollup`.

## Fairness Rules vs. External Reference (`llama.cpp`)
- Run Helix and `llama-bench` **sequentially** (never concurrently).
- Use the **exact same GGUF file** (`Qwen3-0.6B-Q4_K_M.gguf`, SHA-256 `9acfc1e001311f34b4252001b626f2e466d592a42065f66571bff3790d4e1b14`).
- Match thread counts (`1T`, `2T`, `4T`), prompt length, generation length, and KV cache type (`f16`).
- Report **median, mean, standard deviation, min, and max** across repetitions.
- Report memory ratios separately from throughput ratios; never fold them into a single synthetic score.
- Report `powersave` governor and thermal variance transparently.
- Note unprivileged RAPL limitations (`/sys/class/powercap/intel-rapl:0/energy_uj` permission denied on Fedora 43) rather than estimating or fabricating joules/token.

## Reproducible Commands
```bash
# Helix kernel microbenchmark (1024x1024, 1T)
/tmp/bdna-baseline/bench_qwen_kernels

# Helix end-to-end (matched 2T, f16 KV, ctx=512)
/tmp/bdna-baseline/helix benchmark models/qwen3-0.6b/model.gguf \
  --threads 2 --ctx-size 512 --max-tokens 65 --kernel vnni --kv-type f16 --batch-size 32

# External reference (llama.cpp, matched model & threads)
/home/sanjay/project/llama.cpp/build/bin/llama-bench \
  -m models/qwen3-0.6b/model.gguf -p 28,128 -n 64 -t 1,2,4 -r 3 -o json
```
