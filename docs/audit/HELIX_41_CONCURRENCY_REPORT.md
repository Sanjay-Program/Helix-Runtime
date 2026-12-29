# Helix Runtime 4.1 — Concurrency & Isolation Report

**Date:** 2026-12-29  
**Components:** `server/helix_server.c`, `src/scheduler/batch_scheduler.c`, `src/scheduler/kv_paged.c`, `src/runtime/helix_runtime.c`

## 1. Status Matrix

| Capability | Status | Evidence |
|---|---|---|
| Concurrent HTTP accept & health/metrics probes | **PASS** | `/health`, `/ready`, `/metrics`, auth, and admission execute outside `gen_mu` |
| Multi-client prompt isolation (zero cross-request contamination) | **PASS** | `tests/test_server.py`: 4 distinct concurrent prompts all returned exact own answers |
| Bounded queue, fair round-robin, deadlines, backpressure | **PASS** | `tests/test_scheduler.c` (CTest `12/19`: `scheduler`) |
| Paged KV owner tags & zero-on-free isolation | **PASS** | `tests/test_scheduler.c` (`isolation=ok, zeroed_on_free=ok, 200x_leak_free=ok`) |
| Atomic refcount guard on model unload | **PASS** | Live C probe: `rc_with_ctx=1` returns `HELIX_ERR_BUSY`, `rc_after_ctx=0` unloads cleanly |
| Cancellation token propagation | **PASS** | Live C probe: `prefill_cancel_10x=10/10` |
| Irregular token-count multi-thread invariance | **PASS (prior M0/3.3)** | `48/48` irregular cases across 1T/2T/3T/4T (`worst_diff=0.0`) |
| True multi-sequence continuous batching inside transformer | **NOT TESTED / NOT IMPLEMENTED** | Deliberately serialized via `gen_mu`; documented as Helix 4.2 architectural milestone |
| ThreadSanitizer (TSan) verification | **NOT TESTED** | `libtsan` not installed locally on Fedora 43 |

## 2. `gen_mu` Serialization Analysis

In `server/helix_server.c`, `gen_mu` protects a single request's **prefill → decode** turn on the shared `bdna_qwen3_model_t` KV-cache.

- **Serialized:** `helix_ctx_reset`, `helix_prefill`, and `helix_decode` on the single loaded model instance.
- **Not serialized:** TCP accept, HTTP parsing, auth verification, rate limiting, `/health`, `/ready`, `/metrics`, `/v1/admin/status`, and scheduler queue admission.
- **Why not remove `gen_mu`:** `qwen3.c` stores KV state in a single contiguous buffer per model instance. Removing `gen_mu` without refactoring attention kernels to read per-request paged KV block tables would corrupt tokens across concurrent requests.

## 3. Verified 4-Client Concurrent Isolation & Latency

From `python3 tests/test_server.py` (Intel Core i3-1125G4, `Qwen3-0.6B-Q4_K_M`, 4 threads, AVX-512 VNNI):

- `('12 + 8 = 20', '20')` — **PASS**
- `('Opposite of hot?', 'cold')` — **PASS**
- `('7+3=10', '10')` — **PASS**
- `('Capital of Japan?', 'Tokyo')` — **PASS**
- Observed latency across the 4 simultaneous clients: **P50 = 1120 ms**, **P95 = 1653 ms**, **P99 = 1653 ms**

## 4. Path to True Continuous Batching (Helix 4.2)

1. Pass per-sequence block-table pointers (`kv_paged.h`) into `attend_head_range` in `qwen3.c`.
2. Batch decode steps from multiple active requests into a single weight-stationary matrix pass (`p16` GEMM tile reuse across sequences).
3. Wire `batch_scheduler.c` tick loop directly into the batched forward pass while preserving exact per-request KV isolation and cancellation checks between decode steps.
