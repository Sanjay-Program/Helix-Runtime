# Helix Runtime 6.0 — Multi-GPU & Distributed Architecture

## Implemented Tiers (Honest Separation)
| Tier | Implementation | Validation Status |
|---|---|---|
| Single-process multi-request | `src/platform/helix_batch_engine.c`, `src/scheduler/batch_scheduler.c` | **Server-tested (`9/9` `test_server.py`)** |
| Multi-process loopback RPC (`fork()`) | `src/dist/dist_runtime.c` (`HLR1` framed auth TCP RPC) | **Unit & multi-proc tested (`test_dist_runtime`, `test_dist_multiproc`)** |
| Topology planner (`TP`/`PP`/`EP`/`DP`/`INSUFFICIENT`) | `helix_dist_plan()` | **Unit-tested** |
| Single-node multi-GPU CUDA P2P discovery | `helix_cuda_discover_topology()` (`cudaDeviceCanAccessPeer`) | **Implemented (NOT `nvcc`/HW-tested)** |
| Multi-node TLS / RDMA / NCCL / collective all-reduce | Design target | **NOT implemented / NOT HW-tested** |

## Failure & Security Semantics
- Every RPC frame carries explicit auth token length and rejects mismatched/unauthenticated peers.
- Worker crash (`SIGKILL`) is detected cleanly in `test_dist_multiproc`.
- `helix_dist_plan()` returns `HELIX_PAR_INSUFFICIENT` when cluster VRAM cannot hold model + KV instead of silently overcommitting.
