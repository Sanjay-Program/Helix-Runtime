#ifndef HELIX_EXEC_PLANNER_H
#define HELIX_EXEC_PLANNER_H

#include "../backend/backend.h"
#include "../quant/quant_registry.h"
#include "helix/runtime.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    HELIX_OP_GEMM       = 0,
    HELIX_OP_GEMV       = 1,
    HELIX_OP_QMATMUL    = 2,
    HELIX_OP_RMSNORM    = 3,
    HELIX_OP_LAYERNORM  = 4,
    HELIX_OP_ROPE       = 5,
    HELIX_OP_ATTN_GQA   = 6,
    HELIX_OP_ATTN_MLA   = 7,
    HELIX_OP_SILU_MUL   = 8,
    HELIX_OP_MOE_ROUTE  = 9,
    HELIX_OP_MOE_EXPERT = 10,
    HELIX_OP_EMBED      = 11,
    HELIX_OP_LM_HEAD    = 12
} helix_plan_op_t;

typedef enum {
    HELIX_FMT_UNKNOWN        = 0,
    HELIX_FMT_GGUF_V2        = 1,
    HELIX_FMT_GGUF_V3        = 2,
    HELIX_FMT_SAFETENSORS    = 3,
    HELIX_FMT_HF_SHARD_INDEX = 4,
    HELIX_FMT_BDM1           = 5
} helix_model_fmt_t;

typedef struct {
    helix_plan_op_t op;
    helix_quant_id_t weight_quant;
    uint32_t m;           /* batch / n_tok */
    uint32_t n;           /* output rows */
    uint32_t k;           /* inner dim */
    int weights_on_gpu;   /* 1 if already resident in persistent GPU buffer */
    int allow_gpu;        /* 0 to force CPU */
} helix_plan_node_t;

/* Measured device cost model (never invent numbers — label source explicitly). */
typedef struct {
    const char* profile_name;
    int gpu_available;
    int gpu_is_discrete;
    double cpu_f32_gflops;
    double cpu_q4k_gops;         /* effective quantized ops/s (GOPS) */
    double cpu_q6k_gops;
    double gpu_f32_gflops;
    double gpu_q4k_gops;
    double gpu_q6k_gops;
    double gpu_launch_overhead_us;
    double xfer_bw_gbps;         /* host<->device effective bandwidth */
    uint64_t gpu_free_bytes;
    helix_bk_id_t gpu_backend_id;
} helix_dev_cost_profile_t;

typedef struct {
    helix_bk_id_t chosen;
    double est_cpu_us;
    double est_gpu_us;
    double est_xfer_us;
    char reason[160];
} helix_plan_decision_t;

typedef struct {
    helix_model_fmt_t fmt;
    uint32_t version;
    uint64_t file_size_bytes;
    uint64_t header_bytes;
    int valid;
    char detail[128];
} helix_fmt_info_t;

/* Built-in measured profile from Helix 4.5 Intel i3-1125G4 + UHD GT2 benchmarks. */
helix_dev_cost_profile_t helix_plan_profile_measured_host_tgl(void);

/* Analytical architecture prior profiles (NOT hardware-measured until calibrated on target GPU). */
helix_dev_cost_profile_t helix_plan_profile_cuda_arch(int sm_major, int sm_minor,
                                                      uint64_t free_vram_bytes);

typedef struct {
    helix_bk_id_t backend;
    const char* attention_mode;
    const char* kv_dtype;
    uint32_t graph_batch_bucket;
    int use_prefix_cache;
    int use_gpu_fused_norm;
    uint64_t est_weights_bytes;
    uint64_t est_kv_bytes;
    char explanation[256];
} helix_workload_plan_t;

/* Observable workload-level execution plan explaining backend, KV, attention, and batch choices. */
helix_status_t helix_plan_workload_explain(const helix_dev_cost_profile_t* prof,
                                           uint64_t model_weight_bytes,
                                           uint64_t kv_bytes_fp16,
                                           uint32_t ctx_len,
                                           uint32_t batch_size,
                                           int low_memory,
                                           helix_workload_plan_t* out);

/* Cost-based operator placement decision (replaces arbitrary work >= N thresholds). */
helix_status_t helix_plan_decide_op(const helix_dev_cost_profile_t* prof,
                                    const helix_plan_node_t* node,
                                    helix_plan_decision_t* out);

/* Safe header-only model file format detection (never loads full weights). */
const char* helix_format_name(helix_model_fmt_t fmt);
helix_status_t helix_format_detect_file(const char* path, helix_fmt_info_t* out);
helix_status_t helix_format_detect_bytes(const uint8_t* buf, size_t len,
                                         uint64_t total_file_size,
                                         const char* path_hint,
                                         helix_fmt_info_t* out);

#ifdef __cplusplus
}
#endif

#endif /* HELIX_EXEC_PLANNER_H */
