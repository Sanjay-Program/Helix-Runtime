#ifndef HELIX_MOE_ENGINE_H
#define HELIX_MOE_ENGINE_H

#include "helix/runtime.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    HELIX_MOE_GATE_SOFTMAX = 0, /* Mixtral / Qwen3-MoE */
    HELIX_MOE_GATE_SIGMOID = 1  /* DeepSeek-V3 style (+ optional bias) */
} helix_moe_gate_t;

typedef struct {
    int hidden_size;
    int inter_size;
    int n_routed_experts;
    int n_shared_experts;
    int top_k;
    int renorm_weights;
    float route_scale;
    helix_moe_gate_t gate_kind;
} helix_moe_cfg_t;

typedef struct {
    const float* gate_w; /* [inter, hidden] */
    const float* up_w;   /* [inter, hidden] */
    const float* down_w; /* [hidden, inter] */
} helix_moe_expert_f32_t;

typedef struct {
    uint64_t total_dispatches;
    uint64_t expert_hits[64]; /* counts for experts 0..63 */
    double load_balance_ratio; /* max / mean (>1.0 indicates skew) */
} helix_moe_stats_t;

/* Routes one token: computes router logits = router_w[n_experts, hidden] @ x,
 * applies softmax or sigmoid (+ optional bias), selects top_k experts, and
 * optionally renormalizes selected weights. */
helix_status_t helix_moe_route_one(const helix_moe_cfg_t* cfg,
                                   const float* router_w, const float* bias,
                                   const float* x,
                                   int* out_idx, float* out_w);

/* Executes full MoE layer (routed top-k experts + optional shared experts)
 * for one token using F32 SwiGLU reference experts. */
helix_status_t helix_moe_forward_one_f32(const helix_moe_cfg_t* cfg,
                                         const float* router_w, const float* bias,
                                         const helix_moe_expert_f32_t* routed,
                                         const helix_moe_expert_f32_t* shared,
                                         const float* x, float* out,
                                         helix_moe_stats_t* stats);

/* Expert residency placement planner (splits hot experts into VRAM budget,
 * cold experts into host RAM; never overcommits dedicated VRAM). */
helix_status_t helix_moe_plan_placement(int n_experts, uint64_t bytes_per_expert,
                                        uint64_t gpu_budget_bytes,
                                        int* out_gpu_experts, int* out_cpu_experts);

#ifdef __cplusplus
}
#endif

#endif /* HELIX_MOE_ENGINE_H */
