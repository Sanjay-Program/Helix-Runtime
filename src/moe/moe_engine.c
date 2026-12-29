#include "moe_engine.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static void expert_swiglu_f32(const helix_moe_expert_f32_t* ex,
                              const float* x, float* out, float weight,
                              int hidden, int inter, float* gbuf, float* ubuf) {
    for (int i = 0; i < inter; i++) {
        float sg = 0.0f, su = 0.0f;
        const float* gw = ex->gate_w + (size_t)i * hidden;
        const float* uw = ex->up_w + (size_t)i * hidden;
        for (int j = 0; j < hidden; j++) { sg += gw[j] * x[j]; su += uw[j] * x[j]; }
        gbuf[i] = (sg / (1.0f + expf(-sg))) * su;
        (void)ubuf;
    }
    for (int i = 0; i < hidden; i++) {
        float sd = 0.0f;
        const float* dw = ex->down_w + (size_t)i * inter;
        for (int j = 0; j < inter; j++) sd += dw[j] * gbuf[j];
        out[i] += weight * sd;
    }
}

helix_status_t helix_moe_route_one(const helix_moe_cfg_t* cfg,
                                   const float* router_w, const float* bias,
                                   const float* x,
                                   int* out_idx, float* out_w) {
    if (!cfg || !router_w || !x || !out_idx || !out_w ||
        cfg->hidden_size <= 0 || cfg->n_routed_experts <= 0 ||
        cfg->top_k <= 0 || cfg->top_k > cfg->n_routed_experts) {
        return HELIX_ERR_INVALID;
    }
    int E = cfg->n_routed_experts;
    int H = cfg->hidden_size;
    int K = cfg->top_k;
    float* scores = (float*)calloc((size_t)E, sizeof(float));
    float* sel_base = (float*)calloc((size_t)E, sizeof(float));
    if (!scores || !sel_base) { free(scores); free(sel_base); return HELIX_ERR_NOMEM; }

    float mx = -1e30f;
    for (int e = 0; e < E; e++) {
        float dot = 0.0f;
        const float* rw = router_w + (size_t)e * H;
        for (int j = 0; j < H; j++) dot += rw[j] * x[j];
        scores[e] = dot;
        if (dot > mx) mx = dot;
    }

    if (cfg->gate_kind == HELIX_MOE_GATE_SOFTMAX) {
        float sum = 0.0f;
        for (int e = 0; e < E; e++) { scores[e] = expf(scores[e] - mx); sum += scores[e]; }
        float inv = sum > 0.0f ? (1.0f / sum) : 0.0f;
        for (int e = 0; e < E; e++) { scores[e] *= inv; sel_base[e] = scores[e]; }
    } else {
        for (int e = 0; e < E; e++) {
            float sg = 1.0f / (1.0f + expf(-scores[e]));
            scores[e] = sg;
            sel_base[e] = sg + (bias ? bias[e] : 0.0f);
        }
    }

    int* used = (int*)calloc((size_t)E, sizeof(int));
    if (!used) { free(scores); free(sel_base); return HELIX_ERR_NOMEM; }

    float wsum = 0.0f;
    for (int k = 0; k < K; k++) {
        int bi = -1;
        float bv = -1e30f;
        for (int e = 0; e < E; e++) {
            if (!used[e] && sel_base[e] > bv) { bv = sel_base[e]; bi = e; }
        }
        used[bi] = 1;
        out_idx[k] = bi;
        out_w[k] = scores[bi]; /* bias affects selection only, not weight */
        wsum += out_w[k];
    }
    free(used); free(scores); free(sel_base);

    float scale = cfg->route_scale > 0.0f ? cfg->route_scale : 1.0f;
    if (cfg->renorm_weights && wsum > 0.0f) {
        for (int k = 0; k < K; k++) out_w[k] = (out_w[k] / wsum) * scale;
    } else {
        for (int k = 0; k < K; k++) out_w[k] *= scale;
    }
    return HELIX_OK;
}

helix_status_t helix_moe_forward_one_f32(const helix_moe_cfg_t* cfg,
                                         const float* router_w, const float* bias,
                                         const helix_moe_expert_f32_t* routed,
                                         const helix_moe_expert_f32_t* shared,
                                         const float* x, float* out,
                                         helix_moe_stats_t* stats) {
    if (!cfg || !router_w || !routed || !x || !out || cfg->inter_size <= 0) return HELIX_ERR_INVALID;
    int* idx = (int*)calloc((size_t)cfg->top_k, sizeof(int));
    float* w = (float*)calloc((size_t)cfg->top_k, sizeof(float));
    float* gbuf = (float*)calloc((size_t)cfg->inter_size, sizeof(float));
    if (!idx || !w || !gbuf) { free(idx); free(w); free(gbuf); return HELIX_ERR_NOMEM; }

    helix_status_t st = helix_moe_route_one(cfg, router_w, bias, x, idx, w);
    if (st != HELIX_OK) { free(idx); free(w); free(gbuf); return st; }

    memset(out, 0, (size_t)cfg->hidden_size * sizeof(float));
    for (int k = 0; k < cfg->top_k; k++) {
        int e = idx[k];
        expert_swiglu_f32(&routed[e], x, out, w[k], cfg->hidden_size, cfg->inter_size, gbuf, NULL);
        if (stats) {
            stats->total_dispatches++;
            if (e >= 0 && e < 64) stats->expert_hits[e]++;
        }
    }
    if (shared && cfg->n_shared_experts > 0) {
        for (int s = 0; s < cfg->n_shared_experts; s++) {
            expert_swiglu_f32(&shared[s], x, out, 1.0f, cfg->hidden_size, cfg->inter_size, gbuf, NULL);
        }
    }
    if (stats && cfg->n_routed_experts > 0) {
        int E = cfg->n_routed_experts < 64 ? cfg->n_routed_experts : 64;
        uint64_t mx = 0, sum = 0;
        for (int e = 0; e < E; e++) { sum += stats->expert_hits[e]; if (stats->expert_hits[e] > mx) mx = stats->expert_hits[e]; }
        double mean = (double)sum / (double)E;
        stats->load_balance_ratio = mean > 0.0 ? (double)mx / mean : 1.0;
    }
    free(idx); free(w); free(gbuf);
    return HELIX_OK;
}

helix_status_t helix_moe_plan_placement(int n_experts, uint64_t bytes_per_expert,
                                        uint64_t gpu_budget_bytes,
                                        int* out_gpu_experts, int* out_cpu_experts) {
    if (n_experts <= 0 || bytes_per_expert == 0 || !out_gpu_experts || !out_cpu_experts)
        return HELIX_ERR_INVALID;
    uint64_t fit = gpu_budget_bytes / bytes_per_expert;
    int g = fit > (uint64_t)n_experts ? n_experts : (int)fit;
    *out_gpu_experts = g;
    *out_cpu_experts = n_experts - g;
    return HELIX_OK;
}
