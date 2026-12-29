#include "../src/moe/moe_engine.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

static void fill_w(float* w, int n, float s) {
    for (int i = 0; i < n; i++) w[i] = sinf((float)(i + 1) * s) * 0.25f;
}

int main(void) {
    enum { H = 4, I = 6, E = 4 };
    float rw[E * H], x[H] = { 0.5f, -0.3f, 0.8f, 0.2f };
    fill_w(rw, E * H, 0.7f);

    /* 1. Mixtral-style softmax top-2 routing + renorm */
    helix_moe_cfg_t mx_cfg = {
        .hidden_size = H, .inter_size = I, .n_routed_experts = E,
        .n_shared_experts = 0, .top_k = 2, .renorm_weights = 1,
        .route_scale = 1.0f, .gate_kind = HELIX_MOE_GATE_SOFTMAX
    };
    int idx[2] = {0}; float wt[2] = {0};
    assert(helix_moe_route_one(&mx_cfg, rw, NULL, x, idx, wt) == HELIX_OK);
    assert(idx[0] != idx[1]);
    assert(fabsf((wt[0] + wt[1]) - 1.0f) < 1e-6f);

    /* 2. DeepSeek-V3 style sigmoid + bias selection (bias does NOT alter weight value) */
    float bias[4] = { -10.0f, 10.0f, -10.0f, 10.0f };
    helix_moe_cfg_t ds_cfg = {
        .hidden_size = H, .inter_size = I, .n_routed_experts = E,
        .n_shared_experts = 1, .top_k = 2, .renorm_weights = 1,
        .route_scale = 2.5f, .gate_kind = HELIX_MOE_GATE_SIGMOID
    };
    assert(helix_moe_route_one(&ds_cfg, rw, bias, x, idx, wt) == HELIX_OK);
    assert((idx[0] == 1 && idx[1] == 3) || (idx[0] == 3 && idx[1] == 1));
    assert(fabsf((wt[0] + wt[1]) - 2.5f) < 1e-5f);

    /* 3. End-to-end MoE forward with routed + shared expert */
    float g[E][I * H], u[E][I * H], d[E][H * I], sg[I * H], su[I * H], sd[H * I];
    helix_moe_expert_f32_t routed[E];
    for (int e = 0; e < E; e++) {
        fill_w(g[e], I * H, 0.3f + 0.1f * e);
        fill_w(u[e], I * H, 0.5f + 0.1f * e);
        fill_w(d[e], H * I, 0.4f + 0.1f * e);
        routed[e] = (helix_moe_expert_f32_t){ g[e], u[e], d[e] };
    }
    fill_w(sg, I * H, 0.9f); fill_w(su, I * H, 1.1f); fill_w(sd, H * I, 0.6f);
    helix_moe_expert_f32_t shared[1] = { { sg, su, sd } };

    float out_r[H], out_rs[H];
    helix_moe_stats_t st; memset(&st, 0, sizeof(st));
    assert(helix_moe_forward_one_f32(&ds_cfg, rw, bias, routed, NULL, x, out_r, &st) == HELIX_OK);
    assert(helix_moe_forward_one_f32(&ds_cfg, rw, bias, routed, shared, x, out_rs, &st) == HELIX_OK);
    float diff = 0.0f;
    for (int i = 0; i < H; i++) diff += fabsf(out_rs[i] - out_r[i]);
    assert(diff > 1e-5f); /* shared expert contributed non-zero signal */
    assert(st.total_dispatches == 4 && st.load_balance_ratio > 1.0);

    /* 4. Expert placement admission (256 experts x 64 MiB on 4 GiB VRAM -> 64 GPU + 192 CPU) */
    int ng = 0, nc = 0;
    assert(helix_moe_plan_placement(256, 64ULL * 1024 * 1024, 4ULL * 1024 * 1024 * 1024, &ng, &nc) == HELIX_OK);
    assert(ng == 64 && nc == 192);

    printf("[PASS] moe_engine (Mixtral softmax top-2, DeepSeek sigmoid+bias+shared, placement 64/192)\n");
    return 0;
}
