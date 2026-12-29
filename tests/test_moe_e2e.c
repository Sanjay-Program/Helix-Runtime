#include "../src/model/moe_runner.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

static void run_one(helix_moe_model_kind_t kind, const char* label, int n_shared) {
    helix_moe_model_cfg_t cfg = {
        .kind = kind, .n_layers = 2, .vocab_size = 32, .hidden_size = 16,
        .inter_size = 24, .n_heads = 4, .head_dim = 4,
        .kv_lora_rank = 6, .rope_dim = 4,
        .n_routed_experts = 8, .n_shared_experts = n_shared,
        .top_k = 2, .max_ctx = 16, .rms_norm_eps = 1e-6f
    };
    helix_moe_model_t* m = NULL;
    assert(helix_moe_model_create_synthetic(&cfg, 123u, &m) == HELIX_OK);
    int prompt[3] = { 2, 7, 15 };
    int g1[4] = {0}, g2[4] = {0};
    size_t n1 = 0, n2 = 0;
    assert(helix_moe_model_generate_greedy(m, prompt, 3, 4, g1, &n1) == HELIX_OK);
    assert(helix_moe_model_generate_greedy(m, prompt, 3, 4, g2, &n2) == HELIX_OK);
    assert(n1 == 4 && memcmp(g1, g2, sizeof(g1)) == 0);
    const float* lg = NULL;
    helix_moe_model_reset(m);
    assert(helix_moe_model_forward(m, 2, 0, &lg) == HELIX_OK);
    for (int v = 0; v < 32; v++) assert(isfinite(lg[v]));

    const helix_moe_stats_t* st = helix_moe_model_stats(m);
    assert(st->total_dispatches > 0);
    printf("[PASS] moe_runner %-14s kv_bytes=%llu dispatches=%llu balance=%.2f gen=[%d,%d,%d,%d]\n",
           label, (unsigned long long)helix_moe_model_kv_bytes(m),
           (unsigned long long)st->total_dispatches, st->load_balance_ratio,
           g1[0], g1[1], g1[2], g1[3]);
    helix_moe_model_destroy(m);
}

int main(void) {
    run_one(HELIX_MOE_MODEL_MIXTRAL,     "Mixtral-GQA",  0);
    run_one(HELIX_MOE_MODEL_DEEPSEEK_V3, "DeepSeek-MLA", 1);
    return 0;
}
