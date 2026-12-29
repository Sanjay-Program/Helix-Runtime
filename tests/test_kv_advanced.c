#include "../src/scheduler/kv_mla.h"
#include "../src/scheduler/kv_prefix.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static void test_prefix_cache(void) {
    helix_prefix_cfg_t cfg = { .max_blocks = 2, .block_tokens = 4, .bytes_per_block = 16 };
    helix_prefix_cache_t* pc = NULL;
    assert(helix_prefix_create(&cfg, &pc) == HELIX_OK);

    int toks_a[4] = { 1, 2, 3, 4 };
    int toks_b[4] = { 5, 6, 7, 8 };
    int toks_c[4] = { 9, 10, 11, 12 };
    uint64_t ha_t1 = helix_prefix_hash(1, 0, toks_a, 4);
    uint64_t ha_t2 = helix_prefix_hash(2, 0, toks_a, 4);
    assert(ha_t1 != ha_t2); /* strict tenant scoping! */

    uint8_t da[16] = { 0xAA }, db[16] = { 0xBB }, dc[16] = { 0xCC };
    assert(helix_prefix_insert(pc, 1, ha_t1, da, 16) == HELIX_OK);
    const void* ptr = NULL; size_t sz = 0;
    assert(helix_prefix_lookup_pin(pc, 2, ha_t1, &ptr, &sz) == 0); /* cross-tenant blocked */
    assert(helix_prefix_lookup_pin(pc, 1, ha_t1, &ptr, &sz) == 1 && *(const uint8_t*)ptr == 0xAA);
    uint64_t hb = helix_prefix_hash(1, ha_t1, toks_b, 4);
    assert(helix_prefix_insert(pc, 1, hb, db, 16) == HELIX_OK);
    /* Evicts unpinned hb, NOT pinned ha_t1! */
    uint64_t hc = helix_prefix_hash(1, hb, toks_c, 4);
    assert(helix_prefix_insert(pc, 1, hc, dc, 16) == HELIX_OK);
    helix_prefix_stats_t st;
    helix_prefix_stats(pc, &st);
    assert(st.evictions == 1 && st.hits == 1 && st.misses == 1 && st.pinned_blocks == 1);
    helix_prefix_unpin(pc, 1, ha_t1);
    helix_prefix_destroy(pc);
    printf("[PASS] kv_prefix (tenant isolation, pin protection, LRU eviction)\n");
}

static void test_mla_cache(void) {
    /* Verify DeepSeek-V3 compression ratio > 50x! */
    helix_mla_cfg_t ds_cfg = {
        .n_layers = 61, .max_ctx = 4096, .n_heads = 128,
        .kv_lora_rank = 512, .nope_dim = 128, .rope_dim = 64, .v_dim = 128
    };
    double ratio = helix_mla_compression_ratio(&ds_cfg);
    assert(ratio > 50.0); /* 128*(128+64+128)/(512+64) = 71.1x! */

    /* Small numerical parity test vs naive 2-pass softmax reference */
    helix_mla_cfg_t cfg = {
        .n_layers = 2, .max_ctx = 8, .n_heads = 4,
        .kv_lora_rank = 8, .nope_dim = 8, .rope_dim = 4, .v_dim = 8
    };
    helix_mla_cache_t* mc = NULL;
    assert(helix_mla_create(&cfg, &mc) == HELIX_OK);
    float c_kv[5][8], k_pe[5][4];
    for (int t = 0; t < 5; t++) {
        for (int i = 0; i < 8; i++) c_kv[t][i] = sinf((float)(t * 13 + i) * 0.2f);
        for (int i = 0; i < 4; i++) k_pe[t][i] = cosf((float)(t * 7 + i) * 0.3f);
        assert(helix_mla_store(mc, 1, t, c_kv[t], k_pe[t]) == HELIX_OK);
    }
    float qn[8], qp[4], out[8], ref[8] = {0};
    for (int i = 0; i < 8; i++) qn[i] = 0.25f * (float)(i + 1);
    for (int i = 0; i < 4; i++) qp[i] = -0.3f * (float)(i + 1);
    float scale = 1.0f / sqrtf(12.0f);
    assert(helix_mla_attend_latent(mc, 1, 5, qn, qp, scale, out) == HELIX_OK);

    float sc[5], mx = -1e30f, sum = 0.0f;
    for (int t = 0; t < 5; t++) {
        float d = 0.0f;
        for (int i = 0; i < 8; i++) d += qn[i] * c_kv[t][i];
        for (int i = 0; i < 4; i++) d += qp[i] * k_pe[t][i];
        sc[t] = d * scale; if (sc[t] > mx) mx = sc[t];
    }
    for (int t = 0; t < 5; t++) { sc[t] = expf(sc[t] - mx); sum += sc[t]; }
    for (int t = 0; t < 5; t++)
        for (int i = 0; i < 8; i++) ref[i] += (sc[t] / sum) * c_kv[t][i];
    for (int i = 0; i < 8; i++) assert(fabsf(out[i] - ref[i]) < 1e-6f);
    helix_mla_destroy(mc);
    printf("[PASS] kv_mla (DeepSeek-V3 compression=%.1fx, online-softmax parity <1e-6)\n", ratio);
}

int main(void) {
    test_prefix_cache();
    test_mla_cache();
    return 0;
}
