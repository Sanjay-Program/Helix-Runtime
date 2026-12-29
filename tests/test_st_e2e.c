#define _POSIX_C_SOURCE 200809L
#include "../src/model/st_runner.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct { char name[128]; uint64_t r, c; int rank; float* data; } t_entry_t;

static void fill_det(float* d, size_t n, float seed) {
    for (size_t i = 0; i < n; i++) d[i] = sinf((float)(i + 1) * seed) * 0.25f;
}

static uint16_t f32_to_bf16(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    return (uint16_t)(u >> 16);
}

static void write_sharded_ckpt(const char* prefix, const char* model_type,
                               int n_layers, int H, int I, int nh, int nkv, int hd, int V,
                               int qk_norm, int tied, int as_bf16,
                               char* out_idx, size_t idx_cap, char* out_cfg, size_t cfg_cap) {
    t_entry_t ts[64];
    int nt = 0;
    auto_add:; (void)0;
#define ADD2(nm, rr, cc, sd) do { \
    snprintf(ts[nt].name, 128, "%s", nm); ts[nt].r = (rr); ts[nt].c = (cc); ts[nt].rank = 2; \
    ts[nt].data = (float*)malloc((size_t)(rr)*(cc)*4); fill_det(ts[nt].data, (size_t)(rr)*(cc), sd); nt++; \
} while (0)
#define ADD1(nm, rr, sd) do { \
    snprintf(ts[nt].name, 128, "%s", nm); ts[nt].r = (rr); ts[nt].c = 0; ts[nt].rank = 1; \
    ts[nt].data = (float*)malloc((size_t)(rr)*4); \
    for (size_t i = 0; i < (size_t)(rr); i++) ts[nt].data[i] = 0.9f + 0.1f * cosf((float)i * sd); nt++; \
} while (0)
    int qd = nh * hd, kvd = nkv * hd;
    ADD2("model.embed_tokens.weight", V, H, 0.31f);
    ADD1("model.norm.weight", H, 0.11f);
    if (!tied) ADD2("lm_head.weight", V, H, 0.53f);
    for (int l = 0; l < n_layers; l++) {
        char nm[128]; float s = 0.17f * (l + 1);
        snprintf(nm, 128, "model.layers.%d.input_layernorm.weight", l); ADD1(nm, H, s + 0.01f);
        snprintf(nm, 128, "model.layers.%d.self_attn.q_proj.weight", l); ADD2(nm, qd, H, s + 0.02f);
        snprintf(nm, 128, "model.layers.%d.self_attn.k_proj.weight", l); ADD2(nm, kvd, H, s + 0.03f);
        snprintf(nm, 128, "model.layers.%d.self_attn.v_proj.weight", l); ADD2(nm, kvd, H, s + 0.04f);
        if (qk_norm) {
            snprintf(nm, 128, "model.layers.%d.self_attn.q_norm.weight", l); ADD1(nm, hd, s + 0.05f);
            snprintf(nm, 128, "model.layers.%d.self_attn.k_norm.weight", l); ADD1(nm, hd, s + 0.06f);
        }
        snprintf(nm, 128, "model.layers.%d.self_attn.o_proj.weight", l); ADD2(nm, H, qd, s + 0.07f);
        snprintf(nm, 128, "model.layers.%d.post_attention_layernorm.weight", l); ADD1(nm, H, s + 0.08f);
        snprintf(nm, 128, "model.layers.%d.mlp.gate_proj.weight", l); ADD2(nm, I, H, s + 0.09f);
        snprintf(nm, 128, "model.layers.%d.mlp.up_proj.weight", l); ADD2(nm, I, H, s + 0.10f);
        snprintf(nm, 128, "model.layers.%d.mlp.down_proj.weight", l); ADD2(nm, H, I, s + 0.11f);
    }
#undef ADD1
#undef ADD2

    /* Split across 2 Safetensors shards! */
    int split = nt / 2;
    char s1[256], s2[256], b1[128], b2[128];
    snprintf(s1, sizeof(s1), "/tmp/%s-00001-of-00002.safetensors", prefix);
    snprintf(s2, sizeof(s2), "/tmp/%s-00002-of-00002.safetensors", prefix);
    snprintf(b1, sizeof(b1), "%s-00001-of-00002.safetensors", prefix);
    snprintf(b2, sizeof(b2), "%s-00002-of-00002.safetensors", prefix);
    snprintf(out_idx, idx_cap, "/tmp/%s.safetensors.index.json", prefix);
    snprintf(out_cfg, cfg_cap, "/tmp/%s.config.json", prefix);

    for (int sh = 0; sh < 2; sh++) {
        int lo = (sh == 0) ? 0 : split, hi = (sh == 0) ? split : nt;
        char hdr[16384]; size_t hp = 0; hp += snprintf(hdr + hp, sizeof(hdr) - hp, "{");
        size_t esz = as_bf16 ? 2 : 4;
        uint64_t off = 0;
        for (int i = lo; i < hi; i++) {
            uint64_t ne = (ts[i].rank == 1) ? ts[i].r : (ts[i].r * ts[i].c);
            uint64_t nb = ne * esz;
            if (i > lo) hp += snprintf(hdr + hp, sizeof(hdr) - hp, ",");
            if (ts[i].rank == 1)
                hp += snprintf(hdr + hp, sizeof(hdr) - hp, "\"%s\":{\"dtype\":\"%s\",\"shape\":[%llu],\"data_offsets\":[%llu,%llu]}",
                               ts[i].name, as_bf16 ? "BF16" : "F32", (unsigned long long)ts[i].r,
                               (unsigned long long)off, (unsigned long long)(off + nb));
            else
                hp += snprintf(hdr + hp, sizeof(hdr) - hp, "\"%s\":{\"dtype\":\"%s\",\"shape\":[%llu,%llu],\"data_offsets\":[%llu,%llu]}",
                               ts[i].name, as_bf16 ? "BF16" : "F32", (unsigned long long)ts[i].r, (unsigned long long)ts[i].c,
                               (unsigned long long)off, (unsigned long long)(off + nb));
            off += nb;
        }
        hp += snprintf(hdr + hp, sizeof(hdr) - hp, "}");
        FILE* f = fopen(sh == 0 ? s1 : s2, "wb");
        assert(f);
        uint64_t hl = (uint64_t)hp;
        assert(fwrite(&hl, 8, 1, f) == 1);
        assert(fwrite(hdr, 1, hp, f) == hp);
        for (int i = lo; i < hi; i++) {
            size_t ne = (size_t)((ts[i].rank == 1) ? ts[i].r : (ts[i].r * ts[i].c));
            if (as_bf16) {
                for (size_t k = 0; k < ne; k++) { uint16_t bf = f32_to_bf16(ts[i].data[k]); assert(fwrite(&bf, 2, 1, f) == 1); }
            } else {
                assert(fwrite(ts[i].data, 4, ne, f) == ne);
            }
            free(ts[i].data);
        }
        fclose(f);
    }

    FILE* jf = fopen(out_idx, "wb"); assert(jf);
    fprintf(jf, "{\"metadata\":{},\"weight_map\":{");
    for (int i = 0; i < nt; i++) {
        fprintf(jf, "%s\"%s\":\"%s\"", i > 0 ? "," : "", ts[i].name, i < split ? b1 : b2);
    }
    fprintf(jf, "}}");
    fclose(jf);

    FILE* cf = fopen(out_cfg, "wb"); assert(cf);
    fprintf(cf,
        "{\"model_type\":\"%s\",\"num_hidden_layers\":%d,\"hidden_size\":%d,\"intermediate_size\":%d,"
        "\"num_attention_heads\":%d,\"num_key_value_heads\":%d,\"head_dim\":%d,\"vocab_size\":%d,"
        "\"max_position_embeddings\":32,\"rms_norm_eps\":1e-6,\"rope_theta\":10000.0,\"tie_word_embeddings\":%s}",
        model_type, n_layers, H, I, nh, nkv, hd, V, tied ? "true" : "false");
    fclose(cf);
}

static void cleanup_prefix(const char* prefix) {
    char p[256];
    snprintf(p, sizeof(p), "/tmp/%s-00001-of-00002.safetensors", prefix); unlink(p);
    snprintf(p, sizeof(p), "/tmp/%s-00002-of-00002.safetensors", prefix); unlink(p);
    snprintf(p, sizeof(p), "/tmp/%s.safetensors.index.json", prefix); unlink(p);
    snprintf(p, sizeof(p), "/tmp/%s.config.json", prefix); unlink(p);
}

static void run_arch_test(const char* arch, int qk_norm, int tied, int as_bf16) {
    char prefix[64], idx[256], cfg[256], err[256] = {0};
    snprintf(prefix, sizeof(prefix), "helix51_%s_%s", arch, as_bf16 ? "bf16" : "f32");
    write_sharded_ckpt(prefix, arch, 2, 16, 24, 4, 2, 4, 32, qk_norm, tied, as_bf16, idx, sizeof(idx), cfg, sizeof(cfg));

    helix_st_model_t* m = NULL;
    assert(helix_st_load(idx, cfg, 32, &m, err, sizeof(err)) == HELIX_OK);
    assert(helix_st_missing_tensors(m) == 0);
    assert(strcmp(helix_st_arch(m)->id, arch) == 0);

    int prompt[3] = { 1, 5, 11 };
    int gen[4] = {0};
    size_t n_gen = 0;
    assert(helix_st_generate_greedy(m, prompt, 3, 4, gen, &n_gen) == HELIX_OK);
    assert(n_gen == 4);
    for (size_t i = 0; i < n_gen; i++) assert(gen[i] >= 0 && gen[i] < 32);

    /* Repeatability check: reset + rerun produces bit-identical tokens! */
    int gen2[4] = {0};
    size_t n_gen2 = 0;
    assert(helix_st_generate_greedy(m, prompt, 3, 4, gen2, &n_gen2) == HELIX_OK);
    assert(memcmp(gen, gen2, sizeof(gen)) == 0);

    /* Output logits must be finite */
    const float* lg = NULL;
    helix_st_reset(m);
    assert(helix_st_forward(m, 1, 0, &lg) == HELIX_OK);
    for (int v = 0; v < 32; v++) assert(isfinite(lg[v]));

    helix_st_destroy(m);
    cleanup_prefix(prefix);
    printf("[PASS] st_runner 2-shard %-7s %-4s (tied=%d, qk_norm=%d): gen=[%d,%d,%d,%d]\n",
           arch, as_bf16 ? "BF16" : "F32", tied, qk_norm, gen[0], gen[1], gen[2], gen[3]);
}

int main(void) {
    run_arch_test("llama",   0, 0, 0);
    run_arch_test("mistral", 0, 0, 1);
    run_arch_test("qwen3",   1, 1, 0);

    /* Negative check: unsupported architecture rejected explicitly! */
    const char* bad_cfg = "/tmp/helix51_bad_arch.config.json";
    FILE* f = fopen(bad_cfg, "wb"); assert(f);
    fprintf(f, "{\"model_type\":\"gemma2\",\"num_hidden_layers\":1,\"hidden_size\":16,\"intermediate_size\":16,\"num_attention_heads\":2,\"num_key_value_heads\":2,\"head_dim\":8,\"vocab_size\":16}");
    fclose(f);
    helix_st_model_t* m = NULL; char err[192] = {0};
    assert(helix_st_load("/tmp/unused", bad_cfg, 16, &m, err, sizeof(err)) == HELIX_ERR_UNSUPPORTED);
    unlink(bad_cfg);
    printf("[PASS] st_runner rejects unsupported arch cleanly\n");
    return 0;
}
