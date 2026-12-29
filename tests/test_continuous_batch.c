#define _POSIX_C_SOURCE 200809L
#include "bdna_qwen3.h"
#include "../src/platform/helix_batch_engine.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        return 1; \
    } \
} while (0)

static double cosine_sim(const float* a, const float* b, int n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int i = 0; i < n; i++) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
    return (na > 0.0 && nb > 0.0) ? dot / (sqrt(na) * sqrt(nb)) : 0.0;
}

static int argmax(const float* v, int n) {
    int bi = 0; float bv = v[0];
    for (int i = 1; i < n; i++) if (v[i] > bv) { bv = v[i]; bi = i; }
    return bi;
}

int main(int argc, char** argv) {
    const char* model_path = argc > 1 ? argv[1] : "models/qwen3-0.6b/model.gguf";
    if (access(model_path, R_OK) != 0) {
        printf("test_continuous_batch SKIP (no model at %s)\n", model_path);
        return 0;
    }

    char err[256] = {0};
    bdna_qwen3_load_opts_t lo = {
        .ctx_size = 512, .n_threads = 4, .batch_size = 32,
        .kv_type = BDNA_KV_F16, .attn_mode = BDNA_ATTN_ONLINE
    };
    bdna_qwen3_model_t* m = NULL;
    CHECK(bdna_qwen3_load(model_path, &lo, &m, err, sizeof(err)) == BDNA_OK);
    const bdna_qwen3_config_t* cfg = bdna_qwen3_config(m);
    const bdna_qwen3_tokenizer_t* tok = bdna_qwen3_tokenizer(m);
    int V = cfg->vocab_size;

    /* Prepare 4 distinct prompts with different lengths */
    const char* prompts[4] = {
        "<|im_start|>user\nWhat is 2 + 2?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        "<|im_start|>user\nWhat is the capital of Japan? One word.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        "<|im_start|>user\nOpposite of hot? One word.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        "<|im_start|>user\nName the first three prime numbers separated by commas.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    };
    int pids[4][128];
    size_t plen[4] = {0};
    float* ref_logits[4];
    int ref_gen[4][16];
    int ref_n[4] = {0};

    /* 1. Compute single-sequence reference logits & 12-token greedy generations */
    bdna_qwen3_sample_opts_t greedy = { .temperature = 0.0f };
    for (int s = 0; s < 4; s++) {
        CHECK(bdna_qwen3_tokenizer_encode(tok, prompts[s], 1, pids[s], 128, &plen[s]) == BDNA_OK);
        ref_logits[s] = (float*)malloc((size_t)V * sizeof(float));
        CHECK(ref_logits[s] != NULL);
        bdna_qwen3_reset(m);
        const float* lg = NULL;
        CHECK(bdna_qwen3_prefill(m, pids[s], plen[s], &lg) == BDNA_OK);
        memcpy(ref_logits[s], lg, (size_t)V * sizeof(float));
        for (int k = 0; k < 12; k++) {
            int nid = bdna_qwen3_sample(lg, V, &greedy, NULL);
            if (bdna_qwen3_tokenizer_is_special_stop(tok, nid)) break;
            ref_gen[s][ref_n[s]++] = nid;
            if (k + 1 < 12) CHECK(bdna_qwen3_forward(m, nid, bdna_qwen3_pos(m), &lg) == BDNA_OK);
        }
    }

    /* 2. Test direct bdna_qwen3_step_batch() across 4 distinct sequences simultaneously! */
    bdna_qwen3_seq_t* seqs[4];
    for (int s = 0; s < 4; s++) {
        CHECK(bdna_qwen3_seq_create(m, (uint64_t)(s + 1), (uint64_t)(100 + s), 256, &seqs[s]) == BDNA_OK);
    }

    /* Duplicate (seq, pos) guard must reject invalid batch! */
    bdna_qwen3_batch_item_t dup_items[2] = {
        { seqs[0], pids[0][0], 0, 0 },
        { seqs[0], pids[0][0], 0, 0 }
    };
    CHECK(bdna_qwen3_step_batch(m, dup_items, 2, NULL) == BDNA_ERR_INVALID);

    /* Mixed prefill across all 4 sequences (chunked to fit batch_size=32) */
    size_t done[4] = {0};
    float* batch_logits = (float*)malloc(4 * (size_t)V * sizeof(float));
    float* got_logits[4];
    for (int s = 0; s < 4; s++) got_logits[s] = (float*)calloc((size_t)V, sizeof(float));
    int got_first[4] = {0};

    while (done[0] < plen[0] || done[1] < plen[1] || done[2] < plen[2] || done[3] < plen[3]) {
        bdna_qwen3_batch_item_t items[32];
        int owners[4];
        size_t n_it = 0, n_lg = 0;
        for (int s = 0; s < 4 && n_it < 32; s++) {
            size_t rem = plen[s] - done[s];
            if (rem == 0) continue;
            size_t take = rem > 8 ? 8 : rem;
            if (take > 32 - n_it) take = 32 - n_it;
            for (size_t k = 0; k < take; k++) {
                int last = (done[s] + k + 1 == plen[s]);
                items[n_it].seq = seqs[s];
                items[n_it].token_id = pids[s][done[s] + k];
                items[n_it].pos = (int)(done[s] + k);
                items[n_it].want_logits = last;
                if (last) owners[n_lg++] = s;
                n_it++;
            }
            done[s] += take;
        }
        CHECK(bdna_qwen3_step_batch(m, items, n_it, n_lg ? batch_logits : NULL) == BDNA_OK);
        for (size_t w = 0; w < n_lg; w++) {
            int s = owners[w];
            memcpy(got_logits[s], batch_logits + w * (size_t)V, (size_t)V * sizeof(float));
            got_first[s] = 1;
        }
    }

    for (int s = 0; s < 4; s++) {
        CHECK(got_first[s] == 1);
        double cos = cosine_sim(ref_logits[s], got_logits[s], V);
        int r1 = argmax(ref_logits[s], V), g1 = argmax(got_logits[s], V);
        printf("  seq=%d prompt_tok=%zu cos=%.6f ref_top1=%d batch_top1=%d\n", s, plen[s], cos, r1, g1);
        CHECK(cos > 0.9999);
        CHECK(r1 == g1);
    }

    /* 3. Now test continuous batch engine (mixed async requests + cancel + zero leakage)! */
    helix_cb_cfg_t ccfg = { .max_active = 4, .max_queue = 8, .prefill_chunk = 8 };
    helix_cb_engine_t* eng = NULL;
    CHECK(helix_cb_create(m, &ccfg, &eng) == HELIX_OK);

    helix_cb_req_t* reqs[4];
    for (int s = 0; s < 4; s++) {
        CHECK(helix_cb_submit(eng, (uint64_t)(s + 1), pids[s], plen[s], 12, &greedy, 42 + (uint64_t)s, NULL, &reqs[s]) == HELIX_OK);
    }
    int exact_matches = 0;
    for (int s = 0; s < 4; s++) {
        int tok_id = 0, got[16], gn = 0;
        helix_cb_finish_t fin = HELIX_CB_FINISH_NONE;
        while (helix_cb_next_token(reqs[s], &tok_id, &fin)) {
            if (gn < 16) got[gn++] = tok_id;
        }
        int same = (gn == ref_n[s]);
        for (int k = 0; k < gn && same; k++) if (got[k] != ref_gen[s][k]) same = 0;
        if (same) exact_matches++;
        printf("  cb_seq=%d ref_n=%d got_n=%d exact=%d fin=%d\n", s, ref_n[s], gn, same, (int)fin);
        if (!same) {
            printf("    ref:"); for (int k = 0; k < ref_n[s]; k++) printf(" %d", ref_gen[s][k]); printf("\n");
            printf("    got:"); for (int k = 0; k < gn; k++) printf(" %d", got[k]); printf("\n");
        }
        helix_cb_req_release(reqs[s]);
    }
    CHECK(exact_matches == 4);

    /* Simultaneous cancellation safety */
    helix_cancel_token_t ctok;
    helix_cancel_init(&ctok);
    helix_cb_req_t* creq = NULL;
    CHECK(helix_cb_submit(eng, 99, pids[0], plen[0], 32, &greedy, 7, &ctok, &creq) == HELIX_OK);
    helix_cancel_set(&ctok);
    helix_cb_req_cancel(creq);
    int dummy_tok = 0;
    helix_cb_finish_t cfin = HELIX_CB_FINISH_NONE;
    while (helix_cb_next_token(creq, &dummy_tok, &cfin)) {}
    helix_cb_req_release(creq);

    helix_cb_stats_t st;
    helix_cb_stats(eng, &st);
    printf("  cb_stats batches=%llu tokens=%llu max_batch=%d kv_active=%llu peak_kv=%llu completed=%llu cancelled=%llu\n",
           (unsigned long long)st.batches_run, (unsigned long long)st.batch_tokens_total,
           st.max_batch_seen, (unsigned long long)st.kv_bytes_active,
           (unsigned long long)st.peak_kv_bytes, (unsigned long long)st.completed_total,
           (unsigned long long)st.cancelled_total);
    CHECK(st.max_batch_seen >= 2);
    CHECK(st.kv_bytes_active == 0);
    CHECK(st.active_seqs == 0);

    helix_cb_destroy(eng);
    for (int s = 0; s < 4; s++) {
        bdna_qwen3_seq_destroy(seqs[s]);
        free(ref_logits[s]);
        free(got_logits[s]);
    }
    free(batch_logits);
    bdna_qwen3_destroy(m);
    printf("test_continuous_batch PASS (4/4 exact greedy parity, cos>0.9999, cancel+zero-kv-leak verified)\n");
    return 0;
}
