/*
 * Standalone external reference logit dumper (links ONLY to external libllama.so,
 * NEVER linked into Helix!). Used by tests/reference/compare_llamacpp_logits.py.
 */
#include "llama.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int parse_csv(const char* s, llama_token* out, int cap) {
    int n = 0;
    const char* p = s;
    while (*p && n < cap) {
        char* end = NULL;
        long v = strtol(p, &end, 10);
        if (end == p) break;
        out[n++] = (llama_token)v;
        p = end;
        while (*p == ',' || *p == ' ') p++;
    }
    return n;
}

int main(int argc, char** argv) {
    if (argc < 5) {
        fprintf(stderr, "Usage: %s MODEL.gguf TOKENS_CSV OUT_LOGITS.bin N_THREADS [N_GEN_GREEDY]\n", argv[0]);
        return 1;
    }
    const char* model_path = argv[1];
    const char* tok_csv = argv[2];
    const char* out_path = argv[3];
    int n_threads = atoi(argv[4]);
    int n_gen = argc >= 6 ? atoi(argv[5]) : 0;

    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    struct llama_model* model = llama_model_load_from_file(model_path, mp);
    if (!model) { fprintf(stderr, "failed to load model\n"); return 1; }

    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = 512;
    cp.n_threads = n_threads;
    cp.n_threads_batch = n_threads;
    struct llama_context* ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "failed to create context\n"); return 1; }

    const struct llama_vocab* vocab = llama_model_get_vocab(model);
    int n_vocab = llama_vocab_n_tokens(vocab);

    llama_token toks[512];
    int n_tok = parse_csv(tok_csv, toks, 512);
    if (n_tok <= 0) { fprintf(stderr, "empty tokens\n"); return 1; }

    struct llama_batch batch = llama_batch_get_one(toks, n_tok);
    if (llama_decode(ctx, batch) != 0) { fprintf(stderr, "llama_decode failed\n"); return 1; }

    float* logits = llama_get_logits_ith(ctx, n_tok - 1);
    FILE* f = fopen(out_path, "wb");
    if (!f) { fprintf(stderr, "cannot open %s\n", out_path); return 1; }
    fwrite(logits, sizeof(float), (size_t)n_vocab, f);
    fclose(f);

    if (n_gen > 0) {
        printf("GREEDY:");
        for (int g = 0; g < n_gen; g++) {
            float* lg = (g == 0) ? logits : llama_get_logits_ith(ctx, 0);
            int best = 0; float bv = lg[0];
            for (int i = 1; i < n_vocab; i++) if (lg[i] > bv) { bv = lg[i]; best = i; }
            printf("%s%d", g ? "," : " ", best);
            if (g + 1 < n_gen) {
                llama_token nt = best;
                struct llama_batch nb = llama_batch_get_one(&nt, 1);
                if (llama_decode(ctx, nb) != 0) break;
            }
        }
        printf("\n");
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
