#include "helix/runtime.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(expr) do { \
    if (!(expr)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr); \
        return 1; \
    } \
} while (0)

int main(void) {
    CHECK(helix_abi_version() == HELIX_ABI_VERSION);
    CHECK(helix_version_string() && strlen(helix_version_string()) > 0);
    CHECK(strcmp(helix_strerror(HELIX_OK), "ok") == 0);
    CHECK(strcmp(helix_strerror(HELIX_ERR_CANCELLED), "operation cancelled") == 0);

    helix_cpu_caps_t caps;
    helix_cpu_detect(&caps);
    CHECK(caps.n_cpus >= 1);
    CHECK(caps.arch[0] != '\0');
    const helix_backend_desc_t* blist = NULL;
    size_t bn = helix_backend_list(&blist);
    CHECK(bn >= 4 && blist != NULL);
    CHECK(blist[0].id == HELIX_BACKEND_SCALAR && blist[0].available == 1 && blist[0].is_reference == 1);

    helix_cancel_token_t ctok;
    helix_cancel_init(&ctok);
    CHECK(!helix_cancel_is_set(&ctok));
    helix_cancel_set(&ctok);
    CHECK(helix_cancel_is_set(&ctok));

    helix_runtime_t* rt = NULL;
    char err[256] = {0};
    CHECK(helix_runtime_create(&rt, err, sizeof(err)) == HELIX_OK);
    CHECK(helix_model_load(rt, NULL, NULL, NULL, err, sizeof(err)) == HELIX_ERR_INVALID);
    helix_model_t* bad = NULL;
    CHECK(helix_model_load(rt, "/nonexistent/model.gguf", NULL, &bad, err, sizeof(err)) != HELIX_OK);
    CHECK(helix_runtime_last_error(rt)[0] != '\0');

    const char* path = "models/qwen3-0.6b/model.gguf";
    FILE* f = fopen(path, "rb");
    if (f) {
        fclose(f);
        helix_load_opts_t lo = {
            .ctx_size = 512, .n_threads = 2, .batch_size = 32,
            .kv_type = HELIX_KV_F16, .attn_mode = HELIX_ATTN_ONLINE
        };
        helix_model_t* m = NULL;
        CHECK(helix_model_load(rt, path, &lo, &m, err, sizeof(err)) == HELIX_OK);
        helix_model_info_t info = {0};
        CHECK(helix_model_info(m, &info) == HELIX_OK);
        CHECK(strcmp(info.arch, "qwen3") == 0 && info.n_layers == 28 && info.vocab_size > 100000);
        helix_mem_stats_t ms = {0};
        CHECK(helix_model_mem_stats(m, &ms) == HELIX_OK);
        CHECK(ms.kv_allocated_bytes < ms.kv_reserved_bytes);

        helix_ctx_t* ctx = NULL;
        CHECK(helix_ctx_create(m, &ctx) == HELIX_OK);
        CHECK(helix_model_refcount(m) == 1);
        CHECK(helix_model_unload(m) == HELIX_ERR_BUSY);

        int ids[64]; size_t n = 0;
        CHECK(helix_tokenize(m, "Hello", 0, ids, 64, &n) == HELIX_OK && n > 0);
        const float* logits = NULL;
        CHECK(helix_prefill(ctx, ids, n, &ctok, &logits) == HELIX_ERR_CANCELLED);
        helix_cancel_init(&ctok);
        CHECK(helix_prefill(ctx, ids, n, &ctok, &logits) == HELIX_OK && logits != NULL);
        helix_sample_opts_t so = { .temperature = 0.0f };
        uint64_t rng = 42;
        int next = helix_sample(logits, info.vocab_size, &so, &rng);
        CHECK(next >= 0 && next < info.vocab_size);
        CHECK(helix_decode(ctx, next, helix_ctx_pos(ctx), &ctok, &logits) == HELIX_OK);

        helix_ctx_destroy(ctx);
        CHECK(helix_model_refcount(m) == 0);
        CHECK(helix_model_unload(m) == HELIX_OK);
        printf("test_helix_api: PASS (with Qwen3-0.6B live inference, arch=%s, backend=%s)\n",
               caps.arch, helix_backend_name(caps.recommended_backend));
    } else {
        printf("test_helix_api: PASS (no local model fixture, ABI-only, arch=%s)\n", caps.arch);
    }

    helix_runtime_destroy(rt);
    return 0;
}
