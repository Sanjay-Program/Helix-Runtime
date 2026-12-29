#define _POSIX_C_SOURCE 200809L
#include "helix/runtime.h"
#include "bdna.h"
#include "bdna_qwen3.h"
#include "bdna_qwen_quant.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#if defined(__aarch64__) && defined(__linux__)
#include <sys/auxv.h>
#include <asm/hwcap.h>
#endif

struct helix_runtime {
    pthread_mutex_t mu;
    char last_err[256];
};

struct helix_model {
    bdna_qwen3_model_t* inner;
    char model_path[512];
    _Atomic int refcount;
    pthread_mutex_t exec_mu; /* serializes shared KV/scratch on one underlying model */
    helix_backend_t active_backend;
};

struct helix_ctx {
    helix_model_t* model;
    int pos;
};

static helix_status_t map_status(bdna_status_t st) {
    switch (st) {
        case BDNA_OK:              return HELIX_OK;
        case BDNA_ERR_INVALID:     return HELIX_ERR_INVALID;
        case BDNA_ERR_NOMEM:       return HELIX_ERR_NOMEM;
        case BDNA_ERR_IO:          return HELIX_ERR_IO;
        case BDNA_ERR_CORRUPT:     return HELIX_ERR_CORRUPT;
        case BDNA_ERR_UNSUPPORTED: return HELIX_ERR_UNSUPPORTED;
        default:                   return HELIX_ERR_INVALID;
    }
}

static bdna_qkernel_mode_t map_backend(helix_backend_t b) {
    switch (b) {
        case HELIX_BACKEND_SCALAR:      return BDNA_QKERNEL_SCALAR;
        case HELIX_BACKEND_AVX2_F32:    return BDNA_QKERNEL_AVX2_F32;
        case HELIX_BACKEND_AVX2_I8:     return BDNA_QKERNEL_AVX2_I8;
        case HELIX_BACKEND_AVX512_VNNI: return BDNA_QKERNEL_AVX512_VNNI;
        case HELIX_BACKEND_AUTO:
        default:                        return BDNA_QKERNEL_AUTO;
    }
}

static helix_backend_t unmap_backend(bdna_qkernel_mode_t m) {
    switch (m) {
        case BDNA_QKERNEL_SCALAR:      return HELIX_BACKEND_SCALAR;
        case BDNA_QKERNEL_AVX2_F32:    return HELIX_BACKEND_AVX2_F32;
        case BDNA_QKERNEL_AVX2_I8:     return HELIX_BACKEND_AVX2_I8;
        case BDNA_QKERNEL_AVX512_VNNI: return HELIX_BACKEND_AVX512_VNNI;
        default:                       return HELIX_BACKEND_AUTO;
    }
}

const char* helix_version_string(void) { return HELIX_VERSION_STRING; }
int helix_abi_version(void) { return HELIX_ABI_VERSION; }

const char* helix_strerror(helix_status_t st) {
    switch (st) {
        case HELIX_OK:              return "ok";
        case HELIX_ERR_INVALID:     return "invalid argument";
        case HELIX_ERR_NOMEM:       return "out of memory";
        case HELIX_ERR_IO:          return "i/o error";
        case HELIX_ERR_CORRUPT:     return "corrupt or malformed input";
        case HELIX_ERR_UNSUPPORTED: return "unsupported backend or architecture";
        case HELIX_ERR_CANCELLED:   return "operation cancelled";
        case HELIX_ERR_BUSY:        return "resource busy or queue full";
        case HELIX_ERR_OVERFLOW:    return "context or buffer overflow";
        default:                    return "unknown error";
    }
}

const char* helix_backend_name(helix_backend_t b) {
    switch (b) {
        case HELIX_BACKEND_AUTO:        return "auto";
        case HELIX_BACKEND_SCALAR:      return "scalar";
        case HELIX_BACKEND_AVX2_F32:    return "avx2-f32";
        case HELIX_BACKEND_AVX2_I8:     return "avx2-i8";
        case HELIX_BACKEND_AVX512_VNNI: return "avx512-vnni";
        case HELIX_BACKEND_ARM_NEON:    return "arm-neon";
        case HELIX_BACKEND_ARM_SVE:     return "arm-sve";
        default:                        return "unknown";
    }
}

void helix_cpu_detect(helix_cpu_caps_t* out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    long nc = sysconf(_SC_NPROCESSORS_ONLN);
    out->n_cpus = (nc > 0) ? (int)nc : 1;

    uint32_t f = bdna_detect_simd();
    snprintf(out->simd_summary, sizeof(out->simd_summary), "%s", bdna_simd_name(f));
#if defined(__x86_64__) || defined(_M_X64)
    snprintf(out->arch, sizeof(out->arch), "x86_64");
    out->has_avx2        = (f & BDNA_SIMD_AVX2) != 0;
    out->has_fma         = (f & BDNA_SIMD_FMA) != 0;
    out->has_f16c        = out->has_avx2; /* checked alongside AVX2+AVX-512 on Tiger Lake */
    out->has_avx512f     = (f & BDNA_SIMD_AVX512F) != 0;
    out->has_avx512_vnni = bdna_ggml_quant_vnni_enabled();
    if (out->has_avx512_vnni) out->recommended_backend = HELIX_BACKEND_AVX512_VNNI;
    else if (bdna_ggml_quant_avx2_enabled()) out->recommended_backend = HELIX_BACKEND_AVX2_I8;
    else out->recommended_backend = HELIX_BACKEND_SCALAR;
#elif defined(__aarch64__)
    snprintf(out->arch, sizeof(out->arch), "aarch64");
#if defined(__linux__) && defined(HWCAP_ASIMD)
    unsigned long hc = getauxval(AT_HWCAP);
    out->has_arm_neon = (hc & HWCAP_ASIMD) != 0;
#ifdef HWCAP_SVE
    out->has_arm_sve  = (hc & HWCAP_SVE) != 0;
#endif
#else
    out->has_arm_neon = (f & BDNA_SIMD_NEON) != 0;
#endif
    out->recommended_backend = HELIX_BACKEND_SCALAR;
#else
    snprintf(out->arch, sizeof(out->arch), "generic");
    out->recommended_backend = HELIX_BACKEND_SCALAR;
#endif
}

size_t helix_backend_list(const helix_backend_desc_t** out_list) {
    static helix_backend_desc_t list[6];
    helix_cpu_caps_t caps;
    helix_cpu_detect(&caps);
    list[0] = (helix_backend_desc_t){ HELIX_BACKEND_SCALAR,      "scalar",      1, 1 };
    list[1] = (helix_backend_desc_t){ HELIX_BACKEND_AVX2_F32,    "avx2-f32",    bdna_ggml_quant_avx2_enabled(), 0 };
    list[2] = (helix_backend_desc_t){ HELIX_BACKEND_AVX2_I8,     "avx2-i8",     bdna_ggml_quant_avx2_enabled(), 0 };
    list[3] = (helix_backend_desc_t){ HELIX_BACKEND_AVX512_VNNI, "avx512-vnni", bdna_ggml_quant_vnni_enabled(), 0 };
    list[4] = (helix_backend_desc_t){ HELIX_BACKEND_ARM_NEON,    "arm-neon",    0, 0 }; /* not yet wired for Qwen3 K-quants */
    list[5] = (helix_backend_desc_t){ HELIX_BACKEND_ARM_SVE,     "arm-sve",     0, 0 };
    if (out_list) *out_list = list;
    return 6;
}

void helix_cancel_init(helix_cancel_token_t* tok) {
    if (tok) atomic_store_explicit(&tok->cancelled, 0, memory_order_release);
}
void helix_cancel_set(helix_cancel_token_t* tok) {
    if (tok) atomic_store_explicit(&tok->cancelled, 1, memory_order_release);
}
int helix_cancel_is_set(const helix_cancel_token_t* tok) {
    return tok ? atomic_load_explicit(&tok->cancelled, memory_order_acquire) != 0 : 0;
}

static void rt_set_err(helix_runtime_t* rt, const char* msg) {
    if (!rt) return;
    pthread_mutex_lock(&rt->mu);
    snprintf(rt->last_err, sizeof(rt->last_err), "%s", msg ? msg : "");
    pthread_mutex_unlock(&rt->mu);
}

helix_status_t helix_runtime_create(helix_runtime_t** out, char* err, size_t err_cap) {
    if (!out) {
        if (err && err_cap) snprintf(err, err_cap, "null output pointer");
        return HELIX_ERR_INVALID;
    }
    *out = NULL;
    helix_runtime_t* rt = (helix_runtime_t*)calloc(1, sizeof(*rt));
    if (!rt) {
        if (err && err_cap) snprintf(err, err_cap, "out of memory");
        return HELIX_ERR_NOMEM;
    }
    pthread_mutex_init(&rt->mu, NULL);
    *out = rt;
    return HELIX_OK;
}

void helix_runtime_destroy(helix_runtime_t* rt) {
    if (!rt) return;
    pthread_mutex_destroy(&rt->mu);
    free(rt);
}

const char* helix_runtime_last_error(const helix_runtime_t* rt) {
    return rt ? rt->last_err : "";
}

helix_status_t helix_model_load(helix_runtime_t* rt, const char* gguf_path,
                                const helix_load_opts_t* opts,
                                helix_model_t** out, char* err, size_t err_cap) {
    if (!gguf_path || !out) return HELIX_ERR_INVALID;
    *out = NULL;

    helix_load_opts_t lo = {0};
    if (opts) lo = *opts;
    if (lo.backend == HELIX_BACKEND_ARM_NEON || lo.backend == HELIX_BACKEND_ARM_SVE) {
        const char* msg = "requested ARM backend is not yet wired for K-quant inference";
        rt_set_err(rt, msg);
        if (err && err_cap) snprintf(err, err_cap, "%s", msg);
        return HELIX_ERR_UNSUPPORTED;
    }

    bdna_qwen3_load_opts_t qo = {
        .ctx_size        = lo.ctx_size > 0 ? lo.ctx_size : 2048,
        .n_threads       = lo.n_threads > 0 ? lo.n_threads : 2,
        .batch_size      = lo.batch_size > 0 ? lo.batch_size : 32,
        .memory_limit_mb = lo.memory_limit_mb,
        .disable_repack  = lo.disable_repack,
        .kernel_mode     = map_backend(lo.backend),
        .kv_type         = (lo.kv_type == HELIX_KV_F32) ? BDNA_KV_F32 : BDNA_KV_F16,
        .attn_mode       = (lo.attn_mode == HELIX_ATTN_ONLINE) ? BDNA_ATTN_ONLINE : BDNA_ATTN_STANDARD,
    };

    char ebuf[256] = {0};
    bdna_qwen3_model_t* inner = NULL;
    bdna_status_t st = bdna_qwen3_load(gguf_path, &qo, &inner, ebuf, sizeof(ebuf));
    if (st != BDNA_OK) {
        rt_set_err(rt, ebuf);
        if (err && err_cap) snprintf(err, err_cap, "%s", ebuf);
        return map_status(st);
    }

    helix_model_t* m = (helix_model_t*)calloc(1, sizeof(*m));
    if (!m) {
        bdna_qwen3_destroy(inner);
        return HELIX_ERR_NOMEM;
    }
    m->inner = inner;
    snprintf(m->model_path, sizeof(m->model_path), "%s", gguf_path);
    atomic_store(&m->refcount, 0);
    pthread_mutex_init(&m->exec_mu, NULL);
    bdna_qwen3_mem_stats_t ms;
    bdna_qwen3_mem_stats(inner, &ms);
    m->active_backend = unmap_backend(ms.active_kernel);
    *out = m;
    return HELIX_OK;
}

helix_status_t helix_model_unload(helix_model_t* model) {
    if (!model) return HELIX_ERR_INVALID;
    if (atomic_load(&model->refcount) != 0) return HELIX_ERR_BUSY;
    pthread_mutex_destroy(&model->exec_mu);
    bdna_qwen3_destroy(model->inner);
    free(model);
    return HELIX_OK;
}

int helix_model_refcount(const helix_model_t* model) {
    return model ? atomic_load(&model->refcount) : 0;
}

helix_status_t helix_model_info(const helix_model_t* model, helix_model_info_t* out) {
    if (!model || !out) return HELIX_ERR_INVALID;
    const bdna_qwen3_config_t* c = bdna_qwen3_config(model->inner);
    const bdna_qwen3_tokenizer_t* t = bdna_qwen3_tokenizer(model->inner);
    bdna_qwen3_mem_stats_t ms;
    bdna_qwen3_mem_stats(model->inner, &ms);
    memset(out, 0, sizeof(*out));
    snprintf(out->arch, sizeof(out->arch), "%s", bdna_qwen3_arch_name(c->arch_id));
    out->n_layers = c->n_layers;
    out->hidden_size = c->hidden_size;
    out->intermediate_size = c->intermediate_size;
    out->n_heads = c->n_heads;
    out->n_kv_heads = c->n_kv_heads;
    out->head_dim = c->head_dim;
    out->vocab_size = c->vocab_size;
    out->model_context_length = c->model_context_length;
    out->active_context_length = c->active_context_length;
    out->tied_embeddings = c->tied_embeddings;
    out->eos_token_id = bdna_qwen3_tokenizer_eos_id(t);
    out->im_end_token_id = bdna_qwen3_tokenizer_im_end_id(t);
    out->file_size_bytes = ms.model_file_bytes;
    return HELIX_OK;
}

helix_status_t helix_model_mem_stats(const helix_model_t* model, helix_mem_stats_t* out) {
    if (!model || !out) return HELIX_ERR_INVALID;
    bdna_qwen3_mem_stats_t ms;
    bdna_qwen3_mem_stats(model->inner, &ms);
    memset(out, 0, sizeof(*out));
    out->kv_reserved_bytes = ms.kv_cache_bytes;
    out->kv_allocated_bytes = ms.kv_allocated_bytes;
    out->scratch_bytes = ms.scratch_bytes;
    out->repack_bytes = ms.repack_bytes;
    out->rope_bytes = ms.rope_bytes;
    out->total_alloc_bytes = ms.total_alloc_bytes;
    out->model_file_bytes = ms.model_file_bytes;
    out->os_mem_avail_bytes = ms.os_mem_avail_bytes;
    out->kv_cap_tokens = ms.kv_cap_tokens;
    out->ctx_size = ms.ctx_size;
    out->batch_size = ms.batch_size;
    out->n_threads = ms.n_threads;
    out->kv_type = (ms.kv_type == BDNA_KV_F16) ? HELIX_KV_F16 : HELIX_KV_F32;
    out->active_backend = model->active_backend;
    return HELIX_OK;
}

/* Internal accessor for Helix 4.3 continuous batching engine (public ABI unchanged). */
bdna_qwen3_model_t* helix_model_inner_qwen3(helix_model_t* model) {
    return model ? model->inner : NULL;
}

helix_status_t helix_tokenize(const helix_model_t* model, const char* text,
                              int parse_special, int* out_ids, size_t cap,
                              size_t* out_n) {
    if (!model || !text || !out_ids || !out_n) return HELIX_ERR_INVALID;
    return map_status(bdna_qwen3_tokenizer_encode(
        bdna_qwen3_tokenizer(model->inner), text, parse_special, out_ids, cap, out_n));
}

helix_status_t helix_detokenize_piece(const helix_model_t* model, int token_id,
                                      char* out, size_t cap, size_t* out_len) {
    if (!model || !out || !out_len) return HELIX_ERR_INVALID;
    return map_status(bdna_qwen3_tokenizer_decode_piece(
        bdna_qwen3_tokenizer(model->inner), token_id, out, cap, out_len));
}

int helix_is_stop_token(const helix_model_t* model, int token_id) {
    if (!model) return 0;
    return bdna_qwen3_tokenizer_is_special_stop(bdna_qwen3_tokenizer(model->inner), token_id);
}

helix_status_t helix_ctx_create(helix_model_t* model, helix_ctx_t** out) {
    if (!model || !out) return HELIX_ERR_INVALID;
    helix_ctx_t* ctx = (helix_ctx_t*)calloc(1, sizeof(*ctx));
    if (!ctx) return HELIX_ERR_NOMEM;
    ctx->model = model;
    ctx->pos = 0;
    atomic_fetch_add(&model->refcount, 1);
    *out = ctx;
    return HELIX_OK;
}

void helix_ctx_destroy(helix_ctx_t* ctx) {
    if (!ctx) return;
    atomic_fetch_sub(&ctx->model->refcount, 1);
    free(ctx);
}

void helix_ctx_reset(helix_ctx_t* ctx) {
    if (!ctx) return;
    pthread_mutex_lock(&ctx->model->exec_mu);
    bdna_qwen3_reset(ctx->model->inner);
    ctx->pos = 0;
    pthread_mutex_unlock(&ctx->model->exec_mu);
}

int helix_ctx_pos(const helix_ctx_t* ctx) {
    return ctx ? ctx->pos : 0;
}

helix_status_t helix_prefill(helix_ctx_t* ctx, const int* token_ids, size_t count,
                             const helix_cancel_token_t* cancel,
                             const float** out_logits) {
    if (!ctx || !token_ids || count == 0 || !out_logits) return HELIX_ERR_INVALID;
    if (helix_cancel_is_set(cancel)) return HELIX_ERR_CANCELLED;
    pthread_mutex_lock(&ctx->model->exec_mu);
    if (helix_cancel_is_set(cancel)) {
        pthread_mutex_unlock(&ctx->model->exec_mu);
        return HELIX_ERR_CANCELLED;
    }
    const bdna_qwen3_config_t* c = bdna_qwen3_config(ctx->model->inner);
    if ((int)count > c->active_context_length) {
        pthread_mutex_unlock(&ctx->model->exec_mu);
        return HELIX_ERR_OVERFLOW;
    }
    bdna_qwen3_reset(ctx->model->inner);
    bdna_status_t st = bdna_qwen3_prefill(ctx->model->inner, token_ids, count, out_logits);
    if (st == BDNA_OK) ctx->pos = bdna_qwen3_pos(ctx->model->inner);
    pthread_mutex_unlock(&ctx->model->exec_mu);
    return map_status(st);
}

helix_status_t helix_decode(helix_ctx_t* ctx, int token_id, int pos,
                            const helix_cancel_token_t* cancel,
                            const float** out_logits) {
    if (!ctx || !out_logits) return HELIX_ERR_INVALID;
    if (helix_cancel_is_set(cancel)) return HELIX_ERR_CANCELLED;
    pthread_mutex_lock(&ctx->model->exec_mu);
    if (helix_cancel_is_set(cancel)) {
        pthread_mutex_unlock(&ctx->model->exec_mu);
        return HELIX_ERR_CANCELLED;
    }
    bdna_status_t st = bdna_qwen3_forward(ctx->model->inner, token_id, pos, out_logits);
    if (st == BDNA_OK) ctx->pos = bdna_qwen3_pos(ctx->model->inner);
    pthread_mutex_unlock(&ctx->model->exec_mu);
    return map_status(st);
}

int helix_sample(const float* logits, int vocab_size,
                 const helix_sample_opts_t* opts, uint64_t* rng_state) {
    bdna_qwen3_sample_opts_t so = {
        .temperature = opts ? opts->temperature : 0.0f,
        .top_p       = opts ? opts->top_p : 1.0f,
        .top_k       = opts ? opts->top_k : 0,
        .max_tokens  = opts ? opts->max_tokens : 128,
        .seed        = opts ? opts->seed : 42ULL,
    };
    return bdna_qwen3_sample(logits, vocab_size, &so, rng_state);
}
