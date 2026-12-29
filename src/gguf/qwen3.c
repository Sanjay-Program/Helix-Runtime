#define _DEFAULT_SOURCE
#define _POSIX_C_SOURCE 200809L
#include "bdna_qwen3.h"
#include "bdna_qwen_quant.h"
#include "../backend/backend.h"
#include "../backend/mem_manager.h"
#include "../graph/exec_planner.h"

#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define BDNA_Q3_HAS_X86 1
#endif

typedef struct {
    const bdna_gguf_tensor_t* attn_norm;
    const bdna_gguf_tensor_t* attn_q;
    const bdna_gguf_tensor_t* attn_k;
    const bdna_gguf_tensor_t* attn_v;
    const bdna_gguf_tensor_t* attn_output;
    const bdna_gguf_tensor_t* attn_q_norm;
    const bdna_gguf_tensor_t* attn_k_norm;
    const bdna_gguf_tensor_t* ffn_norm;
    const bdna_gguf_tensor_t* ffn_gate;
    const bdna_gguf_tensor_t* ffn_up;
    const bdna_gguf_tensor_t* ffn_down;
    void* attn_q_p16;
    void* attn_k_p16;
    void* attn_v_p16;
    void* attn_output_p16;
    void* ffn_gate_p16;
    void* ffn_up_p16;
    void* ffn_down_p16;
    helix_bk_buf_t* vk_q;
    helix_bk_buf_t* vk_k;
    helix_bk_buf_t* vk_v;
    helix_bk_buf_t* vk_o;
    helix_bk_buf_t* vk_gate;
    helix_bk_buf_t* vk_up;
    helix_bk_buf_t* vk_down;
    helix_bk_buf_t* vk_attn_norm;
    helix_bk_buf_t* vk_ffn_norm;
} qwen3_layer_t;

typedef void (*pool_fn_t)(void* ctx, int wid, size_t i0, size_t i1);

typedef struct {
    pool_fn_t fn;
    void* fn_ctx;
    size_t n_items;
    int strided;
    int use_q8k;
    uint32_t type;
    const uint8_t* w;
    const void* w_p16;
    const float* xf;
    const bdna_ggml_q8_k_t* xq;
    size_t n_tok;
    size_t x_stride_blocks;
    float* out;
    size_t out_stride;
    size_t rows;
    size_t cols;
} mat_job_t;

typedef struct qwen3_pool qwen3_pool_t;
typedef struct {
    qwen3_pool_t* p;
    int wid;
} qwen3_warg_t;

struct qwen3_pool {
    pthread_t* threads;
    qwen3_warg_t* wargs;
    int n_threads;
    _Atomic int stop;
    _Atomic uint64_t gen;
    _Atomic int remaining;
    _Atomic int n_sleeping;
    mat_job_t job;
    pthread_mutex_t mu;
    pthread_cond_t cv_work;
    pthread_cond_t cv_done;
};

struct bdna_qwen3_model {
    bdna_gguf_t* gguf;
    bdna_qwen3_tokenizer_t* tok;
    bdna_qwen3_config_t cfg;
    bdna_qwen3_mem_stats_t mem;
    bdna_qkernel_mode_t kernel_mode;
    bdna_attn_mode_t attn_mode;
    int batch_size;

    const bdna_gguf_tensor_t* token_embd;
    const bdna_gguf_tensor_t* output_norm;
    const bdna_gguf_tensor_t* output_weight;
    void* output_p16;
    uint64_t repack_bytes;
    qwen3_layer_t* layers;

    /* Helix 4.5/5.0-MB2 Vulkan + planner + unified memory-manager state. */
    bdna_gpu_mode_t gpu_mode;
    uint64_t gpu_min_work;
    helix_bk_ctx_t* vk_ctx;
    helix_bk_buf_t* vk_output;
    helix_mem_mgr_t* mem_mgr;
    helix_dev_cost_profile_t cost_prof;
    uint64_t gpu_cpu_fallback_ops;
    uint64_t planner_gpu_choices;
    uint64_t planner_cpu_choices;

    float* rope_cos;
    float* rope_sin;

    /* Dynamic bounded KV-cache: either F32 or F16 (selected by cfg.kv_type).
     * Grows from min(ctx, 256) by doubling up to cfg.active_context_length. */
    void* k_cache;
    void* v_cache;
    int kv_cap;
    int cur_pos;

    /* Decode scratch buffers (zero allocation inside decode loop). */
    float* x;
    float* xb;
    float* xb2;
    float* q;
    float* k;
    float* v;
    float* att;
    float* hb;
    float* hb2;
    float* logits;
    bdna_ggml_q8_k_t* q8k_hidden;
    bdna_ggml_q8_k_t* q8k_q;
    bdna_ggml_q8_k_t* q8k_ffn;

    /* Batched prefill scratch buffers (allocated once for batch_size). */
    float* b_x;
    float* b_xb;
    float* b_xb2;
    float* b_q;
    float* b_k;
    float* b_v;
    float* b_hb;
    float* b_hb2;
    bdna_ggml_q8_k_t* b_q8k_hidden;
    bdna_ggml_q8_k_t* b_q8k_q;
    bdna_ggml_q8_k_t* b_q8k_ffn;

    qwen3_pool_t pool;
    int prof_on;
    double prof_qkv, prof_o, prof_gu, prof_d, prof_head, prof_norm, prof_attn, prof_silu;
};

static inline double prof_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static void set_err(char* err, size_t cap, const char* fmt, ...) {
    if (!err || cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, cap, fmt, ap);
    va_end(ap);
}

static void run_job_slice(const mat_job_t* job, size_t r0, size_t r1) {
    if (r0 >= r1) return;
    if (job->use_q8k) {
#if defined(BDNA_HAVE_AVX512_VNNI_KERNELS)
        if (job->w_p16) {
            bdna_ggml_matmul_p16_rows(job->type, job->w_p16, job->xq,
                                      job->n_tok, job->x_stride_blocks,
                                      job->out, job->out_stride,
                                      r0, r1, job->cols);
            return;
        }
#endif
        if (job->n_tok == 1) {
            bdna_ggml_matvec_q8k_rows(job->type, job->w, job->xq, job->out,
                                      r0, r1, job->cols);
        } else {
            bdna_ggml_matmul_q8k_rows(job->type, job->w, job->xq,
                                      job->n_tok, job->x_stride_blocks,
                                      job->out, job->out_stride,
                                      r0, r1, job->cols);
        }
    } else {
        for (size_t t = 0; t < job->n_tok; t++) {
            bdna_ggml_matvec_rows(job->type, job->w,
                                  job->xf + t * job->cols,
                                  job->out + t * job->out_stride,
                                  r0, r1, job->cols);
        }
    }
}

static void job_range_for_worker(const mat_job_t* job, int wid, int n_threads,
                                 size_t* r0, size_t* r1) {
    if (job->w_p16) {
        size_t np = job->rows / 16;
        size_t pc = (np + (size_t)n_threads - 1) / (size_t)n_threads;
        size_t p0 = (size_t)wid * pc;
        size_t p1 = p0 + pc;
        if (p1 > np) p1 = np;
        *r0 = p0 * 16;
        *r1 = p1 * 16;
        return;
    }
    size_t chunk = (job->rows + (size_t)n_threads - 1) / (size_t)n_threads;
    *r0 = (size_t)wid * chunk;
    *r1 = *r0 + chunk;
    if (*r1 > job->rows) *r1 = job->rows;
}

static void* worker_main(void* arg) {
    qwen3_warg_t* wa = (qwen3_warg_t*)arg;
    qwen3_pool_t* p = wa->p;
    int wid = wa->wid;

    uint64_t seen = 0;
    for (;;) {
        /* Longer adaptive spin avoids futex latency completely during active decode! */
        int spun = 0;
        while (!atomic_load_explicit(&p->stop, memory_order_acquire) &&
               atomic_load_explicit(&p->gen, memory_order_acquire) == seen) {
            if (++spun < 50000) {
#if defined(__x86_64__)
                __asm__ volatile("pause" ::: "memory");
#endif
                continue;
            }
            pthread_mutex_lock(&p->mu);
            atomic_fetch_add_explicit(&p->n_sleeping, 1, memory_order_seq_cst);
            if (!atomic_load_explicit(&p->stop, memory_order_seq_cst) &&
                atomic_load_explicit(&p->gen, memory_order_seq_cst) == seen) {
                pthread_cond_wait(&p->cv_work, &p->mu);
            }
            atomic_fetch_sub_explicit(&p->n_sleeping, 1, memory_order_seq_cst);
            pthread_mutex_unlock(&p->mu);
            spun = 0;
        }
        if (atomic_load_explicit(&p->stop, memory_order_acquire)) break;
        seen = atomic_load_explicit(&p->gen, memory_order_acquire);
        mat_job_t job = p->job;

        if (job.fn) {
            if (job.strided) {
                job.fn(job.fn_ctx, wid, 0, job.n_items);
            } else {
                size_t chunk = (job.n_items + (size_t)p->n_threads - 1) / (size_t)p->n_threads;
                size_t i0 = (size_t)wid * chunk;
                size_t i1 = i0 + chunk;
                if (i1 > job.n_items) i1 = job.n_items;
                if (i0 < i1) job.fn(job.fn_ctx, wid, i0, i1);
            }
        } else {
            size_t r0, r1;
            job_range_for_worker(&job, wid, p->n_threads, &r0, &r1);
            run_job_slice(&job, r0, r1);
        }

        atomic_fetch_sub_explicit(&p->remaining, 1, memory_order_acq_rel);
    }
    return NULL;
}

static int pool_init(qwen3_pool_t* p, int n_threads) {
    memset(p, 0, sizeof(*p));
    if (n_threads < 1) n_threads = 1;
    p->n_threads = n_threads;
    atomic_init(&p->stop, 0);
    atomic_init(&p->gen, 0);
    atomic_init(&p->remaining, 0);
    atomic_init(&p->n_sleeping, 0);
    if (n_threads == 1) return 1;

    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv_work, NULL);
    pthread_cond_init(&p->cv_done, NULL);
    p->threads = (pthread_t*)calloc((size_t)(n_threads - 1), sizeof(pthread_t));
    p->wargs = (qwen3_warg_t*)calloc((size_t)(n_threads - 1), sizeof(qwen3_warg_t));
    if (!p->threads || !p->wargs) {
        free(p->threads); p->threads = NULL;
        free(p->wargs); p->wargs = NULL;
        p->n_threads = 1;
        pthread_cond_destroy(&p->cv_done);
        pthread_cond_destroy(&p->cv_work);
        pthread_mutex_destroy(&p->mu);
        return 0;
    }

    for (int i = 0; i < n_threads - 1; i++) {
        p->wargs[i].p = p;
        p->wargs[i].wid = i + 1;
        if (pthread_create(&p->threads[i], NULL, worker_main, &p->wargs[i]) != 0) {
            atomic_store_explicit(&p->stop, 1, memory_order_release);
            pthread_mutex_lock(&p->mu);
            pthread_cond_broadcast(&p->cv_work);
            pthread_mutex_unlock(&p->mu);
            for (int j = 0; j < i; j++) pthread_join(p->threads[j], NULL);
            free(p->threads); p->threads = NULL;
            free(p->wargs); p->wargs = NULL;
            p->n_threads = 1;
            pthread_cond_destroy(&p->cv_done);
            pthread_cond_destroy(&p->cv_work);
            pthread_mutex_destroy(&p->mu);
            return 0;
        }
    }
    return 1;
}

static void pool_destroy(qwen3_pool_t* p) {
    if (!p || p->n_threads <= 1 || !p->threads) return;
    atomic_store_explicit(&p->stop, 1, memory_order_release);
    pthread_mutex_lock(&p->mu);
    pthread_cond_broadcast(&p->cv_work);
    pthread_mutex_unlock(&p->mu);
    for (int i = 0; i < p->n_threads - 1; i++) pthread_join(p->threads[i], NULL);
    free(p->threads); p->threads = NULL;
    free(p->wargs); p->wargs = NULL;
    p->n_threads = 1;
    pthread_cond_destroy(&p->cv_done);
    pthread_cond_destroy(&p->cv_work);
    pthread_mutex_destroy(&p->mu);
}

static void pool_for_mode(bdna_qwen3_model_t* m, size_t n_items, int strided, pool_fn_t fn, void* ctx) {
    qwen3_pool_t* p = &m->pool;
    if (p->n_threads <= 1 || n_items < 4) {
        p->job.n_items = n_items;
        p->job.strided = strided;
        if (n_items > 0) fn(ctx, 0, 0, n_items);
        return;
    }
    mat_job_t job;
    memset(&job, 0, sizeof(job));
    job.fn = fn;
    job.fn_ctx = ctx;
    job.n_items = n_items;
    job.strided = strided;
    p->job = job;
    atomic_store_explicit(&p->remaining, p->n_threads - 1, memory_order_release);
    atomic_fetch_add_explicit(&p->gen, 1, memory_order_seq_cst);
    if (atomic_load_explicit(&p->n_sleeping, memory_order_seq_cst) > 0) {
        pthread_mutex_lock(&p->mu);
        pthread_cond_broadcast(&p->cv_work);
        pthread_mutex_unlock(&p->mu);
    }
    if (strided) {
        fn(ctx, 0, 0, n_items);
    } else {
        size_t chunk = (n_items + (size_t)p->n_threads - 1) / (size_t)p->n_threads;
        size_t i1 = chunk < n_items ? chunk : n_items;
        if (i1 > 0) fn(ctx, 0, 0, i1);
    }
    while (atomic_load_explicit(&p->remaining, memory_order_acquire) > 0) {
#if defined(__x86_64__)
        __asm__ volatile("pause" ::: "memory");
#endif
    }
}

static void pool_for(bdna_qwen3_model_t* m, size_t n_items, pool_fn_t fn, void* ctx) {
    pool_for_mode(m, n_items, 0, fn, ctx);
}

static void pool_dispatch(bdna_qwen3_model_t* m, const mat_job_t* job) {
    qwen3_pool_t* p = &m->pool;
    if (p->n_threads <= 1 || job->rows < 128) {
        run_job_slice(job, 0, job->rows);
        return;
    }
    p->job = *job;
    atomic_store_explicit(&p->remaining, p->n_threads - 1, memory_order_release);
    atomic_fetch_add_explicit(&p->gen, 1, memory_order_seq_cst);
    if (atomic_load_explicit(&p->n_sleeping, memory_order_seq_cst) > 0) {
        pthread_mutex_lock(&p->mu);
        pthread_cond_broadcast(&p->cv_work);
        pthread_mutex_unlock(&p->mu);
    }

    size_t r0, r1;
    job_range_for_worker(job, 0, p->n_threads, &r0, &r1);
    run_job_slice(job, r0, r1);

    while (atomic_load_explicit(&p->remaining, memory_order_acquire) > 0) {
#if defined(__x86_64__)
        __asm__ volatile("pause" ::: "memory");
#endif
    }
}

static int use_q8k_for_tensor(const bdna_qwen3_model_t* m, uint32_t type) {
    if (m->kernel_mode == BDNA_QKERNEL_SCALAR ||
        m->kernel_mode == BDNA_QKERNEL_AVX2_F32) {
        return 0;
    }
    return type == BDNA_GGML_TYPE_Q4_K ||
           type == BDNA_GGML_TYPE_Q5_K ||
           type == BDNA_GGML_TYPE_Q6_K;
}

static helix_quant_id_t qid_from_ggml_type(uint32_t t) {
    const helix_quant_desc_t* d = helix_quant_from_ggml(t);
    return d ? d->id : HELIX_QT_F32;
}

static int planner_allows_gpu(bdna_qwen3_model_t* m, const bdna_gguf_tensor_t* t,
                              helix_bk_buf_t* vk_w, size_t n_tok) {
    if (!m->vk_ctx || !vk_w || helix_vk_ctx_device_lost(m->vk_ctx)) return 0;
    if (m->gpu_mode == BDNA_GPU_VULKAN) return 1;
    if (m->gpu_mode != BDNA_GPU_HYBRID) return 0;
    helix_plan_node_t node = {
        .op = (n_tok > 1) ? HELIX_OP_QMATMUL : HELIX_OP_GEMV,
        .weight_quant = qid_from_ggml_type(t->type),
        .m = (uint32_t)n_tok,
        .n = (uint32_t)t->dims[1],
        .k = (uint32_t)t->dims[0],
        .weights_on_gpu = 1,
        .allow_gpu = 1,
    };
    helix_plan_decision_t dec;
    if (helix_plan_decide_op(&m->cost_prof, &node, &dec) == HELIX_OK &&
        dec.chosen != HELIX_BK_CPU) {
        m->planner_gpu_choices++;
        return 1;
    }
    m->planner_cpu_choices++;
    return 0;
}

static void run_cpu_mat(bdna_qwen3_model_t* m, const bdna_gguf_tensor_t* t,
                        const void* w_p16, const float* xf, const bdna_ggml_q8_k_t* xq,
                        size_t n_tok, float* out) {
    if (m->vk_ctx) m->gpu_cpu_fallback_ops++;
    mat_job_t job = {
        .use_q8k = use_q8k_for_tensor(m, t->type) && xq != NULL,
        .type = t->type,
        .w = t->data,
        .w_p16 = w_p16,
        .xf = xf,
        .xq = xq,
        .n_tok = n_tok,
        .x_stride_blocks = (size_t)(t->dims[0] / BDNA_GGML_QK_K),
        .out = out,
        .out_stride = (size_t)t->dims[1],
        .rows = (size_t)t->dims[1],
        .cols = (size_t)t->dims[0],
    };
    pool_dispatch(m, &job);
}

static void project_one_vk(bdna_qwen3_model_t* m, const bdna_gguf_tensor_t* t,
                           const void* w_p16, helix_bk_buf_t* vk_w,
                           const float* xf, const bdna_ggml_q8_k_t* xq, float* out) {
    if (planner_allows_gpu(m, t, vk_w, 1)) {
        if (helix_vk_qmatmul_persist(m->vk_ctx, t->type, vk_w, xf, out,
                                     (uint32_t)t->dims[1], (uint32_t)t->dims[0], 1u) == HELIX_OK) {
            return;
        }
    }
    run_cpu_mat(m, t, w_p16, xf, xq, 1, out);
}

static void project_batch_vk(bdna_qwen3_model_t* m, const bdna_gguf_tensor_t* t,
                             const void* w_p16, helix_bk_buf_t* vk_w,
                             const float* xf, const bdna_ggml_q8_k_t* xq,
                             size_t n_tok, float* out) {
    if (planner_allows_gpu(m, t, vk_w, n_tok)) {
        if (helix_vk_qmatmul_persist(m->vk_ctx, t->type, vk_w, xf, out,
                                     (uint32_t)t->dims[1], (uint32_t)t->dims[0], (uint32_t)n_tok) == HELIX_OK) {
            return;
        }
    }
    run_cpu_mat(m, t, w_p16, xf, xq, n_tok, out);
}

/* Helix 5.0 Milestone B.2: Submit up to HELIX_VK_MAX_BATCH_OPS independent
 * projections sharing `xf` into ONE Vulkan command buffer + ONE fence wait!
 * Safe atomic fallback: on any failure, retries all ops in the group on CPU. */
typedef struct {
    const bdna_gguf_tensor_t* t;
    const void* w_p16;
    helix_bk_buf_t* vk_w;
    float* out;
} qgroup_item_t;

static void project_group_vk(bdna_qwen3_model_t* m, const qgroup_item_t* items, uint32_t n_items,
                             const float* xf, const bdna_ggml_q8_k_t* xq, size_t n_tok) {
    helix_vk_qop_t vk_ops[HELIX_VK_MAX_BATCH_OPS];
    uint32_t gpu_idx[HELIX_VK_MAX_BATCH_OPS];
    uint32_t n_gpu = 0;
    size_t x_bytes = n_tok * (size_t)items[0].t->dims[0] * sizeof(float);

    if (m->vk_ctx && !helix_vk_ctx_device_lost(m->vk_ctx) && n_items <= HELIX_VK_MAX_BATCH_OPS) {
        for (uint32_t i = 0; i < n_items; i++) {
            if (planner_allows_gpu(m, items[i].t, items[i].vk_w, n_tok)) {
                vk_ops[n_gpu] = (helix_vk_qop_t){
                    .ggml_type = items[i].t->type,
                    .w_buf = items[i].vk_w,
                    .y = items[i].out,
                    .rows = (uint32_t)items[i].t->dims[1],
                    .cols = (uint32_t)items[i].t->dims[0],
                    .n_tok = (uint32_t)n_tok,
                };
                gpu_idx[n_gpu] = i;
                n_gpu++;
            }
        }
        if (n_gpu > 0) {
            if (helix_vk_qmatmul_batch_same_x(m->vk_ctx, xf, x_bytes, vk_ops, n_gpu) == HELIX_OK) {
                /* Run any non-GPU ops on CPU and return cleanly. */
                for (uint32_t i = 0; i < n_items; i++) {
                    int ran = 0;
                    for (uint32_t g = 0; g < n_gpu; g++) if (gpu_idx[g] == i) { ran = 1; break; }
                    if (!ran) run_cpu_mat(m, items[i].t, items[i].w_p16, xf, xq, n_tok, items[i].out);
                }
                return;
            }
        }
    }
    /* Safe fallback for all ops on CPU (device lost, error, or CPU-only mode). */
    for (uint32_t i = 0; i < n_items; i++) {
        run_cpu_mat(m, items[i].t, items[i].w_p16, xf, xq, n_tok, items[i].out);
    }
}

#if defined(BDNA_HAVE_AVX512_VNNI_KERNELS)
static void drop_mmap_interior_pages(const void* data, size_t nbytes) {
    if (!data || nbytes < 8192) return;
    uintptr_t start = ((uintptr_t)data + (uintptr_t)4095u) & ~(uintptr_t)4095u;
    uintptr_t end   = ((uintptr_t)data + nbytes) & ~(uintptr_t)4095u;
    if (end > start) {
#if defined(__linux__) && defined(MADV_DONTNEED)
        (void)madvise((void*)start, end - start, MADV_DONTNEED);
#else
        (void)posix_madvise((void*)start, end - start, POSIX_MADV_DONTNEED);
#endif
    }
}

static void* maybe_repack_tensor_p16(const bdna_gguf_tensor_t* t, uint64_t* accum_bytes) {
    if (!t || t->n_dims != 2) return NULL;
    size_t cols = (size_t)t->dims[0], rows = (size_t)t->dims[1];
    size_t rb = 0;
    void* p = bdna_ggml_repack_p16_streamed(t->type, t->data, rows, cols, &rb,
                                            drop_mmap_interior_pages);
    if (p && accum_bytes) *accum_bytes += rb;
    return p;
}
#endif

static const bdna_gguf_tensor_t* require_tensor_2d(
    const bdna_gguf_t* g, const char* name, uint64_t cols, uint64_t rows,
    char* err, size_t err_cap) {
    const bdna_gguf_tensor_t* t = bdna_gguf_find_tensor(g, name);
    if (!t) { set_err(err, err_cap, "missing required tensor: %s", name); return NULL; }
    if (t->n_dims != 2 || t->dims[0] != cols || t->dims[1] != rows) {
        set_err(err, err_cap, "tensor %s shape mismatch", name);
        return NULL;
    }
    if (!bdna_ggml_type_supported_qwen3(t->type)) {
        set_err(err, err_cap, "tensor %s unsupported type %s", name, bdna_ggml_type_name(t->type));
        return NULL;
    }
    return t;
}

static const bdna_gguf_tensor_t* require_norm_1d(
    const bdna_gguf_t* g, const char* name, uint64_t len,
    char* err, size_t err_cap) {
    const bdna_gguf_tensor_t* t = bdna_gguf_find_tensor(g, name);
    if (!t) { set_err(err, err_cap, "missing norm tensor: %s", name); return NULL; }
    if (t->n_dims != 1 || t->dims[0] != len || t->type != BDNA_GGML_TYPE_F32) {
        set_err(err, err_cap, "norm tensor %s must be F32[%llu]", name, (unsigned long long)len);
        return NULL;
    }
    return t;
}

#if defined(BDNA_Q3_HAS_X86)
__attribute__((target("avx2,fma")))
static inline __m256 fast_exp2_ps_avx2(__m256 x) {
    /* Range-reduced 2^x on [-126, 126], degree-5 minimax poly (rel err < 2e-7). */
    x = _mm256_max_ps(_mm256_set1_ps(-126.0f), _mm256_min_ps(_mm256_set1_ps(126.0f), x));
    __m256 k = _mm256_round_ps(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 f = _mm256_sub_ps(x, k);
    __m256 p = _mm256_set1_ps(0.00187682f);
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.00968384f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.05548337f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.24022982f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.69314718f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(1.0f));
    __m256i ki = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(k), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(ki));
}

__attribute__((target("avx2,fma")))
static float hsum256_ps_q3(__m256 v) {
    __m128 lo = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    __m128 sh = _mm_movehdup_ps(lo); lo = _mm_add_ps(lo, sh);
    sh = _mm_movehl_ps(sh, lo); lo = _mm_add_ss(lo, sh);
    return _mm_cvtss_f32(lo);
}

__attribute__((target("avx2,fma")))
static void rmsnorm_avx2(float* out, const float* x, const float* w, int n, float eps) {
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        acc = _mm256_fmadd_ps(v, v, acc);
    }
    float ss = hsum256_ps_q3(acc);
    for (; i < n; i++) ss += x[i] * x[i];
    __m256 vs = _mm256_set1_ps(1.0f / sqrtf(ss / (float)n + eps));
    for (i = 0; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_loadu_ps(w + i),
                                                _mm256_mul_ps(vs, _mm256_loadu_ps(x + i))));
    }
    float s = 1.0f / sqrtf(ss / (float)n + eps);
    for (; i < n; i++) out[i] = w[i] * (s * x[i]);
}

__attribute__((target("avx2,fma")))
static void silu_mul_avx2(float* hb, const float* hb2, int n) {
    const __m256 log2e = _mm256_set1_ps(1.4426950408889634f);
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 zero = _mm256_setzero_ps();
    const __m256 c_pos = _mm256_set1_ps(80.0f);
    const __m256 c_neg = _mm256_set1_ps(-80.0f);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 g = _mm256_loadu_ps(hb + i);
        __m256 u = _mm256_loadu_ps(hb2 + i);
        __m256 ag = _mm256_min_ps(c_pos, _mm256_max_ps(c_neg, g));
        /* exp(-|g|) avoids overflow everywhere! */
        __m256 neg_abs = _mm256_sub_ps(zero, _mm256_max_ps(ag, _mm256_sub_ps(zero, ag)));
        __m256 e = fast_exp2_ps_avx2(_mm256_mul_ps(neg_abs, log2e));
        __m256 denom = _mm256_add_ps(one, e);
        __m256 pos_sig = _mm256_div_ps(g, denom);
        __m256 neg_sig = _mm256_div_ps(_mm256_mul_ps(g, e), denom);
        __m256 sig = _mm256_blendv_ps(neg_sig, pos_sig, _mm256_cmp_ps(g, zero, _CMP_GE_OQ));
        _mm256_storeu_ps(hb + i, _mm256_mul_ps(sig, u));
    }
    for (; i < n; i++) {
        float g = hb[i];
        float e = (g >= 0.0f) ? (g > 80.0f ? 0.0f : expf(-g)) : (g < -80.0f ? 0.0f : expf(g));
        hb[i] = ((g >= 0.0f ? g : g * e) / (1.0f + e)) * hb2[i];
    }
}

__attribute__((target("avx2,fma")))
static void softmax_avx2(float* att, int n, float max_s) {
    const __m256 log2e = _mm256_set1_ps(1.4426950408889634f);
    __m256 vm = _mm256_set1_ps(max_s);
    __m256 vsum = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 e = fast_exp2_ps_avx2(_mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(att + i), vm), log2e));
        _mm256_storeu_ps(att + i, e);
        vsum = _mm256_add_ps(vsum, e);
    }
    float sum = hsum256_ps_q3(vsum);
    for (; i < n; i++) {
        float e = expf(att[i] - max_s);
        att[i] = e;
        sum += e;
    }
    float inv = 1.0f / sum;
    __m256 vinv = _mm256_set1_ps(inv);
    for (i = 0; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(att + i, _mm256_mul_ps(_mm256_loadu_ps(att + i), vinv));
    }
    for (; i < n; i++) att[i] *= inv;
}

__attribute__((target("avx2,f16c")))
static void kv_store_f16_f16c(uint16_t* kd, uint16_t* vd, const float* kv, const float* vv, int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm_storeu_si128((__m128i*)(kd + i), _mm256_cvtps_ph(_mm256_loadu_ps(kv + i), _MM_FROUND_TO_NEAREST_INT));
        _mm_storeu_si128((__m128i*)(vd + i), _mm256_cvtps_ph(_mm256_loadu_ps(vv + i), _MM_FROUND_TO_NEAREST_INT));
    }
    for (; i < n; i++) {
        kd[i] = bdna_ggml_fp32_to_fp16(kv[i]);
        vd[i] = bdna_ggml_fp32_to_fp16(vv[i]);
    }
}
#endif

static void rmsnorm(float* out, const float* x, const float* w, int n, float eps) {
#if defined(BDNA_Q3_HAS_X86)
    if ((bdna_detect_simd() & (BDNA_SIMD_AVX2 | BDNA_SIMD_FMA)) == (BDNA_SIMD_AVX2 | BDNA_SIMD_FMA)) {
        rmsnorm_avx2(out, x, w, n, eps);
        return;
    }
#endif
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    ss = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = 0; i < n; i++) out[i] = w[i] * (ss * x[i]);
}

static void rmsnorm_inplace(float* x, const float* w, int n, float eps) {
#if defined(BDNA_Q3_HAS_X86)
    if ((bdna_detect_simd() & (BDNA_SIMD_AVX2 | BDNA_SIMD_FMA)) == (BDNA_SIMD_AVX2 | BDNA_SIMD_FMA)) {
        rmsnorm_avx2(x, x, w, n, eps);
        return;
    }
#endif
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    ss = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = 0; i < n; i++) x[i] *= ss * w[i];
}

static inline float silu_safe(float g) {
    if (g >= 0.0f) {
        float e = (g > 80.0f) ? 0.0f : expf(-g);
        return g / (1.0f + e);
    }
    float e = (g < -80.0f) ? 0.0f : expf(g);
    return (g * e) / (1.0f + e);
}

static void silu_mul_row(float* hb, const float* hb2, int n) {
#if defined(BDNA_Q3_HAS_X86)
    if ((bdna_detect_simd() & (BDNA_SIMD_AVX2 | BDNA_SIMD_FMA)) == (BDNA_SIMD_AVX2 | BDNA_SIMD_FMA)) {
        silu_mul_avx2(hb, hb2, n);
        return;
    }
#endif
    for (int i = 0; i < n; i++) hb[i] = silu_safe(hb[i]) * hb2[i];
}

static void apply_rope_neox(float* vec, int n_heads, int head_dim,
                            const float* cos_row, const float* sin_row) {
    int half = head_dim / 2;
    for (int h = 0; h < n_heads; h++) {
        float* vh = vec + (size_t)h * head_dim;
        for (int i = 0; i < half; i++) {
            float v0 = vh[i], v1 = vh[i + half];
            float c = cos_row[i], s = sin_row[i];
            vh[i]        = v0 * c - v1 * s;
            vh[i + half] = v0 * s + v1 * c;
        }
    }
}

typedef struct {
    bdna_arch_id_t id;
    const char* name;
    const char* meta_prefix;
    int has_qk_norm;
    int allow_qkv_bias;
} qwen3_arch_spec_t;

static const qwen3_arch_spec_t k_arch_specs[] = {
    { BDNA_ARCH_QWEN3, "qwen3", "qwen3", 1, 0 },
    { BDNA_ARCH_QWEN2, "qwen2", "qwen2", 0, 1 },
};

static const qwen3_arch_spec_t* lookup_arch(const bdna_gguf_str_t* arch) {
    if (!arch || !arch->ptr) return NULL;
    for (size_t i = 0; i < sizeof(k_arch_specs) / sizeof(k_arch_specs[0]); i++) {
        size_t n = strlen(k_arch_specs[i].name);
        if (arch->len == n && memcmp(arch->ptr, k_arch_specs[i].name, n) == 0)
            return &k_arch_specs[i];
    }
    return NULL;
}

const char* bdna_qwen3_arch_name(bdna_arch_id_t arch_id) {
    for (size_t i = 0; i < sizeof(k_arch_specs) / sizeof(k_arch_specs[0]); i++) {
        if (k_arch_specs[i].id == arch_id) return k_arch_specs[i].name;
    }
    return "unknown";
}

uint64_t bdna_os_mem_available_bytes(void) {
    FILE* f = fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    uint64_t avail_kib = 0;
    while (fgets(line, sizeof(line), f)) {
        unsigned long long v = 0;
        if (sscanf(line, "MemAvailable: %llu kB", &v) == 1) {
            avail_kib = (uint64_t)v;
            break;
        }
    }
    fclose(f);
    return avail_kib * 1024ULL;
}

static bdna_status_t parse_arch_config(const bdna_gguf_t* g, int ctx_size,
                                       bdna_kv_type_t kv_type,
                                       bdna_qwen3_config_t* out,
                                       char* err, size_t err_cap) {
    bdna_gguf_str_t arch = {0};
    if (!bdna_gguf_get_str(g, "general.architecture", &arch)) {
        set_err(err, err_cap, "missing general.architecture in GGUF");
        return BDNA_ERR_UNSUPPORTED;
    }
    const qwen3_arch_spec_t* spec = lookup_arch(&arch);
    if (!spec) {
        set_err(err, err_cap, "unsupported GGUF architecture '%.*s' (supported: qwen3, qwen2 metadata)",
                (int)(arch.len < 32 ? arch.len : 32), arch.ptr ? arch.ptr : "");
        return BDNA_ERR_UNSUPPORTED;
    }

    bdna_qwen3_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.arch_id = spec->id;
    cfg.has_qk_norm = spec->has_qk_norm;
    cfg.kv_type = kv_type;
    char key[128];
    uint32_t u = 0;
    snprintf(key, sizeof(key), "%s.block_count", spec->meta_prefix);
    if (!bdna_gguf_get_u32(g, key, &u) || u == 0 || u > 256) {
        set_err(err, err_cap, "invalid %s", key); return BDNA_ERR_CORRUPT;
    }
    cfg.n_layers = (int)u;
    snprintf(key, sizeof(key), "%s.embedding_length", spec->meta_prefix);
    if (!bdna_gguf_get_u32(g, key, &u) || u == 0) {
        set_err(err, err_cap, "invalid %s", key); return BDNA_ERR_CORRUPT;
    }
    cfg.hidden_size = (int)u;
    snprintf(key, sizeof(key), "%s.feed_forward_length", spec->meta_prefix);
    if (!bdna_gguf_get_u32(g, key, &u) || u == 0) {
        set_err(err, err_cap, "invalid %s", key); return BDNA_ERR_CORRUPT;
    }
    cfg.intermediate_size = (int)u;
    snprintf(key, sizeof(key), "%s.attention.head_count", spec->meta_prefix);
    if (!bdna_gguf_get_u32(g, key, &u) || u == 0) {
        set_err(err, err_cap, "invalid %s", key); return BDNA_ERR_CORRUPT;
    }
    cfg.n_heads = (int)u;
    snprintf(key, sizeof(key), "%s.attention.head_count_kv", spec->meta_prefix);
    if (!bdna_gguf_get_u32(g, key, &u) || u == 0 || (cfg.n_heads % (int)u) != 0) {
        set_err(err, err_cap, "invalid %s", key); return BDNA_ERR_CORRUPT;
    }
    cfg.n_kv_heads = (int)u;
    snprintf(key, sizeof(key), "%s.attention.key_length", spec->meta_prefix);
    cfg.head_dim = (bdna_gguf_get_u32(g, key, &u) && u > 0)
                       ? (int)u : (cfg.hidden_size / cfg.n_heads);
    if (cfg.head_dim <= 0 || (cfg.head_dim % 2) != 0) {
        set_err(err, err_cap, "invalid head_dim"); return BDNA_ERR_CORRUPT;
    }
    cfg.q_dim = cfg.n_heads * cfg.head_dim;
    cfg.kv_dim = cfg.n_kv_heads * cfg.head_dim;
    snprintf(key, sizeof(key), "%s.attention.layer_norm_rms_epsilon", spec->meta_prefix);
    if (!bdna_gguf_get_f32(g, key, &cfg.rms_norm_eps)) cfg.rms_norm_eps = 1e-6f;
    snprintf(key, sizeof(key), "%s.rope.freq_base", spec->meta_prefix);
    if (!bdna_gguf_get_f32(g, key, &cfg.rope_theta)) cfg.rope_theta = 1000000.0f;
    snprintf(key, sizeof(key), "%s.context_length", spec->meta_prefix);
    cfg.model_context_length = (bdna_gguf_get_u32(g, key, &u) && u > 0) ? (int)u : 32768;
    cfg.active_context_length = ctx_size < cfg.model_context_length ? ctx_size : cfg.model_context_length;
    if (bdna_gguf_get_u32(g, "tokenizer.ggml.bos_token_id", &u)) cfg.bos_token_id = (int)u;
    if (bdna_gguf_get_u32(g, "tokenizer.ggml.eos_token_id", &u)) cfg.eos_token_id = (int)u;
    if (bdna_gguf_get_u32(g, "tokenizer.ggml.padding_token_id", &u)) cfg.pad_token_id = (int)u;

    const bdna_gguf_kv_t* kv_toks = bdna_gguf_find_kv(g, "tokenizer.ggml.tokens");
    if (!kv_toks || kv_toks->type != BDNA_GGUF_TYPE_ARRAY || kv_toks->array_len == 0) {
        set_err(err, err_cap, "missing tokenizer.ggml.tokens"); return BDNA_ERR_CORRUPT;
    }
    cfg.vocab_size = (int)kv_toks->array_len;
    cfg.tied_embeddings = (bdna_gguf_find_tensor(g, "output.weight") == NULL) ? 1 : 0;
    *out = cfg;
    return BDNA_OK;
}

static uint64_t calc_kv_bytes(const bdna_qwen3_config_t* c, int cap_tokens) {
    size_t elem = (c->kv_type == BDNA_KV_F16) ? sizeof(uint16_t) : sizeof(float);
    return (uint64_t)c->n_layers * (uint64_t)cap_tokens * (uint64_t)c->kv_dim * 2u * elem;
}

static bdna_status_t ensure_kv_cap(bdna_qwen3_model_t* m, int needed_tokens) {
    const bdna_qwen3_config_t* c = &m->cfg;
    if (needed_tokens <= m->kv_cap) return BDNA_OK;
    if (needed_tokens > c->active_context_length) return BDNA_ERR_INVALID;
    int new_cap = m->kv_cap > 0 ? m->kv_cap : 256;
    while (new_cap < needed_tokens) {
        if (new_cap >= c->active_context_length / 2) { new_cap = c->active_context_length; break; }
        new_cap *= 2;
    }
    if (new_cap > c->active_context_length) new_cap = c->active_context_length;

    size_t elem = (c->kv_type == BDNA_KV_F16) ? sizeof(uint16_t) : sizeof(float);
    size_t per_tok_bytes = (size_t)c->kv_dim * elem;
    size_t new_layer_bytes = (size_t)new_cap * per_tok_bytes;
    size_t old_layer_bytes = (size_t)m->kv_cap * per_tok_bytes;
    size_t copy_bytes = (size_t)(m->cur_pos < m->kv_cap ? m->cur_pos : m->kv_cap) * per_tok_bytes;

    void* nk = calloc((size_t)c->n_layers * (size_t)new_cap * (size_t)c->kv_dim, elem);
    void* nv = calloc((size_t)c->n_layers * (size_t)new_cap * (size_t)c->kv_dim, elem);
    if (!nk || !nv) { free(nk); free(nv); return BDNA_ERR_NOMEM; }

    for (int l = 0; l < c->n_layers; l++) {
        if (copy_bytes > 0) {
            memcpy((uint8_t*)nk + (size_t)l * new_layer_bytes,
                   (const uint8_t*)m->k_cache + (size_t)l * old_layer_bytes, copy_bytes);
            memcpy((uint8_t*)nv + (size_t)l * new_layer_bytes,
                   (const uint8_t*)m->v_cache + (size_t)l * old_layer_bytes, copy_bytes);
        }
    }
    free(m->k_cache); free(m->v_cache);
    m->k_cache = nk;
    m->v_cache = nv;
    m->kv_cap = new_cap;
    m->mem.kv_cap_tokens = new_cap;
    m->mem.kv_allocated_bytes = calc_kv_bytes(c, new_cap);
    return BDNA_OK;
}

bdna_status_t bdna_qwen3_estimate_memory(const bdna_gguf_t* gguf,
                                         int ctx_size, int n_threads,
                                         int batch_size, bdna_kv_type_t kv_type,
                                         bdna_qwen3_mem_stats_t* out,
                                         char* err, size_t err_cap) {
    if (!gguf || !out) return BDNA_ERR_INVALID;
    memset(out, 0, sizeof(*out));
    if (ctx_size <= 0) ctx_size = 2048;
    if (n_threads <= 0) n_threads = 2;
    if (batch_size <= 0) batch_size = 32;
    bdna_qwen3_config_t cfg;
    bdna_status_t st = parse_arch_config(gguf, ctx_size, kv_type, &cfg, err, err_cap);
    if (st != BDNA_OK) return st;

    uint64_t kv_res = calc_kv_bytes(&cfg, cfg.active_context_length);
    int init_cap = cfg.active_context_length < 256 ? cfg.active_context_length : 256;
    uint64_t kv_init = calc_kv_bytes(&cfg, init_cap);
    uint64_t rope_bytes = (uint64_t)cfg.active_context_length * (uint64_t)(cfg.head_dim / 2) * 2u * sizeof(float);
    size_t hb_blks = (size_t)cfg.hidden_size / BDNA_GGML_QK_K;
    size_t qb_blks = (size_t)cfg.q_dim / BDNA_GGML_QK_K;
    size_t fb_blks = (size_t)cfg.intermediate_size / BDNA_GGML_QK_K;
    size_t B = (size_t)batch_size;
    uint64_t scratch_bytes =
        ((uint64_t)cfg.hidden_size * 3u + (uint64_t)cfg.q_dim + (uint64_t)cfg.kv_dim * 2u +
         (uint64_t)n_threads * (uint64_t)cfg.n_heads * (uint64_t)cfg.active_context_length +
         (uint64_t)cfg.intermediate_size * 2u + (uint64_t)cfg.vocab_size +
         (uint64_t)B * (uint64_t)(cfg.hidden_size * 2 + cfg.q_dim * 2 + cfg.kv_dim * 2 + cfg.intermediate_size * 2)) * sizeof(float)
        + (uint64_t)(B + 1) * (uint64_t)(hb_blks + qb_blks + fb_blks) * sizeof(bdna_ggml_q8_k_t);

    out->kv_cache_bytes = kv_res;
    out->kv_allocated_bytes = kv_init;
    out->kv_cap_tokens = init_cap;
    out->rope_bytes = rope_bytes;
    out->scratch_bytes = scratch_bytes;
    out->total_alloc_bytes = kv_res + rope_bytes + scratch_bytes;
    out->model_file_bytes = gguf->file_size;
    out->n_threads = (size_t)n_threads;
    out->ctx_size = cfg.active_context_length;
    out->batch_size = batch_size;
    out->kv_type = kv_type;
    out->tied_embeddings = cfg.tied_embeddings;
    out->os_mem_avail_bytes = bdna_os_mem_available_bytes();
    snprintf(out->arch_name, sizeof(out->arch_name), "%s", bdna_qwen3_arch_name(cfg.arch_id));
    return BDNA_OK;
}

static void kv_store_buf(const bdna_qwen3_config_t* c, void* k_cache, void* v_cache,
                         int kv_cap, int layer, int pos,
                         const float* k_vec, const float* v_vec) {
    size_t base = ((size_t)layer * (size_t)kv_cap + (size_t)pos) * (size_t)c->kv_dim;
    if (c->kv_type == BDNA_KV_F16) {
        uint16_t* kd = (uint16_t*)k_cache + base;
        uint16_t* vd = (uint16_t*)v_cache + base;
#if defined(BDNA_Q3_HAS_X86)
        if ((bdna_detect_simd() & (BDNA_SIMD_AVX2 | BDNA_SIMD_FMA | BDNA_SIMD_AVX512F))
            == (BDNA_SIMD_AVX2 | BDNA_SIMD_FMA | BDNA_SIMD_AVX512F)) {
            kv_store_f16_f16c(kd, vd, k_vec, v_vec, c->kv_dim);
            return;
        }
#endif
        for (int i = 0; i < c->kv_dim; i++) {
            kd[i] = bdna_ggml_fp32_to_fp16(k_vec[i]);
            vd[i] = bdna_ggml_fp32_to_fp16(v_vec[i]);
        }
    } else {
        memcpy((float*)k_cache + base, k_vec, (size_t)c->kv_dim * sizeof(float));
        memcpy((float*)v_cache + base, v_vec, (size_t)c->kv_dim * sizeof(float));
    }
}

static void kv_store(bdna_qwen3_model_t* m, int layer, int pos,
                     const float* k_vec, const float* v_vec) {
    kv_store_buf(&m->cfg, m->k_cache, m->v_cache, m->kv_cap, layer, pos, k_vec, v_vec);
}

#if defined(BDNA_Q3_HAS_X86)
__attribute__((target("avx2,fma,f16c")))
static float dot_f32_f16_f16c(const float* q, const uint16_t* k, int n) {
    __m256 acc = _mm256_setzero_ps();
    int d = 0;
    for (; d + 8 <= n; d += 8) {
        __m256 kf = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(k + d)));
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(q + d), kf, acc);
    }
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(lo); lo = _mm_add_ps(lo, sh);
    sh = _mm_movehl_ps(sh, lo); lo = _mm_add_ss(lo, sh);
    float s = _mm_cvtss_f32(lo);
    for (; d < n; d++) s += q[d] * bdna_ggml_fp16_to_fp32(k[d]);
    return s;
}

__attribute__((target("avx2,fma,f16c")))
static void axpy_f16_f16c(float* o, const uint16_t* v, float a, int n) {
    __m256 va = _mm256_set1_ps(a);
    int d = 0;
    for (; d + 8 <= n; d += 8) {
        __m256 vf = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(v + d)));
        _mm256_storeu_ps(o + d, _mm256_fmadd_ps(va, vf, _mm256_loadu_ps(o + d)));
    }
    for (; d < n; d++) o[d] += a * bdna_ggml_fp16_to_fp32(v[d]);
}
#endif

static void attend_head_range_buf(bdna_qwen3_model_t* m, int wid,
                                  const void* k_cache, const void* v_cache, int kv_cap,
                                  int layer, int pos,
                                  const float* q_vec, float* out_vec, int h0, int h1) {
    const bdna_qwen3_config_t* c = &m->cfg;
    int kv_mul = c->n_heads / c->n_kv_heads;
    float attn_scale = 1.0f / sqrtf((float)c->head_dim);
    size_t layer_off = (size_t)layer * (size_t)kv_cap * (size_t)c->kv_dim;
    float* att_base = m->att + (size_t)wid * (size_t)c->n_heads * (size_t)c->active_context_length;
#if defined(BDNA_Q3_HAS_X86)
    int use_f16c = ((bdna_detect_simd() & (BDNA_SIMD_AVX2 | BDNA_SIMD_FMA | BDNA_SIMD_AVX512F))
                    == (BDNA_SIMD_AVX2 | BDNA_SIMD_FMA | BDNA_SIMD_AVX512F));
    int use_avx2 = ((bdna_detect_simd() & (BDNA_SIMD_AVX2 | BDNA_SIMD_FMA))
                    == (BDNA_SIMD_AVX2 | BDNA_SIMD_FMA));
#endif

    for (int h = h0; h < h1; h++) {
        int kvh = h / kv_mul;
        const float* qh = q_vec + (size_t)h * c->head_dim;
        float* oh = out_vec + (size_t)h * c->head_dim;

        if (m->attn_mode == BDNA_ATTN_ONLINE) {
            const int TILE = 64;
            float scores[64];
            memset(oh, 0, (size_t)c->head_dim * sizeof(float));
            float m_run = -FLT_MAX, l_run = 0.0f;
            for (int t0 = 0; t0 <= pos; t0 += TILE) {
                int n_tile = (pos + 1 - t0) < TILE ? (pos + 1 - t0) : TILE;
                float m_tile = -FLT_MAX;
                if (c->kv_type == BDNA_KV_F16) {
                    const uint16_t* kl = (const uint16_t*)k_cache + layer_off;
#if defined(BDNA_Q3_HAS_X86)
                    if (use_f16c) {
                        for (int j = 0; j < n_tile; j++) {
                            float s = dot_f32_f16_f16c(qh, kl + (size_t)(t0 + j) * c->kv_dim + (size_t)kvh * c->head_dim, c->head_dim) * attn_scale;
                            scores[j] = s; if (s > m_tile) m_tile = s;
                        }
                    } else
#endif
                    for (int j = 0; j < n_tile; j++) {
                        const uint16_t* kh = kl + (size_t)(t0 + j) * c->kv_dim + (size_t)kvh * c->head_dim;
                        float s = 0.0f;
                        for (int d = 0; d < c->head_dim; d++) s += qh[d] * bdna_ggml_fp16_to_fp32(kh[d]);
                        s *= attn_scale; scores[j] = s; if (s > m_tile) m_tile = s;
                    }
                } else {
                    const float* kl = (const float*)k_cache + layer_off;
                    for (int j = 0; j < n_tile; j++) {
                        const float* kh = kl + (size_t)(t0 + j) * c->kv_dim + (size_t)kvh * c->head_dim;
                        float s = 0.0f;
                        for (int d = 0; d < c->head_dim; d++) s += qh[d] * kh[d];
                        s *= attn_scale; scores[j] = s; if (s > m_tile) m_tile = s;
                    }
                }
                float m_new = m_tile > m_run ? m_tile : m_run;
                float alpha = (l_run == 0.0f) ? 0.0f : expf(m_run - m_new);
                if (alpha != 1.0f) {
                    l_run *= alpha;
                    for (int d = 0; d < c->head_dim; d++) oh[d] *= alpha;
                }
                for (int j = 0; j < n_tile; j++) {
                    float p = expf(scores[j] - m_new);
                    scores[j] = p; l_run += p;
                }
                if (c->kv_type == BDNA_KV_F16) {
                    const uint16_t* vl = (const uint16_t*)v_cache + layer_off;
#if defined(BDNA_Q3_HAS_X86)
                    if (use_f16c) {
                        for (int j = 0; j < n_tile; j++)
                            axpy_f16_f16c(oh, vl + (size_t)(t0 + j) * c->kv_dim + (size_t)kvh * c->head_dim, scores[j], c->head_dim);
                    } else
#endif
                    for (int j = 0; j < n_tile; j++) {
                        const uint16_t* vh = vl + (size_t)(t0 + j) * c->kv_dim + (size_t)kvh * c->head_dim;
                        float a = scores[j];
                        for (int d = 0; d < c->head_dim; d++) oh[d] += a * bdna_ggml_fp16_to_fp32(vh[d]);
                    }
                } else {
                    const float* vl = (const float*)v_cache + layer_off;
                    for (int j = 0; j < n_tile; j++) {
                        const float* vh = vl + (size_t)(t0 + j) * c->kv_dim + (size_t)kvh * c->head_dim;
                        float a = scores[j];
                        for (int d = 0; d < c->head_dim; d++) oh[d] += a * vh[d];
                    }
                }
                m_run = m_new;
            }
            float inv = 1.0f / l_run;
            for (int d = 0; d < c->head_dim; d++) oh[d] *= inv;
            continue;
        }

        float* att_h = att_base + (size_t)h * (size_t)c->active_context_length;
        float max_s = -FLT_MAX;
        if (c->kv_type == BDNA_KV_F16) {
            const uint16_t* kl = (const uint16_t*)k_cache + layer_off;
#if defined(BDNA_Q3_HAS_X86)
            if (use_f16c) {
                for (int t = 0; t <= pos; t++) {
                    float s = dot_f32_f16_f16c(qh, kl + (size_t)t * c->kv_dim + (size_t)kvh * c->head_dim, c->head_dim) * attn_scale;
                    att_h[t] = s; if (s > max_s) max_s = s;
                }
            } else
#endif
            for (int t = 0; t <= pos; t++) {
                const uint16_t* kh = kl + (size_t)t * c->kv_dim + (size_t)kvh * c->head_dim;
                float s = 0.0f;
                for (int d = 0; d < c->head_dim; d++) s += qh[d] * bdna_ggml_fp16_to_fp32(kh[d]);
                s *= attn_scale; att_h[t] = s; if (s > max_s) max_s = s;
            }
        } else {
            const float* kl = (const float*)k_cache + layer_off;
            for (int t = 0; t <= pos; t++) {
                const float* kh = kl + (size_t)t * c->kv_dim + (size_t)kvh * c->head_dim;
                float s = 0.0f;
                for (int d = 0; d < c->head_dim; d++) s += qh[d] * kh[d];
                s *= attn_scale; att_h[t] = s; if (s > max_s) max_s = s;
            }
        }
#if defined(BDNA_Q3_HAS_X86)
        if (use_avx2) softmax_avx2(att_h, pos + 1, max_s);
        else
#endif
        {
            float sum = 0.0f;
            for (int t = 0; t <= pos; t++) { float e = expf(att_h[t] - max_s); att_h[t] = e; sum += e; }
            float inv = 1.0f / sum;
            for (int t = 0; t <= pos; t++) att_h[t] *= inv;
        }
        memset(oh, 0, (size_t)c->head_dim * sizeof(float));
        if (c->kv_type == BDNA_KV_F16) {
            const uint16_t* vl = (const uint16_t*)v_cache + layer_off;
#if defined(BDNA_Q3_HAS_X86)
            if (use_f16c) {
                for (int t = 0; t <= pos; t++)
                    axpy_f16_f16c(oh, vl + (size_t)t * c->kv_dim + (size_t)kvh * c->head_dim, att_h[t], c->head_dim);
            } else
#endif
            for (int t = 0; t <= pos; t++) {
                const uint16_t* vh = vl + (size_t)t * c->kv_dim + (size_t)kvh * c->head_dim;
                float a = att_h[t];
                for (int d = 0; d < c->head_dim; d++) oh[d] += a * bdna_ggml_fp16_to_fp32(vh[d]);
            }
        } else {
            const float* vl = (const float*)v_cache + layer_off;
            for (int t = 0; t <= pos; t++) {
                const float* vh = vl + (size_t)t * c->kv_dim + (size_t)kvh * c->head_dim;
                float a = att_h[t];
                for (int d = 0; d < c->head_dim; d++) oh[d] += a * vh[d];
            }
        }
    }
}

static void attend_head_range(bdna_qwen3_model_t* m, int wid, int layer, int pos,
                              const float* q_vec, float* out_vec, int h0, int h1) {
    attend_head_range_buf(m, wid, m->k_cache, m->v_cache, m->kv_cap, layer, pos, q_vec, out_vec, h0, h1);
}

typedef struct {
    bdna_qwen3_model_t* m;
    int layer;
    int pos;
    const float* q_vec;
    float* out_vec;
} dec_attn_ctx_t;

static void dec_attn_task(void* arg, int wid, size_t i0, size_t i1) {
    dec_attn_ctx_t* ac = (dec_attn_ctx_t*)arg;
    attend_head_range(ac->m, wid, ac->layer, ac->pos, ac->q_vec, ac->out_vec, (int)i0, (int)i1);
}

static void attend_one_wid(bdna_qwen3_model_t* m, int wid, int layer, int pos,
                           const float* q_vec, float* out_vec) {
    attend_head_range(m, wid, layer, pos, q_vec, out_vec, 0, m->cfg.n_heads);
}

static void attend_one_parallel(bdna_qwen3_model_t* m, int layer, int pos,
                                const float* q_vec, float* out_vec) {
    if (m->pool.n_threads <= 1 || pos < 32) {
        attend_head_range(m, 0, layer, pos, q_vec, out_vec, 0, m->cfg.n_heads);
        return;
    }
    dec_attn_ctx_t ac = { .m = m, .layer = layer, .pos = pos, .q_vec = q_vec, .out_vec = out_vec };
    pool_for(m, (size_t)m->cfg.n_heads, dec_attn_task, &ac);
}

typedef struct {
    bdna_qwen3_model_t* m;
    const qwen3_layer_t* ly;
    int layer;
    int base_pos;
    int can_q8_h;
    int can_q8_q;
    int can_q8_f;
    size_t n_tok;
    const float* norm_w;
    bdna_ggml_q8_k_t* q8_dst;
} pf_ctx_t;

static void pf_norm_q8_task(void* arg, int wid, size_t i0, size_t i1) {
    (void)wid;
    pf_ctx_t* pc = (pf_ctx_t*)arg;
    bdna_qwen3_model_t* m = pc->m;
    const bdna_qwen3_config_t* c = &m->cfg;
    size_t hb_blks = (size_t)c->hidden_size / BDNA_GGML_QK_K;
    for (size_t t = i0; t < i1; t++) {
        float* xbt = m->b_xb + t * (size_t)c->hidden_size;
        rmsnorm(xbt, m->b_x + t * (size_t)c->hidden_size, pc->norm_w, c->hidden_size, c->rms_norm_eps);
        if (pc->can_q8_h)
            bdna_ggml_quantize_row_q8_k(xbt, pc->q8_dst + t * hb_blks, (size_t)c->hidden_size);
    }
}

static void pf_qk_rope_kv_task(void* arg, int wid, size_t i0, size_t i1) {
    (void)wid;
    pf_ctx_t* pc = (pf_ctx_t*)arg;
    bdna_qwen3_model_t* m = pc->m;
    const bdna_qwen3_config_t* c = &m->cfg;
    const qwen3_layer_t* ly = pc->ly;
    int half = c->head_dim / 2;
    for (size_t t = i0; t < i1; t++) {
        int pos = pc->base_pos + (int)t;
        float* qt = m->b_q + t * (size_t)c->q_dim;
        float* kt = m->b_k + t * (size_t)c->kv_dim;
        float* vt = m->b_v + t * (size_t)c->kv_dim;
        if (c->has_qk_norm && ly->attn_q_norm && ly->attn_k_norm) {
            for (int h = 0; h < c->n_heads; h++)
                rmsnorm_inplace(qt + (size_t)h * c->head_dim, (const float*)ly->attn_q_norm->data, c->head_dim, c->rms_norm_eps);
            for (int h = 0; h < c->n_kv_heads; h++)
                rmsnorm_inplace(kt + (size_t)h * c->head_dim, (const float*)ly->attn_k_norm->data, c->head_dim, c->rms_norm_eps);
        }
        apply_rope_neox(qt, c->n_heads, c->head_dim, m->rope_cos + (size_t)pos * half, m->rope_sin + (size_t)pos * half);
        apply_rope_neox(kt, c->n_kv_heads, c->head_dim, m->rope_cos + (size_t)pos * half, m->rope_sin + (size_t)pos * half);
        kv_store(m, pc->layer, pos, kt, vt);
    }
}

static void pf_attn_q8_task(void* arg, int wid, size_t i0, size_t i1) {
    (void)i0; (void)i1;
    pf_ctx_t* pc = (pf_ctx_t*)arg;
    bdna_qwen3_model_t* m = pc->m;
    const bdna_qwen3_config_t* c = &m->cfg;
    size_t qb_blks = (size_t)c->q_dim / BDNA_GGML_QK_K;
    size_t n_thr = (size_t)(m->pool.n_threads > 0 ? m->pool.n_threads : 1);
    size_t n_tok = pc->n_tok;
    if (n_thr <= 1 || n_tok < 4) {
        for (size_t t = 0; t < n_tok; t++) {
            int pos = pc->base_pos + (int)t;
            float* qt = m->b_q + t * (size_t)c->q_dim;
            float* ot = m->b_xb2 + t * (size_t)c->q_dim;
            attend_one_wid(m, 0, pc->layer, pos, qt, ot);
            if (pc->can_q8_q)
                bdna_ggml_quantize_row_q8_k(ot, m->b_q8k_q + t * qb_blks, (size_t)c->q_dim);
        }
        return;
    }
    /* Strided assignment balances triangular causal attention work across all threads! */
    for (size_t t = (size_t)wid; t < n_tok; t += n_thr) {
        int pos = pc->base_pos + (int)t;
        float* qt = m->b_q + t * (size_t)c->q_dim;
        float* ot = m->b_xb2 + t * (size_t)c->q_dim;
        attend_one_wid(m, wid, pc->layer, pos, qt, ot);
        if (pc->can_q8_q)
            bdna_ggml_quantize_row_q8_k(ot, m->b_q8k_q + t * qb_blks, (size_t)c->q_dim);
    }
}

static void pf_silu_q8_task(void* arg, int wid, size_t i0, size_t i1) {
    (void)wid;
    pf_ctx_t* pc = (pf_ctx_t*)arg;
    bdna_qwen3_model_t* m = pc->m;
    const bdna_qwen3_config_t* c = &m->cfg;
    size_t fb_blks = (size_t)c->intermediate_size / BDNA_GGML_QK_K;
    for (size_t t = i0; t < i1; t++) {
        float* hbt = m->b_hb + t * (size_t)c->intermediate_size;
        const float* hb2t = m->b_hb2 + t * (size_t)c->intermediate_size;
        silu_mul_row(hbt, hb2t, c->intermediate_size);
        if (pc->can_q8_f)
            bdna_ggml_quantize_row_q8_k(hbt, m->b_q8k_ffn + t * fb_blks, (size_t)c->intermediate_size);
    }
}

bdna_status_t bdna_qwen3_load(const char* gguf_path,
                              const bdna_qwen3_load_opts_t* opts,
                              bdna_qwen3_model_t** out,
                              char* err, size_t err_cap) {
    if (!gguf_path || !out) return BDNA_ERR_INVALID;
    *out = NULL;

    bdna_qwen3_load_opts_t lo = {0};
    if (opts) lo = *opts;
    if (lo.ctx_size <= 0) lo.ctx_size = 2048;
    if (lo.n_threads <= 0) lo.n_threads = 2;
    if (lo.n_threads > 16) lo.n_threads = 16;
    if (lo.batch_size <= 0) lo.batch_size = 32;
    if (lo.batch_size > 64) lo.batch_size = 64;

    bdna_qkernel_mode_t req_mode = lo.force_scalar ? BDNA_QKERNEL_SCALAR : lo.kernel_mode;
    bdna_ggml_quant_set_kernel_mode(req_mode);
    bdna_qkernel_mode_t active_mode = bdna_ggml_quant_active_mode();
    if (req_mode != BDNA_QKERNEL_AUTO && active_mode != req_mode) {
        set_err(err, err_cap, "requested kernel '%s' is not supported on this CPU",
                bdna_ggml_quant_mode_name(req_mode));
        return BDNA_ERR_UNSUPPORTED;
    }

    bdna_gguf_t* g = NULL;
    bdna_status_t st = bdna_gguf_open(gguf_path, &g, err, err_cap);
    if (st != BDNA_OK) return st;

    bdna_qwen3_config_t cfg;
    st = parse_arch_config(g, lo.ctx_size, lo.kv_type, &cfg, err, err_cap);
    if (st != BDNA_OK) { bdna_gguf_close(g); return st; }

    /* Reject qwen2 files with QKV biases until bias addition is wired. */
    if (cfg.arch_id == BDNA_ARCH_QWEN2) {
        if (bdna_gguf_find_tensor(g, "blk.0.attn_q.bias")) {
            set_err(err, err_cap, "qwen2 QKV bias tensors are not yet implemented in Helix 3.4");
            bdna_gguf_close(g);
            return BDNA_ERR_UNSUPPORTED;
        }
    }

    size_t kv_elem_bytes = (cfg.kv_type == BDNA_KV_F16) ? sizeof(uint16_t) : sizeof(float);
    uint64_t kv_bytes = calc_kv_bytes(&cfg, cfg.active_context_length);
    int init_kv_cap = cfg.active_context_length < 256 ? cfg.active_context_length : 256;
    uint64_t kv_init_bytes = calc_kv_bytes(&cfg, init_kv_cap);
    uint64_t rope_bytes = (uint64_t)cfg.active_context_length * (uint64_t)(cfg.head_dim / 2) * 2u * sizeof(float);
    size_t hb_blks = (size_t)cfg.hidden_size / BDNA_GGML_QK_K;
    size_t qb_blks = (size_t)cfg.q_dim / BDNA_GGML_QK_K;
    size_t fb_blks = (size_t)cfg.intermediate_size / BDNA_GGML_QK_K;
    size_t B = (size_t)lo.batch_size;
    uint64_t scratch_bytes =
        ((uint64_t)cfg.hidden_size * 3u + (uint64_t)cfg.q_dim + (uint64_t)cfg.kv_dim * 2u +
         (uint64_t)lo.n_threads * (uint64_t)cfg.n_heads * (uint64_t)cfg.active_context_length +
         (uint64_t)cfg.intermediate_size * 2u + (uint64_t)cfg.vocab_size +
         (uint64_t)B * (uint64_t)(cfg.hidden_size * 2 + cfg.q_dim * 2 + cfg.kv_dim * 2 + cfg.intermediate_size * 2)) * sizeof(float)
        + (uint64_t)(B + 1) * (uint64_t)(hb_blks + qb_blks + fb_blks) * sizeof(bdna_ggml_q8_k_t);

    uint64_t os_avail = bdna_os_mem_available_bytes();
    uint64_t total_alloc = kv_bytes + rope_bytes + scratch_bytes;
    if (lo.memory_limit_mb > 0 && total_alloc + g->file_size > lo.memory_limit_mb * 1024ULL * 1024ULL) {
        set_err(err, err_cap, "estimated footprint (%.1f MiB) exceeds --memory-limit-mb %llu",
                (double)(total_alloc + g->file_size) / (1024.0 * 1024.0),
                (unsigned long long)lo.memory_limit_mb);
        bdna_gguf_close(g);
        return BDNA_ERR_NOMEM;
    }

    bdna_qwen3_model_t* m = (bdna_qwen3_model_t*)calloc(1, sizeof(*m));
    if (!m) { bdna_gguf_close(g); return BDNA_ERR_NOMEM; }
    m->gguf = g;
    m->cfg = cfg;
    m->kernel_mode = active_mode;
    m->attn_mode = lo.attn_mode;
    m->batch_size = lo.batch_size;
    m->gpu_mode = lo.gpu_mode;
    m->gpu_min_work = lo.gpu_min_work > 0 ? lo.gpu_min_work : 65536ULL;
    m->kv_cap = init_kv_cap;
    m->mem.kv_cache_bytes = kv_bytes;
    m->mem.kv_allocated_bytes = kv_init_bytes;
    m->mem.kv_cap_tokens = init_kv_cap;
    m->mem.os_mem_avail_bytes = os_avail;
    m->mem.rope_bytes = rope_bytes;
    m->mem.scratch_bytes = scratch_bytes;
    m->mem.total_alloc_bytes = kv_init_bytes + rope_bytes + scratch_bytes;
    m->mem.model_file_bytes = g->file_size;
    m->mem.n_threads = (size_t)lo.n_threads;
    m->mem.ctx_size = cfg.active_context_length;
    m->mem.batch_size = lo.batch_size;
    m->mem.kv_type = cfg.kv_type;
    m->mem.active_kernel = active_mode;
    m->mem.tied_embeddings = cfg.tied_embeddings;
    snprintf(m->mem.arch_name, sizeof(m->mem.arch_name), "%s", bdna_qwen3_arch_name(cfg.arch_id));

    m->token_embd = require_tensor_2d(g, "token_embd.weight", (uint64_t)cfg.hidden_size, (uint64_t)cfg.vocab_size, err, err_cap);
    m->output_norm = require_norm_1d(g, "output_norm.weight", (uint64_t)cfg.hidden_size, err, err_cap);
    if (!m->token_embd || !m->output_norm) { bdna_qwen3_destroy(m); return BDNA_ERR_CORRUPT; }
    if (bdna_gguf_find_tensor(g, "output.weight")) {
        m->output_weight = require_tensor_2d(g, "output.weight", (uint64_t)cfg.hidden_size, (uint64_t)cfg.vocab_size, err, err_cap);
        if (!m->output_weight) { bdna_qwen3_destroy(m); return BDNA_ERR_CORRUPT; }
        m->cfg.tied_embeddings = 0;
        m->mem.tied_embeddings = 0;
    } else {
        m->output_weight = m->token_embd;
        m->cfg.tied_embeddings = 1;
        m->mem.tied_embeddings = 1;
    }

    m->layers = (qwen3_layer_t*)calloc((size_t)cfg.n_layers, sizeof(qwen3_layer_t));
    if (!m->layers) { bdna_qwen3_destroy(m); return BDNA_ERR_NOMEM; }
    char tname[128];
    for (int l = 0; l < cfg.n_layers; l++) {
        qwen3_layer_t* ly = &m->layers[l];
        snprintf(tname, sizeof(tname), "blk.%d.attn_norm.weight", l); ly->attn_norm = require_norm_1d(g, tname, (uint64_t)cfg.hidden_size, err, err_cap);
        snprintf(tname, sizeof(tname), "blk.%d.attn_q.weight", l);    ly->attn_q = require_tensor_2d(g, tname, (uint64_t)cfg.hidden_size, (uint64_t)cfg.q_dim, err, err_cap);
        snprintf(tname, sizeof(tname), "blk.%d.attn_k.weight", l);    ly->attn_k = require_tensor_2d(g, tname, (uint64_t)cfg.hidden_size, (uint64_t)cfg.kv_dim, err, err_cap);
        snprintf(tname, sizeof(tname), "blk.%d.attn_v.weight", l);    ly->attn_v = require_tensor_2d(g, tname, (uint64_t)cfg.hidden_size, (uint64_t)cfg.kv_dim, err, err_cap);
        snprintf(tname, sizeof(tname), "blk.%d.attn_output.weight", l); ly->attn_output = require_tensor_2d(g, tname, (uint64_t)cfg.q_dim, (uint64_t)cfg.hidden_size, err, err_cap);
        if (cfg.has_qk_norm) {
            snprintf(tname, sizeof(tname), "blk.%d.attn_q_norm.weight", l); ly->attn_q_norm = require_norm_1d(g, tname, (uint64_t)cfg.head_dim, err, err_cap);
            snprintf(tname, sizeof(tname), "blk.%d.attn_k_norm.weight", l); ly->attn_k_norm = require_norm_1d(g, tname, (uint64_t)cfg.head_dim, err, err_cap);
        }
        snprintf(tname, sizeof(tname), "blk.%d.ffn_norm.weight", l);  ly->ffn_norm = require_norm_1d(g, tname, (uint64_t)cfg.hidden_size, err, err_cap);
        snprintf(tname, sizeof(tname), "blk.%d.ffn_gate.weight", l);  ly->ffn_gate = require_tensor_2d(g, tname, (uint64_t)cfg.hidden_size, (uint64_t)cfg.intermediate_size, err, err_cap);
        snprintf(tname, sizeof(tname), "blk.%d.ffn_up.weight", l);    ly->ffn_up = require_tensor_2d(g, tname, (uint64_t)cfg.hidden_size, (uint64_t)cfg.intermediate_size, err, err_cap);
        snprintf(tname, sizeof(tname), "blk.%d.ffn_down.weight", l);  ly->ffn_down = require_tensor_2d(g, tname, (uint64_t)cfg.intermediate_size, (uint64_t)cfg.hidden_size, err, err_cap);
        if (!ly->attn_norm || !ly->attn_q || !ly->attn_k || !ly->attn_v || !ly->attn_output ||
            (cfg.has_qk_norm && (!ly->attn_q_norm || !ly->attn_k_norm)) || !ly->ffn_norm ||
            !ly->ffn_gate || !ly->ffn_up || !ly->ffn_down) {
            bdna_qwen3_destroy(m);
            return BDNA_ERR_CORRUPT;
        }
    }

    st = bdna_qwen3_tokenizer_load(g, &m->tok, err, err_cap);
    if (st != BDNA_OK) { bdna_qwen3_destroy(m); return st; }

    int half = cfg.head_dim / 2;
    m->rope_cos = (float*)malloc((size_t)cfg.active_context_length * (size_t)half * sizeof(float));
    m->rope_sin = (float*)malloc((size_t)cfg.active_context_length * (size_t)half * sizeof(float));
    m->k_cache = calloc((size_t)cfg.n_layers * (size_t)init_kv_cap * (size_t)cfg.kv_dim, kv_elem_bytes);
    m->v_cache = calloc((size_t)cfg.n_layers * (size_t)init_kv_cap * (size_t)cfg.kv_dim, kv_elem_bytes);
    m->x      = (float*)calloc((size_t)cfg.hidden_size, sizeof(float));
    m->xb     = (float*)calloc((size_t)cfg.hidden_size, sizeof(float));
    m->xb2    = (float*)calloc((size_t)cfg.q_dim, sizeof(float));
    m->q      = (float*)calloc((size_t)cfg.q_dim, sizeof(float));
    m->k      = (float*)calloc((size_t)cfg.kv_dim, sizeof(float));
    m->v      = (float*)calloc((size_t)cfg.kv_dim, sizeof(float));
    m->att    = (float*)calloc((size_t)lo.n_threads * (size_t)cfg.n_heads * (size_t)cfg.active_context_length, sizeof(float));
    m->hb     = (float*)calloc((size_t)cfg.intermediate_size, sizeof(float));
    m->hb2    = (float*)calloc((size_t)cfg.intermediate_size, sizeof(float));
    m->logits = (float*)calloc((size_t)cfg.vocab_size, sizeof(float));

    m->q8k_hidden = (bdna_ggml_q8_k_t*)calloc(hb_blks ? hb_blks : 1, sizeof(bdna_ggml_q8_k_t));
    m->q8k_q      = (bdna_ggml_q8_k_t*)calloc(qb_blks ? qb_blks : 1, sizeof(bdna_ggml_q8_k_t));
    m->q8k_ffn    = (bdna_ggml_q8_k_t*)calloc(fb_blks ? fb_blks : 1, sizeof(bdna_ggml_q8_k_t));

    m->b_x   = (float*)calloc(B * (size_t)cfg.hidden_size, sizeof(float));
    m->b_xb  = (float*)calloc(B * (size_t)cfg.hidden_size, sizeof(float));
    m->b_xb2 = (float*)calloc(B * (size_t)cfg.q_dim, sizeof(float));
    m->b_q   = (float*)calloc(B * (size_t)cfg.q_dim, sizeof(float));
    m->b_k   = (float*)calloc(B * (size_t)cfg.kv_dim, sizeof(float));
    m->b_v   = (float*)calloc(B * (size_t)cfg.kv_dim, sizeof(float));
    m->b_hb  = (float*)calloc(B * (size_t)cfg.intermediate_size, sizeof(float));
    m->b_hb2 = (float*)calloc(B * (size_t)cfg.intermediate_size, sizeof(float));
    m->b_q8k_hidden = (bdna_ggml_q8_k_t*)calloc(B * (hb_blks ? hb_blks : 1), sizeof(bdna_ggml_q8_k_t));
    m->b_q8k_q      = (bdna_ggml_q8_k_t*)calloc(B * (qb_blks ? qb_blks : 1), sizeof(bdna_ggml_q8_k_t));
    m->b_q8k_ffn    = (bdna_ggml_q8_k_t*)calloc(B * (fb_blks ? fb_blks : 1), sizeof(bdna_ggml_q8_k_t));

    if (!m->rope_cos || !m->rope_sin || !m->k_cache || !m->v_cache ||
        !m->x || !m->xb || !m->xb2 || !m->q || !m->k || !m->v ||
        !m->att || !m->hb || !m->hb2 || !m->logits ||
        !m->q8k_hidden || !m->q8k_q || !m->q8k_ffn ||
        !m->b_x || !m->b_xb || !m->b_xb2 || !m->b_q || !m->b_k || !m->b_v ||
        !m->b_hb || !m->b_hb2 || !m->b_q8k_hidden || !m->b_q8k_q || !m->b_q8k_ffn) {
        set_err(err, err_cap, "OOM allocating KV-cache or scratch buffers");
        bdna_qwen3_destroy(m);
        return BDNA_ERR_NOMEM;
    }

    for (int pos = 0; pos < cfg.active_context_length; pos++) {
        float* cp = m->rope_cos + (size_t)pos * half;
        float* sp = m->rope_sin + (size_t)pos * half;
        for (int i = 0; i < half; i++) {
            double freq = 1.0 / pow((double)cfg.rope_theta, (double)(2 * i) / (double)cfg.head_dim);
            double angle = (double)pos * freq;
            cp[i] = (float)cos(angle);
            sp[i] = (float)sin(angle);
        }
    }

    pool_init(&m->pool, lo.n_threads);
    m->mem.n_threads = (size_t)m->pool.n_threads;
    { const char* pe = getenv("HELIX_PROFILE"); m->prof_on = (pe && pe[0] == '1'); }

#if defined(BDNA_HAVE_AVX512_VNNI_KERNELS)
    if (active_mode == BDNA_QKERNEL_AVX512_VNNI && !lo.disable_repack) {
        /* Guard against OOM on 8 GB hosts: check OS MemAvailable before repacking. */
        uint64_t avail_now = bdna_os_mem_available_bytes();
        uint64_t headroom = 384ULL * 1024ULL * 1024ULL;
        int safe_repack = (avail_now == 0) || (avail_now > g->file_size / 2 + headroom);
        if (safe_repack) {
            uint64_t rp = 0;
            for (int l = 0; l < cfg.n_layers; l++) {
                qwen3_layer_t* ly = &m->layers[l];
                ly->attn_q_p16      = maybe_repack_tensor_p16(ly->attn_q, &rp);
                ly->attn_k_p16      = maybe_repack_tensor_p16(ly->attn_k, &rp);
                ly->attn_v_p16      = maybe_repack_tensor_p16(ly->attn_v, &rp);
                ly->attn_output_p16 = maybe_repack_tensor_p16(ly->attn_output, &rp);
                ly->ffn_gate_p16    = maybe_repack_tensor_p16(ly->ffn_gate, &rp);
                ly->ffn_up_p16      = maybe_repack_tensor_p16(ly->ffn_up, &rp);
                ly->ffn_down_p16    = maybe_repack_tensor_p16(ly->ffn_down, &rp);
            }
            if (m->output_weight != m->token_embd) {
                m->output_p16 = maybe_repack_tensor_p16(m->output_weight, &rp);
            } else {
                /* Tied embeddings (e.g. Qwen3-1.7B / 4B): keep token_embd mmap intact for lookups,
                 * repack a separate p16 copy ONLY when MemAvailable has >= 512 MiB headroom. */
                size_t need = bdna_ggml_repack_p16_bytes(m->output_weight->type,
                                                         (size_t)m->output_weight->dims[1],
                                                         (size_t)m->output_weight->dims[0]);
                uint64_t avail_tied = bdna_os_mem_available_bytes();
                if (need > 0 && (avail_tied == 0 || avail_tied > (uint64_t)need + 512ULL * 1024ULL * 1024ULL)) {
                    size_t rb = 0;
                    m->output_p16 = bdna_ggml_repack_p16(m->output_weight->type, m->output_weight->data,
                                                         (size_t)m->output_weight->dims[1],
                                                         (size_t)m->output_weight->dims[0], &rb);
                    if (m->output_p16) rp += rb;
                }
            }
            m->repack_bytes = rp;
            m->mem.repack_bytes = rp;
            m->mem.total_alloc_bytes += rp;
        }
    }
#endif
    /* Helix 5.0 Milestone B.2: Initialize unified memory manager & cost-based planner. */
    m->cost_prof = helix_plan_profile_measured_host_tgl();
    if (helix_mem_mgr_create(&m->mem_mgr) == HELIX_OK) {
        (void)helix_mem_reserve(m->mem_mgr, HELIX_MEM_POOL_MMAP_WEIGHTS, (uint64_t)g->file_size);
        if (m->repack_bytes > 0) {
            (void)helix_mem_reserve(m->mem_mgr, HELIX_MEM_POOL_HOST_RAM, m->repack_bytes);
        }
    }
    /* Helix 4.5/5.0-MB2: Upload persistent quantized Q4_K/Q6_K/Q8_0 weights to Vulkan GPU.
     * Enforces memory-manager budget; on failure/OOM falls back cleanly to CPU p16. */
    if (m->gpu_mode != BDNA_GPU_OFF) {
        /* Lazy hybrid check: if exec_planner routes every Qwen3 shape to CPU (e.g.
         * Intel UHD GT2 vs AVX-512 VNNI p16), skip eager 372+ MiB GPU weight upload! */
        int hybrid_wants_gpu = (m->gpu_mode == BDNA_GPU_VULKAN);
        if (!hybrid_wants_gpu) {
            uint32_t probe_m[2] = { 1u, (uint32_t)m->batch_size };
            uint32_t probe_n[3] = { (uint32_t)cfg.q_dim, (uint32_t)cfg.intermediate_size, (uint32_t)cfg.vocab_size };
            uint32_t probe_k[3] = { (uint32_t)cfg.hidden_size, (uint32_t)cfg.intermediate_size, (uint32_t)cfg.hidden_size };
            helix_quant_id_t probe_q[2] = { HELIX_QT_Q4_K, HELIX_QT_Q6_K };
            for (int mi = 0; mi < 2 && !hybrid_wants_gpu; mi++) {
                for (int si = 0; si < 3 && !hybrid_wants_gpu; si++) {
                    for (int qi = 0; qi < 2 && !hybrid_wants_gpu; qi++) {
                        helix_plan_node_t pn = {
                            .op = probe_m[mi] > 1 ? HELIX_OP_QMATMUL : HELIX_OP_GEMV,
                            .weight_quant = probe_q[qi],
                            .m = probe_m[mi], .n = probe_n[si], .k = probe_k[si],
                            .weights_on_gpu = 1, .allow_gpu = 1,
                        };
                        helix_plan_decision_t pd;
                        if (helix_plan_decide_op(&m->cost_prof, &pn, &pd) == HELIX_OK &&
                            pd.chosen != HELIX_BK_CPU) {
                            hybrid_wants_gpu = 1;
                        }
                    }
                }
            }
        }
        char vk_err[256] = {0};
        if (!hybrid_wants_gpu) {
            m->planner_cpu_choices++; /* skipped eager GPU upload cleanly */
        } else if (helix_bk_open(HELIX_BK_VULKAN, &m->vk_ctx, vk_err, sizeof(vk_err)) == HELIX_OK) {
            helix_vk_perf_v2_t vinfo;
            helix_vk_perf_stats_v2(m->vk_ctx, &vinfo);
            m->cost_prof.gpu_available = 1;
            m->cost_prof.gpu_is_discrete = (vinfo.dedicated_vram_bytes > 0);
            m->cost_prof.gpu_free_bytes = vinfo.dedicated_vram_bytes > 0
                                              ? vinfo.dedicated_vram_bytes
                                              : vinfo.shared_heap_bytes;
            if (m->mem_mgr) {
                helix_mem_set_budget(m->mem_mgr, HELIX_MEM_POOL_DEDICATED_VRAM, vinfo.dedicated_vram_bytes);
                helix_mem_set_budget(m->mem_mgr, HELIX_MEM_POOL_SHARED_IGPU, vinfo.shared_heap_bytes);
                uint64_t p_budget = vinfo.dedicated_vram_bytes > 0
                                        ? vinfo.dedicated_vram_bytes
                                        : vinfo.shared_heap_bytes;
                if (p_budget > 0) helix_mem_set_budget(m->mem_mgr, HELIX_MEM_POOL_PERSIST_GPU, p_budget);
            }
            size_t max_in = (size_t)(cfg.hidden_size > cfg.q_dim ? cfg.hidden_size : cfg.q_dim);
            if ((size_t)cfg.intermediate_size > max_in) max_in = (size_t)cfg.intermediate_size;
            size_t max_out = max_in > (size_t)cfg.vocab_size ? max_in : (size_t)cfg.vocab_size;
            size_t max_group_y = (size_t)(cfg.q_dim + 2 * cfg.kv_dim) + 1024u;
            if ((size_t)(2 * cfg.intermediate_size) + 1024u > max_group_y)
                max_group_y = (size_t)(2 * cfg.intermediate_size) + 1024u;
            if (max_group_y > max_out) max_out = max_group_y;
            size_t B_sz = (size_t)m->batch_size;
            uint64_t avail_vk = bdna_os_mem_available_bytes();
            int ok_vk = (avail_vk == 0 || avail_vk > g->file_size + 128ULL * 1024ULL * 1024ULL);
            if (ok_vk && helix_vk_alloc_scratch(m->vk_ctx, B_sz * max_in * sizeof(float),
                                                B_sz * max_out * sizeof(float)) == HELIX_OK) {
                for (int l = 0; l < cfg.n_layers && ok_vk; l++) {
                    qwen3_layer_t* ly = &m->layers[l];
                    const bdna_gguf_tensor_t* ts[7] = {
                        ly->attn_q, ly->attn_k, ly->attn_v, ly->attn_output,
                        ly->ffn_gate, ly->ffn_up, ly->ffn_down
                    };
                    helix_bk_buf_t** dst[7] = {
                        &ly->vk_q, &ly->vk_k, &ly->vk_v, &ly->vk_o,
                        &ly->vk_gate, &ly->vk_up, &ly->vk_down
                    };
                    for (int k = 0; k < 7; k++) {
                        if (helix_vk_quant_supported(ts[k]->type)) {
                            uint64_t pad_b = ((uint64_t)ts[k]->byte_size + 3ULL) & ~3ULL;
                            if (m->mem_mgr && helix_mem_reserve(m->mem_mgr, HELIX_MEM_POOL_PERSIST_GPU, pad_b) != HELIX_OK) {
                                ok_vk = 0; break;
                            }
                            if (helix_vk_upload_persist(m->vk_ctx, ts[k]->data, (size_t)ts[k]->byte_size, dst[k]) != HELIX_OK) {
                                if (m->mem_mgr) (void)helix_mem_release(m->mem_mgr, HELIX_MEM_POOL_PERSIST_GPU, pad_b);
                                ok_vk = 0; break;
                            }
                        }
                    }
                    if (ok_vk && ly->attn_norm) {
                        uint64_t nb = ((uint64_t)ly->attn_norm->byte_size + 3ULL) & ~3ULL;
                        if (m->mem_mgr && helix_mem_reserve(m->mem_mgr, HELIX_MEM_POOL_PERSIST_GPU, nb) == HELIX_OK)
                            (void)helix_vk_upload_persist(m->vk_ctx, ly->attn_norm->data, (size_t)ly->attn_norm->byte_size, &ly->vk_attn_norm);
                    }
                    if (ok_vk && ly->ffn_norm) {
                        uint64_t nb = ((uint64_t)ly->ffn_norm->byte_size + 3ULL) & ~3ULL;
                        if (m->mem_mgr && helix_mem_reserve(m->mem_mgr, HELIX_MEM_POOL_PERSIST_GPU, nb) == HELIX_OK)
                            (void)helix_vk_upload_persist(m->vk_ctx, ly->ffn_norm->data, (size_t)ly->ffn_norm->byte_size, &ly->vk_ffn_norm);
                    }
                }
                if (ok_vk && helix_vk_quant_supported(m->output_weight->type)) {
                    uint64_t pad_b = ((uint64_t)m->output_weight->byte_size + 3ULL) & ~3ULL;
                    if (m->mem_mgr && helix_mem_reserve(m->mem_mgr, HELIX_MEM_POOL_PERSIST_GPU, pad_b) != HELIX_OK) {
                        ok_vk = 0;
                    } else if (helix_vk_upload_persist(m->vk_ctx, m->output_weight->data,
                                                       (size_t)m->output_weight->byte_size, &m->vk_output) != HELIX_OK) {
                        if (m->mem_mgr) (void)helix_mem_release(m->mem_mgr, HELIX_MEM_POOL_PERSIST_GPU, pad_b);
                        ok_vk = 0;
                    }
                }
            } else {
                ok_vk = 0;
            }
            if (!ok_vk) {
                for (int l = 0; l < cfg.n_layers; l++) {
                    helix_bk_free(m->vk_ctx, m->layers[l].vk_q); m->layers[l].vk_q = NULL;
                    helix_bk_free(m->vk_ctx, m->layers[l].vk_k); m->layers[l].vk_k = NULL;
                    helix_bk_free(m->vk_ctx, m->layers[l].vk_v); m->layers[l].vk_v = NULL;
                    helix_bk_free(m->vk_ctx, m->layers[l].vk_o); m->layers[l].vk_o = NULL;
                    helix_bk_free(m->vk_ctx, m->layers[l].vk_gate); m->layers[l].vk_gate = NULL;
                    helix_bk_free(m->vk_ctx, m->layers[l].vk_up); m->layers[l].vk_up = NULL;
                    helix_bk_free(m->vk_ctx, m->layers[l].vk_down); m->layers[l].vk_down = NULL;
                    helix_bk_free(m->vk_ctx, m->layers[l].vk_attn_norm); m->layers[l].vk_attn_norm = NULL;
                    helix_bk_free(m->vk_ctx, m->layers[l].vk_ffn_norm); m->layers[l].vk_ffn_norm = NULL;
                }
                helix_bk_free(m->vk_ctx, m->vk_output); m->vk_output = NULL;
                helix_bk_close(m->vk_ctx); m->vk_ctx = NULL;
                if (m->mem_mgr) {
                    helix_mem_pool_stats_t ps;
                    if (helix_mem_get_stats(m->mem_mgr, HELIX_MEM_POOL_PERSIST_GPU, &ps) == HELIX_OK && ps.used_bytes > 0)
                        (void)helix_mem_release(m->mem_mgr, HELIX_MEM_POOL_PERSIST_GPU, ps.used_bytes);
                }
                fprintf(stderr, "[vulkan] insufficient RAM or upload error; falling back cleanly to CPU\n");
            }
        } else {
            fprintf(stderr, "[vulkan] %s; falling back cleanly to CPU\n", vk_err[0] ? vk_err : "unavailable");
        }
    }
    *out = m;
    return BDNA_OK;
}

void bdna_qwen3_destroy(bdna_qwen3_model_t* m) {
    if (!m) return;
    if (m->prof_on) {
        double tot = m->prof_qkv + m->prof_o + m->prof_gu + m->prof_d +
                     m->prof_head + m->prof_norm + m->prof_attn + m->prof_silu;
        fprintf(stderr,
                "[profile] total=%.2f ms | qkv=%.2f o=%.2f gu=%.2f d=%.2f head=%.2f | "
                "norm+q8=%.2f attn+rope+kv=%.2f silu+q8=%.2f\n",
                tot, m->prof_qkv, m->prof_o, m->prof_gu, m->prof_d, m->prof_head,
                m->prof_norm, m->prof_attn, m->prof_silu);
    }
    pool_destroy(&m->pool);
    if (m->vk_ctx) {
        if (m->layers) {
            for (int l = 0; l < m->cfg.n_layers; l++) {
                helix_bk_free(m->vk_ctx, m->layers[l].vk_q);
                helix_bk_free(m->vk_ctx, m->layers[l].vk_k);
                helix_bk_free(m->vk_ctx, m->layers[l].vk_v);
                helix_bk_free(m->vk_ctx, m->layers[l].vk_o);
                helix_bk_free(m->vk_ctx, m->layers[l].vk_gate);
                helix_bk_free(m->vk_ctx, m->layers[l].vk_up);
                helix_bk_free(m->vk_ctx, m->layers[l].vk_down);
                helix_bk_free(m->vk_ctx, m->layers[l].vk_attn_norm);
                helix_bk_free(m->vk_ctx, m->layers[l].vk_ffn_norm);
            }
        }
        helix_bk_free(m->vk_ctx, m->vk_output);
        helix_bk_close(m->vk_ctx);
        m->vk_ctx = NULL;
    }
    if (m->mem_mgr) {
        helix_mem_mgr_destroy(m->mem_mgr);
        m->mem_mgr = NULL;
    }
    if (m->layers) {
        for (int l = 0; l < m->cfg.n_layers; l++) {
            free(m->layers[l].attn_q_p16);
            free(m->layers[l].attn_k_p16);
            free(m->layers[l].attn_v_p16);
            free(m->layers[l].attn_output_p16);
            free(m->layers[l].ffn_gate_p16);
            free(m->layers[l].ffn_up_p16);
            free(m->layers[l].ffn_down_p16);
        }
    }
    free(m->output_p16);
    free(m->b_q8k_ffn); free(m->b_q8k_q); free(m->b_q8k_hidden);
    free(m->b_hb2); free(m->b_hb); free(m->b_v); free(m->b_k); free(m->b_q);
    free(m->b_xb2); free(m->b_xb); free(m->b_x);
    free(m->q8k_ffn); free(m->q8k_q); free(m->q8k_hidden);
    free(m->logits); free(m->hb2); free(m->hb); free(m->att);
    free(m->v); free(m->k); free(m->q);
    free(m->xb2); free(m->xb); free(m->x);
    free(m->v_cache); free(m->k_cache);
    free(m->rope_sin); free(m->rope_cos);
    bdna_qwen3_tokenizer_destroy(m->tok);
    free(m->layers);
    bdna_gguf_close(m->gguf);
    free(m);
}

const bdna_qwen3_config_t* bdna_qwen3_config(const bdna_qwen3_model_t* m) { return m ? &m->cfg : NULL; }
const bdna_qwen3_tokenizer_t* bdna_qwen3_tokenizer(const bdna_qwen3_model_t* m) { return m ? m->tok : NULL; }
void bdna_qwen3_mem_stats(const bdna_qwen3_model_t* m, bdna_qwen3_mem_stats_t* s) { if (m && s) *s = m->mem; }
void bdna_qwen3_gpu_stats(const bdna_qwen3_model_t* m,
                          int* out_active, const char** out_device,
                          uint64_t* out_ops, double* out_dispatch_ms,
                          double* out_xfer_ms, uint64_t* out_persist_bytes,
                          uint64_t* out_cpu_ops) {
    if (!m) return;
    if (out_active) *out_active = (m->vk_ctx != NULL);
    if (out_device) *out_device = m->vk_ctx ? helix_bk_ctx_device_name(m->vk_ctx) : "cpu";
    if (out_cpu_ops) *out_cpu_ops = m->gpu_cpu_fallback_ops;
    if (m->vk_ctx) helix_vk_perf_stats(m->vk_ctx, out_ops, out_dispatch_ms, out_xfer_ms, out_persist_bytes);
    else {
        if (out_ops) *out_ops = 0;
        if (out_dispatch_ms) *out_dispatch_ms = 0.0;
        if (out_xfer_ms) *out_xfer_ms = 0.0;
        if (out_persist_bytes) *out_persist_bytes = 0;
    }
}
void bdna_qwen3_gpu_stats_v2(const bdna_qwen3_model_t* m, bdna_qwen3_gpu_stats_v2_t* out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!m) return;
    out->active = (m->vk_ctx != NULL);
    out->device_name = m->vk_ctx ? helix_bk_ctx_device_name(m->vk_ctx) : "cpu";
    out->cpu_fallback_ops = m->gpu_cpu_fallback_ops;
    out->planner_gpu_choices = m->planner_gpu_choices;
    out->planner_cpu_choices = m->planner_cpu_choices;
    if (m->vk_ctx) {
        helix_vk_perf_v2_t vp;
        helix_vk_perf_stats_v2(m->vk_ctx, &vp);
        out->dev_lost = vp.dev_lost;
        out->ops = vp.ops;
        out->submits = vp.submits;
        out->fences = vp.fences;
        out->upload_bytes = vp.upload_bytes;
        out->download_bytes = vp.download_bytes;
        out->alloc_count = vp.alloc_count;
        out->persist_bytes = vp.persist_bytes;
        out->dedicated_vram_bytes = vp.dedicated_vram_bytes;
        out->shared_heap_bytes = vp.shared_heap_bytes;
        out->dispatch_ms = vp.dispatch_ms;
        out->xfer_ms = vp.xfer_ms;
        out->ext_mem_host = vp.ext_mem_host;
        out->ext_mem_budget = vp.ext_mem_budget;
        out->ext_push_desc = vp.ext_push_desc;
        out->ext_timeline_sem = vp.ext_timeline_sem;
    }
    if (m->mem_mgr) {
        helix_mem_pool_stats_t ps;
        if (helix_mem_get_stats(m->mem_mgr, HELIX_MEM_POOL_PERSIST_GPU, &ps) == HELIX_OK)
            out->mem_mgr_persist_used = ps.used_bytes;
        if (helix_mem_get_stats(m->mem_mgr, HELIX_MEM_POOL_HOST_RAM, &ps) == HELIX_OK)
            out->mem_mgr_host_used = ps.used_bytes;
    }
}
void bdna_qwen3_inject_gpu_fault(bdna_qwen3_model_t* m) {
    if (m && m->vk_ctx) helix_vk_inject_device_lost(m->vk_ctx);
}
void bdna_qwen3_reset(bdna_qwen3_model_t* m) { if (m) m->cur_pos = 0; }
int bdna_qwen3_pos(const bdna_qwen3_model_t* m) { return m ? m->cur_pos : 0; }
void bdna_qwen3_set_pos(bdna_qwen3_model_t* m, int pos) {
    if (!m) return;
    if (pos < 0) pos = 0;
    if (pos > m->cfg.active_context_length) pos = m->cfg.active_context_length;
    m->cur_pos = pos;
}

/* Single-token decode path (Q8_K quantized activations, zero alloc!). */
bdna_status_t bdna_qwen3_forward(bdna_qwen3_model_t* m, int token_id,
                                 int pos, const float** out_logits) {
    if (!m || !out_logits) return BDNA_ERR_INVALID;
    const bdna_qwen3_config_t* c = &m->cfg;
    if (token_id < 0 || token_id >= c->vocab_size) return BDNA_ERR_INVALID;
    if (pos < 0 || pos >= c->active_context_length) return BDNA_ERR_INVALID;
    bdna_status_t kvs = ensure_kv_cap(m, pos + 1);
    if (kvs != BDNA_OK) return kvs;

    uint64_t blck = bdna_ggml_type_block_size(m->token_embd->type);
    uint64_t bsz  = bdna_ggml_type_block_bytes(m->token_embd->type);
    size_t row_bytes = (size_t)(((uint64_t)c->hidden_size / blck) * bsz);
    bdna_status_t st = bdna_ggml_dequantize_row(
        m->token_embd->type, m->token_embd->data + (size_t)token_id * row_bytes,
        m->x, (size_t)c->hidden_size);
    if (st != BDNA_OK) return st;

    int half = c->head_dim / 2;
    const float* cos_row = m->rope_cos + (size_t)pos * half;
    const float* sin_row = m->rope_sin + (size_t)pos * half;
    int can_q8_h = ((c->hidden_size % BDNA_GGML_QK_K) == 0);
    int can_q8_q = ((c->q_dim % BDNA_GGML_QK_K) == 0);
    int can_q8_f = ((c->intermediate_size % BDNA_GGML_QK_K) == 0);
    const char* fn_env = getenv("HELIX_VK_FUSED_NORM");
    int use_vk_fused_norm = (fn_env && fn_env[0] == '1');

    for (int l = 0; l < c->n_layers; l++) {
        const qwen3_layer_t* ly = &m->layers[l];
        double tp0 = m->prof_on ? prof_now_ms() : 0.0;
        helix_vk_qop_t qkv_vk[3] = {
            { ly->attn_q->type, ly->vk_q, m->q, (uint32_t)ly->attn_q->dims[1], (uint32_t)ly->attn_q->dims[0], 1u },
            { ly->attn_k->type, ly->vk_k, m->k, (uint32_t)ly->attn_k->dims[1], (uint32_t)ly->attn_k->dims[0], 1u },
            { ly->attn_v->type, ly->vk_v, m->v, (uint32_t)ly->attn_v->dims[1], (uint32_t)ly->attn_v->dims[0], 1u },
        };
        if (use_vk_fused_norm && m->vk_ctx && m->gpu_mode == BDNA_GPU_VULKAN &&
            ly->vk_attn_norm && ly->vk_q && ly->vk_k && ly->vk_v &&
            helix_vk_rmsnorm_qkv_chain(m->vk_ctx, m->x, ly->vk_attn_norm, c->rms_norm_eps,
                                       (uint32_t)c->hidden_size, 1u, qkv_vk, 3u) == HELIX_OK) {
            if (m->prof_on) { double tp1 = prof_now_ms(); m->prof_qkv += tp1 - tp0; tp0 = tp1; }
        } else {
            rmsnorm(m->xb, m->x, (const float*)ly->attn_norm->data, c->hidden_size, c->rms_norm_eps);
            const bdna_ggml_q8_k_t* xq_h = NULL;
            if (can_q8_h && m->kernel_mode >= BDNA_QKERNEL_AVX2_I8) {
                bdna_ggml_quantize_row_q8_k(m->xb, m->q8k_hidden, (size_t)c->hidden_size);
                xq_h = m->q8k_hidden;
            }
            if (m->prof_on) { double tp1 = prof_now_ms(); m->prof_norm += tp1 - tp0; tp0 = tp1; }
            qgroup_item_t qkv_grp[3] = {
                { ly->attn_q, ly->attn_q_p16, ly->vk_q, m->q },
                { ly->attn_k, ly->attn_k_p16, ly->vk_k, m->k },
                { ly->attn_v, ly->attn_v_p16, ly->vk_v, m->v },
            };
            project_group_vk(m, qkv_grp, 3, m->xb, xq_h, 1);
            if (m->prof_on) { double tp1 = prof_now_ms(); m->prof_qkv += tp1 - tp0; tp0 = tp1; }
        }

        if (c->has_qk_norm && ly->attn_q_norm && ly->attn_k_norm) {
            for (int h = 0; h < c->n_heads; h++)
                rmsnorm_inplace(m->q + (size_t)h * c->head_dim, (const float*)ly->attn_q_norm->data, c->head_dim, c->rms_norm_eps);
            for (int h = 0; h < c->n_kv_heads; h++)
                rmsnorm_inplace(m->k + (size_t)h * c->head_dim, (const float*)ly->attn_k_norm->data, c->head_dim, c->rms_norm_eps);
        }
        apply_rope_neox(m->q, c->n_heads, c->head_dim, cos_row, sin_row);
        apply_rope_neox(m->k, c->n_kv_heads, c->head_dim, cos_row, sin_row);

        kv_store(m, l, pos, m->k, m->v);
        attend_one_parallel(m, l, pos, m->q, m->xb2);

        const bdna_ggml_q8_k_t* xq_q = NULL;
        if (can_q8_q && m->kernel_mode >= BDNA_QKERNEL_AVX2_I8) {
            bdna_ggml_quantize_row_q8_k(m->xb2, m->q8k_q, (size_t)c->q_dim);
            xq_q = m->q8k_q;
        }
        if (m->prof_on) { double tp1 = prof_now_ms(); m->prof_attn += tp1 - tp0; tp0 = tp1; }
        project_one_vk(m, ly->attn_output, ly->attn_output_p16, ly->vk_o, m->xb2, xq_q, m->xb);
        for (int i = 0; i < c->hidden_size; i++) m->x[i] += m->xb[i];
        if (m->prof_on) { double tp1 = prof_now_ms(); m->prof_o += tp1 - tp0; tp0 = tp1; }

        if (use_vk_fused_norm && m->vk_ctx && m->gpu_mode == BDNA_GPU_VULKAN &&
            ly->vk_ffn_norm && ly->vk_gate && ly->vk_up && ly->vk_down &&
            helix_vk_rmsnorm_ffn_chain(m->vk_ctx, m->x, ly->vk_ffn_norm, c->rms_norm_eps,
                                       (uint32_t)c->hidden_size, (uint32_t)c->intermediate_size, 1u,
                                       ly->ffn_gate->type, ly->vk_gate,
                                       ly->ffn_up->type,   ly->vk_up,
                                       ly->ffn_down->type, ly->vk_down,
                                       m->xb) == HELIX_OK) {
            for (int i = 0; i < c->hidden_size; i++) m->x[i] += m->xb[i];
            if (m->prof_on) { m->prof_d += prof_now_ms() - tp0; }
        } else {
            rmsnorm(m->xb, m->x, (const float*)ly->ffn_norm->data, c->hidden_size, c->rms_norm_eps);
            const bdna_ggml_q8_k_t* xq_h = NULL;
            if (can_q8_h && m->kernel_mode >= BDNA_QKERNEL_AVX2_I8) {
                bdna_ggml_quantize_row_q8_k(m->xb, m->q8k_hidden, (size_t)c->hidden_size);
                xq_h = m->q8k_hidden;
            }
            if (m->prof_on) { double tp1 = prof_now_ms(); m->prof_norm += tp1 - tp0; tp0 = tp1; }
            if (m->vk_ctx && m->gpu_mode == BDNA_GPU_VULKAN &&
                ly->vk_gate && ly->vk_up && ly->vk_down &&
                helix_vk_ffn_swiglu_chain(m->vk_ctx, m->xb, (uint32_t)c->hidden_size, (uint32_t)c->intermediate_size, 1u,
                                          ly->ffn_gate->type, ly->vk_gate,
                                          ly->ffn_up->type,   ly->vk_up,
                                          ly->ffn_down->type, ly->vk_down,
                                          m->xb) == HELIX_OK) {
                for (int i = 0; i < c->hidden_size; i++) m->x[i] += m->xb[i];
                if (m->prof_on) { m->prof_d += prof_now_ms() - tp0; }
            } else {
                qgroup_item_t gu_grp[2] = {
                    { ly->ffn_gate, ly->ffn_gate_p16, ly->vk_gate, m->hb },
                    { ly->ffn_up,   ly->ffn_up_p16,   ly->vk_up,   m->hb2 },
                };
                project_group_vk(m, gu_grp, 2, m->xb, xq_h, 1);
                if (m->prof_on) { double tp1 = prof_now_ms(); m->prof_gu += tp1 - tp0; tp0 = tp1; }
                silu_mul_row(m->hb, m->hb2, c->intermediate_size);

                const bdna_ggml_q8_k_t* xq_f = NULL;
                if (can_q8_f && m->kernel_mode >= BDNA_QKERNEL_AVX2_I8) {
                    bdna_ggml_quantize_row_q8_k(m->hb, m->q8k_ffn, (size_t)c->intermediate_size);
                    xq_f = m->q8k_ffn;
                }
                if (m->prof_on) { double tp1 = prof_now_ms(); m->prof_silu += tp1 - tp0; tp0 = tp1; }
                project_one_vk(m, ly->ffn_down, ly->ffn_down_p16, ly->vk_down, m->hb, xq_f, m->xb);
                for (int i = 0; i < c->hidden_size; i++) m->x[i] += m->xb[i];
                if (m->prof_on) { m->prof_d += prof_now_ms() - tp0; }
            }
        }
    }

    double th0 = m->prof_on ? prof_now_ms() : 0.0;
    rmsnorm(m->xb, m->x, (const float*)m->output_norm->data, c->hidden_size, c->rms_norm_eps);
    const bdna_ggml_q8_k_t* xq_out = NULL;
    if (can_q8_h && m->kernel_mode >= BDNA_QKERNEL_AVX2_I8) {
        bdna_ggml_quantize_row_q8_k(m->xb, m->q8k_hidden, (size_t)c->hidden_size);
        xq_out = m->q8k_hidden;
    }
    project_one_vk(m, m->output_weight, m->output_p16, m->vk_output, m->xb, xq_out, m->logits);
    if (m->prof_on) { m->prof_head += prof_now_ms() - th0; }

    m->cur_pos = pos + 1;
    *out_logits = m->logits;
    return BDNA_OK;
}

/* Batched prefill engine: reads every weight matrix ONCE per chunk of up to batch_size tokens,
 * and computes output_weight logits ONLY for the final token of the prompt! */
static bdna_status_t prefill_impl(bdna_qwen3_model_t* m,
                                  const int* token_ids, size_t count,
                                  const float** out_logits,
                                  float* out_logits_batch) {
    if (!m || !token_ids || count == 0 || (!out_logits && !out_logits_batch)) return BDNA_ERR_INVALID;
    const bdna_qwen3_config_t* c = &m->cfg;
    if (m->cur_pos + (int)count > c->active_context_length) return BDNA_ERR_INVALID;
    if (count == 1 && !out_logits_batch) return bdna_qwen3_forward(m, token_ids[0], m->cur_pos, out_logits);
    bdna_status_t kvs = ensure_kv_cap(m, m->cur_pos + (int)count);
    if (kvs != BDNA_OK) return kvs;

    uint64_t blck = bdna_ggml_type_block_size(m->token_embd->type);
    uint64_t bsz  = bdna_ggml_type_block_bytes(m->token_embd->type);
    size_t row_bytes = (size_t)(((uint64_t)c->hidden_size / blck) * bsz);
    int can_q8_h = ((c->hidden_size % BDNA_GGML_QK_K) == 0) && (m->kernel_mode >= BDNA_QKERNEL_AVX2_I8);
    int can_q8_q = ((c->q_dim % BDNA_GGML_QK_K) == 0) && (m->kernel_mode >= BDNA_QKERNEL_AVX2_I8);
    int can_q8_f = ((c->intermediate_size % BDNA_GGML_QK_K) == 0) && (m->kernel_mode >= BDNA_QKERNEL_AVX2_I8);
    size_t offset = 0;
    while (offset < count) {
        size_t chunk = count - offset;
        if (chunk > (size_t)m->batch_size) chunk = (size_t)m->batch_size;
        int base_pos = m->cur_pos;

        /* Embed all tokens in chunk */
        for (size_t t = 0; t < chunk; t++) {
            int tid = token_ids[offset + t];
            if (tid < 0 || tid >= c->vocab_size) return BDNA_ERR_INVALID;
            bdna_status_t st = bdna_ggml_dequantize_row(
                m->token_embd->type, m->token_embd->data + (size_t)tid * row_bytes,
                m->b_x + t * (size_t)c->hidden_size, (size_t)c->hidden_size);
            if (st != BDNA_OK) return st;
        }

        for (int l = 0; l < c->n_layers; l++) {
            const qwen3_layer_t* ly = &m->layers[l];

            /* RMSNorm + Q8_K pack (parallel + SIMD) */
            double tp0 = m->prof_on ? prof_now_ms() : 0.0;
            pf_ctx_t pc = {
                .m = m, .ly = ly, .layer = l, .base_pos = base_pos,
                .can_q8_h = can_q8_h, .can_q8_q = can_q8_q, .can_q8_f = can_q8_f,
                .n_tok = chunk,
                .norm_w = (const float*)ly->attn_norm->data, .q8_dst = m->b_q8k_hidden,
            };
            pool_for(m, chunk, pf_norm_q8_task, &pc);
            if (m->prof_on) { double tp1 = prof_now_ms(); m->prof_norm += tp1 - tp0; tp0 = tp1; }

            /* Batched Q, K, V projections (1 command buffer submit + 1 fence wait!) */
            qgroup_item_t qkv_grp[3] = {
                { ly->attn_q, ly->attn_q_p16, ly->vk_q, m->b_q },
                { ly->attn_k, ly->attn_k_p16, ly->vk_k, m->b_k },
                { ly->attn_v, ly->attn_v_p16, ly->vk_v, m->b_v },
            };
            project_group_vk(m, qkv_grp, 3, m->b_xb, can_q8_h ? m->b_q8k_hidden : NULL, chunk);
            if (m->prof_on) { double tp1 = prof_now_ms(); m->prof_qkv += tp1 - tp0; tp0 = tp1; }

            /* Per-token Q/K norm, RoPE, KV-cache store (barrier), then parallel causal attention + Q8_K */
            pool_for(m, chunk, pf_qk_rope_kv_task, &pc);
            pool_for_mode(m, chunk, 1, pf_attn_q8_task, &pc);
            if (m->prof_on) { double tp1 = prof_now_ms(); m->prof_attn += tp1 - tp0; tp0 = tp1; }

            /* Batched output projection + residual */
            project_batch_vk(m, ly->attn_output, ly->attn_output_p16, ly->vk_o, m->b_xb2, can_q8_q ? m->b_q8k_q : NULL, chunk, m->b_xb);
            size_t total_h = chunk * (size_t)c->hidden_size;
            for (size_t i = 0; i < total_h; i++) m->b_x[i] += m->b_xb[i];
            if (m->prof_on) { double tp1 = prof_now_ms(); m->prof_o += tp1 - tp0; tp0 = tp1; }

            /* FFN RMSNorm + Q8_K pack (parallel + SIMD) */
            pc.norm_w = (const float*)ly->ffn_norm->data;
            pool_for(m, chunk, pf_norm_q8_task, &pc);
            if (m->prof_on) { double tp1 = prof_now_ms(); m->prof_norm += tp1 - tp0; tp0 = tp1; }

            if (m->vk_ctx && m->gpu_mode == BDNA_GPU_VULKAN &&
                ly->vk_gate && ly->vk_up && ly->vk_down &&
                helix_vk_ffn_swiglu_chain(m->vk_ctx, m->b_xb, (uint32_t)c->hidden_size, (uint32_t)c->intermediate_size, (uint32_t)chunk,
                                          ly->ffn_gate->type, ly->vk_gate,
                                          ly->ffn_up->type,   ly->vk_up,
                                          ly->ffn_down->type, ly->vk_down,
                                          m->b_xb) == HELIX_OK) {
                for (size_t i = 0; i < total_h; i++) m->b_x[i] += m->b_xb[i];
                if (m->prof_on) { m->prof_d += prof_now_ms() - tp0; }
            } else {
                /* Batched gate & up projections (1 command buffer submit + 1 fence wait!) */
                qgroup_item_t gu_grp[2] = {
                    { ly->ffn_gate, ly->ffn_gate_p16, ly->vk_gate, m->b_hb },
                    { ly->ffn_up,   ly->ffn_up_p16,   ly->vk_up,   m->b_hb2 },
                };
                project_group_vk(m, gu_grp, 2, m->b_xb, can_q8_h ? m->b_q8k_hidden : NULL, chunk);
                if (m->prof_on) { double tp1 = prof_now_ms(); m->prof_gu += tp1 - tp0; tp0 = tp1; }
                pool_for(m, chunk, pf_silu_q8_task, &pc);
                if (m->prof_on) { double tp1 = prof_now_ms(); m->prof_silu += tp1 - tp0; tp0 = tp1; }

                /* Batched down projection + residual */
                project_batch_vk(m, ly->ffn_down, ly->ffn_down_p16, ly->vk_down, m->b_hb, can_q8_f ? m->b_q8k_ffn : NULL, chunk, m->b_xb);
                for (size_t i = 0; i < total_h; i++) m->b_x[i] += m->b_xb[i];
                if (m->prof_on) { m->prof_d += prof_now_ms() - tp0; }
            }
        }

        /* Compute logits for ALL tokens when out_logits_batch != NULL (speculative verify),
         * otherwise ONLY for the final prompt token. */
        if (out_logits_batch) {
            size_t hb_blks = (size_t)c->hidden_size / BDNA_GGML_QK_K;
            for (size_t t = 0; t < chunk; t++) {
                float* xbt = m->b_xb + t * (size_t)c->hidden_size;
                rmsnorm(xbt, m->b_x + t * (size_t)c->hidden_size,
                        (const float*)m->output_norm->data, c->hidden_size, c->rms_norm_eps);
                if (can_q8_h)
                    bdna_ggml_quantize_row_q8_k(xbt, m->b_q8k_hidden + t * hb_blks, (size_t)c->hidden_size);
            }
            project_batch_vk(m, m->output_weight, m->output_p16, m->vk_output, m->b_xb,
                             can_q8_h ? m->b_q8k_hidden : NULL, chunk,
                             out_logits_batch + offset * (size_t)c->vocab_size);
            m->cur_pos += (int)chunk;
            offset += chunk;
            if (offset == count && out_logits) {
                memcpy(m->logits, out_logits_batch + (count - 1) * (size_t)c->vocab_size,
                       (size_t)c->vocab_size * sizeof(float));
            }
        } else {
            m->cur_pos += (int)chunk;
            offset += chunk;
            if (offset == count) {
                float* last_x = m->b_x + (chunk - 1) * (size_t)c->hidden_size;
                rmsnorm(m->xb, last_x, (const float*)m->output_norm->data, c->hidden_size, c->rms_norm_eps);
                const bdna_ggml_q8_k_t* xq_out = NULL;
                if (can_q8_h) {
                    bdna_ggml_quantize_row_q8_k(m->xb, m->q8k_hidden, (size_t)c->hidden_size);
                    xq_out = m->q8k_hidden;
                }
                project_one_vk(m, m->output_weight, m->output_p16, m->vk_output, m->xb, xq_out, m->logits);
            }
        }
    }

    if (out_logits) *out_logits = m->logits;
    return BDNA_OK;
}

bdna_status_t bdna_qwen3_prefill(bdna_qwen3_model_t* m,
                                 const int* token_ids, size_t count,
                                 const float** out_logits) {
    return prefill_impl(m, token_ids, count, out_logits, NULL);
}

bdna_status_t bdna_qwen3_prefill_logits(bdna_qwen3_model_t* m,
                                        const int* token_ids, size_t count,
                                        float* out_logits_batch) {
    if (!out_logits_batch) return BDNA_ERR_INVALID;
    return prefill_impl(m, token_ids, count, NULL, out_logits_batch);
}

/* --------------------------------------------------------------------------
 * Helix 4.3: Sequence-Aware Multi-Sequence Continuous Batching Engine
 * -------------------------------------------------------------------------- */
struct bdna_qwen3_seq {
    bdna_qwen3_model_t* model;
    uint64_t tenant_id;
    uint64_t req_id;
    void* k_cache;
    void* v_cache;
    int kv_cap;
    int cur_pos;
    int max_ctx;
    uint64_t alloc_bytes;
};

static bdna_status_t ensure_seq_kv_cap(bdna_qwen3_seq_t* seq, int needed_tokens) {
    const bdna_qwen3_config_t* c = &seq->model->cfg;
    if (needed_tokens <= seq->kv_cap) return BDNA_OK;
    if (needed_tokens > seq->max_ctx) return BDNA_ERR_INVALID;
    int new_cap = seq->kv_cap > 0 ? seq->kv_cap : 256;
    while (new_cap < needed_tokens) {
        if (new_cap >= seq->max_ctx / 2) { new_cap = seq->max_ctx; break; }
        new_cap *= 2;
    }
    if (new_cap > seq->max_ctx) new_cap = seq->max_ctx;

    size_t elem = (c->kv_type == BDNA_KV_F16) ? sizeof(uint16_t) : sizeof(float);
    size_t per_tok_bytes = (size_t)c->kv_dim * elem;
    size_t new_layer_bytes = (size_t)new_cap * per_tok_bytes;
    size_t old_layer_bytes = (size_t)seq->kv_cap * per_tok_bytes;
    size_t copy_bytes = (size_t)(seq->cur_pos < seq->kv_cap ? seq->cur_pos : seq->kv_cap) * per_tok_bytes;

    void* nk = calloc((size_t)c->n_layers * (size_t)new_cap * (size_t)c->kv_dim, elem);
    void* nv = calloc((size_t)c->n_layers * (size_t)new_cap * (size_t)c->kv_dim, elem);
    if (!nk || !nv) { free(nk); free(nv); return BDNA_ERR_NOMEM; }

    for (int l = 0; l < c->n_layers; l++) {
        if (copy_bytes > 0) {
            memcpy((uint8_t*)nk + (size_t)l * new_layer_bytes,
                   (const uint8_t*)seq->k_cache + (size_t)l * old_layer_bytes, copy_bytes);
            memcpy((uint8_t*)nv + (size_t)l * new_layer_bytes,
                   (const uint8_t*)seq->v_cache + (size_t)l * old_layer_bytes, copy_bytes);
        }
    }
    if (seq->k_cache) { memset(seq->k_cache, 0, (size_t)c->n_layers * old_layer_bytes); free(seq->k_cache); }
    if (seq->v_cache) { memset(seq->v_cache, 0, (size_t)c->n_layers * old_layer_bytes); free(seq->v_cache); }
    seq->k_cache = nk;
    seq->v_cache = nv;
    seq->kv_cap = new_cap;
    seq->alloc_bytes = calc_kv_bytes(c, new_cap);
    return BDNA_OK;
}

bdna_status_t bdna_qwen3_seq_create(bdna_qwen3_model_t* m,
                                    uint64_t tenant_id, uint64_t req_id,
                                    int max_ctx, bdna_qwen3_seq_t** out_seq) {
    if (!m || !out_seq) return BDNA_ERR_INVALID;
    *out_seq = NULL;
    const bdna_qwen3_config_t* c = &m->cfg;
    if (max_ctx <= 0 || max_ctx > c->active_context_length) max_ctx = c->active_context_length;
    int init_cap = max_ctx < 256 ? max_ctx : 256;
    size_t elem = (c->kv_type == BDNA_KV_F16) ? sizeof(uint16_t) : sizeof(float);

    bdna_qwen3_seq_t* seq = (bdna_qwen3_seq_t*)calloc(1, sizeof(*seq));
    if (!seq) return BDNA_ERR_NOMEM;
    seq->model = m;
    seq->tenant_id = tenant_id;
    seq->req_id = req_id;
    seq->max_ctx = max_ctx;
    seq->kv_cap = init_cap;
    seq->k_cache = calloc((size_t)c->n_layers * (size_t)init_cap * (size_t)c->kv_dim, elem);
    seq->v_cache = calloc((size_t)c->n_layers * (size_t)init_cap * (size_t)c->kv_dim, elem);
    if (!seq->k_cache || !seq->v_cache) {
        free(seq->k_cache); free(seq->v_cache); free(seq);
        return BDNA_ERR_NOMEM;
    }
    seq->alloc_bytes = calc_kv_bytes(c, init_cap);
    *out_seq = seq;
    return BDNA_OK;
}

void bdna_qwen3_seq_destroy(bdna_qwen3_seq_t* seq) {
    if (!seq) return;
    if (seq->model) {
        const bdna_qwen3_config_t* c = &seq->model->cfg;
        size_t elem = (c->kv_type == BDNA_KV_F16) ? sizeof(uint16_t) : sizeof(float);
        size_t bytes = (size_t)c->n_layers * (size_t)seq->kv_cap * (size_t)c->kv_dim * elem;
        /* Explicitly zero KV buffers on free to guarantee zero cross-request leakage. */
        if (seq->k_cache) { memset(seq->k_cache, 0, bytes); free(seq->k_cache); }
        if (seq->v_cache) { memset(seq->v_cache, 0, bytes); free(seq->v_cache); }
    } else {
        free(seq->k_cache);
        free(seq->v_cache);
    }
    memset(seq, 0, sizeof(*seq));
    free(seq);
}

void bdna_qwen3_seq_reset(bdna_qwen3_seq_t* seq) {
    if (!seq || !seq->model) return;
    const bdna_qwen3_config_t* c = &seq->model->cfg;
    size_t elem = (c->kv_type == BDNA_KV_F16) ? sizeof(uint16_t) : sizeof(float);
    size_t bytes = (size_t)c->n_layers * (size_t)seq->kv_cap * (size_t)c->kv_dim * elem;
    if (seq->k_cache) memset(seq->k_cache, 0, bytes);
    if (seq->v_cache) memset(seq->v_cache, 0, bytes);
    seq->cur_pos = 0;
}

int bdna_qwen3_seq_pos(const bdna_qwen3_seq_t* seq) { return seq ? seq->cur_pos : 0; }
uint64_t bdna_qwen3_seq_kv_bytes(const bdna_qwen3_seq_t* seq) { return seq ? seq->alloc_bytes : 0ULL; }
int bdna_qwen3_model_batch_size(const bdna_qwen3_model_t* m) { return m ? m->batch_size : 0; }

typedef struct {
    bdna_qwen3_model_t* m;
    const qwen3_layer_t* ly;
    const bdna_qwen3_batch_item_t* items;
    size_t n_tok;
    int layer;
    int can_q8_q;
} seq_batch_ctx_t;

static void seq_qk_rope_kv_task(void* arg, int wid, size_t i0, size_t i1) {
    (void)wid;
    seq_batch_ctx_t* sc = (seq_batch_ctx_t*)arg;
    bdna_qwen3_model_t* m = sc->m;
    const bdna_qwen3_config_t* c = &m->cfg;
    const qwen3_layer_t* ly = sc->ly;
    int half = c->head_dim / 2;
    for (size_t t = i0; t < i1; t++) {
        const bdna_qwen3_batch_item_t* it = &sc->items[t];
        int pos = it->pos;
        float* qt = m->b_q + t * (size_t)c->q_dim;
        float* kt = m->b_k + t * (size_t)c->kv_dim;
        float* vt = m->b_v + t * (size_t)c->kv_dim;
        if (c->has_qk_norm && ly->attn_q_norm && ly->attn_k_norm) {
            for (int h = 0; h < c->n_heads; h++)
                rmsnorm_inplace(qt + (size_t)h * c->head_dim, (const float*)ly->attn_q_norm->data, c->head_dim, c->rms_norm_eps);
            for (int h = 0; h < c->n_kv_heads; h++)
                rmsnorm_inplace(kt + (size_t)h * c->head_dim, (const float*)ly->attn_k_norm->data, c->head_dim, c->rms_norm_eps);
        }
        apply_rope_neox(qt, c->n_heads, c->head_dim, m->rope_cos + (size_t)pos * half, m->rope_sin + (size_t)pos * half);
        apply_rope_neox(kt, c->n_kv_heads, c->head_dim, m->rope_cos + (size_t)pos * half, m->rope_sin + (size_t)pos * half);
        kv_store_buf(c, it->seq->k_cache, it->seq->v_cache, it->seq->kv_cap, sc->layer, pos, kt, vt);
    }
}

static void seq_attn_q8_task(void* arg, int wid, size_t i0, size_t i1) {
    (void)i0; (void)i1;
    seq_batch_ctx_t* sc = (seq_batch_ctx_t*)arg;
    bdna_qwen3_model_t* m = sc->m;
    const bdna_qwen3_config_t* c = &m->cfg;
    size_t qb_blks = (size_t)c->q_dim / BDNA_GGML_QK_K;
    size_t n_thr = (size_t)(m->pool.n_threads > 0 ? m->pool.n_threads : 1);
    if (n_thr <= 1 || sc->n_tok < 4) {
        for (size_t t = 0; t < sc->n_tok; t++) {
            const bdna_qwen3_batch_item_t* it = &sc->items[t];
            float* qt = m->b_q + t * (size_t)c->q_dim;
            float* ot = m->b_xb2 + t * (size_t)c->q_dim;
            attend_head_range_buf(m, 0, it->seq->k_cache, it->seq->v_cache, it->seq->kv_cap,
                                  sc->layer, it->pos, qt, ot, 0, c->n_heads);
            if (sc->can_q8_q)
                bdna_ggml_quantize_row_q8_k(ot, m->b_q8k_q + t * qb_blks, (size_t)c->q_dim);
        }
        return;
    }
    for (size_t t = (size_t)wid; t < sc->n_tok; t += n_thr) {
        const bdna_qwen3_batch_item_t* it = &sc->items[t];
        float* qt = m->b_q + t * (size_t)c->q_dim;
        float* ot = m->b_xb2 + t * (size_t)c->q_dim;
        attend_head_range_buf(m, wid, it->seq->k_cache, it->seq->v_cache, it->seq->kv_cap,
                              sc->layer, it->pos, qt, ot, 0, c->n_heads);
        if (sc->can_q8_q)
            bdna_ggml_quantize_row_q8_k(ot, m->b_q8k_q + t * qb_blks, (size_t)c->q_dim);
    }
}

bdna_status_t bdna_qwen3_step_batch(bdna_qwen3_model_t* m,
                                    const bdna_qwen3_batch_item_t* items,
                                    size_t n_items,
                                    float* out_logits_batch) {
    if (!m || !items || n_items == 0 || n_items > (size_t)m->batch_size)
        return BDNA_ERR_INVALID;
    const bdna_qwen3_config_t* c = &m->cfg;

    /* Validate all items and prevent duplicate (seq, pos) KV write races. */
    size_t n_want_logits = 0;
    for (size_t t = 0; t < n_items; t++) {
        const bdna_qwen3_batch_item_t* it = &items[t];
        if (!it->seq || it->seq->model != m) return BDNA_ERR_INVALID;
        if (it->token_id < 0 || it->token_id >= c->vocab_size) return BDNA_ERR_INVALID;
        if (it->pos < 0 || it->pos >= it->seq->max_ctx) return BDNA_ERR_INVALID;
        for (size_t u = t + 1; u < n_items; u++) {
            if (items[u].seq == it->seq && items[u].pos == it->pos) return BDNA_ERR_INVALID;
        }
        bdna_status_t kvs = ensure_seq_kv_cap(it->seq, it->pos + 1);
        if (kvs != BDNA_OK) return kvs;
        if (it->want_logits) n_want_logits++;
    }
    if (n_want_logits > 0 && !out_logits_batch) return BDNA_ERR_INVALID;

    uint64_t blck = bdna_ggml_type_block_size(m->token_embd->type);
    uint64_t bsz  = bdna_ggml_type_block_bytes(m->token_embd->type);
    size_t row_bytes = (size_t)(((uint64_t)c->hidden_size / blck) * bsz);
    int can_q8_h = ((c->hidden_size % BDNA_GGML_QK_K) == 0) && (m->kernel_mode >= BDNA_QKERNEL_AVX2_I8);
    int can_q8_q = ((c->q_dim % BDNA_GGML_QK_K) == 0) && (m->kernel_mode >= BDNA_QKERNEL_AVX2_I8);
    int can_q8_f = ((c->intermediate_size % BDNA_GGML_QK_K) == 0) && (m->kernel_mode >= BDNA_QKERNEL_AVX2_I8);

    /* Embed tokens for all active sequences in the batch. */
    for (size_t t = 0; t < n_items; t++) {
        bdna_status_t st = bdna_ggml_dequantize_row(
            m->token_embd->type, m->token_embd->data + (size_t)items[t].token_id * row_bytes,
            m->b_x + t * (size_t)c->hidden_size, (size_t)c->hidden_size);
        if (st != BDNA_OK) return st;
    }

    /* Execute ALL transformer layers ONCE per batch — weights read ONCE for all sequences! */
    for (int l = 0; l < c->n_layers; l++) {
        const qwen3_layer_t* ly = &m->layers[l];
        pf_ctx_t pc = {
            .m = m, .ly = ly, .layer = l, .base_pos = 0,
            .can_q8_h = can_q8_h, .can_q8_q = can_q8_q, .can_q8_f = can_q8_f,
            .n_tok = n_items,
            .norm_w = (const float*)ly->attn_norm->data, .q8_dst = m->b_q8k_hidden,
        };
        pool_for(m, n_items, pf_norm_q8_task, &pc);

        qgroup_item_t qkv_grp[3] = {
            { ly->attn_q, ly->attn_q_p16, ly->vk_q, m->b_q },
            { ly->attn_k, ly->attn_k_p16, ly->vk_k, m->b_k },
            { ly->attn_v, ly->attn_v_p16, ly->vk_v, m->b_v },
        };
        project_group_vk(m, qkv_grp, 3, m->b_xb, can_q8_h ? m->b_q8k_hidden : NULL, n_items);

        seq_batch_ctx_t sc = { .m = m, .ly = ly, .items = items, .n_tok = n_items, .layer = l, .can_q8_q = can_q8_q };
        pool_for(m, n_items, seq_qk_rope_kv_task, &sc);
        pool_for_mode(m, n_items, 1, seq_attn_q8_task, &sc);

        project_batch_vk(m, ly->attn_output, ly->attn_output_p16, ly->vk_o, m->b_xb2, can_q8_q ? m->b_q8k_q : NULL, n_items, m->b_xb);
        size_t total_h = n_items * (size_t)c->hidden_size;
        for (size_t i = 0; i < total_h; i++) m->b_x[i] += m->b_xb[i];

        pc.norm_w = (const float*)ly->ffn_norm->data;
        pool_for(m, n_items, pf_norm_q8_task, &pc);

        qgroup_item_t gu_grp[2] = {
            { ly->ffn_gate, ly->ffn_gate_p16, ly->vk_gate, m->b_hb },
            { ly->ffn_up,   ly->ffn_up_p16,   ly->vk_up,   m->b_hb2 },
        };
        project_group_vk(m, gu_grp, 2, m->b_xb, can_q8_h ? m->b_q8k_hidden : NULL, n_items);
        pool_for(m, n_items, pf_silu_q8_task, &pc);

        project_batch_vk(m, ly->ffn_down, ly->ffn_down_p16, ly->vk_down, m->b_hb, can_q8_f ? m->b_q8k_ffn : NULL, n_items, m->b_xb);
        for (size_t i = 0; i < total_h; i++) m->b_x[i] += m->b_xb[i];
    }

    /* Selective LM-head projection: compute vocab logits ONLY for requested rows! */
    if (n_want_logits > 0) {
        size_t hb_blks = (size_t)c->hidden_size / BDNA_GGML_QK_K;
        size_t row_idx = 0;
        for (size_t t = 0; t < n_items; t++) {
            if (!items[t].want_logits) continue;
            float* xbt = m->b_xb + row_idx * (size_t)c->hidden_size;
            rmsnorm(xbt, m->b_x + t * (size_t)c->hidden_size,
                    (const float*)m->output_norm->data, c->hidden_size, c->rms_norm_eps);
            if (can_q8_h)
                bdna_ggml_quantize_row_q8_k(xbt, m->b_q8k_hidden + row_idx * hb_blks, (size_t)c->hidden_size);
            row_idx++;
        }
        project_batch_vk(m, m->output_weight, m->output_p16, m->vk_output, m->b_xb,
                         can_q8_h ? m->b_q8k_hidden : NULL, n_want_logits, out_logits_batch);
    }

    /* Advance each sequence's cur_pos watermark independently. */
    for (size_t t = 0; t < n_items; t++) {
        if (items[t].pos + 1 > items[t].seq->cur_pos)
            items[t].seq->cur_pos = items[t].pos + 1;
    }
    return BDNA_OK;
}

static float rng_f32(uint64_t* state) {
    uint64_t x = *state;
    if (x == 0) x = 88172645463325252ULL;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *state = x;
    return (float)((x * 2685821657736338717ULL) >> 40) * (1.0f / 16777216.0f);
}

typedef struct { int id; float p; } prob_item_t;
static int cmp_prob_desc(const void* a, const void* b) {
    float pa = ((const prob_item_t*)a)->p, pb = ((const prob_item_t*)b)->p;
    return (pb > pa) - (pb < pa);
}

int bdna_qwen3_sample(const float* logits, int vocab_size,
                      const bdna_qwen3_sample_opts_t* opts,
                      uint64_t* rng_state) {
    if (!logits || vocab_size <= 0) return 0;
    float temp = opts ? opts->temperature : 0.0f;
    if (temp <= 1e-6f) {
        int best = 0; float best_v = logits[0];
        for (int i = 1; i < vocab_size; i++) {
            if (logits[i] > best_v) { best_v = logits[i]; best = i; }
        }
        return best;
    }
    int top_k = opts ? opts->top_k : 0;
    float top_p = opts ? opts->top_p : 1.0f;
    prob_item_t* items = (prob_item_t*)malloc((size_t)vocab_size * sizeof(*items));
    if (!items) return 0;
    float max_l = -FLT_MAX;
    for (int i = 0; i < vocab_size; i++) {
        float v = logits[i] / temp;
        if (v > max_l) max_l = v;
    }
    double sum = 0.0;
    for (int i = 0; i < vocab_size; i++) {
        float e = expf(logits[i] / temp - max_l);
        items[i].id = i; items[i].p = e; sum += e;
    }
    float inv = (float)(1.0 / sum);
    for (int i = 0; i < vocab_size; i++) items[i].p *= inv;
    qsort(items, (size_t)vocab_size, sizeof(*items), cmp_prob_desc);
    int n = vocab_size;
    if (top_k > 0 && top_k < n) n = top_k;
    if (top_p > 0.0f && top_p < 1.0f) {
        float cum = 0.0f;
        for (int i = 0; i < n; i++) { cum += items[i].p; if (cum >= top_p) { n = i + 1; break; } }
    }
    float norm = 0.0f;
    for (int i = 0; i < n; i++) norm += items[i].p;
    float r = rng_f32(rng_state) * norm, cdf = 0.0f;
    int chosen = items[n - 1].id;
    for (int i = 0; i < n; i++) { cdf += items[i].p; if (r <= cdf) { chosen = items[i].id; break; } }
    free(items);
    return chosen;
}
