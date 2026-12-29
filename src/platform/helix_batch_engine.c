#define _POSIX_C_SOURCE 200809L
#include "helix_batch_engine.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CB_MAX_SLOTS 32
#define CB_TOK_RING  1024

static uint64_t cb_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000ULL + (uint64_t)ts.tv_nsec / 1000000ULL;
}

typedef enum {
    REQ_QUEUED  = 0,
    REQ_PREFILL = 1,
    REQ_DECODE  = 2,
    REQ_DONE    = 3
} cb_rstate_t;

struct helix_cb_req {
    _Atomic int refs;
    pthread_mutex_t mu;
    pthread_cond_t cv;

    uint64_t req_id;
    uint64_t tenant_id;
    int* prompt_ids;
    size_t n_prompt;
    size_t prefill_done;
    int max_tokens;
    int gen_count;
    int next_input_tok;
    int have_next_tok;
    bdna_qwen3_sample_opts_t sample_opts;
    uint64_t rng_state;

    const helix_cancel_token_t* ext_cancel;
    _Atomic int local_cancel;

    /* Per-sequence KV ownership */
    bdna_qwen3_seq_t* seq;
    cb_rstate_t state;
    helix_cb_finish_t finish;
    uint64_t submit_ms;
    uint64_t ttft_ms;

    /* Per-request bounded token queue (client reads independently) */
    int ring[CB_TOK_RING];
    size_t r_head;
    size_t r_tail;
    int done_flag;
};

struct helix_cb_engine {
    bdna_qwen3_model_t* model;
    const bdna_qwen3_config_t* mcfg;
    const bdna_qwen3_tokenizer_t* tok;
    helix_cb_cfg_t cfg;

    pthread_mutex_t mu;
    pthread_cond_t cv;
    pthread_t worker;
    int worker_ok;
    int stopping;

    helix_cb_req_t* slots[CB_MAX_SLOTS];
    size_t rr_cursor;
    uint64_t next_req_id;

    int active_seqs;
    int queued_seqs;
    uint64_t batches_run;
    uint64_t batch_tokens_total;
    uint64_t decode_steps_total;
    int max_batch_seen;
    uint64_t kv_bytes_active;
    uint64_t peak_kv_bytes;
    uint64_t completed_total;
    uint64_t cancelled_total;
    uint64_t rejected_total;
};

static void req_free_if_zero(helix_cb_req_t* r) {
    if (!r) return;
    if (atomic_fetch_sub_explicit(&r->refs, 1, memory_order_acq_rel) == 1) {
        if (r->seq) bdna_qwen3_seq_destroy(r->seq);
        free(r->prompt_ids);
        pthread_cond_destroy(&r->cv);
        pthread_mutex_destroy(&r->mu);
        free(r);
    }
}

static int req_is_cancelled(const helix_cb_req_t* r) {
    if (atomic_load_explicit(&r->local_cancel, memory_order_acquire)) return 1;
    if (r->ext_cancel && helix_cancel_is_set(r->ext_cancel)) return 1;
    return 0;
}

static void req_push_tok(helix_cb_req_t* r, int tok_id) {
    pthread_mutex_lock(&r->mu);
    while (((r->r_tail + 1) % CB_TOK_RING) == r->r_head && !req_is_cancelled(r)) {
        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        ts.tv_nsec += 5000000L;
        if (ts.tv_nsec >= 1000000000L) { ts.tv_sec++; ts.tv_nsec -= 1000000000L; }
        pthread_cond_timedwait(&r->cv, &r->mu, &ts);
    }
    if (!req_is_cancelled(r) && ((r->r_tail + 1) % CB_TOK_RING) != r->r_head) {
        r->ring[r->r_tail] = tok_id;
        r->r_tail = (r->r_tail + 1) % CB_TOK_RING;
    }
    pthread_cond_signal(&r->cv);
    pthread_mutex_unlock(&r->mu);
}

static void req_finish(helix_cb_req_t* r, helix_cb_finish_t reason) {
    pthread_mutex_lock(&r->mu);
    if (!r->done_flag) {
        r->finish = reason;
        r->done_flag = 1;
    }
    pthread_cond_broadcast(&r->cv);
    pthread_mutex_unlock(&r->mu);
}

static void engine_reclaim_slot_locked(helix_cb_engine_t* e, int idx, helix_cb_finish_t reason) {
    helix_cb_req_t* r = e->slots[idx];
    if (!r) return;
    if (r->state == REQ_QUEUED) e->queued_seqs--;
    else if (r->state == REQ_PREFILL || r->state == REQ_DECODE) e->active_seqs--;

    if (r->seq) {
        uint64_t b = bdna_qwen3_seq_kv_bytes(r->seq);
        if (e->kv_bytes_active >= b) e->kv_bytes_active -= b;
        else e->kv_bytes_active = 0;
        bdna_qwen3_seq_destroy(r->seq);
        r->seq = NULL;
    }
    if (e->cfg.kv_pool) helix_kv_free_request(e->cfg.kv_pool, r->tenant_id, r->req_id);
    if (reason == HELIX_CB_FINISH_CANCEL) e->cancelled_total++;
    else e->completed_total++;

    r->state = REQ_DONE;
    e->slots[idx] = NULL;
    req_finish(r, reason);
    req_free_if_zero(r);
}

static void* cb_worker_main(void* arg) {
    helix_cb_engine_t* e = (helix_cb_engine_t*)arg;
    int max_batch = bdna_qwen3_model_batch_size(e->model);
    if (max_batch <= 0) max_batch = 16;
    if (max_batch > 32) max_batch = 32;

    bdna_qwen3_batch_item_t* items = (bdna_qwen3_batch_item_t*)calloc((size_t)max_batch, sizeof(*items));
    helix_cb_req_t** item_owner = (helix_cb_req_t**)calloc((size_t)max_batch, sizeof(*item_owner));
    float* logits_buf = (float*)malloc((size_t)max_batch * (size_t)e->mcfg->vocab_size * sizeof(float));
    if (!items || !item_owner || !logits_buf) {
        free(items); free(item_owner); free(logits_buf);
        return NULL;
    }

    for (;;) {
        size_t n_items = 0;
        size_t n_logits = 0;
        size_t n_decode_in_batch = 0;
        int want_slot[32];
        size_t n_want_idx = 0;

        pthread_mutex_lock(&e->mu);
        for (;;) {
            /* 1. Reap cancelled/stopping slots immediately and free+zero their KV. */
            for (int i = 0; i < e->cfg.max_queue; i++) {
                helix_cb_req_t* r = e->slots[i];
                if (!r) continue;
                if (e->stopping || req_is_cancelled(r)) {
                    engine_reclaim_slot_locked(e, i, HELIX_CB_FINISH_CANCEL);
                }
            }
            if (e->stopping) {
                pthread_mutex_unlock(&e->mu);
                goto cleanup;
            }

            /* 2. Admit queued requests into free active slots (fair round-robin). */
            for (int i = 0; i < e->cfg.max_queue && e->active_seqs < e->cfg.max_active; i++) {
                helix_cb_req_t* r = e->slots[i];
                if (!r || r->state != REQ_QUEUED) continue;
                int req_ctx = (int)r->n_prompt + r->max_tokens + 4;
                if (req_ctx > e->mcfg->active_context_length) req_ctx = e->mcfg->active_context_length;
                if (e->cfg.kv_budget_bytes > 0 && e->kv_bytes_active >= e->cfg.kv_budget_bytes) break;
                bdna_qwen3_seq_t* seq = NULL;
                if (bdna_qwen3_seq_create(e->model, r->tenant_id, r->req_id, req_ctx, &seq) != BDNA_OK || !seq) {
                    engine_reclaim_slot_locked(e, i, HELIX_CB_FINISH_ERROR);
                    continue;
                }
                r->seq = seq;
                r->state = REQ_PREFILL;
                e->queued_seqs--;
                e->active_seqs++;
                uint64_t b = bdna_qwen3_seq_kv_bytes(seq);
                e->kv_bytes_active += b;
                if (e->kv_bytes_active > e->peak_kv_bytes) e->peak_kv_bytes = e->kv_bytes_active;
            }

            if (e->active_seqs == 0) {
                pthread_cond_wait(&e->cv, &e->mu);
                continue;
            }

            /* 3. Dynamic continuous batch formation:
             *    - First pack 1 token from EVERY active DECODE sequence (low latency, high weight reuse).
             *    - Fill remaining batch budget with chunked PREFILL tokens so decode & prefill mix! */
            n_items = 0;
            n_logits = 0;
            n_decode_in_batch = 0;
            n_want_idx = 0;

            for (int step = 0; step < e->cfg.max_queue && n_items < (size_t)max_batch; step++) {
                int i = (int)((e->rr_cursor + (size_t)step) % (size_t)e->cfg.max_queue);
                helix_cb_req_t* r = e->slots[i];
                if (!r || r->state != REQ_DECODE || !r->have_next_tok) continue;
                int pos = bdna_qwen3_seq_pos(r->seq);
                if (pos >= e->mcfg->active_context_length) {
                    engine_reclaim_slot_locked(e, i, HELIX_CB_FINISH_LENGTH);
                    continue;
                }
                items[n_items].seq = r->seq;
                items[n_items].token_id = r->next_input_tok;
                items[n_items].pos = pos;
                items[n_items].want_logits = 1;
                item_owner[n_items] = r;
                atomic_fetch_add_explicit(&r->refs, 1, memory_order_relaxed);
                want_slot[n_want_idx++] = (int)n_items;
                n_items++;
                n_logits++;
                n_decode_in_batch++;
            }

            for (int step = 0; step < e->cfg.max_queue && n_items < (size_t)max_batch; step++) {
                int i = (int)((e->rr_cursor + (size_t)step) % (size_t)e->cfg.max_queue);
                helix_cb_req_t* r = e->slots[i];
                if (!r || r->state != REQ_PREFILL) continue;
                size_t rem_p = r->n_prompt - r->prefill_done;
                size_t space = (size_t)max_batch - n_items;
                size_t take = rem_p;
                if (take > (size_t)e->cfg.prefill_chunk) take = (size_t)e->cfg.prefill_chunk;
                if (take > space) take = space;
                for (size_t k = 0; k < take; k++) {
                    int is_last = (r->prefill_done + k + 1 == r->n_prompt);
                    items[n_items].seq = r->seq;
                    items[n_items].token_id = r->prompt_ids[r->prefill_done + k];
                    items[n_items].pos = (int)(r->prefill_done + k);
                    items[n_items].want_logits = is_last ? 1 : 0;
                    item_owner[n_items] = r;
                    atomic_fetch_add_explicit(&r->refs, 1, memory_order_relaxed);
                    if (is_last) { want_slot[n_want_idx++] = (int)n_items; n_logits++; }
                    n_items++;
                }
                r->prefill_done += take;
            }
            e->rr_cursor = (e->rr_cursor + 1) % (size_t)e->cfg.max_queue;

            if (n_items > 0) {
                /* Refresh KV accounting before unlocking. */
                uint64_t kv_sum = 0;
                for (int i = 0; i < e->cfg.max_queue; i++) {
                    if (e->slots[i] && e->slots[i]->seq) kv_sum += bdna_qwen3_seq_kv_bytes(e->slots[i]->seq);
                }
                e->kv_bytes_active = kv_sum;
                if (kv_sum > e->peak_kv_bytes) e->peak_kv_bytes = kv_sum;
                break;
            }
            pthread_cond_wait(&e->cv, &e->mu);
        }
        pthread_mutex_unlock(&e->mu);

        /* 4. Execute ONE batched transformer forward pass across ALL active sequences! */
        if (getenv("HELIX_CB_TRACE")) {
            fprintf(stderr, "[cb] batch n=%zu lg=%zu:", n_items, n_logits);
            for (size_t t = 0; t < n_items; t++)
                fprintf(stderr, " (r%llu@%d=%d%s)", (unsigned long long)item_owner[t]->req_id,
                        items[t].pos, items[t].token_id, items[t].want_logits ? "*" : "");
            fprintf(stderr, "\n");
        }
        bdna_status_t st = bdna_qwen3_step_batch(e->model, items, n_items, n_logits ? logits_buf : NULL);

        /* 5. Demultiplex sampled tokens strictly to each owning sequence. */
        pthread_mutex_lock(&e->mu);
        e->batches_run++;
        e->batch_tokens_total += (uint64_t)n_items;
        e->decode_steps_total += (uint64_t)n_decode_in_batch;
        if ((int)n_items > e->max_batch_seen) e->max_batch_seen = (int)n_items;

        if (st != BDNA_OK) {
            for (int i = 0; i < e->cfg.max_queue; i++) {
                if (e->slots[i] && (e->slots[i]->state == REQ_PREFILL || e->slots[i]->state == REQ_DECODE))
                    engine_reclaim_slot_locked(e, i, HELIX_CB_FINISH_ERROR);
            }
        } else {
            uint64_t now = cb_now_ms();
            for (size_t w = 0; w < n_want_idx; w++) {
                int idx = want_slot[w];
                helix_cb_req_t* r = item_owner[idx];
                if (req_is_cancelled(r)) continue;
                const float* row_logits = logits_buf + w * (size_t)e->mcfg->vocab_size;
                int next_id = bdna_qwen3_sample(row_logits, e->mcfg->vocab_size, &r->sample_opts, &r->rng_state);
                if (r->ttft_ms == 0) r->ttft_ms = now - r->submit_ms;

                int is_stop = bdna_qwen3_tokenizer_is_special_stop(e->tok, next_id);
                if (!is_stop) {
                    req_push_tok(r, next_id);
                    r->gen_count++;
                }
                r->next_input_tok = next_id;
                r->have_next_tok = 1;
                r->state = REQ_DECODE;

                helix_cb_finish_t fin = HELIX_CB_FINISH_NONE;
                if (is_stop) fin = HELIX_CB_FINISH_STOP;
                else if (r->gen_count >= r->max_tokens) fin = HELIX_CB_FINISH_LENGTH;
                else if (r->seq && bdna_qwen3_seq_pos(r->seq) >= e->mcfg->active_context_length) fin = HELIX_CB_FINISH_LENGTH;

                if (fin != HELIX_CB_FINISH_NONE) {
                    for (int s = 0; s < e->cfg.max_queue; s++) {
                        if (e->slots[s] == r) { engine_reclaim_slot_locked(e, s, fin); break; }
                    }
                }
            }
        }
        pthread_mutex_unlock(&e->mu);

        for (size_t t = 0; t < n_items; t++) req_free_if_zero(item_owner[t]);
    }

cleanup:
    free(items);
    free(item_owner);
    free(logits_buf);
    return NULL;
}

helix_status_t helix_cb_create(bdna_qwen3_model_t* model, const helix_cb_cfg_t* cfg,
                               helix_cb_engine_t** out) {
    if (!model || !out) return HELIX_ERR_INVALID;
    *out = NULL;
    helix_cb_engine_t* e = (helix_cb_engine_t*)calloc(1, sizeof(*e));
    if (!e) return HELIX_ERR_NOMEM;
    e->model = model;
    e->mcfg = bdna_qwen3_config(model);
    e->tok = bdna_qwen3_tokenizer(model);
    if (cfg) e->cfg = *cfg;
    if (e->cfg.max_active <= 0) e->cfg.max_active = 4;
    if (e->cfg.max_active > 8) e->cfg.max_active = 8;
    if (e->cfg.max_queue <= 0) e->cfg.max_queue = 16;
    if (e->cfg.max_queue > CB_MAX_SLOTS) e->cfg.max_queue = CB_MAX_SLOTS;
    if (e->cfg.max_active > e->cfg.max_queue) e->cfg.max_active = e->cfg.max_queue;
    if (e->cfg.prefill_chunk <= 0) e->cfg.prefill_chunk = 8;
    e->next_req_id = 1;
    pthread_mutex_init(&e->mu, NULL);
    pthread_cond_init(&e->cv, NULL);
    if (pthread_create(&e->worker, NULL, cb_worker_main, e) != 0) {
        pthread_cond_destroy(&e->cv);
        pthread_mutex_destroy(&e->mu);
        free(e);
        return HELIX_ERR_IO;
    }
    e->worker_ok = 1;
    *out = e;
    return HELIX_OK;
}

void helix_cb_destroy(helix_cb_engine_t* e) {
    if (!e) return;
    pthread_mutex_lock(&e->mu);
    e->stopping = 1;
    pthread_cond_broadcast(&e->cv);
    pthread_mutex_unlock(&e->mu);
    if (e->worker_ok) pthread_join(e->worker, NULL);
    pthread_cond_destroy(&e->cv);
    pthread_mutex_destroy(&e->mu);
    free(e);
}

helix_status_t helix_cb_submit(helix_cb_engine_t* e,
                               uint64_t tenant_id,
                               const int* prompt_ids, size_t n_prompt,
                               int max_tokens,
                               const bdna_qwen3_sample_opts_t* sample_opts,
                               uint64_t rng_seed,
                               const helix_cancel_token_t* cancel,
                               helix_cb_req_t** out_req) {
    if (!e || !prompt_ids || n_prompt == 0 || max_tokens <= 0 || !out_req)
        return HELIX_ERR_INVALID;
    if ((int)n_prompt >= e->mcfg->active_context_length)
        return HELIX_ERR_OVERFLOW;
    *out_req = NULL;

    pthread_mutex_lock(&e->mu);
    int idx = -1;
    for (int i = 0; i < e->cfg.max_queue; i++) {
        if (!e->slots[i]) { idx = i; break; }
    }
    if (idx < 0) {
        e->rejected_total++;
        pthread_mutex_unlock(&e->mu);
        return HELIX_ERR_BUSY;
    }
    uint64_t rid = e->next_req_id++;
    if (e->cfg.kv_pool) {
        uint32_t blk = 0;
        if (helix_kv_alloc_block(e->cfg.kv_pool, tenant_id, rid, &blk) != HELIX_OK) {
            e->rejected_total++;
            pthread_mutex_unlock(&e->mu);
            return HELIX_ERR_NOMEM;
        }
    }

    helix_cb_req_t* r = (helix_cb_req_t*)calloc(1, sizeof(*r));
    if (!r) {
        if (e->cfg.kv_pool) helix_kv_free_request(e->cfg.kv_pool, tenant_id, rid);
        pthread_mutex_unlock(&e->mu);
        return HELIX_ERR_NOMEM;
    }
    r->prompt_ids = (int*)malloc(n_prompt * sizeof(int));
    if (!r->prompt_ids) {
        free(r);
        if (e->cfg.kv_pool) helix_kv_free_request(e->cfg.kv_pool, tenant_id, rid);
        pthread_mutex_unlock(&e->mu);
        return HELIX_ERR_NOMEM;
    }
    memcpy(r->prompt_ids, prompt_ids, n_prompt * sizeof(int));
    atomic_init(&r->refs, 2); /* 1 for engine slot, 1 for caller handle */
    atomic_init(&r->local_cancel, 0);
    pthread_mutex_init(&r->mu, NULL);
    pthread_cond_init(&r->cv, NULL);
    r->req_id = rid;
    r->tenant_id = tenant_id;
    r->n_prompt = n_prompt;
    r->max_tokens = max_tokens;
    if (sample_opts) r->sample_opts = *sample_opts;
    r->rng_state = rng_seed ? rng_seed : (42ULL ^ rid);
    r->ext_cancel = cancel;
    r->state = REQ_QUEUED;
    r->submit_ms = cb_now_ms();

    e->slots[idx] = r;
    e->queued_seqs++;
    pthread_cond_signal(&e->cv);
    pthread_mutex_unlock(&e->mu);

    *out_req = r;
    return HELIX_OK;
}

int helix_cb_next_token(helix_cb_req_t* r, int* out_tok, helix_cb_finish_t* out_finish) {
    if (!r || !out_tok || !out_finish) return 0;
    pthread_mutex_lock(&r->mu);
    while (r->r_head == r->r_tail && !r->done_flag && !req_is_cancelled(r)) {
        pthread_cond_wait(&r->cv, &r->mu);
    }
    if (r->r_head != r->r_tail) {
        *out_tok = r->ring[r->r_head];
        r->r_head = (r->r_head + 1) % CB_TOK_RING;
        *out_finish = HELIX_CB_FINISH_NONE;
        pthread_cond_signal(&r->cv);
        pthread_mutex_unlock(&r->mu);
        return 1;
    }
    *out_finish = req_is_cancelled(r) ? HELIX_CB_FINISH_CANCEL : r->finish;
    pthread_mutex_unlock(&r->mu);
    return 0;
}

void helix_cb_req_cancel(helix_cb_req_t* r) {
    if (!r) return;
    atomic_store_explicit(&r->local_cancel, 1, memory_order_release);
    pthread_mutex_lock(&r->mu);
    pthread_cond_broadcast(&r->cv);
    pthread_mutex_unlock(&r->mu);
}

void helix_cb_req_metrics(const helix_cb_req_t* r, uint64_t* out_ttft_ms, int* out_gen_tok) {
    if (!r) return;
    if (out_ttft_ms) *out_ttft_ms = r->ttft_ms;
    if (out_gen_tok) *out_gen_tok = r->gen_count;
}

void helix_cb_req_release(helix_cb_req_t* r) {
    req_free_if_zero(r);
}

void helix_cb_stats(const helix_cb_engine_t* e, helix_cb_stats_t* out) {
    if (!e || !out) return;
    helix_cb_engine_t* me = (helix_cb_engine_t*)e;
    pthread_mutex_lock(&me->mu);
    out->active_seqs = me->active_seqs;
    out->queued_seqs = me->queued_seqs;
    out->max_active = me->cfg.max_active;
    out->batches_run = me->batches_run;
    out->batch_tokens_total = me->batch_tokens_total;
    out->decode_steps_total = me->decode_steps_total;
    out->max_batch_seen = me->max_batch_seen;
    out->kv_bytes_active = me->kv_bytes_active;
    out->peak_kv_bytes = me->peak_kv_bytes;
    out->completed_total = me->completed_total;
    out->cancelled_total = me->cancelled_total;
    out->rejected_total = me->rejected_total;
    pthread_mutex_unlock(&me->mu);
}
