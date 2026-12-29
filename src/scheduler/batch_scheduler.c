#define _POSIX_C_SOURCE 200809L
#include "batch_scheduler.h"

#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    int used;
    helix_sched_step_t req;
} slot_t;

struct helix_scheduler {
    pthread_mutex_t mu;
    int max_queue;
    int max_active;
    int prefill_chunk;
    size_t rr_cursor;
    uint64_t next_id;
    helix_kv_pool_t* kv_pool;
    slot_t* slots;
    int queued_count;
    int active_count;
    uint64_t admitted_total;
    uint64_t completed_total;
    uint64_t cancelled_total;
    uint64_t expired_total;
    uint64_t rejected_total;
};

uint64_t helix_monotonic_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000ULL + (uint64_t)ts.tv_nsec / 1000000ULL;
}

helix_status_t helix_sched_create(const helix_sched_cfg_t* cfg, helix_scheduler_t** out) {
    if (!cfg || !out || cfg->max_queue <= 0 || cfg->max_active <= 0) return HELIX_ERR_INVALID;
    *out = NULL;
    helix_scheduler_t* s = (helix_scheduler_t*)calloc(1, sizeof(*s));
    if (!s) return HELIX_ERR_NOMEM;
    s->slots = (slot_t*)calloc((size_t)cfg->max_queue, sizeof(slot_t));
    if (!s->slots) { free(s); return HELIX_ERR_NOMEM; }
    s->max_queue = cfg->max_queue;
    s->max_active = cfg->max_active <= cfg->max_queue ? cfg->max_active : cfg->max_queue;
    s->prefill_chunk = cfg->prefill_chunk > 0 ? cfg->prefill_chunk : 32;
    s->kv_pool = cfg->kv_pool;
    s->next_id = 1;
    pthread_mutex_init(&s->mu, NULL);
    *out = s;
    return HELIX_OK;
}

void helix_sched_destroy(helix_scheduler_t* s) {
    if (!s) return;
    if (s->kv_pool) {
        for (int i = 0; i < s->max_queue; i++) {
            if (s->slots[i].used)
                helix_kv_free_request(s->kv_pool, s->slots[i].req.tenant_id, s->slots[i].req.req_id);
        }
    }
    free(s->slots);
    pthread_mutex_destroy(&s->mu);
    free(s);
}

static void release_slot(helix_scheduler_t* s, slot_t* sl, helix_req_state_t reason) {
    if (!sl->used) return;
    if (sl->req.state == HELIX_REQ_QUEUED) s->queued_count--;
    else if (sl->req.state == HELIX_REQ_PREFILL || sl->req.state == HELIX_REQ_DECODE) s->active_count--;
    if (s->kv_pool) helix_kv_free_request(s->kv_pool, sl->req.tenant_id, sl->req.req_id);
    if (reason == HELIX_REQ_CANCELLED) s->cancelled_total++;
    else if (reason == HELIX_REQ_EXPIRED) s->expired_total++;
    else if (reason == HELIX_REQ_DONE) s->completed_total++;
    sl->used = 0;
    memset(&sl->req, 0, sizeof(sl->req));
}

helix_status_t helix_sched_submit(helix_scheduler_t* s, uint64_t tenant_id,
                                  int prompt_tokens, int max_new_tokens,
                                  uint64_t timeout_ms,
                                  const helix_cancel_token_t* cancel,
                                  uint64_t* out_req_id) {
    if (!s || !out_req_id || prompt_tokens <= 0 || max_new_tokens < 0) return HELIX_ERR_INVALID;
    pthread_mutex_lock(&s->mu);
    int idx = -1;
    for (int i = 0; i < s->max_queue; i++) {
        if (!s->slots[i].used) { idx = i; break; }
    }
    if (idx < 0) {
        s->rejected_total++;
        pthread_mutex_unlock(&s->mu);
        return HELIX_ERR_BUSY;
    }

    uint64_t id = s->next_id++;
    if (s->kv_pool) {
        /* Admission control: require at least 1 initial KV block for tenant. */
        uint32_t blk = 0;
        helix_status_t st = helix_kv_alloc_block(s->kv_pool, tenant_id, id, &blk);
        if (st != HELIX_OK) {
            s->rejected_total++;
            pthread_mutex_unlock(&s->mu);
            return HELIX_ERR_NOMEM;
        }
    }

    slot_t* sl = &s->slots[idx];
    sl->used = 1;
    sl->req.req_id = id;
    sl->req.tenant_id = tenant_id;
    sl->req.prompt_tokens = prompt_tokens;
    sl->req.max_new_tokens = max_new_tokens;
    sl->req.prefill_done = 0;
    sl->req.decode_done = 0;
    sl->req.deadline_ms = timeout_ms > 0 ? helix_monotonic_ms() + timeout_ms : 0;
    sl->req.state = HELIX_REQ_QUEUED;
    sl->req.cancel = cancel;
    s->queued_count++;
    s->admitted_total++;
    *out_req_id = id;
    pthread_mutex_unlock(&s->mu);
    return HELIX_OK;
}

helix_status_t helix_sched_cancel(helix_scheduler_t* s, uint64_t req_id) {
    if (!s || req_id == 0) return HELIX_ERR_INVALID;
    pthread_mutex_lock(&s->mu);
    for (int i = 0; i < s->max_queue; i++) {
        if (s->slots[i].used && s->slots[i].req.req_id == req_id) {
            release_slot(s, &s->slots[i], HELIX_REQ_CANCELLED);
            pthread_mutex_unlock(&s->mu);
            return HELIX_OK;
        }
    }
    pthread_mutex_unlock(&s->mu);
    return HELIX_ERR_INVALID;
}

int helix_sched_next(helix_scheduler_t* s, helix_sched_step_t* out) {
    if (!s || !out) return 0;
    pthread_mutex_lock(&s->mu);
    uint64_t now = helix_monotonic_ms();

    /* Reap cancelled / expired slots first and promote queued slots fairly. */
    for (int i = 0; i < s->max_queue; i++) {
        slot_t* sl = &s->slots[i];
        if (!sl->used) continue;
        if (sl->req.cancel && helix_cancel_is_set(sl->req.cancel)) {
            release_slot(s, sl, HELIX_REQ_CANCELLED);
        } else if (sl->req.deadline_ms > 0 && now >= sl->req.deadline_ms) {
            release_slot(s, sl, HELIX_REQ_EXPIRED);
        }
    }
    for (int i = 0; i < s->max_queue && s->active_count < s->max_active; i++) {
        slot_t* sl = &s->slots[i];
        if (sl->used && sl->req.state == HELIX_REQ_QUEUED) {
            sl->req.state = HELIX_REQ_PREFILL;
            s->queued_count--;
            s->active_count++;
        }
    }

    /* Round-robin across active slots so a long prompt never starves short requests. */
    for (int step = 0; step < s->max_queue; step++) {
        size_t i = (s->rr_cursor + (size_t)step) % (size_t)s->max_queue;
        slot_t* sl = &s->slots[i];
        if (!sl->used) continue;
        if (sl->req.state == HELIX_REQ_PREFILL || sl->req.state == HELIX_REQ_DECODE) {
            *out = sl->req;
            s->rr_cursor = (i + 1) % (size_t)s->max_queue;
            pthread_mutex_unlock(&s->mu);
            return 1;
        }
    }
    pthread_mutex_unlock(&s->mu);
    return 0;
}

void helix_sched_complete_step(helix_scheduler_t* s, uint64_t req_id,
                               int prefill_tokens_done, int decode_tokens_done,
                               int finished) {
    if (!s || req_id == 0) return;
    pthread_mutex_lock(&s->mu);
    for (int i = 0; i < s->max_queue; i++) {
        slot_t* sl = &s->slots[i];
        if (!sl->used || sl->req.req_id != req_id) continue;
        sl->req.prefill_done += prefill_tokens_done;
        sl->req.decode_done += decode_tokens_done;
        if (finished || sl->req.decode_done >= sl->req.max_new_tokens) {
            if (sl->req.prefill_done >= sl->req.prompt_tokens || finished) {
                release_slot(s, sl, HELIX_REQ_DONE);
            }
        } else if (sl->req.prefill_done >= sl->req.prompt_tokens) {
            sl->req.state = HELIX_REQ_DECODE;
        }
        break;
    }
    pthread_mutex_unlock(&s->mu);
}

void helix_sched_stats(const helix_scheduler_t* s, helix_sched_stats_t* out) {
    if (!s || !out) return;
    helix_scheduler_t* ms = (helix_scheduler_t*)s;
    pthread_mutex_lock(&ms->mu);
    out->queued = ms->queued_count;
    out->active = ms->active_count;
    out->admitted_total = ms->admitted_total;
    out->completed_total = ms->completed_total;
    out->cancelled_total = ms->cancelled_total;
    out->expired_total = ms->expired_total;
    out->rejected_total = ms->rejected_total;
    pthread_mutex_unlock(&ms->mu);
}
