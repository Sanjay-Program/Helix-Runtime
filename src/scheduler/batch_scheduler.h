#ifndef HELIX_BATCH_SCHEDULER_H
#define HELIX_BATCH_SCHEDULER_H

#include "helix/runtime.h"
#include "kv_paged.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct helix_scheduler helix_scheduler_t;

typedef enum {
    HELIX_REQ_QUEUED    = 0,
    HELIX_REQ_PREFILL   = 1,
    HELIX_REQ_DECODE    = 2,
    HELIX_REQ_DONE      = 3,
    HELIX_REQ_CANCELLED = 4,
    HELIX_REQ_EXPIRED   = 5,
    HELIX_REQ_REJECTED  = 6
} helix_req_state_t;

typedef struct {
    int max_queue;           /* max queued + active requests (backpressure) */
    int max_active;          /* max concurrently active slots */
    int prefill_chunk;       /* bounded prefill tokens per step (fairness) */
    helix_kv_pool_t* kv_pool; /* optional paged KV admission pool */
} helix_sched_cfg_t;

typedef struct {
    uint64_t req_id;
    uint64_t tenant_id;
    int prompt_tokens;
    int max_new_tokens;
    int prefill_done;
    int decode_done;
    uint64_t deadline_ms;    /* 0 = no deadline (CLOCK_MONOTONIC ms) */
    helix_req_state_t state;
    const helix_cancel_token_t* cancel;
} helix_sched_step_t;

typedef struct {
    int queued;
    int active;
    uint64_t admitted_total;
    uint64_t completed_total;
    uint64_t cancelled_total;
    uint64_t expired_total;
    uint64_t rejected_total;
} helix_sched_stats_t;

uint64_t helix_monotonic_ms(void);
helix_status_t helix_sched_create(const helix_sched_cfg_t* cfg, helix_scheduler_t** out);
void helix_sched_destroy(helix_scheduler_t* s);
helix_status_t helix_sched_submit(helix_scheduler_t* s, uint64_t tenant_id,
                                  int prompt_tokens, int max_new_tokens,
                                  uint64_t timeout_ms,
                                  const helix_cancel_token_t* cancel,
                                  uint64_t* out_req_id);
helix_status_t helix_sched_cancel(helix_scheduler_t* s, uint64_t req_id);
/* Picks the next fair work quantum (prefill chunk or 1 decode step).
 * Returns 1 if work was returned in *out, 0 if scheduler is idle. */
int helix_sched_next(helix_scheduler_t* s, helix_sched_step_t* out);
void helix_sched_complete_step(helix_scheduler_t* s, uint64_t req_id,
                               int prefill_tokens_done, int decode_tokens_done,
                               int finished);
void helix_sched_stats(const helix_scheduler_t* s, helix_sched_stats_t* out);

#ifdef __cplusplus
}
#endif

#endif /* HELIX_BATCH_SCHEDULER_H */
