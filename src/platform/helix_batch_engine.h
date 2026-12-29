#ifndef HELIX_BATCH_ENGINE_H
#define HELIX_BATCH_ENGINE_H

#include "bdna_qwen3.h"
#include "helix/runtime.h"
#include "../scheduler/kv_paged.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct helix_cb_engine helix_cb_engine_t;
typedef struct helix_cb_req helix_cb_req_t;

typedef enum {
    HELIX_CB_FINISH_NONE    = 0,
    HELIX_CB_FINISH_STOP    = 1,
    HELIX_CB_FINISH_LENGTH  = 2,
    HELIX_CB_FINISH_CANCEL  = 3,
    HELIX_CB_FINISH_ERROR   = 4
} helix_cb_finish_t;

typedef struct {
    int max_active;           /* max concurrent sequences (default 4, max 8) */
    int max_queue;            /* max active + queued requests (default 16) */
    int prefill_chunk;        /* max prefill tokens per seq per batch step (default 8) */
    uint64_t kv_budget_bytes; /* optional KV cap across all active seqs (0 = auto) */
    helix_kv_pool_t* kv_pool; /* optional paged admission pool */
} helix_cb_cfg_t;

typedef struct {
    int active_seqs;
    int queued_seqs;
    int max_active;
    uint64_t batches_run;
    uint64_t batch_tokens_total;
    uint64_t decode_steps_total;
    int max_batch_seen;
    uint64_t kv_bytes_active;
    uint64_t peak_kv_bytes;
    uint64_t completed_total;
    uint64_t cancelled_total;
    uint64_t rejected_total;
} helix_cb_stats_t;

/* Internal accessor implemented in src/runtime/helix_runtime.c */
bdna_qwen3_model_t* helix_model_inner_qwen3(helix_model_t* model);

helix_status_t helix_cb_create(bdna_qwen3_model_t* model, const helix_cb_cfg_t* cfg,
                               helix_cb_engine_t** out);
void helix_cb_destroy(helix_cb_engine_t* eng);

/* Submit an independent sequence into the continuous batcher. */
helix_status_t helix_cb_submit(helix_cb_engine_t* eng,
                               uint64_t tenant_id,
                               const int* prompt_ids, size_t n_prompt,
                               int max_tokens,
                               const bdna_qwen3_sample_opts_t* sample_opts,
                               uint64_t rng_seed,
                               const helix_cancel_token_t* cancel,
                               helix_cb_req_t** out_req);

/* Blocks until next generated token is ready, stream finishes, or cancelled.
 * Returns: 1 = token written to *out_tok, 0 = finished (see *out_finish). */
int helix_cb_next_token(helix_cb_req_t* req, int* out_tok, helix_cb_finish_t* out_finish);

/* Signal cancellation (safe on client disconnect). */
void helix_cb_req_cancel(helix_cb_req_t* req);

/* Metrics for the completed/active request. */
void helix_cb_req_metrics(const helix_cb_req_t* req, uint64_t* out_ttft_ms, int* out_gen_tok);

/* Releases caller's handle (safe to call even while coordinator is finishing cleanup). */
void helix_cb_req_release(helix_cb_req_t* req);

void helix_cb_stats(const helix_cb_engine_t* eng, helix_cb_stats_t* out);

#ifdef __cplusplus
}
#endif

#endif /* HELIX_BATCH_ENGINE_H */
