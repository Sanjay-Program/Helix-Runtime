#include "../src/scheduler/batch_scheduler.h"
#include "../src/scheduler/kv_paged.h"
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
    helix_kv_pool_cfg_t kcfg = { .n_blocks = 8, .block_tokens = 16, .bytes_per_token = 4 };
    helix_kv_pool_t* pool = NULL;
    CHECK(helix_kv_pool_create(&kcfg, &pool) == HELIX_OK);

    uint32_t b1 = 99, b2 = 99;
    CHECK(helix_kv_alloc_block(pool, 1001, 1, &b1) == HELIX_OK);
    CHECK(helix_kv_alloc_block(pool, 1002, 2, &b2) == HELIX_OK);
    CHECK(b1 != b2);

    size_t blen = 0;
    uint8_t* p1 = helix_kv_block_ptr(pool, 1001, 1, b1, &blen);
    CHECK(p1 && blen == 64);
    memset(p1, 0xAB, blen);
    CHECK(helix_kv_block_ptr(pool, 1002, 2, b1, &blen) == NULL);
    CHECK(helix_kv_free_block(pool, 1002, 2, b1) == HELIX_ERR_INVALID);
    CHECK(helix_kv_free_block(pool, 1001, 1, b1) == HELIX_OK);
    uint32_t b3 = 99;
    CHECK(helix_kv_alloc_block(pool, 1003, 3, &b3) == HELIX_OK);
    uint8_t* p3 = helix_kv_block_ptr(pool, 1003, 3, b3, &blen);
    CHECK(p3 != NULL);
    for (size_t i = 0; i < blen; i++) CHECK(p3[i] == 0);
    CHECK(helix_kv_free_request(pool, 1002, 2) == 1);
    CHECK(helix_kv_free_request(pool, 1003, 3) == 1);

    uint32_t blks[8];
    for (int i = 0; i < 8; i++) CHECK(helix_kv_alloc_block(pool, 7, 1, &blks[i]) == HELIX_OK);
    uint32_t extra = 0;
    CHECK(helix_kv_alloc_block(pool, 7, 2, &extra) == HELIX_ERR_NOMEM);
    CHECK(helix_kv_free_request(pool, 7, 1) == 8);

    helix_sched_cfg_t scfg = { .max_queue = 4, .max_active = 2, .prefill_chunk = 16, .kv_pool = pool };
    helix_scheduler_t* s = NULL;
    CHECK(helix_sched_create(&scfg, &s) == HELIX_OK);

    helix_cancel_token_t ct1, ct2, ct3;
    helix_cancel_init(&ct1); helix_cancel_init(&ct2); helix_cancel_init(&ct3);
    uint64_t r1 = 0, r2 = 0, r3 = 0, r4 = 0, r5 = 0;
    CHECK(helix_sched_submit(s, 1, 64, 10, 0, &ct1, &r1) == HELIX_OK);
    CHECK(helix_sched_submit(s, 2,  4,  1, 0, &ct2, &r2) == HELIX_OK);
    CHECK(helix_sched_submit(s, 3,  8,  4, 0, &ct3, &r3) == HELIX_OK);
    CHECK(helix_sched_submit(s, 4,  8,  4, 0, NULL, &r4) == HELIX_OK);
    CHECK(helix_sched_submit(s, 5,  8,  4, 0, NULL, &r5) == HELIX_ERR_BUSY);

    helix_sched_step_t st;
    int r1_seen = 0, r2_done = 0;
    while (helix_sched_next(s, &st)) {
        if (st.req_id == r1) {
            r1_seen++;
            helix_sched_complete_step(s, r1, st.prefill_done < st.prompt_tokens ? 16 : 0,
                                      st.prefill_done >= st.prompt_tokens ? 1 : 0, 0);
        } else if (st.req_id == r2) {
            helix_sched_complete_step(s, r2, 4, 1, 1);
            r2_done = 1;
            break;
        }
    }
    CHECK(r2_done && r1_seen <= 2);

    helix_cancel_set(&ct3);
    CHECK(helix_sched_cancel(s, r1) == HELIX_OK);
    while (helix_sched_next(s, &st)) {
        helix_sched_complete_step(s, st.req_id, st.prompt_tokens, st.max_new_tokens, 1);
    }

    for (int i = 0; i < 200; i++) {
        uint64_t rid = 0;
        CHECK(helix_sched_submit(s, (uint64_t)(i + 1), 8, 2, 5000, NULL, &rid) == HELIX_OK);
        CHECK(helix_sched_next(s, &st) == 1 && st.req_id == rid);
        helix_sched_complete_step(s, rid, 8, 2, 1);
    }

    helix_kv_pool_stats_t ps;
    helix_kv_pool_stats(pool, &ps);
    CHECK(ps.used_blocks == 0);
    helix_sched_stats_t ss;
    helix_sched_stats(s, &ss);
    CHECK(ss.active == 0 && ss.queued == 0 && ss.rejected_total == 1 && ss.completed_total == 202);

    helix_sched_destroy(s);
    helix_kv_pool_destroy(pool);
    printf("test_scheduler: PASS (isolation=ok, zeroed_on_free=ok, fairness=ok, backpressure=ok, 200x_leak_free=ok)\n");
    return 0;
}
