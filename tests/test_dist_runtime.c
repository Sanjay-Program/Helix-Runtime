#include "../src/dist/dist_runtime.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>

int main(void) {
    /* 1. Parallelism strategy planner */
    helix_dist_plan_t pl;
    helix_dist_topo_t t_host = { 1, 1, 6ULL << 30, 22.0, 0, 500ULL << 20, 64ULL << 20 };
    assert(helix_dist_plan(&t_host, &pl) == HELIX_OK && pl.mode == HELIX_PAR_SINGLE_DEVICE);

    helix_dist_topo_t t_nv = { 1, 8, 80ULL << 30, 450.0, 0, 140ULL << 30, 16ULL << 30 };
    assert(helix_dist_plan(&t_nv, &pl) == HELIX_OK && pl.mode == HELIX_PAR_TENSOR && pl.tp_size == 8);

    helix_dist_topo_t t_pcie = { 2, 4, 24ULL << 30, 16.0, 0, 120ULL << 30, 8ULL << 30 };
    assert(helix_dist_plan(&t_pcie, &pl) == HELIX_OK && pl.mode == HELIX_PAR_PIPELINE && pl.pp_size == 8);

    helix_dist_topo_t t_moe = { 4, 8, 80ULL << 30, 200.0, 1, 680ULL << 30, 32ULL << 30 };
    assert(helix_dist_plan(&t_moe, &pl) == HELIX_OK && pl.mode == HELIX_PAR_EXPERT && pl.ep_size == 32);

    helix_dist_topo_t t_huge = { 1, 1, 8ULL << 30, 16.0, 0, 1000ULL << 30, 32ULL << 30 };
    assert(helix_dist_plan(&t_huge, &pl) == HELIX_OK && pl.mode == HELIX_PAR_INSUFFICIENT);

    /* 2. Authenticated localhost TCP RPC worker integration test */
    helix_rpc_worker_t* w = NULL;
    uint16_t port = 0;
    const char* tok = "helix-test-rpc-token-42";
    assert(helix_rpc_worker_start(tok, 0, &port, &w) == HELIX_OK && port > 0);
    assert(helix_rpc_ping("127.0.0.1", port, "wrong-token") == HELIX_ERR_INVALID);
    assert(helix_rpc_ping("127.0.0.1", port, tok) == HELIX_OK);

    float W[6] = { 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f }; /* 2x3 */
    float x[3] = { 0.5f, -1.0f, 2.0f };
    float y[2] = { 0 };
    assert(helix_rpc_matvec_f32("127.0.0.1", port, tok, W, x, y, 2, 3) == HELIX_OK);
    assert(fabsf(y[0] - (0.5f - 2.0f + 6.0f)) < 1e-6f);
    assert(fabsf(y[1] - (2.0f - 5.0f + 12.0f)) < 1e-6f);
    assert(helix_rpc_shutdown("127.0.0.1", port, tok) == HELIX_OK);
    helix_rpc_worker_stop(w);

    printf("[PASS] dist_runtime (planner TP/PP/EP/DP/INSUFFICIENT + auth TCP RPC loopback; NOT multi-node HW tested)\n");
    return 0;
}
