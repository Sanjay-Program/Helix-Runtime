#ifndef HELIX_DIST_RUNTIME_H
#define HELIX_DIST_RUNTIME_H

#include "helix/runtime.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    HELIX_PAR_SINGLE_DEVICE = 0,
    HELIX_PAR_DATA          = 1,
    HELIX_PAR_TENSOR        = 2,
    HELIX_PAR_PIPELINE      = 3,
    HELIX_PAR_EXPERT        = 4,
    HELIX_PAR_INSUFFICIENT  = 5
} helix_parallel_mode_t;

typedef struct {
    int n_nodes;
    int gpus_per_node;
    uint64_t mem_per_device_bytes;
    double interconnect_gbps;    /* e.g. 16 (PCIe4), 450 (NVLink), 1.25 (10GbE) */
    int is_moe;
    uint64_t model_bytes;
    uint64_t kv_bytes;
} helix_dist_topo_t;

typedef struct {
    helix_parallel_mode_t mode;
    int tp_size;
    int pp_size;
    int ep_size;
    int dp_size;
    uint64_t total_cluster_mem;
    char reason[192];
} helix_dist_plan_t;

const char* helix_parallel_mode_name(helix_parallel_mode_t mode);
helix_status_t helix_dist_plan(const helix_dist_topo_t* topo, helix_dist_plan_t* out);

/* Authenticated framed TCP worker RPC (portable baseline transport).
 * Frame: [magic 'HLR1' (4B)][op (4B)][payload_len (4B)][auth_len (4B)] + auth + payload. */
typedef enum {
    HELIX_RPC_PING       = 1,
    HELIX_RPC_MATVEC_F32 = 2, /* payload: [rows u32][cols u32][W f32[rows*cols]][x f32[cols]] */
    HELIX_RPC_SHUTDOWN   = 3
} helix_rpc_op_t;

typedef struct helix_rpc_worker helix_rpc_worker_t;

/* Starts a loopback/TCP RPC worker on `bind_port` (0 = OS ephemeral port). */
helix_status_t helix_rpc_worker_start(const char* auth_token, uint16_t bind_port,
                                      uint16_t* out_port, helix_rpc_worker_t** out);
void helix_rpc_worker_stop(helix_rpc_worker_t* w);
uint64_t helix_rpc_worker_reqs(const helix_rpc_worker_t* w);

helix_status_t helix_rpc_ping(const char* host, uint16_t port, const char* auth_token);
helix_status_t helix_rpc_matvec_f32(const char* host, uint16_t port, const char* auth_token,
                                    const float* W, const float* x, float* y,
                                    uint32_t rows, uint32_t cols);
helix_status_t helix_rpc_shutdown(const char* host, uint16_t port, const char* auth_token);

#ifdef __cplusplus
}
#endif

#endif /* HELIX_DIST_RUNTIME_H */
