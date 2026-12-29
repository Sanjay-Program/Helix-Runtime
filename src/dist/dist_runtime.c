#define _POSIX_C_SOURCE 200809L
#include "dist_runtime.h"

#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#define HELIX_RPC_MAGIC 0x31524c48u /* "HLR1" LE */
#define HELIX_RPC_MAX_PAYLOAD (16u * 1024u * 1024u)
#define HELIX_RPC_STATUS_OK    0u
#define HELIX_RPC_STATUS_AUTH  1u
#define HELIX_RPC_STATUS_ERR   2u

typedef struct {
    uint32_t magic;
    uint32_t op;
    uint32_t payload_len;
    uint32_t auth_len;
} rpc_hdr_t;

const char* helix_parallel_mode_name(helix_parallel_mode_t m) {
    switch (m) {
        case HELIX_PAR_SINGLE_DEVICE: return "single_device";
        case HELIX_PAR_DATA:          return "data_parallel";
        case HELIX_PAR_TENSOR:        return "tensor_parallel";
        case HELIX_PAR_PIPELINE:      return "pipeline_parallel";
        case HELIX_PAR_EXPERT:        return "expert_parallel";
        case HELIX_PAR_INSUFFICIENT:  return "insufficient_memory";
        default:                      return "unknown";
    }
}

helix_status_t helix_dist_plan(const helix_dist_topo_t* t, helix_dist_plan_t* out) {
    if (!t || !out || t->n_nodes <= 0 || t->gpus_per_node <= 0 || t->mem_per_device_bytes == 0)
        return HELIX_ERR_INVALID;
    memset(out, 0, sizeof(*out));
    int total_devs = t->n_nodes * t->gpus_per_node;
    if (t->mem_per_device_bytes > UINT64_MAX / (uint64_t)total_devs) return HELIX_ERR_OVERFLOW;
    out->total_cluster_mem = (uint64_t)total_devs * t->mem_per_device_bytes;
    uint64_t need = (t->model_bytes > UINT64_MAX - t->kv_bytes) ? UINT64_MAX : (t->model_bytes + t->kv_bytes);

    if (need > out->total_cluster_mem) {
        out->mode = HELIX_PAR_INSUFFICIENT;
        snprintf(out->reason, sizeof(out->reason), "Model+KV exceeds total cluster memory across %d device(s)", total_devs);
        return HELIX_OK;
    }
    if (total_devs == 1) {
        out->mode = HELIX_PAR_SINGLE_DEVICE;
        out->tp_size = out->pp_size = out->ep_size = out->dp_size = 1;
        snprintf(out->reason, sizeof(out->reason), "Single device fits model+KV");
        return HELIX_OK;
    }
    if (need <= t->mem_per_device_bytes) {
        out->mode = HELIX_PAR_DATA;
        out->tp_size = out->pp_size = out->ep_size = 1;
        out->dp_size = total_devs;
        snprintf(out->reason, sizeof(out->reason), "Fits on one device: replicate across %d devices for throughput", total_devs);
        return HELIX_OK;
    }
    if (t->is_moe && total_devs >= 2) {
        out->mode = HELIX_PAR_EXPERT;
        out->ep_size = total_devs;
        out->tp_size = out->pp_size = out->dp_size = 1;
        snprintf(out->reason, sizeof(out->reason), "MoE model exceeds single device: distribute experts across %d devices", total_devs);
        return HELIX_OK;
    }
    /* Never auto-enable tensor parallelism over slow interconnects (< 50 GB/s). */
    if (t->n_nodes == 1 && t->interconnect_gbps >= 50.0) {
        out->mode = HELIX_PAR_TENSOR;
        out->tp_size = t->gpus_per_node;
        out->pp_size = out->ep_size = out->dp_size = 1;
        snprintf(out->reason, sizeof(out->reason), "Fast intra-node interconnect (%.0f GB/s): TP=%d", t->interconnect_gbps, out->tp_size);
        return HELIX_OK;
    }
    out->mode = HELIX_PAR_PIPELINE;
    out->pp_size = total_devs;
    out->tp_size = out->ep_size = out->dp_size = 1;
    snprintf(out->reason, sizeof(out->reason), "Slow/multi-node interconnect (%.1f GB/s): PP=%d minimizes sync", t->interconnect_gbps, out->pp_size);
    return HELIX_OK;
}

static int ct_eq_str(const char* a, size_t alen, const char* b, size_t blen) {
    if (alen != blen) return 0;
    unsigned char diff = 0;
    for (size_t i = 0; i < alen; i++) diff |= (unsigned char)(a[i] ^ b[i]);
    return diff == 0;
}

static int write_all(int fd, const void* buf, size_t len) {
    const uint8_t* p = (const uint8_t*)buf;
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(fd, p + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0) { if (errno == EINTR) continue; return 0; }
        sent += (size_t)n;
    }
    return 1;
}

static int read_all(int fd, void* buf, size_t len) {
    uint8_t* p = (uint8_t*)buf;
    size_t got = 0;
    while (got < len) {
        ssize_t n = recv(fd, p + got, len - got, 0);
        if (n <= 0) { if (n < 0 && errno == EINTR) continue; return 0; }
        got += (size_t)n;
    }
    return 1;
}

struct helix_rpc_worker {
    int listen_fd;
    pthread_t thr;
    _Atomic int stop;
    _Atomic uint64_t reqs;
    char token[128];
};

static void* worker_loop(void* arg) {
    helix_rpc_worker_t* w = (helix_rpc_worker_t*)arg;
    size_t tok_len = strlen(w->token);

    while (!atomic_load(&w->stop)) {
        struct timeval tv = { .tv_sec = 0, .tv_usec = 200000 };
        fd_set rfds; FD_ZERO(&rfds); FD_SET(w->listen_fd, &rfds);
        if (select(w->listen_fd + 1, &rfds, NULL, NULL, &tv) <= 0) continue;
        int cfd = accept(w->listen_fd, NULL, NULL);
        if (cfd < 0) continue;
        struct timeval rtv = { .tv_sec = 2, .tv_usec = 0 };
        setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &rtv, sizeof(rtv));
        setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &rtv, sizeof(rtv));

        rpc_hdr_t h;
        if (!read_all(cfd, &h, sizeof(h)) || h.magic != HELIX_RPC_MAGIC ||
            h.auth_len > 256 || h.payload_len > HELIX_RPC_MAX_PAYLOAD) {
            close(cfd); continue;
        }
        char abuf[257] = {0};
        if (h.auth_len > 0 && !read_all(cfd, abuf, h.auth_len)) { close(cfd); continue; }
        if (!ct_eq_str(abuf, h.auth_len, w->token, tok_len)) {
            uint32_t resp[2] = { HELIX_RPC_STATUS_AUTH, 0 };
            (void)write_all(cfd, resp, sizeof(resp));
            close(cfd); continue;
        }
        uint8_t* payload = NULL;
        if (h.payload_len > 0) {
            payload = (uint8_t*)malloc(h.payload_len);
            if (!payload || !read_all(cfd, payload, h.payload_len)) { free(payload); close(cfd); continue; }
        }
        atomic_fetch_add(&w->reqs, 1);

        if (h.op == HELIX_RPC_PING) {
            uint32_t resp[2] = { HELIX_RPC_STATUS_OK, 0 };
            (void)write_all(cfd, resp, sizeof(resp));
        } else if (h.op == HELIX_RPC_SHUTDOWN) {
            uint32_t resp[2] = { HELIX_RPC_STATUS_OK, 0 };
            (void)write_all(cfd, resp, sizeof(resp));
            atomic_store(&w->stop, 1);
        } else if (h.op == HELIX_RPC_MATVEC_F32 && h.payload_len >= 8) {
            uint32_t rows = 0, cols = 0;
            memcpy(&rows, payload, 4);
            memcpy(&cols, payload + 4, 4);
            uint64_t w_n = (uint64_t)rows * cols;
            uint64_t exp_bytes = 8ULL + (w_n + cols) * 4ULL;
            if (rows == 0 || cols == 0 || exp_bytes != h.payload_len) {
                uint32_t resp[2] = { HELIX_RPC_STATUS_ERR, 0 };
                (void)write_all(cfd, resp, sizeof(resp));
            } else {
                const float* W = (const float*)(payload + 8);
                const float* x = W + w_n;
                float* y = (float*)calloc(rows, sizeof(float));
                if (y) {
                    for (uint32_t r = 0; r < rows; r++) {
                        float acc = 0.0f;
                        const float* wr = W + (size_t)r * cols;
                        for (uint32_t c = 0; c < cols; c++) acc += wr[c] * x[c];
                        y[r] = acc;
                    }
                    uint32_t resp[2] = { HELIX_RPC_STATUS_OK, rows * 4u };
                    (void)write_all(cfd, resp, sizeof(resp));
                    (void)write_all(cfd, y, rows * 4u);
                    free(y);
                } else {
                    uint32_t resp[2] = { HELIX_RPC_STATUS_ERR, 0 };
                    (void)write_all(cfd, resp, sizeof(resp));
                }
            }
        } else {
            uint32_t resp[2] = { HELIX_RPC_STATUS_ERR, 0 };
            (void)write_all(cfd, resp, sizeof(resp));
        }
        free(payload);
        close(cfd);
    }
    return NULL;
}

helix_status_t helix_rpc_worker_start(const char* auth_token, uint16_t bind_port,
                                      uint16_t* out_port, helix_rpc_worker_t** out) {
    if (!auth_token || !auth_token[0] || !out) return HELIX_ERR_INVALID;
    *out = NULL;
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return HELIX_ERR_IO;
    int opt = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(bind_port);
    if (bind(fd, (struct sockaddr*)&addr, sizeof(addr)) != 0 || listen(fd, 8) != 0) {
        close(fd); return HELIX_ERR_IO;
    }
    socklen_t alen = sizeof(addr);
    if (getsockname(fd, (struct sockaddr*)&addr, &alen) != 0) { close(fd); return HELIX_ERR_IO; }
    if (out_port) *out_port = ntohs(addr.sin_port);

    helix_rpc_worker_t* w = (helix_rpc_worker_t*)calloc(1, sizeof(*w));
    if (!w) { close(fd); return HELIX_ERR_NOMEM; }
    w->listen_fd = fd;
    atomic_init(&w->stop, 0);
    atomic_init(&w->reqs, 0);
    snprintf(w->token, sizeof(w->token), "%s", auth_token);
    if (pthread_create(&w->thr, NULL, worker_loop, w) != 0) {
        close(fd); free(w); return HELIX_ERR_IO;
    }
    *out = w;
    return HELIX_OK;
}

void helix_rpc_worker_stop(helix_rpc_worker_t* w) {
    if (!w) return;
    atomic_store(&w->stop, 1);
    pthread_join(w->thr, NULL);
    close(w->listen_fd);
    memset(w->token, 0, sizeof(w->token));
    free(w);
}

uint64_t helix_rpc_worker_reqs(const helix_rpc_worker_t* w) { return w ? atomic_load(&w->reqs) : 0; }

static helix_status_t rpc_call(const char* host, uint16_t port, const char* tok,
                               uint32_t op, const void* payload, uint32_t plen,
                               void* out_buf, uint32_t out_cap, uint32_t* out_len) {
    if (!host || !tok) return HELIX_ERR_INVALID;
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return HELIX_ERR_IO;
    struct timeval tv = { .tv_sec = 2, .tv_usec = 0 };
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    if (inet_pton(AF_INET, host, &addr.sin_addr) != 1 ||
        connect(fd, (struct sockaddr*)&addr, sizeof(addr)) != 0) {
        close(fd); return HELIX_ERR_IO;
    }
    uint32_t alen = (uint32_t)strlen(tok);
    rpc_hdr_t h = { HELIX_RPC_MAGIC, op, plen, alen };
    if (!write_all(fd, &h, sizeof(h)) ||
        (alen && !write_all(fd, tok, alen)) ||
        (plen && !write_all(fd, payload, plen))) {
        close(fd); return HELIX_ERR_IO;
    }
    uint32_t resp[2] = { HELIX_RPC_STATUS_ERR, 0 };
    if (!read_all(fd, resp, sizeof(resp))) { close(fd); return HELIX_ERR_IO; }
    if (resp[0] == HELIX_RPC_STATUS_AUTH) { close(fd); return HELIX_ERR_INVALID; }
    if (resp[0] != HELIX_RPC_STATUS_OK || resp[1] > out_cap) { close(fd); return HELIX_ERR_IO; }
    if (resp[1] > 0 && out_buf && !read_all(fd, out_buf, resp[1])) { close(fd); return HELIX_ERR_IO; }
    if (out_len) *out_len = resp[1];
    close(fd);
    return HELIX_OK;
}

helix_status_t helix_rpc_ping(const char* host, uint16_t port, const char* tok) {
    return rpc_call(host, port, tok, HELIX_RPC_PING, NULL, 0, NULL, 0, NULL);
}

helix_status_t helix_rpc_shutdown(const char* host, uint16_t port, const char* tok) {
    return rpc_call(host, port, tok, HELIX_RPC_SHUTDOWN, NULL, 0, NULL, 0, NULL);
}

helix_status_t helix_rpc_matvec_f32(const char* host, uint16_t port, const char* tok,
                                    const float* W, const float* x, float* y,
                                    uint32_t rows, uint32_t cols) {
    if (!W || !x || !y || rows == 0 || cols == 0) return HELIX_ERR_INVALID;
    uint64_t plen64 = 8ULL + ((uint64_t)rows * cols + cols) * 4ULL;
    if (plen64 > HELIX_RPC_MAX_PAYLOAD) return HELIX_ERR_OVERFLOW;
    uint8_t* p = (uint8_t*)malloc((size_t)plen64);
    if (!p) return HELIX_ERR_NOMEM;
    memcpy(p, &rows, 4);
    memcpy(p + 4, &cols, 4);
    memcpy(p + 8, W, (size_t)rows * cols * 4u);
    memcpy(p + 8 + (size_t)rows * cols * 4u, x, (size_t)cols * 4u);
    uint32_t got = 0;
    helix_status_t st = rpc_call(host, port, tok, HELIX_RPC_MATVEC_F32, p, (uint32_t)plen64,
                                 y, rows * 4u, &got);
    free(p);
    return (st == HELIX_OK && got == rows * 4u) ? HELIX_OK : (st == HELIX_OK ? HELIX_ERR_IO : st);
}
