#define _POSIX_C_SOURCE 200112L
#include "bdna.h"
#include <stdlib.h>
#include <pthread.h>
#include <string.h>

// Internal layout to match graph_ir.c so we can iterate values
typedef struct bdna_node {
    int dummy;
} bdna_node_t;

typedef struct bdna_value {
    int id;
    int64_t shape[8]; // BDNA_MAX_DIMS
    int ndim;
    bdna_dtype_t dtype;
    bdna_tensor_t* tensor;  
    bdna_node_t* producer;  
    int ref_count;          
    char name[64]; 
    bool is_constant;       
    bdna_tensor_t* grad;    
} bdna_value_t;

typedef struct bdna_node_impl { int dummy; } bdna_node_impl_t;

typedef struct bdna_graph_impl {
    bdna_allocator_t* arena;
    bdna_node_impl_t* nodes;
    int node_count;
    int node_capacity;
    bdna_value_t* values;
    int value_count;
    int value_capacity;
    bdna_node_impl_t** execution_order;
    int exec_count;
    bool is_built;
} bdna_graph_impl_t;

// Process Group State
struct bdna_dist {
    int world_size;
    pthread_barrier_t barrier;
    
    // We store the pointers to the graphs from each rank
    // so the leader can average them
    bdna_graph_t** worker_graphs;
    pthread_mutex_t lock;
};

bdna_dist_t* bdna_dist_init(int world_size) {
    if (world_size <= 0) return NULL;
    
    bdna_dist_t* dist = (bdna_dist_t*)malloc(sizeof(bdna_dist_t));
    if (!dist) return NULL;
    
    dist->world_size = world_size;
    pthread_barrier_init(&dist->barrier, NULL, world_size);
    pthread_mutex_init(&dist->lock, NULL);
    
    dist->worker_graphs = (bdna_graph_t**)calloc(world_size, sizeof(bdna_graph_t*));
    
    return dist;
}

void bdna_dist_destroy(bdna_dist_t* dist) {
    if (!dist) return;
    pthread_barrier_destroy(&dist->barrier);
    pthread_mutex_destroy(&dist->lock);
    free(dist->worker_graphs);
    free(dist);
}

// Local simulation of Ring-AllReduce. 
// All workers pause here. Rank 0 computes the average and writes it back to all workers.
void bdna_dist_allreduce_graph(bdna_dist_t* dist, bdna_graph_t* g, int rank) {
    if (!dist || !g || rank < 0 || rank >= dist->world_size) return;
    
    // 1. Register graph
    pthread_mutex_lock(&dist->lock);
    dist->worker_graphs[rank] = g;
    pthread_mutex_unlock(&dist->lock);
    
    // 2. Wait for all workers to arrive
    int rc = pthread_barrier_wait(&dist->barrier);
    bool is_leader = (rc == PTHREAD_BARRIER_SERIAL_THREAD);
    
    // 3. Leader performs AllReduce (Averaging gradients)
    if (is_leader) {
        bdna_graph_impl_t* leader_graph = (bdna_graph_impl_t*)dist->worker_graphs[0];
        
        for (int i = 0; i < leader_graph->value_count; i++) {
            bdna_value_t* leader_v = &leader_graph->values[i];
            
            // If this node has a gradient
            if (leader_v && leader_v->grad && leader_v->grad->dtype == BDNA_F32) {
                size_t count = bdna_tensor_nelements(leader_v->grad);
                float* avg_grad = (float*)calloc(count, sizeof(float));
                
                // Sum gradients from all ranks
                for (int r = 0; r < dist->world_size; r++) {
                    bdna_graph_impl_t* worker = (bdna_graph_impl_t*)dist->worker_graphs[r];
                    bdna_value_t* worker_v = &worker->values[i];
                    
                    if (worker_v->grad && worker_v->grad->dtype == BDNA_F32) {
                        float* data = (float*)worker_v->grad->data;
                        for (size_t j = 0; j < count; j++) {
                            avg_grad[j] += data[j];
                        }
                    }
                }
                
                // Divide by world_size and write back to all ranks
                float inv_world_size = 1.0f / dist->world_size;
                for (size_t j = 0; j < count; j++) {
                    avg_grad[j] *= inv_world_size;
                }
                
                for (int r = 0; r < dist->world_size; r++) {
                    bdna_graph_impl_t* worker = (bdna_graph_impl_t*)dist->worker_graphs[r];
                    bdna_value_t* worker_v = &worker->values[i];
                    
                    if (worker_v->grad && worker_v->grad->dtype == BDNA_F32) {
                        float* data = (float*)worker_v->grad->data;
                        memcpy(data, avg_grad, count * sizeof(float));
                    }
                }
                free(avg_grad);
            }
        }
    }
    
    // 4. Wait for leader to finish the AllReduce operation
    pthread_barrier_wait(&dist->barrier);
}

/* ==========================================================================
 * PHASE 30: TCP Ring All-Reduce Distributed OS
 * ========================================================================== */
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <unistd.h>
#include <stdio.h>
#include <errno.h>
#include <time.h>
#include <math.h>

struct bdna_dist_tcp {
    int rank;
    int world_size;
    int send_fd; // Socket connected to (rank + 1) % world_size
    int recv_fd; // Socket accepted from (rank - 1 + world_size) % world_size
};

// Helper: send exactly n bytes
static void send_exact(int fd, const void* buf, size_t n) {
    size_t sent = 0;
    const char* ptr = (const char*)buf;
    while (sent < n) {
        ssize_t res = send(fd, ptr + sent, n - sent, 0);
        if (res <= 0) { perror("send failed"); exit(1); }
        sent += res;
    }
}

// Helper: recv exactly n bytes
static void recv_exact(int fd, void* buf, size_t n) {
    size_t received = 0;
    char* ptr = (char*)buf;
    while (received < n) {
        ssize_t res = recv(fd, ptr + received, n - received, 0);
        if (res <= 0) { perror("recv failed"); exit(1); }
        received += res;
    }
}

// Master builds topology and distributes it
bdna_dist_tcp_t* bdna_dist_init_tcp(int rank, int world_size, const char* master_ip, int master_port) {
    if (world_size <= 1) return NULL;
    
    bdna_dist_tcp_t* dist = (bdna_dist_tcp_t*)malloc(sizeof(bdna_dist_tcp_t));
    dist->rank = rank;
    dist->world_size = world_size;
    dist->send_fd = -1;
    dist->recv_fd = -1;
    
    // 1. Create a server socket for THIS node to accept its left neighbor
    int listen_fd = socket(AF_INET, SOCK_STREAM, 0);
    int opt = 1;
    setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    
    struct sockaddr_in serv_addr;
    memset(&serv_addr, 0, sizeof(serv_addr));
    serv_addr.sin_family = AF_INET;
    serv_addr.sin_addr.s_addr = INADDR_ANY;
    // Master binds to master_port, workers bind to master_port + rank (for local tests)
    serv_addr.sin_port = htons(master_port + rank);
    
    if (bind(listen_fd, (struct sockaddr*)&serv_addr, sizeof(serv_addr)) < 0) {
        perror("bind failed"); exit(1);
    }
    listen(listen_fd, 5);
    
    // Wait briefly to ensure all nodes are listening
    struct timespec ts = {0, 100000000L * rank}; // 100ms * rank
    nanosleep(&ts, NULL);
    
    // 2. Connect to right neighbor: (rank + 1) % world_size
    int right_rank = (rank + 1) % world_size;
    int send_fd = socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in right_addr;
    memset(&right_addr, 0, sizeof(right_addr));
    right_addr.sin_family = AF_INET;
    right_addr.sin_port = htons(master_port + right_rank);
    inet_pton(AF_INET, master_ip, &right_addr.sin_addr); // Assume all on same IP for this OS test
    
    // Retry connection until right neighbor is up
    struct timespec ts_retry = {0, 10000000L}; // 10ms
    while (connect(send_fd, (struct sockaddr*)&right_addr, sizeof(right_addr)) < 0) {
        nanosleep(&ts_retry, NULL);
    }
    dist->send_fd = send_fd;
    
    // 3. Accept connection from left neighbor
    struct sockaddr_in left_addr;
    socklen_t addrlen = sizeof(left_addr);
    dist->recv_fd = accept(listen_fd, (struct sockaddr*)&left_addr, &addrlen);
    if (dist->recv_fd < 0) {
        perror("accept failed"); exit(1);
    }
    
    close(listen_fd);
    
    // Synchronization barrier (Token pass around the ring)
    char token = 1;
    if (rank == 0) {
        send_exact(dist->send_fd, &token, 1);
        recv_exact(dist->recv_fd, &token, 1);
    } else {
        recv_exact(dist->recv_fd, &token, 1);
        send_exact(dist->send_fd, &token, 1);
    }
    
    return dist;
}

void bdna_dist_destroy_tcp(bdna_dist_tcp_t* dist) {
    if (!dist) return;
    if (dist->send_fd >= 0) close(dist->send_fd);
    if (dist->recv_fd >= 0) close(dist->recv_fd);
    free(dist);
}

// TCP Ring All-Reduce Algorithm
void bdna_dist_allreduce_tcp(bdna_dist_tcp_t* dist, float* data, size_t count) {
    if (!dist || dist->world_size <= 1) return;
    
    int rank = dist->rank;
    int world = dist->world_size;
    
    // Chunk size. If not perfectly divisible, pad the last chunk (simplified for benchmark)
    size_t chunk_size = count / world; 
    
    float* recv_buf = (float*)malloc(chunk_size * sizeof(float));
    
    // Phase 1: Scatter-Reduce
    for (int step = 0; step < world - 1; step++) {
        // Send chunk: (rank - step) % world
        int send_chunk = (rank - step + world) % world;
        // Recv chunk: (rank - step - 1) % world
        int recv_chunk = (rank - step - 1 + world) % world;
        
        size_t send_offset = send_chunk * chunk_size;
        size_t recv_offset = recv_chunk * chunk_size;
        
        // Ring pass
        send_exact(dist->send_fd, data + send_offset, chunk_size * sizeof(float));
        recv_exact(dist->recv_fd, recv_buf, chunk_size * sizeof(float));
        
        // Sum reduced chunk
        for (size_t i = 0; i < chunk_size; i++) {
            data[recv_offset + i] += recv_buf[i];
        }
    }
    
    // Phase 2: All-Gather
    for (int step = 0; step < world - 1; step++) {
        // Send chunk: (rank - step + 1) % world (the one we just fully reduced)
        int send_chunk = (rank - step + 1 + world) % world;
        // Recv chunk: (rank - step) % world
        int recv_chunk = (rank - step + world) % world;
        
        size_t send_offset = send_chunk * chunk_size;
        size_t recv_offset = recv_chunk * chunk_size;
        
        // Ring pass
        send_exact(dist->send_fd, data + send_offset, chunk_size * sizeof(float));
        recv_exact(dist->recv_fd, recv_buf, chunk_size * sizeof(float));
        
        // Overwrite gathered chunk
        for (size_t i = 0; i < chunk_size; i++) {
            data[recv_offset + i] = recv_buf[i];
        }
    }
    
    free(recv_buf);
}

/* ==========================================================================
 * PHASE 34: DISTRIBUTED RING ATTENTION
 * ========================================================================== */

void bdna_dist_ring_attention_tcp(bdna_dist_tcp_t* dist, const float* q, float* k, float* v, float* out, int num_queries, int seq_len, int head_dim) {
    int world_size = dist->world_size;
    float scale = 1.0f / sqrtf((float)head_dim);
    size_t block_bytes = seq_len * head_dim * sizeof(float);
    
    float* k_recv = (float*)malloc(block_bytes);
    float* v_recv = (float*)malloc(block_bytes);
    
    float* max_scores = (float*)malloc(num_queries * sizeof(float));
    float* sum_exps = (float*)malloc(num_queries * sizeof(float));
    
    for (int i=0; i<num_queries; i++) {
        max_scores[i] = -1e9f;
        sum_exps[i] = 0.0f;
        for (int d=0; d<head_dim; d++) out[i*head_dim + d] = 0.0f;
    }
    
    float* k_curr = k;
    float* v_curr = v;
    
    for (int step = 0; step < world_size; step++) {
        // 1. Compute local block attention
        for (int i = 0; i < num_queries; i++) {
            const float* q_vec = q + i * head_dim;
            
            float* block_scores = (float*)malloc(seq_len * sizeof(float));
            float block_max = -1e9f;
            
            for (int j = 0; j < seq_len; j++) {
                const float* k_vec = k_curr + j * head_dim;
                float dot = 0.0f;
                for (int d = 0; d < head_dim; d++) dot += q_vec[d] * k_vec[d];
                dot *= scale;
                block_scores[j] = dot;
                if (dot > block_max) block_max = dot;
            }
            
            // Online Softmax Merge
            float new_max = max_scores[i] > block_max ? max_scores[i] : block_max;
            float old_scale = expf(max_scores[i] - new_max);
            float block_sum_exp = 0.0f;
            
            for (int j = 0; j < seq_len; j++) {
                block_scores[j] = expf(block_scores[j] - new_max);
                block_sum_exp += block_scores[j];
            }
            
            float* out_vec = out + i * head_dim;
            for (int d = 0; d < head_dim; d++) {
                out_vec[d] *= old_scale;
            }
            
            for (int j = 0; j < seq_len; j++) {
                const float* v_vec = v_curr + j * head_dim;
                float prob = block_scores[j];
                for (int d = 0; d < head_dim; d++) {
                    out_vec[d] += prob * v_vec[d];
                }
            }
            
            max_scores[i] = new_max;
            sum_exps[i] = sum_exps[i] * old_scale + block_sum_exp;
            
            free(block_scores);
        }
        
        // 2. Ring Communication
        if (step < world_size - 1) {
            // In a production system, this uses non-blocking sockets or threads. 
            // We use simple blocking send/recv for the architectural proof.
            send(dist->send_fd, k_curr, block_bytes, 0);
            send(dist->send_fd, v_curr, block_bytes, 0);
            
            size_t k_recvd = 0;
            while (k_recvd < block_bytes) k_recvd += recv(dist->recv_fd, (char*)k_recv + k_recvd, block_bytes - k_recvd, 0);
            
            size_t v_recvd = 0;
            while (v_recvd < block_bytes) v_recvd += recv(dist->recv_fd, (char*)v_recv + v_recvd, block_bytes - v_recvd, 0);
            
            k_curr = k_recv;
            v_curr = v_recv;
        }
    }
    
    // Finalize Softmax
    for (int i = 0; i < num_queries; i++) {
        float inv = 1.0f / sum_exps[i];
        float* out_vec = out + i * head_dim;
        for (int d = 0; d < head_dim; d++) out_vec[d] *= inv;
    }
    
    free(k_recv); free(v_recv);
    free(max_scores); free(sum_exps);
}

/* ==========================================================================
 * PHASE 47: RING ATTENTION ENGINE (DISTRIBUTED CONTEXT CAUSAL MASKING)
 * ========================================================================== */

void bdna_ring_attention_mask_f32(float* mask, int rank, int kv_source_rank, int chunk_size) {
    for (int i = 0; i < chunk_size; i++) {
        for (int j = 0; j < chunk_size; j++) {
            float val = 0.0f;
            
            if (kv_source_rank < rank) {
                // The incoming KV block originated from a machine earlier in the sequence.
                // It is entirely in the past. We can attend to all tokens in it safely.
                val = 0.0f;
            } else if (kv_source_rank > rank) {
                // The incoming KV block originated from a machine later in the sequence.
                // It is entirely in the future. We MUST block attention to prevent causality leaks.
                val = -1e9f;
            } else {
                // The KV block is local to this machine. We apply the standard
                // autoregressive lower-triangular causal mask.
                if (j <= i) {
                    val = 0.0f;
                } else {
                    val = -1e9f;
                }
            }
            
            mask[i * chunk_size + j] = val;
        }
    }
}
