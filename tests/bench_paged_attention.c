#include "bdna.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

void naive_attention(const float* q, const float* k, const float* v, float* out, 
                     int num_queries, int seq_len, int head_dim) {
    float scale = 1.0f / sqrtf((float)head_dim);
    float* scores = (float*)malloc(seq_len * sizeof(float));
    
    for (int i = 0; i < num_queries; i++) {
        const float* q_vec = q + i * head_dim;
        float max_s = -1e9f;
        
        for (int j = 0; j < seq_len; j++) {
            const float* k_vec = k + j * head_dim;
            float dot = 0.0f;
            for (int d = 0; d < head_dim; d++) dot += q_vec[d] * k_vec[d];
            dot *= scale;
            scores[j] = dot;
            if (dot > max_s) max_s = dot;
        }
        
        float sum_exp = 0.0f;
        for (int j = 0; j < seq_len; j++) {
            scores[j] = expf(scores[j] - max_s);
            sum_exp += scores[j];
        }
        float inv = 1.0f / sum_exp;
        
        float* out_vec = out + i * head_dim;
        for (int d = 0; d < head_dim; d++) out_vec[d] = 0.0f;
        
        for (int j = 0; j < seq_len; j++) {
            float prob = scores[j] * inv;
            const float* v_vec = v + j * head_dim;
            for (int d = 0; d < head_dim; d++) out_vec[d] += prob * v_vec[d];
        }
    }
    free(scores);
}

int main() {
    printf("==================================================\n");
    printf(" BDNA PAGED ATTENTION BENCHMARK (Phase 32)\n");
    printf("==================================================\n\n");
    
    int num_queries = 2;
    int head_dim = 64;
    int block_size = 16;
    int num_blocks = 4; // Total sequence length = 64
    int seq_len = num_blocks * block_size;
    
    // 1. Allocate Contiguous Tensors for Baseline
    float* q = (float*)malloc(num_queries * head_dim * sizeof(float));
    float* k_contig = (float*)malloc(seq_len * head_dim * sizeof(float));
    float* v_contig = (float*)malloc(seq_len * head_dim * sizeof(float));
    float* out_contig = (float*)malloc(num_queries * head_dim * sizeof(float));
    
    for (int i = 0; i < num_queries * head_dim; i++) q[i] = (float)rand() / RAND_MAX;
    for (int i = 0; i < seq_len * head_dim; i++) {
        k_contig[i] = (float)rand() / RAND_MAX;
        v_contig[i] = (float)rand() / RAND_MAX;
    }
    
    // 2. Initialize Paged Virtual Memory Pool (size 10 blocks)
    bdna_kv_page_pool_t* pool = bdna_kv_pool_create(10, block_size * head_dim);
    
    // Allocate fragmented block table
    int block_table[4];
    
    // Allocate block 0, then intentionally fragment memory by allocating garbage block
    block_table[0] = bdna_kv_pool_alloc_block(pool);
    int garbage1 = bdna_kv_pool_alloc_block(pool);
    block_table[1] = bdna_kv_pool_alloc_block(pool);
    int garbage2 = bdna_kv_pool_alloc_block(pool);
    block_table[2] = bdna_kv_pool_alloc_block(pool);
    int garbage3 = bdna_kv_pool_alloc_block(pool);
    block_table[3] = bdna_kv_pool_alloc_block(pool);
    
    printf("Virtual Memory Block Table mapping:\n");
    for (int i=0; i<4; i++) {
        printf("  Logical Block %d -> Physical Page %d\n", i, block_table[i]);
    }
    printf("\n");
    
    // Scatter contiguous memory into fragmented physical pages
    for (int b = 0; b < num_blocks; b++) {
        float* p_k = bdna_kv_pool_get_k(pool, block_table[b]);
        float* p_v = bdna_kv_pool_get_v(pool, block_table[b]);
        const float* c_k = k_contig + b * block_size * head_dim;
        const float* c_v = v_contig + b * block_size * head_dim;
        memcpy(p_k, c_k, block_size * head_dim * sizeof(float));
        memcpy(p_v, c_v, block_size * head_dim * sizeof(float));
    }
    
    float* out_paged = (float*)malloc(num_queries * head_dim * sizeof(float));
    
    // 3. Execute Mathematics
    naive_attention(q, k_contig, v_contig, out_contig, num_queries, seq_len, head_dim);
    
    // Get base pointers for paged attention
    float* k_pages = bdna_kv_pool_get_k(pool, 0);
    float* v_pages = bdna_kv_pool_get_v(pool, 0);
    bdna_paged_attention_f32(q, k_pages, v_pages, block_table, out_paged, 
                             num_queries, num_blocks, block_size, head_dim);
                             
    // 4. Verify Equivalence
    float max_err = 0.0f;
    for (int i = 0; i < num_queries * head_dim; i++) {
        float err = fabsf(out_contig[i] - out_paged[i]);
        if (err > max_err) max_err = err;
    }
    
    printf("Maximum Mathematical Drift: %e\n", max_err);
    if (max_err < 1e-4) {
        printf("[SUCCESS] PagedAttention dynamically resolved virtual memory with zero fragmentation loss!\n");
    } else {
        printf("[ERROR] Attention mechanisms diverge.\n");
    }
    
    bdna_kv_pool_destroy(pool);
    free(q); free(k_contig); free(v_contig); free(out_contig); free(out_paged);
    return 0;
}
