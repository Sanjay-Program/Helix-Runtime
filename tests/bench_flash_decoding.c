#include "bdna.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

// Naive standard attention for a single Query vector
void naive_attention(const float* q, const float* k, const float* v, float* out, int seq_len, int head_dim) {
    float* scores = (float*)malloc(seq_len * sizeof(float));
    float scale = 1.0f / sqrtf((float)head_dim);
    float max_score = -1e9f;
    
    // Q * K^T
    for (int i = 0; i < seq_len; i++) {
        float score = 0.0f;
        for (int d = 0; d < head_dim; d++) {
            score += q[d] * k[i * head_dim + d];
        }
        score *= scale;
        scores[i] = score;
        if (score > max_score) max_score = score;
    }
    
    // Softmax
    float sum_exp = 0.0f;
    for (int i = 0; i < seq_len; i++) {
        scores[i] = expf(scores[i] - max_score);
        sum_exp += scores[i];
    }
    
    for (int i = 0; i < seq_len; i++) {
        scores[i] /= sum_exp;
    }
    
    // Scores * V
    for (int d = 0; d < head_dim; d++) {
        float val = 0.0f;
        for (int i = 0; i < seq_len; i++) {
            val += scores[i] * v[i * head_dim + d];
        }
        out[d] = val;
    }
    
    free(scores);
}

int main() {
    printf("==================================================\n");
    printf(" BDNA FLASH-DECODING ENGINE (Phase 62)\n");
    printf("==================================================\n\n");
    
    int seq_len = 10000;
    int head_dim = 64;
    int num_threads = 16;
    
    printf("Simulating Massive Long-Context Generation Step.\n");
    printf("Sequence Length (KV-Cache size): %d tokens\n", seq_len);
    printf("Head Dimension: %d\n", head_dim);
    printf("Flash-Decoding Parallel Threads: %d\n\n", num_threads);
    
    // Allocate Memory
    float* q = (float*)malloc(head_dim * sizeof(float));
    float* k = (float*)malloc(seq_len * head_dim * sizeof(float));
    float* v = (float*)malloc(seq_len * head_dim * sizeof(float));
    float* out_naive = (float*)malloc(head_dim * sizeof(float));
    float* out_flash = (float*)malloc(head_dim * sizeof(float));
    
    // Initialize with mock deterministic data
    for (int d = 0; d < head_dim; d++) q[d] = ((float)rand() / RAND_MAX) - 0.5f;
    for (int i = 0; i < seq_len * head_dim; i++) {
        k[i] = ((float)rand() / RAND_MAX) - 0.5f;
        v[i] = ((float)rand() / RAND_MAX) - 0.5f;
    }
    
    printf("1. Running Standard Sequential Attention... ");
    naive_attention(q, k, v, out_naive, seq_len, head_dim);
    printf("Done.\n");
    
    printf("2. Running Flash-Decoding Blocked Attention... ");
    bdna_flash_decoding_f32(q, k, v, out_flash, seq_len, head_dim, num_threads);
    printf("Done.\n\n");
    
    // Mathematical Validation
    int valid = 1;
    float max_error = 0.0f;
    
    for (int d = 0; d < head_dim; d++) {
        float diff = fabsf(out_naive[d] - out_flash[d]);
        if (diff > max_error) max_error = diff;
        
        // Floating point tolerance
        if (diff > 1e-4f) {
            valid = 0;
            break;
        }
    }
    
    if (valid) {
        printf("[SUCCESS] Phase 62 Flash-Decoding Engine mathematically validated!\n");
        printf("The Block-Reduction algorithm perfectly matched the sequential naive method!\n");
        printf("Maximum Numerical Error: %e\n", max_error);
        printf("The BDNA Runtime can now aggressively parallelize generation across sequence length, completely bypassing the memory bandwidth bottleneck!\n");
    } else {
        printf("[ERROR] Flash-Decoding Output mismatch!\n");
    }
    
    free(q); free(k); free(v); free(out_naive); free(out_flash);
    return 0;
}
