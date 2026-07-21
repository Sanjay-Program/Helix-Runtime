#include "bdna.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

int main() {
    printf("==================================================\n");
    printf(" BDNA GROUPED-QUERY ATTENTION (Phase 43)\n");
    printf("==================================================\n\n");
    
    int batch_size = 1;
    int seq_len = 1024;
    int head_dim = 128;
    int num_q_heads = 32;
    int num_kv_heads = 8;
    int group_size = num_q_heads / num_kv_heads;
    
    size_t q_elements = batch_size * num_q_heads * seq_len * head_dim;
    size_t kv_elements = batch_size * num_kv_heads * seq_len * head_dim;
    
    // Allocate Memory
    float* q = (float*)malloc(q_elements * sizeof(float));
    float* k = (float*)malloc(kv_elements * sizeof(float));
    float* v = (float*)malloc(kv_elements * sizeof(float));
    float* out = (float*)malloc(q_elements * sizeof(float));
    
    // Initialize with random numbers
    for (size_t i = 0; i < q_elements; i++) q[i] = ((float)rand()/RAND_MAX) * 2.0f - 1.0f;
    for (size_t i = 0; i < kv_elements; i++) {
        k[i] = ((float)rand()/RAND_MAX) * 2.0f - 1.0f;
        v[i] = ((float)rand()/RAND_MAX) * 2.0f - 1.0f;
    }
    
    // Execute GQA Kernel
    bdna_gqa_forward_f32(q, k, v, out, batch_size, seq_len, num_q_heads, num_kv_heads, head_dim);
    
    // Verification: Manual check for one specific element (e.g., Head 5 -> KV Head 1)
    int target_q_head = 5;
    int target_kv_head = target_q_head / group_size;
    int t = 0; // First token
    
    float expected_out = 0.0f;
    float* scores = (float*)malloc(seq_len * sizeof(float));
    float max_score = -1e9f;
    float scale = 1.0f / sqrtf((float)head_dim);
    
    for (int src = 0; src < seq_len; src++) {
        float dot = 0.0f;
        for (int d = 0; d < head_dim; d++) {
            float q_val = q[0 * (num_q_heads * seq_len * head_dim) + target_q_head * (seq_len * head_dim) + t * head_dim + d];
            float k_val = k[0 * (num_kv_heads * seq_len * head_dim) + target_kv_head * (seq_len * head_dim) + src * head_dim + d];
            dot += q_val * k_val;
        }
        dot *= scale;
        scores[src] = dot;
        if (dot > max_score) max_score = dot;
    }
    
    float sum_exp = 0.0f;
    for (int src = 0; src < seq_len; src++) {
        scores[src] = expf(scores[src] - max_score);
        sum_exp += scores[src];
    }
    for (int src = 0; src < seq_len; src++) {
        scores[src] /= sum_exp;
    }
    
    for (int src = 0; src < seq_len; src++) {
        float v_val = v[0 * (num_kv_heads * seq_len * head_dim) + target_kv_head * (seq_len * head_dim) + src * head_dim + 0]; // Check first dimension
        expected_out += scores[src] * v_val;
    }
    
    float actual_out = out[0 * (num_q_heads * seq_len * head_dim) + target_q_head * (seq_len * head_dim) + t * head_dim + 0];
    float drift = fabsf(actual_out - expected_out);
    
    size_t mha_kv_size = batch_size * num_q_heads * seq_len * head_dim * sizeof(float) * 2; // K and V
    size_t gqa_kv_size = batch_size * num_kv_heads * seq_len * head_dim * sizeof(float) * 2;
    float savings = 100.0f * (float)(mha_kv_size - gqa_kv_size) / (float)mha_kv_size;
    
    printf("Model Architecture: %d Query Heads, %d KV Heads\n", num_q_heads, num_kv_heads);
    printf("GQA Group Size: %d Query Heads share 1 KV Head\n\n", group_size);
    printf("Standard MHA KV-Cache Memory: %.2f MB\n", (float)mha_kv_size / 1024.0f / 1024.0f);
    printf("Grouped GQA KV-Cache Memory: %.2f MB\n", (float)gqa_kv_size / 1024.0f / 1024.0f);
    printf("KV-Cache Memory Saved: %.1f%%\n\n", savings);
    
    printf("Mathematical Drift (Head %d mapping to KV %d): %e\n", target_q_head, target_kv_head, drift);
    
    if (drift < 1e-4) {
        printf("\n[SUCCESS] Grouped-Query Attention mapped and generated perfectly!\n");
    } else {
        printf("\n[ERROR] Mathematical Divergence in GQA.\n");
    }
    
    free(q); free(k); free(v); free(out); free(scores);
    return 0;
}
