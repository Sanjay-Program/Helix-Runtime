#include "bdna.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

void naive_attention(const float* q, const float* k, const float* v, float* out, int seq_len, int head_dim) {
    float scale_factor = 1.0f / sqrtf((float)head_dim);
    float* attn_scores = (float*)malloc(seq_len * seq_len * sizeof(float));
    
    for (int i = 0; i < seq_len; i++) {
        for (int j = 0; j <= i; j++) {
            float sum = 0.0f;
            for (int d = 0; d < head_dim; d++) {
                sum += q[i * head_dim + d] * k[j * head_dim + d];
            }
            attn_scores[i * seq_len + j] = sum * scale_factor;
        }
        for (int j = i + 1; j < seq_len; j++) {
            attn_scores[i * seq_len + j] = -1e9f;
        }
    }
    
    for (int i = 0; i < seq_len; i++) {
        float max_val = -1e9f;
        for (int j = 0; j <= i; j++) {
            if (attn_scores[i * seq_len + j] > max_val) max_val = attn_scores[i * seq_len + j];
        }
        float sum_exp = 0.0f;
        for (int j = 0; j <= i; j++) {
            float exp_val = expf(attn_scores[i * seq_len + j] - max_val);
            attn_scores[i * seq_len + j] = exp_val;
            sum_exp += exp_val;
        }
        for (int j = 0; j <= i; j++) {
            attn_scores[i * seq_len + j] /= sum_exp;
        }
    }
    
    for (int i = 0; i < seq_len; i++) {
        for (int d = 0; d < head_dim; d++) {
            float sum = 0.0f;
            for (int j = 0; j <= i; j++) {
                sum += attn_scores[i * seq_len + j] * v[j * head_dim + d];
            }
            out[i * head_dim + d] = sum;
        }
    }
    free(attn_scores);
}

int main() {
    printf("==================================================\n");
    printf(" BDNA INT8 KV-CACHE QUANTIZATION (Phase 50)\n");
    printf("==================================================\n\n");
    
    int seq_len = 256;
    int head_dim = 64;
    
    printf("Simulating Context Window Attention.\n");
    printf("Sequence Length: %d, Head Dim: %d\n\n", seq_len, head_dim);
    
    float* q = (float*)malloc(seq_len * head_dim * sizeof(float));
    float* k_fp32 = (float*)malloc(seq_len * head_dim * sizeof(float));
    float* v_fp32 = (float*)malloc(seq_len * head_dim * sizeof(float));
    
    // Generate random values between -1.0 and 1.0
    for (int i = 0; i < seq_len * head_dim; i++) {
        q[i] = ((float)rand() / RAND_MAX) * 2.0f - 1.0f;
        k_fp32[i] = ((float)rand() / RAND_MAX) * 2.0f - 1.0f;
        v_fp32[i] = ((float)rand() / RAND_MAX) * 2.0f - 1.0f;
    }
    
    // 1. FP32 Baseline
    float* out_fp32 = (float*)malloc(seq_len * head_dim * sizeof(float));
    naive_attention(q, k_fp32, v_fp32, out_fp32, seq_len, head_dim);
    
    // 2. INT8 Quantization
    int8_t* k_int8 = (int8_t*)malloc(seq_len * head_dim * sizeof(int8_t));
    int8_t* v_int8 = (int8_t*)malloc(seq_len * head_dim * sizeof(int8_t));
    float* k_scales = (float*)malloc(seq_len * sizeof(float));
    float* k_zps = (float*)malloc(seq_len * sizeof(float));
    float* v_scales = (float*)malloc(seq_len * sizeof(float));
    float* v_zps = (float*)malloc(seq_len * sizeof(float));
    
    printf("Compressing FP32 KV-Cache into INT8 format...\n");
    for (int i = 0; i < seq_len; i++) {
        bdna_kv_cache_quantize_int8(&k_fp32[i * head_dim], &k_int8[i * head_dim], &k_scales[i], &k_zps[i], head_dim);
        bdna_kv_cache_quantize_int8(&v_fp32[i * head_dim], &v_int8[i * head_dim], &v_scales[i], &v_zps[i], head_dim);
    }
    
    float fp32_mem_kb = (float)(seq_len * head_dim * 2 * 4) / 1024.0f;
    float int8_mem_kb = (float)(seq_len * head_dim * 2 * 1 + seq_len * 2 * 4 * 2) / 1024.0f;
    printf("KV-Cache FP32 Memory: %.2f KB\n", fp32_mem_kb);
    printf("KV-Cache INT8 Memory: %.2f KB\n", int8_mem_kb);
    printf("Memory Reduction: %.1f%%\n\n", (1.0f - (int8_mem_kb / fp32_mem_kb)) * 100.0f);
    
    // 3. INT8 Attention (Dequantize on the fly)
    float* out_int8 = (float*)malloc(seq_len * head_dim * sizeof(float));
    printf("Executing INT8 Attention Engine...\n");
    bdna_attention_int8_kv_f32(q, k_int8, v_int8, k_scales, k_zps, v_scales, v_zps, out_int8, seq_len, head_dim);
    
    // 4. Verification
    float max_diff = 0.0f;
    for (int i = 0; i < seq_len * head_dim; i++) {
        float diff = fabsf(out_fp32[i] - out_int8[i]);
        if (diff > max_diff) max_diff = diff;
    }
    
    printf("Maximum Output Drift vs FP32: %f\n", max_diff);
    
    if (max_diff < 0.05f) { // Quantization drift is expected, but should be small
        printf("\n[SUCCESS] Phase 50 INT8 KV-Cache Quantization validated!\n");
        printf("Context Window Memory footprint successfully slashed by ~75%% with negligible drift!\n");
    } else {
        printf("\n[ERROR] Mathematical divergence too high: %f\n", max_diff);
    }
    
    free(q); free(k_fp32); free(v_fp32); free(out_fp32);
    free(k_int8); free(v_int8); free(k_scales); free(k_zps); free(v_scales); free(v_zps); free(out_int8);
    return 0;
}
