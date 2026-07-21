#include "bdna.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

void naive_attention(const float* q, const float* k, const float* v, float* out, int num_queries, int seq_len, int head_dim) {
    float scale = 1.0f / sqrtf((float)head_dim);
    for (int i = 0; i < num_queries; i++) {
        float* scores = (float*)malloc(seq_len * sizeof(float));
        float max_s = -1e9f;
        for (int j = 0; j < seq_len; j++) {
            float dot = 0.0f;
            for (int d = 0; d < head_dim; d++) {
                dot += q[i * head_dim + d] * k[j * head_dim + d];
            }
            scores[j] = dot * scale;
            if (scores[j] > max_s) max_s = scores[j];
        }
        float sum_exp = 0.0f;
        for (int j = 0; j < seq_len; j++) {
            scores[j] = expf(scores[j] - max_s);
            sum_exp += scores[j];
        }
        float inv = 1.0f / sum_exp;
        
        for (int d = 0; d < head_dim; d++) out[i * head_dim + d] = 0.0f;
        
        for (int j = 0; j < seq_len; j++) {
            float prob = scores[j] * inv;
            for (int d = 0; d < head_dim; d++) {
                out[i * head_dim + d] += prob * v[j * head_dim + d];
            }
        }
        free(scores);
    }
}

int main() {
    printf("==================================================\n");
    printf(" BDNA MULTI-HEAD LATENT ATTENTION (Phase 37)\n");
    printf("==================================================\n\n");
    
    int num_queries = 2;
    int seq_len = 1024;
    int head_dim = 128;
    int latent_dim = 32; // Compression ratio of 128 / 32 = 4x
    
    // Memory allocation
    float* q = (float*)malloc(num_queries * head_dim * sizeof(float));
    float* c_kv = (float*)malloc(seq_len * latent_dim * sizeof(float));
    float* w_uk = (float*)malloc(latent_dim * head_dim * sizeof(float));
    float* w_uv = (float*)malloc(latent_dim * head_dim * sizeof(float));
    
    // Random initialization
    for (int i=0; i<num_queries*head_dim; i++) q[i] = (float)rand()/RAND_MAX;
    for (int i=0; i<seq_len*latent_dim; i++) c_kv[i] = (float)rand()/RAND_MAX;
    for (int i=0; i<latent_dim*head_dim; i++) {
        w_uk[i] = (float)rand()/RAND_MAX;
        w_uv[i] = (float)rand()/RAND_MAX;
    }
    
    // 1. Explicit Decompression (The Slow, Memory-Heavy Way)
    // K = c_kv @ W_uk
    // V = c_kv @ W_uv
    float* k_explicit = (float*)malloc(seq_len * head_dim * sizeof(float));
    float* v_explicit = (float*)malloc(seq_len * head_dim * sizeof(float));
    
    for (int j=0; j<seq_len; j++) {
        for (int d=0; d<head_dim; d++) {
            float sum_k = 0.0f, sum_v = 0.0f;
            for (int l=0; l<latent_dim; l++) {
                sum_k += c_kv[j * latent_dim + l] * w_uk[l * head_dim + d];
                sum_v += c_kv[j * latent_dim + l] * w_uv[l * head_dim + d];
            }
            k_explicit[j * head_dim + d] = sum_k;
            v_explicit[j * head_dim + d] = sum_v;
        }
    }
    
    float* out_explicit = (float*)malloc(num_queries * head_dim * sizeof(float));
    naive_attention(q, k_explicit, v_explicit, out_explicit, num_queries, seq_len, head_dim);
    
    // 2. MLA Engine (The Fast, Memory-Efficient DeepSeek Way)
    float* out_mla = (float*)malloc(num_queries * head_dim * sizeof(float));
    bdna_mla_decode_f32(q, c_kv, w_uk, w_uv, out_mla, num_queries, seq_len, head_dim, latent_dim);
    
    // Verification
    float max_err = 0.0f;
    for (int i=0; i<num_queries*head_dim; i++) {
        float err = fabsf(out_explicit[i] - out_mla[i]);
        if (err > max_err) max_err = err;
    }
    
    printf("MLA Compression Ratio: %dX smaller KV-Cache footprint\n", head_dim / latent_dim);
    printf("Maximum Mathematical Drift: %e\n", max_err);
    if (max_err < 1e-4) {
        printf("\n[SUCCESS] MLA Engine calculated the exact Multi-Head Attention without EVER decompressing K or V!\n");
    } else {
        printf("\n[ERROR] Mathematical Divergence in MLA.\n");
    }
    
    free(q); free(c_kv); free(w_uk); free(w_uv);
    free(k_explicit); free(v_explicit); free(out_explicit); free(out_mla);
    return 0;
}
