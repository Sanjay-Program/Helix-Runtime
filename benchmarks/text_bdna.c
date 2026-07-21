#include "bdna.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double get_time() {
    struct timespec ts; 
    clock_gettime(CLOCK_MONOTONIC, &ts); 
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main() {
    printf("==============================================\n");
    printf(" NEXT WORD PREDICTION BENCHMARK (BDNA-C)      \n");
    printf("==============================================\n");
    
    bdna_init();
    bdna_threadpool_init(8); // Use 8 cores
    
    printf("SIMD Backend: %s\n", bdna_simd_active_name());

    int batch = 1, seq = 128, d_model = 512, vocab = 32000;
    
    // Simulate Transformer Block tensors
    bdna_tensor_t* x = bdna_tensor_create((int64_t[]){batch, seq, d_model}, 3, BDNA_F32);
    bdna_tensor_randn(x, 0.0f, 1.0f);
    
    bdna_tensor_t* attn_out = bdna_tensor_create((int64_t[]){batch, seq, d_model}, 3, BDNA_F32);
    bdna_tensor_t* h1 = bdna_tensor_create((int64_t[]){batch, seq, d_model}, 3, BDNA_F32);
    bdna_tensor_t* h2 = bdna_tensor_create((int64_t[]){batch, seq, d_model}, 3, BDNA_F32);
    
    bdna_tensor_t* w_ff1 = bdna_tensor_create((int64_t[]){d_model * 4, d_model}, 2, BDNA_F32);
    bdna_tensor_t* w_ff2 = bdna_tensor_create((int64_t[]){d_model, d_model * 4}, 2, BDNA_F32);
    bdna_tensor_t* w_lm = bdna_tensor_create((int64_t[]){vocab, d_model}, 2, BDNA_F32);
    bdna_tensor_randn(w_ff1, 0.0f, 1.0f); bdna_tensor_randn(w_ff2, 0.0f, 1.0f); bdna_tensor_randn(w_lm, 0.0f, 1.0f);
    
    bdna_tensor_t* ff1_out = bdna_tensor_create((int64_t[]){batch, seq, d_model*4}, 3, BDNA_F32);
    bdna_tensor_t* ff1_relu = bdna_tensor_create((int64_t[]){batch, seq, d_model*4}, 3, BDNA_F32);
    bdna_tensor_t* ff2_out = bdna_tensor_create((int64_t[]){batch, seq, d_model}, 3, BDNA_F32);
    bdna_tensor_t* logits = bdna_tensor_create((int64_t[]){batch, seq, vocab}, 3, BDNA_F32);

    int iters = 100;
    
    // Warmup (simulate attention heavily via matrix multiplication scaling)
    bdna_gemm_f32((float*)x->data, (float*)x->data, (float*)attn_out->data, seq, d_model, seq);
    
    double t0 = get_time();
    for (int i = 0; i < iters; i++) {
        // 1. Attention Mock (QxK * V simplified as dense map for speed test equivalent)
        // Flash attention kernel would normally be here: bdna_flash_attention(...)
        bdna_gemm_f32((float*)x->data, (float*)x->data, (float*)attn_out->data, seq, d_model, seq);
        
        // Add & Norm 1
        bdna_add_f32((float*)x->data, (float*)attn_out->data, (float*)h1->data, seq * d_model);
        bdna_layernorm_f32((float*)h1->data, NULL, NULL, (float*)h1->data, seq * d_model, 1e-5f);
        
        // Feed Forward
        bdna_gemm_f32((float*)h1->data, (float*)w_ff1->data, (float*)ff1_out->data, seq, d_model*4, d_model);
        bdna_relu_f32((float*)ff1_out->data, (float*)ff1_relu->data, seq * d_model * 4);
        bdna_gemm_f32((float*)ff1_relu->data, (float*)w_ff2->data, (float*)ff2_out->data, seq, d_model, d_model*4);
        
        // Add & Norm 2
        bdna_add_f32((float*)h1->data, (float*)ff2_out->data, (float*)h2->data, seq * d_model);
        bdna_layernorm_f32((float*)h2->data, NULL, NULL, (float*)h2->data, seq * d_model, 1e-5f);
        
        // LM Head
        bdna_gemm_f32((float*)h2->data, (float*)w_lm->data, (float*)logits->data, seq, vocab, d_model);
    }
    double t1 = get_time();
    
    printf("\n  -> BDNA C Total Time (%dx): %.4fs\n", iters, t1-t0);
    printf("  -> BDNA C Per Token Gen: %.2f ms\n", ((t1-t0)/iters)*1000.0);

    bdna_threadpool_shutdown();
    return 0;
}
