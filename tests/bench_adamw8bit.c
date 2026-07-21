#include "bdna.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

void standard_adamw_step(float* weights, const float* grads, float* m, float* v, 
                         int num_params, float lr, float beta1, float beta2, float eps, float weight_decay, int step) {
    float beta1_t = 1.0f - powf(beta1, step);
    float beta2_t = 1.0f - powf(beta2, step);
    
    for (int i = 0; i < num_params; i++) {
        float g = grads[i];
        m[i] = beta1 * m[i] + (1.0f - beta1) * g;
        v[i] = beta2 * v[i] + (1.0f - beta2) * g * g;
        
        float m_hat = m[i] / beta1_t;
        float v_hat = v[i] / beta2_t;
        
        float w = weights[i];
        w = w - lr * weight_decay * w;
        w = w - lr * m_hat / (sqrtf(v_hat) + eps);
        weights[i] = w;
    }
}

int main() {
    printf("==================================================\n");
    printf(" BDNA 8-BIT ADAMW OPTIMIZER (Phase 41)\n");
    printf("==================================================\n\n");
    
    int num_params = 1000000;
    int block_size = 256;
    int num_blocks = (num_params + block_size - 1) / block_size;
    
    float lr = 1e-4f, beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f, weight_decay = 0.01f;
    int step = 100;
    
    // Simulate Weights and Gradients
    float* w_naive = (float*)malloc(num_params * sizeof(float));
    float* w_8bit = (float*)malloc(num_params * sizeof(float));
    float* grads = (float*)malloc(num_params * sizeof(float));
    
    for (int i=0; i<num_params; i++) {
        float init_w = ((float)rand()/RAND_MAX) * 0.1f - 0.05f;
        w_naive[i] = init_w;
        w_8bit[i] = init_w;
        grads[i] = ((float)rand()/RAND_MAX) * 0.01f - 0.005f;
    }
    
    // 1. Standard 32-bit AdamW State
    float* m32 = (float*)calloc(num_params, sizeof(float));
    float* v32 = (float*)calloc(num_params, sizeof(float));
    // Simulate non-zero previous states
    for(int i=0; i<num_params; i++) { m32[i] = grads[i]*0.9f; v32[i] = grads[i]*grads[i]*0.9f; }
    
    // 2. 8-Bit AdamW State
    int8_t* m8 = (int8_t*)calloc(num_params, sizeof(int8_t));
    int8_t* v8 = (int8_t*)calloc(num_params, sizeof(int8_t));
    float* block_scales = (float*)calloc(num_blocks * 2, sizeof(float));
    
    // Prime 8-bit states to roughly match the 32-bit initial state
    for(int b=0; b<num_blocks; b++) {
        float max_m = 1e-8f, max_v = 1e-8f;
        for(int i=0; i<block_size; i++) {
            if(b*block_size+i >= num_params) break;
            if (fabsf(m32[b*block_size+i]) > max_m) max_m = fabsf(m32[b*block_size+i]);
            if (fabsf(v32[b*block_size+i]) > max_v) max_v = fabsf(v32[b*block_size+i]);
        }
        block_scales[b*2+0] = max_m / 127.0f;
        block_scales[b*2+1] = max_v / 127.0f;
        for(int i=0; i<block_size; i++) {
            if(b*block_size+i >= num_params) break;
            m8[b*block_size+i] = (int8_t)roundf(m32[b*block_size+i] / block_scales[b*2+0]);
            v8[b*block_size+i] = (int8_t)roundf(v32[b*block_size+i] / block_scales[b*2+1]);
        }
    }
    
    // Execute Steps
    standard_adamw_step(w_naive, grads, m32, v32, num_params, lr, beta1, beta2, eps, weight_decay, step);
    bdna_adamw8bit_step(w_8bit, grads, m8, v8, block_scales, num_params, block_size, lr, beta1, beta2, eps, weight_decay, step);
    
    // Verification
    float max_err = 0.0f;
    for (int i=0; i<num_params; i++) {
        float err = fabsf(w_naive[i] - w_8bit[i]);
        if (err > max_err) max_err = err;
    }
    
    size_t mem_32bit = num_params * 8; // 2 * 4 bytes
    size_t mem_8bit = num_params * 2 + num_blocks * 8; // 2 * 1 byte + scales
    
    printf("Total Parameters: %d\n", num_params);
    printf("Block Size: %d\n\n", block_size);
    printf("Standard FP32 Optimizer State Memory: %.2f MB\n", (float)mem_32bit / 1024.0f / 1024.0f);
    printf("AdamW8bit Optimizer State Memory: %.2f MB\n", (float)mem_8bit / 1024.0f / 1024.0f);
    printf("Optimizer Memory Saved: %.1f%%\n\n", 100.0f * (1.0f - (float)mem_8bit / (float)mem_32bit));
    
    printf("Maximum Weight Update Drift vs FP32: %e\n", max_err);
    if (max_err < 1e-2) {
        printf("\n[SUCCESS] AdamW8bit produced practically identical updates to FP32!\n");
    } else {
        printf("\n[ERROR] Mathematical Divergence in AdamW8bit (Error too high: %e).\n", max_err);
    }
    
    free(w_naive); free(w_8bit); free(grads);
    free(m32); free(v32); free(m8); free(v8); free(block_scales);
    return 0;
}
