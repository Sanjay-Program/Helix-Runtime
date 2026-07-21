#include "bdna.h"
#include <stddef.h>
#include <stdlib.h>

// Low-Rank Adaptation Linear Layer
bdna_value_t* bdna_graph_lora_linear(bdna_graph_t* g, bdna_value_t* x, bdna_value_t* w_frozen, bdna_value_t* lora_a, bdna_value_t* lora_b, float scaling) {
    if (!g || !x || !w_frozen) return NULL;
    (void)scaling;
    
    // y = x @ w_frozen + (x @ lora_a) @ lora_b * scaling
    bdna_value_t* base = bdna_graph_linear(g, x, w_frozen, NULL);
    
    if (lora_a && lora_b) {
        bdna_value_t* xa = bdna_graph_linear(g, x, lora_a, NULL);
        bdna_value_t* xab = bdna_graph_linear(g, xa, lora_b, NULL);
        return bdna_graph_add(g, base, xab);
    }
    
    return base;
}

/* Phase 28: Online LoRA Updater (Continual Learning) */
void bdna_lora_online_update_f32(const float* x, const float* dy, float* lora_a, float* lora_b, 
                                 int in_f, int rank, int out_f, float lr) {
    // Assuming batch=1 for streaming updates
    
    // 1. Calculate intermediate activation: XA = lora_a * X (rank x 1)
    float* xa = (float*)malloc(rank * sizeof(float));
    for (int r = 0; r < rank; r++) {
        float sum = 0.0f;
        for (int i = 0; i < in_f; i++) {
            sum += lora_a[r * in_f + i] * x[i];
        }
        xa[r] = sum;
    }
    
    // 2. Update B: lora_b is [out_f, rank]
    for (int o = 0; o < out_f; o++) {
        for (int r = 0; r < rank; r++) {
            float grad_b = dy[o] * xa[r];
            lora_b[o * rank + r] -= lr * grad_b;
        }
    }
    
    // 3. Calculate intermediate gradient: dYA = lora_b^T * dY (rank x 1)
    float* dya = (float*)malloc(rank * sizeof(float));
    for (int r = 0; r < rank; r++) {
        float sum = 0.0f;
        for (int o = 0; o < out_f; o++) {
            sum += lora_b[o * rank + r] * dy[o];
        }
        dya[r] = sum;
    }
    
    // 4. Update A: lora_a is [rank, in_f]
    for (int r = 0; r < rank; r++) {
        for (int i = 0; i < in_f; i++) {
            float grad_a = dya[r] * x[i];
            lora_a[r * in_f + i] -= lr * grad_a;
        }
    }
    
    free(xa);
    free(dya);
}

/* ==========================================================================
 * PHASE 39: QUANTIZED LORA (Q-LORA) BACKPROPAGATION ENGINE
 * ========================================================================== */

void bdna_qlora_backward_f32(const float* x, const float* dy, const float* a, const float* b, 
                             float* grad_a, float* grad_b, 
                             int batch_size, int in_features, int out_features, int rank, float scaling) {
    
    // Initialize gradients to 0
    for (int i = 0; i < rank * in_features; i++) grad_a[i] = 0.0f;
    for (int i = 0; i < out_features * rank; i++) grad_b[i] = 0.0f;
    
    float* xa = (float*)malloc(rank * sizeof(float));
    float* dya = (float*)malloc(rank * sizeof(float));
    
    // Accumulate gradients over the batch
    for (int b_idx = 0; b_idx < batch_size; b_idx++) {
        const float* x_i = x + b_idx * in_features;
        const float* dy_i = dy + b_idx * out_features;
        
        // 1. Calculate intermediate activation: XA = A * x_i
        // A is shape [rank, in_features]
        for (int r = 0; r < rank; r++) {
            float sum = 0.0f;
            for (int i = 0; i < in_features; i++) {
                sum += a[r * in_features + i] * x_i[i];
            }
            xa[r] = sum;
        }
        
        // 2. Accumulate grad_B
        // B is shape [out_features, rank]
        // dB = scaling * dy_i * XA^T
        for (int o = 0; o < out_features; o++) {
            for (int r = 0; r < rank; r++) {
                grad_b[o * rank + r] += scaling * dy_i[o] * xa[r];
            }
        }
        
        // 3. Calculate intermediate gradient: dYA = B^T * dy_i
        for (int r = 0; r < rank; r++) {
            float sum = 0.0f;
            for (int o = 0; o < out_features; o++) {
                sum += b[o * rank + r] * dy_i[o];
            }
            dya[r] = sum;
        }
        
        // 4. Accumulate grad_A
        // A is shape [rank, in_features]
        // dA = scaling * dYA * x_i^T
        for (int r = 0; r < rank; r++) {
            for (int i = 0; i < in_features; i++) {
                grad_a[r * in_features + i] += scaling * dya[r] * x_i[i];
            }
        }
    }
    
    free(xa);
    free(dya);
}
