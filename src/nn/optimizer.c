/*
 * BDNA Neural Network Optimizers
 */
#include "bdna.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

struct bdna_optimizer {
    bdna_optim_type_t type;
    bdna_tensor_t** params;
    int num_params;
    
    /* Hyperparameters */
    float lr;
    float momentum; // For SGD
    float beta1;    // For Adam
    float beta2;
    float eps;
    int step_count;
    
    /* State */
    float** m; // Momentum or 1st moment
    float** v; // 2nd moment (Adam)
};

bdna_optimizer_t* bdna_optim_create_sgd(bdna_allocator_t* arena, bdna_tensor_t** params, int num_params, float lr, float momentum) {
    (void)arena;
    bdna_optimizer_t* opt = (bdna_optimizer_t*)malloc(sizeof(bdna_optimizer_t));
    if (!opt) return NULL;
    opt->type = BDNA_OPTIM_SGD;
    opt->params = (bdna_tensor_t**)malloc(num_params * sizeof(bdna_tensor_t*));
    memcpy(opt->params, params, num_params * sizeof(bdna_tensor_t*));
    opt->num_params = num_params;
    opt->lr = lr;
    opt->momentum = momentum;
    
    opt->m = (float**)malloc(num_params * sizeof(float*));
    opt->v = NULL;
    for (int i = 0; i < num_params; i++) {
        size_t nbytes = bdna_tensor_nbytes(params[i]);
        opt->m[i] = (float*)calloc(1, nbytes);
    }
    return opt;
}

bdna_optimizer_t* bdna_optim_create_adam(bdna_allocator_t* arena, bdna_tensor_t** params, int num_params, float lr, float beta1, float beta2, float eps) {
    (void)arena;
    bdna_optimizer_t* opt = (bdna_optimizer_t*)malloc(sizeof(bdna_optimizer_t));
    if (!opt) return NULL;
    opt->type = BDNA_OPTIM_ADAM;
    opt->params = (bdna_tensor_t**)malloc(num_params * sizeof(bdna_tensor_t*));
    memcpy(opt->params, params, num_params * sizeof(bdna_tensor_t*));
    opt->num_params = num_params;
    opt->lr = lr;
    opt->beta1 = beta1;
    opt->beta2 = beta2;
    opt->eps = eps;
    opt->step_count = 0;
    
    opt->m = (float**)malloc(num_params * sizeof(float*));
    opt->v = (float**)malloc(num_params * sizeof(float*));
    for (int i = 0; i < num_params; i++) {
        size_t nbytes = bdna_tensor_nbytes(params[i]);
        opt->m[i] = (float*)calloc(1, nbytes);
        opt->v[i] = (float*)calloc(1, nbytes);
    }
    return opt;
}

void bdna_optim_destroy(bdna_optimizer_t* optim) {
    if (!optim) return;
    for (int i = 0; i < optim->num_params; i++) {
        if (optim->m) free(optim->m[i]);
        if (optim->v) free(optim->v[i]);
    }
    free(optim->m);
    free(optim->v);
    free(optim->params);
    free(optim);
}

void bdna_optim_step(bdna_optimizer_t* opt, bdna_graph_t* g) {
    if (!opt) return;
    opt->step_count++;
    
    for (int i = 0; i < opt->num_params; i++) {
        bdna_tensor_t* p = opt->params[i];
        
        // Find the graph value that holds this tensor
        bdna_value_t* v = bdna_graph_find_value_by_tensor(g, p);
        if (!v) continue;
        
        bdna_tensor_t* grad = bdna_graph_get_grad(g, v);
        if (!grad) continue;
        
        float* p_data = (float*)p->data;
        float* g_data = (float*)grad->data;
        size_t elems = bdna_tensor_nelements(p);
        
        if (opt->type == BDNA_OPTIM_SGD) {
            float* m_data = opt->m[i];
            for (size_t j = 0; j < elems; j++) {
                m_data[j] = opt->momentum * m_data[j] + g_data[j];
                p_data[j] -= opt->lr * m_data[j];
            }
        } else if (opt->type == BDNA_OPTIM_ADAM) {
            float* m_data = opt->m[i];
            float* v_data = opt->v[i];
            
            float beta1 = opt->beta1, beta2 = opt->beta2;
            float beta1_t = 1.0f - powf(beta1, opt->step_count);
            float beta2_t = 1.0f - powf(beta2, opt->step_count);
            
            for (size_t j = 0; j < elems; j++) {
                float grad_j = g_data[j];
                m_data[j] = beta1 * m_data[j] + (1.0f - beta1) * grad_j;
                v_data[j] = beta2 * v_data[j] + (1.0f - beta2) * grad_j * grad_j;
                
                float m_hat = m_data[j] / beta1_t;
                float v_hat = v_data[j] / beta2_t;
                
                p_data[j] -= opt->lr * m_hat / (sqrtf(v_hat) + opt->eps);
            }
        }
    }
}

void bdna_optim_zero_grad(bdna_optimizer_t* opt, bdna_graph_t* g) {
    (void)opt;
    bdna_graph_zero_grad(g);
}

/* ==========================================================================
 * PHASE 41: 8-BIT OPTIMIZER STATES (ADAMW-8BIT)
 * ========================================================================== */

void bdna_adamw8bit_step(float* weights, const float* grads, 
                         int8_t* m8, int8_t* v8, float* block_scales, 
                         int num_params, int block_size, 
                         float lr, float beta1, float beta2, float eps, float weight_decay, int step) {
    
    float beta1_t = 1.0f - powf(beta1, step);
    float beta2_t = 1.0f - powf(beta2, step);
    
    int num_blocks = (num_params + block_size - 1) / block_size;
    
    // Temporary 32-bit buffers for block updates
    float* m_fp32 = (float*)malloc(block_size * sizeof(float));
    float* v_fp32 = (float*)malloc(block_size * sizeof(float));
    
    for (int b = 0; b < num_blocks; b++) {
        int start_idx = b * block_size;
        int end_idx = start_idx + block_size;
        if (end_idx > num_params) end_idx = num_params;
        int current_block_size = end_idx - start_idx;
        
        float scale_m = block_scales[b * 2 + 0];
        float scale_v = block_scales[b * 2 + 1];
        
        float max_m = 1e-8f;
        float max_v = 1e-8f;
        
        // Pass 1: Compute 32-bit updates and find new max ranges
        for (int i = 0; i < current_block_size; i++) {
            int global_idx = start_idx + i;
            
            // Dequantize
            float m_val = (float)m8[global_idx] * scale_m;
            float v_val = (float)v8[global_idx] * scale_v;
            float g_val = grads[global_idx];
            
            // Apply Adam formulas
            m_val = beta1 * m_val + (1.0f - beta1) * g_val;
            v_val = beta2 * v_val + (1.0f - beta2) * g_val * g_val;
            
            m_fp32[i] = m_val;
            v_fp32[i] = v_val;
            
            if (fabsf(m_val) > max_m) max_m = fabsf(m_val);
            if (fabsf(v_val) > max_v) max_v = fabsf(v_val);
        }
        
        // Compute new scales for the block
        float new_scale_m = max_m / 127.0f;
        float new_scale_v = max_v / 127.0f;
        float inv_scale_m = 1.0f / new_scale_m;
        float inv_scale_v = 1.0f / new_scale_v;
        
        block_scales[b * 2 + 0] = new_scale_m;
        block_scales[b * 2 + 1] = new_scale_v;
        
        // Pass 2: Re-quantize and perform weight update
        for (int i = 0; i < current_block_size; i++) {
            int global_idx = start_idx + i;
            
            // Re-quantize
            m8[global_idx] = (int8_t)roundf(m_fp32[i] * inv_scale_m);
            v8[global_idx] = (int8_t)roundf(v_fp32[i] * inv_scale_v);
            
            // Bias correction
            float m_hat = m_fp32[i] / beta1_t;
            float v_hat = v_fp32[i] / beta2_t;
            
            // Weight Update with Weight Decay
            float w_val = weights[global_idx];
            w_val = w_val - lr * weight_decay * w_val; // AdamW Weight Decay
            w_val = w_val - lr * m_hat / (sqrtf(v_hat) + eps); // Adam Update
            
            weights[global_idx] = w_val;
        }
    }
    
    free(m_fp32);
    free(v_fp32);
}

/* ==========================================================================
 * PHASE 48: ZERO (ZERO REDUNDANCY OPTIMIZER) ENGINE
 * ========================================================================== */

void bdna_zero1_optimizer_step_f32(float* weights, const float* grads, 
                                   float* m, float* v, int num_params, 
                                   float lr, float beta1, float beta2, float eps, float weight_decay,
                                   int step, int rank, int world_size) {
    
    // 1. Calculate the exact parameter chunk this physical node is responsible for
    int chunk_size = num_params / world_size;
    int start_idx = rank * chunk_size;
    int end_idx = start_idx + chunk_size;
    
    // Handle uneven divisibility for the final node in the cluster
    if (rank == world_size - 1) {
        end_idx = num_params;
    }
    
    float beta1_t = 1.0f - powf(beta1, step);
    float beta2_t = 1.0f - powf(beta2, step);
    
    // 2. EXCLUSIVE EXECUTION WINDOW
    // This node will completely ignore parameters outside its chunk, slashing 
    // memory requirements (m, v can be physically freed elsewhere) and compute overhead!
    for (int i = start_idx; i < end_idx; i++) {
        float grad = grads[i];
        
        // Momentum and Variance
        m[i] = beta1 * m[i] + (1.0f - beta1) * grad;
        v[i] = beta2 * v[i] + (1.0f - beta2) * (grad * grad);
        
        // Bias Correction
        float m_hat = m[i] / beta1_t;
        float v_hat = v[i] / beta2_t;
        
        // AdamW Update
        float w_val = weights[i];
        w_val = w_val - lr * weight_decay * w_val; 
        w_val = w_val - lr * m_hat / (sqrtf(v_hat) + eps);
        
        weights[i] = w_val;
    }
}
