#include "bdna.h"
#include <stdlib.h>
#include <math.h>

// Top-K Sparse Gating Router
bdna_value_t* bdna_graph_moe_route(bdna_graph_t* g, bdna_value_t* x, bdna_value_t* gating_weights, int top_k, int num_experts) {
    if (!g || !x || !gating_weights) return NULL;
    (void)top_k; (void)num_experts;
    
    // 1. Calculate logits: x @ gating_weights
    // 2. Softmax
    // 3. Top-K Selection
    // Returns indices and weights for sparse routing.
    
    // Placeholder node simulation
    return x;
}

/* ==========================================================================
 * PHASE 36: MOE LOAD BALANCING AUXILIARY LOSS
 * ========================================================================== */

void bdna_moe_load_balancing_loss_f32(const float* routing_probs, const int* routing_indices, float* loss, float* grad_routing_probs, int num_tokens, int num_experts, int top_k, float alpha) {
    
    // 1. Calculate P_i (mean probability per expert)
    float* P = (float*)malloc(num_experts * sizeof(float));
    for (int e = 0; e < num_experts; e++) P[e] = 0.0f;
    
    for (int t = 0; t < num_tokens; t++) {
        for (int e = 0; e < num_experts; e++) {
            P[e] += routing_probs[t * num_experts + e];
        }
    }
    for (int e = 0; e < num_experts; e++) P[e] /= num_tokens;
    
    // 2. Calculate f_i (fraction of tokens routed to expert)
    float* f = (float*)malloc(num_experts * sizeof(float));
    for (int e = 0; e < num_experts; e++) f[e] = 0.0f;
    
    for (int t = 0; t < num_tokens; t++) {
        for (int k = 0; k < top_k; k++) {
            int expert_idx = routing_indices[t * top_k + k];
            if (expert_idx >= 0 && expert_idx < num_experts) {
                f[expert_idx] += 1.0f;
            }
        }
    }
    
    // In Top-K routing, total routed connections = num_tokens * top_k.
    // So fraction is relative to num_tokens (if we assume each token casts top_k votes, sum(f) = top_k)
    // Mixtral normalizes by num_tokens.
    for (int e = 0; e < num_experts; e++) f[e] /= num_tokens;
    
    // 3. Calculate Loss: L = alpha * E * sum(f_i * P_i)
    float total_loss = 0.0f;
    for (int e = 0; e < num_experts; e++) {
        total_loss += f[e] * P[e];
    }
    total_loss *= (alpha * num_experts);
    *loss = total_loss;
    
    // 4. Calculate Gradients
    // dL/d(Prob_{t,e}) = alpha * E * f_e / num_tokens
    for (int t = 0; t < num_tokens; t++) {
        for (int e = 0; e < num_experts; e++) {
            grad_routing_probs[t * num_experts + e] = alpha * num_experts * f[e] / num_tokens;
        }
    }
    
    free(P);
    free(f);
}

/* ==========================================================================
 * PHASE 40: MIXTURE-OF-DEPTHS (MoD) FLOP-ROUTING ENGINE
 * ========================================================================== */

typedef struct {
    float logit;
    int index;
} mod_token_t;

static int compare_mod_token(const void* a, const void* b) {
    float la = ((mod_token_t*)a)->logit;
    float lb = ((mod_token_t*)b)->logit;
    if (la < lb) return 1; // Sort descending
    if (la > lb) return -1;
    return 0;
}

static float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

void bdna_mod_route_f32(const float* router_logits, int seq_len, int capacity, 
                        int* selected_indices, float* selected_weights, int* bypassed_indices) {
    if (capacity > seq_len) capacity = seq_len;
    if (capacity < 0) capacity = 0;
    
    mod_token_t* tokens = (mod_token_t*)malloc(seq_len * sizeof(mod_token_t));
    for (int i = 0; i < seq_len; i++) {
        tokens[i].logit = router_logits[i];
        tokens[i].index = i;
    }
    
    // 1. Sort tokens by their router logit (descending)
    qsort(tokens, seq_len, sizeof(mod_token_t), compare_mod_token);
    
    // 2. Extract Top-K (Capacity) tokens for processing
    for (int i = 0; i < capacity; i++) {
        selected_indices[i] = tokens[i].index;
        // The router weight acts as a multiplicative factor. 
        // DeepMind's MoD uses a sigmoid to make the routing decision differentiable.
        selected_weights[i] = sigmoid(tokens[i].logit); 
    }
    
    // 3. Extract bypassed tokens for the residual stream
    int bypassed_count = seq_len - capacity;
    for (int i = 0; i < bypassed_count; i++) {
        bypassed_indices[i] = tokens[capacity + i].index;
    }
    
    free(tokens);
}

/* ==========================================================================
 * PHASE 56: MOE EXPERT CAPACITY ROUTING ENGINE (TOKEN DROPPING)
 * ========================================================================== */

void bdna_moe_route_with_capacity(const float* routing_probs, int* out_expert_indices, float* out_expert_weights, 
                                  int num_tokens, int num_experts, int top_k, int expert_capacity) {
    
    // Atomic-style counters for distributed hardware balancing
    int* expert_counts = (int*)calloc(num_experts, sizeof(int));
    
    for (int t = 0; t < num_tokens; t++) {
        const float* probs = &routing_probs[t * num_experts];
        
        // Find Top-K Experts
        int* best_experts = (int*)malloc(top_k * sizeof(int));
        float* best_probs = (float*)malloc(top_k * sizeof(float));
        
        for (int k = 0; k < top_k; k++) {
            best_probs[k] = -1e9f;
            best_experts[k] = -1;
        }
        
        for (int e = 0; e < num_experts; e++) {
            float p = probs[e];
            for (int k = 0; k < top_k; k++) {
                if (p > best_probs[k]) {
                    for (int j = top_k - 1; j > k; j--) {
                        best_probs[j] = best_probs[j-1];
                        best_experts[j] = best_experts[j-1];
                    }
                    best_probs[k] = p;
                    best_experts[k] = e;
                    break;
                }
            }
        }
        
        // Normalize the routed weights
        float sum_probs = 0.0f;
        for (int k = 0; k < top_k; k++) {
            sum_probs += best_probs[k];
        }
        
        // Execute Hardware Capacity Constraints & Token Dropping
        for (int k = 0; k < top_k; k++) {
            int chosen = best_experts[k];
            float normalized_weight = best_probs[k] / (sum_probs + 1e-9f);
            
            if (expert_counts[chosen] < expert_capacity) {
                // Route Accepted! The hardware has capacity.
                out_expert_indices[t * top_k + k] = chosen;
                out_expert_weights[t * top_k + k] = normalized_weight;
                expert_counts[chosen]++;
            } else {
                // OOM IMMINENT! DROP THE TOKEN!
                // Setting index to -1 acts as a passthrough for the residual stream, saving the GPU.
                out_expert_indices[t * top_k + k] = -1; 
                out_expert_weights[t * top_k + k] = 0.0f;
            }
        }
        
        free(best_experts);
        free(best_probs);
    }
    
    free(expert_counts);
}
