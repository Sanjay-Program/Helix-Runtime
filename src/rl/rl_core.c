#include "bdna.h"
#include <stddef.h>
#include <math.h>

bdna_value_t* bdna_graph_ppo_step(bdna_graph_t* g, bdna_value_t* state, bdna_value_t* action, bdna_value_t* reward) {
    if (!g || !state || !action || !reward) return NULL;
    return state;
}

bdna_value_t* bdna_graph_q_learning(bdna_graph_t* g, bdna_value_t* state, bdna_value_t* action, bdna_value_t* next_state) {
    if (!g || !state || !action || !next_state) return NULL;
    return state;
}

/* ==========================================================================
 * PHASE 35: DIRECT PREFERENCE OPTIMIZATION (DPO) ENGINE
 * ========================================================================== */

bdna_value_t* bdna_graph_dpo_loss(bdna_graph_t* g, bdna_value_t* pi_chosen, bdna_value_t* pi_rejected, bdna_value_t* ref_chosen, bdna_value_t* ref_rejected, float beta) {
    (void)beta;
    if (!g || !pi_chosen || !pi_rejected || !ref_chosen || !ref_rejected) return NULL;
    // In a full AST, this adds the DPO loss node to the computation graph.
    return pi_chosen; 
}

void bdna_dpo_loss_f32(const float* pi_chosen, const float* pi_rejected, 
                       const float* ref_chosen, const float* ref_rejected, 
                       float* loss, float* grad_pi_chosen, float* grad_pi_rejected, 
                       int batch_size, float beta) {
    
    float total_loss = 0.0f;
    
    for (int i = 0; i < batch_size; i++) {
        // 1. Calculate implicit rewards (log-prob ratios)
        float pi_logratio = pi_chosen[i] - pi_rejected[i];
        float ref_logratio = ref_chosen[i] - ref_rejected[i];
        
        // 2. Calculate the preference margin
        float logits = beta * (pi_logratio - ref_logratio);
        
        // 3. Sigmoid and Loss
        // sigmoid(x) = 1 / (1 + exp(-x))
        // To prevent overflow in expf(-logits), we clamp logits
        float clamped_logits = logits < -88.0f ? -88.0f : (logits > 88.0f ? 88.0f : logits);
        float s = 1.0f / (1.0f + expf(-clamped_logits));
        
        // -log(sigmoid(x))
        float batch_loss = -logf(s + 1e-7f);
        total_loss += batch_loss;
        
        // 4. Analytic Gradients for Backpropagation
        // dL/d(pi_chosen) = -beta * (1 - sigmoid(logits))
        // dL/d(pi_rejected) = beta * (1 - sigmoid(logits))
        float grad_factor = 1.0f - s;
        
        grad_pi_chosen[i] = -beta * grad_factor;
        grad_pi_rejected[i] = beta * grad_factor;
    }
    
    *loss = total_loss / batch_size;
}

/* ==========================================================================
 * PHASE 44: RLHF KL-DIVERGENCE PENALTY ENGINE
 * ========================================================================== */

void bdna_rlhf_kl_penalty_f32(const float* active_logits, const float* ref_logits, 
                              float* penalties, int seq_len, int vocab_size, float beta) {
    for (int t = 0; t < seq_len; t++) {
        const float* act = active_logits + t * vocab_size;
        const float* ref = ref_logits + t * vocab_size;
        
        // 1. Numerically stable maximums
        float max_act = -1e9f;
        float max_ref = -1e9f;
        for (int v = 0; v < vocab_size; v++) {
            if (act[v] > max_act) max_act = act[v];
            if (ref[v] > max_ref) max_ref = ref[v];
        }
        
        // 2. Sum of exponentials
        float sum_act = 0.0f;
        float sum_ref = 0.0f;
        for (int v = 0; v < vocab_size; v++) {
            sum_act += expf(act[v] - max_act);
            sum_ref += expf(ref[v] - max_ref);
        }
        
        // Log-sum-exp constants for stable log-probabilities
        float log_sum_act = logf(sum_act);
        float log_sum_ref = logf(sum_ref);
        
        // 3. Exact Discrete KL-Divergence
        // D_KL(P || Q) = Sum( P * (log(P) - log(Q)) )
        float kl_div = 0.0f;
        for (int v = 0; v < vocab_size; v++) {
            float p_act = expf(act[v] - max_act) / sum_act; // P(x)
            
            float log_p_act = (act[v] - max_act) - log_sum_act; // log(P)
            float log_p_ref = (ref[v] - max_ref) - log_sum_ref; // log(Q)
            
            kl_div += p_act * (log_p_act - log_p_ref);
        }
        
        // 4. Output the scaled penalty (beta * D_KL)
        penalties[t] = beta * kl_div;
    }
}

/* ==========================================================================
 * PHASE 53: KAHNEMAN-TVERSKY OPTIMIZATION (KTO) ENGINE
 * ========================================================================== */

void bdna_kto_loss_f32(const float* pi_logprobs, const float* ref_logprobs, const int* labels, float* loss, float* grad_pi, int batch_size, float beta) {
    float total_loss = 0.0f;
    
    // 1. Calculate the KL baseline (z_ref)
    // z_ref is the expected implicit reward across the batch
    float z_ref = 0.0f;
    for (int i = 0; i < batch_size; i++) {
        z_ref += beta * (pi_logprobs[i] - ref_logprobs[i]);
    }
    z_ref /= batch_size;
    
    for (int i = 0; i < batch_size; i++) {
        // 2. Calculate implicit reward (r)
        float r = beta * (pi_logprobs[i] - ref_logprobs[i]);
        
        // 3. Prospect Theory Margin
        // Thumbs Up (1):  r - z_ref
        // Thumbs Down (0): z_ref - r
        float margin;
        if (labels[i] == 1) {
            margin = r - z_ref;
        } else {
            margin = z_ref - r;
        }
        
        // 4. Sigmoid and Cross-Entropy Loss
        float clamped_margin = margin < -88.0f ? -88.0f : (margin > 88.0f ? 88.0f : margin);
        float s = 1.0f / (1.0f + expf(-clamped_margin));
        
        total_loss += -logf(s + 1e-7f);
        
        // 5. Analytic Asymmetric Gradients
        float grad_factor = 1.0f - s;
        if (labels[i] == 1) {
            grad_pi[i] = -beta * grad_factor; // Push probability UP
        } else {
            grad_pi[i] = beta * grad_factor;  // Push probability DOWN
        }
    }
    
    *loss = total_loss / batch_size;
}
