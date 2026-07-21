#include "bdna.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

int main() {
    printf("==================================================\n");
    printf(" BDNA RLHF KL-DIVERGENCE PENALTY ENGINE (Phase 44)\n");
    printf("==================================================\n\n");
    
    int seq_len = 2; // Two tokens to demonstrate divergence
    int vocab_size = 32000;
    float beta = 0.1f;
    
    // Allocate Memory
    float* active_logits = (float*)malloc(seq_len * vocab_size * sizeof(float));
    float* ref_logits = (float*)malloc(seq_len * vocab_size * sizeof(float));
    float* penalties = (float*)malloc(seq_len * sizeof(float));
    
    // Token 0: Exact match (Active Policy == Reference Policy)
    for (int v = 0; v < vocab_size; v++) {
        float logit = ((float)rand()/RAND_MAX) * 10.0f;
        active_logits[0 * vocab_size + v] = logit;
        ref_logits[0 * vocab_size + v] = logit;
    }
    
    // Token 1: Severe Divergence (Active Policy completely different from Reference)
    for (int v = 0; v < vocab_size; v++) {
        float ref_logit = ((float)rand()/RAND_MAX) * 10.0f;
        ref_logits[1 * vocab_size + v] = ref_logit;
        
        // Active model spiked heavily on vocab index 42
        if (v == 42) {
            active_logits[1 * vocab_size + v] = 50.0f; // Very confident
        } else {
            active_logits[1 * vocab_size + v] = -50.0f; // Ignored everything else
        }
    }
    
    // Execute KL-Penalty Kernel
    bdna_rlhf_kl_penalty_f32(active_logits, ref_logits, penalties, seq_len, vocab_size, beta);
    
    printf("Vocabulary Size: %d tokens\n", vocab_size);
    printf("RLHF Beta Parameter: %.2f\n\n", beta);
    
    float kl_match = penalties[0];
    float kl_diverge = penalties[1];
    
    printf("Token 0 (Active == Reference) Penalty: %f\n", kl_match);
    printf("Token 1 (Severe Mode Collapse) Penalty: %f\n", kl_diverge);
    
    int valid = 1;
    if (fabsf(kl_match - 0.0f) > 1e-5f) valid = 0;
    if (kl_diverge < 1.0f) valid = 0; // Penalty should be massively high
    
    if (valid) {
        printf("\n[SUCCESS] KL-Divergence accurately penalized distribution drift while ignoring identical distributions!\n");
    } else {
        printf("\n[ERROR] Mathematical Divergence in KL Penalty.\n");
    }
    
    free(active_logits); free(ref_logits); free(penalties);
    return 0;
}
