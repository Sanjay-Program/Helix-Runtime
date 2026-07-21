#include "bdna.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

int main() {
    printf("==================================================\n");
    printf(" BDNA DIRECT PREFERENCE OPTIMIZATION (Phase 35)\n");
    printf("==================================================\n\n");
    
    int batch_size = 4;
    float beta = 0.1f; // Standard DPO KL-penalty beta
    
    // Memory Allocation for 1 training step
    float* pi_chosen = (float*)malloc(batch_size * sizeof(float));
    float* pi_rejected = (float*)malloc(batch_size * sizeof(float));
    float* ref_chosen = (float*)malloc(batch_size * sizeof(float));
    float* ref_rejected = (float*)malloc(batch_size * sizeof(float));
    
    float* grad_pi_chosen = (float*)malloc(batch_size * sizeof(float));
    float* grad_pi_rejected = (float*)malloc(batch_size * sizeof(float));
    
    // Simulate Initial State: The Active model (pi) starts identical to Reference model (ref)
    // Their log-probabilities for the sequences are exactly the same.
    for (int i=0; i<batch_size; i++) {
        ref_chosen[i] = -2.5f;   // log(p) = -2.5
        ref_rejected[i] = -1.5f; // Initially, rejected was more likely than chosen!
        
        pi_chosen[i] = ref_chosen[i];
        pi_rejected[i] = ref_rejected[i];
    }
    
    float loss = 0.0f;
    bdna_dpo_loss_f32(pi_chosen, pi_rejected, ref_chosen, ref_rejected, &loss, grad_pi_chosen, grad_pi_rejected, batch_size, beta);
    
    printf("INITIAL STATE (Active Model == Reference Model):\n");
    printf("  Initial DPO Loss: %f (Expected ~0.693 for zero margin)\n", loss);
    printf("  Gradients (Chosen): %f (pushing probability UP)\n", grad_pi_chosen[0]);
    printf("  Gradients (Rejected): %f (pushing probability DOWN)\n\n", grad_pi_rejected[0]);
    
    // Simulate Gradient Descent Optimization Loop (150 steps)
    float learning_rate = 10.0f; // High LR for quick simulation
    
    printf("STARTING ALIGNMENT (Gradient Descent on DPO Loss)...\n");
    for (int step = 1; step <= 150; step++) {
        
        bdna_dpo_loss_f32(pi_chosen, pi_rejected, ref_chosen, ref_rejected, &loss, grad_pi_chosen, grad_pi_rejected, batch_size, beta);
        
        // Gradient Descent: pi = pi - lr * grad
        for (int i=0; i<batch_size; i++) {
            pi_chosen[i] -= learning_rate * grad_pi_chosen[i];
            pi_rejected[i] -= learning_rate * grad_pi_rejected[i];
        }
        
        if (step % 30 == 0) {
            printf("  Step %d | Loss: %f | Chosen LogProb: %f | Rejected LogProb: %f\n", 
                   step, loss, pi_chosen[0], pi_rejected[0]);
        }
    }
    
    printf("\n");
    if (loss < 0.05f && pi_chosen[0] > pi_rejected[0]) {
        printf("[SUCCESS] DPO Engine successfully reversed the probabilities!\n");
        printf("The active model aligned its preferences purely via the DPO Cross-Entropy formulation!\n");
    } else {
        printf("[ERROR] DPO mathematics failed to converge.\n");
    }
    
    free(pi_chosen); free(pi_rejected); free(ref_chosen); free(ref_rejected);
    free(grad_pi_chosen); free(grad_pi_rejected);
    
    return 0;
}
