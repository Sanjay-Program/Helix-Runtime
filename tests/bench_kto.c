#include "bdna.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

int main() {
    printf("==================================================\n");
    printf(" BDNA KAHNEMAN-TVERSKY OPTIMIZATION (Phase 53)\n");
    printf("==================================================\n\n");
    
    int batch_size = 4;
    float beta = 0.1f;
    
    // Unpaired Data: 4 completely independent prompts/responses
    // We only know if the user gave a Thumbs Up (1) or Thumbs Down (0)
    int labels[] = {1, 0, 1, 0}; // 1 = Good, 0 = Bad
    
    // Initial Log Probabilities (Assume Policy and Reference are identical initially)
    // -2.0 is roughly log(0.13), a typical log probability for a generated sequence
    float pi_logprobs[] = {-2.0f, -2.5f, -1.5f, -3.0f};
    float ref_logprobs[] = {-2.0f, -2.5f, -1.5f, -3.0f};
    
    // To prove KTO works, we will simulate a slight shift in the policy model.
    // The policy model becomes slightly more likely to output ALL sequences.
    pi_logprobs[0] += 0.5f; // Good response, prob increased
    pi_logprobs[1] += 0.5f; // Bad response, prob increased
    pi_logprobs[2] += 0.5f; // Good response, prob increased
    pi_logprobs[3] += 0.5f; // Bad response, prob increased
    
    float loss = 0.0f;
    float grad_pi[4] = {0};
    
    printf("Simulating KTO Alignment on UNPAIRED Data...\n");
    printf("Batch Size: 4, Beta: %.2f\n\n", beta);
    
    printf("Inputs:\n");
    for (int i = 0; i < batch_size; i++) {
        printf("  Response %d: Label=%s, Pi_logP=%.2f, Ref_logP=%.2f\n", 
               i, labels[i] ? "Thumbs Up " : "Thumbs Down", pi_logprobs[i], ref_logprobs[i]);
    }
    
    // Execute KTO Engine
    bdna_kto_loss_f32(pi_logprobs, ref_logprobs, labels, &loss, grad_pi, batch_size, beta);
    
    printf("\nExecution Complete.\n");
    printf("KTO Loss: %f\n\n", loss);
    
    printf("Calculated Policy Gradients (dL/dPi):\n");
    
    int valid = 1;
    for (int i = 0; i < batch_size; i++) {
        printf("  Response %d (%s): Gradient = %f\n", i, labels[i] ? "Good" : "Bad ", grad_pi[i]);
        
        // Mathematical Validation:
        // Good responses should have negative gradients (pushing probabilities UP during gradient descent)
        // Bad responses should have positive gradients (pushing probabilities DOWN during gradient descent)
        if (labels[i] == 1 && grad_pi[i] >= 0.0f) valid = 0;
        if (labels[i] == 0 && grad_pi[i] <= 0.0f) valid = 0;
    }
    
    if (valid) {
        printf("\n[SUCCESS] Phase 53 KTO Engine validated!\n");
        printf("Unpaired Prospect Theory correctly rewarded 'Good' responses and penalized 'Bad' responses asymmetrically!\n");
    } else {
        printf("\n[ERROR] KTO Gradients did not push probabilities in the correct direction.\n");
    }
    
    return 0;
}
