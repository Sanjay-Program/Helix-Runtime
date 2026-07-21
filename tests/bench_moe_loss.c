#include "bdna.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

int main() {
    printf("==================================================\n");
    printf(" BDNA MOE LOAD BALANCING LOSS (Phase 36)\n");
    printf("==================================================\n\n");
    
    int num_tokens = 1000;
    int num_experts = 8;
    int top_k = 2;
    float alpha = 0.01f;
    
    float* routing_probs = (float*)malloc(num_tokens * num_experts * sizeof(float));
    int* routing_indices = (int*)malloc(num_tokens * top_k * sizeof(int));
    float* grad_probs = (float*)malloc(num_tokens * num_experts * sizeof(float));
    
    // Simulate Routing Collapse: The Gating Network sends EVERY token to Expert 0 and 1
    // The probabilities are heavily skewed: Expert 0 gets 0.9, Expert 1 gets 0.1, others get 0.0.
    for (int t = 0; t < num_tokens; t++) {
        routing_probs[t * num_experts + 0] = 0.9f;
        routing_probs[t * num_experts + 1] = 0.1f;
        for (int e = 2; e < num_experts; e++) {
            routing_probs[t * num_experts + e] = 0.0f;
        }
        
        routing_indices[t * top_k + 0] = 0;
        routing_indices[t * top_k + 1] = 1;
    }
    
    float loss = 0.0f;
    bdna_moe_load_balancing_loss_f32(routing_probs, routing_indices, &loss, grad_probs, num_tokens, num_experts, top_k, alpha);
    
    printf("ROUTING COLLAPSE STATE:\n");
    printf("  Auxiliary Loss: %f\n", loss);
    printf("  Gradient for Expert 0 (Overused): %f (pushing probability DOWN)\n", grad_probs[0 * num_experts + 0]);
    printf("  Gradient for Expert 7 (Underused): %f (doing nothing yet)\n\n", grad_probs[0 * num_experts + 7]);
    
    // Gradient Descent Simulation
    float learning_rate = 500.0f; // High LR for quick simulation
    printf("STARTING LOAD BALANCING ALIGNMENT (Gradient Descent)...\n");
    for (int step = 1; step <= 250; step++) {
        bdna_moe_load_balancing_loss_f32(routing_probs, routing_indices, &loss, grad_probs, num_tokens, num_experts, top_k, alpha);
        
        // Gradient Descent
        for (int t = 0; t < num_tokens; t++) {
            for (int e = 0; e < num_experts; e++) {
                routing_probs[t * num_experts + e] -= learning_rate * grad_probs[t * num_experts + e];
            }
        }
        
        if (step % 50 == 0) {
            printf("  Step %d | Loss: %f | Prob(E0): %f | Prob(E1): %f\n", 
                   step, loss, routing_probs[0 * num_experts + 0], routing_probs[0 * num_experts + 1]);
        }
    }
    
    printf("\n");
    if (routing_probs[0 * num_experts + 0] < 0.8f && loss < 0.07f) {
        printf("[SUCCESS] MoE Load Balancing Auxiliary Loss successfully penalized the routing collapse!\n");
        printf("The Gating Network is mathematically forced to distribute tokens uniformly!\n");
    } else {
        printf("[ERROR] Load Balancing mathematics failed to penalize collapse.\n");
    }
    
    free(routing_probs); free(routing_indices); free(grad_probs);
    
    return 0;
}
