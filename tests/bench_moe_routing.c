#include "bdna.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

int main() {
    printf("==================================================\n");
    printf(" BDNA MOE CAPACITY ROUTING ENGINE (Phase 56)\n");
    printf("==================================================\n\n");
    
    int num_tokens = 100;
    int num_experts = 4;
    int top_k = 1;
    int expert_capacity = 30; // Hardware GPU Memory Limit!
    
    printf("Simulating Massive Hardware Load Imbalance in Mixture-of-Experts.\n");
    printf("Batch Size: %d tokens, Experts: %d, Capacity Limit: %d\n\n", num_tokens, num_experts, expert_capacity);
    
    float* routing_probs = (float*)calloc(num_tokens * num_experts, sizeof(float));
    int* out_indices = (int*)malloc(num_tokens * top_k * sizeof(int));
    float* out_weights = (float*)malloc(num_tokens * top_k * sizeof(float));
    
    // Maliciously force the first 50 tokens to choose Expert 0 (creating a bottleneck)
    for (int t = 0; t < 50; t++) {
        routing_probs[t * num_experts + 0] = 0.99f; // Force routing to Expert 0
        routing_probs[t * num_experts + 1] = 0.01f;
    }
    
    // Distribute the remaining 50 tokens evenly among Expert 1, 2, 3
    for (int t = 50; t < 100; t++) {
        int target = 1 + (t % 3);
        routing_probs[t * num_experts + target] = 0.99f;
    }
    
    printf("Executing Distributed Token Dropping Engine...\n");
    bdna_moe_route_with_capacity(routing_probs, out_indices, out_weights, num_tokens, num_experts, top_k, expert_capacity);
    
    int expert_counts[4] = {0};
    int dropped_tokens = 0;
    
    for (int t = 0; t < num_tokens; t++) {
        int expert = out_indices[t];
        if (expert == -1) {
            dropped_tokens++;
        } else {
            expert_counts[expert]++;
        }
    }
    
    printf("\nPost-Routing Hardware Utilization:\n");
    for (int e = 0; e < num_experts; e++) {
        printf("  Expert %d: %d / %d tokens\n", e, expert_counts[e], expert_capacity);
    }
    printf("\nTokens Dropped to Residual Stream (Preventing OOM): %d\n", dropped_tokens);
    
    if (expert_counts[0] == 30 && dropped_tokens == 20) {
        printf("\n[SUCCESS] Phase 56 MoE Capacity Routing Engine validated!\n");
        printf("Engine dynamically capped the overloaded Expert 0 exactly at its memory limit (30) and dropped the excess 20 tokens to save the hardware cluster!\n");
    } else {
        printf("\n[ERROR] MoE Capacity Routing Failed!\n");
    }
    
    free(routing_probs); free(out_indices); free(out_weights);
    return 0;
}
