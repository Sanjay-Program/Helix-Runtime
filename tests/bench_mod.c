#include "bdna.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <sys/time.h>

double get_time() {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec + tv.tv_usec * 1e-6;
}

int main() {
    printf("==================================================\n");
    printf(" BDNA MIXTURE-OF-DEPTHS (MoD) ENGINE (Phase 40)\n");
    printf("==================================================\n\n");
    
    int seq_len = 1024;
    int embed_dim = 4096;
    float capacity_percent = 0.25f; // Only process top 25% of tokens!
    int capacity = (int)(seq_len * capacity_percent);
    int bypassed_count = seq_len - capacity;
    
    // Simulate Router Logits
    float* router_logits = (float*)malloc(seq_len * sizeof(float));
    for (int i=0; i<seq_len; i++) router_logits[i] = ((float)rand()/RAND_MAX) * 4.0f - 2.0f;
    
    // Memory allocation for MoD outputs
    int* selected_indices = (int*)malloc(capacity * sizeof(int));
    float* selected_weights = (float*)malloc(capacity * sizeof(float));
    int* bypassed_indices = (int*)malloc(bypassed_count * sizeof(int));
    
    // Execute MoD Routing
    double t0 = get_time();
    bdna_mod_route_f32(router_logits, seq_len, capacity, selected_indices, selected_weights, bypassed_indices);
    double t1 = get_time();
    
    // Verification
    int valid = 1;
    // Check if selected tokens have strictly higher logits than bypassed tokens
    float min_selected_logit = 1e9f;
    for (int i=0; i<capacity; i++) {
        float logit = router_logits[selected_indices[i]];
        if (logit < min_selected_logit) min_selected_logit = logit;
    }
    
    float max_bypassed_logit = -1e9f;
    for (int i=0; i<bypassed_count; i++) {
        float logit = router_logits[bypassed_indices[i]];
        if (logit > max_bypassed_logit) max_bypassed_logit = logit;
    }
    
    if (max_bypassed_logit > min_selected_logit) {
        valid = 0;
    }
    
    long long total_flops_naive = 2LL * seq_len * embed_dim * embed_dim;
    long long total_flops_mod = 2LL * capacity * embed_dim * embed_dim;
    float flops_saved = 100.0f * (float)(total_flops_naive - total_flops_mod) / (float)total_flops_naive;
    
    printf("Sequence Length: %d tokens\n", seq_len);
    printf("MoD Capacity: %d tokens (%.1f%%)\n", capacity, capacity_percent * 100.0f);
    printf("Selected for Heavy Compute: %d tokens\n", capacity);
    printf("Bypassed via Residual Stream: %d tokens\n\n", bypassed_count);
    
    printf("Standard Compute: %lld FLOPs per layer\n", total_flops_naive);
    printf("MoD Compute: %lld FLOPs per layer\n", total_flops_mod);
    printf("Compute Saved: %.1f%%\n\n", flops_saved);
    printf("Router Execution Time: %.3f ms\n", (t1 - t0) * 1000.0f);
    
    if (valid) {
        printf("\n[SUCCESS] Mixture-of-Depths successfully routed compute exactly to the most critical tokens!\n");
    } else {
        printf("\n[ERROR] MoD router failed to extract top-K correctly.\n");
    }
    
    free(router_logits); free(selected_indices); free(selected_weights); free(bypassed_indices);
    return 0;
}
