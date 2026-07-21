#include "bdna.h"
#include <stdio.h>
#include <stdlib.h>

int main() {
    printf("==================================================\n");
    printf(" BDNA HEAVY HITTER ORACLE (H2O) ENGINE (Phase 60)\n");
    printf("==================================================\n\n");
    
    int max_capacity = 5; // Ultra constrained memory!
    int head_dim = 1;
    
    printf("Simulating Ultra-Constrained Hardware.\n");
    printf("KV-Cache Memory Capacity: %d slots\n\n", max_capacity);
    
    bdna_h2o_cache_t* cache = bdna_h2o_cache_create(max_capacity, head_dim);
    
    // We will load 5 tokens with their computed "Accumulated Attention Scores"
    // The higher the score, the more semantically important the token is.
    
    // T0: System Prompt Sink (Crucial)
    float t0[1] = {0.0f}; bdna_h2o_cache_insert(cache, t0, t0, 100.0f);
    // T1: Important context
    float t1[1] = {1.0f}; bdna_h2o_cache_insert(cache, t1, t1, 5.0f);
    // T2: Garbage filler word ("um", "the")
    float t2[1] = {2.0f}; bdna_h2o_cache_insert(cache, t2, t2, 0.1f);
    // T3: Crucial Noun
    float t3[1] = {3.0f}; bdna_h2o_cache_insert(cache, t3, t3, 10.0f);
    // T4: Important verb
    float t4[1] = {4.0f}; bdna_h2o_cache_insert(cache, t4, t4, 8.0f);
    
    printf("Initial Cache State (Full):\n");
    for (int i = 0; i < max_capacity; i++) {
        printf("  Slot %d: Token %.0f (Attention Score: %.1f)\n", i, cache->k_cache[i], cache->accum_attention[i]);
    }
    
    // Now the hardware is full! We generate Token 5.
    // The engine must dynamically analyze semantics and evict the lowest attention score!
    
    printf("\nGenerating Token 5 (OOM Imminent!)\n");
    printf("Executing H2O Semantic KV-Cache Eviction...\n\n");
    
    float t5[1] = {5.0f}; 
    bdna_h2o_cache_insert(cache, t5, t5, 7.0f); // T5 is generated
    
    printf("Post-Eviction Cache State:\n");
    for (int i = 0; i < max_capacity; i++) {
        if (i == 0) {
            printf("  Slot %d [LOCKED SINK] : Token %.0f (Attention Score: %.1f)\n", i, cache->k_cache[i], cache->accum_attention[i]);
        } else {
            printf("  Slot %d [HEAVY HITTER]: Token %.0f (Attention Score: %.1f)\n", i, cache->k_cache[i], cache->accum_attention[i]);
        }
    }
    
    // Mathematical Validation
    int valid = 1;
    // T2 (Token 2.0f) should be evicted because it had the lowest score (0.1f)!
    // The cache should be: [T0, T1, T3, T4, T5]
    if (cache->k_cache[0] != 0.0f || cache->k_cache[1] != 1.0f || 
        cache->k_cache[2] != 3.0f || cache->k_cache[3] != 4.0f || cache->k_cache[4] != 5.0f) {
        valid = 0; 
    }
    
    if (valid) {
        printf("\n[SUCCESS] Phase 60 H2O Eviction Engine validated!\n");
        printf("The engine perfectly identified Token 2 as the 'Least Heavy Hitter' (Score: 0.1)!\n");
        printf("Token 2 was successfully evicted, and the critical semantic context (T1, T3, T4) was preserved!\n");
        printf("The LLM can now stream infinitely while retaining its smartest tokens!\n");
    } else {
        printf("\n[ERROR] H2O Eviction logic failed.\n");
    }
    
    bdna_h2o_cache_destroy(cache);
    return 0;
}
