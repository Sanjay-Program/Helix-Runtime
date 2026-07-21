#include "bdna.h"
#include <stdio.h>
#include <stdlib.h>

int main() {
    printf("==================================================\n");
    printf(" BDNA PREFIX CACHING ENGINE (Phase 55)\n");
    printf("==================================================\n\n");
    
    bdna_prefix_cache_t* cache = bdna_prefix_cache_create();
    
    // Request A: "You are a helpful assistant. What is 2+2?"
    // Mock Token IDs: [100, 200, 300, 400, 500, 10, 11]
    int req_a_tokens[] = {100, 200, 300, 400, 500, 10, 11};
    int req_a_len = 7;
    int req_a_pages[] = {42, 43, 44}; // Physical KV-Cache page allocations
    
    printf("Processing Request A...\n");
    printf("Tokens: [100, 200, 300, 400, 500, 10, 11]\n");
    printf("LLM Forward Pass: 7 tokens processed.\n");
    
    // Engine caches the result
    bdna_prefix_cache_insert(cache, req_a_tokens, req_a_len, req_a_pages, 3);
    printf("Request A KV-Cache state inserted into Radix Tree.\n\n");
    
    // Request B: "You are a helpful assistant. What is 3+3?"
    // Mock Token IDs: [100, 200, 300, 400, 500, 20, 21]
    int req_b_tokens[] = {100, 200, 300, 400, 500, 20, 21};
    int req_b_len = 7;
    int out_pages[10];
    
    printf("Incoming Request B...\n");
    printf("Tokens: [100, 200, 300, 400, 500, 20, 21]\n");
    
    printf("Executing Radix Tree Longest Prefix Match (LPM)...\n");
    int matched_tokens = bdna_prefix_cache_match(cache, req_b_tokens, req_b_len, out_pages, 10);
    
    printf("Tokens matched: %d\n", matched_tokens);
    
    if (matched_tokens == 5) {
        printf("\n[SUCCESS] Phase 55 Prefix Caching Engine validated!\n");
        printf("Engine successfully identified the shared prefix [100, 200, 300, 400, 500].\n");
        printf("Physical KV-Cache Pages shared: { %d, %d, %d }\n", out_pages[0], out_pages[1], out_pages[2]);
        printf("Bypassed LLM Compute! Request B only needs to process 2 tokens instead of 7!\n");
    } else {
        printf("\n[ERROR] Prefix match failed. Expected 5, got %d\n", matched_tokens);
    }
    
    bdna_prefix_cache_destroy(cache);
    return 0;
}
