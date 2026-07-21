#include "bdna.h"
#include <stdio.h>
#include <stdlib.h>

int main() {
    printf("==================================================\n");
    printf(" BDNA N-GRAM LOOKAHEAD DECODING ENGINE (Phase 58)\n");
    printf("==================================================\n\n");
    
    // Create a 2-Gram Lookahead Cache (Tracks pairs of tokens)
    bdna_ngram_cache_t* cache = bdna_ngram_cache_create(100, 2);
    
    // Simulate generation of a highly repetitive sequence, like a JSON array
    // [10, 20] -> 30 (Start Object -> Key -> Value)
    // [20, 30] -> 40 (Key -> Value -> End Object)
    // [30, 40] -> 10 (Value -> End Object -> Start Next Object)
    
    printf("Populating Dynamic N-Gram Cache from earlier sequence generation...\n");
    
    int prefix1[] = {10, 20}; bdna_ngram_cache_insert(cache, prefix1, 30);
    int prefix2[] = {20, 30}; bdna_ngram_cache_insert(cache, prefix2, 40);
    int prefix3[] = {30, 40}; bdna_ngram_cache_insert(cache, prefix3, 10);
    int prefix4[] = {40, 10}; bdna_ngram_cache_insert(cache, prefix4, 20);
    
    printf("Cache Populated.\n\n");
    
    // The current context is `[ ... 40, 10 ]`
    // The engine should perfectly predict the entire next object `[20, 30, 40, 10]` 
    // by cascading through the n-gram tree!
    
    int context[] = {5, 9, 40, 10};
    int context_len = 4;
    int proposed_tokens[10];
    int max_proposals = 4;
    
    printf("Incoming Context (last tokens): [40, 10]\n");
    printf("Executing Draft-Free Lookahead Decoding Speculation...\n");
    
    int num_speculated = bdna_lookahead_decode(cache, context, context_len, proposed_tokens, max_proposals);
    
    printf("\nSpeculated Tokens (Bypassing LLM Compute!): %d\n", num_speculated);
    printf("Proposals: [ ");
    for (int i = 0; i < num_speculated; i++) {
        printf("%d ", proposed_tokens[i]);
    }
    printf("]\n");
    
    // Validation
    if (num_speculated == 4 && 
        proposed_tokens[0] == 20 && proposed_tokens[1] == 30 && 
        proposed_tokens[2] == 40 && proposed_tokens[3] == 10) {
        
        printf("\n[SUCCESS] Phase 58 N-Gram Lookahead Decoding Engine validated!\n");
        printf("The engine perfectly detected the cyclic pattern and fast-forwarded 4 entire generation steps!\n");
        printf("Zero draft models were used. Autoregressive LLM compute was completely bypassed!\n");
    } else {
        printf("\n[ERROR] Lookahead decoding failed to predict the chain.\n");
    }
    
    bdna_ngram_cache_destroy(cache);
    return 0;
}
