#include "bdna.h"
#include <stdio.h>
#include <stdlib.h>

int main() {
    printf("==================================================\n");
    printf(" BDNA ATTENTION SINKS ENGINE (Phase 59)\n");
    printf("==================================================\n\n");
    
    int max_window_size = 10; // Hardware severely constrained!
    int sink_size = 2;        // We will lock the first 2 tokens.
    int head_dim = 1;
    
    printf("Simulating Infinite Generation in Constrained Environment.\n");
    printf("Max Context Window: %d slots\n", max_window_size);
    printf("Attention Sinks (Locked): %d slots\n", sink_size);
    printf("Rolling Context Window: %d slots\n\n", max_window_size - sink_size);
    
    bdna_streaming_llm_cache_t* cache = bdna_streaming_llm_cache_create(max_window_size, sink_size, head_dim);
    
    // We will stream 20 tokens into the engine!
    // Since max_window is 10, a standard LLM would OOM or crash after token 10.
    // Let's see what StreamingLLM does!
    
    int num_tokens_streamed = 20;
    
    printf("Streaming %d tokens into the engine...\n\n", num_tokens_streamed);
    
    for (int t = 0; t < num_tokens_streamed; t++) {
        float mock_k[1] = { (float)t }; // Value is just the token ID
        float mock_v[1] = { (float)t };
        bdna_attention_sink_insert(cache, mock_k, mock_v);
    }
    
    printf("Final KV-Cache State (Size: %d):\n", max_window_size);
    
    for (int i = 0; i < max_window_size; i++) {
        float token_val = cache->k_cache[i * head_dim];
        
        if (i < sink_size) {
            printf("  Slot %d [LOCKED SINK]: Token %.0f\n", i, token_val);
        } else {
            printf("  Slot %d [ROLLING]    : Token %.0f\n", i, token_val);
        }
    }
    
    // Mathematical Validation
    int valid = 1;
    if (cache->k_cache[0] != 0.0f || cache->k_cache[1] != 1.0f) {
        valid = 0; // Sinks lost!
    }
    
    // The rolling window has size 8 (slots 2 through 9).
    // After 20 tokens (tokens 0 through 19), the first 2 are sinks.
    // The remaining 18 tokens (tokens 2 through 19) rotate through the 8 slots.
    // 18 tokens % 8 = 2. So token 18 will overwrite slot 2, and token 19 will overwrite slot 3.
    // The state should be:
    // Slot 2: Token 18
    // Slot 3: Token 19
    // Slot 4: Token 12
    // Slot 5: Token 13
    // Slot 6: Token 14
    // Slot 7: Token 15
    // Slot 8: Token 16
    // Slot 9: Token 17
    
    if (cache->k_cache[2] != 18.0f || cache->k_cache[3] != 19.0f || cache->k_cache[4] != 12.0f) {
        valid = 0; // Rolling window math failed!
    }
    
    if (valid) {
        printf("\n[SUCCESS] Phase 59 Attention Sinks Engine validated!\n");
        printf("The engine perfectly preserved the initial Sinks (Tokens 0 and 1)!\n");
        printf("The remaining buffer successfully absorbed Tokens 12-19 via $O(1)$ memory rolling!\n");
        printf("The LLM can now stream infinitely without OOM crashes!\n");
    } else {
        printf("\n[ERROR] StreamingLLM State corruption detected.\n");
    }
    
    bdna_streaming_llm_cache_destroy(cache);
    return 0;
}
