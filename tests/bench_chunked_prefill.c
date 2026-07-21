#include "bdna.h"
#include <stdio.h>
#include <stdlib.h>

// Global variables for the mock LLM callback
int global_peak_memory_allocated = 0;
int global_total_chunks_processed = 0;
int global_total_tokens_processed = 0;

void mock_llm_forward_callback(const int* chunk_tokens, int chunk_size, float* hidden_state) {
    // A standard LLM allocates O(N^2) memory for Attention during Prefill.
    // For this benchmark, we simulate memory allocation as proportional to chunk_size!
    
    // Simulate memory allocation for this chunk
    int simulated_memory_usage = chunk_size; 
    
    // In a naive implementation (processing the entire prompt at once), 
    // `chunk_size` would be 20,000, causing massive OOM.
    
    if (simulated_memory_usage > global_peak_memory_allocated) {
        global_peak_memory_allocated = simulated_memory_usage;
    }
    
    // Simulate processing the tokens and accumulating hidden state
    for (int i = 0; i < chunk_size; i++) {
        hidden_state[0] += (float)chunk_tokens[i];
    }
    
    global_total_chunks_processed++;
    global_total_tokens_processed += chunk_size;
}

int main() {
    printf("==================================================\n");
    printf(" BDNA CHUNKED PREFILL ENGINE (Phase 61)\n");
    printf("==================================================\n\n");
    
    int prompt_len = 20000;
    int max_chunk_size = 512;
    
    printf("Simulating Massive Document Inference on Edge Device.\n");
    printf("Total User Prompt Length: %d tokens\n", prompt_len);
    printf("Hardware Maximum Memory Bound (Chunk Size): %d tokens\n\n", max_chunk_size);
    
    int* massive_prompt = (int*)malloc(prompt_len * sizeof(int));
    for (int i = 0; i < prompt_len; i++) {
        massive_prompt[i] = 1; // Mock token ID
    }
    
    float hidden_state[1] = {0.0f};
    
    printf("Executing Chunked Prefill Engine...\n");
    
    bdna_chunked_prefill_forward(massive_prompt, prompt_len, max_chunk_size, hidden_state, mock_llm_forward_callback);
    
    printf("\nExecution Complete.\n");
    printf("Total Tokens Processed: %d\n", global_total_tokens_processed);
    printf("Total Sequential Chunks Dispatched: %d\n", global_total_chunks_processed);
    printf("Peak Memory Allocated (Tokens in Context): %d\n", global_peak_memory_allocated);
    
    // Mathematical Validation
    int valid = 1;
    if (global_total_tokens_processed != 20000) valid = 0;
    if (global_total_chunks_processed != 40) valid = 0;     // 20000 / 512 = 39.06 -> 40 chunks
    if (global_peak_memory_allocated > 512) valid = 0;
    
    if (valid) {
        printf("\n[SUCCESS] Phase 61 Chunked Prefill Engine validated!\n");
        printf("The Engine successfully sliced the massive 20,000 token prompt into 40 perfectly bounded chunks!\n");
        printf("Peak memory never exceeded %d tokens, completely preventing OOM!\n", max_chunk_size);
    } else {
        printf("\n[ERROR] Chunked Prefill logic failed.\n");
    }
    
    free(massive_prompt);
    return 0;
}
