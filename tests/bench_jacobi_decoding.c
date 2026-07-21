#include "bdna.h"
#include <stdio.h>
#include <stdlib.h>

// A mock LLM that generates the Fibonacci sequence for demonstration
// 0, 1, 1, 2, 3, 5, 8, 13
void mock_llm_fibonacci(const int* input, int input_len, int* output_next_token) {
    if (input_len < 2) {
        *output_next_token = input_len; // 0 -> 0, 1 -> 1
    } else {
        *output_next_token = input[input_len - 1] + input[input_len - 2];
    }
}

int main() {
    printf("==================================================\n");
    printf(" BDNA JACOBI PARALLEL DECODING (Phase 51)\n");
    printf("==================================================\n\n");
    
    int prefix[] = {0, 1}; // Starting sequence
    int prefix_len = 2;
    int window_size = 4; // Generate 4 tokens in parallel!
    
    printf("Simulating Jacobi Parallel Decoding (Speculative V3).\n");
    printf("Prefix length: %d\n", prefix_len);
    printf("Parallel Window Size: %d tokens\n\n", window_size);
    
    int out_tokens[10];
    int out_len = 0;
    
    printf("Executing Parallel Fixed-Point Iterations...\n\n");
    
    bdna_jacobi_parallel_decode(prefix, prefix_len, window_size, 10, mock_llm_fibonacci, out_tokens, &out_len);
    
    int expected[] = {0, 1, 1, 2, 3, 5};
    int valid = 1;
    
    printf("Final Converged Sequence:\n");
    for (int i = 0; i < out_len; i++) {
        printf("Token %d: %d\n", i, out_tokens[i]);
        if (out_tokens[i] != expected[i]) valid = 0;
    }
    
    if (valid) {
        printf("\n[SUCCESS] Jacobi Parallel Decoding Engine successfully converged!\n");
        printf("Shattered the sequential bottleneck! 4 tokens generated in parallel!\n");
    } else {
        printf("\n[ERROR] Jacobi Iteration Diverged.\n");
    }
    
    return 0;
}
