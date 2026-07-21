#include "bdna.h"
#include "bdna_memory.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* Simulates the creation of 10,000 tensors in a computational graph */
#define NUM_TENSORS 10000
#define TENSOR_SIZE 1024 // 1024 floats

double get_time_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (ts.tv_sec * 1000.0) + (ts.tv_nsec / 1000000.0);
}

void bench_malloc() {
    double start = get_time_ms();
    
    // Simulate 100 forward/backward passes
    for (int pass = 0; pass < 100; pass++) {
        float** ptrs = (float**)malloc(NUM_TENSORS * sizeof(float*));
        for (int i = 0; i < NUM_TENSORS; i++) {
            ptrs[i] = (float*)malloc(TENSOR_SIZE * sizeof(float));
            ptrs[i][0] = 1.0f; // touch memory
        }
        
        for (int i = 0; i < NUM_TENSORS; i++) {
            free(ptrs[i]);
        }
        free(ptrs);
    }
    
    double end = get_time_ms();
    printf("[System malloc/free]    Time: %.2f ms\n", end - start);
}

void bench_bdna_arena() {
    // 100 MB arena
    bdna_allocator_t* arena = bdna_allocator_create(100 * 1024 * 1024, BDNA_MEM_NUMA_LOCAL);
    
    double start = get_time_ms();
    
    // Simulate 100 forward/backward passes
    for (int pass = 0; pass < 100; pass++) {
        bdna_allocator_reset(arena); // O(1) reset
        
        float** ptrs = (float**)bdna_allocator_alloc(arena, NUM_TENSORS * sizeof(float*), 64);
        for (int i = 0; i < NUM_TENSORS; i++) {
            ptrs[i] = (float*)bdna_allocator_alloc(arena, TENSOR_SIZE * sizeof(float), 64);
            ptrs[i][0] = 1.0f; // touch memory
        }
        // No explicit free needed!
    }
    
    double end = get_time_ms();
    printf("[BDNA Arena Allocator]  Time: %.2f ms\n", end - start);
    
    bdna_allocator_destroy(arena);
}

int main() {
    printf("======================================================\n");
    printf(" BDNA MEMORY EFFICIENCY BENCHMARK\n");
    printf(" Simulating 1,000,000 Tensor Allocations (100 passes)\n");
    printf("======================================================\n");
    
    bench_malloc();
    bench_bdna_arena();
    
    return 0;
}
