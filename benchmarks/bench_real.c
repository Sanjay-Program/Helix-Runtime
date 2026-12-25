#include "bdna.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double get_time() {
    struct timespec ts; 
    clock_gettime(CLOCK_MONOTONIC, &ts); 
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main() {
    printf("=========================================\n");
    printf("   BDNA AI Runtime - Real Workload Bench \n");
    printf("=========================================\n");

    int M = 1024, N = 1024, K = 1024;
    int ITERS = 10;
    
    float* A = (float*)malloc(M * K * sizeof(float));
    float* B = (float*)malloc(K * N * sizeof(float));
    float* C = (float*)malloc(M * N * sizeof(float));
    
    for (int i = 0; i < M * K; i++) A[i] = (float)((double)rand() / (double)RAND_MAX);
    for (int i = 0; i < K * N; i++) B[i] = (float)((double)rand() / (double)RAND_MAX);

    // Force runtime dispatch detection
    bdna_add_f32(A, A, C, M*K);
    printf("SIMD backend selected: %s\n", bdna_simd_active_name());

    // Single threaded test
    bdna_threadpool_init(1);
    printf("\n[1] Running Single-Threaded 1024x1024 GEMM (%d iterations)...\n", ITERS);
    double t0 = get_time();
    for (int i = 0; i < ITERS; i++) {
        bdna_gemm_f32(A, B, C, M, N, K);
    }
    double t1 = get_time();
    double single_time = t1 - t0;
    printf("    -> Single-Threaded Time: %.3f s (%.3f ms per iter)\n", single_time, (single_time / ITERS) * 1000.0);
    bdna_threadpool_shutdown();

    // Multi-threaded test
    int cores = 8; // Adjust based on env, 8 is a good default for test
    bdna_threadpool_init(cores);
    printf("\n[2] Running Multi-Threaded (%d cores) 1024x1024 GEMM (%d iterations)...\n", cores, ITERS);
    t0 = get_time();
    for (int i = 0; i < ITERS; i++) {
        bdna_gemm_f32(A, B, C, M, N, K);
    }
    t1 = get_time();
    double multi_time = t1 - t0;
    printf("    -> Multi-Threaded Time: %.3f s (%.3f ms per iter)\n", multi_time, (multi_time / ITERS) * 1000.0);
    bdna_threadpool_shutdown();

    printf("\nSpeedup Factor: %.2fx\n", single_time / multi_time);
    
    free(A); free(B); free(C);
    return 0;
}
