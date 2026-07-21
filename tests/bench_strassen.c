#include "bdna.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <string.h>
#include <math.h>

double get_time() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

int main() {
    printf("==================================================\n");
    printf(" BDNA STRASSEN'S ALGORITHM BENCHMARK (Phase 31)\n");
    printf("==================================================\n\n");
    
    int N = 2048; // 2048x2048 matrix
    printf("Matrix Size: %dx%d\n", N, N);
    
    float* A = (float*)malloc(N * N * sizeof(float));
    float* B = (float*)malloc(N * N * sizeof(float));
    float* C_avx = (float*)malloc(N * N * sizeof(float));
    float* C_strassen = (float*)malloc(N * N * sizeof(float));
    
    for (int i = 0; i < N * N; i++) {
        A[i] = (float)rand() / RAND_MAX;
        B[i] = (float)rand() / RAND_MAX;
    }
    
    // 1. Benchmark Standard AVX2 O(N^3)
    setenv("BDNA_DISABLE_STRASSEN", "1", 1);
    double t0 = get_time();
    bdna_gemm_strassen_f32(A, B, C_avx, N, N, N);
    double t1 = get_time();
    double time_avx = t1 - t0;
    
    // 2. Benchmark Strassen O(N^2.8)
    unsetenv("BDNA_DISABLE_STRASSEN");
    t0 = get_time();
    bdna_gemm_strassen_f32(A, B, C_strassen, N, N, N);
    t1 = get_time();
    double time_strassen = t1 - t0;
    
    // Verify Accuracy
    float max_err = 0.0f;
    for (int i = 0; i < N * N; i++) {
        float err = fabsf(C_avx[i] - C_strassen[i]);
        if (err > max_err) max_err = err;
    }
    
    printf("AVX2 O(N^3) Time:    %f seconds\n", time_avx);
    printf("Strassen O(N^2.8) Time: %f seconds\n", time_strassen);
    printf("Mathematical Error:  %e\n", max_err);
    
    if (time_strassen < time_avx) {
        printf("\n[SUCCESS] Sub-cubic mathematics successfully dominated hardware loops!\n");
    } else {
        printf("\n[NOTE] N=%d is too small to overcome recursive memory allocation overhead.\n", N);
    }
    
    free(A); free(B); free(C_avx); free(C_strassen);
    return 0;
}
