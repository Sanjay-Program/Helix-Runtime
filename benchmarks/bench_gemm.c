#include "bdna.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double get_time() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void gemm_ref(const float* A, const float* B, float* C, int M, int N, int K) {
    memset(C, 0, M * N * sizeof(float));
    for (int i = 0; i < M; i++)
        for (int k = 0; k < K; k++) {
            float a = A[i*K+k];
            for (int j = 0; j < N; j++) C[i*N+j] += a * B[k*N+j];
        }
}

static void init_rand(float* m, int n) {
    for (int i = 0; i < n; i++) m[i] = (float)(rand() % 100) / 100.0f - 0.5f;
}

static double gflops(int M, int N, int K, double sec) {
    return (2.0 * M * N * K) / (sec * 1e9);
}

int main() {
    bdna_init();
    printf("=================================================\n");
    printf("  BDNA GEMM BENCHMARK\n");
    printf("  SIMD: %s\n", bdna_simd_active_name());
    printf("=================================================\n\n");

    int sizes[][3] = {{128,128,128}, {256,256,256}, {512,512,512}, {1024,1024,1024}, {2048,2048,2048}};
    for (int s = 0; s < 5; s++) {
        int M=sizes[s][0], N=sizes[s][1], K=sizes[s][2];
        float* A = (float*)bdna_aligned_malloc(M*K*sizeof(float),64);
        float* B = (float*)bdna_aligned_malloc(K*N*sizeof(float),64);
        float* C1 = (float*)bdna_aligned_malloc(M*N*sizeof(float),64);
        float* C2 = (float*)bdna_aligned_malloc(M*N*sizeof(float),64);
        init_rand(A,M*K); init_rand(B,K*N);

        /* Warmup */
        for (int w=0; w<3; w++) { bdna_gemm_f32(A,B,C2,M,N,K); }

        double t_ref=0, t_bdna=0;
        for (int r=0; r<5; r++) {
            double t0=get_time(); gemm_ref(A,B,C1,M,N,K); t_ref += get_time()-t0;
            t0=get_time(); bdna_gemm_f32(A,B,C2,M,N,K); t_bdna += get_time()-t0;
        }
        t_ref/=5; t_bdna/=5;

        printf("%4dx%4dx%4d  Ref=%7.3fms (%6.2f GFLOPS)  BDNA=%7.3fms (%6.2f GFLOPS)  Speedup=%5.2fx\n",
               M,N,K, t_ref*1000, gflops(M,N,K,t_ref), t_bdna*1000, gflops(M,N,K,t_bdna), t_ref/t_bdna);

        bdna_aligned_free(A); bdna_aligned_free(B); bdna_aligned_free(C1); bdna_aligned_free(C2);
    }
    bdna_deinit();
    return 0;
}
