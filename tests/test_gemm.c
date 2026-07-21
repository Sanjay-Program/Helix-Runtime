#include "bdna.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include <assert.h>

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

static float max_err(const float* a, const float* b, int n) {
    float e = 0;
    for (int i = 0; i < n; i++) { float d = fabsf(a[i]-b[i]); if (d > e) e = d; }
    return e;
}

int main() {
    bdna_init();
    printf("SIMD: %s\n\n", bdna_simd_active_name());

    int sizes[][3] = {{128,128,128}, {256,256,256}, {512,512,512}, {1024,1024,1024}};
    for (int s = 0; s < 4; s++) {
        int M = sizes[s][0], N = sizes[s][1], K = sizes[s][2];
        float* A = (float*)bdna_aligned_malloc(M*K*sizeof(float), 64);
        float* B = (float*)bdna_aligned_malloc(K*N*sizeof(float), 64);
        float* C1 = (float*)bdna_aligned_malloc(M*N*sizeof(float), 64);
        float* C2 = (float*)bdna_aligned_malloc(M*N*sizeof(float), 64);
        init_rand(A, M*K); init_rand(B, K*N);

        double t0 = get_time();
        gemm_ref(A, B, C1, M, N, K);
        double t1 = get_time();
        bdna_gemm_f32(A, B, C2, M, N, K);
        double t2 = get_time();

        float err = max_err(C1, C2, M*N);
        printf("%dx%dx%d: Ref=%.3fms BDNA=%.3fms Speedup=%.2fx MaxErr=%.5f\n",
               M, N, K, (t1-t0)*1000, (t2-t1)*1000, (t1-t0)/(t2-t1), err);
        assert(err < 1e-3f);

        bdna_aligned_free(A); bdna_aligned_free(B);
        bdna_aligned_free(C1); bdna_aligned_free(C2);
    }
    printf("\nAll GEMM tests PASSED\n");
    bdna_deinit();
    return 0;
}
