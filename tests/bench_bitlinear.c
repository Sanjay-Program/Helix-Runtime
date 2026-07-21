#include "bdna.h"
#include <stdio.h>
#include <stdlib.h>
#include <sys/time.h>

long long time_in_ms() {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (((long long)tv.tv_sec)*1000) + (tv.tv_usec/1000);
}

// Standard FP32 GEMM Baseline
void fp32_gemm(const float* x, const float* w, float* out, int in_features, int out_features) {
    for (int o = 0; o < out_features; o++) {
        float sum = 0.0f;
        for (int i = 0; i < in_features; i++) {
            sum += x[i] * w[o * in_features + i]; // Heavy floating-point multiplication!
        }
        out[o] = sum;
    }
}

int main() {
    printf("==================================================\n");
    printf(" BDNA BITLINEAR 1.58-BIT ENGINE (Phase 57)\n");
    printf("==================================================\n\n");
    
    int in_features = 4096;
    int out_features = 4096;
    
    printf("Simulating Massive 4096 x 4096 Matrix Multiplication.\n\n");
    
    float* x_fp32 = (float*)malloc(in_features * sizeof(float));
    float* w_fp32 = (float*)malloc(out_features * in_features * sizeof(float));
    float* out_fp32 = (float*)malloc(out_features * sizeof(float));
    
    int8_t* x_int8 = (int8_t*)malloc(in_features * sizeof(int8_t));
    int8_t* w_ternary = (int8_t*)malloc(out_features * in_features * sizeof(int8_t));
    int32_t* out_int32 = (int32_t*)malloc(out_features * sizeof(int32_t));
    
    // Initialize mock weights and activations
    for (int i = 0; i < in_features; i++) {
        int8_t val = (rand() % 255) - 128;
        x_int8[i] = val;
        x_fp32[i] = (float)val;
    }
    
    for (int i = 0; i < out_features * in_features; i++) {
        int r = rand() % 3;
        int8_t val = (r == 0) ? -1 : (r == 1 ? 0 : 1);
        w_ternary[i] = val;
        w_fp32[i] = (float)val;
    }
    
    // 1. Run Standard FP32 GEMM
    printf("Executing Standard FP32 Matrix Multiplication (MAC Units)...\n");
    long long t0 = time_in_ms();
    fp32_gemm(x_fp32, w_fp32, out_fp32, in_features, out_features);
    long long t1 = time_in_ms();
    printf("FP32 Time: %lld ms\n\n", (t1 - t0));
    
    // 2. Run BitLinear 1.58-bit Engine (Integer ADD)
    printf("Executing BitLinear 1.58b Matrix Multiplication (Pure Integer ADD)...\n");
    long long t2 = time_in_ms();
    bdna_bitlinear_forward(x_int8, w_ternary, out_int32, in_features, out_features);
    long long t3 = time_in_ms();
    printf("BitLinear Time: %lld ms\n\n", (t3 - t2));
    
    // Verify Mathematical Equivalence
    int valid = 1;
    for (int o = 0; o < out_features; o++) {
        if ((float)out_int32[o] != out_fp32[o]) {
            valid = 0;
            printf("Mismatch at %d: FP32=%f, BitLinear=%d\n", o, out_fp32[o], out_int32[o]);
            break;
        }
    }
    
    if (valid) {
        printf("[SUCCESS] Phase 57 BitLinear 1.58-bit Engine validated!\n");
        printf("Completely bypassed heavy Floating-Point Multiplication!\n");
        printf("Achieved perfect mathematical equivalence using only Integer Addition!\n");
    } else {
        printf("[ERROR] Mathematical Equivalence Failed!\n");
    }
    
    free(x_fp32); free(w_fp32); free(out_fp32);
    free(x_int8); free(w_ternary); free(out_int32);
    return 0;
}
