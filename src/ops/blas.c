/*
 * BDNA BLAS Operations - High-level wrappers around SIMD kernels
 */
#include "bdna.h"
#include <string.h>
#include <math.h>
#include <stdlib.h>



/* 2D Softmax per row */
void bdna_softmax_2d_f32(const float* x, float* out, int rows, int cols) {
    for (int r = 0; r < rows; r++) {
        float maxv = x[r*cols];
        for (int c = 1; c < cols; c++) if (x[r*cols+c] > maxv) maxv = x[r*cols+c];
        float sum = 0.0f;
        for (int c = 0; c < cols; c++) {
            out[r*cols+c] = bdna_fast_expf(x[r*cols+c] - maxv);
            sum += out[r*cols+c];
        }
        float inv = 1.0f / sum;
        for (int c = 0; c < cols; c++) out[r*cols+c] *= inv;
    }
}

/* Phase 26: Block-Sparse Matrix-Vector Multiplication */
void bdna_gemv_block_sparse_f32(const bdna_tensor_t* w, const float* x, float* y) {
    if (w->layout != BDNA_LAYOUT_BLOCK_SPARSE) return;
    
    int block_size = w->block_size;
    int num_blocks = w->num_blocks;
    const float* w_data = (const float*)w->data;
    
    // Clear output first since sparse won't overwrite all elements
    int out_f = w->shape[0];
    memset(y, 0, out_f * sizeof(float));
    
    int offset = 0;
    for (int i = 0; i < num_blocks; i++) {
        int r_idx = w->block_row_indices[i];
        int c_idx = w->block_col_indices[i];
        
        int r_start = r_idx * block_size;
        int c_start = c_idx * block_size;
        
        // Miniature GEMV for this block
        for (int br = 0; br < block_size; br++) {
            float sum = 0.0f;
            for (int bc = 0; bc < block_size; bc++) {
                sum += w_data[offset++] * x[c_start + bc];
            }
            y[r_start + br] += sum;
        }
    }
}

/* Phase 29: Multiplication-Free Ternary GEMV (BitNet 1.58b) */
void bdna_gemv_ternary_f32(const bdna_tensor_t* w, const float* x, float* y) {
    int out_f = (int)w->shape[0];
    int in_f = (int)w->shape[1];
    
    int8_t* packed_w = (int8_t*)w->data;
    float scale = w->ternary_scale;
    
    // Fast decoding lookup table for {0, 1, 0, -1}
    // 00 -> 0.0f
    // 01 -> 1.0f
    // 10 -> 0.0f (unused)
    // 11 -> -1.0f
    const float lut[4] = {0.0f, 1.0f, 0.0f, -1.0f};
    
    for (int i = 0; i < out_f; i++) y[i] = 0.0f;
    
    for (int i = 0; i < out_f; i++) {
        float sum = 0.0f;
        int row_offset = i * in_f;
        int byte_offset = row_offset / 4;
        
        int j = 0;
        // Process 4 elements at a time
        for (; j <= in_f - 4; j += 4) {
            int8_t packed = packed_w[byte_offset++];
            
            sum += lut[packed & 0x3] * x[j];
            sum += lut[(packed >> 2) & 0x3] * x[j+1];
            sum += lut[(packed >> 4) & 0x3] * x[j+2];
            sum += lut[(packed >> 6) & 0x3] * x[j+3];
        }
        
        // Handle remainder
        if (j < in_f) {
            int8_t packed = packed_w[byte_offset];
            int shift = 0;
            for (; j < in_f; j++) {
                sum += lut[(packed >> shift) & 0x3] * x[j];
                shift += 2;
            }
        }
        
        y[i] = sum * scale;
    }
}

/* ==========================================================================
 * PHASE 31: ADVANCED ALGORITHMIC OPTIMIZATION (STRASSEN GEMM)
 * ========================================================================== */

// Matrix addition with strides
static void mat_add(const float* A, int lda, const float* B, int ldb, float* C, int ldc, int n) {
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            C[i*ldc + j] = A[i*lda + j] + B[i*ldb + j];
        }
    }
}

// Matrix subtraction with strides
static void mat_sub(const float* A, int lda, const float* B, int ldb, float* C, int ldc, int n) {
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            C[i*ldc + j] = A[i*lda + j] - B[i*ldb + j];
        }
    }
}

static void strassen_recursive(const float* A, int lda, const float* B, int ldb, float* C, int ldc, int n) {
    // Cutoff for recursion: fallback to standard AVX2 nested loops
    // If n is small or not a power of 2, just do standard GEMM
    if (n <= 128 || (n % 2) != 0) {
        // We have to copy A and B to contiguous buffers for bdna_gemm_f32, 
        // OR we just run a naive loop here since it's a fallback block
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                float sum = 0.0f;
                for (int k = 0; k < n; k++) {
                    sum += A[i*lda + k] * B[k*ldb + j];
                }
                C[i*ldc + j] += sum; // Accumulate or set? Strassen requires setting exact. 
                // Wait, C might have garbage.
            }
        }
        // Let's ensure C is exactly the product.
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                float sum = 0.0f;
                for (int k = 0; k < n; k++) {
                    sum += A[i*lda + k] * B[k*ldb + j];
                }
                C[i*ldc + j] = sum;
            }
        }
        return;
    }
    
    int half = n / 2;
    size_t sz = half * half * sizeof(float);
    
    // Allocate 7 M matrices and 2 temporary operand matrices
    float* M1 = (float*)malloc(sz); float* M2 = (float*)malloc(sz);
    float* M3 = (float*)malloc(sz); float* M4 = (float*)malloc(sz);
    float* M5 = (float*)malloc(sz); float* M6 = (float*)malloc(sz);
    float* M7 = (float*)malloc(sz);
    float* tmpA = (float*)malloc(sz); float* tmpB = (float*)malloc(sz);
    
    const float *A11 = A, *A12 = A + half, *A21 = A + half*lda, *A22 = A + half*lda + half;
    const float *B11 = B, *B12 = B + half, *B21 = B + half*ldb, *B22 = B + half*ldb + half;
    float *C11 = C, *C12 = C + half, *C21 = C + half*ldc, *C22 = C + half*ldc + half;
    
    // M1 = (A11 + A22)(B11 + B22)
    mat_add(A11, lda, A22, lda, tmpA, half, half);
    mat_add(B11, ldb, B22, ldb, tmpB, half, half);
    strassen_recursive(tmpA, half, tmpB, half, M1, half, half);
    
    // M2 = (A21 + A22)B11
    mat_add(A21, lda, A22, lda, tmpA, half, half);
    strassen_recursive(tmpA, half, B11, ldb, M2, half, half);
    
    // M3 = A11(B12 - B22)
    mat_sub(B12, ldb, B22, ldb, tmpB, half, half);
    strassen_recursive(A11, lda, tmpB, half, M3, half, half);
    
    // M4 = A22(B21 - B11)
    mat_sub(B21, ldb, B11, ldb, tmpB, half, half);
    strassen_recursive(A22, lda, tmpB, half, M4, half, half);
    
    // M5 = (A11 + A12)B22
    mat_add(A11, lda, A12, lda, tmpA, half, half);
    strassen_recursive(tmpA, half, B22, ldb, M5, half, half);
    
    // M6 = (A21 - A11)(B11 + B12)
    mat_sub(A21, lda, A11, lda, tmpA, half, half);
    mat_add(B11, ldb, B12, ldb, tmpB, half, half);
    strassen_recursive(tmpA, half, tmpB, half, M6, half, half);
    
    // M7 = (A12 - A22)(B21 + B22)
    mat_sub(A12, lda, A22, lda, tmpA, half, half);
    mat_add(B21, ldb, B22, ldb, tmpB, half, half);
    strassen_recursive(tmpA, half, tmpB, half, M7, half, half);
    
    // Assemble C
    // C11 = M1 + M4 - M5 + M7
    for (int i = 0; i < half; i++) {
        for (int j = 0; j < half; j++) {
            C11[i*ldc + j] = M1[i*half + j] + M4[i*half + j] - M5[i*half + j] + M7[i*half + j];
        }
    }
    // C12 = M3 + M5
    for (int i = 0; i < half; i++) {
        for (int j = 0; j < half; j++) {
            C12[i*ldc + j] = M3[i*half + j] + M5[i*half + j];
        }
    }
    // C21 = M2 + M4
    for (int i = 0; i < half; i++) {
        for (int j = 0; j < half; j++) {
            C21[i*ldc + j] = M2[i*half + j] + M4[i*half + j];
        }
    }
    // C22 = M1 - M2 + M3 + M6
    for (int i = 0; i < half; i++) {
        for (int j = 0; j < half; j++) {
            C22[i*ldc + j] = M1[i*half + j] - M2[i*half + j] + M3[i*half + j] + M6[i*half + j];
        }
    }
    
    free(M1); free(M2); free(M3); free(M4);
    free(M5); free(M6); free(M7);
    free(tmpA); free(tmpB);
}

void bdna_gemm_strassen_f32(const float* A, const float* B, float* C, int M, int N, int K) {
    // Only dispatch true square powers of 2 for simplicity of this algorithmic proof
    if (M == N && N == K && (N & (N - 1)) == 0 && !getenv("BDNA_DISABLE_STRASSEN")) {
        strassen_recursive(A, K, B, N, C, N, N);
    } else {
        // Fallback to AVX2 nested loop for non-square/non-power-of-2 matrices
        bdna_gemm_f32(A, B, C, M, N, K);
    }
}
