/*
 * BDNA Activation Functions
 */
#include "bdna.h"
#include <math.h>

void bdna_activation_relu(const float* x, float* out, size_t n) {
    bdna_relu_f32(x, out, n);
}

void bdna_activation_gelu(const float* x, float* out, size_t n) {
    for (size_t i = 0; i < n; i++) out[i] = bdna_fast_geluf(x[i]);
}

void bdna_activation_silu(const float* x, float* out, size_t n) {
    for (size_t i = 0; i < n; i++) out[i] = bdna_fast_siluf(x[i]);
}

void bdna_activation_sigmoid(const float* x, float* out, size_t n) {
    for (size_t i = 0; i < n; i++) out[i] = bdna_fast_sigmoidf(x[i]);
}

void bdna_activation_tanh(const float* x, float* out, size_t n) {
    for (size_t i = 0; i < n; i++) out[i] = bdna_fast_tanhf(x[i]);
}

void bdna_activation_softmax(const float* x, float* out, int rows, int cols) {
    bdna_softmax_2d_f32(x, out, rows, cols);
}
