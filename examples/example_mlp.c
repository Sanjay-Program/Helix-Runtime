/*
 * Example: Simple MLP with BDNA
 */
#include "bdna.h"
#include <stdio.h>

int main() {
    bdna_init();
    printf("BDNA MLP Example\n");
    printf("SIMD: %s\n\n", bdna_simd_active_name());

    /* Input: batch=2, features=784 */
    int64_t input_shape[2] = {2, 784};
    bdna_tensor_t* input = bdna_tensor_create(input_shape, 2, BDNA_F32);
    bdna_tensor_randn(input, 0.0f, 0.1f);

    /* Layer 1: 784 -> 256 */
    bdna_layer_t* fc1 = bdna_layer_dense(784, 256, true, BDNA_F32);
    bdna_tensor_t* h1 = bdna_layer_forward(fc1, input);

    /* ReLU */
    bdna_tensor_t* a1 = bdna_tensor_create(h1->shape, h1->ndim, BDNA_F32);
    bdna_relu_f32((float*)h1->data, (float*)a1->data, bdna_tensor_nelements(h1));

    /* Layer 2: 256 -> 128 */
    bdna_layer_t* fc2 = bdna_layer_dense(256, 128, true, BDNA_F32);
    bdna_tensor_t* h2 = bdna_layer_forward(fc2, a1);

    /* ReLU */
    bdna_tensor_t* a2 = bdna_tensor_create(h2->shape, h2->ndim, BDNA_F32);
    bdna_relu_f32((float*)h2->data, (float*)a2->data, bdna_tensor_nelements(h2));

    /* Output: 128 -> 10 */
    bdna_layer_t* fc3 = bdna_layer_dense(128, 10, true, BDNA_F32);
    bdna_tensor_t* logits = bdna_layer_forward(fc3, a2);

    /* Softmax */
    bdna_tensor_t* probs = bdna_tensor_create(logits->shape, logits->ndim, BDNA_F32);
    bdna_softmax_2d_f32((float*)logits->data, (float*)probs->data, 2, 10);

    printf("Output probabilities (batch 0):\n");
    float* p = (float*)probs->data;
    for (int i = 0; i < 10; i++) printf("  class %d: %.4f\n", i, p[i]);

    /* Cleanup */
    bdna_tensor_free(input); bdna_tensor_free(h1); bdna_tensor_free(a1);
    bdna_tensor_free(h2); bdna_tensor_free(a2);
    bdna_tensor_free(logits); bdna_tensor_free(probs);
    bdna_layer_free(fc1); bdna_layer_free(fc2); bdna_layer_free(fc3);
    bdna_deinit();
    return 0;
}
