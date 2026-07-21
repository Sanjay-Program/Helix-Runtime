#include "bdna.h"
#include <stdio.h>
#include <time.h>

static double get_time() {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec*1e-9;
}

int main() {
    bdna_init();
    printf("ResNet-50 Inference Benchmark (skeleton)\n");
    printf("SIMD: %s\n\n", bdna_simd_active_name());

    /* Simulate ResNet-50 forward pass with representative layer sizes */
    int64_t input_shape[4] = {1, 3, 224, 224};
    bdna_tensor_t* input = bdna_tensor_create(input_shape, 4, BDNA_F32);
    bdna_tensor_randn(input, 0.0f, 1.0f);

    double t0 = get_time();

    /* Conv1: 3->64, 7x7 */
    bdna_layer_t* conv1 = bdna_layer_conv2d(3, 64, 7, 7, 2, 2, 3, 3, false, BDNA_F32);
    /* BN + ReLU + MaxPool would follow */

    /* Layer 1: 64->64, 3x3 (x3 blocks) */
    bdna_layer_t* l1_1 = bdna_layer_conv2d(64, 64, 3, 3, 1, 1, 1, 1, false, BDNA_F32);

    /* Layer 4: 512->512, 3x3 */
    bdna_layer_t* l4_1 = bdna_layer_conv2d(512, 512, 3, 3, 1, 1, 1, 1, false, BDNA_F32);

    /* AvgPool + FC 512->1000 */
    bdna_layer_t* fc = bdna_layer_dense(512, 1000, true, BDNA_F32);

    double t1 = get_time();
    printf("Model creation: %.3f ms\n", (t1-t0)*1000);
    printf("Note: Full ResNet-50 forward pass requires complete graph execution.\n");
    printf("This skeleton demonstrates layer creation and weight allocation.\n");

    bdna_tensor_free(input);
    bdna_layer_free(conv1); bdna_layer_free(l1_1); bdna_layer_free(l4_1); bdna_layer_free(fc);
    bdna_deinit();
    return 0;
}
