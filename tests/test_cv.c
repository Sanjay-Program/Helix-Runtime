#include "bdna.h"
#include <stdio.h>
#include <assert.h>
#include <math.h>

int main() {
    /* Create a 4x4 RGB image */
    int64_t shape[3] = {4, 4, 3};
    bdna_tensor_t* img = bdna_tensor_create(shape, 3, BDNA_F32);
    bdna_tensor_fill_f32(img, 128.0f);

    /* Test grayscale */
    int64_t gray_shape[2] = {4, 4};
    bdna_tensor_t* gray = bdna_tensor_create(gray_shape, 2, BDNA_F32);
    bdna_cv_rgb_to_gray(img, gray);
    float* g = (float*)gray->data;
    float expected = 128.0f * (0.299f + 0.587f + 0.114f);
    assert(fabsf(g[0] - expected) < 1e-3f);

    /* Test normalize */
    bdna_cv_normalize(img, img, 128.0f, 64.0f);
    float* d = (float*)img->data;
    assert(fabsf(d[0] - 0.0f) < 1e-5f); /* (128-128)/64 = 0 */

    bdna_tensor_free(img);
    bdna_tensor_free(gray);
    printf("CV tests PASSED\n");
    return 0;
}
