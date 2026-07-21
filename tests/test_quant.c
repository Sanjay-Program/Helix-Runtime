#include "bdna.h"
#include <stdio.h>
#include <assert.h>
#include <math.h>
#include <string.h>

int main() {
    bdna_init();
    int64_t s[1] = {256};
    bdna_tensor_t* t = bdna_tensor_create(s, 1, BDNA_F32);
    bdna_tensor_randn(t, 0.0f, 1.0f);

    float original[256];
    memcpy(original, t->data, 256 * sizeof(float));

    /* Q8_0 round-trip */
    bdna_quant_config_t cfg = {BDNA_Q8_0, 32, false, true};
    bdna_status_t st = bdna_quantize_tensor(t, &cfg);
    assert(st == BDNA_OK);
    assert(t->dtype == BDNA_Q8_0);

    bdna_tensor_t* dq = bdna_dequantize_tensor(t, BDNA_F32);
    assert(dq != NULL);
    float* d = (float*)dq->data;
    float max_err = 0;
    for (int i = 0; i < 256; i++) {
        float e = fabsf(d[i] - original[i]);
        if (e > max_err) max_err = e;
    }
    printf("Q8_0 max dequant error: %.6f (should be < 0.02)\n", max_err);
    assert(max_err < 0.02f);

    /* Q4_0 round-trip */
    memcpy(t->data, original, 256 * sizeof(float));
    t->dtype = BDNA_F32; /* restore */
    cfg.target_dtype = BDNA_Q4_0;
    st = bdna_quantize_tensor(t, &cfg);
    assert(st == BDNA_OK);
    bdna_tensor_t* dq4 = bdna_dequantize_tensor(t, BDNA_F32);
    assert(dq4 != NULL);
    d = (float*)dq4->data;
    max_err = 0;
    for (int i = 0; i < 256; i++) {
        float e = fabsf(d[i] - original[i]);
        if (e > max_err) max_err = e;
    }
    printf("Q4_0 max dequant error: %.6f (should be < 0.50)\n", max_err);
    assert(max_err < 0.50f);

    bdna_tensor_free(t);
    bdna_tensor_free(dq);
    bdna_tensor_free(dq4);
    printf("Quantization tests PASSED\n");
    bdna_deinit();
    return 0;
}
