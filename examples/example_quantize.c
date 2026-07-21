#include "bdna.h"
#include <stdio.h>

int main() {
    bdna_init();
    printf("BDNA Quantization Example\n\n");

    int64_t shape[2] = {256, 256};
    bdna_tensor_t* weights = bdna_tensor_create(shape, 2, BDNA_F32);
    bdna_tensor_randn(weights, 0.0f, 0.5f);

    size_t fp32_bytes = weights->nbytes;
    printf("FP32 size: %zu bytes (%.2f MB)\n", fp32_bytes, fp32_bytes / (1024.0f * 1024.0f));

    /* Quantize to Q8_0 */
    bdna_quant_config_t cfg = {BDNA_Q8_0, 32, false, true};
    bdna_quantize_tensor(weights, &cfg);
    printf("Q8_0 size: %zu bytes (%.2f MB) - %.1fx compression\n",
           weights->nbytes, weights->nbytes / (1024.0f * 1024.0f),
           (float)fp32_bytes / weights->nbytes);

    /* Dequantize and verify */
    bdna_tensor_t* dq = bdna_dequantize_tensor(weights, BDNA_F32);
    printf("Dequantized successfully.\n");

    bdna_tensor_free(weights);
    bdna_tensor_free(dq);
    bdna_deinit();
    return 0;
}
