#include "bdna.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void fill_constant(bdna_tensor_t* t, float val) {
    float* d = (float*)t->data;
    for (size_t i = 0; i < bdna_tensor_nelements(t); i++) d[i] = val;
}

int main() {
    printf("==============================================\n");
    printf(" WEATHER PREDICTION ACCURACY BENCHMARK (C)    \n");
    printf("==============================================\n");
    
    bdna_init();
    bdna_threadpool_init(8);

    // 1. Parse CSV
    int batch_size = 1000;
    bdna_tensor_t* features = bdna_tensor_create((int64_t[]){batch_size, 4}, 2, BDNA_F32);
    bdna_tensor_t* targets = bdna_tensor_create((int64_t[]){batch_size, 1}, 2, BDNA_F32);
    
    FILE* f = fopen("../data/weather_data.csv", "r");
    if (!f) {
        printf("Error: Could not open ../data/weather_data.csv\n");
        return 1;
    }
    
    char line[256];
    fgets(line, sizeof(line), f); // skip header
    
    float* f_data = (float*)features->data;
    float* t_data = (float*)targets->data;
    int row = 0;
    while (fgets(line, sizeof(line), f) && row < batch_size) {
        float t, h, p, w, target;
        sscanf(line, "%f,%f,%f,%f,%f", &t, &h, &p, &w, &target);
        f_data[row*4 + 0] = t;
        f_data[row*4 + 1] = h;
        f_data[row*4 + 2] = p;
        f_data[row*4 + 3] = w;
        t_data[row] = target;
        row++;
    }
    fclose(f);
    printf("Loaded %d records from CSV.\n", row);

    // 2. Initialize Model (4 -> 16 -> 8 -> 1)
    // We use smaller layers here just to prove math parity simply.
    // Weights initialized to constant 0.1 to ensure PyTorch parity without seed mismatch
    bdna_tensor_t* w1 = bdna_tensor_create((int64_t[]){16, 4}, 2, BDNA_F32); fill_constant(w1, 0.1f);
    bdna_tensor_t* w2 = bdna_tensor_create((int64_t[]){8, 16}, 2, BDNA_F32); fill_constant(w2, 0.1f);
    bdna_tensor_t* w3 = bdna_tensor_create((int64_t[]){1, 8}, 2, BDNA_F32);  fill_constant(w3, 0.1f);

    bdna_tensor_t* h1 = bdna_tensor_create((int64_t[]){batch_size, 16}, 2, BDNA_F32);
    bdna_tensor_t* a1 = bdna_tensor_create((int64_t[]){batch_size, 16}, 2, BDNA_F32);
    bdna_tensor_t* h2 = bdna_tensor_create((int64_t[]){batch_size, 8}, 2, BDNA_F32);
    bdna_tensor_t* a2 = bdna_tensor_create((int64_t[]){batch_size, 8}, 2, BDNA_F32);
    bdna_tensor_t* out = bdna_tensor_create((int64_t[]){batch_size, 1}, 2, BDNA_F32);

    // 3. Forward Pass
    bdna_gemm_f32(f_data, (float*)w1->data, (float*)h1->data, batch_size, 16, 4);
    bdna_relu_f32((float*)h1->data, (float*)a1->data, batch_size*16);
    
    bdna_gemm_f32((float*)a1->data, (float*)w2->data, (float*)h2->data, batch_size, 8, 16);
    bdna_relu_f32((float*)h2->data, (float*)a2->data, batch_size*8);
    
    bdna_gemm_f32((float*)a2->data, (float*)w3->data, (float*)out->data, batch_size, 1, 8);

    // 4. Calculate MSE Loss
    float mse = 0.0f;
    float* pred = (float*)out->data;
    for (int i = 0; i < batch_size; i++) {
        float diff = pred[i] - t_data[i];
        mse += diff * diff;
    }
    mse /= batch_size;

    printf("-> C Model Prediction [Row 0]: %.4f (Target: %.4f)\n", pred[0], t_data[0]);
    printf("-> C Model Mean Squared Error: %.6f\n", mse);

    bdna_threadpool_shutdown();
    return 0;
}
