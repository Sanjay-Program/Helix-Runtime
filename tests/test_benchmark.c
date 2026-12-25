#include "bdna.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>

// Simple CSV parser for benchmark
typedef struct {
    float features[4];
    float label;
} sample_t;

double get_time_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (ts.tv_sec * 1000.0) + (ts.tv_nsec / 1000000.0);
}

int main() {
    bdna_init();
    
    printf("==================================================\n");
    printf(" BDNA C BENCHMARK (Phase 16 - Performance)\n");
    printf("==================================================\n\n");
    
    // 1. Load Data
    FILE* f = fopen("../weather_data.csv", "r");
    if (!f) f = fopen("weather_data.csv", "r");
    if (!f) f = fopen("data/weather_data.csv", "r");
    if (!f) {
        printf("Error: Please run python3 generate_data.py first to create weather_data.csv\n");
        return 1;
    }
    
    char line[256];
    fgets(line, sizeof(line), f); // skip header
    
    int num_samples = 1000;
    sample_t* dataset = (sample_t*)malloc(num_samples * sizeof(sample_t));
    int count = 0;
    while (fgets(line, sizeof(line), f) && count < num_samples) {
        sscanf(line, "%f,%f,%f,%f,%f", 
               &dataset[count].features[0], &dataset[count].features[1],
               &dataset[count].features[2], &dataset[count].features[3],
               &dataset[count].label);
        count++;
    }
    fclose(f);
    
    // Normalize Data
    for (int j = 0; j < 4; j++) {
        float mean = 0.0f;
        for (int i = 0; i < num_samples; i++) mean += dataset[i].features[j];
        mean /= num_samples;
        
        float var = 0.0f;
        for (int i = 0; i < num_samples; i++) {
            float d = dataset[i].features[j] - mean;
            var += d * d;
        }
        float std = sqrtf(var / num_samples);
        if (std == 0.0f) std = 1.0f;
        
        for (int i = 0; i < num_samples; i++) {
            dataset[i].features[j] = (dataset[i].features[j] - mean) / std;
        }
    }
    
    // Create Tensor for batch inference
    bdna_tensor_t* batch_x = bdna_tensor_create((int64_t[]){num_samples, 4}, 2, BDNA_F32);
    float* bx_data = (float*)batch_x->data;
    for (int i = 0; i < num_samples; i++) {
        for (int j = 0; j < 4; j++) {
            bx_data[i*4 + j] = dataset[i].features[j];
        }
    }

    // 2. Neural Network Benchmark (C SIMD)
    printf("--- Neural Network Inference Benchmark (BDNA C Framework) ---\n");
    bdna_allocator_t* arena = bdna_allocator_create(10 * 1024 * 1024, 0); // 10MB
    bdna_graph_t* g = bdna_graph_create(arena);
    
    bdna_value_t* x = bdna_graph_value(g, (int64_t[]){num_samples, 4}, 2, BDNA_F32, "x");
    bdna_value_t* w1 = bdna_graph_value(g, (int64_t[]){16, 4}, 2, BDNA_F32, "w1");
    bdna_value_t* b1 = bdna_graph_value(g, (int64_t[]){16}, 1, BDNA_F32, "b1");
    
    bdna_value_t* h1 = bdna_graph_linear(g, x, w1, b1);
    bdna_value_t* h1_relu = bdna_graph_relu(g, h1);
    
    bdna_value_t* w2 = bdna_graph_value(g, (int64_t[]){1, 16}, 2, BDNA_F32, "w2");
    bdna_value_t* b2 = bdna_graph_value(g, (int64_t[]){1}, 1, BDNA_F32, "b2");
    bdna_value_t* out = bdna_graph_linear(g, h1_relu, w2, b2);
    (void)out;
    
    bdna_graph_set_tensor(x, batch_x);
    bdna_tensor_t* t_w1 = bdna_tensor_create((int64_t[]){16, 4}, 2, BDNA_F32); bdna_tensor_zeros(t_w1); bdna_graph_set_tensor(w1, t_w1);
    bdna_tensor_t* t_b1 = bdna_tensor_create((int64_t[]){16}, 1, BDNA_F32); bdna_tensor_zeros(t_b1); bdna_graph_set_tensor(b1, t_b1);
    bdna_tensor_t* t_w2 = bdna_tensor_create((int64_t[]){1, 16}, 2, BDNA_F32); bdna_tensor_zeros(t_w2); bdna_graph_set_tensor(w2, t_w2);
    bdna_tensor_t* t_b2 = bdna_tensor_create((int64_t[]){1}, 1, BDNA_F32); bdna_tensor_zeros(t_b2); bdna_graph_set_tensor(b2, t_b2);
    
    bdna_graph_compute(g); // Dry run for memory planning and JIT optimizations
    
    double t0 = get_time_ms();
    
    // Framework Execute (1000 iterations for stable average)
    int iters = 1000;
    for (int k = 0; k < iters; k++) {
        bdna_graph_compute(g);
    }
    
    double t1 = get_time_ms();
    double avg_time = (t1 - t0) / iters;
    
    printf("Data size:       %d samples\n", num_samples);
    printf("Inference Time:  %.4f ms (Average over %d runs)\n", avg_time, iters);
    printf("Latency/Sample:  %.4f us\n", (avg_time*1000.0) / num_samples);
    
    bdna_allocator_destroy(arena);
    
    
    // 3. GBDT Inference Benchmark (BDNA C)
    printf("\n--- GBDT Inference Benchmark (BDNA C) ---\n");
    bdna_tree_ensemble_t* gbdt = bdna_tree_ensemble_create(100, 3, 4);
    gbdt->learning_rate = 0.1f;
    bdna_tensor_t* gbdt_preds = bdna_tensor_create((int64_t[]){num_samples}, 1, BDNA_F32);
    
    // Quick init mock trees
    for (int i = 0; i < 100 * gbdt->nodes_per_tree; i++) {
        gbdt->nodes[i].feature_idx = i % 4;
        gbdt->nodes[i].split_val = (i % 2 == 0) ? 0.1f : 0.0f; // Leaf weight or split threshold
        gbdt->nodes[i].left_child = i + 1;
        gbdt->nodes[i].right_child = i + 2;
        gbdt->nodes[i].is_leaf = (i % 2 == 0);
    }
    
    t0 = get_time_ms();
    for (int k = 0; k < iters; k++) {
        bdna_gbdt_predict(gbdt, batch_x, gbdt_preds);
    }
    t1 = get_time_ms();
    avg_time = (t1 - t0) / iters;
    
    printf("Data size:       %d samples (100 Trees)\n", num_samples);
    printf("Inference Time:  %.4f ms (Average over %d runs)\n", avg_time, iters);
    printf("Latency/Sample:  %.4f us\n", (avg_time*1000.0) / num_samples);
    printf("==================================================\n\n");
    
    bdna_tree_ensemble_destroy(gbdt);
    free(dataset);
    return 0;
}
