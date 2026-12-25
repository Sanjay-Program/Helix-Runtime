#include "../include/bdna.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

double get_time_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (ts.tv_sec * 1000.0) + (ts.tv_nsec / 1000000.0);
}

int main() {
    printf("==============================================================\n");
    printf(" PHASE 68: ADVANCED COMPUTER VISION BENCHMARK\n");
    printf("==============================================================\n\n");

    bdna_allocator_t* alloc = bdna_allocator_create(1024 * 1024 * 256, 0); // 256MB

    // 1024x1024 Image
    int64_t shape_1k[2] = {1024, 1024};
    bdna_tensor_t* img_real = bdna_tensor_create(shape_1k, 2, BDNA_F32);
    bdna_tensor_t* img_imag = bdna_tensor_create(shape_1k, 2, BDNA_F32);
    bdna_tensor_t* dst_real = bdna_tensor_create(shape_1k, 2, BDNA_F32);
    bdna_tensor_t* dst_imag = bdna_tensor_create(shape_1k, 2, BDNA_F32);
    
    bdna_tensor_t* edges = bdna_tensor_create(shape_1k, 2, BDNA_F32);
    
    // Fill with random noise
    for (int i = 0; i < 1024 * 1024; i++) {
        ((float*)img_real->data)[i] = (float)((double)rand() / (double)RAND_MAX);
        ((float*)img_imag->data)[i] = 0.0f;
    }

    int num_iters = 5;

    // 1. 2D Fast Fourier Transform
    printf("1. Benchmarking 2D Fast Fourier Transform (1024x1024)...\n");
    double start_fft = get_time_ms();
    for (int i = 0; i < num_iters; i++) {
        bdna_cv_fft2d_f32(img_real, img_imag, dst_real, dst_imag, 0);
    }
    double end_fft = get_time_ms();
    double time_fft = (end_fft - start_fft) / num_iters;
    printf("   Average Latency: %.2f ms (O(N log N) spectral domain!)\n\n", time_fft);

    // 2. Canny Edge Detection
    printf("2. Benchmarking Native Canny Edge Detection (1024x1024)...\n");
    double start_canny = get_time_ms();
    for (int i = 0; i < num_iters; i++) {
        bdna_cv_canny_edge_f32(img_real, edges, 0.5f, 0.8f);
    }
    double end_canny = get_time_ms();
    double time_canny = (end_canny - start_canny) / num_iters;
    printf("   Average Latency: %.2f ms (Multi-stage Zero-Python pipeline!)\n\n", time_canny);

    printf("==============================================================\n");
    printf("[SUCCESS] The Advanced CV Engine successfully transformed to the spectral domain and executed Canny natively!\n");

    bdna_allocator_destroy(alloc);
    return 0;
}
