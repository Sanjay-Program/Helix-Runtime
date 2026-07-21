#include "bdna.h"
#include <stdio.h>
#include <stdlib.h>
#include <assert.h>

void square_task(int start, int end, void* arg) {
    float* arr = (float*)arg;
    for (int i = start; i < end; i++) {
        arr[i] = arr[i] * arr[i];
    }
}

int main() {
    printf("Testing BDNA Thread Pool...\n");
    
    assert(bdna_threadpool_init(4) == BDNA_OK);
    
    int N = 1000;
    float* data = (float*)malloc(N * sizeof(float));
    for (int i = 0; i < N; i++) {
        data[i] = (float)i;
    }
    
    bdna_parallel_for(0, N, square_task, data);
    
    for (int i = 0; i < N; i++) {
        float expected = (float)(i * i);
        if (data[i] != expected) {
            printf("Error at index %d: expected %f, got %f\n", i, expected, data[i]);
            return 1;
        }
    }
    
    bdna_threadpool_shutdown();
    
    printf("BDNA Thread Pool test PASSED\n");
    free(data);
    return 0;
}
