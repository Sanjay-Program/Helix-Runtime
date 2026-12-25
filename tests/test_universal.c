#include "bdna.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

int main() {
    bdna_init();
    bdna_threadpool_init(4);
    
    printf("Testing Universal AI Operations...\n");

    // 1. Test SiLU / GELU
    printf("Testing Activations...\n");
    float x_data[4] = {-1.0f, 0.0f, 1.0f, 2.0f};
    float y_data[4] = {0};
    
    // Using fast scalar first to verify logic
    for(int i=0; i<4; i++) y_data[i] = bdna_fast_siluf(x_data[i]);
    printf("SiLU(-1,0,1,2): %.3f, %.3f, %.3f, %.3f\n", y_data[0], y_data[1], y_data[2], y_data[3]);
    
    for(int i=0; i<4; i++) y_data[i] = bdna_fast_geluf(x_data[i]);
    printf("GELU(-1,0,1,2): %.3f, %.3f, %.3f, %.3f\n", y_data[0], y_data[1], y_data[2], y_data[3]);

    // 2. Test Embedding Lookup
    printf("\nTesting Embeddings...\n");
    bdna_layer_t* emb = bdna_layer_embedding(10, 8, BDNA_F32); // vocab 10, dim 8
    int32_t tokens[2] = {3, 7};
    bdna_tensor_t* in_toks = bdna_tensor_create((int64_t[]){2}, 1, BDNA_I4); // just generic struct wrapper
    in_toks->data = tokens; // cheat mapping for test
    
    bdna_tensor_t* out_emb = bdna_layer_forward(emb, in_toks);
    if(out_emb) printf("Embedding layer succeeded.\n");

    // 3. Test Graph IR with universal ops
    printf("\nTesting Universal Graph IR...\n");
    bdna_allocator_t* arena = bdna_allocator_create(1024*1024, 0);
    bdna_graph_t* g = bdna_graph_create(arena);
    
    bdna_value_t* v_in = bdna_graph_value(g, (int64_t[]){1, 4}, 2, BDNA_F32, "input");
    bdna_value_t* v_gelu = bdna_graph_gelu(g, v_in);
    bdna_value_t* v_silu = bdna_graph_silu(g, v_gelu);
    (void)v_silu;
    
    if(bdna_graph_compute(g) == BDNA_OK) {
        printf("Universal Graph compute succeeded!\n");
    }

    bdna_allocator_destroy(arena);
    bdna_threadpool_shutdown();
    return 0;
}
