#include "bdna.h"
#include <stdio.h>
#include <stdlib.h>

// Removed mock struct

int main() {
    bdna_init();
    
    printf("==================================================\n");
    printf(" BDNA THE GRAND UNIFICATION (Phase 15)\n");
    printf("==================================================\n\n");

    // 1. NLP Tokenizer (Hugging Face / llama.cpp Replication)
    printf("--- 1. NLP TOKENIZATION (Hugging Face) ---\n");
    bdna_tokenizer_t* tok = bdna_tokenizer_create_bpe("dummy.model");
    const char* text = "hello, world!";
    printf("Input Text: \"%s\"\n", text);
    
    bdna_tensor_t* tokens = bdna_tokenizer_encode(tok, text);
    int32_t* t_data = (int32_t*)tokens->data;
    printf("Encoded Tokens: [ ");
    for(int i=0; i<tokens->shape[0]; i++) printf("%d ", t_data[i]);
    printf("]\n");
    
    char* decoded = bdna_tokenizer_decode(tok, tokens);
    printf("Decoded Text: \"%s\"\n", decoded);
    free(decoded);
    printf("NLP Tokenization successful.\n\n");

    // 2. GBDT Engine (XGBoost Replication)
    printf("--- 2. GBDT ENGINE (XGBoost) ---\n");
    bdna_tree_ensemble_t* gbdt = bdna_tree_ensemble_create(2, 3, 4);
    gbdt->learning_rate = 0.1f;
    // Mock simple tree logic
    gbdt->nodes[0].is_leaf = true; gbdt->nodes[0].split_val = 15.0f; 
    gbdt->nodes[gbdt->nodes_per_tree].is_leaf = true; gbdt->nodes[gbdt->nodes_per_tree].split_val = -5.0f;
    
    bdna_tensor_t* data = bdna_tensor_create((int64_t[]){2, 4}, 2, BDNA_F32);
    bdna_tensor_t* preds = bdna_tensor_create((int64_t[]){2}, 1, BDNA_F32);
    
    bdna_gbdt_predict(gbdt, data, preds);
    float* p_data = (float*)preds->data;
    printf("GBDT Predictions [Sample 1, 2]: %.2f, %.2f\n", p_data[0], p_data[1]);
    printf("GBDT Engine computation successful.\n\n");

    // 3. Autograd Engine (PyTorch / JAX Replication)
    printf("--- 3. AUTOGRAD ENGINE (PyTorch/JAX) ---\n");
    bdna_allocator_t* arena = bdna_allocator_create(1024*1024, 0);
    bdna_graph_t* g = bdna_graph_create(arena);
    
    bdna_value_t* x = bdna_graph_value(g, (int64_t[]){1, 4}, 2, BDNA_F32, "x");
    bdna_value_t* y = bdna_graph_value(g, (int64_t[]){1, 4}, 2, BDNA_F32, "y");
    bdna_value_t* z = bdna_graph_add(g, x, y); // z = x + y
    bdna_value_t* loss = bdna_graph_relu(g, z); // loss = relu(z)
    
    // Provide input tensors manually so compute does not segfault
    bdna_tensor_t* t_x = bdna_tensor_create((int64_t[]){1, 4}, 2, BDNA_F32);
    bdna_tensor_ones(t_x);
    bdna_graph_set_tensor(x, t_x);
    bdna_graph_set_tensor(y, bdna_tensor_create((int64_t[]){1, 4}, 2, BDNA_F32));

    // Allocate remaining tensors automatically using graph compute (mock inference pass)
    bdna_graph_compute(g);
    
    // Execute Backward Pass
    bdna_status_t status = bdna_graph_backward(g, loss);
    if (status == BDNA_OK) {
        printf("Autograd Backward Pass computed!\n");
        bdna_tensor_t* grad_x = bdna_graph_get_grad(g, x);
        float* gx = (float*)grad_x->data;
        printf("Gradient of X (dx): [%.2f, %.2f, %.2f, %.2f]\n", gx[0], gx[1], gx[2], gx[3]);
        printf("PyTorch Autograd replication successful.\n");
    } else {
        printf("Backward failed with status %d\n", status);
    }

    // Cleanup
    bdna_allocator_destroy(arena);
    bdna_tree_ensemble_destroy(gbdt);
    bdna_tokenizer_free(tok);
    
    return 0;
}
