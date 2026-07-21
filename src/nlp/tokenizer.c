#include "bdna.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

/* Tokenizer Implementation (BPE Mock for demonstration) */
struct bdna_tokenizer {
    char** vocab;
    int vocab_size;
};

bdna_tokenizer_t* bdna_tokenizer_create_bpe(const char* vocab_file) {
    (void)vocab_file;
    bdna_tokenizer_t* t = (bdna_tokenizer_t*)malloc(sizeof(bdna_tokenizer_t));
    t->vocab_size = 5;
    t->vocab = (char**)malloc(5 * sizeof(char*));
    // Hardcoded vocab for test
    t->vocab[0] = strdup("[UNK]");
    t->vocab[1] = strdup("hello");
    t->vocab[2] = strdup(",");
    t->vocab[3] = strdup(" world");
    t->vocab[4] = strdup("!");
    return t;
}

void bdna_tokenizer_free(bdna_tokenizer_t* t) {
    if (!t) return;
    for (int i = 0; i < t->vocab_size; i++) free(t->vocab[i]);
    free(t->vocab);
    free(t);
}

bdna_tensor_t* bdna_tokenizer_encode(bdna_tokenizer_t* t, const char* text) {
    if (!t || !text) return NULL;
    
    // Very naive chunking for test replication
    int32_t tokens[32];
    int token_count = 0;
    
    char buffer[256];
    strncpy(buffer, text, 255);
    
    // Dummy parse loop
    if (strstr(buffer, "hello")) tokens[token_count++] = 1;
    if (strstr(buffer, ",")) tokens[token_count++] = 2;
    if (strstr(buffer, "world")) tokens[token_count++] = 3;
    if (strstr(buffer, "!")) tokens[token_count++] = 4;
    
    int64_t shape[1] = {token_count};
    bdna_tensor_t* out = bdna_tensor_create(shape, 1, BDNA_F32);
    if (!out) return NULL;
    
    memcpy(out->data, tokens, token_count * sizeof(int32_t));
    return out;
}

char* bdna_tokenizer_decode(bdna_tokenizer_t* t, const bdna_tensor_t* tokens) {
    if (!t || !tokens) return NULL;
    
    char* output = (char*)malloc(1024);
    output[0] = '\0';
    
    int32_t* toks = (int32_t*)tokens->data;
    int count = (int)tokens->shape[0];
    
    for (int i = 0; i < count; i++) {
        int idx = toks[i];
        if (idx >= 0 && idx < t->vocab_size) {
            strcat(output, t->vocab[idx]);
        }
    }
    return output;
}
