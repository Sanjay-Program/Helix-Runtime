#include "bdna_model.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define KV_DECODE_STEPS 8

static int finite_f32(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return (bits & UINT32_C(0x7f800000)) != UINT32_C(0x7f800000);
}

static int greedy_token(const float* logits, int vocabulary_size) {
    int best = 0;
    for (int i = 0; i < vocabulary_size; i++) {
        if (!finite_f32(logits[i])) return -1;
        if (logits[i] > logits[best]) best = i;
    }
    return best;
}

static int write_prompt_result(FILE* output, bdna_model_t* model,
                               bdna_model_tokenizer_t* tokenizer,
                               const char* text, int vocabulary_size,
                               int context_length) {
    int* tokens = (int*)malloc((size_t)context_length * sizeof(int));
    float* logits = (float*)malloc((size_t)vocabulary_size * sizeof(float));
    if (!tokens || !logits) {
        free(tokens);
        free(logits);
        return 0;
    }

    size_t token_count = 0;
    size_t decoded_size = 0;
    uint8_t* decoded_bytes = NULL;
    uint32_t serialized_count;
    int next_token = -1;
    int ok = bdna_model_tokenizer_encode(
            tokenizer, text, tokens, (size_t)context_length, &token_count) == BDNA_OK &&
        token_count > 0 && token_count <= (size_t)context_length &&
        token_count <= UINT32_MAX &&
        bdna_model_tokenizer_decode_bytes(tokenizer, tokens, token_count,
            &decoded_bytes, &decoded_size) == BDNA_OK &&
        decoded_size == strlen(text) &&
        memcmp(decoded_bytes, text, decoded_size) == 0;
    free(decoded_bytes);
    serialized_count = (uint32_t)token_count;
    ok = ok && bdna_model_reset(model) == BDNA_OK &&
        bdna_model_prefill(model, tokens, token_count) == BDNA_OK &&
        bdna_model_get_logits(model, logits, (size_t)vocabulary_size) == BDNA_OK;

    if (ok) {
        next_token = greedy_token(logits, vocabulary_size);
        ok = next_token >= 0;
    }
    ok = ok && fwrite(&serialized_count, sizeof(serialized_count), 1, output) == 1 &&
        fwrite(tokens, sizeof(int), token_count, output) == token_count &&
        fwrite(logits, sizeof(float), (size_t)vocabulary_size, output) ==
            (size_t)vocabulary_size &&
        fwrite(&next_token, sizeof(next_token), 1, output) == 1;

    if (ok) {
        size_t decode_steps = (size_t)context_length - token_count;
        if (decode_steps > KV_DECODE_STEPS) decode_steps = KV_DECODE_STEPS;
        uint32_t serialized_decode_steps = (uint32_t)decode_steps;
        ok = fwrite(&serialized_decode_steps, sizeof(serialized_decode_steps),
                    1, output) == 1;
        for (size_t step = 0; step < decode_steps && ok; step++) {
            int decoded_token = -1;
            ok = bdna_model_decode(model, next_token, &decoded_token) == BDNA_OK &&
                bdna_model_get_logits(model, logits,
                                      (size_t)vocabulary_size) == BDNA_OK;
            if (!ok) break;
            int expected_token = greedy_token(logits, vocabulary_size);
            ok = expected_token >= 0 && decoded_token == expected_token &&
                fwrite(logits, sizeof(float), (size_t)vocabulary_size, output) ==
                    (size_t)vocabulary_size &&
                fwrite(&decoded_token, sizeof(decoded_token), 1, output) == 1;
            next_token = decoded_token;
        }
    }

    free(tokens);
    free(logits);
    return ok;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s WEIGHTS OUTPUT PROMPT [PROMPT ...]\n", argv[0]);
        return 2;
    }

    bdna_model_config_t config;
    if (bdna_model_config_tinystories_byte_gpt(&config) != BDNA_OK) return 3;
    bdna_model_t* model = NULL;
    char load_error[192];
    bdna_status_t load_status = bdna_native_model_load_safetensors_ex(
        argv[1], &config, &model, load_error, sizeof(load_error));
    if (load_status != BDNA_OK || !model) {
        fprintf(stderr, "Unable to load TinyStories model (%s): %s\n",
                bdna_strerror(load_status), load_error);
        return 4;
    }
    bdna_model_tokenizer_t* tokenizer = bdna_model_tokenizer_byte_level_create();
    if (!tokenizer) {
        bdna_model_destroy(model);
        return 5;
    }
    FILE* output = fopen(argv[2], "wb");
    if (!output) {
        bdna_model_tokenizer_destroy(tokenizer);
        bdna_model_destroy(model);
        return 6;
    }

    int ok = 1;
    for (int i = 3; i < argc && ok; i++) {
        ok = write_prompt_result(output, model, tokenizer, argv[i],
                                 config.vocabulary_size, config.context_length);
    }
    if (fclose(output) != 0) ok = 0;
    bdna_model_tokenizer_destroy(tokenizer);
    bdna_model_destroy(model);
    if (!ok) {
        fprintf(stderr, "TinyStories prompt inference or result serialization failed\n");
        return 7;
    }
    return 0;
}
