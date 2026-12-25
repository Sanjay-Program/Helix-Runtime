#define _POSIX_C_SOURCE 200809L
#include "bdna_model.h"
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>

static double monotonic_seconds(void) {
    struct timespec time;
    if (clock_gettime(CLOCK_MONOTONIC, &time) != 0) return 0.0;
    return (double)time.tv_sec + (double)time.tv_nsec / 1e9;
}

static int parse_token_id(const char* text, int vocabulary_size, int* token_id) {
    errno = 0;
    char* end = NULL;
    long value = strtol(text, &end, 10);
    if (errno || end == text || *end || value < 0 ||
        value >= vocabulary_size) return 0;
    *token_id = (int)value;
    return 1;
}

static int write_logits(FILE* output, const float* logits, size_t count) {
    for (size_t i = 0; i < count; i++) {
        if (!isfinite(logits[i])) return 0;
    }
    return fwrite(logits, sizeof(*logits), count, output) == count;
}

static int argmax(const float* logits, size_t count) {
    size_t best = 0;
    for (size_t i = 1; i < count; i++) {
        if (logits[i] > logits[best]) best = i;
    }
    return (int)best;
}

int main(int argc, char** argv) {
    if (argc == 4 && strcmp(argv[1], "--tokenize") == 0) {
        bdna_model_tokenizer_t* tokenizer =
            bdna_model_tokenizer_load_huggingface(argv[2]);
        if (!tokenizer) {
            fprintf(stderr, "Unable to load Hugging Face tokenizer JSON\n");
            return 10;
        }
        size_t capacity = strlen(argv[3]) + 1;
        int* token_ids = (int*)malloc(capacity * sizeof(*token_ids));
        size_t token_count = 0;
        bdna_status_t status = token_ids
            ? bdna_model_tokenizer_encode(tokenizer, argv[3], token_ids,
                                          capacity, &token_count)
            : BDNA_ERR_NOMEM;
        char* decoded = NULL;
        if (status == BDNA_OK) {
            status = bdna_model_tokenizer_decode(tokenizer, token_ids,
                                                 token_count, &decoded);
        }
        if (status == BDNA_OK && strcmp(decoded, argv[3]) != 0) {
            status = BDNA_ERR_CORRUPT;
        }
        if (status != BDNA_OK) {
            fprintf(stderr, "Native tokenizer failed: %s\n", bdna_strerror(status));
            bdna_model_string_free(decoded);
            free(token_ids);
            bdna_model_tokenizer_destroy(tokenizer);
            return 11;
        }
        for (size_t i = 0; i < token_count; i++) {
            printf("%s%d", i ? " " : "", token_ids[i]);
        }
        putchar('\n');
        bdna_model_string_free(decoded);
        free(token_ids);
        bdna_model_tokenizer_destroy(tokenizer);
        return 0;
    }
    if (argc < 5) {
        fprintf(stderr,
                "Usage: %s WEIGHTS CONFIG OUTPUT [--q8] TOKEN_ID [TOKEN_ID ...]\n",
                argv[0]);
        return 2;
    }

    bdna_model_config_t config;
    bdna_status_t status = bdna_model_config_load(argv[2], &config);
    if (status != BDNA_OK) {
        fprintf(stderr, "Unable to load model configuration: %s\n",
                bdna_strerror(status));
        return 3;
    }
    int quantized = strcmp(argv[4], "--q8") == 0;
    int first_token = quantized ? 5 : 4;
    if (first_token >= argc) {
        fprintf(stderr, "At least one prompt token is required\n");
        return 2;
    }
    size_t prompt_count = (size_t)(argc - first_token);
    if (prompt_count + 4 > (size_t)config.context_length) {
        fprintf(stderr, "Prompt and decode exceed configured context\n");
        return 4;
    }
    int* token_ids = (int*)malloc(prompt_count * sizeof(*token_ids));
    float* logits = (float*)malloc((size_t)config.vocabulary_size *
                                   sizeof(*logits));
    float* prompt_final_logits = (float*)malloc(
        (size_t)config.vocabulary_size * sizeof(*prompt_final_logits));
    if (!token_ids || !logits || !prompt_final_logits) {
        fprintf(stderr, "Unable to allocate parity harness buffers\n");
        free(prompt_final_logits);
        free(logits);
        free(token_ids);
        return 5;
    }
    for (size_t i = 0; i < prompt_count; i++) {
        if (!parse_token_id(argv[i + first_token], config.vocabulary_size,
                            &token_ids[i])) {
            fprintf(stderr, "Invalid token ID: %s\n", argv[i + first_token]);
            free(prompt_final_logits);
            free(logits);
            free(token_ids);
            return 6;
        }
    }

    bdna_model_t* model = NULL;
    char load_error[256];
    double load_start = monotonic_seconds();
    status = quantized
        ? bdna_native_model_load_safetensors_q8_ex(
              argv[1], &config, &model, load_error, sizeof(load_error))
        : bdna_native_model_load_safetensors_ex(
              argv[1], &config, &model, load_error, sizeof(load_error));
    double load_seconds = monotonic_seconds() - load_start;
    if (status != BDNA_OK || !model) {
        fprintf(stderr, "Unable to load Llama checkpoint (%s): %s\n",
                bdna_strerror(status), load_error);
        free(prompt_final_logits);
        free(logits);
        free(token_ids);
        return 7;
    }

    FILE* output = fopen(argv[3], "wb");
    if (!output) {
        fprintf(stderr, "Unable to open parity output file\n");
        bdna_model_destroy(model);
        free(prompt_final_logits);
        free(logits);
        free(token_ids);
        return 8;
    }

    const uint32_t output_header[] = {
        (uint32_t)prompt_count, (uint32_t)config.vocabulary_size, 4
    };
    int ok = fwrite("BDLL", 1, 4, output) == 4 &&
             fwrite(output_header, sizeof(output_header[0]), 3, output) == 3;
    double prefill_seconds = 0.0;
    for (size_t i = 0; i < prompt_count && ok; i++) {
        double operation_start = monotonic_seconds();
        status = bdna_model_prefill(model, &token_ids[i], 1);
        prefill_seconds += monotonic_seconds() - operation_start;
        ok = status == BDNA_OK &&
             bdna_model_get_logits(model, logits,
                                   (size_t)config.vocabulary_size) == BDNA_OK &&
             write_logits(output, logits, (size_t)config.vocabulary_size);
    }
    if (ok) {
        memcpy(prompt_final_logits, logits,
               (size_t)config.vocabulary_size * sizeof(*logits));
    }

    double decode_seconds = 0.0;
    for (uint32_t step = 0; step < 4 && ok; step++) {
        int next_token = -1;
        double operation_start = monotonic_seconds();
        status = bdna_model_decode(model,
                                   argmax(logits,
                                          (size_t)config.vocabulary_size),
                                   &next_token);
        decode_seconds += monotonic_seconds() - operation_start;
        ok = status == BDNA_OK &&
             bdna_model_get_logits(model, logits,
                                   (size_t)config.vocabulary_size) == BDNA_OK &&
             fwrite(&next_token, sizeof(next_token), 1, output) == 1 &&
             write_logits(output, logits, (size_t)config.vocabulary_size);
    }
    if (ok) {
        status = bdna_model_reset(model);
        if (status == BDNA_OK) {
            status = bdna_model_prefill(model, token_ids, prompt_count);
        }
        if (status == BDNA_OK) {
            status = bdna_model_get_logits(
                model, logits, (size_t)config.vocabulary_size);
        }
        ok = status == BDNA_OK &&
             memcmp(prompt_final_logits, logits,
                    (size_t)config.vocabulary_size * sizeof(*logits)) == 0;
        if (ok) {
            status = bdna_model_reset(model);
            size_t over_context_count = (size_t)config.context_length + 1;
            int* over_context_ids = (int*)calloc(
                over_context_count, sizeof(*over_context_ids));
            if (!over_context_ids) {
                status = BDNA_ERR_NOMEM;
            } else if (status == BDNA_OK) {
                status = bdna_model_prefill(model, over_context_ids,
                                            over_context_count);
            }
            ok = status == BDNA_ERR_SHAPE;
            free(over_context_ids);
        }
    }
    if (fclose(output) != 0) ok = 0;
    if (getenv("BDNA_BENCHMARK")) {
        struct rusage usage;
        if (getrusage(RUSAGE_SELF, &usage) == 0) {
            fprintf(stderr,
                    "BDNA_BENCHMARK load_ms=%.3f prefill_tokens=%zu "
                    "prefill_ms=%.3f decode_steps=4 decode_ms=%.3f "
                    "peak_rss_kib=%ld\n",
                    load_seconds * 1000.0, prompt_count,
                    prefill_seconds * 1000.0, decode_seconds * 1000.0,
                    usage.ru_maxrss);
        }
    }
    if (!ok) {
        fprintf(stderr, "Llama parity, reset, or context-boundary check failed: %s\n",
                bdna_strerror(status));
    }

    bdna_model_destroy(model);
    free(prompt_final_logits);
    free(logits);
    free(token_ids);
    return ok ? 0 : 9;
}
