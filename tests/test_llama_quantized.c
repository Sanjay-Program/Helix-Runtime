#include "bdna_model.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static int compare_prompt_logits(bdna_model_t* model, int token_id,
                                 size_t vocabulary_size, float* output) {
    bdna_model_memory_stats_t stats;
    bdna_status_t status = bdna_model_prefill(model, &token_id, 1);
    if (status != BDNA_OK ||
        bdna_model_get_logits(model, output, vocabulary_size) != BDNA_OK ||
        bdna_model_get_memory_stats(model, &stats) != BDNA_OK ||
        !stats.quantized) {
        return 0;
    }
    return 1;
}

int main(int argc, char** argv) {
    if (argc != 4) {
        fprintf(stderr,
                "Usage: %s SAFETENSORS CONFIG OUTPUT_BDQ8\n", argv[0]);
        return 2;
    }

    char invalid_path[4096];
    if (snprintf(invalid_path, sizeof(invalid_path), "%s.invalid", argv[3]) >=
        (int)sizeof(invalid_path)) {
        fprintf(stderr, "Output path is too long\n");
        return 2;
    }

    bdna_model_config_t config;
    bdna_status_t status = bdna_model_config_load(argv[2], &config);
    if (status != BDNA_OK) {
        fprintf(stderr, "Unable to load model config: %s\n", bdna_strerror(status));
        return 3;
    }
    config.memory_limit_bytes = UINT64_C(256) * 1024 * 1024;
    if (bdna_model_config_validate(&config) != BDNA_OK) {
        fprintf(stderr, "Reduced Q8 memory budget is invalid\n");
        return 3;
    }

    bdna_model_t* f32 = NULL;
    status = bdna_native_model_load_safetensors_ex(
        argv[1], &config, &f32, NULL, 0);
    if (status != BDNA_ERR_NOMEM || f32) {
        fprintf(stderr, "F32 load unexpectedly passed the reduced memory budget\n");
        bdna_model_destroy(f32);
        return 4;
    }

    bdna_model_t* direct = NULL;
    char error[256];
    status = bdna_native_model_load_safetensors_q8_ex(
        argv[1], &config, &direct, error, sizeof(error));
    if (status != BDNA_OK || !direct) {
        fprintf(stderr, "Q8 Safetensors load failed (%s): %s\n",
                bdna_strerror(status), error);
        return 5;
    }
    bdna_model_memory_stats_t direct_stats;
    status = bdna_model_get_memory_stats(direct, &direct_stats);
    if (status != BDNA_OK || !direct_stats.quantized ||
        direct_stats.weight_count != 272 ||
        direct_stats.weight_bytes >= UINT64_C(538060032) / 3) {
        fprintf(stderr, "Q8 model storage did not meet the compactness checks\n");
        bdna_model_destroy(direct);
        return 6;
    }

    float* direct_logits = (float*)malloc(
        (size_t)config.vocabulary_size * sizeof(*direct_logits));
    if (!direct_logits ||
        !compare_prompt_logits(direct, 19556,
                               (size_t)config.vocabulary_size, direct_logits)) {
        fprintf(stderr, "Direct Q8 inference failed\n");
        free(direct_logits);
        bdna_model_destroy(direct);
        return 7;
    }
    status = bdna_model_save_q8(direct, argv[3]);
    bdna_model_destroy(direct);
    if (status != BDNA_OK) {
        fprintf(stderr, "Q8 serialization failed: %s\n", bdna_strerror(status));
        free(direct_logits);
        return 8;
    }
    bdna_model_config_t serialized_config = config;
    snprintf(serialized_config.weight_format,
             sizeof(serialized_config.weight_format), "BDQ8");
    if (bdna_model_config_validate(&serialized_config) != BDNA_OK) {
        remove(argv[3]);
        free(direct_logits);
        fprintf(stderr, "BDQ8 model config is invalid\n");
        return 9;
    }

    struct stat checkpoint;
    if (stat(argv[3], &checkpoint) != 0 ||
        (uint64_t)checkpoint.st_size < direct_stats.weight_bytes) {
        fprintf(stderr, "Serialized Q8 file size is invalid\n");
        remove(argv[3]);
        free(direct_logits);
        return 9;
    }
    bdna_model_t* restored = NULL;
    status = bdna_native_model_load_q8_ex(
        argv[3], &serialized_config, &restored, error, sizeof(error));
    if (status != BDNA_OK || !restored) {
        fprintf(stderr, "Q8 deserialization failed (%s): %s\n",
                bdna_strerror(status), error);
        remove(argv[3]);
        free(direct_logits);
        return 10;
    }
    float* restored_logits = (float*)malloc(
        (size_t)config.vocabulary_size * sizeof(*restored_logits));
    bdna_model_memory_stats_t restored_stats;
    if (!restored_logits ||
        !compare_prompt_logits(restored, 19556,
                               (size_t)config.vocabulary_size,
                               restored_logits) ||
        bdna_model_get_memory_stats(restored, &restored_stats) != BDNA_OK ||
        restored_stats.weight_bytes != direct_stats.weight_bytes ||
        memcmp(direct_logits, restored_logits,
               (size_t)config.vocabulary_size * sizeof(*direct_logits)) != 0) {
        fprintf(stderr, "Q8 serialization round-trip changed model inference\n");
        free(restored_logits);
        bdna_model_destroy(restored);
        remove(argv[3]);
        free(direct_logits);
        return 11;
    }
    bdna_model_destroy(restored);
    free(restored_logits);
    free(direct_logits);

    FILE* invalid = fopen(invalid_path, "wb");
    if (!invalid) {
        remove(invalid_path);
        remove(argv[3]);
        fprintf(stderr, "Unable to create malformed Q8 test file\n");
        return 12;
    }
    int invalid_written = fwrite("BAD!", 1, 4, invalid) == 4;
    int invalid_closed = fclose(invalid) == 0;
    if (!invalid_written || !invalid_closed) {
        remove(invalid_path);
        remove(argv[3]);
        fprintf(stderr, "Unable to create malformed Q8 test file\n");
        return 12;
    }
    status = bdna_native_model_load_q8_ex(
        invalid_path, &config, &restored, error, sizeof(error));
    remove(invalid_path);
    remove(argv[3]);
    if (status != BDNA_ERR_CORRUPT || restored) {
        bdna_model_destroy(restored);
        fprintf(stderr, "Malformed Q8 file was not rejected\n");
        return 13;
    }

    printf("Q8 storage, serialization, round-trip inference, and malformed-header checks passed\n");
    return 0;
}
