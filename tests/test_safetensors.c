#define _POSIX_C_SOURCE 200809L
#include "bdna_model.h"
#include <ctype.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int rejects_header(const char* json, const uint8_t* tensor_data,
                          size_t tensor_bytes, bdna_status_t expected_status) {
    char path[] = "/tmp/bdna-safetensors-invalid-XXXXXX";
    int descriptor = mkstemp(path);
    if (descriptor < 0) return 0;
    FILE* file = fdopen(descriptor, "wb");
    if (!file) {
        close(descriptor);
        unlink(path);
        return 0;
    }

    size_t json_size = strlen(json);
    size_t header_size = (json_size + 7U) & ~(size_t)7U;
    char* header = (char*)malloc(header_size);
    if (!header) {
        fclose(file);
        unlink(path);
        return 0;
    }
    memset(header, ' ', header_size);
    memcpy(header, json, json_size);
    uint64_t serialized_header_size = header_size;
    int ok = fwrite(&serialized_header_size, sizeof(serialized_header_size),
                    1, file) == 1 &&
        fwrite(header, 1, header_size, file) == header_size &&
        (!tensor_bytes || fwrite(tensor_data, 1, tensor_bytes, file) == tensor_bytes);
    if (fclose(file) != 0) ok = 0;
    free(header);
    if (!ok) {
        unlink(path);
        return 0;
    }

    bdna_model_config_t config;
    bdna_model_t* model = NULL;
    char error_message[160];
    ok = bdna_model_config_tinystories_byte_gpt(&config) == BDNA_OK;
    bdna_status_t status = BDNA_ERR_INVALID;
    if (ok) {
        status = bdna_native_model_load_safetensors_ex(
            path, &config, &model, error_message, sizeof(error_message));
    }
    unlink(path);
    if (model) bdna_model_destroy(model);
    return ok && !model && status == expected_status && error_message[0] != '\0';
}

static int config_text_has_status(const char* text,
                                  bdna_status_t expected_status) {
    char path[] = "/tmp/bdna-model-config-invalid-XXXXXX";
    int descriptor = mkstemp(path);
    if (descriptor < 0) return 0;
    FILE* file = fdopen(descriptor, "wb");
    if (!file) {
        close(descriptor);
        unlink(path);
        return 0;
    }
    int ok = fwrite(text, 1, strlen(text), file) == strlen(text);
    if (fclose(file) != 0) ok = 0;
    bdna_model_config_t config;
    bdna_status_t status = ok
        ? bdna_model_config_load(path, &config) : BDNA_ERR_IO;
    unlink(path);
    return ok && status == expected_status;
}

static int valid_llama_json_config(void) {
    const char* text =
        "{\"model_type\":\"llama\",\"vocab_size\":64,"
        "\"hidden_size\":8,\"intermediate_size\":16,"
        "\"num_hidden_layers\":1,\"num_attention_heads\":2,"
        "\"bos_token_id\":1,\"eos_token_id\":2,"
        "\"max_position_embeddings\":32}";
    char path[] = "/tmp/bdna-model-config-valid-XXXXXX";
    int descriptor = mkstemp(path);
    if (descriptor < 0) return 0;
    FILE* file = fdopen(descriptor, "wb");
    if (!file) {
        close(descriptor);
        unlink(path);
        return 0;
    }
    int ok = fwrite(text, 1, strlen(text), file) == strlen(text);
    if (fclose(file) != 0) ok = 0;
    bdna_model_config_t config;
    bdna_status_t status = ok
        ? bdna_model_config_load(path, &config) : BDNA_ERR_IO;
    unlink(path);
    return ok && status == BDNA_OK &&
           strcmp(config.architecture, "llama-hf-f32-v1") == 0 &&
           strcmp(config.weight_format, "safetensors") == 0 &&
           config.vocabulary_size == 64 && config.head_dim == 4 &&
           config.num_key_value_heads == 2 && config.context_length == 32;
}

static int rejects_nonfinite_weight(const char* source_path) {
    FILE* source = fopen(source_path, "rb");
    if (!source) return 0;
    uint64_t header_size;
    if (fread(&header_size, sizeof(header_size), 1, source) != 1 ||
        header_size == 0 || header_size > 16U * 1024U * 1024U) {
        fclose(source);
        return 0;
    }
    uint8_t* header = (uint8_t*)malloc((size_t)header_size);
    if (!header || fread(header, 1, (size_t)header_size, source) != header_size) {
        free(header);
        fclose(source);
        return 0;
    }

    char path[] = "/tmp/bdna-safetensors-nonfinite-XXXXXX";
    int descriptor = mkstemp(path);
    FILE* destination = descriptor >= 0 ? fdopen(descriptor, "wb") : NULL;
    if (!destination) {
        if (descriptor >= 0) close(descriptor);
        free(header);
        fclose(source);
        return 0;
    }
    uint32_t nan_bits = UINT32_C(0x7fc00000);
    int ok = fwrite(&header_size, sizeof(header_size), 1, destination) == 1 &&
        fwrite(header, 1, (size_t)header_size, destination) == header_size &&
        fwrite(&nan_bits, sizeof(nan_bits), 1, destination) == 1;
    free(header);

    if (fseek(source, (long)(8 + header_size + sizeof(nan_bits)), SEEK_SET) != 0) {
        ok = 0;
    } else {
        uint8_t buffer[65536];
        size_t bytes_read;
        while ((bytes_read = fread(buffer, 1, sizeof(buffer), source)) > 0) {
            if (fwrite(buffer, 1, bytes_read, destination) != bytes_read) {
                ok = 0;
                break;
            }
        }
        if (ferror(source)) ok = 0;
    }
    if (fclose(source) != 0) ok = 0;
    if (fclose(destination) != 0) ok = 0;
    if (!ok) {
        unlink(path);
        return 0;
    }

    bdna_model_config_t config;
    bdna_model_config_tinystories_byte_gpt(&config);
    bdna_model_t* model = bdna_native_model_load_safetensors(path, &config);
    unlink(path);
    if (model) bdna_model_destroy(model);
    return model == NULL;
}

static int rejects_missing_root_close(const char* source_path) {
    FILE* source = fopen(source_path, "rb");
    if (!source || fseek(source, 0, SEEK_END) != 0) {
        if (source) fclose(source);
        return 0;
    }
    long file_size = ftell(source);
    if (file_size < 8 || fseek(source, 0, SEEK_SET) != 0) {
        fclose(source);
        return 0;
    }
    uint64_t header_size;
    if (fread(&header_size, sizeof(header_size), 1, source) != 1 ||
        header_size == 0 || header_size > (uint64_t)file_size - 8 ||
        header_size > 16U * 1024U * 1024U) {
        fclose(source);
        return 0;
    }
    char* header = (char*)malloc((size_t)header_size);
    if (!header || fread(header, 1, (size_t)header_size, source) != header_size) {
        free(header);
        fclose(source);
        return 0;
    }
    size_t root_close = (size_t)header_size;
    while (root_close > 0 && isspace((unsigned char)header[root_close - 1])) {
        root_close--;
    }
    if (root_close == 0 || header[root_close - 1] != '}') {
        free(header);
        fclose(source);
        return 0;
    }
    header[root_close - 1] = ' ';

    char path[] = "/tmp/bdna-safetensors-unclosed-XXXXXX";
    int descriptor = mkstemp(path);
    FILE* destination = descriptor >= 0 ? fdopen(descriptor, "wb") : NULL;
    if (!destination) {
        if (descriptor >= 0) close(descriptor);
        free(header);
        fclose(source);
        return 0;
    }
    int ok = fwrite(&header_size, sizeof(header_size), 1, destination) == 1 &&
        fwrite(header, 1, (size_t)header_size, destination) == header_size;
    free(header);
    uint8_t buffer[65536];
    size_t bytes_read;
    while (ok && (bytes_read = fread(buffer, 1, sizeof(buffer), source)) > 0) {
        if (fwrite(buffer, 1, bytes_read, destination) != bytes_read) ok = 0;
    }
    if (ferror(source)) ok = 0;
    if (fclose(source) != 0) ok = 0;
    if (fclose(destination) != 0) ok = 0;
    if (!ok) {
        unlink(path);
        return 0;
    }

    bdna_model_config_t config;
    bdna_model_config_tinystories_byte_gpt(&config);
    bdna_model_t* model = bdna_native_model_load_safetensors(path, &config);
    unlink(path);
    if (model) bdna_model_destroy(model);
    return model == NULL;
}

static int rejects_nonfinite_logits(const char* source_path) {
    FILE* source = fopen(source_path, "rb");
    if (!source || fseek(source, 0, SEEK_END) != 0) {
        if (source) fclose(source);
        return 0;
    }
    long file_size = ftell(source);
    if (file_size < 8 || fseek(source, 0, SEEK_SET) != 0) {
        fclose(source);
        return 0;
    }
    uint64_t header_size;
    if (fread(&header_size, sizeof(header_size), 1, source) != 1 ||
        header_size == 0 || header_size > (uint64_t)file_size - 8 ||
        header_size > 16U * 1024U * 1024U) {
        fclose(source);
        return 0;
    }
    char* header = (char*)malloc((size_t)header_size);
    if (!header || fread(header, 1, (size_t)header_size, source) != header_size) {
        free(header);
        fclose(source);
        return 0;
    }

    char path[] = "/tmp/bdna-safetensors-overflow-logits-XXXXXX";
    int descriptor = mkstemp(path);
    FILE* destination = descriptor >= 0 ? fdopen(descriptor, "wb") : NULL;
    if (!destination) {
        if (descriptor >= 0) close(descriptor);
        free(header);
        fclose(source);
        return 0;
    }
    uint64_t tensor_data_offset = 8 + header_size;
    uint64_t tensor_data_size = (uint64_t)file_size - tensor_data_offset;
    if (tensor_data_size % sizeof(uint32_t) != 0) {
        free(header);
        fclose(source);
        fclose(destination);
        unlink(path);
        return 0;
    }
    int ok = fwrite(&header_size, sizeof(header_size), 1, destination) == 1 &&
        fwrite(header, 1, (size_t)header_size, destination) == header_size;
    free(header);
    uint32_t buffer[65536 / sizeof(uint32_t)];
    for (size_t i = 0; i < sizeof(buffer) / sizeof(buffer[0]); i++) {
        buffer[i] = UINT32_C(0x7f7fffff);
    }
    uint64_t remaining = tensor_data_size;
    while (ok && remaining) {
        size_t chunk = remaining < sizeof(buffer)
            ? (size_t)remaining : sizeof(buffer);
        if (fwrite(buffer, 1, chunk, destination) != chunk) {
            ok = 0;
            break;
        }
        remaining -= chunk;
    }
    if (fclose(source) != 0) ok = 0;
    if (fclose(destination) != 0) ok = 0;
    if (!ok) {
        unlink(path);
        return 0;
    }

    bdna_model_config_t config;
    bdna_model_config_tinystories_byte_gpt(&config);
    bdna_model_t* model = bdna_native_model_load_safetensors(path, &config);
    unlink(path);
    if (!model) return 0;
    bdna_model_reset(model);
    const int token_id = 0;
    bdna_status_t status = bdna_model_prefill(model, &token_id, 1);
    float logits[256];
    bdna_status_t logits_status =
        bdna_model_get_logits(model, logits, 256);
    bdna_model_destroy(model);
    return status == BDNA_ERR_CORRUPT && logits_status == BDNA_ERR_INVALID;
}

int main(int argc, char** argv) {
    const uint8_t f32_data[sizeof(float)] = {0, 0, 0, 0};
    const uint8_t f16_data[2] = {0, 0};
    const char* unsupported_dtype =
        "{\"unused\":{\"dtype\":\"F16\",\"shape\":[1],\"data_offsets\":[0,2]}}";
    const char* out_of_range =
        "{\"unused\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,8]}}";
    const char* overflowing_shape =
        "{\"unused\":{\"dtype\":\"F32\",\"shape\":[9223372036854775807,2],\"data_offsets\":[0,0]}}";
    const char* missing_required =
        "{\"emb.weight\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}";
    const char* duplicate_descriptor =
        "{\"unused\":{\"dtype\":\"F32\",\"dtype\":\"F16\",\"shape\":[1],\"data_offsets\":[0,4]}}";
    const char* duplicate_tensor_name =
        "{\"unused\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]},"
        "\"unused\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}";

    if (argc > 2 ||
        !rejects_header("{broken", NULL, 0, BDNA_ERR_CORRUPT) ||
        !rejects_header(unsupported_dtype, f16_data, sizeof(f16_data),
                        BDNA_ERR_DTYPE) ||
        !rejects_header(out_of_range, f32_data, sizeof(f32_data),
                        BDNA_ERR_CORRUPT) ||
        !rejects_header(overflowing_shape, NULL, 0, BDNA_ERR_SHAPE) ||
        !rejects_header(missing_required, f32_data, sizeof(f32_data),
                        BDNA_ERR_CORRUPT) ||
        !rejects_header(duplicate_descriptor, f32_data, sizeof(f32_data),
                        BDNA_ERR_CORRUPT) ||
        !rejects_header(duplicate_tensor_name, f32_data, sizeof(f32_data),
                        BDNA_ERR_CORRUPT)) {
        fprintf(stderr, "Safetensors malformed-file regression test failed\n");
        return 1;
    }

    bdna_model_config_t config;
    bdna_model_config_tinystories_byte_gpt(&config);
    if (argc == 2) {
        config.memory_limit_bytes = UINT64_C(5) * 1024 * 1024;
        bdna_model_t* model = NULL;
        char error_message[160];
        bdna_status_t status = bdna_native_model_load_safetensors_ex(
            argv[1], &config, &model, error_message, sizeof(error_message));
        if (status != BDNA_ERR_NOMEM || model ||
            strstr(error_message, "KV cache") == NULL) {
            fprintf(stderr, "Model loader exceeded its configured memory budget\n");
            return 2;
        }
    }
    bdna_model_t* missing_model = NULL;
    char missing_error[160];
    if (bdna_model_config_tinystories_byte_gpt(&config) != BDNA_OK ||
        bdna_native_model_load_safetensors_ex(
            "/path/that/does/not/exist/model.safetensors", &config,
            &missing_model, missing_error, sizeof(missing_error)) != BDNA_ERR_IO ||
        missing_model || missing_error[0] == '\0') {
        fprintf(stderr, "Missing checkpoint did not report an I/O error\n");
        return 3;
    }

    bdna_model_config_tinystories_byte_gpt(&config);
    config.rope_theta = 20000.0f;
    if (bdna_model_config_validate(&config) != BDNA_ERR_UNSUPPORTED) return 4;
    bdna_model_config_tinystories_byte_gpt(&config);
    config.bos_token_id = 1;
    if (bdna_model_config_validate(&config) != BDNA_ERR_UNSUPPORTED) return 5;
    bdna_model_config_tinystories_byte_gpt(&config);
    uint32_t infinity_bits = UINT32_C(0x7f800000);
    memcpy(&config.rms_norm_eps, &infinity_bits, sizeof(infinity_bits));
    if (bdna_model_config_validate(&config) != BDNA_ERR_INVALID) {
        fprintf(stderr, "Infinite model configuration was unexpectedly accepted\n");
        return 6;
    }
    bdna_model_config_tinystories_byte_gpt(&config);
    memset(config.architecture, 'x', sizeof(config.architecture));
    if (bdna_model_config_validate(&config) != BDNA_ERR_INVALID) return 7;
    bdna_model_config_tinystories_byte_gpt(&config);
    snprintf(config.weight_format, sizeof(config.weight_format), "BDQ8");
    if (bdna_model_config_validate(&config) != BDNA_ERR_UNSUPPORTED) return 8;

    if (!valid_llama_json_config() ||
        !config_text_has_status(
            "{\"model_type\":\"llama\",\"vocab_size\":64,"
            "\"hidden_size\":8.5,\"intermediate_size\":16,"
            "\"num_hidden_layers\":1,\"num_attention_heads\":2,"
            "\"bos_token_id\":1,\"eos_token_id\":2}", BDNA_ERR_CORRUPT) ||
        !config_text_has_status(
            "{\"model_type\":\"llama\",\"vocab_size\":64,"
            "\"vocab_size\":64,\"hidden_size\":8,"
            "\"intermediate_size\":16,\"num_hidden_layers\":1,"
            "\"num_attention_heads\":2,\"bos_token_id\":1,"
            "\"eos_token_id\":2}", BDNA_ERR_CORRUPT) ||
        !config_text_has_status(
            "{\"model_type\":\"llama\",\"vocab_size\":64,"
            "\"hidden_size\":8,\"intermediate_size\":16,"
            "\"num_hidden_layers\":1,\"num_attention_heads\":2,"
            "\"bos_token_id\":1,\"eos_token_id\":2,"
            "\"partial_rotary_factor\":0.5}", BDNA_ERR_UNSUPPORTED) ||
        !config_text_has_status(
            "{\"model_type\":\"llama\",\"vocab_size\":64,"
            "\"hidden_size\":8,\"intermediate_size\":16,"
            "\"num_hidden_layers\":1,\"num_attention_heads\":2,"
            "\"bos_token_id\":1,\"eos_token_id\":2,"
            "\"rope_scaling\":{\"type\":\"linear\"}}",
            BDNA_ERR_UNSUPPORTED) ||
        !config_text_has_status(
            "{\"model_type\":\"llama\",\"vocab_size\":64,"
            "\"hidden_size\":8,\"intermediate_size\":16,"
            "\"num_hidden_layers\":1,\"num_attention_heads\":2,"
            "\"bos_token_id\":1,\"eos_token_id\":2,}",
            BDNA_ERR_CORRUPT) ||
        !config_text_has_status(
            "{\"model_type\":\"llama\",\"vocab_size\":64,"
            "\"hidden_size\":8,\"intermediate_size\":16,"
            "\"num_hidden_layers\":1,\"num_attention_heads\":2,"
            "\"bos_token_id\":1,\"eos_token_id\":2,"
            "\"vocab_size_extra\":64}", BDNA_ERR_UNSUPPORTED) ||
        !config_text_has_status(
            "architecture=bdna-tiny-decoder\n"
            "weight_format=BDM1\n"
            "vocabulary_size=4\n"
            "hidden_size=999999999999999999999\n",
            BDNA_ERR_INVALID) ||
        !config_text_has_status(
            "architecture=bdna-tiny-decoder\n"
            "weight_format=BDM1\n"
            "hidden_size=4garbage\n", BDNA_ERR_INVALID) ||
        !config_text_has_status(
            "architecture=bdna-tiny-decoder\n"
            "unsupported_attention_mode=fast\n", BDNA_ERR_UNSUPPORTED)) {
        fprintf(stderr, "Strict model configuration validation failed\n");
        return 9;
    }

    char truncated_path[] = "/tmp/bdna-safetensors-truncated-XXXXXX";
    int descriptor = mkstemp(truncated_path);
    if (descriptor < 0) return 10;
    FILE* truncated = fdopen(descriptor, "wb");
    if (!truncated) {
        close(descriptor);
        unlink(truncated_path);
        return 11;
    }
    uint64_t missing_header_bytes = 128;
    int write_ok = fwrite(&missing_header_bytes, sizeof(missing_header_bytes),
                          1, truncated) == 1 &&
        fwrite("{}", 1, 2, truncated) == 2;
    if (fclose(truncated) != 0) write_ok = 0;
    if (!write_ok) {
        unlink(truncated_path);
        return 12;
    }
    bdna_model_config_tinystories_byte_gpt(&config);
    bdna_model_t* model =
        bdna_native_model_load_safetensors(truncated_path, &config);
    char truncated_error[160];
    bdna_model_t* error_model = NULL;
    bdna_status_t truncated_status = bdna_native_model_load_safetensors_ex(
        truncated_path, &config, &error_model, truncated_error,
        sizeof(truncated_error));
    unlink(truncated_path);
    if (model || truncated_status != BDNA_ERR_CORRUPT || error_model ||
        truncated_error[0] == '\0') {
        bdna_model_destroy(model);
        fprintf(stderr, "Truncated Safetensors file was unexpectedly accepted\n");
        return 13;
    }
    if (argc == 2 && !rejects_nonfinite_weight(argv[1])) {
        fprintf(stderr, "Non-finite Safetensors weight was unexpectedly accepted\n");
        return 14;
    }
    if (argc == 2 && !rejects_missing_root_close(argv[1])) {
        fprintf(stderr, "Safetensors header without root close was accepted\n");
        return 15;
    }
    if (argc == 2 && !rejects_nonfinite_logits(argv[1])) {
        fprintf(stderr, "Non-finite model logits were not rejected\n");
        return 16;
    }
    puts("Safetensors malformed/truncated/unsupported tensor tests PASSED");
    return 0;
}
