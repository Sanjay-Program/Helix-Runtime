#include "bdna_model.h"
#include <ctype.h>
#include <errno.h>
#include <float.h>
#include <math.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(sizeof(float) == sizeof(uint32_t) && FLT_RADIX == 2 &&
               FLT_MANT_DIG == 24,
               "BDNA F32 model weights require IEEE-754 binary32 floats");

#define BDM_MAGIC "BDM1"
#define BDM_VERSION 1

static int f32_is_finite(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return (bits & UINT32_C(0x7f800000)) != UINT32_C(0x7f800000);
}

typedef struct {
    char* name;
    int ndim;
    int64_t shape[BDNA_MAX_DIMS];
    bdna_dtype_t dtype;
    float* data;
    size_t count;
} bdna_weight_t;

struct bdna_model {
    bdna_model_config_t config;
    bdna_weight_t* weights;
    size_t weight_count;
    float* k_cache;
    float* v_cache;
    size_t cache_capacity;
    size_t cache_length;
    unsigned int rng_state;
    float* hidden;
    float* normalized;
    float* q;
    float* k;
    float* v;
    float* attn;
    float* gate;
    float* up;
    float* logits;
    float* qkv;
    float* scores;
    size_t allocated_bytes;
    int logits_valid;
};

struct bdna_model_tokenizer {
    char** pieces;
    int* ids;
    size_t count;
    int byte_level;
};

bdna_status_t bdna_model_config_init(bdna_model_config_t* config) {
    if (!config) return BDNA_ERR_INVALID;
    memset(config, 0, sizeof(*config));
    config->rms_norm_eps = 1e-5f;
    config->rope_theta = 10000.0f;
    config->bos_token_id = -1;
    config->eos_token_id = -1;
    config->pad_token_id = -1;
    config->memory_limit_bytes = UINT64_C(512) * 1024 * 1024;
    return BDNA_OK;
}

bdna_status_t bdna_model_config_tinystories_byte_gpt(bdna_model_config_t* config) {
    bdna_status_t status = bdna_model_config_init(config);
    if (status != BDNA_OK) return status;
    snprintf(config->architecture, sizeof(config->architecture),
             "tinystories-byte-gpt-v1");
    snprintf(config->weight_format, sizeof(config->weight_format), "safetensors");
    config->vocabulary_size = 256;
    config->hidden_size = 128;
    config->intermediate_size = 512;
    config->num_hidden_layers = 5;
    config->num_attention_heads = 4;
    config->num_key_value_heads = 4;
    config->head_dim = 32;
    config->context_length = 256;
    config->eos_token_id = -1;
    config->rms_norm_eps = 1e-5f;
    config->rope_theta = 10000.0f;
    config->memory_limit_bytes = UINT64_C(32) * 1024 * 1024;
    return bdna_model_config_validate(config);
}

static char* read_text_file(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long size = ftell(f);
    if (size < 0 || (unsigned long)size > 16U * 1024U * 1024U) { fclose(f); return NULL; }
    rewind(f);
    char* text = (char*)malloc((size_t)size + 1);
    if (!text) { fclose(f); return NULL; }
    if (fread(text, 1, (size_t)size, f) != (size_t)size) { free(text); fclose(f); return NULL; }
    text[size] = '\0';
    fclose(f);
    return text;
}

static int find_json_string(const char* text, const char* key,
                            char* output, size_t output_size) {
    char pattern[128];
    snprintf(pattern, sizeof(pattern), "\"%s\"", key);
    const char* p = strstr(text, pattern);
    if (!p) return 0;
    p = strchr(p, ':');
    if (!p) return 0;
    p++;
    while (*p && isspace((unsigned char)*p)) p++;
    if (*p != '"') return 0;
    p++;
    const char* end = strchr(p, '"');
    if (!end || (size_t)(end - p) >= output_size) return 0;
    memcpy(output, p, (size_t)(end - p));
    output[end - p] = '\0';
    return 1;
}

static int find_json_int(char* text, const char* key) {
    char pattern[128];
    snprintf(pattern, sizeof(pattern), "\"%s\"", key);
    char* p = strstr(text, pattern);
    if (!p) return 0;
    p = strchr(p, ':');
    if (!p) return 0;
    return (int)strtol(p + 1, NULL, 10);
}

static float find_json_float(char* text, const char* key, float fallback) {
    char pattern[128];
    snprintf(pattern, sizeof(pattern), "\"%s\"", key);
    char* p = strstr(text, pattern);
    if (!p) return fallback;
    p = strchr(p, ':');
    if (!p) return fallback;
    return strtof(p + 1, NULL);
}

static char* find_key_value_string(char* text, const char* key) {
    static char value[4096];
    char* line = text;
    size_t key_len = strlen(key);
    while (line && *line) {
        char* line_end = strpbrk(line, "\r\n");
        char* eq = strchr(line, '=');
        if (eq && (!line_end || eq < line_end)) {
            char* key_start = line;
            while (*key_start && isspace((unsigned char)*key_start)) key_start++;
            if ((size_t)(eq - key_start) == key_len &&
                strncmp(key_start, key, key_len) == 0) {
                char* start = eq + 1;
                while (*start && isspace((unsigned char)*start)) start++;
                size_t length = line_end ? (size_t)(line_end - start) :
                                           strlen(start);
                if (length >= sizeof(value)) length = sizeof(value) - 1;
                memcpy(value, start, length);
                value[length] = '\0';
                while (length > 0 && isspace((unsigned char)value[length - 1])) {
                    value[--length] = '\0';
                }
                return value;
            }
        }
        if (!line_end) break;
        line = line_end;
        while (*line == '\r' || *line == '\n') line++;
    }
    return NULL;
}

static int find_key_value_int(char* text, const char* key, int fallback) {
    char* value = find_key_value_string(text, key);
    if (!value) return fallback;
    char* end = NULL;
    long result = strtol(value, &end, 10);
    return end == value ? fallback : (int)result;
}

static float find_key_value_float(char* text, const char* key, float fallback) {
    char* value = find_key_value_string(text, key);
    if (!value) return fallback;
    char* end = NULL;
    float result = strtof(value, &end);
    return end == value ? fallback : result;
}

bdna_status_t bdna_model_config_load(const char* path, bdna_model_config_t* config) {
    if (!path || !config) return BDNA_ERR_INVALID;
    bdna_model_config_init(config);
    char* text = read_text_file(path);
    if (!text) return BDNA_ERR_IO;

    find_json_string(text, "architecture", config->architecture, sizeof(config->architecture));
    find_json_string(text, "weight_format", config->weight_format, sizeof(config->weight_format));

    config->vocabulary_size = find_json_int(text, "vocabulary_size");
    config->hidden_size = find_json_int(text, "hidden_size");
    config->intermediate_size = find_json_int(text, "intermediate_size");
    config->num_hidden_layers = find_json_int(text, "num_hidden_layers");
    config->num_attention_heads = find_json_int(text, "num_attention_heads");
    config->num_key_value_heads = find_json_int(text, "num_key_value_heads");
    config->head_dim = find_json_int(text, "head_dim");
    config->context_length = find_json_int(text, "context_length");
    config->bos_token_id = find_json_int(text, "bos_token_id");
    config->eos_token_id = find_json_int(text, "eos_token_id");
    config->pad_token_id = find_json_int(text, "pad_token_id");
    config->rms_norm_eps = find_json_float(text, "rms_norm_eps", config->rms_norm_eps);
    config->rope_theta = find_json_float(text, "rope_theta", config->rope_theta);
    {
        int64_t memory_mib = find_json_int(text, "memory_limit_mib");
        if (memory_mib > 0) config->memory_limit_bytes = (uint64_t)memory_mib * 1024 * 1024;
    }

    if (!config->architecture[0]) {
        char* value = find_key_value_string(text, "architecture");
        if (value) strncpy(config->architecture, value, sizeof(config->architecture) - 1);
    }
    if (!config->weight_format[0]) {
        char* value = find_key_value_string(text, "weight_format");
        if (value) strncpy(config->weight_format, value, sizeof(config->weight_format) - 1);
    }
    config->vocabulary_size = find_key_value_int(text, "vocabulary_size", config->vocabulary_size);
    config->hidden_size = find_key_value_int(text, "hidden_size", config->hidden_size);
    config->intermediate_size = find_key_value_int(text, "intermediate_size", config->intermediate_size);
    config->num_hidden_layers = find_key_value_int(text, "num_hidden_layers", config->num_hidden_layers);
    config->num_attention_heads = find_key_value_int(text, "num_attention_heads", config->num_attention_heads);
    config->num_key_value_heads = find_key_value_int(text, "num_key_value_heads", config->num_key_value_heads);
    config->head_dim = find_key_value_int(text, "head_dim", config->head_dim);
    config->context_length = find_key_value_int(text, "context_length", config->context_length);
    config->bos_token_id = find_key_value_int(text, "bos_token_id", config->bos_token_id);
    config->eos_token_id = find_key_value_int(text, "eos_token_id", config->eos_token_id);
    config->pad_token_id = find_key_value_int(text, "pad_token_id", config->pad_token_id);
    config->rms_norm_eps = find_key_value_float(text, "rms_norm_eps", config->rms_norm_eps);
    config->rope_theta = find_key_value_float(text, "rope_theta", config->rope_theta);
    {
        int memory_mib = find_key_value_int(text, "memory_limit_mib", 0);
        if (memory_mib > 0) config->memory_limit_bytes = (uint64_t)memory_mib * 1024 * 1024;
    }

    free(text);
    return bdna_model_config_validate(config);
}

bdna_status_t bdna_model_config_validate(const bdna_model_config_t* config) {
    if (!config) return BDNA_ERR_INVALID;
    if (strcmp(config->architecture, "tinystories-byte-gpt-v1") != 0 &&
        strcmp(config->architecture, "bdna-tiny-decoder") != 0) return BDNA_ERR_UNSUPPORTED;
    if (strcmp(config->weight_format, "BDM1") != 0 &&
        strcmp(config->weight_format, "safetensors") != 0) return BDNA_ERR_UNSUPPORTED;
    if (config->vocabulary_size <= 0 || config->hidden_size <= 0 ||
        config->intermediate_size <= 0 || config->num_hidden_layers <= 0 ||
        config->num_attention_heads <= 0 || config->num_key_value_heads <= 0 ||
        config->head_dim <= 0 || config->context_length <= 0) return BDNA_ERR_SHAPE;
    if (config->head_dim % 2 != 0 ||
        (int64_t)config->hidden_size != (int64_t)config->num_attention_heads * config->head_dim) {
        return BDNA_ERR_SHAPE;
    }
    if (config->num_key_value_heads > config->num_attention_heads ||
        config->num_attention_heads % config->num_key_value_heads != 0) return BDNA_ERR_SHAPE;
    if (config->context_length > 32768 || config->vocabulary_size > 1000000 ||
        config->hidden_size > 65536 || config->intermediate_size > 262144 ||
        config->num_hidden_layers > 4096 || config->memory_limit_bytes == 0) {
        return BDNA_ERR_INVALID;
    }
    if (config->eos_token_id >= config->vocabulary_size || config->eos_token_id < -1 ||
        config->bos_token_id >= config->vocabulary_size || config->bos_token_id < -1 ||
        config->pad_token_id >= config->vocabulary_size || config->pad_token_id < -1) return BDNA_ERR_INVALID;
    if (config->memory_limit_bytes == 0) return BDNA_ERR_INVALID;
    if (!f32_is_finite(config->rms_norm_eps) || config->rms_norm_eps <= 0.0f) return BDNA_ERR_INVALID;
    if (!f32_is_finite(config->rope_theta) || config->rope_theta <= 0.0f) return BDNA_ERR_INVALID;
    if (strcmp(config->architecture, "tinystories-byte-gpt-v1") == 0 &&
        (config->vocabulary_size != 256 || config->hidden_size != 128 ||
         config->intermediate_size != 512 || config->num_hidden_layers != 5 ||
         config->num_attention_heads != 4 || config->num_key_value_heads != 4 ||
         config->head_dim != 32 || config->context_length != 256 ||
         config->bos_token_id != -1 || config->eos_token_id != -1 ||
         config->pad_token_id != -1 || config->rms_norm_eps != 1e-5f ||
         config->rope_theta != 10000.0f)) return BDNA_ERR_UNSUPPORTED;
    return BDNA_OK;
}

bdna_model_tokenizer_t* bdna_model_tokenizer_load(const char* path) {
    if (!path) return NULL;
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;
    bdna_model_tokenizer_t* tokenizer = (bdna_model_tokenizer_t*)calloc(1, sizeof(*tokenizer));
    if (!tokenizer) { fclose(f); return NULL; }
    char line[4096];
    while (fgets(line, sizeof(line), f)) {
        size_t line_len = strlen(line);
        if (line_len == sizeof(line) - 1 && line[line_len - 1] != '\n' &&
            !feof(f)) {
            bdna_model_tokenizer_destroy(tokenizer);
            fclose(f);
            return NULL;
        }
        char* tab = strchr(line, '\t');
        if (!tab) {
            if (line[0] == '\n' || line[0] == '\r' || line[0] == '#') continue;
            bdna_model_tokenizer_destroy(tokenizer);
            fclose(f);
            return NULL;
        }
        *tab++ = '\0';
        char* newline = strpbrk(tab, "\r\n");
        if (newline) *newline = '\0';
        char* end = NULL;
        errno = 0;
        long id = strtol(line, &end, 10);
        if (errno || end == line || *end || id < 0 || id > INT_MAX || !*tab ||
            tokenizer->count >= 1000000) {
            bdna_model_tokenizer_destroy(tokenizer);
            fclose(f);
            return NULL;
        }
        for (size_t i = 0; i < tokenizer->count; i++) {
            if (tokenizer->ids[i] == (int)id) {
                bdna_model_tokenizer_destroy(tokenizer);
                fclose(f);
                return NULL;
            }
        }
        char** pieces = (char**)malloc((tokenizer->count + 1) * sizeof(char*));
        int* ids = (int*)malloc((tokenizer->count + 1) * sizeof(int));
        if (!pieces || !ids) {
            free(pieces);
            free(ids);
            bdna_model_tokenizer_destroy(tokenizer);
            fclose(f);
            return NULL;
        }
        if (tokenizer->count) {
            memcpy(pieces, tokenizer->pieces, tokenizer->count * sizeof(char*));
            memcpy(ids, tokenizer->ids, tokenizer->count * sizeof(int));
        }
        free(tokenizer->pieces);
        free(tokenizer->ids);
        tokenizer->pieces = pieces;
        tokenizer->ids = ids;
        tokenizer->pieces[tokenizer->count] = strdup(tab);
        tokenizer->ids[tokenizer->count] = (int)id;
        if (!tokenizer->pieces[tokenizer->count]) {
            bdna_model_tokenizer_destroy(tokenizer);
            fclose(f);
            return NULL;
        }
        tokenizer->count++;
    }
    if (ferror(f)) {
        bdna_model_tokenizer_destroy(tokenizer);
        fclose(f);
        return NULL;
    }
    fclose(f);
    if (tokenizer->count == 0) {
        bdna_model_tokenizer_destroy(tokenizer);
        return NULL;
    }
    return tokenizer;
}

bdna_model_tokenizer_t* bdna_model_tokenizer_byte_level_create(void) {
    bdna_model_tokenizer_t* tokenizer =
        (bdna_model_tokenizer_t*)calloc(1, sizeof(*tokenizer));
    if (tokenizer) tokenizer->byte_level = 1;
    return tokenizer;
}

void bdna_model_tokenizer_destroy(bdna_model_tokenizer_t* tokenizer) {
    if (!tokenizer) return;
    for (size_t i = 0; i < tokenizer->count; i++) free(tokenizer->pieces[i]);
    free(tokenizer->pieces);
    free(tokenizer->ids);
    free(tokenizer);
}

bdna_status_t bdna_model_tokenizer_encode(const bdna_model_tokenizer_t* tokenizer,
                                           const char* text, int* output,
                                           size_t output_capacity, size_t* output_count) {
    if (!tokenizer || !text || !output_count) return BDNA_ERR_INVALID;
    *output_count = 0;
    size_t text_len = strlen(text);
    if (tokenizer->byte_level) {
        if (text_len > output_capacity || (!output && text_len)) return BDNA_ERR_NOMEM;
        for (size_t i = 0; i < text_len; i++) output[i] = (unsigned char)text[i];
        *output_count = text_len;
        return BDNA_OK;
    }
    size_t position = 0;
    while (position < text_len) {
        size_t best_len = 0;
        int best_id = -1;
        for (size_t i = 0; i < tokenizer->count; i++) {
            size_t piece_len = strlen(tokenizer->pieces[i]);
            if (piece_len > best_len && piece_len <= text_len - position &&
                memcmp(text + position, tokenizer->pieces[i], piece_len) == 0) {
                best_len = piece_len;
                best_id = tokenizer->ids[i];
            }
        }
        if (best_len == 0) {
            best_len = 1;
            best_id = -1;
            for (size_t i = 0; i < tokenizer->count; i++) {
                if (strcmp(tokenizer->pieces[i], "<unk>") == 0) {
                    best_id = tokenizer->ids[i];
                    break;
                }
            }
            if (best_id < 0) return BDNA_ERR_UNSUPPORTED;
        }
        if (!output || *output_count >= output_capacity) return BDNA_ERR_NOMEM;
        output[*output_count] = best_id;
        (*output_count)++;
        position += best_len;
    }
    return BDNA_OK;
}

bdna_status_t bdna_model_tokenizer_decode(const bdna_model_tokenizer_t* tokenizer,
                                           const int* tokens, size_t token_count,
                                           char** output) {
    if (!tokenizer || (!tokens && token_count) || !output) return BDNA_ERR_INVALID;
    *output = NULL;
    if (tokenizer->byte_level) {
        uint8_t* bytes = NULL;
        size_t byte_count = 0;
        bdna_status_t status = bdna_model_tokenizer_decode_bytes(
            tokenizer, tokens, token_count, &bytes, &byte_count);
        if (status != BDNA_OK) return status;
        if (memchr(bytes, '\0', byte_count)) {
            free(bytes);
            return BDNA_ERR_UNSUPPORTED;
        }
        *output = (char*)bytes;
        return BDNA_OK;
    }
    size_t bytes = 1;
    for (size_t i = 0; i < token_count; i++) {
        int found = 0;
        for (size_t j = 0; j < tokenizer->count; j++) {
            if (tokenizer->ids[j] == tokens[i]) {
                size_t piece_len = strlen(tokenizer->pieces[j]);
                if (bytes > SIZE_MAX - piece_len - 1) return BDNA_ERR_NOMEM;
                bytes += piece_len;
                found = 1;
                break;
            }
        }
        if (!found) return BDNA_ERR_UNSUPPORTED;
    }
    char* text = (char*)malloc(bytes);
    if (!text) return BDNA_ERR_NOMEM;
    text[0] = '\0';
    for (size_t i = 0; i < token_count; i++) {
        for (size_t j = 0; j < tokenizer->count; j++) {
            if (tokenizer->ids[j] == tokens[i]) {
                strcat(text, tokenizer->pieces[j]);
                break;
            }
        }
    }
    *output = text;
    return BDNA_OK;
}

bdna_status_t bdna_model_tokenizer_decode_bytes(const bdna_model_tokenizer_t* tokenizer,
                                                 const int* tokens, size_t token_count,
                                                 uint8_t** output, size_t* output_size) {
    if (!tokenizer || (!tokens && token_count) || !output || !output_size) {
        return BDNA_ERR_INVALID;
    }
    *output = NULL;
    *output_size = 0;
    if (!tokenizer->byte_level) return BDNA_ERR_UNSUPPORTED;
    uint8_t* bytes = (uint8_t*)malloc(token_count ? token_count : 1);
    if (!bytes) return BDNA_ERR_NOMEM;
    for (size_t i = 0; i < token_count; i++) {
        if ((unsigned)tokens[i] > 255U) {
            free(bytes);
            return BDNA_ERR_INVALID;
        }
        bytes[i] = (uint8_t)tokens[i];
    }
    *output = bytes;
    *output_size = token_count;
    return BDNA_OK;
}

void bdna_model_string_free(char* string) {
    free(string);
}

static bdna_weight_t* weight_find(bdna_model_t* model, const char* name) {
    if (!model || !name) return NULL;
    for (size_t i = 0; i < model->weight_count; i++) {
        if (strcmp(model->weights[i].name, name) == 0) return &model->weights[i];
    }
    return NULL;
}

static bdna_status_t weight_shape(bdna_model_t* model, const char* name,
                                  const int64_t* expected, int ndim) {
    bdna_weight_t* weight = weight_find(model, name);
    if (!weight) return BDNA_ERR_CORRUPT;
    if (weight->ndim != ndim || weight->dtype != BDNA_F32) return BDNA_ERR_SHAPE;
    for (int i = 0; i < ndim; i++) {
        if (weight->shape[i] != expected[i]) return BDNA_ERR_SHAPE;
    }
    return BDNA_OK;
}

static int checked_size_mul(size_t a, size_t b, size_t* result) {
    if (b && a > SIZE_MAX / b) return 0;
    *result = a * b;
    return 1;
}

static int checked_size_add(size_t a, size_t b, size_t* result) {
    if (a > SIZE_MAX - b) return 0;
    *result = a + b;
    return 1;
}

bdna_status_t bdna_model_validate(const bdna_model_t* model) {
    if (!model) return BDNA_ERR_INVALID;
    bdna_status_t status = bdna_model_config_validate(&model->config);
    if (status != BDNA_OK) return status;

    int h = model->config.hidden_size;
    int i = model->config.intermediate_size;
    int v = model->config.vocabulary_size;
    int64_t shape[2];
    if (strcmp(model->config.architecture, "tinystories-byte-gpt-v1") == 0) {
        if (model->weight_count != 43) return BDNA_ERR_CORRUPT;
        int64_t embedding_shape[2] = {256, 128};
        status = weight_shape((bdna_model_t*)model, "emb.weight", embedding_shape, 2);
        if (status != BDNA_OK) return status;
        int64_t hidden_shape[1] = {128};
        status = weight_shape((bdna_model_t*)model, "lnf.weight", hidden_shape, 1);
        if (status != BDNA_OK) return status;
        status = weight_shape((bdna_model_t*)model, "lnf.bias", hidden_shape, 1);
        if (status != BDNA_OK) return status;
        int64_t qkv_shape[2] = {384, 128};
        int64_t projection_shape[2] = {128, 128};
        int64_t up_shape[2] = {512, 128};
        int64_t down_shape[2] = {128, 512};
        for (int layer = 0; layer < 5; layer++) {
            char name[128];
            snprintf(name, sizeof(name), "blocks.%d.ln1.weight", layer);
            status = weight_shape((bdna_model_t*)model, name, hidden_shape, 1);
            if (status != BDNA_OK) return status;
            snprintf(name, sizeof(name), "blocks.%d.ln1.bias", layer);
            status = weight_shape((bdna_model_t*)model, name, hidden_shape, 1);
            if (status != BDNA_OK) return status;
            snprintf(name, sizeof(name), "blocks.%d.ln2.weight", layer);
            status = weight_shape((bdna_model_t*)model, name, hidden_shape, 1);
            if (status != BDNA_OK) return status;
            snprintf(name, sizeof(name), "blocks.%d.ln2.bias", layer);
            status = weight_shape((bdna_model_t*)model, name, hidden_shape, 1);
            if (status != BDNA_OK) return status;
            snprintf(name, sizeof(name), "blocks.%d.qkv.weight", layer);
            status = weight_shape((bdna_model_t*)model, name, qkv_shape, 2);
            if (status != BDNA_OK) return status;
            snprintf(name, sizeof(name), "blocks.%d.o.weight", layer);
            status = weight_shape((bdna_model_t*)model, name, projection_shape, 2);
            if (status != BDNA_OK) return status;
            snprintf(name, sizeof(name), "blocks.%d.up.weight", layer);
            status = weight_shape((bdna_model_t*)model, name, up_shape, 2);
            if (status != BDNA_OK) return status;
            snprintf(name, sizeof(name), "blocks.%d.down.weight", layer);
            status = weight_shape((bdna_model_t*)model, name, down_shape, 2);
            if (status != BDNA_OK) return status;
        }
        return BDNA_OK;
    }

    if (model->weight_count != (size_t)3 +
        (size_t)model->config.num_hidden_layers * 9) return BDNA_ERR_CORRUPT;
    shape[0] = v; shape[1] = h;
    status = weight_shape((bdna_model_t*)model, "token_embd.weight", shape, 2);
    if (status != BDNA_OK) return status;

    shape[0] = h; shape[1] = h;
    for (int layer = 0; layer < model->config.num_hidden_layers; layer++) {
        char name[128];
        snprintf(name, sizeof(name), "blk.%d.attn_norm.weight", layer);
        int64_t norm_shape[1] = {h};
        status = weight_shape((bdna_model_t*)model, name, norm_shape, 1);
        if (status != BDNA_OK) return status;
        snprintf(name, sizeof(name), "blk.%d.ffn_norm.weight", layer);
        status = weight_shape((bdna_model_t*)model, name, norm_shape, 1);
        if (status != BDNA_OK) return status;
        snprintf(name, sizeof(name), "blk.%d.attn_q.weight", layer);
        status = weight_shape((bdna_model_t*)model, name, shape, 2);
        if (status != BDNA_OK) return status;
        snprintf(name, sizeof(name), "blk.%d.attn_k.weight", layer);
        shape[0] = model->config.num_key_value_heads * model->config.head_dim;
        status = weight_shape((bdna_model_t*)model, name, shape, 2);
        if (status != BDNA_OK) return status;
        snprintf(name, sizeof(name), "blk.%d.attn_v.weight", layer);
        status = weight_shape((bdna_model_t*)model, name, shape, 2);
        if (status != BDNA_OK) return status;
        shape[0] = h;
        snprintf(name, sizeof(name), "blk.%d.attn_o.weight", layer);
        status = weight_shape((bdna_model_t*)model, name, shape, 2);
        if (status != BDNA_OK) return status;
        shape[0] = i;
        snprintf(name, sizeof(name), "blk.%d.ffn_gate.weight", layer);
        status = weight_shape((bdna_model_t*)model, name, shape, 2);
        if (status != BDNA_OK) return status;
        snprintf(name, sizeof(name), "blk.%d.ffn_up.weight", layer);
        status = weight_shape((bdna_model_t*)model, name, shape, 2);
        if (status != BDNA_OK) return status;
        shape[0] = h; shape[1] = i;
        snprintf(name, sizeof(name), "blk.%d.ffn_down.weight", layer);
        status = weight_shape((bdna_model_t*)model, name, shape, 2);
        if (status != BDNA_OK) return status;
    }
    int64_t norm_shape[1] = {h};
    status = weight_shape((bdna_model_t*)model, "final_norm.weight", norm_shape, 1);
    if (status != BDNA_OK) return status;
    shape[0] = v; shape[1] = h;
    status = weight_shape((bdna_model_t*)model, "lm_head.weight", shape, 2);
    return status;
}

static bdna_model_t* native_model_load_stream(FILE* f,
                                              const bdna_model_config_t* config) {
    if (!f || !config || strcmp(config->weight_format, "BDM1") != 0 ||
        bdna_model_config_validate(config) != BDNA_OK) {
        if (f) fclose(f);
        return NULL;
    }
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long file_size = ftell(f);
    if (file_size < 0 || (uint64_t)file_size > config->memory_limit_bytes ||
        fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return NULL;
    }
    char magic[4];
    uint32_t version;
    uint32_t tensor_count;
    if (fread(magic, 1, 4, f) != 4 ||
        fread(&version, sizeof(version), 1, f) != 1 ||
        fread(&tensor_count, sizeof(tensor_count), 1, f) != 1 ||
        memcmp(magic, BDM_MAGIC, 4) != 0 || version != BDM_VERSION ||
        tensor_count == 0 || tensor_count > 10000) {
        fclose(f);
        return NULL;
    }
    bdna_model_t* model = (bdna_model_t*)calloc(1, sizeof(*model));
    if (!model) { fclose(f); return NULL; }
    model->config = *config;
    model->weights = (bdna_weight_t*)calloc(tensor_count, sizeof(bdna_weight_t));
    if (!model->weights) { free(model); fclose(f); return NULL; }
    model->weight_count = tensor_count;

    for (uint32_t wi = 0; wi < tensor_count; wi++) {
        uint32_t name_size;
        uint32_t ndim;
        uint32_t dtype;
        uint64_t data_size;
        if (fread(&name_size, sizeof(name_size), 1, f) != 1 ||
            name_size == 0 || name_size > 4096) {
            bdna_model_destroy(model);
            fclose(f);
            return NULL;
        }

        bdna_weight_t* weight = &model->weights[wi];
        weight->name = (char*)malloc((size_t)name_size + 1);
        if (!weight->name ||
            fread(weight->name, 1, name_size, f) != name_size) {
            bdna_model_destroy(model);
            fclose(f);
            return NULL;
        }
        weight->name[name_size] = '\0';
        if (
            fread(&ndim, sizeof(ndim), 1, f) != 1 ||
            ndim == 0 || ndim > BDNA_MAX_DIMS ||
            fread(&dtype, sizeof(dtype), 1, f) != 1 ||
            fread(&data_size, sizeof(data_size), 1, f) != 1) {
            bdna_model_destroy(model);
            fclose(f);
            return NULL;
        }
        weight->ndim = (int)ndim;
        weight->dtype = (bdna_dtype_t)dtype;
        if (weight->dtype != BDNA_F32) {
            bdna_model_destroy(model);
            fclose(f);
            return NULL;
        }
        size_t count = 1;
        for (uint32_t di = 0; di < ndim; di++) {
            int64_t dim;
            if (fread(&dim, sizeof(dim), 1, f) != 1 || dim <= 0 ||
                count > SIZE_MAX / (size_t)dim) {
                bdna_model_destroy(model);
                fclose(f);
                return NULL;
            }
            weight->shape[di] = dim;
            count *= (size_t)dim;
        }
        if (count > SIZE_MAX / sizeof(float) ||
            data_size != count * sizeof(float) || data_size > SIZE_MAX) {
            bdna_model_destroy(model);
            fclose(f);
            return NULL;
        }
        long offset = ftell(f);
        if (offset < 0 || (uint64_t)offset > (uint64_t)file_size ||
            data_size > (uint64_t)file_size - (uint64_t)offset ||
            data_size > config->memory_limit_bytes - model->allocated_bytes) {
            bdna_model_destroy(model);
            fclose(f);
            return NULL;
        }
        weight->count = count;
        weight->data = (float*)malloc(count * sizeof(float));
        if (!weight->data ||
            fread(weight->data, sizeof(float), count, f) != count) {
            bdna_model_destroy(model);
            fclose(f);
            return NULL;
        }
        for (size_t element = 0; element < count; element++) {
            if (!f32_is_finite(weight->data[element])) {
                bdna_model_destroy(model);
                fclose(f);
                return NULL;
            }
        }
        model->allocated_bytes += count * sizeof(float);
        for (size_t i = 0; i < model->weight_count; i++) {
            if (i != wi && model->weights[i].name &&
                strcmp(model->weights[i].name, weight->name) == 0) {
                bdna_model_destroy(model);
                fclose(f);
                return NULL;
            }
        }
    }
    long end_offset = ftell(f);
    fclose(f);
    if (end_offset < 0 || end_offset != file_size) {
        bdna_model_destroy(model);
        return NULL;
    }

    if (bdna_model_validate(model) != BDNA_OK) {
        bdna_model_destroy(model);
        return NULL;
    }
    model->cache_capacity = (size_t)model->config.context_length;
    size_t kv_dim;
    size_t cache_count;
    size_t cache_bytes;
    size_t twice_cache_bytes;
    size_t scratch_count = 0;
    size_t scratch_bytes;
    size_t total_bytes;
    if (!checked_size_mul((size_t)model->config.num_key_value_heads,
                          (size_t)model->config.head_dim, &kv_dim) ||
        !checked_size_mul((size_t)model->config.num_hidden_layers,
                          model->cache_capacity, &cache_count) ||
        !checked_size_mul(cache_count, kv_dim, &cache_count) ||
        !checked_size_mul(cache_count, sizeof(float), &cache_bytes) ||
        !checked_size_mul(cache_bytes, 2, &twice_cache_bytes) ||
        !checked_size_mul((size_t)model->config.hidden_size, 9, &scratch_count) ||
        !checked_size_add(scratch_count, kv_dim * 2, &scratch_count) ||
        !checked_size_add(scratch_count, (size_t)model->config.intermediate_size * 2, &scratch_count) ||
        !checked_size_add(scratch_count, (size_t)model->config.vocabulary_size, &scratch_count) ||
        !checked_size_add(scratch_count, model->cache_capacity, &scratch_count) ||
        !checked_size_mul(scratch_count, sizeof(float), &scratch_bytes) ||
        !checked_size_add(model->allocated_bytes, twice_cache_bytes, &total_bytes) ||
        !checked_size_add(total_bytes, scratch_bytes, &total_bytes) ||
        total_bytes > config->memory_limit_bytes) {
        bdna_model_destroy(model);
        return NULL;
    }
    model->k_cache = (float*)calloc(cache_count, sizeof(float));
    model->v_cache = (float*)calloc(cache_count, sizeof(float));
    if (!model->k_cache || !model->v_cache) {
        bdna_model_destroy(model);
        return NULL;
    }
    size_t h = (size_t)model->config.hidden_size;
    size_t kv_h = (size_t)model->config.num_key_value_heads * model->config.head_dim;
    size_t intermediate = (size_t)model->config.intermediate_size;
    model->hidden = (float*)malloc(h * sizeof(float));
    model->normalized = (float*)malloc(h * sizeof(float));
    model->q = (float*)malloc(h * sizeof(float));
    model->k = (float*)malloc(kv_h * sizeof(float));
    model->v = (float*)malloc(kv_h * sizeof(float));
    model->attn = (float*)malloc(h * sizeof(float));
    model->gate = (float*)malloc(intermediate * sizeof(float));
    model->up = (float*)malloc(intermediate * sizeof(float));
    model->logits = (float*)malloc((size_t)model->config.vocabulary_size * sizeof(float));
    model->qkv = (float*)malloc((size_t)h * 3 * sizeof(float));
    model->scores = (float*)malloc(model->cache_capacity * sizeof(float));
    if (!model->hidden || !model->normalized || !model->q || !model->k ||
        !model->v || !model->attn || !model->gate || !model->up ||
        !model->logits || !model->qkv || !model->scores) {
        bdna_model_destroy(model);
        return NULL;
    }
    model->rng_state = 1;
    return model;
}

bdna_model_t* bdna_native_model_load(const char* weights_path,
                                     const bdna_model_config_t* config) {
    if (!weights_path || !config) return NULL;
    FILE* f = fopen(weights_path, "rb");
    if (!f) return NULL;
    return native_model_load_stream(f, config);
}

void bdna_model_destroy(bdna_model_t* model) {
    if (!model) return;
    for (size_t i = 0; i < model->weight_count; i++) {
        free(model->weights[i].name);
        free(model->weights[i].data);
    }
    free(model->weights);
    free(model->k_cache);
    free(model->v_cache);
    free(model->hidden);
    free(model->normalized);
    free(model->q);
    free(model->k);
    free(model->v);
    free(model->attn);
    free(model->gate);
    free(model->up);
    free(model->logits);
    free(model->qkv);
    free(model->scores);
    free(model);
}

typedef struct {
    char name[256];
    int ndim;
    int64_t shape[BDNA_MAX_DIMS];
    uint64_t data_start;
    uint64_t data_end;
    char dtype[16];
} safetensor_entry_t;

typedef struct {
    const char* current;
    const char* end;
} json_cursor_t;

static void json_skip_ws(json_cursor_t* cursor) {
    while (cursor->current < cursor->end &&
           isspace((unsigned char)*cursor->current)) cursor->current++;
}

static int json_parse_hex4(json_cursor_t* cursor, uint32_t* value) {
    if (cursor->end - cursor->current < 4) return 0;
    uint32_t result = 0;
    for (int i = 0; i < 4; i++) {
        unsigned char c = (unsigned char)*cursor->current++;
        unsigned digit;
        if (c >= '0' && c <= '9') digit = c - '0';
        else if (c >= 'a' && c <= 'f') digit = c - 'a' + 10;
        else if (c >= 'A' && c <= 'F') digit = c - 'A' + 10;
        else return 0;
        result = (result << 4) | digit;
    }
    *value = result;
    return 1;
}

static int json_append_codepoint(char* output, size_t capacity, size_t* length,
                                 uint32_t codepoint) {
    unsigned char encoded[4];
    size_t count;
    if (codepoint == 0 && capacity) return 0;
    if (codepoint <= 0x7f) {
        encoded[0] = (unsigned char)codepoint;
        count = 1;
    } else if (codepoint <= 0x7ff) {
        encoded[0] = (unsigned char)(0xc0 | (codepoint >> 6));
        encoded[1] = (unsigned char)(0x80 | (codepoint & 0x3f));
        count = 2;
    } else if (codepoint <= 0xffff) {
        encoded[0] = (unsigned char)(0xe0 | (codepoint >> 12));
        encoded[1] = (unsigned char)(0x80 | ((codepoint >> 6) & 0x3f));
        encoded[2] = (unsigned char)(0x80 | (codepoint & 0x3f));
        count = 3;
    } else if (codepoint <= 0x10ffff) {
        encoded[0] = (unsigned char)(0xf0 | (codepoint >> 18));
        encoded[1] = (unsigned char)(0x80 | ((codepoint >> 12) & 0x3f));
        encoded[2] = (unsigned char)(0x80 | ((codepoint >> 6) & 0x3f));
        encoded[3] = (unsigned char)(0x80 | (codepoint & 0x3f));
        count = 4;
    } else {
        return 0;
    }
    if (capacity && (count >= capacity || *length > capacity - count - 1)) return 0;
    if (capacity) memcpy(output + *length, encoded, count);
    *length += count;
    return 1;
}

static int json_parse_string(json_cursor_t* cursor, char* output, size_t capacity) {
    if (capacity && !output) return 0;
    json_skip_ws(cursor);
    if (cursor->current >= cursor->end || *cursor->current++ != '"') return 0;
    size_t length = 0;
    while (cursor->current < cursor->end) {
        unsigned char c = (unsigned char)*cursor->current++;
        int escaped = 0;
        if (c == '"') {
            if (capacity) output[length] = '\0';
            return 1;
        }
        if (c == '\\') {
            escaped = 1;
            if (cursor->current >= cursor->end) return 0;
            c = (unsigned char)*cursor->current++;
            if (c == 'u') {
                uint32_t codepoint;
                if (!json_parse_hex4(cursor, &codepoint)) return 0;
                if (codepoint >= 0xd800 && codepoint <= 0xdbff) {
                    if (cursor->end - cursor->current < 2 ||
                        cursor->current[0] != '\\' ||
                        cursor->current[1] != 'u') return 0;
                    cursor->current += 2;
                    uint32_t low;
                    if (!json_parse_hex4(cursor, &low) ||
                        low < 0xdc00 || low > 0xdfff) return 0;
                    codepoint = 0x10000 + ((codepoint - 0xd800) << 10) +
                                (low - 0xdc00);
                } else if (codepoint >= 0xdc00 && codepoint <= 0xdfff) {
                    return 0;
                }
                if (!json_append_codepoint(output, capacity, &length, codepoint)) {
                    return 0;
                }
                continue;
            } else if (c == 'n') c = '\n';
            else if (c == 'r') c = '\r';
            else if (c == 't') c = '\t';
            else if (c == 'b') c = '\b';
            else if (c == 'f') c = '\f';
            else if (c != '"' && c != '\\' && c != '/') return 0;
        }
        if ((!escaped && c < 0x20) ||
            (capacity && length + 1 >= capacity)) return 0;
        if (capacity) output[length] = (char)c;
        length++;
    }
    return 0;
}

static int json_skip_value(json_cursor_t* cursor, int depth) {
    if (depth > 32) return 0;
    json_skip_ws(cursor);
    if (cursor->current >= cursor->end) return 0;
    if (*cursor->current == '"') return json_parse_string(cursor, NULL, 0);
    if (*cursor->current == '{') {
        cursor->current++;
        json_skip_ws(cursor);
        if (cursor->current < cursor->end && *cursor->current == '}') {
            cursor->current++;
            return 1;
        }
        while (cursor->current < cursor->end) {
            if (!json_parse_string(cursor, NULL, 0)) return 0;
            json_skip_ws(cursor);
            if (cursor->current >= cursor->end || *cursor->current++ != ':') return 0;
            if (!json_skip_value(cursor, depth + 1)) return 0;
            json_skip_ws(cursor);
            if (cursor->current >= cursor->end) return 0;
            if (*cursor->current == '}') { cursor->current++; return 1; }
            if (*cursor->current++ != ',') return 0;
        }
        return 0;
    }
    if (*cursor->current == '[') {
        cursor->current++;
        json_skip_ws(cursor);
        if (cursor->current < cursor->end && *cursor->current == ']') {
            cursor->current++;
            return 1;
        }
        while (cursor->current < cursor->end) {
            if (!json_skip_value(cursor, depth + 1)) return 0;
            json_skip_ws(cursor);
            if (cursor->current >= cursor->end) return 0;
            if (*cursor->current == ']') { cursor->current++; return 1; }
            if (*cursor->current++ != ',') return 0;
        }
        return 0;
    }
    const char* start = cursor->current;
    if (*start == 't' || *start == 'f' || *start == 'n') {
        const char* literal = *start == 't' ? "true" :
                              *start == 'f' ? "false" : "null";
        size_t length = strlen(literal);
        if ((size_t)(cursor->end - start) < length ||
            memcmp(start, literal, length) != 0) return 0;
        cursor->current += length;
        return 1;
    }
    if (*cursor->current == '-') cursor->current++;
    if (cursor->current >= cursor->end) return 0;
    if (*cursor->current == '0') {
        cursor->current++;
        if (cursor->current < cursor->end &&
            isdigit((unsigned char)*cursor->current)) return 0;
    } else {
        if (*cursor->current < '1' || *cursor->current > '9') return 0;
        while (cursor->current < cursor->end &&
               isdigit((unsigned char)*cursor->current)) cursor->current++;
    }
    if (cursor->current < cursor->end && *cursor->current == '.') {
        cursor->current++;
        const char* fraction = cursor->current;
        while (cursor->current < cursor->end &&
               isdigit((unsigned char)*cursor->current)) cursor->current++;
        if (cursor->current == fraction) return 0;
    }
    if (cursor->current < cursor->end &&
        (*cursor->current == 'e' || *cursor->current == 'E')) {
        cursor->current++;
        if (cursor->current < cursor->end &&
            (*cursor->current == '+' || *cursor->current == '-')) {
            cursor->current++;
        }
        const char* exponent = cursor->current;
        while (cursor->current < cursor->end &&
               isdigit((unsigned char)*cursor->current)) cursor->current++;
        if (cursor->current == exponent) return 0;
    }
    return cursor->current > start;
}

static int json_parse_u64(json_cursor_t* cursor, uint64_t* value) {
    json_skip_ws(cursor);
    const char* start = cursor->current;
    if (start >= cursor->end || !isdigit((unsigned char)*start)) return 0;
    uint64_t parsed = 0;
    while (cursor->current < cursor->end &&
           isdigit((unsigned char)*cursor->current)) {
        unsigned digit = (unsigned)(*cursor->current++ - '0');
        if (parsed > (UINT64_MAX - digit) / 10) return 0;
        parsed = parsed * 10 + digit;
    }
    *value = parsed;
    return cursor->current > start;
}

static int json_parse_int_array(json_cursor_t* cursor, int64_t* values,
                                size_t capacity, int* count) {
    json_skip_ws(cursor);
    if (cursor->current >= cursor->end || *cursor->current++ != '[') return 0;
    *count = 0;
    json_skip_ws(cursor);
    if (cursor->current < cursor->end && *cursor->current == ']') {
        cursor->current++;
        return 1;
    }
    for (;;) {
        uint64_t value;
        if (!json_parse_u64(cursor, &value) || value > INT64_MAX ||
            (size_t)*count >= capacity) return 0;
        values[(*count)++] = (int64_t)value;
        json_skip_ws(cursor);
        if (cursor->current >= cursor->end) return 0;
        if (*cursor->current == ']') { cursor->current++; return 1; }
        if (*cursor->current++ != ',') return 0;
    }
}

static int json_parse_tensor_descriptor(json_cursor_t* cursor,
                                        safetensor_entry_t* entry) {
    json_skip_ws(cursor);
    if (cursor->current >= cursor->end || *cursor->current++ != '{') return 0;
    int has_dtype = 0, has_shape = 0, has_offsets = 0;
    json_skip_ws(cursor);
    if (cursor->current < cursor->end && *cursor->current == '}') return 0;
    for (;;) {
        char key[64];
        if (!json_parse_string(cursor, key, sizeof(key))) return 0;
        json_skip_ws(cursor);
        if (cursor->current >= cursor->end || *cursor->current++ != ':') return 0;
        if (strcmp(key, "dtype") == 0) {
            if (has_dtype) return 0;
            if (!json_parse_string(cursor, entry->dtype, sizeof(entry->dtype))) return 0;
            has_dtype = 1;
        } else if (strcmp(key, "shape") == 0) {
            if (has_shape) return 0;
            if (!json_parse_int_array(cursor, entry->shape, BDNA_MAX_DIMS,
                                      &entry->ndim)) return 0;
            has_shape = 1;
        } else if (strcmp(key, "data_offsets") == 0) {
            if (has_offsets) return 0;
            int count = 0;
            int64_t offsets[2];
            if (!json_parse_int_array(cursor, offsets, 2, &count) || count != 2 ||
                offsets[0] < 0 || offsets[1] < 0) return 0;
            entry->data_start = (uint64_t)offsets[0];
            entry->data_end = (uint64_t)offsets[1];
            has_offsets = 1;
        } else if (!json_skip_value(cursor, 1)) return 0;
        json_skip_ws(cursor);
        if (cursor->current >= cursor->end) return 0;
        if (*cursor->current == '}') {
            cursor->current++;
            return has_dtype && has_shape && has_offsets;
        }
        if (*cursor->current++ != ',') return 0;
    }
}

static int safetensor_offset_compare(const void* left, const void* right) {
    const safetensor_entry_t* a = (const safetensor_entry_t*)left;
    const safetensor_entry_t* b = (const safetensor_entry_t*)right;
    return a->data_start < b->data_start ? -1 :
           a->data_start > b->data_start ? 1 : 0;
}

static void set_loader_error(char* error_message, size_t error_capacity,
                             const char* message) {
    if (error_message && error_capacity) {
        snprintf(error_message, error_capacity, "%s", message);
    }
}

static int model_required_bytes(const bdna_model_config_t* config,
                                uint64_t weights_bytes, size_t* required) {
    if (weights_bytes > SIZE_MAX) return 0;
    size_t kv_dimension;
    size_t cache_elements;
    size_t cache_bytes;
    size_t scratch_elements = 0;
    size_t kv_scratch_elements;
    size_t intermediate_scratch_elements;
    size_t scratch_bytes;
    size_t total_bytes;
    if (!checked_size_mul((size_t)config->num_key_value_heads,
                          (size_t)config->head_dim, &kv_dimension) ||
        !checked_size_mul((size_t)config->num_hidden_layers,
                          (size_t)config->context_length, &cache_elements) ||
        !checked_size_mul(cache_elements, kv_dimension, &cache_elements) ||
        !checked_size_mul(cache_elements, sizeof(float), &cache_bytes) ||
        !checked_size_mul(cache_bytes, 2, &cache_bytes) ||
        !checked_size_mul((size_t)config->hidden_size, 9, &scratch_elements) ||
        !checked_size_mul(kv_dimension, 2, &kv_scratch_elements) ||
        !checked_size_add(scratch_elements, kv_scratch_elements,
                          &scratch_elements) ||
        !checked_size_mul((size_t)config->intermediate_size, 2,
                          &intermediate_scratch_elements) ||
        !checked_size_add(scratch_elements, intermediate_scratch_elements,
                          &scratch_elements) ||
        !checked_size_add(scratch_elements,
                          (size_t)config->vocabulary_size, &scratch_elements) ||
        !checked_size_add(scratch_elements,
                          (size_t)config->context_length, &scratch_elements) ||
        !checked_size_mul(scratch_elements, sizeof(float), &scratch_bytes) ||
        !checked_size_add((size_t)weights_bytes, cache_bytes, &total_bytes) ||
        !checked_size_add(total_bytes, scratch_bytes, &total_bytes)) return 0;
    *required = total_bytes;
    return 1;
}

static bdna_status_t write_safetensors_as_bdm(
    FILE* source, FILE* destination, safetensor_entry_t* entries, size_t count,
    uint64_t data_start, uint64_t data_size) {
    uint64_t expected_offset = 0;
    qsort(entries, count, sizeof(*entries), safetensor_offset_compare);
    for (size_t i = 0; i < count; i++) {
        safetensor_entry_t* entry = &entries[i];
        if (entry->data_start != expected_offset ||
            entry->data_end < entry->data_start ||
            entry->data_end > data_size) return BDNA_ERR_CORRUPT;
        if (entry->ndim <= 0) return BDNA_ERR_SHAPE;
        if (strcmp(entry->dtype, "F32") != 0) return BDNA_ERR_DTYPE;
        size_t element_count = 1;
        for (int d = 0; d < entry->ndim; d++) {
            if (entry->shape[d] <= 0 ||
                !checked_size_mul(element_count, (size_t)entry->shape[d],
                                  &element_count)) return BDNA_ERR_SHAPE;
        }
        size_t expected_bytes;
        if (!checked_size_mul(element_count, sizeof(float), &expected_bytes) ||
            entry->data_end - entry->data_start != expected_bytes) {
            return BDNA_ERR_SHAPE;
        }
        expected_offset = entry->data_end;
    }
    if (expected_offset != data_size || count > UINT32_MAX) {
        return BDNA_ERR_CORRUPT;
    }

    uint32_t version = BDM_VERSION;
    uint32_t tensor_count = (uint32_t)count;
    if (fwrite(BDM_MAGIC, 1, 4, destination) != 4 ||
        fwrite(&version, sizeof(version), 1, destination) != 1 ||
        fwrite(&tensor_count, sizeof(tensor_count), 1, destination) != 1) {
        return BDNA_ERR_IO;
    }

    uint8_t buffer[65536];
    for (size_t i = 0; i < count; i++) {
        safetensor_entry_t* entry = &entries[i];
        uint32_t name_size = (uint32_t)strlen(entry->name);
        uint32_t ndim = (uint32_t)entry->ndim;
        uint32_t dtype = (uint32_t)BDNA_F32;
        uint64_t bytes = entry->data_end - entry->data_start;
        if (!name_size || name_size >= sizeof(entry->name) ||
            fwrite(&name_size, sizeof(name_size), 1, destination) != 1 ||
            fwrite(entry->name, 1, name_size, destination) != name_size ||
            fwrite(&ndim, sizeof(ndim), 1, destination) != 1 ||
            fwrite(&dtype, sizeof(dtype), 1, destination) != 1 ||
            fwrite(&bytes, sizeof(bytes), 1, destination) != 1 ||
            fwrite(entry->shape, sizeof(int64_t), entry->ndim, destination) !=
                (size_t)entry->ndim) return BDNA_ERR_IO;

        uint64_t source_offset = data_start + entry->data_start;
        if (source_offset > LONG_MAX ||
            fseek(source, (long)source_offset, SEEK_SET) != 0) {
            return BDNA_ERR_IO;
        }
        uint64_t remaining = bytes;
        while (remaining) {
            size_t chunk = remaining < sizeof(buffer) ? (size_t)remaining : sizeof(buffer);
            if (fread(buffer, 1, chunk, source) != chunk ||
                fwrite(buffer, 1, chunk, destination) != chunk) {
                return BDNA_ERR_IO;
            }
            remaining -= chunk;
        }
    }
    return fflush(destination) == 0 ? BDNA_OK : BDNA_ERR_IO;
}

bdna_status_t bdna_native_model_load_safetensors_ex(
    const char* weights_path, const bdna_model_config_t* config,
    bdna_model_t** model_out, char* error_message, size_t error_capacity) {
    if (model_out) *model_out = NULL;
    set_loader_error(error_message, error_capacity, "");
    if (!model_out || !weights_path || !config) {
        set_loader_error(error_message, error_capacity,
                         "model output, checkpoint path, and configuration are required");
        return BDNA_ERR_INVALID;
    }
    if (strcmp(config->weight_format, "safetensors") != 0) {
        set_loader_error(error_message, error_capacity,
                         "the configured weight format is not Safetensors");
        return BDNA_ERR_UNSUPPORTED;
    }
    bdna_status_t config_status = bdna_model_config_validate(config);
    if (config_status != BDNA_OK) {
        set_loader_error(error_message, error_capacity,
                         "model configuration is invalid or unsupported");
        return config_status;
    }
    FILE* source = fopen(weights_path, "rb");
    if (!source) {
        if (error_message && error_capacity) {
            snprintf(error_message, error_capacity, "unable to open checkpoint: %s",
                     strerror(errno));
        }
        return BDNA_ERR_IO;
    }
    if (fseek(source, 0, SEEK_END) != 0) {
        fclose(source);
        set_loader_error(error_message, error_capacity,
                         "unable to seek to checkpoint end");
        return BDNA_ERR_IO;
    }
    long file_size = ftell(source);
    if (file_size < 0 || fseek(source, 0, SEEK_SET) != 0) {
        fclose(source);
        set_loader_error(error_message, error_capacity,
                         "unable to determine checkpoint size");
        return BDNA_ERR_IO;
    }
    if (file_size < 8) {
        fclose(source);
        set_loader_error(error_message, error_capacity,
                         "checkpoint is shorter than its Safetensors header prefix");
        return BDNA_ERR_CORRUPT;
    }
    if ((uint64_t)file_size > config->memory_limit_bytes) {
        fclose(source);
        set_loader_error(error_message, error_capacity,
                         "checkpoint exceeds the configured model memory limit");
        return BDNA_ERR_NOMEM;
    }
    uint64_t header_size;
    if (fread(&header_size, sizeof(header_size), 1, source) != 1 ||
        header_size == 0 || header_size > 16U * 1024U * 1024U ||
        header_size > (uint64_t)file_size - 8) {
        fclose(source);
        set_loader_error(error_message, error_capacity,
                         "Safetensors header length is invalid or truncated");
        return BDNA_ERR_CORRUPT;
    }
    char* header = (char*)malloc((size_t)header_size + 1);
    if (!header) {
        fclose(source);
        set_loader_error(error_message, error_capacity,
                         "unable to allocate Safetensors header");
        return BDNA_ERR_NOMEM;
    }
    if (fread(header, 1, (size_t)header_size, source) != header_size) {
        free(header);
        fclose(source);
        set_loader_error(error_message, error_capacity,
                         "unable to read Safetensors header");
        return BDNA_ERR_IO;
    }
    header[header_size] = '\0';
    const char* data = header;
    json_cursor_t cursor = {data, data + header_size};
    safetensor_entry_t* entries = NULL;
    size_t count = 0;
    int parsed = 0;
    int header_closed = 0;
    int allocation_failed = 0;
    int metadata_seen = 0;
    json_skip_ws(&cursor);
    if (cursor.current < cursor.end && *cursor.current++ == '{') {
        parsed = 1;
        json_skip_ws(&cursor);
        while (cursor.current < cursor.end && *cursor.current != '}') {
            char key[256];
            if (!json_parse_string(&cursor, key, sizeof(key))) { parsed = 0; break; }
            json_skip_ws(&cursor);
            if (cursor.current >= cursor.end || *cursor.current++ != ':') { parsed = 0; break; }
            if (strcmp(key, "__metadata__") == 0) {
                if (metadata_seen) { parsed = 0; break; }
                metadata_seen = 1;
                if (!json_skip_value(&cursor, 1)) { parsed = 0; break; }
            } else {
                if (count >= 10000) { parsed = 0; break; }
                for (size_t index = 0; index < count; index++) {
                    if (strcmp(entries[index].name, key) == 0) {
                        parsed = 0;
                        break;
                    }
                }
                if (!parsed) break;
                safetensor_entry_t entry;
                memset(&entry, 0, sizeof(entry));
                memcpy(entry.name, key, strlen(key) + 1);
                if (!json_parse_tensor_descriptor(&cursor, &entry)) { parsed = 0; break; }
                safetensor_entry_t* new_entries =
                    (safetensor_entry_t*)realloc(entries, (count + 1) * sizeof(*entries));
                if (!new_entries) {
                    parsed = 0;
                    allocation_failed = 1;
                    break;
                }
                entries = new_entries;
                entries[count++] = entry;
            }
            json_skip_ws(&cursor);
            if (cursor.current >= cursor.end) { parsed = 0; break; }
            if (*cursor.current == '}') {
                cursor.current++;
                header_closed = 1;
                break;
            }
            if (*cursor.current++ != ',') { parsed = 0; break; }
            json_skip_ws(&cursor);
        }
    }
    json_skip_ws(&cursor);
    parsed = parsed && header_closed && cursor.current == cursor.end && count > 0;
    if (!parsed) {
        free(entries);
        free(header);
        fclose(source);
        set_loader_error(error_message, error_capacity,
                         allocation_failed ? "unable to allocate tensor metadata"
                                           : "Safetensors header JSON is invalid");
        return allocation_failed ? BDNA_ERR_NOMEM : BDNA_ERR_CORRUPT;
    }

    uint64_t data_offset = 8 + header_size;
    uint64_t tensor_data_size = (uint64_t)file_size - data_offset;
    size_t required_bytes;
    if (!model_required_bytes(config, tensor_data_size, &required_bytes) ||
        required_bytes > config->memory_limit_bytes) {
        free(entries);
        free(header);
        fclose(source);
        set_loader_error(error_message, error_capacity,
                         "model weights, KV cache, and scratch exceed the configured memory limit");
        return BDNA_ERR_NOMEM;
    }

    FILE* converted = tmpfile();
    if (!converted) {
        free(entries);
        free(header);
        fclose(source);
        set_loader_error(error_message, error_capacity,
                         "unable to create temporary model conversion file");
        return BDNA_ERR_IO;
    }
    bdna_status_t conversion_status =
        write_safetensors_as_bdm(source, converted, entries, count,
                                 data_offset, tensor_data_size);
    free(entries);
    free(header);
    fclose(source);
    if (conversion_status != BDNA_OK) {
        fclose(converted);
        const char* message = "Safetensors tensor data is corrupt";
        if (conversion_status == BDNA_ERR_DTYPE) {
            message = "Safetensors tensor type is unsupported";
        } else if (conversion_status == BDNA_ERR_SHAPE) {
            message = "Safetensors tensor dimensions or byte size are invalid";
        } else if (conversion_status == BDNA_ERR_IO) {
            message = "unable to read or convert Safetensors tensor data";
        }
        set_loader_error(error_message, error_capacity, message);
        return conversion_status;
    }

    bdna_model_config_t internal_config = *config;
    snprintf(internal_config.weight_format, sizeof(internal_config.weight_format), "BDM1");
    bdna_model_t* model = native_model_load_stream(converted, &internal_config);
    if (!model) {
        set_loader_error(error_message, error_capacity,
                         "converted checkpoint failed model validation or allocation");
        return BDNA_ERR_CORRUPT;
    }
    model->config = *config;
    *model_out = model;
    return BDNA_OK;
}

bdna_model_t* bdna_native_model_load_safetensors(
    const char* weights_path, const bdna_model_config_t* config) {
    bdna_model_t* model = NULL;
    (void)bdna_native_model_load_safetensors_ex(
        weights_path, config, &model, NULL, 0);
    return model;
}

bdna_status_t bdna_model_reset(bdna_model_t* model) {
    if (!model) return BDNA_ERR_INVALID;
    model->cache_length = 0;
    model->logits_valid = 0;
    size_t kv_dim = (size_t)model->config.num_key_value_heads * model->config.head_dim;
    size_t count = (size_t)model->config.num_hidden_layers *
                   model->cache_capacity * kv_dim;
    memset(model->k_cache, 0, count * sizeof(float));
    memset(model->v_cache, 0, count * sizeof(float));
    return BDNA_OK;
}

static void rms_norm(const float* input, const float* weight, float* output,
                     int size, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < size; i++) ss += input[i] * input[i];
    float inv = 1.0f / sqrtf(ss / (float)size + eps);
    for (int i = 0; i < size; i++) {
        output[i] = input[i] * inv * (weight ? weight[i] : 1.0f);
    }
}

static void layer_norm(const float* input, const float* weight, const float* bias,
                       float* output, int size, float eps) {
    float mean = 0.0f;
    for (int i = 0; i < size; i++) mean += input[i];
    mean /= (float)size;
    float variance = 0.0f;
    for (int i = 0; i < size; i++) {
        float delta = input[i] - mean;
        variance += delta * delta;
    }
    float inverse = 1.0f / sqrtf(variance / (float)size + eps);
    for (int i = 0; i < size; i++) {
        float normalized = (input[i] - mean) * inverse;
        output[i] = normalized * (weight ? weight[i] : 1.0f) +
                    (bias ? bias[i] : 0.0f);
    }
}

static void gemv(const float* weight, const float* input, float* output,
                 int out_size, int in_size) {
    for (int row = 0; row < out_size; row++) {
        float sum = 0.0f;
        const float* w = weight + (size_t)row * in_size;
        for (int col = 0; col < in_size; col++) sum += w[col] * input[col];
        output[row] = sum;
    }
}

static void apply_rope(float* vector, int num_heads, int head_dim,
                       size_t position, float theta) {
    for (int head = 0; head < num_heads; head++) {
        float* head_data = vector + (size_t)head * head_dim;
        for (int pair = 0; pair + 1 < head_dim; pair += 2) {
            float angle = (float)position /
                          powf(theta, (float)pair / (float)head_dim);
            float cos_angle = cosf(angle);
            float sin_angle = sinf(angle);
            float x = head_data[pair];
            float y = head_data[pair + 1];
            head_data[pair] = x * cos_angle - y * sin_angle;
            head_data[pair + 1] = x * sin_angle + y * cos_angle;
        }
    }
}

static float* logits_forward(bdna_model_t* model, int token_id, size_t position) {
    if ((unsigned)token_id >= (unsigned)model->config.vocabulary_size ||
        position >= (size_t)model->config.context_length) return NULL;

    bdna_weight_t* embd = weight_find(model, "token_embd.weight");
    if (strcmp(model->config.architecture, "tinystories-byte-gpt-v1") == 0) {
        embd = weight_find(model, "emb.weight");
        if (!embd) return NULL;
        int h = 128;
        int head_dim = 32;
        memcpy(model->hidden, embd->data + (size_t)token_id * h,
               (size_t)h * sizeof(float));

        for (int layer = 0; layer < 5; layer++) {
            char name[128];
            bdna_weight_t* weight;
            bdna_weight_t* bias;
            snprintf(name, sizeof(name), "blocks.%d.ln1.weight", layer);
            weight = weight_find(model, name);
            snprintf(name, sizeof(name), "blocks.%d.ln1.bias", layer);
            bias = weight_find(model, name);
            if (!weight || !bias) return NULL;
            layer_norm(model->hidden, weight->data, bias->data,
                       model->normalized, h, model->config.rms_norm_eps);

            snprintf(name, sizeof(name), "blocks.%d.qkv.weight", layer);
            weight = weight_find(model, name);
            if (!weight) return NULL;
            gemv(weight->data, model->normalized, model->qkv, 3 * h, h);
            memcpy(model->q, model->qkv, (size_t)h * sizeof(float));
            memcpy(model->k, model->qkv + h, (size_t)h * sizeof(float));
            memcpy(model->v, model->qkv + 2 * h, (size_t)h * sizeof(float));
            apply_rope(model->q, 4, head_dim, position, model->config.rope_theta);
            apply_rope(model->k, 4, head_dim, position, model->config.rope_theta);
            size_t cache_offset = (size_t)layer * model->cache_capacity * h +
                                  position * h;
            memcpy(model->k_cache + cache_offset, model->k, (size_t)h * sizeof(float));
            memcpy(model->v_cache + cache_offset, model->v, (size_t)h * sizeof(float));

            float scale = 1.0f / sqrtf((float)head_dim);
            for (int head = 0; head < 4; head++) {
                const float* q_head = model->q + (size_t)head * head_dim;
                float* out_head = model->attn + (size_t)head * head_dim;
                float max_score = -INFINITY;
                for (size_t past = 0; past <= position; past++) {
                    const float* k_head = model->k_cache + cache_offset -
                        position * h + past * h + (size_t)head * head_dim;
                    float score = 0.0f;
                    for (int d = 0; d < head_dim; d++) score += q_head[d] * k_head[d];
                    score *= scale;
                    model->scores[past] = score;
                    if (score > max_score) max_score = score;
                }
                float sum = 0.0f;
                for (size_t past = 0; past <= position; past++) {
                    model->scores[past] = expf(model->scores[past] - max_score);
                    sum += model->scores[past];
                }
                for (int d = 0; d < head_dim; d++) out_head[d] = 0.0f;
                for (size_t past = 0; past <= position; past++) {
                    float probability = model->scores[past] / sum;
                    const float* v_head = model->v_cache + cache_offset -
                        position * h + past * h + (size_t)head * head_dim;
                    for (int d = 0; d < head_dim; d++) {
                        out_head[d] += probability * v_head[d];
                    }
                }
            }

            snprintf(name, sizeof(name), "blocks.%d.o.weight", layer);
            weight = weight_find(model, name);
            if (!weight) return NULL;
            gemv(weight->data, model->attn, model->normalized, h, h);
            for (int d = 0; d < h; d++) model->hidden[d] += model->normalized[d];

            snprintf(name, sizeof(name), "blocks.%d.ln2.weight", layer);
            weight = weight_find(model, name);
            snprintf(name, sizeof(name), "blocks.%d.ln2.bias", layer);
            bias = weight_find(model, name);
            if (!weight || !bias) return NULL;
            layer_norm(model->hidden, weight->data, bias->data,
                       model->normalized, h, model->config.rms_norm_eps);
            snprintf(name, sizeof(name), "blocks.%d.up.weight", layer);
            weight = weight_find(model, name);
            if (!weight) return NULL;
            gemv(weight->data, model->normalized, model->up, 512, h);
            for (int d = 0; d < 512; d++) {
                model->up[d] = 0.5f * model->up[d] *
                    (1.0f + erff(model->up[d] * 0.7071067811865475f));
            }
            snprintf(name, sizeof(name), "blocks.%d.down.weight", layer);
            weight = weight_find(model, name);
            if (!weight) return NULL;
            gemv(weight->data, model->up, model->normalized, h, 512);
            for (int d = 0; d < h; d++) model->hidden[d] += model->normalized[d];
        }

        bdna_weight_t* final_weight = weight_find(model, "lnf.weight");
        bdna_weight_t* final_bias = weight_find(model, "lnf.bias");
        if (!final_weight || !final_bias) return NULL;
        layer_norm(model->hidden, final_weight->data, final_bias->data,
                   model->normalized, h, model->config.rms_norm_eps);
        gemv(embd->data, model->normalized, model->logits, 256, h);
        model->logits_valid = 1;
        return model->logits;
    }
    if (!embd) return NULL;
    int h = model->config.hidden_size;
    memcpy(model->hidden, embd->data + (size_t)token_id * h, (size_t)h * sizeof(float));

    int kv_dim = model->config.num_key_value_heads * model->config.head_dim;
    int kv_dim_head = model->config.head_dim;
    int q_per_kv = model->config.num_attention_heads / model->config.num_key_value_heads;

    for (int layer = 0; layer < model->config.num_hidden_layers; layer++) {
        char name[128];
        bdna_weight_t* weight;
        snprintf(name, sizeof(name), "blk.%d.attn_norm.weight", layer);
        weight = weight_find(model, name);
        if (!weight) return NULL;
        rms_norm(model->hidden, weight->data,
                 model->normalized, h, model->config.rms_norm_eps);

        snprintf(name, sizeof(name), "blk.%d.attn_q.weight", layer);
        weight = weight_find(model, name);
        if (!weight) return NULL;
        gemv(weight->data, model->normalized, model->q, h, h);
        apply_rope(model->q, model->config.num_attention_heads,
                   model->config.head_dim, position, model->config.rope_theta);

        snprintf(name, sizeof(name), "blk.%d.attn_k.weight", layer);
        weight = weight_find(model, name);
        if (!weight) return NULL;
        gemv(weight->data, model->normalized, model->k, kv_dim, h);
        apply_rope(model->k, model->config.num_key_value_heads,
                   model->config.head_dim, position, model->config.rope_theta);

        snprintf(name, sizeof(name), "blk.%d.attn_v.weight", layer);
        weight = weight_find(model, name);
        if (!weight) return NULL;
        gemv(weight->data, model->normalized, model->v, kv_dim, h);

        size_t kv_offset = (size_t)layer * model->cache_capacity * kv_dim +
                           position * kv_dim;
        memcpy(model->k_cache + kv_offset, model->k, (size_t)kv_dim * sizeof(float));
        memcpy(model->v_cache + kv_offset, model->v, (size_t)kv_dim * sizeof(float));

        memset(model->attn, 0, (size_t)h * sizeof(float));
        float scale = 1.0f / sqrtf((float)model->config.head_dim);
        for (int q_head = 0; q_head < model->config.num_attention_heads; q_head++) {
            int kv_head = q_head / q_per_kv;
            const float* q_data = model->q + (size_t)q_head * kv_dim_head;
            float* out_head = model->attn + (size_t)q_head * kv_dim_head;
            float max_score = -INFINITY;
            for (size_t past = 0; past <= position; past++) {
                const float* k_data = model->k_cache +
                    (size_t)layer * model->cache_capacity * kv_dim +
                    past * kv_dim + (size_t)kv_head * kv_dim_head;
                float score = 0.0f;
                for (int d = 0; d < kv_dim_head; d++) score += q_data[d] * k_data[d];
                score *= scale;
                model->scores[past] = score;
                if (score > max_score) max_score = score;
            }
            float sum = 0.0f;
            for (size_t past = 0; past <= position; past++) {
                model->scores[past] = expf(model->scores[past] - max_score);
                sum += model->scores[past];
            }
            for (int d = 0; d < kv_dim_head; d++) out_head[d] = 0.0f;
            for (size_t past = 0; past <= position; past++) {
                float prob = model->scores[past] / sum;
                const float* v_data = model->v_cache +
                    (size_t)layer * model->cache_capacity * kv_dim +
                    past * kv_dim + (size_t)kv_head * kv_dim_head;
                for (int d = 0; d < kv_dim_head; d++) out_head[d] += prob * v_data[d];
            }
        }

        snprintf(name, sizeof(name), "blk.%d.attn_o.weight", layer);
        weight = weight_find(model, name);
        if (!weight) return NULL;
        gemv(weight->data, model->attn, model->normalized, h, h);
        for (int d = 0; d < h; d++) model->hidden[d] += model->normalized[d];

        snprintf(name, sizeof(name), "blk.%d.ffn_norm.weight", layer);
        weight = weight_find(model, name);
        if (!weight) return NULL;
        rms_norm(model->hidden, weight->data,
                 model->normalized, h, model->config.rms_norm_eps);

        snprintf(name, sizeof(name), "blk.%d.ffn_gate.weight", layer);
        weight = weight_find(model, name);
        if (!weight) return NULL;
        gemv(weight->data, model->normalized, model->gate,
             model->config.intermediate_size, h);
        snprintf(name, sizeof(name), "blk.%d.ffn_up.weight", layer);
        weight = weight_find(model, name);
        if (!weight) return NULL;
        gemv(weight->data, model->normalized, model->up,
             model->config.intermediate_size, h);
        for (int d = 0; d < model->config.intermediate_size; d++) {
            float x = model->gate[d];
            float silu = x / (1.0f + expf(-x));
            model->gate[d] = silu * model->up[d];
        }
        snprintf(name, sizeof(name), "blk.%d.ffn_down.weight", layer);
        weight = weight_find(model, name);
        if (!weight) return NULL;
        gemv(weight->data, model->gate, model->normalized,
             h, model->config.intermediate_size);
        for (int d = 0; d < h; d++) model->hidden[d] += model->normalized[d];
    }

    bdna_weight_t* final_norm = weight_find(model, "final_norm.weight");
    if (!final_norm) return NULL;
    rms_norm(model->hidden, final_norm->data,
             model->normalized, h, model->config.rms_norm_eps);
    bdna_weight_t* lm_head = weight_find(model, "lm_head.weight");
    if (!lm_head) return NULL;
    gemv(lm_head->data, model->normalized, model->logits,
         model->config.vocabulary_size, h);
    model->logits_valid = 1;
    return model->logits;
}

static int model_logits_finite(const bdna_model_t* model);

bdna_status_t bdna_model_prefill(bdna_model_t* model, const int* token_ids,
                                 size_t token_count) {
    if (!model || (!token_ids && token_count)) return BDNA_ERR_INVALID;
    if (token_count > model->cache_capacity - model->cache_length) return BDNA_ERR_SHAPE;
    for (size_t i = 0; i < token_count; i++) {
        if ((unsigned)token_ids[i] >= (unsigned)model->config.vocabulary_size) {
            return BDNA_ERR_INVALID;
        }
    }
    for (size_t i = 0; i < token_count; i++) {
        if (!logits_forward(model, token_ids[i], model->cache_length) ||
            !model_logits_finite(model)) {
            model->logits_valid = 0;
            return BDNA_ERR_CORRUPT;
        }
        model->cache_length++;
    }
    return BDNA_OK;
}

bdna_status_t bdna_model_decode(bdna_model_t* model, int input_token_id,
                                int* output_token_id) {
    if (!model || !output_token_id) return BDNA_ERR_INVALID;
    if ((unsigned)input_token_id >= (unsigned)model->config.vocabulary_size ||
        model->cache_length >= model->cache_capacity) return BDNA_ERR_INVALID;
    float* logits = logits_forward(model, input_token_id, model->cache_length);
    if (!logits || !model_logits_finite(model)) {
        model->logits_valid = 0;
        return BDNA_ERR_CORRUPT;
    }
    int best = 0;
    float best_value = logits[0];
    for (int i = 1; i < model->config.vocabulary_size; i++) {
        if (logits[i] > best_value) {
            best_value = logits[i];
            best = i;
        }
    }
    model->cache_length++;
    *output_token_id = best;
    return BDNA_OK;
}

static int model_logits_finite(const bdna_model_t* model) {
    if (!model || !model->logits_valid) return 0;
    for (int i = 0; i < model->config.vocabulary_size; i++) {
        if (!f32_is_finite(model->logits[i])) return 0;
    }
    return 1;
}

bdna_status_t bdna_model_get_logits(const bdna_model_t* model, float* output,
                                   size_t output_capacity) {
    if (!model || !output) return BDNA_ERR_INVALID;
    if (!model->logits_valid) return BDNA_ERR_INVALID;
    if (!model_logits_finite(model)) return BDNA_ERR_CORRUPT;
    if (output_capacity < (size_t)model->config.vocabulary_size) return BDNA_ERR_NOMEM;
    memcpy(output, model->logits,
           (size_t)model->config.vocabulary_size * sizeof(float));
    return BDNA_OK;
}

static unsigned int xorshift(unsigned int* state) {
    unsigned int x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

typedef struct {
    int id;
    float probability;
} bdna_candidate_t;

static int candidate_compare(const void* left, const void* right) {
    const bdna_candidate_t* a = (const bdna_candidate_t*)left;
    const bdna_candidate_t* b = (const bdna_candidate_t*)right;
    return a->probability < b->probability ? 1 :
           a->probability > b->probability ? -1 : 0;
}

static bdna_status_t sample_logits(bdna_model_t* model, const float* logits,
                                   const bdna_generation_config_t* generation,
                                   int* output_token_id) {
    if (!model || !logits || !generation || !output_token_id) {
        return BDNA_ERR_INVALID;
    }
    int vocab = model->config.vocabulary_size;
    if (!generation || generation->temperature == 0.0f) {
        int best = 0;
        float value = logits[0];
        if (!f32_is_finite(value)) return BDNA_ERR_CORRUPT;
        for (int i = 1; i < vocab; i++) {
            if (!f32_is_finite(logits[i])) return BDNA_ERR_CORRUPT;
            if (logits[i] > value) { value = logits[i]; best = i; }
        }
        *output_token_id = best;
        return BDNA_OK;
    }
    bdna_candidate_t* candidates =
        (bdna_candidate_t*)calloc((size_t)vocab, sizeof(*candidates));
    if (!candidates) return BDNA_ERR_NOMEM;
    float max_logit = logits[0];
    for (int i = 0; i < vocab; i++) {
        if (!f32_is_finite(logits[i])) {
            free(candidates);
            return BDNA_ERR_CORRUPT;
        }
        if (logits[i] > max_logit) max_logit = logits[i];
    }
    float sum = 0.0f;
    for (int i = 0; i < vocab; i++) {
        candidates[i].id = i;
        float delta = (logits[i] - max_logit) / generation->temperature;
        candidates[i].probability = expf(delta);
        sum += candidates[i].probability;
    }
    if (!f32_is_finite(sum) || sum <= 0.0f) {
        free(candidates);
        return BDNA_ERR_CORRUPT;
    }
    for (int i = 0; i < vocab; i++) candidates[i].probability /= sum;
    qsort(candidates, (size_t)vocab, sizeof(*candidates), candidate_compare);

    size_t limit = (generation->top_k > 0 && generation->top_k < vocab)
        ? (size_t)generation->top_k : (size_t)vocab;
    float retained_sum = 0.0f;
    for (size_t i = 0; i < limit; i++) {
        retained_sum += candidates[i].probability;
        if (generation->top_p > 0.0f && generation->top_p < 1.0f &&
            retained_sum >= generation->top_p) {
            limit = i + 1;
            break;
        }
    }
    if (limit == 0) { free(candidates); return BDNA_ERR_INVALID; }
    retained_sum = 0.0f;
    for (size_t i = 0; i < limit; i++) retained_sum += candidates[i].probability;
    unsigned int value = xorshift(&model->rng_state);
    float draw = ((value >> 8) / 16777216.0f) * retained_sum;
    float cumulative = 0.0f;
    int selected = candidates[limit - 1].id;
    for (size_t i = 0; i < limit; i++) {
        cumulative += candidates[i].probability;
        if (draw <= cumulative) { selected = candidates[i].id; break; }
    }
    free(candidates);
    *output_token_id = selected;
    return BDNA_OK;
}

bdna_status_t bdna_model_generate(bdna_model_t* model,
                                  const bdna_model_tokenizer_t* tokenizer,
                                  const int* prompt_ids, size_t prompt_count,
                                  const bdna_generation_config_t* generation,
                                  int* output_ids, size_t output_capacity,
                                  size_t* output_count) {
    if (!model || !tokenizer || !generation || !output_count) return BDNA_ERR_INVALID;
    if (!output_ids && output_capacity) return BDNA_ERR_INVALID;
    *output_count = 0;
    if (!f32_is_finite(generation->temperature) ||
        !f32_is_finite(generation->top_p) ||
        generation->temperature < 0.0f || generation->top_p < 0.0f ||
        generation->top_p > 1.0f || generation->top_k < 0 ||
        generation->max_new_tokens < 0) return BDNA_ERR_INVALID;
    if ((strcmp(model->config.architecture, "tinystories-byte-gpt-v1") == 0) !=
        tokenizer->byte_level) return BDNA_ERR_INVALID;
    model->rng_state = generation->seed ? generation->seed : 1;

    if (prompt_count > 0) {
        if (!prompt_ids) return BDNA_ERR_INVALID;
        bdna_status_t status = bdna_model_prefill(model, prompt_ids, prompt_count);
        if (status != BDNA_OK) return status;
    } else if (!model->logits_valid) {
        int start_token = model->config.bos_token_id;
        if (start_token < 0) start_token = 0;
        if ((unsigned)start_token >= (unsigned)model->config.vocabulary_size ||
            model->cache_length >= model->cache_capacity) return BDNA_ERR_INVALID;
        if (!logits_forward(model, start_token, model->cache_length)) return BDNA_ERR_CORRUPT;
        model->cache_length++;
    }

    for (int step = 0; step < generation->max_new_tokens; step++) {
        if (*output_count >= output_capacity) return BDNA_ERR_NOMEM;
        if (!model->logits_valid) return BDNA_ERR_INVALID;
        int next;
        bdna_status_t sample_status =
            sample_logits(model, model->logits, generation, &next);
        if (sample_status != BDNA_OK) return sample_status;
        output_ids[*output_count] = next;
        (*output_count)++;
        if (model->config.eos_token_id >= 0 &&
            next == model->config.eos_token_id) break;
        if (step + 1 < generation->max_new_tokens) {
            if (model->cache_length >= model->cache_capacity) break;
            if (!logits_forward(model, next, model->cache_length) ||
                !model_logits_finite(model)) {
                model->logits_valid = 0;
                return BDNA_ERR_CORRUPT;
            }
            model->cache_length++;
        }
    }
    return BDNA_OK;
}
