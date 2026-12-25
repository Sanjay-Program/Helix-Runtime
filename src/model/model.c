#include "bdna_model.h"
#include <ctype.h>
#include <errno.h>
#include <float.h>
#include <math.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdatomic.h>
#include <string.h>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define BDNA_MODEL_HAS_X86_TARGET_INTRINSICS 1
#endif
#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>

_Static_assert(sizeof(float) == sizeof(uint32_t) && FLT_RADIX == 2 &&
               FLT_MANT_DIG == 24,
               "BDNA F32 model weights require IEEE-754 binary32 floats");

#define BDM_MAGIC "BDM1"
#define BDM_VERSION 1

static int f32_is_finite(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    /* Keep the bit test observable when -ffast-math implies finite math. */
    volatile uint32_t observed = bits;
    return (observed & UINT32_C(0x7f800000)) != UINT32_C(0x7f800000);
}

typedef struct {
    char* name;
    int ndim;
    int64_t shape[BDNA_MAX_DIMS];
    bdna_dtype_t dtype;
    float* data;
    int8_t* q8_data;
    float* q8_scales;
    size_t q8_rows;
    size_t q8_columns;
    size_t count;
} bdna_weight_t;

typedef struct {
    int id;
    float probability;
} bdna_candidate_t;

typedef struct {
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
    bdna_candidate_t* candidates;
    size_t cache_bytes;
    size_t scratch_bytes;
    size_t allocation_count;
    int logits_valid;
} bdna_model_state_t;

typedef struct {
    atomic_flag lock;
    size_t active_contexts;
    int closing;
} bdna_model_lifecycle_t;

struct bdna_model {
    bdna_model_config_t config;
    bdna_weight_t* weights;
    size_t weight_count;
    bdna_model_state_t state;
    size_t allocated_bytes;
    int quantized;
    bdna_model_lifecycle_t* lifecycle;
};

struct bdna_context {
    bdna_model_t* model;
    bdna_model_state_t state;
    size_t max_context_tokens;
    size_t memory_limit_bytes;
    unsigned int initial_rng_state;
    int enable_sampling;
    int finished;
    atomic_flag in_use;
};

struct bdna_model_tokenizer {
    char** pieces;
    int* ids;
    size_t count;
    int byte_level;
    int byte_bpe;
    int* vocab_slots;
    size_t vocab_slot_count;
    uint32_t* merge_left;
    uint32_t* merge_right;
    uint32_t* merge_output;
    uint32_t* merge_slots;
    size_t merge_slot_count;
    size_t merge_count;
    int byte_ids[256];
    char** special_tokens;
    int* special_ids;
    size_t special_count;
    pcre2_code* pretokenizer;
};

static uint64_t tokenizer_hash_pair(uint32_t left, uint32_t right);
static bdna_status_t load_json_model_config(const char* text,
                                            bdna_model_config_t* config);
static bdna_status_t model_state_allocate(
    const bdna_model_config_t* config, bdna_model_state_t* state,
    size_t cache_capacity, uint64_t memory_limit_bytes, size_t base_bytes,
    int conservative_limit);

static void model_lifecycle_lock(bdna_model_lifecycle_t* lifecycle) {
    while (atomic_flag_test_and_set_explicit(&lifecycle->lock,
                                              memory_order_acquire)) {
    }
}

static void model_lifecycle_unlock(bdna_model_lifecycle_t* lifecycle) {
    atomic_flag_clear_explicit(&lifecycle->lock, memory_order_release);
}

static int model_lifecycle_init(bdna_model_t* model) {
    model->lifecycle =
        (bdna_model_lifecycle_t*)calloc(1, sizeof(*model->lifecycle));
    if (!model->lifecycle) return 0;
    atomic_flag_clear(&model->lifecycle->lock);
    return 1;
}

static int context_try_enter(bdna_context_t* context) {
    return !atomic_flag_test_and_set_explicit(&context->in_use,
                                               memory_order_acquire);
}

static void context_leave(bdna_context_t* context) {
    atomic_flag_clear_explicit(&context->in_use, memory_order_release);
}

static void model_state_free(bdna_model_state_t* state) {
    if (!state) return;
    free(state->k_cache);
    free(state->v_cache);
    free(state->hidden);
    free(state->normalized);
    free(state->q);
    free(state->k);
    free(state->v);
    free(state->attn);
    free(state->gate);
    free(state->up);
    free(state->logits);
    free(state->qkv);
    free(state->scores);
    free(state->candidates);
    memset(state, 0, sizeof(*state));
}

static void model_free(bdna_model_t* model) {
    if (!model) return;
    model_state_free(&model->state);
    if (model->weights) {
        for (size_t i = 0; i < model->weight_count; i++) {
            free(model->weights[i].name);
            free(model->weights[i].data);
            free(model->weights[i].q8_data);
            free(model->weights[i].q8_scales);
        }
    }
    free(model->weights);
    free(model->lifecycle);
    free(model);
}

static void model_release_context(bdna_model_t* model) {
    bdna_model_lifecycle_t* lifecycle = model->lifecycle;
    model_lifecycle_lock(lifecycle);
    if (lifecycle->active_contexts > 0) lifecycle->active_contexts--;
    int release_model = lifecycle->closing && lifecycle->active_contexts == 0;
    model_lifecycle_unlock(lifecycle);
    if (release_model) model_free(model);
}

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

static char* find_key_value_string(char* text, const char* key) {
    static _Thread_local char value[4096];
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
                if (length >= sizeof(value)) {
                    value[0] = '\0';
                    return value;
                }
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

static int parse_key_value_integer(const char* value, int* result) {
    errno = 0;
    char* end = NULL;
    long parsed = strtol(value, &end, 10);
    if (errno || end == value || *end != '\0' ||
        parsed < INT_MIN || parsed > INT_MAX) return 0;
    *result = (int)parsed;
    return 1;
}

static int parse_key_value_float(const char* value, float* result) {
    errno = 0;
    char* end = NULL;
    float parsed = strtof(value, &end);
    if (errno || end == value || *end != '\0' || !f32_is_finite(parsed)) {
        return 0;
    }
    *result = parsed;
    return 1;
}

static bdna_status_t validate_key_value_config(const char* text) {
    static const char* const allowed_fields[] = {
        "architecture", "weight_format", "model_type", "vocabulary_size",
        "vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers",
        "num_attention_heads", "num_key_value_heads", "head_dim",
        "context_length", "max_position_embeddings", "bos_token_id",
        "eos_token_id", "pad_token_id", "memory_limit_mib",
        "tie_word_embeddings", "pretraining_tp", "rms_norm_eps", "rope_theta",
        "attention_dropout", "hidden_act", "attention_bias", "mlp_bias",
        "rope_scaling"
    };
    static const char* const integer_fields[] = {
        "vocabulary_size", "vocab_size", "hidden_size", "intermediate_size",
        "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
        "head_dim", "context_length", "max_position_embeddings",
        "bos_token_id", "eos_token_id", "pad_token_id", "memory_limit_mib",
        "tie_word_embeddings", "pretraining_tp"
    };
    static const char* const float_fields[] = {
        "rms_norm_eps", "rope_theta", "attention_dropout"
    };
    static const char* const string_fields[] = {
        "architecture", "weight_format", "model_type", "hidden_act"
    };
    uint64_t seen_fields = 0;
    const char* line = text;
    while (*line) {
        const char* line_end = strpbrk(line, "\r\n");
        const char* end = line_end ? line_end : line + strlen(line);
        const char* start = line;
        while (start < end && isspace((unsigned char)*start)) start++;
        if (start < end && *start != '#') {
            const char* separator = memchr(start, '=', (size_t)(end - start));
            if (!separator) return BDNA_ERR_CORRUPT;
            const char* key_end = separator;
            while (key_end > start && isspace((unsigned char)key_end[-1])) {
                key_end--;
            }
            const char* value_start = separator + 1;
            while (value_start < end &&
                   isspace((unsigned char)*value_start)) value_start++;
            while (end > value_start &&
                   isspace((unsigned char)end[-1])) end--;
            size_t key_length = (size_t)(key_end - start);
            if (!key_length || key_length >= 128) return BDNA_ERR_CORRUPT;
            char key[128];
            memcpy(key, start, key_length);
            key[key_length] = '\0';
            size_t field_index = 0;
            while (field_index < sizeof(allowed_fields) /
                                 sizeof(allowed_fields[0]) &&
                   strcmp(key, allowed_fields[field_index]) != 0) {
                field_index++;
            }
            if (field_index == sizeof(allowed_fields) /
                               sizeof(allowed_fields[0])) {
                return BDNA_ERR_UNSUPPORTED;
            }
            uint64_t field_bit = UINT64_C(1) << field_index;
            if (seen_fields & field_bit) return BDNA_ERR_CORRUPT;
            seen_fields |= field_bit;
            size_t value_length = (size_t)(end - value_start);
            if (value_length >= 4096) return BDNA_ERR_CORRUPT;
            char value[4096];
            memcpy(value, value_start, value_length);
            value[value_length] = '\0';
            int recognized = 0;
            for (size_t i = 0; i < sizeof(integer_fields) /
                                    sizeof(integer_fields[0]); i++) {
                if (strcmp(key, integer_fields[i]) == 0) {
                    int parsed;
                    if (!parse_key_value_integer(value, &parsed)) {
                        return BDNA_ERR_INVALID;
                    }
                    if (strcmp(key, "memory_limit_mib") == 0 && parsed <= 0) {
                        return BDNA_ERR_INVALID;
                    }
                    if (strcmp(key, "tie_word_embeddings") == 0 &&
                        parsed != 0 && parsed != 1) return BDNA_ERR_INVALID;
                    if (strcmp(key, "pretraining_tp") == 0 && parsed != 1) {
                        return BDNA_ERR_UNSUPPORTED;
                    }
                    recognized = 1;
                    break;
                }
            }
            if (!recognized) {
                for (size_t i = 0; i < sizeof(float_fields) /
                                        sizeof(float_fields[0]); i++) {
                    if (strcmp(key, float_fields[i]) == 0) {
                        float parsed;
                        if (!parse_key_value_float(value, &parsed)) {
                            return BDNA_ERR_INVALID;
                        }
                        if (strcmp(key, "attention_dropout") == 0 &&
                            parsed != 0.0f) return BDNA_ERR_UNSUPPORTED;
                        recognized = 1;
                        break;
                    }
                }
            }
            if (!recognized) {
                for (size_t i = 0; i < sizeof(string_fields) /
                                        sizeof(string_fields[0]); i++) {
                    if (strcmp(key, string_fields[i]) == 0) {
                        if (!value_length) return BDNA_ERR_INVALID;
                        recognized = 1;
                        break;
                    }
                }
            }
            if (!recognized &&
                (strcmp(key, "attention_bias") == 0 ||
                 strcmp(key, "mlp_bias") == 0)) {
                if (strcmp(value, "true") != 0 && strcmp(value, "false") != 0 &&
                    strcmp(value, "0") != 0 && strcmp(value, "1") != 0) {
                    return BDNA_ERR_INVALID;
                }
                if (strcmp(value, "true") == 0 || strcmp(value, "1") == 0) {
                    return BDNA_ERR_UNSUPPORTED;
                }
                recognized = 1;
            }
            if (!recognized && strcmp(key, "rope_scaling") == 0) {
                if (strcmp(value, "null") != 0) return BDNA_ERR_UNSUPPORTED;
                recognized = 1;
            }
            if (!recognized) return BDNA_ERR_UNSUPPORTED;
        }
        if (!line_end) break;
        line = line_end + 1;
        if (*line == '\n' && line[-1] == '\r') line++;
    }
    if ((seen_fields & (UINT64_C(1) << 3)) &&
        (seen_fields & (UINT64_C(1) << 4))) return BDNA_ERR_CORRUPT;
    if ((seen_fields & (UINT64_C(1) << 11)) &&
        (seen_fields & (UINT64_C(1) << 12))) return BDNA_ERR_CORRUPT;
    return BDNA_OK;
}

bdna_status_t bdna_model_config_load(const char* path, bdna_model_config_t* config) {
    if (!path || !config) return BDNA_ERR_INVALID;
    bdna_model_config_init(config);
    char* text = read_text_file(path);
    if (!text) return BDNA_ERR_IO;

    const char* first = text;
    while (*first && isspace((unsigned char)*first)) first++;
    if (*first == '{') {
        bdna_status_t status = load_json_model_config(text, config);
        free(text);
        if (status != BDNA_OK) return status;
        return bdna_model_config_validate(config);
    }
    bdna_status_t status = validate_key_value_config(text);
    if (status != BDNA_OK) {
        free(text);
        return status;
    }

    char* value = find_key_value_string(text, "architecture");
    if (value) snprintf(config->architecture, sizeof(config->architecture), "%s", value);
    value = find_key_value_string(text, "weight_format");
    if (value) snprintf(config->weight_format, sizeof(config->weight_format), "%s", value);
    config->vocabulary_size = find_key_value_int(
        text, "vocabulary_size",
        find_key_value_int(text, "vocab_size", config->vocabulary_size));
    config->hidden_size = find_key_value_int(text, "hidden_size", config->hidden_size);
    config->intermediate_size = find_key_value_int(
        text, "intermediate_size", config->intermediate_size);
    config->num_hidden_layers = find_key_value_int(
        text, "num_hidden_layers", config->num_hidden_layers);
    config->num_attention_heads = find_key_value_int(
        text, "num_attention_heads", config->num_attention_heads);
    config->num_key_value_heads = find_key_value_int(
        text, "num_key_value_heads", config->num_attention_heads);
    config->head_dim = find_key_value_int(text, "head_dim", config->head_dim);
    config->context_length = find_key_value_int(
        text, "context_length",
        find_key_value_int(text, "max_position_embeddings", config->context_length));
    config->bos_token_id = find_key_value_int(text, "bos_token_id", config->bos_token_id);
    config->eos_token_id = find_key_value_int(text, "eos_token_id", config->eos_token_id);
    config->pad_token_id = find_key_value_int(text, "pad_token_id", config->pad_token_id);
    config->rms_norm_eps = find_key_value_float(
        text, "rms_norm_eps", config->rms_norm_eps);
    config->rope_theta = find_key_value_float(text, "rope_theta", config->rope_theta);
    config->tie_word_embeddings = find_key_value_int(
        text, "tie_word_embeddings", config->tie_word_embeddings);
    value = find_key_value_string(text, "model_type");
    if (value && strcmp(value, "llama") == 0) {
        if (!config->architecture[0]) {
            snprintf(config->architecture, sizeof(config->architecture),
                     "llama-hf-f32-v1");
        }
        if (!config->weight_format[0]) {
            snprintf(config->weight_format, sizeof(config->weight_format),
                     "safetensors");
        }
        if (config->memory_limit_bytes == UINT64_C(512) * 1024 * 1024) {
            config->memory_limit_bytes = UINT64_C(1024) * 1024 * 1024;
        }
    } else if (value && strcmp(value, "llama") != 0) {
        free(text);
        return BDNA_ERR_UNSUPPORTED;
    }
    value = find_key_value_string(text, "hidden_act");
    if (value && *value) {
        if (strcmp(config->architecture, "llama-hf-f32-v1") == 0 &&
            strcmp(value, "silu") != 0) {
            free(text);
            return BDNA_ERR_UNSUPPORTED;
        }
        if (strcmp(config->architecture, "tinystories-byte-gpt-v1") == 0 &&
            strcmp(value, "gelu") != 0) {
            free(text);
            return BDNA_ERR_UNSUPPORTED;
        }
    }
    int memory_mib = find_key_value_int(text, "memory_limit_mib", 0);
    if (memory_mib > 0) {
        config->memory_limit_bytes = (uint64_t)memory_mib * UINT64_C(1024) * 1024;
    }

    free(text);
    return bdna_model_config_validate(config);
}

bdna_status_t bdna_model_config_validate(const bdna_model_config_t* config) {
    if (!config) return BDNA_ERR_INVALID;
    if (!memchr(config->architecture, '\0', sizeof(config->architecture)) ||
        !memchr(config->weight_format, '\0', sizeof(config->weight_format))) {
        return BDNA_ERR_INVALID;
    }
    if (strcmp(config->architecture, "tinystories-byte-gpt-v1") != 0 &&
        strcmp(config->architecture, "bdna-tiny-decoder") != 0 &&
        strcmp(config->architecture, "llama-hf-f32-v1") != 0) return BDNA_ERR_UNSUPPORTED;
    if (strcmp(config->weight_format, "BDM1") != 0 &&
        strcmp(config->weight_format, "safetensors") != 0 &&
        strcmp(config->weight_format, "BDQ8") != 0) return BDNA_ERR_UNSUPPORTED;
    if (strcmp(config->weight_format, "BDQ8") == 0 &&
        strcmp(config->architecture, "llama-hf-f32-v1") != 0) {
        return BDNA_ERR_UNSUPPORTED;
    }
    if (config->tie_word_embeddings != 0 && config->tie_word_embeddings != 1) {
        return BDNA_ERR_INVALID;
    }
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
    if (strcmp(config->architecture, "llama-hf-f32-v1") == 0 &&
        (config->vocabulary_size < 3 || config->bos_token_id < 0 ||
         config->eos_token_id < 0)) return BDNA_ERR_UNSUPPORTED;
    if (strcmp(config->architecture, "tinystories-byte-gpt-v1") == 0 &&
        (config->vocabulary_size != 256 || config->hidden_size != 128 ||
         config->intermediate_size != 512 || config->num_hidden_layers != 5 ||
         config->num_attention_heads != 4 || config->num_key_value_heads != 4 ||
         config->head_dim != 32 || config->context_length != 256 ||
         config->bos_token_id != -1 || config->eos_token_id != -1 ||
         config->pad_token_id != -1 || config->rms_norm_eps != 1e-5f ||
         config->rope_theta != 10000.0f || config->tie_word_embeddings != 0)) {
        return BDNA_ERR_UNSUPPORTED;
    }
    if (strcmp(config->architecture, "bdna-tiny-decoder") == 0 &&
        config->tie_word_embeddings) return BDNA_ERR_UNSUPPORTED;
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
    for (size_t i = 0; i < tokenizer->special_count; i++) {
        free(tokenizer->special_tokens[i]);
    }
    free(tokenizer->pieces);
    free(tokenizer->ids);
    free(tokenizer->vocab_slots);
    free(tokenizer->merge_left);
    free(tokenizer->merge_right);
    free(tokenizer->merge_output);
    free(tokenizer->merge_slots);
    free(tokenizer->special_tokens);
    free(tokenizer->special_ids);
    if (tokenizer->pretokenizer) pcre2_code_free(tokenizer->pretokenizer);
    free(tokenizer);
}

static int tokenizer_merge_rank(const bdna_model_tokenizer_t* tokenizer,
                               uint32_t left, uint32_t right) {
    size_t mask = tokenizer->merge_slot_count - 1;
    size_t slot = (size_t)tokenizer_hash_pair(left, right) & mask;
    while (tokenizer->merge_slots[slot]) {
        uint32_t rank = tokenizer->merge_slots[slot] - 1;
        if (tokenizer->merge_left[rank] == left &&
            tokenizer->merge_right[rank] == right) return (int)rank;
        slot = (slot + 1) & mask;
    }
    return -1;
}

static bdna_status_t tokenizer_encode_bpe_piece(
    const bdna_model_tokenizer_t* tokenizer, const char* text, size_t length,
    int* output, size_t output_capacity, size_t* output_count) {
    if (length > SIZE_MAX / sizeof(uint32_t)) return BDNA_ERR_NOMEM;
    uint32_t* tokens = (uint32_t*)malloc(length * sizeof(*tokens));
    if (!tokens && length) return BDNA_ERR_NOMEM;
    for (size_t i = 0; i < length; i++) {
        int token_id = tokenizer->byte_ids[(unsigned char)text[i]];
        if (token_id < 0) {
            free(tokens);
            return BDNA_ERR_UNSUPPORTED;
        }
        tokens[i] = (uint32_t)token_id;
    }
    size_t token_count = length;
    while (token_count > 1) {
        int best_rank = -1;
        size_t best_position = 0;
        for (size_t i = 0; i + 1 < token_count; i++) {
            int rank = tokenizer_merge_rank(tokenizer, tokens[i], tokens[i + 1]);
            if (rank >= 0 && (best_rank < 0 || rank < best_rank)) {
                best_rank = rank;
                best_position = i;
            }
        }
        if (best_rank < 0) break;
        tokens[best_position] = tokenizer->merge_output[best_rank];
        memmove(tokens + best_position + 1, tokens + best_position + 2,
                (token_count - best_position - 2) * sizeof(*tokens));
        token_count--;
    }
    if (!output || token_count > output_capacity - *output_count) {
        free(tokens);
        return BDNA_ERR_NOMEM;
    }
    for (size_t i = 0; i < token_count; i++) {
        output[(*output_count)++] = (int)tokens[i];
    }
    free(tokens);
    return BDNA_OK;
}

static bdna_status_t tokenizer_encode_bpe_range(
    const bdna_model_tokenizer_t* tokenizer, const char* text, size_t length,
    int* output, size_t output_capacity, size_t* output_count) {
    pcre2_match_data* match_data =
        pcre2_match_data_create_from_pattern(tokenizer->pretokenizer, NULL);
    if (!match_data) return BDNA_ERR_NOMEM;
    size_t offset = 0;
    bdna_status_t status = BDNA_OK;
    while (offset < length) {
        int result = pcre2_match(tokenizer->pretokenizer,
                                 (PCRE2_SPTR)text, length, offset, 0,
                                 match_data, NULL);
        if (result < 0) {
            status = BDNA_ERR_UNSUPPORTED;
            break;
        }
        PCRE2_SIZE* match = pcre2_get_ovector_pointer(match_data);
        if (match[0] != offset || match[1] <= match[0]) {
            status = BDNA_ERR_UNSUPPORTED;
            break;
        }
        status = tokenizer_encode_bpe_piece(
            tokenizer, text + match[0], match[1] - match[0], output,
            output_capacity, output_count);
        if (status != BDNA_OK) break;
        offset = match[1];
    }
    pcre2_match_data_free(match_data);
    return status;
}

static bdna_status_t tokenizer_encode_bpe(
    const bdna_model_tokenizer_t* tokenizer, const char* text, int* output,
    size_t output_capacity, size_t* output_count) {
    size_t length = strlen(text);
    size_t position = 0;
    while (position < length) {
        size_t special_position = length;
        size_t special_index = tokenizer->special_count;
        for (size_t at = position; at < length; at++) {
            for (size_t special = 0; special < tokenizer->special_count;
                 special++) {
                size_t special_length = strlen(tokenizer->special_tokens[special]);
                if (special_length > length - at ||
                    memcmp(text + at, tokenizer->special_tokens[special],
                           special_length) != 0) continue;
                if (at < special_position ||
                    (at == special_position &&
                     (special_index == tokenizer->special_count ||
                      special_length >
                          strlen(tokenizer->special_tokens[special_index])))) {
                    special_position = at;
                    special_index = special;
                }
            }
            if (special_position == at) break;
        }
        size_t plain_end = special_position;
        bdna_status_t status = tokenizer_encode_bpe_range(
            tokenizer, text + position, plain_end - position, output,
            output_capacity, output_count);
        if (status != BDNA_OK) return status;
        if (special_index == tokenizer->special_count) break;
        if (!output || *output_count >= output_capacity) return BDNA_ERR_NOMEM;
        output[(*output_count)++] = tokenizer->special_ids[special_index];
        position = special_position +
                   strlen(tokenizer->special_tokens[special_index]);
    }
    return BDNA_OK;
}

static int tokenizer_utf8_codepoint(const unsigned char* text, size_t length,
                                    size_t* offset, uint32_t* codepoint) {
    if (*offset >= length) return 0;
    unsigned char first = text[(*offset)++];
    if (first < 0x80) {
        *codepoint = first;
        return 1;
    }
    int continuation_count;
    uint32_t value;
    if (first >= 0xc2 && first <= 0xdf) {
        continuation_count = 1;
        value = first & 0x1f;
    } else if (first >= 0xe0 && first <= 0xef) {
        continuation_count = 2;
        value = first & 0x0f;
    } else if (first >= 0xf0 && first <= 0xf4) {
        continuation_count = 3;
        value = first & 0x07;
    } else return 0;
    if (length - *offset < (size_t)continuation_count) return 0;
    for (int i = 0; i < continuation_count; i++) {
        unsigned char next = text[(*offset)++];
        if ((next & 0xc0) != 0x80) return 0;
        value = (value << 6) | (next & 0x3f);
    }
    if ((continuation_count == 2 && value < 0x800) ||
        (continuation_count == 3 && value < 0x10000) ||
        (value >= 0xd800 && value <= 0xdfff) || value > 0x10ffff) return 0;
    *codepoint = value;
    return 1;
}

static int tokenizer_codepoint_byte(uint32_t codepoint, uint8_t* byte) {
    if ((codepoint >= 33 && codepoint <= 126) ||
        (codepoint >= 161 && codepoint <= 172) ||
        (codepoint >= 174 && codepoint <= 255)) {
        *byte = (uint8_t)codepoint;
        return 1;
    }
    if (codepoint < 256 || codepoint > 511) return 0;
    uint32_t wanted = codepoint - 256;
    for (int value = 0; value < 256; value++) {
        if ((value >= 33 && value <= 126) ||
            (value >= 161 && value <= 172) ||
            (value >= 174 && value <= 255)) continue;
        if (!wanted) {
            *byte = (uint8_t)value;
            return 1;
        }
        wanted--;
    }
    return 0;
}

bdna_status_t bdna_model_tokenizer_encode(const bdna_model_tokenizer_t* tokenizer,
                                           const char* text, int* output,
                                           size_t output_capacity, size_t* output_count) {
    if (!tokenizer || !text || !output_count) return BDNA_ERR_INVALID;
    *output_count = 0;
    if (tokenizer->byte_bpe) {
        return tokenizer_encode_bpe(tokenizer, text, output, output_capacity,
                                    output_count);
    }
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
    if (tokenizer->byte_level || tokenizer->byte_bpe) {
        uint8_t* bytes = NULL;
        size_t byte_count = 0;
        bdna_status_t status = bdna_model_tokenizer_decode_bytes(
            tokenizer, tokens, token_count, &bytes, &byte_count);
        if (status != BDNA_OK) return status;
        if (memchr(bytes, '\0', byte_count)) {
            free(bytes);
            return BDNA_ERR_UNSUPPORTED;
        }
        char* text = (char*)malloc(byte_count + 1);
        if (!text) {
            free(bytes);
            return BDNA_ERR_NOMEM;
        }
        memcpy(text, bytes, byte_count);
        text[byte_count] = '\0';
        free(bytes);
        *output = text;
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
    if (tokenizer->byte_bpe) {
        size_t capacity = 0;
        for (size_t i = 0; i < token_count; i++) {
            if ((unsigned)tokens[i] >= tokenizer->count) return BDNA_ERR_INVALID;
            const char* piece = tokenizer->pieces[tokens[i]];
            size_t length = strlen(piece);
            for (size_t special = 0; special < tokenizer->special_count; special++) {
                if (tokenizer->special_ids[special] == tokens[i]) {
                    length = strlen(tokenizer->special_tokens[special]);
                    break;
                }
            }
            if (capacity > SIZE_MAX - length) return BDNA_ERR_NOMEM;
            capacity += length;
        }
        uint8_t* bytes = (uint8_t*)malloc(capacity ? capacity : 1);
        if (!bytes) return BDNA_ERR_NOMEM;
        size_t written = 0;
        for (size_t i = 0; i < token_count; i++) {
            const char* piece = tokenizer->pieces[tokens[i]];
            const char* special_text = NULL;
            for (size_t special = 0; special < tokenizer->special_count; special++) {
                if (tokenizer->special_ids[special] == tokens[i]) {
                    special_text = tokenizer->special_tokens[special];
                    break;
                }
            }
            if (special_text) {
                size_t length = strlen(special_text);
                memcpy(bytes + written, special_text, length);
                written += length;
                continue;
            }
            size_t piece_length = strlen(piece);
            size_t offset = 0;
            while (offset < piece_length) {
                uint32_t codepoint;
                uint8_t value;
                if (!tokenizer_utf8_codepoint(
                        (const unsigned char*)piece, piece_length, &offset,
                        &codepoint) ||
                    !tokenizer_codepoint_byte(codepoint, &value)) {
                    free(bytes);
                    return BDNA_ERR_CORRUPT;
                }
                bytes[written++] = value;
            }
        }
        *output = bytes;
        *output_size = written;
        return BDNA_OK;
    }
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

    size_t expected_weight_count =
        (model->config.tie_word_embeddings ? (size_t)2 : (size_t)3) +
        (size_t)model->config.num_hidden_layers * 9;
    if (model->weight_count != expected_weight_count) return BDNA_ERR_CORRUPT;
    shape[0] = v; shape[1] = h;
    status = weight_shape((bdna_model_t*)model, "token_embd.weight", shape, 2);
    if (status != BDNA_OK) return status;

    shape[0] = h; shape[1] = h;
    for (int layer = 0; layer < model->config.num_hidden_layers; layer++) {
        char name[128];
        shape[0] = h; shape[1] = h;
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
    if (model->config.tie_word_embeddings) return BDNA_OK;
    shape[0] = v; shape[1] = h;
    status = weight_shape((bdna_model_t*)model, "lm_head.weight", shape, 2);
    return status;
}

static bdna_status_t model_allocate_runtime(bdna_model_t* model) {
    if (bdna_model_validate(model) != BDNA_OK) return BDNA_ERR_CORRUPT;
    return model_state_allocate(
        &model->config, &model->state, (size_t)model->config.context_length,
        model->config.memory_limit_bytes, model->allocated_bytes, 1);
}

static bdna_status_t model_state_allocate(
    const bdna_model_config_t* config, bdna_model_state_t* state,
    size_t cache_capacity, uint64_t memory_limit_bytes, size_t base_bytes,
    int conservative_limit) {
    if (!config || !state || cache_capacity == 0 ||
        cache_capacity > (size_t)config->context_length) {
        return BDNA_ERR_INVALID;
    }

    size_t kv_dimension;
    size_t cache_count;
    size_t cache_bytes;
    size_t actual_scratch_count = 0;
    size_t conservative_scratch_count = 0;
    size_t scratch_bytes;
    size_t conservative_scratch_bytes;
    size_t total_bytes;
    size_t candidate_bytes;
    size_t kv_scratch_count;
    size_t intermediate_scratch_count;
    size_t hidden_bytes;
    size_t kv_bytes;
    size_t intermediate_bytes;
    size_t logits_bytes;
    size_t qkv_bytes;
    size_t scores_bytes;
    if (!checked_size_mul((size_t)config->num_key_value_heads,
                          (size_t)config->head_dim, &kv_dimension) ||
        !checked_size_mul((size_t)config->num_hidden_layers,
                          cache_capacity, &cache_count) ||
        !checked_size_mul(cache_count, kv_dimension, &cache_count) ||
        !checked_size_mul(cache_count, sizeof(float), &cache_bytes) ||
        !checked_size_mul(cache_bytes, 2, &cache_bytes) ||
        !checked_size_mul((size_t)config->hidden_size, 7,
                          &actual_scratch_count) ||
        !checked_size_mul((size_t)config->hidden_size, 9,
                          &conservative_scratch_count) ||
        !checked_size_mul(kv_dimension, 2, &kv_scratch_count) ||
        !checked_size_add(actual_scratch_count, kv_scratch_count,
                          &actual_scratch_count) ||
        !checked_size_add(conservative_scratch_count, kv_scratch_count,
                          &conservative_scratch_count) ||
        !checked_size_mul((size_t)config->intermediate_size, 2,
                          &intermediate_scratch_count) ||
        !checked_size_add(actual_scratch_count,
                          intermediate_scratch_count,
                          &actual_scratch_count) ||
        !checked_size_add(conservative_scratch_count,
                          intermediate_scratch_count,
                          &conservative_scratch_count) ||
        !checked_size_add(actual_scratch_count,
                          (size_t)config->vocabulary_size,
                          &actual_scratch_count) ||
        !checked_size_add(conservative_scratch_count,
                          (size_t)config->vocabulary_size,
                          &conservative_scratch_count) ||
        !checked_size_add(actual_scratch_count, cache_capacity,
                          &actual_scratch_count) ||
        !checked_size_add(conservative_scratch_count, cache_capacity,
                          &conservative_scratch_count) ||
        !checked_size_mul(actual_scratch_count, sizeof(float),
                          &scratch_bytes) ||
        !checked_size_mul(conservative_scratch_count, sizeof(float),
                          &conservative_scratch_bytes) ||
        !checked_size_mul((size_t)config->vocabulary_size,
                          sizeof(bdna_candidate_t), &candidate_bytes) ||
        !checked_size_add(scratch_bytes, candidate_bytes, &scratch_bytes) ||
        !checked_size_add(conservative_scratch_bytes, candidate_bytes,
                          &conservative_scratch_bytes) ||
        !checked_size_add(base_bytes, cache_bytes, &total_bytes) ||
        !checked_size_add(total_bytes,
                          conservative_limit ? conservative_scratch_bytes :
                                               scratch_bytes,
                          &total_bytes) ||
        (uint64_t)total_bytes > memory_limit_bytes) {
        return BDNA_ERR_NOMEM;
    }

    if (!checked_size_mul((size_t)config->hidden_size, sizeof(float),
                          &hidden_bytes) ||
        !checked_size_mul(kv_dimension, sizeof(float), &kv_bytes) ||
        !checked_size_mul((size_t)config->intermediate_size, sizeof(float),
                          &intermediate_bytes) ||
        !checked_size_mul((size_t)config->vocabulary_size, sizeof(float),
                          &logits_bytes) ||
        !checked_size_mul((size_t)config->hidden_size, 3 * sizeof(float),
                          &qkv_bytes) ||
        !checked_size_mul(cache_capacity, sizeof(float), &scores_bytes)) {
        return BDNA_ERR_NOMEM;
    }

    state->cache_capacity = cache_capacity;
    state->k_cache = (float*)calloc(cache_count, sizeof(float));
    state->v_cache = (float*)calloc(cache_count, sizeof(float));
    state->hidden = (float*)malloc(hidden_bytes);
    state->normalized = (float*)malloc(hidden_bytes);
    state->q = (float*)malloc(hidden_bytes);
    state->k = (float*)malloc(kv_bytes);
    state->v = (float*)malloc(kv_bytes);
    state->attn = (float*)malloc(hidden_bytes);
    state->gate = (float*)malloc(intermediate_bytes);
    state->up = (float*)malloc(intermediate_bytes);
    state->logits = (float*)malloc(logits_bytes);
    state->qkv = (float*)malloc(qkv_bytes);
    state->scores = (float*)malloc(scores_bytes);
    state->candidates =
        (bdna_candidate_t*)malloc(candidate_bytes);
    if (!state->k_cache || !state->v_cache || !state->hidden ||
        !state->normalized || !state->q || !state->k || !state->v ||
        !state->attn || !state->gate || !state->up || !state->logits ||
        !state->qkv || !state->scores || !state->candidates) {
        model_state_free(state);
        return BDNA_ERR_NOMEM;
    }
    state->cache_bytes = cache_bytes;
    state->scratch_bytes = scratch_bytes;
    state->allocation_count = 14;
    state->rng_state = 1;
    return BDNA_OK;
}

bdna_status_t bdna_context_config_init(bdna_context_config_t* config) {
    if (!config) return BDNA_ERR_INVALID;
    memset(config, 0, sizeof(*config));
    config->random_seed = 1;
    return BDNA_OK;
}

bdna_status_t bdna_context_create(
    bdna_model_t* model, const bdna_context_config_t* config,
    bdna_context_t** out_context) {
    if (out_context) *out_context = NULL;
    if (!model || !out_context || !model->lifecycle) return BDNA_ERR_INVALID;

    bdna_context_config_t defaults;
    if (!config) {
        bdna_status_t status = bdna_context_config_init(&defaults);
        if (status != BDNA_OK) return status;
        config = &defaults;
    }
    if ((config->enable_sampling != 0 && config->enable_sampling != 1) ||
        bdna_model_validate(model) != BDNA_OK) {
        return BDNA_ERR_INVALID;
    }
    size_t max_context_tokens = config->max_context_tokens
        ? config->max_context_tokens : (size_t)model->config.context_length;
    if (max_context_tokens == 0 ||
        max_context_tokens > (size_t)model->config.context_length) {
        return BDNA_ERR_INVALID;
    }
    uint64_t memory_limit_bytes = config->memory_limit_bytes
        ? (uint64_t)config->memory_limit_bytes
        : model->config.memory_limit_bytes;
    if (memory_limit_bytes == 0) return BDNA_ERR_INVALID;

    bdna_model_lifecycle_t* lifecycle = model->lifecycle;
    model_lifecycle_lock(lifecycle);
    if (lifecycle->closing || lifecycle->active_contexts == SIZE_MAX) {
        model_lifecycle_unlock(lifecycle);
        return BDNA_ERR_INVALID;
    }
    lifecycle->active_contexts++;
    model_lifecycle_unlock(lifecycle);

    bdna_context_t* context = (bdna_context_t*)calloc(1, sizeof(*context));
    if (!context) {
        model_release_context(model);
        return BDNA_ERR_NOMEM;
    }
    context->model = model;
    context->max_context_tokens = max_context_tokens;
    context->memory_limit_bytes = memory_limit_bytes > SIZE_MAX
        ? SIZE_MAX : (size_t)memory_limit_bytes;
    context->enable_sampling = config->enable_sampling;
    uint64_t seed = config->random_seed;
    context->initial_rng_state = (unsigned int)(seed ^ (seed >> 32));
    if (context->initial_rng_state == 0) context->initial_rng_state = 1;
    context->state.rng_state = context->initial_rng_state;
    atomic_flag_clear(&context->in_use);

    bdna_status_t status = model_state_allocate(
        &model->config, &context->state, max_context_tokens,
        memory_limit_bytes, sizeof(*context), 0);
    if (status != BDNA_OK) {
        free(context);
        model_release_context(model);
        return status;
    }
    context->state.rng_state = context->initial_rng_state;
    *out_context = context;
    return BDNA_OK;
}

bdna_status_t bdna_context_destroy(bdna_context_t* context) {
    if (!context) return BDNA_ERR_INVALID;
    if (!context_try_enter(context)) return BDNA_ERR_BUSY;
    bdna_model_t* model = context->model;
    model_state_free(&context->state);
    free(context);
    model_release_context(model);
    return BDNA_OK;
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
    if (!model_lifecycle_init(model)) {
        free(model);
        fclose(f);
        return NULL;
    }
    model->config = *config;
    model->weights = (bdna_weight_t*)calloc(tensor_count, sizeof(bdna_weight_t));
    if (!model->weights) { model_free(model); fclose(f); return NULL; }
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

    if (model_allocate_runtime(model) != BDNA_OK) {
        bdna_model_destroy(model);
        return NULL;
    }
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
    if (!model->lifecycle) {
        model_free(model);
        return;
    }
    bdna_model_lifecycle_t* lifecycle = model->lifecycle;
    model_lifecycle_lock(lifecycle);
    if (lifecycle->closing) {
        model_lifecycle_unlock(lifecycle);
        return;
    }
    lifecycle->closing = 1;
    int release_model = lifecycle->active_contexts == 0;
    model_state_free(&model->state);
    model_lifecycle_unlock(lifecycle);
    if (release_model) model_free(model);
}

static bdna_status_t model_memory_stats(
    const bdna_model_t* model, bdna_model_memory_stats_t* stats,
    int include_default_context) {
    if (!model || !stats) return BDNA_ERR_INVALID;
    memset(stats, 0, sizeof(*stats));
    size_t metadata_bytes;
    if (!checked_size_mul(model->weight_count, sizeof(*model->weights),
                          &metadata_bytes) ||
        !checked_size_add(metadata_bytes, sizeof(*model), &metadata_bytes) ||
        !checked_size_add(metadata_bytes,
                          model->lifecycle ? sizeof(*model->lifecycle) : 0,
                          &metadata_bytes)) {
        return BDNA_ERR_NOMEM;
    }

    size_t allocation_count = (model != NULL) + (model->weights != NULL) +
                              (model->lifecycle != NULL);
    for (size_t i = 0; model->weights && i < model->weight_count; i++) {
        size_t name_bytes = model->weights[i].name
            ? strlen(model->weights[i].name) + 1 : 0;
        if (!checked_size_add(metadata_bytes, name_bytes, &metadata_bytes)) {
            return BDNA_ERR_NOMEM;
        }
        allocation_count += (model->weights[i].name != NULL) +
                            (model->weights[i].data != NULL) +
                            (model->weights[i].q8_data != NULL) +
                            (model->weights[i].q8_scales != NULL);
    }

    size_t total_bytes;
    size_t cache_bytes = include_default_context ?
        model->state.cache_bytes : 0;
    size_t scratch_bytes = include_default_context ?
        model->state.scratch_bytes : 0;
    if (!checked_size_add(model->allocated_bytes, metadata_bytes, &total_bytes) ||
        !checked_size_add(total_bytes, cache_bytes, &total_bytes) ||
        !checked_size_add(total_bytes, scratch_bytes, &total_bytes)) {
        return BDNA_ERR_NOMEM;
    }

    stats->weight_bytes = model->allocated_bytes;
    stats->metadata_bytes = metadata_bytes;
    stats->kv_cache_bytes = cache_bytes;
    stats->scratch_bytes = scratch_bytes;
    stats->total_requested_bytes = total_bytes;
    stats->allocation_count = allocation_count +
        (include_default_context ? model->state.allocation_count : 0);
    stats->weight_count = model->weight_count;
    stats->quantized = model->quantized;
    return BDNA_OK;
}

bdna_status_t bdna_model_get_memory_stats(
    const bdna_model_t* model, bdna_model_memory_stats_t* stats) {
    return model_memory_stats(model, stats, 1);
}

bdna_status_t bdna_model_get_shared_memory_stats(
    const bdna_model_t* model, bdna_model_memory_stats_t* stats) {
    return model_memory_stats(model, stats, 0);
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

static int remap_llama_safetensors(safetensor_entry_t* entries, size_t count,
                                   const bdna_model_config_t* config) {
    for (size_t i = 0; i < count; i++) {
        char source[256];
        char destination[256];
        int matched = 0;
        if (strcmp(entries[i].name, "model.embed_tokens.weight") == 0) {
            snprintf(destination, sizeof(destination), "token_embd.weight");
            matched = 1;
        } else if (strcmp(entries[i].name, "model.norm.weight") == 0) {
            snprintf(destination, sizeof(destination), "final_norm.weight");
            matched = 1;
        } else if (strcmp(entries[i].name, "lm_head.weight") == 0) {
            snprintf(destination, sizeof(destination), "lm_head.weight");
            matched = 1;
        } else {
            for (int layer = 0; layer < config->num_hidden_layers && !matched;
                 layer++) {
                static const struct {
                    const char* source_suffix;
                    const char* destination_suffix;
                } mappings[] = {
                    {".input_layernorm.weight", ".attn_norm.weight"},
                    {".self_attn.q_proj.weight", ".attn_q.weight"},
                    {".self_attn.k_proj.weight", ".attn_k.weight"},
                    {".self_attn.v_proj.weight", ".attn_v.weight"},
                    {".self_attn.o_proj.weight", ".attn_o.weight"},
                    {".post_attention_layernorm.weight", ".ffn_norm.weight"},
                    {".mlp.gate_proj.weight", ".ffn_gate.weight"},
                    {".mlp.up_proj.weight", ".ffn_up.weight"},
                    {".mlp.down_proj.weight", ".ffn_down.weight"}
                };
                for (size_t mapping = 0;
                     mapping < sizeof(mappings) / sizeof(mappings[0]);
                     mapping++) {
                    snprintf(source, sizeof(source), "model.layers.%d%s",
                             layer, mappings[mapping].source_suffix);
                    if (strcmp(entries[i].name, source) != 0) continue;
                    snprintf(destination, sizeof(destination), "blk.%d%s",
                             layer, mappings[mapping].destination_suffix);
                    matched = 1;
                    break;
                }
            }
        }
        if (!matched || strlen(destination) >= sizeof(entries[i].name)) return 0;
        memcpy(entries[i].name, destination, strlen(destination) + 1);
    }
    return 1;
}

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
    if (cursor->current >= cursor->end || *cursor->current == ']') return 0;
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

static int json_number_boundary(const json_cursor_t* cursor) {
    return cursor->current == cursor->end ||
           isspace((unsigned char)*cursor->current) ||
           *cursor->current == ',' || *cursor->current == ']' ||
           *cursor->current == '}';
}

static int json_parse_config_integer(json_cursor_t* cursor, int* value) {
    json_skip_ws(cursor);
    const char* start = cursor->current;
    if (start >= cursor->end) return 0;
    if (*cursor->current == '-') cursor->current++;
    if (cursor->current >= cursor->end ||
        !isdigit((unsigned char)*cursor->current)) return 0;
    if (*cursor->current == '0') {
        cursor->current++;
        if (cursor->current < cursor->end &&
            isdigit((unsigned char)*cursor->current)) return 0;
    } else {
        while (cursor->current < cursor->end &&
               isdigit((unsigned char)*cursor->current)) cursor->current++;
    }
    if (!json_number_boundary(cursor) ||
        (cursor->current < cursor->end &&
         (*cursor->current == '.' || *cursor->current == 'e' ||
          *cursor->current == 'E'))) return 0;
    size_t length = (size_t)(cursor->current - start);
    if (!length || length >= 32) return 0;
    char buffer[32];
    memcpy(buffer, start, length);
    buffer[length] = '\0';
    errno = 0;
    char* end = NULL;
    long parsed = strtol(buffer, &end, 10);
    if (errno || end != buffer + length ||
        parsed < INT_MIN || parsed > INT_MAX) return 0;
    *value = (int)parsed;
    return 1;
}

static int json_parse_config_float(json_cursor_t* cursor, float* value) {
    json_skip_ws(cursor);
    const char* start = cursor->current;
    if (!json_skip_value(cursor, 0) || start >= cursor->current ||
        (*start != '-' && !isdigit((unsigned char)*start))) return 0;
    size_t length = (size_t)(cursor->current - start);
    if (length >= 128) return 0;
    char buffer[128];
    memcpy(buffer, start, length);
    buffer[length] = '\0';
    errno = 0;
    char* end = NULL;
    float parsed = strtof(buffer, &end);
    if (errno || end != buffer + length || !f32_is_finite(parsed)) return 0;
    *value = parsed;
    return 1;
}

static int json_parse_config_bool(json_cursor_t* cursor, int* value) {
    json_skip_ws(cursor);
    if (cursor->end - cursor->current >= 4 &&
        memcmp(cursor->current, "true", 4) == 0) {
        cursor->current += 4;
        if (!json_number_boundary(cursor)) return 0;
        *value = 1;
        return 1;
    }
    if (cursor->end - cursor->current >= 5 &&
        memcmp(cursor->current, "false", 5) == 0) {
        cursor->current += 5;
        if (!json_number_boundary(cursor)) return 0;
        *value = 0;
        return 1;
    }
    return 0;
}

static int json_parse_config_token_id(json_cursor_t* cursor, int* value) {
    json_skip_ws(cursor);
    if (cursor->end - cursor->current >= 4 &&
        memcmp(cursor->current, "null", 4) == 0) {
        cursor->current += 4;
        if (!json_number_boundary(cursor)) return 0;
        *value = -1;
        return 1;
    }
    return json_parse_config_integer(cursor, value);
}

static int json_parse_config_architectures(json_cursor_t* cursor) {
    json_skip_ws(cursor);
    if (cursor->current >= cursor->end || *cursor->current++ != '[') return 0;
    json_skip_ws(cursor);
    int count = 0;
    int supported = 1;
    while (cursor->current < cursor->end && *cursor->current != ']') {
        char architecture[64];
        if (!json_parse_string(cursor, architecture, sizeof(architecture))) {
            return 0;
        }
        if (strcmp(architecture, "LlamaForCausalLM") != 0) supported = 0;
        count++;
        json_skip_ws(cursor);
        if (cursor->current >= cursor->end) return 0;
        if (*cursor->current == ']') break;
        if (*cursor->current++ != ',') return 0;
        json_skip_ws(cursor);
    }
    if (cursor->current >= cursor->end || *cursor->current++ != ']') return 0;
    return supported && count == 1;
}

static int json_config_field_index(const char* key) {
    static const char* const fields[] = {
        "architecture", "weight_format", "model_type", "vocab_size",
        "vocabulary_size", "hidden_size", "intermediate_size",
        "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
        "head_dim", "context_length", "max_position_embeddings",
        "bos_token_id", "eos_token_id", "pad_token_id", "rms_norm_eps",
        "rope_theta", "tie_word_embeddings", "memory_limit_mib",
        "hidden_act", "attention_bias", "mlp_bias", "pretraining_tp",
        "rope_scaling", "attention_dropout", "architectures",
        "_name_or_path", "initializer_range", "torch_dtype",
        "transformers_version", "use_cache"
    };
    for (size_t i = 0; i < sizeof(fields) / sizeof(fields[0]); i++) {
        if (strcmp(key, fields[i]) == 0) return (int)i;
    }
    return -1;
}

static bdna_status_t load_json_model_config(const char* text,
                                            bdna_model_config_t* config) {
    enum {
        FIELD_ARCHITECTURE = 0, FIELD_WEIGHT_FORMAT, FIELD_MODEL_TYPE,
        FIELD_VOCAB_SIZE, FIELD_VOCABULARY_SIZE, FIELD_HIDDEN_SIZE,
        FIELD_INTERMEDIATE_SIZE, FIELD_LAYERS, FIELD_Q_HEADS, FIELD_KV_HEADS,
        FIELD_HEAD_DIM, FIELD_CONTEXT, FIELD_MAX_POSITIONS, FIELD_BOS,
        FIELD_EOS, FIELD_PAD, FIELD_RMS_EPS, FIELD_ROPE_THETA, FIELD_TIE,
        FIELD_MEMORY_MIB, FIELD_HIDDEN_ACT, FIELD_ATTENTION_BIAS,
        FIELD_MLP_BIAS, FIELD_PRETRAINING_TP, FIELD_ROPE_SCALING,
        FIELD_ATTENTION_DROPOUT, FIELD_ARCHITECTURES, FIELD_NAME_OR_PATH,
        FIELD_INITIALIZER_RANGE, FIELD_TORCH_DTYPE, FIELD_TRANSFORMERS_VERSION,
        FIELD_USE_CACHE
    };
    json_cursor_t cursor = {text, text + strlen(text)};
    uint64_t seen = 0;
    char model_type[64] = {0};
    int max_positions = 0;
    int context_alias = 0;
    int memory_mib = 0;
    json_skip_ws(&cursor);
    if (cursor.current >= cursor.end || *cursor.current++ != '{') {
        return BDNA_ERR_CORRUPT;
    }
    json_skip_ws(&cursor);
    while (cursor.current < cursor.end && *cursor.current != '}') {
        char key[128];
        if (!json_parse_string(&cursor, key, sizeof(key))) {
            return BDNA_ERR_CORRUPT;
        }
        int index = json_config_field_index(key);
        if (index < 0) return BDNA_ERR_UNSUPPORTED;
        uint64_t bit = UINT64_C(1) << (unsigned)index;
        if (seen & bit) return BDNA_ERR_CORRUPT;
        seen |= bit;
        json_skip_ws(&cursor);
        if (cursor.current >= cursor.end || *cursor.current++ != ':') {
            return BDNA_ERR_CORRUPT;
        }
        int parsed_int;
        int parsed_bool;
        float parsed_float;
        char string_value[128];
        switch (index) {
            case FIELD_ARCHITECTURE:
                if (!json_parse_string(&cursor, config->architecture,
                                       sizeof(config->architecture))) {
                    return BDNA_ERR_CORRUPT;
                }
                break;
            case FIELD_WEIGHT_FORMAT:
                if (!json_parse_string(&cursor, config->weight_format,
                                       sizeof(config->weight_format))) {
                    return BDNA_ERR_CORRUPT;
                }
                break;
            case FIELD_MODEL_TYPE:
                if (!json_parse_string(&cursor, model_type,
                                       sizeof(model_type))) {
                    return BDNA_ERR_CORRUPT;
                }
                if (strcmp(model_type, "llama") != 0) {
                    return BDNA_ERR_UNSUPPORTED;
                }
                break;
            case FIELD_VOCAB_SIZE:
            case FIELD_VOCABULARY_SIZE:
                if (!json_parse_config_integer(&cursor, &parsed_int)) {
                    return BDNA_ERR_CORRUPT;
                }
                config->vocabulary_size = parsed_int;
                break;
            case FIELD_HIDDEN_SIZE:
                if (!json_parse_config_integer(&cursor, &config->hidden_size)) {
                    return BDNA_ERR_CORRUPT;
                }
                break;
            case FIELD_INTERMEDIATE_SIZE:
                if (!json_parse_config_integer(&cursor,
                                               &config->intermediate_size)) {
                    return BDNA_ERR_CORRUPT;
                }
                break;
            case FIELD_LAYERS:
                if (!json_parse_config_integer(&cursor,
                                               &config->num_hidden_layers)) {
                    return BDNA_ERR_CORRUPT;
                }
                break;
            case FIELD_Q_HEADS:
                if (!json_parse_config_integer(&cursor,
                                               &config->num_attention_heads)) {
                    return BDNA_ERR_CORRUPT;
                }
                break;
            case FIELD_KV_HEADS:
                if (!json_parse_config_integer(&cursor,
                                               &config->num_key_value_heads)) {
                    return BDNA_ERR_CORRUPT;
                }
                break;
            case FIELD_HEAD_DIM:
                if (!json_parse_config_integer(&cursor, &config->head_dim)) {
                    return BDNA_ERR_CORRUPT;
                }
                break;
            case FIELD_CONTEXT:
            case FIELD_MAX_POSITIONS:
                if (!json_parse_config_integer(&cursor, &parsed_int)) {
                    return BDNA_ERR_CORRUPT;
                }
                if (index == FIELD_CONTEXT) config->context_length = parsed_int;
                else {
                    max_positions = parsed_int;
                    context_alias = 1;
                }
                break;
            case FIELD_BOS:
                if (!json_parse_config_token_id(&cursor, &config->bos_token_id)) {
                    return BDNA_ERR_CORRUPT;
                }
                break;
            case FIELD_EOS:
                if (!json_parse_config_token_id(&cursor, &config->eos_token_id)) {
                    return BDNA_ERR_CORRUPT;
                }
                break;
            case FIELD_PAD:
                if (!json_parse_config_token_id(&cursor, &config->pad_token_id)) {
                    return BDNA_ERR_CORRUPT;
                }
                break;
            case FIELD_RMS_EPS:
                if (!json_parse_config_float(&cursor, &config->rms_norm_eps)) {
                    return BDNA_ERR_CORRUPT;
                }
                break;
            case FIELD_ROPE_THETA:
                if (!json_parse_config_float(&cursor, &config->rope_theta)) {
                    return BDNA_ERR_CORRUPT;
                }
                break;
            case FIELD_TIE:
                if (!json_parse_config_bool(&cursor,
                                            &config->tie_word_embeddings)) {
                    return BDNA_ERR_CORRUPT;
                }
                break;
            case FIELD_MEMORY_MIB:
                if (!json_parse_config_integer(&cursor, &memory_mib) ||
                    memory_mib <= 0) return BDNA_ERR_INVALID;
                break;
            case FIELD_HIDDEN_ACT:
                if (!json_parse_string(&cursor, string_value,
                                       sizeof(string_value))) {
                    return BDNA_ERR_CORRUPT;
                }
                if (strcmp(string_value, "silu") != 0) {
                    return BDNA_ERR_UNSUPPORTED;
                }
                break;
            case FIELD_ATTENTION_BIAS:
            case FIELD_MLP_BIAS:
                if (!json_parse_config_bool(&cursor, &parsed_bool)) {
                    return BDNA_ERR_CORRUPT;
                }
                if (parsed_bool) return BDNA_ERR_UNSUPPORTED;
                break;
            case FIELD_PRETRAINING_TP:
                if (!json_parse_config_integer(&cursor, &parsed_int)) {
                    return BDNA_ERR_CORRUPT;
                }
                if (parsed_int != 1) return BDNA_ERR_UNSUPPORTED;
                break;
            case FIELD_ROPE_SCALING: {
                json_skip_ws(&cursor);
                if (cursor.end - cursor.current >= 4 &&
                    memcmp(cursor.current, "null", 4) == 0) {
                    cursor.current += 4;
                    if (!json_number_boundary(&cursor)) return BDNA_ERR_CORRUPT;
                } else {
                    if (!json_skip_value(&cursor, 0)) return BDNA_ERR_CORRUPT;
                    return BDNA_ERR_UNSUPPORTED;
                }
                break;
            }
            case FIELD_ATTENTION_DROPOUT:
                if (!json_parse_config_float(&cursor, &parsed_float)) {
                    return BDNA_ERR_CORRUPT;
                }
                if (parsed_float != 0.0f) return BDNA_ERR_UNSUPPORTED;
                break;
            case FIELD_ARCHITECTURES:
                if (!json_parse_config_architectures(&cursor)) {
                    return BDNA_ERR_UNSUPPORTED;
                }
                break;
            case FIELD_NAME_OR_PATH:
            case FIELD_TRANSFORMERS_VERSION:
                json_skip_ws(&cursor);
                if (cursor.current >= cursor.end || *cursor.current != '"' ||
                    !json_parse_string(&cursor, NULL, 0)) {
                    return BDNA_ERR_CORRUPT;
                }
                break;
            case FIELD_INITIALIZER_RANGE:
                if (!json_parse_config_float(&cursor, &parsed_float) ||
                    parsed_float <= 0.0f) return BDNA_ERR_CORRUPT;
                break;
            case FIELD_TORCH_DTYPE:
                if (!json_parse_string(&cursor, string_value,
                                       sizeof(string_value))) {
                    return BDNA_ERR_CORRUPT;
                }
                if (strcmp(string_value, "float32") != 0 &&
                    strcmp(string_value, "float16") != 0 &&
                    strcmp(string_value, "bfloat16") != 0) {
                    return BDNA_ERR_UNSUPPORTED;
                }
                break;
            case FIELD_USE_CACHE:
                if (!json_parse_config_bool(&cursor, &parsed_bool)) {
                    return BDNA_ERR_CORRUPT;
                }
                break;
            default:
                return BDNA_ERR_UNSUPPORTED;
        }
        json_skip_ws(&cursor);
        if (cursor.current >= cursor.end) return BDNA_ERR_CORRUPT;
        if (*cursor.current == '}') break;
        if (*cursor.current++ != ',') return BDNA_ERR_CORRUPT;
        json_skip_ws(&cursor);
        if (cursor.current >= cursor.end || *cursor.current == '}') {
            return BDNA_ERR_CORRUPT;
        }
    }
    if (cursor.current >= cursor.end || *cursor.current++ != '}') {
        return BDNA_ERR_CORRUPT;
    }
    json_skip_ws(&cursor);
    if (cursor.current != cursor.end ||
        ((seen & (UINT64_C(1) << FIELD_VOCAB_SIZE)) &&
         (seen & (UINT64_C(1) << FIELD_VOCABULARY_SIZE))) ||
        ((seen & (UINT64_C(1) << FIELD_CONTEXT)) &&
         (seen & (UINT64_C(1) << FIELD_MAX_POSITIONS)))) {
        return BDNA_ERR_CORRUPT;
    }
    if (model_type[0]) {
        snprintf(config->architecture, sizeof(config->architecture),
                 "llama-hf-f32-v1");
        if (!config->weight_format[0]) {
            snprintf(config->weight_format, sizeof(config->weight_format),
                     "safetensors");
        }
        config->memory_limit_bytes = UINT64_C(1024) * 1024 * 1024;
    }
    if (memory_mib > 0) {
        config->memory_limit_bytes =
            (uint64_t)memory_mib * UINT64_C(1024) * 1024;
    }
    if (context_alias) config->context_length = max_positions;
    if (!config->num_key_value_heads) {
        config->num_key_value_heads = config->num_attention_heads;
    }
    if (!config->head_dim && config->num_attention_heads > 0 &&
        config->hidden_size % config->num_attention_heads == 0) {
        config->head_dim = config->hidden_size / config->num_attention_heads;
    }
    if (!config->weight_format[0] &&
        strcmp(config->architecture, "llama-hf-f32-v1") == 0) {
        snprintf(config->weight_format, sizeof(config->weight_format),
                 "safetensors");
    }
    return BDNA_OK;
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

typedef struct {
    char* piece;
    uint32_t id;
} tokenizer_vocab_entry_t;

typedef struct {
    char* merge;
} tokenizer_merge_entry_t;

static uint64_t tokenizer_hash_bytes(const char* text) {
    uint64_t hash = UINT64_C(1469598103934665603);
    for (const unsigned char* p = (const unsigned char*)text; *p; p++) {
        hash ^= *p;
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

static uint64_t tokenizer_hash_pair(uint32_t left, uint32_t right) {
    uint64_t value = ((uint64_t)left << 32) | right;
    value ^= value >> 30;
    value *= UINT64_C(0xbf58476d1ce4e5b9);
    value ^= value >> 27;
    value *= UINT64_C(0x94d049bb133111eb);
    return value ^ (value >> 31);
}

static int tokenizer_vocab_lookup(const bdna_model_tokenizer_t* tokenizer,
                                  const char* piece) {
    if (!tokenizer->vocab_slot_count) return -1;
    size_t mask = tokenizer->vocab_slot_count - 1;
    size_t slot = (size_t)tokenizer_hash_bytes(piece) & mask;
    while (tokenizer->vocab_slots[slot]) {
        size_t id = (size_t)tokenizer->vocab_slots[slot] - 1;
        if (strcmp(tokenizer->pieces[id], piece) == 0) return (int)id;
        slot = (slot + 1) & mask;
    }
    return -1;
}

static int tokenizer_parse_vocab(json_cursor_t* cursor,
                                 tokenizer_vocab_entry_t** entries,
                                 size_t* count) {
    json_skip_ws(cursor);
    if (cursor->current >= cursor->end || *cursor->current++ != '{') return 0;
    size_t capacity = 0;
    *entries = NULL;
    *count = 0;
    json_skip_ws(cursor);
    if (cursor->current < cursor->end && *cursor->current == '}') {
        cursor->current++;
        return 0;
    }
    for (;;) {
        char piece[4096];
        uint64_t id;
        if (!json_parse_string(cursor, piece, sizeof(piece))) return 0;
        json_skip_ws(cursor);
        if (cursor->current >= cursor->end || *cursor->current++ != ':') return 0;
        if (!json_parse_u64(cursor, &id) || id > 1000000) return 0;
        if (*count == capacity) {
            size_t next = capacity ? capacity * 2 : 256;
            if (next < capacity || next > 1000000) return 0;
            tokenizer_vocab_entry_t* grown = (tokenizer_vocab_entry_t*)realloc(
                *entries, next * sizeof(**entries));
            if (!grown) return 0;
            *entries = grown;
            capacity = next;
        }
        (*entries)[*count].piece = strdup(piece);
        if (!(*entries)[*count].piece) return 0;
        (*entries)[*count].id = (uint32_t)id;
        (*count)++;
        json_skip_ws(cursor);
        if (cursor->current >= cursor->end) return 0;
        if (*cursor->current == '}') {
            cursor->current++;
            return 1;
        }
        if (*cursor->current++ != ',') return 0;
    }
}

static int tokenizer_parse_merges(json_cursor_t* cursor,
                                  tokenizer_merge_entry_t** merges,
                                  size_t* count) {
    json_skip_ws(cursor);
    if (cursor->current >= cursor->end || *cursor->current++ != '[') return 0;
    size_t capacity = 0;
    *merges = NULL;
    *count = 0;
    json_skip_ws(cursor);
    if (cursor->current < cursor->end && *cursor->current == ']') {
        cursor->current++;
        return 1;
    }
    for (;;) {
        char merge[8192];
        if (!json_parse_string(cursor, merge, sizeof(merge))) return 0;
        if (*count == capacity) {
            size_t next = capacity ? capacity * 2 : 256;
            if (next < capacity || next > 1000000) return 0;
            tokenizer_merge_entry_t* grown =
                (tokenizer_merge_entry_t*)realloc(*merges,
                                                   next * sizeof(**merges));
            if (!grown) return 0;
            *merges = grown;
            capacity = next;
        }
        (*merges)[*count].merge = strdup(merge);
        if (!(*merges)[*count].merge) return 0;
        (*count)++;
        json_skip_ws(cursor);
        if (cursor->current >= cursor->end) return 0;
        if (*cursor->current == ']') {
            cursor->current++;
            return 1;
        }
        if (*cursor->current++ != ',') return 0;
    }
}

static int tokenizer_parse_bool(json_cursor_t* cursor, int* value) {
    json_skip_ws(cursor);
    if (cursor->current + 4 <= cursor->end &&
        memcmp(cursor->current, "true", 4) == 0) {
        *value = 1;
        cursor->current += 4;
        return 1;
    }
    if (cursor->current + 5 <= cursor->end &&
        memcmp(cursor->current, "false", 5) == 0) {
        *value = 0;
        cursor->current += 5;
        return 1;
    }
    return 0;
}

static int tokenizer_parse_null(json_cursor_t* cursor) {
    json_skip_ws(cursor);
    if (cursor->current + 4 > cursor->end ||
        memcmp(cursor->current, "null", 4) != 0) return 0;
    cursor->current += 4;
    return 1;
}

static int tokenizer_parse_expected_type(json_cursor_t* cursor,
                                         const char* expected,
                                         const char* first_boolean_key,
                                         int first_boolean_value,
                                         const char* second_boolean_key,
                                         int second_boolean_value) {
    json_skip_ws(cursor);
    if (cursor->current >= cursor->end || *cursor->current++ != '{') return 0;
    int has_type = 0;
    int has_first_boolean = first_boolean_key == NULL;
    int has_second_boolean = second_boolean_key == NULL;
    for (;;) {
        char key[64];
        if (!json_parse_string(cursor, key, sizeof(key))) return 0;
        json_skip_ws(cursor);
        if (cursor->current >= cursor->end || *cursor->current++ != ':') return 0;
        if (strcmp(key, "type") == 0) {
            char type[32];
            if (!json_parse_string(cursor, type, sizeof(type)) ||
                strcmp(type, expected) != 0) return 0;
            has_type = 1;
        } else if (first_boolean_key &&
                   strcmp(key, first_boolean_key) == 0) {
            int value;
            if (!tokenizer_parse_bool(cursor, &value) ||
                value != first_boolean_value) return 0;
            has_first_boolean = 1;
        } else if (second_boolean_key &&
                   strcmp(key, second_boolean_key) == 0) {
            int value;
            if (!tokenizer_parse_bool(cursor, &value) ||
                value != second_boolean_value) return 0;
            has_second_boolean = 1;
        } else if (!json_skip_value(cursor, 1)) return 0;
        json_skip_ws(cursor);
        if (cursor->current >= cursor->end) return 0;
        if (*cursor->current == '}') {
            cursor->current++;
            return has_type && has_first_boolean && has_second_boolean;
        }
        if (*cursor->current++ != ',') return 0;
    }
}

static int tokenizer_parse_pretokenizer(json_cursor_t* cursor) {
    json_skip_ws(cursor);
    if (cursor->current >= cursor->end || *cursor->current++ != '{') return 0;
    int has_type = 0, has_list = 0;
    for (;;) {
        char key[64];
        if (!json_parse_string(cursor, key, sizeof(key))) return 0;
        json_skip_ws(cursor);
        if (cursor->current >= cursor->end || *cursor->current++ != ':') return 0;
        if (strcmp(key, "type") == 0) {
            char type[32];
            if (!json_parse_string(cursor, type, sizeof(type)) ||
                strcmp(type, "Sequence") != 0) return 0;
            has_type = 1;
        } else if (strcmp(key, "pretokenizers") == 0) {
            json_skip_ws(cursor);
            if (cursor->current >= cursor->end || *cursor->current++ != '[' ||
                !tokenizer_parse_expected_type(cursor, "Digits",
                                               "individual_digits", 1,
                                               NULL, 0)) return 0;
            json_skip_ws(cursor);
            if (cursor->current >= cursor->end || *cursor->current++ != ',' ||
                !tokenizer_parse_expected_type(cursor, "ByteLevel",
                                               "add_prefix_space", 0,
                                               "use_regex", 1)) return 0;
            json_skip_ws(cursor);
            if (cursor->current >= cursor->end || *cursor->current++ != ']') return 0;
            has_list = 1;
        } else if (!json_skip_value(cursor, 1)) return 0;
        json_skip_ws(cursor);
        if (cursor->current >= cursor->end) return 0;
        if (*cursor->current == '}') {
            cursor->current++;
            return has_type && has_list;
        }
        if (*cursor->current++ != ',') return 0;
    }
}

static int tokenizer_add_special(bdna_model_tokenizer_t* tokenizer,
                                 const char* content, uint32_t id) {
    if (!content[0]) return 0;
    char** tokens = (char**)realloc(
        tokenizer->special_tokens,
        (tokenizer->special_count + 1) * sizeof(*tokenizer->special_tokens));
    if (!tokens) return 0;
    tokenizer->special_tokens = tokens;
    int* ids = (int*)realloc(tokenizer->special_ids,
                            (tokenizer->special_count + 1) * sizeof(*ids));
    if (!ids) return 0;
    tokenizer->special_ids = ids;
    tokenizer->special_tokens[tokenizer->special_count] = strdup(content);
    if (!tokenizer->special_tokens[tokenizer->special_count]) return 0;
    tokenizer->special_ids[tokenizer->special_count] = (int)id;
    tokenizer->special_count++;
    return 1;
}

static int tokenizer_parse_added_tokens(json_cursor_t* cursor,
                                        bdna_model_tokenizer_t* tokenizer) {
    json_skip_ws(cursor);
    if (cursor->current >= cursor->end || *cursor->current++ != '[') return 0;
    json_skip_ws(cursor);
    if (cursor->current < cursor->end && *cursor->current == ']') {
        cursor->current++;
        return 1;
    }
    for (;;) {
        char content[4096] = {0};
        uint64_t id = UINT64_MAX;
        int special = 0;
        json_skip_ws(cursor);
        if (cursor->current >= cursor->end || *cursor->current++ != '{') return 0;
        for (;;) {
            char key[64];
            if (!json_parse_string(cursor, key, sizeof(key))) return 0;
            json_skip_ws(cursor);
            if (cursor->current >= cursor->end || *cursor->current++ != ':') return 0;
            if (strcmp(key, "content") == 0) {
                if (!json_parse_string(cursor, content, sizeof(content))) return 0;
            } else if (strcmp(key, "id") == 0) {
                if (!json_parse_u64(cursor, &id)) return 0;
            } else if (strcmp(key, "special") == 0) {
                json_skip_ws(cursor);
                if (cursor->current + 4 <= cursor->end &&
                    memcmp(cursor->current, "true", 4) == 0) {
                    special = 1;
                    cursor->current += 4;
                } else if (cursor->current + 5 <= cursor->end &&
                           memcmp(cursor->current, "false", 5) == 0) {
                    special = 0;
                    cursor->current += 5;
                } else return 0;
            } else if (!json_skip_value(cursor, 1)) return 0;
            json_skip_ws(cursor);
            if (cursor->current >= cursor->end) return 0;
            if (*cursor->current == '}') {
                cursor->current++;
                break;
            }
            if (*cursor->current++ != ',') return 0;
        }
        if (!special || id > UINT32_MAX ||
            !tokenizer_add_special(tokenizer, content, (uint32_t)id)) return 0;
        json_skip_ws(cursor);
        if (cursor->current >= cursor->end) return 0;
        if (*cursor->current == ']') {
            cursor->current++;
            return 1;
        }
        if (*cursor->current++ != ',') return 0;
    }
}

static int tokenizer_parse_model(json_cursor_t* cursor,
                                 tokenizer_vocab_entry_t** vocab,
                                 size_t* vocab_count,
                                 tokenizer_merge_entry_t** merges,
                                 size_t* merge_count) {
    json_skip_ws(cursor);
    if (cursor->current >= cursor->end || *cursor->current++ != '{') return 0;
    int bpe = 0, has_vocab = 0, has_merges = 0;
    int option_mask = 0;
    for (;;) {
        char key[64];
        if (!json_parse_string(cursor, key, sizeof(key))) return 0;
        json_skip_ws(cursor);
        if (cursor->current >= cursor->end || *cursor->current++ != ':') return 0;
        if (strcmp(key, "type") == 0) {
            char type[32];
            if (!json_parse_string(cursor, type, sizeof(type))) return 0;
            bpe = strcmp(type, "BPE") == 0;
        } else if (strcmp(key, "dropout") == 0 ||
                   strcmp(key, "unk_token") == 0 ||
                   strcmp(key, "continuing_subword_prefix") == 0 ||
                   strcmp(key, "end_of_word_suffix") == 0) {
            if (!tokenizer_parse_null(cursor)) return 0;
            option_mask |= strcmp(key, "dropout") == 0 ? 1 :
                           strcmp(key, "unk_token") == 0 ? 2 :
                           strcmp(key, "continuing_subword_prefix") == 0 ? 4 : 8;
        } else if (strcmp(key, "fuse_unk") == 0 ||
                   strcmp(key, "byte_fallback") == 0 ||
                   strcmp(key, "ignore_merges") == 0) {
            int value;
            if (!tokenizer_parse_bool(cursor, &value) || value) return 0;
            option_mask |= strcmp(key, "fuse_unk") == 0 ? 16 :
                           strcmp(key, "byte_fallback") == 0 ? 32 : 64;
        } else if (strcmp(key, "vocab") == 0) {
            if (has_vocab || !tokenizer_parse_vocab(cursor, vocab, vocab_count)) {
                return 0;
            }
            has_vocab = 1;
        } else if (strcmp(key, "merges") == 0) {
            if (has_merges ||
                !tokenizer_parse_merges(cursor, merges, merge_count)) return 0;
            has_merges = 1;
        } else if (!json_skip_value(cursor, 1)) return 0;
        json_skip_ws(cursor);
        if (cursor->current >= cursor->end) return 0;
        if (*cursor->current == '}') {
            cursor->current++;
            return bpe && has_vocab && has_merges && option_mask == 127;
        }
        if (*cursor->current++ != ',') return 0;
    }
}

static int tokenizer_codepoint_utf8(uint32_t codepoint, char output[8]) {
    size_t length = 0;
    if (!json_append_codepoint(output, 8, &length, codepoint)) return 0;
    output[length] = '\0';
    return 1;
}

static int tokenizer_build_vocab(bdna_model_tokenizer_t* tokenizer,
                                 tokenizer_vocab_entry_t* entries,
                                 size_t count) {
    if (!count) return 0;
    uint32_t maximum = 0;
    for (size_t i = 0; i < count; i++) {
        if (entries[i].id > maximum) maximum = entries[i].id;
    }
    if ((size_t)maximum + 1 != count) return 0;
    tokenizer->pieces = (char**)calloc(count, sizeof(*tokenizer->pieces));
    tokenizer->ids = (int*)malloc(count * sizeof(*tokenizer->ids));
    if (!tokenizer->pieces || !tokenizer->ids) return 0;
    tokenizer->count = count;
    for (size_t i = 0; i < count; i++) {
        uint32_t id = entries[i].id;
        if (tokenizer->pieces[id]) return 0;
        tokenizer->pieces[id] = entries[i].piece;
        entries[i].piece = NULL;
    }
    size_t slots = 1;
    while (slots < count * 2) {
        if (slots > SIZE_MAX / 2) return 0;
        slots *= 2;
    }
    tokenizer->vocab_slots = (int*)calloc(slots, sizeof(*tokenizer->vocab_slots));
    if (!tokenizer->vocab_slots) return 0;
    tokenizer->vocab_slot_count = slots;
    for (size_t id = 0; id < count; id++) {
        if (!tokenizer->pieces[id]) return 0;
        tokenizer->ids[id] = (int)id;
        size_t slot = (size_t)tokenizer_hash_bytes(tokenizer->pieces[id]) &
                      (slots - 1);
        while (tokenizer->vocab_slots[slot]) {
            size_t old_id = (size_t)tokenizer->vocab_slots[slot] - 1;
            if (strcmp(tokenizer->pieces[old_id], tokenizer->pieces[id]) == 0) {
                return 0;
            }
            slot = (slot + 1) & (slots - 1);
        }
        tokenizer->vocab_slots[slot] = (int)id + 1;
    }

    uint32_t byte_codepoints[256];
    int byte_mapped[256] = {0};
    for (int byte = 33; byte <= 126; byte++) {
        byte_codepoints[byte] = (uint32_t)byte;
        byte_mapped[byte] = 1;
    }
    for (int byte = 161; byte <= 172; byte++) {
        byte_codepoints[byte] = (uint32_t)byte;
        byte_mapped[byte] = 1;
    }
    for (int byte = 174; byte <= 255; byte++) {
        byte_codepoints[byte] = (uint32_t)byte;
        byte_mapped[byte] = 1;
    }
    uint32_t extra = 0;
    for (int byte = 0; byte < 256; byte++) {
        if (!byte_mapped[byte]) byte_codepoints[byte] = 256 + extra++;
        char symbol[8];
        if (!tokenizer_codepoint_utf8(byte_codepoints[byte], symbol)) return 0;
        tokenizer->byte_ids[byte] = tokenizer_vocab_lookup(tokenizer, symbol);
    }
    return 1;
}

static int tokenizer_build_merges(bdna_model_tokenizer_t* tokenizer,
                                  tokenizer_merge_entry_t* merges,
                                  size_t count) {
    if (!count || count > UINT32_MAX) return 0;
    tokenizer->merge_left = (uint32_t*)malloc(count * sizeof(uint32_t));
    tokenizer->merge_right = (uint32_t*)malloc(count * sizeof(uint32_t));
    tokenizer->merge_output = (uint32_t*)malloc(count * sizeof(uint32_t));
    if (!tokenizer->merge_left || !tokenizer->merge_right ||
        !tokenizer->merge_output) return 0;
    size_t slots = 1;
    while (slots < count * 2) {
        if (slots > SIZE_MAX / 2) return 0;
        slots *= 2;
    }
    tokenizer->merge_slots =
        (uint32_t*)calloc(slots, sizeof(*tokenizer->merge_slots));
    if (!tokenizer->merge_slots) return 0;
    tokenizer->merge_slot_count = slots;
    tokenizer->merge_count = count;
    for (size_t rank = 0; rank < count; rank++) {
        char* separator = strchr(merges[rank].merge, ' ');
        if (!separator || separator == merges[rank].merge || !separator[1]) return 0;
        *separator = '\0';
        int left = tokenizer_vocab_lookup(tokenizer, merges[rank].merge);
        int right = tokenizer_vocab_lookup(tokenizer, separator + 1);
        if (left < 0 || right < 0) return 0;
        size_t left_len = strlen(merges[rank].merge);
        size_t right_len = strlen(separator + 1);
        if (left_len > SIZE_MAX - right_len - 1) return 0;
        char* merged = (char*)malloc(left_len + right_len + 1);
        if (!merged) return 0;
        memcpy(merged, merges[rank].merge, left_len);
        memcpy(merged + left_len, separator + 1, right_len + 1);
        int merged_id = tokenizer_vocab_lookup(tokenizer, merged);
        free(merged);
        if (merged_id < 0) return 0;
        tokenizer->merge_left[rank] = (uint32_t)left;
        tokenizer->merge_right[rank] = (uint32_t)right;
        tokenizer->merge_output[rank] = (uint32_t)merged_id;
        size_t slot = (size_t)tokenizer_hash_pair((uint32_t)left,
                                                   (uint32_t)right) &
                      (slots - 1);
        while (tokenizer->merge_slots[slot]) {
            uint32_t old = tokenizer->merge_slots[slot] - 1;
            if (tokenizer->merge_left[old] == (uint32_t)left &&
                tokenizer->merge_right[old] == (uint32_t)right) return 0;
            slot = (slot + 1) & (slots - 1);
        }
        tokenizer->merge_slots[slot] = (uint32_t)rank + 1;
    }
    return 1;
}

bdna_model_tokenizer_t* bdna_model_tokenizer_load_huggingface(const char* path) {
    if (!path) return NULL;
    char* text = read_text_file(path);
    if (!text) return NULL;
    tokenizer_vocab_entry_t* vocab = NULL;
    tokenizer_merge_entry_t* merges = NULL;
    size_t vocab_count = 0, merge_count = 0;
    bdna_model_tokenizer_t* tokenizer =
        (bdna_model_tokenizer_t*)calloc(1, sizeof(*tokenizer));
    int ok = tokenizer != NULL;
    json_cursor_t cursor = {text, text + strlen(text)};
    json_skip_ws(&cursor);
    if (ok && (cursor.current >= cursor.end || *cursor.current++ != '{')) ok = 0;
    int has_model = 0, has_pretokenizer = 0;
    if (ok) {
        json_skip_ws(&cursor);
        while (cursor.current < cursor.end && *cursor.current != '}') {
            char key[64];
            if (!json_parse_string(&cursor, key, sizeof(key))) {
                ok = 0; break;
            }
            json_skip_ws(&cursor);
            if (cursor.current >= cursor.end || *cursor.current++ != ':') {
                ok = 0; break;
            }
            if (strcmp(key, "model") == 0) {
                if (has_model ||
                    !tokenizer_parse_model(&cursor, &vocab, &vocab_count,
                                           &merges, &merge_count)) {
                    ok = 0; break;
                }
                has_model = 1;
            } else if (strcmp(key, "pre_tokenizer") == 0) {
                if (has_pretokenizer ||
                    !tokenizer_parse_pretokenizer(&cursor)) {
                    ok = 0; break;
                }
                has_pretokenizer = 1;
            } else if (strcmp(key, "added_tokens") == 0) {
                if (!tokenizer_parse_added_tokens(&cursor, tokenizer)) {
                    ok = 0; break;
                }
            } else if (!json_skip_value(&cursor, 1)) {
                ok = 0; break;
            }
            json_skip_ws(&cursor);
            if (cursor.current >= cursor.end) { ok = 0; break; }
            if (*cursor.current == '}') break;
            if (*cursor.current++ != ',') { ok = 0; break; }
            json_skip_ws(&cursor);
        }
        if (cursor.current >= cursor.end || *cursor.current++ != '}') ok = 0;
        json_skip_ws(&cursor);
        if (cursor.current != cursor.end) ok = 0;
    }
    if (ok && (!has_model || !has_pretokenizer ||
               !tokenizer_build_vocab(tokenizer, vocab, vocab_count))) ok = 0;
    if (ok && !tokenizer_build_merges(tokenizer, merges, merge_count)) ok = 0;
    for (size_t i = 0; ok && i < tokenizer->special_count; i++) {
        int id = tokenizer->special_ids[i];
        if ((size_t)id >= tokenizer->count ||
            strcmp(tokenizer->pieces[id], tokenizer->special_tokens[i]) != 0) {
            ok = 0;
        }
        for (size_t j = 0; ok && j < i; j++) {
            if (tokenizer->special_ids[j] == id ||
                strcmp(tokenizer->special_tokens[j],
                       tokenizer->special_tokens[i]) == 0) ok = 0;
        }
    }
    if (ok) {
        int error_code;
        PCRE2_SIZE error_offset;
        static const char pattern[] =
            "'(?i:[sdmt]|ll|ve|re)| ?\\p{L}+| ?\\p{N}|"
            " ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+";
        tokenizer->pretokenizer = pcre2_compile(
            (PCRE2_SPTR)pattern, PCRE2_ZERO_TERMINATED,
            PCRE2_UTF | PCRE2_UCP, &error_code, &error_offset, NULL);
        if (!tokenizer->pretokenizer) ok = 0;
    }
    for (size_t i = 0; i < vocab_count; i++) free(vocab[i].piece);
    for (size_t i = 0; i < merge_count; i++) free(merges[i].merge);
    free(vocab);
    free(merges);
    free(text);
    if (!ok) {
        bdna_model_tokenizer_destroy(tokenizer);
        return NULL;
    }
    tokenizer->byte_bpe = 1;
    return tokenizer;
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
    size_t candidate_bytes;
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
        !checked_size_mul((size_t)config->vocabulary_size,
                          sizeof(bdna_candidate_t), &candidate_bytes) ||
        !checked_size_add(scratch_bytes, candidate_bytes, &scratch_bytes) ||
        !checked_size_add((size_t)weights_bytes, cache_bytes, &total_bytes) ||
        !checked_size_add(total_bytes, scratch_bytes, &total_bytes)) return 0;
    *required = total_bytes;
    return 1;
}

static bdna_status_t validate_safetensor_entries(
    safetensor_entry_t* entries, size_t count, uint64_t data_size) {
    uint64_t expected_offset = 0;
    qsort(entries, count, sizeof(*entries), safetensor_offset_compare);
    for (size_t i = 0; i < count; i++) {
        safetensor_entry_t* entry = &entries[i];
        if (entry->data_start != expected_offset ||
            entry->data_end < entry->data_start ||
            entry->data_end > data_size) return BDNA_ERR_CORRUPT;
        if (!entry->name[0] || entry->ndim <= 0 ||
            entry->ndim > BDNA_MAX_DIMS) return BDNA_ERR_SHAPE;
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
        for (size_t previous = 0; previous < i; previous++) {
            if (strcmp(entries[previous].name, entry->name) == 0) {
                return BDNA_ERR_CORRUPT;
            }
        }
        expected_offset = entry->data_end;
    }
    return expected_offset == data_size ? BDNA_OK : BDNA_ERR_CORRUPT;
}

static bdna_status_t quantize_weight_row(const float* source, size_t columns,
                                         int8_t* destination, float* scale) {
    float maximum = 0.0f;
    for (size_t i = 0; i < columns; i++) {
        if (!f32_is_finite(source[i])) return BDNA_ERR_CORRUPT;
        float magnitude = fabsf(source[i]);
        if (magnitude > maximum) maximum = magnitude;
    }
    float row_scale = maximum > 0.0f ? maximum / 127.0f : 1.0f;
    if (!f32_is_finite(row_scale) || row_scale <= 0.0f) {
        return BDNA_ERR_CORRUPT;
    }
    for (size_t i = 0; i < columns; i++) {
        float rounded = roundf(source[i] / row_scale);
        if (rounded < -127.0f) rounded = -127.0f;
        if (rounded > 127.0f) rounded = 127.0f;
        destination[i] = (int8_t)rounded;
    }
    *scale = row_scale;
    return BDNA_OK;
}

#if defined(BDNA_MODEL_HAS_X86_TARGET_INTRINSICS)
__attribute__((target("avx512f,avx512bw")))
static bdna_status_t quantize_weight_row_avx512(
    const float* source, size_t columns, int8_t* destination, float* scale) {
    const __m512 infinity = _mm512_set1_ps(INFINITY);
    __m512 maximums = _mm512_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= columns; i += 16) {
        __m512 values = _mm512_loadu_ps(source + i);
        __m512 absolute = _mm512_castsi512_ps(_mm512_and_si512(
            _mm512_castps_si512(values), _mm512_set1_epi32(INT32_MAX)));
        if (_mm512_cmp_ps_mask(values, values, _CMP_ORD_Q) != 0xffff ||
            _mm512_cmp_ps_mask(absolute, infinity, _CMP_LT_OQ) != 0xffff) {
            return BDNA_ERR_CORRUPT;
        }
        maximums = _mm512_max_ps(maximums, absolute);
    }

    float lanes[16];
    _mm512_storeu_ps(lanes, maximums);
    float maximum = 0.0f;
    for (size_t lane = 0; lane < 16; lane++) {
        if (lanes[lane] > maximum) maximum = lanes[lane];
    }
    for (; i < columns; i++) {
        if (!f32_is_finite(source[i])) return BDNA_ERR_CORRUPT;
        float magnitude = fabsf(source[i]);
        if (magnitude > maximum) maximum = magnitude;
    }

    float row_scale = maximum > 0.0f ? maximum / 127.0f : 1.0f;
    if (!f32_is_finite(row_scale) || row_scale <= 0.0f) {
        return BDNA_ERR_CORRUPT;
    }

    const __m512 scale_vector = _mm512_set1_ps(row_scale);
    const __m512 zero = _mm512_setzero_ps();
    const __m512 half = _mm512_set1_ps(0.5f);
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 minus_one = _mm512_set1_ps(-1.0f);
    i = 0;
    for (; i + 16 <= columns; i += 16) {
        __m512 values = _mm512_loadu_ps(source + i);
        __m512 scaled = _mm512_div_ps(values, scale_vector);
        __m512 truncated = _mm512_roundscale_ps(
            scaled, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
        __m512 difference = _mm512_sub_ps(scaled, truncated);
        __m512 fraction = _mm512_castsi512_ps(_mm512_and_si512(
            _mm512_castps_si512(difference), _mm512_set1_epi32(INT32_MAX)));
        __mmask16 increment = _mm512_cmp_ps_mask(fraction, half, _CMP_GE_OQ);
        __mmask16 negative = _mm512_cmp_ps_mask(scaled, zero, _CMP_LT_OQ);
        __m512 direction = _mm512_mask_blend_ps(negative, one, minus_one);
        __m512 rounded = _mm512_mask_add_ps(
            truncated, increment, truncated, direction);
        __m512i integers = _mm512_cvttps_epi32(rounded);
        __m128i bytes = _mm512_cvtsepi32_epi8(integers);
        _mm_storeu_si128((__m128i*)(void*)(destination + i), bytes);
    }
    for (; i < columns; i++) {
        float rounded = roundf(source[i] / row_scale);
        if (rounded < -127.0f) rounded = -127.0f;
        if (rounded > 127.0f) rounded = 127.0f;
        destination[i] = (int8_t)rounded;
    }
    *scale = row_scale;
    return BDNA_OK;
}
#endif

static bdna_status_t load_safetensor_model(
    FILE* source, const bdna_model_config_t* config,
    safetensor_entry_t* entries, size_t count, uint64_t data_start,
    uint64_t data_size, int quantized, bdna_model_t** model_out,
    char* error_message, size_t error_capacity) {
    bdna_status_t status =
        validate_safetensor_entries(entries, count, data_size);
    if (status != BDNA_OK) {
        set_loader_error(error_message, error_capacity,
                         "Safetensors offsets, dtype, or tensor sizes are invalid");
        return status;
    }

    size_t weights_bytes = 0;
    for (size_t i = 0; i < count; i++) {
        size_t elements = 1;
        for (int d = 0; d < entries[i].ndim; d++) {
            if (!checked_size_mul(elements, (size_t)entries[i].shape[d],
                                  &elements)) {
                set_loader_error(error_message, error_capacity,
                                 "Safetensors tensor dimensions overflow");
                return BDNA_ERR_SHAPE;
            }
        }
        size_t tensor_bytes;
        if (quantized && entries[i].ndim == 2) {
            size_t scale_bytes;
            if (!checked_size_mul((size_t)entries[i].shape[0], sizeof(float),
                                  &scale_bytes) ||
                !checked_size_add(elements, scale_bytes, &tensor_bytes)) {
                set_loader_error(error_message, error_capacity,
                                 "Quantized tensor size overflows");
                return BDNA_ERR_SHAPE;
            }
        } else if (!checked_size_mul(elements, sizeof(float), &tensor_bytes)) {
            set_loader_error(error_message, error_capacity,
                             "F32 tensor size overflows");
            return BDNA_ERR_SHAPE;
        }
        if (!checked_size_add(weights_bytes, tensor_bytes, &weights_bytes)) {
            set_loader_error(error_message, error_capacity,
                             "Model weight storage size overflows");
            return BDNA_ERR_SHAPE;
        }
    }

    size_t required_bytes;
    if (!model_required_bytes(config, weights_bytes, &required_bytes) ||
        required_bytes > config->memory_limit_bytes) {
        set_loader_error(error_message, error_capacity,
                         "model weights, KV cache, and scratch exceed the configured memory limit");
        return BDNA_ERR_NOMEM;
    }
    if (count > UINT32_MAX) return BDNA_ERR_CORRUPT;

    bdna_model_t* model = (bdna_model_t*)calloc(1, sizeof(*model));
    if (!model) {
        set_loader_error(error_message, error_capacity,
                         "unable to allocate model state");
        return BDNA_ERR_NOMEM;
    }
    if (!model_lifecycle_init(model)) {
        free(model);
        set_loader_error(error_message, error_capacity,
                         "unable to allocate model lifecycle state");
        return BDNA_ERR_NOMEM;
    }
    model->config = *config;
    model->weight_count = count;
    model->quantized = quantized;
    model->weights = (bdna_weight_t*)calloc(count, sizeof(*model->weights));
    if (!model->weights) {
        bdna_model_destroy(model);
        set_loader_error(error_message, error_capacity,
                         "unable to allocate tensor descriptors");
        return BDNA_ERR_NOMEM;
    }

    for (size_t i = 0; i < count; i++) {
        safetensor_entry_t* entry = &entries[i];
        bdna_weight_t* weight = &model->weights[i];
        size_t elements = 1;
        for (int d = 0; d < entry->ndim; d++) {
            if (!checked_size_mul(elements, (size_t)entry->shape[d],
                                  &elements)) {
                status = BDNA_ERR_SHAPE;
                goto fail;
            }
        }
        weight->name = strdup(entry->name);
        if (!weight->name) {
            status = BDNA_ERR_NOMEM;
            goto fail;
        }
        weight->ndim = entry->ndim;
        weight->dtype = BDNA_F32;
        weight->count = elements;
        for (int d = 0; d < entry->ndim; d++) {
            weight->shape[d] = entry->shape[d];
        }

        uint64_t source_offset;
        if (entry->data_start > UINT64_MAX - data_start) {
            status = BDNA_ERR_CORRUPT;
            goto fail;
        }
        source_offset = data_start + entry->data_start;
        if (source_offset > LONG_MAX ||
            fseek(source, (long)source_offset, SEEK_SET) != 0) {
            status = BDNA_ERR_IO;
            goto fail;
        }

        if (quantized && entry->ndim == 2) {
            size_t rows = (size_t)entry->shape[0];
            size_t columns = (size_t)entry->shape[1];
            size_t row_bytes;
            size_t scale_bytes;
            if (!checked_size_mul(columns, sizeof(float), &row_bytes) ||
                !checked_size_mul(rows, sizeof(float), &scale_bytes)) {
                status = BDNA_ERR_SHAPE;
                goto fail;
            }
            weight->q8_data = (int8_t*)malloc(elements);
            weight->q8_scales = (float*)malloc(scale_bytes);
            float* row = (float*)malloc(row_bytes);
            if (!weight->q8_data || !weight->q8_scales || !row) {
                free(row);
                status = BDNA_ERR_NOMEM;
                goto fail;
            }
            weight->q8_rows = rows;
            weight->q8_columns = columns;
            for (size_t r = 0; r < rows; r++) {
                if (fread(row, sizeof(float), columns, source) != columns) {
                    status = BDNA_ERR_IO;
                    break;
                }
#if defined(BDNA_MODEL_HAS_X86_TARGET_INTRINSICS)
                if (columns >= 32 && __builtin_cpu_supports("avx512f") &&
                    __builtin_cpu_supports("avx512bw")) {
                    status = quantize_weight_row_avx512(
                        row, columns, weight->q8_data + r * columns,
                        &weight->q8_scales[r]);
                } else
#endif
                {
                    status = quantize_weight_row(
                        row, columns, weight->q8_data + r * columns,
                        &weight->q8_scales[r]);
                }
                if (status != BDNA_OK) break;
            }
            free(row);
            if (status != BDNA_OK) goto fail;
            model->allocated_bytes += elements + scale_bytes;
        } else {
            size_t tensor_bytes;
            if (!checked_size_mul(elements, sizeof(float), &tensor_bytes)) {
                status = BDNA_ERR_SHAPE;
                goto fail;
            }
            weight->data = (float*)malloc(tensor_bytes);
            if (!weight->data) {
                status = BDNA_ERR_NOMEM;
                goto fail;
            }
            if (fread(weight->data, sizeof(float), elements, source) != elements) {
                status = BDNA_ERR_IO;
                goto fail;
            }
            for (size_t element = 0; element < elements; element++) {
                if (!f32_is_finite(weight->data[element])) {
                    status = BDNA_ERR_CORRUPT;
                    goto fail;
                }
            }
            model->allocated_bytes += tensor_bytes;
        }
    }

    status = model_allocate_runtime(model);
    if (status != BDNA_OK) {
        set_loader_error(error_message, error_capacity,
                         "checkpoint failed model validation or allocation");
        goto fail;
    }
    *model_out = model;
    return BDNA_OK;

fail:
    bdna_model_destroy(model);
    if (status == BDNA_ERR_IO) {
        set_loader_error(error_message, error_capacity,
                         "unable to read Safetensors tensor data");
    } else if (status == BDNA_ERR_NOMEM) {
        set_loader_error(error_message, error_capacity,
                         "unable to allocate model weight storage");
    } else if (status == BDNA_ERR_CORRUPT) {
        set_loader_error(error_message, error_capacity,
                         "Safetensors contains a non-finite or invalid weight");
    } else if (status == BDNA_ERR_SHAPE) {
        set_loader_error(error_message, error_capacity,
                         "Safetensors tensor shape is invalid");
    }
    return status;
}

static bdna_status_t native_model_load_safetensors_ex(
    const char* weights_path, const bdna_model_config_t* config,
    bdna_model_t** model_out, char* error_message, size_t error_capacity,
    int quantized) {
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
    if (quantized &&
        strcmp(config->architecture, "llama-hf-f32-v1") != 0) {
        set_loader_error(error_message, error_capacity,
                         "row-wise INT8 weights are supported for Llama models only");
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
    if (strcmp(config->architecture, "llama-hf-f32-v1") == 0 &&
        !remap_llama_safetensors(entries, count, config)) {
        free(entries);
        free(header);
        fclose(source);
        set_loader_error(error_message, error_capacity,
                         "checkpoint contains an unsupported Llama tensor name");
        return BDNA_ERR_UNSUPPORTED;
    }

    uint64_t data_offset = 8 + header_size;
    uint64_t tensor_data_size = (uint64_t)file_size - data_offset;
    bdna_status_t load_status = load_safetensor_model(
        source, config, entries, count, data_offset, tensor_data_size,
        quantized, model_out, error_message, error_capacity);
    free(entries);
    free(header);
    fclose(source);
    return load_status;
}

bdna_status_t bdna_native_model_load_safetensors_ex(
    const char* weights_path, const bdna_model_config_t* config,
    bdna_model_t** model_out, char* error_message, size_t error_capacity) {
    return native_model_load_safetensors_ex(
        weights_path, config, model_out, error_message, error_capacity, 0);
}

bdna_status_t bdna_native_model_load_safetensors_q8_ex(
    const char* weights_path, const bdna_model_config_t* config,
    bdna_model_t** model_out, char* error_message, size_t error_capacity) {
    return native_model_load_safetensors_ex(
        weights_path, config, model_out, error_message, error_capacity, 1);
}

static int host_is_little_endian(void) {
    const uint16_t value = 1;
    return *(const uint8_t*)&value == 1;
}

static int write_u32_le(FILE* file, uint32_t value) {
    uint8_t bytes[4] = {
        (uint8_t)value, (uint8_t)(value >> 8),
        (uint8_t)(value >> 16), (uint8_t)(value >> 24)
    };
    return fwrite(bytes, 1, sizeof(bytes), file) == sizeof(bytes);
}

static int write_u64_le(FILE* file, uint64_t value) {
    uint8_t bytes[8];
    for (size_t i = 0; i < sizeof(bytes); i++) {
        bytes[i] = (uint8_t)(value >> (i * 8));
    }
    return fwrite(bytes, 1, sizeof(bytes), file) == sizeof(bytes);
}

static int read_u32_le(FILE* file, uint32_t* value) {
    uint8_t bytes[4];
    if (fread(bytes, 1, sizeof(bytes), file) != sizeof(bytes)) return 0;
    *value = (uint32_t)bytes[0] | ((uint32_t)bytes[1] << 8) |
             ((uint32_t)bytes[2] << 16) | ((uint32_t)bytes[3] << 24);
    return 1;
}

static int read_u64_le(FILE* file, uint64_t* value) {
    uint8_t bytes[8];
    if (fread(bytes, 1, sizeof(bytes), file) != sizeof(bytes)) return 0;
    uint64_t parsed = 0;
    for (size_t i = 0; i < sizeof(bytes); i++) {
        parsed |= (uint64_t)bytes[i] << (i * 8);
    }
    *value = parsed;
    return 1;
}

bdna_status_t bdna_model_save_q8(const bdna_model_t* model,
                                 const char* weights_path) {
    if (!model || !weights_path || !weights_path[0]) return BDNA_ERR_INVALID;
    if (!model->quantized ||
        strcmp(model->config.architecture, "llama-hf-f32-v1") != 0) {
        return BDNA_ERR_UNSUPPORTED;
    }
    if (!host_is_little_endian()) return BDNA_ERR_UNSUPPORTED;
    FILE* file = fopen(weights_path, "wb");
    if (!file) return BDNA_ERR_IO;
    int ok = fwrite("BDQ8", 1, 4, file) == 4 &&
             write_u32_le(file, 1) &&
             write_u32_le(file, (uint32_t)model->weight_count);
    for (size_t i = 0; i < model->weight_count && ok; i++) {
        const bdna_weight_t* weight = &model->weights[i];
        size_t name_length = strlen(weight->name);
        uint32_t representation = weight->q8_data ? 1U : 0U;
        if (!name_length || name_length > 4096 ||
            (representation == 1 &&
             (!weight->q8_scales || weight->ndim != 2)) ||
            (representation == 0 &&
             (!weight->data || weight->ndim != 1))) {
            ok = 0;
            break;
        }
        ok = write_u32_le(file, (uint32_t)name_length) &&
             fwrite(weight->name, 1, name_length, file) == name_length &&
             write_u32_le(file, (uint32_t)weight->ndim) &&
             write_u32_le(file, representation);
        for (int d = 0; d < weight->ndim && ok; d++) {
            ok = weight->shape[d] > 0 &&
                 write_u64_le(file, (uint64_t)weight->shape[d]);
        }
        ok = ok && write_u64_le(file, (uint64_t)weight->count);
        if (!ok) break;
        if (representation == 1) {
            ok = write_u64_le(file, (uint64_t)weight->q8_rows) &&
                 fwrite(weight->q8_data, 1, weight->count, file) ==
                     weight->count;
            for (size_t row = 0; row < weight->q8_rows && ok; row++) {
                if (!f32_is_finite(weight->q8_scales[row]) ||
                    weight->q8_scales[row] <= 0.0f) {
                    ok = 0;
                    break;
                }
                ok = fwrite(&weight->q8_scales[row], sizeof(float), 1,
                            file) == 1;
            }
        } else {
            for (size_t element = 0; element < weight->count && ok; element++) {
                if (!f32_is_finite(weight->data[element])) {
                    ok = 0;
                    break;
                }
                ok = fwrite(&weight->data[element], sizeof(float), 1,
                            file) == 1;
            }
        }
    }
    if (fflush(file) != 0) ok = 0;
    if (fclose(file) != 0) ok = 0;
    return ok ? BDNA_OK : BDNA_ERR_IO;
}

bdna_status_t bdna_native_model_load_q8_ex(
    const char* weights_path, const bdna_model_config_t* config,
    bdna_model_t** model_out, char* error_message, size_t error_capacity) {
    if (model_out) *model_out = NULL;
    set_loader_error(error_message, error_capacity, "");
    if (!weights_path || !config || !model_out) {
        set_loader_error(error_message, error_capacity,
                         "model output, Q8 checkpoint path, and configuration are required");
        return BDNA_ERR_INVALID;
    }
    if (!host_is_little_endian() ||
        strcmp(config->architecture, "llama-hf-f32-v1") != 0 ||
        (strcmp(config->weight_format, "safetensors") != 0 &&
         strcmp(config->weight_format, "BDQ8") != 0)) {
        set_loader_error(error_message, error_capacity,
                         "BDQ8 requires a little-endian host and the Llama Safetensors config");
        return BDNA_ERR_UNSUPPORTED;
    }
    bdna_status_t config_status = bdna_model_config_validate(config);
    if (config_status != BDNA_OK) {
        set_loader_error(error_message, error_capacity,
                         "model configuration is invalid or unsupported");
        return config_status;
    }
    FILE* file = fopen(weights_path, "rb");
    if (!file) {
        if (error_message && error_capacity) {
            snprintf(error_message, error_capacity, "unable to open Q8 checkpoint: %s",
                     strerror(errno));
        }
        return BDNA_ERR_IO;
    }
    if (fseek(file, 0, SEEK_END) != 0) {
        fclose(file);
        set_loader_error(error_message, error_capacity,
                         "unable to determine Q8 checkpoint size");
        return BDNA_ERR_IO;
    }
    long file_size = ftell(file);
    if (file_size < 0) {
        fclose(file);
        set_loader_error(error_message, error_capacity,
                         "unable to determine Q8 checkpoint size");
        return BDNA_ERR_IO;
    }
    if (file_size < 12) {
        fclose(file);
        set_loader_error(error_message, error_capacity,
                         "Q8 checkpoint is shorter than its header");
        return BDNA_ERR_CORRUPT;
    }
    if ((uint64_t)file_size > config->memory_limit_bytes) {
        fclose(file);
        set_loader_error(error_message, error_capacity,
                         "Q8 checkpoint exceeds the configured memory limit");
        return BDNA_ERR_NOMEM;
    }
    if (fseek(file, 0, SEEK_SET) != 0) {
        fclose(file);
        set_loader_error(error_message, error_capacity,
                         "unable to seek to Q8 checkpoint start");
        return BDNA_ERR_IO;
    }
    char magic[4];
    uint32_t version;
    uint32_t tensor_count;
    if (fread(magic, 1, sizeof(magic), file) != sizeof(magic) ||
        !read_u32_le(file, &version) || !read_u32_le(file, &tensor_count) ||
        memcmp(magic, "BDQ8", 4) != 0 || version != 1 ||
        tensor_count == 0 || tensor_count > 10000) {
        fclose(file);
        set_loader_error(error_message, error_capacity,
                         "Q8 checkpoint header is invalid");
        return BDNA_ERR_CORRUPT;
    }

    bdna_model_t* model = (bdna_model_t*)calloc(1, sizeof(*model));
    if (!model) {
        fclose(file);
        set_loader_error(error_message, error_capacity,
                         "unable to allocate model state");
        return BDNA_ERR_NOMEM;
    }
    if (!model_lifecycle_init(model)) {
        free(model);
        fclose(file);
        set_loader_error(error_message, error_capacity,
                         "unable to allocate model lifecycle state");
        return BDNA_ERR_NOMEM;
    }
    model->config = *config;
    model->weight_count = tensor_count;
    model->quantized = 1;
    model->weights =
        (bdna_weight_t*)calloc(tensor_count, sizeof(*model->weights));
    if (!model->weights) {
        bdna_model_destroy(model);
        fclose(file);
        set_loader_error(error_message, error_capacity,
                         "unable to allocate tensor descriptors");
        return BDNA_ERR_NOMEM;
    }

    bdna_status_t status = BDNA_OK;
    for (uint32_t wi = 0; wi < tensor_count; wi++) {
        uint32_t name_length;
        uint32_t ndim;
        uint32_t representation;
        if (!read_u32_le(file, &name_length) || name_length == 0 ||
            name_length > 4096) {
            status = BDNA_ERR_CORRUPT;
            goto q8_load_fail;
        }
        bdna_weight_t* weight = &model->weights[wi];
        weight->name = (char*)malloc((size_t)name_length + 1);
        if (!weight->name ||
            fread(weight->name, 1, name_length, file) != name_length ||
            memchr(weight->name, '\0', name_length) != NULL) {
            status = weight->name ? BDNA_ERR_CORRUPT : BDNA_ERR_NOMEM;
            goto q8_load_fail;
        }
        weight->name[name_length] = '\0';
        if (!read_u32_le(file, &ndim) || ndim == 0 ||
            ndim > BDNA_MAX_DIMS ||
            !read_u32_le(file, &representation) || representation > 1) {
            status = BDNA_ERR_CORRUPT;
            goto q8_load_fail;
        }
        weight->ndim = (int)ndim;
        weight->dtype = BDNA_F32;
        size_t elements = 1;
        for (uint32_t d = 0; d < ndim; d++) {
            uint64_t dimension;
            if (!read_u64_le(file, &dimension) || dimension == 0 ||
                dimension > INT64_MAX || dimension > SIZE_MAX ||
                !checked_size_mul(elements, (size_t)dimension, &elements)) {
                status = BDNA_ERR_SHAPE;
                goto q8_load_fail;
            }
            weight->shape[d] = (int64_t)dimension;
        }
        uint64_t serialized_elements;
        if (!read_u64_le(file, &serialized_elements) ||
            serialized_elements != elements) {
            status = BDNA_ERR_SHAPE;
            goto q8_load_fail;
        }
        weight->count = elements;
        if (representation == 1) {
            uint64_t scale_count;
            if (ndim != 2 ||
                !read_u64_le(file, &scale_count) ||
                scale_count != (uint64_t)weight->shape[0]) {
                status = BDNA_ERR_SHAPE;
                goto q8_load_fail;
            }
            weight->q8_rows = (size_t)weight->shape[0];
            weight->q8_columns = (size_t)weight->shape[1];
            size_t scale_bytes;
            if (!checked_size_mul(weight->q8_rows, sizeof(float),
                                  &scale_bytes)) {
                status = BDNA_ERR_SHAPE;
                goto q8_load_fail;
            }
            weight->q8_data = (int8_t*)malloc(elements);
            weight->q8_scales = (float*)malloc(scale_bytes);
            if (!weight->q8_data || !weight->q8_scales) {
                status = BDNA_ERR_NOMEM;
                goto q8_load_fail;
            }
            if (fread(weight->q8_data, 1, elements, file) != elements ||
                fread(weight->q8_scales, sizeof(float), weight->q8_rows,
                      file) != weight->q8_rows) {
                status = BDNA_ERR_IO;
                goto q8_load_fail;
            }
            for (size_t i = 0; i < elements; i++) {
                if (weight->q8_data[i] == INT8_MIN) {
                    status = BDNA_ERR_CORRUPT;
                    goto q8_load_fail;
                }
            }
            for (size_t row = 0; row < weight->q8_rows; row++) {
                if (!f32_is_finite(weight->q8_scales[row]) ||
                    weight->q8_scales[row] <= 0.0f) {
                    status = BDNA_ERR_CORRUPT;
                    goto q8_load_fail;
                }
            }
            if (!checked_size_add(model->allocated_bytes, elements,
                                  &model->allocated_bytes) ||
                !checked_size_add(model->allocated_bytes, scale_bytes,
                                  &model->allocated_bytes)) {
                status = BDNA_ERR_NOMEM;
                goto q8_load_fail;
            }
        } else {
            size_t data_bytes;
            if (ndim != 1 ||
                !checked_size_mul(elements, sizeof(float), &data_bytes)) {
                status = BDNA_ERR_SHAPE;
                goto q8_load_fail;
            }
            weight->data = (float*)malloc(data_bytes);
            if (!weight->data) {
                status = BDNA_ERR_NOMEM;
                goto q8_load_fail;
            }
            if (fread(weight->data, sizeof(float), elements, file) != elements) {
                status = BDNA_ERR_IO;
                goto q8_load_fail;
            }
            for (size_t i = 0; i < elements; i++) {
                if (!f32_is_finite(weight->data[i])) {
                    status = BDNA_ERR_CORRUPT;
                    goto q8_load_fail;
                }
            }
            if (!checked_size_add(model->allocated_bytes, data_bytes,
                                  &model->allocated_bytes)) {
                status = BDNA_ERR_NOMEM;
                goto q8_load_fail;
            }
        }
        for (size_t previous = 0; previous < wi; previous++) {
            if (strcmp(model->weights[previous].name, weight->name) == 0) {
                status = BDNA_ERR_CORRUPT;
                goto q8_load_fail;
            }
        }
    }
    long end_offset = ftell(file);
    fclose(file);
    if (end_offset < 0 || end_offset != file_size) {
        status = BDNA_ERR_CORRUPT;
        goto q8_model_fail;
    }
    status = model_allocate_runtime(model);
    if (status != BDNA_OK) {
        set_loader_error(error_message, error_capacity,
                         "Q8 checkpoint failed model validation or allocation");
        goto q8_model_fail;
    }
    *model_out = model;
    return BDNA_OK;

q8_load_fail:
    fclose(file);
q8_model_fail:
    bdna_model_destroy(model);
    if (status == BDNA_ERR_IO) {
        set_loader_error(error_message, error_capacity,
                         "unable to read Q8 tensor data");
    } else if (status == BDNA_ERR_NOMEM) {
        set_loader_error(error_message, error_capacity,
                         "unable to allocate Q8 model storage");
    } else if (status == BDNA_ERR_SHAPE) {
        set_loader_error(error_message, error_capacity,
                         "Q8 tensor shape or scale count is invalid");
    } else if (status == BDNA_ERR_CORRUPT) {
        set_loader_error(error_message, error_capacity,
                         "Q8 tensor data or scale is invalid");
    }
    return status;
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
    model->state.cache_length = 0;
    model->state.logits_valid = 0;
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

static int weight_copy_row(const bdna_weight_t* weight, size_t row,
                           size_t columns, float* output) {
    if (!weight || !output || row >= (size_t)weight->shape[0] ||
        columns != (size_t)weight->shape[1]) return 0;
    if (!weight->q8_data) {
        if (!weight->data) return 0;
        memcpy(output, weight->data + row * columns,
               columns * sizeof(float));
        return 1;
    }
    if (!weight->q8_scales || !weight->q8_data ||
        row >= weight->q8_rows || columns != weight->q8_columns) return 0;
    float scale = weight->q8_scales[row];
    for (size_t col = 0; col < columns; col++) {
        output[col] = (float)weight->q8_data[row * columns + col] * scale;
    }
    return 1;
}

#if defined(BDNA_MODEL_HAS_X86_TARGET_INTRINSICS)
__attribute__((target("avx512f")))
static void f32_gemv_avx512(const float* matrix, const float* input,
                            float* output, size_t rows, size_t columns) {
    for (size_t row = 0; row < rows; row++) {
        const float* weight_row = matrix + row * columns;
        __m512 sums = _mm512_setzero_ps();
        size_t col = 0;
        for (; col + 16 <= columns; col += 16) {
            __m512 weights = _mm512_loadu_ps(weight_row + col);
            __m512 values = _mm512_loadu_ps(input + col);
            sums = _mm512_add_ps(sums, _mm512_mul_ps(weights, values));
        }
        float lanes[16];
        _mm512_storeu_ps(lanes, sums);
        float sum = 0.0f;
        for (size_t lane = 0; lane < 16; lane++) sum += lanes[lane];
        for (; col < columns; col++) {
            sum += weight_row[col] * input[col];
        }
        output[row] = sum;
    }
}

__attribute__((target("avx2")))
static void f32_gemv_avx2(const float* matrix, const float* input,
                          float* output, size_t rows, size_t columns) {
    for (size_t row = 0; row < rows; row++) {
        const float* weight_row = matrix + row * columns;
        __m256 sums = _mm256_setzero_ps();
        size_t col = 0;
        for (; col + 8 <= columns; col += 8) {
            __m256 weights = _mm256_loadu_ps(weight_row + col);
            __m256 values = _mm256_loadu_ps(input + col);
            sums = _mm256_add_ps(sums, _mm256_mul_ps(weights, values));
        }
        float lanes[8];
        _mm256_storeu_ps(lanes, sums);
        float sum = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3])) +
                    ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
        for (; col < columns; col++) {
            sum += weight_row[col] * input[col];
        }
        output[row] = sum;
    }
}

__attribute__((target("avx512f,avx512bw")))
static void q8_gemv_avx512(const bdna_weight_t* weight, const float* input,
                           float* output, size_t rows, size_t columns) {
    for (size_t row = 0; row < rows; row++) {
        const int8_t* quantized_row = weight->q8_data + row * columns;
        __m512 sums = _mm512_setzero_ps();
        size_t col = 0;
        for (; col + 16 <= columns; col += 16) {
            __m128i bytes;
            memcpy(&bytes, quantized_row + col, sizeof(bytes));
            __m512i integers = _mm512_cvtepi8_epi32(bytes);
            __m512 weights = _mm512_cvtepi32_ps(integers);
            __m512 values = _mm512_loadu_ps(input + col);
            sums = _mm512_add_ps(sums, _mm512_mul_ps(weights, values));
        }
        float lanes[16];
        _mm512_storeu_ps(lanes, sums);
        float sum = 0.0f;
        for (size_t lane = 0; lane < 16; lane++) sum += lanes[lane];
        for (; col < columns; col++) {
            sum += input[col] * (float)quantized_row[col];
        }
        output[row] = sum * weight->q8_scales[row];
    }
}

__attribute__((target("avx2")))
static void q8_gemv_avx2(const bdna_weight_t* weight, const float* input,
                         float* output, size_t rows, size_t columns) {
    for (size_t row = 0; row < rows; row++) {
        const int8_t* quantized_row = weight->q8_data + row * columns;
        __m256 sums = _mm256_setzero_ps();
        size_t col = 0;
        for (; col + 8 <= columns; col += 8) {
            int64_t packed;
            memcpy(&packed, quantized_row + col, sizeof(packed));
            __m128i bytes = _mm_cvtsi64_si128(packed);
            __m256i integers = _mm256_cvtepi8_epi32(bytes);
            __m256 weights = _mm256_cvtepi32_ps(integers);
            __m256 values = _mm256_loadu_ps(input + col);
            sums = _mm256_add_ps(sums, _mm256_mul_ps(weights, values));
        }
        float lanes[8];
        _mm256_storeu_ps(lanes, sums);
        float sum = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3])) +
                    ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
        for (; col < columns; col++) {
            sum += input[col] * (float)quantized_row[col];
        }
        output[row] = sum * weight->q8_scales[row];
    }
}

static int model_avx512f_available(void) {
    return __builtin_cpu_supports("avx512f");
}

static int model_avx512bw_available(void) {
    return __builtin_cpu_supports("avx512f") &&
           __builtin_cpu_supports("avx512bw");
}

static int model_avx2_available(void) {
    return __builtin_cpu_supports("avx2");
}
#endif

static int weight_gemv(const bdna_weight_t* weight, const float* input,
                       float* output, size_t rows, size_t columns) {
    if (!weight || !input || !output || weight->ndim != 2 ||
        rows != (size_t)weight->shape[0] ||
        columns != (size_t)weight->shape[1]) return 0;
    if (!weight->q8_data) {
        if (!weight->data || rows > INT_MAX || columns > INT_MAX) return 0;
#if defined(BDNA_MODEL_HAS_X86_TARGET_INTRINSICS)
        if (columns >= 32 && model_avx512f_available()) {
            f32_gemv_avx512(weight->data, input, output, rows, columns);
            return 1;
        }
        if (columns >= 16 && model_avx2_available()) {
            f32_gemv_avx2(weight->data, input, output, rows, columns);
            return 1;
        }
#endif
        gemv(weight->data, input, output, (int)rows, (int)columns);
        return 1;
    }
    if (!weight->q8_scales || weight->q8_rows != rows ||
        weight->q8_columns != columns) return 0;
#if defined(BDNA_MODEL_HAS_X86_TARGET_INTRINSICS)
    if (columns >= 32 && model_avx512bw_available()) {
        q8_gemv_avx512(weight, input, output, rows, columns);
        return 1;
    }
    if (columns >= 16 && model_avx2_available()) {
        q8_gemv_avx2(weight, input, output, rows, columns);
        return 1;
    }
#endif
    for (size_t row = 0; row < rows; row++) {
        float sum = 0.0f;
        const int8_t* quantized_row =
            weight->q8_data + row * columns;
        for (size_t col = 0; col < columns; col++) {
            sum += input[col] * (float)quantized_row[col];
        }
        output[row] = sum * weight->q8_scales[row];
    }
    return 1;
}

static void apply_rope(float* vector, int num_heads, int head_dim,
                       size_t position, float theta, int split_half) {
    for (int head = 0; head < num_heads; head++) {
        float* head_data = vector + (size_t)head * head_dim;
        int pair_count = head_dim / 2;
        for (int pair = 0; pair < pair_count; pair++) {
            int first = split_half ? pair : pair * 2;
            int second = split_half ? pair + pair_count : pair * 2 + 1;
            float angle = (float)position /
                          powf(theta, (float)(pair * 2) / (float)head_dim);
            float cos_angle = cosf(angle);
            float sin_angle = sinf(angle);
            float x = head_data[first];
            float y = head_data[second];
            head_data[first] = x * cos_angle - y * sin_angle;
            head_data[second] = x * sin_angle + y * cos_angle;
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
        memcpy(model->state.hidden, embd->data + (size_t)token_id * h,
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
            layer_norm(model->state.hidden, weight->data, bias->data,
                       model->state.normalized, h, model->config.rms_norm_eps);

            snprintf(name, sizeof(name), "blocks.%d.qkv.weight", layer);
            weight = weight_find(model, name);
            if (!weight) return NULL;
            gemv(weight->data, model->state.normalized, model->state.qkv, 3 * h, h);
            memcpy(model->state.q, model->state.qkv, (size_t)h * sizeof(float));
            memcpy(model->state.k, model->state.qkv + h, (size_t)h * sizeof(float));
            memcpy(model->state.v, model->state.qkv + 2 * h, (size_t)h * sizeof(float));
            apply_rope(model->state.q, 4, head_dim, position, model->config.rope_theta, 0);
            apply_rope(model->state.k, 4, head_dim, position, model->config.rope_theta, 0);
            size_t cache_offset = (size_t)layer * model->state.cache_capacity * h +
                                  position * h;
            memcpy(model->state.k_cache + cache_offset, model->state.k, (size_t)h * sizeof(float));
            memcpy(model->state.v_cache + cache_offset, model->state.v, (size_t)h * sizeof(float));

            float scale = 1.0f / sqrtf((float)head_dim);
            for (int head = 0; head < 4; head++) {
                const float* q_head = model->state.q + (size_t)head * head_dim;
                float* out_head = model->state.attn + (size_t)head * head_dim;
                float max_score = -INFINITY;
                for (size_t past = 0; past <= position; past++) {
                    const float* k_head = model->state.k_cache + cache_offset -
                        position * h + past * h + (size_t)head * head_dim;
                    float score = 0.0f;
                    for (int d = 0; d < head_dim; d++) score += q_head[d] * k_head[d];
                    score *= scale;
                    model->state.scores[past] = score;
                    if (score > max_score) max_score = score;
                }
                float sum = 0.0f;
                for (size_t past = 0; past <= position; past++) {
                    model->state.scores[past] = expf(model->state.scores[past] - max_score);
                    sum += model->state.scores[past];
                }
                for (int d = 0; d < head_dim; d++) out_head[d] = 0.0f;
                for (size_t past = 0; past <= position; past++) {
                    float probability = model->state.scores[past] / sum;
                    const float* v_head = model->state.v_cache + cache_offset -
                        position * h + past * h + (size_t)head * head_dim;
                    for (int d = 0; d < head_dim; d++) {
                        out_head[d] += probability * v_head[d];
                    }
                }
            }

            snprintf(name, sizeof(name), "blocks.%d.o.weight", layer);
            weight = weight_find(model, name);
            if (!weight) return NULL;
            gemv(weight->data, model->state.attn, model->state.normalized, h, h);
            for (int d = 0; d < h; d++) model->state.hidden[d] += model->state.normalized[d];

            snprintf(name, sizeof(name), "blocks.%d.ln2.weight", layer);
            weight = weight_find(model, name);
            snprintf(name, sizeof(name), "blocks.%d.ln2.bias", layer);
            bias = weight_find(model, name);
            if (!weight || !bias) return NULL;
            layer_norm(model->state.hidden, weight->data, bias->data,
                       model->state.normalized, h, model->config.rms_norm_eps);
            snprintf(name, sizeof(name), "blocks.%d.up.weight", layer);
            weight = weight_find(model, name);
            if (!weight) return NULL;
            gemv(weight->data, model->state.normalized, model->state.up, 512, h);
            for (int d = 0; d < 512; d++) {
                model->state.up[d] = 0.5f * model->state.up[d] *
                    (1.0f + erff(model->state.up[d] * 0.7071067811865475f));
            }
            snprintf(name, sizeof(name), "blocks.%d.down.weight", layer);
            weight = weight_find(model, name);
            if (!weight) return NULL;
            gemv(weight->data, model->state.up, model->state.normalized, h, 512);
            for (int d = 0; d < h; d++) model->state.hidden[d] += model->state.normalized[d];
        }

        bdna_weight_t* final_weight = weight_find(model, "lnf.weight");
        bdna_weight_t* final_bias = weight_find(model, "lnf.bias");
        if (!final_weight || !final_bias) return NULL;
        layer_norm(model->state.hidden, final_weight->data, final_bias->data,
                   model->state.normalized, h, model->config.rms_norm_eps);
        gemv(embd->data, model->state.normalized, model->state.logits, 256, h);
        model->state.logits_valid = 1;
        return model->state.logits;
    }
    if (!embd) return NULL;
    int h = model->config.hidden_size;
    if (!weight_copy_row(embd, (size_t)token_id, (size_t)h,
                         model->state.hidden)) return NULL;

    int kv_dim = model->config.num_key_value_heads * model->config.head_dim;
    int kv_dim_head = model->config.head_dim;
    int q_per_kv = model->config.num_attention_heads / model->config.num_key_value_heads;

    for (int layer = 0; layer < model->config.num_hidden_layers; layer++) {
        char name[128];
        bdna_weight_t* weight;
        snprintf(name, sizeof(name), "blk.%d.attn_norm.weight", layer);
        weight = weight_find(model, name);
        if (!weight) return NULL;
        rms_norm(model->state.hidden, weight->data,
                 model->state.normalized, h, model->config.rms_norm_eps);

        snprintf(name, sizeof(name), "blk.%d.attn_q.weight", layer);
        weight = weight_find(model, name);
        if (!weight) return NULL;
        if (!weight_gemv(weight, model->state.normalized, model->state.q, (size_t)h,
                         (size_t)h)) return NULL;
        apply_rope(model->state.q, model->config.num_attention_heads,
                   model->config.head_dim, position, model->config.rope_theta,
                   strcmp(model->config.architecture, "llama-hf-f32-v1") == 0);

        snprintf(name, sizeof(name), "blk.%d.attn_k.weight", layer);
        weight = weight_find(model, name);
        if (!weight) return NULL;
        if (!weight_gemv(weight, model->state.normalized, model->state.k,
                         (size_t)kv_dim, (size_t)h)) return NULL;
        apply_rope(model->state.k, model->config.num_key_value_heads,
                   model->config.head_dim, position, model->config.rope_theta,
                   strcmp(model->config.architecture, "llama-hf-f32-v1") == 0);

        snprintf(name, sizeof(name), "blk.%d.attn_v.weight", layer);
        weight = weight_find(model, name);
        if (!weight) return NULL;
        if (!weight_gemv(weight, model->state.normalized, model->state.v,
                         (size_t)kv_dim, (size_t)h)) return NULL;

        size_t kv_offset = (size_t)layer * model->state.cache_capacity * kv_dim +
                           position * kv_dim;
        memcpy(model->state.k_cache + kv_offset, model->state.k, (size_t)kv_dim * sizeof(float));
        memcpy(model->state.v_cache + kv_offset, model->state.v, (size_t)kv_dim * sizeof(float));

        memset(model->state.attn, 0, (size_t)h * sizeof(float));
        float scale = 1.0f / sqrtf((float)model->config.head_dim);
        for (int q_head = 0; q_head < model->config.num_attention_heads; q_head++) {
            int kv_head = q_head / q_per_kv;
            const float* q_data = model->state.q + (size_t)q_head * kv_dim_head;
            float* out_head = model->state.attn + (size_t)q_head * kv_dim_head;
            float max_score = -INFINITY;
            for (size_t past = 0; past <= position; past++) {
                const float* k_data = model->state.k_cache +
                    (size_t)layer * model->state.cache_capacity * kv_dim +
                    past * kv_dim + (size_t)kv_head * kv_dim_head;
                float score = 0.0f;
                for (int d = 0; d < kv_dim_head; d++) score += q_data[d] * k_data[d];
                score *= scale;
                model->state.scores[past] = score;
                if (score > max_score) max_score = score;
            }
            float sum = 0.0f;
            for (size_t past = 0; past <= position; past++) {
                model->state.scores[past] = expf(model->state.scores[past] - max_score);
                sum += model->state.scores[past];
            }
            for (int d = 0; d < kv_dim_head; d++) out_head[d] = 0.0f;
            for (size_t past = 0; past <= position; past++) {
                float prob = model->state.scores[past] / sum;
                const float* v_data = model->state.v_cache +
                    (size_t)layer * model->state.cache_capacity * kv_dim +
                    past * kv_dim + (size_t)kv_head * kv_dim_head;
                for (int d = 0; d < kv_dim_head; d++) out_head[d] += prob * v_data[d];
            }
        }

        snprintf(name, sizeof(name), "blk.%d.attn_o.weight", layer);
        weight = weight_find(model, name);
        if (!weight) return NULL;
        if (!weight_gemv(weight, model->state.attn, model->state.normalized,
                         (size_t)h, (size_t)h)) return NULL;
        for (int d = 0; d < h; d++) model->state.hidden[d] += model->state.normalized[d];

        snprintf(name, sizeof(name), "blk.%d.ffn_norm.weight", layer);
        weight = weight_find(model, name);
        if (!weight) return NULL;
        rms_norm(model->state.hidden, weight->data,
                 model->state.normalized, h, model->config.rms_norm_eps);

        snprintf(name, sizeof(name), "blk.%d.ffn_gate.weight", layer);
        weight = weight_find(model, name);
        if (!weight) return NULL;
        if (!weight_gemv(weight, model->state.normalized, model->state.gate,
                         (size_t)model->config.intermediate_size,
                         (size_t)h)) return NULL;
        snprintf(name, sizeof(name), "blk.%d.ffn_up.weight", layer);
        weight = weight_find(model, name);
        if (!weight) return NULL;
        if (!weight_gemv(weight, model->state.normalized, model->state.up,
                         (size_t)model->config.intermediate_size,
                         (size_t)h)) return NULL;
        for (int d = 0; d < model->config.intermediate_size; d++) {
            float x = model->state.gate[d];
            float silu = x / (1.0f + expf(-x));
            model->state.gate[d] = silu * model->state.up[d];
        }
        snprintf(name, sizeof(name), "blk.%d.ffn_down.weight", layer);
        weight = weight_find(model, name);
        if (!weight) return NULL;
        if (!weight_gemv(weight, model->state.gate, model->state.normalized,
                         (size_t)h,
                         (size_t)model->config.intermediate_size)) return NULL;
        for (int d = 0; d < h; d++) model->state.hidden[d] += model->state.normalized[d];
    }

    bdna_weight_t* final_norm = weight_find(model, "final_norm.weight");
    if (!final_norm) return NULL;
    rms_norm(model->state.hidden, final_norm->data,
             model->state.normalized, h, model->config.rms_norm_eps);
    bdna_weight_t* lm_head = weight_find(model, "lm_head.weight");
    if (!lm_head && model->config.tie_word_embeddings) lm_head = embd;
    if (!lm_head) return NULL;
    if (!weight_gemv(lm_head, model->state.normalized, model->state.logits,
                     (size_t)model->config.vocabulary_size,
                     (size_t)h)) return NULL;
    model->state.logits_valid = 1;
    return model->state.logits;
}

static int model_logits_finite(const bdna_model_t* model);

bdna_status_t bdna_model_prefill(bdna_model_t* model, const int* token_ids,
                                 size_t token_count) {
    if (!model || (!token_ids && token_count)) return BDNA_ERR_INVALID;
    if (token_count > model->state.cache_capacity - model->state.cache_length) return BDNA_ERR_SHAPE;
    for (size_t i = 0; i < token_count; i++) {
        if ((unsigned)token_ids[i] >= (unsigned)model->config.vocabulary_size) {
            return BDNA_ERR_INVALID;
        }
    }
    for (size_t i = 0; i < token_count; i++) {
        if (!logits_forward(model, token_ids[i], model->state.cache_length) ||
            !model_logits_finite(model)) {
            model->state.logits_valid = 0;
            return BDNA_ERR_CORRUPT;
        }
        model->state.cache_length++;
    }
    return BDNA_OK;
}

bdna_status_t bdna_model_decode(bdna_model_t* model, int input_token_id,
                                int* output_token_id) {
    if (!model || !output_token_id) return BDNA_ERR_INVALID;
    if ((unsigned)input_token_id >= (unsigned)model->config.vocabulary_size ||
        model->state.cache_length >= model->state.cache_capacity) return BDNA_ERR_INVALID;
    float* logits = logits_forward(model, input_token_id, model->state.cache_length);
    if (!logits || !model_logits_finite(model)) {
        model->state.logits_valid = 0;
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
    model->state.cache_length++;
    *output_token_id = best;
    return BDNA_OK;
}

static int model_logits_finite(const bdna_model_t* model) {
    if (!model || !model->state.logits_valid) return 0;
    for (int i = 0; i < model->config.vocabulary_size; i++) {
        if (!f32_is_finite(model->state.logits[i])) return 0;
    }
    return 1;
}

bdna_status_t bdna_model_get_logits(const bdna_model_t* model, float* output,
                                   size_t output_capacity) {
    if (!model || !output) return BDNA_ERR_INVALID;
    if (!model->state.logits_valid) return BDNA_ERR_INVALID;
    if (!model_logits_finite(model)) return BDNA_ERR_CORRUPT;
    if (output_capacity < (size_t)model->config.vocabulary_size) return BDNA_ERR_NOMEM;
    memcpy(output, model->state.logits,
           (size_t)model->config.vocabulary_size * sizeof(float));
    return BDNA_OK;
}

static void context_model_view(const bdna_context_t* context,
                               bdna_model_t* model_view) {
    *model_view = *context->model;
    model_view->state = context->state;
    model_view->config.context_length = (int)context->max_context_tokens;
}

static void context_model_commit(bdna_context_t* context,
                                const bdna_model_t* model_view) {
    context->state = model_view->state;
}

bdna_status_t bdna_context_reset(bdna_context_t* context) {
    if (!context) return BDNA_ERR_INVALID;
    if (!context_try_enter(context)) return BDNA_ERR_BUSY;
    context->state.cache_length = 0;
    context->state.logits_valid = 0;
    context->state.rng_state = context->initial_rng_state;
    context->finished = 0;
    context_leave(context);
    return BDNA_OK;
}

bdna_status_t bdna_context_prefill(bdna_context_t* context,
                                   const int* token_ids, size_t token_count) {
    if (!context || (!token_ids && token_count)) return BDNA_ERR_INVALID;
    if (!context_try_enter(context)) return BDNA_ERR_BUSY;
    if (context->finished) {
        context_leave(context);
        return BDNA_ERR_INVALID;
    }
    bdna_model_t model_view;
    context_model_view(context, &model_view);
    bdna_status_t status =
        bdna_model_prefill(&model_view, token_ids, token_count);
    context_model_commit(context, &model_view);
    context_leave(context);
    return status;
}

bdna_status_t bdna_context_get_logits(const bdna_context_t* context,
                                      float* output, size_t output_capacity) {
    if (!context || !output) return BDNA_ERR_INVALID;
    bdna_context_t* mutable_context = (bdna_context_t*)context;
    if (!context_try_enter(mutable_context)) return BDNA_ERR_BUSY;
    bdna_model_t model_view;
    context_model_view(context, &model_view);
    bdna_status_t status =
        bdna_model_get_logits(&model_view, output, output_capacity);
    context_leave(mutable_context);
    return status;
}

bdna_status_t bdna_context_get_memory_stats(
    const bdna_context_t* context, bdna_context_memory_stats_t* stats) {
    if (!context || !stats) return BDNA_ERR_INVALID;
    bdna_context_t* mutable_context = (bdna_context_t*)context;
    if (!context_try_enter(mutable_context)) return BDNA_ERR_BUSY;
    memset(stats, 0, sizeof(*stats));
    size_t total_bytes;
    if (!checked_size_add(sizeof(*context), context->state.cache_bytes,
                          &total_bytes) ||
        !checked_size_add(total_bytes, context->state.scratch_bytes,
                          &total_bytes)) {
        context_leave(mutable_context);
        return BDNA_ERR_NOMEM;
    }
    stats->kv_cache_bytes = context->state.cache_bytes;
    stats->scratch_bytes = context->state.scratch_bytes;
    stats->total_requested_bytes = total_bytes;
    stats->memory_limit_bytes = context->memory_limit_bytes;
    stats->max_context_tokens = context->max_context_tokens;
    stats->allocation_count = 1 + context->state.allocation_count;
    context_leave(mutable_context);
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
    if (generation->temperature == 0.0f) {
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
    bdna_candidate_t* candidates = model->state.candidates;
    if (!candidates) return BDNA_ERR_NOMEM;
    float max_logit = logits[0];
    for (int i = 0; i < vocab; i++) {
        if (!f32_is_finite(logits[i])) return BDNA_ERR_CORRUPT;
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
    if (limit == 0) return BDNA_ERR_INVALID;
    retained_sum = 0.0f;
    for (size_t i = 0; i < limit; i++) retained_sum += candidates[i].probability;
    unsigned int value = xorshift(&model->state.rng_state);
    float draw = ((value >> 8) / 16777216.0f) * retained_sum;
    float cumulative = 0.0f;
    int selected = candidates[limit - 1].id;
    for (size_t i = 0; i < limit; i++) {
        cumulative += candidates[i].probability;
        if (draw <= cumulative) { selected = candidates[i].id; break; }
    }
    *output_token_id = selected;
    return BDNA_OK;
}

bdna_status_t bdna_context_decode(bdna_context_t* context,
                                  int* output_token_id) {
    if (!context || !output_token_id) return BDNA_ERR_INVALID;
    if (!context_try_enter(context)) return BDNA_ERR_BUSY;
    if (context->finished || !context->state.logits_valid) {
        context_leave(context);
        return BDNA_ERR_INVALID;
    }

    bdna_model_t model_view;
    context_model_view(context, &model_view);
    bdna_generation_config_t generation = {0};
    generation.temperature = context->enable_sampling ? 1.0f : 0.0f;
    generation.top_p = 1.0f;
    int next_token;
    bdna_status_t status = sample_logits(
        &model_view, model_view.state.logits, &generation, &next_token);
    if (status != BDNA_OK) {
        context_model_commit(context, &model_view);
        context_leave(context);
        return status;
    }

    int finished = model_view.config.eos_token_id >= 0 &&
                   next_token == model_view.config.eos_token_id;
    if (finished || model_view.state.cache_length >=
                        context->max_context_tokens) {
        model_view.state.logits_valid = 0;
        finished = 1;
    } else if (!logits_forward(&model_view, next_token,
                               model_view.state.cache_length) ||
               !model_logits_finite(&model_view)) {
        model_view.state.logits_valid = 0;
        context_model_commit(context, &model_view);
        context_leave(context);
        return BDNA_ERR_CORRUPT;
    } else {
        model_view.state.cache_length++;
    }
    context_model_commit(context, &model_view);
    context->finished = finished;
    *output_token_id = next_token;
    context_leave(context);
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
    model->state.rng_state = generation->seed ? generation->seed : 1;

    if (prompt_count > 0) {
        if (!prompt_ids) return BDNA_ERR_INVALID;
        bdna_status_t status = bdna_model_prefill(model, prompt_ids, prompt_count);
        if (status != BDNA_OK) return status;
    } else if (!model->state.logits_valid) {
        int start_token = model->config.bos_token_id;
        if (start_token < 0) start_token = 0;
        if ((unsigned)start_token >= (unsigned)model->config.vocabulary_size ||
            model->state.cache_length >= model->state.cache_capacity) return BDNA_ERR_INVALID;
        if (!logits_forward(model, start_token, model->state.cache_length)) return BDNA_ERR_CORRUPT;
        model->state.cache_length++;
    }

    for (int step = 0; step < generation->max_new_tokens; step++) {
        if (*output_count >= output_capacity) return BDNA_ERR_NOMEM;
        if (!model->state.logits_valid) return BDNA_ERR_INVALID;
        int next;
        bdna_status_t sample_status =
            sample_logits(model, model->state.logits, generation, &next);
        if (sample_status != BDNA_OK) return sample_status;
        output_ids[*output_count] = next;
        (*output_count)++;
        if (model->config.eos_token_id >= 0 &&
            next == model->config.eos_token_id) break;
        if (step + 1 < generation->max_new_tokens) {
            if (model->state.cache_length >= model->state.cache_capacity) break;
            if (!logits_forward(model, next, model->state.cache_length) ||
                !model_logits_finite(model)) {
                model->state.logits_valid = 0;
                return BDNA_ERR_CORRUPT;
            }
            model->state.cache_length++;
        }
    }
    return BDNA_OK;
}
