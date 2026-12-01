#include "bdna_model.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void write_weight(FILE* f, const char* name, const int64_t* dims,
                         int ndim, float value) {
    uint32_t name_size = (uint32_t)strlen(name);
    uint32_t dimension_count = (uint32_t)ndim;
    uint32_t dtype = BDNA_F32;
    size_t count = 1;
    for (int i = 0; i < ndim; i++) count *= (size_t)dims[i];
    uint64_t data_size = (uint64_t)count * sizeof(float);
    fwrite(&name_size, sizeof(name_size), 1, f);
    fwrite(name, 1, name_size, f);
    fwrite(&dimension_count, sizeof(dimension_count), 1, f);
    fwrite(&dtype, sizeof(dtype), 1, f);
    fwrite(&data_size, sizeof(data_size), 1, f);
    for (int i = 0; i < ndim; i++) fwrite(&dims[i], sizeof(dims[i]), 1, f);
    for (size_t i = 0; i < count; i++) fwrite(&value, sizeof(value), 1, f);
}

static void write_identity_weight(FILE* f, const char* name, int rows, int cols) {
    int64_t dims[2] = {rows, cols};
    uint32_t name_size = (uint32_t)strlen(name);
    uint32_t ndim = 2;
    uint32_t dtype = BDNA_F32;
    uint64_t data_size = (uint64_t)(rows * cols) * sizeof(float);
    fwrite(&name_size, sizeof(name_size), 1, f);
    fwrite(name, 1, name_size, f);
    fwrite(&ndim, sizeof(ndim), 1, f);
    fwrite(&dtype, sizeof(dtype), 1, f);
    fwrite(&data_size, sizeof(data_size), 1, f);
    fwrite(dims, sizeof(int64_t), 2, f);
    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < cols; c++) {
            float value = r == c ? 0.01f : 0.0f;
            fwrite(&value, sizeof(value), 1, f);
        }
    }
}

int main(void) {
    const char* config_path = "/tmp/bdna_model_config.txt";
    const char* weights_path = "/tmp/bdna_tiny.bdm";
    const char* vocab_path = "/tmp/bdna_vocab.txt";

    FILE* f = fopen(config_path, "w");
    if (!f) return 1;
    fprintf(f,
        "architecture=bdna-tiny-decoder\n"
        "weight_format=BDM1\n"
        "vocabulary_size=4\n"
        "hidden_size=4\n"
        "intermediate_size=8\n"
        "num_hidden_layers=1\n"
        "num_attention_heads=1\n"
        "num_key_value_heads=1\n"
        "head_dim=4\n"
        "context_length=16\n"
        "bos_token_id=0\n"
        "eos_token_id=2\n"
        "pad_token_id=0\n"
        "rms_norm_eps=0.00001\n"
        "rope_theta=10000\n");
    fclose(f);

    f = fopen(vocab_path, "w");
    if (!f) return 1;
    fprintf(f, "0\t<unk>\n1\thello\n2\t<eos>\n3\t!\n");
    fclose(f);

    f = fopen(weights_path, "wb");
    if (!f) return 1;
    fwrite("BDM1", 1, 4, f);
    uint32_t version = 1;
    fwrite(&version, sizeof(version), 1, f);
    uint32_t tensor_count = 12;
    fwrite(&tensor_count, sizeof(tensor_count), 1, f);

    int64_t d4[1] = {4};
    write_identity_weight(f, "token_embd.weight", 4, 4);
    write_weight(f, "blk.0.attn_norm.weight", d4, 1, 1.0f);
    write_weight(f, "blk.0.ffn_norm.weight", d4, 1, 1.0f);
    write_identity_weight(f, "blk.0.attn_q.weight", 4, 4);
    write_identity_weight(f, "blk.0.attn_k.weight", 4, 4);
    write_identity_weight(f, "blk.0.attn_v.weight", 4, 4);
    write_identity_weight(f, "blk.0.attn_o.weight", 4, 4);
    write_identity_weight(f, "blk.0.ffn_gate.weight", 8, 4);
    write_identity_weight(f, "blk.0.ffn_up.weight", 8, 4);
    write_identity_weight(f, "blk.0.ffn_down.weight", 4, 8);
    write_weight(f, "final_norm.weight", d4, 1, 1.0f);
    write_identity_weight(f, "lm_head.weight", 4, 4);

    fclose(f);

    bdna_model_config_t config;
    bdna_status_t config_status = bdna_model_config_load(config_path, &config);
    if (config_status != BDNA_OK) {
        fprintf(stderr, "config status=%d arch=%s vocab=%d hidden=%d\n",
                config_status, config.architecture, config.vocabulary_size,
                config.hidden_size);
        return 2;
    }
    bdna_model_t* model = bdna_native_model_load(weights_path, &config);
    if (!model) return 3;
    bdna_model_tokenizer_t* tokenizer = bdna_model_tokenizer_load(vocab_path);
    if (!tokenizer) { bdna_model_destroy(model); return 4; }

    int ids[16];
    size_t count = 0;
    if (bdna_model_tokenizer_encode(tokenizer, "hello!", ids, 16, &count) != BDNA_OK ||
        count != 2 || ids[0] != 1 || ids[1] != 3) {
        bdna_model_tokenizer_destroy(tokenizer);
        bdna_model_destroy(model);
        return 5;
    }

    char* text = NULL;
    if (bdna_model_tokenizer_decode(tokenizer, ids, count, &text) != BDNA_OK ||
        strcmp(text, "hello!") != 0) {
        free(text);
        bdna_model_tokenizer_destroy(tokenizer);
        bdna_model_destroy(model);
        return 6;
    }
    free(text);

    if (bdna_model_reset(model) != BDNA_OK ||
        bdna_model_prefill(model, ids, count) != BDNA_OK) {
        bdna_model_tokenizer_destroy(tokenizer);
        bdna_model_destroy(model);
        return 7;
    }
    int next = -1;
    if (bdna_model_decode(model, ids[count - 1], &next) != BDNA_OK ||
        next < 0 || next >= config.vocabulary_size) {
        bdna_model_tokenizer_destroy(tokenizer);
        bdna_model_destroy(model);
        return 8;
    }

    if (bdna_model_reset(model) != BDNA_OK) {
        bdna_model_tokenizer_destroy(tokenizer);
        bdna_model_destroy(model);
        return 9;
    }
    bdna_generation_config_t generation = {0};
    generation.temperature = 0.0f;
    generation.top_k = 0;
    generation.top_p = 1.0f;
    generation.max_new_tokens = 4;
    generation.seed = 42;
    int generated[4];
    size_t generated_count = 0;
    if (bdna_model_generate(model, tokenizer, ids, count, &generation,
                            generated, 4, &generated_count) != BDNA_OK ||
        generated_count == 0) {
        bdna_model_tokenizer_destroy(tokenizer);
        bdna_model_destroy(model);
        return 10;
    }

    bdna_generation_config_t sampled = {0};
    sampled.temperature = 0.8f;
    sampled.top_k = 3;
    sampled.top_p = 0.9f;
    sampled.max_new_tokens = 4;
    sampled.seed = 1234;
    int sampled_first[4];
    int sampled_second[4];
    size_t sampled_first_count = 0;
    size_t sampled_second_count = 0;
    if (bdna_model_reset(model) != BDNA_OK ||
        bdna_model_generate(model, tokenizer, ids, count, &sampled,
                            sampled_first, 4, &sampled_first_count) != BDNA_OK ||
        bdna_model_reset(model) != BDNA_OK ||
        bdna_model_generate(model, tokenizer, ids, count, &sampled,
                            sampled_second, 4, &sampled_second_count) != BDNA_OK ||
        sampled_first_count != sampled_second_count ||
        memcmp(sampled_first, sampled_second,
               sampled_first_count * sizeof(int)) != 0) {
        bdna_model_tokenizer_destroy(tokenizer);
        bdna_model_destroy(model);
        return 11;
    }

    uint32_t infinity_bits = UINT32_C(0x7f800000);
    memcpy(&sampled.temperature, &infinity_bits, sizeof(infinity_bits));
    if (bdna_model_reset(model) != BDNA_OK ||
        bdna_model_generate(model, tokenizer, ids, count, &sampled,
                            sampled_second, 4, &sampled_second_count) !=
            BDNA_ERR_INVALID ||
        sampled_second_count != 0) {
        bdna_model_tokenizer_destroy(tokenizer);
        bdna_model_destroy(model);
        return 12;
    }

    sampled.temperature = 0.8f;
    sampled.top_p = 1.1f;
    if (bdna_model_reset(model) != BDNA_OK ||
        bdna_model_generate(model, tokenizer, ids, count, &sampled,
                            sampled_second, 4, &sampled_second_count) !=
            BDNA_ERR_INVALID ||
        sampled_second_count != 0) {
        bdna_model_tokenizer_destroy(tokenizer);
        bdna_model_destroy(model);
        return 13;
    }

    bdna_model_tokenizer_destroy(tokenizer);
    bdna_model_destroy(model);
    unlink(config_path);
    unlink(weights_path);
    unlink(vocab_path);
    puts("Native model lifecycle, tokenizer, KV decode, and generation tests PASSED");
    return 0;
}
