#include "bdna_model.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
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

typedef struct {
    bdna_context_t* context;
    int prompt[2];
    size_t prompt_count;
    int outputs[8];
    int ok;
} context_worker_t;

static void* context_worker(void* argument) {
    context_worker_t* worker = (context_worker_t*)argument;
    worker->ok = 1;
    for (size_t i = 0; i < 8; i++) {
        if (bdna_context_reset(worker->context) != BDNA_OK ||
            bdna_context_prefill(worker->context, worker->prompt,
                                 worker->prompt_count) != BDNA_OK ||
            bdna_context_decode(worker->context, &worker->outputs[i]) !=
                BDNA_OK) {
            worker->ok = 0;
            break;
        }
    }
    return NULL;
}

static int context_cycle(bdna_context_t* context, const int* prompt,
                         size_t prompt_count, int* output) {
    return bdna_context_reset(context) == BDNA_OK &&
           bdna_context_prefill(context, prompt, prompt_count) == BDNA_OK &&
           bdna_context_decode(context, output) == BDNA_OK;
}

static int run_context_parallel_test(bdna_model_t* model) {
    bdna_context_config_t config;
    if (bdna_context_config_init(&config) != BDNA_OK) return 0;
    config.max_context_tokens = 4;
    bdna_context_t* contexts[2] = {NULL, NULL};
    if (bdna_context_create(model, &config, &contexts[0]) != BDNA_OK ||
        bdna_context_create(model, &config, &contexts[1]) != BDNA_OK) {
        if (contexts[0]) bdna_context_destroy(contexts[0]);
        if (contexts[1]) bdna_context_destroy(contexts[1]);
        return 0;
    }

    context_worker_t workers[2] = {
        {.context = contexts[0], .prompt = {1, 3}, .prompt_count = 2},
        {.context = contexts[1], .prompt = {3, 0}, .prompt_count = 1}
    };
    pthread_t threads[2];
    int started[2] = {0, 0};
    for (size_t i = 0; i < 2; i++) {
        if (pthread_create(&threads[i], NULL, context_worker, &workers[i]) != 0) {
            for (size_t j = 0; j < i; j++) {
                if (started[j]) pthread_join(threads[j], NULL);
            }
            bdna_context_destroy(contexts[0]);
            bdna_context_destroy(contexts[1]);
            return 0;
        }
        started[i] = 1;
    }

    int ok = 1;
    for (size_t i = 0; i < 2; i++) {
        if (pthread_join(threads[i], NULL) != 0) ok = 0;
        if (!workers[i].ok) ok = 0;
    }

    bdna_context_t* references[2] = {NULL, NULL};
    if (ok &&
        (bdna_context_create(model, &config, &references[0]) != BDNA_OK ||
         bdna_context_create(model, &config, &references[1]) != BDNA_OK)) {
        ok = 0;
    }
    for (size_t i = 0; i < 2 && ok; i++) {
        for (size_t step = 0; step < 8; step++) {
            int expected = -1;
            if (!context_cycle(references[i], workers[i].prompt,
                               workers[i].prompt_count, &expected) ||
                expected != workers[i].outputs[step]) {
                ok = 0;
                break;
            }
        }
    }
    for (size_t i = 0; i < 2; i++) {
        if (references[i]) bdna_context_destroy(references[i]);
        bdna_context_destroy(contexts[i]);
    }
    return ok;
}

static int run_context_api_tests(bdna_model_t* model,
                                 const bdna_model_config_t* model_config) {
    if (!run_context_parallel_test(model)) return 0;

    bdna_model_memory_stats_t shared_stats;
    if (bdna_model_get_shared_memory_stats(model, &shared_stats) != BDNA_OK ||
        shared_stats.kv_cache_bytes != 0 || shared_stats.scratch_bytes != 0) {
        return 0;
    }

    bdna_context_config_t config;
    if (bdna_context_config_init(&config) != BDNA_OK) return 0;
    config.max_context_tokens = 4;
    bdna_context_t* a = NULL;
    bdna_context_t* b = NULL;
    bdna_context_t* ref_a = NULL;
    bdna_context_t* ref_b = NULL;
    bdna_context_t* sampled_a = NULL;
    bdna_context_t* sampled_b = NULL;
    bdna_context_t* sampled_ref_a = NULL;
    bdna_context_t* sampled_ref_b = NULL;
    int ok = 0;
    int prompt_a[] = {1, 3};
    int prompt_b[] = {3};
    float logits_a[4];
    float logits_b[4];
    float logits_ref[4];

    bdna_context_config_t invalid = config;
    invalid.max_context_tokens = (size_t)model_config->context_length + 1;
    bdna_context_t* failed_context = (bdna_context_t*)(uintptr_t)1;
    if (bdna_context_create(model, &invalid, &failed_context) !=
            BDNA_ERR_INVALID ||
        failed_context != NULL) {
        goto cleanup;
    }
    invalid = config;
    invalid.memory_limit_bytes = 1;
    failed_context = (bdna_context_t*)(uintptr_t)1;
    if (bdna_context_create(model, &invalid, &failed_context) !=
            BDNA_ERR_NOMEM ||
        failed_context != NULL) {
        goto cleanup;
    }

    if (bdna_context_create(model, &config, &a) != BDNA_OK ||
        bdna_context_create(model, &config, &b) != BDNA_OK ||
        bdna_context_create(model, &config, &ref_a) != BDNA_OK ||
        bdna_context_create(model, &config, &ref_b) != BDNA_OK) {
        goto cleanup;
    }
    bdna_context_memory_stats_t context_stats;
    if (bdna_context_get_memory_stats(a, &context_stats) != BDNA_OK ||
        context_stats.max_context_tokens != config.max_context_tokens ||
        context_stats.kv_cache_bytes == 0 ||
        context_stats.scratch_bytes == 0 ||
        context_stats.total_requested_bytes >
            context_stats.memory_limit_bytes ||
        context_stats.allocation_count < 2) {
        goto cleanup;
    }
    if (bdna_context_prefill(a, prompt_a, 2) != BDNA_OK ||
        bdna_context_prefill(b, prompt_b, 1) != BDNA_OK ||
        bdna_context_prefill(ref_a, prompt_a, 2) != BDNA_OK ||
        bdna_context_prefill(ref_b, prompt_b, 1) != BDNA_OK ||
        bdna_context_get_logits(a, logits_a, 4) != BDNA_OK ||
        bdna_context_get_logits(ref_a, logits_ref, 4) != BDNA_OK ||
        memcmp(logits_a, logits_ref, sizeof(logits_a)) != 0 ||
        bdna_context_get_logits(b, logits_b, 4) != BDNA_OK ||
        bdna_context_get_logits(ref_b, logits_ref, 4) != BDNA_OK ||
        memcmp(logits_b, logits_ref, sizeof(logits_b)) != 0) {
        goto cleanup;
    }
    int token_a;
    int token_b;
    int reference_token;
    if (bdna_context_decode(a, &token_a) != BDNA_OK ||
        bdna_context_decode(ref_a, &reference_token) != BDNA_OK ||
        token_a != reference_token ||
        bdna_context_decode(b, &token_b) != BDNA_OK ||
        bdna_context_decode(ref_b, &reference_token) != BDNA_OK ||
        token_b != reference_token ||
        bdna_context_reset(a) != BDNA_OK ||
        bdna_context_get_logits(b, logits_b, 4) !=
            bdna_context_get_logits(ref_b, logits_ref, 4)) {
        goto cleanup;
    }
    if (bdna_context_get_logits(b, logits_b, 4) == BDNA_OK &&
        memcmp(logits_b, logits_ref, sizeof(logits_b)) != 0) {
        goto cleanup;
    }
    if (bdna_context_destroy(a) != BDNA_OK) goto cleanup;
    a = NULL;
    if (bdna_context_reset(b) != BDNA_OK ||
        bdna_context_reset(ref_b) != BDNA_OK ||
        bdna_context_prefill(b, prompt_b, 1) != BDNA_OK ||
        bdna_context_prefill(ref_b, prompt_b, 1) != BDNA_OK ||
        bdna_context_decode(b, &token_b) != BDNA_OK ||
        bdna_context_decode(ref_b, &reference_token) != BDNA_OK ||
        token_b != reference_token) {
        goto cleanup;
    }

    config.enable_sampling = 1;
    config.random_seed = 123;
    if (bdna_context_create(model, &config, &sampled_a) != BDNA_OK ||
        bdna_context_create(model, &config, &sampled_ref_a) != BDNA_OK) {
        goto cleanup;
    }
    config.random_seed = 456;
    if (bdna_context_create(model, &config, &sampled_b) != BDNA_OK ||
        bdna_context_create(model, &config, &sampled_ref_b) != BDNA_OK) {
        goto cleanup;
    }
    if (bdna_context_prefill(sampled_a, prompt_a, 2) != BDNA_OK ||
        bdna_context_prefill(sampled_b, prompt_a, 2) != BDNA_OK ||
        bdna_context_prefill(sampled_ref_a, prompt_a, 2) != BDNA_OK ||
        bdna_context_prefill(sampled_ref_b, prompt_a, 2) != BDNA_OK ||
        bdna_context_decode(sampled_a, &token_a) != BDNA_OK ||
        bdna_context_decode(sampled_ref_a, &reference_token) != BDNA_OK ||
        token_a != reference_token ||
        bdna_context_decode(sampled_b, &token_b) != BDNA_OK ||
        bdna_context_decode(sampled_ref_b, &reference_token) != BDNA_OK ||
        token_b != reference_token ||
        bdna_context_reset(sampled_a) != BDNA_OK ||
        bdna_context_prefill(sampled_a, prompt_a, 2) != BDNA_OK ||
        bdna_context_decode(sampled_a, &token_a) != BDNA_OK ||
        token_a != reference_token) {
        goto cleanup;
    }
    ok = 1;

cleanup:
    if (a) bdna_context_destroy(a);
    if (b) bdna_context_destroy(b);
    if (ref_a) bdna_context_destroy(ref_a);
    if (ref_b) bdna_context_destroy(ref_b);
    if (sampled_a) bdna_context_destroy(sampled_a);
    if (sampled_b) bdna_context_destroy(sampled_b);
    if (sampled_ref_a) bdna_context_destroy(sampled_ref_a);
    if (sampled_ref_b) bdna_context_destroy(sampled_ref_b);
    return ok;
}

static int run_context_lifetime_test(bdna_model_t** model_ptr,
                                     const bdna_model_config_t* model_config) {
    bdna_context_config_t config;
    if (bdna_context_config_init(&config) != BDNA_OK) return 0;
    config.max_context_tokens = 4;
    bdna_context_t* a = NULL;
    bdna_context_t* b = NULL;
    int prompt[] = {1, 3};
    if (bdna_context_create(*model_ptr, &config, &a) != BDNA_OK ||
        bdna_context_create(*model_ptr, &config, &b) != BDNA_OK ||
        bdna_context_prefill(a, prompt, 2) != BDNA_OK ||
        bdna_context_prefill(b, prompt, 2) != BDNA_OK) {
        if (a) bdna_context_destroy(a);
        if (b) bdna_context_destroy(b);
        return 0;
    }

    bdna_model_destroy(*model_ptr);
    *model_ptr = NULL;
    int output_a;
    int output_b;
    int ok = bdna_context_decode(a, &output_a) == BDNA_OK &&
             bdna_context_decode(b, &output_b) == BDNA_OK &&
             output_a == output_b &&
             bdna_context_destroy(a) == BDNA_OK;
    if (ok) {
        ok = bdna_context_reset(b) == BDNA_OK &&
             bdna_context_prefill(b, prompt, 2) == BDNA_OK &&
             bdna_context_decode(b, &output_b) == BDNA_OK &&
             bdna_context_destroy(b) == BDNA_OK;
    } else {
        bdna_context_destroy(b);
    }
    (void)model_config;
    return ok;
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

    if (!run_context_api_tests(model, &config)) {
        fprintf(stderr, "Independent context isolation or concurrency test failed\n");
        bdna_model_tokenizer_destroy(tokenizer);
        bdna_model_destroy(model);
        return 14;
    }

    if (bdna_model_reset(model) != BDNA_OK ||
        bdna_model_prefill(model, ids, count) != BDNA_OK) {
        bdna_model_tokenizer_destroy(tokenizer);
        if (!run_context_lifetime_test(&model, &config)) {
            fprintf(stderr, "Model/context lifetime test failed\n");
            if (model) bdna_model_destroy(model);
            return 15;
        }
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
