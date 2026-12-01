#define _POSIX_C_SOURCE 200809L
#include "bdna_model.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>

#define WARMUPS 5
#define RUNS 10

static int finite_f32(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return (bits & UINT32_C(0x7f800000)) != UINT32_C(0x7f800000);
}

static int greedy_token(const float* logits) {
    if (!finite_f32(logits[0])) return -1;
    int token = 0;
    for (int i = 1; i < 256; i++) {
        if (!finite_f32(logits[i])) return -1;
        if (logits[i] > logits[token]) token = i;
    }
    return token;
}

static double now_seconds(void) {
    struct timespec time;
    if (clock_gettime(CLOCK_MONOTONIC, &time) != 0) return 0.0;
    return (double)time.tv_sec + (double)time.tv_nsec / 1e9;
}

static double cpu_seconds(void) {
    clock_t ticks = clock();
    return ticks == (clock_t)-1 ? -1.0 : (double)ticks / CLOCKS_PER_SEC;
}

static void write_json_samples(FILE* file, const char* name,
                               const double* samples, size_t count,
                               int trailing_comma) {
    fprintf(file, "  \"%s\": [", name);
    for (size_t i = 0; i < count; i++) {
        fprintf(file, "%s%.9f", i ? ", " : "", samples[i]);
    }
    fprintf(file, "]%s\n", trailing_comma ? "," : "");
}

static double report(const char* label, double* measurements, size_t count) {
    if (count == 0 || count > SIZE_MAX / sizeof(double)) return -1.0;
    double* ordered = (double*)malloc(count * sizeof(double));
    if (!ordered) {
        fprintf(stderr, "Unable to allocate benchmark statistics buffer\n");
        return -1.0;
    }
    double sum = 0.0;
    for (size_t i = 0; i < count; i++) {
        ordered[i] = measurements[i];
        sum += measurements[i];
    }
    for (size_t i = 0; i < count; i++) {
        for (size_t j = i + 1; j < count; j++) {
            if (ordered[i] > ordered[j]) {
                double temporary = ordered[i];
                ordered[i] = ordered[j];
                ordered[j] = temporary;
            }
        }
    }
    double mean = sum / (double)count;
    double variance = 0.0;
    for (size_t i = 0; i < count; i++) {
        double delta = measurements[i] - mean;
        variance += delta * delta;
    }
    double median = count % 2
        ? ordered[count / 2]
        : (ordered[count / 2 - 1] + ordered[count / 2]) / 2.0;
    printf("%s median=%.6f s mean=%.6f s stddev=%.6f s\n",
           label, median, mean, sqrt(variance / (double)count));
    free(ordered);
    return median;
}

static bdna_model_t* load_model(const char* path,
                                const bdna_model_config_t* config) {
    bdna_model_t* model = NULL;
    char error_message[192];
    bdna_status_t status = bdna_native_model_load_safetensors_ex(
        path, config, &model, error_message, sizeof(error_message));
    if (status != BDNA_OK || !model) {
        fprintf(stderr, "Model load failed (%s): %s\n",
                bdna_strerror(status), error_message);
        return NULL;
    }
    return model;
}

int main(int argc, char** argv) {
    if (argc < 2 || argc > 5) {
        fprintf(stderr, "Usage: %s WEIGHTS [PROMPT] [DECODE_STEPS] [JSON_OUTPUT]\n",
                argv[0]);
        return 2;
    }
    const char* prompt = argc >= 3 ? argv[2] : "Once upon a time";
    int decode_steps = argc >= 4 ? atoi(argv[3]) : 32;
    const char* json_output = argc >= 5 ? argv[4] : NULL;
    if (decode_steps <= 0 || decode_steps > 255) {
        fprintf(stderr, "Decode step count must be between 1 and 255\n");
        return 2;
    }

    bdna_model_config_t config;
    if (bdna_model_config_tinystories_byte_gpt(&config) != BDNA_OK) return 3;
    double benchmark_cpu_start = cpu_seconds();
    for (int i = 0; i < WARMUPS; i++) {
        bdna_model_t* warmup = load_model(argv[1], &config);
        if (!warmup) {
            return 4;
        }
        bdna_model_destroy(warmup);
    }
    double model_load[RUNS];
    double model_load_cpu[RUNS];
    bdna_model_t* model = NULL;
    for (size_t run = 0; run < RUNS; run++) {
        double start = now_seconds();
        double cpu_start = cpu_seconds();
        bdna_model_t* loaded = load_model(argv[1], &config);
        model_load[run] = now_seconds() - start;
        model_load_cpu[run] = cpu_seconds() - cpu_start;
        if (!loaded) {
            return 5;
        }
        if (run + 1 == RUNS) model = loaded;
        else bdna_model_destroy(loaded);
    }
    double start = now_seconds();
    bdna_model_tokenizer_t* tokenizer = bdna_model_tokenizer_byte_level_create();
    double tokenizer_seconds = now_seconds() - start;
    if (!tokenizer) {
        bdna_model_destroy(model);
        return 5;
    }

    int prompt_ids[256];
    size_t prompt_count = 0;
    if (bdna_model_tokenizer_encode(tokenizer, prompt, prompt_ids, 256,
                                   &prompt_count) != BDNA_OK ||
        prompt_count == 0 || prompt_count + (size_t)decode_steps > 256) {
        fprintf(stderr, "Prompt and requested decode exceed the model context\n");
        bdna_model_tokenizer_destroy(tokenizer);
        bdna_model_destroy(model);
        return 6;
    }
    if (report("model load (warm file cache)", model_load, RUNS) <= 0.0) return 7;
    printf("tokenizer_init=%.6f s\n", tokenizer_seconds);
    printf("model=tiny-stories-1m precision=F32 threads=1 "
           "prompt_bytes=%zu context=256 decode_steps=%d memory_budget=%llu MiB\n",
           prompt_count, decode_steps,
           (unsigned long long)(config.memory_limit_bytes / (1024U * 1024U)));

    for (int i = 0; i < WARMUPS; i++) {
        if (bdna_model_reset(model) != BDNA_OK ||
            bdna_model_prefill(model, prompt_ids, prompt_count) != BDNA_OK) return 7;
    }
    double prefill[RUNS];
    double prefill_cpu[RUNS];
    for (size_t run = 0; run < RUNS; run++) {
        if (bdna_model_reset(model) != BDNA_OK) return 9;
        start = now_seconds();
        double cpu_start = cpu_seconds();
        if (bdna_model_prefill(model, prompt_ids, prompt_count) != BDNA_OK) return 10;
        prefill[run] = now_seconds() - start;
        prefill_cpu[run] = cpu_seconds() - cpu_start;
    }
    double prefill_median = report("prefill", prefill, RUNS);
    if (prefill_median <= 0.0) return 8;
    printf("prefill_tokens_per_second=%.2f\n",
           (double)prompt_count / prefill_median);

    double first_token_latency[RUNS];
    double first_token_cpu[RUNS];
    for (size_t run = 0; run < RUNS; run++) {
        if (bdna_model_reset(model) != BDNA_OK) return 11;
        start = now_seconds();
        double cpu_start = cpu_seconds();
        if (bdna_model_prefill(model, prompt_ids, prompt_count) != BDNA_OK) return 12;
        float logits[256];
        if (bdna_model_get_logits(model, logits, 256) != BDNA_OK ||
            greedy_token(logits) < 0) return 13;
        first_token_latency[run] = now_seconds() - start;
        first_token_cpu[run] = cpu_seconds() - cpu_start;
    }
    if (report("prompt-to-first-token", first_token_latency, RUNS) <= 0.0) return 14;

    double decode[RUNS * 255];
    double decode_cpu[RUNS * 255];
    size_t decode_count = 0;
    for (int i = 0; i < WARMUPS; i++) {
        if (bdna_model_reset(model) != BDNA_OK ||
            bdna_model_prefill(model, prompt_ids, prompt_count) != BDNA_OK) return 15;
        float warmup_logits[256];
        int warmup_token;
        if (bdna_model_get_logits(model, warmup_logits, 256) != BDNA_OK ||
            (warmup_token = greedy_token(warmup_logits)) < 0 ||
            bdna_model_decode(model, warmup_token, &warmup_token) != BDNA_OK) return 16;
    }

    for (size_t run = 0; run < RUNS; run++) {
        if (bdna_model_reset(model) != BDNA_OK ||
            bdna_model_prefill(model, prompt_ids, prompt_count) != BDNA_OK) return 17;
        float logits[256];
        if (bdna_model_get_logits(model, logits, 256) != BDNA_OK) return 18;
        int token = greedy_token(logits);
        if (token < 0) return 19;
        for (int step = 0; step < decode_steps; step++) {
            int predicted;
            double begin = now_seconds();
            double cpu_begin = cpu_seconds();
            if (bdna_model_decode(model, token, &predicted) != BDNA_OK) return 20;
            decode[decode_count++] = now_seconds() - begin;
            decode_cpu[decode_count - 1] = cpu_seconds() - cpu_begin;
            token = predicted;
        }
    }
    double generation[RUNS];
    double generation_cpu[RUNS];
    for (int i = 0; i < WARMUPS; i++) {
        if (bdna_model_reset(model) != BDNA_OK ||
            bdna_model_prefill(model, prompt_ids, prompt_count) != BDNA_OK) return 24;
        float logits[256];
        int token;
        if (bdna_model_get_logits(model, logits, 256) != BDNA_OK ||
            (token = greedy_token(logits)) < 0) return 25;
        for (int step = 0; step < decode_steps; step++) {
            int predicted;
            if (bdna_model_decode(model, token, &predicted) != BDNA_OK) return 26;
            token = predicted;
        }
    }
    for (size_t run = 0; run < RUNS; run++) {
        if (bdna_model_reset(model) != BDNA_OK) return 27;
        start = now_seconds();
        double cpu_start = cpu_seconds();
        if (bdna_model_prefill(model, prompt_ids, prompt_count) != BDNA_OK) return 28;
        float logits[256];
        int token;
        if (bdna_model_get_logits(model, logits, 256) != BDNA_OK ||
            (token = greedy_token(logits)) < 0) return 29;
        for (int step = 0; step < decode_steps; step++) {
            int predicted;
            if (bdna_model_decode(model, token, &predicted) != BDNA_OK) return 30;
            token = predicted;
        }
        generation[run] = now_seconds() - start;
        generation_cpu[run] = cpu_seconds() - cpu_start;
    }
    double decode_median = report("single-token decode", decode, decode_count);
    if (decode_median <= 0.0) return 21;
    if (report("end-to-end prefill plus decode", generation, RUNS) <= 0.0) return 31;
    printf("decode_steps_per_second=%.2f\n",
           1.0 / decode_median);
    struct rusage usage;
    long peak_rss_kib = -1;
    if (getrusage(RUSAGE_SELF, &usage) == 0) {
        peak_rss_kib = usage.ru_maxrss;
        printf("process_peak_rss_kib=%ld\n", usage.ru_maxrss);
    }
    if (json_output) {
        FILE* file = fopen(json_output, "w");
        if (!file) {
            fprintf(stderr, "Unable to write benchmark samples to %s\n", json_output);
            bdna_model_tokenizer_destroy(tokenizer);
            bdna_model_destroy(model);
            return 22;
        }
        fprintf(file,
                "{\n"
                "  \"schema_version\": 1,\n"
                "  \"engine\": \"BDNA native C\",\n"
                "  \"model\": \"holland202/tiny-stories-1m@c98f8cbf60000d9127ae351370ecabf0d9b0e0e2\",\n"
                "  \"precision\": \"F32\",\n"
                "  \"threads\": 1,\n"
                "  \"prompt_bytes\": %zu,\n"
                "  \"prompt_tokens\": %zu,\n"
                "  \"decode_steps\": %d,\n"
                "  \"context_tokens\": %d,\n"
                "  \"warmup_iterations\": %d,\n"
                "  \"warmup_model_loads\": %d,\n"
                "  \"measured_repetitions\": %d,\n"
                "  \"process_peak_rss_kib\": %ld,\n"
                "  \"process_cpu_seconds\": %.9f,\n",
                prompt_count, prompt_count, decode_steps, config.context_length,
                WARMUPS, WARMUPS, RUNS, peak_rss_kib,
                cpu_seconds() - benchmark_cpu_start);
        write_json_samples(file, "model_load_seconds", model_load, RUNS, 1);
        write_json_samples(file, "model_load_cpu_seconds", model_load_cpu, RUNS, 1);
        write_json_samples(file, "prefill_seconds", prefill, RUNS, 1);
        write_json_samples(file, "prefill_cpu_seconds", prefill_cpu, RUNS, 1);
        write_json_samples(file, "first_token_seconds", first_token_latency, RUNS, 1);
        write_json_samples(file, "first_token_cpu_seconds", first_token_cpu, RUNS, 1);
        write_json_samples(file, "decode_token_seconds", decode, decode_count, 1);
        write_json_samples(file, "decode_token_cpu_seconds", decode_cpu, decode_count, 1);
        write_json_samples(file, "end_to_end_generation_seconds", generation, RUNS, 1);
        write_json_samples(file, "end_to_end_generation_cpu_seconds",
                           generation_cpu, RUNS, 0);
        fprintf(file, "}\n");
        if (fclose(file) != 0) {
            fprintf(stderr, "Unable to finish benchmark sample file %s\n", json_output);
            bdna_model_tokenizer_destroy(tokenizer);
            bdna_model_destroy(model);
            return 23;
        }
    }

    bdna_model_tokenizer_destroy(tokenizer);
    bdna_model_destroy(model);
    return 0;
}
