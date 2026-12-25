#define _POSIX_C_SOURCE 200809L
#include "bdna_model.h"
#include <errno.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/statvfs.h>
#include <unistd.h>
#include <time.h>
#if defined(__GLIBC__)
#include <malloc.h>
#endif

typedef struct {
    uint64_t vm_size_kib;
    uint64_t vm_rss_kib;
    uint64_t vm_hwm_kib;
    uint64_t rss_anon_kib;
    uint64_t rss_file_kib;
    uint64_t smaps_rss_kib;
    uint64_t smaps_pss_kib;
    uint64_t smaps_anon_kib;
    uint64_t smaps_private_dirty_kib;
    uint64_t mem_available_kib;
    uint64_t tmpfs_used_kib;
    uint64_t glibc_used_bytes;
    uint64_t glibc_free_bytes;
    uint64_t glibc_mmap_bytes;
    uint64_t glibc_mmap_count;
    long peak_rss_kib;
} process_snapshot_t;

typedef struct {
    atomic_bool stop;
    pthread_mutex_t mutex;
    process_snapshot_t peak;
    uint64_t minimum_mem_available_kib;
    int has_sample;
} load_monitor_t;

static double monotonic_seconds(void) {
    struct timespec time;
    if (clock_gettime(CLOCK_MONOTONIC, &time) != 0) return 0.0;
    return (double)time.tv_sec + (double)time.tv_nsec / 1e9;
}

static void read_status_value(const char* line, const char* key,
                              uint64_t* value) {
    size_t key_length = strlen(key);
    if (strncmp(line, key, key_length) != 0) return;
    unsigned long long parsed = 0;
    if (sscanf(line + key_length, "%llu", &parsed) == 1) {
        *value = (uint64_t)parsed;
    }
}

static void read_smaps_value(const char* line, const char* key,
                             uint64_t* value) {
    size_t key_length = strlen(key);
    if (strncmp(line, key, key_length) != 0) return;
    unsigned long long parsed = 0;
    if (sscanf(line + key_length, "%llu", &parsed) == 1) {
        *value = (uint64_t)parsed;
    }
}

static void snapshot_process(process_snapshot_t* snapshot) {
    memset(snapshot, 0, sizeof(*snapshot));
    FILE* file = fopen("/proc/self/status", "r");
    if (file) {
        char line[256];
        while (fgets(line, sizeof(line), file)) {
            read_status_value(line, "VmSize:", &snapshot->vm_size_kib);
            read_status_value(line, "VmRSS:", &snapshot->vm_rss_kib);
            read_status_value(line, "VmHWM:", &snapshot->vm_hwm_kib);
            read_status_value(line, "RssAnon:", &snapshot->rss_anon_kib);
            read_status_value(line, "RssFile:", &snapshot->rss_file_kib);
        }
        fclose(file);
    }

    file = fopen("/proc/self/smaps_rollup", "r");
    if (file) {
        char line[256];
        while (fgets(line, sizeof(line), file)) {
            read_smaps_value(line, "Rss:", &snapshot->smaps_rss_kib);
            read_smaps_value(line, "Pss:", &snapshot->smaps_pss_kib);
            read_smaps_value(line, "Anonymous:", &snapshot->smaps_anon_kib);
            read_smaps_value(line, "Private_Dirty:",
                             &snapshot->smaps_private_dirty_kib);
        }
        fclose(file);
    }

    file = fopen("/proc/meminfo", "r");
    if (file) {
        char line[256];
        while (fgets(line, sizeof(line), file)) {
            read_status_value(line, "MemAvailable:",
                              &snapshot->mem_available_kib);
        }
        fclose(file);
    }

    struct statvfs filesystem;
    if (statvfs("/tmp", &filesystem) == 0 &&
        filesystem.f_blocks >= filesystem.f_bfree) {
        uint64_t used_blocks = filesystem.f_blocks - filesystem.f_bfree;
        if (filesystem.f_frsize &&
            used_blocks <= UINT64_MAX / filesystem.f_frsize) {
            snapshot->tmpfs_used_kib =
                used_blocks * filesystem.f_frsize / 1024;
        }
    }

#if defined(__GLIBC__)
    struct mallinfo2 heap = mallinfo2();
    snapshot->glibc_used_bytes = heap.uordblks + heap.hblkhd;
    snapshot->glibc_free_bytes = heap.fordblks;
    snapshot->glibc_mmap_bytes = heap.hblkhd;
    snapshot->glibc_mmap_count = (uint64_t)heap.hblks;
#endif

    struct rusage usage;
    if (getrusage(RUSAGE_SELF, &usage) == 0) {
        snapshot->peak_rss_kib = usage.ru_maxrss;
    }
}

static void* monitor_model_load(void* context) {
    load_monitor_t* monitor = (load_monitor_t*)context;
    const struct timespec interval = {.tv_sec = 0, .tv_nsec = 10000000};
    do {
        process_snapshot_t current;
        snapshot_process(&current);
        pthread_mutex_lock(&monitor->mutex);
        if (!monitor->has_sample ||
            current.vm_rss_kib > monitor->peak.vm_rss_kib) {
            monitor->peak.vm_rss_kib = current.vm_rss_kib;
            monitor->peak.vm_hwm_kib = current.vm_hwm_kib;
            monitor->peak.rss_anon_kib = current.rss_anon_kib;
            monitor->peak.rss_file_kib = current.rss_file_kib;
            monitor->peak.smaps_rss_kib = current.smaps_rss_kib;
            monitor->peak.smaps_pss_kib = current.smaps_pss_kib;
            monitor->peak.smaps_anon_kib = current.smaps_anon_kib;
            monitor->peak.smaps_private_dirty_kib =
                current.smaps_private_dirty_kib;
        }
        if (!monitor->has_sample ||
            current.tmpfs_used_kib > monitor->peak.tmpfs_used_kib) {
            monitor->peak.tmpfs_used_kib = current.tmpfs_used_kib;
        }
        if (!monitor->has_sample ||
            current.mem_available_kib < monitor->minimum_mem_available_kib) {
            monitor->minimum_mem_available_kib =
                current.mem_available_kib;
        }
        monitor->has_sample = 1;
        pthread_mutex_unlock(&monitor->mutex);
        nanosleep(&interval, NULL);
    } while (!atomic_load(&monitor->stop));
    return NULL;
}

static void emit_load_peak(load_monitor_t* monitor) {
    pthread_mutex_lock(&monitor->mutex);
    const process_snapshot_t* s = &monitor->peak;
    printf("{\"phase\":\"model_load_sampled_peak\","
           "\"sample_interval_ms\":10,\"vm_rss_kib\":%" PRIu64
           ",\"vm_hwm_kib\":%" PRIu64 ",\"rss_anon_kib\":%" PRIu64
           ",\"rss_file_kib\":%" PRIu64 ",\"smaps_rss_kib\":%" PRIu64
           ",\"smaps_pss_kib\":%" PRIu64 ",\"smaps_anon_kib\":%" PRIu64
           ",\"smaps_private_dirty_kib\":%" PRIu64
           ",\"tmpfs_used_kib\":%" PRIu64
           ",\"minimum_mem_available_kib\":%" PRIu64 "},\n",
           s->vm_rss_kib, s->vm_hwm_kib, s->rss_anon_kib,
           s->rss_file_kib, s->smaps_rss_kib, s->smaps_pss_kib,
           s->smaps_anon_kib, s->smaps_private_dirty_kib,
           s->tmpfs_used_kib, monitor->minimum_mem_available_kib);
    pthread_mutex_unlock(&monitor->mutex);
}

static void emit_sample(const char* phase, double elapsed_seconds,
                        const bdna_model_t* model) {
    process_snapshot_t s;
    snapshot_process(&s);
    bdna_model_memory_stats_t model_stats;
    int has_model_stats =
        model && bdna_model_get_memory_stats(model, &model_stats) == BDNA_OK;
    printf("{\"phase\":\"%s\",\"elapsed_seconds\":%.6f,"
           "\"vm_size_kib\":%" PRIu64 ",\"vm_rss_kib\":%" PRIu64
           ",\"vm_hwm_kib\":%" PRIu64 ",\"rss_anon_kib\":%" PRIu64
           ",\"rss_file_kib\":%" PRIu64 ",\"smaps_rss_kib\":%" PRIu64
           ",\"smaps_pss_kib\":%" PRIu64 ",\"smaps_anon_kib\":%" PRIu64
           ",\"smaps_private_dirty_kib\":%" PRIu64
           ",\"mem_available_kib\":%" PRIu64
           ",\"tmpfs_used_kib\":%" PRIu64
           ",\"glibc_used_bytes\":%" PRIu64
           ",\"glibc_free_bytes\":%" PRIu64
           ",\"glibc_mmap_bytes\":%" PRIu64
           ",\"glibc_mmap_count\":%" PRIu64
           ",\"getrusage_peak_rss_kib\":%ld",
           phase, elapsed_seconds, s.vm_size_kib, s.vm_rss_kib,
           s.vm_hwm_kib, s.rss_anon_kib, s.rss_file_kib,
           s.smaps_rss_kib, s.smaps_pss_kib, s.smaps_anon_kib,
           s.smaps_private_dirty_kib, s.mem_available_kib,
           s.tmpfs_used_kib, s.glibc_used_bytes, s.glibc_free_bytes,
           s.glibc_mmap_bytes, s.glibc_mmap_count, s.peak_rss_kib);
    if (model && !has_model_stats) {
        fprintf(stderr, "Unable to retrieve model memory statistics\n");
        exit(14);
    }
    if (has_model_stats) {
        printf(",\"model_weight_bytes\":%" PRIu64
               ",\"model_metadata_bytes\":%" PRIu64
               ",\"model_kv_cache_bytes\":%" PRIu64
               ",\"model_scratch_bytes\":%" PRIu64
               ",\"model_total_requested_bytes\":%" PRIu64
               ",\"model_allocation_count\":%zu"
               ",\"model_weight_count\":%zu,\"model_quantized\":%d",
               model_stats.weight_bytes, model_stats.metadata_bytes,
               model_stats.kv_cache_bytes, model_stats.scratch_bytes,
               model_stats.total_requested_bytes, model_stats.allocation_count,
               model_stats.weight_count, model_stats.quantized);
    }
    printf("},\n");
    fflush(stdout);
}

static int argmax(const float* logits, size_t count) {
    if (!count) return -1;
    size_t best = 0;
    for (size_t i = 1; i < count; i++) {
        if (logits[i] > logits[best]) best = i;
    }
    return (int)best;
}

int main(int argc, char** argv) {
    if (argc < 4 || argc > 6) {
        fprintf(stderr,
                "Usage: %s WEIGHTS CONFIG TOKENIZER_JSON [--q8] [--full-context]\n",
                argv[0]);
        return 2;
    }
    int full_context = 0;
    int quantized = 0;
    for (int i = 4; i < argc; i++) {
        if (strcmp(argv[i], "--full-context") == 0) full_context = 1;
        else if (strcmp(argv[i], "--q8") == 0) quantized = 1;
        else {
            fprintf(stderr, "Unknown option: %s\n", argv[i]);
            return 2;
        }
    }

    printf("{\"schema_version\":1,\"snapshots\":[\n");
    double start = monotonic_seconds();
    emit_sample("startup", 0.0, NULL);

    bdna_model_config_t config;
    bdna_status_t status = bdna_model_config_load(argv[2], &config);
    if (status != BDNA_OK) {
        fprintf(stderr, "Unable to load model config: %s\n", bdna_strerror(status));
        return 3;
    }
    bdna_model_tokenizer_t* tokenizer =
        bdna_model_tokenizer_load_huggingface(argv[3]);
    if (!tokenizer) {
        fprintf(stderr, "Unable to load Hugging Face tokenizer JSON\n");
        return 4;
    }
    emit_sample("tokenizer_loaded", monotonic_seconds() - start, NULL);

    bdna_model_t* model = NULL;
    char error[256];
    load_monitor_t monitor;
    memset(&monitor, 0, sizeof(monitor));
    atomic_init(&monitor.stop, false);
    monitor.minimum_mem_available_kib = UINT64_MAX;
    if (pthread_mutex_init(&monitor.mutex, NULL) != 0) {
        fprintf(stderr, "Unable to initialize load monitor mutex\n");
        bdna_model_tokenizer_destroy(tokenizer);
        return 5;
    }
    pthread_t monitor_thread;
    if (pthread_create(&monitor_thread, NULL, monitor_model_load, &monitor) != 0) {
        fprintf(stderr, "Unable to start load monitor thread\n");
        pthread_mutex_destroy(&monitor.mutex);
        bdna_model_tokenizer_destroy(tokenizer);
        return 5;
    }
    double load_start = monotonic_seconds();
    status = quantized
        ? bdna_native_model_load_safetensors_q8_ex(
              argv[1], &config, &model, error, sizeof(error))
        : bdna_native_model_load_safetensors_ex(
              argv[1], &config, &model, error, sizeof(error));
    atomic_store(&monitor.stop, true);
    int join_status = pthread_join(monitor_thread, NULL);
    if (join_status != 0) {
        fprintf(stderr, "Unable to join load monitor thread: %s\n",
                strerror(join_status));
        if (model) bdna_model_destroy(model);
        pthread_mutex_destroy(&monitor.mutex);
        bdna_model_tokenizer_destroy(tokenizer);
        return 5;
    }
    if (status != BDNA_OK || !model) {
        fprintf(stderr, "Model load failed (%s): %s\n",
                bdna_strerror(status), error);
        emit_load_peak(&monitor);
        pthread_mutex_destroy(&monitor.mutex);
        bdna_model_tokenizer_destroy(tokenizer);
        return 5;
    }
    emit_load_peak(&monitor);
    pthread_mutex_destroy(&monitor.mutex);
    emit_sample("model_loaded", monotonic_seconds() - load_start, model);

    const char* prompt = "Hello, world!";
    size_t prompt_capacity = strlen(prompt) + 1;
    int* prompt_ids = (int*)malloc(prompt_capacity * sizeof(*prompt_ids));
    size_t prompt_count = 0;
    if (!prompt_ids ||
        bdna_model_tokenizer_encode(tokenizer, prompt, prompt_ids,
                                    prompt_capacity, &prompt_count) != BDNA_OK ||
        prompt_count == 0) {
        fprintf(stderr, "Unable to encode memory-profile prompt\n");
        free(prompt_ids);
        bdna_model_destroy(model);
        bdna_model_tokenizer_destroy(tokenizer);
        return 6;
    }

    double inference_start = monotonic_seconds();
    status = bdna_model_prefill(model, prompt_ids, prompt_count);
    if (status != BDNA_OK) {
        fprintf(stderr, "First inference failed: %s\n", bdna_strerror(status));
        free(prompt_ids);
        bdna_model_destroy(model);
        bdna_model_tokenizer_destroy(tokenizer);
        return 7;
    }
    emit_sample("first_prefill", monotonic_seconds() - inference_start, model);

    float* logits = (float*)malloc((size_t)config.vocabulary_size *
                                   sizeof(*logits));
    if (!logits ||
        bdna_model_get_logits(model, logits,
                              (size_t)config.vocabulary_size) != BDNA_OK) {
        fprintf(stderr, "Unable to read first inference logits\n");
        free(logits);
        free(prompt_ids);
        bdna_model_destroy(model);
        bdna_model_tokenizer_destroy(tokenizer);
        return 8;
    }
    int next_token = argmax(logits, (size_t)config.vocabulary_size);
    double decode_start = monotonic_seconds();
    int decoded = -1;
    status = bdna_model_decode(model, next_token, &decoded);
    if (status != BDNA_OK) {
        fprintf(stderr, "Warm decode failed: %s\n", bdna_strerror(status));
        free(logits);
        free(prompt_ids);
        bdna_model_destroy(model);
        bdna_model_tokenizer_destroy(tokenizer);
        return 9;
    }
    emit_sample("warm_decode", monotonic_seconds() - decode_start, model);
    free(logits);

    if (full_context) {
        if (bdna_model_reset(model) != BDNA_OK) return 10;
        size_t context_count = (size_t)config.context_length;
        int* context_ids = (int*)malloc(context_count * sizeof(*context_ids));
        if (!context_ids) return 11;
        for (size_t i = 0; i < context_count; i++) {
            context_ids[i] = prompt_ids[i % prompt_count];
        }
        double context_start = monotonic_seconds();
        status = bdna_model_prefill(model, context_ids, context_count);
        if (status != BDNA_OK) {
            fprintf(stderr, "Full-context prefill failed: %s\n",
                    bdna_strerror(status));
            free(context_ids);
            return 12;
        }
        emit_sample("full_context_prefill",
                    monotonic_seconds() - context_start, model);
        free(context_ids);
    }

    double reset_start = monotonic_seconds();
    status = bdna_model_reset(model);
    if (status != BDNA_OK) {
        fprintf(stderr, "Model reset failed: %s\n", bdna_strerror(status));
        free(prompt_ids);
        bdna_model_destroy(model);
        bdna_model_tokenizer_destroy(tokenizer);
        return 13;
    }
    emit_sample("model_reset", monotonic_seconds() - reset_start, model);

    bdna_model_destroy(model);
    emit_sample("model_unloaded_tokenizer_retained",
                monotonic_seconds() - start, NULL);
    bdna_model_tokenizer_destroy(tokenizer);
    free(prompt_ids);
    emit_sample("model_and_tokenizer_unloaded",
                monotonic_seconds() - start, NULL);
    printf("{\"end\":true}]}\n");
    return 0;
}
