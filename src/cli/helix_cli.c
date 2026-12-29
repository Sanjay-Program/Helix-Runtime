#define _POSIX_C_SOURCE 200809L
#include "bdna.h"
#include "bdna_gguf.h"
#include "bdna_qwen3.h"
#include "bdna_qwen_quant.h"
#include "helix_platform_cli.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static long peak_rss_kib(void) {
    struct rusage ru;
    return getrusage(RUSAGE_SELF, &ru) == 0 ? ru.ru_maxrss : -1;
}

typedef struct {
    long rss_kib, pss_kib, uss_kib, anon_kib, file_kib;
} smaps_info_t;

static void read_smaps_rollup(smaps_info_t* out) {
    memset(out, 0, sizeof(*out));
    FILE* f = fopen("/proc/self/smaps_rollup", "r");
    if (!f) return;
    char line[256];
    long pclean = 0, pdirty = 0;
    while (fgets(line, sizeof(line), f)) {
        long val = 0;
        if (sscanf(line, "Rss: %ld kB", &val) == 1) out->rss_kib = val;
        else if (sscanf(line, "Pss: %ld kB", &val) == 1) out->pss_kib = val;
        else if (sscanf(line, "Private_Clean: %ld kB", &val) == 1) pclean = val;
        else if (sscanf(line, "Private_Dirty: %ld kB", &val) == 1) pdirty = val;
        else if (sscanf(line, "Anonymous: %ld kB", &val) == 1) out->anon_kib = val;
        else if (sscanf(line, "Rss_File: %ld kB", &val) == 1) out->file_kib = val;
    }
    fclose(f);
    out->uss_kib = pclean + pdirty;
    if (out->file_kib == 0 && out->rss_kib > out->anon_kib)
        out->file_kib = out->rss_kib - out->anon_kib;
}

static void usage(FILE* out) {
    fprintf(out,
        "Helix / BDNA native C17 inference CLI\n\n"
        "Usage:\n"
        "  helix info\n"
        "  helix inspect MODEL.gguf\n"
        "  helix run MODEL.gguf --prompt TEXT [options]\n"
        "  helix chat MODEL.gguf [options]\n"
        "  helix benchmark MODEL.gguf [options]\n"
        "  helix test-model MODEL.gguf [options]\n\n"
        "Options:\n"
        "  --prompt TEXT          Input prompt text\n"
        "  --system TEXT          Optional system prompt\n"
        "  --raw-prompt           Do not wrap in Qwen3 chat template\n"
        "  --tokens CSV           Comma-separated token IDs\n"
        "  --logits-out FILE      Write final F32 logits vector to FILE\n"
        "  --threads N            Worker thread count (default: 2)\n"
        "  --ctx-size N           Active KV-cache context size (default: 2048)\n"
        "  --batch-size N         Prefill batch chunk size (default: 32)\n"
        "  --no-repack            Keep mmap weights directly (disable p16 repack)\n"
        "  --repack               Enable p16 online weight repacking (default on VNNI)\n"
        "  --max-tokens N         Max generated tokens (default: 128)\n"
        "  --temperature FLOAT    Sampling temperature, 0=greedy (default: 0.0)\n"
        "  --top-p FLOAT          Nucleus sampling p (default: 1.0)\n"
        "  --top-k N              Top-k sampling (default: 0)\n"
        "  --seed N               PRNG seed (default: 42)\n"
        "  --memory-limit-mb N    Fail if model+KV+scratch exceeds N MiB\n"
        "  --kernel MODE          auto|scalar|avx2-f32|avx2-i8|vnni (default: auto)\n"
        "  --kv-type TYPE         f16|f32 (default: f16)\n"
        "  --attn MODE            standard|online (default: standard)\n"
        "  --spec-ngram           Enable lossless n-gram speculative decoding\n"
        "  --spec-n N             N-gram match length (default: 4)\n"
        "  --spec-draft K         Max speculative draft tokens (default: 8)\n"
        "  --spec-adaptive        Adapt n-gram length, draft length, and backoff (default on)\n"
        "  --spec-fixed           Disable adaptive speculative tuning\n"
        "  --no-thinking          Insert empty <think></think> prefix (default on)\n"
        "  --thinking             Allow <think> reasoning tokens\n"
        "  --scalar               Alias for --kernel scalar\n"
        "  --verbose              Print timing and memory breakdown\n");
}

typedef struct {
    const char* prompt;
    const char* system;
    const char* tokens_csv;
    const char* logits_out;
    int raw_prompt;
    int threads;
    int ctx_size;
    int batch_size;
    int disable_repack;
    int max_tokens;
    float temperature;
    float top_p;
    int top_k;
    uint64_t seed;
    uint64_t mem_limit_mb;
    int no_thinking;
    bdna_qkernel_mode_t kernel_mode;
    bdna_kv_type_t kv_type;
    bdna_attn_mode_t attn_mode;
    int spec_ngram;
    int spec_n;
    int spec_draft;
    int spec_adaptive;
    int verbose;
} cli_opts_t;

static int parse_int_arg(const char* s, int* out, int min_v, int max_v) {
    char* end = NULL; errno = 0;
    long v = strtol(s, &end, 10);
    if (errno || !end || *end != '\0' || v < min_v || v > max_v) return 0;
    *out = (int)v;
    return 1;
}

static int parse_opts(int argc, char** argv, int start, cli_opts_t* o) {
    memset(o, 0, sizeof(*o));
    o->threads = 2;
    o->ctx_size = 2048;
    o->batch_size = 32;
    o->max_tokens = 128;
    o->temperature = 0.0f;
    o->top_p = 1.0f;
    o->top_k = 0;
    o->seed = 42;
    o->no_thinking = 1;
    o->kernel_mode = BDNA_QKERNEL_AUTO;
    o->kv_type = BDNA_KV_F16;
    o->attn_mode = BDNA_ATTN_STANDARD;
    o->spec_n = 4;
    o->spec_draft = 8;
    o->spec_adaptive = 1;

    for (int i = start; i < argc; i++) {
        const char* a = argv[i];
        if (strcmp(a, "--prompt") == 0 && i + 1 < argc) o->prompt = argv[++i];
        else if (strcmp(a, "--system") == 0 && i + 1 < argc) o->system = argv[++i];
        else if (strcmp(a, "--tokens") == 0 && i + 1 < argc) o->tokens_csv = argv[++i];
        else if (strcmp(a, "--logits-out") == 0 && i + 1 < argc) o->logits_out = argv[++i];
        else if (strcmp(a, "--raw-prompt") == 0) o->raw_prompt = 1;
        else if (strcmp(a, "--no-thinking") == 0) o->no_thinking = 1;
        else if (strcmp(a, "--thinking") == 0) o->no_thinking = 0;
        else if (strcmp(a, "--scalar") == 0) o->kernel_mode = BDNA_QKERNEL_SCALAR;
        else if (strcmp(a, "--no-repack") == 0) o->disable_repack = 1;
        else if (strcmp(a, "--repack") == 0) o->disable_repack = 0;
        else if (strcmp(a, "--verbose") == 0) o->verbose = 1;
        else if (strcmp(a, "--kernel") == 0 && i + 1 < argc) {
            const char* k = argv[++i];
            if (strcmp(k, "auto") == 0) o->kernel_mode = BDNA_QKERNEL_AUTO;
            else if (strcmp(k, "scalar") == 0) o->kernel_mode = BDNA_QKERNEL_SCALAR;
            else if (strcmp(k, "avx2-f32") == 0) o->kernel_mode = BDNA_QKERNEL_AVX2_F32;
            else if (strcmp(k, "avx2-i8") == 0) o->kernel_mode = BDNA_QKERNEL_AVX2_I8;
            else if (strcmp(k, "vnni") == 0 || strcmp(k, "avx512-vnni") == 0) o->kernel_mode = BDNA_QKERNEL_AVX512_VNNI;
            else { fprintf(stderr, "unknown --kernel: %s\n", k); return 0; }
        } else if (strcmp(a, "--kv-type") == 0 && i + 1 < argc) {
            const char* kt = argv[++i];
            if (strcmp(kt, "f16") == 0) o->kv_type = BDNA_KV_F16;
            else if (strcmp(kt, "f32") == 0) o->kv_type = BDNA_KV_F32;
            else { fprintf(stderr, "unknown --kv-type: %s\n", kt); return 0; }
        } else if (strcmp(a, "--attn") == 0 && i + 1 < argc) {
            const char* am = argv[++i];
            if (strcmp(am, "standard") == 0) o->attn_mode = BDNA_ATTN_STANDARD;
            else if (strcmp(am, "online") == 0) o->attn_mode = BDNA_ATTN_ONLINE;
            else { fprintf(stderr, "unknown --attn: %s\n", am); return 0; }
        } else if (strcmp(a, "--spec-ngram") == 0) {
            o->spec_ngram = 1;
        } else if (strcmp(a, "--spec-n") == 0 && i + 1 < argc) {
            if (!parse_int_arg(argv[++i], &o->spec_n, 1, 16)) { fprintf(stderr, "invalid --spec-n\n"); return 0; }
        } else if (strcmp(a, "--spec-draft") == 0 && i + 1 < argc) {
            if (!parse_int_arg(argv[++i], &o->spec_draft, 1, 32)) { fprintf(stderr, "invalid --spec-draft\n"); return 0; }
        } else if (strcmp(a, "--spec-adaptive") == 0) {
            o->spec_adaptive = 1;
        } else if (strcmp(a, "--spec-fixed") == 0) {
            o->spec_adaptive = 0;
        } else if (strcmp(a, "--threads") == 0 && i + 1 < argc) {
            if (!parse_int_arg(argv[++i], &o->threads, 1, 16)) { fprintf(stderr, "invalid --threads\n"); return 0; }
        } else if (strcmp(a, "--ctx-size") == 0 && i + 1 < argc) {
            if (!parse_int_arg(argv[++i], &o->ctx_size, 8, 32768)) { fprintf(stderr, "invalid --ctx-size\n"); return 0; }
        } else if (strcmp(a, "--batch-size") == 0 && i + 1 < argc) {
            if (!parse_int_arg(argv[++i], &o->batch_size, 1, 64)) { fprintf(stderr, "invalid --batch-size\n"); return 0; }
        } else if (strcmp(a, "--max-tokens") == 0 && i + 1 < argc) {
            if (!parse_int_arg(argv[++i], &o->max_tokens, 0, 8192)) { fprintf(stderr, "invalid --max-tokens\n"); return 0; }
        } else if (strcmp(a, "--top-k") == 0 && i + 1 < argc) {
            if (!parse_int_arg(argv[++i], &o->top_k, 0, 1000000)) { fprintf(stderr, "invalid --top-k\n"); return 0; }
        } else if (strcmp(a, "--temperature") == 0 && i + 1 < argc) {
            o->temperature = strtof(argv[++i], NULL);
            if (o->temperature < 0.0f) { fprintf(stderr, "invalid --temperature\n"); return 0; }
        } else if (strcmp(a, "--top-p") == 0 && i + 1 < argc) {
            o->top_p = strtof(argv[++i], NULL);
            if (o->top_p <= 0.0f || o->top_p > 1.0f) { fprintf(stderr, "invalid --top-p\n"); return 0; }
        } else if (strcmp(a, "--seed") == 0 && i + 1 < argc) {
            o->seed = strtoull(argv[++i], NULL, 10);
        } else if (strcmp(a, "--memory-limit-mb") == 0 && i + 1 < argc) {
            o->mem_limit_mb = strtoull(argv[++i], NULL, 10);
        } else {
            fprintf(stderr, "unknown or incomplete option: %s\n", a);
            return 0;
        }
    }
    return 1;
}

static size_t format_qwen3_prompt(char* buf, size_t cap, const char* sys,
                                  const char* user, int no_thinking) {
    int n = 0;
    if (sys && sys[0])
        n += snprintf(buf + n, cap - (size_t)n, "<|im_start|>system\n%s<|im_end|>\n", sys);
    n += snprintf(buf + n, cap - (size_t)n,
                  "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n%s",
                  user ? user : "", no_thinking ? "<think>\n\n</think>\n\n" : "");
    return (size_t)(n > 0 ? n : 0);
}

static int parse_tokens_csv(const char* csv, int* out, size_t cap, size_t* out_n) {
    size_t n = 0; const char* p = csv;
    while (*p) {
        while (*p == ',' || *p == ' ') p++;
        if (!*p) break;
        if (n >= cap) return 0; /* overflow */
        char* end = NULL; long v = strtol(p, &end, 10);
        if (end == p) return 0;
        out[n++] = (int)v; p = end;
    }
    *out_n = n;
    return 1;
}

static int cmd_info(void) {
    uint32_t simd = bdna_detect_simd();
    printf("Helix / BDNA version: %s\n", bdna_version());
    printf("SIMD detected:        %s\n", bdna_simd_name(simd));
    printf("GGML quant active:    %s\n", bdna_ggml_quant_mode_name(bdna_ggml_quant_active_mode()));
    printf("AVX-512 VNNI support: %s\n", bdna_ggml_quant_vnni_enabled() ? "yes" : "no");
    printf("AVX2+FMA support:     %s\n", bdna_ggml_quant_avx2_enabled() ? "yes" : "no");
    printf("Qwen3 GGUF types:     F32, F16, BF16, Q4_0, Q4_1, Q8_0, Q4_K, Q5_K, Q6_K\n");
    return 0;
}

static int cmd_inspect(const char* path) {
    char err[256] = {0}; bdna_gguf_t* g = NULL;
    bdna_status_t st = bdna_gguf_open(path, &g, err, sizeof(err));
    if (st != BDNA_OK) { fprintf(stderr, "inspect failed (%s): %s\n", bdna_strerror(st), err); return 1; }
    bdna_gguf_inspect(g, stdout);
    uint64_t avail = bdna_os_mem_available_bytes();
    printf("\n--- Helix 3.4 Memory Feasibility ---\n");
    printf("OS MemAvailable: %.1f MiB\n", (double)avail / (1024.0 * 1024.0));
    const int ctxs[3] = {512, 2048, 4096};
    for (int i = 0; i < 3; i++) {
        bdna_qwen3_mem_stats_t est;
        char e2[128] = {0};
        if (bdna_qwen3_estimate_memory(g, ctxs[i], 4, 32, BDNA_KV_F16, &est, e2, sizeof(e2)) == BDNA_OK) {
            double file_mb = (double)est.model_file_bytes / (1024.0 * 1024.0);
            double kv_res = (double)est.kv_cache_bytes / (1024.0 * 1024.0);
            double kv_ini = (double)est.kv_allocated_bytes / (1024.0 * 1024.0);
            double scr = (double)est.scratch_bytes / (1024.0 * 1024.0);
            double need = file_mb + kv_res + scr;
            double avail_mb = (double)avail / (1024.0 * 1024.0);
            const char* status = (avail == 0) ? "UNKNOWN" : (need + 512.0 < avail_mb ? "SAFE" : (need < avail_mb ? "TIGHT" : "UNSAFE"));
            printf("  ctx=%4d (f16 KV): arch=%s tied=%d file=%.1f MiB kv_init=%.1f MiB kv_max=%.1f MiB scratch=%.1f MiB est_max=%.1f MiB [%s]\n",
                   ctxs[i], est.arch_name, est.tied_embeddings, file_mb, kv_ini, kv_res, scr, need, status);
        } else {
            printf("  ctx=%4d: estimate unavailable (%s)\n", ctxs[i], e2);
        }
    }
    bdna_gguf_close(g);
    return 0;
}

static int argmax_f32(const float* v, int n) {
    int best = 0; float bv = v[0];
    for (int i = 1; i < n; i++) if (v[i] > bv) { bv = v[i]; best = i; }
    return best;
}

static int find_ngram_draft(const int* hist, size_t hist_len, int n, int max_d, int* draft) {
    if (n <= 0 || max_d <= 0 || hist_len < (size_t)n + 1) return 0;
    const int* pat = hist + (hist_len - (size_t)n);
    /* Scan backwards from most recent valid position for best recency match. */
    for (size_t i = hist_len - (size_t)n - 1; ; i--) {
        int match = 1;
        for (int k = 0; k < n; k++) {
            if (hist[i + (size_t)k] != pat[k]) { match = 0; break; }
        }
        if (match) {
            size_t avail = (hist_len - (size_t)n) - i; /* don't run past start of suffix */
            size_t src_off = i + (size_t)n;
            /* Copy up to max_d tokens (can continue into newly matched region up to hist_len). */
            int d = 0;
            while (d < max_d && src_off + (size_t)d < hist_len) {
                draft[d] = hist[src_off + (size_t)d];
                d++;
            }
            (void)avail;
            if (d > 0) return d;
        }
        if (i == 0) break;
    }
    return 0;
}

static int cmd_run(const char* path, const cli_opts_t* o, int is_bench) {
    char err[256] = {0};
    bdna_qwen3_load_opts_t lo = {
        .ctx_size = o->ctx_size,
        .n_threads = o->threads,
        .batch_size = o->batch_size,
        .memory_limit_mb = o->mem_limit_mb,
        .disable_repack = o->disable_repack,
        .kernel_mode = o->kernel_mode,
        .kv_type = o->kv_type,
        .attn_mode = o->attn_mode,
    };

    double t_load0 = now_sec();
    bdna_qwen3_model_t* m = NULL;
    bdna_status_t st = bdna_qwen3_load(path, &lo, &m, err, sizeof(err));
    double t_load = now_sec() - t_load0;
    if (st != BDNA_OK) { fprintf(stderr, "load failed (%s): %s\n", bdna_strerror(st), err); return 1; }

    const bdna_qwen3_config_t* cfg = bdna_qwen3_config(m);
    const bdna_qwen3_tokenizer_t* tok = bdna_qwen3_tokenizer(m);
    bdna_qwen3_mem_stats_t ms;
    bdna_qwen3_mem_stats(m, &ms);

    int* prompt_ids = (int*)malloc((size_t)cfg->active_context_length * sizeof(int));
    if (!prompt_ids) { bdna_qwen3_destroy(m); return 1; }
    size_t n_prompt = 0;

    if (o->tokens_csv) {
        if (!parse_tokens_csv(o->tokens_csv, prompt_ids, (size_t)cfg->active_context_length, &n_prompt)) {
            fprintf(stderr, "invalid or overflowing --tokens (exceeds ctx-size %d)\n", cfg->active_context_length);
            free(prompt_ids); bdna_qwen3_destroy(m); return 1;
        }
    } else {
        const char* user = o->prompt ? o->prompt : "Explain what a CPU is in simple language.";
        char formatted[16384];
        if (o->raw_prompt) snprintf(formatted, sizeof(formatted), "%s", user);
        else format_qwen3_prompt(formatted, sizeof(formatted), o->system, user, o->no_thinking);
        st = bdna_qwen3_tokenizer_encode(tok, formatted, !o->raw_prompt,
                                         prompt_ids, (size_t)cfg->active_context_length, &n_prompt);
        if (st != BDNA_OK) {
            fprintf(stderr, "tokenize failed: %s\n", bdna_strerror(st));
            free(prompt_ids); bdna_qwen3_destroy(m); return 1;
        }
    }
    if (n_prompt == 0) {
        fprintf(stderr, "empty prompt\n"); free(prompt_ids); bdna_qwen3_destroy(m); return 1;
    }

    if (o->verbose || is_bench) {
        fprintf(stderr, "[load] %.3fs | arch=%s tied=%d t=%zu ctx=%d batch=%d kv=%s(alloc=%.1f/res=%.1f MiB) scratch=%.1f MiB repack=%.1f MiB file=%.1f MiB avail=%.1f MiB | kernel=%s\n",
                t_load, ms.arch_name[0] ? ms.arch_name : "qwen3", ms.tied_embeddings,
                ms.n_threads, ms.ctx_size, ms.batch_size,
                ms.kv_type == BDNA_KV_F16 ? "f16" : "f32",
                (double)ms.kv_allocated_bytes / (1024.0 * 1024.0),
                (double)ms.kv_cache_bytes / (1024.0 * 1024.0),
                (double)ms.scratch_bytes / (1024.0 * 1024.0),
                (double)ms.repack_bytes / (1024.0 * 1024.0),
                (double)ms.model_file_bytes / (1024.0 * 1024.0),
                (double)ms.os_mem_avail_bytes / (1024.0 * 1024.0),
                bdna_ggml_quant_mode_name(ms.active_kernel));
        fprintf(stderr, "[prompt] %zu tokens\n", n_prompt);
    }

    const float* logits = NULL;
    double t_pf0 = now_sec();
    st = bdna_qwen3_prefill(m, prompt_ids, n_prompt, &logits);
    double t_pf = now_sec() - t_pf0;
    if (st != BDNA_OK) {
        fprintf(stderr, "prefill failed: %s\n", bdna_strerror(st));
        free(prompt_ids); bdna_qwen3_destroy(m); return 1;
    }

    if (o->logits_out) {
        FILE* lf = fopen(o->logits_out, "wb");
        if (lf) { fwrite(logits, sizeof(float), (size_t)cfg->vocab_size, lf); fclose(lf); }
    }

    bdna_qwen3_sample_opts_t so = {
        .temperature = o->temperature, .top_p = o->top_p,
        .top_k = o->top_k, .max_tokens = o->max_tokens, .seed = o->seed,
    };
    uint64_t rng = o->seed ? o->seed : 42ULL;

    int gen_count = 0;
    double t_dec = 0.0;
    int spec_drafted = 0, spec_accepted = 0, spec_verifies = 0, spec_backoffs = 0;
    double spec_lookup_ms = 0.0;
    char piece[512];

    if (o->spec_ngram && o->temperature <= 1e-6f && o->max_tokens > 0) {
        size_t hist_cap = (size_t)cfg->active_context_length + 8;
        int* hist = (int*)malloc(hist_cap * sizeof(int));
        int* verify_in = (int*)malloc((size_t)(o->spec_draft + 2) * sizeof(int));
        int* draft = (int*)malloc((size_t)(o->spec_draft + 1) * sizeof(int));
        float* vlog = (float*)malloc((size_t)(o->spec_draft + 1) * (size_t)cfg->vocab_size * sizeof(float));
        if (!hist || !verify_in || !draft || !vlog) {
            free(vlog); free(draft); free(verify_in); free(hist);
            free(prompt_ids); bdna_qwen3_destroy(m); return 1;
        }
        size_t hlen = n_prompt;
        memcpy(hist, prompt_ids, n_prompt * sizeof(int));

        /* Emit first token from prefill logits */
        int pending = argmax_f32(logits, cfg->vocab_size);
        int stopped = 0;
        if (!is_bench && bdna_qwen3_tokenizer_is_special_stop(tok, pending)) {
            stopped = 1;
        } else {
            size_t plen = 0;
            if (bdna_qwen3_tokenizer_decode_piece(tok, pending, piece, sizeof(piece), &plen) == BDNA_OK && !is_bench) {
                fwrite(piece, 1, plen, stdout); fflush(stdout);
            }
            if (hlen < hist_cap) hist[hlen++] = pending;
            gen_count = 1;
        }

        double ema_acc = 0.5;
        int cur_draft = o->spec_adaptive ? (o->spec_draft < 4 ? o->spec_draft : 4) : o->spec_draft;
        int cur_n = o->spec_n;
        int cooldown = 0, low_streak = 0, backoff_lvl = 0;

        while (!stopped && gen_count < o->max_tokens && bdna_qwen3_pos(m) < cfg->active_context_length) {
            int rem_tok = o->max_tokens - gen_count;
            int rem_ctx = cfg->active_context_length - bdna_qwen3_pos(m) - 1;
            int max_d = o->spec_adaptive ? cur_draft : o->spec_draft;
            if (max_d > rem_tok - 1) max_d = rem_tok - 1;
            if (max_d > rem_ctx) max_d = rem_ctx;

            int nd = 0;
            if (cooldown > 0) {
                cooldown--;
            } else {
                double ts0 = now_sec();
                if (max_d > 0) {
                    nd = find_ngram_draft(hist, hlen, cur_n, max_d, draft);
                    if (o->spec_adaptive && nd == 0 && cur_n > 2 && backoff_lvl == 0) {
                        for (int pn = cur_n - 1; pn >= 2 && nd == 0; pn--) {
                            nd = find_ngram_draft(hist, hlen, pn, max_d, draft);
                            if (nd > 0) { cur_n = pn; break; }
                        }
                    }
                }
                spec_lookup_ms += (now_sec() - ts0) * 1e3;
            }

            int pos_before = bdna_qwen3_pos(m);
            double td0 = now_sec();
            if (nd <= 0) {
                st = bdna_qwen3_forward(m, pending, pos_before, &logits);
                t_dec += now_sec() - td0;
                if (st != BDNA_OK) break;
                int next_id = argmax_f32(logits, cfg->vocab_size);
                if (!is_bench && bdna_qwen3_tokenizer_is_special_stop(tok, next_id)) break;
                size_t plen = 0;
                if (bdna_qwen3_tokenizer_decode_piece(tok, next_id, piece, sizeof(piece), &plen) == BDNA_OK && !is_bench) {
                    fwrite(piece, 1, plen, stdout); fflush(stdout);
                }
                if (hlen < hist_cap) hist[hlen++] = next_id;
                pending = next_id;
                gen_count++;
            } else {
                verify_in[0] = pending;
                for (int i = 0; i < nd; i++) verify_in[i + 1] = draft[i];
                st = bdna_qwen3_prefill_logits(m, verify_in, (size_t)(nd + 1), vlog);
                t_dec += now_sec() - td0;
                if (st != BDNA_OK) break;
                spec_verifies++;
                spec_drafted += nd;

                int acc = 0;
                int next_tok = 0;
                for (int i = 0; i < nd; i++) {
                    int pred = argmax_f32(vlog + (size_t)i * (size_t)cfg->vocab_size, cfg->vocab_size);
                    if (pred == draft[i]) {
                        acc++;
                    } else {
                        next_tok = pred;
                        break;
                    }
                }
                if (acc == nd) {
                    next_tok = argmax_f32(vlog + (size_t)nd * (size_t)cfg->vocab_size, cfg->vocab_size);
                }
                spec_accepted += acc;
                if (o->spec_adaptive && nd > 0) {
                    double rate = (double)acc / (double)nd;
                    ema_acc = 0.6 * ema_acc + 0.4 * rate;
                    if (rate >= 0.50) {
                        backoff_lvl = 0;
                        low_streak = 0;
                    }
                    if (ema_acc > 0.70 && cur_draft < o->spec_draft) {
                        cur_draft = cur_draft + 2 <= o->spec_draft ? cur_draft + 2 : o->spec_draft;
                    } else if (rate < 0.25) {
                        low_streak++;
                        if (cur_draft > 2) cur_draft = (cur_draft / 2) >= 2 ? (cur_draft / 2) : 2;
                        if (low_streak >= 2) {
                            int cd = 4 << backoff_lvl;
                            if (cd > 32) cd = 32;
                            cooldown = cd;
                            if (backoff_lvl < 3) backoff_lvl++;
                            spec_backoffs++;
                            low_streak = 0;
                            cur_n = o->spec_n; /* require stronger match after backoff */
                        }
                    } else {
                        low_streak = 0;
                    }
                    if (rate > 0.6 && cur_n < o->spec_n) cur_n++;
                }
                /* Exact KV-cache rewind: valid positions are [0 .. pos_before + acc]. */
                bdna_qwen3_set_pos(m, pos_before + acc + 1);

                for (int i = 0; i < acc && gen_count < o->max_tokens; i++) {
                    int tid = draft[i];
                    if (!is_bench && bdna_qwen3_tokenizer_is_special_stop(tok, tid)) { stopped = 1; break; }
                    size_t plen = 0;
                    if (bdna_qwen3_tokenizer_decode_piece(tok, tid, piece, sizeof(piece), &plen) == BDNA_OK && !is_bench) {
                        fwrite(piece, 1, plen, stdout); fflush(stdout);
                    }
                    if (hlen < hist_cap) hist[hlen++] = tid;
                    gen_count++;
                }
                if (!stopped && gen_count < o->max_tokens) {
                    if (!is_bench && bdna_qwen3_tokenizer_is_special_stop(tok, next_tok)) { stopped = 1; }
                    else {
                        size_t plen = 0;
                        if (bdna_qwen3_tokenizer_decode_piece(tok, next_tok, piece, sizeof(piece), &plen) == BDNA_OK && !is_bench) {
                            fwrite(piece, 1, plen, stdout); fflush(stdout);
                        }
                        if (hlen < hist_cap) hist[hlen++] = next_tok;
                        pending = next_tok;
                        gen_count++;
                    }
                }
            }
        }
        free(vlog); free(draft); free(verify_in); free(hist);
    } else {
        for (int step = 0; step < o->max_tokens; step++) {
            int next_id = bdna_qwen3_sample(logits, cfg->vocab_size, &so, &rng);
            if (!is_bench && bdna_qwen3_tokenizer_is_special_stop(tok, next_id)) break;
            size_t plen = 0;
            if (bdna_qwen3_tokenizer_decode_piece(tok, next_id, piece, sizeof(piece), &plen) == BDNA_OK && !is_bench) {
                fwrite(piece, 1, plen, stdout); fflush(stdout);
            }
            gen_count++;
            if (step + 1 >= o->max_tokens || bdna_qwen3_pos(m) >= cfg->active_context_length) break;
            double td0 = now_sec();
            st = bdna_qwen3_forward(m, next_id, bdna_qwen3_pos(m), &logits);
            t_dec += now_sec() - td0;
            if (st != BDNA_OK) { fprintf(stderr, "\ndecode failed at step %d\n", step); break; }
        }
    }
    if (!is_bench) fputc('\n', stdout);

    int dec_forwards = gen_count > 1 ? gen_count - 1 : 0;
    if (o->verbose || is_bench) {
        smaps_info_t sm;
        read_smaps_rollup(&sm);
        fprintf(stderr,
                "[stats] load=%.3fs ttft=%.3fs prefill=%zu tok (%.2f tok/s) "
                "gen=%d tok decode=%d steps (%.2f tok/s) peak_rss=%.1f MiB "
                "pss=%.1f MiB uss=%.1f MiB anon=%.1f MiB file=%.1f MiB\n",
                t_load, t_pf, n_prompt, t_pf > 0.0 ? (double)n_prompt / t_pf : 0.0,
                gen_count, dec_forwards,
                (dec_forwards > 0 && t_dec > 0.0) ? (double)dec_forwards / t_dec : 0.0,
                (double)peak_rss_kib() / 1024.0,
                (double)sm.pss_kib / 1024.0, (double)sm.uss_kib / 1024.0,
                (double)sm.anon_kib / 1024.0, (double)sm.file_kib / 1024.0);
        if (o->spec_ngram) {
            fprintf(stderr,
                    "[spec] mode=%s verifies=%d drafted=%d accepted=%d accept_rate=%.1f%% "
                    "avg_step=%.2f backoffs=%d lookup_ms=%.3f\n",
                    o->spec_adaptive ? "adaptive" : "fixed",
                    spec_verifies, spec_drafted, spec_accepted,
                    spec_drafted > 0 ? 100.0 * (double)spec_accepted / (double)spec_drafted : 0.0,
                    spec_verifies > 0 ? (double)(spec_accepted + spec_verifies) / (double)spec_verifies : 1.0,
                    spec_backoffs,
                    spec_lookup_ms);
        }
    }

    free(prompt_ids);
    bdna_qwen3_destroy(m);
    return 0;
}

static int cmd_chat(const char* path, const cli_opts_t* o) {
    char err[256] = {0};
    bdna_qwen3_load_opts_t lo = {
        .ctx_size = o->ctx_size, .n_threads = o->threads,
        .batch_size = o->batch_size, .memory_limit_mb = o->mem_limit_mb,
        .disable_repack = o->disable_repack,
        .kernel_mode = o->kernel_mode, .kv_type = o->kv_type,
    };
    bdna_qwen3_model_t* m = NULL;
    if (bdna_qwen3_load(path, &lo, &m, err, sizeof(err)) != BDNA_OK) {
        fprintf(stderr, "load failed: %s\n", err); return 1;
    }
    const bdna_qwen3_config_t* cfg = bdna_qwen3_config(m);
    const bdna_qwen3_tokenizer_t* tok = bdna_qwen3_tokenizer(m);
    bdna_qwen3_sample_opts_t so = {
        .temperature = o->temperature, .top_p = o->top_p,
        .top_k = o->top_k, .max_tokens = o->max_tokens, .seed = o->seed,
    };
    uint64_t rng = o->seed ? o->seed : 42ULL;
    printf("Helix Qwen3 chat (type /exit to quit, /reset to clear context)\n");
    char line[4096], turn[8192]; int ids[4096]; int first = 1;
    while (1) {
        printf("\nuser> "); fflush(stdout);
        if (!fgets(line, sizeof(line), stdin)) break;
        size_t l = strlen(line);
        while (l > 0 && (line[l - 1] == '\n' || line[l - 1] == '\r')) line[--l] = '\0';
        if (strcmp(line, "/exit") == 0) break;
        if (strcmp(line, "/reset") == 0) { bdna_qwen3_reset(m); first = 1; printf("[context reset]\n"); continue; }
        if (l == 0) continue;
        if (first) { format_qwen3_prompt(turn, sizeof(turn), o->system, line, o->no_thinking); first = 0; }
        else snprintf(turn, sizeof(turn), "<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n%s",
                      line, o->no_thinking ? "<think>\n\n</think>\n\n" : "");
        size_t nt = 0;
        if (bdna_qwen3_tokenizer_encode(tok, turn, 1, ids, 4096, &nt) != BDNA_OK ||
            bdna_qwen3_pos(m) + (int)nt >= cfg->active_context_length) {
            fprintf(stderr, "[error] prompt too long; use /reset\n"); continue;
        }
        const float* logits = NULL;
        if (bdna_qwen3_prefill(m, ids, nt, &logits) != BDNA_OK) break;
        printf("assistant> "); fflush(stdout);
        char piece[512];
        for (int s = 0; s < o->max_tokens; s++) {
            int next_id = bdna_qwen3_sample(logits, cfg->vocab_size, &so, &rng);
            if (bdna_qwen3_tokenizer_is_special_stop(tok, next_id)) break;
            size_t plen = 0;
            if (bdna_qwen3_tokenizer_decode_piece(tok, next_id, piece, sizeof(piece), &plen) == BDNA_OK) {
                fwrite(piece, 1, plen, stdout); fflush(stdout);
            }
            if (s + 1 >= o->max_tokens || bdna_qwen3_pos(m) >= cfg->active_context_length) break;
            if (bdna_qwen3_forward(m, next_id, bdna_qwen3_pos(m), &logits) != BDNA_OK) break;
        }
        fputc('\n', stdout);
    }
    bdna_qwen3_destroy(m);
    return 0;
}

static int cmd_test_model(const char* path, const cli_opts_t* o) {
    if (cmd_inspect(path) != 0) return 1;
    cli_opts_t to = *o;
    to.prompt = "A shop has 12 apples and sells 5. How many remain?";
    to.max_tokens = 48; to.temperature = 0.0f; to.verbose = 1;
    return cmd_run(path, &to, 0);
}

int main(int argc, char** argv) {
    if (argc < 2) { usage(stderr); return 1; }
    int prc = 0;
    if (helix_platform_cli_dispatch(argc, argv, &prc)) return prc;
    const char* cmd = argv[1];
    if (strcmp(cmd, "help") == 0 || strcmp(cmd, "--help") == 0 || strcmp(cmd, "-h") == 0) { usage(stdout); return 0; }
    if (strcmp(cmd, "info") == 0) return cmd_info();
    if (argc < 3) { fprintf(stderr, "missing MODEL.gguf\n"); usage(stderr); return 1; }
    if (strcmp(cmd, "inspect") == 0 || strcmp(cmd, "--model-info") == 0) return cmd_inspect(argv[2]);
    cli_opts_t opts;
    if (!parse_opts(argc, argv, 3, &opts)) return 1;
    if (strcmp(cmd, "run") == 0) return cmd_run(argv[2], &opts, 0);
    if (strcmp(cmd, "chat") == 0) return cmd_chat(argv[2], &opts);
    if (strcmp(cmd, "benchmark") == 0 || strcmp(cmd, "--benchmark") == 0) return cmd_run(argv[2], &opts, 1);
    if (strcmp(cmd, "test-model") == 0) return cmd_test_model(argv[2], &opts);
    fprintf(stderr, "unknown command: %s\n", cmd);
    usage(stderr);
    return 1;
}
