#define _POSIX_C_SOURCE 200809L
#include "helix/runtime.h"
#include "helix/server.h"
#include "../src/scheduler/batch_scheduler.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <netinet/in.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#define MAX_KEYS 16
#define MAX_RECENT_REQS 32
#define DUR_BUCKETS 6 /* 50, 200, 500, 1000, 5000, +Inf ms */

static _Atomic int g_stop = 0;
static int g_listen_fd = -1;

static void handle_sig(int sig) {
    (void)sig;
    atomic_store(&g_stop, 1);
    if (g_listen_fd >= 0) close(g_listen_fd);
}

static uint64_t now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000ULL + (uint64_t)ts.tv_nsec / 1000000ULL;
}

static long peak_rss_bytes(void) {
    struct rusage ru;
    return getrusage(RUSAGE_SELF, &ru) == 0 ? ru.ru_maxrss * 1024L : 0L;
}

/* Constant-time equality to avoid timing side-channels on API keys. */
static int ct_eq(const char* a, const char* b) {
    size_t la = strlen(a), lb = strlen(b);
    size_t diff = la ^ lb;
    size_t n = la < lb ? la : lb;
    for (size_t i = 0; i < n; i++) diff |= (unsigned char)a[i] ^ (unsigned char)b[i];
    return diff == 0;
}

#define SCOPE_INFER   1
#define SCOPE_METRICS 2
#define SCOPE_ADMIN   4

typedef struct {
    char key[128];
    char label[32];
    int scope;
    uint64_t win_start_ms;
    int win_count;
    uint64_t requests;
    uint64_t prompt_tokens;
    uint64_t completion_tokens;
    uint64_t rate_limited;
} key_slot_t;

typedef struct {
    char req_id[32];
    char path[32];
    int status;
    uint64_t dur_ms;
    int prompt_tok;
    int gen_tok;
} recent_req_t;

typedef struct {
    helix_server_cfg_t cfg;
    helix_runtime_t* rt;
    helix_model_t* model;
    helix_model_info_t minfo;
    helix_cpu_caps_t caps;
    helix_kv_pool_t* kv_pool;
    helix_scheduler_t* sched;

    pthread_mutex_t mu;
    pthread_mutex_t gen_mu; /* guarantees complete KV/token isolation per active turn */
    key_slot_t keys[MAX_KEYS];
    int n_keys;
    int auth_required;
    int metrics_auth_required;

    _Atomic uint64_t req_seq;
    _Atomic uint64_t requests_total;
    _Atomic uint64_t errors_total;
    _Atomic uint64_t rate_limited_total;
    _Atomic uint64_t prompt_tokens_total;
    _Atomic uint64_t completion_tokens_total;
    _Atomic uint64_t active_requests;
    _Atomic uint64_t dur_sum_ms;
    _Atomic uint64_t dur_count;
    _Atomic uint64_t ttft_sum_ms;
    _Atomic uint64_t ttft_count;
    _Atomic uint64_t dur_buckets[DUR_BUCKETS];
    recent_req_t recent[MAX_RECENT_REQS];
    size_t recent_idx;
} srv_t;

static void record_duration(srv_t* s, uint64_t dur_ms, uint64_t ttft_ms) {
    static const uint64_t bounds[DUR_BUCKETS - 1] = {50, 200, 500, 1000, 5000};
    atomic_fetch_add(&s->dur_sum_ms, dur_ms);
    atomic_fetch_add(&s->dur_count, 1);
    for (int i = 0; i < DUR_BUCKETS - 1; i++) {
        if (dur_ms <= bounds[i]) atomic_fetch_add(&s->dur_buckets[i], 1);
    }
    atomic_fetch_add(&s->dur_buckets[DUR_BUCKETS - 1], 1);
    if (ttft_ms > 0) {
        atomic_fetch_add(&s->ttft_sum_ms, ttft_ms);
        atomic_fetch_add(&s->ttft_count, 1);
    }
}

static void record_recent(srv_t* s, const char* req_id, const char* path,
                          int status, uint64_t dur_ms, int pt, int gt) {
    pthread_mutex_lock(&s->mu);
    recent_req_t* r = &s->recent[s->recent_idx % MAX_RECENT_REQS];
    snprintf(r->req_id, sizeof(r->req_id), "%s", req_id);
    snprintf(r->path, sizeof(r->path), "%s", path);
    r->status = status; r->dur_ms = dur_ms; r->prompt_tok = pt; r->gen_tok = gt;
    s->recent_idx++;
    pthread_mutex_unlock(&s->mu);
    /* Structured JSON log — NEVER logs Authorization, API keys, or prompt text. */
    fprintf(stderr, "{\"ts\":%ld,\"req_id\":\"%s\",\"path\":\"%s\",\"status\":%d,\"dur_ms\":%llu,\"prompt_tok\":%d,\"gen_tok\":%d}\n",
            (long)time(NULL), req_id, path, status, (unsigned long long)dur_ms, pt, gt);
}

static int send_all(int fd, const char* buf, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(fd, buf + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) return -1;
        sent += (size_t)n;
    }
    return 0;
}

static void send_json(srv_t* s, int fd, int status, const char* status_txt, const char* req_id, const char* body) {
    char hdr[640];
    size_t blen = strlen(body);
    int hl = 0;
    if (s && s->cfg.cors_origin && s->cfg.cors_origin[0]) {
        hl = snprintf(hdr, sizeof(hdr),
            "HTTP/1.1 %d %s\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: %zu\r\n"
            "X-Request-Id: %s\r\n"
            "X-Content-Type-Options: nosniff\r\n"
            "Access-Control-Allow-Origin: %s\r\n"
            "Access-Control-Allow-Headers: Authorization, Content-Type\r\n"
            "Connection: close\r\n\r\n",
            status, status_txt, blen, req_id ? req_id : "-", s->cfg.cors_origin);
    } else {
        hl = snprintf(hdr, sizeof(hdr),
            "HTTP/1.1 %d %s\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: %zu\r\n"
            "X-Request-Id: %s\r\n"
            "X-Content-Type-Options: nosniff\r\n"
            "Connection: close\r\n\r\n",
            status, status_txt, blen, req_id ? req_id : "-");
    }
    send_all(fd, hdr, (size_t)hl);
    send_all(fd, body, blen);
}

static void json_escape(const char* src, size_t src_len, char* dst, size_t cap) {
    size_t o = 0;
    for (size_t i = 0; i < src_len && o + 7 < cap; i++) {
        unsigned char c = (unsigned char)src[i];
        if (c == '"' || c == '\\') { dst[o++] = '\\'; dst[o++] = (char)c; }
        else if (c == '\n') { dst[o++] = '\\'; dst[o++] = 'n'; }
        else if (c == '\r') { dst[o++] = '\\'; dst[o++] = 'r'; }
        else if (c == '\t') { dst[o++] = '\\'; dst[o++] = 't'; }
        else if (c < 0x20) { o += (size_t)snprintf(dst + o, cap - o, "\\u%04x", c); }
        else dst[o++] = (char)c;
    }
    dst[o] = '\0';
}

/* Minimal strict JSON helpers for OpenAI request fields. */
static const char* skip_ws(const char* p) {
    while (*p && isspace((unsigned char)*p)) p++;
    return p;
}

static const char* parse_json_str(const char* p, char* out, size_t cap) {
    if (*p != '"') return NULL;
    p++;
    size_t o = 0;
    while (*p && *p != '"') {
        if (*p == '\\') {
            p++;
            if (!*p) return NULL;
            char ch = *p;
            if (ch == 'n') ch = '\n';
            else if (ch == 'r') ch = '\r';
            else if (ch == 't') ch = '\t';
            if (o + 1 < cap) out[o++] = ch;
            p++;
        } else {
            if (o + 1 < cap) out[o++] = *p;
            p++;
        }
    }
    if (*p != '"') return NULL;
    out[o] = '\0';
    return p + 1;
}

static int json_get_str(const char* json, const char* key, char* out, size_t cap) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char* p = strstr(json, pat);
    if (!p) return 0;
    p = skip_ws(p + strlen(pat));
    if (*p != ':') return 0;
    p = skip_ws(p + 1);
    return parse_json_str(p, out, cap) != NULL;
}

static int json_get_int(const char* json, const char* key, int def_val) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char* p = strstr(json, pat);
    if (!p) return def_val;
    p = skip_ws(p + strlen(pat));
    if (*p != ':') return def_val;
    p = skip_ws(p + 1);
    char* end = NULL;
    long v = strtol(p, &end, 10);
    return (end != p) ? (int)v : def_val;
}

static float json_get_float(const char* json, const char* key, float def_val) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char* p = strstr(json, pat);
    if (!p) return def_val;
    p = skip_ws(p + strlen(pat));
    if (*p != ':') return def_val;
    p = skip_ws(p + 1);
    char* end = NULL;
    float v = strtof(p, &end);
    return (end != p) ? v : def_val;
}

static int json_get_bool(const char* json, const char* key, int def_val) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char* p = strstr(json, pat);
    if (!p) return def_val;
    p = skip_ws(p + strlen(pat));
    if (*p != ':') return def_val;
    p = skip_ws(p + 1);
    if (strncmp(p, "true", 4) == 0) return 1;
    if (strncmp(p, "false", 5) == 0) return 0;
    return def_val;
}

/* Extracts OpenAI chat messages[] into Qwen3 prompt template. */
static int build_chat_prompt(const char* json, char* out, size_t cap) {
    const char* m = strstr(json, "\"messages\"");
    if (!m) return 0;
    const char* p = strchr(m, '[');
    if (!p) return 0;
    size_t o = 0;
    int found = 0;
    p++;
    while (*p && *p != ']') {
        const char* obj = strchr(p, '{');
        const char* endb = strchr(p, ']');
        if (!obj || (endb && obj > endb)) break;
        const char* cend = strchr(obj, '}');
        if (!cend) return 0;
        size_t olen = (size_t)(cend - obj + 1);
        char* tmp = (char*)malloc(olen + 1);
        if (!tmp) return 0;
        memcpy(tmp, obj, olen); tmp[olen] = '\0';
        char role[32] = "user";
        char* content = (char*)calloc(1, olen + 16);
        if (!content) { free(tmp); return 0; }
        if (json_get_str(tmp, "role", role, sizeof(role)) &&
            json_get_str(tmp, "content", content, olen + 15)) {
            int w = snprintf(out + o, cap - o, "<|im_start|>%s\n%s<|im_end|>\n", role, content);
            if (w > 0 && o + (size_t)w < cap) { o += (size_t)w; found++; }
        }
        free(content); free(tmp);
        p = cend + 1;
    }
    if (found > 0 && o + 64 < cap) {
        o += (size_t)snprintf(out + o, cap - o, "<|im_start|>assistant\n<think>\n\n</think>\n\n");
    }
    return found > 0;
}

static int check_auth_scope(srv_t* s, const char* headers, int req_scope,
                            int* out_key_idx, int* out_status) {
    *out_key_idx = -1;
    int need_auth = (req_scope == SCOPE_METRICS) ? s->metrics_auth_required : s->auth_required;
    /* Admin endpoints ALWAYS fail closed if any keys are configured; if only infer keys exist,
     * an inference key will be rejected with 403 below! */
    if (!need_auth) { *out_status = 200; return 1; }
    const char* ah = headers;
    char token[128] = {0};
    while (*ah) {
        if ((ah[0] == 'A' || ah[0] == 'a') && strncmp(ah + 1, "uthorization:", 13) == 0) {
            const char* v = skip_ws(ah + 14);
            if (strncmp(v, "Bearer ", 7) == 0) {
                v = skip_ws(v + 7);
                size_t i = 0;
                while (*v && *v != '\r' && *v != '\n' && i + 1 < sizeof(token)) token[i++] = *v++;
                token[i] = '\0';
            }
            break;
        }
        const char* nl = strchr(ah, '\n');
        if (!nl) break;
        ah = nl + 1;
    }
    if (token[0] == '\0') { *out_status = 401; return 0; }

    pthread_mutex_lock(&s->mu);
    int matched = -1;
    for (int i = 0; i < s->n_keys; i++) {
        /* Scan all keys without early return to reduce timing variance. */
        int eq = ct_eq(s->keys[i].key, token);
        if (eq) matched = i;
    }
    if (matched < 0) {
        pthread_mutex_unlock(&s->mu);
        *out_status = 401;
        return 0;
    }
    key_slot_t* ks = &s->keys[matched];
    if ((ks->scope & req_scope) == 0) {
        pthread_mutex_unlock(&s->mu);
        *out_status = 403;
        return 0;
    }
    uint64_t now = now_ms();
    if (s->cfg.rate_limit_rpm > 0) {
        if (now - ks->win_start_ms >= 60000ULL) {
            ks->win_start_ms = now;
            ks->win_count = 0;
        }
        if (ks->win_count >= s->cfg.rate_limit_rpm) {
            ks->rate_limited++;
            pthread_mutex_unlock(&s->mu);
            atomic_fetch_add(&s->rate_limited_total, 1);
            *out_status = 429;
            return 0;
        }
        ks->win_count++;
    }
    ks->requests++;
    pthread_mutex_unlock(&s->mu);
    *out_key_idx = matched;
    *out_status = 200;
    return 1;
}

static void handle_metrics(srv_t* s, int fd, const char* req_id) {
    char buf[4096];
    helix_sched_stats_t ss;
    helix_sched_stats(s->sched, &ss);
    int n = snprintf(buf, sizeof(buf),
        "# TYPE helix_model_loaded gauge\nhelix_model_loaded %d\n"
        "# TYPE helix_active_requests gauge\nhelix_active_requests %llu\n"
        "# TYPE helix_queue_depth gauge\nhelix_queue_depth %d\n"
        "# TYPE helix_requests_total counter\nhelix_requests_total %llu\n"
        "# TYPE helix_errors_total counter\nhelix_errors_total %llu\n"
        "# TYPE helix_rate_limited_total counter\nhelix_rate_limited_total %llu\n"
        "# TYPE helix_prompt_tokens_total counter\nhelix_prompt_tokens_total %llu\n"
        "# TYPE helix_completion_tokens_total counter\nhelix_completion_tokens_total %llu\n"
        "# TYPE helix_rss_bytes gauge\nhelix_rss_bytes %ld\n"
        "# TYPE helix_ttft_ms_sum counter\nhelix_ttft_ms_sum %llu\n"
        "# TYPE helix_ttft_ms_count counter\nhelix_ttft_ms_count %llu\n"
        "# TYPE helix_request_duration_ms_sum counter\nhelix_request_duration_ms_sum %llu\n"
        "# TYPE helix_request_duration_ms_count counter\nhelix_request_duration_ms_count %llu\n"
        "helix_request_duration_ms_bucket{le=\"50\"} %llu\n"
        "helix_request_duration_ms_bucket{le=\"200\"} %llu\n"
        "helix_request_duration_ms_bucket{le=\"500\"} %llu\n"
        "helix_request_duration_ms_bucket{le=\"1000\"} %llu\n"
        "helix_request_duration_ms_bucket{le=\"5000\"} %llu\n"
        "helix_request_duration_ms_bucket{le=\"+Inf\"} %llu\n",
        s->model ? 1 : 0,
        (unsigned long long)atomic_load(&s->active_requests),
        ss.queued,
        (unsigned long long)atomic_load(&s->requests_total),
        (unsigned long long)atomic_load(&s->errors_total),
        (unsigned long long)atomic_load(&s->rate_limited_total),
        (unsigned long long)atomic_load(&s->prompt_tokens_total),
        (unsigned long long)atomic_load(&s->completion_tokens_total),
        peak_rss_bytes(),
        (unsigned long long)atomic_load(&s->ttft_sum_ms),
        (unsigned long long)atomic_load(&s->ttft_count),
        (unsigned long long)atomic_load(&s->dur_sum_ms),
        (unsigned long long)atomic_load(&s->dur_count),
        (unsigned long long)atomic_load(&s->dur_buckets[0]),
        (unsigned long long)atomic_load(&s->dur_buckets[1]),
        (unsigned long long)atomic_load(&s->dur_buckets[2]),
        (unsigned long long)atomic_load(&s->dur_buckets[3]),
        (unsigned long long)atomic_load(&s->dur_buckets[4]),
        (unsigned long long)atomic_load(&s->dur_buckets[5]));
    char hdr[256];
    int hl = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 200 OK\r\nContent-Type: text/plain; version=0.0.4\r\n"
        "Content-Length: %d\r\nX-Request-Id: %s\r\nConnection: close\r\n\r\n", n, req_id);
    send_all(fd, hdr, (size_t)hl);
    send_all(fd, buf, (size_t)n);
}

static void handle_admin_status(srv_t* s, int fd, const char* req_id) {
    helix_mem_stats_t ms;
    helix_model_mem_stats(s->model, &ms);
    helix_sched_stats_t ss;
    helix_sched_stats(s->sched, &ss);
    helix_kv_pool_stats_t ps;
    helix_kv_pool_stats(s->kv_pool, &ps);

    char body[8192];
    size_t o = 0;
    o += (size_t)snprintf(body + o, sizeof(body) - o,
        "{\"version\":\"%s\",\"model_id\":\"%s\",\"arch\":\"%s\",\"backend\":\"%s\","
        "\"cpu\":{\"arch\":\"%s\",\"n_cpus\":%d,\"simd\":\"%s\"},"
        "\"memory\":{\"rss_bytes\":%ld,\"file_bytes\":%llu,\"repack_bytes\":%llu,"
        "\"kv_alloc_bytes\":%llu,\"kv_reserved_bytes\":%llu,\"os_avail_bytes\":%llu},"
        "\"scheduler\":{\"queued\":%d,\"active\":%d,\"completed\":%llu,\"rejected\":%llu,\"kv_used_blocks\":%zu,\"kv_total_blocks\":%zu},"
        "\"usage\":{\"requests\":%llu,\"errors\":%llu,\"rate_limited\":%llu,\"prompt_tokens\":%llu,\"completion_tokens\":%llu},"
        "\"keys\":[",
        HELIX_VERSION_STRING, s->cfg.model_id, s->minfo.arch, helix_backend_name(ms.active_backend),
        s->caps.arch, s->caps.n_cpus, s->caps.simd_summary,
        peak_rss_bytes(), (unsigned long long)ms.model_file_bytes, (unsigned long long)ms.repack_bytes,
        (unsigned long long)ms.kv_allocated_bytes, (unsigned long long)ms.kv_reserved_bytes,
        (unsigned long long)ms.os_mem_avail_bytes,
        ss.queued, ss.active, (unsigned long long)ss.completed_total, (unsigned long long)ss.rejected_total,
        ps.used_blocks, ps.total_blocks,
        (unsigned long long)atomic_load(&s->requests_total),
        (unsigned long long)atomic_load(&s->errors_total),
        (unsigned long long)atomic_load(&s->rate_limited_total),
        (unsigned long long)atomic_load(&s->prompt_tokens_total),
        (unsigned long long)atomic_load(&s->completion_tokens_total));

    pthread_mutex_lock(&s->mu);
    for (int i = 0; i < s->n_keys && o + 160 < sizeof(body); i++) {
        if (i > 0) body[o++] = ',';
        o += (size_t)snprintf(body + o, sizeof(body) - o,
            "{\"label\":\"%s\",\"requests\":%llu,\"prompt_tokens\":%llu,\"completion_tokens\":%llu,\"rate_limited\":%llu}",
            s->keys[i].label, (unsigned long long)s->keys[i].requests,
            (unsigned long long)s->keys[i].prompt_tokens,
            (unsigned long long)s->keys[i].completion_tokens,
            (unsigned long long)s->keys[i].rate_limited);
    }
    o += (size_t)snprintf(body + o, sizeof(body) - o, "],\"recent_requests\":[");
    size_t count = s->recent_idx < MAX_RECENT_REQS ? s->recent_idx : MAX_RECENT_REQS;
    for (size_t i = 0; i < count && o + 160 < sizeof(body); i++) {
        size_t idx = (s->recent_idx - 1 - i) % MAX_RECENT_REQS;
        recent_req_t* r = &s->recent[idx];
        if (i > 0) body[o++] = ',';
        o += (size_t)snprintf(body + o, sizeof(body) - o,
            "{\"id\":\"%s\",\"path\":\"%s\",\"status\":%d,\"dur_ms\":%llu,\"prompt_tok\":%d,\"gen_tok\":%d}",
            r->req_id, r->path, r->status, (unsigned long long)r->dur_ms, r->prompt_tok, r->gen_tok);
    }
    pthread_mutex_unlock(&s->mu);
    snprintf(body + o, sizeof(body) - o, "]}");
    send_json(s, fd, 200, "OK", req_id, body);
}

static void handle_generate(srv_t* s, int fd, const char* req_id, const char* path,
                            const char* body, int is_chat, int key_idx) {
    uint64_t t0 = now_ms();
    char trimmed_model[128] = {0};
    if (json_get_str(body, "model", trimmed_model, sizeof(trimmed_model)) &&
        strcmp(trimmed_model, s->cfg.model_id) != 0) {
        atomic_fetch_add(&s->errors_total, 1);
        record_recent(s, req_id, path, 404, now_ms() - t0, 0, 0);
        send_json(s, fd, 404, "Not Found", req_id, "{\"error\":{\"message\":\"model not found\",\"type\":\"invalid_request_error\"}}");
        return;
    }

    char* prompt = (char*)calloc(1, 32768);
    if (!prompt) { send_json(s, fd, 500, "Internal Server Error", req_id, "{\"error\":{\"message\":\"oom\"}}"); return; }
    int ok_p = is_chat ? build_chat_prompt(body, prompt, 32768) : json_get_str(body, "prompt", prompt, 32768);
    if (!ok_p || prompt[0] == '\0') {
        free(prompt);
        atomic_fetch_add(&s->errors_total, 1);
        record_recent(s, req_id, path, 400, now_ms() - t0, 0, 0);
        send_json(s, fd, 400, "Bad Request", req_id, "{\"error\":{\"message\":\"invalid or missing prompt/messages\",\"type\":\"invalid_request_error\"}}");
        return;
    }

    int max_tok = json_get_int(body, "max_tokens", 128);
    if (max_tok < 1) max_tok = 1;
    if (max_tok > s->cfg.max_tokens_cap) max_tok = s->cfg.max_tokens_cap;
    float temp = json_get_float(body, "temperature", 0.0f);
    if (temp < 0.0f || temp > 2.0f) temp = 0.0f;
    float top_p = json_get_float(body, "top_p", 1.0f);
    int top_k = json_get_int(body, "top_k", 0);
    int stream = json_get_bool(body, "stream", 0);

    int* ids = (int*)malloc((size_t)s->minfo.active_context_length * sizeof(int));
    size_t n_prompt = 0;
    if (!ids || helix_tokenize(s->model, prompt, is_chat, ids, (size_t)s->minfo.active_context_length, &n_prompt) != HELIX_OK || n_prompt == 0) {
        free(ids); free(prompt);
        atomic_fetch_add(&s->errors_total, 1);
        record_recent(s, req_id, path, 400, now_ms() - t0, 0, 0);
        send_json(s, fd, 400, "Bad Request", req_id, "{\"error\":{\"message\":\"tokenization failed or context overflow\"}}");
        return;
    }
    free(prompt);

    helix_cancel_token_t ctok;
    helix_cancel_init(&ctok);
    uint64_t sched_id = 0;
    uint64_t tenant = (uint64_t)(key_idx >= 0 ? key_idx + 1 : 0);
    if (helix_sched_submit(s->sched, tenant, (int)n_prompt, max_tok, 60000, &ctok, &sched_id) != HELIX_OK) {
        free(ids);
        atomic_fetch_add(&s->errors_total, 1);
        record_recent(s, req_id, path, 503, now_ms() - t0, (int)n_prompt, 0);
        send_json(s, fd, 503, "Service Unavailable", req_id, "{\"error\":{\"message\":\"server queue full\"}}");
        return;
    }

    atomic_fetch_add(&s->active_requests, 1);
    helix_ctx_t* ctx = NULL;
    if (helix_ctx_create(s->model, &ctx) != HELIX_OK) {
        helix_sched_cancel(s->sched, sched_id);
        free(ids);
        atomic_fetch_sub(&s->active_requests, 1);
        send_json(s, fd, 500, "Internal Server Error", req_id, "{\"error\":{\"message\":\"ctx alloc failed\"}}");
        return;
    }

    /* Stream header up front for SSE (explicit CORS only if configured) */
    if (stream) {
        char sh[384];
        int hl = (s->cfg.cors_origin && s->cfg.cors_origin[0])
            ? snprintf(sh, sizeof(sh),
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                "X-Request-Id: %s\r\nX-Content-Type-Options: nosniff\r\nAccess-Control-Allow-Origin: %s\r\nConnection: close\r\n\r\n",
                req_id, s->cfg.cors_origin)
            : snprintf(sh, sizeof(sh),
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                "X-Request-Id: %s\r\nX-Content-Type-Options: nosniff\r\nConnection: close\r\n\r\n",
                req_id);
        if (send_all(fd, sh, (size_t)hl) != 0) helix_cancel_set(&ctok);
    }

    char* acc_text = stream ? NULL : (char*)calloc(1, (size_t)max_tok * 32 + 128);
    size_t acc_len = 0, acc_cap = stream ? 0 : ((size_t)max_tok * 32 + 128);
    const float* logits = NULL;
    uint64_t ttft_ms = 0;
    int gen_tok = 0;
    uint64_t rng = (uint64_t)time(NULL) ^ (uint64_t)sched_id;
    helix_sample_opts_t so = { .temperature = temp, .top_p = top_p, .top_k = top_k, .max_tokens = max_tok, .seed = rng };

    /* Hold gen_mu for the full prefill->decode turn so concurrent requests
     * never interleave inside the shared underlying model KV cache. */
    pthread_mutex_lock(&s->gen_mu);
    helix_status_t st = helix_prefill(ctx, ids, n_prompt, &ctok, &logits);
    free(ids);
    if (st == HELIX_OK) {
        ttft_ms = now_ms() - t0;
        char piece[512], esc[1024], ev[1600];
        for (int step = 0; step < max_tok; step++) {
            if (atomic_load(&g_stop) || helix_cancel_is_set(&ctok)) break;
            int next_id = helix_sample(logits, s->minfo.vocab_size, &so, &rng);
            if (helix_is_stop_token(s->model, next_id)) break;
            size_t plen = 0;
            if (helix_detokenize_piece(s->model, next_id, piece, sizeof(piece), &plen) == HELIX_OK && plen > 0) {
                if (stream) {
                    json_escape(piece, plen, esc, sizeof(esc));
                    int el = is_chat
                        ? snprintf(ev, sizeof(ev), "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"model\":\"%s\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"%s\"},\"finish_reason\":null}]}\n\n", req_id, s->cfg.model_id, esc)
                        : snprintf(ev, sizeof(ev), "data: {\"id\":\"%s\",\"object\":\"text_completion\",\"model\":\"%s\",\"choices\":[{\"index\":0,\"text\":\"%s\",\"finish_reason\":null}]}\n\n", req_id, s->cfg.model_id, esc);
                    if (send_all(fd, ev, (size_t)el) != 0) { helix_cancel_set(&ctok); break; }
                } else if (acc_text && acc_len + plen + 1 < acc_cap) {
                    memcpy(acc_text + acc_len, piece, plen);
                    acc_len += plen; acc_text[acc_len] = '\0';
                }
            }
            gen_tok++;
            if (step + 1 >= max_tok || helix_ctx_pos(ctx) >= s->minfo.active_context_length) break;
            if (helix_decode(ctx, next_id, helix_ctx_pos(ctx), &ctok, &logits) != HELIX_OK) break;
        }
    }
    pthread_mutex_unlock(&s->gen_mu);

    helix_ctx_destroy(ctx);
    helix_sched_complete_step(s->sched, sched_id, (int)n_prompt, gen_tok, 1);
    atomic_fetch_sub(&s->active_requests, 1);
    atomic_fetch_add(&s->prompt_tokens_total, (uint64_t)n_prompt);
    atomic_fetch_add(&s->completion_tokens_total, (uint64_t)gen_tok);
    if (key_idx >= 0) {
        pthread_mutex_lock(&s->mu);
        s->keys[key_idx].prompt_tokens += (uint64_t)n_prompt;
        s->keys[key_idx].completion_tokens += (uint64_t)gen_tok;
        pthread_mutex_unlock(&s->mu);
    }
    uint64_t dur_ms = now_ms() - t0;
    record_duration(s, dur_ms, ttft_ms);
    record_recent(s, req_id, path, st == HELIX_OK ? 200 : 500, dur_ms, (int)n_prompt, gen_tok);

    if (stream) {
        send_all(fd, "data: [DONE]\n\n", 14);
    } else if (st != HELIX_OK) {
        send_json(s, fd, 500, "Internal Server Error", req_id, "{\"error\":{\"message\":\"inference error\"}}");
    } else {
        size_t ecap = acc_len * 2 + 64;
        char* esc = (char*)malloc(ecap);
        char* resp = (char*)malloc(ecap + 512);
        if (esc && resp) {
            json_escape(acc_text ? acc_text : "", acc_len, esc, ecap);
            if (is_chat) {
                snprintf(resp, ecap + 512,
                    "{\"id\":\"%s\",\"object\":\"chat.completion\",\"model\":\"%s\","
                    "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"%s\"},\"finish_reason\":\"stop\"}],"
                    "\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%d,\"total_tokens\":%zu}}",
                    req_id, s->cfg.model_id, esc, n_prompt, gen_tok, n_prompt + (size_t)gen_tok);
            } else {
                snprintf(resp, ecap + 512,
                    "{\"id\":\"%s\",\"object\":\"text_completion\",\"model\":\"%s\","
                    "\"choices\":[{\"index\":0,\"text\":\"%s\",\"finish_reason\":\"stop\"}],"
                    "\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%d,\"total_tokens\":%zu}}",
                    req_id, s->cfg.model_id, esc, n_prompt, gen_tok, n_prompt + (size_t)gen_tok);
            }
            send_json(s, fd, 200, "OK", req_id, resp);
        }
        free(esc); free(resp);
    }
    free(acc_text);
}

typedef struct { srv_t* s; int fd; } conn_arg_t;

static int has_ctrl_or_traversal(const char* p) {
    if (!p || !p[0]) return 1;
    if (strstr(p, "..") != NULL) return 1;
    for (const unsigned char* u = (const unsigned char*)p; *u; u++) {
        if (*u < 0x20 || *u == 0x7f) return 1;
    }
    return 0;
}

static void* handle_conn(void* arg) {
    conn_arg_t* ca = (conn_arg_t*)arg;
    srv_t* s = ca->s; int fd = ca->fd;
    free(ca);

    struct timeval tv = { .tv_sec = 10, .tv_usec = 0 };
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    size_t cap = s->cfg.max_body_bytes + 8192;
    char* buf = (char*)calloc(1, cap + 1);
    if (!buf) { close(fd); return NULL; }
    size_t got = 0;
    char* hdr_end = NULL;
    while (got < cap) {
        ssize_t n = recv(fd, buf + got, cap - got, 0);
        if (n <= 0) break;
        got += (size_t)n; buf[got] = '\0';
        hdr_end = strstr(buf, "\r\n\r\n");
        if (hdr_end) break;
    }
    char req_id[32];
    snprintf(req_id, sizeof(req_id), "hx-%llu", (unsigned long long)atomic_fetch_add(&s->req_seq, 1) + 1);
    atomic_fetch_add(&s->requests_total, 1);

    if (!hdr_end) {
        send_json(s, fd, 400, "Bad Request", req_id, "{\"error\":{\"message\":\"malformed http request\"}}");
        free(buf); close(fd); return NULL;
    }
    size_t content_len = 0;
    const char* cl = strstr(buf, "Content-Length:");
    if (!cl) cl = strstr(buf, "content-length:");
    if (cl && cl < hdr_end) {
        const char* cv = skip_ws(cl + 15);
        if (!isdigit((unsigned char)*cv)) {
            send_json(s, fd, 400, "Bad Request", req_id, "{\"error\":{\"message\":\"invalid Content-Length\"}}");
            free(buf); close(fd); return NULL;
        }
        errno = 0;
        char* end = NULL;
        unsigned long long parsed = strtoull(cv, &end, 10);
        if (errno == ERANGE || end == cv || (*end != '\r' && *end != '\n' && *end != ' ')) {
            send_json(s, fd, 400, "Bad Request", req_id, "{\"error\":{\"message\":\"invalid Content-Length\"}}");
            free(buf); close(fd); return NULL;
        }
        content_len = (size_t)parsed;
    }
    if (content_len > s->cfg.max_body_bytes) {
        send_json(s, fd, 413, "Payload Too Large", req_id, "{\"error\":{\"message\":\"request body exceeds limit\"}}");
        shutdown(fd, SHUT_WR);
        char drain[4096];
        for (int i = 0; i < 16; i++) {
            if (recv(fd, drain, sizeof(drain), MSG_DONTWAIT) <= 0) break;
        }
        free(buf); close(fd); return NULL;
    }
    size_t body_off = (size_t)(hdr_end + 4 - buf);
    while (got - body_off < content_len && got < cap) {
        ssize_t n = recv(fd, buf + got, cap - got, 0);
        if (n <= 0) break;
        got += (size_t)n; buf[got] = '\0';
    }
    char method[16] = {0}, path[128] = {0};
    if (sscanf(buf, "%15s %127s", method, path) != 2 || has_ctrl_or_traversal(method) || has_ctrl_or_traversal(path)) {
        send_json(s, fd, 400, "Bad Request", req_id, "{\"error\":{\"message\":\"invalid request target\"}}");
        free(buf); close(fd); return NULL;
    }
    const char* body = buf + body_off;

    if (strcmp(method, "OPTIONS") == 0) {
        send_json(s, fd, 200, "OK", req_id, "{}");
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/health") == 0) {
        char resp[128];
        snprintf(resp, sizeof(resp), "{\"status\":\"ok\",\"version\":\"%s\"}", HELIX_VERSION_STRING);
        send_json(s, fd, 200, "OK", req_id, resp);
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/ready") == 0) {
        char resp[256];
        snprintf(resp, sizeof(resp), "{\"status\":\"ready\",\"model_id\":\"%s\",\"active\":%llu}",
                 s->cfg.model_id, (unsigned long long)atomic_load(&s->active_requests));
        send_json(s, fd, s->model ? 200 : 503, s->model ? "OK" : "Service Unavailable", req_id, resp);
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/metrics") == 0) {
        int key_idx = -1, auth_st = 200;
        if (!check_auth_scope(s, buf, SCOPE_METRICS, &key_idx, &auth_st)) {
            atomic_fetch_add(&s->errors_total, 1);
            send_json(s, fd, auth_st, auth_st == 403 ? "Forbidden" : (auth_st == 429 ? "Too Many Requests" : "Unauthorized"),
                      req_id, "{\"error\":{\"message\":\"metrics access denied\"}}");
        } else {
            handle_metrics(s, fd, req_id);
        }
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/v1/admin/status") == 0) {
        int key_idx = -1, auth_st = 200;
        if (!check_auth_scope(s, buf, SCOPE_ADMIN, &key_idx, &auth_st)) {
            atomic_fetch_add(&s->errors_total, 1);
            send_json(s, fd, auth_st, auth_st == 403 ? "Forbidden" : (auth_st == 429 ? "Too Many Requests" : "Unauthorized"),
                      req_id, auth_st == 403 ? "{\"error\":{\"message\":\"admin scope required\"}}"
                                             : "{\"error\":{\"message\":\"unauthorized\"}}");
        } else {
            handle_admin_status(s, fd, req_id);
        }
    } else if (strncmp(path, "/v1/", 4) == 0) {
        int key_idx = -1, auth_st = 200;
        if (!check_auth_scope(s, buf, SCOPE_INFER, &key_idx, &auth_st)) {
            atomic_fetch_add(&s->errors_total, 1);
            send_json(s, fd, auth_st, auth_st == 429 ? "Too Many Requests" : (auth_st == 403 ? "Forbidden" : "Unauthorized"),
                      req_id, auth_st == 429 ? "{\"error\":{\"message\":\"rate limit exceeded\"}}"
                                             : "{\"error\":{\"message\":\"unauthorized\"}}");
        } else if (strcmp(method, "GET") == 0 && strcmp(path, "/v1/models") == 0) {
            char resp[512];
            snprintf(resp, sizeof(resp),
                "{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\",\"owned_by\":\"helix\","
                "\"arch\":\"%s\",\"context_length\":%d,\"vocab_size\":%d}]}",
                s->cfg.model_id, s->minfo.arch, s->minfo.active_context_length, s->minfo.vocab_size);
            send_json(s, fd, 200, "OK", req_id, resp);
        } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/completions") == 0) {
            handle_generate(s, fd, req_id, path, body, 0, key_idx);
        } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/chat/completions") == 0) {
            handle_generate(s, fd, req_id, path, body, 1, key_idx);
        } else {
            send_json(s, fd, 404, "Not Found", req_id, "{\"error\":{\"message\":\"endpoint not found\"}}");
        }
    } else {
        send_json(s, fd, 404, "Not Found", req_id, "{\"error\":{\"message\":\"endpoint not found\"}}");
    }
    free(buf);
    close(fd);
    return NULL;
}

static void load_keys(srv_t* s, const char* csv, int scope, const char* prefix) {
    if (!csv || !csv[0]) return;
    const char* p = csv;
    int idx = 0;
    while (*p && s->n_keys < MAX_KEYS) {
        const char* c = strchr(p, ',');
        size_t len = c ? (size_t)(c - p) : strlen(p);
        if (len > 0 && len < sizeof(s->keys[0].key)) {
            key_slot_t* ks = &s->keys[s->n_keys];
            memcpy(ks->key, p, len); ks->key[len] = '\0';
            ks->scope = scope;
            snprintf(ks->label, sizeof(ks->label), "%s-%d", prefix, ++idx);
            ks->win_start_ms = now_ms();
            s->n_keys++;
            if (scope & (SCOPE_INFER | SCOPE_ADMIN)) s->auth_required = 1;
            if (scope & SCOPE_METRICS) s->metrics_auth_required = 1;
        }
        if (!c) break;
        p = c + 1;
    }
}

int main(int argc, char** argv) {
    helix_server_cfg_t cfg = {
        .bind_host = "127.0.0.1", .port = 8080, .model_id = "helix-qwen3",
        .n_threads = 2, .ctx_size = 2048, .max_tokens_cap = 512,
        .max_queue = 16, .rate_limit_rpm = 60, .max_body_bytes = 262144,
        .kv_type = HELIX_KV_F16, .attn_mode = HELIX_ATTN_ONLINE
    };
    cfg.api_keys_csv = getenv("HELIX_API_KEYS");
    cfg.admin_keys_csv = getenv("HELIX_ADMIN_KEYS");
    cfg.metrics_keys_csv = getenv("HELIX_METRICS_KEYS");
    cfg.cors_origin = getenv("HELIX_CORS_ORIGIN");

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) cfg.model_path = argv[++i];
        else if (strcmp(argv[i], "--model-id") == 0 && i + 1 < argc) cfg.model_id = argv[++i];
        else if (strcmp(argv[i], "--host") == 0 && i + 1 < argc) cfg.bind_host = argv[++i];
        else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) cfg.port = atoi(argv[++i]);
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) cfg.n_threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ctx-size") == 0 && i + 1 < argc) cfg.ctx_size = atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) cfg.max_tokens_cap = atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-queue") == 0 && i + 1 < argc) cfg.max_queue = atoi(argv[++i]);
        else if (strcmp(argv[i], "--rate-limit-rpm") == 0 && i + 1 < argc) cfg.rate_limit_rpm = atoi(argv[++i]);
        else if (strcmp(argv[i], "--api-keys") == 0 && i + 1 < argc) cfg.api_keys_csv = argv[++i];
        else if (strcmp(argv[i], "--admin-keys") == 0 && i + 1 < argc) cfg.admin_keys_csv = argv[++i];
        else if (strcmp(argv[i], "--metrics-keys") == 0 && i + 1 < argc) cfg.metrics_keys_csv = argv[++i];
        else if (strcmp(argv[i], "--cors-origin") == 0 && i + 1 < argc) cfg.cors_origin = argv[++i];
        else if (strcmp(argv[i], "--no-repack") == 0) cfg.disable_repack = 1;
        else if (strcmp(argv[i], "--help") == 0) {
            printf("helix-server --model PATH [--host 127.0.0.1] [--port 8080] [--threads 2] [--ctx-size 2048] "
                   "[--api-keys K1,K2] [--admin-keys A1] [--metrics-keys M1] [--cors-origin ORIGIN] [--rate-limit-rpm 60] [--no-repack]\n");
            return 0;
        }
    }
    if (!cfg.model_path) { fprintf(stderr, "helix-server: --model PATH is required\n"); return 1; }

    signal(SIGPIPE, SIG_IGN);
    signal(SIGINT, handle_sig);
    signal(SIGTERM, handle_sig);

    srv_t* s = (srv_t*)calloc(1, sizeof(*s));
    if (!s) return 1;
    s->cfg = cfg;
    pthread_mutex_init(&s->mu, NULL);
    pthread_mutex_init(&s->gen_mu, NULL);
    helix_cpu_detect(&s->caps);
    load_keys(s, cfg.api_keys_csv, SCOPE_INFER, "infer");
    load_keys(s, cfg.admin_keys_csv, SCOPE_INFER | SCOPE_ADMIN | SCOPE_METRICS, "admin");
    load_keys(s, cfg.metrics_keys_csv, SCOPE_METRICS, "metrics");

    char err[256] = {0};
    if (helix_runtime_create(&s->rt, err, sizeof(err)) != HELIX_OK) {
        fprintf(stderr, "runtime init failed: %s\n", err); return 1;
    }
    helix_load_opts_t lo = {
        .ctx_size = cfg.ctx_size, .n_threads = cfg.n_threads, .batch_size = 32,
        .disable_repack = cfg.disable_repack, .kv_type = cfg.kv_type, .attn_mode = cfg.attn_mode
    };
    if (helix_model_load(s->rt, cfg.model_path, &lo, &s->model, err, sizeof(err)) != HELIX_OK) {
        fprintf(stderr, "model load failed: %s\n", err); return 1;
    }
    helix_model_info(s->model, &s->minfo);
    helix_kv_pool_cfg_t kcfg = { .n_blocks = (size_t)cfg.max_queue * 2, .block_tokens = 16, .bytes_per_token = 64 };
    helix_kv_pool_create(&kcfg, &s->kv_pool);
    helix_sched_cfg_t scfg = { .max_queue = cfg.max_queue, .max_active = 1, .prefill_chunk = 32, .kv_pool = s->kv_pool };
    helix_sched_create(&scfg, &s->sched);

    int fd = socket(AF_INET, SOCK_STREAM, 0);
    int yes = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)cfg.port);
    inet_pton(AF_INET, cfg.bind_host, &addr.sin_addr);
    if (bind(fd, (struct sockaddr*)&addr, sizeof(addr)) != 0 || listen(fd, 32) != 0) {
        fprintf(stderr, "bind/listen failed on %s:%d: %s\n", cfg.bind_host, cfg.port, strerror(errno));
        return 1;
    }
    g_listen_fd = fd;
    fprintf(stderr, "{\"event\":\"startup\",\"version\":\"%s\",\"bind\":\"%s:%d\",\"model_id\":\"%s\",\"auth_required\":%s,\"backend\":\"%s\"}\n",
            HELIX_VERSION_STRING, cfg.bind_host, cfg.port, cfg.model_id,
            s->auth_required ? "true" : "false", helix_backend_name(s->caps.recommended_backend));

    while (!atomic_load(&g_stop)) {
        int cfd = accept(fd, NULL, NULL);
        if (cfd < 0) { if (atomic_load(&g_stop)) break; continue; }
        conn_arg_t* ca = (conn_arg_t*)malloc(sizeof(*ca));
        if (!ca) { close(cfd); continue; }
        ca->s = s; ca->fd = cfd;
        pthread_t th;
        if (pthread_create(&th, NULL, handle_conn, ca) == 0) pthread_detach(th);
        else { free(ca); close(cfd); }
    }
    fprintf(stderr, "{\"event\":\"shutdown\"}\n");
    helix_sched_destroy(s->sched);
    helix_kv_pool_destroy(s->kv_pool);
    helix_model_unload(s->model);
    helix_runtime_destroy(s->rt);
    pthread_mutex_destroy(&s->gen_mu);
    pthread_mutex_destroy(&s->mu);
    free(s);
    return 0;
}
