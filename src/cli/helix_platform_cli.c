#define _POSIX_C_SOURCE 200809L
#include "helix_platform_cli.h"
#include "helix/version.h"
#include "../platform/helix_client.h"
#include "../platform/helix_registry.h"
#include "../backend/backend.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

/* --------------------------------------------------------------------------
 * Tiny JSON helpers for daemon responses & request construction
 * -------------------------------------------------------------------------- */
static void jesc(const char* src, char* dst, size_t cap) {
    size_t o = 0;
    for (const char* p = src; p && *p && o + 7 < cap; p++) {
        unsigned char c = (unsigned char)*p;
        if (c == '"' || c == '\\') { dst[o++] = '\\'; dst[o++] = (char)c; }
        else if (c == '\n') { dst[o++] = '\\'; dst[o++] = 'n'; }
        else if (c == '\r') { dst[o++] = '\\'; dst[o++] = 'r'; }
        else if (c == '\t') { dst[o++] = '\\'; dst[o++] = 't'; }
        else if (c >= 0x20) dst[o++] = (char)c;
    }
    dst[o] = '\0';
}

static int jstr(const char* json, const char* key, char* out, size_t cap) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char* p = strstr(json, pat);
    if (!p) return 0;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t') p++;
    if (*p != ':') return 0;
    p++;
    while (*p == ' ' || *p == '\t') p++;
    if (*p != '"') return 0;
    p++;
    size_t n = 0;
    while (*p && *p != '"' && n + 1 < cap) {
        if (*p == '\\' && p[1]) {
            p++;
            switch (*p) {
                case 'n': out[n++] = '\n'; break;
                case 'r': out[n++] = '\r'; break;
                case 't': out[n++] = '\t'; break;
                default:  out[n++] = *p; break;
            }
            p++;
        } else out[n++] = *p++;
    }
    out[n] = '\0';
    return 1;
}

static long long ji64(const char* json, const char* key, long long def) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char* p = strstr(json, pat);
    if (!p) return def;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t') p++;
    if (*p != ':') return def;
    p++;
    while (*p == ' ' || *p == '\t') p++;
    char* end = NULL;
    long long v = strtoll(p, &end, 10);
    return end != p ? v : def;
}

static void find_server_bin(const char* argv0, char out[512]) {
    /* 1. Next to current helix executable */
    char dir[480] = {0};
    const char* slash = argv0 ? strrchr(argv0, '/') : NULL;
    if (slash) {
        size_t dl = (size_t)(slash - argv0);
        if (dl < sizeof(dir) - 1) {
            memcpy(dir, argv0, dl);
            snprintf(out, 512, "%s/helix-server", dir);
            if (access(out, X_OK) == 0) return;
        }
    }
    /* 2. /proc/self/exe sibling */
    char self[480] = {0};
    ssize_t rl = readlink("/proc/self/exe", self, sizeof(self) - 1);
    if (rl > 0) {
        self[rl] = '\0';
        char* s2 = strrchr(self, '/');
        if (s2) {
            *s2 = '\0';
            snprintf(out, 512, "%s/helix-server", self);
            if (access(out, X_OK) == 0) return;
        }
    }
    /* 3. PATH fallback */
    snprintf(out, 512, "helix-server");
}

static int start_daemon_bg(const char* argv0, const char* home, const helix_config_t* cfg) {
    if (helix_daemon_ping(cfg->host, cfg->port)) return 0; /* already running */
    char sbin[512], logp[512], port_s[16], thr_s[16], ctx_s[16], ka_s[16], mem_s[24];
    find_server_bin(argv0, sbin);
    helix_log_path(home, logp);
    snprintf(port_s, sizeof(port_s), "%d", cfg->port);
    snprintf(thr_s, sizeof(thr_s), "%d", cfg->threads);
    snprintf(ctx_s, sizeof(ctx_s), "%d", cfg->ctx_size);
    snprintf(ka_s, sizeof(ka_s), "%d", cfg->keep_alive_sec);
    snprintf(mem_s, sizeof(mem_s), "%d", cfg->memory_limit_mb);

    pid_t pid = fork();
    if (pid < 0) { perror("fork"); return 1; }
    if (pid == 0) {
        setsid();
        int lfd = open(logp, O_CREAT | O_WRONLY | O_APPEND, 0600);
        if (lfd >= 0) {
            dup2(lfd, STDOUT_FILENO);
            dup2(lfd, STDERR_FILENO);
            close(lfd);
        }
        int devnull = open("/dev/null", O_RDONLY);
        if (devnull >= 0) { dup2(devnull, STDIN_FILENO); close(devnull); }
        char* const args[] = {
            sbin, "--daemon",
            "--host", (char*)cfg->host,
            "--port", port_s,
            "--threads", thr_s,
            "--ctx-size", ctx_s,
            "--keep-alive", ka_s,
            "--memory-limit-mb", mem_s,
            NULL
        };
        execvp(sbin, args);
        _exit(127);
    }

    for (int i = 0; i < 40; i++) {
        if (helix_daemon_ping(cfg->host, cfg->port)) return 0;
        struct timespec ts = { .tv_sec = 0, .tv_nsec = 100000000L };
        nanosleep(&ts, NULL);
    }
    fprintf(stderr, "error: daemon did not become ready on %s:%d (check %s)\n", cfg->host, cfg->port, logp);
    return 1;
}

static int stop_daemon(const char* home, const helix_config_t* cfg) {
    char pidp[512];
    helix_pid_path(home, pidp);
    FILE* f = fopen(pidp, "r");
    if (!f) {
        if (!helix_daemon_ping(cfg->host, cfg->port)) {
            printf("helix daemon is not running\n");
            return 0;
        }
        fprintf(stderr, "error: daemon responds on %s:%d but PID file %s not found\n", cfg->host, cfg->port, pidp);
        return 1;
    }
    long pid = 0;
    if (fscanf(f, "%ld", &pid) != 1 || pid <= 0) { fclose(f); return 1; }
    fclose(f);
    if (kill((pid_t)pid, SIGTERM) != 0) {
        if (errno == ESRCH) { unlink(pidp); printf("stale PID removed; daemon not running\n"); return 0; }
        fprintf(stderr, "error: failed to stop PID %ld: %s\n", pid, strerror(errno));
        return 1;
    }
    for (int i = 0; i < 50; i++) {
        if (kill((pid_t)pid, 0) != 0 && errno == ESRCH) break;
        struct timespec ts = { .tv_sec = 0, .tv_nsec = 100000000L };
        nanosleep(&ts, NULL);
    }
    printf("helix daemon stopped (pid=%ld)\n", pid);
    return 0;
}

static int daemon_model_in_use(const helix_config_t* cfg, const char* name) {
    helix_http_resp_t r;
    if (helix_http_request(cfg->host, cfg->port, "GET", "/api/ps", cfg->api_key, NULL, 2, &r) != 0) return 0;
    int used = (r.status_code == 200 && r.body && strstr(r.body, name) != NULL);
    helix_http_resp_free(&r);
    return used;
}

static void fmt_bytes(uint64_t b, char out[32]) {
    if (b >= (1ULL << 30)) snprintf(out, 32, "%.2f GiB", (double)b / (double)(1ULL << 30));
    else if (b >= (1ULL << 20)) snprintf(out, 32, "%.1f MiB", (double)b / (double)(1ULL << 20));
    else snprintf(out, 32, "%.1f KiB", (double)b / 1024.0);
}

static int cmd_list(const char* home) {
    helix_manifest_t* arr = NULL; size_t n = 0;
    helix_registry_list(home, &arr, &n);
    if (n == 0) {
        printf("No models installed in %s/models\n\n", home);
        printf("Verified catalog:\n");
        const helix_catalog_entry_t* cat = NULL;
        size_t nc = helix_catalog_list(&cat);
        for (size_t i = 0; i < nc; i++) {
            char sz[32]; fmt_bytes(cat[i].approx_bytes, sz);
            printf("  %-14s %-8s %-10s  %s\n", cat[i].name, cat[i].quant, sz, cat[i].notes);
        }
        printf("\nRegister a local GGUF: helix create qwen3:0.6b --from /path/to/model.gguf\n");
        printf("Download from catalog: helix pull qwen3:0.6b\n");
        return 0;
    }
    printf("%-18s %-16s %-10s %-8s %-8s\n", "NAME", "ID", "SIZE", "ARCH", "QUANT");
    for (size_t i = 0; i < n; i++) {
        char sz[32]; fmt_bytes(arr[i].size_bytes, sz);
        const char* id = (strncmp(arr[i].digest, "sha256:", 7) == 0) ? arr[i].digest + 7 : arr[i].digest;
        printf("%-18s %.12s     %-10s %-8s %-8s\n", arr[i].name, id, sz, arr[i].arch, arr[i].quant_hint);
    }
    char tot[32]; fmt_bytes(helix_registry_total_bytes(home), tot);
    printf("\nTotal blob storage: %s\n", tot);
    free(arr);
    return 0;
}

static int cmd_show(const char* home, const char* name) {
    helix_manifest_t m;
    if (helix_registry_get(home, name, &m) != HELIX_OK) {
        fprintf(stderr, "error: model '%s' not found\n", name);
        return 1;
    }
    char sz[32]; fmt_bytes(m.size_bytes, sz);
    printf("Model:          %s\n", m.name);
    printf("Schema version: %d\n", m.schema_version);
    printf("Digest:         %s\n", m.digest);
    printf("Size:           %s (%llu bytes)\n", sz, (unsigned long long)m.size_bytes);
    printf("Architecture:   %s\n", m.arch);
    printf("Quantization:   %s\n", m.quant_hint);
    printf("Context length: %u\n", m.context_length);
    printf("Vocab size:     %u\n", m.vocab_size);
    printf("Source:         %s\n", m.source);
    return 0;
}

static int cmd_ps(const helix_config_t* cfg) {
    helix_http_resp_t r;
    if (helix_http_request(cfg->host, cfg->port, "GET", "/api/ps", cfg->api_key, NULL, 3, &r) != 0) {
        fprintf(stderr, "helix daemon is not running on %s:%d\n", cfg->host, cfg->port);
        return 1;
    }
    if (r.status_code != 200 || !r.body) {
        fprintf(stderr, "error: HTTP %d from /api/ps\n", r.status_code);
        helix_http_resp_free(&r);
        return 1;
    }
    if (strstr(r.body, "\"models\":[]")) {
        printf("No models currently loaded.\n");
        helix_http_resp_free(&r);
        return 0;
    }
    char name[128] = {0}, state[32] = {0}, backend[32] = {0};
    jstr(r.body, "name", name, sizeof(name));
    jstr(r.body, "state", state, sizeof(state));
    jstr(r.body, "backend", backend, sizeof(backend));
    long long rss = ji64(r.body, "size_rss", 0);
    long long ctx = ji64(r.body, "context_length", 0);
    long long active = ji64(r.body, "active_requests", 0);
    long long ka = ji64(r.body, "keep_alive_sec", 0);
    long long reuses = ji64(r.body, "total_reuses", 0);
    char rss_s[32]; fmt_bytes((uint64_t)(rss > 0 ? rss : 0), rss_s);
    printf("%-16s %-10s %-12s %-10s %-8s %-7s %-10s\n", "NAME", "STATE", "BACKEND", "RSS", "CTX", "ACTIVE", "KEEP-ALIVE");
    printf("%-16s %-10s %-12s %-10s %-8lld %-7lld %llds (reused=%lld)\n",
           name, state, backend, rss_s, ctx, active, ka, reuses);
    helix_http_resp_free(&r);
    return 0;
}

static int cmd_stop_model(const helix_config_t* cfg, const char* name) {
    char esc[256], body[320];
    jesc(name ? name : "", esc, sizeof(esc));
    snprintf(body, sizeof(body), "{\"model\":\"%s\"}", esc);
    helix_http_resp_t r;
    if (helix_http_request(cfg->host, cfg->port, "POST", "/api/stop", cfg->api_key, body, 10, &r) != 0) {
        fprintf(stderr, "helix daemon is not running on %s:%d\n", cfg->host, cfg->port);
        return 1;
    }
    if (r.status_code == 200) {
        printf("stopped %s\n", name && name[0] ? name : "(active model)");
        helix_http_resp_free(&r);
        return 0;
    }
    fprintf(stderr, "error (HTTP %d): %s\n", r.status_code, r.body ? r.body : "");
    helix_http_resp_free(&r);
    return 1;
}

/* --------------------------------------------------------------------------
 * Interactive multi-turn chat client backed by the persistent Helix daemon
 * -------------------------------------------------------------------------- */
typedef struct {
    char* text;
    size_t len;
    size_t cap;
    int stream_stdout;
} sse_acc_t;

static int chat_sse_cb(const char* data, size_t len, void* user) {
    (void)len;
    sse_acc_t* acc = (sse_acc_t*)user;
    if (strstr(data, "\"done\":true")) return 0;
    char piece[1024] = {0};
    if (jstr(data, "content", piece, sizeof(piece)) && piece[0]) {
        size_t pl = strlen(piece);
        if (acc->stream_stdout) { fwrite(piece, 1, pl, stdout); fflush(stdout); }
        if (acc->len + pl + 1 < acc->cap) {
            memcpy(acc->text + acc->len, piece, pl);
            acc->len += pl;
            acc->text[acc->len] = '\0';
        }
    }
    return 0;
}

typedef struct {
    char role[16];
    char* content;
} msg_t;

static int cmd_interactive_run(const char* argv0, const char* home, helix_config_t* cfg,
                               const char* model_name, int argc, char** argv) {
    const char* oneshot_prompt = NULL;
    int keep_alive = cfg->keep_alive_sec;
    int max_tok = 256;
    float temp = 0.0f;
    for (int i = 3; i < argc; i++) {
        if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) oneshot_prompt = argv[++i];
        else if (strcmp(argv[i], "--keep-alive") == 0 && i + 1 < argc) keep_alive = atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) max_tok = atoi(argv[++i]);
        else if (strcmp(argv[i], "--temperature") == 0 && i + 1 < argc) temp = (float)atof(argv[++i]);
    }

    helix_manifest_t man;
    if (helix_registry_get(home, model_name, &man) != HELIX_OK) {
        fprintf(stderr, "error: model '%s' is not registered locally.\n\n", model_name);
        if (helix_catalog_find(model_name))
            fprintf(stderr, "Download it with:\n  helix pull %s\n", model_name);
        fprintf(stderr, "Or register a local GGUF file:\n  helix create %s --from /path/to/model.gguf\n", model_name);
        return 1;
    }

    if (start_daemon_bg(argv0, home, cfg) != 0) return 1;

    /* Preload / warm the model cleanly and display info banner */
    if (!oneshot_prompt) {
        char sz[32]; fmt_bytes(man.size_bytes, sz);
        printf("Helix %s | model=%s (%s, %s, %s) | ctx=%d | daemon=%s:%d\n",
               HELIX_VERSION_STRING, man.name, man.arch, man.quant_hint, sz, cfg->ctx_size, cfg->host, cfg->port);
        printf("Type /help for commands, /clear to reset chat, /info for status, /save FILE, /exit to quit.\n");
    }

    msg_t hist[64];
    size_t n_hist = 0;
    int interactive = (oneshot_prompt == NULL);
    char line[4096];

    for (;;) {
        if (interactive) {
            printf("\n>>> "); fflush(stdout);
            if (!fgets(line, sizeof(line), stdin)) break;
            size_t l = strlen(line);
            while (l > 0 && (line[l - 1] == '\n' || line[l - 1] == '\r')) line[--l] = '\0';
            if (l == 0) continue;
            if (strcmp(line, "/exit") == 0 || strcmp(line, "/quit") == 0) break;
            if (strcmp(line, "/help") == 0) {
                printf("Commands: /help  /clear  /info  /save [FILE]  /exit\n");
                continue;
            }
            if (strcmp(line, "/clear") == 0) {
                for (size_t i = 0; i < n_hist; i++) free(hist[i].content);
                n_hist = 0;
                printf("[conversation cleared]\n");
                continue;
            }
            if (strcmp(line, "/info") == 0) {
                cmd_ps(cfg);
                continue;
            }
            if (strncmp(line, "/save", 5) == 0) {
                const char* fname = (line[5] == ' ' && line[6]) ? line + 6 : "helix_chat.txt";
                FILE* sf = fopen(fname, "w");
                if (!sf) { fprintf(stderr, "cannot write %s: %s\n", fname, strerror(errno)); continue; }
                for (size_t i = 0; i < n_hist; i++) fprintf(sf, "### %s\n%s\n\n", hist[i].role, hist[i].content);
                fclose(sf);
                printf("[saved %zu messages to %s]\n", n_hist, fname);
                continue;
            }
        } else {
            snprintf(line, sizeof(line), "%s", oneshot_prompt);
        }

        if (n_hist < 62) {
            snprintf(hist[n_hist].role, sizeof(hist[n_hist].role), "user");
            hist[n_hist].content = strdup(line);
            n_hist++;
        }

        /* Build JSON payload for /api/chat */
        size_t pcap = 65536;
        char* payload = (char*)calloc(1, pcap);
        size_t po = 0;
        char emod[256]; jesc(model_name, emod, sizeof(emod));
        po += (size_t)snprintf(payload + po, pcap - po,
            "{\"model\":\"%s\",\"stream\":true,\"temperature\":%.3f,\"max_tokens\":%d,\"keep_alive\":%d,\"messages\":[",
            emod, temp, max_tok, keep_alive);
        for (size_t i = 0; i < n_hist && po + 256 < pcap; i++) {
            if (i > 0) payload[po++] = ',';
            char* ec = (char*)malloc(strlen(hist[i].content) * 2 + 16);
            jesc(hist[i].content, ec, strlen(hist[i].content) * 2 + 16);
            po += (size_t)snprintf(payload + po, pcap - po, "{\"role\":\"%s\",\"content\":\"%s\"}", hist[i].role, ec);
            free(ec);
        }
        snprintf(payload + po, pcap - po, "]}");

        sse_acc_t acc = { .text = (char*)calloc(1, 32768), .len = 0, .cap = 32768, .stream_stdout = 1 };
        int status = 0;
        int rc = helix_http_post_sse(cfg->host, cfg->port, "/api/chat", cfg->api_key, payload, 120, chat_sse_cb, &acc, &status);
        free(payload);
        fputc('\n', stdout); fflush(stdout);

        if (rc != 0 || status != 200) {
            fprintf(stderr, "error: request failed (status=%d)\n", status);
            free(acc.text);
            if (!interactive) break;
            continue;
        }
        if (n_hist < 63) {
            snprintf(hist[n_hist].role, sizeof(hist[n_hist].role), "assistant");
            hist[n_hist].content = acc.text;
            n_hist++;
        } else free(acc.text);

        if (!interactive) break;
    }

    for (size_t i = 0; i < n_hist; i++) free(hist[i].content);
    if (interactive && keep_alive == 0) cmd_stop_model(cfg, model_name);
    return 0;
}

/* --------------------------------------------------------------------------
 * Dispatcher
 * -------------------------------------------------------------------------- */
int helix_platform_cli_dispatch(int argc, char** argv, int* out_rc) {
    if (argc < 2) return 0;
    const char* cmd = argv[1];

    /* Recognize platform commands; leave legacy direct `.gguf` paths untouched. */
    if (strcmp(cmd, "--version") == 0 || strcmp(cmd, "version") == 0) {
        printf("helix %s (ABI v%d)\n", HELIX_VERSION_STRING, HELIX_ABI_VERSION);
        *out_rc = 0; return 1;
    }
    if (strcmp(cmd, "run") == 0) {
        /* If argv[2] ends with .gguf or is an existing file, let legacy direct CLI run it! */
        if (argc >= 3) {
            size_t l = strlen(argv[2]);
            if ((l > 5 && strcmp(argv[2] + l - 5, ".gguf") == 0) || access(argv[2], R_OK) == 0)
                return 0;
        }
    } else if (strcmp(cmd, "list") != 0 && strcmp(cmd, "models") != 0 &&
               strcmp(cmd, "pull") != 0 && strcmp(cmd, "create") != 0 &&
               strcmp(cmd, "show") != 0 && strcmp(cmd, "rm") != 0 &&
               strcmp(cmd, "serve") != 0 && strcmp(cmd, "daemon") != 0 &&
               strcmp(cmd, "ps") != 0 && strcmp(cmd, "stop") != 0 &&
               strcmp(cmd, "status") != 0 && strcmp(cmd, "config") != 0 &&
               strcmp(cmd, "hardware") != 0 && strcmp(cmd, "backend") != 0) {
        return 0;
    }

    char home[512], err[256] = {0};
    if (helix_home_init(home, err, sizeof(err)) != HELIX_OK) {
        fprintf(stderr, "error: %s\n", err);
        *out_rc = 1; return 1;
    }
    helix_config_t cfg;
    helix_config_load(home, &cfg);

    if (strcmp(cmd, "list") == 0 || strcmp(cmd, "models") == 0) {
        *out_rc = cmd_list(home); return 1;
    }
    if (strcmp(cmd, "show") == 0) {
        if (argc < 3) { fprintf(stderr, "usage: helix show MODEL\n"); *out_rc = 1; return 1; }
        *out_rc = cmd_show(home, argv[2]); return 1;
    }
    if (strcmp(cmd, "ps") == 0) {
        *out_rc = cmd_ps(&cfg); return 1;
    }
    if (strcmp(cmd, "hardware") == 0 || strcmp(cmd, "backend") == 0) {
        helix_bk_info_t devs[8];
        size_t nd = helix_bk_discover(devs, 8);
        int details = 0;
        for (int i = 2; i < argc; i++) if (strcmp(argv[i], "--details") == 0) details = 1;
        if (strcmp(cmd, "backend") == 0 && argc >= 3 && strcmp(argv[2], "list") == 0) {
            printf("%-10s %-10s %-8s %-36s %s\n", "BACKEND", "AVAILABLE", "TYPE", "DEVICE", "MEMORY");
            for (size_t i = 0; i < nd; i++) {
                char ms[32]; fmt_bytes(devs[i].mem_total_bytes, ms);
                const char* dt = devs[i].dev_type == HELIX_DEV_DGPU ? "dGPU" :
                                 (devs[i].dev_type == HELIX_DEV_IGPU ? "iGPU" : "CPU");
                printf("%-10s %-10s %-8s %-36s %s%s\n",
                       devs[i].name, devs[i].available ? "yes" : "no", dt,
                       devs[i].device_name, devs[i].mem_total_bytes ? ms : "-",
                       devs[i].mem_is_shared ? " (shared)" : "");
            }
            *out_rc = 0; return 1;
        }
        char reason[256] = {0};
        helix_bk_id_t sel = helix_bk_select_auto(0, reason, sizeof(reason));
        helix_cpu_caps_t cc; helix_cpu_detect(&cc);
        printf("Helix Hardware Report\n\n");
        printf("CPU:\n  %s\n  Arch: %s | Threads: %d\n  AVX2: %s | AVX-512 VNNI: %s\n\n",
               devs[0].device_name, cc.arch, cc.n_cpus,
               cc.has_avx2 ? "supported" : "no", cc.has_avx512_vnni ? "supported" : "no");
        printf("GPU / Accelerators:\n");
        for (size_t i = 1; i < nd; i++) {
            char ms[32]; fmt_bytes(devs[i].mem_total_bytes, ms);
            printf("  [%s] %s | available=%s%s%s\n",
                   devs[i].name, devs[i].device_name,
                   devs[i].available ? "yes" : "no",
                   devs[i].mem_total_bytes ? " | heap=" : "",
                   devs[i].mem_total_bytes ? ms : "");
            if (details) printf("      driver: %s\n      note:   %s\n", devs[i].driver_info, devs[i].reason);
        }
        printf("\nSelected backend: %s\nReason: %s\n", helix_bk_name(sel), reason);
        *out_rc = 0; return 1;
    }
    if (strcmp(cmd, "status") == 0) {
        int up = helix_daemon_ping(cfg.host, cfg.port);
        printf("daemon: %s (%s:%d)\n", up ? "running" : "stopped", cfg.host, cfg.port);
        printf("home:   %s\n", home);
        for (int i = 2; i < argc; i++) {
            if (strcmp(argv[i], "--hardware") == 0) {
                char reason[256] = {0};
                helix_bk_id_t sel = helix_bk_select_auto(0, reason, sizeof(reason));
                printf("backend: %s (%s)\n", helix_bk_name(sel), reason);
            }
        }
        if (up) cmd_ps(&cfg);
        *out_rc = up ? 0 : 1; return 1;
    }
    if (strcmp(cmd, "stop") == 0) {
        *out_rc = cmd_stop_model(&cfg, argc >= 3 ? argv[2] : NULL); return 1;
    }
    if (strcmp(cmd, "rm") == 0) {
        if (argc < 3) { fprintf(stderr, "usage: helix rm MODEL\n"); *out_rc = 1; return 1; }
        if (daemon_model_in_use(&cfg, argv[2])) {
            fprintf(stderr, "error: model '%s' is currently loaded in the daemon. Stop it first: helix stop %s\n", argv[2], argv[2]);
            *out_rc = 1; return 1;
        }
        if (helix_registry_rm(home, argv[2], 1, err, sizeof(err)) != HELIX_OK) {
            fprintf(stderr, "error: %s\n", err);
            *out_rc = 1; return 1;
        }
        printf("removed %s\n", argv[2]);
        *out_rc = 0; return 1;
    }
    if (strcmp(cmd, "create") == 0) {
        if (argc < 3) { fprintf(stderr, "usage: helix create NAME --from /path/to/model.gguf\n"); *out_rc = 1; return 1; }
        const char* src = NULL;
        for (int i = 3; i < argc; i++) {
            if (strcmp(argv[i], "--from") == 0 && i + 1 < argc) src = argv[++i];
        }
        if (!src) { fprintf(stderr, "error: --from /path/to/model.gguf is required\n"); *out_rc = 1; return 1; }
        helix_manifest_t m;
        if (helix_registry_create(home, argv[2], src, "local-create", 0, &m, err, sizeof(err)) != HELIX_OK) {
            fprintf(stderr, "error: %s\n", err);
            *out_rc = 1; return 1;
        }
        char sz[32]; fmt_bytes(m.size_bytes, sz);
        printf("registered %s (%s, %s, %.19s)\n", m.name, sz, m.arch, m.digest);
        *out_rc = 0; return 1;
    }
    if (strcmp(cmd, "pull") == 0) {
        if (argc < 3) { fprintf(stderr, "usage: helix pull MODEL [--url URL] [--sha256 HEX]\n"); *out_rc = 1; return 1; }
        const char* url = NULL; const char* sha = NULL;
        for (int i = 3; i < argc; i++) {
            if (strcmp(argv[i], "--url") == 0 && i + 1 < argc) url = argv[++i];
            else if (strcmp(argv[i], "--sha256") == 0 && i + 1 < argc) sha = argv[++i];
        }
        printf("pulling %s...\n", argv[2]); fflush(stdout);
        helix_manifest_t m;
        if (helix_registry_pull(home, argv[2], url, sha, &m, err, sizeof(err)) != HELIX_OK) {
            fprintf(stderr, "error: %s\n", err);
            *out_rc = 1; return 1;
        }
        char sz[32]; fmt_bytes(m.size_bytes, sz);
        printf("ready: %s (%s, %s, %.19s)\n", m.name, sz, m.arch, m.digest);
        *out_rc = 0; return 1;
    }
    if (strcmp(cmd, "config") == 0) {
        if (argc >= 5 && strcmp(argv[2], "set") == 0) {
            const char* k = strcmp(argv[3], "memory_limit") == 0 ? "memory_limit_mb" : argv[3];
            if (helix_config_set_kv(&cfg, k, argv[4], err, sizeof(err)) != HELIX_OK ||
                helix_config_save(home, &cfg) != HELIX_OK) {
                fprintf(stderr, "error: %s\n", err[0] ? err : "failed to save config");
                *out_rc = 1; return 1;
            }
            printf("set %s = %s\n", k, argv[4]);
            *out_rc = 0; return 1;
        }
        printf("schema_version:  %d\n", cfg.schema_version);
        printf("helix_home:      %s\n", home);
        printf("host:            %s\n", cfg.host);
        printf("port:            %d\n", cfg.port);
        printf("default_model:   %s\n", cfg.default_model);
        printf("ctx_size:        %d\n", cfg.ctx_size);
        printf("threads:         %d\n", cfg.threads);
        printf("keep_alive_sec:  %d\n", cfg.keep_alive_sec);
        printf("memory_limit_mb: %d\n", cfg.memory_limit_mb);
        printf("log_level:       %s\n", cfg.log_level);
        printf("api_key:         %s\n", cfg.api_key[0] ? "(configured)" : "(none)");
        printf("cors_origin:     %s\n", cfg.cors_origin[0] ? cfg.cors_origin : "(disabled)");
        *out_rc = 0; return 1;
    }
    if (strcmp(cmd, "serve") == 0) {
        int foreground = 0;
        for (int i = 2; i < argc; i++) {
            if (strcmp(argv[i], "--foreground") == 0) foreground = 1;
            else if (strcmp(argv[i], "--host") == 0 && i + 1 < argc) snprintf(cfg.host, sizeof(cfg.host), "%s", argv[++i]);
            else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) cfg.port = atoi(argv[++i]);
            else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) cfg.threads = atoi(argv[++i]);
            else if (strcmp(argv[i], "--ctx-size") == 0 && i + 1 < argc) cfg.ctx_size = atoi(argv[++i]);
            else if (strcmp(argv[i], "--keep-alive") == 0 && i + 1 < argc) cfg.keep_alive_sec = atoi(argv[++i]);
            else if (strcmp(argv[i], "--memory-limit-mb") == 0 && i + 1 < argc) cfg.memory_limit_mb = atoi(argv[++i]);
        }
        if (foreground) {
            char sbin[512], port_s[16], thr_s[16], ctx_s[16], ka_s[16], mem_s[24];
            find_server_bin(argv[0], sbin);
            snprintf(port_s, sizeof(port_s), "%d", cfg.port);
            snprintf(thr_s, sizeof(thr_s), "%d", cfg.threads);
            snprintf(ctx_s, sizeof(ctx_s), "%d", cfg.ctx_size);
            snprintf(ka_s, sizeof(ka_s), "%d", cfg.keep_alive_sec);
            snprintf(mem_s, sizeof(mem_s), "%d", cfg.memory_limit_mb);
            char* const args[] = { sbin, "--daemon", "--host", cfg.host, "--port", port_s,
                                   "--threads", thr_s, "--ctx-size", ctx_s,
                                   "--keep-alive", ka_s, "--memory-limit-mb", mem_s, NULL };
            execvp(sbin, args);
            perror("execvp helix-server");
            *out_rc = 1; return 1;
        }
        int rc = start_daemon_bg(argv[0], home, &cfg);
        if (rc == 0) printf("helix daemon listening on http://%s:%d\n", cfg.host, cfg.port);
        *out_rc = rc; return 1;
    }
    if (strcmp(cmd, "daemon") == 0) {
        const char* sub = argc >= 3 ? argv[2] : "status";
        if (strcmp(sub, "start") == 0) {
            int rc = start_daemon_bg(argv[0], home, &cfg);
            if (rc == 0) printf("helix daemon listening on http://%s:%d\n", cfg.host, cfg.port);
            *out_rc = rc; return 1;
        }
        if (strcmp(sub, "stop") == 0) { *out_rc = stop_daemon(home, &cfg); return 1; }
        int up = helix_daemon_ping(cfg.host, cfg.port);
        printf("helix daemon: %s (%s:%d)\n", up ? "running" : "stopped", cfg.host, cfg.port);
        if (up) cmd_ps(&cfg);
        *out_rc = up ? 0 : 1; return 1;
    }
    if (strcmp(cmd, "run") == 0) {
        if (argc < 3) { fprintf(stderr, "usage: helix run MODEL [--backend auto|cpu|vulkan|cuda] [--low-memory] [--prompt TEXT]\n"); *out_rc = 1; return 1; }
        int low_mem = 0;
        const char* req_bk = NULL;
        for (int i = 3; i < argc; i++) {
            if (strcmp(argv[i], "--low-memory") == 0) low_mem = 1;
            else if (strcmp(argv[i], "--backend") == 0 && i + 1 < argc) req_bk = argv[++i];
        }
        if (req_bk) {
            helix_bk_id_t bid = helix_bk_parse(req_bk);
            if ((int)bid < 0) {
                fprintf(stderr, "error: unknown backend '%s' (valid: auto|cpu|vulkan|cuda|rocm|intel)\n", req_bk);
                *out_rc = 1; return 1;
            }
            if (bid != HELIX_BK_AUTO) {
                helix_bk_info_t bi;
                helix_bk_get_info(bid, &bi);
                if (!bi.available) {
                    fprintf(stderr, "error: backend '%s' is not available on this host: %s\n", req_bk, bi.reason);
                    *out_rc = 1; return 1;
                }
                if (bid == HELIX_BK_VULKAN || bid == HELIX_BK_INTEL) {
                    printf("[backend] requested %s (%s): note that full quantized Qwen3 transformer execution stays on hybrid CPU p16 kernels; Vulkan GPU compute executes F32 GEMM/SiLU kernels.\n",
                           req_bk, bi.device_name);
                }
            }
        }
        if (low_mem) {
            if (cfg.ctx_size > 1024) cfg.ctx_size = 1024;
            if (cfg.keep_alive_sec > 60) cfg.keep_alive_sec = 60;
            if (cfg.memory_limit_mb == 0) cfg.memory_limit_mb = 2048;
            printf("[low-memory] ctx=%d keep_alive=%ds memory_limit=%d MiB\n",
                   cfg.ctx_size, cfg.keep_alive_sec, cfg.memory_limit_mb);
        }
        *out_rc = cmd_interactive_run(argv[0], home, &cfg, argv[2], argc, argv);
        return 1;
    }
    return 0;
}
