#define _POSIX_C_SOURCE 200809L
#include "helix_registry.h"
#include "bdna_gguf.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

/* --------------------------------------------------------------------------
 * Pure C17 FIPS 180-4 SHA-256
 * -------------------------------------------------------------------------- */
typedef struct {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t data[64];
    size_t datalen;
} sha256_ctx_t;

static const uint32_t SHA_K[64] = {
    0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
    0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
    0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
    0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
    0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
    0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
    0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
    0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
};

#define ROR32(x, n) (((x) >> (n)) | ((x) << (32 - (n))))

static void sha256_transform(sha256_ctx_t* c, const uint8_t d[64]) {
    uint32_t m[64];
    for (int i = 0, j = 0; i < 16; i++, j += 4)
        m[i] = ((uint32_t)d[j] << 24) | ((uint32_t)d[j+1] << 16) | ((uint32_t)d[j+2] << 8) | (uint32_t)d[j+3];
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = ROR32(m[i-15], 7) ^ ROR32(m[i-15], 18) ^ (m[i-15] >> 3);
        uint32_t s1 = ROR32(m[i-2], 17) ^ ROR32(m[i-2], 19) ^ (m[i-2] >> 10);
        m[i] = m[i-16] + s0 + m[i-7] + s1;
    }
    uint32_t a=c->state[0], b=c->state[1], cc=c->state[2], dd=c->state[3];
    uint32_t e=c->state[4], f=c->state[5], g=c->state[6], h=c->state[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = ROR32(e, 6) ^ ROR32(e, 11) ^ ROR32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + SHA_K[i] + m[i];
        uint32_t S0 = ROR32(a, 2) ^ ROR32(a, 13) ^ ROR32(a, 22);
        uint32_t maj = (a & b) ^ (a & cc) ^ (b & cc);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = dd + t1; dd = cc; cc = b; b = a; a = t1 + t2;
    }
    c->state[0]+=a; c->state[1]+=b; c->state[2]+=cc; c->state[3]+=dd;
    c->state[4]+=e; c->state[5]+=f; c->state[6]+=g; c->state[7]+=h;
}

static void sha256_init(sha256_ctx_t* c) {
    c->datalen = 0; c->bitlen = 0;
    c->state[0]=0x6a09e667u; c->state[1]=0xbb67ae85u; c->state[2]=0x3c6ef372u; c->state[3]=0xa54ff53au;
    c->state[4]=0x510e527fu; c->state[5]=0x9b05688cu; c->state[6]=0x1f83d9abu; c->state[7]=0x5be0cd19u;
}

static void sha256_update(sha256_ctx_t* c, const uint8_t* data, size_t len) {
    for (size_t i = 0; i < len; i++) {
        c->data[c->datalen++] = data[i];
        if (c->datalen == 64) {
            sha256_transform(c, c->data);
            c->bitlen += 512;
            c->datalen = 0;
        }
    }
}

static void sha256_final_hex(sha256_ctx_t* c, char out_hex[65]) {
    size_t i = c->datalen;
    c->data[i++] = 0x80;
    if (i > 56) {
        while (i < 64) c->data[i++] = 0;
        sha256_transform(c, c->data);
        i = 0;
    }
    while (i < 56) c->data[i++] = 0;
    c->bitlen += (uint64_t)c->datalen * 8ULL;
    for (int k = 0; k < 8; k++) c->data[63 - k] = (uint8_t)(c->bitlen >> (k * 8));
    sha256_transform(c, c->data);
    static const char hex[] = "0123456789abcdef";
    for (int w = 0; w < 8; w++) {
        for (int b = 3; b >= 0; b--) {
            uint8_t byte = (uint8_t)(c->state[w] >> (b * 8));
            *out_hex++ = hex[byte >> 4];
            *out_hex++ = hex[byte & 0xf];
        }
    }
    *out_hex = '\0';
}

void helix_sha256_bytes(const void* data, size_t len, char out_hex[65]) {
    sha256_ctx_t c; sha256_init(&c);
    if (data && len) sha256_update(&c, (const uint8_t*)data, len);
    sha256_final_hex(&c, out_hex);
}

helix_status_t helix_sha256_file(const char* path, char out_hex[65], uint64_t* out_size) {
    if (!path || !out_hex) return HELIX_ERR_INVALID;
    FILE* f = fopen(path, "rb");
    if (!f) return HELIX_ERR_IO;
    uint8_t* buf = (uint8_t*)malloc(1 << 20);
    if (!buf) { fclose(f); return HELIX_ERR_NOMEM; }
    sha256_ctx_t c; sha256_init(&c);
    uint64_t total = 0;
    size_t n;
    while ((n = fread(buf, 1, 1 << 20, f)) > 0) {
        sha256_update(&c, buf, n);
        total += n;
    }
    int ferr = ferror(f);
    fclose(f);
    free(buf);
    if (ferr) return HELIX_ERR_IO;
    sha256_final_hex(&c, out_hex);
    if (out_size) *out_size = total;
    return HELIX_OK;
}

/* --------------------------------------------------------------------------
 * Small JSON helpers (dependency-free, safe bounds)
 * -------------------------------------------------------------------------- */
static const char* jskip(const char* p) {
    while (p && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    return p;
}

static int jget_str(const char* json, const char* key, char* out, size_t cap) {
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char* p = strstr(json, pat);
    if (!p) return 0;
    p = jskip(p + strlen(pat));
    if (*p != ':') return 0;
    p = jskip(p + 1);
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

static int64_t jget_i64(const char* json, const char* key, int64_t def) {
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char* p = strstr(json, pat);
    if (!p) return def;
    p = jskip(p + strlen(pat));
    if (*p != ':') return def;
    p = jskip(p + 1);
    char* end = NULL;
    long long v = strtoll(p, &end, 10);
    return end != p ? (int64_t)v : def;
}

static void jescape(const char* src, char* dst, size_t cap) {
    size_t o = 0;
    for (const char* p = src; p && *p && o + 6 < cap; p++) {
        unsigned char ch = (unsigned char)*p;
        if (ch == '"' || ch == '\\') { dst[o++] = '\\'; dst[o++] = (char)ch; }
        else if (ch == '\n') { dst[o++] = '\\'; dst[o++] = 'n'; }
        else if (ch == '\r') { dst[o++] = '\\'; dst[o++] = 'r'; }
        else if (ch == '\t') { dst[o++] = '\\'; dst[o++] = 't'; }
        else if (ch >= 0x20) dst[o++] = (char)ch;
    }
    dst[o] = '\0';
}

static int mkdir_p(const char* path, mode_t mode) {
    char tmp[512];
    snprintf(tmp, sizeof(tmp), "%s", path);
    size_t len = strlen(tmp);
    if (len == 0) return -1;
    if (len > 1 && tmp[len - 1] == '/') tmp[len - 1] = '\0';
    for (char* p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            if (mkdir(tmp, mode) != 0 && errno != EEXIST) return -1;
            *p = '/';
        }
    }
    return (mkdir(tmp, mode) == 0 || errno == EEXIST) ? 0 : -1;
}

static char* read_file_all(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    if (sz < 0 || sz > 1024 * 1024) { fclose(f); return NULL; }
    fseek(f, 0, SEEK_SET);
    char* buf = (char*)calloc(1, (size_t)sz + 1);
    if (!buf) { fclose(f); return NULL; }
    size_t rd = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    buf[rd] = '\0';
    return buf;
}

static helix_status_t write_file_atomic(const char* path, const char* data, size_t len) {
    char tmp[600];
    snprintf(tmp, sizeof(tmp), "%s.tmp.%ld", path, (long)getpid());
    FILE* f = fopen(tmp, "wb");
    if (!f) return HELIX_ERR_IO;
    if (fwrite(data, 1, len, f) != len || fflush(f) != 0) {
        fclose(f); unlink(tmp); return HELIX_ERR_IO;
    }
    fclose(f);
    if (rename(tmp, path) != 0) { unlink(tmp); return HELIX_ERR_IO; }
    return HELIX_OK;
}

/* --------------------------------------------------------------------------
 * Safe naming & directory layout
 * -------------------------------------------------------------------------- */
int helix_model_name_valid(const char* name) {
    if (!name || !name[0] || strlen(name) > 100) return 0;
    if (name[0] == '.' || name[0] == '-') return 0;
    if (strstr(name, "..") != NULL) return 0;
    for (const unsigned char* p = (const unsigned char*)name; *p; p++) {
        if (!(isalnum(*p) || *p == '.' || *p == '_' || *p == '-' || *p == ':'))
            return 0;
    }
    return 1;
}

void helix_model_name_to_file(const char* name, char* out, size_t cap) {
    size_t i = 0;
    for (; name && name[i] && i + 1 < cap; i++)
        out[i] = (name[i] == ':') ? '_' : name[i];
    out[i] = '\0';
}

helix_status_t helix_home_init(char out_home[512], char* err, size_t err_cap) {
    const char* env = getenv("HELIX_HOME");
    if (env && env[0]) {
        snprintf(out_home, 512, "%s", env);
    } else {
        const char* home = getenv("HOME");
        if (!home || !home[0]) {
            if (err && err_cap) snprintf(err, err_cap, "HOME and HELIX_HOME are unset");
            return HELIX_ERR_IO;
        }
        snprintf(out_home, 512, "%s/.helix", home);
    }
    const char* subs[] = { "models", "manifests", "blobs", "logs", "cache", "config", "run" };
    if (mkdir_p(out_home, 0700) != 0) {
        if (err && err_cap) snprintf(err, err_cap, "cannot create %s: %s", out_home, strerror(errno));
        return HELIX_ERR_IO;
    }
    char sub[600];
    for (size_t i = 0; i < sizeof(subs) / sizeof(subs[0]); i++) {
        snprintf(sub, sizeof(sub), "%s/%s", out_home, subs[i]);
        if (mkdir_p(sub, 0700) != 0) {
            if (err && err_cap) snprintf(err, err_cap, "cannot create %s: %s", sub, strerror(errno));
            return HELIX_ERR_IO;
        }
    }
    return HELIX_OK;
}

void helix_pid_path(const char* home, char out[512])  { snprintf(out, 512, "%s/run/helixd.pid", home); }
void helix_lock_path(const char* home, char out[512]) { snprintf(out, 512, "%s/run/helixd.lock", home); }
void helix_log_path(const char* home, char out[512])  { snprintf(out, 512, "%s/logs/helixd.log", home); }

/* --------------------------------------------------------------------------
 * Configuration (~/.helix/config/config.json)
 * -------------------------------------------------------------------------- */
void helix_config_defaults(helix_config_t* cfg, const char* home) {
    memset(cfg, 0, sizeof(*cfg));
    cfg->schema_version = HELIX_CONFIG_SCHEMA_VERSION;
    snprintf(cfg->host, sizeof(cfg->host), "127.0.0.1");
    cfg->port = HELIX_DEFAULT_PORT;
    snprintf(cfg->default_model, sizeof(cfg->default_model), "qwen3:0.6b");
    cfg->ctx_size = 2048;
    cfg->threads = 4;
    snprintf(cfg->helix_home, sizeof(cfg->helix_home), "%s", home ? home : "");
    cfg->keep_alive_sec = 300;
    cfg->memory_limit_mb = 0;
    snprintf(cfg->log_level, sizeof(cfg->log_level), "info");
}

helix_status_t helix_config_load(const char* home, helix_config_t* cfg) {
    helix_config_defaults(cfg, home);
    char path[600];
    snprintf(path, sizeof(path), "%s/config/config.json", home);
    char* text = read_file_all(path);
    if (!text) return HELIX_OK; /* defaults */
    cfg->schema_version = (int)jget_i64(text, "schema_version", HELIX_CONFIG_SCHEMA_VERSION);
    jget_str(text, "host", cfg->host, sizeof(cfg->host));
    cfg->port = (int)jget_i64(text, "port", cfg->port);
    jget_str(text, "default_model", cfg->default_model, sizeof(cfg->default_model));
    cfg->ctx_size = (int)jget_i64(text, "ctx_size", cfg->ctx_size);
    cfg->threads = (int)jget_i64(text, "threads", cfg->threads);
    cfg->keep_alive_sec = (int)jget_i64(text, "keep_alive_sec", cfg->keep_alive_sec);
    cfg->memory_limit_mb = (int)jget_i64(text, "memory_limit_mb", cfg->memory_limit_mb);
    jget_str(text, "log_level", cfg->log_level, sizeof(cfg->log_level));
    jget_str(text, "api_key", cfg->api_key, sizeof(cfg->api_key));
    jget_str(text, "cors_origin", cfg->cors_origin, sizeof(cfg->cors_origin));
    free(text);
    return HELIX_OK;
}

helix_status_t helix_config_save(const char* home, const helix_config_t* cfg) {
    char path[600], eh[128], em[256], el[32], ea[256], ec[512], out[2048];
    snprintf(path, sizeof(path), "%s/config/config.json", home);
    jescape(cfg->host, eh, sizeof(eh));
    jescape(cfg->default_model, em, sizeof(em));
    jescape(cfg->log_level, el, sizeof(el));
    jescape(cfg->api_key, ea, sizeof(ea));
    jescape(cfg->cors_origin, ec, sizeof(ec));
    int n = snprintf(out, sizeof(out),
        "{\n"
        "  \"schema_version\": %d,\n"
        "  \"host\": \"%s\",\n"
        "  \"port\": %d,\n"
        "  \"default_model\": \"%s\",\n"
        "  \"ctx_size\": %d,\n"
        "  \"threads\": %d,\n"
        "  \"keep_alive_sec\": %d,\n"
        "  \"memory_limit_mb\": %d,\n"
        "  \"log_level\": \"%s\",\n"
        "  \"api_key\": \"%s\",\n"
        "  \"cors_origin\": \"%s\"\n"
        "}\n",
        HELIX_CONFIG_SCHEMA_VERSION, eh, cfg->port, em,
        cfg->ctx_size, cfg->threads, cfg->keep_alive_sec,
        cfg->memory_limit_mb, el, ea, ec);
    if (n <= 0 || (size_t)n >= sizeof(out)) return HELIX_ERR_OVERFLOW;
    return write_file_atomic(path, out, (size_t)n);
}

helix_status_t helix_config_set_kv(helix_config_t* cfg, const char* key, const char* val,
                                   char* err, size_t err_cap) {
    if (!cfg || !key || !val) return HELIX_ERR_INVALID;
    if (strcmp(key, "host") == 0) snprintf(cfg->host, sizeof(cfg->host), "%s", val);
    else if (strcmp(key, "port") == 0) {
        int p = atoi(val);
        if (p < 1 || p > 65535) { if (err && err_cap) snprintf(err, err_cap, "port must be 1..65535"); return HELIX_ERR_INVALID; }
        cfg->port = p;
    } else if (strcmp(key, "default_model") == 0) snprintf(cfg->default_model, sizeof(cfg->default_model), "%s", val);
    else if (strcmp(key, "ctx_size") == 0) {
        int c = atoi(val);
        if (c < 64 || c > 32768) { if (err && err_cap) snprintf(err, err_cap, "ctx_size must be 64..32768"); return HELIX_ERR_INVALID; }
        cfg->ctx_size = c;
    } else if (strcmp(key, "threads") == 0) {
        int t = atoi(val);
        if (t < 1 || t > 256) { if (err && err_cap) snprintf(err, err_cap, "threads must be 1..256"); return HELIX_ERR_INVALID; }
        cfg->threads = t;
    } else if (strcmp(key, "keep_alive_sec") == 0) {
        int k = atoi(val);
        if (k < 0 || k > 86400) { if (err && err_cap) snprintf(err, err_cap, "keep_alive_sec must be 0..86400"); return HELIX_ERR_INVALID; }
        cfg->keep_alive_sec = k;
    } else if (strcmp(key, "memory_limit_mb") == 0) {
        int m = atoi(val);
        if (m < 0) { if (err && err_cap) snprintf(err, err_cap, "memory_limit_mb must be >= 0"); return HELIX_ERR_INVALID; }
        cfg->memory_limit_mb = m;
    } else if (strcmp(key, "log_level") == 0) snprintf(cfg->log_level, sizeof(cfg->log_level), "%s", val);
    else if (strcmp(key, "api_key") == 0) snprintf(cfg->api_key, sizeof(cfg->api_key), "%s", val);
    else if (strcmp(key, "cors_origin") == 0) snprintf(cfg->cors_origin, sizeof(cfg->cors_origin), "%s", val);
    else {
        if (err && err_cap) snprintf(err, err_cap, "unknown config key: %s", key);
        return HELIX_ERR_INVALID;
    }
    return HELIX_OK;
}

/* --------------------------------------------------------------------------
 * Verified Model Catalog (strictly models verified with Helix GGUF loader)
 * -------------------------------------------------------------------------- */
static const helix_catalog_entry_t g_catalog[] = {
    {
        "qwen3:0.6b",
        "https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf",
        "9acfc1e001311f34b4252001b626f2e466d592a42065f66571bff3790d4e1b14",
        "Q4_K_M",
        "Verified on Helix (Qwen3-0.6B-Q4_K_M, ~462 MiB)",
        484220320ULL
    },
    {
        "qwen3:1.7b",
        "https://huggingface.co/Qwen/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q4_K_M.gguf",
        "72c5c3cb38fa32d5256e2fe30d03e7a64c6c79e668ad84057e3bd66e250b24fb",
        "Q4_K_M",
        "Verified on Helix (Qwen3-1.7B-Q4_K_M, ~1.2 GiB)",
        1282439584ULL
    },
    {
        "qwen3:4b",
        "https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf",
        "fbe1d5edd4ce802ae3ae7c7e4ab7d09789d697fdac1fc7929f8df4ca3c41bae3",
        "Q4_K_M",
        "Verified on Helix (Qwen3-4B-Q4_K_M, ~2.4 GiB, tight on 8 GiB RAM)",
        2497280256ULL
    }
};

size_t helix_catalog_list(const helix_catalog_entry_t** out_list) {
    if (out_list) *out_list = g_catalog;
    return sizeof(g_catalog) / sizeof(g_catalog[0]);
}

const helix_catalog_entry_t* helix_catalog_find(const char* name) {
    if (!name) return NULL;
    for (size_t i = 0; i < sizeof(g_catalog) / sizeof(g_catalog[0]); i++) {
        if (strcmp(g_catalog[i].name, name) == 0) return &g_catalog[i];
    }
    return NULL;
}

/* --------------------------------------------------------------------------
 * GGUF Validation
 * -------------------------------------------------------------------------- */
helix_status_t helix_validate_gguf(const char* path, char out_arch[64],
                                   uint32_t* out_ctx, uint32_t* out_vocab,
                                   char out_quant[32], char* err, size_t err_cap) {
    bdna_gguf_t* g = NULL;
    char gerr[256] = {0};
    bdna_status_t st = bdna_gguf_open(path, &g, gerr, sizeof(gerr));
    if (st != BDNA_OK || !g) {
        if (err && err_cap) snprintf(err, err_cap, "invalid GGUF: %s", gerr[0] ? gerr : "parse error");
        return HELIX_ERR_CORRUPT;
    }
    bdna_gguf_str_t arch_s = {0};
    char arch[64] = "unknown";
    if (bdna_gguf_get_str(g, "general.architecture", &arch_s) && arch_s.ptr && arch_s.len < sizeof(arch)) {
        memcpy(arch, arch_s.ptr, (size_t)arch_s.len);
        arch[arch_s.len] = '\0';
    }
    uint32_t ctx = 0, vocab = 0;
    char ctx_k[96];
    snprintf(ctx_k, sizeof(ctx_k), "%s.context_length", arch);
    bdna_gguf_get_u32(g, ctx_k, &ctx);
    const bdna_gguf_kv_t* tk = bdna_gguf_find_kv(g, "tokenizer.ggml.tokens");
    if (tk && tk->type == BDNA_GGUF_TYPE_ARRAY) vocab = (uint32_t)tk->array_len;

    const char* quant = "unknown";
    for (uint64_t i = 0; i < g->tensor_count; i++) {
        if (g->tensors[i].type == BDNA_GGML_TYPE_Q4_K) { quant = "Q4_K_M"; break; }
        if (g->tensors[i].type == BDNA_GGML_TYPE_Q6_K) quant = "Q6_K";
        else if (g->tensors[i].type == BDNA_GGML_TYPE_Q8_0) quant = "Q8_0";
        else if (g->tensors[i].type == BDNA_GGML_TYPE_F16 && strcmp(quant, "unknown") == 0) quant = "F16";
    }
    bdna_gguf_close(g);

    if (out_arch) snprintf(out_arch, 64, "%s", arch);
    if (out_ctx) *out_ctx = ctx;
    if (out_vocab) *out_vocab = vocab;
    if (out_quant) snprintf(out_quant, 32, "%s", quant);
    return HELIX_OK;
}

/* --------------------------------------------------------------------------
 * Registry CRUD (content-addressed blobs + versioned JSON manifests)
 * -------------------------------------------------------------------------- */
static void manifest_path_for(const char* home, const char* name, char out[600]) {
    char safe[128];
    helix_model_name_to_file(name, safe, sizeof(safe));
    snprintf(out, 600, "%s/manifests/%s.json", home, safe);
}

static helix_status_t save_manifest(const char* home, const helix_manifest_t* m) {
    char path[600], en[256], ed[128], eb[1024], ea[128], eq[64], es[512], out[2400];
    manifest_path_for(home, m->name, path);
    jescape(m->name, en, sizeof(en));
    jescape(m->digest, ed, sizeof(ed));
    jescape(m->blob_path, eb, sizeof(eb));
    jescape(m->arch, ea, sizeof(ea));
    jescape(m->quant_hint, eq, sizeof(eq));
    jescape(m->source, es, sizeof(es));
    int n = snprintf(out, sizeof(out),
        "{\n"
        "  \"schema_version\": %d,\n"
        "  \"name\": \"%s\",\n"
        "  \"digest\": \"%s\",\n"
        "  \"blob_path\": \"%s\",\n"
        "  \"size_bytes\": %llu,\n"
        "  \"arch\": \"%s\",\n"
        "  \"context_length\": %u,\n"
        "  \"vocab_size\": %u,\n"
        "  \"quant\": \"%s\",\n"
        "  \"source\": \"%s\",\n"
        "  \"created_at\": %lld\n"
        "}\n",
        HELIX_MANIFEST_SCHEMA_VERSION, en, ed, eb,
        (unsigned long long)m->size_bytes, ea,
        m->context_length, m->vocab_size, eq, es,
        (long long)m->created_at);
    if (n <= 0 || (size_t)n >= sizeof(out)) return HELIX_ERR_OVERFLOW;
    return write_file_atomic(path, out, (size_t)n);
}

static int parse_manifest_file(const char* path, helix_manifest_t* m) {
    char* text = read_file_all(path);
    if (!text) return 0;
    memset(m, 0, sizeof(*m));
    m->schema_version = (int)jget_i64(text, "schema_version", 1);
    int ok = jget_str(text, "name", m->name, sizeof(m->name)) &&
             jget_str(text, "digest", m->digest, sizeof(m->digest)) &&
             jget_str(text, "blob_path", m->blob_path, sizeof(m->blob_path));
    m->size_bytes = (uint64_t)jget_i64(text, "size_bytes", 0);
    jget_str(text, "arch", m->arch, sizeof(m->arch));
    m->context_length = (uint32_t)jget_i64(text, "context_length", 0);
    m->vocab_size = (uint32_t)jget_i64(text, "vocab_size", 0);
    jget_str(text, "quant", m->quant_hint, sizeof(m->quant_hint));
    jget_str(text, "source", m->source, sizeof(m->source));
    m->created_at = jget_i64(text, "created_at", 0);
    free(text);
    return ok;
}

static helix_status_t copy_file_atomic(const char* src, const char* dst, char* err, size_t err_cap) {
    char tmp[600];
    snprintf(tmp, sizeof(tmp), "%s.part.%ld", dst, (long)getpid());
    FILE* in = fopen(src, "rb");
    if (!in) { if (err && err_cap) snprintf(err, err_cap, "cannot open %s: %s", src, strerror(errno)); return HELIX_ERR_IO; }
    FILE* out = fopen(tmp, "wb");
    if (!out) { fclose(in); if (err && err_cap) snprintf(err, err_cap, "cannot create %s: %s", tmp, strerror(errno)); return HELIX_ERR_IO; }
    uint8_t* buf = (uint8_t*)malloc(1 << 20);
    if (!buf) { fclose(in); fclose(out); unlink(tmp); return HELIX_ERR_NOMEM; }
    size_t n;
    int ioerr = 0;
    while ((n = fread(buf, 1, 1 << 20, in)) > 0) {
        if (fwrite(buf, 1, n, out) != n) { ioerr = 1; break; }
    }
    if (ferror(in) || fflush(out) != 0) ioerr = 1;
    fclose(in); fclose(out); free(buf);
    if (ioerr) { unlink(tmp); if (err && err_cap) snprintf(err, err_cap, "copy failed"); return HELIX_ERR_IO; }
    if (rename(tmp, dst) != 0) { unlink(tmp); return HELIX_ERR_IO; }
    return HELIX_OK;
}

helix_status_t helix_registry_create(const char* home, const char* name,
                                     const char* src_path, const char* source_label,
                                     int move_src, helix_manifest_t* out,
                                     char* err, size_t err_cap) {
    if (!home || !helix_model_name_valid(name) || !src_path || !src_path[0]) {
        if (err && err_cap) snprintf(err, err_cap, "invalid model name or source path");
        return HELIX_ERR_INVALID;
    }
    struct stat st;
    if (stat(src_path, &st) != 0 || !S_ISREG(st.st_mode)) {
        if (err && err_cap) snprintf(err, err_cap, "source file not found: %s", src_path);
        return HELIX_ERR_IO;
    }
    char arch[64] = {0}, quant[32] = {0};
    uint32_t ctx = 0, vocab = 0;
    helix_status_t vst = helix_validate_gguf(src_path, arch, &ctx, &vocab, quant, err, err_cap);
    if (vst != HELIX_OK) return vst;

    char hex[65];
    uint64_t fsize = 0;
    if (helix_sha256_file(src_path, hex, &fsize) != HELIX_OK) {
        if (err && err_cap) snprintf(err, err_cap, "SHA-256 calculation failed");
        return HELIX_ERR_IO;
    }

    char blob[512];
    snprintf(blob, sizeof(blob), "%s/blobs/sha256-%s", home, hex);
    struct stat bst;
    if (stat(blob, &bst) != 0) {
        if (move_src) {
            if (rename(src_path, blob) != 0) {
                helix_status_t cs = copy_file_atomic(src_path, blob, err, err_cap);
                if (cs != HELIX_OK) return cs;
                unlink(src_path);
            }
        } else {
            /* Prefer zero-copy hardlink on same filesystem, fall back to atomic copy. */
            if (link(src_path, blob) != 0) {
                helix_status_t cs = copy_file_atomic(src_path, blob, err, err_cap);
                if (cs != HELIX_OK) return cs;
            }
        }
    } else if (move_src && strcmp(src_path, blob) != 0) {
        /* Duplicate content already stored — remove redundant temp download. */
        unlink(src_path);
    }

    helix_manifest_t m;
    memset(&m, 0, sizeof(m));
    m.schema_version = HELIX_MANIFEST_SCHEMA_VERSION;
    snprintf(m.name, sizeof(m.name), "%s", name);
    snprintf(m.digest, sizeof(m.digest), "sha256:%s", hex);
    snprintf(m.blob_path, sizeof(m.blob_path), "%s", blob);
    m.size_bytes = fsize;
    snprintf(m.arch, sizeof(m.arch), "%s", arch);
    m.context_length = ctx;
    m.vocab_size = vocab;
    snprintf(m.quant_hint, sizeof(m.quant_hint), "%s", quant);
    snprintf(m.source, sizeof(m.source), "%s", source_label ? source_label : "local");
    m.created_at = (int64_t)time(NULL);

    helix_status_t ss = save_manifest(home, &m);
    if (ss != HELIX_OK) return ss;
    if (out) *out = m;
    return HELIX_OK;
}

static int url_allowed(const char* url) {
    if (!url) return 0;
    if (url[0] == '-') return 0;
    return strncmp(url, "https://", 8) == 0 || strncmp(url, "http://", 7) == 0;
}

helix_status_t helix_registry_pull(const char* home, const char* name,
                                   const char* override_url,
                                   const char* expected_sha256,
                                   helix_manifest_t* out,
                                   char* err, size_t err_cap) {
    if (!home || !helix_model_name_valid(name)) {
        if (err && err_cap) snprintf(err, err_cap, "invalid model name");
        return HELIX_ERR_INVALID;
    }
    const helix_catalog_entry_t* cat = helix_catalog_find(name);
    const char* url = override_url && override_url[0] ? override_url : (cat ? cat->url : NULL);
    const char* want_sha = expected_sha256 && expected_sha256[0] ? expected_sha256 : (cat ? cat->sha256_hex : NULL);

    /* Deduplicate immediately if verified blob is already present in registry. */
    if (want_sha && want_sha[0]) {
        char existing_blob[512];
        snprintf(existing_blob, sizeof(existing_blob), "%s/blobs/sha256-%s", home, want_sha);
        struct stat st;
        if (stat(existing_blob, &st) == 0 && S_ISREG(st.st_mode)) {
            helix_manifest_t existing;
            if (helix_registry_get(home, name, &existing) == HELIX_OK &&
                strcmp(existing.digest + 7, want_sha) == 0) {
                if (out) *out = existing;
                return HELIX_OK;
            }
            return helix_registry_create(home, name, existing_blob, "catalog-cached", 0, out, err, err_cap);
        }
    }

    if (!url) {
        if (err && err_cap) {
            snprintf(err, err_cap,
                     "model '%s' is not in the verified catalog. Use --url URL or: helix create %s --from /path/to/model.gguf",
                     name, name);
        }
        return HELIX_ERR_UNSUPPORTED;
    }
    if (!url_allowed(url)) {
        if (err && err_cap) snprintf(err, err_cap, "only http:// and https:// URLs are allowed");
        return HELIX_ERR_INVALID;
    }

    char safe[128], part[600];
    helix_model_name_to_file(name, safe, sizeof(safe));
    snprintf(part, sizeof(part), "%s/cache/%s.gguf.part", home, safe);

    /* Download atomically with resume (-C -) using execvp (no shell injection). */
    pid_t pid = fork();
    if (pid < 0) {
        if (err && err_cap) snprintf(err, err_cap, "fork failed: %s", strerror(errno));
        return HELIX_ERR_IO;
    }
    if (pid == 0) {
        char* const argv[] = {
            "curl", "-fSL", "--retry", "3", "--connect-timeout", "15",
            "-C", "-", "-o", part, (char*)url, NULL
        };
        execvp("curl", argv);
        _exit(127);
    }
    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        if (err && err_cap) {
            snprintf(err, err_cap, "download failed (curl exit %d); partial file kept at %s for resume",
                     WIFEXITED(status) ? WEXITSTATUS(status) : -1, part);
        }
        return HELIX_ERR_IO;
    }

    if (want_sha && want_sha[0]) {
        char got_sha[65];
        if (helix_sha256_file(part, got_sha, NULL) != HELIX_OK) {
            if (err && err_cap) snprintf(err, err_cap, "SHA-256 verification failed");
            return HELIX_ERR_IO;
        }
        if (strcmp(got_sha, want_sha) != 0) {
            unlink(part);
            if (err && err_cap) snprintf(err, err_cap, "SHA-256 mismatch (expected %.12s..., got %.12s...)", want_sha, got_sha);
            return HELIX_ERR_CORRUPT;
        }
    }

    return helix_registry_create(home, name, part, url, 1, out, err, err_cap);
}

helix_status_t helix_registry_get(const char* home, const char* name, helix_manifest_t* out) {
    if (!home || !helix_model_name_valid(name) || !out) return HELIX_ERR_INVALID;
    char path[600];
    manifest_path_for(home, name, path);
    return parse_manifest_file(path, out) ? HELIX_OK : HELIX_ERR_IO;
}

helix_status_t helix_registry_list(const char* home, helix_manifest_t** out_arr, size_t* out_count) {
    if (!home || !out_arr || !out_count) return HELIX_ERR_INVALID;
    *out_arr = NULL; *out_count = 0;
    char dirp[600];
    snprintf(dirp, sizeof(dirp), "%s/manifests", home);
    DIR* d = opendir(dirp);
    if (!d) return HELIX_OK;
    size_t cap = 8, cnt = 0;
    helix_manifest_t* arr = (helix_manifest_t*)calloc(cap, sizeof(*arr));
    if (!arr) { closedir(d); return HELIX_ERR_NOMEM; }
    struct dirent* ent;
    while ((ent = readdir(d)) != NULL) {
        size_t len = strlen(ent->d_name);
        if (len < 6 || strcmp(ent->d_name + len - 5, ".json") != 0) continue;
        char fp[1024];
        int fn = snprintf(fp, sizeof(fp), "%s/%s", dirp, ent->d_name);
        if (fn <= 0 || (size_t)fn >= sizeof(fp)) continue;
        helix_manifest_t m;
        if (parse_manifest_file(fp, &m)) {
            if (cnt == cap) {
                cap *= 2;
                helix_manifest_t* na = (helix_manifest_t*)realloc(arr, cap * sizeof(*arr));
                if (!na) { free(arr); closedir(d); return HELIX_ERR_NOMEM; }
                arr = na;
            }
            arr[cnt++] = m;
        }
    }
    closedir(d);
    *out_arr = arr;
    *out_count = cnt;
    return HELIX_OK;
}

static int blob_referenced_by_others(const char* home, const char* skip_name, const char* digest) {
    helix_manifest_t* arr = NULL; size_t n = 0;
    if (helix_registry_list(home, &arr, &n) != HELIX_OK) return 1;
    int ref = 0;
    for (size_t i = 0; i < n; i++) {
        if (strcmp(arr[i].name, skip_name) != 0 && strcmp(arr[i].digest, digest) == 0) {
            ref = 1; break;
        }
    }
    free(arr);
    return ref;
}

helix_status_t helix_registry_rm(const char* home, const char* name, int force_check_done,
                                 char* err, size_t err_cap) {
    (void)force_check_done;
    if (!home || !helix_model_name_valid(name)) {
        if (err && err_cap) snprintf(err, err_cap, "invalid model name");
        return HELIX_ERR_INVALID;
    }
    helix_manifest_t m;
    if (helix_registry_get(home, name, &m) != HELIX_OK) {
        if (err && err_cap) snprintf(err, err_cap, "model '%s' not found", name);
        return HELIX_ERR_IO;
    }
    int shared = blob_referenced_by_others(home, name, m.digest);
    char mp[600];
    manifest_path_for(home, name, mp);
    if (unlink(mp) != 0) {
        if (err && err_cap) snprintf(err, err_cap, "cannot remove manifest: %s", strerror(errno));
        return HELIX_ERR_IO;
    }
    if (!shared && m.blob_path[0]) unlink(m.blob_path);
    return HELIX_OK;
}

uint64_t helix_registry_total_bytes(const char* home) {
    char dirp[600];
    snprintf(dirp, sizeof(dirp), "%s/blobs", home);
    DIR* d = opendir(dirp);
    if (!d) return 0;
    uint64_t total = 0;
    struct dirent* ent;
    while ((ent = readdir(d)) != NULL) {
        if (ent->d_name[0] == '.') continue;
        char fp[1024];
        int fn = snprintf(fp, sizeof(fp), "%s/%s", dirp, ent->d_name);
        if (fn <= 0 || (size_t)fn >= sizeof(fp)) continue;
        struct stat st;
        if (stat(fp, &st) == 0 && S_ISREG(st.st_mode)) total += (uint64_t)st.st_size;
    }
    closedir(d);
    return total;
}
