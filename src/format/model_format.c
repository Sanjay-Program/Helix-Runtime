#define _POSIX_C_SOURCE 200809L
#include "model_format.h"
#include "../arch/arch_registry.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define HELIX_ST_MAX_HEADER (64ULL * 1024ULL * 1024ULL)
#define HELIX_ST_MAX_TENSORS 65536u
#define HELIX_ST_MAX_SHARDS  256u

typedef struct {
    int fd;
    uint8_t* map;
    size_t file_size;
    char path[512];
} fmt_shard_t;

struct helix_model_bundle {
    helix_model_fmt_t fmt;
    bdna_gguf_t* gguf;           /* non-NULL when fmt is GGUF v2/v3 */
    fmt_shard_t* shards;
    size_t n_shards;
    helix_tensor_desc_t* tensors;
    size_t n_tensors;
    size_t cap_tensors;
    uint64_t total_bytes;
    char arch_hint[64];
};

const char* helix_tensor_dtype_name(helix_tensor_dtype_t dt) {
    switch (dt) {
        case HELIX_TD_F32:     return "F32";
        case HELIX_TD_F16:     return "F16";
        case HELIX_TD_BF16:    return "BF16";
        case HELIX_TD_F64:     return "F64";
        case HELIX_TD_I8:      return "I8";
        case HELIX_TD_I16:     return "I16";
        case HELIX_TD_I32:     return "I32";
        case HELIX_TD_I64:     return "I64";
        case HELIX_TD_U8:      return "U8";
        case HELIX_TD_BOOL:    return "BOOL";
        case HELIX_TD_F8_E4M3: return "F8_E4M3";
        case HELIX_TD_F8_E5M2: return "F8_E5M2";
        case HELIX_TD_GGML_Q:  return "GGML_QUANT";
        default:               return "UNKNOWN";
    }
}

size_t helix_tensor_dtype_size(helix_tensor_dtype_t dt) {
    switch (dt) {
        case HELIX_TD_F64:
        case HELIX_TD_I64:     return 8;
        case HELIX_TD_F32:
        case HELIX_TD_I32:     return 4;
        case HELIX_TD_F16:
        case HELIX_TD_BF16:
        case HELIX_TD_I16:     return 2;
        case HELIX_TD_I8:
        case HELIX_TD_U8:
        case HELIX_TD_BOOL:
        case HELIX_TD_F8_E4M3:
        case HELIX_TD_F8_E5M2: return 1;
        default:               return 0;
    }
}

static helix_tensor_dtype_t parse_st_dtype(const char* s) {
    if (strcmp(s, "F32") == 0)     return HELIX_TD_F32;
    if (strcmp(s, "F16") == 0)     return HELIX_TD_F16;
    if (strcmp(s, "BF16") == 0)    return HELIX_TD_BF16;
    if (strcmp(s, "F64") == 0)     return HELIX_TD_F64;
    if (strcmp(s, "I8") == 0)      return HELIX_TD_I8;
    if (strcmp(s, "I16") == 0)     return HELIX_TD_I16;
    if (strcmp(s, "I32") == 0)     return HELIX_TD_I32;
    if (strcmp(s, "I64") == 0)     return HELIX_TD_I64;
    if (strcmp(s, "U8") == 0)      return HELIX_TD_U8;
    if (strcmp(s, "BOOL") == 0)    return HELIX_TD_BOOL;
    if (strcmp(s, "F8_E4M3") == 0) return HELIX_TD_F8_E4M3;
    if (strcmp(s, "F8_E5M2") == 0) return HELIX_TD_F8_E5M2;
    return HELIX_TD_UNKNOWN;
}

int helix_safe_shard_filename(const char* name) {
    if (!name || !name[0]) return 0;
    if (name[0] == '/' || name[0] == '\\') return 0;
    if (strstr(name, "..") != NULL) return 0;
    if (strchr(name, '/') != NULL || strchr(name, '\\') != NULL) return 0;
    for (const unsigned char* p = (const unsigned char*)name; *p; p++) {
        if (*p < 0x20 || *p == 0x7f) return 0;
    }
    return 1;
}

static void set_err(char* err, size_t cap, const char* msg) {
    if (err && cap) snprintf(err, cap, "%s", msg);
}

static int push_tensor(helix_model_bundle_t* b, const helix_tensor_desc_t* td) {
    if (b->n_tensors >= HELIX_ST_MAX_TENSORS) return 0;
    if (b->n_tensors == b->cap_tensors) {
        size_t nc = b->cap_tensors ? b->cap_tensors * 2 : 64;
        helix_tensor_desc_t* arr = (helix_tensor_desc_t*)realloc(b->tensors, nc * sizeof(*arr));
        if (!arr) return 0;
        b->tensors = arr;
        b->cap_tensors = nc;
    }
    b->tensors[b->n_tensors++] = *td;
    return 1;
}

static int mmap_shard(const char* path, fmt_shard_t* out, char* err, size_t err_cap) {
    memset(out, 0, sizeof(*out));
    out->fd = -1;
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        if (err && err_cap) snprintf(err, err_cap, "cannot open shard '%s'", path);
        return 0;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
        close(fd);
        set_err(err, err_cap, "invalid or empty shard file");
        return 0;
    }
    void* mp = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mp == MAP_FAILED) {
        close(fd);
        set_err(err, err_cap, "mmap failed on shard file");
        return 0;
    }
    out->fd = fd;
    out->map = (uint8_t*)mp;
    out->file_size = (size_t)st.st_size;
    snprintf(out->path, sizeof(out->path), "%s", path);
    return 1;
}

/* Minimal strict JSON cursor helpers */
typedef struct { const char* s; size_t len; size_t pos; } jcur_t;

static void jskip_ws(jcur_t* c) {
    while (c->pos < c->len && isspace((unsigned char)c->s[c->pos])) c->pos++;
}

static int jread_str(jcur_t* c, char* out, size_t cap) {
    jskip_ws(c);
    if (c->pos >= c->len || c->s[c->pos] != '"') return 0;
    c->pos++;
    size_t n = 0;
    while (c->pos < c->len && c->s[c->pos] != '"') {
        char ch = c->s[c->pos++];
        if (ch == '\\') {
            if (c->pos >= c->len) return 0;
            ch = c->s[c->pos++];
        }
        if ((unsigned char)ch < 0x20) return 0;
        if (out && n + 1 < cap) out[n] = ch;
        n++;
    }
    if (c->pos >= c->len || c->s[c->pos] != '"') return 0;
    c->pos++;
    if (out && cap) out[n < cap ? n : cap - 1] = '\0';
    return (out && n >= cap) ? 0 : 1;
}

static int jread_u64(jcur_t* c, uint64_t* out) {
    jskip_ws(c);
    if (c->pos >= c->len || !isdigit((unsigned char)c->s[c->pos])) return 0;
    uint64_t v = 0;
    while (c->pos < c->len && isdigit((unsigned char)c->s[c->pos])) {
        uint64_t d = (uint64_t)(c->s[c->pos++] - '0');
        if (v > (UINT64_MAX - d) / 10ULL) return 0;
        v = v * 10ULL + d;
    }
    *out = v;
    return 1;
}

static int jskip_val(jcur_t* c) {
    jskip_ws(c);
    if (c->pos >= c->len) return 0;
    char ch = c->s[c->pos];
    if (ch == '"') return jread_str(c, NULL, 0);
    if (ch == '{' || ch == '[') {
        char close_ch = (ch == '{') ? '}' : ']';
        int depth = 1;
        c->pos++;
        int in_s = 0;
        while (c->pos < c->len && depth > 0) {
            char x = c->s[c->pos++];
            if (in_s) {
                if (x == '\\' && c->pos < c->len) c->pos++;
                else if (x == '"') in_s = 0;
            } else {
                if (x == '"') in_s = 1;
                else if (x == ch) depth++;
                else if (x == close_ch) depth--;
            }
        }
        return depth == 0;
    }
    while (c->pos < c->len && c->s[c->pos] != ',' && c->s[c->pos] != '}' &&
           c->s[c->pos] != ']' && !isspace((unsigned char)c->s[c->pos])) {
        c->pos++;
    }
    return 1;
}

typedef struct { uint64_t lo, hi; } span_t;
static int cmp_span(const void* a, const void* b) {
    const span_t* sa = (const span_t*)a;
    const span_t* sb = (const span_t*)b;
    if (sa->lo < sb->lo) return -1;
    if (sa->lo > sb->lo) return 1;
    return 0;
}

static helix_status_t parse_safetensors_shard(helix_model_bundle_t* b, uint32_t shard_idx,
                                              char* err, size_t err_cap) {
    const fmt_shard_t* sh = &b->shards[shard_idx];
    if (sh->file_size < 9) { set_err(err, err_cap, "safetensors file truncated"); return HELIX_ERR_CORRUPT; }
    uint64_t hlen = 0;
    memcpy(&hlen, sh->map, 8);
    if (hlen < 2 || hlen > HELIX_ST_MAX_HEADER || 8ULL + hlen > sh->file_size) {
        set_err(err, err_cap, "safetensors header length invalid or out of bounds");
        return HELIX_ERR_CORRUPT;
    }
    uint64_t data_base = 8ULL + hlen;
    uint64_t data_size = (uint64_t)sh->file_size - data_base;
    jcur_t c = { (const char*)(sh->map + 8), (size_t)hlen, 0 };
    jskip_ws(&c);
    if (c.pos >= c.len || c.s[c.pos] != '{') {
        set_err(err, err_cap, "safetensors header must be a JSON object");
        return HELIX_ERR_CORRUPT;
    }
    c.pos++;

    size_t start_n = b->n_tensors;
    span_t* spans = NULL;
    size_t n_spans = 0, cap_spans = 0;

    for (;;) {
        jskip_ws(&c);
        if (c.pos >= c.len) { free(spans); set_err(err, err_cap, "unterminated safetensors header"); return HELIX_ERR_CORRUPT; }
        if (c.s[c.pos] == '}') { c.pos++; break; }
        char tname[128];
        if (!jread_str(&c, tname, sizeof(tname))) { free(spans); set_err(err, err_cap, "invalid tensor key"); return HELIX_ERR_CORRUPT; }
        jskip_ws(&c);
        if (c.pos >= c.len || c.s[c.pos] != ':') { free(spans); set_err(err, err_cap, "expected ':'"); return HELIX_ERR_CORRUPT; }
        c.pos++;

        if (strcmp(tname, "__metadata__") == 0) {
            if (!jskip_val(&c)) { free(spans); set_err(err, err_cap, "invalid __metadata__"); return HELIX_ERR_CORRUPT; }
        } else {
            jskip_ws(&c);
            if (c.pos >= c.len || c.s[c.pos] != '{') { free(spans); set_err(err, err_cap, "expected tensor object"); return HELIX_ERR_CORRUPT; }
            c.pos++;
            helix_tensor_desc_t td;
            memset(&td, 0, sizeof(td));
            snprintf(td.name, sizeof(td.name), "%s", tname);
            td.shard_index = shard_idx;
            int got_dt = 0, got_sh = 0, got_off = 0;
            uint64_t off0 = 0, off1 = 0;

            for (;;) {
                jskip_ws(&c);
                if (c.pos >= c.len) { free(spans); return HELIX_ERR_CORRUPT; }
                if (c.s[c.pos] == '}') { c.pos++; break; }
                char fk[32];
                if (!jread_str(&c, fk, sizeof(fk))) { free(spans); return HELIX_ERR_CORRUPT; }
                jskip_ws(&c);
                if (c.pos >= c.len || c.s[c.pos] != ':') { free(spans); return HELIX_ERR_CORRUPT; }
                c.pos++;
                if (strcmp(fk, "dtype") == 0) {
                    char ds[24];
                    if (!jread_str(&c, ds, sizeof(ds))) { free(spans); return HELIX_ERR_CORRUPT; }
                    td.dtype = parse_st_dtype(ds);
                    if (td.dtype == HELIX_TD_UNKNOWN) {
                        free(spans);
                        if (err && err_cap) snprintf(err, err_cap, "unsupported safetensors dtype '%s'", ds);
                        return HELIX_ERR_UNSUPPORTED;
                    }
                    got_dt = 1;
                } else if (strcmp(fk, "shape") == 0) {
                    jskip_ws(&c);
                    if (c.pos >= c.len || c.s[c.pos] != '[') { free(spans); return HELIX_ERR_CORRUPT; }
                    c.pos++;
                    for (;;) {
                        jskip_ws(&c);
                        if (c.pos >= c.len) { free(spans); return HELIX_ERR_CORRUPT; }
                        if (c.s[c.pos] == ']') { c.pos++; break; }
                        if (td.n_dims >= HELIX_FMT_MAX_DIMS) { free(spans); return HELIX_ERR_CORRUPT; }
                        uint64_t dim = 0;
                        if (!jread_u64(&c, &dim)) { free(spans); return HELIX_ERR_CORRUPT; }
                        td.dims[td.n_dims++] = dim;
                        jskip_ws(&c);
                        if (c.pos < c.len && c.s[c.pos] == ',') c.pos++;
                    }
                    got_sh = 1;
                } else if (strcmp(fk, "data_offsets") == 0) {
                    jskip_ws(&c);
                    if (c.pos >= c.len || c.s[c.pos] != '[') { free(spans); return HELIX_ERR_CORRUPT; }
                    c.pos++;
                    if (!jread_u64(&c, &off0)) { free(spans); return HELIX_ERR_CORRUPT; }
                    jskip_ws(&c);
                    if (c.pos >= c.len || c.s[c.pos] != ',') { free(spans); return HELIX_ERR_CORRUPT; }
                    c.pos++;
                    if (!jread_u64(&c, &off1)) { free(spans); return HELIX_ERR_CORRUPT; }
                    jskip_ws(&c);
                    if (c.pos >= c.len || c.s[c.pos] != ']') { free(spans); return HELIX_ERR_CORRUPT; }
                    c.pos++;
                    got_off = 1;
                } else {
                    if (!jskip_val(&c)) { free(spans); return HELIX_ERR_CORRUPT; }
                }
                jskip_ws(&c);
                if (c.pos < c.len && c.s[c.pos] == ',') c.pos++;
            }

            if (!got_dt || !got_sh || !got_off || off1 < off0 || off1 > data_size) {
                free(spans);
                set_err(err, err_cap, "safetensors tensor metadata invalid or out of bounds");
                return HELIX_ERR_CORRUPT;
            }
            size_t esz = helix_tensor_dtype_size(td.dtype);
            uint64_t nelem = 1;
            for (uint32_t d = 0; d < td.n_dims; d++) {
                if (td.dims[d] > 0 && nelem > UINT64_MAX / td.dims[d]) {
                    free(spans);
                    set_err(err, err_cap, "safetensors shape overflow");
                    return HELIX_ERR_OVERFLOW;
                }
                nelem *= td.dims[d];
            }
            if (esz == 0 || nelem > UINT64_MAX / esz || nelem * esz != (off1 - off0)) {
                free(spans);
                set_err(err, err_cap, "safetensors data_offsets mismatch shape*dtype");
                return HELIX_ERR_CORRUPT;
            }
            td.rel_offset = off0;
            td.byte_size = off1 - off0;
            td.data = sh->map + data_base + off0;
            if (!push_tensor(b, &td)) { free(spans); return HELIX_ERR_NOMEM; }

            if (n_spans == cap_spans) {
                size_t nc = cap_spans ? cap_spans * 2 : 64;
                span_t* ns = (span_t*)realloc(spans, nc * sizeof(*ns));
                if (!ns) { free(spans); return HELIX_ERR_NOMEM; }
                spans = ns; cap_spans = nc;
            }
            spans[n_spans++] = (span_t){ off0, off1 };
        }
        jskip_ws(&c);
        if (c.pos < c.len && c.s[c.pos] == ',') c.pos++;
    }

    /* Strict overlap detection across all tensor spans inside this shard. */
    if (n_spans > 1) {
        qsort(spans, n_spans, sizeof(*spans), cmp_span);
        for (size_t i = 1; i < n_spans; i++) {
            if (spans[i].lo < spans[i - 1].hi) {
                free(spans);
                set_err(err, err_cap, "overlapping tensor byte offsets in safetensors");
                return HELIX_ERR_CORRUPT;
            }
        }
    }
    free(spans);
    b->total_bytes += (uint64_t)(b->n_tensors > start_n ? data_size : 0);
    return HELIX_OK;
}

static helix_status_t open_sharded_index(helix_model_bundle_t* b, const char* idx_path,
                                         char* err, size_t err_cap) {
    FILE* f = fopen(idx_path, "rb");
    if (!f) { set_err(err, err_cap, "cannot open shard index"); return HELIX_ERR_IO; }
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return HELIX_ERR_IO; }
    long sz = ftell(f);
    if (sz <= 0 || (uint64_t)sz > 16ULL * 1024ULL * 1024ULL) { fclose(f); return HELIX_ERR_CORRUPT; }
    if (fseek(f, 0, SEEK_SET) != 0) { fclose(f); return HELIX_ERR_IO; }
    char* json = (char*)malloc((size_t)sz + 1);
    if (!json) { fclose(f); return HELIX_ERR_NOMEM; }
    if (fread(json, 1, (size_t)sz, f) != (size_t)sz) { free(json); fclose(f); return HELIX_ERR_IO; }
    json[sz] = '\0';
    fclose(f);

    /* Extract directory of idx_path */
    char dir[512] = ".";
    const char* slash = strrchr(idx_path, '/');
    if (slash && (size_t)(slash - idx_path) < sizeof(dir)) {
        size_t dl = (size_t)(slash - idx_path);
        memcpy(dir, idx_path, dl);
        dir[dl] = '\0';
    }

    jcur_t c = { json, (size_t)sz, 0 };
    jskip_ws(&c);
    if (c.pos >= c.len || c.s[c.pos] != '{') { free(json); set_err(err, err_cap, "invalid index JSON"); return HELIX_ERR_CORRUPT; }
    c.pos++;

    char shard_names[HELIX_ST_MAX_SHARDS][256];
    size_t n_unique = 0;
    int found_wmap = 0;

    for (;;) {
        jskip_ws(&c);
        if (c.pos >= c.len) { free(json); return HELIX_ERR_CORRUPT; }
        if (c.s[c.pos] == '}') { c.pos++; break; }
        char key[64];
        if (!jread_str(&c, key, sizeof(key))) { free(json); return HELIX_ERR_CORRUPT; }
        jskip_ws(&c);
        if (c.pos >= c.len || c.s[c.pos] != ':') { free(json); return HELIX_ERR_CORRUPT; }
        c.pos++;
        if (strcmp(key, "weight_map") == 0) {
            found_wmap = 1;
            jskip_ws(&c);
            if (c.pos >= c.len || c.s[c.pos] != '{') { free(json); return HELIX_ERR_CORRUPT; }
            c.pos++;
            for (;;) {
                jskip_ws(&c);
                if (c.pos >= c.len) { free(json); return HELIX_ERR_CORRUPT; }
                if (c.s[c.pos] == '}') { c.pos++; break; }
                char tn[128], sf[256];
                if (!jread_str(&c, tn, sizeof(tn))) { free(json); return HELIX_ERR_CORRUPT; }
                jskip_ws(&c);
                if (c.pos >= c.len || c.s[c.pos] != ':') { free(json); return HELIX_ERR_CORRUPT; }
                c.pos++;
                if (!jread_str(&c, sf, sizeof(sf))) { free(json); return HELIX_ERR_CORRUPT; }
                if (!helix_safe_shard_filename(sf)) {
                    free(json);
                    set_err(err, err_cap, "unsafe shard filename (path traversal rejected)");
                    return HELIX_ERR_INVALID;
                }
                int seen = 0;
                for (size_t i = 0; i < n_unique; i++) {
                    if (strcmp(shard_names[i], sf) == 0) { seen = 1; break; }
                }
                if (!seen) {
                    if (n_unique >= HELIX_ST_MAX_SHARDS) { free(json); return HELIX_ERR_OVERFLOW; }
                    snprintf(shard_names[n_unique++], sizeof(shard_names[0]), "%s", sf);
                }
                jskip_ws(&c);
                if (c.pos < c.len && c.s[c.pos] == ',') c.pos++;
            }
        } else {
            if (!jskip_val(&c)) { free(json); return HELIX_ERR_CORRUPT; }
        }
        jskip_ws(&c);
        if (c.pos < c.len && c.s[c.pos] == ',') c.pos++;
    }
    free(json);

    if (!found_wmap || n_unique == 0) {
        set_err(err, err_cap, "shard index missing non-empty weight_map");
        return HELIX_ERR_CORRUPT;
    }

    b->shards = (fmt_shard_t*)calloc(n_unique, sizeof(*b->shards));
    if (!b->shards) return HELIX_ERR_NOMEM;
    for (size_t i = 0; i < n_unique; i++) b->shards[i].fd = -1;
    b->n_shards = n_unique;

    for (size_t i = 0; i < n_unique; i++) {
        char spath[768];
        int nw = snprintf(spath, sizeof(spath), "%s/%s", dir, shard_names[i]);
        if (nw < 0 || (size_t)nw >= sizeof(spath)) return HELIX_ERR_INVALID;
        if (!mmap_shard(spath, &b->shards[i], err, err_cap)) {
            return HELIX_ERR_IO;
        }
        helix_status_t st = parse_safetensors_shard(b, (uint32_t)i, err, err_cap);
        if (st != HELIX_OK) return st;
    }
    b->fmt = HELIX_FMT_HF_SHARD_INDEX;
    return HELIX_OK;
}

helix_status_t helix_bundle_open(const char* path, helix_model_bundle_t** out,
                                 char* err, size_t err_cap) {
    if (!path || !out) { set_err(err, err_cap, "invalid arguments"); return HELIX_ERR_INVALID; }
    *out = NULL;
    helix_fmt_info_t fi;
    helix_status_t st = helix_format_detect_file(path, &fi);
    if (st != HELIX_OK) { set_err(err, err_cap, fi.detail[0] ? fi.detail : "unsupported format"); return st; }

    helix_model_bundle_t* b = (helix_model_bundle_t*)calloc(1, sizeof(*b));
    if (!b) return HELIX_ERR_NOMEM;
    b->fmt = fi.fmt;

    if (fi.fmt == HELIX_FMT_GGUF_V2 || fi.fmt == HELIX_FMT_GGUF_V3) {
        if (bdna_gguf_open(path, &b->gguf, err, err_cap) != BDNA_OK) {
            free(b); return HELIX_ERR_CORRUPT;
        }
        const helix_arch_plugin_t* p = NULL;
        (void)helix_arch_detect_gguf(b->gguf, &p, b->arch_hint, sizeof(b->arch_hint));
        b->total_bytes = (uint64_t)b->gguf->file_size;
        for (uint64_t i = 0; i < b->gguf->tensor_count; i++) {
            const bdna_gguf_tensor_t* gt = &b->gguf->tensors[i];
            helix_tensor_desc_t td;
            memset(&td, 0, sizeof(td));
            size_t nl = gt->name.len < sizeof(td.name) - 1 ? (size_t)gt->name.len : sizeof(td.name) - 1;
            memcpy(td.name, gt->name.ptr, nl);
            td.name[nl] = '\0';
            if (gt->type == BDNA_GGML_TYPE_F32) td.dtype = HELIX_TD_F32;
            else if (gt->type == BDNA_GGML_TYPE_F16) td.dtype = HELIX_TD_F16;
            else if (gt->type == BDNA_GGML_TYPE_BF16) td.dtype = HELIX_TD_BF16;
            else { td.dtype = HELIX_TD_GGML_Q; td.ggml_type = gt->type; }
            td.n_dims = gt->n_dims;
            for (uint32_t d = 0; d < gt->n_dims && d < HELIX_FMT_MAX_DIMS; d++) td.dims[d] = gt->dims[d];
            td.byte_size = gt->byte_size;
            td.rel_offset = gt->rel_offset;
            td.data = gt->data;
            if (!push_tensor(b, &td)) { helix_bundle_close(b); return HELIX_ERR_NOMEM; }
        }
        *out = b;
        return HELIX_OK;
    }

    if (fi.fmt == HELIX_FMT_SAFETENSORS) {
        b->shards = (fmt_shard_t*)calloc(1, sizeof(*b->shards));
        if (!b->shards) { free(b); return HELIX_ERR_NOMEM; }
        b->shards[0].fd = -1;
        b->n_shards = 1;
        if (!mmap_shard(path, &b->shards[0], err, err_cap)) {
            helix_bundle_close(b); return HELIX_ERR_IO;
        }
        st = parse_safetensors_shard(b, 0, err, err_cap);
        if (st != HELIX_OK) { helix_bundle_close(b); return st; }
        *out = b;
        return HELIX_OK;
    }

    if (fi.fmt == HELIX_FMT_HF_SHARD_INDEX) {
        st = open_sharded_index(b, path, err, err_cap);
        if (st != HELIX_OK) { helix_bundle_close(b); return st; }
        *out = b;
        return HELIX_OK;
    }

    helix_bundle_close(b);
    set_err(err, err_cap, "format recognized but bundle adapter not yet implemented");
    return HELIX_ERR_UNSUPPORTED;
}

void helix_bundle_close(helix_model_bundle_t* b) {
    if (!b) return;
    if (b->gguf) bdna_gguf_close(b->gguf);
    if (b->shards) {
        for (size_t i = 0; i < b->n_shards; i++) {
            if (b->shards[i].map) munmap(b->shards[i].map, b->shards[i].file_size);
            if (b->shards[i].fd >= 0) close(b->shards[i].fd);
        }
        free(b->shards);
    }
    free(b->tensors);
    free(b);
}

helix_model_fmt_t helix_bundle_format(const helix_model_bundle_t* b) { return b ? b->fmt : HELIX_FMT_UNKNOWN; }
size_t helix_bundle_shard_count(const helix_model_bundle_t* b) { return b ? (b->gguf ? 1 : b->n_shards) : 0; }
size_t helix_bundle_tensor_count(const helix_model_bundle_t* b) { return b ? b->n_tensors : 0; }
const helix_tensor_desc_t* helix_bundle_tensor_at(const helix_model_bundle_t* b, size_t idx) {
    return (b && idx < b->n_tensors) ? &b->tensors[idx] : NULL;
}
const helix_tensor_desc_t* helix_bundle_find_tensor(const helix_model_bundle_t* b, const char* name) {
    if (!b || !name) return NULL;
    for (size_t i = 0; i < b->n_tensors; i++) {
        if (strcmp(b->tensors[i].name, name) == 0) return &b->tensors[i];
    }
    return NULL;
}
const char* helix_bundle_arch_hint(const helix_model_bundle_t* b) { return b ? b->arch_hint : ""; }
uint64_t helix_bundle_total_bytes(const helix_model_bundle_t* b) { return b ? b->total_bytes : 0; }
