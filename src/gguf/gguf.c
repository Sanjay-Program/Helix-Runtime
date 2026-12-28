#define _POSIX_C_SOURCE 200809L
#include "bdna_gguf.h"

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define GGUF_MAX_KV_COUNT      (1u << 20)
#define GGUF_MAX_TENSOR_COUNT  (1u << 18)
#define GGUF_MAX_STRING_LEN    (64u * 1024u * 1024u)
#define GGUF_MAX_ARRAY_LEN     (4u * 1024u * 1024u)

static void set_err(char* err, size_t err_cap, const char* fmt, ...) {
    if (!err || err_cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, err_cap, fmt, ap);
    va_end(ap);
}

static int safe_add_u64(uint64_t a, uint64_t b, uint64_t* out) {
    if (a > UINT64_MAX - b) return 0;
    *out = a + b;
    return 1;
}

static int safe_mul_u64(uint64_t a, uint64_t b, uint64_t* out) {
    if (a != 0 && b > UINT64_MAX / a) return 0;
    *out = a * b;
    return 1;
}

static int read_bytes(const uint8_t* base, size_t file_size, uint64_t* pos,
                      void* dst, uint64_t n) {
    uint64_t end = 0;
    if (!safe_add_u64(*pos, n, &end) || end > (uint64_t)file_size) return 0;
    if (n > 0 && dst) memcpy(dst, base + *pos, (size_t)n);
    *pos = end;
    return 1;
}

static int read_u8(const uint8_t* b, size_t sz, uint64_t* p, uint8_t* o) {
    return read_bytes(b, sz, p, o, 1);
}
static int read_u32(const uint8_t* b, size_t sz, uint64_t* p, uint32_t* o) {
    return read_bytes(b, sz, p, o, 4);
}
static int read_u64(const uint8_t* b, size_t sz, uint64_t* p, uint64_t* o) {
    return read_bytes(b, sz, p, o, 8);
}

static int read_gguf_str(const uint8_t* b, size_t sz, uint64_t* p,
                         bdna_gguf_str_t* out) {
    uint64_t len = 0;
    if (!read_u64(b, sz, p, &len)) return 0;
    if (len > GGUF_MAX_STRING_LEN) return 0;
    uint64_t end = 0;
    if (!safe_add_u64(*p, len, &end) || end > (uint64_t)sz) return 0;
    out->ptr = (const char*)(b + *p);
    out->len = len;
    *p = end;
    return 1;
}

static int str_eq_cstr(bdna_gguf_str_t s, const char* c) {
    size_t clen = strlen(c);
    return s.len == (uint64_t)clen && (clen == 0 || memcmp(s.ptr, c, clen) == 0);
}

static int str_eq(bdna_gguf_str_t a, bdna_gguf_str_t b) {
    return a.len == b.len && (a.len == 0 || memcmp(a.ptr, b.ptr, (size_t)a.len) == 0);
}

static uint64_t scalar_val_size(uint32_t t) {
    switch (t) {
        case BDNA_GGUF_TYPE_UINT8:
        case BDNA_GGUF_TYPE_INT8:
        case BDNA_GGUF_TYPE_BOOL:    return 1;
        case BDNA_GGUF_TYPE_UINT16:
        case BDNA_GGUF_TYPE_INT16:   return 2;
        case BDNA_GGUF_TYPE_UINT32:
        case BDNA_GGUF_TYPE_INT32:
        case BDNA_GGUF_TYPE_FLOAT32: return 4;
        case BDNA_GGUF_TYPE_UINT64:
        case BDNA_GGUF_TYPE_INT64:
        case BDNA_GGUF_TYPE_FLOAT64: return 8;
        default: return 0;
    }
}

static int skip_gguf_value(const uint8_t* b, size_t sz, uint64_t* p,
                           uint32_t type, int depth) {
    if (depth > 8) return 0;
    uint64_t s = scalar_val_size(type);
    if (s > 0) {
        if (type == BDNA_GGUF_TYPE_BOOL) {
            uint8_t v = 0;
            if (!read_u8(b, sz, p, &v) || v > 1) return 0;
            return 1;
        }
        return read_bytes(b, sz, p, NULL, s);
    }
    if (type == BDNA_GGUF_TYPE_STRING) {
        bdna_gguf_str_t tmp;
        return read_gguf_str(b, sz, p, &tmp);
    }
    if (type == BDNA_GGUF_TYPE_ARRAY) {
        uint32_t etype = 0;
        uint64_t len = 0;
        if (!read_u32(b, sz, p, &etype)) return 0;
        if (!read_u64(b, sz, p, &len)) return 0;
        if (len > GGUF_MAX_ARRAY_LEN) return 0;
        uint64_t es = scalar_val_size(etype);
        if (es > 0 && etype != BDNA_GGUF_TYPE_BOOL) {
            uint64_t total = 0;
            if (!safe_mul_u64(len, es, &total)) return 0;
            return read_bytes(b, sz, p, NULL, total);
        }
        for (uint64_t i = 0; i < len; i++) {
            if (!skip_gguf_value(b, sz, p, etype, depth + 1)) return 0;
        }
        return 1;
    }
    return 0;
}

const char* bdna_ggml_type_name(uint32_t type) {
    switch (type) {
        case BDNA_GGML_TYPE_F32:     return "F32";
        case BDNA_GGML_TYPE_F16:     return "F16";
        case BDNA_GGML_TYPE_Q4_0:    return "Q4_0";
        case BDNA_GGML_TYPE_Q4_1:    return "Q4_1";
        case BDNA_GGML_TYPE_Q5_0:    return "Q5_0";
        case BDNA_GGML_TYPE_Q5_1:    return "Q5_1";
        case BDNA_GGML_TYPE_Q8_0:    return "Q8_0";
        case BDNA_GGML_TYPE_Q8_1:    return "Q8_1";
        case BDNA_GGML_TYPE_Q2_K:    return "Q2_K";
        case BDNA_GGML_TYPE_Q3_K:    return "Q3_K";
        case BDNA_GGML_TYPE_Q4_K:    return "Q4_K";
        case BDNA_GGML_TYPE_Q5_K:    return "Q5_K";
        case BDNA_GGML_TYPE_Q6_K:    return "Q6_K";
        case BDNA_GGML_TYPE_Q8_K:    return "Q8_K";
        case BDNA_GGML_TYPE_IQ2_XXS: return "IQ2_XXS";
        case BDNA_GGML_TYPE_IQ2_XS:  return "IQ2_XS";
        case BDNA_GGML_TYPE_IQ3_XXS: return "IQ3_XXS";
        case BDNA_GGML_TYPE_IQ1_S:   return "IQ1_S";
        case BDNA_GGML_TYPE_IQ4_NL:  return "IQ4_NL";
        case BDNA_GGML_TYPE_IQ3_S:   return "IQ3_S";
        case BDNA_GGML_TYPE_IQ2_S:   return "IQ2_S";
        case BDNA_GGML_TYPE_IQ4_XS:  return "IQ4_XS";
        case BDNA_GGML_TYPE_I8:      return "I8";
        case BDNA_GGML_TYPE_I16:     return "I16";
        case BDNA_GGML_TYPE_I32:     return "I32";
        case BDNA_GGML_TYPE_I64:     return "I64";
        case BDNA_GGML_TYPE_F64:     return "F64";
        case BDNA_GGML_TYPE_IQ1_M:   return "IQ1_M";
        case BDNA_GGML_TYPE_BF16:    return "BF16";
        case BDNA_GGML_TYPE_TQ1_0:   return "TQ1_0";
        case BDNA_GGML_TYPE_TQ2_0:   return "TQ2_0";
        default:                     return "UNKNOWN";
    }
}

uint64_t bdna_ggml_type_block_size(uint32_t type) {
    switch (type) {
        case BDNA_GGML_TYPE_F32:
        case BDNA_GGML_TYPE_F16:
        case BDNA_GGML_TYPE_BF16:
        case BDNA_GGML_TYPE_I8:
        case BDNA_GGML_TYPE_I16:
        case BDNA_GGML_TYPE_I32:
        case BDNA_GGML_TYPE_I64:
        case BDNA_GGML_TYPE_F64:  return 1;
        case BDNA_GGML_TYPE_Q4_0:
        case BDNA_GGML_TYPE_Q4_1:
        case BDNA_GGML_TYPE_Q5_0:
        case BDNA_GGML_TYPE_Q5_1:
        case BDNA_GGML_TYPE_Q8_0:
        case BDNA_GGML_TYPE_Q8_1:
        case BDNA_GGML_TYPE_IQ4_NL: return 32;
        case BDNA_GGML_TYPE_Q2_K:
        case BDNA_GGML_TYPE_Q3_K:
        case BDNA_GGML_TYPE_Q4_K:
        case BDNA_GGML_TYPE_Q5_K:
        case BDNA_GGML_TYPE_Q6_K:
        case BDNA_GGML_TYPE_Q8_K:
        case BDNA_GGML_TYPE_IQ2_XXS:
        case BDNA_GGML_TYPE_IQ2_XS:
        case BDNA_GGML_TYPE_IQ3_XXS:
        case BDNA_GGML_TYPE_IQ1_S:
        case BDNA_GGML_TYPE_IQ3_S:
        case BDNA_GGML_TYPE_IQ2_S:
        case BDNA_GGML_TYPE_IQ4_XS:
        case BDNA_GGML_TYPE_IQ1_M:
        case BDNA_GGML_TYPE_TQ1_0:
        case BDNA_GGML_TYPE_TQ2_0: return 256;
        default: return 0;
    }
}

uint64_t bdna_ggml_type_block_bytes(uint32_t type) {
    switch (type) {
        case BDNA_GGML_TYPE_F32:  return 4;
        case BDNA_GGML_TYPE_F16:  return 2;
        case BDNA_GGML_TYPE_BF16: return 2;
        case BDNA_GGML_TYPE_I8:   return 1;
        case BDNA_GGML_TYPE_I16:  return 2;
        case BDNA_GGML_TYPE_I32:  return 4;
        case BDNA_GGML_TYPE_I64:  return 8;
        case BDNA_GGML_TYPE_F64:  return 8;
        case BDNA_GGML_TYPE_Q4_0: return 18;
        case BDNA_GGML_TYPE_Q4_1: return 20;
        case BDNA_GGML_TYPE_Q5_0: return 22;
        case BDNA_GGML_TYPE_Q5_1: return 24;
        case BDNA_GGML_TYPE_Q8_0: return 34;
        case BDNA_GGML_TYPE_Q8_1: return 36;
        case BDNA_GGML_TYPE_Q2_K: return 84;
        case BDNA_GGML_TYPE_Q3_K: return 110;
        case BDNA_GGML_TYPE_Q4_K: return 144;
        case BDNA_GGML_TYPE_Q5_K: return 176;
        case BDNA_GGML_TYPE_Q6_K: return 210;
        case BDNA_GGML_TYPE_Q8_K: return 292;
        default: return 0;
    }
}

int bdna_ggml_type_supported_qwen3(uint32_t type) {
    switch (type) {
        case BDNA_GGML_TYPE_F32:
        case BDNA_GGML_TYPE_F16:
        case BDNA_GGML_TYPE_BF16:
        case BDNA_GGML_TYPE_Q4_0:
        case BDNA_GGML_TYPE_Q4_1:
        case BDNA_GGML_TYPE_Q8_0:
        case BDNA_GGML_TYPE_Q4_K:
        case BDNA_GGML_TYPE_Q5_K:
        case BDNA_GGML_TYPE_Q6_K:
            return 1;
        default:
            return 0;
    }
}

bdna_status_t bdna_ggml_tensor_bytes(const uint64_t* dims, uint32_t n_dims,
                                     uint32_t type, uint64_t* out_bytes) {
    if (!dims || !out_bytes || n_dims == 0 || n_dims > BDNA_GGUF_MAX_DIMS) {
        return BDNA_ERR_INVALID;
    }
    uint64_t blck = bdna_ggml_type_block_size(type);
    uint64_t bsz  = bdna_ggml_type_block_bytes(type);
    if (blck == 0 || bsz == 0) return BDNA_ERR_UNSUPPORTED;
    if (dims[0] == 0 || (dims[0] % blck) != 0) return BDNA_ERR_CORRUPT;

    uint64_t ne = 1;
    for (uint32_t d = 0; d < n_dims; d++) {
        if (dims[d] == 0) return BDNA_ERR_CORRUPT;
        if (!safe_mul_u64(ne, dims[d], &ne)) return BDNA_ERR_CORRUPT;
    }
    uint64_t n_blocks = ne / blck;
    uint64_t total = 0;
    if (!safe_mul_u64(n_blocks, bsz, &total)) return BDNA_ERR_CORRUPT;
    *out_bytes = total;
    return BDNA_OK;
}

static int str_hash_insert(uint64_t* table, uint64_t cap, const bdna_gguf_tensor_t* tensors,
                           uint64_t idx) {
    bdna_gguf_str_t s = tensors[idx].name;
    uint64_t h = 14695981039346656037ULL;
    for (uint64_t i = 0; i < s.len; i++) {
        h ^= (uint8_t)s.ptr[i];
        h *= 1099511628211ULL;
    }
    uint64_t mask = cap - 1;
    uint64_t slot = h & mask;
    while (table[slot] != UINT64_MAX) {
        if (str_eq(tensors[table[slot]].name, s)) return 0; /* duplicate */
        slot = (slot + 1) & mask;
    }
    table[slot] = idx;
    return 1;
}

bdna_status_t bdna_gguf_open(const char* path, bdna_gguf_t** out,
                             char* err, size_t err_cap) {
    if (!path || !out) {
        set_err(err, err_cap, "NULL path or output pointer");
        return BDNA_ERR_INVALID;
    }
    *out = NULL;

    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        set_err(err, err_cap, "open(%s) failed: %s", path, strerror(errno));
        return BDNA_ERR_IO;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        set_err(err, err_cap, "not a regular file: %s", path);
        close(fd);
        return BDNA_ERR_IO;
    }
    if (st.st_size < 24) {
        set_err(err, err_cap, "file too small for GGUF header (%lld bytes)",
                (long long)st.st_size);
        close(fd);
        return BDNA_ERR_CORRUPT;
    }

    size_t fsz = (size_t)st.st_size;
    void* map = mmap(NULL, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) {
        set_err(err, err_cap, "mmap(%s) failed: %s", path, strerror(errno));
        close(fd);
        return BDNA_ERR_NOMEM;
    }

    bdna_gguf_t* g = (bdna_gguf_t*)calloc(1, sizeof(*g));
    if (!g) {
        munmap(map, fsz);
        close(fd);
        set_err(err, err_cap, "OOM allocating GGUF handle");
        return BDNA_ERR_NOMEM;
    }
    g->fd = fd;
    g->map = (const uint8_t*)map;
    g->file_size = fsz;
    g->alignment = BDNA_GGUF_DEFAULT_ALIGNMENT;

    uint64_t pos = 0;
    char magic[4];
    if (!read_bytes(g->map, fsz, &pos, magic, 4) ||
        memcmp(magic, BDNA_GGUF_MAGIC, 4) != 0) {
        set_err(err, err_cap, "invalid GGUF magic");
        bdna_gguf_close(g);
        return BDNA_ERR_CORRUPT;
    }
    if (!read_u32(g->map, fsz, &pos, &g->version) ||
        (g->version != 2 && g->version != 3)) {
        set_err(err, err_cap, "unsupported GGUF version %u (expected 2 or 3)",
                g->version);
        bdna_gguf_close(g);
        return BDNA_ERR_UNSUPPORTED;
    }
    if (!read_u64(g->map, fsz, &pos, &g->tensor_count) ||
        !read_u64(g->map, fsz, &pos, &g->kv_count)) {
        set_err(err, err_cap, "truncated GGUF counts");
        bdna_gguf_close(g);
        return BDNA_ERR_CORRUPT;
    }
    if (g->kv_count > GGUF_MAX_KV_COUNT || g->tensor_count > GGUF_MAX_TENSOR_COUNT) {
        set_err(err, err_cap, "GGUF counts exceed safety limits (kv=%" PRIu64 " t=%" PRIu64 ")",
                g->kv_count, g->tensor_count);
        bdna_gguf_close(g);
        return BDNA_ERR_CORRUPT;
    }

    if (g->kv_count > 0) {
        g->kvs = (bdna_gguf_kv_t*)calloc((size_t)g->kv_count, sizeof(*g->kvs));
        if (!g->kvs) {
            set_err(err, err_cap, "OOM allocating KV table");
            bdna_gguf_close(g);
            return BDNA_ERR_NOMEM;
        }
    }

    for (uint64_t i = 0; i < g->kv_count; i++) {
        bdna_gguf_kv_t* kv = &g->kvs[i];
        if (!read_gguf_str(g->map, fsz, &pos, &kv->key)) {
            set_err(err, err_cap, "truncated KV key at index %" PRIu64, i);
            bdna_gguf_close(g);
            return BDNA_ERR_CORRUPT;
        }
        uint32_t vtype = 0;
        if (!read_u32(g->map, fsz, &pos, &vtype)) {
            set_err(err, err_cap, "truncated KV type at index %" PRIu64, i);
            bdna_gguf_close(g);
            return BDNA_ERR_CORRUPT;
        }
        kv->type = (bdna_gguf_val_type_t)vtype;
        if (vtype == BDNA_GGUF_TYPE_ARRAY) {
            uint32_t etype = 0;
            uint64_t alen = 0;
            if (!read_u32(g->map, fsz, &pos, &etype) ||
                !read_u64(g->map, fsz, &pos, &alen) ||
                alen > GGUF_MAX_ARRAY_LEN) {
                set_err(err, err_cap, "invalid array KV at index %" PRIu64, i);
                bdna_gguf_close(g);
                return BDNA_ERR_CORRUPT;
            }
            kv->elem_type = (bdna_gguf_val_type_t)etype;
            kv->array_len = alen;
            kv->value_offset = pos;
            uint64_t es = scalar_val_size(etype);
            if (es > 0 && etype != BDNA_GGUF_TYPE_BOOL) {
                uint64_t total = 0;
                if (!safe_mul_u64(alen, es, &total) ||
                    !read_bytes(g->map, fsz, &pos, NULL, total)) {
                    set_err(err, err_cap, "truncated array KV payload at %" PRIu64, i);
                    bdna_gguf_close(g);
                    return BDNA_ERR_CORRUPT;
                }
            } else {
                for (uint64_t j = 0; j < alen; j++) {
                    if (!skip_gguf_value(g->map, fsz, &pos, etype, 1)) {
                        set_err(err, err_cap, "invalid array elem at KV %" PRIu64, i);
                        bdna_gguf_close(g);
                        return BDNA_ERR_CORRUPT;
                    }
                }
            }
            kv->value_size = pos - kv->value_offset;
        } else {
            kv->value_offset = pos;
            if (!skip_gguf_value(g->map, fsz, &pos, vtype, 0)) {
                set_err(err, err_cap, "invalid KV value at index %" PRIu64, i);
                bdna_gguf_close(g);
                return BDNA_ERR_CORRUPT;
            }
            kv->value_size = pos - kv->value_offset;
        }

        if (str_eq_cstr(kv->key, "general.alignment")) {
            uint32_t align = 0;
            if (kv->type != BDNA_GGUF_TYPE_UINT32 || kv->value_size != 4) {
                set_err(err, err_cap, "general.alignment must be uint32");
                bdna_gguf_close(g);
                return BDNA_ERR_CORRUPT;
            }
            memcpy(&align, g->map + kv->value_offset, 4);
            if (align == 0 || (align & (align - 1u)) != 0 || align > (1u << 20)) {
                set_err(err, err_cap, "invalid general.alignment %u", align);
                bdna_gguf_close(g);
                return BDNA_ERR_CORRUPT;
            }
            g->alignment = align;
        }
    }

    if (g->tensor_count > 0) {
        g->tensors = (bdna_gguf_tensor_t*)calloc((size_t)g->tensor_count,
                                                 sizeof(*g->tensors));
        if (!g->tensors) {
            set_err(err, err_cap, "OOM allocating tensor table");
            bdna_gguf_close(g);
            return BDNA_ERR_NOMEM;
        }
    }

    /* Hash table to detect duplicate tensor names in O(N). */
    uint64_t hcap = 16;
    while (hcap < g->tensor_count * 2 + 16) hcap <<= 1;
    uint64_t* htab = (uint64_t*)malloc((size_t)hcap * sizeof(uint64_t));
    if (!htab) {
        set_err(err, err_cap, "OOM allocating duplicate check table");
        bdna_gguf_close(g);
        return BDNA_ERR_NOMEM;
    }
    for (uint64_t i = 0; i < hcap; i++) htab[i] = UINT64_MAX;

    for (uint64_t i = 0; i < g->tensor_count; i++) {
        bdna_gguf_tensor_t* t = &g->tensors[i];
        if (!read_gguf_str(g->map, fsz, &pos, &t->name)) {
            free(htab);
            set_err(err, err_cap, "truncated tensor name at %" PRIu64, i);
            bdna_gguf_close(g);
            return BDNA_ERR_CORRUPT;
        }
        if (!read_u32(g->map, fsz, &pos, &t->n_dims) ||
            t->n_dims == 0 || t->n_dims > BDNA_GGUF_MAX_DIMS) {
            free(htab);
            set_err(err, err_cap, "invalid tensor n_dims=%u at %" PRIu64,
                    t->n_dims, i);
            bdna_gguf_close(g);
            return BDNA_ERR_CORRUPT;
        }
        for (uint32_t d = 0; d < t->n_dims; d++) {
            if (!read_u64(g->map, fsz, &pos, &t->dims[d]) || t->dims[d] == 0) {
                free(htab);
                set_err(err, err_cap, "invalid tensor dim at %" PRIu64, i);
                bdna_gguf_close(g);
                return BDNA_ERR_CORRUPT;
            }
        }
        if (!read_u32(g->map, fsz, &pos, &t->type) ||
            !read_u64(g->map, fsz, &pos, &t->rel_offset)) {
            free(htab);
            set_err(err, err_cap, "truncated tensor metadata at %" PRIu64, i);
            bdna_gguf_close(g);
            return BDNA_ERR_CORRUPT;
        }
        if (!str_hash_insert(htab, hcap, g->tensors, i)) {
            free(htab);
            set_err(err, err_cap, "duplicate tensor name at %" PRIu64, i);
            bdna_gguf_close(g);
            return BDNA_ERR_CORRUPT;
        }
        bdna_status_t st_sz = bdna_ggml_tensor_bytes(t->dims, t->n_dims,
                                                     t->type, &t->byte_size);
        if (st_sz != BDNA_OK) {
            free(htab);
            set_err(err, err_cap, "invalid/unsupported tensor type %u (%s) at %" PRIu64,
                    t->type, bdna_ggml_type_name(t->type), i);
            bdna_gguf_close(g);
            return st_sz;
        }
    }
    free(htab);

    uint64_t mask = g->alignment - 1u;
    uint64_t aligned = 0;
    if (!safe_add_u64(pos, mask, &aligned)) {
        set_err(err, err_cap, "overflow aligning data offset");
        bdna_gguf_close(g);
        return BDNA_ERR_CORRUPT;
    }
    g->data_offset = aligned & ~mask;
    if (g->data_offset > (uint64_t)fsz) {
        set_err(err, err_cap, "GGUF data offset exceeds file size");
        bdna_gguf_close(g);
        return BDNA_ERR_CORRUPT;
    }

    for (uint64_t i = 0; i < g->tensor_count; i++) {
        bdna_gguf_tensor_t* t = &g->tensors[i];
        uint64_t start = 0, end = 0;
        if ((t->rel_offset & mask) != 0) {
            set_err(err, err_cap, "tensor %" PRIu64 " offset not aligned to %" PRIu64,
                    i, g->alignment);
            bdna_gguf_close(g);
            return BDNA_ERR_CORRUPT;
        }
        if (!safe_add_u64(g->data_offset, t->rel_offset, &start) ||
            !safe_add_u64(start, t->byte_size, &end) ||
            end > (uint64_t)fsz) {
            set_err(err, err_cap, "tensor %" PRIu64 " exceeds file bounds", i);
            bdna_gguf_close(g);
            return BDNA_ERR_CORRUPT;
        }
        t->data = g->map + start;
    }

    *out = g;
    return BDNA_OK;
}

void bdna_gguf_close(bdna_gguf_t* g) {
    if (!g) return;
    free(g->kvs);
    free(g->tensors);
    if (g->map && g->file_size > 0) munmap((void*)g->map, g->file_size);
    if (g->fd >= 0) close(g->fd);
    free(g);
}

const bdna_gguf_kv_t* bdna_gguf_find_kv(const bdna_gguf_t* g, const char* key) {
    if (!g || !key) return NULL;
    for (uint64_t i = 0; i < g->kv_count; i++) {
        if (str_eq_cstr(g->kvs[i].key, key)) return &g->kvs[i];
    }
    return NULL;
}

const bdna_gguf_tensor_t* bdna_gguf_find_tensor(const bdna_gguf_t* g,
                                                const char* name) {
    if (!g || !name) return NULL;
    for (uint64_t i = 0; i < g->tensor_count; i++) {
        if (str_eq_cstr(g->tensors[i].name, name)) return &g->tensors[i];
    }
    return NULL;
}

int bdna_gguf_get_u32(const bdna_gguf_t* g, const char* key, uint32_t* out) {
    const bdna_gguf_kv_t* kv = bdna_gguf_find_kv(g, key);
    if (!kv || kv->type != BDNA_GGUF_TYPE_UINT32 || kv->value_size != 4 || !out) return 0;
    memcpy(out, g->map + kv->value_offset, 4);
    return 1;
}

int bdna_gguf_get_i32(const bdna_gguf_t* g, const char* key, int32_t* out) {
    const bdna_gguf_kv_t* kv = bdna_gguf_find_kv(g, key);
    if (!kv || kv->type != BDNA_GGUF_TYPE_INT32 || kv->value_size != 4 || !out) return 0;
    memcpy(out, g->map + kv->value_offset, 4);
    return 1;
}

int bdna_gguf_get_u64(const bdna_gguf_t* g, const char* key, uint64_t* out) {
    const bdna_gguf_kv_t* kv = bdna_gguf_find_kv(g, key);
    if (!kv || kv->type != BDNA_GGUF_TYPE_UINT64 || kv->value_size != 8 || !out) return 0;
    memcpy(out, g->map + kv->value_offset, 8);
    return 1;
}

int bdna_gguf_get_f32(const bdna_gguf_t* g, const char* key, float* out) {
    const bdna_gguf_kv_t* kv = bdna_gguf_find_kv(g, key);
    if (!kv || kv->type != BDNA_GGUF_TYPE_FLOAT32 || kv->value_size != 4 || !out) return 0;
    memcpy(out, g->map + kv->value_offset, 4);
    return 1;
}

int bdna_gguf_get_bool(const bdna_gguf_t* g, const char* key, int* out) {
    const bdna_gguf_kv_t* kv = bdna_gguf_find_kv(g, key);
    if (!kv || kv->type != BDNA_GGUF_TYPE_BOOL || kv->value_size != 1 || !out) return 0;
    *out = g->map[kv->value_offset] != 0;
    return 1;
}

int bdna_gguf_get_str(const bdna_gguf_t* g, const char* key, bdna_gguf_str_t* out) {
    const bdna_gguf_kv_t* kv = bdna_gguf_find_kv(g, key);
    if (!kv || kv->type != BDNA_GGUF_TYPE_STRING || kv->value_size < 8 || !out) return 0;
    uint64_t p = kv->value_offset;
    return read_gguf_str(g->map, g->file_size, &p, out);
}

int bdna_gguf_get_str_array_elem(const bdna_gguf_t* g,
                                 const bdna_gguf_kv_t* kv, uint64_t idx,
                                 uint64_t* cursor, bdna_gguf_str_t* out) {
    if (!g || !kv || !cursor || !out) return 0;
    if (kv->type != BDNA_GGUF_TYPE_ARRAY ||
        kv->elem_type != BDNA_GGUF_TYPE_STRING || idx >= kv->array_len) return 0;
    if (idx == 0) *cursor = kv->value_offset;
    uint64_t limit = kv->value_offset + kv->value_size;
    if (*cursor > limit) return 0;
    if (!read_gguf_str(g->map, (size_t)limit, cursor, out)) return 0;
    return 1;
}

void bdna_gguf_inspect(const bdna_gguf_t* g, FILE* out) {
    if (!g || !out) return;
    bdna_gguf_str_t arch = { "unknown", 7 };
    bdna_gguf_get_str(g, "general.architecture", &arch);

    fprintf(out, "GGUF version:       %u\n", g->version);
    fprintf(out, "File size:          %zu bytes (%.2f MiB)\n",
            g->file_size, (double)g->file_size / (1024.0 * 1024.0));
    fprintf(out, "Alignment:          %" PRIu64 "\n", g->alignment);
    fprintf(out, "Data offset:        %" PRIu64 "\n", g->data_offset);
    fprintf(out, "Metadata KVs:       %" PRIu64 "\n", g->kv_count);
    fprintf(out, "Tensors:            %" PRIu64 "\n", g->tensor_count);
    fprintf(out, "Architecture:       %.*s\n", (int)arch.len, arch.ptr);

    char key[128];
    uint32_t u32 = 0;
    float f32 = 0.0f;
    snprintf(key, sizeof(key), "%.*s.block_count", (int)arch.len, arch.ptr);
    if (bdna_gguf_get_u32(g, key, &u32)) fprintf(out, "Layers:             %u\n", u32);
    snprintf(key, sizeof(key), "%.*s.embedding_length", (int)arch.len, arch.ptr);
    if (bdna_gguf_get_u32(g, key, &u32)) fprintf(out, "Hidden size:        %u\n", u32);
    snprintf(key, sizeof(key), "%.*s.feed_forward_length", (int)arch.len, arch.ptr);
    if (bdna_gguf_get_u32(g, key, &u32)) fprintf(out, "FFN size:           %u\n", u32);
    snprintf(key, sizeof(key), "%.*s.attention.head_count", (int)arch.len, arch.ptr);
    if (bdna_gguf_get_u32(g, key, &u32)) fprintf(out, "Attention heads:    %u\n", u32);
    snprintf(key, sizeof(key), "%.*s.attention.head_count_kv", (int)arch.len, arch.ptr);
    if (bdna_gguf_get_u32(g, key, &u32)) fprintf(out, "KV heads:           %u\n", u32);
    snprintf(key, sizeof(key), "%.*s.attention.key_length", (int)arch.len, arch.ptr);
    if (bdna_gguf_get_u32(g, key, &u32)) fprintf(out, "Head dim (K):       %u\n", u32);
    snprintf(key, sizeof(key), "%.*s.attention.layer_norm_rms_epsilon", (int)arch.len, arch.ptr);
    if (bdna_gguf_get_f32(g, key, &f32)) fprintf(out, "RMSNorm eps:        %.3e\n", (double)f32);
    snprintf(key, sizeof(key), "%.*s.rope.freq_base", (int)arch.len, arch.ptr);
    if (bdna_gguf_get_f32(g, key, &f32)) fprintf(out, "RoPE freq base:     %.1f\n", (double)f32);
    snprintf(key, sizeof(key), "%.*s.context_length", (int)arch.len, arch.ptr);
    if (bdna_gguf_get_u32(g, key, &u32)) fprintf(out, "Context length:     %u\n", u32);

    const bdna_gguf_kv_t* toks = bdna_gguf_find_kv(g, "tokenizer.ggml.tokens");
    if (toks && toks->type == BDNA_GGUF_TYPE_ARRAY) {
        fprintf(out, "Vocabulary size:    %" PRIu64 "\n", toks->array_len);
    }
    fprintf(out, "Tied embeddings:    %s\n",
            bdna_gguf_find_tensor(g, "output.weight") ? "no (output.weight present)" : "yes (uses token_embd.weight)");

    uint64_t counts[64] = {0};
    uint64_t bytes_by_type[64] = {0};
    uint64_t unsupported = 0;
    for (uint64_t i = 0; i < g->tensor_count; i++) {
        uint32_t ty = g->tensors[i].type;
        if (ty < 64) {
            counts[ty]++;
            bytes_by_type[ty] += g->tensors[i].byte_size;
        }
        if (!bdna_ggml_type_supported_qwen3(ty)) unsupported++;
    }
    fprintf(out, "Tensor types:\n");
    for (uint32_t ty = 0; ty < 64; ty++) {
        if (counts[ty] > 0) {
            fprintf(out, "  %-8s %4" PRIu64 " tensors  %8.2f MiB  (%s)\n",
                    bdna_ggml_type_name(ty), counts[ty],
                    (double)bytes_by_type[ty] / (1024.0 * 1024.0),
                    bdna_ggml_type_supported_qwen3(ty) ? "supported" : "UNSUPPORTED");
        }
    }
    fprintf(out, "Unsupported count:  %" PRIu64 "\n", unsupported);
}
