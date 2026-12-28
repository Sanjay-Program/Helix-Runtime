#include "bdna_gguf.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures = 0;

#define CHECK(expr)                                                          \
    do {                                                                     \
        if (!(expr)) {                                                       \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr); \
            failures++;                                                      \
        }                                                                    \
    } while (0)

typedef struct {
    uint8_t* data;
    size_t len;
    size_t cap;
} buf_t;

static void buf_put(buf_t* b, const void* src, size_t n) {
    if (b->len + n > b->cap) {
        size_t ncap = b->cap ? b->cap * 2 : 256;
        while (ncap < b->len + n) ncap *= 2;
        b->data = (uint8_t*)realloc(b->data, ncap);
        b->cap = ncap;
    }
    memcpy(b->data + b->len, src, n);
    b->len += n;
}
static void put_u32(buf_t* b, uint32_t v) { buf_put(b, &v, 4); }
static void put_u64(buf_t* b, uint64_t v) { buf_put(b, &v, 8); }
static void put_f32(buf_t* b, float v) { buf_put(b, &v, 4); }
static void put_str(buf_t* b, const char* s) {
    uint64_t n = strlen(s);
    put_u64(b, n);
    buf_put(b, s, (size_t)n);
}

static int write_tmp(const char* path, const uint8_t* data, size_t len) {
    FILE* f = fopen(path, "wb");
    if (!f) return 0;
    size_t w = fwrite(data, 1, len, f);
    fclose(f);
    return w == len;
}

static void build_valid_gguf(buf_t* b, const char* tensor_name, uint64_t rel_off,
                             uint32_t ttype, uint64_t d0, int dup_tensor) {
    memset(b, 0, sizeof(*b));
    buf_put(b, "GGUF", 4);
    put_u32(b, 3);
    put_u64(b, dup_tensor ? 2 : 1);
    put_u64(b, 2);

    put_str(b, "general.architecture");
    put_u32(b, BDNA_GGUF_TYPE_STRING);
    put_str(b, "qwen3");

    put_str(b, "test.value");
    put_u32(b, BDNA_GGUF_TYPE_FLOAT32);
    put_f32(b, 3.25f);

    put_str(b, tensor_name);
    put_u32(b, 1);
    put_u64(b, d0);
    put_u32(b, ttype);
    put_u64(b, rel_off);

    if (dup_tensor) {
        put_str(b, tensor_name);
        put_u32(b, 1);
        put_u64(b, d0);
        put_u32(b, ttype);
        put_u64(b, rel_off);
    }

    while ((b->len % 32) != 0) {
        uint8_t z = 0;
        buf_put(b, &z, 1);
    }
    for (uint64_t i = 0; i < d0; i++) put_f32(b, (float)i);
}

int main(void) {
    const char* path = "/tmp/bdna_test_gguf.gguf";
    char err[256] = {0};
    bdna_gguf_t* g = NULL;

    /* 1. Valid synthetic GGUF v3 */
    buf_t b;
    build_valid_gguf(&b, "w0", 0, BDNA_GGML_TYPE_F32, 8, 0);
    CHECK(write_tmp(path, b.data, b.len));
    free(b.data);

    CHECK(bdna_gguf_open(path, &g, err, sizeof(err)) == BDNA_OK);
    if (g) {
        bdna_gguf_str_t arch = {0};
        float fv = 0.0f;
        CHECK(g->version == 3);
        CHECK(g->tensor_count == 1);
        CHECK(g->kv_count == 2);
        CHECK(bdna_gguf_get_str(g, "general.architecture", &arch));
        CHECK(arch.len == 5 && memcmp(arch.ptr, "qwen3", 5) == 0);
        CHECK(bdna_gguf_get_f32(g, "test.value", &fv) && fv == 3.25f);
        const bdna_gguf_tensor_t* t = bdna_gguf_find_tensor(g, "w0");
        CHECK(t != NULL && t->byte_size == 32);
        CHECK(t != NULL && ((const float*)t->data)[7] == 7.0f);
        bdna_gguf_close(g);
    }

    /* 2. Bad magic */
    uint8_t bad_magic[32] = "XXXX\x03\x00\x00\x00";
    CHECK(write_tmp(path, bad_magic, sizeof(bad_magic)));
    CHECK(bdna_gguf_open(path, &g, err, sizeof(err)) != BDNA_OK && g == NULL);

    /* 3. Unsupported version */
    uint8_t bad_ver[32] = "GGUF\x09\x00\x00\x00";
    CHECK(write_tmp(path, bad_ver, sizeof(bad_ver)));
    CHECK(bdna_gguf_open(path, &g, err, sizeof(err)) == BDNA_ERR_UNSUPPORTED);

    /* 4. Duplicate tensor name */
    build_valid_gguf(&b, "dup", 0, BDNA_GGML_TYPE_F32, 8, 1);
    CHECK(write_tmp(path, b.data, b.len));
    free(b.data);
    CHECK(bdna_gguf_open(path, &g, err, sizeof(err)) == BDNA_ERR_CORRUPT);

    /* 5. Out-of-bounds offset */
    build_valid_gguf(&b, "oob", 4096, BDNA_GGML_TYPE_F32, 8, 0);
    CHECK(write_tmp(path, b.data, b.len));
    free(b.data);
    CHECK(bdna_gguf_open(path, &g, err, sizeof(err)) == BDNA_ERR_CORRUPT);

    /* 6. Unaligned offset */
    build_valid_gguf(&b, "unalign", 4, BDNA_GGML_TYPE_F32, 8, 0);
    CHECK(write_tmp(path, b.data, b.len));
    free(b.data);
    CHECK(bdna_gguf_open(path, &g, err, sizeof(err)) == BDNA_ERR_CORRUPT);

    /* 7. Truncated file */
    build_valid_gguf(&b, "trunc", 0, BDNA_GGML_TYPE_F32, 8, 0);
    CHECK(write_tmp(path, b.data, b.len - 4));
    free(b.data);
    CHECK(bdna_gguf_open(path, &g, err, sizeof(err)) == BDNA_ERR_CORRUPT);

    /* 8. Overflow check in tensor_bytes */
    uint64_t big[2] = { UINT64_MAX / 2, 16 };
    uint64_t out_b = 0;
    CHECK(bdna_ggml_tensor_bytes(big, 2, BDNA_GGML_TYPE_F32, &out_b) != BDNA_OK);

    /* 9. Missing file */
    CHECK(bdna_gguf_open("/nonexistent/bdna_no_such.gguf", &g, err, sizeof(err)) == BDNA_ERR_IO);

    remove(path);
    if (failures > 0) {
        fprintf(stderr, "test_gguf: %d failures\n", failures);
        return 1;
    }
    printf("test_gguf: PASS\n");
    return 0;
}
