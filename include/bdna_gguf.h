#ifndef BDNA_GGUF_H
#define BDNA_GGUF_H

#include "bdna.h"
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BDNA_GGUF_MAGIC "GGUF"
#define BDNA_GGUF_DEFAULT_ALIGNMENT 32u
#define BDNA_GGUF_MAX_DIMS 4u

/* GGML tensor types matching the GGUF binary specification. */
typedef enum {
    BDNA_GGML_TYPE_F32     = 0,
    BDNA_GGML_TYPE_F16     = 1,
    BDNA_GGML_TYPE_Q4_0    = 2,
    BDNA_GGML_TYPE_Q4_1    = 3,
    BDNA_GGML_TYPE_Q5_0    = 6,
    BDNA_GGML_TYPE_Q5_1    = 7,
    BDNA_GGML_TYPE_Q8_0    = 8,
    BDNA_GGML_TYPE_Q8_1    = 9,
    BDNA_GGML_TYPE_Q2_K    = 10,
    BDNA_GGML_TYPE_Q3_K    = 11,
    BDNA_GGML_TYPE_Q4_K    = 12,
    BDNA_GGML_TYPE_Q5_K    = 13,
    BDNA_GGML_TYPE_Q6_K    = 14,
    BDNA_GGML_TYPE_Q8_K    = 15,
    BDNA_GGML_TYPE_IQ2_XXS = 16,
    BDNA_GGML_TYPE_IQ2_XS  = 17,
    BDNA_GGML_TYPE_IQ3_XXS = 18,
    BDNA_GGML_TYPE_IQ1_S   = 19,
    BDNA_GGML_TYPE_IQ4_NL  = 20,
    BDNA_GGML_TYPE_IQ3_S   = 21,
    BDNA_GGML_TYPE_IQ2_S   = 22,
    BDNA_GGML_TYPE_IQ4_XS  = 23,
    BDNA_GGML_TYPE_I8      = 24,
    BDNA_GGML_TYPE_I16     = 25,
    BDNA_GGML_TYPE_I32     = 26,
    BDNA_GGML_TYPE_I64     = 27,
    BDNA_GGML_TYPE_F64     = 28,
    BDNA_GGML_TYPE_IQ1_M   = 29,
    BDNA_GGML_TYPE_BF16    = 30,
    BDNA_GGML_TYPE_TQ1_0   = 34,
    BDNA_GGML_TYPE_TQ2_0   = 35,
    BDNA_GGML_TYPE_COUNT
} bdna_ggml_type_t;

typedef enum {
    BDNA_GGUF_TYPE_UINT8   = 0,
    BDNA_GGUF_TYPE_INT8    = 1,
    BDNA_GGUF_TYPE_UINT16  = 2,
    BDNA_GGUF_TYPE_INT16   = 3,
    BDNA_GGUF_TYPE_UINT32  = 4,
    BDNA_GGUF_TYPE_INT32   = 5,
    BDNA_GGUF_TYPE_FLOAT32 = 6,
    BDNA_GGUF_TYPE_BOOL    = 7,
    BDNA_GGUF_TYPE_STRING  = 8,
    BDNA_GGUF_TYPE_ARRAY   = 9,
    BDNA_GGUF_TYPE_UINT64  = 10,
    BDNA_GGUF_TYPE_INT64   = 11,
    BDNA_GGUF_TYPE_FLOAT64 = 12
} bdna_gguf_val_type_t;

typedef struct {
    const char* ptr;
    uint64_t len;
} bdna_gguf_str_t;

typedef struct {
    bdna_gguf_str_t key;
    bdna_gguf_val_type_t type;
    bdna_gguf_val_type_t elem_type; /* valid when type == ARRAY */
    uint64_t array_len;             /* valid when type == ARRAY */
    uint64_t value_offset;          /* byte offset into mapped file */
    uint64_t value_size;            /* total payload bytes in mapped file */
} bdna_gguf_kv_t;

typedef struct {
    bdna_gguf_str_t name;
    uint32_t n_dims;
    uint64_t dims[BDNA_GGUF_MAX_DIMS]; /* ggml order: dims[0] is innermost */
    uint32_t type;                     /* bdna_ggml_type_t */
    uint64_t rel_offset;               /* relative to data_offset */
    uint64_t byte_size;                /* validated exact byte length */
    const uint8_t* data;               /* points into mapped file */
} bdna_gguf_tensor_t;

typedef struct {
    int fd;
    const uint8_t* map;
    size_t file_size;
    uint32_t version;
    uint64_t tensor_count;
    uint64_t kv_count;
    uint64_t alignment;
    uint64_t data_offset;
    bdna_gguf_kv_t* kvs;
    bdna_gguf_tensor_t* tensors;
} bdna_gguf_t;

/* Opens and strictly validates a GGUF v2/v3 file using read-only mmap. */
bdna_status_t bdna_gguf_open(const char* path, bdna_gguf_t** out,
                             char* err, size_t err_cap);
void bdna_gguf_close(bdna_gguf_t* gguf);

const bdna_gguf_kv_t* bdna_gguf_find_kv(const bdna_gguf_t* gguf, const char* key);
const bdna_gguf_tensor_t* bdna_gguf_find_tensor(const bdna_gguf_t* gguf,
                                                const char* name);

/* Scalar metadata accessors (return 0 on type mismatch or missing key). */
int bdna_gguf_get_u32(const bdna_gguf_t* gguf, const char* key, uint32_t* out);
int bdna_gguf_get_i32(const bdna_gguf_t* gguf, const char* key, int32_t* out);
int bdna_gguf_get_u64(const bdna_gguf_t* gguf, const char* key, uint64_t* out);
int bdna_gguf_get_f32(const bdna_gguf_t* gguf, const char* key, float* out);
int bdna_gguf_get_bool(const bdna_gguf_t* gguf, const char* key, int* out);
int bdna_gguf_get_str(const bdna_gguf_t* gguf, const char* key,
                      bdna_gguf_str_t* out);
/* Reads element idx from a STRING array KV (no copy; valid while gguf open). */
int bdna_gguf_get_str_array_elem(const bdna_gguf_t* gguf,
                                 const bdna_gguf_kv_t* kv, uint64_t idx,
                                 uint64_t* cursor, bdna_gguf_str_t* out);

/* Type metadata helpers. */
const char* bdna_ggml_type_name(uint32_t type);
uint64_t bdna_ggml_type_block_size(uint32_t type);
uint64_t bdna_ggml_type_block_bytes(uint32_t type);
int bdna_ggml_type_supported_qwen3(uint32_t type);
bdna_status_t bdna_ggml_tensor_bytes(const uint64_t* dims, uint32_t n_dims,
                                     uint32_t type, uint64_t* out_bytes);

/* Prints a structured inspection summary of a validated GGUF file. */
void bdna_gguf_inspect(const bdna_gguf_t* gguf, FILE* out);

#ifdef __cplusplus
}
#endif

#endif /* BDNA_GGUF_H */
