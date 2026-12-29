#ifndef HELIX_MODEL_FORMAT_H
#define HELIX_MODEL_FORMAT_H

#include "../graph/exec_planner.h"
#include "bdna_gguf.h"
#include "helix/runtime.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define HELIX_FMT_MAX_DIMS 8

typedef enum {
    HELIX_TD_UNKNOWN  = 0,
    HELIX_TD_F32      = 1,
    HELIX_TD_F16      = 2,
    HELIX_TD_BF16     = 3,
    HELIX_TD_F64      = 4,
    HELIX_TD_I8       = 5,
    HELIX_TD_I16      = 6,
    HELIX_TD_I32      = 7,
    HELIX_TD_I64      = 8,
    HELIX_TD_U8       = 9,
    HELIX_TD_BOOL     = 10,
    HELIX_TD_F8_E4M3  = 11,
    HELIX_TD_F8_E5M2  = 12,
    HELIX_TD_GGML_Q   = 13 /* Quantized GGML block tensor; see ggml_type */
} helix_tensor_dtype_t;

typedef struct {
    char name[128];
    helix_tensor_dtype_t dtype;
    uint32_t ggml_type;          /* valid when dtype == HELIX_TD_GGML_Q */
    uint32_t n_dims;
    uint64_t dims[HELIX_FMT_MAX_DIMS];
    uint64_t byte_size;
    uint64_t rel_offset;
    uint32_t shard_index;
    const uint8_t* data;         /* zero-copy pointer into shard mmap */
} helix_tensor_desc_t;

typedef struct helix_model_bundle helix_model_bundle_t;

const char* helix_tensor_dtype_name(helix_tensor_dtype_t dt);
size_t helix_tensor_dtype_size(helix_tensor_dtype_t dt);

/* Opens GGUF v2/v3, single Safetensors, or HF *.safetensors.index.json safely.
 * Never loads weights into heap memory; uses read-only mmap views. */
helix_status_t helix_bundle_open(const char* path, helix_model_bundle_t** out,
                                 char* err, size_t err_cap);
void helix_bundle_close(helix_model_bundle_t* b);

helix_model_fmt_t helix_bundle_format(const helix_model_bundle_t* b);
size_t helix_bundle_shard_count(const helix_model_bundle_t* b);
size_t helix_bundle_tensor_count(const helix_model_bundle_t* b);
const helix_tensor_desc_t* helix_bundle_tensor_at(const helix_model_bundle_t* b, size_t idx);
const helix_tensor_desc_t* helix_bundle_find_tensor(const helix_model_bundle_t* b, const char* name);
const char* helix_bundle_arch_hint(const helix_model_bundle_t* b);
uint64_t helix_bundle_total_bytes(const helix_model_bundle_t* b);

/* Strict safety helper: rejects absolute paths, backslashes, or '..' segments. */
int helix_safe_shard_filename(const char* name);

#ifdef __cplusplus
}
#endif

#endif /* HELIX_MODEL_FORMAT_H */
