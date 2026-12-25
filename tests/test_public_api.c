/*
 * Public API smoke tests.
 *
 * Uses explicit checks instead of assert() so the checks remain active in
 * Release builds where NDEBUG is defined.
 */
#include "bdna.h"
#include "bdna_tensor.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

static int failures = 0;

#define CHECK(expr)                                                           \
    do {                                                                      \
        if (!(expr)) {                                                        \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);  \
            failures++;                                                       \
        }                                                                     \
    } while (0)

static void test_version_and_errors(void) {
    const char* version = bdna_version();
    CHECK(version != NULL);
    CHECK(version != NULL && version[0] != '\0');

    for (int code = 0; code >= -13; code--) {
        const char* text = bdna_strerror((bdna_status_t)code);
        CHECK(text != NULL);
        CHECK(text != NULL && text[0] != '\0');
    }
}

static void test_simd_detection(void) {
    uint32_t flags = bdna_detect_simd();
    const char* name = bdna_simd_name(flags);
    CHECK(name != NULL);
    CHECK(name != NULL && name[0] != '\0');

    const char* active = bdna_simd_active_name();
    CHECK(active != NULL);
    CHECK(active != NULL && active[0] != '\0');

    /* Scalar is always a valid fallback name. */
    const char* scalar_name = bdna_simd_name(BDNA_SIMD_NONE);
    CHECK(scalar_name != NULL);
    CHECK(scalar_name != NULL && strstr(scalar_name, "Scalar") != NULL);
}

static void test_aligned_memory(void) {
    void* ptr = bdna_aligned_malloc(128, 64);
    CHECK(ptr != NULL);
    if (ptr) {
        CHECK(((uintptr_t)ptr % 64u) == 0);
        memset(ptr, 0x5a, 128);
        bdna_aligned_free(ptr);
    }
    /* Freeing NULL must be safe. */
    bdna_aligned_free(NULL);
}

static void test_tensor_metadata_and_errors(void) {
    bdna_tensor_t* t = bdna_tensor_create_2d(3, 4, BDNA_F32);
    CHECK(t != NULL);
    if (!t) return;

    CHECK(t->ndim == 2);
    CHECK(t->shape[0] == 3 && t->shape[1] == 4);
    CHECK(t->stride[1] == 4);
    CHECK(t->stride[0] == 16);
    CHECK(bdna_tensor_nelements(t) == 12);
    CHECK(bdna_tensor_is_contiguous(t));

    bdna_tensor_fill_f32(t, 1.5f);
    int64_t idx[2] = {2, 3};
    CHECK(fabsf(bdna_tensor_get_f32(t, idx) - 1.5f) < 1e-6f);
    bdna_tensor_set_f32(t, idx, -2.25f);
    CHECK(fabsf(bdna_tensor_get_f32(t, idx) + 2.25f) < 1e-6f);

    int64_t wrong_shape[2] = {5, 5};
    CHECK(bdna_tensor_reshape(t, wrong_shape, 2) == BDNA_ERR_SHAPE);
    CHECK(t->ndim == 2 && t->shape[0] == 3 && t->shape[1] == 4);

    int64_t ok_shape[2] = {4, 3};
    CHECK(bdna_tensor_reshape(t, ok_shape, 2) == BDNA_OK);
    CHECK(t->shape[0] == 4 && t->shape[1] == 3);

    CHECK(bdna_tensor_transpose(t, 0, 1) == BDNA_OK);
    CHECK(t->shape[0] == 3 && t->shape[1] == 4);
    CHECK(bdna_tensor_transpose(t, 0, 5) == BDNA_ERR_INVALID);

    bdna_tensor_t slice;
    CHECK(bdna_tensor_slice(&slice, t, 0, 0, 3) == BDNA_OK);
    CHECK(bdna_tensor_slice(&slice, t, 0, 2, 2) == BDNA_ERR_INVALID);
    CHECK(bdna_tensor_slice(&slice, t, 7, 0, 1) == BDNA_ERR_INVALID);

    /* Null arguments must fail without crashing. */
    CHECK(bdna_tensor_reshape(NULL, ok_shape, 2) == BDNA_ERR_INVALID);
    CHECK(bdna_tensor_transpose(NULL, 0, 1) == BDNA_ERR_INVALID);

    bdna_tensor_free(t);
}

static void test_graph_basics(void) {
    CHECK(bdna_graph_create(NULL) != NULL);

    bdna_graph_t* g = bdna_graph_create(NULL);
    if (!g) return;

    int64_t shape[2] = {2, 2};
    bdna_value_t* x = bdna_graph_value(g, shape, 2, BDNA_F32, "x");
    bdna_value_t* y = bdna_graph_value(g, shape, 2, BDNA_F32, "y");
    CHECK(x != NULL);
    CHECK(y != NULL);

    bdna_value_t* sum = bdna_graph_add(g, x, y);
    CHECK(sum != NULL);

    /* Requesting a tensor before compute must not report a fake result. */
    CHECK(bdna_graph_get_tensor(g, x) == NULL);

    bdna_graph_destroy(g);
    /* Destroying NULL must be safe. */
    bdna_graph_destroy(NULL);
}

int main(void) {
    bdna_init();

    test_version_and_errors();
    test_simd_detection();
    test_aligned_memory();
    test_tensor_metadata_and_errors();
    test_graph_basics();

    bdna_deinit();

    if (failures != 0) {
        fprintf(stderr, "%d public API check(s) failed\n", failures);
        return 1;
    }
    printf("All public API tests PASSED\n");
    return 0;
}
