#define _POSIX_C_SOURCE 200809L
#include "../src/format/model_format.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void write_st_file(const char* path, const char* header_json, const void* data, size_t dlen) {
    FILE* f = fopen(path, "wb");
    assert(f != NULL);
    uint64_t hlen = (uint64_t)strlen(header_json);
    assert(fwrite(&hlen, 8, 1, f) == 1);
    assert(fwrite(header_json, 1, (size_t)hlen, f) == (size_t)hlen);
    if (dlen > 0) assert(fwrite(data, 1, dlen, f) == dlen);
    fclose(f);
}

static void write_text(const char* path, const char* txt) {
    FILE* f = fopen(path, "wb");
    assert(f != NULL);
    assert(fwrite(txt, 1, strlen(txt), f) == strlen(txt));
    fclose(f);
}

int main(void) {
    char err[192] = {0};

    /* 1. Safe shard filename validator */
    assert(helix_safe_shard_filename("model-00001-of-00002.safetensors") == 1);
    assert(helix_safe_shard_filename("../evil.safetensors") == 0);
    assert(helix_safe_shard_filename("/etc/passwd") == 0);
    assert(helix_safe_shard_filename("sub/model.safetensors") == 0);
    assert(helix_safe_shard_filename("bad\\model.safetensors") == 0);

    /* 2. Synthetic single-file Safetensors with F32 + BF16 + __metadata__ */
    const char* p_st = "/tmp/helix_test_single.safetensors";
    float fdata[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
    uint8_t payload[24];
    memcpy(payload, fdata, 16);
    memset(payload + 16, 0x3f, 8); /* 4 BF16 elems */
    const char* hdr =
        "{\"__metadata__\":{\"format\":\"pt\"},"
        "\"w\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0,16]},"
        "\"b\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[16,24]}}";
    write_st_file(p_st, hdr, payload, sizeof(payload));

    helix_model_bundle_t* b = NULL;
    assert(helix_bundle_open(p_st, &b, err, sizeof(err)) == HELIX_OK);
    assert(helix_bundle_format(b) == HELIX_FMT_SAFETENSORS);
    assert(helix_bundle_tensor_count(b) == 2);
    const helix_tensor_desc_t* tw = helix_bundle_find_tensor(b, "w");
    assert(tw && tw->dtype == HELIX_TD_F32 && tw->n_dims == 2 && tw->dims[0] == 2 && tw->dims[1] == 2);
    const float* wf = (const float*)tw->data;
    assert(wf[0] == 1.0f && wf[3] == 4.0f);
    helix_bundle_close(b);

    /* 3. Synthetic 2-shard HF safetensors index */
    const char* s1 = "/tmp/helix_s1.safetensors";
    const char* s2 = "/tmp/helix_s2.safetensors";
    const char* idx = "/tmp/helix_test.safetensors.index.json";
    write_st_file(s1, "{\"a\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}}", fdata, 8);
    write_st_file(s2, "{\"b\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}}", fdata + 2, 8);
    write_text(idx,
        "{\"metadata\":{\"total_size\":16},"
        "\"weight_map\":{\"a\":\"helix_s1.safetensors\",\"b\":\"helix_s2.safetensors\"}}");
    assert(helix_bundle_open(idx, &b, err, sizeof(err)) == HELIX_OK);
    assert(helix_bundle_format(b) == HELIX_FMT_HF_SHARD_INDEX);
    assert(helix_bundle_shard_count(b) == 2);
    assert(helix_bundle_tensor_count(b) == 2);
    const helix_tensor_desc_t* tb = helix_bundle_find_tensor(b, "b");
    assert(tb && tb->shard_index == 1 && *(const float*)tb->data == 3.0f);
    helix_bundle_close(b);

    /* 4. Negative security tests */
    const char* p_bad_ovl = "/tmp/helix_bad_ovl.safetensors";
    write_st_file(p_bad_ovl,
        "{\"x\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]},"
        "\"y\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[4,12]}}", payload, 16);
    assert(helix_bundle_open(p_bad_ovl, &b, err, sizeof(err)) == HELIX_ERR_CORRUPT);

    const char* p_bad_dt = "/tmp/helix_bad_dt.safetensors";
    write_st_file(p_bad_dt, "{\"x\":{\"dtype\":\"WEIRD99\",\"shape\":[2],\"data_offsets\":[0,8]}}", payload, 8);
    assert(helix_bundle_open(p_bad_dt, &b, err, sizeof(err)) == HELIX_ERR_UNSUPPORTED);

    const char* p_bad_mm = "/tmp/helix_bad_mm.safetensors";
    write_st_file(p_bad_mm, "{\"x\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,8]}}", payload, 8);
    assert(helix_bundle_open(p_bad_mm, &b, err, sizeof(err)) == HELIX_ERR_CORRUPT);

    const char* idx_trav = "/tmp/helix_trav.safetensors.index.json";
    write_text(idx_trav, "{\"weight_map\":{\"x\":\"../secret.safetensors\"}}");
    assert(helix_bundle_open(idx_trav, &b, err, sizeof(err)) == HELIX_ERR_INVALID);

    const char* idx_miss = "/tmp/helix_miss.safetensors.index.json";
    write_text(idx_miss, "{\"weight_map\":{\"x\":\"nonexistent_shard.safetensors\"}}");
    assert(helix_bundle_open(idx_miss, &b, err, sizeof(err)) == HELIX_ERR_IO);

    unlink(p_st); unlink(s1); unlink(s2); unlink(idx);
    unlink(p_bad_ovl); unlink(p_bad_dt); unlink(p_bad_mm); unlink(idx_trav); unlink(idx_miss);

    /* 5. Real GGUF Qwen3-0.6B bundle view (if present locally) */
    if (access("models/qwen3-0.6b/model.gguf", R_OK) == 0) {
        assert(helix_bundle_open("models/qwen3-0.6b/model.gguf", &b, err, sizeof(err)) == HELIX_OK);
        assert(helix_bundle_format(b) == HELIX_FMT_GGUF_V3);
        assert(strcmp(helix_bundle_arch_hint(b), "qwen3") == 0);
        assert(helix_bundle_tensor_count(b) > 200);
        assert(helix_bundle_find_tensor(b, "token_embd.weight") != NULL);
        assert(helix_bundle_find_tensor(b, "blk.0.attn_q.weight") != NULL);
        printf("[PASS] model_format (real GGUF qwen3: %zu tensors, %llu bytes)\n",
               helix_bundle_tensor_count(b), (unsigned long long)helix_bundle_total_bytes(b));
        helix_bundle_close(b);
    } else {
        printf("[PASS] model_format (synthetic + sharded + negative security OK)\n");
    }
    return 0;
}
