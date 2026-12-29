#include "../src/arch/arch_registry.h"
#include "../src/backend/mem_manager.h"
#include "../src/graph/exec_planner.h"
#include "../src/quant/quant_registry.h"
#include "bdna_gguf.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

static int g_evict_called = 0;
static int test_evict_cb(helix_mem_pool_id_t pool, uint64_t needed, void* user) {
    (void)needed;
    helix_mem_mgr_t* m = (helix_mem_mgr_t*)user;
    g_evict_called++;
    /* Evict 64 bytes to simulate reclaiming cached KV/weights. */
    (void)helix_mem_release(m, pool, 64);
    return 1;
}

static void test_arch_registry(void) {
    helix_arch_registry_init();
    size_t n = helix_arch_count();
    assert(n >= 12);

    const helix_arch_plugin_t* q3 = helix_arch_find_by_gguf("qwen3");
    assert(q3 != NULL);
    assert(q3->has_qk_norm == 1);
    assert(q3->max_stage == HELIX_SUPPORT_PROD_SERVING);
    assert(q3->supports_vulkan_gpu == 1);

    const helix_arch_plugin_t* ds = helix_arch_find_by_hf_type("deepseek_v3");
    assert(ds != NULL);
    assert(ds->attn == HELIX_ARCH_ATTN_MLA);
    assert(ds->kv_kind == HELIX_ARCH_KV_MLA_LATENT);
    assert(ds->is_moe == 1);
    assert(ds->max_stage == HELIX_SUPPORT_CONFIG_DETECTED);

    /* Ensure HF config.json parsing works for dense & MoE/MLA configs and rejects malformed. */
    const char* ds_json =
        "{"
        "  \"model_type\": \"deepseek_v3\","
        "  \"num_hidden_layers\": 61,"
        "  \"hidden_size\": 7168,"
        "  \"num_attention_heads\": 128,"
        "  \"num_key_value_heads\": 128,"
        "  \"kv_lora_rank\": 512,"
        "  \"q_lora_rank\": 1536,"
        "  \"n_routed_experts\": 256,"
        "  \"n_shared_experts\": 1,"
        "  \"num_experts_per_tok\": 8,"
        "  \"vocab_size\": 129280,"
        "  \"max_position_embeddings\": 163840,"
        "  \"rms_norm_eps\": 1e-6,"
        "  \"rope_theta\": 10000.0,"
        "  \"tie_word_embeddings\": false"
        "}";
    helix_parsed_model_cfg_t cfg;
    const helix_arch_plugin_t* p = NULL;
    char err[128] = {0};
    assert(helix_arch_parse_hf_config_json(ds_json, strlen(ds_json), &cfg, &p, err, sizeof(err)) == HELIX_OK);
    assert(p == ds);
    assert(cfg.n_layers == 61 && cfg.kv_lora_rank == 512 && cfg.n_experts == 256);
    assert(cfg.n_shared_experts == 1 && cfg.n_experts_per_tok == 8 && cfg.tied_embeddings == 0);

    /* Reject malformed JSON / missing model_type. */
    assert(helix_arch_parse_hf_config_json("not json", 8, &cfg, &p, err, sizeof(err)) == HELIX_ERR_CORRUPT);
    assert(helix_arch_parse_hf_config_json("{\"hidden_size\": 128}", 20, &cfg, &p, err, sizeof(err)) == HELIX_ERR_CORRUPT);

    /* External plugin registration works without modifying core runtime. */
    helix_arch_plugin_t custom;
    memset(&custom, 0, sizeof(custom));
    snprintf(custom.id, sizeof(custom.id), "custom_demo");
    snprintf(custom.display_name, sizeof(custom.display_name), "Custom Demo Arch");
    snprintf(custom.gguf_arch_key, sizeof(custom.gguf_arch_key), "customdemo");
    snprintf(custom.hf_model_type, sizeof(custom.hf_model_type), "custom_demo");
    custom.max_stage = HELIX_SUPPORT_PLANNED;
    assert(helix_arch_register(&custom) == HELIX_OK);
    assert(helix_arch_register(&custom) == HELIX_ERR_BUSY);
    assert(helix_arch_find_by_gguf("customdemo") != NULL);

    /* If local Qwen3-0.6B GGUF exists, verify real GGUF architecture detection. */
    bdna_gguf_t* gguf = NULL;
    if (bdna_gguf_open("models/qwen3-0.6b/model.gguf", &gguf, err, sizeof(err)) == BDNA_OK) {
        const helix_arch_plugin_t* gp = NULL;
        char raw[64] = {0};
        assert(helix_arch_detect_gguf(gguf, &gp, raw, sizeof(raw)) == HELIX_OK);
        assert(strcmp(raw, "qwen3") == 0);
        assert(gp != NULL && strcmp(gp->id, "qwen3") == 0);
        bdna_gguf_close(gguf);
        printf("[PASS] arch_registry (real GGUF qwen3 detected)\n");
    } else {
        printf("[PASS] arch_registry (synthetic + plugin OK; local GGUF not in cwd)\n");
    }
}

static void test_quant_registry(void) {
    assert(helix_quant_count() == HELIX_QT_COUNT);

    const helix_quant_desc_t* q4k = helix_quant_from_ggml(BDNA_GGML_TYPE_Q4_K);
    assert(q4k && strcmp(q4k->name, "Q4_K") == 0);
    assert(q4k->block_elems == 256 && q4k->block_bytes == 144);
    assert(helix_quant_supported_on(HELIX_QT_Q4_K, HELIX_QHW_CPU_AVX512_VNNI | HELIX_QHW_VK_SPIRV));
    assert(!helix_quant_supported_on(HELIX_QT_Q4_K, HELIX_QHW_CUDA_TC));

    const helix_quant_desc_t* q6k = helix_quant_find("Q6_K");
    assert(q6k && q6k->block_elems == 256 && q6k->block_bytes == 210);
    assert(helix_quant_supported_on(HELIX_QT_Q6_K, HELIX_QHW_VK_SPIRV));

    uint64_t rb = 0;
    assert(helix_quant_row_bytes(HELIX_QT_Q4_K, 1024, &rb) == HELIX_OK && rb == 4 * 144);
    assert(helix_quant_row_bytes(HELIX_QT_Q4_K, 1000, &rb) == HELIX_ERR_INVALID); /* not multiple of 256 */
    assert(helix_quant_row_bytes(HELIX_QT_GPTQ_INT4, 1024, &rb) == HELIX_ERR_UNSUPPORTED);
    assert(helix_quant_row_bytes(HELIX_QT_F32, UINT64_MAX, &rb) == HELIX_ERR_OVERFLOW);

    printf("[PASS] quant_registry (%zu formats, strict size/overflow/hw checks)\n", helix_quant_count());
}

static void test_mem_manager(void) {
    helix_mem_mgr_t* mgr = NULL;
    assert(helix_mem_mgr_create(&mgr) == HELIX_OK);
    /* Shared iGPU memory MUST stay strictly separate from dedicated VRAM. */
    assert(helix_mem_set_budget(mgr, HELIX_MEM_POOL_DEDICATED_VRAM, 0) == HELIX_OK);
    assert(helix_mem_set_budget(mgr, HELIX_MEM_POOL_SHARED_IGPU, 5952820224ULL) == HELIX_OK);
    assert(helix_mem_set_budget(mgr, HELIX_MEM_POOL_HOST_RAM, 2ULL * 1024 * 1024 * 1024ULL) == HELIX_OK);
    assert(helix_mem_dedicated_vram_budget(mgr) == 0);
    assert(helix_mem_shared_igpu_budget(mgr) == 5952820224ULL);

    /* Admission control + eviction hook + OOM denial. */
    assert(helix_mem_set_budget(mgr, HELIX_MEM_POOL_KV_CACHE, 128) == HELIX_OK);
    helix_mem_set_evict_cb(mgr, test_evict_cb, mgr);
    assert(helix_mem_reserve(mgr, HELIX_MEM_POOL_KV_CACHE, 100) == HELIX_OK);
    assert(helix_mem_reserve(mgr, HELIX_MEM_POOL_KV_CACHE, 80) == HELIX_OK); /* triggers 64B evict */
    assert(g_evict_called == 1);
    helix_mem_pool_stats_t st;
    assert(helix_mem_get_stats(mgr, HELIX_MEM_POOL_KV_CACHE, &st) == HELIX_OK);
    assert(st.used_bytes == 116 && st.evictions == 1 && st.denied_count == 0);
    /* Third reserve triggers eviction #2 (116-64=52), still exceeds 128 -> NOMEM. */
    assert(helix_mem_reserve(mgr, HELIX_MEM_POOL_KV_CACHE, 100) == HELIX_ERR_NOMEM);
    assert(helix_mem_get_stats(mgr, HELIX_MEM_POOL_KV_CACHE, &st) == HELIX_OK);
    assert(st.used_bytes == 52 && st.denied_count == 1 && st.evictions == 2);

    /* Placement planning: small model on iGPU host -> CPU_ONLY; huge model -> DISTRIBUTED_REQUIRED. */
    helix_mem_plan_t plan;
    assert(helix_mem_plan_model(mgr, 400ULL * 1024 * 1024, 64ULL * 1024 * 1024,
                                64ULL * 1024 * 1024, 0, 0, &plan) == HELIX_OK);
    assert(plan.placement == HELIX_PLACE_CPU_ONLY);
    assert(plan.uses_shared_mem == 1);

    assert(helix_mem_plan_model(mgr, 500ULL * 1024 * 1024 * 1024ULL, 10ULL * 1024 * 1024 * 1024ULL,
                                1024 * 1024, 0, 0, &plan) == HELIX_OK);
    assert(plan.placement == HELIX_PLACE_DISTRIBUTED_REQUIRED);

    helix_mem_mgr_destroy(mgr);
    printf("[PASS] mem_manager (dedicated vs shared separation, eviction, placement)\n");
}

static void test_exec_planner_and_formats(void) {
    /* 1. Measured Helix 4.5 i3-1125G4 + UHD GT2 profile must choose CPU for Q4_K. */
    helix_dev_cost_profile_t host = helix_plan_profile_measured_host_tgl();
    helix_plan_node_t node = {
        .op = HELIX_OP_QMATMUL, .weight_quant = HELIX_QT_Q4_K,
        .m = 1, .n = 3072, .k = 1024, .weights_on_gpu = 1, .allow_gpu = 1
    };
    helix_plan_decision_t dec;
    assert(helix_plan_decide_op(&host, &node, &dec) == HELIX_OK);
    assert(dec.chosen == HELIX_BK_CPU);

    /* 2. Synthetic discrete GPU profile (NOT hardware-verified) picks GPU for large prefill. */
    helix_dev_cost_profile_t dgpu = host;
    dgpu.profile_name = "synthetic_dgpu_control_flow_test";
    dgpu.gpu_is_discrete = 1;
    dgpu.gpu_q4k_gops = 2000.0;
    dgpu.gpu_launch_overhead_us = 25.0;
    node.m = 128;
    assert(helix_plan_decide_op(&dgpu, &node, &dec) == HELIX_OK);
    assert(dec.chosen == HELIX_BK_VULKAN);

    /* 3. Unsupported quant format forces CPU fallback. */
    node.weight_quant = HELIX_QT_Q5_K;
    assert(helix_plan_decide_op(&dgpu, &node, &dec) == HELIX_OK);
    assert(dec.chosen == HELIX_BK_CPU);

    /* 4. Header-only container format detector. */
    uint8_t gguf3[8] = { 'G', 'G', 'U', 'F', 3, 0, 0, 0 };
    helix_fmt_info_t fi;
    assert(helix_format_detect_bytes(gguf3, sizeof(gguf3), 1024, "m.gguf", &fi) == HELIX_OK);
    assert(fi.fmt == HELIX_FMT_GGUF_V3 && fi.valid == 1);

    uint8_t bdm1[8] = { 'B', 'D', 'M', '1', 1, 0, 0, 0 };
    assert(helix_format_detect_bytes(bdm1, sizeof(bdm1), 1024, "m.bdm", &fi) == HELIX_OK);
    assert(fi.fmt == HELIX_FMT_BDM1 && fi.valid == 1);

    uint8_t st[16] = { 16, 0, 0, 0, 0, 0, 0, 0, '{', '"', 'a', '"', ':', '1', '}', 0 };
    assert(helix_format_detect_bytes(st, sizeof(st), 4096, "m.safetensors", &fi) == HELIX_OK);
    assert(fi.fmt == HELIX_FMT_SAFETENSORS && fi.header_bytes == 16);

    const char* idx = "{\"metadata\":{},\"weight_map\":{}}";
    assert(helix_format_detect_bytes((const uint8_t*)idx, strlen(idx), strlen(idx),
                                     "model.safetensors.index.json", &fi) == HELIX_OK);
    assert(fi.fmt == HELIX_FMT_HF_SHARD_INDEX);

    uint8_t bad_gguf[8] = { 'G', 'G', 'U', 'F', 99, 0, 0, 0 };
    assert(helix_format_detect_bytes(bad_gguf, sizeof(bad_gguf), 1024, "bad.gguf", &fi) == HELIX_ERR_CORRUPT);

    printf("[PASS] exec_planner & format_detector (measured host=CPU, synthetic dGPU=GPU, containers OK)\n");
}

int main(void) {
    test_arch_registry();
    test_quant_registry();
    test_mem_manager();
    test_exec_planner_and_formats();
    printf("ALL HELIX 5.0 MILESTONE A FOUNDATION TESTS PASSED!\n");
    return 0;
}
