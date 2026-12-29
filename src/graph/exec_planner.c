#include "exec_planner.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define HELIX_MAX_ST_HEADER_BYTES (64ULL * 1024ULL * 1024ULL)

/* Calibrated from real Helix 4.5 / 5.0-MB measurements on i3-1125G4 + Intel UHD GT2 (Qwen3-0.6B-Q4_K_M).
 * CPU effective rates reflect 4T AVX-512 VNNI p16 (147-236 tok/s PP, 32-36 tok/s TG);
 * Vulkan GT2 rates reflect cooperative 32-thread coalesced Q4_K (52.55 GOPS peak on lm_head,
 * ~4-11 GOPS on smaller decode ops due to per-op fence latency) and Q6_K (26.87 GOPS peak on lm_head). */
helix_dev_cost_profile_t helix_plan_profile_measured_host_tgl(void) {
    helix_dev_cost_profile_t p;
    memset(&p, 0, sizeof(p));
    p.profile_name           = "helix50_mB_i3_1125g4_uhd_gt2_measured";
    p.gpu_available          = 1;
    p.gpu_is_discrete        = 0;
    p.cpu_f32_gflops         = 40.0;
    p.cpu_q4k_gops           = 20.8;
    p.cpu_q6k_gops           = 16.5;
    p.gpu_f32_gflops         = 30.6;   /* measured 512^3 Vulkan gemm_f32 */
    p.gpu_q4k_gops           = 10.7;   /* measured q_proj/decode effective; peaks 52.55 GOPS on lm_head */
    p.gpu_q6k_gops           = 15.5;   /* measured ffn_dn decode; peaks 26.87 GOPS on lm_head */
    p.gpu_launch_overhead_us = 390.0;  /* measured sync submit+fence wake floor on GT2 */
    p.xfer_bw_gbps           = 22.0;   /* shared system RAM effective */
    p.gpu_free_bytes         = 5952820224ULL;
    p.gpu_backend_id         = HELIX_BK_VULKAN;
    return p;
}

/* Analytical prior profiles for NVIDIA GPUs — explicitly labeled NOT hardware-measured.
 * Calibrate with scripts/bench_nvidia_cuda.sh on real hardware before citing performance. */
helix_dev_cost_profile_t helix_plan_profile_cuda_arch(int sm_major, int sm_minor,
                                                      uint64_t free_vram_bytes) {
    helix_dev_cost_profile_t p;
    memset(&p, 0, sizeof(p));
    p.gpu_available   = 1;
    p.gpu_is_discrete = 1;
    p.cpu_f32_gflops  = 80.0;
    p.cpu_q4k_gops    = 40.0;
    p.cpu_q6k_gops    = 30.0;
    p.gpu_free_bytes  = free_vram_bytes;
    p.gpu_backend_id  = HELIX_BK_CUDA;
    if (sm_major >= 10) {
        p.profile_name = "cuda_blackwell_analytical_prior_not_measured";
        p.gpu_f32_gflops = 80000.0; p.gpu_q4k_gops = 45000.0; p.gpu_q6k_gops = 32000.0;
        p.gpu_launch_overhead_us = 3.5; p.xfer_bw_gbps = 55.0;
    } else if (sm_major == 9) {
        p.profile_name = "cuda_hopper_analytical_prior_not_measured";
        p.gpu_f32_gflops = 60000.0; p.gpu_q4k_gops = 32000.0; p.gpu_q6k_gops = 24000.0;
        p.gpu_launch_overhead_us = 4.0; p.xfer_bw_gbps = 50.0;
    } else if (sm_major == 8 && sm_minor >= 9) {
        p.profile_name = "cuda_ada_analytical_prior_not_measured";
        p.gpu_f32_gflops = 40000.0; p.gpu_q4k_gops = 16000.0; p.gpu_q6k_gops = 12000.0;
        p.gpu_launch_overhead_us = 5.0; p.xfer_bw_gbps = 25.0;
    } else {
        p.profile_name = "cuda_ampere_analytical_prior_not_measured";
        p.gpu_f32_gflops = 20000.0; p.gpu_q4k_gops = 9000.0; p.gpu_q6k_gops = 6500.0;
        p.gpu_launch_overhead_us = 6.0; p.xfer_bw_gbps = 25.0;
    }
    return p;
}

static uint32_t plan_bucket_batch(uint32_t b) {
    static const uint32_t k_b[] = { 1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128 };
    for (size_t i = 0; i < sizeof(k_b) / sizeof(k_b[0]); i++) {
        if (b <= k_b[i]) return k_b[i];
    }
    return ((b + 63u) / 64u) * 64u;
}

helix_status_t helix_plan_workload_explain(const helix_dev_cost_profile_t* prof,
                                           uint64_t model_weight_bytes,
                                           uint64_t kv_bytes_fp16,
                                           uint32_t ctx_len,
                                           uint32_t batch_size,
                                           int low_memory,
                                           helix_workload_plan_t* out) {
    if (!prof || !out) return HELIX_ERR_INVALID;
    memset(out, 0, sizeof(*out));
    if (batch_size == 0) batch_size = 1;
    out->est_weights_bytes = model_weight_bytes;
    out->est_kv_bytes = kv_bytes_fp16;
    out->graph_batch_bucket = plan_bucket_batch(batch_size);
    out->use_prefix_cache = (ctx_len >= 512 && !low_memory) ? 1 : 0;

    uint64_t total_need = model_weight_bytes + kv_bytes_fp16 + (128ULL * 1024ULL * 1024ULL);
    if (!prof->gpu_available || low_memory || total_need > prof->gpu_free_bytes) {
        out->backend = HELIX_BK_CPU;
        out->attention_mode = (ctx_len >= 512) ? "online_tiled_cpu" : "standard_cpu";
        out->kv_dtype = low_memory ? "f16" : "f16";
        out->use_gpu_fused_norm = 0;
        snprintf(out->explanation, sizeof(out->explanation),
                 "CPU selected (%s): gpu_avail=%d low_mem=%d need=%lluMiB free_gpu=%lluMiB",
                 prof->profile_name ? prof->profile_name : "default",
                 prof->gpu_available, low_memory,
                 (unsigned long long)(total_need / (1024ULL * 1024ULL)),
                 (unsigned long long)(prof->gpu_free_bytes / (1024ULL * 1024ULL)));
        return HELIX_OK;
    }

    if (prof->gpu_is_discrete && prof->gpu_backend_id == HELIX_BK_CUDA) {
        out->backend = HELIX_BK_CUDA;
        out->attention_mode = (batch_size > 1 || ctx_len >= 1024) ? "paged_gqa_f16_cuda" : "online_gqa_cuda";
        out->kv_dtype = (ctx_len >= 4096) ? "fp8_or_f16" : "f16";
        out->use_gpu_fused_norm = 1;
        snprintf(out->explanation, sizeof(out->explanation),
                 "CUDA discrete GPU selected (%s): bucket=%u ctx=%u prefix=%d (calibrate on real GPU)",
                 prof->profile_name ? prof->profile_name : "cuda",
                 out->graph_batch_bucket, ctx_len, out->use_prefix_cache);
        return HELIX_OK;
    }

    /* Integrated GPU (e.g. Intel UHD GT2): use measured throughput comparison! */
    if (!prof->gpu_is_discrete && prof->cpu_q4k_gops > prof->gpu_q4k_gops) {
        out->backend = HELIX_BK_CPU;
        out->attention_mode = (ctx_len >= 512) ? "online_tiled_cpu" : "standard_cpu";
        out->kv_dtype = "f16";
        out->use_gpu_fused_norm = 0;
        snprintf(out->explanation, sizeof(out->explanation),
                 "CPU selected over iGPU (%s): measured cpu_q4k=%.1f > gpu_q4k=%.1f GOPS; pass --backend vulkan to force GPU",
                 prof->profile_name ? prof->profile_name : "igpu",
                 prof->cpu_q4k_gops, prof->gpu_q4k_gops);
        return HELIX_OK;
    }

    out->backend = prof->gpu_backend_id;
    out->attention_mode = "hybrid_cpu_attn_vk_ffn";
    out->kv_dtype = "f16";
    out->use_gpu_fused_norm = (batch_size >= 4) ? 1 : 0;
    snprintf(out->explanation, sizeof(out->explanation),
             "GPU backend %s selected (%s): batch=%u fused_norm=%d",
             helix_bk_name(prof->gpu_backend_id),
             prof->profile_name ? prof->profile_name : "gpu",
             batch_size, out->use_gpu_fused_norm);
    return HELIX_OK;
}

helix_status_t helix_plan_decide_op(const helix_dev_cost_profile_t* prof,
                                    const helix_plan_node_t* node,
                                    helix_plan_decision_t* out) {
    if (!prof || !node || !out) return HELIX_ERR_INVALID;
    memset(out, 0, sizeof(*out));

    double ops = 2.0 * (double)node->m * (double)node->n * (double)node->k;
    if (ops <= 0.0) {
        out->chosen = HELIX_BK_CPU;
        snprintf(out->reason, sizeof(out->reason), "zero-work op stays on CPU");
        return HELIX_OK;
    }

    double cpu_rate = prof->cpu_f32_gflops;
    double gpu_rate = prof->gpu_f32_gflops;
    if (node->weight_quant == HELIX_QT_Q4_K) {
        cpu_rate = prof->cpu_q4k_gops;
        gpu_rate = prof->gpu_q4k_gops;
    } else if (node->weight_quant == HELIX_QT_Q6_K) {
        cpu_rate = prof->cpu_q6k_gops;
        gpu_rate = prof->gpu_q6k_gops;
    }

    if (cpu_rate <= 0.0) cpu_rate = 1.0;
    out->est_cpu_us = (ops / (cpu_rate * 1e9)) * 1e6;

    if (!node->allow_gpu || !prof->gpu_available || gpu_rate <= 0.0) {
        out->chosen = HELIX_BK_CPU;
        snprintf(out->reason, sizeof(out->reason), "GPU unavailable or disabled by policy");
        return HELIX_OK;
    }

    uint32_t hw_flag = (prof->gpu_backend_id == HELIX_BK_VULKAN) ? HELIX_QHW_VK_SPIRV : 0u;
    if (hw_flag && !helix_quant_supported_on(node->weight_quant, hw_flag)) {
        out->chosen = HELIX_BK_CPU;
        snprintf(out->reason, sizeof(out->reason), "quant format unsupported on GPU backend");
        return HELIX_OK;
    }

    /* Estimate activation + output transfer bytes; include weights if not persistent. */
    uint64_t x_bytes = (uint64_t)node->m * (uint64_t)node->k * 4ULL;
    uint64_t y_bytes = (uint64_t)node->m * (uint64_t)node->n * 4ULL;
    uint64_t w_bytes = 0;
    if (!node->weights_on_gpu) {
        uint64_t rb = 0;
        if (helix_quant_row_bytes(node->weight_quant, node->k, &rb) == HELIX_OK) {
            w_bytes = rb * (uint64_t)node->n;
        }
    }
    double bw = prof->xfer_bw_gbps > 0.0 ? prof->xfer_bw_gbps : 10.0;
    out->est_xfer_us = ((double)(x_bytes + y_bytes + w_bytes) / (bw * 1e9)) * 1e6;
    out->est_gpu_us = prof->gpu_launch_overhead_us + (ops / (gpu_rate * 1e9)) * 1e6 + out->est_xfer_us;

    if (out->est_gpu_us < out->est_cpu_us) {
        out->chosen = prof->gpu_backend_id;
        snprintf(out->reason, sizeof(out->reason),
                 "GPU faster by %.1fus (gpu=%.1fus vs cpu=%.1fus)",
                 out->est_cpu_us - out->est_gpu_us, out->est_gpu_us, out->est_cpu_us);
    } else {
        out->chosen = HELIX_BK_CPU;
        snprintf(out->reason, sizeof(out->reason),
                 "CPU faster by %.1fus (cpu=%.1fus vs gpu=%.1fus)",
                 out->est_gpu_us - out->est_cpu_us, out->est_cpu_us, out->est_gpu_us);
    }
    return HELIX_OK;
}

const char* helix_format_name(helix_model_fmt_t fmt) {
    switch (fmt) {
        case HELIX_FMT_GGUF_V2:        return "gguf_v2";
        case HELIX_FMT_GGUF_V3:        return "gguf_v3";
        case HELIX_FMT_SAFETENSORS:    return "safetensors";
        case HELIX_FMT_HF_SHARD_INDEX: return "hf_shard_index";
        case HELIX_FMT_BDM1:           return "bdm1";
        default:                       return "unknown";
    }
}

helix_status_t helix_format_detect_bytes(const uint8_t* buf, size_t len,
                                         uint64_t total_file_size,
                                         const char* path_hint,
                                         helix_fmt_info_t* out) {
    if (!buf || !out || len == 0) return HELIX_ERR_INVALID;
    memset(out, 0, sizeof(*out));
    out->file_size_bytes = total_file_size;

    if (len >= 8 && memcmp(buf, "GGUF", 4) == 0) {
        uint32_t ver = 0;
        memcpy(&ver, buf + 4, 4);
        out->version = ver;
        if (ver == 2) {
            out->fmt = HELIX_FMT_GGUF_V2;
            out->valid = 1;
            snprintf(out->detail, sizeof(out->detail), "GGUF v2 header");
            return HELIX_OK;
        }
        if (ver == 3) {
            out->fmt = HELIX_FMT_GGUF_V3;
            out->valid = 1;
            snprintf(out->detail, sizeof(out->detail), "GGUF v3 header");
            return HELIX_OK;
        }
        snprintf(out->detail, sizeof(out->detail), "unsupported GGUF version %u", ver);
        return HELIX_ERR_CORRUPT;
    }

    if (len >= 8 && memcmp(buf, "BDM1", 4) == 0) {
        uint32_t ver = 0;
        memcpy(&ver, buf + 4, 4);
        out->fmt = HELIX_FMT_BDM1;
        out->version = ver;
        out->valid = (ver == 1);
        snprintf(out->detail, sizeof(out->detail), "BDM1 native format v%u", ver);
        return out->valid ? HELIX_OK : HELIX_ERR_CORRUPT;
    }

    if (path_hint && strstr(path_hint, ".index.json") != NULL) {
        size_t i = 0;
        while (i < len && (buf[i] == ' ' || buf[i] == '\t' || buf[i] == '\r' || buf[i] == '\n')) i++;
        if (i < len && buf[i] == '{') {
            out->fmt = HELIX_FMT_HF_SHARD_INDEX;
            out->valid = 1;
            snprintf(out->detail, sizeof(out->detail), "Hugging Face shard index JSON");
            return HELIX_OK;
        }
        return HELIX_ERR_CORRUPT;
    }

    /* Safetensors: 8-byte LE header length followed by JSON object '{'. */
    if (len >= 9) {
        uint64_t hlen = 0;
        memcpy(&hlen, buf, 8);
        if (hlen >= 2 && hlen <= HELIX_MAX_ST_HEADER_BYTES &&
            (total_file_size == 0 || 8ULL + hlen <= total_file_size) &&
            buf[8] == '{') {
            out->fmt = HELIX_FMT_SAFETENSORS;
            out->header_bytes = hlen;
            out->valid = 1;
            snprintf(out->detail, sizeof(out->detail), "Safetensors header=%llu bytes",
                     (unsigned long long)hlen);
            return HELIX_OK;
        }
    }

    snprintf(out->detail, sizeof(out->detail), "unrecognized model container format");
    return HELIX_ERR_UNSUPPORTED;
}

helix_status_t helix_format_detect_file(const char* path, helix_fmt_info_t* out) {
    if (!path || !out) return HELIX_ERR_INVALID;
    memset(out, 0, sizeof(*out));
    FILE* f = fopen(path, "rb");
    if (!f) return HELIX_ERR_IO;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return HELIX_ERR_IO; }
    long fsz = ftell(f);
    if (fsz <= 0) { fclose(f); return HELIX_ERR_CORRUPT; }
    if (fseek(f, 0, SEEK_SET) != 0) { fclose(f); return HELIX_ERR_IO; }
    uint8_t head[64];
    size_t got = fread(head, 1, sizeof(head), f);
    fclose(f);
    if (got == 0) return HELIX_ERR_IO;
    return helix_format_detect_bytes(head, got, (uint64_t)fsz, path, out);
}
