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
