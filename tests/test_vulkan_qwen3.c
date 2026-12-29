#define _POSIX_C_SOURCE 200809L
#include "bdna_qwen3.h"
#include "bdna_qwen_quant.h"
#include "../src/backend/backend.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        return 1; \
    } \
} while (0)

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static long rss_kib(void) {
    FILE* f = fopen("/proc/self/status", "r");
    if (!f) return 0;
    char line[256]; long kb = 0;
    while (fgets(line, sizeof(line), f)) {
        if (sscanf(line, "VmRSS: %ld kB", &kb) == 1) break;
    }
    fclose(f);
    return kb;
}

static double cosine(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; i++) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
    return (na > 0.0 && nb > 0.0) ? dot / (sqrt(na) * sqrt(nb)) : 0.0;
}

static float max_err(const float* a, const float* b, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0; i < n; i++) { float d = fabsf(a[i] - b[i]); if (d > mx) mx = d; }
    return mx;
}

static int argmax(const float* v, int n) {
    int bi = 0; float bv = v[0];
    for (int i = 1; i < n; i++) if (v[i] > bv) { bv = v[i]; bi = i; }
    return bi;
}

static int test_quant_kernels(helix_bk_ctx_t* vk) {
    /* Verify Q4_K, Q6_K, Q8_0 SPIR-V shaders directly against CPU matvec reference! */
    const uint32_t rows = 128, cols = 512, n_tok = 2;
    float* x = (float*)malloc((size_t)n_tok * cols * sizeof(float));
    float* yc = (float*)calloc((size_t)n_tok * rows, sizeof(float));
    float* yv = (float*)calloc((size_t)n_tok * rows, sizeof(float));
    CHECK(x && yc && yv);
    for (size_t i = 0; i < (size_t)n_tok * cols; i++) x[i] = sinf((float)i * 0.031f) * 0.5f;

    /* Synthesize deterministic valid Q4_K (144B), Q6_K (210B), Q8_0 (34B) rows */
    struct { uint32_t type; const char* name; size_t blk_sz; size_t blk_bytes; } fmts[3] = {
        { BDNA_GGML_TYPE_Q4_K, "Q4_K", 256, 144 },
        { BDNA_GGML_TYPE_Q6_K, "Q6_K", 256, 210 },
        { BDNA_GGML_TYPE_Q8_0, "Q8_0",  32,  34 },
    };
    bdna_ggml_quant_set_kernel_mode(BDNA_QKERNEL_SCALAR);
    for (int fi = 0; fi < 3; fi++) {
        size_t nb = cols / fmts[fi].blk_sz;
        size_t wb = (size_t)rows * nb * fmts[fi].blk_bytes;
        uint8_t* w = (uint8_t*)malloc(wb);
        CHECK(w != NULL);
        for (size_t i = 0; i < wb; i++) w[i] = (uint8_t)((i * 73u + 19u) & 0xFFu);
        /* Set safe IEEE FP16 scales (0x2400 ~= 0.015625) so no NaN/Inf from random bytes */
        uint16_t safe_d = bdna_ggml_fp32_to_fp16(0.02f);
        uint16_t safe_m = bdna_ggml_fp32_to_fp16(0.01f);
        for (size_t b = 0; b < (size_t)rows * nb; b++) {
            uint8_t* bp = w + b * fmts[fi].blk_bytes;
            if (fmts[fi].type == BDNA_GGML_TYPE_Q4_K) {
                memcpy(bp, &safe_d, 2);
                memcpy(bp + 2, &safe_m, 2);
            } else if (fmts[fi].type == BDNA_GGML_TYPE_Q6_K) {
                memcpy(bp + 208, &safe_d, 2);
            } else {
                memcpy(bp, &safe_d, 2);
            }
        }
        for (uint32_t t = 0; t < n_tok; t++)
            bdna_ggml_matvec_rows(fmts[fi].type, w, x + t * cols, yc + t * rows, 0, rows, cols);
        CHECK(helix_vk_qmatmul(vk, fmts[fi].type, w, wb, x, yv, rows, cols, n_tok) == HELIX_OK);
        double cos = cosine(yc, yv, (size_t)n_tok * rows);
        float mx = max_err(yc, yv, (size_t)n_tok * rows);
        printf("  [quant] %-4s (%ux%u x%u): cos=%.7f max_err=%.3e yc0=%.4f yv0=%.4f\n",
               fmts[fi].name, rows, cols, n_tok, cos, mx, yc[0], yv[0]);
        CHECK(cos > 0.99999);
        CHECK(mx < 1e-3f);
        free(w);
    }
    bdna_ggml_quant_set_kernel_mode(BDNA_QKERNEL_AUTO);
    free(x); free(yc); free(yv);

    /* Milestone H: Verify real GPU RMSNorm + NeoX RoPE SPIR-V kernels on hardware! */
    const uint32_t rm_r = 4, rm_c = 1024;
    float* rx = (float*)malloc((size_t)rm_r * rm_c * 4);
    float* rw = (float*)malloc((size_t)rm_c * 4);
    float* rc = (float*)malloc((size_t)rm_r * rm_c * 4);
    float* rg = (float*)malloc((size_t)rm_r * rm_c * 4);
    CHECK(rx && rw && rc && rg);
    for (size_t i = 0; i < (size_t)rm_r * rm_c; i++) rx[i] = sinf((float)i * 0.13f);
    for (size_t i = 0; i < rm_c; i++) rw[i] = 0.8f + 0.4f * cosf((float)i * 0.05f);
    float eps = 1e-6f;
    for (uint32_t r = 0; r < rm_r; r++) {
        double ss = 0.0;
        for (uint32_t c = 0; c < rm_c; c++) { double v = rx[r * rm_c + c]; ss += v * v; }
        float inv = 1.0f / sqrtf((float)(ss / rm_c) + eps);
        for (uint32_t c = 0; c < rm_c; c++) rc[r * rm_c + c] = rx[r * rm_c + c] * inv * rw[c];
    }
    CHECK(helix_vk_rmsnorm_f32(vk, rx, rw, rg, rm_r, rm_c, eps) == HELIX_OK);
    double rcos = cosine(rc, rg, (size_t)rm_r * rm_c);
    float rmx = max_err(rc, rg, (size_t)rm_r * rm_c);
    printf("  [op]    RMSNorm (%ux%u): cos=%.7f max_err=%.3e\n", rm_r, rm_c, rcos, rmx);
    CHECK(rcos > 0.999999 && rmx < 1e-5f);
    free(rx); free(rw); free(rc); free(rg);

    const uint32_t nh = 16, hd = 128;
    float* qc = (float*)malloc((size_t)nh * hd * 4);
    float* qg = (float*)malloc((size_t)nh * hd * 4);
    float* cr = (float*)malloc((size_t)(hd / 2) * 4);
    float* sr = (float*)malloc((size_t)(hd / 2) * 4);
    CHECK(qc && qg && cr && sr);
    for (size_t i = 0; i < (size_t)nh * hd; i++) qc[i] = qg[i] = cosf((float)i * 0.07f);
    for (uint32_t i = 0; i < hd / 2; i++) { cr[i] = cosf((float)i * 0.1f); sr[i] = sinf((float)i * 0.1f); }
    for (uint32_t h = 0; h < nh; h++) {
        for (uint32_t i = 0; i < hd / 2; i++) {
            float x0 = qc[h * hd + i], x1 = qc[h * hd + i + hd / 2];
            qc[h * hd + i]          = x0 * cr[i] - x1 * sr[i];
            qc[h * hd + i + hd / 2] = x0 * sr[i] + x1 * cr[i];
        }
    }
    CHECK(helix_vk_rope_neox_f32(vk, qg, cr, sr, nh, hd) == HELIX_OK);
    double qcos = cosine(qc, qg, (size_t)nh * hd);
    float qmx = max_err(qc, qg, (size_t)nh * hd);
    printf("  [op]    RoPE    (%ux%u): cos=%.7f max_err=%.3e\n", nh, hd, qcos, qmx);
    CHECK(qcos > 0.999999 && qmx < 1e-5f);
    free(qc); free(qg); free(cr); free(sr);

    /* Phase 4: Verify fused intra-command-buffer GPU SwiGLU FFN chain directly! */
    const uint32_t fh = 256, fi = 512, ft = 2;
    size_t gu_wb = (size_t)fi * (fh / 256) * 144;
    size_t dn_wb = (size_t)fh * (fi / 256) * 144;
    uint8_t* wg = (uint8_t*)malloc(gu_wb);
    uint8_t* wu = (uint8_t*)malloc(gu_wb);
    uint8_t* wd = (uint8_t*)malloc(dn_wb);
    float* fx = (float*)malloc((size_t)ft * fh * 4);
    float* fhg = (float*)malloc((size_t)ft * fi * 4);
    float* fhu = (float*)malloc((size_t)ft * fi * 4);
    float* fyc = (float*)malloc((size_t)ft * fh * 4);
    float* fyg = (float*)malloc((size_t)ft * fh * 4);
    CHECK(wg && wu && wd && fx && fhg && fhu && fyc && fyg);
    uint16_t fd = bdna_ggml_fp32_to_fp16(0.01f);
    uint16_t fm = bdna_ggml_fp32_to_fp16(0.005f);
    for (size_t i = 0; i < gu_wb; i++) { wg[i] = (uint8_t)((i * 37u + 11u) & 0xFFu); wu[i] = (uint8_t)((i * 53u + 7u) & 0xFFu); }
    for (size_t i = 0; i < dn_wb; i++) wd[i] = (uint8_t)((i * 29u + 13u) & 0xFFu);
    for (size_t b = 0; b < (size_t)fi * (fh / 256); b++) {
        memcpy(wg + b * 144, &fd, 2); memcpy(wg + b * 144 + 2, &fm, 2);
        memcpy(wu + b * 144, &fd, 2); memcpy(wu + b * 144 + 2, &fm, 2);
    }
    for (size_t b = 0; b < (size_t)fh * (fi / 256); b++) {
        memcpy(wd + b * 144, &fd, 2); memcpy(wd + b * 144 + 2, &fm, 2);
    }
    for (size_t i = 0; i < (size_t)ft * fh; i++) fx[i] = sinf((float)i * 0.09f) * 0.5f;
    bdna_ggml_quant_set_kernel_mode(BDNA_QKERNEL_SCALAR);
    for (uint32_t t = 0; t < ft; t++) {
        bdna_ggml_matvec_rows(BDNA_GGML_TYPE_Q4_K, wg, fx + t * fh, fhg + t * fi, 0, fi, fh);
        bdna_ggml_matvec_rows(BDNA_GGML_TYPE_Q4_K, wu, fx + t * fh, fhu + t * fi, 0, fi, fh);
        for (uint32_t i = 0; i < fi; i++) {
            float gval = fhg[t * fi + i];
            fhg[t * fi + i] = (gval / (1.0f + expf(-gval))) * fhu[t * fi + i];
        }
        bdna_ggml_matvec_rows(BDNA_GGML_TYPE_Q4_K, wd, fhg + t * fi, fyc + t * fh, 0, fh, fi);
    }
    bdna_ggml_quant_set_kernel_mode(BDNA_QKERNEL_AUTO);
    helix_bk_buf_t *bg = NULL, *bu = NULL, *bd = NULL;
    CHECK(helix_vk_upload_persist(vk, wg, gu_wb, &bg) == HELIX_OK);
    CHECK(helix_vk_upload_persist(vk, wu, gu_wb, &bu) == HELIX_OK);
    CHECK(helix_vk_upload_persist(vk, wd, dn_wb, &bd) == HELIX_OK);
    CHECK(helix_vk_ffn_swiglu_chain(vk, fx, fh, fi, ft, 12u, bg, 12u, bu, 12u, bd, fyg) == HELIX_OK);
    helix_bk_free(vk, bg); helix_bk_free(vk, bu); helix_bk_free(vk, bd);
    double fcos = cosine(fyc, fyg, (size_t)ft * fh);
    float fmx = max_err(fyc, fyg, (size_t)ft * fh);
    float fnorm = 0.0f;
    for (size_t i = 0; i < (size_t)ft * fh; i++) { float a = fabsf(fyc[i]); if (a > fnorm) fnorm = a; }
    float frel = fnorm > 0.0f ? fmx / fnorm : fmx;
    printf("  [chain] FFN SwiGLU (%u->%u->%u x%u): cos=%.7f max_err=%.3e rel_err=%.3e\n", fh, fi, fh, ft, fcos, fmx, frel);
    CHECK(fcos > 0.999999 && frel < 1e-5f);
    free(wg); free(wu); free(wd); free(fx); free(fhg); free(fhu); free(fyc); free(fyg);
    return 0;
}

typedef struct {
    double load_ms, prefill_ms, pp_tps, decode_ms, tg_tps, ttft_ms, rss_mib;
    uint64_t gpu_ops, cpu_ops, submits, fences, upload_bytes, download_bytes, alloc_count, persist_bytes;
    uint64_t planner_gpu, planner_cpu, dedicated_vram, shared_heap, mem_mgr_persist;
    int ext_mem_host, ext_mem_budget, ext_push_desc, ext_timeline_sem, dev_lost;
    double gpu_disp_ms, gpu_xfer_ms;
    int top1;
    double cos_vs_cpu;
    float max_err_vs_cpu;
    char text[256];
} mode_res_t;

static int run_model_mode(const char* path, bdna_gpu_mode_t gmode, const char* label,
                          const float* ref_logits, float* out_logits, int* out_V,
                          mode_res_t* out, int gen_steps) {
    memset(out, 0, sizeof(*out));
    bdna_qwen3_load_opts_t lo = {
        .ctx_size = 512, .n_threads = 4, .batch_size = 32,
        .kv_type = BDNA_KV_F16, .attn_mode = BDNA_ATTN_ONLINE,
        .gpu_mode = gmode, .gpu_min_work = 65536ULL,
    };
    bdna_qwen3_model_t* m = NULL;
    char err[256] = {0};
    double tl0 = now_ms();
    CHECK(bdna_qwen3_load(path, &lo, &m, err, sizeof(err)) == BDNA_OK);
    out->load_ms = now_ms() - tl0;

    const bdna_qwen3_config_t* cfg = bdna_qwen3_config(m);
    const bdna_qwen3_tokenizer_t* tok = bdna_qwen3_tokenizer(m);
    *out_V = cfg->vocab_size;

    const char* prompt = "<|im_start|>user\nWhat is the capital of France? Answer in one short sentence.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    int ids[128]; size_t n_p = 0;
    CHECK(bdna_qwen3_tokenizer_encode(tok, prompt, 1, ids, 128, &n_p) == BDNA_OK);

    const float* lg = NULL;
    double tp0 = now_ms();
    CHECK(bdna_qwen3_prefill(m, ids, n_p, &lg) == BDNA_OK);
    out->prefill_ms = now_ms() - tp0;
    out->ttft_ms = out->prefill_ms;
    out->pp_tps = (double)n_p / (out->prefill_ms * 1e-3);
    if (out_logits) memcpy(out_logits, lg, (size_t)cfg->vocab_size * sizeof(float));
    out->top1 = argmax(lg, cfg->vocab_size);
    if (ref_logits) {
        out->cos_vs_cpu = cosine(ref_logits, lg, (size_t)cfg->vocab_size);
        out->max_err_vs_cpu = max_err(ref_logits, lg, (size_t)cfg->vocab_size);
    } else {
        out->cos_vs_cpu = 1.0;
    }

    bdna_qwen3_sample_opts_t greedy = { .temperature = 0.0f };
    size_t txo = 0;
    double td0 = now_ms();
    int done_toks = 0;
    for (int s = 0; s < gen_steps; s++) {
        int nid = bdna_qwen3_sample(lg, cfg->vocab_size, &greedy, NULL);
        if (bdna_qwen3_tokenizer_is_special_stop(tok, nid)) break;
        char piece[64]; size_t pl = 0;
        if (bdna_qwen3_tokenizer_decode_piece(tok, nid, piece, sizeof(piece), &pl) == BDNA_OK && txo + pl + 1 < sizeof(out->text)) {
            memcpy(out->text + txo, piece, pl); txo += pl; out->text[txo] = '\0';
        }
        done_toks++;
        if (s + 1 < gen_steps) CHECK(bdna_qwen3_forward(m, nid, bdna_qwen3_pos(m), &lg) == BDNA_OK);
    }
    out->decode_ms = now_ms() - td0;
    out->tg_tps = done_toks > 0 ? (double)done_toks / (out->decode_ms * 1e-3) : 0.0;
    out->rss_mib = (double)rss_kib() / 1024.0;

    bdna_qwen3_gpu_stats_v2_t v2;
    bdna_qwen3_gpu_stats_v2(m, &v2);
    int active = v2.active; const char* dev = v2.device_name ? v2.device_name : "cpu";
    out->gpu_ops = v2.ops; out->cpu_ops = v2.cpu_fallback_ops;
    out->submits = v2.submits; out->fences = v2.fences;
    out->upload_bytes = v2.upload_bytes; out->download_bytes = v2.download_bytes;
    out->alloc_count = v2.alloc_count; out->persist_bytes = v2.persist_bytes;
    out->planner_gpu = v2.planner_gpu_choices; out->planner_cpu = v2.planner_cpu_choices;
    out->dedicated_vram = v2.dedicated_vram_bytes; out->shared_heap = v2.shared_heap_bytes;
    out->mem_mgr_persist = v2.mem_mgr_persist_used;
    out->ext_mem_host = v2.ext_mem_host; out->ext_mem_budget = v2.ext_mem_budget;
    out->ext_push_desc = v2.ext_push_desc; out->ext_timeline_sem = v2.ext_timeline_sem;
    out->dev_lost = v2.dev_lost;
    out->gpu_disp_ms = v2.dispatch_ms; out->gpu_xfer_ms = v2.xfer_ms;

    printf("  [%-6s] dev='%s' active=%d load=%.0fms pp=%.2f tok/s (%.0fms) tg=%.2f tok/s (%d tok) "
           "top1=%d cos=%.6f rss=%.1fMiB ops=%llu submits=%llu fences=%llu cpu_ops=%llu disp=%.1fms xfer=%.1fms persist=%.1fMiB\n",
           label, dev, active, out->load_ms, out->pp_tps, out->prefill_ms, out->tg_tps, done_toks,
           out->top1, out->cos_vs_cpu, out->rss_mib,
           (unsigned long long)out->gpu_ops, (unsigned long long)out->submits, (unsigned long long)out->fences,
           (unsigned long long)out->cpu_ops, out->gpu_disp_ms, out->gpu_xfer_ms,
           (double)out->persist_bytes / (1024.0 * 1024.0));
    if (active) {
        printf("           exts: ext_mem_host=%d mem_budget=%d push_desc=%d timeline_sem=%d | ded_vram=%.1fMiB shared=%.1fMiB | planner(gpu=%llu cpu=%llu) mem_mgr=%.1fMiB\n",
               out->ext_mem_host, out->ext_mem_budget, out->ext_push_desc, out->ext_timeline_sem,
               (double)out->dedicated_vram / (1024.0 * 1024.0), (double)out->shared_heap / (1024.0 * 1024.0),
               (unsigned long long)out->planner_gpu, (unsigned long long)out->planner_cpu,
               (double)out->mem_mgr_persist / (1024.0 * 1024.0));
    }
    printf("           text=\"%s\"\n", out->text);

    bdna_qwen3_destroy(m);
    return 0;
}

static int test_device_lost_recovery(const char* path, const float* cpu_lg, int V) {
    bdna_qwen3_load_opts_t lo = {
        .ctx_size = 256, .n_threads = 2, .batch_size = 16,
        .kv_type = BDNA_KV_F16, .attn_mode = BDNA_ATTN_ONLINE,
        .gpu_mode = BDNA_GPU_VULKAN,
    };
    bdna_qwen3_model_t* m = NULL; char err[128] = {0};
    CHECK(bdna_qwen3_load(path, &lo, &m, err, sizeof(err)) == BDNA_OK);
    const bdna_qwen3_tokenizer_t* tok = bdna_qwen3_tokenizer(m);
    const char* prompt = "<|im_start|>user\nWhat is the capital of France? Answer in one short sentence.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    int ids[128]; size_t n_p = 0;
    CHECK(bdna_qwen3_tokenizer_encode(tok, prompt, 1, ids, 128, &n_p) == BDNA_OK);
    /* Inject SIMULATED VK_ERROR_DEVICE_LOST before prefill (tests recovery path, NOT real HW fault). */
    bdna_qwen3_inject_gpu_fault(m);
    const float* lg = NULL;
    CHECK(bdna_qwen3_prefill(m, ids, n_p, &lg) == BDNA_OK);
    double c = cosine(cpu_lg, lg, (size_t)V);
    bdna_qwen3_gpu_stats_v2_t v2;
    bdna_qwen3_gpu_stats_v2(m, &v2);
    printf("  [fault-inj] simulated device_lost=%d ops=%llu cpu_fallback_ops=%llu cos=%.6f (PASS)\n",
           v2.dev_lost, (unsigned long long)v2.ops, (unsigned long long)v2.cpu_fallback_ops, c);
    CHECK(v2.dev_lost == 1 && v2.ops == 0 && v2.cpu_fallback_ops > 0 && c > 0.9999);
    bdna_qwen3_destroy(m);
    return 0;
}

int main(int argc, char** argv) {
    const char* model_path = argc > 1 ? argv[1] : "models/qwen3-0.6b/model.gguf";
    const char* json_out = argc > 2 ? argv[2] : "benchmarks/results/helix50_mb2_optimized.json";
    int gen_steps = argc > 3 ? atoi(argv[3]) : 8;

    helix_bk_ctx_t* vk = NULL;
    char err[256] = {0};
    if (helix_bk_open(HELIX_BK_VULKAN, &vk, err, sizeof(err)) != HELIX_OK) {
        printf("test_vulkan_qwen3 SKIP (no Vulkan device: %s)\n", err);
        return 0;
    }
    printf("=== Phase 2: Direct Quantized SPIR-V Kernel Parity (%s) ===\n", helix_bk_ctx_device_name(vk));
    CHECK(test_quant_kernels(vk) == 0);
    helix_bk_close(vk);

    if (access(model_path, R_OK) != 0) {
        printf("test_vulkan_qwen3 PARTIAL (quant kernels PASS; no model at %s)\n", model_path);
        return 0;
    }

    printf("\n=== Phase 3-7: REAL End-to-End Qwen3 Inference (CPU vs Vulkan vs Hybrid) ===\n");
    int V = 0;
    mode_res_t r_cpu, r_vk, r_hyb;
    /* Allocate big enough for Qwen3 vocab (151936) */
    float* cpu_lg = (float*)calloc(262144, sizeof(float));
    CHECK(cpu_lg != NULL);
    CHECK(run_model_mode(model_path, BDNA_GPU_OFF,    "cpu",    NULL,   cpu_lg, &V, &r_cpu, gen_steps) == 0);
    CHECK(run_model_mode(model_path, BDNA_GPU_VULKAN, "vulkan", cpu_lg, NULL,   &V, &r_vk,  gen_steps) == 0);
    CHECK(run_model_mode(model_path, BDNA_GPU_HYBRID, "hybrid", cpu_lg, NULL,   &V, &r_hyb, gen_steps) == 0);
    CHECK(test_device_lost_recovery(model_path, cpu_lg, V) == 0);
    free(cpu_lg);

    /* Assert real GPU execution, command-buffer batching, planner, mem_mgr, and parity! */
    CHECK(r_vk.gpu_ops > 0);
    CHECK(r_vk.submits > 0 && r_vk.submits < r_vk.gpu_ops);
    CHECK(r_vk.fences == r_vk.submits);
    CHECK(r_vk.persist_bytes > 0 && r_vk.mem_mgr_persist == r_vk.persist_bytes);
    CHECK(r_vk.cos_vs_cpu > 0.99);
    CHECK(r_hyb.planner_cpu > 0 || r_hyb.planner_gpu > 0);
    CHECK(r_hyb.cos_vs_cpu > 0.99);

    FILE* jf = fopen(json_out, "w");
    if (jf) {
        fprintf(jf,
            "{\n  \"version\": \"5.0-mb2\",\n  \"model\": \"%s\",\n  \"gen_steps\": %d,\n"
            "  \"modes\": {\n"
            "    \"cpu\": {\"load_ms\":%.1f,\"pp_tps\":%.2f,\"tg_tps\":%.2f,\"ttft_ms\":%.1f,\"rss_mib\":%.1f,\"top1\":%d,\"cos\":%.6f,\"gpu_ops\":%llu,\"cpu_ops\":%llu},\n"
            "    \"vulkan\": {\"load_ms\":%.1f,\"pp_tps\":%.2f,\"tg_tps\":%.2f,\"ttft_ms\":%.1f,\"rss_mib\":%.1f,\"top1\":%d,\"cos\":%.6f,\"max_err\":%.4f,\"gpu_ops\":%llu,\"submits\":%llu,\"fences\":%llu,\"cpu_ops\":%llu,\"upload_bytes\":%llu,\"download_bytes\":%llu,\"alloc_count\":%llu,\"gpu_disp_ms\":%.1f,\"gpu_xfer_ms\":%.1f,\"persist_bytes\":%llu,\"mem_mgr_persist\":%llu,\"dedicated_vram_bytes\":%llu,\"shared_heap_bytes\":%llu,\"ext_mem_host\":%d,\"ext_mem_budget\":%d,\"ext_push_desc\":%d,\"ext_timeline_sem\":%d},\n"
            "    \"hybrid\": {\"load_ms\":%.1f,\"pp_tps\":%.2f,\"tg_tps\":%.2f,\"ttft_ms\":%.1f,\"rss_mib\":%.1f,\"top1\":%d,\"cos\":%.6f,\"max_err\":%.4f,\"gpu_ops\":%llu,\"submits\":%llu,\"fences\":%llu,\"cpu_ops\":%llu,\"planner_gpu\":%llu,\"planner_cpu\":%llu,\"gpu_disp_ms\":%.1f,\"gpu_xfer_ms\":%.1f,\"persist_bytes\":%llu}\n"
            "  }\n}\n",
            model_path, gen_steps,
            r_cpu.load_ms, r_cpu.pp_tps, r_cpu.tg_tps, r_cpu.ttft_ms, r_cpu.rss_mib, r_cpu.top1, r_cpu.cos_vs_cpu,
            (unsigned long long)r_cpu.gpu_ops, (unsigned long long)r_cpu.cpu_ops,
            r_vk.load_ms, r_vk.pp_tps, r_vk.tg_tps, r_vk.ttft_ms, r_vk.rss_mib, r_vk.top1, r_vk.cos_vs_cpu, r_vk.max_err_vs_cpu,
            (unsigned long long)r_vk.gpu_ops, (unsigned long long)r_vk.submits, (unsigned long long)r_vk.fences,
            (unsigned long long)r_vk.cpu_ops, (unsigned long long)r_vk.upload_bytes, (unsigned long long)r_vk.download_bytes,
            (unsigned long long)r_vk.alloc_count, r_vk.gpu_disp_ms, r_vk.gpu_xfer_ms,
            (unsigned long long)r_vk.persist_bytes, (unsigned long long)r_vk.mem_mgr_persist,
            (unsigned long long)r_vk.dedicated_vram, (unsigned long long)r_vk.shared_heap,
            r_vk.ext_mem_host, r_vk.ext_mem_budget, r_vk.ext_push_desc, r_vk.ext_timeline_sem,
            r_hyb.load_ms, r_hyb.pp_tps, r_hyb.tg_tps, r_hyb.ttft_ms, r_hyb.rss_mib, r_hyb.top1, r_hyb.cos_vs_cpu, r_hyb.max_err_vs_cpu,
            (unsigned long long)r_hyb.gpu_ops, (unsigned long long)r_hyb.submits, (unsigned long long)r_hyb.fences,
            (unsigned long long)r_hyb.cpu_ops, (unsigned long long)r_hyb.planner_gpu, (unsigned long long)r_hyb.planner_cpu,
            r_hyb.gpu_disp_ms, r_hyb.gpu_xfer_ms, (unsigned long long)r_hyb.persist_bytes);
        fclose(jf);
        printf("\nSAVED %s\n", json_out);
    }
    printf("test_vulkan_qwen3 PASS (REAL Qwen3 quantized Vulkan GPU + hybrid verified!)\n");
    return 0;
}
