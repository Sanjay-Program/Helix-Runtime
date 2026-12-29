#include "../src/backend/backend.h"
#include "../src/backend/cuda/cuda_backend.h"
#include "../src/graph/exec_planner.h"
#include "../src/telemetry/energy.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

extern int helix_metal_bk_probe(helix_bk_info_t* out);

int main(void) {
    printf("=== Helix 6.0 Core Unit Tests ===\n");

    /* 1. CUDA SM classification & dispatch policy (pure-C, host-independent). */
    assert(helix_cuda_classify_sm(8, 0) == HELIX_CUDA_ARCH_AMPERE);
    assert(helix_cuda_classify_sm(8, 6) == HELIX_CUDA_ARCH_AMPERE);
    assert(helix_cuda_classify_sm(8, 9) == HELIX_CUDA_ARCH_ADA);
    assert(helix_cuda_classify_sm(9, 0) == HELIX_CUDA_ARCH_HOPPER);
    assert(helix_cuda_classify_sm(10, 0) == HELIX_CUDA_ARCH_BLACKWELL);
    assert(helix_cuda_classify_sm(12, 0) == HELIX_CUDA_ARCH_BLACKWELL);
    assert(helix_cuda_classify_sm(7, 5) == HELIX_CUDA_ARCH_UNKNOWN);

    assert(helix_cuda_bucket_batch(1) == 1);
    assert(helix_cuda_bucket_batch(3) == 4);
    assert(helix_cuda_bucket_batch(17) == 24);
    assert(helix_cuda_bucket_batch(130) == 192);

    helix_cuda_caps_t ada = { .arch = HELIX_CUDA_ARCH_ADA, .has_tf32 = 1, .has_bf16 = 1, .has_fp8 = 1, .has_nvfp4 = 0 };
    assert(helix_cuda_select_gemm_path(&ada, HELIX_CUDA_DTYPE_Q4K, 1, 4096, 4096) == HELIX_CUDA_GEMM_WARP_Q4K);
    assert(helix_cuda_select_gemm_path(&ada, HELIX_CUDA_DTYPE_Q6K, 1, 4096, 4096) == HELIX_CUDA_GEMM_WARP_Q6K);
    assert(helix_cuda_select_gemm_path(&ada, HELIX_CUDA_DTYPE_Q8_0, 1, 4096, 4096) == HELIX_CUDA_GEMM_WARP_Q8_0);
    assert(helix_cuda_select_gemm_path(&ada, HELIX_CUDA_DTYPE_FP8, 32, 4096, 4096) == HELIX_CUDA_GEMM_CUBLASLT_FP8);
    assert(helix_cuda_select_gemm_path(&ada, HELIX_CUDA_DTYPE_FP8, 1, 4096, 4096) == HELIX_CUDA_GEMM_UNSUPPORTED);
    assert(helix_cuda_select_gemm_path(&ada, HELIX_CUDA_DTYPE_NVFP4, 32, 4096, 4096) == HELIX_CUDA_GEMM_UNSUPPORTED);
    assert(helix_cuda_select_gemm_path(&ada, HELIX_CUDA_DTYPE_F32, 32, 512, 512) == HELIX_CUDA_GEMM_CUBLAS_TF32);
    assert(helix_cuda_select_gemm_path(&ada, HELIX_CUDA_DTYPE_F32, 1, 512, 512) == HELIX_CUDA_GEMM_CUBLAS_F32);

    helix_cuda_caps_t bw = ada;
    bw.arch = HELIX_CUDA_ARCH_BLACKWELL;
    bw.has_nvfp4 = 1;
    assert(helix_cuda_select_gemm_path(&bw, HELIX_CUDA_DTYPE_NVFP4, 16, 4096, 4096) == HELIX_CUDA_GEMM_NVFP4_TC);

    /* Qwen3-0.6B FP16 KV: 28 layers, 8 kv heads, 128 head_dim, 2048 ctx, 2 bytes/elem = 224 MiB */
    uint64_t kv = helix_cuda_estimate_paged_kv_bytes(28, 8, 128, 2048, 2);
    assert(kv == 28ULL * 8ULL * 128ULL * 2048ULL * 2ULL * 2ULL);
    assert(helix_cuda_estimate_paged_kv_bytes(UINT32_MAX, UINT32_MAX, UINT32_MAX, 1024, 2) == UINT64_MAX);
    printf("  [ok] CUDA arch/dispatch/bucket/KV-estimate helpers\n");

    /* 2. Honest unsupported reporting on non-CUDA/non-ROCm/non-Metal hosts. */
#ifndef HELIX_HAVE_CUDA
    helix_bk_ctx_t* cu = NULL;
    char err[128] = {0};
    assert(helix_bk_open(HELIX_BK_CUDA, &cu, err, sizeof(err)) == HELIX_ERR_UNSUPPORTED);
    assert(cu == NULL);
    helix_cuda_caps_t qcaps;
    assert(helix_cuda_query_caps(0, &qcaps) == HELIX_ERR_UNSUPPORTED);
    helix_cuda_topology_t topo;
    assert(helix_cuda_discover_topology(&topo) == HELIX_ERR_UNSUPPORTED);
    assert(helix_cuda_graph_begin(NULL, 1) == HELIX_ERR_UNSUPPORTED);
    printf("  [ok] CUDA backend honestly reports UNSUPPORTED without nvcc/GPU\n");
#endif

    helix_bk_info_t rinfo, minfo;
    assert(helix_rocm_bk_probe(&rinfo) == 0 && rinfo.available == 0);
    assert(helix_metal_bk_probe(&minfo) == 0 && minfo.available == 0);
    printf("  [ok] ROCm & Metal probes honestly report unavailable\n");

    /* 3. Energy telemetry probe & delta arithmetic (synthetic unit check clearly labeled). */
    helix_energy_caps_t ecaps;
    helix_energy_probe(&ecaps);
    printf("  [info] energy probe: rapl=%d(%s) nvml=%d(%s) hwmon=%d(%s)\n",
           ecaps.rapl_available, ecaps.rapl_status,
           ecaps.nvml_available, ecaps.nvml_status,
           ecaps.hwmon_available, ecaps.hwmon_status);
    helix_energy_sample_t invalid_s = {0};
    helix_energy_report_t erep;
    assert(helix_energy_diff(&invalid_s, &invalid_s, 100, 0.12, &erep) == HELIX_ERR_UNSUPPORTED);
    assert(erep.measured == 0 && erep.energy_joules == 0.0);

    helix_energy_sample_t s0 = { .source = HELIX_ENERGY_SRC_RAPL, .ts_ms = 1000.0, .valid = 1, .energy_uj = 1000000ULL };
    helix_energy_sample_t s1 = { .source = HELIX_ENERGY_SRC_RAPL, .ts_ms = 3000.0, .valid = 1, .energy_uj = 21000000ULL };
    assert(helix_energy_diff(&s0, &s1, 200, 0.10, &erep) == HELIX_OK);
    assert(erep.measured == 1);
    assert(fabs(erep.energy_joules - 20.0) < 1e-6);
    assert(fabs(erep.avg_power_watts - 10.0) < 1e-6);
    assert(fabs(erep.tokens_per_joule - 10.0) < 1e-6);
    assert(fabs(erep.tokens_per_watt - 10.0) < 1e-6);
    printf("  [ok] energy telemetry probe & delta math\n");

    /* 4. Hardware-aware execution planner v2. */
    helix_dev_cost_profile_t tgl = helix_plan_profile_measured_host_tgl();
    helix_workload_plan_t wp;
    assert(helix_plan_workload_explain(&tgl, 484ULL << 20, 128ULL << 20, 2048, 1, 0, &wp) == HELIX_OK);
    assert(wp.backend == HELIX_BK_CPU); /* Measured i3-1125G4 CPU > UHD GT2 */
    printf("  [plan] TGL: bk=%s attn=%s (%s)\n", helix_bk_name(wp.backend), wp.attention_mode, wp.explanation);

    helix_dev_cost_profile_t h100 = helix_plan_profile_cuda_arch(9, 0, 80ULL << 30);
    assert(helix_plan_workload_explain(&h100, 4800ULL << 20, 512ULL << 20, 4096, 8, 0, &wp) == HELIX_OK);
    assert(wp.backend == HELIX_BK_CUDA && wp.graph_batch_bucket == 8 && wp.use_prefix_cache == 1);
    printf("  [plan] H100 prior: bk=%s attn=%s kv=%s\n", helix_bk_name(wp.backend), wp.attention_mode, wp.kv_dtype);

    /* Low VRAM forces CPU safely */
    helix_dev_cost_profile_t small_gpu = helix_plan_profile_cuda_arch(8, 6, 512ULL << 20);
    assert(helix_plan_workload_explain(&small_gpu, 4800ULL << 20, 512ULL << 20, 2048, 1, 0, &wp) == HELIX_OK);
    assert(wp.backend == HELIX_BK_CPU);
    printf("  [ok] hardware-aware planner v2\n");

    printf("test_helix60_core PASS\n");
    return 0;
}