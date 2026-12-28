/*
 * SIMD capability detection
 */
#include "bdna.h"
#include <string.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <cpuid.h>
#endif

#if defined(__arm__) || defined(__aarch64__)
#include <sys/auxv.h>
#endif

uint32_t bdna_detect_simd(void) {
    uint32_t flags = BDNA_SIMD_NONE;

#if defined(__x86_64__) || defined(_M_X64)
    unsigned int eax, ebx, ecx, edx;
    if (__get_cpuid(0, &eax, &ebx, &ecx, &edx)) {
        unsigned int max_level = eax;
        if (max_level >= 1) {
            __get_cpuid(1, &eax, &ebx, &ecx, &edx);
            if (edx & (1 << 26)) flags |= BDNA_SIMD_SSE2;
            if ((ecx & (1U << 27)) && (ecx & (1U << 28))) {
                unsigned int xcr0_low, xcr0_high;
                __asm__ volatile ("xgetbv"
                                  : "=a"(xcr0_low), "=d"(xcr0_high)
                                  : "c"(0));
                uint64_t xcr0 = ((uint64_t)xcr0_high << 32) | xcr0_low;
                if ((xcr0 & UINT64_C(0x6)) == UINT64_C(0x6)) {
                    flags |= BDNA_SIMD_AVX;
                    if (ecx & (1U << 12)) flags |= BDNA_SIMD_FMA;
                    if (max_level >= 7) {
                        __get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx);
                        if (ebx & (1U << 5)) flags |= BDNA_SIMD_AVX2;
                        if ((xcr0 & UINT64_C(0xe6)) == UINT64_C(0xe6)) {
                            if (ebx & (1U << 16)) flags |= BDNA_SIMD_AVX512F;
                            if (ebx & (1U << 17)) flags |= BDNA_SIMD_AVX512DQ;
                            if (ebx & (1U << 30)) flags |= BDNA_SIMD_AVX512BW;
                            if (ecx & (1U << 1))  flags |= BDNA_SIMD_AVX512VL;
                            if (ecx & (1U << 11)) flags |= BDNA_SIMD_AVX512_VNNI;
                        }
                    }
                }
            }
        }
    }
#elif defined(__aarch64__)
    unsigned long hwcap = getauxval(AT_HWCAP);
    unsigned long hwcap2 = getauxval(AT_HWCAP2);
    if (hwcap & (1 << 12)) flags |= BDNA_SIMD_NEON;
    if (hwcap2 & (1 << 1)) flags |= BDNA_SIMD_SVE;
    if (hwcap2 & (1 << 2)) flags |= BDNA_SIMD_SVE2;
    if (hwcap & (1 << 15)) flags |= BDNA_SIMD_NEON_FP16;
#elif defined(__arm__)
    unsigned long hwcap = getauxval(AT_HWCAP);
    if (hwcap & (1 << 12)) flags |= BDNA_SIMD_NEON;
#endif
    return flags;
}

const char* bdna_simd_name(uint32_t flags) {
    static _Thread_local char buf[256];
    buf[0] = '\0';
    if (flags & BDNA_SIMD_AVX512_VNNI) strcat(buf, "AVX-512VNNI ");
    if (flags & BDNA_SIMD_AVX512F)  strcat(buf, "AVX-512F ");
    if (flags & BDNA_SIMD_AVX512VL) strcat(buf, "AVX-512VL ");
    if (flags & BDNA_SIMD_AVX512BW) strcat(buf, "AVX-512BW ");
    if (flags & BDNA_SIMD_AVX512DQ) strcat(buf, "AVX-512DQ ");
    if (flags & BDNA_SIMD_AVX2)     strcat(buf, "AVX2 ");
    if (flags & BDNA_SIMD_FMA)      strcat(buf, "FMA ");
    if (flags & BDNA_SIMD_AVX)      strcat(buf, "AVX ");
    if (flags & BDNA_SIMD_SSE2)     strcat(buf, "SSE2 ");
    if (flags & BDNA_SIMD_SVE2)     strcat(buf, "SVE2 ");
    if (flags & BDNA_SIMD_SVE)      strcat(buf, "SVE ");
    if (flags & BDNA_SIMD_NEON_FP16) strcat(buf, "NEON-FP16 ");
    if (flags & BDNA_SIMD_NEON)     strcat(buf, "NEON ");
    if (flags & BDNA_SIMD_AMX)      strcat(buf, "AMX ");
    if (flags == BDNA_SIMD_NONE)    strcat(buf, "Scalar ");
    return buf;
}
