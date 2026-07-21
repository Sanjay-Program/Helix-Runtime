/*
 * FP16/BF16 conversion utilities
 */
#include "bdna.h"
#include <stdint.h>

uint16_t bdna_f32_to_f16(float f) {
    union { float f; uint32_t i; } u = {f};
    uint32_t si = u.i;
    uint32_t sign = (si >> 16) & 0x8000;
    int32_t exp = ((si >> 23) & 0xFF) - 112;
    uint32_t mant = si & 0x007FFFFF;

    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x00800000) >> (1 - exp);
        return (uint16_t)(sign | (mant >> 13));
    } else if (exp == 143) {
        return (uint16_t)(sign | 0x7C00 | (mant ? 0x200 : 0));
    }
    if (exp > 30) return (uint16_t)(sign | 0x7C00);
    return (uint16_t)(sign | (exp << 10) | (mant >> 13));
}

float bdna_f16_to_f32(uint16_t h) {
    uint32_t sign = (h >> 15) & 0x1;
    int32_t exp = ((h >> 10) & 0x1F) - 15;
    uint32_t mant = h & 0x3FF;

    if (exp == -15) {
        if (mant == 0) return sign ? -0.0f : 0.0f;
        exp = -14;
        while ((mant & 0x400) == 0) { mant <<= 1; exp--; }
        mant &= 0x3FF;
    } else if (exp == 16) {
        union { uint32_t i; float f; } u;
        u.i = (sign << 31) | 0x7F800000 | (mant << 13);
        return u.f;
    }
    union { uint32_t i; float f; } u;
    u.i = (sign << 31) | ((exp + 127) << 23) | (mant << 13);
    return u.f;
}

uint16_t bdna_f32_to_bf16(float f) {
    union { float f; uint32_t i; } u = {f};
    return (uint16_t)(u.i >> 16);
}

float bdna_bf16_to_f32(uint16_t b) {
    union { uint32_t i; float f; } u;
    u.i = ((uint32_t)b) << 16;
    return u.f;
}
