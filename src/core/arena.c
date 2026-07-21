/*
 * BDNA Memory Arena - Bump allocator for zero-malloc inference
 */
#include "bdna.h"
#include <stdlib.h>
#include <string.h>

typedef struct bdna_arena {
    uint8_t* base;
    size_t   capacity;
    size_t   offset;
    int      alignment;
} bdna_arena_t;

bdna_arena_t* bdna_arena_create(size_t capacity) {
    bdna_arena_t* a = (bdna_arena_t*)calloc(1, sizeof(bdna_arena_t));
    if (!a) return NULL;
    a->capacity = capacity;
    a->alignment = 64;
    a->base = (uint8_t*)bdna_aligned_malloc(capacity, 64);
    if (!a->base) { free(a); return NULL; }
    a->offset = 0;
    return a;
}

void* bdna_arena_alloc(bdna_arena_t* a, size_t size, int alignment) {
    if (!a) return NULL;
    size_t mask = (size_t)(alignment - 1);
    size_t aligned_off = (a->offset + mask) & ~mask;
    if (aligned_off + size > a->capacity) return NULL;
    void* ptr = a->base + aligned_off;
    a->offset = aligned_off + size;
    return ptr;
}

void bdna_arena_reset(bdna_arena_t* a) { if (a) a->offset = 0; }
void bdna_arena_free(bdna_arena_t* a) {
    if (!a) return;
    if (a->base) bdna_aligned_free(a->base);
    free(a);
}
size_t bdna_arena_used(const bdna_arena_t* a) { return a ? a->offset : 0; }
