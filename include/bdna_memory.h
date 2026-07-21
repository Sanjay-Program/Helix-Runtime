#ifndef BDNA_MEMORY_H
#define BDNA_MEMORY_H

#ifdef __cplusplus
extern "C" {
#endif

#include "bdna.h"
#include <stddef.h>
#include <stdint.h>

/* Tiers of allocation */
typedef enum {
    BDNA_MEM_HOST_PINNED, /* Pinned memory for fast CPU-GPU transfers (not yet fully implemented) */
    BDNA_MEM_NUMA_LOCAL,  /* NUMA-aware local memory */
    BDNA_MEM_MMAP_RO      /* Read-only zero copy memory */
} bdna_mem_tier_t;

typedef struct bdna_allocator bdna_allocator_t;

/* 1. Global Initialization */
bdna_status_t bdna_memory_init(void);
void bdna_memory_deinit(void);

/* 2. Arena Allocators */
bdna_allocator_t* bdna_allocator_create(size_t capacity, bdna_mem_tier_t tier);
void* bdna_allocator_alloc(bdna_allocator_t* allocator, size_t size, size_t alignment);
void  bdna_allocator_reset(bdna_allocator_t* allocator);
void  bdna_allocator_destroy(bdna_allocator_t* allocator);

/* 3. Thread-Local Workspace */
void* bdna_workspace_alloc(size_t size);
void  bdna_workspace_reset(void); /* Resets the calling thread's workspace */

/* 4. Zero-Copy I/O */
void* bdna_mmap_file(const char* filepath, size_t* out_size);
void  bdna_munmap_file(void* ptr, size_t size);

#ifdef __cplusplus
}
#endif

#endif /* BDNA_MEMORY_H */
