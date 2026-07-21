/*
 * BDNA Memory Runtime
 * Phase 4-5: lock-free, zero-copy, aligned arena allocation.
 */
#define _POSIX_C_SOURCE 200112L
#include "bdna_memory.h"
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <stdalign.h>

/* Cache-line aligned block */
typedef struct bdna_arena_block {
    uint8_t* base;
    size_t capacity;
    size_t offset;
    struct bdna_arena_block* next;
} __attribute__((aligned(64))) bdna_arena_block_t;

struct bdna_allocator {
    bdna_arena_block_t* head;
    bdna_arena_block_t* current;
    bdna_mem_tier_t tier;
    int numa_node;
};

/* Thread-local workspace */
static _Thread_local bdna_allocator_t* tl_workspace = NULL;

bdna_status_t bdna_memory_init(void) {
    /* Global init here */
    return BDNA_OK;
}

void bdna_memory_deinit(void) {
    if (tl_workspace) {
        bdna_allocator_destroy(tl_workspace);
        tl_workspace = NULL;
    }
}

static void* bdna_aligned_alloc_internal(size_t size, size_t alignment, bdna_mem_tier_t tier) {
    void* ptr = NULL;
    (void)tier;
    if (posix_memalign(&ptr, alignment, size) != 0) return NULL;
    return ptr;
}

static void bdna_aligned_free_internal(void* ptr, bdna_mem_tier_t tier, size_t size) {
    (void)tier;
    (void)size;
    free(ptr);
}

/* Legacy / manual memory allocation for compatibility */
void* bdna_aligned_malloc(size_t size, int alignment) {
    return bdna_aligned_alloc_internal(size, (size_t)alignment, BDNA_MEM_NUMA_LOCAL);
}

void bdna_aligned_free(void* ptr) {
    free(ptr);
}

bdna_allocator_t* bdna_allocator_create(size_t capacity, bdna_mem_tier_t tier) {
    bdna_allocator_t* arena = (bdna_allocator_t*)calloc(1, sizeof(bdna_allocator_t));
    if (!arena) return NULL;
    
    arena->tier = tier;
    arena->head = (bdna_arena_block_t*)bdna_aligned_alloc_internal(sizeof(bdna_arena_block_t), 64, tier);
    if (!arena->head) {
        free(arena);
        return NULL;
    }
    
    arena->head->base = (uint8_t*)bdna_aligned_alloc_internal(capacity, 64, tier);
    if (!arena->head->base) {
        bdna_aligned_free_internal(arena->head, tier, sizeof(bdna_arena_block_t));
        free(arena);
        return NULL;
    }
    
    arena->head->capacity = capacity;
    arena->head->offset = 0;
    arena->head->next = NULL;
    arena->current = arena->head;
    
    return arena;
}

void* bdna_allocator_alloc(bdna_allocator_t* arena, size_t size, size_t alignment) {
    if (!arena || !arena->current) return NULL;
    
    /* Fast path bump allocation */
    bdna_arena_block_t* block = arena->current;
    
    size_t align_offset = ((size_t)block->base + block->offset) % alignment;
    size_t padding = (align_offset == 0) ? 0 : (alignment - align_offset);
    
    if (block->offset + padding + size <= block->capacity) {
        block->offset += padding;
        void* ptr = block->base + block->offset;
        block->offset += size;
        return ptr;
    }
    
    /* Out of memory in this block, allocate a new one (double capacity) */
    size_t new_cap = block->capacity * 2;
    if (new_cap < size + padding) new_cap = (size + padding) * 2;
    
    bdna_arena_block_t* new_block = (bdna_arena_block_t*)bdna_aligned_alloc_internal(sizeof(bdna_arena_block_t), 64, arena->tier);
    if (!new_block) return NULL;
    
    new_block->base = (uint8_t*)bdna_aligned_alloc_internal(new_cap, 64, arena->tier);
    if (!new_block->base) {
        bdna_aligned_free_internal(new_block, arena->tier, sizeof(bdna_arena_block_t));
        return NULL;
    }
    
    new_block->capacity = new_cap;
    new_block->offset = size; /* Assuming 64-byte alignment on base satisfies requested alignment */
    new_block->next = NULL;
    
    block->next = new_block;
    arena->current = new_block;
    
    return new_block->base;
}

void bdna_allocator_reset(bdna_allocator_t* arena) {
    if (!arena) return;
    bdna_arena_block_t* block = arena->head;
    while (block) {
        block->offset = 0;
        block = block->next;
    }
    arena->current = arena->head;
}

void bdna_allocator_destroy(bdna_allocator_t* arena) {
    if (!arena) return;
    bdna_arena_block_t* block = arena->head;
    while (block) {
        bdna_arena_block_t* next = block->next;
        bdna_aligned_free_internal(block->base, arena->tier, block->capacity);
        bdna_aligned_free_internal(block, arena->tier, sizeof(bdna_arena_block_t));
        block = next;
    }
    free(arena);
}

void* bdna_workspace_alloc(size_t size) {
    if (!tl_workspace) {
        /* Default 16MB thread-local workspace */
        tl_workspace = bdna_allocator_create(16 * 1024 * 1024, BDNA_MEM_NUMA_LOCAL);
        if (!tl_workspace) return NULL;
    }
    return bdna_allocator_alloc(tl_workspace, size, 64);
}

void bdna_workspace_reset(void) {
    if (tl_workspace) {
        bdna_allocator_reset(tl_workspace);
    }
}

void* bdna_mmap_file(const char* filepath, size_t* out_size) {
    int fd = open(filepath, O_RDONLY);
    if (fd < 0) return NULL;
    
    struct stat st;
    if (fstat(fd, &st) < 0) {
        close(fd);
        return NULL;
    }
    
    void* ptr = mmap(NULL, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    close(fd); /* Safe to close after mmap */
    
    if (ptr == MAP_FAILED) return NULL;
    
    if (out_size) *out_size = st.st_size;
    return ptr;
}

void bdna_munmap_file(void* ptr, size_t size) {
    if (ptr && ptr != MAP_FAILED) {
        munmap(ptr, size);
    }
}

/* ==========================================================================
 * PHASE 32: PAGED KV-CACHE MEMORY POOL
 * ========================================================================== */

struct bdna_kv_page_pool {
    int num_blocks;
    int block_size_floats;
    float* k_cache;
    float* v_cache;
    int* free_list;
    int free_head;
};

bdna_kv_page_pool_t* bdna_kv_pool_create(int num_blocks, int block_size_floats) {
    bdna_kv_page_pool_t* pool = (bdna_kv_page_pool_t*)malloc(sizeof(bdna_kv_page_pool_t));
    pool->num_blocks = num_blocks;
    pool->block_size_floats = block_size_floats;
    
    // Allocate contiguous backing storage for all pages
    pool->k_cache = (float*)malloc(num_blocks * block_size_floats * sizeof(float));
    pool->v_cache = (float*)malloc(num_blocks * block_size_floats * sizeof(float));
    
    // Initialize free list (stack of available block indices)
    pool->free_list = (int*)malloc(num_blocks * sizeof(int));
    for (int i = 0; i < num_blocks; i++) {
        pool->free_list[i] = num_blocks - 1 - i; // Stack pops from the end
    }
    pool->free_head = num_blocks;
    
    return pool;
}

void bdna_kv_pool_destroy(bdna_kv_page_pool_t* pool) {
    if (!pool) return;
    if (pool->k_cache) free(pool->k_cache);
    if (pool->v_cache) free(pool->v_cache);
    if (pool->free_list) free(pool->free_list);
    free(pool);
}

int bdna_kv_pool_alloc_block(bdna_kv_page_pool_t* pool) {
    if (pool->free_head == 0) return -1; // Out of memory
    pool->free_head--;
    return pool->free_list[pool->free_head];
}

void bdna_kv_pool_free_block(bdna_kv_page_pool_t* pool, int block_idx) {
    if (pool->free_head >= pool->num_blocks) return; // Prevent overflow
    pool->free_list[pool->free_head] = block_idx;
    pool->free_head++;
}

float* bdna_kv_pool_get_k(bdna_kv_page_pool_t* pool, int block_idx) {
    if (block_idx < 0 || block_idx >= pool->num_blocks) return NULL;
    return pool->k_cache + (block_idx * pool->block_size_floats);
}

float* bdna_kv_pool_get_v(bdna_kv_page_pool_t* pool, int block_idx) {
    if (block_idx < 0 || block_idx >= pool->num_blocks) return NULL;
    return pool->v_cache + (block_idx * pool->block_size_floats);
}

/* ==========================================================================
 * PHASE 42: NVMe KV-CACHE OFFLOADING (INFINITE CONTEXT MMAP ENGINE)
 * ========================================================================== */

float* bdna_mmap_kv_cache_create(const char* filepath, size_t bytes) {
    // Open or create the file
    int fd = open(filepath, O_RDWR | O_CREAT, 0666);
    if (fd < 0) {
        perror("bdna_mmap_kv_cache_create open");
        return NULL;
    }
    
    // Fast-resize the file to the requested size (creates a sparse file on modern filesystems)
    if (ftruncate(fd, bytes) != 0) {
        perror("bdna_mmap_kv_cache_create ftruncate");
        close(fd);
        return NULL;
    }
    
    // Memory map the file to a virtual pointer
    void* ptr = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd); // File descriptor can be safely closed after mapping
    
    if (ptr == MAP_FAILED) {
        perror("bdna_mmap_kv_cache_create mmap");
        return NULL;
    }
    
    // Instruct the OS kernel to optimize for random page-fault prefetching
    // (KV cache blocks are accessed sporadically across heads during attention)
#if defined(MADV_RANDOM)
    madvise(ptr, bytes, MADV_RANDOM);
#endif

    return (float*)ptr;
}

void bdna_mmap_kv_cache_close(float* ptr, size_t bytes) {
    if (ptr && ptr != MAP_FAILED) {
        // Force sync any dirty pages to disk before unmapping
        msync((void*)ptr, bytes, MS_SYNC);
        munmap((void*)ptr, bytes);
    }
}
