#include "bdna.h"
#include "bdna_memory.h"
#include <stdio.h>
#include <assert.h>
#include <stdint.h>
#include <string.h>
#include <pthread.h>

void test_arena_alignment() {
    bdna_allocator_t* arena = bdna_allocator_create(1024, BDNA_MEM_NUMA_LOCAL);
    assert(arena != NULL);
    
    /* Allocate 64-byte aligned blocks */
    void* p1 = bdna_allocator_alloc(arena, 12, 64);
    void* p2 = bdna_allocator_alloc(arena, 15, 64);
    void* p3 = bdna_allocator_alloc(arena, 7, 32);
    
    /* Check alignment */
    assert(((uintptr_t)p1 % 64) == 0);
    assert(((uintptr_t)p2 % 64) == 0);
    assert(((uintptr_t)p3 % 32) == 0);
    
    /* Test reset */
    bdna_allocator_reset(arena);
    void* p4 = bdna_allocator_alloc(arena, 100, 64);
    assert(p4 == p1); /* Should reuse the exact same memory */
    
    bdna_allocator_destroy(arena);
    printf("Arena alignment test PASSED\n");
}

void* thread_worker(void* arg) {
    (void)arg;
    for (int i = 0; i < 100; i++) {
        void* p = bdna_workspace_alloc(256);
        assert(p != NULL);
        assert(((uintptr_t)p % 64) == 0);
        /* Fill to ensure no segfaults */
        memset(p, 0xAB, 256);
    }
    bdna_workspace_reset();
    return NULL;
}

void test_thread_local_workspace() {
    bdna_memory_init();
    
    pthread_t threads[4];
    for (int i = 0; i < 4; i++) {
        pthread_create(&threads[i], NULL, thread_worker, NULL);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(threads[i], NULL);
    }
    
    bdna_memory_deinit();
    printf("Thread-local workspace test PASSED\n");
}

void test_mmap_zero_copy() {
    /* Create a dummy file */
    const char* filename = "dummy_weights.bin";
    FILE* f = fopen(filename, "wb");
    uint8_t data[1024];
    for (int i = 0; i < 1024; i++) data[i] = (uint8_t)(i % 256);
    fwrite(data, 1, 1024, f);
    fclose(f);
    
    /* Map it */
    size_t size;
    void* ptr = bdna_mmap_file(filename, &size);
    assert(ptr != NULL);
    assert(size == 1024);
    
    /* Verify data */
    uint8_t* mapped = (uint8_t*)ptr;
    for (int i = 0; i < 1024; i++) {
        assert(mapped[i] == (uint8_t)(i % 256));
    }
    
    bdna_munmap_file(ptr, size);
    remove(filename);
    printf("MMap zero-copy test PASSED\n");
}

int main() {
    test_arena_alignment();
    test_thread_local_workspace();
    test_mmap_zero_copy();
    printf("Memory runtime tests all PASSED\n");
    return 0;
}
