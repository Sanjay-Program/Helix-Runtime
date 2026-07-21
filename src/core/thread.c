#include "bdna.h"
#include <pthread.h>
#include <stdlib.h>
#include <stdio.h>
#include <stdbool.h>

#define MAX_THREADS 128

typedef struct {
    int start;
    int end;
    int current;
    int tasks_done;
    int total_tasks;
    bdna_task_fn func;
    void* arg;
    bool is_active;
} thread_task_t;

struct bdna_threadpool {
    pthread_t threads[MAX_THREADS];
    int num_threads;
    bool shutdown;
    
    pthread_mutex_t lock;
    pthread_cond_t task_cond;
    pthread_cond_t wait_cond;
    
    thread_task_t task;
};

static struct bdna_threadpool* g_pool = NULL;

static void* worker_thread(void* arg) {
    struct bdna_threadpool* pool = (struct bdna_threadpool*)arg;
    
    while (1) {
        pthread_mutex_lock(&pool->lock);
        
        while (!pool->shutdown && !pool->task.is_active) {
            pthread_cond_wait(&pool->task_cond, &pool->lock);
        }
        
        if (pool->shutdown && !pool->task.is_active) {
            pthread_mutex_unlock(&pool->lock);
            break;
        }
        
        int t_start = pool->task.current;
        if (t_start >= pool->task.end) {
            // Task is already picked up by other threads, go back to sleep
            // But we must check if we should wait
            pool->task.is_active = false; // It's done from distribution perspective
            pthread_mutex_unlock(&pool->lock);
            continue;
        }
        
        int chunk_size = (pool->task.total_tasks + pool->num_threads - 1) / pool->num_threads;
        if (chunk_size < 1) chunk_size = 1;
        
        int t_end = t_start + chunk_size;
        if (t_end > pool->task.end) t_end = pool->task.end;
        pool->task.current = t_end;
        
        bdna_task_fn func = pool->task.func;
        void* task_arg = pool->task.arg;
        
        pthread_mutex_unlock(&pool->lock);
        
        func(t_start, t_end, task_arg);
        
        pthread_mutex_lock(&pool->lock);
        pool->task.tasks_done += (t_end - t_start);
        if (pool->task.tasks_done >= pool->task.total_tasks) {
            pool->task.is_active = false;
            pthread_cond_signal(&pool->wait_cond);
        }
        pthread_mutex_unlock(&pool->lock);
    }
    
    return NULL;
}

bdna_status_t bdna_threadpool_init(int num_threads) {
    if (g_pool) return BDNA_OK;
    
    g_pool = (struct bdna_threadpool*)calloc(1, sizeof(struct bdna_threadpool));
    if (!g_pool) return BDNA_ERR_NOMEM;
    
    g_pool->num_threads = num_threads <= 0 ? 4 : num_threads;
    if (g_pool->num_threads > MAX_THREADS) g_pool->num_threads = MAX_THREADS;
    
    pthread_mutex_init(&g_pool->lock, NULL);
    pthread_cond_init(&g_pool->task_cond, NULL);
    pthread_cond_init(&g_pool->wait_cond, NULL);
    g_pool->shutdown = false;
    g_pool->task.is_active = false;
    
    for (int i = 0; i < g_pool->num_threads; i++) {
        if (pthread_create(&g_pool->threads[i], NULL, worker_thread, g_pool) != 0) {
            g_pool->shutdown = true;
            return BDNA_ERR_NOMEM;
        }
    }
    
    return BDNA_OK;
}

void bdna_threadpool_shutdown(void) {
    if (!g_pool) return;
    
    pthread_mutex_lock(&g_pool->lock);
    g_pool->shutdown = true;
    pthread_cond_broadcast(&g_pool->task_cond);
    pthread_mutex_unlock(&g_pool->lock);
    
    for (int i = 0; i < g_pool->num_threads; i++) {
        pthread_join(g_pool->threads[i], NULL);
    }
    
    pthread_mutex_destroy(&g_pool->lock);
    pthread_cond_destroy(&g_pool->task_cond);
    pthread_cond_destroy(&g_pool->wait_cond);
    
    free(g_pool);
    g_pool = NULL;
}

void bdna_parallel_for(int start, int end, bdna_task_fn func, void* arg) {
    if (!g_pool || end - start <= 1) {
        func(start, end, arg);
        return;
    }
    
    pthread_mutex_lock(&g_pool->lock);
    
    g_pool->task.start = start;
    g_pool->task.end = end;
    g_pool->task.current = start;
    g_pool->task.tasks_done = 0;
    g_pool->task.total_tasks = end - start;
    g_pool->task.func = func;
    g_pool->task.arg = arg;
    g_pool->task.is_active = true;
    
    pthread_cond_broadcast(&g_pool->task_cond);
    
    while (g_pool->task.tasks_done < g_pool->task.total_tasks) {
        pthread_cond_wait(&g_pool->wait_cond, &g_pool->lock);
    }
    
    pthread_mutex_unlock(&g_pool->lock);
}
