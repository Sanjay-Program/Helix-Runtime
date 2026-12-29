#define _POSIX_C_SOURCE 200809L
#include "helix_model_mgr.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

struct helix_model_mgr {
    helix_mgr_cfg_t cfg;
    helix_runtime_t* rt;
    helix_cpu_caps_t caps;

    pthread_mutex_t mu;
    pthread_cond_t cv;
    pthread_t reaper;
    int reaper_running;
    int stopping;

    helix_model_state_t state;
    helix_model_t* model;
    helix_model_info_t info;
    char model_name[128];
    char model_path[512];
    char digest[80];
    int active_requests;
    uint64_t model_size_bytes;
    uint64_t load_ms;
    int64_t loaded_at;
    int64_t last_used_at;
    int keep_alive_sec;
    int total_reuses;
    char error_msg[256];
};

static uint64_t mono_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000ULL + (uint64_t)ts.tv_nsec / 1000000ULL;
}

static uint64_t current_rss_bytes(void) {
    FILE* f = fopen("/proc/self/status", "r");
    if (!f) {
        struct rusage ru;
        return getrusage(RUSAGE_SELF, &ru) == 0 ? (uint64_t)ru.ru_maxrss * 1024ULL : 0ULL;
    }
    char line[256];
    uint64_t kb = 0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "VmRSS:", 6) == 0) {
            unsigned long long v = 0;
            if (sscanf(line + 6, "%llu", &v) == 1) kb = (uint64_t)v;
            break;
        }
    }
    fclose(f);
    return kb * 1024ULL;
}

const char* helix_mstate_name(helix_model_state_t st) {
    switch (st) {
        case HELIX_MSTATE_UNLOADED:  return "UNLOADED";
        case HELIX_MSTATE_LOADING:   return "LOADING";
        case HELIX_MSTATE_READY:     return "READY";
        case HELIX_MSTATE_BUSY:      return "BUSY";
        case HELIX_MSTATE_UNLOADING: return "UNLOADING";
        case HELIX_MSTATE_ERROR:     return "ERROR";
        default:                     return "UNKNOWN";
    }
}

static void* reaper_thread(void* arg) {
    helix_model_mgr_t* m = (helix_model_mgr_t*)arg;
    pthread_mutex_lock(&m->mu);
    while (!m->stopping) {
        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        ts.tv_sec += 1;
        pthread_cond_timedwait(&m->cv, &m->mu, &ts);
        if (m->stopping) break;
        if (m->state == HELIX_MSTATE_READY && m->active_requests == 0 && m->keep_alive_sec > 0) {
            int64_t now = (int64_t)time(NULL);
            if (now - m->last_used_at >= m->keep_alive_sec) {
                helix_model_t* old = m->model;
                m->state = HELIX_MSTATE_UNLOADING;
                m->model = NULL;
                pthread_mutex_unlock(&m->mu);
                if (old) helix_model_unload(old);
                pthread_mutex_lock(&m->mu);
                m->state = HELIX_MSTATE_UNLOADED;
                m->model_name[0] = '\0';
                m->model_path[0] = '\0';
                m->digest[0] = '\0';
                m->loaded_at = 0;
                m->last_used_at = 0;
                m->load_ms = 0;
                m->model_size_bytes = 0;
                pthread_cond_broadcast(&m->cv);
            }
        }
    }
    pthread_mutex_unlock(&m->mu);
    return NULL;
}

helix_status_t helix_mgr_create(const helix_mgr_cfg_t* cfg, helix_model_mgr_t** out,
                                char* err, size_t err_cap) {
    if (!cfg || !out) return HELIX_ERR_INVALID;
    *out = NULL;
    helix_model_mgr_t* m = (helix_model_mgr_t*)calloc(1, sizeof(*m));
    if (!m) return HELIX_ERR_NOMEM;
    m->cfg = *cfg;
    m->keep_alive_sec = cfg->keep_alive_sec;
    helix_cpu_detect(&m->caps);
    if (helix_runtime_create(&m->rt, err, err_cap) != HELIX_OK) {
        free(m);
        return HELIX_ERR_NOMEM;
    }
    pthread_mutex_init(&m->mu, NULL);
    pthread_cond_init(&m->cv, NULL);
    m->state = HELIX_MSTATE_UNLOADED;
    if (pthread_create(&m->reaper, NULL, reaper_thread, m) == 0) m->reaper_running = 1;
    *out = m;
    return HELIX_OK;
}

void helix_mgr_destroy(helix_model_mgr_t* m) {
    if (!m) return;
    pthread_mutex_lock(&m->mu);
    m->stopping = 1;
    pthread_cond_broadcast(&m->cv);
    pthread_mutex_unlock(&m->mu);
    if (m->reaper_running) pthread_join(m->reaper, NULL);
    if (m->model) helix_model_unload(m->model);
    if (m->rt) helix_runtime_destroy(m->rt);
    pthread_cond_destroy(&m->cv);
    pthread_mutex_destroy(&m->mu);
    free(m);
}

static helix_status_t resolve_target(helix_model_mgr_t* m,
                                     const char* model_name,
                                     const char* direct_path,
                                     char out_path[512],
                                     char out_name[128],
                                     char out_digest[80],
                                     uint64_t* out_size,
                                     char* err, size_t err_cap) {
    out_digest[0] = '\0';
    *out_size = 0;
    if (direct_path && direct_path[0]) {
        struct stat st;
        if (stat(direct_path, &st) != 0) {
            if (err && err_cap) snprintf(err, err_cap, "model file not found");
            return HELIX_ERR_IO;
        }
        snprintf(out_path, 512, "%s", direct_path);
        snprintf(out_name, 128, "%s", model_name && model_name[0] ? model_name : "local-model");
        *out_size = (uint64_t)st.st_size;
        return HELIX_OK;
    }
    if (!model_name || !model_name[0]) {
        if (err && err_cap) snprintf(err, err_cap, "model name is required");
        return HELIX_ERR_INVALID;
    }
    helix_manifest_t man;
    if (helix_registry_get(m->cfg.helix_home, model_name, &man) != HELIX_OK) {
        if (err && err_cap) snprintf(err, err_cap, "model '%s' not found in local registry", model_name);
        return HELIX_ERR_IO;
    }
    struct stat st;
    if (stat(man.blob_path, &st) != 0) {
        if (err && err_cap) snprintf(err, err_cap, "model blob missing for '%s'", model_name);
        return HELIX_ERR_IO;
    }
    snprintf(out_path, 512, "%s", man.blob_path);
    snprintf(out_name, 128, "%s", man.name);
    snprintf(out_digest, 80, "%s", man.digest);
    *out_size = man.size_bytes ? man.size_bytes : (uint64_t)st.st_size;
    return HELIX_OK;
}

static helix_status_t ensure_loaded_locked(helix_model_mgr_t* m,
                                           const char* model_name,
                                           const char* direct_path,
                                           int override_keep_alive,
                                           int* out_reused,
                                           char* err, size_t err_cap) {
    /* Wait while another thread is actively loading or unloading. */
    while (m->state == HELIX_MSTATE_LOADING || m->state == HELIX_MSTATE_UNLOADING) {
        pthread_cond_wait(&m->cv, &m->mu);
    }

    char path[512], name[128], digest[80];
    uint64_t fsize = 0;
    helix_status_t rs = resolve_target(m, model_name, direct_path, path, name, digest, &fsize, err, err_cap);
    if (rs != HELIX_OK) return rs;

    /* Fast path: exact same model already resident in memory! */
    if ((m->state == HELIX_MSTATE_READY || m->state == HELIX_MSTATE_BUSY) &&
        m->model && strcmp(m->model_name, name) == 0 && strcmp(m->model_path, path) == 0) {
        if (override_keep_alive >= 0) m->keep_alive_sec = override_keep_alive;
        m->last_used_at = (int64_t)time(NULL);
        m->total_reuses++;
        if (out_reused) *out_reused = 1;
        return HELIX_OK;
    }

    /* Switching models requires idle state so active requests are never disturbed. */
    if (m->active_requests > 0) {
        if (err && err_cap) snprintf(err, err_cap, "another model '%s' is currently busy", m->model_name);
        return HELIX_ERR_BUSY;
    }

    /* Enforce optional memory limit before allocating a new model. */
    if (m->cfg.memory_limit_mb > 0 && fsize > m->cfg.memory_limit_mb * 1024ULL * 1024ULL) {
        if (err && err_cap) {
            snprintf(err, err_cap, "model size (%llu MiB) exceeds memory_limit_mb (%llu MiB)",
                     (unsigned long long)(fsize / (1024ULL * 1024ULL)),
                     (unsigned long long)m->cfg.memory_limit_mb);
        }
        return HELIX_ERR_NOMEM;
    }

    helix_model_t* old = m->model;
    m->model = NULL;
    m->state = HELIX_MSTATE_LOADING;
    snprintf(m->model_name, sizeof(m->model_name), "%s", name);
    m->error_msg[0] = '\0';
    pthread_mutex_unlock(&m->mu);

    if (old) helix_model_unload(old);

    uint64_t t0 = mono_ms();
    helix_load_opts_t lo = {
        .ctx_size = m->cfg.ctx_size > 0 ? m->cfg.ctx_size : 2048,
        .n_threads = m->cfg.n_threads > 0 ? m->cfg.n_threads : 2,
        .batch_size = 32,
        .memory_limit_mb = m->cfg.memory_limit_mb,
        .disable_repack = m->cfg.disable_repack,
        .kv_type = m->cfg.kv_type,
        .attn_mode = m->cfg.attn_mode
    };
    helix_model_t* nm = NULL;
    char lerr[256] = {0};
    helix_status_t st = helix_model_load(m->rt, path, &lo, &nm, lerr, sizeof(lerr));
    uint64_t elapsed = mono_ms() - t0;

    pthread_mutex_lock(&m->mu);
    if (st != HELIX_OK || !nm) {
        m->state = HELIX_MSTATE_ERROR;
        m->model = NULL;
        m->model_name[0] = '\0';
        m->model_path[0] = '\0';
        snprintf(m->error_msg, sizeof(m->error_msg), "%s", lerr[0] ? lerr : helix_strerror(st));
        if (err && err_cap) snprintf(err, err_cap, "%s", m->error_msg);
        pthread_cond_broadcast(&m->cv);
        return st != HELIX_OK ? st : HELIX_ERR_IO;
    }

    m->model = nm;
    helix_model_info(nm, &m->info);
    snprintf(m->model_name, sizeof(m->model_name), "%s", name);
    snprintf(m->model_path, sizeof(m->model_path), "%s", path);
    snprintf(m->digest, sizeof(m->digest), "%s", digest);
    m->model_size_bytes = fsize;
    m->load_ms = elapsed;
    m->loaded_at = (int64_t)time(NULL);
    m->last_used_at = m->loaded_at;
    m->keep_alive_sec = override_keep_alive >= 0 ? override_keep_alive : m->cfg.keep_alive_sec;
    m->total_reuses = 0;
    m->state = HELIX_MSTATE_READY;
    if (out_reused) *out_reused = 0;
    pthread_cond_broadcast(&m->cv);
    return HELIX_OK;
}

helix_status_t helix_mgr_acquire(helix_model_mgr_t* m,
                                 const char* model_name,
                                 const char* direct_path,
                                 int override_keep_alive,
                                 helix_model_t** out_model,
                                 helix_model_info_t* out_info,
                                 int* out_reused,
                                 char* err, size_t err_cap) {
    if (!m || !out_model) return HELIX_ERR_INVALID;
    pthread_mutex_lock(&m->mu);
    helix_status_t st = ensure_loaded_locked(m, model_name, direct_path, override_keep_alive, out_reused, err, err_cap);
    if (st == HELIX_OK) {
        m->active_requests++;
        m->state = HELIX_MSTATE_BUSY;
        m->last_used_at = (int64_t)time(NULL);
        *out_model = m->model;
        if (out_info) *out_info = m->info;
    }
    pthread_mutex_unlock(&m->mu);
    return st;
}

void helix_mgr_release(helix_model_mgr_t* m) {
    if (!m) return;
    pthread_mutex_lock(&m->mu);
    if (m->active_requests > 0) m->active_requests--;
    m->last_used_at = (int64_t)time(NULL);
    if (m->active_requests == 0 && m->model) m->state = HELIX_MSTATE_READY;
    pthread_cond_broadcast(&m->cv);
    pthread_mutex_unlock(&m->mu);
}

helix_status_t helix_mgr_preload(helix_model_mgr_t* m,
                                 const char* model_name,
                                 const char* direct_path,
                                 char* err, size_t err_cap) {
    if (!m) return HELIX_ERR_INVALID;
    pthread_mutex_lock(&m->mu);
    int reused = 0;
    helix_status_t st = ensure_loaded_locked(m, model_name, direct_path, -1, &reused, err, err_cap);
    pthread_mutex_unlock(&m->mu);
    return st;
}

helix_status_t helix_mgr_unload(helix_model_mgr_t* m, const char* expected_name) {
    if (!m) return HELIX_ERR_INVALID;
    pthread_mutex_lock(&m->mu);
    while (m->state == HELIX_MSTATE_LOADING || m->state == HELIX_MSTATE_UNLOADING) {
        pthread_cond_wait(&m->cv, &m->mu);
    }
    if (!m->model || m->state == HELIX_MSTATE_UNLOADED) {
        pthread_mutex_unlock(&m->mu);
        return HELIX_OK;
    }
    if (expected_name && expected_name[0] && strcmp(m->model_name, expected_name) != 0) {
        pthread_mutex_unlock(&m->mu);
        return HELIX_ERR_IO;
    }
    if (m->active_requests > 0) {
        pthread_mutex_unlock(&m->mu);
        return HELIX_ERR_BUSY;
    }
    helix_model_t* old = m->model;
    m->model = NULL;
    m->state = HELIX_MSTATE_UNLOADING;
    pthread_mutex_unlock(&m->mu);

    helix_model_unload(old);

    pthread_mutex_lock(&m->mu);
    m->state = HELIX_MSTATE_UNLOADED;
    m->model_name[0] = '\0';
    m->model_path[0] = '\0';
    m->digest[0] = '\0';
    m->loaded_at = 0;
    m->last_used_at = 0;
    m->load_ms = 0;
    m->model_size_bytes = 0;
    m->error_msg[0] = '\0';
    pthread_cond_broadcast(&m->cv);
    pthread_mutex_unlock(&m->mu);
    return HELIX_OK;
}

int helix_mgr_is_in_use(helix_model_mgr_t* m, const char* model_name) {
    if (!m || !model_name || !model_name[0]) return 0;
    pthread_mutex_lock(&m->mu);
    int used = (m->state == HELIX_MSTATE_LOADING || m->state == HELIX_MSTATE_READY ||
                m->state == HELIX_MSTATE_BUSY || m->state == HELIX_MSTATE_UNLOADING) &&
               strcmp(m->model_name, model_name) == 0;
    pthread_mutex_unlock(&m->mu);
    return used;
}

void helix_mgr_snapshot(helix_model_mgr_t* m, helix_mgr_snapshot_t* out) {
    if (!m || !out) return;
    memset(out, 0, sizeof(*out));
    pthread_mutex_lock(&m->mu);
    out->state = m->state;
    snprintf(out->model_name, sizeof(out->model_name), "%s", m->model_name);
    snprintf(out->digest, sizeof(out->digest), "%s", m->digest);
    snprintf(out->arch, sizeof(out->arch), "%s", m->info.arch);
    snprintf(out->backend, sizeof(out->backend), "%s", helix_backend_name(m->caps.recommended_backend));
    out->ctx_size = m->model ? m->info.active_context_length : m->cfg.ctx_size;
    out->vocab_size = m->model ? m->info.vocab_size : 0;
    out->active_requests = m->active_requests;
    out->model_size_bytes = m->model_size_bytes;
    out->rss_bytes = current_rss_bytes();
    out->load_ms = m->load_ms;
    out->loaded_at = m->loaded_at;
    out->last_used_at = m->last_used_at;
    out->keep_alive_sec = m->keep_alive_sec;
    out->expires_at = (m->keep_alive_sec > 0 && m->last_used_at > 0) ? (m->last_used_at + m->keep_alive_sec) : 0;
    out->total_reuses = m->total_reuses;
    snprintf(out->error_msg, sizeof(out->error_msg), "%s", m->error_msg);
    pthread_mutex_unlock(&m->mu);
}

void helix_mgr_reap_idle(helix_model_mgr_t* m) {
    if (!m) return;
    pthread_mutex_lock(&m->mu);
    if (m->state == HELIX_MSTATE_READY && m->active_requests == 0 && m->keep_alive_sec > 0) {
        int64_t now = (int64_t)time(NULL);
        if (now - m->last_used_at >= m->keep_alive_sec) {
            helix_model_t* old = m->model;
            m->model = NULL;
            m->state = HELIX_MSTATE_UNLOADING;
            pthread_mutex_unlock(&m->mu);
            if (old) helix_model_unload(old);
            pthread_mutex_lock(&m->mu);
            m->state = HELIX_MSTATE_UNLOADED;
            m->model_name[0] = '\0';
            m->model_path[0] = '\0';
            m->digest[0] = '\0';
            m->loaded_at = 0;
            m->last_used_at = 0;
            m->load_ms = 0;
            m->model_size_bytes = 0;
            pthread_cond_broadcast(&m->cv);
        }
    }
    pthread_mutex_unlock(&m->mu);
}
