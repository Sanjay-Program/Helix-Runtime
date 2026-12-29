#define _POSIX_C_SOURCE 200809L
#include "../src/platform/helix_model_mgr.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        return 1; \
    } \
} while (0)

int main(void) {
    char tmp[] = "/tmp/helix42_mgr_XXXXXX";
    CHECK(mkdtemp(tmp) != NULL);
    char home[512], err[256] = {0};
    setenv("HELIX_HOME", tmp, 1);
    CHECK(helix_home_init(home, err, sizeof(err)) == HELIX_OK);

    helix_mgr_cfg_t cfg = {
        .ctx_size = 512,
        .n_threads = 2,
        .keep_alive_sec = 60,
        .memory_limit_mb = 128,
        .kv_type = HELIX_KV_F16,
        .attn_mode = HELIX_ATTN_ONLINE
    };
    snprintf(cfg.helix_home, sizeof(cfg.helix_home), "%s", home);

    helix_model_mgr_t* mgr = NULL;
    CHECK(helix_mgr_create(&cfg, &mgr, err, sizeof(err)) == HELIX_OK);

    /* Initial state: UNLOADED */
    helix_mgr_snapshot_t snap;
    helix_mgr_snapshot(mgr, &snap);
    CHECK(snap.state == HELIX_MSTATE_UNLOADED);
    CHECK(strcmp(helix_mstate_name(snap.state), "UNLOADED") == 0);
    CHECK(helix_mgr_is_in_use(mgr, "qwen3:0.6b") == 0);

    /* Missing model returns IO error cleanly without crashing */
    helix_model_t* model = NULL;
    int reused = 0;
    CHECK(helix_mgr_acquire(mgr, "missing:0.1b", NULL, -1, &model, NULL, &reused, err, sizeof(err)) == HELIX_ERR_IO);
    CHECK(model == NULL);

    /* Corrupt direct file transitions to ERROR cleanly */
    char bad[600];
    snprintf(bad, sizeof(bad), "%s/corrupt.gguf", home);
    FILE* f = fopen(bad, "wb");
    CHECK(f != NULL);
    fwrite("BADGGUF", 1, 7, f);
    fclose(f);
    CHECK(helix_mgr_preload(mgr, "corrupt", bad, err, sizeof(err)) == HELIX_ERR_CORRUPT);
    helix_mgr_snapshot(mgr, &snap);
    CHECK(snap.state == HELIX_MSTATE_ERROR);
    CHECK(snap.error_msg[0] != '\0');

    /* Unload when empty is a clean no-op */
    CHECK(helix_mgr_unload(mgr, NULL) == HELIX_OK);

    helix_mgr_destroy(mgr);
    char cmd[640];
    snprintf(cmd, sizeof(cmd), "rm -rf '%s'", tmp);
    int r = system(cmd);
    (void)r;

    printf("test_model_mgr PASS (state_machine, missing_model, corrupt_error, clean_destroy)\n");
    return 0;
}
