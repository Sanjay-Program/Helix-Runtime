#define _POSIX_C_SOURCE 200809L
#include "../src/platform/helix_registry.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        return 1; \
    } \
} while (0)

int main(void) {
    /* 1. FIPS 180-4 SHA-256 test vectors */
    char hex[65];
    helix_sha256_bytes("", 0, hex);
    CHECK(strcmp(hex, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855") == 0);
    helix_sha256_bytes("abc", 3, hex);
    CHECK(strcmp(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == 0);

    /* 2. Safe model name validation */
    CHECK(helix_model_name_valid("qwen3:0.6b") == 1);
    CHECK(helix_model_name_valid("my-local_model.v1") == 1);
    CHECK(helix_model_name_valid("../escape") == 0);
    CHECK(helix_model_name_valid("bad/name") == 0);
    CHECK(helix_model_name_valid("-flag") == 0);
    CHECK(helix_model_name_valid("") == 0);
    CHECK(helix_model_name_valid("bad;rm -rf") == 0);

    /* 3. Temp HELIX_HOME initialization */
    char tmp[] = "/tmp/helix42_reg_XXXXXX";
    CHECK(mkdtemp(tmp) != NULL);
    CHECK(setenv("HELIX_HOME", tmp, 1) == 0);
    char home[512], err[256] = {0};
    CHECK(helix_home_init(home, err, sizeof(err)) == HELIX_OK);
    CHECK(strcmp(home, tmp) == 0);

    /* 4. Config defaults, set, save, reload, validation */
    helix_config_t cfg;
    helix_config_load(home, &cfg);
    CHECK(cfg.port == HELIX_DEFAULT_PORT);
    CHECK(helix_config_set_kv(&cfg, "port", "19999", err, sizeof(err)) == HELIX_OK);
    CHECK(helix_config_set_kv(&cfg, "threads", "3", err, sizeof(err)) == HELIX_OK);
    CHECK(helix_config_set_kv(&cfg, "port", "99999", err, sizeof(err)) != HELIX_OK);
    CHECK(helix_config_set_kv(&cfg, "bogus", "1", err, sizeof(err)) != HELIX_OK);
    CHECK(helix_config_save(home, &cfg) == HELIX_OK);
    helix_config_t cfg2;
    helix_config_load(home, &cfg2);
    CHECK(cfg2.port == 19999 && cfg2.threads == 3);

    /* 5. GGUF validation rejects garbage files */
    char bad[600];
    snprintf(bad, sizeof(bad), "%s/bad.gguf", home);
    FILE* f = fopen(bad, "wb");
    CHECK(f != NULL);
    fwrite("NOT_A_GGUF_FILE", 1, 15, f);
    fclose(f);
    helix_manifest_t m;
    CHECK(helix_registry_create(home, "bad:model", bad, "test", 0, &m, err, sizeof(err)) == HELIX_ERR_CORRUPT);

    /* 6. Catalog only lists verified models & rejects unknown names cleanly */
    CHECK(helix_catalog_find("qwen3:0.6b") != NULL);
    CHECK(helix_catalog_find("qwen3:1.7b") != NULL);
    CHECK(helix_catalog_find("qwen3:4b") != NULL);
    CHECK(helix_catalog_find("nonexistent:99b") == NULL);
    CHECK(helix_registry_pull(home, "nonexistent:99b", NULL, NULL, &m, err, sizeof(err)) == HELIX_ERR_UNSUPPORTED);
    CHECK(helix_registry_pull(home, "evil:url", "file:///etc/passwd", NULL, &m, err, sizeof(err)) == HELIX_ERR_INVALID);

    /* Cleanup temp directory */
    char cmd[640];
    snprintf(cmd, sizeof(cmd), "rm -rf '%s'", tmp);
    int r = system(cmd);
    (void)r;

    printf("test_registry PASS (sha256, names, config, gguf_reject, catalog_guards)\n");
    return 0;
}
