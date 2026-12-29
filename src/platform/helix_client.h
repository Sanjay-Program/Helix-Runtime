#ifndef HELIX_CLIENT_H
#define HELIX_CLIENT_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Simple synchronous HTTP/1.1 client for local daemon communication. */
typedef struct {
    int status_code;
    char* body;
    size_t body_len;
} helix_http_resp_t;

void helix_http_resp_free(helix_http_resp_t* r);

int helix_http_request(const char* host, int port,
                       const char* method, const char* path,
                       const char* api_key,
                       const char* json_body,
                       int timeout_sec,
                       helix_http_resp_t* out);

/* Streaming POST (SSE): invokes cb(chunk, chunk_len, user) for each data payload. */
typedef int (*helix_sse_cb)(const char* data, size_t len, void* user);
int helix_http_post_sse(const char* host, int port,
                        const char* path, const char* api_key,
                        const char* json_body, int timeout_sec,
                        helix_sse_cb cb, void* user,
                        int* out_status);

/* Quick daemon health check (returns 1 if GET /health returns 200). */
int helix_daemon_ping(const char* host, int port);

#ifdef __cplusplus
}
#endif

#endif /* HELIX_CLIENT_H */
