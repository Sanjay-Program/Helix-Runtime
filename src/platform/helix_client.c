#define _POSIX_C_SOURCE 200809L
#include "helix_client.h"

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

void helix_http_resp_free(helix_http_resp_t* r) {
    if (!r) return;
    free(r->body);
    r->body = NULL;
    r->body_len = 0;
    r->status_code = 0;
}

static int connect_tcp(const char* host, int port, int timeout_sec) {
    char port_s[16];
    snprintf(port_s, sizeof(port_s), "%d", port);
    struct addrinfo hints, *res = NULL;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    const char* target = (!host || !host[0] || strcmp(host, "0.0.0.0") == 0) ? "127.0.0.1" : host;
    if (getaddrinfo(target, port_s, &hints, &res) != 0) return -1;
    int fd = -1;
    for (struct addrinfo* p = res; p; p = p->ai_next) {
        fd = socket(p->ai_family, p->ai_socktype, p->ai_protocol);
        if (fd < 0) continue;
        struct timeval tv = { .tv_sec = timeout_sec > 0 ? timeout_sec : 60, .tv_usec = 0 };
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
        if (connect(fd, p->ai_addr, p->ai_addrlen) == 0) break;
        close(fd);
        fd = -1;
    }
    freeaddrinfo(res);
    return fd;
}

static int send_all(int fd, const char* buf, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(fd, buf + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) return -1;
        sent += (size_t)n;
    }
    return 0;
}

static int parse_status(const char* hdr) {
    int code = 0;
    sscanf(hdr, "HTTP/%*d.%*d %d", &code);
    return code;
}

int helix_http_request(const char* host, int port,
                       const char* method, const char* path,
                       const char* api_key,
                       const char* json_body,
                       int timeout_sec,
                       helix_http_resp_t* out) {
    memset(out, 0, sizeof(*out));
    int fd = connect_tcp(host, port, timeout_sec);
    if (fd < 0) return -1;

    size_t blen = json_body ? strlen(json_body) : 0;
    char hdr[1024];
    int hl;
    if (api_key && api_key[0]) {
        hl = snprintf(hdr, sizeof(hdr),
            "%s %s HTTP/1.1\r\nHost: %s:%d\r\nAuthorization: Bearer %s\r\n"
            "Content-Type: application/json\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n",
            method, path, host ? host : "127.0.0.1", port, api_key, blen);
    } else {
        hl = snprintf(hdr, sizeof(hdr),
            "%s %s HTTP/1.1\r\nHost: %s:%d\r\n"
            "Content-Type: application/json\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n",
            method, path, host ? host : "127.0.0.1", port, blen);
    }
    if (hl <= 0 || send_all(fd, hdr, (size_t)hl) != 0 || (blen && send_all(fd, json_body, blen) != 0)) {
        close(fd);
        return -1;
    }

    size_t cap = 65536, got = 0;
    char* buf = (char*)malloc(cap + 1);
    if (!buf) { close(fd); return -1; }
    for (;;) {
        if (got == cap) {
            cap *= 2;
            char* nb = (char*)realloc(buf, cap + 1);
            if (!nb) { free(buf); close(fd); return -1; }
            buf = nb;
        }
        ssize_t n = recv(fd, buf + got, cap - got, 0);
        if (n <= 0) break;
        got += (size_t)n;
    }
    close(fd);
    buf[got] = '\0';

    char* sep = strstr(buf, "\r\n\r\n");
    if (!sep) { free(buf); return -1; }
    out->status_code = parse_status(buf);
    const char* body = sep + 4;
    size_t len = got - (size_t)(body - buf);
    out->body = (char*)malloc(len + 1);
    if (!out->body) { free(buf); return -1; }
    memcpy(out->body, body, len);
    out->body[len] = '\0';
    out->body_len = len;
    free(buf);
    return 0;
}

int helix_http_post_sse(const char* host, int port,
                        const char* path, const char* api_key,
                        const char* json_body, int timeout_sec,
                        helix_sse_cb cb, void* user,
                        int* out_status) {
    if (out_status) *out_status = 0;
    int fd = connect_tcp(host, port, timeout_sec);
    if (fd < 0) return -1;

    size_t blen = json_body ? strlen(json_body) : 0;
    char hdr[1024];
    int hl;
    if (api_key && api_key[0]) {
        hl = snprintf(hdr, sizeof(hdr),
            "POST %s HTTP/1.1\r\nHost: %s:%d\r\nAuthorization: Bearer %s\r\n"
            "Accept: text/event-stream\r\nContent-Type: application/json\r\n"
            "Content-Length: %zu\r\nConnection: close\r\n\r\n",
            path, host ? host : "127.0.0.1", port, api_key, blen);
    } else {
        hl = snprintf(hdr, sizeof(hdr),
            "POST %s HTTP/1.1\r\nHost: %s:%d\r\n"
            "Accept: text/event-stream\r\nContent-Type: application/json\r\n"
            "Content-Length: %zu\r\nConnection: close\r\n\r\n",
            path, host ? host : "127.0.0.1", port, blen);
    }
    if (hl <= 0 || send_all(fd, hdr, (size_t)hl) != 0 || (blen && send_all(fd, json_body, blen) != 0)) {
        close(fd);
        return -1;
    }

    char buf[8192];
    size_t len = 0;
    int hdr_done = 0;
    int status = 0;
    int stop = 0;
    while (!stop) {
        ssize_t n = recv(fd, buf + len, sizeof(buf) - 1 - len, 0);
        if (n <= 0) break;
        len += (size_t)n;
        buf[len] = '\0';

        if (!hdr_done) {
            char* sep = strstr(buf, "\r\n\r\n");
            if (!sep) continue;
            status = parse_status(buf);
            if (out_status) *out_status = status;
            hdr_done = 1;
            size_t consume = (size_t)(sep + 4 - buf);
            memmove(buf, buf + consume, len - consume + 1);
            len -= consume;
            if (status != 200) {
                if (cb && len > 0) cb(buf, len, user);
                break;
            }
        }

        char* line = buf;
        char* nl;
        while ((nl = strchr(line, '\n')) != NULL) {
            *nl = '\0';
            size_t ll = (size_t)(nl - line);
            if (ll > 0 && line[ll - 1] == '\r') line[--ll] = '\0';
            if (strncmp(line, "data: ", 6) == 0) {
                const char* payload = line + 6;
                if (strcmp(payload, "[DONE]") == 0) { stop = 1; break; }
                if (cb && cb(payload, strlen(payload), user) != 0) { stop = 1; break; }
            }
            line = nl + 1;
        }
        size_t rem = len - (size_t)(line - buf);
        if (rem > 0 && line != buf) memmove(buf, line, rem);
        len = rem;
        buf[len] = '\0';
    }
    close(fd);
    return hdr_done ? 0 : -1;
}

int helix_daemon_ping(const char* host, int port) {
    helix_http_resp_t r;
    if (helix_http_request(host, port, "GET", "/health", NULL, NULL, 2, &r) != 0) return 0;
    int ok = (r.status_code == 200);
    helix_http_resp_free(&r);
    return ok;
}
