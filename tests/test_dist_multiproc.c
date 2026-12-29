#define _POSIX_C_SOURCE 200809L
#include "../src/dist/dist_runtime.h"

#include <assert.h>
#include <math.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static pid_t spawn_worker(const char* tok, uint16_t* out_port) {
    int pfd[2];
    assert(pipe(pfd) == 0);
    pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        close(pfd[0]);
        helix_rpc_worker_t* w = NULL;
        uint16_t port = 0;
        if (helix_rpc_worker_start(tok, 0, &port, &w) != HELIX_OK) _exit(2);
        assert(write(pfd[1], &port, sizeof(port)) == sizeof(port));
        close(pfd[1]);
        /* Stay alive until RPC shutdown or SIGKILL (timeout safety 10s). */
        struct timespec ts = { 0, 100000000L };
        for (int i = 0; i < 100 && helix_rpc_worker_reqs(w) < 8; i++) nanosleep(&ts, NULL);
        helix_rpc_worker_stop(w);
        _exit(0);
    }
    close(pfd[1]);
    assert(read(pfd[0], out_port, sizeof(*out_port)) == sizeof(*out_port));
    close(pfd[0]);
    return pid;
}

int main(void) {
    const char* tok0 = "helix-worker-0-secret";
    const char* tok1 = "helix-worker-1-secret";
    uint16_t port0 = 0, port1 = 0;
    pid_t p0 = spawn_worker(tok0, &port0);
    pid_t p1 = spawn_worker(tok1, &port1);
    assert(port0 > 0 && port1 > 0 && port0 != port1);

    /* Cross-worker auth isolation: worker 0 token must fail on worker 1! */
    assert(helix_rpc_ping("127.0.0.1", port0, tok0) == HELIX_OK);
    assert(helix_rpc_ping("127.0.0.1", port1, tok1) == HELIX_OK);
    assert(helix_rpc_ping("127.0.0.1", port1, tok0) == HELIX_ERR_INVALID);

    /* Real 2-stage pipeline execution: x -> Worker 0 (W0) -> h -> Worker 1 (W1) -> y */
    float W0[12] = {
        0.5f, -0.2f, 0.8f,
        0.1f,  0.9f, -0.3f,
       -0.4f,  0.6f, 0.7f,
        0.2f, -0.5f, 0.4f
    }; /* 4x3 */
    float W1[8] = {
        0.3f, -0.7f, 0.2f, 0.9f,
       -0.6f,  0.4f, 0.5f, -0.1f
    }; /* 2x4 */
    float x[3] = { 1.0f, -0.5f, 2.0f };
    float h[4] = {0}, y[2] = {0}, ref_h[4] = {0}, ref_y[2] = {0};

    assert(helix_rpc_matvec_f32("127.0.0.1", port0, tok0, W0, x, h, 4, 3) == HELIX_OK);
    assert(helix_rpc_matvec_f32("127.0.0.1", port1, tok1, W1, h, y, 2, 4) == HELIX_OK);

    for (int r = 0; r < 4; r++)
        for (int c = 0; c < 3; c++) ref_h[r] += W0[r * 3 + c] * x[c];
    for (int r = 0; r < 2; r++)
        for (int c = 0; c < 4; c++) ref_y[r] += W1[r * 4 + c] * ref_h[c];
    for (int i = 0; i < 2; i++) assert(fabsf(y[i] - ref_y[i]) < 1e-6f);

    /* Real worker crash/failure detection: SIGKILL worker 1, verify clean error! */
    kill(p1, SIGKILL);
    int st1 = 0;
    waitpid(p1, &st1, 0);
    assert(helix_rpc_ping("127.0.0.1", port1, tok1) == HELIX_ERR_IO);

    /* Graceful shutdown of worker 0 */
    assert(helix_rpc_shutdown("127.0.0.1", port0, tok0) == HELIX_OK);
    int st0 = 0;
    waitpid(p0, &st0, 0);

    printf("[PASS] dist_multiproc (2 OS worker processes, pipeline parity <1e-6, auth isolation, SIGKILL detection; NOT multi-machine HW validated)\n");
    return 0;
}
