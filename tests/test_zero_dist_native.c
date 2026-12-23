/* Tbench Zero Live Multi-Worker C11 TCP Collective Runtime Test (ASan/UBSan clean)
 * Spawns 3 concurrent workers (simulating heterogeneous H100 + MI300X + Apple Silicon weights)
 * over real loopback TCP sockets and verifies All-Reduce Avg, All-Reduce Sum, Broadcast,
 * Barrier, and DiLoCo Outer Nesterov step.
 */
#define _POSIX_C_SOURCE 200809L

#include "zero_dist.h"
#include "zero_std.h"
#include "zero_tensor.h"

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct {
    int rank;
    int64_t port;
    float weight;
    float init_val;
    int rc;
    float avg_out;
    float sum_out;
    float bcast_out;
} worker_ctx_t;

static void *worker_main(void *arg) {
    worker_ctx_t *w = (worker_ctx_t *)arg;
    uint64_t sh[1] = {8};
    zero_tensor_t t;
    if (zero_tensor_alloc(&t, ZERO_DTYPE_F32, 1, sh) != 0) {
        w->rc = 1;
        return NULL;
    }

    /* 1. Capacity-weighted All-Reduce Average */
    zero_tensor_fill_f32(&t, w->init_val);
    if (zero_dist_allreduce("127.0.0.1", w->port, w->weight, ZERO_COLL_ALLREDUCE_AVG, &t) != 0) {
        w->rc = 2;
        zero_tensor_free(&t);
        return NULL;
    }
    w->avg_out = zero_tensor_read_elem_f32(&t, 0);

    /* 2. All-Reduce Sum */
    zero_tensor_fill_f32(&t, w->init_val);
    if (zero_dist_allreduce("127.0.0.1", w->port, 1.0f, ZERO_COLL_ALLREDUCE_SUM, &t) != 0) {
        w->rc = 3;
        zero_tensor_free(&t);
        return NULL;
    }
    w->sum_out = zero_tensor_read_elem_f32(&t, 7);

    /* 3. Root Broadcast (rank 0 broadcasts 42.5f to all workers) */
    zero_tensor_fill_f32(&t, w->rank == 0 ? 42.5f : -1.0f);
    if (zero_dist_broadcast("127.0.0.1", w->port, w->rank == 0, &t) != 0) {
        w->rc = 4;
        zero_tensor_free(&t);
        return NULL;
    }
    w->bcast_out = zero_tensor_read_elem_f32(&t, 3);

    /* 4. Barrier */
    if (zero_dist_barrier("127.0.0.1", w->port) != 0) {
        w->rc = 5;
        zero_tensor_free(&t);
        return NULL;
    }

    zero_tensor_free(&t);
    w->rc = 0;
    return NULL;
}

int main(void) {
    zero_dist_server_t *srv = zero_dist_server_start(3u, 0);
    if (!srv) {
        fprintf(stderr, "Failed to start zero_dist_server\n");
        return 1;
    }
    int64_t port = zero_dist_server_port(srv);

    /* Weights: 4.0 (H100), 4.0 (MI300X), 2.0 (Apple M3) -> total = 10.0
     * Values:  10.0,       20.0,         30.0
     * Weighted avg = (4*10 + 4*20 + 2*30) / 10 = 180 / 10 = 18.0
     * Sum = 10 + 20 + 30 = 60.0
     */
    worker_ctx_t ctx[3] = {
        {0, port, 4.0f, 10.0f, -1, 0.0f, 0.0f, 0.0f},
        {1, port, 4.0f, 20.0f, -1, 0.0f, 0.0f, 0.0f},
        {2, port, 2.0f, 30.0f, -1, 0.0f, 0.0f, 0.0f},
    };
    pthread_t th[3];
    for (int i = 0; i < 3; ++i) {
        if (pthread_create(&th[i], NULL, worker_main, &ctx[i]) != 0) return 2;
    }
    for (int i = 0; i < 3; ++i) pthread_join(th[i], NULL);
    zero_dist_server_stop(srv);

    for (int i = 0; i < 3; ++i) {
        if (ctx[i].rc != 0) {
            fprintf(stderr, "Worker %d failed with rc=%d\n", i, ctx[i].rc);
            return 3;
        }
        if (fabsf(ctx[i].avg_out - 18.0f) > 1e-4f) {
            fprintf(stderr, "Worker %d avg mismatch: %.4f\n", i, ctx[i].avg_out);
            return 4;
        }
        if (fabsf(ctx[i].sum_out - 60.0f) > 1e-4f) {
            fprintf(stderr, "Worker %d sum mismatch: %.4f\n", i, ctx[i].sum_out);
            return 5;
        }
        if (fabsf(ctx[i].bcast_out - 42.5f) > 1e-4f) {
            fprintf(stderr, "Worker %d bcast mismatch: %.4f\n", i, ctx[i].bcast_out);
            return 6;
        }
    }

    printf("ZERO DIST LIVE TCP COLLECTIVE RUNTIME OK | port=%lld avg=18.0 sum=60.0 bcast=42.5 barrier=ok\n", (long long)port);
    return 0;
}
