/*
 * Copyright 2026 Tbench Inc.
 * SPDX-License-Identifier: LicenseRef-Apache-2.0-NC
 */
/* Tbench Zero Live Multi-Vendor / Multi-GPU Collective Runtime (Pure C11, Apache-2.0)
 *
 * Vendor-neutral TCP collective communication across heterogeneous workers
 * (NVIDIA CUDA, AMD ROCm, Apple Metal, Vulkan, CPU) without NVLink-only lock-in:
 *   - Capacity-weighted All-Reduce Average (`ZERO_COLL_ALLREDUCE_AVG`)
 *   - All-Reduce Sum (`ZERO_COLL_ALLREDUCE_SUM`)
 *   - Root Broadcast (`ZERO_COLL_BROADCAST`)
 *   - Barrier Synchronization (`ZERO_COLL_BARRIER`)
 *   - DiLoCo Outer Nesterov Momentum Step (`zero_dist_diloco_outer_step`)
 */
#ifndef ZERO_DIST_H
#define ZERO_DIST_H

#include "zero_tensor.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    ZERO_COLL_ALLREDUCE_AVG = 1,
    ZERO_COLL_ALLREDUCE_SUM = 2,
    ZERO_COLL_BROADCAST     = 3,
    ZERO_COLL_BARRIER       = 4
} zero_coll_op_t;

typedef enum {
    ZERO_TRANSPORT_AUTO = 0,
    ZERO_TRANSPORT_TCP  = 1,
    ZERO_TRANSPORT_NCCL = 2,
    ZERO_TRANSPORT_RCCL = 3
} zero_dist_transport_t;

/* Probe runtime availability of libnccl.so / librccl.so via dlopen (no link-time dep).
 * Falls back cleanly to ZERO_TRANSPORT_TCP when GPU collective libraries are absent. */
zero_dist_transport_t zero_dist_probe_transport(zero_dist_transport_t requested);
const char *zero_dist_transport_name(zero_dist_transport_t transport);

typedef struct zero_dist_server zero_dist_server_t;

/* Start a multi-threaded TCP collective coordinator for `world_size` workers.
 * Pass `port = 0` to bind an ephemeral OS port (retrieve via `zero_dist_server_port`). */
zero_dist_server_t *zero_dist_server_start(uint32_t world_size, int64_t port);
int64_t zero_dist_server_port(const zero_dist_server_t *srv);
void zero_dist_server_stop(zero_dist_server_t *srv);

/* Worker-side collective operations (in-place on 16-byte aligned zero_tensor_t) */
int32_t zero_dist_allreduce(
    const char *host,
    int64_t port,
    float weight,
    zero_coll_op_t op,
    zero_tensor_t *tensor
);

int32_t zero_dist_broadcast(
    const char *host,
    int64_t port,
    bool is_root,
    zero_tensor_t *tensor
);

int32_t zero_dist_barrier(const char *host, int64_t port);

/* DiLoCo Outer Nesterov Optimizer Step in native C11:
 *   v <- beta * v + avg_delta
 *   master <- master - outer_lr * (beta * v + avg_delta)
 */
int32_t zero_dist_diloco_outer_step(
    zero_tensor_t *master_params,
    const zero_tensor_t *avg_delta,
    zero_tensor_t *momentum_buf,
    float outer_lr,
    float nesterov_beta
);

#ifdef __cplusplus
}
#endif
#endif /* ZERO_DIST_H */
