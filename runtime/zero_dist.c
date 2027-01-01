/*
 * Copyright 2026 Tbench Inc.
 * SPDX-License-Identifier: LicenseRef-Apache-2.0-NC
 */
/* Tbench Zero Live Multi-Vendor Collective Runtime Implementation (Pure C11, Apache-2.0) */
#define _POSIX_C_SOURCE 200809L

#include "zero_dist.h"
#include "zero_std.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <winsock2.h>
typedef CRITICAL_SECTION z_mutex_t;
typedef CONDITION_VARIABLE z_cond_t;
typedef HANDLE z_thread_t;
static void z_mutex_init(z_mutex_t *m) { InitializeCriticalSection(m); }
static void z_mutex_lock(z_mutex_t *m) { EnterCriticalSection(m); }
static void z_mutex_unlock(z_mutex_t *m) { LeaveCriticalSection(m); }
static void z_mutex_destroy(z_mutex_t *m) { DeleteCriticalSection(m); }
static void z_cond_init(z_cond_t *c) { InitializeConditionVariable(c); }
static void z_cond_wait(z_cond_t *c, z_mutex_t *m) { SleepConditionVariableCS(c, m, 200); }
static void z_cond_broadcast(z_cond_t *c) { WakeAllConditionVariable(c); }
static void z_cond_destroy(z_cond_t *c) { (void)c; }
#else
#include <dlfcn.h>
#include <pthread.h>
#include <sys/select.h>
#include <sys/time.h>
#include <unistd.h>
typedef pthread_mutex_t z_mutex_t;
typedef pthread_cond_t z_cond_t;
typedef pthread_t z_thread_t;
static void z_mutex_init(z_mutex_t *m) { pthread_mutex_init(m, NULL); }
static void z_mutex_lock(z_mutex_t *m) { pthread_mutex_lock(m); }
static void z_mutex_unlock(z_mutex_t *m) { pthread_mutex_unlock(m); }
static void z_mutex_destroy(z_mutex_t *m) { pthread_mutex_destroy(m); }
static void z_cond_init(z_cond_t *c) { pthread_cond_init(c, NULL); }
static void z_cond_wait(z_cond_t *c, z_mutex_t *m) { pthread_cond_wait(c, m); }
static void z_cond_broadcast(z_cond_t *c) { pthread_cond_broadcast(c); }
static void z_cond_destroy(z_cond_t *c) { pthread_cond_destroy(c); }
#endif

typedef struct {
    uint32_t op;
    uint32_t flags;
    float weight;
    uint32_t reserved;
    uint64_t count;
} zero_coll_hdr_t;

typedef struct {
    float weight;
    uint32_t flags;
    uint64_t count;
    float *vals;
} zero_arrival_t;

struct zero_dist_server {
    int64_t listen_fd;
    int64_t port;
    uint32_t world_size;
    volatile bool stop;
    z_mutex_t mu;
    z_cond_t cv;
    uint64_t round;
    uint32_t arrived_cnt;
    zero_arrival_t *arrivals;
    uint64_t result_count;
    float *result_vals;
    z_thread_t accept_thread;
    bool accept_started;
};

typedef struct {
    zero_dist_server_t *srv;
    int64_t client_fd;
} zero_client_arg_t;

static void handle_collective_client(zero_dist_server_t *srv, int64_t cfd) {
    zero_coll_hdr_t hdr;
    if (zero_tcp_recv_exact(cfd, &hdr, sizeof(hdr)) != (int64_t)sizeof(hdr)) {
        zero_tcp_close(cfd);
        return;
    }
    if (hdr.count > 64ULL * 1024ULL * 1024ULL) {
        zero_tcp_close(cfd);
        return;
    }
    size_t nbytes = (size_t)hdr.count * sizeof(float);
    float *vals = NULL;
    if (nbytes > 0) {
        vals = (float *)malloc(nbytes);
        if (!vals) {
            zero_tcp_close(cfd);
            return;
        }
        if (zero_tcp_recv_exact(cfd, vals, nbytes) != (int64_t)nbytes) {
            free(vals);
            zero_tcp_close(cfd);
            return;
        }
    }

    float *reply_copy = NULL;
    uint64_t reply_count = 0;

    z_mutex_lock(&srv->mu);
    uint64_t my_round = srv->round;
    if (srv->arrived_cnt < srv->world_size) {
        zero_arrival_t *slot = &srv->arrivals[srv->arrived_cnt++];
        slot->weight = hdr.weight;
        slot->flags = hdr.flags;
        slot->count = hdr.count;
        slot->vals = vals;
        vals = NULL;
    } else {
        free(vals);
        vals = NULL;
    }

    if (srv->arrived_cnt == srv->world_size) {
        uint64_t cnt = hdr.count;
        free(srv->result_vals);
        srv->result_vals = NULL;
        srv->result_count = cnt;

        if (cnt > 0) {
            srv->result_vals = (float *)calloc((size_t)cnt, sizeof(float));
            if (srv->result_vals) {
                if (hdr.op == (uint32_t)ZERO_COLL_BROADCAST) {
                    const float *src = srv->arrivals[0].vals;
                    for (uint32_t i = 0; i < srv->world_size; ++i) {
                        if ((srv->arrivals[i].flags & 1u) != 0u && srv->arrivals[i].vals) {
                            src = srv->arrivals[i].vals;
                            break;
                        }
                    }
                    if (src) memcpy(srv->result_vals, src, (size_t)cnt * sizeof(float));
                } else if (hdr.op == (uint32_t)ZERO_COLL_ALLREDUCE_SUM) {
                    for (uint32_t i = 0; i < srv->world_size; ++i) {
                        if (!srv->arrivals[i].vals || srv->arrivals[i].count != cnt) continue;
                        for (uint64_t j = 0; j < cnt; ++j) {
                            srv->result_vals[j] += srv->arrivals[i].vals[j];
                        }
                    }
                } else {
                    /* Weighted All-Reduce Average */
                    double total_w = 0.0;
                    for (uint32_t i = 0; i < srv->world_size; ++i) {
                        if (srv->arrivals[i].weight > 0.0f) total_w += (double)srv->arrivals[i].weight;
                    }
                    bool use_uniform = (total_w <= 0.0);
                    if (use_uniform) total_w = (double)srv->world_size;
                    for (uint32_t i = 0; i < srv->world_size; ++i) {
                        if (!srv->arrivals[i].vals || srv->arrivals[i].count != cnt) continue;
                        double w = use_uniform ? 1.0 : (double)srv->arrivals[i].weight;
                        double scale = w / total_w;
                        for (uint64_t j = 0; j < cnt; ++j) {
                            srv->result_vals[j] += (float)((double)srv->arrivals[i].vals[j] * scale);
                        }
                    }
                }
            }
        }
        for (uint32_t i = 0; i < srv->world_size; ++i) {
            free(srv->arrivals[i].vals);
            srv->arrivals[i].vals = NULL;
        }
        srv->arrived_cnt = 0;
        srv->round++;
        z_cond_broadcast(&srv->cv);
    } else {
        while (srv->round == my_round && !srv->stop) {
            z_cond_wait(&srv->cv, &srv->mu);
        }
    }

    reply_count = srv->result_count;
    if (reply_count > 0 && srv->result_vals) {
        reply_copy = (float *)malloc((size_t)reply_count * sizeof(float));
        if (reply_copy) memcpy(reply_copy, srv->result_vals, (size_t)reply_count * sizeof(float));
    }
    z_mutex_unlock(&srv->mu);

    uint64_t out_cnt = reply_copy ? reply_count : 0ULL;
    (void)zero_tcp_send_all(cfd, &out_cnt, sizeof(out_cnt));
    if (out_cnt > 0 && reply_copy) {
        (void)zero_tcp_send_all(cfd, reply_copy, (size_t)out_cnt * sizeof(float));
    }
    free(reply_copy);
    zero_tcp_close(cfd);
}

#if defined(_WIN32)
static DWORD WINAPI client_thread_fn(LPVOID arg) {
    zero_client_arg_t *ca = (zero_client_arg_t *)arg;
    handle_collective_client(ca->srv, ca->client_fd);
    free(ca);
    return 0;
}

static DWORD WINAPI accept_thread_fn(LPVOID arg) {
    zero_dist_server_t *srv = (zero_dist_server_t *)arg;
    while (!srv->stop) {
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET((SOCKET)srv->listen_fd, &rfds);
        struct timeval tv = {0, 100000};
        int ready = select(0, &rfds, NULL, NULL, &tv);
        if (ready <= 0) continue;
        int64_t cfd = zero_tcp_accept(srv->listen_fd);
        if (cfd < 0) continue;
        zero_client_arg_t *ca = (zero_client_arg_t *)malloc(sizeof(*ca));
        if (!ca) { zero_tcp_close(cfd); continue; }
        ca->srv = srv;
        ca->client_fd = cfd;
        HANDLE th = CreateThread(NULL, 0, client_thread_fn, ca, 0, NULL);
        if (th) CloseHandle(th);
        else { zero_tcp_close(cfd); free(ca); }
    }
    return 0;
}
#else
static void *client_thread_fn(void *arg) {
    zero_client_arg_t *ca = (zero_client_arg_t *)arg;
    handle_collective_client(ca->srv, ca->client_fd);
    free(ca);
    return NULL;
}

static void *accept_thread_fn(void *arg) {
    zero_dist_server_t *srv = (zero_dist_server_t *)arg;
    while (!srv->stop) {
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET((int)srv->listen_fd, &rfds);
        struct timeval tv;
        tv.tv_sec = 0;
        tv.tv_usec = 100000;
        int ready = select((int)srv->listen_fd + 1, &rfds, NULL, NULL, &tv);
        if (ready <= 0) continue;
        int64_t cfd = zero_tcp_accept(srv->listen_fd);
        if (cfd < 0) continue;
        zero_client_arg_t *ca = (zero_client_arg_t *)malloc(sizeof(*ca));
        if (!ca) { zero_tcp_close(cfd); continue; }
        ca->srv = srv;
        ca->client_fd = cfd;
        pthread_t th;
        if (pthread_create(&th, NULL, client_thread_fn, ca) == 0) {
            pthread_detach(th);
        } else {
            zero_tcp_close(cfd);
            free(ca);
        }
    }
    return NULL;
}
#endif

zero_dist_server_t *zero_dist_server_start(uint32_t world_size, int64_t port) {
    if (world_size == 0u) return NULL;
    int64_t fd = zero_tcp_listen(port);
    if (fd < 0) return NULL;
    int64_t bound_port = zero_tcp_local_port(fd);
    if (bound_port <= 0) {
        zero_tcp_close(fd);
        return NULL;
    }

    zero_dist_server_t *srv = (zero_dist_server_t *)calloc(1, sizeof(*srv));
    if (!srv) {
        zero_tcp_close(fd);
        return NULL;
    }
    srv->listen_fd = fd;
    srv->port = bound_port;
    srv->world_size = world_size;
    srv->arrivals = (zero_arrival_t *)calloc(world_size, sizeof(zero_arrival_t));
    if (!srv->arrivals) {
        zero_tcp_close(fd);
        free(srv);
        return NULL;
    }
    z_mutex_init(&srv->mu);
    z_cond_init(&srv->cv);

#if defined(_WIN32)
    srv->accept_thread = CreateThread(NULL, 0, accept_thread_fn, srv, 0, NULL);
    srv->accept_started = (srv->accept_thread != NULL);
#else
    srv->accept_started = (pthread_create(&srv->accept_thread, NULL, accept_thread_fn, srv) == 0);
#endif
    if (!srv->accept_started) {
        zero_dist_server_stop(srv);
        return NULL;
    }
    return srv;
}

int64_t zero_dist_server_port(const zero_dist_server_t *srv) {
    return srv ? srv->port : -1;
}

void zero_dist_server_stop(zero_dist_server_t *srv) {
    if (!srv) return;
    z_mutex_lock(&srv->mu);
    srv->stop = true;
    z_cond_broadcast(&srv->cv);
    z_mutex_unlock(&srv->mu);

    if (srv->accept_started) {
#if defined(_WIN32)
        WaitForSingleObject(srv->accept_thread, 2000);
        CloseHandle(srv->accept_thread);
#else
        pthread_join(srv->accept_thread, NULL);
#endif
    }
    zero_tcp_close(srv->listen_fd);
    if (srv->arrivals) {
        for (uint32_t i = 0; i < srv->world_size; ++i) free(srv->arrivals[i].vals);
        free(srv->arrivals);
    }
    free(srv->result_vals);
    z_cond_destroy(&srv->cv);
    z_mutex_destroy(&srv->mu);
    free(srv);
}

static int32_t zero_dist_exchange(
    const char *host,
    int64_t port,
    zero_coll_op_t op,
    uint32_t flags,
    float weight,
    zero_tensor_t *tensor
) {
    uint64_t cnt = (tensor && tensor->data) ? tensor->numel : 0ULL;
    float *send_buf = NULL;
    if (cnt > 0) {
        send_buf = (float *)malloc((size_t)cnt * sizeof(float));
        if (!send_buf) return -1;
        for (uint64_t i = 0; i < cnt; ++i) {
            send_buf[i] = zero_tensor_read_elem_f32(tensor, i);
        }
    }

    int64_t fd = zero_tcp_connect(host, port);
    if (fd < 0) {
        free(send_buf);
        return -2;
    }

    zero_coll_hdr_t hdr;
    hdr.op = (uint32_t)op;
    hdr.flags = flags;
    hdr.weight = weight;
    hdr.reserved = 0u;
    hdr.count = cnt;

    int32_t rc = 0;
    if (zero_tcp_send_all(fd, &hdr, sizeof(hdr)) != (int64_t)sizeof(hdr)) {
        rc = -3;
    } else if (cnt > 0 && zero_tcp_send_all(fd, send_buf, (size_t)cnt * sizeof(float)) != (int64_t)(cnt * sizeof(float))) {
        rc = -4;
    } else {
        uint64_t out_cnt = 0;
        if (zero_tcp_recv_exact(fd, &out_cnt, sizeof(out_cnt)) != (int64_t)sizeof(out_cnt)) {
            rc = -5;
        } else if (out_cnt != cnt) {
            rc = -6;
        } else if (cnt > 0) {
            if (zero_tcp_recv_exact(fd, send_buf, (size_t)cnt * sizeof(float)) != (int64_t)(cnt * sizeof(float))) {
                rc = -7;
            } else {
                for (uint64_t i = 0; i < cnt; ++i) {
                    zero_tensor_write_elem_f32(tensor, i, send_buf[i]);
                }
            }
        }
    }

    zero_tcp_close(fd);
    free(send_buf);
    return rc;
}

int32_t zero_dist_allreduce(
    const char *host,
    int64_t port,
    float weight,
    zero_coll_op_t op,
    zero_tensor_t *tensor
) {
    if (!tensor || !tensor->data) return -1;
    return zero_dist_exchange(host, port, op, 0u, weight, tensor);
}

int32_t zero_dist_broadcast(
    const char *host,
    int64_t port,
    bool is_root,
    zero_tensor_t *tensor
) {
    if (!tensor || !tensor->data) return -1;
    return zero_dist_exchange(host, port, ZERO_COLL_BROADCAST, is_root ? 1u : 0u, 1.0f, tensor);
}

int32_t zero_dist_barrier(const char *host, int64_t port) {
    return zero_dist_exchange(host, port, ZERO_COLL_BARRIER, 0u, 1.0f, NULL);
}

static bool zero_probe_shared_lib(const char *soname, const char *symbol) {
#if defined(_WIN32)
    HMODULE h = LoadLibraryA(soname);
    if (!h) return false;
    FARPROC sym = GetProcAddress(h, symbol);
    FreeLibrary(h);
    return sym != NULL;
#else
    void *h = dlopen(soname, RTLD_LAZY | RTLD_LOCAL);
    if (!h) return false;
    void *sym = dlsym(h, symbol);
    dlclose(h);
    return sym != NULL;
#endif
}

zero_dist_transport_t zero_dist_probe_transport(zero_dist_transport_t requested) {
    if (requested == ZERO_TRANSPORT_TCP) {
        return ZERO_TRANSPORT_TCP;
    }
    if (requested == ZERO_TRANSPORT_NCCL || requested == ZERO_TRANSPORT_AUTO) {
        if (zero_probe_shared_lib("libnccl.so.2", "ncclAllReduce") ||
            zero_probe_shared_lib("libnccl.so", "ncclAllReduce")) {
            return ZERO_TRANSPORT_NCCL;
        }
        if (requested == ZERO_TRANSPORT_NCCL) {
            return ZERO_TRANSPORT_TCP;
        }
    }
    if (requested == ZERO_TRANSPORT_RCCL || requested == ZERO_TRANSPORT_AUTO) {
        if (zero_probe_shared_lib("librccl.so.1", "ncclAllReduce") ||
            zero_probe_shared_lib("librccl.so", "ncclAllReduce")) {
            return ZERO_TRANSPORT_RCCL;
        }
    }
    return ZERO_TRANSPORT_TCP;
}

const char *zero_dist_transport_name(zero_dist_transport_t transport) {
    switch (transport) {
        case ZERO_TRANSPORT_NCCL: return "nccl";
        case ZERO_TRANSPORT_RCCL: return "rccl";
        case ZERO_TRANSPORT_TCP:  return "tcp";
        default:                  return "auto";
    }
}

int32_t zero_dist_diloco_outer_step(
    zero_tensor_t *master_params,
    const zero_tensor_t *avg_delta,
    zero_tensor_t *momentum_buf,
    float outer_lr,
    float nesterov_beta
) {
    if (!master_params || !avg_delta || !momentum_buf) return -1;
    if (master_params->numel != avg_delta->numel || master_params->numel != momentum_buf->numel) return -2;
    for (uint64_t i = 0; i < master_params->numel; ++i) {
        float m = zero_tensor_read_elem_f32(master_params, i);
        float d = zero_tensor_read_elem_f32(avg_delta, i);
        float v = zero_tensor_read_elem_f32(momentum_buf, i);
        float v_next = nesterov_beta * v + d;
        float m_next = m - outer_lr * (nesterov_beta * v_next + d);
        zero_tensor_write_elem_f32(momentum_buf, i, v_next);
        zero_tensor_write_elem_f32(master_params, i, m_next);
    }
    return 0;
}
