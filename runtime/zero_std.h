/*
 * Copyright 2026 Tbench Inc.
 * SPDX-License-Identifier: LicenseRef-Apache-2.0-NC
 */
/* Tbench Zero Native Standard Library: TCP Networking, HTTP/1.1, JSON, OS/FS & Z3 SMT FFI
 * Zero Python runtime, zero external dependencies, strict C11 (Apache-2.0).
 */
#ifndef ZERO_STD_H
#define ZERO_STD_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Cross-platform TCP networking (POSIX sockets / Windows Winsock2) */
int64_t zero_tcp_listen(int64_t port);
int64_t zero_tcp_local_port(int64_t fd);
int64_t zero_tcp_accept(int64_t listener_fd);
int64_t zero_tcp_connect(const char *host, int64_t port);
int64_t zero_tcp_send(int64_t fd, const char *data);
int64_t zero_tcp_send_all(int64_t fd, const void *buf, size_t nbytes);
int64_t zero_tcp_recv_exact(int64_t fd, void *buf, size_t nbytes);
const char *zero_tcp_recv(int64_t fd, int64_t max_bytes);
void zero_tcp_close(int64_t fd);

/* Native HTTP/1.1 client & response helper */
const char *zero_http_get(const char *host, int64_t port, const char *path);
const char *zero_http_post(const char *host, int64_t port, const char *path, const char *body);
int32_t zero_http_respond(int64_t fd, int64_t status, const char *content_type, const char *body);

/* Native JSON parser & escaper */
bool zero_json_has_key(const char *json, const char *key);
const char *zero_json_get_str(const char *json, const char *key);
int64_t zero_json_get_i64(const char *json, const char *key);
const char *zero_json_escape(const char *s);

/* Native OS / filesystem / process helpers */
const char *zero_env_get(const char *name);
int32_t zero_dir_create(const char *path);
int32_t zero_exec_cmd(const char *cmd);

/* Native Z3 SMT-LIB2 FFI Bridge (dynamically loads libz3, zero Python)
 * Return values:
 *   0  -> unsat (safety obligation proved)
 *   1  -> sat   (counterexample found; call zero_z3_last_model())
 *   2  -> unknown / timeout
 *  -1  -> libz3 unavailable or SMT parse error
 */
int64_t zero_z3_smt2_check(const char *smt2, uint32_t timeout_ms);
const char *zero_z3_last_model(void);

#ifdef __cplusplus
}
#endif
#endif /* ZERO_STD_H */
