/*
 * Copyright 2026 Tbench Inc.
 * SPDX-License-Identifier: LicenseRef-Apache-2.0-NC
 */
/* Tbench Zero Native Standard Library Implementation (Apache-2.0) */
#define _POSIX_C_SOURCE 200809L

#include "zero_std.h"
#include "../native/zero_z3_dyn.h"

#include <ctype.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <direct.h>
#define ZERO_STD_MKDIR(p) _mkdir(p)
typedef SOCKET zero_sock_t;
#define ZERO_INVALID_SOCK INVALID_SOCKET
static bool g_wsa_ready = false;
static void zero_net_init(void) {
    if (!g_wsa_ready) {
        WSADATA wd;
        if (WSAStartup(MAKEWORD(2, 2), &wd) == 0) g_wsa_ready = true;
    }
}
static void zero_sock_close_raw(zero_sock_t s) { closesocket(s); }
#else
#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#define ZERO_STD_MKDIR(p) mkdir((p), 0755)
typedef int zero_sock_t;
#define ZERO_INVALID_SOCK (-1)
static void zero_net_init(void) {}
static void zero_sock_close_raw(zero_sock_t s) { close(s); }
#endif

/* --- TCP Networking --- */

int64_t zero_tcp_listen(int64_t port) {
    zero_net_init();
    zero_sock_t s = socket(AF_INET, SOCK_STREAM, 0);
    if (s == ZERO_INVALID_SOCK) return -1;
    int opt = 1;
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, (const char *)&opt, (socklen_t)sizeof(opt));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons((uint16_t)(port < 0 ? 0 : port));

    if (bind(s, (struct sockaddr *)&addr, (socklen_t)sizeof(addr)) != 0) {
        zero_sock_close_raw(s);
        return -1;
    }
    if (listen(s, 64) != 0) {
        zero_sock_close_raw(s);
        return -1;
    }
    return (int64_t)s;
}

int64_t zero_tcp_local_port(int64_t fd) {
    if (fd < 0) return -1;
    struct sockaddr_in addr;
    socklen_t alen = (socklen_t)sizeof(addr);
    memset(&addr, 0, sizeof(addr));
    if (getsockname((zero_sock_t)fd, (struct sockaddr *)&addr, &alen) != 0) return -1;
    return (int64_t)ntohs(addr.sin_port);
}

int64_t zero_tcp_accept(int64_t listener_fd) {
    if (listener_fd < 0) return -1;
    struct sockaddr_in peer;
    socklen_t plen = (socklen_t)sizeof(peer);
    zero_sock_t c = accept((zero_sock_t)listener_fd, (struct sockaddr *)&peer, &plen);
    if (c == ZERO_INVALID_SOCK) return -1;
    return (int64_t)c;
}

int64_t zero_tcp_connect(const char *host, int64_t port) {
    zero_net_init();
    if (!host || port <= 0 || port > 65535) return -1;
    char pstr[16];
    snprintf(pstr, sizeof(pstr), "%d", (int)port);

    struct addrinfo hints;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;

    struct addrinfo *res = NULL;
    if (getaddrinfo(host, pstr, &hints, &res) != 0 || !res) return -1;

    zero_sock_t s = socket(res->ai_family, res->ai_socktype, res->ai_protocol);
    if (s == ZERO_INVALID_SOCK) {
        freeaddrinfo(res);
        return -1;
    }
    if (connect(s, res->ai_addr, (socklen_t)res->ai_addrlen) != 0) {
        zero_sock_close_raw(s);
        freeaddrinfo(res);
        return -1;
    }
    freeaddrinfo(res);
    return (int64_t)s;
}

int64_t zero_tcp_send_all(int64_t fd, const void *buf, size_t nbytes) {
    if (fd < 0 || (!buf && nbytes > 0)) return -1;
    const char *p = (const char *)buf;
    size_t sent = 0;
    while (sent < nbytes) {
#if defined(_WIN32)
        int n = send((zero_sock_t)fd, p + sent, (int)(nbytes - sent), 0);
#else
        ssize_t n = send((zero_sock_t)fd, p + sent, nbytes - sent, 0);
#endif
        if (n <= 0) return -1;
        sent += (size_t)n;
    }
    return (int64_t)sent;
}

int64_t zero_tcp_recv_exact(int64_t fd, void *buf, size_t nbytes) {
    if (fd < 0 || (!buf && nbytes > 0)) return -1;
    char *p = (char *)buf;
    size_t got = 0;
    while (got < nbytes) {
#if defined(_WIN32)
        int n = recv((zero_sock_t)fd, p + got, (int)(nbytes - got), 0);
#else
        ssize_t n = recv((zero_sock_t)fd, p + got, nbytes - got, 0);
#endif
        if (n <= 0) return -1;
        got += (size_t)n;
    }
    return (int64_t)got;
}

int64_t zero_tcp_send(int64_t fd, const char *data) {
    if (!data) return 0;
    return zero_tcp_send_all(fd, data, strlen(data));
}

const char *zero_tcp_recv(int64_t fd, int64_t max_bytes) {
    if (fd < 0 || max_bytes <= 0) return "";
    size_t cap = (size_t)max_bytes;
    if (cap > 4u * 1024u * 1024u) cap = 4u * 1024u * 1024u;
    char *buf = (char *)malloc(cap + 1u);
    if (!buf) return "";
#if defined(_WIN32)
    int n = recv((zero_sock_t)fd, buf, (int)cap, 0);
#else
    ssize_t n = recv((zero_sock_t)fd, buf, cap, 0);
#endif
    if (n <= 0) {
        buf[0] = '\0';
        return buf;
    }
    buf[n] = '\0';
    return buf;
}

void zero_tcp_close(int64_t fd) {
    if (fd >= 0) zero_sock_close_raw((zero_sock_t)fd);
}

/* --- Native HTTP/1.1 Client & Server Helper --- */

static const char *zero_http_request_raw(
    const char *method,
    const char *host,
    int64_t port,
    const char *path,
    const char *body
) {
    int64_t fd = zero_tcp_connect(host, port);
    if (fd < 0) return "";
    const char *p = (path && path[0]) ? path : "/";
    const char *b = body ? body : "";
    size_t blen = strlen(b);

    size_t req_cap = strlen(method) + strlen(host) + strlen(p) + blen + 256u;
    char *req = (char *)malloc(req_cap);
    if (!req) {
        zero_tcp_close(fd);
        return "";
    }
    int rlen = snprintf(
        req,
        req_cap,
        "%s %s HTTP/1.1\r\nHost: %s:%d\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
        method,
        p,
        host,
        (int)port,
        blen,
        b
    );
    if (rlen <= 0 || zero_tcp_send_all(fd, req, (size_t)rlen) < 0) {
        free(req);
        zero_tcp_close(fd);
        return "";
    }
    free(req);

    size_t cap = 4096u, len = 0u;
    char *resp = (char *)malloc(cap);
    if (!resp) {
        zero_tcp_close(fd);
        return "";
    }
    for (;;) {
        if (len + 2048u >= cap) {
            if (cap >= 4u * 1024u * 1024u) break;
            cap *= 2u;
            char *nr = (char *)realloc(resp, cap);
            if (!nr) break;
            resp = nr;
        }
#if defined(_WIN32)
        int n = recv((zero_sock_t)fd, resp + len, (int)(cap - len - 1u), 0);
#else
        ssize_t n = recv((zero_sock_t)fd, resp + len, cap - len - 1u, 0);
#endif
        if (n <= 0) break;
        len += (size_t)n;
    }
    resp[len] = '\0';
    zero_tcp_close(fd);

    /* Strip HTTP headers and return body copy */
    const char *sep = strstr(resp, "\r\n\r\n");
    if (!sep) return resp;
    const char *body_start = sep + 4;
    size_t out_len = strlen(body_start);
    char *out = (char *)malloc(out_len + 1u);
    if (!out) {
        free(resp);
        return "";
    }
    memcpy(out, body_start, out_len + 1u);
    free(resp);
    return out;
}

const char *zero_http_get(const char *host, int64_t port, const char *path) {
    return zero_http_request_raw("GET", host, port, path, "");
}

const char *zero_http_post(const char *host, int64_t port, const char *path, const char *body) {
    return zero_http_request_raw("POST", host, port, path, body);
}

int32_t zero_http_respond(int64_t fd, int64_t status, const char *content_type, const char *body) {
    if (fd < 0) return 1;
    const char *ct = (content_type && content_type[0]) ? content_type : "application/json";
    const char *b = body ? body : "";
    const char *reason = (status == 200) ? "OK" : (status == 400) ? "Bad Request" : (status == 404) ? "Not Found" : "OK";
    size_t blen = strlen(b);
    size_t cap = strlen(ct) + blen + 256u;
    char *buf = (char *)malloc(cap);
    if (!buf) return 1;
    int n = snprintf(
        buf,
        cap,
        "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n%s",
        (int)status,
        reason,
        ct,
        blen,
        b
    );
    int32_t rc = (n > 0 && zero_tcp_send_all(fd, buf, (size_t)n) == (int64_t)n) ? 0 : 1;
    free(buf);
    return rc;
}

/* --- Native JSON Parser & Escaper --- */

static const char *json_find_value(const char *json, const char *key) {
    if (!json || !key || !key[0]) return NULL;
    size_t klen = strlen(key);
    const char *p = json;
    while (*p) {
        if (*p == '"') {
            p++;
            const char *start = p;
            while (*p && *p != '"') {
                if (*p == '\\' && p[1]) p += 2;
                else p++;
            }
            size_t slen = (size_t)(p - start);
            if (*p == '"') p++;
            const char *q = p;
            while (*q == ' ' || *q == '\t' || *q == '\r' || *q == '\n') q++;
            if (*q == ':' && slen == klen && memcmp(start, key, klen) == 0) {
                q++;
                while (*q == ' ' || *q == '\t' || *q == '\r' || *q == '\n') q++;
                return q;
            }
        } else {
            p++;
        }
    }
    return NULL;
}

bool zero_json_has_key(const char *json, const char *key) {
    return json_find_value(json, key) != NULL;
}

const char *zero_json_get_str(const char *json, const char *key) {
    const char *v = json_find_value(json, key);
    if (!v || *v != '"') return "";
    v++;
    size_t cap = 128u, len = 0u;
    char *out = (char *)malloc(cap);
    if (!out) return "";
    while (*v && *v != '"') {
        char ch = *v++;
        if (ch == '\\' && *v) {
            char esc = *v++;
            if (esc == 'n') ch = '\n';
            else if (esc == 't') ch = '\t';
            else if (esc == 'r') ch = '\r';
            else ch = esc;
        }
        if (len + 2u >= cap) {
            cap *= 2u;
            char *no = (char *)realloc(out, cap);
            if (!no) break;
            out = no;
        }
        out[len++] = ch;
    }
    out[len] = '\0';
    return out;
}

int64_t zero_json_get_i64(const char *json, const char *key) {
    const char *v = json_find_value(json, key);
    if (!v) return 0;
    return (int64_t)strtoll(v, NULL, 10);
}

const char *zero_json_escape(const char *s) {
    if (!s) return "";
    size_t n = strlen(s);
    char *out = (char *)malloc(n * 2u + 4u);
    if (!out) return "";
    size_t k = 0u;
    for (size_t i = 0; i < n; ++i) {
        char c = s[i];
        if (c == '"' || c == '\\') { out[k++] = '\\'; out[k++] = c; }
        else if (c == '\n') { out[k++] = '\\'; out[k++] = 'n'; }
        else if (c == '\r') { out[k++] = '\\'; out[k++] = 'r'; }
        else if (c == '\t') { out[k++] = '\\'; out[k++] = 't'; }
        else out[k++] = c;
    }
    out[k] = '\0';
    return out;
}

/* --- Native OS / FS Helpers --- */

const char *zero_env_get(const char *name) {
    if (!name || !name[0]) return "";
    const char *v = getenv(name);
    return v ? v : "";
}

int32_t zero_dir_create(const char *path) {
    if (!path || !path[0]) return 1;
    char tmp[512];
    snprintf(tmp, sizeof(tmp), "%s", path);
    size_t len = strlen(tmp);
    for (size_t i = 1; i < len; ++i) {
        if (tmp[i] == '/' || tmp[i] == '\\') {
            char c = tmp[i];
            tmp[i] = '\0';
            (void)ZERO_STD_MKDIR(tmp);
            tmp[i] = c;
        }
    }
    int rc = ZERO_STD_MKDIR(tmp);
    return (rc == 0 || errno == EEXIST) ? 0 : 1;
}

int32_t zero_exec_cmd(const char *cmd) {
    if (!cmd || !cmd[0]) return 1;
    return (int32_t)system(cmd);
}

/* --- Native Z3 SMT-LIB2 FFI Bridge --- */

static zero_z3_api_t g_zero_std_z3;
static bool g_zero_std_z3_init = false;
static bool g_zero_std_z3_ok = false;
static char g_zero_std_z3_model[2048] = "";

int64_t zero_z3_smt2_check(const char *smt2, uint32_t timeout_ms) {
    if (!smt2) return -1;
    if (!g_zero_std_z3_init) {
        g_zero_std_z3_init = true;
        g_zero_std_z3_ok = zero_z3_load(&g_zero_std_z3, NULL);
    }
    if (!g_zero_std_z3_ok) return -1;
    g_zero_std_z3_model[0] = '\0';
    int st = zero_z3_check_smt2(&g_zero_std_z3, smt2, timeout_ms ? timeout_ms : 3000u, g_zero_std_z3_model, sizeof(g_zero_std_z3_model));
    if (st == ZERO_Z3_UNSAT) return 0;
    if (st == ZERO_Z3_SAT) return 1;
    if (st == ZERO_Z3_UNKNOWN) return 2;
    return -1;
}

const char *zero_z3_last_model(void) {
    return g_zero_std_z3_model;
}
