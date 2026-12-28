/*
 * Copyright 2026 Tbench Inc.
 * SPDX-License-Identifier: LicenseRef-Apache-2.0-NC
 */
/*
 * Tbench Zero — Native Dynamic libz3 Loader (zero Python dependency)
 * Licensed under the Apache 2.0-NC License (LicenseRef-Apache-2.0-NC).
 *
 * Dynamically loads libz3.dll (Windows), libz3.dylib (macOS), or libz3.so (Linux)
 * at runtime via LoadLibraryA / dlopen so `zeroc` stays a standalone native C11 binary
 * with zero compile-time header dependency on Z3 and zero Python runtime.
 */

#ifndef ZERO_Z3_DYN_H
#define ZERO_Z3_DYN_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
typedef HMODULE zero_dl_handle_t;
#else
#include <dlfcn.h>
typedef void *zero_dl_handle_t;
#endif

typedef void *Z3_config;
typedef void *Z3_context;
typedef void *Z3_solver;
typedef void *Z3_model;
typedef int Z3_lbool;

#define ZERO_Z3_UNSAT   (-1)
#define ZERO_Z3_UNKNOWN (0)
#define ZERO_Z3_SAT     (1)
#define ZERO_Z3_ERROR   (-2)

typedef void (*fn_Z3_get_version)(unsigned *, unsigned *, unsigned *, unsigned *);
typedef Z3_config (*fn_Z3_mk_config)(void);
typedef void (*fn_Z3_del_config)(Z3_config);
typedef void (*fn_Z3_set_param_value)(Z3_config, const char *, const char *);
typedef Z3_context (*fn_Z3_mk_context)(Z3_config);
typedef void (*fn_Z3_del_context)(Z3_context);
typedef Z3_solver (*fn_Z3_mk_solver)(Z3_context);
typedef void (*fn_Z3_solver_inc_ref)(Z3_context, Z3_solver);
typedef void (*fn_Z3_solver_dec_ref)(Z3_context, Z3_solver);
typedef void (*fn_Z3_solver_from_string)(Z3_context, Z3_solver, const char *);
typedef Z3_lbool (*fn_Z3_solver_check)(Z3_context, Z3_solver);
typedef Z3_model (*fn_Z3_solver_get_model)(Z3_context, Z3_solver);
typedef void (*fn_Z3_model_inc_ref)(Z3_context, Z3_model);
typedef void (*fn_Z3_model_dec_ref)(Z3_context, Z3_model);
typedef const char *(*fn_Z3_model_to_string)(Z3_context, Z3_model);
typedef void (*fn_Z3_finalize_memory)(void);
typedef const char *(*fn_Z3_get_error_msg)(Z3_context, int);
typedef int (*fn_Z3_get_error_code)(Z3_context);

typedef struct {
    zero_dl_handle_t handle;
    char loaded_path[512];
    fn_Z3_get_version get_version;
    fn_Z3_mk_config mk_config;
    fn_Z3_del_config del_config;
    fn_Z3_set_param_value set_param_value;
    fn_Z3_mk_context mk_context;
    fn_Z3_del_context del_context;
    fn_Z3_mk_solver mk_solver;
    fn_Z3_solver_inc_ref solver_inc_ref;
    fn_Z3_solver_dec_ref solver_dec_ref;
    fn_Z3_solver_from_string solver_from_string;
    fn_Z3_solver_check solver_check;
    fn_Z3_solver_get_model solver_get_model;
    fn_Z3_model_inc_ref model_inc_ref;
    fn_Z3_model_dec_ref model_dec_ref;
    fn_Z3_model_to_string model_to_string;
    fn_Z3_get_error_msg get_error_msg;
    fn_Z3_get_error_code get_error_code;
    fn_Z3_finalize_memory finalize_memory;
} zero_z3_api_t;

static inline zero_dl_handle_t zero_dl_open(const char *path) {
    if (!path || !path[0]) return NULL;
#if defined(_WIN32)
    char full[1024];
    DWORD n = GetFullPathNameA(path, (DWORD)sizeof(full), full, NULL);
    if (n > 0 && n < sizeof(full)) {
        HMODULE h = LoadLibraryExA(full, NULL, LOAD_WITH_ALTERED_SEARCH_PATH);
        if (h) return h;
    }
    return LoadLibraryA(path);
#else
    return dlopen(path, RTLD_NOW | RTLD_LOCAL);
#endif
}

static inline void *zero_dl_sym(zero_dl_handle_t h, const char *name) {
#if defined(_WIN32)
    FARPROC p = GetProcAddress(h, name);
    void *out = NULL;
    memcpy(&out, &p, sizeof(out));
    return out;
#else
    return dlsym(h, name);
#endif
}

static inline void zero_dl_close(zero_dl_handle_t h) {
    if (!h) return;
#if defined(_WIN32)
    FreeLibrary(h);
#else
    dlclose(h);
#endif
}

static inline bool zero_z3_load(zero_z3_api_t *api, const char *hint_path) {
    memset(api, 0, sizeof(*api));
    const char *env_path = getenv("ZERO_Z3_LIB");

#if defined(_WIN32)
    const char *cands[] = {
        hint_path,
        env_path,
        "libz3.dll",
        ".\\libz3.dll",
        ".venv\\Lib\\site-packages\\z3\\lib\\libz3.dll",
        "..\\.venv\\Lib\\site-packages\\z3\\lib\\libz3.dll",
        "z3\\lib\\libz3.dll",
    };
#elif defined(__APPLE__)
    const char *cands[] = {
        hint_path,
        env_path,
        "libz3.dylib",
        "/opt/homebrew/lib/libz3.dylib",
        "/usr/local/lib/libz3.dylib",
        ".venv/lib/python3.12/site-packages/z3/lib/libz3.dylib",
    };
#else
    const char *cands[] = {
        hint_path,
        env_path,
        "libz3.so",
        "libz3.so.4",
        "/usr/lib/x86_64-linux-gnu/libz3.so",
        "/usr/lib/x86_64-linux-gnu/libz3.so.4",
        "/usr/lib/aarch64-linux-gnu/libz3.so",
        "/usr/local/lib/libz3.so",
        ".venv/lib/python3.12/site-packages/z3/lib/libz3.so",
    };
#endif

    size_t n = sizeof(cands) / sizeof(cands[0]);
    for (size_t i = 0; i < n; ++i) {
        if (!cands[i] || !cands[i][0]) continue;
        zero_dl_handle_t h = zero_dl_open(cands[i]);
        if (h) {
            api->handle = h;
            snprintf(api->loaded_path, sizeof(api->loaded_path), "%s", cands[i]);
            break;
        }
    }
    if (!api->handle) return false;

#define ZERO_LOAD_Z3_SYM(field, symname)                                            \
    do {                                                                            \
        void *_p = zero_dl_sym(api->handle, symname);                               \
        if (!_p) {                                                                  \
            zero_dl_close(api->handle);                                             \
            memset(api, 0, sizeof(*api));                                           \
            return false;                                                           \
        }                                                                           \
        memcpy(&api->field, &_p, sizeof(api->field));                               \
    } while (0)

    ZERO_LOAD_Z3_SYM(get_version, "Z3_get_version");
    ZERO_LOAD_Z3_SYM(mk_config, "Z3_mk_config");
    ZERO_LOAD_Z3_SYM(del_config, "Z3_del_config");
    ZERO_LOAD_Z3_SYM(set_param_value, "Z3_set_param_value");
    ZERO_LOAD_Z3_SYM(mk_context, "Z3_mk_context");
    ZERO_LOAD_Z3_SYM(del_context, "Z3_del_context");
    ZERO_LOAD_Z3_SYM(mk_solver, "Z3_mk_solver");
    ZERO_LOAD_Z3_SYM(solver_inc_ref, "Z3_solver_inc_ref");
    ZERO_LOAD_Z3_SYM(solver_dec_ref, "Z3_solver_dec_ref");
    ZERO_LOAD_Z3_SYM(solver_from_string, "Z3_solver_from_string");
    ZERO_LOAD_Z3_SYM(solver_check, "Z3_solver_check");
    ZERO_LOAD_Z3_SYM(solver_get_model, "Z3_solver_get_model");
    ZERO_LOAD_Z3_SYM(model_inc_ref, "Z3_model_inc_ref");
    ZERO_LOAD_Z3_SYM(model_dec_ref, "Z3_model_dec_ref");
    ZERO_LOAD_Z3_SYM(model_to_string, "Z3_model_to_string");
    ZERO_LOAD_Z3_SYM(get_error_msg, "Z3_get_error_msg");
    ZERO_LOAD_Z3_SYM(get_error_code, "Z3_get_error_code");
    {
        void *_fm = zero_dl_sym(api->handle, "Z3_finalize_memory");
        if (_fm) memcpy(&api->finalize_memory, &_fm, sizeof(api->finalize_memory));
    }

#undef ZERO_LOAD_Z3_SYM
    return true;
}

static inline void zero_z3_unload(zero_z3_api_t *api) {
    if (api && api->handle) {
        if (api->finalize_memory) api->finalize_memory();
        zero_dl_close(api->handle);
        memset(api, 0, sizeof(*api));
    }
}

static inline void zero_z3_version_str(const zero_z3_api_t *api, char *buf, size_t cap) {
    unsigned maj = 0, min = 0, bld = 0, rev = 0;
    if (api && api->get_version) {
        api->get_version(&maj, &min, &bld, &rev);
        snprintf(buf, cap, "%u.%u.%u", maj, min, bld);
    } else {
        snprintf(buf, cap, "unavailable");
    }
}

static inline int zero_z3_check_smt2(
    const zero_z3_api_t *api,
    const char *smt2,
    uint32_t timeout_ms,
    char *model_out,
    size_t model_cap
) {
    if (model_out && model_cap > 0) model_out[0] = '\0';
    if (!api || !api->handle || !smt2) return ZERO_Z3_ERROR;

    Z3_config cfg = api->mk_config();
    char tbuf[32];
    snprintf(tbuf, sizeof(tbuf), "%u", timeout_ms);
    api->set_param_value(cfg, "timeout", tbuf);
    api->set_param_value(cfg, "model", "true");

    Z3_context ctx = api->mk_context(cfg);
    api->del_config(cfg);

    Z3_solver solver = api->mk_solver(ctx);
    api->solver_inc_ref(ctx, solver);
    api->solver_from_string(ctx, solver, smt2);

    int err = api->get_error_code(ctx);
    if (err != 0) {
        if (model_out && model_cap > 0) {
            const char *msg = api->get_error_msg(ctx, err);
            snprintf(model_out, model_cap, "Z3 parse error: %s", msg ? msg : "unknown");
        }
        api->solver_dec_ref(ctx, solver);
        api->del_context(ctx);
        return ZERO_Z3_ERROR;
    }

    Z3_lbool res = api->solver_check(ctx, solver);
    int out_status = ZERO_Z3_UNKNOWN;
    if (res == -1) {
        out_status = ZERO_Z3_UNSAT;
    } else if (res == 1) {
        out_status = ZERO_Z3_SAT;
        Z3_model m = api->solver_get_model(ctx, solver);
        if (m) {
            api->model_inc_ref(ctx, m);
            const char *ms = api->model_to_string(ctx, m);
            if (ms && model_out && model_cap > 0) {
                snprintf(model_out, model_cap, "%s", ms);
            }
            api->model_dec_ref(ctx, m);
        }
    }

    api->solver_dec_ref(ctx, solver);
    api->del_context(ctx);
    return out_status;
}

#endif /* ZERO_Z3_DYN_H */
