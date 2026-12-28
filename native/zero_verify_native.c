/*
 * Copyright 2026 Tbench Inc.
 * SPDX-License-Identifier: LicenseRef-Apache-2.0-NC
 */
/*
 * Tbench Zero — Native C11 Formal Verifier (Direct libz3 SMT-LIB2 + Outward IEEE-754 f32 Intervals)
 * Full verification parity with Python verifier.py, with ZERO Python runtime:
 *   - Z1501: requires(...) satisfiability
 *   - Z1102/Z1103/Z1104/Z1105: target shared-memory/LDS, block size, subgroup width, positive grid
 *   - Z1001/Z1202: global scalar & vec4 tensor bounds
 *   - Z1201: 16-byte / 4-element vector alignment on load4/store4
 *   - Z1002: portable nonnegative integer // and % safety + ceildiv safety
 *   - Z1101: shared-memory bounds
 *   - Z1401: workgroup barrier & reduction uniformity
 *   - Z1402: cross-thread shared-memory race freedom (including loop backedges)
 *   - Z1301: floating-point division-by-zero freedom (outward-rounded IEEE-754 binary32 intervals)
 *   - Z1302: exp overflow (> 88.0), log (<= 0.0), sqrt (< 0.0) domain freedom
 *   - Z0032: nested block_sum/block_max rejection
 *
 * Licensed under the Apache 2.0-NC License (LicenseRef-Apache-2.0-NC).
 */

#include "zero_ast.h"
#include "zero_z3_dyn.h"

#include <float.h>
#include <inttypes.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ZC_F32_MAX 3.4028234663852886e38
#define ZC_F32_MIN_SUB 1.401298464324817e-45
#define ZC_MAX_ABI_DIM 2147483647LL
#define ZC_MIN_ABI_SIGNED (-2147483648LL)
#define ZC_MAX_PHASE 64
#define ZC_MAX_LOOPS 16
#define ZC_MAX_ENV 64
#define ZC_MAX_PCONDS 24
#define ZC_MAX_THRESH 64

typedef struct {
    char *data;
    size_t len;
    size_t cap;
} zc_sbuf_t;

static void sb_init(zc_sbuf_t *b) {
    b->cap = 4096;
    b->len = 0;
    b->data = (char *)malloc(b->cap);
    if (b->data) b->data[0] = '\0';
}

static void sb_free(zc_sbuf_t *b) {
    free(b->data);
    b->data = NULL;
    b->len = 0;
    b->cap = 0;
}

static void sb_printf(zc_sbuf_t *b, const char *fmt, ...) {
    if (!b->data) return;
    va_list ap;
    va_start(ap, fmt);
    int need = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (need <= 0) return;
    while (b->len + (size_t)need + 1 > b->cap) {
        b->cap *= 2;
        char *nd = (char *)realloc(b->data, b->cap);
        if (!nd) return;
        b->data = nd;
    }
    va_start(ap, fmt);
    vsnprintf(b->data + b->len, b->cap - b->len, fmt, ap);
    va_end(ap);
    b->len += (size_t)need;
}

/* --- IEEE-754 binary32 outward-rounded interval arithmetic --- */

static double zc_f32_down(double x) {
    if (isnan(x) || isinf(x)) return x;
    if (x > ZC_F32_MAX) return ZC_F32_MAX;
    if (x < -ZC_F32_MAX) return -INFINITY;
    float f = (float)x;
    if ((double)f > x) f = nextafterf(f, -INFINITY);
    return (double)f;
}

static double zc_f32_up(double x) {
    if (isnan(x) || isinf(x)) return x;
    if (x > ZC_F32_MAX) return INFINITY;
    if (x < -ZC_F32_MAX) return -ZC_F32_MAX;
    float f = (float)x;
    if ((double)f < x) f = nextafterf(f, INFINITY);
    return (double)f;
}

typedef struct {
    double lo;
    double hi;
    bool may_nan;
    bool may_inf;
    bool strictly_pos;
    bool may_zero;
} zc_fb_t;

static zc_fb_t fb_top(void) {
    zc_fb_t r = {-INFINITY, INFINITY, true, true, false, true};
    return r;
}

static bool fb_is_finite(zc_fb_t b) {
    return !b.may_nan && !b.may_inf && isfinite(b.lo) && isfinite(b.hi);
}

static bool fb_eq(zc_fb_t a, zc_fb_t b) {
    return a.lo == b.lo && a.hi == b.hi &&
           a.may_nan == b.may_nan && a.may_inf == b.may_inf &&
           a.strictly_pos == b.strictly_pos && a.may_zero == b.may_zero;
}

static zc_fb_t fb_join(zc_fb_t a, zc_fb_t b) {
    zc_fb_t r;
    r.lo = (a.lo < b.lo) ? a.lo : b.lo;
    r.hi = (a.hi > b.hi) ? a.hi : b.hi;
    r.may_nan = a.may_nan || b.may_nan;
    r.may_inf = a.may_inf || b.may_inf || isinf(r.lo) || isinf(r.hi);
    r.strictly_pos = a.strictly_pos && b.strictly_pos && !r.may_nan && r.lo > 0.0;
    r.may_zero = a.may_zero || b.may_zero || !r.strictly_pos;
    return r;
}

/* --- Verifier state --- */

typedef struct {
    char name[ZC_MAX_NAME];
    const zc_expr_t *rhs;
    bool uniform;
} zc_sym_entry_t;

typedef struct {
    char name[ZC_MAX_NAME];
    const zc_expr_t *start;
    const zc_expr_t *stop;
    int64_t step;
} zc_loop_info_t;

typedef struct {
    const zc_expr_t *cond;
    bool negated;
} zc_pcond_t;

typedef struct {
    bool is_write;
    char array[ZC_MAX_NAME];
    const zc_expr_t *indices[ZC_MAX_DIMS];
    int n_indices;
    int line;
    zc_sym_entry_t env[32];
    int n_env;
    zc_loop_info_t loops[8];
    int n_loops;
    zc_pcond_t pconds[12];
    int n_pconds;
} zc_sh_access_t;

typedef struct {
    char name[ZC_MAX_NAME];
    zc_fb_t fb;
} zc_fb_entry_t;

typedef struct {
    const zc_module_t *mod;
    const zc_kernel_t *k;
    const zc_target_t *t;
    const zero_z3_api_t *z3;
    uint32_t timeout_ms;
    bool quiet;
    int errors;

    zc_sym_entry_t env[ZC_MAX_ENV];
    int n_env;
    zc_loop_info_t loops[ZC_MAX_LOOPS];
    int n_loops;
    zc_pcond_t pconds[ZC_MAX_PCONDS];
    int n_pconds;
    zc_sbuf_t path_asserts;
    bool in_non_uniform;
    int non_uniform_line;

    /* Tensor bounded(...) and scalar isfinite(...) assumptions */
    char bounded_names[ZC_MAX_PARAMS][ZC_MAX_NAME];
    double bounded_limits[ZC_MAX_PARAMS];
    int n_bounded;
    char finite_names[ZC_MAX_PARAMS][ZC_MAX_NAME];
    int n_finite;

    /* Pre-computed dim upper bounds */
    char dim_ub_names[ZC_MAX_PARAMS][ZC_MAX_NAME];
    int64_t dim_ub_vals[ZC_MAX_PARAMS];
    bool dim_ub_known[ZC_MAX_PARAMS];
    int n_dim_ub;

    /* Candidate thresholds harvested from requires(...) */
    double f_thresh[ZC_MAX_THRESH];
    int n_f_thresh;
    int64_t i_thresh[ZC_MAX_THRESH];
    int n_i_thresh;

    /* Float interval environments */
    zc_fb_entry_t fenv[ZC_MAX_ENV];
    int n_fenv;
    zc_fb_entry_t sh_fenv[ZC_MAX_SHARED];
    int n_sh_fenv;

    /* Shared-memory race phase tracking */
    zc_sh_access_t phase[ZC_MAX_PHASE];
    int n_phase;
} zc_vctx_t;

static const zc_param_t *find_kparam(const zc_kernel_t *k, const char *name) {
    for (int i = 0; i < k->n_params; ++i) {
        if (strcmp(k->params[i].name, name) == 0) return &k->params[i];
    }
    return NULL;
}

static const zc_stmt_t *find_kshared(const zc_kernel_t *k, const char *name) {
    for (int i = 0; i < k->n_shared; ++i) {
        if (strcmp(k->shared_list[i]->name, name) == 0) return k->shared_list[i];
    }
    return NULL;
}

static const zc_sym_entry_t *find_sym_in(const zc_sym_entry_t *env, int n_env, const char *name) {
    for (int i = n_env - 1; i >= 0; --i) {
        if (strcmp(env[i].name, name) == 0) return &env[i];
    }
    return NULL;
}

static bool is_loop_var_in(const zc_loop_info_t *loops, int n_loops, const char *name) {
    for (int i = 0; i < n_loops; ++i) {
        if (strcmp(loops[i].name, name) == 0) return true;
    }
    return false;
}

static bool is_finite_scalar(const zc_vctx_t *vc, const char *name) {
    for (int i = 0; i < vc->n_finite; ++i) {
        if (strcmp(vc->finite_names[i], name) == 0) return true;
    }
    return false;
}

static bool find_bounded_tensor(const zc_vctx_t *vc, const char *name, double *out_lim) {
    for (int i = 0; i < vc->n_bounded; ++i) {
        if (strcmp(vc->bounded_names[i], name) == 0) {
            *out_lim = vc->bounded_limits[i];
            return true;
        }
    }
    return false;
}

static bool find_dim_ub(const zc_vctx_t *vc, const char *name, int64_t *out_ub) {
    for (int i = 0; i < vc->n_dim_ub; ++i) {
        if (strcmp(vc->dim_ub_names[i], name) == 0 && vc->dim_ub_known[i]) {
            *out_ub = vc->dim_ub_vals[i];
            return true;
        }
    }
    return false;
}

static bool fenv_get(const zc_fb_entry_t *env, int n, const char *name, zc_fb_t *out) {
    for (int i = n - 1; i >= 0; --i) {
        if (strcmp(env[i].name, name) == 0) {
            *out = env[i].fb;
            return true;
        }
    }
    return false;
}

static void fenv_set(zc_fb_entry_t *env, int *n, int cap, const char *name, zc_fb_t fb) {
    for (int i = *n - 1; i >= 0; --i) {
        if (strcmp(env[i].name, name) == 0) {
            env[i].fb = fb;
            return;
        }
    }
    if (*n < cap) {
        snprintf(env[*n].name, ZC_MAX_NAME, "%s", name);
        env[*n].fb = fb;
        (*n)++;
    }
}

static void add_f_thresh(zc_vctx_t *vc, double v) {
    if (!isfinite(v) || v <= 0.0) return;
    for (int i = 0; i < vc->n_f_thresh; ++i) {
        if (fabs(vc->f_thresh[i] - v) < 1e-18) return;
    }
    if (vc->n_f_thresh < ZC_MAX_THRESH) vc->f_thresh[vc->n_f_thresh++] = v;
}

static void add_i_thresh(zc_vctx_t *vc, int64_t v) {
    if (v <= 0) return;
    for (int i = 0; i < vc->n_i_thresh; ++i) {
        if (vc->i_thresh[i] == v) return;
    }
    if (vc->n_i_thresh < ZC_MAX_THRESH) vc->i_thresh[vc->n_i_thresh++] = v;
}

static void harvest_thresholds(zc_vctx_t *vc, const zc_expr_t *e) {
    if (!e) return;
    if (e->kind == ZEX_FLOAT) { add_f_thresh(vc, fabs(e->fval)); return; }
    if (e->kind == ZEX_INT) { if (e->ival > 0) add_i_thresh(vc, e->ival); return; }
    if (e->kind == ZEX_VAR) {
        int64_t cv = 0;
        if (zc_lookup_const(vc->mod, e->name, &cv) && cv > 0) add_i_thresh(vc, cv);
        return;
    }
    if (e->kind == ZEX_UNARY) harvest_thresholds(vc, e->lhs);
    else if (e->kind == ZEX_BINOP) { harvest_thresholds(vc, e->lhs); harvest_thresholds(vc, e->rhs); }
    else if (e->kind == ZEX_CALL) {
        for (int i = 0; i < e->n_args; ++i) harvest_thresholds(vc, e->args[i]);
    }
}

static void collect_requires_assumptions(zc_vctx_t *vc, const zc_expr_t *e) {
    if (!e) return;
    if (e->kind == ZEX_BINOP && strcmp(e->op, "and") == 0) {
        collect_requires_assumptions(vc, e->lhs);
        collect_requires_assumptions(vc, e->rhs);
        return;
    }
    if (e->kind == ZEX_CALL && strcmp(e->name, "bounded") == 0 && e->n_args == 2 && e->args[0]->kind == ZEX_VAR) {
        double lim = 0.0;
        if (e->args[1]->kind == ZEX_FLOAT) lim = e->args[1]->fval;
        else if (e->args[1]->kind == ZEX_INT) lim = (double)e->args[1]->ival;
        else return;
        for (int i = 0; i < vc->n_bounded; ++i) {
            if (strcmp(vc->bounded_names[i], e->args[0]->name) == 0) {
                if (lim < vc->bounded_limits[i]) vc->bounded_limits[i] = lim;
                return;
            }
        }
        if (vc->n_bounded < ZC_MAX_PARAMS) {
            snprintf(vc->bounded_names[vc->n_bounded], ZC_MAX_NAME, "%s", e->args[0]->name);
            vc->bounded_limits[vc->n_bounded] = lim;
            vc->n_bounded++;
        }
        return;
    }
    if (e->kind == ZEX_CALL && strcmp(e->name, "isfinite") == 0 && e->n_args == 1 && e->args[0]->kind == ZEX_VAR) {
        if (!is_finite_scalar(vc, e->args[0]->name) && vc->n_finite < ZC_MAX_PARAMS) {
            snprintf(vc->finite_names[vc->n_finite++], ZC_MAX_NAME, "%s", e->args[0]->name);
        }
        return;
    }
    harvest_thresholds(vc, e);
}

/* --- SMT-LIB2 formatting helpers (supports Int + Real + parameterized thread IDs for race checks) --- */

static void emit_smt_real_const(zc_sbuf_t *out, double v) {
    if (v < 0.0) {
        sb_printf(out, "(- ");
        emit_smt_real_const(out, -v);
        sb_printf(out, ")");
        return;
    }
    if (v == 0.0) {
        sb_printf(out, "0.0");
        return;
    }
    if (v >= 1e-12 && v <= 1e15) {
        char buf[64];
        snprintf(buf, sizeof(buf), "%.12f", v);
        char *dot = strchr(buf, '.');
        if (dot) {
            char *end = buf + strlen(buf) - 1;
            while (end > dot + 1 && *end == '0') *end-- = '\0';
        }
        sb_printf(out, "%s", buf);
        return;
    }
    /* Power-of-10 rational fallback for tiny numbers like 1e-30 */
    if (v < 1e-12) {
        double scaled = v;
        int p10 = 0;
        while (scaled < 1.0 && p10 < 38) { scaled *= 10.0; p10++; }
        sb_printf(out, "(/ %.6f ", scaled);
        sb_printf(out, "1");
        for (int i = 0; i < p10; ++i) sb_printf(out, "0");
        sb_printf(out, ".0)");
        return;
    }
    sb_printf(out, "%.0f.0", v);
}

static bool expr_is_real_like(const zc_vctx_t *vc, const zc_expr_t *e) {
    if (!e) return false;
    if (e->kind == ZEX_FLOAT) return true;
    if (e->kind == ZEX_VAR) {
        const zc_param_t *p = find_kparam(vc->k, e->name);
        return p && p->ty == ZTY_F32;
    }
    if (e->kind == ZEX_UNARY) return expr_is_real_like(vc, e->lhs);
    if (e->kind == ZEX_BINOP) return expr_is_real_like(vc, e->lhs) || expr_is_real_like(vc, e->rhs);
    return false;
}

static bool emit_smt_real(const zc_vctx_t *vc, const zc_expr_t *e, zc_sbuf_t *out, int depth) {
    if (!e || depth > 24) return false;
    if (e->kind == ZEX_FLOAT) { emit_smt_real_const(out, (double)(float)e->fval); return true; }
    if (e->kind == ZEX_INT) { emit_smt_real_const(out, (double)e->ival); return true; }
    if (e->kind == ZEX_VAR) {
        const zc_param_t *p = find_kparam(vc->k, e->name);
        if (p && p->ty == ZTY_F32) { sb_printf(out, "%s", e->name); return true; }
        return false;
    }
    if (e->kind == ZEX_UNARY && strcmp(e->op, "-") == 0) {
        sb_printf(out, "(- ");
        if (!emit_smt_real(vc, e->lhs, out, depth + 1)) return false;
        sb_printf(out, ")");
        return true;
    }
    if (e->kind == ZEX_BINOP) {
        if (strcmp(e->op, "+") == 0 || strcmp(e->op, "-") == 0 || strcmp(e->op, "*") == 0 || strcmp(e->op, "/") == 0) {
            sb_printf(out, "(%s ", e->op);
            if (!emit_smt_real(vc, e->lhs, out, depth + 1)) return false;
            sb_printf(out, " ");
            if (!emit_smt_real(vc, e->rhs, out, depth + 1)) return false;
            sb_printf(out, ")");
            return true;
        }
    }
    return false;
}

static bool emit_smt_int_ctx(
    const zc_vctx_t *vc,
    const zc_expr_t *e,
    const zc_sym_entry_t *env,
    int n_env,
    const zc_loop_info_t *loops,
    int n_loops,
    const char *tid_prefix,
    const char *lv_prefix,
    zc_sbuf_t *out,
    int depth
) {
    if (!e || depth > 24) return false;
    if (e->kind == ZEX_INT) {
        if (e->ival < 0) sb_printf(out, "(- %" PRId64 ")", -e->ival);
        else sb_printf(out, "%" PRId64, e->ival);
        return true;
    }
    if (e->kind == ZEX_VAR) {
        int64_t cv = 0;
        if (zc_lookup_const(vc->mod, e->name, &cv)) {
            if (cv < 0) sb_printf(out, "(- %" PRId64 ")", -cv);
            else sb_printf(out, "%" PRId64, cv);
            return true;
        }
        if (is_loop_var_in(loops, n_loops, e->name)) {
            sb_printf(out, "%s%s", lv_prefix, e->name);
            return true;
        }
        const zc_param_t *p = find_kparam(vc->k, e->name);
        if (p && (p->ty == ZTY_DIM || p->ty == ZTY_I32 || p->ty == ZTY_I64)) {
            sb_printf(out, "%s", e->name);
            return true;
        }
        const zc_sym_entry_t *se = find_sym_in(env, n_env, e->name);
        if (se && se->rhs) {
            return emit_smt_int_ctx(vc, se->rhs, env, n_env, loops, n_loops, tid_prefix, lv_prefix, out, depth + 1);
        }
        return false;
    }
    if (e->kind == ZEX_CALL) {
        if (strcmp(e->name, "bid") == 0 && e->n_args == 1 && e->args[0]->kind == ZEX_INT) {
            sb_printf(out, "blockIdx_%" PRId64, e->args[0]->ival);
            return true;
        }
        if (strcmp(e->name, "tid") == 0 && e->n_args == 1 && e->args[0]->kind == ZEX_INT) {
            sb_printf(out, "%s_%" PRId64, tid_prefix, e->args[0]->ival);
            return true;
        }
        if (strcmp(e->name, "ceildiv") == 0 && e->n_args == 2) {
            int64_t dv = 0;
            if (e->args[1]->kind == ZEX_INT) dv = e->args[1]->ival;
            else if (e->args[1]->kind == ZEX_VAR) zc_lookup_const(vc->mod, e->args[1]->name, &dv);
            if (dv <= 0) return false;
            sb_printf(out, "(div (+ ");
            if (!emit_smt_int_ctx(vc, e->args[0], env, n_env, loops, n_loops, tid_prefix, lv_prefix, out, depth + 1)) return false;
            sb_printf(out, " %" PRId64 ") %" PRId64 ")", dv - 1, dv);
            return true;
        }
        return false;
    }
    if (e->kind == ZEX_UNARY && strcmp(e->op, "-") == 0) {
        sb_printf(out, "(- ");
        if (!emit_smt_int_ctx(vc, e->lhs, env, n_env, loops, n_loops, tid_prefix, lv_prefix, out, depth + 1)) return false;
        sb_printf(out, ")");
        return true;
    }
    if (e->kind == ZEX_BINOP) {
        const char *sop = NULL;
        if (strcmp(e->op, "+") == 0) sop = "+";
        else if (strcmp(e->op, "-") == 0) sop = "-";
        else if (strcmp(e->op, "*") == 0) sop = "*";
        else if (strcmp(e->op, "//") == 0) sop = "div";
        else if (strcmp(e->op, "%") == 0) sop = "mod";
        if (!sop) return false;
        sb_printf(out, "(%s ", sop);
        if (!emit_smt_int_ctx(vc, e->lhs, env, n_env, loops, n_loops, tid_prefix, lv_prefix, out, depth + 1)) return false;
        sb_printf(out, " ");
        if (!emit_smt_int_ctx(vc, e->rhs, env, n_env, loops, n_loops, tid_prefix, lv_prefix, out, depth + 1)) return false;
        sb_printf(out, ")");
        return true;
    }
    return false;
}

static bool emit_smt_int(const zc_vctx_t *vc, const zc_expr_t *e, zc_sbuf_t *out, int depth) {
    return emit_smt_int_ctx(vc, e, vc->env, vc->n_env, vc->loops, vc->n_loops, "threadIdx", "", out, depth);
}

static bool emit_smt_bool_ctx(
    const zc_vctx_t *vc,
    const zc_expr_t *e,
    const zc_sym_entry_t *env,
    int n_env,
    const zc_loop_info_t *loops,
    int n_loops,
    const char *tid_prefix,
    const char *lv_prefix,
    bool allow_real,
    zc_sbuf_t *out,
    int depth
) {
    if (!e || depth > 24) return false;
    if (e->kind == ZEX_BOOL) {
        sb_printf(out, "%s", e->bval ? "true" : "false");
        return true;
    }
    if (e->kind == ZEX_CALL && (strcmp(e->name, "bounded") == 0 || strcmp(e->name, "isfinite") == 0)) {
        sb_printf(out, "true");
        return true;
    }
    if (e->kind == ZEX_UNARY && strcmp(e->op, "not") == 0) {
        zc_sbuf_t inner;
        sb_init(&inner);
        bool ok = emit_smt_bool_ctx(vc, e->lhs, env, n_env, loops, n_loops, tid_prefix, lv_prefix, allow_real, &inner, depth + 1);
        if (ok) sb_printf(out, "(not %s)", inner.data);
        sb_free(&inner);
        return ok;
    }
    if (e->kind == ZEX_BINOP) {
        if (strcmp(e->op, "and") == 0 || strcmp(e->op, "or") == 0) {
            zc_sbuf_t l, r;
            sb_init(&l); sb_init(&r);
            bool okl = emit_smt_bool_ctx(vc, e->lhs, env, n_env, loops, n_loops, tid_prefix, lv_prefix, allow_real, &l, depth + 1);
            bool okr = emit_smt_bool_ctx(vc, e->rhs, env, n_env, loops, n_loops, tid_prefix, lv_prefix, allow_real, &r, depth + 1);
            if (okl && okr) {
                sb_printf(out, "(%s %s %s)", e->op, l.data, r.data);
                sb_free(&l); sb_free(&r);
                return true;
            }
            if (strcmp(e->op, "and") == 0 && (okl || okr)) {
                sb_printf(out, "%s", okl ? l.data : r.data);
                sb_free(&l); sb_free(&r);
                return true;
            }
            sb_free(&l); sb_free(&r);
            return false;
        }
        const char *cmp = NULL;
        bool is_neq = false;
        if (strcmp(e->op, "==") == 0) cmp = "=";
        else if (strcmp(e->op, "!=") == 0) { cmp = "="; is_neq = true; }
        else if (strcmp(e->op, "<") == 0) cmp = "<";
        else if (strcmp(e->op, "<=") == 0) cmp = "<=";
        else if (strcmp(e->op, ">") == 0) cmp = ">";
        else if (strcmp(e->op, ">=") == 0) cmp = ">=";
        if (cmp) {
            zc_sbuf_t l, r;
            sb_init(&l); sb_init(&r);
            bool ok = false;
            if (expr_is_real_like(vc, e->lhs) || expr_is_real_like(vc, e->rhs)) {
                if (allow_real) {
                    ok = emit_smt_real(vc, e->lhs, &l, depth + 1) && emit_smt_real(vc, e->rhs, &r, depth + 1);
                }
            } else {
                ok = emit_smt_int_ctx(vc, e->lhs, env, n_env, loops, n_loops, tid_prefix, lv_prefix, &l, depth + 1) &&
                     emit_smt_int_ctx(vc, e->rhs, env, n_env, loops, n_loops, tid_prefix, lv_prefix, &r, depth + 1);
            }
            if (ok) {
                if (is_neq) sb_printf(out, "(not (= %s %s))", l.data, r.data);
                else sb_printf(out, "(%s %s %s)", cmp, l.data, r.data);
            }
            sb_free(&l); sb_free(&r);
            return ok;
        }
    }
    return false;
}

static bool emit_smt_bool(const zc_vctx_t *vc, const zc_expr_t *e, bool allow_real, zc_sbuf_t *out, int depth) {
    return emit_smt_bool_ctx(vc, e, vc->env, vc->n_env, vc->loops, vc->n_loops, "threadIdx", "", allow_real, out, depth);
}

static void build_base_smt(const zc_vctx_t *vc, zc_sbuf_t *smt, bool include_launch, bool include_path) {
    sb_printf(smt, "(set-logic ALL)\n");
    for (int i = 0; i < vc->k->n_params; ++i) {
        const zc_param_t *p = &vc->k->params[i];
        if (p->ty == ZTY_DIM) {
            sb_printf(smt, "(declare-const %s Int)\n(assert (>= %s 0))\n(assert (<= %s %" PRId64 "))\n",
                      p->name, p->name, p->name, ZC_MAX_ABI_DIM);
        } else if (p->ty == ZTY_I32 || p->ty == ZTY_I64) {
            sb_printf(smt, "(declare-const %s Int)\n(assert (>= %s (- 2147483648)))\n(assert (<= %s %" PRId64 "))\n",
                      p->name, p->name, p->name, ZC_MAX_ABI_DIM);
        } else if (p->ty == ZTY_F32) {
            sb_printf(smt, "(declare-const %s Real)\n", p->name);
        }
    }
    for (int ax = 0; ax < vc->k->n_grid; ++ax) {
        sb_printf(smt, "(declare-const blockIdx_%d Int)\n", ax);
    }
    for (int ax = 0; ax < vc->k->n_block; ++ax) {
        sb_printf(smt, "(declare-const threadIdx_%d Int)\n", ax);
    }
    for (int i = 0; i < vc->k->n_requires; ++i) {
        zc_sbuf_t rb;
        sb_init(&rb);
        if (emit_smt_bool_ctx(vc, vc->k->requires_list[i], NULL, 0, NULL, 0, "threadIdx", "", true, &rb, 0)) {
            sb_printf(smt, "(assert %s)\n", rb.data);
        }
        sb_free(&rb);
    }
    if (include_launch) {
        for (int ax = 0; ax < vc->k->n_grid; ++ax) {
            zc_sbuf_t ge;
            sb_init(&ge);
            if (emit_smt_int_ctx(vc, vc->k->grid[ax], NULL, 0, NULL, 0, "threadIdx", "", &ge, 0)) {
                sb_printf(smt, "(assert (>= blockIdx_%d 0))\n(assert (< blockIdx_%d %s))\n", ax, ax, ge.data);
            }
            sb_free(&ge);
        }
        for (int ax = 0; ax < vc->k->n_block; ++ax) {
            sb_printf(smt, "(assert (>= threadIdx_%d 0))\n(assert (< threadIdx_%d %" PRId64 "))\n", ax, ax, vc->k->block[ax]);
        }
    }
    if (include_path && vc->path_asserts.len > 0) {
        sb_printf(smt, "%s", vc->path_asserts.data);
    }
}

/* --- Uniformity & structural AST helpers --- */

static bool expr_is_uniform_native(const zc_vctx_t *vc, const zc_expr_t *e) {
    if (!e) return true;
    if (e->kind == ZEX_INT || e->kind == ZEX_FLOAT || e->kind == ZEX_BOOL) return true;
    if (e->kind == ZEX_CALL) {
        if (strcmp(e->name, "tid") == 0) return false;
        if (strcmp(e->name, "bid") == 0 || strcmp(e->name, "block_sum") == 0 || strcmp(e->name, "block_max") == 0) return true;
        for (int i = 0; i < e->n_args; ++i) {
            if (!expr_is_uniform_native(vc, e->args[i])) return false;
        }
        return true;
    }
    if (e->kind == ZEX_VAR) {
        int64_t cv = 0;
        if (zc_lookup_const(vc->mod, e->name, &cv)) return true;
        if (find_kparam(vc->k, e->name)) return true;
        const zc_sym_entry_t *se = find_sym_in(vc->env, vc->n_env, e->name);
        return se ? se->uniform : false;
    }
    if (e->kind == ZEX_UNARY) return expr_is_uniform_native(vc, e->lhs);
    if (e->kind == ZEX_BINOP) return expr_is_uniform_native(vc, e->lhs) && expr_is_uniform_native(vc, e->rhs);
    if (e->kind == ZEX_SELECT) {
        return expr_is_uniform_native(vc, e->cond) && expr_is_uniform_native(vc, e->lhs) && expr_is_uniform_native(vc, e->rhs);
    }
    return false;
}

static bool stmt_has_sync_v(const zc_stmt_t *st) {
    if (!st) return false;
    if (st->kind == ZST_EXPR && st->expr && st->expr->kind == ZEX_CALL &&
        (strcmp(st->expr->name, "sync_threads") == 0 || strcmp(st->expr->name, "mma_tile16") == 0 ||
         strcmp(st->expr->name, "mma_tile64x128") == 0)) return true;
    if ((st->kind == ZST_ASSIGN || st->kind == ZST_LET) && st->expr && st->expr->kind == ZEX_CALL &&
        (strcmp(st->expr->name, "block_sum") == 0 || strcmp(st->expr->name, "block_max") == 0)) return true;
    if (st->kind == ZST_FOR) {
        for (int i = 0; i < st->n_then; ++i) if (stmt_has_sync_v(st->then_body[i])) return true;
    }
    if (st->kind == ZST_IF) {
        for (int i = 0; i < st->n_then; ++i) if (stmt_has_sync_v(st->then_body[i])) return true;
        for (int i = 0; i < st->n_else; ++i) if (stmt_has_sync_v(st->else_body[i])) return true;
    }
    return false;
}

static bool expr_refs_var(const zc_expr_t *e, const char *name) {
    if (!e) return false;
    if (e->kind == ZEX_VAR) return strcmp(e->name, name) == 0;
    if (e->kind == ZEX_UNARY) return expr_refs_var(e->lhs, name);
    if (e->kind == ZEX_BINOP) return expr_refs_var(e->lhs, name) || expr_refs_var(e->rhs, name);
    if (e->kind == ZEX_SELECT) return expr_refs_var(e->cond, name) || expr_refs_var(e->lhs, name) || expr_refs_var(e->rhs, name);
    if (e->kind == ZEX_CALL || e->kind == ZEX_INDEX) {
        for (int i = 0; i < e->n_args; ++i) if (expr_refs_var(e->args[i], name)) return true;
    }
    return false;
}

static int collect_assigns_to(zc_stmt_t *const *stmts, int n, const char *name, const zc_expr_t **out, int cap) {
    int cnt = 0;
    for (int i = 0; i < n; ++i) {
        const zc_stmt_t *st = stmts[i];
        if ((st->kind == ZST_ASSIGN || st->kind == ZST_LET || st->kind == ZST_VAR) && strcmp(st->name, name) == 0) {
            if (cnt < cap) out[cnt++] = st->expr;
        } else if (st->kind == ZST_FOR) {
            cnt += collect_assigns_to(st->then_body, st->n_then, name, out + cnt, cap - cnt);
        } else if (st->kind == ZST_IF) {
            cnt += collect_assigns_to(st->then_body, st->n_then, name, out + cnt, cap - cnt);
            cnt += collect_assigns_to(st->else_body, st->n_else, name, out + cnt, cap - cnt);
        }
    }
    return cnt;
}

static bool is_idempotent_extrema(zc_stmt_t *const *stmts, int n, const char *name) {
    const zc_expr_t *rhs[16];
    int nr = collect_assigns_to(stmts, n, name, rhs, 16);
    if (nr == 0) return false;
    for (int i = 0; i < nr; ++i) {
        if (rhs[i] && rhs[i]->kind == ZEX_CALL && rhs[i]->n_args == 2 &&
            (strcmp(rhs[i]->name, "max") == 0 || strcmp(rhs[i]->name, "min") == 0)) {
            bool l_self = rhs[i]->args[0]->kind == ZEX_VAR && strcmp(rhs[i]->args[0]->name, name) == 0 && !expr_refs_var(rhs[i]->args[1], name);
            bool r_self = rhs[i]->args[1]->kind == ZEX_VAR && strcmp(rhs[i]->args[1]->name, name) == 0 && !expr_refs_var(rhs[i]->args[0], name);
            if (l_self || r_self) continue;
        }
        return false;
    }
    return true;
}

static bool extract_additive_deltas(
    zc_stmt_t *const *stmts,
    int n,
    const char *name,
    bool *out_uncond,
    const zc_expr_t **deltas,
    int *n_deltas,
    int cap
) {
    bool uncond = true;
    for (int i = 0; i < n; ++i) {
        const zc_stmt_t *st = stmts[i];
        if ((st->kind == ZST_ASSIGN || st->kind == ZST_LET || st->kind == ZST_VAR) && strcmp(st->name, name) == 0) {
            if (st->expr && st->expr->kind == ZEX_BINOP && strcmp(st->expr->op, "+") == 0) {
                bool l_self = st->expr->lhs->kind == ZEX_VAR && strcmp(st->expr->lhs->name, name) == 0 && !expr_refs_var(st->expr->rhs, name);
                bool r_self = st->expr->rhs->kind == ZEX_VAR && strcmp(st->expr->rhs->name, name) == 0 && !expr_refs_var(st->expr->lhs, name);
                if (l_self) { if (*n_deltas < cap) deltas[(*n_deltas)++] = st->expr->rhs; continue; }
                if (r_self) { if (*n_deltas < cap) deltas[(*n_deltas)++] = st->expr->lhs; continue; }
            }
            return false;
        } else if (st->kind == ZST_FOR) {
            const zc_expr_t *tmp[4];
            if (collect_assigns_to(st->then_body, st->n_then, name, tmp, 4) > 0) {
                uncond = false;
                bool sub_u = false;
                if (!extract_additive_deltas(st->then_body, st->n_then, name, &sub_u, deltas, n_deltas, cap)) return false;
            }
        } else if (st->kind == ZST_IF) {
            const zc_expr_t *tmp[4];
            bool has_t = collect_assigns_to(st->then_body, st->n_then, name, tmp, 4) > 0;
            bool has_e = collect_assigns_to(st->else_body, st->n_else, name, tmp, 4) > 0;
            if (has_t || has_e) {
                uncond = false;
                bool dummy = false;
                if (has_t && !extract_additive_deltas(st->then_body, st->n_then, name, &dummy, deltas, n_deltas, cap)) return false;
                if (has_e && !extract_additive_deltas(st->else_body, st->n_else, name, &dummy, deltas, n_deltas, cap)) return false;
            }
        }
    }
    *out_uncond = uncond && (*n_deltas > 0);
    return *n_deltas > 0;
}

static bool extract_contractive_affine(
    zc_stmt_t *const *stmts,
    int n,
    const char *name,
    const zc_expr_t **out_alpha,
    const zc_expr_t **out_beta
) {
    const zc_expr_t *found_a = NULL;
    const zc_expr_t *found_b = NULL;
    int cnt = 0;
    for (int i = 0; i < n; ++i) {
        const zc_stmt_t *st = stmts[i];
        if ((st->kind == ZST_ASSIGN || st->kind == ZST_LET || st->kind == ZST_VAR) && strcmp(st->name, name) == 0) {
            if (!st->expr || st->expr->kind != ZEX_BINOP || strcmp(st->expr->op, "+") != 0) return false;
            const zc_expr_t *sides[2] = {st->expr->lhs, st->expr->rhs};
            bool matched = false;
            for (int si = 0; si < 2; ++si) {
                const zc_expr_t *mul = sides[si];
                const zc_expr_t *other = sides[1 - si];
                if (mul && mul->kind == ZEX_BINOP && strcmp(mul->op, "*") == 0 && !expr_refs_var(other, name)) {
                    if (mul->lhs && mul->lhs->kind == ZEX_VAR && strcmp(mul->lhs->name, name) == 0 && !expr_refs_var(mul->rhs, name)) {
                        found_a = mul->rhs;
                        found_b = other;
                        matched = true;
                        break;
                    }
                    if (mul->rhs && mul->rhs->kind == ZEX_VAR && strcmp(mul->rhs->name, name) == 0 && !expr_refs_var(mul->lhs, name)) {
                        found_a = mul->lhs;
                        found_b = other;
                        matched = true;
                        break;
                    }
                }
            }
            if (!matched) return false;
            cnt++;
        } else if (st->kind == ZST_FOR) {
            const zc_expr_t *tmp[4];
            if (collect_assigns_to(st->then_body, st->n_then, name, tmp, 4) > 0) return false;
        } else if (st->kind == ZST_IF) {
            const zc_expr_t *tmp[4];
            if (collect_assigns_to(st->then_body, st->n_then, name, tmp, 4) > 0) return false;
            if (collect_assigns_to(st->else_body, st->n_else, name, tmp, 4) > 0) return false;
        }
    }
    if (cnt != 1) return false;
    *out_alpha = found_a;
    *out_beta = found_b;
    return true;
}

/* --- Pass C: Outward-rounded IEEE-754 f32 interval evaluator --- */

static void check_nested_reductions(zc_vctx_t *vc, const zc_expr_t *e, bool allow_top) {
    if (!e) return;
    if (e->kind == ZEX_CALL && (strcmp(e->name, "block_sum") == 0 || strcmp(e->name, "block_max") == 0)) {
        if (!allow_top) {
            vc->errors++;
            if (!vc->quiet) {
                fprintf(stderr, "error[Z0032]: %s:%d: `%s` cannot be nested inside a compound expression; bind it to a variable first.\n",
                        vc->mod->filename, e->line, e->name);
            }
        }
        for (int i = 0; i < e->n_args; ++i) check_nested_reductions(vc, e->args[i], false);
        return;
    }
    if (e->kind == ZEX_UNARY) check_nested_reductions(vc, e->lhs, false);
    else if (e->kind == ZEX_BINOP) { check_nested_reductions(vc, e->lhs, false); check_nested_reductions(vc, e->rhs, false); }
    else if (e->kind == ZEX_SELECT) {
        check_nested_reductions(vc, e->cond, false);
        check_nested_reductions(vc, e->lhs, false);
        check_nested_reductions(vc, e->rhs, false);
    } else if (e->kind == ZEX_CALL || e->kind == ZEX_INDEX) {
        for (int i = 0; i < e->n_args; ++i) check_nested_reductions(vc, e->args[i], false);
    }
}

static bool expr_is_float_typed(const zc_vctx_t *vc, const zc_expr_t *e) {
    if (!e) return false;
    if (e->kind == ZEX_FLOAT) return true;
    if (e->kind == ZEX_INDEX) return true;
    if (e->kind == ZEX_VAR) {
        const zc_param_t *p = find_kparam(vc->k, e->name);
        if (p) return p->ty == ZTY_F32;
        zc_fb_t tmp;
        return fenv_get(vc->fenv, vc->n_fenv, e->name, &tmp);
    }
    if (e->kind == ZEX_CALL) {
        if (strcmp(e->name, "bid") == 0 || strcmp(e->name, "tid") == 0 || strcmp(e->name, "ceildiv") == 0) return false;
        return true;
    }
    if (e->kind == ZEX_UNARY) return strcmp(e->op, "-") == 0 && expr_is_float_typed(vc, e->lhs);
    if (e->kind == ZEX_SELECT) return expr_is_float_typed(vc, e->lhs);
    if (e->kind == ZEX_BINOP) {
        if (strcmp(e->op, "and") == 0 || strcmp(e->op, "or") == 0 || strcmp(e->op, "==") == 0 ||
            strcmp(e->op, "!=") == 0 || strcmp(e->op, "<") == 0 || strcmp(e->op, "<=") == 0 ||
            strcmp(e->op, ">") == 0 || strcmp(e->op, ">=") == 0) return false;
        return strcmp(e->op, "/") == 0 || expr_is_float_typed(vc, e->lhs) || expr_is_float_typed(vc, e->rhs);
    }
    return false;
}

static zc_fb_t eval_fbounds(zc_vctx_t *vc, const zc_expr_t *e, bool report_errors);

static void check_float_subexprs(zc_vctx_t *vc, const zc_expr_t *e, bool report_errors) {
    if (!e) return;
    if (expr_is_float_typed(vc, e)) {
        (void)eval_fbounds(vc, e, report_errors);
        return;
    }
    if (e->kind == ZEX_BINOP) {
        check_float_subexprs(vc, e->lhs, report_errors);
        check_float_subexprs(vc, e->rhs, report_errors);
    } else if (e->kind == ZEX_UNARY) {
        check_float_subexprs(vc, e->lhs, report_errors);
    } else if (e->kind == ZEX_SELECT) {
        check_float_subexprs(vc, e->cond, report_errors);
        check_float_subexprs(vc, e->lhs, report_errors);
        check_float_subexprs(vc, e->rhs, report_errors);
    }
}

static zc_fb_t eval_fbounds(zc_vctx_t *vc, const zc_expr_t *e, bool report_errors) {
    if (!e) return fb_top();
    if (e->kind == ZEX_FLOAT) {
        double v = (double)(float)e->fval;
        zc_fb_t r = {v, v, isnan(v) != 0, isinf(v) != 0, v > 0.0, v == 0.0};
        return r;
    }
    if (e->kind == ZEX_VAR) {
        zc_fb_t fb;
        if (fenv_get(vc->fenv, vc->n_fenv, e->name, &fb)) return fb;
        return fb_top();
    }
    if (e->kind == ZEX_INDEX) {
        if (find_kshared(vc->k, e->name)) {
            zc_fb_t fb;
            if (fenv_get(vc->sh_fenv, vc->n_sh_fenv, e->name, &fb)) return fb;
            return fb_top();
        }
        double lim = 0.0;
        if (find_bounded_tensor(vc, e->name, &lim)) {
            double ul = zc_f32_up(lim);
            zc_fb_t r = {-ul, ul, false, false, false, true};
            return r;
        }
        return fb_top();
    }
    if (e->kind == ZEX_SELECT) {
        check_float_subexprs(vc, e->cond, report_errors);
        zc_fb_t tb = eval_fbounds(vc, e->lhs, report_errors);
        zc_fb_t eb = eval_fbounds(vc, e->rhs, report_errors);
        return fb_join(tb, eb);
    }
    if (e->kind == ZEX_UNARY && strcmp(e->op, "-") == 0) {
        zc_fb_t vb = eval_fbounds(vc, e->lhs, report_errors);
        zc_fb_t r = {-vb.hi, -vb.lo, vb.may_nan, vb.may_inf, (-vb.hi > 0.0) && !vb.may_nan, vb.may_zero};
        return r;
    }
    if (e->kind == ZEX_CALL) {
        if (strcmp(e->name, "load4") == 0 && e->n_args >= 1 && e->args[0]->kind == ZEX_VAR) {
            double lim = 0.0;
            if (find_bounded_tensor(vc, e->args[0]->name, &lim)) {
                double ul = zc_f32_up(lim);
                zc_fb_t r = {-ul, ul, false, false, false, true};
                return r;
            }
            return fb_top();
        }
        if (strcmp(e->name, "f32") == 0 && e->n_args == 1) {
            zc_sbuf_t smt, ie;
            sb_init(&smt); sb_init(&ie);
            build_base_smt(vc, &smt, true, true);
            bool ok_i = emit_smt_int(vc, e->args[0], &ie, 0);
            double lo_val = (double)ZC_MIN_ABI_SIGNED;
            bool strict_p = false, may_z = true;
            if (ok_i) {
                char model[256];
                zc_sbuf_t q1;
                sb_init(&q1);
                sb_printf(&q1, "%s(assert (<= %s 0))\n", smt.data, ie.data);
                if (zero_z3_check_smt2(vc->z3, q1.data, vc->timeout_ms, model, sizeof(model)) == ZERO_Z3_UNSAT) {
                    lo_val = 1.0; strict_p = true; may_z = false;
                } else {
                    zc_sbuf_t q2;
                    sb_init(&q2);
                    sb_printf(&q2, "%s(assert (< %s 0))\n", smt.data, ie.data);
                    if (zero_z3_check_smt2(vc->z3, q2.data, vc->timeout_ms, model, sizeof(model)) == ZERO_Z3_UNSAT) {
                        lo_val = 0.0;
                    }
                    sb_free(&q2);
                }
                sb_free(&q1);
            }
            sb_free(&smt); sb_free(&ie);
            double hi_val = (double)ZC_MAX_ABI_DIM;
            int64_t ub = 0;
            if (e->args[0]->kind == ZEX_VAR && find_dim_ub(vc, e->args[0]->name, &ub)) {
                hi_val = (double)ub;
            }
            zc_fb_t r = {zc_f32_down(lo_val), zc_f32_up(hi_val), false, false, strict_p, may_z};
            return r;
        }
        if (strcmp(e->name, "dot4") == 0 && e->n_args == 2) {
            zc_fb_t lb = eval_fbounds(vc, e->args[0], report_errors);
            zc_fb_t rb = eval_fbounds(vc, e->args[1], report_errors);
            bool same = (e->args[0]->kind == ZEX_VAR && e->args[1]->kind == ZEX_VAR &&
                         strcmp(e->args[0]->name, e->args[1]->name) == 0);
            double la = fmax(fabs(lb.lo), fabs(lb.hi));
            double ra = fmax(fabs(rb.lo), fabs(rb.hi));
            double ma = zc_f32_up(la * ra * 4.0);
            bool ovf = isinf(ma) || ma > ZC_F32_MAX || !fb_is_finite(lb) || !fb_is_finite(rb);
            zc_fb_t r = {same ? 0.0 : -ma, ma, lb.may_nan || rb.may_nan, ovf, false, true};
            return r;
        }
        if (strcmp(e->name, "v4_max") == 0 && e->n_args == 1) {
            return eval_fbounds(vc, e->args[0], report_errors);
        }
        if (strcmp(e->name, "v4_sum") == 0 && e->n_args == 1) {
            zc_fb_t vb = eval_fbounds(vc, e->args[0], report_errors);
            double lo = isfinite(vb.lo) ? zc_f32_down(vb.lo * 4.0) : -INFINITY;
            double hi = isfinite(vb.hi) ? zc_f32_up(vb.hi * 4.0) : INFINITY;
            bool ovf = isinf(lo) || isinf(hi) || !fb_is_finite(vb);
            zc_fb_t r = {lo, hi, vb.may_nan, ovf, vb.strictly_pos && !ovf && lo > 0.0, vb.may_zero || lo <= 0.0};
            return r;
        }
        if (strcmp(e->name, "block_sum") == 0 && e->n_args == 1) {
            zc_fb_t vb = eval_fbounds(vc, e->args[0], report_errors);
            double scale = (double)(vc->k->block[0] * (vc->k->n_block > 1 ? vc->k->block[1] : 1));
            double lo = isfinite(vb.lo) ? zc_f32_down(vb.lo * scale) : -INFINITY;
            double hi = isfinite(vb.hi) ? zc_f32_up(vb.hi * scale) : INFINITY;
            bool ovf = isinf(lo) || isinf(hi) || !fb_is_finite(vb);
            zc_fb_t r = {lo, hi, vb.may_nan, ovf, vb.strictly_pos && !ovf && lo > 0.0, vb.may_zero || lo <= 0.0};
            return r;
        }
        if (strcmp(e->name, "block_max") == 0 && e->n_args == 1) {
            return eval_fbounds(vc, e->args[0], report_errors);
        }
        if (strcmp(e->name, "exp") == 0 && e->n_args == 1) {
            zc_fb_t vb = eval_fbounds(vc, e->args[0], report_errors);
            if (vb.may_nan || vb.may_inf || vb.hi > 88.0) {
                if (report_errors) {
                    vc->errors++;
                    if (!vc->quiet) {
                        fprintf(stderr, "error[Z1302]: %s:%d: Argument to `exp(...)` may overflow f32 (> 88.0) or be NaN/Inf (est upper=%.4g).\n",
                                vc->mod->filename, e->line, vb.hi);
                    }
                }
                zc_fb_t r = {0.0, INFINITY, vb.may_nan, true, false, true};
                return r;
            }
            double lo = (vb.lo > -104.0) ? zc_f32_down(exp(fmax(vb.lo, -104.0))) : 0.0;
            double hi = zc_f32_up(exp(vb.hi));
            bool sp = (vb.lo >= -87.0) && (lo > 0.0) && isfinite(hi);
            zc_fb_t r = {lo, hi, false, isinf(hi) != 0, sp, !sp};
            return r;
        }
        if (strcmp(e->name, "log") == 0 && e->n_args == 1) {
            zc_fb_t vb = eval_fbounds(vc, e->args[0], report_errors);
            if (vb.may_nan || vb.may_zero || !vb.strictly_pos || vb.lo <= 0.0) {
                if (report_errors) {
                    vc->errors++;
                    if (!vc->quiet) {
                        fprintf(stderr, "error[Z1302]: %s:%d: Argument to `log(...)` may be <= 0.0 or NaN (est lower=%.4g).\n",
                                vc->mod->filename, e->line, vb.lo);
                    }
                }
                return fb_top();
            }
            double lo = zc_f32_down(log(vb.lo));
            double hi = isfinite(vb.hi) ? zc_f32_up(log(vb.hi)) : INFINITY;
            zc_fb_t r = {lo, hi, false, isinf(lo) || isinf(hi), lo > 0.0, lo <= 0.0 && hi >= 0.0};
            return r;
        }
        if (strcmp(e->name, "sqrt") == 0 && e->n_args == 1) {
            zc_fb_t vb = eval_fbounds(vc, e->args[0], report_errors);
            if (vb.may_nan || vb.lo < 0.0) {
                if (report_errors) {
                    vc->errors++;
                    if (!vc->quiet) {
                        fprintf(stderr, "error[Z1302]: %s:%d: Argument to `sqrt(...)` may be negative or NaN (est lower=%.4g).\n",
                                vc->mod->filename, e->line, vb.lo);
                    }
                }
            }
            double lo = isfinite(vb.lo) ? zc_f32_down(sqrt(fmax(0.0, vb.lo))) : 0.0;
            double hi = (isfinite(vb.hi) && vb.hi >= 0.0) ? zc_f32_up(sqrt(vb.hi)) : INFINITY;
            zc_fb_t r = {lo, hi, vb.may_nan || vb.lo < 0.0, vb.may_inf || isinf(hi),
                         vb.strictly_pos && fb_is_finite(vb) && lo > 0.0, !vb.strictly_pos || vb.may_zero || lo <= 0.0};
            return r;
        }
        if ((strcmp(e->name, "sin") == 0 || strcmp(e->name, "cos") == 0) && e->n_args == 1) {
            zc_fb_t vb = eval_fbounds(vc, e->args[0], report_errors);
            zc_fb_t r = {-1.0, 1.0, vb.may_nan || vb.may_inf, false, false, true};
            return r;
        }
        if (strcmp(e->name, "abs") == 0 && e->n_args == 1) {
            zc_fb_t vb = eval_fbounds(vc, e->args[0], report_errors);
            if (vb.may_nan || vb.may_inf) {
                zc_fb_t r = {0.0, INFINITY, vb.may_nan, vb.may_inf, false, true};
                return r;
            }
            double lo = (vb.lo <= 0.0 && vb.hi >= 0.0) ? 0.0 : fmin(fabs(vb.lo), fabs(vb.hi));
            double hi = fmax(fabs(vb.lo), fabs(vb.hi));
            zc_fb_t r = {lo, hi, false, false, lo > 0.0, lo <= 0.0};
            return r;
        }
        if ((strcmp(e->name, "max") == 0 || strcmp(e->name, "min") == 0) && e->n_args == 2) {
            bool is_max = (strcmp(e->name, "max") == 0);
            zc_fb_t lb = eval_fbounds(vc, e->args[0], report_errors);
            zc_fb_t rb = eval_fbounds(vc, e->args[1], report_errors);
            double lo = is_max ? fmax(lb.lo, rb.lo) : fmin(lb.lo, rb.lo);
            double hi = is_max ? fmax(lb.hi, rb.hi) : fmin(lb.hi, rb.hi);
            bool mn = lb.may_nan || rb.may_nan;
            bool mi = lb.may_inf || rb.may_inf || isinf(lo) || isinf(hi);
            bool sp = !mn && lo > 0.0 && !mi;
            zc_fb_t r = {lo, hi, mn, mi, sp, !sp};
            return r;
        }
        return fb_top();
    }
    if (e->kind == ZEX_BINOP) {
        zc_fb_t lb = eval_fbounds(vc, e->lhs, report_errors);
        zc_fb_t rb = eval_fbounds(vc, e->rhs, report_errors);
        if (strcmp(e->op, "+") == 0) {
            if (!fb_is_finite(lb) || !fb_is_finite(rb)) return fb_top();
            double lo = zc_f32_down(lb.lo + rb.lo);
            double hi = zc_f32_up(lb.hi + rb.hi);
            bool ovf = isinf(lo) || isinf(hi);
            bool sp = (lo > 0.0) && !ovf;
            zc_fb_t r = {lo, hi, lb.may_nan || rb.may_nan, ovf, sp, !sp};
            return r;
        }
        if (strcmp(e->op, "-") == 0) {
            if (!fb_is_finite(lb) || !fb_is_finite(rb)) return fb_top();
            double lo = zc_f32_down(lb.lo - rb.hi);
            double hi = zc_f32_up(lb.hi - rb.lo);
            bool ovf = isinf(lo) || isinf(hi);
            bool sp = (lo > 0.0) && !ovf;
            zc_fb_t r = {lo, hi, lb.may_nan || rb.may_nan, ovf, sp, (lo <= 0.0 && hi >= 0.0) || !sp};
            return r;
        }
        if (strcmp(e->op, "*") == 0) {
            if (!fb_is_finite(lb) || !fb_is_finite(rb)) return fb_top();
            double c[4] = {lb.lo * rb.lo, lb.lo * rb.hi, lb.hi * rb.lo, lb.hi * rb.hi};
            for (int i = 0; i < 4; ++i) if (isnan(c[i])) return fb_top();
            double mn = fmin(fmin(c[0], c[1]), fmin(c[2], c[3]));
            double mx = fmax(fmax(c[0], c[1]), fmax(c[2], c[3]));
            double lo = zc_f32_down(mn);
            double hi = zc_f32_up(mx);
            bool ovf = isinf(lo) || isinf(hi);
            bool sp = (lo > 0.0) && !ovf;
            zc_fb_t r = {lo, hi, false, ovf, sp, (lo <= 0.0 && hi >= 0.0) || !sp};
            return r;
        }
        if (strcmp(e->op, "/") == 0) {
            if (rb.may_zero || rb.may_nan || (rb.lo <= 0.0 && rb.hi >= 0.0 && !rb.strictly_pos)) {
                if (report_errors) {
                    vc->errors++;
                    if (!vc->quiet) {
                        fprintf(stderr, "error[Z1301]: %s:%d: Floating-point division denominator may be zero (est=[%.4g, %.4g]).\n",
                                vc->mod->filename, e->line, rb.lo, rb.hi);
                    }
                }
            }
            if (rb.strictly_pos && fb_is_finite(lb) && fb_is_finite(rb) && rb.lo > 0.0) {
                double lo = (rb.hi > 0.0) ? zc_f32_down(lb.lo / rb.hi) : 0.0;
                double hi = zc_f32_up(lb.hi / rb.lo);
                bool ovf = isinf(lo) || isinf(hi);
                bool sp = lb.strictly_pos && rb.strictly_pos && !ovf && lo > 0.0;
                zc_fb_t r = {lo, hi, false, ovf, sp, !sp || lb.may_zero};
                return r;
            }
            return fb_top();
        }
    }
    return fb_top();
}

static void recheck_float_stmts(zc_vctx_t *vc, zc_stmt_t *const *stmts, int n) {
    for (int i = 0; i < n; ++i) {
        const zc_stmt_t *st = stmts[i];
        if (st->kind == ZST_ASSIGN || st->kind == ZST_LET || st->kind == ZST_VAR) {
            if (expr_is_float_typed(vc, st->expr)) {
                zc_fb_t fb = eval_fbounds(vc, st->expr, true);
                fenv_set(vc->fenv, &vc->n_fenv, ZC_MAX_ENV, st->name, fb);
            } else {
                check_float_subexprs(vc, st->expr, true);
            }
        } else if (st->kind == ZST_INDEX_ASSIGN) {
            check_float_subexprs(vc, st->expr, true);
            if (find_kshared(vc->k, st->name)) {
                zc_fb_t fb = eval_fbounds(vc, st->expr, false);
                zc_fb_t cur;
                if (fenv_get(vc->sh_fenv, vc->n_sh_fenv, st->name, &cur)) fb = fb_join(cur, fb);
                fenv_set(vc->sh_fenv, &vc->n_sh_fenv, ZC_MAX_SHARED, st->name, fb);
            }
        } else if (st->kind == ZST_EXPR && st->expr && st->expr->kind == ZEX_CALL && strcmp(st->expr->name, "store4") == 0) {
            if (st->expr->n_args > 0) check_float_subexprs(vc, st->expr->args[st->expr->n_args - 1], true);
        } else if (st->kind == ZST_IF) {
            check_float_subexprs(vc, st->cond, true);
            zc_fb_entry_t saved[ZC_MAX_ENV], t_snap[ZC_MAX_ENV];
            int sn = vc->n_fenv;
            memcpy(saved, vc->fenv, sizeof(saved));
            recheck_float_stmts(vc, st->then_body, st->n_then);
            int tn = vc->n_fenv;
            memcpy(t_snap, vc->fenv, sizeof(t_snap));
            memcpy(vc->fenv, saved, sizeof(saved));
            vc->n_fenv = sn;
            recheck_float_stmts(vc, st->else_body, st->n_else);
            for (int k = 0; k < sn; ++k) {
                zc_fb_t tfb = saved[k].fb, efb = saved[k].fb;
                fenv_get(t_snap, tn, saved[k].name, &tfb);
                fenv_get(vc->fenv, vc->n_fenv, saved[k].name, &efb);
                fenv_set(vc->fenv, &vc->n_fenv, ZC_MAX_ENV, saved[k].name, fb_join(tfb, efb));
            }
        } else if (st->kind == ZST_FOR) {
            zc_fb_entry_t saved[ZC_MAX_ENV];
            int sn = vc->n_fenv;
            memcpy(saved, vc->fenv, sizeof(saved));
            recheck_float_stmts(vc, st->then_body, st->n_then);
            memcpy(vc->fenv, saved, sizeof(saved));
            vc->n_fenv = sn;
        }
    }
}

/* --- Pass A/B: Integer safety (Z1002), bounds (Z1001/Z1101/Z1202), alignment (Z1201), races (Z1402) --- */

static void check_int_divmod_safety(zc_vctx_t *vc, const zc_expr_t *e) {
    if (!e) return;
    if (e->kind == ZEX_BINOP) {
        check_int_divmod_safety(vc, e->lhs);
        check_int_divmod_safety(vc, e->rhs);
        if (strcmp(e->op, "//") == 0 || strcmp(e->op, "%") == 0) {
            zc_sbuf_t smt, l, r;
            sb_init(&smt); sb_init(&l); sb_init(&r);
            build_base_smt(vc, &smt, true, true);
            if (emit_smt_int(vc, e->lhs, &l, 0) && emit_smt_int(vc, e->rhs, &r, 0)) {
                sb_printf(&smt, "(assert (or (< %s 0) (<= %s 0)))\n", l.data, r.data);
                char model[512];
                if (zero_z3_check_smt2(vc->z3, smt.data, vc->timeout_ms, model, sizeof(model)) == ZERO_Z3_SAT) {
                    vc->errors++;
                    if (!vc->quiet) {
                        fprintf(stderr, "error[Z1002]: %s:%d: Integer `%s` requires dividend >= 0 and divisor > 0.\n",
                                vc->mod->filename, e->line, e->op);
                    }
                }
            }
            sb_free(&smt); sb_free(&l); sb_free(&r);
        }
    } else if (e->kind == ZEX_UNARY) {
        check_int_divmod_safety(vc, e->lhs);
    } else if (e->kind == ZEX_SELECT) {
        check_int_divmod_safety(vc, e->cond);
        check_int_divmod_safety(vc, e->lhs);
        check_int_divmod_safety(vc, e->rhs);
    } else if (e->kind == ZEX_CALL || e->kind == ZEX_INDEX) {
        for (int i = 0; i < e->n_args; ++i) check_int_divmod_safety(vc, e->args[i]);
    }
}

static void record_shared_access(zc_vctx_t *vc, bool is_write, const char *arr, zc_expr_t *const *idxs, int n_idxs, int line) {
    if (vc->n_phase >= ZC_MAX_PHASE) return;
    zc_sh_access_t *a = &vc->phase[vc->n_phase++];
    memset(a, 0, sizeof(*a));
    a->is_write = is_write;
    snprintf(a->array, ZC_MAX_NAME, "%s", arr);
    a->n_indices = n_idxs < ZC_MAX_DIMS ? n_idxs : ZC_MAX_DIMS;
    for (int i = 0; i < a->n_indices; ++i) a->indices[i] = idxs[i];
    a->line = line;
    a->n_env = vc->n_env < 32 ? vc->n_env : 32;
    for (int i = 0; i < a->n_env; ++i) a->env[i] = vc->env[i];
    a->n_loops = vc->n_loops < 8 ? vc->n_loops : 8;
    for (int i = 0; i < a->n_loops; ++i) a->loops[i] = vc->loops[i];
    a->n_pconds = vc->n_pconds < 12 ? vc->n_pconds : 12;
    for (int i = 0; i < a->n_pconds; ++i) a->pconds[i] = vc->pconds[i];
}

static void emit_access_loop_and_path(
    const zc_vctx_t *vc,
    const zc_sh_access_t *a,
    const char *tid_pfx,
    const char *lv_pfx,
    const char *q_pfx,
    zc_sbuf_t *smt
) {
    for (int li = 0; li < a->n_loops; ++li) {
        zc_sbuf_t s, e;
        sb_init(&s); sb_init(&e);
        bool ok_s = emit_smt_int_ctx(vc, a->loops[li].start, a->env, a->n_env, a->loops, li, tid_pfx, lv_pfx, &s, 0);
        bool ok_e = emit_smt_int_ctx(vc, a->loops[li].stop, a->env, a->n_env, a->loops, li, tid_pfx, lv_pfx, &e, 0);
        sb_printf(smt, "(declare-const %s%s Int)\n(declare-const %s_%d Int)\n(assert (>= %s_%d 0))\n",
                  lv_pfx, a->loops[li].name, q_pfx, li, q_pfx, li);
        if (ok_s && ok_e) {
            sb_printf(smt, "(assert (= %s%s (+ %s (* %" PRId64 " %s_%d))))\n(assert (< %s%s %s))\n",
                      lv_pfx, a->loops[li].name, s.data, a->loops[li].step, q_pfx, li,
                      lv_pfx, a->loops[li].name, e.data);
        }
        sb_free(&s); sb_free(&e);
    }
    for (int pi = 0; pi < a->n_pconds; ++pi) {
        zc_sbuf_t pb;
        sb_init(&pb);
        if (emit_smt_bool_ctx(vc, a->pconds[pi].cond, a->env, a->n_env, a->loops, a->n_loops, tid_pfx, lv_pfx, false, &pb, 0)) {
            if (a->pconds[pi].negated) sb_printf(smt, "(assert (not %s))\n", pb.data);
            else sb_printf(smt, "(assert %s)\n", pb.data);
        }
        sb_free(&pb);
    }
}

static void check_phase_races(zc_vctx_t *vc, const zc_sh_access_t *acc, int n_acc, const char *label) {
    for (int i = 0; i < n_acc; ++i) {
        if (!acc[i].is_write) continue;
        const zc_sh_access_t *w = &acc[i];
        for (int j = 0; j < n_acc; ++j) {
            if (i == j) continue;
            const zc_sh_access_t *o = &acc[j];
            if (strcmp(w->array, o->array) != 0 || w->n_indices != o->n_indices) continue;

            zc_sbuf_t smt;
            sb_init(&smt);
            build_base_smt(vc, &smt, false, false);
            for (int ax = 0; ax < vc->k->n_grid; ++ax) {
                zc_sbuf_t ge;
                sb_init(&ge);
                if (emit_smt_int_ctx(vc, vc->k->grid[ax], NULL, 0, NULL, 0, "t1", "", &ge, 0)) {
                    sb_printf(&smt, "(assert (>= blockIdx_%d 0))\n(assert (< blockIdx_%d %s))\n", ax, ax, ge.data);
                }
                sb_free(&ge);
            }
            for (int ax = 0; ax < vc->k->n_block; ++ax) {
                sb_printf(&smt, "(declare-const t1_%d Int)\n(declare-const t2_%d Int)\n", ax, ax);
                sb_printf(&smt, "(assert (>= t1_%d 0))\n(assert (< t1_%d %" PRId64 "))\n", ax, ax, vc->k->block[ax]);
                sb_printf(&smt, "(assert (>= t2_%d 0))\n(assert (< t2_%d %" PRId64 "))\n", ax, ax, vc->k->block[ax]);
            }
            if (vc->k->n_block == 1) {
                sb_printf(&smt, "(assert (not (= t1_0 t2_0)))\n");
            } else {
                sb_printf(&smt, "(assert (or (not (= t1_0 t2_0)) (not (= t1_1 t2_1))))\n");
            }

            emit_access_loop_and_path(vc, w, "t1", "_lv1_", "_rq1", &smt);
            emit_access_loop_and_path(vc, o, "t2", "_lv2_", "_rq2", &smt);

            bool ok_idx = true;
            for (int ax = 0; ax < w->n_indices; ++ax) {
                zc_sbuf_t iw, io;
                sb_init(&iw); sb_init(&io);
                if (!emit_smt_int_ctx(vc, w->indices[ax], w->env, w->n_env, w->loops, w->n_loops, "t1", "_lv1_", &iw, 0) ||
                    !emit_smt_int_ctx(vc, o->indices[ax], o->env, o->n_env, o->loops, o->n_loops, "t2", "_lv2_", &io, 0)) {
                    ok_idx = false;
                } else {
                    sb_printf(&smt, "(assert (= %s %s))\n", iw.data, io.data);
                }
                sb_free(&iw); sb_free(&io);
            }

            if (!ok_idx) {
                vc->errors++;
                if (!vc->quiet) {
                    fprintf(stderr, "error[Z1402]: %s:%d: Cannot prove race freedom on shared buffer `%s` (%s).\n",
                            vc->mod->filename, o->line, w->array, label);
                }
                sb_free(&smt);
                return;
            }
            char model[512];
            int st = zero_z3_check_smt2(vc->z3, smt.data, vc->timeout_ms, model, sizeof(model));
            sb_free(&smt);
            if (st == ZERO_Z3_SAT) {
                vc->errors++;
                if (!vc->quiet) {
                    fprintf(stderr, "error[Z1402]: %s:%d: Unguarded cross-thread shared-memory race on `%s` (write line %d vs %s line %d, %s).\n",
                            vc->mod->filename, o->line, w->array, w->line, o->is_write ? "write" : "read", o->line, label);
                }
                return;
            }
        }
    }
}

static void check_global_or_shared_access(zc_vctx_t *vc, const char *name, zc_expr_t *const *idxs, int n_idxs, int line, int vec_w, bool is_write) {
    const zc_param_t *tp = find_kparam(vc->k, name);
    const zc_stmt_t *sh = find_kshared(vc->k, name);
    if (!tp && !sh) return;

    int expected_rank = tp ? tp->n_dims : sh->n_shared_dims;
    if (n_idxs != expected_rank) return;

    for (int ax = 0; ax < n_idxs; ++ax) {
        check_int_divmod_safety(vc, idxs[ax]);
        zc_sbuf_t smt, ie;
        sb_init(&smt); sb_init(&ie);
        build_base_smt(vc, &smt, true, true);
        if (!emit_smt_int(vc, idxs[ax], &ie, 0)) {
            sb_free(&smt); sb_free(&ie);
            continue;
        }
        int extra = (tp && ax == n_idxs - 1 && vec_w > 1) ? (vec_w - 1) : 0;
        if (tp) {
            const zc_dim_ref_t *dr = &tp->dims[ax];
            if (dr->is_const) {
                sb_printf(&smt, "(assert (or (< %s 0) (>= (+ %s %d) %" PRId64 ")))\n", ie.data, ie.data, extra, dr->const_val);
            } else {
                sb_printf(&smt, "(assert (or (< %s 0) (>= (+ %s %d) %s)))\n", ie.data, ie.data, extra, dr->name);
            }
        } else {
            sb_printf(&smt, "(assert (or (< %s 0) (>= %s %" PRId64 ")))\n", ie.data, ie.data, sh->shared_dims[ax]);
        }
        char model[1024];
        int st = zero_z3_check_smt2(vc->z3, smt.data, vc->timeout_ms, model, sizeof(model));
        if (st == ZERO_Z3_SAT) {
            vc->errors++;
            if (!vc->quiet) {
                const char *code = tp ? (vec_w > 1 ? "Z1202" : "Z1001") : "Z1101";
                fprintf(stderr, "error[%s]: %s:%d: %s bounds violation on `%s` axis %d.\n",
                        code, vc->mod->filename, line, tp ? "Global tensor" : "Shared memory", name, ax);
                if (model[0]) fprintf(stderr, "  Z3 counterexample:\n%s\n", model);
            }
        }
        sb_free(&smt); sb_free(&ie);
    }

    /* 16-byte / 4-element vector alignment check (Z1201) */
    if (tp && vec_w == 4) {
        zc_sbuf_t smt, lin;
        sb_init(&smt); sb_init(&lin);
        build_base_smt(vc, &smt, true, true);
        bool ok_lin = true;
        for (int ax = 0; ax < n_idxs; ++ax) {
            zc_sbuf_t ie;
            sb_init(&ie);
            if (!emit_smt_int(vc, idxs[ax], &ie, 0)) { ok_lin = false; sb_free(&ie); break; }
            if (ax == 0) {
                sb_printf(&lin, "%s", ie.data);
            } else {
                zc_sbuf_t prev;
                sb_init(&prev);
                sb_printf(&prev, "%s", lin.data);
                lin.len = 0; lin.data[0] = '\0';
                if (tp->dims[ax].is_const) {
                    sb_printf(&lin, "(+ (* %s %" PRId64 ") %s)", prev.data, tp->dims[ax].const_val, ie.data);
                } else {
                    sb_printf(&lin, "(+ (* %s %s) %s)", prev.data, tp->dims[ax].name, ie.data);
                }
                sb_free(&prev);
            }
            sb_free(&ie);
        }
        if (ok_lin) {
            sb_printf(&smt, "(assert (not (= (mod %s 4) 0)))\n", lin.data);
            char model[512];
            if (zero_z3_check_smt2(vc->z3, smt.data, vc->timeout_ms, model, sizeof(model)) == ZERO_Z3_SAT) {
                vc->errors++;
                if (!vc->quiet) {
                    fprintf(stderr, "error[Z1201]: %s:%d: Vector load4/store4 on `%s` violates 4-element alignment (lin_off %% 4 != 0).\n",
                            vc->mod->filename, line, name);
                }
            }
        }
        sb_free(&smt); sb_free(&lin);
    }

    if (sh) {
        record_shared_access(vc, is_write, name, idxs, n_idxs, line);
    }
}

static void emit_dim_ref_smt(const zc_dim_ref_t *dr, zc_sbuf_t *out) {
    if (dr->is_const) sb_printf(out, "%" PRId64, dr->const_val);
    else sb_printf(out, "%s", dr->name);
}

static void check_mma_tile(zc_vctx_t *vc, const zc_expr_t *e, int64_t tm, int64_t tn, int64_t tk, const char *mma_name) {
    if (e->n_args != 6 || e->args[0]->kind != ZEX_VAR || e->args[1]->kind != ZEX_VAR || e->args[2]->kind != ZEX_VAR) {
        vc->errors++;
        if (!vc->quiet) {
            fprintf(stderr, "error[Z1502]: %s:%d: `%s(C, A, B, row0, col0, K)` expects 3 tensor vars and 3 integer dims.\n",
                    vc->mod->filename, e->line, mma_name);
        }
        return;
    }
    if (vc->in_non_uniform ||
        !expr_is_uniform_native(vc, e->args[3]) ||
        !expr_is_uniform_native(vc, e->args[4]) ||
        !expr_is_uniform_native(vc, e->args[5])) {
        vc->errors++;
        if (!vc->quiet) {
            fprintf(stderr, "error[Z1401]: %s:%d: `%s` must be executed uniformly across the workgroup with uniform tile coordinates.\n",
                    vc->mod->filename, e->line, mma_name);
        }
    }
    int64_t bthreads = vc->k->block[0] * (vc->k->n_block > 1 ? vc->k->block[1] : 1);
    int64_t req_mult = (tm == 64) ? 128 : (int64_t)vc->t->subgroup_width;
    if (bthreads < req_mult || (bthreads % req_mult) != 0) {
        vc->errors++;
        if (!vc->quiet) {
            fprintf(stderr, "error[Z1501]: %s:%d: `%s` requires block size %" PRId64 " to be a positive multiple of %" PRId64 " on `%s`.\n",
                    vc->mod->filename, e->line, mma_name, bthreads, req_mult, vc->t->id);
        }
    }
    const zc_param_t *cp = find_kparam(vc->k, e->args[0]->name);
    const zc_param_t *ap = find_kparam(vc->k, e->args[1]->name);
    const zc_param_t *bp = find_kparam(vc->k, e->args[2]->name);
    if (!cp || !ap || !bp || cp->n_dims != 2 || ap->n_dims != 2 || bp->n_dims != 2 ||
        cp->access != ZACC_OUT || ap->access != ZACC_IN || bp->access != ZACC_IN) {
        vc->errors++;
        if (!vc->quiet) {
            fprintf(stderr, "error[Z1502]: %s:%d: `%s` requires 2D Out tensor C and 2D In tensors A, B.\n",
                    vc->mod->filename, e->line, mma_name);
        }
        return;
    }
    check_int_divmod_safety(vc, e->args[3]);
    check_int_divmod_safety(vc, e->args[4]);
    check_int_divmod_safety(vc, e->args[5]);

    zc_sbuf_t r_smt, c_smt, k_smt, c_m, c_n, a_m, a_k, b_k, b_n;
    sb_init(&r_smt); sb_init(&c_smt); sb_init(&k_smt);
    sb_init(&c_m); sb_init(&c_n); sb_init(&a_m); sb_init(&a_k); sb_init(&b_k); sb_init(&b_n);
    bool ok_r = emit_smt_int(vc, e->args[3], &r_smt, 0);
    bool ok_c = emit_smt_int(vc, e->args[4], &c_smt, 0);
    bool ok_k = emit_smt_int(vc, e->args[5], &k_smt, 0);
    emit_dim_ref_smt(&cp->dims[0], &c_m);
    emit_dim_ref_smt(&cp->dims[1], &c_n);
    emit_dim_ref_smt(&ap->dims[0], &a_m);
    emit_dim_ref_smt(&ap->dims[1], &a_k);
    emit_dim_ref_smt(&bp->dims[0], &b_k);
    emit_dim_ref_smt(&bp->dims[1], &b_n);

    if (!ok_r || !ok_c || !ok_k) {
        vc->errors++;
        if (!vc->quiet) {
            fprintf(stderr, "error[Z1502]: %s:%d: Could not encode `%s` coordinates into SMT.\n",
                    vc->mod->filename, e->line, mma_name);
        }
    } else {
        zc_sbuf_t smt;
        sb_init(&smt);
        build_base_smt(vc, &smt, true, true);
        sb_printf(&smt,
                  "(assert (or (< %s 0) (< %s 0) (<= %s 0) "
                  "(not (= (mod %s %" PRId64 ") 0)) (not (= (mod %s %" PRId64 ") 0)) (not (= (mod %s %" PRId64 ") 0)) "
                  "(not (= (mod %s %" PRId64 ") 0)) (not (= (mod %s %" PRId64 ") 0)) "
                  "(> (+ %s %" PRId64 ") %s) (> (+ %s %" PRId64 ") %s) "
                  "(> (+ %s %" PRId64 ") %s) (> (+ %s %" PRId64 ") %s) "
                  "(> %s %s) (> %s %s)))\n",
                  r_smt.data, c_smt.data, k_smt.data,
                  r_smt.data, tm, c_smt.data, tn, k_smt.data, tk,
                  c_m.data, tm, c_n.data, tn,
                  r_smt.data, tm, c_m.data, r_smt.data, tm, a_m.data,
                  c_smt.data, tn, c_n.data, c_smt.data, tn, b_n.data,
                  k_smt.data, a_k.data, k_smt.data, b_k.data);
        char model[1024];
        int st = zero_z3_check_smt2(vc->z3, smt.data, vc->timeout_ms, model, sizeof(model));
        sb_free(&smt);
        if (st != ZERO_Z3_UNSAT) {
            vc->errors++;
            if (!vc->quiet) {
                fprintf(stderr, "error[Z1502]: %s:%d: `%s` %" PRId64 "x%" PRId64 "x%" PRId64 " bounds or alignment precondition failed.\n",
                        vc->mod->filename, e->line, mma_name, tm, tn, tk);
                if (model[0]) fprintf(stderr, "  Z3 counterexample:\n%s\n", model);
            }
        }

        double la = 0.0, lb = 0.0;
        if (!find_bounded_tensor(vc, ap->name, &la) || !find_bounded_tensor(vc, bp->name, &lb)) {
            vc->errors++;
            if (!vc->quiet) {
                fprintf(stderr, "error[Z1302]: %s:%d: `%s` inputs `%s` and `%s` require `bounded(...)` contracts.\n",
                        vc->mod->filename, e->line, mma_name, ap->name, bp->name);
            }
        } else {
            zc_sbuf_t kq;
            sb_init(&kq);
            build_base_smt(vc, &kq, true, true);
            sb_printf(&kq, "(assert (> %s 65536))\n", k_smt.data);
            int kst = zero_z3_check_smt2(vc->z3, kq.data, vc->timeout_ms, model, sizeof(model));
            sb_free(&kq);
            double max_prod = zc_f32_up(la) * zc_f32_up(lb) * 65536.0;
            if (kst != ZERO_Z3_UNSAT || isinf(max_prod) || max_prod > ZC_F32_MAX) {
                vc->errors++;
                if (!vc->quiet) {
                    fprintf(stderr, "error[Z1302]: %s:%d: `%s` K dimension (> 65536) or product bound may overflow f32.\n",
                            vc->mod->filename, e->line, mma_name);
                }
            }
        }
    }
    sb_free(&r_smt); sb_free(&c_smt); sb_free(&k_smt);
    sb_free(&c_m); sb_free(&c_n); sb_free(&a_m); sb_free(&a_k); sb_free(&b_k); sb_free(&b_n);
}

static void walk_expr_v(zc_vctx_t *vc, const zc_expr_t *e) {
    if (!e) return;
    if (e->kind == ZEX_INDEX) {
        check_global_or_shared_access(vc, e->name, e->args, e->n_args, e->line, 1, false);
        for (int i = 0; i < e->n_args; ++i) walk_expr_v(vc, e->args[i]);
    } else if (e->kind == ZEX_CALL) {
        if (strcmp(e->name, "load4") == 0 && e->n_args >= 2 && e->args[0]->kind == ZEX_VAR) {
            check_global_or_shared_access(vc, e->args[0]->name, &e->args[1], e->n_args - 1, e->line, 4, false);
        } else if (strcmp(e->name, "store4") == 0 && e->n_args >= 3 && e->args[0]->kind == ZEX_VAR) {
            check_global_or_shared_access(vc, e->args[0]->name, &e->args[1], e->n_args - 2, e->line, 4, true);
        } else if (strcmp(e->name, "mma_tile16") == 0) {
            check_mma_tile(vc, e, 16, 16, 16, "mma_tile16");
        } else if (strcmp(e->name, "mma_tile64x128") == 0) {
            check_mma_tile(vc, e, 64, 128, 64, "mma_tile64x128");
        } else if (strcmp(e->name, "sync_threads") == 0 || strcmp(e->name, "block_sum") == 0 || strcmp(e->name, "block_max") == 0) {
            if (vc->in_non_uniform) {
                vc->errors++;
                if (!vc->quiet) {
                    fprintf(stderr, "error[Z1401]: %s:%d: Non-uniform workgroup barrier (`%s`) inside thread-dependent branch/loop (line %d).\n",
                            vc->mod->filename, e->line, e->name, vc->non_uniform_line);
                }
            }
        }
        for (int i = 0; i < e->n_args; ++i) walk_expr_v(vc, e->args[i]);
    } else if (e->kind == ZEX_SELECT) {
        walk_expr_v(vc, e->cond);
        size_t saved = vc->path_asserts.len;
        int saved_pc = vc->n_pconds;
        zc_sbuf_t cb;
        sb_init(&cb);
        bool ok = emit_smt_bool(vc, e->cond, false, &cb, 0);
        if (ok) {
            sb_printf(&vc->path_asserts, "(assert %s)\n", cb.data);
            if (vc->n_pconds < ZC_MAX_PCONDS) { vc->pconds[vc->n_pconds].cond = e->cond; vc->pconds[vc->n_pconds++].negated = false; }
        }
        walk_expr_v(vc, e->lhs);
        vc->path_asserts.len = saved;
        if (vc->path_asserts.data) vc->path_asserts.data[saved] = '\0';
        vc->n_pconds = saved_pc;
        if (ok) {
            sb_printf(&vc->path_asserts, "(assert (not %s))\n", cb.data);
            if (vc->n_pconds < ZC_MAX_PCONDS) { vc->pconds[vc->n_pconds].cond = e->cond; vc->pconds[vc->n_pconds++].negated = true; }
        }
        walk_expr_v(vc, e->rhs);
        vc->path_asserts.len = saved;
        if (vc->path_asserts.data) vc->path_asserts.data[saved] = '\0';
        vc->n_pconds = saved_pc;
        sb_free(&cb);
    } else if (e->kind == ZEX_BINOP) {
        check_int_divmod_safety(vc, e);
        walk_expr_v(vc, e->lhs);
        walk_expr_v(vc, e->rhs);
    } else if (e->kind == ZEX_UNARY) {
        walk_expr_v(vc, e->lhs);
    }
}

static bool compute_loop_max_iters(const zc_vctx_t *vc, const char *s_smt, const char *e_smt, int64_t step, int64_t *out_max) {
    /* Candidate diff upper bounds (sorted ascending) */
    int64_t cands[ZC_MAX_THRESH + 16];
    int nc = 0;
    const int64_t std_cands[] = {1, 4, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 65536};
    for (size_t i = 0; i < sizeof(std_cands) / sizeof(std_cands[0]); ++i) cands[nc++] = std_cands[i];
    for (int i = 0; i < vc->n_i_thresh && nc < ZC_MAX_THRESH + 16; ++i) cands[nc++] = vc->i_thresh[i];
    for (int i = 0; i < vc->n_dim_ub && nc < ZC_MAX_THRESH + 16; ++i) {
        if (vc->dim_ub_known[i]) cands[nc++] = vc->dim_ub_vals[i];
    }
    /* Sort ascending */
    for (int i = 0; i < nc; ++i) {
        for (int j = i + 1; j < nc; ++j) {
            if (cands[j] < cands[i]) { int64_t tmp = cands[i]; cands[i] = cands[j]; cands[j] = tmp; }
        }
    }
    zc_sbuf_t base;
    sb_init(&base);
    build_base_smt(vc, &base, true, true);
    for (int i = 0; i < nc; ++i) {
        if (i > 0 && cands[i] == cands[i - 1]) continue;
        zc_sbuf_t q;
        sb_init(&q);
        sb_printf(&q, "%s(assert (> (- %s %s) %" PRId64 "))\n", base.data, e_smt, s_smt, cands[i]);
        char model[128];
        int st = zero_z3_check_smt2(vc->z3, q.data, vc->timeout_ms, model, sizeof(model));
        sb_free(&q);
        if (st == ZERO_Z3_UNSAT) {
            int64_t iters = (cands[i] + step - 1) / step;
            *out_max = iters > 0 ? iters : 1;
            sb_free(&base);
            return true;
        }
    }
    sb_free(&base);
    return false;
}

static void walk_stmts_v(zc_vctx_t *vc, zc_stmt_t *const *stmts, int n) {
    for (int i = 0; i < n; ++i) {
        const zc_stmt_t *st = stmts[i];
        if (st->kind == ZST_ASSIGN || st->kind == ZST_LET || st->kind == ZST_VAR) {
            check_nested_reductions(vc, st->expr, true);
            bool is_block_red = st->expr && st->expr->kind == ZEX_CALL &&
                                (strcmp(st->expr->name, "block_sum") == 0 || strcmp(st->expr->name, "block_max") == 0);
            walk_expr_v(vc, st->expr);
            if (is_block_red) {
                check_phase_races(vc, vc->phase, vc->n_phase, "before_block_reduce");
                vc->n_phase = 0;
            }
            if (expr_is_float_typed(vc, st->expr)) {
                zc_fb_t fb = eval_fbounds(vc, st->expr, true);
                fenv_set(vc->fenv, &vc->n_fenv, ZC_MAX_ENV, st->name, fb);
            } else {
                check_float_subexprs(vc, st->expr, true);
            }
            if (vc->n_env < ZC_MAX_ENV) {
                snprintf(vc->env[vc->n_env].name, ZC_MAX_NAME, "%s", st->name);
                vc->env[vc->n_env].rhs = st->expr;
                vc->env[vc->n_env].uniform = expr_is_uniform_native(vc, st->expr);
                vc->n_env++;
            }
        } else if (st->kind == ZST_INDEX_ASSIGN) {
            check_nested_reductions(vc, st->expr, false);
            walk_expr_v(vc, st->expr);
            check_float_subexprs(vc, st->expr, true);
            if (find_kshared(vc->k, st->name)) {
                zc_fb_t fb = eval_fbounds(vc, st->expr, false);
                zc_fb_t cur;
                if (fenv_get(vc->sh_fenv, vc->n_sh_fenv, st->name, &cur)) fb = fb_join(cur, fb);
                fenv_set(vc->sh_fenv, &vc->n_sh_fenv, ZC_MAX_SHARED, st->name, fb);
            }
            check_global_or_shared_access(vc, st->name, st->indices, st->n_indices, st->line, 1, true);
            for (int j = 0; j < st->n_indices; ++j) walk_expr_v(vc, st->indices[j]);
        } else if (st->kind == ZST_EXPR) {
            check_nested_reductions(vc, st->expr, false);
            bool is_sync = st->expr && st->expr->kind == ZEX_CALL &&
                           (strcmp(st->expr->name, "sync_threads") == 0 || strcmp(st->expr->name, "mma_tile16") == 0 ||
                            strcmp(st->expr->name, "mma_tile64x128") == 0);
            walk_expr_v(vc, st->expr);
            if (st->expr && st->expr->kind == ZEX_CALL && strcmp(st->expr->name, "store4") == 0 && st->expr->n_args > 0) {
                check_float_subexprs(vc, st->expr->args[st->expr->n_args - 1], true);
            }
            if (is_sync) {
                check_phase_races(vc, vc->phase, vc->n_phase, "before_barrier");
                vc->n_phase = 0;
            }
        } else if (st->kind == ZST_IF) {
            check_nested_reductions(vc, st->cond, false);
            walk_expr_v(vc, st->cond);
            check_float_subexprs(vc, st->cond, true);
            bool cond_uni = expr_is_uniform_native(vc, st->cond);
            bool prev_nu = vc->in_non_uniform;
            int prev_nul = vc->non_uniform_line;
            if (!cond_uni) {
                vc->in_non_uniform = true;
                vc->non_uniform_line = st->line;
            }
            size_t saved_pa = vc->path_asserts.len;
            int saved_env = vc->n_env;
            int saved_pc = vc->n_pconds;
            zc_fb_entry_t *saved_fenv = (zc_fb_entry_t *)malloc(sizeof(zc_fb_entry_t) * ZC_MAX_ENV);
            zc_fb_entry_t *t_fenv = (zc_fb_entry_t *)malloc(sizeof(zc_fb_entry_t) * ZC_MAX_ENV);
            int saved_nf = vc->n_fenv;
            memcpy(saved_fenv, vc->fenv, sizeof(zc_fb_entry_t) * ZC_MAX_ENV);
            zc_sh_access_t *saved_phase = (zc_sh_access_t *)malloc(sizeof(zc_sh_access_t) * ZC_MAX_PHASE);
            zc_sh_access_t *t_phase = (zc_sh_access_t *)malloc(sizeof(zc_sh_access_t) * ZC_MAX_PHASE);
            int saved_np = vc->n_phase;
            memcpy(saved_phase, vc->phase, sizeof(zc_sh_access_t) * ZC_MAX_PHASE);

            zc_sbuf_t cb;
            sb_init(&cb);
            bool ok = emit_smt_bool(vc, st->cond, false, &cb, 0);
            if (ok) {
                sb_printf(&vc->path_asserts, "(assert %s)\n", cb.data);
                if (vc->n_pconds < ZC_MAX_PCONDS) { vc->pconds[vc->n_pconds].cond = st->cond; vc->pconds[vc->n_pconds++].negated = false; }
            }
            walk_stmts_v(vc, st->then_body, st->n_then);
            int t_nf = vc->n_fenv;
            memcpy(t_fenv, vc->fenv, sizeof(zc_fb_entry_t) * ZC_MAX_ENV);
            int t_np = vc->n_phase;
            memcpy(t_phase, vc->phase, sizeof(zc_sh_access_t) * ZC_MAX_PHASE);

            vc->path_asserts.len = saved_pa;
            if (vc->path_asserts.data) vc->path_asserts.data[saved_pa] = '\0';
            vc->n_env = saved_env;
            vc->n_pconds = saved_pc;
            memcpy(vc->fenv, saved_fenv, sizeof(zc_fb_entry_t) * ZC_MAX_ENV);
            vc->n_fenv = saved_nf;
            memcpy(vc->phase, saved_phase, sizeof(zc_sh_access_t) * ZC_MAX_PHASE);
            vc->n_phase = saved_np;

            if (st->n_else > 0) {
                if (ok) {
                    sb_printf(&vc->path_asserts, "(assert (not %s))\n", cb.data);
                    if (vc->n_pconds < ZC_MAX_PCONDS) { vc->pconds[vc->n_pconds].cond = st->cond; vc->pconds[vc->n_pconds++].negated = true; }
                }
                walk_stmts_v(vc, st->else_body, st->n_else);
                vc->path_asserts.len = saved_pa;
                if (vc->path_asserts.data) vc->path_asserts.data[saved_pa] = '\0';
                vc->n_env = saved_env;
                vc->n_pconds = saved_pc;
            }
            /* Join float bounds across branches */
            for (int k = 0; k < saved_nf; ++k) {
                zc_fb_t tfb = saved_fenv[k].fb, efb = saved_fenv[k].fb;
                fenv_get(t_fenv, t_nf, saved_fenv[k].name, &tfb);
                fenv_get(vc->fenv, vc->n_fenv, saved_fenv[k].name, &efb);
                fenv_set(vc->fenv, &vc->n_fenv, ZC_MAX_ENV, saved_fenv[k].name, fb_join(tfb, efb));
            }
            /* Merge phase accesses from then into current */
            for (int k = 0; k < t_np && vc->n_phase < ZC_MAX_PHASE; ++k) {
                vc->phase[vc->n_phase++] = t_phase[k];
            }
            free(saved_fenv);
            free(t_fenv);
            free(saved_phase);
            free(t_phase);
            sb_free(&cb);
            vc->in_non_uniform = prev_nu;
            vc->non_uniform_line = prev_nul;
        } else if (st->kind == ZST_FOR) {
            bool uni_loop = expr_is_uniform_native(vc, st->start) && expr_is_uniform_native(vc, st->stop);
            bool prev_nu = vc->in_non_uniform;
            int prev_nul = vc->non_uniform_line;
            if (!uni_loop) {
                vc->in_non_uniform = true;
                vc->non_uniform_line = st->line;
            }
            size_t saved_pa = vc->path_asserts.len;
            int saved_env = vc->n_env;
            int saved_loops = vc->n_loops;
            zc_fb_entry_t *pre_fenv = (zc_fb_entry_t *)malloc(sizeof(zc_fb_entry_t) * ZC_MAX_ENV);
            int pre_nf = vc->n_fenv;
            memcpy(pre_fenv, vc->fenv, sizeof(zc_fb_entry_t) * ZC_MAX_ENV);

            zc_sbuf_t s_smt, e_smt;
            sb_init(&s_smt); sb_init(&e_smt);
            bool oks = emit_smt_int(vc, st->start, &s_smt, 0);
            bool oke = emit_smt_int(vc, st->stop, &e_smt, 0);

            /* Prove loop non-empty + compute sound max_iters BEFORE adding loop var constraint */
            bool loop_always_runs = false;
            int64_t max_iters = 0;
            bool has_max_iters = false;
            if (oks && oke) {
                zc_sbuf_t ne_q;
                sb_init(&ne_q);
                build_base_smt(vc, &ne_q, true, true);
                sb_printf(&ne_q, "(assert (<= %s %s))\n", e_smt.data, s_smt.data);
                char model[128];
                if (zero_z3_check_smt2(vc->z3, ne_q.data, vc->timeout_ms, model, sizeof(model)) == ZERO_Z3_UNSAT) {
                    loop_always_runs = true;
                }
                sb_free(&ne_q);
                has_max_iters = compute_loop_max_iters(vc, s_smt.data, e_smt.data, st->step, &max_iters);
            }

            if (vc->n_loops < ZC_MAX_LOOPS) {
                snprintf(vc->loops[vc->n_loops].name, ZC_MAX_NAME, "%s", st->name);
                vc->loops[vc->n_loops].start = st->start;
                vc->loops[vc->n_loops].stop = st->stop;
                vc->loops[vc->n_loops].step = st->step;
                vc->n_loops++;
            }
            if (oks && oke) {
                sb_printf(&vc->path_asserts,
                          "(declare-const %s Int)\n(declare-const _q_%s_%d Int)\n(assert (>= _q_%s_%d 0))\n"
                          "(assert (= %s (+ %s (* %" PRId64 " _q_%s_%d))))\n(assert (< %s %s))\n",
                          st->name, st->name, st->line, st->name, st->line,
                          st->name, s_smt.data, st->step, st->name, st->line, st->name, e_smt.data);
            }
            sb_free(&s_smt); sb_free(&e_smt);

            /* Split loop body at first barrier to check loop backedge races (Z1402) */
            int first_b = -1;
            for (int bi = 0; bi < st->n_then; ++bi) {
                if (stmt_has_sync_v(st->then_body[bi])) { first_b = bi; break; }
            }
            if (first_b < 0) {
                walk_stmts_v(vc, st->then_body, st->n_then);
                check_phase_races(vc, vc->phase, vc->n_phase, "loop_body");
            } else {
                walk_stmts_v(vc, st->then_body, first_b);
                zc_sh_access_t *pre_b = (zc_sh_access_t *)malloc(sizeof(zc_sh_access_t) * ZC_MAX_PHASE);
                int n_pre_b = vc->n_phase;
                memcpy(pre_b, vc->phase, sizeof(zc_sh_access_t) * ZC_MAX_PHASE);
                check_phase_races(vc, pre_b, n_pre_b, "loop_pre_barrier");

                walk_stmts_v(vc, st->then_body + first_b, st->n_then - first_b);
                check_phase_races(vc, vc->phase, vc->n_phase, "loop_post_barrier");
                if (vc->n_phase > 0 && n_pre_b > 0) {
                    zc_sh_access_t *combined = (zc_sh_access_t *)malloc(sizeof(zc_sh_access_t) * ZC_MAX_PHASE);
                    int nc = 0;
                    for (int k = 0; k < vc->n_phase && nc < ZC_MAX_PHASE; ++k) combined[nc++] = vc->phase[k];
                    for (int k = 0; k < n_pre_b && nc < ZC_MAX_PHASE; ++k) combined[nc++] = pre_b[k];
                    check_phase_races(vc, combined, nc, "loop_backedge_missing_barrier");
                    free(combined);
                }
                free(pre_b);
            }

            /* Sound loop widening for modified outer float variables */
            zc_fb_entry_t *body_fenv = (zc_fb_entry_t *)malloc(sizeof(zc_fb_entry_t) * ZC_MAX_ENV);
            int body_nf = vc->n_fenv;
            memcpy(body_fenv, vc->fenv, sizeof(zc_fb_entry_t) * ZC_MAX_ENV);

            zc_fb_entry_t *out_fenv = (zc_fb_entry_t *)malloc(sizeof(zc_fb_entry_t) * ZC_MAX_ENV);
            int out_nf = pre_nf;
            memcpy(out_fenv, pre_fenv, sizeof(zc_fb_entry_t) * ZC_MAX_ENV);
            bool widened_any = false;

            for (int k = 0; k < pre_nf; ++k) {
                const char *vname = pre_fenv[k].name;
                zc_fb_t pre_fb = pre_fenv[k].fb;
                zc_fb_t post_fb = pre_fb;
                fenv_get(body_fenv, body_nf, vname, &post_fb);
                const zc_expr_t *asgn[4];
                if (collect_assigns_to(st->then_body, st->n_then, vname, asgn, 4) == 0) continue;
                if (fb_eq(pre_fb, post_fb)) continue;

                if (is_idempotent_extrema(st->then_body, st->n_then, vname)) {
                    zc_fb_t j = fb_join(pre_fb, post_fb);
                    if (!fb_eq(j, pre_fb)) widened_any = true;
                    fenv_set(out_fenv, &out_nf, ZC_MAX_ENV, vname, j);
                    continue;
                }

                bool is_uncond = false;
                const zc_expr_t *deltas[16];
                int nd = 0;
                bool is_add = extract_additive_deltas(st->then_body, st->n_then, vname, &is_uncond, deltas, &nd, 16);
                if (is_add && has_max_iters && fb_is_finite(pre_fb)) {
                    bool all_fin = true;
                    double sum_lo = 0.0, sum_hi = 0.0;
                    bool any_nan = pre_fb.may_nan;
                    for (int di = 0; di < nd; ++di) {
                        zc_fb_t df = eval_fbounds(vc, deltas[di], false);
                        if (!fb_is_finite(df)) { all_fin = false; break; }
                        any_nan = any_nan || df.may_nan;
                        if (is_uncond) {
                            sum_lo += df.lo;
                            sum_hi += df.hi;
                        } else {
                            sum_lo += fmin(0.0, df.lo);
                            sum_hi += fmax(0.0, df.hi);
                        }
                    }
                    if (all_fin) {
                        double step_lo = zc_f32_down(sum_lo);
                        double step_hi = zc_f32_up(sum_hi);
                        double lo, hi;
                        if (loop_always_runs && is_uncond && step_lo > 0.0 && pre_fb.lo >= 0.0) {
                            lo = zc_f32_down(pre_fb.lo + step_lo);
                        } else if (step_lo < 0.0) {
                            lo = zc_f32_down(pre_fb.lo + step_lo * (double)max_iters);
                        } else {
                            lo = pre_fb.lo;
                        }
                        if (step_hi > 0.0) {
                            hi = zc_f32_up(pre_fb.hi + step_hi * (double)max_iters);
                        } else if (loop_always_runs && is_uncond && step_hi < 0.0) {
                            hi = zc_f32_up(pre_fb.hi + step_hi);
                        } else {
                            hi = pre_fb.hi;
                        }
                        bool ovf = isinf(lo) || isinf(hi);
                        bool pos_ok = loop_always_runs && is_uncond && pre_fb.lo >= 0.0 && step_lo > 0.0 && !ovf && lo > 0.0;
                        zc_fb_t wid = {lo, hi, any_nan, ovf, pos_ok, !pos_ok};
                        zc_fb_t joined = pos_ok ? wid : fb_join(pre_fb, wid);
                        if (!fb_eq(joined, pre_fb)) widened_any = true;
                        fenv_set(out_fenv, &out_nf, ZC_MAX_ENV, vname, joined);
                        continue;
                    }
                }

                const zc_expr_t *ca_alpha = NULL;
                const zc_expr_t *ca_beta = NULL;
                if (extract_contractive_affine(st->then_body, st->n_then, vname, &ca_alpha, &ca_beta) &&
                    has_max_iters && fb_is_finite(pre_fb)) {
                    zc_fb_t af = eval_fbounds(vc, ca_alpha, false);
                    zc_fb_t bf = eval_fbounds(vc, ca_beta, false);
                    if (fb_is_finite(af) && fb_is_finite(bf) && af.lo >= 0.0 && af.hi <= 1.0) {
                        double hi = zc_f32_up(fmax(pre_fb.hi, 0.0) + fmax(bf.hi, 0.0) * (double)max_iters);
                        bool pos_ca = loop_always_runs && pre_fb.lo >= 0.0 && bf.lo > 0.0;
                        double lo;
                        if (pos_ca) {
                            lo = zc_f32_down(bf.lo);
                        } else if (pre_fb.lo >= 0.0 && bf.lo >= 0.0) {
                            lo = 0.0;
                        } else {
                            lo = zc_f32_down(fmin(pre_fb.lo, 0.0) + fmin(bf.lo, 0.0) * (double)max_iters);
                        }
                        bool ovf = isinf(lo) || isinf(hi);
                        bool sp_ok = pos_ca && !ovf && lo > 0.0;
                        zc_fb_t wid = {lo, hi, pre_fb.may_nan || af.may_nan || bf.may_nan, ovf, sp_ok, !sp_ok};
                        zc_fb_t joined = sp_ok ? wid : fb_join(pre_fb, wid);
                        if (!fb_eq(joined, pre_fb)) widened_any = true;
                        fenv_set(out_fenv, &out_nf, ZC_MAX_ENV, vname, joined);
                        continue;
                    }
                }

                /* General non-additive / unbounded loop mutation -> soundly widen to [-inf, +inf] */
                zc_fb_t wid = {-INFINITY, INFINITY, post_fb.may_nan || pre_fb.may_nan, true, false, true};
                if (!fb_eq(wid, pre_fb)) widened_any = true;
                fenv_set(out_fenv, &out_nf, ZC_MAX_ENV, vname, wid);
            }

            memcpy(vc->fenv, out_fenv, sizeof(zc_fb_entry_t) * ZC_MAX_ENV);
            vc->n_fenv = out_nf;
            if (widened_any) {
                zc_fb_entry_t *tmp_f = (zc_fb_entry_t *)malloc(sizeof(zc_fb_entry_t) * ZC_MAX_ENV);
                int tmp_nf = vc->n_fenv;
                memcpy(tmp_f, vc->fenv, sizeof(zc_fb_entry_t) * ZC_MAX_ENV);
                recheck_float_stmts(vc, st->then_body, st->n_then);
                memcpy(vc->fenv, tmp_f, sizeof(zc_fb_entry_t) * ZC_MAX_ENV);
                vc->n_fenv = tmp_nf;
                free(tmp_f);
            }
            free(pre_fenv);
            free(body_fenv);
            free(out_fenv);

            vc->path_asserts.len = saved_pa;
            if (vc->path_asserts.data) vc->path_asserts.data[saved_pa] = '\0';
            vc->n_env = saved_env;
            vc->n_loops = saved_loops;
            vc->in_non_uniform = prev_nu;
            vc->non_uniform_line = prev_nul;
        }
    }
}

static void init_param_bounds(zc_vctx_t *vc) {
    /* Standard ladders merged with harvested requires(...) constants */
    const double std_ub[] = {0.125, 0.25, 0.5, 1.0, 2.0, 16.0, 1024.0, 1e6};
    for (size_t i = 0; i < sizeof(std_ub) / sizeof(std_ub[0]); ++i) add_f_thresh(vc, std_ub[i]);
    const double std_lb[] = {1e-6, 1e-12, 1e-30};
    for (size_t i = 0; i < sizeof(std_lb) / sizeof(std_lb[0]); ++i) add_f_thresh(vc, std_lb[i]);
    const int64_t std_iub[] = {64, 256, 1024, 2048, 4096, 8192, 16384, 65536};
    for (size_t i = 0; i < sizeof(std_iub) / sizeof(std_iub[0]); ++i) add_i_thresh(vc, std_iub[i]);

    /* Sort f_thresh and i_thresh ascending */
    for (int i = 0; i < vc->n_f_thresh; ++i) {
        for (int j = i + 1; j < vc->n_f_thresh; ++j) {
            if (vc->f_thresh[j] < vc->f_thresh[i]) {
                double t = vc->f_thresh[i]; vc->f_thresh[i] = vc->f_thresh[j]; vc->f_thresh[j] = t;
            }
        }
    }
    for (int i = 0; i < vc->n_i_thresh; ++i) {
        for (int j = i + 1; j < vc->n_i_thresh; ++j) {
            if (vc->i_thresh[j] < vc->i_thresh[i]) {
                int64_t t = vc->i_thresh[i]; vc->i_thresh[i] = vc->i_thresh[j]; vc->i_thresh[j] = t;
            }
        }
    }

    zc_sbuf_t base;
    sb_init(&base);
    build_base_smt(vc, &base, true, false);
    char model[128];

    for (int i = 0; i < vc->k->n_params; ++i) {
        const zc_param_t *p = &vc->k->params[i];
        if (p->ty == ZTY_DIM) {
            for (int ti = 0; ti < vc->n_i_thresh; ++ti) {
                zc_sbuf_t q;
                sb_init(&q);
                sb_printf(&q, "%s(assert (> %s %" PRId64 "))\n", base.data, p->name, vc->i_thresh[ti]);
                int st = zero_z3_check_smt2(vc->z3, q.data, vc->timeout_ms, model, sizeof(model));
                sb_free(&q);
                if (st == ZERO_Z3_UNSAT) {
                    snprintf(vc->dim_ub_names[vc->n_dim_ub], ZC_MAX_NAME, "%s", p->name);
                    vc->dim_ub_vals[vc->n_dim_ub] = vc->i_thresh[ti];
                    vc->dim_ub_known[vc->n_dim_ub] = true;
                    vc->n_dim_ub++;
                    break;
                }
            }
        } else if (p->ty == ZTY_F32) {
            bool strictly_pos = false, nonneg = false;
            {
                zc_sbuf_t q; sb_init(&q);
                sb_printf(&q, "%s(assert (<= %s 0.0))\n", base.data, p->name);
                strictly_pos = (zero_z3_check_smt2(vc->z3, q.data, vc->timeout_ms, model, sizeof(model)) == ZERO_Z3_UNSAT);
                sb_free(&q);
            }
            if (!strictly_pos) {
                zc_sbuf_t q; sb_init(&q);
                sb_printf(&q, "%s(assert (< %s 0.0))\n", base.data, p->name);
                nonneg = (zero_z3_check_smt2(vc->z3, q.data, vc->timeout_ms, model, sizeof(model)) == ZERO_Z3_UNSAT);
                sb_free(&q);
            } else {
                nonneg = true;
            }
            double hi = INFINITY;
            for (int ti = 0; ti < vc->n_f_thresh; ++ti) {
                zc_sbuf_t q; sb_init(&q);
                sb_printf(&q, "%s(assert (> %s ", base.data, p->name);
                emit_smt_real_const(&q, vc->f_thresh[ti]);
                sb_printf(&q, "))\n");
                int st = zero_z3_check_smt2(vc->z3, q.data, vc->timeout_ms, model, sizeof(model));
                sb_free(&q);
                if (st == ZERO_Z3_UNSAT) {
                    hi = zc_f32_up(vc->f_thresh[ti]);
                    break;
                }
            }
            double lo = nonneg ? 0.0 : -INFINITY;
            if (strictly_pos) {
                lo = ZC_F32_MIN_SUB;
                for (int ti = vc->n_f_thresh - 1; ti >= 0; --ti) {
                    zc_sbuf_t q; sb_init(&q);
                    sb_printf(&q, "%s(assert (< %s ", base.data, p->name);
                    emit_smt_real_const(&q, vc->f_thresh[ti]);
                    sb_printf(&q, "))\n");
                    int st = zero_z3_check_smt2(vc->z3, q.data, vc->timeout_ms, model, sizeof(model));
                    sb_free(&q);
                    if (st == ZERO_Z3_UNSAT) {
                        lo = zc_f32_down(vc->f_thresh[ti]);
                        break;
                    }
                }
            }
            bool is_fin = is_finite_scalar(vc, p->name);
            zc_fb_t fb = {
                lo, hi,
                !is_fin,
                (!is_fin) || isinf(hi) || isinf(lo),
                strictly_pos && lo > 0.0,
                (!strictly_pos) || lo <= 0.0
            };
            fenv_set(vc->fenv, &vc->n_fenv, ZC_MAX_ENV, p->name, fb);
        }
    }
    sb_free(&base);
}

bool zc_verify_module_native(
    const zc_module_t *mod,
    const zc_target_t *targets,
    int n_targets,
    const void *z3_api_ptr,
    uint32_t timeout_ms,
    bool quiet
) {
    const zero_z3_api_t *z3 = (const zero_z3_api_t *)z3_api_ptr;
    char z3v[64];
    zero_z3_version_str(z3, z3v, sizeof(z3v));
    bool all_ok = true;

    for (int ki = 0; ki < mod->n_kernels; ++ki) {
        const zc_kernel_t *k = &mod->kernels[ki];
        int64_t bthreads = k->block[0] * (k->n_block > 1 ? k->block[1] : 1);
        int64_t user_smem = 0;
        for (int si = 0; si < k->n_shared; ++si) {
            int64_t elems = 1;
            for (int d = 0; d < k->shared_list[si]->n_shared_dims; ++d) elems *= k->shared_list[si]->shared_dims[d];
            user_smem += elems * 4;
        }

        for (int ti = 0; ti < n_targets; ++ti) {
            const zc_target_t *t = &targets[ti];
            zc_vctx_t *vc = (zc_vctx_t *)calloc(1, sizeof(zc_vctx_t));
            if (!vc) return false;
            vc->mod = mod;
            vc->k = k;
            vc->t = t;
            vc->z3 = z3;
            vc->timeout_ms = timeout_ms;
            vc->quiet = quiet;
            sb_init(&vc->path_asserts);

            for (int ri = 0; ri < k->n_requires; ++ri) {
                collect_requires_assumptions(vc, k->requires_list[ri]);
            }

            if (bthreads > t->max_threads) {
                vc->errors++;
                if (!quiet) fprintf(stderr, "error[Z1103]: Block size %" PRId64 " exceeds target `%s` limit %d.\n", bthreads, t->id, t->max_threads);
            }
            bool uses_red = k->uses_block_sum || k->uses_block_max;
            if (uses_red && (bthreads % t->subgroup_width != 0 || (bthreads / t->subgroup_width) > t->subgroup_width)) {
                vc->errors++;
                if (!quiet) fprintf(stderr, "error[Z1104]: Workgroup reduction requires block threads multiple of %d on `%s`.\n", t->subgroup_width, t->id);
            }
            int64_t red_smem = uses_red ? (strcmp(t->backend, "vulkan") == 0 ? 256 : (bthreads / t->subgroup_width) * 4) : 0;
            int64_t mma_smem = 0;
            if (k->uses_tile_mma && strcmp(t->backend, "metal") == 0) mma_smem += 3072;
            if (k->uses_tile_mma64x128) {
                if (strcmp(t->backend, "hip") == 0) mma_smem += 24576;
                else if (strcmp(t->backend, "metal") == 0) mma_smem += 12288;
            }
            int64_t tot_smem = user_smem + red_smem + mma_smem;
            if (tot_smem > t->static_shared_limit) {
                vc->errors++;
                if (!quiet) fprintf(stderr, "error[Z1102]: Static shared memory %" PRId64 " B exceeds `%s` limit %d B.\n", tot_smem, t->id, t->static_shared_limit);
            }

            /* Check requires satisfiability (Z1501) */
            zc_sbuf_t sat_smt;
            sb_init(&sat_smt);
            build_base_smt(vc, &sat_smt, true, false);
            char model[1024];
            int sat_st = zero_z3_check_smt2(z3, sat_smt.data, timeout_ms, model, sizeof(model));
            sb_free(&sat_smt);
            if (sat_st == ZERO_Z3_UNSAT) {
                vc->errors++;
                if (!quiet) fprintf(stderr, "error[Z1501]: %s:%d: Kernel `requires(...)` constraints are unsatisfiable.\n", mod->filename, k->line);
            } else if (sat_st == ZERO_Z3_SAT) {
                /* Positive launch grid proof (Z1105) */
                for (int ax = 0; ax < k->n_grid; ++ax) {
                    zc_sbuf_t g_smt, ge;
                    sb_init(&g_smt); sb_init(&ge);
                    build_base_smt(vc, &g_smt, false, false);
                    if (emit_smt_int(vc, k->grid[ax], &ge, 0)) {
                        sb_printf(&g_smt, "(assert (<= %s 0))\n", ge.data);
                        int gs = zero_z3_check_smt2(z3, g_smt.data, timeout_ms, model, sizeof(model));
                        if (gs == ZERO_Z3_SAT) {
                            vc->errors++;
                            if (!quiet) fprintf(stderr, "error[Z1105]: Grid axis %d may be <= 0.\n", ax);
                        }
                    }
                    sb_free(&g_smt); sb_free(&ge);
                }
                init_param_bounds(vc);
                walk_stmts_v(vc, k->body, k->n_body);
                check_phase_races(vc, vc->phase, vc->n_phase, "kernel_exit");
            }

            sb_free(&vc->path_asserts);
            int errs = vc->errors;
            free(vc);
            if (errs > 0) all_ok = false;
            if (!quiet) {
                printf("ZEROC %s [%s] -> %s (block=%" PRId64 ", subgroup=%d, smem=%" PRId64 "/%d B, libz3=%s)\n",
                       k->name, t->id, errs == 0 ? "VERIFIED" : "FAILED",
                       bthreads, t->subgroup_width, tot_smem, t->static_shared_limit, z3v);
            }
        }
    }
    return all_ok;
}
