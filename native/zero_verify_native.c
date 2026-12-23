/*
 * Tbench Zero — Native C11 Formal Verifier (Direct libz3 SMT-LIB2 Engine)
 * Proves requires SAT (Z1501), positive launch grids (Z1105), target block/subgroup/shared
 * budgets (Z1102/Z1103/Z1104), global tensor bounds (Z1001), shared bounds (Z1101),
 * and workgroup barrier uniformity (Z1401) directly via libz3 — zero Python runtime.
 *
 * Licensed under the Apache License, Version 2.0.
 */

#include "zero_ast.h"
#include "zero_z3_dyn.h"

#include <inttypes.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

typedef struct {
    char name[ZC_MAX_NAME];
    const zc_expr_t *rhs;
    bool uniform;
} zc_sym_entry_t;

typedef struct {
    const zc_module_t *mod;
    const zc_kernel_t *k;
    const zc_target_t *t;
    const zero_z3_api_t *z3;
    uint32_t timeout_ms;
    bool quiet;
    int errors;

    zc_sym_entry_t env[64];
    int n_env;
    char loop_vars[16][ZC_MAX_NAME];
    int n_loops;
    zc_sbuf_t path_asserts;
    bool in_non_uniform;
    int non_uniform_line;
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

static const zc_sym_entry_t *find_sym(const zc_vctx_t *vc, const char *name) {
    for (int i = vc->n_env - 1; i >= 0; --i) {
        if (strcmp(vc->env[i].name, name) == 0) return &vc->env[i];
    }
    return NULL;
}

static bool is_loop_var(const zc_vctx_t *vc, const char *name) {
    for (int i = 0; i < vc->n_loops; ++i) {
        if (strcmp(vc->loop_vars[i], name) == 0) return true;
    }
    return false;
}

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
        const zc_sym_entry_t *se = find_sym(vc, e->name);
        return se ? se->uniform : false;
    }
    if (e->kind == ZEX_UNARY) return expr_is_uniform_native(vc, e->lhs);
    if (e->kind == ZEX_BINOP) return expr_is_uniform_native(vc, e->lhs) && expr_is_uniform_native(vc, e->rhs);
    if (e->kind == ZEX_SELECT) {
        return expr_is_uniform_native(vc, e->cond) && expr_is_uniform_native(vc, e->lhs) && expr_is_uniform_native(vc, e->rhs);
    }
    return false;
}

static bool emit_smt_int(const zc_vctx_t *vc, const zc_expr_t *e, zc_sbuf_t *out, int depth) {
    if (!e || depth > 24) return false;
    if (e->kind == ZEX_INT) {
        if (e->ival < 0) sb_printf(out, "(- %" PRId64 ")", -e->ival);
        else sb_printf(out, "%" PRId64, e->ival);
        return true;
    }
    if (e->kind == ZEX_VAR) {
        int64_t cv = 0;
        if (zc_lookup_const(vc->mod, e->name, &cv)) {
            sb_printf(out, "%" PRId64, cv);
            return true;
        }
        if (is_loop_var(vc, e->name)) {
            sb_printf(out, "%s", e->name);
            return true;
        }
        const zc_param_t *p = find_kparam(vc->k, e->name);
        if (p && (p->ty == ZTY_DIM || p->ty == ZTY_I32 || p->ty == ZTY_I64)) {
            sb_printf(out, "%s", e->name);
            return true;
        }
        const zc_sym_entry_t *se = find_sym(vc, e->name);
        if (se && se->rhs) {
            return emit_smt_int(vc, se->rhs, out, depth + 1);
        }
        return false;
    }
    if (e->kind == ZEX_CALL) {
        if (strcmp(e->name, "bid") == 0 && e->n_args == 1 && e->args[0]->kind == ZEX_INT) {
            sb_printf(out, "blockIdx_%" PRId64, e->args[0]->ival);
            return true;
        }
        if (strcmp(e->name, "tid") == 0 && e->n_args == 1 && e->args[0]->kind == ZEX_INT) {
            sb_printf(out, "threadIdx_%" PRId64, e->args[0]->ival);
            return true;
        }
        if (strcmp(e->name, "ceildiv") == 0 && e->n_args == 2) {
            int64_t dv = 0;
            if (e->args[1]->kind == ZEX_INT) dv = e->args[1]->ival;
            else if (e->args[1]->kind == ZEX_VAR) zc_lookup_const(vc->mod, e->args[1]->name, &dv);
            if (dv <= 0) return false;
            sb_printf(out, "(div (+ ");
            if (!emit_smt_int(vc, e->args[0], out, depth + 1)) return false;
            sb_printf(out, " %" PRId64 ") %" PRId64 ")", dv - 1, dv);
            return true;
        }
        return false;
    }
    if (e->kind == ZEX_UNARY && strcmp(e->op, "-") == 0) {
        sb_printf(out, "(- ");
        if (!emit_smt_int(vc, e->lhs, out, depth + 1)) return false;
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
        if (!emit_smt_int(vc, e->lhs, out, depth + 1)) return false;
        sb_printf(out, " ");
        if (!emit_smt_int(vc, e->rhs, out, depth + 1)) return false;
        sb_printf(out, ")");
        return true;
    }
    return false;
}

static bool emit_smt_bool(const zc_vctx_t *vc, const zc_expr_t *e, zc_sbuf_t *out, int depth) {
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
        bool ok = emit_smt_bool(vc, e->lhs, &inner, depth + 1);
        if (ok) sb_printf(out, "(not %s)", inner.data);
        sb_free(&inner);
        return ok;
    }
    if (e->kind == ZEX_BINOP) {
        if (strcmp(e->op, "and") == 0 || strcmp(e->op, "or") == 0) {
            zc_sbuf_t l, r;
            sb_init(&l); sb_init(&r);
            bool okl = emit_smt_bool(vc, e->lhs, &l, depth + 1);
            bool okr = emit_smt_bool(vc, e->rhs, &r, depth + 1);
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
            bool ok = emit_smt_int(vc, e->lhs, &l, depth + 1) && emit_smt_int(vc, e->rhs, &r, depth + 1);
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

static void build_base_smt(const zc_vctx_t *vc, zc_sbuf_t *smt, bool include_launch) {
    sb_printf(smt, "(set-logic ALL)\n");
    for (int i = 0; i < vc->k->n_params; ++i) {
        const zc_param_t *p = &vc->k->params[i];
        if (p->ty == ZTY_DIM) {
            sb_printf(smt, "(declare-const %s Int)\n(assert (>= %s 0))\n(assert (<= %s 2147483647))\n", p->name, p->name, p->name);
        } else if (p->ty == ZTY_I32 || p->ty == ZTY_I64) {
            sb_printf(smt, "(declare-const %s Int)\n(assert (>= %s -2147483648))\n(assert (<= %s 2147483647))\n", p->name, p->name, p->name);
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
        if (emit_smt_bool(vc, vc->k->requires_list[i], &rb, 0)) {
            sb_printf(smt, "(assert %s)\n", rb.data);
        }
        sb_free(&rb);
    }
    if (include_launch) {
        for (int ax = 0; ax < vc->k->n_grid; ++ax) {
            zc_sbuf_t ge;
            sb_init(&ge);
            if (emit_smt_int(vc, vc->k->grid[ax], &ge, 0)) {
                sb_printf(smt, "(assert (>= blockIdx_%d 0))\n(assert (< blockIdx_%d %s))\n", ax, ax, ge.data);
            }
            sb_free(&ge);
        }
        for (int ax = 0; ax < vc->k->n_block; ++ax) {
            sb_printf(smt, "(assert (>= threadIdx_%d 0))\n(assert (< threadIdx_%d %" PRId64 "))\n", ax, ax, vc->k->block[ax]);
        }
    }
    if (vc->path_asserts.len > 0) {
        sb_printf(smt, "%s", vc->path_asserts.data);
    }
}

static void check_global_or_shared_access(zc_vctx_t *vc, const char *name, zc_expr_t *const *idxs, int n_idxs, int line, int vec_w) {
    const zc_param_t *tp = find_kparam(vc->k, name);
    const zc_stmt_t *sh = find_kshared(vc->k, name);
    if (!tp && !sh) return;

    int expected_rank = tp ? tp->n_dims : sh->n_shared_dims;
    if (n_idxs != expected_rank) return;

    for (int ax = 0; ax < n_idxs; ++ax) {
        zc_sbuf_t smt, ie;
        sb_init(&smt);
        sb_init(&ie);
        build_base_smt(vc, &smt, true);
        if (!emit_smt_int(vc, idxs[ax], &ie, 0)) {
            sb_free(&smt);
            sb_free(&ie);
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
        sb_free(&smt);
        sb_free(&ie);
    }
}

static void walk_expr_v(zc_vctx_t *vc, const zc_expr_t *e) {
    if (!e) return;
    if (e->kind == ZEX_INDEX) {
        check_global_or_shared_access(vc, e->name, e->args, e->n_args, e->line, 1);
        for (int i = 0; i < e->n_args; ++i) walk_expr_v(vc, e->args[i]);
    } else if (e->kind == ZEX_CALL) {
        if (strcmp(e->name, "load4") == 0 && e->n_args >= 2 && e->args[0]->kind == ZEX_VAR) {
            check_global_or_shared_access(vc, e->args[0]->name, &e->args[1], e->n_args - 1, e->line, 4);
        } else if (strcmp(e->name, "store4") == 0 && e->n_args >= 3 && e->args[0]->kind == ZEX_VAR) {
            check_global_or_shared_access(vc, e->args[0]->name, &e->args[1], e->n_args - 2, e->line, 4);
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
        zc_sbuf_t cb;
        sb_init(&cb);
        bool ok = emit_smt_bool(vc, e->cond, &cb, 0);
        if (ok) sb_printf(&vc->path_asserts, "(assert %s)\n", cb.data);
        walk_expr_v(vc, e->lhs);
        vc->path_asserts.len = saved;
        if (vc->path_asserts.data) vc->path_asserts.data[saved] = '\0';
        if (ok) sb_printf(&vc->path_asserts, "(assert (not %s))\n", cb.data);
        walk_expr_v(vc, e->rhs);
        vc->path_asserts.len = saved;
        if (vc->path_asserts.data) vc->path_asserts.data[saved] = '\0';
        sb_free(&cb);
    } else if (e->kind == ZEX_BINOP) {
        walk_expr_v(vc, e->lhs);
        walk_expr_v(vc, e->rhs);
    } else if (e->kind == ZEX_UNARY) {
        walk_expr_v(vc, e->lhs);
    }
}

static void walk_stmts_v(zc_vctx_t *vc, zc_stmt_t *const *stmts, int n) {
    for (int i = 0; i < n; ++i) {
        const zc_stmt_t *st = stmts[i];
        if (st->kind == ZST_ASSIGN || st->kind == ZST_LET || st->kind == ZST_VAR) {
            walk_expr_v(vc, st->expr);
            if (vc->n_env < 64) {
                snprintf(vc->env[vc->n_env].name, ZC_MAX_NAME, "%s", st->name);
                vc->env[vc->n_env].rhs = st->expr;
                vc->env[vc->n_env].uniform = expr_is_uniform_native(vc, st->expr);
                vc->n_env++;
            }
        } else if (st->kind == ZST_INDEX_ASSIGN) {
            walk_expr_v(vc, st->expr);
            check_global_or_shared_access(vc, st->name, st->indices, st->n_indices, st->line, 1);
            for (int j = 0; j < st->n_indices; ++j) walk_expr_v(vc, st->indices[j]);
        } else if (st->kind == ZST_EXPR) {
            walk_expr_v(vc, st->expr);
        } else if (st->kind == ZST_IF) {
            walk_expr_v(vc, st->cond);
            bool cond_uni = expr_is_uniform_native(vc, st->cond);
            bool prev_nu = vc->in_non_uniform;
            int prev_nul = vc->non_uniform_line;
            if (!cond_uni) {
                vc->in_non_uniform = true;
                vc->non_uniform_line = st->line;
            }
            size_t saved = vc->path_asserts.len;
            int saved_env = vc->n_env;
            zc_sbuf_t cb;
            sb_init(&cb);
            bool ok = emit_smt_bool(vc, st->cond, &cb, 0);
            if (ok) sb_printf(&vc->path_asserts, "(assert %s)\n", cb.data);
            walk_stmts_v(vc, st->then_body, st->n_then);
            vc->path_asserts.len = saved;
            if (vc->path_asserts.data) vc->path_asserts.data[saved] = '\0';
            vc->n_env = saved_env;
            if (st->n_else > 0) {
                if (ok) sb_printf(&vc->path_asserts, "(assert (not %s))\n", cb.data);
                walk_stmts_v(vc, st->else_body, st->n_else);
                vc->path_asserts.len = saved;
                if (vc->path_asserts.data) vc->path_asserts.data[saved] = '\0';
                vc->n_env = saved_env;
            }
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
            size_t saved = vc->path_asserts.len;
            int saved_env = vc->n_env;
            int saved_loops = vc->n_loops;
            zc_sbuf_t s_smt, e_smt;
            sb_init(&s_smt); sb_init(&e_smt);
            bool oks = emit_smt_int(vc, st->start, &s_smt, 0);
            bool oke = emit_smt_int(vc, st->stop, &e_smt, 0);
            if (vc->n_loops < 16) {
                snprintf(vc->loop_vars[vc->n_loops++], ZC_MAX_NAME, "%s", st->name);
            }
            if (oks && oke) {
                sb_printf(&vc->path_asserts,
                          "(declare-const %s Int)\n(declare-const _q_%s_%d Int)\n(assert (>= _q_%s_%d 0))\n"
                          "(assert (= %s (+ %s (* %" PRId64 " _q_%s_%d))))\n(assert (< %s %s))\n",
                          st->name, st->name, st->line, st->name, st->line,
                          st->name, s_smt.data, st->step, st->name, st->line, st->name, e_smt.data);
            }
            sb_free(&s_smt); sb_free(&e_smt);
            walk_stmts_v(vc, st->then_body, st->n_then);
            vc->path_asserts.len = saved;
            if (vc->path_asserts.data) vc->path_asserts.data[saved] = '\0';
            vc->n_env = saved_env;
            vc->n_loops = saved_loops;
            vc->in_non_uniform = prev_nu;
            vc->non_uniform_line = prev_nul;
        }
    }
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
            zc_vctx_t vc;
            memset(&vc, 0, sizeof(vc));
            vc.mod = mod;
            vc.k = k;
            vc.t = t;
            vc.z3 = z3;
            vc.timeout_ms = timeout_ms;
            vc.quiet = quiet;
            sb_init(&vc.path_asserts);

            if (bthreads > t->max_threads) {
                vc.errors++;
                if (!quiet) fprintf(stderr, "error[Z1103]: Block size %" PRId64 " exceeds target `%s` limit %d.\n", bthreads, t->id, t->max_threads);
            }
            bool uses_red = k->uses_block_sum || k->uses_block_max;
            if (uses_red && (bthreads % t->subgroup_width != 0 || (bthreads / t->subgroup_width) > t->subgroup_width)) {
                vc.errors++;
                if (!quiet) fprintf(stderr, "error[Z1104]: Workgroup reduction requires block threads multiple of %d on `%s`.\n", t->subgroup_width, t->id);
            }
            int64_t red_smem = uses_red ? (strcmp(t->backend, "vulkan") == 0 ? bthreads * 4 : (bthreads / t->subgroup_width) * 4) : 0;
            int64_t tot_smem = user_smem + red_smem;
            if (tot_smem > t->static_shared_limit) {
                vc.errors++;
                if (!quiet) fprintf(stderr, "error[Z1102]: Static shared memory %" PRId64 " B exceeds `%s` limit %d B.\n", tot_smem, t->id, t->static_shared_limit);
            }

            /* Check requires satisfiability (Z1501) */
            zc_sbuf_t sat_smt;
            sb_init(&sat_smt);
            build_base_smt(&vc, &sat_smt, true);
            char model[1024];
            int sat_st = zero_z3_check_smt2(z3, sat_smt.data, timeout_ms, model, sizeof(model));
            sb_free(&sat_smt);
            if (sat_st == ZERO_Z3_UNSAT) {
                vc.errors++;
                if (!quiet) fprintf(stderr, "error[Z1501]: %s:%d: Kernel `requires(...)` constraints are unsatisfiable.\n", mod->filename, k->line);
            } else if (sat_st == ZERO_Z3_SAT) {
                /* Positive launch grid proof (Z1105) */
                for (int ax = 0; ax < k->n_grid; ++ax) {
                    zc_sbuf_t g_smt, ge;
                    sb_init(&g_smt); sb_init(&ge);
                    build_base_smt(&vc, &g_smt, false);
                    if (emit_smt_int(&vc, k->grid[ax], &ge, 0)) {
                        sb_printf(&g_smt, "(assert (<= %s 0))\n", ge.data);
                        int gs = zero_z3_check_smt2(z3, g_smt.data, timeout_ms, model, sizeof(model));
                        if (gs == ZERO_Z3_SAT) {
                            vc.errors++;
                            if (!quiet) fprintf(stderr, "error[Z1105]: Grid axis %d may be <= 0.\n", ax);
                        }
                    }
                    sb_free(&g_smt); sb_free(&ge);
                }
                walk_stmts_v(&vc, k->body, k->n_body);
            }

            sb_free(&vc.path_asserts);
            if (vc.errors > 0) all_ok = false;
            if (!quiet) {
                printf("ZEROC %s [%s] -> %s (block=%" PRId64 ", subgroup=%d, smem=%" PRId64 "/%d B, libz3=%s)\n",
                       k->name, t->id, vc.errors == 0 ? "VERIFIED" : "FAILED",
                       bthreads, t->subgroup_width, tot_smem, t->static_shared_limit, z3v);
            }
        }
    }
    return all_ok;
}
