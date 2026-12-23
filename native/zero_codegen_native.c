/*
 * Tbench Zero — Native Stage-2 Multi-Vendor Codegen (Zero Python Runtime)
 * Emits:
 *   1. Standalone native C11 executable (`Tier-1 Host fn/struct/StrBuf/IVec/Tensor` + `Tier-2 @kernel`)
 *   2. Standalone C11 kernel `.c` + `.h` library (`cpu:c11`)
 *   3. Full NVIDIA CUDA C++17 (`.sm90.cu`, `.sm100.cu`) with warp shuffles & launch contract validator
 *   4. Full AMD ROCm HIP C++17 (`.gfx942.hip`) with wave64 shuffles & launch contract validator
 *   5. Full Apple Silicon Metal Shading Language 3.1 (`.metal`) with simdgroup reductions
 *   6. Full Vulkan GLSL 4.50 -> SPIR-V compute shaders (`.comp`) with tree reductions & packed bf16/fp16
 *
 * Licensed under the Apache License, Version 2.0.
 */

#include "zero_ast.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    char name[ZC_MAX_NAME];
    zc_type_t ty;
    char struct_name[ZC_MAX_NAME];
} zc_lvar_t;

typedef struct {
    const zc_module_t *mod;
    zc_lvar_t vars[256];
    int n_vars;
    int tmp_id;
} zc_emit_ctx_t;

static void ec_add_var(zc_emit_ctx_t *ec, const char *name, zc_type_t ty, const char *sname) {
    for (int i = 0; i < ec->n_vars; ++i) {
        if (strcmp(ec->vars[i].name, name) == 0) return;
    }
    if (ec->n_vars < 256) {
        snprintf(ec->vars[ec->n_vars].name, ZC_MAX_NAME, "%s", name);
        ec->vars[ec->n_vars].ty = ty;
        snprintf(ec->vars[ec->n_vars].struct_name, ZC_MAX_NAME, "%s", sname ? sname : "");
        ec->n_vars++;
    }
}

static const char *c_type_str(zc_type_t ty, const char *sname) {
    switch (ty) {
        case ZTY_VOID: return "void";
        case ZTY_DIM: return "uint64_t";
        case ZTY_I32: return "int32_t";
        case ZTY_I64: return "int64_t";
        case ZTY_F32: return "float";
        case ZTY_BOOL: return "bool";
        case ZTY_STR: return "const char *";
        case ZTY_STRBUF: return "zero_strbuf_t";
        case ZTY_IVEC: return "zero_ivec_t";
        case ZTY_TENSOR_F32:
        case ZTY_TENSOR_BF16:
        case ZTY_TENSOR_FP16: return "zero_tensor_t";
        case ZTY_VEC4_F32: return "zero_f32x4";
        case ZTY_STRUCT: return (sname && sname[0]) ? sname : "int64_t";
        default: return "int64_t";
    }
}

static void emit_f32_lit(FILE *out, double v, bool with_f_suffix) {
    char buf[64];
    snprintf(buf, sizeof(buf), "%.9g", v);
    bool has_dot = (strchr(buf, '.') != NULL) || (strchr(buf, 'e') != NULL) || (strchr(buf, 'E') != NULL);
    fprintf(out, "%s%s%s", buf, has_dot ? "" : ".0", with_f_suffix ? "f" : "");
}

static void emit_escaped_cstr(FILE *out, const char *s) {
    fputc('"', out);
    for (const char *p = s; *p; ++p) {
        if (*p == '\n') fputs("\\n", out);
        else if (*p == '\t') fputs("\\t", out);
        else if (*p == '\r') fputs("\\r", out);
        else if (*p == '"') fputs("\\\"", out);
        else if (*p == '\\') fputs("\\\\", out);
        else fputc(*p, out);
    }
    fputc('"', out);
}

static const zc_param_t *k_find_param(const zc_kernel_t *k, const char *name) {
    for (int i = 0; i < k->n_params; ++i) {
        if (strcmp(k->params[i].name, name) == 0) return &k->params[i];
    }
    return NULL;
}

static bool k_is_shared(const zc_kernel_t *k, const char *name) {
    for (int i = 0; i < k->n_shared; ++i) {
        if (strcmp(k->shared_list[i]->name, name) == 0) return true;
    }
    return false;
}

/* ============================================================================
 * Shared Kernel Type Inference Helper (used by C11, CUDA/HIP, Metal, Vulkan)
 * ============================================================================ */

typedef struct {
    const zc_module_t *mod;
    const zc_kernel_t *k;
    char locals[64][ZC_MAX_NAME];
    zc_type_t local_tys[64];
    int n_locals;
    char loop_vars[16][ZC_MAX_NAME];
    int n_loops;
    int cpu_subgroup;
    int tmp_id;
} zc_kc_t;

static bool kc_is_loop(const zc_kc_t *kc, const char *nm) {
    for (int i = 0; i < kc->n_loops; ++i) if (strcmp(kc->loop_vars[i], nm) == 0) return true;
    return false;
}

static bool kc_has_local(const zc_kc_t *kc, const char *nm) {
    for (int i = 0; i < kc->n_locals; ++i) if (strcmp(kc->locals[i], nm) == 0) return true;
    return false;
}

static zc_type_t kc_infer_ty(const zc_kc_t *kc, const zc_expr_t *e) {
    if (!e) return ZTY_F32;
    if (e->kind == ZEX_INT) return ZTY_I64;
    if (e->kind == ZEX_FLOAT) return ZTY_F32;
    if (e->kind == ZEX_BOOL) return ZTY_BOOL;
    if (e->kind == ZEX_INDEX) return ZTY_F32;
    if (e->kind == ZEX_VAR) {
        int64_t cv = 0;
        if (zc_lookup_const(kc->mod, e->name, &cv)) return ZTY_I64;
        if (kc_is_loop(kc, e->name)) return ZTY_I64;
        const zc_param_t *p = k_find_param(kc->k, e->name);
        if (p) return p->ty;
        for (int i = kc->n_locals - 1; i >= 0; --i) {
            if (strcmp(kc->locals[i], e->name) == 0) return kc->local_tys[i];
        }
        return ZTY_F32;
    }
    if (e->kind == ZEX_CALL) {
        if (strcmp(e->name, "bid") == 0 || strcmp(e->name, "tid") == 0 || strcmp(e->name, "ceildiv") == 0) return ZTY_I64;
        if (strcmp(e->name, "load4") == 0) return ZTY_VEC4_F32;
        return ZTY_F32;
    }
    if (e->kind == ZEX_UNARY) return strcmp(e->op, "not") == 0 ? ZTY_BOOL : kc_infer_ty(kc, e->lhs);
    if (e->kind == ZEX_SELECT) return kc_infer_ty(kc, e->lhs);
    if (e->kind == ZEX_BINOP) {
        if (strcmp(e->op, "and") == 0 || strcmp(e->op, "or") == 0 || strcmp(e->op, "==") == 0 ||
            strcmp(e->op, "!=") == 0 || strcmp(e->op, "<") == 0 || strcmp(e->op, "<=") == 0 ||
            strcmp(e->op, ">") == 0 || strcmp(e->op, ">=") == 0) return ZTY_BOOL;
        zc_type_t lt = kc_infer_ty(kc, e->lhs);
        zc_type_t rt = kc_infer_ty(kc, e->rhs);
        if (lt == ZTY_VEC4_F32 || rt == ZTY_VEC4_F32) return ZTY_VEC4_F32;
        if (lt == ZTY_F32 || rt == ZTY_F32 || strcmp(e->op, "/") == 0) return ZTY_F32;
        return ZTY_I64;
    }
    return ZTY_F32;
}

static void kc_add_local(zc_kc_t *kc, const char *name, zc_type_t ty) {
    if (kc_has_local(kc, name)) return;
    if (kc->n_locals < 64) {
        snprintf(kc->locals[kc->n_locals], ZC_MAX_NAME, "%s", name);
        kc->local_tys[kc->n_locals] = (ty == ZTY_DIM) ? ZTY_I64 : ty;
        kc->n_locals++;
    }
}

static void kc_collect_locals(zc_kc_t *kc, zc_stmt_t *const *stmts, int n) {
    for (int i = 0; i < n; ++i) {
        const zc_stmt_t *st = stmts[i];
        if (st->kind == ZST_ASSIGN || st->kind == ZST_LET || st->kind == ZST_VAR) {
            kc_add_local(kc, st->name, kc_infer_ty(kc, st->expr));
        } else if (st->kind == ZST_IF) {
            kc_collect_locals(kc, st->then_body, st->n_then);
            kc_collect_locals(kc, st->else_body, st->n_else);
        } else if (st->kind == ZST_FOR) {
            kc_collect_locals(kc, st->then_body, st->n_then);
        }
    }
}

static bool kc_stmt_has_sync(const zc_stmt_t *st) {
    if (!st) return false;
    if (st->kind == ZST_EXPR && st->expr && st->expr->kind == ZEX_CALL && strcmp(st->expr->name, "sync_threads") == 0) return true;
    if ((st->kind == ZST_ASSIGN || st->kind == ZST_LET) && st->expr && st->expr->kind == ZEX_CALL &&
        (strcmp(st->expr->name, "block_sum") == 0 || strcmp(st->expr->name, "block_max") == 0)) return true;
    if (st->kind == ZST_FOR) {
        for (int i = 0; i < st->n_then; ++i) if (kc_stmt_has_sync(st->then_body[i])) return true;
    }
    if (st->kind == ZST_IF) {
        for (int i = 0; i < st->n_then; ++i) if (kc_stmt_has_sync(st->then_body[i])) return true;
        for (int i = 0; i < st->n_else; ++i) if (kc_stmt_has_sync(st->else_body[i])) return true;
    }
    return false;
}

/* ============================================================================
 * 1. Tier-2 Kernel C11 Emitter
 * ============================================================================ */

static void kc_emit_expr(const zc_kc_t *kc, const zc_expr_t *e, FILE *out, bool thread_ctx) {
    if (!e) { fputs("0", out); return; }
    if (e->kind == ZEX_INT) { fprintf(out, "%" PRId64 "LL", e->ival); return; }
    if (e->kind == ZEX_FLOAT) { emit_f32_lit(out, e->fval, true); return; }
    if (e->kind == ZEX_BOOL) { fputs(e->bval ? "true" : "false", out); return; }
    if (e->kind == ZEX_VAR) {
        int64_t cv = 0;
        if (zc_lookup_const(kc->mod, e->name, &cv)) { fprintf(out, "%" PRId64 "LL", cv); return; }
        const zc_param_t *p = k_find_param(kc->k, e->name);
        if (p) {
            if (p->ty == ZTY_DIM) fprintf(out, "((int64_t)(%s))", e->name);
            else fputs(e->name, out);
            return;
        }
        if (kc_is_loop(kc, e->name)) { fputs(e->name, out); return; }
        fprintf(out, "_v_%s[%s]", e->name, thread_ctx ? "_lt" : "0");
        return;
    }
    if (e->kind == ZEX_CALL) {
        if (strcmp(e->name, "bid") == 0) {
            fputs((e->n_args > 0 && e->args[0]->ival == 1) ? "((int64_t)_by)" : "((int64_t)_bx)", out);
            return;
        }
        if (strcmp(e->name, "tid") == 0) {
            fputs((e->n_args > 0 && e->args[0]->ival == 1) ? "((int64_t)_ty)" : "((int64_t)_tx)", out);
            return;
        }
        if (strcmp(e->name, "ceildiv") == 0 && e->n_args == 2) {
            fputs("(((", out); kc_emit_expr(kc, e->args[0], out, thread_ctx);
            fputs(") + (", out); kc_emit_expr(kc, e->args[1], out, thread_ctx);
            fputs(") - 1LL) / (", out); kc_emit_expr(kc, e->args[1], out, thread_ctx);
            fputs("))", out);
            return;
        }
        if (strcmp(e->name, "f32") == 0 && e->n_args == 1) {
            fputs("((float)(", out); kc_emit_expr(kc, e->args[0], out, thread_ctx); fputs("))", out); return;
        }
        const char *mfn = NULL;
        if (strcmp(e->name, "sqrt") == 0) mfn = "sqrtf";
        else if (strcmp(e->name, "exp") == 0) mfn = "expf";
        else if (strcmp(e->name, "log") == 0) mfn = "logf";
        else if (strcmp(e->name, "sin") == 0) mfn = "sinf";
        else if (strcmp(e->name, "cos") == 0) mfn = "cosf";
        else if (strcmp(e->name, "abs") == 0) mfn = "fabsf";
        if (mfn && e->n_args == 1) {
            fprintf(out, "%s(", mfn); kc_emit_expr(kc, e->args[0], out, thread_ctx); fputc(')', out); return;
        }
        if ((strcmp(e->name, "max") == 0 || strcmp(e->name, "min") == 0) && e->n_args == 2) {
            fprintf(out, "%s(", strcmp(e->name, "max") == 0 ? "fmaxf" : "fminf");
            kc_emit_expr(kc, e->args[0], out, thread_ctx); fputs(", ", out);
            kc_emit_expr(kc, e->args[1], out, thread_ctx); fputc(')', out); return;
        }
        if (strcmp(e->name, "dot4") == 0 && e->n_args == 2) {
            fputs("zero_nc_dot4(", out);
            kc_emit_expr(kc, e->args[0], out, thread_ctx); fputs(", ", out);
            kc_emit_expr(kc, e->args[1], out, thread_ctx); fputc(')', out); return;
        }
        if (strcmp(e->name, "load4") == 0 && e->n_args >= 2 && e->args[0]->kind == ZEX_VAR) {
            const zc_param_t *tp = k_find_param(kc->k, e->args[0]->name);
            const char *lfn = (tp && tp->ty == ZTY_TENSOR_BF16) ? "zero_nc_load4_bf16" :
                              (tp && tp->ty == ZTY_TENSOR_FP16) ? "zero_nc_load4_fp16" : "zero_nc_load4";
            fprintf(out, "%s(%s + (", lfn, e->args[0]->name);
            for (int ax = 0; ax < tp->n_dims; ++ax) {
                if (ax > 0) {
                    if (tp->dims[ax].is_const) fprintf(out, ") * %" PRId64 "ULL + (", tp->dims[ax].const_val);
                    else fprintf(out, ") * (uint64_t)(%s) + (", tp->dims[ax].name);
                }
                fputs("(uint64_t)(", out);
                kc_emit_expr(kc, e->args[1 + ax], out, thread_ctx);
                fputc(')', out);
            }
            fputs("))", out);
            return;
        }
    }
    if (e->kind == ZEX_INDEX) {
        if (k_is_shared(kc->k, e->name)) {
            fputs(e->name, out);
            for (int i = 0; i < e->n_args; ++i) {
                fputc('[', out); kc_emit_expr(kc, e->args[i], out, thread_ctx); fputc(']', out);
            }
            return;
        }
        const zc_param_t *tp = k_find_param(kc->k, e->name);
        if (tp) {
            if (tp->ty == ZTY_TENSOR_BF16) fputs("zero_nc_bf16_to_f32(", out);
            else if (tp->ty == ZTY_TENSOR_FP16) fputs("zero_nc_fp16_to_f32(", out);
            fprintf(out, "%s[(", tp->name);
            for (int ax = 0; ax < tp->n_dims; ++ax) {
                if (ax > 0) {
                    if (tp->dims[ax].is_const) fprintf(out, ") * %" PRId64 "ULL + (", tp->dims[ax].const_val);
                    else fprintf(out, ") * (uint64_t)(%s) + (", tp->dims[ax].name);
                }
                fputs("(uint64_t)(", out);
                kc_emit_expr(kc, e->args[ax], out, thread_ctx);
                fputc(')', out);
            }
            fputs(")]", out);
            if (tp->ty == ZTY_TENSOR_BF16 || tp->ty == ZTY_TENSOR_FP16) fputc(')', out);
            return;
        }
    }
    if (e->kind == ZEX_UNARY) {
        fprintf(out, "(%s(", strcmp(e->op, "not") == 0 ? "!" : "-");
        kc_emit_expr(kc, e->lhs, out, thread_ctx);
        fputs("))", out);
        return;
    }
    if (e->kind == ZEX_SELECT) {
        fputs("((", out); kc_emit_expr(kc, e->cond, out, thread_ctx);
        fputs(") ? (", out); kc_emit_expr(kc, e->lhs, out, thread_ctx);
        fputs(") : (", out); kc_emit_expr(kc, e->rhs, out, thread_ctx);
        fputs("))", out);
        return;
    }
    if (e->kind == ZEX_BINOP) {
        zc_type_t lt = kc_infer_ty(kc, e->lhs);
        zc_type_t rt = kc_infer_ty(kc, e->rhs);
        if (lt == ZTY_VEC4_F32 || rt == ZTY_VEC4_F32) {
            const char *vfn = "zero_nc_v4_add";
            bool swap = false;
            if (lt == ZTY_VEC4_F32 && rt == ZTY_VEC4_F32) {
                if (strcmp(e->op, "+") == 0) vfn = "zero_nc_v4_add";
                else if (strcmp(e->op, "-") == 0) vfn = "zero_nc_v4_sub";
                else if (strcmp(e->op, "*") == 0) vfn = "zero_nc_v4_mul";
                else vfn = "zero_nc_v4_div";
            } else {
                swap = (lt != ZTY_VEC4_F32);
                if (strcmp(e->op, "+") == 0) vfn = "zero_nc_v4_adds";
                else if (strcmp(e->op, "-") == 0) vfn = "zero_nc_v4_subs";
                else if (strcmp(e->op, "*") == 0) vfn = "zero_nc_v4_muls";
                else vfn = "zero_nc_v4_divs";
            }
            fprintf(out, "%s(", vfn);
            kc_emit_expr(kc, swap ? e->rhs : e->lhs, out, thread_ctx);
            fputs(", ", out);
            kc_emit_expr(kc, swap ? e->lhs : e->rhs, out, thread_ctx);
            fputc(')', out);
            return;
        }
        const char *cop = e->op;
        if (strcmp(e->op, "and") == 0) cop = "&&";
        else if (strcmp(e->op, "or") == 0) cop = "||";
        else if (strcmp(e->op, "//") == 0) cop = "/";
        fputs("((", out);
        kc_emit_expr(kc, e->lhs, out, thread_ctx);
        fprintf(out, ") %s (", cop);
        kc_emit_expr(kc, e->rhs, out, thread_ctx);
        fputs("))", out);
    }
}

static void kc_emit_inner(zc_kc_t *kc, zc_stmt_t *const *stmts, int n, FILE *out, int ind) {
    for (int i = 0; i < n; ++i) {
        const zc_stmt_t *st = stmts[i];
        if (st->kind == ZST_ASSIGN || st->kind == ZST_LET || st->kind == ZST_VAR) {
            fprintf(out, "%*s_v_%s[_lt] = ", ind, "", st->name);
            kc_emit_expr(kc, st->expr, out, true);
            fputs(";\n", out);
        } else if (st->kind == ZST_INDEX_ASSIGN) {
            if (k_is_shared(kc->k, st->name)) {
                fprintf(out, "%*s%s", ind, "", st->name);
                for (int j = 0; j < st->n_indices; ++j) {
                    fputc('[', out); kc_emit_expr(kc, st->indices[j], out, true); fputc(']', out);
                }
                fputs(" = ", out); kc_emit_expr(kc, st->expr, out, true); fputs(";\n", out);
            } else {
                const zc_param_t *tp = k_find_param(kc->k, st->name);
                if (!tp) continue;
                fprintf(out, "%*s%s[(", ind, "", tp->name);
                for (int ax = 0; ax < tp->n_dims; ++ax) {
                    if (ax > 0) {
                        if (tp->dims[ax].is_const) fprintf(out, ") * %" PRId64 "ULL + (", tp->dims[ax].const_val);
                        else fprintf(out, ") * (uint64_t)(%s) + (", tp->dims[ax].name);
                    }
                    fputs("(uint64_t)(", out);
                    kc_emit_expr(kc, st->indices[ax], out, true);
                    fputc(')', out);
                }
                fputs(")] = ", out);
                if (tp->ty == ZTY_TENSOR_BF16) { fputs("zero_nc_f32_to_bf16(", out); kc_emit_expr(kc, st->expr, out, true); fputs(");\n", out); }
                else if (tp->ty == ZTY_TENSOR_FP16) { fputs("zero_nc_f32_to_fp16(", out); kc_emit_expr(kc, st->expr, out, true); fputs(");\n", out); }
                else { kc_emit_expr(kc, st->expr, out, true); fputs(";\n", out); }
            }
        } else if (st->kind == ZST_EXPR && st->expr && st->expr->kind == ZEX_CALL && strcmp(st->expr->name, "store4") == 0) {
            const zc_expr_t *ce = st->expr;
            const zc_param_t *tp = k_find_param(kc->k, ce->args[0]->name);
            const char *sfn = (tp->ty == ZTY_TENSOR_BF16) ? "zero_nc_store4_bf16" :
                              (tp->ty == ZTY_TENSOR_FP16) ? "zero_nc_store4_fp16" : "zero_nc_store4";
            fprintf(out, "%*s%s(%s + (", ind, "", sfn, tp->name);
            for (int ax = 0; ax < tp->n_dims; ++ax) {
                if (ax > 0) {
                    if (tp->dims[ax].is_const) fprintf(out, ") * %" PRId64 "ULL + (", tp->dims[ax].const_val);
                    else fprintf(out, ") * (uint64_t)(%s) + (", tp->dims[ax].name);
                }
                fputs("(uint64_t)(", out);
                kc_emit_expr(kc, ce->args[1 + ax], out, true);
                fputc(')', out);
            }
            fputs("), ", out);
            kc_emit_expr(kc, ce->args[ce->n_args - 1], out, true);
            fputs(");\n", out);
        } else if (st->kind == ZST_IF) {
            fprintf(out, "%*sif ((bool)(", ind, ""); kc_emit_expr(kc, st->cond, out, true); fputs(")) {\n", out);
            kc_emit_inner(kc, st->then_body, st->n_then, out, ind + 4);
            if (st->n_else > 0) {
                fprintf(out, "%*s} else {\n", ind, "");
                kc_emit_inner(kc, st->else_body, st->n_else, out, ind + 4);
            }
            fprintf(out, "%*s}\n", ind, "");
        } else if (st->kind == ZST_FOR) {
            snprintf(kc->loop_vars[kc->n_loops++], ZC_MAX_NAME, "%s", st->name);
            fprintf(out, "%*sfor (int64_t %s = ", ind, "", st->name);
            kc_emit_expr(kc, st->start, out, true);
            fprintf(out, "; %s < ", st->name);
            kc_emit_expr(kc, st->stop, out, true);
            fprintf(out, "; %s += %" PRId64 "LL) {\n", st->name, st->step);
            kc_emit_inner(kc, st->then_body, st->n_then, out, ind + 4);
            fprintf(out, "%*s}\n", ind, "");
            kc->n_loops--;
        }
    }
}

static void kc_emit_phased(zc_kc_t *kc, zc_stmt_t *const *stmts, int n, FILE *out, int ind) {
    int64_t bx = kc->k->block[0];
    int64_t by = kc->k->n_block > 1 ? kc->k->block[1] : 1;
    int64_t nt = bx * by;
    zc_stmt_t *pending[ZC_MAX_STMTS];
    int np = 0;

    for (int i = 0; i <= n; ++i) {
        const zc_stmt_t *st = (i < n) ? stmts[i] : NULL;
        bool flush = (st == NULL) || kc_stmt_has_sync(st);
        if (flush && np > 0) {
            fprintf(out, "%*sfor (uint32_t _ty = 0; _ty < %" PRId64 "u; ++_ty) {\n", ind, "", by);
            fprintf(out, "%*s    for (uint32_t _tx = 0; _tx < %" PRId64 "u; ++_tx) {\n", ind, "", bx);
            fprintf(out, "%*s        const uint32_t _lt = _ty * %" PRId64 "u + _tx; (void)_lt;\n", ind, "", bx);
            kc_emit_inner(kc, pending, np, out, ind + 8);
            fprintf(out, "%*s    }\n%*s}\n", ind, "", ind, "");
            np = 0;
        }
        if (!st) break;
        if (st->kind == ZST_EXPR && st->expr && st->expr->kind == ZEX_CALL && strcmp(st->expr->name, "sync_threads") == 0) {
            fprintf(out, "%*s/* sync_threads() */\n", ind, "");
        } else if ((st->kind == ZST_ASSIGN || st->kind == ZST_LET) && st->expr && st->expr->kind == ZEX_CALL &&
                   (strcmp(st->expr->name, "block_sum") == 0 || strcmp(st->expr->name, "block_max") == 0)) {
            bool is_max = (strcmp(st->expr->name, "block_max") == 0);
            fprintf(out, "%*s{\n%*s    float _rin[%" PRId64 "];\n", ind, "", ind, "", nt);
            fprintf(out, "%*s    for (uint32_t _ty = 0; _ty < %" PRId64 "u; ++_ty)\n", ind, "", by);
            fprintf(out, "%*s        for (uint32_t _tx = 0; _tx < %" PRId64 "u; ++_tx) {\n", ind, "", bx);
            fprintf(out, "%*s            uint32_t _lt = _ty * %" PRId64 "u + _tx; _rin[_lt] = ", ind, "", bx);
            kc_emit_expr(kc, st->expr->args[0], out, true);
            fputs(";\n", out);
            fprintf(out, "%*s        }\n", ind, "");
            fprintf(out, "%*s    float _rtot = _rin[0];\n", ind, "");
            fprintf(out, "%*s    for (uint32_t _i = 1u; _i < %" PRId64 "u; ++_i) _rtot = %s;\n",
                    ind, "", nt, is_max ? "fmaxf(_rtot, _rin[_i])" : "(_rtot + _rin[_i])");
            fprintf(out, "%*s    for (uint32_t _lt = 0u; _lt < %" PRId64 "u; ++_lt) _v_%s[_lt] = _rtot;\n%*s}\n",
                    ind, "", nt, st->name, ind, "");
        } else if (st->kind == ZST_FOR && kc_stmt_has_sync(st)) {
            snprintf(kc->loop_vars[kc->n_loops++], ZC_MAX_NAME, "%s", st->name);
            fprintf(out, "%*sfor (int64_t %s = ", ind, "", st->name);
            kc_emit_expr(kc, st->start, out, false);
            fprintf(out, "; %s < ", st->name);
            kc_emit_expr(kc, st->stop, out, false);
            fprintf(out, "; %s += %" PRId64 "LL) {\n", st->name, st->step);
            kc_emit_phased(kc, st->then_body, st->n_then, out, ind + 4);
            fprintf(out, "%*s}\n", ind, "");
            kc->n_loops--;
        } else if (st->kind == ZST_IF && kc_stmt_has_sync(st)) {
            fprintf(out, "%*sif ((bool)(", ind, ""); kc_emit_expr(kc, st->cond, out, false); fputs(")) {\n", out);
            kc_emit_phased(kc, st->then_body, st->n_then, out, ind + 4);
            if (st->n_else > 0) {
                fprintf(out, "%*s} else {\n", ind, "");
                kc_emit_phased(kc, st->else_body, st->n_else, out, ind + 4);
            }
            fprintf(out, "%*s}\n", ind, "");
        } else {
            pending[np++] = (zc_stmt_t *)st;
        }
    }
}

static void emit_c11_kernel_helpers(FILE *out) {
    fputs(
        "#if defined(__GNUC__) || defined(__clang__)\n"
        "#define ZERO_NC_UNUSED __attribute__((unused))\n"
        "#else\n"
        "#define ZERO_NC_UNUSED\n"
        "#endif\n"
        "typedef struct { float x, y, z, w; } zero_nc_f32x4;\n"
        "static ZERO_NC_UNUSED inline float zero_nc_bf16_to_f32(uint16_t h) {\n"
        "    uint32_t u = ((uint32_t)h) << 16; float f; memcpy(&f, &u, sizeof(f)); return f;\n"
        "}\n"
        "static ZERO_NC_UNUSED inline uint16_t zero_nc_f32_to_bf16(float f) {\n"
        "    uint32_t u; memcpy(&u, &f, sizeof(u));\n"
        "    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);\n"
        "    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);\n"
        "}\n"
        "static ZERO_NC_UNUSED inline float zero_nc_fp16_to_f32(uint16_t h) {\n"
        "    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16, e = (h >> 10) & 0x1fu, m = h & 0x03ffu, u = 0u;\n"
        "    if (e == 0u) { if (m != 0u) { e = 113u; while ((m & 0x0400u) == 0u) { m <<= 1; e -= 1u; } m &= 0x03ffu; u = sign | (e << 23) | (m << 13); } else u = sign; }\n"
        "    else if (e == 31u) u = sign | 0x7f800000u | (m << 13);\n"
        "    else u = sign | ((e + 112u) << 23) | (m << 13);\n"
        "    float f; memcpy(&f, &u, sizeof(f)); return f;\n"
        "}\n"
        "static ZERO_NC_UNUSED inline uint16_t zero_nc_f32_to_fp16(float f) {\n"
        "    uint32_t u; memcpy(&u, &f, sizeof(u));\n"
        "    uint32_t sign = (u >> 16) & 0x8000u, exp = (u >> 23) & 0xffu, mant = u & 0x007fffffu;\n"
        "    if (exp == 255u) return (uint16_t)(sign | 0x7c00u | (mant ? 0x0200u : 0u));\n"
        "    int32_t e = (int32_t)exp - 112;\n"
        "    if (e >= 31) return (uint16_t)(sign | 0x7c00u);\n"
        "    if (e <= 0) { if (e < -10) return (uint16_t)sign; mant = (mant | 0x00800000u) >> (14 - e); return (uint16_t)(sign | ((mant + 1u) >> 1)); }\n"
        "    return (uint16_t)(sign | ((uint32_t)e << 10) | ((mant + 0x1000u) >> 13));\n"
        "}\n"
        "static ZERO_NC_UNUSED inline zero_nc_f32x4 zero_nc_load4(const float *p) { zero_nc_f32x4 v; memcpy(&v, p, sizeof(v)); return v; }\n"
        "static ZERO_NC_UNUSED inline void zero_nc_store4(float *p, zero_nc_f32x4 v) { memcpy(p, &v, sizeof(v)); }\n"
        "static ZERO_NC_UNUSED inline zero_nc_f32x4 zero_nc_load4_bf16(const uint16_t *p) {\n"
        "    zero_nc_f32x4 r = {zero_nc_bf16_to_f32(p[0]), zero_nc_bf16_to_f32(p[1]), zero_nc_bf16_to_f32(p[2]), zero_nc_bf16_to_f32(p[3])}; return r;\n"
        "}\n"
        "static ZERO_NC_UNUSED inline void zero_nc_store4_bf16(uint16_t *p, zero_nc_f32x4 v) {\n"
        "    p[0] = zero_nc_f32_to_bf16(v.x); p[1] = zero_nc_f32_to_bf16(v.y); p[2] = zero_nc_f32_to_bf16(v.z); p[3] = zero_nc_f32_to_bf16(v.w);\n"
        "}\n"
        "static ZERO_NC_UNUSED inline zero_nc_f32x4 zero_nc_load4_fp16(const uint16_t *p) {\n"
        "    zero_nc_f32x4 r = {zero_nc_fp16_to_f32(p[0]), zero_nc_fp16_to_f32(p[1]), zero_nc_fp16_to_f32(p[2]), zero_nc_fp16_to_f32(p[3])}; return r;\n"
        "}\n"
        "static ZERO_NC_UNUSED inline void zero_nc_store4_fp16(uint16_t *p, zero_nc_f32x4 v) {\n"
        "    p[0] = zero_nc_f32_to_fp16(v.x); p[1] = zero_nc_f32_to_fp16(v.y); p[2] = zero_nc_f32_to_fp16(v.z); p[3] = zero_nc_f32_to_fp16(v.w);\n"
        "}\n"
        "static ZERO_NC_UNUSED inline zero_nc_f32x4 zero_nc_v4_add(zero_nc_f32x4 a, zero_nc_f32x4 b) { zero_nc_f32x4 r = {a.x+b.x,a.y+b.y,a.z+b.z,a.w+b.w}; return r; }\n"
        "static ZERO_NC_UNUSED inline zero_nc_f32x4 zero_nc_v4_sub(zero_nc_f32x4 a, zero_nc_f32x4 b) { zero_nc_f32x4 r = {a.x-b.x,a.y-b.y,a.z-b.z,a.w-b.w}; return r; }\n"
        "static ZERO_NC_UNUSED inline zero_nc_f32x4 zero_nc_v4_mul(zero_nc_f32x4 a, zero_nc_f32x4 b) { zero_nc_f32x4 r = {a.x*b.x,a.y*b.y,a.z*b.z,a.w*b.w}; return r; }\n"
        "static ZERO_NC_UNUSED inline zero_nc_f32x4 zero_nc_v4_div(zero_nc_f32x4 a, zero_nc_f32x4 b) { zero_nc_f32x4 r = {a.x/b.x,a.y/b.y,a.z/b.z,a.w/b.w}; return r; }\n"
        "static ZERO_NC_UNUSED inline zero_nc_f32x4 zero_nc_v4_adds(zero_nc_f32x4 a, float s) { zero_nc_f32x4 r = {a.x+s,a.y+s,a.z+s,a.w+s}; return r; }\n"
        "static ZERO_NC_UNUSED inline zero_nc_f32x4 zero_nc_v4_subs(zero_nc_f32x4 a, float s) { zero_nc_f32x4 r = {a.x-s,a.y-s,a.z-s,a.w-s}; return r; }\n"
        "static ZERO_NC_UNUSED inline zero_nc_f32x4 zero_nc_v4_muls(zero_nc_f32x4 a, float s) { zero_nc_f32x4 r = {a.x*s,a.y*s,a.z*s,a.w*s}; return r; }\n"
        "static ZERO_NC_UNUSED inline zero_nc_f32x4 zero_nc_v4_divs(zero_nc_f32x4 a, float s) { zero_nc_f32x4 r = {a.x/s,a.y/s,a.z/s,a.w/s}; return r; }\n"
        "static ZERO_NC_UNUSED inline float zero_nc_dot4(zero_nc_f32x4 a, zero_nc_f32x4 b) { return (a.x*b.x + a.y*b.y) + (a.z*b.z + a.w*b.w); }\n\n",
        out
    );
}

static void emit_kernel_c11_sig(const zc_kernel_t *k, FILE *out, bool is_static) {
    fprintf(out, "%sint zero_%s_cpu(", is_static ? "static " : "", k->name);
    for (int i = 0; i < k->n_params; ++i) {
        const zc_param_t *p = &k->params[i];
        if (i > 0) fputs(", ", out);
        if (p->access != ZACC_NONE) {
            const char *q = (p->access == ZACC_IN) ? "const " : "";
            const char *et = (p->ty == ZTY_TENSOR_F32) ? "float" : "uint16_t";
            fprintf(out, "%s%s *%s", q, et, p->name);
        } else {
            fprintf(out, "%s %s", c_type_str(p->ty, p->struct_name), p->name);
        }
    }
    fputc(')', out);
}

static void emit_kernel_c11_fn(const zc_module_t *mod, const zc_kernel_t *k, FILE *out, int cpu_subgroup, bool is_static) {
    zc_kc_t kc;
    memset(&kc, 0, sizeof(kc));
    kc.mod = mod;
    kc.k = k;
    kc.cpu_subgroup = cpu_subgroup;
    kc_collect_locals(&kc, k->body, k->n_body);

    emit_kernel_c11_sig(k, out, is_static);
    fputs(" {\n", out);
    for (int i = 0; i < k->n_params; ++i) {
        if (k->params[i].access != ZACC_NONE) fprintf(out, "    if (%s == NULL) return 1;\n", k->params[i].name);
    }
    fputs("    const int64_t _gx = ", out); kc_emit_expr(&kc, k->grid[0], out, false); fputs(";\n", out);
    if (k->n_grid > 1) {
        fputs("    const int64_t _gy = ", out); kc_emit_expr(&kc, k->grid[1], out, false); fputs(";\n", out);
    } else {
        fputs("    const int64_t _gy = 1LL;\n", out);
    }
    fputs("    if (_gx <= 0LL || _gy <= 0LL) return 4;\n", out);
    fputs("    for (int64_t _by = 0; _by < _gy; ++_by) {\n", out);
    fputs("        for (int64_t _bx = 0; _bx < _gx; ++_bx) {\n", out);
    int64_t nt = k->block[0] * (k->n_block > 1 ? k->block[1] : 1);
    for (int i = 0; i < k->n_shared; ++i) {
        fprintf(out, "            float %s", k->shared_list[i]->name);
        for (int d = 0; d < k->shared_list[i]->n_shared_dims; ++d) fprintf(out, "[%" PRId64 "]", k->shared_list[i]->shared_dims[d]);
        fprintf(out, "; memset(%s, 0, sizeof(%s));\n", k->shared_list[i]->name, k->shared_list[i]->name);
    }
    for (int i = 0; i < kc.n_locals; ++i) {
        const char *ct = (kc.local_tys[i] == ZTY_VEC4_F32) ? "zero_nc_f32x4" : c_type_str(kc.local_tys[i], NULL);
        fprintf(out, "            %s _v_%s[%" PRId64 "]; memset(_v_%s, 0, sizeof(_v_%s));\n", ct, kc.locals[i], nt, kc.locals[i], kc.locals[i]);
    }
    kc_emit_phased(&kc, k->body, k->n_body, out, 12);
    fputs("        }\n    }\n    return 0;\n}\n\n", out);
}

bool zc_emit_kernel_c11_header(const zc_module_t *mod, const zc_kernel_t *k, FILE *out) {
    (void)mod;
    fprintf(out, "/* Generated natively by Tbench Zero zeroc | Kernel: %s | Target: cpu:c11 */\n", k->name);
    fprintf(out, "#ifndef ZERO_KERNEL_%s_H\n#define ZERO_KERNEL_%s_H\n#include <stdint.h>\n#ifdef __cplusplus\nextern \"C\" {\n#endif\n", k->name, k->name);
    emit_kernel_c11_sig(k, out, false);
    fputs(";\n#ifdef __cplusplus\n}\n#endif\n#endif\n", out);
    return true;
}

bool zc_emit_kernel_c11_source(const zc_module_t *mod, const zc_kernel_t *k, FILE *out, int cpu_subgroup) {
    fprintf(out, "/* Generated natively by Tbench Zero zeroc | Kernel: %s | Target: cpu:c11 */\n", k->name);
    fprintf(out, "#include \"%s.h\"\n#include <math.h>\n#include <stdbool.h>\n#include <stddef.h>\n#include <stdint.h>\n#include <string.h>\n\n", k->name);
    emit_c11_kernel_helpers(out);
    emit_kernel_c11_fn(mod, k, out, cpu_subgroup, false);
    return true;
}

/* ============================================================================
 * 2. Tier-1 Zero Host Language C11 Emitter (with StrBuf, IVec, File/CLI I/O)
 * ============================================================================ */

static zc_type_t infer_host_expr_ty(const zc_emit_ctx_t *ec, const zc_expr_t *e, char *sname_out, size_t sn_cap) {
    if (sname_out && sn_cap > 0) sname_out[0] = '\0';
    if (!e) return ZTY_I64;
    if (e->kind == ZEX_INT) return ZTY_I64;
    if (e->kind == ZEX_FLOAT) return ZTY_F32;
    if (e->kind == ZEX_BOOL) return ZTY_BOOL;
    if (e->kind == ZEX_STR) return ZTY_STR;
    if (e->kind == ZEX_LAUNCH) return ZTY_I32;
    if (e->kind == ZEX_VAR) {
        int64_t cv = 0;
        if (zc_lookup_const(ec->mod, e->name, &cv)) return ZTY_I64;
        for (int i = ec->n_vars - 1; i >= 0; --i) {
            if (strcmp(ec->vars[i].name, e->name) == 0) {
                if (sname_out && sn_cap > 0) snprintf(sname_out, sn_cap, "%s", ec->vars[i].struct_name);
                return ec->vars[i].ty;
            }
        }
        return ZTY_I64;
    }
    if (e->kind == ZEX_CALL) {
        if (strcmp(e->name, "tensor_f32") == 0 || strcmp(e->name, "tensor_zeros") == 0 ||
            strcmp(e->name, "tensor_ones") == 0 || strcmp(e->name, "tensor_load") == 0) return ZTY_TENSOR_F32;
        if (strcmp(e->name, "tensor_bf16") == 0) return ZTY_TENSOR_BF16;
        if (strcmp(e->name, "tensor_fp16") == 0) return ZTY_TENSOR_FP16;
        if (strcmp(e->name, "buf_new") == 0) return ZTY_STRBUF;
        if (strcmp(e->name, "ivec_new") == 0) return ZTY_IVEC;
        if (strcmp(e->name, "buf_str") == 0 || strcmp(e->name, "file_read") == 0 || strcmp(e->name, "args_get") == 0 ||
            strcmp(e->name, "tcp_recv") == 0 || strcmp(e->name, "http_get") == 0 || strcmp(e->name, "http_post") == 0 ||
            strcmp(e->name, "json_get_str") == 0 || strcmp(e->name, "json_escape") == 0 ||
            strcmp(e->name, "env_get") == 0 || strcmp(e->name, "z3_last_model") == 0) return ZTY_STR;
        if (strcmp(e->name, "str_eq") == 0 || strcmp(e->name, "str_eq_slice") == 0 ||
            strcmp(e->name, "str_slice_eq") == 0 || strcmp(e->name, "json_has_key") == 0) return ZTY_BOOL;
        if (strcmp(e->name, "file_write") == 0 || strcmp(e->name, "i32") == 0 ||
            strcmp(e->name, "http_respond") == 0 || strcmp(e->name, "dir_create") == 0 ||
            strcmp(e->name, "exec_cmd") == 0 || strcmp(e->name, "tensor_copy") == 0 ||
            strcmp(e->name, "tensor_add") == 0 || strcmp(e->name, "tensor_mul") == 0 ||
            strcmp(e->name, "tensor_scale") == 0 || strcmp(e->name, "tensor_matmul") == 0 ||
            strcmp(e->name, "tensor_save") == 0 || strcmp(e->name, "dist_allreduce_avg") == 0 ||
            strcmp(e->name, "dist_allreduce_sum") == 0 || strcmp(e->name, "dist_broadcast") == 0 ||
            strcmp(e->name, "dist_barrier") == 0 || strcmp(e->name, "dist_diloco_step") == 0) return ZTY_I32;
        if (strcmp(e->name, "tensor_get") == 0 || strcmp(e->name, "tensor_sum") == 0 ||
            strcmp(e->name, "tensor_max") == 0 || strcmp(e->name, "tensor_dot") == 0 ||
            strcmp(e->name, "tensor_l2_norm") == 0 || strcmp(e->name, "f32") == 0 ||
            strcmp(e->name, "sqrt") == 0 || strcmp(e->name, "exp") == 0 || strcmp(e->name, "log") == 0 ||
            strcmp(e->name, "sin") == 0 || strcmp(e->name, "cos") == 0 || strcmp(e->name, "abs") == 0 ||
            strcmp(e->name, "max") == 0 || strcmp(e->name, "min") == 0) return ZTY_F32;
        if (strcmp(e->name, "tensor_len") == 0 || strcmp(e->name, "str_len") == 0 ||
            strcmp(e->name, "str_byte") == 0 || strcmp(e->name, "ivec_get") == 0 ||
            strcmp(e->name, "ivec_len") == 0 || strcmp(e->name, "args_count") == 0 ||
            strcmp(e->name, "i64") == 0 || strcmp(e->name, "tcp_listen") == 0 ||
            strcmp(e->name, "tcp_local_port") == 0 || strcmp(e->name, "tcp_accept") == 0 ||
            strcmp(e->name, "tcp_connect") == 0 || strcmp(e->name, "tcp_send") == 0 ||
            strcmp(e->name, "json_get_i64") == 0 || strcmp(e->name, "z3_check_smt2") == 0) return ZTY_I64;
        if (zc_find_struct(ec->mod, e->name)) {
            if (sname_out && sn_cap > 0) snprintf(sname_out, sn_cap, "%s", e->name);
            return ZTY_STRUCT;
        }
        for (int i = 0; i < ec->mod->n_funcs; ++i) {
            if (strcmp(ec->mod->funcs[i].name, e->name) == 0) {
                if (sname_out && sn_cap > 0) snprintf(sname_out, sn_cap, "%s", ec->mod->funcs[i].ret_struct);
                return ec->mod->funcs[i].ret_ty;
            }
        }
        return ZTY_I64;
    }
    if (e->kind == ZEX_FIELD && e->lhs) {
        char sn[ZC_MAX_NAME] = "";
        infer_host_expr_ty(ec, e->lhs, sn, sizeof(sn));
        const zc_struct_t *st = zc_find_struct(ec->mod, sn);
        if (st) {
            for (int i = 0; i < st->n_fields; ++i) {
                if (strcmp(st->field_names[i], e->name) == 0) return st->field_types[i];
            }
        }
        return ZTY_I64;
    }
    if (e->kind == ZEX_UNARY) return strcmp(e->op, "not") == 0 ? ZTY_BOOL : infer_host_expr_ty(ec, e->lhs, NULL, 0);
    if (e->kind == ZEX_BINOP) {
        if (strcmp(e->op, "and") == 0 || strcmp(e->op, "or") == 0 || strcmp(e->op, "==") == 0 ||
            strcmp(e->op, "!=") == 0 || strcmp(e->op, "<") == 0 || strcmp(e->op, "<=") == 0 ||
            strcmp(e->op, ">") == 0 || strcmp(e->op, ">=") == 0) return ZTY_BOOL;
        zc_type_t lt = infer_host_expr_ty(ec, e->lhs, NULL, 0);
        zc_type_t rt = infer_host_expr_ty(ec, e->rhs, NULL, 0);
        if (lt == ZTY_F32 || rt == ZTY_F32 || strcmp(e->op, "/") == 0) return ZTY_F32;
        return ZTY_I64;
    }
    if (e->kind == ZEX_SELECT) return infer_host_expr_ty(ec, e->lhs, sname_out, sn_cap);
    return ZTY_I64;
}

static void emit_host_expr(const zc_emit_ctx_t *ec, const zc_expr_t *e, FILE *out) {
    if (!e) { fputs("0", out); return; }
    if (e->kind == ZEX_INT) { fprintf(out, "%" PRId64 "LL", e->ival); return; }
    if (e->kind == ZEX_FLOAT) { emit_f32_lit(out, e->fval, true); return; }
    if (e->kind == ZEX_BOOL) { fputs(e->bval ? "true" : "false", out); return; }
    if (e->kind == ZEX_STR) { emit_escaped_cstr(out, e->sval); return; }
    if (e->kind == ZEX_VAR) {
        int64_t cv = 0;
        if (zc_lookup_const(ec->mod, e->name, &cv)) fprintf(out, "%" PRId64 "LL", cv);
        else fputs(e->name, out);
        return;
    }
    if (e->kind == ZEX_FIELD) {
        fputc('(', out); emit_host_expr(ec, e->lhs, out); fprintf(out, ").%s", e->name); return;
    }
    if (e->kind == ZEX_UNARY) {
        fprintf(out, "(%s(", strcmp(e->op, "not") == 0 ? "!" : "-");
        emit_host_expr(ec, e->lhs, out);
        fputs("))", out);
        return;
    }
    if (e->kind == ZEX_SELECT) {
        fputs("((", out); emit_host_expr(ec, e->cond, out);
        fputs(") ? (", out); emit_host_expr(ec, e->lhs, out);
        fputs(") : (", out); emit_host_expr(ec, e->rhs, out);
        fputs("))", out);
        return;
    }
    if (e->kind == ZEX_BINOP) {
        const char *cop = e->op;
        if (strcmp(e->op, "and") == 0) cop = "&&";
        else if (strcmp(e->op, "or") == 0) cop = "||";
        else if (strcmp(e->op, "//") == 0) cop = "/";
        fputs("((", out); emit_host_expr(ec, e->lhs, out);
        fprintf(out, ") %s (", cop); emit_host_expr(ec, e->rhs, out);
        fputs("))", out);
        return;
    }
    if (e->kind == ZEX_LAUNCH) {
        const zc_kernel_t *k = zc_find_kernel(ec->mod, e->name);
        fprintf(out, "zero_%s_cpu(", e->name);
        for (int i = 0; i < e->n_args; ++i) {
            if (i > 0) fputs(", ", out);
            if (k && i < k->n_params && k->params[i].access != ZACC_NONE) {
                const char *q = (k->params[i].access == ZACC_IN) ? "const " : "";
                const char *et = (k->params[i].ty == ZTY_TENSOR_F32) ? "float" : "uint16_t";
                fprintf(out, "(%s%s *)((", q, et);
                emit_host_expr(ec, e->args[i], out);
                fputs(").data)", out);
            } else if (k && i < k->n_params && k->params[i].ty == ZTY_DIM) {
                fputs("(uint64_t)(", out); emit_host_expr(ec, e->args[i], out); fputc(')', out);
            } else {
                emit_host_expr(ec, e->args[i], out);
            }
        }
        fputc(')', out);
        return;
    }
    if (e->kind == ZEX_CALL) {
        /* Dynamic StrBuf builtins */
        if (strcmp(e->name, "buf_new") == 0 && e->n_args == 0) { fputs("zero_nc_buf_new()", out); return; }
        if (strcmp(e->name, "buf_push_str") == 0 && e->n_args == 2) {
            fputs("zero_nc_buf_push_str(", out); emit_host_expr(ec, e->args[0], out); fputs(", ", out); emit_host_expr(ec, e->args[1], out); fputc(')', out); return;
        }
        if (strcmp(e->name, "buf_push_byte") == 0 && e->n_args == 2) {
            fputs("zero_nc_buf_push_byte(", out); emit_host_expr(ec, e->args[0], out); fputs(", (int64_t)(", out); emit_host_expr(ec, e->args[1], out); fputs("))", out); return;
        }
        if (strcmp(e->name, "buf_push_i64") == 0 && e->n_args == 2) {
            fputs("zero_nc_buf_push_i64(", out); emit_host_expr(ec, e->args[0], out); fputs(", (int64_t)(", out); emit_host_expr(ec, e->args[1], out); fputs("))", out); return;
        }
        if (strcmp(e->name, "buf_push_slice") == 0 && e->n_args == 4) {
            fputs("zero_nc_buf_push_slice(", out); emit_host_expr(ec, e->args[0], out); fputs(", ", out); emit_host_expr(ec, e->args[1], out);
            fputs(", (int64_t)(", out); emit_host_expr(ec, e->args[2], out); fputs("), (int64_t)(", out); emit_host_expr(ec, e->args[3], out); fputs("))", out); return;
        }
        if (strcmp(e->name, "buf_str") == 0 && e->n_args == 1) {
            fputs("zero_nc_buf_str(", out); emit_host_expr(ec, e->args[0], out); fputc(')', out); return;
        }
        if (strcmp(e->name, "buf_free") == 0 && e->n_args == 1) {
            fputs("zero_nc_buf_free(", out); emit_host_expr(ec, e->args[0], out); fputc(')', out); return;
        }
        /* Dynamic IVec builtins */
        if (strcmp(e->name, "ivec_new") == 0 && e->n_args == 0) { fputs("zero_nc_ivec_new()", out); return; }
        if (strcmp(e->name, "ivec_push") == 0 && e->n_args == 2) {
            fputs("zero_nc_ivec_push(", out); emit_host_expr(ec, e->args[0], out); fputs(", (int64_t)(", out); emit_host_expr(ec, e->args[1], out); fputs("))", out); return;
        }
        if (strcmp(e->name, "ivec_get") == 0 && e->n_args == 2) {
            fputs("zero_nc_ivec_get(", out); emit_host_expr(ec, e->args[0], out); fputs(", (int64_t)(", out); emit_host_expr(ec, e->args[1], out); fputs("))", out); return;
        }
        if (strcmp(e->name, "ivec_set") == 0 && e->n_args == 3) {
            fputs("zero_nc_ivec_set(", out); emit_host_expr(ec, e->args[0], out); fputs(", (int64_t)(", out); emit_host_expr(ec, e->args[1], out);
            fputs("), (int64_t)(", out); emit_host_expr(ec, e->args[2], out); fputs("))", out); return;
        }
        if (strcmp(e->name, "ivec_len") == 0 && e->n_args == 1) {
            fputs("zero_nc_ivec_len(", out); emit_host_expr(ec, e->args[0], out); fputc(')', out); return;
        }
        if (strcmp(e->name, "ivec_free") == 0 && e->n_args == 1) {
            fputs("zero_nc_ivec_free(", out); emit_host_expr(ec, e->args[0], out); fputc(')', out); return;
        }
        /* String / File / CLI builtins */
        if (strcmp(e->name, "str_eq") == 0 && e->n_args == 2) {
            fputs("(strcmp(", out); emit_host_expr(ec, e->args[0], out); fputs(", ", out); emit_host_expr(ec, e->args[1], out); fputs(") == 0)", out); return;
        }
        if (strcmp(e->name, "str_eq_slice") == 0 && e->n_args == 4) {
            fputs("zero_nc_str_eq_slice(", out); emit_host_expr(ec, e->args[0], out); fputs(", (int64_t)(", out); emit_host_expr(ec, e->args[1], out);
            fputs("), (int64_t)(", out); emit_host_expr(ec, e->args[2], out); fputs("), ", out); emit_host_expr(ec, e->args[3], out); fputc(')', out); return;
        }
        if (strcmp(e->name, "str_slice_eq") == 0 && e->n_args == 5) {
            fputs("zero_nc_str_slice_eq(", out); emit_host_expr(ec, e->args[0], out); fputs(", (int64_t)(", out); emit_host_expr(ec, e->args[1], out);
            fputs("), (int64_t)(", out); emit_host_expr(ec, e->args[2], out); fputs("), (int64_t)(", out); emit_host_expr(ec, e->args[3], out);
            fputs("), (int64_t)(", out); emit_host_expr(ec, e->args[4], out); fputs("))", out); return;
        }
        if (strcmp(e->name, "file_read") == 0 && e->n_args == 1) {
            fputs("zero_nc_file_read(", out); emit_host_expr(ec, e->args[0], out); fputc(')', out); return;
        }
        if (strcmp(e->name, "file_write") == 0 && e->n_args == 2) {
            fputs("zero_nc_file_write(", out); emit_host_expr(ec, e->args[0], out); fputs(", ", out); emit_host_expr(ec, e->args[1], out); fputc(')', out); return;
        }
        if (strcmp(e->name, "args_count") == 0 && e->n_args == 0) { fputs("((int64_t)zero_nc_argc)", out); return; }
        if (strcmp(e->name, "args_get") == 0 && e->n_args == 1) {
            fputs("zero_nc_argv_get((int64_t)(", out); emit_host_expr(ec, e->args[0], out); fputs("))", out); return;
        }
        /* Native tensor builtins */
        if (strcmp(e->name, "tensor_f32") == 0 && e->n_args == 1) {
            fputs("zero_nc_make_tensor(ZERO_DTYPE_F32, (uint64_t)(", out); emit_host_expr(ec, e->args[0], out); fputs("))", out); return;
        }
        if (strcmp(e->name, "tensor_bf16") == 0 && e->n_args == 1) {
            fputs("zero_nc_make_tensor(ZERO_DTYPE_BF16, (uint64_t)(", out); emit_host_expr(ec, e->args[0], out); fputs("))", out); return;
        }
        if (strcmp(e->name, "tensor_fp16") == 0 && e->n_args == 1) {
            fputs("zero_nc_make_tensor(ZERO_DTYPE_FP16, (uint64_t)(", out); emit_host_expr(ec, e->args[0], out); fputs("))", out); return;
        }
        if (strcmp(e->name, "tensor_fill") == 0 && e->n_args == 2) {
            fputs("zero_tensor_fill_f32(&(", out); emit_host_expr(ec, e->args[0], out); fputs("), (float)(", out); emit_host_expr(ec, e->args[1], out); fputs("))", out); return;
        }
        if (strcmp(e->name, "tensor_get") == 0 && e->n_args == 2) {
            fputs("zero_nc_tensor_get(&(", out); emit_host_expr(ec, e->args[0], out); fputs("), (uint64_t)(", out); emit_host_expr(ec, e->args[1], out); fputs("))", out); return;
        }
        if (strcmp(e->name, "tensor_set") == 0 && e->n_args == 3) {
            fputs("zero_nc_tensor_set(&(", out); emit_host_expr(ec, e->args[0], out); fputs("), (uint64_t)(", out);
            emit_host_expr(ec, e->args[1], out); fputs("), (float)(", out); emit_host_expr(ec, e->args[2], out); fputs("))", out); return;
        }
        if (strcmp(e->name, "tensor_len") == 0 && e->n_args == 1) {
            fputs("((int64_t)((", out); emit_host_expr(ec, e->args[0], out); fputs(").numel))", out); return;
        }
        if (strcmp(e->name, "tensor_free") == 0 && e->n_args == 1) {
            fputs("zero_tensor_free(&(", out); emit_host_expr(ec, e->args[0], out); fputs("))", out); return;
        }
        /* Rich ND-Tensor math & persistence builtins */
        if (strcmp(e->name, "tensor_zeros") == 0 && e->n_args == 1) {
            fputs("zero_nc_make_tensor(ZERO_DTYPE_F32, (uint64_t)(", out); emit_host_expr(ec, e->args[0], out); fputs("))", out); return;
        }
        if (strcmp(e->name, "tensor_ones") == 0 && e->n_args == 1) {
            fputs("zero_nc_make_tensor_filled(ZERO_DTYPE_F32, (uint64_t)(", out); emit_host_expr(ec, e->args[0], out); fputs("), 1.0f)", out); return;
        }
        if (strcmp(e->name, "tensor_copy") == 0 && e->n_args == 2) {
            fputs("zero_tensor_copy(&(", out); emit_host_expr(ec, e->args[0], out); fputs("), &(", out); emit_host_expr(ec, e->args[1], out); fputs("))", out); return;
        }
        if (strcmp(e->name, "tensor_sum") == 0 && e->n_args == 1) {
            fputs("zero_tensor_sum_f32(&(", out); emit_host_expr(ec, e->args[0], out); fputs("))", out); return;
        }
        if (strcmp(e->name, "tensor_max") == 0 && e->n_args == 1) {
            fputs("zero_tensor_max_f32(&(", out); emit_host_expr(ec, e->args[0], out); fputs("))", out); return;
        }
        if (strcmp(e->name, "tensor_dot") == 0 && e->n_args == 2) {
            fputs("zero_tensor_dot_f32(&(", out); emit_host_expr(ec, e->args[0], out); fputs("), &(", out); emit_host_expr(ec, e->args[1], out); fputs("))", out); return;
        }
        if (strcmp(e->name, "tensor_l2_norm") == 0 && e->n_args == 1) {
            fputs("zero_tensor_l2_norm_f32(&(", out); emit_host_expr(ec, e->args[0], out); fputs("))", out); return;
        }
        if (strcmp(e->name, "tensor_add") == 0 && e->n_args == 3) {
            fputs("zero_tensor_add_f32(&(", out); emit_host_expr(ec, e->args[0], out); fputs("), &(", out); emit_host_expr(ec, e->args[1], out);
            fputs("), &(", out); emit_host_expr(ec, e->args[2], out); fputs("))", out); return;
        }
        if (strcmp(e->name, "tensor_mul") == 0 && e->n_args == 3) {
            fputs("zero_tensor_mul_f32(&(", out); emit_host_expr(ec, e->args[0], out); fputs("), &(", out); emit_host_expr(ec, e->args[1], out);
            fputs("), &(", out); emit_host_expr(ec, e->args[2], out); fputs("))", out); return;
        }
        if (strcmp(e->name, "tensor_scale") == 0 && e->n_args == 3) {
            fputs("zero_tensor_scale_f32(&(", out); emit_host_expr(ec, e->args[0], out); fputs("), (float)(", out); emit_host_expr(ec, e->args[1], out);
            fputs("), &(", out); emit_host_expr(ec, e->args[2], out); fputs("))", out); return;
        }
        if (strcmp(e->name, "tensor_matmul") == 0 && e->n_args == 6) {
            fputs("zero_tensor_matmul_f32(&(", out); emit_host_expr(ec, e->args[0], out); fputs("), &(", out); emit_host_expr(ec, e->args[1], out);
            fputs("), &(", out); emit_host_expr(ec, e->args[2], out); fputs("), (uint64_t)(", out); emit_host_expr(ec, e->args[3], out);
            fputs("), (uint64_t)(", out); emit_host_expr(ec, e->args[4], out); fputs("), (uint64_t)(", out); emit_host_expr(ec, e->args[5], out); fputs("))", out); return;
        }
        if (strcmp(e->name, "tensor_save") == 0 && e->n_args == 2) {
            fputs("zero_tensor_save(&(", out); emit_host_expr(ec, e->args[0], out); fputs("), ", out); emit_host_expr(ec, e->args[1], out); fputc(')', out); return;
        }
        if (strcmp(e->name, "tensor_load") == 0 && e->n_args == 1) {
            fputs("zero_nc_load_tensor(", out); emit_host_expr(ec, e->args[0], out); fputc(')', out); return;
        }
        /* Native TCP / HTTP / JSON / OS / Z3 FFI / Collective builtins */
        if (strcmp(e->name, "tcp_listen") == 0 && e->n_args == 1) {
            fputs("zero_tcp_listen((int64_t)(", out); emit_host_expr(ec, e->args[0], out); fputs("))", out); return;
        }
        if (strcmp(e->name, "tcp_local_port") == 0 && e->n_args == 1) {
            fputs("zero_tcp_local_port((int64_t)(", out); emit_host_expr(ec, e->args[0], out); fputs("))", out); return;
        }
        if (strcmp(e->name, "tcp_accept") == 0 && e->n_args == 1) {
            fputs("zero_tcp_accept((int64_t)(", out); emit_host_expr(ec, e->args[0], out); fputs("))", out); return;
        }
        if (strcmp(e->name, "tcp_connect") == 0 && e->n_args == 2) {
            fputs("zero_tcp_connect(", out); emit_host_expr(ec, e->args[0], out); fputs(", (int64_t)(", out); emit_host_expr(ec, e->args[1], out); fputs("))", out); return;
        }
        if (strcmp(e->name, "tcp_send") == 0 && e->n_args == 2) {
            fputs("zero_tcp_send((int64_t)(", out); emit_host_expr(ec, e->args[0], out); fputs("), ", out); emit_host_expr(ec, e->args[1], out); fputc(')', out); return;
        }
        if (strcmp(e->name, "tcp_recv") == 0 && e->n_args == 2) {
            fputs("zero_tcp_recv((int64_t)(", out); emit_host_expr(ec, e->args[0], out); fputs("), (int64_t)(", out); emit_host_expr(ec, e->args[1], out); fputs("))", out); return;
        }
        if (strcmp(e->name, "tcp_close") == 0 && e->n_args == 1) {
            fputs("zero_tcp_close((int64_t)(", out); emit_host_expr(ec, e->args[0], out); fputs("))", out); return;
        }
        if (strcmp(e->name, "http_get") == 0 && e->n_args == 3) {
            fputs("zero_http_get(", out); emit_host_expr(ec, e->args[0], out); fputs(", (int64_t)(", out); emit_host_expr(ec, e->args[1], out);
            fputs("), ", out); emit_host_expr(ec, e->args[2], out); fputc(')', out); return;
        }
        if (strcmp(e->name, "http_post") == 0 && e->n_args == 4) {
            fputs("zero_http_post(", out); emit_host_expr(ec, e->args[0], out); fputs(", (int64_t)(", out); emit_host_expr(ec, e->args[1], out);
            fputs("), ", out); emit_host_expr(ec, e->args[2], out); fputs(", ", out); emit_host_expr(ec, e->args[3], out); fputc(')', out); return;
        }
        if (strcmp(e->name, "http_respond") == 0 && e->n_args == 4) {
            fputs("zero_http_respond((int64_t)(", out); emit_host_expr(ec, e->args[0], out); fputs("), (int64_t)(", out); emit_host_expr(ec, e->args[1], out);
            fputs("), ", out); emit_host_expr(ec, e->args[2], out); fputs(", ", out); emit_host_expr(ec, e->args[3], out); fputc(')', out); return;
        }
        if (strcmp(e->name, "json_has_key") == 0 && e->n_args == 2) {
            fputs("zero_json_has_key(", out); emit_host_expr(ec, e->args[0], out); fputs(", ", out); emit_host_expr(ec, e->args[1], out); fputc(')', out); return;
        }
        if (strcmp(e->name, "json_get_str") == 0 && e->n_args == 2) {
            fputs("zero_json_get_str(", out); emit_host_expr(ec, e->args[0], out); fputs(", ", out); emit_host_expr(ec, e->args[1], out); fputc(')', out); return;
        }
        if (strcmp(e->name, "json_get_i64") == 0 && e->n_args == 2) {
            fputs("zero_json_get_i64(", out); emit_host_expr(ec, e->args[0], out); fputs(", ", out); emit_host_expr(ec, e->args[1], out); fputc(')', out); return;
        }
        if (strcmp(e->name, "json_escape") == 0 && e->n_args == 1) {
            fputs("zero_json_escape(", out); emit_host_expr(ec, e->args[0], out); fputc(')', out); return;
        }
        if (strcmp(e->name, "env_get") == 0 && e->n_args == 1) {
            fputs("zero_env_get(", out); emit_host_expr(ec, e->args[0], out); fputc(')', out); return;
        }
        if (strcmp(e->name, "dir_create") == 0 && e->n_args == 1) {
            fputs("zero_dir_create(", out); emit_host_expr(ec, e->args[0], out); fputc(')', out); return;
        }
        if (strcmp(e->name, "exec_cmd") == 0 && e->n_args == 1) {
            fputs("zero_exec_cmd(", out); emit_host_expr(ec, e->args[0], out); fputc(')', out); return;
        }
        if (strcmp(e->name, "z3_check_smt2") == 0 && e->n_args == 1) {
            fputs("zero_z3_smt2_check(", out); emit_host_expr(ec, e->args[0], out); fputs(", 3000u)", out); return;
        }
        if (strcmp(e->name, "z3_last_model") == 0 && e->n_args == 0) {
            fputs("zero_z3_last_model()", out); return;
        }
        if (strcmp(e->name, "dist_allreduce_avg") == 0 && e->n_args == 4) {
            fputs("zero_dist_allreduce(", out); emit_host_expr(ec, e->args[0], out); fputs(", (int64_t)(", out); emit_host_expr(ec, e->args[1], out);
            fputs("), (float)(", out); emit_host_expr(ec, e->args[2], out); fputs("), ZERO_COLL_ALLREDUCE_AVG, &(", out); emit_host_expr(ec, e->args[3], out); fputs("))", out); return;
        }
        if (strcmp(e->name, "dist_allreduce_sum") == 0 && e->n_args == 3) {
            fputs("zero_dist_allreduce(", out); emit_host_expr(ec, e->args[0], out); fputs(", (int64_t)(", out); emit_host_expr(ec, e->args[1], out);
            fputs("), 1.0f, ZERO_COLL_ALLREDUCE_SUM, &(", out); emit_host_expr(ec, e->args[2], out); fputs("))", out); return;
        }
        if (strcmp(e->name, "dist_broadcast") == 0 && e->n_args == 4) {
            fputs("zero_dist_broadcast(", out); emit_host_expr(ec, e->args[0], out); fputs(", (int64_t)(", out); emit_host_expr(ec, e->args[1], out);
            fputs("), (bool)(", out); emit_host_expr(ec, e->args[2], out); fputs("), &(", out); emit_host_expr(ec, e->args[3], out); fputs("))", out); return;
        }
        if (strcmp(e->name, "dist_barrier") == 0 && e->n_args == 2) {
            fputs("zero_dist_barrier(", out); emit_host_expr(ec, e->args[0], out); fputs(", (int64_t)(", out); emit_host_expr(ec, e->args[1], out); fputs("))", out); return;
        }
        if (strcmp(e->name, "dist_diloco_step") == 0 && e->n_args == 5) {
            fputs("zero_dist_diloco_outer_step(&(", out); emit_host_expr(ec, e->args[0], out); fputs("), &(", out); emit_host_expr(ec, e->args[1], out);
            fputs("), &(", out); emit_host_expr(ec, e->args[2], out); fputs("), (float)(", out); emit_host_expr(ec, e->args[3], out);
            fputs("), (float)(", out); emit_host_expr(ec, e->args[4], out); fputs("))", out); return;
        }
        if (strcmp(e->name, "str_len") == 0 && e->n_args == 1) {
            fputs("((int64_t)strlen(", out); emit_host_expr(ec, e->args[0], out); fputs("))", out); return;
        }
        if (strcmp(e->name, "str_byte") == 0 && e->n_args == 2) {
            fputs("((int64_t)(unsigned char)(", out); emit_host_expr(ec, e->args[0], out); fputs(")[", out); emit_host_expr(ec, e->args[1], out); fputs("])", out); return;
        }
        if (strcmp(e->name, "f32") == 0 && e->n_args == 1) {
            fputs("((float)(", out); emit_host_expr(ec, e->args[0], out); fputs("))", out); return;
        }
        if (strcmp(e->name, "i64") == 0 && e->n_args == 1) {
            fputs("((int64_t)(", out); emit_host_expr(ec, e->args[0], out); fputs("))", out); return;
        }
        if (strcmp(e->name, "i32") == 0 && e->n_args == 1) {
            fputs("((int32_t)(", out); emit_host_expr(ec, e->args[0], out); fputs("))", out); return;
        }
        if (strcmp(e->name, "assert") == 0 && e->n_args == 1) {
            fputs("zero_nc_assert((bool)(", out); emit_host_expr(ec, e->args[0], out); fprintf(out, "), %d)", e->line); return;
        }
        const char *mfn = NULL;
        if (strcmp(e->name, "sqrt") == 0) mfn = "sqrtf";
        else if (strcmp(e->name, "exp") == 0) mfn = "expf";
        else if (strcmp(e->name, "log") == 0) mfn = "logf";
        else if (strcmp(e->name, "sin") == 0) mfn = "sinf";
        else if (strcmp(e->name, "cos") == 0) mfn = "cosf";
        else if (strcmp(e->name, "abs") == 0) mfn = "fabsf";
        if (mfn && e->n_args == 1) {
            fprintf(out, "%s((float)(", mfn); emit_host_expr(ec, e->args[0], out); fputs("))", out); return;
        }
        if ((strcmp(e->name, "max") == 0 || strcmp(e->name, "min") == 0) && e->n_args == 2) {
            fprintf(out, "%s((float)(", strcmp(e->name, "max") == 0 ? "fmaxf" : "fminf");
            emit_host_expr(ec, e->args[0], out); fputs("), (float)(", out);
            emit_host_expr(ec, e->args[1], out); fputs("))", out); return;
        }
        if (zc_find_struct(ec->mod, e->name)) {
            fprintf(out, "(%s){", e->name);
            for (int i = 0; i < e->n_args; ++i) {
                if (i > 0) fputs(", ", out);
                emit_host_expr(ec, e->args[i], out);
            }
            fputc('}', out);
            return;
        }
        fprintf(out, "zfn_%s(", e->name);
        for (int i = 0; i < e->n_args; ++i) {
            if (i > 0) fputs(", ", out);
            emit_host_expr(ec, e->args[i], out);
        }
        fputc(')', out);
    }
}

static void emit_host_stmts(zc_emit_ctx_t *ec, zc_stmt_t *const *stmts, int n, FILE *out, int ind) {
    for (int i = 0; i < n; ++i) {
        const zc_stmt_t *st = stmts[i];
        if (st->kind == ZST_LET || st->kind == ZST_VAR) {
            char sn[ZC_MAX_NAME] = "";
            zc_type_t ty = st->has_decl_ty ? st->decl_ty : infer_host_expr_ty(ec, st->expr, sn, sizeof(sn));
            const char *use_sn = st->has_decl_ty ? st->struct_type_name : sn;
            ec_add_var(ec, st->name, ty, use_sn);
            fprintf(out, "%*s%s %s = ", ind, "", c_type_str(ty, use_sn), st->name);
            emit_host_expr(ec, st->expr, out);
            fputs(";\n", out);
        } else if (st->kind == ZST_ASSIGN) {
            fprintf(out, "%*s%s = ", ind, "", st->name);
            emit_host_expr(ec, st->expr, out);
            fputs(";\n", out);
        } else if (st->kind == ZST_FIELD_ASSIGN) {
            fprintf(out, "%*s%s.%s = ", ind, "", st->name, st->field);
            emit_host_expr(ec, st->expr, out);
            fputs(";\n", out);
        } else if (st->kind == ZST_BREAK) {
            fprintf(out, "%*sbreak;\n", ind, "");
        } else if (st->kind == ZST_CONTINUE) {
            fprintf(out, "%*scontinue;\n", ind, "");
        } else if (st->kind == ZST_RETURN) {
            if (st->expr) {
                fprintf(out, "%*sreturn ", ind, "");
                emit_host_expr(ec, st->expr, out);
                fputs(";\n", out);
            } else {
                fprintf(out, "%*sreturn;\n", ind, "");
            }
        } else if (st->kind == ZST_EXPR && st->expr && st->expr->kind == ZEX_CALL && strcmp(st->expr->name, "print") == 0) {
            for (int a = 0; a < st->expr->n_args; ++a) {
                const zc_expr_t *arg = st->expr->args[a];
                zc_type_t aty = infer_host_expr_ty(ec, arg, NULL, 0);
                if (aty == ZTY_STR) {
                    fprintf(out, "%*sfputs(", ind, ""); emit_host_expr(ec, arg, out); fputs(", stdout);\n", out);
                } else if (aty == ZTY_F32) {
                    fprintf(out, "%*sprintf(\"%%.6f\", (double)(", ind, ""); emit_host_expr(ec, arg, out); fputs("));\n", out);
                } else if (aty == ZTY_BOOL) {
                    fprintf(out, "%*sfputs((", ind, ""); emit_host_expr(ec, arg, out); fputs(") ? \"true\" : \"false\", stdout);\n", out);
                } else {
                    fprintf(out, "%*sprintf(\"%%\" PRId64, (int64_t)(", ind, ""); emit_host_expr(ec, arg, out); fputs("));\n", out);
                }
            }
            fprintf(out, "%*sputchar('\\n');\n", ind, "");
        } else if (st->kind == ZST_EXPR) {
            fprintf(out, "%*s", ind, "");
            emit_host_expr(ec, st->expr, out);
            fputs(";\n", out);
        } else if (st->kind == ZST_IF) {
            fprintf(out, "%*sif ((bool)(", ind, ""); emit_host_expr(ec, st->cond, out); fputs(")) {\n", out);
            int sv = ec->n_vars;
            emit_host_stmts(ec, st->then_body, st->n_then, out, ind + 4);
            ec->n_vars = sv;
            if (st->n_else > 0) {
                fprintf(out, "%*s} else {\n", ind, "");
                emit_host_stmts(ec, st->else_body, st->n_else, out, ind + 4);
                ec->n_vars = sv;
            }
            fprintf(out, "%*s}\n", ind, "");
        } else if (st->kind == ZST_WHILE) {
            fprintf(out, "%*swhile ((bool)(", ind, ""); emit_host_expr(ec, st->cond, out); fputs(")) {\n", out);
            int sv = ec->n_vars;
            emit_host_stmts(ec, st->then_body, st->n_then, out, ind + 4);
            ec->n_vars = sv;
            fprintf(out, "%*s}\n", ind, "");
        } else if (st->kind == ZST_FOR) {
            int sv = ec->n_vars;
            ec_add_var(ec, st->name, ZTY_I64, NULL);
            int tid = ++ec->tmp_id;
            fprintf(out, "%*s{\n%*s    const int64_t _zstop_%d = (int64_t)(", ind, "", ind, "", tid);
            emit_host_expr(ec, st->stop, out);
            fputs(");\n", out);
            fprintf(out, "%*s    for (int64_t %s = (int64_t)(", ind, "", st->name);
            emit_host_expr(ec, st->start, out);
            fprintf(out, "); %s < _zstop_%d; %s += %" PRId64 "LL) {\n", st->name, tid, st->name, st->step);
            emit_host_stmts(ec, st->then_body, st->n_then, out, ind + 8);
            fprintf(out, "%*s    }\n%*s}\n", ind, "", ind, "");
            ec->n_vars = sv;
        }
    }
}

bool zc_emit_standalone_c11(const zc_module_t *mod, FILE *out, int cpu_subgroup) {
    fputs("/* Generated natively by Tbench Zero Stage-3 Compiler (zeroc, zero Python runtime) */\n", out);
    fputs("#include \"zero_tensor.h\"\n#include \"zero_std.h\"\n#include \"zero_dist.h\"\n", out);
    fputs("#include <inttypes.h>\n#include <math.h>\n#include <stdbool.h>\n#include <stdint.h>\n#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n\n", out);
    emit_c11_kernel_helpers(out);
    fputs(
        "static int zero_nc_argc = 0;\n"
        "static char **zero_nc_argv = NULL;\n"
        "static ZERO_NC_UNUSED inline const char *zero_nc_argv_get(int64_t i) {\n"
        "    if (i < 0 || i >= (int64_t)zero_nc_argc || !zero_nc_argv) return \"\";\n"
        "    return zero_nc_argv[i];\n"
        "}\n"
        "typedef struct zero_strbuf_impl { char *data; size_t len; size_t cap; } *zero_strbuf_t;\n"
        "static ZERO_NC_UNUSED inline zero_strbuf_t zero_nc_buf_new(void) {\n"
        "    zero_strbuf_t b = (zero_strbuf_t)malloc(sizeof(struct zero_strbuf_impl));\n"
        "    b->cap = 256; b->len = 0; b->data = (char *)malloc(b->cap); b->data[0] = '\\0'; return b;\n"
        "}\n"
        "static ZERO_NC_UNUSED inline void zero_nc_buf_grow(zero_strbuf_t b, size_t add) {\n"
        "    while (b->len + add + 1 > b->cap) { b->cap *= 2; b->data = (char *)realloc(b->data, b->cap); }\n"
        "}\n"
        "static ZERO_NC_UNUSED inline void zero_nc_buf_push_str(zero_strbuf_t b, const char *s) {\n"
        "    if (!s) return;\n"
        "    size_t n = strlen(s); zero_nc_buf_grow(b, n); memcpy(b->data + b->len, s, n); b->len += n; b->data[b->len] = '\\0';\n"
        "}\n"
        "static ZERO_NC_UNUSED inline void zero_nc_buf_push_byte(zero_strbuf_t b, int64_t c) {\n"
        "    zero_nc_buf_grow(b, 1); b->data[b->len++] = (char)(c & 0xff); b->data[b->len] = '\\0';\n"
        "}\n"
        "static ZERO_NC_UNUSED inline void zero_nc_buf_push_i64(zero_strbuf_t b, int64_t v) {\n"
        "    char tmp[32]; snprintf(tmp, sizeof(tmp), \"%\" PRId64, v); zero_nc_buf_push_str(b, tmp);\n"
        "}\n"
        "static ZERO_NC_UNUSED inline void zero_nc_buf_push_slice(zero_strbuf_t b, const char *src, int64_t pos, int64_t len) {\n"
        "    if (!src || pos < 0 || len <= 0) return;\n"
        "    zero_nc_buf_grow(b, (size_t)len); memcpy(b->data + b->len, src + pos, (size_t)len); b->len += (size_t)len; b->data[b->len] = '\\0';\n"
        "}\n"
        "static ZERO_NC_UNUSED inline const char *zero_nc_buf_str(zero_strbuf_t b) { return (b && b->data) ? b->data : \"\"; }\n"
        "static ZERO_NC_UNUSED inline void zero_nc_buf_free(zero_strbuf_t b) { if (b) { free(b->data); free(b); } }\n"
        "typedef struct zero_ivec_impl { int64_t *data; size_t len; size_t cap; } *zero_ivec_t;\n"
        "static ZERO_NC_UNUSED inline zero_ivec_t zero_nc_ivec_new(void) {\n"
        "    zero_ivec_t v = (zero_ivec_t)malloc(sizeof(struct zero_ivec_impl));\n"
        "    v->cap = 64; v->len = 0; v->data = (int64_t *)malloc(v->cap * sizeof(int64_t)); return v;\n"
        "}\n"
        "static ZERO_NC_UNUSED inline void zero_nc_ivec_push(zero_ivec_t v, int64_t x) {\n"
        "    if (v->len >= v->cap) { v->cap *= 2; v->data = (int64_t *)realloc(v->data, v->cap * sizeof(int64_t)); }\n"
        "    v->data[v->len++] = x;\n"
        "}\n"
        "static ZERO_NC_UNUSED inline int64_t zero_nc_ivec_get(zero_ivec_t v, int64_t i) {\n"
        "    if (i < 0 || (size_t)i >= v->len) { fprintf(stderr, \"IVec OOB get %\" PRId64 \"\\n\", i); exit(1); }\n"
        "    return v->data[i];\n"
        "}\n"
        "static ZERO_NC_UNUSED inline void zero_nc_ivec_set(zero_ivec_t v, int64_t i, int64_t x) {\n"
        "    if (i < 0 || (size_t)i >= v->len) { fprintf(stderr, \"IVec OOB set %\" PRId64 \"\\n\", i); exit(1); }\n"
        "    v->data[i] = x;\n"
        "}\n"
        "static ZERO_NC_UNUSED inline int64_t zero_nc_ivec_len(zero_ivec_t v) { return (int64_t)v->len; }\n"
        "static ZERO_NC_UNUSED inline void zero_nc_ivec_free(zero_ivec_t v) { if (v) { free(v->data); free(v); } }\n"
        "static ZERO_NC_UNUSED inline bool zero_nc_str_eq_slice(const char *src, int64_t pos, int64_t len, const char *lit) {\n"
        "    if (!src || !lit || pos < 0 || len < 0) return false;\n"
        "    if ((int64_t)strlen(lit) != len) return false;\n"
        "    return memcmp(src + pos, lit, (size_t)len) == 0;\n"
        "}\n"
        "static ZERO_NC_UNUSED inline bool zero_nc_str_slice_eq(const char *src, int64_t p1, int64_t l1, int64_t p2, int64_t l2) {\n"
        "    if (!src || l1 != l2 || p1 < 0 || p2 < 0 || l1 < 0) return false;\n"
        "    return memcmp(src + p1, src + p2, (size_t)l1) == 0;\n"
        "}\n"
        "static ZERO_NC_UNUSED inline const char *zero_nc_file_read(const char *path) {\n"
        "    FILE *f = fopen(path, \"rb\");\n"
        "    if (!f) return \"\";\n"
        "    fseek(f, 0, SEEK_END); long sz = ftell(f);\n"
        "    if (sz < 0) { fclose(f); return \"\"; }\n"
        "    rewind(f);\n"
        "    char *b = (char *)malloc((size_t)sz + 1); size_t got = fread(b, 1, (size_t)sz, f); b[got] = '\\0'; fclose(f); return b;\n"
        "}\n"
        "static ZERO_NC_UNUSED inline int32_t zero_nc_file_write(const char *path, const char *content) {\n"
        "    FILE *f = fopen(path, \"wb\");\n"
        "    if (!f) return 1;\n"
        "    if (content) { fputs(content, f); }\n"
        "    fclose(f); return 0;\n"
        "}\n"
        "static ZERO_NC_UNUSED inline zero_tensor_t zero_nc_make_tensor(zero_dtype_t dt, uint64_t n) {\n"
        "    zero_tensor_t t; uint64_t sh[1] = {n};\n"
        "    if (zero_tensor_alloc(&t, dt, 1, sh) != 0) { fprintf(stderr, \"OOM allocating tensor\\n\"); exit(1); }\n"
        "    return t;\n"
        "}\n"
        "static ZERO_NC_UNUSED inline zero_tensor_t zero_nc_make_tensor_filled(zero_dtype_t dt, uint64_t n, float v) {\n"
        "    zero_tensor_t t = zero_nc_make_tensor(dt, n);\n"
        "    zero_tensor_fill_f32(&t, v);\n"
        "    return t;\n"
        "}\n"
        "static ZERO_NC_UNUSED inline zero_tensor_t zero_nc_load_tensor(const char *path) {\n"
        "    zero_tensor_t t; memset(&t, 0, sizeof(t));\n"
        "    if (zero_tensor_load(&t, path) != 0) { fprintf(stderr, \"Failed loading tensor: %s\\n\", path ? path : \"\"); exit(1); }\n"
        "    return t;\n"
        "}\n"
        "static ZERO_NC_UNUSED inline float zero_nc_tensor_get(const zero_tensor_t *t, uint64_t i) {\n"
        "    if (i >= t->numel) { fprintf(stderr, \"Host tensor_get OOB: %\" PRIu64 \" >= %\" PRIu64 \"\\n\", i, t->numel); exit(1); }\n"
        "    if (t->dtype == ZERO_DTYPE_F32) return ((const float *)t->data)[i];\n"
        "    if (t->dtype == ZERO_DTYPE_BF16) return zero_rt_bf16_to_f32(((const uint16_t *)t->data)[i]);\n"
        "    return zero_rt_fp16_to_f32(((const uint16_t *)t->data)[i]);\n"
        "}\n"
        "static ZERO_NC_UNUSED inline void zero_nc_tensor_set(zero_tensor_t *t, uint64_t i, float v) {\n"
        "    if (i >= t->numel) { fprintf(stderr, \"Host tensor_set OOB: %\" PRIu64 \" >= %\" PRIu64 \"\\n\", i, t->numel); exit(1); }\n"
        "    if (t->dtype == ZERO_DTYPE_F32) ((float *)t->data)[i] = v;\n"
        "    else if (t->dtype == ZERO_DTYPE_BF16) ((uint16_t *)t->data)[i] = zero_rt_f32_to_bf16(v);\n"
        "    else ((uint16_t *)t->data)[i] = zero_rt_f32_to_fp16(v);\n"
        "}\n"
        "static ZERO_NC_UNUSED inline void zero_nc_assert(bool cond, int line) {\n"
        "    if (!cond) { fprintf(stderr, \"Zero assertion failed at line %d\\n\", line); exit(1); }\n"
        "}\n\n",
        out
    );

    for (int i = 0; i < mod->n_structs; ++i) {
        const zc_struct_t *st = &mod->structs[i];
        fprintf(out, "typedef struct {\n");
        for (int f = 0; f < st->n_fields; ++f) {
            fprintf(out, "    %s %s;\n", c_type_str(st->field_types[f], NULL), st->field_names[f]);
        }
        fprintf(out, "} %s;\n\n", st->name);
    }

    for (int i = 0; i < mod->n_kernels; ++i) {
        emit_kernel_c11_fn(mod, &mod->kernels[i], out, cpu_subgroup, true);
    }

    for (int i = 0; i < mod->n_funcs; ++i) {
        const zc_func_t *fn = &mod->funcs[i];
        fprintf(out, "static %s zfn_%s(", c_type_str(fn->ret_ty, fn->ret_struct), fn->name);
        if (fn->n_params == 0) fputs("void", out);
        for (int p = 0; p < fn->n_params; ++p) {
            if (p > 0) fputs(", ", out);
            fprintf(out, "%s %s", c_type_str(fn->params[p].ty, fn->params[p].struct_name), fn->params[p].name);
        }
        fputs(");\n", out);
    }
    if (mod->n_funcs > 0) fputc('\n', out);

    bool has_main = false;
    zc_type_t main_ret = ZTY_I32;
    for (int i = 0; i < mod->n_funcs; ++i) {
        const zc_func_t *fn = &mod->funcs[i];
        if (strcmp(fn->name, "main") == 0) { has_main = true; main_ret = fn->ret_ty; }
        zc_emit_ctx_t ec;
        memset(&ec, 0, sizeof(ec));
        ec.mod = mod;
        fprintf(out, "static %s zfn_%s(", c_type_str(fn->ret_ty, fn->ret_struct), fn->name);
        if (fn->n_params == 0) fputs("void", out);
        for (int p = 0; p < fn->n_params; ++p) {
            if (p > 0) fputs(", ", out);
            fprintf(out, "%s %s", c_type_str(fn->params[p].ty, fn->params[p].struct_name), fn->params[p].name);
            ec_add_var(&ec, fn->params[p].name, fn->params[p].ty, fn->params[p].struct_name);
        }
        fputs(") {\n", out);
        emit_host_stmts(&ec, fn->body, fn->n_body, out, 4);
        fputs("}\n\n", out);
    }

    if (has_main) {
        fputs("int main(int argc, char **argv) {\n    zero_nc_argc = argc; zero_nc_argv = argv;\n", out);
        if (main_ret == ZTY_VOID) fputs("    zfn_main(); return 0;\n}\n", out);
        else fputs("    return (int)zfn_main();\n}\n", out);
    }
    return true;
}

/* ============================================================================
 * 3. Full Native NVIDIA CUDA & AMD ROCm HIP C++17 Codegen
 * ============================================================================ */

static void emit_gpu_lin_off(const zc_kc_t *kc, const zc_param_t *tp, zc_expr_t *const *idxs, FILE *out, void (*emit_e)(const zc_kc_t *, const zc_expr_t *, const zc_target_t *, FILE *), const zc_target_t *t) {
    for (int ax = 0; ax < tp->n_dims; ++ax) {
        if (ax > 0) fputc('(', out);
    }
    fputs("(uint64_t)(", out);
    emit_e(kc, idxs[0], t, out);
    fputc(')', out);
    for (int ax = 1; ax < tp->n_dims; ++ax) {
        if (tp->dims[ax].is_const) fprintf(out, " * %" PRId64 "ULL + (uint64_t)(", tp->dims[ax].const_val);
        else fprintf(out, " * (uint64_t)(%s) + (uint64_t)(", tp->dims[ax].name);
        emit_e(kc, idxs[ax], t, out);
        fputs("))", out);
    }
}

static void gpu_emit_expr(const zc_kc_t *kc, const zc_expr_t *e, const zc_target_t *t, FILE *out) {
    if (!e) { fputs("0", out); return; }
    if (e->kind == ZEX_INT) { fprintf(out, "%" PRId64 "LL", e->ival); return; }
    if (e->kind == ZEX_FLOAT) { emit_f32_lit(out, e->fval, true); return; }
    if (e->kind == ZEX_BOOL) { fputs(e->bval ? "true" : "false", out); return; }
    if (e->kind == ZEX_VAR) {
        int64_t cv = 0;
        if (zc_lookup_const(kc->mod, e->name, &cv)) { fprintf(out, "%" PRId64 "LL", cv); return; }
        const zc_param_t *p = k_find_param(kc->k, e->name);
        if (p && p->ty == ZTY_DIM) fprintf(out, "((int64_t)(%s))", e->name);
        else fputs(e->name, out);
        return;
    }
    if (e->kind == ZEX_CALL) {
        if (strcmp(e->name, "bid") == 0) {
            fputs((e->n_args > 0 && e->args[0]->ival == 1) ? "((int64_t)blockIdx.y)" : "((int64_t)blockIdx.x)", out);
            return;
        }
        if (strcmp(e->name, "tid") == 0) {
            fputs((e->n_args > 0 && e->args[0]->ival == 1) ? "((int64_t)threadIdx.y)" : "((int64_t)threadIdx.x)", out);
            return;
        }
        if (strcmp(e->name, "ceildiv") == 0 && e->n_args == 2) {
            fputs("(((", out); gpu_emit_expr(kc, e->args[0], t, out);
            fputs(") + (", out); gpu_emit_expr(kc, e->args[1], t, out);
            fputs(") - 1LL) / (", out); gpu_emit_expr(kc, e->args[1], t, out);
            fputs("))", out);
            return;
        }
        if (strcmp(e->name, "f32") == 0 && e->n_args == 1) {
            fputs("((float)(", out); gpu_emit_expr(kc, e->args[0], t, out); fputs("))", out); return;
        }
        const char *mfn = NULL;
        if (strcmp(e->name, "sqrt") == 0) mfn = "sqrtf";
        else if (strcmp(e->name, "exp") == 0) mfn = "expf";
        else if (strcmp(e->name, "log") == 0) mfn = "logf";
        else if (strcmp(e->name, "sin") == 0) mfn = "sinf";
        else if (strcmp(e->name, "cos") == 0) mfn = "cosf";
        else if (strcmp(e->name, "abs") == 0) mfn = "fabsf";
        if (mfn && e->n_args == 1) {
            fprintf(out, "%s(", mfn); gpu_emit_expr(kc, e->args[0], t, out); fputc(')', out); return;
        }
        if ((strcmp(e->name, "max") == 0 || strcmp(e->name, "min") == 0) && e->n_args == 2) {
            fprintf(out, "%s(", strcmp(e->name, "max") == 0 ? "fmaxf" : "fminf");
            gpu_emit_expr(kc, e->args[0], t, out); fputs(", ", out);
            gpu_emit_expr(kc, e->args[1], t, out); fputc(')', out); return;
        }
        if (strcmp(e->name, "dot4") == 0 && e->n_args == 2) {
            fputs("zero_dot4(", out); gpu_emit_expr(kc, e->args[0], t, out); fputs(", ", out); gpu_emit_expr(kc, e->args[1], t, out); fputc(')', out); return;
        }
        if ((strcmp(e->name, "block_sum") == 0 || strcmp(e->name, "block_max") == 0) && e->n_args == 1) {
            int64_t bt = kc->k->block[0] * (kc->k->n_block > 1 ? kc->k->block[1] : 1);
            fprintf(out, "zero_%s<%" PRId64 ", %d>(", e->name, bt, t->subgroup_width);
            gpu_emit_expr(kc, e->args[0], t, out);
            fputs(", _zero_reduce_scratch)", out);
            return;
        }
        if (strcmp(e->name, "load4") == 0 && e->n_args >= 2 && e->args[0]->kind == ZEX_VAR) {
            const zc_param_t *tp = k_find_param(kc->k, e->args[0]->name);
            const char *lfn = (tp->ty == ZTY_TENSOR_BF16) ? "zero_load4_bf16" :
                              (tp->ty == ZTY_TENSOR_FP16) ? "zero_load4_fp16" : "zero_load4";
            fprintf(out, "%s(%s + ", lfn, tp->name);
            emit_gpu_lin_off(kc, tp, &e->args[1], out, gpu_emit_expr, t);
            fputc(')', out);
            return;
        }
    }
    if (e->kind == ZEX_INDEX) {
        if (k_is_shared(kc->k, e->name)) {
            fputs(e->name, out);
            for (int i = 0; i < e->n_args; ++i) {
                fputc('[', out); gpu_emit_expr(kc, e->args[i], t, out); fputc(']', out);
            }
            return;
        }
        const zc_param_t *tp = k_find_param(kc->k, e->name);
        if (tp) {
            if (tp->ty == ZTY_TENSOR_BF16) fputs("zero_bf16_to_f32(", out);
            else if (tp->ty == ZTY_TENSOR_FP16) fputs("zero_fp16_to_f32(", out);
            fprintf(out, "%s[", tp->name);
            emit_gpu_lin_off(kc, tp, e->args, out, gpu_emit_expr, t);
            fputc(']', out);
            if (tp->ty == ZTY_TENSOR_BF16 || tp->ty == ZTY_TENSOR_FP16) fputc(')', out);
            return;
        }
    }
    if (e->kind == ZEX_UNARY) {
        fprintf(out, "(%s(", strcmp(e->op, "not") == 0 ? "!" : "-");
        gpu_emit_expr(kc, e->lhs, t, out);
        fputs("))", out);
        return;
    }
    if (e->kind == ZEX_SELECT) {
        fputs("((", out); gpu_emit_expr(kc, e->cond, t, out);
        fputs(") ? (", out); gpu_emit_expr(kc, e->lhs, t, out);
        fputs(") : (", out); gpu_emit_expr(kc, e->rhs, t, out);
        fputs("))", out);
        return;
    }
    if (e->kind == ZEX_BINOP) {
        zc_type_t lt = kc_infer_ty(kc, e->lhs);
        zc_type_t rt = kc_infer_ty(kc, e->rhs);
        if (lt == ZTY_VEC4_F32 || rt == ZTY_VEC4_F32) {
            const char *vfn = "zero_v4_add";
            bool swap = false;
            if (lt == ZTY_VEC4_F32 && rt == ZTY_VEC4_F32) {
                if (strcmp(e->op, "+") == 0) vfn = "zero_v4_add";
                else if (strcmp(e->op, "-") == 0) vfn = "zero_v4_sub";
                else if (strcmp(e->op, "*") == 0) vfn = "zero_v4_mul";
                else vfn = "zero_v4_div";
            } else {
                swap = (lt != ZTY_VEC4_F32);
                if (strcmp(e->op, "+") == 0) vfn = "zero_v4_adds";
                else if (strcmp(e->op, "-") == 0) vfn = "zero_v4_subs";
                else if (strcmp(e->op, "*") == 0) vfn = "zero_v4_muls";
                else vfn = "zero_v4_divs";
            }
            fprintf(out, "%s(", vfn);
            gpu_emit_expr(kc, swap ? e->rhs : e->lhs, t, out);
            fputs(", ", out);
            gpu_emit_expr(kc, swap ? e->lhs : e->rhs, t, out);
            fputc(')', out);
            return;
        }
        const char *cop = e->op;
        if (strcmp(e->op, "and") == 0) cop = "&&";
        else if (strcmp(e->op, "or") == 0) cop = "||";
        else if (strcmp(e->op, "//") == 0) cop = "/";
        fputs("((", out);
        gpu_emit_expr(kc, e->lhs, t, out);
        fprintf(out, ") %s (", cop);
        gpu_emit_expr(kc, e->rhs, t, out);
        fputs("))", out);
    }
}

static void gpu_emit_stmts(zc_kc_t *kc, zc_stmt_t *const *stmts, int n, const zc_target_t *t, FILE *out, int ind) {
    for (int i = 0; i < n; ++i) {
        const zc_stmt_t *st = stmts[i];
        if (st->kind == ZST_ASSIGN || st->kind == ZST_LET || st->kind == ZST_VAR) {
            if (!kc_has_local(kc, st->name)) {
                zc_type_t ty = kc_infer_ty(kc, st->expr);
                kc_add_local(kc, st->name, ty);
                fprintf(out, "%*s%s %s = ", ind, "", c_type_str(ty == ZTY_DIM ? ZTY_I64 : ty, NULL), st->name);
            } else {
                fprintf(out, "%*s%s = ", ind, "", st->name);
            }
            gpu_emit_expr(kc, st->expr, t, out);
            fputs(";\n", out);
        } else if (st->kind == ZST_INDEX_ASSIGN) {
            if (k_is_shared(kc->k, st->name)) {
                fprintf(out, "%*s%s", ind, "", st->name);
                for (int j = 0; j < st->n_indices; ++j) {
                    fputc('[', out); gpu_emit_expr(kc, st->indices[j], t, out); fputc(']', out);
                }
                fputs(" = ", out); gpu_emit_expr(kc, st->expr, t, out); fputs(";\n", out);
            } else {
                const zc_param_t *tp = k_find_param(kc->k, st->name);
                if (!tp) continue;
                fprintf(out, "%*s%s[", ind, "", tp->name);
                emit_gpu_lin_off(kc, tp, st->indices, out, gpu_emit_expr, t);
                fputs("] = ", out);
                if (tp->ty == ZTY_TENSOR_BF16) { fputs("zero_f32_to_bf16(", out); gpu_emit_expr(kc, st->expr, t, out); fputs(");\n", out); }
                else if (tp->ty == ZTY_TENSOR_FP16) { fputs("zero_f32_to_fp16(", out); gpu_emit_expr(kc, st->expr, t, out); fputs(");\n", out); }
                else { gpu_emit_expr(kc, st->expr, t, out); fputs(";\n", out); }
            }
        } else if (st->kind == ZST_EXPR && st->expr && st->expr->kind == ZEX_CALL) {
            if (strcmp(st->expr->name, "sync_threads") == 0) {
                fprintf(out, "%*s__syncthreads();\n", ind, "");
            } else if (strcmp(st->expr->name, "store4") == 0 && st->expr->n_args >= 3) {
                const zc_param_t *tp = k_find_param(kc->k, st->expr->args[0]->name);
                const char *sfn = (tp->ty == ZTY_TENSOR_BF16) ? "zero_store4_bf16" :
                                  (tp->ty == ZTY_TENSOR_FP16) ? "zero_store4_fp16" : "zero_store4";
                fprintf(out, "%*s%s(%s + ", ind, "", sfn, tp->name);
                emit_gpu_lin_off(kc, tp, &st->expr->args[1], out, gpu_emit_expr, t);
                fputs(", ", out);
                gpu_emit_expr(kc, st->expr->args[st->expr->n_args - 1], t, out);
                fputs(");\n", out);
            }
        } else if (st->kind == ZST_IF) {
            fprintf(out, "%*sif (static_cast<bool>(", ind, ""); gpu_emit_expr(kc, st->cond, t, out); fputs(")) {\n", out);
            int sv = kc->n_locals;
            gpu_emit_stmts(kc, st->then_body, st->n_then, t, out, ind + 4);
            kc->n_locals = sv;
            if (st->n_else > 0) {
                fprintf(out, "%*s} else {\n", ind, "");
                gpu_emit_stmts(kc, st->else_body, st->n_else, t, out, ind + 4);
                kc->n_locals = sv;
            }
            fprintf(out, "%*s}\n", ind, "");
        } else if (st->kind == ZST_FOR) {
            int sv = kc->n_locals;
            int tid = ++kc->tmp_id;
            fprintf(out, "%*sconst int64_t _z_stop_%d = ", ind, "", tid);
            gpu_emit_expr(kc, st->stop, t, out);
            fputs(";\n", out);
            snprintf(kc->loop_vars[kc->n_loops++], ZC_MAX_NAME, "%s", st->name);
            fprintf(out, "%*sfor (int64_t %s = ", ind, "", st->name);
            gpu_emit_expr(kc, st->start, t, out);
            fprintf(out, "; %s < _z_stop_%d; %s += %" PRId64 "LL) {\n", st->name, tid, st->name, st->step);
            gpu_emit_stmts(kc, st->then_body, st->n_then, t, out, ind + 4);
            fprintf(out, "%*s}\n", ind, "");
            kc->n_loops--;
            kc->n_locals = sv;
        }
    }
}

static void emit_gpu_req_checks(const zc_kc_t *kc, const zc_expr_t *e, const zc_target_t *t, FILE *out) {
    if (!e) return;
    if (e->kind == ZEX_BINOP && strcmp(e->op, "and") == 0) {
        emit_gpu_req_checks(kc, e->lhs, t, out);
        emit_gpu_req_checks(kc, e->rhs, t, out);
        return;
    }
    if (e->kind == ZEX_CALL && strcmp(e->name, "bounded") == 0) return;
    if (e->kind == ZEX_CALL && strcmp(e->name, "isfinite") == 0 && e->n_args == 1) {
        fputs("    if (!isfinite(", out); gpu_emit_expr(kc, e->args[0], t, out); fputs(")) return 3;\n", out);
        return;
    }
    fputs("    if (!(", out); gpu_emit_expr(kc, e, t, out); fputs(")) return 4;\n", out);
}

static void emit_gpu_param_sig(const zc_kernel_t *k, FILE *out, bool with_restrict) {
    for (int i = 0; i < k->n_params; ++i) {
        if (i > 0) fputs(", ", out);
        const zc_param_t *p = &k->params[i];
        if (p->access != ZACC_NONE) {
            fprintf(out, "%s%s*%s %s",
                    p->access == ZACC_IN ? "const " : "",
                    p->ty == ZTY_TENSOR_F32 ? "float" : "uint16_t",
                    with_restrict ? " __restrict__" : "",
                    p->name);
        } else {
            fprintf(out, "%s %s", c_type_str(p->ty, p->struct_name), p->name);
        }
    }
}

bool zc_emit_kernel_gpu(const zc_module_t *mod, const zc_kernel_t *k, const zc_target_t *t, FILE *out) {
    bool is_cuda = strcmp(t->backend, "cuda") == 0;
    int w = t->subgroup_width;
    int64_t bt = k->block[0] * (k->n_block > 1 ? k->block[1] : 1);

    fprintf(out, "/* Generated natively by Tbench Zero Stage-2 zeroc (Apache-2.0, zero Python) */\n");
    fprintf(out, "/* Kernel: %s | Target: %s (%s) | Subgroup: %d */\n\n", k->name, t->id, t->arch, w);
    fprintf(out, "%s\n#include <math.h>\n#include <stdbool.h>\n#include <stddef.h>\n#include <stdint.h>\n#include <string.h>\n\n",
            is_cuda ? "#include <cuda_runtime.h>" : "#include <hip/hip_runtime.h>");
    fputs(
        "struct alignas(16) zero_f32x4 { float x; float y; float z; float w; };\n\n"
        "[[maybe_unused]] static inline bool zero_ptrs_overlap(const void* a, uint64_t a_bytes, const void* b, uint64_t b_bytes) {\n"
        "    if (a_bytes == 0ULL || b_bytes == 0ULL) return false;\n"
        "    const uintptr_t pa = reinterpret_cast<uintptr_t>(a);\n"
        "    const uintptr_t pb = reinterpret_cast<uintptr_t>(b);\n"
        "    if (pa == pb) return true;\n"
        "    if (pa < pb) return static_cast<uint64_t>(pb - pa) < a_bytes;\n"
        "    return static_cast<uint64_t>(pa - pb) < b_bytes;\n"
        "}\n\n"
        "__device__ __forceinline__ zero_f32x4 zero_load4(const float* p) { zero_f32x4 v; memcpy(&v, p, sizeof(v)); return v; }\n"
        "__device__ __forceinline__ void zero_store4(float* p, zero_f32x4 v) { memcpy(p, &v, sizeof(v)); }\n"
        "__device__ __forceinline__ zero_f32x4 zero_v4_add(zero_f32x4 a, zero_f32x4 b) { return {a.x+b.x, a.y+b.y, a.z+b.z, a.w+b.w}; }\n"
        "__device__ __forceinline__ zero_f32x4 zero_v4_sub(zero_f32x4 a, zero_f32x4 b) { return {a.x-b.x, a.y-b.y, a.z-b.z, a.w-b.w}; }\n"
        "__device__ __forceinline__ zero_f32x4 zero_v4_mul(zero_f32x4 a, zero_f32x4 b) { return {a.x*b.x, a.y*b.y, a.z*b.z, a.w*b.w}; }\n"
        "__device__ __forceinline__ zero_f32x4 zero_v4_div(zero_f32x4 a, zero_f32x4 b) { return {a.x/b.x, a.y/b.y, a.z/b.z, a.w/b.w}; }\n"
        "__device__ __forceinline__ zero_f32x4 zero_v4_adds(zero_f32x4 a, float s) { return {a.x+s, a.y+s, a.z+s, a.w+s}; }\n"
        "__device__ __forceinline__ zero_f32x4 zero_v4_subs(zero_f32x4 a, float s) { return {a.x-s, a.y-s, a.z-s, a.w-s}; }\n"
        "__device__ __forceinline__ zero_f32x4 zero_v4_muls(zero_f32x4 a, float s) { return {a.x*s, a.y*s, a.z*s, a.w*s}; }\n"
        "__device__ __forceinline__ zero_f32x4 zero_v4_divs(zero_f32x4 a, float s) { return {a.x/s, a.y/s, a.z/s, a.w/s}; }\n"
        "__device__ __forceinline__ float zero_dot4(zero_f32x4 a, zero_f32x4 b) { return ((a.x*b.x + a.y*b.y) + (a.z*b.z + a.w*b.w)); }\n\n",
        out
    );
    if (k->uses_bf16 || k->uses_fp16) {
        fputs(
            "__device__ __forceinline__ float zero_bf16_to_f32(uint16_t h) { uint32_t u = static_cast<uint32_t>(h) << 16; float f; memcpy(&f, &u, sizeof(f)); return f; }\n"
            "__device__ __forceinline__ uint16_t zero_f32_to_bf16(float f) {\n"
            "    uint32_t u; memcpy(&u, &f, sizeof(u));\n"
            "    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);\n"
            "    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);\n"
            "}\n"
            "__device__ __forceinline__ float zero_fp16_to_f32(uint16_t h) {\n"
            "    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16, exp = (h >> 10) & 0x1fu, mant = h & 0x03ffu, u = 0u;\n"
            "    if (exp == 0u) { if (mant != 0u) { exp = 113u; while ((mant & 0x0400u) == 0u) { mant <<= 1; exp -= 1u; } mant &= 0x03ffu; u = sign | (exp << 23) | (mant << 13); } else u = sign; }\n"
            "    else if (exp == 31u) u = sign | 0x7f800000u | (mant << 13);\n"
            "    else u = sign | ((exp + 112u) << 23) | (mant << 13);\n"
            "    float f; memcpy(&f, &u, sizeof(f)); return f;\n"
            "}\n"
            "__device__ __forceinline__ uint16_t zero_f32_to_fp16(float f) {\n"
            "    uint32_t u; memcpy(&u, &f, sizeof(u));\n"
            "    uint32_t sign = (u >> 16) & 0x8000u, exp = (u >> 23) & 0xffu, mant = u & 0x007fffffu;\n"
            "    if (exp == 255u) return static_cast<uint16_t>(sign | 0x7c00u | (mant ? 0x0200u : 0u));\n"
            "    int32_t e = static_cast<int32_t>(exp) - 112;\n"
            "    if (e >= 31) return static_cast<uint16_t>(sign | 0x7c00u);\n"
            "    if (e <= 0) { if (e < -10) return static_cast<uint16_t>(sign); mant = (mant | 0x00800000u) >> (14 - e); return static_cast<uint16_t>(sign | ((mant + 1u) >> 1)); }\n"
            "    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e) << 10) | ((mant + 0x1000u) >> 13));\n"
            "}\n"
            "__device__ __forceinline__ zero_f32x4 zero_load4_bf16(const uint16_t* p) { uint16_t r[4]; memcpy(r, p, sizeof(r)); return {zero_bf16_to_f32(r[0]), zero_bf16_to_f32(r[1]), zero_bf16_to_f32(r[2]), zero_bf16_to_f32(r[3])}; }\n"
            "__device__ __forceinline__ void zero_store4_bf16(uint16_t* p, zero_f32x4 v) { uint16_t r[4] = {zero_f32_to_bf16(v.x), zero_f32_to_bf16(v.y), zero_f32_to_bf16(v.z), zero_f32_to_bf16(v.w)}; memcpy(p, r, sizeof(r)); }\n"
            "__device__ __forceinline__ zero_f32x4 zero_load4_fp16(const uint16_t* p) { uint16_t r[4]; memcpy(r, p, sizeof(r)); return {zero_fp16_to_f32(r[0]), zero_fp16_to_f32(r[1]), zero_fp16_to_f32(r[2]), zero_fp16_to_f32(r[3])}; }\n"
            "__device__ __forceinline__ void zero_store4_fp16(uint16_t* p, zero_f32x4 v) { uint16_t r[4] = {zero_f32_to_fp16(v.x), zero_f32_to_fp16(v.y), zero_f32_to_fp16(v.z), zero_f32_to_fp16(v.w)}; memcpy(p, r, sizeof(r)); }\n\n",
            out
        );
    }
    if (k->uses_block_sum) {
        if (is_cuda) {
            fputs("__device__ __forceinline__ float zero_subgroup_sum(float v) {\n    #pragma unroll\n    for (int d = 16; d > 0; d >>= 1) v += __shfl_down_sync(0xffffffffu, v, d, 32);\n    return v;\n}\n", out);
        } else {
            fputs("__device__ __forceinline__ float zero_subgroup_sum(float v) {\n    #pragma unroll\n    for (int d = 32; d > 0; d >>= 1) v += __shfl_down(v, d, 64);\n    return v;\n}\n", out);
        }
        fputs(
            "template<int BLOCK, int W>\n__device__ __forceinline__ float zero_block_sum(float v, float* scratch) {\n"
            "    static_assert(BLOCK % W == 0, \"BLOCK must be a multiple of subgroup width W\");\n"
            "    static_assert(BLOCK / W <= W, \"BLOCK / W must fit in one subgroup\");\n"
            "    const int t = (int)(threadIdx.y * blockDim.x + threadIdx.x), lane = t % W, sg = t / W;\n"
            "    v = zero_subgroup_sum(v); if (lane == 0) scratch[sg] = v; __syncthreads();\n"
            "    if (sg == 0) { float x = (lane < (BLOCK / W)) ? scratch[lane] : 0.0f; x = zero_subgroup_sum(x); if (lane == 0) scratch[0] = x; }\n"
            "    __syncthreads(); const float res = scratch[0]; __syncthreads(); return res;\n}\n\n",
            out
        );
    }
    if (k->uses_block_max) {
        if (is_cuda) {
            fputs("__device__ __forceinline__ float zero_subgroup_max(float v) {\n    #pragma unroll\n    for (int d = 16; d > 0; d >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, d, 32));\n    return v;\n}\n", out);
        } else {
            fputs("__device__ __forceinline__ float zero_subgroup_max(float v) {\n    #pragma unroll\n    for (int d = 32; d > 0; d >>= 1) v = fmaxf(v, __shfl_down(v, d, 64));\n    return v;\n}\n", out);
        }
        fputs(
            "template<int BLOCK, int W>\n__device__ __forceinline__ float zero_block_max(float v, float* scratch) {\n"
            "    static_assert(BLOCK % W == 0, \"BLOCK must be a multiple of subgroup width W\");\n"
            "    static_assert(BLOCK / W <= W, \"BLOCK / W must fit in one subgroup\");\n"
            "    const int t = (int)(threadIdx.y * blockDim.x + threadIdx.x), lane = t % W, sg = t / W;\n"
            "    v = zero_subgroup_max(v); if (lane == 0) scratch[sg] = v; __syncthreads();\n"
            "    if (sg == 0) { float x = (lane < (BLOCK / W)) ? scratch[lane] : -3.402823466e+38f; x = zero_subgroup_max(x); if (lane == 0) scratch[0] = x; }\n"
            "    __syncthreads(); const float res = scratch[0]; __syncthreads(); return res;\n}\n\n",
            out
        );
    }

    zc_kc_t kc;
    memset(&kc, 0, sizeof(kc));
    kc.mod = mod;
    kc.k = k;

    fprintf(out, "extern \"C\" __global__ void zero_%s(", k->name);
    emit_gpu_param_sig(k, out, true);
    fputs(") {\n", out);
    for (int i = 0; i < k->n_shared; ++i) {
        fprintf(out, "    __shared__ float %s", k->shared_list[i]->name);
        for (int d = 0; d < k->shared_list[i]->n_shared_dims; ++d) fprintf(out, "[%" PRId64 "]", k->shared_list[i]->shared_dims[d]);
        fputs(";\n", out);
    }
    if (k->uses_block_sum || k->uses_block_max) {
        fprintf(out, "    __shared__ float _zero_reduce_scratch[%" PRId64 "];\n", bt / w);
    }
    gpu_emit_stmts(&kc, k->body, k->n_body, t, out, 4);
    fputs("}\n\n", out);

    /* Host launch contract validator */
    fprintf(out, "extern \"C\" int zero_validate_%s(", k->name);
    emit_gpu_param_sig(k, out, false);
    fputs(") {\n", out);
    for (int i = 0; i < k->n_params; ++i) {
        const zc_param_t *p = &k->params[i];
        if (p->ty == ZTY_DIM) fprintf(out, "    if (%s > 2147483647ULL) return 4;\n", p->name);
        else if (p->ty == ZTY_I64) fprintf(out, "    if (%s < -2147483648LL || %s > 2147483647LL) return 4;\n", p->name, p->name);
        else if (p->access != ZACC_NONE) {
            fprintf(out, "    if (%s == nullptr) return 1;\n", p->name);
            if (k->uses_vec4) {
                int mask = (p->ty == ZTY_TENSOR_F32) ? 15 : 7;
                fprintf(out, "    if ((((uintptr_t)%s) & %du) != 0u) return 2;\n", p->name, mask);
            }
        }
    }
    for (int i = 0; i < k->n_requires; ++i) emit_gpu_req_checks(&kc, k->requires_list[i], t, out);
    for (int i = 0; i < k->n_params; ++i) {
        const zc_param_t *p = &k->params[i];
        if (p->access == ZACC_NONE) continue;
        fprintf(out, "    const uint64_t _bytes_%s = ", p->name);
        for (int d = 0; d < p->n_dims; ++d) {
            if (p->dims[d].is_const) fprintf(out, "%" PRId64 "ULL * ", p->dims[d].const_val);
            else fprintf(out, "(uint64_t)(%s) * ", p->dims[d].name);
        }
        fprintf(out, "%dULL;\n", p->ty == ZTY_TENSOR_F32 ? 4 : 2);
    }
    for (int i = 0; i < k->n_params; ++i) {
        if (k->params[i].access != ZACC_OUT) continue;
        for (int j = 0; j < k->n_params; ++j) {
            if (k->params[j].access == ZACC_IN || (k->params[j].access == ZACC_OUT && j > i)) {
                fprintf(out, "    if (zero_ptrs_overlap(%s, _bytes_%s, %s, _bytes_%s)) return 6;\n",
                        k->params[i].name, k->params[i].name, k->params[j].name, k->params[j].name);
            }
        }
    }
    fputs("    const int64_t _grid_x = ", out); gpu_emit_expr(&kc, k->grid[0], t, out); fputs(";\n", out);
    fputs("    const int64_t _grid_y = ", out);
    if (k->n_grid > 1) gpu_emit_expr(&kc, k->grid[1], t, out); else fputs("1LL", out);
    fputs(";\n    if (_grid_x <= 0LL || _grid_y <= 0LL || _grid_x > 2147483647LL || _grid_y > 65535LL) return 4;\n    return 0;\n}\n\n", out);

    fprintf(out, "extern \"C\" int zero_launch_%s(", k->name);
    emit_gpu_param_sig(k, out, false);
    fprintf(out, ", %s stream) {\n    int rc = zero_validate_%s(", is_cuda ? "cudaStream_t" : "hipStream_t", k->name);
    for (int i = 0; i < k->n_params; ++i) {
        if (i > 0) fputs(", ", out);
        fputs(k->params[i].name, out);
    }
    fputs(");\n    if (rc != 0) return rc;\n    dim3 grid((unsigned int)(", out);
    gpu_emit_expr(&kc, k->grid[0], t, out);
    fputs("), (unsigned int)(", out);
    if (k->n_grid > 1) gpu_emit_expr(&kc, k->grid[1], t, out); else fputs("1LL", out);
    fprintf(out, "), 1u);\n    dim3 block(%" PRId64 "u, %" PRId64 "u, 1u);\n",
            k->block[0], k->n_block > 1 ? k->block[1] : 1);
    if (is_cuda) {
        fprintf(out, "    zero_%s<<<grid, block, 0, stream>>>(", k->name);
        for (int i = 0; i < k->n_params; ++i) { if (i > 0) fputs(", ", out); fputs(k->params[i].name, out); }
        fputs(");\n    return (cudaGetLastError() == cudaSuccess) ? 0 : 5;\n}\n", out);
    } else {
        fprintf(out, "    hipLaunchKernelGGL(zero_%s, grid, block, 0, stream", k->name);
        for (int i = 0; i < k->n_params; ++i) fprintf(out, ", %s", k->params[i].name);
        fputs(");\n    return (hipGetLastError() == hipSuccess) ? 0 : 5;\n}\n", out);
    }
    return true;
}

/* ============================================================================
 * 4. Full Native Apple Silicon Metal Shading Language (MSL 3.1) Codegen
 * ============================================================================ */

static const char *msl_type_str(zc_type_t ty) {
    switch (ty) {
        case ZTY_DIM: return "uint64_t";
        case ZTY_I32: return "int32_t";
        case ZTY_I64: return "int64_t";
        case ZTY_F32: return "float";
        case ZTY_BOOL: return "bool";
        case ZTY_VEC4_F32: return "float4";
        default: return "int64_t";
    }
}

static void msl_emit_expr(const zc_kc_t *kc, const zc_expr_t *e, const zc_target_t *t, FILE *out);

static void emit_msl_lin_off(const zc_kc_t *kc, const zc_param_t *tp, zc_expr_t *const *idxs, const zc_target_t *t, FILE *out) {
    for (int ax = 1; ax < tp->n_dims; ++ax) fputc('(', out);
    fputs("(uint64_t)(", out); msl_emit_expr(kc, idxs[0], t, out); fputc(')', out);
    for (int ax = 1; ax < tp->n_dims; ++ax) {
        if (tp->dims[ax].is_const) fprintf(out, " * %" PRId64 "ULL + (uint64_t)(", tp->dims[ax].const_val);
        else fprintf(out, " * (uint64_t)(_params.%s) + (uint64_t)(", tp->dims[ax].name);
        msl_emit_expr(kc, idxs[ax], t, out);
        fputs("))", out);
    }
}

static void msl_emit_expr(const zc_kc_t *kc, const zc_expr_t *e, const zc_target_t *t, FILE *out) {
    if (!e) { fputs("0", out); return; }
    if (e->kind == ZEX_INT) { fprintf(out, "%" PRId64 "LL", e->ival); return; }
    if (e->kind == ZEX_FLOAT) { emit_f32_lit(out, e->fval, true); return; }
    if (e->kind == ZEX_BOOL) { fputs(e->bval ? "true" : "false", out); return; }
    if (e->kind == ZEX_VAR) {
        int64_t cv = 0;
        if (zc_lookup_const(kc->mod, e->name, &cv)) { fprintf(out, "%" PRId64 "LL", cv); return; }
        const zc_param_t *p = k_find_param(kc->k, e->name);
        if (p && p->access == ZACC_NONE) {
            if (p->ty == ZTY_DIM) fprintf(out, "((int64_t)(_params.%s))", e->name);
            else fprintf(out, "_params.%s", e->name);
            return;
        }
        fputs(e->name, out);
        return;
    }
    if (e->kind == ZEX_CALL) {
        if (strcmp(e->name, "bid") == 0) { fputs((e->n_args > 0 && e->args[0]->ival == 1) ? "((int64_t)_gid.y)" : "((int64_t)_gid.x)", out); return; }
        if (strcmp(e->name, "tid") == 0) { fputs((e->n_args > 0 && e->args[0]->ival == 1) ? "((int64_t)_tid.y)" : "((int64_t)_tid.x)", out); return; }
        if (strcmp(e->name, "ceildiv") == 0 && e->n_args == 2) {
            fputs("(((", out); msl_emit_expr(kc, e->args[0], t, out); fputs(") + (", out); msl_emit_expr(kc, e->args[1], t, out);
            fputs(") - 1LL) / (", out); msl_emit_expr(kc, e->args[1], t, out); fputs("))", out); return;
        }
        if (strcmp(e->name, "f32") == 0 && e->n_args == 1) {
            fputs("((float)(", out); msl_emit_expr(kc, e->args[0], t, out); fputs("))", out); return;
        }
        const char *mfn = NULL;
        if (strcmp(e->name, "sqrt") == 0) mfn = "metal::sqrt";
        else if (strcmp(e->name, "exp") == 0) mfn = "metal::exp";
        else if (strcmp(e->name, "log") == 0) mfn = "metal::log";
        else if (strcmp(e->name, "sin") == 0) mfn = "metal::sin";
        else if (strcmp(e->name, "cos") == 0) mfn = "metal::cos";
        else if (strcmp(e->name, "abs") == 0) mfn = "metal::fabs";
        if (mfn && e->n_args == 1) {
            fprintf(out, "%s(", mfn); msl_emit_expr(kc, e->args[0], t, out); fputc(')', out); return;
        }
        if ((strcmp(e->name, "max") == 0 || strcmp(e->name, "min") == 0) && e->n_args == 2) {
            fprintf(out, "%s(", strcmp(e->name, "max") == 0 ? "metal::fmax" : "metal::fmin");
            msl_emit_expr(kc, e->args[0], t, out); fputs(", ", out); msl_emit_expr(kc, e->args[1], t, out); fputc(')', out); return;
        }
        if (strcmp(e->name, "dot4") == 0 && e->n_args == 2) {
            fputs("metal::dot(", out); msl_emit_expr(kc, e->args[0], t, out); fputs(", ", out); msl_emit_expr(kc, e->args[1], t, out); fputc(')', out); return;
        }
        if ((strcmp(e->name, "block_sum") == 0 || strcmp(e->name, "block_max") == 0) && e->n_args == 1) {
            int64_t bt = kc->k->block[0] * (kc->k->n_block > 1 ? kc->k->block[1] : 1);
            fprintf(out, "zero_%s<%" PRId64 ", 32>(", e->name, bt);
            msl_emit_expr(kc, e->args[0], t, out);
            fputs(", _zero_reduce_scratch, _lt)", out);
            return;
        }
        if (strcmp(e->name, "load4") == 0 && e->n_args >= 2 && e->args[0]->kind == ZEX_VAR) {
            const zc_param_t *tp = k_find_param(kc->k, e->args[0]->name);
            if (tp->ty == ZTY_TENSOR_BF16 || tp->ty == ZTY_TENSOR_FP16) {
                fprintf(out, "zero_load4_%s(%s, ", tp->ty == ZTY_TENSOR_BF16 ? "bf16" : "fp16", tp->name);
                emit_msl_lin_off(kc, tp, &e->args[1], t, out);
                fputc(')', out);
            } else {
                fprintf(out, "zero_load4_f32(%s, ", tp->name);
                emit_msl_lin_off(kc, tp, &e->args[1], t, out);
                fputc(')', out);
            }
            return;
        }
    }
    if (e->kind == ZEX_INDEX) {
        if (k_is_shared(kc->k, e->name)) {
            fputs(e->name, out);
            for (int i = 0; i < e->n_args; ++i) { fputc('[', out); msl_emit_expr(kc, e->args[i], t, out); fputc(']', out); }
            return;
        }
        const zc_param_t *tp = k_find_param(kc->k, e->name);
        if (tp) {
            if (tp->ty == ZTY_TENSOR_BF16) fputs("zero_bf16_to_f32(", out);
            else if (tp->ty == ZTY_TENSOR_FP16) fputs("zero_fp16_to_f32(", out);
            fprintf(out, "%s[", tp->name);
            emit_msl_lin_off(kc, tp, e->args, t, out);
            fputc(']', out);
            if (tp->ty == ZTY_TENSOR_BF16 || tp->ty == ZTY_TENSOR_FP16) fputc(')', out);
            return;
        }
    }
    if (e->kind == ZEX_UNARY) {
        fprintf(out, "(%s(", strcmp(e->op, "not") == 0 ? "!" : "-");
        msl_emit_expr(kc, e->lhs, t, out);
        fputs("))", out);
        return;
    }
    if (e->kind == ZEX_SELECT) {
        fputs("((", out); msl_emit_expr(kc, e->cond, t, out);
        fputs(") ? (", out); msl_emit_expr(kc, e->lhs, t, out);
        fputs(") : (", out); msl_emit_expr(kc, e->rhs, t, out);
        fputs("))", out);
        return;
    }
    if (e->kind == ZEX_BINOP) {
        const char *cop = e->op;
        if (strcmp(e->op, "and") == 0) cop = "&&";
        else if (strcmp(e->op, "or") == 0) cop = "||";
        else if (strcmp(e->op, "//") == 0) cop = "/";
        fputs("((", out); msl_emit_expr(kc, e->lhs, t, out);
        fprintf(out, ") %s (", cop); msl_emit_expr(kc, e->rhs, t, out);
        fputs("))", out);
    }
}

static void msl_emit_stmts(zc_kc_t *kc, zc_stmt_t *const *stmts, int n, const zc_target_t *t, FILE *out, int ind) {
    for (int i = 0; i < n; ++i) {
        const zc_stmt_t *st = stmts[i];
        if (st->kind == ZST_ASSIGN || st->kind == ZST_LET || st->kind == ZST_VAR) {
            if (!kc_has_local(kc, st->name)) {
                zc_type_t ty = kc_infer_ty(kc, st->expr);
                kc_add_local(kc, st->name, ty);
                fprintf(out, "%*s%s %s = ", ind, "", msl_type_str(ty == ZTY_DIM ? ZTY_I64 : ty), st->name);
            } else {
                fprintf(out, "%*s%s = ", ind, "", st->name);
            }
            msl_emit_expr(kc, st->expr, t, out);
            fputs(";\n", out);
        } else if (st->kind == ZST_INDEX_ASSIGN) {
            if (k_is_shared(kc->k, st->name)) {
                fprintf(out, "%*s%s", ind, "", st->name);
                for (int j = 0; j < st->n_indices; ++j) { fputc('[', out); msl_emit_expr(kc, st->indices[j], t, out); fputc(']', out); }
                fputs(" = ", out); msl_emit_expr(kc, st->expr, t, out); fputs(";\n", out);
            } else {
                const zc_param_t *tp = k_find_param(kc->k, st->name);
                if (!tp) continue;
                fprintf(out, "%*s%s[", ind, "", tp->name);
                emit_msl_lin_off(kc, tp, st->indices, t, out);
                fputs("] = ", out);
                if (tp->ty == ZTY_TENSOR_BF16) { fputs("zero_f32_to_bf16(", out); msl_emit_expr(kc, st->expr, t, out); fputs(");\n", out); }
                else if (tp->ty == ZTY_TENSOR_FP16) { fputs("zero_f32_to_fp16(", out); msl_emit_expr(kc, st->expr, t, out); fputs(");\n", out); }
                else { msl_emit_expr(kc, st->expr, t, out); fputs(";\n", out); }
            }
        } else if (st->kind == ZST_EXPR && st->expr && st->expr->kind == ZEX_CALL) {
            if (strcmp(st->expr->name, "sync_threads") == 0) {
                fprintf(out, "%*sthreadgroup_barrier(mem_flags::mem_threadgroup);\n", ind, "");
            } else if (strcmp(st->expr->name, "store4") == 0 && st->expr->n_args >= 3) {
                const zc_param_t *tp = k_find_param(kc->k, st->expr->args[0]->name);
                if (tp->ty == ZTY_TENSOR_BF16 || tp->ty == ZTY_TENSOR_FP16) {
                    fprintf(out, "%*szero_store4_%s(%s, ", ind, "", tp->ty == ZTY_TENSOR_BF16 ? "bf16" : "fp16", tp->name);
                    emit_msl_lin_off(kc, tp, &st->expr->args[1], t, out);
                    fputs(", ", out); msl_emit_expr(kc, st->expr->args[st->expr->n_args - 1], t, out); fputs(");\n", out);
                } else {
                    int tid = ++kc->tmp_id;
                    fprintf(out, "%*sconst uint64_t _off_%d = ", ind, "", tid);
                    emit_msl_lin_off(kc, tp, &st->expr->args[1], t, out);
                    fputs(";\n", out);
                    fprintf(out, "%*sconst float4 _v4_%d = ", ind, "", tid);
                    msl_emit_expr(kc, st->expr->args[st->expr->n_args - 1], t, out);
                    fprintf(out, ";\n%*s%s[_off_%d] = _v4_%d.x; %s[_off_%d + 1ULL] = _v4_%d.y; %s[_off_%d + 2ULL] = _v4_%d.z; %s[_off_%d + 3ULL] = _v4_%d.w;\n",
                            ind, "", tp->name, tid, tid, tp->name, tid, tid, tp->name, tid, tid, tp->name, tid, tid);
                }
            }
        } else if (st->kind == ZST_IF) {
            fprintf(out, "%*sif (static_cast<bool>(", ind, ""); msl_emit_expr(kc, st->cond, t, out); fputs(")) {\n", out);
            int sv = kc->n_locals;
            msl_emit_stmts(kc, st->then_body, st->n_then, t, out, ind + 4);
            kc->n_locals = sv;
            if (st->n_else > 0) {
                fprintf(out, "%*s} else {\n", ind, "");
                msl_emit_stmts(kc, st->else_body, st->n_else, t, out, ind + 4);
                kc->n_locals = sv;
            }
            fprintf(out, "%*s}\n", ind, "");
        } else if (st->kind == ZST_FOR) {
            int sv = kc->n_locals;
            int tid = ++kc->tmp_id;
            fprintf(out, "%*sconst int64_t _z_stop_%d = ", ind, "", tid);
            msl_emit_expr(kc, st->stop, t, out);
            fputs(";\n", out);
            snprintf(kc->loop_vars[kc->n_loops++], ZC_MAX_NAME, "%s", st->name);
            fprintf(out, "%*sfor (int64_t %s = ", ind, "", st->name);
            msl_emit_expr(kc, st->start, t, out);
            fprintf(out, "; %s < _z_stop_%d; %s += %" PRId64 "LL) {\n", st->name, tid, st->name, st->step);
            msl_emit_stmts(kc, st->then_body, st->n_then, t, out, ind + 4);
            fprintf(out, "%*s}\n", ind, "");
            kc->n_loops--;
            kc->n_locals = sv;
        }
    }
}

bool zc_emit_kernel_metal(const zc_module_t *mod, const zc_kernel_t *k, const zc_target_t *t, FILE *out) {
    int64_t bt = k->block[0] * (k->n_block > 1 ? k->block[1] : 1);
    bool has_scalars = false;
    for (int i = 0; i < k->n_params; ++i) if (k->params[i].access == ZACC_NONE) has_scalars = true;

    fprintf(out, "// Generated natively by Tbench Zero Stage-2 zeroc (Apache-2.0, zero Python)\n");
    fprintf(out, "// Kernel: %s | Target: %s (Apple Silicon Metal 3.1)\n\n#include <metal_stdlib>\nusing namespace metal;\n\n", k->name, t->id);
    if (has_scalars) {
        fprintf(out, "struct ZeroParams_%s {\n", k->name);
        for (int i = 0; i < k->n_params; ++i) {
            if (k->params[i].access == ZACC_NONE) fprintf(out, "    %s %s;\n", msl_type_str(k->params[i].ty), k->params[i].name);
        }
        fputs("};\n\n", out);
    }
    if (k->uses_vec4) {
        fputs("inline float4 zero_load4_f32(device const float* p, uint64_t off) { return float4(p[off], p[off+1ULL], p[off+2ULL], p[off+3ULL]); }\n", out);
    }
    if (k->uses_bf16 || k->uses_fp16) {
        fputs(
            "inline float zero_bf16_to_f32(uint16_t h) { return as_type<float>(static_cast<uint32_t>(h) << 16); }\n"
            "inline uint16_t zero_f32_to_bf16(float f) {\n"
            "    uint32_t u = as_type<uint32_t>(f);\n"
            "    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);\n"
            "    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);\n"
            "}\n"
            "inline float zero_fp16_to_f32(uint16_t h) { return static_cast<float>(as_type<half>(h)); }\n"
            "inline uint16_t zero_f32_to_fp16(float f) { return as_type<uint16_t>(static_cast<half>(f)); }\n"
            "inline float4 zero_load4_bf16(device const uint16_t* p, uint64_t off) { return float4(zero_bf16_to_f32(p[off]), zero_bf16_to_f32(p[off+1ULL]), zero_bf16_to_f32(p[off+2ULL]), zero_bf16_to_f32(p[off+3ULL])); }\n"
            "inline void zero_store4_bf16(device uint16_t* p, uint64_t off, float4 v) { p[off]=zero_f32_to_bf16(v.x); p[off+1ULL]=zero_f32_to_bf16(v.y); p[off+2ULL]=zero_f32_to_bf16(v.z); p[off+3ULL]=zero_f32_to_bf16(v.w); }\n"
            "inline float4 zero_load4_fp16(device const uint16_t* p, uint64_t off) { return float4(zero_fp16_to_f32(p[off]), zero_fp16_to_f32(p[off+1ULL]), zero_fp16_to_f32(p[off+2ULL]), zero_fp16_to_f32(p[off+3ULL])); }\n"
            "inline void zero_store4_fp16(device uint16_t* p, uint64_t off, float4 v) { p[off]=zero_f32_to_fp16(v.x); p[off+1ULL]=zero_f32_to_fp16(v.y); p[off+2ULL]=zero_f32_to_fp16(v.z); p[off+3ULL]=zero_f32_to_fp16(v.w); }\n\n",
            out
        );
    }
    if (k->uses_block_sum) {
        fputs(
            "template<int BLOCK, int W>\ninline float zero_block_sum(float v, threadgroup float* scratch, uint t) {\n"
            "    const uint lane = t % W, sg = t / W;\n"
            "    v = simd_sum(v); if (lane == 0u) scratch[sg] = v; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "    if (sg == 0u) { float x = (lane < static_cast<uint>(BLOCK / W)) ? scratch[lane] : 0.0f; x = simd_sum(x); if (lane == 0u) scratch[0] = x; }\n"
            "    threadgroup_barrier(mem_flags::mem_threadgroup); const float res = scratch[0]; threadgroup_barrier(mem_flags::mem_threadgroup); return res;\n}\n\n",
            out
        );
    }
    if (k->uses_block_max) {
        fputs(
            "template<int BLOCK, int W>\ninline float zero_block_max(float v, threadgroup float* scratch, uint t) {\n"
            "    const uint lane = t % W, sg = t / W;\n"
            "    v = simd_max(v); if (lane == 0u) scratch[sg] = v; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "    if (sg == 0u) { float x = (lane < static_cast<uint>(BLOCK / W)) ? scratch[lane] : -3.402823466e+38f; x = simd_max(x); if (lane == 0u) scratch[0] = x; }\n"
            "    threadgroup_barrier(mem_flags::mem_threadgroup); const float res = scratch[0]; threadgroup_barrier(mem_flags::mem_threadgroup); return res;\n}\n\n",
            out
        );
    }

    fprintf(out, "kernel void zero_%s(\n", k->name);
    int bi = 0;
    if (has_scalars) fprintf(out, "    constant ZeroParams_%s& _params [[buffer(%d)]],\n", k->name, bi++);
    for (int i = 0; i < k->n_params; ++i) {
        const zc_param_t *p = &k->params[i];
        if (p->access == ZACC_NONE) continue;
        fprintf(out, "    device %s%s* %s [[buffer(%d)]],\n",
                p->access == ZACC_IN ? "const " : "",
                p->ty == ZTY_TENSOR_F32 ? "float" : "uint16_t",
                p->name, bi++);
    }
    fputs("    uint3 _gid [[threadgroup_position_in_grid]],\n"
          "    uint3 _tid [[thread_position_in_threadgroup]],\n"
          "    uint _lt [[thread_index_in_threadgroup]]\n) {\n    (void)_gid; (void)_tid; (void)_lt;\n", out);
    for (int i = 0; i < k->n_shared; ++i) {
        fprintf(out, "    threadgroup float %s", k->shared_list[i]->name);
        for (int d = 0; d < k->shared_list[i]->n_shared_dims; ++d) fprintf(out, "[%" PRId64 "]", k->shared_list[i]->shared_dims[d]);
        fputs(";\n", out);
    }
    if (k->uses_block_sum || k->uses_block_max) {
        fprintf(out, "    threadgroup float _zero_reduce_scratch[%" PRId64 "];\n", bt / 32);
    }
    zc_kc_t kc;
    memset(&kc, 0, sizeof(kc));
    kc.mod = mod;
    kc.k = k;
    msl_emit_stmts(&kc, k->body, k->n_body, t, out, 4);
    fputs("}\n", out);
    return true;
}

/* ============================================================================
 * 5. Full Native Vulkan GLSL 4.50 -> SPIR-V Compute Shader Codegen
 * ============================================================================ */

static const char *glsl_type_str(zc_type_t ty) {
    switch (ty) {
        case ZTY_DIM:
        case ZTY_I32:
        case ZTY_I64: return "int";
        case ZTY_F32: return "float";
        case ZTY_BOOL: return "bool";
        case ZTY_VEC4_F32: return "vec4";
        default: return "int";
    }
}

static bool has_16b_scalar_store_stmts(const zc_kernel_t *k, zc_stmt_t *const *stmts, int n) {
    for (int i = 0; i < n; ++i) {
        const zc_stmt_t *st = stmts[i];
        if (st->kind == ZST_INDEX_ASSIGN) {
            const zc_param_t *tp = k_find_param(k, st->name);
            if (tp && (tp->ty == ZTY_TENSOR_BF16 || tp->ty == ZTY_TENSOR_FP16)) return true;
        } else if (st->kind == ZST_FOR) {
            if (has_16b_scalar_store_stmts(k, st->then_body, st->n_then)) return true;
        } else if (st->kind == ZST_IF) {
            if (has_16b_scalar_store_stmts(k, st->then_body, st->n_then) ||
                has_16b_scalar_store_stmts(k, st->else_body, st->n_else)) return true;
        }
    }
    return false;
}

static void glsl_emit_expr(const zc_kc_t *kc, const zc_expr_t *e, const zc_target_t *t, FILE *out);

static void emit_glsl_lin_off(const zc_kc_t *kc, const zc_param_t *tp, zc_expr_t *const *idxs, const zc_target_t *t, FILE *out) {
    for (int ax = 1; ax < tp->n_dims; ++ax) fputc('(', out);
    fputc('(', out); glsl_emit_expr(kc, idxs[0], t, out); fputc(')', out);
    for (int ax = 1; ax < tp->n_dims; ++ax) {
        if (tp->dims[ax].is_const) fprintf(out, " * %" PRId64 " + (", tp->dims[ax].const_val);
        else fprintf(out, " * pc.%s + (", tp->dims[ax].name);
        glsl_emit_expr(kc, idxs[ax], t, out);
        fputs("))", out);
    }
}

static void glsl_emit_expr(const zc_kc_t *kc, const zc_expr_t *e, const zc_target_t *t, FILE *out) {
    if (!e) { fputs("0", out); return; }
    if (e->kind == ZEX_INT) { fprintf(out, "%" PRId64, e->ival); return; }
    if (e->kind == ZEX_FLOAT) { emit_f32_lit(out, e->fval, false); return; }
    if (e->kind == ZEX_BOOL) { fputs(e->bval ? "true" : "false", out); return; }
    if (e->kind == ZEX_VAR) {
        int64_t cv = 0;
        if (zc_lookup_const(kc->mod, e->name, &cv)) { fprintf(out, "%" PRId64, cv); return; }
        const zc_param_t *p = k_find_param(kc->k, e->name);
        if (p && p->access == ZACC_NONE) fprintf(out, "pc.%s", e->name);
        else fputs(e->name, out);
        return;
    }
    if (e->kind == ZEX_CALL) {
        if (strcmp(e->name, "bid") == 0) { fputs((e->n_args > 0 && e->args[0]->ival == 1) ? "int(gl_WorkGroupID.y)" : "int(gl_WorkGroupID.x)", out); return; }
        if (strcmp(e->name, "tid") == 0) { fputs((e->n_args > 0 && e->args[0]->ival == 1) ? "int(gl_LocalInvocationID.y)" : "int(gl_LocalInvocationID.x)", out); return; }
        if (strcmp(e->name, "ceildiv") == 0 && e->n_args == 2) {
            fputs("(((", out); glsl_emit_expr(kc, e->args[0], t, out); fputs(") + (", out); glsl_emit_expr(kc, e->args[1], t, out);
            fputs(") - 1) / (", out); glsl_emit_expr(kc, e->args[1], t, out); fputs("))", out); return;
        }
        if (strcmp(e->name, "f32") == 0 && e->n_args == 1) {
            fputs("float(", out); glsl_emit_expr(kc, e->args[0], t, out); fputc(')', out); return;
        }
        if ((strcmp(e->name, "sqrt") == 0 || strcmp(e->name, "exp") == 0 || strcmp(e->name, "log") == 0 ||
             strcmp(e->name, "sin") == 0 || strcmp(e->name, "cos") == 0 || strcmp(e->name, "abs") == 0) && e->n_args == 1) {
            fprintf(out, "%s(", e->name); glsl_emit_expr(kc, e->args[0], t, out); fputc(')', out); return;
        }
        if ((strcmp(e->name, "max") == 0 || strcmp(e->name, "min") == 0) && e->n_args == 2) {
            fprintf(out, "%s(", e->name); glsl_emit_expr(kc, e->args[0], t, out); fputs(", ", out); glsl_emit_expr(kc, e->args[1], t, out); fputc(')', out); return;
        }
        if (strcmp(e->name, "dot4") == 0 && e->n_args == 2) {
            fputs("dot(", out); glsl_emit_expr(kc, e->args[0], t, out); fputs(", ", out); glsl_emit_expr(kc, e->args[1], t, out); fputc(')', out); return;
        }
        if ((strcmp(e->name, "block_sum") == 0 || strcmp(e->name, "block_max") == 0) && e->n_args == 1) {
            fprintf(out, "zero_%s(", e->name); glsl_emit_expr(kc, e->args[0], t, out); fputc(')', out); return;
        }
        if (strcmp(e->name, "load4") == 0 && e->n_args >= 2 && e->args[0]->kind == ZEX_VAR) {
            const zc_param_t *tp = k_find_param(kc->k, e->args[0]->name);
            if (tp->ty == ZTY_TENSOR_BF16 || tp->ty == ZTY_TENSOR_FP16) {
                const char *fn = (tp->ty == ZTY_TENSOR_BF16) ? "zero_bf16_load4" : "zero_fp16_load4";
                fprintf(out, "%s(%s_data[((", fn, tp->name);
                emit_glsl_lin_off(kc, tp, &e->args[1], t, out);
                fprintf(out, ") >> 1)], %s_data[(((", tp->name);
                emit_glsl_lin_off(kc, tp, &e->args[1], t, out);
                fputs(") >> 1) + 1)])", out);
            } else {
                fprintf(out, "vec4(%s_data[", tp->name); emit_glsl_lin_off(kc, tp, &e->args[1], t, out);
                fprintf(out, "], %s_data[(", tp->name); emit_glsl_lin_off(kc, tp, &e->args[1], t, out);
                fprintf(out, ") + 1], %s_data[(", tp->name); emit_glsl_lin_off(kc, tp, &e->args[1], t, out);
                fprintf(out, ") + 2], %s_data[(", tp->name); emit_glsl_lin_off(kc, tp, &e->args[1], t, out);
                fputs(") + 3])", out);
            }
            return;
        }
    }
    if (e->kind == ZEX_INDEX) {
        if (k_is_shared(kc->k, e->name)) {
            fputs(e->name, out);
            for (int i = 0; i < e->n_args; ++i) { fputc('[', out); glsl_emit_expr(kc, e->args[i], t, out); fputc(']', out); }
            return;
        }
        const zc_param_t *tp = k_find_param(kc->k, e->name);
        if (tp) {
            if (tp->ty == ZTY_TENSOR_BF16 || tp->ty == ZTY_TENSOR_FP16) {
                const char *fn = (tp->ty == ZTY_TENSOR_BF16) ? "zero_bf16_load" : "zero_fp16_load";
                fprintf(out, "%s(%s_data[((", fn, tp->name);
                emit_glsl_lin_off(kc, tp, e->args, t, out);
                fputs(") >> 1)], ((", out);
                emit_glsl_lin_off(kc, tp, e->args, t, out);
                fputs(") & 1))", out);
            } else {
                fprintf(out, "%s_data[", tp->name);
                emit_glsl_lin_off(kc, tp, e->args, t, out);
                fputc(']', out);
            }
            return;
        }
    }
    if (e->kind == ZEX_UNARY) {
        fprintf(out, "(%s(", strcmp(e->op, "not") == 0 ? "!" : "-");
        glsl_emit_expr(kc, e->lhs, t, out);
        fputs("))", out);
        return;
    }
    if (e->kind == ZEX_SELECT) {
        fputs("((", out); glsl_emit_expr(kc, e->cond, t, out);
        fputs(") ? (", out); glsl_emit_expr(kc, e->lhs, t, out);
        fputs(") : (", out); glsl_emit_expr(kc, e->rhs, t, out);
        fputs("))", out);
        return;
    }
    if (e->kind == ZEX_BINOP) {
        const char *cop = e->op;
        if (strcmp(e->op, "and") == 0) cop = "&&";
        else if (strcmp(e->op, "or") == 0) cop = "||";
        else if (strcmp(e->op, "//") == 0) cop = "/";
        fputs("((", out); glsl_emit_expr(kc, e->lhs, t, out);
        fprintf(out, ") %s (", cop); glsl_emit_expr(kc, e->rhs, t, out);
        fputs("))", out);
    }
}

static void glsl_emit_stmts(zc_kc_t *kc, zc_stmt_t *const *stmts, int n, const zc_target_t *t, FILE *out, int ind) {
    for (int i = 0; i < n; ++i) {
        const zc_stmt_t *st = stmts[i];
        if (st->kind == ZST_ASSIGN || st->kind == ZST_LET || st->kind == ZST_VAR) {
            if (!kc_has_local(kc, st->name)) {
                zc_type_t ty = kc_infer_ty(kc, st->expr);
                kc_add_local(kc, st->name, ty);
                fprintf(out, "%*s%s %s = ", ind, "", glsl_type_str(ty), st->name);
            } else {
                fprintf(out, "%*s%s = ", ind, "", st->name);
            }
            glsl_emit_expr(kc, st->expr, t, out);
            fputs(";\n", out);
        } else if (st->kind == ZST_INDEX_ASSIGN) {
            if (k_is_shared(kc->k, st->name)) {
                fprintf(out, "%*s%s", ind, "", st->name);
                for (int j = 0; j < st->n_indices; ++j) { fputc('[', out); glsl_emit_expr(kc, st->indices[j], t, out); fputc(']', out); }
                fputs(" = ", out); glsl_emit_expr(kc, st->expr, t, out); fputs(";\n", out);
            } else {
                const zc_param_t *tp = k_find_param(kc->k, st->name);
                if (!tp) continue;
                if (tp->ty == ZTY_TENSOR_BF16 || tp->ty == ZTY_TENSOR_FP16) {
                    int tid = ++kc->tmp_id;
                    const char *cfn = (tp->ty == ZTY_TENSOR_BF16) ? "zero_f32_to_bf16" : "zero_f32_to_fp16";
                    fprintf(out, "%*sint _off_%d = ", ind, "", tid); emit_glsl_lin_off(kc, tp, st->indices, t, out); fputs(";\n", out);
                    fprintf(out, "%*suint _val_%d = %s(", ind, "", tid, cfn); glsl_emit_expr(kc, st->expr, t, out); fputs(");\n", out);
                    fprintf(out, "%*sif ((_off_%d & 1) == 0) { atomicAnd(%s_data[_off_%d >> 1], 0xffff0000u); atomicOr(%s_data[_off_%d >> 1], _val_%d); }\n",
                            ind, "", tid, tp->name, tid, tp->name, tid, tid);
                    fprintf(out, "%*selse { atomicAnd(%s_data[_off_%d >> 1], 0x0000ffffu); atomicOr(%s_data[_off_%d >> 1], _val_%d << 16); }\n",
                            ind, "", tp->name, tid, tp->name, tid, tid);
                } else {
                    fprintf(out, "%*s%s_data[", ind, "", tp->name);
                    emit_glsl_lin_off(kc, tp, st->indices, t, out);
                    fputs("] = ", out); glsl_emit_expr(kc, st->expr, t, out); fputs(";\n", out);
                }
            }
        } else if (st->kind == ZST_EXPR && st->expr && st->expr->kind == ZEX_CALL) {
            if (strcmp(st->expr->name, "sync_threads") == 0) {
                fprintf(out, "%*sbarrier();\n", ind, "");
            } else if (strcmp(st->expr->name, "store4") == 0 && st->expr->n_args >= 3) {
                const zc_param_t *tp = k_find_param(kc->k, st->expr->args[0]->name);
                int tid = ++kc->tmp_id;
                fprintf(out, "%*sint _off_%d = ", ind, "", tid); emit_glsl_lin_off(kc, tp, &st->expr->args[1], t, out); fputs(";\n", out);
                fprintf(out, "%*svec4 _v4_%d = ", ind, "", tid); glsl_emit_expr(kc, st->expr->args[st->expr->n_args - 1], t, out); fputs(";\n", out);
                if (tp->ty == ZTY_TENSOR_BF16) {
                    fprintf(out, "%*s%s_data[_off_%d >> 1] = zero_f32_to_bf16(_v4_%d.x) | (zero_f32_to_bf16(_v4_%d.y) << 16);\n", ind, "", tp->name, tid, tid, tid);
                    fprintf(out, "%*s%s_data[(_off_%d >> 1) + 1] = zero_f32_to_bf16(_v4_%d.z) | (zero_f32_to_bf16(_v4_%d.w) << 16);\n", ind, "", tp->name, tid, tid, tid);
                } else if (tp->ty == ZTY_TENSOR_FP16) {
                    fprintf(out, "%*s%s_data[_off_%d >> 1] = packHalf2x16(_v4_%d.xy);\n", ind, "", tp->name, tid, tid);
                    fprintf(out, "%*s%s_data[(_off_%d >> 1) + 1] = packHalf2x16(_v4_%d.zw);\n", ind, "", tp->name, tid, tid);
                } else {
                    fprintf(out, "%*s%s_data[_off_%d] = _v4_%d.x; %s_data[_off_%d + 1] = _v4_%d.y; %s_data[_off_%d + 2] = _v4_%d.z; %s_data[_off_%d + 3] = _v4_%d.w;\n",
                            ind, "", tp->name, tid, tid, tp->name, tid, tid, tp->name, tid, tid, tp->name, tid, tid);
                }
            }
        } else if (st->kind == ZST_IF) {
            fprintf(out, "%*sif (", ind, ""); glsl_emit_expr(kc, st->cond, t, out); fputs(") {\n", out);
            int sv = kc->n_locals;
            glsl_emit_stmts(kc, st->then_body, st->n_then, t, out, ind + 4);
            kc->n_locals = sv;
            if (st->n_else > 0) {
                fprintf(out, "%*s} else {\n", ind, "");
                glsl_emit_stmts(kc, st->else_body, st->n_else, t, out, ind + 4);
                kc->n_locals = sv;
            }
            fprintf(out, "%*s}\n", ind, "");
        } else if (st->kind == ZST_FOR) {
            int sv = kc->n_locals;
            int tid = ++kc->tmp_id;
            fprintf(out, "%*sint _z_stop_%d = ", ind, "", tid); glsl_emit_expr(kc, st->stop, t, out); fputs(";\n", out);
            snprintf(kc->loop_vars[kc->n_loops++], ZC_MAX_NAME, "%s", st->name);
            fprintf(out, "%*sfor (int %s = ", ind, "", st->name); glsl_emit_expr(kc, st->start, t, out);
            fprintf(out, "; %s < _z_stop_%d; %s += %" PRId64 ") {\n", st->name, tid, st->name, st->step);
            glsl_emit_stmts(kc, st->then_body, st->n_then, t, out, ind + 4);
            fprintf(out, "%*s}\n", ind, "");
            kc->n_loops--;
            kc->n_locals = sv;
        }
    }
}

bool zc_emit_kernel_vulkan(const zc_module_t *mod, const zc_kernel_t *k, const zc_target_t *t, FILE *out) {
    int64_t bx = k->block[0];
    int64_t by = k->n_block > 1 ? k->block[1] : 1;
    int64_t bt = bx * by;
    bool has_scalars = false;
    for (int i = 0; i < k->n_params; ++i) if (k->params[i].access == ZACC_NONE) has_scalars = true;
    bool has_16b_sc = has_16b_scalar_store_stmts(k, k->body, k->n_body);

    fprintf(out, "#version 450\n// Generated natively by Tbench Zero Stage-2 zeroc (Apache-2.0, zero Python)\n");
    fprintf(out, "// Kernel: %s | Target: %s (Vulkan GLSL 4.50 -> SPIR-V)\n\n", k->name, t->id);
    fprintf(out, "layout(local_size_x = %" PRId64 ", local_size_y = %" PRId64 ", local_size_z = 1) in;\n\n", bx, by);
    if (has_scalars) {
        fputs("layout(push_constant) uniform ZeroPushConstants {\n", out);
        for (int i = 0; i < k->n_params; ++i) {
            if (k->params[i].access == ZACC_NONE) fprintf(out, "    %s %s;\n", glsl_type_str(k->params[i].ty), k->params[i].name);
        }
        fputs("} pc;\n\n", out);
    }
    int bind = 0;
    for (int i = 0; i < k->n_params; ++i) {
        const zc_param_t *p = &k->params[i];
        if (p->access == ZACC_NONE) continue;
        const char *qual = (p->access == ZACC_IN) ? "readonly " : (p->ty == ZTY_TENSOR_F32 || !has_16b_sc) ? "writeonly " : "";
        const char *elem = (p->ty == ZTY_TENSOR_F32) ? "float" : "uint";
        fprintf(out, "layout(std430, set = 0, binding = %d) %sbuffer Buf_%s { %s %s_data[]; };\n",
                bind++, qual, p->name, elem, p->name);
    }
    fputc('\n', out);
    for (int i = 0; i < k->n_shared; ++i) {
        fprintf(out, "shared float %s", k->shared_list[i]->name);
        for (int d = 0; d < k->shared_list[i]->n_shared_dims; ++d) fprintf(out, "[%" PRId64 "]", k->shared_list[i]->shared_dims[d]);
        fputs(";\n", out);
    }
    if (k->uses_block_sum || k->uses_block_max) {
        fprintf(out, "shared float _zero_reduce_scratch[%" PRId64 "];\n", bt);
    }
    if (k->n_shared > 0 || k->uses_block_sum || k->uses_block_max) fputc('\n', out);

    if (k->uses_bf16 || k->uses_fp16) {
        fputs(
            "float zero_bf16_load(uint word, int hi) { uint bits = (hi == 0) ? ((word & 0xffffu) << 16) : (word & 0xffff0000u); return uintBitsToFloat(bits); }\n"
            "uint zero_f32_to_bf16(float f) { uint u = floatBitsToUint(f); return ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16) & 0xffffu; }\n"
            "vec4 zero_bf16_load4(uint w0, uint w1) { return vec4(zero_bf16_load(w0, 0), zero_bf16_load(w0, 1), zero_bf16_load(w1, 0), zero_bf16_load(w1, 1)); }\n"
            "float zero_fp16_load(uint word, int hi) { vec2 p = unpackHalf2x16(word); return (hi == 0) ? p.x : p.y; }\n"
            "uint zero_f32_to_fp16(float f) { return packHalf2x16(vec2(f, 0.0)) & 0xffffu; }\n"
            "vec4 zero_fp16_load4(uint w0, uint w1) { vec2 a = unpackHalf2x16(w0); vec2 b = unpackHalf2x16(w1); return vec4(a.x, a.y, b.x, b.y); }\n\n",
            out
        );
    }
    uint32_t init_stride = 0;
    if (bt > 1) {
        init_stride = 1u;
        while ((int64_t)(init_stride << 1u) < bt) init_stride <<= 1u;
    }
    if (k->uses_block_sum) {
        fprintf(out,
            "float zero_block_sum(float v) {\n"
            "    uint lt = gl_LocalInvocationIndex; _zero_reduce_scratch[lt] = v; barrier();\n"
            "    for (uint s = %uu; s > 0u; s >>= 1u) { if (lt < s && (lt + s) < %" PRId64 "u) _zero_reduce_scratch[lt] += _zero_reduce_scratch[lt + s]; barrier(); }\n"
            "    float res = _zero_reduce_scratch[0]; barrier(); return res;\n}\n\n",
            init_stride, bt);
    }
    if (k->uses_block_max) {
        fprintf(out,
            "float zero_block_max(float v) {\n"
            "    uint lt = gl_LocalInvocationIndex; _zero_reduce_scratch[lt] = v; barrier();\n"
            "    for (uint s = %uu; s > 0u; s >>= 1u) { if (lt < s && (lt + s) < %" PRId64 "u) _zero_reduce_scratch[lt] = max(_zero_reduce_scratch[lt], _zero_reduce_scratch[lt + s]); barrier(); }\n"
            "    float res = _zero_reduce_scratch[0]; barrier(); return res;\n}\n\n",
            init_stride, bt);
    }
    zc_kc_t kc;
    memset(&kc, 0, sizeof(kc));
    kc.mod = mod;
    kc.k = k;
    fputs("void main() {\n", out);
    glsl_emit_stmts(&kc, k->body, k->n_body, t, out, 4);
    fputs("}\n", out);
    return true;
}
