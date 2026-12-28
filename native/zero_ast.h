/*
 * Copyright 2026 Tbench Inc.
 * SPDX-License-Identifier: LicenseRef-Apache-2.0-NC
 */
/*
 * Tbench Zero — Native Stage-2 Compiler AST & IR Definitions
 * Supports BOTH:
 *   - Tier 1: Zero Host Language (`fn`, `struct`, `let`, `var`, `for`, `while`, `break`, `continue`,
 *             `launch`, native tensors, `StrBuf`, `IVec`, file/CLI I/O)
 *   - Tier 2: Verified `@kernel` Accelerator Subset (Z3-proved CUDA/HIP/Metal/Vulkan/C11)
 *
 * Licensed under the Apache 2.0-NC License (LicenseRef-Apache-2.0-NC).
 */

#ifndef ZERO_AST_H
#define ZERO_AST_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#define ZC_MAX_NAME      64
#define ZC_MAX_STR       1024
#define ZC_MAX_PARAMS    24
#define ZC_MAX_DIMS      4
#define ZC_MAX_ARGS      24
#define ZC_MAX_STMTS     512
#define ZC_MAX_CONSTS    64
#define ZC_MAX_STRUCTS   32
#define ZC_MAX_FIELDS    16
#define ZC_MAX_KERNELS   32
#define ZC_MAX_FUNCS     256
#define ZC_MAX_SHARED    16
#define ZC_MAX_REQUIRES  32

typedef enum {
    ZTY_VOID = 0,
    ZTY_DIM,
    ZTY_I32,
    ZTY_I64,
    ZTY_F32,
    ZTY_BOOL,
    ZTY_STR,
    ZTY_STRBUF,
    ZTY_IVEC,
    ZTY_TENSOR_F32,
    ZTY_TENSOR_BF16,
    ZTY_TENSOR_FP16,
    ZTY_VEC4_F32,
    ZTY_STRUCT,
} zc_type_t;

typedef enum {
    ZACC_NONE = 0,
    ZACC_IN,
    ZACC_OUT,
} zc_access_t;

typedef struct {
    bool is_const;
    int64_t const_val;
    char name[ZC_MAX_NAME];
} zc_dim_ref_t;

typedef struct zc_expr zc_expr_t;
typedef struct zc_stmt zc_stmt_t;

typedef enum {
    ZEX_INT = 1,
    ZEX_FLOAT,
    ZEX_BOOL,
    ZEX_STR,
    ZEX_VAR,
    ZEX_UNARY,
    ZEX_BINOP,
    ZEX_CALL,
    ZEX_INDEX,
    ZEX_SELECT,
    ZEX_FIELD,
    ZEX_LAUNCH,
} zc_expr_kind_t;

struct zc_expr {
    zc_expr_kind_t kind;
    int line;
    int col;
    zc_type_t inferred_ty;

    int64_t ival;
    double fval;
    bool bval;
    char sval[ZC_MAX_STR];
    char op[8];
    char name[ZC_MAX_NAME];

    zc_expr_t *lhs;
    zc_expr_t *rhs;
    zc_expr_t *cond;
    zc_expr_t *args[ZC_MAX_ARGS];
    int n_args;
};

typedef enum {
    ZST_LET = 1,
    ZST_VAR,
    ZST_ASSIGN,
    ZST_INDEX_ASSIGN,
    ZST_FIELD_ASSIGN,
    ZST_EXPR,
    ZST_RETURN,
    ZST_IF,
    ZST_FOR,
    ZST_WHILE,
    ZST_BREAK,
    ZST_CONTINUE,
    ZST_SHARED,
    ZST_REQUIRES,
} zc_stmt_kind_t;

struct zc_stmt {
    zc_stmt_kind_t kind;
    int line;
    int col;

    char name[ZC_MAX_NAME];
    char field[ZC_MAX_NAME];
    char struct_type_name[ZC_MAX_NAME];
    zc_type_t decl_ty;
    bool has_decl_ty;

    zc_expr_t *expr;
    zc_expr_t *cond;
    zc_expr_t *start;
    zc_expr_t *stop;
    int64_t step;

    zc_expr_t *indices[ZC_MAX_DIMS];
    int n_indices;
    int64_t shared_dims[ZC_MAX_DIMS];
    int n_shared_dims;

    zc_stmt_t **then_body;
    int n_then;
    zc_stmt_t **else_body;
    int n_else;
};

typedef struct {
    char name[ZC_MAX_NAME];
    zc_type_t ty;
    char struct_name[ZC_MAX_NAME];
    zc_access_t access;
    zc_dim_ref_t dims[ZC_MAX_DIMS];
    int n_dims;
    int line;
} zc_param_t;

typedef struct {
    char name[ZC_MAX_NAME];
    int64_t value;
    int line;
} zc_const_t;

typedef struct {
    char name[ZC_MAX_NAME];
    char field_names[ZC_MAX_FIELDS][ZC_MAX_NAME];
    zc_type_t field_types[ZC_MAX_FIELDS];
    int n_fields;
    int line;
} zc_struct_t;

typedef struct {
    char name[ZC_MAX_NAME];
    int line;
    zc_expr_t *grid[2];
    int n_grid;
    int64_t block[2];
    int n_block;
    zc_param_t params[ZC_MAX_PARAMS];
    int n_params;
    zc_expr_t *requires_list[ZC_MAX_REQUIRES];
    int n_requires;
    zc_stmt_t *shared_list[ZC_MAX_SHARED];
    int n_shared;
    zc_stmt_t **body;
    int n_body;
    bool uses_block_sum;
    bool uses_block_max;
    bool uses_bf16;
    bool uses_fp16;
    bool uses_vec4;
    bool uses_tile_mma;
    bool uses_tile_mma64x128;
} zc_kernel_t;

typedef struct {
    char name[ZC_MAX_NAME];
    int line;
    zc_param_t params[ZC_MAX_PARAMS];
    int n_params;
    zc_type_t ret_ty;
    char ret_struct[ZC_MAX_NAME];
    zc_stmt_t **body;
    int n_body;
} zc_func_t;

typedef struct {
    char filename[512];
    zc_const_t consts[ZC_MAX_CONSTS];
    int n_consts;
    zc_struct_t structs[ZC_MAX_STRUCTS];
    int n_structs;
    zc_kernel_t kernels[ZC_MAX_KERNELS];
    int n_kernels;
    zc_func_t funcs[ZC_MAX_FUNCS];
    int n_funcs;

    /* Simple arena for AST nodes */
    zc_expr_t *expr_pool;
    int expr_used;
    int expr_cap;
    zc_stmt_t *stmt_pool;
    int stmt_used;
    int stmt_cap;
    zc_stmt_t **stmt_ptr_pool;
    int stmt_ptr_used;
    int stmt_ptr_cap;
} zc_module_t;

typedef struct {
    const char *id;
    const char *backend; /* "cuda" | "hip" | "metal" | "vulkan" | "cpu" */
    const char *arch;
    int subgroup_width;
    int max_threads;
    int static_shared_limit;
} zc_target_t;

/* Lexer & parser API (zero_lexer_parser.c) */
void zc_module_init(zc_module_t *mod, const char *filename);
void zc_module_free(zc_module_t *mod);
bool zc_parse_source(const char *src, zc_module_t *mod, char *err_buf, size_t err_cap);
bool zc_lookup_const(const zc_module_t *mod, const char *name, int64_t *out_val);
const zc_kernel_t *zc_find_kernel(const zc_module_t *mod, const char *name);
const zc_struct_t *zc_find_struct(const zc_module_t *mod, const char *name);

/* Native Z3 verifier API (zero_verify_native.c) */
bool zc_verify_module_native(
    const zc_module_t *mod,
    const zc_target_t *targets,
    int n_targets,
    const void *z3_api_ptr,
    uint32_t timeout_ms,
    bool quiet
);

/* Native codegen API (zero_codegen_native.c) */
bool zc_emit_standalone_c11(const zc_module_t *mod, FILE *out, int cpu_subgroup);
bool zc_emit_kernel_c11_header(const zc_module_t *mod, const zc_kernel_t *k, FILE *out);
bool zc_emit_kernel_c11_source(const zc_module_t *mod, const zc_kernel_t *k, FILE *out, int cpu_subgroup);
bool zc_emit_kernel_gpu(const zc_module_t *mod, const zc_kernel_t *k, const zc_target_t *t, FILE *out);
bool zc_emit_kernel_metal(const zc_module_t *mod, const zc_kernel_t *k, const zc_target_t *t, FILE *out);
bool zc_emit_kernel_vulkan(const zc_module_t *mod, const zc_kernel_t *k, const zc_target_t *t, FILE *out);

#endif /* ZERO_AST_H */
