/*
 * Copyright 2026 Tbench Inc.
 * SPDX-License-Identifier: LicenseRef-Apache-2.0-NC
 */
/* Tbench Zero Lightweight GIL-Free C11 Tensor Runtime (Apache-2.0)
 *
 * Guarantees 16-byte aligned memory allocations compatible with Zero's verified
 * load4/store4 SIMD/vector contracts across f32, bf16, and fp16 storage,
 * plus native BLAS-like tensor ops and portable binary `.zt` serialization.
 */
#ifndef ZERO_TENSOR_H
#define ZERO_TENSOR_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    ZERO_DTYPE_F32 = 0,
    ZERO_DTYPE_BF16 = 1,
    ZERO_DTYPE_FP16 = 2
} zero_dtype_t;

typedef struct {
    void *data;
    uint32_t ndim;
    uint64_t shape[4];
    zero_dtype_t dtype;
    uint64_t numel;
    uint64_t nbytes;
    bool owned;
} zero_tensor_t;

uint32_t zero_dtype_bytes(zero_dtype_t dtype);
int zero_tensor_alloc(zero_tensor_t *t, zero_dtype_t dtype, uint32_t ndim, const uint64_t *shape);
void zero_tensor_free(zero_tensor_t *t);
bool zero_tensor_is_aligned16(const zero_tensor_t *t);
int zero_tensor_fill_f32(zero_tensor_t *t, float value);
float zero_tensor_max_abs_diff_f32(const zero_tensor_t *a, const zero_tensor_t *b);
uint16_t zero_rt_f32_to_bf16(float f);
float zero_rt_bf16_to_f32(uint16_t h);
uint16_t zero_rt_f32_to_fp16(float f);
float zero_rt_fp16_to_f32(uint16_t h);

/* Rich native tensor ops (f32 / bf16 / fp16 elementwise & reductions) */
float zero_tensor_read_elem_f32(const zero_tensor_t *t, uint64_t idx);
void zero_tensor_write_elem_f32(zero_tensor_t *t, uint64_t idx, float value);
int zero_tensor_copy(zero_tensor_t *dst, const zero_tensor_t *src);
float zero_tensor_sum_f32(const zero_tensor_t *t);
float zero_tensor_max_f32(const zero_tensor_t *t);
float zero_tensor_dot_f32(const zero_tensor_t *a, const zero_tensor_t *b);
float zero_tensor_l2_norm_f32(const zero_tensor_t *t);
int zero_tensor_add_f32(const zero_tensor_t *a, const zero_tensor_t *b, zero_tensor_t *out);
int zero_tensor_mul_f32(const zero_tensor_t *a, const zero_tensor_t *b, zero_tensor_t *out);
int zero_tensor_scale_f32(const zero_tensor_t *a, float alpha, zero_tensor_t *out);
int zero_tensor_matmul_f32(
    const zero_tensor_t *a,
    const zero_tensor_t *b,
    zero_tensor_t *out,
    uint64_t m,
    uint64_t n,
    uint64_t k
);
int zero_tensor_save(const zero_tensor_t *t, const char *path);
int zero_tensor_load(zero_tensor_t *out, const char *path);

#ifdef __cplusplus
}
#endif
#endif /* ZERO_TENSOR_H */
