/*
 * Copyright 2026 Tbench Inc.
 * SPDX-License-Identifier: LicenseRef-Apache-2.0-NC
 */
/* Tbench Zero Lightweight GIL-Free C11 Tensor Runtime Implementation (Apache-2.0) */
#define _POSIX_C_SOURCE 200809L

#include "zero_tensor.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#include <malloc.h>
#endif

uint32_t zero_dtype_bytes(zero_dtype_t dtype) {
    switch (dtype) {
        case ZERO_DTYPE_F32:
            return 4u;
        case ZERO_DTYPE_BF16:
        case ZERO_DTYPE_FP16:
            return 2u;
        default:
            return 0u;
    }
}

uint16_t zero_rt_f32_to_bf16(float f) {
    uint32_t u = 0u;
    memcpy(&u, &f, sizeof(uint32_t));
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return (uint16_t)((u >> 16) | 0x0040u);
    }
    uint32_t bias = 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)((u + bias) >> 16);
}

float zero_rt_bf16_to_f32(uint16_t h) {
    uint32_t u = ((uint32_t)h) << 16;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(float));
    return f;
}

uint16_t zero_rt_f32_to_fp16(float f) {
    uint32_t u = 0u;
    memcpy(&u, &f, sizeof(uint32_t));
    uint32_t sign = (u >> 16) & 0x8000u;
    uint32_t exp = (u >> 23) & 0xffu;
    uint32_t mant = u & 0x007fffffu;
    if (exp == 255u) {
        return (uint16_t)(sign | 0x7c00u | (mant ? 0x0200u : 0u));
    }
    int32_t e = (int32_t)exp - 127 + 15;
    if (e >= 31) {
        return (uint16_t)(sign | 0x7c00u);
    }
    if (e <= 0) {
        if (e < -10) {
            return (uint16_t)sign;
        }
        mant = (mant | 0x00800000u) >> (14 - e);
        return (uint16_t)(sign | ((mant + 1u) >> 1));
    }
    return (uint16_t)(sign | (((uint32_t)e) << 10) | ((mant + 0x1000u) >> 13));
}

float zero_rt_fp16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x03ffu;
    uint32_t u = 0u;
    if (exp == 0u) {
        if (mant != 0u) {
            exp = 127u - 14u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                exp -= 1u;
            }
            mant &= 0x03ffu;
            u = sign | (exp << 23) | (mant << 13);
        } else {
            u = sign;
        }
    } else if (exp == 31u) {
        u = sign | 0x7f800000u | (mant << 13);
    } else {
        u = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float f = 0.0f;
    memcpy(&f, &u, sizeof(float));
    return f;
}

int zero_tensor_alloc(zero_tensor_t *t, zero_dtype_t dtype, uint32_t ndim, const uint64_t *shape) {
    if (!t || !shape || ndim == 0u || ndim > 4u) {
        return -1;
    }
    const uint32_t eb = zero_dtype_bytes(dtype);
    if (eb == 0u) {
        return -1;
    }
    uint64_t numel = 1ULL;
    for (uint32_t i = 0u; i < ndim; ++i) {
        if (shape[i] == 0ULL) {
            return -1;
        }
        if (numel > UINT64_MAX / shape[i]) {
            return -2;
        }
        numel *= shape[i];
    }
    if (numel > UINT64_MAX / (uint64_t)eb) {
        return -2;
    }
    const uint64_t nbytes = numel * (uint64_t)eb;
    const size_t alloc_size = (size_t)((nbytes + 15ULL) & ~15ULL);

    void *ptr = NULL;
#if defined(_WIN32)
    ptr = _aligned_malloc(alloc_size, 16u);
#else
    if (posix_memalign(&ptr, 16u, alloc_size) != 0) {
        ptr = NULL;
    }
#endif
    if (!ptr) {
        return -3;
    }
    memset(ptr, 0, alloc_size);

    memset(t, 0, sizeof(*t));
    t->data = ptr;
    t->ndim = ndim;
    for (uint32_t i = 0u; i < ndim; ++i) {
        t->shape[i] = shape[i];
    }
    t->dtype = dtype;
    t->numel = numel;
    t->nbytes = nbytes;
    t->owned = true;
    return 0;
}

void zero_tensor_free(zero_tensor_t *t) {
    if (!t) {
        return;
    }
    if (t->owned && t->data) {
#if defined(_WIN32)
        _aligned_free(t->data);
#else
        free(t->data);
#endif
    }
    memset(t, 0, sizeof(*t));
}

bool zero_tensor_is_aligned16(const zero_tensor_t *t) {
    return t != NULL && t->data != NULL && ((((uintptr_t)t->data) & 15u) == 0u);
}

int zero_tensor_fill_f32(zero_tensor_t *t, float value) {
    if (!t || !t->data) {
        return -1;
    }
    if (t->dtype == ZERO_DTYPE_F32) {
        float *p = (float *)t->data;
        for (uint64_t i = 0ULL; i < t->numel; ++i) {
            p[i] = value;
        }
        return 0;
    }
    if (t->dtype == ZERO_DTYPE_BF16) {
        uint16_t *p = (uint16_t *)t->data;
        const uint16_t bv = zero_rt_f32_to_bf16(value);
        for (uint64_t i = 0ULL; i < t->numel; ++i) {
            p[i] = bv;
        }
        return 0;
    }
    if (t->dtype == ZERO_DTYPE_FP16) {
        uint16_t *p = (uint16_t *)t->data;
        const uint16_t hv = zero_rt_f32_to_fp16(value);
        for (uint64_t i = 0ULL; i < t->numel; ++i) {
            p[i] = hv;
        }
        return 0;
    }
    return -2;
}

float zero_tensor_max_abs_diff_f32(const zero_tensor_t *a, const zero_tensor_t *b) {
    if (!a || !b || !a->data || !b->data || a->numel != b->numel || a->dtype != ZERO_DTYPE_F32 || b->dtype != ZERO_DTYPE_F32) {
        return INFINITY;
    }
    const float *pa = (const float *)a->data;
    const float *pb = (const float *)b->data;
    float worst = 0.0f;
    for (uint64_t i = 0ULL; i < a->numel; ++i) {
        float d = fabsf(pa[i] - pb[i]);
        if (d > worst) {
            worst = d;
        }
    }
    return worst;
}

float zero_tensor_read_elem_f32(const zero_tensor_t *t, uint64_t idx) {
    if (!t || !t->data || idx >= t->numel) return 0.0f;
    if (t->dtype == ZERO_DTYPE_F32) return ((const float *)t->data)[idx];
    if (t->dtype == ZERO_DTYPE_BF16) return zero_rt_bf16_to_f32(((const uint16_t *)t->data)[idx]);
    return zero_rt_fp16_to_f32(((const uint16_t *)t->data)[idx]);
}

void zero_tensor_write_elem_f32(zero_tensor_t *t, uint64_t idx, float value) {
    if (!t || !t->data || idx >= t->numel) return;
    if (t->dtype == ZERO_DTYPE_F32) ((float *)t->data)[idx] = value;
    else if (t->dtype == ZERO_DTYPE_BF16) ((uint16_t *)t->data)[idx] = zero_rt_f32_to_bf16(value);
    else ((uint16_t *)t->data)[idx] = zero_rt_f32_to_fp16(value);
}

int zero_tensor_copy(zero_tensor_t *dst, const zero_tensor_t *src) {
    if (!dst || !src || !dst->data || !src->data || dst->numel != src->numel) return -1;
    if (dst->dtype == src->dtype) {
        memcpy(dst->data, src->data, (size_t)src->nbytes);
        return 0;
    }
    for (uint64_t i = 0ULL; i < src->numel; ++i) {
        zero_tensor_write_elem_f32(dst, i, zero_tensor_read_elem_f32(src, i));
    }
    return 0;
}

float zero_tensor_sum_f32(const zero_tensor_t *t) {
    if (!t || !t->data || t->numel == 0ULL) return 0.0f;
    double acc = 0.0;
    for (uint64_t i = 0ULL; i < t->numel; ++i) {
        acc += (double)zero_tensor_read_elem_f32(t, i);
    }
    return (float)acc;
}

float zero_tensor_max_f32(const zero_tensor_t *t) {
    if (!t || !t->data || t->numel == 0ULL) return -INFINITY;
    float best = zero_tensor_read_elem_f32(t, 0ULL);
    for (uint64_t i = 1ULL; i < t->numel; ++i) {
        float v = zero_tensor_read_elem_f32(t, i);
        if (v > best) best = v;
    }
    return best;
}

float zero_tensor_dot_f32(const zero_tensor_t *a, const zero_tensor_t *b) {
    if (!a || !b || !a->data || !b->data || a->numel != b->numel) return 0.0f;
    double acc = 0.0;
    for (uint64_t i = 0ULL; i < a->numel; ++i) {
        acc += (double)zero_tensor_read_elem_f32(a, i) * (double)zero_tensor_read_elem_f32(b, i);
    }
    return (float)acc;
}

float zero_tensor_l2_norm_f32(const zero_tensor_t *t) {
    if (!t || !t->data) return 0.0f;
    double acc = 0.0;
    for (uint64_t i = 0ULL; i < t->numel; ++i) {
        double v = (double)zero_tensor_read_elem_f32(t, i);
        acc += v * v;
    }
    return (float)sqrt(acc);
}

int zero_tensor_add_f32(const zero_tensor_t *a, const zero_tensor_t *b, zero_tensor_t *out) {
    if (!a || !b || !out || !a->data || !b->data || !out->data) return -1;
    if (a->numel != b->numel || a->numel != out->numel) return -2;
    for (uint64_t i = 0ULL; i < a->numel; ++i) {
        float v = zero_tensor_read_elem_f32(a, i) + zero_tensor_read_elem_f32(b, i);
        zero_tensor_write_elem_f32(out, i, v);
    }
    return 0;
}

int zero_tensor_mul_f32(const zero_tensor_t *a, const zero_tensor_t *b, zero_tensor_t *out) {
    if (!a || !b || !out || !a->data || !b->data || !out->data) return -1;
    if (a->numel != b->numel || a->numel != out->numel) return -2;
    for (uint64_t i = 0ULL; i < a->numel; ++i) {
        float v = zero_tensor_read_elem_f32(a, i) * zero_tensor_read_elem_f32(b, i);
        zero_tensor_write_elem_f32(out, i, v);
    }
    return 0;
}

int zero_tensor_scale_f32(const zero_tensor_t *a, float alpha, zero_tensor_t *out) {
    if (!a || !out || !a->data || !out->data || a->numel != out->numel) return -1;
    for (uint64_t i = 0ULL; i < a->numel; ++i) {
        zero_tensor_write_elem_f32(out, i, zero_tensor_read_elem_f32(a, i) * alpha);
    }
    return 0;
}

int zero_tensor_matmul_f32(
    const zero_tensor_t *a,
    const zero_tensor_t *b,
    zero_tensor_t *out,
    uint64_t m,
    uint64_t n,
    uint64_t k
) {
    if (!a || !b || !out || !a->data || !b->data || !out->data) return -1;
    if (a->numel < m * k || b->numel < k * n || out->numel < m * n) return -2;
    for (uint64_t i = 0ULL; i < m; ++i) {
        for (uint64_t j = 0ULL; j < n; ++j) {
            double acc = 0.0;
            for (uint64_t p = 0ULL; p < k; ++p) {
                acc += (double)zero_tensor_read_elem_f32(a, i * k + p) *
                       (double)zero_tensor_read_elem_f32(b, p * n + j);
            }
            zero_tensor_write_elem_f32(out, i * n + j, (float)acc);
        }
    }
    return 0;
}

/* Portable binary `.zt` tensor file format:
 *   [4B magic "ZT01"][4B dtype][4B ndim][4*8B shape][nbytes payload]
 */
int zero_tensor_save(const zero_tensor_t *t, const char *path) {
    if (!t || !t->data || !path) return -1;
    FILE *f = fopen(path, "wb");
    if (!f) return -2;
    const char magic[4] = {'Z', 'T', '0', '1'};
    uint32_t dt = (uint32_t)t->dtype;
    uint32_t nd = t->ndim;
    bool ok = (fwrite(magic, 1, 4, f) == 4) &&
              (fwrite(&dt, sizeof(dt), 1, f) == 1) &&
              (fwrite(&nd, sizeof(nd), 1, f) == 1) &&
              (fwrite(t->shape, sizeof(uint64_t), 4, f) == 4) &&
              (fwrite(t->data, 1, (size_t)t->nbytes, f) == (size_t)t->nbytes);
    fclose(f);
    return ok ? 0 : -3;
}

int zero_tensor_load(zero_tensor_t *out, const char *path) {
    if (!out || !path) return -1;
    FILE *f = fopen(path, "rb");
    if (!f) return -2;
    char magic[4] = {0, 0, 0, 0};
    uint32_t dt = 0u, nd = 0u;
    uint64_t sh[4] = {0, 0, 0, 0};
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "ZT01", 4) != 0 ||
        fread(&dt, sizeof(dt), 1, f) != 1 ||
        fread(&nd, sizeof(nd), 1, f) != 1 ||
        fread(sh, sizeof(uint64_t), 4, f) != 4) {
        fclose(f);
        return -3;
    }
    if (zero_tensor_alloc(out, (zero_dtype_t)dt, nd, sh) != 0) {
        fclose(f);
        return -4;
    }
    if (fread(out->data, 1, (size_t)out->nbytes, f) != (size_t)out->nbytes) {
        zero_tensor_free(out);
        fclose(f);
        return -5;
    }
    fclose(f);
    return 0;
}
