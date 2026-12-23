/* Tbench Zero Lightweight GIL-Free C11 Tensor Runtime Implementation (Apache-2.0) */
#define _POSIX_C_SOURCE 200112L

#include "zero_tensor.h"

#include <math.h>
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
