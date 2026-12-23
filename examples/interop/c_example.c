/* Minimal C11 host example calling a Zero-compiled kernel (`add_rms.c` / `add_rms.h`).
 *
 * Build & run after `zero build kernels/add_rms.zero --target cpu:c11 --out build/add_rms`:
 *   cc -std=c11 -O2 -Wall -Wextra -Werror -Ibuild/add_rms \
 *      examples/interop/c_example.c build/add_rms/add_rms.c -lm -o add_rms_demo
 *   ./add_rms_demo
 */
#define _POSIX_C_SOURCE 200112L

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "add_rms.h"

#if defined(_MSC_VER) || defined(_WIN32)
#include <malloc.h>
static float *alloc_f32_aligned16(size_t count) {
    return (float *)_aligned_malloc(count * sizeof(float), 16);
}
static void free_aligned16(void *p) {
    _aligned_free(p);
}
#else
static float *alloc_f32_aligned16(size_t count) {
    void *p = NULL;
    if (posix_memalign(&p, 16, count * sizeof(float)) != 0) {
        return NULL;
    }
    return (float *)p;
}
static void free_aligned16(void *p) {
    free(p);
}
#endif

int main(void) {
    const uint64_t N = 2;
    const uint64_t D = 1024;
    const float eps = 1e-5f;

    float *x = alloc_f32_aligned16((size_t)(N * D));
    float *skip = alloc_f32_aligned16((size_t)(N * D));
    float *w = alloc_f32_aligned16((size_t)D);
    float *y = alloc_f32_aligned16((size_t)(N * D));
    if (!x || !skip || !w || !y) {
        fprintf(stderr, "allocation failed\n");
        return 1;
    }

    for (uint64_t i = 0; i < N * D; ++i) {
        x[i] = 1.5f;
        skip[i] = 0.5f; /* u = x + skip = 2.0 -> rms = sqrt(4 + 1e-5) ~ 2.0 */
    }
    for (uint64_t j = 0; j < D; ++j) {
        w[j] = 1.0f;
    }

    int rc = zero_add_rms_cpu(N, D, eps, x, skip, w, y);
    if (rc != 0) {
        fprintf(stderr, "zero_add_rms_cpu failed with rc=%d\n", rc);
        free_aligned16(x);
        free_aligned16(skip);
        free_aligned16(w);
        free_aligned16(y);
        return 1;
    }

    const float expected = 2.0f / sqrtf(4.0f + eps);
    float max_err = 0.0f;
    for (uint64_t i = 0; i < N * D; ++i) {
        float err = fabsf(y[i] - expected);
        if (err > max_err) {
            max_err = err;
        }
    }

    printf("zero_add_rms_cpu OK (N=%llu, D=%llu, y[0]=%.6f, max_err=%.3e)\n",
           (unsigned long long)N, (unsigned long long)D, y[0], max_err);

    free_aligned16(x);
    free_aligned16(skip);
    free_aligned16(w);
    free_aligned16(y);
    return (max_err < 1e-5f) ? 0 : 1;
}
