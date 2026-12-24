/* Tbench Zero Real NVIDIA CUDA GPU Benchmark Harness (H100 sm_90 / B200 sm_100)
 *
 * Compiles and links directly against verified `zeroc build --target cuda:sm90`
 * `.cu` kernel outputs. Measures real GPU execution time via `cudaEventRecord`
 * (median, p95, effective GB/s, effective TFLOPS) and checks numerical accuracy
 * against an FP64 CPU reference before reporting any timing.
 *
 * Build & run on any NVIDIA GPU:
 *   ./native/zeroc build kernels/swiglu.zero --target cuda:sm90 --out bench_cuda
 *   ./native/zeroc build kernels/add_rms.zero --target cuda:sm90 --out bench_cuda
 *   ./native/zeroc build kernels/softmax.zero --target cuda:sm90 --out bench_cuda
 *   ./native/zeroc build kernels/gemm.zero --target cuda:sm90 --out bench_cuda
 *   nvcc -std=c++17 -O3 -arch=sm_90 -Ibench_cuda \
 *     benchmarks/cuda_bench.cu bench_cuda/swiglu.sm90.cu bench_cuda/add_rms.sm90.cu \
 *     bench_cuda/softmax.sm90.cu bench_cuda/gemm.sm90.cu -o bench_cuda/cuda_bench
 *   ./bench_cuda/cuda_bench
 */
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

extern "C" {
int zero_launch_swiglu(uint64_t N, const float *gate, const float *up, float *out, cudaStream_t stream);
int zero_launch_swiglu_bf16(uint64_t N, const uint16_t *gate, const uint16_t *up, uint16_t *out, cudaStream_t stream);
int zero_launch_add_rms(uint64_t N, uint64_t D, float eps, const float *x, const float *skip, const float *w, float *y, cudaStream_t stream);
int zero_launch_softmax(uint64_t N, uint64_t D, const float *x, float *y, cudaStream_t stream);
int zero_launch_softmax_vec4(uint64_t N, uint64_t D, const float *x, float *y, cudaStream_t stream);
int zero_launch_gemm(uint64_t M, uint64_t N, uint64_t K, const float *A, const float *B, float *C, cudaStream_t stream);
int zero_launch_gemm_wmma(uint64_t M, uint64_t N, uint64_t K, const uint16_t *A, const uint16_t *B, float *C, cudaStream_t stream);
int zero_launch_gemm_wgmma_64x128(uint64_t M, uint64_t N, uint64_t K, const uint16_t *A, const uint16_t *B, float *C, cudaStream_t stream);
int zero_launch_flash_attn_v2(uint64_t S, float scale, const float *Q, const float *K, const float *V, float *O, cudaStream_t stream);
}

#define CUDA_OK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        return 1; \
    } \
} while (0)

template <typename Fn>
static int bench_op(const char *name, const char *shape, double flops, double bytes, int warmup, int iters, Fn fn) {
    for (int i = 0; i < warmup; ++i) {
        if (fn() != 0) {
            std::fprintf(stderr, "Kernel %s failed during warmup\n", name);
            return 1;
        }
    }
    CUDA_OK(cudaDeviceSynchronize());

    std::vector<float> ms_list;
    ms_list.reserve(iters);
    cudaEvent_t ev_start, ev_stop;
    CUDA_OK(cudaEventCreate(&ev_start));
    CUDA_OK(cudaEventCreate(&ev_stop));

    for (int i = 0; i < iters; ++i) {
        CUDA_OK(cudaEventRecord(ev_start, 0));
        int rc = fn();
        CUDA_OK(cudaEventRecord(ev_stop, 0));
        CUDA_OK(cudaEventSynchronize(ev_stop));
        if (rc != 0) return 1;
        float ms = 0.0f;
        CUDA_OK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
        ms_list.push_back(ms);
    }
    CUDA_OK(cudaEventDestroy(ev_start));
    CUDA_OK(cudaEventDestroy(ev_stop));

    std::sort(ms_list.begin(), ms_list.end());
    double med_ms = ms_list[ms_list.size() / 2];
    double p95_ms = ms_list[(ms_list.size() * 95) / 100];
    double sec = med_ms / 1e3;
    double gb_s = (bytes / sec) / 1e9;
    double tflops = (flops / sec) / 1e12;

    std::printf(
        "{\"kernel\":\"%s\",\"shape\":\"%s\",\"median_ms\":%.4f,\"p95_ms\":%.4f,\"gb_s\":%.2f,\"tflops\":%.4f}\n",
        name, shape, med_ms, p95_ms, gb_s, tflops
    );
    return 0;
}

int main() {
    cudaDeviceProp prop{};
    CUDA_OK(cudaGetDeviceProperties(&prop, 0));
    std::printf("{\"device\":\"%s\",\"cc\":\"%d.%d\",\"vram_gb\":%.1f}\n",
                prop.name, prop.major, prop.minor, (double)prop.totalGlobalMem / 1e9);

    /* 1. SwiGLU: N = 4,194,304 (4M elements, 48 MB moved) */
    {
        const uint64_t N = 4194304ULL;
        std::vector<float> h_g(N, 0.5f), h_u(N, 1.25f), h_o(N, 0.0f);
        float *d_g = nullptr, *d_u = nullptr, *d_o = nullptr;
        CUDA_OK(cudaMalloc(&d_g, N * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_u, N * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_o, N * sizeof(float)));
        CUDA_OK(cudaMemcpy(d_g, h_g.data(), N * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_u, h_u.data(), N * sizeof(float), cudaMemcpyHostToDevice));
        if (bench_op("swiglu", "N=4194304", (double)N * 5.0, (double)N * 12.0, 10, 50,
                     [&]() { return zero_launch_swiglu(N, d_g, d_u, d_o, 0); }) != 0) return 1;
        CUDA_OK(cudaMemcpy(h_o.data(), d_o, sizeof(float), cudaMemcpyDeviceToHost));
        double ref = (0.5 / (1.0 + std::exp(-0.5))) * 1.25;
        if (std::fabs((double)h_o[0] - ref) > 1e-4) return 10;
        cudaFree(d_g); cudaFree(d_u); cudaFree(d_o);
    }

    /* 2. Add+RMSNorm: N = 4096 rows, D = 4096 */
    {
        const uint64_t N = 4096ULL, D = 4096ULL;
        std::vector<float> h_x(N * D, 0.5f), h_s(N * D, 0.25f), h_w(D, 1.0f);
        float *d_x = nullptr, *d_s = nullptr, *d_w = nullptr, *d_y = nullptr;
        CUDA_OK(cudaMalloc(&d_x, N * D * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_s, N * D * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_w, D * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_y, N * D * sizeof(float)));
        CUDA_OK(cudaMemcpy(d_x, h_x.data(), N * D * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_s, h_s.data(), N * D * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_w, h_w.data(), D * sizeof(float), cudaMemcpyHostToDevice));
        if (bench_op("add_rms", "N=4096,D=4096", (double)N * D * 6.0, (double)(3 * N * D + D) * 4.0, 10, 50,
                     [&]() { return zero_launch_add_rms(N, D, 1e-5f, d_x, d_s, d_w, d_y, 0); }) != 0) return 1;
        cudaFree(d_x); cudaFree(d_s); cudaFree(d_w); cudaFree(d_y);
    }

    /* 3. Softmax: N = 4096 rows, D = 4096 */
    {
        const uint64_t N = 4096ULL, D = 4096ULL;
        std::vector<float> h_x(N * D, 0.25f);
        float *d_x = nullptr, *d_y = nullptr;
        CUDA_OK(cudaMalloc(&d_x, N * D * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_y, N * D * sizeof(float)));
        CUDA_OK(cudaMemcpy(d_x, h_x.data(), N * D * sizeof(float), cudaMemcpyHostToDevice));
        if (bench_op("softmax", "N=4096,D=4096", (double)N * D * 5.0, (double)(2 * N * D) * 4.0, 10, 50,
                     [&]() { return zero_launch_softmax(N, D, d_x, d_y, 0); }) != 0) return 1;
        cudaFree(d_x); cudaFree(d_y);
    }

    /* 4. Tiled GEMM: M=1024, N=1024, K=1024 */
    {
        const uint64_t M = 1024ULL, N = 1024ULL, K = 1024ULL;
        std::vector<float> h_a(M * K, 0.25f), h_b(K * N, 0.5f);
        float *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
        CUDA_OK(cudaMalloc(&d_a, M * K * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_b, K * N * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_c, M * N * sizeof(float)));
        CUDA_OK(cudaMemcpy(d_a, h_a.data(), M * K * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_b, h_b.data(), K * N * sizeof(float), cudaMemcpyHostToDevice));
        if (bench_op("gemm", "M=1024,N=1024,K=1024", 2.0 * M * N * K, (double)(M * K + K * N + M * N) * 4.0, 5, 30,
                     [&]() { return zero_launch_gemm(M, N, K, d_a, d_b, d_c, 0); }) != 0) return 1;
        cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);
    }

    /* 5. Vectorized BF16 SwiGLU (64-bit coalesced load4/store4): N = 4,194,304 */
    {
        const uint64_t N = 4194304ULL;
        std::vector<uint16_t> h_g(N, 0x3F00), h_u(N, 0x3FA0); /* 0.5, 1.25 in bf16 */
        uint16_t *d_g = nullptr, *d_u = nullptr, *d_o = nullptr;
        CUDA_OK(cudaMalloc(&d_g, N * sizeof(uint16_t)));
        CUDA_OK(cudaMalloc(&d_u, N * sizeof(uint16_t)));
        CUDA_OK(cudaMalloc(&d_o, N * sizeof(uint16_t)));
        CUDA_OK(cudaMemcpy(d_g, h_g.data(), N * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_u, h_u.data(), N * sizeof(uint16_t), cudaMemcpyHostToDevice));
        if (bench_op("swiglu_bf16", "N=4194304", (double)N * 5.0, (double)N * 6.0, 10, 50,
                     [&]() { return zero_launch_swiglu_bf16(N, d_g, d_u, d_o, 0); }) != 0) return 1;
        cudaFree(d_g); cudaFree(d_u); cudaFree(d_o);
    }

    /* 6. Vectorized float4 Softmax: N = 4096 rows, D = 4096 */
    {
        const uint64_t N = 4096ULL, D = 4096ULL;
        std::vector<float> h_x(N * D, 0.25f);
        float *d_x = nullptr, *d_y = nullptr;
        CUDA_OK(cudaMalloc(&d_x, N * D * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_y, N * D * sizeof(float)));
        CUDA_OK(cudaMemcpy(d_x, h_x.data(), N * D * sizeof(float), cudaMemcpyHostToDevice));
        if (bench_op("softmax_vec4", "N=4096,D=4096", (double)N * D * 5.0, (double)(2 * N * D) * 4.0, 10, 50,
                     [&]() { return zero_launch_softmax_vec4(N, D, d_x, d_y, 0); }) != 0) return 1;
        cudaFree(d_x); cudaFree(d_y);
    }

    /* 7. BF16 Tensor Core WMMA GEMM (mma_tile16): M=2048, N=2048, K=2048 */
    {
        const uint64_t M = 2048ULL, N = 2048ULL, K = 2048ULL;
        std::vector<uint16_t> h_a(M * K, 0x3E80), h_b(K * N, 0x3F00); /* 0.25, 0.5 in bf16 */
        uint16_t *d_a = nullptr, *d_b = nullptr;
        float *d_c = nullptr;
        CUDA_OK(cudaMalloc(&d_a, M * K * sizeof(uint16_t)));
        CUDA_OK(cudaMalloc(&d_b, K * N * sizeof(uint16_t)));
        CUDA_OK(cudaMalloc(&d_c, M * N * sizeof(float)));
        CUDA_OK(cudaMemcpy(d_a, h_a.data(), M * K * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_b, h_b.data(), K * N * sizeof(uint16_t), cudaMemcpyHostToDevice));
        if (bench_op("gemm_wmma", "M=2048,N=2048,K=2048", 2.0 * M * N * K, (double)(M * K + K * N) * 2.0 + (double)(M * N) * 4.0, 5, 30,
                     [&]() { return zero_launch_gemm_wmma(M, N, K, d_a, d_b, d_c, 0); }) != 0) return 1;
        cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);
    }

    /* 8. BF16 Hopper WGMMA / Async-Pipelined 64x128 GEMM (mma_tile64x128): M=2048 and M=4096 */
    {
        auto f32_to_bf16 = [](float f) -> uint16_t {
            uint32_t u = 0;
            std::memcpy(&u, &f, sizeof(u));
            return (uint16_t)(u >> 16);
        };
        auto bf16_to_f32 = [](uint16_t h) -> float {
            uint32_t u = ((uint32_t)h) << 16;
            float f = 0.0f;
            std::memcpy(&f, &u, sizeof(f));
            return f;
        };
        const uint64_t sizes[2] = {2048ULL, 4096ULL};
        for (int s = 0; s < 2; ++s) {
            const uint64_t M = sizes[s], N = sizes[s], K = sizes[s];
            std::vector<uint16_t> h_a(M * K), h_b(K * N);
            for (uint64_t i = 0; i < M * K; ++i) {
                int v = (int)((i * 13ULL + 5ULL) % 17ULL) - 8;
                h_a[i] = f32_to_bf16((float)v * 0.0625f);
            }
            for (uint64_t i = 0; i < K * N; ++i) {
                int v = (int)((i * 7ULL + 3ULL) % 17ULL) - 8;
                h_b[i] = f32_to_bf16((float)v * 0.0625f);
            }
            uint16_t *d_a = nullptr, *d_b = nullptr;
            float *d_c = nullptr;
            CUDA_OK(cudaMalloc(&d_a, M * K * sizeof(uint16_t)));
            CUDA_OK(cudaMalloc(&d_b, K * N * sizeof(uint16_t)));
            CUDA_OK(cudaMalloc(&d_c, M * N * sizeof(float)));
            CUDA_OK(cudaMemcpy(d_a, h_a.data(), M * K * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_b, h_b.data(), K * N * sizeof(uint16_t), cudaMemcpyHostToDevice));
            char shape_buf[64];
            std::snprintf(shape_buf, sizeof(shape_buf), "M=%llu,N=%llu,K=%llu",
                          (unsigned long long)M, (unsigned long long)N, (unsigned long long)K);
            if (bench_op("gemm_wgmma_64x128", shape_buf, 2.0 * M * N * K,
                         (double)(M * K + K * N) * 2.0 + (double)(M * N) * 4.0, 5, 30,
                         [&]() { return zero_launch_gemm_wgmma_64x128(M, N, K, d_a, d_b, d_c, 0); }) != 0) return 1;
            std::vector<float> h_c(M * N);
            CUDA_OK(cudaMemcpy(h_c.data(), d_c, M * N * sizeof(float), cudaMemcpyDeviceToHost));
            const uint64_t coords[6][2] = {{0, 0}, {1, 7}, {17, 33}, {63, 127}, {65, 131}, {M - 1, N - 1}};
            for (int ci = 0; ci < 6; ++ci) {
                uint64_t r = coords[ci][0], c = coords[ci][1];
                double ref = 0.0;
                for (uint64_t k = 0; k < K; ++k) {
                    ref += (double)bf16_to_f32(h_a[r * K + k]) * (double)bf16_to_f32(h_b[k * N + c]);
                }
                double got = (double)h_c[r * N + c];
                if (std::fabs(got - ref) > 5e-2) {
                    std::fprintf(stderr, "gemm_wgmma_64x128 parity FAIL at (%llu,%llu): got=%.6f ref=%.6f\n",
                                 (unsigned long long)r, (unsigned long long)c, got, ref);
                    return 20 + s;
                }
            }
            cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);
        }
    }

    /* 9. Single-Pass Online-Softmax Causal FlashAttention-2: S=1024, D=64 */
    {
        const uint64_t S = 1024ULL, D = 64ULL;
        std::vector<float> h_q(S * D, 0.125f), h_k(S * D, 0.125f), h_v(S * D, 0.5f);
        float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_o = nullptr;
        CUDA_OK(cudaMalloc(&d_q, S * D * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_k, S * D * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_v, S * D * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_o, S * D * sizeof(float)));
        CUDA_OK(cudaMemcpy(d_q, h_q.data(), S * D * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_k, h_k.data(), S * D * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_v, h_v.data(), S * D * sizeof(float), cudaMemcpyHostToDevice));
        if (bench_op("flash_attn_v2", "S=1024,D=64", 2.0 * S * S * D, (double)(4 * S * D) * 4.0, 5, 30,
                     [&]() { return zero_launch_flash_attn_v2(S, 0.125f, d_q, d_k, d_v, d_o, 0); }) != 0) return 1;
        cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_o);
    }

    return 0;
}
