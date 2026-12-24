/* Tbench Zero Real AMD ROCm HIP GPU Benchmark Harness (MI300X gfx942)
 *
 * Build & run on any AMD Instinct GPU with ROCm:
 *   ./native/zeroc build kernels/swiglu.zero --target hip:gfx942 --out bench_hip
 *   ./native/zeroc build kernels/add_rms.zero --target hip:gfx942 --out bench_hip
 *   ./native/zeroc build kernels/softmax.zero --target hip:gfx942 --out bench_hip
 *   ./native/zeroc build kernels/gemm.zero --target hip:gfx942 --out bench_hip
 *   /opt/rocm/bin/hipcc -std=c++17 -O3 --offload-arch=gfx942 -Ibench_hip \
 *     benchmarks/hip_bench.hip bench_hip/swiglu.gfx942.hip bench_hip/add_rms.gfx942.hip \
 *     bench_hip/softmax.gfx942.hip bench_hip/gemm.gfx942.hip -o bench_hip/hip_bench
 *   ./bench_hip/hip_bench
 */
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

extern "C" {
int zero_launch_swiglu(uint64_t N, const float *gate, const float *up, float *out, hipStream_t stream);
int zero_launch_swiglu_bf16(uint64_t N, const uint16_t *gate, const uint16_t *up, uint16_t *out, hipStream_t stream);
int zero_launch_add_rms(uint64_t N, uint64_t D, float eps, const float *x, const float *skip, const float *w, float *y, hipStream_t stream);
int zero_launch_softmax(uint64_t N, uint64_t D, const float *x, float *y, hipStream_t stream);
int zero_launch_softmax_vec4(uint64_t N, uint64_t D, const float *x, float *y, hipStream_t stream);
int zero_launch_gemm(uint64_t M, uint64_t N, uint64_t K, const float *A, const float *B, float *C, hipStream_t stream);
int zero_launch_gemm_wmma(uint64_t M, uint64_t N, uint64_t K, const uint16_t *A, const uint16_t *B, float *C, hipStream_t stream);
int zero_launch_gemm_wgmma_64x128(uint64_t M, uint64_t N, uint64_t K, const uint16_t *A, const uint16_t *B, float *C, hipStream_t stream);
int zero_launch_flash_attn_v2(uint64_t S, float scale, const float *Q, const float *K, const float *V, float *O, hipStream_t stream);
}

#define HIP_OK(call) do { \
    hipError_t _e = (call); \
    if (_e != hipSuccess) { \
        std::fprintf(stderr, "HIP error at %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(_e)); \
        return 1; \
    } \
} while (0)

template <typename Fn>
static int bench_op(const char *name, const char *shape, double flops, double bytes, int warmup, int iters, Fn fn) {
    for (int i = 0; i < warmup; ++i) {
        if (fn() != 0) return 1;
    }
    HIP_OK(hipDeviceSynchronize());

    std::vector<float> ms_list;
    ms_list.reserve(iters);
    hipEvent_t ev_start, ev_stop;
    HIP_OK(hipEventCreate(&ev_start));
    HIP_OK(hipEventCreate(&ev_stop));

    for (int i = 0; i < iters; ++i) {
        HIP_OK(hipEventRecord(ev_start, 0));
        int rc = fn();
        HIP_OK(hipEventRecord(ev_stop, 0));
        HIP_OK(hipEventSynchronize(ev_stop));
        if (rc != 0) return 1;
        float ms = 0.0f;
        HIP_OK(hipEventElapsedTime(&ms, ev_start, ev_stop));
        ms_list.push_back(ms);
    }
    HIP_OK(hipEventDestroy(ev_start));
    HIP_OK(hipEventDestroy(ev_stop));

    std::sort(ms_list.begin(), ms_list.end());
    double med_ms = ms_list[ms_list.size() / 2];
    double p95_ms = ms_list[(ms_list.size() * 95) / 100];
    double sec = med_ms / 1e3;
    std::printf(
        "{\"kernel\":\"%s\",\"shape\":\"%s\",\"median_ms\":%.4f,\"p95_ms\":%.4f,\"gb_s\":%.2f,\"tflops\":%.4f}\n",
        name, shape, med_ms, p95_ms, (bytes / sec) / 1e9, (flops / sec) / 1e12
    );
    return 0;
}

int main() {
    hipDeviceProp_t prop{};
    HIP_OK(hipGetDeviceProperties(&prop, 0));
    std::printf("{\"device\":\"%s\",\"arch\":\"%s\",\"vram_gb\":%.1f}\n",
                prop.name, prop.gcnArchName, (double)prop.totalGlobalMem / 1e9);

    const uint64_t N = 4194304ULL;
    std::vector<float> h_g(N, 0.5f), h_u(N, 1.25f);
    float *d_g = nullptr, *d_u = nullptr, *d_o = nullptr;
    HIP_OK(hipMalloc(&d_g, N * sizeof(float)));
    HIP_OK(hipMalloc(&d_u, N * sizeof(float)));
    HIP_OK(hipMalloc(&d_o, N * sizeof(float)));
    HIP_OK(hipMemcpy(d_g, h_g.data(), N * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_u, h_u.data(), N * sizeof(float), hipMemcpyHostToDevice));
    if (bench_op("swiglu", "N=4194304", (double)N * 5.0, (double)N * 12.0, 10, 50,
                 [&]() { return zero_launch_swiglu(N, d_g, d_u, d_o, 0); }) != 0) return 1;
    hipFree(d_g); hipFree(d_u); hipFree(d_o);

    const uint64_t RN = 4096ULL, RD = 4096ULL;
    std::vector<float> h_x(RN * RD, 0.5f), h_s(RN * RD, 0.25f), h_w(RD, 1.0f);
    float *d_x = nullptr, *d_s = nullptr, *d_w = nullptr, *d_y = nullptr;
    HIP_OK(hipMalloc(&d_x, RN * RD * sizeof(float)));
    HIP_OK(hipMalloc(&d_s, RN * RD * sizeof(float)));
    HIP_OK(hipMalloc(&d_w, RD * sizeof(float)));
    HIP_OK(hipMalloc(&d_y, RN * RD * sizeof(float)));
    HIP_OK(hipMemcpy(d_x, h_x.data(), RN * RD * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_s, h_s.data(), RN * RD * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_w, h_w.data(), RD * sizeof(float), hipMemcpyHostToDevice));
    if (bench_op("add_rms", "N=4096,D=4096", (double)RN * RD * 6.0, (double)(3 * RN * RD + RD) * 4.0, 10, 50,
                 [&]() { return zero_launch_add_rms(RN, RD, 1e-5f, d_x, d_s, d_w, d_y, 0); }) != 0) return 1;
    if (bench_op("softmax", "N=4096,D=4096", (double)RN * RD * 5.0, (double)(2 * RN * RD) * 4.0, 10, 50,
                 [&]() { return zero_launch_softmax(RN, RD, d_x, d_y, 0); }) != 0) return 1;
    hipFree(d_x); hipFree(d_s); hipFree(d_w); hipFree(d_y);

    const uint64_t M = 1024ULL, GN = 1024ULL, K = 1024ULL;
    std::vector<float> h_a(M * K, 0.25f), h_b(K * GN, 0.5f);
    float *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
    HIP_OK(hipMalloc(&d_a, M * K * sizeof(float)));
    HIP_OK(hipMalloc(&d_b, K * GN * sizeof(float)));
    HIP_OK(hipMalloc(&d_c, M * GN * sizeof(float)));
    HIP_OK(hipMemcpy(d_a, h_a.data(), M * K * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_b, h_b.data(), K * GN * sizeof(float), hipMemcpyHostToDevice));
    if (bench_op("gemm", "M=1024,N=1024,K=1024", 2.0 * M * GN * K, (double)(M * K + K * GN + M * GN) * 4.0, 5, 30,
                 [&]() { return zero_launch_gemm(M, GN, K, d_a, d_b, d_c, 0); }) != 0) return 1;
    hipFree(d_a); hipFree(d_b); hipFree(d_c);

    {
        std::vector<uint16_t> h_bg(N, 0x3F00), h_bu(N, 0x3FA0);
        uint16_t *d_bg = nullptr, *d_bu = nullptr, *d_bo = nullptr;
        HIP_OK(hipMalloc(&d_bg, N * sizeof(uint16_t)));
        HIP_OK(hipMalloc(&d_bu, N * sizeof(uint16_t)));
        HIP_OK(hipMalloc(&d_bo, N * sizeof(uint16_t)));
        HIP_OK(hipMemcpy(d_bg, h_bg.data(), N * sizeof(uint16_t), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_bu, h_bu.data(), N * sizeof(uint16_t), hipMemcpyHostToDevice));
        if (bench_op("swiglu_bf16", "N=4194304", (double)N * 5.0, (double)N * 6.0, 10, 50,
                     [&]() { return zero_launch_swiglu_bf16(N, d_bg, d_bu, d_bo, 0); }) != 0) return 1;
        HIP_OK(hipFree(d_bg)); HIP_OK(hipFree(d_bu)); HIP_OK(hipFree(d_bo));
    }

    {
        std::vector<float> h_sx(RN * RD, 0.25f);
        float *d_sx = nullptr, *d_sy = nullptr;
        HIP_OK(hipMalloc(&d_sx, RN * RD * sizeof(float)));
        HIP_OK(hipMalloc(&d_sy, RN * RD * sizeof(float)));
        HIP_OK(hipMemcpy(d_sx, h_sx.data(), RN * RD * sizeof(float), hipMemcpyHostToDevice));
        if (bench_op("softmax_vec4", "N=4096,D=4096", (double)RN * RD * 5.0, (double)(2 * RN * RD) * 4.0, 10, 50,
                     [&]() { return zero_launch_softmax_vec4(RN, RD, d_sx, d_sy, 0); }) != 0) return 1;
        HIP_OK(hipFree(d_sx)); HIP_OK(hipFree(d_sy));
    }

    {
        const uint64_t WM = 2048ULL, WN = 2048ULL, WK = 2048ULL;
        std::vector<uint16_t> h_wa(WM * WK, 0x3E80), h_wb(WK * WN, 0x3F00);
        uint16_t *d_wa = nullptr, *d_wb = nullptr;
        float *d_wc = nullptr;
        HIP_OK(hipMalloc(&d_wa, WM * WK * sizeof(uint16_t)));
        HIP_OK(hipMalloc(&d_wb, WK * WN * sizeof(uint16_t)));
        HIP_OK(hipMalloc(&d_wc, WM * WN * sizeof(float)));
        HIP_OK(hipMemcpy(d_wa, h_wa.data(), WM * WK * sizeof(uint16_t), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_wb, h_wb.data(), WK * WN * sizeof(uint16_t), hipMemcpyHostToDevice));
        if (bench_op("gemm_wmma", "M=2048,N=2048,K=2048", 2.0 * WM * WN * WK, (double)(WM * WK + WK * WN) * 2.0 + (double)(WM * WN) * 4.0, 5, 30,
                     [&]() { return zero_launch_gemm_wmma(WM, WN, WK, d_wa, d_wb, d_wc, 0); }) != 0) return 1;
        HIP_OK(hipFree(d_wa)); HIP_OK(hipFree(d_wb)); HIP_OK(hipFree(d_wc));
    }

    {
        const uint64_t sizes[2] = {2048ULL, 4096ULL};
        for (int s = 0; s < 2; ++s) {
            const uint64_t WM = sizes[s], WN = sizes[s], WK = sizes[s];
            std::vector<uint16_t> h_wa(WM * WK, 0x3E80), h_wb(WK * WN, 0x3F00);
            uint16_t *d_wa = nullptr, *d_wb = nullptr;
            float *d_wc = nullptr;
            HIP_OK(hipMalloc(&d_wa, WM * WK * sizeof(uint16_t)));
            HIP_OK(hipMalloc(&d_wb, WK * WN * sizeof(uint16_t)));
            HIP_OK(hipMalloc(&d_wc, WM * WN * sizeof(float)));
            HIP_OK(hipMemcpy(d_wa, h_wa.data(), WM * WK * sizeof(uint16_t), hipMemcpyHostToDevice));
            HIP_OK(hipMemcpy(d_wb, h_wb.data(), WK * WN * sizeof(uint16_t), hipMemcpyHostToDevice));
            char shape_buf[64];
            std::snprintf(shape_buf, sizeof(shape_buf), "M=%llu,N=%llu,K=%llu",
                          (unsigned long long)WM, (unsigned long long)WN, (unsigned long long)WK);
            if (bench_op("gemm_wgmma_64x128", shape_buf, 2.0 * WM * WN * WK,
                         (double)(WM * WK + WK * WN) * 2.0 + (double)(WM * WN) * 4.0, 5, 30,
                         [&]() { return zero_launch_gemm_wgmma_64x128(WM, WN, WK, d_wa, d_wb, d_wc, 0); }) != 0) return 1;
            HIP_OK(hipFree(d_wa)); HIP_OK(hipFree(d_wb)); HIP_OK(hipFree(d_wc));
        }
    }

    {
        const uint64_t S = 1024ULL, D = 64ULL;
        std::vector<float> h_q(S * D, 0.125f), h_k(S * D, 0.125f), h_v(S * D, 0.5f);
        float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_o = nullptr;
        HIP_OK(hipMalloc(&d_q, S * D * sizeof(float)));
        HIP_OK(hipMalloc(&d_k, S * D * sizeof(float)));
        HIP_OK(hipMalloc(&d_v, S * D * sizeof(float)));
        HIP_OK(hipMalloc(&d_o, S * D * sizeof(float)));
        HIP_OK(hipMemcpy(d_q, h_q.data(), S * D * sizeof(float), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_k, h_k.data(), S * D * sizeof(float), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_v, h_v.data(), S * D * sizeof(float), hipMemcpyHostToDevice));
        if (bench_op("flash_attn_v2", "S=1024,D=64", 2.0 * S * S * D, (double)(4 * S * D) * 4.0, 5, 30,
                     [&]() { return zero_launch_flash_attn_v2(S, 0.125f, d_q, d_k, d_v, d_o, 0); }) != 0) return 1;
        HIP_OK(hipFree(d_q)); HIP_OK(hipFree(d_k)); HIP_OK(hipFree(d_v)); HIP_OK(hipFree(d_o));
    }
    return 0;
}
