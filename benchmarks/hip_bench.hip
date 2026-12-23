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
int zero_launch_add_rms(uint64_t N, uint64_t D, float eps, const float *x, const float *skip, const float *w, float *y, hipStream_t stream);
int zero_launch_softmax(uint64_t N, uint64_t D, const float *x, float *y, hipStream_t stream);
int zero_launch_gemm(uint64_t M, uint64_t N, uint64_t K, const float *A, const float *B, float *C, hipStream_t stream);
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
    return 0;
}
