/* Tbench Zero Real Apple Silicon Metal GPU Benchmark Harness (M1/M2/M3/M4)
 *
 * Build & run on any Apple Silicon Mac:
 *   ./native/zeroc build kernels/swiglu.zero --target metal:apple --out bench_metal
 *   xcrun -sdk macosx metal -std=metal3.1 -c bench_metal/swiglu.metal -o bench_metal/swiglu.air
 *   xcrun -sdk macosx metallib bench_metal/swiglu.air -o bench_metal/swiglu.metallib
 *   clang++ -std=c++17 -O3 -fobjc-arc benchmarks/metal_bench.mm -framework Metal -framework Foundation -o bench_metal/metal_bench
 *   ./bench_metal/metal_bench bench_metal/swiglu.metallib
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

int main(int argc, const char **argv) {
    @autoreleasepool {
        if (argc < 2) {
            std::fprintf(stderr, "Usage: %s <swiglu.metallib>\n", argv[0]);
            return 2;
        }
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            std::fprintf(stderr, "No Apple Metal GPU device detected.\n");
            return 1;
        }
        std::printf("{\"device\":\"%s\",\"recommended_vram_gb\":%.1f}\n",
                    dev.name.UTF8String, (double)dev.recommendedMaxWorkingSetSize / 1e9);

        NSError *err = nil;
        NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]];
        id<MTLLibrary> lib = [dev newLibraryWithURL:url error:&err];
        if (!lib) {
            std::fprintf(stderr, "Failed to load metallib: %s\n", err.localizedDescription.UTF8String);
            return 1;
        }
        id<MTLFunction> fn = [lib newFunctionWithName:@"zero_swiglu_kernel"];
        if (!fn) {
            std::fprintf(stderr, "Kernel function zero_swiglu_kernel not found in metallib.\n");
            return 1;
        }
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) return 1;
        id<MTLCommandQueue> queue = [dev newCommandQueue];

        const uint64_t N = 4194304ULL;
        const size_t bytes = N * sizeof(float);
        id<MTLBuffer> b_gate = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_up = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_out = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        float *pg = (float *)b_gate.contents;
        float *pu = (float *)b_up.contents;
        for (uint64_t i = 0; i < N; ++i) { pg[i] = 0.5f; pu[i] = 1.25f; }

        struct { uint64_t N; } params = {N};
        const NSUInteger block = 256;
        MTLSize grid = MTLSizeMake((N + block - 1) / block, 1, 1);
        MTLSize tg = MTLSizeMake(block, 1, 1);

        std::vector<double> ms_list;
        for (int it = 0; it < 60; ++it) {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBytes:&params length:sizeof(params) atIndex:0];
            [enc setBuffer:b_gate offset:0 atIndex:1];
            [enc setBuffer:b_up offset:0 atIndex:2];
            [enc setBuffer:b_out offset:0 atIndex:3];
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (it >= 10) {
                double gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
                ms_list.push_back(gpu_ms);
            }
        }
        std::sort(ms_list.begin(), ms_list.end());
        double med_ms = ms_list[ms_list.size() / 2];
        double sec = med_ms / 1e3;
        std::printf("{\"kernel\":\"swiglu\",\"shape\":\"N=4194304\",\"median_ms\":%.4f,\"gb_s\":%.2f}\n",
                    med_ms, ((double)N * 12.0 / sec) / 1e9);
    }
    return 0;
}
