/* Drop-in PyTorch C++/CUDA/HIP extension wrapping Zero's verified `add_rms` kernel.
 *
 * NVIDIA CUDA (H100 / B200):
 *   Compile alongside `build/add_rms/add_rms.sm90.cu` (or `.sm100.cu`) via
 *   `torch.utils.cpp_extension.load(...)`.
 *
 * AMD ROCm (MI300X):
 *   Compile alongside `build/add_rms/add_rms.gfx942.hip` using PyTorch ROCm's
 *   `cpp_extension` (defines __HIP_PLATFORM_AMD__).
 */
#include <cstdint>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

extern "C" int zero_launch_add_rms(
    uint64_t N,
    uint64_t D,
    float eps,
    const float *x,
    const float *skip,
    const float *w,
    float *y,
    cudaStream_t stream
);

torch::Tensor zero_add_rms_forward(
    torch::Tensor x,
    torch::Tensor skip,
    torch::Tensor w,
    double eps
) {
    TORCH_CHECK(x.is_cuda() && skip.is_cuda() && w.is_cuda(), "All tensors must be on GPU");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "v0.1 add_rms expects float32 tensors");
    TORCH_CHECK(x.dim() == 2 && skip.sizes() == x.sizes(), "x and skip must be [N, D]");
    TORCH_CHECK(w.dim() == 1 && w.size(0) == x.size(1), "w must be [D]");

    auto x_c = x.contiguous();
    auto skip_c = skip.contiguous();
    auto w_c = w.contiguous();
    auto y = torch::empty_like(x_c);

    const uint64_t N = static_cast<uint64_t>(x_c.size(0));
    const uint64_t D = static_cast<uint64_t>(x_c.size(1));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    int rc = zero_launch_add_rms(
        N,
        D,
        static_cast<float>(eps),
        x_c.data_ptr<float>(),
        skip_c.data_ptr<float>(),
        w_c.data_ptr<float>(),
        y.data_ptr<float>(),
        stream
    );
    TORCH_CHECK(rc == 0, "zero_launch_add_rms rejected launch contract with rc=", rc);
    return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("add_rms", &zero_add_rms_forward, "Verified Tbench Zero fused residual RMSNorm (CUDA/HIP)");
}
