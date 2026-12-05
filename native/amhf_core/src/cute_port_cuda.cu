#include "torch_resident.hpp"

#include <ATen/ops/empty_like.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cute/tensor.hpp>

#include <limits>

namespace amhf {
namespace {

constexpr int ports = 18;
constexpr int block_threads = 128;

__global__ void fixed_port_tile(const double* matrix, const double* displacement,
                                 const double* affine, double* output, int width) {
    using namespace cute;
    const auto patch = static_cast<std::int64_t>(blockIdx.x);
    const auto tile_size = ports * width;
    const auto matrix_layout = make_layout(make_shape(Int<ports>{}, Int<ports>{}),
                                           make_stride(Int<ports>{}, Int<1>{}));
    const auto column_layout = make_layout(make_shape(Int<ports>{}, width),
                                           make_stride(width, Int<1>{}));
    extern __shared__ double shared[];
    auto local_matrix = make_tensor(make_smem_ptr(shared), matrix_layout);
    auto local_displacement = make_tensor(make_smem_ptr(shared + ports * ports), column_layout);
    const auto global_matrix = make_tensor(make_gmem_ptr(matrix + patch * ports * ports), matrix_layout);
    const auto global_displacement = make_tensor(make_gmem_ptr(displacement + patch * tile_size), column_layout);
    const auto global_affine = make_tensor(make_gmem_ptr(affine + patch * tile_size), column_layout);
    auto global_output = make_tensor(make_gmem_ptr(output + patch * tile_size), column_layout);
    for (int i = threadIdx.x; i < ports * ports; i += blockDim.x) {
        local_matrix(i / ports, i % ports) = global_matrix(i / ports, i % ports);
    }
    for (int i = threadIdx.x; i < tile_size; i += blockDim.x) {
        local_displacement(i / width, i % width) = global_displacement(i / width, i % width);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < tile_size; i += blockDim.x) {
        const auto row = i / width;
        const auto column = i % width;
        double total = 0.;
#pragma unroll
        for (int k = 0; k < ports; ++k) {
            total += local_matrix(row, k) * local_displacement(k, column);
        }
        global_output(row, column) = total + global_affine(row, column);
    }
}

}  // namespace

at::Tensor cute_port_cuda(const at::Tensor& matrix, const at::Tensor& displacement, const at::Tensor& affine) {
    for (const auto& t : {matrix, displacement, affine}) {
        resident_fp64(t, displacement);
        TORCH_CHECK(t.dim() == 3 && !t.requires_grad(),
                    "AMHF CuTe port trial needs detached FP64 batches");
    }
    const auto batches = displacement.size(0);
    const auto width = displacement.size(2);
    TORCH_CHECK(batches <= std::numeric_limits<std::int32_t>::max() && width > 0 && width <= 32
                && displacement.size(1) == ports && displacement.sizes() == affine.sizes()
                && matrix.sizes() == at::IntArrayRef({batches, ports, ports}),
                "AMHF CuTe port trial requires 18 coordinates and 1 to 32 RHS");
    const c10::cuda::CUDAGuard guard(matrix.device());
    auto output = at::empty_like(displacement);
    if (batches != 0) {
        record_resident_inputs(matrix.device(), {matrix, displacement, affine});
        const auto stream = c10::cuda::getCurrentCUDAStream(matrix.get_device()).stream();
        const auto bytes = (ports * ports + ports * width) * sizeof(double);
        fixed_port_tile<<<static_cast<unsigned>(batches), block_threads, bytes, stream>>>(
            matrix.const_data_ptr<double>(), displacement.const_data_ptr<double>(), affine.const_data_ptr<double>(),
            output.mutable_data_ptr<double>(), static_cast<int>(width));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return output;
}

}  // namespace amhf
