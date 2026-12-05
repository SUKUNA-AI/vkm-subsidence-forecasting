#include "torch_resident.hpp"
#include "trial_primitives.hpp"

#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <cmath>

namespace amhf {
namespace {

constexpr std::int64_t threads = 128;

unsigned blocks_for(std::int64_t count) {
    return static_cast<unsigned>(std::min<std::int64_t>(65535, (count + threads - 1) / threads));
}

__global__ void resident_work_kernel(WorkInput input, double* ledger, std::size_t batches) {
    for (std::size_t k = blockIdx.x * blockDim.x + threadIdx.x; k < batches; k += blockDim.x * gridDim.x) {
        if (valid_resident_work(input, k)) {
            maxwell_work_one(input, k, ledger);
        } else {
            for (auto term = 0; term < 3; ++term) {
                ledger[3 * k + term] = nan("");
            }
        }
    }
}

__global__ void resident_be_kernel(const double* q, const double* u, const double* h, double* out,
                                    std::int64_t count, std::int64_t width, std::int64_t batch_stride) {
    for (std::int64_t k = blockIdx.x * blockDim.x + threadIdx.x; k < count; k += blockDim.x * gridDim.x) {
        const auto ratio = h[k / width];
        const auto strain = u[(k / batch_stride) * width + k % width];
        out[k] = isfinite(ratio) && ratio >= 0. && isfinite(q[k]) && isfinite(strain)
                 ? maxwell_be(q[k], strain, ratio) : nan("");
    }
}

}  // namespace

void record_resident_inputs(const c10::Device& device, std::initializer_list<at::Tensor> inputs) {
    const auto stream = c10::cuda::getCurrentCUDAStream(device.index());
    for (const auto& input : inputs) {
        c10::cuda::CUDACachingAllocator::recordStream(input.storage().data_ptr(), stream);
    }
}

at::Tensor work_resident_cuda(const at::Tensor& elastic, const at::Tensor& stiffness, const at::Tensor& u0,
                              const at::Tensor& u1, const at::Tensor& q0, const at::Tensor& q1,
                              const at::Tensor& ratios) {
    check_work(elastic, stiffness, u0, u1, q0, q1, ratios);
    const c10::cuda::CUDAGuard guard(q0.device());
    auto ledger = at::empty({q0.size(0), 3}, q0.options());
    if (q0.size(0) != 0) {
        const WorkInput input{elastic.const_data_ptr<double>(), stiffness.const_data_ptr<double>(),
            u0.const_data_ptr<double>(), u1.const_data_ptr<double>(), q0.const_data_ptr<double>(),
            q1.const_data_ptr<double>(), ratios.const_data_ptr<double>(),
            static_cast<std::size_t>(q0.size(1)), static_cast<std::size_t>(q0.size(2))};
        record_resident_inputs(q0.device(), {elastic, stiffness, u0, u1, q0, q1, ratios});
        const auto stream = c10::cuda::getCurrentCUDAStream(q0.get_device()).stream();
        resident_work_kernel<<<blocks_for(q0.size(0)), threads, 0, stream>>>(
            input, ledger.mutable_data_ptr<double>(), q0.size(0));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return ledger;
}

at::Tensor be_resident_cuda(const at::Tensor& old, const at::Tensor& drive, const at::Tensor& ratios) {
    check_be(old, drive, ratios);
    const c10::cuda::CUDAGuard guard(old.device());
    auto result = at::empty_like(old);
    const auto count = old.numel();
    if (count) {
        record_resident_inputs(old.device(), {old, drive, ratios});
        const auto stream = c10::cuda::getCurrentCUDAStream(old.get_device()).stream();
        resident_be_kernel<<<blocks_for(count), threads, 0, stream>>>(old.const_data_ptr<double>(),
            drive.const_data_ptr<double>(), ratios.const_data_ptr<double>(),
            result.mutable_data_ptr<double>(), count, old.size(2), old.size(1) * old.size(2));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return result;
}

}  // namespace amhf
