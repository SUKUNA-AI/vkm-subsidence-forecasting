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
constexpr std::int64_t residual_tile = 8 * threads;

unsigned blocks_for(std::int64_t count) {
    return static_cast<unsigned>(std::min<std::int64_t>(65535, (count + threads - 1) / threads));
}

struct ScaledNorm {
    double peak;
    double square;
    double minimum;
    int invalid;
};

__device__ ScaledNorm merge_norm(ScaledNorm left, ScaledNorm right) {
    if (left.peak < right.peak) {
        const auto swap = left;
        left = right;
        right = swap;
    }
    if (right.peak > 0.) {
        const auto ratio = right.peak / left.peak;
        left.square += right.square * (ratio * ratio);
    }
    left.minimum = fmin(left.minimum, right.minimum);
    left.invalid |= right.invalid;
    return left;
}

__device__ ScaledNorm empty_norm() {
    return {0., 0., INFINITY, 0};
}

__device__ ScaledNorm warp_norm(ScaledNorm value) {
    constexpr unsigned full_warp = 0xffffffff;
    for (auto delta = 16; delta > 0; delta >>= 1) {
        const ScaledNorm other{
            __shfl_down_sync(full_warp, value.peak, delta),
            __shfl_down_sync(full_warp, value.square, delta),
            __shfl_down_sync(full_warp, value.minimum, delta),
            __shfl_down_sync(full_warp, value.invalid, delta),
        };
        value = merge_norm(value, other);
    }
    return value;
}

__device__ ScaledNorm block_norm(ScaledNorm value) {
    constexpr auto warps = threads / 32;
    __shared__ ScaledNorm scratch[warps];
    value = warp_norm(value);
    const auto lane = threadIdx.x % 32;
    if (lane == 0) {
        scratch[threadIdx.x / 32] = value;
    }
    __syncthreads();
    value = threadIdx.x < warps ? scratch[threadIdx.x] : empty_norm();
    if (threadIdx.x < 32) {
        value = warp_norm(value);
    }
    // Blocks can process multiple logical tiles. All scratch reads must finish first.
    __syncthreads();
    return value;
}

__global__ void whiten_residual(const double* rhs, const std::int64_t* order,
                                const double* lift, const double* inverse_root,
                                double* stage, ScaledNorm* partials,
                                std::int64_t count, std::int64_t columns,
                                std::int64_t width, std::int64_t tiles) {
    for (std::int64_t block = blockIdx.x; block < count; block += gridDim.x) {
        const auto row = block / tiles;
        const auto tile_start = (block % tiles) * residual_tile;
        auto stats = empty_norm();
        for (auto j = tile_start + threadIdx.x; j < min(width, tile_start + residual_tile); j += blockDim.x) {
            double whitened = 0.;
            const auto mapped = order[j];
            if (mapped >= 0 && mapped < columns && isfinite(lift[j]) && lift[j] != 0.
                    && isfinite(inverse_root[j]) && inverse_root[j] > 0.) {
                const double source = rhs[row * columns + mapped];
                const double covector = source * lift[j];
                whitened = covector * inverse_root[j];
                if (!isfinite(whitened) || (source != 0. && covector == 0.)
                        || (covector != 0. && whitened == 0.)) {
                    stats.invalid = 1;
                    whitened = 0.;
                }
            } else {
                stats.invalid = 1;
            }
            const double value = fabs(whitened);
            if (value > 0.) {
                stats = merge_norm(stats, {value, 1., value, 0});
            }
            stage[row * width + j] = whitened;
        }
        stats = block_norm(stats);
        if (threadIdx.x == 0) {
            partials[block] = stats;
        }
    }
}

__global__ void finish_norm(const ScaledNorm* partials, double* peak, double* norm, double* amplitude,
                            bool* valid, std::int64_t rows, std::int64_t tiles) {
    for (std::int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        auto stats = empty_norm();
        for (std::int64_t j = threadIdx.x; j < tiles; j += blockDim.x) {
            stats = merge_norm(stats, partials[row * tiles + j]);
        }
        stats = block_norm(stats);
        if (threadIdx.x == 0) {
            const auto scaled_norm = sqrt(stats.square);
            const auto magnitude = stats.peak * scaled_norm;
            const bool good = !stats.invalid && isfinite(magnitude)
                && (stats.peak == 0. || (stats.minimum / stats.peak) / scaled_norm != 0.);
            peak[row] = stats.peak;
            norm[row] = scaled_norm;
            amplitude[row] = good ? magnitude : nan("");
            valid[row] = good;
        }
    }
}

__global__ void normalize_in_place(double* stage, const double* peak, const double* norm, const bool* valid,
                                    std::int64_t count, std::int64_t width) {
    for (std::int64_t k = blockIdx.x * blockDim.x + threadIdx.x; k < count; k += blockDim.x * gridDim.x) {
        const auto row = k / width;
        if (!valid[row]) {
            stage[k] = nan("");
        } else if (peak[row] > 0.) {
            stage[k] = (stage[k] / peak[row]) / norm[row];
        }
    }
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

std::tuple<at::Tensor, at::Tensor, at::Tensor> prepare_residual_cuda(
        const at::Tensor& residual, const at::Tensor& order,
        const at::Tensor& lift, const at::Tensor& inverse_root) {
    check_residual(residual, order, lift, inverse_root);
    const c10::cuda::CUDAGuard guard(residual.device());
    const auto rows = residual.size(0);
    const auto width = order.numel();
    auto direction = at::empty({rows, width}, residual.options());
    auto amplitude = at::empty({rows}, residual.options());
    auto valid = at::empty({rows}, residual.options().dtype(at::kBool));
    if (rows != 0) {
        const auto tiles = (width + residual_tile - 1) / residual_tile;
        const auto blocks = rows * tiles;
        auto partials = at::empty({blocks, static_cast<std::int64_t>(sizeof(ScaledNorm))},
                                  residual.options().dtype(at::kByte));
        auto peak = at::empty_like(amplitude);
        auto norm = at::empty_like(amplitude);
        auto* summary = reinterpret_cast<ScaledNorm*>(partials.mutable_data_ptr<std::uint8_t>());
        auto* output = direction.mutable_data_ptr<double>();
        record_resident_inputs(residual.device(), {residual, order, lift, inverse_root});
        const auto stream = c10::cuda::getCurrentCUDAStream(residual.get_device()).stream();
        whiten_residual<<<static_cast<unsigned>(std::min<std::int64_t>(65535, blocks)), threads, 0, stream>>>(
            residual.const_data_ptr<double>(), order.const_data_ptr<std::int64_t>(), lift.const_data_ptr<double>(),
            inverse_root.const_data_ptr<double>(), output, summary, blocks, residual.size(1), width, tiles);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        finish_norm<<<static_cast<unsigned>(std::min<std::int64_t>(65535, rows)), threads, 0, stream>>>(
            summary, peak.mutable_data_ptr<double>(), norm.mutable_data_ptr<double>(), amplitude.mutable_data_ptr<double>(),
            valid.mutable_data_ptr<bool>(), rows, tiles);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        normalize_in_place<<<blocks_for(direction.numel()), threads, 0, stream>>>(
            output, peak.const_data_ptr<double>(), norm.const_data_ptr<double>(), valid.const_data_ptr<bool>(),
            direction.numel(), width);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {direction, amplitude, valid};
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
