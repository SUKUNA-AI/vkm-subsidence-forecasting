#include "torch_resident.hpp"
#include "trial_primitives.hpp"

#include <ATen/Dispatch.h>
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
constexpr std::int64_t owner_columns = 32;
constexpr std::int64_t owner_rows = threads / owner_columns;

unsigned blocks_for(std::int64_t count) {
    return static_cast<unsigned>(std::min<std::int64_t>(65535, (count + threads - 1) / threads));
}

struct Strides {
    std::int64_t batch;
    std::int64_t row;
    std::int64_t column = 0;
};

Strides strides(const at::Tensor& tensor) {
    return {tensor.stride(0), tensor.stride(1), tensor.dim() == 3 ? tensor.stride(2) : 0};
}

template <typename Scalar>
__global__ void owner_mean_kernel(
        const Scalar* values, const bool* active, const std::int32_t* offsets, const std::int32_t* order,
        float* output, std::int32_t* counts, Strides vs, Strides ms, std::int64_t rows, std::int64_t width,
        std::int64_t groups, std::int64_t channel_tiles, std::int64_t tasks) {
    __shared__ float partial_sums[owner_rows][owner_columns];
    __shared__ std::int32_t partial_counts[owner_rows];
    const auto lane = threadIdx.x % owner_columns;
    const auto stripe = threadIdx.x / owner_columns;
    for (std::int64_t job = blockIdx.x; job < tasks; job += gridDim.x) {
        const auto tile = job % channel_tiles;
        const auto key = job / channel_tiles;
        const auto group = key % groups;
        const auto batch = key / groups;
        const auto column = tile * owner_columns + lane;
        const std::int64_t begin = offsets[group];
        const std::int64_t end = offsets[group + 1];
        float sum = 0.f;
        std::int32_t count = 0;
        if (begin < 0 || end < begin || end > rows) {
            sum = nanf("");
        } else {
            for (auto k = begin + stripe; k < end; k += owner_rows) {
                const auto row = order ? static_cast<std::int64_t>(order[k]) : k;
                if (row < 0 || row >= rows) {
                    sum = nanf("");
                } else if (active[batch * ms.batch + row * ms.row]) {
                    if (column < width) {
                        sum += static_cast<float>(values[batch * vs.batch + row * vs.row + column * vs.column]);
                    }
                    ++count;
                }
            }
        }
        partial_sums[stripe][lane] = sum;
        if (lane == 0) {
            partial_counts[stripe] = count;
        }
        __syncthreads();
        if (stripe == 0) {
            std::int32_t total = 0;
            float aggregate = 0.f;
            for (auto i = 0; i < owner_rows; ++i) {
                total += partial_counts[i];
                aggregate += partial_sums[i][lane];
            }
            if (column < width) {
                output[key * width + column] = total > 0 ? aggregate / static_cast<float>(total) : aggregate;
            }
            if (tile == 0 && lane == 0) {
                counts[key] = total;
            }
        }
        __syncthreads();
    }
}

template <typename Scalar>
__global__ void owner_mean_backward_kernel(
        const float* gradient, const bool* active, const std::int32_t* owners, const std::int32_t* counts,
        Scalar* answer, Strides gs, Strides ms, std::int64_t rows, std::int64_t width, std::int64_t groups,
        std::int64_t elements) {
    for (std::int64_t k = blockIdx.x * blockDim.x + threadIdx.x; k < elements; k += blockDim.x * gridDim.x) {
        const auto key = k / width;
        const auto batch = key / rows;
        const auto row = key % rows;
        const auto group = owners[row];
        const auto count = active[batch * ms.batch + row * ms.row] && group >= 0 && group < groups
                           ? counts[batch * groups + group] : 0;
        const auto value = count > 0 ? gradient[batch * gs.batch + group * gs.row + (k % width) * gs.column]
                                       / static_cast<float>(count) : 0.f;
        answer[k] = static_cast<Scalar>(value);
    }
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

std::tuple<at::Tensor, at::Tensor> owner_mean_cuda(
        const at::Tensor& values, const at::Tensor& active, const at::Tensor& offsets, const at::Tensor& order,
        const at::Tensor& owners) {
    check_owner_mean(values, active, offsets, order, owners);
    const c10::cuda::CUDAGuard guard(values.device());
    const auto groups = offsets.numel() - 1;
    const auto width = values.size(2);
    const auto channel_tiles = (width + owner_columns - 1) / owner_columns;
    const auto tasks = values.size(0) * groups * channel_tiles;
    auto output = at::empty({values.size(0), groups, width}, values.options().dtype(at::kFloat));
    auto counts = at::empty({values.size(0), groups}, offsets.options());
    if (tasks != 0) {
        record_resident_inputs(values.device(), {values, active, offsets, order});
        const auto stream = c10::cuda::getCurrentCUDAStream(values.get_device()).stream();
        AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, values.scalar_type(), "amhf_owner_mean_cuda", [&] {
            owner_mean_kernel<scalar_t><<<static_cast<unsigned>(std::min<std::int64_t>(65535, tasks)), threads, 0, stream>>>(
                values.const_data_ptr<scalar_t>(), active.const_data_ptr<bool>(), offsets.const_data_ptr<std::int32_t>(),
                order.numel() == 0 ? nullptr : order.const_data_ptr<std::int32_t>(),
                output.mutable_data_ptr<float>(), counts.mutable_data_ptr<std::int32_t>(),
                strides(values), strides(active), values.size(1), width, groups, channel_tiles, tasks);
        });
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {output, counts};
}

at::Tensor owner_mean_backward_cuda(const at::Tensor& gradient, const at::Tensor& active,
                                    const at::Tensor& owners, const at::Tensor& counts, at::ScalarType dtype) {
    check_owner_backward(gradient, active, owners, counts, dtype);
    const c10::cuda::CUDAGuard guard(gradient.device());
    auto answer = at::empty({active.size(0), active.size(1), gradient.size(2)}, gradient.options().dtype(dtype));
    if (answer.numel() != 0) {
        record_resident_inputs(gradient.device(), {gradient, active, owners, counts});
        const auto stream = c10::cuda::getCurrentCUDAStream(gradient.get_device()).stream();
        AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, dtype, "amhf_owner_mean_backward_cuda", [&] {
            owner_mean_backward_kernel<scalar_t><<<blocks_for(answer.numel()), threads, 0, stream>>>(
                gradient.const_data_ptr<float>(), active.const_data_ptr<bool>(), owners.const_data_ptr<std::int32_t>(),
                counts.const_data_ptr<std::int32_t>(), answer.mutable_data_ptr<scalar_t>(), strides(gradient),
                strides(active), active.size(1), gradient.size(2), gradient.size(1), answer.numel());
        });
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return answer;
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
