#include "cuda_trial_runner.hpp"

#include <cub/device/device_segmented_scan.cuh>
#include <cuda_runtime.h>
#include <cmath>
#include <vector>

#ifdef AMHF_NATIVE_HAS_TORCH
#include "torch_resident.hpp"

#include <ATen/ops/all.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>
#include <ATen/ops/isfinite.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#endif

namespace amhf {
namespace {

// Normalize the FP64 significand and keep the range of grouped products
// separate from that of states returned through the FP64 host ABI.
struct Scaled {
    double fraction;
    std::int64_t exponent;
};

__host__ __device__ Scaled normalized(double value, std::int64_t exponent = 0) {
    int shift = 0;
    const auto fraction = frexp(value, &shift);
    return {fraction, fraction == 0. ? 0 : exponent + shift};
}

__host__ __device__ Scaled multiply(Scaled left, Scaled right) {
    return normalized(left.fraction * right.fraction, left.exponent + right.exponent);
}

__host__ __device__ Scaled add(Scaled left, Scaled right) {
    if (left.fraction == 0.) {
        return right.fraction == 0. ? normalized(left.fraction + right.fraction) : right;
    }
    if (right.fraction == 0.) {
        return left;
    }
    if (left.exponent < right.exponent) {
        const auto smaller = left;
        left = right;
        right = smaller;
    }
    const auto gap = left.exponent - right.exponent;
    // The aligned term cannot change the rounded FP64 significand at a larger gap.
    if (gap > 54) {
        return left;
    }
    const auto aligned = ldexp(right.fraction, -static_cast<int>(gap));
    return normalized(left.fraction + aligned, left.exponent);
}

__host__ __device__ bool cancellation_of_out_of_range_terms(Scaled left, Scaled right) {
    return left.fraction * right.fraction < 0. && (left.exponent > 1024 || right.exponent > 1024);
}

__device__ double checked_state(Scaled value) {
    if (value.fraction == 0.) {
        return value.fraction;
    }
    if (value.exponent < -1021 || value.exponent > 1024) {
        // Detected on readback. Do not recover a later amplified state from a
        // prefix whose normal FP64 representation was already lost.
        return nan("");
    }
    return ldexp(value.fraction, static_cast<int>(value.exponent));
}

struct Affine {
    Scaled a, b;
    std::int32_t active_step;
    bool reset;
    bool unsafe_offset;
};

struct Compose {
    __host__ __device__ Affine operator()(Affine left, Affine right) const {
        if (right.active_step < 0) {
            return left;
        }
        if (left.active_step < 0 || right.reset) {
            return right;
        }
        const auto carried = multiply(right.a, left.b);
        const auto unsafe = left.unsafe_offset || right.unsafe_offset
            || cancellation_of_out_of_range_terms(carried, right.b);
        return {multiply(right.a, left.a), add(carried, right.b),
                right.active_step, left.reset, unsafe};
    }
};

__global__ void pack_affine(const double* a, const double* b, Affine* packed,
                             std::size_t steps, std::size_t lanes) {
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < steps * lanes;
         i += blockDim.x * gridDim.x) {
        const auto step = i / lanes;
        const auto lane = i % lanes;
        const auto active = a[i] != 1. || b[i] != 0.;
        const bool invalid = !isfinite(a[i]) || !isfinite(b[i]);
        packed[lane * steps + step] = invalid
            ? Affine{{0., 0}, {0., 0}, static_cast<std::int32_t>(step), false, true}
            : Affine{normalized(a[i]), normalized(b[i]),
                     active ? static_cast<std::int32_t>(step) : -1, a[i] == 0., false};
    }
}

__global__ void unpack_prefix(const Affine* prefix, const double* initial, double* states,
                               std::size_t steps, std::size_t lanes) {
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < steps * lanes;
         i += blockDim.x * gridDim.x) {
        const auto step = i / lanes;
        const auto lane = i % lanes;
        const auto* segment = prefix + lane * steps;
        const auto active = segment[step].active_step;
        if (!isfinite(initial[lane])) {
            states[i] = nan("");
        } else if (active < 0) {
            states[i] = initial[lane];
        } else {
            // Read the same prefix at identity steps to preserve state and signed zero exactly.
            const auto update = segment[active];
            const auto term = update.reset ? Scaled{0., 0} : multiply(update.a, normalized(initial[lane]));
            if (update.unsafe_offset || cancellation_of_out_of_range_terms(term, update.b)) {
                states[i] = nan("");
            } else {
                states[i] = checked_state(update.reset ? update.b : add(term, update.b));
            }
        }
    }
}

cudaError_t scan_affine(void* storage, std::size_t& bytes, Affine* packed, const std::int64_t* offsets,
                        std::size_t lanes, cudaStream_t stream) {
    return cub::DeviceSegmentedScan::InclusiveSegmentedScan(
        storage, bytes, packed, packed, offsets, offsets + 1, lanes, Compose{}, stream);
}

constexpr int scan_threads = 128;

unsigned scan_blocks(std::size_t items) {
    return static_cast<unsigned>(std::min<std::size_t>(65535, (items + scan_threads - 1) / scan_threads));
}

void launch_affine(const double* a, const double* b, const double* initial, double* states,
                   Affine* packed, const std::int64_t* offsets, void* scratch, std::size_t bytes,
                   std::size_t steps, std::size_t lanes, cudaStream_t stream) {
    const auto blocks = scan_blocks(steps * lanes);
    pack_affine<<<blocks, scan_threads, 0, stream>>>(a, b, packed, steps, lanes);
    cuda_check(cudaPeekAtLastError(), "pack lane-major affine transforms");
    cuda_check(scan_affine(scratch, bytes, packed, offsets, lanes, stream),
               "compose chronological affine transforms using CUB");
    unpack_prefix<<<blocks, scan_threads, 0, stream>>>(packed, initial, states, steps, lanes);
    cuda_check(cudaPeekAtLastError(), "unpack chronological affine states");
}

#ifdef AMHF_NATIVE_HAS_TORCH
__global__ void affine_offsets(std::int64_t* offsets, std::int64_t lanes, std::int64_t steps) {
    for (std::int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i <= lanes; i += blockDim.x * gridDim.x) {
        offsets[i] = i * steps;
    }
}
#endif

}  // namespace

double cuda_affine_prefix(const double* a, const double* b, const double* initial, double* states,
                          std::size_t steps, std::size_t lanes, const TrialDevice& device) {
    TrialRun run(device);
    Allocation a_buffer, b_buffer, initial_buffer, state_buffer, packed_buffer, offset_buffer, scratch;
    const auto count = steps * lanes;
    auto* packed = run.allocate<Affine>(packed_buffer, count);
    const auto* d_a = run.upload(a_buffer, a, count);
    const auto* d_b = run.upload(b_buffer, b, count);
    const auto* d_initial = run.upload(initial_buffer, initial, lanes);
    auto* d_states = run.allocate<double>(state_buffer, count);

    std::vector<std::int64_t> offsets(lanes + 1);
    for (std::size_t lane = 0; lane <= lanes; ++lane) {
        offsets[lane] = static_cast<std::int64_t>(lane * steps);
    }
    const auto* d_offsets = run.upload(offset_buffer, offsets.data(), offsets.size());
    std::size_t scratch_bytes = 0;
    cuda_check(scan_affine(nullptr, scratch_bytes, packed, d_offsets, lanes, run.stream()),
               "query CUB segmented affine scan storage");
    auto* storage = run.allocate<unsigned char>(scratch, scratch_bytes);

    run.begin();
    launch_affine(d_a, d_b, d_initial, d_states, packed, d_offsets, storage,
                  scratch_bytes, steps, lanes, run.stream());
    return run.complete(d_states, states, count);
}

#ifdef AMHF_NATIVE_HAS_TORCH
std::tuple<at::Tensor, at::Tensor> affine_resident_cuda(
        const at::Tensor& a, const at::Tensor& b, const at::Tensor& initial) {
    check_affine(a, b, initial);
    const c10::cuda::CUDAGuard guard(a.device());
    const auto steps = a.size(0);
    const auto lanes = a.size(1);
    const auto stream = c10::cuda::getCurrentCUDAStream(a.get_device()).stream();
    TORCH_CHECK(a.numel() <= std::numeric_limits<std::int64_t>::max() / sizeof(Affine),
                "AMHF affine temporary storage length overflow");
    const auto byte_options = a.options().dtype(at::kByte);
    const auto packed_bytes = static_cast<std::int64_t>(a.numel() * sizeof(Affine));
    auto packed_tensor = at::empty({packed_bytes}, byte_options);
    auto* packed = reinterpret_cast<Affine*>(packed_tensor.mutable_data_ptr<std::uint8_t>());
    auto offset_tensor = at::empty({lanes + 1}, a.options().dtype(at::kLong));
    auto* offsets = offset_tensor.mutable_data_ptr<std::int64_t>();
    std::size_t scratch_bytes = 0;
    cuda_check(scan_affine(nullptr, scratch_bytes, packed, offsets, lanes, stream),
               "query resident CUB segmented affine storage");
    TORCH_CHECK(scratch_bytes <= static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()),
                "AMHF affine scan CUB storage length overflow");
    auto scratch = at::empty({static_cast<std::int64_t>(std::max<std::size_t>(1, scratch_bytes))}, byte_options);
    auto result = at::empty_like(a);
    record_resident_inputs(a.device(), {a, b, initial});
    affine_offsets<<<scan_blocks(lanes + 1), scan_threads, 0, stream>>>(offsets, lanes, steps);
    cuda_check(cudaPeekAtLastError(), "build resident affine segment offsets");
    launch_affine(a.const_data_ptr<double>(), b.const_data_ptr<double>(), initial.const_data_ptr<double>(),
                  result.mutable_data_ptr<double>(), packed, offsets, scratch.mutable_data_ptr<std::uint8_t>(),
                  scratch_bytes, steps, lanes, stream);
    return {result, at::all(at::isfinite(result))};
}
#endif

}  // namespace amhf
