#include "cuda_trial_runner.hpp"

#include <cub/device/device_segmented_scan.cuh>
#include <cuda_runtime.h>
#include <vector>

namespace amhf {
namespace {

struct Affine {
    double a, b;
    std::int32_t active_step;
    bool reset;
};

struct Compose {
    __host__ __device__ Affine operator()(Affine left, Affine right) const {
        if (right.active_step < 0) {
            return left;
        }
        if (left.active_step < 0 || right.reset) {
            return right;
        }
        return {right.a * left.a, right.a * left.b + right.b, right.active_step, left.reset};
    }
};

__global__ void pack_affine(const double* a, const double* b, Affine* packed,
                             std::size_t steps, std::size_t lanes) {
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < steps * lanes;
         i += blockDim.x * gridDim.x) {
        const auto step = i / lanes;
        const auto lane = i % lanes;
        const auto active = a[i] != 1. || b[i] != 0.;
        packed[lane * steps + step] = {a[i], b[i],
            active ? static_cast<std::int32_t>(step) : -1, a[i] == 0.};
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
        if (active < 0) {
            states[i] = initial[lane];
        } else {
            // Read the same prefix at identity steps to preserve state and signed zero exactly.
            const auto update = segment[active];
            states[i] = update.reset ? update.b : update.a * initial[lane] + update.b;
        }
    }
}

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
    const auto scan = [&](void* storage) {
        return cub::DeviceSegmentedScan::InclusiveSegmentedScan(
            storage, scratch_bytes, packed, packed, d_offsets, d_offsets + 1, lanes,
            Compose{}, run.stream());
    };
    cuda_check(scan(nullptr), "query CUB segmented affine scan storage");
    auto* storage = run.allocate<unsigned char>(scratch, scratch_bytes);

    constexpr int threads = 128;
    const auto blocks = static_cast<unsigned>(std::min<std::size_t>(65535, (count + threads - 1) / threads));
    run.begin();
    pack_affine<<<blocks, threads, 0, run.stream()>>>(d_a, d_b, packed, steps, lanes);
    cuda_check(cudaPeekAtLastError(), "pack lane-major affine transforms");
    cuda_check(scan(storage), "compose chronological affine transforms using CUB");
    unpack_prefix<<<blocks, threads, 0, run.stream()>>>(packed, d_initial, d_states, steps, lanes);
    return run.complete(d_states, states, count);
}

}  // namespace amhf
