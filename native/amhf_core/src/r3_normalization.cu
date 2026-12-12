#include <cuda_runtime.h>
#include "r3_normalization.hpp"
#include <ATen/ops/empty.h>
#include <ATen/ops/zeros.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

namespace amhf_r3 {
namespace {
constexpr int threads = 256;
constexpr int tile = 4 * threads;

__device__ Stats combine(Stats v) {
    __shared__ Stats scratch[threads];
    int t = threadIdx.x;
    scratch[t] = v;
    for (int step = threads / 2; step; step /= 2) {
        __syncthreads();
        if (t < step) scratch[t].merge(scratch[t + step]);
    }
    return scratch[t]; // only thread 0 consumes the reduced value
}

__global__ void products(const double* x, const Index* order, const double* lift,
                         const double* weight, int n, unsigned* seen, double* white, Stats* partial) {
    const Index start = Index(blockIdx.y) * n;
    Stats s{};
    for (int offset = threadIdx.x; offset < tile; offset += threads) {
        const int j = blockIdx.x * tile + offset;
        if (j >= n) break;
        const Index k = order[j];
        if (k < 0 || k >= n) {
            s.bad = 1;
            white[start + j] = 0.;
            continue;
        }
        // Check the shared map once. Only integer bit operations are atomic.
        if (!blockIdx.y) {
            unsigned mask = 1u << (k & 31);
            if (atomicOr(seen + 1 + (k >> 5), mask) & mask) atomicOr(seen, 1u);
        }
        white[start + j] = s.observe(x[start + k], lift[j], weight[j]);
    }
    s = combine(s);
    if (!threadIdx.x) partial[Index(blockIdx.y) * gridDim.x + blockIdx.x] = s;
}

__global__ void peaks(const Stats* partial, const unsigned* seen, int tiles, Row* rows) {
    Stats s{};
    for (int i = threadIdx.x; i < tiles; i += threads)
        s.merge(partial[Index(blockIdx.x) * tiles + i]);
    s = combine(s);
    if (!threadIdx.x) {
        s.bad |= seen[0];
        auto& row = rows[blockIdx.x];
        row.stats = s;
        frexp(s.peak, &row.exponent);
    }
}

__device__ double square(double y, int e) {
    const double s = ldexp(y, -e);
    return __dmul_rn(s, s);
}

// Three levels of the corresponding-halves tree per pass. Across a warp
// each load is contiguous. A distinct output buffer prevents grid races.
template<bool first>
__global__ void fold(const double* values, int n, int stride, const Row* rows, double* out) {
    int j = blockIdx.x * threads + threadIdx.x;
    if (j >= stride) return;
    double v[8];
    const int e = first ? rows[blockIdx.y].exponent : 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int k = j + i * stride;
        const double a = k < n ? values[Index(blockIdx.y) * n + k] : 0.;
        v[i] = first ? square(a, e) : a;
    }
    #pragma unroll
    for (int step = 4; step; step /= 2) {
        #pragma unroll
        for (int i = 0; i < step; ++i) v[i] = __dadd_rn(v[i], v[i + step]);
    }
    out[Index(blockIdx.y) * stride + j] = v[0];
}

__global__ void finish(const double* values, int count, int size, int width, int depth,
                       Row* rows, double tolerance, double* amplitude, bool* valid, double* error) {
    __shared__ double v[threads];
    const int i = blockIdx.x, t = threadIdx.x;
    const double y = t < count ? values[Index(i) * count + t] : 0.;
    v[t] = width <= threads ? square(y, rows[i].exponent) : y;
    for (int step = size / 2; step; step /= 2) {
        __syncthreads();
        if (t < step) v[t] = __dadd_rn(v[t], v[t + step]);
    }
    if (!t) rows[i].finish(width, depth, v[0], tolerance, amplitude[i], valid[i], error[i]);
}

__global__ void directions(const double* x, const Index* order, const double* lift, const double* weight,
                           int n, const Row* rows, const bool* valid, double* out) {
    const int i = blockIdx.y, j = blockIdx.x * threads + threadIdx.x;
    if (j >= n) return;
    const Index start = Index(i) * n;
    out[start + j] = valid[i] ? rows[i].direction(x[start + order[j]], lift[j], weight[j]) : NAN;
}
}  // namespace

Result normalize_cuda(const Tensor& x, const Tensor& order, const Tensor& lift,
                      const Tensor& weight, double tolerance) {
    check(x, order, lift, weight, tolerance);
    const c10::cuda::CUDAGuard guard(x.device());
    const auto stream = c10::cuda::getCurrentCUDAStream(x.get_device());
    for (const Tensor* t : {&x, &order, &lift, &weight})
        c10::cuda::CUDACachingAllocator::recordStream(t->storage().data_ptr(), stream);
    const int batch = static_cast<int>(x.size(0)), n = static_cast<int>(x.size(1));
    const auto opts = x.options();
    auto d = at::empty(x.sizes(), opts);
    auto a = at::empty({batch}, opts);
    auto ok = at::empty({batch}, opts.dtype(at::kBool));
    auto error = at::empty({batch}, opts);
    if (!batch) return {d, a, ok, error};

    const int tiles = (n + tile - 1) / tile;
    auto bits = at::zeros({1 + (n + 31) / 32}, opts.dtype(at::kInt));
    auto seen = reinterpret_cast<unsigned*>(bits.data_ptr<int>());
    auto parts = at::empty({batch, tiles, Index(sizeof(Stats))}, opts.dtype(at::kByte));
    auto states = at::empty({batch, Index(sizeof(Row))}, opts.dtype(at::kByte));
    auto partial = reinterpret_cast<Stats*>(parts.data_ptr());
    auto rows = reinterpret_cast<Row*>(states.data_ptr());
    const auto r = x.const_data_ptr<double>();
    const auto p = order.const_data_ptr<Index>();
    const auto l = lift.const_data_ptr<double>();
    const auto w = weight.const_data_ptr<double>();
    // Direction storage temporarily holds y. All reads complete before reuse.
    auto data = d.data_ptr<double>();
    products<<<dim3(tiles, batch), threads, 0, stream.stream()>>>(r, p, l, w, n, seen, data, partial);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    peaks<<<batch, threads, 0, stream.stream()>>>(partial, seen, tiles, rows);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    int depth = 0;
    while ((1 << depth) < n) ++depth;
    int size = 1 << depth, count = n;
    Tensor tmp;
    if (size > threads) tmp = at::empty({batch, size / 8}, opts);
    auto in = data;
    while (size > threads) {
        size /= 8;
        auto out = in == data ? tmp.data_ptr<double>() : data;
        const dim3 grid((size + threads - 1) / threads, batch);
        if (count == n)
            fold<true><<<grid, threads, 0, stream.stream()>>>(in, count, size, rows, out);
        else
            fold<false><<<grid, threads, 0, stream.stream()>>>(in, count, size, rows, out);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        in = out;
        count = size;
    }
    finish<<<batch, threads, 0, stream.stream()>>>(in, count, size, n, depth, rows, tolerance,
        a.data_ptr<double>(), ok.data_ptr<bool>(), error.data_ptr<double>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    directions<<<dim3((n + threads - 1) / threads, batch), threads, 0, stream.stream()>>>(
        r, p, l, w, n, rows, ok.data_ptr<bool>(), data);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {d, a, ok, error};
}
}  // namespace amhf_r3
