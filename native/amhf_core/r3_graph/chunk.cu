#include <cuda_runtime.h>
#include "chunk.hpp"
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

namespace r3_graph {
template<bool large, class T>
__global__ void apply(Chunk<T> chunk, Index count) {
    for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += Index(gridDim.x) * blockDim.x)
        chunk.template run<large>(i);
}

void cuda_chunk(Tensor out, const Tensor& rhs, const Tensor& rows,
                const Tensor& columns, const Tensor& weights) {
    check(out, rhs, rows, columns, weights);
    const c10::cuda::CUDAGuard guard(rhs.device());
    const auto stream = c10::cuda::getCurrentCUDAStream(rhs.get_device());
    for (const Tensor* t : {&rhs, &rows, &columns, &weights})
        c10::cuda::CUDACachingAllocator::recordStream(t->storage().data_ptr(), stream);
    const Index count = rows.numel() * rhs.size(1);
    constexpr int threads = 128;
    const unsigned blocks = static_cast<unsigned>(std::min<Index>(65535, (count - 1) / threads + 1));
    auto launch = [&](auto chunk) {
        if (chunk.degree > 16) apply<true><<<blocks, threads, 0, stream.stream()>>>(chunk, count);
        else apply<false><<<blocks, threads, 0, stream.stream()>>>(chunk, count);
    };
    if (rhs.scalar_type() == at::kDouble) launch(arguments<double>(out, rhs, rows, columns, weights));
    else launch(arguments<float>(out, rhs, rows, columns, weights));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace r3_graph
