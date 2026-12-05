#pragma once

#include "trial_cuda.hpp"
#include "cuda_resources.hpp"
#include "core_internal.hpp"

#include <algorithm>
#include <limits>

namespace amhf {
using Stream = CudaResource<cudaStream_t, cudaStreamDestroy>;
using Event = CudaResource<cudaEvent_t, cudaEventDestroy>;
using Allocation = CudaResource<void*, cudaFree>;

class TrialRun {
public:
    explicit TrialRun(const TrialDevice& policy) : policy_(policy), device_(policy.ordinal) {
        cuda_check(cudaStreamCreateWithFlags(stream_.put(), cudaStreamNonBlocking), "create trial stream");
        cuda_check(cudaEventCreate(begin_.put()), "create trial start event");
        cuda_check(cudaEventCreate(end_.put()), "create trial end event");
    }

    cudaStream_t stream() const noexcept { return stream_.get(); }

    template<class T>
    T* upload(Allocation& allocation, const T* source, std::size_t count) {
        auto* buffer = allocate<T>(allocation, count);
        if (count) {
            cuda_check(cudaMemcpyAsync(buffer, source, count * sizeof(T), cudaMemcpyHostToDevice, stream()),
                "copy immutable trial input");
        }
        return buffer;
    }

    template<class T>
    T* allocate(Allocation& allocation, std::size_t count) {
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            throw Unavailable("trial allocation byte count overflows");
        }
        const auto bytes = std::max(count, std::size_t{1}) * sizeof(T);
        std::size_t free = 0, total = 0;
        cuda_check(cudaMemGetInfo(&free, &total), "read trial memory headroom");
        if (free < policy_.reserve || bytes > free - policy_.reserve ||
            used_ > policy_.allocation_limit || bytes > policy_.allocation_limit - used_) {
            throw Unavailable("trial exceeds live CUDA reserve or allocation limit");
        }
        cuda_check(cudaMalloc(allocation.put(), bytes), "allocate trial buffer");
        used_ += bytes;
        return static_cast<T*>(allocation.get());
    }

    void begin() {
        cuda_check(cudaEventRecord(begin_.get(), stream()), "record trial start");
    }

    double complete(const double* device_result, double* host_result, std::size_t count) {
        cuda_check(cudaGetLastError(), "submit trial operation");
        cuda_check(cudaEventRecord(end_.get(), stream()), "record trial end");
        cuda_check(cudaMemcpyAsync(host_result, device_result, count * sizeof(double),
            cudaMemcpyDeviceToHost, stream()), "copy detached trial output");
        cuda_check(cudaStreamSynchronize(stream()), "complete trial stream");
        float elapsed = 0.;
        cuda_check(cudaEventElapsedTime(&elapsed, begin_.get(), end_.get()), "measure trial operation");
        return elapsed;
    }

private:
    TrialDevice policy_;
    DeviceScope device_;
    Stream stream_;
    Event begin_, end_;
    std::uint64_t used_{};
};

}  // namespace amhf
