#include "core_internal.hpp"
#include "cuda_resources.hpp"

#include <cuda_runtime.h>

namespace amhf {
namespace {

__global__ void abi_probe(double* value, double a, double b, double c) {
    value[0] = __fma_rn(a, b, c);
}

}  // namespace

void cuda_probe(std::int32_t device, std::int32_t& binary_version, double& value) {
    const DeviceScope scope(device);
    CudaResource<cudaStream_t, cudaStreamDestroy> stream;
    CudaResource<void*, cudaFree> memory;
    cuda_check(cudaStreamCreateWithFlags(stream.put(), cudaStreamNonBlocking), "probe stream");
    cuda_check(cudaMalloc(memory.put(), sizeof(double)), "probe buffer");
    cudaFuncAttributes attrs {};
    cuda_check(cudaFuncGetAttributes(&attrs, abi_probe), "probe binary architecture");
    binary_version = attrs.binaryVersion;
    abi_probe<<<1, 1, 0, stream.get()>>>(static_cast<double*>(memory.get()), 2.0, 1.5, 0.25);
    cuda_check(cudaGetLastError(), "launch native FP64 probe");
    cuda_check(cudaMemcpyAsync(&value, memory.get(), sizeof(double), cudaMemcpyDeviceToHost, stream.get()),
        "read native FP64 probe");
    cuda_check(cudaStreamSynchronize(stream.get()), "synchronize native FP64 probe");
}

}  // namespace amhf
