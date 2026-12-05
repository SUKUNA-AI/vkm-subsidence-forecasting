#pragma once

#include <cuda_runtime_api.h>
#include <cusparse.h>

#include <stdexcept>
#include <string>

namespace amhf {

inline void cuda_check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

inline void sparse_check(cusparseStatus_t status, const char* operation) {
    if (status != CUSPARSE_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(operation) + ": " + cusparseGetErrorString(status));
    }
}

class DeviceScope {
public:
    explicit DeviceScope(int device) {
        cuda_check(cudaGetDevice(&previous_), "query CUDA device");
        if (previous_ != device) {
            cuda_check(cudaSetDevice(device), "select CUDA device");
            switched_ = true;
        }
    }

    ~DeviceScope() {
        if (switched_) {
            cudaSetDevice(previous_);
        }
    }

    DeviceScope(const DeviceScope&) = delete;
    DeviceScope& operator=(const DeviceScope&) = delete;

private:
    int previous_{};
    bool switched_{};
};

template<class T, auto Destroy>
class CudaResource {
public:
    CudaResource() = default;
    CudaResource(const CudaResource&) = delete;
    CudaResource& operator=(const CudaResource&) = delete;

    ~CudaResource() {
        if (value_) {
            Destroy(value_);
        }
    }

    T get() const noexcept { return value_; }
    T* put() noexcept { return &value_; }

private:
    T value_{};
};

}  // namespace amhf
