#pragma once

#include "amhf_native_core.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>

namespace amhf {

struct CsrView {
    std::int32_t rows;
    std::int32_t columns;
    std::span<const std::int32_t> pointers;
    std::span<const std::int32_t> indices;
    std::span<const double> values;
};

class Unavailable : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

}  // namespace amhf

struct amhf_csr_plan {
    amhf_csr_plan(std::int32_t rows, std::int32_t columns, std::int32_t width);
    virtual ~amhf_csr_plan() = default;

    const std::size_t rhs_count;
    const std::size_t result_count;
    bool uploaded = false;
    bool computed = false;

    virtual void upload(std::span<const double> rhs) = 0;
    virtual double execute(std::int32_t repetitions) = 0;
    virtual void download(std::span<double> result) = 0;
    virtual std::uint64_t resident_bytes() const noexcept = 0;
};

namespace amhf {

#ifdef AMHF_NATIVE_HAS_CUDA
std::unique_ptr<amhf_csr_plan> create_cuda_plan(
    const CsrView &matrix, std::int32_t width, std::int32_t layout, std::int32_t backend,
    std::int32_t device, std::uint64_t allocation_limit, std::uint64_t reserve);
void cuda_runtime_info(std::int32_t device, amhf_runtime_info &info);
void cuda_probe(std::int32_t device, std::int32_t &binary_version, double &value);
#endif

}  // namespace amhf
