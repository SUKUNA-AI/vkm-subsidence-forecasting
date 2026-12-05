#pragma once

#include "trial_primitives.hpp"
#include <cstdint>

namespace amhf {

struct TrialDevice {
    std::int32_t ordinal;
    std::uint64_t allocation_limit;
    std::uint64_t reserve;
};

#ifdef AMHF_NATIVE_HAS_CUDA
double cuda_maxwell_be(const double*, const double*, const double*, double*, std::size_t,
                       std::size_t, std::size_t, const TrialDevice&);
double cuda_segment_work(const std::int64_t*, const double*, const double*, const double*, double*,
                         std::size_t, std::size_t, const TrialDevice&);
double cuda_maxwell_work(const WorkInput&, std::size_t, double*, const TrialDevice&);
double cuda_schur(const double*, const double*, const double*, double*, std::int32_t,
                  std::int32_t, std::int32_t, const TrialDevice&);
#endif

#ifdef AMHF_NATIVE_HAS_CUB_SCAN
double cuda_affine_prefix(const double*, const double*, const double*, double*, std::size_t,
                          std::size_t, const TrialDevice&);
#endif

}  // namespace amhf
