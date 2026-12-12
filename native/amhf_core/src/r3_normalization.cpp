#include "r3_normalization.hpp"
#include <ATen/ops/empty.h>
#include <torch/library.h>
#include <cfenv>
#include <vector>

namespace amhf_r3 {
void check(const Tensor& x, const Tensor& order, const Tensor& lift, const Tensor& weight, double tolerance) {
    TORCH_CHECK(tolerance >= 0. && tolerance <= 64 * DBL_EPSILON, "Bad R3 tolerance");
    TORCH_CHECK(x.dim() == 2 && x.size(1) > 0 && x.size(1) <= (1 << 30) &&
                x.size(0) <= 65535, "Expected [B,N], B <= 65535, 1 <= N <= 2^30");
    for (const Tensor* t : {&x, &order, &lift, &weight}) {
        TORCH_CHECK(t->device() == x.device() && t->layout() == at::kStrided &&
                    t->is_contiguous() && !t->requires_grad() && !t->is_neg() &&
                    t->scalar_type() == (t == &order ? at::kLong : at::kDouble),
                    "Expected detached contiguous R3 FP64 values and int64 order on one device");
        TORCH_CHECK(t == &x || (t->dim() == 1 && t->size(0) == x.size(1)),
                    "R3 mapping must have one entry per column");
    }
}

// CPU qualification of the same column arithmetic and upper bound. No
// host fallback is registered for CUDA or for the historical namespace.
Result normalize_cpu(const Tensor& x, const Tensor& order, const Tensor& lift,
                     const Tensor& weight, double tolerance) {
    check(x, order, lift, weight, tolerance);
    volatile double test = DBL_MIN;
    TORCH_CHECK(std::fegetround() == FE_TONEAREST && test * .5 > 0.,
                "R3 requires nearest rounding and gradual FP64 underflow");
    const int n = static_cast<int>(x.size(1));
    const auto batch = x.size(0);
    auto d = at::empty(x.sizes(), x.options());
    auto a = at::empty({batch}, x.options());
    auto ok = at::empty({batch}, x.options().dtype(at::kBool));
    auto error = at::empty({batch}, x.options());
    if (!batch) return {d, a, ok, error};
    const auto p = order.const_data_ptr<Index>();
    const auto l = lift.const_data_ptr<double>();
    const auto w = weight.const_data_ptr<double>();
    int depth = 0;
    while ((1 << depth) < n) ++depth;
    std::vector<unsigned char> seen(n);
    std::vector<double> tmp(1 << depth);
    bool invalid = false;
    for (int j = 0; j < n; ++j)
        if (p[j] < 0 || p[j] >= n || seen[p[j]]++) invalid = true;
    for (Index i = 0; i < batch; ++i) {
        const double* r = x.const_data_ptr<double>() + i * n;
        Row row{};
        row.stats.bad = invalid;
        for (int j = 0; j < n; ++j)
            tmp[j] = invalid ? 0. : row.stats.observe(r[p[j]], l[j], w[j]);
        frexp(row.stats.peak, &row.exponent);
        for (int j = 0; j < n; ++j) {
            double s = ldexp(tmp[j], -row.exponent);
            tmp[j] = s * s;
        }
        // Padding starts at n and is never written by the reduction.
        for (int step = (1 << depth) / 2; step; step /= 2)
            for (int j = 0; j < step; ++j) tmp[j] += tmp[j + step];
        bool& valid = ok.data_ptr<bool>()[i];
        row.finish(n, depth, tmp[0], tolerance, a.data_ptr<double>()[i], valid, error.data_ptr<double>()[i]);
        auto out = d.data_ptr<double>() + i * n;
        for (int j = 0; j < n; ++j)
            out[j] = valid ? row.direction(r[p[j]], l[j], w[j]) : NAN;
    }
    return {d, a, ok, error};
}

TORCH_LIBRARY(amhf_r3, m) {
    m.def("normalize(Tensor x, Tensor order, Tensor lift, Tensor inverse_root, float tolerance)"
          " -> (Tensor, Tensor, Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(amhf_r3, CPU, m) { m.impl("normalize", normalize_cpu); }
TORCH_LIBRARY_IMPL(amhf_r3, CUDA, m) { m.impl("normalize", normalize_cuda); }
}  // namespace amhf_r3
