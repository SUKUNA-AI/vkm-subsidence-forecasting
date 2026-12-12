#pragma once

#include <ATen/core/Tensor.h>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <tuple>

namespace amhf_r3 {
using Tensor = at::Tensor;
using Index = std::int64_t;
using Result = std::tuple<Tensor, Tensor, Tensor, Tensor>;
Result normalize_cuda(const Tensor&, const Tensor&, const Tensor&, const Tensor&, double);
void check(const Tensor&, const Tensor&, const Tensor&, const Tensor&, double);

#ifdef __CUDACC__
#define R3_HD __host__ __device__ inline
#else
#define R3_HD inline
#endif

// The CPU cross-check moves a nearest result one ulp outwards. CUDA uses
// directed primitives throughout the certificate, never for the data path.
R3_HD double add_up(double a, double b) {
#ifdef __CUDA_ARCH__
    return __dadd_ru(a, b);
#else
    return std::nextafter(a + b, INFINITY);
#endif
}
R3_HD double mul_up(double a, double b) {
#ifdef __CUDA_ARCH__
    return __dmul_ru(a, b);
#else
    return std::nextafter(a * b, INFINITY);
#endif
}
R3_HD double ratio_up(double a, double b) {
#ifdef __CUDA_ARCH__
    return __ddiv_ru(a, b);
#else
    return std::nextafter(a / b, INFINITY);
#endif
}
R3_HD double complement_down(double x) {
#ifdef __CUDA_ARCH__
    return __dsub_rd(1., x);
#else
    return std::nextafter(1. - x, 0.);
#endif
}
R3_HD double root(double x) {
#ifdef __CUDA_ARCH__
    return __dsqrt_rn(x);
#else
    return std::sqrt(x);
#endif
}
R3_HD double count_root(int count) {
    // At most 2^30 entries. The truncated root and its square fit int.
    const int k = static_cast<int>(root(count));
    return k + (k * k < count);
}

struct Stats {
    double peak, max_weight;
    int k_white, k_lift, nonzero, bad;

    R3_HD void merge(Stats v) {
        peak = fmax(peak, v.peak);
        max_weight = fmax(max_weight, v.max_weight);
        k_white += v.k_white;
        k_lift += v.k_lift;
        nonzero |= v.nonzero;
        bad |= v.bad;
    }
    R3_HD double observe(double x, double lift, double weight) {
        const double c = x * lift;
        const double y = c * weight;
        if (!(fabs(y) <= DBL_MAX && lift != 0. && weight > 0.)) {
            bad = 1;   // also catches NaN, infinity and either product overflow
            return 0.;
        }
        peak = fmax(peak, fabs(y));
        nonzero |= x != 0.;
        k_white += c != 0. && fabs(y) < DBL_MIN;
        if (x != 0. && fabs(c) < DBL_MIN) {
            ++k_lift;
            max_weight = fmax(max_weight, weight);
        }
        return y;
    }
};

// (1+a)(1+b)-1 without cancellation.
R3_HD double compound(double a, double b) {
    return add_up(add_up(a, b), mul_up(a, b));
}

R3_HD double bound(int width, int depth, Stats v, double g, int e) {
    constexpr double u = 0x1p-53, eta = 0x0.0000000000001p-1022;
    const double tail = mul_up(count_root(width), eta);
    double h = compound(mul_up(2., tail), add_up(u, mul_up(4. * width, eta)));
    for (int i = 0; i <= depth; ++i) h = compound(h, u);

    double r = compound(u, u);
    if (v.k_white || v.k_lift) {
        // B * 2^-e. Apply 2^-53 before multiplying by C(k) to keep
        // DBL_MAX weights finite. The remaining shift is in [-2045,0].
        double w = mul_up(u, count_root(v.k_white));
        double loss = add_up(add_up(w, mul_up(w, u)),
                             mul_up(mul_up(u, v.max_weight), count_root(v.k_lift)));
        int shift = -1021 - e;
        while (shift < -1022) {
            loss = mul_up(loss, DBL_MIN);
            shift += 1022;
        }
        loss = ratio_up(mul_up(loss, ldexp(1., shift)), g);
        r = add_up(r, add_up(loss, mul_up(loss, h)));
    }
    if (!(r < 1. && h < 1.)) return INFINITY;
    const double a = ratio_up(add_up(h, r), complement_down(r));
    const double numerator = add_up(compound(compound(compound(r, u), u), u), h);
    const double d = add_up(ratio_up(numerator, complement_down(h)), tail);
    return fmax(a, d);
}

struct Row {
    Stats stats;
    int exponent;
    double norm;

    R3_HD void finish(int n, int depth, double sum, double tol,
                      double& amplitude, bool& ok, double& error) {
        norm = root(sum);
        amplitude = ldexp(norm, exponent);
        error = INFINITY;
        if (!stats.bad && !stats.nonzero) error = 0.;
        else if (!stats.bad && stats.peak >= DBL_MIN && norm >= .5 &&
                 amplitude >= DBL_MIN && amplitude <= DBL_MAX)
            error = bound(n, depth, stats, norm, exponent);
        ok = error <= tol;
        if (!ok) amplitude = NAN;
    }
    R3_HD double direction(double x, double lift, double weight) const {
        int a, b, c;
        const double p = frexp(x, &a) * frexp(lift, &b);
        const double q = (p * frexp(weight, &c)) / (norm > 0. ? norm : 1.);
        return ldexp(q, a + b + c - exponent);
    }
};
#undef R3_HD
}  // namespace amhf_r3
