#pragma once

#include <cstddef>
#include <cstdint>
#include <cmath>

#ifdef __CUDACC__
#define AMHF_TRIAL_HD __host__ __device__
#else
#define AMHF_TRIAL_HD
#endif

namespace amhf {

AMHF_TRIAL_HD inline double abs_value(double value) {
    return value < 0. ? -value : value;
}

struct WorkSum {
    double sum = 0.;
    double correction = 0.;

    AMHF_TRIAL_HD void add(double value) {
        const double next = sum + value;
        if (abs_value(sum) >= abs_value(value)) {
            correction += (sum - next) + value;
        } else {
            correction += (value - next) + sum;
        }
        sum = next;
    }

    AMHF_TRIAL_HD double result() const {
        return sum + correction;
    }
};

AMHF_TRIAL_HD inline double maxwell_be(double old, double drive, double ratio) {
    if (ratio == 0.) {
        return old;
    }
    const double denominator = 1. + ratio;
    const double weight = ratio / denominator;
    if (ratio <= 1.) {
        return old + weight * (drive - old);
    }
    return old / denominator + weight * drive;
}

AMHF_TRIAL_HD inline double segmented_work(const std::int64_t* offsets, std::size_t row,
        const double* effort, const double* trace, const double* weights) {
    WorkSum sum;
    for (auto k = offsets[row]; k < offsets[row + 1]; ++k) {
        sum.add(weights[k] * (effort[k] * trace[k]));
    }
    return sum.result();
}

struct WorkInput {
    const double* elastic;
    const double* stiffness;
    const double* u0;
    const double* u1;
    const double* q0;
    const double* q1;
    const double* ratios;
    std::size_t groups;
    std::size_t coordinates;
};

AMHF_TRIAL_HD inline bool valid_resident_work(const WorkInput& a, std::size_t batch) {
    for (std::size_t group = 0; group < a.groups; ++group) {
        const auto row = batch * a.groups + group;
        const double ratio = a.ratios[row];
#ifdef __CUDA_ARCH__
        if (!isfinite(ratio) || ratio < 0.) {
#else
        if (!std::isfinite(ratio) || ratio < 0.) {
#endif
            return false;
        }
        if (ratio == 0.) {
            for (std::size_t i = 0; i < a.coordinates; ++i) {
                const auto k = row * a.coordinates + i;
                if (a.q0[k] != a.q1[k]) {
                    return false;
                }
            }
        }
    }
    return true;
}

AMHF_TRIAL_HD inline void maxwell_work_one(const WorkInput& a, std::size_t batch, double* ledger) {
    const std::size_t n = a.coordinates;
    const std::size_t matrix_size = n * n;
    const double* u_before = a.u0 + batch * n;
    const double* u_after = a.u1 + batch * n;
    const double* q_before = a.q0 + batch * a.groups * n;
    const double* q_after = a.q1 + batch * a.groups * n;
    WorkSum stored, physical, numerical;
    for (std::size_t i = 0; i < n; ++i) {
        const double du = u_after[i] - u_before[i];
        WorkSum ku_mid, ku_delta;
        for (std::size_t j = 0; j < n; ++j) {
            const double k = a.elastic[i * n + j];
            ku_mid.add(k * (0.5 * (u_before[j] + u_after[j])));
            ku_delta.add(k * (u_after[j] - u_before[j]));
        }
        stored.add(du * ku_mid.result());
        numerical.add(0.5 * du * ku_delta.result());
    }

    for (std::size_t group = 0; group < a.groups; ++group) {
        const double* old = q_before + group * n;
        const double* next = q_after + group * n;
        const double* s = a.stiffness + group * matrix_size;
        const double ratio = a.ratios[batch * a.groups + group];
        WorkSum dq_energy, cross;
        for (std::size_t i = 0; i < n; ++i) {
            const double du = u_after[i] - u_before[i];
            const double um = 0.5 * (u_after[i] + u_before[i]);
            const double qm = 0.5 * (next[i] + old[i]);
            const double dq = next[i] - old[i];
            WorkSum s_mid, s_delta;
            for (std::size_t j = 0; j < n; ++j) {
                s_mid.add(s[i * n + j] * (0.5 * (next[j] + old[j])));
                s_delta.add(s[i * n + j] * (next[j] - old[j]));
            }
            stored.add(-du * s_mid.result());
            stored.add(-(um - qm) * s_delta.result());
            dq_energy.add(dq * s_delta.result());
            cross.add(du * s_delta.result());
        }
        numerical.add(0.5 * dq_energy.result() - cross.result());
        if (ratio != 0.) {
            physical.add(dq_energy.result() / ratio);
        }
    }

    ledger[3 * batch] = stored.result();
    ledger[3 * batch + 1] = physical.result();
    ledger[3 * batch + 2] = numerical.result();
}

}  // namespace amhf

#undef AMHF_TRIAL_HD
