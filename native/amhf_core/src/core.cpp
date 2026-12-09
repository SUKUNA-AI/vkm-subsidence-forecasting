#include "core_internal.hpp"
#include "fp64_gather.hpp"
#include "trial_cuda.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <string_view>
#include <vector>

namespace {

thread_local std::array<char, 1024> last_error{};

void error_text(std::string_view message) noexcept {
    const auto length = std::min(message.size(), last_error.size() - 1);
    std::copy_n(message.begin(), length, last_error.begin());
    last_error[length] = '\0';
}

template<class Call>
int32_t checked(Call &&call) noexcept {
    last_error[0] = '\0';
    try {
        call();
        return AMHF_OK;
    } catch (const std::invalid_argument &error) {
        error_text(error.what());
        return AMHF_INVALID_ARGUMENT;
    } catch (const amhf::Unavailable &error) {
        error_text(error.what());
        return AMHF_UNAVAILABLE;
    } catch (const std::exception &error) {
        error_text(error.what());
        return AMHF_BACKEND_ERROR;
    } catch (...) {
        error_text("unidentified native backend error");
        return AMHF_BACKEND_ERROR;
    }
}

std::size_t extent(std::int32_t dimension, std::int32_t width) {
    if (dimension <= 0 || width <= 0 ||
        static_cast<std::uint64_t>(dimension) * static_cast<std::uint64_t>(width) >
            std::numeric_limits<std::size_t>::max() / sizeof(double)) {
        throw std::invalid_argument("invalid or overflowing dense extent");
    }
    return static_cast<std::size_t>(dimension) * static_cast<std::size_t>(width);
}

void require(bool valid, const char* message) {
    if (!valid) {
        throw std::invalid_argument(message);
    }
}

void finite(std::span<const double> values) {
    require(std::ranges::all_of(values, [](double value) { return std::isfinite(value); }),
            "expected finite FP64 values");
}

void validate_csr(const amhf::CsrView& csr) {
    require(csr.pointers.front() == 0 &&
            csr.pointers.back() == static_cast<std::int32_t>(csr.indices.size()),
            "invalid CSR pointer endpoints");
    const auto n = static_cast<std::int32_t>(csr.indices.size());
    for (std::int32_t row = 0; row < csr.rows; ++row) {
        const auto first = csr.pointers[row];
        const auto last = csr.pointers[row + 1];
        require(first >= 0 && last >= first && last <= n, "invalid CSR pointer bounds");
        std::int32_t prior = -1;
        for (auto k = first; k < last; ++k) {
            const auto column = csr.indices[k];
            require(column > prior && column < csr.columns, "CSR must be sorted and duplicate-free");
            prior = column;
        }
    }
    finite(csr.values);
}

class CpuPlan final : public amhf_csr_plan {
public:
    CpuPlan(const amhf::CsrView &matrix, std::int32_t width, std::int32_t layout)
        : amhf_csr_plan(matrix.rows, matrix.columns, width),
          rows_(matrix.rows), columns_(matrix.columns), width_(width), layout_(layout),
          ptr_(matrix.pointers.begin(), matrix.pointers.end()),
          idx_(matrix.indices.begin(), matrix.indices.end()),
          values_(matrix.values.begin(), matrix.values.end()),
          rhs_(rhs_count), result_(result_count) {}

    void upload(std::span<const double> rhs) override {
        std::ranges::copy(rhs, rhs_.begin());
    }

    double execute(std::int32_t repetitions) override {
        const auto start = std::chrono::steady_clock::now();
        for (std::int32_t repeat = 0; repeat < repetitions; ++repeat) {
            for (std::int32_t row = 0; row < rows_; ++row) {
                for (std::int32_t rhs = 0; rhs < width_; ++rhs) {
                    double result = 0.;
                    for (auto k = ptr_[row]; k < ptr_[row + 1]; ++k) {
                        result += values_[k] * rhs_[offset(idx_[k], rhs, columns_)];
                    }
                    result_[offset(row, rhs, rows_)] = result;
                }
            }
        }
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    }

    void download(std::span<double> result) override {
        std::ranges::copy(result_, result.begin());
    }

    std::uint64_t resident_bytes() const noexcept override {
        return sizeof(std::int32_t) * (ptr_.size() + idx_.size()) +
            sizeof(double) * (values_.size() + rhs_.size() + result_.size());
    }

private:
    std::size_t offset(std::int32_t row, std::int32_t col, std::int32_t height) const {
        if (layout_ == AMHF_COLUMN_MAJOR) {
            return static_cast<std::size_t>(col) * height + row;
        }
        return static_cast<std::size_t>(row) * width_ + col;
    }

    std::int32_t rows_, columns_, width_, layout_;
    std::vector<std::int32_t> ptr_, idx_;
    std::vector<double> values_, rhs_, result_;
};

bool is_cuda(std::int32_t backend) {
    return backend == AMHF_CUDA_SPMM || backend == AMHF_CUDA_INDEPENDENT_SPMV;
}

}  // namespace

amhf_csr_plan::amhf_csr_plan(std::int32_t rows, std::int32_t columns, std::int32_t width)
    : rhs_count(extent(columns, width)), result_count(extent(rows, width)) {}

int32_t amhf_abi_version(void) { return 1; }

const char* amhf_last_error(void) { return last_error.data(); }

int32_t amhf_query_runtime(int32_t backend, int32_t device, amhf_runtime_info *info) {
    return checked([&] {
        require(info != nullptr, "missing runtime output");
        require(backend == AMHF_CPU_REFERENCE || is_cuda(backend), "unknown backend");
        *info = {};
        info->abi_version = amhf_abi_version();
#ifdef AMHF_NATIVE_HAS_CUDA
        info->cuda_enabled = 1;
        if (is_cuda(backend)) {
            amhf::cuda_runtime_info(device, *info);
        }
#else
        (void)device;
        if (is_cuda(backend)) {
            throw amhf::Unavailable("CUDA backend not compiled");
        }
#endif
    });
}

int32_t amhf_cuda_probe(int32_t device, int32_t *binary_version, double *value) {
    return checked([&] {
        require(binary_version != nullptr && value != nullptr, "missing CUDA probe output");
#ifdef AMHF_NATIVE_HAS_CUDA
        amhf::cuda_probe(device, *binary_version, *value);
#else
        (void)device;
        throw amhf::Unavailable("CUDA backend not compiled");
#endif
    });
}

int32_t amhf_fp64_gather_create(int32_t workers, amhf_fp64_gather_plan **output) {
    return checked([&] {
        require(output != nullptr, "a gather plan requires an output handle");
        *output = nullptr;
        require(workers >= 1 && workers <= 8, "the gather plan accepts one to eight CPU workers");
        *output = new amhf_fp64_gather_plan(static_cast<std::size_t>(workers));
    });
}

int32_t amhf_fp64_gather_copy(
    amhf_fp64_gather_plan *plan, const amhf_fp64_row *rows, uint64_t row_count,
    uint64_t columns, double *output, uint64_t output_count) {
    return checked([&] {
        constexpr auto max_bytes = std::numeric_limits<std::size_t>::max();
        require(plan != nullptr && columns > 0 && columns <= max_bytes / sizeof(double),
                "the gather plan and FP64 row width must be valid");
        const auto row_bytes = static_cast<std::size_t>(columns) * sizeof(double);
        require(row_count <= max_bytes / row_bytes && row_count <= max_bytes / sizeof(amhf_fp64_row)
                && output_count == row_count * columns, "the gather output extent does not match the batch");
        if (row_count == 0) {
            return;
        }
        require(rows != nullptr && output != nullptr, "a nonempty gather requires input and output buffers");
        const auto out_start = reinterpret_cast<std::uintptr_t>(output);
        const auto out_bytes = static_cast<std::size_t>(row_count) * row_bytes;
        constexpr auto max_address = std::numeric_limits<std::uintptr_t>::max();
        require(out_start % alignof(double) == 0 && out_bytes <= max_address - out_start,
                "the gather output address is invalid");
        const auto out_end = out_start + out_bytes;
        const auto disjoint = [=](const void *input, std::size_t bytes, std::size_t alignment) {
            const auto start = reinterpret_cast<std::uintptr_t>(input);
            return start % alignment == 0 && bytes <= max_address - start
                && (start + bytes <= out_start || start >= out_end);
        };
        const auto input_rows = static_cast<std::size_t>(row_count);
        require(disjoint(rows, input_rows * sizeof(amhf_fp64_row), alignof(amhf_fp64_row)),
                "gather row descriptors must not overlap the output");
        for (const auto &row : std::span(rows, input_rows)) {
            require(row.data != nullptr && row.count == columns && disjoint(row.data, row_bytes, alignof(double)),
                    "each input row must be contiguous FP64 and disjoint from the output");
        }
        plan->copy(std::span(rows, input_rows), static_cast<std::size_t>(columns), output);
    });
}

void amhf_fp64_gather_destroy(amhf_fp64_gather_plan *plan) { delete plan; }

int32_t amhf_csr_create(
    int32_t rows, int32_t columns, int32_t nonzeros,
    const int32_t *pointers, uint64_t pointer_count,
    const int32_t *indices, uint64_t index_count,
    const double *values, uint64_t value_count,
    int32_t rhs_width, int32_t layout, int32_t backend, int32_t device,
    uint64_t allocation_limit_bytes, uint64_t device_reserve_bytes, amhf_csr_plan **output) {
    return checked([&] {
        require(output != nullptr, "missing CSR plan output");
        *output = nullptr;
        require(rows > 0 && columns > 0 && nonzeros >= 0 && rhs_width > 0, "invalid CSR shape");
        require(pointers != nullptr && pointer_count == static_cast<std::uint64_t>(rows) + 1 &&
            index_count == static_cast<std::uint64_t>(nonzeros) && value_count == index_count &&
            (!nonzeros || (indices != nullptr && values != nullptr)), "invalid CSR buffer extents");
        require(layout == AMHF_ROW_MAJOR || layout == AMHF_COLUMN_MAJOR, "invalid RHS layout");
        require(backend == AMHF_CPU_REFERENCE || is_cuda(backend), "unknown backend");
        const auto view = amhf::CsrView{rows, columns,
            {pointers, static_cast<std::size_t>(pointer_count)},
            {indices, static_cast<std::size_t>(index_count)},
            {values, static_cast<std::size_t>(value_count)}};
        validate_csr(view);
        if (backend == AMHF_CPU_REFERENCE) {
            *output = new CpuPlan(view, rhs_width, layout);
        } else {
#ifdef AMHF_NATIVE_HAS_CUDA
            *output = amhf::create_cuda_plan(view, rhs_width, layout, backend, device,
                allocation_limit_bytes, device_reserve_bytes).release();
#else
            (void)device;
            (void)allocation_limit_bytes;
            (void)device_reserve_bytes;
            throw amhf::Unavailable("CUDA backend not compiled");
#endif
        }
    });
}

void amhf_csr_destroy(amhf_csr_plan *plan) { delete plan; }

int32_t amhf_csr_upload(amhf_csr_plan *plan, const double *rhs, uint64_t count) {
    return checked([&] {
        require(plan != nullptr, "missing plan");
        plan->uploaded = plan->computed = false;
        require(rhs != nullptr && count == plan->rhs_count, "invalid RHS buffer");
        const auto buffer = std::span(rhs, plan->rhs_count);
        finite(buffer);
        plan->upload(buffer);
        plan->uploaded = true;
    });
}

int32_t amhf_csr_execute(amhf_csr_plan *plan, int32_t repetitions, double *elapsed_ms) {
    return checked([&] {
        require(plan != nullptr, "missing plan");
        plan->computed = false;
        require(plan->uploaded && repetitions > 0 && elapsed_ms != nullptr, "missing input or execute output");
        *elapsed_ms = plan->execute(repetitions);
        plan->computed = true;
    });
}

int32_t amhf_csr_download(amhf_csr_plan *plan, double *result, uint64_t count) {
    return checked([&] {
        require(plan != nullptr && plan->computed && result != nullptr &&
                count == plan->result_count, "missing completed result or invalid output buffer");
        plan->download(std::span(result, plan->result_count));
    });
}

int32_t amhf_csr_resident_bytes(amhf_csr_plan *plan, uint64_t *bytes) {
    return checked([&] {
        require(plan != nullptr && bytes != nullptr, "missing plan size output");
        *bytes = plan->resident_bytes();
    });
}

namespace {

std::size_t buffer_product(std::size_t left, std::size_t right) {
    require(right == 0 || left <= (std::numeric_limits<std::size_t>::max() / sizeof(double)) / right,
            "trial size overflows the FP64 buffer address space");
    return left * right;
}

std::span<const double> input_buffer(const double* ptr, std::uint64_t count, std::size_t expected) {
    require(ptr != nullptr && count == expected, "mismatched trial input buffer");
    const auto array = std::span(ptr, expected);
    finite(array);
    return array;
}

void disjoint_output(double* output, std::size_t count, std::span<const double> input) {
    const auto a = reinterpret_cast<std::uintptr_t>(output);
    const auto b = reinterpret_cast<std::uintptr_t>(input.data());
    const bool separated = a >= b ? a - b >= input.size_bytes() : b - a >= count * sizeof(double);
    require(separated, "trial output must be disjoint from accepted input buffers");
}

void trial_backend(std::int32_t backend, double* elapsed_ms) {
    require(backend == AMHF_CPU_REFERENCE || backend == AMHF_CUDA_SPMM, "unknown trial device");
    require(elapsed_ms != nullptr, "missing trial elapsed-time output");
}

template<class Call>
double cpu_timed(Call&& call) {
    const auto start = std::chrono::steady_clock::now();
    call();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

}  // namespace

int32_t amhf_maxwell_be_trial(
    int32_t batches, int32_t groups, int32_t coordinates,
    const double *old_memory, uint64_t old_count,
    const double *drive, uint64_t drive_count,
    const double *ratios, uint64_t ratio_count,
    double *trial, uint64_t trial_count, int32_t backend, int32_t device,
    uint64_t allocation_limit_bytes, uint64_t device_reserve_bytes, double *elapsed_ms) {
    return checked([&] {
        trial_backend(backend, elapsed_ms);
        const auto ratios_size = extent(batches, groups);
        const auto drive_size = extent(batches, coordinates);
        const auto group_size = extent(groups, coordinates);
        const auto memory_size = buffer_product(batches, group_size);
        require(trial != nullptr && trial_count == memory_size, "invalid Maxwell trial output buffer");
        const auto q = input_buffer(old_memory, old_count, memory_size);
        const auto u = input_buffer(drive, drive_count, drive_size);
        const auto r = input_buffer(ratios, ratio_count, ratios_size);
        require(std::ranges::all_of(r, [](double value) { return value >= 0.; }),
                "nonnegative Maxwell ratios required");
        disjoint_output(trial, memory_size, q);
        disjoint_output(trial, memory_size, u);
        disjoint_output(trial, memory_size, r);
        if (backend == AMHF_CPU_REFERENCE) {
            *elapsed_ms = cpu_timed([&] {
                for (std::size_t k = 0; k < memory_size; ++k) {
                    const auto batch = k / group_size;
                    const auto dof = k % coordinates;
                    trial[k] = amhf::maxwell_be(q[k], u[batch * coordinates + dof], r[k / coordinates]);
                }
            });
        } else {
#ifdef AMHF_NATIVE_HAS_CUDA
            *elapsed_ms = amhf::cuda_maxwell_be(q.data(), u.data(), r.data(), trial, batches, groups,
                coordinates, {device, allocation_limit_bytes, device_reserve_bytes});
#else
            (void)device;
            (void)allocation_limit_bytes;
            (void)device_reserve_bytes;
            throw amhf::Unavailable("CUDA backend not compiled");
#endif
        }
        finite(std::span(trial, memory_size));
    });
}

int32_t amhf_segment_work(
    const int64_t *offsets, uint64_t offset_count,
    const double *effort, const double *trace, const double *weights, uint64_t component_count,
    double *work, uint64_t work_count, int32_t backend, int32_t device,
    uint64_t allocation_limit_bytes, uint64_t device_reserve_bytes, double *elapsed_ms) {
    return checked([&] {
        trial_backend(backend, elapsed_ms);
        require(offsets && offset_count >= 2 && offset_count <= std::numeric_limits<std::int32_t>::max() &&
                component_count <= std::numeric_limits<std::int32_t>::max(), "invalid segmented work dimensions");
        require(work && work_count == offset_count - 1, "invalid segmented work output");
        const auto n = static_cast<std::size_t>(component_count);
        const auto rows = static_cast<std::size_t>(work_count);
        require(offsets[0] == 0 && offsets[rows] == static_cast<std::int64_t>(n),
                "segmented work offsets do not span components");
        for (std::size_t i = 0; i < rows; ++i) {
            require(offsets[i] >= 0 && offsets[i + 1] >= offsets[i] &&
                    offsets[i + 1] <= static_cast<std::int64_t>(n), "invalid segmented work offset");
        }
        const auto f = input_buffer(effort, n, n);
        const auto u = input_buffer(trace, n, n);
        const auto w = input_buffer(weights, n, n);
        disjoint_output(work, rows, f);
        disjoint_output(work, rows, u);
        disjoint_output(work, rows, w);
        if (backend == AMHF_CPU_REFERENCE) {
            *elapsed_ms = cpu_timed([&] {
                for (std::size_t i = 0; i < rows; ++i) {
                    work[i] = amhf::segmented_work(offsets, i, effort, trace, weights);
                }
            });
        } else {
#ifdef AMHF_NATIVE_HAS_CUDA
            *elapsed_ms = amhf::cuda_segment_work(offsets, effort, trace, weights, work, rows, n,
                {device, allocation_limit_bytes, device_reserve_bytes});
#else
            (void)device;
            (void)allocation_limit_bytes;
            (void)device_reserve_bytes;
            throw amhf::Unavailable("CUDA backend not compiled");
#endif
        }
        finite(std::span(work, rows));
    });
}

int32_t amhf_maxwell_work_dense(
    int32_t batches, int32_t groups, int32_t coordinates,
    const double *elastic, uint64_t elastic_count,
    const double *stiffness, uint64_t stiffness_count,
    const double *u0, const double *u1, uint64_t drive_count,
    const double *q0, const double *q1, uint64_t memory_count,
    const double *ratios, uint64_t ratio_count,
    double *ledger, uint64_t ledger_count, int32_t backend, int32_t device,
    uint64_t allocation_limit_bytes, uint64_t device_reserve_bytes, double *elapsed_ms) {
    return checked([&] {
        trial_backend(backend, elapsed_ms);
        const auto ratios_size = extent(batches, groups);
        const auto drive_size = extent(batches, coordinates);
        const auto k_size = extent(coordinates, coordinates);
        const auto s_size = buffer_product(groups, k_size);
        const auto memory_size = buffer_product(ratios_size, coordinates);
        const auto out_size = extent(batches, 3);
        require(ledger != nullptr && ledger_count == out_size, "invalid Maxwell ledger output");
        const auto k = input_buffer(elastic, elastic_count, k_size);
        const auto s = input_buffer(stiffness, stiffness_count, s_size);
        const auto ub = input_buffer(u0, drive_count, drive_size);
        const auto ue = input_buffer(u1, drive_count, drive_size);
        const auto qb = input_buffer(q0, memory_count, memory_size);
        const auto qe = input_buffer(q1, memory_count, memory_size);
        const auto r = input_buffer(ratios, ratio_count, ratios_size);
        require(std::ranges::all_of(r, [](double value) { return value >= 0.; }),
                "nonnegative Maxwell work ratios required");
        for (const auto& source : {k, s, ub, ue, qb, qe, r}) {
            disjoint_output(ledger, out_size, source);
        }
        for (std::size_t g = 0; g < ratios_size; ++g) {
            if (r[g] == 0.) {
                const auto where = g * coordinates;
                require(std::ranges::equal(qb.subspan(where, coordinates), qe.subspan(where, coordinates)),
                        "Maxwell memory changed at zero ratio");
            }
        }
        const amhf::WorkInput input{elastic, stiffness, u0, u1, q0, q1, ratios,
            static_cast<std::size_t>(groups), static_cast<std::size_t>(coordinates)};
        if (backend == AMHF_CPU_REFERENCE) {
            *elapsed_ms = cpu_timed([&] {
                for (std::size_t step = 0; step < static_cast<std::size_t>(batches); ++step) {
                    amhf::maxwell_work_one(input, step, ledger);
                }
            });
        } else {
#ifdef AMHF_NATIVE_HAS_CUDA
            *elapsed_ms = amhf::cuda_maxwell_work(input, batches, ledger,
                {device, allocation_limit_bytes, device_reserve_bytes});
#else
            (void)device;
            (void)allocation_limit_bytes;
            (void)device_reserve_bytes;
            throw amhf::Unavailable("CUDA backend not compiled");
#endif
        }
        finite(std::span(ledger, out_size));
    });
}
int32_t amhf_schur_from_lower(
    int32_t batches, int32_t interior, int32_t ports,
    const double *lower, uint64_t lower_count,
    const double *coupling, uint64_t coupling_count,
    const double *retained, uint64_t retained_count,
    double *reduced, uint64_t reduced_count, int32_t backend, int32_t device,
    uint64_t allocation_limit_bytes, uint64_t device_reserve_bytes, double *elapsed_ms) {
    return checked([&] {
        trial_backend(backend, elapsed_ms);
        const auto ii = extent(interior, interior);
        const auto ip = extent(interior, ports);
        const auto pp = extent(ports, ports);
        require(batches > 0, "positive Schur batch size required");
        const auto reduced_size = buffer_product(batches, pp);
        require(reduced != nullptr && reduced_count == reduced_size, "invalid reduced Schur buffer");
        const auto l = input_buffer(lower, lower_count, buffer_product(batches, ii));
        const auto g = input_buffer(coupling, coupling_count, buffer_product(batches, ip));
        const auto b = input_buffer(retained, retained_count, reduced_size);
        for (auto source : {l, g, b}) {
            disjoint_output(reduced, reduced_size, source);
        }
        for (std::size_t batch = 0; batch < static_cast<std::size_t>(batches); ++batch) {
            for (std::int32_t k = 0; k < interior; ++k) {
                require(l[batch * ii + static_cast<std::size_t>(k) * interior + k] > 0.,
                        "Schur interior factor requires a positive diagonal");
            }
        }
        if (backend == AMHF_CPU_REFERENCE) {
            *elapsed_ms = cpu_timed([&] {
                std::vector<double> t(ip);
                for (std::size_t batch = 0; batch < static_cast<std::size_t>(batches); ++batch) {
                    const auto* L = lower + batch * ii;
                    const auto* G = coupling + batch * ip;
                    const auto* B = retained + batch * pp;
                    auto* out = reduced + batch * pp;
                    for (std::int32_t i = 0; i < interior; ++i) {
                        auto* row = t.data() + static_cast<std::size_t>(i) * ports;
                        const auto* lower_row = L + static_cast<std::size_t>(i) * interior;
                        for (std::int32_t j = 0; j < ports; ++j) {
                            double value = G[static_cast<std::size_t>(i) * ports + j];
                            for (std::int32_t k = 0; k < i; ++k) {
                                value -= lower_row[k] * t[static_cast<std::size_t>(k) * ports + j];
                            }
                            row[j] = value / lower_row[i];
                        }
                    }
                    for (std::int32_t i = 0; i < ports; ++i) {
                        for (std::int32_t j = 0; j < ports; ++j) {
                            amhf::WorkSum sum;
                            for (std::int32_t k = 0; k < interior; ++k) {
                                auto offset = static_cast<std::size_t>(k) * ports;
                                sum.add(t[offset + i] * t[offset + j]);
                            }
                            const auto offset = static_cast<std::size_t>(i) * ports + j;
                            out[offset] = B[offset] - sum.result();
                        }
                    }
                }
            });
        } else {
#ifdef AMHF_NATIVE_HAS_CUDA
            *elapsed_ms = amhf::cuda_schur(lower, coupling, retained, reduced,
                batches, interior, ports, {device, allocation_limit_bytes, device_reserve_bytes});
#else
            (void)device;
            (void)allocation_limit_bytes;
            (void)device_reserve_bytes;
            throw amhf::Unavailable("CUDA backend not compiled");
#endif
        }
        finite(std::span(reduced, reduced_size));
    });
}
int32_t amhf_affine_prefix(
    int32_t steps, int32_t lanes, const double *a, const double *b, uint64_t coefficient_count,
    const double *initial, uint64_t initial_count, double *states, uint64_t state_count,
    int32_t backend, int32_t device, uint64_t allocation_limit_bytes, uint64_t device_reserve_bytes,
    double *elapsed_ms) {
    return checked([&] {
        trial_backend(backend, elapsed_ms);
        const auto count = extent(steps, lanes);
        require(states != nullptr && state_count == count, "invalid affine prefix output");
        const auto linear = input_buffer(a, coefficient_count, count);
        const auto constant = input_buffer(b, coefficient_count, count);
        const auto carry = input_buffer(initial, initial_count, lanes);
        for (const auto& source : {linear, constant, carry}) {
            disjoint_output(states, count, source);
        }
        if (backend == AMHF_CPU_REFERENCE) {
            *elapsed_ms = cpu_timed([&] {
                const double* previous = initial;
                for (std::size_t step = 0; step < static_cast<std::size_t>(steps); ++step) {
                    const auto begin = step * lanes;
                    auto* current = states + begin;
                    for (std::size_t lane = 0; lane < static_cast<std::size_t>(lanes); ++lane) {
                        const auto i = begin + lane;
                        if (a[i] == 0.) {
                            current[lane] = b[i];
                        } else if (a[i] == 1. && b[i] == 0.) {
                            current[lane] = previous[lane];
                        } else {
                            current[lane] = a[i] * previous[lane] + b[i];
                        }
                    }
                    previous = current;
                }
            });
        } else {
#ifdef AMHF_NATIVE_HAS_CUB_SCAN
            *elapsed_ms = amhf::cuda_affine_prefix(a, b, initial, states, steps, lanes,
                {device, allocation_limit_bytes, device_reserve_bytes});
#else
            (void)device;
            (void)allocation_limit_bytes;
            (void)device_reserve_bytes;
            throw amhf::Unavailable("CUB segmented scan not compiled");
#endif
        }
        if (backend == AMHF_CPU_REFERENCE) {
            finite(std::span(states, count));
        } else if (std::any_of(states, states + count, [](double state) { return !std::isfinite(state); })) {
            throw amhf::Unavailable("CUDA affine prefix exceeds the safe normal FP64 range; use CPU reference");
        }
    });
}
