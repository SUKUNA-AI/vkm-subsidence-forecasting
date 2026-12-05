#include "core_internal.hpp"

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
