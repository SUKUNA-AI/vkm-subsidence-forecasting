// Binary128 residual of the original sparse operator; bounded binary64 rounding experiment.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
using Wide = __float128;
static_assert(__FLT128_MANT_DIG__ == 113 && std::numeric_limits<double>::digits == 53);
static_assert(std::endian::native == std::endian::little);

template<class T> void read_exact(std::vector<T>& data) {
    std::cin.read(reinterpret_cast<char*>(data.data()), data.size() * sizeof(T));
    if (!std::cin) throw std::runtime_error("short input");
}

template<class T> void write_exact(const std::vector<T>& data) {
    std::cout.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(T));
    if (!std::cout) throw std::runtime_error("short output");
}

Wide magnitude(Wide x) { return x < 0 ? -x : x; }

struct Csr {
    std::vector<std::uint32_t> row_ptr, cols;
    std::vector<double> data;

    [[nodiscard]] std::uint32_t rows() const { return row_ptr.size() - 1; }

    [[nodiscard]] Csr transpose() const {
        Csr t{std::vector<std::uint32_t>(rows() + 1), std::vector<std::uint32_t>(cols.size()),
              std::vector<double>(data.size())};
        for (auto col : cols) ++t.row_ptr[col + 1];
        for (std::uint32_t row = 1; row <= rows(); ++row) t.row_ptr[row] += t.row_ptr[row - 1];
        auto cursor = t.row_ptr;
        for (std::uint32_t row = 0; row < rows(); ++row) {
            for (auto i = row_ptr[row]; i < row_ptr[row + 1]; ++i) {
                auto dest = cursor[cols[i]]++;
                t.cols[dest] = row;
                t.data[dest] = data[i];
            }
        }
        return t;
    }

    double residual(const double* b, const double* high, const double* low, double* output) const {
        std::vector<Wide> x(rows());
        for (std::uint32_t row = 0; row < rows(); ++row) {
            x[row] = static_cast<Wide>(high[row]) + static_cast<Wide>(low[row]);
        }
        Wide componentwise = 0;
        for (std::uint32_t row = 0; row < rows(); ++row) {
            Wide r = b[row];
            Wide denominator = magnitude(r);
            for (auto i = row_ptr[row]; i < row_ptr[row + 1]; ++i) {
                const Wide term = static_cast<Wide>(data[i]) * x[cols[i]];
                r -= term;
                denominator += magnitude(term);
            }
            output[row] = static_cast<double>(r);
            if (denominator > 0) componentwise = std::max(componentwise, magnitude(r) / denominator);
        }
        return static_cast<double>(componentwise);
    }

    // This matrix is A^T; updates touch column support of the untouched original A.
    double rounding_sweep(double* residual, const double* x, double* output, bool reverse) const {
        std::copy(x, x + rows(), output);
        std::uint32_t changed = 0;
        for (std::uint32_t j = 0; j < rows(); ++j) {
            const auto col = reverse ? rows() - 1 - j : j;
            const auto begin = row_ptr[col], end = row_ptr[col + 1];
            double dot = 0, number = 0;
            for (auto i = begin; i < end; ++i) {
                dot = std::fma(residual[cols[i]], data[i], dot);
                number = std::fma(data[i], data[i], number);
            }
            const double replacement = std::nextafter(
                output[col], std::copysign(std::numeric_limits<double>::infinity(), dot));
            const double delta = replacement - output[col];
            if (std::isfinite(delta) && delta * (2 * dot - delta * number) > 0) {
                output[col] = replacement;
                ++changed;
                for (auto i = begin; i < end; ++i) {
                    residual[cols[i]] = std::fma(-delta, data[i], residual[cols[i]]);
                }
            }
        }
        return changed;
    }
};

int run() {
    std::ios::sync_with_stdio(false);
    std::vector<std::uint32_t> dimensions(3);
    read_exact(dimensions);
    const auto [rows, nnz, width] = std::array{dimensions[0], dimensions[1], dimensions[2]};
    if (!rows || rows > 5'000'000 || nnz < rows || nnz > 200'000'000 || !width || width > 64) {
        throw std::runtime_error("unsupported stream shape");
    }
    Csr a{std::vector<std::uint32_t>(rows + 1), std::vector<std::uint32_t>(nnz),
          std::vector<double>(nnz)};
    read_exact(a.row_ptr);
    read_exact(a.cols);
    read_exact(a.data);
    if (a.row_ptr.front() || a.row_ptr.back() != nnz ||
        !std::is_sorted(a.row_ptr.begin(), a.row_ptr.end()) ||
        *std::max_element(a.cols.begin(), a.cols.end()) >= rows ||
        !std::all_of(a.data.begin(), a.data.end(), [](auto x) { return std::isfinite(x); })) {
        throw std::runtime_error("invalid input CSR");
    }
    const auto transposed = a.transpose();
    write_exact(std::vector<std::uint32_t>{113});
    std::cout.flush();
    const auto count = static_cast<std::size_t>(rows) * width;
    std::vector<double> b(count), hi(count), lo(count), output(count), metrics(width);
    for (int action; (action = std::cin.get()) != std::char_traits<char>::eof();) {
        if (action > 2) throw std::runtime_error("unknown operation");
        read_exact(b);
        read_exact(hi);
        if (action == 0) read_exact(lo);
        #pragma omp parallel for schedule(static)
        for (std::uint32_t j = 0; j < width; ++j) {
            const auto offset = static_cast<std::size_t>(j) * rows;
            metrics[j] = action == 0
                ? a.residual(b.data() + offset, hi.data() + offset, lo.data() + offset, output.data() + offset)
                : transposed.rounding_sweep(
                    b.data() + offset, hi.data() + offset, output.data() + offset, action == 2);
        }
        write_exact(output);
        write_exact(metrics);
        std::cout.flush();
    }
    return 0;
}
}  // namespace

int main() try {
    return run();
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 2;
}
