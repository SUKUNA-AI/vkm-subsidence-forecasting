// Independent extended-precision original CSR residual for the E01 audit.
#include <algorithm>
#include <array>
#include <bit>
#include <cfloat>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

static_assert(std::endian::native == std::endian::little);
static_assert(LDBL_MANT_DIG > DBL_MANT_DIG);
static_assert(sizeof(double) == 8);

template<class T>
void read_exact(std::vector<T>& items) {
    std::cin.read(reinterpret_cast<char*>(items.data()), static_cast<std::streamsize>(items.size() * sizeof(T)));
    if (!std::cin) {
        throw std::runtime_error("short binary input");
    }
}

int main() try {
    std::ios::sync_with_stdio(false);
    std::vector<std::uint32_t> shape(3);
    read_exact(shape);
    const auto [rows, nonzero, width] = std::array{shape[0], shape[1], shape[2]};
    if (!rows || !nonzero || !width || rows > 5'000'000 || nonzero > 200'000'000 || width > 64) {
        throw std::runtime_error("unsupported readback shape");
    }
    std::vector<std::uint32_t> offsets(rows + 1), columns(nonzero);
    std::vector<double> matrix(nonzero);
    read_exact(offsets);
    read_exact(columns);
    read_exact(matrix);
    if (offsets.front() || offsets.back() != nonzero
        || !std::is_sorted(offsets.begin(), offsets.end())
        || *std::max_element(columns.begin(), columns.end()) >= rows) {
        throw std::runtime_error("invalid CSR addresses");
    }
    const std::uint32_t mantissa = LDBL_MANT_DIG;
    std::cout.write(reinterpret_cast<const char*>(&mantissa), sizeof(mantissa));
    std::cout.flush();
    const auto count = static_cast<std::size_t>(rows) * width;
    std::vector<double> rhs(count), x(count), residual(count);
    while (std::cin.peek() != std::char_traits<char>::eof()) {
        read_exact(rhs);
        read_exact(x);
        for (std::uint32_t column = 0; column < width; ++column) {
            const size_t start = static_cast<size_t>(column) * rows;
            for (std::uint32_t i = 0; i < rows; ++i) {
                long double dot = 0;
                for (std::uint32_t k = offsets[i]; k < offsets[i+1]; ++k) {
                    dot += static_cast<long double>(matrix[k]) * x[start + columns[k]];
                }
                residual[start + i] = static_cast<double>(static_cast<long double>(rhs[start + i]) - dot);
            }
        }
        std::cout.write(reinterpret_cast<const char*>(residual.data()),
                        static_cast<std::streamsize>(count * sizeof(double)));
        std::cout.flush();
        if (!std::cout) {
            throw std::runtime_error("short binary output");
        }
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
