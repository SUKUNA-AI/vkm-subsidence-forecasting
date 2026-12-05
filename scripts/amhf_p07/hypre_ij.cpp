#include <HYPRE.h>
#include <HYPRE_IJ_mv.h>
#include <HYPRE_krylov.h>
#include <HYPRE_parcsr_ls.h>
#include <HYPRE_parcsr_mv.h>
#include <HYPRE_utilities.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <vector>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#else
#include <sys/resource.h>
#endif

#ifdef AMHF_HYPRE_CUDA
#include <cuda_runtime_api.h>
#ifndef HYPRE_USING_CUDA
#error The isolated device bridge requires the CUDA-enabled hypre build.
#endif
#endif

namespace {
static_assert(std::endian::native == std::endian::little);
static_assert(std::is_same_v<HYPRE_Complex, double>);
#ifndef HYPRE_SEQUENTIAL
#error The isolated benchmark bridge requires the sequential hypre MPI stubs.
#endif
constexpr MPI_Comm comm = 0;
constexpr double tolerance = 1e-12;
constexpr int sweeps = 1;
constexpr int max_levels = 25;
#ifdef AMHF_HYPRE_CUDA
constexpr int coarsen_type = 8;
constexpr int smoother = 18;
constexpr int coarse_smoother = 18;
#else
constexpr int coarsen_type = 10;
constexpr int smoother = 6;
constexpr int coarse_smoother = 9;
#endif
using Clock = std::chrono::steady_clock;

double seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

void check(HYPRE_Int value, const char* operation) {
    if (value) {
        throw std::runtime_error(std::string(operation) + " failed: " + std::to_string(value));
    }
}

std::size_t host_peak_kib() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS counters{};
    if (!GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters))) {
        throw std::runtime_error("Process memory accounting failed");
    }
    return counters.PeakWorkingSetSize / 1024;
#else
    struct rusage usage {};
    if (getrusage(RUSAGE_SELF, &usage) != 0) {
        throw std::runtime_error("Process memory accounting failed");
    }
    return usage.ru_maxrss;
#endif
}

#ifdef AMHF_HYPRE_CUDA
void check_cuda(cudaError_t value, const char* operation) {
    if (value != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + " failed: " + cudaGetErrorString(value));
    }
}

std::size_t device_free_bytes() {
    std::size_t available = 0, total = 0;
    check_cuda(cudaMemGetInfo(&available, &total), "cudaMemGetInfo");
    return available;
}

void device_sync() { check_cuda(cudaDeviceSynchronize(), "CUDA synchronization"); }
#else
void device_sync() {}
#endif

template <typename T> void read(std::istream& source, std::vector<T>& values) {
    source.read(reinterpret_cast<char*>(values.data()), values.size() * sizeof(T));
    if (!source) {
        throw std::runtime_error("Truncated benchmark input");
    }
}

class Runtime {
public:
    Runtime() { check(HYPRE_Initialize(), "Initialize"); }
    ~Runtime() { HYPRE_Finalize(); }
};

class Matrix {
public:
    HYPRE_IJMatrix ij = nullptr;
    HYPRE_ParCSRMatrix par = nullptr;
    ~Matrix() { if (ij) HYPRE_IJMatrixDestroy(ij); }
};

class Vector {
public:
    HYPRE_IJVector ij = nullptr;
    HYPRE_ParVector par = nullptr;
#ifdef AMHF_HYPRE_CUDA
    double* buffer = nullptr;
#endif
    ~Vector() {
#ifdef AMHF_HYPRE_CUDA
        if (buffer) cudaFree(buffer);
#endif
        if (ij) HYPRE_IJVectorDestroy(ij);
    }

    void create(HYPRE_Int n) {
        check(HYPRE_IJVectorCreate(comm, 0, n - 1, &ij), "IJVectorCreate");
        check(HYPRE_IJVectorSetObjectType(ij, HYPRE_PARCSR), "IJVectorSetObjectType");
        check(HYPRE_IJVectorInitialize(ij), "IJVectorInitialize");
        check(HYPRE_IJVectorAssemble(ij), "IJVectorAssemble");
#ifdef AMHF_HYPRE_CUDA
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&buffer), sizeof(double) * n),
                   "allocate CUDA vector exchange buffer");
#endif
        void* object = nullptr;
        check(HYPRE_IJVectorGetObject(ij, &object), "IJVectorGetObject");
        par = static_cast<HYPRE_ParVector>(object);
    }

    void assign(const std::vector<HYPRE_BigInt>& indices, const std::vector<double>& values) {
#ifdef AMHF_HYPRE_CUDA
        check_cuda(cudaMemcpy(buffer, values.data(), values.size() * sizeof(double),
                              cudaMemcpyHostToDevice), "upload vector");
        check(HYPRE_IJVectorUpdateValues(ij, indices.size(), nullptr, buffer, 1),
              "IJVectorUpdateValues CUDA");
#else
        check(HYPRE_IJVectorUpdateValues(ij, indices.size(), indices.data(), values.data(), 1),
              "IJVectorUpdateValues");
#endif
    }

    void fetch(const std::vector<HYPRE_BigInt>& indices, std::vector<double>& values) const {
#ifdef AMHF_HYPRE_CUDA
        check(HYPRE_IJVectorGetValues(ij, indices.size(), nullptr, buffer),
              "IJVectorGetValues CUDA");
        device_sync();
        check_cuda(cudaMemcpy(values.data(), buffer, values.size() * sizeof(double),
                              cudaMemcpyDeviceToHost), "download vector");
#else
        check(HYPRE_IJVectorGetValues(ij, indices.size(), indices.data(), values.data()),
              "IJVectorGetValues");
#endif
    }
};

// PCG invokes this on every internal residual, regardless of vector reuse.
HYPRE_Int zero_start_vcycle(HYPRE_Solver amg, HYPRE_ParCSRMatrix a,
                          HYPRE_ParVector rhs, HYPRE_ParVector x) {
    const auto error = HYPRE_ParVectorSetConstantValues(x, 0.);
    return error ? error : HYPRE_BoomerAMGSolve(amg, a, rhs, x);
}

HYPRE_Int hierarchy_already_built(HYPRE_Solver, HYPRE_ParCSRMatrix, HYPRE_ParVector,
                                  HYPRE_ParVector) {
    return 0;
}

class Solvers {
public:
    HYPRE_Solver amg = nullptr;
    HYPRE_Solver pcg = nullptr;
    ~Solvers() {
        if (pcg) HYPRE_ParCSRPCGDestroy(pcg);
        if (amg) HYPRE_BoomerAMGDestroy(amg);
    }

    void setup_amg(HYPRE_ParCSRMatrix a, HYPRE_ParVector b, HYPRE_ParVector x,
                   const std::vector<std::int32_t>& functions) {
        check(HYPRE_BoomerAMGCreate(&amg), "BoomerAMGCreate");
#ifdef AMHF_HYPRE_CUDA
        if (!functions.empty()) {
            throw std::runtime_error("CUDA bridge preset requires scalar algebraic coarsening");
        }
#else
        if (!functions.empty()) {
            check(HYPRE_BoomerAMGSetNumFunctions(amg, 3), "BoomerAMGSetNumFunctions");
            auto* ids = static_cast<HYPRE_Int*>(std::malloc(functions.size() * sizeof(HYPRE_Int)));
            if (!ids) throw std::bad_alloc();
            std::unique_ptr<HYPRE_Int, decltype(&std::free)> pending(ids, &std::free);
            std::copy(functions.begin(), functions.end(), ids);
            check(HYPRE_BoomerAMGSetDofFunc(amg, ids), "BoomerAMGSetDofFunc");
            pending.release(); // The CPU hypre build owns and frees this array.
            check(HYPRE_BoomerAMGSetNodal(amg, 1), "BoomerAMGSetNodal");
        }
#endif
        check(HYPRE_BoomerAMGSetMaxIter(amg, 1), "BoomerAMGSetMaxIter");
        check(HYPRE_BoomerAMGSetTol(amg, 0.), "BoomerAMGSetTol");
        check(HYPRE_BoomerAMGSetCycleType(amg, 1), "BoomerAMGSetCycleType");
        check(HYPRE_BoomerAMGSetMaxLevels(amg, max_levels), "BoomerAMGSetMaxLevels");
        check(HYPRE_BoomerAMGSetMaxCoarseSize(amg, 9), "BoomerAMGSetMaxCoarseSize");
        check(HYPRE_BoomerAMGSetCoarsenType(amg, coarsen_type), "BoomerAMGSetCoarsenType");
        check(HYPRE_BoomerAMGSetInterpType(amg, 6), "BoomerAMGSetInterpType");
        check(HYPRE_BoomerAMGSetStrongThreshold(amg, .25), "BoomerAMGSetStrongThreshold");
        check(HYPRE_BoomerAMGSetPMaxElmts(amg, 4), "BoomerAMGSetPMaxElmts");
        check(HYPRE_BoomerAMGSetRestriction(amg, 0), "BoomerAMGSetRestriction");
        check(HYPRE_BoomerAMGSetNonGalerkinTol(amg, 0.), "BoomerAMGSetNonGalerkinTol");
        check(HYPRE_BoomerAMGSetRelaxType(amg, smoother), "BoomerAMGSetRelaxType");
        check(HYPRE_BoomerAMGSetRelaxOrder(amg, 0), "BoomerAMGSetRelaxOrder");
        check(HYPRE_BoomerAMGSetNumSweeps(amg, sweeps), "BoomerAMGSetNumSweeps");
        check(HYPRE_BoomerAMGSetCycleRelaxType(amg, coarse_smoother, 3), "BoomerAMGSetCycleRelaxType");
        check(HYPRE_BoomerAMGSetPrintLevel(amg, 1), "BoomerAMGSetPrintLevel");
        check(HYPRE_BoomerAMGSetup(amg, a, b, x), "BoomerAMGSetup");
    }

    void setup_pcg(HYPRE_ParCSRMatrix a, HYPRE_ParVector b, HYPRE_ParVector x, int limit) {
        check(HYPRE_ParCSRPCGCreate(comm, &pcg), "ParCSRPCGCreate");
        check(HYPRE_ParCSRPCGSetMaxIter(pcg, limit), "ParCSRPCGSetMaxIter");
        check(HYPRE_ParCSRPCGSetTol(pcg, tolerance), "ParCSRPCGSetTol");
        check(HYPRE_ParCSRPCGSetTwoNorm(pcg, 1), "ParCSRPCGSetTwoNorm");
        check(HYPRE_PCGSetRecomputeResidual(pcg, 1), "PCGSetRecomputeResidual");
        check(HYPRE_ParCSRPCGSetLogging(pcg, 1), "ParCSRPCGSetLogging");
        check(HYPRE_ParCSRPCGSetPrecond(pcg, zero_start_vcycle, hierarchy_already_built, amg),
              "ParCSRPCGSetPrecond");
        check(HYPRE_ParCSRPCGSetup(pcg, a, b, x), "ParCSRPCGSetup");
    }
};

double dot(const std::vector<double>& x, const std::vector<double>& y) {
    return std::inner_product(x.begin(), x.end(), y.begin(), 0.);
}

bool probe(const Matrix& a, const Solvers& s, Vector& b, Vector& x,
           const std::vector<HYPRE_BigInt>& indices, int id, std::ofstream& stats) {
    const auto count = indices.size();
    std::vector<double> u(count), v(count), sum(count), mu(count), mv(count), output(count);
    std::mt19937_64 random(20261205 + id);
    std::uniform_real_distribution<double> sample(-1., 1.);
    for (std::size_t i = 0; i < count; ++i) {
        u[i] = sample(random);
        v[i] = sample(random);
        // The second pair includes a smooth component to complement independent probes.
        if (id) {
            u[i] += std::cos(.0001 * i);
            v[i] += std::sin(.0003 * i);
        }
        sum[i] = u[i] + v[i];
    }
    const auto apply = [&](const std::vector<double>& rhs, std::vector<double>& answer) {
        b.assign(indices, rhs);
        check(HYPRE_ParVectorSetConstantValues(x.par, 123.), "probe dirty solution");
        check(zero_start_vcycle(s.amg, a.par, b.par, x.par), "fixed AMG action");
        x.fetch(indices, answer);
    };
    apply(u, mu);
    apply(v, mv);
    apply(sum, output);
    const double uv = dot(u, mv);
    const double vu = dot(v, mu);
    const double symmetric_scale = std::max(std::sqrt(dot(u, u) * dot(mv, mv)),
                                            std::sqrt(dot(v, v) * dot(mu, mu)));
    const double symmetry = std::abs(uv - vu) / symmetric_scale;
    const double work_u = dot(u, mu);
    const double work_v = dot(v, mv);
    const double image_norm = std::sqrt(dot(output, output));
    for (std::size_t i = 0; i < count; ++i) {
        output[i] -= mu[i] + mv[i];
    }
    const double additivity = std::sqrt(dot(output, output)) / image_norm;
    std::fill(sum.begin(), sum.end(), 0.);
    apply(sum, output);
    const double zero = std::sqrt(dot(output, output));
    std::vector<double> replay(count);
    apply(u, replay);
    const bool repeated = mu == replay;
    stats << "probe\t" << id << '\t' << symmetry << '\t' << work_u << '\t' << work_v
          << '\t' << additivity << '\t' << zero << '\t' << repeated << '\n';
    return symmetry <= 1e-10 && work_u > 0. && work_v > 0. && additivity <= 1e-10
           && zero == 0. && repeated;
}

int run(const char* input_path, const char* output_path, const char* stats_path, int limit) {
    const auto process_start = Clock::now();
    std::ifstream input(input_path, std::ios::binary);
    std::ofstream output(output_path, std::ios::binary);
    std::ofstream stats(stats_path);
    if (!input || !output || !stats || limit < 1) {
        throw std::runtime_error("Invalid streams or iteration limit");
    }
    stats << std::setprecision(17);
    std::vector<std::int64_t> header(4);
    read(input, header);
    const auto [magic, rows, entries, rhs_count] =
        std::array{header[0], header[1], header[2], header[3]};
    constexpr auto ij_limit = std::numeric_limits<HYPRE_Int>::max();
    if ((magic != 2026120502 && magic != 2026120503) || rows < 1 || rows >= ij_limit || entries < rows
        || entries >= ij_limit || rhs_count < 1 || rhs_count > 1024) {
        throw std::runtime_error("Invalid benchmark dimensions or format");
    }
    std::vector<std::int32_t> pointers(rows + 1), raw_columns(entries);
    std::vector<double> values(entries);
    read(input, pointers);
    read(input, raw_columns);
    read(input, values);
    std::vector<std::int32_t> functions;
    if (magic == 2026120503) {
        functions.resize(rows);
        read(input, functions);
        if (rows % 3 != 0) throw std::runtime_error("Partial nodal triples");
        for (std::size_t i = 0; i < functions.size(); ++i) {
            if (functions[i] != static_cast<std::int32_t>(i % 3)) {
                throw std::runtime_error("Unexpected nodal function ordering");
            }
        }
    }
    if (pointers.front() != 0 || pointers.back() != entries ||
        !std::is_sorted(pointers.begin(), pointers.end()) ||
        std::any_of(raw_columns.begin(), raw_columns.end(), [rows](auto col) {
            return col < 0 || col >= rows;
        }) || !std::all_of(values.begin(), values.end(), [](auto value) {
            return std::isfinite(value);
        })) {
        throw std::runtime_error("Malformed CSR input");
    }
    const auto assembly_start = Clock::now();
    const double input_read_s = seconds(process_start);
#ifdef AMHF_HYPRE_CUDA
    cudaDeviceProp hardware{};
    int device = 0;
    check_cuda(cudaGetDevice(&device), "get selected CUDA device");
    check_cuda(cudaGetDeviceProperties(&hardware, device), "get CUDA device properties");
    const auto baseline_device_free = device_free_bytes();
    if (baseline_device_free < 1024ULL * 1024 * 1024) {
        throw std::runtime_error("Insufficient CUDA free memory");
    }
#endif
    Runtime runtime;
    check(HYPRE_SetMemoryLocation(HYPRE_MEMORY_HOST), "SetMemoryLocation");
    check(HYPRE_SetExecutionPolicy(HYPRE_EXEC_HOST), "SetExecutionPolicy");
    Matrix a;
    std::vector<HYPRE_BigInt> indices(rows);
    std::iota(indices.begin(), indices.end(), HYPRE_BigInt{0});
    check(HYPRE_IJMatrixCreate(comm, 0, rows - 1, 0, rows - 1, &a.ij), "IJMatrixCreate");
    check(HYPRE_IJMatrixSetObjectType(a.ij, HYPRE_PARCSR), "IJMatrixSetObjectType");
    {
        std::vector<HYPRE_Int> lengths(rows);
        for (std::size_t i = 0; i < lengths.size(); ++i) {
            lengths[i] = pointers[i + 1] - pointers[i];
        }
        std::vector<HYPRE_BigInt> columns(raw_columns.begin(), raw_columns.end());
        check(HYPRE_IJMatrixSetRowSizes(a.ij, lengths.data()), "IJMatrixSetRowSizes");
        check(HYPRE_IJMatrixInitialize(a.ij), "IJMatrixInitialize");
        check(HYPRE_IJMatrixSetValues(a.ij, rows, lengths.data(), indices.data(),
                                     columns.data(), values.data()), "IJMatrixSetValues");
        check(HYPRE_IJMatrixAssemble(a.ij), "IJMatrixAssemble");
    }
    std::vector<double>().swap(values);
    std::vector<std::int32_t>().swap(raw_columns);
    std::vector<std::int32_t>().swap(pointers);
    void* object = nullptr;
    check(HYPRE_IJMatrixGetObject(a.ij, &object), "IJMatrixGetObject");
    a.par = static_cast<HYPRE_ParCSRMatrix>(object);
    Vector b, x;
    b.create(rows);
    x.create(rows);
    const double assembly_s = seconds(assembly_start);
#ifdef AMHF_HYPRE_CUDA
    const auto upload_start = Clock::now();
    check(HYPRE_IJMatrixMigrate(a.ij, HYPRE_MEMORY_DEVICE), "IJMatrixMigrate");
    check(HYPRE_IJVectorMigrate(b.ij, HYPRE_MEMORY_DEVICE), "IJVectorMigrate b");
    check(HYPRE_IJVectorMigrate(x.ij, HYPRE_MEMORY_DEVICE), "IJVectorMigrate x");
    check(HYPRE_SetMemoryLocation(HYPRE_MEMORY_DEVICE), "select device memory");
    check(HYPRE_SetExecutionPolicy(HYPRE_EXEC_DEVICE), "select device execution");
    check(HYPRE_SetSpMVUseVendor(1), "select vendor SpMV");
    device_sync();
    const double upload_s = seconds(upload_start);
    const auto after_upload_device_free = device_free_bytes();
#endif
    const auto setup_start = Clock::now();
    Solvers solvers;
    solvers.setup_amg(a.par, b.par, x.par, functions);
    device_sync();
    stats << "setup\t" HYPRE_RELEASE_VERSION "\t" << rows << '\t' << entries << '\t'
          << input_read_s << '\t' << assembly_s << '\t'
          << seconds(setup_start) << '\n';
#ifdef AMHF_HYPRE_CUDA
    stats << "device\t" << hardware.name << '\t' << hardware.major << '\t' << hardware.minor
          << '\t' << upload_s << '\t' << baseline_device_free << '\t' << after_upload_device_free
          << '\t' << device_free_bytes() << '\n';
#endif
    stats.flush();

    std::vector<HYPRE_Int> hierarchy(rows), counts(max_levels, 0);
    check(HYPRE_BoomerAMGGetGridHierarchy(solvers.amg, hierarchy.data()), "BoomerAMGGetGridHierarchy");
    for (const auto level : hierarchy) {
        if (level < 0 || level >= max_levels) {
            throw std::runtime_error("Invalid public grid hierarchy");
        }
        for (int i = 0; i <= level; ++i) {
            ++counts[i];
        }
    }
    stats << "grid";
    for (const auto count : counts) {
        if (count > 0) stats << '\t' << count;
    }
    stats << '\n';
    const auto probe_start = Clock::now();
    const bool first = probe(a, solvers, b, x, indices, 0, stats);
    const bool second = probe(a, solvers, b, x, indices, 1, stats);
    stats << "qualification\t" << (first && second) << '\t' << seconds(probe_start) << '\n';
    stats.flush();
    if (first && second) {
        const auto pcg_start = Clock::now();
        solvers.setup_pcg(a.par, b.par, x.par, limit);
        stats << "pcg_setup\t" << seconds(pcg_start) << '\n';
        std::vector<double> rhs(rows), answer(rows);
        for (int j = 0; j < rhs_count; ++j) {
            read(input, rhs);
            if (!std::all_of(rhs.begin(), rhs.end(), [](auto value) { return std::isfinite(value); })) {
                throw std::runtime_error("Non-finite RHS");
            }
            const auto resident_start = Clock::now();
            b.assign(indices, rhs);
            check(HYPRE_ParVectorSetConstantValues(x.par, 0.), "PCG initial solution");
            device_sync();
            const auto solve_start = Clock::now();
            const int error = HYPRE_ParCSRPCGSolve(solvers.pcg, a.par, b.par, x.par);
            device_sync();
            const double solve_s = seconds(solve_start);
            if (error & ~HYPRE_ERROR_CONV) {
                check(error, "ParCSRPCGSolve");
            }
            if (error) HYPRE_ClearAllErrors();
            HYPRE_Int iterations = 0, converged = 0;
            HYPRE_Real residual = 0.;
            check(HYPRE_ParCSRPCGGetNumIterations(solvers.pcg, &iterations), "PCG iterations");
            check(HYPRE_PCGGetConverged(solvers.pcg, &converged), "PCG converged");
            check(HYPRE_ParCSRPCGGetFinalRelativeResidualNorm(solvers.pcg, &residual), "PCG residual");
            x.fetch(indices, answer);
            const double resident_s = seconds(resident_start);
            output.write(reinterpret_cast<const char*>(answer.data()), answer.size() * sizeof(double));
            stats << "rhs\t" << j << '\t' << iterations << '\t' << converged << '\t'
                  << error << '\t' << residual << '\t' << solve_s << '\t' << resident_s << '\n';
            stats.flush();
        }
        if (input.peek() != std::char_traits<char>::eof()) {
            throw std::runtime_error("Trailing bytes in benchmark input");
        }
    }
    if (!output || !stats) throw std::runtime_error("Output stream failed");
#ifdef AMHF_HYPRE_CUDA
    stats << "device_finish\t" << device_free_bytes() << '\n';
#endif
    stats << "terminal\t" << seconds(process_start) << '\t' << host_peak_kib() << '\n';
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 5) throw std::runtime_error("usage: hypre_ij INPUT OUTPUT STATS MAX_ITERATIONS");
        return run(argv[1], argv[2], argv[3], std::stoi(argv[4]));
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 2;
    }
}
