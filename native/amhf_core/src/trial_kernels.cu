#include "trial_cuda.hpp"
#include "cuda_resources.hpp"
#include "core_internal.hpp"

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <vector>
#include <algorithm>

namespace amhf {
namespace {

using Stream = CudaResource<cudaStream_t, cudaStreamDestroy>;
using Event = CudaResource<cudaEvent_t, cudaEventDestroy>;
using Allocation = CudaResource<void*, cudaFree>;

class TrialRun {
public:
    explicit TrialRun(const TrialDevice& policy) : policy_(policy), device_(policy.ordinal) {
        cuda_check(cudaStreamCreateWithFlags(stream_.put(), cudaStreamNonBlocking), "create trial stream");
        cuda_check(cudaEventCreate(begin_.put()), "create trial start event");
        cuda_check(cudaEventCreate(end_.put()), "create trial end event");
    }

    cudaStream_t stream() const noexcept { return stream_.get(); }

    template<class T>
    T* upload(Allocation& allocation, const T* source, std::size_t count) {
        auto* buffer = allocate<T>(allocation, count);
        if (count) {
            cuda_check(cudaMemcpyAsync(buffer, source, count * sizeof(T), cudaMemcpyHostToDevice, stream()),
                "copy immutable trial input");
        }
        return buffer;
    }

    template<class T>
    T* allocate(Allocation& allocation, std::size_t count) {
        const auto bytes = std::max(count, std::size_t{1}) * sizeof(T);
        std::size_t free = 0, total = 0;
        cuda_check(cudaMemGetInfo(&free, &total), "read trial memory headroom");
        if (free < policy_.reserve || bytes > free - policy_.reserve ||
            used_ > policy_.allocation_limit || bytes > policy_.allocation_limit - used_) {
            throw Unavailable("trial exceeds live CUDA reserve or allocation limit");
        }
        cuda_check(cudaMalloc(allocation.put(), bytes), "allocate trial buffer");
        used_ += bytes;
        return static_cast<T*>(allocation.get());
    }

    void begin() {
        cuda_check(cudaEventRecord(begin_.get(), stream()), "record trial start");
    }

    double complete(const double* device_result, double* host_result, std::size_t count) {
        cuda_check(cudaGetLastError(), "submit trial operation");
        cuda_check(cudaEventRecord(end_.get(), stream()), "record trial end");
        cuda_check(cudaMemcpyAsync(host_result, device_result, count * sizeof(double),
            cudaMemcpyDeviceToHost, stream()), "copy detached trial output");
        cuda_check(cudaStreamSynchronize(stream()), "complete trial stream");
        float elapsed = 0.;
        cuda_check(cudaEventElapsedTime(&elapsed, begin_.get(), end_.get()), "measure trial operation");
        return elapsed;
    }

private:
    TrialDevice policy_;
    DeviceScope device_;
    Stream stream_;
    Event begin_, end_;
    std::uint64_t used_{};
};

constexpr int threads = 128;

unsigned blocks(std::size_t size) {
    return static_cast<unsigned>(std::min<std::size_t>(65535, (size + threads - 1) / threads));
}

__global__ void be_trial_kernel(const double* q, const double* u, const double* ratios, double* out,
                                std::size_t total, std::size_t modes_dof, std::size_t coordinates) {
    for (std::size_t k = blockIdx.x * blockDim.x + threadIdx.x; k < total; k += blockDim.x * gridDim.x) {
        const auto batch = k / modes_dof;
        out[k] = maxwell_be(q[k], u[batch * coordinates + k % coordinates], ratios[k / coordinates]);
    }
}

__global__ void segment_work_kernel(const std::int64_t* offsets, const double* f, const double* u,
                                    const double* weights, double* out, std::size_t rows) {
    for (std::size_t k = blockIdx.x * blockDim.x + threadIdx.x; k < rows; k += blockDim.x * gridDim.x) {
        out[k] = segmented_work(offsets, k, f, u, weights);
    }
}

__global__ void maxwell_work_kernel(WorkInput input, double* ledger, std::size_t count) {
    for (std::size_t k = blockIdx.x * blockDim.x + threadIdx.x; k < count; k += blockDim.x * gridDim.x) {
        maxwell_work_one(input, k, ledger);
    }
}

}  // namespace

double cuda_maxwell_be(const double* q, const double* u, const double* ratios, double* trial,
                       std::size_t steps, std::size_t modes, std::size_t dof, const TrialDevice& device) {
    TrialRun run(device);
    Allocation q_buffer, u_buffer, r_buffer, out_buffer;
    const auto count = steps * modes * dof;
    const auto* d_q = run.upload(q_buffer, q, count);
    const auto* d_u = run.upload(u_buffer, u, steps * dof);
    const auto* d_r = run.upload(r_buffer, ratios, steps * modes);
    auto* out = run.allocate<double>(out_buffer, count);
    run.begin();
    be_trial_kernel<<<blocks(count), threads, 0, run.stream()>>>(d_q, d_u, d_r, out, count, modes * dof, dof);
    return run.complete(out, trial, count);
}

double cuda_segment_work(const std::int64_t* offsets, const double* effort, const double* trace,
                         const double* weights, double* work, std::size_t rows, std::size_t components,
                         const TrialDevice& device) {
    TrialRun run(device);
    Allocation offset_buffer, f_buffer, t_buffer, w_buffer, out_buffer;
    const auto* d_offsets = run.upload(offset_buffer, offsets, rows + 1);
    const auto* d_f = run.upload(f_buffer, effort, components);
    const auto* d_t = run.upload(t_buffer, trace, components);
    const auto* d_w = run.upload(w_buffer, weights, components);
    auto* out = run.allocate<double>(out_buffer, rows);
    run.begin();
    segment_work_kernel<<<blocks(rows), threads, 0, run.stream()>>>(d_offsets, d_f, d_t, d_w, out, rows);
    return run.complete(out, work, rows);
}

double cuda_maxwell_work(const WorkInput& a, std::size_t steps, double* ledger, const TrialDevice& device) {
    TrialRun run(device);
    Allocation k_buffer, s_buffer, u0_buffer, u1_buffer, q0_buffer, q1_buffer, r_buffer, out_buffer;
    const auto n = a.coordinates;
    const auto g = a.groups;
    const auto memory = steps * g * n;
    const WorkInput inputs{
        run.upload(k_buffer, a.elastic, n * n),
        run.upload(s_buffer, a.stiffness, g * n * n),
        run.upload(u0_buffer, a.u0, steps * n),
        run.upload(u1_buffer, a.u1, steps * n),
        run.upload(q0_buffer, a.q0, memory),
        run.upload(q1_buffer, a.q1, memory),
        run.upload(r_buffer, a.ratios, steps * g), g, n
    };
    auto* out = run.allocate<double>(out_buffer, 3 * steps);
    run.begin();
    maxwell_work_kernel<<<blocks(steps), threads, 0, run.stream()>>>(inputs, out, steps);
    return run.complete(out, ledger, 3 * steps);
}

double cuda_schur(const double* lower, const double* coupling, const double* retained, double* reduced,
                  std::int32_t batches, std::int32_t interior, std::int32_t ports, const TrialDevice& device) {
    TrialRun run(device);
    CudaResource<cublasHandle_t, cublasDestroy> handle;
    auto blas_check = [](cublasStatus_t status, const char* operation) {
        if (status != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error(std::string(operation) + ": " + cublasGetStatusString(status));
        }
    };
    blas_check(cublasCreate(handle.put()), "create cuBLAS handle");
    blas_check(cublasSetStream(handle.get(), run.stream()), "bind Schur stream");
    const auto ii = static_cast<std::size_t>(interior) * interior;
    const auto ip = static_cast<std::size_t>(interior) * ports;
    const auto pp = static_cast<std::size_t>(ports) * ports;
    auto pack = [batches](const double* source, std::int32_t rows, std::int32_t columns) {
        const auto count = static_cast<std::size_t>(rows) * columns;
        std::vector<double> array(count * batches);
        for (std::size_t batch = 0; batch < static_cast<std::size_t>(batches); ++batch) {
            for (std::int32_t i = 0; i < rows; ++i) {
                for (std::int32_t j = 0; j < columns; ++j) {
                    array[batch * count + static_cast<std::size_t>(j) * rows + i] =
                        source[batch * count + static_cast<std::size_t>(i) * columns + j];
                }
            }
        }
        return array;
    };
    const auto a = pack(lower, interior, interior);
    const auto t = pack(coupling, interior, ports);
    auto b = pack(retained, ports, ports);
    Allocation l_buffer, t_buffer, b_buffer, lp_buffer, tp_buffer;
    const auto* L = run.upload(l_buffer, a.data(), a.size());
    auto* T = run.upload(t_buffer, t.data(), t.size());
    auto* B = run.upload(b_buffer, b.data(), b.size());
    std::vector<const double*> lower_columns(batches);
    std::vector<double*> rhs_columns(batches);
    for (std::size_t k = 0; k < static_cast<std::size_t>(batches); ++k) {
        lower_columns[k] = L + k * ii;
        rhs_columns[k] = T + k * ip;
    }
    const auto Lp = run.upload(lp_buffer, lower_columns.data(), lower_columns.size());
    const auto Tp = run.upload(tp_buffer, rhs_columns.data(), rhs_columns.size());
    const double one = 1.;
    const double minus_one = -1.;
    run.begin();
    blas_check(cublasDtrsmBatched(handle.get(), CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER,
        CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, interior, ports, &one, Lp, interior, Tp, interior, batches),
        "solve lower interior factor with cuBLAS");
    blas_check(cublasDgemmStridedBatched(handle.get(), CUBLAS_OP_T, CUBLAS_OP_N, ports, ports, interior,
        &minus_one, T, interior, ip, T, interior, ip, &one, B, ports, pp, batches),
        "assemble detached Schur block with cuBLAS");
    const double ms = run.complete(B, b.data(), b.size());
    for (std::size_t batch = 0; batch < static_cast<std::size_t>(batches); ++batch) {
        for (std::int32_t i = 0; i < ports; ++i) {
            for (std::int32_t j = 0; j < ports; ++j) {
                reduced[batch * pp + static_cast<std::size_t>(i) * ports + j] =
                    b[batch * pp + static_cast<std::size_t>(j) * ports + i];
            }
        }
    }
    return ms;
}
}  // namespace amhf
