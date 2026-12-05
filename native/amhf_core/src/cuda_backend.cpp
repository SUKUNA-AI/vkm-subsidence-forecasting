#include "core_internal.hpp"
#include "cuda_resources.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <vector>

namespace amhf {
namespace {

using Stream = CudaResource<cudaStream_t, cudaStreamDestroy>;
using Event = CudaResource<cudaEvent_t, cudaEventDestroy>;
using Handle = CudaResource<cusparseHandle_t, cusparseDestroy>;
using Csr = CudaResource<cusparseSpMatDescr_t, cusparseDestroySpMat>;
using DenseMatrix = CudaResource<cusparseDnMatDescr_t, cusparseDestroyDnMat>;
using DenseVector = CudaResource<cusparseDnVecDescr_t, cusparseDestroyDnVec>;
using Allocation = CudaResource<void*, cudaFree>;

struct VectorPair {
    DenseVector rhs, result;
};

class CudaState {
public:
    CudaState() {
        cuda_check(cudaStreamCreateWithFlags(stream.put(), cudaStreamNonBlocking), "create CUDA stream");
        cuda_check(cudaEventCreate(begin.put()), "create CUDA start event");
        cuda_check(cudaEventCreate(end.put()), "create CUDA end event");
        sparse_check(cusparseCreate(handle.put()), "create cuSPARSE handle");
        sparse_check(cusparseSetStream(handle.get(), stream.get()), "bind cuSPARSE stream");
    }

    void allocate(Allocation& allocation, std::size_t size, std::uint64_t budget, std::uint64_t reserve) {
        if (!size) {
            return;
        }
        std::size_t free = 0, total = 0;
        cuda_check(cudaMemGetInfo(&free, &total), "read CUDA allocation headroom");
        if (free < reserve || size > free - reserve || used > budget || size > budget - used) {
            throw Unavailable("CSR plan exceeds live CUDA reserve or allocation limit");
        }
        cuda_check(cudaMalloc(allocation.put(), size), "allocate CSR plan buffer");
        used += size;
    }

    void synchronize() const {
        cuda_check(cudaStreamSynchronize(stream.get()), "synchronize CSR plan stream");
    }

    void copy_in(Allocation& target, const void* values, std::size_t bytes) {
        if (bytes) {
            cuda_check(cudaMemcpyAsync(target.get(), values, bytes, cudaMemcpyHostToDevice, stream.get()),
                "copy host buffer to CSR plan");
        }
    }

    Stream stream;
    Event begin, end;
    Handle handle;
    Allocation offsets, indices, values, input, output, workspace;
    Csr matrix;
    DenseMatrix rhs, result;
    std::vector<std::unique_ptr<VectorPair>> columns;
    std::uint64_t used{};
};

class GpuPlan final : public amhf_csr_plan {
public:
    GpuPlan(const CsrView& csr, std::int32_t width, std::int32_t layout,
            std::int32_t backend, std::int32_t device, std::uint64_t budget, std::uint64_t reserve)
        : amhf_csr_plan(csr.rows, csr.columns, width), device_(device), backend_(backend),
          cuda_(std::make_unique<CudaState>()) {
        auto& s = *cuda_;
        const auto n = static_cast<std::int64_t>(csr.values.size());
        s.allocate(s.offsets, csr.pointers.size_bytes(), budget, reserve);
        s.allocate(s.indices, std::max(csr.indices.size_bytes(), sizeof(std::int32_t)), budget, reserve);
        s.allocate(s.values, std::max(csr.values.size_bytes(), sizeof(double)), budget, reserve);
        s.allocate(s.input, rhs_count * sizeof(double), budget, reserve);
        s.allocate(s.output, result_count * sizeof(double), budget, reserve);
        // Keep external CPU buffers alive until these transfers complete in the C call.
        s.copy_in(s.offsets, csr.pointers.data(), csr.pointers.size_bytes());
        s.copy_in(s.indices, csr.indices.data(), csr.indices.size_bytes());
        s.copy_in(s.values, csr.values.data(), csr.values.size_bytes());
        s.synchronize();
        sparse_check(cusparseCreateCsr(s.matrix.put(), csr.rows, csr.columns, n,
            s.offsets.get(), s.indices.get(), s.values.get(), CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
            CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F), "create exact CSR descriptor");
        std::size_t needed = 0;
        if (backend == AMHF_CUDA_SPMM) {
            const auto order = layout == AMHF_COLUMN_MAJOR ? CUSPARSE_ORDER_COL : CUSPARSE_ORDER_ROW;
            const auto dx = layout == AMHF_COLUMN_MAJOR ? csr.columns : width;
            const auto dy = layout == AMHF_COLUMN_MAJOR ? csr.rows : width;
            sparse_check(cusparseCreateDnMat(s.rhs.put(), csr.columns, width, dx, s.input.get(), CUDA_R_64F, order),
                "create dense CSR RHS descriptor");
            sparse_check(cusparseCreateDnMat(s.result.put(), csr.rows, width, dy, s.output.get(), CUDA_R_64F, order),
                "create dense CSR result descriptor");
            sparse_check(cusparseSpMM_bufferSize(s.handle.get(), CUSPARSE_OPERATION_NON_TRANSPOSE,
                CUSPARSE_OPERATION_NON_TRANSPOSE, &one_, s.matrix.get(), s.rhs.get(), &zero_, s.result.get(),
                CUDA_R_64F, CUSPARSE_SPMM_ALG_DEFAULT, &needed), "plan cuSPARSE SpMM workspace");
        } else {
            auto* inputs = static_cast<double*>(s.input.get());
            auto* outputs = static_cast<double*>(s.output.get());
            for (std::size_t j = 0; j < static_cast<std::size_t>(width); ++j) {
                auto pair = std::make_unique<VectorPair>();
                sparse_check(cusparseCreateDnVec(pair->rhs.put(), csr.columns, inputs + j * csr.columns, CUDA_R_64F),
                    "create independent cuSPARSE RHS descriptor");
                sparse_check(cusparseCreateDnVec(pair->result.put(), csr.rows, outputs + j * csr.rows, CUDA_R_64F),
                    "create independent cuSPARSE result descriptor");
                std::size_t size = 0;
                sparse_check(cusparseSpMV_bufferSize(s.handle.get(), CUSPARSE_OPERATION_NON_TRANSPOSE,
                    &one_, s.matrix.get(), pair->rhs.get(), &zero_, pair->result.get(), CUDA_R_64F,
                    CUSPARSE_SPMV_ALG_DEFAULT, &size), "plan independent cuSPARSE SpMV workspace");
                needed = std::max(needed, size);
                s.columns.push_back(std::move(pair));
            }
        }
        s.allocate(s.workspace, needed, budget, reserve);
    }

    ~GpuPlan() override {
        int previous = device_;
        cudaGetDevice(&previous);
        cudaSetDevice(device_);
        cuda_.reset();
        if (previous != device_) {
            cudaSetDevice(previous);
        }
    }

    void upload(std::span<const double> rhs) override {
        const DeviceScope device(device_);
        cuda_->copy_in(cuda_->input, rhs.data(), rhs.size_bytes());
        cuda_->synchronize();
    }

    double execute(std::int32_t repetitions) override {
        const DeviceScope device(device_);
        auto& s = *cuda_;
        cuda_check(cudaEventRecord(s.begin.get(), s.stream.get()), "record CSR start");
        for (std::int32_t repeat = 0; repeat < repetitions; ++repeat) {
            if (backend_ == AMHF_CUDA_SPMM) {
                sparse_check(cusparseSpMM(s.handle.get(), CUSPARSE_OPERATION_NON_TRANSPOSE,
                    CUSPARSE_OPERATION_NON_TRANSPOSE, &one_, s.matrix.get(), s.rhs.get(), &zero_, s.result.get(),
                    CUDA_R_64F, CUSPARSE_SPMM_ALG_DEFAULT, s.workspace.get()), "execute cuSPARSE SpMM");
            } else {
                for (const auto& pair : s.columns) {
                    sparse_check(cusparseSpMV(s.handle.get(), CUSPARSE_OPERATION_NON_TRANSPOSE, &one_,
                        s.matrix.get(), pair->rhs.get(), &zero_, pair->result.get(), CUDA_R_64F,
                        CUSPARSE_SPMV_ALG_DEFAULT, s.workspace.get()), "execute independent cuSPARSE SpMV");
                }
            }
        }
        cuda_check(cudaEventRecord(s.end.get(), s.stream.get()), "record CSR end");
        cuda_check(cudaEventSynchronize(s.end.get()), "complete CSR action");
        float elapsed = 0.;
        cuda_check(cudaEventElapsedTime(&elapsed, s.begin.get(), s.end.get()), "measure CSR action");
        return elapsed;
    }

    void download(std::span<double> result) override {
        const DeviceScope device(device_);
        cuda_check(cudaMemcpyAsync(result.data(), cuda_->output.get(), result.size_bytes(),
            cudaMemcpyDeviceToHost, cuda_->stream.get()), "copy CSR result to host");
        cuda_->synchronize();
    }

    std::uint64_t resident_bytes() const noexcept override { return cuda_->used; }

private:
    std::int32_t device_;
    std::int32_t backend_;
    std::unique_ptr<CudaState> cuda_;
    double one_ = 1.;
    double zero_ = 0.;
};

}  // namespace

std::unique_ptr<amhf_csr_plan> create_cuda_plan(
    const CsrView &matrix, std::int32_t width, std::int32_t layout, std::int32_t backend,
    std::int32_t device, std::uint64_t allocation_limit, std::uint64_t reserve) {
    if (backend == AMHF_CUDA_INDEPENDENT_SPMV && (layout != AMHF_COLUMN_MAJOR || width > 64)) {
        throw std::invalid_argument("independent CUDA SpMV requires column-major RHS with width at most 64");
    }
    const DeviceScope scope(device);
    return std::make_unique<GpuPlan>(matrix, width, layout, backend, device, allocation_limit, reserve);
}

void cuda_runtime_info(std::int32_t device, amhf_runtime_info& info) {
    const DeviceScope scope(device);
    cudaDeviceProp property{};
    cuda_check(cudaGetDeviceProperties(&property, device), "read CUDA properties");
    cuda_check(cudaRuntimeGetVersion(&info.cuda_runtime), "read CUDA runtime version");
    cuda_check(cudaDriverGetVersion(&info.cuda_driver), "read CUDA driver version");
    Handle handle;
    sparse_check(cusparseCreate(handle.put()), "query cuSPARSE handle");
    sparse_check(cusparseGetVersion(handle.get(), &info.cusparse_version), "read cuSPARSE version");
    info.device_major = property.major;
    info.device_minor = property.minor;
}

}  // namespace amhf
