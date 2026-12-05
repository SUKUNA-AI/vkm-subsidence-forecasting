#include <cuda_runtime_api.h>
#include <cudss.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <mutex>

namespace {

struct Report {
    std::int32_t version[3]{};
    std::int32_t stage{}, cudss_status{}, cuda_status{}, matrix_info{}, cleanup_errors{};
    std::int64_t estimates[16]{};
    std::uint64_t peak_requested{}, peak_pool_reserved{}, available_before_factor{}, failed_request{};
    double h2d_ms{}, analysis_ms{}, factor_ms{}, first_solve_ms{}, reuse_solve_ms[3]{},
           d2h_ms{}, second_h2d_ms{}, refactor_ms{}, refactor_solve_ms{}, second_d2h_ms{};
};

struct Budget {
    std::size_t limit{}, active{}, peak{}, reserve{}, failed_request{};
    std::mutex lock;
};

int allocate(void* context, void** ptr, std::size_t bytes, cudaStream_t stream) {
    (void)stream;
    auto& budget = *static_cast<Budget*>(context);
    std::lock_guard guard(budget.lock);
    *ptr = nullptr;
    if (bytes == 0) {
        return 0;
    }
    if (bytes > budget.limit - budget.active) {
        budget.failed_request = bytes;
        return cudaErrorMemoryAllocation;
    }
    std::size_t free{}, total{};
    if (cudaMemGetInfo(&free, &total) != cudaSuccess || free < budget.reserve || bytes > free - budget.reserve) {
        budget.failed_request = bytes;
        return cudaErrorMemoryAllocation;
    }
    const auto rc = cudaMalloc(ptr, bytes);
    if (rc != cudaSuccess) {
        budget.failed_request = bytes;
    }
    if (rc == cudaSuccess) {
        budget.active += bytes;
        budget.peak = std::max(budget.peak, budget.active);
    }
    return rc;
}

int release(void* context, void* ptr, std::size_t bytes, cudaStream_t stream) {
    if (!ptr) {
        return 0;
    }
    (void)stream;
    auto& budget = *static_cast<Budget*>(context);
    std::lock_guard guard(budget.lock);
    const auto rc = cudaFree(ptr);
    if (rc == cudaSuccess && bytes <= budget.active) {
        budget.active -= bytes;
    }
    return rc;
}

struct Trial {
    explicit Trial(Report& row) : report(row) {}
    Report& report;
    Budget budget;
    cudaStream_t stream{};
    cudssHandle_t handle{};
    cudssConfig_t config{};
    cudssData_t data{};
    cudssMatrix_t matrix{}, output{}, rhs{};
    std::array<void*,5> pointers{};
    std::array<std::size_t,5> bytes{};

    ~Trial() {
        auto check = [&](auto status) { report.cleanup_errors += static_cast<int>(status) != 0; };
        if (stream) { check(cudaStreamSynchronize(stream)); }
        for (auto descriptor : {rhs, output, matrix}) {
            if (descriptor) { check(cudssMatrixDestroy(descriptor)); }
        }
        if (data) { check(cudssDataDestroy(handle, data)); }
        if (config) { check(cudssConfigDestroy(config)); }
        if (handle) { check(cudssDestroy(handle)); }
        if (stream) {
            for (std::size_t k=0; k<pointers.size(); ++k) {
                check(release(&budget, pointers[k], bytes[k], stream));
            }
            check(cudaStreamSynchronize(stream));
        }
        report.peak_requested = budget.peak;
        report.failed_request = budget.failed_request;
        if (stream) { check(cudaStreamDestroy(stream)); }
    }

    void CUDA(cudaError_t status) {
        if (status != cudaSuccess) {
            report.cuda_status = status;
            throw -1;
        }
    }
    void DSS(cudssStatus_t status) {
        if (status != CUDSS_STATUS_SUCCESS) {
            report.cudss_status = status;
            throw -2;
        }
    }

    template<class Op>
    double timed(Op&& op) {
        const auto start = std::chrono::steady_clock::now();
        op();
        CUDA(cudaStreamSynchronize(stream));
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-start).count();
    }

    void check_info() {
        std::size_t written{};
        DSS(cudssDataGet(handle, data, CUDSS_DATA_INFO, &report.matrix_info, sizeof(report.matrix_info), &written));
        if (report.matrix_info != 0) { throw -3; }
    }

    double phase(cudssPhase_t stage) {
        const double elapsed=timed([&]{DSS(cudssExecute(handle, stage, config, data, matrix, output, rhs));});
        check_info();
        return elapsed;
    }
};

}  // namespace

extern "C" __declspec(dllexport) int p08_cudss_trial(
    std::int32_t n, std::int32_t nnz, std::int32_t width, std::int32_t spd_lower,
    const std::int32_t* row, const std::int32_t* columns, const double* values,
    const double* initial_rhs, const double* replacement, const double* replacement_rhs, double* first_result,
    double* second_result, std::uint64_t device_cap, std::uint64_t reserve,
    std::uint64_t host_estimate_cap, Report* result) noexcept {
    if (!result || n<=0 || nnz<=0 || width<=0 || !row || !columns || !values || !initial_rhs || !first_result ||
            ((replacement || replacement_rhs) && !(replacement && replacement_rhs && second_result))) {
        return -10;
    }
    *result = {};
    try {
        Trial t(*result);
        t.budget.limit = device_cap;
        t.budget.reserve = reserve;
        t.DSS(cudssGetProperty(MAJOR_VERSION, result->version));
        t.DSS(cudssGetProperty(MINOR_VERSION, result->version+1));
        t.DSS(cudssGetProperty(PATCH_LEVEL, result->version+2));
        size_t free{}, total{};
        t.CUDA(cudaMemGetInfo(&free, &total));
        if (free < reserve || device_cap > free-reserve) { throw -11; }
        t.CUDA(cudaStreamCreateWithFlags(&t.stream, cudaStreamNonBlocking));
        t.DSS(cudssCreate(&t.handle));
        t.DSS(cudssSetStream(t.handle, t.stream));
        cudssDeviceMemHandler_t handler{};
        handler.ctx=&t.budget;
        handler.device_alloc=allocate;
        handler.device_free=release;
        std::memcpy(handler.name,"amhf-p08-capped",sizeof("amhf-p08-capped"));
        t.DSS(cudssSetDeviceMemHandler(t.handle,&handler));
        t.DSS(cudssConfigCreate(&t.config));
        t.DSS(cudssDataCreate(t.handle,&t.data));
        const auto dense = static_cast<std::size_t>(n)*width*sizeof(double);
        t.bytes={ (static_cast<std::size_t>(n)+1)*sizeof(std::int32_t),
                  static_cast<std::size_t>(nnz)*sizeof(std::int32_t),static_cast<std::size_t>(nnz)*sizeof(double),
                  dense,dense };
        const auto copy=[&](std::size_t k,const void* source) {
            t.CUDA(cudaMemcpyAsync(t.pointers[k],source,t.bytes[k],cudaMemcpyHostToDevice,t.stream));
        };
        result->stage=1;
        result->h2d_ms=t.timed([&]{
            for (std::size_t i=0;i<t.bytes.size();++i) {
                t.CUDA(static_cast<cudaError_t>(allocate(&t.budget,&t.pointers[i],t.bytes[i],t.stream)));
            }
            copy(0,row);
            copy(1,columns);
            copy(2,values);
            copy(3,initial_rhs);
        });
        t.DSS(cudssMatrixCreateCsr(&t.matrix,n,n,nnz,t.pointers[0],nullptr,t.pointers[1],t.pointers[2],
            CUDA_R_32I, CUDA_R_32I, CUDA_R_64F, spd_lower?CUDSS_MTYPE_SPD:CUDSS_MTYPE_GENERAL,
            spd_lower?CUDSS_MVIEW_LOWER:CUDSS_MVIEW_FULL,CUDSS_BASE_ZERO));
        t.DSS(cudssMatrixCreateDn(&t.rhs,n,width,n,t.pointers[3],CUDA_R_64F,CUDSS_LAYOUT_COL_MAJOR));
        t.DSS(cudssMatrixCreateDn(&t.output,n,width,n,t.pointers[4],CUDA_R_64F,CUDSS_LAYOUT_COL_MAJOR));
        result->stage=2;
        result->analysis_ms=t.phase(CUDSS_PHASE_ANALYSIS);
        std::size_t written{};
        t.DSS(cudssDataGet(t.handle,t.data,CUDSS_DATA_MEMORY_ESTIMATES,result->estimates,
                           sizeof(result->estimates),&written));
        t.CUDA(cudaMemGetInfo(&free,&total));
        result->available_before_factor=free;
        std::size_t user_bytes=0;
        for (auto b:t.bytes) { user_bytes+=b; }
        result->stage=3;
        if (written<7*sizeof(std::int64_t) || result->estimates[6]!=CUDSS_MEMORY_ESTIMATE_STATE_FINAL ||
            result->estimates[1]<0 || result->estimates[3]<0 || user_bytes>device_cap ||
            static_cast<std::uint64_t>(result->estimates[1])>device_cap-user_bytes ||
            static_cast<std::uint64_t>(result->estimates[3])>host_estimate_cap || free<reserve) {
            throw -4;
        }
        result->stage=4;
        result->factor_ms=t.phase(CUDSS_PHASE_FACTORIZATION);
        result->stage=5;
        result->first_solve_ms=t.phase(CUDSS_PHASE_SOLVE);
        for (auto& sample:result->reuse_solve_ms) { sample=t.phase(CUDSS_PHASE_SOLVE); }
        result->d2h_ms=t.timed([&]{t.CUDA(cudaMemcpyAsync(first_result,t.pointers[4],dense,
                                                cudaMemcpyDeviceToHost,t.stream));});
        result->stage=6;
        if (replacement) {
            result->second_h2d_ms=t.timed([&]{copy(2,replacement); copy(3,replacement_rhs);});
            result->refactor_ms=t.phase(CUDSS_PHASE_REFACTORIZATION);
            result->stage=7;
            result->refactor_solve_ms=t.phase(CUDSS_PHASE_SOLVE);
            result->second_d2h_ms=t.timed([&]{t.CUDA(cudaMemcpyAsync(second_result,t.pointers[4],dense,
                                                     cudaMemcpyDeviceToHost,t.stream));});
        }
        result->stage=8;
    } catch (int status) {
        return status;
    } catch (...) {
        return -100;
    }
    return result->cleanup_errors ? -12 : 0;
}


