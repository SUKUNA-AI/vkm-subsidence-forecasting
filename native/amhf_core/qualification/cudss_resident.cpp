// Reuse the qualified P08 allocator and destruction order without changing its source.
#include "cudss_trial.cpp"

#include <limits>
#include <memory>

namespace {

class DeviceScope {
public:
    explicit DeviceScope(int device) : device_(device) {
        status_ = cudaGetDevice(&previous_);
        if (status_ == cudaSuccess && previous_ != device_) {
            status_ = cudaSetDevice(device_);
        }
    }

    cudaError_t status() const { return status_; }

    cudaError_t restore() {
        if (status_ != cudaSuccess || previous_ == device_ || restored_) {
            return status_;
        }
        restored_ = true;
        return cudaSetDevice(previous_);
    }

    ~DeviceScope() { restore(); }

private:
    int device_{}, previous_{};
    cudaError_t status_{cudaSuccess};
    bool restored_{};
};

struct Resident {
    Resident(int gpu, Report seed) : device(gpu), report(seed), trial(std::make_unique<Trial>(report)) {}
    int device;
    Report report;
    std::unique_ptr<Trial> trial;
    bool usable{};
};

void upload(Trial& t, std::size_t k, const void* src) {
    t.CUDA(cudaMemcpyAsync(t.pointers[k], src, t.bytes[k], cudaMemcpyHostToDevice, t.stream));
}

void read_report(Report* result, Resident& resident) {
    resident.report.peak_requested = resident.trial->budget.peak;
    resident.report.failed_request = resident.trial->budget.failed_request;
    *result = resident.report;
}

}  // namespace

extern "C" __declspec(dllexport) int p10_cudss_resident_version(std::int32_t* version) noexcept {
    if (!version) { return -10; }
    for (auto property : {MAJOR_VERSION, MINOR_VERSION, PATCH_LEVEL}) {
        const auto status = cudssGetProperty(property, version++);
        if (status != CUDSS_STATUS_SUCCESS) { return static_cast<int>(status); }
    }
    return 0;
}

extern "C" __declspec(dllexport) int p10_cudss_resident_create(
    int device, std::int32_t n, std::int32_t nnz, std::int32_t width,
    const std::int32_t* row, const std::int32_t* columns, const double* values,
    std::uint64_t device_cap, std::uint64_t reserve, std::uint64_t host_estimate_cap,
    void** handle, Report* result) noexcept {
    if (!handle || !result || device < 0 || n <= 0 || nnz <= 0 || width <= 0 || !row || !columns ||
        !values || reserve == 0 || device_cap == 0 || host_estimate_cap == 0 ||
        std::numeric_limits<std::size_t>::max() / sizeof(double) / static_cast<std::size_t>(n)
            < static_cast<std::size_t>(width)) {
        return -10;
    }
    *handle = nullptr;
    *result = {};
    DeviceScope device_scope(device);
    if (device_scope.status() != cudaSuccess) {
        result->cuda_status = device_scope.status();
        return -1;
    }

    std::unique_ptr<Resident> resident;
    int outcome = 0;
    try {
        resident = std::make_unique<Resident>(device, *result);
        auto& t = *resident->trial;
        auto& row_stats = resident->report;
        t.budget.limit = device_cap;
        t.budget.reserve = reserve;
        t.DSS(static_cast<cudssStatus_t>(p10_cudss_resident_version(row_stats.version)));
        std::size_t free{}, total{};
        t.CUDA(cudaMemGetInfo(&free, &total));
        if (free < reserve || device_cap > free - reserve) { throw -11; }
        t.CUDA(cudaStreamCreateWithFlags(&t.stream, cudaStreamNonBlocking));
        t.DSS(cudssCreate(&t.handle));
        t.DSS(cudssSetStream(t.handle, t.stream));
        cudssDeviceMemHandler_t handler{};
        handler.ctx = &t.budget;
        handler.device_alloc = allocate;
        handler.device_free = release;
        std::memcpy(handler.name, "amhf-p10-capped", sizeof("amhf-p10-capped"));
        t.DSS(cudssSetDeviceMemHandler(t.handle, &handler));
        t.DSS(cudssConfigCreate(&t.config));
        t.DSS(cudssDataCreate(t.handle, &t.data));

        const auto dense = static_cast<std::size_t>(n) * width * sizeof(double);
        t.bytes = {(static_cast<std::size_t>(n) + 1) * sizeof(std::int32_t),
                   static_cast<std::size_t>(nnz) * sizeof(std::int32_t),
                   static_cast<std::size_t>(nnz) * sizeof(double), dense, dense};
        std::size_t user_bytes = 0;
        for (auto bytes : t.bytes) {
            if (bytes > device_cap - user_bytes) { throw -11; }
            user_bytes += bytes;
        }
        row_stats.stage = 1;
        row_stats.h2d_ms = t.timed([&]{
            for (std::size_t k = 0; k < t.bytes.size(); ++k) {
                t.CUDA(static_cast<cudaError_t>(allocate(&t.budget, &t.pointers[k], t.bytes[k], t.stream)));
            }
            upload(t, 0, row);
            upload(t, 1, columns);
            upload(t, 2, values);
        });
        t.DSS(cudssMatrixCreateCsr(&t.matrix, n, n, nnz, t.pointers[0], nullptr, t.pointers[1],
            t.pointers[2], CUDA_R_32I, CUDA_R_32I, CUDA_R_64F,
            CUDSS_MTYPE_GENERAL, CUDSS_MVIEW_FULL, CUDSS_BASE_ZERO));
        t.DSS(cudssMatrixCreateDn(&t.rhs, n, width, n, t.pointers[3], CUDA_R_64F, CUDSS_LAYOUT_COL_MAJOR));
        t.DSS(cudssMatrixCreateDn(&t.output, n, width, n, t.pointers[4], CUDA_R_64F, CUDSS_LAYOUT_COL_MAJOR));
        row_stats.stage = 2;
        row_stats.analysis_ms = t.phase(CUDSS_PHASE_ANALYSIS);
        std::size_t written{};
        t.DSS(cudssDataGet(t.handle, t.data, CUDSS_DATA_MEMORY_ESTIMATES, row_stats.estimates,
                          sizeof(row_stats.estimates), &written));
        t.CUDA(cudaMemGetInfo(&free, &total));
        row_stats.available_before_factor = free;
        row_stats.stage = 3;
        if (written < 7 * sizeof(std::int64_t) || row_stats.estimates[6] != CUDSS_MEMORY_ESTIMATE_STATE_FINAL ||
            row_stats.estimates[1] < 0 || row_stats.estimates[3] < 0 ||
            static_cast<std::uint64_t>(row_stats.estimates[1]) > device_cap - user_bytes ||
            static_cast<std::uint64_t>(row_stats.estimates[3]) > host_estimate_cap || free < reserve) {
            throw -4;
        }
        row_stats.stage = 4;
        row_stats.factor_ms = t.phase(CUDSS_PHASE_FACTORIZATION);
        resident->usable = true;
    } catch (int status) {
        outcome = status;
    } catch (...) {
        outcome = -100;
    }
    if (resident) {
        if (outcome != 0) {
            resident->trial.reset();
            *result = resident->report;
        } else {
            read_report(result, *resident);
            *handle = resident.release();
        }
    }
    if (device_scope.restore() != cudaSuccess || result->cleanup_errors) { return -12; }
    return outcome;
}

extern "C" __declspec(dllexport) int p10_cudss_resident_solve(
    void* handle, const double* rhs, double* output, Report* result) noexcept {
    if (!handle || !rhs || !output || !result) { return -10; }
    auto& resident = *static_cast<Resident*>(handle);
    if (!resident.usable) { return -5; }
    DeviceScope device_scope(resident.device);
    auto& t = *resident.trial;
    auto& stats = resident.report;
    int outcome = 0;
    try {
        t.CUDA(device_scope.status());
        stats.stage = 5;
        stats.h2d_ms = t.timed([&]{ upload(t, 3, rhs); });
        stats.first_solve_ms = t.phase(CUDSS_PHASE_SOLVE);
        stats.d2h_ms = t.timed([&]{
            t.CUDA(cudaMemcpyAsync(output, t.pointers[4], t.bytes[4], cudaMemcpyDeviceToHost, t.stream));
        });
    } catch (int status) {
        outcome = status;
    } catch (...) {
        outcome = -100;
    }
    if (device_scope.restore() != cudaSuccess) { outcome = -12; }
    resident.usable = outcome == 0;
    read_report(result, resident);
    return outcome;
}

extern "C" __declspec(dllexport) int p10_cudss_resident_refactor(
    void* handle, const double* values, Report* result) noexcept {
    if (!handle || !values || !result) { return -10; }
    auto& resident = *static_cast<Resident*>(handle);
    if (!resident.usable) { return -5; }
    DeviceScope device_scope(resident.device);
    auto& t = *resident.trial;
    auto& stats = resident.report;
    int outcome = 0;
    try {
        t.CUDA(device_scope.status());
        stats.stage = 6;
        stats.second_h2d_ms = t.timed([&]{ upload(t, 2, values); });
        stats.refactor_ms = t.phase(CUDSS_PHASE_REFACTORIZATION);
    } catch (int status) {
        outcome = status;
    } catch (...) {
        outcome = -100;
    }
    if (device_scope.restore() != cudaSuccess) { outcome = -12; }
    resident.usable = outcome == 0;
    read_report(result, resident);
    return outcome;
}

extern "C" __declspec(dllexport) int p10_cudss_resident_close(void* handle, Report* result) noexcept {
    if (!handle || !result) { return -10; }
    std::unique_ptr<Resident> resident(static_cast<Resident*>(handle));
    DeviceScope device_scope(resident->device);
    if (device_scope.status() != cudaSuccess) {
        // The device owner can't be entered. Keep the provider poisoned and
        // leave cleanup to CUDA context teardown.
        *result = resident->report;
        result->cuda_status = device_scope.status();
        resident.release();
        return -12;
    }
    resident->trial.reset();
    *result = resident->report;
    if (device_scope.restore() != cudaSuccess || result->cleanup_errors) { return -12; }
    return 0;
}
