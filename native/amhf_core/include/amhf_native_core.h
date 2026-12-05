#pragma once

#include <stdint.h>

#if defined(_WIN32) && defined(AMHF_NATIVE_BUILD)
#define AMHF_NATIVE_API __declspec(dllexport)
#elif defined(_WIN32)
#define AMHF_NATIVE_API __declspec(dllimport)
#else
#define AMHF_NATIVE_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct amhf_csr_plan amhf_csr_plan;

enum amhf_status {
    AMHF_OK = 0,
    AMHF_INVALID_ARGUMENT = 1,
    AMHF_UNAVAILABLE = 2,
    AMHF_BACKEND_ERROR = 3
};

enum amhf_backend {
    AMHF_CPU_REFERENCE = 0,
    AMHF_CUDA_SPMM = 1,
    AMHF_CUDA_INDEPENDENT_SPMV = 2
};

enum amhf_layout {
    AMHF_ROW_MAJOR = 0,
    AMHF_COLUMN_MAJOR = 1
};

typedef struct amhf_runtime_info {
    int32_t abi_version;
    int32_t cuda_enabled;
    int32_t cuda_runtime;
    int32_t cuda_driver;
    int32_t device_major;
    int32_t device_minor;
    int32_t cusparse_version;
} amhf_runtime_info;

/* Arrays and results are host FP64 buffers. Calls are synchronous. The
 * caller owns the buffers, supplies their actual lengths, and serializes
 * access to each plan. A plan owns an immutable CSR copy and fixed RHS layout. */
AMHF_NATIVE_API int32_t amhf_abi_version(void);
AMHF_NATIVE_API const char *amhf_last_error(void);
AMHF_NATIVE_API int32_t amhf_query_runtime(int32_t backend, int32_t device, amhf_runtime_info *info);
AMHF_NATIVE_API int32_t amhf_cuda_probe(int32_t device, int32_t *binary_version, double *value);

AMHF_NATIVE_API int32_t amhf_csr_create(
    int32_t rows, int32_t columns, int32_t nonzeros,
    const int32_t *pointers, uint64_t pointer_count,
    const int32_t *indices, uint64_t index_count,
    const double *values, uint64_t value_count,
    int32_t rhs_width, int32_t layout, int32_t backend, int32_t device,
    uint64_t allocation_limit_bytes, uint64_t device_reserve_bytes, amhf_csr_plan **output);
AMHF_NATIVE_API void amhf_csr_destroy(amhf_csr_plan *plan);

AMHF_NATIVE_API int32_t amhf_csr_upload(amhf_csr_plan *plan, const double *rhs, uint64_t count);
AMHF_NATIVE_API int32_t amhf_csr_execute(amhf_csr_plan *plan, int32_t repetitions, double *elapsed_ms);
AMHF_NATIVE_API int32_t amhf_csr_download(amhf_csr_plan *plan, double *result, uint64_t count);
AMHF_NATIVE_API int32_t amhf_csr_resident_bytes(amhf_csr_plan *plan, uint64_t *bytes);

#ifdef __cplusplus
}
#endif
