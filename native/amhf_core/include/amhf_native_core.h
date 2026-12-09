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
typedef struct amhf_fp64_gather_plan amhf_fp64_gather_plan;

typedef struct amhf_fp64_row {
    const double *data;
    uint64_t count;
} amhf_fp64_row;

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

/* Copy one ordered batch of verified, immutable FP64 rows into a contiguous
 * host buffer. The pool persists; the caller thread participates. A plan
 * accepts one in-flight batch. The caller serializes calls and destruction,
 * and owns and retains all nonoverlapping buffers through the call. */
AMHF_NATIVE_API int32_t amhf_fp64_gather_create(int32_t workers, amhf_fp64_gather_plan **output);
AMHF_NATIVE_API int32_t amhf_fp64_gather_copy(
    amhf_fp64_gather_plan *plan, const amhf_fp64_row *rows, uint64_t row_count,
    uint64_t columns, double *output, uint64_t output_count);
AMHF_NATIVE_API void amhf_fp64_gather_destroy(amhf_fp64_gather_plan *plan);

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

/* One detached fixed-support material trial. Buffers are contiguous FP64 in
 * batch, group, coordinate order. No change to old memory is committed. */
AMHF_NATIVE_API int32_t amhf_maxwell_be_trial(
    int32_t batches, int32_t groups, int32_t coordinates,
    const double *old_memory, uint64_t old_count,
    const double *drive, uint64_t drive_count,
    const double *ratios, uint64_t ratio_count,
    double *trial, uint64_t trial_count, int32_t backend, int32_t device,
    uint64_t allocation_limit_bytes, uint64_t device_reserve_bytes, double *elapsed_ms);

AMHF_NATIVE_API int32_t amhf_segment_work(
    const int64_t *offsets, uint64_t offset_count,
    const double *effort, const double *trace, const double *weights, uint64_t component_count,
    double *work, uint64_t work_count, int32_t backend, int32_t device,
    uint64_t allocation_limit_bytes, uint64_t device_reserve_bytes, double *elapsed_ms);

/* The fixed-support quadratic ledger returns stored change, physical loss
 * and endpoint excess for each detached step. Operators use dense row order. */
AMHF_NATIVE_API int32_t amhf_maxwell_work_dense(
    int32_t batches, int32_t groups, int32_t coordinates,
    const double *elastic, uint64_t elastic_count,
    const double *stiffness, uint64_t stiffness_count,
    const double *u0, const double *u1, uint64_t drive_count,
    const double *q0, const double *q1, uint64_t memory_count,
    const double *ratios, uint64_t ratio_count,
    double *ledger, uint64_t ledger_count, int32_t backend, int32_t device,
    uint64_t allocation_limit_bytes, uint64_t device_reserve_bytes, double *elapsed_ms);
/* Detached dense local Schur block B - (L^-1 G)^T (L^-1 G), with prequalified
 * lower-triangular interior factors, and row-major batch buffers. */
AMHF_NATIVE_API int32_t amhf_schur_from_lower(
    int32_t batches, int32_t interior, int32_t ports,
    const double *lower, uint64_t lower_count,
    const double *coupling, uint64_t coupling_count,
    const double *retained, uint64_t retained_count,
    double *reduced, uint64_t reduced_count, int32_t backend, int32_t device,
    uint64_t allocation_limit_bytes, uint64_t device_reserve_bytes, double *elapsed_ms);
/* Chronological affine scan of prescribed time x lane coefficients, with
 * explicit carry and full state readback. CUDA uses grouped FP64 mantissas
 * with a wider exponent and requires normal finite computed states or zero.
 * Leading identities retain the initial bits. CUDA reports unavailable for
 * computed subnormal or out-of-range states and cancellation involving an
 * out-of-range term; the serial CPU path remains available. */
AMHF_NATIVE_API int32_t amhf_affine_prefix(
    int32_t steps, int32_t lanes, const double *a, const double *b, uint64_t coefficient_count,
    const double *initial, uint64_t initial_count, double *states, uint64_t state_count,
    int32_t backend, int32_t device, uint64_t allocation_limit_bytes, uint64_t device_reserve_bytes,
    double *elapsed_ms);
#ifdef __cplusplus
}
#endif
