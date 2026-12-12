// Optional isolated CUPTI measurement, never loaded in training.
// Count successful driver submissions, not elapsed GPU kernels or FLOPs.
#include <atomic>
#include <cupti.h>
#include <cupti_driver_cbid.h>
namespace {
std::atomic<long long> kernels{0}, syncs{0};
CUpti_SubscriberHandle subscriber;
using ID = CUpti_CallbackId;
constexpr ID all[] = {
    CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz,
    CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz,
    CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel, CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel_ptsz,
    CUPTI_DRIVER_TRACE_CBID_cuStreamSynchronize, CUPTI_DRIVER_TRACE_CBID_cuStreamSynchronize_ptsz,
    CUPTI_DRIVER_TRACE_CBID_cuCtxSynchronize
};
void CUPTIAPI callback(void *, CUpti_CallbackDomain dom, ID id, const void *payload) {
    auto cb = static_cast<const CUpti_CallbackData *>(payload);
    if (dom != CUPTI_CB_DOMAIN_DRIVER_API || cb->callbackSite != CUPTI_API_EXIT ||
        !cb->functionReturnValue || *static_cast<const CUresult*>(cb->functionReturnValue) != CUDA_SUCCESS)
        return;
    if (id == all[6] || id == all[7] || id == all[8]) ++syncs;
    else ++kernels;
}
}
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif
extern "C" EXPORT int r3_begin() {
    auto rc = cuptiSubscribe(&subscriber, callback, nullptr);
    if (rc != CUPTI_SUCCESS) return int(rc);
    for (auto id : all) {
        rc = cuptiEnableCallback(1, subscriber, CUPTI_CB_DOMAIN_DRIVER_API, id);
        if (rc != CUPTI_SUCCESS) {
            cuptiUnsubscribe(subscriber);
            return int(rc);
        }
    }
    kernels = 0;
    syncs = 0;
    return 0;
}
extern "C" EXPORT int r3_end(long long *counts) {
    auto rc = cuptiUnsubscribe(subscriber);
    counts[0] = kernels.load();
    counts[1] = syncs.load();
    return int(rc);
}
