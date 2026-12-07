#pragma once

#include <ATen/core/Tensor.h>

#include <initializer_list>

namespace amhf {

void resident_fp64(const at::Tensor& tensor, const at::Tensor& anchor);
void check_residual(const at::Tensor& residual, const at::Tensor& order,
                    const at::Tensor& lift, const at::Tensor& inverse_root);
void check_owner_mean(const at::Tensor& values, const at::Tensor& active,
                      const at::Tensor& offsets, const at::Tensor& order, const at::Tensor& owners);
void check_owner_backward(const at::Tensor& gradient, const at::Tensor& active,
                          const at::Tensor& owners, const at::Tensor& counts, at::ScalarType dtype);
void check_be(const at::Tensor& old, const at::Tensor& drive, const at::Tensor& ratios);

void check_affine(const at::Tensor& a, const at::Tensor& b, const at::Tensor& initial);

void check_work(const at::Tensor& elastic, const at::Tensor& stiffness, const at::Tensor& u0,
                const at::Tensor& u1, const at::Tensor& q0, const at::Tensor& q1, const at::Tensor& ratios);

#ifdef AMHF_NATIVE_HAS_CUB_SCAN
std::tuple<at::Tensor, at::Tensor> affine_resident_cuda(
    const at::Tensor&, const at::Tensor&, const at::Tensor&);
#endif

#ifdef AMHF_NATIVE_HAS_CUDA
void record_resident_inputs(const c10::Device& device, std::initializer_list<at::Tensor> inputs);
at::Tensor be_resident_cuda(const at::Tensor&, const at::Tensor&, const at::Tensor&);
std::tuple<at::Tensor, at::Tensor, at::Tensor> prepare_residual_cuda(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&);
std::tuple<at::Tensor, at::Tensor> owner_mean_cuda(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&);
at::Tensor owner_mean_backward_cuda(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, at::ScalarType);
at::Tensor work_resident_cuda(const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
                              const at::Tensor&, const at::Tensor&, const at::Tensor&);
#endif

#ifdef AMHF_NATIVE_HAS_CUTE
at::Tensor cute_port_cuda(const at::Tensor&, const at::Tensor&, const at::Tensor&);
#endif

}  // namespace amhf
