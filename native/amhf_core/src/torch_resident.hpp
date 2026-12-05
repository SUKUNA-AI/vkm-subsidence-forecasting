#pragma once

#include <ATen/core/Tensor.h>

#include <initializer_list>

namespace amhf {

void resident_fp64(const at::Tensor& tensor, const at::Tensor& anchor);
void check_be(const at::Tensor& old, const at::Tensor& drive, const at::Tensor& ratios);

void check_work(const at::Tensor& elastic, const at::Tensor& stiffness, const at::Tensor& u0,
                const at::Tensor& u1, const at::Tensor& q0, const at::Tensor& q1, const at::Tensor& ratios);

#ifdef AMHF_NATIVE_HAS_CUDA
void record_resident_inputs(const c10::Device& device, std::initializer_list<at::Tensor> inputs);
at::Tensor be_resident_cuda(const at::Tensor&, const at::Tensor&, const at::Tensor&);
at::Tensor work_resident_cuda(const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
                              const at::Tensor&, const at::Tensor&, const at::Tensor&);
#endif

}  // namespace amhf
