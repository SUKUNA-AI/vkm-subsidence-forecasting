#include "torch_resident.hpp"
#include "amhf_native_core.h"
#include "trial_primitives.hpp"

#include <ATen/Parallel.h>
#include <ATen/Dispatch.h>
#include <ATen/ops/_sparse_mm.h>
#include <ATen/ops/all.h>
#include <ATen/ops/bmm.h>
#include <ATen/ops/diagonal.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/full_like.h>
#include <ATen/ops/gt.h>
#include <ATen/ops/isfinite.h>
#include <ATen/ops/linalg_solve_triangular.h>
#include <ATen/ops/logical_and.h>
#include <ATen/ops/sub.h>
#include <ATen/ops/where.h>
#include <ATen/ops/empty_like.h>
#include <ATen/ops/sparse_csr_tensor.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>

#include <cmath>
#include <algorithm>
#include <limits>
#include <optional>

namespace amhf {

void resident_fp64(const at::Tensor& tensor, const at::Tensor& anchor) {
    TORCH_CHECK(tensor.layout() == at::kStrided && tensor.is_contiguous(),
                "AMHF resident operands require contiguous strided storage");
    TORCH_CHECK(tensor.device() == anchor.device(), "AMHF resident operands require the same device");
    TORCH_CHECK(tensor.scalar_type() == at::kDouble, "AMHF resident operands require FP64");
}

void check_residual(const at::Tensor& residual, const at::Tensor& order,
                    const at::Tensor& lift, const at::Tensor& inverse_root) {
    resident_fp64(residual, residual);
    resident_fp64(lift, residual);
    resident_fp64(inverse_root, residual);
    TORCH_CHECK(order.layout() == at::kStrided && order.is_contiguous()
                && order.device() == residual.device() && order.scalar_type() == at::kLong,
                "AMHF residual addresses require same-device contiguous int64");
    TORCH_CHECK(residual.dim() == 2 && residual.size(1) > 0
                && order.dim() == 1 && order.numel() > 0 && lift.sizes() == order.sizes()
                && inverse_root.sizes() == order.sizes(),
                "AMHF residual preparation needs [batch, native rows] and one work-dual map per canonical row");
    TORCH_CHECK(order.numel() <= std::numeric_limits<std::int32_t>::max()
                && residual.size(0) <= std::numeric_limits<std::int32_t>::max(),
                "AMHF residual preparation exceeds signed int32 batch or canonical row domain");
    TORCH_CHECK(!lift.requires_grad() && !inverse_root.requires_grad(),
                "AMHF lift and physical whitening are immutable");
}

namespace {

bool owner_dtype(at::ScalarType dtype) {
    return dtype == at::kFloat || dtype == at::kBFloat16 || dtype == at::kHalf;
}

void check_owner_inputs(const at::Tensor& values, const at::Tensor& active) {
    constexpr auto capacity = std::numeric_limits<std::int32_t>::max();
    TORCH_CHECK(values.layout() == at::kStrided && values.dim() == 3 && values.size(2) > 0
                && values.size(2) <= capacity && values.size(1) <= capacity
                && active.layout() == at::kStrided && active.dim() == 2 && active.size(0) == values.size(0)
                && active.size(1) <= capacity && active.device() == values.device() && active.scalar_type() == at::kBool,
                "AMHF owner mean needs same-device [batch, rows, width] and a Boolean mask");
}

void check_owner_index(const at::Tensor& t, const at::Tensor& anchor, std::int64_t dim) {
    TORCH_CHECK(t.device() == anchor.device() && t.layout() == at::kStrided && t.is_contiguous()
                && t.dim() == dim && t.scalar_type() == at::kInt,
                "AMHF owner metadata requires contiguous same-device int32");
}

}  // namespace

void check_owner_mean(const at::Tensor& values, const at::Tensor& active,
                      const at::Tensor& offsets, const at::Tensor& order, const at::Tensor& owners) {
    check_owner_inputs(values, active);
    check_owner_index(offsets, values, 1);
    check_owner_index(order, values, 1);
    check_owner_index(owners, values, 1);
    TORCH_CHECK(owner_dtype(values.scalar_type()), "AMHF owner mean encodes FP32, BF16 or FP16 input");
    TORCH_CHECK(active.size(1) == values.size(1) && owners.numel() == values.size(1) && offsets.numel() >= 1
                && offsets.numel() - 1 <= std::numeric_limits<std::int32_t>::max()
                && (order.numel() == 0 || order.numel() == values.size(1)),
                "AMHF owner mean offsets and optional order differ from the input rows");
}

void check_owner_backward(const at::Tensor& gradient, const at::Tensor& active,
                          const at::Tensor& owners, const at::Tensor& counts, at::ScalarType dtype) {
    check_owner_inputs(gradient, active);
    check_owner_index(owners, gradient, 1);
    check_owner_index(counts, gradient, 2);
    TORCH_CHECK(gradient.scalar_type() == at::kFloat && owner_dtype(dtype)
                && owners.numel() == active.size(1)
                && counts.size(0) == gradient.size(0) && counts.size(1) == gradient.size(1),
                "AMHF owner mean backward requires paired FP32 gradient, counts and original owners");
}

void check_be(const at::Tensor& old, const at::Tensor& drive, const at::Tensor& ratios) {
    resident_fp64(old, old);
    resident_fp64(drive, old);
    resident_fp64(ratios, old);
    TORCH_CHECK(old.dim() == 3 && old.size(1) > 0 && old.size(2) > 0,
                "AMHF BE needs [batch, groups, coordinates]");
    TORCH_CHECK(drive.dim() == 2 && drive.size(0) == old.size(0) && drive.size(1) == old.size(2)
                && ratios.dim() == 2 && ratios.size(0) == old.size(0) && ratios.size(1) == old.size(1),
                "AMHF BE drive and ratio dimensions differ from memory");
    TORCH_CHECK(!old.requires_grad() && !drive.requires_grad() && !ratios.requires_grad(),
                "AMHF physical BE trial does not accept autograd operands");
}

void check_affine(const at::Tensor& a, const at::Tensor& b, const at::Tensor& initial) {
    for (const auto& t : {a, b, initial}) {
        resident_fp64(t, a);
        TORCH_CHECK(!t.requires_grad(), "AMHF physical affine scan does not accept autograd operands");
    }
    constexpr auto capacity = std::numeric_limits<std::int32_t>::max();
    TORCH_CHECK(a.dim() == 2 && a.size(0) > 0 && a.size(0) <= capacity
                && a.size(1) > 0 && a.size(1) <= capacity && b.sizes() == a.sizes()
                && initial.dim() == 1 && initial.size(0) == a.size(1),
                "AMHF affine scan requires [steps, lanes] and a matching carry in signed int32 range");
}

void check_work(const at::Tensor& elastic, const at::Tensor& stiffness, const at::Tensor& u0,
                const at::Tensor& u1, const at::Tensor& q0, const at::Tensor& q1, const at::Tensor& ratios) {
    check_be(q0, u1, ratios);
    for (const auto& t : {elastic, stiffness, u0, q1}) {
        resident_fp64(t, q0);
        TORCH_CHECK(!t.requires_grad(), "AMHF physical work does not accept autograd operands");
    }
    const auto g = q0.size(1);
    const auto n = q0.size(2);
    TORCH_CHECK(u0.sizes() == u1.sizes() && q1.sizes() == q0.sizes()
                && elastic.sizes() == at::IntArrayRef({n, n})
                && stiffness.sizes() == at::IntArrayRef({g, n, n}), "AMHF Maxwell work shape mismatch");
}

namespace {

template <typename Scalar>
void owner_mean_cpu_apply(const at::Tensor& values, const at::Tensor& active,
                          const std::int32_t* starts, const std::int32_t* mapped, const bool* mask,
                          float* out, std::int32_t* count, std::int64_t rows, std::int64_t width,
                          std::int64_t groups, const Scalar* source) {
    const auto vs = values.strides();
    const auto ms = active.strides();
    at::parallel_for(0, values.size(0) * groups, 8, [&](std::int64_t begin, std::int64_t end) {
        for (auto k = begin; k < end; ++k) {
            const auto group = k % groups;
            const auto batch = k / groups;
            auto* result = out + k * width;
            std::fill_n(result, width, 0.f);
            std::int32_t used = 0;
            bool valid = starts[group] >= 0 && starts[group] <= starts[group+1] && starts[group+1] <= rows;
            if (valid) {
                for (auto j = starts[group]; j < starts[group+1]; ++j) {
                    const auto row = mapped ? mapped[j] : j;
                    if (row < 0 || row >= rows) {
                        valid = false;
                        break;
                    }
                    if (!mask[batch * ms[0] + row * ms[1]]) {
                        continue;
                    }
                    const auto* entry = source + batch * vs[0] + row * vs[1];
                    for (std::int64_t col = 0; col < width; ++col) {
                        result[col] += static_cast<float>(entry[col * vs[2]]);
                    }
                    ++used;
                }
            }
            count[k] = valid ? used : 0;
            if (!valid) {
                std::fill_n(result, width, std::numeric_limits<float>::quiet_NaN());
            } else if (used > 0) {
                for (std::int64_t col = 0; col < width; ++col) {
                    result[col] /= static_cast<float>(used);
                }
            }
        }
    });
}

std::tuple<at::Tensor, at::Tensor> owner_mean_cpu(
        const at::Tensor& values, const at::Tensor& active, const at::Tensor& offsets, const at::Tensor& order,
        const at::Tensor& owners) {
    check_owner_mean(values, active, offsets, order, owners);
    const auto rows = values.size(1);
    const auto width = values.size(2);
    const auto groups = offsets.numel() - 1;
    auto output = at::empty({values.size(0), groups, width}, values.options().dtype(at::kFloat));
    auto counts = at::empty({values.size(0), groups}, offsets.options());
    const auto* starts = offsets.const_data_ptr<std::int32_t>();
    const auto* mapped = order.numel() == 0 ? nullptr : order.const_data_ptr<std::int32_t>();
    const auto* mask = active.const_data_ptr<bool>();
    auto* out = output.mutable_data_ptr<float>();
    auto* count = counts.mutable_data_ptr<std::int32_t>();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, values.scalar_type(), "amhf_owner_mean_cpu", [&] {
        owner_mean_cpu_apply(values, active, starts, mapped, mask, out, count, rows, width, groups,
                             values.const_data_ptr<scalar_t>());
    });
    return {output, counts};
}

at::Tensor owner_mean_backward_cpu(const at::Tensor& gradient, const at::Tensor& active,
                                   const at::Tensor& owners, const at::Tensor& counts, at::ScalarType dtype) {
    check_owner_backward(gradient, active, owners, counts, dtype);
    const auto rows = active.size(1);
    const auto groups = gradient.size(1);
    const auto width = gradient.size(2);
    const auto gs = gradient.strides();
    const auto ms = active.strides();
    auto answer = at::empty({active.size(0), rows, width}, gradient.options().dtype(dtype));
    const auto* mask = active.const_data_ptr<bool>();
    const auto* map = owners.const_data_ptr<std::int32_t>();
    const auto* count = counts.const_data_ptr<std::int32_t>();
    const auto* grad = gradient.const_data_ptr<float>();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, dtype, "amhf_owner_mean_backward_cpu", [&] {
        auto* out = answer.mutable_data_ptr<scalar_t>();
        at::parallel_for(0, active.size(0) * rows, 128, [&](std::int64_t begin, std::int64_t end) {
            for (auto i = begin; i < end; ++i) {
                const auto row = i % rows;
                const auto batch = i / rows;
                const auto group = map[row];
                const auto n = mask[batch * ms[0] + row * ms[1]] && group >= 0 && group < groups
                               ? count[batch * groups + group] : 0;
                auto* dest = out + i * width;
                if (n <= 0) {
                    std::fill_n(dest, width, static_cast<scalar_t>(0.f));
                } else {
                    const auto* grad_row = grad + batch * gs[0] + group * gs[1];
                    for (std::int64_t col = 0; col < width; ++col) {
                        dest[col] = static_cast<scalar_t>(grad_row[col * gs[2]] / static_cast<float>(n));
                    }
                }
            }
        });
    });
    return answer;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> prepare_residual_cpu(
        const at::Tensor& residual, const at::Tensor& order,
        const at::Tensor& lift, const at::Tensor& inverse_root) {
    check_residual(residual, order, lift, inverse_root);
    const auto rows = residual.size(0);
    const auto cols = residual.size(1);
    const auto width = order.numel();
    auto direction = at::empty({rows, width}, residual.options());
    auto amplitude = at::empty({rows}, residual.options());
    auto valid = at::empty({rows}, residual.options().dtype(at::kBool));
    const auto* rhs = residual.const_data_ptr<double>();
    const auto* p = order.const_data_ptr<std::int64_t>();
    const auto* l = lift.const_data_ptr<double>();
    const auto* d = inverse_root.const_data_ptr<double>();
    auto* out = direction.mutable_data_ptr<double>();
    auto* norm = amplitude.mutable_data_ptr<double>();
    auto* accepted = valid.mutable_data_ptr<bool>();
    const auto nan = std::numeric_limits<double>::quiet_NaN();
    at::parallel_for(0, rows, 1, [&](std::int64_t begin, std::int64_t end) {
        for (auto row = begin; row < end; ++row) {
            double peak = 0.;
            bool good = true;
            auto* values = out + row * width;
            for (std::int64_t col = 0; col < width; ++col) {
                if (p[col] < 0 || p[col] >= cols || !std::isfinite(l[col]) || l[col] == 0.
                        || !std::isfinite(d[col]) || d[col] <= 0.) {
                    good = false;
                    break;
                }
                const auto source = rhs[row * cols + p[col]];
                const auto covector = source * l[col];
                const auto whitened = covector * d[col];
                if (!std::isfinite(whitened) || (source != 0. && covector == 0.)
                        || (covector != 0. && whitened == 0.)) {
                    good = false;
                    break;
                }
                values[col] = whitened;
                peak = std::max(peak, std::abs(whitened));
            }
            double magnitude = 0.;
            if (good && peak > 0.) {
                double squared = 0.;
                for (std::int64_t col = 0; col < width; ++col) {
                    const double scaled = values[col] / peak;
                    squared += scaled * scaled;
                }
                const double scaled_norm = std::sqrt(squared);
                magnitude = peak * scaled_norm;
                good = std::isfinite(magnitude);
                for (std::int64_t col = 0; col < width; ++col) {
                    const double unit = (values[col] / peak) / scaled_norm;
                    good = good && (values[col] == 0. || unit != 0.);
                    values[col] = unit;
                }
            }
            if (!good) {
                std::fill_n(values, width, nan);
            }
            norm[row] = good ? magnitude : nan;
            accepted[row] = good;
        }
    });
    return {direction, amplitude, valid};
}

std::tuple<at::Tensor, at::Tensor> affine_resident_cpu(
        const at::Tensor& a, const at::Tensor& b, const at::Tensor& initial) {
    check_affine(a, b, initial);
    auto result = at::empty_like(a);
    double elapsed{};
    const auto status = amhf_affine_prefix(static_cast<std::int32_t>(a.size(0)),
        static_cast<std::int32_t>(a.size(1)), a.const_data_ptr<double>(), b.const_data_ptr<double>(),
        a.numel(), initial.const_data_ptr<double>(), initial.numel(), result.mutable_data_ptr<double>(),
        result.numel(), AMHF_CPU_REFERENCE, 0, 0, 0, &elapsed);
    if (status != 0) {
        result = at::full_like(result, std::numeric_limits<double>::quiet_NaN());
    }
    return {result, at::all(at::isfinite(result))};
}

at::Tensor work_resident_cpu(const at::Tensor& elastic, const at::Tensor& stiffness, const at::Tensor& u0,
                             const at::Tensor& u1, const at::Tensor& q0, const at::Tensor& q1,
                             const at::Tensor& ratios) {
    check_work(elastic, stiffness, u0, u1, q0, q1, ratios);
    auto result = at::empty({q0.size(0), 3}, q0.options());
    const WorkInput input{elastic.const_data_ptr<double>(), stiffness.const_data_ptr<double>(),
        u0.const_data_ptr<double>(), u1.const_data_ptr<double>(), q0.const_data_ptr<double>(),
        q1.const_data_ptr<double>(), ratios.const_data_ptr<double>(),
        static_cast<std::size_t>(q0.size(1)), static_cast<std::size_t>(q0.size(2))};
    auto* out = result.mutable_data_ptr<double>();
    at::parallel_for(0, q0.size(0), 16, [&](std::int64_t start, std::int64_t end) {
        for (auto k = start; k < end; ++k) {
            if (valid_resident_work(input, k)) {
                maxwell_work_one(input, k, out);
            } else {
                for (auto term = 0; term < 3; ++term) {
                    out[3 * k + term] = std::numeric_limits<double>::quiet_NaN();
                }
            }
        }
    });
    return result;
}

std::tuple<at::Tensor, at::Tensor> schur_affine(
        const at::Tensor& lower, const at::Tensor& coupling, const at::Tensor& retained,
        const at::Tensor& interior_rhs, const at::Tensor& port_rhs) {
    for (const auto& t : {lower, coupling, retained, interior_rhs, port_rhs}) {
        resident_fp64(t, lower);
        TORCH_CHECK(t.dim() == 3 && t.size(0) == lower.size(0), "AMHF Schur batches or dimensions differ");
        TORCH_CHECK(!t.requires_grad(), "AMHF physical Schur trial does not accept autograd operands");
    }
    const auto n = lower.size(1);
    const auto ports = coupling.size(2);
    TORCH_CHECK(n > 0 && ports > 0 && lower.size(2) == n && coupling.size(1) == n
                && retained.size(1) == ports && retained.size(2) == ports
                && interior_rhs.size(1) == n && port_rhs.size(1) == ports
                && interior_rhs.size(2) == port_rhs.size(2), "AMHF Schur dimensions differ");
    const c10::OptionalDeviceGuard guard(lower.device());
#ifdef AMHF_NATIVE_HAS_CUDA
    if (lower.is_cuda()) {
        record_resident_inputs(lower.device(), {lower, coupling, retained, interior_rhs, port_rhs});
    }
#endif
    const auto diagonal = at::diagonal(lower, 0, -2, -1);
    const auto admissible = at::all(at::logical_and(at::isfinite(diagonal), at::gt(diagonal, 0.)), -1)
        .unsqueeze(-1).unsqueeze(-1);
    const auto transform = at::linalg_solve_triangular(lower, coupling, false);
    const auto loaded = at::linalg_solve_triangular(lower, interior_rhs, false);
    const auto left = transform.transpose(-2, -1);
    const auto schur = at::sub(retained, at::bmm(left, transform));
    const auto recovered = at::sub(port_rhs, at::bmm(left, loaded));
    const auto invalid = std::numeric_limits<double>::quiet_NaN();
    return {at::where(admissible, schur, at::full_like(schur, invalid)),
            at::where(admissible, recovered, at::full_like(recovered, invalid))};
}

at::Tensor be_resident_cpu(const at::Tensor& old, const at::Tensor& drive, const at::Tensor& ratios) {
    check_be(old, drive, ratios);
    auto result = at::empty_like(old);
    const auto width = old.size(2);
    const auto batch_stride = old.size(1) * width;
    const auto* q = old.const_data_ptr<double>();
    const auto* u = drive.const_data_ptr<double>();
    const auto* h = ratios.const_data_ptr<double>();
    auto* out = result.mutable_data_ptr<double>();
    at::parallel_for(0, old.numel(), 4096, [&](std::int64_t start, std::int64_t end) {
        for (auto k = start; k < end; ++k) {
            const auto time_ratio = h[k / width];
            const auto strain = u[(k / batch_stride) * width + k % width];
            out[k] = std::isfinite(time_ratio) && time_ratio >= 0. && std::isfinite(q[k])
                    && std::isfinite(strain) ? maxwell_be(q[k], strain, time_ratio)
                    : std::numeric_limits<double>::quiet_NaN();
        }
    });
    return result;
}

void check_csr_inputs(const at::Tensor& crow, const at::Tensor& column, const at::Tensor& values,
                      const at::Tensor& rhs) {
    for (const auto& ids : {crow, column}) {
        TORCH_CHECK(ids.device() == rhs.device() && ids.layout() == at::kStrided
                    && ids.is_contiguous() && ids.dim() == 1 && ids.scalar_type() == at::kInt,
                    "AMHF CSR uses contiguous same-device int32 indices");
    }
    resident_fp64(values, rhs);
    TORCH_CHECK(values.dim() == 1 && values.numel() == column.numel() && crow.numel() >= 1,
                "AMHF CSR component dimensions differ");
    TORCH_CHECK(!values.requires_grad(), "AMHF CSR coefficients are immutable physics inputs");
    constexpr auto capacity = std::numeric_limits<std::int32_t>::max();
    TORCH_CHECK(crow.numel() - 1 <= capacity && column.numel() <= capacity,
                "AMHF CSR index domain exceeds signed int32");
}

at::Tensor csr_apply(const at::Tensor& crow, const at::Tensor& column, const at::Tensor& values,
                     const at::Tensor& rhs, const std::optional<at::Tensor>& adjoint_crow,
                     const std::optional<at::Tensor>& adjoint_column,
                     const std::optional<at::Tensor>& adjoint_values) {
    resident_fp64(rhs, rhs);
    TORCH_CHECK((rhs.dim() == 1 || rhs.dim() == 2) && rhs.size(0) <= std::numeric_limits<std::int32_t>::max(),
                "AMHF CSR RHS needs shape [columns] or [columns, width]");
    check_csr_inputs(crow, column, values, rhs);
    TORCH_CHECK(adjoint_crow.has_value() == adjoint_column.has_value()
                && adjoint_crow.has_value() == adjoint_values.has_value(),
                "AMHF CSR adjoint components must be supplied together");
    if (adjoint_crow) {
        check_csr_inputs(*adjoint_crow, *adjoint_column, *adjoint_values, rhs);
        TORCH_CHECK(adjoint_crow->numel() == rhs.size(0) + 1,
                    "AMHF CSR adjoint shape differs from RHS");
    }
    const c10::OptionalDeviceGuard guard(rhs.device());
#ifdef AMHF_NATIVE_HAS_CUDA
    if (rhs.is_cuda()) {
        record_resident_inputs(rhs.device(), {crow, column, values, rhs});
    }
#endif
    const auto matrix = at::sparse_csr_tensor(crow, column, values,
        {crow.numel() - 1, rhs.size(0)}, values.options().layout(at::kSparseCsr));
    const auto result = at::_sparse_mm(matrix, rhs.dim() == 1 ? rhs.unsqueeze(1) : rhs);
    return rhs.dim() == 1 ? result.squeeze(1) : result;
}

}  // namespace

TORCH_LIBRARY(amhf_native, m) {
    m.def("csr_apply(Tensor crow, Tensor column, Tensor values, Tensor rhs, "
          "Tensor? adjoint_crow=None, Tensor? adjoint_column=None, Tensor? adjoint_values=None) -> Tensor");
    m.def("be_trial(Tensor old, Tensor drive, Tensor ratios) -> Tensor");
    m.def("maxwell_work(Tensor elastic, Tensor stiffness, Tensor u0, Tensor u1, "
          "Tensor q0, Tensor q1, Tensor ratios) -> Tensor");
    m.def("schur_affine(Tensor lower, Tensor coupling, Tensor retained, Tensor interior_rhs, "
          "Tensor port_rhs) -> (Tensor, Tensor)");
    m.def("affine_prefix(Tensor a, Tensor b, Tensor initial) -> (Tensor, Tensor)");
    m.def("prepare_residual(Tensor residual, Tensor order, Tensor lift, Tensor inverse_root)"
          " -> (Tensor, Tensor, Tensor)");
    m.def("owner_mean(Tensor values, Tensor active, Tensor offsets, Tensor order, Tensor owners) -> (Tensor, Tensor)");
    m.def("owner_mean_backward(Tensor gradient, Tensor active, Tensor owners, Tensor counts, ScalarType dtype) -> Tensor");
#ifdef AMHF_NATIVE_HAS_CUTE
    m.def("cute_port_apply(Tensor matrix, Tensor displacement, Tensor affine) -> Tensor");
#endif
}

TORCH_LIBRARY_IMPL(amhf_native, CPU, m) {
    m.impl("csr_apply", csr_apply);
    m.impl("be_trial", be_resident_cpu);
    m.impl("maxwell_work", work_resident_cpu);
    m.impl("schur_affine", schur_affine);
    m.impl("affine_prefix", affine_resident_cpu);
    m.impl("prepare_residual", prepare_residual_cpu);
    m.impl("owner_mean", owner_mean_cpu);
    m.impl("owner_mean_backward", owner_mean_backward_cpu);
}

#ifdef AMHF_NATIVE_HAS_CUDA
TORCH_LIBRARY_IMPL(amhf_native, CUDA, m) {
    m.impl("csr_apply", csr_apply);
    m.impl("be_trial", be_resident_cuda);
    m.impl("maxwell_work", work_resident_cuda);
    m.impl("schur_affine", schur_affine);
    m.impl("prepare_residual", prepare_residual_cuda);
    m.impl("owner_mean", owner_mean_cuda);
    m.impl("owner_mean_backward", owner_mean_backward_cuda);
#ifdef AMHF_NATIVE_HAS_CUB_SCAN
    m.impl("affine_prefix", affine_resident_cuda);
#endif
#ifdef AMHF_NATIVE_HAS_CUTE
    m.impl("cute_port_apply", cute_port_cuda);
#endif
}
#endif

}  // namespace amhf
