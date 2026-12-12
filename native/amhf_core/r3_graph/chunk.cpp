#include "chunk.hpp"
#include <ATen/MemoryOverlap.h>
#include <torch/library.h>
#include <cfenv>
#include <climits>

namespace r3_graph {
void check(const Tensor& out, const Tensor& rhs, const Tensor& rows,
           const Tensor& columns, const Tensor& weights) {
    for (const Tensor* t : {&rhs, &rows, &columns, &weights, &out}) {
        TORCH_CHECK(t->device() == rhs.device() && t->layout() == at::kStrided &&
                    !t->is_neg() && (t == &rhs || t->is_contiguous()),
                    "Bad R3 graph storage");
        if (t != &out) at::assert_no_overlap(out, *t);
    }
    TORCH_CHECK((rhs.scalar_type() == at::kDouble || rhs.scalar_type() == at::kFloat) &&
                weights.scalar_type() == rhs.scalar_type() && out.scalar_type() == rhs.scalar_type() &&
                rows.scalar_type() == at::kLong && columns.scalar_type() == at::kLong,
                "Expected FP32 or FP64 data and int64 graph indices");
    TORCH_CHECK(rhs.dim() == 2 && rhs.size(1) > 0 && out.dim() == 2 && out.size(1) == rhs.size(1) &&
                rows.dim() == 1 && rows.numel() > 0 && rows.numel() <= out.size(0) &&
                columns.dim() == 1 && weights.dim() == 3 && weights.size(0) == rows.numel() &&
                weights.size(1) > 0 && weights.size(1) <= INT_MAX && weights.size(2) == 1 &&
                columns.numel() == weights.numel(), "Bad R3 graph chunk shape");
}

void cpu_chunk(Tensor out, const Tensor& rhs, const Tensor& rows,
               const Tensor& columns, const Tensor& weights) {
    check(out, rhs, rows, columns, weights);
    TORCH_CHECK(std::fegetround() == FE_TONEAREST, "Expected round to nearest");
    const Index count = rows.numel() * rhs.size(1);
    auto evaluate = [&](auto chunk) {
        for (Index j = 0; j < count; ++j) {
            if (chunk.degree > 16) chunk.template run<true>(j);
            else chunk.template run<false>(j);
        }
    };
    if (rhs.scalar_type() == at::kDouble) evaluate(arguments<double>(out, rhs, rows, columns, weights));
    else evaluate(arguments<float>(out, rhs, rows, columns, weights));
}

// Private mutation primitive. Only the Python Function owns the destination
// and its autograd version. Each plan row is written exactly once.
TORCH_LIBRARY(amhf_r3_graph, m) {
    m.def("chunk_(Tensor(a!) out, Tensor rhs, Tensor rows, Tensor columns, Tensor weights) -> ()");
}
TORCH_LIBRARY_IMPL(amhf_r3_graph, CPU, m) { m.impl("chunk_", cpu_chunk); }
TORCH_LIBRARY_IMPL(amhf_r3_graph, CUDA, m) { m.impl("chunk_", cuda_chunk); }
}  // namespace r3_graph
