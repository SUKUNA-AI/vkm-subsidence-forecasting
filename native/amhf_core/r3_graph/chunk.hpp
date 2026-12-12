#pragma once

#include <ATen/core/Tensor.h>
#include <cmath>
#include <cstdint>

namespace r3_graph {
using Index = std::int64_t;
using Tensor = at::Tensor;
void check(const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&);
void cuda_chunk(Tensor, const Tensor&, const Tensor&, const Tensor&, const Tensor&);

#ifdef __CUDACC__
#define GRAPH_INLINE __host__ __device__ __forceinline__
#else
#define GRAPH_INLINE inline
#endif

// One lane owns one (output row, channel). No zero padding, no FMA,
// no cross-row or cross-thread accumulation. Indices belong to the
// validated, coalesced, immutable plan, never to the dense input.
template<class T>
struct Chunk {
    T* output;
    const T* rhs;
    const Index* rows;
    const Index* columns;
    const T* weights;
    Index out_rows, in_rows, pitch, step, width, degree;

    GRAPH_INLINE static T add(T l, T r) {
#ifdef __CUDA_ARCH__
        if constexpr (sizeof(T) == 4) return __fadd_rn(l, r);
        else return __dadd_rn(l, r);
#else
        return l + r;
#endif
    }

    GRAPH_INLINE T product(Index k, Index channel) const {
        const Index src = columns[k];
        if (src < 0 || src >= in_rows) return NAN;
        const T x = rhs[src * pitch + channel * step];
#ifdef __CUDA_ARCH__
        if constexpr (sizeof(T) == 4) return __fmul_rn(x, weights[k]);
        else return __dmul_rn(x, weights[k]);
#else
        return x * weights[k];
#endif
    }

    // Aligned subtrees of at most 16 leaves. A missing right child
    // promotes its sibling unchanged, including the sign of a zero.
    template<int span>
    GRAPH_INLINE T tree(Index start, Index channel, Index count) const {
        if constexpr (span == 1) {
            return product(start, channel);
        } else {
            const T left = tree<span / 2>(start, channel, count);
            if (count <= span / 2) return left;
            const T right = tree<span / 2>(start + span / 2, channel, count - span / 2);
            return add(left, right);
        }
    }

    // Finish the same tree above level 4. Each set bit in the number
    // of consumed tiles denotes one complete left subtree at that level.
    GRAPH_INLINE T wide(Index start, Index channel) const {
        T pending[28]; // degree <= INT32_MAX, at most 2^27 tiles
        const unsigned tiles = static_cast<unsigned>((degree + 15) / 16);
        for (unsigned i = 0; i < tiles; ++i) {
            const Index offset = Index(i) * 16;
            T term = tree<16>(start + offset, channel, degree - offset);
            unsigned level = 0;
            for (unsigned bits = i; bits & 1; bits >>= 1, ++level)
                term = add(pending[level], term);
            pending[level] = term;
        }
        // Fold low to high: the incomplete right fringe is always the
        // right operand, never added prematurely to a larger left block.
        unsigned level = 0, bits = tiles;
        while (!(bits & 1)) { bits >>= 1; ++level; }
        T result = pending[level];
        while ((bits >>= 1) != 0) {
            ++level;
            if (bits & 1) result = add(pending[level], result);
        }
        return result;
    }

    template<bool large>
    GRAPH_INLINE void run(Index flat) const {
        const Index i = flat / width, channel = flat % width;
        const Index dest = rows[i];
        if (dest < 0 || dest >= out_rows) return;
        const Index start = i * degree;
        output[dest * width + channel] = large ? wide(start, channel)
                                             : tree<16>(start, channel, degree);
    }
};
#undef GRAPH_INLINE

template<class T>
Chunk<T> arguments(Tensor& out, const Tensor& rhs, const Tensor& rows,
                   const Tensor& columns, const Tensor& weights) {
    return {out.data_ptr<T>(), rhs.const_data_ptr<T>(), rows.const_data_ptr<Index>(),
            columns.const_data_ptr<Index>(), weights.const_data_ptr<T>(), out.size(0),
            rhs.size(0), rhs.stride(0), rhs.stride(1), rhs.size(1), weights.size(1)};
}
}  // namespace r3_graph
