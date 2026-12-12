// Screening only. Inputs are immutable, CSR indices checked by the tensor owner.
#include <cuda_runtime.h>
#include <cmath>
#include <math_constants.h>

namespace {
struct Sum {
    double h = 0., l = 0., mag = 0.;
    __device__ void term(double a, double v) {
        double p = __dmul_rn(a, v);
        double e = __fma_rn(a, v, -p);
        double s = __dadd_rn(h, p);
        double z = s - h;
        l += e + ((h - (s - z)) + (p - z));
        h = s;
        mag = __dadd_ru(mag, fabs(p));
    }
    __device__ bool consistent(double image, double k) const {
        return isfinite(h) && isfinite(l) && isfinite(mag) && isfinite(image)
            && fabs((image - h) - l) <= (k/(1.-2.*k))*mag + k*0x1p-960;
    }
};
__global__ void check(int n, int m, const int *row, const int *col, const double *val,
                      const double *target, const double *anchor, const double *rhs,
                      const double *images, double *out) {
    int t = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (t >= m) return;
    int i = t % n, start = t - i;
    Sum original, shift, remainder, low;
    for (int j = row[i]; j < row[i+1]; ++j) {
        int p = start + col[j];
        double a = val[j], d = anchor[p], u = target[p];
        double h = u - d, z = h - u;
        double l = (u - (h - z)) + (-d - z);
        original.term(a, u);
        shift.term(a, d);
        remainder.term(a, h);
        low.term(a, l);
    }
    double k = (2.*(row[i+1]-row[i])+4.) * 0x1p-52;
    double r = rhs[t];
    if (!(k < .01 && isfinite(r) && original.consistent(images[t], k)
              && shift.consistent(images[m+t], k) && remainder.consistent(images[2*m+t], k))) {
        out[t] = out[t+m] = CUDART_NAN;
        return;
    }
    double h = shift.h + remainder.h;
    double z = h - shift.h;
    double l = (shift.h - (h - z)) + (remainder.h - z);
    double mag = original.mag + shift.mag + remainder.mag + low.mag + fabs(r);
    double budget = __dadd_ru(8.*k*k*mag, k*0x1p-960);
    out[t] = __dadd_ru(fabs((original.h-r) + original.l), budget);
    out[t+m] = __dadd_ru(fabs((h-r) + (l+shift.l+remainder.l+low.h+low.l)), budget);
}
}
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif
extern "C" EXPORT int amhf_r3_closure(int n, int m, const int *row, const int *col, const double *val,
    const double *target, const double *anchor, const double *rhs, const double *images,
    double *out, cudaStream_t stream) {
    if (n <= 0 || m < n || m % n || m > 0x1fffffff) return -1;
    check<<<(m+127)/128,128,0,stream>>>(n,m,row,col,val,target,anchor,rhs,images,out);
    return int(cudaGetLastError());
}
