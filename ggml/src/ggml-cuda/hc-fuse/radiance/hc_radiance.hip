// hc_radiance.hip -- GGML_OP_HC_READ_DOWN / _MIX prefill through radiance's PF2 HC kernels.
// Kernels: r4d_hc_bf16.hip (verbatim, included below so its anonymous-namespace kernels are visible).
// Built only with GGML_HIP_R4D_HC (gfx1201). Called from ../hc-fuse.cu under WP_HC_FUSE_IMPL=radiance.
//
// hc_pf2_launch in r4d_hc_bf16.hip runs prologue, down, reduce and up in one go. The two graph ops
// split it: READ_DOWN runs prologue, down and reduce; READ_MIX runs its own scale prologue, the up
// product and mix. Same kernels, same arguments, same order as hc_pf2_launch.
//
// Numerics kept from radiance: h is bf16 (the residual is rounded), the inject output is
// 2*sigmoid((1/hc) acc) in bf16, and x is bf16 before the f32 store. wadd is 0: our norm weights
// already carry the (1 + w) fold.
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

#include "r4d_hc_bf16.hip"

namespace hc_rad {

constexpr long kAlign = 256;
constexpr int  kBlk   = 256;

inline size_t up256(size_t x) { return (x + kAlign - 1) / kAlign * kAlign; }
inline unsigned grid_for(long tot) { return (unsigned)((tot + kBlk - 1) / kBlk); }
inline long    ntiles(long lr, long hc) { return (lr + hc + 15) / 16; }

// Device decode of canonical ML8_FP8 blocks (34 B: fp16 scale, 32 e4m3 codes) to bf16, element order kept.
__device__ __forceinline__ float f16_to_f(uint32_t h) {
    const int  s = (int)(h >> 15), e = (int)((h >> 10) & 31u), m = (int)(h & 1023u);
    float v;
    if (e == 0)       v = ldexpf((float)m, -24);
    else if (e == 31) v = m ? __builtin_nanf("") : __builtin_inff();
    else              v = ldexpf((float)(m | 1024), e - 25);
    return s ? -v : v;
}
__device__ __forceinline__ float e4m3_to_f(uint32_t b) {
    const int  s = (int)(b >> 7), e = (int)((b >> 3) & 15u), m = (int)(b & 7u);
    float v;
    if (e == 0)                 v = ldexpf((float)m, -9);
    else if (e == 15 && m == 7) v = __builtin_nanf("");
    else                        v = ldexpf((float)(m | 8), e - 10);
    return s ? -v : v;
}

__global__ void decode_ml8_kernel(const uint8_t * __restrict__ canon, long total, unsigned short * __restrict__ out) {
    for (long e = (long)blockIdx.x * blockDim.x + threadIdx.x; e < total; e += (long)gridDim.x * blockDim.x) {
        const uint8_t * blk = canon + (e >> 5) * 34;
        const float sc = f16_to_f((uint32_t)blk[0] | ((uint32_t)blk[1] << 8));
        out[e] = f2bf(e4m3_to_f(blk[2 + (e & 31)]) * sc);
    }
}

// res f32 [n, hc, T] (byte strides nb1 per stream, nb2 per token) -> bf16 [T][hc*n], the layout h has in radiance.
__global__ void h_to_bf16_kernel(const char * __restrict__ res, long nb1, long nb2, long n, long hc, long rows,
                                 unsigned short * __restrict__ out) {
    const long HN = hc * n, tot = rows * HN;
    for (long e = (long)blockIdx.x * blockDim.x + threadIdx.x; e < tot; e += (long)gridDim.x * blockDim.x) {
        const long t = e / HN, k = e - t * HN, c = k / n, i = k - c * n;
        out[e] = f2bf(*(const float *)(res + t * nb2 + c * nb1 + i * 4));
    }
}

// down f32 [lr + hc, T] (token pitch O_d) -> bf16 d [T][lr], the dbuf layout of the up product.
__global__ void d_to_bf16_kernel(const float * __restrict__ down, long O_d, long lr, long rows,
                                 unsigned short * __restrict__ out) {
    const long tot = rows * lr;
    for (long e = (long)blockIdx.x * blockDim.x + threadIdx.x; e < tot; e += (long)gridDim.x * blockDim.x) {
        const long t = e / lr, j = e - t * lr;
        out[e] = f2bf(down[t * O_d + j]);
    }
}

// dbuf [T][lr] (silu d) and inj [T][hc] (2 sigmoid) -> f32 dst [T][lr + hc].
__global__ void read_down_out_kernel(const unsigned short * __restrict__ dbuf, const unsigned short * __restrict__ inj,
                                     long lr, long hc, long rows, float * __restrict__ dst) {
    const long O = lr + hc, tot = rows * O;
    for (long e = (long)blockIdx.x * blockDim.x + threadIdx.x; e < tot; e += (long)gridDim.x * blockDim.x) {
        const long t = e / O, j = e - t * O;
        dst[e] = j < lr ? bf2f(dbuf[t * lr + j]) : bf2f(inj[t * hc + (j - lr)]);
    }
}

__global__ void x_out_kernel(const unsigned short * __restrict__ x, long tot, float * __restrict__ dst) {
    for (long e = (long)blockIdx.x * blockDim.x + threadIdx.x; e < tot; e += (long)gridDim.x * blockDim.x) {
        dst[e] = bf2f(x[e]);
    }
}

struct Layout {
    size_t a = 0, b = 0, c = 0, d = 0, e = 0, f = 0, total = 0;  // offsets, bytes
    int ks = 1;
    long kc = 0;
};

// READ_DOWN scratch: plane (a), h bf16 (b), scales (c), dbuf (d), inj (e), split-K partials (f).
inline Layout down_layout(long rows, long n, long hc, long lr) {
    const long HN = hc * n, ncol = lr + hc, ntt = ntiles(lr, hc);
    const long nrt = (rows + kWideRT - 1) / kWideRT;
    Layout L;
    L.kc = hc_down_kchunk(lr, HN, nrt);
    L.ks = (int)((HN + L.kc - 1) / L.kc);
    size_t off = 0;
    L.a = off; off += up256((size_t)ntt * 16 * HN * 2);
    L.b = off; off += up256((size_t)rows * HN * 2);
    L.c = off; off += up256((size_t)rows * kHcMax * 4);
    L.d = off; off += up256((size_t)rows * lr * 2);
    L.e = off; off += up256((size_t)rows * hc * 2);
    L.f = off; if (L.ks > 1) off += up256((size_t)L.ks * rows * ncol * 4);
    L.total = off;
    return L;
}

// READ_MIX scratch: h bf16 (b), scales (c), d bf16 (d), x bf16 (e).
inline Layout mix_layout(long rows, long n, long hc, long lr) {
    const long HN = hc * n;
    Layout L;
    size_t off = 0;
    L.b = off; off += up256((size_t)rows * HN * 2);
    L.c = off; off += up256((size_t)rows * kHcMax * 4);
    L.d = off; off += up256((size_t)rows * lr * 2);
    L.e = off; off += up256((size_t)rows * n * 2);
    L.total = off;
    return L;
}

}  // namespace hc_rad

// ------------------------------------------------------------------ entry points (see hc-fuse.cuh)

namespace hc_rad {

bool shape_ok(long rows, long n, long hc, long lr) {
    if (rows < kPf2MinRows || hc != 4 || lr <= 0) return false;
    if (n % kThreads != 0 || n % kWideCH != 0) return false;
    if (ntiles(lr, hc) > kPf2MaxNT) return false;
    return hc_down_rt((long long)rows) == kWideRT;
}

size_t down_scratch_bytes(long rows, long n, long hc, long lr) { return down_layout(rows, n, hc, lr).total; }
size_t mix_scratch_bytes(long rows, long n, long hc, long lr) { return mix_layout(rows, n, hc, lr).total; }

bool decode_ml8(hipStream_t s, const uint8_t * canon_dev, long K, long N, uint16_t * out) {
    const long total = K * N;
    hipLaunchKernelGGL(decode_ml8_kernel, dim3(grid_for(total)), dim3(kBlk), 0, s, canon_dev, total, out);
    return hipGetLastError() == hipSuccess;
}

bool read_down(hipStream_t s, char * scratch, const float * res, long nb1, long nb2, const float * nw,
               long n, long hc, long rows, long lr, float eps,
               const uint16_t * wd, const uint16_t * wi, float * dst) {
    const long HN = hc * n, ncol = lr + hc, ntt = ntiles(lr, hc);
    const Layout L = down_layout(rows, n, hc, lr);
    uint16_t * hbf  = (uint16_t *)(scratch + L.b);
    float *    scale = (float *)(scratch + L.c);
    uint16_t * dbuf = (uint16_t *)(scratch + L.d);
    uint16_t * inj  = (uint16_t *)(scratch + L.e);
    uint4 *    plane = (uint4 *)(scratch + L.a);
    float *    part = L.ks > 1 ? (float *)(scratch + L.f) : nullptr;

    hipLaunchKernelGGL(h_to_bf16_kernel, dim3(grid_for(rows * HN)), dim3(kBlk), 0, s,
                       (const char *)res, nb1, nb2, n, hc, rows, hbf);

    // prologue: norm scales (nnb blocks) and the down product's plane (ndec blocks), as hc_pf2_launch
    const long nnb  = (rows * hc + kWaves - 1) / kWaves;
    long       ndec = (ntt * (HN / 16) * kWave + kThreads - 1) / kThreads;
    if (ndec > 512) ndec = 512;
    hipLaunchKernelGGL(hc_pf2_prep_kernel, dim3((unsigned)(nnb + ndec)), dim3(kThreads), 0, s,
                       hbf, scale, rows, n, (int)hc, HN, eps, nnb, (const void *)wd, HN, false, wi,
                       (const unsigned char *)nullptr, 0L, plane, (unsigned short *)nullptr, lr, ncol, ntt);

    hipLaunchKernelGGL(hc_down_pf2_kernel,
                       dim3((unsigned)((rows + kPf2RT - 1) / kPf2RT), (unsigned)L.ks), dim3(kThreads), 0, s,
                       hbf, nw, (const uint4 *)plane, (const float *)scale, dbuf, inj, part,
                       rows, n, (int)hc, lr, ncol, ntt, HN, hc, (long)L.kc, 0.0f);

    if (L.ks > 1) {
        hipLaunchKernelGGL(hc_down_reduce_kernel, dim3(grid_for(rows * ncol)), dim3(kThreads), 0, s,
                           (const float *)part, dbuf, inj, rows, lr, ncol, (long)hc, L.ks, 1.0f / (float)hc);
    }

    hipLaunchKernelGGL(read_down_out_kernel, dim3(grid_for(rows * (lr + hc))), dim3(kBlk), 0, s,
                       (const uint16_t *)dbuf, (const uint16_t *)inj, lr, (long)hc, rows, dst);
    return hipGetLastError() == hipSuccess;
}

bool read_mix(hipStream_t s, char * scratch, const float * down, long O_d, const float * res, long nb1, long nb2,
              const float * nw, long n, long hc, long rows, long lr, float eps,
              const uint16_t * wu, float * dst) {
    const long HN = hc * n, ncol = lr + hc;
    const Layout L = mix_layout(rows, n, hc, lr);
    uint16_t * hbf  = (uint16_t *)(scratch + L.b);
    float *    scale = (float *)(scratch + L.c);
    uint16_t * dbuf = (uint16_t *)(scratch + L.d);
    uint16_t * x    = (uint16_t *)(scratch + L.e);

    hipLaunchKernelGGL(h_to_bf16_kernel, dim3(grid_for(rows * HN)), dim3(kBlk), 0, s,
                       (const char *)res, nb1, nb2, n, hc, rows, hbf);
    hipLaunchKernelGGL(d_to_bf16_kernel, dim3(grid_for(rows * lr)), dim3(kBlk), 0, s,
                       down, O_d, lr, rows, dbuf);

    // scale-only prologue: the grid is the nnb scale blocks, so the plane branch never runs
    const long nnb = (rows * hc + kWaves - 1) / kWaves;
    hipLaunchKernelGGL(hc_pf2_prep_kernel, dim3((unsigned)nnb), dim3(kThreads), 0, s,
                       hbf, scale, rows, n, (int)hc, HN, eps, nnb, (const void *)nullptr, 0L, false,
                       (const unsigned short *)nullptr, (const unsigned char *)nullptr, 0L,
                       (uint4 *)nullptr, (unsigned short *)nullptr, lr, ncol, 0L);

    hipLaunchKernelGGL((hc_up_mix_wide_kernel<4, false, kPf2UpRT>),
                       dim3((unsigned)(n / kWideCH), (unsigned)((rows + kPf2UpRT - 1) / kPf2UpRT)),
                       dim3(kThreads), 0, s, (const void *)wu, lr, (const unsigned short *)dbuf, hbf, nw,
                       (const float *)scale, x, rows, n, lr, HN, n, 0.0f);

    hipLaunchKernelGGL(x_out_kernel, dim3(grid_for(rows * n)), dim3(kBlk), 0, s,
                       (const uint16_t *)x, rows * n, dst);
    return hipGetLastError() == hipSuccess;
}

}  // namespace hc_rad
