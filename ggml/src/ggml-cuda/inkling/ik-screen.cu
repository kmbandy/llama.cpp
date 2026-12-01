// ik-screen.cu -- exact screened greedy LM head (IKF_HEAD_SCREEN=1, src/llama-inkling-fast.cpp screen_*).
//
// The ML8 head W[V][K] (e4m3 bytes, then fp16 group scales, rfp.h) has a 4-bit proxy P4 (int4 codes q, group scale s4,
// fp16) and a per-group error bound DM (fp16, rounded up). For a row x (one token) and vocab row v, with
// X_g = sum_{k in g} |x_k| and S_g = (7 s4_g + DM_g) X_g:
//   raw_dense(v) = p(v) + e,   p = sum_g s4_g sum_{k in g} q_k x_k (f32, WMMA f16 over exact codes),
//   |e| <= sum_g DM_g X_g + eps * sum_g S_g,  eps = 2^-IKF_HEAD_SCREEN_EPS (covers x->f16 rounding, f32 accumulation,
//   the dense head's own rounding); the margin 2^-20 (|p| + b) covers f32 rounding of p +- b.
// So raw_dense in [lo, hi]. softcap is monotone (up to ulps; tolerance in ikfs_cand). L[t] = max_v softcap(lo(v)) is a
// lower bound of the true max. Pass B keeps every v with softcap(hi(v)) >= L[t] - tol: a superset of all v whose exact
// softcapped logit equals the max (ties included). The kept pool is re-evaluated exactly by the engine (same dense GEMV
// path on a zero-padded gather of the rows), then ikfs_argmax applies the ikf_argmax rule by vocab index.
//
// Kernels are stream-ordered, host-sync free, fixed grids (graph-capturable); counts live on device.
// Layout: P4 [V][K/2] bytes (element 2j in the low nibble of byte j), S4 / DM [V][K/32] fp16 (bits).

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cmath>

namespace {

constexpr int SCR_RP = 2048;   // exact pool rows per chunk (padded gemv segment, keeps WMMA / ROW modes)
constexpr int SCR_TC = 16;     // tokens per chunk (WMMA N)

typedef _Float16 scr_h8 __attribute__((ext_vector_type(8)));
typedef float    scr_f8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float scr_f16f(uint16_t b) {
    _Float16 h;
    __builtin_memcpy(&h, &b, 2);
    return (float) h;
}
__device__ __forceinline__ uint16_t scr_f16b(_Float16 h) {
    uint16_t b;
    __builtin_memcpy(&b, &h, 2);
    return b;
}
// bits of the smallest f16 >= x (outward rounding upwards); NaN -> quiet NaN
__device__ __forceinline__ uint16_t scr_f16_up(float x) {
    if (x != x) return 0x7e00;
    const _Float16 h = (_Float16) x;
    const uint16_t b = scr_f16b(h);
    if ((float) h >= x) return b;
    if (b & 0x8000) return (b & 0x7fff) == 0 ? (uint16_t) 0x0001 : (uint16_t) (b - 1);
    return (uint16_t) (b + 1);
}
// same expression as ikf_softcap_body (ik-small-body.cuh): cap * tanhf(x / cap)
__device__ __forceinline__ float scr_cap(float x, float cap) { return cap * tanhf(x / cap); }
// order-preserving uint encoding of f32 (atomicMax on encoded values = max on floats)
__device__ __forceinline__ unsigned scr_enc(float f) {
    const unsigned u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ float scr_dec(unsigned e) {
    const unsigned u = (e & 0x80000000u) ? (e & 0x7fffffffu) : ~e;
    return __uint_as_float(u);
}

// ---- build (load time): proxy codes, group scales, error bounds from the ML8 head -------------------------------
__global__ void __launch_bounds__(256) ikfs_build_k(const uint8_t * __restrict__ W, int V, int K, uint8_t * __restrict__ P4,
                                                    uint16_t * __restrict__ S4, uint16_t * __restrict__ DM, unsigned * bad) {
    const int G = K / 32;
    const size_t idx = (size_t) blockIdx.x * 256 + threadIdx.x;
    if (idx >= (size_t) V * G) return;
    const int row = (int) (idx / G), g = (int) (idx % G);
    const uint8_t * wq = W + (size_t) row * K + (size_t) g * 32;
    uint16_t sb;
    __builtin_memcpy(&sb, W + (size_t) V * K + idx * 2, 2);
    const float sc = scr_f16f(sb);
    float w[32];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        w[i] = __builtin_amdgcn_cvt_f32_fp8((int) wq[i], 0) * sc;   // exact: e4m3 * fp16 scale in f32
        amax = fmaxf(amax, fabsf(w[i]));
    }
    const _Float16 s4h = (_Float16) (amax / 7.0f);
    const float s4 = (float) s4h;
    bool bad_g = !(s4 == s4) || __builtin_isinf(s4) || !(amax == amax) || __builtin_isinf(amax);
    float dmax = 0.0f;
    uint8_t nib[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        int q = 0;
        if (s4 > 0.0f) {
            const float r = rintf(w[i] / s4);
            q = (int) fmaxf(-7.0f, fminf(7.0f, r));
        }
        dmax = fmaxf(dmax, fabsf(w[i] - (float) q * s4));   // q * s4 exact in f32
        nib[i] = (uint8_t) (q & 0xF);
    }
    const float dd = dmax * (1.0f + 0x1p-20f);   // f32 rounding margin of the difference
    const uint16_t db = scr_f16_up(dd);
    if ((db & 0x7c00) == 0x7c00) bad_g = true;
    uint8_t * pk = P4 + (size_t) row * (K / 2) + (size_t) g * 16;
    #pragma unroll
    for (int j = 0; j < 16; ++j) pk[j] = (uint8_t) (nib[2 * j] | (nib[2 * j + 1] << 4));
    S4[idx] = scr_f16b(s4h);
    DM[idx] = db;
    if (bad_g) atomicOr(bad, 1u);
}

// ---- per chunk: X sums (NaN marks a non-finite x group), lower-bound init, pool reset -------------------------
// grid: ceil(Tc * G / 256) blocks. XS [Tc][G].
__global__ void __launch_bounds__(256) ikfs_xprep_k(const float * __restrict__ x, int Tc, int K, float * XS, unsigned * lenc,
                                                    int * pool_n, int * ovf_pool, unsigned enc_init) {
    const int G = K / 32;
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx == 0) {
        *pool_n = 0;
        *ovf_pool = 0;
    }
    if (idx < Tc) lenc[idx] = enc_init;
    if (idx >= Tc * G) return;
    const int t = idx / G, g = idx % G;
    const float * xr = x + (size_t) t * K + (size_t) g * 32;
    float s = 0.0f;
    bool fin = true;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        const float v = xr[i];
        fin = fin && __builtin_isfinite(v);
        s += fabsf(v);
    }
    XS[idx] = fin ? s : __uint_as_float(0x7fc00000u);   // NaN: non-finite input, the row is flagged
}

// ---- pass A: proxy GEMV (WMMA f16 over exact codes) + bounds, hi (f16, rounded up), L[t] (atomicMax) ---------
// grid: ceil(V / 128) blocks, 256 threads = 8 waves; wave = 16 vocab rows. Lane l: A row (v0 + l%16) for loads,
// D / B column = token l%16, rows v0 + 8*(l/16) + i for the outputs (wave32 gfx12 operand layout).
__global__ void __launch_bounds__(256) ikfs_proxy_k(const uint8_t * __restrict__ P4, const uint16_t * __restrict__ S4,
                                                    const uint16_t * __restrict__ DM, const float * __restrict__ x,
                                                    const float * __restrict__ XS, int V, int K, int Tc, float cap, float eps,
                                                    uint16_t * __restrict__ HI, unsigned * lenc) {
#if defined(__gfx1201__) || defined(__gfx1200__)
    const int G = K / 32;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int v0 = (blockIdx.x * 8 + wave) * 16;
    if (v0 >= V) return;
    const int hk  = lane >> 4;       // 0 / 1: which 8 of the 16 K values (and output rows) this lane holds
    const int col = lane & 15;       // token
    const int ra  = v0 + col;        // A row of this lane
    const bool va = ra < V;
    const bool vt = col < Tc;
    float p[8], bs[8], ss[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) { p[i] = 0.0f; bs[i] = 0.0f; ss[i] = 0.0f; }
    for (int g = 0; g < G; ++g) {
        scr_f8 acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int kb = g * 32 + h * 16 + 8 * hk;   // first of this lane's 8 K values
            uint32_t nb = 0;
            if (va) __builtin_memcpy(&nb, P4 + (size_t) ra * (K / 2) + kb / 2, 4);
            scr_h8 a, b;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int nib = (int) ((nb >> (4 * j)) & 0xF);
                a[j] = (_Float16) ((nib ^ 8) - 8);
                b[j] = vt ? (_Float16) x[(size_t) col * K + kb + j] : (_Float16) 0.0f;
            }
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, acc);
        }
        const float xs = vt ? XS[col * G + g] : 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = v0 + 8 * hk + i;
            if (row < V && vt) {
                const size_t ix = (size_t) row * G + g;
                const float s4 = scr_f16f(S4[ix]);
                const float dm = scr_f16f(DM[ix]);
                p[i] += s4 * acc[i];          // group scale applied per 32-group, f32
                bs[i] += dm * xs;
                ss[i] += (7.0f * s4 + dm) * xs;
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int row = v0 + 8 * hk + i;
        if (row < V && vt) {
            const float pf = p[i];
            const float bb = bs[i] + eps * ss[i];
            const float mg = 0x1p-20f * (fabsf(pf) + bb);   // f32 rounding of p +- b
            const float lo = pf - bb - mg;
            const float hi = pf + bb + mg;
            HI[(size_t) col * V + row] = scr_f16_up(hi);
            if (lo == lo) atomicMax(&lenc[col], scr_enc(scr_cap(lo, cap)));
        }
    }
#else
    (void) P4; (void) S4; (void) DM; (void) x; (void) XS; (void) V; (void) K; (void) Tc; (void) cap; (void) eps;
    (void) HI; (void) lenc;   // non-RDNA4 builds never run the screen (the engine checks the kernel binding)
#endif
}

// ---- pass B: candidates softcap(hi) >= L - tol, appended to the pool (global per chunk) --------------------------
// grid: (ceil(V / 256), Tc). tol = 4 ulp of max(|L|, 1) (f32 softcap monotonicity slack).
__global__ void __launch_bounds__(256) ikfs_cand_k(const uint16_t * __restrict__ HI, int V, float cap, const unsigned * lenc,
                                                   int * pool_v, int * pool_t, int * pool_n, int * ovf_pool) {
    const int tok = blockIdx.y;
    const int v = blockIdx.x * 256 + threadIdx.x;
    if (v >= V) return;
    const float L = scr_dec(lenc[tok]);
    const float thr = L - 0x1p-21f * fmaxf(fabsf(L), 1.0f);
    const float h = scr_f16f(HI[(size_t) tok * V + v]);
    if (h != h) return;
    if (scr_cap(h, cap) >= thr) {
        const int j = atomicAdd(pool_n, 1);
        if (j < SCR_RP) {
            pool_v[j] = v;
            pool_t[j] = tok;
        } else {
            atomicOr(ovf_pool, 1);
        }
    }
}

// ---- gather the pool rows (ML8 bytes + scales) into a zero-padded ML8 segment of SCR_RP rows -------------------
// grid: SCR_RP blocks. WG: [SCR_RP][K] e4m3, then [SCR_RP][K/32] fp16 scales (rfp.h layout).
__global__ void __launch_bounds__(256) ikfs_gather_k(const uint8_t * __restrict__ W, int V, int K, const int * pool_v,
                                                     const int * pool_n, uint8_t * WG) {
    const int G = K / 32;
    const int j = blockIdx.x;
    const int n = min(*pool_n, SCR_RP);
    uint8_t * dst = WG + (size_t) j * K;
    uint8_t * dsc = WG + (size_t) SCR_RP * K + (size_t) j * G * 2;
    if (j < n) {
        const int v = pool_v[j];
        const uint8_t * src = W + (size_t) v * K;
        const uint8_t * ssc = W + (size_t) V * K + (size_t) v * G * 2;
        for (int i = threadIdx.x; i < K; i += 256) dst[i] = src[i];
        for (int i = threadIdx.x; i < G * 2; i += 256) dsc[i] = ssc[i];
    } else {
        for (int i = threadIdx.x; i < K; i += 256) dst[i] = 0;
        for (int i = threadIdx.x; i < G * 2; i += 256) dsc[i] = 0;
    }
}

// ---- pool argmax on the exact values: softcap of the dense raw logit, ikf_argmax rule by vocab index -----------
// grid: Tc blocks (one per token), 256 threads. YP [Tc][SCR_RP]: raw dense output of pool row j for token t.
// out[t] = argmax (larger wins, ties to the lower index, NaN and -inf never win, none -> 0); ovf[t] = pool overflow or
// a non-finite input (the engine recomputes such rows exactly on the host side, see screen_fixup).
__global__ void __launch_bounds__(256) ikfs_argmax_k(const float * __restrict__ YP, float cap, const int * pool_v,
                                                     const int * pool_t, const int * pool_n, const int * ovf_pool,
                                                     const float * XS, int G, int * out, int * ovf) {
    __shared__ float sv[256];
    __shared__ int   si[256];
    const int tok = blockIdx.x, t = threadIdx.x;
    const int n = min(*pool_n, SCR_RP);
    float best = -__builtin_inff();
    int bi = 0x7fffffff;
    for (int j = t; j < n; j += 256) {
        if (pool_t[j] != tok) continue;
        const float val = scr_cap(YP[(size_t) tok * SCR_RP + j], cap);
        const int v = pool_v[j];
        if (val == val && val > -__builtin_inff() && (val > best || (val == best && v < bi))) {
            best = val;
            bi = v;
        }
    }
    sv[t] = best;
    si[t] = bi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (t < s) {
            const float ov = sv[t + s];
            const int   oi = si[t + s];
            if (ov > sv[t] || (ov == sv[t] && oi < si[t])) {
                sv[t] = ov;
                si[t] = oi;
            }
        }
        __syncthreads();
    }
    if (t == 0) {
        out[tok] = si[0] == 0x7fffffff ? 0 : si[0];
        int nan_x = 0;
        for (int g = 0; g < G; ++g) {
            const float s = XS[tok * G + g];
            if (s != s) nan_x = 1;
        }
        ovf[tok] = (*ovf_pool != 0 || *pool_n > SCR_RP || nan_x) ? 1 : 0;
    }
}

} // namespace

// ---- host wrappers (exported through IKF_PROC; bound by llama-inkling-fast.cpp) ------------------------------------
extern "C" {

int ikfs_rp(void) { return SCR_RP; }
int ikfs_tc(void) { return SCR_TC; }

// build P4 / S4 / DM from the ML8 head W (rows V, K). bad: device word, set to 1 on a non-finite scale or bound.
bool ikfs_build(const void * W, int V, int K, void * P4, void * S4, void * DM, unsigned * bad, hipStream_t st) {
    if (V <= 0 || K <= 0 || K % 32 != 0 || !W || !P4 || !S4 || !DM || !bad) return false;
    const size_t nb = (size_t) V * (K / 32);
    const unsigned blocks = (unsigned) ((nb + 255) / 256);
    hipLaunchKernelGGL(ikfs_build_k, dim3(blocks), dim3(256), 0, st, (const uint8_t *) W, V, K, (uint8_t *) P4,
                       (uint16_t *) S4, (uint16_t *) DM, bad);
    return hipGetLastError() == hipSuccess;
}

// one chunk of Tc <= SCR_TC rows of x [Tc][K] f32: XS sums, lenc reset, pool reset
bool ikfs_xprep(const float * x, int Tc, int K, float * XS, unsigned * lenc, int * pool_n, int * ovf_pool, hipStream_t st) {
    if (Tc < 1 || Tc > SCR_TC || K % 32 != 0 || !x || !XS || !lenc || !pool_n || !ovf_pool) return false;
    const int G = K / 32;
    const unsigned enc_init = 0x007fffffu;   // scr_enc(-inf)
    const int work = Tc * G > SCR_TC ? Tc * G : SCR_TC;
    hipLaunchKernelGGL(ikfs_xprep_k, dim3((unsigned) ((work + 255) / 256)), dim3(256), 0, st, x, Tc, K, XS, lenc, pool_n,
                       ovf_pool, enc_init);
    return hipGetLastError() == hipSuccess;
}

// pass A over all V rows for Tc tokens: hi (f16, [Tc][V]) and lenc (max softcap(lo) per token)
bool ikfs_proxy(const void * P4, const void * S4, const void * DM, const float * x, const float * XS, int V, int K, int Tc,
                float cap, float eps, void * HI, unsigned * lenc, hipStream_t st) {
    if (V <= 0 || K % 32 != 0 || Tc < 1 || Tc > SCR_TC || !P4 || !S4 || !DM || !x || !XS || !HI || !lenc) return false;
    const unsigned blocks = (unsigned) ((V + 127) / 128);
    hipLaunchKernelGGL(ikfs_proxy_k, dim3(blocks), dim3(256), 0, st, (const uint8_t *) P4, (const uint16_t *) S4,
                       (const uint16_t *) DM, x, XS, V, K, Tc, cap, eps, (uint16_t *) HI, lenc);
    return hipGetLastError() == hipSuccess;
}

// pass B: candidates into the pool (pool_v / pool_t, count pool_n, overflow ovf_pool)
bool ikfs_cand(const void * HI, int V, int Tc, float cap, const unsigned * lenc, int * pool_v, int * pool_t, int * pool_n,
               int * ovf_pool, hipStream_t st) {
    if (V <= 0 || Tc < 1 || Tc > SCR_TC || !HI || !lenc || !pool_v || !pool_t || !pool_n || !ovf_pool) return false;
    hipLaunchKernelGGL(ikfs_cand_k, dim3((unsigned) ((V + 255) / 256), (unsigned) Tc), dim3(256), 0, st, (const uint16_t *) HI,
                       V, cap, lenc, pool_v, pool_t, pool_n, ovf_pool);
    return hipGetLastError() == hipSuccess;
}

// gather the pool rows into WG (ML8 segment of SCR_RP rows)
bool ikfs_gather(const void * W, int V, int K, const int * pool_v, const int * pool_n, void * WG, hipStream_t st) {
    if (V <= 0 || K % 32 != 0 || !W || !pool_v || !pool_n || !WG) return false;
    hipLaunchKernelGGL(ikfs_gather_k, dim3(SCR_RP), dim3(256), 0, st, (const uint8_t *) W, V, K, pool_v, pool_n, (uint8_t *) WG);
    return hipGetLastError() == hipSuccess;
}

// exact pool argmax for Tc tokens: YP [Tc][SCR_RP] (the gemv output on the gathered rows)
bool ikfs_argmax(const float * YP, int Tc, float cap, const int * pool_v, const int * pool_t, const int * pool_n,
                 const int * ovf_pool, const float * XS, int K, int * out, int * ovf, hipStream_t st) {
    if (Tc < 1 || Tc > SCR_TC || K % 32 != 0 || !YP || !pool_v || !pool_t || !pool_n || !ovf_pool || !XS || !out || !ovf) return false;
    hipLaunchKernelGGL(ikfs_argmax_k, dim3((unsigned) Tc), dim3(256), 0, st, YP, cap, pool_v, pool_t, pool_n, ovf_pool, XS,
                       K / 32, out, ovf);
    return hipGetLastError() == hipSuccess;
}

} // extern "C"
