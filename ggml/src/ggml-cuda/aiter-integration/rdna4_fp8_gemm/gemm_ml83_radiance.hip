// gemm_ml83_radiance.hip - ml8-3 (3 bpw) prefill GEMM for gfx1201.
// See gemm_ml83_radiance.h for the format and API.
//
// Base: gemm_ml84_radiance.hip (radiance atiled WPERM=1 kernel). Changed:
//   - weight staging: 3-bit idx -> 8-entry table via one v_perm per dword
//   - table: T[g][n][8], built by prep (no per-slab LDS table build)
//   - packing: 2-bit lo fields + 1-bit hi fields, 12 bytes per 32 k
// WMMA loop, A tiling, barriers and epilogue are the ml8-4 port's.
//
// STAGING LAYOUT (the fix for the ml8-4 byte-order trap):
//   Output dword q (q=0..7) of a 32-k block holds k = 4q..4q+3 as bytes
//   0..3 (byte i = k 4q+i). Written as-is to sW, so sW[k] = byte k, which
//   is the k-order the WMMA read assumes. There is NO even/odd interleave.
//
// PACKING (per row n, per 32-k block b; prep builds it):
//   w[h] (h=0,1) bit (8i + 2s) = lo2 of k = 16h + 4s + i  (s = 0..3)
//   w[2] bit (8i + q)          = hi  of k = 4q + i         (q = 0..7)
// Decode for output dword q:
//   lo = (w[q>>2] >> 2*(q&3)) & 0x03030303
//   hi = ((w[2] >> q) & 0x01010101) << 2
//   idx = lo | hi   (byte i = idx of k = 4q+i, 0..7)
//   out = v_perm(T1, T0, idx)   -> byte i = T[idx_i]
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1201__)
#error "gemm_ml83_radiance requires gfx1201"
#endif
#include <hip/hip_runtime.h>
#include <stddef.h>
#include <stdint.h>
#include "gemm_ml83_radiance.h"

typedef float floatx8_m3 __attribute__((ext_vector_type(8)));
typedef int int2_m3 __attribute__((ext_vector_type(2)));
typedef unsigned int uint2_m3 __attribute__((ext_vector_type(2)));

#define M3_TM 4
#define M3_WM 4
#define M3_WN 2
#define M3_NTHREADS (M3_WM * M3_WN * 32)
#define M3_BMF (M3_WM * M3_TM * 16)
#define M3_PAD 8
#define M3_TN4_MIN_M 2048

static __device__ __forceinline__ void m3_lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// One staging unit per thread: weight row (tid / NB), 32-k block (tid % NB),
// NB = LBK/32. Covers BNF rows x LBK k with 256 threads.
struct M3Slab {
    uint32_t w0, w1, h;
    uint2_m3 t;
};

template <int LBK>
static __device__ __forceinline__ M3Slab m3_load(const uint32_t* __restrict__ P, const uint8_t* __restrict__ T,
                                                  int N, int K, int n0, int k0, int tid) {
    constexpr int NB = LBK / 32;
    const int r = tid / NB, bl = tid % NB;
    int rc = n0 + r;
    rc = rc < N ? rc : N - 1;
    const int KB = K >> 5;
    const int kb = (k0 >> 5) + bl;
    const int g = (k0 + bl * 32) >> 6;
    const uint32_t* p = P + ((size_t)rc * KB + kb) * 3;
    M3Slab s;
    s.w0 = p[0];
    s.w1 = p[1];
    s.h = p[2];
    s.t = *(const uint2_m3*)(T + ((size_t)g * N + rc) * 8);
    return s;
}

template <int LBK>
static __device__ __forceinline__ void m3_store(unsigned char* sW, const M3Slab& s, int tid) {
    constexpr int NB = LBK / 32;
    constexpr int LWSTR = LBK + M3_PAD;
    const int r = tid / NB, bl = tid % NB;
    unsigned char* dst = sW + r * LWSTR + bl * 32;
    const unsigned int T0 = s.t.x, T1 = s.t.y;
    uint32_t d[8];
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const uint32_t wsel = (q < 4) ? s.w0 : s.w1;
        const uint32_t lo = (wsel >> (2 * (q & 3))) & 0x03030303u;
        const uint32_t hi = ((s.h >> q) & 0x01010101u) << 2;
        d[q] = __builtin_amdgcn_perm(T1, T0, lo | hi);
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint2_m3 v = {d[2 * q], d[2 * q + 1]};
        *(uint2_m3*)(dst + 8 * q) = v;
    }
}

template <int TN>
__global__ __launch_bounds__(M3_NTHREADS) void m3_gemm(
    const unsigned char* __restrict__ AT, const uint32_t* __restrict__ P,
    const uint8_t* __restrict__ T, const float* __restrict__ colscale,
    const float* __restrict__ As, float* __restrict__ C, int M, int N, int K) {
    constexpr int LBK = (TN == 4) ? 64 : 128;
    constexpr int NS = LBK / 16;
    constexpr int LWSTR = LBK + M3_PAD;
    constexpr int BNF_T = M3_WN * TN * 16;
    static_assert(BNF_T * (LBK / 32) == M3_NTHREADS, "one staging unit per thread");
    __shared__ unsigned char sW[BNF_T * LWSTR];

    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wm = wave / M3_WN, wn = wave % M3_WN;
    const int col = lane & 15, kb8 = (lane >> 4) * 8;
    const int m0 = blockIdx.y * M3_BMF, n0 = blockIdx.x * BNF_T;
    const int Mt = (M + 15) >> 4;
    const int ksteps_g = K / 16;

    const unsigned char* abase[M3_TM];
#pragma unroll
    for (int i = 0; i < M3_TM; ++i) {
        int mt = (m0 >> 4) + wm * M3_TM + i;
        mt = mt < Mt - 1 ? mt : Mt - 1;
        abase[i] = AT + (size_t)__builtin_amdgcn_readfirstlane(mt * ksteps_g * 256);
    }
    const unsigned int aoff = lane * 8;

    floatx8_m3 acc[M3_TM][TN];
#pragma unroll
    for (int i = 0; i < M3_TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[i][j][e] = 0.f;

    // Slab k0 is loaded one iteration ahead (nxt) so global latency hides
    // behind the A loads and WMMA of the current slab.
    M3Slab cur = m3_load<LBK>(P, T, N, K, n0, 0, tid);
    for (int k0 = 0; k0 < K; k0 += LBK) {
        M3Slab nxt = cur;
        if (k0 + LBK < K) nxt = m3_load<LBK>(P, T, N, K, n0, k0 + LBK, tid);

        int2_m3 af[M3_TM][NS];
#pragma unroll
        for (int i = 0; i < M3_TM; ++i)
#pragma unroll
            for (int st = 0; st < NS; ++st)
                af[i][st] = *(const int2_m3*)(abase[i] + (aoff + (unsigned int)(k0 * 16) + (unsigned int)(st * 256)));

        m3_store<LBK>(sW, cur, tid);
        m3_lds_barrier();

#pragma unroll
        for (int step = 0; step < NS; ++step) {
            const int kk = step * 16 + kb8;
            int2_m3 wf[TN];
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                const unsigned char* p = &sW[(wn * TN * 16 + j * 16 + col) * LWSTR + kk];
                wf[j][0] = *(const int*)p;
                wf[j][1] = *(const int*)(p + 4);
            }
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int i = 0; i < M3_TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j)
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(af[i][step], wf[j], acc[i][j]);
        }
        m3_lds_barrier();
        cur = nxt;
    }

    // Epilogue: colscale[n] and a_scale[m] applied to the accumulator.
    float rf[TN];
#pragma unroll
    for (int j = 0; j < TN; ++j) {
        const int n = n0 + wn * TN * 16 + j * 16 + col;
        rf[j] = (n < N) ? colscale[n] : 0.f;
    }
    {
        float* __restrict__ Cb = C + (size_t)(m0 + wm * M3_TM * 16) * N;
        const float* __restrict__ Asb = As + m0 + wm * M3_TM * 16;
        const bool full = (m0 + wm * M3_TM * 16 + (M3_TM - 1) * 16 + kb8 + 7 < M) &&
                          (n0 + wn * TN * 16 + (TN - 1) * 16 + col < N);
        if (full) {
#pragma unroll
            for (int i = 0; i < M3_TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j)
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int r = i * 16 + kb8 + e;
                        const int n = n0 + wn * TN * 16 + j * 16 + col;
                        Cb[(size_t)r * N + n] = acc[i][j][e] * rf[j] * Asb[r];
                    }
            return;
        }
    }
#pragma unroll
    for (int i = 0; i < M3_TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + wm * M3_TM * 16 + i * 16 + kb8 + e;
                const int n = n0 + wn * TN * 16 + j * 16 + col;
                if (m < M && n < N) C[(size_t)m * N + n] = acc[i][j][e] * rf[j] * As[m];
            }
}

// Stage-check kernel: same load/store as the GEMM, LDS copied out.
template <int LBK>
__global__ __launch_bounds__(M3_NTHREADS) void m3_stage_dump_kernel(
    const uint32_t* __restrict__ P, const uint8_t* __restrict__ T, int N, int K, int n0, int k0,
    uint8_t* __restrict__ out) {
    constexpr int BNF = 8192 / LBK;
    constexpr int LWSTR = LBK + M3_PAD;
    __shared__ unsigned char sW[BNF * LWSTR];
    const int tid = threadIdx.x;
    const M3Slab s = m3_load<LBK>(P, T, N, K, n0, k0, tid);
    m3_store<LBK>(sW, s, tid);
    __syncthreads();
    for (int i = tid; i < BNF * LBK; i += M3_NTHREADS) out[i] = sW[(i / LBK) * LWSTR + (i % LBK)];
}

// ---------------------------------------------------------------------------
// Prep. colscale matches rdna4_gemm_ml84_radiance_prep, over the 8 centroids.
// T[g][n][c] = e4m3_round(centroid[c] * b_scale_g[g][n] / colscale[n]), same
// formula and clamp as the ml8-4 per-slab table build.
// ---------------------------------------------------------------------------
__global__ void m3_colscale_kernel(const float* __restrict__ b_scale_g, const uint8_t* __restrict__ lut,
                                    float* __restrict__ colscale_out, int N, int G) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    float mx = 0.f;
    for (int g = 0; g < G; ++g) {
        float lut_amax = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            lut_amax = fmaxf(lut_amax, fabsf(__builtin_amdgcn_cvt_f32_fp8((uint32_t)lut[g * 8 + i], 0)));
        mx = fmaxf(mx, b_scale_g[(size_t)g * N + n] * lut_amax);
    }
    const float cs = fmaxf(mx / 448.0f, 1e-12f);
    colscale_out[n] = cs;
    colscale_out[N + n] = 1.0f / (cs > 0.f ? cs : 1.f);
}

__global__ void m3_table_kernel(const float* __restrict__ b_scale_g, const uint8_t* __restrict__ lut,
                                 const float* __restrict__ colscale, uint8_t* __restrict__ T, int N, int G) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= G * N) return;
    const int g = t / N, n = t % N;
    const float s = b_scale_g[(size_t)g * N + n] * colscale[N + n];
    float f[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        const float cent = __builtin_amdgcn_cvt_f32_fp8((uint32_t)lut[g * 8 + c], 0);
        f[c] = fminf(fmaxf(cent * s, -448.f), 448.f);
    }
    uint32_t o0 = __builtin_amdgcn_cvt_pk_fp8_f32(f[0], f[1], 0u, false);
    o0 = __builtin_amdgcn_cvt_pk_fp8_f32(f[2], f[3], o0, true);
    uint32_t o1 = __builtin_amdgcn_cvt_pk_fp8_f32(f[4], f[5], 0u, false);
    o1 = __builtin_amdgcn_cvt_pk_fp8_f32(f[6], f[7], o1, true);
    const uint2_m3 v = {o0, o1};
    *(uint2_m3*)(T + ((size_t)g * N + n) * 8) = v;
}

__global__ void m3_pack_kernel(const uint8_t* __restrict__ B_lo, const uint8_t* __restrict__ B_hi,
                                uint32_t* __restrict__ P, int N, int K) {
    const int KB = K >> 5;
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= N * KB) return;
    const int n = t / KB, b = t % KB;
    const uint8_t* lo = B_lo + (size_t)n * (K / 4) + b * 8;
    const uint8_t* hi = B_hi + (size_t)n * (K / 8) + b * 4;
    uint32_t w0 = 0, w1 = 0, h = 0;
    for (int k = 0; k < 32; ++k) {
        const uint32_t l2 = ((uint32_t)lo[k >> 2] >> (2 * (k & 3))) & 3u;
        const uint32_t h1 = ((uint32_t)hi[k >> 3] >> (k & 7)) & 1u;
        const int i = k & 3, sp = (k >> 2) & 3;
        if (k < 16) w0 |= l2 << (8 * i + 2 * sp);
        else        w1 |= l2 << (8 * i + 2 * sp);
        h |= h1 << (8 * i + (k >> 2));
    }
    uint32_t* out = P + (size_t)t * 3;
    out[0] = w0;
    out[1] = w1;
    out[2] = h;
}

// ---------------------------------------------------------------------------
// Retile A: ported from gemm_ml84_radiance.hip (radp_retile_a_kernel).
// ---------------------------------------------------------------------------
__global__ void m3_retile_a_kernel(const uint8_t* __restrict__ A, uint8_t* __restrict__ AT, int M, int K, int Mt) {
    const int KT = K >> 4;
    const size_t total = (size_t)Mt * (size_t)KT * 32;
    for (size_t tix = (size_t)blockIdx.x * blockDim.x + threadIdx.x; tix < total;
         tix += (size_t)gridDim.x * blockDim.x) {
        const int L = (int)(tix % 32);
        const size_t rest = tix / 32;
        const int kt = (int)(rest % (size_t)KT);
        const int mt = (int)(rest / (size_t)KT);
        const int lrow = L & 15, half = (L >> 4) & 1;
        const int r = mt * 16 + lrow;
        if (r >= M) continue;
        const size_t at_base = ((size_t)mt * KT + kt) * 256 + (size_t)L * 8;
        const size_t a_base = (size_t)r * K + kt * 16 + half * 8;
#pragma unroll
        for (int b = 0; b < 8; ++b) AT[at_base + b] = A[a_base + b];
    }
}

// ---------------------------------------------------------------------------
// Host API
// ---------------------------------------------------------------------------
extern "C" {

size_t rdna4_gemm_ml83_radiance_colscale_floats(int N) {
    return N > 0 ? (size_t)2 * (size_t)N : 0;
}

size_t rdna4_gemm_ml83_radiance_table_bytes(int N, int K) {
    if (N <= 0 || K <= 0) return 0;
    return (size_t)(K / 64) * (size_t)N * 8;
}

size_t rdna4_gemm_ml83_radiance_packed_bytes(int N, int K) {
    if (N <= 0 || K <= 0) return 0;
    return (size_t)N * (size_t)(K / 32) * 12;
}

size_t rdna4_gemm_ml83_radiance_retile_bytes(int M, int K) {
    if (M <= 0 || K <= 0) return 0;
    return (size_t)((M + 15) / 16) * 16 * (size_t)K;
}

bool rdna4_gemm_ml83_radiance_prep(const uint8_t* B_lo, const uint8_t* B_hi,
                                    const uint8_t* lut, const float* b_scale_g,
                                    int N, int K, float* colscale_out,
                                    uint8_t* T_out, uint32_t* B_packed_out,
                                    hipStream_t stream) {
    if (N <= 0 || K <= 0 || (K % 64) != 0 || (N % 16) != 0) return false;
    if (!B_lo || !B_hi || !lut || !b_scale_g || !colscale_out || !T_out || !B_packed_out) return false;
    const int G = K / 64;
    constexpr int TPB = 256;
    m3_colscale_kernel<<<(N + TPB - 1) / TPB, TPB, 0, stream>>>(b_scale_g, lut, colscale_out, N, G);
    m3_table_kernel<<<(G * N + TPB - 1) / TPB, TPB, 0, stream>>>(b_scale_g, lut, colscale_out, T_out, N, G);
    const int NKB = N * (K / 32);
    m3_pack_kernel<<<(NKB + TPB - 1) / TPB, TPB, 0, stream>>>(B_lo, B_hi, B_packed_out, N, K);
    return hipGetLastError() == hipSuccess;
}

bool rdna4_gemm_ml83_radiance_retile_a(int M, int K, const uint8_t* A_rowmajor_fp8,
                                        uint8_t* AT_out, hipStream_t stream) {
    if (M <= 0 || K <= 0 || (K % 128) != 0) return false;
    if (!A_rowmajor_fp8 || !AT_out) return false;
    const int Mt = (M + 15) >> 4;
    const size_t at_bytes = (size_t)Mt * 16 * (size_t)K;
    if (hipMemsetAsync(AT_out, 0, at_bytes, stream) != hipSuccess) return false;
    const int KT = K >> 4;
    const size_t total = (size_t)Mt * (size_t)KT * 32;
    constexpr int TPB = 256;
    const size_t blocks_needed = (total + TPB - 1) / TPB;
    const int blocks = (int)(blocks_needed < 65535u * 8u ? blocks_needed : 65535u * 8u);
    m3_retile_a_kernel<<<blocks, TPB, 0, stream>>>(A_rowmajor_fp8, AT_out, M, K, Mt);
    return hipGetLastError() == hipSuccess;
}

bool rdna4_gemm_ml83_radiance(int M, const void* A_tiled_fp8, const float* a_scale,
                               const uint32_t* B_packed, const uint8_t* T,
                               const float* colscale, float* C_f32,
                               int N, int K, hipStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0 || (N % 16) != 0 || (K % 128) != 0) return false;
    if (!A_tiled_fp8 || !a_scale || !B_packed || !T || !colscale || !C_f32) return false;
    const auto* AT = static_cast<const unsigned char*>(A_tiled_fp8);
    const dim3 block(M3_NTHREADS);
    if (M >= M3_TN4_MIN_M) {
        const dim3 grid((N + 127) / 128, (M + M3_BMF - 1) / M3_BMF);
        hipLaunchKernelGGL((m3_gemm<4>), grid, block, 0, stream, AT, B_packed, T, colscale, a_scale, C_f32, M, N, K);
    } else {
        const dim3 grid((N + 63) / 64, (M + M3_BMF - 1) / M3_BMF);
        hipLaunchKernelGGL((m3_gemm<2>), grid, block, 0, stream, AT, B_packed, T, colscale, a_scale, C_f32, M, N, K);
    }
    return hipGetLastError() == hipSuccess;
}

bool rdna4_gemm_ml83_radiance_stage_dump(int tn, const uint32_t* B_packed, const uint8_t* T,
                                          int N, int K, int n0, int k0,
                                          uint8_t* out, hipStream_t stream) {
    if (N <= 0 || K <= 0 || (K % 128) != 0 || (N % 16) != 0 || !B_packed || !T || !out) return false;
    if (tn == 4) {
        hipLaunchKernelGGL((m3_stage_dump_kernel<64>), dim3(1), dim3(M3_NTHREADS), 0, stream,
                           B_packed, T, N, K, n0, k0, out);
    } else if (tn == 2) {
        hipLaunchKernelGGL((m3_stage_dump_kernel<128>), dim3(1), dim3(M3_NTHREADS), 0, stream,
                           B_packed, T, N, K, n0, k0, out);
    } else {
        return false;
    }
    return hipGetLastError() == hipSuccess;
}

}  // extern "C"
