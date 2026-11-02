// gemm_ml83_radiance.hip - ml8-3 (3 bpw) prefill GEMM for gfx1201.
// See gemm_ml83_radiance.h for the format and API.
//
// Base: gemm_ml84_radiance.hip (radiance atiled WPERM=1 kernel). Changed:
//   - weight source: the canonical decode-pack layout (gemm_ml83_decode.h),
//     read directly. No second weight copy is built.
//   - table: T[g][n][8], built by prep (no per-slab LDS table build)
//   - output: fp32 or bf16 (same epilogue as the ml8-4 port)
// WMMA loop, A tiling, barriers and epilogue are the ml8-4 port's.
//
// CANONICAL SOURCE (per gemm_ml83_decode.h): lane record L of tile (g, nt) is
//   B_lo 8 bytes: lo16(s) at bytes 2s,2s+1 (s = 0..3), element i of step s at
//                 bits 2*(i&3) of byte 2s+(i>>2)
//   B_hi 4 bytes: byte s = hi bit of step s, element i at bit i
// where lane L = c*16 + (n&15) (c = k-half) and step s element i is
// k_local = 16s + 8c + i within group g = k/64.
// Each thread stages one (row n, group g, k-half c) unit = 32 weights.
//
// STAGING (the byte-order trap): the LDS row is natural k order (sW[k] = byte
// k), which is what the WMMA B fragment read assumes (lane col = L&15, k =
// 16 step + 8 (L>>4) + i). Per step s, the 8 output bytes go to sW at
// row + gl*64 + 16 s + 8 c, i.e. one uint2 store, no interleave.
//   per step: lo16 = lo record word for s; xa = lo16 & 0xff (i=0..3),
//             xb = lo16 >> 8 (i=4..7); h8 = hi byte s.
//   spread2(x): 4 two-bit fields -> bytes (m3_spread2):
//       u = (x * 0x1001) & 0x000f000f;  spread2 = (u | (u << 6)) & 0x03030303
//       (x*0x1001 = x | x<<12 with no carries; u = e0 | e1<<2 | e2<<16 | e3<<18;
//        the <<6 copy puts e1 at bit 8, e3 at bit 24; e0 and e2 stay at bytes 0, 2)
//   hi bits (m3_spread1_hi): bit i of h -> bit 8i+2 of its byte: (x * 0x810204) & 0x04040404
//       (positions i+7j are distinct, so no carries)
//   idx_A = spread2(xa) | spread1_hi(h8 & 0xf)     (elements 0..3)
//   idx_B = spread2(xb) | spread1_hi(h8 >> 4)      (elements 4..7)
//   out   = v_perm(T1, T0, idx)   -> byte i = T[idx_i]
// Device bodies are gfx1201-only (v_perm / WMMA builtins). On other arches the device pass
// compiles to nothing, as gemm_ml83_decode.hip does; the host launcher is always built and
// the ML8_3 prefill route only calls it on gfx1201 (ggml_cuda_ml8_3_device_supported).
#if defined(__gfx1201__) || !defined(__HIP_DEVICE_COMPILE__)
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

// Two-bit fields (x: 8 bits, x <= 255, 4 fields) -> one per byte, bytes 0..3.
// x * 0x1001 = x | (x << 12) with no carries (x occupies bits 0..7, x<<12 bits
// 12..19), so the mask keeps the low nibble (bits 0..3) and the high nibble
// (bits 16..19) as u = e0 | e1<<2 | e2<<16 | e3<<18.
static __device__ __forceinline__ uint32_t m3_spread2(uint32_t x) {
    const uint32_t u = (x * 0x1001u) & 0x000f000fu;
    return (u | (u << 6)) & 0x03030303u;
}

// One-bit fields (x: 4 bits) -> one per byte, bit 2 of bytes 0..3 (the hi
// bit of the 3-bit index). Bit i -> bit 8i+2; positions i+7j are distinct, so
// the multiply has no carries.
static __device__ __forceinline__ uint32_t m3_spread1_hi(uint32_t x) {
    return (x * 0x810204u) & 0x04040404u;
}

// One staging unit per thread: weight row (tid / NB), (group gl, k-half c)
// with bl = tid % NB = gl*2 + c, NB = LBK/32.
struct M3Slab {
    uint32_t d0, d1, h;   // lane record: lo bytes 0..3, lo bytes 4..7, hi bytes 0..3
    uint2_m3 t;           // T[g][n][0..7]
};

template <int LBK>
static __device__ __forceinline__ M3Slab m3_load(const uint8_t* __restrict__ BL, const uint8_t* __restrict__ BH,
                                                  const uint8_t* __restrict__ T, int N, int k0, int n0, int tid) {
    constexpr int NB = LBK / 32;
    const int r = tid / NB, bl = tid % NB;
    const int gl = bl >> 1, c = bl & 1;
    int rc = n0 + r;
    rc = rc < N ? rc : N - 1;
    const int g = (k0 >> 6) + gl;
    const size_t tile = (size_t)g * (size_t)(N >> 4) + (size_t)(rc >> 4);
    const size_t lane = (size_t)((c << 4) | (rc & 15));
    const size_t rec = tile * 32 + lane;
    const uint2_m3 lo = *(const uint2_m3*)(BL + rec * 8);
    M3Slab s;
    s.d0 = lo[0];
    s.d1 = lo[1];
    s.h = *(const uint32_t*)(BH + rec * 4);
    s.t = *(const uint2_m3*)(T + ((size_t)g * N + rc) * 8);
    return s;
}

template <int LBK>
static __device__ __forceinline__ void m3_store(unsigned char* sW, const M3Slab& s, int tid) {
    constexpr int NB = LBK / 32;
    constexpr int LWSTR = LBK + M3_PAD;
    const int r = tid / NB, bl = tid % NB;
    const int gl = bl >> 1, c = bl & 1;
    unsigned char* dst = sW + r * LWSTR + gl * 64 + 8 * c;
    const uint32_t T0 = s.t.x, T1 = s.t.y;
#pragma unroll
    for (int st = 0; st < 4; ++st) {
        const uint32_t w = ((st < 2) ? s.d0 : s.d1) >> (16 * (st & 1));
        const uint32_t xa = w & 0xffu;
        const uint32_t xb = (w >> 8) & 0xffu;
        const uint32_t h8 = (s.h >> (8 * st)) & 0xffu;
        const uint32_t ia = m3_spread2(xa) | m3_spread1_hi(h8 & 0xfu);
        const uint32_t ib = m3_spread2(xb) | m3_spread1_hi(h8 >> 4);
        const uint2_m3 v = {__builtin_amdgcn_perm(T1, T0, ia), __builtin_amdgcn_perm(T1, T0, ib)};
        *(uint2_m3*)(dst + 16 * st) = v;
    }
}

// bf16 bits, round-to-nearest-even; same rule as gemm_ml84_radiance.hip's radp_store_out.
static __device__ __forceinline__ uint32_t m3_bf16_bits(float v) {
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (u >> 16) | 0x0040u;
    u += 0x7fffu + ((u >> 16) & 1u);
    return u >> 16;
}

// Store helper, same rounding as gemm_ml84_radiance.hip's radp_store_out.
template <typename OutT>
static __device__ __forceinline__ void m3_store_out(OutT* p, float v) {
    if constexpr (sizeof(OutT) == 4) {
        *p = v;
    } else {
        *p = (uint16_t)m3_bf16_bits(v);
    }
}

template <int TN, typename OutT>
__global__ __launch_bounds__(M3_NTHREADS) void m3_gemm(
    const unsigned char* __restrict__ AT, const uint8_t* __restrict__ BL, const uint8_t* __restrict__ BH,
    const uint8_t* __restrict__ T, const float* __restrict__ colscale,
    const float* __restrict__ As, OutT* __restrict__ C, int M, int N, int K) {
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
    M3Slab cur = m3_load<LBK>(BL, BH, T, N, 0, n0, tid);
    for (int k0 = 0; k0 < K; k0 += LBK) {
        M3Slab nxt = cur;
        if (k0 + LBK < K) nxt = m3_load<LBK>(BL, BH, T, N, k0 + LBK, n0, tid);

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
        OutT* __restrict__ Cb = C + (size_t)(m0 + wm * M3_TM * 16) * N;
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
                        m3_store_out<OutT>(Cb + (size_t)r * N + n, acc[i][j][e] * rf[j] * Asb[r]);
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
                if (m < M && n < N) m3_store_out<OutT>(C + (size_t)m * N + n, acc[i][j][e] * rf[j] * As[m]);
            }
}

// Stage-check kernel: same load/store as the GEMM, LDS copied out.
template <int LBK>
__global__ __launch_bounds__(M3_NTHREADS) void m3_stage_dump_kernel(
    const uint8_t* __restrict__ BL, const uint8_t* __restrict__ BH, const uint8_t* __restrict__ T,
    int N, int K, int n0, int k0, uint8_t* __restrict__ out) {
    constexpr int BNF = 8192 / LBK;
    constexpr int LWSTR = LBK + M3_PAD;
    __shared__ unsigned char sW[BNF * LWSTR];
    const int tid = threadIdx.x;
    const M3Slab s = m3_load<LBK>(BL, BH, T, N, k0, n0, tid);
    m3_store<LBK>(sW, s, tid);
    __syncthreads();
    for (int i = tid; i < BNF * LBK; i += M3_NTHREADS) out[i] = sW[(i / LBK) * LWSTR + (i % LBK)];
}

// ---------------------------------------------------------------------------
// SwiGLU pair GEMM: out[m][n] = silu(gate[m][n]) * up[m][n] with gate and up two ML8_3
// weights sharing ONE A tile. Gate and up use the SAME output column mapping in every wave
// (same wn, j, col), so each wave holds both accumulators for its columns and the epilogue
// is register-local: no cross-wave exchange, no extra store of either GEMM output.
// TN is fixed at 2 (BNF=64 output columns per block): two accumulator sets of TN=4 would
// need 256 accumulator VGPRs. Both weights stage through their own LDS tile per K-slab.
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(M3_NTHREADS) void m3_gemm_swiglu(
    const unsigned char* __restrict__ AT,
    const uint8_t* __restrict__ BLg, const uint8_t* __restrict__ BHg,
    const uint8_t* __restrict__ Tg, const float* __restrict__ csg,
    const uint8_t* __restrict__ BLu, const uint8_t* __restrict__ BHu,
    const uint8_t* __restrict__ Tu, const float* __restrict__ csu,
    const float* __restrict__ As, float* __restrict__ C, int M, int N, int K) {
    constexpr int TN = 2;
    constexpr int LBK = 128;
    constexpr int NS = LBK / 16;
    constexpr int LWSTR = LBK + M3_PAD;
    constexpr int BNF_T = M3_WN * TN * 16;
    static_assert(BNF_T * (LBK / 32) == M3_NTHREADS, "one staging unit per thread");
    __shared__ unsigned char sWg[BNF_T * LWSTR];
    __shared__ unsigned char sWu[BNF_T * LWSTR];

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

    floatx8_m3 accg[M3_TM][TN], accu[M3_TM][TN];
#pragma unroll
    for (int i = 0; i < M3_TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                accg[i][j][e] = 0.f;
                accu[i][j][e] = 0.f;
            }

    M3Slab curg = m3_load<LBK>(BLg, BHg, Tg, N, 0, n0, tid);
    M3Slab curu = m3_load<LBK>(BLu, BHu, Tu, N, 0, n0, tid);
    for (int k0 = 0; k0 < K; k0 += LBK) {
        M3Slab nxg = curg, nxu = curu;
        if (k0 + LBK < K) {
            nxg = m3_load<LBK>(BLg, BHg, Tg, N, k0 + LBK, n0, tid);
            nxu = m3_load<LBK>(BLu, BHu, Tu, N, k0 + LBK, n0, tid);
        }

        int2_m3 af[M3_TM][NS];
#pragma unroll
        for (int i = 0; i < M3_TM; ++i)
#pragma unroll
            for (int st = 0; st < NS; ++st)
                af[i][st] = *(const int2_m3*)(abase[i] + (aoff + (unsigned int)(k0 * 16) + (unsigned int)(st * 256)));

        m3_store<LBK>(sWg, curg, tid);
        m3_store<LBK>(sWu, curu, tid);
        m3_lds_barrier();

#pragma unroll
        for (int step = 0; step < NS; ++step) {
            const int kk = step * 16 + kb8;
            int2_m3 wgf[TN], wuf[TN];
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                const int row = (wn * TN * 16 + j * 16 + col) * LWSTR + kk;
                const unsigned char* pg = &sWg[row];
                const unsigned char* pu = &sWu[row];
                wgf[j][0] = *(const int*)pg;
                wgf[j][1] = *(const int*)(pg + 4);
                wuf[j][0] = *(const int*)pu;
                wuf[j][1] = *(const int*)(pu + 4);
            }
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int i = 0; i < M3_TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    accg[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(af[i][step], wgf[j], accg[i][j]);
                    accu[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(af[i][step], wuf[j], accu[i][j]);
                }
        }
        m3_lds_barrier();
        curg = nxg;
        curu = nxu;
    }

    // Epilogue: colscale (per weight) and a_scale[m] before the activation; silu(gate)*up.
    float rg[TN], ru[TN];
#pragma unroll
    for (int j = 0; j < TN; ++j) {
        const int n = n0 + wn * TN * 16 + j * 16 + col;
        rg[j] = (n < N) ? csg[n] : 0.f;
        ru[j] = (n < N) ? csu[n] : 0.f;
    }
#pragma unroll
    for (int i = 0; i < M3_TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + wm * M3_TM * 16 + i * 16 + kb8 + e;
                const int n = n0 + wn * TN * 16 + j * 16 + col;
                if (m < M && n < N) {
                    const float g = accg[i][j][e] * rg[j] * As[m];
                    const float u = accu[i][j][e] * ru[j] * As[m];
                    C[(size_t)m * N + n] = g / (1.0f + expf(-g)) * u;
                }
            }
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

size_t rdna4_gemm_ml83_radiance_retile_bytes(int M, int K) {
    if (M <= 0 || K <= 0) return 0;
    return (size_t)((M + 15) / 16) * 16 * (size_t)K;
}

bool rdna4_gemm_ml83_radiance_prep(const uint8_t* lut, const float* b_scale_g,
                                    int N, int K, float* colscale_out,
                                    uint8_t* T_out, hipStream_t stream) {
    if (N <= 0 || K <= 0 || (K % 64) != 0 || (N % 16) != 0) return false;
    if (!lut || !b_scale_g || !colscale_out || !T_out) return false;
    const int G = K / 64;
    constexpr int TPB = 256;
    m3_colscale_kernel<<<(N + TPB - 1) / TPB, TPB, 0, stream>>>(b_scale_g, lut, colscale_out, N, G);
    m3_table_kernel<<<(G * N + TPB - 1) / TPB, TPB, 0, stream>>>(b_scale_g, lut, colscale_out, T_out, N, G);
    return hipGetLastError() == hipSuccess;
}

bool rdna4_gemm_ml83_radiance_prep_colscale(const uint8_t* lut, const float* b_scale_g,
                                             int N, int K, float* colscale_out, hipStream_t stream) {
    if (N <= 0 || K <= 0 || (K % 64) != 0 || (N % 16) != 0) return false;
    if (!lut || !b_scale_g || !colscale_out) return false;
    constexpr int TPB = 256;
    m3_colscale_kernel<<<(N + TPB - 1) / TPB, TPB, 0, stream>>>(b_scale_g, lut, colscale_out, N, K / 64);
    return hipGetLastError() == hipSuccess;
}

bool rdna4_gemm_ml83_radiance_prep_table(const uint8_t* lut, const float* b_scale_g,
                                          int N, int K, const float* colscale,
                                          uint8_t* T_out, hipStream_t stream) {
    if (N <= 0 || K <= 0 || (K % 64) != 0 || (N % 16) != 0) return false;
    if (!lut || !b_scale_g || !colscale || !T_out) return false;
    const int G = K / 64;
    constexpr int TPB = 256;
    m3_table_kernel<<<(G * N + TPB - 1) / TPB, TPB, 0, stream>>>(b_scale_g, lut, colscale, T_out, N, G);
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

static bool m3_launch(int M, const void* A_tiled_fp8, const float* a_scale, const uint8_t* B_lo,
                      const uint8_t* B_hi, const uint8_t* T, const float* colscale, void* C,
                      bool bf16, int N, int K, hipStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0 || (N % 16) != 0 || (K % 128) != 0) return false;
    if (!A_tiled_fp8 || !a_scale || !B_lo || !B_hi || !T || !colscale || !C) return false;
    const auto* AT = static_cast<const unsigned char*>(A_tiled_fp8);
    const dim3 block(M3_NTHREADS);
    if (M >= M3_TN4_MIN_M) {
        const dim3 grid((N + 127) / 128, (M + M3_BMF - 1) / M3_BMF);
        if (bf16)
            hipLaunchKernelGGL((m3_gemm<4, uint16_t>), grid, block, 0, stream, AT, B_lo, B_hi, T, colscale, a_scale,
                               static_cast<uint16_t*>(C), M, N, K);
        else
            hipLaunchKernelGGL((m3_gemm<4, float>), grid, block, 0, stream, AT, B_lo, B_hi, T, colscale, a_scale,
                               static_cast<float*>(C), M, N, K);
    } else {
        const dim3 grid((N + 63) / 64, (M + M3_BMF - 1) / M3_BMF);
        if (bf16)
            hipLaunchKernelGGL((m3_gemm<2, uint16_t>), grid, block, 0, stream, AT, B_lo, B_hi, T, colscale, a_scale,
                               static_cast<uint16_t*>(C), M, N, K);
        else
            hipLaunchKernelGGL((m3_gemm<2, float>), grid, block, 0, stream, AT, B_lo, B_hi, T, colscale, a_scale,
                               static_cast<float*>(C), M, N, K);
    }
    return hipGetLastError() == hipSuccess;
}

bool rdna4_gemm_ml83_radiance(int M, const void* A_tiled_fp8, const float* a_scale,
                               const uint8_t* B_lo, const uint8_t* B_hi, const uint8_t* T,
                               const float* colscale, float* C_f32,
                               int N, int K, hipStream_t stream) {
    return m3_launch(M, A_tiled_fp8, a_scale, B_lo, B_hi, T, colscale, C_f32, false, N, K, stream);
}

bool rdna4_gemm_ml83_radiance_bf16(int M, const void* A_tiled_fp8, const float* a_scale,
                                    const uint8_t* B_lo, const uint8_t* B_hi, const uint8_t* T,
                                    const float* colscale, uint16_t* C_bf16,
                                    int N, int K, hipStream_t stream) {
    return m3_launch(M, A_tiled_fp8, a_scale, B_lo, B_hi, T, colscale, C_bf16, true, N, K, stream);
}

bool rdna4_gemm_ml83_radiance_swiglu_f32(int M, const void* A_tiled_fp8, const float* a_scale,
                                          const uint8_t* B_lo_g, const uint8_t* B_hi_g, const uint8_t* T_g,
                                          const float* colscale_g,
                                          const uint8_t* B_lo_u, const uint8_t* B_hi_u, const uint8_t* T_u,
                                          const float* colscale_u,
                                          float* C_f32, int N_half, int K, hipStream_t stream) {
    if (M <= 0 || N_half <= 0 || K <= 0 || (N_half % 64) != 0 || (K % 128) != 0) return false;
    if (!A_tiled_fp8 || !a_scale || !B_lo_g || !B_hi_g || !T_g || !colscale_g) return false;
    if (!B_lo_u || !B_hi_u || !T_u || !colscale_u || !C_f32) return false;
    const auto* AT = static_cast<const unsigned char*>(A_tiled_fp8);
    const dim3 grid(N_half / 64, (M + M3_BMF - 1) / M3_BMF);
    hipLaunchKernelGGL(m3_gemm_swiglu, grid, dim3(M3_NTHREADS), 0, stream, AT,
                       B_lo_g, B_hi_g, T_g, colscale_g, B_lo_u, B_hi_u, T_u, colscale_u,
                       a_scale, C_f32, M, N_half, K);
    return hipGetLastError() == hipSuccess;
}

bool rdna4_gemm_ml83_radiance_stage_dump(int tn, const uint8_t* B_lo, const uint8_t* B_hi,
                                          const uint8_t* T, int N, int K, int n0, int k0,
                                          uint8_t* out, hipStream_t stream) {
    if (N <= 0 || K <= 0 || (K % 128) != 0 || (N % 16) != 0 || !B_lo || !B_hi || !T || !out) return false;
    if (tn == 4) {
        hipLaunchKernelGGL((m3_stage_dump_kernel<64>), dim3(1), dim3(M3_NTHREADS), 0, stream,
                           B_lo, B_hi, T, N, K, n0, k0, out);
    } else if (tn == 2) {
        hipLaunchKernelGGL((m3_stage_dump_kernel<128>), dim3(1), dim3(M3_NTHREADS), 0, stream,
                           B_lo, B_hi, T, N, K, n0, k0, out);
    } else {
        return false;
    }
    return hipGetLastError() == hipSuccess;
}

}  // extern "C"

#endif  // __gfx1201__ || host pass
