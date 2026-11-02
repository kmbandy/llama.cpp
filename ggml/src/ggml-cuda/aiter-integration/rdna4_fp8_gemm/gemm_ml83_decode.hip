// gemm_ml83_decode.hip - ml8-3 (3 bpw) decode-band GEMM for gfx1201.
//
// Structure follows gemm_ml84_decode_v2.hip: DTM 16-row M-tiles, DWN=8 waves
// per block (each wave one 16-wide N-tile), split-K grid.z with fp32 partials
// P[ks][m][n] and a last-arriver reduction per N-block. Only the weight fetch,
// the 3-bit unpack and the 8-entry LUT differ from ml8-4.
//
// Fragment: WMMA 16x16x16 fp8 (w32). Lane L holds column (L&15) and K elements
// 8*(L>>4) + i, i = 0..7, for both A and B. The B bytes come from the packed
// planar 3-bit data, unpacked per step with a 64-bit LUT shift.
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <cstdlib>
#include <map>
#include <mutex>
#include <utility>
#include "gemm_ml83_decode.h"

typedef int v2i32 __attribute__((ext_vector_type(2)));
typedef float v8f32 __attribute__((ext_vector_type(8)));

static constexpr int ML83_DWN = 8;          // waves per block
static constexpr int ML83_BN = ML83_DWN * 16;  // N columns per block
static constexpr int ML83_PAD = 8;          // LDS row pad (keeps 8-byte fragment reads aligned)
static constexpr int ML83_MSTRIDE = 64;     // partial row stride, covers M <= 64
static constexpr int ML83_MAX_KS = 4;       // split-K ceiling (partial scratch size)

#if defined(__gfx1201__) || !defined(__HIP_DEVICE_COMPILE__)

// grid: (ceil(N/128), 1, ks). block: 256 threads.
// GPS = K-groups per LDS slab (1 or 2); BK = 64 * GPS.
template <int GPS, int DTM>
__global__ __launch_bounds__(ML83_DWN * 32) void ml83_decode_kernel(
    const uint8_t* __restrict__ A, const uint8_t* __restrict__ B_lo, const uint8_t* __restrict__ B_hi,
    const uint8_t* __restrict__ lut, const float* __restrict__ b_scale_g, const float* __restrict__ a_scale,
    float* __restrict__ P, int* __restrict__ cnt, float* __restrict__ C, int M, int N, int K) {
    constexpr int BK = GPS * 64;
    constexpr int ASTRIDE = BK + ML83_PAD;
    constexpr int ATOTAL = DTM * 16 * BK;
    constexpr int TBLOCK = ML83_DWN * 32;

    __shared__ __attribute__((aligned(16))) uint8_t sA[DTM * 16 * ASTRIDE];
    __shared__ int s_last;

    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int nt = blockIdx.x * ML83_DWN + wave;   // this wave's 16-column tile
    const int NT = N / 16;
    const bool valid = nt < NT;
    const int NG = K / 64;
    const int slabs = NG / GPS;
    const int spb = (slabs + (int) gridDim.z - 1) / (int) gridDim.z;
    const int s_lo = (int) blockIdx.z * spb;
    const int s_hi = min(slabs, s_lo + spb);

    const int row_a = lane & 15, colhi = (lane >> 4) & 1;
    const int ncol = (valid ? nt : 0) * 16 + (lane & 15);

    v8f32 acc[DTM];
    #pragma unroll
    for (int mi = 0; mi < DTM; ++mi) acc[mi] = v8f32{0, 0, 0, 0, 0, 0, 0, 0};

    for (int s = s_lo; s < s_hi; ++s) {
        const int k0 = s * BK;
        // A fill: rows >= M are zero, never read from memory.
        for (int off = 0; off < ATOTAL; off += TBLOCK * 16) {
            const int idx = off + tid * 16;
            if (idx < ATOTAL) {
                const int r = idx / BK, c = idx % BK;
                int4 v = int4{0, 0, 0, 0};
                if (r < M) v = *reinterpret_cast<const int4*>(A + (size_t) r * K + k0 + c);
                *reinterpret_cast<int4*>(&sA[r * ASTRIDE + c]) = v;
            }
        }
        __syncthreads();

        if (valid) {
            #pragma unroll
            for (int gl = 0; gl < GPS; ++gl) {
                const int g = s * GPS + gl;
                const size_t tile = (size_t) g * NT + nt;
                // This lane's packed 3-bit weights for the whole 64-wide group.
                const uint32_t* wlo = reinterpret_cast<const uint32_t*>(B_lo) + (tile * 32 + lane) * 2;
                const uint32_t D0 = wlo[0], D1 = wlo[1];
                const uint32_t D2 = reinterpret_cast<const uint32_t*>(B_hi)[tile * 32 + lane];
                // Group LUT: 8 e4m3 bytes as one 64-bit value.
                const uint32_t* lw = reinterpret_cast<const uint32_t*>(lut + (size_t) g * 8);
                const uint64_t LUT = (uint64_t) lw[0] | ((uint64_t) lw[1] << 32);

                v8f32 accg[DTM];
                #pragma unroll
                for (int mi = 0; mi < DTM; ++mi) accg[mi] = v8f32{0, 0, 0, 0, 0, 0, 0, 0};

                #pragma unroll
                for (int step = 0; step < 4; ++step) {
                    const uint32_t lo16 = ((step < 2) ? (D0 >> (16 * step)) : (D1 >> (16 * (step - 2)))) & 0xffffu;
                    const uint32_t hi8 = (D2 >> (8 * step)) & 0xffu;
                    uint32_t fb0 = 0, fb1 = 0;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const uint32_t idx3 = ((lo16 >> (2 * i)) & 3u) | (((hi8 >> i) & 1u) << 2);
                        const uint32_t byte = (uint32_t) ((LUT >> (idx3 * 8)) & 0xffu);
                        if (i < 4) fb0 |= byte << (8 * i);
                        else       fb1 |= byte << (8 * (i - 4));
                    }
                    const v2i32 fb = v2i32{(int) fb0, (int) fb1};

                    #pragma unroll
                    for (int mi = 0; mi < DTM; ++mi) {
                        const v2i32 fa = *reinterpret_cast<const v2i32*>(
                            &sA[(mi * 16 + row_a) * ASTRIDE + gl * 64 + step * 16 + colhi * 8]);
                        accg[mi] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(fa, fb, accg[mi]);
                    }
                }
                // Per-(group, column) scale fold, as in gemm_ml84_decode_v2.
                const float scale = b_scale_g[(size_t) g * N + ncol];
                #pragma unroll
                for (int mi = 0; mi < DTM; ++mi) acc[mi] = acc[mi] + scale * accg[mi];
            }
        }
        __syncthreads();   // LDS reuse barrier
    }

    const int e_rowbase = ((lane >> 4) & 1) * 8;
    const int n = ncol;

    if (gridDim.z == 1) {
        if (valid) {
            #pragma unroll
            for (int mi = 0; mi < DTM; ++mi) {
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int m = mi * 16 + e_rowbase + e;
                    if (m < M) C[(size_t) m * N + n] = a_scale[m] * acc[mi][e];
                }
            }
        }
        return;
    }

    if (valid) {
        #pragma unroll
        for (int mi = 0; mi < DTM; ++mi) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = mi * 16 + e_rowbase + e;
                if (m < M) P[((size_t) blockIdx.z * ML83_MSTRIDE + m) * N + n] = a_scale[m] * acc[mi][e];
            }
        }
    }
    // Every writer thread fences at device scope before the arrival counter.
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        s_last = (__hip_atomic_fetch_add(&cnt[blockIdx.x], 1, __ATOMIC_ACQ_REL,
                                         __HIP_MEMORY_SCOPE_AGENT) == (int) gridDim.z - 1);
    }
    __syncthreads();
    if (!s_last) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    if (tid == 0) cnt[blockIdx.x] = 0;   // reset for the next launch

    const int n_lo = blockIdx.x * ML83_BN;
    const int n_hi = min(n_lo + ML83_BN, N);
    for (int nn = n_lo + tid; nn < n_hi; nn += TBLOCK) {
        for (int m = 0; m < M; ++m) {
            float sum = 0.f;
            for (int z = 0; z < (int) gridDim.z; ++z)
                sum += P[((size_t) z * ML83_MSTRIDE + m) * N + nn];
            C[(size_t) m * N + nn] = sum;
        }
    }
}

#else
template <int GPS, int DTM>
__global__ void ml83_decode_kernel(
    const uint8_t* __restrict__ A, const uint8_t* __restrict__ B_lo, const uint8_t* __restrict__ B_hi,
    const uint8_t* __restrict__ lut, const float* __restrict__ b_scale_g, const float* __restrict__ a_scale,
    float* __restrict__ P, int* __restrict__ cnt, float* __restrict__ C, int M, int N, int K);
#endif

// ---------------------------------------------------------------------------
// Persistent split-K scratch, keyed by (device, stream). Grow-only.
// ---------------------------------------------------------------------------
namespace {
struct ml83_scratch {
    float* partial = nullptr;
    int* cnt = nullptr;
    size_t partial_bytes = 0;
    int cnt_n = 0;
};
std::mutex g_ml83_mu;
std::map<std::pair<int, hipStream_t>, ml83_scratch> g_ml83_scratch;
}  // namespace

static ml83_scratch* ml83_scratch_get(int device, hipStream_t stream, size_t need_bytes, int need_cnt) {
    std::lock_guard<std::mutex> lock(g_ml83_mu);
    const auto key = std::make_pair(device, stream);
    auto it = g_ml83_scratch.find(key);
    if (it != g_ml83_scratch.end() && it->second.partial_bytes >= need_bytes && it->second.cnt_n >= need_cnt) {
        return &it->second;
    }
    hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
    hipStreamIsCapturing(stream, &cap);
    if (cap != hipStreamCaptureStatusNone) return nullptr;   // no allocation inside capture

    int prev_dev = 0;
    hipGetDevice(&prev_dev);
    hipSetDevice(device);
    ml83_scratch s;
    const hipError_t e1 = hipMalloc(&s.partial, need_bytes);
    const hipError_t e2 = hipMalloc(&s.cnt, (size_t) need_cnt * sizeof(int));
    hipSetDevice(prev_dev);
    if (e1 != hipSuccess || e2 != hipSuccess) {
        if (s.partial) hipFree(s.partial);
        if (s.cnt) hipFree(s.cnt);
        return nullptr;
    }
    hipMemset(s.cnt, 0, (size_t) need_cnt * sizeof(int));
    s.partial_bytes = need_bytes;
    s.cnt_n = need_cnt;
    if (it != g_ml83_scratch.end()) {
        hipFree(it->second.partial);   // hipFree synchronizes with prior work on the device
        hipFree(it->second.cnt);
        it->second = s;
        return &it->second;
    }
    auto res = g_ml83_scratch.emplace(key, s);
    return &res.first->second;
}

extern "C" bool rdna4_gemm_ml83_decode(int M, const void* A, const uint8_t* B_lo, const uint8_t* B_hi,
                                       const uint8_t* lut, float* C_f32, const float* a_scale,
                                       const float* b_scale_g, int M_pad, int N, int K, int n_splits,
                                       hipStream_t stream) {
    if (M < 1 || M > 64) return false;
    if (!A || !B_lo || !B_hi || !lut || !C_f32 || !a_scale || !b_scale_g) return false;
    if (M_pad < M) return false;
    if (N <= 0 || (N % 16) != 0) return false;
    if (K <= 0 || (K % 64) != 0) return false;

    const int NT = N / 16;
    const int nblk = (NT + ML83_DWN - 1) / ML83_DWN;
    const int gps = (K % 128 == 0) ? 2 : 1;
    const int slabs = (K / 64) / gps;

    // Split-K: forced count (clamped to {1,2,4}) or the ml84_v2 fill law.
    int ks = ML83_MAX_KS;
    if (n_splits > 0) {
        ks = n_splits >= 4 ? 4 : (n_splits >= 2 ? 2 : 1);
    } else {
        const int fill = (M <= 24) ? 110 : 78;
        for (int k = 1; k < ML83_MAX_KS; k <<= 1) {
            if (nblk * k >= fill) { ks = k; break; }
        }
    }
    if (ks > slabs) ks = slabs;
    if (ks < 1) ks = 1;

    float* P = nullptr;
    int* cnt = nullptr;
    if (ks > 1) {
        int device = 0;
        hipGetDevice(&device);
        const size_t need = (size_t) ML83_MAX_KS * ML83_MSTRIDE * (size_t) N * sizeof(float);
        ml83_scratch* scr = ml83_scratch_get(device, stream, need, nblk);
        if (scr == nullptr) return false;
        P = scr->partial;
        cnt = scr->cnt;
    }

    const int dtm = (M + 15) / 16;   // 16-row M-tiles covering M (1..4)
    const dim3 grid(nblk, 1, ks);
    const dim3 block(ML83_DWN * 32);

#define ML83_LAUNCH(GPS_, DTM_) \
    ml83_decode_kernel<GPS_, DTM_><<<grid, block, 0, stream>>>(                          \
        (const uint8_t*) A, B_lo, B_hi, lut, b_scale_g, a_scale, P, cnt, C_f32, M, N, K)
#define ML83_BY_DTM(GPS_)                              \
    do {                                               \
        if (dtm == 1)      { ML83_LAUNCH(GPS_, 1); }   \
        else if (dtm == 2) { ML83_LAUNCH(GPS_, 2); }   \
        else if (dtm == 3) { ML83_LAUNCH(GPS_, 3); }   \
        else               { ML83_LAUNCH(GPS_, 4); }   \
    } while (0)

    if (gps == 2) { ML83_BY_DTM(2); } else { ML83_BY_DTM(1); }

#undef ML83_BY_DTM
#undef ML83_LAUNCH
    return true;
}

// Planar (lo [N][K/4], hi [N][K/8]) -> packed layout documented in the header.
extern "C" void rdna4_ml83_decode_pack(const uint8_t* lo_planar, const uint8_t* hi_planar,
                                       uint8_t* lo_packed, uint8_t* hi_packed, int N, int K) {
    const int NT = N / 16, NG = K / 64;
    for (int g = 0; g < NG; ++g) {
        for (int nt = 0; nt < NT; ++nt) {
            for (int lane = 0; lane < 32; ++lane) {
                const int n = nt * 16 + (lane & 15), c = lane >> 4;
                uint32_t D0 = 0, D1 = 0, D2 = 0;
                for (int s = 0; s < 4; ++s) {
                    uint32_t lo16 = 0, hi8 = 0;
                    for (int i = 0; i < 8; ++i) {
                        const int k = g * 64 + 16 * s + 8 * c + i;
                        const uint32_t lo2 = (lo_planar[(size_t) n * (K / 4) + k / 4] >> (2 * (k & 3))) & 3u;
                        const uint32_t hb = (hi_planar[(size_t) n * (K / 8) + k / 8] >> (k & 7)) & 1u;
                        lo16 |= lo2 << (2 * i);
                        hi8 |= hb << i;
                    }
                    if (s < 2) D0 |= lo16 << (16 * s);
                    else       D1 |= lo16 << (16 * (s - 2));
                    D2 |= hi8 << (8 * s);
                }
                const size_t tile = (size_t) g * NT + nt;
                uint8_t* lp = lo_packed + (tile * 32 + lane) * 8;
                uint8_t* hp = hi_packed + (tile * 32 + lane) * 4;
                for (int b = 0; b < 4; ++b) {
                    lp[b] = (uint8_t) (D0 >> (8 * b));
                    lp[4 + b] = (uint8_t) (D1 >> (8 * b));
                    hp[b] = (uint8_t) (D2 >> (8 * b));
                }
            }
        }
    }
}
