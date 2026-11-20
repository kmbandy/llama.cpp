// ml8fp8_radiance.h -- adapter from GGML_TYPE_ML8_FP8 dense weights and the
// GGML_OP_FP8_QUANT_ROT(G=32, kind NONE) activation to radiance's fp8a8 GEMMs
// (r4d_gemm_fp8a8_tiled for M > 64, r4d_gemm_fp8a8_nt_m16 for M <= 64; both vendored
// verbatim next to this file).
//
// Nothing here is a GEMM. The adapter does three things:
//   1. ml8fp8_radiance_repack: converts the trfeed-shuffled ML8_FP8 bytes and their
//      fp16 [K/32][N] scales into radiance's fragment order (r4d_fp8_frag.h) with a
//      bf16 scale per 128x128 block [N/128][K/128]. Each block scale is the max of the
//      32-wide scales it covers; every byte is requantised against it with
//      round-to-nearest-even E4M3 (radiance's clamp + v_cvt_pk_fp8 rounding).
//      Output size: K*N + (N/128)*(K/128)*2 bytes -- smaller than the trfeed weight
//      (K*N + (K/32)*N*2), so it can be written over the weight's own storage.
//   2. ml8fp8_radiance_gemm: per call, requantises the qrot's OWN output (K e4m3 bytes
//      + K/32 f32 per-32 scales per row) to radiance's activation format (e4m3 with an
//      f32 scale per (row, 128 K)) and runs the GEMM. The activation is read only from
//      the qrot node's output, which lives until its last consumer (the mul_mat), not
//      from the f32 input of the qrot (which the allocator may reuse once the qrot has run).
//   3. ml8fp8_radiance_accepts: shape gate (K a multiple of 32, N of 16: the trfeed weight's own
//      granularity). K and N are padded to radiance's 128 inside the adapter (Kp, Np); padding is
//      zero bytes / zero scales and the GEMM output is sliced back to N. For K%128==0 and N%128==0
//      nothing is padded and the adapter is byte-identical to the unpadded one.
#pragma once
#include <hip/hip_runtime.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// True iff the adapter accepts this shape: M >= 1, K % 32 == 0, N % 16 == 0 (padded internally).
bool ml8fp8_radiance_accepts(int M, int K, int N);

// Device bytes of a converted weight: wq = roundup(N,128)*roundup(K,128) e4m3 bytes,
// ws = (roundup(N,128)/128)*(roundup(K,128)/128) bf16 block scales (stored right after wq).
size_t ml8fp8_radiance_wq_bytes(int N, int K);
size_t ml8fp8_radiance_ws_bytes(int N, int K);

// Repack of one weight. Sizes: wq ml8fp8_radiance_wq_bytes(N,K), ws ml8fp8_radiance_ws_bytes(N,K).
//   b_shuf:      rdna4_preshuffle_b_ml8fp8 layout of the logical B[K][N] (the
//                transposed weight), N*K bytes -- ML8_FP8 repack->b_packed.
//   b_scale_f16: fp16 [K/32][N] row-major -- ML8_FP8 repack->b_scale.
// Writes wq (fragment-order e4m3) and ws (bf16 bits, [N/128][K/128]). Stream-ordered;
// wq/ws must not alias b_shuf/b_scale_f16 (the caller repacks into temporaries first).
bool ml8fp8_radiance_repack(const void * b_shuf, const void * b_scale_f16, int N, int K,
                            void * wq, void * ws_bf16, hipStream_t stream);

// The two stages of ml8fp8_radiance_gemm, exported for the bench (same kernels, same bytes).
//   requant_act: per-32 qrot rows (a_packed, a_stride) -> radiance activation a_fp8 [M][Kp] e4m3 and
//                a_scl [M][Kp/128] f32, zero-padded to Kp.
//   widen:       bf16 [M][Np] GEMM output -> f32 [M][N] (columns N..Np dropped).
bool ml8fp8_radiance_requant_act(int M, int K, const uint8_t * a_packed, int a_stride,
                                 uint8_t * a_fp8, float * a_scl, hipStream_t stream);
bool ml8fp8_radiance_widen(int M, int N, const uint16_t * c_bf16, int Np, float * y_f32, hipStream_t stream);

// Bytes of scratch ml8fp8_radiance_gemm needs for this M, K, N.
size_t ml8fp8_radiance_scratch_bytes(int M, int K, int N);

// y[M,N] f32 = act . dequant(weight)^T.
//   a_packed / a_stride: the qrot output: row m at a_packed + m*a_stride holds K e4m3
//     bytes then K/32 f32 per-32 scales (a_stride == K + K/8).
//   wq / ws_bf16: from ml8fp8_radiance_repack.
//   scratch: device memory of at least ml8fp8_radiance_scratch_bytes(M,K,N) bytes.
// Returns false (nothing launched) only on a declined shape.
bool ml8fp8_radiance_gemm(int M, int K, int N, const uint8_t * a_packed, int a_stride,
                          const void * wq, const void * ws_bf16, float * y_f32,
                          void * scratch, size_t scratch_bytes, hipStream_t stream);

// Fused single-launch small-M (M <= 16) GEMM reading the same wq/ws; no scratch used. Returns false (nothing
// launched) for M > 16 or a_stride % 8 != 0. ml8fp8_radiance_gemm routes here when MT_ML8_FP8_RADIANCE_SMALLM=1.
bool ml8fp8_radiance_gemm_smallm(int M, int K, int N, const uint8_t * a_packed, int a_stride,
                                 const void * wq, const void * ws_bf16, float * y_f32,
                                 void * scratch, size_t scratch_bytes, hipStream_t stream);

// The radiance activation plane produced by the qrot's own launch (WP_RAD_FUSED_LINEAR=2). The qrot
// pack (ml8.cu fp8_quant_pack32_kernel) writes the requant_act result of its output; the GEMM then reads
// it instead of requantising. Keyed by the qrot output pointer (the a_packed the GEMM is given).
//   begin (producer, host side, right before the launch): reserves the plane for qrot output `key`
//     (n_rows = M <= 64, K, kind NONE). Returns true and the device pointers (a_fp8 [M][Kp], a_scl
//     [M][Kp/128]) when the launch must write them; false = plain qrot launch, no plane. While capturing
//     it never allocates: a capacity miss declines.
//   lookup (consumer, inside ml8fp8_radiance_gemm): true iff begin ran for this key with this M, K and
//     its launch is ordered before the consumer (stream order). The planes are never freed (a captured
//     graph may replay their pointers).
bool ml8fp8_radiance_act_plane_begin(const void * key, int M, int K, hipStream_t stream,
                                     uint8_t ** a_fp8, float ** a_scl);
bool ml8fp8_radiance_act_plane_lookup(const void * key, int M, int K,
                                      const uint8_t ** a_fp8, const float ** a_scl);

#ifdef __cplusplus
}
#endif
