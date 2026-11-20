// ml8-moe-route.cuh -- routing for the fused ml8-4 MoE op (GGML_OP_ML8_MOE_FFN).
//
// Two device ops, both launched on a caller stream and both capture-safe: the host reads only T,
// top_k and n_as, grid sizes come only from those, and nothing is allocated or synchronised.
//
//   ml8_moe_route_sort    stable counting sort of the routed slots by expert. Deterministic: the
//                         outputs do not depend on the order of any atomic.
//   ml8_moe_combine       weighted sum of each token's expert outputs (which sit in sorted order)
//                         back into token order, f32 accumulation, bf16 round-to-nearest-even.
//
// Byte layout: ids, sorted, off, inv, n_invalid are int32; y, dst are bf16 stored as uint16_t;
// route_w and add are f32. All pointers are device pointers.
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ml8_moe {

constexpr int kRouteMaxExperts = 1024;    // n_as upper bound
constexpr int kRouteMaxTopK    = 16;      // top_k upper bound
constexpr int kRouteSmallSlots = 1024;    // S = T * top_k <= this: one workgroup, no scratch
constexpr int kRouteTileRows   = 16;      // rows per tile in the small-path tile list (MT=1 GEMM tile)

// Scratch bytes ml8_moe_route_sort needs for (T, top_k, n_as). Zero when S <= kRouteSmallSlots or
// the arguments are out of range. Scratch must be device memory of at least this size; it is
// 256-byte aligned in size and must be at least 4-byte aligned.
size_t ml8_moe_route_scratch_bytes(int T, int top_k, int n_as);

// Stable counting sort of the routed slots. Slot s = t * top_k + k, ids[s] is its expert.
//
//   ids        int32 [T * top_k]
//   sorted     int32 [T * top_k]  slot ids grouped by expert, experts ascending, slots ascending
//                                 within an expert. Rows past off[n_as] are -1.
//   off        int32 [n_as + 1]   exclusive prefix of the per-expert counts.
//   inv        int32 [T * top_k]  inv[s] = position of slot s in sorted, or -1 if its id is invalid.
//   n_invalid  int32 [1]          number of slots whose id is < 0 or >= n_as. They are skipped.
//   scratch    device memory of at least ml8_moe_route_scratch_bytes(T, top_k, n_as) bytes (may be
//              null when that is zero).
//
// Returns hipErrorInvalidValue for out-of-range T, top_k, n_as or too little scratch; otherwise the
// result of the last launch (no synchronisation is performed).
//   mask, tile_e, tile_lt, n_tiles  optional, small path only (S <= kRouteSmallSlots); see
//              route_small_args. mask applies the ml8_moe_mask_ids rule in the count; the tile list is
//              the kRouteTileRows-row tiling of the sorted runs. Passing them with S above the small
//              limit returns hipErrorInvalidValue.
hipError_t ml8_moe_route_sort(const int32_t* ids, int32_t* sorted, int32_t* off, int32_t* inv,
                              int32_t* n_invalid, void* scratch, size_t scratch_bytes, int T,
                              int top_k, int n_as, hipStream_t stream,
                              const int32_t* mask = nullptr, int32_t* tile_e = nullptr,
                              int32_t* tile_lt = nullptr, int32_t* n_tiles = nullptr);

// Expert mask applied to the ids before routing (device only, no host reads, capture-safe):
//   out[s] = (ids[s] valid && mask[ids[s]] != 0) ? ids[s] : -1
// Masked-out slots then behave exactly like ids < 0 in the route sort and combine.
//   ids   int32 [S];  mask int32 [n_as] (device);  out int32 [S] (device, may not alias ids)
hipError_t ml8_moe_mask_ids(const int32_t* ids, const int32_t* mask, int32_t* out, int S, int n_as,
                            hipStream_t stream);

// Combine the expert outputs back to tokens:
//
//   dst[t][c] = bf16_rne( (sum over k = 0 .. top_k-1, ascending, skipping inv < 0 of
//                          route_w[t][k] * float(y[inv[t*top_k+k]][c]))  + (add ? add[t][c] : 0) )
//
// The f32 sum is formed in exactly that order, with the optional add applied before rounding.
//
//   y        bf16 [S][n_embd], expert outputs in sorted order (S = T * top_k)
//   inv      int32 [T * top_k], from ml8_moe_route_sort
//   route_w  f32 [T][top_k]
//   add      f32 [T][n_embd], nullable
//   dst      bf16 [T][n_embd]
//
// Requires n_embd a positive multiple of 128 and 1 <= top_k <= kRouteMaxTopK. T = 0 is a no-op.
hipError_t ml8_moe_combine(const uint16_t* y, const int32_t* inv, const float* route_w,
                           const float* add, uint16_t* dst, int T, int top_k, int n_embd,
                           hipStream_t stream);

// WP_WORKER_FUSED_DECODE: ml8_moe_combine (add == nullptr) + bf16 -> f32 cast + ml8_4 wire pack in one launch.
//   result_f32  f32 [T][n_embd]   = float(dst of ml8_moe_combine), bit for bit
//   packed      block_ml8_4_wire [T * n_embd / 32] = ml8_4_quantize of those f32 values (the standalone pack kernel's
//               output); may be device-visible pinned host memory
//   flag/counter/seq  optional completion flag (see route_combine_pack_kernel); counter must be 0 on entry
hipError_t ml8_moe_combine_pack(const uint16_t* y, const int32_t* inv, const float* route_w, float* result_f32,
                                void* packed, uint32_t* flag, uint32_t* counter, uint32_t seq, int T, int top_k,
                                int n_embd, hipStream_t stream);

}  // namespace ml8_moe
